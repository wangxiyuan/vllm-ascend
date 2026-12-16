#!/usr/bin/env python3
#
# Copyright (c) 2026 vLLM Ascend contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unified ci-gate evaluator over the GitHub Commit Status API.

This script is the single writer of the required ``ci-gate`` commit status
(replacing the ``ci-gate`` check-run that pr_test.yaml's gate job used to
produce). It aggregates live state on the PR head SHA:

- the four suite statuses written by the split PR CI workflows:
  ``ci-basic`` (pr_basic.yaml), ``ci-e2e`` (pr_ci_e2e.yaml),
  ``ci-e2e-a5`` (pr_ci_a5.yaml) and ``ci-e2e-main2main``
  (pr_ci_main2main.yaml);
- per-suite failure reasons from each workflow's ``ci-gate-result-*``
  artifact (the same JSON contract the old comment bot consumed);
- the CODEOWNERS approval and coverage-health verdicts (codeowner_gate.py,
  run from the base-branch checkout the caller prepared);
- the revert CI waiver eligibility (revert_waiver.py building blocks,
  verified live against the API - the /ci skip handler is UX only);
- the ``nightly-failure`` label (read live, like the old in-run gate).

Verdict rules, pinned by ``tests/test_ci_gate_status.py``:

- the ``nightly-failure`` label blocks everything, including a verified
  waiver;
- a verified ``skip_ci`` revert waiver passes the gate immediately (the
  old gate skipped pre-commit, hence also the CODEOWNERS checks, for a
  verified waiver - that behavior is preserved);
- otherwise every REQUIRED suite status must be ``success``: ``ci-basic``
  always; ``ci-e2e`` when the PR touches non-UT source or CI pipeline
  paths; ``ci-e2e-a5`` under ``ready-a5``; ``ci-e2e-main2main`` under
  ``main2main`` (main2main supersedes the precise suite);
- any required status still ``pending`` yields a ``pending`` gate, so an
  A5 run started after precise passed holds the gate open until it ends;
- a missing CODEOWNERS approval fails the gate once ci-basic is green
  (on a lint-failed run the lint reason stands alone, PR #22133).

Ownership guard: the gate status is written only when at least one of the
four suite statuses already exists on the head SHA, or the PR carries the
``skip_ci`` label (a /ci skip evaluation must produce the gate status a
revert PR merges against). PRs that never ran the new flow - release
branches on the frozen pr_test.yaml flow, or main PRs before the first
``/ci run`` - are left alone: the old flow or the absent status keeps
owning the merge decision, and Branch Protection blocks the merge.

Fail-open vs fail-closed: statuses and artifacts drive the merge gate, so
their read failures fail CLOSED (a red gate re-evaluates on the next
trigger; a silently green one could merge untested code). The nightly
label read fails open, like the old in-run gate.

Environment inputs: ``GITHUB_REPOSITORY``, ``GH_TOKEN`` (PAT; status
writes on fork heads need a user token), ``GITHUB_SERVER_URL`` and
``GITHUB_RUN_ID`` (default target URL), ``RUNNER_TEMP`` and the env vars
codeowner_gate.py reads for its output files.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import revert_waiver
from ci_gate import NIGHTLY_FAILURE_REASON

API_ROOT = "https://api.github.com"
GATE_CONTEXT = "ci-gate"
SUITE_PATHS = {
    "ci-basic": ".github/workflows/pr_basic.yaml",
    "ci-e2e": ".github/workflows/pr_ci_e2e.yaml",
    "ci-e2e-a5": ".github/workflows/pr_ci_a5.yaml",
    "ci-e2e-main2main": ".github/workflows/pr_ci_main2main.yaml",
}
# The context-facts artifact to prefer, most significant suite first: every
# /ci run re-selects in pr_ci_e2e, so its snapshot is the freshest view of
# the PR's path categories.
FACTS_PRIORITY = ("ci-e2e", "ci-e2e-main2main", "ci-e2e-a5", "ci-basic")
SUITE_ORDER = ("ci-basic", "ci-e2e", "ci-e2e-a5", "ci-e2e-main2main")
CONTEXT_ARTIFACT = "ci-gate-context"
RESULT_ARTIFACT_PREFIX = "ci-gate-result-"
RETRY_DELAY_SECONDS = 2
MAX_API_ATTEMPTS = 2
STATUS_DESCRIPTION_LIMIT = 140
REPORT_MARKER = "<!-- vllm-ascend-ci-gate-report -->"


@dataclass
class SuiteInput:
    """Everything the verdict needs about one suite status."""

    # "" means the status does not exist on the SHA; otherwise the commit
    # status states: "pending", "success", "failure" or "error".
    state: str = ""
    reason: str = ""  # packaged failure reason from the suite's own artifact


@dataclass
class GateInput:
    """The verdict inputs, gathered from live API state by the caller."""

    labels: set[str]
    suites: dict[str, SuiteInput]
    # Path categories and selection facts from the newest ci-gate-context
    # artifact on this SHA; None when no artifact was uploaded (the verdict
    # then assumes the PR needs E2E, never the opposite).
    context_facts: dict | None = None
    nightly_failure: bool = False
    nightly_check_failed: bool = False
    waiver_verified: bool = False
    waiver_ineligible_reason: str = ""
    codeowners_ok: bool = True
    codeowners_reasons: list[str] = field(default_factory=list)


@dataclass
class GateVerdict:
    """The gate decision plus everything the PR report renders."""

    state: str  # "success", "failure" or "pending"
    description: str
    reasons: list[str]
    required: list[str]
    suite_states: dict[str, str]


def required_suites(labels: set[str], context_facts: dict | None) -> list[str]:
    """Which suite statuses this PR must present before it can merge.

    Conservative on missing facts: without a context artifact the verdict
    cannot prove the PR avoids NPU paths, so ci-e2e is treated as
    required. main2main supersedes the precise suite (the dual-vLLM
    workflow runs the full suite); ready-a5 widens it without replacing.
    """
    required = ["ci-basic"]
    facts = context_facts or {}
    needs_e2e = bool(facts) and (facts.get("non_ut_src") == "true" or facts.get("ci_pipeline_logic") == "true")
    if "main2main" in labels:
        required.append("ci-e2e-main2main")
    elif needs_e2e or not facts:
        required.append("ci-e2e")
    if "ready-a5" in labels:
        required.append("ci-e2e-a5")
    return required


def gate_owns_pr(suites: dict[str, SuiteInput], labels: set[str]) -> bool:
    """Whether the commit-status gate owns this PR's merge decision (see module docstring)."""
    return any(context in suites for context in SUITE_PATHS) or "skip_ci" in labels


def suite_reason(context: str, suite: SuiteInput) -> str:
    """The failure reason for one required-but-not-green suite."""
    if suite.state == "pending":
        return f"{context} is still running on this commit."
    if suite.reason:
        # The suite's own packaged artifact reason is the most specific.
        return suite.reason
    if suite.state in ("failure", "error"):
        return (
            f"The {context} suite ended as '{suite.state}', expected 'success'"
            " ('failure' also covers a timed-out or cancelled suite). Open the"
            " suite's workflow run above for the failing job."
        )
    if context == "ci-basic":
        return (
            "ci-basic has not run on this commit yet: pushing a new commit does"
            " not start CI. Reopen the PR or comment `/ci run` to test it."
        )
    if context == "ci-e2e":
        return (
            "This PR touches source code, so precision tests are required before"
            " merge: a maintainer adds the 'ready-precise' label, then someone"
            " comments `/ci run`."
        )
    if context == "ci-e2e-a5":
        return (
            "'ready-a5' is set but the A5 suite has not run on this commit yet."
            " Comment `/ci run` to request it."
        )
    return (
        "'main2main' is set but the dual-vLLM suite has not run on this"
        " commit yet. Comment `/ci run` to request it."
    )


def build_verdict(gate: GateInput) -> GateVerdict:
    """Aggregate every gate problem, then decide once (ci_gate.py pattern)."""
    reasons: list[str] = []
    if gate.nightly_failure:
        reasons.append(NIGHTLY_FAILURE_REASON)
    # A failed nightly-label read does not block the gate: it fails open like
    # the old in-run check (ci_gate.py), and render_report surfaces it.

    if "skip_ci" in gate.labels and not gate.waiver_verified and gate.waiver_ineligible_reason:
        reasons.append(
            f"The skip_ci label does not grant a waiver: {gate.waiver_ineligible_reason}"
            " Regular CI applies."
        )

    required = required_suites(gate.labels, gate.context_facts)
    any_pending = False
    # A verified waiver skips the suites entirely (the old gate exited
    # green before judging them); an ineligible one must not hide the
    # missing-suite reasons behind the waiver line either.
    if not gate.waiver_verified or gate.nightly_failure:
        for context in required:
            suite = gate.suites.get(context) or SuiteInput()
            if suite.state == "pending":
                any_pending = True
            elif suite.state != "success":
                reasons.append(suite_reason(context, suite))

    # CODEOWNERS verdict: reported once the lightweight tier is green, so a
    # lint failure is not drowned in the same rerun cycle (PR #22133). A
    # verified waiver never reaches here (it exits above).
    basic_green = (gate.suites.get("ci-basic") or SuiteInput()).state == "success"
    if not gate.codeowners_ok and basic_green:
        reasons.extend(gate.codeowners_reasons)

    if gate.waiver_verified and not gate.nightly_failure:
        state = "success"
        description = "waived: verified revert CI waiver"
    elif reasons:
        state = "failure"
        description = reasons[0]
    elif any_pending:
        state = "pending"
        description = "waiting for the required CI suites to finish"
    else:
        state = "success"
        description = "all required CI suites and approvals passed"
    if len(description) > STATUS_DESCRIPTION_LIMIT:
        description = description[: STATUS_DESCRIPTION_LIMIT - 3].rstrip() + "..."
    return GateVerdict(
        state=state,
        description=description,
        reasons=reasons,
        required=required,
        suite_states={context: (gate.suites.get(context) or SuiteInput()).state for context in SUITE_ORDER},
    )


# ============ GitHub API helpers ============


def gh_request(url: str, token: str, body: dict | None = None, method: str | None = None):
    """One API request returning parsed JSON; raises on HTTP errors."""
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read().decode()
        return json.loads(raw) if raw else None


def with_retry(fetch, *, fail_open: bool, what: str):
    """One retry on transient errors; fail open or closed per contract."""
    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        try:
            return fetch()
        except urllib.error.HTTPError as error:
            transient = 500 <= error.code < 600 or error.code in (403, 429)
            if attempt < MAX_API_ATTEMPTS and transient:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            if fail_open:
                print(f"::warning::reading {what} failed with HTTP {error.code}; continuing without it.")
                return None
            raise
        except Exception as error:  # noqa: BLE001 - one retry, then the read policy applies
            if attempt < MAX_API_ATTEMPTS:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            if fail_open:
                print(f"::warning::could not read {what} ({error}); continuing without it.")
                return None
            raise


def get_suite_statuses(repo: str, sha: str, token: str) -> dict[str, SuiteInput]:
    """The newest commit status per suite context.

    The statuses API lists newest first, so the first entry per context is
    the live one. Packaged reasons are attached later by
    ``attach_suite_results``.
    """
    statuses = with_retry(
        lambda: gh_request(f"{API_ROOT}/repos/{repo}/commits/{sha}/statuses?per_page=100", token),
        fail_open=False,
        what=f"commit statuses for {sha}",
    )
    suites: dict[str, SuiteInput] = {}
    for status in statuses or []:
        context = status.get("context", "")
        if context in SUITE_PATHS and context not in suites:
            suites[context] = SuiteInput(state=status.get("state", ""))
    return suites


def find_suite_runs(repo: str, sha: str, token: str) -> dict[str, int]:
    """The newest workflow run per PR CI workflow on this SHA."""
    runs = with_retry(
        lambda: gh_request(f"{API_ROOT}/repos/{repo}/actions/runs?head_sha={sha}&per_page=100", token),
        fail_open=False,
        what="workflow runs",
    )
    newest: dict[str, int] = {}
    for run in runs.get("workflow_runs", []):
        for context, path in SUITE_PATHS.items():
            if run.get("path") == path and context not in newest:
                newest[context] = run["id"]
    return newest


def download_artifact_zip(repo: str, artifact_id: int, token: str) -> bytes:
    request = urllib.request.Request(
        f"{API_ROOT}/repos/{repo}/actions/artifacts/{artifact_id}/zip",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def read_artifact_json(repo: str, run_id: int, name: str, token: str, *, exact: bool = False) -> dict | None:
    """The newest matching artifact JSON on this run, or None."""
    try:
        data = with_retry(
            lambda: gh_request(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100", token),
            fail_open=False,
            what=f"artifacts of run {run_id}",
        )
    except Exception as error:  # noqa: BLE001 - a red suite's verdict must stay computable
        print(f"::warning::could not list artifacts of run {run_id} ({error}).")
        return None
    for artifact in reversed(data.get("artifacts", [])):
        artifact_name = artifact.get("name", "")
        matched = artifact_name == name if exact else artifact_name.startswith(name)
        if not matched or artifact.get("expired"):
            continue
        try:
            archive = zipfile.ZipFile(io.BytesIO(download_artifact_zip(repo, artifact["id"], token)))
            member = next(n for n in archive.namelist() if n.endswith(".json"))
            return json.loads(archive.read(member))
        except Exception as error:  # noqa: BLE001 - keep the verdict computable
            print(f"::warning::could not read artifact {artifact_name} of run {run_id} ({error}).")
            return None
    return None


def attach_suite_results(
    repo: str,
    suites: dict[str, SuiteInput],
    run_ids: dict[str, int],
    token: str,
) -> dict | None:
    """Fill each suite's packaged reason; return the newest context facts.

    Each PR CI workflow uploads ``ci-gate-result-<run_id>`` (the old
    comment-bot contract, plus a ``status_context`` field) and its
    selection job uploads ``ci-gate-context`` with the path categories the
    verdict needs. Facts follow FACTS_PRIORITY because every ``/ci run``
    re-selects in pr_ci_e2e, making that snapshot the authoritative view.
    """
    facts_by_suite: dict[str, dict] = {}
    for context in SUITE_ORDER:
        run_id = run_ids.get(context)
        if run_id is None:
            continue
        result = read_artifact_json(repo, run_id, RESULT_ARTIFACT_PREFIX, token)
        if result and context in suites and not suites[context].reason:
            suites[context].reason = (result.get("reason") or "").strip()
        facts = read_artifact_json(repo, run_id, CONTEXT_ARTIFACT, token, exact=True)
        if facts:
            facts_by_suite[context] = facts
    for context in FACTS_PRIORITY:
        if context in facts_by_suite:
            return facts_by_suite[context]
    return None


def resolve_pull(repo: str, token: str, sha: str, head_branch: str) -> dict | None:
    """The unique open PR for this head SHA (fork PRs included)."""
    from refresh_ci_gate import resolve_review_pull  # local import: reused, not duplicated

    try:
        return resolve_review_pull(repo, token, sha, head_branch)
    except (OSError, ValueError) as error:
        print(f"::error::Could not resolve the pull request for {sha}: {error}")
        return None


def current_pull(repo: str, token: str, pr_number: int) -> dict | None:
    try:
        return gh_request(f"{API_ROOT}/repos/{repo}/pulls/{pr_number}", token)
    except Exception as error:  # noqa: BLE001 - caller applies the fail-closed policy
        print(f"::error::Could not read PR {pr_number} ({error}).")
        return None


def verify_waiver(pull: dict, repo_url: str, token: str) -> tuple[bool, str]:
    """Re-verify the revert CI waiver against live API state.

    The /ci skip command handler is UX only; the gate re-checks every
    condition here (revert title, label presence, label author permission,
    protected paths) exactly like the old check-revert-waiver job did, so
    a stale or forged grant cannot reach the verdict.
    """
    title = (pull.get("title") or "").casefold()
    if "[revert]" not in title and not title.startswith('revert "'):
        return False, "the PR is not a revert."
    if revert_waiver.skip_ci_label(pull) is None:
        return False, "the skip_ci label is not on the PR."
    try:
        event = revert_waiver.active_label_event(repo_url, token, pull["number"])
        if not event or not revert_waiver.label_actor_has_write_access(repo_url, token, event):
            return False, "the skip_ci label was not applied by a write+ user."
        _, protected_paths = revert_waiver.inspect_pr_paths(f"{repo_url}/pulls/{pull['number']}", token, pull)
        if protected_paths:
            return False, "the PR touches protected paths under .github/."
    except (OSError, ValueError, KeyError, TypeError) as error:
        return False, f"the waiver could not be verified ({error})."
    return True, ""


def read_nightly_label(repo: str, pr_number: int, token: str) -> tuple[bool, bool]:
    """Whether nightly-failure is set; second value reports a failed read."""
    try:
        labels = with_retry(
            lambda: gh_request(f"{API_ROOT}/repos/{repo}/issues/{pr_number}/labels?per_page=100", token),
            fail_open=False,
            what="PR labels",
        )
    except Exception:
        return False, True
    return any(label.get("name") == "nightly-failure" for label in labels or []), False


def run_codeowners_checks(pr_number: int) -> tuple[bool, list[str]]:
    """Run codeowner_gate.py's two checks; return (ok, reasons).

    The caller checked out the base branch into the workspace, so the
    CODEOWNERS rules and the script are the trusted base-branch copies -
    matching the old gate job. Output files land in RUNNER_TEMP through
    the env vars the caller's step defined.
    """
    reasons: list[str] = []
    ok = True
    for subcommand, marker in (
        ("check-coverage", "CODEOWNERS coverage health check failed"),
        ("check-approvals", "CODEOWNERS approval gate failed"),
    ):
        completed = subprocess.run(
            [sys.executable, ".github/workflows/scripts/codeowner_gate.py", subcommand, "--pr", str(pr_number)],
            check=False,
        )
        if completed.returncode != 0:
            ok = False
            reasons.append(
                f"{marker}: see the gate run log for which files need attention"
                " (missing owners, missing owner approvals, or stale rules)."
            )
    temp_dir = Path(os.environ.get("RUNNER_TEMP", "."))
    failures = temp_dir / "approval_failures.txt"
    if failures.exists():
        missing = [line for line in failures.read_text(encoding="utf-8").splitlines() if line.strip()]
        if missing:
            reasons.append(
                "Files still missing owner approval:\n" + "\n".join(f"  - {line}" for line in missing)
            )
    return ok, reasons


def write_status(repo: str, sha: str, verdict: GateVerdict, target_url: str, token: str) -> None:
    gh_request(
        f"{API_ROOT}/repos/{repo}/statuses/{sha}",
        token,
        {
            "state": verdict.state,
            "context": GATE_CONTEXT,
            "description": verdict.description,
            "target_url": target_url,
        },
        method="POST",
    )


def render_report(verdict: GateVerdict, gate: GateInput, target_url: str) -> str:
    """The PR comment the gate keeps updated in place."""
    icon = {"success": "TIP", "failure": "CAUTION", "pending": "NOTE"}[verdict.state]
    lines = [
        REPORT_MARKER,
        "***",
        f"> [!{icon}]",
        f"> **🤖 vLLM Ascend Bot** · ci-gate: **{verdict.state}** - {verdict.description}",
        ">",
    ]
    rows = ["| Suite | Status |", "| --- | --- |"]
    for context in verdict.required:
        state = verdict.suite_states.get(context) or "not run"
        rows.append(f"| `{context}` | {state} |")
    if gate.waiver_verified:
        rows.append("| revert waiver | verified |")
    if gate.nightly_failure:
        rows.append("| nightly-failure label | set |")
    lines.extend(rows)
    lines.append(">")
    if verdict.reasons:
        lines.append("**Problems:**")
        lines.append("")
        for reason in verdict.reasons:
            lines.append(f"- {reason}")
        lines.append("")
    lines.append(
        f"Details: [gate run]({target_url}). Re-evaluated on every CI-suite"
        " completion, review, `/ci run`, `/ci skip` and `/ci ignore-owner`."
    )
    return "\n".join(lines)


def post_or_update_report(repo: str, pr_number: int, body: str, token: str) -> None:
    """Update the bot's previous report comment, or create it once."""
    comments = gh_request(f"{API_ROOT}/repos/{repo}/issues/{pr_number}/comments?per_page=100", token)
    for comment in comments or []:
        if REPORT_MARKER in (comment.get("body") or ""):
            gh_request(
                f"{API_ROOT}/repos/{repo}/issues/comments/{comment['id']}",
                token,
                {"body": body},
                method="PATCH",
            )
            return
    gh_request(f"{API_ROOT}/repos/{repo}/issues/{pr_number}/comments", token, {"body": body}, method="POST")


def gather_and_evaluate(repo: str, pr_number: int, sha: str, target_url: str, token: str) -> int:
    """Collect live state, compute the verdict, write status and report."""
    pull = current_pull(repo, token, pr_number)
    if pull is None or pull.get("state") != "open" or pull.get("head", {}).get("sha") != sha:
        print("::notice::The PR is closed or its head moved on; skipping gate evaluation.")
        return 0

    suites = get_suite_statuses(repo, sha, token)
    labels = {label.get("name", "") for label in pull.get("labels", [])}
    # Ownership guard (see module docstring): leave PRs the new flow does
    # not own untouched, including release-branch PRs on the old flow.
    if not gate_owns_pr(suites, labels):
        print(
            "::notice::No PR CI suite status exists on this commit and there is no"
            " skip_ci waiver to evaluate; the commit-status gate does not own this"
            " PR yet. Comment /ci run to start it. Nothing written."
        )
        return 0

    run_ids = find_suite_runs(repo, sha, token)
    facts = attach_suite_results(repo, suites, run_ids, token)
    nightly_failure, nightly_check_failed = read_nightly_label(repo, pr_number, token)
    waiver_ok, waiver_why = verify_waiver(pull, f"{API_ROOT}/repos/{repo}", token)
    codeowners_ok, codeowners_reasons = run_codeowners_checks(pr_number)

    gate = GateInput(
        labels=labels,
        suites=suites,
        context_facts=facts,
        nightly_failure=nightly_failure,
        nightly_check_failed=nightly_check_failed,
        waiver_verified=waiver_ok,
        waiver_ineligible_reason=waiver_why,
        codeowners_ok=codeowners_ok,
        codeowners_reasons=codeowners_reasons,
    )
    verdict = build_verdict(gate)
    write_status(repo, sha, verdict, target_url, token)
    print(f"ci-gate {verdict.state}: {verdict.description}")
    for reason in verdict.reasons:
        print(f"::error::{reason}")
    report = render_report(verdict, gate, target_url)
    post_or_update_report(repo, pr_number, report, token)
    return 0 if verdict.state != "failure" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, help="The PR number, when the caller already resolved it.")
    parser.add_argument("--head-sha", required=True, help="The PR head SHA to evaluate.")
    parser.add_argument("--head-branch", default="", help="PR head branch; resolves the PR when --pr is absent.")
    parser.add_argument("--target-url", default="", help="URL the commit status points at.")
    args = parser.parse_args(argv)
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    target_url = args.target_url or (
        f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}"
        f"/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    )
    try:
        pr_number = args.pr
        if pr_number is None:
            pull = resolve_pull(repo, token, args.head_sha, args.head_branch)
            if pull is None:
                print("::notice::No unique open PR matches this commit; nothing to evaluate.")
                return 0
            pr_number = pull["number"]
        return gather_and_evaluate(repo, pr_number, args.head_sha, target_url, token)
    except Exception as error:  # noqa: BLE001 - a broken evaluation must show as a red run
        print(f"::error::ci-gate evaluation failed: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
