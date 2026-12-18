#!/usr/bin/env python3
"""Gate 0 — Immutable Trust Core Guard (`ci/check_immutable_core.py`).

Prevents autonomous coding agents from modifying the formal specification core,
CI verification gates, GitHub workflows, or benchmark golden baselines
(Reward-Hacking & Self-Hosted Runner Escalation Defense).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

IMMUTABLE_PREFIXES = (
    "CODEOWNERS",
    "spec/LeanSonic/Axioms.lean",
    "spec/theorem_locks.json",
    "spec/LeanSonic/Core/",
    "spec/LeanSonic/Policy/",
    "spec/LeanSonic/Export/",
    "evidence/",
    "ci/",
    ".github/",
    "benches/goldens/",
)


def is_immutable_path(path: str, prefixes: tuple[str, ...] = IMMUTABLE_PREFIXES) -> bool:
    norm = path.strip().removeprefix("./")
    return any(norm == p.rstrip("/") or norm.startswith(p) for p in prefixes)


def _git_out(args: list[str], cwd: Path | None = None) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        stderr=subprocess.DEVNULL,
    )


def _resolve_ref(ref: str, cwd: Path | None = None) -> str | None:
    try:
        sha = _git_out(["rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=cwd).strip()
        return sha or None
    except subprocess.CalledProcessError:
        return None


def _parse_immutable_prefixes_source(source: str) -> tuple[str, ...] | None:
    """Safely extract `IMMUTABLE_PREFIXES` string tuple via `ast.parse` (zero `exec`/`eval`)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IMMUTABLE_PREFIXES":
                    try:
                        val = ast.literal_eval(node.value)
                    except (ValueError, SyntaxError):
                        return None
                    if isinstance(val, (tuple, list)) and all(isinstance(x, str) for x in val):
                        return tuple(val)
    return None


def load_immutable_prefixes_from_ref(
    git_ref: str, cwd: Path | None = None
) -> tuple[str, ...] | None:
    """Read `IMMUTABLE_PREFIXES` from `ci/check_immutable_core.py` at `git_ref`."""
    try:
        src = _git_out(["show", f"{git_ref}:ci/check_immutable_core.py"], cwd=cwd)
    except subprocess.CalledProcessError:
        return None
    return _parse_immutable_prefixes_source(src)


def changed_files(base_ref: str, head_ref: str, cwd: Path | None = None) -> list[str]:
    out = _git_out(["diff", "--name-only", f"{base_ref}...{head_ref}"], cwd=cwd)
    return [line.strip() for line in out.splitlines() if line.strip()]


def evaluate_gate0(
    base_ref: str,
    head_ref: str,
    *,
    live_base_ref: str | None = None,
    human_override: bool = False,
    cwd: Path | None = None,
    current_prefixes: tuple[str, ...] = IMMUTABLE_PREFIXES,
) -> tuple[int, dict[str, object]]:
    """Evaluate Gate 0 against `base_ref...head_ref` AND (when supplied) updated `live_base_ref`
    rules (`#990`), ensuring PRs evaluated against a stale base cannot bypass newly added
    `IMMUTABLE_PREFIXES` without re-evaluation + `human-core-override`.
    """
    base_prefixes = load_immutable_prefixes_from_ref(base_ref, cwd=cwd)
    live_prefixes: tuple[str, ...] | None = None
    live_sha: str | None = None
    base_sha = _resolve_ref(base_ref, cwd=cwd)

    all_files = set(changed_files(base_ref, head_ref, cwd=cwd))
    eff_set: set[str] = set(current_prefixes)
    if base_prefixes is not None:
        eff_set.update(base_prefixes)

    if live_base_ref:
        live_sha = _resolve_ref(live_base_ref, cwd=cwd)
        if live_sha:
            live_prefixes = load_immutable_prefixes_from_ref(live_sha, cwd=cwd)
            if live_prefixes is not None:
                eff_set.update(live_prefixes)
            if live_sha != base_sha:
                all_files.update(changed_files(live_sha, head_ref, cwd=cwd))

    eff_prefixes = tuple(sorted(eff_set))
    touched = sorted(p for p in all_files if is_immutable_path(p, eff_prefixes))

    added_prefixes: list[str] = []
    newly_protected: list[str] = []
    if base_prefixes is not None and live_prefixes is not None:
        added_prefixes = sorted(set(live_prefixes) - set(base_prefixes))
        newly_protected = [
            p
            for p in touched
            if is_immutable_path(p, live_prefixes) and not is_immutable_path(p, base_prefixes)
        ]

    info: dict[str, object] = {
        "touched": touched,
        "added_prefixes": added_prefixes,
        "newly_protected": newly_protected,
        "live_base_sha": live_sha,
    }
    if touched and not human_override:
        return 1, info
    return 0, info


def _run_stale_base_regression_self_test() -> None:
    """Issue #990 regression: a PR passing under an old base (`B0` without `evidence/`) MUST fail
    closed once `main` (`B1`) adds `evidence/` to `IMMUTABLE_PREFIXES`, unless `--human-override`
    is set; a docs-only PR off `B0` MUST continue to pass."""
    old_guard = (
        "IMMUTABLE_PREFIXES = (\n"
        '    "CODEOWNERS",\n'
        '    "ci/",\n'
        ")\n"
    )
    new_guard = (
        "IMMUTABLE_PREFIXES = (\n"
        '    "CODEOWNERS",\n'
        '    "evidence/",\n'
        '    "ci/",\n'
        ")\n"
    )
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", *args], cwd=str(repo), text=True, stderr=subprocess.DEVNULL
            ).strip()

        git("init", "-b", "main")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")

        (repo / "ci").mkdir()
        (repo / "ci" / "check_immutable_core.py").write_text(old_guard, encoding="utf-8")
        git("add", "ci/check_immutable_core.py")
        git("commit", "-m", "base without evidence")
        b0 = git("rev-parse", "HEAD")

        # Branch 1: PR modifying `evidence/receipt.json` (allowed under B0 old rules!)
        git("checkout", "-b", "pr-evidence", b0)
        (repo / "evidence").mkdir()
        (repo / "evidence" / "receipt.json").write_text("{}\n", encoding="utf-8")
        git("add", "evidence/receipt.json")
        git("commit", "-m", "add evidence receipt")
        pr_ev = git("rev-parse", "HEAD")

        # Branch 2: Docs-only PR off B0 (control)
        git("checkout", "-b", "pr-docs", b0)
        (repo / "docs").mkdir()
        (repo / "docs" / "note.md").write_text("hello\n", encoding="utf-8")
        git("add", "docs/note.md")
        git("commit", "-m", "docs only")
        pr_docs = git("rev-parse", "HEAD")

        # Advance main to B1 adding `evidence/` to IMMUTABLE_PREFIXES (like PR #975)
        git("checkout", "main")
        (repo / "ci" / "check_immutable_core.py").write_text(new_guard, encoding="utf-8")
        git("add", "ci/check_immutable_core.py")
        git("commit", "-m", "protect evidence/")

        # Under old rules alone (stale base, no live-base), `pr-evidence` would have passed:
        rc_old, info_old = evaluate_gate0(
            b0, pr_ev, live_base_ref=None, human_override=False, cwd=repo, current_prefixes=("CODEOWNERS", "ci/")
        )
        assert rc_old == 0 and info_old["touched"] == [], (rc_old, info_old)

        # With live-base `main`, `pr-evidence` MUST fail closed without override!
        rc_new, info_new = evaluate_gate0(
            b0, pr_ev, live_base_ref="main", human_override=False, cwd=repo, current_prefixes=("CODEOWNERS", "ci/")
        )
        assert rc_new == 1, (rc_new, info_new)
        assert info_new["touched"] == ["evidence/receipt.json"], info_new
        assert info_new["newly_protected"] == ["evidence/receipt.json"], info_new
        assert info_new["added_prefixes"] == ["evidence/"], info_new

        # With explicit `--human-override`, `pr-evidence` passes:
        rc_ovr, _ = evaluate_gate0(
            b0, pr_ev, live_base_ref="main", human_override=True, cwd=repo, current_prefixes=("CODEOWNERS", "ci/")
        )
        assert rc_ovr == 0

        # Control: docs-only PR off stale B0 passes even after `main` adds `evidence/`:
        rc_doc, info_doc = evaluate_gate0(
            b0, pr_docs, live_base_ref="main", human_override=False, cwd=repo, current_prefixes=("CODEOWNERS", "ci/")
        )
        assert rc_doc == 0 and info_doc["touched"] == [], (rc_doc, info_doc)


ZERO_SHA = "0" * 40
OVERRIDE_LABEL = "human-core-override"
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SAFE_ERR_RE = re.compile(r"^[a-z0-9_]+$")


class PushOverrideQueryError(RuntimeError):
    """Non-secret, categorized failure while querying associated merged PRs for Gate 0."""

    def __init__(self, error_kind: str) -> None:
        safe_kind = error_kind if _SAFE_ERR_RE.match(error_kind) else "query_failed"
        super().__init__(safe_kind)
        self.error_kind = safe_kind


def evaluate_commit_pulls_override(
    pulls_payload: object,
    *,
    target_base_ref: str = "main",
    override_label: str = OVERRIDE_LABEL,
) -> tuple[str, dict[str, object]]:
    """Classify a GitHub `/commits/{sha}/pulls` JSON payload without leaking payload contents.

    Returns `(status, detail)` where `status` is one of:
    - `"approved"`: valid payload with >=1 merged PR into `target_base_ref` carrying `override_label`
    - `"not_approved"`: valid payload with 0 qualifying merged PRs
    - `"query_error"`: malformed payload shape (fail closed)
    """
    if not isinstance(pulls_payload, list):
        return "query_error", {"error_kind": "invalid_payload_shape", "matched_prs": []}

    matched_prs: list[int] = []
    for item in pulls_payload:
        if not isinstance(item, dict):
            return "query_error", {"error_kind": "invalid_payload_item", "matched_prs": []}
        merged_at = item.get("merged_at")
        base = item.get("base")
        labels = item.get("labels")
        if not isinstance(merged_at, str) or not merged_at.strip():
            continue
        if not isinstance(base, dict) or base.get("ref") != target_base_ref:
            continue
        if not isinstance(labels, list):
            continue
        has_label = any(
            isinstance(lbl, dict) and lbl.get("name") == override_label
            for lbl in labels
        )
        if has_label:
            pr_num = item.get("number")
            if isinstance(pr_num, int):
                matched_prs.append(pr_num)
            else:
                matched_prs.append(0)

    if matched_prs:
        return "approved", {"error_kind": None, "matched_prs": sorted(matched_prs)}
    return "not_approved", {"error_kind": None, "matched_prs": []}


def fetch_commit_pulls_github_api(
    repo: str,
    commit_sha: str,
    *,
    api_url: str | None = None,
    token: str | None = None,
    timeout_s: float = 15.0,
    max_attempts: int = 3,
    retry_delay_s: float = 2.0,
) -> object:
    """Query `GET /repos/{repo}/commits/{commit_sha}/pulls` via Python stdlib HTTPS.

    Uses zero external CLI binaries (works identically on self-hosted runners without `gh`
    and GitHub-hosted runners). Raises `PushOverrideQueryError` with a sanitized non-secret
    `error_kind` on any failure.
    """
    if not _REPO_RE.match(repo) or not _SHA_RE.match(commit_sha):
        raise PushOverrideQueryError("invalid_query_args")
    base_url = (api_url or os.environ.get("GITHUB_API_URL") or "https://api.github.com").rstrip("/")
    if not base_url.startswith("https://"):
        raise PushOverrideQueryError("invalid_api_url")

    auth_token = token if token is not None else (
        os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    )
    url = f"{base_url}/repos/{repo}/commits/{commit_sha}/pulls"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "leansonic-gate0-audit",
    }
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    last_err = "query_failed"
    for attempt in range(1, max(1, max_attempts) + 1):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                raise PushOverrideQueryError("invalid_json") from exc
        except PushOverrideQueryError:
            raise
        except urllib.error.HTTPError as exc:
            code = int(getattr(exc, "code", 0) or 0)
            last_err = f"http_status_{code}" if code > 0 else "http_error"
            if code in (429, 500, 502, 503, 504) and attempt < max_attempts:
                time.sleep(retry_delay_s)
                continue
            raise PushOverrideQueryError(last_err) from exc
        except TimeoutError as exc:
            last_err = "timeout"
            if attempt < max_attempts:
                time.sleep(retry_delay_s)
                continue
            raise PushOverrideQueryError(last_err) from exc
        except urllib.error.URLError as exc:
            last_err = "network_error"
            if attempt < max_attempts:
                time.sleep(retry_delay_s)
                continue
            raise PushOverrideQueryError(last_err) from exc
        except OSError as exc:
            last_err = "os_error"
            if attempt < max_attempts:
                time.sleep(retry_delay_s)
                continue
            raise PushOverrideQueryError(last_err) from exc

    raise PushOverrideQueryError(last_err)


def resolve_push_pr_override(
    repo: str,
    commit_sha: str,
    *,
    target_base_ref: str = "main",
    override_label: str = OVERRIDE_LABEL,
    fetcher: Callable[[str, str], object] | None = None,
) -> tuple[str, dict[str, object]]:
    """Resolve whether `commit_sha` belongs to a merged PR into `target_base_ref` with `override_label`."""
    query_fn = fetcher or fetch_commit_pulls_github_api
    try:
        payload = query_fn(repo, commit_sha)
    except PushOverrideQueryError as exc:
        return "query_error", {"error_kind": exc.error_kind, "matched_prs": []}
    except subprocess.CalledProcessError as exc:
        code = max(1, int(exc.returncode))
        return "query_error", {"error_kind": f"command_exit_{code}", "matched_prs": []}
    except FileNotFoundError:
        return "query_error", {"error_kind": "command_not_found", "matched_prs": []}
    except TimeoutError:
        return "query_error", {"error_kind": "timeout", "matched_prs": []}
    except Exception:
        return "query_error", {"error_kind": "unexpected_query_error", "matched_prs": []}

    return evaluate_commit_pulls_override(
        payload,
        target_base_ref=target_base_ref,
        override_label=override_label,
    )


def evaluate_push_gate0_with_pr_lookup(
    push_before: str,
    push_head: str,
    *,
    ref_name: str = "",
    live_base_ref: str | None = None,
    human_override: bool = False,
    override_repo: str | None = None,
    override_base_ref: str = "main",
    fetcher: Callable[[str, str], object] | None = None,
    cwd: Path | None = None,
    current_prefixes: tuple[str, ...] = IMMUTABLE_PREFIXES,
) -> tuple[int, dict[str, object]]:
    """Run #1124 push Gate 0 diff audit and, only when Immutable Core files were touched without
    an explicit `--human-override`, resolve merged-PR override status via a single shared path (#1148)."""
    rc, info = evaluate_push_gate0(
        push_before,
        push_head,
        ref_name=ref_name,
        live_base_ref=live_base_ref,
        human_override=human_override,
        cwd=cwd,
        current_prefixes=current_prefixes,
    )
    info = dict(info)
    if rc == 0:
        info["override_status"] = "explicit_override" if human_override else "not_needed"
        info["override_error_kind"] = None
        info["matched_prs"] = []
        return 0, info

    if not override_repo:
        info["override_status"] = "not_checked"
        info["override_error_kind"] = None
        info["matched_prs"] = []
        return 1, info

    status, detail = resolve_push_pr_override(
        override_repo,
        push_head,
        target_base_ref=override_base_ref,
        fetcher=fetcher,
    )
    info["override_status"] = status
    info["override_error_kind"] = detail.get("error_kind")
    info["matched_prs"] = detail.get("matched_prs", [])
    if status == "approved":
        rc_ovr, info_ovr = evaluate_push_gate0(
            push_before,
            push_head,
            ref_name=ref_name,
            live_base_ref=live_base_ref,
            human_override=True,
            cwd=cwd,
            current_prefixes=current_prefixes,
        )
        merged_info = dict(info_ovr)
        merged_info["override_status"] = "approved"
        merged_info["override_error_kind"] = None
        merged_info["matched_prs"] = detail.get("matched_prs", [])
        return rc_ovr, merged_info

    return 1, info


def evaluate_push_gate0(
    push_before: str,
    push_head: str,
    *,
    ref_name: str = "",
    live_base_ref: str | None = None,
    human_override: bool = False,
    cwd: Path | None = None,
    current_prefixes: tuple[str, ...] = IMMUTABLE_PREFIXES,
) -> tuple[int, dict[str, object]]:
    """Evaluate Gate 0 on `push` events (`main` and `v*` tags, Issue #1124).

    - Tag pushes (`refs/tags/*`) arrive with an all-zero `before` SHA: resolve the parent
      of `push_head` (`<head>~1`) and audit `<head>~1...<head>`. Fail closed if no parent
      exists and the commit introduces Immutable Core paths without override.
    - Branch pushes with an all-zero `before` SHA (e.g. brand-new branch) fail closed
      unless `--human-override` is explicitly supplied.
    """
    is_tag = ref_name.startswith("refs/tags/")
    if not push_before or push_before == ZERO_SHA:
        if is_tag:
            parent = _resolve_ref(f"{push_head}~1", cwd=cwd)
            if not parent:
                if human_override:
                    return 0, {"touched": [], "added_prefixes": [], "newly_protected": [], "live_base_sha": None, "reason": "root_tag_override"}
                return 1, {"touched": ["<unverifiable-root-tag>"], "added_prefixes": [], "newly_protected": [], "live_base_sha": None, "reason": "root_tag_no_parent"}
            return evaluate_gate0(
                parent,
                push_head,
                live_base_ref=live_base_ref,
                human_override=human_override,
                cwd=cwd,
                current_prefixes=current_prefixes,
            )
        if human_override:
            return 0, {"touched": [], "added_prefixes": [], "newly_protected": [], "live_base_sha": None, "reason": "zero_before_override"}
        return 1, {
            "touched": ["<unverifiable-zero-before-push>"],
            "added_prefixes": [],
            "newly_protected": [],
            "live_base_sha": None,
            "reason": "zero_before_sha",
        }
    return evaluate_gate0(
        push_before,
        push_head,
        live_base_ref=live_base_ref,
        human_override=human_override,
        cwd=cwd,
        current_prefixes=current_prefixes,
    )


def _run_push_path_regression_self_test() -> None:
    """Issue #1124 regression: push events MUST audit Immutable Core diffs (fail closed on direct
    Immutable Core push or all-zero branch before-SHA; pass on docs-only push and clean tag push)."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", *args], cwd=str(repo), text=True, stderr=subprocess.DEVNULL
            ).strip()

        git("init", "-b", "main")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")

        (repo / "ci").mkdir()
        (repo / "docs").mkdir()
        (repo / "ci" / "check_immutable_core.py").write_text(
            'IMMUTABLE_PREFIXES = ("CODEOWNERS", "ci/", ".github/")\n', encoding="utf-8"
        )
        (repo / "docs" / "note.md").write_text("v1\n", encoding="utf-8")
        git("add", ".")
        git("commit", "-m", "init")
        c0 = git("rev-parse", "HEAD")

        # 1. Docs-only direct push -> PASS
        (repo / "docs" / "note.md").write_text("v2\n", encoding="utf-8")
        git("add", "docs/note.md")
        git("commit", "-m", "docs update")
        c1 = git("rev-parse", "HEAD")
        rc_docs, info_docs = evaluate_push_gate0(c0, c1, ref_name="refs/heads/main", cwd=repo)
        assert rc_docs == 0 and info_docs["touched"] == [], (rc_docs, info_docs)

        # 2. Tag push on docs-only commit (before = 000..0) -> PASS
        rc_tag_ok, info_tag_ok = evaluate_push_gate0(ZERO_SHA, c1, ref_name="refs/tags/v1.0.0", cwd=repo)
        assert rc_tag_ok == 0 and info_tag_ok["touched"] == [], (rc_tag_ok, info_tag_ok)

        # 3. Direct push touching ci/ without override -> FAIL (red control!)
        (repo / "ci" / "audit_sass.py").write_text("# tampered\n", encoding="utf-8")
        git("add", "ci/audit_sass.py")
        git("commit", "-m", "direct push immutable core")
        c2 = git("rev-parse", "HEAD")
        rc_bad, info_bad = evaluate_push_gate0(c1, c2, ref_name="refs/heads/main", cwd=repo)
        assert rc_bad == 1 and info_bad["touched"] == ["ci/audit_sass.py"], (rc_bad, info_bad)

        # 4. Tag push on Immutable Core commit without override -> FAIL
        rc_tag_bad, info_tag_bad = evaluate_push_gate0(ZERO_SHA, c2, ref_name="refs/tags/v1.0.1", cwd=repo)
        assert rc_tag_bad == 1 and info_tag_bad["touched"] == ["ci/audit_sass.py"], (rc_tag_bad, info_tag_bad)

        # 5. All-zero before SHA on branch push -> FAIL CLOSED
        rc_zero, info_zero = evaluate_push_gate0(ZERO_SHA, c1, ref_name="refs/heads/main", cwd=repo)
        assert rc_zero == 1 and info_zero["reason"] == "zero_before_sha", (rc_zero, info_zero)


def _run_push_override_lookup_regression_self_test() -> None:
    """Issue #1148 regression: verify all 4 fixed-input push override cases:
    1) merged PR into `main` bearing `human-core-override` -> approved (rc=0)
    2) merged PR into `main` without label -> not_approved (rc=1)
    3) unmerged PR into `main` bearing `human-core-override` -> not_approved (rc=1)
    4) query command/API failure -> query_error (rc=1, distinct from not_approved, no secret leak)
    Plus non-main base and docs-only short-circuit controls."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", *args], cwd=str(repo), text=True, stderr=subprocess.DEVNULL
            ).strip()

        git("init", "-b", "main")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")

        (repo / "ci").mkdir()
        (repo / "docs").mkdir()
        (repo / "ci" / "check_immutable_core.py").write_text(
            'IMMUTABLE_PREFIXES = ("CODEOWNERS", "ci/", ".github/")\n', encoding="utf-8"
        )
        (repo / "docs" / "note.md").write_text("v1\n", encoding="utf-8")
        git("add", ".")
        git("commit", "-m", "init")
        c0 = git("rev-parse", "HEAD")

        # Commit touching Immutable Core (`ci/`)
        (repo / "ci" / "audit_sass.py").write_text("# core update\n", encoding="utf-8")
        git("add", "ci/audit_sass.py")
        git("commit", "-m", "core change via merged PR #1141")
        c_core = git("rev-parse", "HEAD")

        # Commit touching docs only (control: must not query API)
        (repo / "docs" / "note.md").write_text("v2\n", encoding="utf-8")
        git("add", "docs/note.md")
        git("commit", "-m", "docs update")
        c_docs = git("rev-parse", "HEAD")

        # 1. Fixed input: merged PR #1141 into `main` with `human-core-override` -> APPROVED
        fixture_approved = [
            {
                "number": 1141,
                "merged_at": "2026-12-18T04:13:42Z",
                "base": {"ref": "main"},
                "labels": [{"name": "human-core-override"}],
            }
        ]
        rc1, info1 = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=lambda _r, _s: fixture_approved,
            cwd=repo,
        )
        assert rc1 == 0, (rc1, info1)
        assert info1["override_status"] == "approved", info1
        assert info1["matched_prs"] == [1141], info1

        # 2. Fixed input: merged PR into `main` WITHOUT `human-core-override` -> NOT_APPROVED
        fixture_no_label = [
            {
                "number": 1142,
                "merged_at": "2026-12-18T04:20:00Z",
                "base": {"ref": "main"},
                "labels": [{"name": "ci"}],
            }
        ]
        rc2, info2 = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=lambda _r, _s: fixture_no_label,
            cwd=repo,
        )
        assert rc2 == 1, (rc2, info2)
        assert info2["override_status"] == "not_approved", info2
        assert info2["override_error_kind"] is None, info2

        # 3. Fixed input: UNMERGED PR with `human-core-override` -> NOT_APPROVED
        fixture_unmerged = [
            {
                "number": 1143,
                "merged_at": None,
                "base": {"ref": "main"},
                "labels": [{"name": "human-core-override"}],
            }
        ]
        rc3, info3 = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=lambda _r, _s: fixture_unmerged,
            cwd=repo,
        )
        assert rc3 == 1, (rc3, info3)
        assert info3["override_status"] == "not_approved", info3
        assert info3["override_error_kind"] is None, info3

        # 4. Fixed input: query command/API failure -> QUERY_ERROR (fail closed, distinct from not_approved)
        def failing_cmd(_r: str, _s: str) -> object:
            raise subprocess.CalledProcessError(returncode=22, cmd=["gh", "api"], output="ghp_SECRET_TOKEN")

        rc4, info4 = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=failing_cmd,
            cwd=repo,
        )
        assert rc4 == 1, (rc4, info4)
        assert info4["override_status"] == "query_error", info4
        assert info4["override_error_kind"] == "command_exit_22", info4
        assert "SECRET" not in str(info4), info4

        # 4b. Fixed input: malformed JSON root / HTTP 503 -> QUERY_ERROR
        rc4b, info4b = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=lambda _r, _s: {"message": "Bad credentials"},
            cwd=repo,
        )
        assert rc4b == 1 and info4b["override_status"] == "query_error"
        assert info4b["override_error_kind"] == "invalid_payload_shape"

        def failing_http(_r: str, _s: str) -> object:
            raise PushOverrideQueryError("http_status_503")

        rc4c, info4c = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=failing_http,
            cwd=repo,
        )
        assert rc4c == 1 and info4c["override_status"] == "query_error"
        assert info4c["override_error_kind"] == "http_status_503"

        # 5. Control: merged PR targeting non-`main` base -> NOT_APPROVED
        fixture_other_base = [
            {
                "number": 1144,
                "merged_at": "2026-12-18T04:25:00Z",
                "base": {"ref": "staging"},
                "labels": [{"name": "human-core-override"}],
            }
        ]
        rc5, info5 = evaluate_push_gate0_with_pr_lookup(
            c0,
            c_core,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=lambda _r, _s: fixture_other_base,
            cwd=repo,
        )
        assert rc5 == 1 and info5["override_status"] == "not_approved"

        # 6. Control: docs-only push MUST pass without invoking override lookup
        def must_not_call(_r: str, _s: str) -> object:
            raise AssertionError("override fetcher should not be invoked for docs-only push")

        rc6, info6 = evaluate_push_gate0_with_pr_lookup(
            c_core,
            c_docs,
            ref_name="refs/heads/main",
            override_repo="tjm8874/LeanSonic",
            fetcher=must_not_call,
            cwd=repo,
        )
        assert rc6 == 0 and info6["override_status"] == "not_needed"


def run_self_test() -> int:
    assert is_immutable_path("spec/LeanSonic/Axioms.lean")
    assert is_immutable_path("spec/theorem_locks.json")
    assert is_immutable_path("spec/LeanSonic/Core/PerfBound.lean")
    assert is_immutable_path("spec/LeanSonic/Policy/ModelAndServingPolicy.lean")
    assert is_immutable_path("spec/LeanSonic/Export/PlanFfi.lean")
    assert is_immutable_path("evidence/qwen4_sol_map_bq_multi4_v320.v1.json")
    assert is_immutable_path("ci/audit_sass.py")
    assert is_immutable_path(".github/workflows/gate_blackwell_gpu.yml")
    assert is_immutable_path("benches/goldens/inkling2_mini_baseline.json")
    assert not is_immutable_path("spec/LeanSonic/Proofs/Inkling2Mini.lean")
    assert not is_immutable_path("crates/leansonic-core/src/kernels.rs")
    assert not is_immutable_path("kernels/moe_dual_regime.cu")
    _run_stale_base_regression_self_test()
    _run_push_path_regression_self_test()
    _run_push_override_lookup_regression_self_test()
    print(
        "[PASS] Gate 0 self-test: Immutable Trust Core path classifier, #990 stale-base, "
        "#1124 push audit & #1148 push PR override lookup verified."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 0 Immutable Trust Core Guard")
    parser.add_argument("--base", help="Base git ref/SHA")
    parser.add_argument("--head", default="HEAD", help="Head git ref/SHA")
    parser.add_argument(
        "--live-base",
        help="Live target branch ref (e.g. origin/main) whose updated IMMUTABLE_PREFIXES must also be enforced (#990)",
    )
    parser.add_argument(
        "--push-before",
        help="Push event before-SHA (enables #1124 push/tag Gate 0 evaluation)",
    )
    parser.add_argument(
        "--ref-name",
        default="",
        help="Git ref name for push evaluation (e.g. refs/heads/main or refs/tags/v3.5.0)",
    )
    parser.add_argument(
        "--push-override-repo",
        help="GitHub owner/repo to query for merged PR human-core-override approval on push events (#1148)",
    )
    parser.add_argument(
        "--push-override-base",
        default="main",
        help="Required base branch for merged PR push override approval (default: main)",
    )
    parser.add_argument(
        "--human-override",
        action="store_true",
        help="Explicit human owner override flag",
    )
    parser.add_argument("--self-test", action="store_true", help="Run unit self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.push_before is not None:
        rc, info = evaluate_push_gate0_with_pr_lookup(
            args.push_before,
            args.head,
            ref_name=args.ref_name,
            live_base_ref=args.live_base,
            human_override=args.human_override,
            override_repo=args.push_override_repo,
            override_base_ref=args.push_override_base,
        )
    elif not args.base:
        print("[FAIL] Gate 0: Neither --base nor --push-before supplied (use --self-test for unit checks).", file=sys.stderr)
        return 1
    else:
        rc, info = evaluate_gate0(
            args.base,
            args.head,
            live_base_ref=args.live_base,
            human_override=args.human_override,
        )
    touched: list[str] = info["touched"]  # type: ignore[assignment]
    newly_protected: list[str] = info["newly_protected"]  # type: ignore[assignment]
    added_prefixes: list[str] = info["added_prefixes"]  # type: ignore[assignment]
    override_status = info.get("override_status")
    override_error_kind = info.get("override_error_kind")
    matched_prs: list[int] = info.get("matched_prs", [])  # type: ignore[assignment]
    if rc != 0:
        print("[FAIL] Gate 0: Autonomous PR modified Immutable Trust Core files:", file=sys.stderr)
        for p in touched:
            print(f"  - {p}", file=sys.stderr)
        if newly_protected:
            print(
                f"[FAIL] Gate 0 (#990): Protection rules were updated on live base '{args.live_base}' "
                f"(added prefixes: {', '.join(added_prefixes)}); re-check requires `human-core-override`.",
                file=sys.stderr,
            )
        if override_status == "query_error":
            print(
                f"[FAIL] Gate 0 (#1148): push override lookup failed closed "
                f"(status=query_error, error_kind={override_error_kind}).",
                file=sys.stderr,
            )
        elif override_status == "not_approved":
            print(
                f"[FAIL] Gate 0 (#1148): push override not approved "
                f"(status=not_approved; no merged PR targeting '{args.push_override_base}' "
                f"with '{OVERRIDE_LABEL}').",
                file=sys.stderr,
            )
        return 1

    if touched and override_status == "approved":
        pr_list = ", ".join(f"#{n}" for n in matched_prs) if matched_prs else "merged PR"
        print(
            f"[PASS] Gate 0 (#1148): push override verified ({pr_list}, status=approved; "
            f"{len(touched)} Immutable Trust Core file(s))."
        )
    elif touched and args.human_override:
        print(
            f"[PASS] Gate 0: human-core-override acknowledged ({len(touched)} Immutable Trust Core file(s))."
        )
    else:
        print("[PASS] Gate 0: Mutable scope respected (0 Immutable Trust Core files modified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
