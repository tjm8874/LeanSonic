#!/usr/bin/env python3
"""Gate 0 — Immutable Trust Core Guard (`ci/check_immutable_core.py`).

Prevents autonomous coding agents from modifying the formal specification core,
CI verification gates, GitHub workflows, or benchmark golden baselines
(Reward-Hacking & Self-Hosted Runner Escalation Defense).
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
import tempfile
from pathlib import Path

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
    print("[PASS] Gate 0 self-test: Immutable Trust Core path classifier & #990 stale-base rule recheck verified.")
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
        "--human-override",
        action="store_true",
        help="Explicit human owner override flag",
    )
    parser.add_argument("--self-test", action="store_true", help="Run unit self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.base:
        print("[SKIP] No --base ref supplied; run with --self-test or --base <sha>.")
        return 0

    rc, info = evaluate_gate0(
        args.base,
        args.head,
        live_base_ref=args.live_base,
        human_override=args.human_override,
    )
    touched: list[str] = info["touched"]  # type: ignore[assignment]
    newly_protected: list[str] = info["newly_protected"]  # type: ignore[assignment]
    added_prefixes: list[str] = info["added_prefixes"]  # type: ignore[assignment]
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
        return 1

    if touched and args.human_override:
        print(
            f"[PASS] Gate 0: human-core-override acknowledged ({len(touched)} Immutable Trust Core file(s))."
        )
    else:
        print("[PASS] Gate 0: Mutable scope respected (0 Immutable Trust Core files modified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
