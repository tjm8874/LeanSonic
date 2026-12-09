#!/usr/bin/env python3
"""Gate 1 — Independent Lean 4 Kernel Re-Verification (`ci/verify_independent_kernels.py`, Issue #635).

Replays the entire pure-proof LeanSonic environment (`LeanSonic.AllProofs`) through TWO
independent kernel checkers bundled with Lean 4.36.0:
1. `leanchecker LeanSonic.AllProofs` (clean-environment kernel replay)
2. `leanexport LeanSonic.AllProofs` -> `con-ron --verified` (independent formally-verified Rust checker)

Fails closed if either checker is missing, exits non-zero, times out, or fails to accept
all exported declarations.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

RE_CONRON_ACCEPTED = re.compile(r"con-ron:\s+accepted\s+(\d+)\s+declarations\s+\(--verified\)")


def run_checked(
    cmd: list[str],
    cwd: pathlib.Path,
    timeout_s: int,
    stdout_path: pathlib.Path | None = None,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        if stdout_path is not None:
            with stdout_path.open("w", encoding="utf-8") as fh:
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd),
                    stdout=fh,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            return (proc.returncode, "", proc.stderr, time.monotonic() - t0)
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return (proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0)
    except FileNotFoundError as exc:
        return (127, "", f"missing executable: {exc}", time.monotonic() - t0)
    except subprocess.TimeoutExpired:
        return (124, "", f"timed out after {timeout_s}s", time.monotonic() - t0)


def verify_kernels(
    spec_dir: pathlib.Path,
    module_name: str = "LeanSonic.AllProofs",
    jobs: int | None = None,
    timeout_s: int = 900,
    leanchecker_bin: str = "leanchecker",
    leanexport_bin: str = "leanexport",
    conron_bin: str = "con-ron",
) -> tuple[bool, str]:
    worker_jobs = jobs or min(max(os.cpu_count() or 2, 1), 8)

    # 1. Independent replay via `leanchecker`
    rc1, out1, err1, dt1 = run_checked(
        ["lake", "env", leanchecker_bin, module_name],
        cwd=spec_dir,
        timeout_s=timeout_s,
    )
    if rc1 != 0:
        return (
            False,
            f"leanchecker failed (rc={rc1}, {dt1:.2f}s): {(err1 or out1).strip()}",
        )

    # 2. Independent verified Rust checker via `leanexport` -> `con-ron --verified`
    with tempfile.TemporaryDirectory(prefix="leansonic_conron_") as tmpdir:
        ndjson_path = pathlib.Path(tmpdir) / "all_proofs.ndjson"
        rc2, _, err2, dt2 = run_checked(
            ["lake", "env", leanexport_bin, module_name],
            cwd=spec_dir,
            timeout_s=timeout_s,
            stdout_path=ndjson_path,
        )
        if rc2 != 0 or not ndjson_path.is_file() or ndjson_path.stat().st_size == 0:
            return (
                False,
                f"leanexport failed (rc={rc2}, {dt2:.2f}s): {err2.strip()}",
            )

        rc3, out3, err3, dt3 = run_checked(
            ["lake", "env", conron_bin, "--verified", f"--jobs={worker_jobs}", str(ndjson_path)],
            cwd=spec_dir,
            timeout_s=timeout_s,
        )
        combined = f"{out3}\n{err3}"
        m = RE_CONRON_ACCEPTED.search(combined)
        if rc3 != 0 or not m:
            return (
                False,
                f"con-ron --verified failed (rc={rc3}, {dt3:.2f}s): {combined.strip()}",
            )
        decls = int(m.group(1))
        return (
            True,
            f"leanchecker={dt1:.2f}s, leanexport={dt2:.2f}s, "
            f"con-ron --verified ({decls} declarations, jobs={worker_jobs})={dt3:.2f}s",
        )


def run_self_test(spec_dir: pathlib.Path) -> int:
    ok, msg = verify_kernels(
        spec_dir,
        leanchecker_bin="nonexistent_leanchecker_binary_for_test",
        timeout_s=10,
    )
    assert not ok, "Missing independent kernel binary MUST fail closed"
    print(f"[PASS] Independent kernel self-test: missing-kernel negative case failed closed ({msg}).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 Independent Lean 4 Kernel Re-Verification")
    parser.add_argument("--module", default="LeanSonic.AllProofs", help="Lean root module to verify")
    parser.add_argument("--jobs", type=int, default=None, help="con-ron worker threads")
    parser.add_argument("--timeout", type=int, default=900, help="Per-step timeout in seconds")
    parser.add_argument("--self-test", action="store_true", help="Run fail-closed negative self-test")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    spec_dir = repo_root / "spec"

    if args.self_test:
        return run_self_test(spec_dir)

    ok, msg = verify_kernels(
        spec_dir,
        module_name=args.module,
        jobs=args.jobs,
        timeout_s=args.timeout,
    )
    if not ok:
        print(f"[FAIL] Gate 1 independent kernel check: {msg}", file=sys.stderr)
        return 1
    print(f"[PASS] Gate 1 independent kernels accepted {args.module}: {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
