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
import shutil
import subprocess
import sys
import tempfile
import time

RE_CONRON_ACCEPTED = re.compile(r"con-ron:\s+accepted\s+(\d+)\s+declarations\s+\(--verified\)")
DEF_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local|scoped)\s+)*"
    r"(?:def|abbrev|structure|inductive|class|instance|opaque)\s+([A-Za-z0-9_.']+)"
)
LOCAL_INSTANCE_RE = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*local\s+instance\b")


def strip_lean_comments(text: str) -> list[tuple[int, str]]:
    """Strip Lean `--` line comments and nested `/- ... -/` block comments, preserving line numbers."""
    out: list[tuple[int, str]] = []
    depth = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        buf: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if depth > 0:
                if i + 1 < n and line[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                elif i + 1 < n and line[i : i + 2] == "-/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            else:
                if i + 1 < n and line[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                elif i + 1 < n and line[i : i + 2] == "--":
                    break
                else:
                    buf.append(line[i])
                    i += 1
        out.append((lineno, "".join(buf)))
    return out


def check_local_instance_and_symbol_shadowing(
    spec_dir: pathlib.Path,
    run_external_comparator: bool = False,
) -> tuple[bool, str, list[dict]]:
    """v0.8.0 symbol-isolated comparator & local instance shadowing audit (#739).

    1. Forbids `local instance` anywhere under `spec/LeanSonic/**/*.lean`.
    2. Extracts all trusted Spec symbols from `Axioms.lean`, `ConfigSchema.lean`,
       `Generated/*.lean`, `Core/*.lean`, `Policy/*.lean`, and `Export/*.lean`,
       and forbids redefining them in `Proofs/**/*.lean`.
    3. Optionally runs external `comparator` CLI when installed and requested.
    """
    pkg_dir = spec_dir / "LeanSonic"
    if not pkg_dir.is_dir():
        return (False, f"missing LeanSonic package dir: {pkg_dir}", [])

    trusted_files: list[pathlib.Path] = []
    for name in ("Axioms.lean", "ConfigSchema.lean"):
        fp = pkg_dir / name
        if fp.is_file():
            trusted_files.append(fp)
    for sub in ("Generated", "Core", "Policy", "Export"):
        sub_dir = pkg_dir / sub
        if sub_dir.is_dir():
            trusted_files.extend(sorted(sub_dir.glob("*.lean")))

    trusted_syms: dict[str, str] = {}
    for fp in trusted_files:
        for _, line in strip_lean_comments(fp.read_text(encoding="utf-8", errors="replace")):
            m = DEF_DECL_RE.match(line)
            if m:
                trusted_syms[m.group(1)] = fp.relative_to(pkg_dir).as_posix()

    findings: list[dict] = []
    files_scanned = 0
    for fp in sorted(pkg_dir.rglob("*.lean")):
        files_scanned += 1
        rel = fp.relative_to(pkg_dir).as_posix()
        for lineno, line in strip_lean_comments(fp.read_text(encoding="utf-8", errors="replace")):
            if LOCAL_INSTANCE_RE.match(line):
                findings.append({
                    "file": rel,
                    "line": lineno,
                    "rule": "local_instance_shadowing",
                    "detail": line.strip()[:120],
                })

    proofs_dir = pkg_dir / "Proofs"
    if proofs_dir.is_dir():
        for fp in sorted(proofs_dir.rglob("*.lean")):
            rel = fp.relative_to(pkg_dir).as_posix()
            for lineno, line in strip_lean_comments(fp.read_text(encoding="utf-8", errors="replace")):
                m = DEF_DECL_RE.match(line)
                if m and m.group(1) in trusted_syms:
                    findings.append({
                        "file": rel,
                        "line": lineno,
                        "rule": "symbol_shadowing",
                        "detail": f"Proof redefines trusted spec symbol `{m.group(1)}` (defined in {trusted_syms[m.group(1)]})",
                    })

    ext_note = ""
    if not findings and run_external_comparator and shutil.which("comparator") is not None:
        axioms_fp = pkg_dir / "Axioms.lean"
        all_proofs_fp = pkg_dir / "AllProofs.lean"
        if axioms_fp.is_file() and all_proofs_fp.is_file():
            rc, out, err, dt = run_checked(
                ["lake", "env", "comparator", str(axioms_fp), str(all_proofs_fp)],
                cwd=spec_dir,
                timeout_s=300,
            )
            if rc != 0:
                findings.append({
                    "file": "AllProofs.lean",
                    "line": 1,
                    "rule": "comparator_mismatch",
                    "detail": (err or out).strip()[:240],
                })
            else:
                ext_note = f", external comparator={dt:.2f}s"

    if findings:
        summary = "; ".join(f"[{f['rule']}] {f['file']}:{f['line']} {f['detail']}" for f in findings[:5])
        return (False, f"isolation audit failed ({len(findings)} violation(s)): {summary}", findings)

    return (
        True,
        f"symbol isolation clean ({len(trusted_syms)} trusted symbols across {len(trusted_files)} spec files, {files_scanned} files scanned, 0 local instance, 0 shadowing{ext_note})",
        [],
    )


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

    # 0. Symbol-isolated comparator & local instance shadowing audit (#739)
    iso_ok, iso_msg, _ = check_local_instance_and_symbol_shadowing(spec_dir)
    if not iso_ok:
        return (False, iso_msg)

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
            f"{iso_msg}; leanchecker={dt1:.2f}s, leanexport={dt2:.2f}s, "
            f"con-ron --verified ({decls} declarations, jobs={worker_jobs})={dt3:.2f}s",
        )


def run_self_test(spec_dir: pathlib.Path) -> int:
    # 1. Missing independent kernel binary MUST fail closed
    ok, msg = verify_kernels(
        spec_dir,
        leanchecker_bin="nonexistent_leanchecker_binary_for_test",
        timeout_s=10,
    )
    assert not ok, "Missing independent kernel binary MUST fail closed"

    # 2. Symbol-isolated comparator & local instance shadowing negative tests (#739)
    with tempfile.TemporaryDirectory(prefix="leansonic_iso_selftest_") as td:
        root = pathlib.Path(td)
        pkg = root / "LeanSonic"
        proofs = pkg / "Proofs"
        proofs.mkdir(parents=True)
        (pkg / "Axioms.lean").write_text("def trustedBudget : Nat := 100\n", encoding="utf-8")
        (proofs / "Clean.lean").write_text("theorem ok : True := by trivial\n", encoding="utf-8")
        iso_ok, iso_msg, _ = check_local_instance_and_symbol_shadowing(root)
        assert iso_ok, f"Clean isolation fixture should pass, got: {iso_msg}"

        # Inject local instance shadowing
        (proofs / "BadLocalInst.lean").write_text("local instance : Inhabited Nat := ⟨0⟩\n", encoding="utf-8")
        bad_li_ok, bad_li_msg, bad_li_findings = check_local_instance_and_symbol_shadowing(root)
        assert not bad_li_ok and any(f["rule"] == "local_instance_shadowing" for f in bad_li_findings), (
            f"local instance MUST fail closed, got: {bad_li_ok} {bad_li_msg}"
        )
        (proofs / "BadLocalInst.lean").unlink()

        # Inject trusted spec symbol redefinition (`Axioms.lean`, `Core/*.lean`, `Policy/*.lean`)
        (pkg / "Core").mkdir(parents=True)
        (pkg / "Policy").mkdir(parents=True)
        (pkg / "Core" / "PlanIR.lean").write_text("def coreTrustedOp : Nat := 7\n", encoding="utf-8")
        (pkg / "Policy" / "ModelPolicy.lean").write_text("def policyTrustedLimit : Nat := 32\n", encoding="utf-8")
        for sym in ("trustedBudget", "coreTrustedOp", "policyTrustedLimit"):
            (proofs / "BadShadow.lean").write_text(f"def {sym} : Nat := 999999\n", encoding="utf-8")
            bad_sh_ok, bad_sh_msg, bad_sh_findings = check_local_instance_and_symbol_shadowing(root)
            assert not bad_sh_ok and any(f["rule"] == "symbol_shadowing" for f in bad_sh_findings), (
                f"Trusted symbol shadowing (`{sym}`) MUST fail closed, got: {bad_sh_ok} {bad_sh_msg}"
            )
            (proofs / "BadShadow.lean").unlink()

    print(
        "[PASS] Independent kernel self-test: missing-kernel, local_instance_shadowing, "
        f"and symbol_shadowing negative cases all failed closed ({msg})."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 Independent Lean 4 Kernel Re-Verification")
    parser.add_argument("--module", default="LeanSonic.AllProofs", help="Lean root module to verify")
    parser.add_argument("--jobs", type=int, default=None, help="con-ron worker threads")
    parser.add_argument("--timeout", type=int, default=900, help="Per-step timeout in seconds")
    parser.add_argument("--isolation-only", action="store_true", help="Run #739 symbol/local-instance isolation audit only (no lake required)")
    parser.add_argument("--comparator", action="store_true", help="Also run external `lake env comparator` if installed")
    parser.add_argument("--self-test", action="store_true", help="Run fail-closed negative self-test")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    spec_dir = repo_root / "spec"

    if args.self_test:
        return run_self_test(spec_dir)

    if args.isolation_only:
        iso_ok, iso_msg, _ = check_local_instance_and_symbol_shadowing(
            spec_dir, run_external_comparator=args.comparator
        )
        if not iso_ok:
            print(f"[FAIL] Gate 1 symbol isolation check: {iso_msg}", file=sys.stderr)
            return 1
        print(f"[PASS] Gate 1 symbol isolation check: {iso_msg}")
        return 0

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
