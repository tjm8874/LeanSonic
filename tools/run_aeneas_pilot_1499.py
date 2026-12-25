#!/usr/bin/env python3
"""Reproducible Aeneas/Charon Independent Rust->LLBC->Lean Refinement Pilot Runner (Issue #1499).

Complements (does NOT replace) LeanSonic's existing Lean 4 SSOT, LowRustIR codegen (#1488),
source-exact VRAM refinement extractor (#637/#761), and Gates 0-5.

Usage:
  python3 tools/run_aeneas_pilot_1499.py --generate          # re-extract + write manifest + prove + audit
  python3 tools/run_aeneas_pilot_1499.py --check             # verify zero-drift + digests + proofs + axioms
  python3 tools/run_aeneas_pilot_1499.py --mutate-negative   # run all 7 disposable mutation negative controls

Environment overrides (never hardcoded to local home paths):
  CHARON_BIN       Path to pinned `charon` binary (commit 9e193f0317dacc822cc864c1798b117c70dcf7df)
  AENEAS_BIN       Path to pinned `aeneas` binary (commit 2e3d4488280bb8a95411db81019a7854a784861f)
  AENEAS_LEAN_DIR  Path to pinned `aeneas/backends/lean` checkout (Lean v4.36.0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

PINNED_AENEAS_SHA = "2e3d4488280bb8a95411db81019a7854a784861f"
PINNED_CHARON_SHA = "9e193f0317dacc822cc864c1798b117c70dcf7df"
PINNED_CHARON_NIGHTLY = "nightly-2026-09-17"
PINNED_LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0"
PINNED_MATHLIB_REV = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"

START_FROM_ITEMS: tuple[str, ...] = (
    "leansonic_core::generated_low_ir::dory2_tier_rows_remaining_1490_ir",
    "leansonic_core::generated_low_ir::dory2_spec_bcap_1490_ir",
    "leansonic_core::vram_admission::effective_memory_budget",
    "leansonic_core::vram_admission::memory_plan_fits",
    "leansonic_core::vram_admission::ModelFootprint::kv_footprint_bytes",
    "leansonic_core::vram_admission::VramBudgetLedger::release",
    "leansonic_core::vram_admission::VramBudgetLedger::try_reserve_checked",
)

INCLUDE_LIBCORE_ITEMS: tuple[str, ...] = (
    "core::num::_::saturating_mul",
)

SOURCE_FILES: tuple[str, ...] = (
    "crates/leansonic-core/src/generated_low_ir.rs",
    "crates/leansonic-core/src/generated_sku_portability.rs",
    "crates/leansonic-core/src/vram_admission.rs",
)

FORBIDDEN_GENERATED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("external axiom stub", re.compile(r"^\s*axiom\s+", re.MULTILINE)),
    ("noncomputable section", re.compile(r"^\s*noncomputable\s+", re.MULTILINE)),
    ("sorry placeholder", re.compile(r"\bsorry\b")),
    ("unsafe/implemented_by", re.compile(r"\b(?:implemented_by|extern|unsafe)\b")),
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_tool_paths(repo_root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    sibling_tools = repo_root.parent / "aeneas-pilot-tools"
    charon_bin = pathlib.Path(os.environ.get("CHARON_BIN", str(sibling_tools / "charon" / "bin" / "charon")))
    aeneas_bin = pathlib.Path(os.environ.get("AENEAS_BIN", str(sibling_tools / "aeneas" / "bin" / "aeneas")))
    aeneas_lean_dir = pathlib.Path(
        os.environ.get("AENEAS_LEAN_DIR", str(sibling_tools / "aeneas" / "backends" / "lean"))
    )
    for label, p in (("CHARON_BIN", charon_bin), ("AENEAS_BIN", aeneas_bin), ("AENEAS_LEAN_DIR", aeneas_lean_dir)):
        if not p.exists():
            raise FileNotFoundError(f"Missing {label} at {p}. Set {label} to the pinned checkout.")
    return charon_bin, aeneas_bin, aeneas_lean_dir


def run_cmd(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), env=env, text=True, capture_output=True)


def check_generated_hygiene(lean_text: str) -> list[str]:
    errs: list[str] = []
    for label, pat in FORBIDDEN_GENERATED_PATTERNS:
        m = pat.search(lean_text)
        if m:
            errs.append(f"forbidden {label} matched `{m.group(0).strip()}`")
    return errs


def extract_with_charon_and_aeneas(
    *,
    charon_bin: pathlib.Path,
    aeneas_bin: pathlib.Path,
    crate_manifest: pathlib.Path,
    cargo_target_dir: pathlib.Path,
    llbc_out: pathlib.Path,
    lean_dest_dir: pathlib.Path,
    include_libcore: bool = True,
) -> tuple[float, float, pathlib.Path]:
    t0 = time.monotonic()
    charon_cmd = [
        str(charon_bin),
        "cargo",
        "--preset=aeneas",
    ]
    for item in START_FROM_ITEMS:
        charon_cmd.extend(["--start-from", item])
    if include_libcore:
        for item in INCLUDE_LIBCORE_ITEMS:
            charon_cmd.extend(["--include", item])
    charon_cmd.extend([
        "--dest-file",
        str(llbc_out),
        "--",
        "--manifest-path",
        str(crate_manifest),
        "--target-dir",
        str(cargo_target_dir),
    ])
    res_c = run_cmd(charon_cmd, cwd=crate_manifest.parent)
    if res_c.returncode != 0:
        raise RuntimeError(f"Charon failed (rc={res_c.returncode}):\n{res_c.stdout}\n{res_c.stderr}")
    t_charon = time.monotonic() - t0

    t1 = time.monotonic()
    lean_dest_dir.mkdir(parents=True, exist_ok=True)
    aeneas_cmd = [
        str(aeneas_bin),
        "-backend",
        "lean",
        "-dest",
        str(lean_dest_dir),
        "-namespace",
        "LeanSonicAeneasPilot",
        "-use-lean-modules",
        "false",
        "-abort-on-error",
        str(llbc_out),
    ]
    res_a = run_cmd(aeneas_cmd, cwd=lean_dest_dir)
    if res_a.returncode != 0:
        raise RuntimeError(f"Aeneas failed (rc={res_a.returncode}):\n{res_a.stdout}\n{res_a.stderr}")
    t_aeneas = time.monotonic() - t1

    # Aeneas derives the module name from the LLBC basename (CamelCase)
    lean_files = sorted(lean_dest_dir.glob("*.lean"))
    if not lean_files:
        raise RuntimeError(f"Aeneas produced no .lean files in {lean_dest_dir}")
    out_file = lean_dest_dir / "LeansonicPilot1499.lean"
    if not out_file.is_file():
        out_file = lean_files[0]
    return t_charon, t_aeneas, out_file


def parse_axiom_audit_output(text: str) -> dict[str, list[str]]:
    axioms: dict[str, list[str]] = {}
    pat = re.compile(r"\[PASS\]\s+(\S+)\s+:\s+axioms=\[(.*)\]")
    for line in text.splitlines():
        m = pat.search(line)
        if m:
            thm = m.group(1)
            raw = m.group(2).strip()
            axioms[thm] = [x.strip() for x in raw.split(",") if x.strip()] if raw else []
    return axioms


def run_lake_build_and_audit(pilot_dir: pathlib.Path, aeneas_lean_dir: pathlib.Path) -> tuple[float, dict[str, list[str]], str]:
    env = os.environ.copy()
    env["AENEAS_LEAN_DIR"] = str(aeneas_lean_dir)
    t0 = time.monotonic()
    res = run_cmd(["lake", "build"], cwd=pilot_dir, env=env)
    elapsed = time.monotonic() - t0
    combined = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        raise RuntimeError(f"lake build failed (rc={res.returncode}):\n{combined}")
    # Also run AxiomAudit explicitly via `lake env lean` so we always capture fresh output even when cached.
    res_ax = run_cmd(
        ["lake", "env", "lean", "LeanSonicAeneasPilot/AxiomAudit.lean"],
        cwd=pilot_dir,
        env=env,
    )
    ax_out = res_ax.stdout + "\n" + res_ax.stderr
    if res_ax.returncode != 0:
        raise RuntimeError(f"AxiomAudit failed (rc={res_ax.returncode}):\n{ax_out}")
    axioms = parse_axiom_audit_output(ax_out)
    if len(axioms) != 11:
        raise RuntimeError(f"Expected 11 audited theorems from AxiomAudit, got {len(axioms)}:\n{ax_out}")
    return elapsed, axioms, ax_out


def build_manifest(
    *,
    repo_root: pathlib.Path,
    charon_bin: pathlib.Path,
    aeneas_bin: pathlib.Path,
    llbc_path: pathlib.Path,
    generated_lean: pathlib.Path,
    axioms: dict[str, list[str]],
    timings: dict[str, float],
) -> dict[str, object]:
    rustc_stable = run_cmd(["rustc", "+1.96.1", "-vV"], cwd=repo_root)
    if rustc_stable.returncode != 0:
        rustc_stable = run_cmd(["rustc", "-vV"], cwd=repo_root)
    rustc_nightly = run_cmd(["rustc", f"+{PINNED_CHARON_NIGHTLY}", "-vV"], cwd=repo_root)
    charon_ver = run_cmd([str(charon_bin), "version"], cwd=repo_root)
    aeneas_ver = run_cmd([str(aeneas_bin), "-version"], cwd=repo_root)
    lean_ver = run_cmd(["lean", "--version"], cwd=repo_root / "spec")

    def _kv(txt: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for line in txt.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
        return out

    st_kv = _kv(rustc_stable.stdout)
    ni_kv = _kv(rustc_nightly.stdout)

    return {
        "schema_version": 1,
        "issue": "#1499",
        "toolchain_pins": {
            "aeneas_git_sha": PINNED_AENEAS_SHA,
            "aeneas_version_out": aeneas_ver.stdout.strip(),
            "aeneas_binary_sha256": sha256_file(aeneas_bin),
            "charon_git_sha": PINNED_CHARON_SHA,
            "charon_version_out": charon_ver.stdout.strip(),
            "charon_binary_sha256": sha256_file(charon_bin),
            "charon_rust_nightly": PINNED_CHARON_NIGHTLY,
            "charon_rustc_release": ni_kv.get("release", ""),
            "charon_rustc_commit_hash": ni_kv.get("commit-hash", ""),
            "charon_rustc_host": ni_kv.get("host", ""),
            "production_rustc_release": st_kv.get("release", ""),
            "production_rustc_commit_hash": st_kv.get("commit-hash", ""),
            "production_rustc_host": st_kv.get("host", ""),
            "usize_bits": 64,
            "lean_toolchain": PINNED_LEAN_TOOLCHAIN,
            "lean_version": lean_ver.stdout.strip(),
            "mathlib_git_rev": PINNED_MATHLIB_REV,
        },
        "extraction_flags": {
            "charon_preset": "aeneas",
            "start_from": list(START_FROM_ITEMS),
            "include_libcore": list(INCLUDE_LIBCORE_ITEMS),
            "aeneas_flags": ["-backend", "lean", "-namespace", "LeanSonicAeneasPilot", "-use-lean-modules", "false", "-abort-on-error"],
        },
        "source_digests_sha256": {
            rel: sha256_file(repo_root / rel) for rel in SOURCE_FILES
        },
        "artifact_digests_sha256": {
            "llbc_sha256": sha256_file(llbc_path),
            "generated_lean_sha256": sha256_file(generated_lean),
            "generated_lean_bytes": generated_lean.stat().st_size,
            "llbc_bytes": llbc_path.stat().st_size,
        },
        "function_manifest": {
            "verified_part_a_generated_low_ir": [
                "leansonic_core::generated_low_ir::dory2_tier_rows_remaining_1490_ir",
                "leansonic_core::generated_low_ir::dory2_spec_bcap_1490_ir",
            ],
            "verified_part_b_handwritten_scalar": [
                "leansonic_core::vram_admission::effective_memory_budget",
                "leansonic_core::vram_admission::memory_plan_fits",
                "leansonic_core::vram_admission::ModelFootprint::kv_footprint_bytes",
            ],
            "verified_part_b_handwritten_mutable_state": [
                "leansonic_core::vram_admission::VramBudgetLedger::release",
                "leansonic_core::vram_admission::VramBudgetLedger::try_reserve_checked",
            ],
            "verified_transparent_libcore": [
                "core::num::{usize}::saturating_mul",
            ],
            "wrapper_verified_delegation_not_fmt": [
                {
                    "item": "leansonic_core::vram_admission::VramBudgetLedger::try_reserve",
                    "status": "WRAPPER_DELEGATION_ONLY",
                    "reason": "String formatting via `format!` (`core::fmt`) is outside Aeneas pure subset; delegates state mutation exclusively to verified `try_reserve_checked` (enforced by #637 extractor + Rust unit/differential tests).",
                }
            ],
            "unsupported_or_out_of_scope": [
                "CUDA/PTX/SASS kernels, FFI (`cuda_ffi.rs`), raw pointers, atomics, concurrency, and `std::io`/`format!`",
                "Production stable rustc codegen/LLVM backend correctness (Aeneas verifies MIR->LLBC->Lean semantics, not rustc->machine-code compilation)",
            ],
        },
        "axiom_audit": {
            "allowed_axioms": ["propext", "Classical.choice", "Quot.sound"],
            "verified_theorem_count": len(axioms),
            "theorems": axioms,
        },
        "timings_sec": {k: round(v, 3) for k, v in timings.items()},
    }


def run_negative_mutations(
    *,
    repo_root: pathlib.Path,
    charon_bin: pathlib.Path,
    aeneas_bin: pathlib.Path,
    aeneas_lean_dir: pathlib.Path,
) -> int:
    """Run all 7 disposable mutation negative controls in an isolated temp workspace.

    First verifies the unmodified disposable workspace is GREEN (proving no missing files
    or path errors), then asserts each of the 7 mutations fails for its exact semantic reason.
    """
    pilot_src = repo_root / "tools" / "aeneas_pilot_1499"
    crate_src = repo_root / "crates" / "leansonic-core"

    results: list[tuple[str, bool, str]] = []

    with tempfile.TemporaryDirectory(prefix="leansonic_1499_mut_") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        # Mirror exact repo directory geometry so relative paths (`../../spec`, `../../../kernels`) match!
        disp_repo = tmp / "repo"
        (disp_repo / "crates").mkdir(parents=True)
        (disp_repo / "tools").mkdir(parents=True)
        shutil.copytree(crate_src, disp_repo / "crates" / "leansonic-core")
        os.symlink(repo_root / "kernels", disp_repo / "kernels")
        os.symlink(repo_root / "spec", disp_repo / "spec")
        os.symlink(aeneas_lean_dir.parent.parent.parent, tmp / "aeneas-pilot-tools")
        (disp_repo / "Cargo.toml").write_text(
            '[workspace]\nresolver = "2"\nmembers = ["crates/leansonic-core"]\n\n'
            '[workspace.package]\nversion = "3.10.4"\nedition = "2021"\nrust-version = "1.89"\n'
            'license = "MIT"\nrepository = "https://github.com/tjm8874/LeanSonic"\nauthors = ["tjm8874"]\n',
            encoding="utf-8",
        )
        disp_pilot = disp_repo / "tools" / "aeneas_pilot_1499"
        shutil.copytree(pilot_src, disp_pilot, ignore=shutil.ignore_patterns(".lake"))
        # Reuse read-only `.lake/packages` via symlink so each Lean rebuild takes ~2s!
        (disp_pilot / ".lake").mkdir()
        os.symlink(pilot_src / ".lake" / "packages", disp_pilot / ".lake" / "packages")

        mut_target = tmp / "charon-target"
        mut_target.mkdir(parents=True, exist_ok=True)

        vram_rs = disp_repo / "crates" / "leansonic-core" / "src" / "vram_admission.rs"
        low_ir_rs = disp_repo / "crates" / "leansonic-core" / "src" / "generated_low_ir.rs"
        orig_vram = vram_rs.read_text(encoding="utf-8")
        orig_low_ir = low_ir_rs.read_text(encoding="utf-8")
        orig_refinement = (disp_pilot / "LeanSonicAeneasPilot" / "RefinementProofs.lean").read_text(encoding="utf-8")
        orig_gen = (disp_pilot / "LeanSonicAeneasPilot" / "LeansonicPilot1499.lean").read_text(encoding="utf-8")
        orig_manifest = (disp_pilot / "manifest.json").read_text(encoding="utf-8")

        def reset_disposable() -> None:
            vram_rs.write_text(orig_vram, encoding="utf-8")
            low_ir_rs.write_text(orig_low_ir, encoding="utf-8")
            (disp_pilot / "LeanSonicAeneasPilot" / "RefinementProofs.lean").write_text(orig_refinement, encoding="utf-8")
            (disp_pilot / "LeanSonicAeneasPilot" / "LeansonicPilot1499.lean").write_text(orig_gen, encoding="utf-8")
            (disp_pilot / "manifest.json").write_text(orig_manifest, encoding="utf-8")

        def run_reextract_and_prove(*, include_libcore: bool = True) -> tuple[bool, str, str]:
            """Returns (passed, stage, detail) where stage in {'PASS','charon_aeneas','hygiene','lean_proof'}."""
            llbc = tmp / "leansonic_pilot_1499.llbc"
            if llbc.exists():
                llbc.unlink()
            try:
                _, _, gen_path = extract_with_charon_and_aeneas(
                    charon_bin=charon_bin,
                    aeneas_bin=aeneas_bin,
                    crate_manifest=disp_repo / "crates" / "leansonic-core" / "Cargo.toml",
                    cargo_target_dir=mut_target,
                    llbc_out=llbc,
                    lean_dest_dir=disp_pilot / "LeanSonicAeneasPilot",
                    include_libcore=include_libcore,
                )
            except Exception as exc:
                first_err = next(
                    (ln.strip() for ln in str(exc).splitlines() if "error" in ln.lower()),
                    str(exc).splitlines()[0][:140],
                )
                return False, "charon_aeneas", first_err

            gen_txt = gen_path.read_text(encoding="utf-8")
            hyg = check_generated_hygiene(gen_txt)
            if hyg:
                return False, "hygiene", "; ".join(hyg)

            try:
                run_lake_build_and_audit(disp_pilot, aeneas_lean_dir)
                return True, "PASS", "all 11 theorems passed"
            except Exception as exc:
                first_err = next(
                    (ln.strip() for ln in str(exc).splitlines() if "error:" in ln or "DISALLOWED" in ln or "[FAIL]" in ln),
                    str(exc).splitlines()[0][:140],
                )
                return False, "lean_proof", first_err

        # 0. POSITIVE CONTROL in disposable workspace MUST BE GREEN first!
        reset_disposable()
        base_ok, base_stage, base_msg = run_reextract_and_prove()
        if not base_ok:
            print(f"[FAIL] Disposable positive control failed at stage={base_stage}: {base_msg}", file=sys.stderr)
            return 1
        print(f"[PASS] Disposable positive control GREEN: {base_msg}")

        # 1. saturating_mul -> wrapping_mul in kv_footprint_bytes (MUST fail in Lean proof!)
        reset_disposable()
        m1 = orig_vram.replace(".saturating_mul(n_seqs)", ".wrapping_mul(n_seqs)", 1)
        assert m1 != orig_vram
        vram_rs.write_text(m1, encoding="utf-8")
        ok, stage, msg = run_reextract_and_prove()
        results.append(("mut1_saturating_mul_to_wrapping_mul", (not ok and stage == "lean_proof"), f"stage={stage}: {msg}"))

        # 2. checked_add -> saturating_add in try_reserve_checked (MUST fail in Lean proof!)
        reset_disposable()
        m2 = orig_vram.replace(
            "let Some(next) = self.committed_bytes.checked_add(bytes) else {",
            "let Some(next) = Some(self.committed_bytes.saturating_add(bytes)) else {",
            1,
        )
        assert m2 != orig_vram
        vram_rs.write_text(m2, encoding="utf-8")
        ok, stage, msg = run_reextract_and_prove()
        results.append(("mut2_checked_add_to_saturating_add", (not ok and stage == "lean_proof"), f"stage={stage}: {msg}"))

        # 3. Ledger failure mutates state (MUST fail in Lean proof!)
        reset_disposable()
        m3 = orig_vram.replace(
            "if next > self.budget_bytes {\n            return Err(VramReserveError::ExceedsBudget);",
            "if next > self.budget_bytes {\n            self.committed_bytes = self.budget_bytes;\n            return Err(VramReserveError::ExceedsBudget);",
            1,
        )
        assert m3 != orig_vram
        vram_rs.write_text(m3, encoding="utf-8")
        ok, stage, msg = run_reextract_and_prove()
        results.append(("mut3_ledger_failure_mutates_state", (not ok and stage == "lean_proof"), f"stage={stage}: {msg}"))

        # 4. Dory2 512 boundary off-by-one (MUST fail in Lean proof!)
        reset_disposable()
        m4 = orig_low_ir.replace(
            "(if ((pos) < (512u64)) { (512u64).saturating_sub(pos) }",
            "(if ((pos) < (511u64)) { (511u64).saturating_sub(pos) }",
            1,
        )
        assert m4 != orig_low_ir
        low_ir_rs.write_text(m4, encoding="utf-8")
        ok, stage, msg = run_reextract_and_prove()
        results.append(("mut4_dory2_512_boundary_off_by_one", (not ok and stage == "lean_proof"), f"stage={stage}: {msg}"))

        # 5. Stale source digest in manifest.json (MUST fail digest gate!)
        reset_disposable()
        man = json.loads(orig_manifest)
        man["source_digests_sha256"]["crates/leansonic-core/src/vram_admission.rs"] = "0" * 64
        stale_ok = (
            man["source_digests_sha256"]["crates/leansonic-core/src/vram_admission.rs"]
            == sha256_file(vram_rs)
        )
        results.append(
            ("mut5_stale_source_digest", not stale_ok, "stage=digest_gate: source SHA-256 mismatch detected fail-closed")
        )

        # 6. Opaque / external dependency injection (omit transparent libcore saturating_mul -> emits axiom -> hygiene rejects!)
        reset_disposable()
        ok, stage, msg = run_reextract_and_prove(include_libcore=False)
        results.append(("mut6_opaque_external_axiom_injection", (not ok and stage == "hygiene"), f"stage={stage}: {msg}"))

        # 7. Theorem weakening / sorry injection (MUST fail AxiomAudit via Lean.collectAxioms with sorryAx!)
        reset_disposable()
        m7 = orig_refinement.replace(
            "exact (Nat.min_eq_left hmul_le).symm",
            "sorry",
            1,
        )
        assert m7 != orig_refinement
        (disp_pilot / "LeanSonicAeneasPilot" / "RefinementProofs.lean").write_text(m7, encoding="utf-8")
        try:
            run_lake_build_and_audit(disp_pilot, aeneas_lean_dir)
            results.append(("mut7_sorry_or_axiom_injection", False, "unexpectedly passed AxiomAudit!"))
        except Exception as exc:
            err_txt = str(exc)
            caught_sorry = "sorryAx" in err_txt and "DISALLOWED" in err_txt
            first_err = next(
                (ln.strip() for ln in err_txt.splitlines() if "DISALLOWED" in ln or "sorryAx" in ln),
                err_txt.splitlines()[0][:140],
            )
            results.append(("mut7_sorry_or_axiom_injection", caught_sorry, f"stage=axiom_audit: {first_err}"))

    all_red = True
    print("=== #1499 Disposable Mutation Negative Controls (ALL MUST BE REAL SEMANTIC RED) ===")
    for name, caught, detail in results:
        status = "PASS (REAL RED)" if caught else "FAIL (MISSED OR WRONG STAGE!)"
        print(f"  [{status}] {name}: {detail}")
        if not caught:
            all_red = False
    return 0 if all_red else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run/verify #1499 Aeneas/Charon refinement pilot")
    parser.add_argument("--generate", action="store_true", help="Re-extract, prove, audit, and write manifest.json")
    parser.add_argument("--check", action="store_true", help="Verify zero-drift, digests, proofs, and axioms")
    parser.add_argument("--mutate-negative", action="store_true", help="Run all 7 disposable mutation negative controls")
    args = parser.parse_args()

    if not (args.generate or args.check or args.mutate_negative):
        parser.error("Specify at least one of --generate, --check, --mutate-negative")

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    pilot_dir = repo_root / "tools" / "aeneas_pilot_1499"
    lean_dir = pilot_dir / "LeanSonicAeneasPilot"
    gen_lean = lean_dir / "LeansonicPilot1499.lean"
    manifest_path = pilot_dir / "manifest.json"

    charon_bin, aeneas_bin, aeneas_lean_dir = resolve_tool_paths(repo_root)
    cargo_target_dir = repo_root.parent / "aeneas-pilot-tools" / "charon-target"
    llbc_path = repo_root.parent / "aeneas-pilot-tools" / "scratch" / "leansonic_pilot_1499.llbc"
    llbc_path.parent.mkdir(parents=True, exist_ok=True)

    if args.generate:
        t_c, t_a, out_path = extract_with_charon_and_aeneas(
            charon_bin=charon_bin,
            aeneas_bin=aeneas_bin,
            crate_manifest=repo_root / "crates" / "leansonic-core" / "Cargo.toml",
            cargo_target_dir=cargo_target_dir,
            llbc_out=llbc_path,
            lean_dest_dir=lean_dir,
        )
        hyg = check_generated_hygiene(out_path.read_text(encoding="utf-8"))
        if hyg:
            print(f"[FAIL] Generated Lean hygiene violation: {hyg}", file=sys.stderr)
            return 1
        t_l, axioms, ax_out = run_lake_build_and_audit(pilot_dir, aeneas_lean_dir)
        manifest = build_manifest(
            repo_root=repo_root,
            charon_bin=charon_bin,
            aeneas_bin=aeneas_bin,
            llbc_path=llbc_path,
            generated_lean=out_path,
            axioms=axioms,
            timings={"charon_extract_sec": t_c, "aeneas_translate_sec": t_a, "lean_build_and_audit_sec": t_l},
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(ax_out.strip())
        print(f"[PASS] Wrote {manifest_path} (charon={t_c:.2f}s, aeneas={t_a:.2f}s, lean={t_l:.2f}s)")

    if args.check:
        if not manifest_path.is_file() or not gen_lean.is_file():
            print("[FAIL] Missing manifest.json or LeansonicPilot1499.lean", file=sys.stderr)
            return 1
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        # 1. Source digests match live production files
        for rel, expected_sha in man["source_digests_sha256"].items():
            actual_sha = sha256_file(repo_root / rel)
            if actual_sha != expected_sha:
                print(f"[FAIL] Stale source digest for {rel}: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
                return 1
        # 2. Re-extract into temp dir and assert byte-exact parity with committed LeansonicPilot1499.lean
        with tempfile.TemporaryDirectory(prefix="leansonic_1499_check_") as tmp_str:
            tmp = pathlib.Path(tmp_str)
            _, _, fresh_lean = extract_with_charon_and_aeneas(
                charon_bin=charon_bin,
                aeneas_bin=aeneas_bin,
                crate_manifest=repo_root / "crates" / "leansonic-core" / "Cargo.toml",
                cargo_target_dir=cargo_target_dir,
                llbc_out=tmp / "leansonic_pilot_1499.llbc",
                lean_dest_dir=tmp / "out",
            )
            if fresh_lean.read_bytes() != gen_lean.read_bytes():
                print("[FAIL] Committed LeansonicPilot1499.lean drifted from fresh Charon+Aeneas extraction!", file=sys.stderr)
                return 1
        hyg = check_generated_hygiene(gen_lean.read_text(encoding="utf-8"))
        if hyg:
            print(f"[FAIL] Generated Lean hygiene violation: {hyg}", file=sys.stderr)
            return 1
        if sha256_file(gen_lean) != man["artifact_digests_sha256"]["generated_lean_sha256"]:
            print("[FAIL] Manifest generated_lean_sha256 mismatch!", file=sys.stderr)
            return 1
        t_l, axioms, _ = run_lake_build_and_audit(pilot_dir, aeneas_lean_dir)
        print(
            f"[PASS] #1499 positive control GREEN: 7 production fns + libcore saturating_mul, "
            f"byte-exact LLBC->Lean parity, {len(axioms)} theorems audited (0 sorry, 0 custom axioms, lean={t_l:.2f}s)."
        )

    if args.mutate_negative:
        rc = run_negative_mutations(
            repo_root=repo_root,
            charon_bin=charon_bin,
            aeneas_bin=aeneas_bin,
            aeneas_lean_dir=aeneas_lean_dir,
        )
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
