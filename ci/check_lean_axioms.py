#!/usr/bin/env python3
"""Gate 1 — Lean 4 Axiom, Attribute, Statement-Lock & Receipt Auditor (`ci/check_lean_axioms.py`).

Enforces four independent formal-verification invariants across `spec/`:
1. Lexical/AST Hygiene (#634): Strips comments across all `.lean` files under `spec/` and
   rejects any occurrence of `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`,
   `extern`, or `native_decide`.
2. Full-Environment Kernel & Attribute Audit (#541, #634): Imports every `LeanSonic`
   module under `spec/`, enumerates ALL declarations defined in project modules, and:
   - Rejects any `@[implemented_by]`, `@[extern]`, `unsafe`, or `opaque`/`partial`
     declaration in `LeanSonic.*` (closing the compiler-vs-kernel divergence gap).
   - Audits every `ConstantInfo.thmInfo` via `Lean.collectAxioms`, rejecting any axiom
     outside `propext`, `Classical.choice`, `Quot.sound`.
   - Verifies every `REQUIRED_THEOREMS` entry and every `EmitKernel` constant theorem
     exists as a kernel `ConstantInfo.thmInfo`.
3. Theorem Statement Lock (#635): Hashes the canonical kernel `Expr` (`repr info.type`)
   of every required theorem, kernel-catalog theorem, and `EmitKernel` theorem, and
   verifies exact SHA-256 parity against `spec/theorem_locks.json`.
4. Machine-Generated Verification Receipt (#635): Generates and verifies zero-drift
   parity of `docs/benchmarks/receipt.v1.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

FORBIDDEN_TOKENS = re.compile(
    r"\b(sorry|admit|axiom|unsafe|implemented_by|extern|native_decide)\b"
)

# Standard Lean 4 foundational kernel axioms ONLY.
# Explicitly blocks `sorryAx`, `Lean.ofReduceBool` (`native_decide`), `Lean.trustCompiler`,
# `_native.bv_decide.*`, and any user-declared `axiom`.
ALLOWED_KERNEL_AXIOMS = {
    "propext",
    "Classical.choice",
    "Quot.sound",
}

REQUIRED_THEOREMS = [
    "LeanSonic.Proofs.inkling2_schedule_valid",
    "LeanSonic.Proofs.inkling2_visit_count_eq_48",
    "LeanSonic.Proofs.inkling2_full_attn_visits_eq_12",
    "LeanSonic.Proofs.inkling2_swa_visits_eq_36",
    "LeanSonic.Proofs.qwen38_schedule_valid",
    "LeanSonic.Proofs.phase1_hybrid_pool_safe",
    "LeanSonic.Proofs.phase1_all_kernels_valid",
    "LeanSonic.Proofs.attn_blocklist_smem_safe",
    "LeanSonic.Proofs.e2m1_all_16_codes_exact",
    "LeanSonic.Proofs.simt_and_mma_16bx2_0ulp_eq",
    "LeanSonic.Proofs.phase1_serving_scheduler_valid",
    "LeanSonic.Proofs.phase1_slot_bands_disjoint",
    "LeanSonic.Proofs.canonical_sse_trace_always_valid",
    "LeanSonic.Proofs.sse_without_done_is_rejected",
    "LeanSonic.Proofs.sse_frame_after_done_is_rejected",
    "LeanSonic.Proofs.solo_prompt_eq_serve_batch_slot",
    "LeanSonic.Proofs.openai_usage_total_exact",
    "LeanSonic.Proofs.spilledInkling2On5070Ti_valid",
    "LeanSonic.Proofs.residentInkling2OnPro5000_zero_spill_valid",
    "LeanSonic.Proofs.inkling2_48visit_ping_pong_safe",
    "LeanSonic.Proofs.tiered_fetch_eq_golden",
    "LeanSonic.Proofs.resident_eq_spilled_moe_0ulp",
    "LeanSonic.Proofs.qwen38_engram_51b_offload_valid",
    "LeanSonic.Proofs.scanTrigrams_append_exact",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_effective_memory_budget_exact",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_effective_memory_budget_unified_single_pool",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_memory_plan_fits_refines_nat",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_memory_plan_fits_fail_closed_no_oom",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_vram_state_used_bytes_eq_min",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_vram_state_within_budget_refines_nat",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_ceil_div_exact",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_grow_kv_step_preserves_budget_fail_closed",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_grow_kv_step_rejects_saturated_delta",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_grow_kv_step_refines_nat",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_ledger_try_reserve_exact_refines_nat",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_ledger_try_reserve_rejects_u64_max_overflow_counterexample",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_ledger_try_reserve_sound",
    "LeanSonic.Proofs.VramAdmissionRefinement.rust_ledger_release_exact_and_preserves_budget",
]

ASSUMED_UNPROVED_OPTIMIZATIONS = [
    "cuda_driver_runtime_ffi",
    "blackwell_ptxas_lowering_and_instruction_scheduling",
    "pcie_dma_hardware_coherency",
    "nvme_o_direct_kernel_io",
    "abba_statistical_perf_measurement",
]


def strip_lean_comments(src: str) -> str:
    """Remove nested `/- ... -/` block comments and `-- ...` line comments."""
    out: list[str] = []
    i = 0
    depth = 0
    n = len(src)
    while i < n:
        if i + 1 < n and src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and i + 1 < n and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        elif depth == 0 and i + 1 < n and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        else:
            if depth == 0:
                out.append(src[i])
            i += 1
    return "".join(out)


def audit_source_text(label: str, src: str) -> list[str]:
    errors: list[str] = []
    cleaned = strip_lean_comments(src)
    for match in FORBIDDEN_TOKENS.finditer(cleaned):
        errors.append(f"{label}: forbidden keyword `{match.group(1)}` detected")
    return errors


def audit_sources(spec_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for lean_file in sorted(spec_dir.rglob("*.lean")):
        if ".lake" in lean_file.parts:
            continue
        errors.extend(audit_source_text(str(lean_file), lean_file.read_text(encoding="utf-8")))
    return errors


def discover_project_modules(spec_dir: pathlib.Path) -> list[str]:
    """Return every Lean module name under `spec/LeanSonic` (plus root `LeanSonic`)."""
    modules: list[str] = []
    if (spec_dir / "LeanSonic.lean").is_file():
        modules.append("LeanSonic")
    pkg_dir = spec_dir / "LeanSonic"
    for lean_file in sorted(pkg_dir.rglob("*.lean")):
        if ".lake" in lean_file.parts:
            continue
        rel = lean_file.relative_to(spec_dir).with_suffix("")
        modules.append(".".join(rel.parts))
    return modules


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_theorem_locks(
    observed_types: dict[str, str],
    expected_locks: dict[str, str],
) -> list[str]:
    errors: list[str] = []
    for name, expected_sha in sorted(expected_locks.items()):
        if name not in observed_types:
            errors.append(f"Locked theorem missing from Lean environment: {name}")
            continue
        actual_sha = sha256_text(observed_types[name])
        if actual_sha != expected_sha:
            errors.append(
                f"Locked theorem statement changed: {name} "
                f"(expected {expected_sha[:16]}..., got {actual_sha[:16]}...)"
            )
    extra = sorted(set(observed_types.keys()) - set(expected_locks.keys()))
    if extra:
        errors.append(
            f"Unregistered lockable theorem(s) not in spec/theorem_locks.json: "
            f"{', '.join(extra[:5])}" + (f" (+{len(extra) - 5} more)" if len(extra) > 5 else "")
        )
    return errors


def extract_emitted_constants(repo_root: pathlib.Path) -> tuple[list[str], list[str], int]:
    """Return (rust_consts, cuda_consts, emit_kernel_theorem_count)."""
    rs_text = (repo_root / "crates" / "leansonic-core" / "src" / "generated_spec.rs").read_text(
        encoding="utf-8"
    )
    cuh_text = (repo_root / "kernels" / "include" / "leansonic_verified.cuh").read_text(
        encoding="utf-8"
    )
    ek_path = repo_root / "spec" / "LeanSonic" / "Generated" / "EmitKernel.lean"
    ek_text = ek_path.read_text(encoding="utf-8") if ek_path.is_file() else ""

    rust_consts = re.findall(r"^pub const ([A-Z0-9_]+)\s*:", rs_text, re.MULTILINE)
    cuda_consts = re.findall(r"^static constexpr [a-z0-9_]+ (k[A-Za-z0-9_]+)", cuh_text, re.MULTILINE)
    ek_theorems = re.findall(r"^theorem (emit_[a-z0-9_]+)\s*:", ek_text, re.MULTILINE)
    return (rust_consts, cuda_consts, len(ek_theorems))


def audit_kernel_axioms(
    spec_dir: pathlib.Path,
) -> tuple[list[str], int, int, int, dict[str, str]]:
    """Audit EVERY declaration across all project modules via Lean 4 kernel.

    Returns (errors, audited_modules, audited_theorems, emit_kernel_theorems, lock_expr_map).
    """
    modules = discover_project_modules(spec_dir)
    if not modules:
        return (["No LeanSonic modules found under spec/"], 0, 0, 0, {})

    imports = ["import Lean"] + [f"import {m}" for m in modules]
    allowed_lean = ", ".join(f"`{ax}" for ax in sorted(ALLOWED_KERNEL_AXIOMS))
    required_lean = ", ".join(f"`{thm}" for thm in REQUIRED_THEOREMS)

    probe_code = "\n".join(imports) + f"""

open Lean in
#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : Array Name := #[{allowed_lean}]
  let required : Array Name := #[{required_lean}]
  let mut projectModIdxs : Array Nat := #[]
  let modNames := env.header.moduleNames
  for i in [:modNames.size] do
    let m := modNames[i]!
    if m == `LeanSonic || m.getRoot == `LeanSonic then
      projectModIdxs := projectModIdxs.push i
  let mut violations : Nat := 0
  let parseDotted (s : String) : Name :=
    (s.splitOn ".").foldl (fun acc part => Name.str acc part) Name.anonymous
  let mut lockTargets : Array Name := required
  for k in LeanSonic.kernelFamilyCatalog do
    for ref in k.leanTheorems do
      let n := parseDotted ref.declName
      if !lockTargets.contains n then
        lockTargets := lockTargets.push n
  for req in required do
    match env.find? req with
    | some (ConstantInfo.thmInfo _) => pure ()
    | _ =>
      IO.println s!"[MISSING] {{req}}"
      violations := violations + 1
  let mut audited : Nat := 0
  let mut emitKernelCount : Nat := 0
  for (declName, info) in env.constants.map₁.toList do
    let inProject :=
      match env.getModuleIdxFor? declName with
      | some modIdx => projectModIdxs.contains modIdx.toNat
      | none => false
    if inProject then
      -- Lean 4.36.0 auto-synthesizes `T.ctorIdx` (`@[implemented_by T.ctorIdx._impl]`) and
      -- `unsafe def T.ctorIdx._impl` for every `inductive T`. Allow ONLY that exact compiler
      -- pair when the parent `T` is a genuine `ConstantInfo.inductInfo`.
      let isCompilerCtorIdx (n : Name) : Bool :=
        match n with
        | .str parent "ctorIdx" =>
          match env.find? parent with
          | some (ConstantInfo.inductInfo _) => true
          | _ => false
        | _ => false
      let isCompilerCtorIdxImpl (n : Name) : Bool :=
        match n with
        | .str (.str parent "ctorIdx") "_impl" =>
          match env.find? parent with
          | some (ConstantInfo.inductInfo _) => true
          | _ => false
        | _ => false
      -- Attribute & definition safety audit (#634): block @[implemented_by], @[extern], unsafe, opaque/partial
      if let some implTarget := Lean.Compiler.getImplementedBy? env declName then
        if !(isCompilerCtorIdx declName && implTarget == Name.str declName "_impl") then
          IO.println s!"[VIOLATION_ATTR] {{declName}} : implemented_by {{implTarget}}"
          violations := violations + 1
      if Lean.isExtern env declName then
        IO.println s!"[VIOLATION_ATTR] {{declName}} : extern"
        violations := violations + 1
      if info.isUnsafe && !isCompilerCtorIdxImpl declName then
        IO.println s!"[VIOLATION_ATTR] {{declName}} : unsafe"
        violations := violations + 1
      match info with
      | ConstantInfo.opaqueInfo _ =>
        IO.println s!"[VIOLATION_ATTR] {{declName}} : opaque_or_partial"
        violations := violations + 1
      | ConstantInfo.thmInfo thmVal =>
        audited := audited + 1
        let axioms ← Lean.collectAxioms declName
        for ax in axioms do
          if !allowed.contains ax then
            IO.println s!"[VIOLATION] {{declName}} : {{ax}}"
            violations := violations + 1
        let isEmitKernel := declName.toString.startsWith "LeanSonic.Generated.EmitKernel.emit_"
        if isEmitKernel then
          emitKernelCount := emitKernelCount + 1
        if isEmitKernel || lockTargets.contains declName then
          let reprStr := (toString (repr thmVal.type)).replace "\\n" " "
          IO.println s!"[LOCK] {{declName}} ||| {{reprStr}}"
      | _ => pure ()
  IO.println s!"[SUMMARY] modules={{projectModIdxs.size}} theorems={{audited}} emit_kernel={{emitKernelCount}} violations={{violations}}"
"""

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tmp:
        tmp.write(probe_code)
        tmp_path = pathlib.Path(tmp.name)

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(tmp_path)],
            cwd=str(spec_dir),
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        return ([f"`lake env lean` failed:\n{proc.stdout}\n{proc.stderr}"], 0, 0, 0, {})

    errors: list[str] = []
    audited_modules = 0
    audited_theorems = 0
    emit_kernel_theorems = 0
    summary_seen = False
    lock_expr_map: dict[str, str] = {}

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[VIOLATION]"):
            errors.append(f"Disallowed axiom detected: {line}")
        elif line.startswith("[VIOLATION_ATTR]"):
            errors.append(f"Disallowed attribute/definition detected: {line}")
        elif line.startswith("[MISSING]"):
            errors.append(f"Required theorem missing from environment: {line}")
        elif line.startswith("[LOCK] "):
            payload = line[len("[LOCK] ") :]
            if " ||| " not in payload:
                errors.append(f"Malformed [LOCK] line: {line}")
            else:
                name, expr_repr = payload.split(" ||| ", 1)
                lock_expr_map[name.strip()] = expr_repr
        elif line.startswith("[SUMMARY]"):
            summary_seen = True
            m = re.match(
                r"\[SUMMARY\]\s+modules=(\d+)\s+theorems=(\d+)\s+emit_kernel=(\d+)\s+violations=(\d+)",
                line,
            )
            if not m:
                errors.append(f"Malformed audit summary line: {line}")
            else:
                audited_modules = int(m.group(1))
                audited_theorems = int(m.group(2))
                emit_kernel_theorems = int(m.group(3))
                summary_violations = int(m.group(4))
                if summary_violations != 0 and not errors:
                    errors.append(f"Audit reported {summary_violations} violations")
        else:
            errors.append(f"Unexpected Lean audit output: {line}")

    if not summary_seen:
        errors.append("Lean full-environment audit did not emit a [SUMMARY] line")
    elif audited_theorems < len(REQUIRED_THEOREMS):
        errors.append(
            f"Audited theorem count ({audited_theorems}) is smaller than "
            f"REQUIRED_THEOREMS ({len(REQUIRED_THEOREMS)})"
        )

    return (errors, audited_modules, audited_theorems, emit_kernel_theorems, lock_expr_map)


def build_receipt(
    repo_root: pathlib.Path,
    audited_modules: int,
    audited_theorems: int,
    emit_kernel_theorems: int,
    locks_path: pathlib.Path,
    locks_count: int,
) -> dict:
    pins_path = repo_root / "ci" / "pins.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8")) if pins_path.is_file() else {}
    rust_consts, cuda_consts, _ = extract_emitted_constants(repo_root)
    locks_sha = hashlib.sha256(locks_path.read_bytes()).hexdigest() if locks_path.is_file() else ""
    return {
        "schema_version": "1.0",
        "theorem_count": audited_theorems,
        "module_count": audited_modules,
        "emit_kernel_theorem_count": emit_kernel_theorems,
        "locked_theorem_count": locks_count,
        "theorem_locks_sha256": locks_sha,
        "allowed_axioms": sorted(ALLOWED_KERNEL_AXIOMS),
        "independent_kernels": ["lean4_kernel", "leanchecker", "con-ron --verified"],
        "pins": pins,
        "verified_rust_constants": rust_consts,
        "verified_cuda_constants": cuda_consts,
        "assumed_unproved_optimizations": ASSUMED_UNPROVED_OPTIMIZATIONS,
    }


def run_self_test() -> int:
    # 1. Lexical negative cases (#634)
    assert audit_source_text("clean.lean", "-- implemented_by in comment\ntheorem ok : True := trivial\n") == []
    for kw, snippet in [
        ("implemented_by", "@[implemented_by evil] def f : Nat := 1\n"),
        ("extern", "@[extern \"c_fn\"] opaque f : Nat\n"),
        ("native_decide", "theorem t : 1 = 1 := by native_decide\n"),
        ("sorry", "theorem t : False := by sorry\n"),
        ("unsafe", "unsafe def bad : Nat := 0\n"),
    ]:
        errs = audit_source_text(f"neg_{kw}.lean", snippet)
        assert errs, f"Negative fixture `{kw}` must fail lexical audit"

    # 2. Theorem statement lock negative case (#635): weakening a theorem to `True`
    real_expr = "Lean.Expr.app (Lean.Expr.const `Eq []) (Lean.Expr.lit 1)"
    locks = {"LeanSonic.Proofs.demo_thm": sha256_text(real_expr)}
    assert verify_theorem_locks({"LeanSonic.Proofs.demo_thm": real_expr}, locks) == []
    weakened_expr = "Lean.Expr.const `True []"
    weak_errs = verify_theorem_locks({"LeanSonic.Proofs.demo_thm": weakened_expr}, locks)
    assert weak_errs and "statement changed" in weak_errs[0], "Weakening theorem to True must fail lock check"

    print(
        "[PASS] Gate 1 self-test: 1 clean + 5 lexical negative cases "
        "(implemented_by/extern/native_decide/sorry/unsafe) + 1 statement-lock weakening case verified."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 Lean 4 Axiom, Attribute & Lock Auditor")
    parser.add_argument("--self-test", action="store_true", help="Run negative-case self-tests")
    parser.add_argument(
        "--update-locks",
        action="store_true",
        help="Regenerate spec/theorem_locks.json from the current Lean environment",
    )
    parser.add_argument(
        "--write-receipt",
        action="store_true",
        help="Regenerate docs/benchmarks/receipt.v1.json from the current audit",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    spec_dir = repo_root / "spec"
    locks_path = spec_dir / "theorem_locks.json"
    receipt_path = repo_root / "docs" / "benchmarks" / "receipt.v1.json"

    src_errors = audit_sources(spec_dir)
    if src_errors:
        for e in src_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    ax_errors, audited_modules, audited_theorems, emit_kernel_theorems, lock_expr_map = (
        audit_kernel_axioms(spec_dir)
    )
    if ax_errors:
        for e in ax_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    _, _, ek_file_count = extract_emitted_constants(repo_root)
    if emit_kernel_theorems == 0 or emit_kernel_theorems != ek_file_count:
        print(
            f"[FAIL] EmitKernel.lean theorem count mismatch: kernel={emit_kernel_theorems}, file={ek_file_count}",
            file=sys.stderr,
        )
        return 1

    computed_locks = {name: sha256_text(expr) for name, expr in sorted(lock_expr_map.items())}
    if args.update_locks:
        locks_path.write_text(json.dumps(computed_locks, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] Wrote {len(computed_locks)} theorem locks to {locks_path}")
    else:
        if not locks_path.is_file():
            print("[FAIL] spec/theorem_locks.json is missing (run with --update-locks).", file=sys.stderr)
            return 1
        expected_locks = json.loads(locks_path.read_text(encoding="utf-8"))
        lock_errors = verify_theorem_locks(lock_expr_map, expected_locks)
        if lock_errors:
            for e in lock_errors:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1

    receipt = build_receipt(
        repo_root,
        audited_modules,
        audited_theorems,
        emit_kernel_theorems,
        locks_path,
        len(computed_locks),
    )
    rendered_receipt = json.dumps(receipt, indent=2) + "\n"
    if args.write_receipt:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(rendered_receipt, encoding="utf-8")
        print(f"[INFO] Wrote verification receipt to {receipt_path}")
    else:
        if not receipt_path.is_file():
            print(
                "[FAIL] docs/benchmarks/receipt.v1.json is missing (run with --write-receipt).",
                file=sys.stderr,
            )
            return 1
        actual_receipt = receipt_path.read_text(encoding="utf-8")
        if actual_receipt != rendered_receipt:
            print(
                "[FAIL] docs/benchmarks/receipt.v1.json drifted from Lean 4 audit output "
                "(re-run `python3 ci/check_lean_axioms.py --write-receipt`).",
                file=sys.stderr,
            )
            return 1

    print(
        f"[PASS] Gate 1: Audited ALL {audited_theorems} Lean 4 theorems across "
        f"{audited_modules} project modules "
        f"(0 `sorry`, 0 custom `axiom`, 0 `implemented_by`/`extern`/`unsafe`/`opaque`, "
        f"{emit_kernel_theorems} EmitKernel theorems, {len(computed_locks)} locked statements, "
        f"receipt.v1.json synced)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
