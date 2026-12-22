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
KERNEL_BYPASS_RE = re.compile(
    r"\bset_option\s+(?:«?debug»?\.)?«?(?:skipKernelTC|skipKernelTypeCheck)\b"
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
    # BorrowSanitizer FFI Pointer Provenance & Tree Borrows (#1318)
    "LeanSonic.Proofs.FfiBorrowContract.borrowPerm_roundtrip",
    "LeanSonic.Proofs.FfiBorrowContract.ffiSpansNonAliasing_sound_disjoint",
    "LeanSonic.Proofs.FfiBorrowContract.ffiSpansNonAliasing_overlap_mut_rejected",
    "LeanSonic.Proofs.FfiBorrowContract.treeBorrow_protected_inflight_foreign_write_ub",
    "LeanSonic.Proofs.FfiBorrowContract.ffiReborrow_inflight_mut_reborrow_rejected",
    # Blackwell PTX Sync Contracts (#1326)
    "LeanSonic.Proofs.PtxSyncContracts1326.pdl_immutable_overlap_before_wait_safe_1326",
    "LeanSonic.Proofs.PtxSyncContracts1326.pdl_mutation_dependent_read_before_wait_rejected_1326",
    "LeanSonic.Proofs.PtxSyncContracts1326.proxy_generic_to_async_with_cta_fence_safe_1326",
    "LeanSonic.Proofs.PtxSyncContracts1326.mbar_full_lifecycle_init_bulk_wait_inval_reinit_safe_1326",
    # Expanded-PTX CFG CTA Uniformity & WHNF O(N/16) (#1327)
    "LeanSonic.Proofs.PtxCfgUniformityWhnf1327.cfg_uniformity_barrier_requires_uniform_block_1327",
    "LeanSonic.Proofs.PtxCfgUniformityWhnf1327.cfg_uniformity_divergent_early_return_prevents_meet_1327",
    "LeanSonic.Proofs.PtxCfgUniformityWhnf1327.clean_diamond_cfg_certified_1327",
    "LeanSonic.Proofs.PtxCfgUniformityWhnf1327.cfg_whnf_256_blocks_rfl_1327",
    # Qwen4 Core GPU SSOT (#1336)
    "LeanSonic.Proofs.Qwen4GpuCoreSsot.q4_ragged_meta_disjoint_and_bounded_1336",
    "LeanSonic.Proofs.Qwen4GpuCoreSsot.q4_dense_fmt_closed_and_injective_1336",
    "LeanSonic.Proofs.Qwen4GpuCoreSsot.q4_prefill_chunk_cap_grid_y_safe_1336",
    # Fail-Closed JSON Schema Grammar (#1337) & eff_rem Scheduler (#1338)
    "LeanSonic.Proofs.Dflash2FlistGrammarSsot1153.grammar_schema_keywords_disjoint_and_nodup_1337",
    "LeanSonic.Proofs.Dflash2FlistGrammarSsot1153.grammar_unsupported_constraint_fail_closed_1337",
    "LeanSonic.Proofs.ServingAndPrompt1081.eff_rem_half_length_dag_1338",
    "LeanSonic.Proofs.ServingAndPrompt1081.one_chunk_delta_completes_without_reyield_1338",
    # Muse-Glimmer SSOT, 16 GB Double-Buffer Offload & 256K Cliff Guard (#1236, #1293, #1342)
    "LeanSonic.Proofs.MuseGlimmerSsot1236.mg_swizzle_offset_in_bounds_1236",
    "LeanSonic.Proofs.MuseGlimmer16GbRecipe.mg_offload_double_buf_adjacent_disjoint_1293",
    "LeanSonic.Proofs.MuseGlimmerSsot1236.mg_solo_splitkv_splits_1342_zero_oob",
    # Mistral-5 / NemoChonk 16 GB Tuning, Deterministic Top-K, Unroll4 & Prefix Reuse (#1292, #1313, #1331, #1346, #1353)
    "LeanSonic.Proofs.NemoChonk16GbTuning1313.nc_elastic_grow_safe_prevents_immediate_shrink_1308",
    "LeanSonic.Proofs.NemoChonkVerifyIdxShare1292.nc_pass2_det_tile_cover_and_order_1346",
    "LeanSonic.Proofs.NemoChonkVerifyIdxShare1292.nc_dsa_mqa_unroll4_exact_trace_eq_1331",
    "LeanSonic.Proofs.NemoChonkVerifyIdxShare1292.nc_prefix_reuse_mode_safe_1353",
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
    for match in KERNEL_BYPASS_RE.finditer(cleaned):
        errors.append(f"{label}: forbidden kernel bypass `{match.group(0)}` detected")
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


def build_locks_payload(
    observed_types: dict[str, str],
    observed_closures: dict[str, str],
) -> dict:
    locks = []
    for name in sorted(observed_types.keys()):
        locks.append(
            {
                "theorem": name,
                "statement_sha256": sha256_text(observed_types[name]),
                "closure_sha256": observed_closures[name],
            }
        )
    return {
        "schema_version": "theorem_locks.v1",
        "locks": locks,
    }


def _parse_expected_locks(raw_locks: dict) -> tuple[dict[str, tuple[str, str]], list[str]]:
    errors: list[str] = []
    parsed: dict[str, tuple[str, str]] = {}
    if not isinstance(raw_locks, dict) or raw_locks.get("schema_version") != "theorem_locks.v1":
        return ({}, ["spec/theorem_locks.json must use schema_version `theorem_locks.v1` with closure_sha256"])
    entries = raw_locks.get("locks")
    if not isinstance(entries, list) or not entries:
        return ({}, ["spec/theorem_locks.json `locks` array is missing or empty"])
    for entry in entries:
        if not isinstance(entry, dict):
            errors.append("Invalid non-object entry in spec/theorem_locks.json")
            continue
        name = entry.get("theorem")
        stmt_sha = entry.get("statement_sha256")
        clos_sha = entry.get("closure_sha256")
        if not isinstance(name, str) or not name:
            errors.append("Invalid theorem name in spec/theorem_locks.json")
            continue
        if name in parsed:
            errors.append(f"Duplicate theorem lock entry: {name}")
            continue
        if not isinstance(stmt_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", stmt_sha):
            errors.append(f"Invalid statement_sha256 for {name}")
            continue
        if not isinstance(clos_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", clos_sha):
            errors.append(f"Missing or invalid closure_sha256 for {name}")
            continue
        parsed[name] = (stmt_sha, clos_sha)
    return (parsed, errors)


def verify_theorem_locks(
    observed_types: dict[str, str],
    observed_closures: dict[str, str],
    raw_expected_locks: dict,
) -> list[str]:
    expected_locks, errors = _parse_expected_locks(raw_expected_locks)
    if errors:
        return errors
    for name, (expected_stmt_sha, expected_clos_sha) in sorted(expected_locks.items()):
        if name not in observed_types:
            errors.append(f"Locked theorem missing from Lean environment: {name}")
            continue
        actual_stmt_sha = sha256_text(observed_types[name])
        if actual_stmt_sha != expected_stmt_sha:
            errors.append(
                f"Locked theorem statement changed: {name} "
                f"(expected {expected_stmt_sha[:16]}..., got {actual_stmt_sha[:16]}...)"
            )
            continue
        actual_clos_sha = observed_closures.get(name, "")
        if actual_clos_sha != expected_clos_sha:
            errors.append(
                f"Locked theorem definition closure changed: {name} "
                f"(expected {expected_clos_sha[:16]}..., got {actual_clos_sha[:16]}...)"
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
) -> tuple[list[str], int, int, int, dict[str, str], dict[str, str]]:
    """Audit EVERY declaration across all project modules via Lean 4 kernel.

    Returns (errors, audited_modules, audited_theorems, emit_kernel_theorems, lock_expr_map, lock_closure_map).
    """
    modules = discover_project_modules(spec_dir)
    if not modules:
        return (["No LeanSonic modules found under spec/"], 0, 0, 0, {}, {})

    imports = ["import Lean"] + [f"import {m}" for m in modules]
    allowed_lean = ", ".join(f"`{ax}" for ax in sorted(ALLOWED_KERNEL_AXIOMS))
    required_lean = ", ".join(f"`{thm}" for thm in REQUIRED_THEOREMS)

    probe_code = "\n".join(imports) + f"""

open Lean in
private partial def lockExpr : Expr → Json
  | .app f x => .arr #["app", lockExpr f, lockExpr x]
  | .lam _ t e b => .arr #["lam", toJson (reprStr b), lockExpr t, lockExpr e]
  | .forallE _ t e b => .arr #["all", toJson (reprStr b), lockExpr t, lockExpr e]
  | .letE _ t v e d => .arr #["let", lockExpr t, lockExpr v, lockExpr e, toJson d]
  | .proj n i e => .arr #["proj", toJson n.toString, toJson i, lockExpr e]
  | .mdata _ e => lockExpr e
  | e => .arr #["atom", toJson (reprStr e)]

open Lean in
#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : Array Name := #[{allowed_lean}]
  let required : Array Name := #[{required_lean}]
  let mut projectModIdxs : Array Nat := #[]
  let mut owned : NameSet := {{}}
  let modNames := env.header.moduleNames
  for i in [:modNames.size] do
    let m := modNames[i]!
    if m == `LeanSonic || m.getRoot == `LeanSonic then
      projectModIdxs := projectModIdxs.push i
      for cn in env.header.moduleData[i]!.constNames do
        owned := owned.insert cn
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
  let mut lockedNames : Array Name := #[]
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
        let declStr := declName.toString
        let isEmitKernel := declStr.startsWith "LeanSonic.Generated.EmitKernel.emit_"
        let isCompilerSynthThm : Bool :=
          let parts := declStr.splitOn "."
          let hasInternalPart := parts.any fun p =>
            p.startsWith "_" || p.startsWith "eq_" || p.startsWith "match_" ||
            p.startsWith "proof_" || p == "induct" || p == "fun_cases" ||
            p == "brecOn" || p == "below" || p == "ibelow" || p == "recOn" ||
            p == "casesOn" || p == "noConfusion" || p == "noConfusionType" ||
            p == "inj" || p == "injEq" || p == "sizeOf_spec" || p == "ofNat_ctorIdx"
          hasInternalPart || declStr.endsWith ".eq_def"
        let isV3TrustCore :=
          !isCompilerSynthThm && (
            declStr.startsWith "LeanSonic.Core." ||
            declStr.startsWith "LeanSonic.Policy." ||
            declStr.startsWith "LeanSonic.Proofs.V3Foundation."
          )
        if isEmitKernel then
          emitKernelCount := emitKernelCount + 1
        if isEmitKernel || isV3TrustCore || lockTargets.contains declName then
          let reprStr := (toString (repr thmVal.type)).replace "\\n" " "
          IO.println s!"[LOCK] {{declName}} ||| {{reprStr}}"
          lockedNames := lockedNames.push declName
      | _ => pure ()
  -- Transitive definition closure lock (#933 / upstream PR #54):
  -- Emit each reachable project-owned declaration once (no proof terms or source positions)
  -- and emit each locked theorem's reachable dependency list.
  let mut emittedDecls : NameSet := {{}}
  for rootName in lockedNames do
    let mut todo : Array Name := #[rootName]
    let mut seen : NameSet := {{}}
    let mut deps : Array String := #[]
    while !todo.isEmpty do
      let n := todo.back!
      todo := todo.pop
      if seen.contains n || !owned.contains n then continue
      seen := seen.insert n
      deps := deps.push n.toString
      let some c := env.find? n | continue
      todo := todo ++ c.type.getUsedConstants
      let mut nextUsed : Array Name := #[]
      let payload : Json ← match c with
        | .defnInfo d =>
          nextUsed := d.value.getUsedConstants
          pure (Json.arr #["def", lockExpr d.value])
        | .inductInfo d =>
          nextUsed := d.ctors.toArray ++ d.all.toArray
          pure (Json.arr #["ind", toJson (d.ctors.map Name.toString), toJson d.numParams])
        | .ctorInfo d => pure (Json.arr #["ctor", toJson d.cidx])
        | .thmInfo _ => pure (Json.str "theorem")
        | .recInfo d =>
          let mut rules : Array Json := #[]
          for rule in d.rules do
            nextUsed := nextUsed ++ rule.rhs.getUsedConstants
            rules := rules.push (lockExpr rule.rhs)
          pure (Json.arr #["rec", Json.arr rules])
        | .quotInfo _ => pure (Json.str "quot")
        | _ =>
          IO.println s!"[VIOLATION_ATTR] {{n}} : unsupported_closure_dep"
          violations := violations + 1
          pure (Json.str "unsupported")
      todo := todo ++ nextUsed
      if !emittedDecls.contains n then
        emittedDecls := emittedDecls.insert n
        let rowJson := (Json.arr #[lockExpr c.type, payload]).compress
        IO.println s!"[DECL] {{n}} ||| {{rowJson}}"
    let depList := (Json.arr (deps.map toJson)).compress
    IO.println s!"[DEPS] {{rootName}} ||| {{depList}}"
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
        return ([f"`lake env lean` failed:\n{proc.stdout}\n{proc.stderr}"], 0, 0, 0, {}, {})

    errors: list[str] = []
    audited_modules = 0
    audited_theorems = 0
    emit_kernel_theorems = 0
    summary_seen = False
    lock_expr_map: dict[str, str] = {}
    decl_json_map: dict[str, object] = {}
    deps_map: dict[str, list[str]] = {}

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
        elif line.startswith("[DECL] "):
            payload = line[len("[DECL] ") :]
            if " ||| " not in payload:
                errors.append(f"Malformed [DECL] line: {line}")
            else:
                name, row_raw = payload.split(" ||| ", 1)
                decl_json_map[name.strip()] = json.loads(row_raw)
        elif line.startswith("[DEPS] "):
            payload = line[len("[DEPS] ") :]
            if " ||| " not in payload:
                errors.append(f"Malformed [DEPS] line: {line}")
            else:
                name, dep_raw = payload.split(" ||| ", 1)
                deps_map[name.strip()] = json.loads(dep_raw)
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

    lock_closure_map: dict[str, str] = {}
    for name in lock_expr_map:
        deps = deps_map.get(name)
        if not deps:
            errors.append(f"Missing transitive closure dependencies for locked theorem: {name}")
            continue
        row: dict[str, object] = {}
        missing_dep = False
        for dep in deps:
            if dep not in decl_json_map:
                errors.append(f"Missing closure payload for declaration `{dep}` (needed by {name})")
                missing_dep = True
                break
            row[dep] = decl_json_map[dep]
        if not missing_dep:
            lock_closure_map[name] = sha256_text(
                json.dumps(row, sort_keys=True, separators=(",", ":"))
            )

    if not summary_seen:
        errors.append("Lean full-environment audit did not emit a [SUMMARY] line")
    elif audited_theorems < len(REQUIRED_THEOREMS):
        errors.append(
            f"Audited theorem count ({audited_theorems}) is smaller than "
            f"REQUIRED_THEOREMS ({len(REQUIRED_THEOREMS)})"
        )

    return (
        errors,
        audited_modules,
        audited_theorems,
        emit_kernel_theorems,
        lock_expr_map,
        lock_closure_map,
    )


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
    # 1. Lexical negative cases (#634 + #933 upstream PR #54 kernel bypass)
    assert audit_source_text("clean.lean", "-- implemented_by in comment\ntheorem ok : True := trivial\n") == []
    for kw, snippet in [
        ("implemented_by", "@[implemented_by evil] def f : Nat := 1\n"),
        ("extern", "@[extern \"c_fn\"] opaque f : Nat\n"),
        ("native_decide", "theorem t : 1 = 1 := by native_decide\n"),
        ("sorry", "theorem t : False := by sorry\n"),
        ("unsafe", "unsafe def bad : Nat := 0\n"),
        ("skipKernelTC", "set_option debug.skipKernelTC true\ntheorem t : True := trivial\n"),
        ("skipKernelTypeCheck", "set_option skipKernelTypeCheck true\ntheorem t : True := trivial\n"),
    ]:
        errs = audit_source_text(f"neg_{kw}.lean", snippet)
        assert errs, f"Negative fixture `{kw}` must fail lexical audit"

    # 2. Theorem statement & transitive closure lock negative cases (#635 + #933)
    real_expr = "Lean.Expr.app (Lean.Expr.const `Eq []) (Lean.Expr.lit 1)"
    real_clos = sha256_text('{"helper":["type","body_v1"]}')
    locks = build_locks_payload(
        {"LeanSonic.Proofs.demo_thm": real_expr},
        {"LeanSonic.Proofs.demo_thm": real_clos},
    )
    assert (
        verify_theorem_locks(
            {"LeanSonic.Proofs.demo_thm": real_expr},
            {"LeanSonic.Proofs.demo_thm": real_clos},
            locks,
        )
        == []
    )
    weakened_expr = "Lean.Expr.const `True []"
    weak_errs = verify_theorem_locks(
        {"LeanSonic.Proofs.demo_thm": weakened_expr},
        {"LeanSonic.Proofs.demo_thm": real_clos},
        locks,
    )
    assert weak_errs and "statement changed" in weak_errs[0], "Weakening theorem to True must fail lock check"

    drifted_clos = sha256_text('{"helper":["type","body_weakened"]}')
    clos_errs = verify_theorem_locks(
        {"LeanSonic.Proofs.demo_thm": real_expr},
        {"LeanSonic.Proofs.demo_thm": drifted_clos},
        locks,
    )
    assert clos_errs and "closure changed" in clos_errs[0], (
        "Mutating transitive auxiliary def must fail closure_sha256 check"
    )

    print(
        "[PASS] Gate 1 self-test: 1 clean + 7 lexical negative cases "
        "(implemented_by/extern/native_decide/sorry/unsafe/skipKernelTC/skipKernelTypeCheck) "
        "+ statement-lock & closure_sha256 weakening cases verified."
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

    (
        ax_errors,
        audited_modules,
        audited_theorems,
        emit_kernel_theorems,
        lock_expr_map,
        lock_closure_map,
    ) = audit_kernel_axioms(spec_dir)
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

    computed_locks_payload = build_locks_payload(lock_expr_map, lock_closure_map)
    locks_count = len(computed_locks_payload["locks"])
    if args.update_locks:
        locks_path.write_text(json.dumps(computed_locks_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] Wrote {locks_count} theorem locks (with closure_sha256) to {locks_path}")
    else:
        if not locks_path.is_file():
            print("[FAIL] spec/theorem_locks.json is missing (run with --update-locks).", file=sys.stderr)
            return 1
        expected_locks = json.loads(locks_path.read_text(encoding="utf-8"))
        lock_errors = verify_theorem_locks(lock_expr_map, lock_closure_map, expected_locks)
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
        locks_count,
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
        f"{emit_kernel_theorems} EmitKernel theorems, {locks_count} locked statements+closures, "
        f"receipt.v1.json synced)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
