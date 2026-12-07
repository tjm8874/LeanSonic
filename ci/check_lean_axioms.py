#!/usr/bin/env python3
"""Gate 1 — Lean 4 Axiom & `sorry` Auditor (`ci/check_lean_axioms.py`).

Enforces two independent formal-verification invariants across the entire Lean 4
specification under `spec/`:
1. Lexical/AST Hygiene: Strips comments across all `.lean` files under `spec/` and
   rejects any occurrence of `sorry`, `admit`, `axiom`, or `unsafe`.
2. Full-Environment Kernel Audit: Imports every `LeanSonic` module under `spec/`,
   enumerates ALL `ConstantInfo.thmInfo` declarations defined in project modules
   via the Lean 4 kernel environment (`Lean.collectAxioms`), verifies every
   `REQUIRED_THEOREMS` entry exists, and rejects any axiom outside the three
   standard foundational kernel axioms (`propext`, `Classical.choice`, `Quot.sound`)
   — blocking `sorryAx`, `Lean.ofReduceBool` (`native_decide`),
   `Lean.trustCompiler`, `_native.bv_decide.*`, and custom axioms everywhere.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

FORBIDDEN_TOKENS = re.compile(r"\b(sorry|admit|axiom|unsafe)\b")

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


def audit_sources(spec_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for lean_file in sorted(spec_dir.rglob("*.lean")):
        if ".lake" in lean_file.parts:
            continue
        cleaned = strip_lean_comments(lean_file.read_text(encoding="utf-8"))
        for match in FORBIDDEN_TOKENS.finditer(cleaned):
            errors.append(f"{lean_file}: forbidden keyword `{match.group(1)}` detected")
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


def audit_kernel_axioms(spec_dir: pathlib.Path) -> tuple[list[str], int, int]:
    """Audit EVERY `.thmInfo` declaration across all project modules via Lean 4 kernel."""
    modules = discover_project_modules(spec_dir)
    if not modules:
        return (["No LeanSonic modules found under spec/"], 0, 0)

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
  for req in required do
    match env.find? req with
    | some (ConstantInfo.thmInfo _) => pure ()
    | _ =>
      IO.println s!"[MISSING] {{req}}"
      violations := violations + 1
  let mut audited : Nat := 0
  for (declName, info) in env.constants.map₁.toList do
    match info with
    | ConstantInfo.thmInfo _ =>
      let inProject :=
        match env.getModuleIdxFor? declName with
        | some modIdx => projectModIdxs.contains modIdx.toNat
        | none => false
      if inProject then
        audited := audited + 1
        let axioms ← Lean.collectAxioms declName
        for ax in axioms do
          if !allowed.contains ax then
            IO.println s!"[VIOLATION] {{declName}} : {{ax}}"
            violations := violations + 1
    | _ => pure ()
  IO.println s!"[SUMMARY] modules={{projectModIdxs.size}} theorems={{audited}} violations={{violations}}"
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
        return ([f"`lake env lean` failed:\n{proc.stdout}\n{proc.stderr}"], 0, 0)

    errors: list[str] = []
    audited_modules = 0
    audited_theorems = 0
    summary_seen = False

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[VIOLATION]"):
            errors.append(f"Disallowed axiom detected: {line}")
        elif line.startswith("[MISSING]"):
            errors.append(f"Required theorem missing from environment: {line}")
        elif line.startswith("[SUMMARY]"):
            summary_seen = True
            m = re.match(r"\[SUMMARY\]\s+modules=(\d+)\s+theorems=(\d+)\s+violations=(\d+)", line)
            if not m:
                errors.append(f"Malformed audit summary line: {line}")
            else:
                audited_modules = int(m.group(1))
                audited_theorems = int(m.group(2))
                summary_violations = int(m.group(3))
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

    return (errors, audited_modules, audited_theorems)


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    spec_dir = repo_root / "spec"

    src_errors = audit_sources(spec_dir)
    if src_errors:
        for e in src_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    ax_errors, audited_modules, audited_theorems = audit_kernel_axioms(spec_dir)
    if ax_errors:
        for e in ax_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(
        f"[PASS] Gate 1: Audited ALL {audited_theorems} Lean 4 theorems across "
        f"{audited_modules} project modules "
        f"(0 `sorry`, 0 custom `axiom`, 0 native/compiler axioms, kernel environment clean)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
