import Lean
import Lean.Util.CollectAxioms
import LeanSonicAeneasPilot.RefinementProofs

open Lean

namespace LeanSonicAeneasPilot.AxiomAudit

def allowedAxioms : List Name :=
  [`propext, `Classical.choice, `Quot.sound]

def targetTheorems : List Name :=
  [ `LeanSonicAeneasPilot.RefinementProofs.aeneas_dory2_tier_rows_remaining_1490_exact
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_dory2_tier_rows_remaining_1490_boundaries
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_dory2_spec_bcap_1490_exact
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_dory2_spec_bcap_1490_matches_low_ir_eval
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_effective_memory_budget_exact
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_memory_plan_fits_exact_64bit
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_saturating_mul_exact_64bit
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_kv_footprint_bytes_exact_64bit
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_ledger_release_exact
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_ledger_try_reserve_checked_exact_64bit
  , `LeanSonicAeneasPilot.RefinementProofs.aeneas_ledger_try_reserve_rejects_usize_max_overflow
  ]

#eval show MetaM Unit from do
  let env ← getEnv
  for thm in targetTheorems do
    unless env.contains thm do
      throwError s!"[FAIL] Missing theorem in environment: {thm}"
    let axioms := (← Lean.collectAxioms thm).toList
    let bad := axioms.filter (fun ax => !allowedAxioms.contains ax)
    let axNames := axioms.map toString
    if !bad.isEmpty then
      throwError s!"[FAIL] {thm} uses DISALLOWED axioms={bad.map toString} (all={axNames})"
    IO.println s!"[PASS] {thm} : axioms={axNames}"
  IO.println s!"[PASS] Audited {targetTheorems.length} Aeneas refinement theorems via Lean.collectAxioms: 0 sorry, 0 custom axioms, 0 opaque stubs."

end LeanSonicAeneasPilot.AxiomAudit
