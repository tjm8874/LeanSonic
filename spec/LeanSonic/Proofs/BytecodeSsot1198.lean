/-
  LeanSonic — SESpec Pilot LowRustIR Guards for `bytecode.rs` (#1198)
  ===================================================================
  Clean-room SESpec-inspired (arXiv:2506.09550) path-condition extraction +
  AuXSpec-inspired (arXiv:2611.21421) executable-mirror agreement guards for
  `crates/leansonic-core/src/bytecode.rs`.
  Ideas only; zero external code copied.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.BytecodeSsot1198

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

def bytecodeVisitsEmpty1198Spec (visitsLen : Nat) : Bool :=
  decide (visitsLen = 0)

def bytecodeVisitMismatch1198Spec (visitIndex idx : Nat) : Bool :=
  decide (visitIndex ≠ idx)

def bytecodeLayerOob1198Spec (layerId maxLayers : Nat) : Bool :=
  decide (maxLayers ≤ layerId)

def bytecodeResBranches1198Spec (isQuad : Bool) : Nat :=
  if isQuad then 4 else 1

def bytecodeInk2PhysLayer1198Spec (v : Nat) : Nat :=
  if v < 6 then v
  else if v < 42 then 6 + ((v - 6) % 12)
  else 18 + (v - 42)

def bytecodeIsFullAttnVisit1198Spec (v : Nat) : Bool :=
  decide (v % 4 = 3)

/-! ## Gate 1 Formal Theorems -/

/-- **Theorem 1 (`bytecode_ink2_phys_layer_in_bounds_1198`)**:
    Every visit `v < 48` maps to a physical layer strictly `< 24` (`bound` + `cap_preservation`). -/
theorem bytecode_ink2_phys_layer_in_bounds_1198 (v : Nat) (h : v < 48) :
    bytecodeInk2PhysLayer1198Spec v < 24 := by
  unfold bytecodeInk2PhysLayer1198Spec
  by_cases h1 : v < 6
  · simp [h1]; omega
  · by_cases h2 : v < 42
    · simp [h1, h2]; omega
    · simp [h1, h2]; omega

/-- **Theorem 2 (`bytecode_res_branches_bounds_1198`)**:
    Residual branch count is strictly `1` (SingleStream) or `4` (QuadGatedStream). -/
theorem bytecode_res_branches_bounds_1198 (isQuad : Bool) :
    bytecodeResBranches1198Spec isQuad = 1 ∨ bytecodeResBranches1198Spec isQuad = 4 := by
  cases isQuad <;> simp [bytecodeResBranches1198Spec]

/-- **Theorem 3 (`bytecode_full_attn_period_1198`)**:
    Full-attention / QSA occurs strictly on `v % 4 = 3` (12 out of 48 visits). -/
theorem bytecode_full_attn_period_1198 (v : Nat) :
    bytecodeIsFullAttnVisit1198Spec v = true ↔ v % 4 = 3 := by
  simp [bytecodeIsFullAttnVisit1198Spec]

/-! ## Layer 2 LowRustIR Declarations (`#1198`) -/

def irBytecodeVisitsEmpty1198Fn : FnDecl :=
  { name := "bytecode_visits_empty_1198_ir"
    doc := "SESpec #1198: true iff VisitProgram.visits is empty."
    params := [("visits_len", .u64)]
    body := .retBool (.eq (.var "visits_len") (.lit 0)) }

def irBytecodeVisitMismatch1198Fn : FnDecl :=
  { name := "bytecode_visit_mismatch_1198_ir"
    doc := "SESpec #1198: true iff visit_index != expected idx."
    params := [("visit_index", .u64), ("idx", .u64)]
    body := .retBool (.not (.eq (.var "visit_index") (.var "idx"))) }

def irBytecodeLayerOob1198Fn : FnDecl :=
  { name := "bytecode_layer_oob_1198_ir"
    doc := "SESpec #1198: true iff physical_layer_id >= physical_layers."
    params := [("layer_id", .u64), ("max_layers", .u64)]
    body := .retBool (.le (.var "max_layers") (.var "layer_id")) }

def irBytecodeResBranches1198Fn : FnDecl :=
  { name := "bytecode_res_branches_1198_ir"
    doc := "SESpec #1198: residual stream branch count (QuadGatedStream=4, SingleStream=1)."
    params := [("is_quad", .bool)]
    body := .retU64 (.ite (.var "is_quad") (.lit 4) (.lit 1)) }

def irBytecodeInk2PhysLayer1198Fn : FnDecl :=
  { name := "bytecode_ink2_phys_layer_1198_ir"
    doc := "SESpec #1198: Inkling-2-Mini 48-visit -> 24-layer mapping (Prelude/3xLoop/Coda)."
    params := [("v", .u64)]
    body := .retU64
      (.ite (.lt (.var "v") (.lit 6))
        (.var "v")
        (.ite (.lt (.var "v") (.lit 42))
          (.satAdd (.lit 6) (.mod (.satSub (.var "v") (.lit 6)) (.lit 12)))
          (.satAdd (.lit 18) (.satSub (.var "v") (.lit 42))))) }

def irBytecodeIsFullAttnVisit1198Fn : FnDecl :=
  { name := "bytecode_is_full_attn_visit_1198_ir"
    doc := "SESpec #1198: true iff visit v is a 3:1 FullAttention / QSA slot (v % 4 == 3)."
    params := [("v", .u64)]
    body := .retBool (.eq (.mod (.var "v") (.lit 4)) (.lit 3)) }

def bytecodeSsot1198Fns : List FnDecl :=
  [ irBytecodeVisitsEmpty1198Fn
  , irBytecodeVisitMismatch1198Fn
  , irBytecodeLayerOob1198Fn
  , irBytecodeResBranches1198Fn
  , irBytecodeInk2PhysLayer1198Fn
  , irBytecodeIsFullAttnVisit1198Fn ]

/-- **Theorem 4 (`ir_bytecode_ssot_1198_exact`)**:
    Universal LowRustIR equivalence for all 6 SESpec-generated guards in `bytecode.rs`. -/
theorem ir_bytecode_ssot_1198_exact (visitsLen visitIndex idx layerId maxLayers v : Nat)
    (isQuad : Bool) (hV : v < 48) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "visits_len" => visitsLen | "visit_index" => visitIndex
          | "idx" => idx | "layer_id" => layerId | "max_layers" => maxLayers
          | "v" => v | _ => 0
        boolVal := fun s => match s with | "is_quad" => isQuad | _ => false }
    evalBool env (.eq (.var "visits_len") (.lit 0)) = bytecodeVisitsEmpty1198Spec visitsLen ∧
    evalBool env (.not (.eq (.var "visit_index") (.var "idx"))) = bytecodeVisitMismatch1198Spec visitIndex idx ∧
    evalBool env (.le (.var "max_layers") (.var "layer_id")) = bytecodeLayerOob1198Spec layerId maxLayers ∧
    evalU64 env (.ite (.var "is_quad") (.lit 4) (.lit 1)) = bytecodeResBranches1198Spec isQuad ∧
    evalU64 env (.ite (.lt (.var "v") (.lit 6)) (.var "v")
      (.ite (.lt (.var "v") (.lit 42))
        (.satAdd (.lit 6) (.mod (.satSub (.var "v") (.lit 6)) (.lit 12)))
        (.satAdd (.lit 18) (.satSub (.var "v") (.lit 42))))) = bytecodeInk2PhysLayer1198Spec v ∧
    evalBool env (.eq (.mod (.var "v") (.lit 4)) (.lit 3)) = bytecodeIsFullAttnVisit1198Spec v := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [bytecodeVisitsEmpty1198Spec, evalBool, evalU64, show Nat.min u64MaxNat 0 = 0 by decide]
  · simp [bytecodeVisitMismatch1198Spec, evalBool, evalU64]
  · simp [bytecodeLayerOob1198Spec, evalBool, evalU64]
  · cases isQuad <;> simp [bytecodeResBranches1198Spec, evalBool, evalU64,
      show Nat.min u64MaxNat 4 = 4 by decide, show Nat.min u64MaxNat 1 = 1 by decide]
  · unfold bytecodeInk2PhysLayer1198Spec
    by_cases h1 : v < 6
    · simp [h1, evalBool, evalU64, show Nat.min u64MaxNat 6 = 6 by decide]
    · by_cases h2 : v < 42
      · simp [h1, h2, evalBool, evalU64, satAdd64,
          show Nat.min u64MaxNat 6 = 6 by decide,
          show Nat.min u64MaxNat 42 = 42 by decide,
          show Nat.min u64MaxNat 12 = 12 by decide]
        exact Nat.min_eq_right (by have : (v - 6) % 12 < 12 := Nat.mod_lt _ (by decide); unfold u64MaxNat; omega)
      · simp [h1, h2, evalBool, evalU64, satAdd64,
          show Nat.min u64MaxNat 6 = 6 by decide,
          show Nat.min u64MaxNat 42 = 42 by decide,
          show Nat.min u64MaxNat 18 = 18 by decide]
        exact Nat.min_eq_right (by unfold u64MaxNat; omega)
  · simp [bytecodeIsFullAttnVisit1198Spec, evalBool, evalU64,
      show Nat.min u64MaxNat 4 = 4 by decide, show Nat.min u64MaxNat 3 = 3 by decide]

end LeanSonic.Proofs.BytecodeSsot1198
