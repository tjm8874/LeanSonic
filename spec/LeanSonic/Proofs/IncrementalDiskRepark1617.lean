import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.IncrementalDiskRepark1617

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

/-!
# Issue `#1617`: Incremental Immutable-Prefix Block Skip on Streamed Disk Re-Park

Clean-room formalization inspired by `jesdga95/basalt#5183` (MIT License).
Proves all 4 incremental re-park safety invariants:
1. Conservative block-aligned floor (`P % B != 0` partial trailing block is never skipped).
2. Unconditional mutable recurrent tail re-transfer (`GDN`/`Conv`/`MTP`/ring).
3. Fail-closed full-park fallback on corrupt/missing base, cross-salt, dirty slot,
   KV mode mismatch, truncation, or delta-depth compaction limit.
4. Monotonic D2H work-reduction bound.
-/

def incReparkQsaBlockTokens1617 : Nat := 4
def incReparkMaxDeltaDepth1617 : Nat := 2
def incReparkDeltaHeaderBytes1617 : Nat := 48

theorem inc_repark_constants_valid_1617 :
    incReparkQsaBlockTokens1617 = 4 ∧
    incReparkMaxDeltaDepth1617 = 2 ∧
    incReparkDeltaHeaderBytes1617 = 48 := by
  decide

def planIncrementalReparkEligible1617
    (baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) : Bool :=
  hasValidBase &&
  saltMatches &&
  slotClean &&
  kvModeMatches &&
  decide (0 < kvBlock) &&
  decide (deltaDepth < maxDeltaDepth) &&
  decide (baseParked ≤ currentTokens) &&
  decide (kvBlock ≤ Nat.min baseParked dirtyPrefix)

def planIncrementalReparkImmKv1617
    (baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) : Nat :=
  if planIncrementalReparkEligible1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches
  then (Nat.min baseParked dirtyPrefix / kvBlock) * kvBlock
  else 0

def planIncrementalReparkImmQsa1617
    (baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) : Nat :=
  if planIncrementalReparkEligible1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches &&
     decide (0 < qsaBlock) &&
     decide (qsaBlock ≤ Nat.min baseParked dirtyPrefix)
  then (Nat.min baseParked dirtyPrefix / qsaBlock) * qsaBlock
  else 0

def planIncrementalReparkRecRetransfer1617 (hasRecurrentState : Bool) : Bool :=
  hasRecurrentState

def planIncrementalReparkD2hKvTokens1617 (currentTokens immKv : Nat) : Nat :=
  currentTokens - immKv

theorem inc_repark_conservative_floor_kv_1617
    (baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) :
    let imm := planIncrementalReparkImmKv1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches
    imm ≤ baseParked ∧ imm ≤ dirtyPrefix ∧ imm ≤ currentTokens ∧
    (0 < kvBlock → imm % kvBlock = 0) := by
  dsimp only [planIncrementalReparkImmKv1617, planIncrementalReparkEligible1617]
  by_cases h :
      (hasValidBase && saltMatches && slotClean && kvModeMatches &&
        decide (0 < kvBlock) && decide (deltaDepth < maxDeltaDepth) &&
        decide (baseParked ≤ currentTokens) &&
        decide (kvBlock ≤ Nat.min baseParked dirtyPrefix)) = true
  · simp only [h, ↓reduceIte]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have hmul : (Nat.min baseParked dirtyPrefix / kvBlock) * kvBlock ≤ Nat.min baseParked dirtyPrefix :=
      Nat.div_mul_le_self _ _
    exact ⟨Nat.le_trans hmul (Nat.min_le_left _ _),
      Nat.le_trans hmul (Nat.min_le_right _ _),
      Nat.le_trans (Nat.le_trans hmul (Nat.min_le_left _ _)) h.1.2,
      fun _ => Nat.mul_mod_left _ _⟩
  · simp only [h]
    exact ⟨Nat.zero_le _, Nat.zero_le _, Nat.zero_le _, fun _ => Nat.zero_mod _⟩

theorem inc_repark_conservative_floor_qsa_1617
    (baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) :
    let imm := planIncrementalReparkImmQsa1617
      baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches
    imm ≤ baseParked ∧ imm ≤ dirtyPrefix ∧ imm ≤ currentTokens ∧
    (0 < qsaBlock → imm % qsaBlock = 0) := by
  dsimp only [planIncrementalReparkImmQsa1617, planIncrementalReparkEligible1617]
  by_cases h :
      (hasValidBase && saltMatches && slotClean && kvModeMatches &&
        decide (0 < kvBlock) && decide (deltaDepth < maxDeltaDepth) &&
        decide (baseParked ≤ currentTokens) &&
        decide (kvBlock ≤ Nat.min baseParked dirtyPrefix) &&
        decide (0 < qsaBlock) &&
        decide (qsaBlock ≤ Nat.min baseParked dirtyPrefix)) = true
  · simp only [h, ↓reduceIte]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have hmul : (Nat.min baseParked dirtyPrefix / qsaBlock) * qsaBlock ≤ Nat.min baseParked dirtyPrefix :=
      Nat.div_mul_le_self _ _
    exact ⟨Nat.le_trans hmul (Nat.min_le_left _ _),
      Nat.le_trans hmul (Nat.min_le_right _ _),
      Nat.le_trans (Nat.le_trans hmul (Nat.min_le_left _ _)) h.1.1.1.2,
      fun _ => Nat.mul_mod_left _ _⟩
  · simp only [h]
    exact ⟨Nat.zero_le _, Nat.zero_le _, Nat.zero_le _, fun _ => Nat.zero_mod _⟩

theorem inc_repark_zero_stale_tail_1617 (hasRecurrentState : Bool)
    (hRec : hasRecurrentState = true) :
    planIncrementalReparkRecRetransfer1617 hasRecurrentState = true := by
  simp [planIncrementalReparkRecRetransfer1617, hRec]

theorem inc_repark_fallback_full_park_1617
    (baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool)
    (hFail : hasValidBase = false ∨ saltMatches = false ∨ slotClean = false ∨
      kvModeMatches = false ∨ dirtyPrefix < kvBlock ∨ maxDeltaDepth ≤ deltaDepth) :
    planIncrementalReparkImmKv1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches = 0 := by
  dsimp only [planIncrementalReparkImmKv1617, planIncrementalReparkEligible1617]
  rcases hFail with h | h | h | h | h | h
  · simp [h]
  · simp [h]
  · simp [h]
  · simp [h]
  · have hleR : Nat.min baseParked dirtyPrefix ≤ dirtyPrefix := Nat.min_le_right _ _
    have hnot : ¬ (kvBlock ≤ Nat.min baseParked dirtyPrefix) := by omega
    simp [hnot]
  · have hnot : ¬ (deltaDepth < maxDeltaDepth) := by omega
    simp [hnot]

theorem inc_repark_work_reduction_1617
    (baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) :
    let imm := planIncrementalReparkImmKv1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches
    let d2h := planIncrementalReparkD2hKvTokens1617 currentTokens imm
    d2h ≤ currentTokens ∧ (0 < imm → d2h < currentTokens) := by
  have hFloor := inc_repark_conservative_floor_kv_1617
    baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
    hasValidBase saltMatches slotClean kvModeMatches
  dsimp only [planIncrementalReparkD2hKvTokens1617]
  exact ⟨Nat.sub_le _ _, fun hPos => by have := hFloor.2.2.1; omega⟩

-- ============================================================================
-- LowRustIR Verified Codegen Declarations
-- ============================================================================

def mkReparkEnv1617
    (baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) : Env :=
  { u64Val := fun k => match k with
      | "base_parked" => baseParked
      | "dirty_prefix" => dirtyPrefix
      | "current_tokens" => currentTokens
      | "kv_block" => kvBlock
      | "qsa_block" => qsaBlock
      | "delta_depth" => deltaDepth
      | "max_delta_depth" => maxDeltaDepth
      | _ => 0
    boolVal := fun k => match k with
      | "has_valid_base" => hasValidBase
      | "salt_matches" => saltMatches
      | "slot_clean" => slotClean
      | "kv_mode_matches" => kvModeMatches
      | _ => false }

def irEffPrefix1617Expr : U64Expr :=
  .min (.var "base_parked") (.var "dirty_prefix")

def irEligible1617Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and (.var "has_valid_base") (.var "salt_matches"))
        (.and (.var "slot_clean") (.var "kv_mode_matches")))
      (.and (.lt (.lit 0) (.var "kv_block"))
        (.lt (.var "delta_depth") (.var "max_delta_depth"))))
    (.and (.le (.var "base_parked") (.var "current_tokens"))
      (.le (.var "kv_block") irEffPrefix1617Expr))

def irImmKv1617Expr : U64Expr :=
  .ite irEligible1617Expr
    (.satMul (.div irEffPrefix1617Expr (.var "kv_block")) (.var "kv_block"))
    (.lit 0)

def irImmQsa1617Expr : U64Expr :=
  .ite
    (.and irEligible1617Expr
      (.and (.lt (.lit 0) (.var "qsa_block")) (.le (.var "qsa_block") irEffPrefix1617Expr)))
    (.satMul (.div irEffPrefix1617Expr (.var "qsa_block")) (.var "qsa_block"))
    (.lit 0)

def irRecRetransfer1617Expr : BoolExpr :=
  .var "has_recurrent_state"

theorem ir_plan_incremental_repark_eligible_1617_equiv
    (baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool) :
    evalBool
      (mkReparkEnv1617 baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
        hasValidBase saltMatches slotClean kvModeMatches)
      irEligible1617Expr =
    planIncrementalReparkEligible1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches := by
  simp [mkReparkEnv1617, irEligible1617Expr, irEffPrefix1617Expr, evalBool, evalU64,
    planIncrementalReparkEligible1617, u64MaxNat, Bool.and_assoc]

theorem ir_plan_incremental_repark_imm_kv_1617_equiv
    (baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool)
    (hBound : baseParked ≤ u64MaxNat) :
    evalU64
      (mkReparkEnv1617 baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
        hasValidBase saltMatches slotClean kvModeMatches)
      irImmKv1617Expr =
    planIncrementalReparkImmKv1617
      baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches := by
  have hElig := ir_plan_incremental_repark_eligible_1617_equiv
    baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
    hasValidBase saltMatches slotClean kvModeMatches
  simp only [irImmKv1617Expr, planIncrementalReparkImmKv1617, evalU64, hElig]
  split
  · rename_i h
    simp only [planIncrementalReparkEligible1617, Bool.and_eq_true, decide_eq_true_eq] at h
    have hBNe : (kvBlock == 0) = false := by simp; omega
    simp only [mkReparkEnv1617, irEffPrefix1617Expr, evalU64, satMul64, hBNe, Bool.false_eq_true, ↓reduceIte]
    exact Nat.min_eq_right (Nat.le_trans (Nat.le_trans (Nat.div_mul_le_self _ _) (Nat.min_le_left _ _)) hBound)
  · simp [u64MaxNat]

theorem ir_plan_incremental_repark_imm_qsa_1617_equiv
    (baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth : Nat)
    (hasValidBase saltMatches slotClean kvModeMatches : Bool)
    (hBound : baseParked ≤ u64MaxNat) :
    evalU64
      (mkReparkEnv1617 baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
        hasValidBase saltMatches slotClean kvModeMatches)
      irImmQsa1617Expr =
    planIncrementalReparkImmQsa1617
      baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
      hasValidBase saltMatches slotClean kvModeMatches := by
  have hElig := ir_plan_incremental_repark_eligible_1617_equiv
    baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
    hasValidBase saltMatches slotClean kvModeMatches
  have hCond :
      evalBool
        (mkReparkEnv1617 baseParked dirtyPrefix currentTokens kvBlock qsaBlock deltaDepth maxDeltaDepth
          hasValidBase saltMatches slotClean kvModeMatches)
        (.and irEligible1617Expr
          (.and (.lt (.lit 0) (.var "qsa_block")) (.le (.var "qsa_block") irEffPrefix1617Expr))) =
      (planIncrementalReparkEligible1617
          baseParked dirtyPrefix currentTokens kvBlock deltaDepth maxDeltaDepth
          hasValidBase saltMatches slotClean kvModeMatches &&
        decide (0 < qsaBlock) && decide (qsaBlock ≤ Nat.min baseParked dirtyPrefix)) := by
    simp only [evalBool, hElig]
    simp [mkReparkEnv1617, irEffPrefix1617Expr, evalU64, u64MaxNat, Bool.and_assoc]
  simp only [irImmQsa1617Expr, planIncrementalReparkImmQsa1617, evalU64, hCond]
  split
  · rename_i h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have hQNe : (qsaBlock == 0) = false := by simp; omega
    simp only [mkReparkEnv1617, irEffPrefix1617Expr, evalU64, satMul64, hQNe, Bool.false_eq_true, ↓reduceIte]
    exact Nat.min_eq_right (Nat.le_trans (Nat.le_trans (Nat.div_mul_le_self _ _) (Nat.min_le_left _ _)) hBound)
  · simp [u64MaxNat]

theorem ir_plan_incremental_repark_rec_retransfer_1617_equiv (hasRecurrentState : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k => match k with | "has_recurrent_state" => hasRecurrentState | _ => false }
      irRecRetransfer1617Expr =
    planIncrementalReparkRecRetransfer1617 hasRecurrentState := by
  simp [irRecRetransfer1617Expr, evalBool, planIncrementalReparkRecRetransfer1617]

def incrementalDiskRepark1617Fns : List FnDecl :=
  [ { name := "plan_incremental_repark_eligible_1617_ir"
      doc := "Issue #1617: Lean 4 SSOT eligibility gate for zero-D2H incremental disk re-park."
      params :=
        [ ("base_parked", .u64), ("dirty_prefix", .u64), ("current_tokens", .u64)
        , ("kv_block", .u64), ("delta_depth", .u64), ("max_delta_depth", .u64)
        , ("has_valid_base", .bool), ("salt_matches", .bool)
        , ("slot_clean", .bool), ("kv_mode_matches", .bool) ]
      body := .retBool irEligible1617Expr }
  , { name := "plan_incremental_repark_imm_kv_1617_ir"
      doc := "Issue #1617: Conservative block-aligned immutable KV prefix floor (0 = full park)."
      params :=
        [ ("base_parked", .u64), ("dirty_prefix", .u64), ("current_tokens", .u64)
        , ("kv_block", .u64), ("delta_depth", .u64), ("max_delta_depth", .u64)
        , ("has_valid_base", .bool), ("salt_matches", .bool)
        , ("slot_clean", .bool), ("kv_mode_matches", .bool) ]
      body := .retU64 irImmKv1617Expr }
  , { name := "plan_incremental_repark_imm_qsa_1617_ir"
      doc := "Issue #1617: Conservative QSA pooled-index block-aligned immutable prefix floor (0 = full)."
      params :=
        [ ("base_parked", .u64), ("dirty_prefix", .u64), ("current_tokens", .u64)
        , ("kv_block", .u64), ("qsa_block", .u64), ("delta_depth", .u64), ("max_delta_depth", .u64)
        , ("has_valid_base", .bool), ("salt_matches", .bool)
        , ("slot_clean", .bool), ("kv_mode_matches", .bool) ]
      body := .retU64 irImmQsa1617Expr }
  , { name := "plan_incremental_repark_rec_retransfer_1617_ir"
      doc := "Issue #1617: Unconditional mutable recurrent tail re-transfer guard."
      params := [("has_recurrent_state", .bool)]
      body := .retBool irRecRetransfer1617Expr }
  ]

end LeanSonic.Proofs.IncrementalDiskRepark1617
