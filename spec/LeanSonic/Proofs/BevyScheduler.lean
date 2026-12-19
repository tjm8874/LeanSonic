/-
  LeanSonic — Bevy Runahead Expert Scheduler SSOT Proofs (`Issue #1056`)
  ======================================================================
  Single Source of Truth for `crates/leansonic-core/src/qwen4_gpu/bevy_scheduler.rs`:
  - Constants (`Q4_NUM_EXPERTS_SSOT`, `Q4_TOP_K_SSOT`, `BEVY_HIT_DECAY_PERIOD_SSOT`,
    `BEVY_HIT_WEIGHT_SSOT`, `BEVY_MAX_SLOT_HITS_SSOT`, `Q4_NVFP4_*_STRIDE_SSOT`,
    `Q4_NVFP4_EXPERT_BYTES_SSOT`).
  - `LowRustIR` helpers (`bevy_clamp_cap_slots_ir`, `bevy_lru_victim_score_ir`,
    `bevy_valid_expert_id_ir`, `bevy_wave_fits_ir`, `bevy_top8_slice_valid_ir`).
  - Proofs of stride sum, deadlock freedom (`cap ≥ top_k`), unpinned LRU slot existence,
    and universal `LowRustIR` equivalence.
-/

import LeanSonic.Axioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.BevyScheduler

open LeanSonic.Core.HardwareAxioms

def q4NumExperts1056 : Nat := 256
def q4TopK1056 : Nat := 8
def bevyHitDecayPeriod1056 : Nat := 256
def bevyHitWeight1056 : Nat := 2
def bevyMaxSlotHits1056 : Nat := 32
def bevySharedStageMaxSlots1056 : Nat := 64
def bevyHeadroomMiB1056 : Nat := 64
def bevyBudgetNum1056 : Nat := 80
def bevyBudgetDen1056 : Nat := 100

def q4Nvfp4GuStride1056 : Nat := 1048576
def q4Nvfp4GuscStride1056 : Nat := 131072
def q4Nvfp4Gusc2Stride1056 : Nat := 8
def q4Nvfp4DnStride1056 : Nat := 524288
def q4Nvfp4DnscStride1056 : Nat := 65536
def q4Nvfp4Dnsc2Stride1056 : Nat := 4
def q4Nvfp4ExpertBytes1056 : Nat :=
  q4Nvfp4GuStride1056 + q4Nvfp4GuscStride1056 + q4Nvfp4Gusc2Stride1056 +
  q4Nvfp4DnStride1056 + q4Nvfp4DnscStride1056 + q4Nvfp4Dnsc2Stride1056

theorem bevy_expert_bytes_exact_1056 :
    q4Nvfp4ExpertBytes1056 = 1769484 ∧
    q4TopK1056 ≤ bevySharedStageMaxSlots1056 ∧
    bevySharedStageMaxSlots1056 ≤ q4NumExperts1056 := by
  decide

def bevyClampCapSlots (capSlots : Nat) : Nat :=
  Nat.min q4NumExperts1056 (Nat.max q4TopK1056 capSlots)

def bevyLruVictimScore (lastTick hits : Nat) : Nat :=
  satAdd64 lastTick (satMul64 hits bevyHitWeight1056)

def bevyValidExpertId (isNonneg : Bool) (eu : Nat) : Bool :=
  isNonneg && decide (eu < q4NumExperts1056)

def bevyWaveFits (uniq add capSlots : Nat) : Bool :=
  decide (uniq + add ≤ capSlots)

def bevyTop8SliceValid (top8Len c : Nat) : Bool :=
  decide (c * q4TopK1056 ≤ top8Len)

/-- Deadlock freedom (`#1056`): `bevyClampCapSlots` always satisfies `8 ≤ cap ≤ 256`,
    so any single sequence (`uniq = 0`, `add ≤ 8`) fits in a wave without deadlock. -/
theorem bevy_single_seq_always_fits_1056 (capSlots add : Nat) (hAdd : add ≤ q4TopK1056) :
    q4TopK1056 ≤ bevyClampCapSlots capSlots ∧
    bevyClampCapSlots capSlots ≤ q4NumExperts1056 ∧
    bevyWaveFits 0 add (bevyClampCapSlots capSlots) = true := by
  unfold bevyClampCapSlots bevyWaveFits q4TopK1056 q4NumExperts1056 at *
  have hGe : 8 ≤ Nat.min 256 (Nat.max 8 capSlots) := Nat.le_min.mpr ⟨by omega, Nat.le_max_left _ _⟩
  have hLe : Nat.min 256 (Nat.max 8 capSlots) ≤ 256 := Nat.min_le_left _ _
  refine ⟨hGe, hLe, ?_⟩
  simp only [decide_eq_true_eq]
  omega

/-- Unpinned LRU victim existence (`#1056`): whenever `uniqueNeeded ≤ capSlots` and at least
    one needed expert is missing (`pinnedPresent < uniqueNeeded`), strictly at least 1 cache
    slot is unpinned (`pinnedPresent + 1 ≤ capSlots`). -/
theorem bevy_unpinned_slot_exists_1056 (uniqueNeeded capSlots pinnedPresent : Nat)
    (hFit : uniqueNeeded ≤ capSlots)
    (hMiss : pinnedPresent < uniqueNeeded) :
    pinnedPresent + 1 ≤ capSlots := by
  omega

/-- Negative or out-of-range expert IDs are consistently rejected (`#1056`). -/
theorem bevy_valid_expert_id_rejects_oob_and_neg_1056 (eu : Nat) :
    bevyValidExpertId false eu = false ∧
    (q4NumExperts1056 ≤ eu → bevyValidExpertId true eu = false) := by
  constructor
  · simp [bevyValidExpertId]
  · intro hGe
    unfold bevyValidExpertId
    have hNot : ¬ eu < q4NumExperts1056 := by omega
    simp [hNot]

/-- Contiguous pre-warm transfer validity predicate (`#1218`):
    checks non-empty layer range `0 < count ≤ perL ≤ Q4_NUM_EXPERTS` and `start + count ≤ cap`. -/
def bevyPrewarmContigOk (start count cap perL : Nat) : Bool :=
  decide (0 < count && count ≤ perL && perL ≤ q4NumExperts1056 && start + count ≤ cap)

/-- Subrange sum and transfer-interval safety (`#1218`):
    whenever `bevyPrewarmContigOk start count cap perL = true`, the contiguous slice `[start, start + count)`
    matches the exact sum of `count` per-expert slices of size `stride`, stays within `[0, cap * stride]`,
    and stays within both pinned source (`srcBytes`) and pooled device (`dstBytes`) allocations. -/
theorem bevy_prewarm_contig_bounds_1218
    (start count cap perL stride dstBytes srcBytes : Nat)
    (hOk : bevyPrewarmContigOk start count cap perL = true)
    (hDst : cap * stride ≤ dstBytes)
    (hSrc : count * stride ≤ srcBytes) :
    0 < count ∧
    count ≤ q4NumExperts1056 ∧
    start + count ≤ cap ∧
    start * stride + count * stride = (start + count) * stride ∧
    (start + count) * stride ≤ dstBytes ∧
    count * stride ≤ srcBytes := by
  unfold bevyPrewarmContigOk at hOk
  simp only [decide_eq_true_eq, Bool.and_eq_true] at hOk
  rcases hOk with ⟨⟨⟨hPos, hLePer⟩, hPerLe⟩, hEnd⟩
  have hCountLe : count ≤ q4NumExperts1056 := Nat.le_trans hLePer hPerLe
  have hEndBytes : (start + count) * stride ≤ cap * stride := Nat.mul_le_mul_right stride hEnd
  refine ⟨hPos, hCountLe, hEnd, ?_, Nat.le_trans hEndBytes hDst, hSrc⟩
  exact (Nat.add_mul start count stride).symm

-- ============================================================================
-- Layer 2 LowRustIR Declarations (`#1056`, `#1218`)
-- ============================================================================

def irBevyClampCapSlotsExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.lit q4NumExperts1056) (.max (.lit q4TopK1056) (.var "cap_slots"))

def irBevyLruVictimScoreExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satAdd (.var "last_tick") (.satMul (.var "hits") (.lit bevyHitWeight1056))

def irBevyValidExpertIdExpr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "is_nonneg") (.lt (.var "eu") (.lit q4NumExperts1056))

def irBevyWaveFitsExpr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.satAdd (.var "uniq") (.var "add")) (.var "cap_slots")

def irBevyTop8SliceValidExpr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.satMul (.var "c") (.lit q4TopK1056)) (.var "top8_len")

def irBevyPrewarmContigOkExpr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and
    (.and
      (.and
        (.lt (.lit 0) (.var "count"))
        (.le (.var "count") (.var "per_l")))
      (.le (.var "per_l") (.lit q4NumExperts1056)))
    (.le (.satAdd (.var "start") (.var "count")) (.var "cap_slots"))

def bevyScheduler1056Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ { name := "bevy_clamp_cap_slots_ir"
      doc := "SSOT #1056 Bevy per-layer cache capacity clamp to [Q4_TOP_K=8, Q4_NUM_EXPERTS=256]."
      params := [("cap_slots", .u64)]
      body := .retU64 irBevyClampCapSlotsExpr }
  , { name := "bevy_lru_victim_score_ir"
      doc := "SSOT #1056 frequency-biased LRU score: last_tick.saturating_add(hits * 2)."
      params := [("last_tick", .u64), ("hits", .u64)]
      body := .retU64 irBevyLruVictimScoreExpr }
  , { name := "bevy_valid_expert_id_ir"
      doc := "SSOT #1056 expert ID validator rejecting negative or >= Q4_NUM_EXPERTS IDs."
      params := [("is_nonneg", .bool), ("eu", .u64)]
      body := .retBool irBevyValidExpertIdExpr }
  , { name := "bevy_wave_fits_ir"
      doc := "SSOT #1056 wave-fit predicate verifying uniq + add <= cap_slots."
      params := [("uniq", .u64), ("add", .u64), ("cap_slots", .u64)]
      body := .retBool irBevyWaveFitsExpr }
  , { name := "bevy_top8_slice_valid_ir"
      doc := "SSOT #1056 slice length guard verifying c * Q4_TOP_K <= top8_len."
      params := [("top8_len", .u64), ("c", .u64)]
      body := .retBool irBevyTop8SliceValidExpr }
  , { name := "bevy_prewarm_contig_ok_ir"
      doc := "SSOT #1218 contiguous pre-warm range guard: 0 < count <= per_l <= 256 && start + count <= cap_slots."
      params := [("start", .u64), ("count", .u64), ("cap_slots", .u64), ("per_l", .u64)]
      body := .retBool irBevyPrewarmContigOkExpr } ]

theorem ir_bevy_prewarm_contig_ok_exact_1218
    (start count capSlots perL : Nat)
    (hAddOv : start + count ≤ u64MaxNat) :
    LeanSonic.Core.LowRustIR.evalBool
      { u64Val := fun s =>
          match s with
          | "start" => start
          | "count" => count
          | "cap_slots" => capSlots
          | "per_l" => perL
          | _ => 0
        boolVal := fun _ => false }
      irBevyPrewarmContigOkExpr = bevyPrewarmContigOk start count capSlots perL := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h256 : Nat.min u64MaxNat q4NumExperts1056 = q4NumExperts1056 := by decide
  have hSatAdd : Nat.min u64MaxNat (start + count) = start + count := Nat.min_eq_right hAddOv
  unfold irBevyPrewarmContigOkExpr bevyPrewarmContigOk
  simp [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, satAdd64, h0, h256, hSatAdd]

theorem ir_bevy_helpers_exact_1056
    (capSlots lastTick hits eu uniq add top8Len c : Nat) (isNonneg : Bool)
    (hAddOv : uniq + add ≤ u64MaxNat)
    (hMulOv : c * q4TopK1056 ≤ u64MaxNat) :
    LeanSonic.Core.LowRustIR.evalU64
      { u64Val := fun s => if s == "cap_slots" then capSlots else 0, boolVal := fun _ => false }
      irBevyClampCapSlotsExpr = bevyClampCapSlots capSlots ∧
    LeanSonic.Core.LowRustIR.evalU64
      { u64Val := fun s => match s with | "last_tick" => lastTick | "hits" => hits | _ => 0
        boolVal := fun _ => false }
      irBevyLruVictimScoreExpr = bevyLruVictimScore lastTick hits ∧
    LeanSonic.Core.LowRustIR.evalBool
      { u64Val := fun s => if s == "eu" then eu else 0
        boolVal := fun s => if s == "is_nonneg" then isNonneg else false }
      irBevyValidExpertIdExpr = bevyValidExpertId isNonneg eu ∧
    LeanSonic.Core.LowRustIR.evalBool
      { u64Val := fun s => match s with | "uniq" => uniq | "add" => add | "cap_slots" => capSlots | _ => 0
        boolVal := fun _ => false }
      irBevyWaveFitsExpr = bevyWaveFits uniq add capSlots ∧
    LeanSonic.Core.LowRustIR.evalBool
      { u64Val := fun s => match s with | "top8_len" => top8Len | "c" => c | _ => 0
        boolVal := fun _ => false }
      irBevyTop8SliceValidExpr = bevyTop8SliceValid top8Len c := by
  have h2 : Nat.min u64MaxNat bevyHitWeight1056 = bevyHitWeight1056 := by decide
  have h8 : Nat.min u64MaxNat q4TopK1056 = q4TopK1056 := by decide
  have h256 : Nat.min u64MaxNat q4NumExperts1056 = q4NumExperts1056 := by decide
  have hSatAdd : Nat.min u64MaxNat (uniq + add) = uniq + add := Nat.min_eq_right hAddOv
  have hSatMul : Nat.min u64MaxNat (c * q4TopK1056) = c * q4TopK1056 := Nat.min_eq_right hMulOv
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [irBevyClampCapSlotsExpr, bevyClampCapSlots, LeanSonic.Core.LowRustIR.evalU64, h8, h256]
  · simp [irBevyLruVictimScoreExpr, bevyLruVictimScore, LeanSonic.Core.LowRustIR.evalU64, h2]
  · simp [irBevyValidExpertIdExpr, bevyValidExpertId,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, h256]
  · simp [irBevyWaveFitsExpr, bevyWaveFits,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, satAdd64, hSatAdd]
  · simp [irBevyTop8SliceValidExpr, bevyTop8SliceValid,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, satMul64, h8, hSatMul]

end LeanSonic.Proofs.BevyScheduler
