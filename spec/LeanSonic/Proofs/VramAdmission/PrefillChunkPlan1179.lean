/-
  LeanSonic — Resident 32 GiB C=1 Prefill Chunk Expansion & Tail-32 Parity Plan (#1179)
  ======================================================================================
  Formalizes:
  1. Conservative MiB upper bound for standard `Q4PrefillScratch` (`32 + ceil(266 * b / 1024)`).
  2. Resident 32 GiB tier (`total >= 20 GiB`, `6 GiB <= free < 10 GiB`) C=1 chunk-width cap
     (`8192` / `4096` / `2048`) preserving `>= 3.5 GiB` (`3584 MiB`) headroom for Graph/serve/temp
     buffers AFTER KV + drafter + MTP are already resident. Returns `0` outside that tier so
     `16 GiB` (`+0 B` VRAM) and `>= 10 GiB` free tiers remain strictly unchanged.
  3. Tail-32 parity-preserving chunk splitter: when `max_b > 2048` and `rem > 2048` with
     `1 <= rem % 2048 < 32`, splits off `rem - (rem % 2048)` (capped by `max_b`) so the final
     `1..31`-token tail stays on the identical non-batched `b < 32` kernel path as `max_b = 2048`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.VramAdmission.PrefillChunkPlan1179

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

def q4PfBaseChunk1179 : Nat := 2048
def q4PfMidChunk1179 : Nat := 4096
def q4PfWideChunk1179 : Nat := 8192
def q4PfTail32Guard1179 : Nat := 32
def q4PfStdScratchFixedMib1179 : Nat := 32
def q4PfStdScratchKibPerTok1179 : Nat := 266
def q4PfTier16GbMaxMib1179 : Nat := 20480
def q4PfTier32gFreeLoMib1179 : Nat := 6144
def q4PfTier32gFreeHiMib1179 : Nat := 10240
def q4PfTier32gReserveMib1179 : Nat := 3584

/-- Conservative MiB bound for standard `Q4PrefillScratch` at chunk width `b` (`b >= 64`). -/
def q4PfStdScratchMib1179Spec (b : Nat) : Nat :=
  q4PfStdScratchFixedMib1179 + (b * q4PfStdScratchKibPerTok1179 + 1023) / 1024

/-- Resident 32 GiB `C=1` chunk-width selector (returns `0` outside `[6 GiB, 10 GiB)` or `< 20 GiB`). -/
def q4PfResident32gTierB1179Spec (totalMib freeMib oldScratchMib : Nat) : Nat :=
  if totalMib < q4PfTier16GbMaxMib1179 then 0
  else if freeMib < q4PfTier32gFreeLoMib1179 then 0
  else if q4PfTier32gFreeHiMib1179 ≤ freeMib then 0
  else
    let avail := freeMib + oldScratchMib
    if q4PfStdScratchMib1179Spec q4PfWideChunk1179 + q4PfTier32gReserveMib1179 ≤ avail then
      q4PfWideChunk1179
    else if q4PfStdScratchMib1179Spec q4PfMidChunk1179 + q4PfTier32gReserveMib1179 ≤ avail then
      q4PfMidChunk1179
    else
      q4PfBaseChunk1179

/-- First chunk length preserving the `b < 32` tail path of `max_b = 2048` (`#1179`). -/
def q4PfFirstChunkLen1179Spec (rem maxB : Nat) (keepTail32 : Bool) : Nat :=
  if keepTail32 && decide (q4PfBaseChunk1179 < maxB) && decide (q4PfBaseChunk1179 < rem) then
    let r := rem % q4PfBaseChunk1179
    if decide (1 ≤ r) && decide (r < q4PfTail32Guard1179) then
      Nat.min (rem - r) maxB
    else
      Nat.min rem maxB
  else
    Nat.min rem maxB

/-! ## Gate 1 Formal Theorems -/

/-- **Theorem 1 (`q4_pf_scratch_mib_values_1179`, Issue #1179)**:
    Exact conservative scratch budgets for `2048`, `4096`, and `8192` tokens. -/
theorem q4_pf_scratch_mib_values_1179 :
    q4PfStdScratchMib1179Spec 2048 = 564 ∧
    q4PfStdScratchMib1179Spec 4096 = 1096 ∧
    q4PfStdScratchMib1179Spec 8192 = 2160 := by
  decide

/-- **Theorem 2 (`q4_pf_32g_tier_protects_16gb_and_reserve_1179`, Issue #1179)**:
    Returns `0` on `< 20 GiB` GPUs (zero VRAM change on 16 GB) and never selects `4096` or `8192`
    unless `free + old_scratch >= scratch(b) + 3584 MiB`. -/
theorem q4_pf_32g_tier_protects_16gb_and_reserve_1179
    (totalMib freeMib oldScratchMib : Nat) :
    (totalMib < 20480 → q4PfResident32gTierB1179Spec totalMib freeMib oldScratchMib = 0) ∧
    (q4PfResident32gTierB1179Spec totalMib freeMib oldScratchMib = 8192 →
      2160 + 3584 ≤ freeMib + oldScratchMib) ∧
    (q4PfResident32gTierB1179Spec totalMib freeMib oldScratchMib = 4096 →
      1096 + 3584 ≤ freeMib + oldScratchMib) := by
  unfold q4PfResident32gTierB1179Spec
  simp only [q4PfTier16GbMaxMib1179, q4PfTier32gFreeLoMib1179, q4PfTier32gFreeHiMib1179,
    q4PfTier32gReserveMib1179, q4PfWideChunk1179, q4PfMidChunk1179, q4PfBaseChunk1179,
    q4PfStdScratchMib1179Spec, q4PfStdScratchFixedMib1179, q4PfStdScratchKibPerTok1179]
  refine ⟨?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro h
    by_cases h1 : totalMib < 20480 <;> simp [h1] at h
    by_cases h2 : freeMib < 6144 <;> simp [h2] at h
    by_cases h3 : 10240 ≤ freeMib <;> simp [h3] at h
    by_cases h4 : 5744 ≤ freeMib + oldScratchMib
    · omega
    · simp [h4] at h
      by_cases h5 : 4680 ≤ freeMib + oldScratchMib <;> simp [h5] at h
  · intro h
    by_cases h1 : totalMib < 20480 <;> simp [h1] at h
    by_cases h2 : freeMib < 6144 <;> simp [h2] at h
    by_cases h3 : 10240 ≤ freeMib <;> simp [h3] at h
    by_cases h4 : 5744 ≤ freeMib + oldScratchMib
    · simp [h4] at h
    · by_cases h5 : 4680 ≤ freeMib + oldScratchMib
      · omega
      · simp [h4, h5] at h

/-- **Theorem 3 (`q4_pf_first_chunk_progress_and_bounds_1179`, Issue #1179)**:
    For every `rem > 0` and `maxB > 0`, the planned chunk strictly progresses (`0 < take ≤ rem`)
    and never exceeds `maxB`. -/
theorem q4_pf_first_chunk_progress_and_bounds_1179
    (rem maxB : Nat) (keepTail32 : Bool) (hRem : 0 < rem) (hMax : 0 < maxB) :
    let take := q4PfFirstChunkLen1179Spec rem maxB keepTail32
    0 < take ∧ take ≤ rem ∧ take ≤ maxB := by
  dsimp only
  unfold q4PfFirstChunkLen1179Spec q4PfBaseChunk1179 q4PfTail32Guard1179
  by_cases hCond : keepTail32 && decide (2048 < maxB) && decide (2048 < rem)
  · simp only [hCond, ↓reduceIte]
    by_cases hTail : decide (1 ≤ rem % 2048) && decide (rem % 2048 < 32)
    · simp only [hTail, ↓reduceIte]
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond hTail
      simp only [Nat.min_def]
      split <;> omega
    · simp only [hTail, Bool.false_eq_true, ↓reduceIte, Nat.min_def]
      split <;> omega
  · simp only [hCond, Bool.false_eq_true, ↓reduceIte, Nat.min_def]
    split <;> omega

/-- **Theorem 4 (`q4_pf_first_chunk_preserves_short_tail_1179`, Issue #1179)**:
    When `keepTail32 = true`, `maxB > 2048`, `rem > 2048`, `1 <= rem % 2048 < 32`, and
    `rem - (rem % 2048) ≤ maxB`, taking one planned chunk leaves exactly `rem % 2048` tokens. -/
theorem q4_pf_first_chunk_preserves_short_tail_1179
    (rem maxB : Nat) (hMax : 2048 < maxB) (hRem : 2048 < rem)
    (hLo : 1 ≤ rem % 2048) (hHi : rem % 2048 < 32)
    (hFit : rem ≤ maxB + rem % 2048) :
    let take := q4PfFirstChunkLen1179Spec rem maxB true
    take < rem ∧ rem - take = rem % 2048 := by
  dsimp only
  unfold q4PfFirstChunkLen1179Spec q4PfBaseChunk1179 q4PfTail32Guard1179
  have hCond : (true && decide (2048 < maxB) && decide (2048 < rem)) = true := by
    simp [hMax, hRem]
  have hTail : (decide (1 ≤ rem % 2048) && decide (rem % 2048 < 32)) = true := by
    simp [hLo, hHi]
  simp only [hCond, hTail, ↓reduceIte, Nat.min_def]
  split <;> omega

/-- **Theorem 5 (`q4_pf_first_chunk_preserves_mod2048_for_aligned_maxb_1179`, Issue #1179)**:
    For every `maxB` divisible by `2048` (`4096`, `8192`, `16384`, ...), taking one planned chunk
    leaves a remainder congruent to `rem (mod 2048)` until the final chunk equals `rem % 2048`. -/
theorem q4_pf_first_chunk_preserves_mod2048_for_aligned_maxb_1179
    (rem maxB : Nat) (hMax : 2048 < maxB) (hAlign : maxB % 2048 = 0)
    (hRem : 2048 < rem) (hLo : 1 ≤ rem % 2048) (hHi : rem % 2048 < 32) :
    let take := q4PfFirstChunkLen1179Spec rem maxB true
    take < rem ∧ (rem - take) % 2048 = rem % 2048 := by
  dsimp only
  unfold q4PfFirstChunkLen1179Spec q4PfBaseChunk1179 q4PfTail32Guard1179
  have hCond : (true && decide (2048 < maxB) && decide (2048 < rem)) = true := by
    simp [hMax, hRem]
  have hTail : (decide (1 ≤ rem % 2048) && decide (rem % 2048 < 32)) = true := by
    simp [hLo, hHi]
  simp only [hCond, hTail, ↓reduceIte, Nat.min_def]
  split <;> omega

/-- **Theorem 6 (`q4_pf_first_chunk_base_2048_identity_1179`, Issue #1179)**:
    When `maxB ≤ 2048`, chunking is 100% identical to `tokens.chunks(maxB)`. -/
theorem q4_pf_first_chunk_base_2048_identity_1179
    (rem maxB : Nat) (keepTail32 : Bool) (hBase : maxB ≤ 2048) :
    q4PfFirstChunkLen1179Spec rem maxB keepTail32 = Nat.min rem maxB := by
  unfold q4PfFirstChunkLen1179Spec q4PfBaseChunk1179
  have hNotGt : ¬ (2048 < maxB) := by omega
  simp [hNotGt]

/-! ## Layer 2 `LowRustIR` Functions (`generated_low_ir.rs`) -/

def irQ4PfStdScratchMib1179Fn : FnDecl :=
  { name := "q4_pf_std_scratch_mib_1179_ir"
    doc := "Conservative MiB upper bound for standard `Q4PrefillScratch` at width `b` (#1179)."
    params := [("b", .u64)]
    body := .retU64 (.satAdd (.lit q4PfStdScratchFixedMib1179)
      (.ceilDiv (.satMul (.var "b") (.lit q4PfStdScratchKibPerTok1179)) (.lit 1024))) }

def irQ4PfResident32gTierB1179Fn : FnDecl :=
  { name := "q4_pf_resident_32g_tier_b_1179_ir"
    doc := "Resident 32 GiB C=1 prefill width (`8192`/`4096`/`2048`, or `0` outside tier) (#1179)."
    params := [("total_mib", .u64), ("free_mib", .u64), ("old_scratch_mib", .u64)]
    body := .retU64 (
      .ite (.lt (.var "total_mib") (.lit q4PfTier16GbMaxMib1179)) (.lit 0)
        (.ite (.lt (.var "free_mib") (.lit q4PfTier32gFreeLoMib1179)) (.lit 0)
          (.ite (.le (.lit q4PfTier32gFreeHiMib1179) (.var "free_mib")) (.lit 0)
            (.letU64 "avail" (.satAdd (.var "free_mib") (.var "old_scratch_mib"))
              (.ite (.le (.lit 5744) (.var "avail")) (.lit q4PfWideChunk1179)
                (.ite (.le (.lit 4680) (.var "avail")) (.lit q4PfMidChunk1179)
                  (.lit q4PfBaseChunk1179))))))) }

def irQ4PfFirstChunkLen1179Fn : FnDecl :=
  { name := "q4_pf_first_chunk_len_1179_ir"
    doc := "First chunk length keeping `1..31` tails on the `b < 32` kernel path (#1179)."
    params := [("rem", .u64), ("max_b", .u64), ("keep_tail32", .bool)]
    body := .retU64 (
      .ite (.and (.and (.var "keep_tail32") (.lt (.lit q4PfBaseChunk1179) (.var "max_b")))
                 (.lt (.lit q4PfBaseChunk1179) (.var "rem")))
        (.letU64 "r" (.mod (.var "rem") (.lit q4PfBaseChunk1179))
          (.ite (.and (.le (.lit 1) (.var "r")) (.lt (.var "r") (.lit q4PfTail32Guard1179)))
            (.min (.satSub (.var "rem") (.var "r")) (.var "max_b"))
            (.min (.var "rem") (.var "max_b"))))
        (.min (.var "rem") (.var "max_b"))) }

/-- **Theorem 7 (`ir_prefill_chunk_plan_1179_exact`, Issue #1179)**:
    Exact `LowRustIR` equivalence for all 3 emitted `#1179` functions on non-overflowing inputs. -/
theorem ir_prefill_chunk_plan_1179_exact
    (b totalMib freeMib oldScratchMib rem maxB : Nat) (keepTail32 : Bool)
    (hNoOvB : b * 266 + 1023 ≤ u64MaxNat)
    (hNoOvAvail : freeMib + oldScratchMib ≤ u64MaxNat)
    (hNoOvStd : 32 + (b * 266 + 1023) / 1024 ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "b" then b
          else if name == "total_mib" then totalMib
          else if name == "free_mib" then freeMib
          else if name == "old_scratch_mib" then oldScratchMib
          else if name == "rem" then rem
          else if name == "max_b" then maxB
          else 0
        boolVal := fun name => if name == "keep_tail32" then keepTail32 else false }
    (match irQ4PfStdScratchMib1179Fn.body with
      | .retU64 e => evalU64 env e = q4PfStdScratchMib1179Spec b
      | _ => False) ∧
    (match irQ4PfResident32gTierB1179Fn.body with
      | .retU64 e => evalU64 env e = q4PfResident32gTierB1179Spec totalMib freeMib oldScratchMib
      | _ => False) ∧
    (match irQ4PfFirstChunkLen1179Fn.body with
      | .retU64 e => evalU64 env e = q4PfFirstChunkLen1179Spec rem maxB keepTail32
      | _ => False) := by
  have hScratch8192 : q4PfStdScratchMib1179Spec q4PfWideChunk1179 + q4PfTier32gReserveMib1179 = 5744 := by decide
  have hScratch4096 : q4PfStdScratchMib1179Spec q4PfMidChunk1179 + q4PfTier32gReserveMib1179 = 4680 := by decide
  have hBm : b * 266 ≤ u64MaxNat := Nat.le_trans (Nat.le_add_right _ _) hNoOvB
  have hLit0 : Nat.min u64MaxNat 0 = 0 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit1 : Nat.min u64MaxNat 1 = 1 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit32 : Nat.min u64MaxNat 32 = 32 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit266 : Nat.min u64MaxNat 266 = 266 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit1024 : Nat.min u64MaxNat 1024 = 1024 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit2048 : Nat.min u64MaxNat 2048 = 2048 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit4096 : Nat.min u64MaxNat 4096 = 4096 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit4680 : Nat.min u64MaxNat 4680 = 4680 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit5744 : Nat.min u64MaxNat 5744 = 5744 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit6144 : Nat.min u64MaxNat 6144 = 6144 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit8192 : Nat.min u64MaxNat 8192 = 8192 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit10240 : Nat.min u64MaxNat 10240 = 10240 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have hLit20480 : Nat.min u64MaxNat 20480 = 20480 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  dsimp only [irQ4PfStdScratchMib1179Fn, irQ4PfResident32gTierB1179Fn, irQ4PfFirstChunkLen1179Fn,
    q4PfStdScratchMib1179Spec, q4PfResident32gTierB1179Spec, q4PfFirstChunkLen1179Spec]
  refine ⟨?_, ?_, ?_⟩
  · simp [evalU64, satAdd64, satMul64, ceilDivTotal, q4PfStdScratchFixedMib1179,
      q4PfStdScratchKibPerTok1179, hLit32, hLit266, hLit1024,
      Nat.min_eq_right hBm, Nat.min_eq_right hNoOvStd]
  · change evalU64 _ _ =
      if totalMib < q4PfTier16GbMaxMib1179 then 0
      else if freeMib < q4PfTier32gFreeLoMib1179 then 0
      else if q4PfTier32gFreeHiMib1179 ≤ freeMib then 0
      else if q4PfStdScratchMib1179Spec q4PfWideChunk1179 + q4PfTier32gReserveMib1179 ≤ freeMib + oldScratchMib then
        q4PfWideChunk1179
      else if q4PfStdScratchMib1179Spec q4PfMidChunk1179 + q4PfTier32gReserveMib1179 ≤ freeMib + oldScratchMib then
        q4PfMidChunk1179
      else q4PfBaseChunk1179
    rw [hScratch8192, hScratch4096]
    simp [evalU64, evalBool, Env.bindU64, satAdd64,
      q4PfTier16GbMaxMib1179, q4PfTier32gFreeLoMib1179, q4PfTier32gFreeHiMib1179,
      q4PfWideChunk1179, q4PfMidChunk1179, q4PfBaseChunk1179,
      hLit0, hLit2048, hLit4096, hLit4680, hLit5744, hLit6144, hLit8192, hLit10240, hLit20480,
      Nat.min_eq_right hNoOvAvail]
    congr 1 <;> (try omega)
    all_goals repeat (first | (split <;> split <;> first | rfl | omega) | rfl)
  · simp [evalU64, evalBool, Env.bindU64, q4PfBaseChunk1179, q4PfTail32Guard1179,
      hLit1, hLit32, hLit2048]
    by_cases h1 : keepTail32 = true <;> by_cases h2 : 2048 < maxB <;> by_cases h3 : 2048 < rem
    · by_cases h4 : 1 ≤ rem % 2048 <;> by_cases h5 : rem % 2048 < 32 <;> simp [h1, h2, h3, h4, h5]
    all_goals simp [h1, h2, h3]

def prefillChunkPlan1179Fns : List FnDecl :=
  [ irQ4PfStdScratchMib1179Fn
  , irQ4PfResident32gTierB1179Fn
  , irQ4PfFirstChunkLen1179Fn
  ]

end LeanSonic.Proofs.VramAdmission.PrefillChunkPlan1179
