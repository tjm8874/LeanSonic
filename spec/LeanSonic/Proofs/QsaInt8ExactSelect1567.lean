/-
  LeanSonic — `Proofs/QsaInt8ExactSelect1567.lean` (Issue `#1567`, clean-room `basalt#4963`):
  Exact `0-ULP` Two-Pass `INT8-g16` Branch-and-Bound Decode QSA Block Selector (`256 -> 160 B/block`,
  `-37.5%` QSA indexer VRAM, fail-closed exact FP16 fallback).
-/

import LeanSonic.Axioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.QsaInt8ExactSelect1567
open LeanSonic
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (emitted to both `generated_spec.rs` and `leansonic_verified.cuh`)
-- ============================================================================

def qsaDecQ8MinBlocks1567 : Nat := 16384       -- 64K tokens / 4-token block
def qsaDecQ8BlockBytes1567 : Nat := 160        -- 128B int8 + 16B 8xFP16 scales + 4B r_eff + 12B pad
def qsaDecQ8Fp16BlockBytes1567 : Nat := 256    -- 128 x FP16 baseline
def qsaDecQ8ChunkBlocks1567 : Nat := 64        -- 64-block interleaved chunk
def qsaDecQ8ChunkBytes1567 : Nat := 10240      -- 64 * 160 B = 10 KiB
def qsaDecQ8ChunkActiveBytes1567 : Nat := 9472 -- 8192B q_i8 + 1024B scales + 256B r_eff (cp.async.cg.16)
def qsaDecQ8Groups1567 : Nat := 8              -- 8 groups x 16 elements = 128 dims
def qsaDecQ8GroupSize1567 : Nat := 16
def qsaDecQ8SampleBlocks1567 : Nat := 2048     -- 256 sink + 512 recent + 1280 strided
def qsaDecQ8MaxSurvivors1567 : Nat := 16384    -- fail-closed exact fallback above cap
def qsaDecQ8MaxUncertain1567 : Nat := 4096     -- SMEM exact rescore cap (fail-closed above)
def qsaDecQ8TopK1567 : Nat := 512

-- ============================================================================
-- 2. Layout Alignment & `-37.5%` Indexer VRAM Reduction Theorems
-- ============================================================================

/-- Exact `160 B/block` layout sum, 16-byte / 128-byte chunk alignment (`cp.async.cg.16`),
    and exact `3/8 = 37.5%` VRAM & traffic reduction vs `256 B/block` FP16. -/
theorem qsa_q8_layout_and_vram_savings_1567 :
    128 + 16 + 4 + 12 = qsaDecQ8BlockBytes1567 ∧
    qsaDecQ8BlockBytes1567 % 16 = 0 ∧
    qsaDecQ8ChunkBlocks1567 * qsaDecQ8BlockBytes1567 = qsaDecQ8ChunkBytes1567 ∧
    qsaDecQ8ChunkBytes1567 % 128 = 0 ∧
    qsaDecQ8ChunkActiveBytes1567 % 16 = 0 ∧
    qsaDecQ8BlockBytes1567 * 8 = qsaDecQ8Fp16BlockBytes1567 * 5 ∧
    qsaDecQ8Groups1567 * qsaDecQ8GroupSize1567 = 128 := by
  decide

-- ============================================================================
-- 3. Branch-and-Bound Interval Soundness & Tie-Preservation Theorems
-- ============================================================================

/-- Interval enclosure predicate: exact score `s` lies within `[sHat - delta, sHat + delta]`. -/
def scoreEnclosed1567 (s sHat delta : Int) : Prop :=
  sHat - delta ≤ s ∧ s ≤ sHat + delta

/-- **Theorem 1 (Pruned Soundness)**: If `|s - sHat| <= delta` and `sHat + delta < f`,
    then `s < f` strictly — so when `f <= S_(512)`, the pruned block CANNOT enter Top-512
    even under smallest-index tie-breaking. -/
theorem qsa_pruned_cannot_enter_top512_1567
    {s sHat delta f : Int}
    (hEnc : scoreEnclosed1567 s sHat delta)
    (hPrune : sHat + delta < f) :
    s < f := by
  have ⟨_, hHi⟩ := hEnc
  omega

/-- **Theorem 2 (Definite-In Soundness)**: If `|s - sHat| <= delta` and `u < sHat - delta`,
    then `u < s` strictly — so when `S_(512) <= u`, the block is strictly above the 512th
    cutoff and MUST belong to Top-512 regardless of tie-breaking. -/
theorem qsa_definite_in_strictly_above_1567
    {s sHat delta u : Int}
    (hEnc : scoreEnclosed1567 s sHat delta)
    (hDef : u < sHat - delta) :
    u < s := by
  have ⟨hLo, _⟩ := hEnc
  omega

/-- **Theorem 3 (Tie & Boundary Completeness)**: Any block whose exact score `s` lies in
    the cutoff bracket `[f, u]` (in particular, EVERY block tied at `S_(512)`) is neither
    pruned nor marked Definite-In, so it is guaranteed to land in `Uncertain` and receive
    bitwise-identical FP16->FP32 exact rescoring. -/
theorem qsa_tie_must_be_uncertain_1567
    {s sHat delta f u : Int}
    (hEnc : scoreEnclosed1567 s sHat delta)
    (hLo : f ≤ s) (hHi : s ≤ u) :
    ¬ (sHat + delta < f) ∧ ¬ (u < sHat - delta) := by
  have ⟨hEncLo, hEncHi⟩ := hEnc
  omega

/-- **Theorem 4 (Three-Way Bracket Disjointness)**: Whenever `f <= u` and `0 <= delta`,
    `Pruned` and `Definite-In` are mutually exclusive. -/
theorem qsa_three_way_disjoint_1567
    {sHat delta f u : Int}
    (hOrd : f ≤ u) (hNonNeg : 0 ≤ delta) :
    ¬ (sHat + delta < f ∧ u < sHat - delta) := by
  omega

/-- **Theorem 5 (Strided Sample Floor Soundness)**: If `sampleKth <= globalKth` and a block
    is pruned against `sampleKth`, its exact score is strictly below `globalKth`. -/
theorem qsa_sample_floor_sound_1567
    {s sHat delta sampleKth globalKth : Int}
    (hEnc : scoreEnclosed1567 s sHat delta)
    (hSample : sampleKth ≤ globalKth)
    (hPrune : sHat + delta < sampleKth) :
    s < globalKth := by
  have ⟨_, hHi⟩ := hEnc
  omega

/-- **Theorem 6 (Red->Green Counterexample for `delta = 0`)**: Under-estimating the error
    margin to `delta = 0` when `sHat = 99 < f = 100` while true `s = 101 > f = 100`
    falsely prunes a true Top-512 block. -/
theorem qsa_delta_zero_counterexample_1567 :
    ∃ s sHat f : Int, sHat + 0 < f ∧ f < s := by
  exact ⟨101, 99, 100, by omega, by omega⟩

-- ============================================================================
-- 4. Fail-Closed Dispatch Policy & SM120 Kernel Resource Guards
-- ============================================================================

/-- Complete dispatch decision: returns `true` ONLY when all safety preconditions hold;
    otherwise fail-closed to exact FP16 `q4_qsa_score_blocks_decode`. -/
def qsaSelectDispatch1567
    (nBlocks : Nat) (boundedKv nonFinite overflow degenTies : Bool) : Bool :=
  decide (nBlocks ≥ qsaDecQ8MinBlocks1567) && !boundedKv && !nonFinite && !overflow && !degenTies

theorem qsa_fail_closed_fallback_1567
    (nBlocks : Nat) (boundedKv nonFinite overflow degenTies : Bool)
    (hFail : nBlocks < qsaDecQ8MinBlocks1567 ∨ boundedKv = true ∨ nonFinite = true ∨
             overflow = true ∨ degenTies = true) :
    qsaSelectDispatch1567 nBlocks boundedKv nonFinite overflow degenTies = false := by
  unfold qsaSelectDispatch1567
  rcases hFail with hLt | hB | hNf | hOv | hDt
  · have hDec : decide (nBlocks ≥ qsaDecQ8MinBlocks1567) = false := by
      rw [decide_eq_false_iff_not]; omega
    simp [hDec]
  · simp [hB]
  · simp [hNf]
  · simp [hOv]
  · simp [hDt]

private def launch1567 (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name, threadsPerCta := threads, rawRegsPerThread := regs,
    userSmemPerCtaBytes := smem, smemAlignPadBytes := 0, ctasPerSm := ctas,
    clusterCtas := 1, minRequiredL1KiB := l1, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- SM120/SM121 resource contracts for the `#1567` INT8-g16 QSA exact selector kernels
    (all `<= 64 regs`, `STACK = 0`, `SMEM <= 64 KiB` carveout). -/
def qsaQ8Kernels1567 : List KernelResourceSpec := [
  launch1567 "q4_qsa_quant_idx_q8_blocks_1567"      256 48     0 4 120,
  launch1567 "q4_qsa_quant_idx_q8_decode_1567"       32 48     0 4 120,
  launch1567 "q4_qsa_q8_sample_floor_1567"          256 56 18560 3  64,
  launch1567 "q4_qsa_q8_scan_filter_1567"           256 56 21120 2  64,
  launch1567 "q4_qsa_q8_bracket_rescore_emit_1567"  256 64 47232 1  64]

theorem qsa_q8_kernels_1567_sm120_valid : qsaQ8Kernels1567.all checkSm120Kernel = true := by decide

-- ============================================================================
-- 5. LowRustIR Executable Guard (emitted to `generated_low_ir.rs`)
-- ============================================================================

def qsaDecQ8Eligible1567Ir : FnDecl :=
  { name := "qsa_dec_q8_eligible_1567_ir"
    doc := "SSOT #1567: authorize exact 0-ULP two-pass INT8-g16 decode QSA block selector iff n_blocks >= 16384, !bounded_kv_active, and !has_non_finite."
    params :=
      [ ("n_blocks", .u64)
      , ("bounded_kv_active", .bool)
      , ("has_non_finite", .bool) ]
    body := .retBool
      (.and (.le (.lit qsaDecQ8MinBlocks1567) (.var "n_blocks"))
        (.and (.not (.var "bounded_kv_active"))
              (.not (.var "has_non_finite")))) }

def qsaInt8ExactSelect1567Fns : List FnDecl := [qsaDecQ8Eligible1567Ir]

theorem qsa_dec_q8_eligible_1567_boundaries :
    qsaSelectDispatch1567 16384 false false false false = true ∧
    qsaSelectDispatch1567 16383 false false false false = false ∧
    qsaSelectDispatch1567 65536 true  false false false = false ∧
    qsaSelectDispatch1567 65536 false true  false false = false ∧
    qsaSelectDispatch1567 65536 false false true  false = false ∧
    qsaSelectDispatch1567 65536 false false false true  = false := by
  decide

end LeanSonic.Proofs.QsaInt8ExactSelect1567
