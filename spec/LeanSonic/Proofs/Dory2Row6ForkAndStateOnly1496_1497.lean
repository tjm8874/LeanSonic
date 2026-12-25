/-
  LeanSonic — Dory2 GPU Row-6 Chunk-Boundary Fork Cache (`#1496`) &
              State-Only Early-Stop at Layer 50 GDP State Write (`#1497`)
  =======================================================================
  Clean-room Lean 4 SSOT constants, constructive safety proofs, and Layer 2
  `LowRustIR` one-way codegen (`0 sorry`, `0` custom axioms, `0 native_decide`).

  1. **Issue `#1496`**:
     - `dory2Row6BoundaryLen1496(promptLen, chunkW)`: `W * floor((P - 1) / W)`
       for `P > W`, else `0` (`P=19,600, W=4,096 -> C=16,384`).
     - `dory2HistWritePreservesRow6_1496(baseRow, rows, row6Reserved)`: proves
       normal `g=4` (`0..4`), fused `#1478` `g=4` (`0..5`), and `g=6` (`0..6`)
       preserve Row 6, while `g=7` Suffix (`0..7`) invalidates ONLY Row 6 while
       preserving Row 7 (`#1479`).
     - `dory2Row6KvWritePreserves1496(writeStart, entryLen)`: KV write at `C`
       preserves Row 6, while any write `< C` invalidates Row 6.
     - `dory2Row6ForkSaveEligible1496` & `dory2Row6ForkHitEligible1496`: strict
       engine/gen/salt/config/boundary/host-priority guards (`+0 B` VRAM).

  2. **Issue `#1497`**:
     - `dory2StateOnlyTailMode1497(...)`: explicit opt-in (`stateOnlyReq = true`),
       fail-closed whenever `!stateOnlyReq` (protects `#1484` sparse LM head!),
       `projectAll`, `projectLast`, `!tailIsGdpMlp`, or `hasTapOrDebug`.
     - `dory2StateOnlySkipLayer51_1497` & `dory2StateOnlyStopLayer50Gdp_1497`:
       proves layers `0..49` are never skipped, Layer 50 executes Conv+GDP state
       writes before skipping gated RMSNorm + `o_proj`, and Layer 51 MLP is skipped
       (`3,072^2 + 2*3,072*12,288 = 84,934,656` Q8_0 weights = `86.0625 MiB`/call).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Dory2LoopSpec1423
import LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
import LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

namespace LeanSonic.Proofs.Dory2Row6ForkAndStateOnly1496_1497

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.Dory2LoopSpec1423
open LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
open LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

-- ============================================================================
-- 1. SSOT Constants (`#1496` & `#1497`)
-- ============================================================================

/-- Reserved Row 6 of `verify_gdp_hist` / `verify_conv_hist` for long-prompt chunk-boundary fork (`#1496`). -/
def dory2LongForkRowIdx1496 : Nat := 6

/-- 0-indexed final GDP layer (`50`) and final MLP layer (`51`) of 52-layer `Dory2.0-4B` (`#1497`). -/
def dory2LastGdpLayerIdx1497 : Nat := 50
def dory2LastMlpLayerIdx1497 : Nat := 51

/-- Exact parameter count skipped per state-only call (`o_proj 3072^2 + MLP up/down 2*3072*12288`). -/
def dory2StateOnlySkippedWeights1497 : Nat := 84934656

/-- State-only tail mode constants (`0 = full A`, `1 = skip MLP51 B`, `2 = stop at GDP50 state C`). -/
def dory2StateOnlyModeFull1497 : Nat := 0
def dory2StateOnlyModeSkipMlp51_1497 : Nat := 1
def dory2StateOnlyModeStopGdp50_1497 : Nat := 2

-- ============================================================================
-- 2. Issue `#1496`: GPU Row-6 Chunk-Boundary Fork Cache (`+0 B` VRAM)
-- ============================================================================

/-- Chunk-boundary fork position `C = W * floor((P - 1) / W)` when `W > 0` and `P > W`, else `0`. -/
def dory2Row6BoundaryLen1496 (promptLen chunkW : Nat) : Nat :=
  if chunkW = 0 ∨ promptLen ≤ chunkW then
    0
  else
    ((promptLen - 1) / chunkW) * chunkW

/-- History write preservation check for Row 6 (`baseRow + rows ≤ 6` when reserved). -/
def dory2HistWritePreservesRow6_1496 (baseRow rows : Nat) (row6Reserved : Bool) : Bool :=
  if row6Reserved then
    decide (baseRow + rows ≤ dory2LongForkRowIdx1496)
  else
    decide (baseRow + rows ≤ dory2MaxVerifyB1454)

/-- KV write preservation check for Row 6: writing at `writeStart ≥ entryLen` keeps `[0, C)` intact. -/
def dory2Row6KvWritePreserves1496 (writeStart entryLen : Nat) : Bool :=
  decide (entryLen ≤ writeStart)

/-- Save eligibility for GPU Row-6 chunk-boundary fork checkpoint (`#1496`). -/
def dory2Row6ForkSaveEligible1496
    (promptLen chunkW numLoops draftLoops : Nat)
    (isPerLoop syncDraft needFirstLogits useFp8Prefill enabled : Bool) : Bool :=
  enabled &&
    decide (dory2LongResendPromptMin1479 < promptLen) &&
    decide (0 < dory2Row6BoundaryLen1496 promptLen chunkW) &&
    decide (numLoops = 4) &&
    decide (draftLoops = 1) &&
    isPerLoop &&
    syncDraft &&
    !needFirstLogits &&
    !useFp8Prefill

/-- Hit eligibility for GPU Row-6 fork restore (`#1496`):
    requires `promptLen > entryLen`, `entryLen > hostBestLen`, exact boundary `C`,
    matching engine/gen/salt/draft/prefill-cfg/prefix, untouched KV, and `!needFirstLogits`. -/
def dory2Row6ForkHitEligible1496
    (promptLen entryLen chunkW hostBestLen : Nat)
    (hasEntry enabled sameEngine sameBufGen sameLoops sameDraftLoops sameKvMode
     sameDraft samePrefillCfg prefixMatch kvUnmodified attnCovered needFirstLogits : Bool) : Bool :=
  hasEntry &&
    enabled &&
    sameEngine &&
    sameBufGen &&
    sameLoops &&
    sameDraftLoops &&
    sameKvMode &&
    sameDraft &&
    samePrefillCfg &&
    prefixMatch &&
    kvUnmodified &&
    attnCovered &&
    !needFirstLogits &&
    decide (entryLen < promptLen) &&
    decide (hostBestLen < entryLen) &&
    decide (0 < entryLen) &&
    decide (dory2Row6BoundaryLen1496 promptLen chunkW = entryLen)

/-- Theorem (`#1496`): Whenever `0 < chunkW` and `chunkW < promptLen`, the fork boundary `C`
    satisfies `0 < C < promptLen`, `C % chunkW = 0`, and tail `promptLen - C ≤ chunkW` (≤ 1 chunk!). -/
theorem dory2_1496_boundary_bounds (promptLen chunkW : Nat)
    (hW : 0 < chunkW) (hP : chunkW < promptLen) :
    let c := dory2Row6BoundaryLen1496 promptLen chunkW
    0 < c ∧ c < promptLen ∧ c % chunkW = 0 ∧ promptLen - c ≤ chunkW := by
  have hCond : ¬ (chunkW = 0 ∨ promptLen ≤ chunkW) := by omega
  dsimp only
  unfold dory2Row6BoundaryLen1496
  simp only [hCond, ite_false]
  have hDivGe1 : 1 ≤ (promptLen - 1) / chunkW := (Nat.le_div_iff_mul_le hW).mpr (by omega)
  have hModLt : (promptLen - 1) % chunkW < chunkW := Nat.mod_lt _ hW
  have hEq : (promptLen - 1) / chunkW * chunkW + (promptLen - 1) % chunkW = promptLen - 1 := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (promptLen - 1) chunkW
  refine ⟨?_, ?_, Nat.mul_mod_left _ _, ?_⟩
  · have : 1 * chunkW ≤ (promptLen - 1) / chunkW * chunkW := Nat.mul_le_mul_right chunkW hDivGe1
    omega
  · omega
  · omega

/-- Theorem (`#1496`): Row 6 is disjoint from Row 7 (`#1479`) and within the 8-row history buffer. -/
theorem dory2_1496_row6_distinct_from_row7 :
    dory2LongForkRowIdx1496 ≠ dory2LongResendRowIdx1479 ∧
    dory2LongForkRowIdx1496 < dory2MaxVerifyB1454 := by
  decide

/-- Theorem (`#1496`): Normal `g=4` (`0..4`), fused `#1478` `g=4` (`0..5`), and `g=6` (`0..6`)
    preserve Row 6, whereas `g=7` Suffix (`0..7`) invalidates ONLY Row 6 while keeping Row 7 intact. -/
theorem dory2_1496_hist_write_isolation :
    dory2HistWritePreservesRow6_1496 0 4 true = true ∧
    dory2HistWritePreservesRow6_1496 0 5 true = true ∧
    dory2HistWritePreservesRow6_1496 0 6 true = true ∧
    dory2HistWritePreservesRow6_1496 0 7 true = false ∧
    dory2HistWritePreservesRow7_1479 0 7 true = true := by
  decide

/-- Theorem (`#1496`): KV tail write starting at `C` preserves Row 6; any write `< C` invalidates Row 6. -/
theorem dory2_1496_kv_write_boundary (w c : Nat) :
    dory2Row6KvWritePreserves1496 c c = true ∧
    (w < c → dory2Row6KvWritePreserves1496 w c = false) := by
  unfold dory2Row6KvWritePreserves1496
  refine ⟨by simp, ?_⟩
  intro hlt
  have hNot : ¬ (c ≤ w) := by omega
  simp [hNot]

/-- Concrete `#1496` fork boundaries for `W = 4,096`. -/
theorem dory2_1496_concrete_boundaries :
    dory2Row6BoundaryLen1496 19600 4096 = 16384 ∧
    dory2Row6BoundaryLen1496 16385 4096 = 16384 ∧
    dory2Row6BoundaryLen1496 20480 4096 = 16384 ∧
    dory2Row6BoundaryLen1496 20481 4096 = 20480 ∧
    dory2Row6BoundaryLen1496 4096 4096 = 0 := by
  decide

-- ============================================================================
-- 3. Issue `#1497`: State-Only Early-Stop at Layer 50 GDP State Write
-- ============================================================================

/-- Effective state-only tail mode (`0 = full`, `1 = skip MLP51`, `2 = stop after GDP50 state write`).
    Explicit opt-in: fails closed to `0` whenever `!stateOnlyReq` (protects `#1484` sparse LM head!),
    `projectAll`, `projectLast`, `!tailIsGdpMlp`, or `hasTapOrDebug`. -/
def dory2StateOnlyTailMode1497
    (stateOnlyReq projectAll projectLast tailIsGdpMlp hasTapOrDebug : Bool)
    (configMode : Nat) : Nat :=
  if stateOnlyReq && !projectAll && !projectLast && tailIsGdpMlp && !hasTapOrDebug then
    Nat.min configMode dory2StateOnlyModeStopGdp50_1497
  else
    dory2StateOnlyModeFull1497

/-- True iff Layer 51 (final MLP) is skipped under `effMode`. -/
def dory2StateOnlySkipLayer51_1497 (effMode layerIdx : Nat) : Bool :=
  decide (dory2StateOnlyModeSkipMlp51_1497 ≤ effMode) &&
    decide (layerIdx = dory2LastMlpLayerIdx1497)

/-- True iff Layer 50 (final GDP) stops immediately after writing GDP/Conv/history states. -/
def dory2StateOnlyStopLayer50Gdp_1497 (effMode layerIdx : Nat) : Bool :=
  decide (effMode = dory2StateOnlyModeStopGdp50_1497) &&
    decide (layerIdx = dory2LastGdpLayerIdx1497)

/-- Safety theorem (`#1497`): Any non-state-only caller (including `#1484` sparse masked LM head
    where `projectAll = false, projectLast = false, stateOnlyReq = false`), any projection caller,
    any unknown tail pattern, or any tap/debug reader forces full compute (`mode = 0`). -/
theorem dory2_1497_external_reader_and_guards_force_full
    (stateOnlyReq projectAll projectLast tailIsGdpMlp hasTapOrDebug : Bool) (cfg : Nat) :
    dory2StateOnlyTailMode1497 false projectAll projectLast tailIsGdpMlp hasTapOrDebug cfg = 0 ∧
    dory2StateOnlyTailMode1497 stateOnlyReq true projectLast tailIsGdpMlp hasTapOrDebug cfg = 0 ∧
    dory2StateOnlyTailMode1497 stateOnlyReq projectAll true tailIsGdpMlp hasTapOrDebug cfg = 0 ∧
    dory2StateOnlyTailMode1497 stateOnlyReq projectAll projectLast false hasTapOrDebug cfg = 0 ∧
    dory2StateOnlyTailMode1497 stateOnlyReq projectAll projectLast tailIsGdpMlp true cfg = 0 := by
  unfold dory2StateOnlyTailMode1497 dory2StateOnlyModeFull1497
  refine ⟨by simp, by simp, by simp, by simp, by simp⟩

/-- Safety theorem (`#1497`): Layers `0..49` are NEVER skipped or truncated under any mode. -/
theorem dory2_1497_layers_0_to_49_never_skipped (effMode layerIdx : Nat)
    (hLt : layerIdx < dory2LastGdpLayerIdx1497) :
    dory2StateOnlySkipLayer51_1497 effMode layerIdx = false ∧
    dory2StateOnlyStopLayer50Gdp_1497 effMode layerIdx = false := by
  unfold dory2StateOnlySkipLayer51_1497 dory2StateOnlyStopLayer50Gdp_1497
    dory2LastGdpLayerIdx1497 dory2LastMlpLayerIdx1497 at *
  have h50 : layerIdx ≠ 50 := by omega
  have h51 : layerIdx ≠ 51 := by omega
  simp [h50, h51]

/-- Structural tail identity & exact skipped weight count (`84,934,656` params = `86.0625 MiB` Q8_0). -/
theorem dory2_1497_tail_layout_and_weight_count :
    dory2LastGdpLayerIdx1497 + 1 = dory2LastMlpLayerIdx1497 ∧
    dory2LastMlpLayerIdx1497 + 1 = dory2PhysLayers1423 ∧
    3072 * 3072 + 2 * 3072 * 12288 = dory2StateOnlySkippedWeights1497 := by
  decide

-- ============================================================================
-- 4. Layer 2 `LowRustIR` Expressions, Exactness Proofs & Export List
-- ============================================================================

def irDory2Row6BoundaryLen1496Expr : U64Expr :=
  let p := U64Expr.var "prompt_len"
  let w := U64Expr.var "chunk_w"
  .ite (.or (.eq w (.lit 0)) (.le p w))
    (.lit 0)
    (.satMul (.div (.satSub p (.lit 1)) w) w)

theorem ir_dory2_row6_boundary_len_1496_exact (promptLen chunkW : Nat)
    (hBound : promptLen ≤ u64MaxNat) :
    evalU64
      { u64Val := fun k =>
          if k == "prompt_len" then promptLen
          else if k == "chunk_w" then chunkW
          else 0
        boolVal := fun _ => false }
      irDory2Row6BoundaryLen1496Expr = dory2Row6BoundaryLen1496 promptLen chunkW := by
  unfold irDory2Row6BoundaryLen1496Expr dory2Row6BoundaryLen1496
  by_cases hCond : chunkW = 0 ∨ promptLen ≤ chunkW
  · rcases hCond with rfl | hLe
    · simp [evalU64, evalBool, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]
    · simp [evalU64, evalBool, hLe, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]
  · have hW0 : chunkW ≠ 0 := fun h => hCond (Or.inl h)
    have hGt : ¬ (promptLen ≤ chunkW) := fun h => hCond (Or.inr h)
    have hMulLe : (promptLen - 1) / chunkW * chunkW ≤ u64MaxNat := by
      have hWPos : 0 < chunkW := Nat.pos_of_ne_zero hW0
      have hLe1 : (promptLen - 1) / chunkW * chunkW ≤ promptLen - 1 := by
        rw [Nat.mul_comm]
        exact Nat.mul_div_le (promptLen - 1) chunkW
      omega
    simp [evalU64, evalBool, satMul64, hW0, hGt,
      Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
      Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
      Nat.min_eq_right hMulLe]

def irDory2HistWritePreservesRow6_1496Expr : BoolExpr :=
  .or (.and (.var "row6_reserved")
        (.le (.satAdd (.var "base_row") (.var "rows")) (.lit dory2LongForkRowIdx1496)))
      (.and (.not (.var "row6_reserved"))
        (.le (.satAdd (.var "base_row") (.var "rows")) (.lit dory2MaxVerifyB1454)))

theorem ir_dory2_hist_write_preserves_row6_1496_exact
    (baseRow rows : Nat) (hSum : baseRow + rows ≤ u64MaxNat) (row6Reserved : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "base_row" then baseRow
          else if k == "rows" then rows
          else 0
        boolVal := fun k => if k == "row6_reserved" then row6Reserved else false }
      irDory2HistWritePreservesRow6_1496Expr =
      dory2HistWritePreservesRow6_1496 baseRow rows row6Reserved := by
  unfold irDory2HistWritePreservesRow6_1496Expr dory2HistWritePreservesRow6_1496
  simp only [evalBool, evalU64, satAdd64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : dory2LongForkRowIdx1496 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : dory2MaxVerifyB1454 ≤ u64MaxNat)]
  cases row6Reserved <;> simp [Nat.min_eq_right hSum]

def irDory2Row6KvWritePreserves1496Expr : BoolExpr :=
  .le (.var "entry_len") (.var "write_start")

theorem ir_dory2_row6_kv_write_preserves_1496_exact (writeStart entryLen : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "write_start" then writeStart
          else if k == "entry_len" then entryLen
          else 0
        boolVal := fun _ => false }
      irDory2Row6KvWritePreserves1496Expr = dory2Row6KvWritePreserves1496 writeStart entryLen := by
  unfold irDory2Row6KvWritePreserves1496Expr dory2Row6KvWritePreserves1496
  simp [evalBool, evalU64]

def irDory2Row6ForkSaveEligible1496Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.lt (.lit dory2LongResendPromptMin1479) (.var "prompt_len"))
      (.and (.lt (.lit 0) irDory2Row6BoundaryLen1496Expr)
        (.and (.eq (.var "num_loops") (.lit 4))
          (.and (.eq (.var "draft_loops") (.lit 1))
            (.and (.var "is_per_loop")
              (.and (.var "sync_draft")
                (.and (.not (.var "need_first_logits"))
                  (.not (.var "use_fp8_prefill")))))))))

theorem ir_dory2_row6_fork_save_eligible_1496_exact
    (promptLen chunkW numLoops draftLoops : Nat) (hBound : promptLen ≤ u64MaxNat)
    (isPerLoop syncDraft needFirstLogits useFp8Prefill enabled : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "prompt_len" then promptLen
          else if k == "chunk_w" then chunkW
          else if k == "num_loops" then numLoops
          else if k == "draft_loops" then draftLoops
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "is_per_loop" then isPerLoop
          else if k == "sync_draft" then syncDraft
          else if k == "need_first_logits" then needFirstLogits
          else if k == "use_fp8_prefill" then useFp8Prefill
          else false }
      irDory2Row6ForkSaveEligible1496Expr =
      dory2Row6ForkSaveEligible1496 promptLen chunkW numLoops draftLoops
        isPerLoop syncDraft needFirstLogits useFp8Prefill enabled := by
  have hB :
      evalU64
        { u64Val := fun k =>
            if k == "prompt_len" then promptLen
            else if k == "chunk_w" then chunkW
            else if k == "num_loops" then numLoops
            else if k == "draft_loops" then draftLoops
            else 0
          boolVal := fun k =>
            if k == "enabled" then enabled
            else if k == "is_per_loop" then isPerLoop
            else if k == "sync_draft" then syncDraft
            else if k == "need_first_logits" then needFirstLogits
            else if k == "use_fp8_prefill" then useFp8Prefill
            else false }
        irDory2Row6BoundaryLen1496Expr = dory2Row6BoundaryLen1496 promptLen chunkW := by
    have h0 := ir_dory2_row6_boundary_len_1496_exact promptLen chunkW hBound
    unfold irDory2Row6BoundaryLen1496Expr at h0 ⊢
    simpa [evalU64, evalBool] using h0
  unfold irDory2Row6ForkSaveEligible1496Expr dory2Row6ForkSaveEligible1496
  simp only [evalBool, evalU64, hB,
    Nat.min_eq_right (by decide : dory2LongResendPromptMin1479 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Bool.and_assoc]
  simp

def irDory2Row6ForkHitEligible1496Expr : BoolExpr :=
  .and (.var "has_entry")
    (.and (.var "enabled")
      (.and (.var "same_engine")
        (.and (.var "same_buf_gen")
          (.and (.var "same_loops")
            (.and (.var "same_draft_loops")
              (.and (.var "same_kv_mode")
                (.and (.var "same_draft")
                  (.and (.var "same_prefill_cfg")
                    (.and (.var "prefix_match")
                      (.and (.var "kv_unmodified")
                        (.and (.var "attn_covered")
                          (.and (.not (.var "need_first_logits"))
                            (.and (.lt (.var "entry_len") (.var "prompt_len"))
                              (.and (.lt (.var "host_best_len") (.var "entry_len"))
                                (.and (.lt (.lit 0) (.var "entry_len"))
                                  (.eq irDory2Row6BoundaryLen1496Expr (.var "entry_len")))))))))))))))))

theorem ir_dory2_row6_fork_hit_eligible_1496_exact
    (promptLen entryLen chunkW hostBestLen : Nat) (hBound : promptLen ≤ u64MaxNat)
    (hasEntry enabled sameEngine sameBufGen sameLoops sameDraftLoops sameKvMode
     sameDraft samePrefillCfg prefixMatch kvUnmodified attnCovered needFirstLogits : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "prompt_len" then promptLen
          else if k == "entry_len" then entryLen
          else if k == "chunk_w" then chunkW
          else if k == "host_best_len" then hostBestLen
          else 0
        boolVal := fun k =>
          if k == "has_entry" then hasEntry
          else if k == "enabled" then enabled
          else if k == "same_engine" then sameEngine
          else if k == "same_buf_gen" then sameBufGen
          else if k == "same_loops" then sameLoops
          else if k == "same_draft_loops" then sameDraftLoops
          else if k == "same_kv_mode" then sameKvMode
          else if k == "same_draft" then sameDraft
          else if k == "same_prefill_cfg" then samePrefillCfg
          else if k == "prefix_match" then prefixMatch
          else if k == "kv_unmodified" then kvUnmodified
          else if k == "attn_covered" then attnCovered
          else if k == "need_first_logits" then needFirstLogits
          else false }
      irDory2Row6ForkHitEligible1496Expr =
      dory2Row6ForkHitEligible1496 promptLen entryLen chunkW hostBestLen
        hasEntry enabled sameEngine sameBufGen sameLoops sameDraftLoops sameKvMode
        sameDraft samePrefillCfg prefixMatch kvUnmodified attnCovered needFirstLogits := by
  have hB :
      evalU64
        { u64Val := fun k =>
            if k == "prompt_len" then promptLen
            else if k == "entry_len" then entryLen
            else if k == "chunk_w" then chunkW
            else if k == "host_best_len" then hostBestLen
            else 0
          boolVal := fun k =>
            if k == "has_entry" then hasEntry
            else if k == "enabled" then enabled
            else if k == "same_engine" then sameEngine
            else if k == "same_buf_gen" then sameBufGen
            else if k == "same_loops" then sameLoops
            else if k == "same_draft_loops" then sameDraftLoops
            else if k == "same_kv_mode" then sameKvMode
            else if k == "same_draft" then sameDraft
            else if k == "same_prefill_cfg" then samePrefillCfg
            else if k == "prefix_match" then prefixMatch
            else if k == "kv_unmodified" then kvUnmodified
            else if k == "attn_covered" then attnCovered
            else if k == "need_first_logits" then needFirstLogits
            else false }
        irDory2Row6BoundaryLen1496Expr = dory2Row6BoundaryLen1496 promptLen chunkW := by
    have h0 := ir_dory2_row6_boundary_len_1496_exact promptLen chunkW hBound
    unfold irDory2Row6BoundaryLen1496Expr at h0 ⊢
    simpa [evalU64, evalBool] using h0
  unfold irDory2Row6ForkHitEligible1496Expr dory2Row6ForkHitEligible1496
  simp only [evalBool, evalU64, hB,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Bool.and_assoc]
  simp

def irDory2StateOnlyTailMode1497Expr : U64Expr :=
  .ite
    (.and (.var "state_only_req")
      (.and (.not (.var "project_all"))
        (.and (.not (.var "project_last"))
          (.and (.var "tail_is_gdp_mlp")
            (.not (.var "has_tap_or_debug"))))))
    (.min (.var "config_mode") (.lit dory2StateOnlyModeStopGdp50_1497))
    (.lit dory2StateOnlyModeFull1497)

theorem ir_dory2_state_only_tail_mode_1497_exact
    (stateOnlyReq projectAll projectLast tailIsGdpMlp hasTapOrDebug : Bool) (configMode : Nat) :
    evalU64
      { u64Val := fun k => if k == "config_mode" then configMode else 0
        boolVal := fun k =>
          if k == "state_only_req" then stateOnlyReq
          else if k == "project_all" then projectAll
          else if k == "project_last" then projectLast
          else if k == "tail_is_gdp_mlp" then tailIsGdpMlp
          else if k == "has_tap_or_debug" then hasTapOrDebug
          else false }
      irDory2StateOnlyTailMode1497Expr =
      dory2StateOnlyTailMode1497 stateOnlyReq projectAll projectLast tailIsGdpMlp hasTapOrDebug
        configMode := by
  unfold irDory2StateOnlyTailMode1497Expr dory2StateOnlyTailMode1497
    dory2StateOnlyModeStopGdp50_1497 dory2StateOnlyModeFull1497
  simp [evalU64, evalBool, Bool.and_assoc,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat)]

def irDory2StateOnlySkipLayer51_1497Expr : BoolExpr :=
  .and (.le (.lit dory2StateOnlyModeSkipMlp51_1497) (.var "eff_mode"))
    (.eq (.var "layer_idx") (.lit dory2LastMlpLayerIdx1497))

theorem ir_dory2_state_only_skip_layer51_1497_exact (effMode layerIdx : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "eff_mode" then effMode
          else if k == "layer_idx" then layerIdx
          else 0
        boolVal := fun _ => false }
      irDory2StateOnlySkipLayer51_1497Expr = dory2StateOnlySkipLayer51_1497 effMode layerIdx := by
  unfold irDory2StateOnlySkipLayer51_1497Expr dory2StateOnlySkipLayer51_1497
    dory2StateOnlyModeSkipMlp51_1497 dory2LastMlpLayerIdx1497
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 51 ≤ u64MaxNat)]

def irDory2StateOnlyStopLayer50Gdp_1497Expr : BoolExpr :=
  .and (.eq (.var "eff_mode") (.lit dory2StateOnlyModeStopGdp50_1497))
    (.eq (.var "layer_idx") (.lit dory2LastGdpLayerIdx1497))

theorem ir_dory2_state_only_stop_layer50_gdp_1497_exact (effMode layerIdx : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "eff_mode" then effMode
          else if k == "layer_idx" then layerIdx
          else 0
        boolVal := fun _ => false }
      irDory2StateOnlyStopLayer50Gdp_1497Expr =
      dory2StateOnlyStopLayer50Gdp_1497 effMode layerIdx := by
  unfold irDory2StateOnlyStopLayer50Gdp_1497Expr dory2StateOnlyStopLayer50Gdp_1497
    dory2StateOnlyModeStopGdp50_1497 dory2LastGdpLayerIdx1497
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 50 ≤ u64MaxNat)]

def dory2Row6ForkAndStateOnly1496_1497Fns : List FnDecl :=
  [ { name := "dory2_row6_boundary_len_1496_ir"
      doc := "Issue `#1496`: Chunk-boundary fork position `W * floor((P - 1) / W)` for `P > W`, else `0`."
      params := [("prompt_len", .u64), ("chunk_w", .u64)]
      body := .retU64 irDory2Row6BoundaryLen1496Expr }
  , { name := "dory2_hist_write_preserves_row6_1496_ir"
      doc := "Issue `#1496`: Verify history write `[base_row, base_row + rows)` preserves Row 6 iff `base_row + rows <= 6`."
      params := [("base_row", .u64), ("rows", .u64), ("row6_reserved", .bool)]
      body := .retBool irDory2HistWritePreservesRow6_1496Expr }
  , { name := "dory2_row6_kv_write_preserves_1496_ir"
      doc := "Issue `#1496`: KV write at `write_start` preserves Row 6 iff `write_start >= entry_len`."
      params := [("write_start", .u64), ("entry_len", .u64)]
      body := .retBool irDory2Row6KvWritePreserves1496Expr }
  , { name := "dory2_row6_fork_save_eligible_1496_ir"
      doc := "Issue `#1496`: Eligibility for saving `> 16,384`-token chunk boundary `C` into GPU Row 6 (+0 B VRAM)."
      params :=
        [ ("prompt_len", .u64)
        , ("chunk_w", .u64)
        , ("num_loops", .u64)
        , ("draft_loops", .u64)
        , ("is_per_loop", .bool)
        , ("sync_draft", .bool)
        , ("need_first_logits", .bool)
        , ("use_fp8_prefill", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2Row6ForkSaveEligible1496Expr }
  , { name := "dory2_row6_fork_hit_eligible_1496_ir"
      doc := "Issue `#1496`: Eligibility for restoring chunk boundary `C` from GPU Row 6 on long-prompt fork."
      params :=
        [ ("prompt_len", .u64)
        , ("entry_len", .u64)
        , ("chunk_w", .u64)
        , ("host_best_len", .u64)
        , ("has_entry", .bool)
        , ("enabled", .bool)
        , ("same_engine", .bool)
        , ("same_buf_gen", .bool)
        , ("same_loops", .bool)
        , ("same_draft_loops", .bool)
        , ("same_kv_mode", .bool)
        , ("same_draft", .bool)
        , ("same_prefill_cfg", .bool)
        , ("prefix_match", .bool)
        , ("kv_unmodified", .bool)
        , ("attn_covered", .bool)
        , ("need_first_logits", .bool) ]
      body := .retBool irDory2Row6ForkHitEligible1496Expr }
  , { name := "dory2_state_only_tail_mode_1497_ir"
      doc := "Issue `#1497`: Effective state-only tail mode (`0 = full`, `1 = skip MLP51`, `2 = stop at GDP50 state`). Fail-closed for `#1484` and all projection/tap callers."
      params :=
        [ ("state_only_req", .bool)
        , ("project_all", .bool)
        , ("project_last", .bool)
        , ("tail_is_gdp_mlp", .bool)
        , ("has_tap_or_debug", .bool)
        , ("config_mode", .u64) ]
      body := .retU64 irDory2StateOnlyTailMode1497Expr }
  , { name := "dory2_state_only_skip_layer51_1497_ir"
      doc := "Issue `#1497`: Skip Layer 51 MLP iff `eff_mode >= 1 && layer_idx == 51`."
      params := [("eff_mode", .u64), ("layer_idx", .u64)]
      body := .retBool irDory2StateOnlySkipLayer51_1497Expr }
  , { name := "dory2_state_only_stop_layer50_gdp_1497_ir"
      doc := "Issue `#1497`: Stop Layer 50 immediately after GDP state/history write iff `eff_mode == 2 && layer_idx == 50`."
      params := [("eff_mode", .u64), ("layer_idx", .u64)]
      body := .retBool irDory2StateOnlyStopLayer50Gdp_1497Expr }
  ]

end LeanSonic.Proofs.Dory2Row6ForkAndStateOnly1496_1497
