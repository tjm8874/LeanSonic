import LeanSonic.Core.LowRustIR

/-!
# Issue #1583 — Live Incremental SSE `delta.tool_calls` Streaming Protocol Invariants

Clean-room formalization of incremental OpenAI-compatible `delta.tool_calls` streaming
(audited from `Niko1221/Strata#11990`, MIT License) preserving `#1389` / `#1483` / `#1566`
fail-closed guarantees:
1. **Protocol Transition Soundness (`SseToolStreamState`)**: `ToolCallDelta` (`ToolCallStart`
   / `ToolCallArgs`) is permitted strictly inside `StreamingDeltas` (after `RoleHeader` and
   before `FinishChunk`).
2. **Strict Start-Once & Start-Before-Args Ordering**:
   - `toolCallStartAllowed1583 idx openedCalls` holds iff `idx == openedCalls` (monotonic
     `0, 1, 2, ...`, never duplicating a start header for the same index).
   - `toolCallArgsAllowed1583 idx openedCalls` holds iff `idx < openedCalls` (argument deltas
     can never precede or outrun their matching `ToolCallStart`).
3. **Zero Double-Emission (`toolStreamEmitTrailingBatch1583`)**:
   Trailing one-shot `tool_calls` batch emission at end-of-stream is permitted iff
   `streamedOpenedCalls == 0 ∧ validTcCount > 0`. Whenever incremental `delta.tool_calls`
   chunks were already emitted during generation, the trailing batch MUST be suppressed.
4. **Fail-Closed `finish_reason` (`toolStreamFinishIsToolCalls1583`)**:
   `FinishReason::ToolCalls` is permitted iff `completedValidCalls > 0`. Truncating a live
   streamed tool call on `max_tokens` (`length`) or malformed closing markup (`#1389`/`#1566`)
   yields `completedValidCalls = 0` and MUST NEVER promote `finish_reason` to `"tool_calls"`.
-/

namespace LeanSonic.Proofs.IncrementalToolStream1583

open LeanSonic.Core.LowRustIR

/-- Monotonic per-index start-once gate for `StreamDelta::ToolCallStart` (`#1583`). -/
def toolCallStartAllowed1583 (idx openedCalls : Nat) : Bool :=
  decide (idx == openedCalls)

/-- Start-precedes-args gate for `StreamDelta::ToolCallArgs` (`#1583`). -/
def toolCallArgsAllowed1583 (idx openedCalls : Nat) : Bool :=
  decide (idx < openedCalls)

/-- Zero-double-emission gate for the trailing one-shot `tool_calls` SSE frame (`#1583`). -/
def toolStreamEmitTrailingBatch1583 (streamedOpenedCalls validTcCount : Nat) : Bool :=
  decide (streamedOpenedCalls == 0) && decide (0 < validTcCount)

/-- Fail-closed `FinishReason::ToolCalls` promotion gate (`#1583`, preserving `#1389`/`#1566`). -/
def toolStreamFinishIsToolCalls1583 (completedValidCalls : Nat) : Bool :=
  decide (0 < completedValidCalls)

-- ============================================================================
-- Theorems (Gate 1)
-- ============================================================================

/-- Theorem 1: `ToolCallStart` is strictly unique per monotonic index (`idx = openedCalls`). -/
theorem tool_stream_start_once_per_index_1583 (idx openedCalls : Nat) :
    toolCallStartAllowed1583 idx openedCalls = true ↔ idx = openedCalls := by
  unfold toolCallStartAllowed1583
  simp

/-- Theorem 2: Re-emitting `ToolCallStart` for any already-opened index (`idx < openedCalls`)
    is rejected fail-closed. -/
theorem tool_stream_duplicate_start_rejected_1583
    (idx openedCalls : Nat) (hAlready : idx < openedCalls) :
    toolCallStartAllowed1583 idx openedCalls = false := by
  unfold toolCallStartAllowed1583
  have hNe : idx ≠ openedCalls := by omega
  simp [hNe]

/-- Theorem 3: `ToolCallArgs` can ONLY be emitted for an already-started index (`idx < openedCalls`). -/
theorem tool_stream_start_precedes_args_1583 (idx openedCalls : Nat) :
    toolCallArgsAllowed1583 idx openedCalls = true ↔ idx < openedCalls := by
  unfold toolCallArgsAllowed1583
  simp

/-- Theorem 4: Emitting `ToolCallArgs` before any `ToolCallStart` (`openedCalls = 0`) is impossible. -/
theorem tool_stream_args_before_start_rejected_1583 (idx : Nat) :
    toolCallArgsAllowed1583 idx 0 = false := by
  unfold toolCallArgsAllowed1583
  simp

/-- Theorem 5: Whenever incremental `delta.tool_calls` were already streamed
    (`streamedOpenedCalls > 0`), the trailing batch chunk is strictly suppressed (no double-emit). -/
theorem tool_stream_no_double_emit_1583
    (streamedOpenedCalls validTcCount : Nat) (hStreamed : 0 < streamedOpenedCalls) :
    toolStreamEmitTrailingBatch1583 streamedOpenedCalls validTcCount = false := by
  unfold toolStreamEmitTrailingBatch1583
  have hNe : streamedOpenedCalls ≠ 0 := by omega
  simp [hNe]

/-- Theorem 6: Legacy non-streaming-tool backends (`streamedOpenedCalls = 0`) still emit the
    trailing batch iff `validTcCount > 0`. -/
theorem tool_stream_trailing_batch_fallback_1583 (validTcCount : Nat) :
    toolStreamEmitTrailingBatch1583 0 validTcCount = true ↔ 0 < validTcCount := by
  unfold toolStreamEmitTrailingBatch1583
  simp

/-- Theorem 7 (`#1389` / `#1566` fail-closed preservation): Even after opening and streaming
    arbitrary partial tool-call deltas, if `completedValidCalls = 0` (e.g. `max_tokens` truncation
    or malformed closing tag), `FinishReason::ToolCalls` is strictly forbidden. -/
theorem tool_stream_truncated_never_finishes_tool_calls_1583 :
    toolStreamFinishIsToolCalls1583 0 = false := by
  rfl

/-- Theorem 8: `FinishReason::ToolCalls` holds iff at least one call completed & validated. -/
theorem tool_stream_finish_reason_iff_valid_1583 (completedValidCalls : Nat) :
    toolStreamFinishIsToolCalls1583 completedValidCalls = true ↔ 0 < completedValidCalls := by
  unfold toolStreamFinishIsToolCalls1583
  simp

-- ============================================================================
-- Layer 2 LowRustIR Codegen + Exact Spec Equivalence
-- ============================================================================

def irToolStreamStartAllowed1583Expr : BoolExpr :=
  .eq (.var "idx") (.var "opened_calls")

def irToolStreamArgsAllowed1583Expr : BoolExpr :=
  .lt (.var "idx") (.var "opened_calls")

def irToolStreamEmitTrailingBatch1583Expr : BoolExpr :=
  .and (.eq (.var "streamed_opened_calls") (.lit 0))
    (.lt (.lit 0) (.var "valid_tc_count"))

def irToolStreamFinishIsToolCalls1583Expr : BoolExpr :=
  .lt (.lit 0) (.var "completed_valid_calls")

-- ============================================================================
-- Issue #1604 — Depth-1 JSON Envelope Live-Eligibility & Deferred Multi-Block Fallback
-- ============================================================================

/-- Live incremental envelope streaming (`JsonLiveToolStreamer`) is permitted ONLY when the
    envelope root is a single JSON object (`isRootObj`), a declared depth-1 `"name"` appears
    before depth-1 `"arguments"`/`"parameters"` (`hasTopName && hasTopArgs && afterTopName`),
    and it is not a nested `"function"` wrapper (`!isFuncWrapper`). Arrays (`[...]`),
    reversed-key objects (`{"arguments":{"name":...},"name":...}`), and `"function"` wrappers
    all defer cleanly BEFORE any `ToolCallStart` is emitted (`#1604`). -/
def toolEnvelopeLiveEligible1604
    (isRootObj hasTopName hasTopArgs afterTopName isFuncWrapper : Bool) : Bool :=
  isRootObj && hasTopName && hasTopArgs && afterTopName && !isFuncWrapper

/-- When a deferred envelope finishes after a prior envelope in the same turn already emitted
    live deltas (`0 < openedPrior`), the streamer MUST emit the deferred envelope via the shared
    batch parser iff `liveEmitted == 0`, preventing both dropped calls and double-emission (`#1604`). -/
def toolEnvelopeDeferredFallback1604 (liveEmitted openedPrior : Nat) : Bool :=
  decide (liveEmitted == 0) && decide (0 < openedPrior)

theorem tool_envelope_array_defers_1604
    (hasTopName hasTopArgs afterTopName isFuncWrapper : Bool) :
    toolEnvelopeLiveEligible1604 false hasTopName hasTopArgs afterTopName isFuncWrapper = false := by
  rfl

theorem tool_envelope_args_before_name_defers_1604
    (isRootObj hasTopName hasTopArgs isFuncWrapper : Bool) :
    toolEnvelopeLiveEligible1604 isRootObj hasTopName hasTopArgs false isFuncWrapper = false := by
  unfold toolEnvelopeLiveEligible1604
  cases isRootObj <;> cases hasTopName <;> cases hasTopArgs <;> cases isFuncWrapper <;> rfl

theorem tool_envelope_func_wrapper_defers_1604
    (isRootObj hasTopName hasTopArgs afterTopName : Bool) :
    toolEnvelopeLiveEligible1604 isRootObj hasTopName hasTopArgs afterTopName true = false := by
  unfold toolEnvelopeLiveEligible1604
  cases isRootObj <;> cases hasTopName <;> cases hasTopArgs <;> cases afterTopName <;> rfl

theorem tool_envelope_deferred_no_dup_1604 (liveEmitted openedPrior : Nat) (hLive : 0 < liveEmitted) :
    toolEnvelopeDeferredFallback1604 liveEmitted openedPrior = false := by
  unfold toolEnvelopeDeferredFallback1604
  have hNe : liveEmitted ≠ 0 := by omega
  simp [hNe]

theorem tool_envelope_deferred_no_drop_1604 (openedPrior : Nat) (hPrior : 0 < openedPrior) :
    toolEnvelopeDeferredFallback1604 0 openedPrior = true := by
  unfold toolEnvelopeDeferredFallback1604
  simp [hPrior]

def irToolEnvelopeLiveEligible1604Expr : BoolExpr :=
  .and
    (.and
      (.and (.var "is_root_obj") (.var "has_top_name"))
      (.and (.var "has_top_args") (.var "after_top_name")))
    (.not (.var "is_func_wrapper"))

def irToolEnvelopeDeferredFallback1604Expr : BoolExpr :=
  .and (.eq (.var "live_emitted") (.lit 0)) (.lt (.lit 0) (.var "opened_prior"))

theorem ir_tool_envelope_live_eligible_1604_equiv
    (isRootObj hasTopName hasTopArgs afterTopName isFuncWrapper : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k => match k with
          | "is_root_obj" => isRootObj
          | "has_top_name" => hasTopName
          | "has_top_args" => hasTopArgs
          | "after_top_name" => afterTopName
          | "is_func_wrapper" => isFuncWrapper
          | _ => false }
      irToolEnvelopeLiveEligible1604Expr =
      toolEnvelopeLiveEligible1604 isRootObj hasTopName hasTopArgs afterTopName isFuncWrapper := by
  unfold irToolEnvelopeLiveEligible1604Expr toolEnvelopeLiveEligible1604
  cases isRootObj <;> cases hasTopName <;> cases hasTopArgs <;> cases afterTopName <;>
    cases isFuncWrapper <;> rfl

theorem ir_tool_envelope_deferred_fallback_1604_equiv (liveEmitted openedPrior : Nat) :
    evalBool
      { u64Val := fun k => match k with
          | "live_emitted" => liveEmitted
          | "opened_prior" => openedPrior
          | _ => 0
        boolVal := fun _ => false }
      irToolEnvelopeDeferredFallback1604Expr =
      toolEnvelopeDeferredFallback1604 liveEmitted openedPrior := by
  rfl

theorem ir_tool_stream_start_allowed_1583_equiv (idx openedCalls : Nat) :
    evalBool
      { u64Val := fun k => match k with | "idx" => idx | "opened_calls" => openedCalls | _ => 0
        boolVal := fun _ => false }
      irToolStreamStartAllowed1583Expr = toolCallStartAllowed1583 idx openedCalls := by
  rfl

theorem ir_tool_stream_args_allowed_1583_equiv (idx openedCalls : Nat) :
    evalBool
      { u64Val := fun k => match k with | "idx" => idx | "opened_calls" => openedCalls | _ => 0
        boolVal := fun _ => false }
      irToolStreamArgsAllowed1583Expr = toolCallArgsAllowed1583 idx openedCalls := by
  rfl

theorem ir_tool_stream_emit_trailing_batch_1583_equiv (streamedOpenedCalls validTcCount : Nat) :
    evalBool
      { u64Val := fun k => match k with
          | "streamed_opened_calls" => streamedOpenedCalls
          | "valid_tc_count" => validTcCount | _ => 0
        boolVal := fun _ => false }
      irToolStreamEmitTrailingBatch1583Expr =
      toolStreamEmitTrailingBatch1583 streamedOpenedCalls validTcCount := by
  rfl

theorem ir_tool_stream_finish_is_tool_calls_1583_equiv (completedValidCalls : Nat) :
    evalBool
      { u64Val := fun k => match k with | "completed_valid_calls" => completedValidCalls | _ => 0
        boolVal := fun _ => false }
      irToolStreamFinishIsToolCalls1583Expr = toolStreamFinishIsToolCalls1583 completedValidCalls := by
  rfl

def incrementalToolStream1583Fns : List FnDecl :=
  [ { name := "tool_stream_start_allowed_1583_ir"
      doc := "Lean #1583 LowRustIR: monotonic start-once guard for incremental delta.tool_calls."
      params := [("idx", .u64), ("opened_calls", .u64)]
      body := .retBool irToolStreamStartAllowed1583Expr }
  , { name := "tool_stream_args_allowed_1583_ir"
      doc := "Lean #1583 LowRustIR: start-precedes-args guard for incremental delta.tool_calls."
      params := [("idx", .u64), ("opened_calls", .u64)]
      body := .retBool irToolStreamArgsAllowed1583Expr }
  , { name := "tool_stream_emit_trailing_batch_1583_ir"
      doc := "Lean #1583 LowRustIR: suppress trailing batch tool_calls when already streamed incrementally."
      params := [("streamed_opened_calls", .u64), ("valid_tc_count", .u64)]
      body := .retBool irToolStreamEmitTrailingBatch1583Expr }
  , { name := "tool_stream_finish_is_tool_calls_1583_ir"
      doc := "Lean #1583 LowRustIR: fail-closed finish_reason == tool_calls iff completed_valid_calls > 0."
      params := [("completed_valid_calls", .u64)]
      body := .retBool irToolStreamFinishIsToolCalls1583Expr }
  , { name := "tool_envelope_live_eligible_1604_ir"
      doc := "Lean #1604 LowRustIR: allow incremental JSON envelope streaming only for flat depth-1 objects with declared name before arguments/parameters."
      params :=
        [ ("is_root_obj", .bool)
        , ("has_top_name", .bool)
        , ("has_top_args", .bool)
        , ("after_top_name", .bool)
        , ("is_func_wrapper", .bool) ]
      body := .retBool irToolEnvelopeLiveEligible1604Expr }
  , { name := "tool_envelope_deferred_fallback_1604_ir"
      doc := "Lean #1604 LowRustIR: emit deferred envelope via batch parser at finish_envelope iff live_emitted == 0 and a prior call already streamed."
      params := [("live_emitted", .u64), ("opened_prior", .u64)]
      body := .retBool irToolEnvelopeDeferredFallback1604Expr } ]

end LeanSonic.Proofs.IncrementalToolStream1583
