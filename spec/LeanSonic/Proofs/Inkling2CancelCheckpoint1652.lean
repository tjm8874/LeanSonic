/-
  Issue `#1652`: Inkling-2-Mini Cancelled Chunked-Prefill Exact Checkpoint Commit Length
  ======================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  Fixes cancelled chunked-prefill checkpoint length desync and sticky-prefix wipe
  after non-aligned sticky-slot reuse in `crates/leansonic-cli/src/serve_batch.rs`.

  Whenever `effective_reuse > 0` is not a multiple of `chunk_len` (`2048`), computing
  `committed_len = completed_chunks * chunk_len` either wipes an intact sticky prefix
  when cancelled before chunk 0 (`completed_chunks = 0`), or publishes a truncated
  prefix `k * chunk_len < gpu_pos` after `k >= 1` chunks, causing double-feeding of
  `KV` and `short_conv4` recurrent state on subsequent requests when DFlash-2 is off.

  The verified `ink2_cancelled_prefill_commit_len_1652_ir` helper publishes `cursor`
  if and only if `0 < cursor`, `gpu_pos = cursor`, and `initial_cursor <= cursor`;
  otherwise it fails closed to `0` (`release_free`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Inkling2CancelCheckpoint1652

open LeanSonic.Core.LowRustIR

/-- Pure specification of exact cancelled chunked-prefill checkpoint commit length. -/
def ink2CancelledPrefillCommitLen1652 (cursor gpuPos initialCursor : Nat) : Nat :=
  if 0 < cursor ∧ gpuPos = cursor ∧ initialCursor ≤ cursor then cursor else 0

/-- LowRustIR expression emitted to `crates/leansonic-core/src/generated_low_ir.rs`. -/
def irInk2CancelledPrefillCommitLen1652Expr : U64Expr :=
  .ite
    (.and (.lt (.lit 0) (.var "cursor"))
      (.and (.eq (.var "gpu_pos") (.var "cursor"))
        (.le (.var "initial_cursor") (.var "cursor"))))
    (.var "cursor")
    (.lit 0)

def irInk2CancelledPrefillCommitLen1652Fn : FnDecl :=
  { name := "ink2_cancelled_prefill_commit_len_1652_ir"
    doc := "SSOT #1652: exact cancelled chunked-prefill commit length (returns cursor iff cursor > 0 && gpu_pos == cursor && initial_cursor <= cursor; else 0 fail-closed)."
    params :=
      [ ("cursor", .u64)
      , ("gpu_pos", .u64)
      , ("initial_cursor", .u64) ]
    body := .retU64 irInk2CancelledPrefillCommitLen1652Expr }

/-- List of LowRustIR functions exported by this module. -/
def inkling2CancelCheckpoint1652Fns : List FnDecl :=
  [irInk2CancelledPrefillCommitLen1652Fn]

/-- Theorem 1: Whenever the committed checkpoint length is non-zero, it equals
    `gpu_pos` strictly (zero double-feeding of KV or `short_conv4` recurrent state). -/
theorem commit_len_eq_gpu_pos_when_nonzero (cursor gpuPos initialCursor : Nat)
    (hNz : 0 < ink2CancelledPrefillCommitLen1652 cursor gpuPos initialCursor) :
    ink2CancelledPrefillCommitLen1652 cursor gpuPos initialCursor = gpuPos := by
  unfold ink2CancelledPrefillCommitLen1652 at hNz ⊢
  split at hNz
  · rename_i h
    simp [h]
  · omega

/-- Theorem 2: Cancelling before executing the first new chunk (`cursor = initialCursor > 0`
    and `gpuPos = cursor`) preserves the intact sticky-slot prefix instead of wiping it. -/
theorem commit_len_preserves_initial_reuse (initialCursor : Nat)
    (hPos : 0 < initialCursor) :
    ink2CancelledPrefillCommitLen1652 initialCursor initialCursor initialCursor = initialCursor := by
  unfold ink2CancelledPrefillCommitLen1652
  simp [hPos]

/-- Theorem 3: Any mismatch between host `cursor` and GPU `gpuPos` fails closed to `0`,
    forcing `slots.release_free(seq)` rather than publishing a desynced prefix. -/
theorem commit_len_fail_closed_on_desync (cursor gpuPos initialCursor : Nat)
    (hNe : gpuPos ≠ cursor) :
    ink2CancelledPrefillCommitLen1652 cursor gpuPos initialCursor = 0 := by
  unfold ink2CancelledPrefillCommitLen1652
  simp [hNe]

/-- Theorem 4: Zero `cursor` always fails closed to `0`. -/
theorem commit_len_fail_closed_on_zero_cursor (gpuPos initialCursor : Nat) :
    ink2CancelledPrefillCommitLen1652 0 gpuPos initialCursor = 0 := by
  unfold ink2CancelledPrefillCommitLen1652
  simp

/-- Theorem 5: Inverted cursors (`cursor < initialCursor`) fail closed to `0`. -/
theorem commit_len_fail_closed_on_inverted_cursors (cursor gpuPos initialCursor : Nat)
    (hInv : cursor < initialCursor) :
    ink2CancelledPrefillCommitLen1652 cursor gpuPos initialCursor = 0 := by
  unfold ink2CancelledPrefillCommitLen1652
  have hNotLe : ¬ (initialCursor ≤ cursor) := by omega
  simp [hNotLe]

/-- Theorem 6: Committed length never exceeds `cursor`. -/
theorem commit_len_le_cursor (cursor gpuPos initialCursor : Nat) :
    ink2CancelledPrefillCommitLen1652 cursor gpuPos initialCursor ≤ cursor := by
  unfold ink2CancelledPrefillCommitLen1652
  split <;> omega

/-- Theorem 7: Concrete non-aligned reuse (`1500`) before chunk 0 and after 1 chunk (`+2048 = 3548`)
    both commit exact `gpu_pos` (`1500` and `3548`), never `0` or `2048`. -/
theorem commit_len_non_aligned_chunk_exact :
    ink2CancelledPrefillCommitLen1652 1500 1500 1500 = 1500 ∧
    ink2CancelledPrefillCommitLen1652 3548 3548 1500 = 3548 := by
  decide

/-- Theorem 8: LowRustIR evaluation agrees bit-for-bit with the Lean specification. -/
theorem ir_ink2_cancelled_prefill_commit_len_1652_equiv
    (cursor gpuPos initialCursor : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "cursor" then cursor
          else if k == "gpu_pos" then gpuPos
          else if k == "initial_cursor" then initialCursor
          else 0
        boolVal := fun _ => false }
      irInk2CancelledPrefillCommitLen1652Expr =
      ink2CancelledPrefillCommitLen1652 cursor gpuPos initialCursor := by
  simp [evalU64, evalBool, irInk2CancelledPrefillCommitLen1652Expr,
    ink2CancelledPrefillCommitLen1652]

end LeanSonic.Proofs.Inkling2CancelCheckpoint1652
