import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

/-!
# Issue #1582 — Pure-Prefill Park Provenance & Superseded-Before-LRU Invariants

Clean-room formalization of two shared prefix-parking safety laws audited against
`ashhart/TensorFold#12252` (Apache-2.0) and `jesdga95/basalt#5072` (MIT):
1. **Pure-Prefill Park Provenance (`park_snapshot_pos_invariant_1582_ir` &
   `mg_pure_prefill_park_safe_1582_ir`)**: A parked snapshot keyed by `prompt_len`
   tokens is admissible and restorable iff `pure_prefill_only = true`,
   `prompt_len > 0`, and `snap_pos == prompt_len`. Capturing a post-decode state
   where `snap_pos = prompt_len + em` (`em > 0`) or where SWA/DF2 rings wrapped
   during decode is rejected fail-closed so subsequent continuation prefill
   `&prompt[prompt_len..]` never shifts RoPE positions by `+em` or retains stale
   decoded KV rows.
2. **Superseded-Before-LRU Drop in `UnifiedPrefixParkPool`
   (`unified_park_is_superseded_1582_ir`)**: Reuses the proved `#966`/`#1426`
   predicate (`isSupersededTailSnapshot966 true oldLen newLen lcpLen 0 false`)
   to reclaim strict-prefix prior turns of the same conversation BEFORE evicting
   unrelated conversations via LRU, while strictly preserving equal-length
   duplicates and unrelated/sibling branches.
-/

namespace LeanSonic.Proofs.PrefixParkPurity1582

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs

/-- Pure-prefill provenance gate for `UnifiedPrefixParkPool` park & restore (`#1582`). -/
def parkSnapshotPosInvariant1582 (promptLen snapPos : Nat) (purePrefillOnly : Bool) : Bool :=
  purePrefillOnly && decide (0 < promptLen) && decide (snapPos == promptLen)

/-- Pure-prefill live slot-0 snapshot safety gate for `Muse-Glimmer-1.5` (`#1582`).
    Allows snapshotting `[0..promptLen)` iff `0 < promptLen <= enginePos` AND either:
    - no decode advanced past `promptLen` (`enginePos == promptLen ∧ writtenHw == promptLen ∧ (!hasDf2 ∨ df2Hw ≤ promptLen)`), or
    - neither the target SWA ring nor the optional DFlash-2 SWA ring has wrapped
      (`writtenHw ≤ swaRingCap ∧ (!hasDf2 ∨ df2Hw ≤ df2RingCap)`), so prefix rows `[0..promptLen)`
      remain bit-identical to pure prefill. -/
def mgPurePrefillParkSafe1582
    (promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap : Nat) (hasDf2 : Bool) : Bool :=
  let lenOk := decide (0 < promptLen) && decide (promptLen ≤ enginePos)
  let exactPure :=
    decide (enginePos == promptLen) &&
    decide (writtenHw == promptLen) &&
    (!hasDf2 || decide (df2Hw ≤ promptLen))
  let ringUnwrapped :=
    decide (writtenHw ≤ swaRingCap) &&
    (!hasDf2 || decide (df2Hw ≤ df2RingCap))
  lenOk && (exactPure || ringUnwrapped)

/-- Shared `UnifiedPrefixParkPool` `#966`/`#1426` superseded-entry predicate (`#1582`). -/
def unifiedParkIsSuperseded1582 (oldLen newLen lcpLen : Nat) : Bool :=
  isSupersededTailSnapshot966 true oldLen newLen lcpLen 0 false

-- ============================================================================
-- Theorems (Gate 1)
-- ============================================================================

/-- Theorem 1: `parkSnapshotPosInvariant1582` holds iff `purePrefillOnly = true`,
    `promptLen > 0`, and `snapPos = promptLen` (zero RoPE shift on restore + append). -/
theorem park_snapshot_pos_invariant_1582_sound
    (promptLen snapPos : Nat) (purePrefillOnly : Bool) :
    parkSnapshotPosInvariant1582 promptLen snapPos purePrefillOnly = true ↔
      purePrefillOnly = true ∧ 0 < promptLen ∧ snapPos = promptLen := by
  unfold parkSnapshotPosInvariant1582
  cases purePrefillOnly <;> simp

/-- Theorem 2 (`TensorFold#12252` post-decode shift exclusion): any snapshot whose
    cursor advanced by `em > 0` decoded tokens past `promptLen` is rejected fail-closed. -/
theorem park_snapshot_post_decode_shift_rejected_1582
    (promptLen em : Nat) (hEm : 0 < em) (purePrefillOnly : Bool) :
    parkSnapshotPosInvariant1582 promptLen (promptLen + em) purePrefillOnly = false := by
  unfold parkSnapshotPosInvariant1582
  cases purePrefillOnly
  · rfl
  · simp; omega

/-- Theorem 3: any non-pure-prefill snapshot is rejected fail-closed even if `snapPos = promptLen`. -/
theorem park_snapshot_non_pure_rejected_1582 (promptLen snapPos : Nat) :
    parkSnapshotPosInvariant1582 promptLen snapPos false = false := by
  rfl

/-- Theorem 4 (`TensorFold#12252` wrapped SWA ring exclusion): if decode advanced past
    `promptLen` (`enginePos > promptLen`) AND the target SWA ring wrapped (`writtenHw > swaRingCap`),
    live slot-0 snapshotting MUST fail closed. -/
theorem mg_wrapped_swa_post_decode_park_rejected_1582
    (promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap : Nat) (hasDf2 : Bool)
    (hDecode : promptLen < enginePos) (hWrap : swaRingCap < writtenHw) :
    mgPurePrefillParkSafe1582 promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap hasDf2 =
      false := by
  unfold mgPurePrefillParkSafe1582
  have hNe : enginePos ≠ promptLen := by omega
  have hNotLe : ¬ (writtenHw ≤ swaRingCap) := by omega
  simp [hNe, hNotLe]

/-- Theorem 5: if decode advanced past `promptLen` AND DFlash-2 is active with a wrapped DF2 ring
    (`df2Hw > df2RingCap`), live slot-0 snapshotting MUST fail closed. -/
theorem mg_wrapped_df2_post_decode_park_rejected_1582
    (promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap : Nat)
    (hDecode : promptLen < enginePos) (hDf2Wrap : df2RingCap < df2Hw) :
    mgPurePrefillParkSafe1582 promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap true =
      false := by
  unfold mgPurePrefillParkSafe1582
  have hNe : enginePos ≠ promptLen := by omega
  have hNotLe : ¬ (df2Hw ≤ df2RingCap) := by omega
  simp [hNe, hNotLe]

/-- Theorem 6 (`basalt#5072`): in `UnifiedPrefixParkPool`, an entry is superseded iff it is a
    non-empty strict prefix (`0 < oldLen < newLen ∧ lcpLen = oldLen`). -/
theorem unified_park_superseded_strict_prefix_1582 (oldLen newLen lcpLen : Nat) :
    unifiedParkIsSuperseded1582 oldLen newLen lcpLen = true ↔
      0 < oldLen ∧ oldLen < newLen ∧ lcpLen = oldLen := by
  unfold unifiedParkIsSuperseded1582 isSupersededTailSnapshot966
  by_cases hZero : oldLen = 0
  · subst hZero; simp
  · by_cases hLcpZero : lcpLen = 0
    · subst hLcpZero; simp; omega
    · by_cases hLcpGtOld : lcpLen > oldLen
      · have h1 : (decide (lcpLen > oldLen)) = true := decide_eq_true hLcpGtOld
        simp [h1]; omega
      · by_cases hLcpGtNew : lcpLen > newLen
        · have h2 : (decide (lcpLen > newLen)) = true := decide_eq_true hLcpGtNew
          simp [h2]; omega
        · by_cases hStrict : oldLen < newLen ∧ lcpLen = oldLen
          · rcases hStrict with ⟨hLt, hEq⟩
            simp [hZero, hLt, hEq]
            omega
          · have hGt1 : ¬ (lcpLen > oldLen) := by omega
            have hGt2 : ¬ (lcpLen > newLen) := by omega
            simp [hZero, hLcpZero, hGt1, hGt2]
            omega

/-- Theorem 7 (`#1426`): equal-length entries are never classified as superseded. -/
theorem unified_park_equal_len_never_superseded_1582 (len lcpLen : Nat) :
    unifiedParkIsSuperseded1582 len len lcpLen = false := by
  cases h : unifiedParkIsSuperseded1582 len len lcpLen with
  | false => rfl
  | true =>
    have ⟨_, hLt, _⟩ := (unified_park_superseded_strict_prefix_1582 len len lcpLen).mp h
    omega

/-- Theorem 8: unrelated or sibling-branch conversations (`lcpLen < oldLen`) are never
    dropped by `drop_superseded`. -/
theorem unified_park_unrelated_never_superseded_1582
    (oldLen newLen lcpLen : Nat) (hDiv : lcpLen < oldLen) :
    unifiedParkIsSuperseded1582 oldLen newLen lcpLen = false := by
  cases h : unifiedParkIsSuperseded1582 oldLen newLen lcpLen with
  | false => rfl
  | true =>
    have ⟨_, _, hEq⟩ := (unified_park_superseded_strict_prefix_1582 oldLen newLen lcpLen).mp h
    omega

/-- Theorem 9 (`basalt#5072`): reclaiming a superseded entry of size `supBytes ≤ usedBytes`
    strictly reduces memory pressure before unrelated LRU eviction. -/
theorem unified_park_superseded_reduces_pressure_1582
    (usedBytes supBytes newBytes : Nat) (hSub : supBytes ≤ usedBytes) (hPos : 0 < supBytes) :
    (usedBytes - supBytes) + newBytes < usedBytes + newBytes := by
  omega

-- ============================================================================
-- Layer 2 LowRustIR Codegen + Exact Spec Equivalence
-- ============================================================================

def irParkSnapshotPosInvariant1582Expr : BoolExpr :=
  .and (.and (.var "pure_prefill_only") (.lt (.lit 0) (.var "prompt_len")))
    (.eq (.var "snap_pos") (.var "prompt_len"))

def irMgPurePrefillParkSafe1582Expr : BoolExpr :=
  let lenOk := .and (.lt (.lit 0) (.var "prompt_len")) (.le (.var "prompt_len") (.var "engine_pos"))
  let exactPure :=
    .and (.and (.eq (.var "engine_pos") (.var "prompt_len"))
      (.eq (.var "written_hw") (.var "prompt_len")))
      (.or (.not (.var "has_df2")) (.le (.var "df2_hw") (.var "prompt_len")))
  let ringUnwrapped :=
    .and (.le (.var "written_hw") (.var "swa_ring_cap"))
      (.or (.not (.var "has_df2")) (.le (.var "df2_hw") (.var "df2_ring_cap")))
  .and lenOk (.or exactPure ringUnwrapped)

def irUnifiedParkIsSuperseded1582Expr : BoolExpr :=
  .and (.and (.lt (.lit 0) (.var "old_len")) (.lt (.var "old_len") (.var "new_len")))
    (.eq (.var "lcp_len") (.var "old_len"))

theorem ir_park_snapshot_pos_invariant_1582_equiv
    (promptLen snapPos : Nat) (purePrefillOnly : Bool) :
    evalBool
      { u64Val := fun k => match k with | "prompt_len" => promptLen | "snap_pos" => snapPos | _ => 0
        boolVal := fun k => match k with | "pure_prefill_only" => purePrefillOnly | _ => false }
      irParkSnapshotPosInvariant1582Expr =
      parkSnapshotPosInvariant1582 promptLen snapPos purePrefillOnly := by
  rfl

theorem ir_mg_pure_prefill_park_safe_1582_equiv
    (promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap : Nat) (hasDf2 : Bool) :
    evalBool
      { u64Val := fun k => match k with
          | "prompt_len" => promptLen | "engine_pos" => enginePos
          | "written_hw" => writtenHw | "swa_ring_cap" => swaRingCap
          | "df2_hw" => df2Hw | "df2_ring_cap" => df2RingCap | _ => 0
        boolVal := fun k => match k with | "has_df2" => hasDf2 | _ => false }
      irMgPurePrefillParkSafe1582Expr =
      mgPurePrefillParkSafe1582 promptLen enginePos writtenHw swaRingCap df2Hw df2RingCap hasDf2 := by
  rfl

theorem ir_unified_park_is_superseded_1582_equiv (oldLen newLen lcpLen : Nat) :
    evalBool
      { u64Val := fun k => match k with | "old_len" => oldLen | "new_len" => newLen | "lcp_len" => lcpLen | _ => 0
        boolVal := fun _ => false }
      irUnifiedParkIsSuperseded1582Expr =
      unifiedParkIsSuperseded1582 oldLen newLen lcpLen := by
  let env : Env :=
    { u64Val := fun k => match k with | "old_len" => oldLen | "new_len" => newLen | "lcp_len" => lcpLen | _ => 0
      boolVal := fun _ => false }
  change evalBool env irUnifiedParkIsSuperseded1582Expr = unifiedParkIsSuperseded1582 oldLen newLen lcpLen
  cases h : unifiedParkIsSuperseded1582 oldLen newLen lcpLen with
  | true =>
    have ⟨hPos, hLt, hEq⟩ := (unified_park_superseded_strict_prefix_1582 oldLen newLen lcpLen).mp h
    simp [env, irUnifiedParkIsSuperseded1582Expr, evalBool, evalU64, hPos, hLt, hEq]
  | false =>
    cases hIr : evalBool env irUnifiedParkIsSuperseded1582Expr with
    | false => rfl
    | true =>
      simp [env, irUnifiedParkIsSuperseded1582Expr, evalBool, evalU64] at hIr
      have hTrue := (unified_park_superseded_strict_prefix_1582 oldLen newLen lcpLen).mpr
        ⟨hIr.1.1, hIr.1.2, hIr.2⟩
      rw [hTrue] at h
      cases h

def prefixParkPurity1582Fns : List FnDecl :=
  [ { name := "park_snapshot_pos_invariant_1582_ir"
      doc := "Lean #1582 LowRustIR: pure-prefill snapshot pos == prompt_len invariant (TensorFold#12252)."
      params := [("prompt_len", .u64), ("snap_pos", .u64), ("pure_prefill_only", .bool)]
      body := .retBool irParkSnapshotPosInvariant1582Expr }
  , { name := "mg_pure_prefill_park_safe_1582_ir"
      doc := "Lean #1582 LowRustIR: Muse-Glimmer live slot-0 pure-prefill snapshot safety gate."
      params :=
        [ ("prompt_len", .u64), ("engine_pos", .u64), ("written_hw", .u64)
        , ("swa_ring_cap", .u64), ("df2_hw", .u64), ("df2_ring_cap", .u64)
        , ("has_df2", .bool) ]
      body := .retBool irMgPurePrefillParkSafe1582Expr }
  , { name := "unified_park_is_superseded_1582_ir"
      doc := "Lean #1582 LowRustIR: UnifiedPrefixParkPool strict-prefix superseded drop before LRU (basalt#5072)."
      params := [("old_len", .u64), ("new_len", .u64), ("lcp_len", .u64)]
      body := .retBool irUnifiedParkIsSuperseded1582Expr } ]

end LeanSonic.Proofs.PrefixParkPurity1582
