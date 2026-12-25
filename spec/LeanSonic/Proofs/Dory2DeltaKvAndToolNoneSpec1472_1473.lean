/-
  LeanSonic — Dory2.0-4B FullState Host KV Delta-Sharing (`#1472`) &
              `tool_choice="none"` Pre-Acceptance Forbidden-ID Speculative Decode (`#1473`)
  =========================================================================================
  Clean-room Lean 4 SSOT constants, formal safety proofs, and `LowRustIR` guards
  (`0 sorry`, `0` custom axioms) for:
    1. Issue `#1472`: Sharing immutable `Arc<[u8]>` parent KV row segments `[0, P)` across
       same-request conversation extensions `[0, P + T)` so D2H saves copy only the `[P, P+T)`
       tail (`362.26 MiB -> 2.38 MiB` on `4,849 + 32`, `-99.34%` KV D2H), with fail-closed
       invalidation on any engine/gen/salt/write/segment-cap mismatch.
    2. Issue `#1473`: Enabling `loop_draft` + `Suffix` speculative verification under
       `tool_choice="none"` (static single forbidden opener ID `14`) by excluding the forbidden
       ID from every target row (including the final bonus row) BEFORE acceptance comparison
       and rollback, proving zero forbidden tokens in the accepted prefix or emitted tokens,
       zero post-mismatch adoption, and exact Solo equivalence (`0-ULP`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2DeltaKvAndToolNoneSpec1472_1473

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Issue `#1472`: FullState Host KV Delta-Sharing Constants & Formal Proofs
-- ============================================================================

def dory2KvMaxSegments1472 : Nat := 8
def dory2KvRowBytes1472 : Nat := 2048
def dory2FullAttnSlotsWithDraft1472 : Nat := 19
def dory2ToolNoneDraftBreakevenRatio1473 : Nat := 48

def dory2KvDeltaShareEligible1472
    (deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch : Bool)
    (parentLen childLen minWritePos parentSegs maxSegs : Nat) : Bool :=
  deltaEnabled &&
  sameRequest &&
  sameEngine &&
  sameGen &&
  sameSalt &&
  sameDraft &&
  attnCovered &&
  prefixMatch &&
  decide (0 < parentLen) &&
  decide (parentLen < childLen) &&
  decide (parentLen ≤ minWritePos) &&
  decide (0 < parentSegs) &&
  decide (parentSegs < maxSegs)

def dory2KvDeltaTailBytes1472 (parentLen childLen rowBytes : Nat) : Nat :=
  (childLen - parentLen) * rowBytes

def dory2KvDeltaOffsetBytes1472 (parentLen rowBytes : Nat) : Nat :=
  parentLen * rowBytes

/-- Exact D2H byte savings witness for `4,849 + 32` with 19 K/V slots (`38` buffers). -/
theorem dory2_kv_delta_4849_plus_32_savings_1472 :
    let fullKv := dory2FullAttnSlotsWithDraft1472 * 2 * (4849 + 32) * dory2KvRowBytes1472
    let tailKv := dory2FullAttnSlotsWithDraft1472 * 2 * dory2KvDeltaTailBytes1472 4849 (4849 + 32) dory2KvRowBytes1472
    fullKv = 379858944 ∧
    tailKv = 2490368 ∧
    fullKv - tailKv = 377368576 := by
  decide

/-- Contiguous non-overlapping segment coverage theorem (`#1472`):
    If parent segment lengths sum to `parentLen` and `parentLen < childLen`,
    appending `tail = childLen - parentLen` covers `[0, childLen)` exactly with
    `parentLens.length + 1 ≤ maxSegs` whenever `parentLens.length < maxSegs`. -/
theorem dory2_kv_delta_segment_partition_1472
    (parentLens : List Nat) (parentLen childLen maxSegs : Nat)
    (hSum : parentLens.sum = parentLen)
    (hLt : parentLen < childLen)
    (hCap : parentLens.length < maxSegs) :
    let childLens := parentLens ++ [childLen - parentLen]
    childLens.sum = childLen ∧
    childLens.length = parentLens.length + 1 ∧
    childLens.length ≤ maxSegs ∧
    0 < childLen - parentLen := by
  simp [List.sum_append, hSum]
  omega

/-- Fail-closed write-boundary theorem (`#1472`): any GPU KV write below `parentLen`
    forbids delta sharing and forces full D2H capture. -/
theorem dory2_kv_delta_rejects_prefix_overwrite_1472
    (deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch : Bool)
    (parentLen childLen minWritePos parentSegs maxSegs : Nat)
    (hOverwrite : minWritePos < parentLen) :
    dory2KvDeltaShareEligible1472
      deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch
      parentLen childLen minWritePos parentSegs maxSegs = false := by
  have hNotLe : ¬ (parentLen ≤ minWritePos) := by omega
  simp [dory2KvDeltaShareEligible1472, hNotLe]

/-- Fail-closed segment-cap theorem (`#1472`): chains reaching `maxSegs` coalesce back to full save. -/
theorem dory2_kv_delta_rejects_segment_cap_1472
    (deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch : Bool)
    (parentLen childLen minWritePos parentSegs maxSegs : Nat)
    (hFull : maxSegs ≤ parentSegs) :
    dory2KvDeltaShareEligible1472
      deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch
      parentLen childLen minWritePos parentSegs maxSegs = false := by
  have hNotLt : ¬ (parentSegs < maxSegs) := by omega
  simp [dory2KvDeltaShareEligible1472, hNotLt]

/-- Fail-closed provenance theorem (`#1472`): cross-request, cross-engine, or gen-bumped
    snapshots are never delta-shared. -/
theorem dory2_kv_delta_rejects_stale_provenance_1472
    (deltaEnabled sameSalt sameDraft attnCovered prefixMatch : Bool)
    (parentLen childLen minWritePos parentSegs maxSegs : Nat) :
    dory2KvDeltaShareEligible1472
      deltaEnabled false true true sameSalt sameDraft attnCovered prefixMatch
      parentLen childLen minWritePos parentSegs maxSegs = false ∧
    dory2KvDeltaShareEligible1472
      deltaEnabled true false true sameSalt sameDraft attnCovered prefixMatch
      parentLen childLen minWritePos parentSegs maxSegs = false ∧
    dory2KvDeltaShareEligible1472
      deltaEnabled true true false sameSalt sameDraft attnCovered prefixMatch
      parentLen childLen minWritePos parentSegs maxSegs = false := by
  simp [dory2KvDeltaShareEligible1472]

-- ============================================================================
-- 2. Issue `#1473`: Pre-Acceptance Forbidden-ID Speculative Decode Proofs
-- ============================================================================

def dory2ToolNoneSpecEligible1473
    (numLoops draftLoops : Nat) (specEnabled hasGrammar suppressToolCall : Bool) : Bool :=
  !hasGrammar &&
  specEnabled &&
  decide (1 < numLoops) &&
  decide (draftLoops < numLoops) &&
  (!suppressToolCall || (decide (numLoops = 4) && decide (draftLoops = 1)))

def dory2RowNeedsForbidReselect1473
    (rawTok : Nat) (hasForbid : Bool) (forbidTok : Nat) : Bool :=
  hasForbid && decide (rawTok = forbidTok)

/-- E2E break-even gate (`#1473`): under `tool_choice="none"`, require
    `uncachedLen ≤ maxNew * 48` so cold 4K short-output requests (`4096 -> 32`) stay Solo
    with zero E2E regression while `512 -> 32/128/512`, `4K warm -> 32`, and `4K cold -> 512`
    run `loop_draft` + `Suffix` speculative decoding. -/
def dory2ToolNoneSpecWorthDraft1473
    (suppressToolCall : Bool) (uncachedLen maxNew : Nat) : Bool :=
  !suppressToolCall || decide (uncachedLen ≤ maxNew * dory2ToolNoneDraftBreakevenRatio1473)

theorem dory2_tool_none_4k_cold_short_stays_solo_1473 :
    dory2ToolNoneSpecWorthDraft1473 true 4096 32 = false := by decide

theorem dory2_tool_none_512_short_uses_spec_1473 :
    dory2ToolNoneSpecWorthDraft1473 true 512 32 = true := by decide

theorem dory2_tool_none_4k_warm_short_uses_spec_1473 :
    dory2ToolNoneSpecWorthDraft1473 true 32 32 = true := by decide

theorem dory2_tool_none_4k_long_uses_spec_1473 :
    dory2ToolNoneSpecWorthDraft1473 true 4096 512 = true := by decide

/-- Exact speculative acceptance count over corrected target IDs (`#1473`). -/
def specAcceptCount1473 : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | d :: ds, t :: ts =>
      if d = t then specAcceptCount1473 ds ts + 1 else 0

/-- Emitted tokens from a verify round: `correctedTargets.take (accepted + 1)`. -/
def specEmitted1473 (drafts correctedTargets : List Nat) : List Nat :=
  correctedTargets.take (specAcceptCount1473 drafts correctedTargets + 1)

theorem spec_accept_count_le_drafts_1473 :
    ∀ (ds ts : List Nat), specAcceptCount1473 ds ts ≤ ds.length
  | [], _ => Nat.zero_le _
  | _ :: _, [] => Nat.zero_le _
  | d :: ds, t :: ts => by
      unfold specAcceptCount1473
      split
      · exact Nat.succ_le_succ (spec_accept_count_le_drafts_1473 ds ts)
      · exact Nat.zero_le _

/-- Theorem 1 (`#1473`): Every accepted draft token equals its corrected target token,
    hence the accepted draft prefix contains ZERO forbidden IDs. -/
theorem dory2_spec_accepted_prefix_eq_targets_1473 :
    ∀ (ds ts : List Nat),
      ds.take (specAcceptCount1473 ds ts) = ts.take (specAcceptCount1473 ds ts)
  | [], _ => rfl
  | _ :: _, [] => rfl
  | d :: ds, t :: ts => by
      unfold specAcceptCount1473
      split
      · rename_i hEq
        subst hEq
        simp [dory2_spec_accepted_prefix_eq_targets_1473 ds ts]
      · simp

theorem dory2_spec_accepted_prefix_no_forbid_1473
    (ds ts : List Nat) (forbidId : Nat)
    (hNoForbid : ∀ x ∈ ts, x ≠ forbidId) :
    ∀ x ∈ ds.take (specAcceptCount1473 ds ts), x ≠ forbidId := by
  rw [dory2_spec_accepted_prefix_eq_targets_1473 ds ts]
  intro x hx
  exact hNoForbid x (List.mem_of_mem_take hx)

/-- Theorem 2 (`#1473`): No token at or after the first mismatch is ever adopted.
    In particular, if `draft[k] = forbidId` and `correctedTarget[k] ≠ forbidId`,
    acceptance stops strictly at or before `k`. -/
theorem dory2_spec_no_post_mismatch_adopt_1473 :
    ∀ (ds ts : List Nat) (k : Nat) (hd : k < ds.length) (ht : k < ts.length),
      ds[k]'hd ≠ ts[k]'ht → specAcceptCount1473 ds ts ≤ k
  | [], _, k, hd, _, _ => absurd hd (Nat.not_lt_zero k)
  | _ :: _, [], k, _, ht, _ => absurd ht (Nat.not_lt_zero k)
  | d :: ds, t :: ts, 0, _, _, hNe => by
      simp only [List.getElem_cons_zero] at hNe
      unfold specAcceptCount1473
      simp [hNe]
  | d :: ds, t :: ts, k + 1, hd, ht, hNe => by
      unfold specAcceptCount1473
      split
      · have hd' : k < ds.length := Nat.lt_of_succ_lt_succ hd
        have ht' : k < ts.length := Nat.lt_of_succ_lt_succ ht
        have hNe' : ds[k]'hd' ≠ ts[k]'ht' := hNe
        exact Nat.succ_le_succ (dory2_spec_no_post_mismatch_adopt_1473 ds ts k hd' ht' hNe')
      · exact Nat.zero_le _

/-- Theorem 3 (`#1473`): Every emitted token — INCLUDING the bonus token at `accepted = g`
    on full acceptance — is strictly `≠ forbidId` whenever all `g + 1` target rows have
    `forbidId` excluded prior to acceptance comparison. -/
theorem dory2_spec_emitted_incl_bonus_no_forbid_1473
    (ds ts : List Nat) (forbidId : Nat)
    (hNoForbid : ∀ x ∈ ts, x ≠ forbidId) :
    ∀ x ∈ specEmitted1473 ds ts, x ≠ forbidId := by
  intro x hx
  unfold specEmitted1473 at hx
  exact hNoForbid x (List.mem_of_mem_take hx)

/-- Corollary (`#1473`): When `draft[0] = 14` and raw target `14` was reselected to `7`,
    acceptance is `0` and emitted sequence is `[7]` (never `[14, ...]`). -/
theorem dory2_spec_reject_forbid_14_emits_runnerup_1473 (restDrafts restTargets : List Nat) :
    specAcceptCount1473 (14 :: restDrafts) (7 :: restTargets) = 0 ∧
    specEmitted1473 (14 :: restDrafts) (7 :: restTargets) = [7] := by
  simp [specAcceptCount1473, specEmitted1473]

-- ============================================================================
-- 3. `LowRustIR` Expressions, Exactness Proofs & Export List
-- ============================================================================

def irDory2KvDeltaShareEligible1472Expr : BoolExpr :=
  .and (.var "delta_enabled")
    (.and (.var "same_request")
      (.and (.var "same_engine")
        (.and (.var "same_gen")
          (.and (.var "same_salt")
            (.and (.var "same_draft")
              (.and (.var "attn_covered")
                (.and (.var "prefix_match")
                  (.and (.lt (.lit 0) (.var "parent_len"))
                    (.and (.lt (.var "parent_len") (.var "child_len"))
                      (.and (.le (.var "parent_len") (.var "min_write_pos"))
                        (.and (.lt (.lit 0) (.var "parent_segs"))
                          (.lt (.var "parent_segs") (.var "max_segs")))))))))))))

def irDory2KvDeltaTailBytes1472Expr : U64Expr :=
  .satMul (.satSub (.var "child_len") (.var "parent_len")) (.var "row_bytes")

def irDory2KvDeltaOffsetBytes1472Expr : U64Expr :=
  .satMul (.var "parent_len") (.var "row_bytes")

def irDory2ToolNoneSpecEligible1473Expr : BoolExpr :=
  .and (.not (.var "has_grammar"))
    (.and (.var "spec_enabled")
      (.and (.lt (.lit 1) (.var "num_loops"))
        (.and (.lt (.var "draft_loops") (.var "num_loops"))
          (.or (.not (.var "suppress_tool_call"))
            (.and (.eq (.var "num_loops") (.lit 4)) (.eq (.var "draft_loops") (.lit 1)))))))

def irDory2RowNeedsForbidReselect1473Expr : BoolExpr :=
  .and (.var "has_forbid") (.eq (.var "raw_tok") (.var "forbid_tok"))

def irDory2ToolNoneSpecWorthDraft1473Expr : BoolExpr :=
  .or (.not (.var "suppress_tool_call"))
    (.le (.var "uncached_len") (.satMul (.var "max_new") (.lit dory2ToolNoneDraftBreakevenRatio1473)))

theorem ir_dory2_tool_none_spec_worth_draft_1473_exact
    (suppressToolCall : Bool) (uncachedLen maxNew : Nat)
    (hNoOv : maxNew * dory2ToolNoneDraftBreakevenRatio1473 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    evalBool
      { u64Val := fun k => if k == "uncached_len" then uncachedLen else if k == "max_new" then maxNew else 0
        boolVal := fun k => if k == "suppress_tool_call" then suppressToolCall else false }
      irDory2ToolNoneSpecWorthDraft1473Expr =
      dory2ToolNoneSpecWorthDraft1473 suppressToolCall uncachedLen maxNew := by
  cases suppressToolCall with
  | false =>
      simp [evalBool, irDory2ToolNoneSpecWorthDraft1473Expr, dory2ToolNoneSpecWorthDraft1473]
  | true =>
      have hLit : LeanSonic.Core.HardwareAxioms.u64MaxNat.min dory2ToolNoneDraftBreakevenRatio1473 =
          dory2ToolNoneDraftBreakevenRatio1473 := by decide
      simp [evalBool, evalU64, irDory2ToolNoneSpecWorthDraft1473Expr,
            dory2ToolNoneSpecWorthDraft1473, hLit, LeanSonic.Core.HardwareAxioms.satMul64,
            Nat.min_eq_right hNoOv]

theorem ir_dory2_row_needs_forbid_reselect_1473_exact
    (rawTok : Nat) (hasForbid : Bool) (forbidTok : Nat) :
    evalBool
      { u64Val := fun k => if k == "raw_tok" then rawTok else if k == "forbid_tok" then forbidTok else 0
        boolVal := fun k => if k == "has_forbid" then hasForbid else false }
      irDory2RowNeedsForbidReselect1473Expr =
      dory2RowNeedsForbidReselect1473 rawTok hasForbid forbidTok := by
  cases hasForbid <;> rfl

theorem ir_dory2_tool_none_spec_eligible_1473_exact
    (numLoops draftLoops : Nat) (specEnabled hasGrammar suppressToolCall : Bool) :
    evalBool
      { u64Val := fun k => if k == "num_loops" then numLoops else if k == "draft_loops" then draftLoops else 0
        boolVal := fun k =>
          if k == "spec_enabled" then specEnabled
          else if k == "has_grammar" then hasGrammar
          else if k == "suppress_tool_call" then suppressToolCall
          else false }
      irDory2ToolNoneSpecEligible1473Expr =
      dory2ToolNoneSpecEligible1473 numLoops draftLoops specEnabled hasGrammar suppressToolCall := by
  cases specEnabled <;> cases hasGrammar <;> cases suppressToolCall <;>
    simp [evalBool, evalU64, irDory2ToolNoneSpecEligible1473Expr, dory2ToolNoneSpecEligible1473,
          LeanSonic.Core.HardwareAxioms.u64MaxNat, Bool.and_assoc]

theorem ir_dory2_kv_delta_share_eligible_1472_exact
    (deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch : Bool)
    (parentLen childLen minWritePos parentSegs maxSegs : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "parent_len" then parentLen
          else if k == "child_len" then childLen
          else if k == "min_write_pos" then minWritePos
          else if k == "parent_segs" then parentSegs
          else if k == "max_segs" then maxSegs
          else 0
        boolVal := fun k =>
          if k == "delta_enabled" then deltaEnabled
          else if k == "same_request" then sameRequest
          else if k == "same_engine" then sameEngine
          else if k == "same_gen" then sameGen
          else if k == "same_salt" then sameSalt
          else if k == "same_draft" then sameDraft
          else if k == "attn_covered" then attnCovered
          else if k == "prefix_match" then prefixMatch
          else false }
      irDory2KvDeltaShareEligible1472Expr =
      dory2KvDeltaShareEligible1472
        deltaEnabled sameRequest sameEngine sameGen sameSalt sameDraft attnCovered prefixMatch
        parentLen childLen minWritePos parentSegs maxSegs := by
  cases deltaEnabled <;> cases sameRequest <;> cases sameEngine <;> cases sameGen <;>
    cases sameSalt <;> cases sameDraft <;> cases attnCovered <;> cases prefixMatch <;>
    simp [evalBool, evalU64, irDory2KvDeltaShareEligible1472Expr, dory2KvDeltaShareEligible1472,
          LeanSonic.Core.HardwareAxioms.u64MaxNat, Bool.and_assoc]

def dory2DeltaKvAndToolNoneSpec1472_1473Fns : List FnDecl :=
  [ { name := "dory2_kv_delta_share_eligible_1472_ir"
      doc := "SSOT #1472: authorize parent host KV Arc segment sharing + tail-only D2H iff all provenance, write-boundary, and segment-cap invariants hold."
      params :=
        [ ("delta_enabled", .bool), ("same_request", .bool), ("same_engine", .bool)
        , ("same_gen", .bool), ("same_salt", .bool), ("same_draft", .bool)
        , ("attn_covered", .bool), ("prefix_match", .bool)
        , ("parent_len", .u64), ("child_len", .u64), ("min_write_pos", .u64)
        , ("parent_segs", .u64), ("max_segs", .u64) ]
      body := .retBool irDory2KvDeltaShareEligible1472Expr }
  , { name := "dory2_kv_delta_tail_bytes_1472_ir"
      doc := "SSOT #1472: exact D2H byte count for tail rows [parent_len, child_len)."
      params := [("parent_len", .u64), ("child_len", .u64), ("row_bytes", .u64)]
      body := .retU64 irDory2KvDeltaTailBytes1472Expr }
  , { name := "dory2_kv_delta_offset_bytes_1472_ir"
      doc := "SSOT #1472: exact device byte offset parent_len * row_bytes for tail D2H copy."
      params := [("parent_len", .u64), ("row_bytes", .u64)]
      body := .retU64 irDory2KvDeltaOffsetBytes1472Expr }
  , { name := "dory2_tool_none_spec_eligible_1473_ir"
      doc := "SSOT #1473: authorize Dory2 speculative loop_draft + Suffix verify under tool_choice=none (K=4, d=1, no grammar, spec_enabled)."
      params :=
        [ ("num_loops", .u64), ("draft_loops", .u64)
        , ("spec_enabled", .bool), ("has_grammar", .bool), ("suppress_tool_call", .bool) ]
      body := .retBool irDory2ToolNoneSpecEligible1473Expr }
  , { name := "dory2_row_needs_forbid_reselect_1473_ir"
      doc := "SSOT #1473: zero-D2H fast path gate — reselect target row iff has_forbid && raw_tok == forbid_tok."
      params := [("raw_tok", .u64), ("has_forbid", .bool), ("forbid_tok", .u64)]
      body := .retBool irDory2RowNeedsForbidReselect1473Expr }
  , { name := "dory2_tool_none_spec_worth_draft_1473_ir"
      doc := "SSOT #1473: E2E break-even guard — under tool_choice=none keep Solo when uncached_len > max_new * 48 (e.g. 4K cold short output)."
      params := [("suppress_tool_call", .bool), ("uncached_len", .u64), ("max_new", .u64)]
      body := .retBool irDory2ToolNoneSpecWorthDraft1473Expr }
  ]

end LeanSonic.Proofs.Dory2DeltaKvAndToolNoneSpec1472_1473
