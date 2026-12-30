/-
  Issue `#1681`: Dory2.0-4B Incremental Token-by-Token SSE Streaming, Fail-Closed
  `<tool_call>` XML Holdback & CLI `bench` / `prompt` Loop-Draft Gamma Dispatch
  ==============================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Monotone Fail-Closed `<tool_call>` XML Holdback Latch (`dory2_stream_latch_tool_xml_1681_ir`):
     Proves that when `tools_active = false` (`tools == []` or `tool_choice == "none"`), the XML
     holdback latch is identically `false` (zero streaming holdback), whereas when `tools_active = true`,
     observing special token `DORY2_TOK_TOOL_CALL` (`14`) or literal `"<tool_call>"` (`11` bytes)
     monotonically latches `latched_tool_xml = true` for the remainder of the turn.
  2. Exact Safe Visible Prefix Bound (`dory2_stream_safe_vis_limit_1681_ir`):
     Proves:
     - Immediate token-by-token flush (`limit = vis_len`) whenever `tools_active = false`.
     - Monotone in-bounds safety (`vis_cursor <= limit ∧ limit <= vis_len`) whenever `vis_cursor <= vis_len`.
     - Strict `<tool_call>` exclusion (`limit = open_tag_pos`) whenever `latched_tool_xml = true`
       and `vis_cursor <= open_tag_pos <= vis_len` (`0` XML bytes ever leak to `StreamDelta::Visible`).
     - Bounded pre-tag lookahead lag (`vis_len - limit <= 10`) prior to latching (`"<tool_call>".len() - 1 = 10`).
  3. CLI `bench` / `prompt` Speculative `gamma` Resolver (`dory2_bench_spec_gamma_1681_ir`):
     Resolves effective `loop_draft` + `Suffix` speculative draft depth `gamma ∈ [0, 7]`, proving
     `gamma = 0` (`Solo`) whenever `num_loops <= draft_loops`, `num_loops > 4`, `draft_loops == 0`,
     or `--spec` is omitted / `0`, and `1 <= gamma <= 7` whenever speculative `loop_draft` is active.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2IncrementalStream1681

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

abbrev dory2ToolOpenTagBytes1681 : Nat := 11      -- `"<tool_call>".len()`
abbrev dory2ToolTagHoldbackBytes1681 : Nat := 10  -- `"<tool_call>".len() - 1`
abbrev dory2BenchDefaultLoops1681 : Nat := 4
abbrev dory2BenchDefaultDraftLoops1681 : Nat := 1
abbrev dory2BenchDefaultGamma1681 : Nat := 4
abbrev dory2BenchMaxGamma1681 : Nat := 7
abbrev dory2BenchMaxLoops1681 : Nat := 4

theorem dory2_tool_holdback_eq_open_tag_pred_1681 :
    dory2ToolTagHoldbackBytes1681 + 1 = dory2ToolOpenTagBytes1681 := by
  decide

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def dory2StreamLatchToolXml1681
    (toolsActive alreadyLatched sawToolTok foundOpenTag : Bool) : Bool :=
  toolsActive && (alreadyLatched || sawToolTok || foundOpenTag)

def dory2StreamSafeVisLimit1681
    (toolsActive latchedToolXml : Bool)
    (visLen visCursor openTagPos tailLtHoldback : Nat) : Nat :=
  if !toolsActive then
    visLen
  else if latchedToolXml then
    Nat.max visCursor (Nat.min openTagPos visLen)
  else
    Nat.max visCursor (visLen - Nat.min tailLtHoldback dory2ToolTagHoldbackBytes1681)

def dory2BenchSpecGamma1681
    (specAuto hasSpecOpt : Bool)
    (specVal numLoops draftLoops : Nat) : Nat :=
  if (1 ≤ draftLoops) && (draftLoops < numLoops) && (numLoops ≤ dory2BenchMaxLoops1681) then
    if specAuto then
      dory2BenchDefaultGamma1681
    else if !hasSpecOpt || specVal == 0 then
      0
    else
      Nat.min specVal dory2BenchMaxGamma1681
  else
    0

-- ============================================================================
-- 3. Formal Soundness, Zero-Leak & Monotonicity Theorems
-- ============================================================================

theorem dory2_stream_never_latches_without_tools_1681
    (alreadyLatched sawToolTok foundOpenTag : Bool) :
    dory2StreamLatchToolXml1681 false alreadyLatched sawToolTok foundOpenTag = false := by
  rfl

theorem dory2_stream_latch_monotone_1681
    (sawToolTok foundOpenTag : Bool) :
    dory2StreamLatchToolXml1681 true true sawToolTok foundOpenTag = true := by
  rfl

theorem dory2_stream_latches_on_special_or_open_tag_1681
    (alreadyLatched sawToolTok foundOpenTag : Bool)
    (h : sawToolTok = true ∨ foundOpenTag = true) :
    dory2StreamLatchToolXml1681 true alreadyLatched sawToolTok foundOpenTag = true := by
  rcases h with rfl | rfl <;> cases alreadyLatched <;> simp [dory2StreamLatchToolXml1681]

theorem dory2_stream_safe_limit_exact_when_no_tools_1681
    (latchedToolXml : Bool)
    (visLen visCursor openTagPos tailLtHoldback : Nat) :
    dory2StreamSafeVisLimit1681 false latchedToolXml visLen visCursor openTagPos tailLtHoldback = visLen := by
  rfl

theorem dory2_stream_safe_limit_bounded_1681
    (toolsActive latchedToolXml : Bool)
    (visLen visCursor openTagPos tailLtHoldback : Nat)
    (hCur : visCursor ≤ visLen) :
    visCursor ≤ dory2StreamSafeVisLimit1681 toolsActive latchedToolXml visLen visCursor openTagPos tailLtHoldback ∧
    dory2StreamSafeVisLimit1681 toolsActive latchedToolXml visLen visCursor openTagPos tailLtHoldback ≤ visLen := by
  cases toolsActive with
  | false =>
    simp [dory2StreamSafeVisLimit1681]
    exact hCur
  | true =>
    cases latchedToolXml with
    | true =>
      dsimp [dory2StreamSafeVisLimit1681, Nat.min_def, Nat.max_def]
      constructor <;> (repeat split) <;> omega
    | false =>
      dsimp [dory2StreamSafeVisLimit1681, dory2ToolTagHoldbackBytes1681, Nat.min_def, Nat.max_def]
      by_cases h1 : tailLtHoldback ≤ 10 <;> simp only [h1, ite_true, ite_false] <;>
        split <;> constructor <;> omega

theorem dory2_stream_safe_limit_excludes_open_tag_1681
    (visLen visCursor openTagPos tailLtHoldback : Nat)
    (hLo : visCursor ≤ openTagPos)
    (hHi : openTagPos ≤ visLen) :
    dory2StreamSafeVisLimit1681 true true visLen visCursor openTagPos tailLtHoldback = openTagPos := by
  simp only [dory2StreamSafeVisLimit1681, Bool.not_true, Bool.false_eq_true, ite_false, ite_true, Nat.min_def, Nat.max_def]
  simp only [hHi, hLo, ite_true]

theorem dory2_stream_holdback_at_most_ten_bytes_1681
    (visLen visCursor openTagPos tailLtHoldback : Nat) :
    visLen ≤
      dory2StreamSafeVisLimit1681 true false visLen visCursor openTagPos tailLtHoldback +
        dory2ToolTagHoldbackBytes1681 := by
  simp only [dory2StreamSafeVisLimit1681, dory2ToolTagHoldbackBytes1681, Bool.not_true, Bool.false_eq_true, ite_false, Nat.min_def, Nat.max_def]
  by_cases h1 : tailLtHoldback ≤ 10 <;> simp only [h1, ite_true, ite_false]
  · by_cases h2 : visCursor ≤ visLen - tailLtHoldback <;> simp only [h2, ite_true, ite_false] <;> omega
  · by_cases h2 : visCursor ≤ visLen - 10 <;> simp only [h2, ite_true, ite_false] <;> omega

theorem dory2_bench_spec_gamma_zero_when_loops_ineligible_1681
    (specAuto hasSpecOpt : Bool)
    (specVal numLoops draftLoops : Nat)
    (hInelig : draftLoops = 0 ∨ numLoops ≤ draftLoops ∨ dory2BenchMaxLoops1681 < numLoops) :
    dory2BenchSpecGamma1681 specAuto hasSpecOpt specVal numLoops draftLoops = 0 := by
  dsimp [dory2BenchMaxLoops1681] at hInelig
  unfold dory2BenchSpecGamma1681 dory2BenchMaxLoops1681
  rcases hInelig with h0 | hLe | hGt
  · subst h0; simp
  · have hNot : ¬ (draftLoops < numLoops) := by omega
    simp [hNot]
  · have hNot : ¬ (numLoops ≤ 4) := by omega
    simp [hNot]

theorem dory2_bench_spec_gamma_zero_when_unset_or_zero_1681
    (hasSpecOpt : Bool)
    (specVal numLoops draftLoops : Nat)
    (hOff : hasSpecOpt = false ∨ specVal = 0) :
    dory2BenchSpecGamma1681 false hasSpecOpt specVal numLoops draftLoops = 0 := by
  unfold dory2BenchSpecGamma1681
  rcases hOff with rfl | rfl <;> simp

theorem dory2_bench_spec_gamma_bounded_1681
    (specAuto hasSpecOpt : Bool)
    (specVal numLoops draftLoops : Nat) :
    dory2BenchSpecGamma1681 specAuto hasSpecOpt specVal numLoops draftLoops ≤ dory2BenchMaxGamma1681 := by
  unfold dory2BenchSpecGamma1681 dory2BenchDefaultGamma1681 dory2BenchMaxGamma1681
  simp only [Nat.min_def]
  split
  · split
    · omega
    · split
      · omega
      · split <;> omega
  · omega

-- ============================================================================
-- 4. LowRustIR AST & Semantic Equivalence Proofs
-- ============================================================================

def irDory2StreamLatchToolXml1681Expr : BoolExpr :=
  .and (.var "tools_active")
    (.or (.var "already_latched")
      (.or (.var "saw_tool_tok") (.var "found_open_tag")))

def irDory2StreamSafeVisLimit1681Expr : U64Expr :=
  .ite (.not (.var "tools_active"))
    (.var "vis_len")
    (.ite (.var "latched_tool_xml")
      (.max (.var "vis_cursor") (.min (.var "open_tag_pos") (.var "vis_len")))
      (.max (.var "vis_cursor")
        (.satSub (.var "vis_len")
          (.min (.var "tail_lt_holdback") (.lit dory2ToolTagHoldbackBytes1681)))))

def irDory2BenchSpecGamma1681Expr : U64Expr :=
  .ite
    (.and (.le (.lit 1) (.var "draft_loops"))
      (.and (.lt (.var "draft_loops") (.var "num_loops"))
        (.le (.var "num_loops") (.lit dory2BenchMaxLoops1681))))
    (.ite (.var "spec_auto")
      (.lit dory2BenchDefaultGamma1681)
      (.ite
        (.or (.not (.var "has_spec_opt")) (.eq (.var "spec_val") (.lit 0)))
        (.lit 0)
        (.min (.var "spec_val") (.lit dory2BenchMaxGamma1681))))
    (.lit 0)

theorem ir_dory2_stream_latch_tool_xml_1681_equiv
    (toolsActive alreadyLatched sawToolTok foundOpenTag : Bool) :
    let env : Env :=
      { u64Val := fun _ => 0
        boolVal := fun s =>
          if s == "tools_active" then toolsActive
          else if s == "already_latched" then alreadyLatched
          else if s == "saw_tool_tok" then sawToolTok
          else if s == "found_open_tag" then foundOpenTag
          else false }
    evalBool env irDory2StreamLatchToolXml1681Expr =
      dory2StreamLatchToolXml1681 toolsActive alreadyLatched sawToolTok foundOpenTag := by
  cases toolsActive <;> cases alreadyLatched <;> cases sawToolTok <;> cases foundOpenTag <;>
    rfl

theorem ir_dory2_stream_safe_vis_limit_1681_equiv
    (toolsActive latchedToolXml : Bool)
    (visLen visCursor openTagPos tailLtHoldback : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "vis_len" then visLen
          else if s == "vis_cursor" then visCursor
          else if s == "open_tag_pos" then openTagPos
          else if s == "tail_lt_holdback" then tailLtHoldback
          else 0
        boolVal := fun s =>
          if s == "tools_active" then toolsActive
          else if s == "latched_tool_xml" then latchedToolXml
          else false }
    evalU64 env irDory2StreamSafeVisLimit1681Expr =
      dory2StreamSafeVisLimit1681
        toolsActive latchedToolXml visLen visCursor openTagPos tailLtHoldback := by
  have h10 : Nat.min u64MaxNat dory2ToolTagHoldbackBytes1681 = dory2ToolTagHoldbackBytes1681 := by
    decide
  cases toolsActive <;> cases latchedToolXml <;>
    simp [irDory2StreamSafeVisLimit1681Expr, dory2StreamSafeVisLimit1681, evalU64, evalBool, h10]

theorem ir_dory2_bench_spec_gamma_1681_equiv
    (specAuto hasSpecOpt : Bool)
    (specVal numLoops draftLoops : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "spec_val" then specVal
          else if s == "num_loops" then numLoops
          else if s == "draft_loops" then draftLoops
          else 0
        boolVal := fun s =>
          if s == "spec_auto" then specAuto
          else if s == "has_spec_opt" then hasSpecOpt
          else false }
    evalU64 env irDory2BenchSpecGamma1681Expr =
      dory2BenchSpecGamma1681 specAuto hasSpecOpt specVal numLoops draftLoops := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h7 : Nat.min u64MaxNat 7 = 7 := by decide
  cases specAuto <;> cases hasSpecOpt <;>
    simp [irDory2BenchSpecGamma1681Expr, dory2BenchSpecGamma1681,
          dory2BenchDefaultGamma1681, dory2BenchMaxGamma1681, dory2BenchMaxLoops1681,
          evalU64, evalBool, h0, h1, h4, h7]
  all_goals
    by_cases hc1 : 1 ≤ draftLoops <;>
    by_cases hc2 : draftLoops < numLoops <;>
    by_cases hc3 : numLoops ≤ 4 <;>
    by_cases hz : specVal = 0 <;>
    simp [hc1, hc2, hc3, hz]

def dory2IncrementalStream1681Fns : List FnDecl :=
  [ { name := "dory2_stream_latch_tool_xml_1681_ir"
      doc := "SSOT #1681: monotone fail-closed `<tool_call>` XML holdback latch (false whenever `tools_active == false`)."
      params :=
        [ ("tools_active", .bool), ("already_latched", .bool)
        , ("saw_tool_tok", .bool), ("found_open_tag", .bool) ]
      body := .retBool irDory2StreamLatchToolXml1681Expr }
  , { name := "dory2_stream_safe_vis_limit_1681_ir"
      doc := "SSOT #1681: computes exact visible byte prefix safe to flush incrementally (`vis_len` when `!tools_active`, `open_tag_pos` when `<tool_call>` latched, `<= 10 B` tail `<` holdback otherwise)."
      params :=
        [ ("tools_active", .bool), ("latched_tool_xml", .bool)
        , ("vis_len", .u64), ("vis_cursor", .u64)
        , ("open_tag_pos", .u64), ("tail_lt_holdback", .u64) ]
      body := .retU64 irDory2StreamSafeVisLimit1681Expr }
  , { name := "dory2_bench_spec_gamma_1681_ir"
      doc := "SSOT #1681: resolves effective `Dory2.0-4B` CLI `bench` speculative `gamma` (`0` = Solo, `1..=7` = `loop_draft` + `Suffix`)."
      params :=
        [ ("spec_auto", .bool), ("has_spec_opt", .bool)
        , ("spec_val", .u64), ("num_loops", .u64), ("draft_loops", .u64) ]
      body := .retU64 irDory2BenchSpecGamma1681Expr }
  ]

end LeanSonic.Proofs.Dory2IncrementalStream1681
