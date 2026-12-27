/-
  LeanSonic — Serving Tool-Call Parameter Gap Fail-Closed Hardening (`#1566`)
  Clean-room formalization of `jesdga95/basalt#4956` / `#4958` (MIT) audit findings:
    - Literal closing tags (`</atem:parameter>` / `</parameter>`) inside string values
      or stray non-whitespace text before/between/after parameter tags MUST fail closed
      instead of silently truncating arguments and emitting `finish_reason: "tool_calls"`.
    - Previously completed valid calls in the same tool-call block are preserved when a
      later invocation fails gap validation.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.ToolCallParamGap1566

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

/-- ASCII whitespace byte predicate (`' '`=32, `'\t'`=9, `'\r'`=13, `'\n'`=10). -/
def isAsciiWsByte1566 (b : Nat) : Bool :=
  decide (b = 32) || decide (b = 9) || decide (b = 13) || decide (b = 10)

/-- Fail-closed ATEM parameter gap predicate: valid iff zero non-ASCII-whitespace bytes occur
    before the first `<atem:parameter`, between consecutive parameters, or after the final
    `</atem:parameter>` up to `</atem:invoke>`. -/
def mgAtemParamGapWsOnly1566 (nonWsCount : Nat) : Bool :=
  decide (nonWsCount = 0)

/-- Fail-closed Qwen4 XML parameter gap predicate: valid iff zero non-ASCII-whitespace bytes
    occur in parameter gaps around `<parameter=...>...</parameter>` tags. -/
def servingXmlParamGapWsOnly1566 (nonWsCount : Nat) : Bool :=
  decide (nonWsCount = 0)

/-- Abstract block parser folding invocation validity flags: stops at the first malformed
    invocation while preserving all previously completed valid invocations. -/
def parseBlockPrefix1566 : List Bool → Nat
  | [] => 0
  | true :: rest => 1 + parseBlockPrefix1566 rest
  | false :: _ => 0

def irIsAsciiWsByte1566Expr : BoolExpr :=
  .or
    (.or
      (.or (.eq (.var "b") (.lit 32)) (.eq (.var "b") (.lit 9)))
      (.eq (.var "b") (.lit 13)))
    (.eq (.var "b") (.lit 10))

def irMgAtemParamGapWsOnly1566Expr : BoolExpr :=
  .eq (.var "non_ws_count") (.lit 0)

def irServingXmlParamGapWsOnly1566Expr : BoolExpr :=
  .eq (.var "non_ws_count") (.lit 0)

def irIsAsciiWsByte1566Fn : FnDecl :=
  { name := "is_ascii_ws_byte_1566_ir"
    doc := "SSOT #1566: true iff byte `b` is ASCII whitespace (space 32, tab 9, CR 13, LF 10)."
    params := [("b", .u64)]
    body := .retBool irIsAsciiWsByte1566Expr }

def irMgAtemParamGapWsOnly1566Fn : FnDecl :=
  { name := "mg_atem_param_gap_ws_only_1566_ir"
    doc := "SSOT #1566: fail-closed ATEM parameter gap check; accepts iff non_ws_count == 0."
    params := [("non_ws_count", .u64)]
    body := .retBool irMgAtemParamGapWsOnly1566Expr }

def irServingXmlParamGapWsOnly1566Fn : FnDecl :=
  { name := "serving_xml_param_gap_ws_only_1566_ir"
    doc := "SSOT #1566: fail-closed Qwen4 XML parameter gap check; accepts iff non_ws_count == 0."
    params := [("non_ws_count", .u64)]
    body := .retBool irServingXmlParamGapWsOnly1566Expr }

theorem mg_atem_param_gap_ws_only_iff_zero_1566 (nonWsCount : Nat) :
    mgAtemParamGapWsOnly1566 nonWsCount = true ↔ nonWsCount = 0 := by
  simp [mgAtemParamGapWsOnly1566]

theorem serving_xml_param_gap_ws_only_iff_zero_1566 (nonWsCount : Nat) :
    servingXmlParamGapWsOnly1566 nonWsCount = true ↔ nonWsCount = 0 := by
  simp [servingXmlParamGapWsOnly1566]

theorem mg_atem_stray_text_or_literal_close_tag_rejected_1566 (nonWsCount : Nat)
    (hPos : 0 < nonWsCount) :
    mgAtemParamGapWsOnly1566 nonWsCount = false ∧
    servingXmlParamGapWsOnly1566 nonWsCount = false := by
  have hNe : nonWsCount ≠ 0 := Nat.ne_of_gt hPos
  simp [mgAtemParamGapWsOnly1566, servingXmlParamGapWsOnly1566, hNe]

theorem parse_block_preserves_valid_prefix_and_stops_on_malformed_1566
    (validCount : Nat) (tail : List Bool) :
    parseBlockPrefix1566 (List.replicate validCount true ++ (false :: tail)) = validCount := by
  induction validCount with
  | zero => simp [parseBlockPrefix1566]
  | succ n ih =>
      simp [List.replicate_succ, parseBlockPrefix1566, ih]
      omega

theorem ir_is_ascii_ws_byte_equiv_1566 (env : Env) :
    evalBool env irIsAsciiWsByte1566Expr = isAsciiWsByte1566 (env.u64Val "b") := by
  simp [evalBool, evalU64, irIsAsciiWsByte1566Expr, isAsciiWsByte1566,
    Nat.min_eq_right (by decide : 32 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 9 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 13 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 10 ≤ u64MaxNat)]

theorem ir_mg_atem_param_gap_ws_only_equiv_1566 (env : Env) :
    evalBool env irMgAtemParamGapWsOnly1566Expr =
      mgAtemParamGapWsOnly1566 (env.u64Val "non_ws_count") := by
  simp [evalBool, evalU64, irMgAtemParamGapWsOnly1566Expr, mgAtemParamGapWsOnly1566,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

theorem ir_serving_xml_param_gap_ws_only_equiv_1566 (env : Env) :
    evalBool env irServingXmlParamGapWsOnly1566Expr =
      servingXmlParamGapWsOnly1566 (env.u64Val "non_ws_count") := by
  simp [evalBool, evalU64, irServingXmlParamGapWsOnly1566Expr, servingXmlParamGapWsOnly1566,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

def toolCallParamGap1566Fns : List FnDecl :=
  [ irIsAsciiWsByte1566Fn
  , irMgAtemParamGapWsOnly1566Fn
  , irServingXmlParamGapWsOnly1566Fn
  ]

end LeanSonic.Proofs.ToolCallParamGap1566
