/-
  Issues `#1717`, `#1718`, and `#1721`:
  Self-SSOT % Audit #34, Grammar/JSON Finite-Float Hardening & ScriptGuard Split-UTF-8 Soundness
  ===============================================================================================
  Clean-room Lean 4 SSOT constants, `LowRustIR` decision/automaton functions, and machine-checked
  soundness proofs (`0 sorry`, `0` custom axioms):
    1. Issue `#1717` (Self-SSOT % Audit #34):
       - Shared CUDA header registry & preprocessor buffer capacity constants (`common_cuda.rs`),
       - Unified feature-enable / Blackwell `sm_120` block-scale preprocessor SSOT constants
         (`leansonic_verified.cuh` -> `cert_head_common.cuh` & shared drafter/KV wrappers),
       - Shared `blocks/` checkpoint magic / weight-prefix constants (`mtp_host.rs`,
         `dspark_host.rs`, `dense_quant_block.rs`),
       - `LowRustIR` predicates for `grammar.rs` JSON escape/unescaped-string bytes,
         `serving/mod.rs` RFC 8259 number lexing, and `serving/channel_dialects.rs` Tekken
         channel transitions.
    2. Issue `#1718` (`SharedGrammarVocab` Special-Token Exclusion & Finite JSON Float Guard):
       - `grammar_token_admissible_1718_ir(is_special, is_eos, byte_len)` with fail-closed proof
         that any special or EOS token is unconditionally excluded (`false`),
       - `json_float_admissible_1718_ir(is_finite, allow_non_finite)` with RFC 8259 proof that
         non-finite (`Inf` / `-Inf` / `NaN`, e.g. `1e400`) floats are rejected when
         `allow_non_finite = false`.
    3. Issue `#1721` (`ScriptGuard` Strict-Mode Split-UTF-8 Accumulation & Re-Judgment):
       - RFC 3629 UTF-8 lead expected length (`utf8_lead_expected_len_1721_ir`), continuation
         byte predicate (`utf8_is_cont_byte_1721_ir`), exact overlong/surrogate/range-checked
         continuation step (`utf8_valid_cont_step_1721_ir`), and step admissibility guard
         (`script_guard_utf8_step_allow_1721_ir`),
       - Partition-invariance & non-bypass theorems proving that for every valid 3-byte UTF-8
         scalar `(b0, b1, b2)` (including `"汉"` `[0xE6, 0xB1, 0x89]` and `"漢"`
         `[0xE6, 0xBC, 0xA2]`):
           * when `maskActive = true` and `charAllowed = false`, ALL byte partitions (`[3]`,
             `[1, 2]`, `[2, 1]`, `[1, 1, 1]`) reject completion (`= false`), and
           * when `charAllowed = true` or `maskActive = false` (code span), ALL byte partitions
             admit completion (`= true`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.HardeningAndSsot34_1717_1718_1721

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1717`, `#1718`, `#1721`)
-- ============================================================================

abbrev sharedCudaHeaderCount1717 : Nat := 31
abbrev inlineCudaExtraCapBytes1717 : Nat := 32768
abbrev lsSsotFeatureEnable1717 : Nat := 1
abbrev lsSsotSm120BlockscaleOn1717 : Nat := 1
abbrev lsSsotSm120BlockscaleOff1717 : Nat := 0
abbrev utf8PendingMaxBytes1721 : Nat := 3

abbrev q38MtpWeightPrefix1717 : String := "language_model.mtp"
abbrev dsparkMarkovFusedWeight1717 : String := "markov_head.rnn_proj.weight"
abbrev q4DenseQuantCacheMagic1717 : String := "LSQ4DQC2"

theorem audit34_constants_invariants_1717 :
    sharedCudaHeaderCount1717 = 31 ∧
    inlineCudaExtraCapBytes1717 = 32768 ∧
    lsSsotFeatureEnable1717 = 1 ∧
    lsSsotSm120BlockscaleOn1717 = 1 ∧
    lsSsotSm120BlockscaleOff1717 = 0 ∧
    utf8PendingMaxBytes1721 = 3 ∧
    q4DenseQuantCacheMagic1717.length = 8 := by
  decide

-- ============================================================================
-- 2. Issue `#1718`: Grammar Special-Token Exclusion & Finite JSON Float Guards
-- ============================================================================

def irGrammarTokenAdmissible1718Expr : BoolExpr :=
  .and (.not (.var "is_special"))
       (.and (.not (.var "is_eos"))
             (.lt (.lit 0) (.var "byte_len")))

def irGrammarTokenAdmissible1718Fn : FnDecl :=
  { name := "grammar_token_admissible_1718_ir"
    doc := "SSOT #1718: admits a token into SharedGrammarVocab byte buckets iff !is_special && !is_eos && byte_len > 0."
    params := [("is_special", .bool), ("is_eos", .bool), ("byte_len", .u64)]
    body := .retBool irGrammarTokenAdmissible1718Expr }

def irJsonFloatAdmissible1718Expr : BoolExpr :=
  .or (.var "is_finite") (.var "allow_non_finite")

def irJsonFloatAdmissible1718Fn : FnDecl :=
  { name := "json_float_admissible_1718_ir"
    doc := "SSOT #1718: RFC 8259 JSON float admissibility guard rejecting Inf/-Inf/NaN when allow_non_finite is false."
    params := [("is_finite", .bool), ("allow_non_finite", .bool)]
    body := .retBool irJsonFloatAdmissible1718Expr }

theorem grammar_special_or_eos_always_excluded_1718 (env : Env) :
    ((env.boolVal "is_special" = true ∨ env.boolVal "is_eos" = true) →
      evalBool env irGrammarTokenAdmissible1718Expr = false) ∧
    ((env.boolVal "is_special" = false ∧ env.boolVal "is_eos" = false ∧
      0 < env.u64Val "byte_len") →
      evalBool env irGrammarTokenAdmissible1718Expr = true) := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  constructor
  · intro hSpec
    rcases hSpec with hSp | hEos
    · simp [irGrammarTokenAdmissible1718Expr, evalBool, hSp]
    · simp [irGrammarTokenAdmissible1718Expr, evalBool, hEos]
  · rintro ⟨hSp, hEos, hPos⟩
    simp [irGrammarTokenAdmissible1718Expr, evalBool, evalU64, h0, hSp, hEos, hPos]

theorem json_rfc8259_rejects_non_finite_1718 (env : Env)
    (hStrict : env.boolVal "allow_non_finite" = false) :
    evalBool env irJsonFloatAdmissible1718Expr = env.boolVal "is_finite" := by
  simp [irJsonFloatAdmissible1718Expr, evalBool, hStrict]

-- ============================================================================
-- 3. Issue `#1721`: RFC 3629 Split-UTF-8 Automaton & Non-Bypass Proofs
-- ============================================================================

def irUtf8LeadExpectedLen1721Expr : U64Expr :=
  .ite (.le (.var "b0") (.lit 0x7F)) (.lit 1)
    (.ite (.and (.le (.lit 0xC2) (.var "b0")) (.le (.var "b0") (.lit 0xDF))) (.lit 2)
      (.ite (.and (.le (.lit 0xE0) (.var "b0")) (.le (.var "b0") (.lit 0xEF))) (.lit 3)
        (.ite (.and (.le (.lit 0xF0) (.var "b0")) (.le (.var "b0") (.lit 0xF4))) (.lit 4)
          (.lit 0))))

def irUtf8LeadExpectedLen1721Fn : FnDecl :=
  { name := "utf8_lead_expected_len_1721_ir"
    doc := "SSOT #1721: RFC 3629 UTF-8 lead byte expected scalar byte length (1..=4, or 0 if invalid starter)."
    params := [("b0", .u64)]
    body := .retU64 irUtf8LeadExpectedLen1721Expr }

def irUtf8IsContByte1721Expr : BoolExpr :=
  .and (.le (.lit 0x80) (.var "b")) (.le (.var "b") (.lit 0xBF))

def irUtf8IsContByte1721Fn : FnDecl :=
  { name := "utf8_is_cont_byte_1721_ir"
    doc := "SSOT #1721: true iff byte b lies in the RFC 3629 continuation range 0x80..=0xBF."
    params := [("b", .u64)]
    body := .retBool irUtf8IsContByte1721Expr }

def irUtf8ValidContStep1721Expr : BoolExpr :=
  .letU64 "exp_len" irUtf8LeadExpectedLen1721Expr
    (.and (.and (.le (.lit 0x80) (.var "next_b")) (.le (.var "next_b") (.lit 0xBF)))
      (.and (.and (.le (.lit 1) (.var "cur_len")) (.lt (.var "cur_len") (.var "exp_len")))
        (.ite (.eq (.var "cur_len") (.lit 1))
          (.and (.or (.not (.eq (.var "b0") (.lit 0xE0))) (.le (.lit 0xA0) (.var "next_b")))
            (.and (.or (.not (.eq (.var "b0") (.lit 0xED))) (.le (.var "next_b") (.lit 0x9F)))
              (.and (.or (.not (.eq (.var "b0") (.lit 0xF0))) (.le (.lit 0x90) (.var "next_b")))
                    (.or (.not (.eq (.var "b0") (.lit 0xF4))) (.le (.var "next_b") (.lit 0x8F))))))
          (.lit true))))

def irUtf8ValidContStep1721Fn : FnDecl :=
  { name := "utf8_valid_cont_step_1721_ir"
    doc := "SSOT #1721: RFC 3629 continuation step validator (enforcing non-overlong E0/F0, non-surrogate ED, and <=10FFFF F4 bounds)."
    params := [("b0", .u64), ("cur_len", .u64), ("next_b", .u64)]
    body := .retBool irUtf8ValidContStep1721Expr }

def irScriptGuardUtf8StepAllow1721Expr : BoolExpr :=
  .or (.not (.var "mask_active"))
      (.and (.var "prefix_valid")
            (.or (.not (.var "char_completed")) (.var "char_allowed")))

def irScriptGuardUtf8StepAllow1721Fn : FnDecl :=
  { name := "script_guard_utf8_step_allow_1721_ir"
    doc := "SSOT #1721: ScriptGuard streaming UTF-8 token step decision (holds valid incomplete prefixes and enforces char_allowed at completion)."
    params := [("mask_active", .bool), ("char_completed", .bool), ("char_allowed", .bool), ("prefix_valid", .bool)]
    body := .retBool irScriptGuardUtf8StepAllow1721Expr }

/-- Pure Lean specification matching `utf8_lead_expected_len_1721_ir`. -/
def utf8LeadExpectedLenSpec1721 (b0 : Nat) : Nat :=
  if b0 ≤ 0x7F then 1
  else if 0xC2 ≤ b0 ∧ b0 ≤ 0xDF then 2
  else if 0xE0 ≤ b0 ∧ b0 ≤ 0xEF then 3
  else if 0xF0 ≤ b0 ∧ b0 ≤ 0xF4 then 4
  else 0

/-- Pure Lean specification matching `utf8_valid_cont_step_1721_ir`. -/
def utf8ValidContStepSpec1721 (b0 curLen nextB : Nat) : Bool :=
  let expLen := utf8LeadExpectedLenSpec1721 b0
  decide (0x80 ≤ nextB ∧ nextB ≤ 0xBF) &&
  decide (1 ≤ curLen ∧ curLen < expLen) &&
  (if curLen = 1 then
     decide (b0 ≠ 0xE0 ∨ 0xA0 ≤ nextB) &&
     decide (b0 ≠ 0xED ∨ nextB ≤ 0x9F) &&
     decide (b0 ≠ 0xF0 ∨ 0x90 ≤ nextB) &&
     decide (b0 ≠ 0xF4 ∨ nextB ≤ 0x8F)
   else true)

/-- Valid RFC 3629 3-byte UTF-8 sequence `(b0, b1, b2)`. -/
def validUtf8Seq3_1721 (b0 b1 b2 : Nat) : Bool :=
  decide (utf8LeadExpectedLenSpec1721 b0 = 3) &&
  utf8ValidContStepSpec1721 b0 1 b1 &&
  utf8ValidContStepSpec1721 b0 2 b2

/-- Step-level decision matching `irScriptGuardUtf8StepAllow1721Expr`. -/
def stepAllowSpec1721 (maskActive charCompleted charAllowed prefixValid : Bool) : Bool :=
  (!maskActive) || (prefixValid && ((!charCompleted) || charAllowed))

/-- 1-token `[b0, b1, b2]` admission under active `ScriptGuard`. -/
def admit3Byte1Tok1721 (maskActive charAllowed : Bool) (b0 b1 b2 : Nat) : Bool :=
  let p1 := decide (utf8LeadExpectedLenSpec1721 b0 = 3)
  let p2 := p1 && utf8ValidContStepSpec1721 b0 1 b1
  let p3 := p2 && utf8ValidContStepSpec1721 b0 2 b2
  stepAllowSpec1721 maskActive true charAllowed p3

/-- 2-token `1 + 2` (`[b0]`, `[b1, b2]`) admission under active `ScriptGuard`. -/
def admit3Byte1Plus2_1721 (maskActive charAllowed : Bool) (b0 b1 b2 : Nat) : Bool :=
  let p1 := decide (utf8LeadExpectedLenSpec1721 b0 = 3)
  let s1 := stepAllowSpec1721 maskActive false true p1
  let p2 := p1 && utf8ValidContStepSpec1721 b0 1 b1 && utf8ValidContStepSpec1721 b0 2 b2
  let s2 := stepAllowSpec1721 maskActive true charAllowed p2
  s1 && s2

/-- 2-token `2 + 1` (`[b0, b1]`, `[b2]`) admission under active `ScriptGuard`. -/
def admit3Byte2Plus1_1721 (maskActive charAllowed : Bool) (b0 b1 b2 : Nat) : Bool :=
  let p12 := decide (utf8LeadExpectedLenSpec1721 b0 = 3) && utf8ValidContStepSpec1721 b0 1 b1
  let s1 := stepAllowSpec1721 maskActive false true p12
  let p3 := p12 && utf8ValidContStepSpec1721 b0 2 b2
  let s2 := stepAllowSpec1721 maskActive true charAllowed p3
  s1 && s2

/-- 3-token `1 + 1 + 1` (`[b0]`, `[b1]`, `[b2]`) admission under active `ScriptGuard`. -/
def admit3Byte1Plus1Plus1_1721 (maskActive charAllowed : Bool) (b0 b1 b2 : Nat) : Bool :=
  let p1 := decide (utf8LeadExpectedLenSpec1721 b0 = 3)
  let s1 := stepAllowSpec1721 maskActive false true p1
  let p2 := p1 && utf8ValidContStepSpec1721 b0 1 b1
  let s2 := stepAllowSpec1721 maskActive false true p2
  let p3 := p2 && utf8ValidContStepSpec1721 b0 2 b2
  let s3 := stepAllowSpec1721 maskActive true charAllowed p3
  s1 && s2 && s3

theorem script_guard_utf8_step_allow_ir_equiv_1721 (env : Env) :
    evalBool env irScriptGuardUtf8StepAllow1721Expr =
      stepAllowSpec1721
        (env.boolVal "mask_active")
        (env.boolVal "char_completed")
        (env.boolVal "char_allowed")
        (env.boolVal "prefix_valid") := by
  simp [irScriptGuardUtf8StepAllow1721Expr, stepAllowSpec1721, evalBool]

theorem split_utf8_3byte_forbidden_rejected_all_partitions_1721 (b0 b1 b2 : Nat) :
    admit3Byte1Tok1721 true false b0 b1 b2 = false ∧
    admit3Byte1Plus2_1721 true false b0 b1 b2 = false ∧
    admit3Byte2Plus1_1721 true false b0 b1 b2 = false ∧
    admit3Byte1Plus1Plus1_1721 true false b0 b1 b2 = false := by
  simp [admit3Byte1Tok1721, admit3Byte1Plus2_1721, admit3Byte2Plus1_1721,
    admit3Byte1Plus1Plus1_1721, stepAllowSpec1721]

theorem split_utf8_3byte_allowed_or_code_partition_invariant_1721
    (maskActive charAllowed : Bool) (b0 b1 b2 : Nat)
    (hValid : validUtf8Seq3_1721 b0 b1 b2 = true)
    (hOk : charAllowed = true ∨ maskActive = false) :
    admit3Byte1Tok1721 maskActive charAllowed b0 b1 b2 = true ∧
    admit3Byte1Plus2_1721 maskActive charAllowed b0 b1 b2 = true ∧
    admit3Byte2Plus1_1721 maskActive charAllowed b0 b1 b2 = true ∧
    admit3Byte1Plus1Plus1_1721 maskActive charAllowed b0 b1 b2 = true := by
  simp only [validUtf8Seq3_1721, Bool.and_eq_true] at hValid
  rcases hValid with ⟨⟨h1, h2⟩, h3⟩
  rcases hOk with hAllow | hMask
  · cases maskActive <;>
      simp [admit3Byte1Tok1721, admit3Byte1Plus2_1721, admit3Byte2Plus1_1721,
        admit3Byte1Plus1Plus1_1721, stepAllowSpec1721, h1, h2, h3, hAllow]
  · simp [admit3Byte1Tok1721, admit3Byte1Plus2_1721, admit3Byte2Plus1_1721,
      admit3Byte1Plus1Plus1_1721, stepAllowSpec1721, hMask]

/-- Concrete witness covering `#1721`'s exact test scalars `"汉"` (`0xE6, 0xB1, 0x89`) and
    `"漢"` (`0xE6, 0xBC, 0xA2`) across all 4 tokenizations (`1`, `1+2`, `2+1`, `1+1+1`). -/
theorem split_utf8_concrete_cjk_witnesses_1721 :
    validUtf8Seq3_1721 0xE6 0xB1 0x89 = true ∧
    validUtf8Seq3_1721 0xE6 0xBC 0xA2 = true ∧
    admit3Byte1Plus2_1721 true false 0xE6 0xB1 0x89 = false ∧
    admit3Byte2Plus1_1721 true false 0xE6 0xB1 0x89 = false ∧
    admit3Byte1Plus2_1721 true false 0xE6 0xBC 0xA2 = false ∧
    admit3Byte2Plus1_1721 true false 0xE6 0xBC 0xA2 = false ∧
    admit3Byte1Plus2_1721 true true 0xE6 0xBC 0xA2 = true ∧
    admit3Byte2Plus1_1721 false false 0xE6 0xB1 0x89 = true := by
  decide

-- ============================================================================
-- 4. Issue `#1717`: Shared `grammar.rs`, `serving/mod.rs` & `channel_dialects.rs` IR
-- ============================================================================

def irGrammarByteIsJsonEscape1717Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 0x22))
    (.or (.eq (.var "b") (.lit 0x5C))
      (.or (.eq (.var "b") (.lit 0x2F))
        (.or (.eq (.var "b") (.lit 0x62))
          (.or (.eq (.var "b") (.lit 0x66))
            (.or (.eq (.var "b") (.lit 0x6E))
              (.or (.eq (.var "b") (.lit 0x72))
                   (.eq (.var "b") (.lit 0x74))))))))

def irGrammarByteIsJsonEscape1717Fn : FnDecl :=
  { name := "grammar_byte_is_json_escape_1717_ir"
    doc := "SSOT #1717: true iff byte b is one of the 8 single-byte RFC 8259 JSON string escapes (\", \\, /, b, f, n, r, t)."
    params := [("b", .u64)]
    body := .retBool irGrammarByteIsJsonEscape1717Expr }

def irGrammarByteIsUnescapedStringSafe1717Expr : BoolExpr :=
  .and (.le (.lit 0x20) (.var "b"))
       (.and (.not (.eq (.var "b") (.lit 0x22)))
             (.not (.eq (.var "b") (.lit 0x5C))))

def irGrammarByteIsUnescapedStringSafe1717Fn : FnDecl :=
  { name := "grammar_byte_is_unescaped_string_safe_1717_ir"
    doc := "SSOT #1717: true iff byte b >= 0x20 and is neither quote (0x22) nor backslash (0x5C)."
    params := [("b", .u64)]
    body := .retBool irGrammarByteIsUnescapedStringSafe1717Expr }

def irJsonRfc8259Digit1717Expr : BoolExpr :=
  .and (.le (.lit 0x30) (.var "b")) (.le (.var "b") (.lit 0x39))

def irJsonRfc8259Digit1717Fn : FnDecl :=
  { name := "json_rfc8259_digit_1717_ir"
    doc := "SSOT #1717: RFC 8259 ASCII decimal digit check ('0'..='9')."
    params := [("b", .u64)]
    body := .retBool irJsonRfc8259Digit1717Expr }

def irJsonRfc8259NonzeroDigit1717Expr : BoolExpr :=
  .and (.le (.lit 0x31) (.var "b")) (.le (.var "b") (.lit 0x39))

def irJsonRfc8259NonzeroDigit1717Fn : FnDecl :=
  { name := "json_rfc8259_nonzero_digit_1717_ir"
    doc := "SSOT #1717: RFC 8259 leading non-zero decimal digit check ('1'..='9')."
    params := [("b", .u64)]
    body := .retBool irJsonRfc8259NonzeroDigit1717Expr }

def irJsonRfc8259ExpMarker1717Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 0x65)) (.eq (.var "b") (.lit 0x45))

def irJsonRfc8259ExpMarker1717Fn : FnDecl :=
  { name := "json_rfc8259_exp_marker_1717_ir"
    doc := "SSOT #1717: RFC 8259 exponent marker check ('e' or 'E')."
    params := [("b", .u64)]
    body := .retBool irJsonRfc8259ExpMarker1717Expr }

def irJsonRfc8259SignByte1717Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 0x2B)) (.eq (.var "b") (.lit 0x2D))

def irJsonRfc8259SignByte1717Fn : FnDecl :=
  { name := "json_rfc8259_sign_byte_1717_ir"
    doc := "SSOT #1717: RFC 8259 exponent sign check ('+' or '-')."
    params := [("b", .u64)]
    body := .retBool irJsonRfc8259SignByte1717Expr }

def irTekkenIsToolCallsMarker1717Expr : BoolExpr :=
  .and (.var "tools_active") (.eq (.var "tok_id") (.var "tok_tool_calls"))

def irTekkenIsToolCallsMarker1717Fn : FnDecl :=
  { name := "tekken_is_tool_calls_marker_1717_ir"
    doc := "SSOT #1717: shared Tekken channel [TOOL_CALLS] marker trigger predicate."
    params := [("tools_active", .bool), ("tok_id", .u64), ("tok_tool_calls", .u64)]
    body := .retBool irTekkenIsToolCallsMarker1717Expr }

def irTekkenIsToolArgsTransition1717Expr : BoolExpr :=
  .and (.eq (.var "state") (.var "ch_tool_name"))
       (.eq (.var "tok_id") (.var "tok_args"))

def irTekkenIsToolArgsTransition1717Fn : FnDecl :=
  { name := "tekken_is_tool_args_transition_1717_ir"
    doc := "SSOT #1717: shared Tekken channel [ARGS] transition predicate from TOOL_NAME to TOOL_ARGS."
    params := [("state", .u64), ("tok_id", .u64), ("tok_args", .u64), ("ch_tool_name", .u64)]
    body := .retBool irTekkenIsToolArgsTransition1717Expr }

theorem audit34_grammar_and_json_guards_sound_1717 (env : Env) :
    (evalBool env irGrammarByteIsUnescapedStringSafe1717Expr = true →
      0x20 ≤ env.u64Val "b" ∧ env.u64Val "b" ≠ 0x22 ∧ env.u64Val "b" ≠ 0x5C) ∧
    (evalBool env irJsonRfc8259NonzeroDigit1717Expr = true →
      evalBool env irJsonRfc8259Digit1717Expr = true) ∧
    (env.boolVal "tools_active" = false →
      evalBool env irTekkenIsToolCallsMarker1717Expr = false) := by
  have h20 : Nat.min u64MaxNat 0x20 = 0x20 := by decide
  have h22 : Nat.min u64MaxNat 0x22 = 0x22 := by decide
  have h5c : Nat.min u64MaxNat 0x5C = 0x5C := by decide
  have h30 : Nat.min u64MaxNat 0x30 = 0x30 := by decide
  have h31 : Nat.min u64MaxNat 0x31 = 0x31 := by decide
  have h39 : Nat.min u64MaxNat 0x39 = 0x39 := by decide
  refine ⟨?_, ?_, ?_⟩
  · intro hSafe
    simp only [irGrammarByteIsUnescapedStringSafe1717Expr, evalBool, evalU64,
      h20, h22, h5c, Bool.and_eq_true, Bool.not_eq_true'] at hSafe
    exact ⟨of_decide_eq_true hSafe.1, of_decide_eq_false hSafe.2.1, of_decide_eq_false hSafe.2.2⟩
  · intro hNz
    simp only [irJsonRfc8259NonzeroDigit1717Expr, evalBool, evalU64,
      h31, h39, Bool.and_eq_true] at hNz
    have hLo := of_decide_eq_true hNz.1
    have hHi := of_decide_eq_true hNz.2
    have hGe30 : 0x30 ≤ env.u64Val "b" := by omega
    simp [irJsonRfc8259Digit1717Expr, evalBool, evalU64, h30, h39, hGe30, hHi]
  · intro hOff
    simp [irTekkenIsToolCallsMarker1717Expr, evalBool, hOff]

def hardeningAndSsot34_1717_1718_1721Fns : List FnDecl :=
  [ irGrammarTokenAdmissible1718Fn
  , irJsonFloatAdmissible1718Fn
  , irUtf8LeadExpectedLen1721Fn
  , irUtf8IsContByte1721Fn
  , irUtf8ValidContStep1721Fn
  , irScriptGuardUtf8StepAllow1721Fn
  , irGrammarByteIsJsonEscape1717Fn
  , irGrammarByteIsUnescapedStringSafe1717Fn
  , irJsonRfc8259Digit1717Fn
  , irJsonRfc8259NonzeroDigit1717Fn
  , irJsonRfc8259ExpMarker1717Fn
  , irJsonRfc8259SignByte1717Fn
  , irTekkenIsToolCallsMarker1717Fn
  , irTekkenIsToolArgsTransition1717Fn ]

end LeanSonic.Proofs.HardeningAndSsot34_1717_1718_1721
