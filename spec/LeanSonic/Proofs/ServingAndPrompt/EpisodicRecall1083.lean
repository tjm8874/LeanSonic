/-
  LeanSonic — Cold-SSD Episodic Recall Atomic `<tools>` JSON Chunking,
  Budget-Gated MMR Early-Stop & Lean 4 SSOT Proofs (`episodic_recall.rs`, Issue `#1083`)
  ======================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Overflow-free record header + payload bounds verification (`off + 56 + payload_len ≤ file_len`,
       safe even at `u64::MAX`),
    2. Strict 256-bit (`4 × u64`) session isolation (zero cross-session leakage),
    3. Budget-gated MMR early-stop laws (`top_k < 8` strict identity, `selected_len < 6` non-stopping,
       bounded & similarity-antitone fixed-point basis-point MMR gain),
    4. Overflow-free atomic `<tools>` / code-block hard-max length guard,
    5. Universal `LowRustIR` equivalence theorems for all emitted Rust SSOT guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.EpisodicRecall1083

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. SSOT Constants (`episodic_recall.rs`, Issue `#1083`)
-- ============================================================================

def episodicRecHeaderBytes1083 : Nat := 56
def episodicChunkMinChars1083 : Nat := 96
def episodicChunkMaxChars1083 : Nat := 512
def episodicDefaultTopK1083 : Nat := 4
def episodicMmrMinTopK1083 : Nat := 8
def episodicMmrMinKeep1083 : Nat := 6
def episodicMmrLambdaBp1083 : Nat := 6500
def episodicMmrStopThresholdBp1083 : Nat := 4000
def episodicMmrBpScale1083 : Nat := 10000

-- Closed JSON string/escape states for `<tools>...</tools>` scanner (`#1095`)
def episodicToolsStrOutside1095 : Nat := 0
def episodicToolsStrIn1095 : Nat := 1
def episodicToolsStrEscaped1095 : Nat := 2
def episodicAsciiQuote1095 : Nat := 34
def episodicAsciiBackslash1095 : Nat := 92

-- ============================================================================
-- 2. Pure Mathematical Specifications (`Nat`)
-- ============================================================================

def episodicRecordBoundsValidSpec (off payloadLen fileLen : Nat) : Bool :=
  decide (episodicRecHeaderBytes1083 ≤ fileLen) &&
    decide (off ≤ fileLen - episodicRecHeaderBytes1083) &&
    decide (payloadLen ≤ (fileLen - episodicRecHeaderBytes1083) - off)

def episodicSessionMatchesSpec (a0 a1 a2 a3 b0 b1 b2 b3 : Nat) : Bool :=
  decide (a0 = b0) && decide (a1 = b1) && decide (a2 = b2) && decide (a3 = b3)

def episodicMmrGateActiveSpec (topK : Nat) (mmrEnabled : Bool) : Bool :=
  mmrEnabled && decide (episodicMmrMinTopK1083 ≤ topK)

def episodicMmrShouldStopSpec
    (selectedLen topK gainBp thresholdBp : Nat) (mmrEnabled : Bool) : Bool :=
  episodicMmrGateActiveSpec topK mmrEnabled &&
    decide (episodicMmrMinKeep1083 ≤ selectedLen) &&
    decide (gainBp < thresholdBp)

def episodicMmrGainBpSpec (normRelBp maxSimBp lambdaBp : Nat) : Nat :=
  let lam := Nat.min lambdaBp episodicMmrBpScale1083
  let rel := Nat.min normRelBp episodicMmrBpScale1083
  let sim := Nat.min maxSimBp episodicMmrBpScale1083
  let pos := (lam * rel) / episodicMmrBpScale1083
  let pen := ((episodicMmrBpScale1083 - lam) * sim) / episodicMmrBpScale1083
  pos - pen

def episodicChunkFitsHardMaxSpec (curLen addLen maxChars : Nat) : Bool :=
  let hardMax := satMul64 maxChars 2
  decide (curLen ≤ hardMax) && decide (addLen ≤ hardMax - curLen)

/-- Issue `#1095`: Shared JSON string/escape state transition used by both the outer
    `<tools>...</tools>` tag scanner and top-level JSON object extraction. -/
def episodicToolsJsonStringNextState1095Spec (inObj : Bool) (strState chCode : Nat) : Nat :=
  if !inObj then
    episodicToolsStrOutside1095
  else if strState == episodicToolsStrEscaped1095 then
    episodicToolsStrIn1095
  else if strState == episodicToolsStrIn1095 then
    if chCode == episodicAsciiBackslash1095 then
      episodicToolsStrEscaped1095
    else if chCode == episodicAsciiQuote1095 then
      episodicToolsStrOutside1095
    else
      episodicToolsStrIn1095
  else if chCode == episodicAsciiQuote1095 then
    episodicToolsStrIn1095
  else
    episodicToolsStrOutside1095

/-- Issue `#1095`: Outer `</tools>` closing tag may be recognized iff outside any JSON string. -/
def episodicToolsCanCloseTag1095Spec (strState : Nat) : Bool :=
  decide (strState = episodicToolsStrOutside1095)

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1083`: Unconditional overflow-free equivalence for on-disk record bounds
    (`off + 56 + payloadLen ≤ fileLen`), rejecting `u64::MAX` wrap hazards fail-closed. -/
theorem episodic_record_bounds_overflow_free_1083 (off payloadLen fileLen : Nat) :
    (episodicRecordBoundsValidSpec off payloadLen fileLen = true ↔
      off + episodicRecHeaderBytes1083 + payloadLen ≤ fileLen) ∧
    episodicRecordBoundsValidSpec u64MaxNat 1 u64MaxNat = false ∧
    episodicRecordBoundsValidSpec 8 u64MaxNat u64MaxNat = false ∧
    episodicRecordBoundsValidSpec 8 0 64 = true := by
  refine ⟨?_, by decide, by decide, by decide⟩
  unfold episodicRecordBoundsValidSpec episodicRecHeaderBytes1083
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

/-- Issue `#1083`: Strict 256-bit (`4 × u64`) session isolation — matches iff all 4 words
    are bit-identical, preventing any cross-session recall or pread header aliasing. -/
theorem episodic_session_strict_isolation_1083 (a0 a1 a2 a3 b0 b1 b2 b3 : Nat) :
    (episodicSessionMatchesSpec a0 a1 a2 a3 b0 b1 b2 b3 = true ↔
      (a0 = b0 ∧ a1 = b1 ∧ a2 = b2 ∧ a3 = b3)) ∧
    episodicSessionMatchesSpec a0 a1 a2 a3 a0 a1 a2 a3 = true := by
  refine ⟨?_, ?_⟩
  · unfold episodicSessionMatchesSpec
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩
      exact ⟨h0, h1, h2, h3⟩
    · rintro ⟨h0, h1, h2, h3⟩
      exact ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩
  · unfold episodicSessionMatchesSpec
    simp

/-- Issue `#1083`: Budget-gated MMR strict identity for `top_k < 8` — MMR gate is always
    inactive and never stops recall early when `top_k < 8` (exact `0-ULP` legacy parity). -/
theorem episodic_mmr_identity_below_eight_1083
    (topK selectedLen gainBp thresholdBp : Nat) (mmrEnabled : Bool)
    (hLt : topK < episodicMmrMinTopK1083) :
    episodicMmrGateActiveSpec topK mmrEnabled = false ∧
    episodicMmrShouldStopSpec selectedLen topK gainBp thresholdBp mmrEnabled = false := by
  have hGate : episodicMmrGateActiveSpec topK mmrEnabled = false := by
    unfold episodicMmrGateActiveSpec episodicMmrMinTopK1083 at *
    have hNot : ¬ 8 ≤ topK := by omega
    simp [hNot]
  refine ⟨hGate, ?_⟩
  unfold episodicMmrShouldStopSpec
  simp [hGate]

/-- Issue `#1083`: Minimum-keep non-stopping guarantee — MMR early-stop NEVER fires while
    `selected_len < 6`, regardless of candidate gain or threshold. -/
theorem episodic_mmr_min_keep_non_stopping_1083
    (selectedLen topK gainBp thresholdBp : Nat) (mmrEnabled : Bool)
    (hLt : selectedLen < episodicMmrMinKeep1083) :
    episodicMmrShouldStopSpec selectedLen topK gainBp thresholdBp mmrEnabled = false := by
  unfold episodicMmrShouldStopSpec episodicMmrMinKeep1083 at *
  have hNot : ¬ 6 ≤ selectedLen := by omega
  simp [hNot]

/-- Issue `#1083`: Fixed-point basis-point MMR gain is bounded by `10000` (`1.00`),
    antitone in redundancy `maxSimBp`, and strictly stops ANY verbatim duplicate
    (`maxSimBp = 10000`, even at maximum `normRelBp = 10000`) once `selected >= 6`. -/
theorem episodic_mmr_gain_bounded_and_antitone_1083
    (normRelBp sim1 sim2 lambdaBp : Nat) :
    episodicMmrGainBpSpec normRelBp sim1 lambdaBp ≤ episodicMmrBpScale1083 ∧
    (sim1 ≤ sim2 →
      episodicMmrGainBpSpec normRelBp sim2 lambdaBp ≤
        episodicMmrGainBpSpec normRelBp sim1 lambdaBp) ∧
    episodicMmrShouldStopSpec 6 10
      (episodicMmrGainBpSpec normRelBp episodicMmrBpScale1083 episodicMmrLambdaBp1083)
      episodicMmrStopThresholdBp1083 true = true := by
  refine ⟨?_, ?_, ?_⟩
  · unfold episodicMmrGainBpSpec episodicMmrBpScale1083
    dsimp only
    have hLam : Nat.min lambdaBp 10000 ≤ 10000 := Nat.min_le_right _ _
    have hRel : Nat.min normRelBp 10000 ≤ 10000 := Nat.min_le_right _ _
    have hProd : Nat.min lambdaBp 10000 * Nat.min normRelBp 10000 ≤ 10000 * 10000 :=
      Nat.mul_le_mul hLam hRel
    have hDiv : Nat.min lambdaBp 10000 * Nat.min normRelBp 10000 / 10000 ≤ 10000 := by omega
    omega
  · intro hLe
    unfold episodicMmrGainBpSpec episodicMmrBpScale1083
    dsimp only
    have hSimLe : Nat.min sim1 10000 ≤ Nat.min sim2 10000 := by
      simp only [Nat.min_def]
      split <;> split <;> omega
    have hPenMul :
        (10000 - Nat.min lambdaBp 10000) * Nat.min sim1 10000 ≤
          (10000 - Nat.min lambdaBp 10000) * Nat.min sim2 10000 :=
      Nat.mul_le_mul_left _ hSimLe
    have hPenDiv :
        (10000 - Nat.min lambdaBp 10000) * Nat.min sim1 10000 / 10000 ≤
          (10000 - Nat.min lambdaBp 10000) * Nat.min sim2 10000 / 10000 :=
      Nat.div_le_div_right hPenMul
    omega
  · unfold episodicMmrShouldStopSpec episodicMmrGateActiveSpec episodicMmrGainBpSpec
      episodicMmrMinTopK1083 episodicMmrMinKeep1083 episodicMmrLambdaBp1083
      episodicMmrStopThresholdBp1083 episodicMmrBpScale1083
    dsimp only
    have hRel : Nat.min normRelBp 10000 ≤ 10000 := Nat.min_le_right _ _
    have hMin65 : Nat.min 6500 10000 = 6500 := by decide
    have hMin10k : Nat.min 10000 10000 = 10000 := by decide
    rw [hMin65, hMin10k]
    have hLt : 6500 * Nat.min normRelBp 10000 / 10000 - (10000 - 6500) * 10000 / 10000 < 4000 := by
      omega
    simp [hLt]

/-- Issue `#1083`: Atomic chunk hard-max (`2 * maxChars`) bounds check is overflow-free. -/
theorem episodic_chunk_fits_hard_max_overflow_free_1083 (curLen addLen maxChars : Nat) :
    (episodicChunkFitsHardMaxSpec curLen addLen maxChars = true ↔
      curLen + addLen ≤ satMul64 maxChars 2) ∧
    episodicChunkFitsHardMaxSpec u64MaxNat 1 512 = false := by
  refine ⟨?_, by decide⟩
  unfold episodicChunkFitsHardMaxSpec
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

/-- Issue `#1095`: Outer `</tools>` closing tag safety — while inside a JSON string
    (`strState ∈ {1, 2}`), closing tags are never recognized, non-quote characters (such as
    `</tools>`) and escaped quotes `\"` keep the scanner inside the string, and `\\"` exits
    cleanly so the real outer `</tools>` tag closes the block. -/
theorem episodic_tools_json_close_tag_safety_1095 (inObj : Bool) (strState chCode : Nat) :
    episodicToolsJsonStringNextState1095Spec inObj strState chCode ≤ episodicToolsStrEscaped1095 ∧
    episodicToolsCanCloseTag1095Spec episodicToolsStrOutside1095 = true ∧
    episodicToolsCanCloseTag1095Spec episodicToolsStrIn1095 = false ∧
    episodicToolsCanCloseTag1095Spec episodicToolsStrEscaped1095 = false ∧
    (chCode ≠ episodicAsciiQuote1095 →
      episodicToolsCanCloseTag1095Spec
        (episodicToolsJsonStringNextState1095Spec true episodicToolsStrIn1095 chCode) = false) ∧
    episodicToolsCanCloseTag1095Spec
      (episodicToolsJsonStringNextState1095Spec true
        (episodicToolsJsonStringNextState1095Spec true episodicToolsStrIn1095 episodicAsciiBackslash1095)
        episodicAsciiQuote1095) = false ∧
    episodicToolsCanCloseTag1095Spec
      (episodicToolsJsonStringNextState1095Spec true
        (episodicToolsJsonStringNextState1095Spec true
          (episodicToolsJsonStringNextState1095Spec true episodicToolsStrIn1095 episodicAsciiBackslash1095)
          episodicAsciiBackslash1095)
        episodicAsciiQuote1095) = true := by
  refine ⟨?_, by decide, by decide, by decide, ?_, by decide, by decide⟩
  · unfold episodicToolsJsonStringNextState1095Spec episodicToolsStrOutside1095
      episodicToolsStrIn1095 episodicToolsStrEscaped1095
    cases inObj <;> simp only [Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte]
    · decide
    · split
      · decide
      · split
        · split
          · decide
          · split <;> decide
        · split <;> decide
  · intro hNeQuote
    unfold episodicToolsCanCloseTag1095Spec episodicToolsJsonStringNextState1095Spec
      episodicToolsStrOutside1095 episodicToolsStrIn1095 episodicToolsStrEscaped1095
      episodicAsciiQuote1095 episodicAsciiBackslash1095 at *
    by_cases hBs : chCode = 92
    · simp [hBs]
    · simp [hBs, hNeQuote]

-- ============================================================================
-- 4. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irEpisodicRecordBoundsValidExpr : BoolExpr :=
  .and (.le (.lit episodicRecHeaderBytes1083) (.var "file_len"))
    (.and (.le (.var "off") (.satSub (.var "file_len") (.lit episodicRecHeaderBytes1083)))
      (.le (.var "payload_len")
        (.satSub (.satSub (.var "file_len") (.lit episodicRecHeaderBytes1083)) (.var "off"))))

def irEpisodicSessionMatchesExpr : BoolExpr :=
  .and (.eq (.var "a0") (.var "b0"))
    (.and (.eq (.var "a1") (.var "b1"))
      (.and (.eq (.var "a2") (.var "b2"))
        (.eq (.var "a3") (.var "b3"))))

def irEpisodicMmrGateActiveExpr : BoolExpr :=
  .and (.var "mmr_enabled") (.le (.lit episodicMmrMinTopK1083) (.var "top_k"))

def irEpisodicMmrShouldStopExpr : BoolExpr :=
  .and irEpisodicMmrGateActiveExpr
    (.and (.le (.lit episodicMmrMinKeep1083) (.var "selected_len"))
      (.lt (.var "gain_bp") (.var "threshold_bp")))

def irEpisodicMmrGainBpExpr : U64Expr :=
  .letU64 "lam" (.min (.var "lambda_bp") (.lit episodicMmrBpScale1083))
    (.letU64 "rel" (.min (.var "norm_rel_bp") (.lit episodicMmrBpScale1083))
      (.letU64 "sim" (.min (.var "max_sim_bp") (.lit episodicMmrBpScale1083))
        (.letU64 "pos" (.div (.satMul (.var "lam") (.var "rel")) (.lit episodicMmrBpScale1083))
          (.letU64 "pen"
            (.div (.satMul (.satSub (.lit episodicMmrBpScale1083) (.var "lam")) (.var "sim"))
              (.lit episodicMmrBpScale1083))
            (.satSub (.var "pos") (.var "pen"))))))

def irEpisodicChunkFitsHardMaxExpr : BoolExpr :=
  .and (.le (.var "cur_len") (.satMul (.var "max_chars") (.lit 2)))
    (.le (.var "add_len")
      (.satSub (.satMul (.var "max_chars") (.lit 2)) (.var "cur_len")))

def irEpisodicToolsJsonStringNextState1095Expr : U64Expr :=
  .ite (.not (.var "in_obj"))
    (.lit episodicToolsStrOutside1095)
    (.ite (.eq (.var "str_state") (.lit episodicToolsStrEscaped1095))
      (.lit episodicToolsStrIn1095)
      (.ite (.eq (.var "str_state") (.lit episodicToolsStrIn1095))
        (.ite (.eq (.var "ch_code") (.lit episodicAsciiBackslash1095))
          (.lit episodicToolsStrEscaped1095)
          (.ite (.eq (.var "ch_code") (.lit episodicAsciiQuote1095))
            (.lit episodicToolsStrOutside1095)
            (.lit episodicToolsStrIn1095)))
        (.ite (.eq (.var "ch_code") (.lit episodicAsciiQuote1095))
          (.lit episodicToolsStrIn1095)
          (.lit episodicToolsStrOutside1095))))

def irEpisodicToolsCanCloseTag1095Expr : BoolExpr :=
  .eq (.var "str_state") (.lit episodicToolsStrOutside1095)

def episodicRecall1083Fns : List FnDecl :=
  [ { name := "episodic_record_bounds_valid_ir"
      doc := "SSOT #1083 overflow-free record bounds check (off + 56 + payload_len <= file_len)."
      params := [ ("off", .u64), ("payload_len", .u64), ("file_len", .u64) ]
      body := .retBool irEpisodicRecordBoundsValidExpr }
  , { name := "episodic_session_matches_ir"
      doc := "SSOT #1083 strict 256-bit (4 x u64) session isolation check."
      params :=
        [ ("a0", .u64), ("a1", .u64), ("a2", .u64), ("a3", .u64)
        , ("b0", .u64), ("b1", .u64), ("b2", .u64), ("b3", .u64) ]
      body := .retBool irEpisodicSessionMatchesExpr }
  , { name := "episodic_mmr_gate_active_ir"
      doc := "SSOT #1083 budget-gated MMR activation predicate (mmr_enabled && top_k >= 8)."
      params := [ ("top_k", .u64), ("mmr_enabled", .bool) ]
      body := .retBool irEpisodicMmrGateActiveExpr }
  , { name := "episodic_mmr_should_stop_ir"
      doc := "SSOT #1083 budget-gated MMR early-stop check (gate && selected >= 6 && gain < threshold)."
      params :=
        [ ("selected_len", .u64), ("top_k", .u64)
        , ("gain_bp", .u64), ("threshold_bp", .u64), ("mmr_enabled", .bool) ]
      body := .retBool irEpisodicMmrShouldStopExpr }
  , { name := "episodic_mmr_gain_bp_ir"
      doc := "SSOT #1083 fixed-point basis-point MMR gain satSub(lam*rel/10000, (10000-lam)*sim/10000)."
      params := [ ("norm_rel_bp", .u64), ("max_sim_bp", .u64), ("lambda_bp", .u64) ]
      body := .retU64 irEpisodicMmrGainBpExpr }
  , { name := "episodic_chunk_fits_hard_max_ir"
      doc := "SSOT #1083 overflow-free atomic chunk hard-max check (cur_len + add_len <= 2 * max_chars)."
      params := [ ("cur_len", .u64), ("add_len", .u64), ("max_chars", .u64) ]
      body := .retBool irEpisodicChunkFitsHardMaxExpr }
  , { name := "episodic_tools_json_string_next_state_1095_ir"
      doc := "SSOT #1095 shared JSON string/escape state transition for <tools>...</tools> scanning and extraction."
      params := [ ("in_obj", .bool), ("str_state", .u64), ("ch_code", .u64) ]
      body := .retU64 irEpisodicToolsJsonStringNextState1095Expr }
  , { name := "episodic_tools_can_close_tag_1095_ir"
      doc := "SSOT #1095 guard allowing outer </tools> tag recognition only outside JSON strings."
      params := [ ("str_state", .u64) ]
      body := .retBool irEpisodicToolsCanCloseTag1095Expr } ]

-- ============================================================================
-- 5. Universal LowRustIR Equivalence Theorems
-- ============================================================================

/-- Universal LowRustIR equivalence for `episodic_recall.rs` guards (`#1083`). -/
theorem ir_episodic_recall_guards_exact_1083
    (off payloadLen fileLen a0 a1 a2 a3 b0 b1 b2 b3 : Nat)
    (topK selectedLen gainBp thresholdBp curLen addLen maxChars : Nat)
    (mmrEnabled : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "off" => off
          | "payload_len" => payloadLen
          | "file_len" => fileLen
          | "a0" => a0
          | "a1" => a1
          | "a2" => a2
          | "a3" => a3
          | "b0" => b0
          | "b1" => b1
          | "b2" => b2
          | "b3" => b3
          | "top_k" => topK
          | "selected_len" => selectedLen
          | "gain_bp" => gainBp
          | "threshold_bp" => thresholdBp
          | "cur_len" => curLen
          | "add_len" => addLen
          | "max_chars" => maxChars
          | _ => 0
        boolVal := fun s =>
          match s with
          | "mmr_enabled" => mmrEnabled
          | _ => false }
    evalBool env irEpisodicRecordBoundsValidExpr =
      episodicRecordBoundsValidSpec off payloadLen fileLen ∧
    evalBool env irEpisodicSessionMatchesExpr =
      episodicSessionMatchesSpec a0 a1 a2 a3 b0 b1 b2 b3 ∧
    evalBool env irEpisodicMmrGateActiveExpr =
      episodicMmrGateActiveSpec topK mmrEnabled ∧
    evalBool env irEpisodicMmrShouldStopExpr =
      episodicMmrShouldStopSpec selectedLen topK gainBp thresholdBp mmrEnabled ∧
    evalBool env irEpisodicChunkFitsHardMaxExpr =
      episodicChunkFitsHardMaxSpec curLen addLen maxChars := by
  have hL2 : Nat.min u64MaxNat 2 = 2 := by decide
  have hL6 : Nat.min u64MaxNat episodicMmrMinKeep1083 = episodicMmrMinKeep1083 := by decide
  have hL8 : Nat.min u64MaxNat episodicMmrMinTopK1083 = episodicMmrMinTopK1083 := by decide
  have hL56 : Nat.min u64MaxNat episodicRecHeaderBytes1083 = episodicRecHeaderBytes1083 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold irEpisodicRecordBoundsValidExpr episodicRecordBoundsValidSpec
    simp [evalBool, evalU64, hL56, Bool.and_assoc]
  · unfold irEpisodicSessionMatchesExpr episodicSessionMatchesSpec
    simp [evalBool, evalU64, Bool.and_assoc]
  · unfold irEpisodicMmrGateActiveExpr episodicMmrGateActiveSpec
    simp [evalBool, evalU64, hL8]
  · unfold irEpisodicMmrShouldStopExpr irEpisodicMmrGateActiveExpr
      episodicMmrShouldStopSpec episodicMmrGateActiveSpec
    simp [evalBool, evalU64, hL6, hL8, Bool.and_assoc]
  · unfold irEpisodicChunkFitsHardMaxExpr episodicChunkFitsHardMaxSpec
    simp [evalBool, evalU64, hL2]

/-- Universal LowRustIR equivalence for fixed-point basis-point MMR gain (`#1083`). -/
theorem ir_episodic_mmr_gain_bp_exact_1083 (normRelBp maxSimBp lambdaBp : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "norm_rel_bp" => normRelBp
          | "max_sim_bp" => maxSimBp
          | "lambda_bp" => lambdaBp
          | _ => 0
        boolVal := fun _ => false }
    evalU64 env irEpisodicMmrGainBpExpr =
      episodicMmrGainBpSpec normRelBp maxSimBp lambdaBp := by
  have hL10k : Nat.min u64MaxNat episodicMmrBpScale1083 = episodicMmrBpScale1083 := by decide
  have hProd1 :
      Nat.min lambdaBp episodicMmrBpScale1083 * Nat.min normRelBp episodicMmrBpScale1083 ≤
        u64MaxNat := by
    have h1 := Nat.mul_le_mul (Nat.min_le_right lambdaBp episodicMmrBpScale1083)
      (Nat.min_le_right normRelBp episodicMmrBpScale1083)
    have h2 : episodicMmrBpScale1083 * episodicMmrBpScale1083 ≤ u64MaxNat := by decide
    exact Nat.le_trans h1 h2
  have hProd2 :
      (episodicMmrBpScale1083 - Nat.min lambdaBp episodicMmrBpScale1083) *
        Nat.min maxSimBp episodicMmrBpScale1083 ≤ u64MaxNat := by
    have h1 := Nat.mul_le_mul (Nat.sub_le episodicMmrBpScale1083 (Nat.min lambdaBp episodicMmrBpScale1083))
      (Nat.min_le_right maxSimBp episodicMmrBpScale1083)
    have h2 : episodicMmrBpScale1083 * episodicMmrBpScale1083 ≤ u64MaxNat := by decide
    exact Nat.le_trans h1 h2
  have hSat1 :
      satMul64 (Nat.min lambdaBp episodicMmrBpScale1083) (Nat.min normRelBp episodicMmrBpScale1083) =
        Nat.min lambdaBp episodicMmrBpScale1083 * Nat.min normRelBp episodicMmrBpScale1083 :=
    Nat.min_eq_right hProd1
  have hSat2 :
      satMul64 (episodicMmrBpScale1083 - Nat.min lambdaBp episodicMmrBpScale1083)
        (Nat.min maxSimBp episodicMmrBpScale1083) =
        (episodicMmrBpScale1083 - Nat.min lambdaBp episodicMmrBpScale1083) *
          Nat.min maxSimBp episodicMmrBpScale1083 :=
    Nat.min_eq_right hProd2
  have hNe0 : episodicMmrBpScale1083 ≠ 0 := by decide
  unfold irEpisodicMmrGainBpExpr episodicMmrGainBpSpec
  simp [evalU64, Env.bindU64, hL10k, hSat1, hSat2, hNe0]

/-- Universal LowRustIR equivalence for `<tools>` JSON string/escape scanner guards (`#1095`). -/
theorem ir_episodic_tools_json_tag_1095_exact (inObj : Bool) (strState chCode : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "str_state" => strState
          | "ch_code" => chCode
          | _ => 0
        boolVal := fun s =>
          match s with
          | "in_obj" => inObj
          | _ => false }
    evalU64 env irEpisodicToolsJsonStringNextState1095Expr =
      episodicToolsJsonStringNextState1095Spec inObj strState chCode ∧
    evalBool env irEpisodicToolsCanCloseTag1095Expr =
      episodicToolsCanCloseTag1095Spec strState := by
  have hL0 : Nat.min u64MaxNat episodicToolsStrOutside1095 = episodicToolsStrOutside1095 := by decide
  have hL1 : Nat.min u64MaxNat episodicToolsStrIn1095 = episodicToolsStrIn1095 := by decide
  have hL2 : Nat.min u64MaxNat episodicToolsStrEscaped1095 = episodicToolsStrEscaped1095 := by decide
  have hLq : Nat.min u64MaxNat episodicAsciiQuote1095 = episodicAsciiQuote1095 := by decide
  have hLb : Nat.min u64MaxNat episodicAsciiBackslash1095 = episodicAsciiBackslash1095 := by decide
  refine ⟨?_, ?_⟩
  · unfold irEpisodicToolsJsonStringNextState1095Expr episodicToolsJsonStringNextState1095Spec
    simp only [evalU64, evalBool, hL0, hL1, hL2, hLq, hLb]
    cases inObj
    · simp
    · by_cases h2 : strState = episodicToolsStrEscaped1095 <;>
        by_cases h1 : strState = episodicToolsStrIn1095 <;>
        by_cases hb : chCode = episodicAsciiBackslash1095 <;>
        by_cases hq : chCode = episodicAsciiQuote1095 <;>
        simp [h2, h1, hb, hq]
  · unfold irEpisodicToolsCanCloseTag1095Expr episodicToolsCanCloseTag1095Spec
    simp [evalBool, evalU64, hL0]

end LeanSonic.Proofs.EpisodicRecall1083
