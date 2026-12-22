/-
  LeanSonic — Self-SSOT #6: DFlash2, FLIST Quant & Grammar Lean 4 SSOT (#1153)
  ============================================================================
  Formalizes verified architectural constants, algebraic divisibility/bounds laws,
  and zero-overhead `LowRustIR` decision guards for the 3 lowest-coverage Rust
  hotspots identified in Self-SSOT % Audit #6:
  1. `crates/leansonic-core/src/qwen4_dflash2.rs`
  2. `crates/leansonic-core/src/flist_quant.rs`
  3. `crates/leansonic-core/src/grammar.rs`
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dflash2FlistGrammarSsot1153

open LeanSonic.Core.LowRustIR

/-! ## 1. `qwen4_dflash2.rs` SSOT Constants & Algebraic Laws (`#1153`) -/

def q4Df2Block1153 : Nat := 8
def q4Df2Layers1153 : Nat := 5
def q4Df2Taps1153 : Nat := 5
def q4Df2D1153 : Nat := 2048
def q4Df2Q1153 : Nat := 2048
def q4Df2Kv1153 : Nat := 256
def q4Df2Qkv1153 : Nat := q4Df2Q1153 + 2 * q4Df2Kv1153
def q4Df2Ff1153 : Nat := 6144
def q4Df2Dyn1153 : Nat := 512
def q4Df2Rank1153 : Nat := 256
def q4Df2Vocab1153 : Nat := 248320
def q4Df2MaskToken1153 : Nat := 248077
def q4Df2Window1153 : Nat := 2048
def q4Df2Ring1153 : Nat := q4Df2Window1153 + 64
def q4Df2Chunks1153 : Nat := 32
def q4Df2SoftcapZero1153 : Nat := 0
def q4Df2SkConv1153 : Nat := 8
def q4Df2SkSel1153 : Nat := 8
def q4Df2SkQkv1153 : Nat := 4
def q4Df2SkGu1153 : Nat := 2
def q4Df2SkWo1153 : Nat := 4
def q4Df2SkDown1153 : Nat := 6
def q4Df2SkFc1153 : Nat := 10
def q4Df2HeadQ4Blocks1153 : Nat := 880
def q4Df2CompactBase1153 : Nat := 100256
def q4Df2CompactSpecialStart1153 : Nat := 248044
def q4Df2CompactExtra1153 : Nat := 1848

/-- **Theorem 1 (`q4_df2_geometry_and_splitk_divisibility_1153`, Issue #1153)**:
    All DFlash2 Qwen4 architecture dimensions, ring geometry, mask token range, and
    Split-K tile divisibility constraints hold simultaneously with zero rounding remainder. -/
theorem q4_df2_geometry_and_splitk_divisibility_1153 :
    q4Df2Qkv1153 = 2560 ∧
    q4Df2Ring1153 = 2112 ∧
    q4Df2Window1153 < q4Df2Ring1153 ∧
    q4Df2MaskToken1153 < q4Df2Vocab1153 ∧
    q4Df2CompactSpecialStart1153 < q4Df2Vocab1153 ∧
    q4Df2D1153 % (16 * q4Df2SkConv1153) = 0 ∧
    q4Df2D1153 % (16 * q4Df2SkSel1153) = 0 ∧
    q4Df2D1153 % (16 * q4Df2SkQkv1153) = 0 ∧
    q4Df2D1153 % (32 * q4Df2SkGu1153) = 0 ∧
    q4Df2D1153 % (32 * q4Df2SkWo1153) = 0 ∧
    q4Df2Ff1153 % (32 * q4Df2SkDown1153) = 0 ∧
    (q4Df2Taps1153 * q4Df2D1153) % (16 * q4Df2SkFc1153) = 0 := by
  decide

/-! ## 2. `flist_quant.rs` SSOT Constants & Bounds Laws (`#1153`) -/

def flistBlock1153 : Nat := 128
def flistWeylMult1153 : Nat := 0x61C88647
def flistMaxShift1153 : Nat := 3
def flistMinHalfBpw1153 : Nat := 4
def flistMaxHalfBpw1153 : Nat := 16
def flistMinExpertSamples1153 : Nat := 16
def flistQwen416GbMaxMoeBytes1153 : Nat := 12509092249
def flistMaxSamples1153 : Nat := 128
def flistDampRatioPct1153 : Nat := 10

/-- **Theorem 2 (`flist_quant_constants_valid_1153`, Issue #1153)**:
    FLIST block size is a positive power-of-2 multiple of 64, half-bpw bounds satisfy
    `0 < min ≤ max ≤ 16`, shift exponent fits in 2 bits (`≤ 3`), damping ratio is in `(0, 100)`,
    and Weyl multiplier is odd (maximal period mod `2^32`). -/
theorem flist_quant_constants_valid_1153 :
    flistBlock1153 = 128 ∧
    flistBlock1153 % 64 = 0 ∧
    0 < flistMinHalfBpw1153 ∧
    flistMinHalfBpw1153 ≤ flistMaxHalfBpw1153 ∧
    flistMaxHalfBpw1153 ≤ 16 ∧
    flistMaxShift1153 = 3 ∧
    flistWeylMult1153 % 2 = 1 ∧
    0 < flistMinExpertSamples1153 ∧
    flistMinExpertSamples1153 ≤ flistMaxSamples1153 ∧
    0 < flistDampRatioPct1153 ∧
    flistDampRatioPct1153 < 100 := by
  decide

/-! ## 3. `grammar.rs` SSOT Constants & Bounds Laws (`#1153`) -/

def grammarMaxJsonSchemaRefDepth1153 : Nat := 32
def grammarSecondByteIndexMinBucket1153 : Nat := 2048
def grammarAsciiPrintableMin1153 : Nat := 0x20

/-- **Theorem 3 (`grammar_constants_valid_1153`, Issue #1153)**:
    JSON Schema `$ref` recursion bound, second-byte bucket index threshold, and printable ASCII
    floor are strictly positive and ordered (`0 < 32 < 2048`). -/
theorem grammar_constants_valid_1153 :
    0 < grammarMaxJsonSchemaRefDepth1153 ∧
    grammarMaxJsonSchemaRefDepth1153 < grammarSecondByteIndexMinBucket1153 ∧
    grammarAsciiPrintableMin1153 = 32 := by
  decide

/-! ## 4. Layer 2 `LowRustIR` Guards for `qwen4_dflash2.rs` (`#1153`) -/

def df2NonzeroLen1153Spec (n : Nat) : Bool := decide (0 < n)
def df2IdxInBounds1153Spec (idx limit : Nat) : Bool := decide (idx < limit)
def df2ExceedsLimit1153Spec (val limit : Nat) : Bool := decide (limit < val)
def df2ReachedLimit1153Spec (val limit : Nat) : Bool := decide (limit ≤ val)
def df2WithinLimit1153Spec (val limit : Nat) : Bool := decide (val ≤ limit)
def df2DimsMatch1153Spec (a b : Nat) : Bool := decide (a = b)

def irDf2NonzeroLen1153Fn : FnDecl :=
  { name := "df2_nonzero_len_1153_ir"
    doc := "Lean SSOT #1153 (qwen4_dflash2): true iff length/count is strictly positive (0 < n)."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n")) }

def irDf2IdxInBounds1153Fn : FnDecl :=
  { name := "df2_idx_in_bounds_1153_ir"
    doc := "Lean SSOT #1153 (qwen4_dflash2): true iff idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool (.lt (.var "idx") (.var "limit")) }

def irDf2ExceedsLimit1153Fn : FnDecl :=
  { name := "df2_exceeds_limit_1153_ir"
    doc := "Lean SSOT #1153 (qwen4_dflash2): true iff val > limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.lt (.var "limit") (.var "val")) }

def irDf2ReachedLimit1153Fn : FnDecl :=
  { name := "df2_reached_limit_1153_ir"
    doc := "Lean SSOT #1153 (qwen4_dflash2): true iff val >= limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.le (.var "limit") (.var "val")) }

def irDf2WithinLimit1153Fn : FnDecl :=
  { name := "df2_within_limit_1153_ir"
    doc := "Lean SSOT #1153 (qwen4_dflash2): true iff val <= limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.le (.var "val") (.var "limit")) }

def irDf2DimsMatch1153Fn : FnDecl :=
  { name := "df2_dims_match_1153_ir"
    doc := "Lean SSOT #1153 (qwen4_dflash2): true iff a == b."
    params := [("a", .u64), ("b", .u64)]
    body := .retBool (.eq (.var "a") (.var "b")) }

/-- **Theorem 4 (`ir_df2_guards_1153_exact`, Issue #1153)**:
    Exact `LowRustIR` equivalence for all `qwen4_dflash2.rs` decision guards. -/
theorem ir_df2_guards_1153_exact (a b : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "n" || s == "idx" || s == "val" || s == "a" then a
          else if s == "limit" || s == "b" then b
          else 0
        boolVal := fun _ => false }
    evalBool env (.lt (.lit 0) (.var "n")) = df2NonzeroLen1153Spec a ∧
    evalBool env (.lt (.var "idx") (.var "limit")) = df2IdxInBounds1153Spec a b ∧
    evalBool env (.lt (.var "limit") (.var "val")) = df2ExceedsLimit1153Spec a b ∧
    evalBool env (.le (.var "limit") (.var "val")) = df2ReachedLimit1153Spec a b ∧
    evalBool env (.le (.var "val") (.var "limit")) = df2WithinLimit1153Spec a b ∧
    evalBool env (.eq (.var "a") (.var "b")) = df2DimsMatch1153Spec a b := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  simp [evalBool, evalU64, h0, df2NonzeroLen1153Spec, df2IdxInBounds1153Spec,
    df2ExceedsLimit1153Spec, df2ReachedLimit1153Spec, df2WithinLimit1153Spec,
    df2DimsMatch1153Spec]

/-! ## 5. Layer 2 `LowRustIR` Guards for `flist_quant.rs` (`#1153`) -/

def flistNonzeroLen1153Spec (n : Nat) : Bool := decide (0 < n)
def flistIdxInBounds1153Spec (idx limit : Nat) : Bool := decide (idx < limit)
def flistExceedsLimit1153Spec (val limit : Nat) : Bool := decide (limit < val)
def flistReachedLimit1153Spec (val limit : Nat) : Bool := decide (limit ≤ val)
def flistWithinLimit1153Spec (val limit : Nat) : Bool := decide (val ≤ limit)
def flistDimsMatch1153Spec (a b : Nat) : Bool := decide (a = b)
def flistHalfBpwValid1153Spec (hbpw : Nat) : Bool :=
  decide (flistMinHalfBpw1153 ≤ hbpw) && decide (hbpw ≤ flistMaxHalfBpw1153)

def irFlistNonzeroLen1153Fn : FnDecl :=
  { name := "flist_nonzero_len_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff length/count is strictly positive (0 < n)."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n")) }

def irFlistIdxInBounds1153Fn : FnDecl :=
  { name := "flist_idx_in_bounds_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool (.lt (.var "idx") (.var "limit")) }

def irFlistExceedsLimit1153Fn : FnDecl :=
  { name := "flist_exceeds_limit_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff val > limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.lt (.var "limit") (.var "val")) }

def irFlistReachedLimit1153Fn : FnDecl :=
  { name := "flist_reached_limit_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff val >= limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.le (.var "limit") (.var "val")) }

def irFlistWithinLimit1153Fn : FnDecl :=
  { name := "flist_within_limit_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff val <= limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.le (.var "val") (.var "limit")) }

def irFlistDimsMatch1153Fn : FnDecl :=
  { name := "flist_dims_match_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff a == b."
    params := [("a", .u64), ("b", .u64)]
    body := .retBool (.eq (.var "a") (.var "b")) }

def irFlistHalfBpwValid1153Expr : BoolExpr :=
  .and (.le (.lit flistMinHalfBpw1153) (.var "hbpw"))
       (.le (.var "hbpw") (.lit flistMaxHalfBpw1153))

def irFlistHalfBpwValid1153Fn : FnDecl :=
  { name := "flist_half_bpw_valid_1153_ir"
    doc := "Lean SSOT #1153 (flist_quant): true iff half-bpw is within [4, 16]."
    params := [("hbpw", .u64)]
    body := .retBool irFlistHalfBpwValid1153Expr }

/-- **Theorem 5 (`ir_flist_guards_1153_exact`, Issue #1153)**:
    Exact `LowRustIR` equivalence for all `flist_quant.rs` decision guards. -/
theorem ir_flist_guards_1153_exact (a b : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "n" || s == "idx" || s == "val" || s == "a" || s == "hbpw" then a
          else if s == "limit" || s == "b" then b
          else 0
        boolVal := fun _ => false }
    evalBool env (.lt (.lit 0) (.var "n")) = flistNonzeroLen1153Spec a ∧
    evalBool env (.lt (.var "idx") (.var "limit")) = flistIdxInBounds1153Spec a b ∧
    evalBool env (.lt (.var "limit") (.var "val")) = flistExceedsLimit1153Spec a b ∧
    evalBool env (.le (.var "limit") (.var "val")) = flistReachedLimit1153Spec a b ∧
    evalBool env (.le (.var "val") (.var "limit")) = flistWithinLimit1153Spec a b ∧
    evalBool env (.eq (.var "a") (.var "b")) = flistDimsMatch1153Spec a b ∧
    evalBool env irFlistHalfBpwValid1153Expr = flistHalfBpwValid1153Spec a := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h4 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat flistMinHalfBpw1153 = flistMinHalfBpw1153 := by decide
  have h16 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat flistMaxHalfBpw1153 = flistMaxHalfBpw1153 := by decide
  simp [evalBool, evalU64, h0, h4, h16, irFlistHalfBpwValid1153Expr,
    flistNonzeroLen1153Spec, flistIdxInBounds1153Spec, flistExceedsLimit1153Spec,
    flistReachedLimit1153Spec, flistWithinLimit1153Spec, flistDimsMatch1153Spec,
    flistHalfBpwValid1153Spec]

/-! ## 6. Layer 2 `LowRustIR` Guards for `grammar.rs` (`#1153`) -/

def grammarNonzeroLen1153Spec (n : Nat) : Bool := decide (0 < n)
def grammarIdxInBounds1153Spec (idx limit : Nat) : Bool := decide (idx < limit)
def grammarExceedsLimit1153Spec (val limit : Nat) : Bool := decide (limit < val)
def grammarReachedLimit1153Spec (val limit : Nat) : Bool := decide (limit ≤ val)
def grammarWithinLimit1153Spec (val limit : Nat) : Bool := decide (val ≤ limit)
def grammarEqU641153Spec (a b : Nat) : Bool := decide (a = b)
def grammarRefDepthExceeded1153Spec (depth : Nat) : Bool :=
  decide (grammarMaxJsonSchemaRefDepth1153 < depth)
def grammarBucketUsesSecondByte1153Spec (bucketLen : Nat) : Bool :=
  decide (grammarSecondByteIndexMinBucket1153 ≤ bucketLen)
def grammarByteIsPrintable1153Spec (b : Nat) : Bool :=
  decide (grammarAsciiPrintableMin1153 ≤ b)

def irGrammarNonzeroLen1153Fn : FnDecl :=
  { name := "grammar_nonzero_len_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff slice/stack/branch length is strictly positive (0 < n)."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n")) }

def irGrammarIdxInBounds1153Fn : FnDecl :=
  { name := "grammar_idx_in_bounds_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool (.lt (.var "idx") (.var "limit")) }

def irGrammarExceedsLimit1153Fn : FnDecl :=
  { name := "grammar_exceeds_limit_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff val > limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.lt (.var "limit") (.var "val")) }

def irGrammarReachedLimit1153Fn : FnDecl :=
  { name := "grammar_reached_limit_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff val >= limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.le (.var "limit") (.var "val")) }

def irGrammarWithinLimit1153Fn : FnDecl :=
  { name := "grammar_within_limit_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff val <= limit."
    params := [("val", .u64), ("limit", .u64)]
    body := .retBool (.le (.var "val") (.var "limit")) }

def irGrammarEqU641153Fn : FnDecl :=
  { name := "grammar_eq_u64_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff a == b."
    params := [("a", .u64), ("b", .u64)]
    body := .retBool (.eq (.var "a") (.var "b")) }

def irGrammarRefDepthExceeded1153Fn : FnDecl :=
  { name := "grammar_ref_depth_exceeded_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff JSON Schema $ref recursion depth exceeds 32."
    params := [("depth", .u64)]
    body := .retBool (.lt (.lit grammarMaxJsonSchemaRefDepth1153) (.var "depth")) }

def irGrammarBucketUsesSecondByte1153Fn : FnDecl :=
  { name := "grammar_bucket_uses_second_byte_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff bucket length >= 2048 for second-byte indexing."
    params := [("bucket_len", .u64)]
    body := .retBool (.le (.lit grammarSecondByteIndexMinBucket1153) (.var "bucket_len")) }

def irGrammarByteIsPrintable1153Fn : FnDecl :=
  { name := "grammar_byte_is_printable_1153_ir"
    doc := "Lean SSOT #1153 (grammar): true iff JSON string byte >= 0x20 (not an unescaped control char)."
    params := [("b", .u64)]
    body := .retBool (.le (.lit grammarAsciiPrintableMin1153) (.var "b")) }

/-- **Theorem 6 (`ir_grammar_guards_1153_exact`, Issue #1153)**:
    Exact `LowRustIR` equivalence for all `grammar.rs` decision guards. -/
theorem ir_grammar_guards_1153_exact (a b : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "n" || s == "idx" || s == "val" || s == "a" || s == "depth" || s == "bucket_len" then a
          else if s == "limit" || s == "b" then b
          else 0
        boolVal := fun _ => false }
    evalBool env (.lt (.lit 0) (.var "n")) = grammarNonzeroLen1153Spec a ∧
    evalBool env (.lt (.var "idx") (.var "limit")) = grammarIdxInBounds1153Spec a b ∧
    evalBool env (.lt (.var "limit") (.var "val")) = grammarExceedsLimit1153Spec a b ∧
    evalBool env (.le (.var "limit") (.var "val")) = grammarReachedLimit1153Spec a b ∧
    evalBool env (.le (.var "val") (.var "limit")) = grammarWithinLimit1153Spec a b ∧
    evalBool env (.eq (.var "a") (.var "b")) = grammarEqU641153Spec a b ∧
    evalBool env (.lt (.lit grammarMaxJsonSchemaRefDepth1153) (.var "depth")) = grammarRefDepthExceeded1153Spec a ∧
    evalBool env (.le (.lit grammarSecondByteIndexMinBucket1153) (.var "bucket_len")) = grammarBucketUsesSecondByte1153Spec a ∧
    evalBool env (.le (.lit grammarAsciiPrintableMin1153) (.var "b")) = grammarByteIsPrintable1153Spec b := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h32 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat grammarMaxJsonSchemaRefDepth1153 = grammarMaxJsonSchemaRefDepth1153 := by decide
  have h2048 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat grammarSecondByteIndexMinBucket1153 = grammarSecondByteIndexMinBucket1153 := by decide
  have hAsc : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat grammarAsciiPrintableMin1153 = grammarAsciiPrintableMin1153 := by decide
  simp [evalBool, evalU64, h0, h32, h2048, hAsc,
    grammarNonzeroLen1153Spec, grammarIdxInBounds1153Spec, grammarExceedsLimit1153Spec,
    grammarReachedLimit1153Spec, grammarWithinLimit1153Spec, grammarEqU641153Spec,
    grammarRefDepthExceeded1153Spec, grammarBucketUsesSecondByte1153Spec,
    grammarByteIsPrintable1153Spec]

def grammarMaxJsonSchemaDepth1238 : Nat := 64

def irGrammarSchemaDepthExceeded1238Fn : FnDecl :=
  { name := "grammar_schema_depth_exceeded_1238_ir"
    doc := "Lean SSOT #1238 (grammar): true iff JSON Schema recursion depth exceeds 64."
    params := [("depth", .u64)]
    body := .retBool (.lt (.lit grammarMaxJsonSchemaDepth1238) (.var "depth")) }

def irShardNameSafe1238Fn : FnDecl :=
  { name := "shard_name_is_safe_1238_ir"
    doc := "Lean SSOT #1238 (safetensors): true iff shard name is non-empty, has no NUL/backslash, and every path component is Normal."
    params := [("non_empty", .bool), ("no_nul", .bool), ("no_backslash", .bool), ("all_normal", .bool)]
    body := .retBool (.and (.and (.var "non_empty") (.var "no_nul")) (.and (.var "no_backslash") (.var "all_normal"))) }

theorem ir_hardening_guards_1238_exact (depth : Nat) (nonEmpty noNul noBackslash allNormal : Bool) :
    evalBool { u64Val := fun s => if s == "depth" then depth else 0, boolVal := fun _ => false }
      (.lt (.lit grammarMaxJsonSchemaDepth1238) (.var "depth")) = decide (64 < depth) ∧
    evalBool { u64Val := fun _ => 0, boolVal := fun s =>
        match s with
        | "non_empty" => nonEmpty
        | "no_nul" => noNul
        | "no_backslash" => noBackslash
        | "all_normal" => allNormal
        | _ => false }
      (.and (.and (.var "non_empty") (.var "no_nul")) (.and (.var "no_backslash") (.var "all_normal")))
      = ((nonEmpty && noNul) && (noBackslash && allNormal)) := by
  have h64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat grammarMaxJsonSchemaDepth1238 = 64 := by decide
  simp [evalBool, evalU64, h64]

/-! ## 7. Issue #1337: Fail-Closed JSON Schema Unsupported Constraint SSOT (`basalt#3897`) -/

/-- Supported structural and annotation JSON Schema keywords handled by `grammar.rs`. -/
def grammarSupportedSchemaKeywords1337 : List String :=
  [ "$schema", "$id", "$defs", "definitions", "$ref", "$comment"
  , "title", "description", "default", "examples"
  , "const", "enum", "anyOf", "oneOf", "type"
  , "properties", "required", "additionalProperties", "items" ]

/-- Single-source-of-truth list of JSON Schema constraint keywords that `grammar.rs`
    cannot currently enforce in its DFA/bitset compiler and MUST reject fail-closed
    (HTTP 400) rather than silently degrading to `String` or `AnyJsonObject` (`#1337`). -/
def grammarUnsupportedConstraintKeywords1337 : List String :=
  [ "pattern", "minLength", "maxLength", "format", "contentEncoding", "contentMediaType"
  , "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"
  , "minItems", "maxItems", "uniqueItems", "prefixItems", "contains", "minContains", "maxContains"
  , "minProperties", "maxProperties", "patternProperties", "propertyNames"
  , "dependentRequired", "dependentSchemas", "dependencies"
  , "unevaluatedProperties", "unevaluatedItems"
  , "allOf", "not", "if", "then", "else" ]

/-- Spec predicate: a JSON Schema node must be rejected fail-closed iff it contains at least one
    unsupported constraint keyword OR a non-empty `additionalProperties` sub-schema object. -/
def grammarRejectUnsupported1337Spec (unsupportedCount : Nat) (nonEmptyAddlPropsObj : Bool) : Bool :=
  decide (0 < unsupportedCount) || nonEmptyAddlPropsObj

def irGrammarRejectUnsupported1337Expr : BoolExpr :=
  .or (.lt (.lit 0) (.var "unsupported_count")) (.var "non_empty_addl_props_obj")

def irGrammarRejectUnsupported1337Fn : FnDecl :=
  { name := "grammar_reject_unsupported_constraint_1337_ir"
    doc := "Lean SSOT #1337: fail-closed reject when unsupported JSON Schema constraints or non-empty additionalProperties sub-schema are present."
    params := [("unsupported_count", .u64), ("non_empty_addl_props_obj", .bool)]
    body := .retBool irGrammarRejectUnsupported1337Expr }

/-- Supported and unsupported JSON Schema keyword sets are strictly disjoint and duplicate-free (`#1337`). -/
theorem grammar_schema_keywords_disjoint_and_nodup_1337 :
    grammarSupportedSchemaKeywords1337.Nodup ∧
    grammarUnsupportedConstraintKeywords1337.Nodup ∧
    grammarUnsupportedConstraintKeywords1337.all (fun k => !grammarSupportedSchemaKeywords1337.contains k) = true ∧
    grammarUnsupportedConstraintKeywords1337.length = 32 := by
  decide

/-- Fail-closed non-degradation theorem (`#1337`): any schema node with `unsupportedCount > 0`
    or a non-empty `additionalProperties` object sub-schema is strictly rejected (`true`),
    while clean supported nodes (`0`, `false`) are strictly admitted (`false`). -/
theorem grammar_unsupported_constraint_fail_closed_1337
    (unsupportedCount : Nat) (nonEmptyAddlPropsObj : Bool) :
    (0 < unsupportedCount → grammarRejectUnsupported1337Spec unsupportedCount nonEmptyAddlPropsObj = true) ∧
    (nonEmptyAddlPropsObj = true → grammarRejectUnsupported1337Spec unsupportedCount nonEmptyAddlPropsObj = true) ∧
    (unsupportedCount = 0 → nonEmptyAddlPropsObj = false →
      grammarRejectUnsupported1337Spec unsupportedCount nonEmptyAddlPropsObj = false) := by
  unfold grammarRejectUnsupported1337Spec
  refine ⟨fun h => ?_, fun h => ?_, fun h0 hf => ?_⟩
  · simp [h]
  · simp [h]
  · simp [h0, hf]

/-- Exact `LowRustIR` soundness for `grammar_reject_unsupported_constraint_1337_ir` (`#1337`). -/
theorem ir_grammar_reject_unsupported_1337_exact
    (unsupportedCount : Nat) (nonEmptyAddlPropsObj : Bool) :
    evalBool
      { u64Val := fun s => if s == "unsupported_count" then unsupportedCount else 0
        boolVal := fun s => if s == "non_empty_addl_props_obj" then nonEmptyAddlPropsObj else false }
      irGrammarRejectUnsupported1337Expr =
    grammarRejectUnsupported1337Spec unsupportedCount nonEmptyAddlPropsObj := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  simp [irGrammarRejectUnsupported1337Expr, grammarRejectUnsupported1337Spec, evalBool, evalU64, h0]

def dflash2FlistGrammarSsot1153Fns : List FnDecl :=
  [ irDf2NonzeroLen1153Fn
  , irDf2IdxInBounds1153Fn
  , irDf2ExceedsLimit1153Fn
  , irDf2ReachedLimit1153Fn
  , irDf2WithinLimit1153Fn
  , irDf2DimsMatch1153Fn
  , irFlistNonzeroLen1153Fn
  , irFlistIdxInBounds1153Fn
  , irFlistExceedsLimit1153Fn
  , irFlistReachedLimit1153Fn
  , irFlistWithinLimit1153Fn
  , irFlistDimsMatch1153Fn
  , irFlistHalfBpwValid1153Fn
  , irGrammarNonzeroLen1153Fn
  , irGrammarIdxInBounds1153Fn
  , irGrammarExceedsLimit1153Fn
  , irGrammarReachedLimit1153Fn
  , irGrammarWithinLimit1153Fn
  , irGrammarEqU641153Fn
  , irGrammarRefDepthExceeded1153Fn
  , irGrammarBucketUsesSecondByte1153Fn
  , irGrammarByteIsPrintable1153Fn
  , irGrammarSchemaDepthExceeded1238Fn
  , irShardNameSafe1238Fn
  , irGrammarRejectUnsupported1337Fn ]

end LeanSonic.Proofs.Dflash2FlistGrammarSsot1153
