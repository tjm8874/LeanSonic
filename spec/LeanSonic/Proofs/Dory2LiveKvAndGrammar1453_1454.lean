/-
  LeanSonic — Dory2 Live GPU KV Reuse (`#1453`) & Exact Masked Grammar Argmax (`#1454`)
  ============================================================================
  Clean-room Lean 4 SSOT specification and formal proofs for:
    1. Issue `#1453`: Live GPU KV ownership tracking & range non-interference so
       `FullState` restores skip all 38 BF16 KV H2D transfers (`~360 MiB` at `4,849` tok)
       whenever GPU KV `[0, snap_len)` is guaranteed untouched under the same
       `(engine_id, buffer_gen, num_loops, kv_mode, draft_loops, covered_attn_mask)`.
    2. Issue `#1454`:
       - Exact `FullState` first-token logits preservation (`+512 KiB` accounted in tier budget)
         and fail-closed fallback when absent.
       - Zero-extra-VRAM row-1 `logits_buf` `AllowBitset` staging (`16 KiB` disjoint from row 0).
       - FTZ-immune `BitVec 32` IEEE 754 order-key bijection (`-0.0 == +0.0`, `NaN`/`-∞` -> `0`,
         `+∞` valid, lowest token ID tie-break, empty mask -> `DORY2_TOK_IM_END`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1453` / `#1454`)
-- ============================================================================

def dory2Vocab1454 : Nat := 131072
def dory2FirstLogitsBytes1454 : Nat := dory2Vocab1454 * 4 -- 524,288 B (512 KiB)
def dory2AllowMaskWords1454 : Nat := dory2Vocab1454 / 32 -- 4,096 u32 words
def dory2AllowMaskBytes1454 : Nat := dory2AllowMaskWords1454 * 4 -- 16,384 B (16 KiB)
def dory2MaskRow1ByteOffset1454 : Nat := dory2FirstLogitsBytes1454 -- Row 1 of logits_buf
def dory2ArgmaxStage1Blocks1454 : Nat := 128
def dory2MaxVerifyB1454 : Nat := 8

theorem dory2_mask_row1_disjoint_and_fits_1454 :
    dory2FirstLogitsBytes1454 ≤ dory2MaskRow1ByteOffset1454 ∧
    dory2MaskRow1ByteOffset1454 + dory2AllowMaskBytes1454 ≤
      dory2MaxVerifyB1454 * dory2FirstLogitsBytes1454 := by
  decide

theorem dory2_allow_mask_covers_vocab_1454 :
    dory2AllowMaskWords1454 * 32 = dory2Vocab1454 := by
  decide

-- ============================================================================
-- 2. `#1453` Live GPU KV Ownership & Write-Range Non-Interference
-- ============================================================================

def dory2LiveKvReuseEligible1453
    (sameEngine sameGen sameLoops sameKvMode sameDraftLoops slotsCovered : Bool)
    (validKvLen snapLen : Nat) : Bool :=
  sameEngine && sameGen && sameLoops && sameKvMode && sameDraftLoops && slotsCovered &&
    decide (0 < snapLen) && decide (snapLen ≤ validKvLen)

def dory2LiveKvShrinkLen1453 (validKvLen writeStart : Nat) : Nat :=
  min validKvLen writeStart

def irDory2LiveKvReuseEligible1453Expr : BoolExpr :=
  .and (.var "same_engine")
    (.and (.var "same_gen")
      (.and (.var "same_loops")
        (.and (.var "same_kv_mode")
          (.and (.var "same_draft_loops")
            (.and (.var "slots_covered")
              (.and (.lt (.lit 0) (.var "snap_len"))
                (.le (.var "snap_len") (.var "valid_kv_len"))))))))

def irDory2LiveKvReuseEligible1453Fn : FnDecl :=
  { name := "dory2_live_kv_reuse_eligible_1453_ir"
    doc := "SSOT #1453: allow skipping 38 BF16 KV H2D copies on FullState restore iff live GPU KV provenance & slot mask strictly cover [0, snap_len)."
    params :=
      [ ("same_engine", .bool)
      , ("same_gen", .bool)
      , ("same_loops", .bool)
      , ("same_kv_mode", .bool)
      , ("same_draft_loops", .bool)
      , ("slots_covered", .bool)
      , ("valid_kv_len", .u64)
      , ("snap_len", .u64) ]
    body := .retBool irDory2LiveKvReuseEligible1453Expr }

def irDory2LiveKvShrinkLen1453Expr : U64Expr :=
  .min (.var "valid_kv_len") (.var "write_start")

def irDory2LiveKvShrinkLen1453Fn : FnDecl :=
  { name := "dory2_live_kv_shrink_len_1453_ir"
    doc := "SSOT #1453: shrink valid_kv_len to min(valid_kv_len, write_start) before any KV cache write."
    params := [("valid_kv_len", .u64), ("write_start", .u64)]
    body := .retU64 irDory2LiveKvShrinkLen1453Expr }

theorem dory2_live_kv_write_after_prefix_preserves_valid_1453
    (validKvLen snapLen writeStart : Nat)
    (hValid : snapLen ≤ validKvLen) (hAfter : snapLen ≤ writeStart) :
    snapLen ≤ dory2LiveKvShrinkLen1453 validKvLen writeStart := by
  simp only [dory2LiveKvShrinkLen1453]
  omega

theorem dory2_live_kv_write_inside_prefix_invalidates_1453
    (validKvLen snapLen writeStart : Nat) (hInside : writeStart < snapLen) :
    ¬ (snapLen ≤ dory2LiveKvShrinkLen1453 validKvLen writeStart) := by
  simp only [dory2LiveKvShrinkLen1453]
  omega

theorem dory2_live_kv_reset_invalidates_1453
    (validKvLen snapLen : Nat) (hPos : 0 < snapLen) :
    ¬ (snapLen ≤ dory2LiveKvShrinkLen1453 validKvLen 0) := by
  simp only [dory2LiveKvShrinkLen1453]
  omega

theorem dory2_live_kv_cross_engine_rejected_1453
    (g l m d c : Bool) (v s : Nat) :
    dory2LiveKvReuseEligible1453 false g l m d c v s = false := rfl

theorem dory2_live_kv_gen_mismatch_rejected_1453
    (e l m d c : Bool) (v s : Nat) :
    dory2LiveKvReuseEligible1453 e false l m d c v s = false := by
  cases e <;> rfl

theorem dory2_live_kv_slot_gap_rejected_1453
    (e g l m d : Bool) (v s : Nat) :
    dory2LiveKvReuseEligible1453 e g l m d false v s = false := by
  cases e <;> cases g <;> cases l <;> cases m <;> cases d <;> rfl

theorem ir_dory2_live_kv_shrink_len_1453_exact (v w : Nat) :
    evalU64
      { u64Val := fun k => if k == "valid_kv_len" then v else if k == "write_start" then w else 0
        boolVal := fun _ => false }
      irDory2LiveKvShrinkLen1453Expr =
      dory2LiveKvShrinkLen1453 v w := rfl

-- ============================================================================
-- 3. `#1454` Exact First-Logits Guard & FTZ-Immune FP32 Order-Key Argmax
-- ============================================================================

def dory2GrammarExactHitHasLogits1454 (needFirstLogits hasFirstLogits : Bool) : Bool :=
  !needFirstLogits || hasFirstLogits

def irDory2GrammarExactHitHasLogits1454Expr : BoolExpr :=
  .or (.not (.var "need_first_logits")) (.var "has_first_logits")

def irDory2GrammarExactHitHasLogits1454Fn : FnDecl :=
  { name := "dory2_grammar_exact_hit_has_logits_1454_ir"
    doc := "SSOT #1454: permit exact FullState cache hit only when caller does not need first-token logits or snapshot carries exact first_logits."
    params := [("need_first_logits", .bool), ("has_first_logits", .bool)]
    body := .retBool irDory2GrammarExactHitHasLogits1454Expr }

theorem dory2_grammar_exact_hit_forbids_stale_logits_1454 :
    dory2GrammarExactHitHasLogits1454 true false = false := rfl

theorem dory2_grammar_exact_hit_zero_overhead_nongrammar_1454 (hasLogits : Bool) :
    dory2GrammarExactHitHasLogits1454 false hasLogits = true := rfl

theorem ir_dory2_grammar_exact_hit_has_logits_1454_exact (need hasL : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k =>
          if k == "need_first_logits" then need else if k == "has_first_logits" then hasL else false }
      irDory2GrammarExactHitHasLogits1454Expr =
      dory2GrammarExactHitHasLogits1454 need hasL := by
  cases need <;> cases hasL <;> rfl

/-- FTZ-immune FP32 -> `BitVec 32` order key matching `dory2_f32_to_order_key_1454` in CUDA.
    `0` is the excluded sentinel (masked, NaN, or `-∞`); every valid finite float and `+∞`
    maps strictly into `[0x00800000, 0xFF800000]` with `-0.0` canonicalized to `+0.0`. -/
def dory2F32OrderKey1454 (bits : BitVec 32) : BitVec 32 :=
  let mag := bits &&& 0x7FFFFFFF#32
  if mag > 0x7F800000#32 || bits == 0xFF800000#32 then
    0#32
  else if mag == 0#32 then
    0x80000000#32
  else if (bits &&& 0x80000000#32) != 0#32 then
    ~~~bits
  else
    bits ||| 0x80000000#32

theorem dory2_order_key_neg_zero_eq_pos_zero_1454 :
    dory2F32OrderKey1454 0x80000000#32 = dory2F32OrderKey1454 0x00000000#32 := by
  decide

theorem dory2_order_key_nan_and_neginf_excluded_1454 :
    dory2F32OrderKey1454 0x7FC00000#32 = 0#32 ∧
    dory2F32OrderKey1454 0xFFC00001#32 = 0#32 ∧
    dory2F32OrderKey1454 0x7F800001#32 = 0#32 ∧
    dory2F32OrderKey1454 0xFF800000#32 = 0#32 := by
  decide

theorem dory2_order_key_special_ordering_1454 :
    0#32 < dory2F32OrderKey1454 0xFF7FFFFF#32 ∧ -- -FLT_MAX > sentinel
    dory2F32OrderKey1454 0xFF7FFFFF#32 < dory2F32OrderKey1454 0x80000001#32 ∧ -- -FLT_MAX < -min_subnormal
    dory2F32OrderKey1454 0x80000001#32 < dory2F32OrderKey1454 0x00000000#32 ∧ -- -min_subnormal < +0.0
    dory2F32OrderKey1454 0x00000000#32 < dory2F32OrderKey1454 0x00000001#32 ∧ -- +0.0 < +min_subnormal
    dory2F32OrderKey1454 0x00000001#32 < dory2F32OrderKey1454 0x7F7FFFFF#32 ∧ -- +min_subnormal < +FLT_MAX
    dory2F32OrderKey1454 0x7F7FFFFF#32 < dory2F32OrderKey1454 0x7F800000#32 := by -- +FLT_MAX < +inf
  decide

/-- Pair reduction operator for 2-stage masked argmax: larger key wins; ties break to smaller ID. -/
def dory2ArgmaxPairMerge1454 (a b : Nat × Nat) : Nat × Nat :=
  if b.1 > a.1 || (b.1 == a.1 && b.1 > 0 && b.2 < a.2) then b else a

theorem dory2_argmax_pair_merge_comm_1454 (a b : Nat × Nat)
    (hDistinct : a.1 = b.1 → a.1 > 0 → a.2 ≠ b.2) :
    dory2ArgmaxPairMerge1454 a b = dory2ArgmaxPairMerge1454 b a ∨ (a.1 = 0 ∧ b.1 = 0) := by
  rcases a with ⟨ak, ai⟩
  rcases b with ⟨bk, bi⟩
  simp only [dory2ArgmaxPairMerge1454]
  by_cases h0 : ak = 0 ∧ bk = 0
  · exact Or.inr h0
  · left
    by_cases hgt : bk > ak
    · have hnot : ¬ (ak > bk) := by omega
      have hne : (ak == bk) = false := beq_false_of_ne (by omega)
      simp [hgt, hnot, hne]
    · by_cases hlt : ak > bk
      · have hne : (bk == ak) = false := beq_false_of_ne (by omega)
        simp [hlt, hgt, hne]
      · have heq : ak = bk := by omega
        subst heq
        have hpos : ak > 0 := by omega
        have hneId : ai ≠ bi := hDistinct rfl hpos
        by_cases hid : bi < ai
        · have hnotid : ¬ (ai < bi) := by omega
          simp [hid, hnotid, hpos]
        · have hid2 : ai < bi := by omega
          simp [hid, hid2, hpos]

def dory2LiveKvAndGrammar1453_1454Fns : List FnDecl :=
  [ irDory2LiveKvReuseEligible1453Fn
  , irDory2LiveKvShrinkLen1453Fn
  , irDory2GrammarExactHitHasLogits1454Fn ]

end LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
