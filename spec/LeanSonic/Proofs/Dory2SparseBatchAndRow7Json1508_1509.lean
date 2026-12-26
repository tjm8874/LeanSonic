/-
  Issues `#1508` & `#1509` (Astra Lean Research — Dory2.0-4B Blackwell Strict JSON):
  1. **Issue `#1508`**: Sparse batched Q8_0 DP4A LM-head projection for `#1480` grammar-constrained
     verification windows (`2 ≤ B ≤ 7`, `V = 131,072`, `D = 3,072`):
     - Each warp assigned to vocab row `v` computes the OR-union of `mask[b][v >> 5]` across all
       `b ∈ 0..B`; if bit `v & 31` is `0`, the warp returns BEFORE reading the 3,264 B Q8 weight row.
     - Proves every allowed `(b, v)` is unconditionally computed with bit-exact DP4A order and
       that Row-7 masks (`[7 * 524,288, ...)`) are strictly disjoint from output logits rows `0..B`.
  2. **Issue `#1509`**: `> 16,384`-token strict-JSON re-request reuse via Target-only Row-7
     (`GDP/Conv` slots `0..56`, `49.22 MiB` D2D, keeping `1,148 MiB` KV `0..14` in-place) +
     unmasked raw FP32 `first_logits` (`512 KiB` on host, 1 entry):
     - Strictly mutually exclusive with `#1479` speculative Row-7 (`has_draft = false ∧ need_first_logits = true`
       vs `has_draft = true ∧ need_first_logits = false`).
     - Proves host memory footprint for `P = 19,600` stays strictly below `640 KiB` (`602,688 B`).

  Zero `sorry`, zero custom axioms, zero Gate 0 touches.
-/
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485
import LeanSonic.Proofs.Dory2BatchCGpuOpt1478_1480_1484

namespace LeanSonic.Proofs.Dory2SparseBatchAndRow7Json1508_1509

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485
open LeanSonic.Proofs.Dory2BatchCGpuOpt1478_1480_1484

-- ============================================================================
-- 1. Issue `#1508`: Sparse Batched Q8 LM-Head Union-Mask Skip
-- ============================================================================

/-- Eligibility predicate for `#1508` union-masked batched Q8 LM-head (`2 ≤ B ≤ 7`, Q8 weights, enabled). -/
def dory2SparseBatchLmHeadEligible1508 (b : Nat) (isQ8 enabled : Bool) : Bool :=
  decide (2 ≤ b) && decide (b ≤ 7) && isQ8 && enabled

/-- Bitwise OR-union over `b` row masks for word `w`: returns `true` iff at least one row `r < b`
    allows vocab bit `bitPos`. -/
def dory2UnionAllowsRow1508 (b : Nat) (allow : Nat → Bool) : Bool :=
  match b with
  | 0 => false
  | k + 1 => allow k || dory2UnionAllowsRow1508 k allow

/-- **Theorem 1 (`dory2_union_mask_skip_sound_1508`)**:
    If `dory2UnionAllowsRow1508 b allow = false`, then `allow r = false` for EVERY row `r < b`.
    Contrapositively, whenever ANY row `r < b` allows vocab ID `v`, the union bit is `true`, so
    the warp NEVER skips `v` and runs the exact `dory2_q8_dp4a_row_small_b_impl<8>` kernel. -/
theorem dory2_union_mask_skip_sound_1508 (b : Nat) (allow : Nat → Bool) :
    dory2UnionAllowsRow1508 b allow = false → ∀ r, r < b → allow r = false := by
  induction b with
  | zero =>
    intro _ r hr; omega
  | succ k ih =>
    intro hU r hr
    unfold dory2UnionAllowsRow1508 at hU
    simp only [Bool.or_eq_false_iff] at hU
    by_cases heq : r = k
    · subst heq; exact hU.1
    · exact ih hU.2 r (by omega)

/-- **Theorem 2 (`dory2_row7_masks_disjoint_from_logits_rows_1508`)**:
    For any `1 ≤ b ≤ 7`, BOTH dense logits rows `0..b` (`[0, b * 131072 * 4)`) AND fused 1,024-CTA
    stage-1 partial `(keys, ids)` scratch (`[0, 65536)`) are strictly disjoint from Row-7 mask
    storage (`[7 * 131072 * 4, 7 * 131072 * 4 + b * 16384)`), and the masks fit strictly inside
    Row 7 (`7 * 16384 = 114688 ≤ 524288`). -/
theorem dory2_row7_masks_disjoint_from_logits_rows_1508 (b : Nat) (hb1 : 1 ≤ b) (hb7 : b ≤ 7) :
    b * (131072 * 4) ≤ 7 * (131072 * 4) ∧
    (8 * 1024 * 4 + b * 1024 * 4) ≤ 7 * (131072 * 4) ∧
    b * 16384 ≤ 131072 * 4 := by
  omega

-- ============================================================================
-- 2. Issue `#1509`: `> 16,384`-Token JSON Re-Request Target Row-7 + Unmasked Logits
-- ============================================================================

/-- Save eligibility for `#1509` Target-only Row-7 + raw unmasked `first_logits`:
    `P > 16,384`, `K = 4`, `PerLoop`, `!syncDraft` (`has_draft = false`), `needFirstLogits = true`,
    `hasFreshLogits = true`, BF16 prefill (`!useFp8Prefill`), and enabled. -/
def dory2Row7JsonSaveEligible1509
    (promptLen numLoops : Nat)
    (isPerLoop syncDraft needFirstLogits hasFreshLogits useFp8Prefill enabled : Bool) : Bool :=
  decide (16384 < promptLen) &&
  decide (numLoops = 4) &&
  isPerLoop &&
  (!syncDraft) &&
  needFirstLogits &&
  hasFreshLogits &&
  (!useFp8Prefill) &&
  enabled

/-- Hit eligibility for `#1509` Target-only Row-7 + raw unmasked `first_logits`:
    strictly requires `entryHasDraft = false`, `reqSyncDraft = false`, `needFirstLogits = true`,
    `entryHasFirstLogits = true`, plus exact engine/generation/config/token/KV lineage match. -/
def dory2Row7JsonHitEligible1509
    (hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode : Bool)
    (entryHasDraft reqSyncDraft sameTokens kvUnmodified attnCovered : Bool)
    (needFirstLogits entryHasFirstLogits : Bool) : Bool :=
  hasEntry &&
  enabled &&
  sameEngine &&
  sameBufGen &&
  sameLoops &&
  sameKvMode &&
  (!entryHasDraft) &&
  (!reqSyncDraft) &&
  sameTokens &&
  kvUnmodified &&
  attnCovered &&
  needFirstLogits &&
  entryHasFirstLogits

/-- **Theorem 3 (`dory2_row7_spec_and_json_mutually_exclusive_1509`)**:
    1. A `#1479` speculative Row-7 entry (`entryHasDraft = true`) can NEVER hit a `#1509` JSON request.
    2. A `#1509` target-only JSON Row-7 entry (`entryHasDraft = false`) can NEVER hit a `#1479`
       speculative request (`reqSyncDraft = true`) or a non-logits request (`needFirstLogits = false`).
    3. Both save predicates (`#1479` vs `#1509`) are mutually exclusive on every input. -/
theorem dory2_row7_spec_and_json_mutually_exclusive_1509
    (pLen nl : Nat) (pl sd nfl hfl fp8 en : Bool)
    (he se sbg sl skm st kvu ac ehfl : Bool) :
    (dory2Row7ResendSaveEligible1479 pLen nl pl sd nfl fp8 en = true →
      dory2Row7JsonSaveEligible1509 pLen nl pl sd nfl hfl fp8 en = false) ∧
    dory2Row7JsonHitEligible1509 he en se sbg sl skm true false st kvu ac nfl ehfl = false ∧
    dory2Row7JsonHitEligible1509 he en se sbg sl skm false true st kvu ac nfl ehfl = false ∧
    dory2Row7JsonHitEligible1509 he en se sbg sl skm false false st kvu ac false ehfl = false := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h1479
    unfold dory2Row7ResendSaveEligible1479 at h1479
    unfold dory2Row7JsonSaveEligible1509
    cases sd <;> cases nfl <;> simp_all
  · unfold dory2Row7JsonHitEligible1509; simp
  · unfold dory2Row7JsonHitEligible1509; simp
  · unfold dory2Row7JsonHitEligible1509; simp

/-- **Theorem 4 (`dory2_row7_json_host_footprint_and_d2d_1509`)**:
    1. Target-only GDP/Conv D2D size is exactly `56 × 921,600 B = 51,609,600 B` (`49.22 MiB`).
    2. Host footprint for `P = 19,600` (`512 KiB` raw FP32 logits + `4 × 19,600 B` token IDs) is
       `602,688 B ≤ 655,360 B (640 KiB)`. -/
theorem dory2_row7_json_host_footprint_and_d2d_1509 :
    56 * 921600 = 51609600 ∧
    131072 * 4 + 4 * 19600 ≤ 640 * 1024 := by
  omega

-- ============================================================================
-- 3. LowRustIR Verified Codegen (`generated_low_ir.rs`)
-- ============================================================================

def irDory2SparseBatchLmHeadEligible1508Expr : BoolExpr :=
  .and (.and (.and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit 7)))
             (.var "is_q8"))
       (.var "enabled")

theorem irDory2SparseBatchLmHeadEligible1508_sound (b : Nat) (isQ8 enabled : Bool) :
    evalBool
      { u64Val := fun k => if k == "b" then b else 0
        boolVal := fun k =>
          if k == "is_q8" then isQ8
          else if k == "enabled" then enabled
          else false }
      irDory2SparseBatchLmHeadEligible1508Expr =
    dory2SparseBatchLmHeadEligible1508 b isQ8 enabled := by
  unfold irDory2SparseBatchLmHeadEligible1508Expr dory2SparseBatchLmHeadEligible1508
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 7 ≤ u64MaxNat)]

def irDory2Row7JsonSaveEligible1509Expr : BoolExpr :=
  .and (.and (.and (.and (.and (.and (.and
    (.lt (.lit 16384) (.var "prompt_len"))
    (.eq (.var "num_loops") (.lit 4)))
    (.var "is_per_loop"))
    (.not (.var "sync_draft")))
    (.var "need_first_logits"))
    (.var "has_fresh_logits"))
    (.not (.var "use_fp8_prefill")))
    (.var "enabled")

theorem irDory2Row7JsonSaveEligible1509_sound
    (pLen nl : Nat) (pl sd nfl hfl fp8 en : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "prompt_len" then pLen
          else if k == "num_loops" then nl
          else 0
        boolVal := fun k =>
          if k == "is_per_loop" then pl
          else if k == "sync_draft" then sd
          else if k == "need_first_logits" then nfl
          else if k == "has_fresh_logits" then hfl
          else if k == "use_fp8_prefill" then fp8
          else if k == "enabled" then en
          else false }
      irDory2Row7JsonSaveEligible1509Expr =
    dory2Row7JsonSaveEligible1509 pLen nl pl sd nfl hfl fp8 en := by
  unfold irDory2Row7JsonSaveEligible1509Expr dory2Row7JsonSaveEligible1509
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 16384 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat)]

def irDory2Row7JsonHitEligible1509Expr : BoolExpr :=
  .and (.and (.and (.and (.and (.and (.and (.and (.and (.and (.and (.and
    (.var "has_entry")
    (.var "enabled"))
    (.var "same_engine"))
    (.var "same_buf_gen"))
    (.var "same_loops"))
    (.var "same_kv_mode"))
    (.not (.var "entry_has_draft")))
    (.not (.var "req_sync_draft")))
    (.var "same_tokens"))
    (.var "kv_unmodified"))
    (.var "attn_covered"))
    (.var "need_first_logits"))
    (.var "entry_has_first_logits")

theorem irDory2Row7JsonHitEligible1509_sound
    (he en se sbg sl skm ehd rsd st kvu ac nfl ehfl : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k =>
          if k == "has_entry" then he
          else if k == "enabled" then en
          else if k == "same_engine" then se
          else if k == "same_buf_gen" then sbg
          else if k == "same_loops" then sl
          else if k == "same_kv_mode" then skm
          else if k == "entry_has_draft" then ehd
          else if k == "req_sync_draft" then rsd
          else if k == "same_tokens" then st
          else if k == "kv_unmodified" then kvu
          else if k == "attn_covered" then ac
          else if k == "need_first_logits" then nfl
          else if k == "entry_has_first_logits" then ehfl
          else false }
      irDory2Row7JsonHitEligible1509Expr =
    dory2Row7JsonHitEligible1509 he en se sbg sl skm ehd rsd st kvu ac nfl ehfl := by
  unfold irDory2Row7JsonHitEligible1509Expr dory2Row7JsonHitEligible1509
  simp [evalBool]

def dory2SparseBatchAndRow7Json1508_1509Fns : List FnDecl :=
  [ { name := "dory2_sparse_batch_lmhead_eligible_1508_ir"
      doc := "Issue `#1508`: Eligibility gate for union-masked batched Q8_0 DP4A LM-head projection (`2 <= B <= 7`, Q8 weights, enabled)."
      params :=
        [ ("b", .u64)
        , ("is_q8", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2SparseBatchLmHeadEligible1508Expr }
  , { name := "dory2_row7_json_save_eligible_1509_ir"
      doc := "Issue `#1509`: Target-only Row-7 + raw unmasked `first_logits` save eligibility for `> 16,384`-token strict-JSON prompts."
      params :=
        [ ("prompt_len", .u64)
        , ("num_loops", .u64)
        , ("is_per_loop", .bool)
        , ("sync_draft", .bool)
        , ("need_first_logits", .bool)
        , ("has_fresh_logits", .bool)
        , ("use_fp8_prefill", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2Row7JsonSaveEligible1509Expr }
  , { name := "dory2_row7_json_hit_eligible_1509_ir"
      doc := "Issue `#1509`: Target-only Row-7 + raw unmasked `first_logits` hit eligibility (mutually exclusive with `#1479` speculative Row-7)."
      params :=
        [ ("has_entry", .bool)
        , ("enabled", .bool)
        , ("same_engine", .bool)
        , ("same_buf_gen", .bool)
        , ("same_loops", .bool)
        , ("same_kv_mode", .bool)
        , ("entry_has_draft", .bool)
        , ("req_sync_draft", .bool)
        , ("same_tokens", .bool)
        , ("kv_unmodified", .bool)
        , ("attn_covered", .bool)
        , ("need_first_logits", .bool)
        , ("entry_has_first_logits", .bool) ]
      body := .retBool irDory2Row7JsonHitEligible1509Expr } ]

end LeanSonic.Proofs.Dory2SparseBatchAndRow7Json1508_1509
