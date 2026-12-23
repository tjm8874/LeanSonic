/-
  LeanSonic — Self-SSOT % Audit #18: Multi-Slot Continuous Batching & Bounded-KV Cluster (`#1403`)
  ================================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) covering the
  4-file Multi-Slot Continuous Batching & Bounded-KV cluster:
    1. `crates/leansonic-core/src/basin_kv.rs` (`BasinKV` / `AuthorityKV` / `Nvfp4QsaBasinStore`)
    2. `crates/leansonic-cli/src/multiseq.rs` (Solo/Interleaved/Batched/Spec CLI state machine)
    3. `crates/leansonic-core/src/qwen4_gpu/multiseq.rs` (Slot allocation, checkpointing, VMM CoW, park/restore)
    4. `crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs` (Shared prefix, verify windows, GDN commit, disk stream)

  All constants are exported one-way into `generated_spec.rs` and all decision/loop guards are
  emitted one-way into `generated_low_ir.rs` with formal boundedness, non-overflow, and fail-closed
  rejection theorems.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.BasinKv

namespace LeanSonic.Proofs.MultiseqClusterSsot1403

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.BasinKv

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

-- 1a. BasinKV & Zero-Transcode NVFP4 QSA Host Store constants (`basin_kv.rs`)
def basinQ4Nvfp4BytesPerTok1403 : Nat := qwen4Nvfp4QsaBytesPerTok
def basinQ4HotBasinBytesPerSeq1403 : Nat := qwen4Nvfp4HotBasinBytesPerSeq qwen4Nvfp4BasinKvLayout
def basinQ4Nvfp4CodeBytesPerHead1403 : Nat := 128
def basinQ4Nvfp4ScalesPerHead1403 : Nat := 8
def basinAlphaNum1403 : Nat := 1
def basinAlphaDen1403 : Nat := 4
def basinSymI4Max1403 : Nat := 7
def basinSymI4Bias1403 : Nat := 8
def basinSymI8Max1403 : Nat := 127
def basinSphereMetaBytes1403 : Nat := 12
def basinScaleBytes1403 : Nat := 4
def basinF16ExpInfNan1403 : Nat := 31
def basinF32ExpInfNan1403 : Nat := 255

-- 1b. Multi-Slot Continuous Batching & Speculative Verify constants (`multiseq*.rs`)
def msMaxSlots1403 : Nat := 32
def msMaxBatchRows1403 : Nat := 256
def msQ4GdnLayers1403 : Nat := 30
def msQ4QsaLayers1403 : Nat := 10
def msQ4Df2MaxDraft1403 : Nat := 7
def msQ4MtpMaxDraft1403 : Nat := 3
def msQ4SuffixBurstMin1403 : Nat := 15
def msQ38SpecMinK1403 : Nat := 3
def msQ38SpecMaxK1403 : Nat := 8
def msBpauseDefaultReserveMib1403 : Nat := 256
def msBpausePoolSlots1403 : Nat := 8
def msQ4SmallGemvMaxRows1403 : Nat := 512
def msQ4SmallGemvMinCols1403 : Nat := 2048
def msQ4SplitRowsHighC1403 : Nat := 64
def msQ4SplitRowsLowC1403 : Nat := 32
def msQ4SplitHighCMin1403 : Nat := 16
def msQ4DecodeLogitsMinSlots1403 : Nat := 16
def msQ4SlotPtrsStride1403 : Nat := 121
def msQ4QsaIdxDim1403 : Nat := 128
def msQ4QsaTopBlocks1403 : Nat := 512
def msQ4PrefillCtxMargin1403 : Nat := 64
def msQ4DefaultCtx1403 : Nat := 8192
def msQ4CkptMinHeaderBytes1403 : Nat := 56  -- 8 + 6 * 8
def msQ4KvpkHeaderBytes1403 : Nat := 24
def msQ4RecpHeaderBytes1403 : Nat := 16
def msQ4CkptBucketTokens1403 : Nat := 512
def msQ4IdxBlockBytes1403 : Nat := 256

-- ============================================================================
-- 2. BasinKV & AuthorityKV LowRustIR Guards (`basin_kv.rs`)
-- ============================================================================

def irBasinSpanNonempty1403Expr : BoolExpr :=
  .lt (.var "start") (.var "end")

def irBasinSpanNonempty1403Fn : FnDecl :=
  { name := "basin_span_nonempty_1403_ir"
    doc := "SSOT #1403: RoleSpan half-open interval [start, end) is non-empty iff start < end."
    params := [("start", .u64), ("end", .u64)]
    body := .retBool irBasinSpanNonempty1403Expr }

def irBasinHostBudgetFits1403Expr : BoolExpr :=
  .le (.satAdd (.var "used_bytes") (.var "add_bytes")) (.var "budget_bytes")

def irBasinHostBudgetFits1403Fn : FnDecl :=
  { name := "basin_host_budget_fits_1403_ir"
    doc := "SSOT #1403: fail-closed Host RAM offload budget check satAdd(used, add) <= budget."
    params := [("used_bytes", .u64), ("add_bytes", .u64), ("budget_bytes", .u64)]
    body := .retBool irBasinHostBudgetFits1403Expr }

def irBasinWorkingSetSlotFits1403Expr : BoolExpr :=
  .lt (.var "dst_tok") (.var "working_set")

def irBasinWorkingSetSlotFits1403Fn : FnDecl :=
  { name := "basin_working_set_slot_fits_1403_ir"
    doc := "SSOT #1403: strict O(1) working-set write guard dst_tok < working_set."
    params := [("dst_tok", .u64), ("working_set", .u64)]
    body := .retBool irBasinWorkingSetSlotFits1403Expr }

def irBasinPendingBlockReady1403Expr : BoolExpr :=
  .eq (.var "pending_count") (.var "block_size")

def irBasinPendingBlockReady1403Fn : FnDecl :=
  { name := "basin_pending_block_ready_1403_ir"
    doc := "SSOT #1403: emit a SphereBlock iff pending_count == block_size."
    params := [("pending_count", .u64), ("block_size", .u64)]
    body := .retBool irBasinPendingBlockReady1403Expr }

def irBasinCandRangeNonempty1403Expr : BoolExpr :=
  .lt (.var "sink_blocks") (.var "cand_end")

def irBasinCandRangeNonempty1403Fn : FnDecl :=
  { name := "basin_cand_range_nonempty_1403_ir"
    doc := "SSOT #1403: true iff candidate block range [sink_blocks, cand_end) is non-empty."
    params := [("sink_blocks", .u64), ("cand_end", .u64)]
    body := .retBool irBasinCandRangeNonempty1403Expr }

def irBasinNeedMoreBlocks1403Expr : BoolExpr :=
  .and (.lt (.var "out_len") (.var "k_keep")) (.lt (.var "rank") (.var "n_cand"))

def irBasinNeedMoreBlocks1403Fn : FnDecl :=
  { name := "basin_need_more_blocks_1403_ir"
    doc := "SSOT #1403: bounded Top-K union loop guard (out_len < k_keep && rank < n_cand)."
    params := [("out_len", .u64), ("k_keep", .u64), ("rank", .u64), ("n_cand", .u64)]
    body := .retBool irBasinNeedMoreBlocks1403Expr }

def irBasinSelectPartial1403Expr : BoolExpr :=
  .lt (.var "head_pick") (.var "n_cand")

def irBasinSelectPartial1403Fn : FnDecl :=
  { name := "basin_select_partial_1403_ir"
    doc := "SSOT #1403: use select_nth_unstable_by iff head_pick < n_cand."
    params := [("head_pick", .u64), ("n_cand", .u64)]
    body := .retBool irBasinSelectPartial1403Expr }

def irBasinOneHopApplicable1403Expr : BoolExpr :=
  .le (.lit 2) (.var "scores_len")

def irBasinOneHopApplicable1403Fn : FnDecl :=
  { name := "basin_one_hop_applicable_1403_ir"
    doc := "SSOT #1403: 1-hop successor propagation requires scores.len() >= 2."
    params := [("scores_len", .u64)]
    body := .retBool irBasinOneHopApplicable1403Expr }

def irBasinAuthorityBlockClass1403Expr : U64Expr :=
  .ite (.var "has_protected") (.lit 1)
    (.ite (.and (.var "has_demoted") (.not (.var "has_normal"))) (.lit 2) (.lit 0))

def irBasinAuthorityBlockClass1403Fn : FnDecl :=
  { name := "basin_authority_block_class_1403_ir"
    doc := "SSOT #1403: classify sparse block authority tier (1=Protected, 2=PureDemoted, 0=Normal)."
    params := [("has_protected", .bool), ("has_demoted", .bool), ("has_normal", .bool)]
    body := .retU64 irBasinAuthorityBlockClass1403Expr }

def irBasinAuthorityCandInRange1403Expr : BoolExpr :=
  .and (.le (.var "sink_blocks") (.var "blk")) (.lt (.var "blk") (.var "cand_end"))

def irBasinAuthorityCandInRange1403Fn : FnDecl :=
  { name := "basin_authority_cand_in_range_1403_ir"
    doc := "SSOT #1403: true iff blk lies within [sink_blocks, cand_end)."
    params := [("blk", .u64), ("sink_blocks", .u64), ("cand_end", .u64)]
    body := .retBool irBasinAuthorityCandInRange1403Expr }

def irBasinNvfp4PushValid1403Expr : BoolExpr :=
  .and (.lt (.var "qsa_layer") (.var "n_qsa_layers"))
    (.and (.eq (.var "k_len") (.var "c_len"))
      (.and (.eq (.var "v_len") (.var "c_len"))
        (.and (.eq (.var "ks_len") (.var "s_len"))
          (.eq (.var "vs_len") (.var "s_len")))))

def irBasinNvfp4PushValid1403Fn : FnDecl :=
  { name := "basin_nvfp4_push_valid_1403_ir"
    doc := "SSOT #1403: fail-closed Nvfp4QsaBasinStore::push_packed_token layer & slice shape guard."
    params :=
      [ ("qsa_layer", .u64), ("n_qsa_layers", .u64)
      , ("k_len", .u64), ("v_len", .u64), ("c_len", .u64)
      , ("ks_len", .u64), ("vs_len", .u64), ("s_len", .u64) ]
    body := .retBool irBasinNvfp4PushValid1403Expr }

def irBasinNvfp4FetchInBounds1403Expr : BoolExpr :=
  .and (.lt (.var "qsa_layer") (.var "n_qsa_layers"))
    (.and (.and (.le (.var "c0") (.var "k_codes_len"))
                (.le (.var "c_len") (.satSub (.var "k_codes_len") (.var "c0"))))
      (.and (.le (.var "s0") (.var "k_scales_len"))
            (.le (.var "s_len") (.satSub (.var "k_scales_len") (.var "s0")))))

def irBasinNvfp4FetchInBounds1403Fn : FnDecl :=
  { name := "basin_nvfp4_fetch_in_bounds_1403_ir"
    doc := "SSOT #1403: fail-closed Nvfp4QsaBasinStore::fetch_packed_token layer & offset bounds guard."
    params :=
      [ ("qsa_layer", .u64), ("n_qsa_layers", .u64)
      , ("c0", .u64), ("c_len", .u64), ("k_codes_len", .u64)
      , ("s0", .u64), ("s_len", .u64), ("k_scales_len", .u64) ]
    body := .retBool irBasinNvfp4FetchInBounds1403Expr }

def irBasinF16ExpClass1403Expr : U64Expr :=
  .ite (.eq (.var "exp") (.lit 0)) (.lit 0)
    (.ite (.eq (.var "exp") (.lit basinF16ExpInfNan1403)) (.lit 1) (.lit 2))

def irBasinF16ExpClass1403Fn : FnDecl :=
  { name := "basin_f16_exp_class_1403_ir"
    doc := "SSOT #1403: IEEE-754 binary16 exponent classification (0=zero/subnormal, 1=inf/nan, 2=normal)."
    params := [("exp", .u64)]
    body := .retU64 irBasinF16ExpClass1403Expr }

def irBasinBoundLt1403Expr : BoolExpr :=
  .lt (.var "idx") (.var "limit")

def irBasinBoundLt1403Fn : FnDecl :=
  { name := "basin_bound_lt_1403_ir"
    doc := "SSOT #1403: strict upper-bound cursor guard idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irBasinBoundLt1403Expr }

-- ============================================================================
-- 3. Multi-Slot Continuous Batching & Verify LowRustIR Guards (`multiseq*.rs`)
-- ============================================================================

def irMsSeqCountValid1403Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "seqs")) (.le (.var "seqs") (.lit msMaxSlots1403))

def irMsSeqCountValid1403Fn : FnDecl :=
  { name := "ms_seq_count_valid_1403_ir"
    doc := "SSOT #1403: valid Qwen4 concurrent sequence count 1 <= seqs <= 32."
    params := [("seqs", .u64)]
    body := .retBool irMsSeqCountValid1403Expr }

def irMsGemvUseSmallC41403Expr : BoolExpr :=
  .and (.le (.var "rows") (.lit msQ4SmallGemvMaxRows1403))
    (.le (.lit msQ4SmallGemvMinCols1403) (.var "cols"))

def irMsGemvUseSmallC41403Fn : FnDecl :=
  { name := "ms_gemv_use_small_c4_1403_ir"
    doc := "SSOT #1403: select bf16_gemv_small_c4 iff rows <= 512 && cols >= 2048."
    params := [("rows", .u64), ("cols", .u64)]
    body := .retBool irMsGemvUseSmallC41403Expr }

def irMsSlotPosInCtx1403Expr : BoolExpr :=
  .lt (.var "cur_pos") (.var "max_ctx")

def irMsSlotPosInCtx1403Fn : FnDecl :=
  { name := "ms_slot_pos_in_ctx_1403_ir"
    doc := "SSOT #1403: fail-closed slot decode position bound cur_pos < max_ctx."
    params := [("cur_pos", .u64), ("max_ctx", .u64)]
    body := .retBool irMsSlotPosInCtx1403Expr }

def irMsSplitRowsForSlots1403Expr : U64Expr :=
  .ite (.le (.lit msQ4SplitHighCMin1403) (.var "n_slots"))
    (.lit msQ4SplitRowsHighC1403)
    (.lit msQ4SplitRowsLowC1403)

def irMsSplitRowsForSlots1403Fn : FnDecl :=
  { name := "ms_split_rows_for_slots_1403_ir"
    doc := "SSOT #1403: QSA multi-slot split-KV row budget (64 for C >= 16, else 32)."
    params := [("n_slots", .u64)]
    body := .retU64 irMsSplitRowsForSlots1403Expr }

def irMsMultiSlotActive1403Expr : BoolExpr :=
  .lt (.lit 1) (.var "n_slots")

def irMsMultiSlotActive1403Fn : FnDecl :=
  { name := "ms_multi_slot_active_1403_ir"
    doc := "SSOT #1403: true iff multi-slot path is active (n_slots > 1)."
    params := [("n_slots", .u64)]
    body := .retBool irMsMultiSlotActive1403Expr }

def irMsBatchIsSolo1403Expr : BoolExpr :=
  .eq (.var "c") (.lit 1)

def irMsBatchIsSolo1403Fn : FnDecl :=
  { name := "ms_batch_is_solo_1403_ir"
    doc := "SSOT #1403: true iff batch has exactly one active slot (c == 1)."
    params := [("c", .u64)]
    body := .retBool irMsBatchIsSolo1403Expr }

def irMsSharedPrefixCopyNeeded1403Expr : BoolExpr :=
  .and (.not (.eq (.var "src_slot") (.var "dst_slot"))) (.lt (.lit 0) (.var "prefix_len"))

def irMsSharedPrefixCopyNeeded1403Fn : FnDecl :=
  { name := "ms_shared_prefix_copy_needed_1403_ir"
    doc := "SSOT #1403: copy shared QSA prefix via D2D iff src_slot != dst_slot && prefix_len > 0."
    params := [("src_slot", .u64), ("dst_slot", .u64), ("prefix_len", .u64)]
    body := .retBool irMsSharedPrefixCopyNeeded1403Expr }

def irMsSharedPrefixPrefillValid1403Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "c"))
    (.and (.le (.var "c") (.lit msMaxSlots1403))
      (.and (.eq (.var "c") (.var "prompts_len"))
        (.le (.var "c") (.var "num_slots"))))

def irMsSharedPrefixPrefillValid1403Fn : FnDecl :=
  { name := "ms_shared_prefix_prefill_valid_1403_ir"
    doc := "SSOT #1403: fail-closed shared-prefix prefill header check (1 <= c <= 32, c == prompts_len, c <= num_slots)."
    params := [("c", .u64), ("prompts_len", .u64), ("num_slots", .u64)]
    body := .retBool irMsSharedPrefixPrefillValid1403Expr }

def irMsSharedPrefixSlotDup1403Expr : BoolExpr :=
  .and (.lt (.var "slot") (.lit 64))
    (.not (.eq (.bitAnd (.shrVar (.var "seen_mask") (.var "slot")) (.lit 1)) (.lit 0)))

def irMsSharedPrefixSlotDup1403Fn : FnDecl :=
  { name := "ms_shared_prefix_slot_dup_1403_ir"
    doc := "SSOT #1403: shift-safe duplicate-slot detector in 64-bit seen_mask."
    params := [("seen_mask", .u64), ("slot", .u64)]
    body := .retBool irMsSharedPrefixSlotDup1403Expr }

def irMsSharedPrefixSuffixActive1403Expr : BoolExpr :=
  .lt (.satAdd (.var "prefix_len") (.var "step")) (.var "prompt_len")

def irMsSharedPrefixSuffixActive1403Fn : FnDecl :=
  { name := "ms_shared_prefix_suffix_active_1403_ir"
    doc := "SSOT #1403: true iff slot participates at suffix offset prefix_len + step < prompt_len."
    params := [("prefix_len", .u64), ("step", .u64), ("prompt_len", .u64)]
    body := .retBool irMsSharedPrefixSuffixActive1403Expr }

def irMsSharedPrefixSuffixLast1403Expr : BoolExpr :=
  .eq (.satAdd (.satAdd (.var "prefix_len") (.var "step")) (.lit 1)) (.var "prompt_len")

def irMsSharedPrefixSuffixLast1403Fn : FnDecl :=
  { name := "ms_shared_prefix_suffix_last_1403_ir"
    doc := "SSOT #1403: true iff suffix step is the final prompt token (prefix_len + step + 1 == prompt_len)."
    params := [("prefix_len", .u64), ("step", .u64), ("prompt_len", .u64)]
    body := .retBool irMsSharedPrefixSuffixLast1403Expr }

def irMsCkptReadFits1403Expr : BoolExpr :=
  .and (.le (.var "cursor") (.var "buf_len"))
    (.le (.var "need_bytes") (.satSub (.var "buf_len") (.var "cursor")))

def irMsCkptReadFits1403Fn : FnDecl :=
  { name := "ms_ckpt_read_fits_1403_ir"
    doc := "SSOT #1403: overflow-safe binary checkpoint/snapshot slice read guard cursor <= buf_len && need_bytes <= buf_len - cursor."
    params := [("cursor", .u64), ("need_bytes", .u64), ("buf_len", .u64)]
    body := .retBool irMsCkptReadFits1403Expr }

def irMsCkptTargetPosValid1403Expr : BoolExpr :=
  .or (.var "allow_gt_pos") (.le (.var "target_pos") (.var "cur_pos"))

def irMsCkptTargetPosValid1403Fn : FnDecl :=
  { name := "ms_ckpt_target_pos_valid_1403_ir"
    doc := "SSOT #1403: prompt-end rewind requires target_pos <= cur_pos unless full-slot restore (allow_gt_pos)."
    params := [("allow_gt_pos", .bool), ("target_pos", .u64), ("cur_pos", .u64)]
    body := .retBool irMsCkptTargetPosValid1403Expr }

def irMsCkptRestoreHeaderValid1403Expr : BoolExpr :=
  .and (.eq (.var "snap_kv_mode") (.var "cur_kv_mode"))
    (.le (.var "snap_pos") (.var "max_ctx"))

def irMsCkptRestoreHeaderValid1403Fn : FnDecl :=
  { name := "ms_ckpt_restore_header_valid_1403_ir"
    doc := "SSOT #1403: fail-closed Q4KVPK01 restore compatibility check (kv_mode match && pos <= max_ctx)."
    params := [("snap_kv_mode", .u64), ("cur_kv_mode", .u64), ("snap_pos", .u64), ("max_ctx", .u64)]
    body := .retBool irMsCkptRestoreHeaderValid1403Expr }

def irMsVerifySlotWindowFits1403Expr : BoolExpr :=
  .and (.le (.var "pos0") (.var "max_ctx"))
    (.le (.var "m_per") (.satSub (.var "max_ctx") (.var "pos0")))

def irMsVerifySlotWindowFits1403Fn : FnDecl :=
  { name := "ms_verify_slot_window_fits_1403_ir"
    doc := "SSOT #1403: fail-closed verify window upper bound satAdd(pos0, m_per) <= max_ctx."
    params := [("pos0", .u64), ("m_per", .u64), ("max_ctx", .u64)]
    body := .retBool irMsVerifySlotWindowFits1403Expr }

def irMsKvCopyPtrsValid1403Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "slice_bytes"))
    (.and (.not (.eq (.var "src_ptr") (.lit 0))) (.not (.eq (.var "dst_ptr") (.lit 0))))

def irMsKvCopyPtrsValid1403Fn : FnDecl :=
  { name := "ms_kv_copy_ptrs_valid_1403_ir"
    doc := "SSOT #1403: launch D2D scale/KV copy iff slice_bytes > 0 && src_ptr != 0 && dst_ptr != 0."
    params := [("slice_bytes", .u64), ("src_ptr", .u64), ("dst_ptr", .u64)]
    body := .retBool irMsKvCopyPtrsValid1403Expr }

def irMsCountPos1403Expr : BoolExpr :=
  .lt (.lit 0) (.var "n")

def irMsCountPos1403Fn : FnDecl :=
  { name := "ms_count_pos_1403_ir"
    doc := "SSOT #1403: strictly positive count / byte-length guard n > 0."
    params := [("n", .u64)]
    body := .retBool irMsCountPos1403Expr }

def irMsEqU641403Expr : BoolExpr :=
  .eq (.var "a") (.var "b")

def irMsEqU641403Fn : FnDecl :=
  { name := "ms_eq_u64_1403_ir"
    doc := "SSOT #1403: exact u64 equality guard for slot/layer/count/offset invariants."
    params := [("a", .u64), ("b", .u64)]
    body := .retBool irMsEqU641403Expr }

def irMsLtU641403Expr : BoolExpr :=
  .lt (.var "a") (.var "b")

def irMsLtU641403Fn : FnDecl :=
  { name := "ms_lt_u64_1403_ir"
    doc := "SSOT #1403: strict u64 bound guard a < b for bounded loops and cursors."
    params := [("a", .u64), ("b", .u64)]
    body := .retBool irMsLtU641403Expr }

def irMsCliCurveKBucket1403Expr : U64Expr :=
  .ite (.and (.le (.lit 5) (.var "raw_k")) (.le (.lit msQ4Df2MaxDraft1403) (.var "cap_k")))
    (.lit msQ4Df2MaxDraft1403)
    (.ite (.and (.le (.lit 2) (.var "raw_k")) (.le (.lit 4) (.var "cap_k")))
      (.lit 4)
      (.ite (.le (.lit 2) (.var "raw_k")) (.var "cap_k") (.lit 0)))

def irMsCliCurveKBucket1403Fn : FnDecl :=
  { name := "ms_cli_curvek_bucket_1403_ir"
    doc := "SSOT #1403: quantize CurveK batch draft depth into {0, cap_k, 4, 7} bounded by cap_k."
    params := [("raw_k", .u64), ("cap_k", .u64)]
    body := .retU64 irMsCliCurveKBucket1403Expr }

def irMsCliCycleShouldLog1403Expr : BoolExpr :=
  .or (.eq (.var "cyc") (.lit 1))
    (.or (.eq (.var "cyc") (.var "n_cycles")) (.var "has_mismatch"))

def irMsCliCycleShouldLog1403Fn : FnDecl :=
  { name := "ms_cli_cycle_should_log_1403_ir"
    doc := "SSOT #1403: emit CLI multiseq diagnostics on first cycle, final cycle, or any 0-ULP mismatch."
    params := [("cyc", .u64), ("n_cycles", .u64), ("has_mismatch", .bool)]
    body := .retBool irMsCliCycleShouldLog1403Expr }

def irMsCliBatchDf2Eligible1403Expr : BoolExpr :=
  .and (.var "has_df2") (.le (.lit 2) (.var "active_len"))

def irMsCliBatchDf2Eligible1403Fn : FnDecl :=
  { name := "ms_cli_batch_df2_eligible_1403_ir"
    doc := "SSOT #1403: wide-batch DFlash2 speculative path requires has_df2 && active_len >= 2."
    params := [("has_df2", .bool), ("active_len", .u64)]
    body := .retBool irMsCliBatchDf2Eligible1403Expr }

def irMsCliVerifyPackFits1403Expr : BoolExpr :=
  .le (.satAdd (.var "rows") (.var "run_len")) (.var "round_rows")

def irMsCliVerifyPackFits1403Fn : FnDecl :=
  { name := "ms_cli_verify_pack_fits_1403_ir"
    doc := "SSOT #1403: Inkling-2 verify_round row budget guard satAdd(rows, run_len) <= round_rows."
    params := [("rows", .u64), ("run_len", .u64), ("round_rows", .u64)]
    body := .retBool irMsCliVerifyPackFits1403Expr }

def irMsCliAcceptMatch1403Expr : BoolExpr :=
  .and (.lt (.satAdd (.var "acc") (.lit 1)) (.var "run_len"))
    (.eq (.var "pred_tok") (.var "draft_tok"))

def irMsCliAcceptMatch1403Fn : FnDecl :=
  { name := "ms_cli_accept_match_1403_ir"
    doc := "SSOT #1403: greedy speculative draft acceptance guard (acc + 1 < run_len && pred == draft)."
    params := [("acc", .u64), ("run_len", .u64), ("pred_tok", .u64), ("draft_tok", .u64)]
    body := .retBool irMsCliAcceptMatch1403Expr }

def irMsCliTokens0UlpEq1403Expr : BoolExpr :=
  .and (.var "tokens_exact") (.var "logits_sha_eq")

def irMsCliTokens0UlpEq1403Fn : FnDecl :=
  { name := "ms_cli_tokens_0ulp_eq_1403_ir"
    doc := "SSOT #1403: 0-ULP multi-sequence parity requires exact token sequence AND exact logits SHA-256."
    params := [("tokens_exact", .bool), ("logits_sha_eq", .bool)]
    body := .retBool irMsCliTokens0UlpEq1403Expr }

def multiseqClusterSsot1403Fns : List FnDecl :=
  [ irBasinSpanNonempty1403Fn
  , irBasinHostBudgetFits1403Fn
  , irBasinWorkingSetSlotFits1403Fn
  , irBasinPendingBlockReady1403Fn
  , irBasinCandRangeNonempty1403Fn
  , irBasinNeedMoreBlocks1403Fn
  , irBasinSelectPartial1403Fn
  , irBasinOneHopApplicable1403Fn
  , irBasinAuthorityBlockClass1403Fn
  , irBasinAuthorityCandInRange1403Fn
  , irBasinNvfp4PushValid1403Fn
  , irBasinNvfp4FetchInBounds1403Fn
  , irBasinF16ExpClass1403Fn
  , irBasinBoundLt1403Fn
  , irMsSeqCountValid1403Fn
  , irMsGemvUseSmallC41403Fn
  , irMsSlotPosInCtx1403Fn
  , irMsSplitRowsForSlots1403Fn
  , irMsMultiSlotActive1403Fn
  , irMsBatchIsSolo1403Fn
  , irMsSharedPrefixCopyNeeded1403Fn
  , irMsSharedPrefixPrefillValid1403Fn
  , irMsSharedPrefixSlotDup1403Fn
  , irMsSharedPrefixSuffixActive1403Fn
  , irMsSharedPrefixSuffixLast1403Fn
  , irMsCkptReadFits1403Fn
  , irMsCkptTargetPosValid1403Fn
  , irMsCkptRestoreHeaderValid1403Fn
  , irMsVerifySlotWindowFits1403Fn
  , irMsKvCopyPtrsValid1403Fn
  , irMsCountPos1403Fn
  , irMsEqU641403Fn
  , irMsLtU641403Fn
  , irMsCliCurveKBucket1403Fn
  , irMsCliCycleShouldLog1403Fn
  , irMsCliBatchDf2Eligible1403Fn
  , irMsCliVerifyPackFits1403Fn
  , irMsCliAcceptMatch1403Fn
  , irMsCliTokens0UlpEq1403Fn ]

-- ============================================================================
-- 4. Constructive Safety, Bounds & Fail-Closed Proofs (`0 sorry`, `0` axioms)
-- ============================================================================

theorem basin_q4_nvfp4_constants_exact_1403 :
    basinQ4Nvfp4BytesPerTok1403 = 5760 ∧
    basinQ4HotBasinBytesPerSeq1403 = 2048 * basinQ4Nvfp4BytesPerTok1403 ∧
    basinQ4Nvfp4BytesPerTok1403 =
      msQ4QsaLayers1403 * 2 * (basinQ4Nvfp4CodeBytesPerHead1403 + basinQ4Nvfp4ScalesPerHead1403 * 2) * 2 := by
  decide

theorem ir_basin_host_budget_rejects_overflow_1403 (env : Env)
    (hOver : env.u64Val "budget_bytes" < satAdd64 (env.u64Val "used_bytes") (env.u64Val "add_bytes")) :
    evalBool env irBasinHostBudgetFits1403Expr = false := by
  simp only [irBasinHostBudgetFits1403Expr, evalBool, evalU64]
  exact decide_eq_false (by omega)

theorem ir_basin_working_set_slot_strict_bound_1403 (env : Env) :
    evalBool env irBasinWorkingSetSlotFits1403Expr = true ↔
      env.u64Val "dst_tok" < env.u64Val "working_set" := by
  dsimp only [irBasinWorkingSetSlotFits1403Expr, evalBool, evalU64]
  exact ⟨of_decide_eq_true, decide_eq_true⟩

theorem ir_basin_authority_block_class_bounded_and_protected_dominates_1403 (env : Env) :
    evalU64 env irBasinAuthorityBlockClass1403Expr ≤ 2 ∧
    (env.boolVal "has_protected" = true →
      evalU64 env irBasinAuthorityBlockClass1403Expr = 1) ∧
    (env.boolVal "has_protected" = false → env.boolVal "has_normal" = true →
      evalU64 env irBasinAuthorityBlockClass1403Expr = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [irBasinAuthorityBlockClass1403Expr, evalU64, evalBool, u64MaxNat]
    by_cases h1 : env.boolVal "has_protected" = true
    · simp [h1]
    · by_cases h2 : (env.boolVal "has_demoted" && !env.boolVal "has_normal") = true
      · simp [h1, h2]
      · simp [h1, h2]
  · intro hP
    simp [irBasinAuthorityBlockClass1403Expr, evalU64, evalBool, u64MaxNat, hP]
  · intro hP hN
    simp [irBasinAuthorityBlockClass1403Expr, evalU64, evalBool, u64MaxNat, hP, hN]

theorem ir_basin_nvfp4_push_and_fetch_sound_1403 (env : Env) :
    (evalBool env irBasinNvfp4PushValid1403Expr = true →
      env.u64Val "qsa_layer" < env.u64Val "n_qsa_layers" ∧
      env.u64Val "k_len" = env.u64Val "c_len" ∧
      env.u64Val "v_len" = env.u64Val "c_len" ∧
      env.u64Val "ks_len" = env.u64Val "s_len" ∧
      env.u64Val "vs_len" = env.u64Val "s_len") ∧
    (evalBool env irBasinNvfp4FetchInBounds1403Expr = true →
      env.u64Val "qsa_layer" < env.u64Val "n_qsa_layers" ∧
      env.u64Val "c0" + env.u64Val "c_len" ≤ env.u64Val "k_codes_len" ∧
      env.u64Val "s0" + env.u64Val "s_len" ≤ env.u64Val "k_scales_len") := by
  constructor
  · intro hOk
    simp [irBasinNvfp4PushValid1403Expr, evalBool, evalU64] at hOk
    rcases hOk with ⟨h1, h2, h3, h4, h5⟩
    exact ⟨of_decide_eq_true h1, of_decide_eq_true h2, of_decide_eq_true h3,
      of_decide_eq_true h4, of_decide_eq_true h5⟩
  · intro hOk
    simp [irBasinNvfp4FetchInBounds1403Expr, evalBool, evalU64] at hOk
    rcases hOk with ⟨h1, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    have h2a' := of_decide_eq_true h2a
    have h2b' := of_decide_eq_true h2b
    have h3a' := of_decide_eq_true h3a
    have h3b' := of_decide_eq_true h3b
    exact ⟨of_decide_eq_true h1, by omega, by omega⟩

theorem ir_ms_seq_count_valid_exact_1403 (env : Env) :
    evalBool env irMsSeqCountValid1403Expr = true ↔
      (1 ≤ env.u64Val "seqs" ∧ env.u64Val "seqs" ≤ msMaxSlots1403) := by
  simp [irMsSeqCountValid1403Expr, evalBool, evalU64, u64MaxNat, msMaxSlots1403]

theorem ir_ms_shared_prefix_prefill_valid_sound_1403 (env : Env)
    (hOk : evalBool env irMsSharedPrefixPrefillValid1403Expr = true) :
    1 ≤ env.u64Val "c" ∧
    env.u64Val "c" ≤ msMaxSlots1403 ∧
    env.u64Val "c" = env.u64Val "prompts_len" ∧
    env.u64Val "c" ≤ env.u64Val "num_slots" := by
  simp [irMsSharedPrefixPrefillValid1403Expr, evalBool, evalU64, u64MaxNat,
    msMaxSlots1403] at hOk ⊢
  rcases hOk with ⟨h1, h2, h3, h4⟩
  exact ⟨by omega, h2, of_decide_eq_true h3, of_decide_eq_true h4⟩

theorem ir_ms_shared_prefix_slot_dup_rejects_oob_1403 (env : Env)
    (hOob : 64 ≤ env.u64Val "slot") :
    evalBool env irMsSharedPrefixSlotDup1403Expr = false := by
  have hNotLt : ¬env.u64Val "slot" < 64 := by omega
  simp [irMsSharedPrefixSlotDup1403Expr, evalBool, evalU64, u64MaxNat, hNotLt]

theorem ir_ms_ckpt_and_window_bounds_fail_closed_1403 (env : Env) :
    (env.u64Val "buf_len" < env.u64Val "cursor" + env.u64Val "need_bytes" →
      evalBool env irMsCkptReadFits1403Expr = false) ∧
    (env.u64Val "max_ctx" < env.u64Val "pos0" + env.u64Val "m_per" →
      evalBool env irMsVerifySlotWindowFits1403Expr = false) ∧
    (env.u64Val "max_ctx" < env.u64Val "snap_pos" →
      evalBool env irMsCkptRestoreHeaderValid1403Expr = false) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hOver
    cases h : evalBool env irMsCkptReadFits1403Expr
    · rfl
    · simp only [irMsCkptReadFits1403Expr, evalBool, evalU64, Bool.and_eq_true] at h
      have h1 := of_decide_eq_true h.1
      have h2 := of_decide_eq_true h.2
      omega
  · intro hOver
    cases h : evalBool env irMsVerifySlotWindowFits1403Expr
    · rfl
    · simp only [irMsVerifySlotWindowFits1403Expr, evalBool, evalU64, Bool.and_eq_true] at h
      have h1 := of_decide_eq_true h.1
      have h2 := of_decide_eq_true h.2
      omega
  · intro hOver
    cases h : evalBool env irMsCkptRestoreHeaderValid1403Expr
    · rfl
    · dsimp only [irMsCkptRestoreHeaderValid1403Expr, evalBool, evalU64] at h
      simp only [Bool.and_eq_true] at h
      have hLe := of_decide_eq_true h.2
      omega

theorem ir_ms_cli_curvek_bucket_bounded_by_cap_1403 (env : Env) :
    evalU64 env irMsCliCurveKBucket1403Expr ≤ env.u64Val "cap_k" := by
  have hMin0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMin2 : Nat.min u64MaxNat 2 = 2 := by decide
  have hMin4 : Nat.min u64MaxNat 4 = 4 := by decide
  have hMin5 : Nat.min u64MaxNat 5 = 5 := by decide
  have hMin7 : Nat.min u64MaxNat 7 = 7 := by decide
  unfold irMsCliCurveKBucket1403Expr msQ4Df2MaxDraft1403
  simp only [evalU64, evalBool, hMin0, hMin2, hMin4, hMin5, hMin7]
  split
  · rename_i h1
    simp only [Bool.and_eq_true] at h1
    have h7 := of_decide_eq_true h1.2
    omega
  · split
    · rename_i _ h2
      simp only [Bool.and_eq_true] at h2
      have h4 := of_decide_eq_true h2.2
      omega
    · split
      · exact Nat.le_refl _
      · omega

theorem ir_ms_cli_tokens_0ulp_eq_exact_1403 (env : Env) :
    evalBool env irMsCliTokens0UlpEq1403Expr = true ↔
      (env.boolVal "tokens_exact" = true ∧ env.boolVal "logits_sha_eq" = true) := by
  simp [irMsCliTokens0UlpEq1403Expr, evalBool]

end LeanSonic.Proofs.MultiseqClusterSsot1403
