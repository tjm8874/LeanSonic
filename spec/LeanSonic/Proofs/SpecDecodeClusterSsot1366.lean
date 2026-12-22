/-
  LeanSonic — Speculative Decoding & DFlash-2 / MTP Control Cluster SSOT (`#1366`)
  ================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) covering
  the Speculative Decoding control cluster (`qwen4_mtp.rs`, `qwen4_dflash2.rs`,
  `qwen38_mtp.rs`):
    1. Single-source constants (`Q4_DF2_META_SLOTS_1366_SSOT = 8`,
       `Q4_DF2_SLOT_BYTES_1366_SSOT = 512`, graph cache cap `16`, tail window `16384`,
       MTP commit/suffix/sampling bounds, and Qwen3.8 sparse/HC/adaptive bounds).
    2. Fail-closed boundary admission guards (`df2_meta_slot_in_bounds_1366_ir`,
       `q4_verify_k_keep_valid_1366_ir`, `q4_mtp_ctx_admit_1366_ir`) with formal
       boundedness and non-overflow theorems.
    3. Verified `LowRustIR` control, chunking, ring-offset, CertHead bypass, suffix
       disambiguation, DFlash-2 tau-regime, and Qwen3.8 speculative acceptance guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SpecDecodeClusterSsot1366

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

def q4Df2MetaSlots1366 : Nat := 8
def q4Df2SlotBytes1366 : Nat := 512
def q4Df2Block1366 : Nat := 16
def q4Df2GraphCacheCap1366 : Nat := 16
def q4Df2NoteTailMax1366 : Nat := 16384
def q4Df2MergeBlkSmall1366 : Nat := 32
def q4Df2MergeBlkWide1366 : Nat := 256

def q4MtpCommitGraphMaxSmall1366 : Nat := 8
def q4MtpCommitChunk1366 : Nat := 64
def q4MtpCommitFusedMaxRows1366 : Nat := 16
def q4MtpSuffixMaxMatch1366 : Nat := 64
def q4MtpSuffixMinBurst1366 : Nat := 4
def q4MtpSuffixMinMatchStreak1366 : Nat := 6
def q4MtpSuffixMinMatchCold1366 : Nat := 8
def q4MtpSamplingTopCands1366 : Nat := 16
def q4MtpTop1BlockSampling1366 : Nat := 256
def q4MtpTop1BlockGreedy1366 : Nat := 512
def q4Vocab1366 : Nat := 248320

def q38MtpQsaSparseBlocks1366 : Nat := 512
def q38MtpHcBaseCols1366 : Nat := 40
def q38MtpHcInjCols1366 : Nat := 41
def q38MtpAdaptiveMinK1366 : Nat := 8

-- ============================================================================
-- 2. DFlash-2 Ring, Meta-Slot, Graph Cache & Tau-Regime Guards (`qwen4_dflash2.rs`)
-- ============================================================================

def irDf2MetaSlotInBounds1366Expr : BoolExpr :=
  .lt (.var "slot") (.lit q4Df2MetaSlots1366)

def irDf2MetaSlotInBounds1366Fn : FnDecl :=
  { name := "df2_meta_slot_in_bounds_1366_ir"
    doc := "SSOT #1366: fail-closed check that DFlash-2 commit metadata ring slot < META_SLOTS (8)."
    params := [("slot", .u64)]
    body := .retBool irDf2MetaSlotInBounds1366Expr }

def irDf2MetaSlotByteOffset1366Expr : U64Expr :=
  .satMul (.min (.var "slot") (.lit 7)) (.lit q4Df2SlotBytes1366)

def irDf2MetaSlotByteOffset1366Fn : FnDecl :=
  { name := "df2_meta_slot_byte_offset_1366_ir"
    doc := "SSOT #1366: bounded byte offset in DFlash-2 commit metadata ring (<= 7 * 512 = 3584)."
    params := [("slot", .u64)]
    body := .retU64 irDf2MetaSlotByteOffset1366Expr }

def irDf2CommitTapBatchEligible1366Expr : BoolExpr :=
  .and (.var "batch_env_on")
    (.and (.var "has_fc_q8")
      (.le (.satAdd (.var "r0") (.lit q4Df2Block1366)) (.var "n_toks")))

def irDf2CommitTapBatchEligible1366Fn : FnDecl :=
  { name := "df2_commit_tap_batch_eligible_1366_ir"
    doc := "SSOT #1366: guards batched Q8 tap-range commit when at least one full DF2 block remains."
    params := [("batch_env_on", .bool), ("has_fc_q8", .bool), ("n_toks", .u64), ("r0", .u64)]
    body := .retBool irDf2CommitTapBatchEligible1366Expr }

def irDf2CommitBatchHasMore1366Expr : BoolExpr :=
  .le (.satAdd (.var "r0") (.lit q4Df2Block1366)) (.var "n_toks")

def irDf2CommitBatchHasMore1366Fn : FnDecl :=
  { name := "df2_commit_batch_has_more_1366_ir"
    doc := "SSOT #1366: loop guard verifying r0 + Q4_DF2_BLOCK <= n_toks without subtraction underflow."
    params := [("r0", .u64), ("n_toks", .u64)]
    body := .retBool irDf2CommitBatchHasMore1366Expr }

def irDf2GraphCacheAdmit1366Expr : BoolExpr :=
  .and (.var "can_graph") (.lt (.var "cache_len") (.lit q4Df2GraphCacheCap1366))

def irDf2GraphCacheAdmit1366Fn : FnDecl :=
  { name := "df2_graph_cache_admit_1366_ir"
    doc := "SSOT #1366: bounds DFlash-2 batched CUDA graph cache cardinality to < 16 entries."
    params := [("can_graph", .bool), ("cache_len", .u64)]
    body := .retBool irDf2GraphCacheAdmit1366Expr }

def irDf2MergeBlockThreads1366Expr : U64Expr :=
  .ite (.le (.var "n_chunks") (.lit q4Df2MergeBlkSmall1366))
    (.lit q4Df2MergeBlkSmall1366) (.lit q4Df2MergeBlkWide1366)

def irDf2MergeBlockThreads1366Fn : FnDecl :=
  { name := "df2_merge_block_threads_1366_ir"
    doc := "SSOT #1366: selects 32 or 256 merge threads based on chunk count."
    params := [("n_chunks", .u64)]
    body := .retU64 irDf2MergeBlockThreads1366Expr }

def irDf2NoteTokensTailStart1366Expr : U64Expr :=
  .ite (.lt (.lit q4Df2NoteTailMax1366) (.var "len"))
    (.satSub (.var "len") (.lit q4Df2NoteTailMax1366)) (.lit 0)

def irDf2NoteTokensTailStart1366Fn : FnDecl :=
  { name := "df2_note_tokens_tail_start_1366_ir"
    doc := "SSOT #1366: computes tail slice start bounding compact-vocab scan to <= 16384 tokens."
    params := [("len", .u64)]
    body := .retU64 irDf2NoteTokensTailStart1366Expr }

def irDf2TauRegime1366Expr : U64Expr :=
  .ite (.var "fixed_k") (.lit 0)
    (.ite (.var "has_env_tau") (.lit 1)
      (.ite (.var "is_sampling")
        (.ite (.le (.lit 3100) (.var "ema_milli")) (.lit 2)
          (.ite (.le (.lit 1500) (.var "ema_milli")) (.lit 3) (.lit 4)))
        (.ite (.le (.lit 5000) (.var "ema_milli")) (.lit 5)
          (.ite (.le (.lit 2500) (.var "ema_milli")) (.lit 6) (.lit 7)))))

def irDf2TauRegime1366Fn : FnDecl :=
  { name := "df2_tau_regime_1366_ir"
    doc := "SSOT #1366: closed 8-way DFlash-2 effective_taus regime classifier (0..=7)."
    params := [("fixed_k", .bool), ("has_env_tau", .bool), ("is_sampling", .bool), ("ema_milli", .u64)]
    body := .retU64 irDf2TauRegime1366Expr }

def irDf2CompactSlotValid1366Expr : BoolExpr :=
  .and (.var "is_nonneg") (.lt (.var "tok_id") (.var "vocab"))

def irDf2CompactSlotValid1366Fn : FnDecl :=
  { name := "df2_compact_slot_valid_1366_ir"
    doc := "SSOT #1366: validates non-negative compact vocab ring token ID against vocab bound."
    params := [("is_nonneg", .bool), ("tok_id", .u64), ("vocab", .u64)]
    body := .retBool irDf2CompactSlotValid1366Expr }

def irDf2HeadUseCompactOrShortlist1366Expr : BoolExpr :=
  .or (.var "shortlist_cert") (.and (.not (.var "use_shared_cert")) (.var "has_compact"))

def irDf2HeadUseCompactOrShortlist1366Fn : FnDecl :=
  { name := "df2_head_use_compact_or_shortlist_1366_ir"
    doc := "SSOT #1366: selects compact/shortlist LM head kernel in DFlash-2 enqueue_draft_body."
    params := [("shortlist_cert", .bool), ("use_shared_cert", .bool), ("has_compact", .bool)]
    body := .retBool irDf2HeadUseCompactOrShortlist1366Expr }

def irDf2RingSlotNonzero1366Expr : BoolExpr :=
  .not (.eq (.var "cur") (.lit 0))

def irDf2RingSlotNonzero1366Fn : FnDecl :=
  { name := "df2_ring_slot_nonzero_1366_ir"
    doc := "SSOT #1366: checks non-zero active DFlash-2 sequence ring slot."
    params := [("cur", .u64)]
    body := .retBool irDf2RingSlotNonzero1366Expr }

-- ============================================================================
-- 3. Qwen4 MTP Verify, Commit, Suffix Burst & Tree Guards (`qwen4_mtp.rs`)
-- ============================================================================

def irQ4VerifyKKeepValid1366Expr : BoolExpr :=
  .and (.le (.var "k_keep") (.var "draft_len"))
    (.le (.satAdd (.var "pos") (.var "k_keep")) (.var "max_ctx"))

def irQ4VerifyKKeepValid1366Fn : FnDecl :=
  { name := "q4_verify_k_keep_valid_1366_ir"
    doc := "SSOT #1366: fail-closed boundary guard enforcing k_keep <= draft_len and pos + k_keep <= max_ctx."
    params := [("k_keep", .u64), ("draft_len", .u64), ("pos", .u64), ("max_ctx", .u64)]
    body := .retBool irQ4VerifyKKeepValid1366Expr }

def irQ4MtpCtxAdmit1366Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "k_mtp"))
    (.lt (.satAdd (.var "base_pos") (.var "k_mtp")) (.var "max_ctx"))

def irQ4MtpCtxAdmit1366Fn : FnDecl :=
  { name := "q4_mtp_ctx_admit_1366_ir"
    doc := "SSOT #1366: fail-closed context admission guard enforcing k_mtp > 0 and base_pos + k_mtp < max_ctx."
    params := [("base_pos", .u64), ("k_mtp", .u64), ("max_ctx", .u64)]
    body := .retBool irQ4MtpCtxAdmit1366Expr }

def irQ4MtpCommitGraphEligible1366Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "n_tot"))
    (.or (.le (.var "n_tot") (.lit q4MtpCommitGraphMaxSmall1366))
      (.eq (.var "n_tot") (.lit q4MtpCommitChunk1366)))

def irQ4MtpCommitGraphEligible1366Fn : FnDecl :=
  { name := "q4_mtp_commit_graph_eligible_1366_ir"
    doc := "SSOT #1366: guards MTP KV commit CUDA graph buckets (1..=8 or 64)."
    params := [("n_tot", .u64)]
    body := .retBool irQ4MtpCommitGraphEligible1366Expr }

def irQ4MtpCommitIsSmallBucket1366Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "n_tot")) (.le (.var "n_tot") (.lit q4MtpCommitGraphMaxSmall1366))

def irQ4MtpCommitIsSmallBucket1366Fn : FnDecl :=
  { name := "q4_mtp_commit_is_small_bucket_1366_ir"
    doc := "SSOT #1366: checks whether MTP commit token count maps to small-graph table (1..=8)."
    params := [("n_tot", .u64)]
    body := .retBool irQ4MtpCommitIsSmallBucket1366Expr }

def irQ4MtpCommitUseFused1366Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "m")) (.le (.var "m") (.lit q4MtpCommitFusedMaxRows1366))

def irQ4MtpCommitUseFused1366Fn : FnDecl :=
  { name := "q4_mtp_commit_use_fused_1366_ir"
    doc := "SSOT #1366: guards fused MTP commit kernel row bound (1 <= m <= 16)."
    params := [("m", .u64)]
    body := .retBool irQ4MtpCommitUseFused1366Expr }

def irQ4MtpCommitUseFused4x1366Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "m"))
    (.le (.satMul (.lit 4) (.var "m")) (.lit q4MtpCommitFusedMaxRows1366))

def irQ4MtpCommitUseFused4x1366Fn : FnDecl :=
  { name := "q4_mtp_commit_use_fused_4x_1366_ir"
    doc := "SSOT #1366: guards 4-stream HC fused commit row bound (4 * m <= 16)."
    params := [("m", .u64)]
    body := .retBool irQ4MtpCommitUseFused4x1366Expr }

def irQ4MtpCommitHasMore1366Expr : BoolExpr :=
  .lt (.var "off") (.var "total")

def irQ4MtpCommitHasMore1366Fn : FnDecl :=
  { name := "q4_mtp_commit_has_more_1366_ir"
    doc := "SSOT #1366: strict progress loop guard for chunked MTP KV commit (off < total)."
    params := [("off", .u64), ("total", .u64)]
    body := .retBool irQ4MtpCommitHasMore1366Expr }

def irQ4VfSelectU641366Expr : U64Expr :=
  .ite (.var "cond") (.var "when_true") (.var "when_false")

def irQ4VfSelectU641366Fn : FnDecl :=
  { name := "q4_vf_select_u64_1366_ir"
    doc := "SSOT #1366: branchless Lean-verified u64/device-ptr/mode selector for verify & MTP dispatch."
    params := [("cond", .bool), ("when_true", .u64), ("when_false", .u64)]
    body := .retU64 irQ4VfSelectU641366Expr }

def irQ4VfHcQuantFmt1366Expr : U64Expr :=
  .ite (.var "is_fp8") (.lit 3) (.lit 0)

def irQ4VfHcQuantFmt1366Fn : FnDecl :=
  { name := "q4_vf_hc_quant_fmt_1366_ir"
    doc := "SSOT #1366: maps HC mix_down FP8 flag to x_quant_fmt code (3=FP8, 0=INT8)."
    params := [("is_fp8", .bool)]
    body := .retU64 irQ4VfHcQuantFmt1366Expr }

def irQ4VfHcFp8Bit1366Expr : U64Expr :=
  .ite (.var "is_fp8") (.lit 2) (.lit 0)

def irQ4VfHcFp8Bit1366Fn : FnDecl :=
  { name := "q4_vf_hc_fp8_bit_1366_ir"
    doc := "SSOT #1366: maps HC mix_down FP8 flag to zero_centered bitmask (2 or 0)."
    params := [("is_fp8", .bool)]
    body := .retU64 irQ4VfHcFp8Bit1366Expr }

def irQ4VfBqNonFp8Batch1366Expr : BoolExpr :=
  .and (.lt (.lit 1) (.var "b")) (.not (.var "is_fp8"))

def irQ4VfBqNonFp8Batch1366Fn : FnDecl :=
  { name := "q4_vf_bq_non_fp8_batch_1366_ir"
    doc := "SSOT #1366: guards batched non-FP8 block-quantized GEMM activation path (b > 1 && !is_fp8)."
    params := [("b", .u64), ("is_fp8", .bool)]
    body := .retBool irQ4VfBqNonFp8Batch1366Expr }

def irQ4VfQsaSparseNvfp41366Expr : BoolExpr :=
  .and (.var "sparse_active") (.var "nvfp4_tc_ok")

def irQ4VfQsaSparseNvfp41366Fn : FnDecl :=
  { name := "q4_vf_qsa_sparse_nvfp4_1366_ir"
    doc := "SSOT #1366: guards sparse QSA NVFP4 Tensor Core verify/decode path."
    params := [("sparse_active", .bool), ("nvfp4_tc_ok", .bool)]
    body := .retBool irQ4VfQsaSparseNvfp41366Expr }

def irQ4VfQsaDensePair1366Expr : BoolExpr :=
  .and (.not (.var "sparse_active"))
    (.and (.le (.lit 2) (.var "b")) (.eq (.mod (.var "b") (.lit 2)) (.lit 0)))

def irQ4VfQsaDensePair1366Fn : FnDecl :=
  { name := "q4_vf_qsa_dense_pair_1366_ir"
    doc := "SSOT #1366: guards 2-query dense paired QSA verify sweep (!sparse && b >= 2 && b % 2 == 0)."
    params := [("sparse_active", .bool), ("b", .u64)]
    body := .retBool irQ4VfQsaDensePair1366Expr }

def irQ4VfQsaFastB8I81366Expr : BoolExpr :=
  .and (.var "fast_b8") (.eq (.var "ki8") (.lit 1))

def irQ4VfQsaFastB8I81366Fn : FnDecl :=
  { name := "q4_vf_qsa_fast_b8_i8_1366_ir"
    doc := "SSOT #1366: guards fast B=8 INT8 QSA verify path."
    params := [("fast_b8", .bool), ("ki8", .u64)]
    body := .retBool irQ4VfQsaFastB8I81366Expr }

def irQ4VfCertHeadEligible1366Expr : BoolExpr :=
  .and (.not (.var "allow_bitset_active"))
    (.and (.var "has_cert_head") (.lt (.lit 0) (.var "shortlist_k")))

def irQ4VfCertHeadEligible1366Fn : FnDecl :=
  { name := "q4_vf_cert_head_eligible_1366_ir"
    doc := "SSOT #1366: proves CertHead is bypassed when grammar mask active or shortlist_k == 0."
    params := [("allow_bitset_active", .bool), ("has_cert_head", .bool), ("shortlist_k", .u64)]
    body := .retBool irQ4VfCertHeadEligible1366Expr }

def irQ4MtpTop1BlockX1366Expr : U64Expr :=
  .ite (.not (.eq (.var "emit_flag") (.lit 0)))
    (.lit q4MtpTop1BlockSampling1366) (.lit q4MtpTop1BlockGreedy1366)

def irQ4MtpTop1BlockX1366Fn : FnDecl :=
  { name := "q4_mtp_top1_block_x_1366_ir"
    doc := "SSOT #1366: selects MTP top-1 reduction block size (256 sampling vs 512 greedy)."
    params := [("emit_flag", .u64)]
    body := .retU64 irQ4MtpTop1BlockX1366Expr }

def irQ4MtpTokInVocab1366Expr : BoolExpr :=
  .and (.var "is_nonneg") (.lt (.var "tok_id") (.lit q4Vocab1366))

def irQ4MtpTokInVocab1366Fn : FnDecl :=
  { name := "q4_mtp_tok_in_vocab_1366_ir"
    doc := "SSOT #1366: validates candidate token ID within [0, Q4_VOCAB)."
    params := [("is_nonneg", .bool), ("tok_id", .u64)]
    body := .retBool irQ4MtpTokInVocab1366Expr }

def irQ4MtpDraftNInit1366Expr : U64Expr :=
  .min (.var "k")
    (.ite (.var "has_scores") (.lit 1)
      (.ite (.le (.lit 1950) (.var "ema_milli")) (.lit 3)
        (.ite (.le (.lit 1400) (.var "ema_milli")) (.lit 2) (.lit 1))))

def irQ4MtpDraftNInit1366Fn : FnDecl :=
  { name := "q4_mtp_draft_n_init_1366_ir"
    doc := "SSOT #1366: computes bounded initial multi-step MTP draft width (<= min(k, 3))."
    params := [("has_scores", .bool), ("ema_milli", .u64), ("k", .u64)]
    body := .retU64 irQ4MtpDraftNInit1366Expr }

def irQ4MtpDraftDepthFromProb1366Expr : U64Expr :=
  .ite (.lt (.var "p_milli") (.lit 400)) (.lit 1) (.lit 2)

def irQ4MtpDraftDepthFromProb1366Fn : FnDecl :=
  { name := "q4_mtp_draft_depth_from_prob_1366_ir"
    doc := "SSOT #1366: selects MTP draft depth 1 or 2 from top-1 probability in milli-units."
    params := [("p_milli", .u64)]
    body := .retU64 irQ4MtpDraftDepthFromProb1366Expr }

def irQ4MtpStepHasMore1366Expr : BoolExpr :=
  .lt (.satAdd (.var "step") (.lit 1)) (.var "k")

def irQ4MtpStepHasMore1366Fn : FnDecl :=
  { name := "q4_mtp_step_has_more_1366_ir"
    doc := "SSOT #1366: guards remaining draft step check (step + 1 < k)."
    params := [("step", .u64), ("k", .u64)]
    body := .retBool irQ4MtpStepHasMore1366Expr }

def irQ4MtpIdxRingStep01366Expr : BoolExpr :=
  .and (.eq (.var "step") (.lit 0)) (.not (.eq (.var "idx_ring_ptr") (.lit 0)))

def irQ4MtpIdxRingStep01366Fn : FnDecl :=
  { name := "q4_mtp_idx_ring_step0_1366_ir"
    doc := "SSOT #1366: guards step-0 QSA index ring capture when ring pointer is non-null."
    params := [("step", .u64), ("idx_ring_ptr", .u64)]
    body := .retBool irQ4MtpIdxRingStep01366Expr }

def irQ4SuffixMinMatch1366Expr : U64Expr :=
  .ite (.le (.lit 1) (.var "streak"))
    (.lit q4MtpSuffixMinMatchStreak1366) (.lit q4MtpSuffixMinMatchCold1366)

def irQ4SuffixMinMatch1366Fn : FnDecl :=
  { name := "q4_suffix_min_match_1366_ir"
    doc := "SSOT #1366: selects suffix copy minimum match length (6 on streak, 8 cold)."
    params := [("streak", .u64)]
    body := .retU64 irQ4SuffixMinMatch1366Expr }

def irQ4SuffixBurstValid1366Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "burst_len"))
    (.le (.min (.lit q4MtpSuffixMinBurst1366) (.var "cap")) (.var "burst_len"))

def irQ4SuffixBurstValid1366Fn : FnDecl :=
  { name := "q4_suffix_burst_valid_1366_ir"
    doc := "SSOT #1366: validates suffix/pattern burst length against min(4, cap)."
    params := [("burst_len", .u64), ("cap", .u64)]
    body := .retBool irQ4SuffixBurstValid1366Expr }

def irQ4SuffixStreakGood1366Expr : BoolExpr :=
  .le (.lit q4MtpSuffixMinBurst1366) (.var "acc")

def irQ4SuffixStreakGood1366Fn : FnDecl :=
  { name := "q4_suffix_streak_good_1366_ir"
    doc := "SSOT #1366: promotes suffix copy streak when accepted >= 4."
    params := [("acc", .u64)]
    body := .retBool irQ4SuffixStreakGood1366Expr }

def irQ4SuffixStreakReset1366Expr : BoolExpr :=
  .le (.var "acc") (.lit 1)

def irQ4SuffixStreakReset1366Fn : FnDecl :=
  { name := "q4_suffix_streak_reset_1366_ir"
    doc := "SSOT #1366: enters cooldown and resets suffix streak when accepted <= 1."
    params := [("acc", .u64)]
    body := .retBool irQ4SuffixStreakReset1366Expr }

def irQ4SuffixMatchCanExtend1366Expr : BoolExpr :=
  .and (.lt (.var "m") (.lit q4MtpSuffixMaxMatch1366))
    (.and (.lt (.var "m") (.var "end_pos")) (.lt (.var "m") (.var "n")))

def irQ4SuffixMatchCanExtend1366Fn : FnDecl :=
  { name := "q4_suffix_match_can_extend_1366_ir"
    doc := "SSOT #1366: proves safe reverse indexing (m < 64 && m < end_pos && m < n)."
    params := [("m", .u64), ("end_pos", .u64), ("n", .u64)]
    body := .retBool irQ4SuffixMatchCanExtend1366Expr }

def irQ4SuffixDisambigTake1366Expr : U64Expr :=
  .ite (.or (.eq (.var "n_hits") (.lit 1))
            (.le (.satAdd (.var "second_m") (.lit 2)) (.var "best_m")))
    (.var "target_k")
    (.ite (.le (.lit q4MtpSuffixMinBurst1366) (.var "max_agree_tied"))
      (.min (.var "max_agree_tied") (.var "target_k"))
      (.lit 0))

def irQ4SuffixDisambigTake1366Fn : FnDecl :=
  { name := "q4_suffix_disambig_take_1366_ir"
    doc := "SSOT #1366: computes disambiguated suffix copy take_len bounded by <= target_k."
    params := [("n_hits", .u64), ("best_m", .u64), ("second_m", .u64), ("max_agree_tied", .u64), ("target_k", .u64)]
    body := .retU64 irQ4SuffixDisambigTake1366Expr }

def irQ4SuffixNearTie1366Expr : BoolExpr :=
  .le (.satSub (.var "best_m") (.lit 1)) (.var "other_m")

def irQ4SuffixNearTie1366Fn : FnDecl :=
  { name := "q4_suffix_near_tie_1366_ir"
    doc := "SSOT #1366: identifies near-tied suffix hit within 1 token of best match."
    params := [("other_m", .u64), ("best_m", .u64)]
    body := .retBool irQ4SuffixNearTie1366Expr }

def irQ4VerifyAdaptiveCapOk1366Expr : BoolExpr :=
  .and (.var "adaptive_greedy") (.le (.lit 5) (.var "cap"))

def irQ4VerifyAdaptiveCapOk1366Fn : FnDecl :=
  { name := "q4_verify_adaptive_cap_ok_1366_ir"
    doc := "SSOT #1366: guards adaptive greedy tree speculation requiring cap >= 5."
    params := [("adaptive_greedy", .bool), ("cap", .u64)]
    body := .retBool irQ4VerifyAdaptiveCapOk1366Expr }

def irQ4VerifyTreeIncomplete1366Expr : BoolExpr :=
  .lt (.var "acc") (.var "d")

def irQ4VerifyTreeIncomplete1366Fn : FnDecl :=
  { name := "q4_verify_tree_incomplete_1366_ir"
    doc := "SSOT #1366: detects partial acceptance requiring KV rollback / tail fixup (acc < d)."
    params := [("acc", .u64), ("d", .u64)]
    body := .retBool irQ4VerifyTreeIncomplete1366Expr }

def irQ4VerifyAnchorPrimary1366Expr : BoolExpr :=
  .lt (.var "h") (.lit 8)

def irQ4VerifyAnchorPrimary1366Fn : FnDecl :=
  { name := "q4_verify_anchor_primary_1366_ir"
    doc := "SSOT #1366: classifies first 8 Engram SSD anchor heads as primary."
    params := [("h", .u64)]
    body := .retBool irQ4VerifyAnchorPrimary1366Expr }

def irQ4VerifyPmfPick1366Expr : BoolExpr :=
  .or (.var "u_lt_run") (.eq (.satAdd (.var "idx") (.lit 1)) (.var "len"))

def irQ4VerifyPmfPick1366Fn : FnDecl :=
  { name := "q4_verify_pmf_pick_1366_ir"
    doc := "SSOT #1366: terminates discrete PMF inverse-CDF scan cleanly on hit or last element."
    params := [("u_lt_run", .bool), ("idx", .u64), ("len", .u64)]
    body := .retBool irQ4VerifyPmfPick1366Expr }

def irQ4MtpGraphKeyStale1366Expr : BoolExpr :=
  .not (.eq (.var "cached_key") (.var "want_key"))

def irQ4MtpGraphKeyStale1366Fn : FnDecl :=
  { name := "q4_mtp_graph_key_stale_1366_ir"
    doc := "SSOT #1366: invalidates cached MTP CUDA graphs when packed graph key changes."
    params := [("cached_key", .u64), ("want_key", .u64)]
    body := .retBool irQ4MtpGraphKeyStale1366Expr }

def irQ4MtpSparseStale1366Expr : BoolExpr :=
  .not (.eq (.ite (.var "active_sparse") (.lit 1) (.lit 0))
            (.ite (.var "want_sparse") (.lit 1) (.lit 0)))

def irQ4MtpSparseStale1366Fn : FnDecl :=
  { name := "q4_mtp_sparse_stale_1366_ir"
    doc := "SSOT #1366: detects sparse/dense mode transition requiring decode-state sync."
    params := [("active_sparse", .bool), ("want_sparse", .bool)]
    body := .retBool irQ4MtpSparseStale1366Expr }

def irQ4MtpExtWideInit1366Expr : BoolExpr :=
  .le (.lit 3) (.var "n_init")

def irQ4MtpExtWideInit1366Fn : FnDecl :=
  { name := "q4_mtp_ext_wide_init_1366_ir"
    doc := "SSOT #1366: selects extended tau threshold when initial multi-step draft >= 3."
    params := [("n_init", .u64)]
    body := .retBool irQ4MtpExtWideInit1366Expr }

-- ============================================================================
-- 4. Qwen3.8 MTP Speculative Decode & Chunked KV Guards (`qwen38_mtp.rs`)
-- ============================================================================

def irQ38SpecCanRun1366Expr : BoolExpr :=
  .and (.lt (.var "emitted") (.var "max_new_tokens")) (.not (.var "is_stop"))

def irQ38SpecCanRun1366Fn : FnDecl :=
  { name := "q38_spec_can_run_1366_ir"
    doc := "SSOT #1366: loop/entry guard ensuring emitted < max_new_tokens and !is_stop."
    params := [("max_new_tokens", .u64), ("emitted", .u64), ("is_stop", .bool)]
    body := .retBool irQ38SpecCanRun1366Expr }

def irQ38SpecIsFinalTok1366Expr : BoolExpr :=
  .eq (.satAdd (.var "emitted") (.lit 1)) (.var "max_new_tokens")

def irQ38SpecIsFinalTok1366Fn : FnDecl :=
  { name := "q38_spec_is_final_tok_1366_ir"
    doc := "SSOT #1366: detects final remaining decode token (emitted + 1 == max_new_tokens)."
    params := [("emitted", .u64), ("max_new_tokens", .u64)]
    body := .retBool irQ38SpecIsFinalTok1366Expr }

def irQ38SpecAcceptContinues1366Expr : BoolExpr :=
  .and (.lt (.satAdd (.var "a") (.lit 1)) (.var "seq_len")) (.var "tok_match")

def irQ38SpecAcceptContinues1366Fn : FnDecl :=
  { name := "q38_spec_accept_continues_1366_ir"
    doc := "SSOT #1366: bounded greedy speculative acceptance guard proving a + 1 < seq_len."
    params := [("a", .u64), ("seq_len", .u64), ("tok_match", .bool)]
    body := .retBool irQ38SpecAcceptContinues1366Expr }

def irQ38SpecCommitHasTail1366Expr : BoolExpr :=
  .lt (.satAdd (.var "commit_row") (.lit 1)) (.var "seq_len")

def irQ38SpecCommitHasTail1366Fn : FnDecl :=
  { name := "q38_spec_commit_has_tail_1366_ir"
    doc := "SSOT #1366: guards trailing MTP KV commit row (commit_row + 1 < seq_len)."
    params := [("commit_row", .u64), ("seq_len", .u64)]
    body := .retBool irQ38SpecCommitHasTail1366Expr }

def irQ38SpecHistNeedsGrow1366Expr : BoolExpr :=
  .le (.var "hist_len") (.var "a")

def irQ38SpecHistNeedsGrow1366Fn : FnDecl :=
  { name := "q38_spec_hist_needs_grow_1366_ir"
    doc := "SSOT #1366: guards accept_hist resize prior to indexing accept_hist[a]."
    params := [("hist_len", .u64), ("a", .u64)]
    body := .retBool irQ38SpecHistNeedsGrow1366Expr }

def irQ38SpecDraftWithinCap1366Expr : BoolExpr :=
  .le (.satAdd (.var "k") (.lit 1)) (.var "cap")

def irQ38SpecDraftWithinCap1366Fn : FnDecl :=
  { name := "q38_spec_draft_within_cap_1366_ir"
    doc := "SSOT #1366: guards Qwen3.8 MTP draft extension against context/request cap."
    params := [("k", .u64), ("cap", .u64)]
    body := .retBool irQ38SpecDraftWithinCap1366Expr }

def irQ38SpecReserveAdaptiveWide1366Expr : BoolExpr :=
  .and (.var "adaptive") (.le (.lit q38MtpAdaptiveMinK1366) (.var "k_max"))

def irQ38SpecReserveAdaptiveWide1366Fn : FnDecl :=
  { name := "q38_spec_reserve_adaptive_wide_1366_ir"
    doc := "SSOT #1366: guards wide adaptive verify reservation when k_max >= 8."
    params := [("adaptive", .bool), ("k_max", .u64)]
    body := .retBool irQ38SpecReserveAdaptiveWide1366Expr }

def irQ38MtpQsaUseSparse1366Expr : BoolExpr :=
  .lt (.lit q38MtpQsaSparseBlocks1366) (.div (.satAdd (.var "pos") (.lit 1)) (.lit 4))

def irQ38MtpQsaUseSparse1366Fn : FnDecl :=
  { name := "q38_mtp_qsa_use_sparse_1366_ir"
    doc := "SSOT #1366: exact sparse QSA activation threshold ((pos + 1) / 4 > 512)."
    params := [("pos", .u64)]
    body := .retBool irQ38MtpQsaUseSparse1366Expr }

def irQ38MtpGemmTcEligible1366Expr : BoolExpr :=
  .and (.le (.lit 3) (.var "bc")) (.eq (.mod (.var "cols") (.lit 32)) (.lit 0))

def irQ38MtpGemmTcEligible1366Fn : FnDecl :=
  { name := "q38_mtp_gemm_tc_eligible_1366_ir"
    doc := "SSOT #1366: guards Tensor Core chunked GEMM path (bc >= 3 && cols % 32 == 0)."
    params := [("bc", .u64), ("cols", .u64)]
    body := .retBool irQ38MtpGemmTcEligible1366Expr }

def irQ38MtpHcGridCols1366Expr : U64Expr :=
  .ite (.eq (.var "has_inj") (.lit 1))
    (.lit q38MtpHcInjCols1366) (.lit q38MtpHcBaseCols1366)

def irQ38MtpHcGridCols1366Fn : FnDecl :=
  { name := "q38_mtp_hc_grid_cols_1366_ir"
    doc := "SSOT #1366: selects Qwen3.8 MTP HC grid width (41 with injection, 40 without)."
    params := [("has_inj", .u64)]
    body := .retU64 irQ38MtpHcGridCols1366Expr }

def irQ38MtpCompactActive1366Expr : BoolExpr :=
  .and (.var "has_compact") (.not (.eq (.var "lm_head_bi") (.lit 0)))

def irQ38MtpCompactActive1366Fn : FnDecl :=
  { name := "q38_mtp_compact_active_1366_ir"
    doc := "SSOT #1366: guards Qwen3.8 compact vocab LM head dispatch (affine Q4 only)."
    params := [("has_compact", .bool), ("lm_head_bi", .u64)]
    body := .retBool irQ38MtpCompactActive1366Expr }

def irQ38MtpEmbedIsQ81366Expr : BoolExpr :=
  .eq (.var "embed_bi") (.lit 0)

def irQ38MtpEmbedIsQ81366Fn : FnDecl :=
  { name := "q38_mtp_embed_is_q8_1366_ir"
    doc := "SSOT #1366: selects symmetric Q8 (bi == 0) vs affine Q4 embedding kernel."
    params := [("embed_bi", .u64)]
    body := .retBool irQ38MtpEmbedIsQ81366Expr }

-- ============================================================================
-- 5. Formal Theorems (Boundedness, Non-Overflow, Fail-Closed Safety)
-- ============================================================================

theorem df2_meta_slot_ring_bounds_1366 (slot : Nat) :
    let env : Env := { u64Val := fun _ => slot, boolVal := fun _ => false }
    let off := evalU64 env irDf2MetaSlotByteOffset1366Expr
    (evalBool env irDf2MetaSlotInBounds1366Expr = true ↔ slot < 8) ∧
    off + q4Df2SlotBytes1366 ≤ q4Df2MetaSlots1366 * q4Df2SlotBytes1366 := by
  simp only [irDf2MetaSlotByteOffset1366Expr, irDf2MetaSlotInBounds1366Expr,
    evalU64, evalBool, satMul64, q4Df2MetaSlots1366, q4Df2SlotBytes1366]
  have h7 : Nat.min u64MaxNat 7 = 7 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h512 : Nat.min u64MaxNat 512 = 512 := by decide
  simp only [h7, h8, h512]
  constructor
  · simp [decide_eq_true_eq]
  · have hmin : Nat.min slot 7 ≤ 7 := Nat.min_le_right _ _
    have hmul : Nat.min slot 7 * 512 ≤ 3584 := by omega
    have hsat : Nat.min u64MaxNat (Nat.min slot 7 * 512) ≤ 3584 :=
      Nat.le_trans (Nat.min_le_right _ _) hmul
    omega

theorem df2_note_tokens_tail_bounded_1366 (len : Nat) :
    let env : Env := { u64Val := fun _ => len, boolVal := fun _ => false }
    let st := evalU64 env irDf2NoteTokensTailStart1366Expr
    st ≤ len ∧ len - st ≤ q4Df2NoteTailMax1366 := by
  simp only [irDf2NoteTokensTailStart1366Expr, evalU64, evalBool, q4Df2NoteTailMax1366]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h16k : Nat.min u64MaxNat 16384 = 16384 := by decide
  simp only [h0, h16k]
  split
  · rename_i hlt
    have hgt : 16384 < len := of_decide_eq_true hlt
    omega
  · rename_i hge
    simp only [decide_eq_true_eq] at hge
    omega

theorem df2_merge_block_warp_aligned_1366 (nChunks : Nat) :
    let env : Env := { u64Val := fun _ => nChunks, boolVal := fun _ => false }
    let blk := evalU64 env irDf2MergeBlockThreads1366Expr
    (blk = 32 ∨ blk = 256) ∧ blk % 32 = 0 := by
  simp only [irDf2MergeBlockThreads1366Expr, evalU64, evalBool,
    q4Df2MergeBlkSmall1366, q4Df2MergeBlkWide1366]
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  simp only [h32, h256]
  split <;> simp

theorem df2_tau_regime_closed_1366 (fixedK hasEnv isSamp : Bool) (ema : Nat) :
    let env : Env :=
      { u64Val := fun _ => ema
        boolVal := fun
          | "fixed_k" => fixedK
          | "has_env_tau" => hasEnv
          | "is_sampling" => isSamp
          | _ => false }
    evalU64 env irDf2TauRegime1366Expr ≤ 7 := by
  simp only [irDf2TauRegime1366Expr, evalU64, evalBool]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h5 : Nat.min u64MaxNat 5 = 5 := by decide
  have h6 : Nat.min u64MaxNat 6 = 6 := by decide
  have h7 : Nat.min u64MaxNat 7 = 7 := by decide
  simp only [h0, h1, h2, h3, h4, h5, h6, h7]
  cases fixedK <;> cases hasEnv <;> cases isSamp <;>
    simp only [Bool.false_eq_true, ↓reduceIte] <;>
    (try split) <;> (try split) <;> omega

theorem q4_verify_k_keep_fail_closed_1366 (kKeep draftLen pos maxCtx : Nat)
    (hNoOv : pos + kKeep ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun
          | "k_keep" => kKeep
          | "draft_len" => draftLen
          | "pos" => pos
          | "max_ctx" => maxCtx
          | _ => 0
        boolVal := fun _ => false }
    evalBool env irQ4VerifyKKeepValid1366Expr = true ↔
      (kKeep ≤ draftLen ∧ pos + kKeep ≤ maxCtx) := by
  simp only [irQ4VerifyKKeepValid1366Expr, evalBool, evalU64, satAdd64]
  have heq : Nat.min u64MaxNat (pos + kKeep) = pos + kKeep := Nat.min_eq_right hNoOv
  simp [heq, Bool.and_eq_true, decide_eq_true_eq]

theorem q4_mtp_ctx_admit_fail_closed_1366 (basePos kMtp maxCtx : Nat)
    (hNoOv : basePos + kMtp ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun
          | "base_pos" => basePos
          | "k_mtp" => kMtp
          | "max_ctx" => maxCtx
          | _ => 0
        boolVal := fun _ => false }
    evalBool env irQ4MtpCtxAdmit1366Expr = true ↔
      (0 < kMtp ∧ basePos + kMtp < maxCtx) := by
  simp only [irQ4MtpCtxAdmit1366Expr, evalBool, evalU64, satAdd64]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have heq : Nat.min u64MaxNat (basePos + kMtp) = basePos + kMtp := Nat.min_eq_right hNoOv
  simp [h0, heq, Bool.and_eq_true, decide_eq_true_eq]

theorem q4_vf_cert_head_bypass_1366 (allowBitset hasCert : Bool) (shortlistK : Nat)
    (hBypass : allowBitset = true ∨ hasCert = false ∨ shortlistK = 0) :
    let env : Env :=
      { u64Val := fun _ => shortlistK
        boolVal := fun
          | "allow_bitset_active" => allowBitset
          | "has_cert_head" => hasCert
          | _ => false }
    evalBool env irQ4VfCertHeadEligible1366Expr = false := by
  simp only [irQ4VfCertHeadEligible1366Expr, evalBool, evalU64]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  simp only [h0]
  rcases hBypass with hA | hC | hK
  · simp [hA]
  · simp [hC]
  · simp [hK]

theorem q4_suffix_disambig_take_bounded_1366
    (nHits bestM secondM maxAgree targetK : Nat) :
    let env : Env :=
      { u64Val := fun
          | "n_hits" => nHits
          | "best_m" => bestM
          | "second_m" => secondM
          | "max_agree_tied" => maxAgree
          | "target_k" => targetK
          | _ => 0
        boolVal := fun _ => false }
    evalU64 env irQ4SuffixDisambigTake1366Expr ≤ targetK := by
  simp only [irQ4SuffixDisambigTake1366Expr, evalU64, evalBool, q4MtpSuffixMinBurst1366]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  simp only [h0]
  split
  · exact Nat.le_refl _
  · split
    · exact Nat.min_le_right _ _
    · omega

theorem q4_mtp_draft_n_init_bounded_1366 (hasScores : Bool) (ema k : Nat) :
    let env : Env :=
      { u64Val := fun
          | "ema_milli" => ema
          | "k" => k
          | _ => 0
        boolVal := fun _ => hasScores }
    let out := evalU64 env irQ4MtpDraftNInit1366Expr
    out ≤ k ∧ out ≤ 3 := by
  simp only [irQ4MtpDraftNInit1366Expr, evalU64, evalBool]
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  simp only [h1, h2, h3]
  constructor
  · exact Nat.min_le_left _ _
  · refine Nat.le_trans (Nat.min_le_right _ _) ?_
    cases hasScores <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · repeat (split <;> try omega)
    · omega

theorem q38_spec_accept_in_bounds_1366 (a seqLen : Nat) (tokMatch : Bool)
    (hNoOv : a + 1 ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun
          | "a" => a
          | "seq_len" => seqLen
          | _ => 0
        boolVal := fun _ => tokMatch }
    evalBool env irQ38SpecAcceptContinues1366Expr = true →
      a + 1 < seqLen ∧ tokMatch = true := by
  simp only [irQ38SpecAcceptContinues1366Expr, evalBool, evalU64, satAdd64]
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have heq : Nat.min u64MaxNat (a + 1) = a + 1 := Nat.min_eq_right hNoOv
  simp [h1, heq, Bool.and_eq_true, decide_eq_true_eq]

theorem q38_mtp_hc_grid_cols_bounds_1366 (hasInj : Nat) :
    let env : Env := { u64Val := fun _ => hasInj, boolVal := fun _ => false }
    let cols := evalU64 env irQ38MtpHcGridCols1366Expr
    cols = 40 ∨ cols = 41 := by
  simp only [irQ38MtpHcGridCols1366Expr, evalU64, evalBool,
    q38MtpHcBaseCols1366, q38MtpHcInjCols1366]
  have h40 : Nat.min u64MaxNat 40 = 40 := by decide
  have h41 : Nat.min u64MaxNat 41 = 41 := by decide
  simp only [h40, h41]
  split <;> simp

theorem q38_mtp_qsa_sparse_equiv_1366 (pos : Nat) (hNoOv : pos + 1 ≤ u64MaxNat) :
    let env : Env := { u64Val := fun _ => pos, boolVal := fun _ => false }
    evalBool env irQ38MtpQsaUseSparse1366Expr = true ↔ 512 < (pos + 1) / 4 := by
  simp only [irQ38MtpQsaUseSparse1366Expr, evalBool, evalU64, satAdd64, q38MtpQsaSparseBlocks1366]
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h512 : Nat.min u64MaxNat 512 = 512 := by decide
  have heq : Nat.min u64MaxNat (pos + 1) = pos + 1 := Nat.min_eq_right hNoOv
  simp [h1, h4, h512, heq, decide_eq_true_eq]

-- ============================================================================
-- 6. Export List for `Emit.lean`
-- ============================================================================

def specDecodeClusterSsot1366Fns : List FnDecl :=
  [ irDf2MetaSlotInBounds1366Fn
  , irDf2MetaSlotByteOffset1366Fn
  , irDf2CommitTapBatchEligible1366Fn
  , irDf2CommitBatchHasMore1366Fn
  , irDf2GraphCacheAdmit1366Fn
  , irDf2MergeBlockThreads1366Fn
  , irDf2NoteTokensTailStart1366Fn
  , irDf2TauRegime1366Fn
  , irDf2CompactSlotValid1366Fn
  , irDf2HeadUseCompactOrShortlist1366Fn
  , irDf2RingSlotNonzero1366Fn
  , irQ4VerifyKKeepValid1366Fn
  , irQ4MtpCtxAdmit1366Fn
  , irQ4MtpCommitGraphEligible1366Fn
  , irQ4MtpCommitIsSmallBucket1366Fn
  , irQ4MtpCommitUseFused1366Fn
  , irQ4MtpCommitUseFused4x1366Fn
  , irQ4MtpCommitHasMore1366Fn
  , irQ4VfSelectU641366Fn
  , irQ4VfHcQuantFmt1366Fn
  , irQ4VfHcFp8Bit1366Fn
  , irQ4VfBqNonFp8Batch1366Fn
  , irQ4VfQsaSparseNvfp41366Fn
  , irQ4VfQsaDensePair1366Fn
  , irQ4VfQsaFastB8I81366Fn
  , irQ4VfCertHeadEligible1366Fn
  , irQ4MtpTop1BlockX1366Fn
  , irQ4MtpTokInVocab1366Fn
  , irQ4MtpDraftNInit1366Fn
  , irQ4MtpDraftDepthFromProb1366Fn
  , irQ4MtpStepHasMore1366Fn
  , irQ4MtpIdxRingStep01366Fn
  , irQ4SuffixMinMatch1366Fn
  , irQ4SuffixBurstValid1366Fn
  , irQ4SuffixStreakGood1366Fn
  , irQ4SuffixStreakReset1366Fn
  , irQ4SuffixMatchCanExtend1366Fn
  , irQ4SuffixDisambigTake1366Fn
  , irQ4SuffixNearTie1366Fn
  , irQ4VerifyAdaptiveCapOk1366Fn
  , irQ4VerifyTreeIncomplete1366Fn
  , irQ4VerifyAnchorPrimary1366Fn
  , irQ4VerifyPmfPick1366Fn
  , irQ4MtpGraphKeyStale1366Fn
  , irQ4MtpSparseStale1366Fn
  , irQ4MtpExtWideInit1366Fn
  , irQ38SpecCanRun1366Fn
  , irQ38SpecIsFinalTok1366Fn
  , irQ38SpecAcceptContinues1366Fn
  , irQ38SpecCommitHasTail1366Fn
  , irQ38SpecHistNeedsGrow1366Fn
  , irQ38SpecDraftWithinCap1366Fn
  , irQ38SpecReserveAdaptiveWide1366Fn
  , irQ38MtpQsaUseSparse1366Fn
  , irQ38MtpGemmTcEligible1366Fn
  , irQ38MtpHcGridCols1366Fn
  , irQ38MtpCompactActive1366Fn
  , irQ38MtpEmbedIsQ81366Fn ]

end LeanSonic.Proofs.SpecDecodeClusterSsot1366
