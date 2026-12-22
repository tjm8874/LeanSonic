/-
  LeanSonic — Muse-Glimmer-1.5 `v3.7.0` SOL, Batched DFlash-2, Fused cuBLASLt &
  Interleaved Scheduler SSOT
  ==============================================================================
  Single-location Lean 4 SSOT constants, `LowRustIR` runtime guards, and
  constructive bounds/safety/equivalence proofs (`0 sorry`, `0 native_decide`,
  `0` custom axioms) covering every `v3.7.0` optimization and invariant across:
    - `crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`
    - `crates/leansonic-core/src/muse_glimmer_gpu/dflash2.rs`
    - `crates/leansonic-core/src/muse_glimmer_gpu/cublaslt_nvfp4.rs`
    - `crates/leansonic-cli/src/serve_muse_glimmer.rs`
  Composes directly with `LeanSonic.Proofs.MuseGlimmer` and
  `LeanSonic.Proofs.MuseGlimmerSsot1236` (Rule 7).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer
import LeanSonic.Proofs.MuseGlimmerSsot1236

namespace LeanSonic.Proofs.MuseGlimmerSsotV370

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmer
open LeanSonic.Proofs.MuseGlimmerSsot1236

-- ============================================================================
-- 1. Derived Geometry, Fused cuBLASLt, Scratch Slimming & Scheduler SSOT
-- ============================================================================

def mgQDimV370 : Nat := mgQDim                                      -- 4096
def mgKvDimV370 : Nat := mgKvDim                                    -- 256
def mgFusedQkvgDimV370 : Nat := mgQDim + 2 * mgKvDim + mgQDim       -- 8704
def mgFusedGateUpDimV370 : Nat := 2 * mgInterSize                   -- 39936

def mgDf2QDimV370 : Nat := mgNumHeads * mgHeadDim                   -- 4096
def mgDf2KvDimV370 : Nat := mgDf2KvHeads * mgHeadDim                -- 1024
def mgDf2BatchLogitsCapV370 : Nat := 64                             -- B_target <= 64
def mgDf2Bf16PartMaxSplitsV370 : Nat := 13
def mgDf2Bf16PartCapV370 : Nat :=
  mgDf2Bf16PartMaxSplitsV370 * mgDf2BlockSize * mgDf2DynDim1236     -- 346,112 f32
def mgDf2BidirMinRowsSlotsV370 : Nat := 8

-- Lever 6 slimmed scratch row bounds
def mgX1ScratchRowsV370 : Nat := 32
def mgNormBufRowsV370 : Nat := 64
def mgMlpMidLtRowsV370 : Nat := 64

-- Hybrid Blackwell cuBLASLt NVFP4 dispatch & autotune ABI (`CUDA_R_16BF = 14`)
def mgCudaR16BfV370 : Nat := 14
def mgCublasRtldNowV370 : Nat := 2
def mgCublasTuneMaxAlgosV370 : Nat := 8
def mgCublasTuneWarmupItersV370 : Nat := 2
def mgCublasTuneLargeMV370 : Nat := 100000
def mgCublasTuneLargeMItersV370 : Nat := 4
def mgCublasTuneMinItersV370 : Nat := 8
def mgLtLmHeadMinMV370 : Nat := 65536
def mgLtLmHeadMinBV370 : Nat := 15
def mgLtGemvMinMV370 : Nat := 1024
def mgLtPadAlignV370 : Nat := 16

-- Interleaved long-prompt scheduler (`serve_muse_glimmer.rs`)
def mgLongPromptInterleaveThresholdV370 : Nat := 512
def mgInterleaveHeaderBurstV370 : Nat := 6

-- Long-context solo DFlash-2 adaptive verify width (`#1260`, clean-room basalt#3519)
def mgSoloAdaptiveMinPos1260 : Nat := 8192
def mgSoloVerifyBuckets1260 : Nat := 4

-- DFlash-2 single-quantization fused QKV + 5-layer K/V commit (`#1256`)
def mgDf2QkvCtas1256 : Nat := 192           -- 4096/32 + 1024/32 + 1024/32 = 128 + 32 + 32
def mgDf2Kv5lMatrices1256 : Nat := 10       -- 5 assistant layers * {K, V}
def mgDf2Kv5lRowBytes1256 : Nat := 40960    -- 10 * 1024 * 4 bytes per committed token row

-- Batched DFlash-2 Split-KV trailing empty-split pruning (`#1272`)
def mgSplitKvTileRows1272 : Nat := 64       -- 64-row KV tile in `mg_gqa16_splitkv_part_tc`
def mgSplitKvSwaMaxSplits1272 : Nat := 16   -- SWA split cap (`Global = mgMaxSplitKvSplits1236 = 64`)
def mgSplitKvBlockYWidth1272 : Nat := 8     -- max query rows per `grid.y` block (`w = min(k, 8)`)
def mgSplitKvMergeUnroll1272 : Nat := 4     -- `mg_gqa16_splitkv_merge` 4x-unrolled loop granularity (`nsys`/`SASS`)

-- ============================================================================
-- 2. Constructive Geometry & Alignment Theorems
-- ============================================================================

theorem mg_fused_concat_128_aligned_v370 :
    mgQDimV370 % 128 = 0 ∧
    mgKvDimV370 % 128 = 0 ∧
    mgInterSize % 128 = 0 ∧
    mgFusedQkvgDimV370 = 8704 ∧
    mgFusedGateUpDimV370 = 39936 := by
  unfold mgQDimV370 mgKvDimV370 mgFusedQkvgDimV370 mgFusedGateUpDimV370
    mgQDim mgKvDim mgNumHeads mgNumKvHeads mgHeadDim mgInterSize
  decide

theorem mg_df2_derived_qkv_dims_v370 :
    mgDf2QDimV370 = 4096 ∧
    mgDf2KvDimV370 = 1024 ∧
    mgDf2Bf16PartCapV370 = 346112 := by
  unfold mgDf2QDimV370 mgDf2KvDimV370 mgDf2Bf16PartCapV370
    mgDf2Bf16PartMaxSplitsV370 mgDf2BlockSize mgDf2DynDim1236
    mgNumHeads mgDf2KvHeads mgHeadDim mgHiddenSize
  decide

theorem mg_slim_scratch_bounds_v370 :
    mgX1ScratchRowsV370 = 32 ∧
    mgNormBufRowsV370 = mgDf2BatchLogitsCapV370 ∧
    mgMlpMidLtRowsV370 = mgDf2BatchLogitsCapV370 ∧
    mgDf2BlockSize ≤ mgX1ScratchRowsV370 := by
  unfold mgX1ScratchRowsV370 mgNormBufRowsV370 mgMlpMidLtRowsV370
    mgDf2BatchLogitsCapV370 mgDf2BlockSize
  decide

-- ============================================================================
-- 3. LowRustIR Executable Runtime Guards (`generated_low_ir.rs`)
-- ============================================================================

/-- Adaptive multi-slot DFlash-2 verification block size (`C<=4 -> 16`, `C<=8 -> 8`, else `4`). -/
def irMgDf2AdaptiveVerifyKV370Fn : FnDecl :=
  { name := "mg_df2_adaptive_verify_k_v370_ir"
    doc := "Adaptive multi-slot DFlash-2 block length (`16/8/4`), keeping `C * verify_k <= 64`."
    params := [("n_slots", .u64)]
    body := .retU64 (.ite (.le (.var "n_slots") (.lit 4))
                      (.lit 16)
                      (.ite (.le (.var "n_slots") (.lit 8)) (.lit 8) (.lit 4))) }

/-- Split-KV `grid.y` blocks for batched DFlash-2 (`verify_k > 8 -> 2 * n_slots`, else `n_slots`). -/
def irMgDf2VerifyYBlocksV370Fn : FnDecl :=
  { name := "mg_df2_verify_y_blocks_v370_ir"
    doc := "Batched GQA-16 Split-KV `grid.y` blocks (`2 * n_slots` when `verify_k > 8`, else `n_slots`)."
    params := [("n_slots", .u64), ("verify_k", .u64)]
    body := .retU64 (.ite (.lt (.lit 8) (.var "verify_k"))
                      (.satMul (.var "n_slots") (.lit 2))
                      (.var "n_slots")) }

/-- Pad batch rows `b` up to a multiple of 16 (`ceilDiv(b, 16) * 16`) for `cuBLASLt` NVFP4. -/
def irMgLtPad16V370Fn : FnDecl :=
  { name := "mg_lt_pad16_v370_ir"
    doc := "Rounds batch size `b` up to a multiple of 16 for Blackwell `cuBLASLt` NVFP4."
    params := [("b", .u64)]
    body := .retU64 (.satMul (.ceilDiv (.var "b") (.lit mgLtPadAlignV370))
                             (.lit mgLtPadAlignV370)) }

/-- Hybrid `cuBLASLt` eligibility for 52-layer transformer forward (`batched_block > 1 && b >= 32` or prefill `b >= 64`). -/
def irMgUseLtForwardV370Fn : FnDecl :=
  { name := "mg_use_lt_forward_v370_ir"
    doc := "Hybrid Blackwell `cuBLASLt` forward eligibility (preserves 2-term `b16` at `C=1`, enables fused `QKVG`+`GateUp` at `C>=2` and prefill)."
    params := [("batched_slots", .bool), ("batched_block", .u64), ("b", .u64), ("chunk_cap", .u64)]
    body := .retBool
      (.and
        (.ite (.var "batched_slots")
          (.and (.lt (.lit 1) (.var "batched_block")) (.le (.lit 32) (.var "b")))
          (.le (.lit 64) (.var "b")))
        (.le (.satMul (.ceilDiv (.var "b") (.lit mgLtPadAlignV370)) (.lit mgLtPadAlignV370))
             (.var "chunk_cap"))) }

/-- Hybrid `cuBLASLt` eligibility for `launch_nvfp4_gemv` (`lm_head` at `B>=15`, or `B>=32 && M>1024`). -/
def irMgUseLtGemvV370Fn : FnDecl :=
  { name := "mg_use_lt_gemv_v370_ir"
    doc := "Selects `cuBLASLt` NVFP4 for `lm_head` (`B>=15`) and `M>1024` GEMMs (`B>=32`), skipping tiny `M<=1024` K/V stalls."
    params := [("b", .u64), ("m", .u64), ("k", .u64), ("chunk_cap", .u64)]
    body := .retBool
      (.and
        (.and
          (.or (.and (.le (.lit mgLtLmHeadMinBV370) (.var "b")) (.le (.lit mgLtLmHeadMinMV370) (.var "m")))
               (.and (.le (.lit 32) (.var "b")) (.lt (.lit mgLtGemvMinMV370) (.var "m"))))
          (.le (.satMul (.ceilDiv (.var "b") (.lit mgLtPadAlignV370)) (.lit mgLtPadAlignV370))
               (.var "chunk_cap")))
        (.eq (.mod (.var "k") (.lit 64)) (.lit 0))) }

/-- Hybrid `cuBLASLt` eligibility for `launch_nvfp4_swiglu` (`B>=32 && M == MG_INTER`). -/
def irMgUseLtSwigluV370Fn : FnDecl :=
  { name := "mg_use_lt_swiglu_v370_ir"
    doc := "Selects BF16 `cuBLASLt` SwiGLU for `B>=32` while preserving `1,132 GB/s` `swiglu_b16` at `B=16`."
    params := [("b", .u64), ("m", .u64), ("k", .u64), ("chunk_cap", .u64)]
    body := .retBool
      (.and
        (.and (.le (.lit 32) (.var "b")) (.eq (.var "m") (.lit mgInterSize)))
        (.and
          (.le (.satMul (.ceilDiv (.var "b") (.lit mgLtPadAlignV370)) (.lit mgLtPadAlignV370))
               (.var "chunk_cap"))
          (.eq (.mod (.var "k") (.lit 64)) (.lit 0)))) }

/-- `b16` Split-K=2 activation guard (`use_fused && !use_lt && b < 32 && 2 * b <= chunk_cap`). -/
def irMgUseB16SplitK2V370Fn : FnDecl :=
  { name := "mg_use_b16_splitk2_v370_ir"
    doc := "Guards `mg_nvfp4_w4a4_gemm_b16_splitk` (`split_k=2`) against `use_lt` collisions and `branch_buf` overflow."
    params := [("use_fused", .bool), ("use_lt", .bool), ("b", .u64), ("chunk_cap", .u64)]
    body := .retBool
      (.and (.var "use_fused")
        (.and (.not (.var "use_lt"))
          (.and (.lt (.var "b") (.lit 32))
                (.le (.satMul (.var "b") (.lit 2)) (.var "chunk_cap"))))) }

/-- DFlash-2 Split-K BF16 GEMM `K % 64 == 0` alignment guard. -/
def irMgDf2Bf16UseSplitKV370Fn : FnDecl :=
  { name := "mg_df2_bf16_use_splitk_v370_ir"
    doc := "Enables 2-stage `cp.async.cg` `mg_df2_bf16_gemm_splitk` whenever `K % 64 == 0`."
    params := [("k", .u64)]
    body := .retBool (.eq (.mod (.var "k") (.lit 64)) (.lit 0)) }

/-- DFlash-2 Split-K factor for BF16 GEMM (`13/4/2/1`), provably bounded by `df_bf16_part` (`346,112` f32). -/
def irMgDf2Bf16SplitKV370Fn : FnDecl :=
  { name := "mg_df2_bf16_splitk_v370_ir"
    doc := "Selects Split-K factor (`13/4/2/1`) for `mg_df2_bf16_gemm_splitk` within `df_bf16_part` capacity."
    params := [("m", .u64), ("k", .u64), ("b", .u64)]
    body := .retU64
      (.ite (.and (.eq (.var "k") (.lit mgHiddenSize)) (.le (.var "m") (.lit mgDf2DynDim1236)))
        (.ite (.le (.var "b") (.lit mgDf2BlockSize))
          (.ite (.le (.var "m") (.lit 512)) (.lit 13) (.lit 4))
          (.ite (.and (.le (.var "b") (.lit 64)) (.le (.var "m") (.lit 512)))
            (.lit 4)
            (.ite (.and (.le (.var "b") (.lit 128)) (.le (.var "m") (.lit 512))) (.lit 2) (.lit 1))))
        (.lit 1)) }

/-- DFlash-2 bidirectional Split-KV splits (`8/4/2/1`), provably bounded by `df_bidir_part` capacity. -/
def irMgDf2BidirSplitsV370Fn : FnDecl :=
  { name := "mg_df2_bidir_splits_v370_ir"
    doc := "Wave-adaptive Split-KV splits (`8/4/2/1`) for `mg_df2_bidir_attn_tc`, keeping `splits * n_slots <= max(n_slots, 8)`."
    params := [("n_slots", .u64)]
    body := .retU64
      (.ite (.le (.var "n_slots") (.lit 1))
        (.lit 8)
        (.ite (.le (.var "n_slots") (.lit 2))
          (.lit 4)
          (.ite (.le (.var "n_slots") (.lit 4)) (.lit 2) (.lit 1)))) }

/-- DFlash-2 allocated draft rows (`n_slots > 1 -> 64`, else `15`). -/
def irMgDf2MaxDraftRowsV370Fn : FnDecl :=
  { name := "mg_df2_max_draft_rows_v370_ir"
    doc := "Draft selector scratch row capacity (`64` for multi-slot batching, `15` for single-slot)."
    params := [("n_slots", .u64)]
    body := .retU64 (.ite (.lt (.lit 1) (.var "n_slots"))
                      (.lit mgDf2BatchLogitsCapV370)
                      (.lit mgDf2NDraft1236)) }

/-- DFlash-2 tap gather buffer rows (`n_slots > 1 -> 64`, else `1`). -/
def irMgDf2TapGatherRowsV370Fn : FnDecl :=
  { name := "mg_df2_tap_gather_rows_v370_ir"
    doc := "Tap gather scratch row capacity (`64` for multi-slot batching, `1` for single-slot)."
    params := [("n_slots", .u64)]
    body := .retU64 (.ite (.lt (.lit 1) (.var "n_slots"))
                      (.lit mgDf2BatchLogitsCapV370)
                      (.lit 1)) }

/-- DFlash-2 bidirectional Split-KV partial scratch rows (`max(n_slots, 8) * 16`). -/
def irMgDf2BidirAllocRowsV370Fn : FnDecl :=
  { name := "mg_df2_bidir_alloc_rows_v370_ir"
    doc := "Bidirectional Split-KV partial buffer rows (`max(n_slots, 8) * DF2_BLOCK`)."
    params := [("n_slots", .u64)]
    body := .retU64 (.satMul (.max (.var "n_slots") (.lit mgDf2BidirMinRowsSlotsV370))
                             (.lit mgDf2BlockSize)) }

/-- DFlash-2 ring context length bounded by `DF2_SWA_RING` (`min(ctx_len, 2112)`). -/
def irMgDf2CtxRingLenV370Fn : FnDecl :=
  { name := "mg_df2_ctx_ring_len_v370_ir"
    doc := "Caps active DFlash-2 context KV length at `DF2_SWA_RING` (`2112`)."
    params := [("ctx_len", .u64)]
    body := .retU64 (.min (.var "ctx_len") (.lit mgSwaRingCap)) }

/-- DFlash-2 valid multi-slot count guard (`1 <= n_slots <= max_slots`). -/
def irMgDf2ValidSlotCountV370Fn : FnDecl :=
  { name := "mg_df2_valid_slot_count_v370_ir"
    doc := "Verifies batched DFlash-2 slot count is non-empty and within allocated `max_slots`."
    params := [("n_slots", .u64), ("max_slots", .u64)]
    body := .retBool (.and (.le (.lit 1) (.var "n_slots")) (.le (.var "n_slots") (.var "max_slots"))) }

/-- `cuBLASLt` cold-DRAM autotune timed iteration count (`m >= 100000 -> 4`, else `max(nw * 2, 8)`). -/
def irMgCublasTuneItersV370Fn : FnDecl :=
  { name := "mg_cublas_tune_iters_v370_ir"
    doc := "Computes cold-DRAM autotune iteration count (`4` for `lm_head`, else `max(2 * nw, 8)`)."
    params := [("m", .u64), ("nw", .u64)]
    body := .retU64
      (.ite (.le (.lit mgCublasTuneLargeMV370) (.var "m"))
        (.lit mgCublasTuneLargeMItersV370)
        (.max (.satMul (.var "nw") (.lit 2)) (.lit mgCublasTuneMinItersV370))) }

/-- Interleaved long-prompt classifier (`prompt_len > 512`). -/
def irMgIsLongPromptV370Fn : FnDecl :=
  { name := "mg_is_long_prompt_v370_ir"
    doc := "Classifies prompts exceeding `MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT` (`512`) as long."
    params := [("prompt_len", .u64)]
    body := .retBool (.lt (.lit mgLongPromptInterleaveThresholdV370) (.var "prompt_len")) }

/-- Interleaved scheduler defer guard: admits at most one long prompt per decode tick without stalling short prompts. -/
def irMgShouldDeferLongPromptV370Fn : FnDecl :=
  { name := "mg_should_defer_long_prompt_v370_ir"
    doc := "Defers a second queued long prompt (`> 512` tok) until after the next decode step so active slots flush TTFT."
    params := [("admitted_long", .bool), ("next_prompt_len", .u64)]
    body := .retBool
      (.and (.var "admitted_long")
            (.lt (.lit mgLongPromptInterleaveThresholdV370) (.var "next_prompt_len"))) }

/-- Interleaved non-spec header-flush burst (`6` steps if a long prompt just finished while another waits, else `1`). -/
def irMgInterleaveBurstStepsV370Fn : FnDecl :=
  { name := "mg_interleave_burst_steps_v370_ir"
    doc := "Non-spec header-flush decode burst (`6` when a long prompt was just admitted and another awaits, else `1`)."
    params := [("admitted_long", .bool), ("has_pending", .bool), ("needs_header_flush", .bool)]
    body := .retU64
      (.ite (.and (.var "admitted_long") (.and (.var "has_pending") (.var "needs_header_flush")))
        (.lit mgInterleaveHeaderBurstV370)
        (.lit 1)) }

/-- Non-final prefill early stop after final layer (`layer == 51`) KV write (`#1262`).
    Never inferred from `!run_lm_head` alone: requires explicit `prefill_kv_only`,
    single-slot non-BasinKV forward, `!run_lm_head`, and exact final layer (`51`). -/
def irMgPrefillStopAfterLastKv1262Fn : FnDecl :=
  { name := "mg_prefill_stop_after_last_kv_1262_ir"
    doc := "SSOT #1262: true iff non-final single-slot prefill may break right after Layer-51 KV write (strictly after all DFlash-2 tap layers 1,13,25,37,49)."
    params :=
      [ ("prefill_kv_only", .bool)
      , ("run_lm_head", .bool)
      , ("batched_slots", .bool)
      , ("use_basin_stage", .bool)
      , ("layer", .u64) ]
    body := .retBool
      (.and (.var "prefill_kv_only")
        (.and (.not (.var "run_lm_head"))
          (.and (.not (.var "batched_slots"))
            (.and (.not (.var "use_basin_stage"))
              (.eq (.var "layer") (.lit (mgNumLayers - 1))))))) }

/-- Issue `#1348`: Cross-model `#1262` non-final prefill final-layer early-stop for `Qwen4` (L39). -/
def irQ4PrefillSkipFinalMlp1348Fn : FnDecl :=
  { name := "q4_prefill_skip_final_mlp_1348_ir"
    doc := "SSOT #1348: true iff Qwen4 non-final prefill chunk may break right after L39 QSA attention/KV write."
    params :=
      [ ("layer", .u64)
      , ("is_last_chunk", .bool)
      , ("has_mtp", .bool)
      , ("has_df2_tail", .bool)
      , ("has_snap", .bool)
      , ("is_ragged", .bool)
      , ("loop_on", .bool)
      , ("calib_on", .bool)
      , ("uses_stager", .bool) ]
    body := .retBool
      (.and (.eq (.var "layer") (.lit 39))
        (.and (.not (.var "is_last_chunk"))
          (.and (.not (.var "has_mtp"))
            (.and (.not (.var "has_df2_tail"))
              (.and (.not (.var "has_snap"))
                (.and (.not (.var "is_ragged"))
                  (.and (.not (.var "loop_on"))
                    (.and (.not (.var "calib_on"))
                      (.not (.var "uses_stager")))))))))) }

/-- Issue `#1348`: Cross-model `#1262` non-final prefill final-layer early-stop for `Qwen3.8` (L47). -/
def irQ38PrefillSkipFinalMlp1348Fn : FnDecl :=
  { name := "q38_prefill_skip_final_mlp_1348_ir"
    doc := "SSOT #1348: true iff Qwen3.8 non-final prefill chunk (NoLogitsEarlyStop) may break right after L47 QSA attention/KV write."
    params :=
      [ ("layer", .u64)
      , ("early_stop_mode", .bool)
      , ("has_dmtp_taps", .bool)
      , ("loop_on", .bool) ]
    body := .retBool
      (.and (.eq (.var "layer") (.lit 47))
        (.and (.var "early_stop_mode")
          (.and (.not (.var "has_dmtp_taps"))
            (.not (.var "loop_on"))))) }

/-- Issue `#1348`: Cross-model `#1262` non-final macro-prefill final-block Dense FFN skip for `Mistral-5-Nano` (Block 39). -/
def irNcPrefillSkipFinalDense1348Fn : FnDecl :=
  { name := "nc_prefill_skip_final_dense_1348_ir"
    doc := "SSOT #1348: true iff NemoChonk non-final macro-prefill chunk may skip Block-39 Dense FFN after DSA KV write."
    params :=
      [ ("block_idx", .u64)
      , ("is_last_macro", .bool)
      , ("sync_mtp_active", .bool) ]
    body := .retBool
      (.and (.eq (.var "block_idx") (.lit 39))
        (.and (.not (.var "is_last_macro"))
          (.not (.var "sync_mtp_active")))) }

/-- Solo DFlash-2 Split-KV TC attention guard (`#1260`): routes all buckets `b ∈ {2,4,8,16}`
    on both Global and SWA layers (plus `b == 1` on Global) into `mg_gqa16_splitkv_part_tc`,
    halving Global KV cache reads (`grid.y = 1`) whenever `b <= 8`. -/
def irMgUseSoloSplitkvVerify1260Fn : FnDecl :=
  { name := "mg_use_solo_splitkv_verify_1260_ir"
    doc := "SSOT #1260: routes solo verify buckets b in {2..16} (Global + SWA) and b == 1 (Global) to Split-KV TC attention."
    params := [("b", .u64), ("is_full", .bool)]
    body := .retBool
      (.or (.and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit mgDf2BlockSize)))
           (.and (.var "is_full") (.eq (.var "b") (.lit 1)))) }

/-- Solo DFlash-2 fused 2-term W4A4 guard (`#1260`): enables `b >= 2` so all buckets `{2,4,8,16}`
    share identical 2-term `mxf4nvf4` arithmetic (`0-ULP` parity across bucket switches). -/
def irMgUseSoloW4a4Fused1260Fn : FnDecl :=
  { name := "mg_use_solo_w4a4_fused_1260_ir"
    doc := "SSOT #1260: enables fused 2-term W4A4 `b16` kernels for `b >= 2` to guarantee 0-ULP parity across {2,4,8,16}."
    params := [("b", .u64)]
    body := .retBool (.le (.lit 2) (.var "b")) }

/-- Hybrid Blackwell `cuBLASLt` NVFP4 eligibility extended to `lm_head` across all solo verify
    buckets `b >= 2` (`#1260`), keeping `648 us` latency and 0-ULP parity with `b = 16`. -/
def irMgUseLtLmHead1260Fn : FnDecl :=
  { name := "mg_use_lt_lm_head_1260_ir"
    doc := "SSOT #1260: extends `cuBLASLt` NVFP4 `lm_head` (`M >= 65536`) to all verify buckets `b >= 2`."
    params := [("b", .u64), ("m", .u64), ("k", .u64), ("chunk_cap", .u64)]
    body := .retBool
      (.and
        (.and
          (.or (.and (.le (.lit 2) (.var "b")) (.le (.lit mgLtLmHeadMinMV370) (.var "m")))
               (.and (.le (.lit 32) (.var "b")) (.lt (.lit mgLtGemvMinMV370) (.var "m"))))
          (.le (.satMul (.ceilDiv (.var "b") (.lit mgLtPadAlignV370)) (.lit mgLtPadAlignV370))
               (.var "chunk_cap")))
        (.eq (.mod (.var "k") (.lit 64)) (.lit 0))) }

/-- Maps solo verify bucket index `0..3` to verify width `{2, 4, 8, 16}` (`#1260`). -/
def irMgSoloVerifyBucketWidth1260Fn : FnDecl :=
  { name := "mg_solo_verify_bucket_width_1260_ir"
    doc := "SSOT #1260: maps solo verify bucket index `0..3` to width `{2, 4, 8, 16}`."
    params := [("idx", .u64)]
    body := .retU64
      (.ite (.eq (.var "idx") (.lit 0)) (.lit 2)
        (.ite (.eq (.var "idx") (.lit 1)) (.lit 4)
          (.ite (.eq (.var "idx") (.lit 2)) (.lit 8) (.lit mgDf2BlockSize)))) }

/-- Maps verify width `k` to solo verify bucket index `0..3` (`#1260`). -/
def irMgSoloVerifyBucketIdx1260Fn : FnDecl :=
  { name := "mg_solo_verify_bucket_idx_1260_ir"
    doc := "SSOT #1260: maps solo verify width `k` to bucket index `0..3` (`<=2->0, <=4->1, <=8->2, else 3`)."
    params := [("k", .u64)]
    body := .retU64
      (.ite (.le (.var "k") (.lit 2)) (.lit 0)
        (.ite (.le (.var "k") (.lit 4)) (.lit 1)
          (.ite (.le (.var "k") (.lit 8)) (.lit 2) (.lit 3)))) }

/-- Solo DFlash-2 adaptive bucket selector (`#1260`):
    - Short-context guard (`pos < 8192`): always returns bucket `3` (`k = 16`, 0% short-context overhead).
    - Long-context (`pos >= 8192`): returns argmax bucket `idx ∈ {0,1,2,3}` over fixed-point
      expected throughputs `(r0, r1, r2, r3)` (ties favor wider `k`). -/
def irMgSoloAdaptiveSelectBucket1260Fn : FnDecl :=
  { name := "mg_solo_adaptive_select_bucket_1260_ir"
    doc := "SSOT #1260: selects solo verify bucket `0..3` (`{2,4,8,16}`) by expected throughput when `pos >= 8192`, else `3` (`k=16`)."
    params := [("pos", .u64), ("r0", .u64), ("r1", .u64), ("r2", .u64), ("r3", .u64)]
    body := .retU64
      (.ite (.lt (.var "pos") (.lit mgSoloAdaptiveMinPos1260))
        (.lit 3)
        (.ite (.and (.le (.var "r2") (.var "r3"))
                    (.and (.le (.var "r1") (.var "r3")) (.le (.var "r0") (.var "r3"))))
          (.lit 3)
          (.ite (.and (.le (.var "r1") (.var "r2")) (.le (.var "r0") (.var "r2")))
            (.lit 2)
            (.ite (.le (.var "r0") (.var "r1"))
              (.lit 1)
              (.lit 0))))) }

/-- Fused DFlash-2 QKV 2-term NVFP4 CTA count (`128 Q + 32 K + 32 V = 192`, `#1256`). -/
def irMgDf2QkvGridX1256Fn : FnDecl :=
  { name := "mg_df2_qkv_grid_x_1256_ir"
    doc := "SSOT #1256: CTA count along grid.x for `mg_nvfp4_w4a4_df2_qkv_b16_f32` (`128 + 32 + 32 = 192`)."
    params := []
    body := .retU64 (.lit mgDf2QkvCtas1256) }

/-- Selects single-row `mg_nvfp4_df2_kv5l_gemv_f32` (`b <= 1`) vs 2-term TC `mg_nvfp4_w4a4_df2_kv5l_b16_f32` (`b >= 2`) (`#1256`). -/
def irMgDf2UseKv5lGemv1256Fn : FnDecl :=
  { name := "mg_df2_use_kv5l_gemv_1256_ir"
    doc := "SSOT #1256: selects single-row 5-layer K/V GEMV (`b <= 1`) vs single-quantization 2-term TC (`b >= 2`)."
    params := [("b", .u64)]
    body := .retBool (.le (.var "b") (.lit 1)) }

/-- Guards zero-alloc reuse of `ctx_f32` for fused 5-layer K/V commit (`1 <= n_tok <= 16` and `n_tok * 40960 <= ctx_f32_bytes`, `#1256`). -/
def irMgDf2CanUseFusedKv5l1256Fn : FnDecl :=
  { name := "mg_df2_can_use_fused_kv5l_1256_ir"
    doc := "SSOT #1256: true iff `1 <= n_tok <= 16` and `ctx_f32` holds all `10 * n_tok * 1024 * 4` bytes."
    params := [("n_tok", .u64), ("ctx_f32_bytes", .u64)]
    body := .retBool
      (.and (.and (.lt (.lit 0) (.var "n_tok")) (.le (.var "n_tok") (.lit mgDf2BlockSize)))
            (.le (.satMul (.var "n_tok") (.lit mgDf2Kv5lRowBytes1256)) (.var "ctx_f32_bytes"))) }

/-- Batched DFlash-2 Split-KV empty-split pruning eligibility (`#1272`):
    requires `2 <= n_slots <= 16`, `verify_k ∈ {4, 8, 16}`, and `!has_basin`. -/
def irMgDf2SplitkvPruneEligible1272Fn : FnDecl :=
  { name := "mg_df2_splitkv_prune_eligible_1272_ir"
    doc := "SSOT #1272: true iff batched DFlash-2 Split-KV trailing empty-split pruning is eligible (C in 2..=16, k in {4,8,16}, BasinKV OFF)."
    params := [("n_slots", .u64), ("verify_k", .u64), ("has_basin", .bool)]
    body := .retBool
      (.and
        (.and (.le (.lit 2) (.var "n_slots")) (.le (.var "n_slots") (.lit mgMaxSlots1236)))
        (.and
          (.or (.eq (.var "verify_k") (.lit 4))
               (.or (.eq (.var "verify_k") (.lit 8))
                    (.eq (.var "verify_k") (.lit mgDf2BlockSize))))
          (.not (.var "has_basin")))) }

/-- Upper-bound Split-KV partition count `S` for batched DFlash-2 (`#1272`). -/
def irMgDf2SplitkvBaseSplits1272Fn : FnDecl :=
  { name := "mg_df2_splitkv_base_splits_1272_ir"
    doc := "SSOT #1272: upper-bound batched DFlash-2 Split-KV partition count S before trailing empty-split pruning."
    params := [("sm_count", .u64), ("y_blocks", .u64), ("b", .u64), ("is_full", .bool)]
    body := .retU64
      (.letU64 "cap_raw" (.div (.lit (mgMaxSplitKvSplits1236 * mgDf2BlockSize)) (.var "b"))
        (.letU64 "layer_cap"
          (.ite (.var "is_full") (.lit mgMaxSplitKvSplits1236) (.lit mgSplitKvSwaMaxSplits1272))
          (.letU64 "cap" (.max (.lit 1) (.min (.var "cap_raw") (.var "layer_cap")))
            (.letU64 "raw"
              (.ceilDiv (.satMul (.var "sm_count") (.lit 2))
                        (.satMul (.lit mgNumKvHeads) (.var "y_blocks")))
              (.min (.max (.var "raw") (.lit 1)) (.var "cap")))))) }

/-- Number of 64-row KV tiles `T` spanned by one `(slot, offset)` CTA block (`#1272`). -/
def irMgDf2SplitkvBlockTiles1272Fn : FnDecl :=
  { name := "mg_df2_splitkv_block_tiles_1272_ir"
    doc := "SSOT #1272: 64-row KV tile count T for a `(slot, offset)` CTA block (`N = (is_full ? q_pos : min(q_pos, 2047)) + w`, `T = ceilDiv(N, 64)`)."
    params := [("q_pos", .u64), ("w", .u64), ("is_full", .bool)]
    body := .retU64
      (.letU64 "span_base"
        (.ite (.var "is_full") (.var "q_pos") (.min (.var "q_pos") (.lit (mgSwaWindow - 1))))
        (.ceilDiv (.satAdd (.var "span_base") (.var "w")) (.lit mgSplitKvTileRows1272))) }

/-- Exact number of non-empty splits `U = ceilDiv(T, ceilDiv(T, S))` for a block with `T` tiles under base split count `S` (`#1272`). -/
def irMgDf2SplitkvUsedSplits1272Fn : FnDecl :=
  { name := "mg_df2_splitkv_used_splits_1272_ir"
    doc := "SSOT #1272: exact active split count `U = ceilDiv(T, ceilDiv(T, S))` preserving `tiles_per = P` identically for any `S' in [U, S]`."
    params := [("tiles_total", .u64), ("base_splits", .u64)]
    body := .retU64
      (.ite (.or (.eq (.var "tiles_total") (.lit 0)) (.eq (.var "base_splits") (.lit 0)))
        (.lit 1)
        (.letU64 "p" (.ceilDiv (.var "tiles_total") (.var "base_splits"))
          (.ceilDiv (.var "tiles_total") (.var "p")))) }

/-- Rounds pruned split count `U` up to a multiple of 4 (`mg_gqa16_splitkv_merge` unroll width),
    clamped to `base_splits` so `U <= S'' <= S` holds universally (`#1272`). -/
def irMgDf2SplitkvAlign4_1272Fn : FnDecl :=
  { name := "mg_df2_splitkv_align4_1272_ir"
    doc := "SSOT #1272: rounds active split count U up to a multiple of 4 clamped to base_splits (`U <= S'' <= S`, avoiding merge remainder penalty)."
    params := [("used_splits", .u64), ("base_splits", .u64)]
    body := .retU64
      (.min
        (.satMul (.ceilDiv (.max (.var "used_splits") (.lit 1)) (.lit mgSplitKvMergeUnroll1272))
                 (.lit mgSplitKvMergeUnroll1272))
        (.max (.var "base_splits") (.lit 1))) }

def museGlimmerSsotV370Fns : List FnDecl :=
  [ irMgDf2AdaptiveVerifyKV370Fn
  , irMgDf2VerifyYBlocksV370Fn
  , irMgLtPad16V370Fn
  , irMgUseLtForwardV370Fn
  , irMgUseLtGemvV370Fn
  , irMgUseLtSwigluV370Fn
  , irMgUseB16SplitK2V370Fn
  , irMgDf2Bf16UseSplitKV370Fn
  , irMgDf2Bf16SplitKV370Fn
  , irMgDf2BidirSplitsV370Fn
  , irMgDf2MaxDraftRowsV370Fn
  , irMgDf2TapGatherRowsV370Fn
  , irMgDf2BidirAllocRowsV370Fn
  , irMgDf2CtxRingLenV370Fn
  , irMgDf2ValidSlotCountV370Fn
  , irMgCublasTuneItersV370Fn
  , irMgIsLongPromptV370Fn
  , irMgShouldDeferLongPromptV370Fn
  , irMgInterleaveBurstStepsV370Fn
  , irMgPrefillStopAfterLastKv1262Fn
  , irQ4PrefillSkipFinalMlp1348Fn
  , irQ38PrefillSkipFinalMlp1348Fn
  , irNcPrefillSkipFinalDense1348Fn
  , irMgUseSoloSplitkvVerify1260Fn
  , irMgUseSoloW4a4Fused1260Fn
  , irMgUseLtLmHead1260Fn
  , irMgSoloVerifyBucketWidth1260Fn
  , irMgSoloVerifyBucketIdx1260Fn
  , irMgSoloAdaptiveSelectBucket1260Fn
  , irMgDf2QkvGridX1256Fn
  , irMgDf2UseKv5lGemv1256Fn
  , irMgDf2CanUseFusedKv5l1256Fn
  , irMgDf2SplitkvPruneEligible1272Fn
  , irMgDf2SplitkvBaseSplits1272Fn
  , irMgDf2SplitkvBlockTiles1272Fn
  , irMgDf2SplitkvUsedSplits1272Fn
  , irMgDf2SplitkvAlign4_1272Fn ]

-- ============================================================================
-- 4. Universal LowRustIR Bounds, Safety & Non-Overflow Proofs
-- ============================================================================

theorem ir_mg_df2_adaptive_verify_k_bounds_v370 (env : Env)
    (hLo : 1 ≤ env.u64Val "n_slots")
    (hHi : env.u64Val "n_slots" ≤ mgMaxSlots1236) :
    let k := evalU64 env (match irMgDf2AdaptiveVerifyKV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    4 ≤ k ∧ k ≤ mgDf2BlockSize ∧ k % 4 = 0 ∧
    env.u64Val "n_slots" * k ≤ mgDf2BatchLogitsCapV370 ∧
    env.u64Val "n_slots" * (k - 1) ≤ 60 := by
  simp only [irMgDf2AdaptiveVerifyKV370Fn, evalU64, evalBool,
    mgMaxSlots1236, mgDf2BlockSize, mgDf2BatchLogitsCapV370, u64MaxNat] at hLo hHi ⊢
  by_cases h4 : env.u64Val "n_slots" ≤ 4
  · simp [h4]; omega
  · by_cases h8 : env.u64Val "n_slots" ≤ 8
    · simp [h4, h8]; omega
    · simp [h4, h8]; omega

theorem ir_mg_df2_verify_y_blocks_pos_v370 (env : Env)
    (hPos : 1 ≤ env.u64Val "n_slots")
    (hHi : env.u64Val "n_slots" ≤ mgMaxSlots1236) :
    let y := evalU64 env (match irMgDf2VerifyYBlocksV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    1 ≤ y ∧ y ≤ 2 * mgMaxSlots1236 := by
  simp only [irMgDf2VerifyYBlocksV370Fn, evalU64, evalBool,
    mgMaxSlots1236, satMul64, u64MaxNat] at hPos hHi ⊢
  by_cases h8 : 8 < env.u64Val "verify_k"
  · simp [h8, Nat.min_def]
    have hnot : ¬ (18446744073709551615 ≤ env.u64Val "n_slots" * 2) := by omega
    simp [hnot]; omega
  · simp [h8]; omega

theorem ir_mg_lt_pad16_aligned_v370 (env : Env)
    (hBound : env.u64Val "b" ≤ 1048576) :
    let p := evalU64 env (match irMgLtPad16V370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    env.u64Val "b" ≤ p ∧ p % 16 = 0 := by
  simp [irMgLtPad16V370Fn, evalU64, mgLtPadAlignV370, ceilDivTotal, satMul64, u64MaxNat,
    Nat.min_def]
  have hnot : ¬ (18446744073709551615 ≤ (env.u64Val "b" + 15) / 16 * 16) := by omega
  simp [hnot]
  omega

theorem ir_mg_c1_verify16_preserves_b16_v370 (env : Env)
    (hNotBatched : env.boolVal "batched_slots" = false)
    (hB16 : env.u64Val "b" = mgDf2BlockSize) :
    evalBool env (match irMgUseLtForwardV370Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp [irMgUseLtForwardV370Fn, evalBool, evalU64, hNotBatched, hB16,
    mgDf2BlockSize, mgLtPadAlignV370, u64MaxNat]

theorem ir_mg_c1_lm_head_uses_lt_v370 (env : Env)
    (hB : env.u64Val "b" = mgDf2BlockSize)
    (hM : env.u64Val "m" = mgVocabSize)
    (hK : env.u64Val "k" = mgHiddenSize)
    (hCap : env.u64Val "chunk_cap" = mgMaxBatchRows) :
    evalBool env (match irMgUseLtGemvV370Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true := by
  simp [irMgUseLtGemvV370Fn, evalBool, evalU64, hB, hM, hK, hCap,
    mgDf2BlockSize, mgVocabSize, mgHiddenSize, mgMaxBatchRows,
    mgLtLmHeadMinBV370, mgLtLmHeadMinMV370, mgLtGemvMinMV370,
    mgLtPadAlignV370, ceilDivTotal, satMul64, u64MaxNat]

theorem ir_mg_b16_splitk2_disjoint_from_lt_v370 (env : Env)
    (hOn : evalBool env (match irMgUseB16SplitK2V370Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    env.boolVal "use_lt" = false ∧ env.u64Val "b" < 32 := by
  simp [irMgUseB16SplitK2V370Fn, evalBool, evalU64, u64MaxNat] at hOn
  exact ⟨hOn.2.1, hOn.2.2.1⟩

theorem ir_mg_df2_bf16_splitk_part_fits_v370 (env : Env) :
    let sk := evalU64 env (match irMgDf2Bf16SplitKV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    1 ≤ sk ∧ sk ≤ mgDf2Bf16PartMaxSplitsV370 ∧
    (sk > 1 → sk * env.u64Val "b" * env.u64Val "m" ≤ mgDf2Bf16PartCapV370) := by
  simp only [irMgDf2Bf16SplitKV370Fn, evalU64, evalBool,
    mgHiddenSize, mgDf2DynDim1236, mgDf2BlockSize,
    mgDf2Bf16PartMaxSplitsV370, mgDf2Bf16PartCapV370, u64MaxNat]
  by_cases hk : env.u64Val "k" = 6656
  · by_cases hm : env.u64Val "m" ≤ 1664
    · by_cases hb16 : env.u64Val "b" ≤ 16
      · by_cases hm512 : env.u64Val "m" ≤ 512
        · simp [hk, hm, hb16, hm512]
          have : 13 * env.u64Val "b" * env.u64Val "m" ≤ 13 * 16 * 512 :=
            Nat.mul_le_mul (Nat.mul_le_mul_left 13 hb16) hm512
          omega
        · simp [hk, hm, hb16, hm512]
          have : 4 * env.u64Val "b" * env.u64Val "m" ≤ 4 * 16 * 1664 :=
            Nat.mul_le_mul (Nat.mul_le_mul_left 4 hb16) hm
          omega
      · by_cases hm512 : env.u64Val "m" ≤ 512
        · by_cases hb64 : env.u64Val "b" ≤ 64
          · simp [hk, hm, hb16, hb64, hm512]
            have : 4 * env.u64Val "b" * env.u64Val "m" ≤ 4 * 64 * 512 :=
              Nat.mul_le_mul (Nat.mul_le_mul_left 4 hb64) hm512
            omega
          · by_cases hb128 : env.u64Val "b" ≤ 128
            · simp [hk, hm, hb16, hb64, hb128, hm512]
              have : 2 * env.u64Val "b" * env.u64Val "m" ≤ 2 * 128 * 512 :=
                Nat.mul_le_mul (Nat.mul_le_mul_left 2 hb128) hm512
              omega
            · simp [hk, hm, hb16, hb64, hb128, hm512]
        · simp [hk, hm, hb16, hm512]
    · simp [hk, hm]
  · simp [hk]

theorem ir_mg_df2_bidir_part_fits_v370 (env : Env)
    (hLo : 1 ≤ env.u64Val "n_slots")
    (hHi : env.u64Val "n_slots" ≤ mgMaxSlots1236) :
    let sp := evalU64 env (match irMgDf2BidirSplitsV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    1 ≤ sp ∧ sp ≤ mgDf2BidirMinRowsSlotsV370 ∧
    sp * env.u64Val "n_slots" * mgDf2BlockSize ≤
      evalU64 env (match irMgDf2BidirAllocRowsV370Fn.body with
        | .retU64 e => e | .retBool _ => .lit 0) := by
  simp only [irMgDf2BidirSplitsV370Fn, irMgDf2BidirAllocRowsV370Fn, evalU64, evalBool,
    mgMaxSlots1236, mgDf2BidirMinRowsSlotsV370, mgDf2BlockSize, satMul64, u64MaxNat] at hLo hHi ⊢
  by_cases h1 : env.u64Val "n_slots" ≤ 1
  · simp [h1, Nat.min_def, Nat.max_def]
    have h8 : env.u64Val "n_slots" ≤ 8 := by omega
    simp [h8]; omega
  · by_cases h2 : env.u64Val "n_slots" ≤ 2
    · simp [h1, h2, Nat.min_def, Nat.max_def]
      have h8 : env.u64Val "n_slots" ≤ 8 := by omega
      simp [h8]; omega
    · by_cases h4 : env.u64Val "n_slots" ≤ 4
      · simp [h1, h2, h4, Nat.min_def, Nat.max_def]
        have h8 : env.u64Val "n_slots" ≤ 8 := by omega
        simp [h8]; omega
      · by_cases h8 : env.u64Val "n_slots" ≤ 8
        · simp [h1, h2, h4, h8]; omega
        · simp [h1, h2, h4, h8, Nat.min_def, Nat.max_def]
          have hnot : ¬ (18446744073709551615 ≤ env.u64Val "n_slots" * 16) := by omega
          simp [hnot]

theorem ir_mg_df2_max_draft_rows_covers_v370 (env : Env)
    (hLo : 1 ≤ env.u64Val "n_slots")
    (hHi : env.u64Val "n_slots" ≤ mgMaxSlots1236) :
    let k := evalU64 env (match irMgDf2AdaptiveVerifyKV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    env.u64Val "n_slots" * (k - 1) ≤
      evalU64 env (match irMgDf2MaxDraftRowsV370Fn.body with
        | .retU64 e => e | .retBool _ => .lit 0) := by
  simp only [irMgDf2AdaptiveVerifyKV370Fn, irMgDf2MaxDraftRowsV370Fn, evalU64, evalBool,
    mgMaxSlots1236, mgDf2BatchLogitsCapV370, mgDf2NDraft1236, mgDf2BlockSize, u64MaxNat] at hLo hHi ⊢
  by_cases h1 : 1 < env.u64Val "n_slots"
  · by_cases h4 : env.u64Val "n_slots" ≤ 4
    · simp [h1, h4]; omega
    · by_cases h8 : env.u64Val "n_slots" ≤ 8
      · simp [h1, h4, h8]; omega
      · simp [h1, h4, h8]; omega
  · have hEq : env.u64Val "n_slots" = 1 := by omega
    simp [hEq]

theorem ir_mg_df2_ctx_ring_len_bounded_v370 (env : Env) :
    evalU64 env (match irMgDf2CtxRingLenV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ mgSwaRingCap := by
  simp only [irMgDf2CtxRingLenV370Fn, evalU64, mgSwaRingCap, u64MaxNat]
  exact Nat.min_le_right _ _

theorem ir_mg_cublas_tune_iters_pos_v370 (env : Env) :
    mgCublasTuneLargeMItersV370 ≤
    evalU64 env (match irMgCublasTuneItersV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) := by
  simp only [irMgCublasTuneItersV370Fn, evalU64, evalBool,
    mgCublasTuneLargeMV370, mgCublasTuneLargeMItersV370, mgCublasTuneMinItersV370,
    satMul64, u64MaxNat]
  by_cases hm : 100000 ≤ env.u64Val "m"
  · simp [hm]
  · simp [hm]
    exact Nat.le_trans (by decide : 4 ≤ 8) (Nat.le_max_right _ _)

theorem ir_mg_interleave_never_defers_short_v370 (env : Env)
    (hShort : env.u64Val "next_prompt_len" ≤ mgLongPromptInterleaveThresholdV370) :
    evalBool env (match irMgShouldDeferLongPromptV370Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irMgShouldDeferLongPromptV370Fn, evalBool, evalU64,
    mgLongPromptInterleaveThresholdV370, u64MaxNat] at hShort ⊢
  have hLt : ¬ (512 < env.u64Val "next_prompt_len") := by omega
  simp [hLt]

theorem ir_mg_interleave_defers_second_long_v370 (env : Env)
    (hAdm : env.boolVal "admitted_long" = true)
    (hLong : mgLongPromptInterleaveThresholdV370 < env.u64Val "next_prompt_len") :
    evalBool env (match irMgShouldDeferLongPromptV370Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true := by
  simp only [irMgShouldDeferLongPromptV370Fn, evalBool, evalU64, hAdm,
    mgLongPromptInterleaveThresholdV370, u64MaxNat] at hLong ⊢
  simp [hLong]

theorem ir_mg_interleave_burst_bounds_v370 (env : Env) :
    let b := evalU64 env (match irMgInterleaveBurstStepsV370Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    1 ≤ b ∧ b ≤ mgInterleaveHeaderBurstV370 := by
  simp only [irMgInterleaveBurstStepsV370Fn, evalU64, evalBool,
    mgInterleaveHeaderBurstV370, u64MaxNat]
  by_cases h : (env.boolVal "admitted_long" && (env.boolVal "has_pending" && env.boolVal "needs_header_flush")) = true
  · simp [h]
  · simp [h]

theorem ir_mg_prefill_stop_only_at_final_global_layer_1262 (env : Env)
    (hOn : evalBool env (match irMgPrefillStopAfterLastKv1262Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    env.u64Val "layer" = 51 ∧
    env.u64Val "layer" + 1 = mgNumLayers ∧
    env.u64Val "layer" % 4 = 3 ∧
    env.boolVal "prefill_kv_only" = true ∧
    env.boolVal "run_lm_head" = false ∧
    env.boolVal "batched_slots" = false ∧
    env.boolVal "use_basin_stage" = false := by
  simp [irMgPrefillStopAfterLastKv1262Fn, evalBool, evalU64, mgNumLayers, u64MaxNat] at hOn
  rcases hOn with ⟨hKv, hNoLm, hNoBat, hNoBas, hL⟩
  simp [mgNumLayers, hKv, hNoLm, hNoBat, hNoBas, hL]

theorem ir_mg_prefill_stop_never_without_explicit_opt_in_1262 (env : Env)
    (hNoOpt : env.boolVal "prefill_kv_only" = false ∨
              env.boolVal "run_lm_head" = true ∨
              env.boolVal "batched_slots" = true ∨
              env.boolVal "use_basin_stage" = true) :
    evalBool env (match irMgPrefillStopAfterLastKv1262Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irMgPrefillStopAfterLastKv1262Fn, evalBool, evalU64, mgNumLayers, u64MaxNat]
  rcases hNoOpt with h | h | h | h <;> simp [h]

theorem ir_mg_prefill_stop_strictly_after_all_df2_taps_1262 :
    ∀ t ∈ [1, 13, 25, 37, 49], t < mgNumLayers - 1 := by
  unfold mgNumLayers
  decide

theorem ir_q4_prefill_skip_only_final_nonlast_1348 (env : Env)
    (hOn : evalBool env (match irQ4PrefillSkipFinalMlp1348Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    env.u64Val "layer" = 39 ∧
    env.boolVal "is_last_chunk" = false ∧
    env.boolVal "has_mtp" = false ∧
    env.boolVal "has_df2_tail" = false ∧
    env.boolVal "has_snap" = false ∧
    env.boolVal "is_ragged" = false ∧
    env.boolVal "loop_on" = false ∧
    env.boolVal "calib_on" = false ∧
    env.boolVal "uses_stager" = false := by
  simp [irQ4PrefillSkipFinalMlp1348Fn, evalBool, evalU64, u64MaxNat] at hOn
  rcases hOn with ⟨hL, hLast, hMtp, hDf2, hSnap, hRag, hLoop, hCal, hStg⟩
  exact ⟨hL, hLast, hMtp, hDf2, hSnap, hRag, hLoop, hCal, hStg⟩

theorem ir_q4_prefill_skip_blocked_on_last_or_mtp_1348 (env : Env)
    (hBlock : env.boolVal "is_last_chunk" = true ∨ env.boolVal "has_mtp" = true ∨ env.boolVal "has_df2_tail" = true) :
    evalBool env (match irQ4PrefillSkipFinalMlp1348Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irQ4PrefillSkipFinalMlp1348Fn, evalBool, evalU64, u64MaxNat]
  rcases hBlock with h | h | h <;> simp [h]

theorem ir_q38_prefill_skip_only_final_early_stop_1348 (env : Env)
    (hOn : evalBool env (match irQ38PrefillSkipFinalMlp1348Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    env.u64Val "layer" = 47 ∧
    env.boolVal "early_stop_mode" = true ∧
    env.boolVal "has_dmtp_taps" = false ∧
    env.boolVal "loop_on" = false := by
  simp [irQ38PrefillSkipFinalMlp1348Fn, evalBool, evalU64, u64MaxNat] at hOn
  rcases hOn with ⟨hL, hMode, hDmtp, hLoop⟩
  exact ⟨hL, hMode, hDmtp, hLoop⟩

theorem ir_q38_prefill_skip_blocked_without_mode_or_dmtp_1348 (env : Env)
    (hBlock : env.boolVal "early_stop_mode" = false ∨ env.boolVal "has_dmtp_taps" = true ∨ env.boolVal "loop_on" = true) :
    evalBool env (match irQ38PrefillSkipFinalMlp1348Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irQ38PrefillSkipFinalMlp1348Fn, evalBool, evalU64, u64MaxNat]
  rcases hBlock with h | h | h <;> simp [h]

theorem ir_nc_prefill_skip_only_final_nonmtp_1348 (env : Env)
    (hOn : evalBool env (match irNcPrefillSkipFinalDense1348Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    env.u64Val "block_idx" = 39 ∧
    env.boolVal "is_last_macro" = false ∧
    env.boolVal "sync_mtp_active" = false := by
  simp [irNcPrefillSkipFinalDense1348Fn, evalBool, evalU64, u64MaxNat] at hOn
  rcases hOn with ⟨hB, hLast, hMtp⟩
  exact ⟨hB, hLast, hMtp⟩

theorem ir_nc_prefill_skip_blocked_on_last_or_mtp_1348 (env : Env)
    (hBlock : env.boolVal "is_last_macro" = true ∨ env.boolVal "sync_mtp_active" = true) :
    evalBool env (match irNcPrefillSkipFinalDense1348Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irNcPrefillSkipFinalDense1348Fn, evalBool, evalU64, u64MaxNat]
  rcases hBlock with h | h <;> simp [h]

theorem ir_mg_solo_verify_bucket_bounds_1260 (env : Env) :
    let w := evalU64 env (match irMgSoloVerifyBucketWidth1260Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    2 ≤ w ∧ w ≤ mgDf2BlockSize ∧ w % 2 = 0 := by
  simp only [irMgSoloVerifyBucketWidth1260Fn, evalU64, evalBool, mgDf2BlockSize, u64MaxNat]
  by_cases h0 : env.u64Val "idx" = 0
  · simp [h0]
  · by_cases h1 : env.u64Val "idx" = 1
    · simp [h1]
    · by_cases h2 : env.u64Val "idx" = 2
      · simp [h2]
      · simp [h0, h1, h2]

theorem ir_mg_solo_adaptive_short_ctx_always_16_1260 (env : Env)
    (hShort : env.u64Val "pos" < mgSoloAdaptiveMinPos1260) :
    evalU64 env (match irMgSoloAdaptiveSelectBucket1260Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) = 3 := by
  simp only [irMgSoloAdaptiveSelectBucket1260Fn, evalU64, evalBool,
    mgSoloAdaptiveMinPos1260, u64MaxNat] at hShort ⊢
  simp [hShort]

theorem ir_mg_solo_adaptive_select_in_bounds_1260 (env : Env) :
    evalU64 env (match irMgSoloAdaptiveSelectBucket1260Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) < mgSoloVerifyBuckets1260 := by
  simp only [irMgSoloAdaptiveSelectBucket1260Fn, evalU64, evalBool,
    mgSoloAdaptiveMinPos1260, mgSoloVerifyBuckets1260, u64MaxNat]
  by_cases hp : env.u64Val "pos" < 8192
  · simp [hp]
  · by_cases h3 : env.u64Val "r2" ≤ env.u64Val "r3" ∧
                  env.u64Val "r1" ≤ env.u64Val "r3" ∧
                  env.u64Val "r0" ≤ env.u64Val "r3"
    · simp [hp, h3.1, h3.2.1, h3.2.2]
    · by_cases h2 : env.u64Val "r1" ≤ env.u64Val "r2" ∧ env.u64Val "r0" ≤ env.u64Val "r2"
      · simp [hp, h2.1, h2.2]
        split <;> decide
      · by_cases h1 : env.u64Val "r0" ≤ env.u64Val "r1"
        · simp [hp, h1]
          repeat (first | split | decide)
        · simp [hp, h1]
          repeat (first | split | decide)

theorem ir_mg_solo_splitkv_covers_all_buckets_1260 (idx : Nat) (isFull : Bool) :
    let w := match idx with | 0 => 2 | 1 => 4 | 2 => 8 | _ => mgDf2BlockSize
    let env : Env := { u64Val := fun k => if k == "b" then w else 0
                     , boolVal := fun k => if k == "is_full" then isFull else false }
    evalBool env (match irMgUseSoloSplitkvVerify1260Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true ∧
    evalBool env (match irMgUseSoloW4a4Fused1260Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true := by
  rcases idx with _ | _ | _ | _ <;>
    simp [irMgUseSoloSplitkvVerify1260Fn, irMgUseSoloW4a4Fused1260Fn, evalBool, evalU64,
      mgDf2BlockSize, u64MaxNat]

theorem mg_df2_qkv_cta_partition_1256 :
    mgDf2QDimV370 / 32 + mgDf2KvDimV370 / 32 + mgDf2KvDimV370 / 32 = mgDf2QkvCtas1256 ∧
    mgDf2QkvCtas1256 = 192 := by
  unfold mgDf2QDimV370 mgDf2KvDimV370 mgDf2QkvCtas1256 mgNumHeads mgDf2KvHeads mgHeadDim
  decide

theorem mg_df2_kv5l_fits_ctx_f32_1256 :
    mgDf2Kv5lMatrices1256 * mgDf2BlockSize * mgDf2KvDimV370 * 4 ≤ 64 * mgHiddenSize * 4 ∧
    mgDf2Kv5lMatrices1256 * mgDf2KvDimV370 * 4 = mgDf2Kv5lRowBytes1256 := by
  unfold mgDf2Kv5lMatrices1256 mgDf2BlockSize mgDf2KvDimV370 mgHiddenSize
    mgDf2Kv5lRowBytes1256 mgDf2KvHeads mgHeadDim
  decide

theorem ir_mg_df2_fused_kv5l_bounds_1256 (env : Env)
    (hOk : evalBool env (match irMgDf2CanUseFusedKv5l1256Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    1 ≤ env.u64Val "n_tok" ∧
    env.u64Val "n_tok" ≤ mgDf2BlockSize ∧
    env.u64Val "n_tok" * mgDf2Kv5lRowBytes1256 ≤ env.u64Val "ctx_f32_bytes" := by
  simp only [irMgDf2CanUseFusedKv5l1256Fn, evalBool, evalU64, mgDf2BlockSize,
    mgDf2Kv5lRowBytes1256, LeanSonic.Core.HardwareAxioms.satMul64, u64MaxNat] at hOk ⊢
  simp at hOk
  rcases hOk with ⟨⟨hPos, hLe⟩, hBytes⟩
  have hNoOv : env.u64Val "n_tok" * 40960 ≤ 18446744073709551615 := by omega
  have hMin : Nat.min 18446744073709551615 (env.u64Val "n_tok" * 40960) = env.u64Val "n_tok" * 40960 :=
    Nat.min_eq_right hNoOv
  rw [hMin] at hBytes
  omega

-- ============================================================================
-- 5. Batched DFlash-2 Split-KV Empty-Split Pruning Proofs (`#1272`)
-- ============================================================================

private theorem ceilDivTotal_eq_div_1272 (a d : Nat) (hd : 1 ≤ d) :
    ceilDivTotal a d = (a + d - 1) / d := by
  have hd0 : (d == 0) = false := beq_false_of_ne (by omega)
  simp [ceilDivTotal, hd0]

private theorem ceilDivTotal_pos_1272 (a d : Nat) (ha : 1 ≤ a) (hd : 1 ≤ d) :
    1 ≤ ceilDivTotal a d := by
  rw [ceilDivTotal_eq_div_1272 a d hd]
  exact (Nat.le_div_iff_mul_le (by omega : 0 < d)).2 (by omega)

private theorem ceilDivTotal_le_iff_1272 (a d k : Nat) (hd : 1 ≤ d) :
    ceilDivTotal a d ≤ k ↔ a ≤ d * k := by
  rw [ceilDivTotal_eq_div_1272 a d hd]
  constructor
  · intro h
    have hlt : a + d - 1 < (k + 1) * d := (Nat.div_lt_iff_lt_mul (by omega : 0 < d)).1 (by omega)
    have hcomm : (k + 1) * d = d * k + d := by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  · intro h
    have hcomm : (k + 1) * d = d * k + d := by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    have hlt : a + d - 1 < (k + 1) * d := by omega
    have hdiv : (a + d - 1) / d < k + 1 := (Nat.div_lt_iff_lt_mul (by omega : 0 < d)).2 hlt
    omega

private theorem le_mul_ceilDivTotal_1272 (a d : Nat) (hd : 1 ≤ d) :
    a ≤ d * ceilDivTotal a d :=
  (ceilDivTotal_le_iff_1272 a d (ceilDivTotal a d) hd).1 (Nat.le_refl _)

private theorem ceilDivTotal_antitone_right_1272 (a d1 d2 : Nat) (hd1 : 1 ≤ d1) (h12 : d1 ≤ d2) :
    ceilDivTotal a d2 ≤ ceilDivTotal a d1 := by
  have hd2 : 1 ≤ d2 := by omega
  refine (ceilDivTotal_le_iff_1272 a d2 (ceilDivTotal a d1) hd2).2 ?_
  have h1 : a ≤ d1 * ceilDivTotal a d1 := le_mul_ceilDivTotal_1272 a d1 hd1
  have h2 : d1 * ceilDivTotal a d1 ≤ d2 * ceilDivTotal a d1 := Nat.mul_le_mul_right _ h12
  omega

/-- Exact SWA KV union span identity (`#1272`):
    `t_end_all - t_start_all = min(q, 2047) + w` matches `mg_gqa16_splitkv_part_tc`. -/
theorem mg_splitkv_swa_span_eq_1272 (q w : Nat) :
    (q + w) - (if q + 1 > mgSwaWindow then q + 1 - mgSwaWindow else 0) =
    Nat.min q (mgSwaWindow - 1) + w := by
  unfold mgSwaWindow
  simp only [Nat.min_def]
  split <;> split <;> omega

/-- Bounds on exact non-empty split count `U = ceilDiv(T, ceilDiv(T, S))` (`#1272`):
    `1 ≤ P`, `1 ≤ U ≤ S`, and `U ≤ T`. -/
theorem mg_splitkv_used_splits_bounds_1272 (T S : Nat) (hT : 1 ≤ T) (hS : 1 ≤ S) :
    let P := ceilDivTotal T S
    let U := ceilDivTotal T P
    1 ≤ P ∧ 1 ≤ U ∧ U ≤ S ∧ U ≤ T := by
  intro P U
  have hP : 1 ≤ P := ceilDivTotal_pos_1272 T S hT hS
  have hUpos : 1 ≤ U := ceilDivTotal_pos_1272 T P hT hP
  have hTS : T ≤ S * P := le_mul_ceilDivTotal_1272 T S hS
  have hUleS : U ≤ S := (ceilDivTotal_le_iff_1272 T P S hP).2 (by rw [Nat.mul_comm]; exact hTS)
  have hUleT : U ≤ T := by
    have h1 : T ≤ P * T := Nat.le_mul_of_pos_left T (by omega)
    exact (ceilDivTotal_le_iff_1272 T P T hP).2 h1
  exact ⟨hP, hUpos, hUleS, hUleT⟩

/-- Main Split-KV pruning invariance theorem (`#1272`):
    For any block with `T ≥ 1` tiles and base split count `S ≥ 1`, let `P = ceilDiv(T, S)`
    and `U = ceilDiv(T, P)`. For ANY common pruned split count `S'` satisfying `U ≤ S' ≤ S`:
    1. `ceilDiv(T, S') = P` (exact preservation of `tiles_per` and every split `[s*P, (s+1)*P)`),
    2. Every pruned split `s ≥ S'` satisfies `T ≤ s * P` (guaranteed empty: `n_tiles == 0`, `part_l == 0`). -/
theorem mg_splitkv_prune_preserves_tiles_per_1272 (T S S' : Nat)
    (hT : 1 ≤ T) (hS : 1 ≤ S)
    (hLo : ceilDivTotal T (ceilDivTotal T S) ≤ S')
    (hHi : S' ≤ S) :
    ceilDivTotal T S' = ceilDivTotal T S ∧
    (∀ s : Nat, S' ≤ s → T ≤ s * ceilDivTotal T S) := by
  let P := ceilDivTotal T S
  let U := ceilDivTotal T P
  have hB := mg_splitkv_used_splits_bounds_1272 T S hT hS
  have hP : 1 ≤ P := hB.1
  have hUpos : 1 ≤ U := hB.2.1
  have hS' : 1 ≤ S' := by omega
  have hGe : P ≤ ceilDivTotal T S' := ceilDivTotal_antitone_right_1272 T S' S hS' hHi
  have hTle : T ≤ S' * P := by
    have hTU : T ≤ P * U := le_mul_ceilDivTotal_1272 T P hP
    have hPU : P * U ≤ P * S' := Nat.mul_le_mul_left P hLo
    rw [Nat.mul_comm P S'] at hPU
    exact Nat.le_trans hTU hPU
  have hLe : ceilDivTotal T S' ≤ P := (ceilDivTotal_le_iff_1272 T S' P hS').2 hTle
  refine ⟨by omega, ?_⟩
  intro s hs
  exact Nat.le_trans hTle (Nat.mul_le_mul_right P hs)

/-- Constructive counterexample from Issue `#1272`:
    For `C = 2, k = 16, SWA, S = 16, spos = [1000, 4096]`, slot 0 has `T = 16, P = 1, U = 16`
    while slot 1 has `T = 33, P = 3, U = 11`. Shrinking to longest-only `11` alters slot 0's `P`
    from `1` to `2`, whereas `S' = max(16, 11) = 16` preserves `P` for both blocks. -/
theorem mg_splitkv_counterexample_longest_only_1272 :
    let t0 := ceilDivTotal (Nat.min 1000 (mgSwaWindow - 1) + 8) mgSplitKvTileRows1272
    let t1 := ceilDivTotal (Nat.min 4096 (mgSwaWindow - 1) + 8) mgSplitKvTileRows1272
    let u0 := ceilDivTotal t0 (ceilDivTotal t0 16)
    let u1 := ceilDivTotal t1 (ceilDivTotal t1 16)
    t0 = 16 ∧ t1 = 33 ∧ u0 = 16 ∧ u1 = 11 ∧
    ceilDivTotal t0 u1 = 2 ∧ ceilDivTotal t0 16 = 1 ∧
    Nat.max u0 u1 = 16 := by
  unfold mgSwaWindow mgSplitKvTileRows1272 ceilDivTotal
  decide

theorem ir_mg_df2_splitkv_prune_eligible_bounds_1272 (env : Env)
    (hOk : evalBool env (match irMgDf2SplitkvPruneEligible1272Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    2 ≤ env.u64Val "n_slots" ∧
    env.u64Val "n_slots" ≤ mgMaxSlots1236 ∧
    (env.u64Val "verify_k" = 4 ∨ env.u64Val "verify_k" = 8 ∨ env.u64Val "verify_k" = 16) ∧
    env.boolVal "has_basin" = false := by
  simp only [irMgDf2SplitkvPruneEligible1272Fn, evalBool, evalU64,
    mgMaxSlots1236, mgDf2BlockSize, u64MaxNat] at hOk ⊢
  simp at hOk
  exact ⟨hOk.1.1, hOk.1.2, hOk.2.1, hOk.2.2⟩

theorem ir_mg_df2_splitkv_used_splits_bounds_1272 (env : Env)
    (hT : 1 ≤ env.u64Val "tiles_total")
    (hS : 1 ≤ env.u64Val "base_splits") :
    let u := evalU64 env (match irMgDf2SplitkvUsedSplits1272Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    1 ≤ u ∧ u ≤ env.u64Val "base_splits" ∧ u ≤ env.u64Val "tiles_total" := by
  simp only [irMgDf2SplitkvUsedSplits1272Fn, evalU64, evalBool, Env.bindU64, u64MaxNat]
  have hT0 : env.u64Val "tiles_total" ≠ 0 := by omega
  have hS0 : env.u64Val "base_splits" ≠ 0 := by omega
  simp [hT0, hS0]
  have hB := mg_splitkv_used_splits_bounds_1272 (env.u64Val "tiles_total") (env.u64Val "base_splits") hT hS
  exact ⟨hB.2.1, hB.2.2.1, hB.2.2.2⟩

theorem ir_mg_df2_splitkv_base_splits_bounds_1272 (env : Env) :
    let s := evalU64 env (match irMgDf2SplitkvBaseSplits1272Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    1 ≤ s ∧ s ≤ mgMaxSplitKvSplits1236 := by
  dsimp only
  simp only [irMgDf2SplitkvBaseSplits1272Fn, evalU64, evalBool, Env.bindU64,
    mgMaxSplitKvSplits1236, mgDf2BlockSize, mgSplitKvSwaMaxSplits1272, mgNumKvHeads, u64MaxNat]
  by_cases hf : env.boolVal "is_full" = true <;> simp [hf] <;>
    exact ⟨Nat.le_min.2 ⟨Nat.le_max_right _ _, Nat.le_max_left _ _⟩,
      Nat.le_trans (Nat.min_le_right _ _) (Nat.max_le.2 ⟨by omega, Nat.le_trans (Nat.min_le_right _ _) (by omega)⟩)⟩

/-- 4-aligned Split-KV split count `S'' = min(S, ceil4(U_max))` preserves `[U, S]` and `0-ULP`
    tile/merge invariance identically for every block (`#1272`). -/
theorem mg_splitkv_align4_preserves_tiles_per_1272 (T S U_max : Nat)
    (hT : 1 ≤ T) (hS : 1 ≤ S)
    (hLo : ceilDivTotal T (ceilDivTotal T S) ≤ U_max)
    (hHi : U_max ≤ S) :
    let S'' := Nat.min (ceilDivTotal U_max mgSplitKvMergeUnroll1272 * mgSplitKvMergeUnroll1272) S
    ceilDivTotal T S'' = ceilDivTotal T S ∧
    (∀ s : Nat, S'' ≤ s → T ≤ s * ceilDivTotal T S) := by
  have h4 : U_max ≤ ceilDivTotal U_max mgSplitKvMergeUnroll1272 * mgSplitKvMergeUnroll1272 := by
    have h := le_mul_ceilDivTotal_1272 U_max mgSplitKvMergeUnroll1272 (by unfold mgSplitKvMergeUnroll1272; omega)
    rw [Nat.mul_comm] at h
    exact h
  have hS''Lo : ceilDivTotal T (ceilDivTotal T S) ≤
      Nat.min (ceilDivTotal U_max mgSplitKvMergeUnroll1272 * mgSplitKvMergeUnroll1272) S :=
    Nat.le_min.2 ⟨Nat.le_trans hLo h4, Nat.le_trans hLo hHi⟩
  have hS''Hi : Nat.min (ceilDivTotal U_max mgSplitKvMergeUnroll1272 * mgSplitKvMergeUnroll1272) S ≤ S :=
    Nat.min_le_right _ _
  exact mg_splitkv_prune_preserves_tiles_per_1272 T S _ hT hS hS''Lo hS''Hi

end LeanSonic.Proofs.MuseGlimmerSsotV370
