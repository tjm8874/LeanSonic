/-
  LeanSonic — Muse-Glimmer-1.5 GPU, DFlash-2, cuBLASLt NVFP4 & Serving SSOT (`#1236`)
  ====================================================================================
  Single-location Lean 4 SSOT constants, `LowRustIR` runtime guards, and constructive
  bounds/safety/equivalence proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    - `crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`
    - `crates/leansonic-core/src/muse_glimmer_gpu/dflash2.rs`
    - `crates/leansonic-core/src/muse_glimmer_gpu/cublaslt_nvfp4.rs`
    - `crates/leansonic-cli/src/serve_muse_glimmer.rs`
  Re-uses architectural constants directly from `LeanSonic.Proofs.MuseGlimmer` (Rule 7).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer

namespace LeanSonic.Proofs.MuseGlimmerSsot1236

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.MuseGlimmer

-- ============================================================================
-- 1. Derived & Runtime SSOT Constants (Model ABI, CUDA 13 cuBLASLt ABI, Tokens)
-- ============================================================================

def mgFullLayers1236 : Nat := 13
def mgSwaLayers1236 : Nat := 39

-- DFlash-2 assistant derived / tokenizer constants (Muse-Glimmer-1.5-30B-NVFP4-assistant)
def mgDf2NDraft1236 : Nat := mgDf2BlockSize - 1 -- 15
def mgDf2MaskTok1236 : Nat := 201818
def mgDf2DynDim1236 : Nat := mgHiddenSize / 4 -- 1664
def mgDf2Chunks1236 : Nat := 40

-- Serving control token IDs (Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json)
def mgTokBos1236 : Nat := 200000
def mgTokEos1236 : Nat := 200001
def mgTokEom1236 : Nat := 200007
def mgTokEot1236 : Nat := 200008
def mgTokStart1236 : Nat := 200022
def mgTokMessage1236 : Nat := 200023

-- Reasoning strength schedule (`chat_template.jinja`)
def mgEffortNoneLow1236 : Nat := 8
def mgEffortMedium1236 : Nat := 32
def mgEffortHigh1236 : Nat := 256
def mgEffortXHigh1236 : Nat := 512

-- Serving & Split-KV operational bounds
def mgReserveTailTokens1236 : Nat := 16
def mgMaxSlots1236 : Nat := 16
def mgMaxSplitKvSplits1236 : Nat := 64
def mgMinSplitKvSplits1236 : Nat := 18
def mgLongCtxSplitKvMin1236 : Nat := 100000
def mgBareHeaderMaxBytes1261 : Nat := 128

-- cuBLASLt NVFP4 ABI constants (CUDA 13.x `cublasLt.h` / `library_types.h`)
def mgCublasStatusSuccess1236 : Nat := 0
def mgCublasOpN1236 : Nat := 0
def mgCublasOpT1236 : Nat := 1
def mgCublasCompute32F1236 : Nat := 68
def mgCudaR32F1236 : Nat := 0
def mgCudaR4FE2M1_1236 : Nat := 33
def mgCublasLtDescTransA1236 : Nat := 3
def mgCublasLtDescTransB1236 : Nat := 4
def mgCublasLtDescAScalePtr1236 : Nat := 17
def mgCublasLtDescBScalePtr1236 : Nat := 18
def mgCublasLtDescAScaleMode1236 : Nat := 31
def mgCublasLtDescBScaleMode1236 : Nat := 32
def mgCublasLtPrefMaxWsBytes1236 : Nat := 1
def mgCublasLtScaleVec16Ue4m3_1236 : Nat := 1

-- Blackwell cuBLASLt `128x4` UE4M3 scale swizzle tile geometry
def mgSwizzleTileRows1236 : Nat := 128
def mgSwizzleTileK4_1236 : Nat := 4
def mgSwizzleTileBytes1236 : Nat := 512

-- Channel decoder state tags (`MgChannelState`)
def mgChHeader1236 : Nat := 0
def mgChReasoning1236 : Nat := 1
def mgChVisible1236 : Nat := 2

-- ============================================================================
-- 2. Constructive Constant & Tile Safety Theorems
-- ============================================================================

theorem mg_ssot_layer_counts_exact_1236 :
    mgCountFullAttn mgNumLayers = mgFullLayers1236 ∧
    mgCountSlidingAttn mgNumLayers = mgSwaLayers1236 := by
  exact ⟨mg_layer_full_count, mg_layer_sliding_count⟩

theorem mg_df2_derived_dims_exact_1236 :
    mgDf2NDraft1236 = 15 ∧ mgDf2DynDim1236 = 1664 ∧
    mgDf2KvHeads * mgHeadDim = 1024 ∧ mgNumHeads * mgHeadDim = 4096 := by
  unfold mgDf2NDraft1236 mgDf2BlockSize mgDf2DynDim1236 mgHiddenSize mgDf2KvHeads mgHeadDim mgNumHeads
  decide

theorem mg_swizzle_tile_bytes_exact_1236 :
    mgSwizzleTileRows1236 * mgSwizzleTileK4_1236 = mgSwizzleTileBytes1236 := by decide

theorem mg_swizzle_offset_in_bounds_1236 (rows kBlocks r kb : Nat)
    (hr : r < rows) (hkb : kb < kBlocks) :
    let numK4 := ceilDivTotal kBlocks 4
    let bufBytes := ceilDivTotal rows 128 * 128 * numK4 * 4
    let off := ((r / 128) * numK4 + kb / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (kb % 4)
    off < bufBytes := by
  dsimp only
  simp only [ceilDivTotal, show (4 == 0) = false by decide, show (128 == 0) = false by decide,
    Bool.false_eq_true, ite_false]
  have hrTile : r / 128 < (rows + 128 - 1) / 128 := by omega
  have hkbTile : kb / 4 < (kBlocks + 4 - 1) / 4 := by omega
  have hSub : (r % 32) * 16 + ((r % 128) / 32) * 4 + (kb % 4) < 512 := by omega
  have hTileLt : (r / 128) * ((kBlocks + 4 - 1) / 4) + kb / 4 + 1 ≤
      ((rows + 128 - 1) / 128) * ((kBlocks + 4 - 1) / 4) := by
    have h1 : r / 128 + 1 ≤ (rows + 128 - 1) / 128 := hrTile
    calc (r / 128) * ((kBlocks + 4 - 1) / 4) + kb / 4 + 1
        ≤ (r / 128) * ((kBlocks + 4 - 1) / 4) + (kBlocks + 4 - 1) / 4 := by omega
      _ = (r / 128 + 1) * ((kBlocks + 4 - 1) / 4) := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ ((rows + 128 - 1) / 128) * ((kBlocks + 4 - 1) / 4) := Nat.mul_le_mul_right _ h1
  have hScaled := Nat.mul_le_mul_right 512 hTileLt
  have hBufEq : ((rows + 128 - 1) / 128) * 128 * ((kBlocks + 4 - 1) / 4) * 4 =
      (((rows + 128 - 1) / 128) * ((kBlocks + 4 - 1) / 4)) * 512 := by
    have := Nat.mul_assoc ((rows + 128 - 1) / 128) 128 ((kBlocks + 4 - 1) / 4)
    have hcomm : 128 * ((kBlocks + 4 - 1) / 4) = ((kBlocks + 4 - 1) / 4) * 128 := Nat.mul_comm _ _
    calc ((rows + 128 - 1) / 128) * 128 * ((kBlocks + 4 - 1) / 4) * 4
        = ((rows + 128 - 1) / 128) * (128 * ((kBlocks + 4 - 1) / 4)) * 4 := by rw [this]
      _ = ((rows + 128 - 1) / 128) * (((kBlocks + 4 - 1) / 4) * 128) * 4 := by rw [hcomm]
      _ = (((rows + 128 - 1) / 128) * ((kBlocks + 4 - 1) / 4)) * 128 * 4 := by rw [← Nat.mul_assoc]
      _ = (((rows + 128 - 1) / 128) * ((kBlocks + 4 - 1) / 4)) * 512 := by rw [Nat.mul_assoc]
  rw [hBufEq]
  rw [Nat.add_mul, Nat.one_mul] at hScaled
  omega

theorem mg_tok_controls_ordered_1236 :
    mgTokBos1236 < mgTokEos1236 ∧ mgTokEos1236 < mgTokEom1236 ∧
    mgTokEom1236 < mgTokEot1236 ∧ mgTokEot1236 < mgTokStart1236 ∧
    mgTokStart1236 < mgTokMessage1236 ∧ mgTokMessage1236 < mgVocabSize := by
  decide

-- ============================================================================
-- 3. Layer 2 LowRustIR Declarations (`muse_glimmer_gpu/*` & `serve_muse_glimmer.rs`)
-- ============================================================================

def irMgIsFullAttn1236Fn : FnDecl :=
  { name := "mg_is_full_attn_1236_ir"
    doc := "SSOT #1236: true iff Muse-Glimmer layer index is a global NoPE layer (layer % 4 == 3)."
    params := [("layer", .u64)]
    body := .retBool (.eq (.mod (.var "layer") (.lit 4)) (.lit 3)) }

def irMgFullAttnIndex1236Fn : FnDecl :=
  { name := "mg_full_attn_index_1236_ir"
    doc := "SSOT #1236: dense global-layer ordinal (layer / 4)."
    params := [("layer", .u64)]
    body := .retU64 (.div (.var "layer") (.lit 4)) }

def irMgSlidingAttnIndex1236Fn : FnDecl :=
  { name := "mg_sliding_attn_index_1236_ir"
    doc := "SSOT #1236: dense SWA-layer ordinal ((layer / 4) * 3 + layer % 4)."
    params := [("layer", .u64)]
    body := .retU64 (.satAdd (.satMul (.div (.var "layer") (.lit 4)) (.lit 3))
      (.mod (.var "layer") (.lit 4))) }

def irMgLayerInBounds1236Fn : FnDecl :=
  { name := "mg_layer_in_bounds_1236_ir"
    doc := "SSOT #1236: true iff Muse-Glimmer layer index < 52."
    params := [("layer", .u64)]
    body := .retBool (.lt (.var "layer") (.lit mgNumLayers)) }

def irMgSlotInBounds1236Fn : FnDecl :=
  { name := "mg_slot_in_bounds_1236_ir"
    doc := "SSOT #1236: true iff slot < max_slots."
    params := [("slot", .u64), ("max_slots", .u64)]
    body := .retBool (.lt (.var "slot") (.var "max_slots")) }

def irMgPosFitsCtx1236Fn : FnDecl :=
  { name := "mg_pos_fits_ctx_1236_ir"
    doc := "SSOT #1236: true iff cur_pos + n_tok < max_ctx (saturating)."
    params := [("cur_pos", .u64), ("n_tok", .u64), ("max_ctx", .u64)]
    body := .retBool (.lt (.satAdd (.var "cur_pos") (.var "n_tok")) (.var "max_ctx")) }

def irMgUseBasinStage1236Fn : FnDecl :=
  { name := "mg_use_basin_stage_1236_ir"
    doc := "SSOT #1236: true iff BasinKV prefill stages from pos 0 with n_tok > working_set."
    params := [("has_basin", .bool), ("cur_pos", .u64), ("n_tok", .u64), ("working_set", .u64)]
    body := .retBool (.and (.var "has_basin")
      (.and (.eq (.var "cur_pos") (.lit 0))
        (.lt (.var "working_set") (.var "n_tok")))) }

def irMgSplitKvSplits1236Fn : FnDecl :=
  { name := "mg_splitkv_splits_1236_ir"
    doc := "SSOT #1236: wave-adaptive Split-KV partition count clamped to [18, 64]."
    params := [("sm_count", .u64), ("max_ctx", .u64)]
    body := .retU64 (.letU64 "raw"
      (.ite (.le (.lit mgLongCtxSplitKvMin1236) (.var "max_ctx"))
        (.ceilDiv (.var "sm_count") (.lit 2))
        (.ceilDiv (.var "sm_count") (.lit 4)))
      (.min (.max (.var "raw") (.lit mgMinSplitKvSplits1236)) (.lit mgMaxSplitKvSplits1236))) }

def irMgIsCublasLtBatch1236Fn : FnDecl :=
  { name := "mg_is_cublaslt_batch_1236_ir"
    doc := "SSOT #1236: true iff batch rows qualify for cuBLASLt NVFP4 (b >= 128 && b % 16 == 0)."
    params := [("b", .u64)]
    body := .retBool (.and (.le (.lit 128) (.var "b"))
      (.eq (.mod (.var "b") (.lit 16)) (.lit 0))) }

def irMgIsW4a4Batch32_1236Fn : FnDecl :=
  { name := "mg_is_w4a4_batch32_1236_ir"
    doc := "SSOT #1236: true iff batch rows >= 32 (fused W4A4 B>=32 path)."
    params := [("b", .u64)]
    body := .retBool (.le (.lit 32) (.var "b")) }

def irMgIsW4a4Batch16_1236Fn : FnDecl :=
  { name := "mg_is_w4a4_batch16_1236_ir"
    doc := "SSOT #1236: true iff batch rows >= 16."
    params := [("b", .u64)]
    body := .retBool (.le (.lit 16) (.var "b")) }

def irMgIsW4a4Batch4_1236Fn : FnDecl :=
  { name := "mg_is_w4a4_batch4_1236_ir"
    doc := "SSOT #1236: true iff batch rows >= 4."
    params := [("b", .u64)]
    body := .retBool (.le (.lit 4) (.var "b")) }

def irMgIsSingleRow1236Fn : FnDecl :=
  { name := "mg_is_single_row_1236_ir"
    doc := "SSOT #1236: true iff batch rows == 1 (GEMV / single-token path)."
    params := [("b", .u64)]
    body := .retBool (.eq (.var "b") (.lit 1)) }

def irMgIsW4a4Batch64_1236Fn : FnDecl :=
  { name := "mg_is_w4a4_batch64_1236_ir"
    doc := "SSOT #1236: true iff batch rows >= 64 (4w2b TC FA2 prefill path)."
    params := [("b", .u64)]
    body := .retBool (.le (.lit 64) (.var "b")) }

def irMgIsW4a4Batch128_1236Fn : FnDecl :=
  { name := "mg_is_w4a4_batch128_1236_ir"
    doc := "SSOT #1236: true iff batch rows >= 128 (b128 NVFP4 tile path)."
    params := [("b", .u64)]
    body := .retBool (.le (.lit 128) (.var "b")) }

def irMgBatchSlotsValid1236Fn : FnDecl :=
  { name := "mg_batch_slots_valid_1236_ir"
    doc := "SSOT #1236: true iff 1 <= b <= min(max_slots, 16) and b == tok_len."
    params := [("b", .u64), ("tok_len", .u64), ("max_slots", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "b"))
      (.and (.eq (.var "b") (.var "tok_len"))
        (.and (.le (.var "b") (.var "max_slots"))
          (.le (.var "b") (.lit mgMaxSlots1236))))) }

def irMgIsBatchedMode1236Fn : FnDecl :=
  { name := "mg_is_batched_mode_1236_ir"
    doc := "SSOT #1236: true iff n > 1 (continuous batching / multi-slot mode)."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 1) (.var "n")) }

def irMgCanWaitBatch1236Fn : FnDecl :=
  { name := "mg_can_wait_batch_1236_ir"
    doc := "SSOT #1236: true iff active == 0 && pending < max_slots (coalesce window)."
    params := [("active_len", .u64), ("pending_len", .u64), ("max_slots", .u64)]
    body := .retBool (.and (.eq (.var "active_len") (.lit 0))
      (.lt (.var "pending_len") (.var "max_slots"))) }

def irMgBothEmpty1236Fn : FnDecl :=
  { name := "mg_both_empty_1236_ir"
    doc := "SSOT #1236: true iff both active and pending queues are empty."
    params := [("active_len", .u64), ("pending_len", .u64)]
    body := .retBool (.and (.eq (.var "active_len") (.lit 0))
      (.eq (.var "pending_len") (.lit 0))) }

def irMgCanDispatchSlot1236Fn : FnDecl :=
  { name := "mg_can_dispatch_slot_1236_ir"
    doc := "SSOT #1236: true iff pending_len > 0 && free_len > 0."
    params := [("pending_len", .u64), ("free_len", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "pending_len"))
      (.lt (.lit 0) (.var "free_len"))) }

def irMgIsDf2VerifyBatch1236Fn : FnDecl :=
  { name := "mg_is_df2_verify_batch_1236_ir"
    doc := "SSOT #1236: true iff batch matches DFlash-2 verify width (16) on a global layer."
    params := [("b", .u64), ("is_full", .bool)]
    body := .retBool (.and (.eq (.var "b") (.lit mgDf2BlockSize)) (.var "is_full")) }

def irMgIsDf2TargetLayer1236Fn : FnDecl :=
  { name := "mg_is_df2_target_layer_1236_ir"
    doc := "SSOT #1236: true iff layer is in DFlash-2 tap schedule {1, 13, 25, 37, 49}."
    params := [("layer", .u64)]
    body := .retBool (.or (.eq (.var "layer") (.lit 1))
      (.or (.eq (.var "layer") (.lit 13))
        (.or (.eq (.var "layer") (.lit 25))
          (.or (.eq (.var "layer") (.lit 37))
            (.eq (.var "layer") (.lit 49)))))) }

def irMgDf2PrefillSkipEnd1236Fn : FnDecl :=
  { name := "mg_df2_prefill_skip_end_1236_ir"
    doc := "SSOT #1236: floor(max(prompt_len - 2112, 0) / chunk_cap) * chunk_cap (0 if chunk_cap == 0)."
    params := [("prompt_len", .u64), ("chunk_cap", .u64)]
    body := .retU64 (.ite (.eq (.var "chunk_cap") (.lit 0))
      (.lit 0)
      (.satMul (.div (.satSub (.var "prompt_len") (.lit mgSwaRingCap)) (.var "chunk_cap"))
        (.var "chunk_cap"))) }

def irMgDf2LayerInBounds1236Fn : FnDecl :=
  { name := "mg_df2_layer_in_bounds_1236_ir"
    doc := "SSOT #1236: true iff DFlash-2 assistant layer index < 5."
    params := [("layer", .u64)]
    body := .retBool (.lt (.var "layer") (.lit mgDf2Layers)) }

def irMgDf2RingSlot1236Fn : FnDecl :=
  { name := "mg_df2_ring_slot_1236_ir"
    doc := "SSOT #1236: SWA ring slot index (pos % 2112)."
    params := [("pos", .u64)]
    body := .retU64 (.mod (.var "pos") (.lit mgSwaRingCap)) }

def irMgNonEmpty1236Fn : FnDecl :=
  { name := "mg_non_empty_1236_ir"
    doc := "SSOT #1236: true iff count > 0."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n")) }

def irMgCublasOk1236Fn : FnDecl :=
  { name := "mg_cublas_ok_1236_ir"
    doc := "SSOT #1236: true iff cuBLASLt status == CUBLAS_STATUS_SUCCESS (0)."
    params := [("status", .u64)]
    body := .retBool (.eq (.var "status") (.lit mgCublasStatusSuccess1236)) }

def irMgCublasAlgoValid1236Fn : FnDecl :=
  { name := "mg_cublas_algo_valid_1236_ir"
    doc := "SSOT #1236: true iff heuristic algorithm succeeded and fits workspace cap."
    params := [("state", .u64), ("ws_size", .u64), ("ws_cap", .u64)]
    body := .retBool (.and (.eq (.var "state") (.lit mgCublasStatusSuccess1236))
      (.le (.var "ws_size") (.var "ws_cap"))) }

def irMgSwizzleAligned1236Fn : FnDecl :=
  { name := "mg_swizzle_aligned_1236_ir"
    doc := "SSOT #1236: true iff GEMM M is 128-aligned and K is 64-aligned for NVFP4 128x4 swizzle."
    params := [("m", .u64), ("k", .u64)]
    body := .retBool (.and (.eq (.mod (.var "m") (.lit 128)) (.lit 0))
      (.eq (.mod (.var "k") (.lit 64)) (.lit 0))) }

def irMgSwizzleBufBytes1236Fn : FnDecl :=
  { name := "mg_swizzle_buf_bytes_1236_ir"
    doc := "SSOT #1236: exact padded byte count for 128x4 cuBLASLt UE4M3 scale matrix."
    params := [("rows", .u64), ("k_blocks", .u64)]
    body := .retU64 (.satMul
      (.satMul (.satMul (.ceilDiv (.var "rows") (.lit 128)) (.lit 128))
        (.ceilDiv (.var "k_blocks") (.lit 4)))
      (.lit 4)) }

def irMgSwizzleOffset1236Fn : FnDecl :=
  { name := "mg_swizzle_offset_1236_ir"
    doc := "SSOT #1236: 128x4 tiled UE4M3 scale offset for row `r`, scale block `kb`."
    params := [("r", .u64), ("kb", .u64), ("num_k4", .u64)]
    body := .retU64 (.satAdd
      (.satAdd
        (.satAdd
          (.satMul (.satAdd (.satMul (.div (.var "r") (.lit 128)) (.var "num_k4"))
            (.div (.var "kb") (.lit 4))) (.lit 512))
          (.satMul (.mod (.var "r") (.lit 32)) (.lit 16)))
        (.satMul (.div (.mod (.var "r") (.lit 128)) (.lit 32)) (.lit 4)))
      (.mod (.var "kb") (.lit 4))) }

def irMgReasoningStrength1236Fn : FnDecl :=
  { name := "mg_reasoning_strength_1236_ir"
    doc := "SSOT #1236: effort code (0=none/low, 1=medium, 2=high, _=xhigh) -> strength integer."
    params := [("effort_code", .u64)]
    body := .retU64 (.ite (.eq (.var "effort_code") (.lit 0)) (.lit mgEffortNoneLow1236)
      (.ite (.eq (.var "effort_code") (.lit 1)) (.lit mgEffortMedium1236)
        (.ite (.eq (.var "effort_code") (.lit 2)) (.lit mgEffortHigh1236)
          (.lit mgEffortXHigh1236)))) }

def irMgIsControlTok1236Fn : FnDecl :=
  { name := "mg_is_control_tok_1236_ir"
    doc := "SSOT #1236: true iff token ID >= MG_TOK_BOS (200_000)."
    params := [("tok", .u64)]
    body := .retBool (.le (.lit mgTokBos1236) (.var "tok")) }

def irMgIsChannelResetTok1236Fn : FnDecl :=
  { name := "mg_is_channel_reset_tok_1236_ir"
    doc := "SSOT #1236: true iff token ID is `<|start|>` (200_022) or `<|eom|>` (200_007)."
    params := [("tok", .u64)]
    body := .retBool (.or (.eq (.var "tok") (.lit mgTokStart1236))
      (.eq (.var "tok") (.lit mgTokEom1236))) }

def irMgIsChannelMessageTok1236Fn : FnDecl :=
  { name := "mg_is_channel_message_tok_1236_ir"
    doc := "SSOT #1236: true iff token ID is `<|message|>` (200_023)."
    params := [("tok", .u64)]
    body := .retBool (.eq (.var "tok") (.lit mgTokMessage1236)) }

def irMgIsStopTok1236Fn : FnDecl :=
  { name := "mg_is_stop_tok_1236_ir"
    doc := "SSOT #1236: true iff token ID is `<|end_of_text|>` (200_001) or `<|eot|>` (200_008)."
    params := [("tok", .u64)]
    body := .retBool (.or (.eq (.var "tok") (.lit mgTokEos1236))
      (.eq (.var "tok") (.lit mgTokEot1236))) }

def irMgChannelNextState1236Fn : FnDecl :=
  { name := "mg_channel_next_state_1236_ir"
    doc := "SSOT #1236: MgChannelDecoder transition (0=Header, 1=Reasoning, 2=Visible)."
    params := [("cur_state", .u64), ("tok", .u64), ("is_to_self", .bool)]
    body := .retU64 (.ite
      (.or (.eq (.var "tok") (.lit mgTokStart1236)) (.eq (.var "tok") (.lit mgTokEom1236)))
      (.lit mgChHeader1236)
      (.ite (.eq (.var "tok") (.lit mgTokMessage1236))
        (.ite (.var "is_to_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
        (.var "cur_state"))) }

def irMgBareHeaderFits1261Fn : FnDecl :=
  { name := "mg_bare_header_fits_1261_ir"
    doc := "SSOT #1261: bounded bare-header holdback length guard (1 <= len <= 128)."
    params := [("len", .u64)]
    body := .retBool (.and (.le (.lit 1) (.var "len"))
      (.le (.var "len") (.lit mgBareHeaderMaxBytes1261))) }

def irMgHeaderOrBareRecipientIsSelf1261Fn : FnDecl :=
  { name := "mg_header_or_bare_recipient_is_self_1261_ir"
    doc := "SSOT #1261: true iff <|message|> targets recipient=self from either Header state or a matched bare header."
    params := [("in_header", .bool), ("header_is_self", .bool), ("bare_matched", .bool), ("bare_is_self", .bool)]
    body := .retBool (.ite (.var "in_header")
      (.var "header_is_self")
      (.and (.var "bare_matched") (.var "bare_is_self"))) }

def irMgChannelNextStateWithBare1261Fn : FnDecl :=
  { name := "mg_channel_next_state_with_bare_1261_ir"
    doc := "SSOT #1261: MgChannelDecoder transition with bare to=<recipient><|message|> detection (prevents to=self reasoning leak)."
    params := [("cur_state", .u64), ("tok", .u64), ("header_is_self", .bool), ("bare_matched", .bool), ("bare_is_self", .bool)]
    body := .retU64 (.ite
      (.or (.eq (.var "tok") (.lit mgTokStart1236)) (.eq (.var "tok") (.lit mgTokEom1236)))
      (.lit mgChHeader1236)
      (.ite (.eq (.var "tok") (.lit mgTokMessage1236))
        (.ite (.eq (.var "cur_state") (.lit mgChHeader1236))
          (.ite (.var "header_is_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
          (.ite (.var "bare_matched")
            (.ite (.var "bare_is_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
            (.var "cur_state")))
        (.var "cur_state"))) }

def irMgPromptExceedsCtx1236Fn : FnDecl :=
  { name := "mg_prompt_exceeds_ctx_1236_ir"
    doc := "SSOT #1236: true iff prompt ids_len + 16 >= max_ctx (pre-stream admission guard)."
    params := [("ids_len", .u64), ("max_ctx", .u64)]
    body := .retBool (.le (.var "max_ctx") (.satAdd (.var "ids_len") (.lit mgReserveTailTokens1236))) }

def irMgMaxNewClamped1236Fn : FnDecl :=
  { name := "mg_max_new_clamped_1236_ir"
    doc := "SSOT #1236: clamp requested max_tokens to max_ctx - (prompt_len + 16)."
    params := [("req_max", .u64), ("max_ctx", .u64), ("prompt_len", .u64)]
    body := .retU64 (.min (.var "req_max")
      (.satSub (.var "max_ctx") (.satAdd (.var "prompt_len") (.lit mgReserveTailTokens1236)))) }

def irMgBatchMaxSlots1236Fn : FnDecl :=
  { name := "mg_batch_max_slots_1236_ir"
    doc := "SSOT #1236: clamp continuous-batch slot count to [1, 16]."
    params := [("n", .u64)]
    body := .retU64 (.min (.max (.var "n") (.lit 1)) (.lit mgMaxSlots1236)) }

def irMgBatchPrefillDone1236Fn : FnDecl :=
  { name := "mg_batch_prefill_done_1236_ir"
    doc := "SSOT #1236: true iff prefill token completes request (hit_stop || max_new <= 1)."
    params := [("hit_stop", .bool), ("max_new", .u64)]
    body := .retBool (.or (.var "hit_stop") (.le (.var "max_new") (.lit 1))) }

def irMgBatchShouldFinish1236Fn : FnDecl :=
  { name := "mg_batch_should_finish_1236_ir"
    doc := "SSOT #1236: true iff active batch slot terminates (!send_ok || hit_stop || emitted >= max_new)."
    params := [("send_ok", .bool), ("hit_stop", .bool), ("emitted", .u64), ("max_new", .u64)]
    body := .retBool (.or (.not (.var "send_ok"))
      (.or (.var "hit_stop") (.le (.var "max_new") (.var "emitted")))) }

/-- `#1310`: OpenAI `tool_choice: "none"` suppresses tool prompt declarations and ATEM extraction. -/
def irMgAtemToolChoiceAllowsTools1310Fn : FnDecl :=
  { name := "mg_atem_tool_choice_allows_tools_1310_ir"
    doc := "SSOT #1310: enables Muse-Glimmer tools & ATEM extraction iff tools are declared and tool_choice != none."
    params := [("has_tools", .bool), ("is_tool_choice_none", .bool)]
    body := .retBool (.and (.var "has_tools") (.not (.var "is_tool_choice_none"))) }

/-- `#1310`: midpoint dot index `len / 2` for doubled namespace names `x.x` (odd `len >= 3`; `0` = invalid). -/
def irMgAtemDoubleNameSplitIdx1310Fn : FnDecl :=
  { name := "mg_atem_double_name_split_idx_1310_ir"
    doc := "SSOT #1310: returns midpoint dot offset len/2 when name_len >= 3 and odd (x.x candidate), else 0."
    params := [("name_len", .u64)]
    body := .retU64
      (.ite (.and (.le (.lit 3) (.var "name_len")) (.eq (.mod (.var "name_len") (.lit 2)) (.lit 1)))
        (.div (.var "name_len") (.lit 2))
        (.lit 0)) }

/-- `#1310`: tool name resolution priority (`0 = none`, `1 = exact`, `2 = doubled x.x unwrap`). -/
def irMgAtemMatchMode1310Fn : FnDecl :=
  { name := "mg_atem_match_mode_1310_ir"
    doc := "SSOT #1310: prefers exact tool match (1) strictly over doubled x.x unwrap (2), else 0."
    params := [("has_exact_match", .bool), ("has_double_match", .bool)]
    body := .retU64
      (.ite (.var "has_exact_match") (.lit 1)
        (.ite (.var "has_double_match") (.lit 2) (.lit 0))) }

/-- `#1310`: gates ATEM extraction: requires active tools, outside fenced/inline code, and valid match. -/
def irMgAtemShouldExtract1310Fn : FnDecl :=
  { name := "mg_atem_should_extract_1310_ir"
    doc := "SSOT #1310: extracts ATEM call iff tools_active && !inside_fence && match_mode != 0."
    params := [("tools_active", .bool), ("inside_fence", .bool), ("match_mode", .u64)]
    body := .retBool
      (.and (.var "tools_active")
        (.and (.not (.var "inside_fence")) (.not (.eq (.var "match_mode") (.lit 0))))) }

/-- `#1311`: maximum wide greedy verify width (`B = 64`, matching `b64` NVFP4 kernels & `DF2` logits cap). -/
def mgWideVerifyMaxB1311 : Nat := 64

/-- `#1311`: solo verify CUDA Graph bucket count `{2, 4, 8, 16, 32, 64}`. -/
def mgWideVerifyBuckets1311 : Nat := 6

/-- `#1311`: wide greedy verify window cap bounded by `DF2_BLOCK=16` when non-greedy/grammar-conflicted,
    and bounded by `min(max_wide_b, 64, rem_new, rem_ctx, rem_full_ctx)` when greedy. -/
def irMgGreedyWideVerifyCap1311Fn : FnDecl :=
  { name := "mg_greedy_wide_verify_cap_1311_ir"
    doc := "SSOT #1311: wide greedy verify cap bounded by 16 (non-greedy/grammar) or 64 and SWA/BasinKV headroom."
    params :=
      [ ("is_greedy", .bool)
      , ("has_grammar_conflict", .bool)
      , ("rem_new", .u64)
      , ("rem_ctx", .u64)
      , ("rem_full_ctx", .u64)
      , ("max_wide_b", .u64) ]
    body := .retU64
      (.min
        (.ite (.and (.var "is_greedy") (.not (.var "has_grammar_conflict")))
          (.min (.var "max_wide_b") (.lit mgWideVerifyMaxB1311))
          (.lit 16))
        (.min (.var "rem_new") (.min (.var "rem_ctx") (.var "rem_full_ctx")))) }

/-- `#1311`: maps solo verify bucket index `0..5` to width `{2, 4, 8, 16, 32, 64}`. -/
def irMgWideVerifyBucketWidth1311Fn : FnDecl :=
  { name := "mg_wide_verify_bucket_width_1311_ir"
    doc := "SSOT #1311: maps solo verify CUDA Graph bucket index 0..5 to width {2, 4, 8, 16, 32, 64}."
    params := [("bucket_idx", .u64)]
    body := .retU64
      (.ite (.eq (.var "bucket_idx") (.lit 0)) (.lit 2)
        (.ite (.eq (.var "bucket_idx") (.lit 1)) (.lit 4)
          (.ite (.eq (.var "bucket_idx") (.lit 2)) (.lit 8)
            (.ite (.eq (.var "bucket_idx") (.lit 3)) (.lit 16)
              (.ite (.eq (.var "bucket_idx") (.lit 4)) (.lit 32) (.lit 64)))))) }

/-- `#1311`: decides whether to bypass 5-layer `DFlash-2` drafting for a greedy pattern-extrapolated series. -/
def irMgShouldSkipNextDf2Draft1311Fn : FnDecl :=
  { name := "mg_should_skip_next_df2_draft_1311_ir"
    doc := "SSOT #1311: skips 5-layer DFlash-2 draft when greedy pattern series has length >= 15 (or >= 8 after full accept) and KV headroom."
    params :=
      [ ("used_pattern_series", .bool)
      , ("full_series_accepted", .bool)
      , ("next_series_len", .u64)
      , ("rem_ctx", .u64)
      , ("rem_full_ctx", .u64) ]
    body := .retBool
      (.or
        (.and (.le (.lit 15) (.var "next_series_len"))
          (.and (.le (.lit 32) (.var "rem_ctx")) (.le (.lit 32) (.var "rem_full_ctx"))))
        (.and (.var "used_pattern_series")
          (.and (.var "full_series_accepted")
            (.and (.le (.lit 8) (.var "next_series_len"))
              (.and (.le (.lit 16) (.var "rem_ctx")) (.le (.lit 16) (.var "rem_full_ctx"))))))) }

/-- `#1328`: FP32 LM Head logits row byte stride (`V = 202,048 × 4 B = 808,192 B`). -/
def mgWideLmHeadRowBytes1328 : Nat := 202048 * 4

/-- `#1328`: FP32 LM Head logits bytes for 32-row tile (`25,862,144 B`). -/
def mgWideLmHeadBytes32_1328 : Nat := 32 * mgWideLmHeadRowBytes1328

/-- `#1328`: FP32 LM Head logits bytes for 64-row tile (`51,724,288 B`). -/
def mgWideLmHeadBytes64_1328 : Nat := 64 * mgWideLmHeadRowBytes1328

/-- `#1328`: fused `scale_argmax` partial scratch bytes per row (`198 tiles × 8 B = 1,584 B`). -/
def mgArgmaxScratchRowBytes1328 : Nat := 198 * 8

/-- `#1328`: `splitkv_m` argmax partial scratch bytes for 32-row tile (`50,688 B`). -/
def mgArgmaxScratchBytes32_1328 : Nat := 32 * mgArgmaxScratchRowBytes1328

/-- `#1328`: `splitkv_m` argmax partial scratch bytes for 64-row tile (`101,376 B <= 131,072 B`). -/
def mgArgmaxScratchBytes64_1328 : Nat := 64 * mgArgmaxScratchRowBytes1328

/-- `#1328`: selects solo wide-verify LM Head projection tile width (`64`, `32`, or `min(verify_k, 16)`)
    by aliasing the dead post-layer-51 `mlp_gu_bf16` scratch buffer when `cuBLASLt` is active and both
    logits (`pad16(rows) * V * 4`) and `splitkv_m` argmax partial scratch fit within allocated bounds. -/
def irMgWideLmHeadTileRows1328Fn : FnDecl :=
  { name := "mg_wide_lm_head_tile_rows_1328_ir"
    doc := "SSOT #1328: selects solo wide-verify LM Head tile width (64, 32, or min(verify_k, 16)) reusing dead mlp_gu_bf16 within exact byte capacity."
    params :=
      [ ("verify_k", .u64)
      , ("mlp_gu_bytes", .u64)
      , ("splitkv_m_bytes", .u64)
      , ("lt_eligible", .bool)
      , ("allow_wide", .bool) ]
    body := .retU64
      (.ite
        (.and (.var "allow_wide")
          (.and (.var "lt_eligible")
            (.and (.le (.lit 64) (.var "verify_k"))
              (.and (.le (.lit mgWideLmHeadBytes64_1328) (.var "mlp_gu_bytes"))
                    (.le (.lit mgArgmaxScratchBytes64_1328) (.var "splitkv_m_bytes"))))))
        (.lit 64)
        (.ite
          (.and (.var "allow_wide")
            (.and (.var "lt_eligible")
              (.and (.le (.lit 32) (.var "verify_k"))
                (.and (.le (.lit mgWideLmHeadBytes32_1328) (.var "mlp_gu_bytes"))
                      (.le (.lit mgArgmaxScratchBytes32_1328) (.var "splitkv_m_bytes"))))))
          (.lit 32)
          (.min (.var "verify_k") (.lit 16)))) }

/-- `#1328`: returns `true` iff solo wide-verify LM Head aliases `mlp_gu_bf16` (`tile_rows > 16`),
    else `false` (uses the existing 16-row `verify_logits` buffer). -/
def irMgWideLmHeadUsesMlpGu1328Fn : FnDecl :=
  { name := "mg_wide_lm_head_uses_mlp_gu_1328_ir"
    doc := "SSOT #1328: aliases dead post-MLP mlp_gu_bf16 iff selected LM Head tile width exceeds 16 rows."
    params := [("tile_rows", .u64)]
    body := .retBool (.lt (.lit 16) (.var "tile_rows")) }

/-- `#1342`: Shared `splitkv_{o,m,l}` scratch row capacity (`64 splits × 16 rows = 1,024 rows`, `+0 B` VRAM). -/
def mgSoloSplitKvCapRows1342 : Nat := 1024

/-- `#1342`: Solo & wide-verify Split-KV split count (`0` means bypass Split-KV).
    Extends `mg_gqa16_splitkv_part_tc` (`+0 B` VRAM) to `B = 1` SWA (replacing 16×-redundant scalar
    `mg_gqa_attn_gate_f32`) and wide solo-verify CUDA Graphs (`B ∈ 17..=64`, replacing non-Split-KV
    `mg_gqa_flash_attn_tc` / `mg_gqa16_flash_attn_prefill_tc` that caused the `64K → 128K` cliff). -/
def irMgSoloSplitKvSplits1342Fn : FnDecl :=
  let raw : U64Expr :=
    .ite (.var "is_full") (.var "base_splits") (.min (.lit 16) (.var "base_splits"))
  let legacyOk : BoolExpr :=
    .or (.and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit 16)))
        (.and (.var "is_full") (.eq (.var "b") (.lit 1)))
  let wideOk : BoolExpr :=
    .and (.var "allow_wide")
         (.and (.le (.lit 1) (.var "b"))
               (.and (.le (.var "b") (.lit 64))
                     (.or (.le (.var "b") (.lit 16)) (.var "is_decode_graph"))))
  let eligible : BoolExpr := .or legacyOk wideOk
  { name := "mg_solo_splitkv_splits_1342_ir"
    doc := "SSOT #1342: Returns Split-KV split count (0 = bypass) for Muse-Glimmer solo/wide-verify within existing 1024-row scratch (+0 B VRAM)."
    params :=
      [ ("b", .u64)
      , ("is_full", .bool)
      , ("is_decode_graph", .bool)
      , ("base_splits", .u64)
      , ("allow_wide", .bool) ]
    body := .retU64 (.ite eligible (.min raw (.div (.lit mgSoloSplitKvCapRows1342) (.var "b"))) (.lit 0)) }

def museGlimmerSsot1236Fns : List FnDecl :=
  [ irMgIsFullAttn1236Fn
  , irMgFullAttnIndex1236Fn
  , irMgSlidingAttnIndex1236Fn
  , irMgLayerInBounds1236Fn
  , irMgSlotInBounds1236Fn
  , irMgPosFitsCtx1236Fn
  , irMgUseBasinStage1236Fn
  , irMgSplitKvSplits1236Fn
  , irMgIsCublasLtBatch1236Fn
  , irMgIsW4a4Batch32_1236Fn
  , irMgIsW4a4Batch16_1236Fn
  , irMgIsW4a4Batch4_1236Fn
  , irMgIsSingleRow1236Fn
  , irMgIsW4a4Batch64_1236Fn
  , irMgIsW4a4Batch128_1236Fn
  , irMgBatchSlotsValid1236Fn
  , irMgIsBatchedMode1236Fn
  , irMgCanWaitBatch1236Fn
  , irMgBothEmpty1236Fn
  , irMgCanDispatchSlot1236Fn
  , irMgIsDf2VerifyBatch1236Fn
  , irMgIsDf2TargetLayer1236Fn
  , irMgDf2PrefillSkipEnd1236Fn
  , irMgDf2LayerInBounds1236Fn
  , irMgDf2RingSlot1236Fn
  , irMgNonEmpty1236Fn
  , irMgCublasOk1236Fn
  , irMgCublasAlgoValid1236Fn
  , irMgSwizzleAligned1236Fn
  , irMgSwizzleBufBytes1236Fn
  , irMgSwizzleOffset1236Fn
  , irMgReasoningStrength1236Fn
  , irMgIsControlTok1236Fn
  , irMgIsChannelResetTok1236Fn
  , irMgIsChannelMessageTok1236Fn
  , irMgIsStopTok1236Fn
  , irMgChannelNextState1236Fn
  , irMgBareHeaderFits1261Fn
  , irMgHeaderOrBareRecipientIsSelf1261Fn
  , irMgChannelNextStateWithBare1261Fn
  , irMgPromptExceedsCtx1236Fn
  , irMgMaxNewClamped1236Fn
  , irMgBatchMaxSlots1236Fn
  , irMgBatchPrefillDone1236Fn
  , irMgBatchShouldFinish1236Fn
  , irMgAtemToolChoiceAllowsTools1310Fn
  , irMgAtemDoubleNameSplitIdx1310Fn
  , irMgAtemMatchMode1310Fn
  , irMgAtemShouldExtract1310Fn
  , irMgGreedyWideVerifyCap1311Fn
  , irMgWideVerifyBucketWidth1311Fn
  , irMgShouldSkipNextDf2Draft1311Fn
  , irMgWideLmHeadTileRows1328Fn
  , irMgWideLmHeadUsesMlpGu1328Fn
  , irMgSoloSplitKvSplits1342Fn ]

-- ============================================================================
-- 4. Universal LowRustIR Equivalence & Safety Proofs
-- ============================================================================

theorem ir_mg_is_full_attn_equiv_1236 (env : Env) :
    evalBool env (.eq (.mod (.var "layer") (.lit 4)) (.lit 3)) =
    mgIsFullAttn (env.u64Val "layer") := by
  simp [evalBool, evalU64, mgIsFullAttn, u64MaxNat]

theorem ir_mg_full_attn_index_equiv_1236 (env : Env) :
    evalU64 env (.div (.var "layer") (.lit 4)) =
    mgFullAttnIndex (env.u64Val "layer") := by
  simp [evalU64, mgFullAttnIndex, u64MaxNat]

theorem ir_mg_splitkv_splits_bounded_1236 (env : Env) :
    let v := evalU64 env (match irMgSplitKvSplits1236Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    mgMinSplitKvSplits1236 ≤ v ∧ v ≤ mgMaxSplitKvSplits1236 := by
  simp only [irMgSplitKvSplits1236Fn, evalU64, evalBool, Env.bindU64,
    mgMinSplitKvSplits1236, mgMaxSplitKvSplits1236, mgLongCtxSplitKvMin1236, u64MaxNat]
  simp only [Nat.min_def, Nat.max_def]
  repeat (split <;> try omega)

theorem ir_mg_batch_max_slots_bounded_1236 (env : Env) :
    let v := evalU64 env (.min (.max (.var "n") (.lit 1)) (.lit mgMaxSlots1236))
    1 ≤ v ∧ v ≤ mgMaxSlots1236 := by
  simp only [evalU64, mgMaxSlots1236, u64MaxNat, Nat.min_def, Nat.max_def]
  repeat (split <;> try omega)

theorem ir_mg_channel_next_state_valid_1236 (env : Env)
    (hCur : env.u64Val "cur_state" ≤ mgChVisible1236) :
    evalU64 env (match irMgChannelNextState1236Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ mgChVisible1236 := by
  simp [irMgChannelNextState1236Fn, evalU64, evalBool,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236, u64MaxNat] at hCur ⊢
  repeat (split <;> try omega)

theorem ir_mg_channel_message_transitions_1236 (env : Env)
    (hTok : env.u64Val "tok" = mgTokMessage1236) :
    evalU64 env (match irMgChannelNextState1236Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) =
    (if env.boolVal "is_to_self" then mgChReasoning1236 else mgChVisible1236) := by
  simp only [irMgChannelNextState1236Fn, evalU64, evalBool, hTok,
    mgTokMessage1236, mgTokStart1236, mgTokEom1236,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236, u64MaxNat]
  simp

theorem ir_mg_channel_reset_transitions_1236 (env : Env)
    (hTok : env.u64Val "tok" = mgTokStart1236 ∨ env.u64Val "tok" = mgTokEom1236) :
    evalU64 env (match irMgChannelNextState1236Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) = mgChHeader1236 := by
  simp only [irMgChannelNextState1236Fn, evalU64, evalBool,
    mgTokStart1236, mgTokEom1236, mgChHeader1236, u64MaxNat] at hTok ⊢
  rcases hTok with h | h <;> simp [h]

theorem ir_mg_reasoning_strength_valid_1236 (env : Env) :
    let s := evalU64 env (match irMgReasoningStrength1236Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    s = mgEffortNoneLow1236 ∨ s = mgEffortMedium1236 ∨
    s = mgEffortHigh1236 ∨ s = mgEffortXHigh1236 := by
  simp [irMgReasoningStrength1236Fn, evalU64, evalBool,
    mgEffortNoneLow1236, mgEffortMedium1236, mgEffortHigh1236, mgEffortXHigh1236, u64MaxNat]
  by_cases h0 : env.u64Val "effort_code" = 0
  · simp [h0]
  · by_cases h1 : env.u64Val "effort_code" = 1
    · simp [h1]
    · by_cases h2 : env.u64Val "effort_code" = 2
      · simp [h2]
      · simp [h0, h1, h2]

theorem ir_mg_df2_target_layers_in_bounds_1236 (env : Env)
    (h : evalBool env (match irMgIsDf2TargetLayer1236Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    env.u64Val "layer" < mgNumLayers := by
  simp only [irMgIsDf2TargetLayer1236Fn, evalBool, evalU64, mgNumLayers, u64MaxNat] at h ⊢
  simp only [Bool.or_eq_true] at h
  rcases h with h | h | h | h | h <;> (simp at h; omega)

theorem ir_mg_prompt_exceeds_ctx_guard_1236 (env : Env)
    (hOk : evalBool env (match irMgPromptExceedsCtx1236Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false)
    (hNoOv : env.u64Val "ids_len" + mgReserveTailTokens1236 ≤ u64MaxNat) :
    env.u64Val "ids_len" + mgReserveTailTokens1236 < env.u64Val "max_ctx" := by
  simp [irMgPromptExceedsCtx1236Fn, evalBool, evalU64, satAdd64,
    mgReserveTailTokens1236, u64MaxNat] at hOk hNoOv ⊢
  simp only [Nat.min_def] at hOk
  split at hOk <;> omega

theorem ir_mg_df2_prefill_skip_end_zero_cap_1236 (env : Env)
    (hZero : env.u64Val "chunk_cap" = 0) :
    evalU64 env (match irMgDf2PrefillSkipEnd1236Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) = 0 := by
  simp [irMgDf2PrefillSkipEnd1236Fn, evalU64, evalBool, hZero, u64MaxNat]

theorem ir_mg_df2_ring_slot_lt_cap_1236 (env : Env) :
    evalU64 env (.mod (.var "pos") (.lit mgSwaRingCap)) < mgSwaRingCap := by
  simp only [evalU64, mgSwaRingCap, u64MaxNat]
  exact Nat.mod_lt _ (by decide)

theorem ir_mg_channel_with_bare_valid_1261 (env : Env)
    (hCur : env.u64Val "cur_state" ≤ mgChVisible1236) :
    evalU64 env (match irMgChannelNextStateWithBare1261Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ mgChVisible1236 := by
  simp [irMgChannelNextStateWithBare1261Fn, evalU64, evalBool,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236, u64MaxNat] at hCur ⊢
  repeat (split <;> try omega)

theorem ir_mg_bare_to_self_never_leaks_visible_1261 (env : Env)
    (hTok : env.u64Val "tok" = mgTokMessage1236)
    (hSelf : (env.u64Val "cur_state" = mgChHeader1236 ∧ env.boolVal "header_is_self" = true) ∨
             (env.u64Val "cur_state" ≠ mgChHeader1236 ∧
              env.boolVal "bare_matched" = true ∧ env.boolVal "bare_is_self" = true)) :
    let next := evalU64 env (match irMgChannelNextStateWithBare1261Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    next = mgChReasoning1236 ∧ next ≠ mgChVisible1236 := by
  simp only [irMgChannelNextStateWithBare1261Fn, evalU64, evalBool, hTok,
    mgTokMessage1236, mgTokStart1236, mgTokEom1236,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236, u64MaxNat] at hSelf ⊢
  rcases hSelf with ⟨hHdr, hHS⟩ | ⟨hNotHdr, hBM, hBS⟩
  · simp [hHdr, hHS]
  · simp [hNotHdr, hBM, hBS]

theorem ir_mg_bare_to_user_transitions_visible_1261 (env : Env)
    (hTok : env.u64Val "tok" = mgTokMessage1236)
    (hNotHdr : env.u64Val "cur_state" ≠ mgChHeader1236)
    (hBM : env.boolVal "bare_matched" = true)
    (hNotSelf : env.boolVal "bare_is_self" = false) :
    evalU64 env (match irMgChannelNextStateWithBare1261Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) = mgChVisible1236 := by
  simp only [mgChHeader1236] at hNotHdr
  simp [irMgChannelNextStateWithBare1261Fn, evalU64, evalBool, hTok, hNotHdr, hBM, hNotSelf,
    mgTokMessage1236, mgTokStart1236, mgTokEom1236,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236, u64MaxNat]

theorem ir_mg_stray_message_preserves_reasoning_1261 (env : Env)
    (hTok : env.u64Val "tok" = mgTokMessage1236)
    (hCur : env.u64Val "cur_state" = mgChReasoning1236)
    (hNoBare : env.boolVal "bare_matched" = false) :
    evalU64 env (match irMgChannelNextStateWithBare1261Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) = mgChReasoning1236 := by
  simp [irMgChannelNextStateWithBare1261Fn, evalU64, evalBool, hTok, hCur, hNoBare,
    mgTokMessage1236, mgTokStart1236, mgTokEom1236,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236, u64MaxNat]

theorem ir_mg_atem_tool_choice_none_blocks_tools_1310 (env : Env)
    (hNone : env.boolVal "is_tool_choice_none" = true) :
    evalBool env (match irMgAtemToolChoiceAllowsTools1310Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp [irMgAtemToolChoiceAllowsTools1310Fn, evalBool, hNone]

theorem ir_mg_atem_double_name_split_midpoint_1310 (env : Env)
    (hPos : 0 < evalU64 env (match irMgAtemDoubleNameSplitIdx1310Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)) :
    let idx := evalU64 env (match irMgAtemDoubleNameSplitIdx1310Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    2 * idx + 1 = env.u64Val "name_len" := by
  simp [irMgAtemDoubleNameSplitIdx1310Fn, evalU64, evalBool, u64MaxNat] at hPos ⊢
  split at hPos
  · rename_i hCond
    simp [hCond]
    omega
  · simp at hPos

theorem ir_mg_atem_exact_match_priority_1310 (env : Env)
    (hExact : env.boolVal "has_exact_match" = true) :
    evalU64 env (match irMgAtemMatchMode1310Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) = 1 := by
  simp [irMgAtemMatchMode1310Fn, evalU64, evalBool, hExact, u64MaxNat]

theorem ir_mg_atem_fence_or_inactive_never_extracts_1310 (env : Env)
    (hBlock : env.boolVal "inside_fence" = true ∨ env.boolVal "tools_active" = false) :
    evalBool env (match irMgAtemShouldExtract1310Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  rcases hBlock with hF | hI
  · simp [irMgAtemShouldExtract1310Fn, evalBool, hF]
  · simp [irMgAtemShouldExtract1310Fn, evalBool, hI]

theorem ir_mg_greedy_wide_verify_non_greedy_capped_1311 (env : Env)
    (hGuard : env.boolVal "is_greedy" = false ∨ env.boolVal "has_grammar_conflict" = true) :
    evalU64 env (match irMgGreedyWideVerifyCap1311Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ 16 := by
  simp only [irMgGreedyWideVerifyCap1311Fn, evalU64, evalBool, u64MaxNat]
  rcases hGuard with hG | hC
  · simp only [hG, Bool.false_and, Bool.false_eq_true, ite_false]
    exact Nat.le_trans (Nat.min_le_left _ _) (by decide)
  · simp only [hC, Bool.not_true, Bool.and_false, Bool.false_eq_true, ite_false]
    exact Nat.le_trans (Nat.min_le_left _ _) (by decide)

theorem ir_mg_greedy_wide_verify_within_bounds_1311 (env : Env) :
    let cap := evalU64 env (match irMgGreedyWideVerifyCap1311Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    cap ≤ mgWideVerifyMaxB1311 ∧
    cap ≤ env.u64Val "rem_new" ∧
    cap ≤ env.u64Val "rem_ctx" ∧
    cap ≤ env.u64Val "rem_full_ctx" := by
  simp only [irMgGreedyWideVerifyCap1311Fn, evalU64, evalBool, mgWideVerifyMaxB1311, u64MaxNat]
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine Nat.le_trans (Nat.min_le_left _ _) ?_
    by_cases h : (env.boolVal "is_greedy" && !env.boolVal "has_grammar_conflict") = true
    · simp only [h, ite_true]
      exact Nat.le_trans (Nat.min_le_right _ _) (by decide)
    · simp only [h, Bool.false_eq_true, ite_false]
      decide
  · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)
  · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _))
  · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _))

theorem ir_mg_wide_verify_bucket_width_range_1311 (env : Env) :
    let w := evalU64 env (match irMgWideVerifyBucketWidth1311Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    2 ≤ w ∧ w ≤ mgWideVerifyMaxB1311 := by
  simp only [irMgWideVerifyBucketWidth1311Fn, evalU64, evalBool, mgWideVerifyMaxB1311, u64MaxNat]
  by_cases h0 : env.u64Val "bucket_idx" = 0
  · simp [h0]
  · by_cases h1 : env.u64Val "bucket_idx" = 1
    · simp [h1]
    · by_cases h2 : env.u64Val "bucket_idx" = 2
      · simp [h2]
      · by_cases h3 : env.u64Val "bucket_idx" = 3
        · simp [h3]
        · by_cases h4 : env.u64Val "bucket_idx" = 4
          · simp [h4]
          · simp [h0, h1, h2, h3, h4]

theorem ir_mg_skip_df2_requires_series_and_headroom_1311 (env : Env)
    (hSkip : evalBool env (match irMgShouldSkipNextDf2Draft1311Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    8 ≤ env.u64Val "next_series_len" ∧
    16 ≤ env.u64Val "rem_ctx" ∧
    16 ≤ env.u64Val "rem_full_ctx" := by
  simp [irMgShouldSkipNextDf2Draft1311Fn, evalBool, evalU64, u64MaxNat] at hSkip
  rcases hSkip with ⟨h1, h2, h3⟩ | ⟨_, _, h1, h2, h3⟩ <;> omega

theorem ir_mg_skip_df2_false_on_short_partial_1311 (env : Env)
    (hShort : env.u64Val "next_series_len" < 15)
    (hNoFull : env.boolVal "used_pattern_series" = false ∨ env.boolVal "full_series_accepted" = false) :
    evalBool env (match irMgShouldSkipNextDf2Draft1311Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irMgShouldSkipNextDf2Draft1311Fn, evalBool, evalU64, u64MaxNat]
  have hNot15 : ¬ (15 ≤ env.u64Val "next_series_len") := by omega
  rcases hNoFull with hU | hF
  · simp [hNot15, hU]
  · simp [hNot15, hF]

/-- `#1328`: whenever `mlp_gu_bf16` aliasing is selected (`tile > 16`), both the FP32 logits
    output (`tile * V * 4`) and fused argmax partial scratch (`tile * 198 * 8`) strictly fit
    within their pre-allocated GPU buffers (`+0 B` extra VRAM), and `cuBLASLt` + toggle are active. -/
theorem ir_mg_wide_lm_head_tile_capacity_safe_1328 (env : Env)
    (hWide : 16 < evalU64 env (match irMgWideLmHeadTileRows1328Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)) :
    let tile := evalU64 env (match irMgWideLmHeadTileRows1328Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    (tile = 32 ∨ tile = 64) ∧
    tile * mgWideLmHeadRowBytes1328 ≤ env.u64Val "mlp_gu_bytes" ∧
    tile * mgArgmaxScratchRowBytes1328 ≤ env.u64Val "splitkv_m_bytes" ∧
    tile ≤ env.u64Val "verify_k" ∧
    env.boolVal "lt_eligible" = true ∧
    env.boolVal "allow_wide" = true := by
  simp only [irMgWideLmHeadTileRows1328Fn, evalU64, evalBool,
    mgWideLmHeadBytes64_1328, mgWideLmHeadBytes32_1328, mgWideLmHeadRowBytes1328,
    mgArgmaxScratchBytes64_1328, mgArgmaxScratchBytes32_1328, mgArgmaxScratchRowBytes1328,
    u64MaxNat] at hWide ⊢
  have h16 : Nat.min 18446744073709551615 16 = 16 := by decide
  have h32m : Nat.min 18446744073709551615 32 = 32 := by decide
  have h64m : Nat.min 18446744073709551615 64 = 64 := by decide
  have hb32 : Nat.min 18446744073709551615 (32 * (202048 * 4)) = 32 * (202048 * 4) := by decide
  have hb64 : Nat.min 18446744073709551615 (64 * (202048 * 4)) = 64 * (202048 * 4) := by decide
  have hs32 : Nat.min 18446744073709551615 (32 * (198 * 8)) = 32 * (198 * 8) := by decide
  have hs64 : Nat.min 18446744073709551615 (64 * (198 * 8)) = 64 * (198 * 8) := by decide
  simp only [h16, h32m, h64m, hb32, hb64, hs32, hs64] at hWide ⊢
  by_cases h64 : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
      (decide (64 ≤ env.u64Val "verify_k") &&
        (decide (64 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
         decide (64 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = true
  · simp only [h64, ite_true]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h64
    rcases h64 with ⟨hAllow, hLt, hVk, hGu, hSk⟩
    exact ⟨Or.inr trivial, hGu, hSk, hVk, hLt, hAllow⟩
  · have h64f : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
        (decide (64 ≤ env.u64Val "verify_k") &&
          (decide (64 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
           decide (64 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = false :=
      Bool.eq_false_iff.mpr h64
    simp only [h64f, Bool.false_eq_true, ite_false] at hWide ⊢
    by_cases h32 : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
        (decide (32 ≤ env.u64Val "verify_k") &&
          (decide (32 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
           decide (32 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = true
    · simp only [h32, ite_true]
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h32
      rcases h32 with ⟨hAllow, hLt, hVk, hGu, hSk⟩
      exact ⟨Or.inl trivial, hGu, hSk, hVk, hLt, hAllow⟩
    · have h32f : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
          (decide (32 ≤ env.u64Val "verify_k") &&
            (decide (32 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
             decide (32 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = false :=
        Bool.eq_false_iff.mpr h32
      simp only [h32f, Bool.false_eq_true, ite_false] at hWide
      have hLe : Nat.min (env.u64Val "verify_k") 16 ≤ 16 := Nat.min_le_right _ _
      omega

/-- `#1328`: for any non-empty verify window (`0 < verify_k`), the selected tile width makes strict
    positive progress (`0 < tile ≤ verify_k`) and never exceeds `64`, guaranteeing termination and
    unique coverage of every row `0 ≤ r < verify_k`. -/
theorem ir_mg_wide_lm_head_tile_progress_and_bound_1328 (env : Env)
    (hPos : 0 < env.u64Val "verify_k") :
    let tile := evalU64 env (match irMgWideLmHeadTileRows1328Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    0 < tile ∧ tile ≤ env.u64Val "verify_k" ∧ tile ≤ mgWideVerifyMaxB1311 := by
  simp only [irMgWideLmHeadTileRows1328Fn, evalU64, evalBool, mgWideVerifyMaxB1311,
    mgWideLmHeadBytes64_1328, mgWideLmHeadBytes32_1328, mgWideLmHeadRowBytes1328,
    mgArgmaxScratchBytes64_1328, mgArgmaxScratchBytes32_1328, mgArgmaxScratchRowBytes1328,
    u64MaxNat]
  have h16 : Nat.min 18446744073709551615 16 = 16 := by decide
  have h32m : Nat.min 18446744073709551615 32 = 32 := by decide
  have h64m : Nat.min 18446744073709551615 64 = 64 := by decide
  have hb32 : Nat.min 18446744073709551615 (32 * (202048 * 4)) = 32 * (202048 * 4) := by decide
  have hb64 : Nat.min 18446744073709551615 (64 * (202048 * 4)) = 64 * (202048 * 4) := by decide
  have hs32 : Nat.min 18446744073709551615 (32 * (198 * 8)) = 32 * (198 * 8) := by decide
  have hs64 : Nat.min 18446744073709551615 (64 * (198 * 8)) = 64 * (198 * 8) := by decide
  simp only [h16, h32m, h64m, hb32, hb64, hs32, hs64]
  by_cases h64 : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
      (decide (64 ≤ env.u64Val "verify_k") &&
        (decide (64 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
         decide (64 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = true
  · simp only [h64, ite_true]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h64
    omega
  · have h64f : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
        (decide (64 ≤ env.u64Val "verify_k") &&
          (decide (64 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
           decide (64 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = false :=
      Bool.eq_false_iff.mpr h64
    simp only [h64f, Bool.false_eq_true, ite_false]
    by_cases h32 : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
        (decide (32 ≤ env.u64Val "verify_k") &&
          (decide (32 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
           decide (32 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = true
    · simp only [h32, ite_true]
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h32
      omega
    · have h32f : (env.boolVal "allow_wide" && (env.boolVal "lt_eligible" &&
          (decide (32 ≤ env.u64Val "verify_k") &&
            (decide (32 * (202048 * 4) ≤ env.u64Val "mlp_gu_bytes") &&
             decide (32 * (198 * 8) ≤ env.u64Val "splitkv_m_bytes"))))) = false :=
        Bool.eq_false_iff.mpr h32
      simp only [h32f, Bool.false_eq_true, ite_false, Nat.min_def]
      split <;> omega

/-- `#1328`: disabling the toggle or running on a non-cuBLASLt path strictly falls back to
    `min(verify_k, 16)` on the existing `verify_logits` buffer (`uses_mlp_gu = false`). -/
theorem ir_mg_wide_lm_head_fallback_16_1328 (env : Env)
    (hOff : env.boolVal "allow_wide" = false ∨ env.boolVal "lt_eligible" = false) :
    let tile := evalU64 env (match irMgWideLmHeadTileRows1328Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    tile = Nat.min (env.u64Val "verify_k") 16 ∧
    evalBool (env.bindU64 "tile_rows" tile) (match irMgWideLmHeadUsesMlpGu1328Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = false := by
  simp only [irMgWideLmHeadTileRows1328Fn, irMgWideLmHeadUsesMlpGu1328Fn,
    evalU64, evalBool, Env.bindU64, u64MaxNat]
  have h16 : Nat.min 18446744073709551615 16 = 16 := by decide
  have hName : ("tile_rows" == "tile_rows") = true := by decide
  simp only [h16, hName, ite_true]
  rcases hOff with hA | hL
  · simp only [hA, Bool.false_and, Bool.false_eq_true, ite_false]
    refine ⟨trivial, ?_⟩
    have hLe : Nat.min (env.u64Val "verify_k") 16 ≤ 16 := Nat.min_le_right _ _
    simp only [decide_eq_false_iff_not]
    omega
  · simp only [hL, Bool.false_and, Bool.and_false, Bool.false_eq_true, ite_false]
    refine ⟨trivial, ?_⟩
    have hLe : Nat.min (env.u64Val "verify_k") 16 ≤ 16 := Nat.min_le_right _ _
    simp only [decide_eq_false_iff_not]
    omega

/-- `#1328`: exact capacity-tier verification across `chunk_cap ∈ {320, 512, 640, 704, 2048}`
    (`mlp_gu_bf16 = chunk_cap × 39,936 × 2 B`, `splitkv_m = 131,072 B`, `verify_k = 64`). -/
theorem ir_mg_wide_lm_head_chunk_cap_tiers_1328 :
    let evalTier (cc : Nat) : Nat :=
      let e : Env :=
        { u64Val := fun
            | "verify_k" => 64
            | "mlp_gu_bytes" => cc * 39936 * 2
            | "splitkv_m_bytes" => 131072
            | _ => 0
          boolVal := fun _ => true }
      evalU64 e (match irMgWideLmHeadTileRows1328Fn.body with
        | .retU64 expr => expr | .retBool _ => .lit 0)
    evalTier 320 = 16 ∧ evalTier 384 = 32 ∧ evalTier 512 = 32 ∧
    evalTier 640 = 32 ∧ evalTier 704 = 64 ∧ evalTier 2048 = 64 := by
  decide

/-- `#1328`: exact unique-row partition theorem — stepping by `tile ∈ {16, 32, 64}` across
    `verify_k = 64` assigns every row `r < 64` to a unique `(chunkIdx, localRow)` pair with
    projection counts `4` (`tile=16`), `2` (`tile=32`), and `1` (`tile=64`). -/
theorem mg_wide_lm_head_unique_row_cover_1328 (tile r : Nat)
    (hTile : tile = 16 ∨ tile = 32 ∨ tile = 64) (hr : r < 64) :
    let chunkIdx := r / tile
    let localRow := r % tile
    chunkIdx * tile + localRow = r ∧
    localRow < tile ∧
    chunkIdx < 64 / tile := by
  rcases hTile with rfl | rfl | rfl <;> omega

/-- `#1342`: Zero-OOB / `+0 B` VRAM theorem — for every input batch `b` and `base_splits`,
    `mg_solo_splitkv_splits_1342_ir * b ≤ 1024 = MG_MAX_SPLITKV_SPLITS * DF2_BLOCK`,
    so `splitkv_{o,m,l}` is never overrun across `B ∈ {1, 2, 4, 8, 16, 32, 64}`. -/
theorem mg_solo_splitkv_splits_1342_zero_oob (b baseSplits : Nat)
    (isFull isDecodeGraph allowWide : Bool) :
    let env : Env :=
      { u64Val := fun
          | "b" => b
          | "base_splits" => baseSplits
          | _ => 0
        boolVal := fun
          | "is_full" => isFull
          | "is_decode_graph" => isDecodeGraph
          | "allow_wide" => allowWide
          | _ => false }
    let splits := evalU64 env (match irMgSoloSplitKvSplits1342Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    splits * b ≤ mgSoloSplitKvCapRows1342 := by
  simp only [irMgSoloSplitKvSplits1342Fn, evalU64, evalBool, mgSoloSplitKvCapRows1342]
  have h1024 : Nat.min u64MaxNat 1024 = 1024 := by decide
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  simp only [h1024, h0]
  split
  · by_cases hb : b = 0
    · simp [hb]
    · simp only [beq_iff_eq, hb, ↓reduceIte]
      exact Nat.le_trans
        (Nat.mul_le_mul_right b (Nat.min_le_right _ _))
        (Nat.div_mul_le_self 1024 b)
  · simp

/-- `#1342`: Exact tier verification on `RTX PRO 5000` (`base=55`) and `RTX PRO 4500` (`base=41`):
    - `B=1` SWA -> `16` splits (`allow_wide=true`), `0` (`allow_wide=false` legacy fallback)
    - `B=32` decode graph Global -> `32` splits (`256` CTAs), `0` (`allow_wide=false`)
    - `B=64` decode graph Global -> `16` splits (`256` CTAs), `0` (`is_decode_graph=false` prefill!) -/
theorem mg_solo_splitkv_splits_1342_wide_tiers :
    let eval (b base : Nat) (isFull isDec allow : Bool) : Nat :=
      let env : Env :=
        { u64Val := fun | "b" => b | "base_splits" => base | _ => 0
          boolVal := fun
            | "is_full" => isFull
            | "is_decode_graph" => isDec
            | "allow_wide" => allow
            | _ => false }
      evalU64 env (match irMgSoloSplitKvSplits1342Fn.body with
        | .retU64 e => e | .retBool _ => .lit 0)
    eval 1  55 false true  true  = 16 ∧
    eval 1  55 false true  false = 0  ∧
    eval 1  55 true  true  true  = 55 ∧
    eval 16 55 true  true  true  = 55 ∧
    eval 32 55 true  true  true  = 32 ∧
    eval 32 55 true  true  false = 0  ∧
    eval 64 55 true  true  true  = 16 ∧
    eval 64 55 true  false true  = 0  ∧
    eval 32 41 true  true  true  = 32 ∧
    eval 64 41 true  true  true  = 16 := by
  decide

end LeanSonic.Proofs.MuseGlimmerSsot1236
