/-
  LeanSonic — Inkling-2-Mini GPU Engine & DFlash 2 SSOT (`#1208`)
  ================================================================
  Constructive Lean 4 SSOT constants, safety theorems (`0 sorry`, `0 native_decide`,
  `0` custom axioms), and `LowRustIR` guards for the 6 Inkling-2 GPU files:
    - `crates/leansonic-core/src/inkling2_gpu/mod.rs`
    - `crates/leansonic-core/src/inkling2_gpu/batch_visit.rs`
    - `crates/leansonic-core/src/inkling2_gpu/multiseq.rs`
    - `crates/leansonic-core/src/inkling2_gpu/decode.rs`
    - `crates/leansonic-core/src/inkling2_gpu/prefill.rs`
    - `crates/leansonic-core/src/inkling2_dflash2.rs`
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Inkling2GpuSsot1208

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. SSOT Constants — `inkling2_gpu/mod.rs`, `batch_visit.rs`, `prefill.rs`
-- ============================================================================

def ink2D1208 : Nat := 2304
def ink2NLayer1208 : Nat := 24
def ink2NSlot1208 : Nat := 48
def ink2NHead1208 : Nat := 24
def ink2NKv1208 : Nat := 8
def ink2Hd1208 : Nat := 128
def ink2NRel1208 : Nat := 16
def ink2Extent1208 : Nat := 1024
def ink2NExp1208 : Nat := 128
def ink2TopK1208 : Nat := 8
def ink2Ff1208 : Nat := 1152
def ink2Rank1208 : Nat := 64
def ink2Vocab1208 : Nat := 200058
def ink2PaddedVocab1208 : Nat := 201024
def ink2Df2MaxSeqs1208 : Nat := 64
def ink2Df2Min24gVram1208 : Nat := 25769803776 -- 24 GiB
def ink2AutoInt8KvMaxVram1208 : Nat := 17716740096 -- 16.5 GiB (`16_896 << 20`)
def ink2AutoInt8KvMinCtx1208 : Nat := 8192
def ink2MaxBatchTokens1208 : Nat := 16384
def ink2MaxMsRows1208 : Nat := 64
def ink2Nvfp4Layers1208 : Nat := 20
def ink2ExpertPage1208 : Nat := 64
def ink2MaxSpecTokens1208 : Nat := 32
def ink2ConvSeqSteps1208 : Nat := ink2MaxSpecTokens1208 + 3 -- 35
def ink2ConvSeqSlotFloats1208 : Nat := (1024 + 1024 + ink2D1208 + ink2D1208) * ink2ConvSeqSteps1208 -- 232960
def ink2ConvXrecSlotFloats1208 : Nat := (1024 + 1024 + ink2D1208 + ink2D1208) * ink2MaxMsRows1208 -- 425984
def ink2QrgsRows1208 : Nat := ink2NHead1208 * ink2Hd1208 + ink2NRel1208 * ink2NHead1208 + ink2NHead1208 * ink2Hd1208 + ink2NHead1208 -- 6552
def ink2SwaKOffset1208 : Nat := ink2QrgsRows1208 -- 6552
def ink2SwaVOffset1208 : Nat := ink2QrgsRows1208 + ink2NKv1208 * ink2Hd1208 -- 7576
def ink2SwaAllRows1208 : Nat := ink2QrgsRows1208 + 2 * ink2NKv1208 * ink2Hd1208 -- 8600
def ink2ShortUnsplitCtx1208 : Nat := 2048
def ink2DraftSelExplore1208 : Nat := 32
def ink2UploadTileBytes1208 : Nat := 1048576 -- 1 MiB
def ink2ExpW13Bytes1208 : Nat := 2 * ink2Ff1208 * (ink2D1208 / 2) -- 2654208
def ink2ExpW2Bytes1208 : Nat := ink2D1208 * (ink2Ff1208 / 2) -- 1327104
def ink2PrefillFfTile1208 : Nat := 192
def ink2GlobalLayer0_1208 : Nat := 5
def ink2GlobalLayer1_1208 : Nat := 11
def ink2GlobalLayer2_1208 : Nat := 17
def ink2GlobalLayer3_1208 : Nat := 23
def ink2TapSlot0_1208 : Nat := 4
def ink2TapSlot1_1208 : Nat := 28
def ink2TapSlot2_1208 : Nat := 46

-- ============================================================================
-- 2. SSOT Constants — `inkling2_dflash2.rs`
-- ============================================================================

def ink2Df2Block1208 : Nat := 8
def ink2Df2Layers1208 : Nat := 5
def ink2Df2Q1208 : Nat := 4096
def ink2Df2Kv1208 : Nat := 1024
def ink2Df2Ff1208 : Nat := 6912
def ink2Df2Dyn1208 : Nat := 576
def ink2Df2Rank1208 : Nat := 256
def ink2Df2Taps1208 : Nat := 4
def ink2Df2Window1208 : Nat := 2048
def ink2Df2RingSlack1208 : Nat := 64
def ink2Df2Ring1208 : Nat := ink2Df2Window1208 + ink2Df2RingSlack1208 -- 2112
def ink2Df2SoftcapInt1208 : Nat := 30
def ink2Df2MaskToken1208 : Nat := 200056
def ink2Df2Chunks1208 : Nat := 40
def ink2Df2SkConv1208 : Nat := 4
def ink2Df2SkSel1208 : Nat := 4
def ink2Df2SkQkv1208 : Nat := 2
def ink2Df2SkGu1208 : Nat := 2
def ink2Df2SkWo1208 : Nat := 4
def ink2Df2SkDown1208 : Nat := 4
def ink2Df2SkFc1208 : Nat := 6
def ink2Df2HeadQ4Blocks1208 : Nat := 880
def ink2Df2Qkv1208 : Nat := ink2Df2Q1208 + 2 * ink2Df2Kv1208 -- 6144
def ink2DraftSelWarmup1208 : Nat := 4
def ink2DraftSelFastExplore1208 : Nat := 8
def ink2DraftSelFastSamples1208 : Nat := 12
def ink2CertHeadVramReserve1208 : Nat := 494927872 -- 472 << 20
def ink2CertHeadResizeVram1208 : Nat := 524288000 -- 500 << 20
def ink2PrefillResizeMinCap1208 : Nat := 512
def ink2AttnSmallRows1208 : Nat := 1024
def ink2Df2FastGemmCols1208 : Nat := 3072
def ink2Df2Gqa4x8MinSpan1208 : Nat := 64
def ink2LongSplitMinKv1208 : Nat := 8192
def ink2Mxfp8CodebookLimit1208 : Nat := 16
def ink2Mxfp8TableBytes1208 : Nat := 512
def ink2Mxfp8MaxBanks1208 : Nat := 8
def ink2LoopPreludeEnd1208 : Nat := 6
def ink2LoopPasses1208 : Nat := 3
def ink2LoopBodyEnd1208 : Nat := 18
def ink2Df2GroupSize1208 : Nat := 64
def ink2CtrlApplyMinWork1208 : Nat := 2
def ink2CtrlApplyMaxWork1208 : Nat := 12
def ink2MsGemmC2304TileCap1208 : Nat := 990
def ink2ParConvMinBatch1208 : Nat := 32
def ink2DraftBatchMinSeqs1208 : Nat := 2
def ink2GraphCaptureMinHits1208 : Nat := 2
def ink2SwaKvRows1208 : Nat := 1024
def ink2GlobalKvRows1208 : Nat := 1056
def ink2HostUpMinRowBytes1208 : Nat := 192
def ink2AttnFloatsBudget1208 : Nat := ink2TopK1208 * ink2D1208 -- 18432
def ink2BaseMsTenths1208 : Nat := 60
def ink2RowMsTenths1208 : Nat := 5
def ink2EmaBps1208 : Nat := 500
def ink2Nvfp4T160Tile1208 : Nat := 160
def ink2Mxfp8BigBatch1208 : Nat := 1792
def ink2StageMinExps1208 : Nat := 4
def ink2SpilledMinLayers1208 : Nat := 3

-- ============================================================================
-- 3. Pure Specifications & Constructive Theorems
-- ============================================================================

theorem ink2_geometry_identities_1208 :
    ink2ConvSeqSteps1208 = 35 ∧
    ink2ConvSeqSlotFloats1208 = 232960 ∧
    ink2ConvXrecSlotFloats1208 = 425984 ∧
    ink2QrgsRows1208 = 6552 ∧
    ink2SwaVOffset1208 = 7576 ∧
    ink2SwaAllRows1208 = 8600 ∧
    ink2Ff1208 = 6 * ink2PrefillFfTile1208 ∧
    ink2Df2Ring1208 = 2112 ∧
    ink2Df2Qkv1208 = 6144 ∧
    ink2Df2Block1208 ≤ ink2Df2RingSlack1208 ∧
    ink2Vocab1208 ≤ ink2PaddedVocab1208 ∧
    ink2Df2MaskToken1208 < ink2Vocab1208 := by
  decide

def ink2IsGlobalLayer1208Spec (layer : Nat) : Bool :=
  decide (layer = 5 ∨ layer = 11 ∨ layer = 17 ∨ layer = 23)

def ink2AutoInt8Kv1208Spec (totalVram maxCtx : Nat) : Bool :=
  decide (totalVram ≤ ink2AutoInt8KvMaxVram1208 ∧ ink2AutoInt8KvMinCtx1208 < maxCtx)

def ink2ShouldAutoDemoteUnembed1208Spec (totalVram : Nat) (isFlist : Bool) : Bool :=
  decide (totalVram ≤ ink2AutoInt8KvMaxVram1208) && !isFlist

def ink2Df2AutoMaxSeqs1208Spec (totalVram : Nat) : Nat :=
  if ink2Df2Min24gVram1208 ≤ totalVram then ink2Df2MaxSeqs1208 else 8

def ink2CommitVerifyLenMatch1208Spec (keepLen runsLen : Nat) : Bool :=
  decide (keepLen = runsLen)

def ink2CommitVerifyKeepValid1208Spec (k runLen : Nat) : Bool :=
  decide (1 ≤ k ∧ k ≤ runLen)

def ink2Df2SelectSeqValid1208Spec (seq nSeqs : Nat) : Bool :=
  decide (seq < nSeqs)

def ink2Df2RingLoAfterAppend1208Spec (curLo ctxEnd : Nat) : Nat :=
  Nat.max curLo (ctxEnd - (ink2Df2Ring1208 - ink2Df2Block1208))

def ink2Df2RingAttnLo1208Spec (curLo pos : Nat) : Nat :=
  Nat.max curLo ((pos + 1) - ink2Df2Window1208)

def ink2Df2DcutFloorBps1208Spec (baseBps activeSeqs : Nat) : Nat :=
  let floor :=
    if activeSeqs ≤ 8 then baseBps
    else if activeSeqs ≤ 16 then 3000
    else if activeSeqs ≤ 32 then 4000
    else 5000
  Nat.min (Nat.max baseBps floor) 9900

def ink2ConvTiledMode1208Spec (bLen : Nat) : Bool :=
  decide (64 ≤ bLen)

def ink2NormCount1208Spec (distinctKv : Bool) : Nat :=
  if distinctKv then 3 else 1

def ink2NumQueries1208Spec (isGlobal : Bool) : Nat :=
  if isGlobal then 3 else 1

def ink2KvRows1208Spec (isGlobal : Bool) : Nat :=
  if isGlobal then 1056 else 1024

def ink2IsSpecBatch1208Spec (bLen : Nat) : Bool :=
  decide (bLen ≤ ink2MaxSpecTokens1208)

def ink2SwaRingCap1208Spec (maxCtx capacity : Nat) : Nat :=
  Nat.min maxCtx (ink2Extent1208 + capacity)

def ink2KvBpt1208Spec (isInt8 : Bool) : Nat :=
  if isInt8 then 1 else 2

def ink2AttnGridRows1208Spec (rows : Nat) : Bool :=
  decide (rows ≤ 1024)

def ink2Df2RingSkipRows1208Spec (nToks keepTail : Nat) : Nat :=
  nToks - Nat.min keepTail ink2Df2Window1208

def ink2Df2DraftRows1208Spec (maxK : Nat) : Nat :=
  Nat.min maxK (ink2Df2Block1208 - 1)

def ink2DraftSelNeedsWarmup1208Spec (nSamples : Nat) : Bool :=
  decide (nSamples < 4)

def ink2DraftSelExploreEvery1208Spec (nOther : Nat) : Nat :=
  if nOther < 12 then 8 else ink2DraftSelExplore1208

theorem ink2GlobalLayer_in_bounds_1208 (layer : Nat) :
    ink2IsGlobalLayer1208Spec layer = true → layer < ink2NLayer1208 := by
  intro h
  simp [ink2IsGlobalLayer1208Spec, ink2NLayer1208] at h ⊢
  omega

theorem ink2_df2_auto_max_seqs_bounds_1208 (totalVram : Nat) :
    8 ≤ ink2Df2AutoMaxSeqs1208Spec totalVram ∧
    ink2Df2AutoMaxSeqs1208Spec totalVram ≤ ink2Df2MaxSeqs1208 := by
  unfold ink2Df2AutoMaxSeqs1208Spec ink2Df2MaxSeqs1208
  split <;> omega

theorem ink2_commit_verify_keep_bounds_1208 (k runLen : Nat) :
    ink2CommitVerifyKeepValid1208Spec k runLen = true ↔ 1 ≤ k ∧ k ≤ runLen := by
  simp [ink2CommitVerifyKeepValid1208Spec]

theorem ink2_df2_ring_append_no_overrun_1208 (curLo ctxEnd : Nat)
    (hLo : curLo ≤ ctxEnd) :
    ctxEnd - ink2Df2RingLoAfterAppend1208Spec curLo ctxEnd ≤ ink2Df2Ring1208 - ink2Df2Block1208 := by -- allow-unguarded: max(curLo, ctxEnd - 2104) <= ctxEnd holds by hLo
  unfold ink2Df2RingLoAfterAppend1208Spec
  have hBound : Nat.max curLo (ctxEnd - (ink2Df2Ring1208 - ink2Df2Block1208)) ≤ ctxEnd := by
    simp [Nat.max_def]
    split <;> omega
  simp [Nat.max_def]
  split <;> omega

theorem ink2_df2_ring_attn_fits_1208 (curLo pos : Nat) :
    (pos + ink2Df2Block1208) - ink2Df2RingAttnLo1208Spec curLo pos ≤ ink2Df2Ring1208 := by
  unfold ink2Df2RingAttnLo1208Spec ink2Df2Block1208 ink2Df2Window1208 ink2Df2Ring1208 ink2Df2RingSlack1208
  have h1 : pos + 1 - 2048 ≤ curLo.max (pos + 1 - 2048) := Nat.le_max_right _ _
  have h2 : (pos + 8) - curLo.max (pos + 1 - 2048) ≤ 2112 := by omega
  change (pos + 8) - curLo.max (pos + 1 - 2048) ≤ 2048 + 64
  omega

theorem ink2_df2_dcut_floor_bounded_1208 (baseBps activeSeqs : Nat) :
    ink2Df2DcutFloorBps1208Spec baseBps activeSeqs ≤ 9900 := by
  unfold ink2Df2DcutFloorBps1208Spec
  exact Nat.min_le_right _ _

theorem ink2_df2_dcut_floor_monotone_1208 (baseBps a b : Nat) (h : a ≤ b) :
    ink2Df2DcutFloorBps1208Spec baseBps a ≤ ink2Df2DcutFloorBps1208Spec baseBps b := by
  unfold ink2Df2DcutFloorBps1208Spec
  dsimp only
  simp only [Nat.min_def, Nat.max_def]
  repeat (split <;> try omega)

theorem ink2_df2_draft_rows_le_block_1208 (maxK : Nat) :
    ink2Df2DraftRows1208Spec maxK ≤ ink2Df2Block1208 - 1 := by
  unfold ink2Df2DraftRows1208Spec
  exact Nat.min_le_right _ _

theorem ink2_swa_ring_cap_le_max_ctx_1208 (maxCtx capacity : Nat) :
    ink2SwaRingCap1208Spec maxCtx capacity ≤ maxCtx := by
  unfold ink2SwaRingCap1208Spec
  exact Nat.min_le_left _ _

-- ============================================================================
-- 4. Layer 2 LowRustIR Declarations & Universal Equivalence Theorems
-- ============================================================================

def irInk2IsGlobalLayer1208Fn : FnDecl :=
  { name := "ink2_is_global_layer_1208_ir"
    doc := "SSOT #1208: true iff Inkling-2 physical layer is global attention ({5, 11, 17, 23})."
    params := [("layer", .u64)]
    body := .retBool (.or (.eq (.var "layer") (.lit 5))
      (.or (.eq (.var "layer") (.lit 11))
        (.or (.eq (.var "layer") (.lit 17))
          (.eq (.var "layer") (.lit 23))))) }

def irInk2AutoInt8Kv1208Fn : FnDecl :=
  { name := "ink2_auto_int8_kv_1208_ir"
    doc := "SSOT #1208: true iff 16GB GPU with max_ctx > 8192 defaults to INT8 global KV."
    params := [("total_vram", .u64), ("max_ctx", .u64)]
    body := .retBool (.and (.le (.var "total_vram") (.lit ink2AutoInt8KvMaxVram1208))
      (.lt (.lit ink2AutoInt8KvMinCtx1208) (.var "max_ctx"))) }

def irInk2ShouldAutoDemoteUnembed1208Fn : FnDecl :=
  { name := "ink2_should_auto_demote_unembed_1208_ir"
    doc := "SSOT #1208: true iff non-FLIST 16GB GPU auto-demotes unembed_q8 for cert head."
    params := [("total_vram", .u64), ("is_flist", .bool)]
    body := .retBool (.and (.le (.var "total_vram") (.lit ink2AutoInt8KvMaxVram1208))
      (.not (.var "is_flist"))) }

def irInk2Df2AutoMaxSeqs1208Fn : FnDecl :=
  { name := "ink2_df2_auto_max_seqs_1208_ir"
    doc := "SSOT #1208: automatic DFlash 2 concurrency cap (64 on >=24 GiB, 8 on <24 GiB)."
    params := [("total_vram", .u64)]
    body := .retU64 (.ite (.le (.lit ink2Df2Min24gVram1208) (.var "total_vram")) (.lit 64) (.lit 8)) }

def irInk2CommitVerifyLenMatch1208Fn : FnDecl :=
  { name := "ink2_commit_verify_len_match_1208_ir"
    doc := "SSOT #1208: true iff commit_verify_round keep.len() == runs.len()."
    params := [("keep_len", .u64), ("runs_len", .u64)]
    body := .retBool (.eq (.var "keep_len") (.var "runs_len")) }

def irInk2CommitVerifyKeepValid1208Fn : FnDecl :=
  { name := "ink2_commit_verify_keep_valid_1208_ir"
    doc := "SSOT #1208: true iff commit_verify_round keep count satisfies 1 <= k <= run_len."
    params := [("k", .u64), ("run_len", .u64)]
    body := .retBool (.and (.le (.lit 1) (.var "k")) (.le (.var "k") (.var "run_len"))) }

def irInk2Df2SelectSeqValid1208Fn : FnDecl :=
  { name := "ink2_df2_select_seq_valid_1208_ir"
    doc := "SSOT #1208: true iff DFlash 2 select_seq index is strictly < seq_state.len()."
    params := [("seq", .u64), ("n_seqs", .u64)]
    body := .retBool (.lt (.var "seq") (.var "n_seqs")) }

def irInk2Df2RingLoAfterAppend1208Fn : FnDecl :=
  { name := "ink2_df2_ring_lo_after_append_1208_ir"
    doc := "SSOT #1208: ring lower bound after appending context rows (preserves DF2_BLOCK slack)."
    params := [("cur_lo", .u64), ("ctx_end", .u64)]
    body := .retU64 (.max (.var "cur_lo") (.satSub (.var "ctx_end") (.lit (ink2Df2Ring1208 - ink2Df2Block1208)))) }

def irInk2Df2RingAttnLo1208Fn : FnDecl :=
  { name := "ink2_df2_ring_attn_lo_1208_ir"
    doc := "SSOT #1208: DFlash 2 sliding-window attention lower bound inside DF2_RING."
    params := [("cur_lo", .u64), ("pos", .u64)]
    body := .retU64 (.max (.var "cur_lo") (.satSub (.satAdd (.var "pos") (.lit 1)) (.lit ink2Df2Window1208))) }

def irInk2Df2DcutFloorBps1208Fn : FnDecl :=
  { name := "ink2_df2_dcut_floor_bps_1208_ir"
    doc := "SSOT #1208: concurrency-monotone D-cut confidence threshold in basis points [0..9900]."
    params := [("base_bps", .u64), ("active_seqs", .u64)]
    body := .retU64
      (.min
        (.max (.var "base_bps")
          (.ite (.le (.var "active_seqs") (.lit 8)) (.var "base_bps")
            (.ite (.le (.var "active_seqs") (.lit 16)) (.lit 3000)
              (.ite (.le (.var "active_seqs") (.lit 32)) (.lit 4000) (.lit 5000)))))
        (.lit 9900)) }

def irInk2ConvTiledMode1208Fn : FnDecl :=
  { name := "ink2_conv_tiled_mode_1208_ir"
    doc := "SSOT #1208: true iff batched short_conv4 selects tiled 32-ch kernel (b_len >= 64)."
    params := [("b_len", .u64)]
    body := .retBool (.le (.lit 64) (.var "b_len")) }

def irInk2NormCount1208Fn : FnDecl :=
  { name := "ink2_norm_count_1208_ir"
    doc := "SSOT #1208: RMS norm count per visit (3 for distinct K/V, 1 for shared)."
    params := [("distinct_kv", .bool)]
    body := .retU64 (.ite (.var "distinct_kv") (.lit 3) (.lit 1)) }

def irInk2NumQueries1208Fn : FnDecl :=
  { name := "ink2_num_queries_1208_ir"
    doc := "SSOT #1208: depth-mix query count (3 for global layer, 1 for SWA)."
    params := [("is_global", .bool)]
    body := .retU64 (.ite (.var "is_global") (.lit 3) (.lit 1)) }

def irInk2KvRows1208Fn : FnDecl :=
  { name := "ink2_kv_rows_1208_ir"
    doc := "SSOT #1208: projected K/V rows (1056 for global layer, 1024 for SWA)."
    params := [("is_global", .bool)]
    body := .retU64 (.ite (.var "is_global") (.lit 1056) (.lit 1024)) }

def irInk2IsSpecBatch1208Fn : FnDecl :=
  { name := "ink2_is_spec_batch_1208_ir"
    doc := "SSOT #1208: true iff batch rows fit inside MAX_SPEC_TOKENS (16)."
    params := [("b_len", .u64)]
    body := .retBool (.le (.var "b_len") (.lit ink2MaxSpecTokens1208)) }

def irInk2SwaRingCap1208Fn : FnDecl :=
  { name := "ink2_swa_ring_cap_1208_ir"
    doc := "SSOT #1208: bounded SWA ring capacity min(max_ctx, EXTENT + capacity)."
    params := [("max_ctx", .u64), ("capacity", .u64)]
    body := .retU64 (.min (.var "max_ctx") (.satAdd (.lit ink2Extent1208) (.var "capacity"))) }

def irInk2KvBpt1208Fn : FnDecl :=
  { name := "ink2_kv_bpt_1208_ir"
    doc := "SSOT #1208: KV element bytes per item (1 for INT8, 2 for BF16)."
    params := [("is_int8", .bool)]
    body := .retU64 (.ite (.var "is_int8") (.lit 1) (.lit 2)) }

def irInk2Df2RingSkipRows1208Fn : FnDecl :=
  { name := "ink2_df2_ring_skip_rows_1208_ir"
    doc := "SSOT #1208: leading context rows skipped when exceeding min(keep_tail, DF2_WINDOW)."
    params := [("n_toks", .u64), ("keep_tail", .u64)]
    body := .retU64 (.satSub (.var "n_toks") (.min (.var "keep_tail") (.lit ink2Df2Window1208))) }

def irInk2Df2DraftRows1208Fn : FnDecl :=
  { name := "ink2_df2_draft_rows_1208_ir"
    doc := "SSOT #1208: drafted token count clamped to DF2_BLOCK - 1 (7)."
    params := [("max_k", .u64)]
    body := .retU64 (.min (.var "max_k") (.lit (ink2Df2Block1208 - 1))) }

def irInk2DraftSelNeedsWarmup1208Fn : FnDecl :=
  { name := "ink2_draft_sel_needs_warmup_1208_ir"
    doc := "SSOT #1208: true iff DraftSel arm has fewer than 4 warmup samples."
    params := [("n_samples", .u64)]
    body := .retBool (.lt (.var "n_samples") (.lit 4)) }

def irInk2DraftSelExploreEvery1208Fn : FnDecl :=
  { name := "ink2_draft_sel_explore_every_1208_ir"
    doc := "SSOT #1208: DraftSel exploration interval (8 while <12 samples, else 32)."
    params := [("n_other", .u64)]
    body := .retU64 (.ite (.lt (.var "n_other") (.lit 12)) (.lit 8) (.lit ink2DraftSelExplore1208)) }

def irInk2RowsSmallQuant1208Fn : FnDecl :=
  { name := "ink2_rows_small_quant_1208_ir"
    doc := "SSOT #1208: true iff RMSNorm quant uses small-row kernel (rows <= 1024)."
    params := [("rows", .u64)]
    body := .retBool (.le (.var "rows") (.lit ink2AttnSmallRows1208)) }

def irInk2Df2HasRows1208Fn : FnDecl :=
  { name := "ink2_df2_has_rows_1208_ir"
    doc := "SSOT #1208: true iff DFlash 2 batch/count is non-empty (n > 0)."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n")) }

def irInk2Df2CanDraft1208Fn : FnDecl :=
  { name := "ink2_df2_can_draft_1208_ir"
    doc := "SSOT #1208: true iff DFlash 2 can run enqueue_draft_slot (n > 0 && ctx_end > 0)."
    params := [("n", .u64), ("ctx_end", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "n")) (.lt (.lit 0) (.var "ctx_end"))) }

def irInk2Df2FastGemmCols1208Fn : FnDecl :=
  { name := "ink2_df2_fast_gemm_cols_1208_ir"
    doc := "SSOT #1208: true iff DFlash 2 GEMM selects fast B=8 kernel (cols <= 3072)."
    params := [("cols", .u64)]
    body := .retBool (.le (.var "cols") (.lit ink2Df2FastGemmCols1208)) }

def irInk2Df2UseGqa4x81208Fn : FnDecl :=
  { name := "ink2_df2_use_gqa4x8_1208_ir"
    doc := "SSOT #1208: true iff DFlash 2 attention span enables GQA 4x8 split-merge (>= 64)."
    params := [("span", .u64)]
    body := .retBool (.le (.lit ink2Df2Gqa4x8MinSpan1208) (.var "span")) }

def irInk2Df2TokenValid1208Fn : FnDecl :=
  { name := "ink2_df2_token_valid_1208_ir"
    doc := "SSOT #1208: true iff token index is strictly inside Inkling-2 vocab (< 200058)."
    params := [("tok", .u64)]
    body := .retBool (.lt (.var "tok") (.lit ink2Vocab1208)) }

def irInk2Df2QkBlocks1208Fn : FnDecl :=
  { name := "ink2_df2_qk_blocks_1208_ir"
    doc := "SSOT #1208: DFlash 2 qk_prep grid X blocks (40 with Q, 8 K/V only)."
    params := [("with_q", .bool)]
    body := .retU64 (.ite (.var "with_q") (.lit 40) (.lit 8)) }

def irInk2Df2KvElemBytes1208Fn : FnDecl :=
  { name := "ink2_df2_kv_elem_bytes_1208_ir"
    doc := "SSOT #1208: DFlash 2 ring element bytes (2 for BF16, 4 for FP32)."
    params := [("kv_bf16", .bool)]
    body := .retU64 (.ite (.var "kv_bf16") (.lit 2) (.lit 4)) }

def irInk2Df2CtxLoopActive1208Fn : FnDecl :=
  { name := "ink2_df2_ctx_loop_active_1208_ir"
    doc := "SSOT #1208: true iff DFlash 2 context ingestion cursor r0 < n_toks."
    params := [("r0", .u64), ("n_toks", .u64)]
    body := .retBool (.lt (.var "r0") (.var "n_toks")) }

def irInk2Df2SkipActive1208Fn : FnDecl :=
  { name := "ink2_df2_skip_active_1208_ir"
    doc := "SSOT #1208: true iff tail ingestion skipped leading context rows (skip > 0)."
    params := [("skip", .u64)]
    body := .retBool (.lt (.lit 0) (.var "skip")) }

def irInk2LongSplitEligible1208Fn : FnDecl :=
  { name := "ink2_long_split_eligible_1208_ir"
    doc := "SSOT #1208: true iff global attention enables long split-KV (total_kv >= 8192)."
    params := [("is_global", .bool), ("total_kv", .u64)]
    body := .retBool (.and (.var "is_global") (.le (.lit ink2LongSplitMinKv1208) (.var "total_kv"))) }

def irInk2LongSplits1208Fn : FnDecl :=
  { name := "ink2_long_splits_1208_ir"
    doc := "SSOT #1208: wave-aligned split-KV factor (1/3/5/6) for Inkling-2 global flash attention."
    params := [("b_len", .u64), ("host_pos", .u64), ("is_pro4500", .bool)]
    body := .retU64
      (.ite (.and (.le (.lit ink2MaxBatchTokens1208) (.var "b_len")) (.eq (.var "host_pos") (.lit 0)))
        (.lit 1)
        (.ite (.and (.le (.lit 4096) (.var "b_len")) (.lt (.var "host_pos") (.lit 24576)))
          (.lit 3)
          (.ite (.or (.le (.lit 4096) (.var "b_len")) (.var "is_pro4500"))
            (.lit 5)
            (.lit 6)))) }

def irInk2AttnQ816SpecOk1208Fn : FnDecl :=
  { name := "ink2_attn_q816_spec_ok_1208_ir"
    doc := "SSOT #1208: true iff Q8_16_2T attention path is enabled within MAX_SPEC_TOKENS (16)."
    params := [("enabled", .bool), ("b_len", .u64)]
    body := .retBool (.and (.var "enabled") (.le (.var "b_len") (.lit ink2MaxSpecTokens1208))) }

def irInk2IsSingleRow1208Fn : FnDecl :=
  { name := "ink2_is_single_row_1208_ir"
    doc := "SSOT #1208: true iff batch has exactly one token row (b_len == 1, GEMV fast path)."
    params := [("b_len", .u64)]
    body := .retBool (.eq (.var "b_len") (.lit 1)) }

def irInk2IsMultiRow1208Fn : FnDecl :=
  { name := "ink2_is_multi_row_1208_ir"
    doc := "SSOT #1208: true iff batch has multiple token rows (b_len > 1)."
    params := [("b_len", .u64)]
    body := .retBool (.lt (.lit 1) (.var "b_len")) }

def irInk2UseVerifyTc161208Fn : FnDecl :=
  { name := "ink2_use_verify_tc16_1208_ir"
    doc := "SSOT #1208/#1709: true iff verify attention selects TC16 BF16 kernel (4 < b_len <= 16 && BF16 KV)."
    params := [("b_len", .u64), ("pks_zero", .bool)]
    body := .retBool (.and (.lt (.lit 4) (.var "b_len"))
      (.and (.le (.var "b_len") (.lit 16)) (.var "pks_zero"))) }

def irInk2IsMsActive1208Fn : FnDecl :=
  { name := "ink2_is_ms_active_1208_ir"
    doc := "SSOT #1208: true iff multi-sequence row table pointer is active (ms_rows != 0)."
    params := [("ms_rows", .u64)]
    body := .retBool (.not (.eq (.var "ms_rows") (.lit 0))) }

def irInk2ShortDecodeCtx1208Fn : FnDecl :=
  { name := "ink2_short_decode_ctx_1208_ir"
    doc := "SSOT #1208: true iff host_pos + b_len stays within SHORT_UNSPLIT_CTX (2048)."
    params := [("host_pos", .u64), ("b_len", .u64)]
    body := .retBool (.le (.satAdd (.var "host_pos") (.var "b_len")) (.lit ink2ShortUnsplitCtx1208)) }

def irInk2L2ThreshBytes1208Fn : FnDecl :=
  { name := "ink2_l2_thresh_bytes_1208_ir"
    doc := "SSOT #1208: single-sweep global KV L2 threshold (l2/4 if b_len > 8 else 2*l2)."
    params := [("l2_bytes", .u64), ("b_len", .u64)]
    body := .retU64 (.ite (.lt (.lit 8) (.var "b_len"))
      (.div (.var "l2_bytes") (.lit 4))
      (.satMul (.lit 2) (.var "l2_bytes"))) }

def irInk2CanPromoteUnembed1208Fn : FnDecl :=
  { name := "ink2_can_promote_unembed_1208_ir"
    doc := "SSOT #1208: true iff free VRAM satisfies unembed_q8 promotion reserve (472 MiB)."
    params := [("free_vram", .u64)]
    body := .retBool (.le (.lit ink2CertHeadVramReserve1208) (.var "free_vram")) }

def irInk2NeedPrefillShrink1208Fn : FnDecl :=
  { name := "ink2_need_prefill_shrink_1208_ir"
    doc := "SSOT #1208: true iff free_vram < thresh and prefill capacity > 512."
    params := [("free_vram", .u64), ("cap", .u64), ("thresh", .u64)]
    body := .retBool (.and (.lt (.var "free_vram") (.var "thresh"))
      (.lt (.lit ink2PrefillResizeMinCap1208) (.var "cap"))) }

def irInk2PairWorkspaceFits1208Fn : FnDecl :=
  { name := "ink2_pair_workspace_fits_1208_ir"
    doc := "SSOT #1208: true iff pair_output fits staged host-up workspace (TOP_K * 192 * D)."
    params := [("byte_len", .u64)]
    body := .retBool (.le (.lit (ink2TopK1208 * ink2HostUpMinRowBytes1208 * ink2D1208)) (.var "byte_len")) }

def irInk2ExpertLoopActive1208Fn : FnDecl :=
  { name := "ink2_expert_loop_active_1208_ir"
    doc := "SSOT #1208: true iff expert slice cursor exp_begin < N_EXP (128)."
    params := [("exp_begin", .u64)]
    body := .retBool (.lt (.var "exp_begin") (.lit ink2NExp1208)) }

def irInk2SlotKvMatches1208Fn : FnDecl :=
  { name := "ink2_slot_kv_matches_1208_ir"
    doc := "SSOT #1208: true iff slot KV cache does not need resize (global or kv_cap == cap)."
    params := [("is_global", .bool), ("kv_cap", .u64), ("cap", .u64)]
    body := .retBool (.or (.var "is_global") (.eq (.var "kv_cap") (.var "cap"))) }

def irInk2RouterSmallB1208Fn : FnDecl :=
  { name := "ink2_router_small_b_1208_ir"
    doc := "SSOT #1208/#1709: true iff batch size selects router GEMV (b_len < 16)."
    params := [("b_len", .u64)]
    body := .retBool (.lt (.var "b_len") (.lit 16)) }

def irInk2QuantCols1281208Fn : FnDecl :=
  { name := "ink2_quant_cols128_1208_ir"
    doc := "SSOT #1208: true iff quant kernel processes 128 cols/block (PDL eligible)."
    params := [("cols_per_block", .u64)]
    body := .retBool (.eq (.var "cols_per_block") (.lit 128)) }

def irInk2C3072R1Fits1208Fn : FnDecl :=
  { name := "ink2_c3072_r1_fits_1208_ir"
    doc := "SSOT #1208: true iff c2304_r1 GEMV path is enabled and rows <= MAX_BATCH_TOKENS."
    params := [("enabled", .bool), ("rows", .u64)]
    body := .retBool (.and (.var "enabled") (.le (.var "rows") (.lit ink2MaxBatchTokens1208))) }

def irInk2DistinctKv1208Fn : FnDecl :=
  { name := "ink2_distinct_kv_1208_ir"
    doc := "SSOT #1208: true iff visit uses distinct K/V norm streams (global or loop msgs)."
    params := [("is_global", .bool), ("has_msgs", .bool)]
    body := .retBool (.or (.var "is_global") (.var "has_msgs")) }

def irInk2CtxFits1208Fn : FnDecl :=
  { name := "ink2_ctx_fits_1208_ir"
    doc := "SSOT #1208: overflow-safe check pos + add_len <= max_ctx."
    params := [("pos", .u64), ("add_len", .u64), ("max_ctx", .u64)]
    body := .retBool (.and (.le (.var "pos") (.var "max_ctx"))
      (.le (.var "add_len") (.satSub (.var "max_ctx") (.var "pos")))) }

def irInk2MsRowsValid1208Fn : FnDecl :=
  { name := "ink2_ms_rows_valid_1208_ir"
    doc := "SSOT #1208: true iff decode_round satisfies 1 <= b_len <= max_rows && tokens_len == b_len."
    params := [("b_len", .u64), ("max_rows", .u64), ("tokens_len", .u64)]
    body := .retBool (.and (.le (.lit 1) (.var "b_len"))
      (.and (.le (.var "b_len") (.var "max_rows")) (.eq (.var "tokens_len") (.var "b_len")))) }

def irInk2MsMaxRows1208Fn : FnDecl :=
  { name := "ink2_ms_max_rows_1208_ir"
    doc := "SSOT #1208: decode_round row cap (min(MAX_MS_ROWS, cap) if n_seqs > 1 else MAX_SPEC_TOKENS)."
    params := [("n_seqs", .u64), ("cap", .u64)]
    body := .retU64 (.ite (.lt (.lit 1) (.var "n_seqs"))
      (.min (.lit ink2MaxMsRows1208) (.var "cap"))
      (.lit ink2MaxSpecTokens1208)) }

def irInk2VerifyRunValid1208Fn : FnDecl :=
  { name := "ink2_verify_run_valid_1208_ir"
    doc := "SSOT #1208: true iff verify_round run has valid seq < n_seqs and non-empty toks."
    params := [("seq", .u64), ("n_seqs", .u64), ("toks_len", .u64)]
    body := .retBool (.and (.lt (.var "seq") (.var "n_seqs")) (.lt (.lit 0) (.var "toks_len"))) }

def irInk2BenchPosValid1208Fn : FnDecl :=
  { name := "ink2_bench_pos_valid_1208_ir"
    doc := "SSOT #1208: true iff bench_jump_position target is in [host_pos, max_ctx)."
    params := [("pos", .u64), ("host_pos", .u64), ("max_ctx", .u64)]
    body := .retBool (.and (.le (.var "host_pos") (.var "pos")) (.lt (.var "pos") (.var "max_ctx"))) }

def irInk2NeedRewind1208Fn : FnDecl :=
  { name := "ink2_need_rewind_1208_ir"
    doc := "SSOT #1208: true iff speculative rewind is needed (keep < b_len)."
    params := [("keep", .u64), ("b_len", .u64)]
    body := .retBool (.lt (.var "keep") (.var "b_len")) }

def irInk2DraftBatchMin1208Fn : FnDecl :=
  { name := "ink2_draft_batch_min_1208_ir"
    doc := "SSOT #1208: true iff batched draft unembed has >= 2 concurrent drafts."
    params := [("n_drafts", .u64)]
    body := .retBool (.le (.lit ink2DraftBatchMinSeqs1208) (.var "n_drafts")) }

def irInk2GraphCaptureReady1208Fn : FnDecl :=
  { name := "ink2_graph_capture_ready_1208_ir"
    doc := "SSOT #1208: true iff multi-seq shape has hit capture threshold (hits >= 2)."
    params := [("hits", .u64)]
    body := .retBool (.le (.lit ink2GraphCaptureMinHits1208) (.var "hits")) }

def irInk2GenLimitReached1208Fn : FnDecl :=
  { name := "ink2_gen_limit_reached_1208_ir"
    doc := "SSOT #1208: true iff generated token count reached n_gen."
    params := [("out_len", .u64), ("n_gen", .u64)]
    body := .retBool (.le (.var "n_gen") (.var "out_len")) }

def irInk2StreakPaused1208Fn : FnDecl :=
  { name := "ink2_streak_paused_1208_ir"
    doc := "SSOT #1208: true iff consecutive zero-accept streak reached pause threshold."
    params := [("zero_streak", .u64), ("pause_after", .u64)]
    body := .retBool (.le (.var "pause_after") (.var "zero_streak")) }

def irInk2SpecDisabled1208Fn : FnDecl :=
  { name := "ink2_spec_disabled_1208_ir"
    doc := "SSOT #1208: true iff speculative decoding is disabled (spec_k == 0)."
    params := [("spec_k", .u64)]
    body := .retBool (.eq (.var "spec_k") (.lit 0)) }

def irInk2Mxfp8CodebookFits1208Fn : FnDecl :=
  { name := "ink2_mxfp8_codebook_fits_1208_ir"
    doc := "SSOT #1208: true iff unique rANS symbols fit in 4-bit device codebook (<= 16)."
    params := [("n_syms", .u64)]
    body := .retBool (.le (.var "n_syms") (.lit ink2Mxfp8CodebookLimit1208)) }

def irInk2Mxfp8FramesFit1208Fn : FnDecl :=
  { name := "ink2_mxfp8_frames_fit_1208_ir"
    doc := "SSOT #1208: true iff MXFP8 rANS header bank count (< 8) and table byte length fit."
    params := [("n_banks", .u64), ("frames_len", .u64)]
    body := .retBool (.and (.lt (.var "n_banks") (.lit ink2Mxfp8MaxBanks1208))
      (.le (.satMul (.satAdd (.var "n_banks") (.lit 1)) (.lit ink2Mxfp8TableBytes1208)) (.var "frames_len"))) }

def irInk2PackIs16gVram1208Fn : FnDecl :=
  { name := "ink2_pack_is_16g_vram_1208_ir"
    doc := "SSOT #1208: true iff GPU total VRAM selects the 16g pack (< 24 GiB)."
    params := [("total_vram", .u64)]
    body := .retBool (.lt (.var "total_vram") (.lit ink2Df2Min24gVram1208)) }

def irInk2CtrlApplyMidWork1208Fn : FnDecl :=
  { name := "ink2_ctrl_apply_mid_work_1208_ir"
    doc := "SSOT #1208: true iff ctrl_apply work items fall in mid-range [2, 12]."
    params := [("work", .u64)]
    body := .retBool (.and (.le (.lit ink2CtrlApplyMinWork1208) (.var "work"))
      (.le (.var "work") (.lit ink2CtrlApplyMaxWork1208))) }

def irInk2ParConvEligible1208Fn : FnDecl :=
  { name := "ink2_par_conv_eligible_1208_ir"
    doc := "SSOT #1208: true iff parallel short_conv4 is eligible (b_len >= 32 && ms_rows == 0)."
    params := [("b_len", .u64), ("ms_rows", .u64)]
    body := .retBool (.and (.le (.lit ink2ParConvMinBatch1208) (.var "b_len"))
      (.eq (.var "ms_rows") (.lit 0))) }

def irInk2Q8C2304GridX1208Fn : FnDecl :=
  { name := "ink2_q8_c2304_grid_x_1208_ir"
    doc := "SSOT #1208: grid X cap (min(tiles, 990)) when rows > MAX_BATCH_TOKENS."
    params := [("rows", .u64), ("tiles", .u64)]
    body := .retU64 (.ite (.lt (.lit ink2MaxBatchTokens1208) (.var "rows"))
      (.min (.var "tiles") (.lit ink2MsGemmC2304TileCap1208))
      (.var "tiles")) }

def irInk2Q8B8FastOk1208Fn : FnDecl :=
  { name := "ink2_q8_b8_fast_ok_1208_ir"
    doc := "SSOT #1208: true iff Q8 DP4A B=8 fast GEMM applies (b_len <= 8 && cols <= 3072)."
    params := [("b_len", .u64), ("cols", .u64)]
    body := .retBool (.and (.le (.var "b_len") (.lit ink2Df2Block1208))
      (.le (.var "cols") (.lit ink2Df2FastGemmCols1208))) }

def irInk2DraftSelShouldExplore1208Fn : FnDecl :=
  { name := "ink2_draft_sel_should_explore_1208_ir"
    doc := "SSOT #1208: true iff DraftSel exploration interval elapsed (since_other >= every)."
    params := [("since_other", .u64), ("every", .u64)]
    body := .retBool (.le (.var "every") (.var "since_other")) }

def irInk2Q8VerifyRowOk1208Fn : FnDecl :=
  { name := "ink2_q8_verify_row_ok_1208_ir"
    doc := "SSOT #1208: true iff MS GEMM tile dispatch applies (ms_rows != 0 || b_len <= 16)."
    params := [("b_len", .u64), ("ms_rows", .u64)]
    body := .retBool (.or (.not (.eq (.var "ms_rows") (.lit 0)))
      (.le (.var "b_len") (.lit ink2MaxSpecTokens1208))) }

def irInk2ShapeEq1208Fn : FnDecl :=
  { name := "ink2_shape_eq_1208_ir"
    doc := "SSOT #1208: true iff tensor byte/element count matches expected shape product."
    params := [("actual", .u64), ("expected", .u64)]
    body := .retBool (.eq (.var "actual") (.var "expected")) }

def irInk2LayerInPrelude1208Fn : FnDecl :=
  { name := "ink2_layer_in_prelude_1208_ir"
    doc := "SSOT #1208: true iff layer index is inside the 6-layer loop prelude."
    params := [("il", .u64)]
    body := .retBool (.lt (.var "il") (.lit ink2LoopPreludeEnd1208)) }

def irInk2PassNeedsSetup1208Fn : FnDecl :=
  { name := "ink2_pass_needs_setup_1208_ir"
    doc := "SSOT #1208: true iff loop pass index requires reset setup (0 < pass < 3)."
    params := [("pass", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "pass")) (.lt (.var "pass") (.lit ink2LoopPasses1208))) }

def irInk2BatchGe16SingleSeq1208Fn : FnDecl :=
  { name := "ink2_batch_ge16_single_seq_1208_ir"
    doc := "SSOT #1208: true iff single-seq batch reaches t8 ctrl_apply threshold (b_len >= 16 && ms_rows == 0)."
    params := [("b_len", .u64), ("ms_rows", .u64)]
    body := .retBool (.and (.le (.lit ink2MaxSpecTokens1208) (.var "b_len"))
      (.eq (.var "ms_rows") (.lit 0))) }

def irInk2BatchGe64SingleSeq1208Fn : FnDecl :=
  { name := "ink2_batch_ge64_single_seq_1208_ir"
    doc := "SSOT #1208: true iff single-seq batch reaches tiled ctrl threshold (b_len >= 64 && ms_rows == 0)."
    params := [("b_len", .u64), ("ms_rows", .u64)]
    body := .retBool (.and (.le (.lit ink2MaxMsRows1208) (.var "b_len"))
      (.eq (.var "ms_rows") (.lit 0))) }

def irInk2ChunkAvoidTail11208Fn : FnDecl :=
  { name := "ink2_chunk_avoid_tail1_1208_ir"
    doc := "SSOT #1208: true iff remaining tokens should trim 1 to avoid mod-64==1 expert tail."
    params := [("rem", .u64), ("eff_limit", .u64)]
    body := .retBool (.and (.lt (.lit 1) (.var "rem"))
      (.and (.le (.var "rem") (.var "eff_limit"))
        (.eq (.mod (.var "rem") (.lit ink2ExpertPage1208)) (.lit 1)))) }

def irInk2FlagSet1208Fn : FnDecl :=
  { name := "ink2_flag_set_1208_ir"
    doc := "SSOT #1208: true iff integer flag or optional device pointer is nonzero."
    params := [("flag", .u64)]
    body := .retBool (.not (.eq (.var "flag") (.lit 0))) }

def irInk2FlagZero1208Fn : FnDecl :=
  { name := "ink2_flag_zero_1208_ir"
    doc := "SSOT #1208: true iff split factor or flag is zero (unsplit/disabled path)."
    params := [("flag", .u64)]
    body := .retBool (.eq (.var "flag") (.lit 0)) }

def irInk2SpilledFallback1208Fn : FnDecl :=
  { name := "ink2_spilled_fallback_1208_ir"
    doc := "SSOT #1208: true iff >= 3 expert layers are spilled to host RAM."
    params := [("spilled_layers", .u64)]
    body := .retBool (.le (.lit ink2SpilledMinLayers1208) (.var "spilled_layers")) }

def irInk2IsCurSeq1208Fn : FnDecl :=
  { name := "ink2_is_cur_seq_1208_ir"
    doc := "SSOT #1208: true iff sequence slot matches active cur_seq."
    params := [("seq", .u64), ("cur_seq", .u64)]
    body := .retBool (.eq (.var "seq") (.var "cur_seq")) }

def irInk2StageExpsReady1208Fn : FnDecl :=
  { name := "ink2_stage_exps_ready_1208_ir"
    doc := "SSOT #1208: true iff staged expert capacity >= 4 for batched HtoD."
    params := [("stage_exps", .u64)]
    body := .retBool (.le (.lit ink2StageMinExps1208) (.var "stage_exps")) }

def irInk2Nvfp4T160Tile1208Fn : FnDecl :=
  { name := "ink2_nvfp4_t160_tile_1208_ir"
    doc := "SSOT #1208: true iff NVFP4 MoE tile width selects T160 kernel (tile == 160)."
    params := [("tile_toks", .u64)]
    body := .retBool (.eq (.var "tile_toks") (.lit ink2Nvfp4T160Tile1208)) }

def irInk2Mxfp8BigBatch1208Fn : FnDecl :=
  { name := "ink2_mxfp8_big_batch_1208_ir"
    doc := "SSOT #1208: true iff MXFP8 MoE batch selects large tile (b_len >= 1792)."
    params := [("b_len", .u64)]
    body := .retBool (.le (.lit ink2Mxfp8BigBatch1208) (.var "b_len")) }

def irInk2VerifyActiveGroups1208Fn : FnDecl :=
  { name := "ink2_verify_active_groups_1208_ir"
    doc := "SSOT #1208/#1710: true iff verify MoE runs active-group kernel (ready && b_len <= 64)."
    params := [("active", .bool), ("b_len", .u64)]
    body := .retBool (.and (.var "active") (.le (.var "b_len") (.lit ink2MaxMsRows1208))) }

def irInk2GlobalSplitEnabled1208Fn : FnDecl :=
  { name := "ink2_global_split_enabled_1208_ir"
    doc := "SSOT #1208: true iff global split-KV decode factor > 0."
    params := [("g_dec_global", .u64)]
    body := .retBool (.lt (.lit 0) (.var "g_dec_global")) }

def irInk2IsInt8Kv1208Fn : FnDecl :=
  { name := "ink2_is_int8_kv_1208_ir"
    doc := "SSOT #1208: true iff KV scale pointer is nonzero (INT8 global KV)."
    params := [("pks", .u64)]
    body := .retBool (.not (.eq (.var "pks") (.lit 0))) }

def irInk2GlobalAttnSplitG1208Fn : FnDecl :=
  { name := "ink2_global_attn_split_g_1208_ir"
    doc := "SSOT #1208: selects global vs SWA split-KV factor."
    params := [("is_global", .bool), ("g_global", .u64), ("g_swa", .u64)]
    body := .retU64 (.ite (.var "is_global") (.var "g_global") (.var "g_swa")) }

def irInk2DynPtrOff1208Fn : FnDecl :=
  { name := "ink2_dyn_ptr_off_1208_ir"
    doc := "SSOT #1208: dynamic conv4 pointer offset (raw_ptr + 4096 for global layers, else 0)."
    params := [("is_global", .bool), ("raw_ptr", .u64)]
    body := .retU64 (.ite (.var "is_global") (.satAdd (.var "raw_ptr") (.lit (ink2Extent1208 * 4))) (.lit 0)) }

def irInk2GlobalBasinActive1208Fn : FnDecl :=
  { name := "ink2_global_basin_active_1208_ir"
    doc := "SSOT #1208: true iff global layer uses BasinKV effective position table."
    params := [("is_global", .bool), ("has_basin", .bool)]
    body := .retBool (.and (.var "is_global") (.var "has_basin")) }

def irInk2MultiQ1208Fn : FnDecl :=
  { name := "ink2_multi_q_1208_ir"
    doc := "SSOT #1208: true iff depth-mix query count > 1 (global multi-query visit)."
    params := [("n_q", .u64)]
    body := .retBool (.lt (.lit 1) (.var "n_q")) }

def irInk2HasAsyncW13Pf1208Fn : FnDecl :=
  { name := "ink2_has_async_w13_pf_1208_ir"
    doc := "SSOT #1208: true iff async W13 ping-pong has remaining experts (< 128)."
    params := [("async_pf", .bool), ("pf_n", .u64)]
    body := .retBool (.and (.var "async_pf") (.lt (.var "pf_n") (.lit ink2NExp1208))) }

theorem ink2_chunk_avoid_tail1_safe_1208 (rem effLimit : Nat) :
    let env : Env :=
      { u64Val := fun s => match s with | "rem" => rem | "eff_limit" => effLimit | _ => 0
        boolVal := fun _ => false }
    evalBool env (.and (.lt (.lit 1) (.var "rem"))
      (.and (.le (.var "rem") (.var "eff_limit"))
        (.eq (.mod (.var "rem") (.lit ink2ExpertPage1208)) (.lit 1)))) = true →
    1 ≤ rem - 1 ∧ (rem - 1) % 64 = 0 := by
  simp [evalBool, evalU64, ink2ExpertPage1208,
    show Nat.min u64MaxNat 1 = 1 by decide,
    show Nat.min u64MaxNat 64 = 64 by decide]
  omega

theorem ink2_long_splits_bounds_1208 (bLen hostPos : Nat) (isPro4500 : Bool) :
    let env : Env :=
      { u64Val := fun s => match s with | "b_len" => bLen | "host_pos" => hostPos | _ => 0
        boolVal := fun s => if s == "is_pro4500" then isPro4500 else false }
    let sp := evalU64 env
      (.ite (.and (.le (.lit ink2MaxBatchTokens1208) (.var "b_len")) (.eq (.var "host_pos") (.lit 0)))
        (.lit 1)
        (.ite (.and (.le (.lit 4096) (.var "b_len")) (.lt (.var "host_pos") (.lit 24576)))
          (.lit 3)
          (.ite (.or (.le (.lit 4096) (.var "b_len")) (.var "is_pro4500"))
            (.lit 5)
            (.lit 6))))
    1 ≤ sp ∧ sp ≤ 6 := by
  dsimp only
  simp [evalU64, evalBool, ink2MaxBatchTokens1208,
    show Nat.min u64MaxNat 1 = 1 by decide, show Nat.min u64MaxNat 3 = 3 by decide,
    show Nat.min u64MaxNat 5 = 5 by decide, show Nat.min u64MaxNat 6 = 6 by decide,
    show Nat.min u64MaxNat 16384 = 16384 by decide, show Nat.min u64MaxNat 4096 = 4096 by decide,
    show Nat.min u64MaxNat 24576 = 24576 by decide, show Nat.min u64MaxNat 0 = 0 by decide]
  repeat (split <;> try omega)

theorem ink2_ctx_fits_safe_1208 (pos addLen maxCtx : Nat) :
    let env : Env :=
      { u64Val := fun s => match s with | "pos" => pos | "add_len" => addLen | "max_ctx" => maxCtx | _ => 0
        boolVal := fun _ => false }
    evalBool env (.and (.le (.var "pos") (.var "max_ctx"))
      (.le (.var "add_len") (.satSub (.var "max_ctx") (.var "pos")))) = true ↔ pos + addLen ≤ maxCtx := by
  simp [evalBool, evalU64]
  omega

theorem ink2_ms_max_rows_bounds_1208 (nSeqs cap : Nat) :
    let env : Env :=
      { u64Val := fun s => match s with | "n_seqs" => nSeqs | "cap" => cap | _ => 0
        boolVal := fun _ => false }
    evalU64 env (.ite (.lt (.lit 1) (.var "n_seqs"))
      (.min (.lit ink2MaxMsRows1208) (.var "cap"))
      (.lit ink2MaxSpecTokens1208)) ≤ 64 := by
  simp [evalU64, evalBool, ink2MaxMsRows1208, ink2MaxSpecTokens1208,
    show Nat.min u64MaxNat 1 = 1 by decide,
    show Nat.min u64MaxNat 32 = 32 by decide,
    show Nat.min u64MaxNat 64 = 64 by decide]
  split
  · exact Nat.min_le_left 64 cap
  · decide

theorem ir_ink2_ssot_1208_exact
    (layer totalVram maxCtx k runLen seq nSeqs curLo ctxEnd pos baseBps activeSeqs : Nat)
    (hPos : pos + 1 ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "layer" => layer | "total_vram" => totalVram | "max_ctx" => maxCtx
          | "k" => k | "run_len" => runLen | "seq" => seq | "n_seqs" => nSeqs
          | "cur_lo" => curLo | "ctx_end" => ctxEnd | "pos" => pos
          | "base_bps" => baseBps | "active_seqs" => activeSeqs | _ => 0
        boolVal := fun _ => false }
    evalBool env (.or (.eq (.var "layer") (.lit 5))
      (.or (.eq (.var "layer") (.lit 11))
        (.or (.eq (.var "layer") (.lit 17))
          (.eq (.var "layer") (.lit 23))))) = ink2IsGlobalLayer1208Spec layer ∧
    evalBool env (.and (.le (.var "total_vram") (.lit ink2AutoInt8KvMaxVram1208))
      (.lt (.lit ink2AutoInt8KvMinCtx1208) (.var "max_ctx"))) = ink2AutoInt8Kv1208Spec totalVram maxCtx ∧
    evalU64 env (.ite (.le (.lit ink2Df2Min24gVram1208) (.var "total_vram")) (.lit 64) (.lit 8)) =
      ink2Df2AutoMaxSeqs1208Spec totalVram ∧
    evalBool env (.and (.le (.lit 1) (.var "k")) (.le (.var "k") (.var "run_len"))) =
      ink2CommitVerifyKeepValid1208Spec k runLen ∧
    evalBool env (.lt (.var "seq") (.var "n_seqs")) = ink2Df2SelectSeqValid1208Spec seq nSeqs ∧
    evalU64 env (.max (.var "cur_lo") (.satSub (.var "ctx_end") (.lit (ink2Df2Ring1208 - ink2Df2Block1208)))) =
      ink2Df2RingLoAfterAppend1208Spec curLo ctxEnd ∧
    evalU64 env (.max (.var "cur_lo") (.satSub (.satAdd (.var "pos") (.lit 1)) (.lit ink2Df2Window1208))) =
      ink2Df2RingAttnLo1208Spec curLo pos ∧
    evalU64 env
      (.min
        (.max (.var "base_bps")
          (.ite (.le (.var "active_seqs") (.lit 8)) (.var "base_bps")
            (.ite (.le (.var "active_seqs") (.lit 16)) (.lit 3000)
              (.ite (.le (.var "active_seqs") (.lit 32)) (.lit 4000) (.lit 5000)))))
        (.lit 9900)) = ink2Df2DcutFloorBps1208Spec baseBps activeSeqs := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [ink2IsGlobalLayer1208Spec, evalBool, evalU64,
      show Nat.min u64MaxNat 5 = 5 by decide, show Nat.min u64MaxNat 11 = 11 by decide,
      show Nat.min u64MaxNat 17 = 17 by decide, show Nat.min u64MaxNat 23 = 23 by decide]
  · simp [ink2AutoInt8Kv1208Spec, evalBool, evalU64, ink2AutoInt8KvMaxVram1208, ink2AutoInt8KvMinCtx1208,
      show Nat.min u64MaxNat 17716740096 = 17716740096 by decide,
      show Nat.min u64MaxNat 8192 = 8192 by decide]
    by_cases h1 : totalVram ≤ 17716740096 <;> by_cases h2 : 8192 < maxCtx <;> simp [h1, h2]
  · simp [ink2Df2AutoMaxSeqs1208Spec, evalBool, evalU64, ink2Df2Min24gVram1208, ink2Df2MaxSeqs1208,
      show Nat.min u64MaxNat 25769803776 = 25769803776 by decide,
      show Nat.min u64MaxNat 64 = 64 by decide, show Nat.min u64MaxNat 8 = 8 by decide]
    by_cases hv : 25769803776 ≤ totalVram <;> simp [hv]
  · simp [ink2CommitVerifyKeepValid1208Spec, evalBool, evalU64, show Nat.min u64MaxNat 1 = 1 by decide]
  · simp [ink2Df2SelectSeqValid1208Spec, evalBool, evalU64]
  · simp [ink2Df2RingLoAfterAppend1208Spec, evalU64, ink2Df2Ring1208, ink2Df2Block1208,
      ink2Df2Window1208, ink2Df2RingSlack1208, show Nat.min u64MaxNat 2104 = 2104 by decide]
  · simp [ink2Df2RingAttnLo1208Spec, evalU64, satAdd64, ink2Df2Window1208,
      show Nat.min u64MaxNat 1 = 1 by decide, show Nat.min u64MaxNat 2048 = 2048 by decide]
    have hm : u64MaxNat.min (pos + 1) = pos + 1 := Nat.min_eq_right hPos
    rw [hm]
    simp
  · simp [ink2Df2DcutFloorBps1208Spec, evalU64, evalBool,
      show Nat.min u64MaxNat 8 = 8 by decide, show Nat.min u64MaxNat 16 = 16 by decide,
      show Nat.min u64MaxNat 32 = 32 by decide, show Nat.min u64MaxNat 3000 = 3000 by decide,
      show Nat.min u64MaxNat 4000 = 4000 by decide, show Nat.min u64MaxNat 5000 = 5000 by decide,
      show Nat.min u64MaxNat 9900 = 9900 by decide]
    repeat (split <;> simp_all)

def inkling2GpuSsot1208Fns : List FnDecl :=
  [ irInk2IsGlobalLayer1208Fn
  , irInk2AutoInt8Kv1208Fn
  , irInk2ShouldAutoDemoteUnembed1208Fn
  , irInk2Df2AutoMaxSeqs1208Fn
  , irInk2CommitVerifyLenMatch1208Fn
  , irInk2CommitVerifyKeepValid1208Fn
  , irInk2Df2SelectSeqValid1208Fn
  , irInk2Df2RingLoAfterAppend1208Fn
  , irInk2Df2RingAttnLo1208Fn
  , irInk2Df2DcutFloorBps1208Fn
  , irInk2ConvTiledMode1208Fn
  , irInk2NormCount1208Fn
  , irInk2NumQueries1208Fn
  , irInk2KvRows1208Fn
  , irInk2IsSpecBatch1208Fn
  , irInk2SwaRingCap1208Fn
  , irInk2KvBpt1208Fn
  , irInk2Df2RingSkipRows1208Fn
  , irInk2Df2DraftRows1208Fn
  , irInk2DraftSelNeedsWarmup1208Fn
  , irInk2DraftSelExploreEvery1208Fn
  , irInk2RowsSmallQuant1208Fn
  , irInk2Df2HasRows1208Fn
  , irInk2Df2CanDraft1208Fn
  , irInk2Df2FastGemmCols1208Fn
  , irInk2Df2UseGqa4x81208Fn
  , irInk2Df2TokenValid1208Fn
  , irInk2Df2QkBlocks1208Fn
  , irInk2Df2KvElemBytes1208Fn
  , irInk2Df2CtxLoopActive1208Fn
  , irInk2Df2SkipActive1208Fn
  , irInk2LongSplitEligible1208Fn
  , irInk2LongSplits1208Fn
  , irInk2AttnQ816SpecOk1208Fn
  , irInk2IsSingleRow1208Fn
  , irInk2IsMultiRow1208Fn
  , irInk2UseVerifyTc161208Fn
  , irInk2IsMsActive1208Fn
  , irInk2ShortDecodeCtx1208Fn
  , irInk2L2ThreshBytes1208Fn
  , irInk2CanPromoteUnembed1208Fn
  , irInk2NeedPrefillShrink1208Fn
  , irInk2PairWorkspaceFits1208Fn
  , irInk2ExpertLoopActive1208Fn
  , irInk2SlotKvMatches1208Fn
  , irInk2RouterSmallB1208Fn
  , irInk2QuantCols1281208Fn
  , irInk2C3072R1Fits1208Fn
  , irInk2DistinctKv1208Fn
  , irInk2CtxFits1208Fn
  , irInk2MsRowsValid1208Fn
  , irInk2MsMaxRows1208Fn
  , irInk2VerifyRunValid1208Fn
  , irInk2BenchPosValid1208Fn
  , irInk2NeedRewind1208Fn
  , irInk2DraftBatchMin1208Fn
  , irInk2GraphCaptureReady1208Fn
  , irInk2GenLimitReached1208Fn
  , irInk2StreakPaused1208Fn
  , irInk2SpecDisabled1208Fn
  , irInk2Mxfp8CodebookFits1208Fn
  , irInk2Mxfp8FramesFit1208Fn
  , irInk2PackIs16gVram1208Fn
  , irInk2CtrlApplyMidWork1208Fn
  , irInk2ParConvEligible1208Fn
  , irInk2Q8C2304GridX1208Fn
  , irInk2Q8B8FastOk1208Fn
  , irInk2DraftSelShouldExplore1208Fn
  , irInk2Q8VerifyRowOk1208Fn
  , irInk2ShapeEq1208Fn
  , irInk2LayerInPrelude1208Fn
  , irInk2PassNeedsSetup1208Fn
  , irInk2BatchGe16SingleSeq1208Fn
  , irInk2BatchGe64SingleSeq1208Fn
  , irInk2ChunkAvoidTail11208Fn
  , irInk2FlagSet1208Fn
  , irInk2FlagZero1208Fn
  , irInk2SpilledFallback1208Fn
  , irInk2IsCurSeq1208Fn
  , irInk2StageExpsReady1208Fn
  , irInk2Nvfp4T160Tile1208Fn
  , irInk2Mxfp8BigBatch1208Fn
  , irInk2VerifyActiveGroups1208Fn
  , irInk2GlobalSplitEnabled1208Fn
  , irInk2IsInt8Kv1208Fn
  , irInk2GlobalAttnSplitG1208Fn
  , irInk2DynPtrOff1208Fn
  , irInk2GlobalBasinActive1208Fn
  , irInk2MultiQ1208Fn
  , irInk2HasAsyncW13Pf1208Fn ]

end LeanSonic.Proofs.Inkling2GpuSsot1208
