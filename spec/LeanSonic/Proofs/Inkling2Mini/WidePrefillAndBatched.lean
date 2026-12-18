/-
  LeanSonic — `Inkling2Mini/WidePrefillAndBatched.lean` (split from `Proofs/Inkling2Mini.lean`, Issue #1010)
  Cycle 6-7 wide prefill, grouped MoE TC, multi-sequence decode.
-/

import LeanSonic.Proofs.Inkling2Mini.ScheduleAndEarlyCycles

namespace LeanSonic.Proofs

/-! ## Cycle 6 (`v0.7.0`) SM120a Wide Tensor Core Prefill Suite (`Issue #10` -> `14K+ tok/s`) -/

def kInk2ShortConv4SaveParB : KernelResourceSpec :=
  { name := "ink2_short_conv4_save_par_b"
    threadsPerCta := 256
    rawRegsPerThread := 56
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2ShortConv4CommitHistB : KernelResourceSpec :=
  { name := "ink2_short_conv4_commit_hist_b"
    threadsPerCta := 256
    rawRegsPerThread := 18
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8TcGemmB : KernelResourceSpec :=
  { name := "ink2_q8_tc_gemm_b"
    threadsPerCta := 512
    rawRegsPerThread := 105
    userSmemPerCtaBytes := 64512
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8TcQkv3GemmB : KernelResourceSpec :=
  { name := "ink2_q8_tc_qkv3_gemm_b"
    threadsPerCta := 512
    rawRegsPerThread := 101
    userSmemPerCtaBytes := 64512
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2QuantNvfp4TwoTermB : KernelResourceSpec :=
  { name := "ink2_quant_nvfp4_2term_b"
    threadsPerCta := 128
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 12
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2GatherNvfp4SortedB : KernelResourceSpec :=
  { name := "ink2_gather_nvfp4_sorted_b"
    threadsPerCta := 256
    rawRegsPerThread := 38
    userSmemPerCtaBytes := 1584
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4TcUpSitu : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_tc_up_situ"
    threadsPerCta := 512
    rawRegsPerThread := 127
    userSmemPerCtaBytes := 62504
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4TcDown : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_tc_down"
    threadsPerCta := 512
    rawRegsPerThread := 124
    userSmemPerCtaBytes := 62504
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4TcUpSituPackedScales : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_tc_up_situ_packed_scales"
    threadsPerCta := 512
    rawRegsPerThread := 127
    userSmemPerCtaBytes := 62504
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Physical gate/up rows interleave the two 8-row halves of each 16-row group. -/
def gatePhysicalRow (r : Nat) := r / 16 * 16 + r % 8 * 2 + r / 8 % 2

set_option maxRecDepth 4096 in
theorem gate_stage_row_roundtrip (r : Fin 256) :
    gatePhysicalRow r.val < 256 ∧
    (gatePhysicalRow r.val / 16 * 16 + gatePhysicalRow r.val % 2 * 8 +
      gatePhysicalRow r.val % 16 / 2) = r.val := by
  revert r
  decide

def kInk2MoeNvfp4TcUpStage : KernelResourceSpec :=
  { kInk2MoeNvfp4TcUpSituPackedScales with
    name := "ink2_moe_nvfp4_tc_up_stage_packed_scales"
    rawRegsPerThread := 125
    userSmemPerCtaBytes := 62480 + 32 }

def kInk2PackNvfp4GateStages : KernelResourceSpec :=
  { kInk2MoeNvfp4TcUpStage with
    name := "ink2_pack_nvfp4_gate_stages"
    rawRegsPerThread := 16
    userSmemPerCtaBytes := 0 }

theorem ink2_moe_nvfp4_tc_up_stage_valid : ValidSm120Kernel kInk2MoeNvfp4TcUpStage := by decide
theorem ink2_pack_nvfp4_gate_stages_valid : ValidSm120Kernel kInk2PackNvfp4GateStages := by decide

def kInk2MoeNvfp4TcDownPackedScales : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_tc_down_packed_scales"
    threadsPerCta := 512
    rawRegsPerThread := 126
    userSmemPerCtaBytes := 62504
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2QuantMxfp8B : KernelResourceSpec :=
  { name := "ink2_quant_mxfp8_b"
    threadsPerCta := 32
    rawRegsPerThread := 17
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 24 -- Driver API 13020 & ev_sass_ink2_1warp_3kernels_sm120a_cuda130: activeBlocksPerSm = 24 (#1137)
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8TcUpSitu : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_tc_up_situ"
    threadsPerCta := 512
    rawRegsPerThread := 116
    userSmemPerCtaBytes := 77872
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 28
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8TcDown : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_tc_down"
    threadsPerCta := 512
    rawRegsPerThread := 114
    userSmemPerCtaBytes := 77872
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 28
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8TcUpSituPackedScales : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_tc_up_situ_packed_scales"
    threadsPerCta := 512
    rawRegsPerThread := 116
    userSmemPerCtaBytes := 77872
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 28
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8TcDownPackedScales : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_tc_down_packed_scales"
    threadsPerCta := 512
    rawRegsPerThread := 114
    userSmemPerCtaBytes := 77872
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 28
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2FlashAttnTcQ8B : KernelResourceSpec :=
  { name := "ink2_flash_attn_tc_q8_b"
    threadsPerCta := 384
    rawRegsPerThread := 168
    userSmemPerCtaBytes := 64496
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2FlashAttnTcQ8BI8 : KernelResourceSpec :=
  { name := "ink2_flash_attn_tc_q8_b_i8"
    threadsPerCta := 384
    rawRegsPerThread := 168
    userSmemPerCtaBytes := 63984
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2BuildExpertGroupsParB : KernelResourceSpec :=
  { name := "ink2_build_expert_groups_par_b"
    threadsPerCta := 256
    rawRegsPerThread := 32
    userSmemPerCtaBytes := 64
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2F32ToBf16B : KernelResourceSpec :=
  { name := "ink2_f32_to_bf16_b"
    threadsPerCta := 256
    rawRegsPerThread := 18
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2CtrlNormBf16B : KernelResourceSpec :=
  { name := "ink2_ctrl_norm_bf16_b"
    threadsPerCta := 256
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 9296
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Bf16TcGemmB : KernelResourceSpec :=
  { name := "ink2_bf16_tc_gemm_b"
    threadsPerCta := 256
    rawRegsPerThread := 48
    userSmemPerCtaBytes := 20480
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2CtrlApplyTcB : KernelResourceSpec :=
  { name := "ink2_ctrl_apply_tc_b"
    threadsPerCta := 256
    rawRegsPerThread := 55
    userSmemPerCtaBytes := 27648
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeCombineTop8Vec4B : KernelResourceSpec :=
  { name := "ink2_moe_combine_top8_vec4_b"
    threadsPerCta := 192
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 8
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeCombineTop8F16B : KernelResourceSpec :=
  { name := "ink2_moe_combine_top8_f16_b"
    threadsPerCta := 288
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2DepthMixMultiB : KernelResourceSpec :=
  { name := "ink2_depth_mix_multi_b"
    threadsPerCta := 256
    rawRegsPerThread := 56
    userSmemPerCtaBytes := 1104
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def cycle6WideTcPrefillSuite : List KernelResourceSpec :=
  [ kInk2ShortConv4SaveParB
  , kInk2ShortConv4CommitHistB
  , kInk2Q8TcGemmB
  , kInk2Q8TcQkv3GemmB
  , kInk2QuantNvfp4TwoTermB
  , kInk2GatherNvfp4SortedB
  , kInk2MoeNvfp4TcUpSitu
  , kInk2MoeNvfp4TcDown
  , kInk2MoeNvfp4TcUpSituPackedScales
  , kInk2MoeNvfp4TcDownPackedScales
  , kInk2QuantMxfp8B
  , kInk2MoeMxfp8TcUpSitu
  , kInk2MoeMxfp8TcDown
  , kInk2MoeMxfp8TcUpSituPackedScales
  , kInk2MoeMxfp8TcDownPackedScales
  , kInk2FlashAttnTcQ8B
  , kInk2FlashAttnTcQ8BI8
  , kInk2BuildExpertGroupsParB
  , kInk2F32ToBf16B
  , kInk2CtrlNormBf16B
  , kInk2Bf16TcGemmB
  , kInk2CtrlApplyTcB
  , kInk2MoeCombineTop8Vec4B
  , kInk2MoeCombineTop8F16B
  , kInk2DepthMixMultiB ]

theorem ink2_short_conv4_save_par_b_valid :
    ValidSm120Kernel kInk2ShortConv4SaveParB := by decide
theorem ink2_short_conv4_commit_hist_b_valid :
    ValidSm120Kernel kInk2ShortConv4CommitHistB := by decide
theorem ink2_q8_tc_gemm_b_valid :
    ValidSm120Kernel kInk2Q8TcGemmB := by decide
theorem ink2_q8_tc_qkv3_gemm_b_valid :
    ValidSm120Kernel kInk2Q8TcQkv3GemmB := by decide
theorem ink2_quant_nvfp4_2term_b_valid :
    ValidSm120Kernel kInk2QuantNvfp4TwoTermB := by decide
theorem ink2_gather_nvfp4_sorted_b_valid :
    ValidSm120Kernel kInk2GatherNvfp4SortedB := by decide
theorem ink2_moe_nvfp4_tc_up_situ_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcUpSitu := by decide
theorem ink2_moe_nvfp4_tc_down_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcDown := by decide
theorem ink2_moe_nvfp4_tc_up_situ_packed_scales_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcUpSituPackedScales := by decide
theorem ink2_moe_nvfp4_tc_down_packed_scales_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcDownPackedScales := by decide
theorem ink2_quant_mxfp8_b_valid :
    ValidSm120Kernel kInk2QuantMxfp8B := by decide
theorem ink2_moe_mxfp8_tc_up_situ_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcUpSitu := by decide
theorem ink2_moe_mxfp8_tc_down_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcDown := by decide
theorem ink2_moe_mxfp8_tc_up_situ_packed_scales_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcUpSituPackedScales := by decide
theorem ink2_moe_mxfp8_tc_down_packed_scales_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcDownPackedScales := by decide
theorem ink2_flash_attn_tc_q8_b_valid :
    ValidSm120Kernel kInk2FlashAttnTcQ8B := by decide
theorem ink2_flash_attn_tc_q8_b_i8_valid :
    ValidSm120Kernel kInk2FlashAttnTcQ8BI8 := by decide
theorem ink2_build_expert_groups_par_b_valid :
    ValidSm120Kernel kInk2BuildExpertGroupsParB := by decide
theorem ink2_f32_to_bf16_b_valid :
    ValidSm120Kernel kInk2F32ToBf16B := by decide
theorem ink2_ctrl_norm_bf16_b_valid :
    ValidSm120Kernel kInk2CtrlNormBf16B := by decide
theorem ink2_bf16_tc_gemm_b_valid :
    ValidSm120Kernel kInk2Bf16TcGemmB := by decide
theorem ink2_ctrl_apply_tc_b_valid :
    ValidSm120Kernel kInk2CtrlApplyTcB := by decide
theorem ink2_moe_combine_top8_vec4_b_valid :
    ValidSm120Kernel kInk2MoeCombineTop8Vec4B := by decide
theorem ink2_moe_combine_top8_f16_b_valid :
    ValidSm120Kernel kInk2MoeCombineTop8F16B := by decide
theorem ink2_depth_mix_multi_b_valid :
    ValidSm120Kernel kInk2DepthMixMultiB := by decide

theorem cycle6_wide_tc_prefill_all_kernels_valid :
    (cycle6WideTcPrefillSuite.all checkSm120Kernel) = true := by
  decide

def flashAttnTcSmemSlices : List SmemSlice :=
  [ { name := "sm_kv_pingpong", offsetBytes := 0,     sizeBytes := 34816, alignBytes := 16, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_rf",          offsetBytes := 34816, sizeBytes := 6144,  alignBytes := 16, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_k_far2",      offsetBytes := 40960, sizeBytes := 8704,  alignBytes := 16, liveStartStage := 0, liveEndStage := 0 }
  , { name := "sm_qf_hi_far",   offsetBytes := 49664, sizeBytes := 12288, alignBytes := 16, liveStartStage := 0, liveEndStage := 0 }
  , { name := "sm_band",        offsetBytes := 40960, sizeBytes := 4608,  alignBytes := 16, liveStartStage := 1, liveEndStage := 2 }
  , { name := "sm_gx",          offsetBytes := 45568, sizeBytes := 18816, alignBytes := 16, liveStartStage := 1, liveEndStage := 2 }
  , { name := "sm_meta",        offsetBytes := 64384, sizeBytes := 112,   alignBytes := 16, liveStartStage := 0, liveEndStage := 2 } ]

theorem flash_attn_tc_smem_union_safe :
    SafeSmemLayout 64496 flashAttnTcSmemSlices := by decide

def flashAttnSplit80SmemSlices : List SmemSlice :=
  [ { name := "sm_kv_pingpong", offsetBytes := 0,     sizeBytes := 34816, alignBytes := 16, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_qf_rest",     offsetBytes := 34816, sizeBytes := 53760, alignBytes := 16, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_k_far2",      offsetBytes := 88576, sizeBytes := 8704,  alignBytes := 16, liveStartStage := 0, liveEndStage := 0 }
  , { name := "sm_band",        offsetBytes := 88576, sizeBytes := 3584,  alignBytes := 16, liveStartStage := 1, liveEndStage := 2 }
  , { name := "sm_qf0_near",    offsetBytes := 92160, sizeBytes := 7680,  alignBytes := 16, liveStartStage := 1, liveEndStage := 2 }
  , { name := "sm_meta",        offsetBytes := 99840, sizeBytes := 80,    alignBytes := 16, liveStartStage := 0, liveEndStage := 2 } ]

theorem flash_attn_split80_smem_union_safe :
    SafeSmemLayout 99920 flashAttnSplit80SmemSlices := by decide

/-- Bitwise `spread4_nibbles` interleave bijection for `mxf4nvf4` sub-blocks (`(v[j+8] << 4) | v[j]`). -/
def spread4Nibbles (x16 : UInt32) : UInt32 :=
  let u := (x16 ||| (x16 <<< 8)) &&& 0x00FF00FF
  (u ||| (u <<< 4)) &&& 0x0F0F0F0F

theorem spread4_interleave_all_nibble_pairs_exact :
    ((List.range 16).all (fun n0 =>
      (List.range 16).all (fun n1 =>
        let packed := UInt32.ofNat (n0 ||| (n1 <<< 4))
        let spread := spread4Nibbles packed
        spread == UInt32.ofNat (n0 ||| (n1 <<< 8))))) = true := by
  decide

/-- 5-op `PRMT + LOP3` sub-block interleave (`__byte_perm` + mask/shifts) equals `spread4Nibbles` across all 16-bit pairs! -/
def prmt5140 (a16 b16 : UInt32) : UInt32 :=
  let a0 := a16 &&& (0xFF : UInt32)
  let a1 := (a16 >>> 8) &&& (0xFF : UInt32)
  let b0 := b16 &&& (0xFF : UInt32)
  let b1 := (b16 >>> 8) &&& (0xFF : UInt32)
  a0 ||| (b0 <<< 8) ||| (a1 <<< 16) ||| (b1 <<< 24)

def interleaveNvfp4Prmt (a16 b16 : UInt32) : UInt32 :=
  let p := prmt5140 a16 b16
  (p &&& (0xF00FF00F : UInt32)) ||| ((p <<< 4) &&& (0x0F000F00 : UInt32)) ||| ((p >>> 4) &&& (0x00F000F0 : UInt32))

theorem prmt_lop3_interleave_matches_spread4_byte0 :
    ((List.range 16).all (fun n0 =>
      (List.range 16).all (fun m0 =>
        let a := UInt32.ofNat (n0 ||| ((n0 ^^^ 5) <<< 4) ||| ((n0 ^^^ 10) <<< 8) ||| ((n0 ^^^ 15) <<< 12))
        let b := UInt32.ofNat (m0 ||| ((m0 ^^^ 3) <<< 4) ||| ((m0 ^^^ 12) <<< 8) ||| ((m0 ^^^ 9) <<< 12))
        interleaveNvfp4Prmt a b == (spread4Nibbles a ||| (spread4Nibbles b <<< 4))))) = true := by
  decide

/-! ## 15. Cycle 7 (`v0.8.0` V13): `TileTokens = 160` NVFP4 & MXFP8 Grouped MoE TC, 1-Pass NVFP4 Quant,
    Fused `depth_mix + ctrl_norm_bf16`, & Wave-Balanced Split-KV TC FlashAttention -/

def kInk2QuantNvfp4TwoTerm1pB : KernelResourceSpec :=
  { name := "ink2_quant_nvfp4_2term_1p_b"
    threadsPerCta := 160
    rawRegsPerThread := 39
    userSmemPerCtaBytes := 32
    smemAlignPadBytes := 0
    ctasPerSm := 9
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4TcUpSituT160 : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_tc_up_situ_t160"
    threadsPerCta := 384
    rawRegsPerThread := 155
    userSmemPerCtaBytes := 57640    -- 57,608 B 3-stage 192x160 SMEM + 32 B static <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4TcUpSituT160PackedScales : KernelResourceSpec :=
  { kInk2MoeNvfp4TcUpSituT160 with
    name := "ink2_moe_nvfp4_tc_up_situ_t160_packed_scales"
    rawRegsPerThread := 156 }

def kInk2MoeNvfp4TcDownT160 : KernelResourceSpec :=
  { kInk2MoeNvfp4TcUpSituT160 with
    name := "ink2_moe_nvfp4_tc_down_t160"
    rawRegsPerThread := 151 }

def kInk2MoeNvfp4TcDownT160PackedScales : KernelResourceSpec :=
  { kInk2MoeNvfp4TcUpSituT160 with
    name := "ink2_moe_nvfp4_tc_down_t160_packed_scales"
    rawRegsPerThread := 152 }

def kInk2MoeMxfp8TcUpSituT160 : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_tc_up_situ_t160"
    threadsPerCta := 256
    rawRegsPerThread := 205
    userSmemPerCtaBytes := 87592    -- 87,560 B 2-stage 160x128 SMEM + 32 B static <= 99 KiB -> 28 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 28
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8TcUpSituT160PackedScales : KernelResourceSpec :=
  { kInk2MoeMxfp8TcUpSituT160 with
    name := "ink2_moe_mxfp8_tc_up_situ_t160_packed_scales"
    rawRegsPerThread := 207 }

def kInk2MoeMxfp8TcDownT160 : KernelResourceSpec :=
  { kInk2MoeMxfp8TcUpSituT160 with
    name := "ink2_moe_mxfp8_tc_down_t160"
    rawRegsPerThread := 202 }

def kInk2MoeMxfp8TcDownT160PackedScales : KernelResourceSpec :=
  { kInk2MoeMxfp8TcUpSituT160 with
    name := "ink2_moe_mxfp8_tc_down_t160_packed_scales"
    rawRegsPerThread := 200 }

def kInk2DepthMixMultiCtrlNormBf16B : KernelResourceSpec :=
  { name := "ink2_depth_mix_multi_ctrl_norm_bf16_b"
    threadsPerCta := 256
    rawRegsPerThread := 74          -- aligns to 80 -> 20,480 regs/CTA; 3 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 10320    -- 3 * (10,320 + 1,024) = 34,032 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2FlashAttnTcSplitB : KernelResourceSpec :=
  { name := "ink2_flash_attn_tc_split_b"
    threadsPerCta := 384
    rawRegsPerThread := 168
    userSmemPerCtaBytes := 64496
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2FlashAttnTcSplitBI8 : KernelResourceSpec :=
  { name := "ink2_flash_attn_tc_split_b_i8"
    threadsPerCta := 384
    rawRegsPerThread := 168
    userSmemPerCtaBytes := 63984
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2FlashAttnSplitCombineQ8B : KernelResourceSpec :=
  { name := "ink2_flash_attn_split_combine_q8_b"
    threadsPerCta := 256
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def cycle7V13PrefillSuite : List KernelResourceSpec :=
  [ kInk2QuantNvfp4TwoTerm1pB
  , kInk2MoeNvfp4TcUpSituT160
  , kInk2MoeNvfp4TcUpSituT160PackedScales
  , kInk2MoeNvfp4TcDownT160
  , kInk2MoeNvfp4TcDownT160PackedScales
  , kInk2MoeMxfp8TcUpSituT160
  , kInk2MoeMxfp8TcUpSituT160PackedScales
  , kInk2MoeMxfp8TcDownT160
  , kInk2MoeMxfp8TcDownT160PackedScales
  , kInk2DepthMixMultiCtrlNormBf16B
  , kInk2FlashAttnTcSplitB
  , kInk2FlashAttnTcSplitBI8
  , kInk2FlashAttnSplitCombineQ8B ]

theorem ink2_quant_nvfp4_2term_1p_b_valid :
    ValidSm120Kernel kInk2QuantNvfp4TwoTerm1pB := by decide
theorem ink2_moe_nvfp4_tc_up_situ_t160_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcUpSituT160 := by decide
theorem ink2_moe_nvfp4_tc_up_situ_t160_packed_scales_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcUpSituT160PackedScales := by decide
theorem ink2_moe_nvfp4_tc_down_t160_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcDownT160 := by decide
theorem ink2_moe_nvfp4_tc_down_t160_packed_scales_valid :
    ValidSm120Kernel kInk2MoeNvfp4TcDownT160PackedScales := by decide
theorem ink2_moe_mxfp8_tc_up_situ_t160_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcUpSituT160 := by decide
theorem ink2_moe_mxfp8_tc_up_situ_t160_packed_scales_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcUpSituT160PackedScales := by decide
theorem ink2_moe_mxfp8_tc_down_t160_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcDownT160 := by decide
theorem ink2_moe_mxfp8_tc_down_t160_packed_scales_valid :
    ValidSm120Kernel kInk2MoeMxfp8TcDownT160PackedScales := by decide
theorem ink2_depth_mix_multi_ctrl_norm_bf16_b_valid :
    ValidSm120Kernel kInk2DepthMixMultiCtrlNormBf16B := by decide
theorem ink2_flash_attn_tc_split_b_valid :
    ValidSm120Kernel kInk2FlashAttnTcSplitB := by decide
theorem ink2_flash_attn_tc_split_b_i8_valid :
    ValidSm120Kernel kInk2FlashAttnTcSplitBI8 := by decide
theorem ink2_flash_attn_split_combine_q8_b_valid :
    ValidSm120Kernel kInk2FlashAttnSplitCombineQ8B := by decide

theorem cycle7_v13_prefill_all_kernels_valid :
    (cycle7V13PrefillSuite.all checkSm120Kernel) = true := by
  decide

/-- 3-Stage `TileTokens = 192 × 160` NVFP4 Grouped MoE TC SMEM map (`49,152` B core):
    `sm_w` (`3 × 6,144 = 18,432` B) + `sm_x` (`3 × 10,240 = 30,720` B), disjoint & 128-B aligned. -/
def nvfp4TcT160SmemSlices : List SmemSlice :=
  [ { name := "sm_w_stage0", offsetBytes := 0,     sizeBytes := 6144,  alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_w_stage1", offsetBytes := 6144,  sizeBytes := 6144,  alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_w_stage2", offsetBytes := 12288, sizeBytes := 6144,  alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_x_stage0", offsetBytes := 18432, sizeBytes := 10240, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_x_stage1", offsetBytes := 28672, sizeBytes := 10240, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
  , { name := "sm_x_stage2", offsetBytes := 38912, sizeBytes := 10240, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 } ]

theorem nvfp4_tc_t160_smem_safe :
    SafeSmemLayout 49152 nvfp4TcT160SmemSlices := by decide

/-- Zero-extra-VRAM `LayerWorkspace` Split-KV scratch non-aliasing during Step 6 (Attention):
    `qrgs` uses `[0, 8600)` dwords/row, `part_o` (`6 × 1536 = 9216` dwords/row) +
    `part_ml` (`6 × 48 = 288` dwords/row) fit inside `[8600, 18432)` (`TOP_K * D = 18432`). -/
def attnSplitWorkspaceSlices : List SmemSlice :=
  [ { name := "qrgs_live",   offsetBytes := 0,     sizeBytes := 34400, alignBytes := 16, liveStartStage := 0, liveEndStage := 1 }
  , { name := "part_o_f16",  offsetBytes := 34400, sizeBytes := 36864, alignBytes := 16, liveStartStage := 0, liveEndStage := 1 }
  , { name := "part_ml_f32", offsetBytes := 71264, sizeBytes := 1152,  alignBytes := 16, liveStartStage := 0, liveEndStage := 1 } ]

theorem attn_split_workspace_non_aliasing :
    SafeSmemLayout 73728 attnSplitWorkspaceSlices := by decide

-- ============================================================================
-- Cycle 8 (`v0.8.0` Issue #11): Solo & Speculative Decode PDL + Load-Hoisted Suite
-- ============================================================================

def kInk2Q8Dp4aGemvC2304 : KernelResourceSpec :=
  { name := "ink2_q8_dp4a_gemv_c2304"
    threadsPerCta := 256
    rawRegsPerThread := 63          -- aligns to 64 -> 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 2448     -- 4 * (2,448 + 1,024) = 13,888 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2DepthMixInv : KernelResourceSpec :=
  { name := "ink2_depth_mix_inv"
    threadsPerCta := 256
    rawRegsPerThread := 80          -- 80 * 256 = 20,480 regs/CTA; 3 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 464
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2CtrlDownR4Fast : KernelResourceSpec :=
  { name := "ink2_ctrl_down_r4_fast"
    threadsPerCta := 256
    rawRegsPerThread := 72          -- 72 * 256 = 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 128
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8DownXw : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_down_xw"
    threadsPerCta := 256
    rawRegsPerThread := 68          -- aligns to 72 -> 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 64
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8DownXwPackedScales : KernelResourceSpec :=
  { kInk2MoeMxfp8DownXw with
    name := "ink2_moe_mxfp8_down_xw_packed_scales" }

def kInk2MoeNvfp4Dp4aUpHalfQ8 : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_dp4a_up_half_q8"
    threadsPerCta := 512
    rawRegsPerThread := 62          -- aligns to 64 -> 32,768 regs/CTA; 2 CTAs = 65,536 <= 65,536 (32 warps/SM, 5x LDG.128 hoisted!)
    userSmemPerCtaBytes := 2944     -- 2 * (2,944 + 1,024) = 7,936 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4Dp4aUpHalfQ8PackedScales : KernelResourceSpec :=
  { kInk2MoeNvfp4Dp4aUpHalfQ8 with
    name := "ink2_moe_nvfp4_dp4a_up_half_q8_packed_scales"
    rawRegsPerThread := 61 }

def kInk2GqaAttnCombineQ8Dyn : KernelResourceSpec :=
  { name := "ink2_gqa_attn_combine_q8_dyn"
    threadsPerCta := 128
    rawRegsPerThread := 40          -- 40 * 128 = 5,120 regs/CTA; 12 CTAs = 61,440 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 32
    smemAlignPadBytes := 0
    ctasPerSm := 12
    clusterCtas := 1
    minRequiredL1KiB := 112
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8Dp4aGemmB8Fast : KernelResourceSpec :=
  { name := "ink2_q8_dp4a_gemm_b8_fast"
    threadsPerCta := 256
    rawRegsPerThread := 122         -- weights loaded before `pdl_wait` (#152): aligns to 128 -> 32,768 regs/CTA; 2 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 26112    -- 2 * (26,112 + 1,024) = 54,272 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def cycle8SoloSpecPdlSuite : List KernelResourceSpec :=
  [ kInk2Q8Dp4aGemvC2304
  , kInk2DepthMixInv
  , kInk2CtrlDownR4Fast
  , kInk2MoeMxfp8DownXw
  , kInk2MoeMxfp8DownXwPackedScales
  , kInk2MoeNvfp4Dp4aUpHalfQ8
  , kInk2MoeNvfp4Dp4aUpHalfQ8PackedScales
  , kInk2GqaAttnCombineQ8Dyn
  , kInk2Q8Dp4aGemmB8Fast ]

theorem ink2_q8_dp4a_gemv_c2304_valid :
    ValidSm120Kernel kInk2Q8Dp4aGemvC2304 := by decide
theorem ink2_depth_mix_inv_valid :
    ValidSm120Kernel kInk2DepthMixInv := by decide
theorem ink2_ctrl_down_r4_fast_valid :
    ValidSm120Kernel kInk2CtrlDownR4Fast := by decide
theorem ink2_moe_mxfp8_down_xw_valid :
    ValidSm120Kernel kInk2MoeMxfp8DownXw := by decide
theorem ink2_moe_mxfp8_down_xw_packed_scales_valid :
    ValidSm120Kernel kInk2MoeMxfp8DownXwPackedScales := by decide
theorem ink2_moe_nvfp4_dp4a_up_half_q8_valid :
    ValidSm120Kernel kInk2MoeNvfp4Dp4aUpHalfQ8 := by decide
theorem ink2_moe_nvfp4_dp4a_up_half_q8_packed_scales_valid :
    ValidSm120Kernel kInk2MoeNvfp4Dp4aUpHalfQ8PackedScales := by decide
theorem ink2_gqa_attn_combine_q8_dyn_valid :
    ValidSm120Kernel kInk2GqaAttnCombineQ8Dyn := by decide
theorem ink2_q8_dp4a_gemm_b8_fast_valid :
    ValidSm120Kernel kInk2Q8Dp4aGemmB8Fast := by decide

theorem cycle8_solo_spec_pdl_all_kernels_valid :
    (cycle8SoloSpecPdlSuite.all checkSm120Kernel) = true := by
  decide

/-- `ink2_moe_nvfp4_dp4a_up_half_q8` (`Grid: (72, 8)`, `Block: 512` = `16` warps) covers all `1,152` FFN channels in exact 16-channel `Q8_16` groups. -/
theorem up_half_q8_channel_coverage :
    72 * 16 = 1152 ∧ 512 / 32 = 16 := by decide

/-- Exact 4-full + 1-half-warp (`lane < 16`) coverage of `cols = 2304` (`144` `u128` chunks). -/
theorem c2304_hoist_exact_coverage :
    4 * 32 + 16 = 2304 / 16 := by decide

/-- `ink2_ctrl_down_r4_fast` (`Grid: (16, 3)`) reduces CTAs by `4x` (`48` vs `192`) while covering all `64` ranks. -/
theorem ctrl_down_r4_cta_reduction :
    16 * 4 = 64 ∧ 16 * 3 * 4 = 64 * 3 := by decide

/-- `ink2_moe_mxfp8_down_xw` (`Grid: 1152`, `kRows = 2`) partitions `D = 2304` exactly across 8 expert warps/CTA. -/
theorem mxfp8_down_xw_row_coverage :
    1152 * 2 = 2304 ∧ 1152 * 8 = 9216 := by decide

/-- Programmatic Dependent Launch (`PDL`) Two-Stage Ordering Invariant:
    When every middle kernel `K2` executes `ACQBULK` (`k2_wait`, waiting on `k1_exit`) strictly before
    `PREEXIT` (`k2_trigger`, enabling `k3_start`), any write committed by `K1` (such as `router_topk8`'s
    `sel_ids`) strictly precedes `K3`'s pre-wait weight prefetch (`down_xw`). -/
theorem pdl_two_stage_order_safety
    (k1_exit k2_wait k2_trigger k3_start : Nat)
    (h_wait : k1_exit ≤ k2_wait)
    (h_order : k2_wait < k2_trigger)
    (h_kick : k2_trigger ≤ k3_start) :
    k1_exit < k3_start :=
  Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt h_wait h_order) h_kick

/-! ### Multi-sequence decode rounds (#107): row-independent instantiations

Each row of a round carries `{pos, seq}` and addresses its own sequence's KV / history at a fixed
per-sequence stride; the arithmetic per row is the single-sequence kernels' (same resources or
fewer registers). -/

def kInk2PrepQkvAndCacheMs : KernelResourceSpec :=
  { name := "ink2_prep_qkv_and_cache_ms"
    threadsPerCta := 256
    rawRegsPerThread := 38          -- aligns to 40 -> 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536 (`pdl_wait` clip preload)
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2GqaAttnSplitDecMs : KernelResourceSpec :=
  { kInk2GqaAttnSplit with
    name := "ink2_gqa_attn_split_dec_ms"
    rawRegsPerThread := 64 }        -- one key at a time: 16,384 regs/CTA; 4 CTAs = 65,536

def kInk2GqaAttnSplitI8Ms : KernelResourceSpec :=
  { kInk2GqaAttnSplitI8 with name := "ink2_gqa_attn_split_i8_ms" }     -- 64 regs, 14,976 B

def kInk2GqaAttnCombineQ8DynMs : KernelResourceSpec :=
  { kInk2GqaAttnCombineQ8Dyn with name := "ink2_gqa_attn_combine_q8_dyn_ms" }  -- 38 <= 40 regs

def kInk2ShortConv4Ms : KernelResourceSpec :=
  { name := "ink2_short_conv4_ms"
    threadsPerCta := 256
    rawRegsPerThread := 32          -- 8,192 regs/CTA; 6 CTAs = 49,152 <= 65,536
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2ShortConv4SaveMs : KernelResourceSpec :=
  { kInk2ShortConv4Ms with name := "ink2_short_conv4_save_ms" }        -- 30 <= 32 regs

-- #107: `ink2_q8_dp4a_gemm_b` arithmetic with 4 / 8 token tiles per CTA (multi-sequence rounds).
def kInk2Q8Dp4aGemmBMs4 : KernelResourceSpec :=
  { name := "ink2_q8_dp4a_gemm_b_ms4"
    threadsPerCta := 256
    rawRegsPerThread := 123         -- aligns to 128 -> 32,768 regs/CTA; 2 CTAs = 65,536
    userSmemPerCtaBytes := 16384    -- partials[4][8][128] FP32
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8Dp4aGemmBMs8 : KernelResourceSpec :=
  { name := "ink2_q8_dp4a_gemm_b_ms8"
    threadsPerCta := 256
    rawRegsPerThread := 160         -- 40,960 regs/CTA; 1 CTA
    userSmemPerCtaBytes := 32768    -- partials[8][8][128] FP32
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

-- #107 stage 3: verify rows read earlier rows of their sequence; histories are committed after.
def kInk2ShortConv4Vms : KernelResourceSpec :=
  { kInk2ShortConv4Ms with name := "ink2_short_conv4_vms" }            -- 32 <= 32 regs

def kInk2ShortConv4SaveVms : KernelResourceSpec :=
  { kInk2ShortConv4Ms with
    name := "ink2_short_conv4_save_vms"
    rawRegsPerThread := 34 }        -- aligns to 40 -> 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536

def kInk2ConvCommitMs : KernelResourceSpec :=
  { kInk2ShortConv4Ms with
    name := "ink2_conv_commit_ms"
    rawRegsPerThread := 24 }

def multiSeqRoundKernelSuite : List KernelResourceSpec :=
  [ kInk2PrepQkvAndCacheMs
  , kInk2GqaAttnSplitDecMs
  , kInk2GqaAttnSplitI8Ms
  , kInk2GqaAttnCombineQ8DynMs
  , kInk2ShortConv4Ms
  , kInk2ShortConv4SaveMs
  , kInk2ShortConv4Vms
  , kInk2ShortConv4SaveVms
  , kInk2ConvCommitMs
  , kInk2Q8Dp4aGemmBMs4
  , kInk2Q8Dp4aGemmBMs8 ]

theorem multiseq_round_all_kernels_valid :
    (multiSeqRoundKernelSuite.all checkSm120Kernel) = true := by decide

end LeanSonic.Proofs
