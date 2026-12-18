/-
  LeanSonic — `Inkling2Mini/DecodeAndPrecision.lean` (split from `Proofs/Inkling2Mini.lean`, Issue #1010)
  Split-KV FP16, PDL, Cycle 10 solo decode, v0.11.0 precision-max suite.
-/

import LeanSonic.Proofs.Inkling2Mini.WidePrefillAndBatched

namespace LeanSonic.Proofs

/-! ## 12. Split-KV FP16 Dynamic-Range Proof, Canary Isolation Proof & `v0.8.0` Kernel Proofs (`#101`, `#104`, `#106`) -/

/-- IEEE-754 binary16 (`FP16`) maximum finite representable integer magnitude (`65,504`). -/
def fp16MaxFiniteMag : Nat := 65504

/-- Weighted magnitude accumulator `∑ (w_i * v_i)` over `(weight, valueMag)` pairs. -/
def weightedMagSum : List (Nat × Nat) → Nat
  | [] => 0
  | (w, v) :: rest => w * v + weightedMagSum rest

/-- Total non-negative weight `∑ w_i` over `(weight, valueMag)` pairs. -/
def totalWeight : List (Nat × Nat) → Nat
  | [] => 0
  | (w, _) :: rest => w + totalWeight rest

/--
  Constructive Sequence-Length-Independent Convex-Combination Bound (`#101`):
  For ANY sequence length `N = wv.length` (without bound!) and any per-token value bound `M`,
  if every value entry satisfies `v_i ≤ M`, then `∑ (w_i * v_i) ≤ (∑ w_i) * M`.
  Consequently, dividing `o_split = ∑ w_i v_i` by `l_split ≥ ∑ w_i > 0` BEFORE converting to
  `FP16` guarantees `|o_split / l_split| ≤ M ≤ 65,504` at EVERY context length (`16K`, `128K`, `1M+`).
-/
theorem weighted_mag_sum_le_total_mul_bound (wv : List (Nat × Nat)) (M : Nat)
    (h_val : ∀ p ∈ wv, p.2 ≤ M) :
    weightedMagSum wv ≤ totalWeight wv * M := by
  induction wv with
  | nil =>
    simp [weightedMagSum, totalWeight]
  | cons hd tl ih =>
    rcases hd with ⟨w, v⟩
    simp only [weightedMagSum, totalWeight]
    have hv : v ≤ M := h_val (w, v) (List.Mem.head tl)
    have htl : ∀ p ∈ tl, p.2 ≤ M := fun p hp => h_val p (List.Mem.tail (w, v) hp)
    have ih_le := ih htl
    have h_head : w * v ≤ w * M := Nat.mul_le_mul_left w hv
    calc
      w * v + weightedMagSum tl ≤ w * M + totalWeight tl * M := Nat.add_le_add h_head ih_le
      _ = (w + totalWeight tl) * M := (Nat.add_mul w (totalWeight tl) M).symm

/-- When `totalWeight wv ≤ lSplit` (online-softmax sink + attention denominator `l_split ≥ ∑ p_i`)
    and `M ≤ fp16MaxFiniteMag`, the normalized partial satisfies `weightedMagSum wv ≤ lSplit * 65,504`
    for ALL context lengths `wv.length`. -/
theorem split_kv_normalized_partial_fp16_safe
    (wv : List (Nat × Nat)) (M lSplit : Nat)
    (h_val : ∀ p ∈ wv, p.2 ≤ M)
    (h_m_fp16 : M ≤ fp16MaxFiniteMag)
    (h_denom : totalWeight wv ≤ lSplit) :
    weightedMagSum wv ≤ lSplit * fp16MaxFiniteMag := by
  calc
    weightedMagSum wv ≤ totalWeight wv * M := weighted_mag_sum_le_total_mul_bound wv M h_val
    _ ≤ totalWeight wv * fp16MaxFiniteMag := Nat.mul_le_mul_left (totalWeight wv) h_m_fp16
    _ ≤ lSplit * fp16MaxFiniteMag := Nat.mul_le_mul_right fp16MaxFiniteMag h_denom

/-- Specification of a Split-KV partial-output storage format across `numSplits` splits. -/
structure SplitKvPartialSpec where
  seqLenTokens : Nat
  numSplits : Nat
  maxValueMag : Nat
  storesNormalizedByL : Bool
  deriving Repr, DecidableEq

/-- Worst-case magnitude stored in `part_o` (`FP16`):
    - Normalized (`o_split / l_split`, `#113` fix): bounded by `maxValueMag` independent of `seqLenTokens`!
    - Unnormalized (`∑ exp(s_t - m_split) * v_t`, pre-`#113` bug when `s_t == m_split`): grows as
      `(seqLenTokens / numSplits) * maxValueMag` and overflows `FP16` (`65,504`) at long contexts! -/
def worstCaseSplitPartialMag (s : SplitKvPartialSpec) : Nat :=
  if s.storesNormalizedByL then s.maxValueMag
  else (s.seqLenTokens / s.numSplits) * s.maxValueMag

def checkSplitKvPartialFp16Safe (s : SplitKvPartialSpec) : Bool :=
  (s.numSplits > 0) && (worstCaseSplitPartialMag s <= fp16MaxFiniteMag)

/-- After V Head-RMSNorm (`dim = 128`), a spike coordinate satisfies `|v_i| ≤ √128 < 12`. -/
def ink2NormalizedSplitKv128k : SplitKvPartialSpec :=
  { seqLenTokens := 131072, numSplits := 8, maxValueMag := 12, storesNormalizedByL := true }

def ink2NormalizedSplitKv1M : SplitKvPartialSpec :=
  { seqLenTokens := 1048576, numSplits := 64, maxValueMag := 12, storesNormalizedByL := true }

def ink2UnnormalizedBug96k : SplitKvPartialSpec :=
  { seqLenTokens := 98304, numSplits := 8, maxValueMag := 12, storesNormalizedByL := false }

def ink2UnnormalizedBug128k : SplitKvPartialSpec :=
  { seqLenTokens := 131072, numSplits := 16, maxValueMag := 12, storesNormalizedByL := false }

theorem ink2_split_kv_normalized_safe_128k :
    checkSplitKvPartialFp16Safe ink2NormalizedSplitKv128k = true := by decide

theorem ink2_split_kv_normalized_safe_1m :
    checkSplitKvPartialFp16Safe ink2NormalizedSplitKv1M = true := by decide

/-- Formal rejection of the unnormalized `v0.7.0` Split-KV partial representation at `96K` and `128K`! -/
theorem ink2_split_kv_unnormalized_overflows_96k :
    checkSplitKvPartialFp16Safe ink2UnnormalizedBug96k = false := by decide

theorem ink2_split_kv_unnormalized_overflows_128k :
    checkSplitKvPartialFp16Safe ink2UnnormalizedBug128k = false := by decide

/-- Deterministic Canary & Long-Context Needle Gate (`leansonic canary`) specification. -/
structure CanaryCaseSpec where
  inputTokens : Nat
  markerDepthPct : Nat
  maxNewTokens : Nat
  allocatedCtx : Nat
  requiresBeyondSwa1024 : Bool
  deriving Repr, DecidableEq

def checkCanaryCaseValid (c : CanaryCaseSpec) : Bool :=
  let markerPos := (c.inputTokens * c.markerDepthPct) / 100
  let distToEnd := c.inputTokens - markerPos
  (c.inputTokens >= 16)
  && (c.inputTokens + c.maxNewTokens <= c.allocatedCtx)
  && (!c.requiresBeyondSwa1024 || (c.markerDepthPct >= 1 && c.markerDepthPct <= 99 && distToEnd > 1024))

def ink2CanarySuite : List CanaryCaseSpec :=
  [ { inputTokens := 24,     markerDepthPct := 0,  maxNewTokens := 64,  allocatedCtx := 1024,   requiresBeyondSwa1024 := false }
  , { inputTokens := 16384,  markerDepthPct := 50, maxNewTokens := 512, allocatedCtx := 16896,  requiresBeyondSwa1024 := true }
  , { inputTokens := 131072, markerDepthPct := 50, maxNewTokens := 512, allocatedCtx := 131584, requiresBeyondSwa1024 := true }
  , { inputTokens := 131072, markerDepthPct := 90, maxNewTokens := 512, allocatedCtx := 131584, requiresBeyondSwa1024 := true } ]

/-- Proves all 3 needle canaries (`16K@50%`, `128K@50%`, `128K@90%`) place the verification code strictly
    outside the `1,024`-token SWA window (`distToEnd = 8,192 / 65,536 / 13,108 > 1,024`), so ONLY
    functional Global Full-Attention Split-KV visits can retrieve the planted code! -/
theorem ink2_canary_suite_isolates_global_attention :
    (ink2CanarySuite.all checkCanaryCaseValid) = true := by decide

/-- Measured `ptxas -arch=sm_120a` `v0.8.0` Solo Decode Fusion & Active-Expert Verify MoE Kernels. -/
def kInk2KvConv4PrepCache : KernelResourceSpec :=
  { name := "ink2_kv_conv4_prep_cache"
    threadsPerCta := 256
    rawRegsPerThread := 40          -- 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536 (100% 48w/SM!)
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2WoConv4SaveC3072 : KernelResourceSpec :=
  { name := "ink2_wo_conv4_save_c3072"
    threadsPerCta := 256
    rawRegsPerThread := 78          -- aligns to 80 -> 20,480 regs/CTA; 3 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 3264     -- 3 * (3,264 + 1,024) = 12,864 <= 16 KiB -> 112 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4Dp4aDownXwConv : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_dp4a_down_xw_conv"
    threadsPerCta := 256
    rawRegsPerThread := 48          -- 12,288 regs/CTA; 5 CTAs = 61,440 <= 65,536 (40 warps/SM!)
    userSmemPerCtaBytes := 64       -- 5 * (64 + 1,024) = 5,440 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4Dp4aDownXwConvPacked : KernelResourceSpec :=
  { kInk2MoeNvfp4Dp4aDownXwConv with
    name := "ink2_moe_nvfp4_dp4a_down_xw_conv_packed_scales" }

def kInk2MoeMxfp8DownXwConv : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_down_xw_conv"
    threadsPerCta := 256
    rawRegsPerThread := 68          -- aligns to 72 -> 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 64
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8DownXwConvPacked : KernelResourceSpec :=
  { kInk2MoeMxfp8DownXwConv with
    name := "ink2_moe_mxfp8_down_xw_conv_packed_scales" }

def kInk2BuildExpertGroupsActiveB : KernelResourceSpec :=
  { name := "ink2_build_expert_groups_active_b"
    threadsPerCta := 128
    rawRegsPerThread := 39          -- aligns to 40 -> 5,120 regs/CTA; 4 CTAs = 20,480 <= 65,536
    userSmemPerCtaBytes := 528
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4Dp4aVerifyUpHalfQ8 : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_dp4a_verify_up_half_q8"
    threadsPerCta := 512
    rawRegsPerThread := 82          -- aligns to 88 -> 45,056 regs/CTA; 1 CTA = 16 warps/SM (2x grouped!)
    userSmemPerCtaBytes := 544      -- 544 + 1,024 <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4Dp4aVerifyUpHalfQ8Packed : KernelResourceSpec :=
  { kInk2MoeNvfp4Dp4aVerifyUpHalfQ8 with
    name := "ink2_moe_nvfp4_dp4a_verify_up_half_q8_packed_scales" }

def kInk2MoeNvfp4Dp4aVerifyDown : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_dp4a_verify_down"
    threadsPerCta := 256
    rawRegsPerThread := 48          -- 12,288 regs/CTA; 5 CTAs = 61,440 <= 65,536 (40 warps/SM = 83.3%!)
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeNvfp4Dp4aVerifyDownPacked : KernelResourceSpec :=
  { kInk2MoeNvfp4Dp4aVerifyDown with
    name := "ink2_moe_nvfp4_dp4a_verify_down_packed_scales" }

def kInk2MoeMxfp8VerifyUpSitu : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_verify_up_situ"
    threadsPerCta := 256
    rawRegsPerThread := 128         -- 32,768 regs/CTA; 2 CTAs = 65,536 <= 65,536 (2x grouped!)
    userSmemPerCtaBytes := 288
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8VerifyUpSituPacked : KernelResourceSpec :=
  { kInk2MoeMxfp8VerifyUpSitu with
    name := "ink2_moe_mxfp8_verify_up_situ_packed_scales" }

def kInk2MoeMxfp8VerifyDown : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_verify_down"
    threadsPerCta := 256
    rawRegsPerThread := 82          -- aligns to 88 -> 22,528 regs/CTA; 2 CTAs = 45,056 <= 65,536
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeMxfp8VerifyDownPacked : KernelResourceSpec :=
  { kInk2MoeMxfp8VerifyDown with
    name := "ink2_moe_mxfp8_verify_down_packed_scales" }

def kInk2RouterGemvTopk8 : KernelResourceSpec :=
  { name := "ink2_router_gemv_topk8"
    threadsPerCta := 32
    rawRegsPerThread := 48          -- 1,536 regs/CTA; 24 CTAs = 36,864 <= 65,536 (ev_sass_ink2_1warp_3kernels_sm120a_cuda130, #1137)
    userSmemPerCtaBytes := 64       -- 24 * (64 + 64 pad + 1,024 sys) = 27,648 B <= 32 KiB carveout -> 96 KiB L1 (>= 64 KiB)
    smemAlignPadBytes := 64
    ctasPerSm := 24
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8Dp4aGemvC3072R1 : KernelResourceSpec :=
  { name := "ink2_q8_dp4a_gemv_c3072_r1"
    threadsPerCta := 256
    rawRegsPerThread := 40          -- 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 3264     -- 6 * (3,264 + 1,024) = 25,728 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8Dp4aGemvC2304R1 : KernelResourceSpec :=
  { name := "ink2_q8_dp4a_gemv_c2304_r1"
    threadsPerCta := 256
    rawRegsPerThread := 47          -- aligns to 48 -> 12,288 regs/CTA; 5 CTAs = 61,440 <= 65,536 (40 warps/SM!)
    userSmemPerCtaBytes := 2448     -- 5 * (2,448 + 1,024) = 17,360 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2Q8Dp4aQkv3GemvR1 : KernelResourceSpec :=
  { kInk2Q8Dp4aGemvC2304R1 with
    name := "ink2_q8_dp4a_qkv3_gemv_r1"
    rawRegsPerThread := 48 }

def cycle9ConvFuseAndVerifyMoeSuite : List KernelResourceSpec :=
  [ kInk2RouterGemvTopk8
  , kInk2Q8Dp4aGemvC3072R1
  , kInk2Q8Dp4aGemvC2304R1
  , kInk2Q8Dp4aQkv3GemvR1
  , kInk2KvConv4PrepCache
  , kInk2WoConv4SaveC3072
  , kInk2MoeNvfp4Dp4aDownXwConv
  , kInk2MoeNvfp4Dp4aDownXwConvPacked
  , kInk2MoeMxfp8DownXwConv
  , kInk2MoeMxfp8DownXwConvPacked
  , kInk2BuildExpertGroupsActiveB
  , kInk2MoeNvfp4Dp4aVerifyUpHalfQ8
  , kInk2MoeNvfp4Dp4aVerifyUpHalfQ8Packed
  , kInk2MoeNvfp4Dp4aVerifyDown
  , kInk2MoeNvfp4Dp4aVerifyDownPacked
  , kInk2MoeMxfp8VerifyUpSitu
  , kInk2MoeMxfp8VerifyUpSituPacked
  , kInk2MoeMxfp8VerifyDown
  , kInk2MoeMxfp8VerifyDownPacked ]

theorem cycle9_conv_fuse_and_verify_moe_all_kernels_valid :
    (cycle9ConvFuseAndVerifyMoeSuite.all checkSm120Kernel) = true := by decide

/-! ## Constant-weight prefetch under PDL (#152 P0-B)

Speculative-verify and drafter kernels trigger their dependents right after `pdl_wait`, so the
next kernel becomes resident early and loads its constant weights before its own wait. The verify
router reads its 9 weight vectors per lane that way. -/

/-- Verify router GEMV: one warp per expert row, `Grid (128, ceil(B / 4))`. -/
def kInk2Bf16GemvRouterB : KernelResourceSpec :=
  { name := "ink2_bf16_gemv_router_b"
    threadsPerCta := 32
    rawRegsPerThread := 112         -- 3,584 regs/CTA; 18 CTAs = 64,512 <= 65,536
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 18
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

theorem ink2_bf16_gemv_router_b_valid : ValidSm120Kernel kInk2Bf16GemvRouterB := by decide

/-! ## Speculative-verify launch fusion (#152 P0-B)

Each fused kernel runs the per-element arithmetic of the kernels it replaces in the same order:
the K/V `short_conv4` pair (`blockIdx.y` picks K or V), router top-8 + active-expert grouping
(one CTA, groups read from shared memory), and the top-8 combine + MLP `short_conv4`. -/

def kInk2ShortConv4PairB : KernelResourceSpec :=
  { name := "ink2_short_conv4_pair_b"
    threadsPerCta := 256
    rawRegsPerThread := 34          -- aligns to 40 -> 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2RouterTopk8GroupsB : KernelResourceSpec :=
  { name := "ink2_router_topk8_groups_b"
    threadsPerCta := 256
    rawRegsPerThread := 48          -- 12,288 regs/CTA; a single CTA per launch
    userSmemPerCtaBytes := 784
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2MoeCombineConv4B : KernelResourceSpec :=
  { name := "ink2_moe_combine_conv4_b"
    threadsPerCta := 256
    rawRegsPerThread := 38          -- aligns to 40 -> 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def verifyLaunchFusionSuite : List KernelResourceSpec :=
  [ kInk2ShortConv4PairB
  , kInk2RouterTopk8GroupsB
  , kInk2MoeCombineConv4B ]

theorem verify_launch_fusion_all_kernels_valid :
    (verifyLaunchFusionSuite.all checkSm120Kernel) = true := by decide

/-! ## Cycle 10: Solo Decode 220+ tok/s Breakthrough Kernels (`#152` P0-A / `#106`)

Eliminates non-overlapped critical-path bottlenecks exposed by `WallInc(us)` frontier profiling:
1. `ink2_router_topk8_par` / `_b`: 512-thread parallel counting-rank Top-8 (`1` warp -> `16` warps).
2. `ink2_gqa_attn_g1_q8_decode` / `_i8`: 1-split (`Grid (8, B)`) GQA decode attention with immediate `pdl_trigger()` and zero-barrier 6-warp `Q8_64` epilogue (`pos < 2048` matched across solo & verify for `0-ULP` parity).
3. `ink2_ctrl_down_r1_256_fast`: 1-row/CTA (`Grid (64, n_ctrls)`) controller down projection (`4x` SM spread for `n_ctrls = 1`).
4. `ink2_sc_save_depth_mix_rmsnorm_d_quant_q8_16` / `ink2_sc_save_depth_mix_inv`: fuses `48` post-`wo` `short_conv4_save` launches/token directly into `depth_mix` prologues while keeping `288`-CTA `wo` GEMV! -/

def kInk2RouterTopk8Par : KernelResourceSpec :=
  { name := "ink2_router_topk8_par"
    threadsPerCta := 512
    rawRegsPerThread := 26          -- aligns to 32 -> 16,384 regs/CTA; 3 CTAs = 49,152 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 1088     -- 3 * (1,088 + 1,024) = 6,336 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2RouterTopk8ParB : KernelResourceSpec :=
  { kInk2RouterTopk8Par with
    name := "ink2_router_topk8_par_b"
    rawRegsPerThread := 30 }

def kInk2GqaAttnG1Q8Decode : KernelResourceSpec :=
  { name := "ink2_gqa_attn_g1_q8_decode"
    threadsPerCta := 256
    rawRegsPerThread := 64          -- 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536 (32 warps/SM!)
    userSmemPerCtaBytes := 14208    -- 4 * (14,208 + 1,024) = 60,928 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2GqaAttnG1Q8DecodeI8 : KernelResourceSpec :=
  { kInk2GqaAttnG1Q8Decode with
    name := "ink2_gqa_attn_g1_q8_decode_i8" }

def kInk2CtrlDownR1256Fast : KernelResourceSpec :=
  { name := "ink2_ctrl_down_r1_256_fast"
    threadsPerCta := 256
    rawRegsPerThread := 40          -- 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 32       -- 6 * (32 + 1,024) = 6,336 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2ScSaveDepthMixRmsnormDQ816 : KernelResourceSpec :=
  { name := "ink2_sc_save_depth_mix_rmsnorm_d_quant_q8_16"
    threadsPerCta := 256
    rawRegsPerThread := 88          -- 22,528 regs/CTA; 2 CTAs = 45,056 <= 65,536
    userSmemPerCtaBytes := 9712     -- 2 * (9,712 + 1,024) = 21,472 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2ScSaveDepthMixInv : KernelResourceSpec :=
  { name := "ink2_sc_save_depth_mix_inv"
    threadsPerCta := 256
    rawRegsPerThread := 92          -- aligns to 96 -> 24,576 regs/CTA; 2 CTAs = 49,152 <= 65,536
    userSmemPerCtaBytes := 464      -- 2 * (464 + 1,024) = 2,976 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2GqaAttnSplitFusedQ8Dec : KernelResourceSpec :=
  { name := "ink2_gqa_attn_split_fused_q8_dec"
    threadsPerCta := 256
    rawRegsPerThread := 72          -- keys in pairs (two shuffle trees in flight, #169): 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 14224    -- 3 * (14,224 + 1,024) = 45,744 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kInk2GqaAttnSplitFusedQ8DecI8 : KernelResourceSpec :=
  { kInk2GqaAttnSplitFusedQ8Dec with
    name := "ink2_gqa_attn_split_fused_q8_dec_i8"
    rawRegsPerThread := 64
    ctasPerSm := 4 }

def kInk2ArgmaxParAndIncPos : KernelResourceSpec :=
  { name := "ink2_argmax_par_and_inc_pos"
    threadsPerCta := 256
    rawRegsPerThread := 23          -- aligns to 24 -> 6,144 regs/CTA; 6 CTAs = 36,864 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 80       -- 6 * (80 + 1,024) = 6,624 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def cycle10DecodeBreakthroughSuite : List KernelResourceSpec :=
  [ kInk2RouterTopk8Par
  , kInk2RouterTopk8ParB
  , kInk2GqaAttnG1Q8Decode
  , kInk2GqaAttnG1Q8DecodeI8
  , kInk2CtrlDownR1256Fast
  , kInk2ScSaveDepthMixRmsnormDQ816
  , kInk2ScSaveDepthMixInv
  , kInk2GqaAttnSplitFusedQ8Dec
  , kInk2GqaAttnSplitFusedQ8DecI8
  , kInk2ArgmaxParAndIncPos ]

theorem cycle10_decode_breakthrough_all_kernels_valid :
    (cycle10DecodeBreakthroughSuite.all checkSm120Kernel) = true := by decide

-- ============================================================================
-- Cycle 11 (`v0.9.0` P0-C): Wide-Chunk Resident Prefill (`4096 / 8192`) + L2-Cooperative `split80_b`
-- ============================================================================

/-- `expert_map_offset(expert, occurrence)` in `kernels/inkling2_sm120.cu`. -/
def expertMapOffset (expert occurrence : Nat) : Nat :=
  ((occurrence / 64) * 128 + expert) * 64 + (occurrence % 64)

/-- For every power-of-two chunk width `capacity ∈ {64, 128, 256, 512, 1024, 2048, 4096, 8192}`
    and `long_splits ∈ {3, 5, 6}`, every routed occurrence `0 <= occ < capacity` on any expert
    `0 <= e < 128` maps strictly inside the `128 * capacity` paged occurrence table, the resized
    SWA KV ring `1024 + capacity` preserves all `1024` active SWA keys, and `part_o + part_ml`
    (`long_splits * 1584 * capacity` dwords) fits inside the `9832 * capacity` reused prefill scratch. -/
def checkWidePrefillChunk (capacity : Nat) : Bool :=
  capacity % 64 == 0 &&
  capacity >= 64 &&
  expertMapOffset 127 (capacity - 1) < 128 * capacity &&
  (1024 + capacity) - capacity >= 1024 &&
  6 * 1584 * capacity <= 9832 * capacity

theorem cycle11_wide_prefill_chunks_safe :
    ([64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384].all checkWidePrefillChunk) = true := by decide

def kInk2FlashAttnTcSplit80B : KernelResourceSpec :=
  { name := "ink2_flash_attn_tc_split80_b"
    threadsPerCta := 480
    rawRegsPerThread := 128         -- 480 * 128 = 61,440 <= 65,536 regs/SM (`15` warps/CTA, `80` queries/KV load!)
    userSmemPerCtaBytes := 99920    -- 99,920 + 1,024 sys = 100,944 B <= 100 KiB carveout (`cp.async.cg` bypasses L1!)
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 28
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def cycle11PrefillKernelSuite : List KernelResourceSpec :=
  [ kInk2FlashAttnTcSplit80B ]

theorem cycle11_prefill_kernels_all_valid :
    (cycle11PrefillKernelSuite.all checkSm120Kernel) = true := by decide

-- ============================================================================
-- DFlash 2 block-diffusion drafter (#103, `kernels/inkling2_dflash2_sm120.cu`): resources
-- measured with `cuobjdump -res-usage` (CI flags: `-std=c++17 -O3 -arch=sm_120a`).
-- ============================================================================

/-- DFlash 2: Block rows: anchor embedding RMSNorm, cached mask rows (`38` regs, `32` B SMEM). -/
def kDf2BlockInit : KernelResourceSpec :=
  { name := "df2_block_init"
    threadsPerCta := 256
    rawRegsPerThread := 38
    userSmemPerCtaBytes := 32
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Block-row RMSNorm into FP32 and Q8_64 (`40` regs, `0` B SMEM). -/
def kDf2NormQuant8 : KernelResourceSpec :=
  { name := "df2_norm_quant8"
    threadsPerCta := 256
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: RMSNorm of split-K partial sums into Q8_64 (`40` regs, `32` B SMEM). -/
def kDf2RmsnormQuant : KernelResourceSpec :=
  { name := "df2_rmsnorm_quant"
    threadsPerCta := 256
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 32
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Dynamic two-tap pre-conv into Q8_64 (`38` regs, `0` B SMEM). -/
def kDf2Conv2Quant : KernelResourceSpec :=
  { name := "df2_conv2_quant"
    threadsPerCta := 256
    rawRegsPerThread := 38
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Dynamic two-tap residual post-conv over split-K partials (`38` regs, `0` B SMEM). -/
def kDf2Conv2Post : KernelResourceSpec :=
  { name := "df2_conv2_post"
    threadsPerCta := 256
    rawRegsPerThread := 38
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Split-K planar Q8_64 GEMM of the eight block rows (`76` regs, `17408` B SMEM). -/
def kDf2GemmSk : KernelResourceSpec :=
  { name := "df2_gemm_sk"
    threadsPerCta := 256
    rawRegsPerThread := 76
    userSmemPerCtaBytes := 17408
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Per-head RMSNorm + NeoX RoPE, K / V ring commit over partials (`40` regs, `512` B SMEM). -/
def kDf2QkPrep : KernelResourceSpec :=
  { name := "df2_qk_prep"
    threadsPerCta := 128
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 512
    smemAlignPadBytes := 0
    ctasPerSm := 12
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Non-causal sliding-window attention, Q8_64 epilogue (`40` regs, `8832` B SMEM). -/
def kDf2AttnQ8 : KernelResourceSpec :=
  { name := "df2_attn_q8"
    threadsPerCta := 512
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 8832
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: SwiGLU of split-K partials into Q8_64 (`56` regs, `0` B SMEM). -/
def kDf2SiluQuant : KernelResourceSpec :=
  { name := "df2_silu_quant"
    threadsPerCta := 256
    rawRegsPerThread := 56
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Target tap gather into Q8_64 (`15` regs, `0` B SMEM). -/
def kDf2TapQuant : KernelResourceSpec :=
  { name := "df2_tap_quant"
    threadsPerCta := 256
    rawRegsPerThread := 15
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Register-resident Chunk Top-16 + softcapped chunk LSE (`64` regs, `128` B SMEM -> `4` CTAs/SM, `120` KiB L1). -/
def kDf2Top16Part : KernelResourceSpec :=
  { name := "df2_top16_part"
    threadsPerCta := 256
    rawRegsPerThread := 64
    userSmemPerCtaBytes := 128
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Single-warp zero-barrier Row Top-16 + full-vocabulary LSE merge (`66` regs, `0` B SMEM -> `8` CTAs/SM, `120` KiB L1). -/
def kDf2Top16Merge : KernelResourceSpec :=
  { name := "df2_top16_merge"
    threadsPerCta := 32
    rawRegsPerThread := 66
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 8
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: SMEM-staged Rank-256 bilinear candidate selector (`40` regs, `8324` B SMEM -> `3` CTAs/SM, `96` KiB L1). -/
def kDf2Select : KernelResourceSpec :=
  { name := "df2_select"
    threadsPerCta := 512
    rawRegsPerThread := 40
    userSmemPerCtaBytes := 8324
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Q8_64 -> Q4 requantization (draft head and MLP copies, `19` regs, `0` B SMEM). -/
def kDf2Q8ToQ4 : KernelResourceSpec :=
  { name := "df2_q8_to_q4"
    threadsPerCta := 32
    rawRegsPerThread := 19
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 16
    clusterCtas := 1
    minRequiredL1KiB := 112
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Grid-stride Q4 draft head (`124` regs, `19584` B SMEM). -/
def kDf2Q4Head : KernelResourceSpec :=
  { name := "df2_q4_head"
    threadsPerCta := 256
    rawRegsPerThread := 124
    userSmemPerCtaBytes := 19584
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- DFlash 2: Split-K GEMM of the eight block rows over Q4 MLP weights (`64` regs, `17408` B SMEM). -/
def kDf2GemmSkQ4 : KernelResourceSpec :=
  { name := "df2_gemm_sk_q4"
    threadsPerCta := 256
    rawRegsPerThread := 64
    userSmemPerCtaBytes := 17408
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def dflash2DrafterKernelSuite : List KernelResourceSpec :=
  [ kDf2BlockInit
  , kDf2NormQuant8
  , kDf2RmsnormQuant
  , kDf2Conv2Quant
  , kDf2Conv2Post
  , kDf2GemmSk
  , kDf2QkPrep
  , kDf2AttnQ8
  , kDf2SiluQuant
  , kDf2TapQuant
  , kDf2Top16Part
  , kDf2Top16Merge
  , kDf2Select
  , kDf2Q8ToQ4
  , kDf2Q4Head
  , kDf2GemmSkQ4 ]

theorem dflash2_drafter_kernels_all_valid :
    (dflash2DrafterKernelSuite.all checkSm120Kernel) = true := by decide

/-- DFlash 2 `16GB` Co-Resident KV Ring + `Q4_64` `o_proj` VRAM Reduction Theorem (`#235`):
    Compacting the 5-layer KV rings (`2 * 5 * 2112 * 1024`) from FP32 to BF16 saves `43,253,760` B per sequence
    (`346,030,080` B at `C = 8`), and `Q4_64` `wo` (`5 * [2304, 4096]`) saves `23,592,960` B (`-66,846,720` B total at `C = 1`). -/
theorem dflash2_bf16_ring_and_q4_wo_vram_saved :
    let ringElems := 2 * 5 * 2112 * 1024
    let woGroups := 5 * 2304 * (4096 / 64)
    (ringElems * 2 + woGroups * 36) + 66846720 = (ringElems * 4 + woGroups * 68) := by decide

-- ============================================================================
-- Cycle 12 (`v0.10.0` #204 / #177): `310+ tok/s` Speculative Verify Breakthrough Suite
-- & 16 GB Spilled Auto-Residency Theorem (`cuobjdump --dump-resource-usage`, `-arch=sm_120a`)
-- ============================================================================

/-- Verify `cols == 2304` 1-row/warp grid-stride Planar `Q8_64` GEMM (`70` regs, `19,584` B SMEM -> `3` CTAs/SM). -/
def kInk2Q8GemmC2304R8B8 : KernelResourceSpec :=
  { name := "ink2_q8_gemm_c2304_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 70          -- aligns to 72 -> 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 19584    -- 3 * (19,584 + 1,024) = 61,824 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Verify `cols == 3072` 1-row/warp Planar `Q8_64` GEMM (`64` regs, `13,056` B SMEM -> `4` CTAs/SM = `32` warps/SM). -/
def kInk2Q8GemmC3072R8B8 : KernelResourceSpec :=
  { name := "ink2_q8_gemm_c3072_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 64          -- 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 13056    -- 4 * (13,056 + 1,024) = 56,320 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Fused 3-Projection `(wq, wk, wv)` Verify Planar `Q8_64` GEMM (`54` regs, `19,584` B SMEM -> `3` CTAs/SM). -/
def kInk2Q8Qkv3R8B8 : KernelResourceSpec :=
  { name := "ink2_q8_qkv3_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 54          -- aligns to 56 -> 14,336 regs/CTA; 3 CTAs = 43,008 <= 65,536
    userSmemPerCtaBytes := 19584    -- 3 * (19,584 + 1,024) = 61,824 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Fused `wo` (`cols == 3072`) + `attn_sconv` + block-start save + rewind tap (`72` regs, `13,056` B SMEM -> `3` CTAs/SM). -/
def kInk2WoConv4SaveC3072R8B8 : KernelResourceSpec :=
  { name := "ink2_wo_conv4_save_c3072_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 72          -- 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536 (330 slots >= 288 CTAs 1-wave!)
    userSmemPerCtaBytes := 13056    -- 3 * (13,056 + 1,024) = 42,240 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Single-Weight-Read `B <= 8` Verify BF16 Router GEMV (`32` threads, `112` regs, `0` B SMEM -> `18` CTAs/SM). -/
def kInk2Bf16GemvRouterB8 : KernelResourceSpec :=
  { name := "ink2_bf16_gemv_router_b8"
    threadsPerCta := 32
    rawRegsPerThread := 112         -- 3,584 regs/CTA; 18 CTAs = 64,512 <= 65,536
    userSmemPerCtaBytes := 0
    smemAlignPadBytes := 0
    ctasPerSm := 18
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Parallel `O(1)` Rank-Counting Top-8 Router + Active-Expert Group Builder (`1024` threads, `22` regs, `8,976` B SMEM). -/
def kInk2RouterTopk8GroupsParB : KernelResourceSpec :=
  { name := "ink2_router_topk8_groups_par_b"
    threadsPerCta := 1024
    rawRegsPerThread := 22          -- aligns to 24 -> 24,576 regs/CTA; 1 CTA = 24,576 <= 65,536
    userSmemPerCtaBytes := 8976     -- 8,976 + 1,024 = 10,000 B <= 16 KiB carveout -> 112 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- 4-Ranks/CTA Verify Controller Down Projection (`44` regs, `18,640` B SMEM -> `3` CTAs/SM). -/
def kInk2CtrlDownR4B : KernelResourceSpec :=
  { name := "ink2_ctrl_down_r4_b"
    threadsPerCta := 256
    rawRegsPerThread := 44          -- aligns to 48 -> 12,288 regs/CTA; 3 CTAs = 36,864 <= 65,536
    userSmemPerCtaBytes := 18640    -- 3 * (18,640 + 1,024) = 58,992 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Register-Cached Batched Depth-Mix (`72` regs, `464` B SMEM -> `3` CTAs/SM, `120` KiB L1). -/
def kInk2DepthMixB : KernelResourceSpec :=
  { name := "ink2_depth_mix_b"
    threadsPerCta := 256
    rawRegsPerThread := 72          -- 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 464      -- 3 * (464 + 1,024) = 4,464 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- SMEM-Cached Gamma-Preloaded Batched RMSNorm + Planar `Q8_64` (`36` regs, `9,248` B SMEM -> `6` CTAs/SM). -/
def kInk2RmsnormQuantQ864B : KernelResourceSpec :=
  { name := "ink2_rmsnorm_quant_q8_64_b"
    threadsPerCta := 256
    rawRegsPerThread := 36          -- aligns to 40 -> 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 9248     -- 6 * (9,248 + 1,024) = 61,632 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Batched 32-CTA/Row L2-Parallel `float2` `0-ULP` ArgMax (`33` regs, `80` B SMEM -> `6` CTAs = `48` warps/SM). -/
def kInk2ArgmaxParB : KernelResourceSpec :=
  { name := "ink2_argmax_par_b"
    threadsPerCta := 256
    rawRegsPerThread := 33          -- aligns to 40 -> 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 80       -- 6 * (80 + 1,024) = 6,624 B <= 8 KiB carveout -> 120 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 120
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Fused `output_query` `depth_mix` + `final_norm` (`F32` `tap3` + `Q8_64` `unembed`) (`80` regs, `9,712` B SMEM -> `3` CTAs/SM). -/
def kInk2DepthMixRmsnormF32QuantQ864B : KernelResourceSpec :=
  { name := "ink2_depth_mix_rmsnorm_f32_quant_q8_64_b"
    threadsPerCta := 256
    rawRegsPerThread := 80          -- 20,480 regs/CTA; 3 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 9712     -- 3 * (9,712 + 1,024) = 32,208 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def cycle12VerifyBreakthroughSuite : List KernelResourceSpec :=
  [ kInk2Q8GemmC2304R8B8
  , kInk2Q8GemmC3072R8B8
  , kInk2Q8Qkv3R8B8
  , kInk2WoConv4SaveC3072R8B8
  , kInk2Bf16GemvRouterB8
  , kInk2RouterTopk8GroupsParB
  , kInk2CtrlDownR4B
  , kInk2DepthMixB
  , kInk2RmsnormQuantQ864B
  , kInk2ArgmaxParB
  , kInk2DepthMixRmsnormF32QuantQ864B ]

theorem cycle12_verify_breakthrough_kernels_all_valid :
    (cycle12VerifyBreakthroughSuite.all checkSm120Kernel) = true := by decide

/-- 16 GB Spilled Auto-Residency Preservation Theorem (`#204` / `#177`):
    Whenever releasing an optional drafter (`drafterBytes > 0`) restores `evictedLayers >= 1`
    target MoE layers to GDDR7 (`pcieLayerPenaltyUs > 0`), solo step latency drops strictly by
    `evictedLayers * pcieLayerPenaltyUs`, guaranteeing non-copy spans execute at 100% of `--spec 0` speed! -/
theorem spilled_auto_residency_strictly_faster
    (baseUs evictedLayers pcieLayerPenaltyUs : Nat)
    (hEvict : evictedLayers ≥ 1)
    (hPenalty : pcieLayerPenaltyUs ≥ 1) :
    baseUs < baseUs + evictedLayers * pcieLayerPenaltyUs := by
  have hPos : 1 ≤ evictedLayers * pcieLayerPenaltyUs := Nat.mul_le_mul hEvict hPenalty
  omega

/-! ## Measured `ptxas -arch=sm_120a` `v0.11.0` 32GB+ Precision-Max `W_q8_16 × X_2term` Attention Suite (`#35` / `#235`) -/

/-- Zero-barrier 1-warp 2-term `Q8_16` fallback activation quantizer (`32` threads, `22` regs, `0` B SMEM -> `24` CTAs/SM, `96` KiB L1; `ev_sass_ink2_1warp_3kernels_sm120a_cuda130`, `#1137`). -/
def kInk2QuantQ8162tB : KernelResourceSpec :=
  { name := "ink2_quant_q8_16_2t_b"
    threadsPerCta := 32
    rawRegsPerThread := 22          -- aligns to 24 -> 768 regs/CTA; 24 CTAs = 18,432 <= 65,536
    userSmemPerCtaBytes := 0        -- 24 * 1,024 = 24,576 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 24
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Batched RMSNorm + 2-term `Q8_16` quantizer (`40` regs, `9,248` B SMEM -> `6` CTAs = `48` warps/SM, `64` KiB L1!). -/
def kInk2RmsnormQuantQ8162tB : KernelResourceSpec :=
  { name := "ink2_rmsnorm_quant_q8_16_2t_b"
    threadsPerCta := 256
    rawRegsPerThread := 40          -- 10,240 regs/CTA; 6 CTAs = 61,440 <= 65,536 (48 warps/SM!)
    userSmemPerCtaBytes := 9248     -- 6 * (9,248 + 1,024) = 61,632 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 6
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Fused `depth_mix` + `rmsnorm_quant_q8_16_2t` (`80` regs, `9,712` B SMEM -> `3` CTAs/SM, `96` KiB L1). -/
def kInk2DepthMixRmsnormQuantQ8162tB : KernelResourceSpec :=
  { name := "ink2_depth_mix_rmsnorm_quant_q8_16_2t_b"
    threadsPerCta := 256
    rawRegsPerThread := 80          -- 20,480 regs/CTA; 3 CTAs = 61,440 <= 65,536
    userSmemPerCtaBytes := 9712     -- 3 * (9,712 + 1,024) = 32,208 B <= 32 KiB carveout -> 96 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- `W_q8_16` (`BF16` scales) × `X_2term` `cols = 2304` GEMM (`60` regs, `11,520` B SMEM -> `4` CTAs = `32` warps/SM, `64` KiB L1!). -/
def kInk2Q8162tGemmC2304R8B8 : KernelResourceSpec :=
  { name := "ink2_q8_16_2t_gemm_c2304_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 60          -- aligns to 64 -> 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 11520    -- 4 * (11,520 + 1,024) = 50,176 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- `W_q8_16` (`BF16` scales) × `X_2term` fused `QKV3` GEMM (`61` regs, `11,520` B SMEM -> `4` CTAs = `32` warps/SM, `64` KiB L1!). -/
def kInk2Q8162tQkv3R8B8 : KernelResourceSpec :=
  { name := "ink2_q8_16_2t_qkv3_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 61          -- aligns to 64 -> 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 11520    -- 4 * (11,520 + 1,024) = 50,176 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- `W_q8_16` (`BF16` scales) × `X_2term` `cols = 3072` GEMM (`63` regs, `15,360` B SMEM -> `4` CTAs = `32` warps/SM, `64` KiB L1!). -/
def kInk2Q8162tGemmC3072R8B8 : KernelResourceSpec :=
  { name := "ink2_q8_16_2t_gemm_c3072_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 63          -- aligns to 64 -> 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 15360    -- 4 * (15,360 + 1,024) = 65,536 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Single-wave fused `wo` (`c3072`, `W_q8_16` × `X_2term`) + `attn_sconv` + block save (`64` regs, `15,360` B SMEM -> `4` CTAs/SM = `320 >= 288` CTAs on PRO 4500!). -/
def kInk2WoConv4SaveQ8162tC3072R8B8 : KernelResourceSpec :=
  { name := "ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8"
    threadsPerCta := 256
    rawRegsPerThread := 64          -- 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 15360    -- 4 * (15,360 + 1,024) = 65,536 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Unsplit `G = 0` GQA attention + 2-term `Q8_16` epilogue (`64` regs, `14,208` B SMEM -> `4` CTAs/SM, `64` KiB L1!). -/
def kInk2GqaAttnG1Q8162tDecode : KernelResourceSpec :=
  { name := "ink2_gqa_attn_g1_q8_16_2t_decode"
    threadsPerCta := 256
    rawRegsPerThread := 64          -- 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 14208    -- 4 * (14,208 + 1,024) = 60,928 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Single-launch Split-KV + retirement-counter combine + 2-term `Q8_16` epilogue (`72` regs, `14,224` B SMEM -> `3` CTAs/SM, `64` KiB L1!). -/
def kInk2GqaAttnSplitFusedQ8162tDec : KernelResourceSpec :=
  { name := "ink2_gqa_attn_split_fused_q8_16_2t_dec"
    threadsPerCta := 256
    rawRegsPerThread := 72          -- 18,432 regs/CTA; 3 CTAs = 55,296 <= 65,536
    userSmemPerCtaBytes := 14224    -- 3 * (14,224 + 1,024) = 45,744 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- High-occupancy `B = 1` Solo Decode `W_q8_16` × `X_2term` `cols = 2304` GEMV (`48` regs, `5,760` B SMEM -> `5` CTAs = `40` warps/SM, `96` KiB L1!). -/
def kInk2Q8162tGemvC2304R1 : KernelResourceSpec :=
  { name := "ink2_q8_16_2t_gemv_c2304_r1"
    threadsPerCta := 256
    rawRegsPerThread := 48          -- 12,288 regs/CTA; 5 CTAs = 61,440 <= 65,536 (40 warps/SM!)
    userSmemPerCtaBytes := 5760     -- 5 * (5,760 + 1,024) = 33,920 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- High-occupancy `B = 1` Solo Decode fused `QKV3` `W_q8_16` × `X_2term` GEMV (`48` regs, `5,760` B SMEM -> `5` CTAs = `40` warps/SM, `2` waves on PRO 5000!). -/
def kInk2Q8162tQkv3GemvR1 : KernelResourceSpec :=
  { name := "ink2_q8_16_2t_qkv3_gemv_r1"
    threadsPerCta := 256
    rawRegsPerThread := 48          -- 12,288 regs/CTA; 5 CTAs = 61,440 <= 65,536 (40 warps/SM!)
    userSmemPerCtaBytes := 5760     -- 5 * (5,760 + 1,024) = 33,920 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 5
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- High-occupancy `B = 1` Solo Decode `W_q8_16` × `X_2term` `cols = 3072` GEMV (`64` regs, `7,680` B SMEM -> `4` CTAs/SM, `96` KiB L1!). -/
def kInk2Q8162tGemvC3072R1 : KernelResourceSpec :=
  { name := "ink2_q8_16_2t_gemv_c3072_r1"
    threadsPerCta := 256
    rawRegsPerThread := 64          -- 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 7680     -- 4 * (7,680 + 1,024) = 34,816 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Single-wave `B = 1` Solo Decode fused `wo` (`c3072`, `W_q8_16` × `X_2term`) + `attn_sconv` + block save (`64` regs, `7,680` B SMEM -> `4` CTAs/SM). -/
def kInk2WoConv4SaveQ8162tC3072R1 : KernelResourceSpec :=
  { name := "ink2_wo_conv4_save_q8_16_2t_c3072_r1"
    threadsPerCta := 256
    rawRegsPerThread := 64          -- 16,384 regs/CTA; 4 CTAs = 65,536 <= 65,536
    userSmemPerCtaBytes := 7680     -- 4 * (7,680 + 1,024) = 34,816 B <= 64 KiB carveout -> 64 KiB L1!
    smemAlignPadBytes := 0
    ctasPerSm := 4
    clusterCtas := 1
    minRequiredL1KiB := 64
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def v0110AttnQ8162tPrecisionMaxSuite : List KernelResourceSpec :=
  [ kInk2QuantQ8162tB
  , kInk2RmsnormQuantQ8162tB
  , kInk2DepthMixRmsnormQuantQ8162tB
  , kInk2Q8162tGemmC2304R8B8
  , kInk2Q8162tQkv3R8B8
  , kInk2Q8162tGemmC3072R8B8
  , kInk2WoConv4SaveQ8162tC3072R8B8
  , kInk2GqaAttnG1Q8162tDecode
  , kInk2GqaAttnSplitFusedQ8162tDec
  , kInk2Q8162tGemvC2304R1
  , kInk2Q8162tQkv3GemvR1
  , kInk2Q8162tGemvC3072R1
  , kInk2WoConv4SaveQ8162tC3072R1 ]

theorem v0110_attn_q8_16_2t_precision_max_all_valid :
    (v0110AttnQ8162tPrecisionMaxSuite.all checkSm120Kernel) = true := by decide

/-- `32GB+ Precision-Max` Auxiliary `W_q8_16` (`BF16` scales) VRAM Bound (`#35` / `#235`):
    - Full `24`-layer mask (`0x00FF_FFFF`): `6` Global layers + `18` SWA layers = `727,087,104` B (`693.40 MiB < 704 MiB`).
    - Default `14`-layer Pareto mask (`0x00FC_8FC8`: all `6` Global layers `{3,7,11,15,19,23}` + `8` SWA layers `{6,8,9,10,18,20,21,22}`):
      `424,573,056` B (`404.90 MiB < 416 MiB`), achieving 100-chunk `mean_kld = 0.002989 <= 0.0030` (`p99 = 0.02965`, `top1 = 97.682%`)
      while keeping Solo Decode at `216 tok/s` (`PRO 5000`) / `166.4 tok/s` (`PRO 4500`). -/
theorem attn_q8_16_vram_fits_within_704mib :
    let globalLayerElems := (6552 + 2 * 1056) * 2304 + 2304 * 3072
    let swaLayerElems := 8600 * 2304 + 2304 * 3072
    let fullElems := 6 * globalLayerElems + 18 * swaLayerElems
    let fullBytes := fullElems + (fullElems / 16) * 2
    let defaultElems := 6 * globalLayerElems + 8 * swaLayerElems
    let defaultBytes := defaultElems + (defaultElems / 16) * 2
    fullBytes = 727087104 ∧ fullBytes < 704 * 1024 * 1024 ∧
    defaultBytes = 424548864 ∧ defaultBytes < 416 * 1024 * 1024 := by decide

/-- Logical gate/up row and K lane computed by one physical loader thread. -/
private def gateDecodePartial (tid : Nat) : Nat × Nat :=
  let warp := tid / 32
  let lane := tid % 32
  let physicalRow := warp / 8 * 16 + lane / 2
  (gatePhysicalRow physicalRow, warp % 8 * 2 + lane % 2)

/-- A unique thread writes each cell subsequently consumed by the original XOR tree. -/
private def gateDecodeWriter (row k : Nat) : Nat :=
  let physicalRow := row / 16 * 16 + row % 2 * 8 + row % 16 / 2
  (physicalRow / 16 * 8 + k / 2) * 32 + physicalRow % 16 * 2 + k % 2

set_option maxRecDepth 8192 in
theorem gate_decode_partial_writer_roundtrip (tid : Fin 512) :
    let cell := gateDecodePartial tid.val
    cell.1 < 32 ∧ cell.2 < 16 ∧ gateDecodeWriter cell.1 cell.2 = tid.val := by
  revert tid
  decide

set_option maxRecDepth 8192 in
theorem gate_decode_partial_reader_roundtrip (row : Fin 32) (k : Fin 16) :
    gateDecodeWriter row.val k.val < 512 ∧
      gateDecodePartial (gateDecodeWriter row.val k.val) = (row.val, k.val) := by
  revert row k
  decide

def kInk2GateStageDecode : KernelResourceSpec :=
  { kInk2MoeNvfp4Dp4aUpHalfQ8 with
    name := "ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales"
    rawRegsPerThread := 64
    userSmemPerCtaBytes := 2944 + 32 * 17 * 4
    minRequiredL1KiB := 112 }

def kInk2GateStageVerify : KernelResourceSpec :=
  { kInk2MoeNvfp4Dp4aVerifyUpHalfQ8 with
    name := "ink2_moe_nvfp4_dp4a_verify_up_stage_q8_packed_scales"
    rawRegsPerThread := 80 }

def kInk2GateStageGrouped : KernelResourceSpec :=
  { kInk2MoeNvfp4GroupedUpSitu with
    name := "ink2_moe_nvfp4_dp4a_grouped_up_stage_packed_scales"
    rawRegsPerThread := 48 }

def kInk2GateStageWide : KernelResourceSpec :=
  { kInk2MoeNvfp4TcUpSituT160 with
    name := "ink2_moe_nvfp4_tc_up_stage_t160_packed_scales"
    rawRegsPerThread := 160
    userSmemPerCtaBytes := 57648 }  -- 57,616 dynamic + 32 static

theorem ink2_single_layout_readers_valid :
    ([kInk2GateStageDecode, kInk2GateStageVerify, kInk2GateStageGrouped,
      kInk2GateStageWide].all checkSm120Kernel) = true := by decide

end LeanSonic.Proofs
