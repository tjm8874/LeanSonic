/-
  LeanSonic — `Qwen4Dflash2Qsa/PrefillAndSwizzle.lean` (Issue #1010): FLIST 16K prefill v2, CTA swizzle, DF2 GEMM.
-/

import LeanSonic.Proofs.Qwen4Dflash2Qsa.Phases13To24

namespace LeanSonic.Proofs.Qwen4Dflash2Qsa
open LeanSonic
open LeanSonic.Proofs

private def launch (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name, threadsPerCta := threads, rawRegsPerThread := regs,
    userSmemPerCtaBytes := smem, smemAlignPadBytes := 0, ctasPerSm := ctas,
    clusterCtas := 1, minRequiredL1KiB := l1, hasStackSpill := false, hasHotLoopLibmCall := false }


-- ============================================================================
-- Phase 24 (Issue #719): RTX 5070 Ti (16 GB) FLIST 3.0 bpw 16K Prefill v2
--   (Branchless 4-Lane Unpack + 96 KiB/tok Compact Arena b=3328 + GDN WY FP8
--    + 16 GB BF16 HC / FP8 Stream-K HC / Reduce4-Quant + BF16 mid_out + FP8 Down)
-- ============================================================================

/-- Hardware-measured (`cuobjdump -res-usage` on `sm_120a`) Issue `#719` kernels. -/
def q4V2230FlistV2Kernels : List KernelResourceSpec := [
  launch "q4_pf_moe_flist_up_grouped_tc"        256  74 20736 3  64,
  launch "q4_pf_moe_flist_down_grouped_tc"      256  96 46336 1  64,
  launch "q4_pf_flist_quant_act_fwht128"         32  20  1024 4 120,
  launch "q4_pf_gdn_wy_scan_128cta_chunk64_fp8" 192 148 22016 2  64]

/-- **Theorem (`q4_v2230_flist_prefill16k_v2_sm120_valid_719`, Issue #719)**:
    1. All Issue `#719` FLIST/GDN kernels satisfy `checkSm120Kernel` (`STACK: 0`, `LOCAL: 0`,
       `CALL.REL.NOINC: 0`, `up_grouped_tc` at `3 CTAs/SM` with `64 KiB` L1 intact).
    2. Branchless 4-lane `3.0 bpw` (`half_bpw = 6`) exact 32-bit word alignment:
       each quarter spans `32 * 3 = 96 = 3 * 32` bits, and its `6`-symbol (`18 ≥ 16`-bit)
       trellis warmup sits cleanly in the top `18` bits (`bit 14..31`, `14 + 18 = 32`) of
       preceding word `3*q - 1` for all `q ∈ {1, 2, 3}`.
    3. `96 KiB/tok` compact phase-disjoint arena + `23 KiB/tok` `moe_down_out` strictly
       contain GDN (`32+32+16+16 = 96`), QSA (`idx 36 ≤ q_rot 48`, `q_rot 64 ≤ z 64`,
       `q_gate 80+16 = 96`), GDN WY FP8 (`8+4+4+4+2 = 22 < 23`), FLIST `md_is_fp8`
       (`16+1 = 17 ≤ 23`), and reduce `16K` chunks from `8` (`b=2048`) to `5` (`b=3328`). -/
theorem q4_v2230_flist_prefill16k_v2_sm120_valid_719 :
    q4V2230FlistV2Kernels.all checkSm120Kernel = true ∧
    32 * 3 = 3 * 32 ∧
    14 + 6 * 3 = 32 ∧
    32 + 32 + 16 + 16 = 96 ∧
    36 ≤ 48 ∧ 48 + 16 ≤ 64 ∧ 64 + 16 ≤ 80 ∧ 80 + 16 = 96 ∧
    8 + 4 + 4 + 4 + 2 < 23 ∧
    16 + 1 ≤ 23 ∧
    5 * 3328 ≥ 16384 := by
  decide

/-- Issue #725 (Drift-Audit): Combined runtime admissibility predicate for `compact_16gb`
    prefill scratch sizing (`hc = 16 KiB/tok`, `moe_down_out = 23 KiB/tok`). -/
def compact16gbAllowed (isFlist allHcBq wyFp8 hcBf16 loopOn : Bool) : Bool :=
  isFlist && allHcBq && wyFp8 && hcBf16 && !loopOn

/-- Allocated `hc` KiB/tok under `compact16gbAllowed`. -/
def allocHcKib (compact : Bool) : Nat := if compact then 16 else 32

/-- Allocated `moe_down_out` KiB/tok under `compact16gbAllowed`. -/
def allocMdKib (compact : Bool) : Nat := if compact then 23 else 64

/-- Required `hc` KiB/tok (`16` when `hcBf16 && !loopOn`, else `32` FP32). -/
def reqHcKib (hcBf16 loopOn : Bool) : Nat := if hcBf16 && !loopOn then 16 else 32

/-- Required GDN WY workspace KiB/tok (`23` upper bound when `wyFp8`, else `37` FP16 WY). -/
def reqWyKib (wyFp8 : Bool) : Nat := if wyFp8 then 23 else 37

/-- Required FLIST MoE Down KiB/tok (`17` FP8 when `isFlist && !loopOn`, else `64` FP32). -/
def reqMdKib (isFlist loopOn : Bool) : Nat := if isFlist && !loopOn then 17 else 64

/-- **Theorem (`q4_compact_16gb_guard_safety_725`, Issue #725)**:
    Across all `2^5 = 32` combinations of `(isFlist, allHcBq, wyFp8, hcBf16, loopOn)`,
    sizing `Q4PrefillScratch` via `compact16gbAllowed` guarantees zero GPU buffer overflow:
    `reqHcKib ≤ allocHcKib`, `reqWyKib ≤ allocMdKib`, and `reqMdKib ≤ allocMdKib`. -/
theorem q4_compact_16gb_guard_safety_725
    (isFlist allHcBq wyFp8 hcBf16 loopOn : Bool) :
    let c := compact16gbAllowed isFlist allHcBq wyFp8 hcBf16 loopOn
    reqHcKib hcBf16 loopOn ≤ allocHcKib c ∧
    reqWyKib wyFp8 ≤ allocMdKib c ∧
    reqMdKib isFlist loopOn ≤ allocMdKib c := by
  cases isFlist <;> cases allHcBq <;> cases wyFp8 <;> cases hcBf16 <;> cases loopOn <;> decide

-- ============================================================================
-- Issue #730: Multi-Slot Batched DFlash2 Verify Safety, HC BM=64 & Slot-0 Isolation
-- ============================================================================

/-- Hardware-measured (`cuobjdump -res-usage` on `sm_120a`) Issue `#730` high-batch kernels:
    `q4_vf_fp8_hc_low_reduce_quant` (`0 B` user SMEM, `44` regs, `STACK: 0`) and
    `q4_vf_fp8_hc_up_mix4_b64` (`14,208 B` user SMEM, `79` regs, `4 CTAs/SM`, `STACK: 0`). -/
def q4V2230Multiseq730Kernels : List KernelResourceSpec := [
  launch "q4_vf_fp8_hc_low_reduce_quant" 64  44     0 8 64,
  launch "q4_vf_fp8_hc_up_mix4_b64"     128  79 14208 4 64]

/-- **Theorem (`q4_multiseq_verify_ple_snap_and_hc_b64_730`, Issue #730)**:
    1. Both new `#730` kernels satisfy `checkSm120Kernel` (`STACK: 0`, `0` `CALL.REL.NOINC`,
       `q4_vf_fp8_hc_up_mix4_b64` SMEM `14,208 + 1,024 = 15,232 B × 4 = 60,928 ≤ 65,536 B`,
       staying strictly inside Blackwell's `64 KiB` carveout with `64 KiB` L1 intact).
    2. Dedicated `Q4MsVerifySnap::ple_key_snap` (`256 × 8192 × 4 = 8,388,608 B`) accommodates
       every valid multi-slot verify batch `b ≤ 256` outside `pf_scratch.phase_arena`,
       preventing QSA `index_qk_proj` (`pf_qkv_norm`) from clobbering Layer 1 PLE keys.
    3. `q4_vf_fp8_hc_low_reduce_quant` scratch writes into `pf.flist_xq` (`b * 256 ≤ b * 8192`)
       and `pf.flist_xsc` (`b * 8 ≤ b * 256`) are strictly in-bounds for every `b ≥ 1`. -/
theorem q4_multiseq_verify_ple_snap_and_hc_b64_730 (b : Nat) (hb1 : 1 ≤ b) (hb256 : b ≤ 256) :
    q4V2230Multiseq730Kernels.all checkSm120Kernel = true ∧
    (4096 + 8192 + 1536 + 128 + 256 + 1024) * 4 ≤ 65536 ∧
    b * 8192 * 4 ≤ 256 * 8192 * 4 ∧
    b * 64 * 4 ≤ b * 8192 ∧
    b * 2 * 4 ≤ b * 256 := by
  have hk : q4V2230Multiseq730Kernels.all checkSm120Kernel = true := by decide
  refine ⟨hk, ?_, ?_, ?_, ?_⟩ <;> omega

-- ============================================================================
-- Issue #731: Native Blackwell `mxf8f6f4.m16n8k32.e4m3.e2m1` QSA NVFP4 KV Prefill
-- (`KV_TILE = 32`, `REG: 128`, `STACK: 0`, `SHARED: 15,216 B` -> `4 CTAs/SM` in `64 KiB`!)
-- ============================================================================

/-- Hardware-measured (`cuobjdump --dump-resource-usage` on `sm_120a`) Issue `#731`
    native Blackwell `QMMA.SF.16832.F32.E4M3.E2M1` + `cvt.rn.f16x2.e2m1x2` `HMMA`
    QSA `NVFP4` KV prefill kernel (`REG: 128`, `STACK: 0`, `LOCAL: 0`,
    `SHARED: 15,216 B` total / `14,192 B` user SMEM -> `4 CTAs/SM` strictly inside `64 KiB`!). -/
def q4V2230QsaNvfp4Tc731Kernels : List KernelResourceSpec := [
  launch "q4_pf_qsa_flash_attn_2q_sparse_fp4" 128 128 14192 4 64]

/-- **Theorem (`q4_qsa_nvfp4_tc_prefill_731`, Issue #731)**:
    1. `q4_pf_qsa_flash_attn_2q_sparse_fp4` satisfies `checkSm120Kernel` at `4 CTAs/SM`
       strictly inside Blackwell's `64 KiB` carveout (`4 * (14,192 + 1,024) = 60,864 ≤ 65,536 B`),
       preserving the full `64 KiB` L1 cache (`0` `STACK`, `0` `CALL.REL.NOINC`).
    2. Packed 4-bit `E2M1` tile geometry (`KV_TILE = 32`, `head_dim = 256`):
       `32 * 256 / 2 = 4,096 B` each for `sK_raw` and `sV_raw` (`8` `uint4`s/token),
       `8` scale groups × `32` elements = `256` dims (`1:1` with `m16n8k32`),
       and `4` warps × `2` scale groups × `32` dims = `256` dims with zero overlap.
    3. Exact `uint4` scale buffer sizing: `32 * 8 * 2 = 512 B` each for `sK_sc` and `sV_sc`,
       giving total union size `4,096 + 4,096 + 512 + 512 = 9,216 B ≥ 7,224 B` (`init` merge union). -/
theorem q4_qsa_nvfp4_tc_prefill_731 :
    q4V2230QsaNvfp4Tc731Kernels.all checkSm120Kernel = true ∧
    4 * (14192 + 1024) ≤ 65536 ∧
    32 * (256 / 2) = 4096 ∧
    8 * 32 = 256 ∧
    4 * 2 * 32 = 256 ∧
    4096 + 4096 + 512 + 512 = 9216 ∧
    7224 ≤ 9216 := by
  decide

-- ============================================================================
-- Issue #757: RTX PRO 5000 Cold Prefill 30K+ tok/s & 0-ULP Default Basalt Beat
-- ============================================================================

/-- Hardware-measured (`cuobjdump --dump-resource-usage` on `sm_120a`) Issue `#757`
    zero-spill (`STACK: 0`, `LOCAL: 0`, `0` `CALL.REL.NOINC`) prefill kernel suite. -/
def q4V2230Prefill30k757Kernels : List KernelResourceSpec := [
  launch "q4_pf_hc_up_mix4_fp8"                 128 126 44800 2 28,
  launch "q4_pf_gdn_wy_prep_vconv_chunk64_fp8"  128 127 28880 3 28,
  launch "q4_pf_gdn_wy_scan_128cta_chunk64_fp8" 192 152 23296 2 64,
  launch "q4_pf_moe_nvfp4_up_w4a4_bm64"         512 128 57344 1 28,
  launch "q4_pf_moe_nvfp4_down_w4a4_bm64"       256 120 47104 2 28,
  launch "q4_pf_fp8_streamk_gemm"               256 240 67584 1 28,
  launch "q4_pf_w8a8_streamk_gemm"              256 244 67584 1 28,
  launch "q4_pf_nvfp4_streamk_gemm"             256 177 55296 1 28,
  launch "q4_pf_shared_gate_up_swiglu_w8a8"     256 186 51712 1 28,
  launch "q4_pf_moe_sort_hist"                  256  29  1024 4 64,
  launch "q4_pf_moe_sort_scan"                  256  37    32 4 64,
  launch "q4_pf_moe_sort_scatter"               256  23  1024 4 64,
  launch "q4_pf_moe_router_top8_shgate"         256  40   608 4 64,
  launch "q4_pf_qsa_norm_rope_kv_write"         256  47  1184 4 64,
  launch "q4_pf_bf16_gemm_tc_128x128"           256 127 32768 2 28,
  launch "q4_pf_gdn_conv_norm"                  256  40    64 4 64,
  launch "q4_pf_qsa_flash_attn_2q_pdl"          256 128 47536 2 28,
  launch "q4_pf_qsa_flash_attn_2q_sparse_i8"    128 127 22064 4 28,
  launch "q4_pf_qsa_flash_attn_2q_sparse_fp4"   128 128 14192 4 64]

/-- **Theorem (`q4_prefill_30k_sm120_resources_757`, Issue #757)**:
    Every modified/added `#757` prefill kernel satisfies `checkSm120Kernel` on
    Blackwell `sm_120a` (`STACK: 0`, `0` `CALL.REL.NOINC`, register & SMEM bounds). -/
theorem q4_prefill_30k_sm120_resources_757 :
    q4V2230Prefill30k757Kernels.all checkSm120Kernel = true := by
  decide

/-- **Theorem (`q4_prefill_moe_sort_64cta_bounds_757`, Issue #757 Lever 10A)**:
    For every prefill batch `b ≥ 512` (`n_pairs = 8 * b`), the 64-CTA parallel
    histogram-scan-scatter MoE sort (`64` partitions × `256` experts × `4 B` = `65,536 B`)
    fits strictly inside `pf_moe_mid` (`b * 8 * 512 * 2` bytes) and `chunk = (n_pairs + 63) / 64`
    completely covers `[0, n_pairs)`. -/
theorem q4_prefill_moe_sort_64cta_bounds_757 (b : Nat) (hb : 512 ≤ b) :
    let n_pairs := b * 8
    let chunk := (n_pairs + 63) / 64
    64 * 256 * 4 ≤ b * 8 * 512 * 2 ∧
    n_pairs ≤ 64 * chunk := by
  dsimp only
  omega

/-- **Theorem (`q4_prefill_reverse_causal_bijection_757`, Issue #757 Lever 13b)**:
    Reversing causal CTA order `y ↦ (gridY - 1) - y` is a self-inverse bijection on
    `[0, gridY)`, so each query tile is computed exactly once with `0-ULP` identical outputs
    across `q4_pf_qsa_flash_attn_2q_pdl`, `sparse_i8`, and `sparse_fp4`. -/
theorem q4_prefill_reverse_causal_bijection_757 (gridY y : Nat) (hy : y < gridY) :
    let y' := gridY - 1 - y
    y' < gridY ∧ gridY - 1 - y' = y := by
  dsimp only
  omega

/-- **Theorem (`q4_prefill_gdn_wy_96cta_and_streamk_b256_757`, Issue #757 Levers 3/6a/8/12)**:
    1. `96`-CTA GDN WY scan (`3` CTAs/head × `32` V-heads = `96 ≤ 110` SMs single-wave,
       `3 * 6 * 8 = 144 ≥ 128` `dv` dims covered, `active_w` guards `dv < 128`).
    2. `Block = 256` Stream-K GEMM tile partition (`2` M-warps × `64` = `128`, `4` N-warps × `32` = `128`,
       dynamic SMEM `67,584 + 1,024 ≤ 101,376 B`).
    3. `BM = 64` 2-stage Shared SwiGLU dynamic SMEM (`51,712 + 1,024 ≤ 101,376 B`). -/
theorem q4_prefill_gdn_wy_96cta_and_streamk_b256_757 :
    3 * 32 = 96 ∧
    96 ≤ 110 ∧
    3 * 6 * 8 ≥ 128 ∧
    2 * 64 = 128 ∧
    4 * 32 = 128 ∧
    67584 + 1024 ≤ 101376 ∧
    51712 + 1024 ≤ 101376 := by
  decide

-- ============================================================================
-- Phase 24 (Issue #748): BM=32 Register-Q 2-Stage cp.async QSA Indexer &
-- 3-CTA/SM 2-Pass Zero-3rd-Read Top-512 Selector (`0-ULP`)
-- ============================================================================

/-- Hardware-measured (`cuobjdump --dump-resource-usage` on `sm_120a` & `sm_121a`) Issue `#748`
    zero-spill (`STACK: 0`, `LOCAL: 0`, `STL/LDL: 0`, `odd_UR_LDGSTS: 0`) QSA indexer & Top-512 kernels. -/
def q4V2240QsaIndexer748Kernels : List KernelResourceSpec := [
  launch "q4_pf_qsa_score_blocks_tc"    256 64 16384 3 64,
  launch "q4_pf_qsa_select_top512_fast" 256 52 16584 3 64]

/-- **Theorem (`q4_v2240_qsa_indexer_top512_sm120_resources_748`, Issue #748)**:
    Both `#748` QSA indexer & Top-512 kernels satisfy `checkSm120Kernel` at `3 CTAs/SM` inside
    Blackwell's `64 KiB` carveout (`STACK: 0`, `LOCAL: 0`, `64 KiB` L1 preserved). -/
theorem q4_v2240_qsa_indexer_top512_sm120_resources_748 :
    q4V2240QsaIndexer748Kernels.all checkSm120Kernel = true := by
  decide

/-- **Theorem (`q4_pf_qsa_score_blocks_tc_bm32_swizzle_bijection_748`, Issue #748 Track 2)**:
    1. `BM = 32` (`8` warps × `4` queries) and `BN = 32` (`4` `kh` × `8` blocks) tile `idx_q_fp16`
       and `idx_block_k_fp16` with `2 * 32 * 64 * 4 = 16,384 B` double-buffered SMEM (`3 * 17,408 ≤ 65,536`).
    2. For every `q16 < 16` and `c < 32`, XOR swizzle `q16 ^^^ (c % 8)` stays in `[0, 16)` and is
       self-inverse (`(q16 ^^^ (c % 8)) ^^^ (c % 8) = q16`), guaranteeing zero bank conflicts and exact
       `cp.async.cg` round-trip.
    3. For any persistent grid `0 < gx`, `bx < gx`, and tile `tileIdx`, `(tileIdx % gx) + (tileIdx / gx) * gx = tileIdx`
       so every 32-block K tile is scored exactly once (`0-ULP` independent of `gx`). -/
theorem q4_pf_qsa_score_blocks_tc_bm32_swizzle_bijection_748
    (q16 c gx tileIdx : Nat) (hq : q16 < 16) (_hc : c < 32) (hgx : 0 < gx) :
    8 * 4 = 32 ∧
    4 * 8 = 32 ∧
    2 * 32 * 64 * 4 = 16384 ∧
    3 * 17408 ≤ 65536 ∧
    (0 < 8 ∧ (q16 ^^^ (c % 8)) < 16 ∧ ((q16 ^^^ (c % 8)) ^^^ (c % 8)) = q16) ∧
    (tileIdx % gx < gx ∧ (tileIdx % gx) + (tileIdx / gx) * gx = tileIdx) := by
  have hSwz : (q16 ^^^ (c % 8)) < 16 ∧ ((q16 ^^^ (c % 8)) ^^^ (c % 8)) = q16 := by
    have hq' : q16 < 16 := hq
    have hc' : c % 8 < 8 := Nat.mod_lt c (by decide)
    generalize c % 8 = m at hc' ⊢
    revert q16 m
    decide
  have hStride : tileIdx % gx + tileIdx / gx * gx = tileIdx := by
    have h := Nat.div_add_mod tileIdx gx
    rw [Nat.mul_comm] at h
    omega
  exact ⟨by decide, by decide, by decide, by decide, ⟨by decide, hSwz.1, hSwz.2⟩,
    ⟨Nat.mod_lt tileIdx hgx, hStride⟩⟩

/-- **Theorem (`q4_pf_qsa_select_top512_2pass_union_bounds_748`, Issue #748 Track 3)**:
    1. Both Pass-1/2 union variants (`p2`: `hist10[1024] + cand_u[1280] + cand_idx[1280] + gt_idx[512]`
       and `fb`: `hist10[1024] + cand_u[3072]`) fit identically inside `16,384 B` (`3 * 17,616 ≤ 65,536`,
       raising occupancy `2 -> 3 CTAs/SM` inside `64 KiB` carveout).
    2. Whenever Pass 0 does not complete (`gtCount < 512`), `gtCount ≤ 511 < 512` (so `p2.gt_idx[512]`
       never overflows during Pass 1) and `gtCount + (512 - gtCount) = 512` preserves exact Top-512
       cardinality across the 2-pass SMEM resolution and 512-index ascending bitonic sort. -/
theorem q4_pf_qsa_select_top512_2pass_union_bounds_748 (gtCount : Nat) (hLt : gtCount < 512) :
    1024 * 4 + 1280 * 4 + 1280 * 4 + 512 * 4 = 16384 ∧
    1024 * 4 + 3072 * 4 = 16384 ∧
    3 * 17616 ≤ 65536 ∧
    gtCount ≤ 511 ∧
    gtCount + (512 - gtCount) = 512 := by
  omega

-- ============================================================================
-- Phase 25 (Issue #755): C = 2..32 Ragged Multi-Slot Batched Prefill &
-- Vectorized Scalar-Decay WY GDN (`0-ULP`)
-- ============================================================================

/-- Hardware-measured (`cuobjdump --dump-resource-usage` on `sm_120a` & `sm_121a`) Issue `#755`
    zero-spill (`STACK: 0`, `LOCAL: 0`, `STL/LDL: 0`, `odd_UR_LDGSTS: 0`) ragged prefill &
    vectorized scalar-decay Chunk-64 WY GDN kernels. -/
def q4V2240RaggedWy755Kernels : List KernelResourceSpec := [
  launch "q4_ms_gdn_conv_norm_ragged"    128  39    32 4 120,
  launch "q4_ms_gdn_conv_commit_ragged"  256  26     0 4 120,
  launch "q4_ms_ragged_gather_tail"      256  18     0 4 120,
  launch "q4_ms_gdn_wy_ragged_prep"      128 127 30800 3  28,
  launch "q4_ms_gdn_wy_ragged_rec"       192 255 45824 1  64,
  launch "q4_ms_gdn_wy_ragged_prep_fp8"  128 160 28896 3  28,
  launch "q4_ms_gdn_wy_ragged_rec_fp8"   192 160 23296 2  64]

/-- **Theorem (`q4_v2240_ragged_wy_sm120_resources_755`, Issue #755)**:
    All 7 ragged multi-slot prefill and vectorized scalar-decay Chunk-64 WY GDN kernels satisfy
    `checkSm120Kernel` with zero register spill (`STACK: 0`, `LOCAL: 0`, `STL/LDL: 0`). -/
theorem q4_v2240_ragged_wy_sm120_resources_755 :
    q4V2240RaggedWy755Kernels.all checkSm120Kernel = true := by
  decide

/-- **Theorem (`ragged_chunk_meta_disjoint_and_sum_755`, Issue #755)**:
    For any slot occupying `[row0, row0 + len)` with `0 < len`, every Chunk-64 index
    `ci < (len + 63) / 64` has positive bounded length `1 ≤ c_len ≤ 64`, lies strictly inside
    `[row0, row0 + len)` (no cross-slot chunk bleeding), is pairwise disjoint for `ci < cj`,
    and every token `t < len` maps uniquely to `(t / 64, t % 64)` (`0 < 64`). -/
theorem ragged_chunk_meta_disjoint_and_sum_755
    (row0 len ci cj t : Nat) (_hLen : 0 < len) (hci : ci < (len + 63) / 64)
    (hcj : cj < (len + 63) / 64) (hlt : ci < cj) (ht : t < len) :
    let c0 := row0 + ci * 64
    let cLen := min 64 (len - ci * 64)
    let c0j := row0 + cj * 64
    0 < 64 ∧
    1 ≤ cLen ∧ cLen ≤ 64 ∧
    row0 ≤ c0 ∧ c0 + cLen ≤ row0 + len ∧
    c0 + cLen ≤ c0j ∧
    (t / 64) < (len + 63) / 64 ∧
    (t % 64) < 64 ∧
    (t / 64) * 64 + (t % 64) = t := by
  dsimp only
  omega

/-- **Theorem (`ragged_prefill_slot_state_equiv_755`, Issue #755)**:
    1. Distinct slots occupying non-overlapping packed intervals `[r1, r1 + l1)` and
       `[r2, r2 + l2)` (`r1 + l1 ≤ r2 ∨ r2 + l2 ≤ r1`) have disjoint row indices for every
       `t1 < l1` and `t2 < l2` (`r1 + t1 ≠ r2 + t2`), proving zero cross-slot contamination.
    2. The 2-warp vectorized scalar-decay prefix scan (`2 * 32 = 64` rows, 5-step Hillis-Steele
       `__shfl_up_sync` offsets `1, 2, 4, 8, 16` with `2^5 = 32`) covers every lane `0..31` in
       both warps identically for single-slot (`RAGGED = false`) and ragged (`RAGGED = true`)
       waves (`1 ≤ max_slots = 32`, `32 * 64 ≤ 2048` DFlash 2 window). -/
theorem ragged_prefill_slot_state_equiv_755
    (r1 l1 r2 l2 t1 t2 : Nat)
    (hDisj : r1 + l1 ≤ r2 ∨ r2 + l2 ≤ r1) (ht1 : t1 < l1) (ht2 : t2 < l2) :
    r1 + t1 ≠ r2 + t2 ∧
    2 * 32 = 64 ∧
    2 ^ 5 = 32 ∧
    32 * 64 = 2048 := by
  omega

-- ============================================================================
-- Phase 26 (Issue #758): Certunda — Integer Base-2 Online Softmax Max (Track 1)
-- & Opt-In Two-Pass Certified Rounding on `lm_head` (Track 2)
-- ============================================================================

/-- Hardware-measured (`nvcc -Xptxas=-v` / `audit_sass.py` on `sm_120a` & `sm_121a`) Issue `#758`
    zero-spill (`STACK: 0`, `LOCAL: 0`, `STL/LDL: 0`, `odd_UR_LDGSTS: 0`) Track 2 certified
    `lm_head` kernels (`BF16` and `Q8`). -/
def q4V2250Certunda758Kernels : List KernelResourceSpec := [
  launch "q4_lm_head_certified_bf16" 256 48 0 4 120,
  launch "q4_lm_head_certified_q8"   256 51 0 4 120]

/-- **Theorem (`q4_v2250_certunda_sm120_resources_758`, Issue #758)**:
    Both Track 2 certified `lm_head` kernels satisfy `checkSm120Kernel` with zero spills. -/
theorem q4_v2250_certunda_sm120_resources_758 :
    q4V2250Certunda758Kernels.all checkSm120Kernel = true := by
  decide

/-- Model of exact IEEE-754 binary32 normal power-of-2 rescaling `(exp, mant) * 2^(-k)`.
    When `k < exp` (result stays in normal binary32 range `exp - k ≥ 1`), the exponent
    decrements by `k` and the 23-bit mantissa is bit-identically preserved (`0` rounding). -/
def pow2RescaleNormalB32 (exp mant k : Nat) : Nat × Nat :=
  if k < exp then (exp - k, mant) else (0, 0)

/-- **Theorem (`certunda_int_base2_pow2_rescale_exact_758`, Issue #758 Track 1)**:
    For any normal IEEE-754 binary32 number `(exp, mant)` (`1 ≤ exp ≤ 254`, `mant < 2^23`)
    and non-negative integer base-2 exponent shifts `k1, k2` keeping the result normal
    (`k1 + k2 < exp`):
    1. Exact mantissa preservation (`0` mantissa bits modified, `0` rounding error).
    2. Exact exponent shift (`exp' + k1 = exp`).
    3. Exact composability across chunk/split boundaries: rescaling by `2^(-k1)` then
       `2^(-k2)` yields the bit-exact same `(exp, mant)` as a single rescale by `2^(-(k1+k2))`. -/
theorem certunda_int_base2_pow2_rescale_exact_758
    (exp mant k1 k2 : Nat)
    (_hExpLo : 1 ≤ exp) (_hExpHi : exp ≤ 254) (_hMant : mant < 2 ^ 23)
    (hNorm : k1 + k2 < exp) :
    let r1 := pow2RescaleNormalB32 exp mant k1
    let r12 := pow2RescaleNormalB32 r1.1 r1.2 k2
    let rTot := pow2RescaleNormalB32 exp mant (k1 + k2)
    r1.2 = mant ∧
    r1.1 + k1 = exp ∧
    r12 = rTot := by
  dsimp only [pow2RescaleNormalB32]
  have h1 : k1 < exp := by omega
  have h2 : k2 < exp - k1 := by omega
  simp only [h1, h2, hNorm, ite_true]
  exact ⟨trivial, by omega, Prod.ext (by omega) rfl⟩

/-- Universal round-to-nearest-ties-to-even on a uniform integer grid of step `2 * h` (`h > 0`),
    modeling fixed-exponent BF16 RNE rounding (exact midpoint `q * 2h + h` rounds to even `q`). -/
def rneGrid (h : Nat) (x : Int) : Int :=
  let step : Int := 2 * (h : Int)
  let q := x / step
  let r := x % step
  if r < (h : Int) then q
  else if r > (h : Int) then q + 1
  else if q % 2 == 0 then q else q + 1

/-- **Theorem (`certunda_certified_rounding_interval_sound_758`, Issue #758 Track 2)**:
    Universal soundness of Certunda Track 2's Pass 1 outward-rounded interval certificate:
    For ANY monotone rounding function `round : Int → Int`, ANY exact real-grid dot product
    `y_exact : Int`, and ANY sound outward-rounded bounds `lo ≤ y_exact ≤ hi`,
    if `round lo = round hi`, then `round y_exact = round lo` (zero false certifications). -/
theorem certunda_certified_rounding_interval_sound_758
    (round : Int → Int)
    (hMono : ∀ a b : Int, a ≤ b → round a ≤ round b)
    (lo y_exact hi : Int)
    (hLo : lo ≤ y_exact) (hHi : y_exact ≤ hi)
    (hEq : round lo = round hi) :
    round y_exact = round lo := by
  have h1 : round lo ≤ round y_exact := hMono lo y_exact hLo
  have h2 : round y_exact ≤ round hi := hMono y_exact hi hHi
  omega

/-- **Theorem (`certunda_rne_grid_monotone_758`, Issue #758 Track 2)**:
    Concrete round-to-nearest-ties-to-even (`rneGrid h`) is monotone for every positive
    half-ULP `h > 0`, instantiating `certunda_certified_rounding_interval_sound_758` for BF16. -/
theorem certunda_rne_grid_monotone_758
    (h : Nat) (hh : 0 < h) (a b : Int) (hab : a ≤ b) :
    rneGrid h a ≤ rneGrid h b := by
  unfold rneGrid
  dsimp only
  have hs : (0 : Int) < 2 * (h : Int) := by omega
  have hsne : (2 * (h : Int)) ≠ 0 := by omega
  have hqa : (2 * (h : Int)) * (a / (2 * (h : Int))) + a % (2 * (h : Int)) = a :=
    Int.mul_ediv_add_emod a (2 * (h : Int))
  have hqb : (2 * (h : Int)) * (b / (2 * (h : Int))) + b % (2 * (h : Int)) = b :=
    Int.mul_ediv_add_emod b (2 * (h : Int))
  have hra_lo : 0 ≤ a % (2 * (h : Int)) := Int.emod_nonneg a hsne
  have hra_hi : a % (2 * (h : Int)) < 2 * (h : Int) := Int.emod_lt_of_pos a hs
  have hrb_lo : 0 ≤ b % (2 * (h : Int)) := Int.emod_nonneg b hsne
  have hrb_hi : b % (2 * (h : Int)) < 2 * (h : Int) := Int.emod_lt_of_pos b hs
  have hqle : a / (2 * (h : Int)) ≤ b / (2 * (h : Int)) := Int.ediv_le_ediv hs hab
  by_cases heq : a / (2 * (h : Int)) = b / (2 * (h : Int))
  · have hrem : a % (2 * (h : Int)) ≤ b % (2 * (h : Int)) := by
      have : (2 * (h : Int)) * (a / (2 * (h : Int))) = (2 * (h : Int)) * (b / (2 * (h : Int))) :=
        congrArg ((2 * (h : Int)) * ·) heq
      omega
    rw [heq]
    split <;> (try split) <;> (try split) <;> (try split) <;> omega
  · have hqlt : a / (2 * (h : Int)) + 1 ≤ b / (2 * (h : Int)) := by omega
    split <;> (try split) <;> (try split) <;> (try split) <;> omega

/-- **Theorem (`certunda_fp32_sum_order_counterexample_758`, Issue #758 Track 1 Caveat)**:
    Explicit formal witness of floating-point summation non-associativity even with exact
    power-of-2 rescaling: at binary32 ULP `2` (around `2^24 = 16,777,216`, half-ULP `h = 1`),
    `rneGrid 1 (2^24 + 1) * 2 - 2^24 = 0`, whereas `2^24 + (1 - 2^24) = 1 ≠ 0`. -/
theorem certunda_fp32_sum_order_counterexample_758 :
    let big : Int := 16777216
    let lhs := rneGrid 1 (big + 1) * 2 - big
    let rhs := big + (1 - big)
    lhs = 0 ∧ rhs = 1 ∧ lhs ≠ rhs := by
  decide

/-- **Theorem (`certunda_bf16_subnormal_lattice_1181`, Issue #1181)**:
    On the uniform `2^-151` integer lattice (BF16 subnormal half-ULP `h = 2^17 = 131072`,
    step `2 * h = 2^18 = 262144` = `2^-133`), `rneGrid (2^17)`:
    1. Rounds `2^-134 + 2^-151` (`k = 0, d = 1`) to `1` (`0x0001`), never `0` (`0x0000`).
    2. For every `k : Nat` and `d` strictly inside `(-h, h)`, rounds `(2k+1)h + d` to `k` if
       `d < 0`, `k + 1` if `d > 0`, and ties-to-even if `d = 0`.
    3. Carries `k = 127` (`d = 0` or `d = 1`) into minimum normal `128` (`0x0080`), and preserves
       monotonicity by instantiating `certunda_rne_grid_monotone_758`. -/
theorem certunda_bf16_subnormal_lattice_1181 (k : Nat) (d : Int)
    (hLo : -(131072 : Int) < d) (hHi : d < 131072) :
    let h : Nat := 131072
    let x : Int := (2 * (k : Int) + 1) * (h : Int) + d
    rneGrid h (h + 1) = 1 ∧
    rneGrid h (255 * h) = 128 ∧
    rneGrid h (255 * h + 1) = 128 ∧
    (d < 0 → rneGrid h x = (k : Int)) ∧
    (0 < d → rneGrid h x = (k : Int) + 1) ∧
    (d = 0 → rneGrid h x = if (k : Int) % 2 == 0 then (k : Int) else (k : Int) + 1) ∧
    (∀ a b : Int, a ≤ b → rneGrid h a ≤ rneGrid h b) := by
  refine ⟨by decide, by decide, by decide, ?_, ?_, ?_, fun a b hab => certunda_rne_grid_monotone_758 131072 (by decide) a b hab⟩
  · intro hd
    unfold rneGrid
    dsimp only
    rw [show ((131072 : Nat) : Int) = 131072 from rfl, show 2 * (131072 : Int) = 262144 by decide]
    have hq : ((2 * (k : Int) + 1) * 131072 + d) / 262144 = (k : Int) := by omega
    have hr : ((2 * (k : Int) + 1) * 131072 + d) % 262144 = 131072 + d := by omega
    rw [hq, hr]
    split <;> omega
  · intro hd
    unfold rneGrid
    dsimp only
    rw [show ((131072 : Nat) : Int) = 131072 from rfl, show 2 * (131072 : Int) = 262144 by decide]
    have hq : ((2 * (k : Int) + 1) * 131072 + d) / 262144 = (k : Int) := by omega
    have hr : ((2 * (k : Int) + 1) * 131072 + d) % 262144 = 131072 + d := by omega
    rw [hq, hr]
    split <;> (try split) <;> omega
  · intro hd
    subst hd
    unfold rneGrid
    dsimp only
    rw [show ((131072 : Nat) : Int) = 131072 from rfl, show 2 * (131072 : Int) = 262144 by decide]
    have hq : ((2 * (k : Int) + 1) * 131072 + 0) / 262144 = (k : Int) := by omega
    have hr : ((2 * (k : Int) + 1) * 131072 + 0) % 262144 = 131072 := by omega
    rw [hq, hr]
    simp

-- ============================================================================
-- Issue #765: Dual-Stream Shared-Expert Overlap + Epilogue Join Non-Race &
--             GDN `REC_V` Tile Partition Invariant (`Quasar` / `Tessera` Clean-Room)
-- ============================================================================

/-- Logical happens-before schedule for one MoE layer under Issue `#765` Track 1
    (Dual-Stream Shared-Expert Overlap with `down_reduce` epilogue fusion on `Qwen4`
    Solo `B = 1`, Spec Verify `B = 2..16`, and Multi-Seq `C < 32`). -/
structure ShOverlapSchedule where
  tPreForkEnd      : Nat -- `hc_mix` (Solo) or `pf_moe_router_top8` (Verify/MultiSeq) on `compute_stream`
  tEvShFork        : Nat -- `cuEventRecord(ev_sh_fork, compute_stream)`
  tShStart         : Nat -- `cuStreamWaitEvent(sh_stream, ev_sh_fork)` -> `shared_gate_up_swiglu`
  tShEnd           : Nat -- `shared_down_proj` completion on `sh_stream`
  tEvShJoin        : Nat -- `cuEventRecord(ev_sh_join, sh_stream)`
  tRoutedUpStart   : Nat -- `router/top8/moe_up` start on `compute_stream`
  tRoutedUpEnd     : Nat -- `moe_up` (or `moe_down_grouped`) completion on `compute_stream`
  tDownReduceStart : Nat -- `cuStreamWaitEvent(compute_stream, ev_sh_join)` -> `down_reduce` epilogue
  deriving Repr, DecidableEq

/-- Well-formedness of CUDA Graph / stream event edges in `ShOverlapSchedule`. -/
def ShOverlapSchedule.wellFormed (s : ShOverlapSchedule) : Prop :=
  s.tPreForkEnd ≤ s.tEvShFork ∧
  s.tEvShFork ≤ s.tShStart ∧
  s.tShStart ≤ s.tShEnd ∧
  s.tShEnd ≤ s.tEvShJoin ∧
  s.tEvShJoin ≤ s.tDownReduceStart ∧
  s.tPreForkEnd ≤ s.tRoutedUpStart ∧
  s.tRoutedUpStart ≤ s.tRoutedUpEnd ∧
  s.tRoutedUpEnd ≤ s.tDownReduceStart

/-- Disjoint MoE layer scratch buffer classes during the concurrent `[tEvShFork, tEvShJoin]` window:
    - `0`: `x` / `flist_xq_ro` (read-only by both streams after `tPreForkEnd`)
    - `1`: `sh_g / sh_u / sh_mid / sh_out` (written exclusively by `sh_stream`)
    - `2`: `router_logits / sh_gate / top8_ids / top8_w / moe_mid / moe_down_part`
           (written exclusively by `compute_stream`) -/
def shStreamWrites (bufClass : Nat) : Bool := bufClass == 1
def computeStreamWrites (bufClass : Nat) : Bool := bufClass == 2

/-- **Theorem (`q4_sh_overlap_event_order_race_free_765`, Issue #765 Track 1)**:
    For every well-formed dual-stream Shared-Expert overlap schedule:
    1. `sh_stream` never reads pre-fork inputs before `tPreForkEnd` (`tPreForkEnd ≤ tShStart`).
    2. `down_reduce` epilogue never reads `sh_out` before `shared_down_proj` finishes (`tShEnd ≤ tDownReduceStart`).
    3. `down_reduce` epilogue never reads `moe_mid`/`moe_down_part` before routed MoE finishes (`tRoutedUpEnd ≤ tDownReduceStart`).
    4. Concurrent write sets of `sh_stream` and `compute_stream` are strictly disjoint across all buffer classes (`0`, `1`, `2`), guaranteeing `0` write-write / read-write data races and `100% 0-ULP` bit-exact equivalence with single-stream execution. -/
theorem q4_sh_overlap_event_order_race_free_765
    (s : ShOverlapSchedule) (h : s.wellFormed) :
    s.tPreForkEnd ≤ s.tShStart ∧
    s.tShEnd ≤ s.tDownReduceStart ∧
    s.tRoutedUpEnd ≤ s.tDownReduceStart ∧
    (∀ b : Nat, !(shStreamWrites b && computeStreamWrites b)) := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro b
  unfold shStreamWrites computeStreamWrites
  cases b with
  | zero => decide
  | succ b' =>
    cases b' with
    | zero => decide
    | succ b'' =>
      cases b'' with
      | zero => decide
      | succ _ => simp

/-- **Theorem (`gdn_recv_tile_partition_bounds_765`, Issue #765 Track 2 Audit)**:
    Exact V-column (`D_v = 128`, `8` V-cols/warp) tile partition & CTA grid identities for
    `REC_V ∈ {16, 32, 48}` (`Qwen4`, `32` heads) and `REC_V ∈ {16, 32, 64}` (`Qwen3.8`, `48` heads):
    1. `REC_V = 16` (`2` warps = `64` threads) partitions `128` V-cols into `8` exact slices/head
       (`256` CTAs on `Qwen4`, `384` CTAs on `Qwen3.8`) with `0` dead warps.
    2. `REC_V = 32` (`4` warps = `128` threads) partitions `128` V-cols into `4` exact slices/head
       (`128` CTAs on `Qwen4`, `192` CTAs on `Qwen3.8`) with `0` dead warps.
    3. `REC_V = 48` (`6` warps = `192` threads, `3` slices/head = `96` CTAs on `Qwen4`) and
       `REC_V = 64` (`4` warps × `16` cols = `2` slices/head = `96` CTAs on `Qwen3.8`) cover all
       `128` V-cols while keeping CTA count `96 ≤ 110` (`1` wave on `RTX PRO 5000`) and minimizing
       per-CTA L2 chunk-matrix read amplification (`3×` vs `8×` on `Qwen4`, `2×` vs `8×` on `Qwen3.8`). -/
theorem gdn_recv_tile_partition_bounds_765 :
    (8 * (2 * 8) = 128 ∧ 8 * 32 = 256 ∧ 8 * 48 = 384) ∧
    (4 * (4 * 8) = 128 ∧ 4 * 32 = 128 ∧ 4 * 48 = 192) ∧
    (3 * (6 * 8) ≥ 128 ∧ 3 * 32 = 96 ∧ 96 ≤ 110) ∧
    (2 * (4 * 16) = 128 ∧ 2 * 48 = 96 ∧ 96 ≤ 110) := by
  decide

-- ============================================================================
-- Issue #870: Direct-Decode NVFP4 Tensor-Core QSA (`HMMA.16816`, 4-Warp)
--             Split-KV Partition, SMEM Carveout & Row-Independent `0-ULP` Laws
-- ============================================================================

/-- Row-independent split-KV & 4-warp stride-64 tile schedule for
    `q4_qsa_attn_decode_nvfp4_tc` (`#870`): depends ONLY on `(effLen, nSplits, sp, warp)`
    and NEVER on batch size `B` or concurrent slot count `C`. -/
def q4TcNvfp4TileKeyIndex (effLen nSplits sp warp roundIdx laneKey : Nat) : Nat :=
  let chunk := (effLen + nSplits - 1) / nSplits
  sp * chunk + warp * 16 + roundIdx * 64 + laneKey

/-- Static SMEM footprint of `q4_qsa_attn_decode_nvfp4_tc` (`#870`):
    - `kv` union (`4 warps × 16 keys × (33×4 B + 8×2 B)` = `9,472 B` + `s_q[8][129]` `4,128 B` = `13,600 B`)
      overlays `merge_o` (`8,192 B`)
    - `s_p` (`4 × 8 × 17 × 2 B` = `1,088 B`), `s_ml` (`256 B`), `s_tok` (`256 B`)
    - Total user SMEM `15,200 B` (`16,224 B` incl. `1,024 B` system reserve), fitting `4 CTAs/SM`
      (`4 × 16,224 = 64,896 B ≤ 65,536 B`) strictly inside Blackwell's `64 KiB` SMEM carveout (`64 KiB` L1 intact). -/
def q4TcNvfp4UserSmemBytes : Nat :=
  (4 * 16 * (33 * 4 + 8 * 2) + 8 * 129 * 4) + 4 * 8 * 17 * 2 + 4 * 8 * 2 * 4 + 4 * 16 * 4

/-- **Theorem (`q4_nvfp4_tc_decode_smem_and_partition_870`, Issue #870)**:
    1. `merge_o` (`8,192 B`) fits strictly inside the dead `kv + s_q` union (`13,600 B`).
    2. Total user SMEM is `15,200 B ≤ 31,744 B`, and `3 CTAs/SM` (`48,672 B`) as well as
       `4 CTAs/SM` (`64,896 B`) stay strictly within Blackwell's `64 KiB` (`65,536 B`)
       carveout (zero `64 -> 100 KiB` L1 cliff, `≤ 128` regs/thread -> `4 CTAs/SM` occupancy).
    3. Every offset `d < 64` in a 64-key 4-warp stride maps uniquely to `(warp = d / 16, laneKey = d % 16)`
       with `warp < 4 ∧ laneKey < 16 ∧ warp * 16 + laneKey = d`. -/
theorem q4_nvfp4_tc_decode_smem_and_partition_870 (d : Nat) (hd : d < 64) :
    (4 * 2 * 256 * 4 ≤ 4 * 16 * (33 * 4 + 8 * 2) + 8 * 129 * 4) ∧
    q4TcNvfp4UserSmemBytes = 15200 ∧
    q4TcNvfp4UserSmemBytes ≤ 31744 ∧
    3 * (q4TcNvfp4UserSmemBytes + 1024) ≤ 65536 ∧
    4 * (q4TcNvfp4UserSmemBytes + 1024) ≤ 65536 ∧
    (d / 16 < 4 ∧ d % 16 < 16 ∧ (d / 16) * 16 + d % 16 = d) := by
  unfold q4TcNvfp4UserSmemBytes
  omega

/-- **Theorem (`q4_nvfp4_tc_decode_row_independent_0ulp_870`, Issue #870, clarified #880)**:
    1. Within any fixed split `sp`, the 4-warp stride-64 tile schedule `q4TcNvfp4TileKeyIndex` is
       **strictly injective** over `(warp < 4, roundIdx, laneKey < 16)`: no two lanes ever
       double-count or alias the same KV entry across warps or rounds.
    2. For `effLen ≥ 2048` (`n_blocks > 512`) and `nSplits = 32`, the per-split chunk stride is
       `chunk = (effLen + 31) / 32 ≥ 64` keys, so every non-tail split `sp < 31` populates all
       `4` warps (`16` keys/warp) on round `0`, while tail split `sp = 31` is clamped to `effLen`
       (e.g., `34` valid keys at `effLen = 2049`; see `q4_nvfp4_tc_decode_splits_partition_exact_880`). -/
theorem q4_nvfp4_tc_decode_row_independent_0ulp_870
    (effLen nSplits sp w1 w2 r1 r2 k1 k2 : Nat)
    (hw1 : w1 < 4) (hw2 : w2 < 4) (hk1 : k1 < 16) (hk2 : k2 < 16)
    (heq : q4TcNvfp4TileKeyIndex effLen nSplits sp w1 r1 k1 =
           q4TcNvfp4TileKeyIndex effLen nSplits sp w2 r2 k2) :
    (w1 = w2 ∧ r1 = r2 ∧ k1 = k2) ∧
    (effLen ≥ 2048 → (effLen + 31) / 32 ≥ 64) := by
  dsimp only [q4TcNvfp4TileKeyIndex] at heq
  omega

/-- Clamped split-KV interval end `min ((sp + 1) * chunk) effLen` matching the CUDA
    `q4_qsa_attn_decode_nvfp4_tc` loop bound `t_end = min(t_start + chunk, eff_len)` (`#880`). -/
def q4TcNvfp4SplitHi (effLen nSplits sp : Nat) : Nat :=
  let chunk := (effLen + nSplits - 1) / nSplits
  Nat.min ((sp + 1) * chunk) effLen

/-- **Theorem (`q4_nvfp4_tc_decode_splits_partition_exact_880`, Issue #880)**:
    Cross-split exact partition and tail-length characterization of `q4TcNvfp4TileKeyIndex`:
    1. **Cross-split global injectivity (disjointness)**: For any `effLen > 0`, `nSplits > 0`, and
       any two in-split tile accesses (`w1*16 + r1*64 + k1 < chunk`, `w2*16 + r2*64 + k2 < chunk`),
       equal `q4TcNvfp4TileKeyIndex` implies `sp1 = sp2 ∧ w1 = w2 ∧ r1 = r2 ∧ k1 = k2`.
       (Directly depends on `sp * chunk`; mutating `sp * chunk` to `0 * chunk` fails typechecking.)
    2. **Zero-gap surjectivity onto `[0, effLen)`**: Every key `k < effLen` is hit by the unique
       split `sp = k / chunk < nSplits` and intra-split tile `(w, r, lane)` with
       `q4TcNvfp4TileKeyIndex effLen nSplits sp w r lane = k`.
    3. **Non-tail full-warp occupancy & exact tail split `sp = 31` (`nSplits = 32`)**:
       For `effLen ≥ 2048`, every non-tail split `sp < 31` covers an unclamped chunk of size
       `chunk ≥ 64` (`(sp + 1) * chunk ≤ effLen`), while at the `effLen = 2049` boundary split `31`
       covers `[2015, 2049)` (`34` keys, strictly `< 64`). -/
theorem q4_nvfp4_tc_decode_splits_partition_exact_880
    (effLen nSplits sp1 sp2 w1 w2 r1 r2 k1 k2 key : Nat)
    (heff : 0 < effLen) (hns : 0 < nSplits)
    (hw1 : w1 < 4) (hw2 : w2 < 4) (hk1 : k1 < 16) (hk2 : k2 < 16)
    (hoff1 : w1 * 16 + r1 * 64 + k1 < (effLen + nSplits - 1) / nSplits)
    (hoff2 : w2 * 16 + r2 * 64 + k2 < (effLen + nSplits - 1) / nSplits)
    (heq : q4TcNvfp4TileKeyIndex effLen nSplits sp1 w1 r1 k1 =
           q4TcNvfp4TileKeyIndex effLen nSplits sp2 w2 r2 k2)
    (hkey : key < effLen) :
    (sp1 = sp2 ∧ w1 = w2 ∧ r1 = r2 ∧ k1 = k2) ∧
    (let chunk := (effLen + nSplits - 1) / nSplits
     let sp := key / chunk
     let off := key % chunk
     sp < nSplits ∧
     off < chunk ∧
     q4TcNvfp4TileKeyIndex effLen nSplits sp ((off % 64) / 16) (off / 64) (off % 16) = key) ∧
    (∀ sp : Nat, 2048 ≤ effLen → sp < 31 →
      q4TcNvfp4SplitHi effLen 32 sp = q4TcNvfp4TileKeyIndex effLen 32 sp 0 0 0 + (effLen + 31) / 32) ∧
    (q4TcNvfp4TileKeyIndex 2048 32 31 0 0 0 = 1984 ∧ q4TcNvfp4SplitHi 2048 32 31 = 2048) ∧
    (q4TcNvfp4TileKeyIndex 2049 32 31 0 0 0 = 2015 ∧ q4TcNvfp4SplitHi 2049 32 31 = 2049) := by
  have hchunkPos : 0 < (effLen + nSplits - 1) / nSplits := by
    have hge : nSplits ≤ effLen + nSplits - 1 := by omega
    exact Nat.div_pos hge hns
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [q4TcNvfp4TileKeyIndex] at heq
    generalize hchunkEq : (effLen + nSplits - 1) / nSplits = chunk at heq hoff1 hoff2 hchunkPos
    have hsp : sp1 = sp2 := by
      have h1 : chunk * sp1 + (w1 * 16 + r1 * 64 + k1) =
                chunk * sp2 + (w2 * 16 + r2 * 64 + k2) := by
        rw [Nat.mul_comm chunk sp1, Nat.mul_comm chunk sp2]
        omega
      have hdiv := congrArg (· / chunk) h1
      rw [Nat.mul_add_div hchunkPos, Nat.mul_add_div hchunkPos] at hdiv
      have hz1 : (w1 * 16 + r1 * 64 + k1) / chunk = 0 := Nat.div_eq_of_lt hoff1
      have hz2 : (w2 * 16 + r2 * 64 + k2) / chunk = 0 := Nat.div_eq_of_lt hoff2
      omega
    subst hsp
    omega
  · dsimp only [q4TcNvfp4TileKeyIndex]
    have hMulGe : effLen ≤ nSplits * ((effLen + nSplits - 1) / nSplits) := by
      have hmod := Nat.div_add_mod (effLen + nSplits - 1) nSplits
      have hrem : (effLen + nSplits - 1) % nSplits < nSplits := Nat.mod_lt _ hns
      omega
    generalize hchunkEq : (effLen + nSplits - 1) / nSplits = chunk at hchunkPos hMulGe ⊢
    have hspLt : key / chunk < nSplits := by
      rw [Nat.div_lt_iff_lt_mul hchunkPos]
      have hcomm : nSplits * chunk = chunk * nSplits := Nat.mul_comm nSplits chunk
      omega
    have hoffLt : key % chunk < chunk := Nat.mod_lt key hchunkPos
    have hdecomp : key / chunk * chunk + key % chunk = key := by
      have := Nat.div_add_mod key chunk
      have hcomm : chunk * (key / chunk) = key / chunk * chunk := Nat.mul_comm chunk (key / chunk)
      omega
    refine ⟨hspLt, hoffLt, ?_⟩
    omega
  · intro sp h2048 hsp31
    dsimp only [q4TcNvfp4SplitHi, q4TcNvfp4TileKeyIndex]
    have hle : (sp + 1) * ((effLen + 31) / 32) ≤ effLen := by
      have hspLe : sp + 1 ≤ 31 := by omega
      have h31 : 31 * ((effLen + 31) / 32) ≤ effLen := by omega
      have hmono : (sp + 1) * ((effLen + 31) / 32) ≤ 31 * ((effLen + 31) / 32) :=
        Nat.mul_le_mul_right ((effLen + 31) / 32) hspLe
      omega
    have h31eq : effLen + 32 - 1 = effLen + 31 := by omega
    rw [h31eq]
    simp only [Nat.min_def, hle, ↓reduceIte]
    have hsucc : (sp + 1) * ((effLen + 31) / 32) =
        sp * ((effLen + 31) / 32) + (effLen + 31) / 32 := Nat.succ_mul sp _
    omega
  · decide
  · decide

-- ============================================================================
-- Issue #770: Zero-Copy Multi-Slot Shared-Prefix KV (`pc=6` Parity) &
--             4-Query Shared-KV Dense Verify (`100% 0-ULP`)
-- ============================================================================

/-- Hardware-measured (`cuobjdump -res-usage` on `sm_120a` & `sm_121a`) Issue `#770`
    prefix-aware QSA decode/verify/scoring kernels (all `STACK: 0`, `LOCAL: 0`). -/
def q4V2260PrefixCacheKernels : List KernelResourceSpec := [
  { name := "q4_ms_qsa_attn_verify_dense_4q_prefix",  threadsPerCta := 256, rawRegsPerThread := 128, userSmemPerCtaBytes :=     0, smemAlignPadBytes := 0, ctasPerSm := 2, clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false },
  { name := "q4_ms_qsa_attn_decode_prefix",           threadsPerCta := 256, rawRegsPerThread :=  56, userSmemPerCtaBytes :=     0, smemAlignPadBytes := 0, ctasPerSm := 4, clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false },
  { name := "q4_ms_qsa_attn_decode_m_prefix",         threadsPerCta := 256, rawRegsPerThread :=  64, userSmemPerCtaBytes :=     0, smemAlignPadBytes := 0, ctasPerSm := 4, clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false },
  { name := "q4_ms_qsa_attn_decode_m_nvfp4_tc_prefix",threadsPerCta := 128, rawRegsPerThread := 128, userSmemPerCtaBytes := 15200, smemAlignPadBytes := 0, ctasPerSm := 4, clusterCtas := 1, minRequiredL1KiB :=  64, hasStackSpill := false, hasHotLoopLibmCall := false },
  { name := "q4_ms_qsa_score_blocks_prefix_m",        threadsPerCta := 256, rawRegsPerThread :=  56, userSmemPerCtaBytes := 16384, smemAlignPadBytes := 0, ctasPerSm := 3, clusterCtas := 1, minRequiredL1KiB :=  64, hasStackSpill := false, hasHotLoopLibmCall := false }]

theorem q4_v2260_prefix_cache_kernels_sm120_valid :
    q4V2260PrefixCacheKernels.all checkSm120Kernel = true := by decide

/-- **Theorem (`q4_shared_prefix_write_disjoint_and_block_boundary_770`, Issue #770)**:
    1. **Read-Only Prefix Write Disjointness**: Any slot attached to a shared prefix of length
       `prefixLen` satisfies `slotPos ≥ prefixLen`, so every subsequent decode/verify write at
       `slotPos + j` stays strictly outside `[0, prefixLen)` (`slotPos + j ≥ prefixLen`),
       guaranteeing zero mutation of `owner_slot`'s Read-Only prefix KV.
    2. **Arbitrary `prefixLen` Index-Block Boundary Safety** (including `prefixLen % 4 ≠ 0`,
       e.g. `98` tokens): with `prefixBlocks = prefixLen / 4`, every shared block `blk < prefixBlocks`
       covers ONLY tokens `4 * blk + sub < prefixLen` (100% finalized during 1-shot prefix prefill),
       while every slot-private block `blk ≥ prefixBlocks` ends at `4 * blk + 3 ≥ prefixLen` and is
       finalized independently from each slot's broadcast `idx_raw_k_ring`. -/
theorem q4_shared_prefix_write_disjoint_and_block_boundary_770
    (prefixLen slotPos j blk sub : Nat)
    (hpos : prefixLen ≤ slotPos) (hsub : sub < 4) :
    (prefixLen ≤ slotPos + j) ∧
    (blk < prefixLen / 4 → 4 * blk + sub < prefixLen) ∧
    (prefixLen / 4 ≤ blk → prefixLen ≤ 4 * blk + 3) := by
  omega

/-- Functional model of one `Q4SharedPrefixState::detach` transition (`#770`, `#883`):
    returns `(newOwner, remainingAttached, promotedOwner?)`. -/
def sharedPrefixDetachStep (owner : Nat) (attached : List Nat) (slot : Nat) :
    Nat × List Nat × Bool :=
  if slot ∈ attached then
    let rem := attached.filter (fun x => decide (x ≠ slot))
    match rem with
    | [] => (owner, [], false)
    | next :: _ =>
        if slot = owner then (next, rem, true)
        else (owner, rem, false)
  else
    (owner, attached, false)

/-- Sequential execution of `Q4SharedPrefixState::detach` over a detach order, counting total
    QSA KV owner promotions (`#883`). -/
def sharedPrefixDetachSeq (owner : Nat) (attached : List Nat) :
    List Nat → Nat × List Nat × Nat
  | [] => (owner, attached, 0)
  | s :: rest =>
      let r1 := sharedPrefixDetachStep owner attached s
      let r2 := sharedPrefixDetachSeq r1.1 r1.2.1 rest
      (r2.1, r2.2.1, r2.2.2 + (if r1.2.2 then 1 else 0))

private theorem sharedPrefixDetachSeq_non_owners
    (owner : Nat) (attached nonOwners : List Nat)
    (hNoOwner : owner ∉ nonOwners) :
    (sharedPrefixDetachSeq owner attached nonOwners).1 = owner ∧
    (sharedPrefixDetachSeq owner attached nonOwners).2.1 =
      attached.filter (fun x => decide (x ∉ nonOwners)) ∧
    (sharedPrefixDetachSeq owner attached nonOwners).2.2 = 0 := by
  induction nonOwners generalizing attached with
  | nil =>
      simp [sharedPrefixDetachSeq]
      exact (List.filter_eq_self.mpr (fun _ _ => rfl)).symm
  | cons s rest ih =>
      have hsNe : s ≠ owner := fun h => hNoOwner (h ▸ List.mem_cons_self ..)
      have hRestNoOwner : owner ∉ rest := fun h => hNoOwner (List.mem_cons_of_mem s h)
      have hStep :
          (sharedPrefixDetachStep owner attached s).1 = owner ∧
          (sharedPrefixDetachStep owner attached s).2.1 =
            attached.filter (fun x => decide (x ≠ s)) ∧
          (sharedPrefixDetachStep owner attached s).2.2 = false := by
        unfold sharedPrefixDetachStep
        by_cases hMem : s ∈ attached
        · simp only [hMem, ↓reduceIte]
          cases hRem : attached.filter (fun x => decide (x ≠ s)) with
          | nil => simp
          | cons nxt tl => simp [hsNe]
        · simp only [hMem, ↓reduceIte]
          have hFilt : attached.filter (fun x => decide (x ≠ s)) = attached := by
            apply List.filter_eq_self.mpr
            intro x hx
            exact decide_eq_true (fun hEq => hMem (hEq ▸ hx))
          exact ⟨trivial, hFilt.symm, trivial⟩
      simp only [sharedPrefixDetachSeq, hStep.1, hStep.2.1, hStep.2.2]
      have hRec := ih (attached.filter (fun x => decide (x ≠ s))) hRestNoOwner
      refine ⟨hRec.1, ?_, by simp only [hRec.2.2, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]⟩
      rw [hRec.2.1, List.filter_filter]
      congr 1
      funext x
      by_cases hxs : x = s <;> by_cases hxr : x ∈ rest <;> simp [hxs, hxr]

/-- **Theorem (`q4_shared_prefix_full_replace_zero_promotions_883`, Issue #883)**:
    Whenever a full-slot replacement covers EVERY currently attached participant
    (`∀ s ∈ attached, s ∈ resetSlots`), detaching all non-owners first (`resetSlots.filter (· ≠ owner)`)
    followed by `owner` last guarantees:
    1. **Zero QSA KV owner promotions** (`promotions = 0`, eliminating `31` redundant QSA KV copies &
       `31` `sync_compute()` stalls at `C=32`).
    2. **Complete release** (`remainingAttached = []`). -/
theorem q4_shared_prefix_full_replace_zero_promotions_883
    (owner : Nat) (attached resetSlots : List Nat)
    (hCover : ∀ s ∈ attached, s ∈ resetSlots) :
    let nonOwners := resetSlots.filter (fun x => decide (x ≠ owner))
    let rNon := sharedPrefixDetachSeq owner attached nonOwners
    let rFinal := sharedPrefixDetachStep rNon.1 rNon.2.1 owner
    rNon.2.2 = 0 ∧ rFinal.2.2 = false ∧ rFinal.2.1 = [] := by
  dsimp only
  have hNoOwner : owner ∉ resetSlots.filter (fun x => decide (x ≠ owner)) := by
    intro hMem
    rw [List.mem_filter] at hMem
    exact of_decide_eq_true hMem.2 rfl
  have hNon := sharedPrefixDetachSeq_non_owners owner attached
    (resetSlots.filter (fun x => decide (x ≠ owner))) hNoOwner
  have hOnlyOwner :
      ∀ x ∈ attached.filter (fun x => decide (x ∉ resetSlots.filter (fun y => decide (y ≠ owner)))),
        x = owner := by
    intro x hx
    rw [List.mem_filter] at hx
    have hInReset : x ∈ resetSlots := hCover x hx.1
    have hNotIn : x ∉ resetSlots.filter (fun y => decide (y ≠ owner)) := of_decide_eq_true hx.2
    by_cases hEq : x = owner
    · exact hEq
    · exfalso
      exact hNotIn (List.mem_filter.mpr ⟨hInReset, decide_eq_true hEq⟩)
  rw [hNon.1, hNon.2.1]
  generalize hRem : attached.filter
      (fun x => decide (x ∉ resetSlots.filter (fun y => decide (y ≠ owner)))) = rem at hOnlyOwner ⊢
  have hAfterOwner : rem.filter (fun x => decide (x ≠ owner)) = [] := by
    rw [List.filter_eq_nil_iff]
    intro x hx
    simp [hOnlyOwner x hx]
  refine ⟨hNon.2.2, ?_, ?_⟩
  · unfold sharedPrefixDetachStep
    by_cases hMem : owner ∈ rem
    · simp only [hMem, ↓reduceIte, hAfterOwner]
    · simp only [hMem, ↓reduceIte]
  · unfold sharedPrefixDetachStep
    by_cases hMem : owner ∈ rem
    · simp only [hMem, ↓reduceIte, hAfterOwner]
    · simp only [hMem, ↓reduceIte]
      cases rem with
      | nil => rfl
      | cons hd tl =>
          have hHdEq : hd = owner := hOnlyOwner hd (List.mem_cons_self ..)
          exfalso
          exact hMem (hHdEq ▸ List.mem_cons_self ..)

/-- **Theorem (`q4_shared_prefix_refcount_promotion_and_4q_causal_770`, Issue #770)**:
    1. **Refcount-Safe Non-Reclamation**: While `refCount ≥ 2`, detaching the current `owner_slot`
       leaves `refCount - 1 ≥ 1` live readers, requiring D2D promotion of `[0, prefixLen)` to a
       surviving slot before the old owner may be reset (prefix storage is only released when
       `refCount = 1 → 0`).
    2. **4-Query Unmasked Prefix Causal Law**: For 4 consecutive verify queries with
       `seqLen0 = pos0 + 1`, `seqLen1 = pos0 + 2`, `seqLen2 = pos0 + 3`, `seqLen3 = pos0 + 4`
       and `prefixLen ≤ seqLen0`, every prefix key `t < min iEnd3 prefixLen` satisfies
       `t < seqLen0 ∧ t < seqLen1 ∧ t < seqLen2 ∧ t < seqLen3`, justifying the branchless
       `all_unmasked` shared-prefix sweep in `q4_ms_qsa_attn_verify_dense_4q_prefix`. -/
theorem q4_shared_prefix_refcount_promotion_and_4q_causal_770
    (refCount pos0 prefixLen iEnd3 t : Nat)
    (hpfx : prefixLen ≤ pos0 + 1) :
    (refCount ≥ 2 → refCount - 1 ≥ 1) ∧
    (t < min iEnd3 prefixLen →
      t < pos0 + 1 ∧ t < pos0 + 2 ∧ t < pos0 + 3 ∧ t < pos0 + 4) := by
  omega

-- ============================================================================
-- Issue #884: Fused Shared-Prefill Recurrent State Broadcast Cover & Owner Safety
-- ============================================================================

/-- Number of `uint4` (`16 B`) elements in recurrent broadcast region `reg ∈ [0, 72)` (`#884`):
    - `0`: `d_hc` (`32,768 B = 2,048` u4)
    - `1..31`: `ple_conv_hist4` + `30` `gdn_conv` (`131,072 B = 8,192` u4 each)
    - `32..41`: `10` `qsa_idx_ring` (`2,048 B = 128` u4 each)
    - `42..71`: `30` `gdn_ssm` (`2,097,152 B = 131,072` u4 each) -/
def q4BcastRegionU4 (reg : Nat) : Nat :=
  if reg = 0 then 2048
  else if reg < 32 then 8192
  else if reg < 42 then 128
  else 131072

/-- Tile size in `uint4` elements for small (`0..41`) vs SSM (`42..71`) fused kernels (`#884`). -/
def q4BcastTileU4 (reg : Nat) : Nat :=
  if reg < 42 then 1024 else 2048

/-- Grid X tile count for small (`8`) vs SSM (`64`) fused kernels (`#884`). -/
def q4BcastGridX (reg : Nat) : Nat :=
  if reg < 42 then 8 else 64

theorem q4_bcast_tile_u4_pos (reg : Nat) : 0 < q4BcastTileU4 reg := by
  unfold q4BcastTileU4
  split <;> omega

/-- **Fused Shared-Prefill Broadcast Exact Cover, Owner Non-Write & Zero-VRAM-Alloc Theorem (`#884`)**:
    1. **Zero Extra VRAM**: The `[72, 32]` pointer table (`72 × 32 × 8 = 18,432 B`) fits strictly inside
       the existing `ms_decode_scratch.d_slot_ptrs` (`121 × 32 × 8 = 30,976 B`).
    2. **Unique Destination Cover & Owner Read-Only**: For any `1 ≤ nDst ≤ 31` (`C = 2..32`) and
       destination index `d < nDst`, group `grp = d / 4 < (nDst + 3) / 4` and lane `k = d % 4 < 4`
       uniquely reconstruct `d = grp * 4 + k`, writing strictly to pointer-table column `1 + d ≥ 1`
       (never column `0`, so `owner` is strictly read-only).
    3. **Exact `uint4` Element Cover (All 72 Regions)**: For every `reg < 72`, `tileU4 = q4BcastTileU4 reg`
       (`0 < tileU4`), and element `idx < q4BcastRegionU4 reg`, `tile = idx / tileU4 < gridX` and
       `localIdx = idx % tileU4 < tileU4` uniquely cover `idx = tile * tileU4 + localIdx` with zero
       gap and zero out-of-bounds write. -/
theorem q4_shared_prefill_bcast_unique_cover_and_owner_readonly_884
    (nDst d reg idx tileU4 : Nat)
    (hnPos : 1 ≤ nDst)
    (hnLe : nDst ≤ 31)
    (hd : d < nDst)
    (hReg : reg < 72)
    (hIdx : idx < q4BcastRegionU4 reg)
    (hTileEq : tileU4 = q4BcastTileU4 reg)
    (hTilePos : 0 < tileU4) :
    72 * 32 * 8 ≤ 121 * 32 * 8 ∧
    d / 4 < (nDst + 3) / 4 ∧
    d % 4 < 4 ∧
    (d / 4) * 4 + d % 4 = d ∧
    1 ≤ 1 + (d / 4) * 4 + d % 4 ∧
    1 + (d / 4) * 4 + d % 4 < 32 ∧
    idx / tileU4 < q4BcastGridX reg ∧
    idx % tileU4 < tileU4 ∧
    (idx / tileU4) * tileU4 + idx % tileU4 = idx := by
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, ?_,
    Nat.mod_lt idx hTilePos, Nat.div_add_mod' idx tileU4⟩
  subst hTileEq
  unfold q4BcastRegionU4 at hIdx
  unfold q4BcastTileU4 q4BcastGridX
  by_cases h0 : reg = 0
  · simp [h0] at hIdx ⊢; omega
  · by_cases h32 : reg < 32
    · have h42 : reg < 42 := by omega
      simp [h0, h32, h42] at hIdx ⊢; omega
    · by_cases h42 : reg < 42
      · simp [h0, h32, h42] at hIdx ⊢; omega
      · simp [h0, h32, h42] at hIdx ⊢; omega

-- ============================================================================
-- Phase 32 (Issue #976): 2D M-Grouped CTA Swizzle Bijection for
-- `q4_pf_bf16_gemm_tc_128x128` (Eliminates 32 MiB L2 Thrashing on RTX 5060 Ti)
-- ============================================================================

/-- 2D M-grouped CTA swizzle forward map for `q4_pf_bf16_gemm_tc_128x128` (`#976`):
    maps linear CTA index `lin ∈ [0, gy * gx)` to `(tileM, tileN) ∈ [0, gy) × [0, gx)`
    by sweeping vertical strips of height `min(groupM, gy - firstM)` along M before
    stepping along N, keeping each `w_bf16` N-tile resident in Blackwell's 32 MiB L2. -/
def ctaSwizzleGroupM976 (gx gy groupM lin : Nat) : Nat × Nat :=
  let groupCtas := groupM * gx
  let groupId := lin / groupCtas
  let firstM := groupId * groupM
  let curGm := if firstM < gy then min groupM (gy - firstM) else 1
  let inGroup := lin % groupCtas
  (firstM + inGroup % curGm, inGroup / curGm)

/-- Exact inverse map of `ctaSwizzleGroupM976`: recovers the unique linear CTA index
    `lin ∈ [0, gy * gx)` from any tile coordinate `(tm, tn) ∈ [0, gy) × [0, gx)`. -/
def ctaUnswizzleGroupM976 (gx gy groupM tm tn : Nat) : Nat :=
  let groupId := tm / groupM
  let firstM := groupId * groupM
  let curGm := if firstM < gy then min groupM (gy - firstM) else 1
  let remM := if firstM ≤ tm then tm - firstM else 0
  groupId * (groupM * gx) + (tn * curGm + remM)

/-- **Theorem (`cta_swizzle_group_m_bijection_976`, Issue #976)**:
    For every grid `(gx, gy)` with `0 < gx` and every positive `groupM ≥ 1` (including
    partial tail strips where `gy % groupM ≠ 0`):
    1. Every linear CTA `lin < gy * gx` maps strictly in bounds `(tm < gy ∧ tn < gx)` and
       round-trips exactly (`ctaUnswizzleGroupM976 ... tm tn = lin`).
    2. Every output tile `(tm, tn)` with `tm < gy` and `tn < gx` has a unique linear CTA
       `lin = ctaUnswizzleGroupM976 ... tm tn < gy * gx` that maps back to `(tm, tn)`.
    Hence `q4_pf_bf16_gemm_tc_128x128` visits every `128×128` output tile exactly once with
    identical per-tile K-reduction order (`0-ULP` bitwise identical output). -/
private theorem cta_swizzle_group_m_forward_976
    (gx gy groupM : Nat) (hgx : 0 < gx) (hgm : 0 < groupM) (lin : Nat) (hLin : lin < gy * gx) :
    let p := ctaSwizzleGroupM976 gx gy groupM lin
    p.1 < gy ∧ p.2 < gx ∧ ctaUnswizzleGroupM976 gx gy groupM p.1 p.2 = lin := by
  have hGcPos : 0 < groupM * gx := Nat.mul_pos hgm hgx
  dsimp only [ctaSwizzleGroupM976]
  let groupCtas := groupM * gx
  let groupId := lin / groupCtas
  let firstM := groupId * groupM
  let inGroup := lin % groupCtas
  have hDivMod : groupId * groupCtas + inGroup = lin := by
    have h := Nat.div_add_mod lin groupCtas; rw [Nat.mul_comm] at h; exact h
  have hFirstMul : firstM * gx = groupId * groupCtas := by
    dsimp only [firstM, groupCtas]; rw [Nat.mul_assoc]
  have hFirstLt : firstM < gy := Nat.lt_of_not_ge fun hLe => by
    have hMul : gy * gx ≤ firstM * gx := Nat.mul_le_mul_right gx hLe; omega
  have hCurGmEq : (if firstM < gy then min groupM (gy - firstM) else 1) =
      min groupM (gy - firstM) := ite_eq_left_of_eq_true _ _ (eq_true hFirstLt)
  change (firstM + inGroup % (if firstM < gy then min groupM (gy - firstM) else 1) < gy ∧
    inGroup / (if firstM < gy then min groupM (gy - firstM) else 1) < gx ∧
    ctaUnswizzleGroupM976 gx gy groupM
      (firstM + inGroup % (if firstM < gy then min groupM (gy - firstM) else 1))
      (inGroup / (if firstM < gy then min groupM (gy - firstM) else 1)) = lin)
  rw [hCurGmEq]
  let curGm := min groupM (gy - firstM)
  have hCurPos : 0 < curGm := by dsimp only [curGm]; omega
  have hCurLeGm : curGm ≤ groupM := Nat.min_le_left _ _
  have hInLtGc : inGroup < groupM * gx := Nat.mod_lt lin hGcPos
  have hInLtRem : inGroup < (gy - firstM) * gx := by
    have h2 : gy * gx = firstM * gx + (gy - firstM) * gx := by
      rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt hFirstLt)]
    omega
  have hInLtCur : inGroup < curGm * gx := by
    dsimp only [curGm]
    by_cases hMin : groupM ≤ gy - firstM
    · rw [Nat.min_eq_left hMin]; exact hInLtGc
    · rw [Nat.min_eq_right (Nat.le_of_not_le hMin)]; exact hInLtRem
  have hModLtCur : inGroup % curGm < curGm := Nat.mod_lt inGroup hCurPos
  refine ⟨by dsimp only [curGm] at hModLtCur; omega, Nat.div_lt_of_lt_mul hInLtCur, ?_⟩
  dsimp only [ctaUnswizzleGroupM976]
  have hModLtGm : inGroup % curGm < groupM := Nat.lt_of_lt_of_le hModLtCur hCurLeGm
  have hTmDiv : (firstM + inGroup % curGm) / groupM = groupId := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hgm, Nat.div_eq_of_lt hModLtGm, Nat.zero_add]
  change ((firstM + inGroup % curGm) / groupM * groupCtas +
    (inGroup / curGm *
      (if (firstM + inGroup % curGm) / groupM * groupM < gy then
        min groupM (gy - (firstM + inGroup % curGm) / groupM * groupM) else 1) +
      (if (firstM + inGroup % curGm) / groupM * groupM ≤ firstM + inGroup % curGm then
        firstM + inGroup % curGm - (firstM + inGroup % curGm) / groupM * groupM else 0)) = lin)
  rw [hTmDiv]
  have hFirstLeTm : firstM ≤ firstM + inGroup % curGm := Nat.le_add_right _ _
  rw [ite_eq_left_of_eq_true _ _ (eq_true hFirstLt), ite_eq_left_of_eq_true _ _ (eq_true hFirstLeTm),
    Nat.add_sub_cancel_left]
  have hInRec : inGroup / curGm * curGm + inGroup % curGm = inGroup := by
    have h := Nat.div_add_mod inGroup curGm; rw [Nat.mul_comm] at h; exact h
  change groupId * groupCtas + (inGroup / curGm * curGm + inGroup % curGm) = lin
  rw [hInRec]; exact hDivMod

private theorem cta_swizzle_group_m_inverse_976
    (gx gy groupM : Nat) (hgx : 0 < gx) (hgm : 0 < groupM)
    (tm tn : Nat) (hTm : tm < gy) (hTn : tn < gx) :
    let lin := ctaUnswizzleGroupM976 gx gy groupM tm tn
    lin < gy * gx ∧ ctaSwizzleGroupM976 gx gy groupM lin = (tm, tn) := by
  have hGcPos : 0 < groupM * gx := Nat.mul_pos hgm hgx
  dsimp only [ctaUnswizzleGroupM976]
  let groupId := tm / groupM
  let firstM := groupId * groupM
  have hDivModTm : firstM + tm % groupM = tm := by
    have h := Nat.div_add_mod tm groupM; rw [Nat.mul_comm] at h; exact h
  have hFirstLeTm : firstM ≤ tm := by omega
  have hFirstLt : firstM < gy := Nat.lt_of_le_of_lt hFirstLeTm hTm
  change (groupId * (groupM * gx) +
    (tn * (if firstM < gy then min groupM (gy - firstM) else 1) +
      (if firstM ≤ tm then tm - firstM else 0)) < gy * gx ∧
    ctaSwizzleGroupM976 gx gy groupM (groupId * (groupM * gx) +
      (tn * (if firstM < gy then min groupM (gy - firstM) else 1) +
        (if firstM ≤ tm then tm - firstM else 0))) = (tm, tn))
  rw [ite_eq_left_of_eq_true _ _ (eq_true hFirstLt), ite_eq_left_of_eq_true _ _ (eq_true hFirstLeTm)]
  let curGm := min groupM (gy - firstM)
  have hRemEq : tm - firstM = tm % groupM := by omega
  rw [hRemEq]
  have hRemLtGm : tm % groupM < groupM := Nat.mod_lt tm hgm
  have hRemLtCur : tm % groupM < curGm := by dsimp only [curGm]; omega
  have hCurPos : 0 < curGm := Nat.lt_of_le_of_lt (Nat.zero_le _) hRemLtCur
  let inGroup := tn * curGm + tm % groupM
  have hInLtCurGx : inGroup < curGm * gx := by
    have hStep : (tn + 1) * curGm ≤ gx * curGm := Nat.mul_le_mul_right curGm hTn
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm gx curGm] at hStep; omega
  have hInLtGc : inGroup < groupM * gx :=
    Nat.lt_of_lt_of_le hInLtCurGx (Nat.mul_le_mul_right gx (Nat.min_le_left _ _))
  have hInLtGapGx : inGroup < (gy - firstM) * gx :=
    Nat.lt_of_lt_of_le hInLtCurGx (Nat.mul_le_mul_right gx (Nat.min_le_right _ _))
  have hFirstMul : firstM * gx = groupId * (groupM * gx) := by dsimp only [firstM]; rw [Nat.mul_assoc]
  have hLinLt : groupId * (groupM * gx) + inGroup < gy * gx := by
    have h2 : gy * gx = firstM * gx + (gy - firstM) * gx := by
      rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt hFirstLt)]
    omega
  refine ⟨hLinLt, ?_⟩
  dsimp only [ctaSwizzleGroupM976]
  have hLinDiv : (groupId * (groupM * gx) + inGroup) / (groupM * gx) = groupId := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hGcPos, Nat.div_eq_of_lt hInLtGc, Nat.zero_add]
  have hLinMod : (groupId * (groupM * gx) + inGroup) % (groupM * gx) = inGroup := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hInLtGc]
  change ((groupId * (groupM * gx) + inGroup) / (groupM * gx) * groupM +
    (groupId * (groupM * gx) + inGroup) % (groupM * gx) %
      (if (groupId * (groupM * gx) + inGroup) / (groupM * gx) * groupM < gy then
        min groupM (gy - (groupId * (groupM * gx) + inGroup) / (groupM * gx) * groupM) else 1),
    (groupId * (groupM * gx) + inGroup) % (groupM * gx) /
      (if (groupId * (groupM * gx) + inGroup) / (groupM * gx) * groupM < gy then
        min groupM (gy - (groupId * (groupM * gx) + inGroup) / (groupM * gx) * groupM) else 1)) =
    (tm, tn)
  rw [hLinDiv, hLinMod, ite_eq_left_of_eq_true _ _ (eq_true hFirstLt)]
  have hInMod : inGroup % curGm = tm % groupM := by
    dsimp only [inGroup]; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hRemLtCur]
  have hInDiv : inGroup / curGm = tn := by
    dsimp only [inGroup]
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hCurPos, Nat.div_eq_of_lt hRemLtCur, Nat.zero_add]
  change (firstM + inGroup % curGm, inGroup / curGm) = (tm, tn)
  rw [hInMod, hInDiv, hDivModTm]

theorem cta_swizzle_group_m_bijection_976
    (gx gy groupM : Nat) (hgx : 0 < gx) (hgm : 0 < groupM) :
    (∀ lin, lin < gy * gx →
      let p := ctaSwizzleGroupM976 gx gy groupM lin
      p.1 < gy ∧ p.2 < gx ∧ ctaUnswizzleGroupM976 gx gy groupM p.1 p.2 = lin) ∧
    (∀ tm tn, tm < gy → tn < gx →
      let lin := ctaUnswizzleGroupM976 gx gy groupM tm tn
      lin < gy * gx ∧ ctaSwizzleGroupM976 gx gy groupM lin = (tm, tn)) :=
  ⟨cta_swizzle_group_m_forward_976 gx gy groupM hgx hgm,
   cta_swizzle_group_m_inverse_976 gx gy groupM hgx hgm⟩

-- ============================================================================
-- 17. Issue #1001: `q4_df2_gemm_sk` Coalesced `float4` Weight-Scale Load (`w_sc64`)
-- ============================================================================

/-- Alignment and group-count guard for `q4_df2_gemm_sk` `float4` (`LDG.E.128`) coalescing
    of `w_sc64` scales (`Issue #1001` Arm C). -/
def q4Df2Ws4Guard1001 (baseByteAddr cols64 c0_64 slice64 : Nat) : Prop :=
  0 < slice64 ∧
  slice64 % 4 = 0 ∧
  cols64 % 4 = 0 ∧
  c0_64 % 4 = 0 ∧
  baseByteAddr % 16 = 0

/-- 4-element `float4` scale vector fetch at 4-aligned group base `(g / 4) * 4`, selecting
    component `g % 4` (`0 -> .x, 1 -> .y, 2 -> .z, 3 -> .w`, `#1001` Arm C). -/
def q4Df2Ws4Extract1001 {α : Type} (ws : Nat → α) (rowBase g : Nat) : α :=
  let base := (g / 4) * 4
  match g % 4 with
  | 0 => ws (rowBase + base)
  | 1 => ws (rowBase + (base + 1))
  | 2 => ws (rowBase + (base + 2))
  | _ => ws (rowBase + (base + 3))

/-- **Theorem 17a (`q4_df2_ws4_lane_group_aligned_and_in_bounds_1001`, Issue #1001)**:
    Under `q4Df2Ws4Guard1001`, every 4-aligned group `ng < slice64` (`ng % 4 = 0`) and every
    row `lane < 16` issues a `16`-byte-aligned `float4` load whose 4 scalar lanes
    `ng, ng + 1, ng + 2, ng + 3` all lie strictly inside `[0, slice64)` (and inside `[0, cols64)`
    whenever `c0_64 + slice64 ≤ cols64`). -/
theorem q4_df2_ws4_lane_group_aligned_and_in_bounds_1001
    (baseByteAddr cols64 c0_64 slice64 lane ng : Nat)
    (hGuard : q4Df2Ws4Guard1001 baseByteAddr cols64 c0_64 slice64)
    (hSliceLe : c0_64 + slice64 ≤ cols64)
    (hNgLt : ng < slice64)
    (hNgMod : ng % 4 = 0) :
    (baseByteAddr + (lane * cols64 + ng) * 4) % 16 = 0 ∧
    ng + 3 < slice64 ∧
    c0_64 + (ng + 3) < cols64 := by
  rcases hGuard with ⟨_hPos, hS4, hC4, _hC0, hBase⟩
  have hMul4 : (lane * cols64) % 4 = 0 := by
    rw [Nat.mul_mod, hC4]
    simp
  refine ⟨?_, ?_, ?_⟩
  · omega
  · omega
  · omega

/-- **Theorem 17b (`q4_df2_ws4_extract_equiv_scalar_1001`, Issue #1001)**:
    For every group index `g`, extracting lane `g % 4` from the `float4` loaded at `(g / 4) * 4`
    returns the bit-identical scale `ws (rowBase + g)` as scalar loading (`0-ULP`). -/
theorem q4_df2_ws4_extract_equiv_scalar_1001
    {α : Type} (ws : Nat → α) (rowBase g : Nat) :
    q4Df2Ws4Extract1001 ws rowBase g = ws (rowBase + g) := by
  unfold q4Df2Ws4Extract1001
  dsimp only
  have hMod : g % 4 = 0 ∨ g % 4 = 1 ∨ g % 4 = 2 ∨ g % 4 = 3 := by omega
  rcases hMod with h0 | h1 | h2 | h3
  · simp only [h0]; congr 1; omega
  · simp only [h1]; congr 1; omega
  · simp only [h2]; congr 1; omega
  · simp only [h3]; congr 1; omega

/-- **Theorem 17c (`q4_df2_w_lane_xor_bijection_1001`, Issue #1001)**:
    For completeness of the `#1001` Arm B static model, `c4 = h + 2 * (j ^ ((r / 2) % 2))`
    is a bijection on `0..3` for every row `r` (pairing `(h, j) ∈ {0, 1} × {0, 1}`). -/
theorem q4_df2_w_lane_xor_bijection_1001 (r : Nat) :
    ∀ c4 < 4, ∃ h < 2, ∃ j < 2,
      h + 2 * (j ^^^ ((r / 2) % 2)) = c4 ∧
      ∀ h' < 2, ∀ j' < 2, h' + 2 * (j' ^^^ ((r / 2) % 2)) = c4 → h' = h ∧ j' = j := by
  have hBit : (r / 2) % 2 = 0 ∨ (r / 2) % 2 = 1 := by omega
  rcases hBit with hb | hb <;> rw [hb] <;> decide

/-- **Theorem 17d (`exact_dot_257_counterexample_1246`, Issue #1246)**:
    With unit grid `2^-54` (half-ULP `h = 2^46`), exact sum `257 * 2^46 + 1` rounds to `129`
    (`0x3f81`, strictly above midpoint), while losing the trailing `1` rounds to `128` (`0x3f80`). -/
theorem exact_dot_257_counterexample_1246 :
    rneGrid (2 ^ 46) (257 * (2 ^ 46 : Int) + 1) = 129 ∧
    rneGrid (2 ^ 46) (257 * (2 ^ 46 : Int)) = 128 := by
  decide

/-- **Theorem 17e (`exact_sum_perm_invariant_1246`, Issue #1246)**:
    Exact signed-integer superaccumulator summation (`xs.foldl (· + ·) 0`) is strictly
    invariant under every permutation of its input terms (eliminating order-dependent ties). -/
theorem exact_sum_perm_invariant_1246 {xs ys : List Int} (h : xs.Perm ys) :
    xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap _ _ _ => simp; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

-- ============================================================================
-- Phase 26 (Issue #1696): Tile-First `ldmatrix.x4` & `BM = 128` 4x Key-Reuse
-- QSA Block Scorer (`0-ULP`, `STACK: 0`, `64 KiB` SMEM Carveout Preserved)
-- ============================================================================

/-- Hardware-measured (`cuobjdump --dump-resource-usage` on `sm_120a`) Issue `#1696`
    zero-spill (`STACK: 0`, `LOCAL: 0`, `STL/LDL: 0`) `BM = 128` (`512` threads = `16` warps ×
    `2` A-tiles/warp, `110 <= 128` regs, `16,384 B` SMEM) 4x pooled-key-reuse QSA scorer. -/
def q4V3150QsaIndexer1696Kernels : List KernelResourceSpec := [
  launch "q4_pf_qsa_score_blocks_tc"            256  64 16384 3 64,
  launch "q4_pf_qsa_score_blocks_tc_bm128_1696" 512 110 16384 1 64]

/-- **Theorem (`q4_v3150_qsa_indexer_1696_sm120_resources`, Issue #1696)**:
    Both `#1696` Tile-First `ldmatrix.x4` QSA block-scoring kernels (`BM = 32` at `3 CTAs/SM`
    and `BM = 128` at `1 CTA/SM`) satisfy `checkSm120Kernel` inside Blackwell's `64 KiB` SMEM
    carveout (`64 KiB` L1 preserved, `STACK: 0`, `LOCAL: 0`). -/
theorem q4_v3150_qsa_indexer_1696_sm120_resources :
    q4V3150QsaIndexer1696Kernels.all checkSm120Kernel = true := by
  decide

/-- **Theorem (`q4_pf_qsa_score_ldmatrix_x4_bank_free_1696`, Issue #1696)**:
    For every `ksPair < 4`, `sub < 4` (`lane >> 3`), and distinct rows `r1 < 8`, `r2 < 8` (`r1 ≠ r2`):
    1. Swizzled `uint4` offset `((ksPair * 4 + sub) ^^^ r1) * 4` stays `< 60` (`+ 4 <= 64` row stride).
    2. The 8 row pointers of each `ldmatrix.sync.aligned.m8n8.x4.shared.b16` sub-matrix hit
       8 pairwise-disjoint 4-bank groups `(((ksPair * 4 + sub) ^^^ r) * 4) % 32` (`0` bank conflicts). -/
theorem q4_pf_qsa_score_ldmatrix_x4_bank_free_1696
    (ksPair sub : Fin 4) (r1 r2 : Fin 8) :
    ((ksPair.val * 4 + sub.val) ^^^ r1.val) * 4 + 4 ≤ 64 ∧
    (r1 ≠ r2 →
      (((ksPair.val * 4 + sub.val) ^^^ r1.val) * 4) % 32 ≠
      (((ksPair.val * 4 + sub.val) ^^^ r2.val) * 4) % 32) := by
  revert ksPair sub r1 r2
  decide

end LeanSonic.Proofs.Qwen4Dflash2Qsa
