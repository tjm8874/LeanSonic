#pragma once
// ============================================================================
// LeanSonic — Qwen3.8 QSA Group-32 Affine INT8 KV Cache, Graph-Safe Radix Top-512
// & 12:1 GQA Tensor Core Split-KV / Sparse FlashAttention (`Issue #303` / `#295 Track B`)
// Algorithmic inspiration for quantized QSA KV & sparse indexer scheduling:
//   - Basalt (`jesdga95/basalt`, MIT)
//   - Strata (`Niko1221/Strata`, MIT)
// Included at the end of `kernels/qwen38_sm120.cu` (shares `leansonic::qwen38` helpers).
// ============================================================================

#ifndef __CUDACC_RTC__
#include "include/leansonic_verified.cuh"
#include "include/common/argmax_rank_key.cuh"
#endif
#include "blocks/mixer/qsa_sm120.cuh"

namespace q38_qsa {

using leansonic::qwen38::bf16_to_f32;
using leansonic::qwen38::f32_to_fp16_bits;
using leansonic::qwen38::fp16_bits_to_f32;
using leansonic::qwen38::pdl_trigger;
using leansonic::qwen38::pdl_wait;
using leansonic::qwen38::ptx_exp;
using leansonic::qwen38::ptx_rcp;
using leansonic::qwen38::ptx_rsqrt;
using leansonic::qwen38::ptx_sigmoid;
using leansonic::qwen38::ptx_sincos_reduced;
using leansonic::qwen38::ptx_sincos_rope;
using leansonic::qwen38::warp_sum;

__device__ __forceinline__ void warp_minmax(float v, float* out_min, float* out_max) {
    leansonic::blocks::qsa::qsa_warp_minmax(v, out_min, out_max);
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    return leansonic::blocks::qsa::qsa_pack_f16x2(lo, hi);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return leansonic::blocks::qsa::qsa_pack_bf16x2(lo, hi);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    leansonic::blocks::qsa::qsa_mma_m16n8k16_bf16(d, a, b0, b1);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    leansonic::blocks::qsa::qsa_mma_m16n8k16_f16(d, a, b0, b1);
}

// Order-preserving float -> uint32_t bijection (flushing -0.0f to +0.0f) via shared SSOT.
using leansonic::common::float_to_ord_u32;

// Quantize 256-dim head (`tid in 0..255`, `Block 256`) into Group-32 Affine UINT8
// (`64` x `uint32_t` = `256` bytes) + `8` x `uint32_t` packed `(scale_f16, min_f16)` (`32` bytes).
// Zero `__syncthreads()`, zero SMEM, zero 8/16-bit global stores (`STG.E` 32-bit only!).
__device__ __forceinline__ void quantize_store_kv_head_i8(
    float val,
    int tid,
    int warp_id,
    int lane,
    uint32_t* codes_dst_u32,        // [64] uint32_t (`256` uint8_t)
    uint32_t* scale_min_dst_u32) {  // [8]  uint32_t (`8` x `(scale_f16, min_f16)`)
    float w_min, w_max;
    warp_minmax(val, &w_min, &w_max);

    uint16_t mn_f16 = f32_to_fp16_bits(w_min);
    float mn_deq = fp16_bits_to_f32(mn_f16);
    float span = fmaxf(w_max - mn_deq, 0.0f);
    uint16_t sc_f16 = f32_to_fp16_bits(span * (1.0f / 255.0f));
    float sc_deq = fp16_bits_to_f32(sc_f16);
    float inv_s = (sc_deq > 0.0f) ? ptx_rcp(sc_deq) : 0.0f;

    int q = __float2int_rn(fminf(fmaxf((val - mn_deq) * inv_s, 0.0f), 255.0f));
    uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
    if ((lane & 3) == 0) {
        codes_dst_u32[tid >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0) {
        scale_min_dst_u32[warp_id] = static_cast<uint32_t>(sc_f16) | (static_cast<uint32_t>(mn_f16) << 16);
    }
}

// Shared core for 8-bit Radix Top-512 Compact Block Selector (`Block 256`).
// Caches `float_to_ord_u32(scores)` in `16 KiB` SMEM (`smem_u[4096]`) for `n_blocks <= 4096`
// (fusing global load + Pass 0 into a single DRAM sweep), exits early as soon as `chosen_cnt == rem`,
// and produces strictly ascending `out_sel_blocks[0 .. min(n_blocks, 512) - 1]` with
// exact smallest-index tie-breaking (`0-ULP` match to greedy 512-pass selector).
constexpr int kQsaAttnSplits = leansonic::verified::kQ38QsaAttnSplits1565;
constexpr int kRadixSmemCap = leansonic::verified::kQ38QsaRadixSmemCap1565;

__device__ __forceinline__ void select_top512_radix_cta(
    const float* scores,
    int n_blocks,
    int32_t* out_sel_blocks,
    uint32_t (&smem_u)[kRadixSmemCap],
    uint32_t (&hist)[256],
    int (&s_w_eq)[8],
    int (&s_w_gt)[8],
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem,
    int& s_done) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (n_blocks <= 512) {
        for (int i = tid; i < n_blocks; i += 256) {
            out_sel_blocks[i] = i;
        }
        return;
    }

    const bool cache_smem = (n_blocks <= kRadixSmemCap);
    hist[tid] = 0u;
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = 512;
        s_done = 0;
    }
    __syncthreads();

    if (cache_smem) {
        // Pass 0 fused with the single global read of `scores[0..n_blocks-1]`!
        for (int base = 0; base < n_blocks; base += 256) {
            const int i = base + tid;
            const bool valid = (i < n_blocks);
            uint32_t u = valid ? float_to_ord_u32(scores[i]) : 0u;
            if (valid) {
                smem_u[i] = u;
            }
            uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
            if (valid) {
                uint32_t bin = u >> 24;
                uint32_t peers = __match_any_sync(active, bin);
                int leader = __ffs(peers) - 1;
                if (lane == leader) {
                    atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = 512;
            uint32_t chosen = 0u;
            int chosen_cnt = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int c = static_cast<int>(hist[bin]);
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(bin);
                    chosen_cnt = c;
                    break;
                }
                rem -= c;
            }
            s_prefix = chosen << 24;
            s_mask = 0xFF000000u;
            s_k_rem = rem;
            if (chosen_cnt == rem) {
                s_done = 1;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            if (s_done) {
                break;
            }
            const int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();

            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                uint32_t u = (i < n_blocks) ? smem_u[i] : 0u;
                bool match = (i < n_blocks) && ((u & msk) == pref);
                uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
                if (active == 0u) {
                    continue;
                }
                if (match) {
                    uint32_t bin = (u >> shift) & 0xFFu;
                    uint32_t peers = __match_any_sync(active, bin);
                    int leader = __ffs(peers) - 1;
                    if (lane == leader) {
                        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                int rem = s_k_rem;
                uint32_t chosen = 0u;
                int chosen_cnt = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    int c = static_cast<int>(hist[bin]);
                    if (c >= rem) {
                        chosen = static_cast<uint32_t>(bin);
                        chosen_cnt = c;
                        break;
                    }
                    rem -= c;
                }
                s_prefix = pref | (chosen << shift);
                s_mask = msk | (0xFFu << shift);
                s_k_rem = rem;
                if (chosen_cnt == rem) {
                    s_done = 1;
                }
            }
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            if (s_done) {
                break;
            }
            const int shift = 24 - pass * 8;
            if (pass > 0) {
                hist[tid] = 0u;
                __syncthreads();
            }

            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                uint32_t u = (i < n_blocks) ? float_to_ord_u32(scores[i]) : 0u;
                bool match = (i < n_blocks) && ((u & msk) == pref);
                uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
                if (match) {
                    uint32_t bin = (u >> shift) & 0xFFu;
                    uint32_t peers = __match_any_sync(active, bin);
                    int leader = __ffs(peers) - 1;
                    if (lane == leader) {
                        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                int rem = s_k_rem;
                uint32_t chosen = 0u;
                int chosen_cnt = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    int c = static_cast<int>(hist[bin]);
                    if (c >= rem) {
                        chosen = static_cast<uint32_t>(bin);
                        chosen_cnt = c;
                        break;
                    }
                    rem -= c;
                }
                s_prefix = pref | (chosen << shift);
                s_mask = msk | (0xFFu << shift);
                s_k_rem = rem;
                if (chosen_cnt == rem) {
                    s_done = 1;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t thr_u = s_prefix;
    const uint32_t final_mask = s_mask;
    const int k_rem = s_k_rem;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    int out_cursor = 0;
    int eq_consumed = 0;
    for (int base = 0; base < n_blocks; base += 256) {
        const int i = base + tid;
        uint32_t raw_u = (i < n_blocks)
            ? (cache_smem ? smem_u[i] : float_to_ord_u32(scores[i]))
            : 0u;
        uint32_t u = raw_u & final_mask;
        bool is_gt = (i < n_blocks) && (u > thr_u);
        bool is_eq = (i < n_blocks) && (u == thr_u);

        uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        uint32_t gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        int eq_w_prefix = __popc(eq_ballot & lane_mask_lt);
        int gt_w_prefix = __popc(gt_ballot & lane_mask_lt);
        if (lane == 0) {
            s_w_eq[warp_id] = __popc(eq_ballot);
            s_w_gt[warp_id] = __popc(gt_ballot);
        }
        __syncthreads();

        int eq_before_warp = eq_consumed;
        int taken_before_warp = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) {
                int weq = s_w_eq[w];
                int wgt = s_w_gt[w];
                int rem_for_w = k_rem - eq_before_warp;
                int eq_take_w = (rem_for_w > 0) ? ((rem_for_w < weq) ? rem_for_w : weq) : 0;
                taken_before_warp += wgt + eq_take_w;
                eq_before_warp += weq;
            }
        }

        int total_eq_chunk = 0;
        int total_gt_chunk = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_eq_chunk += s_w_eq[w];
            total_gt_chunk += s_w_gt[w];
        }
        int rem_chunk = k_rem - eq_consumed;
        int eq_taken_chunk = (rem_chunk > 0)
            ? ((rem_chunk < total_eq_chunk) ? rem_chunk : total_eq_chunk)
            : 0;

        bool take_eq = is_eq && ((eq_before_warp + eq_w_prefix) < k_rem);
        if (is_gt || take_eq) {
            int rem_this_w = k_rem - eq_before_warp;
            int my_eq_off = is_gt
                ? ((rem_this_w > 0) ? ((rem_this_w < eq_w_prefix) ? rem_this_w : eq_w_prefix) : 0)
                : eq_w_prefix;
            int out_idx = out_cursor + taken_before_warp + gt_w_prefix + my_eq_off;
            out_sel_blocks[out_idx] = i;
        }

        eq_consumed += total_eq_chunk;
        out_cursor += total_gt_chunk + eq_taken_chunk;
        __syncthreads();
    }
}

// Shared `12:1` GQA FP16 Tensor Core `m16n8k16` Sparse FlashAttention core (`#295 Track B` + `#303`).
// Processes all `12` GQA query heads sharing `kvh` simultaneously so `K` and `V` are read ONLY ONCE
// from global memory (`12x` less KV bandwidth than per-head Split-KV!).
// `28,928 B <= 31 KiB` SMEM (`2` CTAs/SM -> full `64 KiB` L1 preserved on SM120!).
template <bool WriteSplit>
__device__ __forceinline__ void sparse_tc_gqa_core(
    const float* q_tok_ptr,                     // [12, 256]
    const float* q_gate_tok_ptr,                // [12, 256] (used when !WriteSplit)
    const uint2* k_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* k_sm_u32,                   // [max_ctx, 2, 8] packed (scale_f16, min_f16)
    const uint2* v_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* v_sm_u32,                   // [max_ctx, 2, 8] packed (scale_f16, min_f16)
    const int32_t* sel_blocks,                  // [512]
    int n_blocks,
    int sel_toks4,
    int idx_begin,
    int idx_end,
    int kvh,
    int split,
    int kv_is_int8,
    float* part_m_out,                          // [24, 16] (used when WriteSplit)
    float* part_l_out,                          // [24, 16] (used when WriteSplit)
    float* part_o_out,                          // [24, 16, 256] (used when WriteSplit)
    float* attn_tok_out) {                      // [12, 256] (used when !WriteSplit)
    __shared__ __align__(16) uint32_t smem_q[16][132];        // [16, 128] f16x2 (`8,448 B`)
    __shared__ __align__(16) union {
        uint32_t k[32][132];                                  // [32, 128] f16x2 (`16,896 B`)
        uint32_t vt_flat[256 * 16 + 16];                      // [256, 16] f16x2 (`16,448 B`, 0-conflict!)
    } smem_kv;
    __shared__ __align__(16) uint32_t smem_p[16][36];         // [16, 32] f16x2 (`2,304 B`)
    __shared__ float smem_w_max[4][16];                       // `256 B`
    __shared__ float smem_w_sum[4][16];                       // `256 B`
    __shared__ float smem_m_old[16];
    __shared__ float smem_l_row[16];

    auto vt_swz = [](int d_row, int tp) -> int {
        return d_row * 16 + ((d_row >> 7) << 4)
             + (tp ^ ((d_row >> 3) & 15) ^ (((d_row >> 1) & 3) << 2));
    };

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if constexpr (WriteSplit) {
        if (idx_begin >= idx_end) {
            if (tid < 12) {
                const int h = kvh * 12 + tid;
                part_m_out[h * kQsaAttnSplits + split] = -1e30f;
                part_l_out[h * kQsaAttnSplits + split] = 0.0f;
            }
            return;
        }
    }

    for (int i = tid; i < 16 * 128; i += 128) {
        const int r = i >> 7;
        const int dp = i & 127;
        float lo = 0.0f, hi = 0.0f;
        if (r < 12) {
            const float* qp = q_tok_ptr + r * 256 + dp * 2;
            lo = qp[0] * 0.0625f;
            hi = qp[1] * 0.0625f;
        }
        smem_q[r][dp] = pack_f16x2(lo, hi);
    }
    if (tid < 16) {
        smem_m_old[tid] = -1e30f;
        smem_l_row[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int ar = lane >> 2;                   // 0..7
    const int kp_off = lane & 3;                // 0..3

    auto prefetch_k_i8 = [&](int base_idx, uint2 (&pf_c)[8], uint32_t (&pf_sm)[8]) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r_kv = step * 4 + warp_id;
            const int idx = base_idx + r_kv;
            if (idx < idx_end) {
                const int j = (idx < sel_toks4)
                    ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                    : ((n_blocks << 2) + (idx - sel_toks4));
                const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                pf_c[step] = k_codes_or_fp16[head_slot * 32u + static_cast<size_t>(lane)];
                pf_sm[step] = k_sm_u32[head_slot * 8u + static_cast<size_t>(lane >> 2)];
            } else {
                pf_c[step] = make_uint2(0u, 0u);
                pf_sm[step] = 0u;
            }
        }
    };

    auto dequant_u8x4_f16x2 = [](uint32_t w, uint32_t ks2, uint32_t km2, uint32_t* o_lo, uint32_t* o_hi) {
        const uint32_t t01 = __byte_perm(w, 0x00006464u, 0x5140u);
        const uint32_t t23 = __byte_perm(w, 0x00006464u, 0x5342u);
        uint32_t b01, b23, r01, r23;
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(b01) : "r"(t01), "r"(0x64006400u));
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(b23) : "r"(t23), "r"(0x64006400u));
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r01) : "r"(b01), "r"(ks2), "r"(km2));
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r23) : "r"(b23), "r"(ks2), "r"(km2));
        *o_lo = r01;
        *o_hi = r23;
    };

    auto store_k_smem = [&](int base_idx, const uint2 (&pf_c)[8], const uint32_t (&pf_sm)[8]) {
        if (kv_is_int8) {
            const int dp4 = lane * 4;
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int r_kv = step * 4 + warp_id;
                const int idx = base_idx + r_kv;
                uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                if (idx < idx_end) {
                    uint2 kp = pf_c[step];
                    uint32_t sm_bits = pf_sm[step];
                    if constexpr (!WriteSplit) {
                        const uint32_t ks2 = __byte_perm(sm_bits, sm_bits, 0x1010u);
                        const uint32_t km2 = __byte_perm(sm_bits, sm_bits, 0x3232u);
                        dequant_u8x4_f16x2(kp.x, ks2, km2, &p0, &p1);
                        dequant_u8x4_f16x2(kp.y, ks2, km2, &p2, &p3);
                    } else {
                        float ks = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits & 0xFFFFu));
                        float km = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits >> 16));
                        p0 = pack_f16x2(
                            fmaf(static_cast<float>(kp.x & 0xFFu), ks, km),
                            fmaf(static_cast<float>((kp.x >> 8) & 0xFFu), ks, km));
                        p1 = pack_f16x2(
                            fmaf(static_cast<float>((kp.x >> 16) & 0xFFu), ks, km),
                            fmaf(static_cast<float>(kp.x >> 24), ks, km));
                        p2 = pack_f16x2(
                            fmaf(static_cast<float>(kp.y & 0xFFu), ks, km),
                            fmaf(static_cast<float>((kp.y >> 8) & 0xFFu), ks, km));
                        p3 = pack_f16x2(
                            fmaf(static_cast<float>((kp.y >> 16) & 0xFFu), ks, km),
                            fmaf(static_cast<float>(kp.y >> 24), ks, km));
                    }
                }
                *reinterpret_cast<uint4*>(&smem_kv.k[r_kv][dp4]) = make_uint4(p0, p1, p2, p3);
            }
        } else {
            const uint4* k_u128 = reinterpret_cast<const uint4*>(k_codes_or_fp16);
            for (int i = tid; i < 32 * 32; i += 128) {
                const int r_kv = i >> 5;
                const int l_kv = i & 31;
                const int idx = base_idx + r_kv;
                uint4 kp = make_uint4(0u, 0u, 0u, 0u);
                if (idx < idx_end) {
                    const int j = (idx < sel_toks4)
                        ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                        : ((n_blocks << 2) + (idx - sel_toks4));
                    const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                    kp = k_u128[head_slot * 32u + static_cast<size_t>(l_kv)];
                }
                const int dp4 = l_kv * 4;
                *reinterpret_cast<uint4*>(&smem_kv.k[r_kv][dp4]) = kp;
            }
        }
    };

    auto prefetch_v_i8 = [&](int base_idx, uint2 (&pf_c)[8], uint32_t (&pf_sm)[8]) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = warp_id * 4 + sub;
            #pragma unroll
            for (int pair_k = 0; pair_k < 2; ++pair_k) {
                const int slot = sub * 2 + pair_k;
                const int idx = base_idx + tp * 2 + pair_k;
                if (idx < idx_end) {
                    const int j = (idx < sel_toks4)
                        ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                        : ((n_blocks << 2) + (idx - sel_toks4));
                    const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                    pf_c[slot] = v_codes_or_fp16[head_slot * 32u + static_cast<size_t>(lane)];
                    pf_sm[slot] = v_sm_u32[head_slot * 8u + static_cast<size_t>(lane >> 2)];
                } else {
                    pf_c[slot] = make_uint2(0u, 0u);
                    pf_sm[slot] = 0u;
                }
            }
        }
    };

    auto store_v_smem = [&](int base_idx, const uint2 (&pf_c)[8], const uint32_t (&pf_sm)[8]) {
        const int d_base = lane * 8;
        if (kv_is_int8) {
            if constexpr (!WriteSplit) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int tp = warp_id * 4 + sub;
                    uint32_t q[4] = {}, r[4] = {};
                    #pragma unroll
                    for (int pair_k = 0; pair_k < 2; ++pair_k) {
                        const int slot = sub * 2 + pair_k;
                        const int idx = base_idx + tp * 2 + pair_k;
                        if (idx < idx_end) {
                            uint2 vp = pf_c[slot];
                            uint32_t sm_bits = pf_sm[slot];
                            const uint32_t ks2 = __byte_perm(sm_bits, sm_bits, 0x1010u);
                            const uint32_t km2 = __byte_perm(sm_bits, sm_bits, 0x3232u);
                            uint32_t (&dst)[4] = (pair_k == 0) ? q : r;
                            dequant_u8x4_f16x2(vp.x, ks2, km2, &dst[0], &dst[1]);
                            dequant_u8x4_f16x2(vp.y, ks2, km2, &dst[2], &dst[3]);
                        }
                    }
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        smem_kv.vt_flat[vt_swz(d_base + p * 2 + 0, tp)] = __byte_perm(q[p], r[p], 0x5410u);
                        smem_kv.vt_flat[vt_swz(d_base + p * 2 + 1, tp)] = __byte_perm(q[p], r[p], 0x7632u);
                    }
                }
            } else {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int tp = warp_id * 4 + sub;
                    float v0[8] = {0,0,0,0,0,0,0,0};
                    float v1[8] = {0,0,0,0,0,0,0,0};
                    #pragma unroll
                    for (int pair_k = 0; pair_k < 2; ++pair_k) {
                        const int slot = sub * 2 + pair_k;
                        const int idx = base_idx + tp * 2 + pair_k;
                        if (idx < idx_end) {
                            uint2 vp = pf_c[slot];
                            uint32_t sm_bits = pf_sm[slot];
                            float vs = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits & 0xFFFFu));
                            float vm = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits >> 16));
                            float (&vdst)[8] = (pair_k == 0) ? v0 : v1;
                            vdst[0] = fmaf(static_cast<float>(vp.x & 0xFFu), vs, vm);
                            vdst[1] = fmaf(static_cast<float>((vp.x >> 8) & 0xFFu), vs, vm);
                            vdst[2] = fmaf(static_cast<float>((vp.x >> 16) & 0xFFu), vs, vm);
                            vdst[3] = fmaf(static_cast<float>(vp.x >> 24), vs, vm);
                            vdst[4] = fmaf(static_cast<float>(vp.y & 0xFFu), vs, vm);
                            vdst[5] = fmaf(static_cast<float>((vp.y >> 8) & 0xFFu), vs, vm);
                            vdst[6] = fmaf(static_cast<float>((vp.y >> 16) & 0xFFu), vs, vm);
                            vdst[7] = fmaf(static_cast<float>(vp.y >> 24), vs, vm);
                        }
                    }
                    #pragma unroll
                    for (int dd = 0; dd < 8; ++dd) {
                        smem_kv.vt_flat[vt_swz(d_base + dd, tp)] = pack_f16x2(v0[dd], v1[dd]);
                    }
                }
            }
        } else {
            const uint4* v_u128 = reinterpret_cast<const uint4*>(v_codes_or_fp16);
            for (int sub = 0; sub < 4; ++sub) {
                const int tp = warp_id * 4 + sub;
                float v0[8] = {0,0,0,0,0,0,0,0};
                float v1[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int pair_k = 0; pair_k < 2; ++pair_k) {
                    const int idx = base_idx + tp * 2 + pair_k;
                    if (idx < idx_end) {
                        const int j = (idx < sel_toks4)
                            ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                            : ((n_blocks << 2) + (idx - sel_toks4));
                        const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                        uint4 vp = v_u128[head_slot * 32u + static_cast<size_t>(lane)];
                        float (&vdst)[8] = (pair_k == 0) ? v0 : v1;
                        vdst[0] = fp16_bits_to_f32(static_cast<uint16_t>(vp.x & 0xFFFFu));
                        vdst[1] = fp16_bits_to_f32(static_cast<uint16_t>(vp.x >> 16));
                        vdst[2] = fp16_bits_to_f32(static_cast<uint16_t>(vp.y & 0xFFFFu));
                        vdst[3] = fp16_bits_to_f32(static_cast<uint16_t>(vp.y >> 16));
                        vdst[4] = fp16_bits_to_f32(static_cast<uint16_t>(vp.z & 0xFFFFu));
                        vdst[5] = fp16_bits_to_f32(static_cast<uint16_t>(vp.z >> 16));
                        vdst[6] = fp16_bits_to_f32(static_cast<uint16_t>(vp.w & 0xFFFFu));
                        vdst[7] = fp16_bits_to_f32(static_cast<uint16_t>(vp.w >> 16));
                    }
                }
                #pragma unroll
                for (int dd = 0; dd < 8; ++dd) {
                    smem_kv.vt_flat[vt_swz(d_base + dd, tp)] = pack_f16x2(v0[dd], v1[dd]);
                }
            }
        }
    };

    uint2 pf_c[8];
    uint32_t pf_sm[8];
    if (kv_is_int8 && idx_begin < idx_end) {
        prefetch_k_i8(idx_begin, pf_c, pf_sm);
    }

    for (int tile_base = idx_begin; tile_base < idx_end; tile_base += 64) {
        const int valid_cols = ((idx_end - tile_base) < 64) ? (idx_end - tile_base) : 64;

        float s_lo[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        float s_hi[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

        // --- QK^T Half 0 (`cols 0..31`) ---
        store_k_smem(tile_base, pf_c, pf_sm);
        __syncthreads();

        // Prefetch `K Half 1` (if `valid_cols > 32`) OR `V Half 0` in flight during `QK^T Half 0` MMA!
        if (kv_is_int8) {
            if (valid_cols > 32) {
                prefetch_k_i8(tile_base + 32, pf_c, pf_sm);
            } else {
                prefetch_v_i8(tile_base, pf_c, pf_sm);
            }
        }

        {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rq_ld = lane & 15;
            const int q_half4 = (lane >> 4) * 4;
            const int rk_ld = warp_id * 8 + (lane & 7);
            const int k_half4 = ((lane >> 3) & 1) * 4;
            #pragma unroll 4
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a_frag[4], b0, b1;
                unsigned aq = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_q[rq_ld][ks * 8 + q_half4]));
                unsigned ak = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_kv.k[rk_ld][ks * 8 + k_half4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                    : "r"(aq) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0), "=r"(b1) : "r"(ak) : "memory");
                mma_m16n8k16_f16(acc0, a_frag, b0, b1);
            }
            const int c0 = warp_id * 8 + kp_off * 2;
            s_lo[0] = (c0 < valid_cols) ? acc0[0] : -1e30f;
            s_lo[1] = (c0 + 1 < valid_cols) ? acc0[1] : -1e30f;
            s_lo[2] = (c0 < valid_cols) ? acc0[2] : -1e30f;
            s_lo[3] = (c0 + 1 < valid_cols) ? acc0[3] : -1e30f;
        }
        __syncthreads();

        // --- QK^T Half 1 (`cols 32..63`) ---
        if (valid_cols > 32) {
            store_k_smem(tile_base + 32, pf_c, pf_sm);
            __syncthreads();

            // Prefetch `V Half 0` in flight during `QK^T Half 1` MMA + Online Softmax!
            if (kv_is_int8) {
                prefetch_v_i8(tile_base, pf_c, pf_sm);
            }

            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rq_ld = lane & 15;
            const int q_half4 = (lane >> 4) * 4;
            const int rk_ld = warp_id * 8 + (lane & 7);
            const int k_half4 = ((lane >> 3) & 1) * 4;
            #pragma unroll 4
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a_frag[4], b0, b1;
                unsigned aq = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_q[rq_ld][ks * 8 + q_half4]));
                unsigned ak = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_kv.k[rk_ld][ks * 8 + k_half4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                    : "r"(aq) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0), "=r"(b1) : "r"(ak) : "memory");
                mma_m16n8k16_f16(acc1, a_frag, b0, b1);
            }
            const int c1 = 32 + warp_id * 8 + kp_off * 2;
            s_hi[0] = (c1 < valid_cols) ? acc1[0] : -1e30f;
            s_hi[1] = (c1 + 1 < valid_cols) ? acc1[1] : -1e30f;
            s_hi[2] = (c1 < valid_cols) ? acc1[2] : -1e30f;
            s_hi[3] = (c1 + 1 < valid_cols) ? acc1[3] : -1e30f;
        }

        // --- Online Softmax (single barrier before `V Half 0` unpack!) ---
        float rmax0 = fmaxf(fmaxf(s_lo[0], s_lo[1]), fmaxf(s_hi[0], s_hi[1]));
        float rmax1 = fmaxf(fmaxf(s_lo[2], s_lo[3]), fmaxf(s_hi[2], s_hi[3]));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        if (kp_off == 0) {
            smem_w_max[warp_id][ar] = rmax0;
            smem_w_max[warp_id][ar + 8] = rmax1;
        }
        __syncthreads();

        const float mo0 = smem_m_old[ar];
        const float mo1 = smem_m_old[ar + 8];
        const float tm0 = fmaxf(
            fmaxf(smem_w_max[0][ar], smem_w_max[1][ar]),
            fmaxf(smem_w_max[2][ar], smem_w_max[3][ar]));
        const float tm1 = fmaxf(
            fmaxf(smem_w_max[0][ar + 8], smem_w_max[1][ar + 8]),
            fmaxf(smem_w_max[2][ar + 8], smem_w_max[3][ar + 8]));
        const float mn0 = fmaxf(mo0, tm0);
        const float mn1 = fmaxf(mo1, tm1);
        const float al0 = (smem_l_row[ar] == 0.0f) ? 0.0f : ptx_exp(mo0 - mn0);
        const float al1 = (smem_l_row[ar + 8] == 0.0f) ? 0.0f : ptx_exp(mo1 - mn1);

        const int c_lo = warp_id * 8 + kp_off * 2;
        const int c_hi = 32 + c_lo;
        s_lo[0] = (c_lo < valid_cols) ? ptx_exp(s_lo[0] - mn0) : 0.0f;
        s_lo[1] = (c_lo + 1 < valid_cols) ? ptx_exp(s_lo[1] - mn0) : 0.0f;
        s_lo[2] = (c_lo < valid_cols) ? ptx_exp(s_lo[2] - mn1) : 0.0f;
        s_lo[3] = (c_lo + 1 < valid_cols) ? ptx_exp(s_lo[3] - mn1) : 0.0f;

        s_hi[0] = (c_hi < valid_cols) ? ptx_exp(s_hi[0] - mn0) : 0.0f;
        s_hi[1] = (c_hi + 1 < valid_cols) ? ptx_exp(s_hi[1] - mn0) : 0.0f;
        s_hi[2] = (c_hi < valid_cols) ? ptx_exp(s_hi[2] - mn1) : 0.0f;
        s_hi[3] = (c_hi + 1 < valid_cols) ? ptx_exp(s_hi[3] - mn1) : 0.0f;

        smem_p[ar][warp_id * 4 + kp_off] = pack_f16x2(s_lo[0], s_lo[1]);
        smem_p[ar + 8][warp_id * 4 + kp_off] = pack_f16x2(s_lo[2], s_lo[3]);
        smem_p[ar][16 + warp_id * 4 + kp_off] = pack_f16x2(s_hi[0], s_hi[1]);
        smem_p[ar + 8][16 + warp_id * 4 + kp_off] = pack_f16x2(s_hi[2], s_hi[3]);

        float rsum0 = (s_lo[0] + s_lo[1]) + (s_hi[0] + s_hi[1]);
        float rsum1 = (s_lo[2] + s_lo[3]) + (s_hi[2] + s_hi[3]);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if (kp_off == 0) {
            smem_w_sum[warp_id][ar] = rsum0;
            smem_w_sum[warp_id][ar + 8] = rsum1;
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
        }

        // Unpack prefetched `V Half 0` into `smem_kv.vt` BEFORE the barrier (safe: `smem_kv.k` was
        // finished before `smem_w_max`'s `__syncthreads()` above!), fusing TWO barriers into ONE!
        store_v_smem(tile_base, pf_c, pf_sm);
        __syncthreads();

        if (tid < 16) {
            float mo_t = smem_m_old[tid];
            float tm_t = fmaxf(
                fmaxf(smem_w_max[0][tid], smem_w_max[1][tid]),
                fmaxf(smem_w_max[2][tid], smem_w_max[3][tid]));
            float mn_t = fmaxf(mo_t, tm_t);
            float al_t = (smem_l_row[tid] == 0.0f) ? 0.0f : ptx_exp(mo_t - mn_t);
            float tile_s = (smem_w_sum[0][tid] + smem_w_sum[1][tid])
                         + (smem_w_sum[2][tid] + smem_w_sum[3][tid]);
            smem_l_row[tid] = smem_l_row[tid] * al_t + tile_s;
            smem_m_old[tid] = mn_t;
        }

        // Prefetch `V Half 1` (if `valid_cols > 32`) OR next tile's `K Half 0` during `PV Half 0` MMA!
        if (kv_is_int8) {
            if (valid_cols > 32) {
                prefetch_v_i8(tile_base + 32, pf_c, pf_sm);
            } else if (tile_base + 64 < idx_end) {
                prefetch_k_i8(tile_base + 64, pf_c, pf_sm);
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 8 + kp_off;
            uint32_t p_frag[4];
            unsigned ap = static_cast<unsigned>(
                __cvta_generic_to_shared(&smem_p[lane & 15][ks * 8 + (lane >> 4) * 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(p_frag[0]), "=r"(p_frag[1]), "=r"(p_frag[2]), "=r"(p_frag[3])
                : "r"(ap) : "memory");
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d_col = warp_id * 64 + nt * 8 + ar;
                mma_m16n8k16_f16(
                    o_acc[nt],
                    p_frag,
                    smem_kv.vt_flat[vt_swz(d_col, k0)],
                    smem_kv.vt_flat[vt_swz(d_col, k0 + 4)]);
            }
        }
        __syncthreads();

        // --- PV Half 1 (`cols 32..63`) ---
        if (valid_cols > 32) {
            store_v_smem(tile_base + 32, pf_c, pf_sm);
            __syncthreads();

            // Prefetch next tile's `K Half 0` during `PV Half 1` MMA!
            if (kv_is_int8 && tile_base + 64 < idx_end) {
                prefetch_k_i8(tile_base + 64, pf_c, pf_sm);
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kv0 = ks * 8 + kp_off;
                uint32_t p_frag[4];
                unsigned ap = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_p[lane & 15][16 + ks * 8 + (lane >> 4) * 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(p_frag[0]), "=r"(p_frag[1]), "=r"(p_frag[2]), "=r"(p_frag[3])
                    : "r"(ap) : "memory");
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_col = warp_id * 64 + nt * 8 + ar;
                    mma_m16n8k16_f16(
                        o_acc[nt],
                        p_frag,
                        smem_kv.vt_flat[vt_swz(d_col, kv0)],
                        smem_kv.vt_flat[vt_swz(d_col, kv0 + 4)]);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (WriteSplit) {
        if (tid < 12) {
            const int h = kvh * 12 + tid;
            part_m_out[h * kQsaAttnSplits + split] = smem_m_old[tid];
            part_l_out[h * kQsaAttnSplits + split] = smem_l_row[tid];
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = warp_id * 64 + nt * 8 + kp_off * 2;
            if (ar < 12) {
                const size_t base0 = static_cast<size_t>((kvh * 12 + ar) * kQsaAttnSplits + split) * 256u + d0;
                *reinterpret_cast<float2*>(part_o_out + base0) = make_float2(o_acc[nt][0], o_acc[nt][1]);
            }
            if (ar + 8 < 12) {
                const size_t base1 = static_cast<size_t>((kvh * 12 + ar + 8) * kQsaAttnSplits + split) * 256u + d0;
                *reinterpret_cast<float2*>(part_o_out + base1) = make_float2(o_acc[nt][2], o_acc[nt][3]);
            }
        }
    } else {
        const float inv_l0 = ptx_rcp(fmaxf(smem_l_row[ar], 1e-20f));
        const float inv_l1 = ptx_rcp(fmaxf(smem_l_row[ar + 8], 1e-20f));
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = warp_id * 64 + nt * 8 + kp_off * 2;
            if (ar < 12) {
                float g0 = ptx_sigmoid(q_gate_tok_ptr[ar * 256 + d0]);
                float g1 = ptx_sigmoid(q_gate_tok_ptr[ar * 256 + d0 + 1]);
                *reinterpret_cast<float2*>(attn_tok_out + ar * 256 + d0) =
                    make_float2((o_acc[nt][0] * inv_l0) * g0, (o_acc[nt][1] * inv_l0) * g1);
            }
            if (ar + 8 < 12) {
                float g2 = ptx_sigmoid(q_gate_tok_ptr[(ar + 8) * 256 + d0]);
                float g3 = ptx_sigmoid(q_gate_tok_ptr[(ar + 8) * 256 + d0 + 1]);
                *reinterpret_cast<float2*>(attn_tok_out + (ar + 8) * 256 + d0) =
                    make_float2((o_acc[nt][2] * inv_l1) * g2, (o_acc[nt][3] * inv_l1) * g3);
            }
        }
    }
}

} // namespace q38_qsa

// 1. Decode `B=1` QSA Prep + Group-32 Affine INT8 K/V Cache (`Grid (31, 1)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_prep_and_cache_i8(
    const float* qsa_proj,                     // [13952]
    const float* __restrict__ q_norm_w,        // [256]
    const float* __restrict__ k_norm_w,        // [256]
    const float* __restrict__ idx_q_norm_w,    // [128]
    const float* __restrict__ idx_k_norm_w,    // [128]
    const float* __restrict__ inv_freq32,      // [32]
    const int32_t* pos_ptr,
    float* q_rot_out,                          // [24, 256]
    float* q_gate_out,                         // [24, 256]
    uint32_t* k_codes_u32,                     // [max_ctx, 2, 64]
    uint32_t* k_sm_u32,                        // [max_ctx, 2, 8]
    uint32_t* v_codes_u32,                     // [max_ctx, 2, 64]
    uint32_t* v_sm_u32,                        // [max_ctx, 2, 8]
    float* idx_q_out,                          // [4, 128]
    float* idx_raw_k_cache,                    // [max_ctx, 128]
    float* idx_block_k_cache) {                // [max_ctx / 4, 128]
    __shared__ float smem_vec[256];
    __shared__ float smem_red[8];

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    q38_qsa::pdl_wait();
    const int pos = *pos_ptr;

    if (blk < 24) {
        const int h = blk;
        const float* src = qsa_proj + h * 512;
        q_gate_out[h * 256 + tid] = src[256 + tid];
        float v = src[tid];
        float sq = q38_qsa::warp_sum(v * v);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = q38_qsa::warp_sum(tot);
            if (lane == 0) smem_red[0] = q38_qsa::ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = v * smem_red[0] * q_norm_w[tid];
        __syncthreads();

        float out_v = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_v = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q_rot_out[h * 256 + tid] = out_v;
    } else if (blk < 26) {
        const int kh = blk - 24;
        const size_t head_slot = static_cast<size_t>(pos) * 2u + static_cast<size_t>(kh);
        const float kv = qsa_proj[12288 + kh * 256 + tid];
        const float vv = qsa_proj[12800 + kh * 256 + tid];

        q38_qsa::quantize_store_kv_head_i8(
            vv, tid, warp_id, lane,
            v_codes_u32 + head_slot * 64u,
            v_sm_u32 + head_slot * 8u);

        float sq = q38_qsa::warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = q38_qsa::warp_sum(tot);
            if (lane == 0) smem_red[0] = q38_qsa::ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = kv * smem_red[0] * k_norm_w[tid];
        __syncthreads();

        float out_k = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q38_qsa::quantize_store_kv_head_i8(
            out_k, tid, warp_id, lane,
            k_codes_u32 + head_slot * 64u,
            k_sm_u32 + head_slot * 8u);
    } else if (blk < 30) {
        const int ih = blk - 26;
        float qv = 0.0f;
        if (tid < 128) {
            qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = q38_qsa::warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
        }
        __syncthreads();
        if (tid < 128) {
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
        }
        __syncthreads();
        if (tid < 128) {
            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
                out_q = (tid < 32)
                    ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                    : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
            }
            idx_q_out[ih * 128 + tid] = out_q;
        }
    } else {
        float rk = 0.0f;
        if (tid < 128) {
            rk = qsa_proj[13824 + tid];
            idx_raw_k_cache[static_cast<size_t>(pos) * 128u + tid] = rk;
        }
        if ((pos & 3) == 3) {
            const int b_idx = pos >> 2;
            const int g_start = pos - 3;
            float pooled = 0.0f;
            if (tid < 128) {
                pooled = 0.25f * (
                    idx_raw_k_cache[static_cast<size_t>(g_start) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 1) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 2) * 128u + tid] +
                    rk);
                float sq = q38_qsa::warp_sum(pooled * pooled);
                if (lane == 0) smem_red[warp_id] = sq;
            }
            __syncthreads();
            if (tid < 128) {
                float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
                float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
                smem_vec[tid] = pooled * inv * idx_k_norm_w[tid];
            }
            __syncthreads();
            if (tid < 128) {
                float out_bk = smem_vec[tid];
                if (tid < 64) {
                    int f_idx = tid & 31;
                    float s, c;
                    q38_qsa::ptx_sincos_rope(g_start, inv_freq32[f_idx], &s, &c);
                    out_bk = (tid < 32)
                        ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                        : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
                }
                idx_block_k_cache[static_cast<size_t>(b_idx) * 128u + tid] = out_bk;
            }
        }
    }
    q38_qsa::pdl_trigger();
}

// 2. Fixed-Grid `(110, B)` CUDA-Graph-Safe Persistent QSA Block Scorer (`Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_score_blocks_graph(
    const float4* idx_q4_batch,                 // [B, 4, 32]
    const float4* block_k4_cache,               // [max_blocks, 32]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    float* block_scores_batch) {                // [B, mask_stride]
    __shared__ float4 smem_q4[4][33];

    const int b_tok = blockIdx.y;
    q38_qsa::pdl_wait();
    const int n_blocks = (*pos0_ptr + b_tok + 1) >> 2;
    if (n_blocks > 512) {
        const float4* idx_q4 = idx_q4_batch + static_cast<size_t>(b_tok) * 128u;
        float* block_scores = block_scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
        const int tid = threadIdx.x;
        if (tid < 128) {
            smem_q4[tid >> 5][tid & 31] = idx_q4[tid];
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int stride = gridDim.x * 8;
        for (int b = blockIdx.x * 8 + warp_id; b < n_blocks; b += stride) {
            float4 bk = block_k4_cache[static_cast<size_t>(b) * 32u + lane];
            float s_tot = 0.0f;
            #pragma unroll
            for (int ih = 0; ih < 4; ++ih) {
                float4 qv = smem_q4[ih][lane];
                float d = q38_qsa::warp_sum(qv.x * bk.x + qv.y * bk.y + qv.z * bk.z + qv.w * bk.w);
                if (d > 0.0f) s_tot += d;
            }
            if (lane == 0) {
                block_scores[b] = s_tot * 0.08838834764831845f;
            }
        }
    }
    q38_qsa::pdl_trigger();
}

// 2b. Issue #1347: 4-step Block-K Prefetch Unrolled QSA Block Scorer (`u4`, `<= 64 regs / 0 spills`, `0-ULP`)
extern "C" __global__ __launch_bounds__(256, 4) void q38_qsa_score_blocks_graph_u4(
    const float4* idx_q4_batch,                 // [B, 4, 32]
    const float4* block_k4_cache,               // [max_blocks, 32]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    float* block_scores_batch) {                // [B, mask_stride]
    __shared__ float4 smem_q4[4][33];

    const int b_tok = blockIdx.y;
    q38_qsa::pdl_wait();
    const int n_blocks = (*pos0_ptr + b_tok + 1) >> 2;
    if (n_blocks > 512) {
        const float4* idx_q4 = idx_q4_batch + static_cast<size_t>(b_tok) * 128u;
        float* block_scores = block_scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
        const int tid = threadIdx.x;
        if (tid < 128) {
            smem_q4[tid >> 5][tid & 31] = idx_q4[tid];
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int stride = gridDim.x * 8;
        const float4 qv0 = smem_q4[0][lane];
        const float4 qv1 = smem_q4[1][lane];
        const float4 qv2 = smem_q4[2][lane];
        const float4 qv3 = smem_q4[3][lane];
        auto score_one = [&](int b_idx, const float4 bk) {
            float s_tot = 0.0f;
            float d0 = q38_qsa::warp_sum(qv0.x * bk.x + qv0.y * bk.y + qv0.z * bk.z + qv0.w * bk.w);
            if (d0 > 0.0f) s_tot += d0;
            float d1 = q38_qsa::warp_sum(qv1.x * bk.x + qv1.y * bk.y + qv1.z * bk.z + qv1.w * bk.w);
            if (d1 > 0.0f) s_tot += d1;
            float d2 = q38_qsa::warp_sum(qv2.x * bk.x + qv2.y * bk.y + qv2.z * bk.z + qv2.w * bk.w);
            if (d2 > 0.0f) s_tot += d2;
            float d3 = q38_qsa::warp_sum(qv3.x * bk.x + qv3.y * bk.y + qv3.z * bk.z + qv3.w * bk.w);
            if (d3 > 0.0f) s_tot += d3;
            if (lane == 0) {
                block_scores[b_idx] = s_tot * 0.08838834764831845f;
            }
        };
        int b = blockIdx.x * 8 + warp_id;
        for (; b + 3 * stride < n_blocks; b += 4 * stride) {
            const float4 bk0 = block_k4_cache[static_cast<size_t>(b) * 32u + lane];
            const float4 bk1 = block_k4_cache[static_cast<size_t>(b + stride) * 32u + lane];
            const float4 bk2 = block_k4_cache[static_cast<size_t>(b + 2 * stride) * 32u + lane];
            const float4 bk3 = block_k4_cache[static_cast<size_t>(b + 3 * stride) * 32u + lane];
            score_one(b, bk0);
            score_one(b + stride, bk1);
            score_one(b + 2 * stride, bk2);
            score_one(b + 3 * stride, bk3);
        }
        for (; b < n_blocks; b += stride) {
            const float4 bk = block_k4_cache[static_cast<size_t>(b) * 32u + lane];
            score_one(b, bk);
        }
    }
    q38_qsa::pdl_trigger();
}

// 3. Fixed-Grid `(1, 1)` CUDA-Graph-Safe Single-Read Radix Top-512 Compact Selector (`Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_select_top512_compact(
    const float* scores,                        // [max_blocks]
    const int32_t* pos_ptr,
    int32_t* out_sel_blocks) {                  // [512]
    __shared__ uint32_t smem_u[q38_qsa::kRadixSmemCap];
    __shared__ uint32_t hist[256];
    __shared__ int s_w_eq[8];
    __shared__ int s_w_gt[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_k_rem;
    __shared__ int s_done;

    q38_qsa::pdl_wait();
    const int n_blocks = (*pos_ptr + 1) >> 2;
    q38_qsa::select_top512_radix_cta(
        scores, n_blocks, out_sel_blocks,
        smem_u, hist, s_w_eq, s_w_gt, s_prefix, s_mask, s_k_rem, s_done);
    q38_qsa::pdl_trigger();
}

// 4. `12:1` GQA-Shared Tensor Core `66`-Split-KV Decode & `0-ULP` Verify (`Grid (2, 66 * B)`, `Block 128`)
// Each CTA processes all `12` GQA query heads sharing `kvh = blockIdx.x` over `<= 32` attended
// sparse KV tokens for token `b_tok = blockIdx.y / 66`, matching Solo Decode bit-for-bit (`0 ULP`)!
extern "C" __global__ __launch_bounds__(128, 2) void q38_qsa_attn_split_i8(
    const float* q_rot,                         // [B, 24, 256]
    const uint2* k_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* k_sm_u32,                   // [max_ctx, 2, 8]
    const uint2* v_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* v_sm_u32,                   // [max_ctx, 2, 8]
    const int32_t* sel_blocks,                  // [B, 512]
    const int32_t* pos_ptr,
    int32_t kv_is_int8,
    float* part_m_out,                          // [B, 24, 66]
    float* part_l_out,                          // [B, 24, 66]
    float* part_o_out) {                        // [B, 24, 66, 256]
    const int kvh = blockIdx.x;                 // 0..1
    const int b_tok = blockIdx.y / q38_qsa::kQsaAttnSplits;
    const int split = blockIdx.y - b_tok * q38_qsa::kQsaAttnSplits;

    q38_qsa::pdl_wait();
    const int pos = *pos_ptr + b_tok;
    const int n = pos + 1;
    const int n_blocks = n >> 2;
    const int n_sel = (n_blocks < 512) ? n_blocks : 512;
    const int sel_toks4 = n_sel << 2;
    const int total_toks = sel_toks4 + (n & 3);
    const int raw_per_split = (total_toks + q38_qsa::kQsaAttnSplits - 1) / q38_qsa::kQsaAttnSplits;
    const int per_split = (raw_per_split < 32) ? 32 : raw_per_split;
    const int idx_begin = split * per_split;
    const int idx_end = (idx_begin + per_split < total_toks) ? (idx_begin + per_split) : total_toks;
    const size_t part_base = static_cast<size_t>(b_tok) * (24u * static_cast<size_t>(q38_qsa::kQsaAttnSplits));

    q38_qsa::sparse_tc_gqa_core<true>(
        q_rot + (static_cast<size_t>(b_tok) * 24u + static_cast<size_t>(kvh) * 12u) * 256u,
        nullptr,
        k_codes_or_fp16,
        k_sm_u32,
        v_codes_or_fp16,
        v_sm_u32,
        sel_blocks + static_cast<size_t>(b_tok) * 512u,
        n_blocks,
        sel_toks4,
        idx_begin,
        idx_end,
        kvh,
        split,
        kv_is_int8,
        part_m_out + part_base,
        part_l_out + part_base,
        part_o_out + part_base * 256u,
        nullptr);
    q38_qsa::pdl_trigger();
}

// 5. `24`-CTA `66`-Way Split-KV Combine + Output Gate (`Grid (24, B)`, `Block 256`)
// Computes normalized split weights ONCE per CTA in warp 0 (`smem_w[66]`), then sweeps active splits.
extern "C" __global__ __launch_bounds__(256) void q38_qsa_attn_reduce(
    const float* part_m,                        // [B, 24, 66]
    const float* part_l,                        // [B, 24, 66]
    const float* part_o,                        // [B, 24, 66, 256]
    const float* q_gate,                        // [B, 24, 256]
    float* attn_out) {                          // [B, 24, 256]
    __shared__ float smem_m[q38_qsa::kQsaAttnSplits];
    __shared__ float smem_l[q38_qsa::kQsaAttnSplits];
    __shared__ float smem_w[q38_qsa::kQsaAttnSplits];
    __shared__ float smem_inv_denom;
    __shared__ int smem_n_active;

    const int h = blockIdx.x;
    const int b_tok = blockIdx.y;
    const int d = threadIdx.x;
    const size_t head_idx = static_cast<size_t>(b_tok) * 24u + static_cast<size_t>(h);
    const size_t base = head_idx * static_cast<size_t>(q38_qsa::kQsaAttnSplits);

    q38_qsa::pdl_wait();
    if (d < q38_qsa::kQsaAttnSplits) {
        smem_m[d] = part_m[base + d];
        smem_l[d] = part_l[base + d];
    }
    __syncthreads();

    if (d < 32) {
        float m_loc = -1e30f;
        int max_act = 0;
        for (int s = d; s < q38_qsa::kQsaAttnSplits; s += 32) {
            float ls = smem_l[s];
            if (ls > 0.0f) {
                float ms = smem_m[s];
                if (ms > m_loc) m_loc = ms;
                max_act = s + 1;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xFFFFFFFFu, m_loc, mask));
            int other_act = __shfl_xor_sync(0xFFFFFFFFu, max_act, mask);
            if (other_act > max_act) max_act = other_act;
        }
        float d_loc = 0.0f;
        for (int s = d; s < q38_qsa::kQsaAttnSplits; s += 32) {
            float ls = smem_l[s];
            float ws = (ls > 0.0f) ? q38_qsa::ptx_exp(smem_m[s] - m_loc) : 0.0f;
            smem_w[s] = ws;
            d_loc += ls * ws;
        }
        d_loc = q38_qsa::warp_sum(d_loc);
        if (d == 0) {
            smem_inv_denom = q38_qsa::ptx_rcp(fmaxf(d_loc, 1e-20f));
            smem_n_active = max_act;
        }
    }
    __syncthreads();

    const int n_active = smem_n_active;
    float sum_d = 0.0f;
    for (int s = 0; s < n_active; ++s) {
        float w = smem_w[s];
        if (w > 0.0f) {
            sum_d = fmaf(part_o[(base + static_cast<size_t>(s)) * 256u + static_cast<size_t>(d)], w, sum_d);
        }
    }
    float g = q38_qsa::ptx_sigmoid(q_gate[head_idx * 256u + static_cast<size_t>(d)]);
    attn_out[head_idx * 256u + static_cast<size_t>(d)] = (sum_d * smem_inv_denom) * g;
    q38_qsa::pdl_trigger();
}

// 6. Batched QSA Prep + Group-32 Affine INT8 K/V Cache (`Grid (31, B)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_prep_batch_i8(
    const float* qsa_proj_batch,               // [B, 13952]
    const float* __restrict__ q_norm_w,        // [256]
    const float* __restrict__ k_norm_w,        // [256]
    const float* __restrict__ idx_q_norm_w,    // [128]
    const float* __restrict__ inv_freq32,      // [32]
    const int32_t* pos0_ptr,
    float* q_rot_batch,                        // [B, 24, 256]
    float* q_gate_batch,                       // [B, 24, 256]
    uint32_t* k_codes_u32,                     // [max_ctx, 2, 64]
    uint32_t* k_sm_u32,                        // [max_ctx, 2, 8]
    uint32_t* v_codes_u32,                     // [max_ctx, 2, 64]
    uint32_t* v_sm_u32,                        // [max_ctx, 2, 8]
    float* idx_q_batch,                        // [B, 4, 128]
    float* idx_raw_k_cache) {                  // [max_ctx, 128]
    __shared__ float smem_vec[256];
    __shared__ float smem_red[8];

    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    q38_qsa::pdl_wait();
    const int pos = *pos0_ptr + b;
    const float* qsa_proj = qsa_proj_batch + static_cast<size_t>(b) * 13952u;

    if (blk < 24) {
        const int h = blk;
        const float* src = qsa_proj + h * 512;
        q_gate_batch[static_cast<size_t>(b) * 6144u + h * 256 + tid] = src[256 + tid];
        float v = src[tid];
        float sq = q38_qsa::warp_sum(v * v);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = q38_qsa::warp_sum(tot);
            if (lane == 0) smem_red[0] = q38_qsa::ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = v * smem_red[0] * q_norm_w[tid];
        __syncthreads();

        float out_v = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_v = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q_rot_batch[static_cast<size_t>(b) * 6144u + h * 256 + tid] = out_v;
    } else if (blk < 26) {
        const int kh = blk - 24;
        const size_t head_slot = static_cast<size_t>(pos) * 2u + static_cast<size_t>(kh);
        const float kv = qsa_proj[12288 + kh * 256 + tid];
        const float vv = qsa_proj[12800 + kh * 256 + tid];

        q38_qsa::quantize_store_kv_head_i8(
            vv, tid, warp_id, lane,
            v_codes_u32 + head_slot * 64u,
            v_sm_u32 + head_slot * 8u);

        float sq = q38_qsa::warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = q38_qsa::warp_sum(tot);
            if (lane == 0) smem_red[0] = q38_qsa::ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = kv * smem_red[0] * k_norm_w[tid];
        __syncthreads();

        float out_k = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q38_qsa::quantize_store_kv_head_i8(
            out_k, tid, warp_id, lane,
            k_codes_u32 + head_slot * 64u,
            k_sm_u32 + head_slot * 8u);
    } else if (blk < 30) {
        const int ih = blk - 26;
        float qv = 0.0f;
        if (tid < 128) {
            qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = q38_qsa::warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
        }
        __syncthreads();
        if (tid < 128) {
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
        }
        __syncthreads();
        if (tid < 128) {
            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
                out_q = (tid < 32)
                    ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                    : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
            }
            idx_q_batch[static_cast<size_t>(b) * 512u + ih * 128 + tid] = out_q;
        }
    } else {
        if (tid < 128) {
            idx_raw_k_cache[static_cast<size_t>(pos) * 128u + tid] = qsa_proj[13824 + tid];
        }
    }
    q38_qsa::pdl_trigger();
}

// 7. Tensor Core `m16n8k16` Batched QSA Block Scorer (`Grid (ceil(max_blocks / 32), ceil(B / 4))`, `Block 128`)
extern "C" __global__ __launch_bounds__(128) void q38_qsa_score_blocks_tc(
    const float* idx_q_batch,                   // [B, 4, 128]
    const float* block_k_cache,                 // [max_blocks, 128]
    const int32_t* pos0_ptr,
    int32_t batch_rows,
    int32_t mask_stride,
    float* block_scores_batch) {                // [B, mask_stride]
    __shared__ uint32_t a16[16][68];            // [16, 64] bf16x2 (`4.25 KiB`)
    __shared__ uint32_t b16[32][68];            // [32, 64] bf16x2 (`8.50 KiB`)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_base = blockIdx.y * 4;
    const int first_blk_base = blockIdx.x * 32;

    q38_qsa::pdl_wait();
    const int pos0 = *pos0_ptr;
    const int max_q_pos = pos0 + ((q_base + 3 < batch_rows) ? (q_base + 3) : (batch_rows - 1));
    const int max_n_blocks = (max_q_pos + 1) >> 2;
    if (max_n_blocks <= 512 || first_blk_base >= max_n_blocks) {
        q38_qsa::pdl_trigger();
        return;
    }

    for (int i = tid; i < 16 * 64; i += 128) {
        const int r = i >> 6;
        const int kp = i & 63;
        const int q_local = r & 3;
        const int ih = ((r >> 3) << 1) | ((r >> 2) & 1);
        const int q_tok = q_base + q_local;
        float lo = 0.0f, hi = 0.0f;
        if (q_tok < batch_rows) {
            const float* src = idx_q_batch + (static_cast<size_t>(q_tok) * 4u + static_cast<size_t>(ih)) * 128u + kp * 2;
            lo = src[0];
            hi = src[1];
        }
        a16[r][kp] = q38_qsa::pack_bf16x2(lo, hi);
    }

    const int ar = lane >> 2;
    const int br = warp_id * 8 + (lane >> 2);
    const int kp_off = lane & 3;

    for (int blk_base = first_blk_base; blk_base < max_n_blocks; blk_base += gridDim.x * 32) {
        for (int i = tid; i < 32 * 64; i += 128) {
            const int c = i >> 6;
            const int kp = i & 63;
            const int blk = blk_base + c;
            float lo = 0.0f, hi = 0.0f;
            if (blk < max_n_blocks) {
                const float* src = block_k_cache + static_cast<size_t>(blk) * 128u + kp * 2;
                lo = src[0];
                hi = src[1];
            }
            b16[c][kp] = q38_qsa::pack_bf16x2(lo, hi);
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k0 = ks * 8 + kp_off;
            uint32_t a_frag[4] = {
                a16[ar][k0],
                a16[ar + 8][k0],
                a16[ar][k0 + 4],
                a16[ar + 8][k0 + 4]
            };
            q38_qsa::mma_m16n8k16_bf16(acc, a_frag, b16[br][k0], b16[br][k0 + 4]);
        }

        float s0 = fmaxf(acc[0], 0.0f) + fmaxf(acc[2], 0.0f);
        float s1 = fmaxf(acc[1], 0.0f) + fmaxf(acc[3], 0.0f);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (lane < 16) {
            const int q_local = lane >> 2;
            const int q_tok = q_base + q_local;
            if (q_tok < batch_rows) {
                const int n_blocks_q = (pos0 + q_tok + 1) >> 2;
                if (n_blocks_q > 512) {
                    const int blk0 = blk_base + warp_id * 8 + (lane & 3) * 2;
                    float* dst = block_scores_batch + static_cast<size_t>(q_tok) * static_cast<size_t>(mask_stride);
                    if (blk0 < n_blocks_q) {
                        dst[blk0] = s0 * 0.08838834764831845f;
                    }
                    if (blk0 + 1 < n_blocks_q) {
                        dst[blk0 + 1] = s1 * 0.08838834764831845f;
                    }
                }
            }
        }
        __syncthreads();
    }
    q38_qsa::pdl_trigger();
}

// 8. Batched Single-Read Radix Top-512 Compact Selector (`Grid (1, B)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_select_top512_compact_batch(
    const float* scores_batch,                  // [B, mask_stride]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    int32_t* sel_blocks_batch) {                // [B, 512]
    __shared__ uint32_t smem_u[q38_qsa::kRadixSmemCap];
    __shared__ uint32_t hist[256];
    __shared__ int s_w_eq[8];
    __shared__ int s_w_gt[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_k_rem;
    __shared__ int s_done;

    const int b_tok = blockIdx.y;
    q38_qsa::pdl_wait();
    const int n_blocks = (*pos0_ptr + b_tok + 1) >> 2;
    q38_qsa::select_top512_radix_cta(
        scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride),
        n_blocks,
        sel_blocks_batch + static_cast<size_t>(b_tok) * 512u,
        smem_u, hist, s_w_eq, s_w_gt, s_prefix, s_mask, s_k_rem, s_done);
    q38_qsa::pdl_trigger();
}

// 9. Batched `12:1` GQA FP16 Tensor Core `m16n8k16` Sparse FlashAttention (`Grid (2, B)`, `Block 128`)
extern "C" __global__ __launch_bounds__(128, 3) void q38_qsa_attn_sparse_tc_i8(
    const float* q_rot_batch,                   // [B, 24, 256]
    const float* q_gate_batch,                  // [B, 24, 256]
    const uint2* k_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* k_sm_u32,                   // [max_ctx, 2, 8]
    const uint2* v_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* v_sm_u32,                   // [max_ctx, 2, 8]
    const int32_t* sel_blocks_batch,            // [B, 512]
    const int32_t* pos0_ptr,
    int32_t kv_is_int8,
    float* attn_out_batch) {                    // [B, 24, 256]
    const int kvh = blockIdx.x;
    const int b_tok = blockIdx.y;

    q38_qsa::pdl_wait();
    const int pos = *pos0_ptr + b_tok;
    const int n = pos + 1;
    const int n_blocks = n >> 2;
    const int n_sel = (n_blocks < 512) ? n_blocks : 512;
    const int sel_toks4 = n_sel << 2;
    const int total_toks = sel_toks4 + (n & 3);
    const size_t tok_head_base = (static_cast<size_t>(b_tok) * 24u + static_cast<size_t>(kvh) * 12u) * 256u;

    q38_qsa::sparse_tc_gqa_core<false>(
        q_rot_batch + tok_head_base,
        q_gate_batch + tok_head_base,
        k_codes_or_fp16,
        k_sm_u32,
        v_codes_or_fp16,
        v_sm_u32,
        sel_blocks_batch + static_cast<size_t>(b_tok) * 512u,
        n_blocks,
        sel_toks4,
        0,
        total_toks,
        kvh,
        0,
        kv_is_int8,
        nullptr,
        nullptr,
        nullptr,
        attn_out_batch + tok_head_base);
    q38_qsa::pdl_trigger();
}

namespace q38_qsa {

struct QsaSparse4Smem {
    uint32_t q[4][16][132];
    union {
        uint32_t k[64][132];
        uint32_t vt[256][18];
    } kv;
    uint32_t blk_mask[4][256];
    uint16_t u_blks[2056];
    uint32_t p[4][16][34];
    float w_max[4][4][16];
    float w_sum[4][4][16];
    float m_old[4][16];
    float l_row[4][16];
    int w_cnt[8];
    int n_union;
};

} // namespace q38_qsa

// 10. `4`-Query-Token Union-Block GQA Tensor Core Sparse FlashAttention (`Grid (2, ceil(B/4))`, `Block 256`)
// Merges the selected Top-512 4-token KV block lists of `4` consecutive query tokens into a sorted union
// (`~2.8x` fewer KV DRAM reads & INT8 dequantizations!) while enforcing each query token's exact Top-512
// + causal block mask (`0` approximation, `87,092 B` dynamic SMEM).
extern "C" __global__ __launch_bounds__(256, 1) void q38_qsa_attn_sparse4_tc_i8(
    const float* q_rot_batch,                   // [B, 24, 256]
    const float* q_gate_batch,                  // [B, 24, 256]
    const uint2* k_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* k_sm_u32,                   // [max_ctx, 2, 8]
    const uint2* v_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* v_sm_u32,                   // [max_ctx, 2, 8]
    const int32_t* sel_blocks_batch,            // [B, 512]
    const int32_t* pos0_ptr,
    int32_t batch_rows,
    int32_t kv_is_int8,
    float* attn_out_batch) {                    // [B, 24, 256]
    extern __shared__ char qsa_s4_raw[];
    q38_qsa::QsaSparse4Smem& sm = *reinterpret_cast<q38_qsa::QsaSparse4Smem*>(qsa_s4_raw);

    const int kvh = blockIdx.x;                 // 0..1
    const int q_base = blockIdx.y * 4;
    const int n_q = ((batch_rows - q_base) < 4) ? (batch_rows - q_base) : 4;
    const int tid = threadIdx.x;                // 0..255
    const int warp_id = tid >> 5;               // 0..7
    const int lane = tid & 31;
    const int q_pair = warp_id >> 2;            // 0..1 (`q0,q1` vs `q2,q3`)
    const int d_warp = warp_id & 3;             // 0..3 (`64` D-cols / `8` KV-cols each)
    const int ar = lane >> 2;                   // 0..7
    const int kp_off = lane & 3;                // 0..3

    q38_qsa::pdl_wait();
    if (n_q <= 0) {
        q38_qsa::pdl_trigger();
        return;
    }

    const int pos0 = *pos0_ptr;
    const int max_pos_grp = pos0 + q_base + n_q - 1;

    // 1. Load `Q` (`4` queries × `12` heads, scaled by `1/16`) + clear bitmasks & online softmax state
    #pragma unroll
    for (int qs = 0; qs < 4; ++qs) {
        sm.blk_mask[qs][tid] = 0u;
        for (int i = tid; i < 16 * 128; i += 256) {
            const int r = i >> 7;
            const int dp = i & 127;
            float lo = 0.0f, hi = 0.0f;
            if (qs < n_q && r < 12) {
                const float* qp = q_rot_batch
                    + (static_cast<size_t>(q_base + qs) * 24u + static_cast<size_t>(kvh * 12 + r)) * 256u
                    + dp * 2;
                lo = qp[0] * 0.0625f;
                hi = qp[1] * 0.0625f;
            }
            sm.q[qs][r][dp] = q38_qsa::pack_f16x2(lo, hi);
        }
    }
    if (tid < 64) {
        sm.m_old[tid >> 4][tid & 15] = -1e30f;
        sm.l_row[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    // 2. Populate exact per-query Top-512 + causal tail block bitmasks (`<= 8,192` blocks)
    for (int qs = 0; qs < n_q; ++qs) {
        const int pos_q = pos0 + q_base + qs;
        const int n_tok_q = pos_q + 1;
        const int nb_q = n_tok_q >> 2;
        if (nb_q <= 512) {
            const int b_lo = tid * 32;
            uint32_t m_word = 0u;
            if (b_lo + 32 <= nb_q) {
                m_word = 0xFFFFFFFFu;
            } else if (b_lo < nb_q) {
                m_word = (1u << (nb_q - b_lo)) - 1u;
            }
            if ((n_tok_q & 3) != 0 && (nb_q >> 5) == tid && tid < 256) {
                m_word |= (1u << (nb_q & 31));
            }
            sm.blk_mask[qs][tid] = m_word;
        } else {
            const int32_t* sb = sel_blocks_batch + static_cast<size_t>(q_base + qs) * 512u;
            #pragma unroll
            for (int p_i = 0; p_i < 2; ++p_i) {
                const int b_id = sb[p_i * 256 + tid];
                if (b_id >= 0 && b_id < nb_q && (b_id >> 5) < 256) {
                    atomicOr(&sm.blk_mask[qs][b_id >> 5], 1u << (b_id & 31));
                }
            }
            if (tid == 0 && (n_tok_q & 3) != 0 && (nb_q >> 5) < 256) {
                atomicOr(&sm.blk_mask[qs][nb_q >> 5], 1u << (nb_q & 31));
            }
        }
    }
    __syncthreads();

    // 3. Single-pass 256-thread parallel union + ascending block compaction (`u_blks[0..n_union)`)
    uint32_t uw = sm.blk_mask[0][tid] | sm.blk_mask[1][tid] | sm.blk_mask[2][tid] | sm.blk_mask[3][tid];
    int my_cnt = __popc(uw);
    int pref = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n_v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
        if (lane >= off) pref += n_v;
    }
    if (lane == 31) {
        sm.w_cnt[warp_id] = pref;
    }
    __syncthreads();

    if (warp_id == 0) {
        int wc = (lane < 8) ? sm.w_cnt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n_v = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            if (lane >= off) wc += n_v;
        }
        if (lane < 8) sm.w_cnt[lane] = wc;
        if (lane == 7) sm.n_union = wc;
    }
    __syncthreads();

    int out_idx = ((warp_id > 0) ? sm.w_cnt[warp_id - 1] : 0) + pref - my_cnt;
    while (uw != 0u) {
        const int bit = __ffs(uw) - 1;
        uw &= (uw - 1u);
        sm.u_blks[out_idx++] = static_cast<uint16_t>(tid * 32 + bit);
    }
    __syncthreads();

    const int n_union = sm.n_union;
    const int total_u_cols = n_union << 2;

    auto load_k_half = [&](int col_base) {
        if (kv_is_int8) {
            const int dp4 = lane * 4;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int r_kv = step * 8 + warp_id;
                const int c_gl = col_base + r_kv;
                const int u_i = c_gl >> 2;
                uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                if (u_i < n_union) {
                    const int j = (static_cast<int>(sm.u_blks[u_i]) << 2) | (c_gl & 3);
                    if (j <= max_pos_grp) {
                        const size_t hs = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                        uint2 kp = k_codes_or_fp16[hs * 32u + static_cast<size_t>(lane)];
                        uint32_t sm_bits = k_sm_u32[hs * 8u + static_cast<size_t>(lane >> 2)];
                        float ks = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(sm_bits & 0xFFFFu));
                        float km = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(sm_bits >> 16));
                        p0 = q38_qsa::pack_f16x2(
                            fmaf(static_cast<float>(kp.x & 0xFFu), ks, km),
                            fmaf(static_cast<float>((kp.x >> 8) & 0xFFu), ks, km));
                        p1 = q38_qsa::pack_f16x2(
                            fmaf(static_cast<float>((kp.x >> 16) & 0xFFu), ks, km),
                            fmaf(static_cast<float>(kp.x >> 24), ks, km));
                        p2 = q38_qsa::pack_f16x2(
                            fmaf(static_cast<float>(kp.y & 0xFFu), ks, km),
                            fmaf(static_cast<float>((kp.y >> 8) & 0xFFu), ks, km));
                        p3 = q38_qsa::pack_f16x2(
                            fmaf(static_cast<float>((kp.y >> 16) & 0xFFu), ks, km),
                            fmaf(static_cast<float>(kp.y >> 24), ks, km));
                    }
                }
                sm.kv.k[r_kv][dp4 + 0] = p0;
                sm.kv.k[r_kv][dp4 + 1] = p1;
                sm.kv.k[r_kv][dp4 + 2] = p2;
                sm.kv.k[r_kv][dp4 + 3] = p3;
            }
        } else {
            const uint4* k_u128 = reinterpret_cast<const uint4*>(k_codes_or_fp16);
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int r_kv = step * 8 + warp_id;
                const int c_gl = col_base + r_kv;
                const int u_i = c_gl >> 2;
                uint4 kp = make_uint4(0u, 0u, 0u, 0u);
                if (u_i < n_union) {
                    const int j = (static_cast<int>(sm.u_blks[u_i]) << 2) | (c_gl & 3);
                    if (j <= max_pos_grp) {
                        const size_t hs = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                        kp = k_u128[hs * 32u + static_cast<size_t>(lane)];
                    }
                }
                const int dp4 = lane * 4;
                sm.kv.k[r_kv][dp4 + 0] = kp.x;
                sm.kv.k[r_kv][dp4 + 1] = kp.y;
                sm.kv.k[r_kv][dp4 + 2] = kp.z;
                sm.kv.k[r_kv][dp4 + 3] = kp.w;
            }
        }
    };

    auto load_v_half = [&](int col_base) {
        const int d_base = lane * 8;
        if (kv_is_int8) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int tp = warp_id * 2 + sub;
                float v0[8] = {0,0,0,0,0,0,0,0};
                float v1[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int pair_k = 0; pair_k < 2; ++pair_k) {
                    const int c_gl = col_base + tp * 2 + pair_k;
                    const int u_i = c_gl >> 2;
                    if (u_i < n_union) {
                        const int j = (static_cast<int>(sm.u_blks[u_i]) << 2) | (c_gl & 3);
                        if (j <= max_pos_grp) {
                            const size_t hs = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                            uint2 vp = v_codes_or_fp16[hs * 32u + static_cast<size_t>(lane)];
                            uint32_t sm_bits = v_sm_u32[hs * 8u + static_cast<size_t>(lane >> 2)];
                            float vs = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(sm_bits & 0xFFFFu));
                            float vm = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(sm_bits >> 16));
                            float (&vdst)[8] = (pair_k == 0) ? v0 : v1;
                            vdst[0] = fmaf(static_cast<float>(vp.x & 0xFFu), vs, vm);
                            vdst[1] = fmaf(static_cast<float>((vp.x >> 8) & 0xFFu), vs, vm);
                            vdst[2] = fmaf(static_cast<float>((vp.x >> 16) & 0xFFu), vs, vm);
                            vdst[3] = fmaf(static_cast<float>(vp.x >> 24), vs, vm);
                            vdst[4] = fmaf(static_cast<float>(vp.y & 0xFFu), vs, vm);
                            vdst[5] = fmaf(static_cast<float>((vp.y >> 8) & 0xFFu), vs, vm);
                            vdst[6] = fmaf(static_cast<float>((vp.y >> 16) & 0xFFu), vs, vm);
                            vdst[7] = fmaf(static_cast<float>(vp.y >> 24), vs, vm);
                        }
                    }
                }
                #pragma unroll
                for (int dd = 0; dd < 8; ++dd) {
                    sm.kv.vt[d_base + dd][tp] = q38_qsa::pack_f16x2(v0[dd], v1[dd]);
                }
            }
        } else {
            const uint4* v_u128 = reinterpret_cast<const uint4*>(v_codes_or_fp16);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int tp = warp_id * 2 + sub;
                float v0[8] = {0,0,0,0,0,0,0,0};
                float v1[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int pair_k = 0; pair_k < 2; ++pair_k) {
                    const int c_gl = col_base + tp * 2 + pair_k;
                    const int u_i = c_gl >> 2;
                    if (u_i < n_union) {
                        const int j = (static_cast<int>(sm.u_blks[u_i]) << 2) | (c_gl & 3);
                        if (j <= max_pos_grp) {
                            const size_t hs = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                            uint4 vp = v_u128[hs * 32u + static_cast<size_t>(lane)];
                            float (&vdst)[8] = (pair_k == 0) ? v0 : v1;
                            vdst[0] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.x & 0xFFFFu));
                            vdst[1] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.x >> 16));
                            vdst[2] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.y & 0xFFFFu));
                            vdst[3] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.y >> 16));
                            vdst[4] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.z & 0xFFFFu));
                            vdst[5] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.z >> 16));
                            vdst[6] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.w & 0xFFFFu));
                            vdst[7] = q38_qsa::fp16_bits_to_f32(static_cast<uint16_t>(vp.w >> 16));
                        }
                    }
                }
                #pragma unroll
                for (int dd = 0; dd < 8; ++dd) {
                    sm.kv.vt[d_base + dd][tp] = q38_qsa::pack_f16x2(v0[dd], v1[dd]);
                }
            }
        }
    };

    auto col_valid_for_q = [&](int c_gl, int qs) -> bool {
        if (qs >= n_q) return false;
        const int u_i = c_gl >> 2;
        if (u_i >= n_union) return false;
        const int blk = static_cast<int>(sm.u_blks[u_i]);
        if (((sm.blk_mask[qs][blk >> 5] >> (blk & 31)) & 1u) == 0u) return false;
        const int kv_tok = (blk << 2) | (c_gl & 3);
        return kv_tok <= (pos0 + q_base + qs);
    };

    float o_acc[2][8][4] = {};

    for (int tile_base = 0; tile_base < total_u_cols; tile_base += 64) {
        const int valid_cols = ((total_u_cols - tile_base) < 64) ? (total_u_cols - tile_base) : 64;
        float s_lo[2][4];
        float s_hi[2][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                s_lo[ms][v] = -1e30f;
                s_hi[ms][v] = -1e30f;
            }
        }

        // --- QK^T Half 0 (`cols 0..31`) ---
        load_k_half(tile_base);
        __syncthreads();

        {
            const int br = d_warp * 8 + ar;
            const int c0 = tile_base + d_warp * 8 + kp_off * 2;
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int qs = q_pair * 2 + ms;
                if (qs < n_q) {
                    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < 16; ++ks) {
                        const int k0 = ks * 8 + kp_off;
                        uint32_t a_frag[4] = {
                            sm.q[qs][ar][k0], sm.q[qs][ar + 8][k0],
                            sm.q[qs][ar][k0 + 4], sm.q[qs][ar + 8][k0 + 4]
                        };
                        q38_qsa::mma_m16n8k16_f16(acc0, a_frag, sm.kv.k[br][k0], sm.kv.k[br][k0 + 4]);
                    }
                    const bool v0 = col_valid_for_q(c0, qs);
                    const bool v1 = col_valid_for_q(c0 + 1, qs);
                    s_lo[ms][0] = v0 ? acc0[0] : -1e30f;
                    s_lo[ms][1] = v1 ? acc0[1] : -1e30f;
                    s_lo[ms][2] = v0 ? acc0[2] : -1e30f;
                    s_lo[ms][3] = v1 ? acc0[3] : -1e30f;
                }
            }
        }
        __syncthreads();

        // --- QK^T Half 1 (`cols 32..63`) ---
        if (valid_cols > 32) {
            load_k_half(tile_base + 32);
            __syncthreads();

            const int br = d_warp * 8 + ar;
            const int c1 = tile_base + 32 + d_warp * 8 + kp_off * 2;
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int qs = q_pair * 2 + ms;
                if (qs < n_q) {
                    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < 16; ++ks) {
                        const int k0 = ks * 8 + kp_off;
                        uint32_t a_frag[4] = {
                            sm.q[qs][ar][k0], sm.q[qs][ar + 8][k0],
                            sm.q[qs][ar][k0 + 4], sm.q[qs][ar + 8][k0 + 4]
                        };
                        q38_qsa::mma_m16n8k16_f16(acc1, a_frag, sm.kv.k[br][k0], sm.kv.k[br][k0 + 4]);
                    }
                    const bool v0 = col_valid_for_q(c1, qs);
                    const bool v1 = col_valid_for_q(c1 + 1, qs);
                    s_hi[ms][0] = v0 ? acc1[0] : -1e30f;
                    s_hi[ms][1] = v1 ? acc1[1] : -1e30f;
                    s_hi[ms][2] = v0 ? acc1[2] : -1e30f;
                    s_hi[ms][3] = v1 ? acc1[3] : -1e30f;
                }
            }
        }

        // --- Per-Query Online Softmax ---
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int qs = q_pair * 2 + ms;
            float rmax0 = fmaxf(fmaxf(s_lo[ms][0], s_lo[ms][1]), fmaxf(s_hi[ms][0], s_hi[ms][1]));
            float rmax1 = fmaxf(fmaxf(s_lo[ms][2], s_lo[ms][3]), fmaxf(s_hi[ms][2], s_hi[ms][3]));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
            if (kp_off == 0) {
                sm.w_max[qs][d_warp][ar] = rmax0;
                sm.w_max[qs][d_warp][ar + 8] = rmax1;
            }
        }
        __syncthreads();

        const int c_lo_gl = tile_base + d_warp * 8 + kp_off * 2;
        const int c_hi_gl = c_lo_gl + 32;
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int qs = q_pair * 2 + ms;
            if (qs < n_q) {
                const float mo0 = sm.m_old[qs][ar];
                const float mo1 = sm.m_old[qs][ar + 8];
                const float tm0 = fmaxf(
                    fmaxf(sm.w_max[qs][0][ar], sm.w_max[qs][1][ar]),
                    fmaxf(sm.w_max[qs][2][ar], sm.w_max[qs][3][ar]));
                const float tm1 = fmaxf(
                    fmaxf(sm.w_max[qs][0][ar + 8], sm.w_max[qs][1][ar + 8]),
                    fmaxf(sm.w_max[qs][2][ar + 8], sm.w_max[qs][3][ar + 8]));
                const float mn0 = fmaxf(mo0, tm0);
                const float mn1 = fmaxf(mo1, tm1);
                const float al0 = (sm.l_row[qs][ar] == 0.0f) ? 0.0f : q38_qsa::ptx_exp(mo0 - mn0);
                const float al1 = (sm.l_row[qs][ar + 8] == 0.0f) ? 0.0f : q38_qsa::ptx_exp(mo1 - mn1);

                const bool vlo0 = col_valid_for_q(c_lo_gl, qs);
                const bool vlo1 = col_valid_for_q(c_lo_gl + 1, qs);
                const bool vhi0 = col_valid_for_q(c_hi_gl, qs);
                const bool vhi1 = col_valid_for_q(c_hi_gl + 1, qs);

                s_lo[ms][0] = vlo0 ? q38_qsa::ptx_exp(s_lo[ms][0] - mn0) : 0.0f;
                s_lo[ms][1] = vlo1 ? q38_qsa::ptx_exp(s_lo[ms][1] - mn0) : 0.0f;
                s_lo[ms][2] = vlo0 ? q38_qsa::ptx_exp(s_lo[ms][2] - mn1) : 0.0f;
                s_lo[ms][3] = vlo1 ? q38_qsa::ptx_exp(s_lo[ms][3] - mn1) : 0.0f;

                s_hi[ms][0] = vhi0 ? q38_qsa::ptx_exp(s_hi[ms][0] - mn0) : 0.0f;
                s_hi[ms][1] = vhi1 ? q38_qsa::ptx_exp(s_hi[ms][1] - mn0) : 0.0f;
                s_hi[ms][2] = vhi0 ? q38_qsa::ptx_exp(s_hi[ms][2] - mn1) : 0.0f;
                s_hi[ms][3] = vhi1 ? q38_qsa::ptx_exp(s_hi[ms][3] - mn1) : 0.0f;

                sm.p[qs][ar][d_warp * 4 + kp_off] = q38_qsa::pack_f16x2(s_lo[ms][0], s_lo[ms][1]);
                sm.p[qs][ar + 8][d_warp * 4 + kp_off] = q38_qsa::pack_f16x2(s_lo[ms][2], s_lo[ms][3]);
                sm.p[qs][ar][16 + d_warp * 4 + kp_off] = q38_qsa::pack_f16x2(s_hi[ms][0], s_hi[ms][1]);
                sm.p[qs][ar + 8][16 + d_warp * 4 + kp_off] = q38_qsa::pack_f16x2(s_hi[ms][2], s_hi[ms][3]);

                float rsum0 = (s_lo[ms][0] + s_lo[ms][1]) + (s_hi[ms][0] + s_hi[ms][1]);
                float rsum1 = (s_lo[ms][2] + s_lo[ms][3]) + (s_hi[ms][2] + s_hi[ms][3]);
                rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
                rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
                rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
                if (kp_off == 0) {
                    sm.w_sum[qs][d_warp][ar] = rsum0;
                    sm.w_sum[qs][d_warp][ar + 8] = rsum1;
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o_acc[ms][nt][0] *= al0;
                    o_acc[ms][nt][1] *= al0;
                    o_acc[ms][nt][2] *= al1;
                    o_acc[ms][nt][3] *= al1;
                }
            }
        }

        // Load `V Half 0` (`sm.kv.vt`) before barrier (`sm.kv.k` finished before `w_max` barrier!)
        load_v_half(tile_base);
        __syncthreads();

        if (tid < 64) {
            const int qs = tid >> 4;
            const int r = tid & 15;
            if (qs < n_q) {
                float mo_t = sm.m_old[qs][r];
                float tm_t = fmaxf(
                    fmaxf(sm.w_max[qs][0][r], sm.w_max[qs][1][r]),
                    fmaxf(sm.w_max[qs][2][r], sm.w_max[qs][3][r]));
                float mn_t = fmaxf(mo_t, tm_t);
                float al_t = (sm.l_row[qs][r] == 0.0f) ? 0.0f : q38_qsa::ptx_exp(mo_t - mn_t);
                float ts = (sm.w_sum[qs][0][r] + sm.w_sum[qs][1][r])
                         + (sm.w_sum[qs][2][r] + sm.w_sum[qs][3][r]);
                sm.l_row[qs][r] = sm.l_row[qs][r] * al_t + ts;
                sm.m_old[qs][r] = mn_t;
            }
        }

        // --- PV Half 0 (`cols 0..31`) ---
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int qs = q_pair * 2 + ms;
            if (qs < n_q) {
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    uint32_t p_frag[4] = {
                        sm.p[qs][ar][k0], sm.p[qs][ar + 8][k0],
                        sm.p[qs][ar][k0 + 4], sm.p[qs][ar + 8][k0 + 4]
                    };
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int d_col = d_warp * 64 + nt * 8 + ar;
                        q38_qsa::mma_m16n8k16_f16(
                            o_acc[ms][nt], p_frag, sm.kv.vt[d_col][k0], sm.kv.vt[d_col][k0 + 4]);
                    }
                }
            }
        }
        __syncthreads();

        // --- PV Half 1 (`cols 32..63`) ---
        if (valid_cols > 32) {
            load_v_half(tile_base + 32);
            __syncthreads();

            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int qs = q_pair * 2 + ms;
                if (qs < n_q) {
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int k0 = 16 + ks * 8 + kp_off;
                        const int kv0 = ks * 8 + kp_off;
                        uint32_t p_frag[4] = {
                            sm.p[qs][ar][k0], sm.p[qs][ar + 8][k0],
                            sm.p[qs][ar][k0 + 4], sm.p[qs][ar + 8][k0 + 4]
                        };
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            const int d_col = d_warp * 64 + nt * 8 + ar;
                            q38_qsa::mma_m16n8k16_f16(
                                o_acc[ms][nt], p_frag, sm.kv.vt[d_col][kv0], sm.kv.vt[d_col][kv0 + 4]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // 4. Epilogue: normalize by `l_row`, apply `sigmoid(q_gate)`, store `float2`
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int qs = q_pair * 2 + ms;
        if (qs < n_q) {
            const float inv_l0 = q38_qsa::ptx_rcp(fmaxf(sm.l_row[qs][ar], 1e-20f));
            const float inv_l1 = q38_qsa::ptx_rcp(fmaxf(sm.l_row[qs][ar + 8], 1e-20f));
            const size_t head_base = (static_cast<size_t>(q_base + qs) * 24u + static_cast<size_t>(kvh) * 12u) * 256u;
            const float* qg_ptr = q_gate_batch + head_base;
            float* ao_ptr = attn_out_batch + head_base;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d0 = d_warp * 64 + nt * 8 + kp_off * 2;
                if (ar < 12) {
                    float g0 = q38_qsa::ptx_sigmoid(qg_ptr[ar * 256 + d0]);
                    float g1 = q38_qsa::ptx_sigmoid(qg_ptr[ar * 256 + d0 + 1]);
                    *reinterpret_cast<float2*>(ao_ptr + ar * 256 + d0) =
                        make_float2((o_acc[ms][nt][0] * inv_l0) * g0, (o_acc[ms][nt][1] * inv_l0) * g1);
                }
                if (ar + 8 < 12) {
                    float g2 = q38_qsa::ptx_sigmoid(qg_ptr[(ar + 8) * 256 + d0]);
                    float g3 = q38_qsa::ptx_sigmoid(qg_ptr[(ar + 8) * 256 + d0 + 1]);
                    *reinterpret_cast<float2*>(ao_ptr + (ar + 8) * 256 + d0) =
                        make_float2((o_acc[ms][nt][2] * inv_l1) * g2, (o_acc[ms][nt][3] * inv_l1) * g3);
                }
            }
        }
    }
    q38_qsa::pdl_trigger();
}

// ============================================================================
// 11. Issue #334 Track 1: 256-point Walsh-Hadamard Rotated NVFP4 (E2M1 + E4M3/16)
//     QSA KV Cache Pack & Unpack Kernels (`576 B/tok`, `-45.5%` VRAM vs INT8 KV)
// ============================================================================
namespace q38_qsa {

__device__ __forceinline__ void fwht_256_smem(float* sm, int tid) {
    #pragma unroll
    for (int len = 1; len < 256; len <<= 1) {
        const int pair_idx = tid >> 1;
        const int grp = pair_idx / len;
        const int off = pair_idx - grp * len;
        const int i0 = grp * (len << 1) + off;
        const int i1 = i0 + len;
        float a = sm[i0];
        float b = sm[i1];
        __syncthreads();
        if ((tid & 1) == 0) {
            sm[i0] = a + b;
        } else {
            sm[i1] = a - b;
        }
        __syncthreads();
    }
    sm[tid] *= 0.0625f;
    __syncthreads();
}

__device__ __forceinline__ uint32_t f32_to_e4m3_pos_dev(float x) {
    if (!(x > 0.0f)) return 0u;
    float c = (x > 448.0f) ? 448.0f : x;
    uint32_t bits = __float_as_uint(c);
    int exp_f32 = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant_f32 = bits & 0x7FFFFFu;
    int exp_e4 = exp_f32 + 7;
    if (exp_e4 <= 0) {
        uint32_t s = static_cast<uint32_t>(__float2uint_rn(c * 512.0f));
        return (s > 7u) ? 7u : s;
    }
    if (exp_e4 >= 15) return 0x7Eu;
    uint32_t mr = (mant_f32 + (1u << 19)) >> 20;
    if (mr >= 8u) {
        uint32_t ne = static_cast<uint32_t>(exp_e4 + 1);
        return (ne >= 15u) ? 0x7Eu : (ne << 3);
    }
    return (static_cast<uint32_t>(exp_e4) << 3) | mr;
}

__device__ __forceinline__ float e4m3_pos_to_f32_dev(uint32_t b) {
    uint32_t u = b & 0x7Fu;
    if (u == 0u) return 0.0f;
    int exp = static_cast<int>(u >> 3);
    uint32_t mant = u & 7u;
    if (exp == 0) return static_cast<float>(mant) * (1.0f / 512.0f);
    uint32_t f_bits = (static_cast<uint32_t>(exp - 7 + 127) << 23) | (mant << 20);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_dev(float x) {
    uint32_t sign = (__float_as_uint(x) >> 28) & 0x8u;
    float ax = fabsf(x);
    uint32_t idx = (ax < 0.25f) ? 0u
                 : (ax < 0.75f) ? 1u
                 : (ax < 1.25f) ? 2u
                 : (ax < 1.75f) ? 3u
                 : (ax < 2.50f) ? 4u
                 : (ax < 3.50f) ? 5u
                 : (ax < 5.00f) ? 6u : 7u;
    return sign | idx;
}

__device__ __forceinline__ float e2m1_to_f32_dev(uint32_t n) {
    const uint32_t idx = n & 7u;
    float mag = (idx == 0u) ? 0.0f
              : (idx == 1u) ? 0.5f
              : (idx == 2u) ? 1.0f
              : (idx == 3u) ? 1.5f
              : (idx == 4u) ? 2.0f
              : (idx == 5u) ? 3.0f
              : (idx == 6u) ? 4.0f : 6.0f;
    return ((n & 8u) != 0u) ? -mag : mag;
}

} // namespace q38_qsa

/// Packs `num_heads` 256-dim FP32 heads into Hadamard-rotated `NVFP4` (`128 B` data + `16 B` E4M3 scales).
/// Grid: `(num_heads, 1, 1)`, Block: `256`. Uses 32-bit `uint32_t` stores (`0` narrow byte loads/stores).
extern "C" __global__ __launch_bounds__(256, 4) void q38_qsa_kv_nvfp4_pack_256(
    const float* __restrict__ src_f32,          // [num_heads, 256]
    uint32_t* __restrict__ dst_data_u32,        // [num_heads, 32] (128 B/head)
    uint32_t* __restrict__ dst_scales_u32,      // [num_heads, 4]  (16 B/head)
    int32_t num_heads) {
    __shared__ float sm[256];
    __shared__ uint32_t sm_nib[256];
    __shared__ uint32_t sm_sc[16];

    const int h = blockIdx.x;
    if (h >= num_heads) return;
    const int tid = threadIdx.x;

    sm[tid] = src_f32[static_cast<size_t>(h) * 256u + static_cast<size_t>(tid)];
    __syncthreads();
    q38_qsa::fwht_256_smem(sm, tid);

    float v = sm[tid];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const int blk = tid >> 4;
    const uint32_t sc_u8 = q38_qsa::f32_to_e4m3_pos_dev(amax * (1.0f / 6.0f));
    if ((tid & 15) == 0) {
        sm_sc[blk] = sc_u8;
    }
    const float sc = q38_qsa::e4m3_pos_to_f32_dev(sc_u8);
    const float inv_sc = (sc > 0.0f) ? q38_qsa::ptx_rcp(sc) : 0.0f;
    sm_nib[tid] = q38_qsa::f32_to_e2m1_dev(v * inv_sc);
    __syncthreads();

    if (tid < 32) {
        const int base = tid * 8;
        uint32_t word = (sm_nib[base + 0] & 0xFu)
                      | ((sm_nib[base + 1] & 0xFu) << 4)
                      | ((sm_nib[base + 2] & 0xFu) << 8)
                      | ((sm_nib[base + 3] & 0xFu) << 12)
                      | ((sm_nib[base + 4] & 0xFu) << 16)
                      | ((sm_nib[base + 5] & 0xFu) << 20)
                      | ((sm_nib[base + 6] & 0xFu) << 24)
                      | ((sm_nib[base + 7] & 0xFu) << 28);
        dst_data_u32[static_cast<size_t>(h) * 32u + static_cast<size_t>(tid)] = word;
    }
    if (tid < 4) {
        const int sb = tid * 4;
        uint32_t sword = (sm_sc[sb + 0] & 0xFFu)
                       | ((sm_sc[sb + 1] & 0xFFu) << 8)
                       | ((sm_sc[sb + 2] & 0xFFu) << 16)
                       | ((sm_sc[sb + 3] & 0xFFu) << 24);
        dst_scales_u32[static_cast<size_t>(h) * 4u + static_cast<size_t>(tid)] = sword;
    }
}

/// Unpacks `num_heads` Hadamard-rotated `NVFP4` heads back to FP32 (`0` narrow `LDG.E.U8`).
/// Grid: `(num_heads, 1, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256, 4) void q38_qsa_kv_nvfp4_unpack_256(
    const uint32_t* __restrict__ src_data_u32,   // [num_heads, 32]
    const uint32_t* __restrict__ src_scales_u32, // [num_heads, 4]
    float* __restrict__ dst_f32,                 // [num_heads, 256]
    int32_t num_heads) {
    __shared__ float sm[256];
    __shared__ uint32_t sm_data[32];
    __shared__ uint32_t sm_sc[4];

    const int h = blockIdx.x;
    if (h >= num_heads) return;
    const int tid = threadIdx.x;

    if (tid < 32) {
        sm_data[tid] = src_data_u32[static_cast<size_t>(h) * 32u + static_cast<size_t>(tid)];
    }
    if (tid < 4) {
        sm_sc[tid] = src_scales_u32[static_cast<size_t>(h) * 4u + static_cast<size_t>(tid)];
    }
    __syncthreads();

    const uint32_t d_word = sm_data[tid >> 3];
    const uint32_t nib = (d_word >> ((tid & 7) * 4)) & 0xFu;
    const int blk = tid >> 4;
    const uint32_t sc_u8 = (sm_sc[blk >> 2] >> ((blk & 3) * 8)) & 0xFFu;
    const float sc = q38_qsa::e4m3_pos_to_f32_dev(sc_u8);
    sm[tid] = q38_qsa::e2m1_to_f32_dev(nib) * sc;
    __syncthreads();

    q38_qsa::fwht_256_smem(sm, tid);
    dst_f32[static_cast<size_t>(h) * 256u + static_cast<size_t>(tid)] = sm[tid];
}

// ============================================================================
// Issue `#1713`: Batched Multi-Slot (`M = 2..16`) `0-ULP` INT8 QSA Decode Kernels
// Collapses `16 * 12 * 5 = 960` serial launches into `12 * 5 = 60` full-SM launches!
// Per-slot pointer layout (`stride = kQ38QsaPtrTableStride1713 = 6`):
//   `p[0]=k_codes, p[1]=k_sm, p[2]=v_codes, p[3]=v_sm, p[4]=idx_raw_k, p[5]=idx_block_k`.
// ============================================================================

extern "C" __global__ __launch_bounds__(256) void q38_qsa_prep_i8_multislot_1713(
    const float* qsa_proj_batch,               // [M, 13952]
    const float* __restrict__ q_norm_w,        // [256]
    const float* __restrict__ k_norm_w,        // [256]
    const float* __restrict__ idx_q_norm_w,    // [128]
    const float* __restrict__ idx_k_norm_w,    // [128]
    const float* __restrict__ inv_freq32,      // [32]
    const int32_t* __restrict__ active_slots,  // [M]
    const uint64_t* __restrict__ slot_pos_ptrs,// [16] (`const int32_t*`)
    const uint64_t* __restrict__ layer_qsa_ptrs, // [16 * 6]
    float* q_rot_batch,                        // [M, 24, 256]
    float* q_gate_batch,                       // [M, 24, 256]
    float* idx_q_batch) {                      // [M, 4, 128]
    __shared__ float smem_vec[256];
    __shared__ float smem_red[8];

    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    q38_qsa::pdl_wait();
    const int slot = active_slots[r];
    const int pos = *reinterpret_cast<const int32_t*>(slot_pos_ptrs[slot]);
    const uint64_t* const p =
        layer_qsa_ptrs + static_cast<size_t>(slot) * static_cast<size_t>(leansonic::verified::kQ38QsaPtrTableStride1713);
    const float* qsa_proj = qsa_proj_batch + static_cast<size_t>(r) * 13952u;
    float* q_rot_out = q_rot_batch + static_cast<size_t>(r) * 6144u;
    float* q_gate_out = q_gate_batch + static_cast<size_t>(r) * 6144u;
    float* idx_q_out = idx_q_batch + static_cast<size_t>(r) * 512u;

    if (blk < 24) {
        const int h = blk;
        const float* src = qsa_proj + h * 512;
        q_gate_out[h * 256 + tid] = src[256 + tid];
        float v = src[tid];
        float sq = q38_qsa::warp_sum(v * v);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = q38_qsa::warp_sum(tot);
            if (lane == 0) smem_red[0] = q38_qsa::ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = v * smem_red[0] * q_norm_w[tid];
        __syncthreads();

        float out_v = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_v = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q_rot_out[h * 256 + tid] = out_v;
    } else if (blk < 26) {
        uint32_t* k_codes_u32 = reinterpret_cast<uint32_t*>(p[0]);
        uint32_t* k_sm_u32 = reinterpret_cast<uint32_t*>(p[1]);
        uint32_t* v_codes_u32 = reinterpret_cast<uint32_t*>(p[2]);
        uint32_t* v_sm_u32 = reinterpret_cast<uint32_t*>(p[3]);
        const int kh = blk - 24;
        const size_t head_slot = static_cast<size_t>(pos) * 2u + static_cast<size_t>(kh);
        const float kv = qsa_proj[12288 + kh * 256 + tid];
        const float vv = qsa_proj[12800 + kh * 256 + tid];

        q38_qsa::quantize_store_kv_head_i8(
            vv, tid, warp_id, lane,
            v_codes_u32 + head_slot * 64u,
            v_sm_u32 + head_slot * 8u);

        float sq = q38_qsa::warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = q38_qsa::warp_sum(tot);
            if (lane == 0) smem_red[0] = q38_qsa::ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = kv * smem_red[0] * k_norm_w[tid];
        __syncthreads();

        float out_k = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q38_qsa::quantize_store_kv_head_i8(
            out_k, tid, warp_id, lane,
            k_codes_u32 + head_slot * 64u,
            k_sm_u32 + head_slot * 8u);
    } else if (blk < 30) {
        const int ih = blk - 26;
        float qv = 0.0f;
        if (tid < 128) {
            qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = q38_qsa::warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
        }
        __syncthreads();
        if (tid < 128) {
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
        }
        __syncthreads();
        if (tid < 128) {
            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                q38_qsa::ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
                out_q = (tid < 32)
                    ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                    : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
            }
            idx_q_out[ih * 128 + tid] = out_q;
        }
    } else {
        float* idx_raw_k_cache = reinterpret_cast<float*>(p[4]);
        float* idx_block_k_cache = reinterpret_cast<float*>(p[5]);
        float rk = 0.0f;
        if (tid < 128) {
            rk = qsa_proj[13824 + tid];
            idx_raw_k_cache[static_cast<size_t>(pos) * 128u + tid] = rk;
        }
        if ((pos & 3) == 3) {
            const int b_idx = pos >> 2;
            const int g_start = pos - 3;
            float pooled = 0.0f;
            if (tid < 128) {
                pooled = 0.25f * (
                    idx_raw_k_cache[static_cast<size_t>(g_start) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 1) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 2) * 128u + tid] +
                    rk);
                float sq = q38_qsa::warp_sum(pooled * pooled);
                if (lane == 0) smem_red[warp_id] = sq;
            }
            __syncthreads();
            if (tid < 128) {
                float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
                float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
                smem_vec[tid] = pooled * inv * idx_k_norm_w[tid];
            }
            __syncthreads();
            if (tid < 128) {
                float out_bk = smem_vec[tid];
                if (tid < 64) {
                    int f_idx = tid & 31;
                    float s, c;
                    q38_qsa::ptx_sincos_rope(g_start, inv_freq32[f_idx], &s, &c);
                    out_bk = (tid < 32)
                        ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                        : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
                }
                idx_block_k_cache[static_cast<size_t>(b_idx) * 128u + tid] = out_bk;
            }
        }
    }
    q38_qsa::pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 4) void q38_qsa_score_u4_multislot_1713(
    const float4* idx_q4_batch,                // [M, 4, 32]
    const int32_t* __restrict__ active_slots,  // [M]
    const uint64_t* __restrict__ slot_pos_ptrs,// [16]
    const uint64_t* __restrict__ layer_qsa_ptrs, // [16 * 6]
    int32_t mask_stride,
    float* block_scores_batch) {               // [M, mask_stride]
    __shared__ float4 smem_q4[4][33];

    const int r = blockIdx.y;
    q38_qsa::pdl_wait();
    const int slot = active_slots[r];
    const int pos = *reinterpret_cast<const int32_t*>(slot_pos_ptrs[slot]);
    const int n_blocks = (pos + 1) >> 2;
    if (n_blocks > 512) {
        const float4* block_k4_cache = reinterpret_cast<const float4*>(
            layer_qsa_ptrs[static_cast<size_t>(slot) * static_cast<size_t>(leansonic::verified::kQ38QsaPtrTableStride1713) + 5u]);
        const float4* idx_q4 = idx_q4_batch + static_cast<size_t>(r) * 128u;
        float* block_scores = block_scores_batch + static_cast<size_t>(r) * static_cast<size_t>(mask_stride);
        const int tid = threadIdx.x;
        if (tid < 128) {
            smem_q4[tid >> 5][tid & 31] = idx_q4[tid];
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int stride = gridDim.x * 8;
        const float4 qv0 = smem_q4[0][lane];
        const float4 qv1 = smem_q4[1][lane];
        const float4 qv2 = smem_q4[2][lane];
        const float4 qv3 = smem_q4[3][lane];
        auto score_one = [&](int b_idx, const float4 bk) {
            float s_tot = 0.0f;
            float d0 = q38_qsa::warp_sum(qv0.x * bk.x + qv0.y * bk.y + qv0.z * bk.z + qv0.w * bk.w);
            if (d0 > 0.0f) s_tot += d0;
            float d1 = q38_qsa::warp_sum(qv1.x * bk.x + qv1.y * bk.y + qv1.z * bk.z + qv1.w * bk.w);
            if (d1 > 0.0f) s_tot += d1;
            float d2 = q38_qsa::warp_sum(qv2.x * bk.x + qv2.y * bk.y + qv2.z * bk.z + qv2.w * bk.w);
            if (d2 > 0.0f) s_tot += d2;
            float d3 = q38_qsa::warp_sum(qv3.x * bk.x + qv3.y * bk.y + qv3.z * bk.z + qv3.w * bk.w);
            if (d3 > 0.0f) s_tot += d3;
            if (lane == 0) {
                block_scores[b_idx] = s_tot * 0.08838834764831845f;
            }
        };
        int b = blockIdx.x * 8 + warp_id;
        for (; b + 3 * stride < n_blocks; b += 4 * stride) {
            const float4 bk0 = block_k4_cache[static_cast<size_t>(b) * 32u + lane];
            const float4 bk1 = block_k4_cache[static_cast<size_t>(b + stride) * 32u + lane];
            const float4 bk2 = block_k4_cache[static_cast<size_t>(b + 2 * stride) * 32u + lane];
            const float4 bk3 = block_k4_cache[static_cast<size_t>(b + 3 * stride) * 32u + lane];
            score_one(b, bk0);
            score_one(b + stride, bk1);
            score_one(b + 2 * stride, bk2);
            score_one(b + 3 * stride, bk3);
        }
        for (; b < n_blocks; b += stride) {
            const float4 bk = block_k4_cache[static_cast<size_t>(b) * 32u + lane];
            score_one(b, bk);
        }
    }
    q38_qsa::pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256) void q38_qsa_select_top512_multislot_1713(
    const float* scores_batch,                 // [M, mask_stride]
    const int32_t* __restrict__ active_slots,  // [M]
    const uint64_t* __restrict__ slot_pos_ptrs,// [16]
    int32_t mask_stride,
    int32_t* out_sel_blocks_batch) {           // [M, 512]
    __shared__ uint32_t smem_u[q38_qsa::kRadixSmemCap];
    __shared__ uint32_t hist[256];
    __shared__ int s_w_eq[8];
    __shared__ int s_w_gt[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_k_rem;
    __shared__ int s_done;

    const int r = blockIdx.y;
    q38_qsa::pdl_wait();
    const int slot = active_slots[r];
    const int pos = *reinterpret_cast<const int32_t*>(slot_pos_ptrs[slot]);
    const int n_blocks = (pos + 1) >> 2;
    q38_qsa::select_top512_radix_cta(
        scores_batch + static_cast<size_t>(r) * static_cast<size_t>(mask_stride),
        n_blocks,
        out_sel_blocks_batch + static_cast<size_t>(r) * 512u,
        smem_u, hist, s_w_eq, s_w_gt, s_prefix, s_mask, s_k_rem, s_done);
    q38_qsa::pdl_trigger();
}

extern "C" __global__ __launch_bounds__(128, 2) void q38_qsa_attn_split_i8_multislot_1713(
    const float* q_rot_batch,                  // [M, 24, 256]
    const int32_t* __restrict__ active_slots,  // [M]
    const uint64_t* __restrict__ slot_pos_ptrs,// [16]
    const uint64_t* __restrict__ layer_qsa_ptrs, // [16 * 6]
    const int32_t* sel_blocks_batch,           // [M, 512]
    int32_t kv_is_int8,
    float* part_m_out,                         // [M, 24, 66]
    float* part_l_out,                         // [M, 24, 66]
    float* part_o_out) {                       // [M, 24, 66, 256]
    const int kvh = blockIdx.x;
    const int r = blockIdx.y / q38_qsa::kQsaAttnSplits;
    const int split = blockIdx.y - r * q38_qsa::kQsaAttnSplits;

    q38_qsa::pdl_wait();
    const int slot = active_slots[r];
    const int pos = *reinterpret_cast<const int32_t*>(slot_pos_ptrs[slot]);
    const uint64_t* const p =
        layer_qsa_ptrs + static_cast<size_t>(slot) * static_cast<size_t>(leansonic::verified::kQ38QsaPtrTableStride1713);
    const int n = pos + 1;
    const int n_blocks = n >> 2;
    const int n_sel = (n_blocks < 512) ? n_blocks : 512;
    const int sel_toks4 = n_sel << 2;
    const int total_toks = sel_toks4 + (n & 3);
    const int raw_per_split = (total_toks + q38_qsa::kQsaAttnSplits - 1) / q38_qsa::kQsaAttnSplits;
    const int per_split = (raw_per_split < 32) ? 32 : raw_per_split;
    const int idx_begin = split * per_split;
    const int idx_end = (idx_begin + per_split < total_toks) ? (idx_begin + per_split) : total_toks;
    const size_t part_base = static_cast<size_t>(r) * (24u * static_cast<size_t>(q38_qsa::kQsaAttnSplits));

    q38_qsa::sparse_tc_gqa_core<true>(
        q_rot_batch + (static_cast<size_t>(r) * 24u + static_cast<size_t>(kvh) * 12u) * 256u,
        nullptr,
        reinterpret_cast<const uint2*>(p[0]),
        reinterpret_cast<const uint32_t*>(p[1]),
        reinterpret_cast<const uint2*>(p[2]),
        reinterpret_cast<const uint32_t*>(p[3]),
        sel_blocks_batch + static_cast<size_t>(r) * 512u,
        n_blocks,
        sel_toks4,
        idx_begin,
        idx_end,
        kvh,
        split,
        kv_is_int8,
        part_m_out + part_base,
        part_l_out + part_base,
        part_o_out + part_base * 256u,
        nullptr);
    q38_qsa::pdl_trigger();
}
