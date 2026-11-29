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
#endif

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
using leansonic::qwen38::warp_sum;

__device__ __forceinline__ void warp_minmax(float v, float* out_min, float* out_max) {
    float mn = v;
    float mx = v;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, mask));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    }
    *out_min = mn;
    *out_max = mx;
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Order-preserving float -> uint32_t bijection (flushing -0.0f to +0.0f).
__device__ __forceinline__ uint32_t float_to_ord_u32(float f) {
    float clean = (f == 0.0f) ? 0.0f : f;
    uint32_t u = __float_as_uint(clean);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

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

// Shared core for 4-pass 8-bit Radix Top-512 Compact Block Selector (`Block 256`).
// Uses hardware `__match_any_sync` warp-aggregated histogram updates (`32x` fewer SMEM atomics)
// and produces strictly ascending `out_sel_blocks[0 .. min(n_blocks, 512) - 1]` with
// exact smallest-index tie-breaking (`0-ULP` match to greedy 512-pass selector).
__device__ __forceinline__ void select_top512_radix_cta(
    const float* scores,
    int n_blocks,
    int32_t* out_sel_blocks,
    uint32_t (&hist)[256],
    int (&s_w_eq)[8],
    int (&s_w_gt)[8],
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (n_blocks <= 512) {
        for (int i = tid; i < n_blocks; i += 256) {
            out_sel_blocks[i] = i;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = 512;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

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
            for (int bin = 255; bin >= 0; --bin) {
                int c = static_cast<int>(hist[bin]);
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(bin);
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_mask = msk | (0xFFu << shift);
            s_k_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thr_u = s_prefix;
    const int k_rem = s_k_rem;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    int out_cursor = 0;
    int eq_consumed = 0;
    for (int base = 0; base < n_blocks; base += 256) {
        const int i = base + tid;
        uint32_t u = (i < n_blocks) ? float_to_ord_u32(scores[i]) : 0u;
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
    __shared__ uint32_t smem_q[16][132];        // [16, 128] f16x2 (`8,448 B`)
    __shared__ union {
        uint32_t k[32][132];                    // [32, 128] f16x2 (`16,896 B`)
        uint32_t vt[256][17];                   // [256, 16] f16x2 (`17,408 B`)
    } smem_kv;
    __shared__ uint32_t smem_p[16][36];         // [16, 32] f16x2 (`2,304 B`)
    __shared__ float smem_w_max[4][16];         // `256 B`
    __shared__ float smem_w_sum[4][16];         // `256 B`
    __shared__ float smem_m_old[16];
    __shared__ float smem_m_new[16];
    __shared__ float smem_alpha[16];
    __shared__ float smem_l_row[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if constexpr (WriteSplit) {
        if (idx_begin >= idx_end) {
            if (tid < 12) {
                const int h = kvh * 12 + tid;
                part_m_out[h * 16 + split] = -1e30f;
                part_l_out[h * 16 + split] = 0.0f;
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

    for (int tile_base = idx_begin; tile_base < idx_end; tile_base += 64) {
        const int valid_cols = ((idx_end - tile_base) < 64) ? (idx_end - tile_base) : 64;

        float s_lo[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        float s_hi[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

        // --- QK^T Half 0 (`cols 0..31`) ---
        for (int i = tid; i < 32 * 32; i += 128) {
            const int r_kv = i >> 5;
            const int l_kv = i & 31;
            const int idx = tile_base + r_kv;
            uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
            if (idx < idx_end) {
                const int j = (idx < sel_toks4)
                    ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                    : ((n_blocks << 2) + (idx - sel_toks4));
                const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                if (kv_is_int8) {
                    uint2 kp = k_codes_or_fp16[head_slot * 32u + static_cast<size_t>(l_kv)];
                    uint32_t sm_bits = k_sm_u32[head_slot * 8u + static_cast<size_t>(l_kv >> 2)];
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
                } else {
                    const uint4* k_u128 = reinterpret_cast<const uint4*>(k_codes_or_fp16);
                    uint4 kp = k_u128[head_slot * 32u + static_cast<size_t>(l_kv)];
                    p0 = kp.x;
                    p1 = kp.y;
                    p2 = kp.z;
                    p3 = kp.w;
                }
            }
            const int dp4 = l_kv * 4;
            smem_kv.k[r_kv][dp4 + 0] = p0;
            smem_kv.k[r_kv][dp4 + 1] = p1;
            smem_kv.k[r_kv][dp4 + 2] = p2;
            smem_kv.k[r_kv][dp4 + 3] = p3;
        }
        __syncthreads();

        {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = warp_id * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int k0 = ks * 8 + kp_off;
                uint32_t a_frag[4] = {
                    smem_q[ar][k0], smem_q[ar + 8][k0],
                    smem_q[ar][k0 + 4], smem_q[ar + 8][k0 + 4]
                };
                mma_m16n8k16_f16(acc0, a_frag, smem_kv.k[br][k0], smem_kv.k[br][k0 + 4]);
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
            for (int i = tid; i < 32 * 32; i += 128) {
                const int r_kv = i >> 5;
                const int l_kv = i & 31;
                const int idx = tile_base + 32 + r_kv;
                uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                if (idx < idx_end) {
                    const int j = (idx < sel_toks4)
                        ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                        : ((n_blocks << 2) + (idx - sel_toks4));
                    const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                    if (kv_is_int8) {
                        uint2 kp = k_codes_or_fp16[head_slot * 32u + static_cast<size_t>(l_kv)];
                        uint32_t sm_bits = k_sm_u32[head_slot * 8u + static_cast<size_t>(l_kv >> 2)];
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
                    } else {
                        const uint4* k_u128 = reinterpret_cast<const uint4*>(k_codes_or_fp16);
                        uint4 kp = k_u128[head_slot * 32u + static_cast<size_t>(l_kv)];
                        p0 = kp.x;
                        p1 = kp.y;
                        p2 = kp.z;
                        p3 = kp.w;
                    }
                }
                const int dp4 = l_kv * 4;
                smem_kv.k[r_kv][dp4 + 0] = p0;
                smem_kv.k[r_kv][dp4 + 1] = p1;
                smem_kv.k[r_kv][dp4 + 2] = p2;
                smem_kv.k[r_kv][dp4 + 3] = p3;
            }
            __syncthreads();

            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = warp_id * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int k0 = ks * 8 + kp_off;
                uint32_t a_frag[4] = {
                    smem_q[ar][k0], smem_q[ar + 8][k0],
                    smem_q[ar][k0 + 4], smem_q[ar + 8][k0 + 4]
                };
                mma_m16n8k16_f16(acc1, a_frag, smem_kv.k[br][k0], smem_kv.k[br][k0 + 4]);
            }
            const int c1 = 32 + warp_id * 8 + kp_off * 2;
            s_hi[0] = (c1 < valid_cols) ? acc1[0] : -1e30f;
            s_hi[1] = (c1 + 1 < valid_cols) ? acc1[1] : -1e30f;
            s_hi[2] = (c1 < valid_cols) ? acc1[2] : -1e30f;
            s_hi[3] = (c1 + 1 < valid_cols) ? acc1[3] : -1e30f;
            __syncthreads();
        }

        // --- Online Softmax + Immediate `s_lo`/`s_hi` Reuse ---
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

        if (tid < 16) {
            float mo = smem_m_old[tid];
            float tile_m = fmaxf(
                fmaxf(smem_w_max[0][tid], smem_w_max[1][tid]),
                fmaxf(smem_w_max[2][tid], smem_w_max[3][tid]));
            float mn = fmaxf(mo, tile_m);
            float al = (smem_l_row[tid] == 0.0f) ? 0.0f : ptx_exp(mo - mn);
            smem_m_new[tid] = mn;
            smem_alpha[tid] = al;
        }
        __syncthreads();

        const float mn0 = smem_m_new[ar];
        const float mn1 = smem_m_new[ar + 8];
        const float al0 = smem_alpha[ar];
        const float al1 = smem_alpha[ar + 8];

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
        __syncthreads();

        if (tid < 16) {
            float tile_s = (smem_w_sum[0][tid] + smem_w_sum[1][tid])
                         + (smem_w_sum[2][tid] + smem_w_sum[3][tid]);
            smem_l_row[tid] = smem_l_row[tid] * smem_alpha[tid] + tile_s;
            smem_m_old[tid] = smem_m_new[tid];
        }

        // --- PV Half 0 (`cols 0..31`) ---
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = tid >> 3;
            const int l_kv = ((tid & 7) << 2) + sub;
            const int d_base = l_kv * 8;
            float v0[8] = {0,0,0,0,0,0,0,0};
            float v1[8] = {0,0,0,0,0,0,0,0};

            #pragma unroll
            for (int pair_k = 0; pair_k < 2; ++pair_k) {
                const int idx = tile_base + tp * 2 + pair_k;
                if (idx < idx_end) {
                    const int j = (idx < sel_toks4)
                        ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                        : ((n_blocks << 2) + (idx - sel_toks4));
                    const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                    float (&vdst)[8] = (pair_k == 0) ? v0 : v1;
                    if (kv_is_int8) {
                        uint2 vp = v_codes_or_fp16[head_slot * 32u + static_cast<size_t>(l_kv)];
                        uint32_t sm_bits = v_sm_u32[head_slot * 8u + static_cast<size_t>(l_kv >> 2)];
                        float vs = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits & 0xFFFFu));
                        float vm = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits >> 16));
                        vdst[0] = fmaf(static_cast<float>(vp.x & 0xFFu), vs, vm);
                        vdst[1] = fmaf(static_cast<float>((vp.x >> 8) & 0xFFu), vs, vm);
                        vdst[2] = fmaf(static_cast<float>((vp.x >> 16) & 0xFFu), vs, vm);
                        vdst[3] = fmaf(static_cast<float>(vp.x >> 24), vs, vm);
                        vdst[4] = fmaf(static_cast<float>(vp.y & 0xFFu), vs, vm);
                        vdst[5] = fmaf(static_cast<float>((vp.y >> 8) & 0xFFu), vs, vm);
                        vdst[6] = fmaf(static_cast<float>((vp.y >> 16) & 0xFFu), vs, vm);
                        vdst[7] = fmaf(static_cast<float>(vp.y >> 24), vs, vm);
                    } else {
                        const uint4* v_u128 = reinterpret_cast<const uint4*>(v_codes_or_fp16);
                        uint4 vp = v_u128[head_slot * 32u + static_cast<size_t>(l_kv)];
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
            }
            #pragma unroll
            for (int dd = 0; dd < 8; ++dd) {
                smem_kv.vt[d_base + dd][tp] = pack_f16x2(v0[dd], v1[dd]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 8 + kp_off;
            uint32_t p_frag[4] = {
                smem_p[ar][k0], smem_p[ar + 8][k0],
                smem_p[ar][k0 + 4], smem_p[ar + 8][k0 + 4]
            };
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d_col = warp_id * 64 + nt * 8 + ar;
                mma_m16n8k16_f16(
                    o_acc[nt], p_frag, smem_kv.vt[d_col][k0], smem_kv.vt[d_col][k0 + 4]);
            }
        }
        __syncthreads();

        // --- PV Half 1 (`cols 32..63`) ---
        if (valid_cols > 32) {
            for (int sub = 0; sub < 4; ++sub) {
                const int tp = tid >> 3;
                const int l_kv = ((tid & 7) << 2) + sub;
                const int d_base = l_kv * 8;
                float v0[8] = {0,0,0,0,0,0,0,0};
                float v1[8] = {0,0,0,0,0,0,0,0};

                #pragma unroll
                for (int pair_k = 0; pair_k < 2; ++pair_k) {
                    const int idx = tile_base + 32 + tp * 2 + pair_k;
                    if (idx < idx_end) {
                        const int j = (idx < sel_toks4)
                            ? ((sel_blocks[idx >> 2] << 2) | (idx & 3))
                            : ((n_blocks << 2) + (idx - sel_toks4));
                        const size_t head_slot = static_cast<size_t>(j) * 2u + static_cast<size_t>(kvh);
                        float (&vdst)[8] = (pair_k == 0) ? v0 : v1;
                        if (kv_is_int8) {
                            uint2 vp = v_codes_or_fp16[head_slot * 32u + static_cast<size_t>(l_kv)];
                            uint32_t sm_bits = v_sm_u32[head_slot * 8u + static_cast<size_t>(l_kv >> 2)];
                            float vs = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits & 0xFFFFu));
                            float vm = fp16_bits_to_f32(static_cast<uint16_t>(sm_bits >> 16));
                            vdst[0] = fmaf(static_cast<float>(vp.x & 0xFFu), vs, vm);
                            vdst[1] = fmaf(static_cast<float>((vp.x >> 8) & 0xFFu), vs, vm);
                            vdst[2] = fmaf(static_cast<float>((vp.x >> 16) & 0xFFu), vs, vm);
                            vdst[3] = fmaf(static_cast<float>(vp.x >> 24), vs, vm);
                            vdst[4] = fmaf(static_cast<float>(vp.y & 0xFFu), vs, vm);
                            vdst[5] = fmaf(static_cast<float>((vp.y >> 8) & 0xFFu), vs, vm);
                            vdst[6] = fmaf(static_cast<float>((vp.y >> 16) & 0xFFu), vs, vm);
                            vdst[7] = fmaf(static_cast<float>(vp.y >> 24), vs, vm);
                        } else {
                            const uint4* v_u128 = reinterpret_cast<const uint4*>(v_codes_or_fp16);
                            uint4 vp = v_u128[head_slot * 32u + static_cast<size_t>(l_kv)];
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
                }
                #pragma unroll
                for (int dd = 0; dd < 8; ++dd) {
                    smem_kv.vt[d_base + dd][tp] = pack_f16x2(v0[dd], v1[dd]);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = 16 + ks * 8 + kp_off;
                const int kv0 = ks * 8 + kp_off;
                uint32_t p_frag[4] = {
                    smem_p[ar][k0], smem_p[ar + 8][k0],
                    smem_p[ar][k0 + 4], smem_p[ar + 8][k0 + 4]
                };
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_col = warp_id * 64 + nt * 8 + ar;
                    mma_m16n8k16_f16(
                        o_acc[nt], p_frag, smem_kv.vt[d_col][kv0], smem_kv.vt[d_col][kv0 + 4]);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (WriteSplit) {
        if (tid < 12) {
            const int h = kvh * 12 + tid;
            part_m_out[h * 16 + split] = smem_m_old[tid];
            part_l_out[h * 16 + split] = smem_l_row[tid];
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = warp_id * 64 + nt * 8 + kp_off * 2;
            if (ar < 12) {
                const size_t base0 = static_cast<size_t>((kvh * 12 + ar) * 16 + split) * 256u + d0;
                *reinterpret_cast<float2*>(part_o_out + base0) = make_float2(o_acc[nt][0], o_acc[nt][1]);
            }
            if (ar + 8 < 12) {
                const size_t base1 = static_cast<size_t>((kvh * 12 + ar + 8) * 16 + split) * 256u + d0;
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
            q38_qsa::ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[f_idx], &s, &c);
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
            q38_qsa::ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q38_qsa::quantize_store_kv_head_i8(
            out_k, tid, warp_id, lane,
            k_codes_u32 + head_slot * 64u,
            k_sm_u32 + head_slot * 8u);
    } else if (blk < 30) {
        if (tid < 128) {
            const int ih = blk - 26;
            float qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = q38_qsa::warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
            __syncthreads();
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
            __syncthreads();

            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                q38_qsa::ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[f_idx], &s, &c);
                out_q = (tid < 32)
                    ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                    : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
            }
            idx_q_out[ih * 128 + tid] = out_q;
        }
    } else {
        if (tid < 128) {
            float rk = qsa_proj[13824 + tid];
            idx_raw_k_cache[static_cast<size_t>(pos) * 128u + tid] = rk;
            if ((pos & 3) == 3) {
                const int b_idx = pos >> 2;
                const int g_start = pos - 3;
                float pooled = 0.25f * (
                    idx_raw_k_cache[static_cast<size_t>(g_start) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 1) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 2) * 128u + tid] +
                    rk);
                float sq = q38_qsa::warp_sum(pooled * pooled);
                if (lane == 0) smem_red[warp_id] = sq;
                __syncthreads();
                float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
                float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
                smem_vec[tid] = pooled * inv * idx_k_norm_w[tid];
                __syncthreads();

                float out_bk = smem_vec[tid];
                if (tid < 64) {
                    int f_idx = tid & 31;
                    float s, c;
                    q38_qsa::ptx_sincos_reduced(static_cast<float>(g_start) * inv_freq32[f_idx], &s, &c);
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

// 2. Fixed-Grid `(64, 1)` CUDA-Graph-Safe Persistent QSA Block Scorer (`Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_score_blocks_graph(
    const float4* idx_q4,                       // [4, 32]
    const float4* block_k4_cache,               // [max_blocks, 32]
    const int32_t* pos_ptr,
    float* block_scores) {                      // [max_blocks]
    __shared__ float4 smem_q4[4][33];

    q38_qsa::pdl_wait();
    const int n_blocks = (*pos_ptr + 1) >> 2;
    if (n_blocks > 512) {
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

// 3. Fixed-Grid `(1, 1)` CUDA-Graph-Safe 4-Pass Radix Top-512 Compact Selector (`Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_select_top512_compact(
    const float* scores,                        // [max_blocks]
    const int32_t* pos_ptr,
    int32_t* out_sel_blocks) {                  // [512]
    __shared__ uint32_t hist[256];
    __shared__ int s_w_eq[8];
    __shared__ int s_w_gt[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_k_rem;

    q38_qsa::pdl_wait();
    const int n_blocks = (*pos_ptr + 1) >> 2;
    q38_qsa::select_top512_radix_cta(
        scores, n_blocks, out_sel_blocks,
        hist, s_w_eq, s_w_gt, s_prefix, s_mask, s_k_rem);
    q38_qsa::pdl_trigger();
}

// 4. `12:1` GQA-Shared Tensor Core `16`-Split-KV Decode (`Grid (2, 16)`, `Block 128`)
// Each CTA processes all `12` GQA query heads sharing `kvh = blockIdx.x` over `1/16`th
// of the attended sparse KV tokens (`<= 129` tokens/CTA), reading K/V ONCE (`12x` less KV traffic!).
extern "C" __global__ __launch_bounds__(128, 2) void q38_qsa_attn_split_i8(
    const float* q_rot,                         // [24, 256]
    const uint2* k_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* k_sm_u32,                   // [max_ctx, 2, 8]
    const uint2* v_codes_or_fp16,               // i8: [max_ctx, 2, 32] uint2 | fp16: [max_ctx, 2, 32] uint4
    const uint32_t* v_sm_u32,                   // [max_ctx, 2, 8]
    const int32_t* sel_blocks,                  // [512]
    const int32_t* pos_ptr,
    int32_t kv_is_int8,
    float* part_m_out,                          // [24, 16]
    float* part_l_out,                          // [24, 16]
    float* part_o_out) {                        // [24, 16, 256]
    const int kvh = blockIdx.x;                 // 0..1
    const int split = blockIdx.y;               // 0..15

    q38_qsa::pdl_wait();
    const int pos = *pos_ptr;
    const int n = pos + 1;
    const int n_blocks = n >> 2;
    const int n_sel = (n_blocks < 512) ? n_blocks : 512;
    const int sel_toks4 = n_sel << 2;
    const int total_toks = sel_toks4 + (n & 3);
    const int per_split = (total_toks + 15) >> 4;
    const int idx_begin = split * per_split;
    const int idx_end = (idx_begin + per_split < total_toks) ? (idx_begin + per_split) : total_toks;

    q38_qsa::sparse_tc_gqa_core<true>(
        q_rot + static_cast<size_t>(kvh) * 12u * 256u,
        nullptr,
        k_codes_or_fp16,
        k_sm_u32,
        v_codes_or_fp16,
        v_sm_u32,
        sel_blocks,
        n_blocks,
        sel_toks4,
        idx_begin,
        idx_end,
        kvh,
        split,
        kv_is_int8,
        part_m_out,
        part_l_out,
        part_o_out,
        nullptr);
    q38_qsa::pdl_trigger();
}

// 5. `24`-CTA `16`-Way Split-KV Combine + Output Gate (`Grid (24, 1)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_attn_reduce(
    const float* part_m,                        // [24, 16]
    const float* part_l,                        // [24, 16]
    const float* part_o,                        // [24, 16, 256]
    const float* q_gate,                        // [24, 256]
    float* attn_out) {                          // [24, 256]
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    q38_qsa::pdl_wait();
    const int base = h * 16;
    float m_arr[16];
    float l_arr[16];
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        float ms = part_m[base + s];
        float ls = part_l[base + s];
        m_arr[s] = ms;
        l_arr[s] = ls;
        if (ls > 0.0f && ms > m_max) {
            m_max = ms;
        }
    }

    float denom = 0.0f;
    float sum_d = 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = q38_qsa::ptx_exp(m_arr[s] - m_max);
            denom += l_arr[s] * w;
            sum_d += part_o[(base + s) * 256 + d] * w;
        }
    }
    float g = q38_qsa::ptx_sigmoid(q_gate[h * 256 + d]);
    attn_out[h * 256 + d] = (sum_d * q38_qsa::ptx_rcp(fmaxf(denom, 1e-20f))) * g;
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
            q38_qsa::ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[f_idx], &s, &c);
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
            q38_qsa::ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q38_qsa::quantize_store_kv_head_i8(
            out_k, tid, warp_id, lane,
            k_codes_u32 + head_slot * 64u,
            k_sm_u32 + head_slot * 8u);
    } else if (blk < 30) {
        if (tid < 128) {
            const int ih = blk - 26;
            float qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = q38_qsa::warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
            __syncthreads();
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = q38_qsa::ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
            __syncthreads();

            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                q38_qsa::ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[f_idx], &s, &c);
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
    const int blk_base = blockIdx.x * 32;

    q38_qsa::pdl_wait();
    const int pos0 = *pos0_ptr;
    const int max_q_pos = pos0 + ((q_base + 3 < batch_rows) ? (q_base + 3) : (batch_rows - 1));
    const int max_n_blocks = (max_q_pos + 1) >> 2;
    if (max_n_blocks <= 512 || blk_base >= max_n_blocks) {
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
    const int ar = lane >> 2;
    const int br = warp_id * 8 + (lane >> 2);
    const int kp_off = lane & 3;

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
    q38_qsa::pdl_trigger();
}

// 8. Batched 4-Pass Radix Top-512 Compact Selector (`Grid (1, B)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_qsa_select_top512_compact_batch(
    const float* scores_batch,                  // [B, mask_stride]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    int32_t* sel_blocks_batch) {                // [B, 512]
    __shared__ uint32_t hist[256];
    __shared__ int s_w_eq[8];
    __shared__ int s_w_gt[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_k_rem;

    const int b_tok = blockIdx.y;
    q38_qsa::pdl_wait();
    const int n_blocks = (*pos0_ptr + b_tok + 1) >> 2;
    q38_qsa::select_top512_radix_cta(
        scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride),
        n_blocks,
        sel_blocks_batch + static_cast<size_t>(b_tok) * 512u,
        hist, s_w_eq, s_w_gt, s_prefix, s_mask, s_k_rem);
    q38_qsa::pdl_trigger();
}

// 9. Batched `12:1` GQA FP16 Tensor Core `m16n8k16` Sparse FlashAttention (`Grid (2, B)`, `Block 128`)
extern "C" __global__ __launch_bounds__(128, 2) void q38_qsa_attn_sparse_tc_i8(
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
