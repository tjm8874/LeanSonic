#pragma once
// LeanSonic Unified Opt-In Bounded-KV Multiplicity-Weighted Cosine Merge Suite (`#871`, `#1527`)
// ==============================================================================================
// Shared across `Qwen4-35B-A3B` (`LS_BKV_ENABLE_QWEN4`) and `Inkling-2-Mini` (`LS_BKV_ENABLE_INKLING2`).
// Strictly opt-in (`--bounded-kv merge`): default `--bounded-kv off` bypasses all kernels (`0-ULP`).

#include "warp_pdl.cuh"
#include "rope_dekker.cuh"

#ifdef LS_BKV_ENABLE_QWEN4
// ============================================================================
// 09. Opt-In Fixed-Frame (S+M+W+H) Multiplicity-Weighted Cosine KV Merging
//     (log(w_j) Logit Bias + Rotary-Only ReAttention) for Qwen4-35B-A3B (#871)
// ============================================================================
// Strictly opt-in (`--bounded-kv merge`): default `--bounded-kv off` bypasses
// all kernels in this header completely (`0-ULP` untouched, zero overhead).
//
// Gate 2 static SASS guarantees:
//   - `STACK: 0`, `LOCAL: 0`
//   - Zero `CALL.REL.NOINC` (inline PTX `lg2.approx.ftz.f32`, `ptx_rsqrt_nr`, `ptx_sincos_rope`)
//   - Zero scalar 8-bit `LDG.E.[U/S]8` (all INT8/NVFP4 loads use 32/64/128-bit words)

namespace {

__device__ __forceinline__ float q4_ptx_ln(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * 0.6931471805599453f;
}

// Load 1 FP32 element `d` (0..255) from Qwen4 QSA KV cache at `(slot, hkv)` across FP16/INT8/NVFP4.
// Uses 32-bit word loads for INT8 & NVFP4 so SASS emits zero scalar 8-bit loads.
__device__ __forceinline__ float q4_bkv_load_elem(
    const void* __restrict__ cache,
    const uint16_t* __restrict__ scales,
    int slot,
    int hkv,
    int d,
    int kv_mode) {
    const size_t hs = static_cast<size_t>(slot) * kQ4QsaNKV + hkv;
    if (kv_mode == 0) {
        return f16_to_f32(reinterpret_cast<const uint16_t*>(cache)[hs * 256u + d]);
    } else if (kv_mode == 2) {
        uint32_t word;
        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(cache) + (hs * 32u + (d >> 3));
        asm("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(wptr));
        const uint32_t nib = (word >> ((d & 7) * 4)) & 0xFu;
        const float s = f16_to_f32(scales[hs * 8u + (d >> 5)]);
        const uint32_t lo_word = (nib & 4u)
            ? leansonic::verified::kE2M1LutPosHi
            : leansonic::verified::kE2M1LutPosLo;
        const uint32_t doubled = (lo_word >> ((nib & 3u) * 8u)) & 0xFFu;
        const float mag = static_cast<float>(doubled) * ((nib & 8u) ? -0.5f : 0.5f);
        return mag * s;
    } else {
        uint32_t word;
        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(cache) + (hs * 64u + (d >> 2));
        asm("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(wptr));
        const int8_t q = static_cast<int8_t>((word >> ((d & 3) * 8)) & 0xFFu);
        return static_cast<float>(q) * f16_to_f32(scales[hs]);
    }
}

// Store 256-dim `(k_val, v_val)` across threads `d = threadIdx.x` (0..255) into Qwen4 QSA KV cache.
__device__ __forceinline__ void q4_bkv_store_vec(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    uint16_t* __restrict__ k_scales,
    uint16_t* __restrict__ v_scales,
    int slot,
    int hkv,
    int d,
    int kv_mode,
    float k_val,
    float v_val,
    float* __restrict__ skm,
    float* __restrict__ svm) {
    const size_t hs = static_cast<size_t>(slot) * kQ4QsaNKV + hkv;
    const size_t dst_off = hs * 256u + d;
    if (kv_mode == 0) {
        reinterpret_cast<uint16_t*>(k_cache)[dst_off] = f32_to_f16(k_val);
        reinterpret_cast<uint16_t*>(v_cache)[dst_off] = f32_to_f16(v_val);
    } else if (kv_mode == 2) {
        const int lane = d & 31;
        const int grp = d >> 5;
        const float kmax = fmaxf(warp_max(fabsf(k_val)), 1e-6f);
        const float vmax = fmaxf(warp_max(fabsf(v_val)), 1e-6f);
        const float ks = kmax * (1.0f / 6.0f);
        const float vs = vmax * (1.0f / 6.0f);
        const float inv_ks = 6.0f * ptx_rcp_nr(kmax);
        const float inv_vs = 6.0f * ptx_rcp_nr(vmax);
        if (lane == 0) {
            k_scales[hs * 8u + grp] = f32_to_f16(ks);
            v_scales[hs * 8u + grp] = f32_to_f16(vs);
        }
        const uint32_t kn0 = q4_f32_to_e2m1_nibble(k_val * inv_ks);
        const uint32_t vn0 = q4_f32_to_e2m1_nibble(v_val * inv_vs);
        const uint32_t kn1 = __shfl_down_sync(0xffffffffu, kn0, 1);
        const uint32_t kn2 = __shfl_down_sync(0xffffffffu, kn0, 2);
        const uint32_t kn3 = __shfl_down_sync(0xffffffffu, kn0, 3);
        const uint32_t kn4 = __shfl_down_sync(0xffffffffu, kn0, 4);
        const uint32_t kn5 = __shfl_down_sync(0xffffffffu, kn0, 5);
        const uint32_t kn6 = __shfl_down_sync(0xffffffffu, kn0, 6);
        const uint32_t kn7 = __shfl_down_sync(0xffffffffu, kn0, 7);
        const uint32_t vn1 = __shfl_down_sync(0xffffffffu, vn0, 1);
        const uint32_t vn2 = __shfl_down_sync(0xffffffffu, vn0, 2);
        const uint32_t vn3 = __shfl_down_sync(0xffffffffu, vn0, 3);
        const uint32_t vn4 = __shfl_down_sync(0xffffffffu, vn0, 4);
        const uint32_t vn5 = __shfl_down_sync(0xffffffffu, vn0, 5);
        const uint32_t vn6 = __shfl_down_sync(0xffffffffu, vn0, 6);
        const uint32_t vn7 = __shfl_down_sync(0xffffffffu, vn0, 7);
        if ((lane & 7) == 0) {
            reinterpret_cast<uint32_t*>(k_cache)[hs * 32u + (d >> 3)] =
                kn0 | (kn1 << 4) | (kn2 << 8) | (kn3 << 12) |
                (kn4 << 16) | (kn5 << 20) | (kn6 << 24) | (kn7 << 28);
            reinterpret_cast<uint32_t*>(v_cache)[hs * 32u + (d >> 3)] =
                vn0 | (vn1 << 4) | (vn2 << 8) | (vn3 << 12) |
                (vn4 << 16) | (vn5 << 20) | (vn6 << 24) | (vn7 << 28);
        }
    } else {
        const float km = warp_max(fabsf(k_val));
        const float vm = warp_max(fabsf(v_val));
        if ((d & 31) == 0) {
            skm[d >> 5] = km;
            svm[d >> 5] = vm;
        }
        __syncthreads();
        float kmax = 1e-6f, vmax = 1e-6f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kmax = fmaxf(kmax, skm[i]);
            vmax = fmaxf(vmax, svm[i]);
        }
        const float ks = kmax * (1.0f / 127.0f);
        const float vs = vmax * (1.0f / 127.0f);
        const float inv_ks = 127.0f * ptx_rcp_nr(kmax);
        const float inv_vs = 127.0f * ptx_rcp_nr(vmax);
        if (d == 0) {
            k_scales[hs] = f32_to_f16(ks);
            v_scales[hs] = f32_to_f16(vs);
        }
        const uint32_t kb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_val * inv_ks, -127.0f), 127.0f))));
        const uint32_t vb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v_val * inv_vs, -127.0f), 127.0f))));
        const uint32_t kb1 = __shfl_down_sync(0xffffffffu, kb0, 1);
        const uint32_t kb2 = __shfl_down_sync(0xffffffffu, kb0, 2);
        const uint32_t kb3 = __shfl_down_sync(0xffffffffu, kb0, 3);
        const uint32_t vb1 = __shfl_down_sync(0xffffffffu, vb0, 1);
        const uint32_t vb2 = __shfl_down_sync(0xffffffffu, vb0, 2);
        const uint32_t vb3 = __shfl_down_sync(0xffffffffu, vb0, 3);
        if ((d & 3) == 0) {
            reinterpret_cast<uint32_t*>(k_cache)[dst_off >> 2] =
                kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
            reinterpret_cast<uint32_t*>(v_cache)[dst_off >> 2] =
                vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
        }
    }
}

} // namespace

// 1. Dequantize M summary keys `[S .. S+M)` to FP32 unit vectors `[2, M, 256]` for warp-parallel cosine sweep.
// Grid: `(2, M)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bkv_prep_summary_fp32(
    const void* __restrict__ k_cache,
    const uint16_t* __restrict__ k_scales,
    float* __restrict__ out_sum_k_unit,   // [2, M, 256]
    int sinks,
    int summary_slots,
    int kv_mode) {
    q4_pdl_wait();
    const int hkv = blockIdx.x;
    const int j = blockIdx.y;
    const int d = threadIdx.x;
    if (j >= summary_slots) return;
    const float val = q4_bkv_load_elem(k_cache, k_scales, sinks + j, hkv, d, kv_mode);
    const float w2 = warp_sum(val * val);
    __shared__ float s_red[8];
    if ((d & 31) == 0) s_red[d >> 5] = w2;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += s_red[i];
    const float inv_n = (tot > 1e-24f) ? ptx_rsqrt_nr(tot) : 0.0f;
    out_sum_k_unit[(static_cast<size_t>(hkv) * summary_slots + j) * 256u + d] = val * inv_n;
}

// 2. Assign each evicted token `e in [0 .. H)` (physical slot `S + M + e`) to
//    `best_j = argmax_{j in 0..M} cos(k_e, k_{S+j})`.
//    1 warp per evicted token (`32 lanes * 8 dims = 256`, zero inner barriers, coalesced float4 loads).
// Grid: `(2, ceil(H / 8))`, Block: `256` (8 warps/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bkv_assign_cosine(
    const void* __restrict__ k_cache,
    const uint16_t* __restrict__ k_scales,
    const float* __restrict__ sum_k_unit, // [2, M, 256] unit-normalized summary keys
    int32_t* __restrict__ out_best_j,     // [2, H]
    int sinks,
    int summary_slots,
    int headroom,
    int kv_mode) {
    q4_pdl_wait();
    const int hkv = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = static_cast<int>(blockIdx.y) * 8 + warp;
    if (e >= headroom) return;

    const int src_slot = sinks + summary_slots + e;
    float ke[8];
    float n2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = q4_bkv_load_elem(k_cache, k_scales, src_slot, hkv, lane * 8 + i, kv_mode);
        ke[i] = v;
        n2 = fmaf(v, v, n2);
    }
    const float tot_n2 = warp_sum(n2);
    const float inv_ne = (tot_n2 > 1e-24f) ? ptx_rsqrt_nr(tot_n2) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ke[i] *= inv_ne;
    }

    const float4* sum_base = reinterpret_cast<const float4*>(
        sum_k_unit + static_cast<size_t>(hkv) * summary_slots * 256u);
    float best_cos = -__int_as_float(0x7f800000);
    int best_j = 0;

    for (int j = 0; j < summary_slots; ++j) {
        const size_t off4 = static_cast<size_t>(j) * 64u + lane * 2;
        const float4 s0 = __ldg(&sum_base[off4]);
        const float4 s1 = __ldg(&sum_base[off4 + 1]);
        float dot = 0.0f;
        dot = fmaf(ke[0], s0.x, dot);
        dot = fmaf(ke[1], s0.y, dot);
        dot = fmaf(ke[2], s0.z, dot);
        dot = fmaf(ke[3], s0.w, dot);
        dot = fmaf(ke[4], s1.x, dot);
        dot = fmaf(ke[5], s1.y, dot);
        dot = fmaf(ke[6], s1.z, dot);
        dot = fmaf(ke[7], s1.w, dot);
        const float cos_val = warp_sum(dot);
        if (cos_val > best_cos) {
            best_cos = cos_val;
            best_j = j;
        }
    }
    if (lane == 0) {
        out_best_j[static_cast<size_t>(hkv) * headroom + e] = best_j;
    }
}

// 3. Deterministic multiplicity-weighted merge into summary slots `[S .. S+M)` and update `slot_bias = ln(w_j)`.
// Grid: `(2, M)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bkv_apply_merge(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    uint16_t* __restrict__ k_scales,
    uint16_t* __restrict__ v_scales,
    float* __restrict__ slot_weight,      // [cap, 2]
    float* __restrict__ slot_bias,        // [cap, 2]
    const int32_t* __restrict__ best_j,   // [2, H]
    int sinks,
    int summary_slots,
    int headroom,
    int kv_mode) {
    q4_pdl_wait();
    const int hkv = blockIdx.x;
    const int j = blockIdx.y;
    const int d = threadIdx.x;
    if (j >= summary_slots) return;

    const int32_t* bj_row = best_j + static_cast<size_t>(hkv) * headroom;
    int count = 0;
    float ks_add = 0.0f;
    float vs_add = 0.0f;
    for (int e = 0; e < headroom; ++e) {
        if (__ldg(&bj_row[e]) == j) {
            const int src = sinks + summary_slots + e;
            ks_add += q4_bkv_load_elem(k_cache, k_scales, src, hkv, d, kv_mode);
            vs_add += q4_bkv_load_elem(v_cache, v_scales, src, hkv, d, kv_mode);
            ++count;
        }
    }
    if (count == 0) return;

    const int dst_slot = sinks + j;
    const size_t meta_idx = static_cast<size_t>(dst_slot) * kQ4QsaNKV + hkv;
    const float w_old = slot_weight[meta_idx];
    const float w_new = w_old + static_cast<float>(count);
    const float inv_w = ptx_rcp_nr(w_new);

    const float k_old = q4_bkv_load_elem(k_cache, k_scales, dst_slot, hkv, d, kv_mode);
    const float v_old = q4_bkv_load_elem(v_cache, v_scales, dst_slot, hkv, d, kv_mode);
    const float k_new = fmaf(w_old, k_old, ks_add) * inv_w;
    const float v_new = fmaf(w_old, v_old, vs_add) * inv_w;

    __shared__ float skm[8], svm[8];
    q4_bkv_store_vec(k_cache, v_cache, k_scales, v_scales, dst_slot, hkv, d, kv_mode, k_new, v_new, skm, svm);
    if (d == 0) {
        slot_weight[meta_idx] = w_new;
        slot_bias[meta_idx] = q4_ptx_ln(w_new);
    }
}

// 4A. Stage shifted recent window `[S+M+H .. S+M+W+H)` with Rotary-Only ReAttention (`-H` on `d < 64`,
//     NoPE `d >= 64` strictly untouched) into scratch `[2, W, 2, 256]`.
//     Staging makes compaction 100% overlap-safe for ANY `(W, H)` geometry!
// Grid: `(2, W)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bkv_shift_stage(
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const float* __restrict__ inv_freq32,
    float* __restrict__ stage_k,          // [2, W, 256]
    float* __restrict__ stage_v,          // [2, W, 256]
    int sinks,
    int summary_slots,
    int recent_window,
    int headroom,
    int kv_mode) {
    q4_pdl_wait();
    const int hkv = blockIdx.x;
    const int i = blockIdx.y;
    const int d = threadIdx.x;
    if (i >= recent_window) return;

    const int src_slot = sinks + summary_slots + headroom + i;
    const float kv = q4_bkv_load_elem(k_cache, k_scales, src_slot, hkv, d, kv_mode);
    const float vv = q4_bkv_load_elem(v_cache, v_scales, src_slot, hkv, d, kv_mode);

    __shared__ float s_k_rope[kQ4RopeD];
    if (d < kQ4RopeD) {
        s_k_rope[d] = kv;
    }
    __syncthreads();

    float k_out = kv; // NoPE dims [64..256): strictly unchanged!
    if (d < kQ4RopeD) {
        const int pair = d & 31;
        float s, c;
        ptx_sincos_rope(-headroom, __ldg(&inv_freq32[pair]), &s, &c);
        const float x0 = s_k_rope[pair];
        const float x1 = s_k_rope[pair + 32];
        k_out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    const size_t out_off = (static_cast<size_t>(hkv) * recent_window + i) * 256u + d;
    stage_k[out_off] = k_out;
    stage_v[out_off] = vv;
}

// 4B. Commit staged shifted recent window into `[S+M .. S+M+W)` and reset `slot_weight = 1, slot_bias = 0`.
// Grid: `(2, W)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bkv_shift_commit(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    uint16_t* __restrict__ k_scales,
    uint16_t* __restrict__ v_scales,
    float* __restrict__ slot_weight,
    float* __restrict__ slot_bias,
    const float* __restrict__ stage_k,
    const float* __restrict__ stage_v,
    int sinks,
    int summary_slots,
    int recent_window,
    int kv_mode) {
    q4_pdl_wait();
    const int hkv = blockIdx.x;
    const int i = blockIdx.y;
    const int d = threadIdx.x;
    if (i >= recent_window) return;

    const size_t in_off = (static_cast<size_t>(hkv) * recent_window + i) * 256u + d;
    const float k_val = stage_k[in_off];
    const float v_val = stage_v[in_off];
    const int dst_slot = sinks + summary_slots + i;
    __shared__ float skm[8], svm[8];
    q4_bkv_store_vec(k_cache, v_cache, k_scales, v_scales, dst_slot, hkv, d, kv_mode, k_val, v_val, skm, svm);
    if (d == 0) {
        const size_t meta_idx = static_cast<size_t>(dst_slot) * kQ4QsaNKV + hkv;
        slot_weight[meta_idx] = 1.0f;
        slot_bias[meta_idx] = 0.0f;
    }
}

// 5. Opt-in Decode QSA Attention with per-slot `log(w_j)` logit bias (`--bounded-kv merge`).
//    Instantiates `q4_qsa_attn_decode_body<false, true>`, leaving `q4_qsa_attn_decode` 100% untouched.
// Grid: `(2, n_splits, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_decode_bias(
    const float* q_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* step_meta,
    int kv_int8,
    const float* __restrict__ slot_bias) {
    q4_pdl_wait();
    const size_t bt = blockIdx.z;
    const int base_pos = step_meta[1];
    const int rope_pos = step_meta[bt * 2 + 1];
    const int phys_pos = base_pos + static_cast<int>(bt);
    const int skip_d = phys_pos - rope_pos;
    const int fork_pos = phys_pos;
    q4_qsa_attn_decode_body<false, true>(
        q_4096 + bt * 4096u,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        split_out + bt * static_cast<size_t>(gridDim.y) * 4096u,
        split_ml + bt * static_cast<size_t>(gridDim.y) * 32u,
        rope_pos + 1,
        skip_d,
        fork_pos,
        kv_int8,
        nullptr,
        -1,
        0u,
        0u,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        slot_bias);
}

// 6. Opt-in Prefill Causal QSA Attention with per-slot `log(w_j)` logit bias (`--bounded-kv merge`).
//    Attends over bounded `[0 .. start_pos + qt]` (<= 2,112 slots) with exact online softmax + Q-gate.
// Grid: `(2, B)`, Block: `256` (8 warps = 8 Q-heads per KV head, 32 lanes * 8 dims = 256).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_qsa_flash_attn_bias(
    const float* __restrict__ q_rot,       // [B, 4096]
    const float* __restrict__ q_gate,      // [B, 4096]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const float* __restrict__ slot_bias,   // [cap, 2]
    float* __restrict__ attn_out,          // [B, 4096]
    int start_pos,
    int b_len,
    int kv_mode) {
    q4_pdl_wait();
    const int hkv = blockIdx.x;
    const int qt = blockIdx.y;
    if (qt >= b_len) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + warp;
    const int seq_len = start_pos + qt + 1;

    float qv[8], acc[8];
    const float* q_ptr = q_rot + static_cast<size_t>(qt) * 4096u + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = q_ptr[lane * 8 + i];
        acc[i] = 0.0f;
    }

    float m = -__int_as_float(0x7f800000);
    float l = 0.0f;
    const float scale = 0.0625f;

    if (kv_mode == 0) {
        for (int t = 0; t < seq_len; ++t) {
            const size_t vec_idx = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 32u + lane;
            const uint4 ku4 = reinterpret_cast<const uint4*>(k_cache)[vec_idx];
            const uint4 vu4 = reinterpret_cast<const uint4*>(v_cache)[vec_idx];
            float dot = 0.0f;
            dot = fmaf(qv[0], f16_to_f32(ku4.x & 0xFFFFu), dot);
            dot = fmaf(qv[1], f16_to_f32(ku4.x >> 16),     dot);
            dot = fmaf(qv[2], f16_to_f32(ku4.y & 0xFFFFu), dot);
            dot = fmaf(qv[3], f16_to_f32(ku4.y >> 16),     dot);
            dot = fmaf(qv[4], f16_to_f32(ku4.z & 0xFFFFu), dot);
            dot = fmaf(qv[5], f16_to_f32(ku4.z >> 16),     dot);
            dot = fmaf(qv[6], f16_to_f32(ku4.w & 0xFFFFu), dot);
            dot = fmaf(qv[7], f16_to_f32(ku4.w >> 16),     dot);
            const float score = warp_sum(dot) * scale
                + __ldg(&slot_bias[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            const float m_new = fmaxf(m, score);
            const float exp_old = ptx_exp(m - m_new);
            const float exp_cur = ptx_exp(score - m_new);
            acc[0] = fmaf(acc[0], exp_old, exp_cur * f16_to_f32(vu4.x & 0xFFFFu));
            acc[1] = fmaf(acc[1], exp_old, exp_cur * f16_to_f32(vu4.x >> 16));
            acc[2] = fmaf(acc[2], exp_old, exp_cur * f16_to_f32(vu4.y & 0xFFFFu));
            acc[3] = fmaf(acc[3], exp_old, exp_cur * f16_to_f32(vu4.y >> 16));
            acc[4] = fmaf(acc[4], exp_old, exp_cur * f16_to_f32(vu4.z & 0xFFFFu));
            acc[5] = fmaf(acc[5], exp_old, exp_cur * f16_to_f32(vu4.z >> 16));
            acc[6] = fmaf(acc[6], exp_old, exp_cur * f16_to_f32(vu4.w & 0xFFFFu));
            acc[7] = fmaf(acc[7], exp_old, exp_cur * f16_to_f32(vu4.w >> 16));
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        }
    } else if (kv_mode == 2) {
        const int grp = lane >> 2;
        for (int t = 0; t < seq_len; ++t) {
            const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
            const float ks = f16_to_f32(k_scales[hs * 8u + grp]);
            const float vs = f16_to_f32(v_scales[hs * 8u + grp]);
            const uint32_t kw = reinterpret_cast<const uint32_t*>(k_cache)[hs * 32u + lane];
            const uint32_t vw = reinterpret_cast<const uint32_t*>(v_cache)[hs * 32u + lane];
            float kf[8], vf[8];
            q4_e2m1x8_to_f32x8(kw, kf);
            float dot_raw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot_raw = fmaf(qv[i], kf[i], dot_raw);
            const float score = warp_sum(dot_raw * ks) * scale
                + __ldg(&slot_bias[hs]);
            const float m_new = fmaxf(m, score);
            const float exp_old = ptx_exp(m - m_new);
            const float exp_cur = ptx_exp(score - m_new);
            const float wv = exp_cur * vs;
            q4_e2m1x8_to_f32x8(vw, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], exp_old, wv * vf[i]);
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        }
    } else {
        for (int t = 0; t < seq_len; ++t) {
            const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
            const float ks = f16_to_f32(k_scales[hs]);
            const float vs = f16_to_f32(v_scales[hs]);
            const uint2 kw2 = reinterpret_cast<const uint2*>(k_cache)[hs * 32u + lane];
            const uint2 vw2 = reinterpret_cast<const uint2*>(v_cache)[hs * 32u + lane];
            float dot = 0.0f;
            dot = fmaf(qv[0], static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu)) * ks,         dot);
            dot = fmaf(qv[1], static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu)) * ks,  dot);
            dot = fmaf(qv[2], static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu)) * ks, dot);
            dot = fmaf(qv[3], static_cast<float>(static_cast<int8_t>((kw2.x >> 24) & 0xFFu)) * ks, dot);
            dot = fmaf(qv[4], static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu)) * ks,         dot);
            dot = fmaf(qv[5], static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu)) * ks,  dot);
            dot = fmaf(qv[6], static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu)) * ks, dot);
            dot = fmaf(qv[7], static_cast<float>(static_cast<int8_t>((kw2.y >> 24) & 0xFFu)) * ks, dot);
            const float score = warp_sum(dot) * scale + __ldg(&slot_bias[hs]);
            const float m_new = fmaxf(m, score);
            const float exp_old = ptx_exp(m - m_new);
            const float exp_cur = ptx_exp(score - m_new);
            acc[0] = fmaf(acc[0], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu)) * vs));
            acc[1] = fmaf(acc[1], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu)) * vs));
            acc[2] = fmaf(acc[2], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu)) * vs));
            acc[3] = fmaf(acc[3], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>((vw2.x >> 24) & 0xFFu)) * vs));
            acc[4] = fmaf(acc[4], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu)) * vs));
            acc[5] = fmaf(acc[5], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu)) * vs));
            acc[6] = fmaf(acc[6], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu)) * vs));
            acc[7] = fmaf(acc[7], exp_old, exp_cur * (static_cast<float>(static_cast<int8_t>((vw2.y >> 24) & 0xFFu)) * vs));
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        }
    }

    const float inv_l = (l > 0.0f) ? ptx_rcp_nr(l) : 0.0f;
    const float* g_ptr = q_gate + static_cast<size_t>(qt) * 4096u + hq * 256;
    float* out_ptr = attn_out + static_cast<size_t>(qt) * 4096u + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_ptr[lane * 8 + i] = acc[i] * inv_l * g_ptr[lane * 8 + i];
    }
}

#endif // LS_BKV_ENABLE_QWEN4

#ifdef LS_BKV_ENABLE_INKLING2
// ============================================================================
// 06. Opt-In Fixed-Frame (S+M+W+H) Multiplicity-Weighted Cosine KV Merging
//     (log(w_j) Logit Bias, Pure-NoPE Global Layers) for Inkling-2-Mini (#871)
// ============================================================================
// Strictly opt-in (`--bounded-kv merge`): default `--bounded-kv off` bypasses
// all kernels in this header completely (`0-ULP` untouched, zero overhead).
// Inkling-2-Mini Global layers are pure NoPE (`rope_dim = 0`), so window shifts
// preserve 100% of coordinates bit-exact (`ink2_global_pure_nope_invariant_871`).

namespace leansonic::inkling2 {

__device__ __forceinline__ float ink2_bkv_load_elem(
    const uint16_t* __restrict__ cache,
    const float* __restrict__ scales,
    int slot,
    int kvh,
    int d) {
    const size_t hs = static_cast<size_t>(slot) * 8u + kvh;
    if (scales == nullptr) {
        return fp16_bits_to_f32(cache[hs * kHd + d]);
    } else {
        uint32_t word;
        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(cache) + (hs * 32u + (d >> 2));
        asm("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(wptr));
        const int8_t q = static_cast<int8_t>((word >> ((d & 3) * 8)) & 0xFFu);
        return static_cast<float>(q) * scales[hs];
    }
}

__device__ __forceinline__ void ink2_bkv_store_vec(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    int slot,
    int kvh,
    int d,
    float k_val,
    float v_val,
    float* __restrict__ skm,
    float* __restrict__ svm) {
    const size_t hs = static_cast<size_t>(slot) * 8u + kvh;
    const size_t off = hs * kHd + d;
    if (k_scales == nullptr) {
        k_cache[off] = f32_to_fp16_bits(k_val);
        v_cache[off] = f32_to_fp16_bits(v_val);
    } else {
        const float km = warp_max(fabsf(k_val));
        const float vm = warp_max(fabsf(v_val));
        if ((d & 31) == 0) {
            skm[d >> 5] = km;
            svm[d >> 5] = vm;
        }
        __syncthreads();
        float kmax = 1e-6f, vmax = 1e-6f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kmax = fmaxf(kmax, skm[i]);
            vmax = fmaxf(vmax, svm[i]);
        }
        const float ks = kmax * (1.0f / 127.0f);
        const float vs = vmax * (1.0f / 127.0f);
        const float inv_ks = 127.0f * ptx_rcp(kmax);
        const float inv_vs = 127.0f * ptx_rcp(vmax);
        if (d == 0) {
            k_scales[hs] = ks;
            v_scales[hs] = vs;
        }
        const uint32_t kb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_val * inv_ks, -127.0f), 127.0f))));
        const uint32_t vb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v_val * inv_vs, -127.0f), 127.0f))));
        const uint32_t kb1 = __shfl_down_sync(0xffffffffu, kb0, 1);
        const uint32_t kb2 = __shfl_down_sync(0xffffffffu, kb0, 2);
        const uint32_t kb3 = __shfl_down_sync(0xffffffffu, kb0, 3);
        const uint32_t vb1 = __shfl_down_sync(0xffffffffu, vb0, 1);
        const uint32_t vb2 = __shfl_down_sync(0xffffffffu, vb0, 2);
        const uint32_t vb3 = __shfl_down_sync(0xffffffffu, vb0, 3);
        if ((d & 3) == 0) {
            reinterpret_cast<uint32_t*>(k_cache)[off >> 2] =
                kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
            reinterpret_cast<uint32_t*>(v_cache)[off >> 2] =
                vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
        }
    }
}

} // namespace leansonic::inkling2

// 1. Dequantize M summary keys `[S .. S+M)` to FP32 unit vectors `[8, M, 128]`.
// Grid: `(8, M)`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) ink2_bkv_prep_summary_fp32(
    const uint16_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    float* __restrict__ out_sum_k_unit,
    int32_t sinks,
    int32_t summary_slots) {
    using namespace leansonic::inkling2;
    pdl_wait();
    const int kvh = blockIdx.x;
    const int j = blockIdx.y;
    const int d = threadIdx.x;
    if (j >= summary_slots) { pdl_trigger(); return; }
    const float val = ink2_bkv_load_elem(k_cache, k_scales, sinks + j, kvh, d);
    const float w2 = warp_sum(val * val);
    __shared__ float s_red[4];
    if ((d & 31) == 0) s_red[d >> 5] = w2;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv_n = (tot > 1e-24f) ? ptx_rsqrt(tot) : 0.0f;
    out_sum_k_unit[(static_cast<size_t>(kvh) * summary_slots + j) * kHd + d] = val * inv_n;
    pdl_trigger();
}

// 2. Cosine argmax assignment for evicted tokens `[S+M .. S+M+H)` -> `best_j[8, H]`.
//    1 warp per evicted token (`32 lanes * 4 dims = 128`, coalesced float4 loads).
// Grid: `(8, ceil(H / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) ink2_bkv_assign_cosine(
    const uint16_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ sum_k_unit,
    int32_t* __restrict__ out_best_j,
    int32_t sinks,
    int32_t summary_slots,
    int32_t headroom) {
    using namespace leansonic::inkling2;
    pdl_wait();
    const int kvh = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = static_cast<int>(blockIdx.y) * 8 + warp;
    if (e >= headroom) { pdl_trigger(); return; }

    const int src_slot = sinks + summary_slots + e;
    float ke0, ke1, ke2, ke3;
    kv_load4(k_cache, k_scales, src_slot, kvh, lane, ke0, ke1, ke2, ke3);
    const float tot_n2 = warp_sum(ke0 * ke0 + ke1 * ke1 + ke2 * ke2 + ke3 * ke3);
    const float inv_ne = (tot_n2 > 1e-24f) ? ptx_rsqrt(tot_n2) : 0.0f;
    ke0 *= inv_ne; ke1 *= inv_ne; ke2 *= inv_ne; ke3 *= inv_ne;

    const float4* sum_base = reinterpret_cast<const float4*>(
        sum_k_unit + static_cast<size_t>(kvh) * summary_slots * kHd);
    float best_cos = -__int_as_float(0x7f800000);
    int best_j = 0;

    for (int j = 0; j < summary_slots; ++j) {
        const float4 s = __ldg(&sum_base[static_cast<size_t>(j) * 32u + lane]);
        const float cos_val = warp_sum(
            fmaf(ke0, s.x, fmaf(ke1, s.y, fmaf(ke2, s.z, ke3 * s.w))));
        if (cos_val > best_cos) {
            best_cos = cos_val;
            best_j = j;
        }
    }
    if (lane == 0) {
        out_best_j[static_cast<size_t>(kvh) * headroom + e] = best_j;
    }
    pdl_trigger();
}

// 3. Deterministic multiplicity-weighted merge into `[S .. S+M)` + `slot_bias = ln(w_j)`.
// Grid: `(8, M)`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) ink2_bkv_apply_merge(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    float* __restrict__ slot_weight,      // [cap, 8]
    float* __restrict__ slot_bias,        // [cap, 8]
    const int32_t* __restrict__ best_j,   // [8, H]
    int32_t sinks,
    int32_t summary_slots,
    int32_t headroom) {
    using namespace leansonic::inkling2;
    pdl_wait();
    const int kvh = blockIdx.x;
    const int j = blockIdx.y;
    const int d = threadIdx.x;
    if (j >= summary_slots) { pdl_trigger(); return; }

    const int32_t* bj_row = best_j + static_cast<size_t>(kvh) * headroom;
    int count = 0;
    float ks_add = 0.0f;
    float vs_add = 0.0f;
    for (int e = 0; e < headroom; ++e) {
        if (__ldg(&bj_row[e]) == j) {
            const int src = sinks + summary_slots + e;
            ks_add += ink2_bkv_load_elem(k_cache, k_scales, src, kvh, d);
            vs_add += ink2_bkv_load_elem(v_cache, v_scales, src, kvh, d);
            ++count;
        }
    }
    if (count == 0) { pdl_trigger(); return; }

    const int dst_slot = sinks + j;
    const size_t meta_idx = static_cast<size_t>(dst_slot) * 8u + kvh;
    const float w_old = slot_weight[meta_idx];
    const float w_new = w_old + static_cast<float>(count);
    const float inv_w = ptx_rcp(w_new);
    const float k_old = ink2_bkv_load_elem(k_cache, k_scales, dst_slot, kvh, d);
    const float v_old = ink2_bkv_load_elem(v_cache, v_scales, dst_slot, kvh, d);
    const float k_new = fmaf(w_old, k_old, ks_add) * inv_w;
    const float v_new = fmaf(w_old, v_old, vs_add) * inv_w;

    __shared__ float skm[4], svm[4];
    ink2_bkv_store_vec(k_cache, v_cache, k_scales, v_scales, dst_slot, kvh, d, k_new, v_new, skm, svm);
    if (d == 0) {
        slot_weight[meta_idx] = w_new;
        slot_bias[meta_idx] = ptx_ln(w_new);
    }
    pdl_trigger();
}

// 4A/4B. Pure-NoPE (`rope_dim = 0`) overlap-safe shift of `[S+M+H .. S+M+W+H)` -> `[S+M .. S+M+W)`.
// Grid: `(8, W)`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) ink2_bkv_shift_stage(
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ stage_k,          // [8, W, 128]
    float* __restrict__ stage_v,          // [8, W, 128]
    int32_t sinks,
    int32_t summary_slots,
    int32_t recent_window,
    int32_t headroom) {
    using namespace leansonic::inkling2;
    pdl_wait();
    const int kvh = blockIdx.x;
    const int i = blockIdx.y;
    const int d = threadIdx.x;
    if (i >= recent_window) { pdl_trigger(); return; }
    const int src_slot = sinks + summary_slots + headroom + i;
    const size_t out_off = (static_cast<size_t>(kvh) * recent_window + i) * kHd + d;
    stage_k[out_off] = ink2_bkv_load_elem(k_cache, k_scales, src_slot, kvh, d);
    stage_v[out_off] = ink2_bkv_load_elem(v_cache, v_scales, src_slot, kvh, d);
    pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) ink2_bkv_shift_commit(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    float* __restrict__ slot_weight,
    float* __restrict__ slot_bias,
    const float* __restrict__ stage_k,
    const float* __restrict__ stage_v,
    int32_t sinks,
    int32_t summary_slots,
    int32_t recent_window) {
    using namespace leansonic::inkling2;
    pdl_wait();
    const int kvh = blockIdx.x;
    const int i = blockIdx.y;
    const int d = threadIdx.x;
    if (i >= recent_window) { pdl_trigger(); return; }
    const size_t in_off = (static_cast<size_t>(kvh) * recent_window + i) * kHd + d;
    const int dst_slot = sinks + summary_slots + i;
    __shared__ float skm[4], svm[4];
    ink2_bkv_store_vec(
        k_cache, v_cache, k_scales, v_scales, dst_slot, kvh, d,
        stage_k[in_off], stage_v[in_off], skm, svm);
    if (d == 0) {
        const size_t meta_idx = static_cast<size_t>(dst_slot) * 8u + kvh;
        slot_weight[meta_idx] = 1.0f;
        slot_bias[meta_idx] = 0.0f;
    }
    pdl_trigger();
}

// 5. Opt-in Inkling-2-Mini Global Attention with per-slot `log(w_j)` logit bias (supports B >= 1,
//    both FP16 and INT8 Global KV, relative bias `kExtent = 1024`, and learned `sinks_buf[h]`).
//    Grid: `(24, B)`, Block: `256` (8 warps Split-KV).
extern "C" __global__ void __launch_bounds__(256, 3) ink2_gqa_rel_sink_attn_bias_b(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride] -> Q[3072] | R[384] | G[3072] | S[24]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 8, 128]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 8, 128]
    const float* __restrict__ k_scale,          // nullable (FP16) or [kv_cap, 8] (INT8)
    const float* __restrict__ v_scale,          // nullable (FP16) or [kv_cap, 8] (INT8)
    const float* __restrict__ slot_bias,        // [kv_cap, 8] ln(w_j)
    const int32_t* __restrict__ pos_ptr,        // device eff_pos of row 0
    int32_t b_len,
    float* __restrict__ attn_out) {             // [B, 24, 128]
    using namespace leansonic::inkling2;
    pdl_wait();
    __shared__ float smem_rel[kExtent];
    __shared__ float smem_q[kHd];
    __shared__ float smem_r[kRel];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][kHd];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= b_len) { pdl_trigger(); return; }
    const int kvh = h / 3;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = (*pos_ptr) + b;
    const int n = pos + 1;

    const float* row_qrgs = qrgs_base + static_cast<size_t>(b) * qrgs_stride;
    const float* q_buf = row_qrgs;
    const float* r_buf = row_qrgs + 24 * kHd;
    const float* gate_buf = row_qrgs + 24 * kHd + 24 * kRel;
    const float* sinks_buf = row_qrgs + 24 * kHd + 24 * kRel + 24 * kHd;

    if (tid < kHd) smem_q[tid] = q_buf[h * kHd + tid];
    if (tid < kRel) smem_r[tid] = r_buf[h * kRel + tid];
    __syncthreads();

    const int max_dist = (n < kExtent) ? n : kExtent;
    for (int pair_d = tid; pair_d < (max_dist + 1) / 2; pair_d += 256) {
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < kRel; ++i) {
            const uint32_t p = rel_proj_bf16[i * 512 + pair_d];
            const float r_val = smem_r[i];
            acc0 += r_val * bf16_to_f32(static_cast<uint16_t>(p & 0xFFFFu));
            acc1 += r_val * bf16_to_f32(static_cast<uint16_t>(p >> 16));
        }
        smem_rel[pair_d * 2] = acc0;
        if (pair_d * 2 + 1 < kExtent) smem_rel[pair_d * 2 + 1] = acc1;
    }
    __syncthreads();

    const float q0 = smem_q[lane * 4];
    const float q1 = smem_q[lane * 4 + 1];
    const float q2 = smem_q[lane * 4 + 2];
    const float q3 = smem_q[lane * 4 + 3];
    const float scale = 0.08838834764831845f;

    float m_w = (warp_id == 0) ? sinks_buf[h] : -1e30f;
    float l_w = (warp_id == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int j = warp_id; j < n; j += 8) {
        float k0, k1, k2, k3;
        kv_load4(k_cache_fp16, k_scale, j, kvh, lane, k0, k1, k2, k3);
        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
        dot += __ldg(&slot_bias[static_cast<size_t>(j) * 8u + kvh]);
        const int d = pos - j;
        if (d < kExtent) dot += smem_rel[d];

        const float m_new = (dot > m_w) ? dot : m_w;
        const float alpha = ptx_exp(m_w - m_new);
        const float p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        float v0, v1, v2, v3;
        kv_load4(v_cache_fp16, v_scale, j, kvh, lane, v0, v1, v2, v3);
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    smem_o[warp_id][lane * 4]     = o0;
    smem_o[warp_id][lane * 4 + 1] = o1;
    smem_o[warp_id][lane * 4 + 2] = o2;
    smem_o[warp_id][lane * 4 + 3] = o3;
    __syncthreads();

    if (tid < kHd) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (smem_m[w] > m_max) m_max = smem_m[w];
        }
        float denom = 0.0f;
        float sum_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sw = ptx_exp(smem_m[w] - m_max);
            denom += smem_l[w] * sw;
            sum_d += smem_o[w][tid] * sw;
        }
        const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
        const float out_val = (sum_d * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + tid]);
        attn_out[(static_cast<size_t>(b) * 24u + h) * kHd + tid] = out_val;
    }
    pdl_trigger();
}

// 6. High-Throughput Split-KV + Fused-Q8 Opt-In Decode Global Attention with `log(w_j)` slot_bias:
//    Reuses `gqa_attn_split_fused_q8_dec_impl<..., true>` (all 110 SMs saturated, 3 Q-heads share 1 KV load,
//    fused Q8 epilogue, zero extra SMEM/inner-loop loads). Existing `kUseSlotBias = false` kernels untouched.
extern "C" __global__ __launch_bounds__(256, 3) void ink2_gqa_attn_split_fused_q8_dec_bias(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64,
    const float* __restrict__ slot_bias) {
    using namespace leansonic::inkling2;
    pdl_wait();
    gqa_attn_split_fused_q8_dec_impl<false, false, true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc64, slot_bias);
}

extern "C" __global__ __launch_bounds__(256, 3) void ink2_gqa_attn_split_fused_q8_16_2t_dec_bias(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc16,
    const float* __restrict__ slot_bias) {
    using namespace leansonic::inkling2;
    pdl_wait();
    gqa_attn_split_fused_q8_dec_impl<false, true, true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc16, slot_bias);
}

extern "C" __global__ __launch_bounds__(256, 4) void ink2_gqa_attn_split_fused_q8_dec_i8_bias(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64,
    const float* __restrict__ slot_bias) {
    using namespace leansonic::inkling2;
    pdl_wait();
    gqa_attn_split_fused_q8_dec_impl<true, false, true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc64, slot_bias);
}

#endif // LS_BKV_ENABLE_INKLING2
