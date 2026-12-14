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
