// ============================================================================
// Phase 11 (v2.11.0 / Issue #522): Native Looped-Qwen4-35B-A3B (`T = 2, 3`)
// Open-Channel Pure-Recurrence Adapter (`v4` `delta_rms_match`, `STACK: 0`)
// ============================================================================

// L1. Eagerly fold pending MoE branch (`branch` or `moe_down_out + sigmoid(sh_gate) * sh_out`)
// into `hc_state[B, 4, 2048]` at loop boundaries (`L11` Prelude exit & `[15, 19, 23, 27]` QSA exits),
// optionally snapshotting the folded `hc_state` into `copy_dst` (`anchor` or `m_prev`) in one pass.
// Grid: `(B, 1)`, Block: `256` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_loop_fold_branch_f32(
    float* __restrict__ hc_state,             // [B, 4, 2048]
    const float* __restrict__ branch,         // [B, 2048] or nullptr
    const float* __restrict__ moe_down_out,   // [B, 8, 2048] (F32 or BF16) or nullptr
    const float* __restrict__ sh_out,         // [B, 2048] or nullptr
    const float* __restrict__ sh_gate,        // [B] or nullptr
    const float* __restrict__ inj_weights,    // [B, 4] or nullptr
    int flags,                                // bit 0x100: `moe_down_out` is BF16
    float* __restrict__ copy_dst) {           // Optional `[B, 4, 2048]` snapshot or nullptr
    const size_t t = static_cast<size_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (`2 x float4 = 2048` floats/stream)
    const bool md_is_bf16 = (flags & 0x100) != 0;
    const bool has_inj = ((branch != nullptr || moe_down_out != nullptr) && inj_weights != nullptr);

    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float w_inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (has_inj) {
        if (moe_down_out != nullptr) {
            float4 t0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 t1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (md_is_bf16) {
                const uint2* md_b2 = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(moe_down_out) + t * kQ4TopK * kQ4D);
                #pragma unroll
                for (int k = 0; k < kQ4TopK; ++k) {
                    const uint2 u0 = md_b2[k * (kQ4D >> 2) + tid];
                    const uint2 u1 = md_b2[k * (kQ4D >> 2) + tid + 256];
                    t0.x += bf16_to_f32(static_cast<uint16_t>(u0.x & 0xFFFFu));
                    t0.y += bf16_to_f32(static_cast<uint16_t>(u0.x >> 16));
                    t0.z += bf16_to_f32(static_cast<uint16_t>(u0.y & 0xFFFFu));
                    t0.w += bf16_to_f32(static_cast<uint16_t>(u0.y >> 16));
                    t1.x += bf16_to_f32(static_cast<uint16_t>(u1.x & 0xFFFFu));
                    t1.y += bf16_to_f32(static_cast<uint16_t>(u1.x >> 16));
                    t1.z += bf16_to_f32(static_cast<uint16_t>(u1.y & 0xFFFFu));
                    t1.w += bf16_to_f32(static_cast<uint16_t>(u1.y >> 16));
                }
            } else {
                const float4* md4 = reinterpret_cast<const float4*>(moe_down_out)
                    + t * kQ4TopK * (kQ4D >> 2);
                #pragma unroll
                for (int k = 0; k < kQ4TopK; ++k) {
                    const float4 m0 = md4[k * (kQ4D >> 2) + tid];
                    const float4 m1 = md4[k * (kQ4D >> 2) + tid + 256];
                    t0.x += m0.x; t0.y += m0.y; t0.z += m0.z; t0.w += m0.w;
                    t1.x += m1.x; t1.y += m1.y; t1.z += m1.z; t1.w += m1.w;
                }
            }
            const float sg = sigmoid_f32(sh_gate[t]);
            const float4* so4 = reinterpret_cast<const float4*>(sh_out) + t * (kQ4D >> 2);
            const float4 s0 = so4[tid];
            const float4 s1 = so4[tid + 256];
            b0 = make_float4(
                fmaf(sg, s0.x, t0.x), fmaf(sg, s0.y, t0.y),
                fmaf(sg, s0.z, t0.z), fmaf(sg, s0.w, t0.w));
            b1 = make_float4(
                fmaf(sg, s1.x, t1.x), fmaf(sg, s1.y, t1.y),
                fmaf(sg, s1.z, t1.z), fmaf(sg, s1.w, t1.w));
        } else {
            const float4* br4 = reinterpret_cast<const float4*>(branch + t * kQ4D);
            b0 = br4[tid];
            b1 = br4[tid + 256];
        }
        const float4 iw = reinterpret_cast<const float4*>(inj_weights)[t];
        w_inj[0] = 2.0f * sigmoid_f32(iw.x * 0.25f);
        w_inj[1] = 2.0f * sigmoid_f32(iw.y * 0.25f);
        w_inj[2] = 2.0f * sigmoid_f32(iw.z * 0.25f);
        w_inj[3] = 2.0f * sigmoid_f32(iw.w * 0.25f);
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float4* st4 = reinterpret_cast<float4*>(hc_state + t * kQ4HcD + static_cast<size_t>(s) * kQ4D);
        float4 v0 = st4[tid];
        float4 v1 = st4[tid + 256];
        if (has_inj) {
            const float wi = w_inj[s];
            v0.x = fmaf(wi, b0.x, v0.x); v0.y = fmaf(wi, b0.y, v0.y);
            v0.z = fmaf(wi, b0.z, v0.z); v0.w = fmaf(wi, b0.w, v0.w);
            v1.x = fmaf(wi, b1.x, v1.x); v1.y = fmaf(wi, b1.y, v1.y);
            v1.z = fmaf(wi, b1.z, v1.z); v1.w = fmaf(wi, b1.w, v1.w);
            st4[tid] = v0;
            st4[tid + 256] = v1;
        }
        if (copy_dst != nullptr) {
            float4* cp4 = reinterpret_cast<float4*>(copy_dst + t * kQ4HcD + static_cast<size_t>(s) * kQ4D);
            cp4[tid] = v0;
            cp4[tid + 256] = v1;
        }
    }
}

// L2. Per-stream (`4 x 2048`) RMSNorm + `s_hat_mode = "rms_match"` for `HCWorkspaceEntry`.
// Note: `norm_s` and `norm_a` already have `1.0 + weight` folded at load time.
// Grid: `(4, B)`, Block: `256` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_loop_grouped_rmsnorm_entry_f32(
    const float* __restrict__ anchor,   // [B, 8192]
    const float* __restrict__ m_prev,   // [B, 8192]
    const float* __restrict__ norm_s,   // [8192] F32 (effective 1 + w)
    const float* __restrict__ norm_a,   // [8192] F32 (effective 1 + w)
    float* __restrict__ cat_out,        // [B, 16384] = [ns (8192), na (8192)]
    float* __restrict__ s_hat_out,      // [B, 8192] = ns * rms_a
    float* __restrict__ rms_a_out) {    // [B, 4]
    const size_t s = static_cast<size_t>(blockIdx.x);   // 0..3
    const size_t row = static_cast<size_t>(blockIdx.y); // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t base_off = row * kQ4HcD + s * kQ4D;
    const size_t w_off = s * kQ4D;

    const float4* src_s = reinterpret_cast<const float4*>(m_prev + base_off);
    const float4* src_a = reinterpret_cast<const float4*>(anchor + base_off);
    const float4 vs0 = src_s[tid];
    const float4 vs1 = src_s[tid + 256];
    const float4 va0 = src_a[tid];
    const float4 va1 = src_a[tid + 256];

    float sum_s = vs0.x * vs0.x + vs0.y * vs0.y + vs0.z * vs0.z + vs0.w * vs0.w
                + vs1.x * vs1.x + vs1.y * vs1.y + vs1.z * vs1.z + vs1.w * vs1.w;
    float sum_a = va0.x * va0.x + va0.y * va0.y + va0.z * va0.z + va0.w * va0.w
                + va1.x * va1.x + va1.y * va1.y + va1.z * va1.z + va1.w * va1.w;
    sum_s = warp_sum(sum_s);
    sum_a = warp_sum(sum_a);

    __shared__ float sm_s[8];
    __shared__ float sm_a[8];
    if (lane == 0) {
        sm_s[warp] = sum_s;
        sm_a[warp] = sum_a;
    }
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 8) ? sm_s[lane] : 0.0f;
        float ba = (lane < 8) ? sm_a[lane] : 0.0f;
        bs = warp_sum(bs);
        ba = warp_sum(ba);
        if (lane == 0) {
            const float inv_s = ptx_rsqrt_nr(bs * (1.0f / 2048.0f) + 1e-6f);
            const float rms_a = ptx_sqrt(ba * (1.0f / 2048.0f) + 1e-6f);
            sm_s[0] = inv_s;
            sm_a[0] = rms_a;
            sm_a[1] = ptx_rcp_nr(rms_a);
            rms_a_out[row * 4u + s] = rms_a;
        }
    }
    __syncthreads();

    const float inv_s = sm_s[0];
    const float rms_a = sm_a[0];
    const float inv_a = sm_a[1];

    const float4* ws4 = reinterpret_cast<const float4*>(norm_s + w_off);
    const float4* wa4 = reinterpret_cast<const float4*>(norm_a + w_off);
    const float4 ws0 = ws4[tid];
    const float4 ws1 = ws4[tid + 256];
    const float4 wa0 = wa4[tid];
    const float4 wa1 = wa4[tid + 256];

    const float4 ns0 = make_float4(
        vs0.x * inv_s * ws0.x, vs0.y * inv_s * ws0.y,
        vs0.z * inv_s * ws0.z, vs0.w * inv_s * ws0.w);
    const float4 ns1 = make_float4(
        vs1.x * inv_s * ws1.x, vs1.y * inv_s * ws1.y,
        vs1.z * inv_s * ws1.z, vs1.w * inv_s * ws1.w);
    const float4 na0 = make_float4(
        va0.x * inv_a * wa0.x, va0.y * inv_a * wa0.y,
        va0.z * inv_a * wa0.z, va0.w * inv_a * wa0.w);
    const float4 na1 = make_float4(
        va1.x * inv_a * wa1.x, va1.y * inv_a * wa1.y,
        va1.z * inv_a * wa1.z, va1.w * inv_a * wa1.w);

    float4* dst_ns = reinterpret_cast<float4*>(cat_out + row * 16384u + s * kQ4D);
    float4* dst_na = reinterpret_cast<float4*>(cat_out + row * 16384u + 8192u + s * kQ4D);
    float4* dst_sh = reinterpret_cast<float4*>(s_hat_out + base_off);
    dst_ns[tid] = ns0;
    dst_ns[tid + 256] = ns1;
    dst_na[tid] = na0;
    dst_na[tid + 256] = na1;
    dst_sh[tid] = make_float4(ns0.x * rms_a, ns0.y * rms_a, ns0.z * rms_a, ns0.w * rms_a);
    dst_sh[tid + 256] = make_float4(ns1.x * rms_a, ns1.y * rms_a, ns1.z * rms_a, ns1.w * rms_a);
}

// L3. Per-stream (`4 x 2048`) RMSNorm of `m_prev` for `HCCrossPassMixers` (`mixer_source = "core_exit"`).
// Grid: `(4, B)`, Block: `256` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_loop_grouped_rmsnorm_f32(
    const float* __restrict__ m_prev,   // [B, 8192]
    const float* __restrict__ norm_w,   // [8192] F32 (effective 1 + w)
    float* __restrict__ u_out) {        // [B, 8192]
    const size_t s = static_cast<size_t>(blockIdx.x);
    const size_t row = static_cast<size_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t base_off = row * kQ4HcD + s * kQ4D;
    const float4* src = reinterpret_cast<const float4*>(m_prev + base_off);
    const float4 v0 = src[tid];
    const float4 v1 = src[tid + 256];

    float sum_s = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    sum_s = warp_sum(sum_s);

    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum_s;
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 8) ? sm[lane] : 0.0f;
        bs = warp_sum(bs);
        if (lane == 0) sm[0] = ptx_rsqrt_nr(bs * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    const float inv_s = sm[0];
    const float4* w4 = reinterpret_cast<const float4*>(norm_w + s * kQ4D);
    const float4 w0 = w4[tid];
    const float4 w1 = w4[tid + 256];
    float4* dst = reinterpret_cast<float4*>(u_out + base_off);
    dst[tid] = make_float4(v0.x * inv_s * w0.x, v0.y * inv_s * w0.y, v0.z * inv_s * w0.z, v0.w * inv_s * w0.w);
    dst[tid + 256] = make_float4(v1.x * inv_s * w1.x, v1.y * inv_s * w1.y, v1.z * inv_s * w1.z, v1.w * inv_s * w1.w);
}

// L4. Coalesced 128-bit BF16 Low-Rank Down-Projection (`rank = 128`, `in_dim = 16384` or `8192`).
// `w_a_bf16` is transposed once on load to `[128, in_dim]`.
// Grid: `(128, B)`, Block: `256` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_loop_lowrank_a_f32(
    const float* __restrict__ x_in,         // [B, in_dim]
    const uint16_t* __restrict__ w_a_bf16,  // [128, in_dim] BF16
    float* __restrict__ mid_out,            // [B, 128]
    int in_dim) {
    const size_t r = static_cast<size_t>(blockIdx.x);   // 0..127
    const size_t row = static_cast<size_t>(blockIdx.y); // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float4* xr4 = reinterpret_cast<const float4*>(x_in + row * static_cast<size_t>(in_dim));
    const uint4* wr8 = reinterpret_cast<const uint4*>(w_a_bf16 + r * static_cast<size_t>(in_dim));
    const int n8 = in_dim >> 3;

    float sum = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 w = wr8[i];
        const float4 x0 = xr4[i * 2];
        const float4 x1 = xr4[i * 2 + 1];
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), x0.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),     x0.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), x0.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)),     x0.w, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), x1.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),     x1.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), x1.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)),     x1.w, sum);
    }
    sum = warp_sum(sum);

    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float bsum = (lane < 8) ? sm[lane] : 0.0f;
        bsum = warp_sum(bsum);
        if (lane == 0) mid_out[row * 128u + r] = bsum;
    }
}

// L5. Fused `entry_b_t [128, 8192]` Up-Projection + Per-Stream `v4` `delta_rms_match` + `HCWorkspaceEntry` Gate.
// Grid: `(4, B)`, Block: `256` (1 CTA owns stream `s` of `2048` floats = `256 x 8`, `100%` `LDG.E.128` coalesced!).
extern "C" __global__ void __launch_bounds__(256, 2) q4_loop_entry_finalize_f32(
    const float* __restrict__ anchor,           // [B, 8192]
    const float* __restrict__ s_hat,            // [B, 8192]
    const float* __restrict__ rms_a,            // [B, 4]
    const float* __restrict__ mid,              // [B, 128]
    const uint16_t* __restrict__ entry_b_t_bf16,// [128, 8192] BF16 (native layout)
    const float* __restrict__ gs_eff,           // [8192]
    const float* __restrict__ gm_eff,           // [8192]
    float* __restrict__ hc_out,                 // [B, 8192]
    int delta_rms_match) {
    const size_t s = static_cast<size_t>(blockIdx.x);   // 0..3
    const size_t row = static_cast<size_t>(blockIdx.y); // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sm_mid[128];
    if (tid < 128) {
        sm_mid[tid] = mid[row * 128u + tid];
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const uint16_t* wb_base = entry_b_t_bf16 + s * kQ4D;

    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        const float mk = sm_mid[k];
        const uint4 w = reinterpret_cast<const uint4*>(wb_base + static_cast<size_t>(k) * kQ4HcD)[tid];
        acc0 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), acc0);
        acc1 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),     acc1);
        acc2 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), acc2);
        acc3 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.y >> 16)),     acc3);
        acc4 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), acc4);
        acc5 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),     acc5);
        acc6 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), acc6);
        acc7 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.w >> 16)),     acc7);
    }

    float scale_del = 1.0f;
    if (delta_rms_match != 0) {
        float sq = acc0 * acc0 + acc1 * acc1 + acc2 * acc2 + acc3 * acc3
                 + acc4 * acc4 + acc5 * acc5 + acc6 * acc6 + acc7 * acc7;
        sq = warp_sum(sq);
        __shared__ float sm_w[8];
        if (lane == 0) sm_w[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float bs = (lane < 8) ? sm_w[lane] : 0.0f;
            bs = warp_sum(bs);
            if (lane == 0) {
                sm_w[0] = rms_a[row * 4u + s] * ptx_rsqrt_nr(bs * (1.0f / 2048.0f) + 1e-6f);
            }
        }
        __syncthreads();
        scale_del = sm_w[0];
    }

    const size_t base4 = (row * kQ4HcD + s * kQ4D) >> 2;
    const size_t w4_off = (s * kQ4D) >> 2;
    const int i0 = tid * 2;
    const int i1 = tid * 2 + 1;

    const float4 a0  = reinterpret_cast<const float4*>(anchor)[base4 + i0];
    const float4 a1  = reinterpret_cast<const float4*>(anchor)[base4 + i1];
    const float4 sh0 = reinterpret_cast<const float4*>(s_hat)[base4 + i0];
    const float4 sh1 = reinterpret_cast<const float4*>(s_hat)[base4 + i1];
    const float4 gs0 = reinterpret_cast<const float4*>(gs_eff)[w4_off + i0];
    const float4 gs1 = reinterpret_cast<const float4*>(gs_eff)[w4_off + i1];
    const float4 gm0 = reinterpret_cast<const float4*>(gm_eff)[w4_off + i0];
    const float4 gm1 = reinterpret_cast<const float4*>(gm_eff)[w4_off + i1];

    float4* dst = reinterpret_cast<float4*>(hc_out) + base4;
    dst[i0] = make_float4(
        a0.x + gs0.x * (sh0.x - a0.x) + gm0.x * (acc0 * scale_del),
        a0.y + gs0.y * (sh0.y - a0.y) + gm0.y * (acc1 * scale_del),
        a0.z + gs0.z * (sh0.z - a0.z) + gm0.z * (acc2 * scale_del),
        a0.w + gs0.w * (sh0.w - a0.w) + gm0.w * (acc3 * scale_del));
    dst[i1] = make_float4(
        a1.x + gs1.x * (sh1.x - a1.x) + gm1.x * (acc4 * scale_del),
        a1.y + gs1.y * (sh1.y - a1.y) + gm1.y * (acc5 * scale_del),
        a1.z + gs1.z * (sh1.z - a1.z) + gm1.z * (acc6 * scale_del),
        a1.w + gs1.w * (sh1.w - a1.w) + gm1.w * (acc7 * scale_del));
}

// L6. Fused `mix_b_t [128, 8192]` Up-Projection + Per-Stream `v4` `delta_rms_match` + `HCCrossPassMixer` Gate
// (optionally snapshotting `hc_io -> copy_dst` on `L27` core exit!).
// Grid: `(4, B)`, Block: `256` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_loop_mixer_finalize_f32(
    float* __restrict__ hc_io,                  // [B, 8192] in-place
    const float* __restrict__ mid,              // [B, 128]
    const uint16_t* __restrict__ mix_b_t_bf16,  // [128, 8192] BF16 (native layout)
    const float* __restrict__ opd_eff,          // [8192] (`1 + tanh(dkappa)`)
    const float* __restrict__ gamma_eff,        // [8192] (`tanh(gamma)`)
    float* __restrict__ copy_dst,               // Optional `[B, 8192]` (`m_prev` on `L27`) or nullptr
    int delta_rms_match) {
    const size_t s = static_cast<size_t>(blockIdx.x);
    const size_t row = static_cast<size_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sm_mid[128];
    if (tid < 128) {
        sm_mid[tid] = mid[row * 128u + tid];
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const uint16_t* wb_base = mix_b_t_bf16 + s * kQ4D;

    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        const float mk = sm_mid[k];
        const uint4 w = reinterpret_cast<const uint4*>(wb_base + static_cast<size_t>(k) * kQ4HcD)[tid];
        acc0 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), acc0);
        acc1 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),     acc1);
        acc2 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), acc2);
        acc3 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.y >> 16)),     acc3);
        acc4 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), acc4);
        acc5 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),     acc5);
        acc6 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), acc6);
        acc7 = fmaf(mk, bf16_to_f32(static_cast<uint16_t>(w.w >> 16)),     acc7);
    }

    const size_t base4 = (row * kQ4HcD + s * kQ4D) >> 2;
    const size_t w4_off = (s * kQ4D) >> 2;
    const int i0 = tid * 2;
    const int i1 = tid * 2 + 1;

    float4* hc4 = reinterpret_cast<float4*>(hc_io) + base4;
    const float4 x0 = hc4[i0];
    const float4 x1 = hc4[i1];

    float scale_del = 1.0f;
    if (delta_rms_match != 0) {
        float sq_x = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w
                   + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
        float sq_d = acc0 * acc0 + acc1 * acc1 + acc2 * acc2 + acc3 * acc3
                   + acc4 * acc4 + acc5 * acc5 + acc6 * acc6 + acc7 * acc7;
        sq_x = warp_sum(sq_x);
        sq_d = warp_sum(sq_d);
        __shared__ float sm_x[8];
        __shared__ float sm_d[8];
        if (lane == 0) {
            sm_x[warp] = sq_x;
            sm_d[warp] = sq_d;
        }
        __syncthreads();
        if (warp == 0) {
            float bx = (lane < 8) ? sm_x[lane] : 0.0f;
            float bd = (lane < 8) ? sm_d[lane] : 0.0f;
            bx = warp_sum(bx);
            bd = warp_sum(bd);
            if (lane == 0) {
                sm_x[0] = ptx_sqrt(bx * (1.0f / 2048.0f) + 1e-6f)
                        * ptx_rsqrt_nr(bd * (1.0f / 2048.0f) + 1e-6f);
            }
        }
        __syncthreads();
        scale_del = sm_x[0];
    }

    const float4 opd0 = reinterpret_cast<const float4*>(opd_eff)[w4_off + i0];
    const float4 opd1 = reinterpret_cast<const float4*>(opd_eff)[w4_off + i1];
    const float4 gm0  = reinterpret_cast<const float4*>(gamma_eff)[w4_off + i0];
    const float4 gm1  = reinterpret_cast<const float4*>(gamma_eff)[w4_off + i1];

    const float4 out0 = make_float4(
        opd0.x * x0.x + gm0.x * (acc0 * scale_del),
        opd0.y * x0.y + gm0.y * (acc1 * scale_del),
        opd0.z * x0.z + gm0.z * (acc2 * scale_del),
        opd0.w * x0.w + gm0.w * (acc3 * scale_del));
    const float4 out1 = make_float4(
        opd1.x * x1.x + gm1.x * (acc4 * scale_del),
        opd1.y * x1.y + gm1.y * (acc5 * scale_del),
        opd1.z * x1.z + gm1.z * (acc6 * scale_del),
        opd1.w * x1.w + gm1.w * (acc7 * scale_del));
    hc4[i0] = out0;
    hc4[i1] = out1;
    if (copy_dst != nullptr) {
        float4* cp4 = reinterpret_cast<float4*>(copy_dst) + base4;
        cp4[i0] = out0;
        cp4[i1] = out1;
    }
}
