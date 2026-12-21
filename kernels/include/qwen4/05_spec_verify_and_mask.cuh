// Phase 6 (v2.6.0 / #495): `B <= 16` `0-ULP` Weight-Sharing & Expert-Grouped
// Speculative Verification Suite (DFlash2 + Adaptive Prose Fallback)
// ============================================================================

// V1. 2-Row Register-Tiled High-Occupancy (`__launch_bounds__(256, 4)` -> `<= 64` regs, `32+ warps/SM`, `0 B` SMEM -> `120 KiB` L1!)
// Weight-Sharing BF16 GEMV (`0-ULP == q4_bf16_gemv`, `STACK: 0`, full GDDR7 MLP on `lm_head` & dense projections).
// Grid: `(ceil(rows / 16), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_b8(
    const uint16_t* __restrict__ w_bf16, // [rows, cols]
    const float* __restrict__ x,         // [B, cols]
    float* __restrict__ y,               // [B, rows]
    int rows,
    int cols,
    int B,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r0 >= rows || cnt <= 0) return;

    const uint4* wp0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0) * cols);
    const uint4* wp1 = (r0 + 1 < rows) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0 + 1) * cols) : wp0;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + lane * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;
    const bool reuse_w_l2 = (B > 8);

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane; i < n8; i += 32, xp += 64) {
        const uint4 w0 = reuse_w_l2 ? __ldg(wp0 + i) : q4_ld_stream_u4(wp0 + i);
        const uint4 w1 = reuse_w_l2 ? __ldg(wp1 + i) : q4_ld_stream_u4(wp1 + i);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                const float4 a = xp[u * s4];
                const float4 b = xp[u * s4 + 1];
                acc0[u] = fmaf(bf16_to_f32(w0.x & 0xFFFFu), a.x, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.x >> 16),     a.y, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.y & 0xFFFFu), a.z, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.y >> 16),     a.w, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.z & 0xFFFFu), b.x, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.z >> 16),     b.y, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.w & 0xFFFFu), b.z, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.w >> 16),     b.w, acc0[u]);

                acc1[u] = fmaf(bf16_to_f32(w1.x & 0xFFFFu), a.x, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.x >> 16),     a.y, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.y & 0xFFFFu), a.z, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.y >> 16),     a.w, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.z & 0xFFFFu), b.x, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.z >> 16),     b.y, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.w & 0xFFFFu), b.z, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.w >> 16),     b.w, acc1[u]);
            }
        }
    }
    auto fin = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float s0 = warp_sum(acc0[u]);
            const float s1 = warp_sum(acc1[u]);
            if (lane == 0) {
                y[static_cast<size_t>(b0 + u) * rows + r0] = fin(s0);
                if (r0 + 1 < rows) y[static_cast<size_t>(b0 + u) * rows + r0 + 1] = fin(s1);
            }
        }
    }
}

// V2. 256-Thread Split-K Small-Rows BF16 GEMV (`0-ULP == q4_bf16_gemv_small`, `STACK: 0`).
// Grid: `(rows, ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_bf16_gemv_small_b8(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int B,
    int post_op) {
    const int r = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r >= rows || cnt <= 0) return;

    const int tid = threadIdx.x;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols) + tid;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + tid * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n8; i += 256, w_ptr += 256, xp += 512) {
        const uint4 wv = q4_ld_stream_u4(w_ptr);
        {
            const float f0 = bf16_to_f32(wv.x & 0xFFFFu), f1 = bf16_to_f32(wv.x >> 16);
            const float f2 = bf16_to_f32(wv.y & 0xFFFFu), f3 = bf16_to_f32(wv.y >> 16);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const float4 a = xp[u * s4];
                    acc[u] = fmaf(f0, a.x, acc[u]); acc[u] = fmaf(f1, a.y, acc[u]);
                    acc[u] = fmaf(f2, a.z, acc[u]); acc[u] = fmaf(f3, a.w, acc[u]);
                }
            }
        }
        {
            const float f0 = bf16_to_f32(wv.z & 0xFFFFu), f1 = bf16_to_f32(wv.z >> 16);
            const float f2 = bf16_to_f32(wv.w & 0xFFFFu), f3 = bf16_to_f32(wv.w >> 16);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const float4 b = xp[u * s4 + 1];
                    acc[u] = fmaf(f0, b.x, acc[u]); acc[u] = fmaf(f1, b.y, acc[u]);
                    acc[u] = fmaf(f2, b.z, acc[u]); acc[u] = fmaf(f3, b.w, acc[u]);
                }
            }
        }
    }

    __shared__ float s_w[8][8];
    const int w = tid >> 5;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float v = warp_sum(acc[u]);
            if ((tid & 31) == 0) s_w[u][w] = v;
        }
    }
    __syncthreads();
    if (tid < cnt) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[tid][i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[static_cast<size_t>(b0 + tid) * rows + r] = tot;
    }
}

// V3. Fused Dual Small-Rows BF16 GEMV for `B` tokens (`0-ULP == q4_bf16_gemv_small_pair`, `2` rows/CTA `#506`, `STACK: 0`).
// Reuses `x` (`8` tokens x `2 float4`) across `2` weight rows per CTA, halving CTAs & `x` L1/LSU traffic!
// Grid: `(ceil((rows_a + rows_b) / 2), ceil(B / 8))` (or `(ceil((rows_a + rows_b) / 4), ceil(B / 16))` with `B_raw |= 0x40000000` when `cols == 2048`), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_bf16_gemv_small_pair_b8(
    const uint16_t* __restrict__ wa_bf16,
    const uint16_t* __restrict__ wb_bf16,
    const float* x,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int rows_a,
    int rows_b,
    int cols,
    int B_raw,
    int post_op_a,
    int post_op_b,
    int32_t* __restrict__ xq_out_opt,
    float* __restrict__ xsc_out_opt) {
    q4_pdl_wait();
    const bool r4m16 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = r4m16 ? (B_raw & 0x3FFFFFFF) : B_raw;
    const int cta_x = static_cast<int>(blockIdx.x);
    const int total_rows = rows_a + rows_b;

    if (r4m16 && cols == 2048) {
        // Issue #730 / #770: `4` output rows x `16` tokens (`4 x 4` sub-tiles) per CTA with L2-cached
        // `__ldg` weight reuse across `grid.y` waves (eliminates `ld.global.cs` L2 bypass at `B >= 32`, `100% 0-ULP`!).
        const int b_base = static_cast<int>(blockIdx.y) * 16;
        const int cnt_tot = B - b_base;
        if (cnt_tot <= 0) {
            q4_pdl_trigger();
            return;
        }
        const int n_q = ((cnt_tot + 7) >> 3) < 2 ? ((cnt_tot + 7) >> 3) : 2;
        if (xq_out_opt != nullptr && xsc_out_opt != nullptr && cta_x < (cols >> 7)) {
            const int wq = static_cast<int>(threadIdx.x >> 5);
            const int lq = static_cast<int>(threadIdx.x & 31);
            for (int tq = 0; tq < n_q; ++tq) {
                const int b0 = b_base + tq * 8;
                const int cnt = (B - b0 < 8) ? (B - b0) : 8;
                if (wq < cnt) {
                    const size_t tok = static_cast<size_t>(b0 + wq);
                    q4_quant_x128_warp_i8(
                        x + tok * cols,
                        cta_x,
                        lq,
                        xq_out_opt + tok * (cols >> 2),
                        xsc_out_opt + tok * (cols >> 7));
                }
            }
        }
        const int base_idx = cta_x * 4;
        if (base_idx >= total_rows) {
            q4_pdl_trigger();
            return;
        }
        const int tid = threadIdx.x;
        const bool reuse_w_l2 = (B > 16);
        uint4 wv[4];
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            const int idx = base_idx + r_i;
            if (idx < total_rows) {
                const bool is_b = (idx >= rows_a);
                const int r = is_b ? (idx - rows_a) : idx;
                const uint4* wp = reinterpret_cast<const uint4*>((is_b ? wb_bf16 : wa_bf16) + static_cast<size_t>(r) * cols) + tid;
                wv[r_i] = reuse_w_l2 ? __ldg(wp) : q4_ld_stream_u4(wp);
            } else {
                wv[r_i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __shared__ float s_w[4][4][8];
        const int w = tid >> 5;
        const int s4 = cols >> 2;
        const int n_sub = ((cnt_tot + 3) >> 2) < 4 ? ((cnt_tot + 3) >> 2) : 4;
        for (int tm = 0; tm < n_sub; ++tm) {
            const int b0 = b_base + tm * 4;
            const int cnt = (B - b0 < 4) ? (B - b0) : 4;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + tid * 2;
            float4 a0 = (0 < cnt) ? xp[0 * s4] : make_float4(0, 0, 0, 0);
            float4 a1 = (1 < cnt) ? xp[1 * s4] : make_float4(0, 0, 0, 0);
            float4 a2 = (2 < cnt) ? xp[2 * s4] : make_float4(0, 0, 0, 0);
            float4 a3 = (3 < cnt) ? xp[3 * s4] : make_float4(0, 0, 0, 0);
            float4 b0v = (0 < cnt) ? xp[0 * s4 + 1] : make_float4(0, 0, 0, 0);
            float4 b1v = (1 < cnt) ? xp[1 * s4 + 1] : make_float4(0, 0, 0, 0);
            float4 b2v = (2 < cnt) ? xp[2 * s4 + 1] : make_float4(0, 0, 0, 0);
            float4 b3v = (3 < cnt) ? xp[3 * s4 + 1] : make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int r_i = 0; r_i < 4; ++r_i) {
                const uint4 wr = wv[r_i];
                const float g0 = bf16_to_f32(wr.x & 0xFFFFu), g1 = bf16_to_f32(wr.x >> 16);
                const float g2 = bf16_to_f32(wr.y & 0xFFFFu), g3 = bf16_to_f32(wr.y >> 16);
                const float g4 = bf16_to_f32(wr.z & 0xFFFFu), g5 = bf16_to_f32(wr.z >> 16);
                const float g6 = bf16_to_f32(wr.w & 0xFFFFu), g7 = bf16_to_f32(wr.w >> 16);
                auto eval_one = [&](float4 av, float4 bv) -> float {
                    float ac = 0.0f;
                    ac = fmaf(g0, av.x, ac); ac = fmaf(g1, av.y, ac);
                    ac = fmaf(g2, av.z, ac); ac = fmaf(g3, av.w, ac);
                    ac = fmaf(g4, bv.x, ac); ac = fmaf(g5, bv.y, ac);
                    ac = fmaf(g6, bv.z, ac); ac = fmaf(g7, bv.w, ac);
                    return warp_sum(ac);
                };
                const float v0 = eval_one(a0, b0v);
                const float v1 = eval_one(a1, b1v);
                const float v2 = eval_one(a2, b2v);
                const float v3 = eval_one(a3, b3v);
                if ((tid & 31) == 0) {
                    s_w[r_i][0][w] = v0;
                    s_w[r_i][1][w] = v1;
                    s_w[r_i][2][w] = v2;
                    s_w[r_i][3][w] = v3;
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int sub = tid >> 2;
                const int u = tid & 3;
                const int idx = base_idx + sub;
                if (u < cnt && idx < total_rows) {
                    const bool is_b = (idx >= rows_a);
                    const int r = is_b ? (idx - rows_a) : idx;
                    const int rows = is_b ? rows_b : rows_a;
                    float* y = is_b ? yb : ya;
                    const int post_op = is_b ? post_op_b : post_op_a;
                    float tot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) tot += s_w[sub][u][i];
                    if (post_op == 1) tot = silu_f32(tot * 0.25f);
                    else if (post_op == 2) tot = sigmoid_f32(tot);
                    y[static_cast<size_t>(b0 + u) * rows + r] = tot;
                }
            }
            if (tm + 1 < n_sub) __syncthreads();
        }
        q4_pdl_trigger();
        return;
    }

    const int base_idx = cta_x * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) {
        q4_pdl_trigger();
        return;
    }
    if (xq_out_opt != nullptr && xsc_out_opt != nullptr && cta_x < (cols >> 7)) {
        const int wq = static_cast<int>(threadIdx.x >> 5);
        const int lq = static_cast<int>(threadIdx.x & 31);
        if (wq < cnt) {
            const size_t tok = static_cast<size_t>(b0 + wq);
            q4_quant_x128_warp_i8(
                x + tok * cols,
                cta_x,
                lq,
                xq_out_opt + tok * (cols >> 2),
                xsc_out_opt + tok * (cols >> 7));
        }
    }
    if (base_idx >= total_rows) {
        q4_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const uint4* wp0 = nullptr;
    const uint4* wp1 = nullptr;
    {
        const bool is_b0 = (base_idx >= rows_a);
        const int r0 = is_b0 ? (base_idx - rows_a) : base_idx;
        wp0 = reinterpret_cast<const uint4*>((is_b0 ? wb_bf16 : wa_bf16) + static_cast<size_t>(r0) * cols) + tid;
    }
    const bool has_r1 = (base_idx + 1 < total_rows);
    if (has_r1) {
        const int idx1 = base_idx + 1;
        const bool is_b1 = (idx1 >= rows_a);
        const int r1 = is_b1 ? (idx1 - rows_a) : idx1;
        wp1 = reinterpret_cast<const uint4*>((is_b1 ? wb_bf16 : wa_bf16) + static_cast<size_t>(r1) * cols) + tid;
    } else {
        wp1 = wp0;
    }

    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + tid * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    if (cnt == 8) {
        for (int i = tid; i < n8; i += 256, wp0 += 256, wp1 += 256, xp += 512) {
            const uint4 w0 = q4_ld_stream_u4(wp0);
            const uint4 w1 = has_r1 ? q4_ld_stream_u4(wp1) : make_uint4(0u, 0u, 0u, 0u);
            {
                const float g0 = bf16_to_f32(w0.x & 0xFFFFu), g1 = bf16_to_f32(w0.x >> 16);
                const float g2 = bf16_to_f32(w0.y & 0xFFFFu), g3 = bf16_to_f32(w0.y >> 16);
                const float h0 = bf16_to_f32(w1.x & 0xFFFFu), h1 = bf16_to_f32(w1.x >> 16);
                const float h2 = bf16_to_f32(w1.y & 0xFFFFu), h3 = bf16_to_f32(w1.y >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 a = xp[u * s4];
                    acc0[u] = fmaf(g0, a.x, acc0[u]); acc0[u] = fmaf(g1, a.y, acc0[u]);
                    acc0[u] = fmaf(g2, a.z, acc0[u]); acc0[u] = fmaf(g3, a.w, acc0[u]);
                    acc1[u] = fmaf(h0, a.x, acc1[u]); acc1[u] = fmaf(h1, a.y, acc1[u]);
                    acc1[u] = fmaf(h2, a.z, acc1[u]); acc1[u] = fmaf(h3, a.w, acc1[u]);
                }
            }
            {
                const float g0 = bf16_to_f32(w0.z & 0xFFFFu), g1 = bf16_to_f32(w0.z >> 16);
                const float g2 = bf16_to_f32(w0.w & 0xFFFFu), g3 = bf16_to_f32(w0.w >> 16);
                const float h0 = bf16_to_f32(w1.z & 0xFFFFu), h1 = bf16_to_f32(w1.z >> 16);
                const float h2 = bf16_to_f32(w1.w & 0xFFFFu), h3 = bf16_to_f32(w1.w >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 b = xp[u * s4 + 1];
                    acc0[u] = fmaf(g0, b.x, acc0[u]); acc0[u] = fmaf(g1, b.y, acc0[u]);
                    acc0[u] = fmaf(g2, b.z, acc0[u]); acc0[u] = fmaf(g3, b.w, acc0[u]);
                    acc1[u] = fmaf(h0, b.x, acc1[u]); acc1[u] = fmaf(h1, b.y, acc1[u]);
                    acc1[u] = fmaf(h2, b.z, acc1[u]); acc1[u] = fmaf(h3, b.w, acc1[u]);
                }
            }
        }
    } else {
        for (int i = tid; i < n8; i += 256, wp0 += 256, wp1 += 256, xp += 512) {
            const uint4 w0 = q4_ld_stream_u4(wp0);
            const uint4 w1 = has_r1 ? q4_ld_stream_u4(wp1) : make_uint4(0u, 0u, 0u, 0u);
            {
                const float g0 = bf16_to_f32(w0.x & 0xFFFFu), g1 = bf16_to_f32(w0.x >> 16);
                const float g2 = bf16_to_f32(w0.y & 0xFFFFu), g3 = bf16_to_f32(w0.y >> 16);
                const float h0 = bf16_to_f32(w1.x & 0xFFFFu), h1 = bf16_to_f32(w1.x >> 16);
                const float h2 = bf16_to_f32(w1.y & 0xFFFFu), h3 = bf16_to_f32(w1.y >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const float4 a = xp[u * s4];
                        acc0[u] = fmaf(g0, a.x, acc0[u]); acc0[u] = fmaf(g1, a.y, acc0[u]);
                        acc0[u] = fmaf(g2, a.z, acc0[u]); acc0[u] = fmaf(g3, a.w, acc0[u]);
                        acc1[u] = fmaf(h0, a.x, acc1[u]); acc1[u] = fmaf(h1, a.y, acc1[u]);
                        acc1[u] = fmaf(h2, a.z, acc1[u]); acc1[u] = fmaf(h3, a.w, acc1[u]);
                    }
                }
            }
            {
                const float g0 = bf16_to_f32(w0.z & 0xFFFFu), g1 = bf16_to_f32(w0.z >> 16);
                const float g2 = bf16_to_f32(w0.w & 0xFFFFu), g3 = bf16_to_f32(w0.w >> 16);
                const float h0 = bf16_to_f32(w1.z & 0xFFFFu), h1 = bf16_to_f32(w1.z >> 16);
                const float h2 = bf16_to_f32(w1.w & 0xFFFFu), h3 = bf16_to_f32(w1.w >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const float4 b = xp[u * s4 + 1];
                        acc0[u] = fmaf(g0, b.x, acc0[u]); acc0[u] = fmaf(g1, b.y, acc0[u]);
                        acc0[u] = fmaf(g2, b.z, acc0[u]); acc0[u] = fmaf(g3, b.w, acc0[u]);
                        acc1[u] = fmaf(h0, b.x, acc1[u]); acc1[u] = fmaf(h1, b.y, acc1[u]);
                        acc1[u] = fmaf(h2, b.z, acc1[u]); acc1[u] = fmaf(h3, b.w, acc1[u]);
                    }
                }
            }
        }
    }

    __shared__ float s_w[2][8][8];
    const int w = tid >> 5;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float v0 = warp_sum(acc0[u]);
            const float v1 = warp_sum(acc1[u]);
            if ((tid & 31) == 0) {
                s_w[0][u][w] = v0;
                s_w[1][u][w] = v1;
            }
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int sub = tid >> 3;
        const int u = tid & 7;
        const int idx = base_idx + sub;
        if (u < cnt && idx < total_rows) {
            const bool is_b = (idx >= rows_a);
            const int r = is_b ? (idx - rows_a) : idx;
            const int rows = is_b ? rows_b : rows_a;
            float* y = is_b ? yb : ya;
            const int post_op = is_b ? post_op_b : post_op_a;
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot += s_w[sub][u][i];
            if (post_op == 1) tot = silu_f32(tot * 0.25f);
            else if (post_op == 2) tot = sigmoid_f32(tot);
            y[static_cast<size_t>(b0 + u) * rows + r] = tot;
        }
    }
    q4_pdl_trigger();
}

// V4. Fused Shared-Expert Gate+Up+SwiGLU BF16 GEMV for `B` tokens (`0-ULP == q4_shared_gate_up_swiglu`).
// Eliminates 80 launches per verify window (`40 up_proj + 40 shared_swiglu`).
// Grid: `(rows, ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_shared_gate_up_swiglu_b8(
    const uint16_t* __restrict__ wg_bf16,
    const uint16_t* __restrict__ wu_bf16,
    const float* __restrict__ x,
    float* __restrict__ mid_out,
    int rows,
    int cols,
    int B) {
    const int r = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r >= rows || cnt <= 0) return;

    const int tid = threadIdx.x;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_bf16 + static_cast<size_t>(r) * cols);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_bf16 + static_cast<size_t>(r) * cols);
    const float* x_base = x + static_cast<size_t>(b0) * cols;
    const int n8 = cols >> 3;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n8; i += 256) {
        const uint4 gv = q4_ld_stream_u4(wg4 + i);
        const uint4 uv = q4_ld_stream_u4(wu4 + i);
        const float g0 = bf16_to_f32(gv.x & 0xFFFFu), g1 = bf16_to_f32(gv.x >> 16);
        const float g2 = bf16_to_f32(gv.y & 0xFFFFu), g3 = bf16_to_f32(gv.y >> 16);
        const float g4 = bf16_to_f32(gv.z & 0xFFFFu), g5 = bf16_to_f32(gv.z >> 16);
        const float g6 = bf16_to_f32(gv.w & 0xFFFFu), g7 = bf16_to_f32(gv.w >> 16);
        const float u0 = bf16_to_f32(uv.x & 0xFFFFu), u1 = bf16_to_f32(uv.x >> 16);
        const float u2 = bf16_to_f32(uv.y & 0xFFFFu), u3 = bf16_to_f32(uv.y >> 16);
        const float u4 = bf16_to_f32(uv.z & 0xFFFFu), u5 = bf16_to_f32(uv.z >> 16);
        const float u6 = bf16_to_f32(uv.w & 0xFFFFu), u7 = bf16_to_f32(uv.w >> 16);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                const float4* xu = reinterpret_cast<const float4*>(x_base + static_cast<size_t>(u) * cols);
                const float4 a = xu[i * 2 + 0], b = xu[i * 2 + 1];
                ag[u] = fmaf(g0, a.x, ag[u]); au[u] = fmaf(u0, a.x, au[u]);
                ag[u] = fmaf(g1, a.y, ag[u]); au[u] = fmaf(u1, a.y, au[u]);
                ag[u] = fmaf(g2, a.z, ag[u]); au[u] = fmaf(u2, a.z, au[u]);
                ag[u] = fmaf(g3, a.w, ag[u]); au[u] = fmaf(u3, a.w, au[u]);
                ag[u] = fmaf(g4, b.x, ag[u]); au[u] = fmaf(u4, b.x, au[u]);
                ag[u] = fmaf(g5, b.y, ag[u]); au[u] = fmaf(u5, b.y, au[u]);
                ag[u] = fmaf(g6, b.z, ag[u]); au[u] = fmaf(u6, b.z, au[u]);
                ag[u] = fmaf(g7, b.w, ag[u]); au[u] = fmaf(u7, b.w, au[u]);
            }
        }
    }

    __shared__ float sg[8][8], su[8][8];
    const int w = tid >> 5;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float vg = warp_sum(ag[u]);
            const float vu = warp_sum(au[u]);
            if ((tid & 31) == 0) { sg[u][w] = vg; su[u][w] = vu; }
        }
    }
    __syncthreads();
    if (tid < cnt) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tg += sg[tid][i]; tu += su[tid][i]; }
        mid_out[static_cast<size_t>(b0 + tid) * rows + r] = silu_f32(tg) * tu;
    }
}

// V5. 2-Row Register-Tiled High-Occupancy (`__launch_bounds__(256, 4)` -> `<= 64` regs, `32+ warps/SM`, `0 B` SMEM -> `120 KiB` L1!)
// Weight-Sharing Q8 GEMV (`0-ULP == q4_q8_gemv`, `STACK: 0`, consumes cached `q4_pf_q8_quant_act`).
// Grid: `(ceil(rows / 16), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_q8_gemv_b8(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const int32_t* __restrict__ x_q_i32, // [B, cols / 4]
    const float* __restrict__ x_sc,      // [B, cols / 128]
    float* __restrict__ y,               // [B, rows]
    int rows,
    int cols,
    int B,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r0 >= rows || cnt <= 0) return;

    const uint4* wp0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * cols);
    const uint4* wp1 = (r0 + 1 < rows) ? reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0 + 1) * cols) : wp0;
    const int n16 = cols >> 4;
    const int n_cb = cols >> 7;
    const int q_stride = cols >> 2;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane; i < n16; i += 32) {
        const uint4 w0 = q4_ld_stream_u4(wp0 + i);
        const uint4 w1 = q4_ld_stream_u4(wp1 + i);
        const int g = i >> 3;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                const uint4 xv = reinterpret_cast<const uint4*>(
                    x_q_i32 + static_cast<size_t>(b0 + u) * q_stride)[i];
                const float xs = x_sc[static_cast<size_t>(b0 + u) * n_cb + g];
                int32_t d0 = __dp4a(static_cast<int32_t>(w0.x), static_cast<int32_t>(xv.x), 0);
                d0 = __dp4a(static_cast<int32_t>(w0.y), static_cast<int32_t>(xv.y), d0);
                d0 = __dp4a(static_cast<int32_t>(w0.z), static_cast<int32_t>(xv.z), d0);
                d0 = __dp4a(static_cast<int32_t>(w0.w), static_cast<int32_t>(xv.w), d0);
                int32_t d1 = __dp4a(static_cast<int32_t>(w1.x), static_cast<int32_t>(xv.x), 0);
                d1 = __dp4a(static_cast<int32_t>(w1.y), static_cast<int32_t>(xv.y), d1);
                d1 = __dp4a(static_cast<int32_t>(w1.z), static_cast<int32_t>(xv.z), d1);
                d1 = __dp4a(static_cast<int32_t>(w1.w), static_cast<int32_t>(xv.w), d1);
                acc0[u] = fmaf(static_cast<float>(d0), xs, acc0[u]);
                acc1[u] = fmaf(static_cast<float>(d1), xs, acc1[u]);
            }
        }
    }
    auto fin = [&](float v, float sc) -> float {
        v *= sc;
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };
    const float sc0 = row_scales[r0];
    const float sc1 = (r0 + 1 < rows) ? row_scales[r0 + 1] : 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float s0 = warp_sum(acc0[u]);
            const float s1 = warp_sum(acc1[u]);
            if (lane == 0) {
                y[static_cast<size_t>(b0 + u) * rows + r0] = fin(s0, sc0);
                if (r0 + 1 < rows) y[static_cast<size_t>(b0 + u) * rows + r0 + 1] = fin(s1, sc1);
            }
        }
    }
}

// V6a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — Official FP8 (`0-ULP == q4_moe_fp8_up_swiglu`).
// Hardware `cvt.rn.f16x2.e4m3x2` + hoisted `x` pointers + dedicated `cnt == 1` (`72%`) & `cnt == 2` (`22%`) fast-paths!
// Reads each active expert's weights ONCE across up to 8 routed tokens (`Grid: (64, tile_slots)`, Block: `256`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_fp8_up_grouped(
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_sc,
    const float* __restrict__ x_f32,         // [B, 2048]
    const int* __restrict__ exp_offsets,     // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4MoeFf) return;

    auto dot16 = [&](const uint4& g, const uint4& u, const float4* x4, int i, float& pg, float& pu) {
        float g0, g1, g2, g3, u0, u1, u2, u3;
        pg = 0.0f; pu = 0.0f;
        {
            const float4 xv = x4[i * 4 + 0];
            fp8x4_e4m3_to_f32x4(g.x, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.x, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 1];
            fp8x4_e4m3_to_f32x4(g.y, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.y, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 2];
            fp8x4_e4m3_to_f32x4(g.z, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.z, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 3];
            fp8x4_e4m3_to_f32x4(g.w, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.w, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
    };

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
        const uint4* wg4 = reinterpret_cast<const uint4*>(gate_up_fp8 + base + static_cast<size_t>(r) * kQ4D);
        const uint4* wu4 = reinterpret_cast<const uint4*>(gate_up_fp8 + base + static_cast<size_t>(kQ4MoeFf + r) * kQ4D);
        const float* sc_g = gate_up_sc + (static_cast<size_t>(exp) * 8u + (r >> 7)) * 16u;
        const float* sc_u = gate_up_sc + (static_cast<size_t>(exp) * 8u + 4u + (r >> 7)) * 16u;

        if (end - beg == 1) {
            const int tok0 = exp_tok_idx[beg];
            const int sl0  = exp_slot_idx[beg];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i0 = lane + it * 64;
                const int i1 = i0 + 32;
                const uint4 g0 = q4_ld_stream_u4(wg4 + i0), u0 = q4_ld_stream_u4(wu4 + i0);
                const uint4 g1 = q4_ld_stream_u4(wg4 + i1), u1 = q4_ld_stream_u4(wu4 + i1);
                float pg, pu;
                dot16(g0, u0, x4_0, i0, pg, pu);
                ag0 = fmaf(pg, sc_g[i0 >> 3], ag0); au0 = fmaf(pu, sc_u[i0 >> 3], au0);
                dot16(g1, u1, x4_0, i1, pg, pu);
                ag0 = fmaf(pg, sc_g[i1 >> 3], ag0); au0 = fmaf(pu, sc_u[i1 >> 3], au0);
            }
            const float sg_tot = warp_sum(ag0);
            const float su_tot = warp_sum(au0);
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(sg_tot) * su_tot;
            }
            continue;
        }
        if (end - beg == 2) {
            const int tok0 = exp_tok_idx[beg], tok1 = exp_tok_idx[beg + 1];
            const int sl0  = exp_slot_idx[beg], sl1 = exp_slot_idx[beg + 1];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            const float4* x4_1 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok1) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int i = lane + it * 32;
                const float sg = sc_g[i >> 3], su = sc_u[i >> 3];
                const uint4 g = q4_ld_stream_u4(wg4 + i), u = q4_ld_stream_u4(wu4 + i);
                float pg, pu;
                dot16(g, u, x4_0, i, pg, pu);
                ag0 = fmaf(pg, sg, ag0); au0 = fmaf(pu, su, au0);
                dot16(g, u, x4_1, i, pg, pu);
                ag1 = fmaf(pg, sg, ag1); au1 = fmaf(pu, su, au1);
            }
            const float sg0 = warp_sum(ag0), su0 = warp_sum(au0);
            const float sg1 = warp_sum(ag1), su1 = warp_sum(au1);
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(sg0) * su0;
                mid_out[(static_cast<size_t>(tok1) * kQ4TopK + sl1) * kQ4MoeFf + r] = silu_f32(sg1) * su1;
            }
            continue;
        }

        for (int p0 = beg; p0 < end; p0 += 8) {
            const int cnt = (end - p0 < 8) ? (end - p0) : 8;
            const float4* x_ptrs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x_ptrs[j] = (j < cnt)
                    ? reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4D)
                    : nullptr;
            }
            float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = lane; i < (kQ4D >> 4); i += 32) {
                const int cb = i >> 3;
                const float sg = sc_g[cb];
                const float su = sc_u[cb];
                const uint4 g = q4_ld_stream_u4(wg4 + i);
                const uint4 u = q4_ld_stream_u4(wu4 + i);
                float gf0, gf1, gf2, gf3, gf4, gf5, gf6, gf7;
                float gf8, gf9, gfa, gfb, gfc, gfd, gfe, gff;
                float uf0, uf1, uf2, uf3, uf4, uf5, uf6, uf7;
                float uf8, uf9, ufa, ufb, ufc, ufd, ufe, uff;
                fp8x4_e4m3_to_f32x4(g.x, gf0, gf1, gf2, gf3); fp8x4_e4m3_to_f32x4(u.x, uf0, uf1, uf2, uf3);
                fp8x4_e4m3_to_f32x4(g.y, gf4, gf5, gf6, gf7); fp8x4_e4m3_to_f32x4(u.y, uf4, uf5, uf6, uf7);
                fp8x4_e4m3_to_f32x4(g.z, gf8, gf9, gfa, gfb); fp8x4_e4m3_to_f32x4(u.z, uf8, uf9, ufa, ufb);
                fp8x4_e4m3_to_f32x4(g.w, gfc, gfd, gfe, gff); fp8x4_e4m3_to_f32x4(u.w, ufc, ufd, ufe, uff);

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        const float4* x4 = x_ptrs[j];
                        const float4 x0 = x4[i * 4 + 0], x1 = x4[i * 4 + 1], x2 = x4[i * 4 + 2], x3 = x4[i * 4 + 3];
                        float pg = 0.0f, pu = 0.0f;
                        pg = fmaf(gf0, x0.x, pg); pu = fmaf(uf0, x0.x, pu);
                        pg = fmaf(gf1, x0.y, pg); pu = fmaf(uf1, x0.y, pu);
                        pg = fmaf(gf2, x0.z, pg); pu = fmaf(uf2, x0.z, pu);
                        pg = fmaf(gf3, x0.w, pg); pu = fmaf(uf3, x0.w, pu);
                        pg = fmaf(gf4, x1.x, pg); pu = fmaf(uf4, x1.x, pu);
                        pg = fmaf(gf5, x1.y, pg); pu = fmaf(uf5, x1.y, pu);
                        pg = fmaf(gf6, x1.z, pg); pu = fmaf(uf6, x1.z, pu);
                        pg = fmaf(gf7, x1.w, pg); pu = fmaf(uf7, x1.w, pu);
                        pg = fmaf(gf8, x2.x, pg); pu = fmaf(uf8, x2.x, pu);
                        pg = fmaf(gf9, x2.y, pg); pu = fmaf(uf9, x2.y, pu);
                        pg = fmaf(gfa, x2.z, pg); pu = fmaf(ufa, x2.z, pu);
                        pg = fmaf(gfb, x2.w, pg); pu = fmaf(ufb, x2.w, pu);
                        pg = fmaf(gfc, x3.x, pg); pu = fmaf(ufc, x3.x, pu);
                        pg = fmaf(gfd, x3.y, pg); pu = fmaf(ufd, x3.y, pu);
                        pg = fmaf(gfe, x3.z, pg); pu = fmaf(ufe, x3.z, pu);
                        pg = fmaf(gff, x3.w, pg); pu = fmaf(uff, x3.w, pu);
                        ag[j] = fmaf(pg, sg, ag[j]);
                        au[j] = fmaf(pu, su, au[j]);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < cnt) {
                    const float sg_tot = warp_sum(ag[j]);
                    const float su_tot = warp_sum(au[j]);
                    if (lane == 0) {
                        const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4TopK + exp_slot_idx[p0 + j];
                        mid_out[pair_idx * kQ4MoeFf + r] = silu_f32(sg_tot) * su_tot;
                    }
                }
            }
        }
    }
}

// V6b. Active-Expert-Grouped `0-ULP` Verify MoE Down — Official FP8 (`0-ULP == q4_moe_fp8_down_reduce`).
// Grid: `(256, tile_slots)`, Block: `256` (`8` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_fp8_down_grouped(
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_sc,
    const float* __restrict__ mid_in,        // [B, 8, 512]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4D) return;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const uint4 wv = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
            down_fp8 + (static_cast<size_t>(exp) * kQ4D + r) * kQ4MoeFf) + lane);
        const float s = down_sc[(static_cast<size_t>(exp) * 16u + (r >> 7)) * 4u + (lane >> 3)];
        float w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, wa, wb, wc, wd, we, wf;
        fp8x4_e4m3_to_f32x4(wv.x, w0, w1, w2, w3);
        fp8x4_e4m3_to_f32x4(wv.y, w4, w5, w6, w7);
        fp8x4_e4m3_to_f32x4(wv.z, w8, w9, wa, wb);
        fp8x4_e4m3_to_f32x4(wv.w, wc, wd, we, wf);

        for (int p = beg; p < end; ++p) {
            const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p]) * kQ4TopK + exp_slot_idx[p];
            const float4* x4 = reinterpret_cast<const float4*>(mid_in + pair_idx * kQ4MoeFf);
            const float4 x0 = x4[lane * 4 + 0], x1 = x4[lane * 4 + 1], x2 = x4[lane * 4 + 2], x3 = x4[lane * 4 + 3];
            float prod = 0.0f;
            prod = fmaf(w0, x0.x, prod); prod = fmaf(w1, x0.y, prod); prod = fmaf(w2, x0.z, prod); prod = fmaf(w3, x0.w, prod);
            prod = fmaf(w4, x1.x, prod); prod = fmaf(w5, x1.y, prod); prod = fmaf(w6, x1.z, prod); prod = fmaf(w7, x1.w, prod);
            prod = fmaf(w8, x2.x, prod); prod = fmaf(w9, x2.y, prod); prod = fmaf(wa, x2.z, prod); prod = fmaf(wb, x2.w, prod);
            prod = fmaf(wc, x3.x, prod); prod = fmaf(wd, x3.y, prod); prod = fmaf(we, x3.z, prod); prod = fmaf(wf, x3.w, prod);
            const float acc = warp_sum(prod * s);
            if (lane == 0) branch_part[pair_idx * kQ4D + r] = acc;
        }
    }
}

// V7a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — ModelOpt NVFP4 (`0-ULP == q4_moe_nvfp4_up_swiglu`, `#506` / `#524`).
// `0 B` SMEM (`128 KiB` L1!), `0` barriers, 2-token paired tail loop (`<= 64` regs -> `4 CTAs/SM = 32 warps/SM`, `STACK: 0`).
// Grid: `(64, max_tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_nvfp4_up_grouped(
    const uint8_t* __restrict__ gate_up_u8,
    const uint8_t* __restrict__ gate_up_sc,
    const float* __restrict__ gate_up_sc2,
    const float* __restrict__ x_f32,         // [B, 2048]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (static_cast<int>(blockIdx.y) >= total_tiles || r >= kQ4MoeFf) return;

    for (int ti = static_cast<int>(blockIdx.y); ti < total_tiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);
        if (beg >= end) continue;

        const size_t w_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
        const size_t s_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
        const uint2* wg2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r) * (kQ4D / 2));
        const uint2* wu2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 2));
        const uint8_t* sg_row = gate_up_sc + s_base + static_cast<size_t>(r) * (kQ4D / 16);
        const uint8_t* su_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 16);
        const float g_sc2 = gate_up_sc2[exp * 2 + 0];
        const float u_sc2 = gate_up_sc2[exp * 2 + 1];

        auto dot16_pair = [&](const uint2& gv, const uint2& uv, float sg, float su, const float4* x4, int blk, float& ag, float& au) {
            const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
            ag = fmaf(dot16_nvfp4_u2_f32(gv, x0, x1, x2, x3), sg, ag);
            au = fmaf(dot16_nvfp4_u2_f32(uv, x0, x1, x2, x3), su, au);
        };

        if (end - beg == 1) {
            const int tok0 = exp_tok_idx[beg], sl0 = exp_slot_idx[beg];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk), uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = fp8_e4m3_hw_f32(q4_ld_u8(sg_row, static_cast<size_t>(blk)));
                const float su = fp8_e4m3_hw_f32(q4_ld_u8(su_row, static_cast<size_t>(blk)));
                dot16_pair(gv, uv, sg, su, x4_0, blk, ag0, au0);
            }
            const float vg = warp_sum(ag0) * g_sc2, vu = warp_sum(au0) * u_sc2;
            if (lane == 0) mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(vg) * vu;
            continue;
        }
        for (int p0 = beg; p0 < end; p0 += 2) {
            const int tok0 = exp_tok_idx[p0];
            const int sl0  = exp_slot_idx[p0];
            const bool has1 = (p0 + 1 < end);
            const int tok1 = has1 ? exp_tok_idx[p0 + 1] : tok0;
            const int sl1  = has1 ? exp_slot_idx[p0 + 1] : sl0;
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            const float4* x4_1 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok1) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk);
                const uint2 uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = fp8_e4m3_hw_f32(q4_ld_u8(sg_row, static_cast<size_t>(blk)));
                const float su = fp8_e4m3_hw_f32(q4_ld_u8(su_row, static_cast<size_t>(blk)));
                dot16_pair(gv, uv, sg, su, x4_0, blk, ag0, au0);
                if (has1) dot16_pair(gv, uv, sg, su, x4_1, blk, ag1, au1);
            }
            const float vg0 = warp_sum(ag0) * g_sc2, vu0 = warp_sum(au0) * u_sc2;
            const float vg1 = warp_sum(ag1) * g_sc2, vu1 = warp_sum(au1) * u_sc2;
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(vg0) * vu0;
                if (has1) {
                    mid_out[(static_cast<size_t>(tok1) * kQ4TopK + sl1) * kQ4MoeFf + r] = silu_f32(vg1) * vu1;
                }
            }
        }
    }
}

// V7b. Active-Expert-Grouped `0-ULP` Verify MoE Down — ModelOpt NVFP4 (`0-ULP == q4_moe_nvfp4_down_reduce`, `#506` / `#524`).
// `0 B` SMEM (`128 KiB` full L1 cache!), `0` barriers, `4` rows/warp (`32` rows/CTA, `Block = 256`, `4 CTAs/SM = 32 warps/SM`, `STACK: 0`)!
// Grid: `(64, max_tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 3) q4_vf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ mid_in,        // [B, 8, 512]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 32 + warp * 4;
    if (static_cast<int>(blockIdx.y) >= total_tiles || r0 >= kQ4D) return;

    for (int ti = static_cast<int>(blockIdx.y); ti < total_tiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);
        if (beg >= end) continue;

        const size_t eb = static_cast<size_t>(exp) * kQ4D + r0;
        const uint2 dv0 = q4_ld_stream_u2(reinterpret_cast<const uint2*>(down_u8 + (eb + 0) * (kQ4MoeFf / 2)) + lane);
        const uint2 dv1 = q4_ld_stream_u2(reinterpret_cast<const uint2*>(down_u8 + (eb + 1) * (kQ4MoeFf / 2)) + lane);
        const uint2 dv2 = q4_ld_stream_u2(reinterpret_cast<const uint2*>(down_u8 + (eb + 2) * (kQ4MoeFf / 2)) + lane);
        const uint2 dv3 = q4_ld_stream_u2(reinterpret_cast<const uint2*>(down_u8 + (eb + 3) * (kQ4MoeFf / 2)) + lane);
        const float sd0 = fp8_e4m3_hw_f32(q4_ld_u8(down_sc + (eb + 0) * (kQ4MoeFf / 16), static_cast<size_t>(lane)));
        const float sd1 = fp8_e4m3_hw_f32(q4_ld_u8(down_sc + (eb + 1) * (kQ4MoeFf / 16), static_cast<size_t>(lane)));
        const float sd2 = fp8_e4m3_hw_f32(q4_ld_u8(down_sc + (eb + 2) * (kQ4MoeFf / 16), static_cast<size_t>(lane)));
        const float sd3 = fp8_e4m3_hw_f32(q4_ld_u8(down_sc + (eb + 3) * (kQ4MoeFf / 16), static_cast<size_t>(lane)));

        #pragma unroll 1
        for (int p = beg; p < end; ++p) {
            const size_t pair = static_cast<size_t>(exp_tok_idx[p]) * kQ4TopK + exp_slot_idx[p];
            const float4* mp = reinterpret_cast<const float4*>(mid_in + pair * kQ4MoeFf) + lane * 4;
            const float4 m0 = mp[0], m1 = mp[1], m2 = mp[2], m3 = mp[3];
            const float d0 = warp_sum(dot16_nvfp4_u2_f32(dv0, m0, m1, m2, m3) * sd0);
            const float d1 = warp_sum(dot16_nvfp4_u2_f32(dv1, m0, m1, m2, m3) * sd1);
            const float d2 = warp_sum(dot16_nvfp4_u2_f32(dv2, m0, m1, m2, m3) * sd2);
            const float d3 = warp_sum(dot16_nvfp4_u2_f32(dv3, m0, m1, m2, m3) * sd3);
            if (lane == 0) {
                *reinterpret_cast<float4*>(branch_part + pair * kQ4D + r0) = make_float4(d0, d1, d2, d3);
            }
        }
    }
}

// V7c. Fused Hyper-Connection `mix_up [4 * 2048, 256]` + `hc_mix4` (`0 B` SMEM, `0` barriers, `0-ULP` Exact, `#506`).
// Eliminates `81` `q4_hc_mix4` launches & `81 x 64 KiB/tok` HBM round-trips per step across Solo, MTP, and Verify!
// Grid: `(256, ceil(B / 8))`, Block: `256` (`8` warps = `8` output cols `d` per CTA, `128 KiB` L1 -> `4 CTAs/SM`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_hc_up_mix4_b8(
    const uint16_t* __restrict__ mix_up_bf16, // [8192, 256]
    const float* __restrict__ hc_low,         // [B, 256]
    const float* __restrict__ hc_normed,      // [B, 8192]
    float* __restrict__ out_x,                // [B, 2048]
    int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = static_cast<int>(blockIdx.x) * 8 + warp;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (d >= kQ4D || cnt <= 0) return;

    const float4* low_base = reinterpret_cast<const float4*>(hc_low + static_cast<size_t>(b0) * 256u) + lane * 2;
    const float* hn_base = hc_normed + static_cast<size_t>(b0) * kQ4HcD;
    float out[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = s * kQ4D + d;
        const uint4 w = q4_ld_stream_u4(
            reinterpret_cast<const uint4*>(mix_up_bf16 + static_cast<size_t>(r) * 256u) + lane);
        const float g0 = bf16_to_f32(w.x & 0xFFFFu), g1 = bf16_to_f32(w.x >> 16);
        const float g2 = bf16_to_f32(w.y & 0xFFFFu), g3 = bf16_to_f32(w.y >> 16);
        const float g4 = bf16_to_f32(w.z & 0xFFFFu), g5 = bf16_to_f32(w.z >> 16);
        const float g6 = bf16_to_f32(w.w & 0xFFFFu), g7 = bf16_to_f32(w.w >> 16);

        if (cnt == 1) {
            const float4 a = low_base[0], b = low_base[1];
            float acc = 0.0f;
            acc = fmaf(g0, a.x, acc); acc = fmaf(g1, a.y, acc); acc = fmaf(g2, a.z, acc); acc = fmaf(g3, a.w, acc);
            acc = fmaf(g4, b.x, acc); acc = fmaf(g5, b.y, acc); acc = fmaf(g6, b.z, acc); acc = fmaf(g7, b.w, acc);
            const float us = sigmoid_f32(warp_sum(acc));
            if (lane == 0) out[0] = fmaf(us, hn_base[r], out[0]);
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const float4 a = low_base[u * 64 + 0], b = low_base[u * 64 + 1];
                    float acc = 0.0f;
                    acc = fmaf(g0, a.x, acc); acc = fmaf(g1, a.y, acc); acc = fmaf(g2, a.z, acc); acc = fmaf(g3, a.w, acc);
                    acc = fmaf(g4, b.x, acc); acc = fmaf(g5, b.y, acc); acc = fmaf(g6, b.z, acc); acc = fmaf(g7, b.w, acc);
                    const float us = sigmoid_f32(warp_sum(acc));
                    if (lane == 0) out[u] = fmaf(us, hn_base[static_cast<size_t>(u) * kQ4HcD + r], out[u]);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                out_x[static_cast<size_t>(b0 + u) * kQ4D + d] = out[u] * 0.25f;
            }
        }
    }
}

// V8a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — FLIST v2 (Zero-Barrier + `cnt==1` + PDL, #768).
// Register-direct 16-row x 16-group (`256` threads, zero inner barriers!), `s_lut4[64][32]` preloaded before
// `q4_pdl_wait()`, and `cnt == 1` specialization to `q4_flist_dp4a_group128_t<1>` (halves dp4a + xq loads on C=4/DF2!).
// Grid: `(32, tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_flist_up_grouped(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,     // [B, 512]
    const float* __restrict__ x_scales,      // [B, 16]
    const uint8_t* __restrict__ lut256,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ mid_out) {           // [B, 8, 512]
    __shared__ uint32_t s_lut4[64][32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    #pragma unroll
    for (int kl = (tid >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    q4_pdl_wait();
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int row_in_cta = tid >> 4;         // 0..15
    const int g = tid & 15;                  // 0..15
    const int row_base = static_cast<int>(blockIdx.x) * 16;
    const int r = row_base + row_in_cta;
    if (ti_beg >= ti_end || row_base >= kQ4MoeFf) { q4_pdl_trigger(); return; }
    __syncthreads();

    const int rg = r;
    const int ru = kQ4MoeFf + r;
    auto finish_pair = [&](int32_t dg, int32_t du, float qg, float qu, float rsc_g, float rsc_u, int tok, int slot) {
        const float xsc = x_scales[static_cast<size_t>(tok) * 16 + g];
        float ag = static_cast<float>(dg) * qg * xsc;
        float au = static_cast<float>(du) * qu * xsc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ag += __shfl_xor_sync(0xffffffffu, ag, off);
            au += __shfl_xor_sync(0xffffffffu, au, off);
        }
        if (g == 0) {
            const size_t pair_idx = static_cast<size_t>(tok) * kQ4TopK + slot;
            mid_out[pair_idx * kQ4MoeFf + r] = silu_f32(ag * rsc_g) * (au * rsc_u);
        }
    };

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);
        if (end <= beg) continue;

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(rg) * 16u + g) * gw;
        const uint32_t* cu = w13_codes + exp_word_base + (static_cast<size_t>(ru) * 16u + g) * gw;
        const float qg = static_cast<float>(
            q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g));
        const float qu = static_cast<float>(
            q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g));
        const float rsc_g = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg];
        const float rsc_u = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru];

        for (int p0 = beg; p0 < end; p0 += 2) {
            const int cnt = (end - p0 < 2) ? (end - p0) : 2;
            const int tok0 = exp_tok_idx[p0];
            const uint4* xq0 = reinterpret_cast<const uint4*>(x_q_i32 + static_cast<size_t>(tok0) * 512 + g * 32);
            int32_t dg0, dg1, du0, du1, t2, t3;
            if (cnt == 1) {
                q4_flist_dp4a_group128_t<1>(cg, xq0, xq0, xq0, xq0, s_lut4, lane, half_bpw, dg0, dg1, t2, t3);
                q4_flist_dp4a_group128_t<1>(cu, xq0, xq0, xq0, xq0, s_lut4, lane, half_bpw, du0, du1, t2, t3);
                finish_pair(dg0, du0, qg, qu, rsc_g, rsc_u, tok0, exp_slot_idx[p0]);
            } else {
                const int tok1 = exp_tok_idx[p0 + 1];
                const uint4* xq1 = reinterpret_cast<const uint4*>(x_q_i32 + static_cast<size_t>(tok1) * 512 + g * 32);
                q4_flist_dp4a_group128_t<2>(cg, xq0, xq1, xq0, xq0, s_lut4, lane, half_bpw, dg0, dg1, t2, t3);
                q4_flist_dp4a_group128_t<2>(cu, xq0, xq1, xq0, xq0, s_lut4, lane, half_bpw, du0, du1, t2, t3);
                finish_pair(dg0, du0, qg, qu, rsc_g, rsc_u, tok0, exp_slot_idx[p0]);
                finish_pair(dg1, du1, qg, qu, rsc_g, rsc_u, tok1, exp_slot_idx[p0 + 1]);
            }
        }
    }
    q4_pdl_trigger();
}

// V8b. Active-Expert-Grouped `0-ULP` Verify MoE Down — FLIST v2 (Zero-Barrier + `cnt==1` + PDL, #768).
// Register-direct 64-row x 4-group (`256` threads, zero inner barriers!), `s_lut4[64][32]` preloaded before
// `q4_pdl_wait()`, and `cnt == 1` specialization to `q4_flist_dp4a_group128_t<1>`.
// Grid: `(32, tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_flist_down_grouped(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ mid_q_i32,   // [B * 8, 128]
    const float* __restrict__ mid_scales,    // [B * 8, 4]
    const uint8_t* __restrict__ lut256,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048]
    __shared__ uint32_t s_lut4[64][32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    #pragma unroll
    for (int kl = (tid >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    q4_pdl_wait();
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int row_in_cta = tid >> 2;         // 0..63
    const int g = tid & 3;                   // 0..3
    const int row_base = static_cast<int>(blockIdx.x) * 64;
    const int r = row_base + row_in_cta;
    if (ti_beg >= ti_end || row_base >= kQ4D) { q4_pdl_trigger(); return; }
    __syncthreads();

    auto finish_down = [&](int32_t dot, float q8, float rsc, size_t pair_idx) {
        const float msc = mid_scales[pair_idx * 4 + g];
        float a = static_cast<float>(dot) * q8 * msc;
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        if (g == 0) {
            branch_part[pair_idx * kQ4D + r] = a * rsc;
        }
    };

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);
        if (end <= beg) continue;

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(r) * 4u + g) * gw;
        const float q8 = static_cast<float>(
            q4_ld_u8(w2_u8_scales, (static_cast<size_t>(exp) * kQ4D + r) * 4u + g));
        const float rsc = w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];

        for (int p0 = beg; p0 < end; p0 += 2) {
            const int cnt = (end - p0 < 2) ? (end - p0) : 2;
            const size_t p0_idx = static_cast<size_t>(exp_tok_idx[p0]) * kQ4TopK + exp_slot_idx[p0];
            const uint4* mq0 = reinterpret_cast<const uint4*>(mid_q_i32 + p0_idx * 128 + g * 32);
            int32_t d0, d1, t2, t3;
            if (cnt == 1) {
                q4_flist_dp4a_group128_t<1>(cw, mq0, mq0, mq0, mq0, s_lut4, lane, half_bpw, d0, d1, t2, t3);
                finish_down(d0, q8, rsc, p0_idx);
            } else {
                const size_t p1_idx = static_cast<size_t>(exp_tok_idx[p0 + 1]) * kQ4TopK + exp_slot_idx[p0 + 1];
                const uint4* mq1 = reinterpret_cast<const uint4*>(mid_q_i32 + p1_idx * 128 + g * 32);
                q4_flist_dp4a_group128_t<2>(cw, mq0, mq1, mq0, mq0, s_lut4, lane, half_bpw, d0, d1, t2, t3);
                finish_down(d0, q8, rsc, p0_idx);
                finish_down(d1, q8, rsc, p1_idx);
            }
        }
    }
    q4_pdl_trigger();
}

// V9. Deterministic `k = 0..7` FMA MoE Branch Reducer (`0-ULP == q4_moe_{fp8,nvfp4,flist}_down_reduce`).
// Grid: `(8, B)`, Block: `256` (`8 * 256 = 2048` cols).
template <bool USE_LUT>
__device__ __forceinline__ void q4_vf_moe_reduce8_shared_impl(
    const float* branch_part,                // [B, 8, 2048] (PDL upstream: no __restrict__)
    const float* top8_w,                     // [B, 8]
    const int* top8_ids,                     // [B, 8] (used when `down_sc2 != nullptr`)
    const float* __restrict__ down_sc2,      // [256 or pool_cap] or nullptr
    const float* sh_out,                     // [B, 2048]
    const float* sh_gate,                    // [B]
    float* __restrict__ branch_out,          // [B, 2048]
    const int* __restrict__ slot_lut) {      // [256] when `USE_LUT`, else nullptr
    const int t = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (r >= kQ4D) {
        q4_pdl_wait();
        q4_pdl_trigger();
        return;
    }

    // Issue #741 (Track 1): Preload all routing weights, down_sc2, and shared-expert
    // outputs (produced BEFORE `moe_down`) prior to `q4_pdl_wait()`, overlapping DRAM
    // reads with the tail of `moe_down` (`100% 0-ULP` exact `k = 0..7` FMA order!).
    float w_reg[kQ4TopK];
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        float w_k = top8_w[t * kQ4TopK + k];
        if (down_sc2 != nullptr) {
            int eid = top8_ids[t * kQ4TopK + k];
            if constexpr (USE_LUT) {
                eid = slot_lut[eid];
            }
            w_k *= down_sc2[eid];
        }
        w_reg[k] = w_k;
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + r;
    const float sh_g = sigmoid_f32(sh_gate[t]);
    const float sh_v = sh_out[idx];

    q4_pdl_wait();

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const float ak = branch_part[(static_cast<size_t>(t) * kQ4TopK + k) * kQ4D + r];
        total = fmaf(w_reg[k], ak, total);
    }
    const float out_v = fmaf(sh_g, sh_v, total);
    q4_pdl_trigger();
    branch_out[idx] = out_v;
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_reduce8_shared(
    const float* branch_part,
    const float* top8_w,
    const int* top8_ids,
    const float* __restrict__ down_sc2,
    const float* sh_out,
    const float* sh_gate,
    float* __restrict__ branch_out) {
    q4_vf_moe_reduce8_shared_impl<false>(
        branch_part, top8_w, top8_ids, down_sc2, sh_out, sh_gate, branch_out, nullptr);
}

// Unified-cache variant (`#1219`): indexes `down_sc2` via `slot_lut[orig_id]` so `b >= 2`
// grouped MXFP4 skips per-layer CPU remapping and `remapped_ids` H2D completely.
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_reduce8_shared_lut(
    const float* branch_part,
    const float* top8_w,
    const int* top8_ids,
    const float* __restrict__ down_sc2,
    const float* sh_out,
    const float* sh_gate,
    float* __restrict__ branch_out,
    const int* __restrict__ slot_lut) {
    q4_vf_moe_reduce8_shared_impl<true>(
        branch_part, top8_w, top8_ids, down_sc2, sh_out, sh_gate, branch_out, slot_lut);
}

// Packed `uint32_t` vocabulary allow-bitset masking (`Issue #498` / `GrammarBitset.lean`).
// Grid: `(970, rows)` (`970 * 256 = 248,320 == kQ4Vocab`), Block: `256`, `STACK: 0`.
// Sets disallowed tokens (`bit == 0`) to `-INFINITY` while preserving allowed tokens `0-ULP`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_mask_logits_allow_bitset(
    float* __restrict__ logits,              // [rows, 248320]
    const uint32_t* __restrict__ allow_words // [7760]
) {
    const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (v >= kQ4Vocab) return;
    const uint32_t w = allow_words[v >> 5];
    if (((w >> (v & 31)) & 1u) == 0u) {
        logits[static_cast<size_t>(blockIdx.y) * kQ4Vocab + v] = __uint_as_float(0xFF800000u);
    }
}

// ============================================================================
// Phase 7 (v2.7.0 / #506): Qwen4 `0-ULP` Certified `NVFP4` Proxy Greedy LM Head
// ============================================================================
// Self-contained inside `ModelDomain::Qwen4` (`0-ULP` non-interfering with `Inkling-2` & `Qwen3.8`).
// Prunes `>99.98%` of `248,320 x 2,048` BF16 `lm_head` rows via `mxf4nvf4.m16n8k64` Tensor Core
// proxy + outward-rounded IEEE-754 Cauchy-Schwarz bounds (`CertifiedHead.lean`), then evaluates
// surviving rows with the exact `q4_bf16_gemv` warp reduction (`0-ULP` bit-for-bit identical).

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) || (__CUDA_ARCH__ == 1210 && (defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))))
#define Q4_CH_HAS_SM120_BLOCKSCALE 1
#else
#define Q4_CH_HAS_SM120_BLOCKSCALE 0
#endif

namespace q4_cert_head {

static constexpr uint32_t kQ4ChMaxSuspects = 16384u;
static constexpr int kQ4ChNb16 = kQ4D >> 4;       // 128
static constexpr int kQ4ChN64  = kQ4D >> 6;       // 32
static constexpr int kQ4ChVTiles16 = kQ4Vocab >> 4; // 15520 (exact: 15520 * 16 == 248320)

__device__ __forceinline__ float add_ru(float a, float b) {
    float r;
    asm("add.rp.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sub_ru(float a, float b) {
    float r;
    asm("sub.rp.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sub_rd(float a, float b) {
    float r;
    asm("sub.rm.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_ru(float a, float b) {
    float r;
    asm("mul.rp.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_rd(float a, float b) {
    float r;
    asm("mul.rm.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fma_ru(float a, float b, float c) {
    float r;
    asm("fma.rp.f32 %0, %1, %2, %3;\n" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float pos_inf() { return __uint_as_float(0x7F800000u); }
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }

__device__ __forceinline__ float sqrt_up_certified(float s) {
    if (!(s >= 0.0f)) return pos_inf();
    if (s == 0.0f) return 0.0f;
    if (!(s < 3.402823e38f)) return pos_inf();
    const float s_eff = (s < 1.0e-36f) ? 1.0e-36f : s;
    float y;
    asm("sqrt.approx.f32 %0, %1;\n" : "=f"(y) : "f"(s_eff));
    if (!(y > 0.0f)) y = 1.0e-18f;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        if (mul_rd(y, y) >= s_eff) return y;
        const uint32_t u = __float_as_uint(y);
        if (u >= 0x7F7FFFFFu) return pos_inf();
        y = __uint_as_float(u + 1u);
    }
    return (mul_rd(y, y) >= s_eff) ? y : pos_inf();
}

__device__ __forceinline__ float warp_sum_ru(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = add_ru(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_float(uint32_t ord) {
    const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (~ord);
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t pack_lex_key(float score, int32_t id) {
    if (!(score == score)) return 0ULL;
    const uint64_t hi = static_cast<uint64_t>(float_to_ord_u32(score));
    const uint64_t lo = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
    return (hi << 32) | lo;
}

__device__ __forceinline__ int32_t unpack_lex_id(uint64_t key) {
    if (key == 0ULL) return 0;
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

template <typename T>
__device__ __forceinline__ const T* pdl_in(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

template <typename T>
__device__ __forceinline__ T* pdl_in_mut(T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

__device__ __forceinline__ float ue4m3_to_f32(uint32_t b) {
    b &= 0x7Fu;
    if (b == 0u || b == 0x7Fu) return 0.0f;
    if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
    return __uint_as_float((b + (120u << 3)) << 20);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_clamped(float x) {
    if (!(x > 0.0f)) return 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(pair) : "f"(x), "f"(0.0f));
    const uint32_t raw = static_cast<uint32_t>(pair & 0x7Fu);
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#else
    if (x >= 448.0f) return 0x7Eu;
    const uint32_t bits = __float_as_uint(x);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -6) {
        const float scaled = x * 512.0f;
        const uint32_t q = static_cast<uint32_t>(rintf(scaled));
        return static_cast<uint8_t>(q > 7u ? 8u : q);
    }
    const uint32_t round_bit = (mant >> 19) & 1u;
    const uint32_t sticky = (mant & 0x7FFFFu) != 0u ? 1u : 0u;
    uint32_t m3 = mant >> 20;
    uint32_t e4 = static_cast<uint32_t>(exp + 7);
    if (round_bit && (sticky || (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) { m3 = 0u; e4 += 1u; }
    }
    const uint32_t raw = (e4 << 3) | m3;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#endif
}

__device__ __forceinline__ uint32_t f32_to_e2m1_sw(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return sgn | m;
}

__device__ __forceinline__ uint2 pack_e2m1_sub16(const float (&x)[16], float inv) {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint16_t c0, c1;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
            : "=h"(c0) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
            : "=h"(c1) : "f"(x[j + 4] * inv), "f"(x[j + 12] * inv));
        w0 |= static_cast<uint32_t>(c0 & 0xFFu) << (8 * j);
        w1 |= static_cast<uint32_t>(c1 & 0xFFu) << (8 * j);
    }
#else
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = f32_to_e2m1_sw(x[j] * inv) | (f32_to_e2m1_sw(x[j + 8] * inv) << 4);
        const uint32_t b1 = f32_to_e2m1_sw(x[j + 4] * inv) | (f32_to_e2m1_sw(x[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
#endif
    return make_uint2(w0, w1);
}

__device__ __forceinline__ float unpack_e2m1_elem(uint2 pk, int idx) {
    const int j = idx & 3;
    const uint32_t word = (idx & 4) ? pk.y : pk.x;
    const uint32_t byte_v = (word >> (8 * j)) & 0xFFu;
    const uint32_t code = (idx & 8) ? (byte_v >> 4) : (byte_v & 0xFu);
    return nvfp4_e2m1_prmt_f32(code);
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&c)[4],
    uint4 wa,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb,
    const uint32_t* sm_x_stage_u32,
    const uint2* sm_x_sc_stage,
    int nt,
    int u,
    int lane) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    (void)sm_x_stage_u32; (void)sm_x_sc_stage; (void)nt; (void)u; (void)lane;
    constexpr unsigned short kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(wa.x), "r"(wa.y), "r"(wa.z), "r"(wa.w),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#else
    (void)b0; (void)b1; (void)sfb;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tc0 = nt * 8 + 2 * t;
    const int tc1 = tc0 + 1;
    const uint32_t sfa_r0 = __shfl_sync(0xFFFFFFFFu, sfa, 4 * g + 0);
    const uint32_t sfa_r1 = __shfl_sync(0xFFFFFFFFu, sfa, 4 * g + 1);
    const uint32_t sfb_c0 = (u == 0) ? sm_x_sc_stage[tc0].x : sm_x_sc_stage[tc0].y;
    const uint32_t sfb_c1 = (u == 0) ? sm_x_sc_stage[tc1].x : sm_x_sc_stage[tc1].y;
    const uint32_t* x0 = sm_x_stage_u32 + tc0 * 16 + u * 8;
    const uint32_t* x1 = sm_x_stage_u32 + tc1 * 16 + u * 8;

    uint32_t w_r0[8], w_r1[8];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        w_r0[sub]     = __shfl_sync(0xFFFFFFFFu, wa.x, 4 * g + sub);
        w_r1[sub]     = __shfl_sync(0xFFFFFFFFu, wa.y, 4 * g + sub);
        w_r0[4 + sub] = __shfl_sync(0xFFFFFFFFu, wa.z, 4 * g + sub);
        w_r1[4 + sub] = __shfl_sync(0xFFFFFFFFu, wa.w, 4 * g + sub);
    }

    auto dot64 = [&](const uint32_t (&wr)[8], const uint32_t* xr, uint32_t ws4, uint32_t xs4) -> float {
        float acc = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float ws = ue4m3_to_f32((ws4 >> (8 * sb)) & 0x7Fu);
            const float xs = ue4m3_to_f32((xs4 >> (8 * sb)) & 0x7Fu);
            const uint2 wpk = make_uint2(wr[2 * sb], wr[2 * sb + 1]);
            const uint2 xpk = make_uint2(xr[2 * sb], xr[2 * sb + 1]);
            float sub_s = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                sub_s += unpack_e2m1_elem(wpk, e) * unpack_e2m1_elem(xpk, e);
            }
            acc += sub_s * (ws * xs);
        }
        return acc;
    };
    c[0] += dot64(w_r0, x0, sfa_r0, sfb_c0);
    c[1] += dot64(w_r0, x1, sfa_r0, sfb_c1);
    c[2] += dot64(w_r1, x0, sfa_r1, sfb_c0);
    c[3] += dot64(w_r1, x1, sfa_r1, sfb_c1);
#endif
}

// Decodes 16 BF16 weights of row `v`, sub-block `b16` (`16` cols) equilibrated by exact `2^{e_j}`.
__device__ __forceinline__ void load_bf16_sub16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ chan_scale,
    int32_t v,
    int32_t b16,
    float (&w_mid)[16],
    float (&w_lo)[16],
    float (&w_hi)[16],
    float (&r_mag)[16]) {
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(v) * kQ4D) + b16 * 2;
    const uint4 u0 = w4[0];
    const uint4 u1 = w4[1];
    const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const float* cs = chan_scale + b16 * 16;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float f0 = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float f1 = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16));
        const float d0 = cs[2 * w + 0];
        const float d1 = cs[2 * w + 1];
        const float a0 = mul_rd(f0, d0), b0 = mul_ru(f0, d0);
        const float a1 = mul_rd(f1, d1), b1 = mul_ru(f1, d1);
        w_lo[2 * w + 0] = (a0 < b0) ? a0 : b0;
        w_hi[2 * w + 0] = (a0 < b0) ? b0 : a0;
        w_mid[2 * w + 0] = __fmul_rn(f0, d0);
        r_mag[2 * w + 0] = fmaxf(fabsf(w_lo[2 * w + 0]), fabsf(w_hi[2 * w + 0]));

        w_lo[2 * w + 1] = (a1 < b1) ? a1 : b1;
        w_hi[2 * w + 1] = (a1 < b1) ? b1 : a1;
        w_mid[2 * w + 1] = __fmul_rn(f1, d1);
        r_mag[2 * w + 1] = fmaxf(fabsf(w_lo[2 * w + 1]), fabsf(w_hi[2 * w + 1]));
    }
}

// Exact `0-ULP` row evaluator matching `q4_bf16_gemv` & `q4_bf16_gemv_b8` bit-for-bit!
__device__ __forceinline__ float eval_exact_row_warp(
    const uint16_t* __restrict__ w_bf16,
    int32_t v,
    const float4* __restrict__ sm_x4, // [512]
    int lane) {
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(v) * kQ4D);
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int i = lane + it * 32;
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const float4 xv0 = sm_x4[i * 2 + 0];
        const float4 xv1 = sm_x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
    }
    return warp_sum(acc);
}

// Issue #806: Eligibility predicate (`allow[v] && v != forbid_id`) & `-inf`-safe lex key
// matching `q4_argmax_vocab` (`v > -inf` strictly required to beat initial `(-inf, 0)`).
__device__ __forceinline__ bool is_eligible_tok(
    int32_t v,
    const uint32_t* __restrict__ allow_bitset,
    int32_t forbid_id) {
    if (v == forbid_id) return false;
    const uint32_t word = __ldg(allow_bitset + (static_cast<uint32_t>(v) >> 5));
    return ((word >> (static_cast<uint32_t>(v) & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ uint64_t pack_lex_key_gt_neginf(float score, int32_t id) {
    if (!(score > neg_inf())) return 0ULL;
    return pack_lex_key(score, id);
}

} // namespace q4_cert_head

// CH1. Load-Time GPU Calibration (`[248320, 2048]` BF16 -> pre-swizzled NVFP4 + outward `(B_v, P_v)`).
// Grid: `(15520, 1)`, Block: `256` (`8` warps = `16` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_calibrate_nvfp4(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ chan_scale,
    uint4* __restrict__ out_proxy_w_u128,
    uint32_t* __restrict__ out_proxy_sc_u32,
    float* __restrict__ out_row_scale,
    float2* __restrict__ out_bounds,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ uint2 sm_raw[16][32];  // 4,096 B
    __shared__ uint32_t sm_sc[16][8]; //   512 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile16 = static_cast<int>(blockIdx.x);

    if (fault_mode == 1 && tile16 == 0) {
        if (tid == 0) out_row_scale[kQ4Vocab + 16384] = 1.0f;
        return;
    }
    if (tile16 >= kQ4ChVTiles16) return;

    float row_sc_pair[2] = {0.0f, 0.0f};
    float inv_g_pair[2] = {0.0f, 0.0f};
    float err_sq[2] = {0.0f, 0.0f};
    float proxy_sq[2] = {0.0f, 0.0f};
    float r_sq[2] = {0.0f, 0.0f};
    bool bad_row[2] = {false, false};

    #pragma unroll
    for (int sub_r = 0; sub_r < 2; ++sub_r) {
        const int r = warp_id * 2 + sub_r;
        const int v = tile16 * 16 + r;
        float amax = 0.0f;
        for (int b16 = lane; b16 < kQ4ChNb16; b16 += 32) {
            float w_mid[16], w_lo[16], w_hi[16], r_mag[16];
            load_bf16_sub16(w_bf16, chan_scale, v, b16, w_mid, w_lo, w_hi, r_mag);
            #pragma unroll
            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(w_mid[j]));
        }
        amax = warp_max(amax);
        if (!(amax < 3.4e38f)) {
            bad_row[sub_r] = true;
        } else {
            const float g = amax * (1.0f / 2688.0f);
            row_sc_pair[sub_r] = g;
            inv_g_pair[sub_r] = (g > 0.0f) ? ptx_rcp(g) : 0.0f;
        }
        if (lane == 0) out_row_scale[v] = row_sc_pair[sub_r];
    }

    for (int ks_base = 0; ks_base < kQ4ChN64; ks_base += 8) {
        #pragma unroll
        for (int sub_r = 0; sub_r < 2; ++sub_r) {
            const int r = warp_id * 2 + sub_r;
            const int v = tile16 * 16 + r;
            uint2 best_pk = make_uint2(0u, 0u);
            uint32_t best_sb = 0u;

            if (!bad_row[sub_r]) {
                const int b16 = ks_base * 4 + lane;
                float w_mid[16], w_lo[16], w_hi[16], r_mag[16];
                load_bf16_sub16(w_bf16, chan_scale, v, b16, w_mid, w_lo, w_hi, r_mag);
                float bm = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    bm = fmaxf(bm, fabsf(w_mid[j]));
                    r_sq[sub_r] = fma_ru(r_mag[j], r_mag[j], r_sq[sub_r]);
                }
                const float g_row = row_sc_pair[sub_r];
                const uint8_t sb_center = f32_to_ue4m3_clamped(bm * inv_g_pair[sub_r] * (1.0f / 6.0f));
                float best_mse = pos_inf();

                #pragma unroll
                for (int delta = -2; delta <= 2; ++delta) {
                    int cand_i = static_cast<int>(sb_center) + delta;
                    if (cand_i < 0) cand_i = 0;
                    if (cand_i > 0x7E) cand_i = 0x7E;
                    const uint32_t cand_sb = static_cast<uint32_t>(cand_i);
                    const float sd = ue4m3_to_f32(cand_sb) * g_row;
                    const float inv_sd = (sd > 0.0f) ? ptx_rcp(sd) : 0.0f;
                    const uint2 pk = pack_e2m1_sub16(w_mid, inv_sd);
                    float mse = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float diff = w_mid[j] - unpack_e2m1_elem(pk, j) * sd;
                        mse = fmaf(diff, diff, mse);
                    }
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_pk = pk;
                        best_sb = cand_sb;
                    }
                }

                const float ws_exact = ue4m3_to_f32(best_sb);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float prod_exact = unpack_e2m1_elem(best_pk, j) * ws_exact;
                    const float wh_a = mul_rd(prod_exact, g_row);
                    const float wh_b = mul_ru(prod_exact, g_row);
                    const float wh_lo = (wh_a < wh_b) ? wh_a : wh_b;
                    const float wh_hi = (wh_a < wh_b) ? wh_b : wh_a;
                    const float wh_mag = fmaxf(fabsf(wh_lo), fabsf(wh_hi));
                    proxy_sq[sub_r] = fma_ru(wh_mag, wh_mag, proxy_sq[sub_r]);

                    const float d_lo = sub_rd(w_lo[j], wh_hi);
                    const float d_hi = sub_ru(w_hi[j], wh_lo);
                    const float abs_d = fmaxf(fabsf(d_lo), fabsf(d_hi));
                    err_sq[sub_r] = fma_ru(abs_d, abs_d, err_sq[sub_r]);
                }
            }

            sm_raw[r][lane] = best_pk;
            uint32_t packed_sc = best_sb | (__shfl_xor_sync(0xFFFFFFFFu, best_sb, 1) << 8);
            packed_sc |= __shfl_xor_sync(0xFFFFFFFFu, packed_sc, 2) << 16;
            if ((lane & 3) == 0) sm_sc[r][lane >> 2] = packed_sc;
        }
        __syncthreads();

        const int ks64 = ks_base + warp_id;
        const int g = lane >> 2;
        const int t = lane & 3;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_raw[g][warp_id * 4]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sm_raw[g + 8][warp_id * 4]);
        const size_t base_idx = static_cast<size_t>(tile16) * kQ4ChN64 + ks64;
        out_proxy_w_u128[base_idx * 32u + lane] = make_uint4(p0[t], p1[t], p0[4 + t], p1[4 + t]);
        if (lane < 16) out_proxy_sc_u32[base_idx * 16u + lane] = sm_sc[lane][warp_id];
        __syncthreads();
    }

    #pragma unroll
    for (int sub_r = 0; sub_r < 2; ++sub_r) {
        const int r = warp_id * 2 + sub_r;
        const int v = tile16 * 16 + r;
        const float e_tot = warp_sum_ru(err_sq[sub_r]);
        const float p_tot = warp_sum_ru(proxy_sq[sub_r]);
        const float r_tot = warp_sum_ru(r_sq[sub_r]);
        if (lane == 0) {
            if (bad_row[sub_r]) {
                out_bounds[v] = make_float2(pos_inf(), pos_inf());
            } else {
                const float err_norm = sqrt_up_certified(e_tot);
                const float P_v = sqrt_up_certified(p_tot);
                const float R_v = sqrt_up_certified(r_tot);
                const float round_margin = fma_ru(7.6293945e-6f, R_v, mul_ru(6.1035156e-5f, P_v));
                const float B_v = add_ru(err_norm, round_margin);
                out_bounds[v] = make_float2(B_v, P_v);
            }
        }
    }
}

// CH2. Stage 0: 2-Term NVFP4 Activation Quantization + Certified `(nu, delta)` (`M <= 16`).
// Grid: `(M, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_prep_act_nvfp4(
    const float* x_f32,
    const float* __restrict__ inv_chan_scale,
    uint2* __restrict__ out_x_codes_u64,
    uint2* __restrict__ out_x_sc_u64,
    float* __restrict__ out_x_gs,
    float2* __restrict__ out_nu_delta,
    uint64_t* __restrict__ proxy_best_u64,
    int32_t* __restrict__ suspect_count,
    int32_t* __restrict__ retired_ctas,
    int32_t M,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float sm_wmax[8];
    __shared__ float sm_nu[8];
    __shared__ float sm_dl[8];
    __shared__ float sm_gtok[2];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 2 && m == 0) {
        if (tid == 0) out_x_gs[M + 16384] = 1.0f;
        return;
    }

    if (tid == 0) {
        proxy_best_u64[m] = 0ULL;
        suspect_count[m] = 0;
        retired_ctas[m] = 0;
    }

    x_f32 = pdl_in(x_f32);

    float xp[16];
    float bm = 0.0f;
    if (tid < kQ4ChNb16) {
        const float* ics = inv_chan_scale + tid * 16;
        const float4* x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2) + tid * 4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = x4[q];
            xp[4 * q + 0] = v.x * ics[4 * q + 0];
            xp[4 * q + 1] = v.y * ics[4 * q + 1];
            xp[4 * q + 2] = v.z * ics[4 * q + 2];
            xp[4 * q + 3] = v.w * ics[4 * q + 3];
            bm = fmaxf(bm, fmaxf(fmaxf(fabsf(xp[4 * q + 0]), fabsf(xp[4 * q + 1])),
                                 fmaxf(fabsf(xp[4 * q + 2]), fabsf(xp[4 * q + 3]))));
        }
    }

    const float wmax = warp_max(bm);
    if (lane == 0) sm_wmax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float amax = (lane < 8) ? sm_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            const bool finite_ok = (amax >= 0.0f) && (amax < 3.4e38f);
            const float g_tok = finite_ok ? (amax * (1.0f / 2688.0f)) : 0.0f;
            out_x_gs[m] = g_tok;
            sm_gtok[0] = finite_ok ? g_tok : -1.0f;
            sm_gtok[1] = (g_tok > 0.0f) ? ptx_rcp(g_tok) : 0.0f;
        }
    }
    __syncthreads();

    const float g_flag = sm_gtok[0];
    const float g_tok = (g_flag >= 0.0f) ? g_flag : 0.0f;
    const float inv_g = sm_gtok[1];

    uint32_t sb0_u = 0u;
    uint32_t sb1_u = 0u;
    float nu_sq = 0.0f;
    float dl_sq = 0.0f;

    if (tid < kQ4ChNb16) {
        const uint8_t sb0 = f32_to_ue4m3_clamped(bm * inv_g * (1.0f / 6.0f));
        const float u0_exact = ue4m3_to_f32(sb0);
        const float sd0 = u0_exact * g_tok;
        const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
        const uint2 w0 = pack_e2m1_sub16(xp, inv0);

        float rem[16];
        float m2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            rem[j] = xp[j] - unpack_e2m1_elem(w0, j) * sd0;
            m2 = fmaxf(m2, fabsf(rem[j]));
        }

        const uint8_t sb1 = f32_to_ue4m3_clamped(m2 * inv_g * (1.0f / 6.0f));
        const float u1_exact = ue4m3_to_f32(sb1);
        const float sd1 = u1_exact * g_tok;
        const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
        const uint2 w1 = pack_e2m1_sub16(rem, inv1);

        uint2* row_codes = out_x_codes_u64 + static_cast<size_t>(m) * (2 * kQ4ChNb16);
        const int ks64 = tid >> 2;
        const int sub4 = tid & 3;
        row_codes[(2 * ks64) * 4 + sub4] = w0;
        row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;
        sb0_u = sb0;
        sb1_u = sb1;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float p0_ex = unpack_e2m1_elem(w0, j) * u0_exact;
            const float p1_ex = unpack_e2m1_elem(w1, j) * u1_exact;
            const float t0_a = mul_rd(p0_ex, g_tok), t0_b = mul_ru(p0_ex, g_tok);
            const float t1_a = mul_rd(p1_ex, g_tok), t1_b = mul_ru(p1_ex, g_tok);
            const float t0_lo = (t0_a < t0_b) ? t0_a : t0_b;
            const float t0_hi = (t0_a < t0_b) ? t0_b : t0_a;
            const float t1_lo = (t1_a < t1_b) ? t1_a : t1_b;
            const float t1_hi = (t1_a < t1_b) ? t1_b : t1_a;

            const float tilde_lo = sub_rd(t0_lo, -t1_lo);
            const float tilde_hi = add_ru(t0_hi, t1_hi);
            const float err_lo = sub_rd(xp[j], tilde_hi);
            const float err_hi = sub_ru(xp[j], tilde_lo);
            const float abs_err = fmaxf(fabsf(err_lo), fabsf(err_hi));
            dl_sq = fma_ru(abs_err, abs_err, dl_sq);

            const float abs_x = fabsf(xp[j]);
            const float abs_t = add_ru(fmaxf(fabsf(t0_lo), fabsf(t0_hi)),
                                       fmaxf(fabsf(t1_lo), fabsf(t1_hi)));
            const float mag = fmaxf(abs_x, abs_t);
            nu_sq = fma_ru(mag, mag, nu_sq);
        }
    }

    uint32_t pk0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
    pk0 |= __shfl_xor_sync(0xFFFFFFFFu, pk0, 2) << 16;
    uint32_t pk1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
    pk1 |= __shfl_xor_sync(0xFFFFFFFFu, pk1, 2) << 16;
    if (tid < kQ4ChNb16 && (lane & 3) == 0) {
        out_x_sc_u64[static_cast<size_t>(m) * kQ4ChN64 + (tid >> 2)] = make_uint2(pk0, pk1);
    }

    nu_sq = warp_sum_ru(nu_sq);
    dl_sq = warp_sum_ru(dl_sq);
    if (lane == 0) {
        sm_nu[warp_id] = nu_sq;
        sm_dl[warp_id] = dl_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t_nu = (lane < 8) ? sm_nu[lane] : 0.0f;
        float t_dl = (lane < 8) ? sm_dl[lane] : 0.0f;
        t_nu = warp_sum_ru(t_nu);
        t_dl = warp_sum_ru(t_dl);
        if (lane == 0) {
            if (g_flag < 0.0f) {
                out_nu_delta[m] = make_float2(pos_inf(), pos_inf());
            } else {
                out_nu_delta[m] = make_float2(sqrt_up_certified(t_nu), sqrt_up_certified(t_dl));
            }
        }
    }
}

// CH3. Stage 1: `mxf4nvf4.m16n8k64` Tensor Core Proxy Scan + CTA Seed Reduction.
// Grid: `(1940, 1)`, Block: `256` (`8` warps = `128` rows/CTA, `10,304 B` SMEM -> `5` CTAs/SM).
extern "C" __global__ void __launch_bounds__(256, 5) q4_cert_head_proxy_scan_mxf4(
    const uint4* __restrict__ proxy_w_u128,
    const uint32_t* __restrict__ proxy_sc_u32,
    const float* __restrict__ row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* __restrict__ out_hat_d,
    uint64_t* proxy_best_u64,
    int32_t M,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ uint32_t sm_x_codes[8][16][16];
    __shared__ uint2 sm_x_sc[8][16];
    __shared__ float sm_x_gs[16];
    __shared__ uint64_t sm_best[16][8];

    x_codes_u64 = pdl_in(x_codes_u64);
    x_sc_u64 = pdl_in(x_sc_u64);
    x_gs = pdl_in(x_gs);
    proxy_best_u64 = pdl_in_mut(proxy_best_u64);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    int blk_x = static_cast<int>(blockIdx.x);
    if (gridDim.x < 1940u && blk_x >= static_cast<int>(gridDim.x) - 3) {
        blk_x = 1940 - (static_cast<int>(gridDim.x) - blk_x);
    }
    const int tile16 = blk_x * 8 + warp_id;
    constexpr int x_row_u128 = kQ4ChN64 * 4;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[16ULL * static_cast<size_t>(kQ4Vocab) + 16384u] = 1.0f;
        return;
    }

    if (tid < 16) sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 256) sm_best[idx >> 3][idx & 7] = 0ULL;
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint4* w_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * kQ4ChN64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * kQ4ChN64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);

    for (int ks_base = 0; ks_base < kQ4ChN64; ks_base += 8) {
        for (int idx = tid; idx < 8 * 16 * 4; idx += 256) {
            const int st = idx >> 6;
            const int tok = (idx >> 2) & 15;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        if (tid < 8 * 16) {
            const int st = tid >> 4;
            const int tok = tid & 15;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * kQ4ChN64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (tile16 < kQ4ChVTiles16) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            #pragma unroll
            for (int st = 0; st < 8; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < 8) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                {
                    const int tok_row = g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[0], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 0, u, lane);
                    }
                }
                if (M > 8) {
                    const int tok_row = 8 + g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[1], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 1, u, lane);
                    }
                }

                wa_cur = wa_nxt;
                wsfa_cur = wsfa_nxt;
            }
        }
        __syncthreads();
    }

    if (tile16 < kQ4ChVTiles16) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const float rs0 = row_scale[v0];
        const float rs1 = row_scale[v1];

        const int nt_lim = (M > 8) ? 2 : 1;
        for (int nt = 0; nt < nt_lim; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok = nt * 8 + 2 * t + c;
                uint64_t lane_key = 0ULL;
                if (tok < M) {
                    const float xgs = sm_x_gs[tok];
                    float* dst_row = out_hat_d + static_cast<size_t>(tok) * kQ4Vocab;
                    if (v0 == forbid_id) {
                        dst_row[v0] = neg_inf();
                    } else {
                        const float d0 = acc[nt][c] * (rs0 * xgs);
                        dst_row[v0] = d0;
                        const uint64_t k0 = pack_lex_key(d0, v0);
                        if (k0 > lane_key) lane_key = k0;
                    }
                    if (v1 == forbid_id) {
                        dst_row[v1] = neg_inf();
                    } else {
                        const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                        dst_row[v1] = d1;
                        const uint64_t k1 = pack_lex_key(d1, v1);
                        if (k1 > lane_key) lane_key = k1;
                    }
                }
                #pragma unroll
                for (int mask = 16; mask >= 4; mask >>= 1) {
                    const uint64_t other = shfl_xor_u64(lane_key, mask);
                    if (other > lane_key) lane_key = other;
                }
                if (g == 0 && tok < M) sm_best[tok][warp_id] = lane_key;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < M) {
        uint64_t best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint64_t k = sm_best[lane][w];
            if (k > best) best = k;
        }
        if (best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&proxy_best_u64[lane]),
                      static_cast<unsigned long long>(best));
        }
    }
}

// CH3b. Wide-Batch (`17 <= M <= 64`) `mxf4nvf4.m16n8k64` Tensor Core Proxy Scan (`#578`).
// Reuses each `128`-row vocab proxy weight tile across up to `64` rows (4x fewer DRAM scans at `C=8..32`),
// `22,784 B` SMEM (`<= 64 KiB` carveout at `2 CTAs/SM`), `STACK: 0`, `100% 0-ULP` identical to `M <= 16`.
// Grid: `(1940, 1)` (or shortlist grid), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_proxy_scan_mxf4_m64(
    const uint4* __restrict__ proxy_w_u128,
    const uint32_t* __restrict__ proxy_sc_u32,
    const float* __restrict__ row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* __restrict__ out_hat_d,
    uint64_t* proxy_best_u64,
    int32_t M,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ uint32_t sm_x_codes[4][64][16]; // 16,384 B
    __shared__ uint2 sm_x_sc[4][64];           //  2,048 B
    __shared__ float sm_x_gs[64];              //    256 B
    __shared__ uint64_t sm_best[64][8];        //  4,096 B -> Total 22,784 B

    x_codes_u64 = pdl_in(x_codes_u64);
    x_sc_u64 = pdl_in(x_sc_u64);
    x_gs = pdl_in(x_gs);
    proxy_best_u64 = pdl_in_mut(proxy_best_u64);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    int blk_x = static_cast<int>(blockIdx.x);
    if (gridDim.x < 1940u && blk_x >= static_cast<int>(gridDim.x) - 3) {
        blk_x = 1940 - (static_cast<int>(gridDim.x) - blk_x);
    }
    const int tile16 = blk_x * 8 + warp_id;
    constexpr int x_row_u128 = kQ4ChN64 * 4;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[64ULL * static_cast<size_t>(kQ4Vocab) + 16384u] = 1.0f;
        return;
    }

    if (tid < 64) sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    for (int idx = tid; idx < 64 * 8; idx += 256) sm_best[idx >> 3][idx & 7] = 0ULL;
    __syncthreads();

    float acc[8][4] = {};
    const uint4* w_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * kQ4ChN64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * kQ4ChN64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);
    const int nt_lim = (M + 7) >> 3;

    for (int ks_base = 0; ks_base < kQ4ChN64; ks_base += 4) {
        #pragma unroll
        for (int idx = tid; idx < 4 * 64 * 4; idx += 256) {
            const int st = idx >> 8;
            const int tok = (idx >> 2) & 63;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        {
            const int st = tid >> 6;
            const int tok = tid & 63;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * kQ4ChN64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (tile16 < kQ4ChVTiles16) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < 4) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < nt_lim) {
                        const int tok_row = nt * 8 + g;
                        const uint2 xsc2 = sm_x_sc[st][tok_row];
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                            const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                            const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                            mma_nvfp4_m16n8k64(
                                acc[nt], wa_cur, b0, b1, wsfa_cur, sfb,
                                &sm_x_codes[st][0][0], &sm_x_sc[st][0], nt, u, lane);
                        }
                    }
                }

                wa_cur = wa_nxt;
                wsfa_cur = wsfa_nxt;
            }
        }
        __syncthreads();
    }

    if (tile16 < kQ4ChVTiles16) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const float rs0 = row_scale[v0];
        const float rs1 = row_scale[v1];

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt < nt_lim) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tok = nt * 8 + 2 * t + c;
                    uint64_t lane_key = 0ULL;
                    if (tok < M) {
                        const float xgs = sm_x_gs[tok];
                        float* dst_row = out_hat_d + static_cast<size_t>(tok) * kQ4Vocab;
                        if (v0 == forbid_id) {
                            dst_row[v0] = neg_inf();
                        } else {
                            const float d0 = acc[nt][c] * (rs0 * xgs);
                            dst_row[v0] = d0;
                            const uint64_t k0 = pack_lex_key(d0, v0);
                            if (k0 > lane_key) lane_key = k0;
                        }
                        if (v1 == forbid_id) {
                            dst_row[v1] = neg_inf();
                        } else {
                            const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                            dst_row[v1] = d1;
                            const uint64_t k1 = pack_lex_key(d1, v1);
                            if (k1 > lane_key) lane_key = k1;
                        }
                    }
                    #pragma unroll
                    for (int mask = 16; mask >= 4; mask >>= 1) {
                        const uint64_t other = shfl_xor_u64(lane_key, mask);
                        if (other > lane_key) lane_key = other;
                    }
                    if (g == 0 && tok < M) sm_best[tok][warp_id] = lane_key;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < 2) {
        const int tok = warp_id * 32 + lane;
        if (tok < M) {
            uint64_t best = 0ULL;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint64_t k = sm_best[tok][w];
                if (k > best) best = k;
            }
            if (best != 0ULL) {
                atomicMax(reinterpret_cast<unsigned long long*>(&proxy_best_u64[tok]),
                          static_cast<unsigned long long>(best));
            }
        }
    }
}

// CH4. Stage 2: Exact Seed Evaluation (`8` rows around `hat_v` + row `0`) -> Cutoff `tau`.
// Grid: `(1, M)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_seed_cutoff(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const uint64_t* proxy_best_u64,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    uint64_t* __restrict__ out_final_best_u64,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2]; // 8,192 B
    __shared__ uint64_t sm_keys[9];

    x_f32 = pdl_in(x_f32);
    proxy_best_u64 = pdl_in(proxy_best_u64);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 4 && m == 0) {
        if (tid == 0) out_tau[16384] = 0.0f;
        return;
    }

    const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
    sm_x4[tid] = src_x4[tid];
    sm_x4[tid + 256] = src_x4[tid + 256];
    __syncthreads();

    const int32_t hat_v_raw = unpack_lex_id(proxy_best_u64[m]);
    const int32_t hat_v = (hat_v_raw < 0) ? 0 : ((hat_v_raw >= kQ4Vocab) ? (kQ4Vocab - 1) : hat_v_raw);
    int32_t seed_base = hat_v & ~7;
    if (seed_base + 8 > kQ4Vocab) seed_base = kQ4Vocab - 8;

    const int32_t fallback_v = (forbid_id == 0) ? 1 : 0;
    if (warp_id == 0) {
        const float s0 = eval_exact_row_warp(w_bf16, fallback_v, sm_x4, lane);
        if (lane == 0) {
            sm_keys[0] = (s0 == s0) ? pack_lex_key(s0, fallback_v) : pack_lex_key(-1.0e30f, fallback_v);
        }
    }
    const int32_t cand_v = seed_base + warp_id;
    uint64_t cand_key = 0ULL;
    if (cand_v < kQ4Vocab && cand_v != forbid_id) {
        const float sc = eval_exact_row_warp(w_bf16, cand_v, sm_x4, lane);
        cand_key = pack_lex_key(sc, cand_v);
    }
    if (lane == 0) sm_keys[1 + warp_id] = cand_key;
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = sm_keys[0];
        #pragma unroll
        for (int i = 1; i < 9; ++i) {
            if (sm_keys[i] > best_key) best_key = sm_keys[i];
        }
        out_seed_base[m] = seed_base;
        out_final_best_u64[m] = best_key;
        const float s_star = ord_u32_to_float(static_cast<uint32_t>(best_key >> 32));
        out_tau[m] = (!(s_star == s_star) || s_star <= -1.0e29f) ? neg_inf() : s_star;
    }
}

// CH5. Stage 3: Outward-Rounded Cauchy-Schwarz Ballot Prune (`0 B` SMEM -> `128 KiB` L1).
// Grid: `(243, M)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 6) q4_cert_head_prune_ballot(
    const float* hat_d_buf,
    const float2* __restrict__ bounds,
    const float2* nu_delta,
    const float* tau_buf,
    const int32_t* seed_base,
    int32_t* __restrict__ suspect_rows,
    int32_t* suspect_count,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    hat_d_buf = pdl_in(hat_d_buf);
    nu_delta = pdl_in(nu_delta);
    tau_buf = pdl_in(tau_buf);
    seed_base = pdl_in(seed_base);
    suspect_count = pdl_in_mut(suspect_count);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    if (fault_mode == 5 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) suspect_count[16384] = 1;
        return;
    }

    const float2 nd = nu_delta[m];
    const float nu_m = nd.x;
    const float dl_m = nd.y;
    const float tau = tau_buf[m];
    const int32_t sb = seed_base[m];
    const int32_t fallback_v = (forbid_id == 0) ? 1 : 0;
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kQ4Vocab;
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
    const int base_v = static_cast<int>(blockIdx.x) * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < kQ4Vocab && v != fallback_v && v != forbid_id && !(v >= sb && v < sb + 8)) {
            const float hat_d = hat_row[v];
            const float2 bp = bounds[v];
            const float err = add_ru(fma_ru(nu_m, bp.x, mul_ru(dl_m, bp.y)), 1.0e-5f);
            const float U = add_ru(hat_d, err);
            keep = !(U < tau);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int out_base = 0;
            if (lane == leader) {
                out_base = atomicAdd(&suspect_count[m], __popc(mask));
            }
            out_base = __shfl_sync(0xFFFFFFFFu, out_base, leader);
            if (keep) {
                const int slot = out_base + __popc(mask & ((1u << lane) - 1u));
                if (slot < static_cast<int>(kQ4ChMaxSuspects)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

// CH6. Stage 4: Exact Suspect Verification + Graph-Safe Overflow Fallback.
// Grid: `(32, M)`, Block: `256` (`256` warps/token).
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_exact_verify(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const int32_t* suspect_rows,
    const int32_t* suspect_count,
    uint64_t* final_best_u64,
    int32_t* retired_ctas,
    int32_t* __restrict__ out_tokens,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2]; // 8,192 B
    __shared__ uint64_t sm_warp_best[8];

    x_f32 = pdl_in(x_f32);
    suspect_rows = pdl_in(suspect_rows);
    suspect_count = pdl_in(suspect_count);
    final_best_u64 = pdl_in_mut(final_best_u64);
    retired_ctas = pdl_in_mut(retired_ctas);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;

    if (fault_mode == 6 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) out_tokens[16384] = 0;
        return;
    }

    const int32_t cnt = suspect_count[m];
    uint64_t warp_best = 0ULL;

    if (cnt > 0) {
        const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
        sm_x4[tid] = src_x4[tid];
        sm_x4[tid + 256] = src_x4[tid + 256];
        __syncthreads();

        if (cnt <= static_cast<int32_t>(kQ4ChMaxSuspects)) {
            const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
            for (int idx = global_warp; idx < cnt; idx += total_warps) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < kQ4Vocab && v != forbid_id) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        } else {
            for (int32_t v = global_warp; v < kQ4Vocab; v += total_warps) {
                if (v != forbid_id) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        }
    }

    if (lane == 0) sm_warp_best[warp_id] = warp_best;
    __syncthreads();

    if (tid == 0) {
        uint64_t cta_best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_warp_best[w] > cta_best) cta_best = sm_warp_best[w];
        }
        if (cta_best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&final_best_u64[m]),
                      static_cast<unsigned long long>(cta_best));
        }
        __threadfence();
        const int prev = atomicAdd(&retired_ctas[m], 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            const uint64_t win_key = static_cast<uint64_t>(
                atomicAdd(reinterpret_cast<unsigned long long*>(&final_best_u64[m]), 0ULL));
            out_tokens[m] = unpack_lex_id(win_key);
        }
    }
}

// ============================================================================
// CH3r–CH6r. Issue `#924`: Per-Row 64-Bit `forbid_thinking` Mask Batched CertHead
// Zero extra device buffers (`row_forbid_mask` passed by value as `uint64_t`),
// zero changes to existing unmasked / uniform-forbid kernels & ABI, and bit-exact
// `0-ULP` equivalence to per-slot `CertHead::enqueue_greedy(..., row_forbid)`.
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 5) q4_cert_head_proxy_scan_mxf4_rowmask(
    const uint4* __restrict__ proxy_w_u128,
    const uint32_t* __restrict__ proxy_sc_u32,
    const float* __restrict__ row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* __restrict__ out_hat_d,
    uint64_t* proxy_best_u64,
    int32_t M,
    int32_t forbid_id,
    uint64_t row_forbid_mask,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ uint32_t sm_x_codes[8][16][16];
    __shared__ uint2 sm_x_sc[8][16];
    __shared__ float sm_x_gs[16];
    __shared__ uint64_t sm_best[16][8];

    x_codes_u64 = pdl_in(x_codes_u64);
    x_sc_u64 = pdl_in(x_sc_u64);
    x_gs = pdl_in(x_gs);
    proxy_best_u64 = pdl_in_mut(proxy_best_u64);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    int blk_x = static_cast<int>(blockIdx.x);
    if (gridDim.x < 1940u && blk_x >= static_cast<int>(gridDim.x) - 3) {
        blk_x = 1940 - (static_cast<int>(gridDim.x) - blk_x);
    }
    const int tile16 = blk_x * 8 + warp_id;
    constexpr int x_row_u128 = kQ4ChN64 * 4;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[16ULL * static_cast<size_t>(kQ4Vocab) + 16384u] = 1.0f;
        return;
    }

    if (tid < 16) sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 256) sm_best[idx >> 3][idx & 7] = 0ULL;
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint4* w_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * kQ4ChN64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * kQ4ChN64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);

    for (int ks_base = 0; ks_base < kQ4ChN64; ks_base += 8) {
        for (int idx = tid; idx < 8 * 16 * 4; idx += 256) {
            const int st = idx >> 6;
            const int tok = (idx >> 2) & 15;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        if (tid < 8 * 16) {
            const int st = tid >> 4;
            const int tok = tid & 15;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * kQ4ChN64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (tile16 < kQ4ChVTiles16) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            #pragma unroll
            for (int st = 0; st < 8; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < 8) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                {
                    const int tok_row = g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[0], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 0, u, lane);
                    }
                }
                if (M > 8) {
                    const int tok_row = 8 + g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[1], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 1, u, lane);
                    }
                }

                wa_cur = wa_nxt;
                wsfa_cur = wsfa_nxt;
            }
        }
        __syncthreads();
    }

    if (tile16 < kQ4ChVTiles16) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const float rs0 = row_scale[v0];
        const float rs1 = row_scale[v1];

        const int nt_lim = (M > 8) ? 2 : 1;
        for (int nt = 0; nt < nt_lim; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok = nt * 8 + 2 * t + c;
                uint64_t lane_key = 0ULL;
                if (tok < M) {
                    const int32_t row_forbid =
                        (((row_forbid_mask >> tok) & 1ULL) != 0ULL) ? forbid_id : -1;
                    const float xgs = sm_x_gs[tok];
                    float* dst_row = out_hat_d + static_cast<size_t>(tok) * kQ4Vocab;
                    if (v0 == row_forbid) {
                        dst_row[v0] = neg_inf();
                    } else {
                        const float d0 = acc[nt][c] * (rs0 * xgs);
                        dst_row[v0] = d0;
                        const uint64_t k0 = pack_lex_key(d0, v0);
                        if (k0 > lane_key) lane_key = k0;
                    }
                    if (v1 == row_forbid) {
                        dst_row[v1] = neg_inf();
                    } else {
                        const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                        dst_row[v1] = d1;
                        const uint64_t k1 = pack_lex_key(d1, v1);
                        if (k1 > lane_key) lane_key = k1;
                    }
                }
                #pragma unroll
                for (int mask = 16; mask >= 4; mask >>= 1) {
                    const uint64_t other = shfl_xor_u64(lane_key, mask);
                    if (other > lane_key) lane_key = other;
                }
                if (g == 0 && tok < M) sm_best[tok][warp_id] = lane_key;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < M) {
        uint64_t best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint64_t k = sm_best[lane][w];
            if (k > best) best = k;
        }
        if (best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&proxy_best_u64[lane]),
                      static_cast<unsigned long long>(best));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_proxy_scan_mxf4_m64_rowmask(
    const uint4* __restrict__ proxy_w_u128,
    const uint32_t* __restrict__ proxy_sc_u32,
    const float* __restrict__ row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* __restrict__ out_hat_d,
    uint64_t* proxy_best_u64,
    int32_t M,
    int32_t forbid_id,
    uint64_t row_forbid_mask,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ uint32_t sm_x_codes[4][64][16];
    __shared__ uint2 sm_x_sc[4][64];
    __shared__ float sm_x_gs[64];
    __shared__ uint64_t sm_best[64][8];

    x_codes_u64 = pdl_in(x_codes_u64);
    x_sc_u64 = pdl_in(x_sc_u64);
    x_gs = pdl_in(x_gs);
    proxy_best_u64 = pdl_in_mut(proxy_best_u64);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    int blk_x = static_cast<int>(blockIdx.x);
    if (gridDim.x < 1940u && blk_x >= static_cast<int>(gridDim.x) - 3) {
        blk_x = 1940 - (static_cast<int>(gridDim.x) - blk_x);
    }
    const int tile16 = blk_x * 8 + warp_id;
    constexpr int x_row_u128 = kQ4ChN64 * 4;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[64ULL * static_cast<size_t>(kQ4Vocab) + 16384u] = 1.0f;
        return;
    }

    if (tid < 64) sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    for (int idx = tid; idx < 64 * 8; idx += 256) sm_best[idx >> 3][idx & 7] = 0ULL;
    __syncthreads();

    float acc[8][4] = {};
    const uint4* w_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * kQ4ChN64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = (tile16 < kQ4ChVTiles16)
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * kQ4ChN64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);
    const int nt_lim = (M + 7) >> 3;

    for (int ks_base = 0; ks_base < kQ4ChN64; ks_base += 4) {
        #pragma unroll
        for (int idx = tid; idx < 4 * 64 * 4; idx += 256) {
            const int st = idx >> 8;
            const int tok = (idx >> 2) & 63;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        {
            const int st = tid >> 6;
            const int tok = tid & 63;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * kQ4ChN64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (tile16 < kQ4ChVTiles16) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < 4) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < nt_lim) {
                        const int tok_row = nt * 8 + g;
                        const uint2 xsc2 = sm_x_sc[st][tok_row];
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                            const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                            const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                            mma_nvfp4_m16n8k64(
                                acc[nt], wa_cur, b0, b1, wsfa_cur, sfb,
                                &sm_x_codes[st][0][0], &sm_x_sc[st][0], nt, u, lane);
                        }
                    }
                }

                wa_cur = wa_nxt;
                wsfa_cur = wsfa_nxt;
            }
        }
        __syncthreads();
    }

    if (tile16 < kQ4ChVTiles16) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const float rs0 = row_scale[v0];
        const float rs1 = row_scale[v1];

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt < nt_lim) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tok = nt * 8 + 2 * t + c;
                    uint64_t lane_key = 0ULL;
                    if (tok < M) {
                        const int32_t row_forbid =
                            (((row_forbid_mask >> tok) & 1ULL) != 0ULL) ? forbid_id : -1;
                        const float xgs = sm_x_gs[tok];
                        float* dst_row = out_hat_d + static_cast<size_t>(tok) * kQ4Vocab;
                        if (v0 == row_forbid) {
                            dst_row[v0] = neg_inf();
                        } else {
                            const float d0 = acc[nt][c] * (rs0 * xgs);
                            dst_row[v0] = d0;
                            const uint64_t k0 = pack_lex_key(d0, v0);
                            if (k0 > lane_key) lane_key = k0;
                        }
                        if (v1 == row_forbid) {
                            dst_row[v1] = neg_inf();
                        } else {
                            const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                            dst_row[v1] = d1;
                            const uint64_t k1 = pack_lex_key(d1, v1);
                            if (k1 > lane_key) lane_key = k1;
                        }
                    }
                    #pragma unroll
                    for (int mask = 16; mask >= 4; mask >>= 1) {
                        const uint64_t other = shfl_xor_u64(lane_key, mask);
                        if (other > lane_key) lane_key = other;
                    }
                    if (g == 0 && tok < M) sm_best[tok][warp_id] = lane_key;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < 2) {
        const int tok = warp_id * 32 + lane;
        if (tok < M) {
            uint64_t best = 0ULL;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint64_t k = sm_best[tok][w];
                if (k > best) best = k;
            }
            if (best != 0ULL) {
                atomicMax(reinterpret_cast<unsigned long long*>(&proxy_best_u64[tok]),
                          static_cast<unsigned long long>(best));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_seed_cutoff_rowmask(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const uint64_t* proxy_best_u64,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    uint64_t* __restrict__ out_final_best_u64,
    int32_t forbid_id,
    uint64_t row_forbid_mask,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2];
    __shared__ uint64_t sm_keys[9];

    x_f32 = pdl_in(x_f32);
    proxy_best_u64 = pdl_in(proxy_best_u64);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t eff_forbid =
        (m < 64 && (((row_forbid_mask >> m) & 1ULL) != 0ULL)) ? forbid_id : -1;

    if (fault_mode == 4 && m == 0) {
        if (tid == 0) out_tau[16384] = 0.0f;
        return;
    }

    const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
    sm_x4[tid] = src_x4[tid];
    sm_x4[tid + 256] = src_x4[tid + 256];
    __syncthreads();

    const int32_t hat_v_raw = unpack_lex_id(proxy_best_u64[m]);
    const int32_t hat_v = (hat_v_raw < 0) ? 0 : ((hat_v_raw >= kQ4Vocab) ? (kQ4Vocab - 1) : hat_v_raw);
    int32_t seed_base = hat_v & ~7;
    if (seed_base + 8 > kQ4Vocab) seed_base = kQ4Vocab - 8;

    const int32_t fallback_v = (eff_forbid == 0) ? 1 : 0;
    if (warp_id == 0) {
        const float s0 = eval_exact_row_warp(w_bf16, fallback_v, sm_x4, lane);
        if (lane == 0) {
            sm_keys[0] = (s0 == s0) ? pack_lex_key(s0, fallback_v) : pack_lex_key(-1.0e30f, fallback_v);
        }
    }
    const int32_t cand_v = seed_base + warp_id;
    uint64_t cand_key = 0ULL;
    if (cand_v < kQ4Vocab && cand_v != eff_forbid) {
        const float sc = eval_exact_row_warp(w_bf16, cand_v, sm_x4, lane);
        cand_key = pack_lex_key(sc, cand_v);
    }
    if (lane == 0) sm_keys[1 + warp_id] = cand_key;
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = sm_keys[0];
        #pragma unroll
        for (int i = 1; i < 9; ++i) {
            if (sm_keys[i] > best_key) best_key = sm_keys[i];
        }
        out_seed_base[m] = seed_base;
        out_final_best_u64[m] = best_key;
        const float s_star = ord_u32_to_float(static_cast<uint32_t>(best_key >> 32));
        out_tau[m] = (!(s_star == s_star) || s_star <= -1.0e29f) ? neg_inf() : s_star;
    }
}

extern "C" __global__ void __launch_bounds__(256, 6) q4_cert_head_prune_ballot_rowmask(
    const float* hat_d_buf,
    const float2* __restrict__ bounds,
    const float2* nu_delta,
    const float* tau_buf,
    const int32_t* seed_base,
    int32_t* __restrict__ suspect_rows,
    int32_t* suspect_count,
    int32_t forbid_id,
    uint64_t row_forbid_mask,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    hat_d_buf = pdl_in(hat_d_buf);
    nu_delta = pdl_in(nu_delta);
    tau_buf = pdl_in(tau_buf);
    seed_base = pdl_in(seed_base);
    suspect_count = pdl_in_mut(suspect_count);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int32_t eff_forbid =
        (m < 64 && (((row_forbid_mask >> m) & 1ULL) != 0ULL)) ? forbid_id : -1;

    if (fault_mode == 5 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) suspect_count[16384] = 1;
        return;
    }

    const float2 nd = nu_delta[m];
    const float nu_m = nd.x;
    const float dl_m = nd.y;
    const float tau = tau_buf[m];
    const int32_t sb = seed_base[m];
    const int32_t fallback_v = (eff_forbid == 0) ? 1 : 0;
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kQ4Vocab;
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
    const int base_v = static_cast<int>(blockIdx.x) * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < kQ4Vocab && v != fallback_v && v != eff_forbid && !(v >= sb && v < sb + 8)) {
            const float hat_d = hat_row[v];
            const float2 bp = bounds[v];
            const float err = add_ru(fma_ru(nu_m, bp.x, mul_ru(dl_m, bp.y)), 1.0e-5f);
            const float U = add_ru(hat_d, err);
            keep = !(U < tau);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int out_base = 0;
            if (lane == leader) {
                out_base = atomicAdd(&suspect_count[m], __popc(mask));
            }
            out_base = __shfl_sync(0xFFFFFFFFu, out_base, leader);
            if (keep) {
                const int slot = out_base + __popc(mask & ((1u << lane) - 1u));
                if (slot < static_cast<int>(kQ4ChMaxSuspects)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_exact_verify_rowmask(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const int32_t* suspect_rows,
    const int32_t* suspect_count,
    uint64_t* final_best_u64,
    int32_t* retired_ctas,
    int32_t* __restrict__ out_tokens,
    int32_t forbid_id,
    uint64_t row_forbid_mask,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2];
    __shared__ uint64_t sm_warp_best[8];

    x_f32 = pdl_in(x_f32);
    suspect_rows = pdl_in(suspect_rows);
    suspect_count = pdl_in(suspect_count);
    final_best_u64 = pdl_in_mut(final_best_u64);
    retired_ctas = pdl_in_mut(retired_ctas);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int32_t eff_forbid =
        (m < 64 && (((row_forbid_mask >> m) & 1ULL) != 0ULL)) ? forbid_id : -1;

    if (fault_mode == 6 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) out_tokens[16384] = 0;
        return;
    }

    const int32_t cnt = suspect_count[m];
    uint64_t warp_best = 0ULL;

    if (cnt > 0) {
        const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
        sm_x4[tid] = src_x4[tid];
        sm_x4[tid + 256] = src_x4[tid + 256];
        __syncthreads();

        if (cnt <= static_cast<int32_t>(kQ4ChMaxSuspects)) {
            const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
            for (int idx = global_warp; idx < cnt; idx += total_warps) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < kQ4Vocab && v != eff_forbid) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        } else {
            for (int32_t v = global_warp; v < kQ4Vocab; v += total_warps) {
                if (v != eff_forbid) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        }
    }

    if (lane == 0) sm_warp_best[warp_id] = warp_best;
    __syncthreads();

    if (tid == 0) {
        uint64_t cta_best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_warp_best[w] > cta_best) cta_best = sm_warp_best[w];
        }
        if (cta_best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&final_best_u64[m]),
                      static_cast<unsigned long long>(cta_best));
        }
        __threadfence();
        const int prev = atomicAdd(&retired_ctas[m], 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            const uint64_t win_key = static_cast<uint64_t>(
                atomicAdd(reinterpret_cast<unsigned long long*>(&final_best_u64[m]), 0ULL));
            out_tokens[m] = unpack_lex_id(win_key);
        }
    }
}

// ============================================================================
// CH3m..CH6m (`#806`): AllowBitset-Aware Certified NVFP4 Proxy Greedy LM Head.
// Filter-off kernels above remain byte-for-byte untouched; these masked kernels
// propagate `eligible(v) = allow[v] && v != forbid_id` across all 4 stages so
// disallowed tokens never enter proxy winner, seed cutoff `tau`, suspect ballot,
// or overflow fallback, preserving `100% 0-ULP` equivalence to dense `lm_head`
// + `q4_mask_logits_allow_bitset` + `forbid_id` + `q4_argmax_vocab`.
// ============================================================================

// CH3m. Stage 1 (Masked): `mxf4nvf4.m16n8k64` Proxy Scan with CTA/Warp empty-tile skip.
// Grid: `(1940, 1)`, Block: `256` (`8` warps = `128` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 5) q4_cert_head_proxy_scan_mxf4_masked(
    const uint4* __restrict__ proxy_w_u128,
    const uint32_t* __restrict__ proxy_sc_u32,
    const float* __restrict__ row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* __restrict__ out_hat_d,
    uint64_t* proxy_best_u64,
    const uint32_t* __restrict__ allow_bitset,
    int32_t M,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ uint32_t sm_x_codes[8][16][16];
    __shared__ uint2 sm_x_sc[8][16];
    __shared__ float sm_x_gs[16];
    __shared__ uint64_t sm_best[16][8];

    x_codes_u64 = pdl_in(x_codes_u64);
    x_sc_u64 = pdl_in(x_sc_u64);
    x_gs = pdl_in(x_gs);
    proxy_best_u64 = pdl_in_mut(proxy_best_u64);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    const int blk_x = static_cast<int>(blockIdx.x);
    const int tile16 = blk_x * 8 + warp_id;
    constexpr int x_row_u128 = kQ4ChN64 * 4;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[16ULL * static_cast<size_t>(kQ4Vocab) + 16384u] = 1.0f;
        return;
    }

    // CTA-uniform empty-block skip: 128 consecutive rows = 4 uint32 words in `allow_bitset`.
    const uint32_t cw0 = __ldg(allow_bitset + blk_x * 4 + 0);
    const uint32_t cw1 = __ldg(allow_bitset + blk_x * 4 + 1);
    const uint32_t cw2 = __ldg(allow_bitset + blk_x * 4 + 2);
    const uint32_t cw3 = __ldg(allow_bitset + blk_x * 4 + 3);
    if ((cw0 | cw1 | cw2 | cw3) == 0u) return;

    // Warp-uniform 16-row eligibility mask (includes `v != forbid_id`).
    uint32_t tile_mask = 0u;
    if (tile16 < kQ4ChVTiles16) {
        const uint32_t w_half = __ldg(allow_bitset + (tile16 >> 1));
        tile_mask = (w_half >> ((tile16 & 1) * 16)) & 0xFFFFu;
        const int base_v16 = tile16 * 16;
        if (forbid_id >= base_v16 && forbid_id < base_v16 + 16) {
            tile_mask &= ~(1u << (forbid_id - base_v16));
        }
    }

    if (tid < 16) sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 256) sm_best[idx >> 3][idx & 7] = 0ULL;
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const bool warp_active = (tile16 < kQ4ChVTiles16) && (tile_mask != 0u);
    const uint4* w_tile = warp_active
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * kQ4ChN64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = warp_active
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * kQ4ChN64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);

    for (int ks_base = 0; ks_base < kQ4ChN64; ks_base += 8) {
        for (int idx = tid; idx < 8 * 16 * 4; idx += 256) {
            const int st = idx >> 6;
            const int tok = (idx >> 2) & 15;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        if (tid < 8 * 16) {
            const int st = tid >> 4;
            const int tok = tid & 15;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * kQ4ChN64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (warp_active) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            #pragma unroll
            for (int st = 0; st < 8; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < 8) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                {
                    const int tok_row = g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[0], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 0, u, lane);
                    }
                }
                if (M > 8) {
                    const int tok_row = 8 + g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[1], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 1, u, lane);
                    }
                }

                wa_cur = wa_nxt;
                wsfa_cur = wsfa_nxt;
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const bool elig0 = ((tile_mask >> g) & 1u) != 0u;
        const bool elig1 = ((tile_mask >> (g + 8)) & 1u) != 0u;
        const float rs0 = elig0 ? row_scale[v0] : 0.0f;
        const float rs1 = elig1 ? row_scale[v1] : 0.0f;

        const int nt_lim = (M > 8) ? 2 : 1;
        for (int nt = 0; nt < nt_lim; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok = nt * 8 + 2 * t + c;
                uint64_t lane_key = 0ULL;
                if (tok < M) {
                    const float xgs = sm_x_gs[tok];
                    float* dst_row = out_hat_d + static_cast<size_t>(tok) * kQ4Vocab;
                    if (elig0) {
                        const float d0 = acc[nt][c] * (rs0 * xgs);
                        dst_row[v0] = d0;
                        const uint64_t k0 = pack_lex_key_gt_neginf(d0, v0);
                        if (k0 > lane_key) lane_key = k0;
                    }
                    if (elig1) {
                        const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                        dst_row[v1] = d1;
                        const uint64_t k1 = pack_lex_key_gt_neginf(d1, v1);
                        if (k1 > lane_key) lane_key = k1;
                    }
                }
                #pragma unroll
                for (int mask = 16; mask >= 4; mask >>= 1) {
                    const uint64_t other = shfl_xor_u64(lane_key, mask);
                    if (other > lane_key) lane_key = other;
                }
                if (g == 0 && tok < M) sm_best[tok][warp_id] = lane_key;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < M) {
        uint64_t best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint64_t k = sm_best[lane][w];
            if (k > best) best = k;
        }
        if (best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&proxy_best_u64[lane]),
                      static_cast<unsigned long long>(best));
        }
    }
}

// CH4m. Stage 2 (Masked): Exact Eligible Seed Evaluation (`<= 8` rows around `hat_v`, NO fixed ID 0/1!).
// Grid: `(1, M)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_seed_cutoff_masked(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const uint64_t* proxy_best_u64,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    uint64_t* __restrict__ out_final_best_u64,
    const uint32_t* __restrict__ allow_bitset,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2]; // 8,192 B
    __shared__ uint64_t sm_keys[8];

    x_f32 = pdl_in(x_f32);
    proxy_best_u64 = pdl_in(proxy_best_u64);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 4 && m == 0) {
        if (tid == 0) out_tau[16384] = 0.0f;
        return;
    }

    const uint64_t pb = proxy_best_u64[m];
    if (pb == 0ULL) {
        // Empty eligible set or non-finite proxy scores: no rows evaluated in Stage 2;
        // `tau = -inf` forces Stage 3/4 to verify every remaining eligible row safely.
        if (tid == 0) {
            out_seed_base[m] = -8;
            out_final_best_u64[m] = 0ULL;
            out_tau[m] = neg_inf();
        }
        return;
    }

    const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
    sm_x4[tid] = src_x4[tid];
    sm_x4[tid + 256] = src_x4[tid + 256];
    __syncthreads();

    const int32_t hat_v_raw = unpack_lex_id(pb);
    const int32_t hat_v = (hat_v_raw < 0) ? 0 : ((hat_v_raw >= kQ4Vocab) ? (kQ4Vocab - 1) : hat_v_raw);
    int32_t seed_base = hat_v & ~7;
    if (seed_base + 8 > kQ4Vocab) seed_base = kQ4Vocab - 8;

    const int32_t cand_v = seed_base + warp_id;
    uint64_t cand_key = 0ULL;
    if (cand_v < kQ4Vocab && is_eligible_tok(cand_v, allow_bitset, forbid_id)) {
        const float sc = eval_exact_row_warp(w_bf16, cand_v, sm_x4, lane);
        cand_key = pack_lex_key_gt_neginf(sc, cand_v);
    }
    if (lane == 0) sm_keys[warp_id] = cand_key;
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = 0ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (sm_keys[i] > best_key) best_key = sm_keys[i];
        }
        out_seed_base[m] = seed_base;
        out_final_best_u64[m] = best_key;
        if (best_key == 0ULL) {
            out_tau[m] = neg_inf();
        } else {
            const float s_star = ord_u32_to_float(static_cast<uint32_t>(best_key >> 32));
            out_tau[m] = (!(s_star == s_star) || s_star <= -1.0e29f) ? neg_inf() : s_star;
        }
    }
}

// CH5m. Stage 3 (Masked): Outward-Rounded Cauchy-Schwarz Ballot Prune over eligible rows only.
// Grid: `(243, M)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 6) q4_cert_head_prune_ballot_masked(
    const float* hat_d_buf,
    const float2* __restrict__ bounds,
    const float2* nu_delta,
    const float* tau_buf,
    const int32_t* seed_base,
    int32_t* __restrict__ suspect_rows,
    int32_t* suspect_count,
    const uint32_t* __restrict__ allow_bitset,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    hat_d_buf = pdl_in(hat_d_buf);
    nu_delta = pdl_in(nu_delta);
    tau_buf = pdl_in(tau_buf);
    seed_base = pdl_in(seed_base);
    suspect_count = pdl_in_mut(suspect_count);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    if (fault_mode == 5 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) suspect_count[16384] = 1;
        return;
    }

    const float2 nd = nu_delta[m];
    const float nu_m = nd.x;
    const float dl_m = nd.y;
    const float tau = tau_buf[m];
    const int32_t sb = seed_base[m];
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kQ4Vocab;
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
    const int base_v = static_cast<int>(blockIdx.x) * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < kQ4Vocab) {
            // Warp-uniform word load (`v >> 5` is identical across all 32 lanes of a warp).
            const uint32_t word = __ldg(allow_bitset + (static_cast<uint32_t>(v) >> 5));
            if (word != 0u) {
                const bool elig =
                    (((word >> (static_cast<uint32_t>(v) & 31u)) & 1u) != 0u) && (v != forbid_id);
                if (elig && !(v >= sb && v < sb + 8)) {
                    const float hat_d = hat_row[v];
                    const float2 bp = bounds[v];
                    const float err = add_ru(fma_ru(nu_m, bp.x, mul_ru(dl_m, bp.y)), 1.0e-5f);
                    const float U = add_ru(hat_d, err);
                    keep = !(U < tau);
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int out_base = 0;
            if (lane == leader) {
                out_base = atomicAdd(&suspect_count[m], __popc(mask));
            }
            out_base = __shfl_sync(0xFFFFFFFFu, out_base, leader);
            if (keep) {
                const int slot = out_base + __popc(mask & ((1u << lane) - 1u));
                if (slot < static_cast<int>(kQ4ChMaxSuspects)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

// CH6m. Stage 4 (Masked): Exact Eligible Suspect Verification + Masked Overflow Fallback.
// Grid: `(32, M)`, Block: `256` (`256` warps/token).
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_exact_verify_masked(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const int32_t* suspect_rows,
    const int32_t* suspect_count,
    uint64_t* final_best_u64,
    int32_t* retired_ctas,
    int32_t* __restrict__ out_tokens,
    const uint32_t* __restrict__ allow_bitset,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2]; // 8,192 B
    __shared__ uint64_t sm_warp_best[8];

    x_f32 = pdl_in(x_f32);
    suspect_rows = pdl_in(suspect_rows);
    suspect_count = pdl_in(suspect_count);
    final_best_u64 = pdl_in_mut(final_best_u64);
    retired_ctas = pdl_in_mut(retired_ctas);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;

    if (fault_mode == 6 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) out_tokens[16384] = 0;
        return;
    }

    const int32_t cnt = suspect_count[m];
    uint64_t warp_best = 0ULL;

    if (cnt > 0) {
        const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
        sm_x4[tid] = src_x4[tid];
        sm_x4[tid + 256] = src_x4[tid + 256];
        __syncthreads();

        if (cnt <= static_cast<int32_t>(kQ4ChMaxSuspects)) {
            const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
            for (int idx = global_warp; idx < cnt; idx += total_warps) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < kQ4Vocab && is_eligible_tok(v, allow_bitset, forbid_id)) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key_gt_neginf(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        } else {
            for (int32_t v = global_warp; v < kQ4Vocab; v += total_warps) {
                if (is_eligible_tok(v, allow_bitset, forbid_id)) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key_gt_neginf(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        }
    }

    if (lane == 0) sm_warp_best[warp_id] = warp_best;
    __syncthreads();

    if (tid == 0) {
        uint64_t cta_best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_warp_best[w] > cta_best) cta_best = sm_warp_best[w];
        }
        if (cta_best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&final_best_u64[m]),
                      static_cast<unsigned long long>(cta_best));
        }
        __threadfence();
        const int prev = atomicAdd(&retired_ctas[m], 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            const uint64_t win_key = static_cast<uint64_t>(
                atomicAdd(reinterpret_cast<unsigned long long*>(&final_best_u64[m]), 0ULL));
            out_tokens[m] = unpack_lex_id(win_key);
        }
    }
}

// ============================================================================
// CH7..CH9 (`#816`): Lossless `0-ULP` Top-K (`1 <= K <= 64`) Cauchy-Schwarz
// Certified Proxy LM Head (Clean-room adaptation of `Strata#9624`, MIT).
// Zero extra weight VRAM; zero local arrays (`STACK: 0`, `LOCAL: 0`).
// ============================================================================

namespace q4_cert_head {

// Zero-stack warp-level 128-to-K (`1 <= K <= 64`) descending merge of two
// `<= 64`-element `uint64_t` `pack_lex_key(score, id)` lists (`4` keys/lane).
__device__ __forceinline__ void warp_merge_128_to_k(
    const uint64_t* src_a,
    int len_a,
    const uint64_t* src_b,
    int len_b,
    uint64_t* dst,
    int k_val,
    int lane) {
    uint64_t k0 = (lane < len_a) ? src_a[lane] : 0ULL;
    uint64_t k1 = (lane + 32 < len_a) ? src_a[lane + 32] : 0ULL;
    uint64_t k2 = (lane < len_b) ? src_b[lane] : 0ULL;
    uint64_t k3 = (lane + 32 < len_b) ? src_b[lane + 32] : 0ULL;
    __syncwarp();

    for (int i = 0; i < k_val; ++i) {
        uint64_t best = k0;
        if (k1 > best) best = k1;
        if (k2 > best) best = k2;
        if (k3 > best) best = k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = shfl_xor_u64(best, off);
            if (other > best) best = other;
        }
        if (lane == 0) dst[i] = best;
        if (best != 0ULL) {
            if (k0 == best) k0 = 0ULL;
            else if (k1 == best) k1 = 0ULL;
            else if (k2 == best) k2 = 0ULL;
            else if (k3 == best) k3 = 0ULL;
        }
    }
}

} // namespace q4_cert_head

// CH7. Stage 1.5 (`#816`): Fused Exact Proxy Top-64 Extraction + Pigeonhole Exact Seed Cutoff.
// Scans full `hat_d_buf [M, 248320]` across `16` CTAs/row (exact Top-64 with zero chunk-cap loss,
// even when all top tokens cluster in ASCII/code IDs `0..3879`), merges in the last retiring CTA,
// evaluates exact BF16 dot products on all `64` distinct seeds, writes `out_tau[m]` = exact `K`-th
// highest score, and resets `retired_ctas[m] = 0` for Stage 3.
// Grid: `(16, M)`, Block: `256` (`12,304 B` SMEM, `STACK: 0`, `LOCAL: 0`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_topk_seed_cutoff(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const float* hat_d_buf,              // [M, 248320] from Stage 1 `proxy_scan`
    uint64_t* __restrict__ cta_topk_u64, // [M, 16, 64] scratch (shared with Stage 3)
    int32_t* retired_ctas,               // [M] (0 on entry, reset to 0 on exit)
    float* __restrict__ out_tau,         // [M]
    int32_t k_val,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2];  // 8,192 B (loaded only by last retiring CTA)
    __shared__ uint64_t sm_merge[8][64]; // 4,096 B ([0]=cta_top, [1..4]=merge/eval)
    __shared__ int32_t sm_is_last;       //     4 B

    x_f32 = pdl_in(x_f32);
    hat_d_buf = pdl_in(hat_d_buf);
    retired_ctas = pdl_in_mut(retired_ctas);

    const int m = static_cast<int>(blockIdx.y);
    const int cta_x = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x); // 16
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 7 && cta_x == 0 && m == 0) {
        if (tid == 0) out_tau[16384] = 0.0f;
        return;
    }

    const int eff_k = (k_val < 1) ? 1 : ((k_val > 64) ? 64 : k_val);
    const int seed_k = (eff_k <= 8) ? 16 : ((eff_k <= 32) ? 48 : 64);

    // Register-only strided scan (`61` coalesced loads/thread, 0 SMEM/atomics/merges in loop!).
    // Each thread keeps its own top-3 distinct keys `(t0 >= t1 >= t2)`.
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kQ4Vocab;
    const int wave_stride = n_ctas * 256; // 16 * 256 = 4,096
    uint64_t t0 = 0ULL, t1 = 0ULL, t2 = 0ULL;

    for (int base = cta_x * 256; base < kQ4Vocab; base += wave_stride) {
        const int v = base + tid;
        if (v < kQ4Vocab && v != forbid_id) {
            const uint64_t key = pack_lex_key(hat_row[v], v);
            if (key > t2) {
                if (key > t0) {
                    t2 = t1;
                    t1 = t0;
                    t0 = key;
                } else if (key > t1) {
                    t2 = t1;
                    t1 = key;
                } else {
                    t2 = key;
                }
            }
        }
    }

    // All 8 warps extract their warp Top-8 in parallel (`8` rounds total -> `64` distinct keys/CTA!).
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t best = t0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = shfl_xor_u64(best, off);
            if (other > best) best = other;
        }
        if (lane == 0) sm_merge[0][warp_id * 8 + i] = best;
        if (best != 0ULL && t0 == best) {
            t0 = t1;
            t1 = t2;
            t2 = 0ULL;
        }
    }
    __syncthreads();

    uint64_t* my_dst = cta_topk_u64 + (static_cast<size_t>(m) * static_cast<size_t>(n_ctas) + static_cast<size_t>(cta_x)) * 64u;
    if (tid < 64) my_dst[tid] = sm_merge[0][tid];
    __threadfence();

    if (tid == 0) {
        const int prev = atomicAdd(&retired_ctas[m], 1);
        sm_is_last = (prev == n_ctas - 1) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last == 0) return;

    // Last retiring CTA: load `sm_x4`, merge all 16 CTA Top-64 lists -> `seed_k` distinct proxy seeds!
    const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
    sm_x4[tid] = src_x4[tid];
    sm_x4[tid + 256] = src_x4[tid + 256];

    const uint64_t* row_ctas = cta_topk_u64 + static_cast<size_t>(m) * static_cast<size_t>(n_ctas) * 64u;
    {
        const uint64_t* a = row_ctas + static_cast<size_t>(warp_id * 2) * 64u;
        const uint64_t* b = row_ctas + static_cast<size_t>(warp_id * 2 + 1) * 64u;
        warp_merge_128_to_k(a, 64, b, 64, sm_merge[warp_id], seed_k, lane);
    }
    __syncthreads();

    if (warp_id < 4) {
        warp_merge_128_to_k(sm_merge[warp_id * 2], seed_k, sm_merge[warp_id * 2 + 1], seed_k, sm_merge[warp_id * 2], seed_k, lane);
    }
    __syncthreads();

    if (warp_id < 2) {
        warp_merge_128_to_k(sm_merge[warp_id * 4], seed_k, sm_merge[warp_id * 4 + 2], seed_k, sm_merge[warp_id * 4], seed_k, lane);
    }
    __syncthreads();

    if (warp_id == 0) {
        warp_merge_128_to_k(sm_merge[0], seed_k, sm_merge[4], seed_k, sm_merge[0], seed_k, lane);
        __syncwarp();
        // Extract `seed_k` distinct seed IDs into `sm_merge[2][0..seed_k)` and backfill any empty slots.
        if (lane == 0) {
            int32_t* seed_ids = reinterpret_cast<int32_t*>(&sm_merge[2][0]);
            for (int s = 0; s < seed_k; ++s) {
                const uint64_t k = sm_merge[0][s];
                seed_ids[s] = (k != 0ULL) ? unpack_lex_id(k) : -1;
            }
            int32_t next_fb = 0;
            for (int s = 0; s < seed_k; ++s) {
                if (seed_ids[s] >= 0 && seed_ids[s] < kQ4Vocab && seed_ids[s] != forbid_id) continue;
                while (next_fb < kQ4Vocab) {
                    const int32_t cand = next_fb++;
                    if (cand == forbid_id) continue;
                    bool dup = false;
                    for (int p = 0; p < s; ++p) {
                        if (seed_ids[p] == cand) { dup = true; break; }
                    }
                    if (!dup) {
                        seed_ids[s] = cand;
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();

    // All 8 warps evaluate exact BF16 dot products for all `seed_k` distinct seed rows.
    const int32_t* seed_ids = reinterpret_cast<const int32_t*>(&sm_merge[2][0]);
    if (tid < 64) sm_merge[1][tid] = 0ULL;
    __syncthreads();
    for (int s = warp_id; s < seed_k; s += 8) {
        const int32_t v = seed_ids[s];
        uint64_t key = 0ULL;
        if (v >= 0 && v < kQ4Vocab && v != forbid_id) {
            const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
            key = pack_lex_key(sc, v);
        }
        if (lane == 0) sm_merge[1][s] = key;
    }
    __syncthreads();

    // Warp 0 selects the `eff_k`-th highest exact key in registers (`STACK: 0`) and resets `retired_ctas[m]`.
    if (warp_id == 0) {
        uint64_t k0 = sm_merge[1][lane];
        uint64_t k1 = sm_merge[1][lane + 32];
        uint64_t kth_key = 0ULL;
        for (int i = 0; i < eff_k; ++i) {
            uint64_t best = (k0 > k1) ? k0 : k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t other = shfl_xor_u64(best, off);
                if (other > best) best = other;
            }
            if (i == eff_k - 1) kth_key = best;
            if (best != 0ULL) {
                if (k0 == best) k0 = 0ULL;
                else if (k1 == best) k1 = 0ULL;
            }
        }
        if (lane == 0) {
            if (kth_key == 0ULL) {
                out_tau[m] = neg_inf();
            } else {
                const float tau_val = ord_u32_to_float(static_cast<uint32_t>(kth_key >> 32));
                out_tau[m] = (!(tau_val == tau_val) || tau_val <= -1.0e29f) ? neg_inf() : tau_val;
            }
            retired_ctas[m] = 0;
        }
    }
}

// CH8. Stage 2 (`#816`): Outward-Rounded Cauchy-Schwarz Ballot Prune for Top-K (`0 B` SMEM).
// Retains EVERY eligible `v ∈ [0, V)` satisfying `!(U[m][v] < tau[m])` (preserving exact ties).
// Grid: `(243, M)`, Block: `256` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 6) q4_cert_head_prune_ballot_topk(
    const float* hat_d_buf,
    const float2* __restrict__ bounds,
    const float2* nu_delta,
    const float* tau_buf,
    int32_t* __restrict__ suspect_rows,
    int32_t* suspect_count,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    hat_d_buf = pdl_in(hat_d_buf);
    nu_delta = pdl_in(nu_delta);
    tau_buf = pdl_in(tau_buf);
    suspect_count = pdl_in_mut(suspect_count);

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    if (fault_mode == 8 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) suspect_count[16384] = 1;
        return;
    }

    const float2 nd = nu_delta[m];
    const float nu_m = nd.x;
    const float dl_m = nd.y;
    const float tau = tau_buf[m];
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kQ4Vocab;
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
    const int base_v = static_cast<int>(blockIdx.x) * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < kQ4Vocab && v != forbid_id) {
            const float hat_d = hat_row[v];
            const float2 bp = bounds[v];
            const float err = add_ru(fma_ru(nu_m, bp.x, mul_ru(dl_m, bp.y)), 1.0e-5f);
            const float U = add_ru(hat_d, err);
            keep = !(U < tau);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int out_base = 0;
            if (lane == leader) {
                out_base = atomicAdd(&suspect_count[m], __popc(mask));
            }
            out_base = __shfl_sync(0xFFFFFFFFu, out_base, leader);
            if (keep) {
                const int slot = out_base + __popc(mask & ((1u << lane) - 1u));
                if (slot < static_cast<int>(kQ4ChMaxSuspects)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

// CH9. Stage 3 (`#816`): Exact Suspect Top-K Verification + Graph-Safe Overflow Fallback.
// Evaluates exact BF16 dot products across `16` CTAs (`128` warps/token) over `suspect_rows`
// (or full `V = 248,320` on `cnt > kQ4ChMaxSuspects || cnt < K`), merges into exact descending
// Top-K `(out_ids, out_logits)` with `0-ULP` lowest-ID tie-break, plus optional `extra_ids[m]`
// at slot `64` when `out_stride == 65`.
// Grid: `(16, M)`, Block: `256` (`12,304 B` SMEM, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_exact_verify_topk(
    const uint16_t* __restrict__ w_bf16,
    const float* x_f32,
    const float* hat_d_buf,              // [M, 248320] for zero-VRAM overflow streaming prune
    const float2* __restrict__ bounds,   // [248320]
    const float2* nu_delta,              // [M]
    const float* tau_buf,                // [M]
    const int32_t* suspect_rows,
    const int32_t* suspect_count,
    uint64_t* __restrict__ cta_topk_u64, // [M, n_ctas, 64]
    int32_t* retired_ctas,               // [M]
    const int32_t* extra_ids,            // optional [M] (evaluated into slot 64 if out_stride == 65)
    int32_t* __restrict__ out_ids,       // [M, out_stride]
    float* __restrict__ out_logits,      // [M, out_stride]
    int32_t k_val,
    int32_t out_stride,
    int32_t forbid_id,
    int32_t fault_mode) {
    using namespace q4_cert_head;
    __shared__ float4 sm_x4[kQ4D >> 2];     // 8,192 B
    __shared__ uint64_t sm_merge[8][64];    // 4,096 B (during loop: [0]=cta_top, [1]=cand_buf)
    __shared__ uint64_t sm_min_key;         //     8 B
    __shared__ int32_t sm_cand_cnt;         //     4 B

    x_f32 = pdl_in(x_f32);
    hat_d_buf = pdl_in(hat_d_buf);
    nu_delta = pdl_in(nu_delta);
    tau_buf = pdl_in(tau_buf);
    suspect_rows = pdl_in(suspect_rows);
    suspect_count = pdl_in(suspect_count);
    retired_ctas = pdl_in_mut(retired_ctas);

    const int m = static_cast<int>(blockIdx.y);
    const int cta_x = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 9 && cta_x == 0 && m == 0) {
        if (tid == 0) out_ids[16384] = 0;
        return;
    }

    const int eff_k = (k_val < 1) ? 1 : ((k_val > 64) ? 64 : k_val);

    const float4* src_x4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(m) * (kQ4D >> 2);
    sm_x4[tid] = src_x4[tid];
    sm_x4[tid + 256] = src_x4[tid + 256];
    if (tid < 64) {
        sm_merge[0][tid] = 0ULL;
        sm_merge[1][tid] = 0ULL;
    }
    if (tid == 0) {
        sm_min_key = 0ULL;
        sm_cand_cnt = 0;
    }
    __syncthreads();

    const int32_t cnt = suspect_count[m];
    const bool underflow_full = (cnt < eff_k);
    const bool overflow_stream = (cnt > static_cast<int32_t>(kQ4ChMaxSuspects)) && !underflow_full;

    if (!underflow_full && !overflow_stream) {
        // Fast compacted suspect-list path (`eff_k <= cnt <= 16,384`): balanced across all `n_ctas`.
        const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kQ4ChMaxSuspects;
        const int wave_stride = n_ctas * 8;
        for (int wave_base = cta_x * 8; wave_base < cnt; wave_base += wave_stride) {
            const uint64_t cur_min = sm_min_key;
            const int idx = wave_base + warp_id;
            if (idx < cnt) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < kQ4Vocab && v != forbid_id) {
                    const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                    const uint64_t key = pack_lex_key(sc, v);
                    if (lane == 0 && key > cur_min) {
                        const int pos = atomicAdd(&sm_cand_cnt, 1);
                        if (pos < 64) sm_merge[1][pos] = key;
                    }
                }
            }
            __syncthreads();
            const int cand_n = sm_cand_cnt;
            if (cand_n >= 56) {
                if (warp_id == 0) {
                    const int eff_c = (cand_n > 64) ? 64 : cand_n;
                    warp_merge_128_to_k(sm_merge[0], eff_k, sm_merge[1], eff_c, sm_merge[2], eff_k, lane);
                    __syncwarp();
                    if (lane < eff_k) sm_merge[0][lane] = sm_merge[2][lane];
                    if (lane + 32 < eff_k) sm_merge[0][lane + 32] = sm_merge[2][lane + 32];
                    if (lane == 0) {
                        sm_min_key = sm_merge[2][eff_k - 1];
                        sm_cand_cnt = 0;
                    }
                }
                __syncthreads();
            }
        }
    } else if (overflow_stream) {
        // Zero-extra-VRAM overflow streaming prune (`cnt > 16,384` but `cnt >= eff_k`):
        // Each warp tests 32 rows in parallel via outward-rounded Cauchy-Schwarz `!(U < tau)`,
        // evaluating exact BF16 ONLY on surviving rows (e.g. 23,676 instead of 248,320 -> 10.5x less DRAM!).
        const float2 nd = nu_delta[m];
        const float nu_m = nd.x;
        const float dl_m = nd.y;
        const float tau = tau_buf[m];
        const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kQ4Vocab;
        const int block_stride = n_ctas * 256; // 8 warps * 32 rows/warp = 256 rows/CTA/step
        for (int blk_base = cta_x * 256; blk_base < kQ4Vocab; blk_base += block_stride) {
            const int warp_v0 = blk_base + warp_id * 32;
            const int v_test = warp_v0 + lane;
            bool keep = false;
            if (v_test < kQ4Vocab && v_test != forbid_id) {
                const float hat_d = hat_row[v_test];
                const float2 bp = bounds[v_test];
                const float err = add_ru(fma_ru(nu_m, bp.x, mul_ru(dl_m, bp.y)), 1.0e-5f);
                const float U = add_ru(hat_d, err);
                keep = !(U < tau);
            }
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            uint64_t* sm_cands = &sm_merge[1][0]; // 4 * 64 = 256 slots (exact max for 8 warps * 32 rows!)
            while (mask != 0u) {
                const int bit = __ffs(mask) - 1;
                mask &= (mask - 1u);
                const int32_t v = warp_v0 + bit;
                const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                const uint64_t key = pack_lex_key(sc, v);
                if (lane == 0 && key > sm_min_key) {
                    const int pos = atomicAdd(&sm_cand_cnt, 1);
                    if (pos < 256) sm_cands[pos] = key;
                }
            }
            __syncthreads();
            const int cand_n = sm_cand_cnt;
            if (cand_n > 0) {
                if (warp_id == 0) {
                    const int eff_c = (cand_n > 256) ? 256 : cand_n;
                    for (int off = 0; off < eff_c; off += 64) {
                        const int chunk = (eff_c - off > 64) ? 64 : (eff_c - off);
                        warp_merge_128_to_k(sm_merge[0], eff_k, sm_cands + off, chunk, sm_merge[5], eff_k, lane);
                        __syncwarp();
                        if (lane < eff_k) sm_merge[0][lane] = sm_merge[5][lane];
                        if (lane + 32 < eff_k) sm_merge[0][lane + 32] = sm_merge[5][lane + 32];
                        __syncwarp();
                    }
                    if (lane == 0) {
                        sm_min_key = sm_merge[0][eff_k - 1];
                        sm_cand_cnt = 0;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        // Unconditional full-vocab safety fallback (`cnt < eff_k`): evaluates every eligible row.
        const int wave_stride = n_ctas * 8;
        for (int wave_base = cta_x * 8; wave_base < kQ4Vocab; wave_base += wave_stride) {
            const uint64_t cur_min = sm_min_key;
            const int32_t v = wave_base + warp_id;
            if (v < kQ4Vocab && v != forbid_id) {
                const float sc = eval_exact_row_warp(w_bf16, v, sm_x4, lane);
                const uint64_t key = pack_lex_key(sc, v);
                if (lane == 0 && key > cur_min) {
                    const int pos = atomicAdd(&sm_cand_cnt, 1);
                    if (pos < 64) sm_merge[1][pos] = key;
                }
            }
            __syncthreads();
            const int cand_n = sm_cand_cnt;
            if (cand_n >= 56) {
                if (warp_id == 0) {
                    const int eff_c = (cand_n > 64) ? 64 : cand_n;
                    warp_merge_128_to_k(sm_merge[0], eff_k, sm_merge[1], eff_c, sm_merge[2], eff_k, lane);
                    __syncwarp();
                    if (lane < eff_k) sm_merge[0][lane] = sm_merge[2][lane];
                    if (lane + 32 < eff_k) sm_merge[0][lane + 32] = sm_merge[2][lane + 32];
                    if (lane == 0) {
                        sm_min_key = sm_merge[2][eff_k - 1];
                        sm_cand_cnt = 0;
                    }
                }
                __syncthreads();
            }
        }
    }
    if (sm_cand_cnt > 0) {
        if (warp_id == 0) {
            const int eff_c = (sm_cand_cnt > 64) ? 64 : sm_cand_cnt;
            warp_merge_128_to_k(sm_merge[0], eff_k, sm_merge[1], eff_c, sm_merge[2], eff_k, lane);
            __syncwarp();
            if (lane < eff_k) sm_merge[0][lane] = sm_merge[2][lane];
            if (lane + 32 < eff_k) sm_merge[0][lane + 32] = sm_merge[2][lane + 32];
            if (lane == 0) sm_cand_cnt = 0;
        }
        __syncthreads();
    }

    // Write this CTA's local Top-K to global staging buffer `cta_topk_u64[m][cta_x][0..63]`.
    uint64_t* my_dst = cta_topk_u64 + (static_cast<size_t>(m) * static_cast<size_t>(n_ctas) + static_cast<size_t>(cta_x)) * 64u;
    if (tid < 64) {
        my_dst[tid] = (tid < eff_k) ? sm_merge[0][tid] : 0ULL;
    }
    __threadfence();

    __shared__ int sm_is_last;
    if (tid == 0) {
        const int prev = atomicAdd(&retired_ctas[m], 1);
        sm_is_last = (prev == n_ctas - 1) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last == 0) return;

    // Last retiring CTA merges all `n_ctas` (power of 2 in {16, 32, 64, 128}) -> 8 -> 4 -> 2 -> 1!
    const uint64_t* row_ctas = cta_topk_u64 + static_cast<size_t>(m) * static_cast<size_t>(n_ctas) * 64u;
    // Pass 1 (all 8 warps): each warp reduces `n_ctas / 8` CTAs into `sm_merge[warp_id]`.
    {
        const int per_warp = n_ctas >> 3;
        const int base_cta = warp_id * per_warp;
        const uint64_t* a = row_ctas + static_cast<size_t>(base_cta) * 64u;
        const uint64_t* b = row_ctas + static_cast<size_t>(base_cta + 1) * 64u;
        warp_merge_128_to_k(a, eff_k, b, eff_k, sm_merge[warp_id], eff_k, lane);
        __syncwarp();
        for (int c = 2; c < per_warp; ++c) {
            const uint64_t* nxt = row_ctas + static_cast<size_t>(base_cta + c) * 64u;
            warp_merge_128_to_k(sm_merge[warp_id], eff_k, nxt, eff_k, sm_merge[warp_id], eff_k, lane);
            __syncwarp();
        }
    }
    __syncthreads();

    // Pass 2 (warps 0..3): disjoint pairs `(0,1)->0, (2,3)->2, (4,5)->4, (6,7)->6` (0 WAR race!).
    if (warp_id < 4) {
        warp_merge_128_to_k(
            sm_merge[warp_id * 2], eff_k,
            sm_merge[warp_id * 2 + 1], eff_k,
            sm_merge[warp_id * 2], eff_k, lane);
    }
    __syncthreads();

    // Pass 3 (warps 0..1): disjoint pairs `(0,2)->0, (4,6)->4` (0 WAR race!).
    if (warp_id < 2) {
        warp_merge_128_to_k(
            sm_merge[warp_id * 4], eff_k,
            sm_merge[warp_id * 4 + 2], eff_k,
            sm_merge[warp_id * 4], eff_k, lane);
    }
    __syncthreads();

    // Pass 4 (warp 0): final merge `(0,4)->0`.
    // Simultaneously, warp 1 evaluates optional `extra_ids[m]` (speculative verify draft token).
    if (warp_id == 0) {
        warp_merge_128_to_k(sm_merge[0], eff_k, sm_merge[4], eff_k, sm_merge[0], eff_k, lane);
    } else if (warp_id == 1 && out_stride == 65) {
        const int32_t ex_id = (extra_ids != nullptr) ? extra_ids[m] : -1;
        float ex_lg = -1.0e30f;
        if (ex_id >= 0 && ex_id < kQ4Vocab && ex_id != forbid_id) {
            ex_lg = eval_exact_row_warp(w_bf16, ex_id, sm_x4, lane);
        }
        if (lane == 0) {
            out_ids[static_cast<size_t>(m) * 65u + 64u] = ex_id;
            out_logits[static_cast<size_t>(m) * 65u + 64u] = ex_lg;
        }
    }
    __syncthreads();

    const int write_lim = (out_stride < 64) ? out_stride : 64;
    if (tid < write_lim) {
        const size_t dst_idx = static_cast<size_t>(m) * static_cast<size_t>(out_stride) + static_cast<size_t>(tid);
        if (tid < eff_k) {
            const uint64_t key = sm_merge[0][tid];
            if (key != 0ULL) {
                out_ids[dst_idx] = unpack_lex_id(key);
                out_logits[dst_idx] = ord_u32_to_float(static_cast<uint32_t>(key >> 32));
            } else {
                out_ids[dst_idx] = -1;
                out_logits[dst_idx] = -1.0e30f;
            }
        } else {
            out_ids[dst_idx] = -1;
            out_logits[dst_idx] = -1.0e30f;
        }
    }
}

// ============================================================================
// V10 (`#524`): 2-Launch Batched 40-Layer Speculative Rollback (`141` nodes -> `2` nodes!)
// ============================================================================

// V10a. Fused 30x GDN `conv_state` + 10x QSA `idx_raw_k_ring` + 1x PLE `conv_hist4` Rollback (`0` DtoD memcpys!).
// `rb_meta_u64`: `[41 * 4 + 15]` `uint64_t`:
//   - `y in 0..29` (GDN `gi = y`): `[saved_qkv_in[gi], gdn_conv0[gi], conv_state[gi], 0]`
//   - `y in 30..39` (QSA `qi = y - 30`): `[saved_idx_proj[qi], qsa_idx_ring0[qi], idx_raw_k_ring[qi], 0]`
//   - `y == 40` (PLE): `[0, 0, ple_conv_hist4, 0]`, with `ple_snaps[0..14]` at `rb_meta_u64[164 .. 178]`!
// Grid: `(32, 41)`, Block: `256` (`0 B` SMEM, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_rb_conv_qsa_all(
    const uint64_t* __restrict__ rb_meta_u64,
    const int* __restrict__ step_metas,
    int k_keep) {
    const int y = static_cast<int>(blockIdx.y);
    const int sp = step_metas[1];
    const int split_parent = step_metas[32];
    const int split_m = step_metas[33];
    const int win_branch_m = step_metas[34];
    const int last_row = step_metas[35];
    const int tree_mode = step_metas[36];
    auto row_of = [&](int t) -> int {
        if (tree_mode != 0) return step_metas[85 + t];
        return (win_branch_m != 0 && t > split_parent) ? (split_m + (t - split_parent - 1)) : t;
    };

    if (y < 30) {
        const float* __restrict__ qkv_in = reinterpret_cast<const float*>(rb_meta_u64[y * 4 + 0]);
        const float* __restrict__ conv0  = reinterpret_cast<const float*>(rb_meta_u64[y * 4 + 1]);
        float* __restrict__ conv_state   = reinterpret_cast<float*>(rb_meta_u64[y * 4 + 2]);
        const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        const float s0 = conv0[0 * 8192 + ch];
        const float s1 = conv0[1 * 8192 + ch];
        const float s2 = conv0[2 * 8192 + ch];
        const float s3 = conv0[3 * 8192 + ch];
        auto get4 = [&](int idx) -> float {
            return (idx & 2) ? ((idx & 1) ? s3 : s2) : ((idx & 1) ? s1 : s0);
        };
        float c0 = get4((sp + 1) & 3);
        float c1 = get4((sp + 2) & 3);
        float c2 = get4((sp + 3) & 3);
        const int t0 = (k_keep > 3) ? (k_keep - 3) : 0;
        for (int t = t0; t < k_keep; ++t) {
            c0 = c1;
            c1 = c2;
            c2 = qkv_in[static_cast<size_t>(row_of(t)) * 8192u + ch];
        }
        float o0 = s0, o1 = s1, o2 = s2, o3 = s3;
        auto set4 = [&](int idx, float v) {
            if (idx == 0) o0 = v;
            else if (idx == 1) o1 = v;
            else if (idx == 2) o2 = v;
            else o3 = v;
        };
        const int end_pos = sp + k_keep;
        set4((end_pos + 1) & 3, c0);
        set4((end_pos + 2) & 3, c1);
        set4((end_pos + 3) & 3, c2);
        conv_state[0 * 8192 + ch] = o0;
        conv_state[1 * 8192 + ch] = o1;
        conv_state[2 * 8192 + ch] = o2;
        conv_state[3 * 8192 + ch] = o3;
        return;
    }

    if (y < 40) {
        const int qi = y - 30;
        const uint64_t* __restrict__ qkv_ptrs = rb_meta_u64 + 180u + static_cast<size_t>(qi) * 6u;
        if (blockIdx.x == 0) {
            if (threadIdx.x >= 128) return;
            const uint64_t dst_u = rb_meta_u64[y * 4 + 2];
            if (dst_u == 0ULL) return;
            const float* __restrict__ idx_proj = reinterpret_cast<const float*>(rb_meta_u64[y * 4 + 0]);
            const float* __restrict__ ring0    = reinterpret_cast<const float*>(rb_meta_u64[y * 4 + 1]);
            float* __restrict__ ring_dst       = reinterpret_cast<float*>(dst_u);
            const int d = static_cast<int>(threadIdx.x);
            float r0 = ring0[0 * 128 + d];
            float r1 = ring0[1 * 128 + d];
            float r2 = ring0[2 * 128 + d];
            float r3 = ring0[3 * 128 + d];
            const int t0 = (k_keep > 4) ? (k_keep - 4) : 0;
            for (int t = t0; t < k_keep; ++t) {
                const float v = idx_proj[static_cast<size_t>(row_of(t)) * 640u + 512u + d];
                const int sl = (sp + t) & 3;
                if (sl == 0) r0 = v;
                else if (sl == 1) r1 = v;
                else if (sl == 2) r2 = v;
                else r3 = v;
            }
            ring_dst[0 * 128 + d] = r0;
            ring_dst[1 * 128 + d] = r1;
            ring_dst[2 * 128 + d] = r2;
            ring_dst[3 * 128 + d] = r3;
            if (tree_mode != 0 && qkv_ptrs[4] != 0ULL && qkv_ptrs[5] != 0ULL) {
                uint16_t* __restrict__ idx_blk = reinterpret_cast<uint16_t*>(qkv_ptrs[4]);
                const uint16_t* __restrict__ alt_blk = reinterpret_cast<const uint16_t*>(qkv_ptrs[5]);
                for (int t = 0; t < k_keep; ++t) {
                    const int pos = sp + t;
                    if ((pos & 3) == 3) {
                        const int r = row_of(t);
                        idx_blk[static_cast<size_t>(pos >> 2) * 128u + d] =
                            alt_blk[static_cast<size_t>(r) * 128u + d];
                    }
                }
            } else if (win_branch_m != 0 && qkv_ptrs[4] != 0ULL && qkv_ptrs[5] != 0ULL) {
                uint16_t* __restrict__ idx_blk = reinterpret_cast<uint16_t*>(qkv_ptrs[4]);
                const uint16_t* __restrict__ alt_blk = reinterpret_cast<const uint16_t*>(qkv_ptrs[5]);
                for (int t = split_parent + 1; t < k_keep; ++t) {
                    const int pos = sp + t;
                    if ((pos & 3) == 3) {
                        idx_blk[static_cast<size_t>(pos >> 2) * 128u + d] =
                            alt_blk[static_cast<size_t>((pos >> 2) & 3) * 128u + d];
                    }
                }
            }
            return;
        }
        if ((win_branch_m != 0 || tree_mode != 0) && (blockIdx.x == 1 || blockIdx.x == 2)) {
            const int hkv = static_cast<int>(blockIdx.x) - 1;
            const int d = static_cast<int>(threadIdx.x);
            void* k_cache = reinterpret_cast<void*>(qkv_ptrs[0]);
            void* v_cache = reinterpret_cast<void*>(qkv_ptrs[1]);
            uint16_t* k_scales = reinterpret_cast<uint16_t*>(qkv_ptrs[2]);
            uint16_t* v_scales = reinterpret_cast<uint16_t*>(qkv_ptrs[3]);
            const int kv_mode = static_cast<int>(rb_meta_u64[y * 4 + 3]);
            if (tree_mode != 0) {
                for (int m = 0; m < k_keep; ++m) {
                    const int r = step_metas[85 + m];
                    if (r == m) continue;
                    const size_t src_hs = static_cast<size_t>(sp + r) * 2u + hkv;
                    const size_t dst_hs = static_cast<size_t>(sp + m) * 2u + hkv;
                    if (kv_mode == 2 && k_scales != nullptr) {
                        if (d < 32) {
                            reinterpret_cast<uint32_t*>(k_cache)[dst_hs * 32u + d] =
                                reinterpret_cast<const uint32_t*>(k_cache)[src_hs * 32u + d];
                            reinterpret_cast<uint32_t*>(v_cache)[dst_hs * 32u + d] =
                                reinterpret_cast<const uint32_t*>(v_cache)[src_hs * 32u + d];
                        }
                        if (d < 8) {
                            k_scales[dst_hs * 8u + d] = k_scales[src_hs * 8u + d];
                            v_scales[dst_hs * 8u + d] = v_scales[src_hs * 8u + d];
                        }
                    } else if (k_scales != nullptr) {
                        if (d < 64) {
                            reinterpret_cast<uint32_t*>(k_cache)[dst_hs * 64u + d] =
                                reinterpret_cast<const uint32_t*>(k_cache)[src_hs * 64u + d];
                            reinterpret_cast<uint32_t*>(v_cache)[dst_hs * 64u + d] =
                                reinterpret_cast<const uint32_t*>(v_cache)[src_hs * 64u + d];
                        }
                        if (d == 0) {
                            k_scales[dst_hs] = k_scales[src_hs];
                            v_scales[dst_hs] = v_scales[src_hs];
                        }
                    } else {
                        reinterpret_cast<uint16_t*>(k_cache)[dst_hs * 256u + d] =
                            reinterpret_cast<const uint16_t*>(k_cache)[src_hs * 256u + d];
                        reinterpret_cast<uint16_t*>(v_cache)[dst_hs * 256u + d] =
                            reinterpret_cast<const uint16_t*>(v_cache)[src_hs * 256u + d];
                    }
                }
            } else {
                const int acc_m = k_keep - (split_parent + 1);
                for (int m = 0; m < acc_m; ++m) {
                    const size_t src_hs = static_cast<size_t>(sp + split_m + m) * 2u + hkv;
                    const size_t dst_hs = static_cast<size_t>(sp + split_parent + 1 + m) * 2u + hkv;
                    if (kv_mode == 2 && k_scales != nullptr) {
                        if (d < 32) {
                            reinterpret_cast<uint32_t*>(k_cache)[dst_hs * 32u + d] =
                                reinterpret_cast<const uint32_t*>(k_cache)[src_hs * 32u + d];
                            reinterpret_cast<uint32_t*>(v_cache)[dst_hs * 32u + d] =
                                reinterpret_cast<const uint32_t*>(v_cache)[src_hs * 32u + d];
                        }
                        if (d < 8) {
                            k_scales[dst_hs * 8u + d] = k_scales[src_hs * 8u + d];
                            v_scales[dst_hs * 8u + d] = v_scales[src_hs * 8u + d];
                        }
                    } else if (k_scales != nullptr) {
                        if (d < 64) {
                            reinterpret_cast<uint32_t*>(k_cache)[dst_hs * 64u + d] =
                                reinterpret_cast<const uint32_t*>(k_cache)[src_hs * 64u + d];
                            reinterpret_cast<uint32_t*>(v_cache)[dst_hs * 64u + d] =
                                reinterpret_cast<const uint32_t*>(v_cache)[src_hs * 64u + d];
                        }
                        if (d == 0) {
                            k_scales[dst_hs] = k_scales[src_hs];
                            v_scales[dst_hs] = v_scales[src_hs];
                        }
                    } else {
                        reinterpret_cast<uint16_t*>(k_cache)[dst_hs * 256u + d] =
                            reinterpret_cast<const uint16_t*>(k_cache)[src_hs * 256u + d];
                        reinterpret_cast<uint16_t*>(v_cache)[dst_hs * 256u + d] =
                            reinterpret_cast<const uint16_t*>(v_cache)[src_hs * 256u + d];
                    }
                }
            }
        }
        return;
    }

    const uint64_t ple_dst_u = rb_meta_u64[40 * 4 + 2];
    if (ple_dst_u == 0ULL || last_row < 0 || last_row >= 16) return;
    const float* __restrict__ ple_src = reinterpret_cast<const float*>(rb_meta_u64[41 * 4 + last_row]);
    float* __restrict__ ple_dst       = reinterpret_cast<float*>(ple_dst_u);
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    ple_dst[0 * 8192 + ch] = ple_src[0 * 8192 + ch];
    ple_dst[1 * 8192 + ch] = ple_src[1 * 8192 + ch];
    ple_dst[2 * 8192 + ch] = ple_src[2 * 8192 + ch];
    ple_dst[3 * 8192 + ch] = ple_src[3 * 8192 + ch];
}

// V10b. Batched All-30-Layer Q-less GDN Recurrent SSM Rollback / Commit (`1` launch, 8x CTA-coarsened, #627).
// `rb_gdn_u64`: `[30 * 6]` `uint64_t` (`[saved_qkv_norm, saved_a, saved_b, a_log, dt_bias, ssm_state]` per GDN layer).
// Grid: `(64, 30)` (2 CTAs per `(hv, gi)`, 64 rows/CTA = 8 tiles x 8 rows), Block: `256` (`12.13 KiB` SMEM -> `4 CTAs/SM`,
// `0` Q loads, `0` `S @ q`, `0` inner-loop global `v` loads, `0-ULP == q4_gdn_decode_step`, `STACK: 0`!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_rb_gdn_ssm_all(
    const uint64_t* __restrict__ rb_gdn_u64,
    const int* __restrict__ step_metas,
    int k_keep) {
    const int gi = static_cast<int>(blockIdx.y);
    const uint64_t* __restrict__ row_p = rb_gdn_u64 + static_cast<size_t>(gi) * 6u;
    const float* __restrict__ qkv_norm   = reinterpret_cast<const float*>(row_p[0]);
    const float* __restrict__ a_raw      = reinterpret_cast<const float*>(row_p[1]);
    const float* __restrict__ b_raw      = reinterpret_cast<const float*>(row_p[2]);
    const uint16_t* __restrict__ a_log   = reinterpret_cast<const uint16_t*>(row_p[3]);
    const uint16_t* __restrict__ dt_bias = reinterpret_cast<const uint16_t*>(row_p[4]);
    float* __restrict__ ssm_state        = reinterpret_cast<float*>(row_p[5]);

    const int hv = static_cast<int>(blockIdx.x) >> 1;
    const int half = static_cast<int>(blockIdx.x) & 1;
    const int hk = hv >> 1;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float db = bf16_to_f32(dt_bias[hv]);
    const int split_parent = step_metas[32];
    const int split_m = step_metas[33];
    const int win_branch_m = step_metas[34];
    const int tree_mode = step_metas[36];
    const bool is_linear = (tree_mode == 0 && win_branch_m == 0);
    auto row_of = [&](int j) -> int {
        if (is_linear) return j;
        if (tree_mode != 0) return step_metas[85 + j];
        return (j > split_parent) ? (split_m + (j - split_parent - 1)) : j;
    };

    __shared__ float4 s_k[16][32];
    __shared__ float s_v[16][64];
    __shared__ float s_dec[16];
    __shared__ float s_bet[16];

    const int cnt = (k_keep < 16) ? k_keep : 16;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int j = warp * 2 + u;
        if (j < cnt) {
            const int rj = row_of(j);
            const float* base = qkv_norm + static_cast<size_t>(rj) * 8192u;
            s_k[j][lane] = reinterpret_cast<const float4*>(base + 2048u + hk * 128u)[lane];
            if (lane < 16) {
                reinterpret_cast<float4*>(s_v[j])[lane] =
                    reinterpret_cast<const float4*>(base + 4096u + hv * 128u + half * 64u)[lane];
            }
        }
    }
    if (warp == 0 && lane < cnt) {
        const int rl = row_of(lane);
        const float sp = softplus_f32(a_raw[rl * 32 + hv] + db);
        s_dec[lane] = ptx_exp(-al * sp);
        s_bet[lane] = sigmoid_f32(b_raw[rl * 32 + hv]);
    }
    __syncthreads();

    float* S_head = ssm_state + static_cast<size_t>(hv) * 128u * 128u;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        const int loc_row = tile * 8 + warp;
        const int row = half * 64 + loc_row;
        float4* __restrict__ s_ptr4 = reinterpret_cast<float4*>(S_head + static_cast<size_t>(row) * 128u);
        float4 s = s_ptr4[lane];
        #pragma unroll 1
        for (int j = 0; j < cnt; ++j) {
            const float4 kv = s_k[j][lane];
            const float v_row = s_v[j][loc_row];
            const float decay = s_dec[j];
            const float beta = s_bet[j];

            s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
            float pred = fmaf(s.x, kv.x, fmaf(s.y, kv.y, fmaf(s.z, kv.z, s.w * kv.w)));
            pred = warp_sum(pred);
            const float delta = (v_row - pred) * beta;
            s.x = fmaf(delta, kv.x, s.x);
            s.y = fmaf(delta, kv.y, s.y);
            s.z = fmaf(delta, kv.z, s.z);
            s.w = fmaf(delta, kv.w, s.w);
        }
        s_ptr4[lane] = s;
    }
}

// SM1. Stage 1 of Top-64 Sampling Candidate Extraction (`64` chunks x `3,880` tokens = `248,320` vocab!).
// Zero local arrays (`STACK: 0`), `Grid = (64, B)`, `Block = 256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_sample_top64_part(
    const float* logits,              // [B, 248320]
    float* __restrict__ part_out,     // [B, 64, 4]: (v0, bitcast_i0, v1, bitcast_i1)
    int forbid_id) {
    q4_pdl_wait();
    const int ch = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int kChunk4 = 970; // 970 * 4 = 3,880; 64 * 3,880 = 248,320 exact!
    const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(r) * kQ4Vocab) + ch * kChunk4;
    const int base_ch = ch * (kChunk4 * 4);

    float v0 = -1.0e30f, v1 = -1.0e30f;
    int i0 = 0x7fffffff, i1 = 0x7fffffff;

    auto push = [&](float raw, int idx) {
        const float x = (idx == forbid_id) ? -1.0e30f : raw;
        if (x > v0 || (x == v0 && idx < i0)) {
            v1 = v0;
            i1 = i0;
            v0 = x;
            i0 = idx;
        } else if (x > v1 || (x == v1 && idx < i1)) {
            v1 = x;
            i1 = idx;
        }
    };

    for (int u = tid; u < kChunk4; u += 256) {
        const float4 f = row4[u];
        const int b = base_ch + (u << 2);
        push(f.x, b + 0);
        push(f.y, b + 1);
        push(f.z, b + 2);
        push(f.w, b + 3);
    }

    __shared__ float sw_v[16];
    __shared__ int sw_i[16];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float cv = v0;
        int ci = i0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp * 2 + k] = cv;
            sw_i[warp * 2 + k] = ci;
        }
        if (i0 == ci) {
            v0 = v1;
            i0 = i1;
            v1 = -1.0e30f;
            i1 = 0x7fffffff;
        } else if (i1 == ci) {
            v1 = -1.0e30f;
            i1 = 0x7fffffff;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float mv = (lane < 16) ? sw_v[lane] : -1.0e30f;
        int mi = (lane < 16) ? sw_i[lane] : 0x7fffffff;
        float out_v0 = -1.0e30f, out_v1 = -1.0e30f;
        int out_i0 = 0x7fffffff, out_i1 = 0x7fffffff;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float cv = mv;
            int ci = mi;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cv || (ov == cv && oi < ci)) {
                    cv = ov;
                    ci = oi;
                }
            }
            if (k == 0) {
                out_v0 = cv;
                out_i0 = ci;
            } else {
                out_v1 = cv;
                out_i1 = ci;
            }
            if (mi == ci) {
                mv = -1.0e30f;
                mi = 0x7fffffff;
            }
        }
        if (lane == 0) {
            float* dst = part_out + (static_cast<size_t>(r) * 64u + ch) * 4u;
            dst[0] = out_v0;
            dst[1] = __int_as_float(out_i0);
            dst[2] = out_v1;
            dst[3] = __int_as_float(out_i1);
        }
    }
    q4_pdl_trigger();
}

// SM2. Stage 2 Top-64 Merge + Exact BF16 Rescoring (`w_bf16` or exact `logits`) + Draft Token Slot 64.
// Writes `65` `(id, exact_logit)` pairs per row directly to mapped-pinned host memory (`STACK: 0`!).
// Grid: `(1, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_sample_top64_exact(
    const float* part_in,                 // [B, 64, 4]
    const uint4* __restrict__ w_bf16,     // [248320, 256] (`2048` BF16s) or nullptr
    const float* x_f32,                   // [B, 2048]
    const float* exact_lg,                // [B, 248320] when `w_bf16 == nullptr`
    const int32_t* extra_id,              // optional [B] (`drafts[r]`, `-1` if none)
    int forbid_id,
    int32_t* __restrict__ out_ids,        // [B, 65]
    float* __restrict__ out_logits) {     // [B, 65]
    q4_pdl_wait();
    const int r = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sel_id[65];
    __shared__ float sel_lg[65];

    if (warp == 0) {
        const float* pin = part_in + static_cast<size_t>(r) * 256u;
        const int b0 = lane + 0, b1 = lane + 32, b2 = lane + 64, b3 = lane + 96;
        auto ld_v = [&](int j) { return pin[(j >> 1) * 4 + (j & 1) * 2]; };
        auto ld_i = [&](int j) { return __float_as_int(pin[(j >> 1) * 4 + (j & 1) * 2 + 1]); };
        float mv0 = ld_v(b0), mv1 = ld_v(b1), mv2 = ld_v(b2), mv3 = ld_v(b3);
        int mi0 = ld_i(b0), mi1 = ld_i(b1), mi2 = ld_i(b2), mi3 = ld_i(b3);

        for (int k = 0; k < 64; ++k) {
            float cv = mv0;
            int ci = mi0;
            if (mv1 > cv || (mv1 == cv && mi1 < ci)) { cv = mv1; ci = mi1; }
            if (mv2 > cv || (mv2 == cv && mi2 < ci)) { cv = mv2; ci = mi2; }
            if (mv3 > cv || (mv3 == cv && mi3 < ci)) { cv = mv3; ci = mi3; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cv || (ov == cv && oi < ci)) {
                    cv = ov;
                    ci = oi;
                }
            }
            if (lane == 0) sel_id[k] = (ci < kQ4Vocab) ? ci : -1;
            if (mi0 == ci) { mv0 = -1.0e30f; mi0 = 0x7fffffff; }
            if (mi1 == ci) { mv1 = -1.0e30f; mi1 = 0x7fffffff; }
            if (mi2 == ci) { mv2 = -1.0e30f; mi2 = 0x7fffffff; }
            if (mi3 == ci) { mv3 = -1.0e30f; mi3 = 0x7fffffff; }
        }
        if (lane == 0) {
            sel_id[64] = (extra_id != nullptr) ? extra_id[r] : -1;
        }
    }
    __syncthreads();

    if (w_bf16 != nullptr) {
        const float4* xr4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(r) * kQ4D);
        for (int k = warp; k < 65; k += 8) {
            const int id = sel_id[k];
            if (id < 0 || id >= kQ4Vocab || id == forbid_id) {
                if (lane == 0) sel_lg[k] = -1.0e30f;
                continue;
            }
            const uint4* wr = w_bf16 + static_cast<size_t>(id) * 256u;
            float acc = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int idx = lane + u * 32;
                const uint4 wv = wr[idx];
                const float4 x0 = xr4[idx * 2 + 0];
                const float4 x1 = xr4[idx * 2 + 1];
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), x0.x, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)),     x0.y, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), x0.z, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)),     x0.w, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), x1.x, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.z >> 16)),     x1.y, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), x1.z, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.w >> 16)),     x1.w, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) sel_lg[k] = acc;
        }
    } else {
        const float* row_lg = exact_lg + static_cast<size_t>(r) * kQ4Vocab;
        if (tid < 65) {
            const int id = sel_id[tid];
            sel_lg[tid] = (id >= 0 && id < kQ4Vocab && id != forbid_id) ? row_lg[id] : -1.0e30f;
        }
    }
    __syncthreads();

    if (tid < 65) {
        out_ids[r * 65 + tid] = sel_id[tid];
        out_logits[r * 65 + tid] = sel_lg[tid];
    }
    q4_pdl_trigger();
}

// ============================================================================
// Issue #969: Guided Few-Allowed Direct BF16 LM-Head Argmax (`0-ULP`)
// ============================================================================
// Parameter pack passed by value (exact 2,076 B <= 4,096 B CUDA param buffer, 0 B extra VRAM,
// 0 per-window H2D memcpy, 0 new CUDA Graph captures).
// Every non-forced row in a guided verify window (b <= 8) with 2..64 allowed IDs executes 1 CTA
// (256 threads = 8 warps), reusing `q4_cert_head::eval_exact_row_warp` for bit-exact FMA &
// `warp_sum` order matching `q4_bf16_gemv` / `q4_argmax_vocab` (including ±0, NaN, ties, -inf).
struct Q4FewAllowedPlan969 {
    uint32_t ids[512];    // offset 0..2048    (up to 8 rows x 64 allowed token IDs)
    uint16_t row_off[9];  // offset 2048..2066 (CSR offsets into ids[0..512])
    uint8_t  row_idx[8];  // offset 2066..2074 (original window row index j in 0..7)
    uint8_t  _pad[2];     // offset 2074..2076 (explicit 4-byte alignment)
};

extern "C" __global__ void __launch_bounds__(256, 2) q4_cert_head_few_allowed_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ pf_x,
    int32_t* __restrict__ argmax_b,
    Q4FewAllowedPlan969 plan) {
    q4_pdl_wait();
    const int cta = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(plan.row_idx[cta]);

    __shared__ float4 sm_x4[512];     // 8,192 B
    __shared__ uint64_t sm_best[8];   //    64 B (Total = 8,256 B -> 6 CTAs/SM inside 64 KiB)

    const float4* x4 = reinterpret_cast<const float4*>(pf_x + static_cast<size_t>(row) * kQ4D);
    sm_x4[tid] = x4[tid];
    sm_x4[tid + 256] = x4[tid + 256];
    __syncthreads();

    const int beg = static_cast<int>(plan.row_off[cta]);
    const int end = static_cast<int>(plan.row_off[cta + 1]);
    uint64_t best_key = 0ULL;
    for (int k = beg + warp_id; k < end; k += 8) {
        const int32_t v = static_cast<int32_t>(plan.ids[k]);
        const float score = q4_cert_head::eval_exact_row_warp(w_bf16, v, sm_x4, lane);
        if (lane == 0) {
            // Normalize -0.0f to +0.0f so ±0 ties break strictly by smaller token ID, matching q4_argmax_vocab!
            const float s_norm = (score == 0.0f) ? 0.0f : score;
            const uint64_t key = q4_cert_head::pack_lex_key_gt_neginf(s_norm, v);
            if (key > best_key) {
                best_key = key;
            }
        }
    }
    if (lane == 0) {
        sm_best[warp_id] = best_key;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t g_best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint64_t wk = sm_best[w];
            if (wk > g_best) {
                g_best = wk;
            }
        }
        argmax_b[row] = q4_cert_head::unpack_lex_id(g_best);
    }
    q4_pdl_trigger();
}




