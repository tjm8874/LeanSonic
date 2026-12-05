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

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane; i < n8; i += 32, xp += 64) {
        const uint4 w0 = q4_ld_stream_u4(wp0 + i);
        const uint4 w1 = q4_ld_stream_u4(wp1 + i);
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

// V3. Fused Dual Small-Rows BF16 GEMV for `B` tokens (`0-ULP == q4_bf16_gemv_small_pair`, `STACK: 0`).
// Eliminates 160 launches per verify window (`mix_down+block_inj`, `in_proj_a+b`, `k+v`, `router+sh_gate`).
// Grid: `(rows_a + rows_b, ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_bf16_gemv_small_pair_b8(
    const uint16_t* __restrict__ wa_bf16,
    const uint16_t* __restrict__ wb_bf16,
    const float* __restrict__ x,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int rows_a,
    int rows_b,
    int cols,
    int B,
    int post_op_a,
    int post_op_b) {
    const int idx = static_cast<int>(blockIdx.x);
    const bool is_b = (idx >= rows_a);
    const int r = is_b ? (idx - rows_a) : idx;
    const int rows = is_b ? rows_b : rows_a;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r >= rows || cnt <= 0) return;

    const uint16_t* w_bf16 = is_b ? wb_bf16 : wa_bf16;
    float* y = is_b ? yb : ya;
    const int post_op = is_b ? post_op_b : post_op_a;
    const int tid = threadIdx.x;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols) + tid;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + tid * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (cnt == 8) {
        for (int i = tid; i < n8; i += 256, w_ptr += 256, xp += 512) {
            const uint4 wv = q4_ld_stream_u4(w_ptr);
            {
                const float f0 = bf16_to_f32(wv.x & 0xFFFFu), f1 = bf16_to_f32(wv.x >> 16);
                const float f2 = bf16_to_f32(wv.y & 0xFFFFu), f3 = bf16_to_f32(wv.y >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 a = xp[u * s4];
                    acc[u] = fmaf(f0, a.x, acc[u]); acc[u] = fmaf(f1, a.y, acc[u]);
                    acc[u] = fmaf(f2, a.z, acc[u]); acc[u] = fmaf(f3, a.w, acc[u]);
                }
            }
            {
                const float f0 = bf16_to_f32(wv.z & 0xFFFFu), f1 = bf16_to_f32(wv.z >> 16);
                const float f2 = bf16_to_f32(wv.w & 0xFFFFu), f3 = bf16_to_f32(wv.w >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 b = xp[u * s4 + 1];
                    acc[u] = fmaf(f0, b.x, acc[u]); acc[u] = fmaf(f1, b.y, acc[u]);
                    acc[u] = fmaf(f2, b.z, acc[u]); acc[u] = fmaf(f3, b.w, acc[u]);
                }
            }
        }
    } else {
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
            #pragma unroll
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

// V7a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — ModelOpt NVFP4 (`0-ULP == q4_moe_nvfp4_up_swiglu`).
// Grid: `(64, tile_slots)`, Block: `256` (`1 KiB` SMEM -> `2 CTAs/SM`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_nvfp4_up_grouped(
    const uint8_t* __restrict__ gate_up_u8,
    const uint8_t* __restrict__ gate_up_sc,
    const float* __restrict__ gate_up_sc2,
    const float* __restrict__ x_f32,         // [B, 2048]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4MoeFf) return;

    __shared__ float s_e4m3[256];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const size_t w_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
        const size_t s_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
        const uint2* wg2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r) * (kQ4D / 2));
        const uint2* wu2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 2));
        const uint8_t* sg_row = gate_up_sc + s_base + static_cast<size_t>(r) * (kQ4D / 16);
        const uint8_t* su_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 16);
        const float g_sc2 = gate_up_sc2[exp * 2 + 0];
        const float u_sc2 = gate_up_sc2[exp * 2 + 1];

        auto dot16_fp4 = [&](const uint2& gv, const uint2& uv, const float4* x4, int blk, float& bg, float& bu) {
            const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
            bg = 0.0f; bu = 0.0f;
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  0) & 0xFu), x0.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  0) & 0xFu), x0.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  4) & 0xFu), x0.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  4) & 0xFu), x0.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  8) & 0xFu), x0.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  8) & 0xFu), x0.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 12) & 0xFu), x0.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 12) & 0xFu), x0.w, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 16) & 0xFu), x1.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 16) & 0xFu), x1.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 20) & 0xFu), x1.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 20) & 0xFu), x1.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 24) & 0xFu), x1.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 24) & 0xFu), x1.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 28) & 0xFu), x1.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 28) & 0xFu), x1.w, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  0) & 0xFu), x2.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  0) & 0xFu), x2.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  4) & 0xFu), x2.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  4) & 0xFu), x2.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  8) & 0xFu), x2.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  8) & 0xFu), x2.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 12) & 0xFu), x2.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 12) & 0xFu), x2.w, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 16) & 0xFu), x3.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 16) & 0xFu), x3.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 20) & 0xFu), x3.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 20) & 0xFu), x3.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 24) & 0xFu), x3.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 24) & 0xFu), x3.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 28) & 0xFu), x3.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 28) & 0xFu), x3.w, bu);
        };

        if (end - beg == 1) {
            const int tok0 = exp_tok_idx[beg], sl0 = exp_slot_idx[beg];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk), uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
                const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
                float bg, bu;
                dot16_fp4(gv, uv, x4_0, blk, bg, bu);
                ag0 = fmaf(bg, sg, ag0); au0 = fmaf(bu, su, au0);
            }
            const float vg = warp_sum(ag0) * g_sc2, vu = warp_sum(au0) * u_sc2;
            if (lane == 0) mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(vg) * vu;
            continue;
        }
        if (end - beg == 2) {
            const int tok0 = exp_tok_idx[beg], tok1 = exp_tok_idx[beg + 1];
            const int sl0  = exp_slot_idx[beg], sl1  = exp_slot_idx[beg + 1];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            const float4* x4_1 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok1) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk), uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
                const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
                float bg, bu;
                dot16_fp4(gv, uv, x4_0, blk, bg, bu);
                ag0 = fmaf(bg, sg, ag0); au0 = fmaf(bu, su, au0);
                dot16_fp4(gv, uv, x4_1, blk, bg, bu);
                ag1 = fmaf(bg, sg, ag1); au1 = fmaf(bu, su, au1);
            }
            const float vg0 = warp_sum(ag0) * g_sc2, vu0 = warp_sum(au0) * u_sc2;
            const float vg1 = warp_sum(ag1) * g_sc2, vu1 = warp_sum(au1) * u_sc2;
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(vg0) * vu0;
                mid_out[(static_cast<size_t>(tok1) * kQ4TopK + sl1) * kQ4MoeFf + r] = silu_f32(vg1) * vu1;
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
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk);
                const uint2 uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
                const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
                const float gf0 = nvfp4_e2m1_prmt_f32((gv.x >>  0) & 0xFu), uf0 = nvfp4_e2m1_prmt_f32((uv.x >>  0) & 0xFu);
                const float gf1 = nvfp4_e2m1_prmt_f32((gv.x >>  4) & 0xFu), uf1 = nvfp4_e2m1_prmt_f32((uv.x >>  4) & 0xFu);
                const float gf2 = nvfp4_e2m1_prmt_f32((gv.x >>  8) & 0xFu), uf2 = nvfp4_e2m1_prmt_f32((uv.x >>  8) & 0xFu);
                const float gf3 = nvfp4_e2m1_prmt_f32((gv.x >> 12) & 0xFu), uf3 = nvfp4_e2m1_prmt_f32((uv.x >> 12) & 0xFu);
                const float gf4 = nvfp4_e2m1_prmt_f32((gv.x >> 16) & 0xFu), uf4 = nvfp4_e2m1_prmt_f32((uv.x >> 16) & 0xFu);
                const float gf5 = nvfp4_e2m1_prmt_f32((gv.x >> 20) & 0xFu), uf5 = nvfp4_e2m1_prmt_f32((uv.x >> 20) & 0xFu);
                const float gf6 = nvfp4_e2m1_prmt_f32((gv.x >> 24) & 0xFu), uf6 = nvfp4_e2m1_prmt_f32((uv.x >> 24) & 0xFu);
                const float gf7 = nvfp4_e2m1_prmt_f32((gv.x >> 28) & 0xFu), uf7 = nvfp4_e2m1_prmt_f32((uv.x >> 28) & 0xFu);
                const float gf8 = nvfp4_e2m1_prmt_f32((gv.y >>  0) & 0xFu), uf8 = nvfp4_e2m1_prmt_f32((uv.y >>  0) & 0xFu);
                const float gf9 = nvfp4_e2m1_prmt_f32((gv.y >>  4) & 0xFu), uf9 = nvfp4_e2m1_prmt_f32((uv.y >>  4) & 0xFu);
                const float gfa = nvfp4_e2m1_prmt_f32((gv.y >>  8) & 0xFu), ufa = nvfp4_e2m1_prmt_f32((uv.y >>  8) & 0xFu);
                const float gfb = nvfp4_e2m1_prmt_f32((gv.y >> 12) & 0xFu), ufb = nvfp4_e2m1_prmt_f32((uv.y >> 12) & 0xFu);
                const float gfc = nvfp4_e2m1_prmt_f32((gv.y >> 16) & 0xFu), ufc = nvfp4_e2m1_prmt_f32((uv.y >> 16) & 0xFu);
                const float gfd = nvfp4_e2m1_prmt_f32((gv.y >> 20) & 0xFu), ufd = nvfp4_e2m1_prmt_f32((uv.y >> 20) & 0xFu);
                const float gfe = nvfp4_e2m1_prmt_f32((gv.y >> 24) & 0xFu), ufe = nvfp4_e2m1_prmt_f32((uv.y >> 24) & 0xFu);
                const float gff = nvfp4_e2m1_prmt_f32((gv.y >> 28) & 0xFu), uff = nvfp4_e2m1_prmt_f32((uv.y >> 28) & 0xFu);

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        const float4* x4 = x_ptrs[j];
                        const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
                        float bg = 0.0f, bu = 0.0f;
                        bg = fmaf(gf0, x0.x, bg); bu = fmaf(uf0, x0.x, bu);
                        bg = fmaf(gf1, x0.y, bg); bu = fmaf(uf1, x0.y, bu);
                        bg = fmaf(gf2, x0.z, bg); bu = fmaf(uf2, x0.z, bu);
                        bg = fmaf(gf3, x0.w, bg); bu = fmaf(uf3, x0.w, bu);
                        bg = fmaf(gf4, x1.x, bg); bu = fmaf(uf4, x1.x, bu);
                        bg = fmaf(gf5, x1.y, bg); bu = fmaf(uf5, x1.y, bu);
                        bg = fmaf(gf6, x1.z, bg); bu = fmaf(uf6, x1.z, bu);
                        bg = fmaf(gf7, x1.w, bg); bu = fmaf(uf7, x1.w, bu);
                        bg = fmaf(gf8, x2.x, bg); bu = fmaf(uf8, x2.x, bu);
                        bg = fmaf(gf9, x2.y, bg); bu = fmaf(uf9, x2.y, bu);
                        bg = fmaf(gfa, x2.z, bg); bu = fmaf(ufa, x2.z, bu);
                        bg = fmaf(gfb, x2.w, bg); bu = fmaf(ufb, x2.w, bu);
                        bg = fmaf(gfc, x3.x, bg); bu = fmaf(ufc, x3.x, bu);
                        bg = fmaf(gfd, x3.y, bg); bu = fmaf(ufd, x3.y, bu);
                        bg = fmaf(gfe, x3.z, bg); bu = fmaf(ufe, x3.z, bu);
                        bg = fmaf(gff, x3.w, bg); bu = fmaf(uff, x3.w, bu);
                        ag[j] = fmaf(bg, sg, ag[j]);
                        au[j] = fmaf(bu, su, au[j]);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < cnt) {
                    const float vg = warp_sum(ag[j]) * g_sc2;
                    const float vu = warp_sum(au[j]) * u_sc2;
                    if (lane == 0) {
                        const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4TopK + exp_slot_idx[p0 + j];
                        mid_out[pair_idx * kQ4MoeFf + r] = silu_f32(vg) * vu;
                    }
                }
            }
        }
    }
}

// V7b. Active-Expert-Grouped `0-ULP` Verify MoE Down — ModelOpt NVFP4 (`0-ULP == q4_moe_nvfp4_down_reduce`).
// Grid: `(256, tile_slots)`, Block: `256` (`8` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ mid_in,        // [B, 8, 512]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048] (raw `dot`, scaled by `top8_w * down_sc2` in reduce8!)
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4D) return;

    __shared__ float s_e4m3[256];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const uint2 dv = q4_ld_stream_u2(reinterpret_cast<const uint2*>(
            down_u8 + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 2)) + lane);
        const float sd = s_e4m3[q4_ld_u8(
            down_sc + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 16),
            static_cast<size_t>(lane))];
        const float w0 = nvfp4_e2m1_prmt_f32((dv.x >>  0) & 0xFu), w1 = nvfp4_e2m1_prmt_f32((dv.x >>  4) & 0xFu);
        const float w2 = nvfp4_e2m1_prmt_f32((dv.x >>  8) & 0xFu), w3 = nvfp4_e2m1_prmt_f32((dv.x >> 12) & 0xFu);
        const float w4 = nvfp4_e2m1_prmt_f32((dv.x >> 16) & 0xFu), w5 = nvfp4_e2m1_prmt_f32((dv.x >> 20) & 0xFu);
        const float w6 = nvfp4_e2m1_prmt_f32((dv.x >> 24) & 0xFu), w7 = nvfp4_e2m1_prmt_f32((dv.x >> 28) & 0xFu);
        const float w8 = nvfp4_e2m1_prmt_f32((dv.y >>  0) & 0xFu), w9 = nvfp4_e2m1_prmt_f32((dv.y >>  4) & 0xFu);
        const float wa = nvfp4_e2m1_prmt_f32((dv.y >>  8) & 0xFu), wb = nvfp4_e2m1_prmt_f32((dv.y >> 12) & 0xFu);
        const float wc = nvfp4_e2m1_prmt_f32((dv.y >> 16) & 0xFu), wd = nvfp4_e2m1_prmt_f32((dv.y >> 20) & 0xFu);
        const float we = nvfp4_e2m1_prmt_f32((dv.y >> 24) & 0xFu), wf = nvfp4_e2m1_prmt_f32((dv.y >> 28) & 0xFu);

        for (int p = beg; p < end; ++p) {
            const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p]) * kQ4TopK + exp_slot_idx[p];
            const float4* m4 = reinterpret_cast<const float4*>(mid_in + pair_idx * kQ4MoeFf);
            const float4 m0 = m4[lane * 4 + 0], m1 = m4[lane * 4 + 1], m2 = m4[lane * 4 + 2], m3 = m4[lane * 4 + 3];
            float bd = 0.0f;
            bd = fmaf(w0, m0.x, bd); bd = fmaf(w1, m0.y, bd); bd = fmaf(w2, m0.z, bd); bd = fmaf(w3, m0.w, bd);
            bd = fmaf(w4, m1.x, bd); bd = fmaf(w5, m1.y, bd); bd = fmaf(w6, m1.z, bd); bd = fmaf(w7, m1.w, bd);
            bd = fmaf(w8, m2.x, bd); bd = fmaf(w9, m2.y, bd); bd = fmaf(wa, m2.z, bd); bd = fmaf(wb, m2.w, bd);
            bd = fmaf(wc, m3.x, bd); bd = fmaf(wd, m3.y, bd); bd = fmaf(we, m3.z, bd); bd = fmaf(wf, m3.w, bd);
            const float dot = warp_sum(bd * sd);
            if (lane == 0) branch_part[pair_idx * kQ4D + r] = dot;
        }
    }
}

// V8a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — FLIST v2 (`0-ULP == q4_moe_flist_up_swiglu`).
// Register-direct 16-row x 16-group (`256` threads = 100% active even at `cnt == 1`!) + bank-conflict-free
// `s_lut4[64][32]` (`8 KiB` SMEM -> `4 CTAs/SM`, `64 KiB` L1 intact, zero inner barriers, zero bank conflicts!).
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
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row_in_cta = tid >> 4;         // 0..15
    const int g = tid & 15;                  // 0..15
    const int r = static_cast<int>(blockIdx.x) * 16 + row_in_cta;
    if (ti_beg >= ti_end || r >= kQ4MoeFf) return;

    __shared__ uint32_t s_lut4[64][32];
    #pragma unroll
    for (int kl = (tid >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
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
        const int total = end - beg;
        if (total <= 0) continue;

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
            const int tok1 = (cnt > 1) ? exp_tok_idx[p0 + 1] : tok0;
            const uint4* xq0 = reinterpret_cast<const uint4*>(x_q_i32 + static_cast<size_t>(tok0) * 512 + g * 32);
            const uint4* xq1 = reinterpret_cast<const uint4*>(x_q_i32 + static_cast<size_t>(tok1) * 512 + g * 32);
            int32_t dg0, dg1, du0, du1, t2, t3;
            q4_flist_dp4a_group128_t<2>(cg, xq0, xq1, xq0, xq0, s_lut4, lane, half_bpw, dg0, dg1, t2, t3);
            q4_flist_dp4a_group128_t<2>(cu, xq0, xq1, xq0, xq0, s_lut4, lane, half_bpw, du0, du1, t2, t3);
            finish_pair(dg0, du0, qg, qu, rsc_g, rsc_u, tok0, exp_slot_idx[p0]);
            if (cnt > 1) finish_pair(dg1, du1, qg, qu, rsc_g, rsc_u, tok1, exp_slot_idx[p0 + 1]);
        }
    }
}

// V8b. Active-Expert-Grouped `0-ULP` Verify MoE Down — FLIST v2 (`0-ULP == q4_moe_flist_down_reduce`).
// Register-direct 64-row x 4-group (`256` threads = 100% active even at `cnt == 1`!) + bank-conflict-free
// `s_lut4[64][32]` (`8 KiB` SMEM -> `4 CTAs/SM`, `64 KiB` L1 intact, zero inner barriers, zero bank conflicts!).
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
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row_in_cta = tid >> 2;         // 0..63
    const int g = tid & 3;                   // 0..3
    const int r = static_cast<int>(blockIdx.x) * 64 + row_in_cta;
    if (ti_beg >= ti_end || r >= kQ4D) return;

    __shared__ uint32_t s_lut4[64][32];
    #pragma unroll
    for (int kl = (tid >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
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
        const int total = end - beg;
        if (total <= 0) continue;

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
            const size_t p1_idx = (cnt > 1) ? (static_cast<size_t>(exp_tok_idx[p0 + 1]) * kQ4TopK + exp_slot_idx[p0 + 1]) : p0_idx;
            const uint4* mq0 = reinterpret_cast<const uint4*>(mid_q_i32 + p0_idx * 128 + g * 32);
            const uint4* mq1 = reinterpret_cast<const uint4*>(mid_q_i32 + p1_idx * 128 + g * 32);
            int32_t d0, d1, t2, t3;
            q4_flist_dp4a_group128_t<2>(cw, mq0, mq1, mq0, mq0, s_lut4, lane, half_bpw, d0, d1, t2, t3);
            finish_down(d0, q8, rsc, p0_idx);
            if (cnt > 1) finish_down(d1, q8, rsc, p1_idx);
        }
    }
}

// V9. Deterministic `k = 0..7` FMA MoE Branch Reducer (`0-ULP == q4_moe_{fp8,nvfp4,flist}_down_reduce`).
// Grid: `(8, B)`, Block: `256` (`8 * 256 = 2048` cols).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_reduce8_shared(
    const float* __restrict__ branch_part,   // [B, 8, 2048]
    const float* __restrict__ top8_w,        // [B, 8]
    const int* __restrict__ top8_ids,        // [B, 8] (used when `down_sc2 != nullptr`)
    const float* __restrict__ down_sc2,      // [256] or nullptr
    const float* __restrict__ sh_out,        // [B, 2048]
    const float* __restrict__ sh_gate,       // [B]
    float* __restrict__ branch_out) {        // [B, 2048]
    const int t = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (r >= kQ4D) return;

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        float w_k = top8_w[t * kQ4TopK + k];
        if (down_sc2 != nullptr) {
            w_k *= down_sc2[top8_ids[t * kQ4TopK + k]];
        }
        const float ak = branch_part[(static_cast<size_t>(t) * kQ4TopK + k) * kQ4D + r];
        total = fmaf(w_k, ak, total);
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + r;
    branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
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

