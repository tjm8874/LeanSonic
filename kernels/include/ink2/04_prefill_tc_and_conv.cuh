extern "C" __global__ void ink2_short_conv4_save_par_b(
    const float* __restrict__ cur_base,      // [B, in_stride]
    int32_t in_stride,
    const float4* __restrict__ w_conv4,      // [channels]
    const float4* __restrict__ dyn_base,     // nullable (`[B, dyn_f4_stride]`)
    int32_t dyn_f4_stride,
    const float* __restrict__ hist3,         // [channels * 3] (strictly read-only during `par_b`!)
    float* out_base,                         // [B, out_stride]
    int32_t out_stride,
    const float* res_base,                   // nullable (`[B, res_stride]`)
    int32_t res_stride,
    float* __restrict__ save_blk_base,       // nullable (`[B, channels]`)
    int32_t channels,
    int32_t B,
    int32_t has_dyn,
    int32_t do_res_add) {
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const int b_start = blockIdx.y * 32;
    if (b_start >= B) return;
    const int b_end = min(b_start + 32, B);

    float h0, h1, h2;
    if (b_start == 0) {
        const float* h = hist3 + c * 3;
        h0 = h[0];
        h1 = h[1];
        h2 = h[2];
    } else {
        h0 = cur_base[static_cast<size_t>(b_start - 3) * in_stride + c];
        h1 = cur_base[static_cast<size_t>(b_start - 2) * in_stride + c];
        h2 = cur_base[static_cast<size_t>(b_start - 1) * in_stride + c];
    }

    const float4 w = w_conv4[c];
    const int head = c >> 7;

    for (int b = b_start; b < b_end; ++b) {
        const float x = cur_base[static_cast<size_t>(b) * in_stride + c];
        if (save_blk_base != nullptr) {
            save_blk_base[static_cast<size_t>(b) * channels + c] =
                out_base[static_cast<size_t>(b) * out_stride + c];
        }
        const float4 d = has_dyn
            ? dyn_base[static_cast<size_t>(b) * dyn_f4_stride + head]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float res = do_res_add ? res_base[static_cast<size_t>(b) * res_stride + c] : 0.0f;
        const float y = eval_conv4_step(w, h0, h1, h2, x, has_dyn, d, do_res_add, res);
        h0 = h1;
        h1 = h2;
        h2 = x;
        out_base[static_cast<size_t>(b) * out_stride + c] = y;
    }
    pdl_trigger();
}

namespace {
template <bool SaveBlk, bool HasDyn, bool DoRes>
__device__ __forceinline__ void short_conv4_vec4_loop(
    const float4* __restrict__ cur4,
    int32_t in_stride4,
    float4 w0, float4 w1, float4 w2, float4 w3,
    const float4* __restrict__ dyn_base,
    int32_t dyn_f4_stride,
    float4* __restrict__ out4,
    int32_t out_stride4,
    const float4* __restrict__ res4,
    int32_t res_stride4,
    float4* __restrict__ save4,
    int32_t ch4,
    int32_t c4,
    int32_t head,
    int32_t b_start,
    int32_t b_end,
    float4 h0, float4 h1, float4 h2) {
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int b = b_start; b < b_end; ++b) {
        const float4 x = cur4[static_cast<size_t>(b) * in_stride4 + c4];
        if constexpr (SaveBlk) {
            save4[static_cast<size_t>(b) * ch4 + c4] =
                out4[static_cast<size_t>(b) * out_stride4 + c4];
        }
        const float4 d = HasDyn ? dyn_base[static_cast<size_t>(b) * dyn_f4_stride + head] : zero4;
        const float4 r = DoRes ? res4[static_cast<size_t>(b) * res_stride4 + c4] : zero4;
        float4 y;
        y.x = eval_conv4_step(w0, h0.x, h1.x, h2.x, x.x, HasDyn ? 1 : 0, d, DoRes ? 1 : 0, r.x);
        y.y = eval_conv4_step(w1, h0.y, h1.y, h2.y, x.y, HasDyn ? 1 : 0, d, DoRes ? 1 : 0, r.y);
        y.z = eval_conv4_step(w2, h0.z, h1.z, h2.z, x.z, HasDyn ? 1 : 0, d, DoRes ? 1 : 0, r.z);
        y.w = eval_conv4_step(w3, h0.w, h1.w, h2.w, x.w, HasDyn ? 1 : 0, d, DoRes ? 1 : 0, r.w);
        h0 = h1;
        h1 = h2;
        h2 = x;
        out4[static_cast<size_t>(b) * out_stride4 + c4] = y;
    }
}
} // namespace

// 18.1b `0.0000-ULP` `float4`-Vectorized 2D Token-Parallel Causal 4-Tap FIR `short_conv4` (Issue #462)
// Grid: `(ceil((ch/4)/128), ceil(B/32))`, Block: `128`. Requires `ch`, strides % 4 == 0 and 16B-aligned ptrs.
extern "C" __global__ void __launch_bounds__(128, 4) ink2_short_conv4_save_par_vec4_b(
    const float* __restrict__ cur_base,      // [B, in_stride]
    int32_t in_stride,
    const float4* __restrict__ w_conv4,      // [channels]
    const float4* __restrict__ dyn_base,     // nullable (`[B, dyn_f4_stride]`)
    int32_t dyn_f4_stride,
    const float* __restrict__ hist3,         // [channels * 3] (strictly read-only during `par_b`!)
    float* __restrict__ out_base,            // [B, out_stride] (non-overlapping with `cur_base` in `par_b`)
    int32_t out_stride,
    const float* __restrict__ res_base,      // nullable (`[B, res_stride]`)
    int32_t res_stride,
    float* __restrict__ save_blk_base,       // nullable (`[B, channels]`)
    int32_t channels,
    int32_t B,
    int32_t has_dyn,
    int32_t do_res_add) {
    pdl_wait();
    const int ch4 = channels >> 2;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= ch4) {
        pdl_trigger();
        return;
    }

    const int b_start = blockIdx.y * 32;
    if (b_start >= B) {
        pdl_trigger();
        return;
    }
    const int b_end = min(b_start + 32, B);

    const float4* __restrict__ cur4 = reinterpret_cast<const float4*>(cur_base);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out_base);
    const float4* __restrict__ res4 = reinterpret_cast<const float4*>(res_base);
    float4* __restrict__ save4 = reinterpret_cast<float4*>(save_blk_base);
    const int in_stride4 = in_stride >> 2;
    const int out_stride4 = out_stride >> 2;
    const int res_stride4 = res_stride >> 2;
    const int c0 = c4 << 2;

    float4 h0, h1, h2;
    if (b_start == 0) {
        const float* h = hist3 + c0 * 3;
        h0 = make_float4(h[0], h[3], h[6], h[9]);
        h1 = make_float4(h[1], h[4], h[7], h[10]);
        h2 = make_float4(h[2], h[5], h[8], h[11]);
    } else {
        h0 = cur4[static_cast<size_t>(b_start - 3) * in_stride4 + c4];
        h1 = cur4[static_cast<size_t>(b_start - 2) * in_stride4 + c4];
        h2 = cur4[static_cast<size_t>(b_start - 1) * in_stride4 + c4];
    }

    const float4 w0 = w_conv4[c0 + 0];
    const float4 w1 = w_conv4[c0 + 1];
    const float4 w2 = w_conv4[c0 + 2];
    const float4 w3 = w_conv4[c0 + 3];
    const int head = c4 >> 5; // `(c0 + 0..3) >> 7` are all identical!

    const int mode = ((save_blk_base != nullptr) ? 4 : 0) | ((has_dyn != 0) ? 2 : 0) | ((do_res_add != 0) ? 1 : 0);
    switch (mode) {
        case 0: short_conv4_vec4_loop<false, false, false>(cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        case 1: short_conv4_vec4_loop<false, false, true>( cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        case 2: short_conv4_vec4_loop<false, true,  false>(cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        case 3: short_conv4_vec4_loop<false, true,  true>( cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        case 4: short_conv4_vec4_loop<true,  false, false>(cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        case 5: short_conv4_vec4_loop<true,  false, true>( cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        case 6: short_conv4_vec4_loop<true,  true,  false>(cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
        default: short_conv4_vec4_loop<true, true,  true>( cur4, in_stride4, w0, w1, w2, w3, dyn_base, dyn_f4_stride, out4, out_stride4, res4, res_stride4, save4, ch4, c4, head, b_start, b_end, h0, h1, h2); break;
    }
    pdl_trigger();
}

// Commits the trailing `3` samples `cur_base[B-3..B-1]` into `hist3` after `ink2_short_conv4_save_par_b` (`B >= 3`).
extern "C" __global__ void ink2_short_conv4_commit_hist_b(
    const float* __restrict__ cur_base,
    int32_t in_stride,
    float* __restrict__ hist3,
    int32_t channels,
    int32_t B) {
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist3 + c * 3;
    h[0] = cur_base[static_cast<size_t>(B - 3) * in_stride + c];
    h[1] = cur_base[static_cast<size_t>(B - 2) * in_stride + c];
    h[2] = cur_base[static_cast<size_t>(B - 1) * in_stride + c];
}

// 18.2 Triple-Buffered (`3`-Stage, `64,512` B = exact `64.0 KiB` w/ sys -> `64 KiB` L1!) `ldmatrix.x4` `128x128` 16-Warp Planar `Q8_64` `IMMA.16832` GEMM
struct Q8TcSmem3Stage {
    union {
        struct {
            uint4 smem_w[3][128][5]; // 30,720 B (stride = 20 dwords -> 32-bank bijection!)
            uint4 smem_x[3][128][5]; // 30,720 B (stride = 20 dwords -> 32-bank bijection!)
            float smem_wsc[3][128];  //  1,536 B
            float smem_xsc[3][128];  //  1,536 B
        };
        float smem_ep[64][129];      // 33,024 B (`<= 64,512 B`, 2-half coalesced `float4` epilogue!)
    };
}; // Total = 64,512 B + 1,024 B sys = 65,536 B (64.000 KiB -> full 64 KiB L1 preserved!)

__device__ __forceinline__ void q8_tc_gemm_tile128(
    const uint4* __restrict__ w_q8_u128,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8_u128,
    const float* __restrict__ x_sc64,
    float* __restrict__ y_base,
    int32_t r_cta,
    int32_t rows,
    int32_t cols,
    int32_t B,
    int32_t y_stride,
    float softcap) {
    extern __shared__ __align__(16) uint8_t dyn_q8_smem[];
    Q8TcSmem3Stage* s = reinterpret_cast<Q8TcSmem3Stage*>(dyn_q8_smem);

    const int t_cta = blockIdx.y * 128;
    const int tid = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp_id >> 2; // 0..3 (`32` rows each -> `128` rows, balanced `32x32` warp tile!)
    const int wt = warp_id & 3;  // 0..3 (`32` tokens each -> `128` tokens!)
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    const int cols16 = cols >> 4;
    const int cols64 = cols >> 6;
    const int lr = tid >> 2; // 0..127
    const int lq = tid & 3;  // 0..3
    const int gr = r_cta + lr;
    const int gt = t_cta + lr;

    auto issue_stage = [&](int st, int b64) {
        cp_async16_cg_pred(
            &s->smem_w[st][lr][lq],
            w_q8_u128 + static_cast<size_t>(gr) * cols16 + b64 * 4 + lq,
            gr < rows);
        cp_async16_cg_pred(
            &s->smem_x[st][lr][lq],
            x_q8_u128 + static_cast<size_t>(gt) * cols16 + b64 * 4 + lq,
            gt < B);
        if (tid < 128) {
            const int sr = r_cta + tid;
            cp_async4_ca_pred(&s->smem_wsc[st][tid], w_sc64 + static_cast<size_t>(sr) * cols64 + b64, sr < rows);
        } else if (tid < 256) {
            const int st_tok = t_cta + (tid - 128);
            cp_async4_ca_pred(&s->smem_xsc[st][tid - 128], x_sc64 + static_cast<size_t>(st_tok) * cols64 + b64, st_tok < B);
        }
        cp_async_commit_grp();
    };

    float acc[2][4][4] = {};
    issue_stage(0, 0);
    if (cols64 > 1) {
        issue_stage(1, 1);
    }

    int st = 0;
    int st_ld = 2;
    for (int b64 = 0; b64 < cols64; ++b64) {
        if (b64 + 1 < cols64) {
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();
        if (b64 + 2 < cols64) {
            issue_stage(st_ld, b64 + 2);
            st_ld = (st_ld == 2) ? 0 : (st_ld + 1);
        }

        if (r_cta + wr * 32 < rows && t_cta + wt * 32 < B) {
            unsigned a0[2], a1[2], a2[2], a3[2], a0p[2], a1p[2], a2p[2], a3p[2];
            float ws0[2], ws1[2];
            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                const int r_base = wr * 32 + rm * 16;
                const uint8_t* w_ldm = reinterpret_cast<const uint8_t*>(s->smem_w[st][r_base + (lane & 15)]) + (lane >> 4) * 16;
                ldsm_x4_b16(a0[rm], a1[rm], a2[rm], a3[rm], w_ldm);
                ldsm_x4_b16(a0p[rm], a1p[rm], a2p[rm], a3p[rm], w_ldm + 32);
                ws0[rm] = s->smem_wsc[st][r_base + g];
                ws1[rm] = s->smem_wsc[st][r_base + 8 + g];
            }

            #pragma unroll
            for (int nt = 0; nt < 4; nt += 2) {
                if (t_cta + wt * 32 + nt * 8 < B) {
                    const uint8_t* x_ldm = reinterpret_cast<const uint8_t*>(
                        s->smem_x[st][wt * 32 + nt * 8 + (lane & 7) + ((lane >> 4) << 3)]) + ((lane >> 3) & 1) * 16;
                    unsigned b00, b01, b10, b11;
                    unsigned b02, b03, b12, b13;
                    ldsm_x4_b16(b00, b01, b10, b11, x_ldm);
                    ldsm_x4_b16(b02, b03, b12, b13, x_ldm + 32);

                    const int tc0 = wt * 32 + nt * 8 + 2 * t;
                    const float xs00 = s->smem_xsc[st][tc0];
                    const float xs01 = s->smem_xsc[st][tc0 + 1];
                    #pragma unroll
                    for (int rm = 0; rm < 2; ++rm) {
                        int d0, d1, d2, d3;
                        mma_s8_m16n8k32(d0, d1, d2, d3, a0[rm], a1[rm], a2[rm], a3[rm], b00, b01, 0, 0, 0, 0);
                        mma_s8_m16n8k32(d0, d1, d2, d3, a0p[rm], a1p[rm], a2p[rm], a3p[rm], b02, b03, d0, d1, d2, d3);
                        acc[rm][nt][0] = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0[rm], xs00), acc[rm][nt][0]);
                        acc[rm][nt][1] = __fmaf_rn(static_cast<float>(d1), __fmul_rn(ws0[rm], xs01), acc[rm][nt][1]);
                        acc[rm][nt][2] = __fmaf_rn(static_cast<float>(d2), __fmul_rn(ws1[rm], xs00), acc[rm][nt][2]);
                        acc[rm][nt][3] = __fmaf_rn(static_cast<float>(d3), __fmul_rn(ws1[rm], xs01), acc[rm][nt][3]);
                    }

                    if (t_cta + wt * 32 + (nt + 1) * 8 < B) {
                        const int tc1 = wt * 32 + (nt + 1) * 8 + 2 * t;
                        const float xs10 = s->smem_xsc[st][tc1];
                        const float xs11 = s->smem_xsc[st][tc1 + 1];
                        #pragma unroll
                        for (int rm = 0; rm < 2; ++rm) {
                            int e0, e1, e2, e3;
                            mma_s8_m16n8k32(e0, e1, e2, e3, a0[rm], a1[rm], a2[rm], a3[rm], b10, b11, 0, 0, 0, 0);
                            mma_s8_m16n8k32(e0, e1, e2, e3, a0p[rm], a1p[rm], a2p[rm], a3p[rm], b12, b13, e0, e1, e2, e3);
                            acc[rm][nt + 1][0] = __fmaf_rn(static_cast<float>(e0), __fmul_rn(ws0[rm], xs10), acc[rm][nt + 1][0]);
                            acc[rm][nt + 1][1] = __fmaf_rn(static_cast<float>(e1), __fmul_rn(ws0[rm], xs11), acc[rm][nt + 1][1]);
                            acc[rm][nt + 1][2] = __fmaf_rn(static_cast<float>(e2), __fmul_rn(ws1[rm], xs10), acc[rm][nt + 1][2]);
                            acc[rm][nt + 1][3] = __fmaf_rn(static_cast<float>(e3), __fmul_rn(ws1[rm], xs11), acc[rm][nt + 1][3]);
                        }
                    }
                }
            }
        }
        st = (st == 2) ? 0 : (st + 1);
    }

    const float inv_sc = (softcap > 0.0f) ? ptx_rcp(softcap) : 0.0f;
    #pragma unroll
    for (int rm = 0; rm < 2; ++rm) {
        const int out_r0 = r_cta + wr * 32 + rm * 16 + g;
        const int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int out_t = t_cta + wt * 32 + nt * 8 + 2 * t + c;
                if (out_t < B) {
                    float v0 = acc[rm][nt][c];
                    float v1 = acc[rm][nt][2 + c];
                    if (softcap > 0.0f) {
                        v0 = softcap * ptx_tanh(v0 * inv_sc);
                        v1 = softcap * ptx_tanh(v1 * inv_sc);
                    }
                    float* dst = y_base + static_cast<size_t>(out_t) * y_stride;
                    if (out_r0 < rows) dst[out_r0] = v0;
                    if (out_r1 < rows) dst[out_r1] = v1;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_q8_tc_gemm_b(
    const uint4* __restrict__ w_q8_u128,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8_u128,
    const float* __restrict__ x_sc64,
    float* __restrict__ y_base,
    int32_t rows,
    int32_t cols,
    int32_t B,
    int32_t y_stride,
    float softcap) {
    pdl_wait();
    q8_tc_gemm_tile128(
        w_q8_u128, w_sc64, x_q8_u128, x_sc64, y_base,
        static_cast<int32_t>(blockIdx.x) * 128, rows, cols, B, y_stride, softcap);
}

// Fused 3-Projection (`qrgs` + `wk` + `wv`) Wave-Packed `Q8_64` Tensor Core GEMM (`Grid: (nb_q + 2*nb_kv, ceil(B/128))`, `Block: 512`)!
extern "C" __global__ __launch_bounds__(512, 1) void ink2_q8_tc_qkv3_gemm_b(
    const uint4* __restrict__ wq_u128,
    const float* __restrict__ wq_sc64,
    const uint4* __restrict__ wk_u128,
    const float* __restrict__ wk_sc64,
    const uint4* __restrict__ wv_u128,
    const float* __restrict__ wv_sc64,
    const uint4* __restrict__ x_q8_base,
    const float* __restrict__ x_sc_base,
    float* __restrict__ y_qrgs,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    int32_t rows_q,
    int32_t rows_kv,
    int32_t B) {
    pdl_wait();
    const int nb_q = (rows_q + 127) >> 7;
    const int nb_kv = (rows_kv + 127) >> 7;
    const int bx = static_cast<int>(blockIdx.x);
    const size_t x_slot_u128 = static_cast<size_t>(B) * (kD >> 4);
    const size_t x_slot_sc = static_cast<size_t>(B) * (kD >> 6);
    if (bx < nb_q) {
        q8_tc_gemm_tile128(wq_u128, wq_sc64, x_q8_base, x_sc_base, y_qrgs, bx * 128, rows_q, kD, B, 8600, 0.0f);
    } else if (bx < nb_q + nb_kv) {
        q8_tc_gemm_tile128(
            wk_u128, wk_sc64, x_q8_base + x_slot_u128, x_sc_base + x_slot_sc,
            y_k, (bx - nb_q) * 128, rows_kv, kD, B, rows_kv, 0.0f);
    } else {
        q8_tc_gemm_tile128(
            wv_u128, wv_sc64, x_q8_base + 2u * x_slot_u128, x_sc_base + 2u * x_slot_sc,
            y_v, (bx - nb_q - nb_kv) * 128, rows_kv, kD, B, rows_kv, 0.0f);
    }
}

// 18.3 Two-Term (`x_hi + x_lo`, 8-Bit Fidelity) Native SM120a `mxf4nvf4` (`m16n8k64`) `128x128` Grouped MoE
// `ink2_quant_nvfp4_2term_b` Grid: `(ceil(n_rows / 4), 1)`, Block: `128` (`4` warps, `1` warp per row)
extern "C" __global__ void ink2_quant_nvfp4_2term_b(
    const float4* __restrict__ x4_base,       // [n_rows, cols / 4]
    uint2* __restrict__ out_codes_u64,        // [n_rows, 2 * (cols / 16)] (`4` `uint2`s Term 0 + `4` `uint2`s Term 1 per `ks64`)
    uint2* __restrict__ out_sc_u64,           // [n_rows, cols / 64] (`.x` = Term 0 `u32` scale, `.y` = Term 1 `u32` scale)
    float* __restrict__ out_gs,               // [n_rows]
    int32_t n_rows,
    int32_t cols) {
    pdl_wait();
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= n_rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols >> 4;   // 144 (D=2304) or 72 (FF=1152)
    const int n64 = cols >> 6;  // 36 or 18
    const float4* xr4 = x4_base + static_cast<size_t>(r) * (cols >> 2);

    float amax = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const float4* p = xr4 + b * 4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = p[q];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    amax = warp_max(amax);
    const float g_tok = amax * (1.0f / 2688.0f);
    if (lane == 0) {
        out_gs[r] = g_tok;
    }
    const float inv_g = (amax > 0.0f) ? ptx_rcp(g_tok) : 0.0f;

    uint2* row_codes = out_codes_u64 + static_cast<size_t>(r) * (2 * nb);
    uint2* row_sc = out_sc_u64 + static_cast<size_t>(r) * n64;

    for (int base_b = 0; base_b < nb; base_b += 32) {
        const int b = base_b + lane;
        uint32_t sb0_u = 0u;
        uint32_t sb1_u = 0u;
        if (b < nb) {
            const float4* p = xr4 + b * 4;
            float x[16];
            float bm = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = p[q];
                x[4 * q + 0] = v.x;
                x[4 * q + 1] = v.y;
                x[4 * q + 2] = v.z;
                x[4 * q + 3] = v.w;
                bm = fmaxf(bm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }

            const uint8_t sb0 = cvt_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
            const float sd0 = ue4m3_to_f32_exact(sb0) * g_tok;
            const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
            const uint2 w0 = pack_e2m1_subblock16(x, inv0);

            float m2 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = (w0.x >> (8 * j)) & 0xFFu;
                const uint32_t b1 = (w0.y >> (8 * j)) & 0xFFu;
                x[j]      -= e2m1_code_to_f32(b0 & 0xFu) * sd0;
                x[j + 8]  -= e2m1_code_to_f32(b0 >> 4)   * sd0;
                x[j + 4]  -= e2m1_code_to_f32(b1 & 0xFu) * sd0;
                x[j + 12] -= e2m1_code_to_f32(b1 >> 4)   * sd0;
                m2 = fmaxf(m2, fmaxf(fmaxf(fabsf(x[j]), fabsf(x[j + 8])), fmaxf(fabsf(x[j + 4]), fabsf(x[j + 12]))));
            }

            const uint8_t sb1 = cvt_f32_to_ue4m3_byte(m2 * inv_g * (1.0f / 6.0f));
            const float sd1 = ue4m3_to_f32_exact(sb1) * g_tok;
            const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
            const uint2 w1 = pack_e2m1_subblock16(x, inv1);

            const int ks64 = b >> 2;
            const int sub4 = b & 3;
            row_codes[(2 * ks64) * 4 + sub4] = w0;
            row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;
            sb0_u = sb0;
            sb1_u = sb1;
        }
        uint32_t p0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
        p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
        uint32_t p1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
        p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2) << 16;
        if (b < nb && (lane & 3) == 0) {
            row_sc[b >> 2] = make_uint2(p0, p1);
        }
    }
}

// 1-Pass Register-Cached 2-Term NVFP4 Activation Quantizer (`Grid: (n_rows, 1)`, `Block: 160` = `5` warps)
// Holds `1` sub-block (`16` floats) per thread (`tid < 144` for `D=2304`, `tid < 72` for `FF=1152`) in registers,
// cutting global memory reads by `50%` (`-94.4 MiB/visit`) with `0.0000-ULP` bitwise parity to `ink2_quant_nvfp4_2term_b`!
extern "C" __global__ void ink2_quant_nvfp4_2term_1p_b(
    const float4* __restrict__ x4_base,       // [n_rows, cols / 4]
    uint2* __restrict__ out_codes_u64,        // [n_rows, 2 * (cols / 16)]
    uint2* __restrict__ out_sc_u64,           // [n_rows, cols / 64]
    float* __restrict__ out_gs,               // [n_rows]
    int32_t n_rows,
    int32_t cols) {
    pdl_wait();
    __shared__ float sm_wmax[5];
    __shared__ float sm_gtok[2];

    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const bool one_term = (cols < 0);
    if (cols < 0) cols = -cols;
    const int tid = threadIdx.x; // 0..159
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int nb = cols >> 4;    // 144 or 72
    const int n64 = cols >> 6;   // 36 or 18
    const unsigned long long x_addr = reinterpret_cast<unsigned long long>(x4_base);
    const bool x_is_f16 = (x_addr & 1ULL) != 0ULL;
    const float4* xr4 = reinterpret_cast<const float4*>(x_addr & ~1ULL) + static_cast<size_t>(r) * (cols >> 2);
    const uint4* xr_f16 = reinterpret_cast<const uint4*>(x_addr & ~1ULL) + static_cast<size_t>(r) * (cols >> 3);

    float x[16];
    float bm = 0.0f;
    if (tid < nb) {
        if (x_is_f16) {
            const uint4* p = xr_f16 + tid * 2;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 v = p[q];
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float a = fp16_bits_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
                    const float b = fp16_bits_to_f32(static_cast<uint16_t>(words[w] >> 16));
                    x[8 * q + 2 * w + 0] = a;
                    x[8 * q + 2 * w + 1] = b;
                    bm = fmaxf(bm, fmaxf(fabsf(a), fabsf(b)));
                }
            }
        } else {
            const float4* p = xr4 + tid * 4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = p[q];
                x[4 * q + 0] = v.x;
                x[4 * q + 1] = v.y;
                x[4 * q + 2] = v.z;
                x[4 * q + 3] = v.w;
                bm = fmaxf(bm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    }

    const float wmax = warp_max(bm);
    if (lane == 0) {
        sm_wmax[warp_id] = wmax;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int n_warps = blockDim.x >> 5;
        float amax = (lane < n_warps) ? sm_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            const float g_tok = amax * (1.0f / 2688.0f);
            out_gs[r] = g_tok;
            sm_gtok[0] = g_tok;
            sm_gtok[1] = (amax > 0.0f) ? ptx_rcp(g_tok) : 0.0f;
        }
    }
    __syncthreads();

    const float g_tok = sm_gtok[0];
    const float inv_g = sm_gtok[1];
    uint32_t sb0_u = 0u;
    uint32_t sb1_u = 0u;
    if (tid < nb) {
        const uint8_t sb0 = cvt_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
        const float sd0 = ue4m3_to_f32_exact(sb0) * g_tok;
        const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
        const uint2 w0 = pack_e2m1_subblock16(x, inv0);

        uint2* row_codes = out_codes_u64 + static_cast<size_t>(r) * (one_term ? nb : (2 * nb));
        const int ks64 = tid >> 2;
        const int sub4 = tid & 3;
        row_codes[(one_term ? ks64 : (2 * ks64)) * 4 + sub4] = w0;
        sb0_u = sb0;
        if (!one_term) {
            float m2 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = (w0.x >> (8 * j)) & 0xFFu;
                const uint32_t b1 = (w0.y >> (8 * j)) & 0xFFu;
                x[j]      -= e2m1_code_to_f32(b0 & 0xFu) * sd0;
                x[j + 8]  -= e2m1_code_to_f32(b0 >> 4)   * sd0;
                x[j + 4]  -= e2m1_code_to_f32(b1 & 0xFu) * sd0;
                x[j + 12] -= e2m1_code_to_f32(b1 >> 4)   * sd0;
                m2 = fmaxf(m2, fmaxf(fmaxf(fabsf(x[j]), fabsf(x[j + 8])), fmaxf(fabsf(x[j + 4]), fabsf(x[j + 12]))));
            }

            const uint8_t sb1 = cvt_f32_to_ue4m3_byte(m2 * inv_g * (1.0f / 6.0f));
            const float sd1 = ue4m3_to_f32_exact(sb1) * g_tok;
            const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
            const uint2 w1 = pack_e2m1_subblock16(x, inv1);
            row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;
            sb1_u = sb1;
        }
    }
    uint32_t p0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
    uint32_t p1 = 0u;
    if (!one_term) {
        p1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
        p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2) << 16;
    }
    if (tid < nb && (lane & 3) == 0) {
        out_sc_u64[static_cast<size_t>(r) * n64 + (tid >> 2)] = make_uint2(p0, p1);
    }
}

// Pre-gather `[B, D]` 2-term NVFP4 activations ONCE into contiguous `sorted_base` order inside `pair_output`!
// Grid: `(1, max_tiles_128)`, Block: `256` (`TileTokens = 128` matches `128x128` `2` CTAs/SM MoE tiles!)
extern "C" __global__ void ink2_gather_nvfp4_sorted_b(
    const uint4* __restrict__ src_codes_u128, // [B, 144]
    const uint4* __restrict__ src_sc_u128,    // [B, 18] (`36` `uint2`s)
    const float* __restrict__ src_gs,         // [B]
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    uint4* __restrict__ dst_codes_u128,       // [B * 8, 144]
    uint4* __restrict__ dst_sc_u128,          // [B * 8, 18]
    float* __restrict__ dst_gs) {             // [B * 8]
    pdl_wait();
    const bool one_term = (reinterpret_cast<uint64_t>(src_codes_u128) & 1ull) != 0ull;
    src_codes_u128 = reinterpret_cast<const uint4*>(reinterpret_cast<uint64_t>(src_codes_u128) & ~1ull);
    __shared__ int32_t sm_blk_off[129];
    __shared__ int32_t sm_row_off[129];
    __shared__ int32_t sm_toks[128];

    int expert = 0;
    int first = 0;
    int count = 0;
    size_t sorted_base = 0;
    if (!resolve_flat_expert_tile<128>(exp_counts, sm_blk_off, sm_row_off, expert, first, count, sorted_base)) {
        return;
    }
    const int tid = threadIdx.x;
    const int live = min(128, count - first);
    if (tid < live) {
        const int tok = exp_toks[expert_map_offset(expert, first + tid)];
        sm_toks[tid] = tok;
        dst_gs[sorted_base + static_cast<size_t>(tid)] = src_gs[tok];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int t = warp_id; t < live; t += 8) {
        const size_t src = static_cast<size_t>(sm_toks[t]);
        const size_t dst = sorted_base + static_cast<size_t>(t);
        if (one_term) {
            const uint4* sc_p = src_codes_u128 + src * 72u;
            uint4* dc_p = dst_codes_u128 + dst * 72u;
            #pragma unroll
            for (int j = lane; j < 72; j += 32) {
                dc_p[j] = sc_p[j];
            }
        } else {
            const uint4* sc_p = src_codes_u128 + src * 144u;
            uint4* dc_p = dst_codes_u128 + dst * 144u;
            #pragma unroll
            for (int i = lane; i < 144; i += 32) {
                dc_p[i] = sc_p[i];
            }
        }
        if (lane < 18) {
            dst_sc_u128[dst * 18u + lane] = src_sc_u128[src * 18u + lane];
        }
    }
}

// Grid: `(9, max_tiles_128)`, Block: `512` (`256 weight rows x 128 tokens`, 3-Stage `K_STAGE=64`, XOR-Swizzled `57,352` B SMEM!)
// Halves `sorted_x` activation reads (`18x -> 9x`) while running `16` warps/SM AND keeping SMEM `<= 64 KiB` (`64 KiB` full L1 preserved)!
struct Nvfp4TcSmem256x128_3Stage {
    union {
        struct {
            uint4 sm_w[3][256][2];     // 24,576 B (XOR swizzled `wq2 ^ ((r >> 2) & 1)` -> bank-conflict-free!)
            uint4 sm_x[3][128][4];     // 24,576 B (XOR swizzled `xq4 ^ ((xr >> 1) & 3)` -> 32-bank bijection!)
            uint32_t sm_wsc[8][256];   //  8,192 B (ping-pong 2x4-stage banks -> 512-thread 4-stage batch unpack, 0 race!)
            uint2 sm_xsc[3][128];      //  3,072 B
        };
        float sm_ep_f32[64][129];      // 33,024 B (`<= 60,416 B`, GateUp coalesced `float4` epilogue!)
        uint32_t sm_ep_f16x2[64][129]; // 33,024 B (`<= 60,416 B`, Down coalesced `uint4` epilogue!)
    };
    float sm_xgs[128];         //    512 B
    int32_t sm_out_pairs[128]; //    512 B
    int32_t sm_blk_off[129];   //    516 B
    int32_t sm_row_off[129];   //    516 B
}; // Total = 62,472 B (`+ 32 + 1,024 = 63,528 B <= 64 KiB` -> `16` warps/SM + `64 KiB` full L1!)

template <bool Ternary>
__device__ __forceinline__ void stage_nvfp4_weight(
    uint4* shared, const uint4* weights, size_t group, bool is_last_tile, uint64_t evict_pol) {
    if constexpr (Ternary) {
        (void)is_last_tile;
        (void)evict_pol;
        const uint2 codes = reinterpret_cast<const uint2*>(weights)[group];
        *shared = make_uint4(ternary_nibbles(codes.x & 0xffffu), ternary_nibbles(codes.x >> 16),
                             ternary_nibbles(codes.y & 0xffffu), ternary_nibbles(codes.y >> 16));
    } else {
        cp_async16_cg_evict_last_tile(shared, weights + group, is_last_tile, evict_pol);
    }
}

template <bool GateUp, bool PackedScales, bool Ternary = false, bool StageMajor = false>
__device__ __forceinline__ void grouped_nvfp4_tc_impl(
    const uint4* __restrict__ weight_data,
    const uint32_t* __restrict__ weight_scales_u32,
    const float* __restrict__ amax,
    const uint4* __restrict__ x_codes_u128,
    const uint2* __restrict__ x_sc_u64,
    const float* __restrict__ x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ output_raw) {
    constexpr int kCols = GateUp ? leansonic::verified::kInk2D1520 : leansonic::verified::kInk2Ff1520;        // 2304 or 1152
    constexpr int kStages64 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;           // 36 or 18
    constexpr int kWRowU128 = GateUp ? leansonic::verified::kInk2Cols32D_1520 : leansonic::verified::kInk2Cols32Ff_1520;           // 72 or 36
    constexpr int kWScRowU32 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;          // 36 or 18 (`uint32_t`s)
    constexpr int kXRowU128 = GateUp ? leansonic::verified::kInk2Cols16D_1520 : leansonic::verified::kInk2Cols16Ff_1520;     // 144 or 72
    constexpr int kXScRowU64 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;          // 36 or 18 (`uint2`s)

    extern __shared__ __align__(16) uint8_t dyn_nvfp4_smem[];
    Nvfp4TcSmem256x128_3Stage* s = reinterpret_cast<Nvfp4TcSmem256x128_3Stage*>(dyn_nvfp4_smem);

    const bool one_term = (exp_end < 0);
    if (exp_end < 0) exp_end = -exp_end;
    int expert = 0;
    int first = 0;
    int count = 0;
    size_t sorted_base = 0;
    if (!resolve_flat_expert_tile<128>(exp_counts, s->sm_blk_off, s->sm_row_off, expert, first, count, sorted_base)) {
        return;
    }
    if (expert < exp_begin || expert >= exp_end) {
        return;
    }

    const int tid = threadIdx.x; // 0..511 (`16` warps/CTA!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp_id >> 1; // 0..7 (`8` row-warps x `32` rows = `256` weight rows!)
    const int wt = warp_id & 1;  // 0..1 (`2` token-warps x `64` tokens = `128` tokens!)
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
#if !INK2_HAS_SM120_BLOCKSCALE
    const int sub01 = (t >> 1) * 2;
    const uint32_t prmt_sel = (t & 1) ? 0x7362u : 0x5140u;
#endif

    auto map_w_row = [&](int sr) -> int {
        if constexpr (GateUp) {
            const int m_local = ((sr >> 4) << 3) | (sr & 7); // 0..127
            const int is_up = (sr >> 3) & 1;
            return blockIdx.x * 256 + 2 * m_local + is_up;
        } else {
            return blockIdx.x * 256 + sr;
        }
    };

    const int local_exp = expert - exp_begin;
    const size_t exp_base_row = static_cast<size_t>(local_exp) * (GateUp ? 2 * kFf : kD);
    const size_t full_exp_base_row = static_cast<size_t>(expert) * (GateUp ? 2 * kFf : kD);
    const int wr_r = tid >> 1;  // 0..255 (`2` lanes x `16B` = `32B` across all `512` threads!)
    const int wq2 = tid & 1;    // 0..1
    const size_t grow_wr = exp_base_row + map_w_row(wr_r);
    const size_t grow_sc_wr = full_exp_base_row + map_w_row(wr_r);
    const size_t grow_sc_tid256 = full_exp_base_row + map_w_row(tid & 255);
    const float expert_scale = amax[expert] * (1.0f / 2688.0f);

    const int live = min(128, count - first);
    if (tid < 128) {
        const int clamped = min(tid, live - 1);
        const size_t seq_idx = sorted_base + static_cast<size_t>(clamped);
        s->sm_xgs[tid] = (tid < live) ? x_gs[seq_idx] : 0.0f;
        if constexpr (!GateUp) {
            s->sm_out_pairs[tid] = exp_pairs[expert_map_offset(expert, first + clamped)];
        }
    }
    __syncthreads();

    const int xr = tid >> 2;  // 0..127 (`512` threads load ALL `128 x 64B` in `1` single pass!)
    const int xq4 = tid & 3;  // 0..3
    const size_t src_tok_xr = sorted_base + static_cast<size_t>(min(xr, live - 1));
    const int xid = tid - 256;
    const size_t seq_tok_xid = sorted_base + static_cast<size_t>(min(max(0, xid), live - 1));
    const bool is_last_tile = !Ternary && (first + 128 >= count);
    const uint64_t evict_pol = Ternary ? 0ull : make_l2_evict_first_policy();

    auto issue_stage = [&](int st, int ks64) {
        // The cached plane stores the 512 uint4 loads of a K stage consecutively.
        const size_t weight_group = StageMajor
            ? ((size_t(local_exp) * (2 * kFf / 256) + blockIdx.x) * kStages64 + ks64) * 512 + tid
            : grow_wr * kWRowU128 + ks64 * 2 + wq2;
        stage_nvfp4_weight<Ternary>(
            &s->sm_w[st][wr_r][wq2 ^ ((wr_r >> 2) & 1)],
            weight_data, weight_group,
            is_last_tile, evict_pol);
        cp_async16_cg_pred(
            &s->sm_x[st][xr][xq4 ^ ((xr >> 1) & 3)],
            x_codes_u128 + src_tok_xr * (one_term ? kWRowU128 : kXRowU128) + ks64 * (one_term ? 2 : 4) + xq4,
            (xr < live) && (!one_term || xq4 < 2));
        if (tid < 256) {
            if constexpr (!PackedScales) {
                cp_async4_ca_pred(&s->sm_wsc[st][tid], weight_scales_u32 + grow_sc_tid256 * kWScRowU32 + ks64, true);
            }
        } else if (tid < 384) {
            cp_async8_ca_pred(&s->sm_xsc[st][xid], x_sc_u64 + seq_tok_xid * kXScRowU64 + ks64, xid < live);
        }
        cp_async_commit_grp();
    };

    float acc[2][8][4] = {};
    // Packed-scale producers already read through registers. Sanitize once before
    // sharing each word. Raw-scale producers copy directly to shared memory.
    auto finite_packed_scale = [&](unsigned index) {
        return sanitize_ue4m3x4(expert_scale_word<true, 6, 64>(weight_scales_u32, index));
    };
    auto shared_scale = [&](int stage, int row) {
        const uint32_t word = s->sm_wsc[stage][row];
        if constexpr (PackedScales) return word;
        return sanitize_ue4m3x4(word);
    };

    issue_stage(0, 0);
    issue_stage(1, 1);
    if constexpr (PackedScales) {
        const int k_init = wq2 * 2;
        s->sm_wsc[k_init][wr_r] = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_init));
        s->sm_wsc[k_init + 1][wr_r] = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_init + 1));
    }

    int st = 0;
    int st_ld = 2;
    for (int ks64 = 0; ks64 < kStages64; ++ks64) {
        if (ks64 + 1 < kStages64) {
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();
        if (ks64 + 2 < kStages64) {
            issue_stage(st_ld, ks64 + 2);
            st_ld = (st_ld == 2) ? 0 : (st_ld + 1);
        }

        uint32_t next_wsc0 = 0u;
        uint32_t next_wsc1 = 0u;
        if constexpr (PackedScales) {
            if (((ks64 & 3) == 3) && (ks64 + 1 < kStages64)) {
                const int k_next = ks64 + 1 + wq2 * 2;
                if (k_next < kStages64) {
                    next_wsc0 = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_next));
                }
                if (k_next + 1 < kStages64) {
                    next_wsc1 = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_next + 1));
                }
            }
        }

        const int wsc_st = PackedScales ? (ks64 & 7) : st;
        if (wt * 64 < live) {
            unsigned wa[2][4];
            unsigned wsfa[2];
#if !INK2_HAS_SM120_BLOCKSCALE
            const uint32_t* w0_lo_sw[2];
            const uint32_t* w0_hi_sw[2];
            const uint32_t* w1_lo_sw[2];
            const uint32_t* w1_hi_sw[2];
            uint32_t sfa_r0_sw[2];
            uint32_t sfa_r1_sw[2];
#endif

            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                const int r_base = wr * 32 + rm * 16;
#if INK2_HAS_SM120_BLOCKSCALE
                const int lr_w = r_base + (lane & 15);
                const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
                unsigned u0, u1, u2, u3;
                ldsm_x4_b16(u0, u1, u2, u3, &s->sm_w[st][lr_w][col_w]);
                const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;
                wa[rm][0] = interleave_nvfp4_sub_sel(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 1), prmt_ldsm);
                wa[rm][1] = interleave_nvfp4_sub_sel(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 1), prmt_ldsm);
                wa[rm][2] = interleave_nvfp4_sub_sel(u2, __shfl_xor_sync(0xFFFFFFFFu, u2, 1), prmt_ldsm);
                wa[rm][3] = interleave_nvfp4_sub_sel(u3, __shfl_xor_sync(0xFFFFFFFFu, u3, 1), prmt_ldsm);
                wsfa[rm] = shared_scale(wsc_st, r_base + sfa_row);
#else
                const int r0 = r_base + g;
                const int r1 = r0 + 8;
                const uint32_t* w0_lo = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r0][0 ^ ((r0 >> 2) & 1)]);
                const uint32_t* w0_hi = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r0][1 ^ ((r0 >> 2) & 1)]);
                const uint32_t* w1_lo = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r1][0 ^ ((r1 >> 2) & 1)]);
                const uint32_t* w1_hi = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r1][1 ^ ((r1 >> 2) & 1)]);
                wa[rm][0] = interleave_nvfp4_sub_sel(w0_lo[sub01], w0_lo[sub01 + 1], prmt_sel);
                wa[rm][1] = interleave_nvfp4_sub_sel(w1_lo[sub01], w1_lo[sub01 + 1], prmt_sel);
                wa[rm][2] = interleave_nvfp4_sub_sel(w0_hi[sub01], w0_hi[sub01 + 1], prmt_sel);
                wa[rm][3] = interleave_nvfp4_sub_sel(w1_hi[sub01], w1_hi[sub01 + 1], prmt_sel);
                wsfa[rm] = shared_scale(wsc_st, r_base + sfa_row);
                w0_lo_sw[rm] = w0_lo;
                w0_hi_sw[rm] = w0_hi;
                w1_lo_sw[rm] = w1_lo;
                w1_hi_sw[rm] = w1_hi;
                sfa_r0_sw[rm] = shared_scale(wsc_st, r0);
                sfa_r1_sw[rm] = shared_scale(wsc_st, r1);
#endif
            }

#if INK2_HAS_SM120_BLOCKSCALE
            if (one_term) {
                #pragma unroll
                for (int nt = 0; nt < 8; nt += 2) {
                    if (wt * 64 + nt * 8 < live) {
                        const int lr_x = wt * 64 + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
                        const int col_x = ((lane >> 3) & 1) ^ ((lr_x >> 1) & 3);
                        unsigned b00, b01, b10, b11;
                        ldsm_x4_b16(b00, b01, b10, b11, &s->sm_x[st][lr_x][col_x]);
                        const uint32_t xsc0 = s->sm_xsc[st][wt * 64 + nt * 8 + g].x;
                        #pragma unroll
                        for (int rm = 0; rm < 2; ++rm) {
                            mma_nvfp4_m16n8k64(
                                acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                b00, b01, wsfa[rm], xsc0,
                                nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr,
                                0u, 0u, 0u, 0u);
                        }
                        if (wt * 64 + (nt + 1) * 8 < live) {
                            const uint32_t xsc1 = s->sm_xsc[st][wt * 64 + (nt + 1) * 8 + g].x;
                            #pragma unroll
                            for (int rm = 0; rm < 2; ++rm) {
                                mma_nvfp4_m16n8k64(
                                    acc[rm][nt + 1], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                    b10, b11, wsfa[rm], xsc1,
                                    nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    0u, 0u, 0u, 0u);
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; nt += 2) {
                    if (wt * 64 + nt * 8 < live) {
                        const uint2 xsc0 = s->sm_xsc[st][wt * 64 + nt * 8 + g];
                        const bool live1 = (wt * 64 + (nt + 1) * 8 < live);
                        const uint2 xsc1 = live1 ? s->sm_xsc[st][wt * 64 + (nt + 1) * 8 + g] : make_uint2(0u, 0u);
                        const int lr_x = wt * 64 + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int col_x = (2 * u + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                            unsigned b00, b01, b10, b11;
                            ldsm_x4_b16(b00, b01, b10, b11, &s->sm_x[st][lr_x][col_x]);
                            const uint32_t sfb0 = (u == 0) ? xsc0.x : xsc0.y;
                            #pragma unroll
                            for (int rm = 0; rm < 2; ++rm) {
                                mma_nvfp4_m16n8k64(
                                    acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                    b00, b01, wsfa[rm], sfb0,
                                    nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    0u, 0u, 0u, 0u);
                            }
                            if (live1) {
                                const uint32_t sfb1 = (u == 0) ? xsc1.x : xsc1.y;
                                #pragma unroll
                                for (int rm = 0; rm < 2; ++rm) {
                                    mma_nvfp4_m16n8k64(
                                        acc[rm][nt + 1], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                        b10, b11, wsfa[rm], sfb1,
                                        nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, nullptr,
                                        0u, 0u, 0u, 0u);
                                }
                            }
                        }
                    }
                }
            }
#else
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (wt * 64 + nt * 8 < live) {
                    const int tok_row = wt * 64 + nt * 8 + g;
                    const int tc0 = wt * 64 + nt * 8 + 2 * t;
                    const int tc1 = tc0 + 1;
                    const uint2 xsc2 = s->sm_xsc[st][tok_row];
                    const uint2 xsc_c0 = s->sm_xsc[st][tc0];
                    const uint2 xsc_c1 = s->sm_xsc[st][tc1];

                    if (one_term) {
                        const uint32_t* x_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tok_row][0 ^ ((tok_row >> 1) & 3)]);
                        const uint32_t* x_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tok_row][1 ^ ((tok_row >> 1) & 3)]);
                        const unsigned b0 = x_lo[t];
                        const unsigned b1 = x_hi[t];
                        const uint32_t* xb_c0_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc0][0 ^ ((tc0 >> 1) & 3)]);
                        const uint32_t* xb_c0_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc0][1 ^ ((tc0 >> 1) & 3)]);
                        const uint32_t* xb_c1_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc1][0 ^ ((tc1 >> 1) & 3)]);
                        const uint32_t* xb_c1_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc1][1 ^ ((tc1 >> 1) & 3)]);

                        #pragma unroll
                        for (int rm = 0; rm < 2; ++rm) {
                            mma_nvfp4_m16n8k64(
                                acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                b0, b1, wsfa[rm], xsc2.x,
                                w0_lo_sw[rm], w0_hi_sw[rm], w1_lo_sw[rm], w1_hi_sw[rm],
                                xb_c0_lo, xb_c0_hi, xb_c1_lo, xb_c1_hi,
                                sfa_r0_sw[rm], sfa_r1_sw[rm], xsc_c0.x, xsc_c1.x);
                        }
                    } else {
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const uint32_t* x_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tok_row][(2 * u) ^ ((tok_row >> 1) & 3)]);
                            const uint32_t* x_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tok_row][(2 * u + 1) ^ ((tok_row >> 1) & 3)]);
                            const unsigned b0 = x_lo[t];
                            const unsigned b1 = x_hi[t];
                            const unsigned sfb = (u == 0) ? xsc2.x : xsc2.y;
                            const uint32_t sfb_c0 = (u == 0) ? xsc_c0.x : xsc_c0.y;
                            const uint32_t sfb_c1 = (u == 0) ? xsc_c1.x : xsc_c1.y;
                            const uint32_t* xb_c0_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc0][(2 * u) ^ ((tc0 >> 1) & 3)]);
                            const uint32_t* xb_c0_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc0][(2 * u + 1) ^ ((tc0 >> 1) & 3)]);
                            const uint32_t* xb_c1_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc1][(2 * u) ^ ((tc1 >> 1) & 3)]);
                            const uint32_t* xb_c1_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc1][(2 * u + 1) ^ ((tc1 >> 1) & 3)]);

                            #pragma unroll
                            for (int rm = 0; rm < 2; ++rm) {
                                mma_nvfp4_m16n8k64(
                                    acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                    b0, b1, wsfa[rm], sfb,
                                    w0_lo_sw[rm], w0_hi_sw[rm], w1_lo_sw[rm], w1_hi_sw[rm],
                                    xb_c0_lo, xb_c0_hi, xb_c1_lo, xb_c1_hi,
                                    sfa_r0_sw[rm], sfa_r1_sw[rm], sfb_c0, sfb_c1);
                            }
                        }
                    }
                }
            }
#endif
        }
        const int st_next = (st == 2) ? 0 : (st + 1);
        if constexpr (PackedScales) {
            if (((ks64 & 3) == 3) && (ks64 + 1 < kStages64)) {
                const int next_bank = ((ks64 + 1) & 4) + wq2 * 2;
                s->sm_wsc[next_bank][wr_r] = next_wsc0;
                s->sm_wsc[next_bank + 1][wr_r] = next_wsc1;
            }
        }
        if constexpr (!PackedScales) {
            __syncthreads();
        }
        st = st_next;
    }

    // Coalesced 2-half SMEM epilogue (`0` extra SMEM, `0-ULP` bit-exact):
    // Half 0 (`wt == 0`, tokens `0..63`) then Half 1 (`wt == 1`, tokens `64..127`),
    // streamed out by all 16 warps as coalesced 16-byte `float4` / `uint4` stores!
    __syncthreads();
    const int n_halves = (live > 64) ? 2 : 1;
    for (int half = 0; half < n_halves; ++half) {
        const int h_base = half * 64;
        const int h_live = min(64, live - h_base);
        if (wt == half) {
            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int tok_in_half = nt * 8 + 2 * t + c;
                        const int tok_local = h_base + tok_in_half;
                        const float tot_scale = (tok_local < live) ? (expert_scale * s->sm_xgs[tok_local]) : 0.0f;
                        if constexpr (GateUp) {
                            const float gv = acc[rm][nt][c] * tot_scale;
                            const float uv = acc[rm][nt][2 + c] * tot_scale;
                            const float situ = (tok_local < live)
                                ? (4.0f * ptx_tanh(gv * 0.25f) * ptx_sigmoid(gv) * 25.0f * ptx_tanh(uv * 0.04f))
                                : 0.0f;
                            const int m_loc = wr * 16 + rm * 8 + g;
                            if (one_term) {
                                const float situ_odd = __shfl_xor_sync(0xFFFFFFFFu, situ, 4);
                                if (tok_local < live && (g & 1) == 0) {
                                    s->sm_ep_f16x2[tok_in_half][m_loc >> 1] = pack_f16x2_rn(situ, situ_odd);
                                }
                            } else if (tok_local < live) {
                                s->sm_ep_f32[tok_in_half][m_loc] = situ;
                            }
                        } else {
                            const float v0 = acc[rm][nt][c] * tot_scale;
                            const float v1 = acc[rm][nt][2 + c] * tot_scale;
                            const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                            const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                            if (tok_local < live && (g & 1) == 0) {
                                const int r_loc = wr * 32 + rm * 16 + g;
                                s->sm_ep_f16x2[tok_in_half][r_loc >> 1] = pack_f16x2_rn(v0, v0_odd);
                                s->sm_ep_f16x2[tok_in_half][(r_loc + 8) >> 1] = pack_f16x2_rn(v1, v1_odd);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (GateUp) {
            if (one_term) {
                uint32_t* out_f16x2 = static_cast<uint32_t*>(output_raw);
                const int m0_half = (blockIdx.x * 128) >> 1;
                const int half_w = warp_id * 2 + (lane >> 4);
                const int c4 = (lane & 15) * 4;
                for (int tk = half_w; tk < h_live; tk += 32) {
                    const size_t dst_seq = sorted_base + static_cast<size_t>(h_base + tk);
                    *reinterpret_cast<uint4*>(out_f16x2 + dst_seq * (kFf >> 1) + m0_half + c4) = make_uint4(
                        s->sm_ep_f16x2[tk][c4],
                        s->sm_ep_f16x2[tk][c4 + 1],
                        s->sm_ep_f16x2[tk][c4 + 2],
                        s->sm_ep_f16x2[tk][c4 + 3]);
                }
            } else {
                float* output = static_cast<float*>(output_raw);
                const int m0 = blockIdx.x * 128;
                for (int tk = warp_id; tk < h_live; tk += 16) {
                    const size_t dst_seq = sorted_base + static_cast<size_t>(h_base + tk);
                    const int c4 = lane * 4;
                    *reinterpret_cast<float4*>(output + dst_seq * kFf + m0 + c4) = make_float4(
                        s->sm_ep_f32[tk][c4],
                        s->sm_ep_f32[tk][c4 + 1],
                        s->sm_ep_f32[tk][c4 + 2],
                        s->sm_ep_f32[tk][c4 + 3]);
                }
            }
        } else {
            uint32_t* out_f16x2 = static_cast<uint32_t*>(output_raw);
            const int r0_half = (blockIdx.x * 256) >> 1;
            for (int tk = warp_id; tk < h_live; tk += 16) {
                const size_t dst_pair = static_cast<size_t>(s->sm_out_pairs[h_base + tk]);
                const int c4 = lane * 4;
                *reinterpret_cast<uint4*>(out_f16x2 + dst_pair * (kD >> 1) + r0_half + c4) = make_uint4(
                    s->sm_ep_f16x2[tk][c4],
                    s->sm_ep_f16x2[tk][c4 + 1],
                    s->sm_ep_f16x2[tk][c4 + 2],
                    s->sm_ep_f16x2[tk][c4 + 3]);
            }
        }
        if (half + 1 < n_halves) {
            __syncthreads();
        }
    }
}

// 1-Term K=128 2-Stage `cp.async` + `LDSM.x4` NVFP4 Grouped MoE (`61,960 B <= 64 KiB`, HALF barriers, 32 OMMAs/barrier!)
struct Nvfp4TcSmem256x128_1TermK128 {
    union {
        struct {
            uint4 sm_w[2][256][4];     // 32,768 B (`2` stages x `2` K=64 sub-stages)
            uint4 sm_x[2][128][4];     // 16,384 B (`2` stages x `2` K=64 sub-stages)
        };
        uint32_t sm_ep_f16x2[64][129]; // 33,024 B (`<= 49,152 B`)
    };
    uint32_t sm_wsc[8][256];           //  8,192 B
    uint32_t sm_xsc[2][2][128];        //  2,048 B
    float sm_xgs[128];                 //    512 B
    int32_t sm_out_pairs[128];         //    512 B
    int32_t sm_blk_off[129];           //    516 B
    int32_t sm_row_off[129];           //    516 B
}; // Total = 61,960 B (`+ 1,024 B sys = 62,984 B <= 65,536 B` -> full 64 KiB L1 preserved!)

template <bool GateUp, bool StageMajor = false>
__device__ __forceinline__ void grouped_nvfp4_tc_1term_k128_impl(
    const uint4* __restrict__ weight_data,
    const uint32_t* __restrict__ weight_scales_u32,
    const float* __restrict__ amax,
    const uint4* __restrict__ x_codes_u128,
    const uint2* __restrict__ x_sc_u64,
    const float* __restrict__ x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ output_raw) {
#if INK2_HAS_SM120_BLOCKSCALE
    constexpr int kCols = GateUp ? leansonic::verified::kInk2D1520 : leansonic::verified::kInk2Ff1520;        // 2304 or 1152
    constexpr int kStages64 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;           // 36 or 18
    constexpr int kStages128 = GateUp ? leansonic::verified::kInk2Cols128D_1520 : leansonic::verified::kInk2Cols128Ff_1520;         // 18 or 9
    constexpr int kWRowU128 = GateUp ? leansonic::verified::kInk2Cols32D_1520 : leansonic::verified::kInk2Cols32Ff_1520;           // 72 or 36
    constexpr int kWScRowU32 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;          // 36 or 18
    constexpr int kXScRowU64 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;          // 36 or 18

    extern __shared__ __align__(16) uint8_t dyn_nvfp4_k128_smem[];
    Nvfp4TcSmem256x128_1TermK128* s = reinterpret_cast<Nvfp4TcSmem256x128_1TermK128*>(dyn_nvfp4_k128_smem);

    if (exp_end < 0) exp_end = -exp_end;
    int expert = 0;
    int first = 0;
    int count = 0;
    size_t sorted_base = 0;
    if (!resolve_flat_expert_tile<128>(exp_counts, s->sm_blk_off, s->sm_row_off, expert, first, count, sorted_base)) {
        return;
    }
    if (expert < exp_begin || expert >= exp_end) {
        return;
    }

    const int tid = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp_id >> 1; // 0..7
    const int wt = warp_id & 1;  // 0..1
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    const int sfa_row = ((lane & 1) << 3) | g;
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    auto map_w_row = [&](int sr) -> int {
        if constexpr (GateUp) {
            const int m_local = ((sr >> 4) << 3) | (sr & 7);
            const int is_up = (sr >> 3) & 1;
            return blockIdx.x * 256 + 2 * m_local + is_up;
        } else {
            return blockIdx.x * 256 + sr;
        }
    };

    const int local_exp = expert - exp_begin;
    const size_t exp_base_row = static_cast<size_t>(local_exp) * (GateUp ? 2 * kFf : kD);
    const size_t full_exp_base_row = static_cast<size_t>(expert) * (GateUp ? 2 * kFf : kD);
    const int wr_r = tid >> 1;   // 0..255
    const int wq2 = tid & 1;     // 0..1
    const size_t grow_wr = exp_base_row + map_w_row(wr_r);
    const size_t grow_sc_wr = full_exp_base_row + map_w_row(wr_r);
    const float expert_scale = amax[expert] * (1.0f / 2688.0f);

    const int live = min(128, count - first);
    if (tid < 128) {
        const int clamped = min(tid, live - 1);
        const size_t seq_idx = sorted_base + static_cast<size_t>(clamped);
        s->sm_xgs[tid] = (tid < live) ? x_gs[seq_idx] : 0.0f;
        if constexpr (!GateUp) {
            s->sm_out_pairs[tid] = exp_pairs[expert_map_offset(expert, first + clamped)];
        }
    }
    __syncthreads();

    const int xr = tid >> 2;   // 0..127
    const int xq4 = tid & 3;   // 0..3 (`2` sub-stages x `2` uint4s)
    const size_t src_tok_xr = sorted_base + static_cast<size_t>(min(xr, live - 1));
    const int xsc_sub = tid >> 7;   // 0..1 for tid < 256
    const int xsc_id = tid & 127;   // 0..127
    const size_t seq_tok_xsc = sorted_base + static_cast<size_t>(min(xsc_id, live - 1));
    const bool is_last_tile = (first + 128 >= count);
    const uint64_t evict_pol = make_l2_evict_first_policy();

    auto issue_stage128 = [&](int st, int ks128) {
        const int ks64_0 = ks128 * 2;
        const int ks64_1 = ks64_0 + 1;
        const size_t wg0 = StageMajor
            ? ((size_t(local_exp) * (2 * kFf / 256) + blockIdx.x) * kStages64 + ks64_0) * 512 + tid
            : grow_wr * kWRowU128 + ks64_0 * 2 + wq2;
        const size_t wg1 = StageMajor
            ? ((size_t(local_exp) * (2 * kFf / 256) + blockIdx.x) * kStages64 + ks64_1) * 512 + tid
            : grow_wr * kWRowU128 + ks64_1 * 2 + wq2;
        stage_nvfp4_weight<false>(&s->sm_w[st][wr_r][(0 + wq2) ^ ((wr_r >> 1) & 3)], weight_data, wg0, is_last_tile, evict_pol);
        stage_nvfp4_weight<false>(&s->sm_w[st][wr_r][(2 + wq2) ^ ((wr_r >> 1) & 3)], weight_data, wg1, is_last_tile, evict_pol);
        cp_async16_cg_pred(
            &s->sm_x[st][xr][xq4 ^ ((xr >> 1) & 3)],
            x_codes_u128 + src_tok_xr * kWRowU128 + ks128 * 4 + xq4,
            xr < live);
        if (tid < 256) {
            cp_async4_ca_pred(
                &s->sm_xsc[st][xsc_sub][xsc_id],
                &x_sc_u64[seq_tok_xsc * kXScRowU64 + ks64_0 + xsc_sub].x,
                xsc_id < live);
        }
        cp_async_commit_grp();
    };

    auto finite_packed_scale = [&](unsigned index) {
        return sanitize_ue4m3x4(expert_scale_word<true, 6, 64>(weight_scales_u32, index));
    };

    float acc[2][8][4] = {};
    issue_stage128(0, 0);
    {
        const int k_init = wq2 * 2;
        s->sm_wsc[k_init][wr_r] = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_init));
        s->sm_wsc[k_init + 1][wr_r] = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_init + 1));
    }

    for (int ks128 = 0; ks128 < kStages128; ++ks128) {
        const int st = ks128 & 1;
        cp_async_wait_grp<0>();
        __syncthreads();
        if (ks128 + 1 < kStages128) {
            issue_stage128(st ^ 1, ks128 + 1);
        }

        uint32_t next_wsc0 = 0u;
        uint32_t next_wsc1 = 0u;
        if (((ks128 & 1) == 1) && (ks128 + 1 < kStages128)) {
            const int k_next = (ks128 + 1) * 2 + wq2 * 2;
            if (k_next < kStages64) {
                next_wsc0 = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_next));
            }
            if (k_next + 1 < kStages64) {
                next_wsc1 = finite_packed_scale(static_cast<unsigned>(grow_sc_wr * kWScRowU32 + k_next + 1));
            }
        }

        if (wt * 64 < live) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int wsc_st = (ks128 * 2 + sub) & 7;
                unsigned wa[2][4];
                unsigned wsfa[2];
                #pragma unroll
                for (int rm = 0; rm < 2; ++rm) {
                    const int r_base = wr * 32 + rm * 16;
                    const int lr_w = r_base + (lane & 15);
                    const int col_w = (sub * 2 + (lane >> 4)) ^ ((lr_w >> 1) & 3);
                    unsigned u0, u1, u2, u3;
                    ldsm_x4_b16(u0, u1, u2, u3, &s->sm_w[st][lr_w][col_w]);
                    wa[rm][0] = interleave_nvfp4_sub_sel(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 1), prmt_ldsm);
                    wa[rm][1] = interleave_nvfp4_sub_sel(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 1), prmt_ldsm);
                    wa[rm][2] = interleave_nvfp4_sub_sel(u2, __shfl_xor_sync(0xFFFFFFFFu, u2, 1), prmt_ldsm);
                    wa[rm][3] = interleave_nvfp4_sub_sel(u3, __shfl_xor_sync(0xFFFFFFFFu, u3, 1), prmt_ldsm);
                    wsfa[rm] = s->sm_wsc[wsc_st][r_base + sfa_row];
                }
                #pragma unroll
                for (int nt = 0; nt < 8; nt += 2) {
                    if (wt * 64 + nt * 8 < live) {
                        const int lr_x = wt * 64 + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
                        const int col_x = (sub * 2 + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                        unsigned b00, b01, b10, b11;
                        ldsm_x4_b16(b00, b01, b10, b11, &s->sm_x[st][lr_x][col_x]);
                        const uint32_t xsc0 = s->sm_xsc[st][sub][wt * 64 + nt * 8 + g];
                        #pragma unroll
                        for (int rm = 0; rm < 2; ++rm) {
                            mma_nvfp4_m16n8k64(
                                acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                b00, b01, wsfa[rm], xsc0,
                                nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr,
                                0u, 0u, 0u, 0u);
                        }
                        if (wt * 64 + (nt + 1) * 8 < live) {
                            const uint32_t xsc1 = s->sm_xsc[st][sub][wt * 64 + (nt + 1) * 8 + g];
                            #pragma unroll
                            for (int rm = 0; rm < 2; ++rm) {
                                mma_nvfp4_m16n8k64(
                                    acc[rm][nt + 1], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                    b10, b11, wsfa[rm], xsc1,
                                    nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    0u, 0u, 0u, 0u);
                            }
                        }
                    }
                }
            }
        }

        if (((ks128 & 1) == 1) && (ks128 + 1 < kStages128)) {
            const int next_bank = (((ks128 + 1) * 2) & 4) + wq2 * 2;
            s->sm_wsc[next_bank][wr_r] = next_wsc0;
            s->sm_wsc[next_bank + 1][wr_r] = next_wsc1;
        }
    }

    __syncthreads();
    const int n_halves = (live > 64) ? 2 : 1;
    for (int half = 0; half < n_halves; ++half) {
        const int h_base = half * 64;
        const int h_live = min(64, live - h_base);
        if (wt == half) {
            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int tok_in_half = nt * 8 + 2 * t + c;
                        const int tok_local = h_base + tok_in_half;
                        const float tot_scale = (tok_local < live) ? (expert_scale * s->sm_xgs[tok_local]) : 0.0f;
                        if constexpr (GateUp) {
                            const float gv = acc[rm][nt][c] * tot_scale;
                            const float uv = acc[rm][nt][2 + c] * tot_scale;
                            const float situ = (tok_local < live)
                                ? (4.0f * ptx_tanh(gv * 0.25f) * ptx_sigmoid(gv) * 25.0f * ptx_tanh(uv * 0.04f))
                                : 0.0f;
                            const float situ_odd = __shfl_xor_sync(0xFFFFFFFFu, situ, 4);
                            if (tok_local < live && (g & 1) == 0) {
                                s->sm_ep_f16x2[tok_in_half][(wr * 16 + rm * 8 + g) >> 1] = pack_f16x2_rn(situ, situ_odd);
                            }
                        } else {
                            const float v0 = acc[rm][nt][c] * tot_scale;
                            const float v1 = acc[rm][nt][2 + c] * tot_scale;
                            const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                            const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                            if (tok_local < live && (g & 1) == 0) {
                                const int r_loc = wr * 32 + rm * 16 + g;
                                s->sm_ep_f16x2[tok_in_half][r_loc >> 1] = pack_f16x2_rn(v0, v0_odd);
                                s->sm_ep_f16x2[tok_in_half][(r_loc + 8) >> 1] = pack_f16x2_rn(v1, v1_odd);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        uint32_t* out_f16x2 = static_cast<uint32_t*>(output_raw);
        if constexpr (GateUp) {
            const int m0_half = (blockIdx.x * 128) >> 1;
            const int half_w = warp_id * 2 + (lane >> 4);
            const int c4 = (lane & 15) * 4;
            for (int tk = half_w; tk < h_live; tk += 32) {
                const size_t dst_seq = sorted_base + static_cast<size_t>(h_base + tk);
                *reinterpret_cast<uint4*>(out_f16x2 + dst_seq * (kFf >> 1) + m0_half + c4) = make_uint4(
                    s->sm_ep_f16x2[tk][c4],
                    s->sm_ep_f16x2[tk][c4 + 1],
                    s->sm_ep_f16x2[tk][c4 + 2],
                    s->sm_ep_f16x2[tk][c4 + 3]);
            }
        } else {
            const int r0_half = (blockIdx.x * 256) >> 1;
            for (int tk = warp_id; tk < h_live; tk += 16) {
                const size_t dst_pair = static_cast<size_t>(s->sm_out_pairs[h_base + tk]);
                const int c4 = lane * 4;
                *reinterpret_cast<uint4*>(out_f16x2 + dst_pair * (kD >> 1) + r0_half + c4) = make_uint4(
                    s->sm_ep_f16x2[tk][c4],
                    s->sm_ep_f16x2[tk][c4 + 1],
                    s->sm_ep_f16x2[tk][c4 + 2],
                    s->sm_ep_f16x2[tk][c4 + 3]);
            }
        }
        if (half + 1 < n_halves) {
            __syncthreads();
        }
    }
#else
    (void)weight_data; (void)weight_scales_u32; (void)amax;
    (void)x_codes_u128; (void)x_sc_u64; (void)x_gs;
    (void)exp_counts; (void)exp_pairs; (void)exp_begin; (void)exp_end; (void)output_raw;
    __trap();
#endif
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_up_stage_1term_k128(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_1term_k128_impl<true, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_up_situ_1term_k128(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_1term_k128_impl<true, false>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_down_1term_k128(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_1term_k128_impl<false, false>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_up_situ(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_impl<true, false>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_up_situ_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_impl<true, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_up_stage_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_impl<true, true, false, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

// A block writes one K=64 stage for one expert and 256 gate/up weight rows.
// Source and destination contain exactly the same uint4 vectors.
extern "C" __global__ __launch_bounds__(512, 1) void ink2_pack_nvfp4_gate_stages(
    const uint4* __restrict__ source, uint4* __restrict__ target) {
    pdl_wait();
    const unsigned stage = blockIdx.x % (kD / 64);
    const unsigned tile = blockIdx.x / (kD / 64);
    const unsigned sr = threadIdx.x / 2;
    const unsigned physical_row = (sr / 16) * 16 + (sr % 8) * 2 + ((sr / 8) & 1);
    const unsigned row = (blockIdx.y * (2 * kFf) + tile * 256 + physical_row);
    target[(blockIdx.y * gridDim.x + blockIdx.x) * 512 + threadIdx.x] =
        source[row * (kD / 32) + stage * 2 + (threadIdx.x & 1)];
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_ternary_tc_up_situ_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_impl<true, true, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_down(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_impl<false, false>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_nvfp4_tc_down_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_impl<false, true>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_ternary_tc_down_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_impl<false, true, true>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

// V13 (`#79`): `TileTokens = 160` (`192 weight rows x 160 tokens`, 3-Stage `57,608` B `<= 64 KiB` SMEM, `Block = 384`!)
// Eliminates `TileTokens = 128` boundary splitting at `B = 2048` (`mean = 128, std = 11` -> `99.6%` of experts fit in `1` tile!)
// while preserving full 3-Stage `cp.async`, `64 KiB` L1 cache, and active `wt = 0, 1` warps!
struct Nvfp4TcSmem192x160_3Stage {
    uint4 sm_w[3][192][2];     // 18,432 B
    uint4 sm_x[3][160][4];     // 30,720 B
    uint2 sm_xsc[3][160];      //  3,840 B
    uint32_t sm_wsc[3][192];   //  2,304 B
    float sm_xgs[160];         //    640 B
    int32_t sm_out_pairs[160]; //    640 B
    int32_t sm_blk_off[129];   //    516 B
    int32_t sm_row_off[129];   //    516 B
}; // Total = 57,608 B (`+ 32 B + 1,024 B sys <= 64 KiB` carveout -> `64 KiB` full L1 preserved!)

template <bool GateUp, bool PackedScales, bool Ternary = false, bool StageMajor = false>
__device__ __forceinline__ void grouped_nvfp4_tc_t160_impl(
    const uint4* __restrict__ weight_data,
    const uint32_t* __restrict__ weight_scales_u32,
    const float* __restrict__ amax,
    const uint4* __restrict__ x_codes_u128,
    const uint2* __restrict__ x_sc_u64,
    const float* __restrict__ x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ output_raw) {
    constexpr int kCols = GateUp ? leansonic::verified::kInk2D1520 : leansonic::verified::kInk2Ff1520;        // 2304 or 1152
    constexpr int kStages64 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;           // 36 or 18
    constexpr int kWRowU128 = GateUp ? leansonic::verified::kInk2Cols32D_1520 : leansonic::verified::kInk2Cols32Ff_1520;           // 72 or 36
    constexpr int kWScRowU32 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;          // 36 or 18
    constexpr int kXRowU128 = GateUp ? leansonic::verified::kInk2Cols16D_1520 : leansonic::verified::kInk2Cols16Ff_1520;     // 144 or 72
    constexpr int kXScRowU64 = GateUp ? leansonic::verified::kInk2Cols64D_1520 : leansonic::verified::kInk2Cols64Ff_1520;          // 36 or 18

    extern __shared__ __align__(16) uint8_t dyn_nvfp4_t160_smem[];
    Nvfp4TcSmem192x160_3Stage* s = reinterpret_cast<Nvfp4TcSmem192x160_3Stage*>(dyn_nvfp4_t160_smem);

    int expert = 0;
    int first = 0;
    int count = 0;
    size_t sorted_base = 0;
    if (!resolve_flat_expert_tile<160>(exp_counts, s->sm_blk_off, s->sm_row_off, expert, first, count, sorted_base)) {
        return;
    }
    if (expert < exp_begin || expert >= exp_end) {
        return;
    }

    const int tid = threadIdx.x; // 0..383 (`12` warps/CTA!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp_id >> 1; // 0..5 (`6` row-warps x `32` rows = `192` weight rows!)
    const int wt = warp_id & 1;  // 0..1 (`2` token-warps x `80` tokens = `160` tokens!)
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sub01 = (t >> 1) * 2;
    const uint32_t prmt_sel = (t & 1) ? 0x7362u : 0x5140u;

    auto map_w_row = [&](int sr) -> int {
        if constexpr (GateUp) {
            const int m_local = ((sr >> 4) << 3) | (sr & 7); // 0..95
            const int is_up = (sr >> 3) & 1;
            return blockIdx.x * 192 + 2 * m_local + is_up;
        } else {
            return blockIdx.x * 192 + sr;
        }
    };

    const int local_exp = expert - exp_begin;
    const size_t exp_base_row = static_cast<size_t>(local_exp) * (GateUp ? 2 * kFf : kD);
    const size_t full_exp_base_row = static_cast<size_t>(expert) * (GateUp ? 2 * kFf : kD);
    const int wr_r = tid >> 1; // 0..191 (`384` threads load `192 x 32B` in `1` single pass!)
    const int wq2 = tid & 1;   // 0..1
    const size_t grow_wr = exp_base_row + map_w_row(wr_r);
    const size_t grow_sc_tid192 = full_exp_base_row + map_w_row(tid < 192 ? tid : 0);
    const float expert_scale = amax[expert] * (1.0f / 2688.0f);

    const int live = min(160, count - first);
    if (tid < 160) {
        const int clamped = min(tid, live - 1);
        const size_t seq_idx = sorted_base + static_cast<size_t>(clamped);
        s->sm_xgs[tid] = (tid < live) ? x_gs[seq_idx] : 0.0f;
        if constexpr (!GateUp) {
            s->sm_out_pairs[tid] = exp_pairs[expert_map_offset(expert, first + clamped)];
        }
    }
    __syncthreads();

    const int xid = tid - 192; // 0..159 for `192 <= tid < 352`
    const size_t seq_tok_xid = sorted_base + static_cast<size_t>(min(max(0, xid), live - 1));
    const bool is_last_tile = !Ternary && (first + 160 >= count);
    const uint64_t evict_pol = Ternary ? 0ull : make_l2_evict_first_policy();

    auto issue_stage = [&](int st, int ks64) {
        stage_nvfp4_weight<Ternary>(
            &s->sm_w[st][wr_r][wq2 ^ ((wr_r >> 2) & 1)],
            weight_data, StageMajor ? gate_stage_offset(grow_wr, ks64 * 2 + wq2) : grow_wr * kWRowU128 + ks64 * 2 + wq2,
            is_last_tile, evict_pol);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lin = p * 384 + tid; // 0..639 (`160` tokens x `4` uint4s)
            if (lin < 640) {
                const int xr = lin >> 2;
                const int xq4 = lin & 3;
                const size_t src_tok_xr = sorted_base + static_cast<size_t>(min(xr, live - 1));
                cp_async16_cg_pred(
                    &s->sm_x[st][xr][xq4 ^ ((xr >> 1) & 3)],
                    x_codes_u128 + src_tok_xr * kXRowU128 + ks64 * 4 + xq4,
                    xr < live);
            }
        }
        if (tid < 192) {
            if constexpr (!PackedScales) {
                cp_async4_ca_pred(&s->sm_wsc[st][tid], weight_scales_u32 + grow_sc_tid192 * kWScRowU32 + ks64, true);
            }
        } else if (tid < 352) {
            cp_async8_ca_pred(&s->sm_xsc[st][xid], x_sc_u64 + seq_tok_xid * kXScRowU64 + ks64, xid < live);
        }
        cp_async_commit_grp();
    };

    float acc[2][10][4] = {};
    auto finite_packed_scale = [&](unsigned index) {
        return sanitize_ue4m3x4(expert_scale_word<true, 6, 64>(weight_scales_u32, index));
    };
    auto shared_scale = [&](int stage, int row) {
        const uint32_t word = s->sm_wsc[stage][row];
        if constexpr (PackedScales) return word;
        return sanitize_ue4m3x4(word);
    };

    issue_stage(0, 0);
    issue_stage(1, 1);
    if constexpr (PackedScales) {
        if (tid < 192) {
            s->sm_wsc[0][tid] = finite_packed_scale(static_cast<unsigned>(grow_sc_tid192 * kWScRowU32 + 0));
        }
    }

    int st = 0;
    int st_ld = 2;
    for (int ks64 = 0; ks64 < kStages64; ++ks64) {
        if (ks64 + 2 < kStages64) {
            issue_stage(st_ld, ks64 + 2);
            st_ld = (st_ld == 2) ? 0 : (st_ld + 1);
            cp_async_wait_grp<2>();
        } else if (ks64 + 1 < kStages64) {
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        uint32_t next_wsc = 0u;
        if constexpr (PackedScales) {
            if ((ks64 + 1 < kStages64) && tid < 192) {
                next_wsc = finite_packed_scale(static_cast<unsigned>(grow_sc_tid192 * kWScRowU32 + (ks64 + 1)));
            }
        }

        if (wt * 80 < live) {
            unsigned wa[2][4];
            unsigned wsfa[2];
            const uint32_t* w0_lo_sw[2];
            const uint32_t* w0_hi_sw[2];
            const uint32_t* w1_lo_sw[2];
            const uint32_t* w1_hi_sw[2];
            uint32_t sfa_r0_sw[2];
            uint32_t sfa_r1_sw[2];

            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                const int r0 = wr * 32 + rm * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t* w0_lo = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r0][0 ^ ((r0 >> 2) & 1)]);
                const uint32_t* w0_hi = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r0][1 ^ ((r0 >> 2) & 1)]);
                const uint32_t* w1_lo = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r1][0 ^ ((r1 >> 2) & 1)]);
                const uint32_t* w1_hi = reinterpret_cast<const uint32_t*>(&s->sm_w[st][r1][1 ^ ((r1 >> 2) & 1)]);
                wa[rm][0] = interleave_nvfp4_sub_sel(w0_lo[sub01], w0_lo[sub01 + 1], prmt_sel);
                wa[rm][1] = interleave_nvfp4_sub_sel(w1_lo[sub01], w1_lo[sub01 + 1], prmt_sel);
                wa[rm][2] = interleave_nvfp4_sub_sel(w0_hi[sub01], w0_hi[sub01 + 1], prmt_sel);
                wa[rm][3] = interleave_nvfp4_sub_sel(w1_hi[sub01], w1_hi[sub01 + 1], prmt_sel);
                wsfa[rm] = shared_scale(st, wr * 32 + rm * 16 + sfa_row);
                w0_lo_sw[rm] = w0_lo;
                w0_hi_sw[rm] = w0_hi;
                w1_lo_sw[rm] = w1_lo;
                w1_hi_sw[rm] = w1_hi;
                sfa_r0_sw[rm] = shared_scale(st, r0);
                sfa_r1_sw[rm] = shared_scale(st, r1);
            }

            #pragma unroll
            for (int nt = 0; nt < 10; ++nt) {
                if (wt * 80 + nt * 8 < live) {
                    const int tok_row = wt * 80 + nt * 8 + g;
                    const int tc0 = wt * 80 + nt * 8 + 2 * t;
                    const int tc1 = tc0 + 1;
                    const uint2 xsc2 = s->sm_xsc[st][tok_row];
                    const uint2 xsc_c0 = s->sm_xsc[st][tc0];
                    const uint2 xsc_c1 = s->sm_xsc[st][tc1];

                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t* x_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tok_row][(2 * u) ^ ((tok_row >> 1) & 3)]);
                        const uint32_t* x_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tok_row][(2 * u + 1) ^ ((tok_row >> 1) & 3)]);
                        const unsigned b0 = x_lo[t];
                        const unsigned b1 = x_hi[t];
                        const unsigned sfb = (u == 0) ? xsc2.x : xsc2.y;
                        const uint32_t sfb_c0 = (u == 0) ? xsc_c0.x : xsc_c0.y;
                        const uint32_t sfb_c1 = (u == 0) ? xsc_c1.x : xsc_c1.y;
                        const uint32_t* xb_c0_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc0][(2 * u) ^ ((tc0 >> 1) & 3)]);
                        const uint32_t* xb_c0_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc0][(2 * u + 1) ^ ((tc0 >> 1) & 3)]);
                        const uint32_t* xb_c1_lo = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc1][(2 * u) ^ ((tc1 >> 1) & 3)]);
                        const uint32_t* xb_c1_hi = reinterpret_cast<const uint32_t*>(&s->sm_x[st][tc1][(2 * u + 1) ^ ((tc1 >> 1) & 3)]);

                        #pragma unroll
                        for (int rm = 0; rm < 2; ++rm) {
                            mma_nvfp4_m16n8k64(
                                acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3],
                                b0, b1, wsfa[rm], sfb,
                                w0_lo_sw[rm], w0_hi_sw[rm], w1_lo_sw[rm], w1_hi_sw[rm],
                                xb_c0_lo, xb_c0_hi, xb_c1_lo, xb_c1_hi,
                                sfa_r0_sw[rm], sfa_r1_sw[rm], sfb_c0, sfb_c1);
                        }
                    }
                }
            }
        }

        const int st_next = (st == 2) ? 0 : (st + 1);
        if constexpr (PackedScales) {
            if ((ks64 + 1 < kStages64) && tid < 192) {
                s->sm_wsc[st_next][tid] = next_wsc;
            }
        }
        __syncthreads();
        st = st_next;
    }

    if (wt * 80 < live) {
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            #pragma unroll
            for (int nt = 0; nt < 10; ++nt) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tok_local = wt * 80 + nt * 8 + 2 * t + c;
                    const float tot_scale = (tok_local < live) ? (expert_scale * s->sm_xgs[tok_local]) : 0.0f;
                    if constexpr (GateUp) {
                        if (tok_local < live) {
                            float* output = static_cast<float*>(output_raw);
                            const size_t dst_seq = sorted_base + static_cast<size_t>(tok_local);
                            const float gv = acc[rm][nt][c] * tot_scale;
                            const float uv = acc[rm][nt][2 + c] * tot_scale;
                            const float situ =
                                4.0f * ptx_tanh(gv * 0.25f) * ptx_sigmoid(gv) * 25.0f * ptx_tanh(uv * 0.04f);
                            const int m = blockIdx.x * 96 + wr * 16 + rm * 8 + g;
                            output[dst_seq * kFf + m] = situ;
                        }
                    } else {
                        const float v0 = acc[rm][nt][c] * tot_scale;
                        const float v1 = acc[rm][nt][2 + c] * tot_scale;
                        const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                        const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                        if (tok_local < live && (g & 1) == 0) {
                            uint32_t* out_f16x2 = static_cast<uint32_t*>(output_raw);
                            const size_t dst_pair = static_cast<size_t>(s->sm_out_pairs[tok_local]);
                            const int r0 = blockIdx.x * 192 + wr * 32 + rm * 16 + g;
                            out_f16x2[(dst_pair * kD + r0) >> 1] = pack_f16x2_rn(v0, v0_odd);
                            out_f16x2[(dst_pair * kD + r0 + 8) >> 1] = pack_f16x2_rn(v1, v1_odd);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_nvfp4_tc_up_situ_t160(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_t160_impl<true, false>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_nvfp4_tc_up_situ_t160_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_t160_impl<true, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_nvfp4_tc_up_stage_t160_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_t160_impl<true, true, false, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_ternary_tc_up_situ_t160_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ sorted_x_codes_u128,
    const uint2* __restrict__ sorted_x_sc_u64,
    const float* __restrict__ sorted_x_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    float* __restrict__ act_out) {
    pdl_wait();
    (void)exp_toks;
    grouped_nvfp4_tc_t160_impl<true, true, true>(
        w13_u128, s13_u32, a13, sorted_x_codes_u128, sorted_x_sc_u64, sorted_x_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, act_out);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_nvfp4_tc_down_t160(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_t160_impl<false, false>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_nvfp4_tc_down_t160_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_t160_impl<false, true>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_moe_ternary_tc_down_t160_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float* __restrict__ a2,
    const uint4* __restrict__ act_codes_u128,
    const uint2* __restrict__ act_sc_u64,
    const float* __restrict__ act_gs,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    int32_t exp_begin,
    int32_t exp_end,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_nvfp4_tc_t160_impl<false, true, true>(
        w2_u128, s2_u32, a2, act_codes_u128, act_sc_u64, act_gs,
        exp_counts, exp_pairs, exp_begin, exp_end, pair_y_f16);
}

// 18.4 Native Block-32 `MXFP8` (`UE8M0 + E4M3`) Activation Quantizer + `64x64` `mxf8f6f4` Grouped MoE
// Grid: `(n_rows, cols / 128)`, Block: `32` (`1` warp = `128` elements = `4` `MXFP8` blocks of 32; `n_rows` in `gridDim.x` supports `>= 65536`!)
extern "C" __global__ void ink2_quant_mxfp8_b(
    const float4* __restrict__ x4_base,       // [n_rows, cols / 4]
    uint4* __restrict__ out_fp8_u128,         // [n_rows, cols / 16]
    uint32_t* __restrict__ out_ue8m0_u32,     // [n_rows, cols / 128]
    int32_t cols) {
    pdl_wait();
    const int row = blockIdx.x;
    const int blk128 = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int sub32 = lane >> 3;     // 0..3
    const int sub_lane = lane & 7;   // 0..7

    const float4 v = x4_base[static_cast<size_t>(row) * (cols >> 2) + blk128 * 32 + lane];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint32_t ue8m0 = 0u;
    float inv_scale = 0.0f;
    if (amax > 0.0f) {
        const uint32_t raw_bits = __float_as_uint(amax);
        if ((raw_bits & 0x7F800000u) == 0x7F800000u) {
            ue8m0 = 0xFEu;
            inv_scale = 0.0f;
        } else {
            const float sc_min = amax * (1.0f / 448.0f);
            const uint32_t sbits = __float_as_uint(sc_min);
            int biased_exp = static_cast<int>((sbits + 0x007FFFFFu) >> 23);
            if (biased_exp < 1) biased_exp = 1;
            if (biased_exp > 247) biased_exp = 247;
            ue8m0 = static_cast<uint32_t>(biased_exp);
            inv_scale = __uint_as_float((254u - ue8m0) << 23);
        }
    }

    uint16_t q_lo = 0u, q_hi = 0u;
    const float sx0 = v.x * inv_scale;
    const float sx1 = v.y * inv_scale;
    const float sx2 = v.z * inv_scale;
    const float sx3 = v.w * inv_scale;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q_lo) : "f"(sx0), "f"(sx1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q_hi) : "f"(sx2), "f"(sx3));
#else
    (void)sx0; (void)sx1; (void)sx2; (void)sx3;
    __trap();
#endif
    const uint32_t q4 = static_cast<uint32_t>(q_lo) | (static_cast<uint32_t>(q_hi) << 16);

    const uint32_t q4_n1 = __shfl_sync(0xFFFFFFFFu, q4, lane + 1);
    const uint32_t q4_n2 = __shfl_sync(0xFFFFFFFFu, q4, lane + 2);
    const uint32_t q4_n3 = __shfl_sync(0xFFFFFFFFu, q4, lane + 3);
    if ((lane & 3) == 0) {
        out_fp8_u128[static_cast<size_t>(row) * (cols >> 4) + blk128 * 8 + (lane >> 2)] =
            make_uint4(q4, q4_n1, q4_n2, q4_n3);
    }

    const uint32_t sc_b0 = __shfl_sync(0xFFFFFFFFu, ue8m0, 0);
    const uint32_t sc_b1 = __shfl_sync(0xFFFFFFFFu, ue8m0, 8);
    const uint32_t sc_b2 = __shfl_sync(0xFFFFFFFFu, ue8m0, 16);
    const uint32_t sc_b3 = __shfl_sync(0xFFFFFFFFu, ue8m0, 24);
    if (lane == 0) {
        (void)sub32; (void)sub_lane;
        out_ue8m0_u32[static_cast<size_t>(row) * (cols >> 7) + blk128] =
            sc_b0 | (sc_b1 << 8) | (sc_b2 << 16) | (sc_b3 << 24);
    }
}

// Double-Buffered `128 tokens x 128 weight rows` `mxf8f6f4` Grouped MXFP8 MoE (`Grid: (18, max_tiles_128)`, `Block: 512`)
// Doubles warp occupancy (`8 -> 16` warps/SM) and halves scattered `input_ids` activation gathers (`36x -> 18x`)!
struct Mxfp8TcSmem128x128 {
    uint4 smem_a[2][128][9];    // 36,864 B (stride = 36 dwords -> 32-bank bijection!)
    uint4 smem_b[2][128][9];    // 36,864 B (stride = 36 dwords -> 32-bank bijection!)
    uint32_t smem_asc[2][128];  //  1,024 B
    uint32_t smem_bsc[2][128];  //  1,024 B
    int32_t smem_in_ids[128];   //    512 B
    int32_t smem_out_pairs[128];//    512 B
    int32_t sm_blk_off[129];    //    516 B
    int32_t sm_row_off[129];    //    516 B
}; // Total = 77,832 B (`<= 99 KiB`, `1` CTA x `16` warps/SM!)

template <bool GateUp, bool PackedScales, bool Indexed = false>
__device__ __forceinline__ void grouped_mxfp8_tc_impl(
    const uint4* __restrict__ w_u128,       // [128, out_rows, cols / 16]
    const uint32_t* __restrict__ w_sc_u32,  // [128, out_rows, cols / 128]
    const uint4* __restrict__ x_u128,       // [n_in, cols / 16]
    const uint32_t* __restrict__ x_sc_u32,  // [n_in, cols / 16]
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ input_ids,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ output_raw) {
    constexpr int kCols = GateUp ? leansonic::verified::kInk2D1520 : leansonic::verified::kInk2Ff1520;  // 2304 or 1152
    constexpr int kU128 = GateUp ? leansonic::verified::kInk2Cols16D_1520 : leansonic::verified::kInk2Cols16Ff_1520;         // 144 or 72
    constexpr int kKTiles = GateUp ? leansonic::verified::kInk2Cols128D_1520 : leansonic::verified::kInk2Cols128Ff_1520;      // 18 or 9

    extern __shared__ __align__(16) uint8_t dyn_mxfp8_smem[];
    Mxfp8TcSmem128x128* s = reinterpret_cast<Mxfp8TcSmem128x128*>(dyn_mxfp8_smem);

    int expert = 0;
    int first = 0;
    int count = 0;
    size_t sorted_base = 0;
    if (!resolve_flat_expert_tile<128>(exp_counts, s->sm_blk_off, s->sm_row_off, expert, first, count, sorted_base)) {
        return;
    }

    const int tid = threadIdx.x; // 0..511 (`16` warps/CTA!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 2;  // 0..3 (32 tokens each = 2 m16 tiles -> 128 tokens!)
    const int wn = warp_id & 3;   // 0..3 (32 weight rows each = 4 n8 tiles -> 128 weight rows!)
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int sfa_row = ((lane & 1) << 3) | g;

    auto map_w_row = [&](int sr) -> int {
        if constexpr (GateUp) {
            const int wn_s = sr >> 5;                  // 0..3
            const int is_up = (sr >> 4) & 1;           // 0..1 (`r=0,1` gate, `r=2,3` up)
            const int m_local = wn_s * 16 + (sr & 15); // 0..63
            return blockIdx.x * 128 + 2 * m_local + is_up;
        } else {
            return blockIdx.x * 128 + sr;
        }
    };

    const size_t exp_base_row = static_cast<size_t>(expert) * (GateUp ? 2 * kFf : kD);
    const int live = min(128, count - first);
    if (tid < 128) {
        const int clamped = min(tid, live - 1);
        const int map_idx = expert_map_offset(expert, first + clamped);
        if constexpr (GateUp) {
            s->smem_in_ids[tid] = input_ids[map_idx];
        } else {
            s->smem_out_pairs[tid] = exp_pairs[map_idx];
            s->smem_in_ids[tid] = static_cast<int32_t>(sorted_base + static_cast<size_t>(clamped));
        }
    }
    __syncthreads();

    uint4 weight_table;
    if constexpr (Indexed) weight_table = w_u128[0];
    const bool is_last_tile = (first + 128 >= count);
    const uint64_t evict_pol = make_l2_evict_first_policy();

    auto issue_stage = [&](int st, int kt) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = p * 512 + tid;
            const int r = i >> 3;
            const int q = i & 7;
            const size_t src_tok = static_cast<size_t>(s->smem_in_ids[r]);
            cp_async16_cg_pred(
                &s->smem_a[st][r][q],
                x_u128 + src_tok * kU128 + kt * 8 + q,
                r < live);
            const size_t grow = exp_base_row + map_w_row(r);
            const size_t weight_index = grow * kU128 + kt * 8 + q;
            if constexpr (Indexed) {
                s->smem_b[st][r][q] = load_indexed_mxfp8(w_u128, weight_table, weight_index);
            } else {
                cp_async16_cg_evict_last_tile(&s->smem_b[st][r][q], w_u128 + weight_index, is_last_tile, evict_pol);
            }
        }
        if (tid < 128) {
            const size_t src_tok = static_cast<size_t>(s->smem_in_ids[tid]);
            cp_async4_ca_pred(&s->smem_asc[st][tid], x_sc_u32 + src_tok * kKTiles + kt, tid < live);
        } else if (tid < 256) {
            if constexpr (!PackedScales) {
                const int wr_i = tid - 128;
                const size_t grow = exp_base_row + map_w_row(wr_i);
                cp_async4_ca(&s->smem_bsc[st][wr_i], w_sc_u32 + grow * kKTiles + kt);
            }
        }
        cp_async_commit_grp();
    };

    auto san_ue8m0x4 = [](uint32_t v) -> uint32_t {
        return v & ~__vcmpeq4(v, 0xFFFFFFFFu);
    };

    float acc[2][4][4] = {};
    issue_stage(0, 0);
    if constexpr (PackedScales) {
        if (tid >= 128 && tid < 256) {
            const int wr_i = tid - 128;
            const size_t grow = exp_base_row + map_w_row(wr_i);
            s->smem_bsc[0][wr_i] = expert_scale_word<true, 3, 112>(
                w_sc_u32,
                static_cast<unsigned>(grow * kKTiles + 0));
        }
    }

    for (int kt = 0; kt < kKTiles; ++kt) {
        if (kt + 1 < kKTiles) {
            issue_stage((kt + 1) & 1, kt + 1);
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        uint32_t next_bsc = 0u;
        if constexpr (PackedScales) {
            if ((kt + 1 < kKTiles) && tid >= 128 && tid < 256) {
                const int wr_i = tid - 128;
                const size_t grow = exp_base_row + map_w_row(wr_i);
                next_bsc = expert_scale_word<true, 3, 112>(
                    w_sc_u32,
                    static_cast<unsigned>(grow * kKTiles + (kt + 1)));
            }
        }

        if (wm * 32 < live) {
            const int st = kt & 1;
            unsigned sfa[2];
            sfa[0] = san_ue8m0x4(s->smem_asc[st][wm * 32 + sfa_row]);
            sfa[1] = san_ue8m0x4(s->smem_asc[st][wm * 32 + 16 + sfa_row]);
            unsigned sfb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                sfb[r] = san_ue8m0x4(s->smem_bsc[st][wn * 32 + r * 8 + g]);
            }

            auto run_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::k + leansonic::verified::kInk2Zero1520;
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (wm * 32 + mt * 16 < live) {
                        const uint32_t* a_r0 = reinterpret_cast<const uint32_t*>(s->smem_a[st][wm * 32 + mt * 16 + g]);
                        const uint32_t* a_r1 = reinterpret_cast<const uint32_t*>(s->smem_a[st][wm * 32 + mt * 16 + 8 + g]);
                        const unsigned af[4] = {
                            a_r0[KS * 8 + tig],
                            a_r1[KS * 8 + tig],
                            a_r0[KS * 8 + 4 + tig],
                            a_r1[KS * 8 + 4 + tig]
                        };
                        const uint32_t asc0 = san_ue8m0x4(s->smem_asc[st][wm * 32 + mt * 16 + g]);
                        const uint32_t asc1 = san_ue8m0x4(s->smem_asc[st][wm * 32 + mt * 16 + 8 + g]);
                        const float sfa0_f = __uint_as_float(((asc0 >> (KS * 8)) & 0xFFu) << 23);
                        const float sfa1_f = __uint_as_float(((asc1 >> (KS * 8)) & 0xFFu) << 23);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint32_t* b_r = reinterpret_cast<const uint32_t*>(s->smem_b[st][wn * 32 + r * 8 + g]);
                            const unsigned b0 = b_r[KS * 8 + tig];
                            const unsigned b1 = b_r[KS * 8 + 4 + tig];
                            const uint32_t* b_c0 = reinterpret_cast<const uint32_t*>(s->smem_b[st][wn * 32 + r * 8 + 2 * tig]);
                            const uint32_t* b_c1 = reinterpret_cast<const uint32_t*>(s->smem_b[st][wn * 32 + r * 8 + 2 * tig + 1]);
                            const uint32_t bsc0 = san_ue8m0x4(s->smem_bsc[st][wn * 32 + r * 8 + 2 * tig]);
                            const uint32_t bsc1 = san_ue8m0x4(s->smem_bsc[st][wn * 32 + r * 8 + 2 * tig + 1]);
                            const float sfb0_f = __uint_as_float(((bsc0 >> (KS * 8)) & 0xFFu) << 23);
                            const float sfb1_f = __uint_as_float(((bsc1 >> (KS * 8)) & 0xFFu) << 23);
                            mma_mxfp8_m16n8k32<KS>(
                                acc[mt][r], af, b0, b1, sfa[mt], sfb[r],
                                a_r0, a_r1, b_c0, b_c1, sfa0_f, sfa1_f, sfb0_f, sfb1_f);
                        }
                    }
                }
            };
            run_ks(KsConst<0>{});
            run_ks(KsConst<1>{});
            run_ks(KsConst<2>{});
            run_ks(KsConst<3>{});
        }
        if constexpr (PackedScales) {
            if ((kt + 1 < kKTiles) && tid >= 128 && tid < 256) {
                s->smem_bsc[(kt + 1) & 1][tid - 128] = next_bsc;
            }
        }
        __syncthreads();
    }

    if (wm * 32 < live) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tok_local = wm * 32 + mt * 16 + h * 8 + g;
                if (tok_local < live) {
                    if constexpr (GateUp) {
                        float* output = static_cast<float*>(output_raw);
                        const size_t dst_seq = sorted_base + static_cast<size_t>(tok_local);
                        #pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int m0 = blockIdx.x * 64 + wn * 16 + rh * 8 + 2 * tig;
                            const float g0 = acc[mt][rh][2 * h];
                            const float g1 = acc[mt][rh][2 * h + 1];
                            const float u0 = acc[mt][2 + rh][2 * h];
                            const float u1 = acc[mt][2 + rh][2 * h + 1];
                            const float s0 = 4.0f * ptx_tanh(g0 * 0.25f) * ptx_sigmoid(g0) * 25.0f * ptx_tanh(u0 * 0.04f);
                            const float s1 = 4.0f * ptx_tanh(g1 * 0.25f) * ptx_sigmoid(g1) * 25.0f * ptx_tanh(u1 * 0.04f);
                            output[dst_seq * kFf + m0] = s0;
                            output[dst_seq * kFf + m0 + 1] = s1;
                        }
                    } else {
                        uint32_t* out_f16x2 = static_cast<uint32_t*>(output_raw);
                        const size_t dst_pair = static_cast<size_t>(s->smem_out_pairs[tok_local]);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int col0 = blockIdx.x * 128 + wn * 32 + r * 8 + 2 * tig;
                            out_f16x2[(dst_pair * kD + col0) >> 1] = pack_f16x2_rn(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_up_situ(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_impl<true, false>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_up_situ_u4(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_impl<true, false, true>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_up_situ_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_impl<true, true>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_up_situ_u4_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_impl<true, true, true>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_down(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_impl<false, false>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_down_u4(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_impl<false, false, true>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_down_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_impl<false, true>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(512, 1) void ink2_moe_mxfp8_tc_down_u4_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_impl<false, true, true>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

// V13 (`#79`): `TileTokens = 160 x 128` Grouped MXFP8 MoE TC (`Block = 256`, `86,664 B <= 99 KiB` SMEM!)
struct Mxfp8TcSmem160x128 {
    uint4 smem_a[2][160][9];     // 46,080 B
    uint4 smem_b[2][128][9];     // 36,864 B
    uint32_t smem_asc[2][160];   //  1,280 B
    uint32_t smem_bsc[2][128];   //  1,024 B
    int32_t smem_in_ids[160];    //    640 B
    int32_t smem_out_pairs[160]; //    640 B
    int32_t sm_blk_off[129];     //    516 B
    int32_t sm_row_off[129];     //    516 B
}; // Total = 87,560 B (`<= 99 KiB`, `1` CTA/SM!)

template <bool GateUp, bool PackedScales, bool Indexed = false>
__device__ __forceinline__ void grouped_mxfp8_tc_t160_impl(
    const uint4* __restrict__ w_u128,
    const uint32_t* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ input_ids,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ output_raw) {
    constexpr int kCols = GateUp ? leansonic::verified::kInk2D1520 : leansonic::verified::kInk2Ff1520;  // 2304 or 1152
    constexpr int kU128 = GateUp ? leansonic::verified::kInk2Cols16D_1520 : leansonic::verified::kInk2Cols16Ff_1520;         // 144 or 72
    constexpr int kKTiles = GateUp ? leansonic::verified::kInk2Cols128D_1520 : leansonic::verified::kInk2Cols128Ff_1520;      // 18 or 9

    extern __shared__ __align__(16) uint8_t dyn_mxfp8_t160_smem[];
    Mxfp8TcSmem160x128* s = reinterpret_cast<Mxfp8TcSmem160x128*>(dyn_mxfp8_t160_smem);

    int expert = 0;
    int first = 0;
    int count = 0;
    size_t sorted_base = 0;
    if (!resolve_flat_expert_tile<160>(exp_counts, s->sm_blk_off, s->sm_row_off, expert, first, count, sorted_base)) {
        return;
    }

    const int tid = threadIdx.x; // 0..255 (`8` warps/CTA!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 2;  // 0..1 (`2` warps x `80` tokens = `160` tokens!)
    const int wn = warp_id & 3;   // 0..3 (`4` warps x `32` weight rows = `128` weight rows!)
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int sfa_row = ((lane & 1) << 3) | g;

    auto map_w_row = [&](int sr) -> int {
        if constexpr (GateUp) {
            const int wn_s = sr >> 5;                  // 0..3
            const int is_up = (sr >> 4) & 1;           // 0..1
            const int m_local = wn_s * 16 + (sr & 15); // 0..63
            return blockIdx.x * 128 + 2 * m_local + is_up;
        } else {
            return blockIdx.x * 128 + sr;
        }
    };

    const size_t exp_base_row = static_cast<size_t>(expert) * (GateUp ? 2 * kFf : kD);
    const int live = min(160, count - first);
    if (tid < 160) {
        const int clamped = min(tid, live - 1);
        const int map_idx = expert_map_offset(expert, first + clamped);
        if constexpr (GateUp) {
            s->smem_in_ids[tid] = input_ids[map_idx];
        } else {
            s->smem_out_pairs[tid] = exp_pairs[map_idx];
            s->smem_in_ids[tid] = static_cast<int32_t>(sorted_base + static_cast<size_t>(clamped));
        }
    }
    __syncthreads();

    uint4 weight_table;
    if constexpr (Indexed) weight_table = w_u128[0];
    const bool is_last_tile = (first + 160 >= count);
    const uint64_t evict_pol = make_l2_evict_first_policy();

    auto issue_stage = [&](int st, int kt) {
        #pragma unroll
        for (int p = 0; p < 5; ++p) {
            const int i = p * 256 + tid; // 0..1279 -> `160 x 8` uint4s
            const int r = i >> 3;
            const int q = i & 7;
            const size_t src_tok = static_cast<size_t>(s->smem_in_ids[r]);
            cp_async16_cg_pred(
                &s->smem_a[st][r][q],
                x_u128 + src_tok * kU128 + kt * 8 + q,
                r < live);
            if (p < 4) {
                const size_t grow = exp_base_row + map_w_row(r);
                const size_t weight_index = grow * kU128 + kt * 8 + q;
                if constexpr (Indexed) {
                    s->smem_b[st][r][q] = load_indexed_mxfp8(w_u128, weight_table, weight_index);
                } else {
                    cp_async16_cg_evict_last_tile(&s->smem_b[st][r][q], w_u128 + weight_index, is_last_tile, evict_pol);
                }
            }
        }
        if (tid < 160) {
            const size_t src_tok = static_cast<size_t>(s->smem_in_ids[tid]);
            cp_async4_ca_pred(&s->smem_asc[st][tid], x_sc_u32 + src_tok * kKTiles + kt, tid < live);
        }
        if constexpr (!PackedScales) {
            if (tid >= 128) {
                const int wr_i = tid - 128;
                const size_t grow = exp_base_row + map_w_row(wr_i);
                cp_async4_ca(&s->smem_bsc[st][wr_i], w_sc_u32 + grow * kKTiles + kt);
            }
        }
        cp_async_commit_grp();
    };

    auto san_ue8m0x4 = [](uint32_t v) -> uint32_t {
        return v & ~__vcmpeq4(v, 0xFFFFFFFFu);
    };

    float acc[5][4][4] = {};
    issue_stage(0, 0);
    if constexpr (PackedScales) {
        if (tid >= 128) {
            const int wr_i = tid - 128;
            const size_t grow = exp_base_row + map_w_row(wr_i);
            s->smem_bsc[0][wr_i] = expert_scale_word<true, 3, 112>(
                w_sc_u32,
                static_cast<unsigned>(grow * kKTiles + 0));
        }
    }

    for (int kt = 0; kt < kKTiles; ++kt) {
        if (kt + 1 < kKTiles) {
            issue_stage((kt + 1) & 1, kt + 1);
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        uint32_t next_bsc = 0u;
        if constexpr (PackedScales) {
            if ((kt + 1 < kKTiles) && tid >= 128) {
                const int wr_i = tid - 128;
                const size_t grow = exp_base_row + map_w_row(wr_i);
                next_bsc = expert_scale_word<true, 3, 112>(
                    w_sc_u32,
                    static_cast<unsigned>(grow * kKTiles + (kt + 1)));
            }
        }

        if (wm * 80 < live) {
            const int st = kt & 1;
            unsigned sfa[5];
            #pragma unroll
            for (int mt = 0; mt < 5; ++mt) {
                sfa[mt] = san_ue8m0x4(s->smem_asc[st][wm * 80 + mt * 16 + sfa_row]);
            }
            unsigned sfb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                sfb[r] = san_ue8m0x4(s->smem_bsc[st][wn * 32 + r * 8 + g]);
            }

            auto run_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::k + leansonic::verified::kInk2Zero1520;
                #pragma unroll
                for (int mt = 0; mt < 5; ++mt) {
                    if (wm * 80 + mt * 16 < live) {
                        const uint32_t* a_r0 = reinterpret_cast<const uint32_t*>(s->smem_a[st][wm * 80 + mt * 16 + g]);
                        const uint32_t* a_r1 = reinterpret_cast<const uint32_t*>(s->smem_a[st][wm * 80 + mt * 16 + 8 + g]);
                        const unsigned af[4] = {
                            a_r0[KS * 8 + tig],
                            a_r1[KS * 8 + tig],
                            a_r0[KS * 8 + 4 + tig],
                            a_r1[KS * 8 + 4 + tig]
                        };
                        const uint32_t asc0 = san_ue8m0x4(s->smem_asc[st][wm * 80 + mt * 16 + g]);
                        const uint32_t asc1 = san_ue8m0x4(s->smem_asc[st][wm * 80 + mt * 16 + 8 + g]);
                        const float sfa0_f = __uint_as_float(((asc0 >> (KS * 8)) & 0xFFu) << 23);
                        const float sfa1_f = __uint_as_float(((asc1 >> (KS * 8)) & 0xFFu) << 23);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint32_t* b_r = reinterpret_cast<const uint32_t*>(s->smem_b[st][wn * 32 + r * 8 + g]);
                            const unsigned b0 = b_r[KS * 8 + tig];
                            const unsigned b1 = b_r[KS * 8 + 4 + tig];
                            const uint32_t* b_c0 = reinterpret_cast<const uint32_t*>(s->smem_b[st][wn * 32 + r * 8 + 2 * tig]);
                            const uint32_t* b_c1 = reinterpret_cast<const uint32_t*>(s->smem_b[st][wn * 32 + r * 8 + 2 * tig + 1]);
                            const uint32_t bsc0 = san_ue8m0x4(s->smem_bsc[st][wn * 32 + r * 8 + 2 * tig]);
                            const uint32_t bsc1 = san_ue8m0x4(s->smem_bsc[st][wn * 32 + r * 8 + 2 * tig + 1]);
                            const float sfb0_f = __uint_as_float(((bsc0 >> (KS * 8)) & 0xFFu) << 23);
                            const float sfb1_f = __uint_as_float(((bsc1 >> (KS * 8)) & 0xFFu) << 23);
                            mma_mxfp8_m16n8k32<KS>(
                                acc[mt][r], af, b0, b1, sfa[mt], sfb[r],
                                a_r0, a_r1, b_c0, b_c1, sfa0_f, sfa1_f, sfb0_f, sfb1_f);
                        }
                    }
                }
            };
            run_ks(KsConst<0>{});
            run_ks(KsConst<1>{});
            run_ks(KsConst<2>{});
            run_ks(KsConst<3>{});
        }
        if constexpr (PackedScales) {
            if ((kt + 1 < kKTiles) && tid >= 128) {
                s->smem_bsc[(kt + 1) & 1][tid - 128] = next_bsc;
            }
        }
        __syncthreads();
    }

    if (wm * 80 < live) {
        #pragma unroll
        for (int mt = 0; mt < 5; ++mt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tok_local = wm * 80 + mt * 16 + h * 8 + g;
                if (tok_local < live) {
                    if constexpr (GateUp) {
                        float* output = static_cast<float*>(output_raw);
                        const size_t dst_seq = sorted_base + static_cast<size_t>(tok_local);
                        #pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int m0 = blockIdx.x * 64 + wn * 16 + rh * 8 + 2 * tig;
                            const float g0 = acc[mt][rh][2 * h];
                            const float g1 = acc[mt][rh][2 * h + 1];
                            const float u0 = acc[mt][2 + rh][2 * h];
                            const float u1 = acc[mt][2 + rh][2 * h + 1];
                            const float s0 = 4.0f * ptx_tanh(g0 * 0.25f) * ptx_sigmoid(g0) * 25.0f * ptx_tanh(u0 * 0.04f);
                            const float s1 = 4.0f * ptx_tanh(g1 * 0.25f) * ptx_sigmoid(g1) * 25.0f * ptx_tanh(u1 * 0.04f);
                            output[dst_seq * kFf + m0] = s0;
                            output[dst_seq * kFf + m0 + 1] = s1;
                        }
                    } else {
                        uint32_t* out_f16x2 = static_cast<uint32_t*>(output_raw);
                        const size_t dst_pair = static_cast<size_t>(s->smem_out_pairs[tok_local]);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int col0 = blockIdx.x * 128 + wn * 32 + r * 8 + 2 * tig;
                            out_f16x2[(dst_pair * kD + col0) >> 1] = pack_f16x2_rn(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_up_situ_t160(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<true, false>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_up_situ_t160_u4(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<true, false, true>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_up_situ_t160_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<true, true>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_up_situ_t160_u4_packed_scales(
    const uint4* __restrict__ w13_u128,
    const uint32_t* __restrict__ s13_u32,
    const uint4* __restrict__ x_u128,
    const uint32_t* __restrict__ x_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    float* __restrict__ act_out) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<true, true, true>(w13_u128, s13_u32, x_u128, x_sc_u32, exp_counts, exp_toks, exp_pairs, act_out);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_down_t160(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<false, false>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_down_t160_u4(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<false, false, true>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_down_t160_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<false, true>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

extern "C" __global__ __launch_bounds__(256, 1) void ink2_moe_mxfp8_tc_down_t160_u4_packed_scales(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const uint4* __restrict__ act_u128,
    const uint32_t* __restrict__ act_sc_u32,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs,
    void* __restrict__ pair_y_f16) {
    pdl_wait();
    grouped_mxfp8_tc_t160_impl<false, true, true>(w2_u128, s2_u32, act_u128, act_sc_u32, exp_counts, exp_pairs, exp_pairs, pair_y_f16);
}

// 18.5 GQA `3:1` + `64`-Query Shared-KV (`192` Query-Heads/KV Load!) FP16/INT8 Tensor Core FlashAttention + `Q8_64` Epilogue
// Grid: `(8, ceil(B / 64))`, Block: `384` (`1` CTA x `12` warps/SM via `__launch_bounds__(384, 1)`, `58,240` B SMEM -> `64 KiB` L1 + `2x` KV reuse!)
struct alignas(16) FlashKvStageF16 {
    uint16_t k[32][136]; // 8,704 B (272 B/row -> 16B aligned & bank-conflict-free!)
    uint16_t v[32][136]; // 8,704 B
};

template <bool kInt8>
struct FlashKvBuffer;
template <>
struct alignas(16) FlashKvBuffer<false> {
    FlashKvStageF16 st[2]; // 34,816 B
};
template <>
struct alignas(16) FlashKvBuffer<true> {
    uint32_t i8[2][64][32]; // 16,384 B (`[0..31]` = K `int8x4`, `[32..63]` = V `int8x4`)
    float sc[2][64];        //    512 B (`[0..31]` = K scales, `[32..63]` = V scales)
    FlashKvStageF16 f16;    // 17,408 B (single unpacked stage -> ZERO aliasing & 1 fewer CTA barrier/tile!)
}; // Total = 34,304 B (< 34,816 B!)

struct alignas(16) FlashAttn64Meta {
    const float* qrgs_base;
    const uint32_t* rel_proj_bf16;
    const uint16_t* k_cache;
    const uint16_t* v_cache;
    const float* k_scale;
    const float* v_scale;
    uint32_t* out_q8;
    float* out_sc;
    uint32_t* out_part_o;
    float2* out_part_ml;
    int32_t qrgs_stride;
    int32_t kv_cap;
    int32_t is_global;
    int32_t B;
    int32_t base_pos;
    int32_t k_first;
    int32_t k_end;
    int32_t pad;
}; // 112 B

template <bool kInt8>
struct alignas(16) FlashAttnSmem64 {
    FlashKvBuffer<kInt8> kv;           // 34,816 B (`FP16`) or 34,304 B (`INT8`)
    uint4 rf[384];                     //  6,144 B (`R` staged in SMEM -> frees 4 regs across KV loop, 0 spills!)
    union {
        struct {
            alignas(16) uint16_t band[96][24]; //  4,608 B (`64` queries + `32` keys = `95` relative offsets!)
            float gx[12][8][49];               // 18,816 B (`__syncwarp()` only across all 12 warps!)
        } near;                                // 23,424 B
        struct {
            alignas(16) uint16_t k_far2[32][136]; //  8,704 B (`K` 3rd stage on `!has_rel` far tiles)
            uint4 qf_hi[2][384];                  // 12,288 B (`kk = 6..7` `Q` slices staged on far tiles -> `-8` regs!)
        } far;                                    // 20,992 B <= 23,424 B (`StageDisjoint` with `near`)
    } u;
    FlashAttn64Meta meta;              //    112 B (all pointers & loop bounds in SMEM -> `0` spills!)
}; // Total = 64,496 B (`FP16`) / 63,984 B (`INT8`) + 1,024 B sys <= 65,536 B (`64.0 KiB` -> full `64 KiB` L1!)

static_assert(sizeof(FlashAttnSmem64<false>) == 64496, "FlashAttnSmem64<false> size mismatch");
static_assert(sizeof(FlashAttnSmem64<true>) == 63984, "FlashAttnSmem64<true> size mismatch");

template <bool kInt8, bool kSplit = false>
__device__ __forceinline__ void flash_attn_tc_q8_b_impl(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 1024] (or `int8_t[kv_cap, 1024]` if `kInt8`)
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 1024] (or `int8_t[kv_cap, 1024]` if `kInt8`)
    const float* __restrict__ k_scale,          // [kv_cap, 8] if `kInt8`
    const float* __restrict__ v_scale,          // [kv_cap, 8] if `kInt8`
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    int32_t B,
    uint32_t* __restrict__ out_q8_u32,          // [B, 768] (when `!kSplit`)
    float* __restrict__ out_sc64,               // [B, 48]  (when `!kSplit`)
    uint32_t* __restrict__ out_part_o_f16x2 = nullptr, // [G_b, B, 24, 64] (when `kSplit`)
    float2* __restrict__ out_part_ml = nullptr) { // [G_b, B, 24]     (when `kSplit`)
    extern __shared__ __align__(16) uint8_t dyn_flash_smem[];
    FlashAttnSmem64<kInt8>* f_sm = reinterpret_cast<FlashAttnSmem64<kInt8>*>(dyn_flash_smem);
    auto& sm_kv = f_sm->kv;
    auto& sm_band = f_sm->u.near.band;
    auto& sm_gx = f_sm->u.near.gx;

    const int kvh = blockIdx.x; // 0..7
    const int q_cta = static_cast<int>(gridDim.y - 1u - blockIdx.y) * 64;
    if (q_cta >= B) return;
    const int q_live = min(64, B - q_cta);

    const int tid = threadIdx.x; // 0..383
    const int w = tid >> 5;      // 0..11
    const int lane = tid & 31;
    const int gqa = w >> 2;      // 0..2
    const int wq = w & 3;        // 0..3 (`4 x 16 = 64` queries sharing 1 KV stage!)
    const int h = kvh * 3 + gqa; // 0..23
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    const int base_pos = *pos_ptr;
    const int qr0 = wq * 16 + g;
    const int qr1 = qr0 + 8;
    const bool vq0 = qr0 < q_live;
    const bool vq1 = qr1 < q_live;
    const int pos_q0 = base_pos + q_cta + qr0;
    const int pos_q1 = base_pos + q_cta + qr1;
    (void)pos_q0;
    (void)pos_q1;

    constexpr bool kFar = (!kInt8 && kSplit) && (leansonic::verified::kInk2One1520 != 0);
    // Load `Q` (`16 x 128`) and `R` (`16 x 16`): stage `kk = 6..7` in `u.far.qf_hi` for `kFar` so far loop saves `8` regs!
    uint32_t qf[8][4];
    {
        const float* qa_ptr = qrgs_base + static_cast<size_t>(q_cta + (vq0 ? qr0 : 0)) * qrgs_stride + h * kHd;
        const float* qb_ptr = qrgs_base + static_cast<size_t>(q_cta + (vq1 ? qr1 : 0)) * qrgs_stride + h * kHd;
        #pragma unroll
        for (int kk = 0; kk < (kFar ? 6 : 8); ++kk) {
            const int c0 = kk * 16 + 2 * t;
            const int c1 = c0 + 8;
            qf[kk][0] = vq0 ? pack_f16x2_rn(qa_ptr[c0], qa_ptr[c0 + 1]) : 0u;
            qf[kk][1] = vq1 ? pack_f16x2_rn(qb_ptr[c0], qb_ptr[c0 + 1]) : 0u;
            qf[kk][2] = vq0 ? pack_f16x2_rn(qa_ptr[c1], qa_ptr[c1 + 1]) : 0u;
            qf[kk][3] = vq1 ? pack_f16x2_rn(qb_ptr[c1], qb_ptr[c1 + 1]) : 0u;
        }
        if constexpr (kFar) {
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int kk = 6 + hi;
                const int c0 = kk * 16 + 2 * t;
                const int c1 = c0 + 8;
                f_sm->u.far.qf_hi[hi][tid] = make_uint4(
                    vq0 ? pack_f16x2_rn(qa_ptr[c0], qa_ptr[c0 + 1]) : 0u,
                    vq1 ? pack_f16x2_rn(qb_ptr[c0], qb_ptr[c0 + 1]) : 0u,
                    vq0 ? pack_f16x2_rn(qa_ptr[c1], qa_ptr[c1 + 1]) : 0u,
                    vq1 ? pack_f16x2_rn(qb_ptr[c1], qb_ptr[c1 + 1]) : 0u);
            }
        }
    }
    {
        const float* ra_ptr = qrgs_base + static_cast<size_t>(q_cta + (vq0 ? qr0 : 0)) * qrgs_stride + 3072 + h * kRel + 2 * t;
        const float* rb_ptr = qrgs_base + static_cast<size_t>(q_cta + (vq1 ? qr1 : 0)) * qrgs_stride + 3072 + h * kRel + 2 * t;
        f_sm->rf[tid] = make_uint4(
            vq0 ? pack_f16x2_rn(ra_ptr[0], ra_ptr[1]) : 0u,
            vq1 ? pack_f16x2_rn(rb_ptr[0], rb_ptr[1]) : 0u,
            vq0 ? pack_f16x2_rn(ra_ptr[8], ra_ptr[9]) : 0u,
            vq1 ? pack_f16x2_rn(rb_ptr[8], rb_ptr[9]) : 0u);
    }

    const int pos_q_min = base_pos + q_cta;
    const int pos_q_max = base_pos + q_cta + q_live - 1;
    int k_first = is_global ? 0 : max(0, pos_q_min + 1 - kExtent);
    int k_end = pos_q_max + 1;
    if constexpr (kSplit) {
        const int split_idx = static_cast<int>(blockIdx.z);
        const int n_splits = static_cast<int>(gridDim.z);
        const int n_tiles32 = (pos_q_max + 1 + 31) >> 5;
        const int t0 = (n_tiles32 * split_idx) / n_splits;
        const int t1 = (n_tiles32 * (split_idx + 1)) / n_splits;
        k_first = t0 * 32;
        k_end = min(pos_q_max + 1, t1 * 32);
    }
    if constexpr (kFar) {
        if (tid == 0) {
            f_sm->meta.qrgs_base = qrgs_base;
            f_sm->meta.rel_proj_bf16 = rel_proj_bf16;
            f_sm->meta.k_cache = k_cache_fp16;
            f_sm->meta.v_cache = v_cache_fp16;
            f_sm->meta.k_scale = k_scale;
            f_sm->meta.v_scale = v_scale;
            f_sm->meta.out_q8 = out_q8_u32;
            f_sm->meta.out_sc = out_sc64;
            f_sm->meta.out_part_o = out_part_o_f16x2;
            f_sm->meta.out_part_ml = out_part_ml;
            f_sm->meta.qrgs_stride = qrgs_stride;
            f_sm->meta.kv_cap = kv_cap;
            f_sm->meta.is_global = is_global;
            f_sm->meta.B = B;
            f_sm->meta.base_pos = base_pos;
            f_sm->meta.k_first = k_first;
            f_sm->meta.k_end = k_end;
        }
    }
    const bool include_sink = !kSplit || (blockIdx.z == 0u);
    float m0 = (include_sink && vq0) ? qrgs_base[static_cast<size_t>(q_cta + qr0) * qrgs_stride + 6528 + h] : (kSplit ? -1e30f : 0.0f);
    float m1 = (include_sink && vq1) ? qrgs_base[static_cast<size_t>(q_cta + qr1) * qrgs_stride + 6528 + h] : (kSplit ? -1e30f : 0.0f);
    float l0 = (include_sink && (!kSplit || vq0) && t == 0) ? 1.0f : 0.0f;
    float l1 = (include_sink && (!kSplit || vq1) && t == 0) ? 1.0f : 0.0f;
    float o_acc[16][4] = {};
    const float attn_scale = 0.08838834764831845f;

    auto issue_kv_tile = [&](int st, int k0) {
        const int ig_m = !kFar ? is_global : f_sm->meta.is_global;
        const int cap_m = !kFar ? kv_cap : f_sm->meta.kv_cap;
        const int kf_m = !kFar ? k_first : f_sm->meta.k_first;
        const int ke_m = !kFar ? k_end : f_sm->meta.k_end;
        const uint16_t* kc_m = !kFar ? k_cache_fp16 : f_sm->meta.k_cache;
        const uint16_t* vc_m = !kFar ? v_cache_fp16 : f_sm->meta.v_cache;
        const int ring_base = ig_m ? k0 : ((k0 >= 0) ? (k0 % cap_m) : 0);
        auto ring_row = [&](int kc) -> int {
            int sr = ring_base + kc;
            if (!ig_m && sr >= cap_m) sr -= cap_m;
            return sr;
        };
        if constexpr (!kInt8) {
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int idx = p * 384 + tid;
                if (idx < 1024) {
                    const bool is_v = idx >= 512;
                    const int rem = is_v ? (idx - 512) : idx;
                    const int kc = rem >> 4;        // 0..31
                    const int c8 = (rem & 15) * 8;  // 0, 8, ..., 120 halves
                    const int pos_k = k0 + kc;
                    const bool ok = (pos_k >= kf_m) && (pos_k < ke_m);
                    const int slot_row = ok ? ring_row(kc) : 0;
                    const uint16_t* src = (is_v ? vc_m : kc_m)
                        + static_cast<size_t>(slot_row) * 1024u + kvh * 128 + c8;
                    uint16_t* dst = is_v ? &sm_kv.st[st].v[kc][c8] : &sm_kv.st[st].k[kc][c8];
                    cp_async16_cg_pred(dst, src, ok);
                }
            }
        } else {
            const int8_t* k_i8 = reinterpret_cast<const int8_t*>(kc_m);
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(vc_m);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 384 + tid;
                if (idx < 512) {
                    const bool is_v = idx >= 256;
                    const int rem = is_v ? (idx - 256) : idx;
                    const int kc = rem >> 3;         // 0..31
                    const int c16 = (rem & 7) * 16;  // 0, 16, ..., 112 int8 bytes
                    const int pos_k = k0 + kc;
                    const bool ok = (pos_k >= kf_m) && (pos_k < ke_m);
                    const int slot_row = ok ? ring_row(kc) : 0;
                    const int8_t* src = (is_v ? v_i8 : k_i8)
                        + static_cast<size_t>(slot_row) * 1024u + kvh * 128 + c16;
                    uint32_t* dst = &sm_kv.i8[st][(is_v ? 32 : 0) + kc][(rem & 7) * 4];
                    cp_async16_cg_pred(dst, src, ok);
                }
            }
            if (tid < 64) {
                const bool is_v = tid >= 32;
                const int kc = tid & 31;
                const int pos_k = k0 + kc;
                const bool ok = (pos_k >= kf_m) && (pos_k < ke_m);
                const int slot_row = ok ? ring_row(kc) : 0;
                const float* sc_src = (is_v ? v_scale : k_scale) + static_cast<size_t>(slot_row) * 8u + kvh;
                cp_async4_ca_pred(&sm_kv.sc[st][tid], sc_src, ok);
            }
        }
        cp_async_commit_grp();
    };

    __syncthreads();
    int k_near_start = !kFar ? k_first : f_sm->meta.k_first;
    int st_idx = 0;

    if constexpr (kFar) {
        const int kf_m = f_sm->meta.k_first;
        const int ke_m = f_sm->meta.k_end;
        const int far_cap = (f_sm->meta.is_global && pos_q_min >= kExtent) ? ((pos_q_min - kExtent) & ~31) : 0;
        const int k_far_end = max(kf_m, min(ke_m & ~31, far_cap));
        const int n_far = (k_far_end - kf_m) >> 5;
        if (n_far >= 2) {
            auto k_stage_ptr = [&](int ks) -> uint16_t(*)[136] {
                return (ks == 2) ? f_sm->u.far.k_far2 : sm_kv.st[ks].k;
            };
            auto issue_k_only = [&](int ks, int k0) {
                const uint16_t* kc_m = f_sm->meta.k_cache;
                uint16_t (*dst)[136] = k_stage_ptr(ks);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = p * 384 + tid;
                    if (idx < 512) {
                        const int kc = idx >> 4;
                        const int c8 = (idx & 15) * 8;
                        const uint16_t* src = kc_m + static_cast<size_t>(k0 + kc) * 1024u + kvh * 128 + c8;
                        cp_async16_cg(&dst[kc][c8], src);
                    }
                }
            };
            auto issue_v_only = [&](int vs, int k0_v) {
                const uint16_t* vc_m = f_sm->meta.v_cache;
                uint16_t (*dst)[136] = sm_kv.st[vs].v;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = p * 384 + tid;
                    if (idx < 512) {
                        const int kc = idx >> 4;
                        const int c8 = (idx & 15) * 8;
                        const uint16_t* src = vc_m + static_cast<size_t>(k0_v + kc) * 1024u + kvh * 128 + c8;
                        cp_async16_cg(&dst[kc][c8], src);
                    }
                }
                cp_async_commit_grp();
            };
            auto issue_kv_pair_far = [&](int ks, int vs, int k0_k, int k0_v) {
                const uint16_t* kc_m = f_sm->meta.k_cache;
                const uint16_t* vc_m = f_sm->meta.v_cache;
                uint16_t (*k_dst)[136] = k_stage_ptr(ks);
                uint16_t (*v_dst)[136] = sm_kv.st[vs].v;
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int idx = p * 384 + tid;
                    if (idx < 1024) {
                        const bool is_v = idx >= 512;
                        const int rem = is_v ? (idx - 512) : idx;
                        const int kc = rem >> 4;
                        const int c8 = (rem & 15) * 8;
                        const uint16_t* src = (is_v ? vc_m : kc_m)
                            + static_cast<size_t>((is_v ? k0_v : k0_k) + kc) * 1024u + kvh * 128 + c8;
                        uint16_t* dst = is_v ? &v_dst[kc][c8] : &k_dst[kc][c8];
                        cp_async16_cg(dst, src);
                    }
                }
                cp_async_commit_grp();
            };

            issue_k_only(0, kf_m);
            cp_async_commit_grp();
            issue_kv_pair_far(1, 0, kf_m + 32, kf_m);
            cp_async_wait_grp<1>();
            __syncthreads();

            float s[4][4] = {};
            #pragma unroll
            for (int kk = 0; kk < 6; ++kk) {
                #pragma unroll
                for (int n = 0; n < 4; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_b16(
                        b0, b1, b2, b3,
                        &sm_kv.st[0].k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                    mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                }
            }
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const uint4 qft = f_sm->u.far.qf_hi[hi][tid];
                const int kk = 6 + hi;
                #pragma unroll
                for (int n = 0; n < 4; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_b16(
                        b0, b1, b2, b3,
                        &sm_kv.st[0].k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qft.x, qft.y, qft.z, qft.w, b0, b1);
                    mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qft.x, qft.y, qft.z, qft.w, b2, b3);
                }
            }

            if (n_far > 2) {
                issue_kv_pair_far(2, 1, kf_m + 64, kf_m + 32);
            } else {
                issue_v_only(1, kf_m + 32);
            }
            cp_async_wait_grp<1>();
            __syncthreads();

            int k_cur = 0;
            int k_next = 1;
            int k_pf2 = 2;
            #pragma unroll 1
            for (int ft = 0; ft < n_far - 1; ++ft) {
                const int v_cur = ft & 1;
                uint16_t (*next_k)[136] = k_stage_ptr(k_next);
                uint16_t (*cur_v)[136] = sm_kv.st[v_cur].v;

                float tmax0 = m0;
                float tmax1 = m1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        s[n][c] *= attn_scale;
                        s[n][2 + c] *= attn_scale;
                        if (vq0) tmax0 = fmaxf(tmax0, s[n][c]);
                        if (vq1) tmax1 = fmaxf(tmax1, s[n][2 + c]);
                    }
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

                if (tmax0 > m0) {
                    const float alpha0 = ptx_exp(m0 - tmax0);
                    l0 *= alpha0;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][0] *= alpha0;
                        o_acc[nd][1] *= alpha0;
                    }
                    m0 = tmax0;
                }
                if (tmax1 > m1) {
                    const float alpha1 = ptx_exp(m1 - tmax1);
                    l1 *= alpha1;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][2] *= alpha1;
                        o_acc[nd][3] *= alpha1;
                    }
                    m1 = tmax1;
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int n0 = 2 * j;
                    const int n1 = n0 + 1;
                    const float p00 = vq0 ? ptx_exp(s[n0][0] - m0) : 0.0f;
                    const float p01 = vq0 ? ptx_exp(s[n0][1] - m0) : 0.0f;
                    const float p02 = vq1 ? ptx_exp(s[n0][2] - m1) : 0.0f;
                    const float p03 = vq1 ? ptx_exp(s[n0][3] - m1) : 0.0f;
                    l0 += p00 + p01;
                    l1 += p02 + p03;
                    const unsigned pf0 = pack_f16x2_rn(p00, p01);
                    const unsigned pf1 = pack_f16x2_rn(p02, p03);

                    const float p10 = vq0 ? ptx_exp(s[n1][0] - m0) : 0.0f;
                    const float p11 = vq0 ? ptx_exp(s[n1][1] - m0) : 0.0f;
                    const float p12 = vq1 ? ptx_exp(s[n1][2] - m1) : 0.0f;
                    const float p13 = vq1 ? ptx_exp(s[n1][3] - m1) : 0.0f;
                    l0 += p10 + p11;
                    l1 += p12 + p13;
                    const unsigned pf2 = pack_f16x2_rn(p10, p11);
                    const unsigned pf3 = pack_f16x2_rn(p12, p13);

                    // `s[n0..n1]` (`8` regs) is dead: reuse immediately for next tile half `S_{ft+1, j}`!
                    s[n0][0] = 0.0f; s[n0][1] = 0.0f; s[n0][2] = 0.0f; s[n0][3] = 0.0f;
                    s[n1][0] = 0.0f; s[n1][1] = 0.0f; s[n1][2] = 0.0f; s[n1][3] = 0.0f;
                    #pragma unroll
                    for (int kk = 0; kk < 6; ++kk) {
                        unsigned kb0, kb1, kb2, kb3;
                        ldsm_x4_b16(
                            kb0, kb1, kb2, kb3,
                            &next_k[n0 * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma_f16_m16n8k16(s[n0][0], s[n0][1], s[n0][2], s[n0][3], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], kb0, kb1);
                        mma_f16_m16n8k16(s[n1][0], s[n1][1], s[n1][2], s[n1][3], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], kb2, kb3);
                    }
                    #pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const uint4 qft = f_sm->u.far.qf_hi[hi][tid];
                        const int kk = 6 + hi;
                        unsigned kb0, kb1, kb2, kb3;
                        ldsm_x4_b16(
                            kb0, kb1, kb2, kb3,
                            &next_k[n0 * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma_f16_m16n8k16(s[n0][0], s[n0][1], s[n0][2], s[n0][3], qft.x, qft.y, qft.z, qft.w, kb0, kb1);
                        mma_f16_m16n8k16(s[n1][0], s[n1][1], s[n1][2], s[n1][3], qft.x, qft.y, qft.z, qft.w, kb2, kb3);
                    }

                    #pragma unroll
                    for (int nd = 0; nd < 16; nd += 2) {
                        unsigned vb0, vb1, vb2, vb3;
                        ldsm_x4_trans_b16(
                            vb0, vb1, vb2, vb3,
                            &cur_v[j * 16 + (lane & 15)][nd * 8 + (lane >> 4) * 8]);
                        mma_f16_m16n8k16(
                            o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                            pf0, pf1, pf2, pf3, vb0, vb1);
                        mma_f16_m16n8k16(
                            o_acc[nd + 1][0], o_acc[nd + 1][1], o_acc[nd + 1][2], o_acc[nd + 1][3],
                            pf0, pf1, pf2, pf3, vb2, vb3);
                    }
                }

                cp_async_wait_grp<0>();
                __syncthreads();
                if (ft + 3 < n_far) {
                    const int kf_pf = f_sm->meta.k_first;
                    issue_kv_pair_far(
                        k_cur,
                        v_cur,
                        kf_pf + (ft + 3) * 32,
                        kf_pf + (ft + 2) * 32);
                } else if (ft + 2 < n_far) {
                    issue_v_only(v_cur, f_sm->meta.k_first + (ft + 2) * 32);
                }
                const int tmp_k = k_cur;
                k_cur = k_next;
                k_next = k_pf2;
                k_pf2 = tmp_k;
            }

            // Epilogue of final far tile `ft = n_far - 1` (overlapping first near-tile load if `k_far_end < k_end`)
            const int v_last = (n_far - 1) & 1;
            st_idx = n_far & 1;
            k_near_start = k_far_end;
            if (k_near_start < ke_m) {
                issue_kv_tile(st_idx, k_near_start);
            }
            {
                uint16_t (*cur_v)[136] = sm_kv.st[v_last].v;
                float tmax0 = m0;
                float tmax1 = m1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        s[n][c] *= attn_scale;
                        s[n][2 + c] *= attn_scale;
                        if (vq0) tmax0 = fmaxf(tmax0, s[n][c]);
                        if (vq1) tmax1 = fmaxf(tmax1, s[n][2 + c]);
                    }
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

                if (tmax0 > m0) {
                    const float alpha0 = ptx_exp(m0 - tmax0);
                    l0 *= alpha0;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][0] *= alpha0;
                        o_acc[nd][1] *= alpha0;
                    }
                    m0 = tmax0;
                }
                if (tmax1 > m1) {
                    const float alpha1 = ptx_exp(m1 - tmax1);
                    l1 *= alpha1;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][2] *= alpha1;
                        o_acc[nd][3] *= alpha1;
                    }
                    m1 = tmax1;
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int n0 = 2 * j;
                    const int n1 = n0 + 1;
                    const float p00 = vq0 ? ptx_exp(s[n0][0] - m0) : 0.0f;
                    const float p01 = vq0 ? ptx_exp(s[n0][1] - m0) : 0.0f;
                    const float p02 = vq1 ? ptx_exp(s[n0][2] - m1) : 0.0f;
                    const float p03 = vq1 ? ptx_exp(s[n0][3] - m1) : 0.0f;
                    l0 += p00 + p01;
                    l1 += p02 + p03;
                    const unsigned pf0 = pack_f16x2_rn(p00, p01);
                    const unsigned pf1 = pack_f16x2_rn(p02, p03);

                    const float p10 = vq0 ? ptx_exp(s[n1][0] - m0) : 0.0f;
                    const float p11 = vq0 ? ptx_exp(s[n1][1] - m0) : 0.0f;
                    const float p12 = vq1 ? ptx_exp(s[n1][2] - m1) : 0.0f;
                    const float p13 = vq1 ? ptx_exp(s[n1][3] - m1) : 0.0f;
                    l0 += p10 + p11;
                    l1 += p12 + p13;
                    const unsigned pf2 = pack_f16x2_rn(p10, p11);
                    const unsigned pf3 = pack_f16x2_rn(p12, p13);

                    #pragma unroll
                    for (int nd = 0; nd < 16; nd += 2) {
                        unsigned vb0, vb1, vb2, vb3;
                        ldsm_x4_trans_b16(
                            vb0, vb1, vb2, vb3,
                            &cur_v[j * 16 + (lane & 15)][nd * 8 + (lane >> 4) * 8]);
                        mma_f16_m16n8k16(
                            o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                            pf0, pf1, pf2, pf3, vb0, vb1);
                        mma_f16_m16n8k16(
                            o_acc[nd + 1][0], o_acc[nd + 1][1], o_acc[nd + 1][2], o_acc[nd + 1][3],
                            pf0, pf1, pf2, pf3, vb2, vb3);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (k_near_start < (!kFar ? k_end : f_sm->meta.k_end)) {
        if constexpr (kFar) {
            const uint4 q6 = f_sm->u.far.qf_hi[0][tid];
            const uint4 q7 = f_sm->u.far.qf_hi[1][tid];
            qf[6][0] = q6.x; qf[6][1] = q6.y; qf[6][2] = q6.z; qf[6][3] = q6.w;
            qf[7][0] = q7.x; qf[7][1] = q7.y; qf[7][2] = q7.z; qf[7][3] = q7.w;
            __syncthreads();
        }
        for (int idx = tid; idx < 96 * 24; idx += 384) {
            sm_band[idx / 24][idx % 24] = 0u;
        }
        if (k_near_start == (!kFar ? k_first : f_sm->meta.k_first)) {
            issue_kv_tile(0, k_near_start);
        }
    }

    for (int k_base = (!kFar ? k_first : k_near_start); k_base < (!kFar ? k_end : f_sm->meta.k_end); k_base += 32, st_idx ^= 1) {
        const int ke_cur = !kFar ? k_end : f_sm->meta.k_end;
        const int bp_cur = !kFar ? base_pos : f_sm->meta.base_pos;
        const int ig_cur = !kFar ? is_global : f_sm->meta.is_global;
        const int pq_min = bp_cur + q_cta;
        const int pq_max = pq_min + q_live - 1;
        const bool has_next = (k_base + 32) < ke_cur;
        if (has_next) {
            issue_kv_tile(st_idx ^ 1, k_base + 32);
        }

        const int d_min = pq_min - (k_base + 31);
        const int d_max = pq_max - k_base;
        const bool has_rel = (d_min < kExtent) && (d_max >= 0);
        if (has_rel) {
            const int d0 = pq_min - k_base - 31;
            const uint32_t* rproj_m = !kFar ? rel_proj_bf16 : f_sm->meta.rel_proj_bf16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 384 + tid;
                const int br = idx >> 4;
                const int ri = idx & 15;
                const int d = d0 + br;
                uint16_t hbits = 0u;
                if (d >= 0 && d < kExtent) {
                    const uint32_t pair32 = rproj_m[ri * 512 + (d >> 1)];
                    const uint16_t bf16_u16 = static_cast<uint16_t>((d & 1) ? (pair32 >> 16) : (pair32 & 0xFFFFu));
                    hbits = f32_to_fp16_bits(bf16_to_f32(bf16_u16));
                }
                sm_band[br][ri] = hbits;
            }
        }

        if (has_next) {
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        if constexpr (kInt8) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 384 + tid;
                if (idx < 512) {
                    const bool is_v = idx >= 256;
                    const int rem = is_v ? (idx - 256) : idx;
                    const int kc = rem >> 3;  // 0..31
                    const int c16 = rem & 7;  // 0..7 (`16` int8s = `1` uint4 -> `2` f16x8 uint4s!)
                    const uint4 w16 = *reinterpret_cast<const uint4*>(
                        &sm_kv.i8[st_idx][(is_v ? 32 : 0) + kc][c16 * 4]);
                    const float sc = sm_kv.sc[st_idx][(is_v ? 32 : 0) + kc];
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    kv_dequant_i8(w16.x, sc, x0, x1, x2, x3);
                    kv_dequant_i8(w16.y, sc, x4, x5, x6, x7);
                    uint4* dst_u128 = reinterpret_cast<uint4*>(
                        is_v ? &sm_kv.f16.v[kc][c16 * 16] : &sm_kv.f16.k[kc][c16 * 16]);
                    dst_u128[0] = make_uint4(
                        pack_f16x2_rn(x0, x1), pack_f16x2_rn(x2, x3),
                        pack_f16x2_rn(x4, x5), pack_f16x2_rn(x6, x7));
                    kv_dequant_i8(w16.z, sc, x0, x1, x2, x3);
                    kv_dequant_i8(w16.w, sc, x4, x5, x6, x7);
                    dst_u128[1] = make_uint4(
                        pack_f16x2_rn(x0, x1), pack_f16x2_rn(x2, x3),
                        pack_f16x2_rn(x4, x5), pack_f16x2_rn(x6, x7));
                }
            }
            __syncthreads();
        }
        const FlashKvStageF16& cur_kv = [&]() -> const FlashKvStageF16& {
            if constexpr (kInt8) return sm_kv.f16;
            else return sm_kv.st[st_idx];
        }();

        const int p_first = bp_cur + q_cta + wq * 16;
        const int p_last = p_first + 15;
        const bool active = !(k_base > p_last || (!ig_cur && (k_base + 31) <= (p_first - kExtent)));

        if (active) {
            float s[4][4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                #pragma unroll
                for (int n = 0; n < 4; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_b16(
                        b0, b1, b2, b3,
                        &cur_kv.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                    mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                }
            }

            const bool warp_has_rel = has_rel && ((p_first - (k_base + 31)) < kExtent);
            if (warp_has_rel) {
                const uint4 rfu = f_sm->rf[tid];
                float ga_hi[6][2];
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    unsigned b0, b1;
                    ldsm_x2_b16(b0, b1, &sm_band[wq * 16 + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    mma_f16_m16n8k16(g0, g1, g2, g3, rfu.x, rfu.y, rfu.z, rfu.w, b0, b1);
                    sm_gx[w][g][nt * 8 + 2 * t] = g0;
                    sm_gx[w][g][nt * 8 + 2 * t + 1] = g1;
                    ga_hi[nt][0] = g2;
                    ga_hi[nt][1] = g3;
                }
                __syncwarp();
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int kk0 = n * 8 + 2 * t;
                    s[n][0] = __fmaf_rn(s[n][0], attn_scale, sm_gx[w][g][g + 31 - kk0]);
                    s[n][1] = __fmaf_rn(s[n][1], attn_scale, sm_gx[w][g][g + 31 - (kk0 + 1)]);
                }
                __syncwarp();
                // Pass B: row `g + 8` (`ga_hi[nt][0..1]`)
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    sm_gx[w][g][nt * 8 + 2 * t] = ga_hi[nt][0];
                    sm_gx[w][g][nt * 8 + 2 * t + 1] = ga_hi[nt][1];
                }
                __syncwarp();
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int kk0 = n * 8 + 2 * t;
                    s[n][2] = __fmaf_rn(s[n][2], attn_scale, sm_gx[w][g][(g + 8) + 31 - kk0]);
                    s[n][3] = __fmaf_rn(s[n][3], attn_scale, sm_gx[w][g][(g + 8) + 31 - (kk0 + 1)]);
                }
                __syncwarp();
            } else {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s[n][e] *= attn_scale;
                    }
                }
            }

            const int pq0 = bp_cur + q_cta + qr0;
            const int pq1 = pq0 + 8;
            uint32_t valid_bits = 0u;
            float tmax0 = m0;
            float tmax1 = m1;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int pos_k = k_base + n * 8 + 2 * t + c;
                    const int d0 = pq0 - pos_k;
                    const bool v0 = vq0 && (pos_k < ke_cur) && (d0 >= 0) && (ig_cur || d0 < kExtent);
                    if (v0) {
                        valid_bits |= (1u << (n * 4 + c));
                        tmax0 = fmaxf(tmax0, s[n][c]);
                    }

                    const int d1 = pq1 - pos_k;
                    const bool v1 = vq1 && (pos_k < ke_cur) && (d1 >= 0) && (ig_cur || d1 < kExtent);
                    if (v1) {
                        valid_bits |= (1u << (n * 4 + 2 + c));
                        tmax1 = fmaxf(tmax1, s[n][2 + c]);
                    }
                }
            }

            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

            if (tmax0 > m0) {
                const float alpha0 = ptx_exp(m0 - tmax0);
                l0 *= alpha0;
                #pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    o_acc[nd][0] *= alpha0;
                    o_acc[nd][1] *= alpha0;
                }
                m0 = tmax0;
            }
            if (tmax1 > m1) {
                const float alpha1 = ptx_exp(m1 - tmax1);
                l1 *= alpha1;
                #pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    o_acc[nd][2] *= alpha1;
                    o_acc[nd][3] *= alpha1;
                }
                m1 = tmax1;
            }

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n0 = 2 * j;
                const int n1 = n0 + 1;
                const float p00 = (valid_bits & (1u << (n0 * 4 + 0))) ? ptx_exp(s[n0][0] - m0) : 0.0f;
                const float p01 = (valid_bits & (1u << (n0 * 4 + 1))) ? ptx_exp(s[n0][1] - m0) : 0.0f;
                const float p02 = (valid_bits & (1u << (n0 * 4 + 2))) ? ptx_exp(s[n0][2] - m1) : 0.0f;
                const float p03 = (valid_bits & (1u << (n0 * 4 + 3))) ? ptx_exp(s[n0][3] - m1) : 0.0f;
                l0 += p00 + p01;
                l1 += p02 + p03;
                const unsigned pf0 = pack_f16x2_rn(p00, p01);
                const unsigned pf1 = pack_f16x2_rn(p02, p03);

                const float p10 = (valid_bits & (1u << (n1 * 4 + 0))) ? ptx_exp(s[n1][0] - m0) : 0.0f;
                const float p11 = (valid_bits & (1u << (n1 * 4 + 1))) ? ptx_exp(s[n1][1] - m0) : 0.0f;
                const float p12 = (valid_bits & (1u << (n1 * 4 + 2))) ? ptx_exp(s[n1][2] - m1) : 0.0f;
                const float p13 = (valid_bits & (1u << (n1 * 4 + 3))) ? ptx_exp(s[n1][3] - m1) : 0.0f;
                l0 += p10 + p11;
                l1 += p12 + p13;
                const unsigned pf2 = pack_f16x2_rn(p10, p11);
                const unsigned pf3 = pack_f16x2_rn(p12, p13);

                #pragma unroll
                for (int nd = 0; nd < 16; nd += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_trans_b16(
                        b0, b1, b2, b3,
                        &cur_kv.v[j * 16 + (lane & 15)][nd * 8 + (lane >> 4) * 8]);
                    mma_f16_m16n8k16(
                        o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                        pf0, pf1, pf2, pf3, b0, b1);
                    mma_f16_m16n8k16(
                        o_acc[nd + 1][0], o_acc[nd + 1][1], o_acc[nd + 1][2], o_acc[nd + 1][3],
                        pf0, pf1, pf2, pf3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    // Quad reduction of `l0, l1`
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);

    if constexpr (kSplit) {
        const size_t split_base = static_cast<size_t>(blockIdx.z) * static_cast<size_t>(!kFar ? B : f_sm->meta.B);
        uint32_t* ep_po = !kFar ? out_part_o_f16x2 : f_sm->meta.out_part_o;
        float2* ep_ml = !kFar ? out_part_ml : f_sm->meta.out_part_ml;
        if (vq0) {
            const float inv_split_l0 = (l0 > 0.0f) ? ptx_rcp(l0) : 0.0f;
            const size_t qh0 = (split_base + static_cast<size_t>(q_cta + qr0)) * 24u + h;
            uint32_t* dst0 = ep_po + qh0 * 64u;
            #pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                dst0[nd * 4 + t] = pack_f16x2_rn(o_acc[nd][0] * inv_split_l0, o_acc[nd][1] * inv_split_l0);
            }
            if (t == 0) {
                ep_ml[qh0] = make_float2(m0, l0);
            }
        }
        if (vq1) {
            const float inv_split_l1 = (l1 > 0.0f) ? ptx_rcp(l1) : 0.0f;
            const size_t qh1 = (split_base + static_cast<size_t>(q_cta + qr1)) * 24u + h;
            uint32_t* dst1 = ep_po + qh1 * 64u;
            #pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                dst1[nd * 4 + t] = pack_f16x2_rn(o_acc[nd][2] * inv_split_l1, o_acc[nd][3] * inv_split_l1);
            }
            if (t == 0) {
                ep_ml[qh1] = make_float2(m1, l1);
            }
        }
        return;
    }

    const float inv_l0 = ptx_rcp(fmaxf(l0, 1e-20f));
    const float inv_l1 = ptx_rcp(fmaxf(l1, 1e-20f));
    const float* ep_qrgs = qrgs_base;
    const int ep_qstride = qrgs_stride;
    const int ep_B = B;
    uint32_t* ep_q8 = out_q8_u32;
    float* ep_sc = out_sc64;
    const int ep_tid = threadIdx.x;
    const int ep_w = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_h = static_cast<int>(blockIdx.x) * 3 + (ep_w >> 2);
    const int ep_t = ep_lane & 3;
    const int ep_q_cta = static_cast<int>(gridDim.y - 1u - blockIdx.y) * 64;
    const int ep_q_live = min(64, ep_B - ep_q_cta);
    const int ep_qr0 = (ep_w & 3) * 16 + (ep_lane >> 2);
    const int ep_qr1 = ep_qr0 + 8;

    auto quantize_and_store_half64 = [&](int qr, bool vq, float inv_l, int hi_offset, int half64) {
        const int blk64_idx = ep_h * 2 + half64;
        const float* gate_ptr = vq
            ? (ep_qrgs + static_cast<size_t>(ep_q_cta + qr) * ep_qstride + 3456 + ep_h * kHd + half64 * 64)
            : nullptr;
        float vals[8][2];
        float amax = 0.0f;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int d0 = nd * 8 + 2 * ep_t;
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (vq) {
                v0 = (o_acc[half64 * 8 + nd][hi_offset] * inv_l) * ptx_sigmoid(gate_ptr[d0]);
                v1 = (o_acc[half64 * 8 + nd][hi_offset + 1] * inv_l) * ptx_sigmoid(gate_ptr[d0 + 1]);
            }
            vals[nd][0] = v0;
            vals[nd][1] = v1;
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        if (vq) {
            const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            uint32_t* dst_q8 = ep_q8 + static_cast<size_t>(ep_q_cta + qr) * 768u + blk64_idx * 16;
            #pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                int q0 = __float2int_rn(vals[nd][0] * inv);
                int q1 = __float2int_rn(vals[nd][1] * inv);
                if (q0 < -127) q0 = -127;
                if (q0 > 127) q0 = 127;
                if (q1 < -127) q1 = -127;
                if (q1 > 127) q1 = 127;
                const uint32_t pair16 =
                    static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
                if ((ep_t & 1) == 0) {
                    dst_q8[nd * 2 + (ep_t >> 1)] = pack32;
                }
            }
            if (ep_t == 0) {
                ep_sc[static_cast<size_t>(ep_q_cta + qr) * 48u + blk64_idx] = amax * (1.0f / 127.0f);
            }
        }
    };

    quantize_and_store_half64(ep_qr0, ep_qr0 < ep_q_live, inv_l0, 0, 0);
    quantize_and_store_half64(ep_qr0, ep_qr0 < ep_q_live, inv_l0, 0, 1);
    quantize_and_store_half64(ep_qr1, ep_qr1 < ep_q_live, inv_l1, 2, 0);
    quantize_and_store_half64(ep_qr1, ep_qr1 < ep_q_live, inv_l1, 2, 1);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_flash_attn_tc_q8_b(
    const float* __restrict__ qrgs_base,
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16,
    const uint16_t* __restrict__ v_cache_fp16,
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    int32_t B,
    uint32_t* __restrict__ out_q8_u32,
    float* __restrict__ out_sc64) {
    pdl_wait();
    flash_attn_tc_q8_b_impl<false>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        nullptr, nullptr, pos_ptr, kv_cap, is_global, B, out_q8_u32, out_sc64);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_flash_attn_tc_q8_b_i8(
    const float* __restrict__ qrgs_base,
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_i8_raw,
    const uint16_t* __restrict__ v_cache_i8_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    int32_t B,
    uint32_t* __restrict__ out_q8_u32,
    float* __restrict__ out_sc64) {
    pdl_wait();
    flash_attn_tc_q8_b_impl<true, false>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_i8_raw, v_cache_i8_raw,
        k_scale, v_scale, pos_ptr, kv_cap, is_global, B, out_q8_u32, out_sc64);
}

// Wave-Balanced Long-Context Split-KV Tensor Core FlashAttention (`Grid: (8, ceil(B/64), G_b)`, `Block: 384`)
// Eliminates SM wave-tail quantization (`256` CTAs -> `1,280` CTAs = `16.0` exact waves on 80-SM PRO 4500 & `97%` wave eff on 110-SM PRO 5000)!
extern "C" __global__ __launch_bounds__(384, 1) void ink2_flash_attn_tc_split_b(
    const float* __restrict__ qrgs_base,
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16,
    const uint16_t* __restrict__ v_cache_fp16,
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    int32_t B,
    uint32_t* __restrict__ out_part_o_f16x2,
    float2* __restrict__ out_part_ml) {
    pdl_wait();
    flash_attn_tc_q8_b_impl<false, true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        nullptr, nullptr, pos_ptr, kv_cap, is_global, B, nullptr, nullptr, out_part_o_f16x2, out_part_ml);
}

extern "C" __global__ __launch_bounds__(384, 1) void ink2_flash_attn_tc_split_b_i8(
    const float* __restrict__ qrgs_base,
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_i8_raw,
    const uint16_t* __restrict__ v_cache_i8_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    int32_t B,
    uint32_t* __restrict__ out_part_o_f16x2,
    float2* __restrict__ out_part_ml) {
    pdl_wait();
    flash_attn_tc_q8_b_impl<true, true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_i8_raw, v_cache_i8_raw,
        k_scale, v_scale, pos_ptr, kv_cap, is_global, B, nullptr, nullptr, out_part_o_f16x2, out_part_ml);
}

// `v0.9.0` (`#152` P0-C): L2-Cooperative `80`-Query Global Split-KV Tensor Core FlashAttention
// (`Grid: (ceil(B/80), 8, G_b)` so all `52` query CTAs of each `(kvh, split)` = `13.4 MB << 64/96 MiB L2` march in lockstep!)
struct alignas(16) FlashSplit80Meta {
    const float* qrgs_base;
    const uint32_t* rel_proj_bf16;
    const uint16_t* k_cache;
    const uint16_t* v_cache;
    uint32_t* out_part_o;
    float2* out_part_ml;
    int32_t qrgs_stride;
    int32_t base_pos;
    int32_t q_cta;
    int32_t q_live;
    int32_t B;
    int32_t k_first;
    int32_t k_end;
    int32_t pad;
}; // 80 B

struct alignas(16) FlashAttnGlobalSplitSmem80 {
    FlashKvBuffer<false> kv;    // 34,816 B (`FP16` 2-stage KV buffer)
    uint4 qf_rest[7][480];      // 53,760 B (`kk = 1..7` `Q` slices in SMEM; `kk = 0` lives in regs on far tiles!)
    union {
        alignas(16) uint16_t k_far2[32][136]; //  8,704 B (`K` 3rd stage on `!has_rel` far tiles)
        struct {
            alignas(16) uint16_t sm_band[112][16]; //  3,584 B (near-band relative bias)
            uint4 qf0_near[480];                   //  7,680 B (`kk = 0` `Q` slice spilled before near loop -> `0` reg growth!)
        } near;                                    // 11,264 B
    } u;
    FlashSplit80Meta meta;      //     80 B (all pointers & loop bounds in SMEM -> `0` spills!)
}; // Total = 99,920 B <= 101,376 B (`99 KiB`, `cp.async.cg` bypasses L1!)

static_assert(sizeof(FlashAttnGlobalSplitSmem80) == 99920, "FlashAttnGlobalSplitSmem80 size mismatch");

extern "C" __global__ __launch_bounds__(480, 1) void ink2_flash_attn_tc_split80_b(
    const float* __restrict__ qrgs_base,
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16,
    const uint16_t* __restrict__ v_cache_fp16,
    const int32_t* __restrict__ pos_ptr,
    int32_t B,
    uint32_t* __restrict__ out_part_o_f16x2,
    float2* __restrict__ out_part_ml) {
    pdl_wait();
    extern __shared__ __align__(16) uint8_t dyn_flash80_smem[];
    FlashAttnGlobalSplitSmem80* f_sm = reinterpret_cast<FlashAttnGlobalSplitSmem80*>(dyn_flash80_smem);
    auto& sm_kv = f_sm->kv;

    const int q_cta_init = static_cast<int>(gridDim.x - 1u - blockIdx.x) * 80;
    if (q_cta_init >= B) return;
    const int q_live_init = min(80, B - q_cta_init);

    const int tid = threadIdx.x; // 0..479
    float m0, m1, l0, l1;
    uint4 qf0;
    {
        const int base_pos_init = *pos_ptr;
        const int pos_q_max = base_pos_init + q_cta_init + q_live_init - 1;
        const int split_idx = static_cast<int>(blockIdx.z);
        const int n_splits = static_cast<int>(gridDim.z);
        const int n_tiles32 = (base_pos_init + B + 31) >> 5;
        const int t0 = (n_tiles32 * split_idx) / n_splits;
        const int t1 = (n_tiles32 * (split_idx + 1)) / n_splits;
        const int k_first_init = t0 * 32;
        const int k_end_init = min(pos_q_max + 1, t1 * 32);
        if (tid == 0) {
            f_sm->meta.qrgs_base = qrgs_base;
            f_sm->meta.rel_proj_bf16 = rel_proj_bf16;
            f_sm->meta.k_cache = k_cache_fp16;
            f_sm->meta.v_cache = v_cache_fp16;
            f_sm->meta.out_part_o = out_part_o_f16x2;
            f_sm->meta.out_part_ml = out_part_ml;
            f_sm->meta.qrgs_stride = qrgs_stride;
            f_sm->meta.base_pos = base_pos_init;
            f_sm->meta.q_cta = q_cta_init;
            f_sm->meta.q_live = q_live_init;
            f_sm->meta.B = B;
            f_sm->meta.k_first = k_first_init;
            f_sm->meta.k_end = k_end_init;
        }

        const int w = tid >> 5;
        const int lane = tid & 31;
        const int gqa = w / 5;
        const int wq = w - gqa * 5;
        const int h = static_cast<int>(blockIdx.y) * 3 + gqa;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int qr0 = wq * 16 + g;
        const int qr1 = qr0 + 8;
        const bool vq0 = qr0 < q_live_init;
        const bool vq1 = qr1 < q_live_init;

        const float* qa_ptr = qrgs_base + static_cast<size_t>(q_cta_init + (vq0 ? qr0 : 0)) * qrgs_stride + h * kHd;
        const float* qb_ptr = qrgs_base + static_cast<size_t>(q_cta_init + (vq1 ? qr1 : 0)) * qrgs_stride + h * kHd;
        {
            const int c0 = 2 * t;
            const int c1 = c0 + 8;
            qf0 = make_uint4(
                vq0 ? pack_f16x2_rn(qa_ptr[c0], qa_ptr[c0 + 1]) : 0u,
                vq1 ? pack_f16x2_rn(qb_ptr[c0], qb_ptr[c0 + 1]) : 0u,
                vq0 ? pack_f16x2_rn(qa_ptr[c1], qa_ptr[c1 + 1]) : 0u,
                vq1 ? pack_f16x2_rn(qb_ptr[c1], qb_ptr[c1 + 1]) : 0u);
        }
        #pragma unroll
        for (int kk = 1; kk < 8; ++kk) {
            const int c0 = kk * 16 + 2 * t;
            const int c1 = c0 + 8;
            f_sm->qf_rest[kk - 1][tid] = make_uint4(
                vq0 ? pack_f16x2_rn(qa_ptr[c0], qa_ptr[c0 + 1]) : 0u,
                vq1 ? pack_f16x2_rn(qb_ptr[c0], qb_ptr[c0 + 1]) : 0u,
                vq0 ? pack_f16x2_rn(qa_ptr[c1], qa_ptr[c1 + 1]) : 0u,
                vq1 ? pack_f16x2_rn(qb_ptr[c1], qb_ptr[c1 + 1]) : 0u);
        }

        const bool include_sink = (blockIdx.z == 0u);
        m0 = (include_sink && vq0) ? qrgs_base[static_cast<size_t>(q_cta_init + qr0) * qrgs_stride + 6528 + h] : -1e30f;
        m1 = (include_sink && vq1) ? qrgs_base[static_cast<size_t>(q_cta_init + qr1) * qrgs_stride + 6528 + h] : -1e30f;
        l0 = (include_sink && vq0 && t == 0) ? 1.0f : 0.0f;
        l1 = (include_sink && vq1 && t == 0) ? 1.0f : 0.0f;
    }
    float o_acc[16][4] = {};

    auto issue_kv_tile = [&](int st, int k0) {
        const int kvh = static_cast<int>(blockIdx.y);
        const int kf = f_sm->meta.k_first;
        const int ke = f_sm->meta.k_end;
        const uint16_t* kc_ptr = f_sm->meta.k_cache;
        const uint16_t* vc_ptr = f_sm->meta.v_cache;
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int idx = p * 480 + tid;
            if (idx < 1024) {
                const bool is_v = idx >= 512;
                const int rem = is_v ? (idx - 512) : idx;
                const int kc = rem >> 4;
                const int c8 = (rem & 15) * 8;
                const int pos_k = k0 + kc;
                const bool ok = (pos_k >= kf) && (pos_k < ke);
                const int slot_row = ok ? pos_k : 0;
                const uint16_t* src = (is_v ? vc_ptr : kc_ptr)
                    + static_cast<size_t>(slot_row) * 1024u + kvh * 128 + c8;
                uint16_t* dst = is_v ? &sm_kv.st[st].v[kc][c8] : &sm_kv.st[st].k[kc][c8];
                cp_async16_cg_pred(dst, src, ok);
            }
        }
        cp_async_commit_grp();
    };

    __syncthreads();
    int k_near_start = f_sm->meta.k_first;
    {
        const int kf = f_sm->meta.k_first;
        const int ke = f_sm->meta.k_end;
        const int q_base_pos = f_sm->meta.base_pos + f_sm->meta.q_cta;
        const int far_cap = (q_base_pos >= kExtent) ? ((q_base_pos - kExtent) & ~31) : 0;
        const int k_far_end = max(kf, min(ke & ~31, far_cap));
        const int n_far = (k_far_end - kf) >> 5;
        if (n_far >= 2) {
            auto k_stage_ptr = [&](int ks) -> uint16_t(*)[136] {
                return (ks == 2) ? f_sm->u.k_far2 : sm_kv.st[ks].k;
            };
            auto issue_k_only = [&](int ks, int k0) {
                const int kvh = static_cast<int>(blockIdx.y);
                const uint16_t* kc_ptr = f_sm->meta.k_cache;
                uint16_t (*dst)[136] = k_stage_ptr(ks);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = p * 480 + tid;
                    if (idx < 512) {
                        const int kc = idx >> 4;
                        const int c8 = (idx & 15) * 8;
                        const uint16_t* src = kc_ptr + static_cast<size_t>(k0 + kc) * 1024u + kvh * 128 + c8;
                        cp_async16_cg(&dst[kc][c8], src);
                    }
                }
            };
            auto issue_kv_pair_far = [&](int ks, int vs, int k0_k, int k0_v) {
                const int kvh = static_cast<int>(blockIdx.y);
                const uint16_t* kc_ptr = f_sm->meta.k_cache;
                const uint16_t* vc_ptr = f_sm->meta.v_cache;
                uint16_t (*k_dst)[136] = k_stage_ptr(ks);
                uint16_t (*v_dst)[136] = sm_kv.st[vs].v;
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int idx = p * 480 + tid;
                    if (idx < 1024) {
                        const bool is_v = idx >= 512;
                        const int rem = is_v ? (idx - 512) : idx;
                        const int kc = rem >> 4;
                        const int c8 = (rem & 15) * 8;
                        const uint16_t* src = (is_v ? vc_ptr : kc_ptr)
                            + static_cast<size_t>((is_v ? k0_v : k0_k) + kc) * 1024u + kvh * 128 + c8;
                        uint16_t* dst = is_v ? &v_dst[kc][c8] : &k_dst[kc][c8];
                        cp_async16_cg(dst, src);
                    }
                }
                cp_async_commit_grp();
            };

            const int v_base_st = (kf >> 5) & 1;
            issue_k_only(0, kf);
            cp_async_commit_grp();
            issue_kv_pair_far(1, v_base_st, kf + 32, kf);
            cp_async_wait_grp<1>();
            __syncthreads();

            const int lane = tid & 31;
            const int w = tid >> 5;
            const int wq = w - (w / 5) * 5;
            const int g = lane >> 2;
            const int qr0 = wq * 16 + g;
            const int q_live_cur = f_sm->meta.q_live;
            const bool vq0 = qr0 < q_live_cur;
            const bool vq1 = (qr0 + 8) < q_live_cur;

            float s[4][4] = {};
            {
                #pragma unroll
                for (int n = 0; n < 4; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_b16(
                        b0, b1, b2, b3,
                        &sm_kv.st[0].k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
                    mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qf0.x, qf0.y, qf0.z, qf0.w, b0, b1);
                    mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qf0.x, qf0.y, qf0.z, qf0.w, b2, b3);
                }
                #pragma unroll 2
                for (int kk = 1; kk < 8; ++kk) {
                    const uint4 qft = f_sm->qf_rest[kk - 1][tid];
                    #pragma unroll
                    for (int n = 0; n < 4; n += 2) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4_b16(
                            b0, b1, b2, b3,
                            &sm_kv.st[0].k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qft.x, qft.y, qft.z, qft.w, b0, b1);
                        mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qft.x, qft.y, qft.z, qft.w, b2, b3);
                    }
                }
            }

            issue_kv_pair_far(2, v_base_st ^ 1, (n_far > 2) ? (kf + 64) : kf, kf + 32);
            cp_async_wait_grp<1>();
            __syncthreads();

            k_near_start = k_far_end;
            int k_cur = 0;
            int k_next = 1;
            int k_pf2 = 2;
            #pragma unroll 1
            for (int k_base = kf; k_base + 32 < k_near_start; k_base += 32) {
                const int v_cur = (k_base >> 5) & 1;
                uint16_t (*next_k)[136] = k_stage_ptr(k_next);
                uint16_t (*cur_v)[136] = sm_kv.st[v_cur].v;

                float tmax0 = m0;
                float tmax1 = m1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        s[n][c] *= 0.08838834764831845f;
                        s[n][2 + c] *= 0.08838834764831845f;
                        if (vq0) tmax0 = fmaxf(tmax0, s[n][c]);
                        if (vq1) tmax1 = fmaxf(tmax1, s[n][2 + c]);
                    }
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

                if (tmax0 > m0) {
                    const float alpha0 = ptx_exp(m0 - tmax0);
                    l0 *= alpha0;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][0] *= alpha0;
                        o_acc[nd][1] *= alpha0;
                    }
                    m0 = tmax0;
                }
                if (tmax1 > m1) {
                    const float alpha1 = ptx_exp(m1 - tmax1);
                    l1 *= alpha1;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][2] *= alpha1;
                        o_acc[nd][3] *= alpha1;
                    }
                    m1 = tmax1;
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int n0 = 2 * j;
                    const int n1 = n0 + 1;
                    const float p00 = vq0 ? ptx_exp(s[n0][0] - m0) : 0.0f;
                    const float p01 = vq0 ? ptx_exp(s[n0][1] - m0) : 0.0f;
                    const float p02 = vq1 ? ptx_exp(s[n0][2] - m1) : 0.0f;
                    const float p03 = vq1 ? ptx_exp(s[n0][3] - m1) : 0.0f;
                    l0 += p00 + p01;
                    l1 += p02 + p03;
                    const unsigned pf0 = pack_f16x2_rn(p00, p01);
                    const unsigned pf1 = pack_f16x2_rn(p02, p03);

                    const float p10 = vq0 ? ptx_exp(s[n1][0] - m0) : 0.0f;
                    const float p11 = vq0 ? ptx_exp(s[n1][1] - m0) : 0.0f;
                    const float p12 = vq1 ? ptx_exp(s[n1][2] - m1) : 0.0f;
                    const float p13 = vq1 ? ptx_exp(s[n1][3] - m1) : 0.0f;
                    l0 += p10 + p11;
                    l1 += p12 + p13;
                    const unsigned pf2 = pack_f16x2_rn(p10, p11);
                    const unsigned pf3 = pack_f16x2_rn(p12, p13);

                    // `s[n0..n1]` (`8` regs) is dead: reuse immediately for `S_{ft+1, j}`!
                    s[n0][0] = 0.0f; s[n0][1] = 0.0f; s[n0][2] = 0.0f; s[n0][3] = 0.0f;
                    s[n1][0] = 0.0f; s[n1][1] = 0.0f; s[n1][2] = 0.0f; s[n1][3] = 0.0f;
                    {
                        unsigned kb0, kb1, kb2, kb3;
                        ldsm_x4_b16(
                            kb0, kb1, kb2, kb3,
                            &next_k[n0 * 8 + (lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
                        mma_f16_m16n8k16(s[n0][0], s[n0][1], s[n0][2], s[n0][3], qf0.x, qf0.y, qf0.z, qf0.w, kb0, kb1);
                        mma_f16_m16n8k16(s[n1][0], s[n1][1], s[n1][2], s[n1][3], qf0.x, qf0.y, qf0.z, qf0.w, kb2, kb3);
                    }
                    #pragma unroll 2
                    for (int kk = 1; kk < 8; ++kk) {
                        const uint4 qft = f_sm->qf_rest[kk - 1][tid];
                        unsigned kb0, kb1, kb2, kb3;
                        ldsm_x4_b16(
                            kb0, kb1, kb2, kb3,
                            &next_k[n0 * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma_f16_m16n8k16(s[n0][0], s[n0][1], s[n0][2], s[n0][3], qft.x, qft.y, qft.z, qft.w, kb0, kb1);
                        mma_f16_m16n8k16(s[n1][0], s[n1][1], s[n1][2], s[n1][3], qft.x, qft.y, qft.z, qft.w, kb2, kb3);
                    }

                    #pragma unroll
                    for (int nd = 0; nd < 16; nd += 2) {
                        unsigned vb0, vb1, vb2, vb3;
                        ldsm_x4_trans_b16(
                            vb0, vb1, vb2, vb3,
                            &cur_v[j * 16 + (lane & 15)][nd * 8 + (lane >> 4) * 8]);
                        mma_f16_m16n8k16(
                            o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                            pf0, pf1, pf2, pf3, vb0, vb1);
                        mma_f16_m16n8k16(
                            o_acc[nd + 1][0], o_acc[nd + 1][1], o_acc[nd + 1][2], o_acc[nd + 1][3],
                            pf0, pf1, pf2, pf3, vb2, vb3);
                    }
                }

                cp_async_wait_grp<0>();
                __syncthreads();
                if (k_base + 64 < k_near_start) {
                    issue_kv_pair_far(
                        k_cur,
                        v_cur,
                        (k_base + 96 < k_near_start) ? (k_base + 96) : k_base,
                        k_base + 64);
                }
                const int tmp_k = k_cur;
                k_cur = k_next;
                k_next = k_pf2;
                k_pf2 = tmp_k;
            }

            // Final far tile `k_near_start - 32`: overlap first near-tile load if `k_near_start < ke`
            if (k_near_start < f_sm->meta.k_end) {
                issue_kv_tile((k_near_start >> 5) & 1, k_near_start);
            }
            {
                const int v_last = ((k_near_start >> 5) - 1) & 1;
                uint16_t (*cur_v)[136] = sm_kv.st[v_last].v;
                float tmax0 = m0;
                float tmax1 = m1;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        s[n][c] *= 0.08838834764831845f;
                        s[n][2 + c] *= 0.08838834764831845f;
                        if (vq0) tmax0 = fmaxf(tmax0, s[n][c]);
                        if (vq1) tmax1 = fmaxf(tmax1, s[n][2 + c]);
                    }
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

                if (tmax0 > m0) {
                    const float alpha0 = ptx_exp(m0 - tmax0);
                    l0 *= alpha0;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][0] *= alpha0;
                        o_acc[nd][1] *= alpha0;
                    }
                    m0 = tmax0;
                }
                if (tmax1 > m1) {
                    const float alpha1 = ptx_exp(m1 - tmax1);
                    l1 *= alpha1;
                    #pragma unroll
                    for (int nd = 0; nd < 16; ++nd) {
                        o_acc[nd][2] *= alpha1;
                        o_acc[nd][3] *= alpha1;
                    }
                    m1 = tmax1;
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int n0 = 2 * j;
                    const int n1 = n0 + 1;
                    const float p00 = vq0 ? ptx_exp(s[n0][0] - m0) : 0.0f;
                    const float p01 = vq0 ? ptx_exp(s[n0][1] - m0) : 0.0f;
                    const float p02 = vq1 ? ptx_exp(s[n0][2] - m1) : 0.0f;
                    const float p03 = vq1 ? ptx_exp(s[n0][3] - m1) : 0.0f;
                    l0 += p00 + p01;
                    l1 += p02 + p03;
                    const unsigned pf0 = pack_f16x2_rn(p00, p01);
                    const unsigned pf1 = pack_f16x2_rn(p02, p03);

                    const float p10 = vq0 ? ptx_exp(s[n1][0] - m0) : 0.0f;
                    const float p11 = vq0 ? ptx_exp(s[n1][1] - m0) : 0.0f;
                    const float p12 = vq1 ? ptx_exp(s[n1][2] - m1) : 0.0f;
                    const float p13 = vq1 ? ptx_exp(s[n1][3] - m1) : 0.0f;
                    l0 += p10 + p11;
                    l1 += p12 + p13;
                    const unsigned pf2 = pack_f16x2_rn(p10, p11);
                    const unsigned pf3 = pack_f16x2_rn(p12, p13);

                    #pragma unroll
                    for (int nd = 0; nd < 16; nd += 2) {
                        unsigned vb0, vb1, vb2, vb3;
                        ldsm_x4_trans_b16(
                            vb0, vb1, vb2, vb3,
                            &cur_v[j * 16 + (lane & 15)][nd * 8 + (lane >> 4) * 8]);
                        mma_f16_m16n8k16(
                            o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                            pf0, pf1, pf2, pf3, vb0, vb1);
                        mma_f16_m16n8k16(
                            o_acc[nd + 1][0], o_acc[nd + 1][1], o_acc[nd + 1][2], o_acc[nd + 1][3],
                            pf0, pf1, pf2, pf3, vb2, vb3);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (k_near_start < f_sm->meta.k_end) {
        f_sm->u.near.qf0_near[tid] = qf0;
        if (k_near_start == f_sm->meta.k_first) {
            issue_kv_tile((k_near_start >> 5) & 1, k_near_start);
        }
    }

    #pragma unroll 1
    for (int k_base = k_near_start; k_base < f_sm->meta.k_end; k_base += 32) {
        const int st_idx = (k_base >> 5) & 1;
        const int ke = f_sm->meta.k_end;
        const bool has_next = (k_base + 32) < ke;
        if (has_next) {
            issue_kv_tile(st_idx ^ 1, k_base + 32);
        }

        const int q_base_pos = f_sm->meta.base_pos + f_sm->meta.q_cta;
        const int pos_q_max = q_base_pos + f_sm->meta.q_live - 1;
        const bool has_rel = ((q_base_pos - (k_base + 31)) < kExtent) && ((pos_q_max - k_base) >= 0);
        if (has_rel) {
            const int d0 = q_base_pos - k_base - 31;
            const uint32_t* rproj = f_sm->meta.rel_proj_bf16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 480 + tid;
                if (idx < 112 * 16) {
                    const int br = idx >> 4;
                    const int ri = idx & 15;
                    const int d = d0 + br;
                    uint16_t hbits = 0u;
                    if (d >= 0 && d < kExtent) {
                        const uint32_t pair32 = rproj[ri * 512 + (d >> 1)];
                        const uint16_t bf16_u16 = static_cast<uint16_t>((d & 1) ? (pair32 >> 16) : (pair32 & 0xFFFFu));
                        hbits = f32_to_fp16_bits(bf16_to_f32(bf16_u16));
                    }
                    f_sm->u.near.sm_band[br][ri] = hbits;
                }
            }
        }

        if (has_next) {
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        const FlashKvStageF16& cur_kv = sm_kv.st[st_idx];
        const int lane = tid & 31;
        const int w = tid >> 5;
        const int wq = w - (w / 5) * 5;
        const bool active = (k_base <= q_base_pos + wq * 16 + 15);
        float s[4][4] = {};
        if (active) {
            {
                const uint4 qft0 = f_sm->u.near.qf0_near[tid];
                #pragma unroll
                for (int n = 0; n < 4; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_b16(
                        b0, b1, b2, b3,
                        &cur_kv.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
                    mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qft0.x, qft0.y, qft0.z, qft0.w, b0, b1);
                    mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qft0.x, qft0.y, qft0.z, qft0.w, b2, b3);
                }
            }
            #pragma unroll 2
            for (int kk = 1; kk < 8; ++kk) {
                const uint4 qft = f_sm->qf_rest[kk - 1][tid];
                #pragma unroll
                for (int n = 0; n < 4; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_b16(
                        b0, b1, b2, b3,
                        &cur_kv.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_m16n8k16(s[n][0], s[n][1], s[n][2], s[n][3], qft.x, qft.y, qft.z, qft.w, b0, b1);
                    mma_f16_m16n8k16(s[n + 1][0], s[n + 1][1], s[n + 1][2], s[n + 1][3], qft.x, qft.y, qft.z, qft.w, b2, b3);
                }
            }
        }

        // Cold near-band `rel_proj` (`<1%` of Global KV tiles at 128K): CTA-uniform barrier reuses dead `cur_kv.k` (`8,192 B`) for `sm_gx` (`3,840 B`)!
        if (has_rel) {
            __syncthreads();
            if (active) {
                const int g = lane >> 2;
                const int t = lane & 3;
                if ((q_base_pos + wq * 16 - (k_base + 31)) < kExtent) {
                    const int h = static_cast<int>(blockIdx.y) * 3 + (w / 5);
                    const int q_live_cur = f_sm->meta.q_live;
                    const int qr0 = wq * 16 + g;
                    const int qr1 = qr0 + 8;
                    const bool vq0 = qr0 < q_live_cur;
                    const bool vq1 = qr1 < q_live_cur;
                    const int qs = f_sm->meta.qrgs_stride;
                    const float* ra_ptr = f_sm->meta.qrgs_base + static_cast<size_t>(f_sm->meta.q_cta + (vq0 ? qr0 : 0)) * qs + 3072 + h * kRel + 2 * t;
                    const float* rb_ptr = f_sm->meta.qrgs_base + static_cast<size_t>(f_sm->meta.q_cta + (vq1 ? qr1 : 0)) * qs + 3072 + h * kRel + 2 * t;
                    const uint4 rfu = make_uint4(
                        vq0 ? pack_f16x2_rn(ra_ptr[0], ra_ptr[1]) : 0u,
                        vq1 ? pack_f16x2_rn(rb_ptr[0], rb_ptr[1]) : 0u,
                        vq0 ? pack_f16x2_rn(ra_ptr[8], ra_ptr[9]) : 0u,
                        vq1 ? pack_f16x2_rn(rb_ptr[8], rb_ptr[9]) : 0u);
                    float (*sm_gx)[8][8] = reinterpret_cast<float(*)[8][8]>(&sm_kv.st[st_idx].k[0][0]);
                    #pragma unroll 1
                    for (int nt = 0; nt < 6; ++nt) {
                        unsigned b0, b1;
                        ldsm_x2_b16(b0, b1, &f_sm->u.near.sm_band[wq * 16 + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                        mma_f16_m16n8k16(g0, g1, g2, g3, rfu.x, rfu.y, rfu.z, rfu.w, b0, b1);
                        sm_gx[w][g][2 * t] = g0;
                        sm_gx[w][g][2 * t + 1] = g1;
                        __syncwarp();
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int col = g + 31 - (n * 8 + 2 * t + c);
                                if ((col >> 3) == nt) {
                                    s[n][c] = __fmaf_rn(s[n][c], 0.08838834764831845f, sm_gx[w][g][col & 7]);
                                }
                            }
                        }
                        __syncwarp();
                        sm_gx[w][g][2 * t] = g2;
                        sm_gx[w][g][2 * t + 1] = g3;
                        __syncwarp();
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int col = (g + 8) + 31 - (n * 8 + 2 * t + c);
                                if ((col >> 3) == nt) {
                                    s[n][2 + c] = __fmaf_rn(s[n][2 + c], 0.08838834764831845f, sm_gx[w][g][col & 7]);
                                }
                            }
                        }
                        __syncwarp();
                    }
                } else {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            s[n][e] *= 0.08838834764831845f;
                        }
                    }
                }
            }
        }

        if (active) {
            const int g = lane >> 2;
            const int t = lane & 3;
            const int qr0 = wq * 16 + g;
            const int qr1 = qr0 + 8;
            const int q_live_cur = f_sm->meta.q_live;
            const bool vq0 = qr0 < q_live_cur;
            const bool vq1 = qr1 < q_live_cur;
            const int pos_q0 = q_base_pos + qr0;
            const int pos_q1 = q_base_pos + qr1;

            uint32_t valid_bits = 0u;
            float tmax0 = m0;
            float tmax1 = m1;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int pos_k = k_base + n * 8 + 2 * t + c;
                    if (!has_rel) {
                        s[n][c] *= 0.08838834764831845f;
                        s[n][2 + c] *= 0.08838834764831845f;
                    }
                    const bool v0 = vq0 && (pos_k < ke) && (pos_k <= pos_q0);
                    if (v0) {
                        valid_bits |= (1u << (n * 4 + c));
                        tmax0 = fmaxf(tmax0, s[n][c]);
                    }
                    const bool v1 = vq1 && (pos_k < ke) && (pos_k <= pos_q1);
                    if (v1) {
                        valid_bits |= (1u << (n * 4 + 2 + c));
                        tmax1 = fmaxf(tmax1, s[n][2 + c]);
                    }
                }
            }

            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

            if (tmax0 > m0) {
                const float alpha0 = ptx_exp(m0 - tmax0);
                l0 *= alpha0;
                #pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    o_acc[nd][0] *= alpha0;
                    o_acc[nd][1] *= alpha0;
                }
                m0 = tmax0;
            }
            if (tmax1 > m1) {
                const float alpha1 = ptx_exp(m1 - tmax1);
                l1 *= alpha1;
                #pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    o_acc[nd][2] *= alpha1;
                    o_acc[nd][3] *= alpha1;
                }
                m1 = tmax1;
            }

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n0 = 2 * j;
                const int n1 = n0 + 1;
                const float p00 = (valid_bits & (1u << (n0 * 4 + 0))) ? ptx_exp(s[n0][0] - m0) : 0.0f;
                const float p01 = (valid_bits & (1u << (n0 * 4 + 1))) ? ptx_exp(s[n0][1] - m0) : 0.0f;
                const float p02 = (valid_bits & (1u << (n0 * 4 + 2))) ? ptx_exp(s[n0][2] - m1) : 0.0f;
                const float p03 = (valid_bits & (1u << (n0 * 4 + 3))) ? ptx_exp(s[n0][3] - m1) : 0.0f;
                l0 += p00 + p01;
                l1 += p02 + p03;
                const unsigned pf0 = pack_f16x2_rn(p00, p01);
                const unsigned pf1 = pack_f16x2_rn(p02, p03);

                const float p10 = (valid_bits & (1u << (n1 * 4 + 0))) ? ptx_exp(s[n1][0] - m0) : 0.0f;
                const float p11 = (valid_bits & (1u << (n1 * 4 + 1))) ? ptx_exp(s[n1][1] - m0) : 0.0f;
                const float p12 = (valid_bits & (1u << (n1 * 4 + 2))) ? ptx_exp(s[n1][2] - m1) : 0.0f;
                const float p13 = (valid_bits & (1u << (n1 * 4 + 3))) ? ptx_exp(s[n1][3] - m1) : 0.0f;
                l0 += p10 + p11;
                l1 += p12 + p13;
                const unsigned pf2 = pack_f16x2_rn(p10, p11);
                const unsigned pf3 = pack_f16x2_rn(p12, p13);

                #pragma unroll
                for (int nd = 0; nd < 16; nd += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_trans_b16(
                        b0, b1, b2, b3,
                        &cur_kv.v[j * 16 + (lane & 15)][nd * 8 + (lane >> 4) * 8]);
                    mma_f16_m16n8k16(
                        o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                        pf0, pf1, pf2, pf3, b0, b1);
                    mma_f16_m16n8k16(
                        o_acc[nd + 1][0], o_acc[nd + 1][1], o_acc[nd + 1][2], o_acc[nd + 1][3],
                        pf0, pf1, pf2, pf3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);

    const int ep_w = tid >> 5;
    const int ep_lane = tid & 31;
    const int ep_gqa = ep_w / 5;
    const int ep_wq = ep_w - ep_gqa * 5;
    const int ep_h = static_cast<int>(blockIdx.y) * 3 + ep_gqa;
    const int ep_g = ep_lane >> 2;
    const int ep_t = ep_lane & 3;
    const int ep_qr0 = ep_wq * 16 + ep_g;
    const int ep_qr1 = ep_qr0 + 8;
    const int ep_q_cta = f_sm->meta.q_cta;
    const int ep_q_live = f_sm->meta.q_live;
    const size_t split_base = static_cast<size_t>(blockIdx.z) * static_cast<size_t>(f_sm->meta.B);
    uint32_t* ep_part_o = f_sm->meta.out_part_o;
    float2* ep_part_ml = f_sm->meta.out_part_ml;
    if (ep_qr0 < ep_q_live) {
        const float inv_split_l0 = (l0 > 0.0f) ? ptx_rcp(l0) : 0.0f;
        const size_t qh0 = (split_base + static_cast<size_t>(ep_q_cta + ep_qr0)) * 24u + ep_h;
        uint32_t* dst0 = ep_part_o + qh0 * 64u;
        #pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            dst0[nd * 4 + ep_t] = pack_f16x2_rn(o_acc[nd][0] * inv_split_l0, o_acc[nd][1] * inv_split_l0);
        }
        if (ep_t == 0) {
            ep_part_ml[qh0] = make_float2(m0, l0);
        }
    }
    if (ep_qr1 < ep_q_live) {
        const float inv_split_l1 = (l1 > 0.0f) ? ptx_rcp(l1) : 0.0f;
        const size_t qh1 = (split_base + static_cast<size_t>(ep_q_cta + ep_qr1)) * 24u + ep_h;
        uint32_t* dst1 = ep_part_o + qh1 * 64u;
        #pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            dst1[nd * 4 + ep_t] = pack_f16x2_rn(o_acc[nd][2] * inv_split_l1, o_acc[nd][3] * inv_split_l1);
        }
        if (ep_t == 0) {
            ep_part_ml[qh1] = make_float2(m1, l1);
        }
    }
}

// Online-Softmax Combine + Sigmoid Gate + `Q8_64` Quantizer (`Grid: (24, B)`, `Block: 64` = `2` warps, `1` warp per `64`-dim half!)
