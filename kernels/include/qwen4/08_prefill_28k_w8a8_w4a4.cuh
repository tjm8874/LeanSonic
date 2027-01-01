// ============================================================================
// Phase 12 (v2.12.0 / Issue #530): 16K/64K 28K+ tok/s Blackwell Prefill Suite
//   Pillar 1: Epilogue-Fused Block-128 INT8 + Persistent L2-Grouped Stream-K W8A8 Dense GEMM
//   Pillar 2: Persistent Expert-Major BM_tok=64 Direct W4A4 NVFP4 Grouped MoE
//   Pillar 3: Zero-hc_normed 8-Bit HC Chain + Fused block_inj + 2 CTAs/SM BN=128 + PDL
//   Pillar 4: 1-Stage-Ahead cp.async.cg KV-Prefetched QSA FlashAttn + Fast L2 Radix Top-512
//   Pillar 5: Zero-Copy GDN Chunk-64 (Fused V-Conv WY Prep + 128-CTA Full-SM WY Scan + Vec OutNorm)
// Clean-room design inspired by high-level ideas in jesdga95/basalt (MIT, CREDITS.md).
// ============================================================================

// ----------------------------------------------------------------------------
// P530-1a. Unpack Planar BlockQuant (`Q8`, `Q6`, `Q4`) into contiguous `INT8` (`[rows, cols]`)
// + `FP16` (`[rows, cols / 128]`) for zero-barrier pure `W8A8 INT8` Prefill GEMMs (`0-ULP` exact!).
// Grid: `(cols / 128, ceil(rows / 8))`, Block: `256` (`8` warps = `8` rows x `1` 128-col block).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_unpack_bq_to_i8(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_in,
    uint8_t* __restrict__ w_i8_out,
    uint16_t* __restrict__ w_sc_out,
    int rows,
    int cols,
    int out_sc_stride,
    int fmt) {
    q4_pdl_wait();
    using namespace q4_bq;
    const int cb = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= rows) return;
    const int n_cb = cols >> 7;
    const uint32_t pk4 = load_w4_i8(fmt, w_main, w_aux, static_cast<size_t>(r), cols, cb, lane);
    reinterpret_cast<uint32_t*>(w_i8_out + static_cast<size_t>(r) * static_cast<size_t>(cols) + cb * 128)[lane] = pk4;
    if (lane == 0 && w_sc_out != nullptr) {
        w_sc_out[static_cast<size_t>(r) * static_cast<size_t>(out_sc_stride) + cb] =
            w_sc_in[static_cast<size_t>(r) * static_cast<size_t>(n_cb) + cb];
    }
}

// ----------------------------------------------------------------------------
// P530-1a2. Startup GPU Block-128 `FP8 E4M3` Weight Quantizer (`[rows, cols]` BF16 ->
// contiguous `E4M3 [rows, cols]` + `FP16 [rows, out_sc_stride]`) for `581.8 TOP/s`
// `mxf8f6f4.block_scale` Prefill Tensor Core GEMMs (`0` Decode weight-bandwidth impact!).
// Grid: `(cols / 128, ceil(rows / 8))`, Block: `256` (`8` warps = `8` rows x `1` 128-col block).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_quant_bf16_to_e4m3(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_e4m3_out,
    uint16_t* __restrict__ w_sc_out,
    int rows,
    int cols,
    int out_sc_stride) {
    const int cb = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= rows) return;

    const uint2 u2 = reinterpret_cast<const uint2*>(
        w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols) + cb * 128)[lane];
    const float v0 = bf16_to_f32(static_cast<uint16_t>(u2.x & 0xFFFFu));
    const float v1 = bf16_to_f32(static_cast<uint16_t>(u2.x >> 16));
    const float v2 = bf16_to_f32(static_cast<uint16_t>(u2.y & 0xFFFFu));
    const float v3 = bf16_to_f32(static_cast<uint16_t>(u2.y >> 16));

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const uint16_t sc_h = f32_to_f16((amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f);
    const float sc_eff = f16_to_f32(sc_h);
    float inv = 0.0f;
    if (amax > 1e-12f && sc_eff > 0.0f) {
        const float r0 = ptx_rcp(sc_eff);
        inv = fmaf(fmaf(-sc_eff, r0, 1.0f), r0, r0);
    }
    const uint32_t pk4 = q4_pack_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    reinterpret_cast<uint32_t*>(
        w_e4m3_out + static_cast<size_t>(r) * static_cast<size_t>(cols) + cb * 128)[lane] = pk4;
    if (lane == 0 && w_sc_out != nullptr) {
        w_sc_out[static_cast<size_t>(r) * static_cast<size_t>(out_sc_stride) + cb] = sc_h;
    }
}

// ----------------------------------------------------------------------------
// P530-1b. Persistent-CTA L2-Grouped (`GROUP_M = 4`) + Shape-Only `Split-K`
// Dual-Mode `W8A8 FP8` (`mxf8f6f4` `581.8 TOP/s`, `post_op & 0x100`) / `INT8` (`mma.s8`)
// Tensor Core Prefill GEMM.
// - `BM = 128, BN = 128, BK_STAGE = 64` (`34.00 KiB` 2-stage `cp.async.cg` SMEM -> `2 CTAs/SM` = `16 warps/SM`, `1` barrier/stage, `0` `part` reg array!).
// - Multi-split output routing `(y0..y3, n0..n3)` (`n_i % 128 == 0`) and shape-only `split_k` (`1` or `4`) for `0-ULP` chunk-width & cross-SKU invariance.
// Grid: `(persistent_ctas, 1)`, Block: `256` (`4` M-warps of `32` x `2` N-warps of `64`).
// ----------------------------------------------------------------------------
// P530-1b. Persistent-CTA L2-Grouped (`GROUP_M = 4`) + Shape-Only `Split-K`
// `16 warps/SM` (`Block = 512`, `1 CTA/SM` inside `64 KiB` carveout -> `64 KiB` L1 intact!)
// `BM = 128, BN = 128` `3`-Stage `cp.async.cg` Tensor Core Prefill GEMM!
// - `51,200 B` (`50.00 KiB <= 63 KiB`) 3-stage `sA[3][128][16]` + `sB[3][128][16]` -> `16 warps/SM`,
//   `-33%` L2->SMEM bytes/FLOP, `64 KiB` L1 cache intact, and `u.s_ep[64][128]` contiguous `float4`/`BF16` stores!
// Grid: `(persistent_ctas, 1)`, Block: `512`.
template <bool kIsFp8>
__device__ __forceinline__ void q4_pf_streamk_gemm_impl(
    const uint8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc_f16,
    const uint32_t* __restrict__ x_q_u32,
    const float* __restrict__ x_sc,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M,
    int K,
    int n0,
    int n1,
    int n2,
    int n3,
    int split_k,
    int post_op) {
    using namespace q4_bq;
    q4_pdl_wait();
    const int base_po = post_op & 0xFF;
    const bool out_bf16 = (split_k == 1) && ((post_op & 0x200) != 0);
    const int N_tot = n0 + n1 + n2 + n3;
    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = N_tot >> 7;
    const int mn_tiles = num_m_tiles * num_n_tiles;
    const int total_jobs = split_k * mn_tiles;
    if (total_jobs <= 0) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;           // 0..7 (`Block = 256`, `255` reg cap -> `0` spills!)
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 64;     // 0, 64 (`BM = 128`, `2` M-warps x `64`)
    const int wn = (warp & 3) * 32;      // 0, 32, 64, 96 (`BN = 128`, `4` N-warps x `32`)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int n_cb_tot = K >> 7;
    const int cb_per_split = n_cb_tot / split_k;
    const bool async_wsc = ((n_cb_tot & 1) == 0);

    union StreamKDynSmem {
        struct {
            uint32_t sA[2][128][32];     // 32,768 B (2-stage `BK=128`, `128 B` zero-conflict swizzle!)
            uint32_t sB[2][128][32];     // 32,768 B (2-stage `BK=128`, `128 B` zero-conflict swizzle!)
            float s_xsc[2][128];         //  1,024 B
            uint32_t s_wsc_u32[2][128];  //  1,024 B (`67,584 B = 66.00 KiB <= 99 KiB`, `-50%` barriers!)
        } g;
        float s_ep[64][128];             // 32,768 B (`<= 67,584 B` -> `0 B` extra SMEM!)
    };
    extern __shared__ uint4 dyn_sk_u128[];
    StreamKDynSmem& u = *reinterpret_cast<StreamKDynSmem*>(dyn_sk_u128);

    const int ld_r0 = tid >> 3;          // 0..31
    const int ld_c8 = tid & 7;           // 0..7 (`8 * 16 B = 128 B = BK`)
    const int ld_swz = (ld_c8 ^ (ld_r0 & 7)) * 4;

    for (int job = static_cast<int>(blockIdx.x); job < total_jobs; job += static_cast<int>(gridDim.x)) {
        const int sk = job / mn_tiles;
        const int mn_id = job - sk * mn_tiles;
        const int group_size = 8 * num_n_tiles;
        const int group_id = mn_id / group_size;
        const int first_m = group_id * 8;
        const int group_m = (num_m_tiles - first_m < 8) ? (num_m_tiles - first_m) : 8;
        const int in_group = mn_id - group_id * group_size;
        const int tile_m = first_m + (in_group % group_m);
        const int tile_n = in_group / group_m;

        const int bm = tile_m * 128;
        const int bn = tile_n * 128;
        const int cb_base = sk * cb_per_split;
        const int gm0 = (bm + ld_r0 < M) ? (bm + ld_r0) : (M - 1);
        const int gm1 = (bm + ld_r0 + 32 < M) ? (bm + ld_r0 + 32) : (M - 1);
        const int gm2 = (bm + ld_r0 + 64 < M) ? (bm + ld_r0 + 64) : (M - 1);
        const int gm3 = (bm + ld_r0 + 96 < M) ? (bm + ld_r0 + 96) : (M - 1);

        const size_t x_stride = static_cast<size_t>(K >> 2);
        const size_t w_stride = static_cast<size_t>(K);
        const uint32_t* x_b0 = x_q_u32 + static_cast<size_t>(gm0) * x_stride + ld_c8 * 4;
        const uint32_t* x_b1 = x_q_u32 + static_cast<size_t>(gm1) * x_stride + ld_c8 * 4;
        const uint32_t* x_b2 = x_q_u32 + static_cast<size_t>(gm2) * x_stride + ld_c8 * 4;
        const uint32_t* x_b3 = x_q_u32 + static_cast<size_t>(gm3) * x_stride + ld_c8 * 4;
        const uint8_t* w_b0 = w_i8 + static_cast<size_t>(bn + ld_r0) * w_stride + ld_c8 * 16;
        const uint8_t* w_b1 = w_i8 + static_cast<size_t>(bn + ld_r0 + 32) * w_stride + ld_c8 * 16;
        const uint8_t* w_b2 = w_i8 + static_cast<size_t>(bn + ld_r0 + 64) * w_stride + ld_c8 * 16;
        const uint8_t* w_b3 = w_i8 + static_cast<size_t>(bn + ld_r0 + 96) * w_stride + ld_c8 * 16;

        float acc[4][4][4] = {};

        auto stage_load = [&](int stg, int cb_loc) __attribute__((always_inline)) {
            const int cb = cb_base + cb_loc;
            const size_t x_off = static_cast<size_t>(cb) * 32u;
            const size_t w_off = static_cast<size_t>(cb) * 128u;
            q4_cp_async_16B(&u.g.sA[stg][ld_r0][ld_swz],      x_b0 + x_off);
            q4_cp_async_16B(&u.g.sA[stg][ld_r0 + 32][ld_swz], x_b1 + x_off);
            q4_cp_async_16B(&u.g.sA[stg][ld_r0 + 64][ld_swz], x_b2 + x_off);
            q4_cp_async_16B(&u.g.sA[stg][ld_r0 + 96][ld_swz], x_b3 + x_off);
            q4_cp_async_16B(&u.g.sB[stg][ld_r0][ld_swz],      w_b0 + w_off);
            q4_cp_async_16B(&u.g.sB[stg][ld_r0 + 32][ld_swz], w_b1 + w_off);
            q4_cp_async_16B(&u.g.sB[stg][ld_r0 + 64][ld_swz], w_b2 + w_off);
            q4_cp_async_16B(&u.g.sB[stg][ld_r0 + 96][ld_swz], w_b3 + w_off);
            if (tid < 128) {
                const int gm = (bm + tid < M) ? (bm + tid) : (M - 1);
                q4_mxf4::cp_async4_ca(
                    reinterpret_cast<uint32_t*>(&u.g.s_xsc[stg][tid]),
                    reinterpret_cast<const uint32_t*>(x_sc + static_cast<size_t>(gm) * static_cast<size_t>(n_cb_tot) + cb));
            } else {
                const int rn = tid - 128;
                if (async_wsc) {
                    q4_mxf4::cp_async4_ca(
                        &u.g.s_wsc_u32[stg][rn],
                        reinterpret_cast<const uint32_t*>(
                            w_sc_f16 + static_cast<size_t>(bn + rn) * static_cast<size_t>(n_cb_tot) + (cb & ~1)));
                } else {
                    u.g.s_wsc_u32[stg][rn] = static_cast<uint32_t>(
                        w_sc_f16[static_cast<size_t>(bn + rn) * static_cast<size_t>(n_cb_tot) + cb]);
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        };

        stage_load(0, 0);
        for (int cb_loc = 0; cb_loc < cb_per_split; ++cb_loc) {
            const int cur = cb_loc & 1;
            const int wsc_shift = (async_wsc && (((cb_base + cb_loc) & 1) != 0)) ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
            __syncthreads();
            if (cb_loc + 1 < cb_per_split) {
                stage_load(cur ^ 1, cb_loc + 1);
            }

            uint32_t a_reg[4][4];
            uint32_t b_reg[2][4];
            auto load_kk = [&](int kk) __attribute__((always_inline)) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const int ar = wm + im * 16 + (lane & 15);
                    q4_ldmatrix_x4_b16(
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                        &u.g.sA[cur][ar][(ac8 ^ (ar & 7)) * 4]);
                }
                #pragma unroll
                for (int ip = 0; ip < 2; ++ip) {
                    const int br = wn + ip * 16 + ((lane >> 4) * 8) + (lane & 7);
                    q4_ldmatrix_x4_b16(
                        b_reg[ip][0], b_reg[ip][1], b_reg[ip][2], b_reg[ip][3],
                        &u.g.sB[cur][br][(bc8 ^ (br & 7)) * 4]);
                }
            };

            if constexpr (kIsFp8) {
                float f_blk[4][4][4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    load_kk(kk);
                    #pragma unroll
                    for (int ip = 0; ip < 2; ++ip) {
                        const int in = ip * 2;
                        #pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            mma_fp8_tc(
                                f_blk[im][in][0], f_blk[im][in][1], f_blk[im][in][2], f_blk[im][in][3],
                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                b_reg[ip][0], b_reg[ip][1]);
                            mma_fp8_tc(
                                f_blk[im][in + 1][0], f_blk[im][in + 1][1], f_blk[im][in + 1][2], f_blk[im][in + 1][3],
                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                b_reg[ip][2], b_reg[ip][3]);
                        }
                    }
                }
                float sx0[4], sx1[4];
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    sx0[im] = u.g.s_xsc[cur][wm + im * 16 + gid];
                    sx1[im] = u.g.s_xsc[cur][wm + im * 16 + gid + 8];
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    const float sw0 = f16_to_f32(static_cast<uint16_t>(u.g.s_wsc_u32[cur][c0] >> wsc_shift));
                    const float sw1 = f16_to_f32(static_cast<uint16_t>(u.g.s_wsc_u32[cur][c0 + 1] >> wsc_shift));
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        acc[im][in][0] = fmaf(f_blk[im][in][0], sw0 * sx0[im], acc[im][in][0]);
                        acc[im][in][1] = fmaf(f_blk[im][in][1], sw1 * sx0[im], acc[im][in][1]);
                        acc[im][in][2] = fmaf(f_blk[im][in][2], sw0 * sx1[im], acc[im][in][2]);
                        acc[im][in][3] = fmaf(f_blk[im][in][3], sw1 * sx1[im], acc[im][in][3]);
                    }
                }
            } else {
                int32_t d_blk[4][4][4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    load_kk(kk);
                    #pragma unroll
                    for (int ip = 0; ip < 2; ++ip) {
                        const int in = ip * 2;
                        #pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            q4_mma_m16n8k32_s8(
                                d_blk[im][in][0], d_blk[im][in][1], d_blk[im][in][2], d_blk[im][in][3],
                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                b_reg[ip][0], b_reg[ip][1]);
                            q4_mma_m16n8k32_s8(
                                d_blk[im][in + 1][0], d_blk[im][in + 1][1], d_blk[im][in + 1][2], d_blk[im][in + 1][3],
                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                b_reg[ip][2], b_reg[ip][3]);
                        }
                    }
                }
                float sx0[4], sx1[4];
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    sx0[im] = u.g.s_xsc[cur][wm + im * 16 + gid];
                    sx1[im] = u.g.s_xsc[cur][wm + im * 16 + gid + 8];
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    const float sw0 = f16_to_f32(static_cast<uint16_t>(u.g.s_wsc_u32[cur][c0] >> wsc_shift));
                    const float sw1 = f16_to_f32(static_cast<uint16_t>(u.g.s_wsc_u32[cur][c0 + 1] >> wsc_shift));
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        acc[im][in][0] = fmaf(static_cast<float>(d_blk[im][in][0]), sw0 * sx0[im], acc[im][in][0]);
                        acc[im][in][1] = fmaf(static_cast<float>(d_blk[im][in][1]), sw1 * sx0[im], acc[im][in][1]);
                        acc[im][in][2] = fmaf(static_cast<float>(d_blk[im][in][2]), sw0 * sx1[im], acc[im][in][2]);
                        acc[im][in][3] = fmaf(static_cast<float>(d_blk[im][in][3]), sw1 * sx1[im], acc[im][in][3]);
                    }
                }
            }
        }
        __syncthreads();

        float* y_dst = y0;
        int n_stride = ((post_op & 0x400) != 0) ? 8192 : n0;
        int col_off = bn;
        if (split_k > 1) {
            y_dst = y0 + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(n0);
        } else if (bn >= n0) {
            if (bn < n0 + n1) {
                y_dst = y1;
                n_stride = n1;
                col_off = bn - n0;
            } else if (bn < n0 + n1 + n2) {
                y_dst = y2;
                n_stride = n2;
                col_off = bn - (n0 + n1);
            } else {
                y_dst = y3;
                n_stride = n3;
                col_off = bn - (n0 + n1 + n2);
            }
        }
        const int eff_po = (split_k > 1) ? 0 : base_po;
        #pragma unroll
        for (int pass64 = 0; pass64 < 2; ++pass64) {
            const int m_half = pass64 * 64;
            if (bm + m_half >= M) break;
            if ((warp >> 2) == pass64) {
                if (eff_po == 0) {
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        const int r0 = im * 16 + gid;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            const int c_loc = wn + in * 8 + tid4 * 2;
                            u.s_ep[r0][c_loc + 0] = acc[im][in][0];
                            u.s_ep[r0][c_loc + 1] = acc[im][in][1];
                            u.s_ep[r1][c_loc + 0] = acc[im][in][2];
                            u.s_ep[r1][c_loc + 1] = acc[im][in][3];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        const int r0 = im * 16 + gid;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            const int c_loc = wn + in * 8 + tid4 * 2;
                            u.s_ep[r0][c_loc + 0] = apply_post_op(acc[im][in][0], eff_po);
                            u.s_ep[r0][c_loc + 1] = apply_post_op(acc[im][in][1], eff_po);
                            u.s_ep[r1][c_loc + 0] = apply_post_op(acc[im][in][2], eff_po);
                            u.s_ep[r1][c_loc + 1] = apply_post_op(acc[im][in][3], eff_po);
                        }
                    }
                }
            }
            __syncthreads();
            if (!out_bf16) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int r_loc = s * 8 + warp;
                    const int gm = bm + m_half + r_loc;
                    if (gm < M) {
                        reinterpret_cast<float4*>(
                            y_dst + static_cast<size_t>(gm) * static_cast<size_t>(n_stride) + col_off)[lane] =
                            reinterpret_cast<const float4*>(u.s_ep[r_loc])[lane];
                    }
                }
            } else {
                uint16_t* y_bf16 = reinterpret_cast<uint16_t*>(y_dst);
                const int r_sub = lane >> 4;
                const int c8 = lane & 15;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r_loc = s * 16 + warp * 2 + r_sub;
                    const int gm = bm + m_half + r_loc;
                    if (gm < M) {
                        const float4 yv0 = reinterpret_cast<const float4*>(u.s_ep[r_loc])[c8 * 2 + 0];
                        const float4 yv1 = reinterpret_cast<const float4*>(u.s_ep[r_loc])[c8 * 2 + 1];
                        reinterpret_cast<uint4*>(
                            y_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(n_stride) + col_off)[c8] =
                            make_uint4(
                                q4_pack_bf16x2(yv0.x, yv0.y),
                                q4_pack_bf16x2(yv0.z, yv0.w),
                                q4_pack_bf16x2(yv1.x, yv1.y),
                                q4_pack_bf16x2(yv1.z, yv1.w));
                    }
                }
            }
            __syncthreads();
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_fp8_streamk_gemm(
    const uint8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc_f16,
    const uint32_t* __restrict__ x_q_u32,
    const float* __restrict__ x_sc,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M, int K, int n0, int n1, int n2, int n3, int split_k, int post_op) {
    q4_pf_streamk_gemm_impl<true>(w_i8, w_sc_f16, x_q_u32, x_sc, y0, y1, y2, y3, M, K, n0, n1, n2, n3, split_k, post_op);
}

extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_w8a8_streamk_gemm(
    const uint8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc_f16,
    const uint32_t* __restrict__ x_q_u32,
    const float* __restrict__ x_sc,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M, int K, int n0, int n1, int n2, int n3, int split_k, int post_op) {
    q4_pf_streamk_gemm_impl<false>(w_i8, w_sc_f16, x_q_u32, x_sc, y0, y1, y2, y3, M, K, n0, n1, n2, n3, split_k, post_op);
}

// ----------------------------------------------------------------------------
// P630-1a. Persistent-CTA L2-Grouped (`GROUP_M = 8`) Selective Dense `W4A4 NVFP4`
// (`mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`, `4,096 FLOP/SM/clk` = `2x` FP8!)
// - `BM = 128, BN = 128, BK = 128`, 2-stage `cp.async.cg`, `Block = 512` (`16 warps/SM`).
// - `37,888 B` (`37.00 KiB <= 48 KiB`) SMEM -> `64 KiB` L1 cache 100% intact (NO `100 KiB` cliff!).
// - Supports strided `y0` (`y0_stride`, `y0_col_off` for GDN `in_proj_v`) + optional `y1` (`in_proj_z` / `shared_up`),
//   `BF16` (`post_op & 0x200`) / `FP32` `STG.128` epilogue, and `post_op & 0x400` accumulate-add for 2-term mode.
// Grid: `(persistent_ctas, 1)`, Block: `512`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_nvfp4_streamk_gemm(
    const uint4* __restrict__ w_codes_u128,   // [N_tot, K / 32]
    const uint2* __restrict__ w_sc_u64,       // [N_tot, K / 128]
    const float* __restrict__ w_gs,           // [N_tot]
    const uint4* __restrict__ x_codes_u128,   // [M, K / 32]
    const uint2* __restrict__ x_sc_u64,       // [M, K / 128]
    const float* __restrict__ x_gs,           // [M]
    float* __restrict__ y0,
    float* __restrict__ y1,
    int M,
    int K,
    int n0,
    int y0_stride,
    int y0_col_off,
    int n1,
    int post_op) {
    using namespace q4_mxf4;
    q4_pdl_wait();
    const bool out_bf16 = (post_op & 0x200) != 0;
    const bool accum_add = (post_op & 0x400) != 0;
    const int N_tot = n0 + n1;
    const int num_m_tiles = (M + 127) >> 7;
    const int num_n_tiles = N_tot >> 7;
    const int mn_tiles = num_m_tiles * num_n_tiles;
    if (mn_tiles <= 0) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..255 (`Block = 256`, `255` reg cap -> `0` spills!)
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int wn_w = warp >> 1;                    // 0..3 (`4` N-warps x `32` = `128`)
    const int wm_w = warp & 1;                     // 0..1 (`2` M-warps x `64` = `128`)
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    const int k_u128 = K >> 5;                     // K / 32
    const int k_stages = K >> 7;                   // K / 128

    union Nvfp4DenseSmem {
        struct {
            uint4 sW[3][128][4];                   // 24,576 B (3-stage `BK=128`, `cp.async.wait_group 1`!)
            uint4 sX[3][128][4];                   // 24,576 B
            uint2 sWsc[3][128];                    //  3,072 B
            uint2 sXsc[3][128];                    //  3,072 B (`55,296 B` dyn + `1,024 B` static = `56.0 KiB <= 64 KiB`!)
        } g;
        float s_ep[64][128];                       // 32,768 B (`<= 55,296 B`)
    };
    extern __shared__ uint4 dyn_nvfp4_u128[];
    Nvfp4DenseSmem& u = *reinterpret_cast<Nvfp4DenseSmem*>(dyn_nvfp4_u128);
    __shared__ float s_wgs[128];                   //    512 B
    __shared__ float s_xgs[128];                   //    512 B

    const int ld_r0 = tid >> 2;                    // 0..63
    const int ld_r1 = ld_r0 + 64;                  // 64..127
    const int ld_q = tid & 3;                      // 0..3
    const int ld_swz = ld_q ^ ((ld_r0 >> 1) & 3);

    for (int job = static_cast<int>(blockIdx.x); job < mn_tiles; job += static_cast<int>(gridDim.x)) {
        const int group_size = 8 * num_n_tiles;
        const int group_id = job / group_size;
        const int first_m = group_id * 8;
        const int group_m = (num_m_tiles - first_m < 8) ? (num_m_tiles - first_m) : 8;
        const int in_group = job - group_id * group_size;
        const int tile_m = first_m + (in_group % group_m);
        const int tile_n = in_group / group_m;

        const int bm = tile_m * 128;
        const int bn = tile_n * 128;
        const int gm_ld0 = (bm + ld_r0 < M) ? (bm + ld_r0) : (M - 1);
        const int gm_ld1 = (bm + ld_r1 < M) ? (bm + ld_r1) : (M - 1);
        const uint4* w_p0 = w_codes_u128 + static_cast<size_t>(bn + ld_r0) * static_cast<size_t>(k_u128) + ld_q;
        const uint4* w_p1 = w_codes_u128 + static_cast<size_t>(bn + ld_r1) * static_cast<size_t>(k_u128) + ld_q;
        const uint4* x_p0 = x_codes_u128 + static_cast<size_t>(gm_ld0) * static_cast<size_t>(k_u128) + ld_q;
        const uint4* x_p1 = x_codes_u128 + static_cast<size_t>(gm_ld1) * static_cast<size_t>(k_u128) + ld_q;
        const int rm_sc = (tid >= 128) ? (tid - 128) : 0;
        const int gm_sc = (bm + rm_sc < M) ? (bm + rm_sc) : (M - 1);
        const uint2* wsc_p = w_sc_u64 + static_cast<size_t>(bn + (tid & 127)) * static_cast<size_t>(k_stages);
        const uint2* xsc_p = x_sc_u64 + static_cast<size_t>(gm_sc) * static_cast<size_t>(k_stages);

        if (tid < 128) {
            s_wgs[tid] = w_gs[bn + tid];
        } else {
            s_xgs[rm_sc] = x_gs[gm_sc];
        }

        float acc[2][8][4] = {};

        auto stage_load = [&](int stg, int ks128) __attribute__((always_inline)) {
            q4_cp_async_16B(&u.g.sW[stg][ld_r0][ld_swz], w_p0 + ks128 * 4);
            q4_cp_async_16B(&u.g.sW[stg][ld_r1][ld_swz], w_p1 + ks128 * 4);
            q4_cp_async_16B(&u.g.sX[stg][ld_r0][ld_swz], x_p0 + ks128 * 4);
            q4_cp_async_16B(&u.g.sX[stg][ld_r1][ld_swz], x_p1 + ks128 * 4);
            if (tid < 128) {
                cp_async8_ca_pred(&u.g.sWsc[stg][tid], wsc_p + ks128, true);
            } else {
                cp_async8_ca_pred(&u.g.sXsc[stg][rm_sc], xsc_p + ks128, true);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        };

        stage_load(0, 0);
        if (k_stages > 1) {
            stage_load(1, 1);
        }
        int stg_cur = 0;
        for (int ks128 = 0; ks128 < k_stages; ++ks128) {
            const int cur = stg_cur;
            stg_cur = (stg_cur == 2) ? 0 : (stg_cur + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if (ks128 + 1 < k_stages) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_all;\n" ::: "memory");
            }
#endif
            // Issue #757 Lever 8: Zero-barrier in-place UE4M3 scale sanitization once per stage!
            if (tid < 128) {
                const uint2 v = u.g.sWsc[cur][tid];
                u.g.sWsc[cur][tid] = make_uint2(sanitize_ue4m3x4(v.x), sanitize_ue4m3x4(v.y));
            } else {
                const uint2 v = u.g.sXsc[cur][rm_sc];
                u.g.sXsc[cur][rm_sc] = make_uint2(sanitize_ue4m3x4(v.x), sanitize_ue4m3x4(v.y));
            }
            __syncthreads();
            if (ks128 + 2 < k_stages) {
                const int stg_nxt = (stg_cur == 2) ? 0 : (stg_cur + 1);
                stage_load(stg_nxt, ks128 + 2);
            }

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t wa[2][4];
                uint32_t wsfa[2];
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int r_base = wn_w * 32 + in * 16;
                    const int lr_w = r_base + (lane & 15);
                    const int col_w = (sub * 2 + (lane >> 4)) ^ ((lr_w >> 1) & 3);
                    q4_ldmatrix_x4_b16(wa[in][0], wa[in][1], wa[in][2], wa[in][3], &u.g.sW[cur][lr_w][col_w]);
                    wsfa[in] = (sub == 0) ? u.g.sWsc[cur][r_base + sfa_row].x : u.g.sWsc[cur][r_base + sfa_row].y;
                }
                #pragma unroll
                for (int im = 0; im < 8; im += 2) {
                    const int x_b0 = wm_w * 64 + im * 8;
                    const int lr_x = x_b0 + (lane & 7) + ((lane >> 4) << 3);
                    const int col_x = (sub * 2 + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                    uint32_t b00, b01, b10, b11;
                    q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.g.sX[cur][lr_x][col_x]);
                    const uint32_t sfb0 = (sub == 0) ? u.g.sXsc[cur][x_b0 + g].x : u.g.sXsc[cur][x_b0 + g].y;
                    const uint32_t sfb1 = (sub == 0) ? u.g.sXsc[cur][x_b0 + 8 + g].x : u.g.sXsc[cur][x_b0 + 8 + g].y;
                    #pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        mma_nvfp4_sm120_m16n8k64(acc[in][im],     wa[in][0], wa[in][1], wa[in][2], wa[in][3], b00, b01, wsfa[in], sfb0);
                        mma_nvfp4_sm120_m16n8k64(acc[in][im + 1], wa[in][0], wa[in][1], wa[in][2], wa[in][3], b10, b11, wsfa[in], sfb1);
                    }
                }
            }
        }
        __syncthreads();

        float* y_dst = (bn < n0) ? y0 : y1;
        const int n_stride = (bn < n0) ? y0_stride : n1;
        const int col_off = (bn < n0) ? (y0_col_off + bn) : (bn - n0);

        #pragma unroll
        for (int pass64 = 0; pass64 < 2; ++pass64) {
            const int m_half = pass64 * 64;
            if (bm + m_half >= M) break;
            if (wm_w == pass64) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int n_loc0 = wn_w * 32 + in * 16 + g;
                    const int n_loc1 = n_loc0 + 8;
                    const float wg0 = s_wgs[n_loc0];
                    const float wg1 = s_wgs[n_loc1];
                    #pragma unroll
                    for (int im = 0; im < 8; ++im) {
                        const int m_loc0 = im * 8 + t * 2;
                        const int m_loc1 = m_loc0 + 1;
                        const float xg0 = s_xgs[m_half + m_loc0];
                        const float xg1 = s_xgs[m_half + m_loc1];
                        u.s_ep[m_loc0][n_loc0] = acc[in][im][0] * (wg0 * xg0);
                        u.s_ep[m_loc1][n_loc0] = acc[in][im][1] * (wg0 * xg1);
                        u.s_ep[m_loc0][n_loc1] = acc[in][im][2] * (wg1 * xg0);
                        u.s_ep[m_loc1][n_loc1] = acc[in][im][3] * (wg1 * xg1);
                    }
                }
            }
            __syncthreads();
            if (!out_bf16) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int r_loc = s * 8 + warp;
                    const int gm = bm + m_half + r_loc;
                    if (gm < M) {
                        float4* dst4 = reinterpret_cast<float4*>(
                            y_dst + static_cast<size_t>(gm) * static_cast<size_t>(n_stride) + col_off) + lane;
                        float4 v = reinterpret_cast<const float4*>(u.s_ep[r_loc])[lane];
                        if (accum_add) {
                            const float4 prev = *dst4;
                            v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
                        }
                        *dst4 = v;
                    }
                }
            } else {
                uint16_t* y_bf16 = reinterpret_cast<uint16_t*>(y_dst);
                const int r_sub = lane >> 4;
                const int c8 = lane & 15;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r_loc = s * 16 + warp * 2 + r_sub;
                    const int gm = bm + m_half + r_loc;
                    if (gm < M) {
                        float4 yv0 = reinterpret_cast<const float4*>(u.s_ep[r_loc])[c8 * 2 + 0];
                        float4 yv1 = reinterpret_cast<const float4*>(u.s_ep[r_loc])[c8 * 2 + 1];
                        uint4* dst_u4 = reinterpret_cast<uint4*>(
                            y_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(n_stride) + col_off) + c8;
                        if (accum_add) {
                            const uint4 prev = *dst_u4;
                            yv0.x += bf16_to_f32(prev.x & 0xFFFFu); yv0.y += bf16_to_f32(prev.x >> 16);
                            yv0.z += bf16_to_f32(prev.y & 0xFFFFu); yv0.w += bf16_to_f32(prev.y >> 16);
                            yv1.x += bf16_to_f32(prev.z & 0xFFFFu); yv1.y += bf16_to_f32(prev.z >> 16);
                            yv1.z += bf16_to_f32(prev.w & 0xFFFFu); yv1.w += bf16_to_f32(prev.w >> 16);
                        }
                        *dst_u4 = make_uint4(
                            q4_pack_bf16x2(yv0.x, yv0.y),
                            q4_pack_bf16x2(yv0.z, yv0.w),
                            q4_pack_bf16x2(yv1.x, yv1.y),
                            q4_pack_bf16x2(yv1.z, yv1.w));
                    }
                }
            }
            __syncthreads();
        }
    }
    q4_pdl_trigger();
}

// ----------------------------------------------------------------------------
// P530-1c. Fused `Shared Gate [512, 2048]` + `Shared Up [512, 2048]` + `SwiGLU`
// + Direct `Block-128 INT8` (`sh_mid_q8 [M, 512]`, `sh_mid_sc [M, 4]`) Epilogue!
// Eliminates `pf_sh_g`, `pf_sh_u`, `pf_sh_mid` DRAM buffers and `q4_pf_shared_swiglu`!
// Tile: `BM = 32, BN = 128, BK = 128` (`21.13 KiB` SMEM -> `2 CTAs/SM` inside `64 KiB` carveout, `0` `part` regs!).
// Grid: `(4, ceil(M / 32))`, Block: `256` (`8` warps = `2` M-warps of `16` x `4` N-warps of `32`).
// ----------------------------------------------------------------------------
// Issue #757 Lever 11A: `BM = 128, BN = 128, BK = 128` 100%-overlapped 2-stage `cp.async`
// Shared Gate+Up+SwiGLU+Quant (`Block = 256`, `68,608 B` dyn SMEM, `255` reg cap -> `STACK: 0`, `100% 0-ULP`!).
// Cuts global `wg`/`wu` weight loads 4x vs `BM = 32` and hides BOTH `wu` and next-`cb` `sA+wg` behind 64 QMMAs!
// Grid: `(4, ceil(M / 128))`, Block: `256`.
template <bool kFp8>
__device__ __forceinline__ void q4_pf_shared_gate_up_swiglu_w8a8_impl(
    const uint8_t* __restrict__ wg_i8,      // [512, 2048]
    const uint16_t* __restrict__ wg_sc_f16, // [512, 16]
    const uint8_t* __restrict__ wu_i8,      // [512, 2048]
    const uint16_t* __restrict__ wu_sc_f16, // [512, 16]
    const uint32_t* __restrict__ x_q_u32,   // [M, 512]
    const float* __restrict__ x_sc,         // [M, 16]
    uint32_t* __restrict__ mid_q_out,       // [M, 128] (`int8x4` or `e4m3x4`)
    float* __restrict__ mid_sc_out,         // [M, 4]
    int M,
    int eff_out_qfmt) {
    using namespace q4_bq;
    const int cb_out = static_cast<int>(blockIdx.x); // 0..3 (`128` cols per CTA)
    const int bn = cb_out * 128;
    const int bm = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);   // 0..255
    const int warp = tid >> 5;                       // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;                 // 0, 32 (`2` M-warps x `32` = `64`)
    const int wn = (warp & 3) * 32;                  // 0, 32, 64, 96 (`4` N-warps x `32` = `128`)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    union ShDynSmem {
        struct {
            uint32_t sA[2][64][32];         // 16,384 B (2-stage `BM=64, BK=128`)
            uint32_t sB[2][128][32];        // 32,768 B (`sB[0]` = `wg`, `sB[1]` = `wu`)
            float s_xsc[2][64];             //    512 B
            float s_wsc_g[2][128];          //  1,024 B
            float s_wsc_u[2][128];          //  1,024 B (`51,712 B = 50.50 KiB <= 64 KiB`!)
        } g;
        float s_ep[64][128];                // 32,768 B (`<= 51,712 B`, single pass!)
    };
    extern __shared__ uint4 dyn_sh_u128[];
    ShDynSmem& u = *reinterpret_cast<ShDynSmem*>(dyn_sh_u128);

    const int ld_r0 = tid >> 3;             // 0..31
    const int ld_c8 = tid & 7;              // 0..7
    const int ld_swz = (ld_c8 ^ (ld_r0 & 7)) * 4;
    const int gm0 = (bm + ld_r0 < M) ? (bm + ld_r0) : (M - 1);
    const int gm1 = (bm + ld_r0 + 32 < M) ? (bm + ld_r0 + 32) : (M - 1);

    auto issue_a_wg = [&](int stg, int cb) __attribute__((always_inline)) {
        q4_cp_async_16B(&u.g.sA[stg][ld_r0][ld_swz],      x_q_u32 + static_cast<size_t>(gm0) * 512u + cb * 32 + ld_c8 * 4);
        q4_cp_async_16B(&u.g.sA[stg][ld_r0 + 32][ld_swz], x_q_u32 + static_cast<size_t>(gm1) * 512u + cb * 32 + ld_c8 * 4);
        q4_cp_async_16B(&u.g.sB[0][ld_r0][ld_swz],        wg_i8 + static_cast<size_t>(bn + ld_r0) * 2048u + cb * 128 + ld_c8 * 16);
        q4_cp_async_16B(&u.g.sB[0][ld_r0 + 32][ld_swz],   wg_i8 + static_cast<size_t>(bn + ld_r0 + 32) * 2048u + cb * 128 + ld_c8 * 16);
        q4_cp_async_16B(&u.g.sB[0][ld_r0 + 64][ld_swz],   wg_i8 + static_cast<size_t>(bn + ld_r0 + 64) * 2048u + cb * 128 + ld_c8 * 16);
        q4_cp_async_16B(&u.g.sB[0][ld_r0 + 96][ld_swz],   wg_i8 + static_cast<size_t>(bn + ld_r0 + 96) * 2048u + cb * 128 + ld_c8 * 16);
        if (tid < 64) {
            const int gm = bm + tid;
            u.g.s_xsc[stg][tid] = (gm < M) ? x_sc[static_cast<size_t>(gm) * 16u + cb] : 0.0f;
        } else if (tid >= 128) {
            const int rn = tid - 128;
            u.g.s_wsc_g[stg][rn] = f16_to_f32(wg_sc_f16[static_cast<size_t>(bn + rn) * 16u + cb]);
            u.g.s_wsc_u[stg][rn] = f16_to_f32(wu_sc_f16[static_cast<size_t>(bn + rn) * 16u + cb]);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto issue_wu = [&](int cb) __attribute__((always_inline)) {
        q4_cp_async_16B(&u.g.sB[1][ld_r0][ld_swz],      wu_i8 + static_cast<size_t>(bn + ld_r0) * 2048u + cb * 128 + ld_c8 * 16);
        q4_cp_async_16B(&u.g.sB[1][ld_r0 + 32][ld_swz], wu_i8 + static_cast<size_t>(bn + ld_r0 + 32) * 2048u + cb * 128 + ld_c8 * 16);
        q4_cp_async_16B(&u.g.sB[1][ld_r0 + 64][ld_swz], wu_i8 + static_cast<size_t>(bn + ld_r0 + 64) * 2048u + cb * 128 + ld_c8 * 16);
        q4_cp_async_16B(&u.g.sB[1][ld_r0 + 96][ld_swz], wu_i8 + static_cast<size_t>(bn + ld_r0 + 96) * 2048u + cb * 128 + ld_c8 * 16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    float acc_g[2][4][4] = {};
    float acc_u[2][4][4] = {};

    constexpr int kNCb = static_cast<int>(leansonic::verified::kQ4PfNcB1442); // 16
    issue_a_wg(0, 0);
    for (int cb = 0; cb < kNCb; ++cb) {
        const int cur = cb & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();
        issue_wu(cb);

        // 1. Gate GEMM (`sA[cur]` x `sB[0]`) — overlaps 100% with `wu` `cp.async` into `sB[1]`!
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int ar = wm + im * 16 + (lane & 15);
            const float sx0 = u.g.s_xsc[cur][wm + im * 16 + gid];
            const float sx1 = u.g.s_xsc[cur][wm + im * 16 + gid + 8];
            if constexpr (kFp8) {
                float fg[4][4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3;
                    q4_ldmatrix_x4_b16(a0, a1, a2, a3, &u.g.sA[cur][ar][(ac8 ^ (ar & 7)) * 4]);
                    #pragma unroll
                    for (int ip = 0; ip < 2; ++ip) {
                        const int br = wn + ip * 16 + ((lane >> 4) * 8) + (lane & 7);
                        uint32_t b0, b1, b2, b3;
                        q4_ldmatrix_x4_b16(b0, b1, b2, b3, &u.g.sB[0][br][(bc8 ^ (br & 7)) * 4]);
                        const int in = ip * 2;
                        mma_fp8_tc(fg[in][0],     fg[in][1],     fg[in][2],     fg[in][3],     a0, a1, a2, a3, b0, b1);
                        mma_fp8_tc(fg[in + 1][0], fg[in + 1][1], fg[in + 1][2], fg[in + 1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    acc_g[im][in][0] = fmaf(fg[in][0], u.g.s_wsc_g[cur][c0] * sx0,     acc_g[im][in][0]);
                    acc_g[im][in][1] = fmaf(fg[in][1], u.g.s_wsc_g[cur][c0 + 1] * sx0, acc_g[im][in][1]);
                    acc_g[im][in][2] = fmaf(fg[in][2], u.g.s_wsc_g[cur][c0] * sx1,     acc_g[im][in][2]);
                    acc_g[im][in][3] = fmaf(fg[in][3], u.g.s_wsc_g[cur][c0 + 1] * sx1, acc_g[im][in][3]);
                }
            } else {
                int32_t dg[4][4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3;
                    q4_ldmatrix_x4_b16(a0, a1, a2, a3, &u.g.sA[cur][ar][(ac8 ^ (ar & 7)) * 4]);
                    #pragma unroll
                    for (int ip = 0; ip < 2; ++ip) {
                        const int br = wn + ip * 16 + ((lane >> 4) * 8) + (lane & 7);
                        uint32_t b0, b1, b2, b3;
                        q4_ldmatrix_x4_b16(b0, b1, b2, b3, &u.g.sB[0][br][(bc8 ^ (br & 7)) * 4]);
                        const int in = ip * 2;
                        q4_mma_m16n8k32_s8(dg[in][0],     dg[in][1],     dg[in][2],     dg[in][3],     a0, a1, a2, a3, b0, b1);
                        q4_mma_m16n8k32_s8(dg[in + 1][0], dg[in + 1][1], dg[in + 1][2], dg[in + 1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    acc_g[im][in][0] = fmaf(static_cast<float>(dg[in][0]), u.g.s_wsc_g[cur][c0] * sx0,     acc_g[im][in][0]);
                    acc_g[im][in][1] = fmaf(static_cast<float>(dg[in][1]), u.g.s_wsc_g[cur][c0 + 1] * sx0, acc_g[im][in][1]);
                    acc_g[im][in][2] = fmaf(static_cast<float>(dg[in][2]), u.g.s_wsc_g[cur][c0] * sx1,     acc_g[im][in][2]);
                    acc_g[im][in][3] = fmaf(static_cast<float>(dg[in][3]), u.g.s_wsc_g[cur][c0 + 1] * sx1, acc_g[im][in][3]);
                }
            }
            asm volatile("" ::: "memory");
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();
        if (cb + 1 < kNCb) {
            issue_a_wg(cur ^ 1, cb + 1);
        }

        // 2. Up GEMM (`sA[cur]` x `sB[1]`) — overlaps 100% with next `sA[cur^1]` + `wg` into `sB[0]`!
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int ar = wm + im * 16 + (lane & 15);
            const float sx0 = u.g.s_xsc[cur][wm + im * 16 + gid];
            const float sx1 = u.g.s_xsc[cur][wm + im * 16 + gid + 8];
            if constexpr (kFp8) {
                float fu[4][4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3;
                    q4_ldmatrix_x4_b16(a0, a1, a2, a3, &u.g.sA[cur][ar][(ac8 ^ (ar & 7)) * 4]);
                    #pragma unroll
                    for (int ip = 0; ip < 2; ++ip) {
                        const int br = wn + ip * 16 + ((lane >> 4) * 8) + (lane & 7);
                        uint32_t b0, b1, b2, b3;
                        q4_ldmatrix_x4_b16(b0, b1, b2, b3, &u.g.sB[1][br][(bc8 ^ (br & 7)) * 4]);
                        const int in = ip * 2;
                        mma_fp8_tc(fu[in][0],     fu[in][1],     fu[in][2],     fu[in][3],     a0, a1, a2, a3, b0, b1);
                        mma_fp8_tc(fu[in + 1][0], fu[in + 1][1], fu[in + 1][2], fu[in + 1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    acc_u[im][in][0] = fmaf(fu[in][0], u.g.s_wsc_u[cur][c0] * sx0,     acc_u[im][in][0]);
                    acc_u[im][in][1] = fmaf(fu[in][1], u.g.s_wsc_u[cur][c0 + 1] * sx0, acc_u[im][in][1]);
                    acc_u[im][in][2] = fmaf(fu[in][2], u.g.s_wsc_u[cur][c0] * sx1,     acc_u[im][in][2]);
                    acc_u[im][in][3] = fmaf(fu[in][3], u.g.s_wsc_u[cur][c0 + 1] * sx1, acc_u[im][in][3]);
                }
            } else {
                int32_t du[4][4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3;
                    q4_ldmatrix_x4_b16(a0, a1, a2, a3, &u.g.sA[cur][ar][(ac8 ^ (ar & 7)) * 4]);
                    #pragma unroll
                    for (int ip = 0; ip < 2; ++ip) {
                        const int br = wn + ip * 16 + ((lane >> 4) * 8) + (lane & 7);
                        uint32_t b0, b1, b2, b3;
                        q4_ldmatrix_x4_b16(b0, b1, b2, b3, &u.g.sB[1][br][(bc8 ^ (br & 7)) * 4]);
                        const int in = ip * 2;
                        q4_mma_m16n8k32_s8(du[in][0],     du[in][1],     du[in][2],     du[in][3],     a0, a1, a2, a3, b0, b1);
                        q4_mma_m16n8k32_s8(du[in + 1][0], du[in + 1][1], du[in + 1][2], du[in + 1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    acc_u[im][in][0] = fmaf(static_cast<float>(du[in][0]), u.g.s_wsc_u[cur][c0] * sx0,     acc_u[im][in][0]);
                    acc_u[im][in][1] = fmaf(static_cast<float>(du[in][1]), u.g.s_wsc_u[cur][c0 + 1] * sx0, acc_u[im][in][1]);
                    acc_u[im][in][2] = fmaf(static_cast<float>(du[in][2]), u.g.s_wsc_u[cur][c0] * sx1,     acc_u[im][in][2]);
                    acc_u[im][in][3] = fmaf(static_cast<float>(du[in][3]), u.g.s_wsc_u[cur][c0 + 1] * sx1, acc_u[im][in][3]);
                }
            }
            asm volatile("" ::: "memory");
        }
    }
    __syncthreads();
    q4_pdl_trigger();

    // Stage `[64, 128]` SwiGLU into `u.s_ep` and emit coalesced Block-128 `INT8/FP8` in 1 pass!
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = wn + in * 8 + tid4 * 2;
            u.s_ep[r0][c0 + 0] = silu_f32(acc_g[im][in][0]) * acc_u[im][in][0];
            u.s_ep[r0][c0 + 1] = silu_f32(acc_g[im][in][1]) * acc_u[im][in][1];
            u.s_ep[r1][c0 + 0] = silu_f32(acc_g[im][in][2]) * acc_u[im][in][2];
            u.s_ep[r1][c0 + 1] = silu_f32(acc_g[im][in][3]) * acc_u[im][in][3];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int r = pass * 8 + warp;
        const int gm = bm + r;
        if (gm < M) {
            const float4 yv = reinterpret_cast<const float4*>(u.s_ep[r])[lane];
            float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
            amax = warp_max(amax);
            if (eff_out_qfmt == 3) {
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                if (lane == 0) mid_sc_out[static_cast<size_t>(gm) * 4u + cb_out] = sc;
                mid_q_out[static_cast<size_t>(gm) * 128u + cb_out * 32 + lane] =
                    q4_pack_e4m3x4(yv.x * inv, yv.y * inv, yv.z * inv, yv.w * inv);
            } else {
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                if (lane == 0) mid_sc_out[static_cast<size_t>(gm) * 4u + cb_out] = sc;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.x * inv)));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.y * inv)));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.z * inv)));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.w * inv)));
                mid_q_out[static_cast<size_t>(gm) * 128u + cb_out * 32 + lane] =
                    q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_shared_gate_up_swiglu_w8a8(
    const uint8_t* __restrict__ wg_i8,      // [512, 2048]
    const uint16_t* __restrict__ wg_sc_f16, // [512, 16]
    const uint8_t* __restrict__ wu_i8,      // [512, 2048]
    const uint16_t* __restrict__ wu_sc_f16, // [512, 16]
    const uint32_t* __restrict__ x_q_u32,   // [M, 512]
    const float* __restrict__ x_sc,         // [M, 16]
    uint32_t* __restrict__ mid_q_out,       // [M, 128] (`int8x4` or `e4m3x4`)
    float* __restrict__ mid_sc_out,         // [M, 4]
    int M,
    int out_qfmt) {                         // 0 = int8, 3 = fp8 (bit 8 = in_is_fp8)
    q4_pdl_wait();
    if ((out_qfmt & 0x100) != 0) {
        q4_pf_shared_gate_up_swiglu_w8a8_impl<true>(
            wg_i8, wg_sc_f16, wu_i8, wu_sc_f16, x_q_u32, x_sc, mid_q_out, mid_sc_out, M, out_qfmt & 0xFF);
    } else {
        q4_pf_shared_gate_up_swiglu_w8a8_impl<false>(
            wg_i8, wg_sc_f16, wu_i8, wu_sc_f16, x_q_u32, x_sc, mid_q_out, mid_sc_out, M, out_qfmt & 0xFF);
    }
}

// ----------------------------------------------------------------------------
// P530-1d. Fused BF16 Tensor Core `[in_proj_a (32); in_proj_b (32)]` (`N = 64, K = 2048`) GEMM!
// Replaces `240` SIMT `q4_pf_bf16_small_n` launches with `120` single-wave `16 KiB` Tensor Core launches.
// Grid: `(1, ceil(M / 64))`, Block: `128` (`4` warps = `2` M-warps x `2` N-warps of `32`).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_bf16_inproj_ab_tc(
    const uint16_t* __restrict__ w_a_bf16, // [32, 2048]
    const uint16_t* __restrict__ w_b_bf16, // [32, 2048]
    const uint16_t* __restrict__ x_bf16,   // [M, 2048]
    float* __restrict__ y_a_f32,           // [M, 32]
    float* __restrict__ y_b_f32,           // [M, 32]
    int M) {
    q4_pdl_wait();
    const int bm = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0, 32
    const int wn = (warp & 1) * 32;  // 0, 32 (`wn == 0 -> y_a`, `wn == 32 -> y_b`!)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[2][64][16]; // 8,192 B
    __shared__ uint32_t sB[2][64][16]; // 8,192 B (`16.00 KiB` -> `3-4 CTAs/SM` inside `64 KiB` carveout!)

    float acc[2][4][4] = {};
    constexpr int kStages = static_cast<int>(leansonic::verified::kQ4PfStages32_1442); // 64

    auto stage_load = [&](int stg, int k0) __attribute__((always_inline)) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255 (`64` rows x `4` 16B chunks)
            const int r = idx >> 2;
            const int c4 = idx & 3;
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &sA[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                x_bf16 + static_cast<size_t>(gm) * 2048u + k0 + c4 * 8);
            const uint16_t* wb = (r < 32)
                ? (w_a_bf16 + static_cast<size_t>(r) * 2048u)
                : (w_b_bf16 + static_cast<size_t>(r - 32) * 2048u);
            q4_cp_async_16B(
                &sB[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                wb + k0 + c4 * 8);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    stage_load(0, 0);
    for (int st = 0; st < kStages; ++st) {
        const int cur = st & 1;
        if (st + 1 < kStages) {
            stage_load((st + 1) & 1, (st + 1) * 32);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int c4_base = kk * 2;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ar = wm + im * 16 + (lane & 15);
                const int ac4 = c4_base + (lane >> 4);
                q4_ldmatrix_x4_b16(
                    a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                    &sA[cur][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            }
            #pragma unroll
            for (int in = 0; in < 4; in += 2) {
                const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                const int bc4 = c4_base + ((lane >> 3) & 1);
                uint32_t b0_0, b0_1, b1_0, b1_1;
                q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[cur][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0_0, b0_1);
                    q4_mma_m16n8k16_bf16(
                        acc[im][in + 1][0], acc[im][in + 1][1], acc[im][in + 1][2], acc[im][in + 1][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b1_0, b1_1);
                }
            }
        }
        __syncthreads();
    }

    q4_pdl_trigger();
    float* dst = (wn == 0) ? y_a_f32 : y_b_f32;
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c_loc = in * 8 + tid4 * 2;
            if (r0 < M) {
                *reinterpret_cast<float2*>(dst + static_cast<size_t>(r0) * 32u + c_loc) =
                    make_float2(acc[im][in][0], acc[im][in][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(dst + static_cast<size_t>(r1) * 32u + c_loc) =
                    make_float2(acc[im][in][2], acc[im][in][3]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// P530-1e. Batched 256-Expert Top-8 Router + Fused FP32 `shared_gate [1, 2048]` Dot-Product!
// Eliminates `160` `q4_pf_bf16_small_n(shared_gate)` launches while preserving exact FP32 dot product.
// Grid: `(B, 1)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_router_top8_shgate(
    const float* __restrict__ logits,          // [B, 256]
    int* __restrict__ top8_ids,                // [B, 8]
    float* __restrict__ top8_weights,          // [B, 8]
    const float* __restrict__ x_f32,           // [B, 2048] (FP32 or BF16 when x_is_bf16 != 0)
    const uint16_t* __restrict__ sh_gate_bf16, // [2048] BF16 or nullptr
    float* __restrict__ sh_gate_out,           // [B] or nullptr
    int32_t* __restrict__ xq_out_opt,          // Optional [B, 512]
    float* __restrict__ xsc_out_opt,           // Optional [B, 16]
    int32_t x_is_bf16) {
    q4_pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int e = static_cast<int>(threadIdx.x);
    const int warp = e >> 5;
    const int lane = e & 31;

    __shared__ float s_shg[8], s_wm[8], s_ws[8], s_p[256];

    if (x_f32 != nullptr && x_is_bf16 == 0 && xq_out_opt != nullptr && xsc_out_opt != nullptr) {
        const float* xr = x_f32 + static_cast<size_t>(t) * kQ4D;
        int32_t* dq = xq_out_opt + static_cast<size_t>(t) * (kQ4D >> 2);
        float* ds = xsc_out_opt + static_cast<size_t>(t) * 16u;
        q4_quant_x128_warp_i8(xr, warp * 2 + 0, lane, dq, ds);
        q4_quant_x128_warp_i8(xr, warp * 2 + 1, lane, dq, ds);
    }

    const bool do_shg = (x_f32 != nullptr && sh_gate_bf16 != nullptr && sh_gate_out != nullptr);
    if (do_shg) {
        float4 x0, x1;
        if (x_is_bf16 != 0) {
            const uint2* xr2 = reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint16_t*>(x_f32) + static_cast<size_t>(t) * kQ4D);
            const uint2 u0 = xr2[e];
            const uint2 u1 = xr2[e + 256];
            x0 = make_float4(
                bf16_to_f32(u0.x & 0xFFFFu), bf16_to_f32(u0.x >> 16),
                bf16_to_f32(u0.y & 0xFFFFu), bf16_to_f32(u0.y >> 16));
            x1 = make_float4(
                bf16_to_f32(u1.x & 0xFFFFu), bf16_to_f32(u1.x >> 16),
                bf16_to_f32(u1.y & 0xFFFFu), bf16_to_f32(u1.y >> 16));
        } else {
            const float4* xr4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(t) * kQ4D);
            x0 = xr4[e];
            x1 = xr4[e + 256];
        }
        const uint2* wg2 = reinterpret_cast<const uint2*>(sh_gate_bf16);
        const uint2 w0 = __ldg(&wg2[e]);
        const uint2 w1 = __ldg(&wg2[e + 256]);
        float sg = 0.0f;
        sg = fmaf(bf16_to_f32(w0.x & 0xFFFFu), x0.x, sg);
        sg = fmaf(bf16_to_f32(w0.x >> 16),     x0.y, sg);
        sg = fmaf(bf16_to_f32(w0.y & 0xFFFFu), x0.z, sg);
        sg = fmaf(bf16_to_f32(w0.y >> 16),     x0.w, sg);
        sg = fmaf(bf16_to_f32(w1.x & 0xFFFFu), x1.x, sg);
        sg = fmaf(bf16_to_f32(w1.x >> 16),     x1.y, sg);
        sg = fmaf(bf16_to_f32(w1.y & 0xFFFFu), x1.z, sg);
        sg = fmaf(bf16_to_f32(w1.y >> 16),     x1.w, sg);
        sg = warp_sum(sg);
        if (lane == 0) s_shg[warp] = sg;
    }

    const float v = logits[static_cast<size_t>(t) * 256u + e];
    float wm = q4_warp_max_redux(v);
    if (lane == 0) s_wm[warp] = wm;
    __syncthreads();
    if (do_shg && e == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_shg[i];
        sh_gate_out[t] = tot;
    }
    float mx = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_wm[i]);

    float p = ptx_exp(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    s_p[e] = p * ptx_rcp_nr(sum);
    __syncthreads();

    if (warp != 0) return;

    // Issue #751 Track 1: 3-barrier 19-CAS 8-element sort + `redux.sync.max.u32` Top-8 pop (`0-ULP`).
    q4_router_warp0_top8_bitonic_redux(s_p, top8_ids + t * kQ4TopK, top8_weights + t * kQ4TopK, lane);
    q4_pdl_trigger();
}

// ----------------------------------------------------------------------------
// P530-3a. `4 CTAs/SM` (`32 warps/SM`, `120 KiB` L1 cache!) Zero-`hc_normed` 4-Stream HC RMSNorm
// + Fused `block_inj [4, 8192]` + 8-Bit Output + PDL!
// - `128 B` SMEM (`8 KiB` carveout -> `120 KiB` L1 cache pins BOTH `16 KiB` `gamma` AND `64 KiB` `block_inj_w`!),
//   `M_TOK = 4` tokens/CTA (`16` tokens/SM wave), normal L2-cached loads/stores (`0-ULP` exact!).
// Grid: `(ceil(B / 4), 1)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_hc_norm4_fused_inj(
    float* hc_state,                          // [B, 4, 2048] (BF16 if hc_is_bf16 else FP32)
    const float* branch,                      // [B, 2048] or nullptr
    const float* moe_down_out,                // [B, 8, 2048] (BF16 if md_is_bf16 else FP32) or nullptr
    const float* sh_out,                      // [B, 2048] or nullptr
    const float* sh_gate,                     // [B] or nullptr
    const float* inj_weights,                 // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,       // [4, 2048] BF16 (immutable weight)
    const uint16_t* __restrict__ block_inj_w, // [4, 8192] BF16 (immutable weight) or nullptr
    float* block_inj_out,                     // [B, 4] or nullptr
    float* hc_normed,                         // [B, 4, 2048] or nullptr
    uint16_t* hc_normed_bf16,                 // [B, 4, 2048] BF16 or nullptr
    uint32_t* hc_q_out,                       // [B, 2048] packed e4m3x4 / int8x4 or nullptr
    float* hc_sc_out,                         // [B, 64] block-128 scales or nullptr
    int quant_fmt,                            // -1 = off, 0 = i8, 3 = fp8
    int zero_centered,
    int B) {
    q4_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool md_is_bf16 = (zero_centered & 0x100) != 0;
    const bool br_so_is_bf16 = (zero_centered & 0x200) != 0;
    const bool hc_is_bf16 = (zero_centered & 0x400) != 0;
    const bool md_is_fp8 = (zero_centered & 0x800) != 0;
    const float zadd = (zero_centered & 0xFF) ? 1.0f : 0.0f;

    __shared__ float sm[2][4][8]; // 256 B double-buffered -> `4 CTAs/SM = 32 warps/SM` + `120 KiB` L1 cache!

    const int t_base = static_cast<int>(blockIdx.x) * 4;
    const int t_end = (t_base + 4 < B) ? (t_base + 4) : B;
    const bool has_inj = ((branch != nullptr || moe_down_out != nullptr) && inj_weights != nullptr);
    const int hw = lane >> 4;        // 0..1 (half-warp: 16 threads x 8 elems = 128-elem quant block)
    const int hlane = lane & 15;     // 0..15

    // Issue #663: 128-bit `uint4` vectorized `pre_norm` (`tid` owns 8 contiguous elements `[tid*8..tid*8+7]`),
    // cutting BF16/FP16 `hc_state`/`gamma`/`block_inj_w`/`moe_down_out`/`sh_out` LDG/STG instructions 2x,
    // collapsing `quant128` to a 4-shuffle half-warp reduction + 64-bit `uint2` store, and eliminating
    // the per-token trailing `__syncthreads()` via 256 B double-buffered `sm[2][4][8]`.
    for (int t = t_base; t < t_end; ++t) {
        const int sm_st = (t - t_base) & 1;
        float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 w_inj4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_inj) {
            if (moe_down_out != nullptr) {
                float4 t0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 t1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (md_is_fp8) {
                    const uint2* md_u2 = reinterpret_cast<const uint2*>(moe_down_out)
                        + static_cast<size_t>(t) * kQ4TopK * (kQ4D >> 3);
                    const uint16_t* md_sc = reinterpret_cast<const uint16_t*>(
                        reinterpret_cast<const uint8_t*>(moe_down_out)
                        + static_cast<size_t>(B) * kQ4TopK * kQ4D)
                        + static_cast<size_t>(t) * kQ4TopK * 64u;
                    const int sb = tid >> 2; // 1 scale per 32 elems (4 threads x 8 elems)
                    #pragma unroll
                    for (int k = 0; k < kQ4TopK; ++k) {
                        const uint2 q = md_u2[k * (kQ4D >> 3) + tid];
                        const float sc = f16_to_f32(__ldg(&md_sc[k * 64 + sb]));
                        float a0, a1, a2, a3, c0, c1, c2, c3;
                        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(q.x & 0xFFFFu), a0, a1);
                        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(q.x >> 16),     a2, a3);
                        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(q.y & 0xFFFFu), c0, c1);
                        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(q.y >> 16),     c2, c3);
                        t0.x = fmaf(a0, sc, t0.x); t0.y = fmaf(a1, sc, t0.y);
                        t0.z = fmaf(a2, sc, t0.z); t0.w = fmaf(a3, sc, t0.w);
                        t1.x = fmaf(c0, sc, t1.x); t1.y = fmaf(c1, sc, t1.y);
                        t1.z = fmaf(c2, sc, t1.z); t1.w = fmaf(c3, sc, t1.w);
                    }
                } else if (md_is_bf16) {
                    const uint4* md_b4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(moe_down_out)
                        + static_cast<size_t>(t) * kQ4TopK * kQ4D);
                    #pragma unroll
                    for (int k = 0; k < kQ4TopK; ++k) {
                        const uint4 u = md_b4[k * (kQ4D >> 3) + tid];
                        t0.x += bf16_to_f32(u.x & 0xFFFFu); t0.y += bf16_to_f32(u.x >> 16);
                        t0.z += bf16_to_f32(u.y & 0xFFFFu); t0.w += bf16_to_f32(u.y >> 16);
                        t1.x += bf16_to_f32(u.z & 0xFFFFu); t1.y += bf16_to_f32(u.z >> 16);
                        t1.z += bf16_to_f32(u.w & 0xFFFFu); t1.w += bf16_to_f32(u.w >> 16);
                    }
                } else {
                    const float4* md4 = reinterpret_cast<const float4*>(moe_down_out)
                        + static_cast<size_t>(t) * kQ4TopK * (kQ4D >> 2);
                    #pragma unroll
                    for (int k = 0; k < kQ4TopK; ++k) {
                        const float4 m0 = md4[k * (kQ4D >> 2) + tid * 2];
                        const float4 m1 = md4[k * (kQ4D >> 2) + tid * 2 + 1];
                        t0.x += m0.x; t0.y += m0.y; t0.z += m0.z; t0.w += m0.w;
                        t1.x += m1.x; t1.y += m1.y; t1.z += m1.z; t1.w += m1.w;
                    }
                }
                const float sg = sigmoid_f32(sh_gate[t]);
                float4 s0, s1;
                if (br_so_is_bf16) {
                    const uint4* so4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(sh_out) + static_cast<size_t>(t) * kQ4D);
                    const uint4 u = so4[tid];
                    s0 = make_float4(
                        bf16_to_f32(u.x & 0xFFFFu), bf16_to_f32(u.x >> 16),
                        bf16_to_f32(u.y & 0xFFFFu), bf16_to_f32(u.y >> 16));
                    s1 = make_float4(
                        bf16_to_f32(u.z & 0xFFFFu), bf16_to_f32(u.z >> 16),
                        bf16_to_f32(u.w & 0xFFFFu), bf16_to_f32(u.w >> 16));
                } else {
                    const float4* so4 = reinterpret_cast<const float4*>(sh_out) + static_cast<size_t>(t) * (kQ4D >> 2);
                    s0 = so4[tid * 2];
                    s1 = so4[tid * 2 + 1];
                }
                b0 = make_float4(fmaf(sg, s0.x, t0.x), fmaf(sg, s0.y, t0.y), fmaf(sg, s0.z, t0.z), fmaf(sg, s0.w, t0.w));
                b1 = make_float4(fmaf(sg, s1.x, t1.x), fmaf(sg, s1.y, t1.y), fmaf(sg, s1.z, t1.z), fmaf(sg, s1.w, t1.w));
            } else if (br_so_is_bf16) {
                const uint4* br4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(branch) + static_cast<size_t>(t) * kQ4D);
                const uint4 u = br4[tid];
                b0 = make_float4(
                    bf16_to_f32(u.x & 0xFFFFu), bf16_to_f32(u.x >> 16),
                    bf16_to_f32(u.y & 0xFFFFu), bf16_to_f32(u.y >> 16));
                b1 = make_float4(
                    bf16_to_f32(u.z & 0xFFFFu), bf16_to_f32(u.z >> 16),
                    bf16_to_f32(u.w & 0xFFFFu), bf16_to_f32(u.w >> 16));
            } else {
                const float4* br4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(t) * kQ4D);
                b0 = br4[tid * 2];
                b1 = br4[tid * 2 + 1];
            }
            const float4 iw = reinterpret_cast<const float4*>(inj_weights)[t];
            w_inj4 = make_float4(
                2.0f * sigmoid_f32(iw.x * 0.25f),
                2.0f * sigmoid_f32(iw.y * 0.25f),
                2.0f * sigmoid_f32(iw.z * 0.25f),
                2.0f * sigmoid_f32(iw.w * 0.25f));
        }

        auto emit_quant128_pair = [&](const float4& y0, const float4& y1, int cb) __attribute__((always_inline)) {
            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            uint2 pk2;
            if (quant_fmt == 3) {
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                if (hlane == 0) hc_sc_out[static_cast<size_t>(t) * 64u + cb] = sc;
                pk2.x = q4_pack_e4m3x4(y0.x * inv, y0.y * inv, y0.z * inv, y0.w * inv);
                pk2.y = q4_pack_e4m3x4(y1.x * inv, y1.y * inv, y1.z * inv, y1.w * inv);
            } else {
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                if (hlane == 0) hc_sc_out[static_cast<size_t>(t) * 64u + cb] = sc;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y0.x * inv)));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y0.y * inv)));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y0.z * inv)));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y0.w * inv)));
                const uint32_t q4 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y1.x * inv)));
                const uint32_t q5 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y1.y * inv)));
                const uint32_t q6 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y1.z * inv)));
                const uint32_t q7 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(y1.w * inv)));
                pk2.x = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                pk2.y = q4 | (q5 << 8) | (q6 << 16) | (q7 << 24);
            }
            reinterpret_cast<uint2*>(hc_q_out + static_cast<size_t>(t) * 2048u + cb * 32)[hlane] = pk2;
        };

        float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const float wi = (s == 0) ? w_inj4.x : ((s == 1) ? w_inj4.y : ((s == 2) ? w_inj4.z : w_inj4.w));
            const size_t st_off = static_cast<size_t>(t) * kQ4HcD + s * kQ4D;
            float4 v0, v1;
            if (hc_is_bf16) {
                uint4* stb4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(hc_state) + st_off);
                const uint4 u = stb4[tid];
                const float2 p00 = q4_unpack_f16x2(u.x), p01 = q4_unpack_f16x2(u.y);
                const float2 p10 = q4_unpack_f16x2(u.z), p11 = q4_unpack_f16x2(u.w);
                v0 = make_float4(p00.x * 4.0f, p00.y * 4.0f, p01.x * 4.0f, p01.y * 4.0f);
                v1 = make_float4(p10.x * 4.0f, p10.y * 4.0f, p11.x * 4.0f, p11.y * 4.0f);
                if (has_inj) {
                    v0 = make_float4(fmaf(wi, b0.x, v0.x), fmaf(wi, b0.y, v0.y), fmaf(wi, b0.z, v0.z), fmaf(wi, b0.w, v0.w));
                    v1 = make_float4(fmaf(wi, b1.x, v1.x), fmaf(wi, b1.y, v1.y), fmaf(wi, b1.z, v1.z), fmaf(wi, b1.w, v1.w));
                    stb4[tid] = make_uint4(
                        q4_pack_f16x2(v0.x * 0.25f, v0.y * 0.25f),
                        q4_pack_f16x2(v0.z * 0.25f, v0.w * 0.25f),
                        q4_pack_f16x2(v1.x * 0.25f, v1.y * 0.25f),
                        q4_pack_f16x2(v1.z * 0.25f, v1.w * 0.25f));
                }
            } else {
                float4* st4 = reinterpret_cast<float4*>(hc_state + st_off);
                v0 = st4[tid * 2];
                v1 = st4[tid * 2 + 1];
                if (has_inj) {
                    v0 = make_float4(fmaf(wi, b0.x, v0.x), fmaf(wi, b0.y, v0.y), fmaf(wi, b0.z, v0.z), fmaf(wi, b0.w, v0.w));
                    v1 = make_float4(fmaf(wi, b1.x, v1.x), fmaf(wi, b1.y, v1.y), fmaf(wi, b1.z, v1.z), fmaf(wi, b1.w, v1.w));
                    st4[tid * 2] = v0;
                    st4[tid * 2 + 1] = v1;
                }
            }
            // Residual-only pass before PLE. The host also passes null injection outputs.
            // Every thread takes this branch, before the first reduction/barrier.
            if (gamma == nullptr) continue;
            const float sq = warp_sum(
                fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)))
              + fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w))));
            if (lane == 0) sm[sm_st][s][warp] = sq;
            __syncthreads();

            float tot = sm[sm_st][s][0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) tot += sm[sm_st][s][i];
            const float ir = ptx_rsqrt_nr(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);

            const size_t base_off = static_cast<size_t>(t) * kQ4HcD + s * kQ4D;
            float4* dst4 = hc_normed ? reinterpret_cast<float4*>(hc_normed + base_off) : nullptr;
            uint4* dst_b4 = hc_normed_bf16 ? reinterpret_cast<uint4*>(hc_normed_bf16 + base_off) : nullptr;
            const uint4* gm4 = reinterpret_cast<const uint4*>(gamma + s * kQ4D);

            const uint4 g = __ldg(&gm4[tid]);
            const float4 y0 = make_float4(
                v0.x * ir * (bf16_to_f32(g.x & 0xFFFFu) + zadd),
                v0.y * ir * (bf16_to_f32(g.x >> 16) + zadd),
                v0.z * ir * (bf16_to_f32(g.y & 0xFFFFu) + zadd),
                v0.w * ir * (bf16_to_f32(g.y >> 16) + zadd));
            const float4 y1 = make_float4(
                v1.x * ir * (bf16_to_f32(g.z & 0xFFFFu) + zadd),
                v1.y * ir * (bf16_to_f32(g.z >> 16) + zadd),
                v1.z * ir * (bf16_to_f32(g.w & 0xFFFFu) + zadd),
                v1.w * ir * (bf16_to_f32(g.w >> 16) + zadd));
            if (dst4) {
                dst4[tid * 2] = y0;
                dst4[tid * 2 + 1] = y1;
            }
            if (dst_b4) {
                dst_b4[tid] = make_uint4(
                    q4_pack_bf16x2(y0.x, y0.y), q4_pack_bf16x2(y0.z, y0.w),
                    q4_pack_bf16x2(y1.x, y1.y), q4_pack_bf16x2(y1.z, y1.w));
            }
            if (hc_q_out != nullptr && quant_fmt >= 0) {
                emit_quant128_pair(y0, y1, s * 16 + warp * 2 + hw);
            }

            if (block_inj_w != nullptr && block_inj_out != nullptr) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4* bi4 = reinterpret_cast<const uint4*>(block_inj_w + r * kQ4HcD + s * kQ4D);
                    const uint4 bw = __ldg(&bi4[tid]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.x & 0xFFFFu), y0.x, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.x >> 16),     y0.y, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.y & 0xFFFFu), y0.z, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.y >> 16),     y0.w, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.z & 0xFFFFu), y1.x, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.z >> 16),     y1.y, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.w & 0xFFFFu), y1.z, inj_acc[r]);
                    inj_acc[r] = fmaf(bf16_to_f32(bw.w >> 16),     y1.w, inj_acc[r]);
                }
            }
        }

        if (block_inj_w != nullptr && block_inj_out != nullptr) {
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float ws = warp_sum(inj_acc[r]);
                if (lane == 0) sm[sm_st][r][warp] = ws;
            }
            __syncthreads();
            if (tid < 4) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += sm[sm_st][tid][w];
                block_inj_out[t * 4 + tid] = tot;
            }
        }
    }
    q4_pdl_trigger();
}

// P530-3a2. Zero-Barrier Fused `split_k = 4` `hc_low [4, M, 256]` Reduce + `silu(v * 0.25f)` + `FP8/INT8` Quantizer!
// Eliminates `16x` redundant `[4, M, 256]` DRAM reads (`80 GB` across `80` HCs at `16K`!) in `q4_pf_hc_up_mix4_w8a8`.
// Grid: `(ceil(M / 4), 1)`, Block: `256` (`8` warps = `4` rows x `2` 128-col blocks).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_hc_low_reduce4_quant(
    const float* __restrict__ hc_low_f32,     // [4, M, 256]
    uint32_t* __restrict__ low_q_out,         // [M, 64]
    float* __restrict__ low_sc_out,           // [M, 2]
    int M,
    int is_fp8) {
    q4_pdl_wait();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gm = static_cast<int>(blockIdx.x) * 4 + (warp >> 1);
    const int cb = warp & 1;
    if (gm < M) {
        const size_t split_stride = static_cast<size_t>(M) * 256u;
        const size_t base = static_cast<size_t>(gm) * 256u + cb * 128;
        const float4 p0 = reinterpret_cast<const float4*>(hc_low_f32 + 0 * split_stride + base)[lane];
        const float4 p1 = reinterpret_cast<const float4*>(hc_low_f32 + 1 * split_stride + base)[lane];
        const float4 p2 = reinterpret_cast<const float4*>(hc_low_f32 + 2 * split_stride + base)[lane];
        const float4 p3 = reinterpret_cast<const float4*>(hc_low_f32 + 3 * split_stride + base)[lane];
        const float4 xv = make_float4(
            silu_f32((((p0.x + p1.x) + p2.x) + p3.x) * 0.25f),
            silu_f32((((p0.y + p1.y) + p2.y) + p3.y) * 0.25f),
            silu_f32((((p0.z + p1.z) + p2.z) + p3.z) * 0.25f),
            silu_f32((((p0.w + p1.w) + p2.w) + p3.w) * 0.25f));
        float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        amax = warp_max(amax);
        uint32_t packed = 0u;
        if (is_fp8 != 0) {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) low_sc_out[static_cast<size_t>(gm) * 2u + cb] = sc;
            packed = q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
        } else {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) low_sc_out[static_cast<size_t>(gm) * 2u + cb] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        low_q_out[static_cast<size_t>(gm) * 64u + cb * 32 + lane] = packed;
    }
    q4_pdl_trigger();
}

// ----------------------------------------------------------------------------
// P530-3b. `2 CTAs/SM` (`Block = 256`, `16 warps/SM`) `BM = 64, BN = 128, BK_stage = 64` Double-Buffered Tensor Core
// Fused `mix_up [8192, 256]` + `split_k = 4` `hc_low` Reduce + Async `cp.async.cg` 8-Bit `hc_q_in` Mix
// + Fused `Block-128 INT8/FP8` (`x_q8_out`, `x_sc_out`) + `BF16` (`x_bf16_out`) + `FP32` Epilogue + PDL!
// - `2x` higher `wu_main` weight reuse & `2x` fewer CTAs/barriers than `BM = 32`, while preserving `2 CTAs/SM`
//   inter-CTA barrier overlap and full async `cp.async.cg` `hc_q_in` latency hiding!
// - SMEM: `44,800 B` (`43.75 KiB <= 48 KiB` -> `2 CTAs/SM = 16 warps/SM`, `STACK: 0`, `0-ULP`!).
// Grid: `(16, ceil(M / 64))`, Block: `256` (`8` warps = `2` M-warps of `32` x `4` N-warps of `32`).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_hc_up_mix4_w8a8(
    const void* __restrict__ wu_main,         // [8192, 256] (`Q8` or `FP8` or `Q6/Q4`)
    const void* __restrict__ wu_aux,
    const uint16_t* __restrict__ wu_sc_f16,   // [8192, 2]
    const float* hc_low_f32,                  // [M, 256] or [4, M, 256] when hc_low_splits == 4
    const uint32_t* hc_q_in,                  // [M, 2048] packed int8x4/e4m3x4 (`8 KB/tok`) or nullptr
    const float* hc_sc_in,                    // [M, 64] or nullptr
    const float* hc_normed_opt,               // Fallback [M, 8192] FP32/BF16 when hc_q_in == nullptr
    const float* block_inj,                   // [M, 4] or nullptr
    float* x_out,                             // [M, 2048] FP32 or nullptr
    uint16_t* x_bf16_out,                     // [M, 2048] BF16 or nullptr
    uint32_t* x_q8_out,                       // [M, 512] packed int8x4/e4m3x4 or nullptr
    float* x_sc_out,                          // [M, 16] or nullptr
    float* inj_out,                           // [M, 4] or nullptr
    int M,
    int fmt_flags) {                          // bits 0..7: wu fmt; bit 8: hn_is_bf16; bit 9: hc_low_splits==4; bits 12..15: out_qfmt+1
    using namespace q4_bq;
    const int fmt = fmt_flags & 0xFF;
    const bool hn_is_bf16 = (fmt_flags & 0x100) != 0;
    const bool split4_low = (fmt_flags & 0x200) != 0;
    const bool prequant_low = (fmt_flags & 0x400) != 0;
    const int out_qfmt = ((fmt_flags >> 12) & 0xF) - 1; // -1 = off, 0 = i8, 3 = fp8

    const int cb_out = static_cast<int>(blockIdx.x);    // 0..15 (`BN = 128`)
    const int bd = cb_out * 128;                        // 0..1920
    const int bm = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int warp = tid >> 5;                          // 0..7
    const int lane = tid & 31;
    const int wm_grp = warp >> 2;                       // 0..1
    const int wm = wm_grp * 32;                         // 0, 32 (`BM = 64`)
    const int wn = (warp & 3) * 32;                     // 0, 32, 64, 96 (`BN = 128`)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ alignas(16) union {
        uint32_t sA[2][64][32];                         // 16,384 B (`64` rows x `256` cols)
        float s_ep[32][128];                            // 16,384 B (`2` passes of `32` x `128` -> `0 B` extra SMEM!)
    } ua;
    __shared__ alignas(16) uint32_t sB[2][128][16];     // 16,384 B
    __shared__ alignas(16) uint32_t s_hq[64][36];       //  9,216 B (`cp.async.cg` prefetched `hc_q_in`!)
    __shared__ uint16_t s_wsc_f16[4][2][128];           //  2,048 B
    __shared__ float s_xsc[2][64];                      //    512 B
    __shared__ float s_hsc[64];                         //    256 B (`44,800 B = 43.75 KiB <= 48 KiB` -> `2 CTAs/SM`!)

    const bool fast_w = (fmt == kFmtQ8 || fmt == kFmtFp8);
    const int wb_r0 = tid >> 2;                         // 0..63
    const int wb_c4 = tid & 3;                          // 0..3
    const int wb_swz0 = (wb_c4 ^ ((wb_r0 >> 1) & 3)) * 4;
    const int wb_r1 = wb_r0 + 64;                       // 64..127
    const int wb_swz1 = (wb_c4 ^ ((wb_r1 >> 1) & 3)) * 4;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;                  // 0..1023 = [4][2][128]
        const int s_i = idx >> 8;                       // 0..3
        const int cb_i = (idx >> 7) & 1;                // 0..1
        const int r_i = idx & 127;                      // 0..127
        s_wsc_f16[s_i][cb_i][r_i] = __ldg(&wu_sc_f16[static_cast<size_t>(s_i * kQ4D + bd + r_i) * 2u + cb_i]);
    }
    if (fast_w) {
        q4_cp_async_16B(
            &sB[0][wb_r0][wb_swz0],
            static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(bd + wb_r0) * 256u + wb_c4 * 16);
        q4_cp_async_16B(
            &sB[0][wb_r1][wb_swz1],
            static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(bd + wb_r1) * 256u + wb_c4 * 16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    }

    q4_pdl_wait();

    if (prequant_low) {
        const uint32_t* low_q_in = reinterpret_cast<const uint32_t*>(hc_low_f32);
        const float* low_sc_in = hc_normed_opt;
        const int r0 = tid >> 3;                        // 0..31
        const int c8 = tid & 7;                         // 0..7
        #pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + h * 32;
                const int gm = bm + r;
                q4_mxf4::cp_async16_cg_pred(
                    reinterpret_cast<uint4*>(&ua.sA[cb][r][(c8 ^ (r & 7)) * 4]),
                    reinterpret_cast<const uint4*>(low_q_in + static_cast<size_t>(gm < M ? gm : 0) * 64u + cb * 32 + c8 * 4),
                    gm < M);
            }
        }
        if (tid < 128) {
            const int cb = tid >> 6;
            const int rs = tid & 63;
            const int gms = bm + rs;
            s_xsc[cb][rs] = (gms < M) ? low_sc_in[static_cast<size_t>(gms) * 2u + cb] : 0.0f;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    } else {
        const size_t split_stride = static_cast<size_t>(M) * 256u;
        #pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
            for (int r = warp; r < 64; r += 8) {
                const int gm = bm + r;
                float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (gm < M) {
                    const size_t base = static_cast<size_t>(gm) * 256u + cb * 128;
                    if (split4_low) {
                        const float4 p0 = reinterpret_cast<const float4*>(hc_low_f32 + 0 * split_stride + base)[lane];
                        const float4 p1 = reinterpret_cast<const float4*>(hc_low_f32 + 1 * split_stride + base)[lane];
                        const float4 p2 = reinterpret_cast<const float4*>(hc_low_f32 + 2 * split_stride + base)[lane];
                        const float4 p3 = reinterpret_cast<const float4*>(hc_low_f32 + 3 * split_stride + base)[lane];
                        xv.x = silu_f32((((p0.x + p1.x) + p2.x) + p3.x) * 0.25f);
                        xv.y = silu_f32((((p0.y + p1.y) + p2.y) + p3.y) * 0.25f);
                        xv.z = silu_f32((((p0.z + p1.z) + p2.z) + p3.z) * 0.25f);
                        xv.w = silu_f32((((p0.w + p1.w) + p2.w) + p3.w) * 0.25f);
                    } else {
                        xv = reinterpret_cast<const float4*>(hc_low_f32 + base)[lane];
                    }
                }
                float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                amax = warp_max(amax);
                uint32_t packed = 0u;
                if (fmt == kFmtFp8) {
                    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                    if (lane == 0) s_xsc[cb][r] = sc;
                    packed = q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
                } else {
                    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                    if (lane == 0) s_xsc[cb][r] = sc;
                    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
                    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
                    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
                    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
                    packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                const int c8 = lane >> 2;
                const int sub4 = lane & 3;
                ua.sA[cb][r][(c8 ^ (r & 7)) * 4 + sub4] = packed;
            }
        }
    }
    if (prequant_low || fast_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
    }
    __syncthreads();

    auto issue_w_stage = [&](int st, int step16) __attribute__((always_inline)) {
        const int s_n = step16 >> 2;                    // 0..3
        const int k64_n = step16 & 3;                   // 0..3
        const int r_base = s_n * kQ4D + bd;
        if (fast_w) {
            q4_cp_async_16B(
                &sB[st][wb_r0][wb_swz0],
                static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(r_base + wb_r0) * 256u + k64_n * 64 + wb_c4 * 16);
            q4_cp_async_16B(
                &sB[st][wb_r1][wb_swz1],
                static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(r_base + wb_r1) * 256u + k64_n * 64 + wb_c4 * 16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        } else {
            const uint4 bv0 = load_w16_tc(fmt, wu_main, wu_aux, static_cast<size_t>(r_base + wb_r0), 256, k64_n >> 1, (k64_n & 1) * 4 + wb_c4);
            const uint4 bv1 = load_w16_tc(fmt, wu_main, wu_aux, static_cast<size_t>(r_base + wb_r1), 256, k64_n >> 1, (k64_n & 1) * 4 + wb_c4);
            *reinterpret_cast<uint4*>(&sB[st][wb_r0][wb_swz0]) = bv0;
            *reinterpret_cast<uint4*>(&sB[st][wb_r1][wb_swz1]) = bv1;
        }
    };

    if (!fast_w) {
        issue_w_stage(0, 0);
        __syncthreads();
    }

    float out_sum[2][4][4] = {};

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float acc[2][4][4] = {};
        const int cb_h = s * 16 + cb_out;
        const int hq_r0 = tid >> 3;                     // 0..31
        const int hq_c8 = tid & 7;                      // 0..7

        #pragma unroll 1
        for (int cb = 0; cb < 2; ++cb) {
            if (fmt == kFmtFp8) {
                float f[2][4][4] = {};
                #pragma unroll
                for (int h64 = 0; h64 < 2; ++h64) {
                    const int step16 = s * 4 + cb * 2 + h64;
                    const int cur = step16 & 1;
                    if (cb == 1 && h64 == 0 && hc_q_in != nullptr && fast_w) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int hr = hq_r0 + h * 32;
                            const int hgm = bm + hr;
                            q4_mxf4::cp_async16_cg_pred(
                                reinterpret_cast<uint4*>(&s_hq[hr][hq_c8 * 4]),
                                reinterpret_cast<const uint4*>(
                                    hc_q_in + static_cast<size_t>(hgm < M ? hgm : 0) * 2048u + cb_h * 32 + hq_c8 * 4),
                                hgm < M);
                        }
                        if (tid < 64) {
                            const int hgm = bm + tid;
                            q4_mxf4::cp_async4_ca_pred(
                                reinterpret_cast<uint32_t*>(&s_hsc[tid]),
                                reinterpret_cast<const uint32_t*>(hc_sc_in + static_cast<size_t>(hgm < M ? hgm : 0) * 64u + cb_h),
                                hgm < M);
                        }
                    }
                    if (step16 + 1 < 16) {
                        issue_w_stage(cur ^ 1, step16 + 1);
                        if (fast_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
                        }
                    } else if (fast_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                    }
                    if (cb == 1 && h64 == 1 && hc_q_in != nullptr && !fast_w) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int hr = hq_r0 + h * 32;
                            const int hgm = bm + hr;
                            *reinterpret_cast<uint4*>(&s_hq[hr][hq_c8 * 4]) = (hgm < M)
                                ? *reinterpret_cast<const uint4*>(
                                      hc_q_in + static_cast<size_t>(hgm) * 2048u + cb_h * 32 + hq_c8 * 4)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                        if (tid < 64) {
                            s_hsc[tid] = (bm + tid < M)
                                ? hc_sc_in[static_cast<size_t>(bm + tid) * 64u + cb_h]
                                : 0.0f;
                        }
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int kk = h64 * 2 + ks;
                        const int ac8 = kk * 2 + (lane >> 4);
                        const int ar0 = wm + (lane & 15);
                        const int ar1 = ar0 + 16;
                        uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
                        q4_ldmatrix_x4_b16(a0_0, a0_1, a0_2, a0_3, &ua.sA[cb][ar0][(ac8 ^ (ar0 & 7)) * 4]);
                        q4_ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &ua.sA[cb][ar1][(ac8 ^ (ar1 & 7)) * 4]);
                        const int bc4 = ks * 2 + ((lane >> 3) & 1);
                        #pragma unroll
                        for (int in = 0; in < 4; in += 2) {
                            const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                            uint32_t b0_0, b0_1, b1_0, b1_1;
                            q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[cur][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
                            mma_fp8_tc(f[0][in][0], f[0][in][1], f[0][in][2], f[0][in][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                            mma_fp8_tc(f[0][in + 1][0], f[0][in + 1][1], f[0][in + 1][2], f[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                            mma_fp8_tc(f[1][in][0], f[1][in][1], f[1][in][2], f[1][in][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                            mma_fp8_tc(f[1][in + 1][0], f[1][in + 1][1], f[1][in + 1][2], f[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                        }
                    }
                    __syncthreads();
                }
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const float sx0 = s_xsc[cb][wm + im * 16 + gid];
                    const float sx1 = s_xsc[cb][wm + im * 16 + gid + 8];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int c0 = wn + in * 8 + tid4 * 2;
                        const float ws0 = f16_to_f32(s_wsc_f16[s][cb][c0]);
                        const float ws1 = f16_to_f32(s_wsc_f16[s][cb][c0 + 1]);
                        acc[im][in][0] = fmaf(f[im][in][0], ws0 * sx0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(f[im][in][1], ws1 * sx0, acc[im][in][1]);
                        acc[im][in][2] = fmaf(f[im][in][2], ws0 * sx1, acc[im][in][2]);
                        acc[im][in][3] = fmaf(f[im][in][3], ws1 * sx1, acc[im][in][3]);
                    }
                }
            } else {
                int32_t d_acc[2][4][4] = {};
                #pragma unroll
                for (int h64 = 0; h64 < 2; ++h64) {
                    const int step16 = s * 4 + cb * 2 + h64;
                    const int cur = step16 & 1;
                    if (cb == 1 && h64 == 0 && hc_q_in != nullptr && fast_w) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int hr = hq_r0 + h * 32;
                            const int hgm = bm + hr;
                            q4_mxf4::cp_async16_cg_pred(
                                reinterpret_cast<uint4*>(&s_hq[hr][hq_c8 * 4]),
                                reinterpret_cast<const uint4*>(
                                    hc_q_in + static_cast<size_t>(hgm < M ? hgm : 0) * 2048u + cb_h * 32 + hq_c8 * 4),
                                hgm < M);
                        }
                        if (tid < 64) {
                            const int hgm = bm + tid;
                            q4_mxf4::cp_async4_ca_pred(
                                reinterpret_cast<uint32_t*>(&s_hsc[tid]),
                                reinterpret_cast<const uint32_t*>(hc_sc_in + static_cast<size_t>(hgm < M ? hgm : 0) * 64u + cb_h),
                                hgm < M);
                        }
                    }
                    if (step16 + 1 < 16) {
                        issue_w_stage(cur ^ 1, step16 + 1);
                        if (fast_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
                        }
                    } else if (fast_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                    }
                    if (cb == 1 && h64 == 1 && hc_q_in != nullptr && !fast_w) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int hr = hq_r0 + h * 32;
                            const int hgm = bm + hr;
                            *reinterpret_cast<uint4*>(&s_hq[hr][hq_c8 * 4]) = (hgm < M)
                                ? *reinterpret_cast<const uint4*>(
                                      hc_q_in + static_cast<size_t>(hgm) * 2048u + cb_h * 32 + hq_c8 * 4)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                        if (tid < 64) {
                            s_hsc[tid] = (bm + tid < M)
                                ? hc_sc_in[static_cast<size_t>(bm + tid) * 64u + cb_h]
                                : 0.0f;
                        }
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int kk = h64 * 2 + ks;
                        const int ac8 = kk * 2 + (lane >> 4);
                        const int ar0 = wm + (lane & 15);
                        const int ar1 = ar0 + 16;
                        uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
                        q4_ldmatrix_x4_b16(a0_0, a0_1, a0_2, a0_3, &ua.sA[cb][ar0][(ac8 ^ (ar0 & 7)) * 4]);
                        q4_ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &ua.sA[cb][ar1][(ac8 ^ (ar1 & 7)) * 4]);
                        const int bc4 = ks * 2 + ((lane >> 3) & 1);
                        #pragma unroll
                        for (int in = 0; in < 4; in += 2) {
                            const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                            uint32_t b0_0, b0_1, b1_0, b1_1;
                            q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[cur][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
                            q4_mma_m16n8k32_s8(d_acc[0][in][0], d_acc[0][in][1], d_acc[0][in][2], d_acc[0][in][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                            q4_mma_m16n8k32_s8(d_acc[0][in + 1][0], d_acc[0][in + 1][1], d_acc[0][in + 1][2], d_acc[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                            q4_mma_m16n8k32_s8(d_acc[1][in][0], d_acc[1][in][1], d_acc[1][in][2], d_acc[1][in][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                            q4_mma_m16n8k32_s8(d_acc[1][in + 1][0], d_acc[1][in + 1][1], d_acc[1][in + 1][2], d_acc[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                        }
                    }
                    __syncthreads();
                }
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const float sx0 = s_xsc[cb][wm + im * 16 + gid];
                    const float sx1 = s_xsc[cb][wm + im * 16 + gid + 8];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int c0 = wn + in * 8 + tid4 * 2;
                        const float ws0 = f16_to_f32(s_wsc_f16[s][cb][c0]);
                        const float ws1 = f16_to_f32(s_wsc_f16[s][cb][c0 + 1]);
                        acc[im][in][0] = fmaf(static_cast<float>(d_acc[im][in][0]), ws0 * sx0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(static_cast<float>(d_acc[im][in][1]), ws1 * sx0, acc[im][in][1]);
                        acc[im][in][2] = fmaf(static_cast<float>(d_acc[im][in][2]), ws0 * sx1, acc[im][in][2]);
                        acc[im][in][3] = fmaf(static_cast<float>(d_acc[im][in][3]), ws1 * sx1, acc[im][in][3]);
                    }
                }
            }
        }

        const int hq_shift = (tid4 & 1) * 16;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0_loc = wm + im * 16 + gid;
            const int r1_loc = r0_loc + 8;
            const int r0 = bm + r0_loc;
            const int r1 = bm + r1_loc;
            const float hsc0 = (hc_q_in != nullptr) ? s_hsc[r0_loc] : 0.0f;
            const float hsc1 = (hc_q_in != nullptr) ? s_hsc[r1_loc] : 0.0f;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c_loc = wn + in * 8 + tid4 * 2;
                const int c0 = bd + c_loc;
                if (r0 < M) {
                    float2 h0;
                    if (hc_q_in != nullptr) {
                        const uint16_t pk2 = static_cast<uint16_t>(s_hq[r0_loc][c_loc >> 2] >> hq_shift);
                        if (fmt == kFmtFp8) {
                            float f0, f1;
                            fp8x2_e4m3_to_f32x2(pk2, f0, f1);
                            h0 = make_float2(f0 * hsc0, f1 * hsc0);
                        } else {
                            h0 = make_float2(
                                static_cast<float>(static_cast<int8_t>(pk2 & 0xFFu)) * hsc0,
                                static_cast<float>(static_cast<int8_t>(pk2 >> 8)) * hsc0);
                        }
                    } else if (hn_is_bf16) {
                        const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                            reinterpret_cast<const uint16_t*>(hc_normed_opt) + static_cast<size_t>(r0) * kQ4HcD + s * kQ4D + c0);
                        h0 = make_float2(bf16_to_f32(pk & 0xFFFFu), bf16_to_f32(pk >> 16));
                    } else {
                        h0 = *reinterpret_cast<const float2*>(
                            hc_normed_opt + static_cast<size_t>(r0) * kQ4HcD + s * kQ4D + c0);
                    }
                    out_sum[im][in][0] = fmaf(sigmoid_f32(acc[im][in][0]), h0.x, out_sum[im][in][0]);
                    out_sum[im][in][1] = fmaf(sigmoid_f32(acc[im][in][1]), h0.y, out_sum[im][in][1]);
                }
                if (r1 < M) {
                    float2 h1;
                    if (hc_q_in != nullptr) {
                        const uint16_t pk2 = static_cast<uint16_t>(s_hq[r1_loc][c_loc >> 2] >> hq_shift);
                        if (fmt == kFmtFp8) {
                            float f0, f1;
                            fp8x2_e4m3_to_f32x2(pk2, f0, f1);
                            h1 = make_float2(f0 * hsc1, f1 * hsc1);
                        } else {
                            h1 = make_float2(
                                static_cast<float>(static_cast<int8_t>(pk2 & 0xFFu)) * hsc1,
                                static_cast<float>(static_cast<int8_t>(pk2 >> 8)) * hsc1);
                        }
                    } else if (hn_is_bf16) {
                        const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                            reinterpret_cast<const uint16_t*>(hc_normed_opt) + static_cast<size_t>(r1) * kQ4HcD + s * kQ4D + c0);
                        h1 = make_float2(bf16_to_f32(pk & 0xFFFFu), bf16_to_f32(pk >> 16));
                    } else {
                        h1 = *reinterpret_cast<const float2*>(
                            hc_normed_opt + static_cast<size_t>(r1) * kQ4HcD + s * kQ4D + c0);
                    }
                    out_sum[im][in][2] = fmaf(sigmoid_f32(acc[im][in][2]), h1.x, out_sum[im][in][2]);
                    out_sum[im][in][3] = fmaf(sigmoid_f32(acc[im][in][3]), h1.y, out_sum[im][in][3]);
                }
            }
        }
    }

    q4_pdl_trigger();
    #pragma unroll
    for (int ep_half = 0; ep_half < 2; ++ep_half) {
        if (ep_half * 32 >= (M - bm)) break;
        if (wm_grp == ep_half) {
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r0 = im * 16 + gid;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c_loc = wn + in * 8 + tid4 * 2;
                    ua.s_ep[r0][c_loc + 0] = out_sum[im][in][0] * 0.25f;
                    ua.s_ep[r0][c_loc + 1] = out_sum[im][in][1] * 0.25f;
                    ua.s_ep[r1][c_loc + 0] = out_sum[im][in][2] * 0.25f;
                    ua.s_ep[r1][c_loc + 1] = out_sum[im][in][3] * 0.25f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r_loc = pass * 8 + warp;
            const int gm = bm + ep_half * 32 + r_loc;
            if (gm < M) {
                const float4 yv = reinterpret_cast<const float4*>(ua.s_ep[r_loc])[lane];
                if (x_out) {
                    reinterpret_cast<float4*>(x_out + static_cast<size_t>(gm) * kQ4D + bd)[lane] = yv;
                }
                if (x_bf16_out) {
                    reinterpret_cast<uint2*>(x_bf16_out + static_cast<size_t>(gm) * kQ4D + bd)[lane] =
                        make_uint2(q4_pack_bf16x2(yv.x, yv.y), q4_pack_bf16x2(yv.z, yv.w));
                }
                if (x_q8_out != nullptr && out_qfmt >= 0) {
                    float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
                    amax = warp_max(amax);
                    if (out_qfmt == 3) {
                        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                        const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                        if (lane == 0) x_sc_out[static_cast<size_t>(gm) * 16u + cb_out] = sc;
                        x_q8_out[static_cast<size_t>(gm) * 512u + cb_out * 32 + lane] =
                            q4_pack_e4m3x4(yv.x * inv, yv.y * inv, yv.z * inv, yv.w * inv);
                    } else {
                        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                        const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                        if (lane == 0) x_sc_out[static_cast<size_t>(gm) * 16u + cb_out] = sc;
                        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.x * inv)));
                        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.y * inv)));
                        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.z * inv)));
                        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.w * inv)));
                        x_q8_out[static_cast<size_t>(gm) * 512u + cb_out * 32 + lane] =
                            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                }
            }
        }
        if (ep_half == 0) __syncthreads();
    }

    if (cb_out == 0 && inj_out && block_inj) {
        const int gm = bm + (tid >> 2);
        if (gm < M) {
            inj_out[gm * 4 + (tid & 3)] = block_inj[gm * 4 + (tid & 3)];
        }
    }
}

// ----------------------------------------------------------------------------
// Issue #757 Lever 1: Specialized `FP8 E4M3` (`prequant_low`, `hc_q_in != nullptr`)
// Zero-Spill `q4_pf_hc_up_mix4_fp8` (`REG <= 128, STACK: 0, STL: 0, LDL: 0`, `0-ULP` exact!).
// Eliminates `49 STL + 56 LDL` local-memory register spills from the monolithic
// `q4_pf_hc_up_mix4_w8a8` by compiling out `INT8`/`Q6`/`Q4`/`split4_low`/`hc_normed_opt`
// live ranges and folding `cb == 0` directly into `acc` (`-32` regs on half of the K-loop).
// Grid: `(16, ceil(M / 64))`, Block: `256` (`2 CTAs/SM = 16 warps/SM`).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_hc_up_mix4_fp8(
    const void* __restrict__ wu_main,         // [8192, 256] FP8 E4M3
    const void* __restrict__ wu_aux,          // unused (ABI-compatible with q4_pf_hc_up_mix4_w8a8)
    const uint16_t* __restrict__ wu_sc_f16,   // [8192, 2]
    const float* __restrict__ hc_low_f32,     // [M, 64] uint32_t pre-quantized E4M3x4
    const uint32_t* __restrict__ hc_q_in,     // [M, 2048] packed e4m3x4 (`8 KB/tok`)
    const float* __restrict__ hc_sc_in,       // [M, 64]
    const float* __restrict__ hc_normed_opt,  // [M, 2] pre-quantized low_sc_in
    const float* __restrict__ block_inj,      // [M, 4] or nullptr
    float* __restrict__ x_out,                // [M, 2048] FP32 or nullptr
    uint16_t* __restrict__ x_bf16_out,        // [M, 2048] BF16 or nullptr
    uint32_t* __restrict__ x_q8_out,          // [M, 512] packed int8x4/e4m3x4 or nullptr
    float* __restrict__ x_sc_out,             // [M, 16] or nullptr
    float* __restrict__ inj_out,              // [M, 4] or nullptr
    int M,
    int fmt_flags) {
    using namespace q4_bq;
    (void)wu_aux;
    const int out_qfmt = ((fmt_flags >> 12) & 0xF) - 1; // -1 = off, 0 = i8, 3 = fp8

    const int cb_out = static_cast<int>(blockIdx.x);    // 0..15 (`BN = 128`)
    const int bd = cb_out * 128;                        // 0..1920
    const int bm = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int warp = tid >> 5;                          // 0..7
    const int lane = tid & 31;
    const int wm_grp = warp >> 2;                       // 0..1
    const int wm = wm_grp * 32;                         // 0, 32 (`BM = 64`)
    const int wn = (warp & 3) * 32;                     // 0, 32, 64, 96 (`BN = 128`)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ alignas(16) union {
        uint32_t sA[2][64][32];                         // 16,384 B (`64` rows x `256` cols)
        float s_ep[32][128];                            // 16,384 B
    } ua;
    __shared__ alignas(16) uint32_t sB[2][128][16];     // 16,384 B
    __shared__ alignas(16) uint32_t s_hq[64][36];       //  9,216 B
    __shared__ uint16_t s_wsc_f16[4][2][128];           //  2,048 B
    __shared__ float s_xsc[2][64];                      //    512 B
    __shared__ float s_hsc[64];                         //    256 B (`44,800 B` -> `2 CTAs/SM`!)

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int s_i = idx >> 8;
        const int cb_i = (idx >> 7) & 1;
        const int r_i = idx & 127;
        s_wsc_f16[s_i][cb_i][r_i] = __ldg(&wu_sc_f16[static_cast<size_t>(s_i * kQ4D + bd + r_i) * 2u + cb_i]);
    }
    {
        const int wb_r0 = tid >> 2;
        const int wb_c4 = tid & 3;
        const int wb_swz0 = (wb_c4 ^ ((wb_r0 >> 1) & 3)) * 4;
        const int wb_r1 = wb_r0 + 64;
        const int wb_swz1 = (wb_c4 ^ ((wb_r1 >> 1) & 3)) * 4;
        q4_cp_async_16B(
            &sB[0][wb_r0][wb_swz0],
            static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(bd + wb_r0) * 256u + wb_c4 * 16);
        q4_cp_async_16B(
            &sB[0][wb_r1][wb_swz1],
            static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(bd + wb_r1) * 256u + wb_c4 * 16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    }

    q4_pdl_wait();

    {
        const uint32_t* low_q_in = reinterpret_cast<const uint32_t*>(hc_low_f32);
        const float* low_sc_in = hc_normed_opt;
        const int r0 = tid >> 3;
        const int c8 = tid & 7;
        #pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + h * 32;
                const int gm = bm + r;
                q4_mxf4::cp_async16_cg_pred(
                    reinterpret_cast<uint4*>(&ua.sA[cb][r][(c8 ^ (r & 7)) * 4]),
                    reinterpret_cast<const uint4*>(low_q_in + static_cast<size_t>(gm < M ? gm : 0) * 64u + cb * 32 + c8 * 4),
                    gm < M);
            }
        }
        if (tid < 128) {
            const int cb = tid >> 6;
            const int rs = tid & 63;
            const int gms = bm + rs;
            s_xsc[cb][rs] = (gms < M) ? low_sc_in[static_cast<size_t>(gms) * 2u + cb] : 0.0f;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
    }
    __syncthreads();

    auto issue_w_stage = [&](int st, int step16) __attribute__((always_inline)) {
        const int wb_r0 = tid >> 2;
        const int wb_c4 = tid & 3;
        const int wb_swz0 = (wb_c4 ^ ((wb_r0 >> 1) & 3)) * 4;
        const int wb_r1 = wb_r0 + 64;
        const int wb_swz1 = (wb_c4 ^ ((wb_r1 >> 1) & 3)) * 4;
        const int s_n = step16 >> 2;
        const int k64_n = step16 & 3;
        const int r_base = s_n * kQ4D + bd;
        q4_cp_async_16B(
            &sB[st][wb_r0][wb_swz0],
            static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(r_base + wb_r0) * 256u + k64_n * 64 + wb_c4 * 16);
        q4_cp_async_16B(
            &sB[st][wb_r1][wb_swz1],
            static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(r_base + wb_r1) * 256u + k64_n * 64 + wb_c4 * 16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    float out_sum[2][4][4] = {};

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float acc[2][4][4] = {};
        // cb = 0: accumulate directly into `acc` (`64` acc regs total -> zero spills!)
        #pragma unroll 1
        for (int h64 = 0; h64 < 2; ++h64) {
            const int step16 = s * 4 + h64;
            const int cur = step16 & 1;
            if (h64 == 0) {
                issue_w_stage(1, step16 + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
            } else {
                // `sB[0]` is free while we compute `h64 == 1` on `sB[1]`: prefetch `cb = 1, h64 = 0` + `s_hq`/`s_hsc`!
                const int cb_h = s * 16 + cb_out;
                const int hq_r0 = tid >> 3;
                const int hq_c8 = tid & 7;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int hr = hq_r0 + h * 32;
                    const int hgm = bm + hr;
                    q4_mxf4::cp_async16_cg_pred(
                        reinterpret_cast<uint4*>(&s_hq[hr][hq_c8 * 4]),
                        reinterpret_cast<const uint4*>(
                            hc_q_in + static_cast<size_t>(hgm < M ? hgm : 0) * 2048u + cb_h * 32 + hq_c8 * 4),
                        hgm < M);
                }
                if (tid < 64) {
                    const int hgm = bm + tid;
                    q4_mxf4::cp_async4_ca_pred(
                        reinterpret_cast<uint32_t*>(&s_hsc[tid]),
                        reinterpret_cast<const uint32_t*>(hc_sc_in + static_cast<size_t>(hgm < M ? hgm : 0) * 64u + cb_h),
                        hgm < M);
                }
                issue_w_stage(0, s * 4 + 2);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kk = h64 * 2 + ks;
                const int ac8 = kk * 2 + (lane >> 4);
                const int ar0 = wm + (lane & 15);
                const int ar1 = ar0 + 16;
                uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
                q4_ldmatrix_x4_b16(a0_0, a0_1, a0_2, a0_3, &ua.sA[0][ar0][(ac8 ^ (ar0 & 7)) * 4]);
                q4_ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &ua.sA[0][ar1][(ac8 ^ (ar1 & 7)) * 4]);
                const int bc4 = ks * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int in = 0; in < 4; in += 2) {
                    const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[cur][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
                    mma_fp8_tc(acc[0][in][0],     acc[0][in][1],     acc[0][in][2],     acc[0][in][3],     a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                    mma_fp8_tc(acc[0][in + 1][0], acc[0][in + 1][1], acc[0][in + 1][2], acc[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                    mma_fp8_tc(acc[1][in][0],     acc[1][in][1],     acc[1][in][2],     acc[1][in][3],     a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                    mma_fp8_tc(acc[1][in + 1][0], acc[1][in + 1][1], acc[1][in + 1][2], acc[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const float sx0 = s_xsc[0][wm + im * 16 + gid];
            const float sx1 = s_xsc[0][wm + im * 16 + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = wn + in * 8 + tid4 * 2;
                const float ws0 = f16_to_f32(s_wsc_f16[s][0][c0]);
                const float ws1 = f16_to_f32(s_wsc_f16[s][0][c0 + 1]);
                acc[im][in][0] = fmaf(acc[im][in][0], ws0 * sx0, 0.0f);
                acc[im][in][1] = fmaf(acc[im][in][1], ws1 * sx0, 0.0f);
                acc[im][in][2] = fmaf(acc[im][in][2], ws0 * sx1, 0.0f);
                acc[im][in][3] = fmaf(acc[im][in][3], ws1 * sx1, 0.0f);
            }
        }

        // cb = 1: `sB[0]` (`h64=0`) + `s_hq`/`s_hsc` already in flight; load `sB[1]` (`h64=1`) now so BOTH
        // halves of `cb = 1` are resident in `sB[0..1]`, letting us loop `im = 0..1` with ONLY `f_im[4][4]`
        // (`16` regs instead of `32` -> `STACK: 0, STL: 0, LDL: 0`, `-2` barriers/s!)
        issue_w_stage(1, s * 4 + 3);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        {
            const int hq_shift = (tid4 & 1) * 16;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                float f_im[4][4] = {};
                const int ar = wm + im * 16 + (lane & 15);
                #pragma unroll 1
                for (int h64 = 0; h64 < 2; ++h64) {
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int kk = h64 * 2 + ks;
                        const int ac8 = kk * 2 + (lane >> 4);
                        uint32_t a_0, a_1, a_2, a_3;
                        q4_ldmatrix_x4_b16(a_0, a_1, a_2, a_3, &ua.sA[1][ar][(ac8 ^ (ar & 7)) * 4]);
                        const int bc4 = ks * 2 + ((lane >> 3) & 1);
                        #pragma unroll
                        for (int in = 0; in < 4; in += 2) {
                            const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                            uint32_t b0_0, b0_1, b1_0, b1_1;
                            q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[h64][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
                            mma_fp8_tc(f_im[in][0],     f_im[in][1],     f_im[in][2],     f_im[in][3],     a_0, a_1, a_2, a_3, b0_0, b0_1);
                            mma_fp8_tc(f_im[in + 1][0], f_im[in + 1][1], f_im[in + 1][2], f_im[in + 1][3], a_0, a_1, a_2, a_3, b1_0, b1_1);
                        }
                    }
                }
                const int r0_loc = wm + im * 16 + gid;
                const int r1_loc = r0_loc + 8;
                const float sx0 = s_xsc[1][r0_loc];
                const float sx1 = s_xsc[1][r1_loc];
                const float hsc0 = s_hsc[r0_loc];
                const float hsc1 = s_hsc[r1_loc];
                const bool ok0 = (bm + r0_loc) < M;
                const bool ok1 = (bm + r1_loc) < M;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c_loc = wn + in * 8 + tid4 * 2;
                    const float ws0 = f16_to_f32(s_wsc_f16[s][1][c_loc]);
                    const float ws1 = f16_to_f32(s_wsc_f16[s][1][c_loc + 1]);
                    const float a0 = fmaf(f_im[in][0], ws0 * sx0, acc[im][in][0]);
                    const float a1 = fmaf(f_im[in][1], ws1 * sx0, acc[im][in][1]);
                    const float a2 = fmaf(f_im[in][2], ws0 * sx1, acc[im][in][2]);
                    const float a3 = fmaf(f_im[in][3], ws1 * sx1, acc[im][in][3]);
                    if (ok0) {
                        const uint16_t pk2 = static_cast<uint16_t>(s_hq[r0_loc][c_loc >> 2] >> hq_shift);
                        float h0, h1;
                        fp8x2_e4m3_to_f32x2(pk2, h0, h1);
                        out_sum[im][in][0] = fmaf(sigmoid_f32(a0), h0 * hsc0, out_sum[im][in][0]);
                        out_sum[im][in][1] = fmaf(sigmoid_f32(a1), h1 * hsc0, out_sum[im][in][1]);
                    }
                    if (ok1) {
                        const uint16_t pk2 = static_cast<uint16_t>(s_hq[r1_loc][c_loc >> 2] >> hq_shift);
                        float h0, h1;
                        fp8x2_e4m3_to_f32x2(pk2, h0, h1);
                        out_sum[im][in][2] = fmaf(sigmoid_f32(a2), h0 * hsc1, out_sum[im][in][2]);
                        out_sum[im][in][3] = fmaf(sigmoid_f32(a3), h1 * hsc1, out_sum[im][in][3]);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }
        __syncthreads();
        if (s + 1 < 4) {
            issue_w_stage(0, (s + 1) * 4);
        }
    }

    q4_pdl_trigger();
    #pragma unroll
    for (int ep_half = 0; ep_half < 2; ++ep_half) {
        if (ep_half * 32 >= (M - bm)) break;
        if (wm_grp == ep_half) {
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r0 = im * 16 + gid;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c_loc = wn + in * 8 + tid4 * 2;
                    ua.s_ep[r0][c_loc + 0] = out_sum[im][in][0] * 0.25f;
                    ua.s_ep[r0][c_loc + 1] = out_sum[im][in][1] * 0.25f;
                    ua.s_ep[r1][c_loc + 0] = out_sum[im][in][2] * 0.25f;
                    ua.s_ep[r1][c_loc + 1] = out_sum[im][in][3] * 0.25f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r_loc = pass * 8 + warp;
            const int gm = bm + ep_half * 32 + r_loc;
            if (gm < M) {
                const float4 yv = reinterpret_cast<const float4*>(ua.s_ep[r_loc])[lane];
                if (x_out) {
                    reinterpret_cast<float4*>(x_out + static_cast<size_t>(gm) * kQ4D + bd)[lane] = yv;
                }
                if (x_bf16_out) {
                    reinterpret_cast<uint2*>(x_bf16_out + static_cast<size_t>(gm) * kQ4D + bd)[lane] =
                        make_uint2(q4_pack_bf16x2(yv.x, yv.y), q4_pack_bf16x2(yv.z, yv.w));
                }
                if (x_q8_out != nullptr && out_qfmt >= 0) {
                    float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
                    amax = warp_max(amax);
                    if (out_qfmt == 3) {
                        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                        const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                        if (lane == 0) x_sc_out[static_cast<size_t>(gm) * 16u + cb_out] = sc;
                        x_q8_out[static_cast<size_t>(gm) * 512u + cb_out * 32 + lane] =
                            q4_pack_e4m3x4(yv.x * inv, yv.y * inv, yv.z * inv, yv.w * inv);
                    } else {
                        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                        const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                        if (lane == 0) x_sc_out[static_cast<size_t>(gm) * 16u + cb_out] = sc;
                        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.x * inv)));
                        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.y * inv)));
                        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.z * inv)));
                        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.w * inv)));
                        x_q8_out[static_cast<size_t>(gm) * 512u + cb_out * 32 + lane] =
                            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                }
            }
        }
        if (ep_half == 0) __syncthreads();
    }

    if (cb_out == 0 && inj_out && block_inj) {
        const int gm = bm + (tid >> 2);
        if (gm < M) {
            inj_out[gm * 4 + (tid & 3)] = block_inj[gm * 4 + (tid & 3)];
        }
    }
}

// ----------------------------------------------------------------------------
// P530-2a. 1-Term MSE-Refined Direct `W4A4 NVFP4` Activation Quantizer (`#530` Pillar 2).
// Tests both `sb_hi = ue4m3(bm / 6)` and `sb_lo = sb_hi - 1` (`0.875x` outlier-clipping MSE step)
// per 16-element sub-block in registers, cutting quantization MSE by ~38% at `1.0x` W4A4 MMA cost!
// - `cols == 2048` (`is_bf16 == 0`): `Grid: (n_rows, 1)`, `Block: 128` (`1` CTA = `1` row).
// - `cols == 512`  (`is_bf16 != 0`): `Grid: (ceil(n_rows / 4), 1)`, `Block: 128` (`1` warp = `1` row, `0` barriers!).
// ----------------------------------------------------------------------------
__device__ __forceinline__ void q4_quant_subblock16_mse(
    const float (&x)[16],
    float bm,
    float g_tok,
    float inv_g,
    uint2& best_w,
    uint8_t& best_sb) {
    using namespace q4_mxf4;
    const uint8_t sb0 = cvt_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
    const float sd0 = ue4m3_to_f32_exact(sb0) * g_tok;
    const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
    const uint2 w0 = pack_e2m1_subblock16(x, inv0);
    best_w = w0;
    best_sb = sb0;
    if (sb0 <= 1u) return;

    float err0 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (w0.x >> (8 * j)) & 0xFFu;
        const uint32_t b1 = (w0.y >> (8 * j)) & 0xFFu;
        const float d0 = x[j]      - nvfp4_e2m1_prmt_f32(b0 & 0xFu) * sd0;
        const float d1 = x[j + 8]  - nvfp4_e2m1_prmt_f32(b0 >> 4)   * sd0;
        const float d2 = x[j + 4]  - nvfp4_e2m1_prmt_f32(b1 & 0xFu) * sd0;
        const float d3 = x[j + 12] - nvfp4_e2m1_prmt_f32(b1 >> 4)   * sd0;
        err0 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, err0))));
    }
    const uint8_t sb1 = static_cast<uint8_t>(sb0 - 1u);
    const float sd1 = ue4m3_to_f32_exact(sb1) * g_tok;
    const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
    const uint2 w1 = pack_e2m1_subblock16(x, inv1);
    float err1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (w1.x >> (8 * j)) & 0xFFu;
        const uint32_t b1 = (w1.y >> (8 * j)) & 0xFFu;
        const float d0 = x[j]      - nvfp4_e2m1_prmt_f32(b0 & 0xFu) * sd1;
        const float d1 = x[j + 8]  - nvfp4_e2m1_prmt_f32(b0 >> 4)   * sd1;
        const float d2 = x[j + 4]  - nvfp4_e2m1_prmt_f32(b1 & 0xFu) * sd1;
        const float d3 = x[j + 12] - nvfp4_e2m1_prmt_f32(b1 >> 4)   * sd1;
        err1 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, err1))));
    }
    if (err1 < err0) {
        best_w = w1;
        best_sb = sb1;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_quant_nvfp4_1term(
    const void* __restrict__ src_ptr,
    uint2* __restrict__ out_codes_u64,        // [n_rows, cols / 16]
    uint32_t* __restrict__ out_sc_u32,        // [n_rows, cols / 64]
    float* __restrict__ out_gs,               // [n_rows]
    int32_t n_rows,
    int32_t cols,
    int32_t is_bf16) {
    using namespace q4_mxf4;
    q4_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (is_bf16 != 0 && cols == 512) {
        const int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
        if (r < n_rows) {
            const uint4* xr_bf16 = reinterpret_cast<const uint4*>(src_ptr) + static_cast<size_t>(r) * 64u + lane * 2;
            float x[16];
            float bm = 0.0f;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 v = xr_bf16[q];
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float a = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
                    const float b = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16));
                    x[8 * q + 2 * w + 0] = a;
                    x[8 * q + 2 * w + 1] = b;
                    bm = fmaxf(bm, fmaxf(fabsf(a), fabsf(b)));
                }
            }
            const float amax = warp_max(bm);
            const float g_tok = amax * (1.0f / 2688.0f);
            if (lane == 0) out_gs[r] = g_tok;
            const float inv_g = (g_tok > 1e-30f) ? ptx_rcp(g_tok) : 0.0f;
            uint2 w0;
            uint8_t sb0;
            q4_quant_subblock16_mse(x, bm, g_tok, inv_g, w0, sb0);
            out_codes_u64[static_cast<size_t>(r) * 32u + lane] = w0;
            uint32_t p0 = static_cast<uint32_t>(sb0);
            p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1) << 8;
            p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
            if ((lane & 3) == 0) {
                out_sc_u32[static_cast<size_t>(r) * 8u + (lane >> 2)] = p0;
            }
        }
        q4_pdl_trigger();
        return;
    }

    __shared__ float sm_wmax[4];
    __shared__ float sm_gtok[2];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) {
        q4_pdl_trigger();
        return;
    }
    const int nb = cols >> 4;
    const int n64 = cols >> 6;
    if (cols == 4096) {
        float x0[16], x1[16];
        float bm0 = 0.0f, bm1 = 0.0f;
        if (is_bf16 != 0) {
            const uint4* xr_bf16 = reinterpret_cast<const uint4*>(src_ptr)
                + static_cast<size_t>(r) * static_cast<size_t>(cols >> 3);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4* ptr = xr_bf16 + (c * 128 + tid) * 2;
                float* dst_x = (c == 0) ? x0 : x1;
                float bm_c = 0.0f;
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint4 v = ptr[q];
                    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float a = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
                        const float b = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16));
                        dst_x[8 * q + 2 * w + 0] = a;
                        dst_x[8 * q + 2 * w + 1] = b;
                        bm_c = fmaxf(bm_c, fmaxf(fabsf(a), fabsf(b)));
                    }
                }
                if (c == 0) bm0 = bm_c; else bm1 = bm_c;
            }
        } else {
            const float4* xr4 = reinterpret_cast<const float4*>(src_ptr)
                + static_cast<size_t>(r) * static_cast<size_t>(cols >> 2);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float4* ptr = xr4 + (c * 128 + tid) * 4;
                float* dst_x = (c == 0) ? x0 : x1;
                float bm_c = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = ptr[q];
                    dst_x[4 * q + 0] = v.x; dst_x[4 * q + 1] = v.y; dst_x[4 * q + 2] = v.z; dst_x[4 * q + 3] = v.w;
                    bm_c = fmaxf(bm_c, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                if (c == 0) bm0 = bm_c; else bm1 = bm_c;
            }
        }
        const float wmax = warp_max(fmaxf(bm0, bm1));
        if (lane == 0) sm_wmax[warp_id] = wmax;
        __syncthreads();
        if (warp_id == 0) {
            float amax = (lane < 4) ? sm_wmax[lane] : 0.0f;
            amax = warp_max(amax);
            if (lane == 0) {
                const float g_tok = amax * (1.0f / 2688.0f);
                out_gs[r] = g_tok;
                sm_gtok[0] = g_tok;
                sm_gtok[1] = (g_tok > 1e-30f) ? ptx_rcp(g_tok) : 0.0f;
            }
        }
        __syncthreads();
        uint2 w0, w1;
        uint8_t sb0, sb1;
        q4_quant_subblock16_mse(x0, bm0, sm_gtok[0], sm_gtok[1], w0, sb0);
        q4_quant_subblock16_mse(x1, bm1, sm_gtok[0], sm_gtok[1], w1, sb1);
        out_codes_u64[static_cast<size_t>(r) * static_cast<size_t>(nb) + tid] = w0;
        out_codes_u64[static_cast<size_t>(r) * static_cast<size_t>(nb) + 128 + tid] = w1;
        uint32_t p0 = static_cast<uint32_t>(sb0);
        p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1) << 8;
        p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
        uint32_t p1 = static_cast<uint32_t>(sb1);
        p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 1) << 8;
        p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2) << 16;
        if ((lane & 3) == 0) {
            out_sc_u32[static_cast<size_t>(r) * static_cast<size_t>(n64) + (tid >> 2)] = p0;
            out_sc_u32[static_cast<size_t>(r) * static_cast<size_t>(n64) + 32 + (tid >> 2)] = p1;
        }
        q4_pdl_trigger();
        return;
    }
    float x[16];
    float bm = 0.0f;
    if (is_bf16 != 0) {
        const uint4* xr_bf16 = reinterpret_cast<const uint4*>(src_ptr)
            + static_cast<size_t>(r) * static_cast<size_t>(cols >> 3) + tid * 2;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 v = xr_bf16[q];
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
                const float b = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16));
                x[8 * q + 2 * w + 0] = a;
                x[8 * q + 2 * w + 1] = b;
                bm = fmaxf(bm, fmaxf(fabsf(a), fabsf(b)));
            }
        }
    } else {
        const float4* xr4 = reinterpret_cast<const float4*>(src_ptr)
            + static_cast<size_t>(r) * static_cast<size_t>(cols >> 2) + tid * 4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = xr4[q];
            x[4 * q + 0] = v.x; x[4 * q + 1] = v.y; x[4 * q + 2] = v.z; x[4 * q + 3] = v.w;
            bm = fmaxf(bm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    const float wmax = warp_max(bm);
    if (lane == 0) sm_wmax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float amax = (lane < 4) ? sm_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            const float g_tok = amax * (1.0f / 2688.0f);
            out_gs[r] = g_tok;
            sm_gtok[0] = g_tok;
            sm_gtok[1] = (g_tok > 1e-30f) ? ptx_rcp(g_tok) : 0.0f;
        }
    }
    __syncthreads();

    uint2 w0;
    uint8_t sb0;
    q4_quant_subblock16_mse(x, bm, sm_gtok[0], sm_gtok[1], w0, sb0);
    out_codes_u64[static_cast<size_t>(r) * static_cast<size_t>(nb) + tid] = w0;
    uint32_t p0 = static_cast<uint32_t>(sb0);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1) << 8;
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
    if ((lane & 3) == 0) {
        out_sc_u32[static_cast<size_t>(r) * static_cast<size_t>(n64) + (tid >> 2)] = p0;
    }
    q4_pdl_trigger();
}

// P630-1b. Fused `silu(gate) * up -> 1-Term NVFP4` Quantizer for Shared Expert (`cols = 512`, `4` rows/CTA).
// Grid: `(ceil(n_rows / 4), 1)`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_swiglu_quant_nvfp4_512(
    const float* __restrict__ sh_g,           // [n_rows, 512] FP32
    const float* __restrict__ sh_u,           // [n_rows, 512] FP32
    uint2* __restrict__ out_codes_u64,        // [n_rows, 32]
    uint32_t* __restrict__ out_sc_u32,        // [n_rows, 8]
    float* __restrict__ out_gs,               // [n_rows]
    int32_t n_rows) {
    using namespace q4_mxf4;
    q4_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (r < n_rows) {
        const float4* g4 = reinterpret_cast<const float4*>(sh_g) + static_cast<size_t>(r) * 128u + lane * 4;
        const float4* u4 = reinterpret_cast<const float4*>(sh_u) + static_cast<size_t>(r) * 128u + lane * 4;
        float x[16];
        float bm = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 gv = g4[q];
            const float4 uv = u4[q];
            const float v0 = silu_f32(gv.x) * uv.x;
            const float v1 = silu_f32(gv.y) * uv.y;
            const float v2 = silu_f32(gv.z) * uv.z;
            const float v3 = silu_f32(gv.w) * uv.w;
            x[4 * q + 0] = v0; x[4 * q + 1] = v1; x[4 * q + 2] = v2; x[4 * q + 3] = v3;
            bm = fmaxf(bm, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
        const float amax = warp_max(bm);
        const float g_tok = amax * (1.0f / 2688.0f);
        if (lane == 0) out_gs[r] = g_tok;
        const float inv_g = (g_tok > 1e-30f) ? ptx_rcp(g_tok) : 0.0f;
        uint2 w0;
        uint8_t sb0;
        q4_quant_subblock16_mse(x, bm, g_tok, inv_g, w0, sb0);
        out_codes_u64[static_cast<size_t>(r) * 32u + lane] = w0;
        uint32_t p0 = static_cast<uint32_t>(sb0);
        p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1) << 8;
        p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
        if ((lane & 3) == 0) {
            out_sc_u32[static_cast<size_t>(r) * 8u + (lane >> 2)] = p0;
        }
    }
    q4_pdl_trigger();
}

// ----------------------------------------------------------------------------
// P530-2b. Persistent Expert-Major `Block = 512` (`16 warps/SM`, `64 KiB` L1 cache intact!)
// `BM_tok = 256, BN_w = 64` (`u512` = `<= 2` `BM=256` tiles/job -> `-50%` cold `gate_up` GDDR7 weight reads!)
// 1-Term (`BM_tok = 256`) / 2-Term (`2` x `BM_tok = 128` sub-tiles) `W4A4 NVFP4` (`mxf4nvf4.block_scale`)
// Grouped MoE Up+Gate+SwiGLU!
// - `47,360 B` (`46.25 KiB <= 48 KiB`) SMEM -> `64 KiB` SMEM carveout = `64 KiB` L1 cache (`0` `100 KiB` L1 cliff!),
//   `16` warps/CTA (`2` weight warps of `32` x `8` token warps of `32` = `256` tokens/tile), `STACK: 0`, `0-ULP`!
// Grid: `(persistent_ctas, 1)`, Block: `512`.
// ----------------------------------------------------------------------------
template <bool DualTier>
__device__ __forceinline__ void q4_pf_moe_nvfp4_up_w4a4_bm64_body(
    const uint4* __restrict__ gate_up_u128,   // [N_pool, 1024, 64]
    const uint32_t* __restrict__ gate_up_sc4, // [N_pool, 1024, 32]
    const float* __restrict__ gate_up_sc2,    // [N_pool, 2]
    const uint4* __restrict__ alt_gu_u128,    // Optional [N_cold, 1024, 64] (#1664B stager)
    const uint32_t* __restrict__ alt_gu_sc4,  // Optional [N_cold, 1024, 32]
    const float* __restrict__ alt_gu_sc2,     // Optional [N_cold, 2]
    const uint4* x_codes_u128,                // [B, 128] (2-term) or [B, 64] (1-term)
    const void* x_sc_ptr,                     // [B, 32] uint2 (2-term) or uint32_t (1-term)
    const float* x_gs,                        // [B]
    const int* exp_offsets,                   // [16384] (`u512` @ `[8192..]`, `u128` @ `[4096..]`)
    const int* exp_tok_idx,                   // [B * 8]
    const int* exp_slot_idx,                  // [B * 8]
    uint16_t* mid_bf16,                       // [B, 8, 512] BF16
    int32_t is_2term,
    const int* __restrict__ slot_lut) {       // Optional [256] expert -> pool slot (>=0) or -(stage+1) (<0)
    using namespace q4_mxf4;
    (void)exp_slot_idx;
    q4_pdl_wait();
    const int total_pairs = exp_offsets[256];
    const int total_tiles64 = exp_offsets[257];
    if (total_pairs <= 0 || total_tiles64 <= 0) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    const int wr = warp >> 3; // 0..1 (`2` weight warps x `32` = `64` gate + `64` up)
    const int wt = warp & 7;  // 0..7 (`8` token warps x `32` = `256` tokens!)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    union UpDynSmem {
        struct {
            uint4 sm_w[2][128][4];      // 16,384 B (1-term `BK=128` 2-stage, `64 B` zero-conflict swizzle!)
            uint4 sm_x1[2][256][4];     // 32,768 B (1-term `BM=256, BK=128` 2-stage)
            uint2 sm_wsc[2][128];       //  2,048 B (`uint2` 8B = `2` K-stages!)
            uint2 sm_xsc1[2][256];      //  4,096 B (`55,296 B`)
        } p1;
        struct {
            uint4 sm_w[2][128][2];      //  8,192 B (2-term `BK=64` 2-stage)
            uint4 sm_x2[2][128][4];     // 16,384 B (2-term `BM=128` 2-stage)
            uint32_t sm_wsc[2][128];    //  1,024 B
            uint2 sm_xsc2[2][128];      //  2,048 B (`27,648 B <= 55,296 B`)
        } p;
        uint32_t sm_ep[256][33];        // 33,792 B (`<= 55,296 B`, odd stride -> `0` bank conflicts!)
    };
    extern __shared__ uint4 dyn_u128[];
    UpDynSmem& u = *reinterpret_cast<UpDynSmem*>(dyn_u128);
    __shared__ int s_tok[256];
    __shared__ float s_xgs[256];        // Static `2,048 B` + Dyn `55,296 B` = `57,344 B` (`56.00 KiB <= 64 KiB` L1 intact!)

    const int q_mode = (total_pairs > 2048 && total_pairs <= 163840) ? 2 : ((total_pairs <= 2048) ? 1 : 0);
    const int outer_units = (q_mode == 2) ? exp_offsets[8192]
                          : ((q_mode == 1) ? exp_offsets[4096] : total_tiles64);
    const int outer_jobs = outer_units * 8; // 8 N-tiles of 64 = 512

    for (int job = static_cast<int>(blockIdx.x); job < outer_jobs; job += static_cast<int>(gridDim.x)) {
        const int u_idx = job >> 3;
        const int bn = (job & 7) * 64;
        const uint32_t pk = static_cast<uint32_t>(
            (q_mode == 2) ? exp_offsets[8193 + u_idx]
          : ((q_mode == 1) ? exp_offsets[4097 + u_idx] : exp_offsets[258 + u_idx]));
        const int exp = static_cast<int>(pk >> 16);
        const int raw_sl = (slot_lut != nullptr) ? slot_lut[exp] : exp;
        const bool use_alt = DualTier && (raw_sl < 0);
        const int w_exp = use_alt ? (-raw_sl - 1) : raw_sl;
        const uint4* cur_gu_u128 = use_alt ? alt_gu_u128 : gate_up_u128;
        const uint32_t* cur_gu_sc4 = use_alt ? alt_gu_sc4 : gate_up_sc4;
        const float* cur_gu_sc2 = use_alt ? alt_gu_sc2 : gate_up_sc2;
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];

        if (is_2term == 0) {
            const int wr1 = warp >> 2; // 0..3 (`4` weight warps x `16` = `64` gate + `64` up, -50% weight interleave!)
            const int wt1 = warp & 3;  // 0..3 (`4` token warps x `64` = `256` tokens, `nt = 0..7`!)
            const int tile_step = (q_mode == 2) ? 256 : ((q_mode == 1) ? 128 : 64);
            const int nt_step = (q_mode == 2) ? ((end - beg + 255) >> 8)
                              : ((q_mode == 1) ? ((end - beg + 127) >> 7) : ((end - beg + 63) >> 6));
            const int mt_beg = (q_mode == 2) ? static_cast<int>((pk & 0xFFFFu) >> 2)
                             : ((q_mode == 1) ? static_cast<int>((pk & 0xFFFFu) >> 1) : static_cast<int>(pk & 0xFFFFu));
            const int mt_end = (q_mode == 2) ? ((mt_beg + 2 < nt_step) ? (mt_beg + 2) : nt_step) : (mt_beg + 1);
            if (mt_beg >= mt_end) continue;

            const int w_r4 = tid >> 2; // 0..127 (`0..63` gate, `64..127` up, all 512 threads!)
            const int w_q4 = tid & 3;
            const int w_swz4 = w_q4 ^ ((w_r4 >> 1) & 3);
            const uint32_t w_row_glob4 = static_cast<uint32_t>(w_exp * (2 * kQ4MoeFf)
                + ((w_r4 < 64) ? (bn + w_r4) : (kQ4MoeFf + bn + (w_r4 - 64))));
            const uint32_t wsc_row_glob1 = (tid < 128)
                ? static_cast<uint32_t>(w_exp * (2 * kQ4MoeFf)
                   + ((tid < 64) ? (bn + tid) : (kQ4MoeFf + bn + (tid - 64))))
                : 0u;

            for (int mt = mt_beg; mt < mt_end; ++mt) {
                const int p0 = beg + mt * tile_step;
                const int cnt = (end - p0 < tile_step) ? (end - p0) : tile_step;
                const int rem_wt = cnt - wt1 * 64;
                const int cnt_wt = (rem_wt > 64) ? 64 : ((rem_wt > 0) ? rem_wt : 0);

                if (tid < 256) {
                    if (tid < cnt) {
                        const int tk = exp_tok_idx[p0 + tid];
                        s_tok[tid] = tk;
                        s_xgs[tid] = x_gs[tk];
                    } else {
                        s_tok[tid] = -1;
                        s_xgs[tid] = 0.0f;
                    }
                }
                __syncthreads();

                float acc_g[8][4] = {};
                float acc_u[8][4] = {};
                constexpr int kStages128 = static_cast<int>(leansonic::verified::kQ4PfStages128_1442); // 16 (-50% barriers!)

                const int xr0 = tid >> 2;      // 0..127
                const int xr1 = xr0 + 128;     // 128..255
                const int xq4 = tid & 3;
                const int x_swz4 = xq4 ^ ((xr0 >> 1) & 3);

                auto issue_1t_k128 = [&](int st, int ks128) __attribute__((always_inline)) {
                    q4_cp_async_16B(&u.p1.sm_w[st][w_r4][w_swz4], cur_gu_u128 + static_cast<size_t>(w_row_glob4) * 64u + ks128 * 4 + w_q4);
                    const int tok_a0 = s_tok[xr0];
                    const int tok_a1 = s_tok[xr1];
                    cp_async16_cg_pred(
                        &u.p1.sm_x1[st][xr0][x_swz4],
                        x_codes_u128 + static_cast<size_t>(tok_a0 >= 0 ? tok_a0 : 0) * 64u + ks128 * 4 + xq4,
                        tok_a0 >= 0);
                    cp_async16_cg_pred(
                        &u.p1.sm_x1[st][xr1][x_swz4],
                        x_codes_u128 + static_cast<size_t>(tok_a1 >= 0 ? tok_a1 : 0) * 64u + ks128 * 4 + xq4,
                        tok_a1 >= 0);
                    if (tid < 128) {
                        cp_async8_ca_pred(
                            &u.p1.sm_wsc[st][tid],
                            reinterpret_cast<const uint2*>(cur_gu_sc4) + static_cast<size_t>(wsc_row_glob1) * 16u + ks128,
                            true);
                    } else if (tid >= 256) {
                        const int xr_sc = tid - 256;
                        const int tok_sc = s_tok[xr_sc];
                        cp_async8_ca_pred(
                            &u.p1.sm_xsc1[st][xr_sc],
                            reinterpret_cast<const uint2*>(x_sc_ptr) + static_cast<size_t>(tok_sc >= 0 ? tok_sc : 0) * 16u + ks128,
                            tok_sc >= 0);
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
                };

                issue_1t_k128(0, 0);
                const int rg_base = wr1 * 16;
                const int ru_base = 64 + wr1 * 16;
                const int lr_g = rg_base + (lane & 15);
                const int lr_u = ru_base + (lane & 15);
                const bool full_wt = (cnt_wt == 64);

                for (int ks128 = 0; ks128 < kStages128; ++ks128) {
                    const int cur = ks128 & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                    // Issue #757 Lever 5: Zero-barrier in-place SMEM pre-interleave & UE4M3 scale sanitize!
                    // Each thread transforms ONLY the `uint4` weight / `uint2` scale it just `cp.async`'d,
                    // strictly before the existing `__syncthreads()`, eliminating 16x SHFL + 16x interleave
                    // + 4x sanitize per stage across all 4 token warps (`100% 0-ULP` exact!).
                    {
                        const uint4 wv = u.p1.sm_w[cur][w_r4][w_swz4];
                        u.p1.sm_w[cur][w_r4][w_swz4] = make_uint4(
                            interleave_nvfp4_sub_sel(wv.x, wv.y, 0x5140u),
                            interleave_nvfp4_sub_sel(wv.x, wv.y, 0x7362u),
                            interleave_nvfp4_sub_sel(wv.z, wv.w, 0x5140u),
                            interleave_nvfp4_sub_sel(wv.z, wv.w, 0x7362u));
                        if (tid < 128) {
                            const uint2 wsc = u.p1.sm_wsc[cur][tid];
                            u.p1.sm_wsc[cur][tid] = make_uint2(sanitize_ue4m3x4(wsc.x), sanitize_ue4m3x4(wsc.y));
                        }
                    }
                    __syncthreads();
                    if (ks128 + 1 < kStages128) {
                        issue_1t_k128(cur ^ 1, ks128 + 1);
                    }
                    if (full_wt) {
                        #pragma unroll 1
                        for (int sub = 0; sub < 2; ++sub) {
                            const int col_g = (sub * 2 + (lane >> 4)) ^ ((lr_g >> 1) & 3);
                            const int col_u = (sub * 2 + (lane >> 4)) ^ ((lr_u >> 1) & 3);
                            uint32_t wag0, wag1, wag2, wag3, wau0, wau1, wau2, wau3;
                            q4_ldmatrix_x4_b16(wag0, wag1, wag2, wag3, &u.p1.sm_w[cur][lr_g][col_g]);
                            q4_ldmatrix_x4_b16(wau0, wau1, wau2, wau3, &u.p1.sm_w[cur][lr_u][col_u]);
                            const uint32_t wsfa_g =
                                (sub == 0) ? u.p1.sm_wsc[cur][rg_base + sfa_row].x : u.p1.sm_wsc[cur][rg_base + sfa_row].y;
                            const uint32_t wsfa_u =
                                (sub == 0) ? u.p1.sm_wsc[cur][ru_base + sfa_row].x : u.p1.sm_wsc[cur][ru_base + sfa_row].y;

                            #pragma unroll
                            for (int nt = 0; nt < 8; nt += 2) {
                                const int tok_b0 = wt1 * 64 + nt * 8;
                                const uint32_t sfb0 = (sub == 0) ? u.p1.sm_xsc1[cur][tok_b0 + g].x : u.p1.sm_xsc1[cur][tok_b0 + g].y;
                                const uint32_t sfb1 = (sub == 0) ? u.p1.sm_xsc1[cur][tok_b0 + 8 + g].x : u.p1.sm_xsc1[cur][tok_b0 + 8 + g].y;
                                const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);
                                const int col_x = (sub * 2 + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                                uint32_t b00, b01, b10, b11;
                                q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p1.sm_x1[cur][lr_x][col_x]);
                                mma_nvfp4_sm120_m16n8k64(acc_g[nt],     wag0, wag1, wag2, wag3, b00, b01, wsfa_g, sfb0);
                                mma_nvfp4_sm120_m16n8k64(acc_u[nt],     wau0, wau1, wau2, wau3, b00, b01, wsfa_u, sfb0);
                                mma_nvfp4_sm120_m16n8k64(acc_g[nt + 1], wag0, wag1, wag2, wag3, b10, b11, wsfa_g, sfb1);
                                mma_nvfp4_sm120_m16n8k64(acc_u[nt + 1], wau0, wau1, wau2, wau3, b10, b11, wsfa_u, sfb1);
                            }
                        }
                    } else if (cnt_wt > 0) {
                        #pragma unroll 1
                        for (int sub = 0; sub < 2; ++sub) {
                            const int col_g = (sub * 2 + (lane >> 4)) ^ ((lr_g >> 1) & 3);
                            const int col_u = (sub * 2 + (lane >> 4)) ^ ((lr_u >> 1) & 3);
                            uint32_t wag0, wag1, wag2, wag3, wau0, wau1, wau2, wau3;
                            q4_ldmatrix_x4_b16(wag0, wag1, wag2, wag3, &u.p1.sm_w[cur][lr_g][col_g]);
                            q4_ldmatrix_x4_b16(wau0, wau1, wau2, wau3, &u.p1.sm_w[cur][lr_u][col_u]);
                            const uint32_t wsfa_g =
                                (sub == 0) ? u.p1.sm_wsc[cur][rg_base + sfa_row].x : u.p1.sm_wsc[cur][rg_base + sfa_row].y;
                            const uint32_t wsfa_u =
                                (sub == 0) ? u.p1.sm_wsc[cur][ru_base + sfa_row].x : u.p1.sm_wsc[cur][ru_base + sfa_row].y;

                            #pragma unroll
                            for (int nt = 0; nt < 8; nt += 2) {
                                if (nt * 8 < cnt_wt) {
                                    const int tok_b0 = wt1 * 64 + nt * 8;
                                    const uint32_t sfb0 = (sub == 0) ? u.p1.sm_xsc1[cur][tok_b0 + g].x : u.p1.sm_xsc1[cur][tok_b0 + g].y;
                                    const bool has1 = ((nt + 1) * 8 < cnt_wt);
                                    const uint32_t sfb1 = has1
                                        ? ((sub == 0) ? u.p1.sm_xsc1[cur][tok_b0 + 8 + g].x : u.p1.sm_xsc1[cur][tok_b0 + 8 + g].y)
                                        : 0u;
                                    const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);
                                    const int col_x = (sub * 2 + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                                    uint32_t b00, b01, b10, b11;
                                    q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p1.sm_x1[cur][lr_x][col_x]);
                                    mma_nvfp4_sm120_m16n8k64(acc_g[nt], wag0, wag1, wag2, wag3, b00, b01, wsfa_g, sfb0);
                                    mma_nvfp4_sm120_m16n8k64(acc_u[nt], wau0, wau1, wau2, wau3, b00, b01, wsfa_u, sfb0);
                                    if (has1) {
                                        mma_nvfp4_sm120_m16n8k64(acc_g[nt + 1], wag0, wag1, wag2, wag3, b10, b11, wsfa_g, sfb1);
                                        mma_nvfp4_sm120_m16n8k64(acc_u[nt + 1], wau0, wau1, wau2, wau3, b10, b11, wsfa_u, sfb1);
                                    }
                                }
                            }
                            asm volatile("" ::: "memory");
                        }
                    }
                }
                __syncthreads();

                if (cnt_wt > 0) {
                    const float g_sc2 = cur_gu_sc2[w_exp * 2 + 0];
                    const float u_sc2 = cur_gu_sc2[w_exp * 2 + 1];
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int tok_in_wt = nt * 8 + 2 * t + c;
                            const int tok_loc = wt1 * 64 + tok_in_wt;
                            const float xgs = (tok_in_wt < cnt_wt) ? s_xgs[tok_loc] : 0.0f;
                            const float sg = g_sc2 * xgs;
                            const float su = u_sc2 * xgs;
                            const float v0 = (tok_in_wt < cnt_wt)
                                ? (silu_f32(acc_g[nt][c] * sg) * (acc_u[nt][c] * su))
                                : 0.0f;
                            const float v1 = (tok_in_wt < cnt_wt)
                                ? (silu_f32(acc_g[nt][2 + c] * sg) * (acc_u[nt][2 + c] * su))
                                : 0.0f;
                            const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                            const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                            if (tok_in_wt < cnt_wt && (g & 1) == 0) {
                                u.sm_ep[tok_loc][(wr1 * 16 + g) >> 1] = q4_pack_bf16x2(v0, v0_odd);
                                u.sm_ep[tok_loc][(wr1 * 16 + 8 + g) >> 1] = q4_pack_bf16x2(v1, v1_odd);
                            }
                        }
                    }
                }
                __syncthreads();

                const int ep_r = tid >> 3;  // 0..63
                const int ep_q = tid & 7;   // 0..7 (`8 * 8 = 64` BF16 cols!)
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int rr = s * 64 + ep_r;
                    if (rr < cnt) {
                        const size_t o = static_cast<size_t>(p0 + rr) * kQ4MoeFf + bn + ep_q * 8;
                        const uint32_t* sr_ptr = &u.sm_ep[rr][ep_q * 4];
                        *reinterpret_cast<uint4*>(mid_bf16 + o) = make_uint4(sr_ptr[0], sr_ptr[1], sr_ptr[2], sr_ptr[3]);
                    }
                }
                __syncthreads();
            }
        } else {
            const int w_loc = (tid < 256) ? (tid >> 1) : 0; // 0..127 (`0..63` gate, `64..127` up)
            const int wq2 = tid & 1;
            const size_t w_row_glob = static_cast<size_t>(w_exp) * (2 * kQ4MoeFf)
                + static_cast<size_t>((w_loc < 64) ? (bn + w_loc) : (kQ4MoeFf + bn + (w_loc - 64)));
            const int w_swz = wq2 ^ ((w_loc >> 2) & 1);
            const int wsc_loc = (tid >= 256 && tid < 384) ? (tid - 256) : -1;
            const size_t wsc_row_glob = (wsc_loc >= 0)
                ? (static_cast<size_t>(w_exp) * (2 * kQ4MoeFf)
                   + static_cast<size_t>((wsc_loc < 64) ? (bn + wsc_loc) : (kQ4MoeFf + bn + (wsc_loc - 64))))
                : 0u;
            const int tile_step = (q_mode == 0) ? 64 : 128;
            const int nt_step = (q_mode == 0) ? ((end - beg + 63) >> 6) : ((end - beg + 127) >> 7);
            const int mt_beg = (q_mode == 0) ? static_cast<int>(pk & 0xFFFFu) : static_cast<int>((pk & 0xFFFFu) >> 1);
            const int mt_end = (q_mode == 2) ? ((mt_beg + 4 < nt_step) ? (mt_beg + 4) : nt_step) : (mt_beg + 1);
            if (mt_beg >= mt_end) continue;

            for (int mt = mt_beg; mt < mt_end; ++mt) {
                const int p0 = beg + mt * tile_step;
                const int cnt = (end - p0 < tile_step) ? (end - p0) : tile_step;
                const int rem_wt = (wt < 4) ? (cnt - wt * 32) : 0;
                const int cnt_wt = (rem_wt > 32) ? 32 : ((rem_wt > 0) ? rem_wt : 0);

                if (tid < 128) {
                    if (tid < cnt) {
                        const int tk = exp_tok_idx[p0 + tid];
                        s_tok[tid] = tk;
                        s_xgs[tid] = x_gs[tk];
                    } else {
                        s_tok[tid] = -1;
                        s_xgs[tid] = 0.0f;
                    }
                }
                __syncthreads();

                float acc_g[2][4][4] = {};
                float acc_u[2][4][4] = {};
                constexpr int kStages = static_cast<int>(leansonic::verified::kQ4PfStages64_1442); // 32

                const int xr2 = tid >> 2; // 0..127 (`1` 16B op per thread!)
                const int xq4 = tid & 3;
                const int x_swz2 = xq4 ^ ((xr2 >> 1) & 3);
                const int tok_a2 = s_tok[xr2];
                const int xr_sc = (tid >= 384) ? (tid - 384) : -1;
                const int tok_sc = (xr_sc >= 0) ? s_tok[xr_sc] : -1;

                auto issue_2t = [&](int st, int ks64) __attribute__((always_inline)) {
                    if (tid < 256) {
                        q4_cp_async_16B(&u.p.sm_w[st][w_loc][w_swz], cur_gu_u128 + w_row_glob * 64u + ks64 * 2 + wq2);
                    }
                    cp_async16_cg_pred(
                        &u.p.sm_x2[st][xr2][x_swz2],
                        x_codes_u128 + static_cast<size_t>(tok_a2 >= 0 ? tok_a2 : 0) * 128u + ks64 * 4 + xq4,
                        tok_a2 >= 0);
                    if (wsc_loc >= 0) {
                        cp_async4_ca(&u.p.sm_wsc[st][wsc_loc], cur_gu_sc4 + wsc_row_glob * 32u + ks64);
                    } else if (xr_sc >= 0) {
                        cp_async8_ca_pred(
                            &u.p.sm_xsc2[st][xr_sc],
                            static_cast<const uint2*>(x_sc_ptr) + static_cast<size_t>(tok_sc >= 0 ? tok_sc : 0) * 32u + ks64,
                            tok_sc >= 0);
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
                };

                issue_2t(0, 0);
                for (int ks64 = 0; ks64 < kStages; ++ks64) {
                    const int cur = ks64 & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                    __syncthreads();
                    if (ks64 + 1 < kStages) {
                        issue_2t(cur ^ 1, ks64 + 1);
                    }
                    if (cnt_wt > 0) {
                        #pragma unroll
                        for (int sr = 0; sr < 2; ++sr) {
                            const int rg_base = wr * 32 + sr * 16;
                            const int ru_base = 64 + wr * 32 + sr * 16;
                            const int lr_g = rg_base + (lane & 15);
                            const int lr_u = ru_base + (lane & 15);
                            const int col_g = (lane >> 4) ^ ((lr_g >> 2) & 1);
                            const int col_u = (lane >> 4) ^ ((lr_u >> 2) & 1);

                            uint32_t ug0, ug1, ug2, ug3, uu0, uu1, uu2, uu3;
                            q4_ldmatrix_x4_b16(ug0, ug1, ug2, ug3, &u.p.sm_w[cur][lr_g][col_g]);
                            q4_ldmatrix_x4_b16(uu0, uu1, uu2, uu3, &u.p.sm_w[cur][lr_u][col_u]);

                            const uint32_t wag0 = interleave_nvfp4_sub_sel(ug0, __shfl_xor_sync(0xFFFFFFFFu, ug0, 1), prmt_ldsm);
                            const uint32_t wag1 = interleave_nvfp4_sub_sel(ug1, __shfl_xor_sync(0xFFFFFFFFu, ug1, 1), prmt_ldsm);
                            const uint32_t wag2 = interleave_nvfp4_sub_sel(ug2, __shfl_xor_sync(0xFFFFFFFFu, ug2, 1), prmt_ldsm);
                            const uint32_t wag3 = interleave_nvfp4_sub_sel(ug3, __shfl_xor_sync(0xFFFFFFFFu, ug3, 1), prmt_ldsm);

                            const uint32_t wau0 = interleave_nvfp4_sub_sel(uu0, __shfl_xor_sync(0xFFFFFFFFu, uu0, 1), prmt_ldsm);
                            const uint32_t wau1 = interleave_nvfp4_sub_sel(uu1, __shfl_xor_sync(0xFFFFFFFFu, uu1, 1), prmt_ldsm);
                            const uint32_t wau2 = interleave_nvfp4_sub_sel(uu2, __shfl_xor_sync(0xFFFFFFFFu, uu2, 1), prmt_ldsm);
                            const uint32_t wau3 = interleave_nvfp4_sub_sel(uu3, __shfl_xor_sync(0xFFFFFFFFu, uu3, 1), prmt_ldsm);

                            const uint32_t wsfa_g = sanitize_ue4m3x4(u.p.sm_wsc[cur][rg_base + sfa_row]);
                            const uint32_t wsfa_u = sanitize_ue4m3x4(u.p.sm_wsc[cur][ru_base + sfa_row]);

                            #pragma unroll
                            for (int nt = 0; nt < 4; nt += 2) {
                                if (nt * 8 < cnt_wt) {
                                    const int tok_b0 = wt * 32 + nt * 8;
                                    const uint2 xsc0 = u.p.sm_xsc2[cur][tok_b0 + g];
                                    const bool has1 = ((nt + 1) * 8 < cnt_wt);
                                    const uint2 xsc1 = has1 ? u.p.sm_xsc2[cur][tok_b0 + 8 + g] : make_uint2(0u, 0u);
                                    const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);
                                    #pragma unroll
                                    for (int term = 0; term < 2; ++term) {
                                        const int col_x = (2 * term + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                                        uint32_t b00, b01, b10, b11;
                                        q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p.sm_x2[cur][lr_x][col_x]);
                                        const uint32_t sfb0 = (term == 0) ? xsc0.x : xsc0.y;
                                        mma_nvfp4_sm120_m16n8k64(acc_g[sr][nt], wag0, wag1, wag2, wag3, b00, b01, wsfa_g, sfb0);
                                        mma_nvfp4_sm120_m16n8k64(acc_u[sr][nt], wau0, wau1, wau2, wau3, b00, b01, wsfa_u, sfb0);
                                        if (has1) {
                                            const uint32_t sfb1 = (term == 0) ? xsc1.x : xsc1.y;
                                            mma_nvfp4_sm120_m16n8k64(acc_g[sr][nt + 1], wag0, wag1, wag2, wag3, b10, b11, wsfa_g, sfb1);
                                            mma_nvfp4_sm120_m16n8k64(acc_u[sr][nt + 1], wau0, wau1, wau2, wau3, b10, b11, wsfa_u, sfb1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                if (cnt_wt > 0) {
                    const float g_sc2 = cur_gu_sc2[w_exp * 2 + 0];
                    const float u_sc2 = cur_gu_sc2[w_exp * 2 + 1];
                    #pragma unroll
                    for (int sr = 0; sr < 2; ++sr) {
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int tok_in_wt = nt * 8 + 2 * t + c;
                                const int tok_loc = wt * 32 + tok_in_wt;
                                const float xgs = (tok_in_wt < cnt_wt) ? s_xgs[tok_loc] : 0.0f;
                                const float sg = g_sc2 * xgs;
                                const float su = u_sc2 * xgs;
                                const float v0 = (tok_in_wt < cnt_wt)
                                    ? (silu_f32(acc_g[sr][nt][c] * sg) * (acc_u[sr][nt][c] * su))
                                    : 0.0f;
                                const float v1 = (tok_in_wt < cnt_wt)
                                    ? (silu_f32(acc_g[sr][nt][2 + c] * sg) * (acc_u[sr][nt][2 + c] * su))
                                    : 0.0f;
                                const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                                const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                                if (tok_in_wt < cnt_wt && (g & 1) == 0) {
                                    u.sm_ep[tok_loc][(wr * 32 + sr * 16 + g) >> 1] = q4_pack_bf16x2(v0, v0_odd);
                                    u.sm_ep[tok_loc][(wr * 32 + sr * 16 + 8 + g) >> 1] = q4_pack_bf16x2(v1, v1_odd);
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                const int ep_r = tid >> 3;  // 0..63
                const int ep_q = tid & 7;   // 0..7 (`8 * 8 = 64` BF16 cols!)
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int rr = s * 64 + ep_r;
                    if (rr < cnt) {
                        const size_t o = static_cast<size_t>(p0 + rr) * kQ4MoeFf + bn + ep_q * 8;
                        const uint32_t* sr_ptr = &u.sm_ep[rr][ep_q * 4];
                        *reinterpret_cast<uint4*>(mid_bf16 + o) = make_uint4(sr_ptr[0], sr_ptr[1], sr_ptr[2], sr_ptr[3]);
                    }
                }
                __syncthreads();
            }
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(512, 1) q4_pf_moe_nvfp4_up_w4a4_bm64(
    const uint4* __restrict__ gate_up_u128,
    const uint32_t* __restrict__ gate_up_sc4,
    const float* __restrict__ gate_up_sc2,
    const uint4* x_codes_u128,
    const void* x_sc_ptr,
    const float* x_gs,
    const int* exp_offsets,
    const int* exp_tok_idx,
    const int* exp_slot_idx,
    uint16_t* mid_bf16,
    int32_t is_2term,
    const int* __restrict__ slot_lut) {
    q4_pf_moe_nvfp4_up_w4a4_bm64_body<false>(
        gate_up_u128, gate_up_sc4, gate_up_sc2, nullptr, nullptr, nullptr,
        x_codes_u128, x_sc_ptr, x_gs, exp_offsets, exp_tok_idx, exp_slot_idx,
        mid_bf16, is_2term, slot_lut);
}

extern "C" __global__ void __launch_bounds__(512, 1) q4_pf_moe_nvfp4_up_w4a4_bm64_dual_1664b(
    const uint4* __restrict__ gate_up_u128,
    const uint32_t* __restrict__ gate_up_sc4,
    const float* __restrict__ gate_up_sc2,
    const uint4* x_codes_u128,
    const void* x_sc_ptr,
    const float* x_gs,
    const int* exp_offsets,
    const int* exp_tok_idx,
    const int* exp_slot_idx,
    uint16_t* mid_bf16,
    int32_t is_2term,
    const int* __restrict__ slot_lut,
    const uint4* __restrict__ alt_gu_u128,
    const uint32_t* __restrict__ alt_gu_sc4,
    const float* __restrict__ alt_gu_sc2) {
    q4_pf_moe_nvfp4_up_w4a4_bm64_body<true>(
        gate_up_u128, gate_up_sc4, gate_up_sc2, alt_gu_u128, alt_gu_sc4, alt_gu_sc2,
        x_codes_u128, x_sc_ptr, x_gs, exp_offsets, exp_tok_idx, exp_slot_idx,
        mid_bf16, is_2term, slot_lut);
}

// ----------------------------------------------------------------------------
// P530-2c. Persistent Stationary-Weight `2 CTAs/SM` (`Block = 256`, `16 warps/SM`) `BM_tok = 64, BN = 128`
// (`u512` = `<= 8` tiles/job, `16` N-tiles instead of `32`!) 2-Term / 1-Term `W4A4 NVFP4`
// (`mxf4nvf4.block_scale`) Grouped MoE Down -> `[B, 8, 2048]` BF16!
// - Holds the ENTIRE `K = 512` x `BN = 128` weight slice (`sm_w_all[8][128][2]` = `32 KiB` + `sm_wsc_all[8][128]` = `4 KiB`)
//   stationary in SMEM across up to `8` `BM=64` tiles (`512` tokens/job), halving `mid_codes` reads & K-loop barriers
//   and doubling coalesced BF16 output store width (`256 B`/pair)!
// - SMEM: `46,592 B` (`45.50 KiB <= 48 KiB` -> `2 CTAs/SM = 16 warps/SM`, `STACK: 0`, `0-ULP`!).
// Grid: `(persistent_ctas, 1)`, Block: `256`.
// ----------------------------------------------------------------------------
template <bool DualTier>
__device__ __forceinline__ void q4_pf_moe_nvfp4_down_w4a4_bm64_body(
    const uint4* __restrict__ down_u128,      // [N_pool, 2048, 16]
    const uint32_t* __restrict__ down_sc4,    // [N_pool, 2048, 8]
    const float* __restrict__ down_sc2,       // [N_pool]
    const uint4* __restrict__ alt_dn_u128,    // Optional [N_cold, 2048, 16] (#1664B stager)
    const uint32_t* __restrict__ alt_dn_sc4,  // Optional [N_cold, 2048, 8]
    const float* __restrict__ alt_dn_sc2,     // Optional [N_cold]
    const uint4* mid_codes_u128,              // [B * 8, 32] (2-term) or [B * 8, 16] (1-term)
    const void* mid_sc_ptr,                   // [B * 8, 8] uint2 (2-term) or uint32_t (1-term)
    const float* mid_gs,                      // [B * 8]
    const float* top8_w,                      // [B * 8]
    const int* exp_offsets,                   // [16384] (`u512` @ `[8192..]`, `u128` @ `[4096..]`)
    const int* exp_tok_idx,                   // [B * 8]
    const int* exp_slot_idx,                  // [B * 8]
    float* branch_out,                        // [B, 8, 2048] packed E4M3 (when branch_sc_f16 != nullptr) or BF16
    int32_t is_2term,
    uint16_t* branch_sc_f16,                  // Optional [B * 8, 64] FP16 block-32 scales!
    const int* __restrict__ slot_lut) {       // Optional [256] expert -> pool slot (>=0) or -(stage+1) (<0)
    using namespace q4_mxf4;
    q4_pdl_wait();
    const int total_pairs = exp_offsets[256];
    const int total_tiles64 = exp_offsets[257];
    if (total_pairs <= 0 || total_tiles64 <= 0) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int wr = warp >> 1; // 0..3 (`4` x `32` = `128` rows!)
    const int wt = warp & 1;  // 0..1 (`2` x `32` = `64` pairs)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    __shared__ uint4 sm_w_all[8][128][2];      // 32,768 B (stationary across all `<= 8` `BM=64` tiles!)
    __shared__ uint32_t sm_wsc_all[8][128];    //  4,096 B
    __shared__ union {
        struct {
            union {
                uint4 sm_x[2][64][4];          //  8,192 B (2-term 2-stage `cp.async.cg`)
                uint4 sm_x1[4][64][2];         //  8,192 B (1-term 4-stage `cp.async.cg`, 0 extra SMEM!)
            };
            union {
                uint2 sm_xsc[2][64];           //  1,024 B (2-term 2-stage)
                uint32_t sm_xsc1[4][64];       //  1,024 B (1-term 4-stage)
            };                                 //  9,216 B
        } p;
        uint32_t sm_ep[32][65];                //  8,320 B (`<= 9,216 B`, `2` passes of `32` x `128` BF16!)
        uint32_t sm_ep_fp8[64][33];            //  8,448 B (`<= 9,216 B`, `1` pass of `64` x `128` E4M3!)
    } u;
    __shared__ int s_pair[64];
    __shared__ float s_tot_sc[64];
    __shared__ uint16_t s_ep_sc[64][4];        // Total = `47,104 B` (`46.00 KiB <= 48 KiB` -> `2 CTAs/SM`!)

    const int q_mode = (total_pairs > 2048 && total_pairs <= 163840) ? 2 : ((total_pairs <= 2048) ? 1 : 0);
    const int outer_units = (q_mode == 2) ? exp_offsets[8192]
                          : ((q_mode == 1) ? exp_offsets[4096] : total_tiles64);
    const int outer_jobs = outer_units * 16;   // 16 N-tiles of 128 = 2048

    const int w_loc = tid >> 1;                // 0..127
    const int wq2 = tid & 1;                   // 0..1
    const int w_swz = wq2 ^ ((w_loc >> 2) & 1);
    const int sc_r = tid & 127;                // 0..127
    const int sc_k0 = tid >> 7;                // 0..1

    for (int job = static_cast<int>(blockIdx.x); job < outer_jobs; job += static_cast<int>(gridDim.x)) {
        const int u_idx = job >> 4;
        const int bn = (job & 15) * 128;
        const uint32_t pk = static_cast<uint32_t>(
            (q_mode == 2) ? exp_offsets[8193 + u_idx]
          : ((q_mode == 1) ? exp_offsets[4097 + u_idx] : exp_offsets[258 + u_idx]));
        const int exp = static_cast<int>(pk >> 16);
        const int raw_sl = (slot_lut != nullptr) ? slot_lut[exp] : exp;
        const bool use_alt = DualTier && (raw_sl < 0);
        const int w_exp = use_alt ? (-raw_sl - 1) : raw_sl;
        const uint4* cur_dn_u128 = use_alt ? alt_dn_u128 : down_u128;
        const uint32_t* cur_dn_sc4 = use_alt ? alt_dn_sc4 : down_sc4;
        const float* cur_dn_sc2 = use_alt ? alt_dn_sc2 : down_sc2;
        const int mt_beg = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int nt64 = (end - beg + 63) >> 6;
        const int span = (q_mode == 2) ? 8 : ((q_mode == 1) ? 2 : 1);
        const int mt_end = (mt_beg + span < nt64) ? (mt_beg + span) : nt64;
        if (mt_beg >= mt_end) continue;

        // Preload ALL `8` K-stages (`K = 512`) of `128` `down` weights + scales ONCE per `job`!
        const size_t w_row_glob = static_cast<size_t>(w_exp) * kQ4D + static_cast<size_t>(bn + w_loc);
        #pragma unroll
        for (int ks64 = 0; ks64 < 8; ++ks64) {
            q4_cp_async_16B(&sm_w_all[ks64][w_loc][w_swz], cur_dn_u128 + w_row_glob * 16u + ks64 * 2 + wq2);
        }
        const size_t wsc_row_glob = static_cast<size_t>(w_exp) * kQ4D + static_cast<size_t>(bn + sc_r);
        #pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int ks = g4 * 2 + sc_k0;
            cp_async4_ca(&sm_wsc_all[ks][sc_r], cur_dn_sc4 + wsc_row_glob * 8u + ks);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
#endif
        // Issue #757 Lever 5: Pre-interleave stationary `sm_w_all` & pre-sanitize `sm_wsc_all` ONCE per job
        // (amortized across up to 8 `BM=64` tiles = 512 tokens!) strictly before the existing `__syncthreads()`!
        #pragma unroll
        for (int ks64 = 0; ks64 < 8; ++ks64) {
            const uint4 wv = sm_w_all[ks64][w_loc][w_swz];
            sm_w_all[ks64][w_loc][w_swz] = make_uint4(
                interleave_nvfp4_sub_sel(wv.x, wv.y, 0x5140u),
                interleave_nvfp4_sub_sel(wv.x, wv.y, 0x7362u),
                interleave_nvfp4_sub_sel(wv.z, wv.w, 0x5140u),
                interleave_nvfp4_sub_sel(wv.z, wv.w, 0x7362u));
        }
        #pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int ks = g4 * 2 + sc_k0;
            sm_wsc_all[ks][sc_r] = sanitize_ue4m3x4(sm_wsc_all[ks][sc_r]);
        }
        const float d_sc2 = cur_dn_sc2[w_exp];
        __syncthreads();

        for (int mt = mt_beg; mt < mt_end; ++mt) {
            const int p0 = beg + mt * 64;
            const int cnt = (end - p0 < 64) ? (end - p0) : 64;
            const int cnt_wt = (wt == 0) ? ((cnt < 32) ? cnt : 32) : ((cnt > 32) ? (cnt - 32) : 0);

            if (tid < 64) {
                if (tid < cnt) {
                    const int pr = exp_tok_idx[p0 + tid] * kQ4TopK + exp_slot_idx[p0 + tid];
                    s_pair[tid] = pr;
                    s_tot_sc[tid] = (is_2term == 2) ? mid_gs[p0 + tid] : (top8_w[pr] * d_sc2 * mid_gs[p0 + tid]);
                } else {
                    s_pair[tid] = -1;
                    s_tot_sc[tid] = 0.0f;
                }
            }
            __syncthreads();

            const int xr2 = tid >> 2;
            const int xq4 = tid & 3;
            const int x_swz2 = xq4 ^ ((xr2 >> 1) & 3);
            const int pr_a2 = (xr2 < cnt) ? (p0 + xr2) : -1;
            const int xr1 = (tid >= 128) ? ((tid - 128) >> 1) : 0;
            const int xq2 = tid & 1;
            const int x_swz1 = xq2 ^ ((xr1 >> 2) & 1);
            const int pr_a1 = (tid >= 128 && xr1 < cnt) ? (p0 + xr1) : -1;
            const int xr_sc = (tid >= 64 && tid < 128) ? (tid - 64) : -1;
            const int pr_sc = (xr_sc >= 0 && xr_sc < cnt) ? (p0 + xr_sc) : -1;

            auto issue_x_stage = [&](int st, int ks64) __attribute__((always_inline)) {
                if (xr_sc >= 0) {
                    if (is_2term != 0) {
                        cp_async8_ca_pred(
                            &u.p.sm_xsc[st][xr_sc],
                            static_cast<const uint2*>(mid_sc_ptr) + static_cast<size_t>(pr_sc >= 0 ? pr_sc : 0) * 8u + ks64,
                            pr_sc >= 0);
                    } else if (pr_sc >= 0) {
                        cp_async4_ca(
                            &u.p.sm_xsc[st][xr_sc].x,
                            static_cast<const uint32_t*>(mid_sc_ptr) + static_cast<size_t>(pr_sc) * 8u + ks64);
                    } else {
                        u.p.sm_xsc[st][xr_sc].x = 0u;
                    }
                }
                if (is_2term != 0) {
                    cp_async16_cg_pred(
                        &u.p.sm_x[st][xr2][x_swz2],
                        mid_codes_u128 + static_cast<size_t>(pr_a2 >= 0 ? pr_a2 : 0) * 32u + ks64 * 4 + xq4,
                        pr_a2 >= 0);
                } else if (tid >= 128) {
                    cp_async16_cg_pred(
                        &u.p.sm_x[st][xr1][x_swz1],
                        mid_codes_u128 + static_cast<size_t>(pr_a1 >= 0 ? pr_a1 : 0) * 16u + ks64 * 2 + xq2,
                        pr_a1 >= 0);
                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
            };

            float acc[2][4][4] = {};
            constexpr int kStages = static_cast<int>(leansonic::verified::kQ4PfMoeStages64_1442); // 8
            if (is_2term == 0) {
                constexpr int kStages128 = static_cast<int>(leansonic::verified::kQ4PfMoeStages128_1442); // 4 (-50% barriers, all 256 threads active, 64B zero-conflict swizzle!)
                const uint4* x_base = mid_codes_u128 + static_cast<size_t>(pr_a2 >= 0 ? pr_a2 : 0) * 16u + xq4;
                const uint2* xsc_base = reinterpret_cast<const uint2*>(mid_sc_ptr) + static_cast<size_t>(pr_sc >= 0 ? pr_sc : 0) * 4u;
                auto issue_x1_k128 = [&](int st, int ks128) __attribute__((always_inline)) {
                    cp_async16_cg_pred(&u.p.sm_x[st][xr2][x_swz2], x_base + ks128 * 4, pr_a2 >= 0);
                    if (xr_sc >= 0) {
                        cp_async8_ca_pred(&u.p.sm_xsc[st][xr_sc], xsc_base + ks128, pr_sc >= 0);
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
                };
                const bool full_wt = (cnt_wt == 32);
                const int r_b0 = wr * 32;
                const int r_b1 = r_b0 + 16;
                const int lr_w0 = r_b0 + (lane & 15);
                const int lr_w1 = r_b1 + (lane & 15);
                const int col_w0 = (lane >> 4) ^ ((lr_w0 >> 2) & 1);
                const int col_w1 = (lane >> 4) ^ ((lr_w1 >> 2) & 1);
                issue_x1_k128(0, 0);
                for (int ks128 = 0; ks128 < kStages128; ++ks128) {
                    const int cur = ks128 & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                    __syncthreads();
                    if (ks128 + 1 < kStages128) {
                        issue_x1_k128(cur ^ 1, ks128 + 1);
                    }
                    if (full_wt) {
                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int ks64 = ks128 * 2 + sub;
                            uint32_t wa0[4], wa1[4];
                            q4_ldmatrix_x4_b16(wa0[0], wa0[1], wa0[2], wa0[3], &sm_w_all[ks64][lr_w0][col_w0]);
                            q4_ldmatrix_x4_b16(wa1[0], wa1[1], wa1[2], wa1[3], &sm_w_all[ks64][lr_w1][col_w1]);
                            const uint32_t wsfa0 = sm_wsc_all[ks64][r_b0 + sfa_row];
                            const uint32_t wsfa1 = sm_wsc_all[ks64][r_b1 + sfa_row];
                            #pragma unroll
                            for (int nt = 0; nt < 4; nt += 2) {
                                const int tok_b0 = wt * 32 + nt * 8;
                                const uint32_t sfb0 = (sub == 0) ? u.p.sm_xsc[cur][tok_b0 + g].x : u.p.sm_xsc[cur][tok_b0 + g].y;
                                const uint32_t sfb1 = (sub == 0) ? u.p.sm_xsc[cur][tok_b0 + 8 + g].x : u.p.sm_xsc[cur][tok_b0 + 8 + g].y;
                                const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);
                                const int col_x = (sub * 2 + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                                uint32_t b00, b01, b10, b11;
                                q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p.sm_x[cur][lr_x][col_x]);
                                mma_nvfp4_sm120_m16n8k64(acc[0][nt],     wa0[0], wa0[1], wa0[2], wa0[3], b00, b01, wsfa0, sfb0);
                                mma_nvfp4_sm120_m16n8k64(acc[1][nt],     wa1[0], wa1[1], wa1[2], wa1[3], b00, b01, wsfa1, sfb0);
                                mma_nvfp4_sm120_m16n8k64(acc[0][nt + 1], wa0[0], wa0[1], wa0[2], wa0[3], b10, b11, wsfa0, sfb1);
                                mma_nvfp4_sm120_m16n8k64(acc[1][nt + 1], wa1[0], wa1[1], wa1[2], wa1[3], b10, b11, wsfa1, sfb1);
                            }
                        }
                    } else if (cnt_wt > 0) {
                        #pragma unroll 1
                        for (int sub = 0; sub < 2; ++sub) {
                            const int ks64 = ks128 * 2 + sub;
                            uint32_t wa0[4], wa1[4];
                            q4_ldmatrix_x4_b16(wa0[0], wa0[1], wa0[2], wa0[3], &sm_w_all[ks64][lr_w0][col_w0]);
                            q4_ldmatrix_x4_b16(wa1[0], wa1[1], wa1[2], wa1[3], &sm_w_all[ks64][lr_w1][col_w1]);
                            const uint32_t wsfa0 = sm_wsc_all[ks64][r_b0 + sfa_row];
                            const uint32_t wsfa1 = sm_wsc_all[ks64][r_b1 + sfa_row];
                            #pragma unroll
                            for (int nt = 0; nt < 4; nt += 2) {
                                if (nt * 8 < cnt_wt) {
                                    const int tok_b0 = wt * 32 + nt * 8;
                                    const uint32_t sfb0 = (sub == 0) ? u.p.sm_xsc[cur][tok_b0 + g].x : u.p.sm_xsc[cur][tok_b0 + g].y;
                                    const bool has1 = ((nt + 1) * 8 < cnt_wt);
                                    const uint32_t sfb1 = has1
                                        ? ((sub == 0) ? u.p.sm_xsc[cur][tok_b0 + 8 + g].x : u.p.sm_xsc[cur][tok_b0 + 8 + g].y)
                                        : 0u;
                                    const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);
                                    const int col_x = (sub * 2 + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                                    uint32_t b00, b01, b10, b11;
                                    q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p.sm_x[cur][lr_x][col_x]);
                                    mma_nvfp4_sm120_m16n8k64(acc[0][nt], wa0[0], wa0[1], wa0[2], wa0[3], b00, b01, wsfa0, sfb0);
                                    mma_nvfp4_sm120_m16n8k64(acc[1][nt], wa1[0], wa1[1], wa1[2], wa1[3], b00, b01, wsfa1, sfb0);
                                    if (has1) {
                                        mma_nvfp4_sm120_m16n8k64(acc[0][nt + 1], wa0[0], wa0[1], wa0[2], wa0[3], b10, b11, wsfa0, sfb1);
                                        mma_nvfp4_sm120_m16n8k64(acc[1][nt + 1], wa1[0], wa1[1], wa1[2], wa1[3], b10, b11, wsfa1, sfb1);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                issue_x_stage(0, 0);
                for (int ks64 = 0; ks64 < kStages; ++ks64) {
                    const int cur = ks64 & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                    __syncthreads();
                    if (ks64 + 1 < kStages) {
                        issue_x_stage(cur ^ 1, ks64 + 1);
                    }

                    if (cnt_wt > 0) {
                        #pragma unroll
                        for (int sr = 0; sr < 2; ++sr) {
                            const int r_base = wr * 32 + sr * 16;
                            const int lr_w = r_base + (lane & 15);
                            const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
                            uint32_t wa0, wa1, wa2, wa3;
                            q4_ldmatrix_x4_b16(wa0, wa1, wa2, wa3, &sm_w_all[ks64][lr_w][col_w]);
                            const uint32_t wsfa = sm_wsc_all[ks64][r_base + sfa_row];

                            #pragma unroll
                            for (int nt = 0; nt < 4; nt += 2) {
                                if (nt * 8 < cnt_wt) {
                                    const int tok_b0 = wt * 32 + nt * 8;
                                    const uint2 xsc0 = u.p.sm_xsc[cur][tok_b0 + g];
                                    const bool has1 = ((nt + 1) * 8 < cnt_wt);
                                    const uint2 xsc1 = has1 ? u.p.sm_xsc[cur][tok_b0 + 8 + g] : make_uint2(0u, 0u);
                                    const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);
                                    #pragma unroll
                                    for (int term = 0; term < 2; ++term) {
                                        const int col_x = (2 * term + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                                        uint32_t b00, b01, b10, b11;
                                        q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p.sm_x[cur][lr_x][col_x]);
                                        const uint32_t sfb0 = (term == 0) ? xsc0.x : xsc0.y;
                                        mma_nvfp4_sm120_m16n8k64(acc[sr][nt], wa0, wa1, wa2, wa3, b00, b01, wsfa, sfb0);
                                        if (has1) {
                                            const uint32_t sfb1 = (term == 0) ? xsc1.x : xsc1.y;
                                            mma_nvfp4_sm120_m16n8k64(acc[sr][nt + 1], wa0, wa1, wa2, wa3, b10, b11, wsfa, sfb1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (branch_sc_f16 != nullptr) {
                uint8_t* branch_e4m3 = reinterpret_cast<uint8_t*>(branch_out);
                if (cnt_wt > 0) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int r_in_wt = nt * 8 + 2 * t + c;
                            const int rr = wt * 32 + r_in_wt;
                            const float sc = (r_in_wt < cnt_wt) ? s_tot_sc[rr] : 0.0f;
                            const float val0 = (r_in_wt < cnt_wt) ? (acc[0][nt][c] * sc) : 0.0f;
                            const float val1 = (r_in_wt < cnt_wt) ? (acc[0][nt][2 + c] * sc) : 0.0f;
                            const float val2 = (r_in_wt < cnt_wt) ? (acc[1][nt][c] * sc) : 0.0f;
                            const float val3 = (r_in_wt < cnt_wt) ? (acc[1][nt][2 + c] * sc) : 0.0f;
                            float am = fmaxf(fmaxf(fabsf(val0), fabsf(val1)), fmaxf(fabsf(val2), fabsf(val3)));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
                            const uint16_t sc_h = f32_to_f16((am > 1e-12f) ? (am * (1.0f / 448.0f)) : 1.0f);
                            const float sc_eff = f16_to_f32(sc_h);
                            const float inv = (am > 1e-12f && sc_eff > 0.0f) ? ptx_rcp_nr(sc_eff) : 0.0f;
                            const uint32_t pk4 = q4_pack_e4m3x4(val0 * inv, val1 * inv, val2 * inv, val3 * inv);
                            const uint32_t p_x1 = __shfl_xor_sync(0xFFFFFFFFu, pk4, 4);
                            const uint32_t m_b = ((g & 1) == 0) ? __byte_perm(pk4, p_x1, 0x5140u)
                                                                : __byte_perm(p_x1, pk4, 0x7362u);
                            const uint32_t m_x2 = __shfl_xor_sync(0xFFFFFFFFu, m_b, 8);
                            const uint32_t out_u32 = ((g & 2) == 0) ? __byte_perm(m_b, m_x2, 0x5410u)
                                                                    : __byte_perm(m_x2, m_b, 0x7632u);
                            if (r_in_wt < cnt_wt) {
                                const int w_idx = ((g & 1) << 2) | (g & 2) | (g >> 2);
                                u.sm_ep_fp8[rr][wr * 8 + w_idx] = out_u32;
                                if (g == 0) s_ep_sc[rr][wr] = sc_h;
                            }
                        }
                    }
                }
                __syncthreads();
                const int ep_r8 = tid >> 3; // 0..31
                const int ep_q8 = tid & 7;  // 0..7 (`8 * 16 B = 128 B` = `128` E4M3 cols!)
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int rr = s * 32 + ep_r8;
                    if (rr < cnt) {
                        const size_t o = static_cast<size_t>(s_pair[rr]) * kQ4D + bn + ep_q8 * 16;
                        const uint32_t* sr_ptr = &u.sm_ep_fp8[rr][ep_q8 * 4];
                        *reinterpret_cast<uint4*>(branch_e4m3 + o) =
                            make_uint4(sr_ptr[0], sr_ptr[1], sr_ptr[2], sr_ptr[3]);
                    }
                }
                if (tid < cnt) {
                    *reinterpret_cast<uint2*>(branch_sc_f16 + static_cast<size_t>(s_pair[tid]) * 64u + (bn >> 5)) =
                        *reinterpret_cast<const uint2*>(s_ep_sc[tid]);
                }
                __syncthreads();
            } else if (is_2term == 2) {
                // Exact FP32 unweighted [B, 8, 2048] output for 0-ULP multi-slot verify (`#651`).
                if (cnt_wt > 0) {
                    #pragma unroll
                    for (int sr = 0; sr < 2; ++sr) {
                        const int c0 = bn + wr * 32 + sr * 16 + g;
                        const int c1 = c0 + 8;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int r_in_wt = nt * 8 + 2 * t + c;
                                if (r_in_wt < cnt_wt) {
                                    const int rr = wt * 32 + r_in_wt;
                                    const float sc = s_tot_sc[rr];
                                    const size_t base = static_cast<size_t>(s_pair[rr]) * kQ4D;
                                    branch_out[base + c0] = acc[sr][nt][c] * sc;
                                    branch_out[base + c1] = acc[sr][nt][2 + c] * sc;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                uint16_t* branch_bf16 = reinterpret_cast<uint16_t*>(branch_out);
                const int ep_r = tid >> 4;  // 0..15
                const int ep_q = tid & 15;  // 0..15 (`16 * 8 = 128` BF16 cols = `256 B`/pair!)
                #pragma unroll
                for (int p_wt = 0; p_wt < 2; ++p_wt) {
                    if (p_wt * 32 >= cnt) break;
                    if (wt == p_wt && cnt_wt > 0) {
                        #pragma unroll
                        for (int sr = 0; sr < 2; ++sr) {
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                #pragma unroll
                                for (int c = 0; c < 2; ++c) {
                                    const int r_in_wt = nt * 8 + 2 * t + c;
                                    const int rr = p_wt * 32 + r_in_wt;
                                    const float sc = (r_in_wt < cnt_wt) ? s_tot_sc[rr] : 0.0f;
                                    const float v0 = (r_in_wt < cnt_wt) ? (acc[sr][nt][c] * sc) : 0.0f;
                                    const float v1 = (r_in_wt < cnt_wt) ? (acc[sr][nt][2 + c] * sc) : 0.0f;
                                    const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                                    const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                                    if (r_in_wt < cnt_wt && (g & 1) == 0) {
                                        u.sm_ep[r_in_wt][(wr * 32 + sr * 16 + g) >> 1] = q4_pack_bf16x2(v0, v0_odd);
                                        u.sm_ep[r_in_wt][(wr * 32 + sr * 16 + 8 + g) >> 1] = q4_pack_bf16x2(v1, v1_odd);
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int r_loc = s * 16 + ep_r;
                        const int rr = p_wt * 32 + r_loc;
                        if (rr < cnt) {
                            const size_t o = static_cast<size_t>(s_pair[rr]) * kQ4D + bn + ep_q * 8;
                            const uint32_t* sr_ptr = &u.sm_ep[r_loc][ep_q * 4];
                            *reinterpret_cast<uint4*>(branch_bf16 + o) = make_uint4(sr_ptr[0], sr_ptr[1], sr_ptr[2], sr_ptr[3]);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_down_w4a4_bm64(
    const uint4* __restrict__ down_u128,
    const uint32_t* __restrict__ down_sc4,
    const float* __restrict__ down_sc2,
    const uint4* mid_codes_u128,
    const void* mid_sc_ptr,
    const float* mid_gs,
    const float* top8_w,
    const int* exp_offsets,
    const int* exp_tok_idx,
    const int* exp_slot_idx,
    float* branch_out,
    int32_t is_2term,
    uint16_t* branch_sc_f16,
    const int* __restrict__ slot_lut) {
    q4_pf_moe_nvfp4_down_w4a4_bm64_body<false>(
        down_u128, down_sc4, down_sc2, nullptr, nullptr, nullptr,
        mid_codes_u128, mid_sc_ptr, mid_gs, top8_w, exp_offsets, exp_tok_idx, exp_slot_idx,
        branch_out, is_2term, branch_sc_f16, slot_lut);
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_down_w4a4_bm64_dual_1664b(
    const uint4* __restrict__ down_u128,
    const uint32_t* __restrict__ down_sc4,
    const float* __restrict__ down_sc2,
    const uint4* mid_codes_u128,
    const void* mid_sc_ptr,
    const float* mid_gs,
    const float* top8_w,
    const int* exp_offsets,
    const int* exp_tok_idx,
    const int* exp_slot_idx,
    float* branch_out,
    int32_t is_2term,
    uint16_t* branch_sc_f16,
    const int* __restrict__ slot_lut,
    const uint4* __restrict__ alt_dn_u128,
    const uint32_t* __restrict__ alt_dn_sc4,
    const float* __restrict__ alt_dn_sc2) {
    q4_pf_moe_nvfp4_down_w4a4_bm64_body<true>(
        down_u128, down_sc4, down_sc2, alt_dn_u128, alt_dn_sc4, alt_dn_sc2,
        mid_codes_u128, mid_sc_ptr, mid_gs, top8_w, exp_offsets, exp_tok_idx, exp_slot_idx,
        branch_out, is_2term, branch_sc_f16, slot_lut);
}

// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_flash_attn_2q_sparse_i8(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ out_q8,
    float* __restrict__ out_sc,
    int out_qfmt,
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) {
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    q4_pdl_wait();
    const int hkv = static_cast<int>(blockIdx.x);
    // Issue #757 Lever 13b: Reverse causal CTA order (`heavy 512-block CTAs first`) eliminates
    // the causal tail wave on 110-SM GPUs (`100% 0-ULP`!).
    const int qt0 = (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) * 2;
    const int qt1 = qt0 + 1;
    if (qt0 >= B) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3 (`8` KV cols/warp = `32` KV cols/tile; `64` head-dims/warp in P*V!)
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7 (`8` GQA heads!)
    const int tid4 = lane & 3;                     // 0..3
    const int hq = hkv * 8 + gid;

    __shared__ alignas(16) union {
        struct {
            uint4 sK_raw[32][16];                  //  8,192 B
            uint4 sV_raw[32][16];                  //  8,192 B (packed 8-bit V, direct ldmatrix.x4.trans #662!)
        } i8;
        struct {
            int32_t a[2][516];                     //  4,128 B
            short lb_a_in_b[516];                  //  1,032 B
            short lb_b_in_a[516];                  //  1,032 B
            short pref[516];                       //  1,032 B
        } init;
        float2 s_am[4][8];                         //    256 B
    } skv;                                         // 16,384 B (-8,192 B vs sV_f16 -> 22,056 B total, 4 CTAs/SM!)
    __shared__ uint16_t s_ublk_lo[1028];           //  2,056 B
    __shared__ uint8_t  s_ublk_hi[1028];           //  1,028 B
    __shared__ uint32_t sP[16][16];                //  1,024 B (`16` rows x `32` f16)
    __shared__ float s_wmax[4][16];                //    256 B
    __shared__ float s_wsum[4][16];                //    256 B
    __shared__ int s_kv_tok[2][32];                //    256 B
    __shared__ uint32_t s_kv_msk[2][32];           //    256 B
    __shared__ uint32_t s_ks_u32[2][32];           //    256 B
    __shared__ uint32_t s_vs_u32[2][32];           //    256 B
    __shared__ int s_nq[2];                        //      8 B
    __shared__ int s_wcnt[4];                      //     16 B
    __shared__ int s_any_sparse;                   //      4 B
    __shared__ int s_u_cnt;                        //      4 B (`30,248 B = 29.54 KiB` -> `3 CTAs/SM`!)

    if (tid < 2) {
        const int qt = qt0 + tid;
        s_nq[tid] = (qt < B) ? (start_pos + qt + 1) : 0;
    }
    if (tid == 0) {
        int sp_flag = 0;
        if (sel_blocks_batch != nullptr) {
            const int nq0 = (qt0 < B) ? (start_pos + qt0 + 1) : 0;
            const int nq1 = (qt1 < B) ? (start_pos + qt1 + 1) : 0;
            if ((nq0 >> 2) > 512 || (nq1 >> 2) > 512) sp_flag = 1;
        }
        s_any_sparse = sp_flag;
    }
    __syncthreads();

    const bool use_sparse = (s_any_sparse != 0);
    if (use_sparse) {
        const int nqA = s_nq[0];
        const int nqB = s_nq[1];
        const int nbA = nqA >> 2, mnA = (nbA > 512) ? 512 : nbA;
        const int nbB = nqB >> 2, mnB = (nbB > 512) ? 512 : nbB;
        const int lenA = (nqA > 0) ? (mnA + (((nqA & 3) != 0) ? 1 : 0)) : 0;
        const int lenB = (nqB > 0) ? (mnB + (((nqB & 3) != 0) ? 1 : 0)) : 0;
        const int32_t* sbA = sel_blocks_batch + static_cast<size_t>(qt0) * 512u;
        const int32_t* sbB = sel_blocks_batch + static_cast<size_t>(qt1) * 512u;

        for (int i = tid; i < lenA; i += 128) {
            skv.init.a[0][i] = (i == mnA) ? nbA : ((nbA > 512) ? sbA[i] : i);
        }
        for (int j = tid; j < lenB; j += 128) {
            skv.init.a[1][j] = (j == mnB) ? nbB : ((nbB > 512) ? sbB[j] : j);
        }
        __syncthreads();

        for (int i = tid; i < lenA; i += 128) {
            const int v = skv.init.a[0][i];
            int lo = 0, hi = lenB;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[1][mid] < v) lo = mid + 1;
                else hi = mid;
            }
            const bool inB = (lo < lenB && skv.init.a[1][lo] == v);
            skv.init.lb_a_in_b[i] = static_cast<short>(lo | (inB ? 0x4000 : 0));
        }
        for (int j = tid; j < lenB; j += 128) {
            const int w = skv.init.a[1][j];
            int lo = 0, hi = lenA;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[0][mid] < w) lo = mid + 1;
                else hi = mid;
            }
            const bool inA = (lo < lenA && skv.init.a[0][lo] == w);
            skv.init.lb_b_in_a[j] = inA ? static_cast<short>(-1) : static_cast<short>(lo);
        }
        __syncthreads();

        int run_u = 0;
        for (int base = 0; base < 640; base += 128) {
            const int j = base + tid;
            const bool uniq = (j < lenB) && (skv.init.lb_b_in_a[j] >= 0);
            const uint32_t m_w = __ballot_sync(0xFFFFFFFFu, uniq);
            if (lane == 0) s_wcnt[warp] = __popc(m_w);
            __syncthreads();
            int w_before = 0, tot_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) w_before += s_wcnt[w];
                tot_blk += s_wcnt[w];
            }
            if (j < lenB) {
                skv.init.pref[j] = static_cast<short>(
                    run_u + w_before + __popc(m_w & ((1u << lane) - 1u)));
            }
            run_u += tot_blk;
            __syncthreads();
        }
        if (tid == 0) {
            skv.init.pref[lenB] = static_cast<short>(run_u);
            s_u_cnt = lenA + run_u;
        }
        __syncthreads();

        for (int i = tid; i < lenA; i += 128) {
            const int raw = skv.init.lb_a_in_b[i];
            const int j = raw & 0x3FFF;
            const uint32_t msk = (raw & 0x4000) ? 3u : 1u;
            const uint32_t pk = (static_cast<uint32_t>(skv.init.a[0][i]) << 2) | msk;
            const int dst = i + skv.init.pref[j];
            s_ublk_lo[dst] = static_cast<uint16_t>(pk & 0xFFFFu);
            s_ublk_hi[dst] = static_cast<uint8_t>(pk >> 16);
        }
        for (int j = tid; j < lenB; j += 128) {
            const int i_lb = skv.init.lb_b_in_a[j];
            if (i_lb >= 0) {
                const uint32_t pk = (static_cast<uint32_t>(skv.init.a[1][j]) << 2) | 2u;
                const int dst = i_lb + skv.init.pref[j];
                s_ublk_lo[dst] = static_cast<uint16_t>(pk & 0xFFFFu);
                s_ublk_hi[dst] = static_cast<uint8_t>(pk >> 16);
            }
        }
        __syncthreads();
    }

    // Full 256-dim per-head INT8 Q in `q_reg[8][4]` (`32` regs, `0` cross-warp K-split!)
    uint32_t q_reg[8][4];
    float q_sc0 = 0.0f, q_sc1 = 0.0f;
    {
        float qam0 = 0.0f, qam1 = 0.0f;
        const float* qp0 = (qt0 < B) ? (q_in + static_cast<size_t>(qt0) * 4096u + hq * 256) : nullptr;
        const float* qp1 = (qt1 < B) ? (q_in + static_cast<size_t>(qt1) * 4096u + hq * 256) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = ks * 32 + tid4 * 4;
            const int d_hi = d_lo + 16;
            if (qp0) {
                const float4 a0 = *reinterpret_cast<const float4*>(qp0 + d_lo);
                const float4 a2 = *reinterpret_cast<const float4*>(qp0 + d_hi);
                qam0 = fmaxf(qam0, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
                qam0 = fmaxf(qam0, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
            }
            if (qp1) {
                const float4 b0 = *reinterpret_cast<const float4*>(qp1 + d_lo);
                const float4 b2 = *reinterpret_cast<const float4*>(qp1 + d_hi);
                qam1 = fmaxf(qam1, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
                qam1 = fmaxf(qam1, fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b2.z), fabsf(b2.w))));
            }
        }
        qam0 = fmaxf(qam0, __shfl_xor_sync(0xffffffffu, qam0, 1));
        qam0 = fmaxf(qam0, __shfl_xor_sync(0xffffffffu, qam0, 2));
        qam1 = fmaxf(qam1, __shfl_xor_sync(0xffffffffu, qam1, 1));
        qam1 = fmaxf(qam1, __shfl_xor_sync(0xffffffffu, qam1, 2));
        q_sc0 = (qam0 > 1e-12f) ? (qam0 * (0.0625f / 127.0f)) : 0.0f;
        q_sc1 = (qam1 > 1e-12f) ? (qam1 * (0.0625f / 127.0f)) : 0.0f;
        const float q_inv0 = (qam0 > 1e-12f) ? (127.0f * ptx_rcp_nr(qam0)) : 0.0f;
        const float q_inv1 = (qam1 > 1e-12f) ? (127.0f * ptx_rcp_nr(qam1)) : 0.0f;
        auto pack_s8x4 = [](float4 v, float inv) __attribute__((always_inline)) -> uint32_t {
            const uint32_t c0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.x * inv)));
            const uint32_t c1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.y * inv)));
            const uint32_t c2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.z * inv)));
            const uint32_t c3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.w * inv)));
            return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        };
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = ks * 32 + tid4 * 4;
            const int d_hi = d_lo + 16;
            q_reg[ks][0] = qp0 ? pack_s8x4(*reinterpret_cast<const float4*>(qp0 + d_lo), q_inv0) : 0u;
            q_reg[ks][2] = qp0 ? pack_s8x4(*reinterpret_cast<const float4*>(qp0 + d_hi), q_inv0) : 0u;
            q_reg[ks][1] = qp1 ? pack_s8x4(*reinterpret_cast<const float4*>(qp1 + d_lo), q_inv1) : 0u;
            q_reg[ks][3] = qp1 ? pack_s8x4(*reinterpret_cast<const float4*>(qp1 + d_hi), q_inv1) : 0u;
        }
    }

    float o_acc[8][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int max_seq = max(s_nq[0], s_nq[1]);
    const int n_tiles = use_sparse ? ((s_u_cnt + 7) >> 3) : ((max_seq + 31) >> 5);
    const int sc_shift = hkv * 16;

    auto prep_tile_meta = [&](int st, int tl) __attribute__((always_inline)) {
        if (tid < 32) {
            const int j = tid;
            uint32_t msk = 0u;
            int t = 0;
            if (!use_sparse) {
                t = tl * 32 + j;
                msk = ((t < s_nq[0]) ? 1u : 0u) | ((t < s_nq[1]) ? 2u : 0u);
            } else {
                const int ui = tl * 8 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = static_cast<uint32_t>(s_ublk_lo[ui])
                        | (static_cast<uint32_t>(s_ublk_hi[ui]) << 16);
                    t = static_cast<int>(pk >> 2) * 4 + (j & 3);
                    const uint32_t bm2 = pk & 3u;
                    msk = (((bm2 & 1u) != 0u && t < s_nq[0]) ? 1u : 0u)
                        | (((bm2 & 2u) != 0u && t < s_nq[1]) ? 2u : 0u);
                }
            }
            s_kv_tok[st][j] = t;
            s_kv_msk[st][j] = msk;
        }
    };

    auto issue_k_async = [&](int meta_st) __attribute__((always_inline)) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511 (`32` rows x `16` uint4)
            const int j = idx >> 4;
            const int q16 = idx & 15;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.i8.sK_raw[j][q16 ^ (j & 7)],
                reinterpret_cast<const uint4*>(k_cache) + hs * 16u + q16,
                ok);
        }
        if (tid < 32) {
            const bool ok = (s_kv_msk[meta_st][tid] != 0u);
            const size_t t = ok ? static_cast<size_t>(s_kv_tok[meta_st][tid]) : 0u;
            q4_mxf4::cp_async4_ca_pred(
                &s_ks_u32[meta_st][tid],
                reinterpret_cast<const uint32_t*>(k_scales) + t,
                ok);
        } else if (tid < 64) {
            const int j = tid - 32;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t t = ok ? static_cast<size_t>(s_kv_tok[meta_st][j]) : 0u;
            q4_mxf4::cp_async4_ca_pred(
                &s_vs_u32[meta_st][j],
                reinterpret_cast<const uint32_t*>(v_scales) + t,
                ok);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    auto issue_v_async = [&](int meta_st) __attribute__((always_inline)) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128;
            const int j = idx >> 4;
            const int q16 = idx & 15;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.i8.sV_raw[j][q16 ^ (j & 7)],
                reinterpret_cast<const uint4*>(v_cache) + hs * 16u + q16,
                ok);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (n_tiles > 0) {
        prep_tile_meta(0, 0);
        if (n_tiles > 1) {
            prep_tile_meta(1, 1);
        }
        __syncthreads();
        issue_k_async(0);
        issue_v_async(0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int st = tile & 1;
        const int nxt = st ^ 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        __syncthreads();

        float sp[4];
        {
            int32_t isp[4] = {0, 0, 0, 0};
            const int j_k = warp * 8 + (lane & 7);
            #pragma unroll
            for (int ks_pair = 0; ks_pair < 4; ++ks_pair) {
                const int ks0 = ks_pair * 2;
                const int ks1 = ks0 + 1;
                const int c16_k = ks_pair * 4 + (lane >> 3);
                uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                q4_ldmatrix_x4_b16(kb0_0, kb0_1, kb1_0, kb1_1, &skv.i8.sK_raw[j_k][c16_k ^ (j_k & 7)]);
                q4_mma_m16n8k32_s8(
                    isp[0], isp[1], isp[2], isp[3],
                    q_reg[ks0][0], q_reg[ks0][1], q_reg[ks0][2], q_reg[ks0][3],
                    kb0_0, kb0_1);
                q4_mma_m16n8k32_s8(
                    isp[0], isp[1], isp[2], isp[3],
                    q_reg[ks1][0], q_reg[ks1][1], q_reg[ks1][2], q_reg[ks1][3],
                    kb1_0, kb1_1);
                asm volatile("" ::: "memory");
            }
            const int c0 = warp * 8 + tid4 * 2;
            const float ks_c0 = f16_to_f32(static_cast<uint16_t>(s_ks_u32[st][c0 + 0] >> sc_shift));
            const float ks_c1 = f16_to_f32(static_cast<uint16_t>(s_ks_u32[st][c0 + 1] >> sc_shift));
            const uint32_t m_c0 = s_kv_msk[st][c0 + 0];
            const uint32_t m_c1 = s_kv_msk[st][c0 + 1];
            const float s_mul = int_base2_max ? kQ4Log2E : 1.0f;
            sp[0] = ((m_c0 & 1u) != 0u) ? (static_cast<float>(isp[0]) * (q_sc0 * ks_c0 * s_mul)) : -1e30f;
            sp[1] = ((m_c1 & 1u) != 0u) ? (static_cast<float>(isp[1]) * (q_sc0 * ks_c1 * s_mul)) : -1e30f;
            sp[2] = ((m_c0 & 2u) != 0u) ? (static_cast<float>(isp[2]) * (q_sc1 * ks_c0 * s_mul)) : -1e30f;
            sp[3] = ((m_c1 & 2u) != 0u) ? (static_cast<float>(isp[3]) * (q_sc1 * ks_c1 * s_mul)) : -1e30f;

            float rm0 = fmaxf(sp[0], sp[1]);
            float rm1 = fmaxf(sp[2], sp[3]);
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (tid4 == 0) {
                s_wmax[warp][gid] = rm0;
                s_wmax[warp][gid + 8] = rm1;
            }
        }
        __syncthreads();

        if (tile + 1 < n_tiles) {
            issue_k_async(nxt);
        }

        {
            const float tm0 = fmaxf(fmaxf(s_wmax[0][gid], s_wmax[1][gid]),
                                    fmaxf(s_wmax[2][gid], s_wmax[3][gid]));
            const float tm1 = fmaxf(fmaxf(s_wmax[0][gid + 8], s_wmax[1][gid + 8]),
                                    fmaxf(s_wmax[2][gid + 8], s_wmax[3][gid + 8]));
            const float mn0 = int_base2_max ? fmaxf(m0, q4_int_base2_ceil(tm0)) : fmaxf(m0, tm0);
            const float mn1 = int_base2_max ? fmaxf(m1, q4_int_base2_ceil(tm1)) : fmaxf(m1, tm1);
            float eo0 = 1.0f, eo1 = 1.0f;
            if (mn0 > m0) {
                eo0 = int_base2_max ? q4_int_base2_rescale(m0, mn0) : ((m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][0] *= eo0;
                    o_acc[id][1] *= eo0;
                }
            }
            if (mn1 > m1) {
                eo1 = int_base2_max ? q4_int_base2_rescale(m1, mn1) : ((m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][2] *= eo1;
                    o_acc[id][3] *= eo1;
                }
            }
            const float p0 = (sp[0] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[0] - mn0) : ptx_exp(sp[0] - mn0));
            const float p1 = (sp[1] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[1] - mn0) : ptx_exp(sp[1] - mn0));
            const float p2 = (sp[2] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[2] - mn1) : ptx_exp(sp[2] - mn1));
            const float p3 = (sp[3] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[3] - mn1) : ptx_exp(sp[3] - mn1));
            // Issue #662: Absorb `v_scale` into `P` (`32` multiplies instead of `8,192`) so `sV_raw`
            // stays packed 8-bit (`8 KiB`) and feeds `ldmatrix.x4.trans` + register unpack directly!
            const int c0_v = warp * 8 + tid4 * 2;
            const float vs_c0 = f16_to_f32(static_cast<uint16_t>(s_vs_u32[st][c0_v + 0] >> sc_shift));
            const float vs_c1 = f16_to_f32(static_cast<uint16_t>(s_vs_u32[st][c0_v + 1] >> sc_shift));
            sP[gid][warp * 4 + tid4]     = q4_pack_f16x2(p0 * vs_c0, p1 * vs_c1);
            sP[gid + 8][warp * 4 + tid4] = q4_pack_f16x2(p2 * vs_c0, p3 * vs_c1);

            float rsum0 = p0 + p1;
            float rsum1 = p2 + p3;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            if (tid4 == 0) {
                s_wsum[warp][gid] = rsum0;
                s_wsum[warp][gid + 8] = rsum1;
            }
            l0 *= eo0;
            l1 *= eo1;
            m0 = mn0;
            m1 = mn1;
        }

        if (tile + 1 < n_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        __syncthreads();

        l0 += (s_wsum[0][gid] + s_wsum[1][gid]) + (s_wsum[2][gid] + s_wsum[3][gid]);
        l1 += (s_wsum[0][gid + 8] + s_wsum[1][gid + 8]) + (s_wsum[2][gid + 8] + s_wsum[3][gid + 8]);
        if (tile + 2 < n_tiles) {
            prep_tile_meta(st, tile + 2);
        }

        // Issue #662: Direct packed 8-bit `sV_raw` (`8 KiB`) -> `ldmatrix.x4.trans.b16` (all `32`
        // KV rows per call) + register deinterleave `s8 -> f16x2` -> `mma_m16n8k16_f16`!
        // Zero `sV_f16` SMEM writes, `2x` fewer `ldmatrix`, `-2` `__syncthreads()` per tile!
        {
            const uint32_t pr0_0 = sP[gid][tid4];
            const uint32_t pr1_0 = sP[gid + 8][tid4];
            const uint32_t pr2_0 = sP[gid][tid4 + 4];
            const uint32_t pr3_0 = sP[gid + 8][tid4 + 4];
            const uint32_t pr0_1 = sP[gid][tid4 + 8];
            const uint32_t pr1_1 = sP[gid + 8][tid4 + 8];
            const uint32_t pr2_1 = sP[gid][tid4 + 12];
            const uint32_t pr3_1 = sP[gid + 8][tid4 + 12];
            #pragma unroll
            for (int iq = 0; iq < 4; ++iq) {
                const int c16 = warp * 4 + iq;
                uint32_t r0, r1, r2, r3;
                q4_ldmatrix_x4_trans_b16(r0, r1, r2, r3, &skv.i8.sV_raw[lane][c16 ^ (lane & 7)]);
                uint32_t ve0, vo0, ve1, vo1;
                q4_s8x4_deinterleave_to_f16x2x2(r0, ve0, vo0);
                q4_s8x4_deinterleave_to_f16x2x2(r1, ve1, vo1);
                const int id_e = iq * 2;
                const int id_o = id_e + 1;
                q4_mma_m16n8k16_f16(
                    o_acc[id_e][0], o_acc[id_e][1], o_acc[id_e][2], o_acc[id_e][3],
                    pr0_0, pr1_0, pr2_0, pr3_0, ve0, ve1);
                q4_mma_m16n8k16_f16(
                    o_acc[id_o][0], o_acc[id_o][1], o_acc[id_o][2], o_acc[id_o][3],
                    pr0_0, pr1_0, pr2_0, pr3_0, vo0, vo1);
                q4_s8x4_deinterleave_to_f16x2x2(r2, ve0, vo0);
                q4_s8x4_deinterleave_to_f16x2x2(r3, ve1, vo1);
                q4_mma_m16n8k16_f16(
                    o_acc[id_e][0], o_acc[id_e][1], o_acc[id_e][2], o_acc[id_e][3],
                    pr0_1, pr1_1, pr2_1, pr3_1, ve0, ve1);
                q4_mma_m16n8k16_f16(
                    o_acc[id_o][0], o_acc[id_o][1], o_acc[id_o][2], o_acc[id_o][3],
                    pr0_1, pr1_1, pr2_1, pr3_1, vo0, vo1);
                asm volatile("" ::: "memory");
            }
            if (tile + 1 < n_tiles) {
                __syncthreads();
                issue_v_async(nxt);
            }
        }
    }
    q4_pdl_trigger();

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    const float lim = (out_qfmt == 3) ? 448.0f : 127.0f;
    const float inv_lim = (out_qfmt == 3) ? (1.0f / 448.0f) : (1.0f / 127.0f);

    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int iq = 0; iq < 4; ++iq) {
        const int id_e = iq * 2;
        const int id_o = id_e + 1;
        const int d0 = warp * 64 + iq * 16 + tid4 * 4;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float4 g0 = *reinterpret_cast<const float4*>(q_gate + off0);
            const float v0 = (o_acc[id_e][0] * inv_l0) * g0.x;
            const float v1 = (o_acc[id_o][0] * inv_l0) * g0.y;
            const float v2 = (o_acc[id_e][1] * inv_l0) * g0.z;
            const float v3 = (o_acc[id_o][1] * inv_l0) * g0.w;
            o_acc[id_e][0] = v0; o_acc[id_o][0] = v1; o_acc[id_e][1] = v2; o_acc[id_o][1] = v3;
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            if (out) *reinterpret_cast<float4*>(out + off0) = make_float4(v0, v1, v2, v3);
            if (out_bf16) *reinterpret_cast<uint2*>(out_bf16 + off0) = make_uint2(q4_pack_bf16x2(v0, v1), q4_pack_bf16x2(v2, v3));
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float4 g1 = *reinterpret_cast<const float4*>(q_gate + off1);
            const float v0 = (o_acc[id_e][2] * inv_l1) * g1.x;
            const float v1 = (o_acc[id_o][2] * inv_l1) * g1.y;
            const float v2 = (o_acc[id_e][3] * inv_l1) * g1.z;
            const float v3 = (o_acc[id_o][3] * inv_l1) * g1.w;
            o_acc[id_e][2] = v0; o_acc[id_o][2] = v1; o_acc[id_e][3] = v2; o_acc[id_o][3] = v3;
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            if (out) *reinterpret_cast<float4*>(out + off1) = make_float4(v0, v1, v2, v3);
            if (out_bf16) *reinterpret_cast<uint2*>(out_bf16 + off1) = make_uint2(q4_pack_bf16x2(v0, v1), q4_pack_bf16x2(v2, v3));
        }
    }

    if (out_q8 != nullptr && out_qfmt >= 0) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        __syncthreads();
        if (tid4 == 0) {
            skv.s_am[warp][gid] = make_float2(am0, am1);
        }
        __syncthreads();

        const int half128 = warp >> 1;
        const int sub64 = warp & 1;
        const float2 p0 = skv.s_am[half128 * 2 + 0][gid];
        const float2 p1 = skv.s_am[half128 * 2 + 1][gid];
        am0 = fmaxf(p0.x, p1.x);
        am1 = fmaxf(p0.y, p1.y);

        const int cb = hq * 2 + half128;
        const float sc0 = (am0 > 1e-12f) ? (am0 * inv_lim) : 1.0f;
        const float inv0 = (am0 > 1e-12f) ? (lim * ptx_rcp_nr(am0)) : 0.0f;
        const float sc1 = (am1 > 1e-12f) ? (am1 * inv_lim) : 1.0f;
        const float inv1 = (am1 > 1e-12f) ? (lim * ptx_rcp_nr(am1)) : 0.0f;
        if (sub64 == 0 && tid4 == 0) {
            if (qt0 < B) out_sc[static_cast<size_t>(qt0) * 32u + cb] = sc0;
            if (qt1 < B) out_sc[static_cast<size_t>(qt1) * 32u + cb] = sc1;
        }
        #pragma unroll
        for (int iq = 0; iq < 4; ++iq) {
            const int id_e = iq * 2;
            const int id_o = id_e + 1;
            const int w_off = sub64 * 16 + iq * 4 + tid4;
            if (qt0 < B) {
                uint32_t pk;
                if (out_qfmt == 3) {
                    pk = q4_pack_e4m3x4(
                        o_acc[id_e][0] * inv0, o_acc[id_o][0] * inv0,
                        o_acc[id_e][1] * inv0, o_acc[id_o][1] * inv0);
                } else {
                    const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_e][0] * inv0)));
                    const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_o][0] * inv0)));
                    const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_e][1] * inv0)));
                    const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_o][1] * inv0)));
                    pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
                out_q8[static_cast<size_t>(qt0) * 1024u + cb * 32 + w_off] = pk;
            }
            if (qt1 < B) {
                uint32_t pk;
                if (out_qfmt == 3) {
                    pk = q4_pack_e4m3x4(
                        o_acc[id_e][2] * inv1, o_acc[id_o][2] * inv1,
                        o_acc[id_e][3] * inv1, o_acc[id_o][3] * inv1);
                } else {
                    const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_e][2] * inv1)));
                    const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_o][2] * inv1)));
                    const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_e][3] * inv1)));
                    const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_o][3] * inv1)));
                    pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
                out_q8[static_cast<size_t>(qt1) * 1024u + cb * 32 + w_off] = pk;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// P731-1. Native Blackwell `sm_120a`/`sm_121a` `mxf8f6f4.m16n8k32.e4m3.e2m1`
// QSA `NVFP4` KV Sparse/Dense FlashAttention (`KV_TILE = 32`, `4 CTAs/SM` in `64 KiB`!).
// - Runs BOTH `Q @ K^T` (`2` `ldmatrix.x4` + `8` `QMMA.SF.16832.F32.E4M3.E2M1`) AND
//   `P @ V` (`2` `ldmatrix.x4.trans` + `8` `QMMA.SF.16832.F32.E4M3.E2M1`) directly on
//   packed 4-bit `E2M1` KV tiles (`sK_raw[32][8]` + `sV_raw[32][8]` = `8 KiB`) with
//   exact FP16 per-32-group `k_scales` / `v_scales`, ZERO SMEM unpack buffers,
//   ZERO `cvt.e2m1x2`, `4` `__syncthreads()` per 32 KV tokens (`3.5x` fewer barriers),
//   and `15,212 B` static SMEM (`4 CTAs/SM` strictly inside `64 KiB` carveout -> full `64 KiB` L1!).
// Grid: `(2, ceil(B / 2))`, Block: `128`.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void q4_mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr unsigned short z = static_cast<unsigned short>(leansonic::verified::kQ4MmaZeroScaleIdx1442);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void q4_e2m1x8_deinterleave_lo_f16x2x2(
    uint32_t r, uint32_t& v0, uint32_t& v1) {
    uint32_t h0, h2;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b2;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h2)
        : "r"(r));
#else
    h0 = q4_pack_f16x2(q4_e2m1_to_f32(r & 0xFu),          q4_e2m1_to_f32((r >> 4) & 0xFu));
    h2 = q4_pack_f16x2(q4_e2m1_to_f32((r >> 16) & 0xFu),  q4_e2m1_to_f32((r >> 20) & 0xFu));
#endif
    v0 = __byte_perm(h0, h2, 0x5410u);
    v1 = __byte_perm(h0, h2, 0x7632u);
}

__device__ __forceinline__ void q4_e2m1x8_deinterleave_hi_f16x2x2(
    uint32_t r, uint32_t& v2, uint32_t& v3) {
    uint32_t h1, h3;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b3;\n\t"
        "}\n"
        : "=r"(h1), "=r"(h3)
        : "r"(r));
#else
    h1 = q4_pack_f16x2(q4_e2m1_to_f32((r >> 8) & 0xFu),   q4_e2m1_to_f32((r >> 12) & 0xFu));
    h3 = q4_pack_f16x2(q4_e2m1_to_f32((r >> 24) & 0xFu),  q4_e2m1_to_f32((r >> 28) & 0xFu));
#endif
    v2 = __byte_perm(h1, h3, 0x5410u);
    v3 = __byte_perm(h1, h3, 0x7632u);
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_flash_attn_2q_sparse_fp4(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ out_q8,
    float* __restrict__ out_sc,
    int out_qfmt,
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) {
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    q4_pdl_wait();
    const int hkv = static_cast<int>(blockIdx.x);
    // Issue #757 Lever 13b: Reverse causal CTA order (`heavy 512-block CTAs first`) eliminates
    // the causal tail wave on 110-SM GPUs (`100% 0-ULP`!).
    const int qt0 = (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) * 2;
    const int qt1 = qt0 + 1;
    if (qt0 >= B) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3 (`8` KV cols/warp = `32` KV cols/tile; `64` head-dims/warp in P*V!)
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7 (`8` GQA heads!)
    const int tid4 = lane & 3;                     // 0..3
    const int hq = hkv * 8 + gid;

    __shared__ alignas(16) union {
        struct {
            uint4 sK_raw[32][8];                   //  4,096 B (packed 4-bit E2M1 K, XOR-swizzled)
            uint4 sV_raw[32][8];                   //  4,096 B (packed 4-bit E2M1 V, XOR-swizzled)
            uint4 sK_sc[32];                       //    512 B (`8` FP16 scales/tok)
            uint4 sV_sc[32];                       //    512 B (`8` FP16 scales/tok)
        } fp4;                                     //  9,216 B
        struct {
            int32_t a[2][516];                     //  4,128 B
            short lb_a_in_b[516];                  //  1,032 B
            short lb_b_in_a[516];                  //  1,032 B
            short pref[516];                       //  1,032 B (`7,224 B <= 9,216 B`)
        } init;
        float2 s_am[4][8];                         //    256 B
    } skv;                                         //  9,216 B
    __shared__ uint16_t s_ublk_lo[1028];           //  2,056 B
    __shared__ uint8_t  s_ublk_hi[1028];           //  1,028 B
    __shared__ alignas(16) uint32_t sP[16][16];    //  1,024 B (`16` rows x `32` f16 -> `14,188 B` static -> `4 CTAs/SM` in `64 KiB`!)
    __shared__ float    s_wmax[4][16];             //    256 B
    __shared__ float    s_wsum[4][16];             //    256 B
    __shared__ int      s_kv_tok[2][32];           //    256 B
    __shared__ uint8_t  s_kv_msk[2][32];           //     64 B
    __shared__ int      s_nq[2];                   //      8 B
    __shared__ int      s_wcnt[4];                 //     16 B
    __shared__ int      s_any_sparse;              //      4 B
    __shared__ int      s_u_cnt;                   //      4 B (`15,212 B` static -> `4 CTAs/SM` inside `64 KiB` carveout!)

    if (tid < 2) {
        const int qt = qt0 + tid;
        s_nq[tid] = (qt < B) ? (start_pos + qt + 1) : 0;
    }
    if (tid == 0) {
        int sp_flag = 0;
        if (sel_blocks_batch != nullptr) {
            const int nq0 = (qt0 < B) ? (start_pos + qt0 + 1) : 0;
            const int nq1 = (qt1 < B) ? (start_pos + qt1 + 1) : 0;
            if ((nq0 >> 2) > 512 || (nq1 >> 2) > 512) sp_flag = 1;
        }
        s_any_sparse = sp_flag;
    }
    __syncthreads();

    const bool use_sparse = (s_any_sparse != 0);
    if (use_sparse) {
        const int nqA = s_nq[0];
        const int nqB = s_nq[1];
        const int nbA = nqA >> 2, mnA = (nbA > 512) ? 512 : nbA;
        const int nbB = nqB >> 2, mnB = (nbB > 512) ? 512 : nbB;
        const int lenA = (nqA > 0) ? (mnA + (((nqA & 3) != 0) ? 1 : 0)) : 0;
        const int lenB = (nqB > 0) ? (mnB + (((nqB & 3) != 0) ? 1 : 0)) : 0;
        const int32_t* sbA = sel_blocks_batch + static_cast<size_t>(qt0) * 512u;
        const int32_t* sbB = sel_blocks_batch + static_cast<size_t>(qt1) * 512u;

        for (int i = tid; i < lenA; i += 128) {
            skv.init.a[0][i] = (i == mnA) ? nbA : ((nbA > 512) ? sbA[i] : i);
        }
        for (int j = tid; j < lenB; j += 128) {
            skv.init.a[1][j] = (j == mnB) ? nbB : ((nbB > 512) ? sbB[j] : j);
        }
        __syncthreads();

        for (int i = tid; i < lenA; i += 128) {
            const int v = skv.init.a[0][i];
            int lo = 0, hi = lenB;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[1][mid] < v) lo = mid + 1;
                else hi = mid;
            }
            const bool inB = (lo < lenB && skv.init.a[1][lo] == v);
            skv.init.lb_a_in_b[i] = static_cast<short>(lo | (inB ? 0x4000 : 0));
        }
        for (int j = tid; j < lenB; j += 128) {
            const int w = skv.init.a[1][j];
            int lo = 0, hi = lenA;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[0][mid] < w) lo = mid + 1;
                else hi = mid;
            }
            const bool inA = (lo < lenA && skv.init.a[0][lo] == w);
            skv.init.lb_b_in_a[j] = inA ? static_cast<short>(-1) : static_cast<short>(lo);
        }
        __syncthreads();

        int run_u = 0;
        for (int base = 0; base < 640; base += 128) {
            const int j = base + tid;
            const bool uniq = (j < lenB) && (skv.init.lb_b_in_a[j] >= 0);
            const uint32_t m_w = __ballot_sync(0xFFFFFFFFu, uniq);
            if (lane == 0) s_wcnt[warp] = __popc(m_w);
            __syncthreads();
            int w_before = 0, tot_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) w_before += s_wcnt[w];
                tot_blk += s_wcnt[w];
            }
            if (j < lenB) {
                skv.init.pref[j] = static_cast<short>(
                    run_u + w_before + __popc(m_w & ((1u << lane) - 1u)));
            }
            run_u += tot_blk;
            __syncthreads();
        }
        if (tid == 0) {
            skv.init.pref[lenB] = static_cast<short>(run_u);
            s_u_cnt = lenA + run_u;
        }
        __syncthreads();

        for (int i = tid; i < lenA; i += 128) {
            const int raw = skv.init.lb_a_in_b[i];
            const int j = raw & 0x3FFF;
            const uint32_t msk = (raw & 0x4000) ? 3u : 1u;
            const uint32_t pk = (static_cast<uint32_t>(skv.init.a[0][i]) << 2) | msk;
            const int dst = i + skv.init.pref[j];
            s_ublk_lo[dst] = static_cast<uint16_t>(pk & 0xFFFFu);
            s_ublk_hi[dst] = static_cast<uint8_t>(pk >> 16);
        }
        for (int j = tid; j < lenB; j += 128) {
            const int i_lb = skv.init.lb_b_in_a[j];
            if (i_lb >= 0) {
                const uint32_t pk = (static_cast<uint32_t>(skv.init.a[1][j]) << 2) | 2u;
                const int dst = i_lb + skv.init.pref[j];
                s_ublk_lo[dst] = static_cast<uint16_t>(pk & 0xFFFFu);
                s_ublk_hi[dst] = static_cast<uint8_t>(pk >> 16);
            }
        }
        __syncthreads();
    }

    // Full 256-dim per-head E4M3 Q in `q_reg[8][4]` (`32` regs, matched to `ldmatrix.x4` K-order!)
    uint32_t q_reg[8][4];
    float q_sc0 = 0.0f, q_sc1 = 0.0f;
    {
        float qam0 = 0.0f, qam1 = 0.0f;
        const float* qp0 = (qt0 < B) ? (q_in + static_cast<size_t>(qt0) * 4096u + hq * 256) : nullptr;
        const float* qp1 = (qt1 < B) ? (q_in + static_cast<size_t>(qt1) * 4096u + hq * 256) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = ks * 32 + tid4 * 8;
            const int d_hi = d_lo + 4;
            if (qp0) {
                const float4 a0 = *reinterpret_cast<const float4*>(qp0 + d_lo);
                const float4 a2 = *reinterpret_cast<const float4*>(qp0 + d_hi);
                qam0 = fmaxf(qam0, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
                qam0 = fmaxf(qam0, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
            }
            if (qp1) {
                const float4 b0 = *reinterpret_cast<const float4*>(qp1 + d_lo);
                const float4 b2 = *reinterpret_cast<const float4*>(qp1 + d_hi);
                qam1 = fmaxf(qam1, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
                qam1 = fmaxf(qam1, fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b2.z), fabsf(b2.w))));
            }
        }
        qam0 = fmaxf(qam0, __shfl_xor_sync(0xffffffffu, qam0, 1));
        qam0 = fmaxf(qam0, __shfl_xor_sync(0xffffffffu, qam0, 2));
        qam1 = fmaxf(qam1, __shfl_xor_sync(0xffffffffu, qam1, 1));
        qam1 = fmaxf(qam1, __shfl_xor_sync(0xffffffffu, qam1, 2));
        q_sc0 = (qam0 > 1e-12f) ? (qam0 * (0.0625f / 448.0f)) : 0.0f;
        q_sc1 = (qam1 > 1e-12f) ? (qam1 * (0.0625f / 448.0f)) : 0.0f;
        const float q_inv0 = (qam0 > 1e-12f) ? (448.0f * ptx_rcp_nr(qam0)) : 0.0f;
        const float q_inv1 = (qam1 > 1e-12f) ? (448.0f * ptx_rcp_nr(qam1)) : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = ks * 32 + tid4 * 8;
            const int d_hi = d_lo + 4;
            if (qp0) {
                const float4 a0 = *reinterpret_cast<const float4*>(qp0 + d_lo);
                const float4 a2 = *reinterpret_cast<const float4*>(qp0 + d_hi);
                q_reg[ks][0] = q4_pack_e4m3x4(a0.x * q_inv0, a0.y * q_inv0, a0.z * q_inv0, a0.w * q_inv0);
                q_reg[ks][2] = q4_pack_e4m3x4(a2.x * q_inv0, a2.y * q_inv0, a2.z * q_inv0, a2.w * q_inv0);
            } else {
                q_reg[ks][0] = 0u;
                q_reg[ks][2] = 0u;
            }
            if (qp1) {
                const float4 b0 = *reinterpret_cast<const float4*>(qp1 + d_lo);
                const float4 b2 = *reinterpret_cast<const float4*>(qp1 + d_hi);
                q_reg[ks][1] = q4_pack_e4m3x4(b0.x * q_inv1, b0.y * q_inv1, b0.z * q_inv1, b0.w * q_inv1);
                q_reg[ks][3] = q4_pack_e4m3x4(b2.x * q_inv1, b2.y * q_inv1, b2.z * q_inv1, b2.w * q_inv1);
            } else {
                q_reg[ks][1] = 0u;
                q_reg[ks][3] = 0u;
            }
        }
    }

    float o_acc[8][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int max_seq = max(s_nq[0], s_nq[1]);
    const int n_tiles = use_sparse ? ((s_u_cnt + 7) >> 3) : ((max_seq + 31) >> 5);

    auto prep_tile_meta = [&](int st, int tl) __attribute__((always_inline)) {
        if (tid < 32) {
            const int j = tid;
            uint32_t msk = 0u;
            int t = 0;
            if (!use_sparse) {
                t = tl * 32 + j;
                msk = ((t < s_nq[0]) ? 1u : 0u) | ((t < s_nq[1]) ? 2u : 0u);
            } else {
                const int ui = tl * 8 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = static_cast<uint32_t>(s_ublk_lo[ui])
                        | (static_cast<uint32_t>(s_ublk_hi[ui]) << 16);
                    t = static_cast<int>(pk >> 2) * 4 + (j & 3);
                    const uint32_t bm2 = pk & 3u;
                    msk = (((bm2 & 1u) != 0u && t < s_nq[0]) ? 1u : 0u)
                        | (((bm2 & 2u) != 0u && t < s_nq[1]) ? 2u : 0u);
                }
            }
            s_kv_tok[st][j] = t;
            s_kv_msk[st][j] = static_cast<uint8_t>(msk);
        }
    };

    auto issue_k_async = [&](int meta_st) __attribute__((always_inline)) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255 (`32` rows x `8` uint4)
            const int j = idx >> 3;
            const int q8 = idx & 7;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.fp4.sK_raw[j][q8 ^ (j & 7)],
                reinterpret_cast<const uint4*>(k_cache) + hs * 8u + q8,
                ok);
        }
        if (tid < 32) {
            const bool ok = (s_kv_msk[meta_st][tid] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][tid]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.fp4.sK_sc[tid],
                reinterpret_cast<const uint4*>(k_scales) + hs,
                ok);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    auto issue_v_async = [&](int meta_st) __attribute__((always_inline)) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255 (`32` rows x `8` uint4)
            const int j = idx >> 3;
            const int q8 = idx & 7;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.fp4.sV_raw[j][q8 ^ (j & 7)],
                reinterpret_cast<const uint4*>(v_cache) + hs * 8u + q8,
                ok);
        }
        if (tid < 32) {
            const bool ok = (s_kv_msk[meta_st][tid] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][tid]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.fp4.sV_sc[tid],
                reinterpret_cast<const uint4*>(v_scales) + hs,
                ok);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (n_tiles > 0) {
        prep_tile_meta(0, 0);
        if (n_tiles > 1) {
            prep_tile_meta(1, 1);
        }
        __syncthreads();
        issue_k_async(0);
        issue_v_async(0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int st = tile & 1;
        const int nxt = st ^ 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        __syncthreads();

        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int c0 = warp * 8 + tid4 * 2;
            const int j_k = warp * 8 + (lane & 7);
            #pragma unroll
            for (int ks_quad = 0; ks_quad < 2; ++ks_quad) {
                const int c8_k = ks_quad * 4 + (lane >> 3);
                uint32_t kr[4];
                q4_ldmatrix_x4_b16(kr[0], kr[1], kr[2], kr[3], &skv.fp4.sK_raw[j_k][c8_k ^ (j_k & 7)]);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int ks = ks_quad * 4 + sub;
                    const uint32_t w = kr[sub];
                    const uint32_t lo = (w << 2) & 0x3C3C3C3Cu;
                    const uint32_t hi = (w >> 2) & 0x3C3C3C3Cu;
                    const uint32_t b0 = __byte_perm(lo, hi, 0x5140u);
                    const uint32_t b1 = __byte_perm(lo, hi, 0x7362u);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    q4_mma_m16n8k32_e4m3_e2m1(
                        p0, p1, p2, p3,
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b0, b1);
                    const float sc0 = f16_to_f32(reinterpret_cast<const uint16_t*>(&skv.fp4.sK_sc[c0 + 0])[ks]);
                    const float sc1 = f16_to_f32(reinterpret_cast<const uint16_t*>(&skv.fp4.sK_sc[c0 + 1])[ks]);
                    sp[0] = fmaf(p0, sc0, sp[0]);
                    sp[1] = fmaf(p1, sc1, sp[1]);
                    sp[2] = fmaf(p2, sc0, sp[2]);
                    sp[3] = fmaf(p3, sc1, sp[3]);
                    asm volatile("" ::: "memory");
                }
            }
            const uint32_t m_c0 = s_kv_msk[st][c0 + 0];
            const uint32_t m_c1 = s_kv_msk[st][c0 + 1];
            const float s_mul = int_base2_max ? kQ4Log2E : 1.0f;
            sp[0] = ((m_c0 & 1u) != 0u) ? (sp[0] * (q_sc0 * s_mul)) : -1e30f;
            sp[1] = ((m_c1 & 1u) != 0u) ? (sp[1] * (q_sc0 * s_mul)) : -1e30f;
            sp[2] = ((m_c0 & 2u) != 0u) ? (sp[2] * (q_sc1 * s_mul)) : -1e30f;
            sp[3] = ((m_c1 & 2u) != 0u) ? (sp[3] * (q_sc1 * s_mul)) : -1e30f;

            float rm0 = fmaxf(sp[0], sp[1]);
            float rm1 = fmaxf(sp[2], sp[3]);
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (tid4 == 0) {
                s_wmax[warp][gid] = rm0;
                s_wmax[warp][gid + 8] = rm1;
            }
        }
        __syncthreads();

        if (tile + 1 < n_tiles) {
            issue_k_async(nxt);
        }

        {
            const float tm0 = fmaxf(fmaxf(s_wmax[0][gid], s_wmax[1][gid]),
                                    fmaxf(s_wmax[2][gid], s_wmax[3][gid]));
            const float tm1 = fmaxf(fmaxf(s_wmax[0][gid + 8], s_wmax[1][gid + 8]),
                                    fmaxf(s_wmax[2][gid + 8], s_wmax[3][gid + 8]));
            const float mn0 = int_base2_max ? fmaxf(m0, q4_int_base2_ceil(tm0)) : fmaxf(m0, tm0);
            const float mn1 = int_base2_max ? fmaxf(m1, q4_int_base2_ceil(tm1)) : fmaxf(m1, tm1);
            float eo0 = 1.0f, eo1 = 1.0f;
            if (mn0 > m0) {
                eo0 = int_base2_max ? q4_int_base2_rescale(m0, mn0) : ((m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][0] *= eo0;
                    o_acc[id][1] *= eo0;
                }
            }
            if (mn1 > m1) {
                eo1 = int_base2_max ? q4_int_base2_rescale(m1, mn1) : ((m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][2] *= eo1;
                    o_acc[id][3] *= eo1;
                }
            }
            const float p0 = (sp[0] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[0] - mn0) : ptx_exp(sp[0] - mn0));
            const float p1 = (sp[1] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[1] - mn0) : ptx_exp(sp[1] - mn0));
            const float p2 = (sp[2] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[2] - mn1) : ptx_exp(sp[2] - mn1));
            const float p3 = (sp[3] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[3] - mn1) : ptx_exp(sp[3] - mn1));
            sP[gid][warp * 4 + tid4]     = q4_pack_f16x2(p0, p1);
            sP[gid + 8][warp * 4 + tid4] = q4_pack_f16x2(p2, p3);

            float rsum0 = p0 + p1;
            float rsum1 = p2 + p3;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            if (tid4 == 0) {
                s_wsum[warp][gid] = rsum0;
                s_wsum[warp][gid + 8] = rsum1;
            }
            l0 *= eo0;
            l1 *= eo1;
            m0 = mn0;
            m1 = mn1;
        }

        if (tile + 1 < n_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        __syncthreads();

        l0 += (s_wsum[0][gid] + s_wsum[1][gid]) + (s_wsum[2][gid] + s_wsum[3][gid]);
        l1 += (s_wsum[0][gid + 8] + s_wsum[1][gid + 8]) + (s_wsum[2][gid + 8] + s_wsum[3][gid + 8]);
        if (tile + 2 < n_tiles) {
            prep_tile_meta(st, tile + 2);
        }

        // Direct packed 4-bit `sV_raw` (`4 KiB`) -> `ldmatrix.x4.trans` (`2` calls for `64` dims!)
        // + exact per-group `v_scale` absorbed into `f16x2` `P` (`8` `HMUL2`!)
        // + hardware `cvt.rn.f16x2.e2m1x2` register unpack -> exact FP16 `mma_m16n8k16_f16`!
        {
            const int t0 = tid4 * 2;
            #pragma unroll
            for (int ig = 0; ig < 2; ++ig) {
                const int g = warp * 2 + ig;
                const int id_base = ig * 4;
                uint32_t r0, r1, r2, r3;
                q4_ldmatrix_x4_trans_b16(r0, r1, r2, r3, &skv.fp4.sV_raw[lane][g ^ (lane & 7)]);
                {
                    const uint32_t vs01 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 0])[g])
                                        | (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 1])[g]) << 16);
                    const uint32_t vs89 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 8])[g])
                                        | (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 9])[g]) << 16);
                    const uint32_t a0 = q4_mul_f16x2(sP[gid][tid4], vs01);
                    const uint32_t a1 = q4_mul_f16x2(sP[gid + 8][tid4], vs01);
                    const uint32_t a2 = q4_mul_f16x2(sP[gid][tid4 + 4], vs89);
                    const uint32_t a3 = q4_mul_f16x2(sP[gid + 8][tid4 + 4], vs89);
                    uint32_t u0, u1, w0, w1;
                    q4_e2m1x8_deinterleave_lo_f16x2x2(r0, u0, u1);
                    q4_e2m1x8_deinterleave_lo_f16x2x2(r1, w0, w1);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 0][0], o_acc[id_base + 0][1], o_acc[id_base + 0][2], o_acc[id_base + 0][3], a0, a1, a2, a3, u0, w0);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 1][0], o_acc[id_base + 1][1], o_acc[id_base + 1][2], o_acc[id_base + 1][3], a0, a1, a2, a3, u1, w1);
                    q4_e2m1x8_deinterleave_hi_f16x2x2(r0, u0, u1);
                    q4_e2m1x8_deinterleave_hi_f16x2x2(r1, w0, w1);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 2][0], o_acc[id_base + 2][1], o_acc[id_base + 2][2], o_acc[id_base + 2][3], a0, a1, a2, a3, u0, w0);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 3][0], o_acc[id_base + 3][1], o_acc[id_base + 3][2], o_acc[id_base + 3][3], a0, a1, a2, a3, u1, w1);
                }
                asm volatile("" ::: "memory");
                {
                    const uint32_t vs16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 16])[g])
                                        | (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 17])[g]) << 16);
                    const uint32_t vs24 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 24])[g])
                                        | (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[t0 + 25])[g]) << 16);
                    const uint32_t a0 = q4_mul_f16x2(sP[gid][tid4 + 8], vs16);
                    const uint32_t a1 = q4_mul_f16x2(sP[gid + 8][tid4 + 8], vs16);
                    const uint32_t a2 = q4_mul_f16x2(sP[gid][tid4 + 12], vs24);
                    const uint32_t a3 = q4_mul_f16x2(sP[gid + 8][tid4 + 12], vs24);
                    uint32_t u0, u1, w0, w1;
                    q4_e2m1x8_deinterleave_lo_f16x2x2(r2, u0, u1);
                    q4_e2m1x8_deinterleave_lo_f16x2x2(r3, w0, w1);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 0][0], o_acc[id_base + 0][1], o_acc[id_base + 0][2], o_acc[id_base + 0][3], a0, a1, a2, a3, u0, w0);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 1][0], o_acc[id_base + 1][1], o_acc[id_base + 1][2], o_acc[id_base + 1][3], a0, a1, a2, a3, u1, w1);
                    q4_e2m1x8_deinterleave_hi_f16x2x2(r2, u0, u1);
                    q4_e2m1x8_deinterleave_hi_f16x2x2(r3, w0, w1);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 2][0], o_acc[id_base + 2][1], o_acc[id_base + 2][2], o_acc[id_base + 2][3], a0, a1, a2, a3, u0, w0);
                    q4_mma_m16n8k16_f16(o_acc[id_base + 3][0], o_acc[id_base + 3][1], o_acc[id_base + 3][2], o_acc[id_base + 3][3], a0, a1, a2, a3, u1, w1);
                }
                asm volatile("" ::: "memory");
            }
            if (tile + 1 < n_tiles) {
                __syncthreads();
                issue_v_async(nxt);
            }
        }
    }
    q4_pdl_trigger();

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    const float lim = (out_qfmt == 3) ? 448.0f : 127.0f;
    const float inv_lim = (out_qfmt == 3) ? (1.0f / 448.0f) : (1.0f / 127.0f);

    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int ig = 0; ig < 2; ++ig) {
        const int id0 = ig * 4;
        const int d0 = (warp * 2 + ig) * 32 + tid4 * 8;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float4 g0 = *reinterpret_cast<const float4*>(q_gate + off0);
            const float4 g1 = *reinterpret_cast<const float4*>(q_gate + off0 + 4);
            const float v0 = (o_acc[id0 + 0][0] * inv_l0) * g0.x;
            const float v1 = (o_acc[id0 + 1][0] * inv_l0) * g0.y;
            const float v2 = (o_acc[id0 + 2][0] * inv_l0) * g0.z;
            const float v3 = (o_acc[id0 + 3][0] * inv_l0) * g0.w;
            const float v4 = (o_acc[id0 + 0][1] * inv_l0) * g1.x;
            const float v5 = (o_acc[id0 + 1][1] * inv_l0) * g1.y;
            const float v6 = (o_acc[id0 + 2][1] * inv_l0) * g1.z;
            const float v7 = (o_acc[id0 + 3][1] * inv_l0) * g1.w;
            o_acc[id0 + 0][0] = v0; o_acc[id0 + 1][0] = v1; o_acc[id0 + 2][0] = v2; o_acc[id0 + 3][0] = v3;
            o_acc[id0 + 0][1] = v4; o_acc[id0 + 1][1] = v5; o_acc[id0 + 2][1] = v6; o_acc[id0 + 3][1] = v7;
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            if (out) {
                *reinterpret_cast<float4*>(out + off0)     = make_float4(v0, v1, v2, v3);
                *reinterpret_cast<float4*>(out + off0 + 4) = make_float4(v4, v5, v6, v7);
            }
            if (out_bf16) {
                *reinterpret_cast<uint4*>(out_bf16 + off0) = make_uint4(
                    q4_pack_bf16x2(v0, v1), q4_pack_bf16x2(v2, v3),
                    q4_pack_bf16x2(v4, v5), q4_pack_bf16x2(v6, v7));
            }
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float4 g0 = *reinterpret_cast<const float4*>(q_gate + off1);
            const float4 g1 = *reinterpret_cast<const float4*>(q_gate + off1 + 4);
            const float v0 = (o_acc[id0 + 0][2] * inv_l1) * g0.x;
            const float v1 = (o_acc[id0 + 1][2] * inv_l1) * g0.y;
            const float v2 = (o_acc[id0 + 2][2] * inv_l1) * g0.z;
            const float v3 = (o_acc[id0 + 3][2] * inv_l1) * g0.w;
            const float v4 = (o_acc[id0 + 0][3] * inv_l1) * g1.x;
            const float v5 = (o_acc[id0 + 1][3] * inv_l1) * g1.y;
            const float v6 = (o_acc[id0 + 2][3] * inv_l1) * g1.z;
            const float v7 = (o_acc[id0 + 3][3] * inv_l1) * g1.w;
            o_acc[id0 + 0][2] = v0; o_acc[id0 + 1][2] = v1; o_acc[id0 + 2][2] = v2; o_acc[id0 + 3][2] = v3;
            o_acc[id0 + 0][3] = v4; o_acc[id0 + 1][3] = v5; o_acc[id0 + 2][3] = v6; o_acc[id0 + 3][3] = v7;
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            if (out) {
                *reinterpret_cast<float4*>(out + off1)     = make_float4(v0, v1, v2, v3);
                *reinterpret_cast<float4*>(out + off1 + 4) = make_float4(v4, v5, v6, v7);
            }
            if (out_bf16) {
                *reinterpret_cast<uint4*>(out_bf16 + off1) = make_uint4(
                    q4_pack_bf16x2(v0, v1), q4_pack_bf16x2(v2, v3),
                    q4_pack_bf16x2(v4, v5), q4_pack_bf16x2(v6, v7));
            }
        }
    }

    if (out_q8 != nullptr && out_qfmt >= 0) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        __syncthreads();
        if (tid4 == 0) {
            skv.s_am[warp][gid] = make_float2(am0, am1);
        }
        __syncthreads();

        const int half128 = warp >> 1;
        const int sub64 = warp & 1;
        const float2 p0 = skv.s_am[half128 * 2 + 0][gid];
        const float2 p1 = skv.s_am[half128 * 2 + 1][gid];
        am0 = fmaxf(p0.x, p1.x);
        am1 = fmaxf(p0.y, p1.y);

        const int cb = hq * 2 + half128;
        const float sc0 = (am0 > 1e-12f) ? (am0 * inv_lim) : 1.0f;
        const float inv0 = (am0 > 1e-12f) ? (lim * ptx_rcp_nr(am0)) : 0.0f;
        const float sc1 = (am1 > 1e-12f) ? (am1 * inv_lim) : 1.0f;
        const float inv1 = (am1 > 1e-12f) ? (lim * ptx_rcp_nr(am1)) : 0.0f;
        if (sub64 == 0 && tid4 == 0) {
            if (qt0 < B) out_sc[static_cast<size_t>(qt0) * 32u + cb] = sc0;
            if (qt1 < B) out_sc[static_cast<size_t>(qt1) * 32u + cb] = sc1;
        }
        auto pack4_q = [out_qfmt](float x0, float x1, float x2, float x3, float inv) __attribute__((always_inline)) -> uint32_t {
            if (out_qfmt == 3) {
                return q4_pack_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
            }
            const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(x0 * inv)));
            const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(x1 * inv)));
            const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(x2 * inv)));
            const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(x3 * inv)));
            return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        };
        #pragma unroll
        for (int ig = 0; ig < 2; ++ig) {
            const int id0 = ig * 4;
            const int w_off = sub64 * 16 + ig * 8 + tid4 * 2;
            if (qt0 < B) {
                const uint32_t pk0 = pack4_q(o_acc[id0 + 0][0], o_acc[id0 + 1][0], o_acc[id0 + 2][0], o_acc[id0 + 3][0], inv0);
                const uint32_t pk1 = pack4_q(o_acc[id0 + 0][1], o_acc[id0 + 1][1], o_acc[id0 + 2][1], o_acc[id0 + 3][1], inv0);
                *reinterpret_cast<uint2*>(out_q8 + static_cast<size_t>(qt0) * 1024u + cb * 32 + w_off) = make_uint2(pk0, pk1);
            }
            if (qt1 < B) {
                const uint32_t pk0 = pack4_q(o_acc[id0 + 0][2], o_acc[id0 + 1][2], o_acc[id0 + 2][2], o_acc[id0 + 3][2], inv1);
                const uint32_t pk1 = pack4_q(o_acc[id0 + 0][3], o_acc[id0 + 1][3], o_acc[id0 + 2][3], o_acc[id0 + 3][3], inv1);
                *reinterpret_cast<uint2*>(out_q8 + static_cast<size_t>(qt1) * 1024u + cb * 32 + w_off) = make_uint2(pk0, pk1);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// P530-4a0. `4 CTAs/SM` (`Block = 128`, `16 warps/SM` in `100 KiB` carveout!) `BM_Q = 2, KV_TILE = 16`
// Single-Pair Zero-Union-Bloat + 1-Level `O(log 512)` Sorted Merge + Leapfrog `cp.async.wait_group 1`
// + Native `INT8` Tensor Core `q4_mma_m16n8k32_s8` (`0` K-unpack, `0` extra barrier!)
// + 2-Warp Parallel Softmax + Conditional `o_acc` Rescale + Fused `Block-128 INT8/FP8` Epilogue + PDL!
// Grid: `(2, ceil(B / 2))`, Block: `128`.
// ----------------------------------------------------------------------------
// Fast Blackwell hardware E2M1x8 -> FP16x8 scaled unpack for In-Place NVFP4 QSA TC Prefill (`#578`).
__device__ __forceinline__ uint4 q4_e2m1x8_to_f16x8_scaled(uint32_t w, uint32_t sc_h2) {
    uint32_t h0, h1, h2, h3;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w));
#else
    h0 = q4_pack_f16x2(q4_e2m1_to_f32(w & 0xFu),         q4_e2m1_to_f32((w >> 4) & 0xFu));
    h1 = q4_pack_f16x2(q4_e2m1_to_f32((w >> 8) & 0xFu),  q4_e2m1_to_f32((w >> 12) & 0xFu));
    h2 = q4_pack_f16x2(q4_e2m1_to_f32((w >> 16) & 0xFu), q4_e2m1_to_f32((w >> 20) & 0xFu));
    h3 = q4_pack_f16x2(q4_e2m1_to_f32((w >> 24) & 0xFu), q4_e2m1_to_f32((w >> 28) & 0xFu));
#endif
    return make_uint4(
        q4_mul_f16x2(h0, sc_h2),
        q4_mul_f16x2(h1, sc_h2),
        q4_mul_f16x2(h2, sc_h2),
        q4_mul_f16x2(h3, sc_h2));
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_flash_attn_2q_sparse(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ out_q8,            // Optional [B, 1024] (`int8x4` / `e4m3x4`)
    float* __restrict__ out_sc,               // Optional [B, 32]
    int out_qfmt,                             // -1 = off, 0 = i8, 3 = fp8
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) {
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    kv_int8 &= 0xFF;
    q4_pdl_wait();
    const int hkv = static_cast<int>(blockIdx.x);
    const int qt0 = static_cast<int>(blockIdx.y) * 2;
    const int qt1 = qt0 + 1;
    if (qt0 >= B) {
        q4_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;
    const int dw = warp;                           // 0..3 (`64` head-dims/warp in `P*V` & epilogue)
    const int dw_n = warp >> 1;                    // 0..1 (`8` KV cols/warp -> `16` KV cols/tile!)
    const int dw_k = warp & 1;                     // 0..1 (`128` head-dims/warp in `Q*K^T`)
    const int gid = lane >> 2;                     // 0..7 (`8` GQA heads!)
    const int tid4 = lane & 3;                     // 0..3
    const int hq = hkv * 8 + gid;

    __shared__ alignas(16) union {
        struct {
            uint4 sK[16][32];                      //  8,192 B
            uint4 sV[16][32];                      //  8,192 B
        } fp16;
        struct {
            uint4 sV_f16[16][32];                  //  8,192 B
            uint4 sK_raw[16][16];                  //  4,096 B
            uint4 sV_raw[16][16];                  //  4,096 B
        } i8;
        struct {
            uint4 sKV_f16[16][32];                 //  8,192 B (offset 0 == fp16.sK == i8.sV_f16)
            uint4 sK_raw[16][8];                   //  2,048 B
            uint4 sK_sc[16];                       //    256 B
            uint4 sV_raw[16][8];                   //  2,048 B
            uint4 sV_sc[16];                       //    256 B (`12,800 B <= 16,384 B`, 0 extra SMEM!)
        } fp4;
        struct {
            int32_t a[2][516];                     //  4,128 B
            short lb_a_in_b[516];                  //  1,032 B
            short lb_b_in_a[516];                  //  1,032 B
            short pref[516];                       //  1,032 B (`7,224 B <= 16,384 B`!)
        } init;
        float2 s_am[4][8];                         //    256 B
    } skv;                                         // 16,384 B
    __shared__ uint16_t s_ublk_lo[1028];           //  2,056 B
    __shared__ uint8_t  s_ublk_hi[1028];           //  1,028 B (`24`-bit packed `(blk<<2)|msk`!)
    __shared__ float4 s_sp_k1[2][32];              //  1,024 B (`dw_k = 1` -> `dw_k = 0`)
    __shared__ uint32_t sP[16][8];                 //    512 B (`16` rows x `8` packed f16x2)
    __shared__ float s_wmax[2][16];                //    128 B
    __shared__ float s_wsum[2][16];                //    128 B
    __shared__ int s_kv_tok[2][16];                //    128 B
    __shared__ uint32_t s_kv_msk[2][16];           //    128 B
    __shared__ uint32_t s_ks_u32[2][16];           //    128 B
    __shared__ uint32_t s_vs_u32[2][16];           //    128 B
    __shared__ int s_nq[2];                        //      8 B
    __shared__ int s_wcnt[4];                      //     16 B
    __shared__ int s_any_sparse;                   //      4 B
    __shared__ int s_u_cnt;                        //      4 B (`21,804 B <= 24,576 B` -> `4 CTAs/SM`!)

    if (tid < 2) {
        const int qt = qt0 + tid;
        s_nq[tid] = (qt < B) ? (start_pos + qt + 1) : 0;
    }
    if (tid == 0) {
        int sp_flag = 0;
        if (sel_blocks_batch != nullptr) {
            const int nq0 = (qt0 < B) ? (start_pos + qt0 + 1) : 0;
            const int nq1 = (qt1 < B) ? (start_pos + qt1 + 1) : 0;
            if ((nq0 >> 2) > 512 || (nq1 >> 2) > 512) sp_flag = 1;
        }
        s_any_sparse = sp_flag;
    }
    __syncthreads();

    const bool use_sparse = (s_any_sparse != 0);
    if (use_sparse) {
        const int nqA = s_nq[0];
        const int nqB = s_nq[1];
        const int nbA = nqA >> 2, mnA = (nbA > 512) ? 512 : nbA;
        const int nbB = nqB >> 2, mnB = (nbB > 512) ? 512 : nbB;
        const int lenA = (nqA > 0) ? (mnA + (((nqA & 3) != 0) ? 1 : 0)) : 0;
        const int lenB = (nqB > 0) ? (mnB + (((nqB & 3) != 0) ? 1 : 0)) : 0;
        const int32_t* sbA = sel_blocks_batch + static_cast<size_t>(qt0) * 512u;
        const int32_t* sbB = sel_blocks_batch + static_cast<size_t>(qt1) * 512u;

        for (int i = tid; i < lenA; i += 128) {
            skv.init.a[0][i] = (i == mnA) ? nbA : ((nbA > 512) ? sbA[i] : i);
        }
        for (int j = tid; j < lenB; j += 128) {
            skv.init.a[1][j] = (j == mnB) ? nbB : ((nbB > 512) ? sbB[j] : j);
        }
        __syncthreads();

        for (int i = tid; i < lenA; i += 128) {
            const int v = skv.init.a[0][i];
            int lo = 0, hi = lenB;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[1][mid] < v) lo = mid + 1;
                else hi = mid;
            }
            const bool inB = (lo < lenB && skv.init.a[1][lo] == v);
            skv.init.lb_a_in_b[i] = static_cast<short>(lo | (inB ? 0x4000 : 0));
        }
        for (int j = tid; j < lenB; j += 128) {
            const int w = skv.init.a[1][j];
            int lo = 0, hi = lenA;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[0][mid] < w) lo = mid + 1;
                else hi = mid;
            }
            const bool inA = (lo < lenA && skv.init.a[0][lo] == w);
            skv.init.lb_b_in_a[j] = inA ? static_cast<short>(-1) : static_cast<short>(lo);
        }
        __syncthreads();

        int run_u = 0;
        for (int base = 0; base < 640; base += 128) {
            const int j = base + tid;
            const bool uniq = (j < lenB) && (skv.init.lb_b_in_a[j] >= 0);
            const uint32_t m_w = __ballot_sync(0xFFFFFFFFu, uniq);
            if (lane == 0) s_wcnt[warp] = __popc(m_w);
            __syncthreads();
            int w_before = 0, tot_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) w_before += s_wcnt[w];
                tot_blk += s_wcnt[w];
            }
            if (j < lenB) {
                skv.init.pref[j] = static_cast<short>(
                    run_u + w_before + __popc(m_w & ((1u << lane) - 1u)));
            }
            run_u += tot_blk;
            __syncthreads();
        }
        if (tid == 0) {
            skv.init.pref[lenB] = static_cast<short>(run_u);
            s_u_cnt = lenA + run_u;
        }
        __syncthreads();

        for (int i = tid; i < lenA; i += 128) {
            const int raw = skv.init.lb_a_in_b[i];
            const int j = raw & 0x3FFF;
            const uint32_t msk = (raw & 0x4000) ? 3u : 1u;
            const uint32_t pk = (static_cast<uint32_t>(skv.init.a[0][i]) << 2) | msk;
            const int dst = i + skv.init.pref[j];
            s_ublk_lo[dst] = static_cast<uint16_t>(pk & 0xFFFFu);
            s_ublk_hi[dst] = static_cast<uint8_t>(pk >> 16);
        }
        for (int j = tid; j < lenB; j += 128) {
            const int i_lb = skv.init.lb_b_in_a[j];
            if (i_lb >= 0) {
                const uint32_t pk = (static_cast<uint32_t>(skv.init.a[1][j]) << 2) | 2u;
                const int dst = i_lb + skv.init.pref[j];
                s_ublk_lo[dst] = static_cast<uint16_t>(pk & 0xFFFFu);
                s_ublk_hi[dst] = static_cast<uint8_t>(pk >> 16);
            }
        }
        __syncthreads();
    }

    uint32_t q_reg[8][4];
    float q_sc0 = 0.0f, q_sc1 = 0.0f;
    if (kv_int8 != 1) {
        const int ks_base = dw_k * 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = (ks_base + ks) * 16 + tid4 * 2;
            const int d_hi = d_lo + 8;
            uint32_t qr0 = 0u, qr1 = 0u, qr2 = 0u, qr3 = 0u;
            if (qt0 < B) {
                const float* qp0 = q_in + static_cast<size_t>(qt0) * 4096u + hq * 256;
                const float2 f0 = *reinterpret_cast<const float2*>(qp0 + d_lo);
                const float2 f2 = *reinterpret_cast<const float2*>(qp0 + d_hi);
                qr0 = q4_pack_f16x2(f0.x * 0.0625f, f0.y * 0.0625f);
                qr2 = q4_pack_f16x2(f2.x * 0.0625f, f2.y * 0.0625f);
            }
            if (qt1 < B) {
                const float* qp1 = q_in + static_cast<size_t>(qt1) * 4096u + hq * 256;
                const float2 f1 = *reinterpret_cast<const float2*>(qp1 + d_lo);
                const float2 f3 = *reinterpret_cast<const float2*>(qp1 + d_hi);
                qr1 = q4_pack_f16x2(f1.x * 0.0625f, f1.y * 0.0625f);
                qr3 = q4_pack_f16x2(f3.x * 0.0625f, f3.y * 0.0625f);
            }
            q_reg[ks][0] = qr0;
            q_reg[ks][1] = qr1;
            q_reg[ks][2] = qr2;
            q_reg[ks][3] = qr3;
        }
    } else {
        const int d_base = dw_k * 128;
        float qam0 = 0.0f, qam1 = 0.0f;
        const float* qp0 = (qt0 < B) ? (q_in + static_cast<size_t>(qt0) * 4096u + hq * 256 + d_base) : nullptr;
        const float* qp1 = (qt1 < B) ? (q_in + static_cast<size_t>(qt1) * 4096u + hq * 256 + d_base) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d_lo = ks * 32 + tid4 * 4;
            const int d_hi = d_lo + 16;
            if (qp0) {
                const float4 a0 = *reinterpret_cast<const float4*>(qp0 + d_lo);
                const float4 a2 = *reinterpret_cast<const float4*>(qp0 + d_hi);
                qam0 = fmaxf(qam0, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
                qam0 = fmaxf(qam0, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
            }
            if (qp1) {
                const float4 b0 = *reinterpret_cast<const float4*>(qp1 + d_lo);
                const float4 b2 = *reinterpret_cast<const float4*>(qp1 + d_hi);
                qam1 = fmaxf(qam1, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
                qam1 = fmaxf(qam1, fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b2.z), fabsf(b2.w))));
            }
        }
        qam0 = fmaxf(qam0, __shfl_xor_sync(0xffffffffu, qam0, 1));
        qam0 = fmaxf(qam0, __shfl_xor_sync(0xffffffffu, qam0, 2));
        qam1 = fmaxf(qam1, __shfl_xor_sync(0xffffffffu, qam1, 1));
        qam1 = fmaxf(qam1, __shfl_xor_sync(0xffffffffu, qam1, 2));
        q_sc0 = (qam0 > 1e-12f) ? (qam0 * (0.0625f / 127.0f)) : 0.0f;
        q_sc1 = (qam1 > 1e-12f) ? (qam1 * (0.0625f / 127.0f)) : 0.0f;
        const float q_inv0 = (qam0 > 1e-12f) ? (127.0f * ptx_rcp_nr(qam0)) : 0.0f;
        const float q_inv1 = (qam1 > 1e-12f) ? (127.0f * ptx_rcp_nr(qam1)) : 0.0f;
        auto pack_s8x4 = [](float4 v, float inv) __attribute__((always_inline)) -> uint32_t {
            const uint32_t c0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.x * inv)));
            const uint32_t c1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.y * inv)));
            const uint32_t c2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.z * inv)));
            const uint32_t c3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v.w * inv)));
            return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        };
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d_lo = ks * 32 + tid4 * 4;
            const int d_hi = d_lo + 16;
            q_reg[ks][0] = qp0 ? pack_s8x4(*reinterpret_cast<const float4*>(qp0 + d_lo), q_inv0) : 0u;
            q_reg[ks][2] = qp0 ? pack_s8x4(*reinterpret_cast<const float4*>(qp0 + d_hi), q_inv0) : 0u;
            q_reg[ks][1] = qp1 ? pack_s8x4(*reinterpret_cast<const float4*>(qp1 + d_lo), q_inv1) : 0u;
            q_reg[ks][3] = qp1 ? pack_s8x4(*reinterpret_cast<const float4*>(qp1 + d_hi), q_inv1) : 0u;
        }
    }

    float o_acc[8][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int max_seq = max(s_nq[0], s_nq[1]);
    const int n_tiles = use_sparse ? ((s_u_cnt + 3) >> 2) : ((max_seq + 15) >> 4);
    const int sc_shift = hkv * 16;

    auto prep_tile_meta = [&](int st, int tl) __attribute__((always_inline)) {
        if (tid < 16) {
            const int j = tid;
            uint32_t msk = 0u;
            int t = 0;
            if (!use_sparse) {
                t = tl * 16 + j;
                msk = ((t < s_nq[0]) ? 1u : 0u) | ((t < s_nq[1]) ? 2u : 0u);
            } else {
                const int ui = tl * 4 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = static_cast<uint32_t>(s_ublk_lo[ui])
                        | (static_cast<uint32_t>(s_ublk_hi[ui]) << 16);
                    t = static_cast<int>(pk >> 2) * 4 + (j & 3);
                    const uint32_t bm2 = pk & 3u;
                    msk = (((bm2 & 1u) != 0u && t < s_nq[0]) ? 1u : 0u)
                        | (((bm2 & 2u) != 0u && t < s_nq[1]) ? 2u : 0u);
                }
            }
            s_kv_tok[st][j] = t;
            s_kv_msk[st][j] = msk;
        }
    };

    auto issue_k_async = [&](int meta_st) __attribute__((always_inline)) {
        if (kv_int8 == 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.fp16.sK[j][lane ^ (j & 7)],
                    reinterpret_cast<const uint4*>(k_cache) + hs * 32u + lane,
                    ok);
            }
        } else if (kv_int8 == 1) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 128;
                const int j = idx >> 4;
                const int q16 = idx & 15;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.i8.sK_raw[j][q16 ^ (j & 7)],
                    reinterpret_cast<const uint4*>(k_cache) + hs * 16u + q16,
                    ok);
            }
            if (tid < 16) {
                const bool ok = (s_kv_msk[meta_st][tid] != 0u);
                const size_t t = ok ? static_cast<size_t>(s_kv_tok[meta_st][tid]) : 0u;
                q4_mxf4::cp_async4_ca_pred(
                    &s_ks_u32[meta_st][tid],
                    reinterpret_cast<const uint32_t*>(k_scales) + t,
                    ok);
            }
        } else {
            const int j = tid >> 3;
            const int q8 = tid & 7;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.fp4.sK_raw[j][q8],
                reinterpret_cast<const uint4*>(k_cache) + hs * 8u + q8,
                ok);
            if (tid < 16) {
                const bool ok_s = (s_kv_msk[meta_st][tid] != 0u);
                const size_t hs_s = ok_s ? (static_cast<size_t>(s_kv_tok[meta_st][tid]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.fp4.sK_sc[tid],
                    reinterpret_cast<const uint4*>(k_scales) + hs_s,
                    ok_s);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    auto issue_v_async = [&](int meta_st) __attribute__((always_inline)) {
        if (kv_int8 == 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.fp16.sV[j][lane ^ (j & 7)],
                    reinterpret_cast<const uint4*>(v_cache) + hs * 32u + lane,
                    ok);
            }
        } else if (kv_int8 == 1) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 128;
                const int j = idx >> 4;
                const int q16 = idx & 15;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.i8.sV_raw[j][q16 ^ (j & 7)],
                    reinterpret_cast<const uint4*>(v_cache) + hs * 16u + q16,
                    ok);
            }
            if (tid < 16) {
                const bool ok = (s_kv_msk[meta_st][tid] != 0u);
                const size_t t = ok ? static_cast<size_t>(s_kv_tok[meta_st][tid]) : 0u;
                q4_mxf4::cp_async4_ca_pred(
                    &s_vs_u32[meta_st][tid],
                    reinterpret_cast<const uint32_t*>(v_scales) + t,
                    ok);
            }
        } else {
            const int j = tid >> 3;
            const int q8 = tid & 7;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.fp4.sV_raw[j][q8],
                reinterpret_cast<const uint4*>(v_cache) + hs * 8u + q8,
                ok);
            if (tid < 16) {
                const bool ok_s = (s_kv_msk[meta_st][tid] != 0u);
                const size_t hs_s = ok_s ? (static_cast<size_t>(s_kv_tok[meta_st][tid]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.fp4.sV_sc[tid],
                    reinterpret_cast<const uint4*>(v_scales) + hs_s,
                    ok_s);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (n_tiles > 0) {
        prep_tile_meta(0, 0);
        if (n_tiles > 1) {
            prep_tile_meta(1, 1);
        }
        __syncthreads();
        issue_k_async(0);
        issue_v_async(0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int st = tile & 1;
        const int nxt = st ^ 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        __syncthreads();

        if (kv_int8 == 2) {
            uint32_t kw_raw[4];
            uint32_t ks_h2[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                kw_raw[s] = reinterpret_cast<const uint32_t*>(&skv.fp4.sK_raw[j][0])[lane];
                const uint16_t sh = reinterpret_cast<const uint16_t*>(&skv.fp4.sK_sc[j])[lane >> 2];
                ks_h2[s] = static_cast<uint32_t>(sh) * 0x00010001u;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                skv.fp4.sKV_f16[j][lane ^ (j & 7)] = q4_e2m1x8_to_f16x8_scaled(kw_raw[s], ks_h2[s]);
            }
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_k_async(nxt);
            }
        }

        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int j_k = dw_n * 8 + (lane & 7);
            if (kv_int8 != 1) {
                const int c32_k_base = dw_k * 16;
                #pragma unroll
                for (int ks_pair = 0; ks_pair < 4; ++ks_pair) {
                    const int ks0 = ks_pair * 2;
                    const int ks1 = ks0 + 1;
                    const int c32_k = c32_k_base + ks_pair * 4 + (lane >> 3);
                    uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                    q4_ldmatrix_x4_b16(kb0_0, kb0_1, kb1_0, kb1_1, &skv.fp16.sK[j_k][c32_k ^ (j_k & 7)]);
                    q4_mma_m16n8k16_f16(
                        sp[0], sp[1], sp[2], sp[3],
                        q_reg[ks0][0], q_reg[ks0][1], q_reg[ks0][2], q_reg[ks0][3],
                        kb0_0, kb0_1);
                    q4_mma_m16n8k16_f16(
                        sp[0], sp[1], sp[2], sp[3],
                        q_reg[ks1][0], q_reg[ks1][1], q_reg[ks1][2], q_reg[ks1][3],
                        kb1_0, kb1_1);
                    asm volatile("" ::: "memory");
                }
            } else {
                int32_t isp[4] = {0, 0, 0, 0};
                const int c16_k_base = dw_k * 8;
                #pragma unroll
                for (int ks_pair = 0; ks_pair < 2; ++ks_pair) {
                    const int ks0 = ks_pair * 2;
                    const int ks1 = ks0 + 1;
                    const int c16_k = c16_k_base + ks_pair * 4 + (lane >> 3);
                    uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                    q4_ldmatrix_x4_b16(kb0_0, kb0_1, kb1_0, kb1_1, &skv.i8.sK_raw[j_k][c16_k ^ (j_k & 7)]);
                    q4_mma_m16n8k32_s8(
                        isp[0], isp[1], isp[2], isp[3],
                        q_reg[ks0][0], q_reg[ks0][1], q_reg[ks0][2], q_reg[ks0][3],
                        kb0_0, kb0_1);
                    q4_mma_m16n8k32_s8(
                        isp[0], isp[1], isp[2], isp[3],
                        q_reg[ks1][0], q_reg[ks1][1], q_reg[ks1][2], q_reg[ks1][3],
                        kb1_0, kb1_1);
                    asm volatile("" ::: "memory");
                }
                sp[0] = static_cast<float>(isp[0]) * q_sc0;
                sp[1] = static_cast<float>(isp[1]) * q_sc0;
                sp[2] = static_cast<float>(isp[2]) * q_sc1;
                sp[3] = static_cast<float>(isp[3]) * q_sc1;
            }
            if (dw_k == 1) {
                s_sp_k1[dw_n][lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
            }
        }
        __syncthreads();

        if (kv_int8 != 2 && tile + 1 < n_tiles) {
            issue_k_async(nxt);
        }

        if (dw_k == 0) {
            const float4 k1 = s_sp_k1[dw_n][lane];
            sp[0] += k1.x;
            sp[1] += k1.y;
            sp[2] += k1.z;
            sp[3] += k1.w;
            const int c0 = dw_n * 8 + tid4 * 2;
            if (kv_int8 == 1) {
                const float ks_c0 = f16_to_f32(static_cast<uint16_t>(s_ks_u32[st][c0 + 0] >> sc_shift));
                const float ks_c1 = f16_to_f32(static_cast<uint16_t>(s_ks_u32[st][c0 + 1] >> sc_shift));
                sp[0] *= ks_c0;
                sp[1] *= ks_c1;
                sp[2] *= ks_c0;
                sp[3] *= ks_c1;
            }
            const uint32_t m_c0 = s_kv_msk[st][c0 + 0];
            const uint32_t m_c1 = s_kv_msk[st][c0 + 1];
            const float s_mul = int_base2_max ? kQ4Log2E : 1.0f;
            sp[0] = ((m_c0 & 1u) != 0u) ? (sp[0] * s_mul) : -1e30f;
            sp[1] = ((m_c1 & 1u) != 0u) ? (sp[1] * s_mul) : -1e30f;
            sp[2] = ((m_c0 & 2u) != 0u) ? (sp[2] * s_mul) : -1e30f;
            sp[3] = ((m_c1 & 2u) != 0u) ? (sp[3] * s_mul) : -1e30f;

            float rm0 = fmaxf(sp[0], sp[1]);
            float rm1 = fmaxf(sp[2], sp[3]);
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (tid4 == 0) {
                s_wmax[dw_n][gid] = rm0;
                s_wmax[dw_n][gid + 8] = rm1;
            }
        }
        __syncthreads();

        {
            const float tm0 = fmaxf(s_wmax[0][gid], s_wmax[1][gid]);
            const float tm1 = fmaxf(s_wmax[0][gid + 8], s_wmax[1][gid + 8]);
            const float mn0 = int_base2_max ? fmaxf(m0, q4_int_base2_ceil(tm0)) : fmaxf(m0, tm0);
            const float mn1 = int_base2_max ? fmaxf(m1, q4_int_base2_ceil(tm1)) : fmaxf(m1, tm1);
            float eo0 = 1.0f, eo1 = 1.0f;
            if (mn0 > m0) {
                eo0 = int_base2_max ? q4_int_base2_rescale(m0, mn0) : ((m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][0] *= eo0;
                    o_acc[id][1] *= eo0;
                }
            }
            if (mn1 > m1) {
                eo1 = int_base2_max ? q4_int_base2_rescale(m1, mn1) : ((m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][2] *= eo1;
                    o_acc[id][3] *= eo1;
                }
            }
            if (dw_k == 0) {
                const float p0 = (sp[0] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[0] - mn0) : ptx_exp(sp[0] - mn0));
                const float p1 = (sp[1] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[1] - mn0) : ptx_exp(sp[1] - mn0));
                const float p2 = (sp[2] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[2] - mn1) : ptx_exp(sp[2] - mn1));
                const float p3 = (sp[3] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[3] - mn1) : ptx_exp(sp[3] - mn1));
                sP[gid][dw_n * 4 + tid4]     = q4_pack_f16x2(p0, p1);
                sP[gid + 8][dw_n * 4 + tid4] = q4_pack_f16x2(p2, p3);

                float rsum0 = p0 + p1;
                float rsum1 = p2 + p3;
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                if (tid4 == 0) {
                    s_wsum[dw_n][gid] = rsum0;
                    s_wsum[dw_n][gid + 8] = rsum1;
                }
            }
            l0 *= eo0;
            l1 *= eo1;
            m0 = mn0;
            m1 = mn1;
        }

        if (tile + 1 < n_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        __syncthreads();

        l0 += s_wsum[0][gid] + s_wsum[1][gid];
        l1 += s_wsum[0][gid + 8] + s_wsum[1][gid + 8];
        if (tile + 2 < n_tiles) {
            prep_tile_meta(st, tile + 2);
        }

        if (kv_int8 == 1) {
            uint2 vw_raw[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                const int q16_swz = (lane >> 1) ^ (j & 7);
                vw_raw[s] = reinterpret_cast<const uint2*>(&skv.i8.sV_raw[j][q16_swz])[lane & 1];
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                const uint32_t vs_h2 = static_cast<uint32_t>(
                    static_cast<uint16_t>(s_vs_u32[st][j] >> sc_shift)) * 0x00010001u;
                uint32_t h0, h1, h2, h3;
                q4_s8x4_to_f16x2x2(vw_raw[s].x, h0, h1);
                q4_s8x4_to_f16x2x2(vw_raw[s].y, h2, h3);
                skv.i8.sV_f16[j][lane ^ (j & 7)] = make_uint4(
                    q4_mul_f16x2(h0, vs_h2),
                    q4_mul_f16x2(h1, vs_h2),
                    q4_mul_f16x2(h2, vs_h2),
                    q4_mul_f16x2(h3, vs_h2));
            }
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_v_async(nxt);
            }
        } else if (kv_int8 == 2) {
            uint32_t vw_raw[4];
            uint32_t vs_h2[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                vw_raw[s] = reinterpret_cast<const uint32_t*>(&skv.fp4.sV_raw[j][0])[lane];
                const uint16_t sh = reinterpret_cast<const uint16_t*>(&skv.fp4.sV_sc[j])[lane >> 2];
                vs_h2[s] = static_cast<uint32_t>(sh) * 0x00010001u;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 4 + warp;
                skv.fp4.sKV_f16[j][lane ^ (j & 7)] = q4_e2m1x8_to_f16x8_scaled(vw_raw[s], vs_h2[s]);
            }
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_v_async(nxt);
            }
        }

        {
            const uint4 (*sV_f16)[32] = kv_int8 ? skv.i8.sV_f16 : skv.fp16.sV;
            const uint32_t pr0 = sP[gid][tid4];
            const uint32_t pr1 = sP[gid + 8][tid4];
            const uint32_t pr2 = sP[gid][tid4 + 4];
            const uint32_t pr3 = sP[gid + 8][tid4 + 4];
            const int j_v = lane & 15;
            #pragma unroll
            for (int id_pair = 0; id_pair < 4; ++id_pair) {
                const int id0 = id_pair * 2;
                const int id1 = id0 + 1;
                const int c32_v = dw * 8 + id0 + (lane >> 4);
                uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
                q4_ldmatrix_x4_trans_b16(vb0_0, vb0_1, vb1_0, vb1_1, &sV_f16[j_v][c32_v ^ (j_v & 7)]);
                q4_mma_m16n8k16_f16(
                    o_acc[id0][0], o_acc[id0][1], o_acc[id0][2], o_acc[id0][3],
                    pr0, pr1, pr2, pr3, vb0_0, vb0_1);
                q4_mma_m16n8k16_f16(
                    o_acc[id1][0], o_acc[id1][1], o_acc[id1][2], o_acc[id1][3],
                    pr0, pr1, pr2, pr3, vb1_0, vb1_1);
                asm volatile("" ::: "memory");
            }
        }

        if (!kv_int8) {
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_v_async(nxt);
            }
        }
    }
    q4_pdl_trigger();

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    const float lim = (out_qfmt == 3) ? 448.0f : 127.0f;
    const float inv_lim = (out_qfmt == 3) ? (1.0f / 448.0f) : (1.0f / 127.0f);

    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int id_loc = 0; id_loc < 8; ++id_loc) {
        const int d0 = (dw * 8 + id_loc) * 8 + tid4 * 2;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float2 g0 = *reinterpret_cast<const float2*>(q_gate + off0);
            o_acc[id_loc][0] = (o_acc[id_loc][0] * inv_l0) * g0.x;
            o_acc[id_loc][1] = (o_acc[id_loc][1] * inv_l0) * g0.y;
            am0 = fmaxf(am0, fmaxf(fabsf(o_acc[id_loc][0]), fabsf(o_acc[id_loc][1])));
            if (out) *reinterpret_cast<float2*>(out + off0) = make_float2(o_acc[id_loc][0], o_acc[id_loc][1]);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off0) = q4_pack_bf16x2(o_acc[id_loc][0], o_acc[id_loc][1]);
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float2 g1 = *reinterpret_cast<const float2*>(q_gate + off1);
            o_acc[id_loc][2] = (o_acc[id_loc][2] * inv_l1) * g1.x;
            o_acc[id_loc][3] = (o_acc[id_loc][3] * inv_l1) * g1.y;
            am1 = fmaxf(am1, fmaxf(fabsf(o_acc[id_loc][2]), fabsf(o_acc[id_loc][3])));
            if (out) *reinterpret_cast<float2*>(out + off1) = make_float2(o_acc[id_loc][2], o_acc[id_loc][3]);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off1) = q4_pack_bf16x2(o_acc[id_loc][2], o_acc[id_loc][3]);
        }
    }

    if (out_q8 != nullptr && out_qfmt >= 0) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        __syncthreads();
        if (tid4 == 0) {
            skv.s_am[dw][gid] = make_float2(am0, am1);
        }
        __syncthreads();

        const int half128 = dw >> 1;
        const int sub64 = dw & 1;
        const float2 p0 = skv.s_am[half128 * 2 + 0][gid];
        const float2 p1 = skv.s_am[half128 * 2 + 1][gid];
        am0 = fmaxf(p0.x, p1.x);
        am1 = fmaxf(p0.y, p1.y);

        const int cb = hq * 2 + half128;
        const float sc0 = (am0 > 1e-12f) ? (am0 * inv_lim) : 1.0f;
        const float inv0 = (am0 > 1e-12f) ? (lim * ptx_rcp_nr(am0)) : 0.0f;
        const float sc1 = (am1 > 1e-12f) ? (am1 * inv_lim) : 1.0f;
        const float inv1 = (am1 > 1e-12f) ? (lim * ptx_rcp_nr(am1)) : 0.0f;
        if (sub64 == 0 && tid4 == 0) {
            if (qt0 < B) out_sc[static_cast<size_t>(qt0) * 32u + cb] = sc0;
            if (qt1 < B) out_sc[static_cast<size_t>(qt1) * 32u + cb] = sc1;
        }
        #pragma unroll
        for (int id_loc = 0; id_loc < 8; ++id_loc) {
            const float n0_2 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][0], 1);
            const float n0_3 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][1], 1);
            const float n1_2 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][2], 1);
            const float n1_3 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][3], 1);
            if ((tid4 & 1) == 0) {
                const int w_off = sub64 * 16 + id_loc * 2 + (tid4 >> 1);
                if (qt0 < B) {
                    uint32_t pk;
                    if (out_qfmt == 3) {
                        pk = q4_pack_e4m3x4(o_acc[id_loc][0] * inv0, o_acc[id_loc][1] * inv0, n0_2 * inv0, n0_3 * inv0);
                    } else {
                        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][0] * inv0)));
                        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][1] * inv0)));
                        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n0_2 * inv0)));
                        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n0_3 * inv0)));
                        pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                    out_q8[static_cast<size_t>(qt0) * 1024u + cb * 32 + w_off] = pk;
                }
                if (qt1 < B) {
                    uint32_t pk;
                    if (out_qfmt == 3) {
                        pk = q4_pack_e4m3x4(o_acc[id_loc][2] * inv1, o_acc[id_loc][3] * inv1, n1_2 * inv1, n1_3 * inv1);
                    } else {
                        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][2] * inv1)));
                        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][3] * inv1)));
                        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n1_2 * inv1)));
                        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n1_3 * inv1)));
                        pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                    out_q8[static_cast<size_t>(qt1) * 1024u + cb * 32 + w_off] = pk;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// P530-4a. `BM_Q = 8` (`8` Queries/CTA, `KV_TILE = 16`) 1-Stage-Ahead `cp.async.cg`
// KV-Prefetched Sparse/Dense FlashAttention + Fused `Block-128 INT8` Epilogue (`#530` Pillar 4)!
// - `4` warps independently own `2` queries x `8` GQA heads (`m16`) x full `D = 256`:
//   * `4x` less KV GDDR7/L2 traffic than `2q` (`8` queries share every `K` & `V` tile in SMEM)!
//   * `0` cross-warp Softmax SMEM reductions (`m, l, P` stay 100% in warp registers -> `0` mid-tile warp-sync barriers)!
//   * `cp.async.cg` overlaps `V[tile]` behind `Q*K^T + Softmax` and `K[tile+1]` behind `P*V` for BOTH `FP16` AND `INT8` KV!
// Grid: `(2, ceil(B / 8))`, Block: `128`.
// ----------------------------------------------------------------------------
// P530-4a. `BM_Q = 8, Block = 256` (`2 CTAs/SM = 16 warps/SM`, `2.0x` occupancy!)
// `D_HALF = 128` Split-D Sparse FlashAttention + 64-Thread `bar.sync` + `0-ULP` Rescale Skip + PDL!
// - Eliminates `sQ_hi` (`-12 KiB` SMEM, `0` Q-slice SMEM loads!), halves `o_acc` (`128 -> 64` regs/thread -> `<= 128` regs = `2 CTAs/SM`),
//   preserves `BM_Q = 8` zero extra union bloat, overlaps inter-CTA barriers across `2 CTAs/SM`, and skips `97%` of `o_acc` rescaling (`0-ULP`)!
// - Static SMEM: `43,500 B` (`42.48 KiB <= 48 KiB`, `2 CTAs/SM` in `100 KiB` carveout).
// Grid: `(2, ceil(B / 8))`, Block: `256`.
// ----------------------------------------------------------------------------
// P530-4a. `BM_Q = 4, KV_TILE = 32, Block = 256` (`2 CTAs/SM = 16 warps/SM` in `100 KiB` carveout!)
// 1-Stage-Ahead `cp.async.cg` Double-Buffered (`sKV[2][32][32]`) + Hardware `ldmatrix.x4.trans` (`0` SIMT V-transpose!)
// + 2-Level `O(log 512)` 4-Way Parallel-Merged Sparse FlashAttention + Per-Pair `bar.sync` MMA Fast-Skip + PDL!
// - `4` adjacent queries (`512 % 4 == 0` -> `100% 0-ULP` chunk-width invariant!) share every `32`-token `K` & `V` tile (`-40%` L2 KV traffic vs `2q`).
// - `cp.async.cg` (`0` GPRs!) prefetches `V[tile]` into `sKV[1]` behind `Q*K^T + Softmax` and `K[tile+1]` into `sKV[0]` behind `P*V`,
//   using `q4_ldmatrix_x4_b16` (`K`) and `q4_ldmatrix_x4_trans_b16` (`V`, `0` SIMT V-transpose, `0` bank conflicts!).
// - Static SMEM: `45,468 B` (`44.40 KiB <= 48 KiB` -> `2 CTAs/SM = 16 warps/SM`, `STACK: 0`).
// Grid: `(2, ceil(B / 4))`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_flash_attn_2q_pdl(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ out_q8,            // Optional [B, 1024] (`int8x4` / `e4m3x4`)
    float* __restrict__ out_sc,               // Optional [B, 32]
    int out_qfmt,                             // -1 = off, 0 = i8, 3 = fp8
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) {
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    kv_int8 &= 0xFF;
    q4_pdl_wait();
    const int hkv = static_cast<int>(blockIdx.x);
    // Issue #757 Lever 13: Reverse causal CTA order (`heavy 2048-tok CTAs first`) eliminates
    // the triangular causal wave tail on 110-SM GPUs (`100% 0-ULP`!).
    const int qt_base = (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) * 4;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int qp = warp >> 2;                      // 0..1 (`2` query pairs of `2` queries = `BM_Q = 4`)
    const int dw = warp & 3;                       // 0..3
    const int gid = lane >> 2;                     // 0..7 (`8` GQA heads!)
    const int tid4 = lane & 3;                     // 0..3

    __shared__ alignas(16) union {
        uint4 sKV[2][32][32];                      // 32,768 B (`FP16`: `[0]`=K, `[1]`=V; `INT8`: `[0]`=FP16 MMA, `[1][j][0..15]`=K_raw, `[1][j][16..31]`=V_raw)
        struct {
            int32_t a[4][516];                     //  8,256 B
            short lb_a_in_b[2][516];               //  2,064 B
            short lb_b_in_a[2][516];               //  2,064 B
            short pref[2][516];                    //  2,064 B
            uint32_t u_pair[2][1032];              //  8,256 B
            short lb01_in_23[1032];                //  2,064 B
            short lb23_in_01[1032];                //  2,064 B
            short pref23[1032];                    //  2,064 B (`28,896 B <= 32,768 B`!)
        } init;
        float2 s_am[2][4][8];                      //    512 B
    } skv;
    __shared__ uint4 sQ_tail[2][2][32];            //  2,048 B (`ks = 14, 15` Q-slices -> `-8` regs/thread, `REG <= 122, STACK: 0`!)
    __shared__ uint32_t s_ublk[2064];              //  8,256 B (`<= 2,052` deduplicated sorted 4-token blocks!)
    __shared__ uint32_t sP[2][16][18];             //  2,304 B
    __shared__ float s_wmax[2][4][16];             //    512 B
    __shared__ float s_wsum[2][4][16];             //    512 B
    __shared__ int s_kv_tok[2][32];                //    256 B
    __shared__ uint32_t s_kv_msk[2][32];           //    256 B
    __shared__ uint32_t s_ks_u32[2][32];           //    256 B (async `cp.async.ca` packed `[hkv0, hkv1]` FP16 K-scales!)
    __shared__ uint32_t s_vs_u32[2][32];           //    256 B (async `cp.async.ca` packed `[hkv0, hkv1]` FP16 V-scales!)
    __shared__ int s_pair_active[2][2];            //     16 B
    __shared__ int s_nq[4];                        //     16 B
    __shared__ int s_any_sparse;                   //      4 B
    __shared__ int s_wcnt[2][4];                   //     32 B
    __shared__ int s_wcnt8[8];                     //     32 B
    __shared__ int s_len_pair[2];                  //      8 B
    __shared__ int s_u_cnt;                        //      4 B -> Total = `47,536 B` (`46.42 KiB <= 48 KiB`, `2 CTAs/SM = 16 warps/SM`!)

    if (tid < 4) {
        const int qt = qt_base + tid;
        const int nq = (qt < B) ? (start_pos + qt + 1) : 0;
        s_nq[tid] = nq;
    }
    if (tid == 0) {
        int sp_flag = 0;
        if (sel_blocks_batch != nullptr) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int qt = qt_base + q;
                const int nq = (qt < B) ? (start_pos + qt + 1) : 0;
                if ((nq >> 2) > 512) sp_flag = 1;
            }
        }
        s_any_sparse = sp_flag;
    }
    __syncthreads();

    const bool use_sparse = (s_any_sparse != 0);
    if (use_sparse) {
        const int ltid = tid & 127;
        const int qA = qp * 2;
        const int qB = qA + 1;
        const int nqA = s_nq[qA];
        const int nqB = s_nq[qB];
        const int nbA = nqA >> 2, mnA = (nbA > 512) ? 512 : nbA;
        const int nbB = nqB >> 2, mnB = (nbB > 512) ? 512 : nbB;
        const int lenA = (nqA > 0) ? (mnA + (((nqA & 3) != 0) ? 1 : 0)) : 0;
        const int lenB = (nqB > 0) ? (mnB + (((nqB & 3) != 0) ? 1 : 0)) : 0;
        const int32_t* sbA = sel_blocks_batch + static_cast<size_t>(qt_base + qA) * 512u;
        const int32_t* sbB = sel_blocks_batch + static_cast<size_t>(qt_base + qB) * 512u;

        for (int i = ltid; i < lenA; i += 128) {
            skv.init.a[qA][i] = (i == mnA) ? nbA : ((nbA > 512) ? sbA[i] : i);
        }
        for (int j = ltid; j < lenB; j += 128) {
            skv.init.a[qB][j] = (j == mnB) ? nbB : ((nbB > 512) ? sbB[j] : j);
        }
        __syncthreads();

        for (int i = ltid; i < lenA; i += 128) {
            const int v = skv.init.a[qA][i];
            int lo = 0, hi = lenB;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[qB][mid] < v) lo = mid + 1;
                else hi = mid;
            }
            const bool inB = (lo < lenB && skv.init.a[qB][lo] == v);
            skv.init.lb_a_in_b[qp][i] = static_cast<short>(lo | (inB ? 0x4000 : 0));
        }
        for (int j = ltid; j < lenB; j += 128) {
            const int w = skv.init.a[qB][j];
            int lo = 0, hi = lenA;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (skv.init.a[qA][mid] < w) lo = mid + 1;
                else hi = mid;
            }
            const bool inA = (lo < lenA && skv.init.a[qA][lo] == w);
            skv.init.lb_b_in_a[qp][j] = inA ? static_cast<short>(-1) : static_cast<short>(lo);
        }
        __syncthreads();

        int run_u = 0;
        for (int base = 0; base < 640; base += 128) {
            const int j = base + ltid;
            const bool uniq = (j < lenB) && (skv.init.lb_b_in_a[qp][j] >= 0);
            const uint32_t m_w = __ballot_sync(0xFFFFFFFFu, uniq);
            if (lane == 0) s_wcnt[qp][dw] = __popc(m_w);
            __syncthreads();
            const int w_before = ((dw > 0) ? s_wcnt[qp][0] : 0)
                               + ((dw > 1) ? s_wcnt[qp][1] : 0)
                               + ((dw > 2) ? s_wcnt[qp][2] : 0);
            const int tot_blk = s_wcnt[qp][0] + s_wcnt[qp][1] + s_wcnt[qp][2] + s_wcnt[qp][3];
            if (j < lenB) {
                skv.init.pref[qp][j] = static_cast<short>(
                    run_u + w_before + __popc(m_w & ((1u << lane) - 1u)));
            }
            run_u += tot_blk;
            __syncthreads();
        }
        if (ltid == 0) {
            skv.init.pref[qp][lenB] = static_cast<short>(run_u);
            s_len_pair[qp] = lenA + run_u;
        }
        __syncthreads();

        const uint32_t m_bitA = 1u << (qp * 2);
        const uint32_t m_bitB = 2u << (qp * 2);
        for (int i = ltid; i < lenA; i += 128) {
            const int raw = skv.init.lb_a_in_b[qp][i];
            const int j = raw & 0x3FFF;
            const uint32_t msk = (raw & 0x4000) ? (m_bitA | m_bitB) : m_bitA;
            skv.init.u_pair[qp][i + skv.init.pref[qp][j]] =
                (static_cast<uint32_t>(skv.init.a[qA][i]) << 4) | msk;
        }
        for (int j = ltid; j < lenB; j += 128) {
            const int i_lb = skv.init.lb_b_in_a[qp][j];
            if (i_lb >= 0) {
                skv.init.u_pair[qp][i_lb + skv.init.pref[qp][j]] =
                    (static_cast<uint32_t>(skv.init.a[qB][j]) << 4) | m_bitB;
            }
        }
        __syncthreads();

        // Level-2 merge: `u_pair[0] [0..L0)` + `u_pair[1] [0..L1)` -> `s_ublk [0..s_u_cnt)`
        const int L0 = s_len_pair[0];
        const int L1 = s_len_pair[1];
        for (int i = tid; i < L0; i += 256) {
            const uint32_t blk = skv.init.u_pair[0][i] >> 4;
            int lo = 0, hi = L1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((skv.init.u_pair[1][mid] >> 4) < blk) lo = mid + 1;
                else hi = mid;
            }
            const int match_m23 = (lo < L1 && (skv.init.u_pair[1][lo] >> 4) == blk)
                ? static_cast<int>((skv.init.u_pair[1][lo] >> 2) & 3u)
                : 0;
            skv.init.lb01_in_23[i] = static_cast<short>(lo | (match_m23 << 12));
        }
        for (int j = tid; j < L1; j += 256) {
            const uint32_t blk = skv.init.u_pair[1][j] >> 4;
            int lo = 0, hi = L0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((skv.init.u_pair[0][mid] >> 4) < blk) lo = mid + 1;
                else hi = mid;
            }
            const bool in0 = (lo < L0 && (skv.init.u_pair[0][lo] >> 4) == blk);
            skv.init.lb23_in_01[j] = in0 ? static_cast<short>(-1) : static_cast<short>(lo);
        }
        __syncthreads();

        int run_u23 = 0;
        for (int base = 0; base < L1; base += 256) {
            const int j = base + tid;
            const bool uniq = (j < L1) && (skv.init.lb23_in_01[j] >= 0);
            const uint32_t m_w = __ballot_sync(0xFFFFFFFFu, uniq);
            if (lane == 0) s_wcnt8[warp] = __popc(m_w);
            __syncthreads();
            int w_before = 0, tot_blk = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_before += s_wcnt8[w];
                tot_blk += s_wcnt8[w];
            }
            if (j < L1) {
                skv.init.pref23[j] = static_cast<short>(
                    run_u23 + w_before + __popc(m_w & ((1u << lane) - 1u)));
            }
            run_u23 += tot_blk;
            __syncthreads();
        }
        if (tid == 0) {
            skv.init.pref23[L1] = static_cast<short>(run_u23);
            s_u_cnt = L0 + run_u23;
        }
        __syncthreads();

        for (int i = tid; i < L0; i += 256) {
            const int raw = skv.init.lb01_in_23[i];
            const int j = raw & 0xFFF;
            const uint32_t m23 = static_cast<uint32_t>((raw >> 12) & 3) << 2;
            s_ublk[i + skv.init.pref23[j]] = skv.init.u_pair[0][i] | m23;
        }
        for (int j = tid; j < L1; j += 256) {
            const int i_lb = skv.init.lb23_in_01[j];
            if (i_lb >= 0) {
                s_ublk[i_lb + skv.init.pref23[j]] = skv.init.u_pair[1][j];
            }
        }
        __syncthreads();
    }

    uint32_t q_reg[14][4];
    {
        const int hq_init = hkv * 8 + gid;
        const int qt0_init = qt_base + qp * 2;
        const int qt1_init = qt0_init + 1;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int d_lo = ks * 16 + tid4 * 2;
            const int d_hi = d_lo + 8;
            uint32_t qr0 = 0u, qr1 = 0u, qr2 = 0u, qr3 = 0u;
            if (qt0_init < B) {
                const float* qp0 = q_in + static_cast<size_t>(qt0_init) * 4096u + hq_init * 256;
                const float2 f0 = *reinterpret_cast<const float2*>(qp0 + d_lo);
                const float2 f2 = *reinterpret_cast<const float2*>(qp0 + d_hi);
                qr0 = q4_pack_f16x2(f0.x * 0.0625f, f0.y * 0.0625f);
                qr2 = q4_pack_f16x2(f2.x * 0.0625f, f2.y * 0.0625f);
            }
            if (qt1_init < B) {
                const float* qp1 = q_in + static_cast<size_t>(qt1_init) * 4096u + hq_init * 256;
                const float2 f1 = *reinterpret_cast<const float2*>(qp1 + d_lo);
                const float2 f3 = *reinterpret_cast<const float2*>(qp1 + d_hi);
                qr1 = q4_pack_f16x2(f1.x * 0.0625f, f1.y * 0.0625f);
                qr3 = q4_pack_f16x2(f3.x * 0.0625f, f3.y * 0.0625f);
            }
            if (ks < 14) {
                q_reg[ks][0] = qr0;
                q_reg[ks][1] = qr1;
                q_reg[ks][2] = qr2;
                q_reg[ks][3] = qr3;
            } else if (dw == 0) {
                sQ_tail[qp][ks - 14][lane] = make_uint4(qr0, qr1, qr2, qr3);
            }
        }
    }

    float o_acc[8][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int max_seq = max(max(s_nq[0], s_nq[1]), max(s_nq[2], s_nq[3]));
    const int n_tiles = use_sparse ? ((s_u_cnt + 7) >> 3) : ((max_seq + 31) >> 5);
    __syncthreads();

    const int sc_shift = hkv * 16;

    // Pure-SMEM metadata prep (`0` synchronous global loads -> `< 15` cycles, no L2/DRAM stall!).
    auto prep_tile_meta = [&](int st, int tl) __attribute__((always_inline)) {
        if (tid < 32) {
            const int j = tid;
            uint32_t msk = 0u;
            int t = 0;
            if (!use_sparse) {
                t = tl * 32 + j;
                msk = ((t < s_nq[0]) ? 1u : 0u)
                    | ((t < s_nq[1]) ? 2u : 0u)
                    | ((t < s_nq[2]) ? 4u : 0u)
                    | ((t < s_nq[3]) ? 8u : 0u);
            } else {
                const int ui = tl * 8 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = s_ublk[ui];
                    t = static_cast<int>(pk >> 4) * 4 + (j & 3);
                    const uint32_t bm4 = pk & 0xFu;
                    msk = (((bm4 & 1u) != 0u && t < s_nq[0]) ? 1u : 0u)
                        | (((bm4 & 2u) != 0u && t < s_nq[1]) ? 2u : 0u)
                        | (((bm4 & 4u) != 0u && t < s_nq[2]) ? 4u : 0u)
                        | (((bm4 & 8u) != 0u && t < s_nq[3]) ? 8u : 0u);
                }
            }
            s_kv_tok[st][j] = t;
            s_kv_msk[st][j] = msk;
            const uint32_t b_p0 = __ballot_sync(0xFFFFFFFFu, (msk & 3u) != 0u);
            const uint32_t b_p1 = __ballot_sync(0xFFFFFFFFu, (msk & 12u) != 0u);
            if (j == 0) {
                s_pair_active[st][0] = (b_p0 != 0u) ? 1 : 0;
                s_pair_active[st][1] = (b_p1 != 0u) ? 1 : 0;
            }
        }
    };

    auto issue_k_async = [&](int meta_st) __attribute__((always_inline)) {
        if (kv_int8 == 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.sKV[0][j][lane ^ (j & 7)],
                    reinterpret_cast<const uint4*>(k_cache) + hs * 32u + lane,
                    ok);
            }
        } else if (kv_int8 == 1) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256;
                const int j = idx >> 4;
                const int q16 = idx & 15;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.sKV[1][j][q16 ^ (j & 7)],
                    reinterpret_cast<const uint4*>(k_cache) + hs * 16u + q16,
                    ok);
            }
            if (tid < 32) {
                const bool ok = (s_kv_msk[meta_st][tid] != 0u);
                const size_t t = ok ? static_cast<size_t>(s_kv_tok[meta_st][tid]) : 0u;
                q4_mxf4::cp_async4_ca_pred(
                    &s_ks_u32[meta_st][tid],
                    reinterpret_cast<const uint32_t*>(k_scales) + t,
                    ok);
            }
        } else {
            const int j = tid >> 3;
            const int q8 = tid & 7;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.sKV[1][j][q8],
                reinterpret_cast<const uint4*>(k_cache) + hs * 8u + q8,
                ok);
            if (tid < 32) {
                const bool ok_s = (s_kv_msk[meta_st][tid] != 0u);
                const size_t hs_s = ok_s ? (static_cast<size_t>(s_kv_tok[meta_st][tid]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.sKV[1][tid][8],
                    reinterpret_cast<const uint4*>(k_scales) + hs_s,
                    ok_s);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    auto issue_v_async = [&](int meta_st) __attribute__((always_inline)) {
        if (kv_int8 == 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.sKV[1][j][lane ^ (j & 7)],
                    reinterpret_cast<const uint4*>(v_cache) + hs * 32u + lane,
                    ok);
            }
        } else if (kv_int8 == 1) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256;
                const int j = idx >> 4;
                const int q16 = idx & 15;
                const bool ok = (s_kv_msk[meta_st][j] != 0u);
                const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.sKV[1][j][16 + (q16 ^ (j & 7))],
                    reinterpret_cast<const uint4*>(v_cache) + hs * 16u + q16,
                    ok);
            }
            if (tid < 32) {
                const bool ok = (s_kv_msk[meta_st][tid] != 0u);
                const size_t t = ok ? static_cast<size_t>(s_kv_tok[meta_st][tid]) : 0u;
                q4_mxf4::cp_async4_ca_pred(
                    &s_vs_u32[meta_st][tid],
                    reinterpret_cast<const uint32_t*>(v_scales) + t,
                    ok);
            }
        } else {
            const int j = tid >> 3;
            const int q8 = tid & 7;
            const bool ok = (s_kv_msk[meta_st][j] != 0u);
            const size_t hs = ok ? (static_cast<size_t>(s_kv_tok[meta_st][j]) * kQ4QsaNKV + hkv) : 0u;
            q4_mxf4::cp_async16_cg_pred(
                &skv.sKV[1][j][16 + q8],
                reinterpret_cast<const uint4*>(v_cache) + hs * 8u + q8,
                ok);
            if (tid < 32) {
                const bool ok_s = (s_kv_msk[meta_st][tid] != 0u);
                const size_t hs_s = ok_s ? (static_cast<size_t>(s_kv_tok[meta_st][tid]) * kQ4QsaNKV + hkv) : 0u;
                q4_mxf4::cp_async16_cg_pred(
                    &skv.sKV[1][tid][24],
                    reinterpret_cast<const uint4*>(v_scales) + hs_s,
                    ok_s);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (n_tiles > 0) {
        prep_tile_meta(0, 0);
        if (n_tiles > 1) {
            prep_tile_meta(1, 1);
        }
        __syncthreads();
        issue_k_async(0);
        issue_v_async(0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int st = tile & 1;
        const int nxt = st ^ 1;
        // Entry invariant: `2` groups `[K[tile], V[tile]]` in flight (`wait_group 1` completes `K[tile]` while `V[tile]` keeps flying!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        __syncthreads();

        const bool active_qp = (s_pair_active[st][qp] != 0);

        if (kv_int8 == 1) {
            uint2 kw_raw[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                const int q16_swz = (lane >> 1) ^ (j & 7);
                kw_raw[s] = reinterpret_cast<const uint2*>(&skv.sKV[1][j][q16_swz])[lane & 1];
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                uint4 ku4;
                q4_s8x4_to_f16x2x2(kw_raw[s].x, ku4.x, ku4.y);
                q4_s8x4_to_f16x2x2(kw_raw[s].y, ku4.z, ku4.w);
                skv.sKV[0][j][lane ^ (j & 7)] = ku4;
            }
            __syncthreads();
            // `sK_raw` (`&skv.sKV[1][j][0..15]`) is now free: prefetch `K_raw[tile + 1]` + `ks[tile + 1]` across the ENTIRE `Q*K^T + Softmax + V-unpack + P*V` tile!
            if (tile + 1 < n_tiles) {
                issue_k_async(nxt);
            }
        } else if (kv_int8 == 2) {
            uint32_t kw_raw[4];
            uint32_t ks_h2[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                kw_raw[s] = reinterpret_cast<const uint32_t*>(&skv.sKV[1][j][0])[lane];
                const uint16_t sh = reinterpret_cast<const uint16_t*>(&skv.sKV[1][j][8])[lane >> 2];
                ks_h2[s] = static_cast<uint32_t>(sh) * 0x00010001u;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                skv.sKV[0][j][lane ^ (j & 7)] = q4_e2m1x8_to_f16x8_scaled(kw_raw[s], ks_h2[s]);
            }
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_k_async(nxt);
            }
        }

        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_qp) {
            const int j_k = dw * 8 + (lane & 7);
            #pragma unroll
            for (int ks_pair = 0; ks_pair < 7; ++ks_pair) {
                const int ks0 = ks_pair * 2;
                const int ks1 = ks0 + 1;
                const int c32_k = ks_pair * 4 + (lane >> 3);
                uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                q4_ldmatrix_x4_b16(
                    kb0_0, kb0_1, kb1_0, kb1_1,
                    &skv.sKV[0][j_k][c32_k ^ (j_k & 7)]);
                q4_mma_m16n8k16_f16(
                    sp[0], sp[1], sp[2], sp[3],
                    q_reg[ks0][0], q_reg[ks0][1], q_reg[ks0][2], q_reg[ks0][3],
                    kb0_0, kb0_1);
                q4_mma_m16n8k16_f16(
                    sp[0], sp[1], sp[2], sp[3],
                    q_reg[ks1][0], q_reg[ks1][1], q_reg[ks1][2], q_reg[ks1][3],
                    kb1_0, kb1_1);
                asm volatile("" ::: "memory");
            }
            {
                const int c32_k = 28 + (lane >> 3);
                uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                q4_ldmatrix_x4_b16(
                    kb0_0, kb0_1, kb1_0, kb1_1,
                    &skv.sKV[0][j_k][c32_k ^ (j_k & 7)]);
                const uint4 qt14 = sQ_tail[qp][0][lane];
                q4_mma_m16n8k16_f16(
                    sp[0], sp[1], sp[2], sp[3],
                    qt14.x, qt14.y, qt14.z, qt14.w,
                    kb0_0, kb0_1);
                const uint4 qt15 = sQ_tail[qp][1][lane];
                q4_mma_m16n8k16_f16(
                    sp[0], sp[1], sp[2], sp[3],
                    qt15.x, qt15.y, qt15.z, qt15.w,
                    kb1_0, kb1_1);
            }
            if (kv_int8 == 1) {
                const int c0 = dw * 8 + tid4 * 2;
                const float ks_c0 = f16_to_f32(static_cast<uint16_t>(s_ks_u32[st][c0 + 0] >> sc_shift));
                const float ks_c1 = f16_to_f32(static_cast<uint16_t>(s_ks_u32[st][c0 + 1] >> sc_shift));
                sp[0] *= ks_c0;
                sp[1] *= ks_c1;
                sp[2] *= ks_c0;
                sp[3] *= ks_c1;
            }
            const int m_shift = qp * 2;
            const uint32_t m_c0 = (s_kv_msk[st][dw * 8 + tid4 * 2 + 0] >> m_shift) & 3u;
            const uint32_t m_c1 = (s_kv_msk[st][dw * 8 + tid4 * 2 + 1] >> m_shift) & 3u;
            const float s_mul = int_base2_max ? kQ4Log2E : 1.0f;
            sp[0] = ((m_c0 & 1u) != 0u) ? (sp[0] * s_mul) : -1e30f;
            sp[1] = ((m_c1 & 1u) != 0u) ? (sp[1] * s_mul) : -1e30f;
            sp[2] = ((m_c0 & 2u) != 0u) ? (sp[2] * s_mul) : -1e30f;
            sp[3] = ((m_c1 & 2u) != 0u) ? (sp[3] * s_mul) : -1e30f;

            float rm0 = fmaxf(sp[0], sp[1]);
            float rm1 = fmaxf(sp[2], sp[3]);
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (tid4 == 0) {
                s_wmax[qp][dw][gid] = rm0;
                s_wmax[qp][dw][gid + 8] = rm1;
            }
        }

        if (!kv_int8) {
            // In `FP16` KV, `sKV[0]` (`K[tile]`) is now dead across all warps: sync `s_wmax` + prefetch `K[tile + 1]` BEFORE Softmax!
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_k_async(nxt);
            }
            if (tile + 2 < n_tiles) {
                prep_tile_meta(st, tile + 2);
            }
        } else if (active_qp) {
            asm volatile("bar.sync %0, 128;\n" :: "r"(qp + 1) : "memory");
        }

        float mn0 = m0, mn1 = m1;
        float eo0 = 1.0f, eo1 = 1.0f;
        if (active_qp) {
            const float tm0 = fmaxf(fmaxf(s_wmax[qp][0][gid], s_wmax[qp][1][gid]),
                                    fmaxf(s_wmax[qp][2][gid], s_wmax[qp][3][gid]));
            const float tm1 = fmaxf(fmaxf(s_wmax[qp][0][gid + 8], s_wmax[qp][1][gid + 8]),
                                    fmaxf(s_wmax[qp][2][gid + 8], s_wmax[qp][3][gid + 8]));
            mn0 = int_base2_max ? fmaxf(m0, q4_int_base2_ceil(tm0)) : fmaxf(m0, tm0);
            mn1 = int_base2_max ? fmaxf(m1, q4_int_base2_ceil(tm1)) : fmaxf(m1, tm1);
            if (mn0 > m0) {
                eo0 = int_base2_max ? q4_int_base2_rescale(m0, mn0) : ((m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][0] *= eo0;
                    o_acc[id][1] *= eo0;
                }
            }
            if (mn1 > m1) {
                eo1 = int_base2_max ? q4_int_base2_rescale(m1, mn1) : ((m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1));
                #pragma unroll
                for (int id = 0; id < 8; ++id) {
                    o_acc[id][2] *= eo1;
                    o_acc[id][3] *= eo1;
                }
            }

            const float p0 = (sp[0] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[0] - mn0) : ptx_exp(sp[0] - mn0));
            const float p1 = (sp[1] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[1] - mn0) : ptx_exp(sp[1] - mn0));
            const float p2 = (sp[2] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[2] - mn1) : ptx_exp(sp[2] - mn1));
            const float p3 = (sp[3] <= -1e29f) ? 0.0f : (int_base2_max ? ptx_exp2(sp[3] - mn1) : ptx_exp(sp[3] - mn1));
            sP[qp][gid][dw * 4 + tid4]     = q4_pack_f16x2(p0, p1);
            sP[qp][gid + 8][dw * 4 + tid4] = q4_pack_f16x2(p2, p3);

            float rsum0 = p0 + p1;
            float rsum1 = p2 + p3;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            if (tid4 == 0) {
                s_wsum[qp][dw][gid] = rsum0;
                s_wsum[qp][dw][gid + 8] = rsum1;
            }
        }

        // Wait `V[tile]` while `K[tile + 1]` keeps flying in L2 (`wait_group 1`)!
        if (tile + 1 < n_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        __syncthreads();

        if (active_qp) {
            const float bl0 = (s_wsum[qp][0][gid] + s_wsum[qp][1][gid])
                            + (s_wsum[qp][2][gid] + s_wsum[qp][3][gid]);
            const float bl1 = (s_wsum[qp][0][gid + 8] + s_wsum[qp][1][gid + 8])
                            + (s_wsum[qp][2][gid + 8] + s_wsum[qp][3][gid + 8]);
            l0 = fmaf(l0, eo0, bl0);
            l1 = fmaf(l1, eo1, bl1);
            m0 = mn0;
            m1 = mn1;
        }

        if (kv_int8 == 1) {
            if (tile + 2 < n_tiles) {
                prep_tile_meta(st, tile + 2);
            }
            uint2 vw_raw[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                const int q16_swz = (lane >> 1) ^ (j & 7);
                vw_raw[s] = reinterpret_cast<const uint2*>(&skv.sKV[1][j][16 + q16_swz])[lane & 1];
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                const uint32_t vs_h2 = static_cast<uint32_t>(
                    static_cast<uint16_t>(s_vs_u32[st][j] >> sc_shift)) * 0x00010001u;
                uint32_t h0, h1, h2, h3;
                q4_s8x4_to_f16x2x2(vw_raw[s].x, h0, h1);
                q4_s8x4_to_f16x2x2(vw_raw[s].y, h2, h3);
                skv.sKV[0][j][lane ^ (j & 7)] = make_uint4(
                    q4_mul_f16x2(h0, vs_h2),
                    q4_mul_f16x2(h1, vs_h2),
                    q4_mul_f16x2(h2, vs_h2),
                    q4_mul_f16x2(h3, vs_h2));
            }
            __syncthreads();
            // `sV_raw` (`&skv.sKV[1][j][16..31]`) is now free: prefetch `V_raw[tile + 1]` + `vs[tile + 1]` across `P*V + K-unpack + Q*K^T + Softmax`!
            if (tile + 1 < n_tiles) {
                issue_v_async(nxt);
            }
        } else if (kv_int8 == 2) {
            if (tile + 2 < n_tiles) {
                prep_tile_meta(st, tile + 2);
            }
            uint32_t vw_raw[4];
            uint32_t vs_h2[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                vw_raw[s] = reinterpret_cast<const uint32_t*>(&skv.sKV[1][j][16])[lane];
                const uint16_t sh = reinterpret_cast<const uint16_t*>(&skv.sKV[1][j][24])[lane >> 2];
                vs_h2[s] = static_cast<uint32_t>(sh) * 0x00010001u;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = s * 8 + warp;
                skv.sKV[0][j][lane ^ (j & 7)] = q4_e2m1x8_to_f16x8_scaled(vw_raw[s], vs_h2[s]);
            }
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_v_async(nxt);
            }
        }

        if (active_qp) {
            const int v_buf = kv_int8 ? 0 : 1;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kp0 = ks * 8 + tid4;
                const uint32_t pr0 = sP[qp][gid][kp0];
                const uint32_t pr1 = sP[qp][gid + 8][kp0];
                const uint32_t pr2 = sP[qp][gid][kp0 + 4];
                const uint32_t pr3 = sP[qp][gid + 8][kp0 + 4];
                const int j_v = ks * 16 + (lane & 15);
                #pragma unroll
                for (int id_pair = 0; id_pair < 4; ++id_pair) {
                    const int id0 = id_pair * 2;
                    const int id1 = id0 + 1;
                    const int c32_v = dw * 8 + id0 + (lane >> 4);
                    uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
                    q4_ldmatrix_x4_trans_b16(
                        vb0_0, vb0_1, vb1_0, vb1_1,
                        &skv.sKV[v_buf][j_v][c32_v ^ (j_v & 7)]);
                    q4_mma_m16n8k16_f16(
                        o_acc[id0][0], o_acc[id0][1], o_acc[id0][2], o_acc[id0][3],
                        pr0, pr1, pr2, pr3, vb0_0, vb0_1);
                    q4_mma_m16n8k16_f16(
                        o_acc[id1][0], o_acc[id1][1], o_acc[id1][2], o_acc[id1][3],
                        pr0, pr1, pr2, pr3, vb1_0, vb1_1);
                    asm volatile("" ::: "memory");
                }
            }
        }

        if (!kv_int8) {
            __syncthreads();
            if (tile + 1 < n_tiles) {
                issue_v_async(nxt);
            }
        }
    }
    q4_pdl_trigger();

    const int hq = hkv * 8 + gid;
    const int qt0 = qt_base + qp * 2;
    const int qt1 = qt0 + 1;

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    const float lim = (out_qfmt == 3) ? 448.0f : 127.0f;
    const float inv_lim = (out_qfmt == 3) ? (1.0f / 448.0f) : (1.0f / 127.0f);

    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int id_loc = 0; id_loc < 8; ++id_loc) {
        const int d0 = (dw * 8 + id_loc) * 8 + tid4 * 2;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float2 g0 = *reinterpret_cast<const float2*>(q_gate + off0);
            o_acc[id_loc][0] = (o_acc[id_loc][0] * inv_l0) * g0.x;
            o_acc[id_loc][1] = (o_acc[id_loc][1] * inv_l0) * g0.y;
            am0 = fmaxf(am0, fmaxf(fabsf(o_acc[id_loc][0]), fabsf(o_acc[id_loc][1])));
            if (out) *reinterpret_cast<float2*>(out + off0) = make_float2(o_acc[id_loc][0], o_acc[id_loc][1]);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off0) = q4_pack_bf16x2(o_acc[id_loc][0], o_acc[id_loc][1]);
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float2 g1 = *reinterpret_cast<const float2*>(q_gate + off1);
            o_acc[id_loc][2] = (o_acc[id_loc][2] * inv_l1) * g1.x;
            o_acc[id_loc][3] = (o_acc[id_loc][3] * inv_l1) * g1.y;
            am1 = fmaxf(am1, fmaxf(fabsf(o_acc[id_loc][2]), fabsf(o_acc[id_loc][3])));
            if (out) *reinterpret_cast<float2*>(out + off1) = make_float2(o_acc[id_loc][2], o_acc[id_loc][3]);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off1) = q4_pack_bf16x2(o_acc[id_loc][2], o_acc[id_loc][3]);
        }
    }

    if (out_q8 != nullptr && out_qfmt >= 0) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        __syncthreads();
        if (tid4 == 0) {
            skv.s_am[qp][dw][gid] = make_float2(am0, am1);
        }
        __syncthreads();

        const int half128 = dw >> 1;
        const int sub64 = dw & 1;
        const float2 p_even = skv.s_am[qp][half128 * 2 + 0][gid];
        const float2 p_odd  = skv.s_am[qp][half128 * 2 + 1][gid];
        am0 = fmaxf(p_even.x, p_odd.x);
        am1 = fmaxf(p_even.y, p_odd.y);

        const int cb = hq * 2 + half128;
        const float sc0 = (am0 > 1e-12f) ? (am0 * inv_lim) : 1.0f;
        const float inv0 = (am0 > 1e-12f) ? (lim * ptx_rcp_nr(am0)) : 0.0f;
        const float sc1 = (am1 > 1e-12f) ? (am1 * inv_lim) : 1.0f;
        const float inv1 = (am1 > 1e-12f) ? (lim * ptx_rcp_nr(am1)) : 0.0f;
        if (sub64 == 0 && tid4 == 0) {
            if (qt0 < B) out_sc[static_cast<size_t>(qt0) * 32u + cb] = sc0;
            if (qt1 < B) out_sc[static_cast<size_t>(qt1) * 32u + cb] = sc1;
        }
        #pragma unroll
        for (int id_loc = 0; id_loc < 8; ++id_loc) {
            const float n0_2 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][0], 1);
            const float n0_3 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][1], 1);
            const float n1_2 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][2], 1);
            const float n1_3 = __shfl_xor_sync(0xffffffffu, o_acc[id_loc][3], 1);
            if ((tid4 & 1) == 0) {
                const int w_off = sub64 * 16 + id_loc * 2 + (tid4 >> 1);
                if (qt0 < B) {
                    uint32_t pk;
                    if (out_qfmt == 3) {
                        pk = q4_pack_e4m3x4(o_acc[id_loc][0] * inv0, o_acc[id_loc][1] * inv0, n0_2 * inv0, n0_3 * inv0);
                    } else {
                        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][0] * inv0)));
                        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][1] * inv0)));
                        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n0_2 * inv0)));
                        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n0_3 * inv0)));
                        pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                    out_q8[static_cast<size_t>(qt0) * 1024u + cb * 32 + w_off] = pk;
                }
                if (qt1 < B) {
                    uint32_t pk;
                    if (out_qfmt == 3) {
                        pk = q4_pack_e4m3x4(o_acc[id_loc][2] * inv1, o_acc[id_loc][3] * inv1, n1_2 * inv1, n1_3 * inv1);
                    } else {
                        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][2] * inv1)));
                        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o_acc[id_loc][3] * inv1)));
                        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n1_2 * inv1)));
                        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(n1_3 * inv1)));
                        pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                    out_q8[static_cast<size_t>(qt1) * 1024u + cb * 32 + w_off] = pk;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// P530-4b. `2 CTAs/SM` (`24.25 KiB` SMEM inside `64 KiB` carveout, `0` dyn SMEM up to `1M` ctx!)
// `float4`-Vectorized L2-Resident Deterministic Radix Top-512 Selector (`0-ULP` exact!).
// Grid: `(1, B)`, Block: `256`.
// ----------------------------------------------------------------------------
// Issue #748 Track 3: 3-CTA/SM (`16.2 KiB` SMEM) 2-Pass Zero-3rd-Read Top-512 Selector (`0-ULP` exact!).
// - Aliases Pass 1/2 SMEM inside the 16 KiB `u_main` union (`21.7 KiB -> 16.5 KiB` -> `2 -> 3 CTAs/SM`!).
// - Pass-1 simultaneously compacts guaranteed strict winners `(u & msk) > pref` into `p2.gt_idx[<=511]`
//   and split-bin candidates `(u, idx)` into `p2.cand_u/cand_idx[<=1280]`, finishing Pass 2, smallest-index
//   tie-breaking, and ascending 512-index output via 64-elem/warp `__shfl_xor` register bitonic sort
//   with ZERO 3rd-pass global memory reads (with 100% 0-ULP fallback for >1280/>512 pathological ties).
// - Fixes missing `aligned4 &&` guard on Pass-1 `float4` load.
constexpr int kQ4FastCand2PassCap = static_cast<int>(leansonic::verified::kQ4FastCand2PassCap1442); // 5,120 B x 2 + 4,096 B + 2,048 B = 16,384 B
constexpr int kQ4FastRadixCandCap = static_cast<int>(leansonic::verified::kQ4FastRadixCandCap1442); // 12,288 B + 4,096 B = 16,384 B

template <typename T>
__device__ __forceinline__ void q4_cas_t(T& x, T& y, bool asc) {
    const T lo = (x < y) ? x : y;
    const T hi = (x < y) ? y : x;
    x = asc ? lo : hi;
    y = asc ? hi : lo;
}

template <typename T>
__device__ __forceinline__ T q4_shfl_cas_t(T v, int lane, int d, bool dir_asc) {
    const T p = __shfl_xor_sync(0xffffffffu, v, d);
    const bool want_min = (((lane & d) == 0) == dir_asc);
    return want_min ? ((v < p) ? v : p) : ((v > p) ? v : p);
}

template <typename T>
__device__ __forceinline__ void q4_bitonic_merge_64_t(T& a, T& b, int lane, bool asc) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        a = q4_shfl_cas_t<T>(a, lane, d, asc);
        b = q4_shfl_cas_t<T>(b, lane, d, asc);
    }
    q4_cas_t<T>(a, b, asc);
}

template <typename T>
__device__ __forceinline__ void q4_bitonic_sort_64_t(T& a, T& b, int lane, bool asc) {
    q4_cas_t<T>(a, b, (((lane & 1) == 0) == asc));
    {
        const bool d4 = (((lane & 2) == 0) == asc);
        a = q4_shfl_cas_t<T>(a, lane, 1, d4);
        b = q4_shfl_cas_t<T>(b, lane, 1, d4);
        q4_cas_t<T>(a, b, d4);
    }
    {
        const bool d8 = (((lane & 4) == 0) == asc);
        a = q4_shfl_cas_t<T>(a, lane, 2, d8);
        b = q4_shfl_cas_t<T>(b, lane, 2, d8);
        a = q4_shfl_cas_t<T>(a, lane, 1, d8);
        b = q4_shfl_cas_t<T>(b, lane, 1, d8);
        q4_cas_t<T>(a, b, d8);
    }
    {
        const bool d16 = (((lane & 8) == 0) == asc);
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            a = q4_shfl_cas_t<T>(a, lane, d, d16);
            b = q4_shfl_cas_t<T>(b, lane, d, d16);
        }
        q4_cas_t<T>(a, b, d16);
    }
    {
        const bool d32 = (((lane & 16) == 0) == asc);
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            a = q4_shfl_cas_t<T>(a, lane, d, d32);
            b = q4_shfl_cas_t<T>(b, lane, d, d32);
        }
        q4_cas_t<T>(a, b, d32);
    }
    q4_bitonic_merge_64_t<T>(a, b, lane, asc);
}

template <typename T>
__device__ __forceinline__ void q4_bitonic_xwarp_step_t(
    T& a, T& b, int tid, int xor_t, bool want_min, T* s_pp0, T* s_pp1, int& pp) {
    T* buf = (pp == 0) ? s_pp0 : s_pp1;
    buf[tid * 2 + 0] = a;
    buf[tid * 2 + 1] = b;
    __syncthreads();
    const int pt = tid ^ xor_t;
    const T pa = buf[pt * 2 + 0];
    const T pb = buf[pt * 2 + 1];
    a = want_min ? ((a < pa) ? a : pa) : ((a > pa) ? a : pa);
    b = want_min ? ((b < pb) ? b : pb) : ((b > pb) ? b : pb);
    pp ^= 1;
}

template <typename T>
__device__ __forceinline__ void q4_bitonic_merge_512_t(
    T& a, T& b, int tid, T* s_pp0, T* s_pp1, int& pp, bool final_asc) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    q4_bitonic_xwarp_step_t<T>(a, b, tid, 128, (((warp & 4) == 0) == final_asc), s_pp0, s_pp1, pp);
    q4_bitonic_xwarp_step_t<T>(a, b, tid,  64, (((warp & 2) == 0) == final_asc), s_pp0, s_pp1, pp);
    q4_bitonic_xwarp_step_t<T>(a, b, tid,  32, (((warp & 1) == 0) == final_asc), s_pp0, s_pp1, pp);
    q4_bitonic_merge_64_t<T>(a, b, lane, final_asc);
}

template <typename T>
__device__ __forceinline__ void q4_bitonic_sort_512_t(
    T& a, T& b, int tid, T* s_pp0, T* s_pp1, int& pp, bool final_asc) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    q4_bitonic_sort_64_t<T>(a, b, lane, (((warp & 1) == 0) == final_asc));
    {
        const bool d128 = (((warp & 2) == 0) == final_asc);
        q4_bitonic_xwarp_step_t<T>(a, b, tid, 32, (((warp & 1) == 0) == d128), s_pp0, s_pp1, pp);
        q4_bitonic_merge_64_t<T>(a, b, lane, d128);
    }
    {
        const bool d256 = (((warp & 4) == 0) == final_asc);
        q4_bitonic_xwarp_step_t<T>(a, b, tid, 64, (((warp & 2) == 0) == d256), s_pp0, s_pp1, pp);
        q4_bitonic_xwarp_step_t<T>(a, b, tid, 32, (((warp & 1) == 0) == d256), s_pp0, s_pp1, pp);
        q4_bitonic_merge_64_t<T>(a, b, lane, d256);
    }
    q4_bitonic_merge_512_t<T>(a, b, tid, s_pp0, s_pp1, pp, final_asc);
}

__device__ __forceinline__ void q4_radix_pick_bin_256t(
    const uint32_t* __restrict__ hist, // [n_bins], n_bins in {4096, 1024}
    int n_bins,
    int rem_in,
    int shift,
    uint32_t bin_mask,
    uint32_t pref,
    uint32_t msk,
    int* __restrict__ s_warp_tot,      // [8]
    int& s_win_warp,
    int& s_win_rem,
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem,
    int& s_done,
    int& s_win_cnt) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bins_per_warp = n_bins >> 3;      // 512 (12-bit) or 128 (10-bit)
    const int bins_per_lane = bins_per_warp >> 5; // 16 (12-bit) or 4 (10-bit)
    const int b_hi = (n_bins - 1) - (warp_id * bins_per_warp + lane * bins_per_lane);

    int lane_sum = 0;
    for (int j = 0; j < bins_per_lane; ++j) {
        lane_sum += static_cast<int>(hist[b_hi - j]);
    }
    int w_inc = lane_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += v;
    }
    if (lane == 31) s_warp_tot[warp_id] = w_inc;
    __syncthreads();

    if (warp_id == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
        int w_scan = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, w_scan, off);
            if (lane >= off && lane < 8) w_scan += v;
        }
        const uint32_t hit = __ballot_sync(0xffffffffu, lane < 8 && w_scan >= rem_in);
        const int ww = (hit != 0u) ? (__ffs(hit) - 1) : 7;
        if (lane == ww) {
            s_win_warp = ww;
            s_win_rem = rem_in - (w_scan - wt);
        }
    }
    __syncthreads();

    if (warp_id == s_win_warp) {
        const int target = s_win_rem;
        const uint32_t hit_l = __ballot_sync(0xffffffffu, w_inc >= target);
        const int wl = (hit_l != 0u) ? (__ffs(hit_l) - 1) : 31;
        if (lane == wl) {
            int rem = target - (w_inc - lane_sum);
            uint32_t chosen = 0u;
            int chosen_cnt = 0;
            for (int j = 0; j < bins_per_lane; ++j) {
                const int cnt = static_cast<int>(hist[b_hi - j]);
                if (cnt >= rem) {
                    chosen = static_cast<uint32_t>(b_hi - j);
                    chosen_cnt = cnt;
                    break;
                }
                rem -= cnt;
            }
            s_prefix = pref | (chosen << shift);
            s_mask = msk | (bin_mask << shift);
            s_k_rem = rem;
            s_win_cnt = chosen_cnt;
            if (chosen_cnt == rem) s_done = 1;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_qsa_select_top512_fast(
    const float* scores_batch,                    // [B, mask_stride] (PDL upstream: no __restrict__)
    int start_pos,
    int mask_stride,
    int32_t* __restrict__ sel_blocks_batch,       // [B, 512]
    const int* step_meta) {                       // Optional [B, 2] device pos (`#742` CUDA-graph decode/verify)
    q4_pdl_wait();
    __shared__ union {
        uint32_t hist12[4096];                    // Pass 0: 12-bit (4,096 bins = 16,384 B)
        struct {
            uint32_t hist10[1024];                //  4,096 B (Pass 1/2 hist + 512-u32 sort pp)
            uint32_t cand_u[kQ4FastCand2PassCap]; //  5,120 B
            int32_t  cand_idx[kQ4FastCand2PassCap]; // 5,120 B
            int32_t  gt_idx[512];                 //  2,048 B
        } p2;                                     // 16,384 B
        struct {
            uint32_t hist10[1024];                //  4,096 B (fallback >1280-way tie)
            uint32_t cand_u[kQ4FastRadixCandCap]; // 12,288 B
        } fb;                                     // 16,384 B
    } u_main;                                     // 16,384 B
    __shared__ int s_warp_tot[8];                 //     32 B
    __shared__ int s_w_eq[2][8];                  //     64 B
    __shared__ int s_w_gt[2][8];                  //     64 B
    __shared__ uint32_t s_prefix, s_mask;         //      8 B
    __shared__ int s_k_rem, s_done, s_cand_cnt, s_gt_cnt, s_eq_cnt, s_win_cnt, s_win_warp, s_win_rem;
    // Total static SMEM = 16,584 B (16.20 KiB <= 21.3 KiB -> `3 CTAs/SM` inside `64 KiB` carveout!)

    const int b_tok = static_cast<int>(blockIdx.y);
    const int pos = (step_meta != nullptr) ? step_meta[b_tok * 2 + 1] : (start_pos + b_tok);
    const int n_blocks = (pos + 1) >> 2;
    const float* scores = scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
    const bool aligned4 = ((reinterpret_cast<unsigned long long>(scores) & 15ull) == 0ull);
    int32_t* out_sel = sel_blocks_batch + static_cast<size_t>(b_tok) * 512u;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    if (n_blocks <= 512) {
        for (int i = tid; i < n_blocks; i += 256) out_sel[i] = i;
        q4_pdl_trigger();
        return;
    }

    // Pass 0 (`shift = 20`, 12-bit = 4,096 bins): `float4` (`1,024` blocks/iter!) vectorized L2 scan!
    #pragma unroll
    for (int k = 0; k < 16; ++k) u_main.hist12[k * 256 + tid] = 0u;
    if (tid == 0) {
        s_prefix = 0u; s_mask = 0u; s_k_rem = 512; s_done = 0; s_cand_cnt = 0; s_gt_cnt = 0; s_eq_cnt = 0; s_win_cnt = 0;
    }
    __syncthreads();

    for (int base = 0; base < n_blocks; base += 1024) {
        const int i0 = base + tid * 4;
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (aligned4 && i0 + 3 < n_blocks) {
            sv = *reinterpret_cast<const float4*>(scores + i0);
        } else {
            if (i0 + 0 < n_blocks) sv.x = scores[i0 + 0];
            if (i0 + 1 < n_blocks) sv.y = scores[i0 + 1];
            if (i0 + 2 < n_blocks) sv.z = scores[i0 + 2];
            if (i0 + 3 < n_blocks) sv.w = scores[i0 + 3];
        }
        const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool valid = (i0 + q < n_blocks);
            const uint32_t active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t bin = q4_float_to_ord_u32(vals[q]) >> 20;
                const uint32_t peers = __match_any_sync(active, bin);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&u_main.hist12[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
    }
    __syncthreads();
    q4_radix_pick_bin_256t(
        u_main.hist12, 4096, 512, 20, 0xFFFu, 0u, 0u,
        s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
    __syncthreads();

    // Fast Path (`n_blocks > 2048` & `s_win_cnt <= 1280`): 2-Pass Zero-3rd-Global-Read!
    // For `<= 2048` (`<= 8 KiB` L1-resident), 1-barrier final compaction beats 6-barrier bitonic sort
    // while still benefiting from `3 CTAs/SM` (`16.2 KiB` SMEM vs `21.7 KiB` `2 CTAs/SM`).
    if (!s_done && n_blocks > 2048 && s_win_cnt <= kQ4FastCand2PassCap) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) u_main.p2.hist10[k * 256 + tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int base = 0; base < n_blocks; base += 1024) {
            const int i0 = base + tid * 4;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (aligned4 && i0 + 3 < n_blocks) {
                sv = *reinterpret_cast<const float4*>(scores + i0);
            } else {
                if (i0 + 0 < n_blocks) sv.x = scores[i0 + 0];
                if (i0 + 1 < n_blocks) sv.y = scores[i0 + 1];
                if (i0 + 2 < n_blocks) sv.z = scores[i0 + 2];
                if (i0 + 3 < n_blocks) sv.w = scores[i0 + 3];
            }
            const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = i0 + q;
                const uint32_t u = (idx < n_blocks) ? q4_float_to_ord_u32(vals[q]) : 0u;
                const uint32_t u_hi = u & msk;
                const bool is_gt = (idx < n_blocks) && (u_hi > pref);
                const uint32_t gt_act = __ballot_sync(0xffffffffu, is_gt);
                if (gt_act != 0u) {
                    int g_base = 0;
                    if (lane == 0) g_base = atomicAdd(&s_gt_cnt, __popc(gt_act));
                    g_base = __shfl_sync(0xffffffffu, g_base, 0);
                    if (is_gt) {
                        const int g_slot = g_base + __popc(gt_act & lane_mask_lt);
                        if (g_slot < 512) u_main.p2.gt_idx[g_slot] = idx;
                    }
                }
                const bool match = (idx < n_blocks) && (u_hi == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active != 0u) {
                    int w_base = 0;
                    if (lane == 0) w_base = atomicAdd(&s_cand_cnt, __popc(active));
                    w_base = __shfl_sync(0xffffffffu, w_base, 0);
                    if (match) {
                        const int slot = w_base + __popc(active & lane_mask_lt);
                        if (slot < kQ4FastCand2PassCap) {
                            u_main.p2.cand_u[slot] = u;
                            u_main.p2.cand_idx[slot] = idx;
                        }
                        const uint32_t bin = (u >> 10) & 0x3FFu;
                        const uint32_t peers = __match_any_sync(active, bin);
                        if (lane == (__ffs(peers) - 1)) {
                            atomicAdd(&u_main.p2.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
                }
            }
        }
        __syncthreads();
        q4_radix_pick_bin_256t(
            u_main.p2.hist10, 1024, s_k_rem, 10, 0x3FFu, pref, msk,
            s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
        __syncthreads();

        const int cand_cnt = s_cand_cnt;
        if (!s_done) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) u_main.p2.hist10[k * 256 + tid] = 0u;
            __syncthreads();
            const uint32_t pref2 = s_prefix;
            const uint32_t msk2 = s_mask;
            for (int base = 0; base < cand_cnt; base += 256) {
                const int ci = base + tid;
                const uint32_t u = (ci < cand_cnt) ? u_main.p2.cand_u[ci] : 0u;
                const bool match = (ci < cand_cnt) && ((u & msk2) == pref2);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active != 0u && match) {
                    const uint32_t bin = u & 0x3FFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&u_main.p2.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            q4_radix_pick_bin_256t(
                u_main.p2.hist10, 1024, s_k_rem, 0, 0x3FFu, pref2, msk2,
                s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
            __syncthreads();
        }

        // Resolve remaining winners from SMEM `p2.cand_u/cand_idx` (`0` global reads!).
        const uint32_t thresh = s_prefix;
        const bool exact_done = (s_done != 0);
        const int rem_ties = s_k_rem;
        for (int base = 0; base < cand_cnt; base += 256) {
            const int ci = base + tid;
            const uint32_t u = (ci < cand_cnt) ? u_main.p2.cand_u[ci] : 0u;
            const int32_t idx = (ci < cand_cnt) ? u_main.p2.cand_idx[ci] : 0;
            const bool is_gt = (ci < cand_cnt) && (exact_done ? (u >= thresh) : (u > thresh));
            const bool is_eq = (ci < cand_cnt) && (!exact_done) && (u == thresh);
            const uint32_t gt_act = __ballot_sync(0xffffffffu, is_gt);
            if (gt_act != 0u) {
                int g_base = 0;
                if (lane == 0) g_base = atomicAdd(&s_gt_cnt, __popc(gt_act));
                g_base = __shfl_sync(0xffffffffu, g_base, 0);
                if (is_gt) {
                    const int g_slot = g_base + __popc(gt_act & lane_mask_lt);
                    if (g_slot < 512) u_main.p2.gt_idx[g_slot] = idx;
                }
            }
            const uint32_t eq_act = __ballot_sync(0xffffffffu, is_eq);
            if (eq_act != 0u) {
                int e_base = 0;
                if (lane == 0) e_base = atomicAdd(&s_eq_cnt, __popc(eq_act));
                e_base = __shfl_sync(0xffffffffu, e_base, 0);
                if (is_eq) {
                    const int e_slot = e_base + __popc(eq_act & lane_mask_lt);
                    if (e_slot < 1024) u_main.p2.hist10[e_slot] = static_cast<uint32_t>(idx);
                }
            }
        }
        __syncthreads();

        const int eq_cnt = s_eq_cnt;
        if (exact_done || rem_ties <= 0 || eq_cnt <= 512) {
            if (!exact_done && rem_ties > 0) {
                const int gt_base = s_gt_cnt;
                if (eq_cnt <= rem_ties) {
                    for (int i = tid; i < eq_cnt; i += 256) {
                        if (gt_base + i < 512) u_main.p2.gt_idx[gt_base + i] = static_cast<int32_t>(u_main.p2.hist10[i]);
                    }
                } else {
                    uint32_t ea = (tid * 2 + 0 < eq_cnt) ? u_main.p2.hist10[tid * 2 + 0] : 0xFFFFFFFFu;
                    uint32_t eb = (tid * 2 + 1 < eq_cnt) ? u_main.p2.hist10[tid * 2 + 1] : 0xFFFFFFFFu;
                    int pp_e = 0;
                    q4_bitonic_sort_512_t<uint32_t>(ea, eb, tid, u_main.p2.cand_u, u_main.p2.cand_u + 512, pp_e, true);
                    if (tid * 2 + 0 < rem_ties && gt_base + tid * 2 + 0 < 512) {
                        u_main.p2.gt_idx[gt_base + tid * 2 + 0] = static_cast<int32_t>(ea);
                    }
                    if (tid * 2 + 1 < rem_ties && gt_base + tid * 2 + 1 < 512) {
                        u_main.p2.gt_idx[gt_base + tid * 2 + 1] = static_cast<int32_t>(eb);
                    }
                }
                __syncthreads();
            }
            uint32_t ia = static_cast<uint32_t>(u_main.p2.gt_idx[tid * 2 + 0]);
            uint32_t ib = static_cast<uint32_t>(u_main.p2.gt_idx[tid * 2 + 1]);
            __syncthreads();
            int pp_o = 0;
            q4_bitonic_sort_512_t<uint32_t>(ia, ib, tid, u_main.p2.hist10, u_main.p2.hist10 + 512, pp_o, true);
            out_sel[tid * 2 + 0] = static_cast<int32_t>(ia);
            out_sel[tid * 2 + 1] = static_cast<int32_t>(ib);
            q4_pdl_trigger();
            return;
        }
        // Ultra-rare `eq_cnt > 512`: fall through directly to deterministic Final Compaction (`s_prefix/s_done/s_k_rem` ready!).
    } else if (!s_done) {
        // Fallback Pass 1 (`s_win_cnt > 1280` huge tie): `float4` scan with `aligned4 &&` fix + `fb.cand_u`!
        #pragma unroll
        for (int k = 0; k < 4; ++k) u_main.fb.hist10[k * 256 + tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int base = 0; base < n_blocks; base += 1024) {
            const int i0 = base + tid * 4;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (aligned4 && i0 + 3 < n_blocks) {
                sv = *reinterpret_cast<const float4*>(scores + i0);
            } else {
                if (i0 + 0 < n_blocks) sv.x = scores[i0 + 0];
                if (i0 + 1 < n_blocks) sv.y = scores[i0 + 1];
                if (i0 + 2 < n_blocks) sv.z = scores[i0 + 2];
                if (i0 + 3 < n_blocks) sv.w = scores[i0 + 3];
            }
            const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = i0 + q;
                const uint32_t u = (idx < n_blocks) ? q4_float_to_ord_u32(vals[q]) : 0u;
                const bool match = (idx < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                int w_base = 0;
                if (lane == 0) w_base = atomicAdd(&s_cand_cnt, __popc(active));
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (match) {
                    const int slot = w_base + __popc(active & lane_mask_lt);
                    if (slot < kQ4FastRadixCandCap) u_main.fb.cand_u[slot] = u;
                    const uint32_t bin = (u >> 10) & 0x3FFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&u_main.fb.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
        }
        __syncthreads();
        q4_radix_pick_bin_256t(
            u_main.fb.hist10, 1024, s_k_rem, 10, 0x3FFu, pref, msk,
            s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
        __syncthreads();

        // Fallback Pass 2 (`shift = 0`, 10-bit = 1,024 bins)
        if (!s_done) {
            const int cand_cnt = s_cand_cnt;
            const bool cand_fits = (cand_cnt <= kQ4FastRadixCandCap);
            #pragma unroll
            for (int k = 0; k < 4; ++k) u_main.fb.hist10[k * 256 + tid] = 0u;
            __syncthreads();
            const uint32_t pref2 = s_prefix;
            const uint32_t msk2 = s_mask;
            const int scan_n = cand_fits ? cand_cnt : n_blocks;
            for (int base = 0; base < scan_n; base += 256) {
                const int ci = base + tid;
                const uint32_t u = (ci < scan_n)
                    ? (cand_fits ? u_main.fb.cand_u[ci] : q4_float_to_ord_u32(scores[ci]))
                    : 0u;
                const bool match = (ci < scan_n) && ((u & msk2) == pref2);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                if (match) {
                    const uint32_t bin = u & 0x3FFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&u_main.fb.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            q4_radix_pick_bin_256t(
                u_main.fb.hist10, 1024, s_k_rem, 0, 0x3FFu, pref2, msk2,
                s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
            __syncthreads();
        }
    }

    // Final ascending deterministic `0-ULP` output compaction (`s_done == 1` after Pass 0, or >1280/>512 fallback).
    const uint32_t thresh = s_prefix;
    const bool exact_done = (s_done != 0);
    const int rem_ties = s_k_rem;
    int gt_prev = 0;
    int eq_prev = 0;
    int buf = 0;
    for (int base = 0; base < n_blocks; base += 1024) {
        const int i0 = base + tid * 4;
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (aligned4 && i0 + 3 < n_blocks) {
            sv = *reinterpret_cast<const float4*>(scores + i0);
        } else {
            if (i0 + 0 < n_blocks) sv.x = scores[i0 + 0];
            if (i0 + 1 < n_blocks) sv.y = scores[i0 + 1];
            if (i0 + 2 < n_blocks) sv.z = scores[i0 + 2];
            if (i0 + 3 < n_blocks) sv.w = scores[i0 + 3];
        }
        const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
        int my_gt = 0, my_eq = 0;
        uint32_t gt_m = 0u, eq_m = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = i0 + q;
            if (idx < n_blocks) {
                const uint32_t u = q4_float_to_ord_u32(vals[q]);
                const bool is_gt = exact_done ? (u >= thresh) : (u > thresh);
                const bool is_eq = (!exact_done) && (u == thresh);
                if (is_gt) { gt_m |= (1u << q); ++my_gt; }
                if (is_eq) { eq_m |= (1u << q); ++my_eq; }
            }
        }
        int w_gt = my_gt, w_eq = my_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ug = __shfl_up_sync(0xffffffffu, w_gt, off);
            const int ue = __shfl_up_sync(0xffffffffu, w_eq, off);
            if (lane >= off) { w_gt += ug; w_eq += ue; }
        }
        if (lane == 31) {
            s_w_gt[buf][warp_id] = w_gt;
            s_w_eq[buf][warp_id] = w_eq;
        }
        __syncthreads();
        int blk_gt_before = 0, blk_eq_before = 0, blk_gt_tot = 0, blk_eq_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int g_w = s_w_gt[buf][w];
            const int e_w = s_w_eq[buf][w];
            if (w < warp_id) { blk_gt_before += g_w; blk_eq_before += e_w; }
            blk_gt_tot += g_w;
            blk_eq_tot += e_w;
        }
        int g_rank = gt_prev + blk_gt_before + w_gt - my_gt;
        int e_rank = eq_prev + blk_eq_before + w_eq - my_eq;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = i0 + q;
            if ((gt_m >> q) & 1u) {
                const int prior_ties = (e_rank < rem_ties) ? e_rank : rem_ties;
                const int pos_out = g_rank + prior_ties;
                if (pos_out < 512) out_sel[pos_out] = idx;
                ++g_rank;
            } else if ((eq_m >> q) & 1u) {
                if (e_rank < rem_ties) {
                    const int pos_out = g_rank + e_rank;
                    if (pos_out < 512) out_sel[pos_out] = idx;
                }
                ++e_rank;
            }
        }
        gt_prev += blk_gt_tot;
        eq_prev += blk_eq_tot;
        buf ^= 1;
    }
    q4_pdl_trigger();
}

// ----------------------------------------------------------------------------
// Issue #1209: Wave-Adaptive Thread-Block Cluster QSA Top-512 (`CL_N in {2, 4, 8}`)
// Clean-room inline-PTX DSMEM implementation (zero `<cooperative_groups.h>` dependency).
// Exact `0-ULP` parity with `q4_pf_qsa_select_top512_fast` including ascending `blk_idx`
// tie-breaking and ascending output order. Static SMEM = 18,704 B (<= 21.3 KiB -> 3 CTAs/SM).
// ----------------------------------------------------------------------------
#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t q4_cluster_rank_1209() {
    uint32_t r;
    asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ void q4_cluster_sync_1209() {
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t q4_dsmem_ld_u32_1209(
    const uint32_t* ptr,
    uint32_t my_rank,
    uint32_t target_rank) {
    if (target_rank == my_rank) return *ptr;
    uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint32_t remote, val;
    asm volatile(
        "mapa.shared::cluster.u32 %0, %2, %3;\n\t"
        "ld.shared::cluster.u32 %1, [%0];"
        : "=&r"(remote), "=r"(val)
        : "r"(local), "r"(target_rank) : "memory");
    (void)remote;
    return val;
}

__device__ __forceinline__ void q4_dsmem_st_u32_1209(
    uint32_t* ptr,
    uint32_t my_rank,
    uint32_t target_rank,
    uint32_t val) {
    if (target_rank == my_rank) {
        *ptr = val;
        return;
    }
    uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint32_t remote;
    asm volatile(
        "mapa.shared::cluster.u32 %0, %1, %2;\n\t"
        "st.shared::cluster.u32 [%0], %3;"
        : "=&r"(remote)
        : "r"(local), "r"(target_rank), "r"(val)
        : "memory");
    (void)remote;
}

template <int CL_N, int N_BINS>
__device__ __forceinline__ void q4_cluster_reduce_and_pick_1209(
    uint32_t* hist,
    uint32_t my_rank,
    int tid,
    int rem_in,
    int shift,
    uint32_t bin_mask,
    uint32_t pref,
    uint32_t msk,
    int* __restrict__ s_warp_tot,
    int& s_win_warp,
    int& s_win_rem,
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem,
    int& s_done,
    int& s_win_cnt) {
    constexpr int kBinsPerCta =
        (N_BINS * static_cast<int>(leansonic::verified::kQ4RadixClusterBinUnit1442)) / CL_N;
    constexpr int kActiveThreads =
        (kBinsPerCta < static_cast<int>(leansonic::verified::kQ4RadixClusterThreads1442))
            ? kBinsPerCta
            : static_cast<int>(leansonic::verified::kQ4RadixClusterThreads1442);
    constexpr int kBpt =
        (kBinsPerCta + static_cast<int>(leansonic::verified::kQ4RadixClusterThreads1442) - 1) /
        static_cast<int>(leansonic::verified::kQ4RadixClusterThreads1442);
    uint32_t acc[kBpt];
    q4_cluster_sync_1209();
    #pragma unroll
    for (int j = 0; j < kBpt; ++j) {
        acc[j] = 0u;
        const int off = j * 256 + tid;
        if (tid < kActiveThreads && off < kBinsPerCta) {
            const int bin = static_cast<int>(my_rank) * kBinsPerCta + off;
            uint32_t s = 0u;
            #pragma unroll
            for (int p = 0; p < CL_N; ++p) {
                s += q4_dsmem_ld_u32_1209(&hist[bin], my_rank, static_cast<uint32_t>(p));
            }
            acc[j] = s;
        }
    }
    q4_cluster_sync_1209();
    #pragma unroll
    for (int j = 0; j < kBpt; ++j) {
        const int off = j * 256 + tid;
        if (tid < kActiveThreads && off < kBinsPerCta) {
            const int bin = static_cast<int>(my_rank) * kBinsPerCta + off;
            q4_dsmem_st_u32_1209(&hist[bin], my_rank, 0u, acc[j]);
        }
    }
    q4_cluster_sync_1209();
    if (my_rank == 0u) {
        q4_radix_pick_bin_256t(
            hist, N_BINS, rem_in, shift, bin_mask, pref, msk,
            s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
        __syncthreads();
        if (tid == 0) {
            const uint32_t b_pref = s_prefix;
            const uint32_t b_msk = s_mask;
            const uint32_t b_rem = static_cast<uint32_t>(s_k_rem);
            const uint32_t b_done = static_cast<uint32_t>(s_done);
            const uint32_t b_win = static_cast<uint32_t>(s_win_cnt);
            #pragma unroll
            for (int p = 1; p < CL_N; ++p) {
                const uint32_t pr = static_cast<uint32_t>(p);
                q4_dsmem_st_u32_1209(&s_prefix, 0u, pr, b_pref);
                q4_dsmem_st_u32_1209(&s_mask, 0u, pr, b_msk);
                q4_dsmem_st_u32_1209(reinterpret_cast<uint32_t*>(&s_k_rem), 0u, pr, b_rem);
                q4_dsmem_st_u32_1209(reinterpret_cast<uint32_t*>(&s_done), 0u, pr, b_done);
                q4_dsmem_st_u32_1209(reinterpret_cast<uint32_t*>(&s_win_cnt), 0u, pr, b_win);
            }
        }
    }
    q4_cluster_sync_1209();
}

template <int CL_N>
__device__ __forceinline__ void q4_pf_qsa_select_top512_cluster_impl(
    const float* scores_batch,
    int start_pos,
    int mask_stride,
    int32_t* __restrict__ sel_blocks_batch,
    const int* step_meta) {
    q4_pdl_wait();
    __shared__ union {
        uint32_t hist12[4096];
        struct {
            uint32_t hist10[1024];
            uint32_t cand_u[kQ4FastCand2PassCap];
            int32_t  cand_idx[kQ4FastCand2PassCap];
            int32_t  gt_idx[512];
        } p2;
        struct {
            uint32_t hist10[1024];
            uint32_t cand_u[kQ4FastRadixCandCap];
        } fb;
    } u_main;
    __shared__ uint32_t s_out512[512];
    __shared__ uint32_t s_rank_gt[8];
    __shared__ uint32_t s_rank_eq[8];
    __shared__ int s_warp_tot[8];
    __shared__ int s_w_eq[2][8];
    __shared__ int s_w_gt[2][8];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_k_rem, s_done, s_cand_cnt, s_gt_cnt, s_eq_cnt, s_win_cnt, s_win_warp, s_win_rem;

    const uint32_t my_rank = q4_cluster_rank_1209();
    const int b_tok = static_cast<int>(blockIdx.y);
    const int pos = (step_meta != nullptr) ? step_meta[b_tok * 2 + 1] : (start_pos + b_tok);
    const int n_blocks = (pos + 1) >> 2;
    const float* scores = scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
    const bool aligned4 = ((reinterpret_cast<unsigned long long>(scores) & 15ull) == 0ull);
    int32_t* out_sel = sel_blocks_batch + static_cast<size_t>(b_tok) * 512u;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    if (n_blocks <= 512) {
        if (my_rank == 0u) {
            for (int i = tid; i < n_blocks; i += 256) out_sel[i] = i;
        }
        q4_cluster_sync_1209();
        q4_pdl_trigger();
        return;
    }

    const int total_f4 = (n_blocks + 3) >> 2;
    const int f4_per_cta = (total_f4 + CL_N - 1) / CL_N;
    const int lo = static_cast<int>(my_rank) * f4_per_cta * 4;
    const int hi_raw = (static_cast<int>(my_rank) + 1) * f4_per_cta * 4;
    const int hi = (hi_raw < n_blocks) ? hi_raw : n_blocks;

    #pragma unroll
    for (int k = 0; k < 16; ++k) u_main.hist12[k * 256 + tid] = 0u;
    if (tid == 0) {
        s_prefix = 0u; s_mask = 0u; s_k_rem = 512; s_done = 0;
        s_cand_cnt = 0; s_gt_cnt = 0; s_eq_cnt = 0; s_win_cnt = 0;
    }
    __syncthreads();

    for (int base = lo; base < hi; base += 1024) {
        const int i0 = base + tid * 4;
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (aligned4 && i0 + 3 < hi) {
            sv = *reinterpret_cast<const float4*>(scores + i0);
        } else {
            if (i0 + 0 < hi) sv.x = scores[i0 + 0];
            if (i0 + 1 < hi) sv.y = scores[i0 + 1];
            if (i0 + 2 < hi) sv.z = scores[i0 + 2];
            if (i0 + 3 < hi) sv.w = scores[i0 + 3];
        }
        const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool valid = (i0 + q < hi);
            const uint32_t active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t bin = q4_float_to_ord_u32(vals[q]) >> 20;
                const uint32_t peers = __match_any_sync(active, bin);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&u_main.hist12[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
    }
    __syncthreads();
    q4_cluster_reduce_and_pick_1209<CL_N, 4096>(
        u_main.hist12, my_rank, tid, 512, 20, 0xFFFu, 0u, 0u,
        s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);

    if (!s_done && n_blocks > 2048 && s_win_cnt <= kQ4FastCand2PassCap) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) u_main.p2.hist10[k * 256 + tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int base = lo; base < hi; base += 1024) {
            const int i0 = base + tid * 4;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (aligned4 && i0 + 3 < hi) {
                sv = *reinterpret_cast<const float4*>(scores + i0);
            } else {
                if (i0 + 0 < hi) sv.x = scores[i0 + 0];
                if (i0 + 1 < hi) sv.y = scores[i0 + 1];
                if (i0 + 2 < hi) sv.z = scores[i0 + 2];
                if (i0 + 3 < hi) sv.w = scores[i0 + 3];
            }
            const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = i0 + q;
                const uint32_t u = (idx < hi) ? q4_float_to_ord_u32(vals[q]) : 0u;
                const uint32_t u_hi = u & msk;
                const bool is_gt = (idx < hi) && (u_hi > pref);
                const uint32_t gt_act = __ballot_sync(0xffffffffu, is_gt);
                if (gt_act != 0u) {
                    int g_base = 0;
                    if (lane == 0) g_base = atomicAdd(&s_gt_cnt, __popc(gt_act));
                    g_base = __shfl_sync(0xffffffffu, g_base, 0);
                    if (is_gt) {
                        const int g_slot = g_base + __popc(gt_act & lane_mask_lt);
                        if (g_slot < 512) u_main.p2.gt_idx[g_slot] = idx;
                    }
                }
                const bool match = (idx < hi) && (u_hi == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active != 0u) {
                    int w_base = 0;
                    if (lane == 0) w_base = atomicAdd(&s_cand_cnt, __popc(active));
                    w_base = __shfl_sync(0xffffffffu, w_base, 0);
                    if (match) {
                        const int slot = w_base + __popc(active & lane_mask_lt);
                        if (slot < kQ4FastCand2PassCap) {
                            u_main.p2.cand_u[slot] = u;
                            u_main.p2.cand_idx[slot] = idx;
                        }
                        const uint32_t bin = (u >> 10) & 0x3FFu;
                        const uint32_t peers = __match_any_sync(active, bin);
                        if (lane == (__ffs(peers) - 1)) {
                            atomicAdd(&u_main.p2.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
                }
            }
        }
        __syncthreads();
        q4_cluster_reduce_and_pick_1209<CL_N, 1024>(
            u_main.p2.hist10, my_rank, tid, s_k_rem, 10, 0x3FFu, pref, msk,
            s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);

        const int cand_cnt = s_cand_cnt;
        if (!s_done) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) u_main.p2.hist10[k * 256 + tid] = 0u;
            __syncthreads();
            const uint32_t pref2 = s_prefix;
            const uint32_t msk2 = s_mask;
            for (int base = 0; base < cand_cnt; base += 256) {
                const int ci = base + tid;
                const uint32_t u = (ci < cand_cnt) ? u_main.p2.cand_u[ci] : 0u;
                const bool match = (ci < cand_cnt) && ((u & msk2) == pref2);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active != 0u && match) {
                    const uint32_t bin = u & 0x3FFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&u_main.p2.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            q4_cluster_reduce_and_pick_1209<CL_N, 1024>(
                u_main.p2.hist10, my_rank, tid, s_k_rem, 0, 0x3FFu, pref2, msk2,
                s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
        }

        const uint32_t thresh = s_prefix;
        const bool exact_done = (s_done != 0);
        const int rem_ties = s_k_rem;
        for (int base = 0; base < cand_cnt; base += 256) {
            const int ci = base + tid;
            const uint32_t u = (ci < cand_cnt) ? u_main.p2.cand_u[ci] : 0u;
            const int32_t idx = (ci < cand_cnt) ? u_main.p2.cand_idx[ci] : 0;
            const bool is_gt = (ci < cand_cnt) && (exact_done ? (u >= thresh) : (u > thresh));
            const bool is_eq = (ci < cand_cnt) && (!exact_done) && (u == thresh);
            const uint32_t gt_act = __ballot_sync(0xffffffffu, is_gt);
            if (gt_act != 0u) {
                int g_base = 0;
                if (lane == 0) g_base = atomicAdd(&s_gt_cnt, __popc(gt_act));
                g_base = __shfl_sync(0xffffffffu, g_base, 0);
                if (is_gt) {
                    const int g_slot = g_base + __popc(gt_act & lane_mask_lt);
                    if (g_slot < 512) u_main.p2.gt_idx[g_slot] = idx;
                }
            }
            const uint32_t eq_act = __ballot_sync(0xffffffffu, is_eq);
            if (eq_act != 0u) {
                int e_base = 0;
                if (lane == 0) e_base = atomicAdd(&s_eq_cnt, __popc(eq_act));
                e_base = __shfl_sync(0xffffffffu, e_base, 0);
                if (is_eq) {
                    const int e_slot = e_base + __popc(eq_act & lane_mask_lt);
                    if (e_slot < 1024) u_main.p2.hist10[e_slot] = static_cast<uint32_t>(idx);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t mg = static_cast<uint32_t>(s_gt_cnt);
            const uint32_t me = static_cast<uint32_t>(s_eq_cnt);
            #pragma unroll
            for (int p = 0; p < CL_N; ++p) {
                const uint32_t pr = static_cast<uint32_t>(p);
                q4_dsmem_st_u32_1209(&s_rank_gt[my_rank], my_rank, pr, mg);
                q4_dsmem_st_u32_1209(&s_rank_eq[my_rank], my_rank, pr, me);
            }
        }
        q4_cluster_sync_1209();

        int gt_base = 0, gt_tot = 0, eq_base = 0, eq_tot = 0;
        #pragma unroll
        for (int p = 0; p < CL_N; ++p) {
            const int pg = static_cast<int>(s_rank_gt[p]);
            const int pe = static_cast<int>(s_rank_eq[p]);
            if (p < static_cast<int>(my_rank)) { gt_base += pg; eq_base += pe; }
            gt_tot += pg;
            eq_tot += pe;
        }
        if (exact_done || rem_ties <= 0 || eq_tot <= 512) {
            const int my_gt = static_cast<int>(s_rank_gt[my_rank]);
            const int my_eq = static_cast<int>(s_rank_eq[my_rank]);
            for (int i = tid; i < my_gt; i += 256) {
                if (gt_base + i < 512) {
                    q4_dsmem_st_u32_1209(&s_out512[gt_base + i], my_rank, 0u,
                                         static_cast<uint32_t>(u_main.p2.gt_idx[i]));
                }
            }
            if (!exact_done && rem_ties > 0) {
                const int eq_avail = rem_ties - eq_base;
                const int eq_keep = (eq_avail <= 0) ? 0 : ((my_eq < eq_avail) ? my_eq : eq_avail);
                if (eq_keep > 0) {
                    if (eq_keep == my_eq) {
                        for (int i = tid; i < my_eq; i += 256) {
                            const int dst = gt_tot + eq_base + i;
                            if (dst < 512) {
                                q4_dsmem_st_u32_1209(&s_out512[dst], my_rank, 0u, u_main.p2.hist10[i]);
                            }
                        }
                    } else {
                        uint32_t ea = (tid * 2 + 0 < my_eq) ? u_main.p2.hist10[tid * 2 + 0] : 0xFFFFFFFFu;
                        uint32_t eb = (tid * 2 + 1 < my_eq) ? u_main.p2.hist10[tid * 2 + 1] : 0xFFFFFFFFu;
                        int pp_e = 0;
                        q4_bitonic_sort_512_t<uint32_t>(ea, eb, tid, u_main.p2.cand_u, u_main.p2.cand_u + 512, pp_e, true);
                        if (tid * 2 + 0 < eq_keep && gt_tot + eq_base + tid * 2 + 0 < 512) {
                            q4_dsmem_st_u32_1209(&s_out512[gt_tot + eq_base + tid * 2 + 0], my_rank, 0u, ea);
                        }
                        if (tid * 2 + 1 < eq_keep && gt_tot + eq_base + tid * 2 + 1 < 512) {
                            q4_dsmem_st_u32_1209(&s_out512[gt_tot + eq_base + tid * 2 + 1], my_rank, 0u, eb);
                        }
                    }
                }
            }
            q4_cluster_sync_1209();
            if (my_rank == 0u) {
                uint32_t ia = s_out512[tid * 2 + 0];
                uint32_t ib = s_out512[tid * 2 + 1];
                __syncthreads();
                int pp_o = 0;
                q4_bitonic_sort_512_t<uint32_t>(ia, ib, tid, u_main.p2.hist10, u_main.p2.hist10 + 512, pp_o, true);
                out_sel[tid * 2 + 0] = static_cast<int32_t>(ia);
                out_sel[tid * 2 + 1] = static_cast<int32_t>(ib);
            }
            q4_cluster_sync_1209();
            q4_pdl_trigger();
            return;
        }
    } else if (!s_done) {
        if (tid == 0) s_cand_cnt = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) u_main.fb.hist10[k * 256 + tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int base = lo; base < hi; base += 1024) {
            const int i0 = base + tid * 4;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (aligned4 && i0 + 3 < hi) {
                sv = *reinterpret_cast<const float4*>(scores + i0);
            } else {
                if (i0 + 0 < hi) sv.x = scores[i0 + 0];
                if (i0 + 1 < hi) sv.y = scores[i0 + 1];
                if (i0 + 2 < hi) sv.z = scores[i0 + 2];
                if (i0 + 3 < hi) sv.w = scores[i0 + 3];
            }
            const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = i0 + q;
                const uint32_t u = (idx < hi) ? q4_float_to_ord_u32(vals[q]) : 0u;
                const bool match = (idx < hi) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                int w_base = 0;
                if (lane == 0) w_base = atomicAdd(&s_cand_cnt, __popc(active));
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (match) {
                    const int slot = w_base + __popc(active & lane_mask_lt);
                    if (slot < kQ4FastRadixCandCap) u_main.fb.cand_u[slot] = u;
                    const uint32_t bin = (u >> 10) & 0x3FFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&u_main.fb.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
        }
        __syncthreads();
        q4_cluster_reduce_and_pick_1209<CL_N, 1024>(
            u_main.fb.hist10, my_rank, tid, s_k_rem, 10, 0x3FFu, pref, msk,
            s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);

        if (!s_done) {
            const int cand_cnt = s_cand_cnt;
            const bool cand_fits = (cand_cnt <= kQ4FastRadixCandCap);
            #pragma unroll
            for (int k = 0; k < 4; ++k) u_main.fb.hist10[k * 256 + tid] = 0u;
            __syncthreads();
            const uint32_t pref2 = s_prefix;
            const uint32_t msk2 = s_mask;
            const int scan_n = cand_fits ? cand_cnt : (hi - lo);
            for (int base = 0; base < scan_n; base += 256) {
                const int ci = base + tid;
                const uint32_t u = (ci < scan_n)
                    ? (cand_fits ? u_main.fb.cand_u[ci] : q4_float_to_ord_u32(scores[lo + ci]))
                    : 0u;
                const bool match = (ci < scan_n) && ((u & msk2) == pref2);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                if (match) {
                    const uint32_t bin = u & 0x3FFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&u_main.fb.hist10[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            q4_cluster_reduce_and_pick_1209<CL_N, 1024>(
                u_main.fb.hist10, my_rank, tid, s_k_rem, 0, 0x3FFu, pref2, msk2,
                s_warp_tot, s_win_warp, s_win_rem, s_prefix, s_mask, s_k_rem, s_done, s_win_cnt);
        }
    }

    // Deterministic ascending `0-ULP` fallback compaction across `[lo, hi)` partitions.
    const uint32_t thresh = s_prefix;
    const bool exact_done = (s_done != 0);
    const int rem_ties = s_k_rem;
    int t_gt = 0, t_eq = 0;
    for (int base = lo; base < hi; base += 1024) {
        const int i0 = base + tid * 4;
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (aligned4 && i0 + 3 < hi) {
            sv = *reinterpret_cast<const float4*>(scores + i0);
        } else {
            if (i0 + 0 < hi) sv.x = scores[i0 + 0];
            if (i0 + 1 < hi) sv.y = scores[i0 + 1];
            if (i0 + 2 < hi) sv.z = scores[i0 + 2];
            if (i0 + 3 < hi) sv.w = scores[i0 + 3];
        }
        const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = i0 + q;
            if (idx < hi) {
                const uint32_t u = q4_float_to_ord_u32(vals[q]);
                if (exact_done ? (u >= thresh) : (u > thresh)) ++t_gt;
                else if (!exact_done && (u == thresh)) ++t_eq;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t_gt += __shfl_down_sync(0xffffffffu, t_gt, off);
        t_eq += __shfl_down_sync(0xffffffffu, t_eq, off);
    }
    if (lane == 0) {
        s_w_gt[0][warp_id] = t_gt;
        s_w_eq[0][warp_id] = t_eq;
    }
    q4_cluster_sync_1209();
    if (tid == 0) {
        uint32_t mg = 0u, me = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mg += static_cast<uint32_t>(s_w_gt[0][w]);
            me += static_cast<uint32_t>(s_w_eq[0][w]);
        }
        #pragma unroll
        for (int p = 0; p < CL_N; ++p) {
            const uint32_t pr = static_cast<uint32_t>(p);
            q4_dsmem_st_u32_1209(&s_rank_gt[my_rank], my_rank, pr, mg);
            q4_dsmem_st_u32_1209(&s_rank_eq[my_rank], my_rank, pr, me);
        }
    }
    q4_cluster_sync_1209();

    int gt_prev = 0, eq_prev = 0;
    #pragma unroll
    for (int p = 0; p < CL_N; ++p) {
        if (p < static_cast<int>(my_rank)) {
            gt_prev += static_cast<int>(s_rank_gt[p]);
            eq_prev += static_cast<int>(s_rank_eq[p]);
        }
    }
    int buf = 0;
    if (gt_prev < 512) {
        for (int base = lo; base < hi; base += 1024) {
            const int i0 = base + tid * 4;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (aligned4 && i0 + 3 < hi) {
                sv = *reinterpret_cast<const float4*>(scores + i0);
            } else {
                if (i0 + 0 < hi) sv.x = scores[i0 + 0];
                if (i0 + 1 < hi) sv.y = scores[i0 + 1];
                if (i0 + 2 < hi) sv.z = scores[i0 + 2];
                if (i0 + 3 < hi) sv.w = scores[i0 + 3];
            }
            const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
            int my_gt = 0, my_eq = 0;
            uint32_t gt_m = 0u, eq_m = 0u;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = i0 + q;
                if (idx < hi) {
                    const uint32_t u = q4_float_to_ord_u32(vals[q]);
                    const bool is_gt = exact_done ? (u >= thresh) : (u > thresh);
                    const bool is_eq = (!exact_done) && (u == thresh);
                    if (is_gt) { gt_m |= (1u << q); ++my_gt; }
                    if (is_eq) { eq_m |= (1u << q); ++my_eq; }
                }
            }
            int w_gt = my_gt, w_eq = my_eq;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int ug = __shfl_up_sync(0xffffffffu, w_gt, off);
                const int ue = __shfl_up_sync(0xffffffffu, w_eq, off);
                if (lane >= off) { w_gt += ug; w_eq += ue; }
            }
            if (lane == 31) {
                s_w_gt[buf][warp_id] = w_gt;
                s_w_eq[buf][warp_id] = w_eq;
            }
            __syncthreads();
            int blk_gt_before = 0, blk_eq_before = 0, blk_gt_tot = 0, blk_eq_tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int g_w = s_w_gt[buf][w];
                const int e_w = s_w_eq[buf][w];
                if (w < warp_id) { blk_gt_before += g_w; blk_eq_before += e_w; }
                blk_gt_tot += g_w;
                blk_eq_tot += e_w;
            }
            int g_rank = gt_prev + blk_gt_before + w_gt - my_gt;
            int e_rank = eq_prev + blk_eq_before + w_eq - my_eq;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = i0 + q;
                if ((gt_m >> q) & 1u) {
                    const int prior_ties = (e_rank < rem_ties) ? e_rank : rem_ties;
                    const int pos_out = g_rank + prior_ties;
                    if (pos_out < 512) out_sel[pos_out] = idx;
                    ++g_rank;
                } else if ((eq_m >> q) & 1u) {
                    if (e_rank < rem_ties) {
                        const int pos_out = g_rank + e_rank;
                        if (pos_out < 512) out_sel[pos_out] = idx;
                    }
                    ++e_rank;
                }
            }
            gt_prev += blk_gt_tot;
            eq_prev += blk_eq_tot;
            buf ^= 1;
        }
    }
    q4_cluster_sync_1209();
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_select_top512_cluster_8(
    const float* scores_batch, int start_pos, int mask_stride, int32_t* __restrict__ sel_blocks_batch, const int* step_meta) {
    q4_pf_qsa_select_top512_cluster_impl<8>(scores_batch, start_pos, mask_stride, sel_blocks_batch, step_meta);
}
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_select_top512_cluster_4(
    const float* scores_batch, int start_pos, int mask_stride, int32_t* __restrict__ sel_blocks_batch, const int* step_meta) {
    q4_pf_qsa_select_top512_cluster_impl<4>(scores_batch, start_pos, mask_stride, sel_blocks_batch, step_meta);
}
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_select_top512_cluster_2(
    const float* scores_batch, int start_pos, int mask_stride, int32_t* __restrict__ sel_blocks_batch, const int* step_meta) {
    q4_pf_qsa_select_top512_cluster_impl<2>(scores_batch, start_pos, mask_stride, sel_blocks_batch, step_meta);
}
#endif

// ----------------------------------------------------------------------------
// P530-5a. Zero-Copy GDN Chunk-64 WY Prep with Fused On-The-Fly Value Causal Conv1d + SiLU!
// Halves `q4_pf_gdn_conv_norm` from `64` to `32` Q/K blocks (`-50%` CTAs & `-4.0 GB` Value DRAM round-trip!).
// Grid: `(32, n_chunks)`, Block: `128`.
// ----------------------------------------------------------------------------
template <bool RAGGED>
__device__ __forceinline__ void q4_pf_gdn_wy_prep_vconv_chunk64_body(
    const float* __restrict__ qkv_norm,         // [B, 8192] (Q, K normalized in 0..4095)
    const float* __restrict__ qkv_raw,          // [B, 8192] (raw V in 4096..8191!)
    const uint16_t* __restrict__ conv_w,        // [8192, 4] BF16
    const float* __restrict__ conv_state_lin,   // [4, 8192] (RAGGED == false)
    const uint64_t* __restrict__ conv_ptrs,     // [32] -> float[4, 8192] (RAGGED == true)
    const int4* __restrict__ slot_meta,         // [C] (RAGGED == true)
    const int4* __restrict__ chunk_meta,        // [total_chunks] (RAGGED == true)
    int32_t start_pos,
    const float* __restrict__ a_in,             // [B, 32]
    const float* __restrict__ b_in,             // [B, 32]
    const uint16_t* __restrict__ a_log,         // [32] BF16
    const uint16_t* __restrict__ dt_bias,       // [32] BF16
    int32_t b_count,
    uint32_t* __restrict__ wy_u_f16,
    uint32_t* __restrict__ wy_w_f16,
    uint32_t* __restrict__ wy_qd_f16,
    uint32_t* __restrict__ wy_ket_f16,
    uint32_t* __restrict__ wy_m_f16,
    float* __restrict__ wy_gend_f32) {
    q4_pdl_wait();
    __shared__ alignas(16) union {
        uint32_t k[64][68];                     // 17,408 B
        float inv_t[64][65];                    // 16,640 B
        struct {
            uint32_t t16[64][36];               //  9,216 B
            uint32_t rhs_t[64][36];             //  9,216 B
        } tc_wu;
    } smem_main;
    __shared__ alignas(16) union {
        float a_tri[32][65];                    //  8,320 B
        uint32_t q_half[32][68];                //  8,704 B (16B-aligned row stride for `ldmatrix`!)
    } smem_aux;
    __shared__ float smem_g_cum[64];
    __shared__ float smem_beta[64];
    __shared__ float smem_g_w0;

    const bool bf16_io = (b_count & 0x40000000) != 0;
    const int chunk_base = (b_count >> 18) & 0xFFFu;
    b_count &= 0x3FFFF;
    const int vh = static_cast<int>(blockIdx.x);
    const int kh = vh >> 1;
    const int chunk_idx = static_cast<int>(blockIdx.y);
    int t0, len, slot_row0, local_t0, sp_eff;
    const float* conv_state;
    if constexpr (RAGGED) {
        const int4 cm = chunk_meta[chunk_idx];
        const int4 sm = slot_meta[cm.x];
        t0 = cm.y;
        len = cm.z;
        local_t0 = cm.w;
        slot_row0 = sm.y;
        sp_eff = sm.w;
        conv_state = reinterpret_cast<const float*>(conv_ptrs[sm.x]);
    } else {
        t0 = (chunk_base + chunk_idx) * 64;
        len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        local_t0 = t0;
        slot_row0 = 0;
        sp_eff = start_pos;
        conv_state = conv_state_lin;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (len <= 0) {
        q4_pdl_trigger();
        return;
    }

    const float al = ptx_exp(bf16_to_f32(a_log[vh]));
    const float dtb = bf16_to_f32(dt_bias[vh]);

    // Vectorized Scalar-Decay Prefix Scan (#755 / Tessera #2973):
    // Warp 0 (0..31) and Warp 1 (32..63) compute 32-lane inclusive prefix sums in parallel
    // via 5 `__shfl_up_sync` steps instead of a 64-iteration serial thread-0 loop (`0-ULP` shared!).
    float ps_g = 0.0f;
    if (tid < 64) {
        float g = 0.0f, bt = 0.0f;
        if (tid < len) {
            const float a_raw = a_in[static_cast<size_t>(t0 + tid) * 32u + vh];
            const float b_raw = b_in[static_cast<size_t>(t0 + tid) * 32u + vh];
            g = -al * softplus_f32(a_raw + dtb);
            bt = sigmoid_f32(b_raw);
        }
        smem_beta[tid] = bt;
        ps_g = g;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, ps_g, off);
            if (lane >= off) ps_g += u;
        }
        if (warp_id == 0) {
            smem_g_cum[tid] = ps_g;
            if (lane == 31) smem_g_w0 = ps_g;
        }
    }
    __syncthreads();
    if (warp_id == 1) {
        ps_g += smem_g_w0;
        smem_g_cum[tid] = ps_g;
    }
    if (tid == len - 1) {
        wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh] = ptx_exp(ps_g);
    }
    __syncthreads();

    const float g_end = smem_g_cum[len - 1];
    const size_t slot64 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
    const size_t slot32 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;

    for (int r_base = 0; r_base < 64; r_base += 4) {
        const int r = r_base + warp_id;
        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < len) {
            if (bf16_io) {
                const uint16_t* row_b = reinterpret_cast<const uint16_t*>(qkv_norm) + static_cast<size_t>(t0 + r) * 4096u;
                const uint2 u2 = reinterpret_cast<const uint2*>(row_b + 2048u + kh * 128)[lane];
                kv4 = make_float4(
                    bf16_to_f32(u2.x & 0xFFFFu), bf16_to_f32(u2.x >> 16),
                    bf16_to_f32(u2.y & 0xFFFFu), bf16_to_f32(u2.y >> 16));
            } else {
                const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
                kv4 = reinterpret_cast<const float4*>(row_qkv + 2048u + kh * 128)[lane];
            }
        }
        smem_main.k[r][lane * 2 + 0] = q4_pack_f16x2(kv4.x, kv4.y);
        smem_main.k[r][lane * 2 + 1] = q4_pack_f16x2(kv4.z, kv4.w);
    }
    __syncthreads();

    if (tid < 64) {
        smem_aux.a_tri[0][tid] = (tid < len) ? ptx_exp(g_end - smem_g_cum[tid]) : 0.0f;
    }
    __syncthreads();
    {
        const int tp = lane;
        const int t_even = tp * 2;
        const int t_odd = tp * 2 + 1;
        const float exp_even = smem_aux.a_tri[0][t_even];
        const float exp_odd = smem_aux.a_tri[0][t_odd];
        #pragma unroll 4
        for (int d = warp_id; d < 128; d += 4) {
            const int pair_idx = d >> 1;
            const bool is_hi = (d & 1) != 0;
            const float2 p_even = q4_unpack_f16x2(smem_main.k[t_even][pair_idx]);
            const float2 p_odd = q4_unpack_f16x2(smem_main.k[t_odd][pair_idx]);
            const float ke0 = (t_even < len) ? ((is_hi ? p_even.y : p_even.x) * exp_even) : 0.0f;
            const float ke1 = (t_odd < len) ? ((is_hi ? p_odd.y : p_odd.x) * exp_odd) : 0.0f;
            wy_ket_f16[slot64 + static_cast<size_t>(d) * 32u + static_cast<size_t>(tp)] =
                q4_pack_f16x2(ke0, ke1);
        }
    }
    __syncthreads();

    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    for (int half_q = 0; half_q < 2; ++half_q) {
        const int r_half_base = half_q * 32;
        for (int r_loc = warp_id; r_loc < 32; r_loc += 4) {
            const int r = r_half_base + r_loc;
            float4 qv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < len) {
                if (bf16_io) {
                    const uint16_t* row_b = reinterpret_cast<const uint16_t*>(qkv_norm) + static_cast<size_t>(t0 + r) * 4096u;
                    const uint2 u2 = reinterpret_cast<const uint2*>(row_b + kh * 128)[lane];
                    qv4 = make_float4(
                        bf16_to_f32(u2.x & 0xFFFFu), bf16_to_f32(u2.x >> 16),
                        bf16_to_f32(u2.y & 0xFFFFu), bf16_to_f32(u2.y >> 16));
                } else {
                    const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
                    qv4 = reinterpret_cast<const float4*>(row_qkv + kh * 128)[lane];
                }
            }
            smem_aux.q_half[r_loc][lane * 2 + 0] = q4_pack_f16x2(qv4.x, qv4.y);
            smem_aux.q_half[r_loc][lane * 2 + 1] = q4_pack_f16x2(qv4.z, qv4.w);

            const float dec = (r < len) ? ptx_exp(smem_g_cum[r]) : 0.0f;
            wy_qd_f16[slot64 + static_cast<size_t>(r) * 64u + lane * 2 + 0] =
                q4_pack_f16x2(qv4.x * dec, qv4.y * dec);
            wy_qd_f16[slot64 + static_cast<size_t>(r) * 64u + lane * 2 + 1] =
                q4_pack_f16x2(qv4.z * dec, qv4.w * dec);
        }
        __syncthreads();

        const int q_tile_loc = (warp_id >> 1) * 16;
        const int col_half_nt = (warp_id & 1) * 4;
        #pragma unroll
        for (int nt_loc = 0; nt_loc < 4; ++nt_loc) {
            const int nt = col_half_nt + nt_loc;
            const int r0 = r_half_base + q_tile_loc + ar;
            const int r1 = r0 + 8;
            if (r_half_base + q_tile_loc + 15 < nt * 8) {
                wy_m_f16[slot32 + static_cast<size_t>(r0) * 32u + nt * 4 + kp_off] = 0u;
                wy_m_f16[slot32 + static_cast<size_t>(r1) * 32u + nt * 4 + kp_off] = 0u;
                continue;
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int ldm_ar = q_tile_loc + (lane & 15);
            const int ldm_br = nt * 8 + (lane & 7);
            const int ldm_ac_off = (lane >> 4) * 4;
            const int ldm_bc_off = ((lane >> 3) & 1) * 4;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                q4_ldmatrix_x4_b16(qa0, qa1, qa2, qa3, &smem_aux.q_half[ldm_ar][ks * 8 + ldm_ac_off]);
                q4_ldmatrix_x2_mxf4(kb0, kb1, &smem_main.k[ldm_br][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    qa0, qa1, qa2, qa3, kb0, kb1);
            }
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;
            const float m00 = (r0 < len && r0 >= c0) ? (ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f;
            const float m01 = (r0 < len && r0 >= c1) ? (ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f;
            const float m10 = (r1 < len && r1 >= c0) ? (ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f;
            const float m11 = (r1 < len && r1 >= c1) ? (ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f;
            wy_m_f16[slot32 + static_cast<size_t>(r0) * 32u + nt * 4 + kp_off] = q4_pack_f16x2(m00, m01);
            wy_m_f16[slot32 + static_cast<size_t>(r1) * 32u + nt * 4 + kp_off] = q4_pack_f16x2(m10, m11);
        }
        __syncthreads();
    }

    {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (row_base + 15 <= nt * 8) continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int ldm_ar = row_base + (lane & 15);
            const int ldm_br = nt * 8 + (lane & 7);
            const int ldm_ac_off = (lane >> 4) * 4;
            const int ldm_bc_off = ((lane >> 3) & 1) * 4;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ka0, ka1, ka2, ka3, kb0, kb1;
                q4_ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_main.k[ldm_ar][ks * 8 + ldm_ac_off]);
                q4_ldmatrix_x2_mxf4(kb0, kb1, &smem_main.k[ldm_br][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    ka0, ka1, ka2, ka3, kb0, kb1);
            }
            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;
            q4_wy_store_a_tri(smem_aux.a_tri, r0, c0, (r0 < len && r0 > c0) ? (smem_beta[r0] * ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r0, c1, (r0 < len && r0 > c1) ? (smem_beta[r0] * ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r1, c0, (r1 < len && r1 > c0) ? (smem_beta[r1] * ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r1, c1, (r1 < len && r1 > c1) ? (smem_beta[r1] * ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f);
        }
    }
    __syncthreads();

    // 4-warp parallel `16x16` block-substitution `(I + A)^{-1}` (`16` serial steps instead of `2,016`!)
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        smem_main.inv_t[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();
    if (lane < 16) {
        const int b_diag = warp_id * 16;
        const int col = b_diag + lane;
        for (int r_loc = 0; r_loc < 16; ++r_loc) {
            const int t = b_diag + r_loc;
            float val = 0.0f;
            if (col < len && t < len) {
                if (t == col) val = 1.0f;
                else if (t > col) {
                    float sum = 0.0f;
                    for (int s = col; s < t; ++s) {
                        sum = fmaf(-q4_wy_load_a_tri(smem_aux.a_tri, t, s), smem_main.inv_t[s][col], sum);
                    }
                    val = sum;
                }
            }
            smem_main.inv_t[t][col] = val;
        }
    }
    __syncthreads();

    __shared__ float smem_rhs[16][49]; // 3,136 B
    {
        const int r_loc = tid >> 3;    // 0..15 (`8` threads per row -> 8-way broadcast of `a_tri` & `inv_t`, `0` bank conflicts!)
        const int c_grp = tid & 7;     // 0..7
        #pragma unroll
        for (int blk = 1; blk < 4; ++blk) {
            const int r_base = blk * 16;
            const int c_lim = blk * 16;
            const int t = r_base + r_loc;
            float rhs_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (t < len) {
                for (int s = 0; s < c_lim; ++s) {
                    const float neg_a = -q4_wy_load_a_tri(smem_aux.a_tri, t, s);
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) {
                        const int col = c_grp + j * 8;
                        if (col < c_lim && col < len && s >= col) {
                            rhs_acc[j] = fmaf(neg_a, smem_main.inv_t[s][col], rhs_acc[j]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = c_grp + j * 8;
                if (col < c_lim) {
                    smem_rhs[r_loc][col] = rhs_acc[j];
                }
            }
            __syncthreads();

            float out_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (t < len) {
                for (int k = 0; k <= r_loc; ++k) {
                    const float inv_tk = smem_main.inv_t[t][r_base + k];
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) {
                        const int col = c_grp + j * 8;
                        if (col < c_lim && col < len) {
                            out_acc[j] = fmaf(inv_tk, smem_rhs[k][col], out_acc[j]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = c_grp + j * 8;
                if (col < c_lim) {
                    smem_main.inv_t[t][col] = out_acc[j];
                }
            }
            __syncthreads();
        }
    }

    uint32_t t16_reg[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 128 + tid;
        const int r = idx >> 5;
        const int cp = idx & 31;
        t16_reg[p] = q4_pack_f16x2(smem_main.inv_t[r][cp * 2], smem_main.inv_t[r][cp * 2 + 1]);
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 128 + tid;
        smem_main.tc_wu.t16[idx >> 5][idx & 31] = t16_reg[p];
    }
    __syncthreads();

    auto load_raw_pair = [&](int row, int ch0) __attribute__((always_inline)) -> float2 {
        if (bf16_io) {
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint16_t*>(qkv_raw) + static_cast<size_t>(row) * 8192u + ch0);
            return make_float2(bf16_to_f32(pk & 0xFFFFu), bf16_to_f32(pk >> 16));
        }
        return *reinterpret_cast<const float2*>(qkv_raw + static_cast<size_t>(row) * 8192u + ch0);
    };
    auto load_qknorm_pair = [&](int row, int ch0) __attribute__((always_inline)) -> float2 {
        if (bf16_io) {
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint16_t*>(qkv_norm) + static_cast<size_t>(row) * 4096u + ch0);
            return make_float2(bf16_to_f32(pk & 0xFFFFu), bf16_to_f32(pk >> 16));
        }
        return *reinterpret_cast<const float2*>(qkv_norm + static_cast<size_t>(row) * 8192u + ch0);
    };
    auto load_v_tap = [&](int local_tap, int ch0) __attribute__((always_inline)) -> float2 {
        return (local_tap >= 0)
            ? load_raw_pair(slot_row0 + local_tap, ch0)
            : *reinterpret_cast<const float2*>(conv_state + static_cast<size_t>((sp_eff + local_tap + 4) & 3) * 8192u + ch0);
    };

    auto run_tc_wu = [&](bool is_u, uint32_t* dst_f16) __attribute__((always_inline)) {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0_half = d_half * 64;
            const int c0_lane = lane * 2;
            if (is_u) {
                const int ch0 = 4096 + vh * 128 + d0_half + c0_lane;
                const uint4 cw4 = *reinterpret_cast<const uint4*>(conv_w + ch0 * 4);
                const float wx0 = bf16_to_f32(cw4.x & 0xFFFFu), wx1 = bf16_to_f32(cw4.x >> 16);
                const float wx2 = bf16_to_f32(cw4.y & 0xFFFFu), wx3 = bf16_to_f32(cw4.y >> 16);
                const float wy0 = bf16_to_f32(cw4.z & 0xFFFFu), wy1 = bf16_to_f32(cw4.z >> 16);
                const float wy2 = bf16_to_f32(cw4.w & 0xFFFFu), wy3 = bf16_to_f32(cw4.w >> 16);
                float2 c0 = make_float2(0.0f, 0.0f);
                float2 c1 = make_float2(0.0f, 0.0f);
                float2 c2 = make_float2(0.0f, 0.0f);
                if (row_base < len) {
                    const int loc_base = local_t0 + row_base;
                    c0 = load_v_tap(loc_base - 3, ch0);
                    c1 = load_v_tap(loc_base - 2, ch0);
                    c2 = load_v_tap(loc_base - 1, ch0);
                }
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const int tp = warp_id * 8 + step;
                    const int r_even = tp * 2;
                    const int r_odd = r_even + 1;
                    float2 ve = make_float2(0.0f, 0.0f);
                    float2 vo = make_float2(0.0f, 0.0f);
                    float2 x_e = make_float2(0.0f, 0.0f);
                    if (r_even < len) {
                        x_e = load_raw_pair(t0 + r_even, ch0);
                        const float sc_e = smem_beta[r_even];
                        ve.x = silu_f32(c0.x * wx0 + c1.x * wx1 + c2.x * wx2 + x_e.x * wx3) * sc_e;
                        ve.y = silu_f32(c0.y * wy0 + c1.y * wy1 + c2.y * wy2 + x_e.y * wy3) * sc_e;
                    }
                    if (r_odd < len) {
                        const float2 x_o = load_raw_pair(t0 + r_odd, ch0);
                        const float sc_o = smem_beta[r_odd];
                        vo.x = silu_f32(c1.x * wx0 + c2.x * wx1 + x_e.x * wx2 + x_o.x * wx3) * sc_o;
                        vo.y = silu_f32(c1.y * wy0 + c2.y * wy1 + x_e.y * wy2 + x_o.y * wy3) * sc_o;
                        c0 = c2;
                        c1 = x_e;
                        c2 = x_o;
                    }
                    smem_main.tc_wu.rhs_t[c0_lane + 0][tp] = q4_pack_f16x2(ve.x, vo.x);
                    smem_main.tc_wu.rhs_t[c0_lane + 1][tp] = q4_pack_f16x2(ve.y, vo.y);
                }
            } else {
                const int ch0 = 2048 + kh * 128 + d0_half + c0_lane;
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const int tp = step * 4 + warp_id;
                    const int r_even = tp * 2;
                    const int r_odd = r_even + 1;
                    float2 ve = make_float2(0.0f, 0.0f);
                    float2 vo = make_float2(0.0f, 0.0f);
                    if (r_even < len) {
                        const float sc_e = smem_beta[r_even] * ptx_exp(smem_g_cum[r_even]);
                        const float2 raw_e = load_qknorm_pair(t0 + r_even, ch0);
                        ve = make_float2(raw_e.x * sc_e, raw_e.y * sc_e);
                    }
                    if (r_odd < len) {
                        const float sc_o = smem_beta[r_odd] * ptx_exp(smem_g_cum[r_odd]);
                        const float2 raw_o = load_qknorm_pair(t0 + r_odd, ch0);
                        vo = make_float2(raw_o.x * sc_o, raw_o.y * sc_o);
                    }
                    smem_main.tc_wu.rhs_t[c0_lane + 0][tp] = q4_pack_f16x2(ve.x, vo.x);
                    smem_main.tc_wu.rhs_t[c0_lane + 1][tp] = q4_pack_f16x2(ve.y, vo.y);
                }
            }
            __syncthreads();

            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int ldm_ar = row_base + (lane & 15);
                const int ldm_br = nt * 8 + (lane & 7);
                const int ldm_ac_off = (lane >> 4) * 4;
                const int ldm_bc_off = ((lane >> 3) & 1) * 4;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks > warp_id) break;
                    uint32_t ta0, ta1, ta2, ta3, rb0, rb1;
                    q4_ldmatrix_x4_b16(ta0, ta1, ta2, ta3, &smem_main.tc_wu.t16[ldm_ar][ks * 8 + ldm_ac_off]);
                    q4_ldmatrix_x2_mxf4(rb0, rb1, &smem_main.tc_wu.rhs_t[ldm_br][ks * 8 + ldm_bc_off]);
                    q4_mma_m16n8k16_f16(
                        acc[0], acc[1], acc[2], acc[3],
                        ta0, ta1, ta2, ta3, rb0, rb1);
                }
                const int pair_out = d_half * 32 + nt * 4 + kp_off;
                dst_f16[slot64 + static_cast<size_t>(r0) * 64u + pair_out] =
                    q4_pack_f16x2((r0 < len) ? acc[0] : 0.0f, (r0 < len) ? acc[1] : 0.0f);
                dst_f16[slot64 + static_cast<size_t>(r1) * 64u + pair_out] =
                    q4_pack_f16x2((r1 < len) ? acc[2] : 0.0f, (r1 < len) ? acc[3] : 0.0f);
            }
            __syncthreads();
        }
    };
    run_tc_wu(false, wy_w_f16);
    run_tc_wu(true, wy_u_f16);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_gdn_wy_prep_vconv_chunk64(
    const float* __restrict__ qkv_norm,
    const float* __restrict__ qkv_raw,
    const uint16_t* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    int32_t start_pos,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    int32_t b_count,
    uint32_t* __restrict__ wy_u_f16,
    uint32_t* __restrict__ wy_w_f16,
    uint32_t* __restrict__ wy_qd_f16,
    uint32_t* __restrict__ wy_ket_f16,
    uint32_t* __restrict__ wy_m_f16,
    float* __restrict__ wy_gend_f32) {
    q4_pf_gdn_wy_prep_vconv_chunk64_body<false>(
        qkv_norm, qkv_raw, conv_w, conv_state, nullptr, nullptr, nullptr, start_pos,
        a_in, b_in, a_log, dt_bias, b_count, wy_u_f16, wy_w_f16, wy_qd_f16, wy_ket_f16, wy_m_f16, wy_gend_f32);
}

// Issue #755: Ragged Multi-Slot (`C = 2..32`) Vectorized Scalar-Decay Chunk-64 WY Prep (FP16 TC, `Grid = (32, total_chunks)`).
extern "C" __global__ void __launch_bounds__(128, 3) q4_ms_gdn_wy_ragged_prep(
    const float* __restrict__ qkv_norm,
    const float* __restrict__ qkv_raw,
    const uint16_t* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_ptrs,
    const int4* __restrict__ slot_meta,
    const int4* __restrict__ chunk_meta,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    int32_t flags,
    uint32_t* __restrict__ wy_u_f16,
    uint32_t* __restrict__ wy_w_f16,
    uint32_t* __restrict__ wy_qd_f16,
    uint32_t* __restrict__ wy_ket_f16,
    uint32_t* __restrict__ wy_m_f16,
    float* __restrict__ wy_gend_f32) {
    q4_pf_gdn_wy_prep_vconv_chunk64_body<true>(
        qkv_norm, qkv_raw, conv_w, nullptr, conv_ptrs, slot_meta, chunk_meta, 0,
        a_in, b_in, a_log, dt_bias, flags, wy_u_f16, wy_w_f16, wy_qd_f16, wy_ket_f16, wy_m_f16, wy_gend_f32);
}

// ----------------------------------------------------------------------------
// P530-5b. `96`-CTA Uniform `1 CTA/SM` (`3` CTAs/head x `6` warps = `48` dv cols/CTA,
// `45,824 B = 44.75 KiB <= 48 KiB` SMEM -> `64 KiB` L1 intact, `-50%` bottleneck SM DRAM reads!)
// Double-Buffered Ping-Pong XOR-Swizzled `smem_a[2]` Chunkwise-64 WY Tensor Core GDN Scan (`0-ULP` identical!).
// Grid: `(96, 1)` (single-slot) or `(96, C)` (ragged `#755`), Block: `192`.
// ----------------------------------------------------------------------------
template <bool RAGGED>
__device__ __forceinline__ void q4_pf_gdn_wy_scan_128cta_chunk64_body(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f16,
    const uint32_t* __restrict__ wy_qd_f16,
    const uint32_t* __restrict__ wy_ket_f16,
    const uint32_t* __restrict__ wy_m_f16,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state_lin,
    const uint64_t* __restrict__ ssm_ptrs,
    const int4* __restrict__ slot_meta,
    const int2* __restrict__ slot_chunks,
    const int4* __restrict__ chunk_meta,
    float* __restrict__ o_raw_batch) {
    q4_pdl_wait();
    __shared__ alignas(16) union {
        uint32_t mat64x128[64][64];             // 16,384 B (XOR-swizzled!)
        uint32_t ket[128][32];                  // 16,384 B (XOR-swizzled!)
    } smem_a[2];                                // 32,768 B (ping-pong!)
    __shared__ alignas(16) union {
        uint32_t m64x64[64][36];                //  9,216 B
        uint32_t sb[6][8][68];                  // 13,056 B
    } smem_aux;                                 // `45,824 B = 44.75 KiB <= 48 KiB` -> `1 CTA/SM`, `64 KiB` L1!

    const bool bf16_io = (b_count & 0x40000000) != 0;
    const int chunk_base = (b_count >> 18) & 0xFFFu;
    b_count &= 0x3FFFF;
    const int vh = static_cast<int>(blockIdx.x) / 3;        // 0..31
    const int dv_s = static_cast<int>(blockIdx.x) - vh * 3; // 0..2
    const int tid = static_cast<int>(threadIdx.x);          // 0..191
    const int warp_id = tid >> 5;                           // 0..5
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    const int raw_dv_base = (dv_s * 6 + warp_id) * 8;
    const bool active_w = (raw_dv_base < 128);
    const int dv_warp_base = active_w ? raw_dv_base : 0;

    int c0_slot = 0;
    int nc_slot = n_chunks;
    float* ssm_state = ssm_state_lin;
    if constexpr (RAGGED) {
        const int s = static_cast<int>(blockIdx.y);
        const int4 sm = slot_meta[s];
        const int2 sc = slot_chunks[s];
        c0_slot = sc.x;
        nc_slot = sc.y;
        ssm_state = reinterpret_cast<float*>(ssm_ptrs[sm.x]);
    }
    float* S_vh = ssm_state + static_cast<size_t>(vh) * 16384u;
    float s_acc[8][4];
    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        const int c0 = dv_warp_base + kp_off * 2;
        s_acc[mr][0] = active_w ? S_vh[(c0 + 0) * 128 + r0] : 0.0f;
        s_acc[mr][1] = active_w ? S_vh[(c0 + 1) * 128 + r0] : 0.0f;
        s_acc[mr][2] = active_w ? S_vh[(c0 + 0) * 128 + r1] : 0.0f;
        s_acc[mr][3] = active_w ? S_vh[(c0 + 1) * 128 + r1] : 0.0f;
    }

    auto async_load_64x128 = [&](int buf, const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            const int i = tid + s * 192; // 0..1023 (`64` rows x `16` uint4)
            if (i < 1024) {
                const int r = i >> 4;
                const int c16 = (i & 15) ^ (r & 7);
                q4_cp_async_16B(&smem_a[buf].mat64x128[r][c16 * 4], src4 + i);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto async_load_m64x64 = [&](const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int i = tid + s * 192; // 0..511 (`64` rows x `8` uint4)
            if (i < 512) {
                q4_cp_async_16B(&smem_aux.m64x64[i >> 3][(i & 7) * 4], src4 + i);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto async_load_ket = [&](int buf, const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            const int i = tid + s * 192; // 0..1023 (`128` rows x `8` uint4)
            if (i < 1024) {
                const int r = i >> 3;
                const int c8 = (i & 7) ^ (r & 7);
                q4_cp_async_16B(&smem_a[buf].ket[r][c8 * 4], src4 + i);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (nc_slot > 0) {
        const size_t first_slot64 = (static_cast<size_t>(c0_slot) * 32u + static_cast<size_t>(vh)) * 4096u;
        async_load_64x128(0, wy_w_f16 + first_slot64);
    }

    for (int ci = 0; ci < nc_slot; ++ci) {
        const int chunk_idx = c0_slot + ci;
        int t0, len;
        if constexpr (RAGGED) {
            const int4 cm = chunk_meta[chunk_idx];
            t0 = cm.y;
            len = cm.z;
        } else {
            t0 = (chunk_base + chunk_idx) * 64;
            len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        }
        const size_t slot64 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
        const size_t slot32 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;

        // 1. Wait `W[chunk]` in `smem_a[0]`, pack `S -> smem_aux.sb`, and prefetch `Qd[chunk]` into `smem_a[1]`!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int col0 = kp_off * 2;
            const int col1 = col0 + 1;
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][0], 4);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][1], 4);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][2], 4);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][3], 4);
            if ((ar & 1) == 0) {
                const int dk_p0 = mr * 8 + (ar >> 1);
                const int dk_p1 = dk_p0 + 4;
                smem_aux.sb[warp_id][col0][dk_p0] = q4_pack_f16x2(s_acc[mr][0], p0);
                smem_aux.sb[warp_id][col1][dk_p0] = q4_pack_f16x2(s_acc[mr][1], p1);
                smem_aux.sb[warp_id][col0][dk_p1] = q4_pack_f16x2(s_acc[mr][2], p2);
                smem_aux.sb[warp_id][col1][dk_p1] = q4_pack_f16x2(s_acc[mr][3], p3);
            }
        }
        __syncthreads();
        async_load_64x128(1, wy_qd_f16 + slot64);

        float delta_acc[4][4];
        const uint32_t* u_src = wy_u_f16 + slot64;
        const int ldm_ac_off = (lane >> 4) * 4;
        const int ldm_ac_c16 = lane >> 4;
        const int ldm_bc_off = ((lane >> 3) & 1) * 4;
        const int ldm_bc_c8 = (lane >> 3) & 1;
        const int ldm_sb_r = lane & 7;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            const int ldm_ar = tm * 16 + (lane & 15);
            const int pair_c = (dv_warp_base >> 1) + kp_off;
            const float2 u0 = q4_unpack_f16x2(u_src[r0 * 64 + pair_c]);
            const float2 u1 = q4_unpack_f16x2(u_src[r1 * 64 + pair_c]);
            float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t wa0, wa1, wa2, wa3, sb0, sb1;
                const int w_c16 = (ks * 2 + ldm_ac_c16) ^ (ldm_ar & 7);
                q4_ldmatrix_x4_b16(wa0, wa1, wa2, wa3, &smem_a[0].mat64x128[ldm_ar][w_c16 * 4]);
                q4_ldmatrix_x2_mxf4(sb0, sb1, &smem_aux.sb[warp_id][ldm_sb_r][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k16_f16(
                    ws[0], ws[1], ws[2], ws[3],
                    wa0, wa1, wa2, wa3, sb0, sb1);
            }
            delta_acc[tm][0] = (r0 < len) ? (u0.x - ws[0]) : 0.0f;
            delta_acc[tm][1] = (r0 < len) ? (u0.y - ws[1]) : 0.0f;
            delta_acc[tm][2] = (r1 < len) ? (u1.x - ws[2]) : 0.0f;
            delta_acc[tm][3] = (r1 < len) ? (u1.y - ws[3]) : 0.0f;
        }

        // 2. Wait `Qd[chunk]` in `smem_a[1]`, prefetch `Ket[chunk]` into `smem_a[0]`, compute `o_acc = Qd * S`!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();
        async_load_ket(0, wy_ket_f16 + slot64);

        float o_acc[4][4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int ldm_ar = tm * 16 + (lane & 15);
            o_acc[tm][0] = o_acc[tm][1] = o_acc[tm][2] = o_acc[tm][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0, qa1, qa2, qa3, sb0, sb1;
                const int q_c16 = (ks * 2 + ldm_ac_c16) ^ (ldm_ar & 7);
                q4_ldmatrix_x4_b16(qa0, qa1, qa2, qa3, &smem_a[1].mat64x128[ldm_ar][q_c16 * 4]);
                q4_ldmatrix_x2_mxf4(sb0, sb1, &smem_aux.sb[warp_id][ldm_sb_r][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k16_f16(
                    o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3],
                    qa0, qa1, qa2, qa3, sb0, sb1);
            }
        }
        __syncthreads();

        // 3. Load `M[chunk]` into `smem_aux.m64x64` + pack `delta` into `smem_a[1].mat64x128` (swizzled!), compute `o_acc += M * delta`!
        async_load_m64x64(wy_m_f16 + slot32);
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int col0 = kp_off * 2;
            const int col1 = col0 + 1;
            const int dr0 = warp_id * 8 + col0;
            const int dr1 = warp_id * 8 + col1;
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][0], 4);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][1], 4);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][2], 4);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][3], 4);
            if ((ar & 1) == 0) {
                const int tp0 = tm * 8 + (ar >> 1);
                const int tp1 = tp0 + 4;
                const int c0_s0 = ((tp0 >> 2) ^ (dr0 & 7)) * 4 + (tp0 & 3);
                const int c1_s0 = ((tp0 >> 2) ^ (dr1 & 7)) * 4 + (tp0 & 3);
                const int c0_s1 = ((tp1 >> 2) ^ (dr0 & 7)) * 4 + (tp1 & 3);
                const int c1_s1 = ((tp1 >> 2) ^ (dr1 & 7)) * 4 + (tp1 & 3);
                smem_a[1].mat64x128[dr0][c0_s0] = q4_pack_f16x2(delta_acc[tm][0], p0);
                smem_a[1].mat64x128[dr1][c1_s0] = q4_pack_f16x2(delta_acc[tm][1], p1);
                smem_a[1].mat64x128[dr0][c0_s1] = q4_pack_f16x2(delta_acc[tm][2], p2);
                smem_a[1].mat64x128[dr1][c1_s1] = q4_pack_f16x2(delta_acc[tm][3], p3);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        const int ldm_dr = warp_id * 8 + ldm_sb_r;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            const int ldm_ar = tm * 16 + (lane & 15);
            #pragma unroll
            for (int ks = 0; ks <= tm; ++ks) {
                uint32_t ma0, ma1, ma2, ma3, db0, db1;
                const int d_c8 = (ks * 2 + ldm_bc_c8) ^ (ldm_dr & 7);
                q4_ldmatrix_x4_b16(ma0, ma1, ma2, ma3, &smem_aux.m64x64[ldm_ar][ks * 8 + ldm_ac_off]);
                q4_ldmatrix_x2_mxf4(db0, db1, &smem_a[1].mat64x128[ldm_dr][d_c8 * 4]);
                q4_mma_m16n8k16_f16(
                    o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3],
                    ma0, ma1, ma2, ma3, db0, db1);
            }
            const int c0 = dv_warp_base + kp_off * 2;
            if (active_w && r0 < len) {
                if (bf16_io) {
                    *reinterpret_cast<uint32_t*>(
                        reinterpret_cast<uint16_t*>(o_raw_batch) + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                        q4_pack_bf16x2(o_acc[tm][0], o_acc[tm][1]);
                } else {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][0], o_acc[tm][1]);
                }
            }
            if (active_w && r1 < len) {
                if (bf16_io) {
                    *reinterpret_cast<uint32_t*>(
                        reinterpret_cast<uint16_t*>(o_raw_batch) + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                        q4_pack_bf16x2(o_acc[tm][2], o_acc[tm][3]);
                } else {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][2], o_acc[tm][3]);
                }
            }
        }

        const float g_end_exp = wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh];
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            s_acc[mr][0] *= g_end_exp;
            s_acc[mr][1] *= g_end_exp;
            s_acc[mr][2] *= g_end_exp;
            s_acc[mr][3] *= g_end_exp;
        }

        // 4. `Ket[chunk]` is already ready in `smem_a[0]`! Update `S += Ket * delta`, then prefetch `W[chunk + 1]` into `smem_a[0]`!
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int ldm_ar = mr * 16 + (lane & 15);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t ka0, ka1, ka2, ka3, db0, db1;
                const int k_c8 = (ks * 2 + ldm_ac_c16) ^ (ldm_ar & 7);
                const int d_c8 = (ks * 2 + ldm_bc_c8) ^ (ldm_dr & 7);
                q4_ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_a[0].ket[ldm_ar][k_c8 * 4]);
                q4_ldmatrix_x2_mxf4(db0, db1, &smem_a[1].mat64x128[ldm_dr][d_c8 * 4]);
                q4_mma_m16n8k16_f16(
                    s_acc[mr][0], s_acc[mr][1], s_acc[mr][2], s_acc[mr][3],
                    ka0, ka1, ka2, ka3, db0, db1);
            }
        }
        __syncthreads();
        if (ci + 1 < nc_slot) {
            const size_t nxt_slot64 = (static_cast<size_t>(chunk_idx + 1) * 32u + static_cast<size_t>(vh)) * 4096u;
            async_load_64x128(0, wy_w_f16 + nxt_slot64);
        }
    }

    q4_pdl_trigger();
    if (active_w) {
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int r0 = mr * 16 + ar;
            const int r1 = r0 + 8;
            const int c0 = dv_warp_base + kp_off * 2;
            S_vh[(c0 + 0) * 128 + r0] = s_acc[mr][0];
            S_vh[(c0 + 1) * 128 + r0] = s_acc[mr][1];
            S_vh[(c0 + 0) * 128 + r1] = s_acc[mr][2];
            S_vh[(c0 + 1) * 128 + r1] = s_acc[mr][3];
        }
    }
}

extern "C" __global__ void __launch_bounds__(192, 1) q4_pf_gdn_wy_scan_128cta_chunk64(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f16,
    const uint32_t* __restrict__ wy_qd_f16,
    const uint32_t* __restrict__ wy_ket_f16,
    const uint32_t* __restrict__ wy_m_f16,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state,
    float* __restrict__ o_raw_batch) {
    q4_pf_gdn_wy_scan_128cta_chunk64_body<false>(
        wy_u_f16, wy_w_f16, wy_qd_f16, wy_ket_f16, wy_m_f16, wy_gend_f32,
        b_count, n_chunks, ssm_state, nullptr, nullptr, nullptr, nullptr, o_raw_batch);
}

// Lean v3.1.0 (`Nsys -> cuda-xray -> LowRustIR plan_q4_gdn_wy_scan_v310_packed_ir`):
// 128-CTA (`32 vh x 4 dv_s`), `Block = 128` (`4` warps/CTA, `0` wasted warps!), `41,984 B` SMEM
// (`2 CTAs/SM = 86,016 B <= 100 KiB`), `REG <= 255`, `STACK: 0`, `LOCAL: 0`, `100% 0-ULP` identical
// to `q4_pf_gdn_wy_scan_128cta_chunk64`. Collapses `2 -> 1` wave on `64 <= sm_count < 96`
// (`RTX PRO 4500 82 SMs`, `RTX 5080 84 SMs`, `RTX 5070 Ti 70 SMs`) and `3 -> 2` on `36 SMs`!
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_gdn_wy_scan_128cta_b128(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f16,
    const uint32_t* __restrict__ wy_qd_f16,
    const uint32_t* __restrict__ wy_ket_f16,
    const uint32_t* __restrict__ wy_m_f16,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state_lin,
    float* __restrict__ o_raw_batch) {
    q4_pdl_wait();
    __shared__ alignas(16) union {
        uint32_t mat64x128[64][64];             // 16,384 B (XOR-swizzled)
        uint32_t ket[128][32];                  // 16,384 B (XOR-swizzled)
    } smem_a[2];                                // 32,768 B (ping-pong)
    __shared__ alignas(16) union {
        uint32_t m64x64[64][36];                //  9,216 B
        uint32_t sb[4][8][68];                  //  8,704 B (`<= 9,216 B`)
    } smem_aux;                                 // `41,984 B` -> `2 CTAs/SM` (`86,016 B <= 100 KiB`)

    const bool bf16_io = (b_count & 0x40000000) != 0;
    const int chunk_base = (b_count >> 18) & 0xFFFu;
    b_count &= 0x3FFFF;
    const int vh = static_cast<int>(blockIdx.x) >> 2;       // 0..31
    const int dv_s = static_cast<int>(blockIdx.x) & 3;      // 0..3
    const int tid = static_cast<int>(threadIdx.x);          // 0..127
    const int warp_id = tid >> 5;                           // 0..3
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    const int dv_warp_base = (dv_s * 4 + warp_id) * 8;      // 0..120 (100% active)

    float* S_vh = ssm_state_lin + static_cast<size_t>(vh) * 16384u;
    float s_acc[8][4];
    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        const int c0 = dv_warp_base + kp_off * 2;
        s_acc[mr][0] = S_vh[(c0 + 0) * 128 + r0];
        s_acc[mr][1] = S_vh[(c0 + 1) * 128 + r0];
        s_acc[mr][2] = S_vh[(c0 + 0) * 128 + r1];
        s_acc[mr][3] = S_vh[(c0 + 1) * 128 + r1];
    }

    auto async_load_64x128 = [&](int buf, const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int i = tid + s * 128; // exact 1024 uint4 (zero branch)
            const int r = i >> 4;
            const int c16 = (i & 15) ^ (r & 7);
            q4_cp_async_16B(&smem_a[buf].mat64x128[r][c16 * 4], src4 + i);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto async_load_m64x64 = [&](const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 128; // exact 512 uint4 (zero branch)
            q4_cp_async_16B(&smem_aux.m64x64[i >> 3][(i & 7) * 4], src4 + i);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto async_load_ket = [&](int buf, const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int i = tid + s * 128; // exact 1024 uint4 (zero branch)
            const int r = i >> 3;
            const int c8 = (i & 7) ^ (r & 7);
            q4_cp_async_16B(&smem_a[buf].ket[r][c8 * 4], src4 + i);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (n_chunks > 0) {
        const size_t first_slot64 = static_cast<size_t>(vh) * 4096u;
        async_load_64x128(0, wy_w_f16 + first_slot64);
    }

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int t0 = (chunk_base + ci) * 64;
        const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        const size_t slot64 = (static_cast<size_t>(ci) * 32u + static_cast<size_t>(vh)) * 4096u;
        const size_t slot32 = (static_cast<size_t>(ci) * 32u + static_cast<size_t>(vh)) * 2048u;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int col0 = kp_off * 2;
            const int col1 = col0 + 1;
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][0], 4);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][1], 4);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][2], 4);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][3], 4);
            if ((ar & 1) == 0) {
                const int dk_p0 = mr * 8 + (ar >> 1);
                const int dk_p1 = dk_p0 + 4;
                smem_aux.sb[warp_id][col0][dk_p0] = q4_pack_f16x2(s_acc[mr][0], p0);
                smem_aux.sb[warp_id][col1][dk_p0] = q4_pack_f16x2(s_acc[mr][1], p1);
                smem_aux.sb[warp_id][col0][dk_p1] = q4_pack_f16x2(s_acc[mr][2], p2);
                smem_aux.sb[warp_id][col1][dk_p1] = q4_pack_f16x2(s_acc[mr][3], p3);
            }
        }
        __syncthreads();
        async_load_64x128(1, wy_qd_f16 + slot64);

        float delta_acc[4][4];
        const uint32_t* u_src = wy_u_f16 + slot64;
        const int ldm_ac_off = (lane >> 4) * 4;
        const int ldm_ac_c16 = lane >> 4;
        const int ldm_bc_off = ((lane >> 3) & 1) * 4;
        const int ldm_bc_c8 = (lane >> 3) & 1;
        const int ldm_sb_r = lane & 7;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            const int ldm_ar = tm * 16 + (lane & 15);
            const int pair_c = (dv_warp_base >> 1) + kp_off;
            const float2 u0 = q4_unpack_f16x2(u_src[r0 * 64 + pair_c]);
            const float2 u1 = q4_unpack_f16x2(u_src[r1 * 64 + pair_c]);
            float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t wa0, wa1, wa2, wa3, sb0, sb1;
                const int w_c16 = (ks * 2 + ldm_ac_c16) ^ (ldm_ar & 7);
                q4_ldmatrix_x4_b16(wa0, wa1, wa2, wa3, &smem_a[0].mat64x128[ldm_ar][w_c16 * 4]);
                q4_ldmatrix_x2_mxf4(sb0, sb1, &smem_aux.sb[warp_id][ldm_sb_r][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k16_f16(ws[0], ws[1], ws[2], ws[3], wa0, wa1, wa2, wa3, sb0, sb1);
            }
            delta_acc[tm][0] = (r0 < len) ? (u0.x - ws[0]) : 0.0f;
            delta_acc[tm][1] = (r0 < len) ? (u0.y - ws[1]) : 0.0f;
            delta_acc[tm][2] = (r1 < len) ? (u1.x - ws[2]) : 0.0f;
            delta_acc[tm][3] = (r1 < len) ? (u1.y - ws[3]) : 0.0f;
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();
        async_load_ket(0, wy_ket_f16 + slot64);

        float o_acc[4][4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int ldm_ar = tm * 16 + (lane & 15);
            o_acc[tm][0] = o_acc[tm][1] = o_acc[tm][2] = o_acc[tm][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0, qa1, qa2, qa3, sb0, sb1;
                const int q_c16 = (ks * 2 + ldm_ac_c16) ^ (ldm_ar & 7);
                q4_ldmatrix_x4_b16(qa0, qa1, qa2, qa3, &smem_a[1].mat64x128[ldm_ar][q_c16 * 4]);
                q4_ldmatrix_x2_mxf4(sb0, sb1, &smem_aux.sb[warp_id][ldm_sb_r][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k16_f16(
                    o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3],
                    qa0, qa1, qa2, qa3, sb0, sb1);
            }
        }
        __syncthreads();

        async_load_m64x64(wy_m_f16 + slot32);
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int col0 = kp_off * 2;
            const int col1 = col0 + 1;
            const int dr0 = warp_id * 8 + col0;
            const int dr1 = warp_id * 8 + col1;
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][0], 4);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][1], 4);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][2], 4);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][3], 4);
            if ((ar & 1) == 0) {
                const int tp0 = tm * 8 + (ar >> 1);
                const int tp1 = tp0 + 4;
                const int c0_s0 = ((tp0 >> 2) ^ (dr0 & 7)) * 4 + (tp0 & 3);
                const int c1_s0 = ((tp0 >> 2) ^ (dr1 & 7)) * 4 + (tp0 & 3);
                const int c0_s1 = ((tp1 >> 2) ^ (dr0 & 7)) * 4 + (tp1 & 3);
                const int c1_s1 = ((tp1 >> 2) ^ (dr1 & 7)) * 4 + (tp1 & 3);
                smem_a[1].mat64x128[dr0][c0_s0] = q4_pack_f16x2(delta_acc[tm][0], p0);
                smem_a[1].mat64x128[dr1][c1_s0] = q4_pack_f16x2(delta_acc[tm][1], p1);
                smem_a[1].mat64x128[dr0][c0_s1] = q4_pack_f16x2(delta_acc[tm][2], p2);
                smem_a[1].mat64x128[dr1][c1_s1] = q4_pack_f16x2(delta_acc[tm][3], p3);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        const int ldm_dr = warp_id * 8 + ldm_sb_r;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            const int ldm_ar = tm * 16 + (lane & 15);
            #pragma unroll
            for (int ks = 0; ks <= tm; ++ks) {
                uint32_t ma0, ma1, ma2, ma3, db0, db1;
                const int d_c8 = (ks * 2 + ldm_bc_c8) ^ (ldm_dr & 7);
                q4_ldmatrix_x4_b16(ma0, ma1, ma2, ma3, &smem_aux.m64x64[ldm_ar][ks * 8 + ldm_ac_off]);
                q4_ldmatrix_x2_mxf4(db0, db1, &smem_a[1].mat64x128[ldm_dr][d_c8 * 4]);
                q4_mma_m16n8k16_f16(
                    o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3],
                    ma0, ma1, ma2, ma3, db0, db1);
            }
            const int c0 = dv_warp_base + kp_off * 2;
            if (r0 < len) {
                if (bf16_io) {
                    *reinterpret_cast<uint32_t*>(
                        reinterpret_cast<uint16_t*>(o_raw_batch) + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                        q4_pack_bf16x2(o_acc[tm][0], o_acc[tm][1]);
                } else {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][0], o_acc[tm][1]);
                }
            }
            if (r1 < len) {
                if (bf16_io) {
                    *reinterpret_cast<uint32_t*>(
                        reinterpret_cast<uint16_t*>(o_raw_batch) + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                        q4_pack_bf16x2(o_acc[tm][2], o_acc[tm][3]);
                } else {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][2], o_acc[tm][3]);
                }
            }
        }

        const float g_end_exp = wy_gend_f32[static_cast<size_t>(ci) * 32u + vh];
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            s_acc[mr][0] *= g_end_exp;
            s_acc[mr][1] *= g_end_exp;
            s_acc[mr][2] *= g_end_exp;
            s_acc[mr][3] *= g_end_exp;
        }

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int ldm_ar = mr * 16 + (lane & 15);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t ka0, ka1, ka2, ka3, db0, db1;
                const int k_c8 = (ks * 2 + ldm_ac_c16) ^ (ldm_ar & 7);
                const int d_c8 = (ks * 2 + ldm_bc_c8) ^ (ldm_dr & 7);
                q4_ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_a[0].ket[ldm_ar][k_c8 * 4]);
                q4_ldmatrix_x2_mxf4(db0, db1, &smem_a[1].mat64x128[ldm_dr][d_c8 * 4]);
                q4_mma_m16n8k16_f16(
                    s_acc[mr][0], s_acc[mr][1], s_acc[mr][2], s_acc[mr][3],
                    ka0, ka1, ka2, ka3, db0, db1);
            }
        }
        __syncthreads();
        if (ci + 1 < n_chunks) {
            const size_t nxt_slot64 = (static_cast<size_t>(ci + 1) * 32u + static_cast<size_t>(vh)) * 4096u;
            async_load_64x128(0, wy_w_f16 + nxt_slot64);
        }
    }

    q4_pdl_trigger();
    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        const int c0 = dv_warp_base + kp_off * 2;
        S_vh[(c0 + 0) * 128 + r0] = s_acc[mr][0];
        S_vh[(c0 + 1) * 128 + r0] = s_acc[mr][1];
        S_vh[(c0 + 0) * 128 + r1] = s_acc[mr][2];
        S_vh[(c0 + 1) * 128 + r1] = s_acc[mr][3];
    }
}

// Issue #755: Ragged Multi-Slot (`C = 2..32`) Chunk-64 WY Recurrence (FP16 TC, `Grid = (96, C)`, `Block = 192`).
extern "C" __global__ void __launch_bounds__(192, 1) q4_ms_gdn_wy_ragged_rec(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f16,
    const uint32_t* __restrict__ wy_qd_f16,
    const uint32_t* __restrict__ wy_ket_f16,
    const uint32_t* __restrict__ wy_m_f16,
    const float* __restrict__ wy_gend_f32,
    int32_t flags,
    const uint64_t* __restrict__ ssm_ptrs,
    const int4* __restrict__ slot_meta,
    const int2* __restrict__ slot_chunks,
    const int4* __restrict__ chunk_meta,
    float* __restrict__ o_raw_batch) {
    q4_pf_gdn_wy_scan_128cta_chunk64_body<true>(
        wy_u_f16, wy_w_f16, wy_qd_f16, wy_ket_f16, wy_m_f16, wy_gend_f32,
        flags, 0, nullptr, ssm_ptrs, slot_meta, slot_chunks, chunk_meta, o_raw_batch);
}

// ============================================================================
// P630-2: GDN Chunk-64 WY `mxf8f6f4` FP8 Tensor Core (`2,048 FLOP/SM/clk` = `4x` FP16!)
// State accumulation `S` and decay gates `g_end` remain 100% Exact FP32;
// block matmuls (`QK^T`, `KK^T`, `T*W`, `T*U`, `W*S`, `Qd*S`, `M*delta`, `Ket*delta`)
// run on native Blackwell `mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` with power-of-2 `ue8m0` scales,
// halving intermediate `W/Qd/Ket/M` DRAM traffic (-50%) and cutting SMEM to `<= 24 KiB`!
// ============================================================================
__device__ __forceinline__ void q4_mma_m16n8k32_fp8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr unsigned short z = static_cast<unsigned short>(leansonic::verified::kQ4MmaZeroScaleIdx1442);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void q4_ue8m0_from_amax(float amax, uint32_t& ue8m0_out, float& inv_scale_out) {
    if (amax <= 1e-12f) {
        ue8m0_out = 0x7Fu;
        inv_scale_out = 0.0f;
        return;
    }
    const int exp_biased = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu);
    int e_u8 = exp_biased - 7;
    if (e_u8 < 64) e_u8 = 64;
    if (e_u8 > 190) e_u8 = 190;
    ue8m0_out = static_cast<uint32_t>(e_u8);
    inv_scale_out = __uint_as_float(static_cast<uint32_t>(254 - e_u8) << 23);
}

// P630-2a. `mxf8f6f4` FP8 TC GDN Chunk-64 WY Prep (emits `W/Qd/Ket/M` as 8-bit E4M3, `U` as FP16).
// Grid: `(n_chunks, 32)`, Block: `128`.
template <bool RAGGED>
__device__ __forceinline__ void q4_pf_gdn_wy_prep_vconv_chunk64_fp8_body(
    const float* __restrict__ qkv_norm,
    const float* __restrict__ qkv_raw,
    const uint16_t* __restrict__ conv_w,
    const float* __restrict__ conv_state_lin,
    const uint64_t* __restrict__ conv_ptrs,
    const int4* __restrict__ slot_meta,
    const int4* __restrict__ chunk_meta,
    int32_t start_pos,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    int32_t b_count,
    uint32_t* __restrict__ wy_u_f16,
    uint32_t* __restrict__ wy_w_f8,
    uint32_t* __restrict__ wy_qd_f8,
    uint32_t* __restrict__ wy_ket_f8,
    uint32_t* __restrict__ wy_m_f8,
    float* __restrict__ wy_gend_f32) {
    q4_pdl_wait();
    __shared__ alignas(16) union {
        uint32_t k_f8[64][36];                    //  9,216 B (64 x 128 E4M3, +4 pad -> 0 bank conflicts!)
        float inv_t[64][65];                      // 16,640 B (+1 pad -> 0 bank conflicts!)
        struct {
            uint32_t t_f8[64][20];                //  5,120 B (+4 pad -> 0 bank conflicts!)
            uint32_t rhs_t_f8[64][20];            //  5,120 B (+4 pad -> 0 bank conflicts!)
        } tc_wu;
    } smem_main;
    __shared__ alignas(16) union {
        uint32_t q_half_f8[32][36];               //  4,608 B (+4 pad -> 0 bank conflicts!)
        float a_tri[32][65];                      //  8,320 B
    } smem_aux;
    __shared__ float smem_beta[64];
    __shared__ float smem_g_cum[64];
    __shared__ float smem_k_f32_tmp[64];
    __shared__ float smem_wmax[4];
    __shared__ float smem_g_w0;

    const bool bf16_io = (b_count & 0x40000000) != 0;
    const int chunk_base = (b_count >> 18) & 0xFFFu;
    b_count &= 0x3FFFF;
    const int vh = static_cast<int>(blockIdx.x);
    const int chunk_idx = static_cast<int>(blockIdx.y);
    const int kh = vh >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    int t0, len, slot_row0, local_t0, sp_eff;
    const float* conv_state;
    if constexpr (RAGGED) {
        const int4 cm = chunk_meta[chunk_idx];
        const int4 sm = slot_meta[cm.x];
        t0 = cm.y;
        len = cm.z;
        local_t0 = cm.w;
        slot_row0 = sm.y;
        sp_eff = sm.w;
        conv_state = reinterpret_cast<const float*>(conv_ptrs[sm.x]);
    } else {
        t0 = (chunk_base + chunk_idx) * 64;
        len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        local_t0 = t0;
        slot_row0 = 0;
        sp_eff = start_pos;
        conv_state = conv_state_lin;
    }
    if (len <= 0) {
        q4_pdl_trigger();
        return;
    }

    const float al = ptx_exp(bf16_to_f32(a_log[vh]));
    const float db = bf16_to_f32(dt_bias[vh]);

    // Vectorized Scalar-Decay Prefix Scan (#755 / Tessera #2973): parallel 2-warp `__shfl_up_sync` scan!
    float ps_g = 0.0f;
    if (tid < 64) {
        float g_val = 0.0f;
        float bt = 0.0f;
        if (tid < len) {
            const int gt = t0 + tid;
            const float sp = softplus_f32(a_raw[static_cast<size_t>(gt) * 32u + vh] + db);
            g_val = -al * sp;
            bt = sigmoid_f32(b_raw[static_cast<size_t>(gt) * 32u + vh]);
        }
        smem_beta[tid] = bt;
        ps_g = g_val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, ps_g, off);
            if (lane >= off) ps_g += u;
        }
        if (warp_id == 0) {
            smem_g_cum[tid] = ps_g;
            if (lane == 31) smem_g_w0 = ps_g;
        }
    }
    __syncthreads();
    if (warp_id == 1) {
        ps_g += smem_g_w0;
        smem_g_cum[tid] = ps_g;
    }
    if (tid == len - 1) {
        wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh] = ptx_exp(ps_g);
    }
    __syncthreads();

    const float g_end = smem_g_cum[len - 1];
    const size_t slot64_f16 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
    const size_t slot64_f8  = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;
    const size_t slot32_f8  = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 1024u;

    // 1. Load `k` into `smem_main.k_f8` (scaled 16x -> `ue8m0 = 0x7B`) and write `wy_ket_f8` (`[128, 16] u32` = `[128, 64]` E4M3)!
    if (tid < 64) {
        smem_k_f32_tmp[tid] = (tid < len) ? ptx_exp(g_end - smem_g_cum[tid]) : 0.0f;
    }
    for (int r_base = 0; r_base < 64; r_base += 4) {
        const int r = r_base + warp_id;
        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < len) {
            if (bf16_io) {
                const uint16_t* row_b = reinterpret_cast<const uint16_t*>(qkv_norm) + static_cast<size_t>(t0 + r) * 4096u;
                const uint2 u2 = reinterpret_cast<const uint2*>(row_b + 2048u + kh * 128)[lane];
                kv4 = make_float4(
                    bf16_to_f32(u2.x & 0xFFFFu), bf16_to_f32(u2.x >> 16),
                    bf16_to_f32(u2.y & 0xFFFFu), bf16_to_f32(u2.y >> 16));
            } else {
                const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
                kv4 = reinterpret_cast<const float4*>(row_qkv + 2048u + kh * 128)[lane];
            }
        }
        smem_main.k_f8[r][lane] = q4_pack_e4m3x4(kv4.x * 16.0f, kv4.y * 16.0f, kv4.z * 16.0f, kv4.w * 16.0f);
    }
    __syncthreads();

    // Write `wy_ket_f8[128][16]` (`d` rows x `64` tokens packed as `16` u32 E4M3x4, scale 16x -> `0x7B`)
    {
        const int tp4 = lane & 15; // 0..15 (4 tokens: tp4*4 + 0..3)
        const int d_par = lane >> 4; // 0..1
        const float e0 = smem_k_f32_tmp[tp4 * 4 + 0];
        const float e1 = smem_k_f32_tmp[tp4 * 4 + 1];
        const float e2 = smem_k_f32_tmp[tp4 * 4 + 2];
        const float e3 = smem_k_f32_tmp[tp4 * 4 + 3];
        #pragma unroll 4
        for (int d_blk = warp_id; d_blk < 64; d_blk += 4) {
            const int d = d_blk * 2 + d_par;
            const int w_idx = d >> 2;
            const int b_sh = (d & 3) * 8;
            auto load_k16 = [&](int rr) -> float {
                if (rr >= len) return 0.0f;
                const uint16_t b = static_cast<uint16_t>((smem_main.k_f8[rr][w_idx] >> b_sh) & 0xFFu);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(b));
                return f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu));
#else
                float f0, f1;
                fp8x2_e4m3_to_f32x2(b, f0, f1);
                return f0;
#endif
            };
            wy_ket_f8[slot64_f8 + static_cast<size_t>(d) * 16u + tp4] =
                q4_pack_e4m3x4(load_k16(tp4 * 4 + 0) * e0, load_k16(tp4 * 4 + 1) * e1,
                               load_k16(tp4 * 4 + 2) * e2, load_k16(tp4 * 4 + 3) * e3);
        }
    }
    __syncthreads();

    // 2. Load `q` in 2 halves -> `wy_qd_f8` (16x -> `0x7B`) and compute `M = tril(Q*K^T * exp(g_i - g_j))` via `mxf8f6f4` FP8 TC!
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    for (int half_q = 0; half_q < 2; ++half_q) {
        const int r_half_base = half_q * 32;
        for (int r_loc = warp_id; r_loc < 32; r_loc += 4) {
            const int r = r_half_base + r_loc;
            float4 qv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < len) {
                if (bf16_io) {
                    const uint16_t* row_b = reinterpret_cast<const uint16_t*>(qkv_norm) + static_cast<size_t>(t0 + r) * 4096u;
                    const uint2 u2 = reinterpret_cast<const uint2*>(row_b + kh * 128)[lane];
                    qv4 = make_float4(
                        bf16_to_f32(u2.x & 0xFFFFu), bf16_to_f32(u2.x >> 16),
                        bf16_to_f32(u2.y & 0xFFFFu), bf16_to_f32(u2.y >> 16));
                } else {
                    const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
                    qv4 = reinterpret_cast<const float4*>(row_qkv + kh * 128)[lane];
                }
            }
            smem_aux.q_half_f8[r_loc][lane] = q4_pack_e4m3x4(qv4.x * 16.0f, qv4.y * 16.0f, qv4.z * 16.0f, qv4.w * 16.0f);
            const float dec16 = (r < len) ? (ptx_exp(smem_g_cum[r]) * 16.0f) : 0.0f;
            wy_qd_f8[slot64_f8 + static_cast<size_t>(r) * 32u + lane] =
                q4_pack_e4m3x4(qv4.x * dec16, qv4.y * dec16, qv4.z * dec16, qv4.w * dec16);
        }
        __syncthreads();

        const int q_tile_loc = (warp_id >> 1) * 16;
        const int col_half_nt = (warp_id & 1) * 4;
        #pragma unroll
        for (int nt_loc = 0; nt_loc < 4; ++nt_loc) {
            const int nt = col_half_nt + nt_loc;
            const int r0 = r_half_base + q_tile_loc + ar;
            const int r1 = r0 + 8;
            float m00 = 0.0f, m01 = 0.0f, m10 = 0.0f, m11 = 0.0f;
            if (r_half_base + q_tile_loc + 15 >= nt * 8) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int ldm_ar = q_tile_loc + (lane & 15);
                const int ldm_br = nt * 8 + (lane & 7);
                const int ldm_ac_off = (lane >> 4) * 4;
                const int ldm_bc_off = ((lane >> 3) & 1) * 4;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                    q4_ldmatrix_x4_b16(qa0, qa1, qa2, qa3, &smem_aux.q_half_f8[ldm_ar][ks * 8 + ldm_ac_off]);
                    q4_ldmatrix_x2_mxf4(kb0, kb1, &smem_main.k_f8[ldm_br][ks * 8 + ldm_bc_off]);
                    q4_mma_m16n8k32_fp8_ue8m0(acc[0], acc[1], acc[2], acc[3], qa0, qa1, qa2, qa3, kb0, kb1, 0x7Bu, 0x7Bu);
                }
                const int c0 = nt * 8 + kp_off * 2;
                const int c1 = c0 + 1;
                m00 = (r0 < len && r0 >= c0) ? (ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0] * 4.0f) : 0.0f;
                m01 = (r0 < len && r0 >= c1) ? (ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1] * 4.0f) : 0.0f;
                m10 = (r1 < len && r1 >= c0) ? (ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2] * 4.0f) : 0.0f;
                m11 = (r1 < len && r1 >= c1) ? (ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3] * 4.0f) : 0.0f;
            }
            // Pack 2 lanes (`kp_off = 0,1` and `2,3`) into E4M3x4 -> `wy_m_f8[64][16]` (scale 4x -> `0x7D`)!
            const float m02 = __shfl_xor_sync(0xFFFFFFFFu, m00, 1);
            const float m03 = __shfl_xor_sync(0xFFFFFFFFu, m01, 1);
            const float m12 = __shfl_xor_sync(0xFFFFFFFFu, m10, 1);
            const float m13 = __shfl_xor_sync(0xFFFFFFFFu, m11, 1);
            if ((kp_off & 1) == 0) {
                wy_m_f8[slot32_f8 + static_cast<size_t>(r0) * 16u + nt * 2 + (kp_off >> 1)] = q4_pack_e4m3x4(m00, m01, m02, m03);
                wy_m_f8[slot32_f8 + static_cast<size_t>(r1) * 16u + nt * 2 + (kp_off >> 1)] = q4_pack_e4m3x4(m10, m11, m12, m13);
            }
        }
        __syncthreads();
    }

    // 3. `K * K^T` via `mxf8f6f4` FP8 TC (`4` k32 steps instead of `8` k16 steps!) -> exact FP32 `a_tri`!
    {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (row_base + 15 <= nt * 8) continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int ldm_ar = row_base + (lane & 15);
            const int ldm_br = nt * 8 + (lane & 7);
            const int ldm_ac_off = (lane >> 4) * 4;
            const int ldm_bc_off = ((lane >> 3) & 1) * 4;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t ka0, ka1, ka2, ka3, kb0, kb1;
                q4_ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_main.k_f8[ldm_ar][ks * 8 + ldm_ac_off]);
                q4_ldmatrix_x2_mxf4(kb0, kb1, &smem_main.k_f8[ldm_br][ks * 8 + ldm_bc_off]);
                q4_mma_m16n8k32_fp8_ue8m0(acc[0], acc[1], acc[2], acc[3], ka0, ka1, ka2, ka3, kb0, kb1, 0x7Bu, 0x7Bu);
            }
            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;
            q4_wy_store_a_tri(smem_aux.a_tri, r0, c0, (r0 < len && r0 > c0) ? (smem_beta[r0] * ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r0, c1, (r0 < len && r0 > c1) ? (smem_beta[r0] * ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r1, c0, (r1 < len && r1 > c0) ? (smem_beta[r1] * ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r1, c1, (r1 < len && r1 > c1) ? (smem_beta[r1] * ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f);
        }
    }
    __syncthreads();

    // 4. Exact FP32 `(I + A)^{-1}` block substitution (identical to FP16 kernel!)
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        smem_main.inv_t[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();
    if (lane < 16) {
        const int b_diag = warp_id * 16;
        const int col = b_diag + lane;
        for (int r_loc = 0; r_loc < 16; ++r_loc) {
            const int t = b_diag + r_loc;
            float val = 0.0f;
            if (col < len && t < len) {
                if (t == col) val = 1.0f;
                else if (t > col) {
                    float sum = 0.0f;
                    for (int s = col; s < t; ++s) {
                        sum = fmaf(-q4_wy_load_a_tri(smem_aux.a_tri, t, s), smem_main.inv_t[s][col], sum);
                    }
                    val = sum;
                }
            }
            smem_main.inv_t[t][col] = val;
        }
    }
    __syncthreads();

    __shared__ float smem_rhs[16][49];
    {
        const int r_loc = tid >> 3;
        const int c_grp = tid & 7;
        #pragma unroll
        for (int blk = 1; blk < 4; ++blk) {
            const int r_base = blk * 16;
            const int c_lim = blk * 16;
            const int t = r_base + r_loc;
            float rhs_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (t < len) {
                for (int s = 0; s < c_lim; ++s) {
                    const float neg_a = -q4_wy_load_a_tri(smem_aux.a_tri, t, s);
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) {
                        const int col = c_grp + j * 8;
                        if (col < c_lim && col < len && s >= col) {
                            rhs_acc[j] = fmaf(neg_a, smem_main.inv_t[s][col], rhs_acc[j]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = c_grp + j * 8;
                if (col < c_lim) smem_rhs[r_loc][col] = rhs_acc[j];
            }
            __syncthreads();
            float out_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (t < len) {
                for (int k = 0; k <= r_loc; ++k) {
                    const float inv_tk = smem_main.inv_t[t][r_base + k];
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) {
                        const int col = c_grp + j * 8;
                        if (col < c_lim && col < len) {
                            out_acc[j] = fmaf(inv_tk, smem_rhs[k][col], out_acc[j]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const int col = c_grp + j * 8;
                if (col < c_lim) smem_main.inv_t[t][col] = out_acc[j];
            }
            __syncthreads();
        }
    }

    // Pack `inv_t` -> `smem_main.tc_wu.t_f8[64][16]` (scale 4x -> `ue8m0 = 0x7D`)
    uint32_t t8_reg[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = p * 128 + tid;
        const int r = idx >> 4;
        const int c4 = (idx & 15) * 4;
        t8_reg[p] = q4_pack_e4m3x4(
            smem_main.inv_t[r][c4 + 0] * 4.0f, smem_main.inv_t[r][c4 + 1] * 4.0f,
            smem_main.inv_t[r][c4 + 2] * 4.0f, smem_main.inv_t[r][c4 + 3] * 4.0f);
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = p * 128 + tid;
        smem_main.tc_wu.t_f8[idx >> 4][idx & 15] = t8_reg[p];
    }
    __syncthreads();

    auto load_raw_pair = [&](int row, int ch0) __attribute__((always_inline)) -> float2 {
        if (bf16_io) {
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint16_t*>(qkv_raw) + static_cast<size_t>(row) * 8192u + ch0);
            return make_float2(bf16_to_f32(pk & 0xFFFFu), bf16_to_f32(pk >> 16));
        }
        return *reinterpret_cast<const float2*>(qkv_raw + static_cast<size_t>(row) * 8192u + ch0);
    };
    auto load_qknorm_pair = [&](int row, int ch0) __attribute__((always_inline)) -> float2 {
        if (bf16_io) {
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint16_t*>(qkv_norm) + static_cast<size_t>(row) * 4096u + ch0);
            return make_float2(bf16_to_f32(pk & 0xFFFFu), bf16_to_f32(pk >> 16));
        }
        return *reinterpret_cast<const float2*>(qkv_norm + static_cast<size_t>(row) * 8192u + ch0);
    };
    auto load_v_tap = [&](int local_tap, int ch0) __attribute__((always_inline)) -> float2 {
        return (local_tap >= 0)
            ? load_raw_pair(slot_row0 + local_tap, ch0)
            : *reinterpret_cast<const float2*>(conv_state + static_cast<size_t>((sp_eff + local_tap + 4) & 3) * 8192u + ch0);
    };

    // 5. `W = T * (beta * exp(g) * k)` -> E4M3 (`wy_w_f8`, scale 4x -> `0x7D`), and `U = T * (beta * v)` -> FP16 (`wy_u_f16`)!
    auto run_tc_wu_fp8 = [&](bool is_u) __attribute__((always_inline)) {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0_half = d_half * 64;
            const int c0_lane = lane * 2;
            uint32_t sfb_rhs = 0x7Bu;
            if (is_u) {
                const int ch0 = 4096 + vh * 128 + d0_half + c0_lane;
                const uint4 cw4 = *reinterpret_cast<const uint4*>(conv_w + ch0 * 4);
                const float wx0 = bf16_to_f32(cw4.x & 0xFFFFu), wx1 = bf16_to_f32(cw4.x >> 16);
                const float wx2 = bf16_to_f32(cw4.y & 0xFFFFu), wx3 = bf16_to_f32(cw4.y >> 16);
                const float wy0 = bf16_to_f32(cw4.z & 0xFFFFu), wy1 = bf16_to_f32(cw4.z >> 16);
                const float wy2 = bf16_to_f32(cw4.w & 0xFFFFu), wy3 = bf16_to_f32(cw4.w >> 16);
                float2 c0 = make_float2(0.0f, 0.0f), c1 = make_float2(0.0f, 0.0f), c2 = make_float2(0.0f, 0.0f);
                if (row_base < len) {
                    const int loc_base = local_t0 + row_base;
                    c0 = load_v_tap(loc_base - 3, ch0);
                    c1 = load_v_tap(loc_base - 2, ch0);
                    c2 = load_v_tap(loc_base - 1, ch0);
                }
                float vx[16], vy[16];
                float bm = 0.0f;
                #pragma unroll
                for (int step = 0; step < 16; ++step) {
                    const int r = row_base + step;
                    float2 v = make_float2(0.0f, 0.0f);
                    if (r < len) {
                        const float2 x_cur = load_raw_pair(t0 + r, ch0);
                        const float sc = smem_beta[r];
                        v.x = silu_f32(c0.x * wx0 + c1.x * wx1 + c2.x * wx2 + x_cur.x * wx3) * sc;
                        v.y = silu_f32(c0.y * wy0 + c1.y * wy1 + c2.y * wy2 + x_cur.y * wy3) * sc;
                        c0 = c1; c1 = c2; c2 = x_cur;
                    }
                    vx[step] = v.x; vy[step] = v.y;
                    bm = fmaxf(bm, fmaxf(fabsf(v.x), fabsf(v.y)));
                }
                const float wm = warp_max(bm);
                if (lane == 0) smem_wmax[warp_id] = wm;
                __syncthreads();
                float amax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
                float inv_r;
                q4_ue8m0_from_amax(amax, sfb_rhs, inv_r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int tp4 = warp_id * 4 + q;
                    smem_main.tc_wu.rhs_t_f8[c0_lane + 0][tp4] = q4_pack_e4m3x4(
                        vx[q*4+0]*inv_r, vx[q*4+1]*inv_r, vx[q*4+2]*inv_r, vx[q*4+3]*inv_r);
                    smem_main.tc_wu.rhs_t_f8[c0_lane + 1][tp4] = q4_pack_e4m3x4(
                        vy[q*4+0]*inv_r, vy[q*4+1]*inv_r, vy[q*4+2]*inv_r, vy[q*4+3]*inv_r);
                }
            } else {
                const int ch0 = 2048 + kh * 128 + d0_half + c0_lane;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int tp4 = q * 4 + warp_id;
                    float vx[4], vy[4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int r = tp4 * 4 + s;
                        if (r < len) {
                            const float sc = smem_beta[r] * ptx_exp(smem_g_cum[r]) * 16.0f;
                            const float2 raw = load_qknorm_pair(t0 + r, ch0);
                            vx[s] = raw.x * sc; vy[s] = raw.y * sc;
                        } else {
                            vx[s] = 0.0f; vy[s] = 0.0f;
                        }
                    }
                    smem_main.tc_wu.rhs_t_f8[c0_lane + 0][tp4] = q4_pack_e4m3x4(vx[0], vx[1], vx[2], vx[3]);
                    smem_main.tc_wu.rhs_t_f8[c0_lane + 1][tp4] = q4_pack_e4m3x4(vy[0], vy[1], vy[2], vy[3]);
                }
            }
            __syncthreads();

            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int ldm_ar = row_base + (lane & 15);
                const int ldm_br = nt * 8 + (lane & 7);
                const int ldm_ac_off = (lane >> 4) * 4;
                const int ldm_bc_off = ((lane >> 3) & 1) * 4;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if (ks * 2 > warp_id) break;
                    uint32_t ta0, ta1, ta2, ta3, rb0, rb1;
                    q4_ldmatrix_x4_b16(ta0, ta1, ta2, ta3, &smem_main.tc_wu.t_f8[ldm_ar][ks * 8 + ldm_ac_off]);
                    q4_ldmatrix_x2_mxf4(rb0, rb1, &smem_main.tc_wu.rhs_t_f8[ldm_br][ks * 8 + ldm_bc_off]);
                    q4_mma_m16n8k32_fp8_ue8m0(acc[0], acc[1], acc[2], acc[3], ta0, ta1, ta2, ta3, rb0, rb1, 0x7Du, sfb_rhs);
                }
                if (is_u) {
                    const int pair_out = d_half * 32 + nt * 4 + kp_off;
                    wy_u_f16[slot64_f16 + static_cast<size_t>(r0) * 64u + pair_out] =
                        q4_pack_f16x2((r0 < len) ? acc[0] : 0.0f, (r0 < len) ? acc[1] : 0.0f);
                    wy_u_f16[slot64_f16 + static_cast<size_t>(r1) * 64u + pair_out] =
                        q4_pack_f16x2((r1 < len) ? acc[2] : 0.0f, (r1 < len) ? acc[3] : 0.0f);
                } else {
                    const float w00 = (r0 < len) ? (acc[0] * 4.0f) : 0.0f;
                    const float w01 = (r0 < len) ? (acc[1] * 4.0f) : 0.0f;
                    const float w10 = (r1 < len) ? (acc[2] * 4.0f) : 0.0f;
                    const float w11 = (r1 < len) ? (acc[3] * 4.0f) : 0.0f;
                    const float w02 = __shfl_xor_sync(0xFFFFFFFFu, w00, 1);
                    const float w03 = __shfl_xor_sync(0xFFFFFFFFu, w01, 1);
                    const float w12 = __shfl_xor_sync(0xFFFFFFFFu, w10, 1);
                    const float w13 = __shfl_xor_sync(0xFFFFFFFFu, w11, 1);
                    if ((kp_off & 1) == 0) {
                        const int out_u32 = d_half * 16 + nt * 2 + (kp_off >> 1);
                        wy_w_f8[slot64_f8 + static_cast<size_t>(r0) * 32u + out_u32] = q4_pack_e4m3x4(w00, w01, w02, w03);
                        wy_w_f8[slot64_f8 + static_cast<size_t>(r1) * 32u + out_u32] = q4_pack_e4m3x4(w10, w11, w12, w13);
                    }
                }
            }
            __syncthreads();
        }
    };
    run_tc_wu_fp8(false);
    run_tc_wu_fp8(true);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_gdn_wy_prep_vconv_chunk64_fp8(
    const float* __restrict__ qkv_norm,
    const float* __restrict__ qkv_raw,
    const uint16_t* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    int32_t start_pos,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    int32_t b_count,
    uint32_t* __restrict__ wy_u_f16,
    uint32_t* __restrict__ wy_w_f8,
    uint32_t* __restrict__ wy_qd_f8,
    uint32_t* __restrict__ wy_ket_f8,
    uint32_t* __restrict__ wy_m_f8,
    float* __restrict__ wy_gend_f32) {
    q4_pf_gdn_wy_prep_vconv_chunk64_fp8_body<false>(
        qkv_norm, qkv_raw, conv_w, conv_state, nullptr, nullptr, nullptr, start_pos,
        a_raw, b_raw, a_log, dt_bias, b_count, wy_u_f16, wy_w_f8, wy_qd_f8, wy_ket_f8, wy_m_f8, wy_gend_f32);
}

// Issue #755: Ragged Multi-Slot (`C = 2..32`) Vectorized Scalar-Decay Chunk-64 WY Prep (FP8 TC, `Grid = (32, total_chunks)`).
extern "C" __global__ void __launch_bounds__(128, 3) q4_ms_gdn_wy_ragged_prep_fp8(
    const float* __restrict__ qkv_norm,
    const float* __restrict__ qkv_raw,
    const uint16_t* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_ptrs,
    const int4* __restrict__ slot_meta,
    const int4* __restrict__ chunk_meta,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    int32_t flags,
    uint32_t* __restrict__ wy_u_f16,
    uint32_t* __restrict__ wy_w_f8,
    uint32_t* __restrict__ wy_qd_f8,
    uint32_t* __restrict__ wy_ket_f8,
    uint32_t* __restrict__ wy_m_f8,
    float* __restrict__ wy_gend_f32) {
    q4_pf_gdn_wy_prep_vconv_chunk64_fp8_body<true>(
        qkv_norm, qkv_raw, conv_w, nullptr, conv_ptrs, slot_meta, chunk_meta, 0,
        a_raw, b_raw, a_log, dt_bias, flags, wy_u_f16, wy_w_f8, wy_qd_f8, wy_ket_f8, wy_m_f8, wy_gend_f32);
}

// P630-2b + #757 Lever 3 + #755 Ragged: `96`-CTA `mxf8f6f4` FP8 TC Chunk-64 WY Scan (`23.3 KiB <= 32 KiB`, `2 CTAs/SM`!).
template <bool RAGGED>
__device__ __forceinline__ void q4_pf_gdn_wy_scan_128cta_chunk64_fp8_body(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f8,
    const uint32_t* __restrict__ wy_qd_f8,
    const uint32_t* __restrict__ wy_ket_f8,
    const uint32_t* __restrict__ wy_m_f8,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state_lin,
    const uint64_t* __restrict__ ssm_ptrs,
    const int4* __restrict__ slot_meta,
    const int2* __restrict__ slot_chunks,
    const int4* __restrict__ chunk_meta,
    float* __restrict__ o_raw_batch) {
    q4_pdl_wait();
    __shared__ alignas(16) union {
        uint32_t mat64x128_f8[64][32];            //  8,192 B (64 x 128 E4M3, XOR-swizzled!)
        uint32_t ket_f8[128][16];                 //  8,192 B (128 x 64 E4M3, XOR-swizzled!)
    } smem_a[2];                                  // 16,384 B (ping-pong!)
    __shared__ alignas(16) union {
        uint32_t m64x64_f8[64][16];               //  4,096 B
        uint32_t sb_f8[6][8][36];                 //  6,912 B (`23,296 B = 22.75 KiB` -> `2 CTAs/SM`!)
    } smem_aux;

    const bool bf16_io = (b_count & 0x40000000) != 0;
    const int chunk_base = (b_count >> 18) & 0xFFFu;
    b_count &= 0x3FFFF;
    const int vh = static_cast<int>(blockIdx.x) / 3;
    const int dv_s = static_cast<int>(blockIdx.x) - vh * 3;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;                 // 0..5
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    const int dv_warp_base = (dv_s * 6 + warp_id) * 8;
    const bool active_w = (dv_warp_base < 128);

    int c0_slot = 0;
    int nc_slot = n_chunks;
    float* ssm_state = ssm_state_lin;
    if constexpr (RAGGED) {
        const int s = static_cast<int>(blockIdx.y);
        const int4 sm = slot_meta[s];
        const int2 sc = slot_chunks[s];
        c0_slot = sc.x;
        nc_slot = sc.y;
        ssm_state = reinterpret_cast<float*>(ssm_ptrs[sm.x]);
    }
    float* S_vh = ssm_state + static_cast<size_t>(vh) * 16384u;
    float s_acc[8][4] = {};
    if (active_w) {
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int r0 = mr * 16 + ar;
            const int r1 = r0 + 8;
            const int c0 = dv_warp_base + kp_off * 2;
            s_acc[mr][0] = S_vh[(c0 + 0) * 128 + r0];
            s_acc[mr][1] = S_vh[(c0 + 1) * 128 + r0];
            s_acc[mr][2] = S_vh[(c0 + 0) * 128 + r1];
            s_acc[mr][3] = S_vh[(c0 + 1) * 128 + r1];
        }
    }

    auto async_load_64x128_f8 = [&](int buf, const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int i = tid + s * 192;
            if (i < 512) {
                const int r = i >> 3;
                const int c8 = (i & 7) ^ (r & 7);
                q4_cp_async_16B(&smem_a[buf].mat64x128_f8[r][c8 * 4], src4 + i);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto async_load_m64x64_f8 = [&](const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int i = tid + s * 192;
            if (i < 256) {
                q4_cp_async_16B(&smem_aux.m64x64_f8[i >> 2][(i & 3) * 4], src4 + i);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    auto async_load_ket_f8 = [&](int buf, const uint32_t* src) __attribute__((always_inline)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int i = tid + s * 192;
            if (i < 512) {
                const int r = i >> 2;
                const int c4 = (i & 3) ^ ((r >> 1) & 3);
                q4_cp_async_16B(&smem_a[buf].ket_f8[r][c4 * 4], src4 + i);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (nc_slot > 0) {
        const size_t first_slot64 = (static_cast<size_t>(c0_slot) * 32u + static_cast<size_t>(vh)) * 2048u;
        async_load_64x128_f8(0, wy_w_f8 + first_slot64);
    }

    const int ldm_ac_c8 = lane >> 4;
    const int ldm_ac_off = ldm_ac_c8 * 4;
    const int ldm_bc_c8 = (lane >> 3) & 1;
    const int ldm_bc_off = ldm_bc_c8 * 4;
    const int ldm_sb_r = lane & 7;

    for (int ci = 0; ci < nc_slot; ++ci) {
        const int chunk_idx = c0_slot + ci;
        int t0, len;
        if constexpr (RAGGED) {
            const int4 cm = chunk_meta[chunk_idx];
            t0 = cm.y;
            len = cm.z;
        } else {
            t0 = (chunk_base + chunk_idx) * 64;
            len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        }
        const size_t slot64_f16 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
        const size_t slot64_f8  = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;
        const size_t slot32_f8  = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 1024u;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        // 1. Dynamic `ue8m0` pack `S` -> `smem_aux.sb_f8`, prefetch `Qd` into `smem_a[1]`!
        uint32_t sfb_s = 0x7Fu;
        if (active_w) {
            float s_max = 0.0f;
            #pragma unroll
            for (int mr = 0; mr < 8; ++mr) {
                s_max = fmaxf(s_max, fmaxf(fmaxf(fabsf(s_acc[mr][0]), fabsf(s_acc[mr][1])),
                                           fmaxf(fabsf(s_acc[mr][2]), fabsf(s_acc[mr][3]))));
            }
            float inv_s;
            q4_ue8m0_from_amax(warp_max(s_max), sfb_s, inv_s);
            #pragma unroll
            for (int mr = 0; mr < 8; ++mr) {
                const int col0 = kp_off * 2;
                const int col1 = col0 + 1;
                const float a0 = s_acc[mr][0] * inv_s, a1 = s_acc[mr][1] * inv_s;
                const float a2 = s_acc[mr][2] * inv_s, a3 = s_acc[mr][3] * inv_s;
                const float b0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 4);
                const float b1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
                const float b2 = __shfl_xor_sync(0xFFFFFFFFu, a2, 4);
                const float b3 = __shfl_xor_sync(0xFFFFFFFFu, a3, 4);
                const float c0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 8);
                const float c1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 8);
                const float c2 = __shfl_xor_sync(0xFFFFFFFFu, a2, 8);
                const float c3 = __shfl_xor_sync(0xFFFFFFFFu, a3, 8);
                const float d0 = __shfl_xor_sync(0xFFFFFFFFu, b0, 8);
                const float d1 = __shfl_xor_sync(0xFFFFFFFFu, b1, 8);
                const float d2 = __shfl_xor_sync(0xFFFFFFFFu, b2, 8);
                const float d3 = __shfl_xor_sync(0xFFFFFFFFu, b3, 8);
                if ((ar & 3) == 0) {
                    const int dk_q0 = mr * 4 + (ar >> 2);
                    const int dk_q1 = dk_q0 + 2;
                    smem_aux.sb_f8[warp_id][col0][dk_q0] = q4_pack_e4m3x4(a0, b0, c0, d0);
                    smem_aux.sb_f8[warp_id][col1][dk_q0] = q4_pack_e4m3x4(a1, b1, c1, d1);
                    smem_aux.sb_f8[warp_id][col0][dk_q1] = q4_pack_e4m3x4(a2, b2, c2, d2);
                    smem_aux.sb_f8[warp_id][col1][dk_q1] = q4_pack_e4m3x4(a3, b3, c3, d3);
                }
            }
        }
        __syncthreads();
        async_load_64x128_f8(1, wy_qd_f8 + slot64_f8);

        float delta_acc[4][4] = {};
        const uint32_t* u_src = wy_u_f16 + slot64_f16;
        if (active_w) {
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int r0 = tm * 16 + ar;
                const int r1 = r0 + 8;
                const int ldm_ar = tm * 16 + (lane & 15);
                const int pair_c = (dv_warp_base >> 1) + kp_off;
                const float2 u0 = q4_unpack_f16x2(u_src[r0 * 64 + pair_c]);
                const float2 u1 = q4_unpack_f16x2(u_src[r1 * 64 + pair_c]);
                float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t wa0, wa1, wa2, wa3, sb0, sb1;
                    const int w_c8 = (ks * 2 + ldm_ac_c8) ^ (ldm_ar & 7);
                    q4_ldmatrix_x4_b16(wa0, wa1, wa2, wa3, &smem_a[0].mat64x128_f8[ldm_ar][w_c8 * 4]);
                    q4_ldmatrix_x2_mxf4(sb0, sb1, &smem_aux.sb_f8[warp_id][ldm_sb_r][ks * 8 + ldm_bc_off]);
                    q4_mma_m16n8k32_fp8_ue8m0(ws[0], ws[1], ws[2], ws[3], wa0, wa1, wa2, wa3, sb0, sb1, 0x7Du, sfb_s);
                }
                delta_acc[tm][0] = (r0 < len) ? (u0.x - ws[0]) : 0.0f;
                delta_acc[tm][1] = (r0 < len) ? (u0.y - ws[1]) : 0.0f;
                delta_acc[tm][2] = (r1 < len) ? (u1.x - ws[2]) : 0.0f;
                delta_acc[tm][3] = (r1 < len) ? (u1.y - ws[3]) : 0.0f;
            }
        }

        // 2. Wait `Qd` in `smem_a[1]`, prefetch `Ket` into `smem_a[0]`, compute `o_acc = Qd * S`!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();
        async_load_ket_f8(0, wy_ket_f8 + slot64_f8);

        float o_acc[4][4] = {};
        if (active_w) {
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int ldm_ar = tm * 16 + (lane & 15);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t qa0, qa1, qa2, qa3, sb0, sb1;
                    const int q_c8 = (ks * 2 + ldm_ac_c8) ^ (ldm_ar & 7);
                    q4_ldmatrix_x4_b16(qa0, qa1, qa2, qa3, &smem_a[1].mat64x128_f8[ldm_ar][q_c8 * 4]);
                    q4_ldmatrix_x2_mxf4(sb0, sb1, &smem_aux.sb_f8[warp_id][ldm_sb_r][ks * 8 + ldm_bc_off]);
                    q4_mma_m16n8k32_fp8_ue8m0(o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3], qa0, qa1, qa2, qa3, sb0, sb1, 0x7Bu, sfb_s);
                }
            }
        }
        __syncthreads();

        // 3. Load `M` into `smem_aux.m64x64_f8`, pack `delta` (dynamic `ue8m0`) into `smem_a[1].mat64x128_f8`!
        async_load_m64x64_f8(wy_m_f8 + slot32_f8);
        uint32_t sfb_d = 0x7Fu;
        if (active_w) {
            float d_max = 0.0f;
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                d_max = fmaxf(d_max, fmaxf(fmaxf(fabsf(delta_acc[tm][0]), fabsf(delta_acc[tm][1])),
                                           fmaxf(fabsf(delta_acc[tm][2]), fabsf(delta_acc[tm][3]))));
            }
            float inv_d;
            q4_ue8m0_from_amax(warp_max(d_max), sfb_d, inv_d);
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int col0 = kp_off * 2;
                const int col1 = col0 + 1;
                const int dr0 = warp_id * 8 + col0;
                const int dr1 = warp_id * 8 + col1;
                const float a0 = delta_acc[tm][0] * inv_d, a1 = delta_acc[tm][1] * inv_d;
                const float a2 = delta_acc[tm][2] * inv_d, a3 = delta_acc[tm][3] * inv_d;
                const float b0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 4);
                const float b1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
                const float b2 = __shfl_xor_sync(0xFFFFFFFFu, a2, 4);
                const float b3 = __shfl_xor_sync(0xFFFFFFFFu, a3, 4);
                const float c0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 8);
                const float c1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 8);
                const float c2 = __shfl_xor_sync(0xFFFFFFFFu, a2, 8);
                const float c3 = __shfl_xor_sync(0xFFFFFFFFu, a3, 8);
                const float d0 = __shfl_xor_sync(0xFFFFFFFFu, b0, 8);
                const float d1 = __shfl_xor_sync(0xFFFFFFFFu, b1, 8);
                const float d2 = __shfl_xor_sync(0xFFFFFFFFu, b2, 8);
                const float d3 = __shfl_xor_sync(0xFFFFFFFFu, b3, 8);
                if ((ar & 3) == 0) {
                    const int tp_q0 = tm * 4 + (ar >> 2);
                    const int tp_q1 = tp_q0 + 2;
                    const int c0_s0 = ((tp_q0 >> 2) ^ ((dr0 >> 1) & 3)) * 4 + (tp_q0 & 3);
                    const int c1_s0 = ((tp_q0 >> 2) ^ ((dr1 >> 1) & 3)) * 4 + (tp_q0 & 3);
                    const int c0_s1 = ((tp_q1 >> 2) ^ ((dr0 >> 1) & 3)) * 4 + (tp_q1 & 3);
                    const int c1_s1 = ((tp_q1 >> 2) ^ ((dr1 >> 1) & 3)) * 4 + (tp_q1 & 3);
                    smem_a[1].mat64x128_f8[dr0][c0_s0] = q4_pack_e4m3x4(a0, b0, c0, d0);
                    smem_a[1].mat64x128_f8[dr1][c1_s0] = q4_pack_e4m3x4(a1, b1, c1, d1);
                    smem_a[1].mat64x128_f8[dr0][c0_s1] = q4_pack_e4m3x4(a2, b2, c2, d2);
                    smem_a[1].mat64x128_f8[dr1][c1_s1] = q4_pack_e4m3x4(a3, b3, c3, d3);
                }
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        if (active_w) {
            const int ldm_dr = warp_id * 8 + ldm_sb_r;
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int r0 = tm * 16 + ar;
                const int r1 = r0 + 8;
                const int ldm_ar = tm * 16 + (lane & 15);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if (ks * 2 > tm) break;
                    uint32_t ma0, ma1, ma2, ma3, db0, db1;
                    const int d_c4 = (ks * 2 + ldm_bc_c8) ^ ((ldm_dr >> 1) & 3);
                    q4_ldmatrix_x4_b16(ma0, ma1, ma2, ma3, &smem_aux.m64x64_f8[ldm_ar][ks * 8 + ldm_ac_off]);
                    q4_ldmatrix_x2_mxf4(db0, db1, &smem_a[1].mat64x128_f8[ldm_dr][d_c4 * 4]);
                    q4_mma_m16n8k32_fp8_ue8m0(o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3], ma0, ma1, ma2, ma3, db0, db1, 0x7Du, sfb_d);
                }
                const int c0 = dv_warp_base + kp_off * 2;
                if (r0 < len) {
                    if (bf16_io) {
                        *reinterpret_cast<uint32_t*>(
                            reinterpret_cast<uint16_t*>(o_raw_batch) + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                            q4_pack_bf16x2(o_acc[tm][0], o_acc[tm][1]);
                    } else {
                        *reinterpret_cast<float2*>(
                            o_raw_batch + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                            make_float2(o_acc[tm][0], o_acc[tm][1]);
                    }
                }
                if (r1 < len) {
                    if (bf16_io) {
                        *reinterpret_cast<uint32_t*>(
                            reinterpret_cast<uint16_t*>(o_raw_batch) + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                            q4_pack_bf16x2(o_acc[tm][2], o_acc[tm][3]);
                    } else {
                        *reinterpret_cast<float2*>(
                            o_raw_batch + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                            make_float2(o_acc[tm][2], o_acc[tm][3]);
                    }
                }
            }

            // Exact FP32 state decay + `S += Ket * delta` via `mxf8f6f4` FP8 TC!
            const float g_end_exp = wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh];
            #pragma unroll
            for (int mr = 0; mr < 8; ++mr) {
                s_acc[mr][0] *= g_end_exp;
                s_acc[mr][1] *= g_end_exp;
                s_acc[mr][2] *= g_end_exp;
                s_acc[mr][3] *= g_end_exp;
            }
            #pragma unroll
            for (int mr = 0; mr < 8; ++mr) {
                const int ldm_ar = mr * 16 + (lane & 15);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ka0, ka1, ka2, ka3, db0, db1;
                    const int k_c4 = (ks * 2 + ldm_ac_c8) ^ ((ldm_ar >> 1) & 3);
                    const int d_c4 = (ks * 2 + ldm_bc_c8) ^ ((ldm_dr >> 1) & 3);
                    q4_ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_a[0].ket_f8[ldm_ar][k_c4 * 4]);
                    q4_ldmatrix_x2_mxf4(db0, db1, &smem_a[1].mat64x128_f8[ldm_dr][d_c4 * 4]);
                    q4_mma_m16n8k32_fp8_ue8m0(s_acc[mr][0], s_acc[mr][1], s_acc[mr][2], s_acc[mr][3], ka0, ka1, ka2, ka3, db0, db1, 0x7Bu, sfb_d);
                }
            }
        }
        __syncthreads();
        if (ci + 1 < nc_slot) {
            const size_t nxt_slot64 = (static_cast<size_t>(chunk_idx + 1) * 32u + static_cast<size_t>(vh)) * 2048u;
            async_load_64x128_f8(0, wy_w_f8 + nxt_slot64);
        }
    }

    q4_pdl_trigger();
    if (active_w) {
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int r0 = mr * 16 + ar;
            const int r1 = r0 + 8;
            const int c0 = dv_warp_base + kp_off * 2;
            S_vh[(c0 + 0) * 128 + r0] = s_acc[mr][0];
            S_vh[(c0 + 1) * 128 + r0] = s_acc[mr][1];
            S_vh[(c0 + 0) * 128 + r1] = s_acc[mr][2];
            S_vh[(c0 + 1) * 128 + r1] = s_acc[mr][3];
        }
    }
}

extern "C" __global__ void __launch_bounds__(192, 2) q4_pf_gdn_wy_scan_128cta_chunk64_fp8(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f8,
    const uint32_t* __restrict__ wy_qd_f8,
    const uint32_t* __restrict__ wy_ket_f8,
    const uint32_t* __restrict__ wy_m_f8,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state,
    float* __restrict__ o_raw_batch) {
    q4_pf_gdn_wy_scan_128cta_chunk64_fp8_body<false>(
        wy_u_f16, wy_w_f8, wy_qd_f8, wy_ket_f8, wy_m_f8, wy_gend_f32,
        b_count, n_chunks, ssm_state, nullptr, nullptr, nullptr, nullptr, o_raw_batch);
}

// Issue #755: Ragged Multi-Slot (`C = 2..32`) Chunk-64 WY Recurrence (FP8 TC, `Grid = (96, C)`, `Block = 192`).
extern "C" __global__ void __launch_bounds__(192, 2) q4_ms_gdn_wy_ragged_rec_fp8(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f8,
    const uint32_t* __restrict__ wy_qd_f8,
    const uint32_t* __restrict__ wy_ket_f8,
    const uint32_t* __restrict__ wy_m_f8,
    const float* __restrict__ wy_gend_f32,
    int32_t flags,
    const uint64_t* __restrict__ ssm_ptrs,
    const int4* __restrict__ slot_meta,
    const int2* __restrict__ slot_chunks,
    const int4* __restrict__ chunk_meta,
    float* __restrict__ o_raw_batch) {
    q4_pf_gdn_wy_scan_128cta_chunk64_fp8_body<true>(
        wy_u_f16, wy_w_f8, wy_qd_f8, wy_ket_f8, wy_m_f8, wy_gend_f32,
        flags, 0, nullptr, ssm_ptrs, slot_meta, slot_chunks, chunk_meta, o_raw_batch);
}

// ----------------------------------------------------------------------------
// P530-5c. Zero-Barrier `float4`-Vectorized GDN Output RMSNorm * `sigmoid(z)`
// + Direct `Block-128 INT8` (`out_q [B, 1024]`, `out_sc [B, 32]`) Epilogue!
// `1` warp (`32` lanes x `float4`) = `1` `128`-dim V-head (`0` `__syncthreads()`, `32x` fewer CTAs!).
// Grid: `(4, B)` (`8` V-heads per CTA), Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_gdn_out_norm_vec(
    const float* __restrict__ raw_out,        // [B, 4096]
    const float* __restrict__ z_in,           // [B, 4096]
    const uint16_t* __restrict__ norm_w,      // [128] BF16
    float* __restrict__ out_4096,             // [B, 4096] or nullptr
    uint16_t* __restrict__ out_bf16,          // [B, 4096] BF16 or nullptr
    uint32_t* __restrict__ out_q,             // [B, 1024] packed int8x4 / e4m3x4 or nullptr
    float* __restrict__ out_sc,               // [B, 32] block-128 scales or nullptr
    int quant_fmt) {                          // -1 = off, 0 = i8, 3 = fp8
    q4_pdl_wait();
    const bool bf16_io = (quant_fmt >= 0x100);
    if (bf16_io) {
        quant_fmt = (quant_fmt & 0xFF) - 1;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int hv = static_cast<int>(blockIdx.x) * 8 + warp; // 0..31
    const int t = static_cast<int>(blockIdx.y);
    const size_t base4 = static_cast<size_t>(t) * 1024u + static_cast<size_t>(hv) * 32u + static_cast<size_t>(lane);

    float4 ov, zv;
    if (bf16_io) {
        const uint2 ou2 = reinterpret_cast<const uint2*>(raw_out)[base4];
        const uint2 zu2 = reinterpret_cast<const uint2*>(z_in)[base4];
        ov = make_float4(
            bf16_to_f32(ou2.x & 0xFFFFu), bf16_to_f32(ou2.x >> 16),
            bf16_to_f32(ou2.y & 0xFFFFu), bf16_to_f32(ou2.y >> 16));
        zv = make_float4(
            bf16_to_f32(zu2.x & 0xFFFFu), bf16_to_f32(zu2.x >> 16),
            bf16_to_f32(zu2.y & 0xFFFFu), bf16_to_f32(zu2.y >> 16));
    } else {
        ov = reinterpret_cast<const float4*>(raw_out)[base4];
        zv = reinterpret_cast<const float4*>(z_in)[base4];
    }
    const uint2 nw2 = reinterpret_cast<const uint2*>(norm_w)[lane];

    const float o2 = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
    const float o_inv = ptx_rsqrt_nr(o2 * (1.0f / 128.0f) + 1e-6f);

    float4 yv;
    yv.x = (ov.x * o_inv * bf16_to_f32(nw2.x & 0xFFFFu)) * sigmoid_f32(zv.x);
    yv.y = (ov.y * o_inv * bf16_to_f32(nw2.x >> 16))     * sigmoid_f32(zv.y);
    yv.z = (ov.z * o_inv * bf16_to_f32(nw2.y & 0xFFFFu)) * sigmoid_f32(zv.z);
    yv.w = (ov.w * o_inv * bf16_to_f32(nw2.y >> 16))     * sigmoid_f32(zv.w);

    if (out_4096) {
        reinterpret_cast<float4*>(out_4096)[base4] = yv;
    }
    if (out_bf16) {
        reinterpret_cast<uint2*>(out_bf16)[base4] =
            make_uint2(q4_pack_bf16x2(yv.x, yv.y), q4_pack_bf16x2(yv.z, yv.w));
    }
    if (out_q != nullptr && quant_fmt >= 0) {
        float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
        amax = warp_max(amax);
        if (quant_fmt == 3) {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) out_sc[static_cast<size_t>(t) * 32u + hv] = sc;
            out_q[base4] = q4_pack_e4m3x4(yv.x * inv, yv.y * inv, yv.z * inv, yv.w * inv);
        } else {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) out_sc[static_cast<size_t>(t) * 32u + hv] = sc;
            const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.x * inv)));
            const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.y * inv)));
            const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.z * inv)));
            const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.w * inv)));
            out_q[base4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    q4_pdl_trigger();
}
