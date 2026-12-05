// ============================================================================
// Phase 8 (v2.8.0 / Issue #510): Layer-Selective Self-Quantized Dense, Shared
// Expert & Hyper-Connection Kernel Suite (`Q8_128`, `Q6_128`, `Q4_128`, `FP8_128`)
// ============================================================================
// Design invariants:
//   1. Strictly isolated to `ModelDomain::Qwen4` (`0-ULP` non-interfering with
//      `Inkling-2` and `Qwen3.8-Flash-Next`).
//   2. Planar Block-128 formats (`fmt`: `0 = Q8`, `1 = Q6`, `2 = Q4`, `3 = FP8`):
//      - `Q8`: `w_main = int8_t [N, K]` (`128 B/blk`), `sc_f16 = FP16 [N, K/128]`
//      - `Q6`: `w_main = hi4 [N, K/2]` (`64 B/blk`), `w_aux = lo2 [N, K/4]` (`32 B/blk`),
//              `sc_f16 = FP16 [N, K/128]` (`int8_t(q << 2)` in `[-128..124]`, 0 sign-ext!)
//      - `Q4`: `w_main = nib [N, K/2]` (`64 B/blk`), `sc_f16 = FP16 [N, K/128]`
//              (`int8_t(q << 4)` in `[-128..112]`, 0 sign-ext!)
//      - `FP8`: `w_main = e4m3 [N, K]` (`128 B/blk`), `sc_f16 = FP16 [N, K/128]`
//   3. Exact `int32_t` block-128 dot-product non-overflow (`128 * 128 * 127 = 2,080,768 < 2^31`)
//      and identical `cb = 0..n_cb-1` FMA accumulation across `Solo (B=1)`, `Verify SIMT`,
//      `Verify Tensor Core (B=2..16)`, `MTP`, `Multiseq (C<=4)`, and `INT8 Tensor Core Prefill`
//      (`0-ULP` `Solo == MTP == DFlash2`!).
//   4. `STACK: 0`, `STL/LDL: 0`, `0` odd-UR `LDGSTS` across `sm_120a` and `sm_121a`.

namespace q4_bq {

static constexpr int kFmtQ8  = 0;
static constexpr int kFmtQ6  = 1;
static constexpr int kFmtQ4  = 2;
static constexpr int kFmtFp8 = 3;

__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t subtile8_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subtile8_sum_f32(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subtile16_sum_f32(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t dp4a_x4(uint4 w, int4 x) {
    int32_t d = __dp4a(static_cast<int32_t>(w.x), x.x, 0);
    d = __dp4a(static_cast<int32_t>(w.y), x.y, d);
    d = __dp4a(static_cast<int32_t>(w.z), x.z, d);
    d = __dp4a(static_cast<int32_t>(w.w), x.w, d);
    return d;
}

__device__ __forceinline__ void unpack16_fp8_f32(uint4 w16, float wf[16]) {
    fp8x4_e4m3_to_f32x4(w16.x, wf[0],  wf[1],  wf[2],  wf[3]);
    fp8x4_e4m3_to_f32x4(w16.y, wf[4],  wf[5],  wf[6],  wf[7]);
    fp8x4_e4m3_to_f32x4(w16.z, wf[8],  wf[9],  wf[10], wf[11]);
    fp8x4_e4m3_to_f32x4(w16.w, wf[12], wf[13], wf[14], wf[15]);
}

__device__ __forceinline__ float dot16_unpacked_f32(const float wf[16], const float4* __restrict__ xp4) {
    const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
    float s = fmaf(wf[3],  x0.w, fmaf(wf[2],  x0.z, fmaf(wf[1],  x0.y, wf[0] * x0.x)));
    s = fmaf(wf[7],  x1.w, fmaf(wf[6],  x1.z, fmaf(wf[5],  x1.y, fmaf(wf[4],  x1.x, s))));
    s = fmaf(wf[11], x2.w, fmaf(wf[10], x2.z, fmaf(wf[9],  x2.y, fmaf(wf[8],  x2.x, s))));
    s = fmaf(wf[15], x3.w, fmaf(wf[14], x3.z, fmaf(wf[13], x3.y, fmaf(wf[12], x3.x, s))));
    return s;
}

__device__ __forceinline__ float dot16_fp8_f32(uint4 w16, const float4* __restrict__ xp4) {
    float g0, g1, g2, g3;
    const float4 x0 = xp4[0];
    fp8x4_e4m3_to_f32x4(w16.x, g0, g1, g2, g3);
    float s = fmaf(g3, x0.w, fmaf(g2, x0.z, fmaf(g1, x0.y, g0 * x0.x)));
    const float4 x1 = xp4[1];
    fp8x4_e4m3_to_f32x4(w16.y, g0, g1, g2, g3);
    s = fmaf(g3, x1.w, fmaf(g2, x1.z, fmaf(g1, x1.y, fmaf(g0, x1.x, s))));
    const float4 x2 = xp4[2];
    fp8x4_e4m3_to_f32x4(w16.z, g0, g1, g2, g3);
    s = fmaf(g3, x2.w, fmaf(g2, x2.z, fmaf(g1, x2.y, fmaf(g0, x2.x, s))));
    const float4 x3 = xp4[3];
    fp8x4_e4m3_to_f32x4(w16.w, g0, g1, g2, g3);
    s = fmaf(g3, x3.w, fmaf(g2, x3.z, fmaf(g1, x3.y, fmaf(g0, x3.x, s))));
    return s;
}

// Unpack 4 weights (`int8x4` in `uint32_t`) for `lane` (`0..31`) inside 128-element block `cb`.
__device__ __forceinline__ uint32_t load_w4_i8(
    int fmt,
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    size_t row,
    int cols,
    int cb,
    int lane) {
    if (fmt == kFmtQ8) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_main) + (row * static_cast<size_t>(cols)) + cb * 128);
        return ld_stream_u32(p + lane);
    } else if (fmt == kFmtQ4) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_main) + (row * static_cast<size_t>(cols >> 1)) + cb * 64);
        const uint32_t pk = ld_stream_u32(p + (lane >> 1));
        return (lane & 1) ? ((pk & 0x0F0F0F0Fu) << 4) : (pk & 0xF0F0F0F0u);
    } else {
        const uint32_t* hi_p = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_main) + (row * static_cast<size_t>(cols >> 1)) + cb * 64);
        const uint32_t* lo_p = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_aux) + (row * static_cast<size_t>(cols >> 2)) + cb * 32);
        const uint32_t hi_pk = ld_stream_u32(hi_p + (lane >> 1));
        const uint32_t lo_pk = ld_stream_u32(lo_p + (lane >> 2));
        const uint32_t hi_part = (lane & 1) ? ((hi_pk & 0x0F0F0F0Fu) << 4) : (hi_pk & 0xF0F0F0F0u);
        const uint32_t lo_part = ((lo_pk >> ((lane & 3) * 2)) & 0x03030303u) << 2;
        return hi_part | lo_part;
    }
}

// Unpack `16` weights (`4 x int8x4` = `uint4`, corresponding to `c8 * 16 .. c8 * 16 + 15`)
// inside 128-element block `cb` (`c8` in `0..7`) using streaming global loads (`0` L1 pollution!).
// When called with `cb = cb_base + (lane >> 3)` and `c8 = lane & 7`, a 32-lane warp streams:
//   - `Q8`/`FP8`: `512` contiguous bytes (`32 x uint4`)
//   - `Q6`:       `256` contiguous `hi4` bytes (`32 x uint2`) + `128` contiguous `lo2` bytes (`32 x uint32_t`)
//   - `Q4`:       `256` contiguous bytes (`32 x uint2`)
// with ZERO duplicate loads across lanes!
__device__ __forceinline__ uint4 load_w16_tc(
    int fmt,
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    size_t row,
    int cols,
    int cb,
    int c8) {
    if (fmt == kFmtQ8 || fmt == kFmtFp8) {
        const uint4* p4 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_main) + row * static_cast<size_t>(cols) + cb * 128);
        return q4_ld_stream_u4(p4 + c8);
    } else if (fmt == kFmtQ4) {
        const uint2* p2 = reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(w_main) + row * static_cast<size_t>(cols >> 1) + cb * 64);
        const uint2 pk = q4_ld_stream_u2(p2 + c8);
        return make_uint4(
            pk.x & 0xF0F0F0F0u,
            (pk.x & 0x0F0F0F0Fu) << 4,
            pk.y & 0xF0F0F0F0u,
            (pk.y & 0x0F0F0F0Fu) << 4);
    } else {
        const uint2* hi_p2 = reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(w_main) + row * static_cast<size_t>(cols >> 1) + cb * 64);
        const uint32_t* lo_p = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_aux) + row * static_cast<size_t>(cols >> 2) + cb * 32);
        const uint2 hi = q4_ld_stream_u2(hi_p2 + c8);
        const uint32_t lo = ld_stream_u32(lo_p + c8);
        return make_uint4(
            (hi.x & 0xF0F0F0F0u) | ((lo << 2) & 0x0C0C0C0Cu),
            ((hi.x & 0x0F0F0F0Fu) << 4) | (lo & 0x0C0C0C0Cu),
            (hi.y & 0xF0F0F0F0u) | ((lo >> 2) & 0x0C0C0C0Cu),
            ((hi.y & 0x0F0F0F0Fu) << 4) | ((lo >> 4) & 0x0C0C0C0Cu));
    }
}

__device__ __forceinline__ void quant_x128_warp_i8(
    const float* __restrict__ x_row,
    int cb,
    int lane,
    int32_t* __restrict__ dst_q32,
    float* __restrict__ dst_sc) {
    const float4 xv = reinterpret_cast<const float4*>(x_row + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) dst_sc[cb] = sc;
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
    dst_q32[cb * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ float apply_post_op(float v, int post_op) {
    if (post_op == 1) return silu_f32(v * 0.25f);
    if (post_op == 2) return sigmoid_f32(v);
    return v;
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(s_addr));
#else
    (void)smem_ptr;
    r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void mma_fp8_tc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    q4_mma_m16n8k32_fp8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, nullptr, nullptr, nullptr, nullptr);
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

} // namespace q4_bq

// BQ1. High-Occupancy 8-Warp/CTA Per-Row Block-128 FP8 E4M3 Activation Quantizer
// (`[M, cols] -> x_e4m3_u32 [M, cols/4], x_sc [M, cols/128]`).
// Grid: `(ceil((cols / 128) / 8), M)`, Block: `256` (`8` warps/CTA -> `32–48` warps/SM, `8x` fewer CTAs!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_fp8_quant_act(
    const float* __restrict__ x_f32,
    uint32_t* __restrict__ x_e4m3_u32,
    float* __restrict__ x_sc,
    int cols) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int cb = static_cast<int>(blockIdx.x) * 8 + warp;
    const int n_cb = cols >> 7;
    if (cb >= n_cb) return;
    const int m = static_cast<int>(blockIdx.y);
    const float4 xv = reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(m) * cols + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_sc[static_cast<size_t>(m) * n_cb + cb] = sc;
    x_e4m3_u32[static_cast<size_t>(m) * (cols >> 2) + cb * 32 + lane] =
        q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
}

// BQ1b. High-Occupancy 8-Warp/CTA Per-Row Block-128 INT8 Activation Quantizer
// (`[M, cols] -> x_q_i32 [M, cols/4], x_sc [M, cols/128]`).
// Grid: `(ceil((cols / 128) / 8), M)`, Block: `256` (`8` warps/CTA -> `8x` fewer CTAs in Prefill & Verify!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_i8_quant_act_w8(
    const float* __restrict__ x_f32,
    int32_t* __restrict__ x_q_i32,
    float* __restrict__ x_sc,
    int cols) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int cb = static_cast<int>(blockIdx.x) * 8 + warp;
    const int n_cb = cols >> 7;
    if (cb >= n_cb) return;
    const int m = static_cast<int>(blockIdx.y);
    q4_bq::quant_x128_warp_i8(
        x_f32 + static_cast<size_t>(m) * cols,
        cb,
        lane,
        x_q_i32 + static_cast<size_t>(m) * (cols >> 2),
        x_sc + static_cast<size_t>(m) * n_cb);
}

// BQ2. 4-Block Vectorized Streaming Large-Row (`rows > 640 || cols < 2048`) Quantized GEMV.
// Each warp (`32` lanes = `4` subtiles x `8` lanes) streams `4` consecutive 128-element blocks
// (`512` columns = `256..512 B/row`) per loop step using `128-bit`/`64-bit` `.cs` loads with ZERO
// duplicate lane reads, then accumulates on `lane == 0` in exact `cb = 0..n_cb-1` FMA order (`0-ULP`!).
// Grid: `(ceil(rows / 16), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_gemv_b8(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16, // [rows, cols / 128]
    const float* __restrict__ x_f32,       // [B, cols]
    const int32_t* __restrict__ xq_pre,    // [B, cols / 4] or nullptr when B == 1
    const float* __restrict__ xsc_pre,     // [B, cols / 128] or nullptr when B == 1
    float* __restrict__ y,                 // [B, rows]
    int rows,
    int cols,
    int B,
    int fmt,
    int post_op) {
    using namespace q4_bq;
    __shared__ int32_t sx_q[2048];   // max cols = 8192 -> 2048 i32 (`8 KiB`)
    __shared__ float sx_sc[8][64];   // max 8 tokens x 64 blocks (`2 KiB`, `0` local array spills `STACK: 0`)

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_cb = lane >> 3; // 0..3
    const int c8 = lane & 7;      // 0..7
    const int n_cb = cols >> 7;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8) {
        if (xq_pre == nullptr) {
            for (int cb = warp; cb < n_cb; cb += 8) {
                quant_x128_warp_i8(x_f32 + static_cast<size_t>(b0) * cols, cb, lane, sx_q, sx_sc[0]);
            }
            __syncthreads();
            xq_ptr = sx_q;
            xsc_ptr = sx_sc[0];
        } else if (cnt > 1) {
            if (warp < cnt) {
                for (int cb = lane; cb < n_cb; cb += 32) {
                    sx_sc[warp][cb] = xsc_pre[static_cast<size_t>(b0 + warp) * n_cb + cb];
                }
            }
            __syncthreads();
        }
    }

    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    if (r0 >= rows) return;
    const int r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;

    float acc0_s = 0.0f;
    float acc1_s = 0.0f;

    if (fmt == kFmtFp8) {
        int cb = 0;
        for (; cb + 3 < n_cb; cb += 4) {
            const uint4 w0 = load_w16_tc(kFmtFp8, w_main, nullptr, static_cast<size_t>(r0), cols, cb + sub_cb, c8);
            const uint4 w1 = load_w16_tc(kFmtFp8, w_main, nullptr, static_cast<size_t>(r1), cols, cb + sub_cb, c8);
            float wf0[16], wf1[16];
            unpack16_fp8_f32(w0, wf0);
            unpack16_fp8_f32(w1, wf1);
            const float sw0 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r0) * n_cb + cb + sub_cb]) : 0.0f;
            const float sw1 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r1) * n_cb + cb + sub_cb]) : 0.0f;
            if (cnt == 1) {
                const float4* xp4 = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b0) * cols + cb * 128) + lane * 4;
                const float s0 = subtile8_sum_f32(dot16_unpacked_f32(wf0, xp4));
                const float s1 = subtile8_sum_f32(dot16_unpacked_f32(wf1, xp4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    const float fk0 = __shfl_sync(0xffffffffu, s0, src);
                    const float sk0 = __shfl_sync(0xffffffffu, sw0, src);
                    const float fk1 = __shfl_sync(0xffffffffu, s1, src);
                    const float sk1 = __shfl_sync(0xffffffffu, sw1, src);
                    if (lane == 0) {
                        acc0_s = fmaf(fk0, sk0, acc0_s);
                        acc1_s = fmaf(fk1, sk1, acc1_s);
                    }
                }
            } else {
                for (int u = 0; u < cnt; ++u) {
                    const float4* xp4 = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b0 + u) * cols + cb * 128) + lane * 4;
                    const float s0 = subtile8_sum_f32(dot16_unpacked_f32(wf0, xp4));
                    const float s1 = subtile8_sum_f32(dot16_unpacked_f32(wf1, xp4));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int src = k * 8;
                        const float fk0 = __shfl_sync(0xffffffffu, s0, src);
                        const float sk0 = __shfl_sync(0xffffffffu, sw0, src);
                        const float fk1 = __shfl_sync(0xffffffffu, s1, src);
                        const float sk1 = __shfl_sync(0xffffffffu, sw1, src);
                        if (lane == u) {
                            acc0_s = fmaf(fk0, sk0, acc0_s);
                            acc1_s = fmaf(fk1, sk1, acc1_s);
                        }
                    }
                }
            }
        }
        for (; cb < n_cb; ++cb) {
            const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(w_main) + static_cast<size_t>(r0) * cols);
            const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(w_main) + static_cast<size_t>(r1) * cols);
            float g0, g1, g2, g3, h0, h1, h2, h3;
            fp8x4_e4m3_to_f32x4(ld_stream_u32(wp0 + cb * 32 + lane), g0, g1, g2, g3);
            fp8x4_e4m3_to_f32x4(ld_stream_u32(wp1 + cb * 32 + lane), h0, h1, h2, h3);
            const float sw0 = f16_to_f32(w_sc_f16[static_cast<size_t>(r0) * n_cb + cb]);
            const float sw1 = f16_to_f32(w_sc_f16[static_cast<size_t>(r1) * n_cb + cb]);
            for (int u = 0; u < cnt; ++u) {
                const float4 xv = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b0 + u) * cols + cb * 128)[lane];
                const float s0 = warp_sum(fmaf(g3, xv.w, fmaf(g2, xv.z, fmaf(g1, xv.y, g0 * xv.x))));
                const float s1 = warp_sum(fmaf(h3, xv.w, fmaf(h2, xv.z, fmaf(h1, xv.y, h0 * xv.x))));
                if (lane == u) {
                    acc0_s = fmaf(s0, sw0, acc0_s);
                    acc1_s = fmaf(s1, sw1, acc1_s);
                }
            }
        }
    } else {
        const int q_stride = cols >> 2;
        int cb = 0;
        for (; cb + 3 < n_cb; cb += 4) {
            const uint4 w0 = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r0), cols, cb + sub_cb, c8);
            const uint4 w1 = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r1), cols, cb + sub_cb, c8);
            const float sw0 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r0) * n_cb + cb + sub_cb]) : 0.0f;
            const float sw1 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r1) * n_cb + cb + sub_cb]) : 0.0f;
            if (cnt == 1) {
                const int4 x16 = reinterpret_cast<const int4*>(
                    xq_ptr + static_cast<size_t>(b0 * static_cast<int>(xq_pre != nullptr)) * q_stride + cb * 32)[lane];
                const float xs = (c8 == 0)
                    ? xsc_ptr[static_cast<size_t>(b0 * static_cast<int>(xq_pre != nullptr)) * n_cb + cb + sub_cb]
                    : 0.0f;
                const float fd0 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
                const float fd1 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w1, x16)));
                const float psc0 = sw0 * xs;
                const float psc1 = sw1 * xs;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    const float fk0 = __shfl_sync(0xffffffffu, fd0, src);
                    const float sk0 = __shfl_sync(0xffffffffu, psc0, src);
                    const float fk1 = __shfl_sync(0xffffffffu, fd1, src);
                    const float sk1 = __shfl_sync(0xffffffffu, psc1, src);
                    if (lane == 0) {
                        acc0_s = fmaf(fk0, sk0, acc0_s);
                        acc1_s = fmaf(fk1, sk1, acc1_s);
                    }
                }
            } else {
                float sw0_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sw1_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    sw0_v[k] = __shfl_sync(0xffffffffu, sw0, src);
                    sw1_v[k] = __shfl_sync(0xffffffffu, sw1, src);
                }
                for (int u = 0; u < cnt; ++u) {
                    const int4 x16 = reinterpret_cast<const int4*>(
                        xq_ptr + static_cast<size_t>(b0 + u) * q_stride + cb * 32)[lane];
                    const float fd0 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
                    const float fd1 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w1, x16)));
                    const float* xsc_u = sx_sc[u] + cb;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int src = k * 8;
                        const float fk0 = __shfl_sync(0xffffffffu, fd0, src);
                        const float fk1 = __shfl_sync(0xffffffffu, fd1, src);
                        if (lane == u) {
                            const float xsk = xsc_u[k];
                            acc0_s = fmaf(fk0, sw0_v[k] * xsk, acc0_s);
                            acc1_s = fmaf(fk1, sw1_v[k] * xsk, acc1_s);
                        }
                    }
                }
            }
        }
        for (; cb < n_cb; ++cb) {
            const int32_t w0 = static_cast<int32_t>(load_w4_i8(fmt, w_main, w_aux, static_cast<size_t>(r0), cols, cb, lane));
            const int32_t w1 = static_cast<int32_t>(load_w4_i8(fmt, w_main, w_aux, static_cast<size_t>(r1), cols, cb, lane));
            const float sw0 = f16_to_f32(w_sc_f16[static_cast<size_t>(r0) * n_cb + cb]);
            const float sw1 = f16_to_f32(w_sc_f16[static_cast<size_t>(r1) * n_cb + cb]);
            for (int u = 0; u < cnt; ++u) {
                const int b_idx = (cnt == 1 && xq_pre == nullptr) ? 0 : (b0 + u);
                const int32_t x4 = xq_ptr[static_cast<size_t>(b_idx) * q_stride + cb * 32 + lane];
                const float xs = (cnt > 1) ? sx_sc[u][cb] : xsc_ptr[static_cast<size_t>(b_idx) * n_cb + cb];
                const int32_t d0 = warp_sum_i32(__dp4a(w0, x4, 0));
                const int32_t d1 = warp_sum_i32(__dp4a(w1, x4, 0));
                if (lane == u) {
                    acc0_s = fmaf(static_cast<float>(d0), sw0 * xs, acc0_s);
                    acc1_s = fmaf(static_cast<float>(d1), sw1 * xs, acc1_s);
                }
            }
        }
    }

    if (lane < cnt) {
        y[static_cast<size_t>(b0 + lane) * rows + r0] = apply_post_op(acc0_s, post_op);
        if (r0 + 1 < rows) {
            y[static_cast<size_t>(b0 + lane) * rows + r0 + 1] = apply_post_op(acc1_s, post_op);
        }
    }
}

// BQ2b. High-Occupancy 1-Row/Warp (`8` Rows/CTA) Quantized GEMV for `rows <= 4096, cols <= 4096`
// (`out_proj [2048, 4096]`, `o_proj [2048, 4096]`, `shared_down_proj [2048, 512]`, `ple_val_proj [2048, 2048]`, `in_proj_z [4096, 2048]`).
// Doubles active CTAs (`256` CTAs at `rows=2048` vs `128` CTAs!) with `4.38 KiB` SMEM -> `5–6 CTAs/SM` (`40–48 warps/SM`,
// 100% Wave-1 co-resident across `110` SMs, `0-ULP` identical to `q4_bq_gemv_b8`!).
// Grid: `(ceil(rows / 8), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_gemv_1r_b8(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    float* __restrict__ y,
    int rows,
    int cols,
    int B,
    int fmt,
    int post_op) {
    using namespace q4_bq;
    __shared__ int32_t sx_q[1024]; // max cols = 4096 -> 1024 i32 (`4 KiB`)
    __shared__ float sx_sc[8][32]; // max 8 tokens x 32 blocks (`1 KiB`, `0` local array spills `STACK: 0`)

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    const int n_cb = cols >> 7;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8) {
        if (xq_pre == nullptr) {
            for (int cb = warp; cb < n_cb; cb += 8) {
                quant_x128_warp_i8(x_f32 + static_cast<size_t>(b0) * cols, cb, lane, sx_q, sx_sc[0]);
            }
            __syncthreads();
            xq_ptr = sx_q;
            xsc_ptr = sx_sc[0];
        } else if (cnt > 1) {
            if (warp < cnt && lane < n_cb) {
                sx_sc[warp][lane] = xsc_pre[static_cast<size_t>(b0 + warp) * n_cb + lane];
            }
            __syncthreads();
        }
    }

    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= rows) return;

    float acc_s = 0.0f;
    if (fmt == kFmtFp8) {
        int cb = 0;
        for (; cb + 3 < n_cb; cb += 4) {
            const uint4 w0 = load_w16_tc(kFmtFp8, w_main, nullptr, static_cast<size_t>(r), cols, cb + sub_cb, c8);
            const float sw0 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r) * n_cb + cb + sub_cb]) : 0.0f;
            if (cnt == 1) {
                const float4* xp4 = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b0) * cols + cb * 128) + lane * 4;
                const float s0 = subtile8_sum_f32(dot16_fp8_f32(w0, xp4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    const float fk0 = __shfl_sync(0xffffffffu, s0, src);
                    const float sk0 = __shfl_sync(0xffffffffu, sw0, src);
                    if (lane == 0) acc_s = fmaf(fk0, sk0, acc_s);
                }
            } else {
                for (int u = 0; u < cnt; ++u) {
                    const float4* xp4 = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b0 + u) * cols + cb * 128) + lane * 4;
                    const float s0 = subtile8_sum_f32(dot16_fp8_f32(w0, xp4));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int src = k * 8;
                        const float fk0 = __shfl_sync(0xffffffffu, s0, src);
                        const float sk0 = __shfl_sync(0xffffffffu, sw0, src);
                        if (lane == u) acc_s = fmaf(fk0, sk0, acc_s);
                    }
                }
            }
        }
        for (; cb < n_cb; ++cb) {
            const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(w_main) + static_cast<size_t>(r) * cols);
            float g0, g1, g2, g3;
            fp8x4_e4m3_to_f32x4(ld_stream_u32(wp0 + cb * 32 + lane), g0, g1, g2, g3);
            const float sw0 = f16_to_f32(w_sc_f16[static_cast<size_t>(r) * n_cb + cb]);
            for (int u = 0; u < cnt; ++u) {
                const float4 xv = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b0 + u) * cols + cb * 128)[lane];
                const float s0 = warp_sum(fmaf(g3, xv.w, fmaf(g2, xv.z, fmaf(g1, xv.y, g0 * xv.x))));
                if (lane == u) acc_s = fmaf(s0, sw0, acc_s);
            }
        }
    } else {
        const int q_stride = cols >> 2;
        int cb = 0;
        for (; cb + 3 < n_cb; cb += 4) {
            const uint4 w0 = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r), cols, cb + sub_cb, c8);
            const float sw0 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r) * n_cb + cb + sub_cb]) : 0.0f;
            if (cnt == 1) {
                const int4 x16 = reinterpret_cast<const int4*>(
                    xq_ptr + static_cast<size_t>(b0 * static_cast<int>(xq_pre != nullptr)) * q_stride + cb * 32)[lane];
                const float xs = (c8 == 0)
                    ? xsc_ptr[static_cast<size_t>(b0 * static_cast<int>(xq_pre != nullptr)) * n_cb + cb + sub_cb]
                    : 0.0f;
                const float fd0 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
                const float psc0 = sw0 * xs;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    const float fk0 = __shfl_sync(0xffffffffu, fd0, src);
                    const float sk0 = __shfl_sync(0xffffffffu, psc0, src);
                    if (lane == 0) acc_s = fmaf(fk0, sk0, acc_s);
                }
            } else {
                float sw0_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sw0_v[k] = __shfl_sync(0xffffffffu, sw0, k * 8);
                }
                for (int u = 0; u < cnt; ++u) {
                    const int4 x16 = reinterpret_cast<const int4*>(
                        xq_ptr + static_cast<size_t>(b0 + u) * q_stride + cb * 32)[lane];
                    const float fd0 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
                    const float* xsc_u = sx_sc[u] + cb;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float fk0 = __shfl_sync(0xffffffffu, fd0, k * 8);
                        if (lane == u) acc_s = fmaf(fk0, sw0_v[k] * xsc_u[k], acc_s);
                    }
                }
            }
        }
        for (; cb < n_cb; ++cb) {
            const int32_t w0 = static_cast<int32_t>(load_w4_i8(fmt, w_main, w_aux, static_cast<size_t>(r), cols, cb, lane));
            const float sw0 = f16_to_f32(w_sc_f16[static_cast<size_t>(r) * n_cb + cb]);
            for (int u = 0; u < cnt; ++u) {
                const int b_idx = (cnt == 1 && xq_pre == nullptr) ? 0 : (b0 + u);
                const int32_t x4 = xq_ptr[static_cast<size_t>(b_idx) * q_stride + cb * 32 + lane];
                const float xs = (cnt > 1) ? sx_sc[u][cb] : xsc_ptr[static_cast<size_t>(b_idx) * n_cb + cb];
                const int32_t d0 = warp_sum_i32(__dp4a(w0, x4, 0));
                if (lane == u) acc_s = fmaf(static_cast<float>(d0), sw0 * xs, acc_s);
            }
        }
    }

    if (lane < cnt) {
        y[static_cast<size_t>(b0 + lane) * rows + r] = apply_post_op(acc_s, post_op);
    }
}

// BQ2c. Fused Up-To-4-Target Multi-Projection Quantized GEMV (`cols = 2048`).
// Fuses GDN `in_proj_qkv [8192] + in_proj_z [4096]` (`-30` launches/step) and QSA
// `q_proj [8192] + k_proj [512] + v_proj [512] + index_qk_proj [640]` (`-30` launches/step)
// into ONE full-GPU saturated wave (`768` / `616` CTAs) with a single shared `x` read (`100% 0-ULP`!).
// Requires each `rows_i` to be a multiple of `16` (or `0` when unused).
// Grid: `(ceil((r0+r1+r2+r3) / 16), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_gemv_multi4_b8(
    const void* __restrict__ wm0, const void* __restrict__ wa0, const uint16_t* __restrict__ ws0, float* __restrict__ y0, int rows0,
    const void* __restrict__ wm1, const void* __restrict__ wa1, const uint16_t* __restrict__ ws1, float* __restrict__ y1, int rows1,
    const void* __restrict__ wm2, const void* __restrict__ wa2, const uint16_t* __restrict__ ws2, float* __restrict__ y2, int rows2,
    const void* __restrict__ wm3, const void* __restrict__ wa3, const uint16_t* __restrict__ ws3, float* __restrict__ y3, int rows3,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    int cols,
    int B,
    int fmt) {
    using namespace q4_bq;
    __shared__ int32_t sx_q[512];    // cols = 2048 -> 512 i32 (`2 KiB`)
    __shared__ float sx_sc[8][16];   // `512 B` (`2.50 KiB` total SMEM -> `6 CTAs/SM`, `STACK: 0`!)

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    const int n_cb = cols >> 7;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8) {
        if (xq_pre == nullptr) {
            for (int cb = warp; cb < n_cb; cb += 8) {
                quant_x128_warp_i8(x_f32 + static_cast<size_t>(b0) * cols, cb, lane, sx_q, sx_sc[0]);
            }
            __syncthreads();
            xq_ptr = sx_q;
            xsc_ptr = sx_sc[0];
        } else if (cnt > 1) {
            if (warp < cnt && lane < n_cb) {
                sx_sc[warp][lane] = xsc_pre[static_cast<size_t>(b0 + warp) * n_cb + lane];
            }
            __syncthreads();
        }
    }

    const int vr0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int e0 = rows0;
    const int e1 = e0 + rows1;
    const int e2 = e1 + rows2;
    const int e3 = e2 + rows3;
    if (vr0 >= e3) return;

    const void* w_main = wm0;
    const void* w_aux = wa0;
    const uint16_t* w_sc_f16 = ws0;
    float* y = y0;
    int rows = rows0;
    int r0 = vr0;
    if (vr0 >= e2) {
        w_main = wm3; w_aux = wa3; w_sc_f16 = ws3; y = y3; rows = rows3; r0 = vr0 - e2;
    } else if (vr0 >= e1) {
        w_main = wm2; w_aux = wa2; w_sc_f16 = ws2; y = y2; rows = rows2; r0 = vr0 - e1;
    } else if (vr0 >= e0) {
        w_main = wm1; w_aux = wa1; w_sc_f16 = ws1; y = y1; rows = rows1; r0 = vr0 - e0;
    }
    const int r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;

    float acc0_s = 0.0f, acc1_s = 0.0f;
    if (fmt == kFmtFp8) {
        for (int cb = 0; cb < n_cb; cb += 4) {
            const uint4 w0 = load_w16_tc(kFmtFp8, w_main, nullptr, static_cast<size_t>(r0), cols, cb + sub_cb, c8);
            const uint4 w1 = load_w16_tc(kFmtFp8, w_main, nullptr, static_cast<size_t>(r1), cols, cb + sub_cb, c8);
            const float sw0 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r0) * n_cb + cb + sub_cb]) : 0.0f;
            const float sw1 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r1) * n_cb + cb + sub_cb]) : 0.0f;
            if (cnt == 1) {
                const float4* xp4 = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b0) * cols + cb * 128) + lane * 4;
                const float s0 = subtile8_sum_f32(dot16_fp8_f32(w0, xp4));
                const float s1 = subtile8_sum_f32(dot16_fp8_f32(w1, xp4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    const float fk0 = __shfl_sync(0xffffffffu, s0, src);
                    const float sk0 = __shfl_sync(0xffffffffu, sw0, src);
                    const float fk1 = __shfl_sync(0xffffffffu, s1, src);
                    const float sk1 = __shfl_sync(0xffffffffu, sw1, src);
                    if (lane == 0) {
                        acc0_s = fmaf(fk0, sk0, acc0_s);
                        acc1_s = fmaf(fk1, sk1, acc1_s);
                    }
                }
            } else {
                for (int u = 0; u < cnt; ++u) {
                    const float4* xp4 = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b0 + u) * cols + cb * 128) + lane * 4;
                    const float s0 = subtile8_sum_f32(dot16_fp8_f32(w0, xp4));
                    const float s1 = subtile8_sum_f32(dot16_fp8_f32(w1, xp4));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int src = k * 8;
                        const float fk0 = __shfl_sync(0xffffffffu, s0, src);
                        const float sk0 = __shfl_sync(0xffffffffu, sw0, src);
                        const float fk1 = __shfl_sync(0xffffffffu, s1, src);
                        const float sk1 = __shfl_sync(0xffffffffu, sw1, src);
                        if (lane == u) {
                            acc0_s = fmaf(fk0, sk0, acc0_s);
                            acc1_s = fmaf(fk1, sk1, acc1_s);
                        }
                    }
                }
            }
        }
    } else {
        const int q_stride = cols >> 2;
        for (int cb = 0; cb < n_cb; cb += 4) {
            const uint4 w0 = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r0), cols, cb + sub_cb, c8);
            const uint4 w1 = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r1), cols, cb + sub_cb, c8);
            const float sw0 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r0) * n_cb + cb + sub_cb]) : 0.0f;
            const float sw1 = (c8 == 0) ? f16_to_f32(w_sc_f16[static_cast<size_t>(r1) * n_cb + cb + sub_cb]) : 0.0f;
            if (cnt == 1) {
                const int4 x16 = reinterpret_cast<const int4*>(
                    xq_ptr + static_cast<size_t>(b0 * static_cast<int>(xq_pre != nullptr)) * q_stride + cb * 32)[lane];
                const float xs = (c8 == 0)
                    ? xsc_ptr[static_cast<size_t>(b0 * static_cast<int>(xq_pre != nullptr)) * n_cb + cb + sub_cb]
                    : 0.0f;
                const float fd0 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
                const float fd1 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w1, x16)));
                const float psc0 = sw0 * xs;
                const float psc1 = sw1 * xs;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int src = k * 8;
                    const float fk0 = __shfl_sync(0xffffffffu, fd0, src);
                    const float sk0 = __shfl_sync(0xffffffffu, psc0, src);
                    const float fk1 = __shfl_sync(0xffffffffu, fd1, src);
                    const float sk1 = __shfl_sync(0xffffffffu, psc1, src);
                    if (lane == 0) {
                        acc0_s = fmaf(fk0, sk0, acc0_s);
                        acc1_s = fmaf(fk1, sk1, acc1_s);
                    }
                }
            } else {
                float sw0_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sw1_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sw0_v[k] = __shfl_sync(0xffffffffu, sw0, k * 8);
                    sw1_v[k] = __shfl_sync(0xffffffffu, sw1, k * 8);
                }
                for (int u = 0; u < cnt; ++u) {
                    const int4 x16 = reinterpret_cast<const int4*>(
                        xq_ptr + static_cast<size_t>(b0 + u) * q_stride + cb * 32)[lane];
                    const float fd0 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
                    const float fd1 = static_cast<float>(subtile8_sum_i32(dp4a_x4(w1, x16)));
                    const float* xsc_u = sx_sc[u] + cb;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float fk0 = __shfl_sync(0xffffffffu, fd0, k * 8);
                        const float fk1 = __shfl_sync(0xffffffffu, fd1, k * 8);
                        if (lane == u) {
                            const float xsk = xsc_u[k];
                            acc0_s = fmaf(fk0, sw0_v[k] * xsk, acc0_s);
                            acc1_s = fmaf(fk1, sw1_v[k] * xsk, acc1_s);
                        }
                    }
                }
            }
        }
    }

    if (lane < cnt) {
        y[static_cast<size_t>(b0 + lane) * rows + r0] = acc0_s;
        if (r0 + 1 < rows) y[static_cast<size_t>(b0 + lane) * rows + r0 + 1] = acc1_s;
    }
}

// BQ3. 16-Block/CTA Cooperative 4-Warp/Row Small-Row (`rows <= 640 && cols >= 2048`) Quantized GEMV.
// Each row's 4 warps cover `16` blocks (`2,048` columns!) per step via `load_w16_tc`, then reduce
// in exact `cb = 0..n_cb-1` FMA order (`100%` `0-ULP` identical to `q4_bq_gemv_b8` & `Prefill TC`!).
// Grid: `(ceil(rows / 2), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_gemv_small_b8(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    float* __restrict__ y,
    int rows,
    int cols,
    int B,
    int fmt,
    int post_op) {
    using namespace q4_bq;
    __shared__ int32_t sx_q[2048];
    __shared__ float sx_sc[64];
    __shared__ uint32_t s_cb_raw[2][8][64]; // 4 KiB
    __shared__ float s_wsc[2][64];          // 512 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    const int n_cb = cols >> 7;

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8 && xq_pre == nullptr) {
        for (int cb = warp; cb < n_cb; cb += 8) {
            quant_x128_warp_i8(x_f32, cb, lane, sx_q, sx_sc);
        }
        __syncthreads();
        xq_ptr = sx_q;
        xsc_ptr = sx_sc;
    }

    const int base_r = static_cast<int>(blockIdx.x) * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (base_r >= rows || cnt <= 0) return;

    const int sub = warp >> 2;  // 0 or 1
    const int sub_w = warp & 3; // 0..3
    const int r = (base_r + sub < rows) ? (base_r + sub) : base_r;

    for (int cb = sub_w * 32 + lane; cb < n_cb; cb += 128) {
        s_wsc[sub][cb] = f16_to_f32(w_sc_f16[static_cast<size_t>(r) * n_cb + cb]);
    }

    if (fmt == kFmtFp8) {
        for (int cb_base = sub_w * 4; cb_base < n_cb; cb_base += 16) {
            const int cb = cb_base + sub_cb;
            if (cb < n_cb) {
                const uint4 w16 = load_w16_tc(kFmtFp8, w_main, nullptr, static_cast<size_t>(r), cols, cb, c8);
                if (cnt == 1) {
                    const float4* xp4 = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b0) * cols + cb_base * 128) + lane * 4;
                    const float s = subtile8_sum_f32(dot16_fp8_f32(w16, xp4));
                    if (c8 == 0) s_cb_raw[sub][0][cb] = __float_as_uint(s);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        if (u < cnt) {
                            const float4* xp4 = reinterpret_cast<const float4*>(
                                x_f32 + static_cast<size_t>(b0 + u) * cols + cb_base * 128) + lane * 4;
                            const float s = subtile8_sum_f32(dot16_fp8_f32(w16, xp4));
                            if (c8 == 0) s_cb_raw[sub][u][cb] = __float_as_uint(s);
                        }
                    }
                }
            }
        }
    } else {
        const int q_stride = cols >> 2;
        for (int cb_base = sub_w * 4; cb_base < n_cb; cb_base += 16) {
            const int cb = cb_base + sub_cb;
            if (cb < n_cb) {
                const uint4 w16 = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r), cols, cb, c8);
                if (cnt == 1) {
                    const int4 x16 = reinterpret_cast<const int4*>(
                        xq_ptr + static_cast<size_t>(b0) * q_stride + cb_base * 32)[lane];
                    const int32_t d = subtile8_sum_i32(dp4a_x4(w16, x16));
                    if (c8 == 0) s_cb_raw[sub][0][cb] = static_cast<uint32_t>(d);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        if (u < cnt) {
                            const int4 x16 = reinterpret_cast<const int4*>(
                                xq_ptr + static_cast<size_t>(b0 + u) * q_stride + cb_base * 32)[lane];
                            const int32_t d = subtile8_sum_i32(dp4a_x4(w16, x16));
                            if (c8 == 0) s_cb_raw[sub][u][cb] = static_cast<uint32_t>(d);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        const int esub = tid >> 3;
        const int u = tid & 7;
        const int er = base_r + esub;
        if (u < cnt && er < rows) {
            float acc = 0.0f;
            if (fmt == kFmtFp8) {
                for (int cb = 0; cb < n_cb; ++cb) {
                    acc = fmaf(__uint_as_float(s_cb_raw[esub][u][cb]), s_wsc[esub][cb], acc);
                }
            } else {
                const float* xsc_u = xsc_ptr + static_cast<size_t>(b0 + u) * n_cb;
                for (int cb = 0; cb < n_cb; ++cb) {
                    const int32_t d = static_cast<int32_t>(s_cb_raw[esub][u][cb]);
                    acc = fmaf(static_cast<float>(d), s_wsc[esub][cb] * xsc_u[cb], acc);
                }
            }
            y[static_cast<size_t>(b0 + u) * rows + er] = apply_post_op(acc, post_op);
        }
    }
}

// BQ4. Single-Pass Loop-Free Fused Shared-Expert `gate_proj + up_proj + SwiGLU` (`[512, 2048]`).
// `4` warps/row x `4` blocks/warp = `16` blocks (`2,048` cols) streamed in 1 single pass (`0-ULP`!).
// Grid: `(rows / 2, ceil(B / 8))` (`256` CTAs), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 3) q4_bq_shared_gate_up_swiglu_b8(
    const void* __restrict__ wg_main,
    const void* __restrict__ wg_aux,
    const uint16_t* __restrict__ wg_sc_f16,
    const void* __restrict__ wu_main,
    const void* __restrict__ wu_aux,
    const uint16_t* __restrict__ wu_sc_f16,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    float* __restrict__ mid_out,
    int rows,
    int cols,
    int B,
    int fmt) {
    using namespace q4_bq;
    __shared__ int32_t sx_q[512];            // cols = 2048 -> 512 i32 (`2 KiB`)
    __shared__ float sx_sc[16];              // 16 blocks (`64 B`)
    __shared__ uint32_t s_g[2][8][16];       // 1 KiB
    __shared__ uint32_t s_u[2][8][16];       // 1 KiB
    __shared__ float s_gsc[2][16];
    __shared__ float s_usc[2][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    const int n_cb = cols >> 7; // 16

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8 && xq_pre == nullptr) {
        for (int cb = warp; cb < n_cb; cb += 8) {
            quant_x128_warp_i8(x_f32, cb, lane, sx_q, sx_sc);
        }
        __syncthreads();
        xq_ptr = sx_q;
        xsc_ptr = sx_sc;
    }

    const int base_r = static_cast<int>(blockIdx.x) * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (base_r >= rows || cnt <= 0) return;

    const int sub = warp >> 2;
    const int sub_w = warp & 3;
    const int r = (base_r + sub < rows) ? (base_r + sub) : base_r;

    if (sub_w == 0 && lane < n_cb) {
        s_gsc[sub][lane] = f16_to_f32(wg_sc_f16[static_cast<size_t>(r) * n_cb + lane]);
        s_usc[sub][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(r) * n_cb + lane]);
    }

    const int cb_base = sub_w * 4;
    const int cb = cb_base + sub_cb;
    if (fmt == kFmtFp8) {
        const uint4 wg16 = load_w16_tc(kFmtFp8, wg_main, nullptr, static_cast<size_t>(r), cols, cb, c8);
        const uint4 wu16 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(r), cols, cb, c8);
        if (cnt == 1) {
            const float4* xp4 = reinterpret_cast<const float4*>(
                x_f32 + static_cast<size_t>(b0) * cols + cb_base * 128) + lane * 4;
            const float sg = subtile8_sum_f32(dot16_fp8_f32(wg16, xp4));
            const float su = subtile8_sum_f32(dot16_fp8_f32(wu16, xp4));
            if (c8 == 0) {
                s_g[sub][0][cb] = __float_as_uint(sg);
                s_u[sub][0][cb] = __float_as_uint(su);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const float4* xp4 = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b0 + u) * cols + cb_base * 128) + lane * 4;
                    const float sg = subtile8_sum_f32(dot16_fp8_f32(wg16, xp4));
                    const float su = subtile8_sum_f32(dot16_fp8_f32(wu16, xp4));
                    if (c8 == 0) {
                        s_g[sub][u][cb] = __float_as_uint(sg);
                        s_u[sub][u][cb] = __float_as_uint(su);
                    }
                }
            }
        }
    } else {
        const int q_stride = cols >> 2;
        const uint4 wg16 = load_w16_tc(fmt, wg_main, wg_aux, static_cast<size_t>(r), cols, cb, c8);
        const uint4 wu16 = load_w16_tc(fmt, wu_main, wu_aux, static_cast<size_t>(r), cols, cb, c8);
        if (cnt == 1) {
            const int4 x16 = reinterpret_cast<const int4*>(
                xq_ptr + static_cast<size_t>(b0) * q_stride + cb_base * 32)[lane];
            const int32_t dg = subtile8_sum_i32(dp4a_x4(wg16, x16));
            const int32_t du = subtile8_sum_i32(dp4a_x4(wu16, x16));
            if (c8 == 0) {
                s_g[sub][0][cb] = static_cast<uint32_t>(dg);
                s_u[sub][0][cb] = static_cast<uint32_t>(du);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const int4 x16 = reinterpret_cast<const int4*>(
                        xq_ptr + static_cast<size_t>(b0 + u) * q_stride + cb_base * 32)[lane];
                    const int32_t dg = subtile8_sum_i32(dp4a_x4(wg16, x16));
                    const int32_t du = subtile8_sum_i32(dp4a_x4(wu16, x16));
                    if (c8 == 0) {
                        s_g[sub][u][cb] = static_cast<uint32_t>(dg);
                        s_u[sub][u][cb] = static_cast<uint32_t>(du);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        const int esub = tid >> 3;
        const int u = tid & 7;
        const int er = base_r + esub;
        if (u < cnt && er < rows) {
            float ag = 0.0f, au = 0.0f;
            if (fmt == kFmtFp8) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    ag = fmaf(__uint_as_float(s_g[esub][u][k]), s_gsc[esub][k], ag);
                    au = fmaf(__uint_as_float(s_u[esub][u][k]), s_usc[esub][k], au);
                }
            } else {
                const float* xsc_u = xsc_ptr + static_cast<size_t>(b0 + u) * n_cb;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float xs = xsc_u[k];
                    ag = fmaf(static_cast<float>(static_cast<int32_t>(s_g[esub][u][k])), s_gsc[esub][k] * xs, ag);
                    au = fmaf(static_cast<float>(static_cast<int32_t>(s_u[esub][u][k])), s_usc[esub][k] * xs, au);
                }
            }
            mid_out[static_cast<size_t>(b0 + u) * rows + er] = silu_f32(ag) * au;
        }
    }
}

// BQ5. 5-CTAs/SM 32-Block/CTA Streaming Fused Hyper-Connection `mix_down [256, 8192]` + `block_inj [4, 8192]`.
// `1` row/CTA (`8` warps/row = `32` blocks/step -> ONLY `2` steps!) eliminates the `Grid = 130` 1-CTA/SM occupancy cliff!
// Grid: `(256 + (inj_bf16 ? 2 : 0), ceil(B / 8))`, Block: `256` (`5 CTAs/SM = 40 warps/SM`, `10,752 B` SMEM!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_hc_down_inj_b8(
    const void* __restrict__ wd_main,
    const void* __restrict__ wd_aux,
    const uint16_t* __restrict__ wd_sc_f16, // [256, 64]
    const uint16_t* __restrict__ inj_bf16,  // [4, 8192] or nullptr
    const float* __restrict__ hc_norm_f32,  // [B, 8192]
    const int32_t* __restrict__ xq_pre,     // [B, 2048] or nullptr when B == 1
    const float* __restrict__ xsc_pre,      // [B, 64] or nullptr when B == 1
    float* __restrict__ hc_low_out,         // [B, 256]
    float* __restrict__ hc_inj_out,         // [B, 4] or nullptr
    int B,
    int fmt) {
    using namespace q4_bq;
    __shared__ int32_t sx_q[2048];       // 8,192 B (aliased for `s_inj` on CTAs 256..257)
    __shared__ float sx_sc[64];          //   256 B
    __shared__ uint32_t s_cb_raw[8][64]; // 2,048 B
    __shared__ float s_wsc[64];          //   256 B (`10,752 B = 10.50 KiB` -> `5 CTAs/SM` inside `64 KiB`!)

    const int cta_x = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    // CTAs 256..257 evaluate exact BF16 `block_inj [4, 8192]` (`2` rows/CTA, matching `q4_bf16_gemv_small_pair`!)
    if (cta_x >= 256) {
        if (inj_bf16 == nullptr || hc_inj_out == nullptr) return;
        const int base_r = (cta_x - 256) * 2; // 0 or 2
        const int tid = threadIdx.x;
        const uint4* wp0 = reinterpret_cast<const uint4*>(inj_bf16 + static_cast<size_t>(base_r) * kQ4HcD) + tid;
        const uint4* wp1 = reinterpret_cast<const uint4*>(inj_bf16 + static_cast<size_t>(base_r + 1) * kQ4HcD) + tid;
        const float4* xp = reinterpret_cast<const float4*>(hc_norm_f32 + static_cast<size_t>(b0) * kQ4HcD) + tid * 2;
        constexpr int s4 = kQ4HcD >> 2;
        constexpr int n8 = kQ4HcD >> 3;
        float* s_inj = reinterpret_cast<float*>(sx_q); // [2 * 8 * 8] = 512 B
        const int w = tid >> 5;
        for (int u = 0; u < cnt; ++u) {
            const uint4* p0 = wp0;
            const uint4* p1 = wp1;
            const float4* px = xp + u * s4;
            float a0 = 0.0f, a1 = 0.0f;
            for (int i = tid; i < n8; i += 256, p0 += 256, p1 += 256, px += 512) {
                const uint4 w0 = q4_ld_stream_u4(p0);
                const uint4 w1 = q4_ld_stream_u4(p1);
                const float4 x0 = px[0], x1 = px[1];
                a0 = fmaf(bf16_to_f32(w0.x & 0xFFFFu), x0.x, a0);
                a0 = fmaf(bf16_to_f32(w0.x >> 16),     x0.y, a0);
                a0 = fmaf(bf16_to_f32(w0.y & 0xFFFFu), x0.z, a0);
                a0 = fmaf(bf16_to_f32(w0.y >> 16),     x0.w, a0);
                a0 = fmaf(bf16_to_f32(w0.z & 0xFFFFu), x1.x, a0);
                a0 = fmaf(bf16_to_f32(w0.z >> 16),     x1.y, a0);
                a0 = fmaf(bf16_to_f32(w0.w & 0xFFFFu), x1.z, a0);
                a0 = fmaf(bf16_to_f32(w0.w >> 16),     x1.w, a0);
                a1 = fmaf(bf16_to_f32(w1.x & 0xFFFFu), x0.x, a1);
                a1 = fmaf(bf16_to_f32(w1.x >> 16),     x0.y, a1);
                a1 = fmaf(bf16_to_f32(w1.y & 0xFFFFu), x0.z, a1);
                a1 = fmaf(bf16_to_f32(w1.y >> 16),     x0.w, a1);
                a1 = fmaf(bf16_to_f32(w1.z & 0xFFFFu), x1.x, a1);
                a1 = fmaf(bf16_to_f32(w1.z >> 16),     x1.y, a1);
                a1 = fmaf(bf16_to_f32(w1.w & 0xFFFFu), x1.z, a1);
                a1 = fmaf(bf16_to_f32(w1.w >> 16),     x1.w, a1);
            }
            const float v0 = warp_sum(a0);
            const float v1 = warp_sum(a1);
            if ((tid & 31) == 0) {
                s_inj[0 * 64 + u * 8 + w] = v0;
                s_inj[1 * 64 + u * 8 + w] = v1;
            }
        }
        __syncthreads();
        if (tid < 16) {
            const int sub = tid >> 3;
            const int u = tid & 7;
            if (u < cnt) {
                float tot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) tot += s_inj[sub * 64 + u * 8 + i];
                hc_inj_out[static_cast<size_t>(b0 + u) * 4u + base_r + sub] = tot;
            }
        }
        return;
    }

    // CTAs 0..255 evaluate quantized `mix_down [256, 8192]` (`2` steps x `32` blocks = `64` blocks!)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    constexpr int n_cb = 64; // 8192 / 128
    const int r = cta_x;

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8 && xq_pre == nullptr) {
        for (int cb = warp; cb < n_cb; cb += 8) {
            quant_x128_warp_i8(hc_norm_f32, cb, lane, sx_q, sx_sc);
        }
        __syncthreads();
        xq_ptr = sx_q;
        xsc_ptr = sx_sc;
    }

    if (tid < n_cb) {
        s_wsc[tid] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r) * n_cb + tid]);
    }

    if (fmt == kFmtFp8) {
        #pragma unroll 1
        for (int step = 0; step < 2; ++step) {
            const int cb_base = step * 32 + warp * 4;
            const int cb = cb_base + sub_cb;
            const uint4 w16 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r), kQ4HcD, cb, c8);
            if (cnt == 1) {
                const float4* xp4 = reinterpret_cast<const float4*>(
                    hc_norm_f32 + static_cast<size_t>(b0) * kQ4HcD + cb_base * 128) + lane * 4;
                const float s = subtile8_sum_f32(dot16_fp8_f32(w16, xp4));
                if (c8 == 0) s_cb_raw[0][cb] = __float_as_uint(s);
            } else {
                for (int u = 0; u < cnt; ++u) {
                    const float4* xp4 = reinterpret_cast<const float4*>(
                        hc_norm_f32 + static_cast<size_t>(b0 + u) * kQ4HcD + cb_base * 128) + lane * 4;
                    const float s = subtile8_sum_f32(dot16_fp8_f32(w16, xp4));
                    if (c8 == 0) s_cb_raw[u][cb] = __float_as_uint(s);
                }
            }
        }
    } else {
        constexpr int q_stride = kQ4HcD >> 2;
        #pragma unroll 1
        for (int step = 0; step < 2; ++step) {
            const int cb_base = step * 32 + warp * 4;
            const int cb = cb_base + sub_cb;
            const uint4 w16 = load_w16_tc(fmt, wd_main, wd_aux, static_cast<size_t>(r), kQ4HcD, cb, c8);
            if (cnt == 1) {
                const int4 x16 = reinterpret_cast<const int4*>(
                    xq_ptr + static_cast<size_t>(b0) * q_stride + cb_base * 32)[lane];
                const int32_t d = subtile8_sum_i32(dp4a_x4(w16, x16));
                if (c8 == 0) s_cb_raw[0][cb] = static_cast<uint32_t>(d);
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const int4 x16 = reinterpret_cast<const int4*>(
                            xq_ptr + static_cast<size_t>(b0 + u) * q_stride + cb_base * 32)[lane];
                        const int32_t d = subtile8_sum_i32(dp4a_x4(w16, x16));
                        if (c8 == 0) s_cb_raw[u][cb] = static_cast<uint32_t>(d);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < 8 && tid < cnt) {
        const int u = tid;
        float acc = 0.0f;
        if (fmt == kFmtFp8) {
            #pragma unroll 8
            for (int cb = 0; cb < n_cb; ++cb) {
                acc = fmaf(__uint_as_float(s_cb_raw[u][cb]), s_wsc[cb], acc);
            }
        } else {
            const float* xsc_u = xsc_ptr + static_cast<size_t>(b0 + u) * n_cb;
            #pragma unroll 8
            for (int cb = 0; cb < n_cb; ++cb) {
                const int32_t d = static_cast<int32_t>(s_cb_raw[u][cb]);
                acc = fmaf(static_cast<float>(d), s_wsc[cb] * xsc_u[cb], acc);
            }
        }
        hc_low_out[static_cast<size_t>(b0 + u) * 256u + r] = silu_f32(acc * 0.25f);
    }
}

// BQ6. Vectorized Streaming Fused Hyper-Connection `mix_up [8192, 256]` + `sigmoid` + 4-Stream `hc_mix4`.
// Streams all `256` weights (`cb = 0, 1`) in ONE `256-byte` `uint2` warp load on `FP8`!
// Grid: `(256, ceil(B / 8))` (`8` channels `d` per CTA), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_hc_up_mix4_b8(
    const void* __restrict__ wu_main,
    const void* __restrict__ wu_aux,
    const uint16_t* __restrict__ wu_sc_f16, // [8192, 2]
    const float* __restrict__ hc_low,       // [B, 256]
    const float* __restrict__ hc_normed,    // [B, 8192]
    float* __restrict__ out_x,              // [B, 2048]
    int B,
    int fmt) {
    using namespace q4_bq;
    __shared__ uint32_t s_low_raw[8][256]; // `8 KiB`: `float [8][256]` for FP8 (`cnt > 1`), `int32_t sx_q[8][64]` for INT8
    __shared__ float sx_sc[8][2];          // 64 B

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = static_cast<int>(blockIdx.x) * 8 + warp;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    int32_t (*sx_q)[64] = reinterpret_cast<int32_t (*)[64]>(s_low_raw);
    float (*s_low_f)[256] = reinterpret_cast<float (*)[256]>(s_low_raw);

    if (fmt == kFmtFp8) {
        if (cnt > 1) {
            if (warp < cnt) {
                const float4* src4 = reinterpret_cast<const float4*>(hc_low + static_cast<size_t>(b0 + warp) * 256u);
                float4* dst4 = reinterpret_cast<float4*>(s_low_f[warp]);
                dst4[lane] = src4[lane];
                dst4[32 + lane] = src4[32 + lane];
            }
            __syncthreads();
        }
    } else {
        if (warp < cnt) {
            const float* low_u = hc_low + static_cast<size_t>(b0 + warp) * 256u;
            quant_x128_warp_i8(low_u, 0, lane, sx_q[warp], sx_sc[warp]);
            quant_x128_warp_i8(low_u, 1, lane, sx_q[warp], sx_sc[warp]);
        }
        __syncthreads();
    }
    if (d >= kQ4D) return;

    const float* hn_base = hc_normed + static_cast<size_t>(b0) * kQ4HcD;
    float out[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t r = static_cast<size_t>(s * kQ4D + d);
        const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(wu_sc_f16 + r * 2u);
        const float sw0 = f16_to_f32(sc_pair & 0xFFFFu);
        const float sw1 = f16_to_f32(sc_pair >> 16);
        if (fmt == kFmtFp8) {
            const uint2 w8 = q4_ld_stream_u2(
                reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(wu_main) + r * 256u) + lane);
            float a0, a1, a2, a3, b0f, b1f, b2f, b3f;
            fp8x4_e4m3_to_f32x4(w8.x, a0, a1, a2, a3);
            fp8x4_e4m3_to_f32x4(w8.y, b0f, b1f, b2f, b3f);
            if (cnt == 1) {
                const float4* xl = reinterpret_cast<const float4*>(hc_low + static_cast<size_t>(b0) * 256u) + lane * 2;
                const float4 x0 = xl[0], x1 = xl[1];
                const float part = fmaf(b3f, x1.w, fmaf(b2f, x1.z, fmaf(b1f, x1.y, fmaf(b0f, x1.x,
                                   fmaf(a3, x0.w, fmaf(a2, x0.z, fmaf(a1, x0.y, a0 * x0.x)))))));
                const float sb = subtile16_sum_f32(part);
                const float s0 = __shfl_sync(0xffffffffu, sb, 0);
                const float s1 = __shfl_sync(0xffffffffu, sb, 16);
                if (lane == 0) {
                    const float acc = fmaf(s1, sw1, fmaf(s0, sw0, 0.0f));
                    out[0] = fmaf(sigmoid_f32(acc), hn_base[r], out[0]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const float4* xl = reinterpret_cast<const float4*>(s_low_f[u]) + lane * 2;
                        const float4 x0 = xl[0], x1 = xl[1];
                        const float part = fmaf(b3f, x1.w, fmaf(b2f, x1.z, fmaf(b1f, x1.y, fmaf(b0f, x1.x,
                                           fmaf(a3, x0.w, fmaf(a2, x0.z, fmaf(a1, x0.y, a0 * x0.x)))))));
                        const float sb = subtile16_sum_f32(part);
                        const float s0 = __shfl_sync(0xffffffffu, sb, 0);
                        const float s1 = __shfl_sync(0xffffffffu, sb, 16);
                        if (lane == 0) {
                            const float acc = fmaf(s1, sw1, fmaf(s0, sw0, 0.0f));
                            out[u] = fmaf(sigmoid_f32(acc), hn_base[static_cast<size_t>(u) * kQ4HcD + r], out[u]);
                        }
                    }
                }
            }
        } else {
            const int32_t w0 = static_cast<int32_t>(load_w4_i8(fmt, wu_main, wu_aux, r, 256, 0, lane));
            const int32_t w1 = static_cast<int32_t>(load_w4_i8(fmt, wu_main, wu_aux, r, 256, 1, lane));
            if (cnt == 1) {
                const int32_t d0 = warp_sum_i32(__dp4a(w0, sx_q[0][lane], 0));
                const int32_t d1 = warp_sum_i32(__dp4a(w1, sx_q[0][32 + lane], 0));
                if (lane == 0) {
                    const float acc = fmaf(static_cast<float>(d1), sw1 * sx_sc[0][1],
                                           fmaf(static_cast<float>(d0), sw0 * sx_sc[0][0], 0.0f));
                    out[0] = fmaf(sigmoid_f32(acc), hn_base[r], out[0]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const int32_t d0 = warp_sum_i32(__dp4a(w0, sx_q[u][lane], 0));
                        const int32_t d1 = warp_sum_i32(__dp4a(w1, sx_q[u][32 + lane], 0));
                        if (lane == 0) {
                            const float acc = fmaf(static_cast<float>(d1), sw1 * sx_sc[u][1],
                                                   fmaf(static_cast<float>(d0), sw0 * sx_sc[u][0], 0.0f));
                            out[u] = fmaf(sigmoid_f32(acc), hn_base[static_cast<size_t>(u) * kQ4HcD + r], out[u]);
                        }
                    }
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

// BQ7. 2-CTAs/SM `ldmatrix.x4` XOR-Swizzled Blackwell `INT8` & `MXFP8` Tensor Core Prefill GEMM
// (`BM=128, BN=128, BK=128`, `33.00 KiB` SMEM via `cuFuncSetAttribute(9, 100)`, `REG: 128`, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_bq_gemm_tc_128x128(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16, // [N, K / 128]
    const uint32_t* __restrict__ x_q_u32,  // [M, K / 4] (`int8x4` or `e4m3x4`)
    const float* __restrict__ x_sc,        // [M, K / 128]
    float* __restrict__ y_f32,             // [M, N] or nullptr
    uint16_t* __restrict__ y_bf16,         // [M, N] BF16 or nullptr
    int M, int N, int K, int fmt, int post_op) {
    using namespace q4_bq;
    const int bn = static_cast<int>(blockIdx.x) * 128;
    const int bm = static_cast<int>(blockIdx.y) * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0, 32, 64, 96
    const int wn = (warp & 1) * 64;  // 0, 64
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int n_cb = K >> 7;

    __shared__ uint32_t sA[128][32]; // 16,384 B
    __shared__ uint32_t sB[128][32]; // 16,384 B
    __shared__ float s_xsc[128];     //    512 B
    __shared__ float s_wsc[128];     //    512 B (`33,792 B = 33.00 KiB` -> `2 CTAs/SM`!)

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int cb = 0; cb < n_cb; ++cb) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 256;
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &sA[r][(c8 ^ (r & 7)) * 4],
                x_q_u32 + static_cast<size_t>(gm) * (K >> 2) + cb * 32 + c8 * 4);
        }
        if (fmt == kFmtQ8 || fmt == kFmtFp8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx = tid + s * 256;
                const int r = idx >> 3;
                const int c8 = idx & 7;
                q4_cp_async_16B(
                    &sB[r][(c8 ^ (r & 7)) * 4],
                    static_cast<const uint8_t*>(w_main) + static_cast<size_t>(bn + r) * K + cb * 128 + c8 * 16);
            }
        } else {
            #pragma unroll 2
            for (int s = 0; s < 4; ++s) {
                const int idx = tid + s * 256;
                const int r = idx >> 3;
                const int c8 = idx & 7;
                const uint4 bv = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r), K, cb, c8);
                *reinterpret_cast<uint4*>(&sB[r][(c8 ^ (r & 7)) * 4]) = bv;
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
#endif
        if (tid < 128) {
            const int gm = bm + tid;
            s_xsc[tid] = (gm < M) ? x_sc[static_cast<size_t>(gm) * n_cb + cb] : 0.0f;
        } else {
            const int rn = tid - 128;
            s_wsc[rn] = f16_to_f32(w_sc_f16[static_cast<size_t>(bn + rn) * n_cb + cb]);
        }
        __syncthreads();

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int ar = wm + im * 16 + (lane & 15);
            const float sx0 = s_xsc[wm + im * 16 + gid];
            const float sx1 = s_xsc[wm + im * 16 + gid + 8];

            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const int br = wn + in * 8 + (lane & 7);
                const int c0 = wn + in * 8 + tid4 * 2;
                const float sw0 = s_wsc[c0], sw1 = s_wsc[c0 + 1];
                if (fmt == kFmtFp8) {
                    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const int ac8 = kk * 2 + (lane >> 4);
                        const int bc8 = kk * 2 + ((lane >> 3) & 1);
                        uint32_t a0, a1, a2, a3, b0, b1;
                        q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[ar][(ac8 ^ (ar & 7)) * 4]);
                        ldmatrix_x2_b16(b0, b1, &sB[br][(bc8 ^ (br & 7)) * 4]);
                        mma_fp8_tc(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
                    }
                    acc[im][in][0] = fmaf(f0, sw0 * sx0, acc[im][in][0]);
                    acc[im][in][1] = fmaf(f1, sw1 * sx0, acc[im][in][1]);
                    acc[im][in][2] = fmaf(f2, sw0 * sx1, acc[im][in][2]);
                    acc[im][in][3] = fmaf(f3, sw1 * sx1, acc[im][in][3]);
                } else {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const int ac8 = kk * 2 + (lane >> 4);
                        const int bc8 = kk * 2 + ((lane >> 3) & 1);
                        uint32_t a0, a1, a2, a3, b0, b1;
                        q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[ar][(ac8 ^ (ar & 7)) * 4]);
                        ldmatrix_x2_b16(b0, b1, &sB[br][(bc8 ^ (br & 7)) * 4]);
                        q4_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    acc[im][in][0] = fmaf(static_cast<float>(d0), sw0 * sx0, acc[im][in][0]);
                    acc[im][in][1] = fmaf(static_cast<float>(d1), sw1 * sx0, acc[im][in][1]);
                    acc[im][in][2] = fmaf(static_cast<float>(d2), sw0 * sx1, acc[im][in][2]);
                    acc[im][in][3] = fmaf(static_cast<float>(d3), sw1 * sx1, acc[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                const float v0 = apply_post_op(acc[im][in][0], post_op);
                const float v1 = apply_post_op(acc[im][in][1], post_op);
                if (y_f32) *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r0) * N + c0) = make_float2(v0, v1);
                if (y_bf16) *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r0) * N + c0) = q4_pack_bf16x2(v0, v1);
            }
            if (r1 < M) {
                const float v2 = apply_post_op(acc[im][in][2], post_op);
                const float v3 = apply_post_op(acc[im][in][3], post_op);
                if (y_f32) *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r1) * N + c0) = make_float2(v2, v3);
                if (y_bf16) *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r1) * N + c0) = q4_pack_bf16x2(v2, v3);
            }
        }
    }
}

// BQ8. 2-CTAs/SM (`16 warps/SM`) 2-Stage `cp.async.cg` Double-Buffered (`BM=128, BN=64, BK_HALF=64`)
// Tensor Core Prefill GEMM (`24.75 KiB` SMEM -> `2 CTAs/SM` inside `64 KiB` carveout, `64 KiB` L1 preserved, `0-ULP` exact!).
// Grid: `(N / 64, ceil(M / 128))`, Block: `256` (`8` warps: `4` M-warps x `2` N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_bq_gemm_tc_64x128(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16,
    const uint32_t* __restrict__ x_q_u32,
    const float* __restrict__ x_sc,
    float* __restrict__ y_f32,
    uint16_t* __restrict__ y_bf16,
    int M, int N, int K, int fmt, int post_op) {
    using namespace q4_bq;
    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int bm = static_cast<int>(blockIdx.y) * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0, 32, 64, 96
    const int wn = (warp & 1) * 32;  // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int n_cb = K >> 7;
    const int n_stages = n_cb * 2;

    __shared__ uint32_t sA[2][128][16]; // 16,384 B (`2` stages x `8 KiB`)
    __shared__ uint32_t sB[2][64][16];  //  8,192 B (`2` stages x `4 KiB`)
    __shared__ float s_xsc[128];        //    512 B
    __shared__ float s_wsc[64];         //    256 B (`25,344 B = 24.75 KiB` -> `2 CTAs/SM` inside `64 KiB` carveout!)

    float acc[2][4][4];
    uint32_t part[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;
            part[im][in][0] = part[im][in][1] = part[im][in][2] = part[im][in][3] = 0u;
        }
    }

    auto stage_load = [&](int stg, int st) {
        const int cb = st >> 1;
        const int half = st & 1;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256; // 0..511 (`128` rows x `4` 16B chunks)
            const int r = idx >> 2;
            const int c4 = idx & 3;
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &sA[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                x_q_u32 + static_cast<size_t>(gm) * (K >> 2) + cb * 32 + half * 16 + c4 * 4);
        }
        {
            const int r = tid >> 2;  // 0..63
            const int c4 = tid & 3;  // 0..3
            if (fmt == kFmtQ8 || fmt == kFmtFp8) {
                q4_cp_async_16B(
                    &sB[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                    static_cast<const uint8_t*>(w_main) + static_cast<size_t>(bn + r) * K + cb * 128 + half * 64 + c4 * 16);
            } else {
                const uint4 bv = load_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r), K, cb, half * 4 + c4);
                *reinterpret_cast<uint4*>(&sB[stg][r][(c4 ^ ((r >> 1) & 3)) * 4]) = bv;
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    stage_load(0, 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        const int cb = st >> 1;
        const int half = st & 1;
        if (st + 1 < n_stages) {
            stage_load((st + 1) & 1, st + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        if (half == 1) {
            if (tid < 128) {
                const int gm = bm + tid;
                s_xsc[tid] = (gm < M) ? x_sc[static_cast<size_t>(gm) * n_cb + cb] : 0.0f;
            } else if (tid < 192) {
                const int rn = tid - 128;
                s_wsc[rn] = f16_to_f32(w_sc_f16[static_cast<size_t>(bn + rn) * n_cb + cb]);
            }
        }
        __syncthreads();

        if (half == 0) {
            #pragma unroll
            for (int im = 0; im < 2; ++im)
                #pragma unroll
                for (int in = 0; in < 4; ++in)
                    part[im][in][0] = part[im][in][1] = part[im][in][2] = part[im][in][3] = 0u;
        }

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
                if (fmt == kFmtFp8) {
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        float f0_0 = __uint_as_float(part[im][in][0]);
                        float f0_1 = __uint_as_float(part[im][in][1]);
                        float f0_2 = __uint_as_float(part[im][in][2]);
                        float f0_3 = __uint_as_float(part[im][in][3]);
                        float f1_0 = __uint_as_float(part[im][in + 1][0]);
                        float f1_1 = __uint_as_float(part[im][in + 1][1]);
                        float f1_2 = __uint_as_float(part[im][in + 1][2]);
                        float f1_3 = __uint_as_float(part[im][in + 1][3]);
                        mma_fp8_tc(f0_0, f0_1, f0_2, f0_3, a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0_0, b0_1);
                        mma_fp8_tc(f1_0, f1_1, f1_2, f1_3, a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b1_0, b1_1);
                        part[im][in][0] = __float_as_uint(f0_0);
                        part[im][in][1] = __float_as_uint(f0_1);
                        part[im][in][2] = __float_as_uint(f0_2);
                        part[im][in][3] = __float_as_uint(f0_3);
                        part[im][in + 1][0] = __float_as_uint(f1_0);
                        part[im][in + 1][1] = __float_as_uint(f1_1);
                        part[im][in + 1][2] = __float_as_uint(f1_2);
                        part[im][in + 1][3] = __float_as_uint(f1_3);
                    }
                } else {
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        int32_t d0_0 = static_cast<int32_t>(part[im][in][0]);
                        int32_t d0_1 = static_cast<int32_t>(part[im][in][1]);
                        int32_t d0_2 = static_cast<int32_t>(part[im][in][2]);
                        int32_t d0_3 = static_cast<int32_t>(part[im][in][3]);
                        int32_t d1_0 = static_cast<int32_t>(part[im][in + 1][0]);
                        int32_t d1_1 = static_cast<int32_t>(part[im][in + 1][1]);
                        int32_t d1_2 = static_cast<int32_t>(part[im][in + 1][2]);
                        int32_t d1_3 = static_cast<int32_t>(part[im][in + 1][3]);
                        q4_mma_m16n8k32_s8(d0_0, d0_1, d0_2, d0_3, a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0_0, b0_1);
                        q4_mma_m16n8k32_s8(d1_0, d1_1, d1_2, d1_3, a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b1_0, b1_1);
                        part[im][in][0] = static_cast<uint32_t>(d0_0);
                        part[im][in][1] = static_cast<uint32_t>(d0_1);
                        part[im][in][2] = static_cast<uint32_t>(d0_2);
                        part[im][in][3] = static_cast<uint32_t>(d0_3);
                        part[im][in + 1][0] = static_cast<uint32_t>(d1_0);
                        part[im][in + 1][1] = static_cast<uint32_t>(d1_1);
                        part[im][in + 1][2] = static_cast<uint32_t>(d1_2);
                        part[im][in + 1][3] = static_cast<uint32_t>(d1_3);
                    }
                }
            }
        }

        if (half == 1) {
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const float sx0 = s_xsc[wm + im * 16 + gid];
                const float sx1 = s_xsc[wm + im * 16 + gid + 8];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = wn + in * 8 + tid4 * 2;
                    const float sw0 = s_wsc[c0], sw1 = s_wsc[c0 + 1];
                    if (fmt == kFmtFp8) {
                        acc[im][in][0] = fmaf(__uint_as_float(part[im][in][0]), sw0 * sx0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(__uint_as_float(part[im][in][1]), sw1 * sx0, acc[im][in][1]);
                        acc[im][in][2] = fmaf(__uint_as_float(part[im][in][2]), sw0 * sx1, acc[im][in][2]);
                        acc[im][in][3] = fmaf(__uint_as_float(part[im][in][3]), sw1 * sx1, acc[im][in][3]);
                    } else {
                        acc[im][in][0] = fmaf(static_cast<float>(static_cast<int32_t>(part[im][in][0])), sw0 * sx0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(static_cast<float>(static_cast<int32_t>(part[im][in][1])), sw1 * sx0, acc[im][in][1]);
                        acc[im][in][2] = fmaf(static_cast<float>(static_cast<int32_t>(part[im][in][2])), sw0 * sx1, acc[im][in][2]);
                        acc[im][in][3] = fmaf(static_cast<float>(static_cast<int32_t>(part[im][in][3])), sw1 * sx1, acc[im][in][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                const float v0 = apply_post_op(acc[im][in][0], post_op);
                const float v1 = apply_post_op(acc[im][in][1], post_op);
                if (y_f32) *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r0) * N + c0) = make_float2(v0, v1);
                if (y_bf16) *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r0) * N + c0) = q4_pack_bf16x2(v0, v1);
            }
            if (r1 < M) {
                const float v2 = apply_post_op(acc[im][in][2], post_op);
                const float v3 = apply_post_op(acc[im][in][3], post_op);
                if (y_f32) *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r1) * N + c0) = make_float2(v2, v3);
                if (y_bf16) *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r1) * N + c0) = q4_pack_bf16x2(v2, v3);
            }
        }
    }
}

// BQ9. 2-CTAs/SM Tensor Core Fused `mix_up [8192, 256]` (Quantized) + `sigmoid` + 4-Stream `hc_mix4` + BF16 Output!
// Grid: `(32, ceil(M / 64))` (`bd = blockIdx.x * 64` in `0..1984`), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_hc_up_mix4_bq_tc(
    const void* __restrict__ wu_main,
    const void* __restrict__ wu_aux,
    const uint16_t* __restrict__ wu_sc_f16, // [8192, 2]
    const float* __restrict__ hc_low_f32,   // [M, 256]
    const float* __restrict__ hc_normed,    // [M, 4, 2048]
    const float* __restrict__ block_inj,    // [M, 4] or nullptr
    float* __restrict__ x_out,              // [M, 2048]
    uint16_t* __restrict__ x_bf16_out,      // [M, 2048] or nullptr
    float* __restrict__ inj_out,            // [M, 4] or nullptr
    int M,
    int fmt) {
    using namespace q4_bq;
    const int bd = static_cast<int>(blockIdx.x) * 64;
    const int bm = static_cast<int>(blockIdx.y) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0, 32
    const int wn = (warp & 1) * 32;  // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[2][64][32]; // 16,384 B
    __shared__ uint32_t sB[64][32];    //  8,192 B
    __shared__ float s_xsc[2][64];     //    512 B
    __shared__ float s_wsc[64];        //    256 B (`25,344 B = 24.75 KiB` -> `2 CTAs/SM`!)

    #pragma unroll
    for (int cb = 0; cb < 2; ++cb) {
        for (int r = warp; r < 64; r += 4) {
            const int gm = bm + r;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < M) {
                xv = reinterpret_cast<const float4*>(hc_low_f32 + static_cast<size_t>(gm) * 256u + cb * 128)[lane];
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
            sA[cb][r][(c8 ^ (r & 7)) * 4 + sub4] = packed;
        }
    }
    __syncthreads();

    float out_sum[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            out_sum[im][in][0] = out_sum[im][in][1] = out_sum[im][in][2] = out_sum[im][in][3] = 0.0f;

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float acc[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        const int row_base = s * kQ4D + bd;

        #pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
            if (fmt == kFmtQ8 || fmt == kFmtFp8) {
                #pragma unroll
                for (int ld = 0; ld < 4; ++ld) {
                    const int idx = tid + ld * 128;
                    const int r = idx >> 3;
                    const int c8 = idx & 7;
                    q4_cp_async_16B(
                        &sB[r][(c8 ^ (r & 7)) * 4],
                        static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(row_base + r) * 256u + cb * 128 + c8 * 16);
                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
#endif
            } else {
                #pragma unroll
                for (int ld = 0; ld < 4; ++ld) {
                    const int idx = tid + ld * 128;
                    const int r = idx >> 3;
                    const int c8 = idx & 7;
                    const uint4 bv = load_w16_tc(fmt, wu_main, wu_aux, static_cast<size_t>(row_base + r), 256, cb, c8);
                    *reinterpret_cast<uint4*>(&sB[r][(c8 ^ (r & 7)) * 4]) = bv;
                }
            }
            if (tid < 64) {
                s_wsc[tid] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + tid) * 2u + cb]);
            }
            __syncthreads();

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                uint32_t a_k[4][4];
                const int ar = wm + im * 16 + (lane & 15);
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    q4_ldmatrix_x4_b16(
                        a_k[kk][0], a_k[kk][1], a_k[kk][2], a_k[kk][3],
                        &sA[cb][ar][(ac8 ^ (ar & 7)) * 4]);
                }
                const float sx0 = s_xsc[cb][wm + im * 16 + gid];
                const float sx1 = s_xsc[cb][wm + im * 16 + gid + 8];

                if (fmt == kFmtFp8) {
                    #pragma unroll
                    for (int in = 0; in < 4; in += 2) {
                        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
                        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
                        const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                        #pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            const int bc8 = kk * 2 + ((lane >> 3) & 1);
                            uint32_t b0_0, b0_1, b1_0, b1_1;
                            q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[br][(bc8 ^ (br & 7)) * 4]);
                            mma_fp8_tc(f0_0, f0_1, f0_2, f0_3, a_k[kk][0], a_k[kk][1], a_k[kk][2], a_k[kk][3], b0_0, b0_1);
                            mma_fp8_tc(f1_0, f1_1, f1_2, f1_3, a_k[kk][0], a_k[kk][1], a_k[kk][2], a_k[kk][3], b1_0, b1_1);
                        }
                        const int c0 = wn + in * 8 + tid4 * 2;
                        const int c1 = c0 + 8;
                        const float sw00 = s_wsc[c0], sw01 = s_wsc[c0 + 1];
                        const float sw10 = s_wsc[c1], sw11 = s_wsc[c1 + 1];
                        acc[im][in][0] = fmaf(f0_0, sw00 * sx0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(f0_1, sw01 * sx0, acc[im][in][1]);
                        acc[im][in][2] = fmaf(f0_2, sw00 * sx1, acc[im][in][2]);
                        acc[im][in][3] = fmaf(f0_3, sw01 * sx1, acc[im][in][3]);
                        acc[im][in + 1][0] = fmaf(f1_0, sw10 * sx0, acc[im][in + 1][0]);
                        acc[im][in + 1][1] = fmaf(f1_1, sw11 * sx0, acc[im][in + 1][1]);
                        acc[im][in + 1][2] = fmaf(f1_2, sw10 * sx1, acc[im][in + 1][2]);
                        acc[im][in + 1][3] = fmaf(f1_3, sw11 * sx1, acc[im][in + 1][3]);
                    }
                } else {
                    #pragma unroll
                    for (int in = 0; in < 4; in += 2) {
                        int32_t d0_0 = 0, d0_1 = 0, d0_2 = 0, d0_3 = 0;
                        int32_t d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
                        const int br = wn + in * 8 + ((lane >> 4) * 8) + (lane & 7);
                        #pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            const int bc8 = kk * 2 + ((lane >> 3) & 1);
                            uint32_t b0_0, b0_1, b1_0, b1_1;
                            q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[br][(bc8 ^ (br & 7)) * 4]);
                            q4_mma_m16n8k32_s8(d0_0, d0_1, d0_2, d0_3, a_k[kk][0], a_k[kk][1], a_k[kk][2], a_k[kk][3], b0_0, b0_1);
                            q4_mma_m16n8k32_s8(d1_0, d1_1, d1_2, d1_3, a_k[kk][0], a_k[kk][1], a_k[kk][2], a_k[kk][3], b1_0, b1_1);
                        }
                        const int c0 = wn + in * 8 + tid4 * 2;
                        const int c1 = c0 + 8;
                        const float sw00 = s_wsc[c0], sw01 = s_wsc[c0 + 1];
                        const float sw10 = s_wsc[c1], sw11 = s_wsc[c1 + 1];
                        acc[im][in][0] = fmaf(static_cast<float>(d0_0), sw00 * sx0, acc[im][in][0]);
                        acc[im][in][1] = fmaf(static_cast<float>(d0_1), sw01 * sx0, acc[im][in][1]);
                        acc[im][in][2] = fmaf(static_cast<float>(d0_2), sw00 * sx1, acc[im][in][2]);
                        acc[im][in][3] = fmaf(static_cast<float>(d0_3), sw01 * sx1, acc[im][in][3]);
                        acc[im][in + 1][0] = fmaf(static_cast<float>(d1_0), sw10 * sx0, acc[im][in + 1][0]);
                        acc[im][in + 1][1] = fmaf(static_cast<float>(d1_1), sw11 * sx0, acc[im][in + 1][1]);
                        acc[im][in + 1][2] = fmaf(static_cast<float>(d1_2), sw10 * sx1, acc[im][in + 1][2]);
                        acc[im][in + 1][3] = fmaf(static_cast<float>(d1_3), sw11 * sx1, acc[im][in + 1][3]);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = bm + wm + im * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = bd + wn + in * 8 + tid4 * 2;
                if (r0 < M) {
                    const float2 h0 = *reinterpret_cast<const float2*>(
                        hc_normed + static_cast<size_t>(r0) * kQ4HcD + s * kQ4D + c0);
                    out_sum[im][in][0] = fmaf(sigmoid_f32(acc[im][in][0]), h0.x, out_sum[im][in][0]);
                    out_sum[im][in][1] = fmaf(sigmoid_f32(acc[im][in][1]), h0.y, out_sum[im][in][1]);
                }
                if (r1 < M) {
                    const float2 h1 = *reinterpret_cast<const float2*>(
                        hc_normed + static_cast<size_t>(r1) * kQ4HcD + s * kQ4D + c0);
                    out_sum[im][in][2] = fmaf(sigmoid_f32(acc[im][in][2]), h1.x, out_sum[im][in][2]);
                    out_sum[im][in][3] = fmaf(sigmoid_f32(acc[im][in][3]), h1.y, out_sum[im][in][3]);
                }
            }
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bd + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                const float y0 = out_sum[im][in][0] * 0.25f;
                const float y1 = out_sum[im][in][1] * 0.25f;
                *reinterpret_cast<float2*>(x_out + static_cast<size_t>(r0) * kQ4D + c0) = make_float2(y0, y1);
                if (x_bf16_out) {
                    *reinterpret_cast<uint32_t*>(x_bf16_out + static_cast<size_t>(r0) * kQ4D + c0) = q4_pack_bf16x2(y0, y1);
                }
            }
            if (r1 < M) {
                const float y2 = out_sum[im][in][2] * 0.25f;
                const float y3 = out_sum[im][in][3] * 0.25f;
                *reinterpret_cast<float2*>(x_out + static_cast<size_t>(r1) * kQ4D + c0) = make_float2(y2, y3);
                if (x_bf16_out) {
                    *reinterpret_cast<uint32_t*>(x_bf16_out + static_cast<size_t>(r1) * kQ4D + c0) = q4_pack_bf16x2(y2, y3);
                }
            }
        }
    }

    if (blockIdx.x == 0 && inj_out && block_inj) {
        for (int i = tid; i < 64 * 4; i += 128) {
            const int gm = bm + (i >> 2);
            if (gm < M) {
                inj_out[gm * 4 + (i & 3)] = block_inj[gm * 4 + (i & 3)];
            }
        }
    }
}

