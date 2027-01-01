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

static constexpr int kFmtQ8  = leansonic::verified::kQ4FmtQ8_1544;
static constexpr int kFmtQ6  = leansonic::verified::kQ4FmtQ6_1544;
static constexpr int kFmtQ4  = leansonic::verified::kQ4FmtQ4_1544;
static constexpr int kFmtFp8 = leansonic::verified::kQ4FmtFp8_1544;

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
// Zero-ALU raw DRAM prefetch + deferred bitwise unpack for software-pipelined TC GEMM (`0` scoreboard stalls!).
__device__ __forceinline__ uint4 prefetch_w16_tc(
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
        return make_uint4(pk.x, pk.y, 0u, 0u);
    } else {
        const uint2* hi_p2 = reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(w_main) + row * static_cast<size_t>(cols >> 1) + cb * 64);
        const uint32_t* lo_p = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_aux) + row * static_cast<size_t>(cols >> 2) + cb * 32);
        const uint2 hi = q4_ld_stream_u2(hi_p2 + c8);
        const uint32_t lo = ld_stream_u32(lo_p + c8);
        return make_uint4(hi.x, hi.y, lo, 0u);
    }
}

__device__ __forceinline__ uint4 unpack_w16_tc(int fmt, uint4 raw) {
    if (fmt == kFmtQ8 || fmt == kFmtFp8) {
        return raw;
    } else if (fmt == kFmtQ4) {
        return make_uint4(
            raw.x & 0xF0F0F0F0u,
            (raw.x & 0x0F0F0F0Fu) << 4,
            raw.y & 0xF0F0F0F0u,
            (raw.y & 0x0F0F0F0Fu) << 4);
    } else {
        const uint32_t lo = raw.z;
        return make_uint4(
            (raw.x & 0xF0F0F0F0u) | ((lo << 2) & 0x0C0C0C0Cu),
            ((raw.x & 0x0F0F0F0Fu) << 4) | (lo & 0x0C0C0C0Cu),
            (raw.y & 0xF0F0F0F0u) | ((lo >> 2) & 0x0C0C0C0Cu),
            ((raw.y & 0x0F0F0F0Fu) << 4) | ((lo >> 4) & 0x0C0C0C0Cu));
    }
}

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
    q4_quant_x128_warp_i8(x_row, cb, lane, dst_q32, dst_sc);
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
        : "r"(s_addr) : "memory");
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
    q4_pdl_wait();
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
    const float* x_f32,
    int32_t* __restrict__ x_q_i32,
    float* __restrict__ x_sc,
    int cols) {
    q4_pdl_wait();
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int cb = static_cast<int>(blockIdx.x) * 8 + warp;
    const int n_cb = cols >> 7;
    if (cb < n_cb) {
        const int m = static_cast<int>(blockIdx.y);
        q4_bq::quant_x128_warp_i8(
            x_f32 + static_cast<size_t>(m) * cols,
            cb,
            lane,
            x_q_i32 + static_cast<size_t>(m) * (cols >> 2),
            x_sc + static_cast<size_t>(m) * n_cb);
    }
    q4_pdl_trigger();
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
    const float* x_f32,                    // [B, cols]
    const int32_t* xq_pre,                 // [B, cols / 4] or nullptr when B == 1
    const float* xsc_pre,                  // [B, cols / 128] or nullptr when B == 1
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
    q4_pdl_wait();
    if (cnt <= 0) { q4_pdl_trigger(); return; }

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
    if (r0 >= rows) { q4_pdl_trigger(); return; }
    const int r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;

    float acc0_s = 0.0f;
    float acc1_s = 0.0f;

    if (fmt == kFmtFp8) {
        int cb = 0;
        #pragma unroll 2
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
        #pragma unroll 2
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
    q4_pdl_trigger();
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
    const float* x_f32,
    const int32_t* xq_pre,
    const float* xsc_pre,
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
    q4_pdl_wait();
    if (cnt <= 0) { q4_pdl_trigger(); return; }

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8) {
        if (xq_pre == nullptr) {
            if (cnt == 1) {
                for (int cb = warp; cb < n_cb; cb += 8) {
                    quant_x128_warp_i8(x_f32 + static_cast<size_t>(b0) * cols, cb, lane, sx_q, sx_sc[0]);
                }
                __syncthreads();
                xq_ptr = sx_q;
                xsc_ptr = sx_sc[0];
            } else {
                const int q_stride = cols >> 2;
                for (int idx = warp; idx < cnt * n_cb; idx += 8) {
                    const int u = idx / n_cb;
                    const int cb = idx - u * n_cb;
                    quant_x128_warp_i8(
                        x_f32 + static_cast<size_t>(b0 + u) * cols,
                        cb,
                        lane,
                        sx_q + u * q_stride,
                        sx_sc[u]);
                }
                __syncthreads();
                xq_ptr = sx_q;
                xsc_ptr = sx_sc[0];
            }
        } else if (cnt > 1) {
            if (warp < cnt && lane < n_cb) {
                sx_sc[warp][lane] = xsc_pre[static_cast<size_t>(b0 + warp) * n_cb + lane];
            }
            __syncthreads();
        }
    }

    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= rows) { q4_pdl_trigger(); return; }

    float acc_s = 0.0f;
    if (fmt == kFmtFp8) {
        int cb = 0;
        #pragma unroll 2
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
        #pragma unroll 2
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
                    const int u_row = (xq_pre == nullptr) ? u : (b0 + u);
                    const int4 x16 = reinterpret_cast<const int4*>(
                        xq_ptr + static_cast<size_t>(u_row) * q_stride + cb * 32)[lane];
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
                const int b_idx = (xq_pre == nullptr) ? ((cnt == 1) ? 0 : u) : (b0 + u);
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
    q4_pdl_trigger();
}

// BQ2d. Low-SMEM (`2,112 B` -> `16 KiB` carveout / `112 KiB` L1!) Software-Prefetched `B = 1` Multi-4 Block-Quant GEMV (`cols = 2048`, Lean v3.2.0 SOL-map).
// Eliminates the `16,896 B x 4 CTAs/SM = 71,680 B > 64 KiB` SM120 carveout cliff (restoring `112 KiB` L1 cache,
// `64` regs, `0` spills) for BOTH pre-quantized (`xq_pre != nullptr`) and in-kernel quantized (`xq_pre == nullptr`) `B=1` Solo Decode,
// and hides DRAM weight latency behind `cb`-loop software prefetch + PDL overlap!
// Grid: `(ceil((r0+r1+r2+r3) / 16), 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bq_gemv_multi4_b1(
    const void* __restrict__ wm0, const void* __restrict__ wa0, const uint16_t* __restrict__ ws0, float* __restrict__ y0, int rows0,
    const void* __restrict__ wm1, const void* __restrict__ wa1, const uint16_t* __restrict__ ws1, float* __restrict__ y1, int rows1,
    const void* __restrict__ wm2, const void* __restrict__ wa2, const uint16_t* __restrict__ ws2, float* __restrict__ y2, int rows2,
    const void* __restrict__ wm3, const void* __restrict__ wa3, const uint16_t* __restrict__ ws3, float* __restrict__ y3, int rows3,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    int cols,
    int B_unused,
    int fmt) {
    (void)B_unused;
    using namespace q4_bq;
    __shared__ int4 sx_q[128];   // `2,048 B` (only `1` token, NOT `8`!)
    __shared__ float sx_sc[16];  // `64 B` (`2,112 B` total -> `16 KiB` carveout / `112 KiB` L1!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    const int n_cb = cols >> 7;
    const int vr0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int e0 = rows0;
    const int e1 = e0 + rows1;
    const int e2 = e1 + rows2;
    const int e3 = e2 + rows3;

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

    // Issue immutable-weight prefetch BEFORE `q4_pdl_wait()` for free Blackwell PDL overlap!
    uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc0_raw = 0u, sc1_raw = 0u;
    if (vr0 < e3) {
        raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r0), cols, sub_cb, c8);
        raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r1), cols, sub_cb, c8);
        sc0_raw = (c8 == 0) ? w_sc_f16[static_cast<size_t>(r0) * n_cb + sub_cb] : 0u;
        sc1_raw = (c8 == 0) ? w_sc_f16[static_cast<size_t>(r1) * n_cb + sub_cb] : 0u;
    }
    q4_pdl_wait();

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (xq_pre == nullptr) {
        int32_t* sx_q0 = reinterpret_cast<int32_t*>(sx_q);
        for (int cb = warp; cb < n_cb; cb += 8) {
            quant_x128_warp_i8(x_f32, cb, lane, sx_q0, sx_sc);
        }
        __syncthreads();
        xq_ptr = sx_q0;
        xsc_ptr = sx_sc;
    }
    if (vr0 >= e3) { q4_pdl_trigger(); return; }

    float acc0_s = 0.0f, acc1_s = 0.0f;
    #pragma unroll
    for (int cb = 0; cb < 16; cb += 4) {
        const uint4 w0 = unpack_w16_tc(fmt, raw0);
        const uint4 w1 = unpack_w16_tc(fmt, raw1);
        const float sw0 = (c8 == 0) ? f16_to_f32(sc0_raw) : 0.0f;
        const float sw1 = (c8 == 0) ? f16_to_f32(sc1_raw) : 0.0f;
        const int4 x16 = reinterpret_cast<const int4*>(xq_ptr + cb * 32)[lane];
        const float xs = (c8 == 0) ? xsc_ptr[cb + sub_cb] : 0.0f;
        if (cb + 4 < 16) {
            raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r0), cols, cb + 4 + sub_cb, c8);
            raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(r1), cols, cb + 4 + sub_cb, c8);
            sc0_raw = (c8 == 0) ? w_sc_f16[static_cast<size_t>(r0) * n_cb + cb + 4 + sub_cb] : 0u;
            sc1_raw = (c8 == 0) ? w_sc_f16[static_cast<size_t>(r1) * n_cb + cb + 4 + sub_cb] : 0u;
        }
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
    }
    q4_pdl_trigger();
    if (lane == 0) {
        y[r0] = acc0_s;
        if (r0 + 1 < rows) y[r1] = acc1_s;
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
    const float* x_f32,
    const int32_t* xq_pre,
    const float* xsc_pre,
    int cols,
    int B,
    int fmt) {
    using namespace q4_bq;
    __shared__ int4 sx_q_all[8][128]; // `16 KiB`: caches `[cnt <= 8, 2048]` INT8 acts across all 8 warps!
    __shared__ float sx_sc[8][16];    // `512 B` (`16.50 KiB` total SMEM -> `3 CTAs/SM`, `STACK: 0`!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    const int n_cb = cols >> 7;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    q4_pdl_wait();
    if (cnt <= 0) { q4_pdl_trigger(); return; }

    int32_t* sx_q0 = reinterpret_cast<int32_t*>(sx_q_all[0]);
    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8) {
        if (xq_pre == nullptr) {
            for (int cb = warp; cb < n_cb; cb += 8) {
                quant_x128_warp_i8(x_f32 + static_cast<size_t>(b0) * cols, cb, lane, sx_q0, sx_sc[0]);
            }
            __syncthreads();
            xq_ptr = sx_q0;
            xsc_ptr = sx_sc[0];
        } else if (cnt > 1) {
            const int q_stride = cols >> 2;
            const int n_i4 = cols >> 4;
            for (int idx = tid; idx < cnt * n_i4; idx += 256) {
                const int u = idx / n_i4;
                const int c = idx - u * n_i4;
                sx_q_all[u][c] = reinterpret_cast<const int4*>(
                    xq_pre + static_cast<size_t>(b0 + u) * q_stride)[c];
            }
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
    if (vr0 >= e3) { q4_pdl_trigger(); return; }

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
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const int4 x16 = sx_q_all[u][(cb << 3) + lane];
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
    }

    if (lane < cnt) {
        y[static_cast<size_t>(b0 + lane) * rows + r0] = acc0_s;
        if (r0 + 1 < rows) y[static_cast<size_t>(b0 + lane) * rows + r0 + 1] = acc1_s;
    }
    q4_pdl_trigger();
}

// BQ3. 16-Block/CTA Cooperative 4-Warp/Row Small-Row (`rows <= 640 && cols >= 2048`) Quantized GEMV.
// Each row's 4 warps cover `16` blocks (`2,048` columns!) per step via `load_w16_tc`, then reduce
// in exact `cb = 0..n_cb-1` FMA order (`100%` `0-ULP` identical to `q4_bq_gemv_b8` & `Prefill TC`!).
// Grid: `(ceil(rows / 2), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 3) q4_bq_gemv_small_b8(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16,
    const float* x_f32,
    const int32_t* xq_pre,
    const float* xsc_pre,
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
    q4_pdl_wait();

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
    if (base_r >= rows || cnt <= 0) { q4_pdl_trigger(); return; }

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
    q4_pdl_trigger();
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
    const float* x_f32,
    const int32_t* xq_pre,
    const float* xsc_pre,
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

    const int base_r = static_cast<int>(blockIdx.x) * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (base_r >= rows || cnt <= 0) {
        q4_pdl_wait();
        q4_pdl_trigger();
        return;
    }

    const int sub = warp >> 2;
    const int sub_w = warp & 3;
    const int r = (base_r + sub < rows) ? (base_r + sub) : base_r;

    if (sub_w == 0 && lane < n_cb) {
        s_gsc[sub][lane] = f16_to_f32(wg_sc_f16[static_cast<size_t>(r) * n_cb + lane]);
        s_usc[sub][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(r) * n_cb + lane]);
    }
    const int cb_base = sub_w * 4;
    const int cb = cb_base + sub_cb;
    const uint4 wg16 = (fmt == kFmtFp8)
        ? load_w16_tc(kFmtFp8, wg_main, nullptr, static_cast<size_t>(r), cols, cb, c8)
        : load_w16_tc(fmt, wg_main, wg_aux, static_cast<size_t>(r), cols, cb, c8);
    const uint4 wu16 = (fmt == kFmtFp8)
        ? load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(r), cols, cb, c8)
        : load_w16_tc(fmt, wu_main, wu_aux, static_cast<size_t>(r), cols, cb, c8);
    q4_pdl_wait();

    const int32_t* xq_ptr = xq_pre;
    const float* xsc_ptr = xsc_pre;
    if (fmt != kFmtFp8 && xq_pre == nullptr) {
        for (int qcb = warp; qcb < n_cb; qcb += 8) {
            quant_x128_warp_i8(x_f32, qcb, lane, sx_q, sx_sc);
        }
        __syncthreads();
        xq_ptr = sx_q;
        xsc_ptr = sx_sc;
    }

    if (fmt == kFmtFp8) {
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
    q4_pdl_trigger();
}

// BQ5. 2-CTAs/SM 32-Block/CTA Streaming Fused Hyper-Connection `mix_down [256, 8192]` + `block_inj [4, 8192]`.
// Unpacks FP8 weights ONCE across all `cnt` tokens (`8x` fewer unpacks, `STACK: 0`).
// Grid: `(128/256 + (inj_bf16 ? 2 : 0), ceil(B / 8))`, Block: `256` (`10,752 B` SMEM!).
extern "C" __global__ void __launch_bounds__(256, 2) q4_bq_hc_down_inj_b8(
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
    __shared__ int32_t sx_q[2048];       // 8,192 B (aliased for `s_inj` / `s_cb2`)
    __shared__ float sx_sc[64];          //   256 B
    __shared__ uint32_t s_cb_raw[8][64]; // 2,048 B
    __shared__ float s_wsc[64];          //   256 B (`10,752 B = 10.50 KiB`)

    const int cta_x = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    const int rows_cta = (cnt > 1 && fmt == kFmtFp8 && static_cast<int>(gridDim.x) <= 130) ? 2 : 1;
    const int inj_base = (rows_cta == 2) ? 128 : 256;

    if (cta_x >= inj_base) {
        if (inj_bf16 == nullptr || hc_inj_out == nullptr) return;
        const int base_r = (cta_x - inj_base) * 2; // 0 or 2
        const int tid = threadIdx.x;
        const uint4* p0 = reinterpret_cast<const uint4*>(inj_bf16 + static_cast<size_t>(base_r) * kQ4HcD) + tid;
        const uint4* p1 = reinterpret_cast<const uint4*>(inj_bf16 + static_cast<size_t>(base_r + 1) * kQ4HcD) + tid;
        const float4* xp = reinterpret_cast<const float4*>(hc_norm_f32 + static_cast<size_t>(b0) * kQ4HcD) + tid * 2;
        constexpr int s4 = leansonic::verified::kQ4HcStride4_1544;
        constexpr int n8 = leansonic::verified::kQ4HcStride8_1544;
        float* s_inj = reinterpret_cast<float*>(sx_q); // [2 * 8 * 8] = 512 B
        const int w = tid >> 5;
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
        for (int it = 0; it < (n8 / 256); ++it) {
            const uint4 w0 = q4_ld_stream_u4(p0 + it * 256);
            const uint4 w1 = q4_ld_stream_u4(p1 + it * 256);
            auto step_u = [&](int u, float& acc0, float& acc1) {
                if (u < cnt) {
                    const float4* px = xp + u * s4 + it * 512;
                    const float4 x0 = px[0], x1 = px[1];
                    acc0 = fmaf(bf16_to_f32(w0.x & 0xFFFFu), x0.x, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.x >> 16),     x0.y, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.y & 0xFFFFu), x0.z, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.y >> 16),     x0.w, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.z & 0xFFFFu), x1.x, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.z >> 16),     x1.y, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.w & 0xFFFFu), x1.z, acc0);
                    acc0 = fmaf(bf16_to_f32(w0.w >> 16),     x1.w, acc0);
                    acc1 = fmaf(bf16_to_f32(w1.x & 0xFFFFu), x0.x, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.x >> 16),     x0.y, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.y & 0xFFFFu), x0.z, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.y >> 16),     x0.w, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.z & 0xFFFFu), x1.x, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.z >> 16),     x1.y, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.w & 0xFFFFu), x1.z, acc1);
                    acc1 = fmaf(bf16_to_f32(w1.w >> 16),     x1.w, acc1);
                }
            };
            step_u(0, a0_0, a1_0); step_u(1, a0_1, a1_1);
            step_u(2, a0_2, a1_2); step_u(3, a0_3, a1_3);
            step_u(4, a0_4, a1_4); step_u(5, a0_5, a1_5);
            step_u(6, a0_6, a1_6); step_u(7, a0_7, a1_7);
        }
        auto store_u = [&](int u, float acc0, float acc1) {
            if (u < cnt) {
                const float v0 = warp_sum(acc0);
                const float v1 = warp_sum(acc1);
                if ((tid & 31) == 0) {
                    s_inj[0 * 64 + u * 8 + w] = v0;
                    s_inj[1 * 64 + u * 8 + w] = v1;
                }
            }
        };
        store_u(0, a0_0, a1_0); store_u(1, a0_1, a1_1);
        store_u(2, a0_2, a1_2); store_u(3, a0_3, a1_3);
        store_u(4, a0_4, a1_4); store_u(5, a0_5, a1_5);
        store_u(6, a0_6, a1_6); store_u(7, a0_7, a1_7);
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

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int sub_cb = lane >> 3;
    const int c8 = lane & 7;
    constexpr int n_cb = leansonic::verified::kQ4HcNCb128_1544; // 8192 / 128

    if (rows_cta == 2) {
        const int r0 = cta_x * 2;
        const int r1 = r0 + 1;
        uint32_t (*s_cb2)[8][64] = reinterpret_cast<uint32_t (*)[8][64]>(sx_q);
        float (*s_wsc2)[64] = reinterpret_cast<float (*)[64]>(sx_q + 1024);
        if (tid < n_cb) {
            s_wsc2[0][tid] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r0) * n_cb + tid]);
            s_wsc2[1][tid] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r1) * n_cb + tid]);
        }
        #pragma unroll 1
        for (int step = 0; step < 2; ++step) {
            const int cb_base = step * 32 + warp * 4;
            const int cb = cb_base + sub_cb;
            const uint4 w0 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r0), kQ4HcD, cb, c8);
            const uint4 w1 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r1), kQ4HcD, cb, c8);
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s0_4 = 0.0f, s0_5 = 0.0f, s0_6 = 0.0f, s0_7 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            float s1_4 = 0.0f, s1_5 = 0.0f, s1_6 = 0.0f, s1_7 = 0.0f;
            auto step_q = [&](int q, uint32_t w0q, uint32_t w1q, bool first) {
                float g0, g1, g2, g3, h0, h1, h2, h3;
                fp8x4_e4m3_to_f32x4(w0q, g0, g1, g2, g3);
                fp8x4_e4m3_to_f32x4(w1q, h0, h1, h2, h3);
                auto upd = [&](int u, float& a0, float& a1) {
                    if (u < cnt) {
                        const float4 x = reinterpret_cast<const float4*>(
                            hc_norm_f32 + static_cast<size_t>(b0 + u) * kQ4HcD + cb_base * 128)[lane * 4 + q];
                        a0 = first
                            ? fmaf(g3, x.w, fmaf(g2, x.z, fmaf(g1, x.y, __fmul_rn(g0, x.x))))
                            : fmaf(g3, x.w, fmaf(g2, x.z, fmaf(g1, x.y, fmaf(g0, x.x, a0))));
                        a1 = first
                            ? fmaf(h3, x.w, fmaf(h2, x.z, fmaf(h1, x.y, __fmul_rn(h0, x.x))))
                            : fmaf(h3, x.w, fmaf(h2, x.z, fmaf(h1, x.y, fmaf(h0, x.x, a1))));
                    }
                };
                upd(0, s0_0, s1_0); upd(1, s0_1, s1_1);
                upd(2, s0_2, s1_2); upd(3, s0_3, s1_3);
                upd(4, s0_4, s1_4); upd(5, s0_5, s1_5);
                upd(6, s0_6, s1_6); upd(7, s0_7, s1_7);
            };
            step_q(0, w0.x, w1.x, true);
            step_q(1, w0.y, w1.y, false);
            step_q(2, w0.z, w1.z, false);
            step_q(3, w0.w, w1.w, false);
            auto fin_u = [&](int u, float v0, float v1) {
                if (u < cnt) {
                    const float r_sum0 = subtile8_sum_f32(v0);
                    const float r_sum1 = subtile8_sum_f32(v1);
                    if (c8 == 0) {
                        s_cb2[0][u][cb] = __float_as_uint(r_sum0);
                        s_cb2[1][u][cb] = __float_as_uint(r_sum1);
                    }
                }
            };
            fin_u(0, s0_0, s1_0); fin_u(1, s0_1, s1_1);
            fin_u(2, s0_2, s1_2); fin_u(3, s0_3, s1_3);
            fin_u(4, s0_4, s1_4); fin_u(5, s0_5, s1_5);
            fin_u(6, s0_6, s1_6); fin_u(7, s0_7, s1_7);
        }
        __syncthreads();
        if (tid < 16) {
            const int sub = tid >> 3; // 0 or 1
            const int u = tid & 7;
            if (u < cnt) {
                float acc = 0.0f;
                #pragma unroll 8
                for (int cb = 0; cb < n_cb; ++cb) {
                    acc = fmaf(__uint_as_float(s_cb2[sub][u][cb]), s_wsc2[sub][cb], acc);
                }
                hc_low_out[static_cast<size_t>(b0 + u) * 256u + r0 + sub] = silu_f32(acc * 0.25f);
            }
        }
        return;
    }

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
            float wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7, wf8, wf9, wfa, wfb, wfc, wfd, wfe, wff;
            fp8x4_e4m3_to_f32x4(w16.x, wf0, wf1, wf2, wf3);
            fp8x4_e4m3_to_f32x4(w16.y, wf4, wf5, wf6, wf7);
            fp8x4_e4m3_to_f32x4(w16.z, wf8, wf9, wfa, wfb);
            fp8x4_e4m3_to_f32x4(w16.w, wfc, wfd, wfe, wff);
            auto dot_u = [&](int u) {
                const float4* xp4 = reinterpret_cast<const float4*>(
                    hc_norm_f32 + static_cast<size_t>(b0 + u) * kQ4HcD + cb_base * 128) + lane * 4;
                const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                float s = fmaf(wf3, x0.w, fmaf(wf2, x0.z, fmaf(wf1, x0.y, wf0 * x0.x)));
                s = fmaf(wf7, x1.w, fmaf(wf6, x1.z, fmaf(wf5, x1.y, fmaf(wf4, x1.x, s))));
                s = fmaf(wfb, x2.w, fmaf(wfa, x2.z, fmaf(wf9, x2.y, fmaf(wf8, x2.x, s))));
                s = fmaf(wff, x3.w, fmaf(wfe, x3.z, fmaf(wfd, x3.y, fmaf(wfc, x3.x, s))));
                const float sum8 = subtile8_sum_f32(s);
                if (c8 == 0) s_cb_raw[u][cb] = __float_as_uint(sum8);
            };
            if (cnt == 1) {
                dot_u(0);
            } else if (cnt <= 4) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < cnt) dot_u(u);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) dot_u(u);
                }
            }
        }
    } else {
        constexpr int q_stride = leansonic::verified::kQ4HcStride4_1544;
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

// BQ5_fp8. Unified `B = 1..32` Co-Resident `260`-CTA (`BN=8, Split-K=8, BM=16, Block=128 = 4 K-warps`)
// Blackwell `mxf8f6f4` (`mma.m16n8k32.e4m3`) Tensor Core Hyper-Connection `mix_down + block_inj` (`#524`).
// - Packs `(cta_n = cta_x >> 3` in `0..31`, `ks = cta_x & 7` in `0..7)` across `256` CTAs (`+ 4` `inj` CTAs = `260` CTAs):
//   `100%` of all `8` MMA N-columns active (`8,192` total MMAs vs `65,536` at `BN=1`), `8x` fewer `sA` loads,
//   `2` K-blocks/warp, `4 CTAs/SM` (`all 260 CTAs co-resident in 1 wave on 110 SMs, 64 KiB L1 intact!`).
// - Writes `[B, 8, 256]` partial sums to `hc_low_out`, fused-reduced + `silu(0.25*x)` inside `q4_vf_fp8_hc_up_mix4_b8`
//   with `0` extra launches and `100% 0-ULP` batch invariance across `Solo (B=1)`, `Verify (B=2..16)`, and `MultiSeq (C=1..32)`!
// Grid: `(256 + (inj_bf16 ? 16 : 0), ceil(B / 16))`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_fp8_hc_down_inj_b8(
    const void* __restrict__ wd_main,
    const uint16_t* __restrict__ wd_sc_f16, // [256, 64]
    const uint16_t* __restrict__ inj_bf16,  // [4, 8192] or nullptr
    const float* hc_norm_f32,               // [B, 8192] (PDL upstream: no __restrict__)
    const uint32_t* xq_e4m3,                // [B, 2048] (PDL upstream: no __restrict__)
    const float* xsc_pre,                   // [B, 64]   (PDL upstream: no __restrict__)
    float* __restrict__ hc_low_out,         // [B, 8, 256] + [B, 4, 4] deterministic Split-K partials
    float* __restrict__ hc_inj_out,         // [B, 4] or nullptr
    int B_raw) {
    using namespace q4_bq;
    const bool is_q8 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = is_q8 ? (B_raw & 0x3FFFFFFF) : B_raw;
    const int cta_x = static_cast<int>(blockIdx.x);
    const int bm = static_cast<int>(blockIdx.y) * 16;
    const int cnt_m = (B - bm < 16) ? (B - bm) : 16;
    if (cnt_m <= 0) return;

    const int tid = threadIdx.x; // 0..127
    const int kw = tid >> 5;     // 0..3 (`4` K-warps, `2` K-blocks each!)
    const int lane = tid & 31;

    __shared__ uint32_t sA[4][16][32]; // 8,192 B (aliased for `s_inj` on CTAs `256..271`)
    __shared__ uint32_t sB[4][8][32];  // 4,096 B (`all 8 N-rows active!`)
    __shared__ float2 s_d[3][16][4];   // 1,536 B
    __shared__ float s_xsc[4][16];     //   256 B
    __shared__ float s_wsc[4][8];      //   128 B (`14,208 B` -> `4 CTAs/SM` = `440 CTAs` co-resident on `110` SMs!)

    // CTAs `256..271` (`4` rows x `4` K-slices = `272 <= 440` co-resident CTAs!):
    // Hoist `2` `uint4` BF16 weights ONCE into registers (`~1.4 us`, `0.00 us` tail!), writing `[B, 4, 4]` partials
    // reduced deterministically by `q4_vf_fp8_hc_up_mix4_b8` (`100% 0-ULP` batch-invariant across `B = 1..32`!).
    if (cta_x >= 256) {
        const int sub = cta_x - 256;
        const int ir = sub >> 2;
        const int ks4 = sub & 3;
        if (ir >= 4 || inj_bf16 == nullptr || hc_inj_out == nullptr) return;
        constexpr int s4 = leansonic::verified::kQ4HcStride4_1544;
        const uint4* p0 = reinterpret_cast<const uint4*>(
            inj_bf16 + static_cast<size_t>(ir) * kQ4HcD + static_cast<size_t>(ks4) * 2048u) + tid;
        const uint4 w0 = q4_ld_stream_u4(p0);
        const uint4 w1 = q4_ld_stream_u4(p0 + 128);
        const float g0 = bf16_to_f32(w0.x & 0xFFFFu), g1 = bf16_to_f32(w0.x >> 16);
        const float g2 = bf16_to_f32(w0.y & 0xFFFFu), g3 = bf16_to_f32(w0.y >> 16);
        const float g4 = bf16_to_f32(w0.z & 0xFFFFu), g5 = bf16_to_f32(w0.z >> 16);
        const float g6 = bf16_to_f32(w0.w & 0xFFFFu), g7 = bf16_to_f32(w0.w >> 16);
        const float h0 = bf16_to_f32(w1.x & 0xFFFFu), h1 = bf16_to_f32(w1.x >> 16);
        const float h2 = bf16_to_f32(w1.y & 0xFFFFu), h3 = bf16_to_f32(w1.y >> 16);
        const float h4 = bf16_to_f32(w1.z & 0xFFFFu), h5 = bf16_to_f32(w1.z >> 16);
        const float h6 = bf16_to_f32(w1.w & 0xFFFFu), h7 = bf16_to_f32(w1.w >> 16);
        q4_pdl_wait();
        float* s_inj = reinterpret_cast<float*>(sA); // [16 * 4] = 256 B
        const float4* xp_base = reinterpret_cast<const float4*>(
            hc_norm_f32 + static_cast<size_t>(bm) * kQ4HcD + static_cast<size_t>(ks4) * 2048u) + tid * 2;
        #pragma unroll 1
        for (int u = 0; u < cnt_m; ++u) {
            const float4* px = xp_base + static_cast<size_t>(u) * s4;
            const float4 a0 = px[0], a1 = px[1];
            const float4 b0 = px[256], b1 = px[257];
            float ac = 0.0f;
            ac = fmaf(g0, a0.x, ac); ac = fmaf(g1, a0.y, ac);
            ac = fmaf(g2, a0.z, ac); ac = fmaf(g3, a0.w, ac);
            ac = fmaf(g4, a1.x, ac); ac = fmaf(g5, a1.y, ac);
            ac = fmaf(g6, a1.z, ac); ac = fmaf(g7, a1.w, ac);
            ac = fmaf(h0, b0.x, ac); ac = fmaf(h1, b0.y, ac);
            ac = fmaf(h2, b0.z, ac); ac = fmaf(h3, b0.w, ac);
            ac = fmaf(h4, b1.x, ac); ac = fmaf(h5, b1.y, ac);
            ac = fmaf(h6, b1.z, ac); ac = fmaf(h7, b1.w, ac);
            const float v = warp_sum(ac);
            if (lane == 0) s_inj[u * 4 + kw] = v;
        }
        __syncthreads();
        q4_pdl_trigger();
        if (tid < cnt_m) {
            const float part = (s_inj[tid * 4 + 0] + s_inj[tid * 4 + 1])
                             + (s_inj[tid * 4 + 2] + s_inj[tid * 4 + 3]);
            hc_low_out[(static_cast<size_t>(B) * 2048u)
                + (static_cast<size_t>(bm + tid) * 16u + static_cast<size_t>(ir) * 4u + static_cast<size_t>(ks4))] = part;
        }
        return;
    }

    const int cta_n = cta_x >> 3;         // 0..31 (`BN = 8` output rows `r_base .. r_base + 7`)
    const int ks = cta_x & 7;             // 0..7  (`Split-K = 8` -> `8` K-blocks `ks*8 .. ks*8 + 7`)
    const int r_base = cta_n * 8;
    const int cb0 = ks * 8 + kw * 2;
    const int cb1 = cb0 + 1;
    const int gid = lane >> 2;            // 0..7
    const int tid4 = lane & 3;            // 0..3
    const int r0_ld = lane >> 3;          // 0..3
    const int c8_ld = lane & 7;           // 0..7
    const int br = lane & 7;              // 0..7
    const int c0 = tid4 * 2;              // 0..6 (`all 8 MMA N-cols active!`)
    const bool small_m = (cnt_m <= 8);
    constexpr int n_cb = leansonic::verified::kQ4HcNCb128_1544;

    const uint4 bv0_0 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld), kQ4HcD, cb0, c8_ld);
    const uint4 bv1_0 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld + 4), kQ4HcD, cb0, c8_ld);
    q4_pdl_wait();

    if (cnt_m == 1) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = lane + s * 32;
            const int ar_z = idx >> 3;
            const int c8_z = idx & 7;
            if (ar_z > 0) {
                *reinterpret_cast<uint4*>(&sA[kw][ar_z][(c8_z ^ ar_z) * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    auto load_sa_cb = [&](int cb) {
        if (cnt_m == 1) {
            if (lane < 8) {
                *reinterpret_cast<uint4*>(&sA[kw][0][lane * 4]) =
                    reinterpret_cast<const uint4*>(xq_e4m3 + static_cast<size_t>(bm) * 2048u + cb * 32)[lane];
            }
            if (lane == 0) {
                s_xsc[kw][0] = xsc_pre[static_cast<size_t>(bm) * n_cb + cb];
            }
        } else if (small_m) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = lane + s * 32;
                const int ar_ld = idx >> 3;
                const int ac8 = idx & 7;
                const uint4 av = (ar_ld < cnt_m)
                    ? reinterpret_cast<const uint4*>(xq_e4m3 + static_cast<size_t>(bm + ar_ld) * 2048u + cb * 32)[ac8]
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sA[kw][ar_ld][(ac8 ^ ar_ld) * 4]) = av;
            }
            if (lane < 8) {
                s_xsc[kw][lane] = (lane < cnt_m)
                    ? xsc_pre[static_cast<size_t>(bm + lane) * n_cb + cb]
                    : 0.0f;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx = lane + s * 32;
                const int ar_ld = idx >> 3;
                const int ac8 = idx & 7;
                const uint4 av = (ar_ld < cnt_m)
                    ? reinterpret_cast<const uint4*>(xq_e4m3 + static_cast<size_t>(bm + ar_ld) * 2048u + cb * 32)[ac8]
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sA[kw][ar_ld][(ac8 ^ (ar_ld & 7)) * 4]) = av;
            }
            if (lane < 16) {
                s_xsc[kw][lane] = (lane < cnt_m)
                    ? xsc_pre[static_cast<size_t>(bm + lane) * n_cb + cb]
                    : 0.0f;
            }
        }
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // `cb0` (prefetch `cb1` weights while `cb0` executes MMA!)
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_0;
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_0;
    load_sa_cb(cb0);
    if (lane < 8) {
        s_wsc[kw][lane] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r_base + lane) * n_cb + cb0]);
    }
    __syncwarp();
    const uint4 bv0_1 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld), kQ4HcD, cb1, c8_ld);
    const uint4 bv1_1 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld + 4), kQ4HcD, cb1, c8_ld);
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        if (small_m) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a2, b0, b1;
                ldmatrix_x2_b16(a0, a2, &sA[kw][br][(c8 ^ br) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[kw][br][(c8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
        } else {
            const int ar = lane & 15;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3, b0, b1;
                q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[kw][ar][(ac8 ^ (ar & 7)) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[kw][br][(bc8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (is_q8) {
            d0 = static_cast<float>(id0); d1 = static_cast<float>(id1);
            d2 = static_cast<float>(id2); d3 = static_cast<float>(id3);
        }
        const float sx0 = s_xsc[kw][gid];
        const float sw0 = s_wsc[kw][c0], sw1 = s_wsc[kw][c0 + 1];
        acc0 = fmaf(d0, sw0 * sx0, acc0);
        acc1 = fmaf(d1, sw1 * sx0, acc1);
        if (!small_m) {
            const float sx1 = s_xsc[kw][gid + 8];
            acc2 = fmaf(d2, sw0 * sx1, acc2);
            acc3 = fmaf(d3, sw1 * sx1, acc3);
        }
    }
    __syncwarp();

    // `cb1`
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_1;
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_1;
    load_sa_cb(cb1);
    if (lane < 8) {
        s_wsc[kw][lane] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r_base + lane) * n_cb + cb1]);
    }
    __syncwarp();
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        if (small_m) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a2, b0, b1;
                ldmatrix_x2_b16(a0, a2, &sA[kw][br][(c8 ^ br) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[kw][br][(c8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
        } else {
            const int ar = lane & 15;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3, b0, b1;
                q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[kw][ar][(ac8 ^ (ar & 7)) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[kw][br][(bc8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (is_q8) {
            d0 = static_cast<float>(id0); d1 = static_cast<float>(id1);
            d2 = static_cast<float>(id2); d3 = static_cast<float>(id3);
        }
        const float sx0 = s_xsc[kw][gid];
        const float sw0 = s_wsc[kw][c0], sw1 = s_wsc[kw][c0 + 1];
        acc0 = fmaf(d0, sw0 * sx0, acc0);
        acc1 = fmaf(d1, sw1 * sx0, acc1);
        if (!small_m) {
            const float sx1 = s_xsc[kw][gid + 8];
            acc2 = fmaf(d2, sw0 * sx1, acc2);
            acc3 = fmaf(d3, sw1 * sx1, acc3);
        }
    }

    if (kw > 0) {
        if (gid < cnt_m) s_d[kw - 1][gid][tid4] = make_float2(acc0, acc1);
        if (gid + 8 < cnt_m) s_d[kw - 1][8 + gid][tid4] = make_float2(acc2, acc3);
    }
    __syncthreads();
    q4_pdl_trigger();

    if (kw == 0) {
        if (gid < cnt_m) {
            const float2 s1 = s_d[0][gid][tid4];
            const float2 s2 = s_d[1][gid][tid4];
            const float2 s3 = s_d[2][gid][tid4];
            *reinterpret_cast<float2*>(
                hc_low_out + ((static_cast<size_t>(bm + gid) * 8u + ks) * 256u) + r_base + c0) =
                make_float2(((acc0 + s1.x) + s2.x) + s3.x, ((acc1 + s1.y) + s2.y) + s3.y);
        }
        if (gid + 8 < cnt_m) {
            const float2 s1 = s_d[0][8 + gid][tid4];
            const float2 s2 = s_d[1][8 + gid][tid4];
            const float2 s3 = s_d[2][8 + gid][tid4];
            *reinterpret_cast<float2*>(
                hc_low_out + ((static_cast<size_t>(bm + gid + 8) * 8u + ks) * 256u) + r_base + c0) =
                make_float2(((acc2 + s1.x) + s2.x) + s3.x, ((acc3 + s1.y) + s2.y) + s3.y);
        }
    }
}

// BQ6_fp8. Unified `B = 1..32` Co-Resident `256`-CTA (`BN=8, BM=16, Block=128 = 4 Stream-warps`)
// Blackwell `mxf8f6f4` (`mma.m16n8k32.e4m3`) Tensor Core `mix_up + hc_mix4` (`#524`).
// - `256` CTAs x `9.75 KiB` SMEM -> `6 CTAs/SM` (`all 256 CTAs co-resident simultaneously on 110 SMs, 0 wave tail!`).
// - Warp `sw = 0..3` evaluates stream `s = sw` (`0` `s`-loop, `100%` of all `32` lanes & all `8` MMA N-cols active, `0-ULP`!).
// Grid: `(256, ceil(B / 16))`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 6) q4_vf_fp8_hc_up_mix4_b8(
    const void* __restrict__ wu_main,
    const uint16_t* __restrict__ wu_sc_f16, // [8192, 2]
    const float* hc_low,                    // [B, 8, 256] + [B, 4, 4] (PDL upstream: no __restrict__)
    const float* hc_normed,                 // [B, 8192] (PDL upstream: no __restrict__)
    float* __restrict__ out_x,              // [B, 2048]
    float* __restrict__ hc_inj_out,         // [B, 4] or nullptr
    int B_raw) {
    using namespace q4_bq;
    const bool is_q8 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = is_q8 ? (B_raw & 0x3FFFFFFF) : B_raw;
    const int tid = threadIdx.x;                  // 0..127
    const int sw = tid >> 5;                      // 0..3 (`1` warp per HC stream `s = sw`!)
    const int lane = tid & 31;
    const int gid = lane >> 2;                    // 0..7
    const int tid4 = lane & 3;                    // 0..3
    const int r0_ld = lane >> 3;                  // 0..3
    const int c8_ld = lane & 7;                   // 0..7
    const int br = lane & 7;                      // 0..7
    const int c0 = tid4 * 2;                      // 0..6 (`all 8 N-cols active!`)
    const int d_cta = static_cast<int>(blockIdx.x) * 8;
    const int bm = static_cast<int>(blockIdx.y) * 16;
    const int cnt_m = (B - bm < 16) ? (B - bm) : 16;
    if (cnt_m <= 0 || d_cta >= kQ4D) return;

    __shared__ uint32_t sA[2][16][32];  // 4,096 B (`E4M3`)
    __shared__ uint32_t sB[4][8][32];   // 4,096 B (`E4M3` direct `ldmatrix`, `0` unpack!)
    __shared__ float2 s_out[3][16][4];  // 1,536 B (`streams 1..3 partial sums`)
    __shared__ float s_xsc[2][16];      //   128 B
    __shared__ float s_wsc[4][8];       //   128 B (`9,984 B` -> `6 CTAs/SM` inside `64 KiB`!)

    const int row_base = sw * kQ4D + d_cta;
    const uint4 bv0_c0 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld), 256, 0, c8_ld);
    const uint4 bv1_c0 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld + 4), 256, 0, c8_ld);
    q4_pdl_wait();

    const bool small_m = (cnt_m <= 8);
    const int lim_m = (cnt_m == 1) ? 1 : (small_m ? 8 : 16);
    const int c8_a = lane >> 2;
    const int sub4_a = lane & 3;
    if (cnt_m == 1) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = lane + s * 32;
            const int ar_z = idx >> 3;
            const int c8_z = idx & 7;
            if (ar_z > 0 && sw < 2) {
                *reinterpret_cast<uint4*>(&sA[sw][ar_z][(c8_z ^ ar_z) * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    for (int idx = sw; idx < lim_m * 2; idx += 4) {
        const int u = idx >> 1;
        const int cb = idx & 1;
        uint32_t pk = 0u;
        float sc = 0.0f;
        if (u < cnt_m) {
            const size_t base_u = (static_cast<size_t>(bm + u) * 8u) * 256u + cb * 128u + lane * 4u;
            const float4 p0 = *reinterpret_cast<const float4*>(hc_low + base_u + 0u * 256u);
            const float4 p1 = *reinterpret_cast<const float4*>(hc_low + base_u + 1u * 256u);
            const float4 p2 = *reinterpret_cast<const float4*>(hc_low + base_u + 2u * 256u);
            const float4 p3 = *reinterpret_cast<const float4*>(hc_low + base_u + 3u * 256u);
            const float4 p4 = *reinterpret_cast<const float4*>(hc_low + base_u + 4u * 256u);
            const float4 p5 = *reinterpret_cast<const float4*>(hc_low + base_u + 5u * 256u);
            const float4 p6 = *reinterpret_cast<const float4*>(hc_low + base_u + 6u * 256u);
            const float4 p7 = *reinterpret_cast<const float4*>(hc_low + base_u + 7u * 256u);
            auto red8 = [](float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
                return silu_f32((((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))) * 0.25f);
            };
            const float4 xv = make_float4(
                red8(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x),
                red8(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y),
                red8(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z),
                red8(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w));
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            if (is_q8) {
                sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
                const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
                const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
                const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
                pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else {
                sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                pk = q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
            }
        }
        sA[cb][u][(c8_a ^ (u & 7)) * 4 + sub4_a] = pk;
        if (lane == 0) s_xsc[cb][u] = sc;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // `cb = 0` (weights already prefetched into `bv0_c0, bv1_c0` while `sA` quantized!)
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_c0;
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_c0;
    if (lane < 8) {
        s_wsc[sw][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + lane) * 2u + 0]);
    }
    __syncwarp();
    const uint4 bv0_c1 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld), 256, 1, c8_ld);
    const uint4 bv1_c1 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld + 4), 256, 1, c8_ld);
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        if (small_m) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a2, b0, b1;
                ldmatrix_x2_b16(a0, a2, &sA[0][br][(c8 ^ br) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[sw][br][(c8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
        } else {
            const int ar = lane & 15;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3, b0, b1;
                q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[0][ar][(ac8 ^ (ar & 7)) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[sw][br][(bc8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (is_q8) {
            d0 = static_cast<float>(id0); d1 = static_cast<float>(id1);
            d2 = static_cast<float>(id2); d3 = static_cast<float>(id3);
        }
        const float sx0 = s_xsc[0][gid];
        const float sw0 = s_wsc[sw][c0], sw1 = s_wsc[sw][c0 + 1];
        acc0 = fmaf(d0, sw0 * sx0, acc0);
        acc1 = fmaf(d1, sw1 * sx0, acc1);
        if (!small_m) {
            const float sx1 = s_xsc[0][gid + 8];
            acc2 = fmaf(d2, sw0 * sx1, acc2);
            acc3 = fmaf(d3, sw1 * sx1, acc3);
        }
    }
    __syncwarp();

    // `cb = 1`
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_c1;
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_c1;
    if (lane < 8) {
        s_wsc[sw][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + lane) * 2u + 1]);
    }
    __syncwarp();
    float2 h0 = make_float2(0.0f, 0.0f), h1 = make_float2(0.0f, 0.0f);
    if (gid < cnt_m) {
        h0 = *reinterpret_cast<const float2*>(
            hc_normed + static_cast<size_t>(bm + gid) * kQ4HcD + row_base + c0);
    }
    if (gid + 8 < cnt_m) {
        h1 = *reinterpret_cast<const float2*>(
            hc_normed + static_cast<size_t>(bm + gid + 8) * kQ4HcD + row_base + c0);
    }
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        if (small_m) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a2, b0, b1;
                ldmatrix_x2_b16(a0, a2, &sA[1][br][(c8 ^ br) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[sw][br][(c8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
        } else {
            const int ar = lane & 15;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3, b0, b1;
                q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[1][ar][(ac8 ^ (ar & 7)) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[sw][br][(bc8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (is_q8) {
            d0 = static_cast<float>(id0); d1 = static_cast<float>(id1);
            d2 = static_cast<float>(id2); d3 = static_cast<float>(id3);
        }
        const float sx0 = s_xsc[1][gid];
        const float sw0 = s_wsc[sw][c0], sw1 = s_wsc[sw][c0 + 1];
        acc0 = fmaf(d0, sw0 * sx0, acc0);
        acc1 = fmaf(d1, sw1 * sx0, acc1);
        if (!small_m) {
            const float sx1 = s_xsc[1][gid + 8];
            acc2 = fmaf(d2, sw0 * sx1, acc2);
            acc3 = fmaf(d3, sw1 * sx1, acc3);
        }
    }

    float2 t0 = make_float2(sigmoid_f32(acc0) * h0.x, sigmoid_f32(acc1) * h0.y);
    float2 t1 = make_float2(sigmoid_f32(acc2) * h1.x, sigmoid_f32(acc3) * h1.y);
    if (sw > 0) {
        if (gid < cnt_m) s_out[sw - 1][gid][tid4] = t0;
        if (gid + 8 < cnt_m) s_out[sw - 1][8 + gid][tid4] = t1;
    }
    __syncthreads();
    q4_pdl_trigger();

    if (sw == 0) {
        if (gid < cnt_m) {
            const float2 s1 = s_out[0][gid][tid4];
            const float2 s2 = s_out[1][gid][tid4];
            const float2 s3 = s_out[2][gid][tid4];
            const float ox0 = (((t0.x + s1.x) + s2.x) + s3.x) * 0.25f;
            const float ox1 = (((t0.y + s1.y) + s2.y) + s3.y) * 0.25f;
            *reinterpret_cast<float2*>(out_x + static_cast<size_t>(bm + gid) * kQ4D + d_cta + c0) =
                make_float2(ox0, ox1);
        }
        if (gid + 8 < cnt_m) {
            const float2 s1 = s_out[0][8 + gid][tid4];
            const float2 s2 = s_out[1][8 + gid][tid4];
            const float2 s3 = s_out[2][8 + gid][tid4];
            const float ox2 = (((t1.x + s1.x) + s2.x) + s3.x) * 0.25f;
            const float ox3 = (((t1.y + s1.y) + s2.y) + s3.y) * 0.25f;
            *reinterpret_cast<float2*>(out_x + static_cast<size_t>(bm + gid + 8) * kQ4D + d_cta + c0) =
                make_float2(ox2, ox3);
        }
    }
    if (blockIdx.x == 0 && hc_inj_out != nullptr) {
        const float* inj_part = hc_low + static_cast<size_t>(B) * 2048u;
        if (tid < cnt_m * 4) {
            const int u = tid >> 2;
            const int ir = tid & 3;
            const float4 p = *reinterpret_cast<const float4*>(
                inj_part + static_cast<size_t>(bm + u) * 16u + static_cast<size_t>(ir) * 4u);
            hc_inj_out[static_cast<size_t>(bm + u) * 4u + ir] = (p.x + p.y) + (p.z + p.w);
        }
    }
}

// BQ6_fp8_sm9k (#1189): High-occupancy `9,216 B` SMEM (`7 CTAs/SM` vs `4 CTAs/SM` on `14,208 B`)
// `down_inj` fast path for `B <= 5`, keeping `uint4` coalesced loads + `ldmatrix.x2` + coherent PDL reads.
// Grid: `(256 + (inj_bf16 ? 16 : 0), 1)`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 7) q4_vf_fp8_hc_down_inj_sm9k_b8(
    const void* __restrict__ wd_main,
    const uint16_t* __restrict__ wd_sc_f16,
    const uint16_t* __restrict__ inj_bf16,
    const float* hc_norm_f32,
    const uint32_t* xq_e4m3,
    const float* xsc_pre,
    float* __restrict__ hc_low_out,
    float* __restrict__ hc_inj_out,
    int B_raw) {
    using namespace q4_bq;
    const bool is_q8 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = is_q8 ? (B_raw & 0x3FFFFFFF) : B_raw;
    if (B <= 0 || B > 8) return;
    const int cta_x = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int kw = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t sA[4][8][32]; // 4,096 B (aliased for `s_inj` on CTAs `256..271`)
    __shared__ uint32_t sB[4][8][32]; // 4,096 B
    __shared__ float2 s_d[3][8][4];   //   768 B
    __shared__ float s_xsc[4][8];     //   128 B
    __shared__ float s_wsc[4][8];     //   128 B (`9,216 B` total -> `7 CTAs/SM <= 64 KiB`!)

    if (cta_x >= 256) {
        const int sub = cta_x - 256;
        const int ir = sub >> 2;
        const int ks4 = sub & 3;
        if (ir >= 4 || inj_bf16 == nullptr || hc_inj_out == nullptr) return;
        constexpr int s4 = leansonic::verified::kQ4HcStride4_1544;
        const uint4* p0 = reinterpret_cast<const uint4*>(
            inj_bf16 + static_cast<size_t>(ir) * kQ4HcD + static_cast<size_t>(ks4) * 2048u) + tid;
        const uint4 w0 = q4_ld_stream_u4(p0);
        const uint4 w1 = q4_ld_stream_u4(p0 + 128);
        const float g0 = bf16_to_f32(w0.x & 0xFFFFu), g1 = bf16_to_f32(w0.x >> 16);
        const float g2 = bf16_to_f32(w0.y & 0xFFFFu), g3 = bf16_to_f32(w0.y >> 16);
        const float g4 = bf16_to_f32(w0.z & 0xFFFFu), g5 = bf16_to_f32(w0.z >> 16);
        const float g6 = bf16_to_f32(w0.w & 0xFFFFu), g7 = bf16_to_f32(w0.w >> 16);
        const float h0 = bf16_to_f32(w1.x & 0xFFFFu), h1 = bf16_to_f32(w1.x >> 16);
        const float h2 = bf16_to_f32(w1.y & 0xFFFFu), h3 = bf16_to_f32(w1.y >> 16);
        const float h4 = bf16_to_f32(w1.z & 0xFFFFu), h5 = bf16_to_f32(w1.z >> 16);
        const float h6 = bf16_to_f32(w1.w & 0xFFFFu), h7 = bf16_to_f32(w1.w >> 16);
        q4_pdl_wait();
        float* s_inj = reinterpret_cast<float*>(sA);
        const float4* xp_base = reinterpret_cast<const float4*>(
            hc_norm_f32 + static_cast<size_t>(ks4) * 2048u) + tid * 2;
        #pragma unroll 1
        for (int u = 0; u < B; ++u) {
            const float4* px = xp_base + static_cast<size_t>(u) * s4;
            const float4 a0 = px[0], a1 = px[1];
            const float4 b0 = px[256], b1 = px[257];
            float ac = 0.0f;
            ac = fmaf(g0, a0.x, ac); ac = fmaf(g1, a0.y, ac);
            ac = fmaf(g2, a0.z, ac); ac = fmaf(g3, a0.w, ac);
            ac = fmaf(g4, a1.x, ac); ac = fmaf(g5, a1.y, ac);
            ac = fmaf(g6, a1.z, ac); ac = fmaf(g7, a1.w, ac);
            ac = fmaf(h0, b0.x, ac); ac = fmaf(h1, b0.y, ac);
            ac = fmaf(h2, b0.z, ac); ac = fmaf(h3, b0.w, ac);
            ac = fmaf(h4, b1.x, ac); ac = fmaf(h5, b1.y, ac);
            ac = fmaf(h6, b1.z, ac); ac = fmaf(h7, b1.w, ac);
            const float v = warp_sum(ac);
            if (lane == 0) s_inj[u * 4 + kw] = v;
        }
        __syncthreads();
        q4_pdl_trigger();
        if (tid < B) {
            const float part = (s_inj[tid * 4 + 0] + s_inj[tid * 4 + 1])
                             + (s_inj[tid * 4 + 2] + s_inj[tid * 4 + 3]);
            hc_low_out[(static_cast<size_t>(B) * 2048u)
                + (static_cast<size_t>(tid) * 16u + static_cast<size_t>(ir) * 4u + static_cast<size_t>(ks4))] = part;
        }
        return;
    }

    const int cta_n = cta_x >> 3;
    const int ks = cta_x & 7;
    const int r_base = cta_n * 8;
    const int cb0 = ks * 8 + kw * 2;
    const int cb1 = cb0 + 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r0_ld = lane >> 3;
    const int c8_ld = lane & 7;
    const int br = lane & 7;
    const int c0 = tid4 * 2;
    constexpr int n_cb = leansonic::verified::kQ4HcNCb128_1544;

    const uint4 bv0_0 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld), kQ4HcD, cb0, c8_ld);
    const uint4 bv1_0 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld + 4), kQ4HcD, cb0, c8_ld);
    q4_pdl_wait();

    auto load_sa_cb = [&](int cb) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = lane + s * 32;
            const int ar_ld = idx >> 3;
            const int ac8 = idx & 7;
            const uint4 av = (ar_ld < B)
                ? reinterpret_cast<const uint4*>(xq_e4m3 + static_cast<size_t>(ar_ld) * 2048u + cb * 32)[ac8]
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[kw][ar_ld][(ac8 ^ ar_ld) * 4]) = av;
        }
        if (lane < 8) {
            s_xsc[kw][lane] = (lane < B) ? xsc_pre[static_cast<size_t>(lane) * n_cb + cb] : 0.0f;
        }
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_0;
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_0;
    load_sa_cb(cb0);
    if (lane < 8) {
        s_wsc[kw][lane] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r_base + lane) * n_cb + cb0]);
    }
    __syncwarp();
    const uint4 bv0_1 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld), kQ4HcD, cb1, c8_ld);
    const uint4 bv1_1 = load_w16_tc(kFmtFp8, wd_main, nullptr, static_cast<size_t>(r_base + r0_ld + 4), kQ4HcD, cb1, c8_ld);
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int c8 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a2, b0, b1;
            ldmatrix_x2_b16(a0, a2, &sA[kw][br][(c8 ^ br) * 4]);
            ldmatrix_x2_b16(b0, b1, &sB[kw][br][(c8 ^ br) * 4]);
            if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
            else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
        if (is_q8) { d0 = static_cast<float>(id0); d1 = static_cast<float>(id1); }
        const float sx0 = s_xsc[kw][gid];
        acc0 = fmaf(d0, s_wsc[kw][c0] * sx0, acc0);
        acc1 = fmaf(d1, s_wsc[kw][c0 + 1] * sx0, acc1);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_1;
    *reinterpret_cast<uint4*>(&sB[kw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_1;
    load_sa_cb(cb1);
    if (lane < 8) {
        s_wsc[kw][lane] = f16_to_f32(wd_sc_f16[static_cast<size_t>(r_base + lane) * n_cb + cb1]);
    }
    __syncwarp();
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int c8 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a2, b0, b1;
            ldmatrix_x2_b16(a0, a2, &sA[kw][br][(c8 ^ br) * 4]);
            ldmatrix_x2_b16(b0, b1, &sB[kw][br][(c8 ^ br) * 4]);
            if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
            else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
        if (is_q8) { d0 = static_cast<float>(id0); d1 = static_cast<float>(id1); }
        const float sx0 = s_xsc[kw][gid];
        acc0 = fmaf(d0, s_wsc[kw][c0] * sx0, acc0);
        acc1 = fmaf(d1, s_wsc[kw][c0 + 1] * sx0, acc1);
    }
    if (kw > 0 && gid < B) s_d[kw - 1][gid][tid4] = make_float2(acc0, acc1);
    __syncthreads();
    q4_pdl_trigger();
    if (kw == 0 && gid < B) {
        const float2 s1 = s_d[0][gid][tid4];
        const float2 s2 = s_d[1][gid][tid4];
        const float2 s3 = s_d[2][gid][tid4];
        *reinterpret_cast<float2*>(
            hc_low_out + ((static_cast<size_t>(gid) * 8u + ks) * 256u) + r_base + c0) =
            make_float2(((acc0 + s1.x) + s2.x) + s3.x, ((acc1 + s1.y) + s2.y) + s3.y);
    }
}

// BQ6_fp8_up_sm7k (#1189): High-occupancy `7,104 B` SMEM (`8 CTAs/SM` = `56.8 KiB <= 64 KiB`)
// streaming `q4_ld_stream_u4` (`ld.global.cs.v4.u32`) `up_mix4` fast path for `B <= 8` (`0-ULP`!).
// Prevents `80 x 2 MiB = 160 MiB` `wu_main` reads from thrashing L2 (`96 MiB` / `64 MiB`).
// Grid: `(256, 1)`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 8) q4_vf_fp8_hc_up_mix4_sm7k_b8(
    const void* __restrict__ wu_main,
    const uint16_t* __restrict__ wu_sc_f16,
    const float* hc_low,
    const float* hc_normed,
    float* __restrict__ out_x,
    float* __restrict__ hc_inj_out,
    int B_raw) {
    using namespace q4_bq;
    const bool is_q8 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = is_q8 ? (B_raw & 0x3FFFFFFF) : B_raw;
    if (B <= 0 || B > 8) return;
    const int tid = threadIdx.x;
    const int sw = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r0_ld = lane >> 3;
    const int c8_ld = lane & 7;
    const int br = lane & 7;
    const int c0 = tid4 * 2;
    const int d_cta = static_cast<int>(blockIdx.x) * 8;
    if (d_cta >= kQ4D) return;

    __shared__ uint32_t sA[2][8][32];  // 2,048 B
    __shared__ uint32_t sB[4][8][32];  // 4,096 B
    __shared__ float2 s_out[3][8][4];  //   768 B
    __shared__ float s_xsc[2][8];      //    64 B
    __shared__ float s_wsc[4][8];      //   128 B (`7,104 B` -> `8 CTAs/SM <= 64 KiB`!)

    const int row_base = sw * kQ4D + d_cta;
    const uint4 bv0_c0 = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(row_base + r0_ld) * 256u) + c8_ld);
    const uint4 bv1_c0 = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(row_base + r0_ld + 4) * 256u) + c8_ld);
    q4_pdl_wait();

    const int c8_a = lane >> 2;
    const int sub4_a = lane & 3;
    for (int idx = sw; idx < 16; idx += 4) {
        const int u = idx >> 1;
        const int cb = idx & 1;
        uint32_t pk = 0u;
        float sc = 0.0f;
        if (u < B) {
            const size_t base_u = (static_cast<size_t>(u) * 8u) * 256u + cb * 128u + lane * 4u;
            const float4 p0 = *reinterpret_cast<const float4*>(hc_low + base_u + 0u * 256u);
            const float4 p1 = *reinterpret_cast<const float4*>(hc_low + base_u + 1u * 256u);
            const float4 p2 = *reinterpret_cast<const float4*>(hc_low + base_u + 2u * 256u);
            const float4 p3 = *reinterpret_cast<const float4*>(hc_low + base_u + 3u * 256u);
            const float4 p4 = *reinterpret_cast<const float4*>(hc_low + base_u + 4u * 256u);
            const float4 p5 = *reinterpret_cast<const float4*>(hc_low + base_u + 5u * 256u);
            const float4 p6 = *reinterpret_cast<const float4*>(hc_low + base_u + 6u * 256u);
            const float4 p7 = *reinterpret_cast<const float4*>(hc_low + base_u + 7u * 256u);
            auto red8 = [](float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
                return silu_f32((((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))) * 0.25f);
            };
            const float4 xv = make_float4(
                red8(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x),
                red8(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y),
                red8(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z),
                red8(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w));
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            if (is_q8) {
                sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                const uint32_t c_0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
                const uint32_t c_1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
                const uint32_t c_2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
                const uint32_t c_3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
                pk = c_0 | (c_1 << 8) | (c_2 << 16) | (c_3 << 24);
            } else {
                sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                pk = q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
            }
        }
        sA[cb][u][(c8_a ^ u) * 4 + sub4_a] = pk;
        if (lane == 0) s_xsc[cb][u] = sc;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_c0;
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_c0;
    if (lane < 8) {
        s_wsc[sw][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + lane) * 2u + 0]);
    }
    __syncwarp();
    const uint4 bv0_c1 = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(row_base + r0_ld) * 256u + 128u) + c8_ld);
    const uint4 bv1_c1 = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(wu_main) + static_cast<size_t>(row_base + r0_ld + 4) * 256u + 128u) + c8_ld);
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int c8 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a2, b0, b1;
            ldmatrix_x2_b16(a0, a2, &sA[0][br][(c8 ^ br) * 4]);
            ldmatrix_x2_b16(b0, b1, &sB[sw][br][(c8 ^ br) * 4]);
            if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
            else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
        if (is_q8) { d0 = static_cast<float>(id0); d1 = static_cast<float>(id1); }
        const float sx0 = s_xsc[0][gid];
        acc0 = fmaf(d0, s_wsc[sw][c0] * sx0, acc0);
        acc1 = fmaf(d1, s_wsc[sw][c0 + 1] * sx0, acc1);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_c1;
    *reinterpret_cast<uint4*>(&sB[sw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_c1;
    if (lane < 8) {
        s_wsc[sw][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + lane) * 2u + 1]);
    }
    __syncwarp();
    float2 h0 = make_float2(0.0f, 0.0f);
    if (gid < B) {
        h0 = *reinterpret_cast<const float2*>(
            hc_normed + static_cast<size_t>(gid) * kQ4HcD + row_base + c0);
    }
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int c8 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a2, b0, b1;
            ldmatrix_x2_b16(a0, a2, &sA[1][br][(c8 ^ br) * 4]);
            ldmatrix_x2_b16(b0, b1, &sB[sw][br][(c8 ^ br) * 4]);
            if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, 0u, a2, 0u, b0, b1);
            else mma_fp8_tc(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
        if (is_q8) { d0 = static_cast<float>(id0); d1 = static_cast<float>(id1); }
        const float sx0 = s_xsc[1][gid];
        acc0 = fmaf(d0, s_wsc[sw][c0] * sx0, acc0);
        acc1 = fmaf(d1, s_wsc[sw][c0 + 1] * sx0, acc1);
    }
    float2 t0 = make_float2(sigmoid_f32(acc0) * h0.x, sigmoid_f32(acc1) * h0.y);
    if (sw > 0 && gid < B) s_out[sw - 1][gid][tid4] = t0;
    __syncthreads();
    q4_pdl_trigger();
    if (sw == 0 && gid < B) {
        const float2 s1 = s_out[0][gid][tid4];
        const float2 s2 = s_out[1][gid][tid4];
        const float2 s3 = s_out[2][gid][tid4];
        *reinterpret_cast<float2*>(out_x + static_cast<size_t>(gid) * kQ4D + d_cta + c0) =
            make_float2((((t0.x + s1.x) + s2.x) + s3.x) * 0.25f,
                        (((t0.y + s1.y) + s2.y) + s3.y) * 0.25f);
    }
    if (blockIdx.x == 0 && hc_inj_out != nullptr) {
        const float* inj_part = hc_low + static_cast<size_t>(B) * 2048u;
        if (tid < B * 4) {
            const int u = tid >> 2;
            const int ir = tid & 3;
            const float4 p = *reinterpret_cast<const float4*>(
                inj_part + static_cast<size_t>(u) * 16u + static_cast<size_t>(ir) * 4u);
            hc_inj_out[static_cast<size_t>(u) * 4u + ir] = (p.x + p.y) + (p.z + p.w);
        }
    }
}

// BQ6_fp8_pre (#730). Single-pass `hc_low` 8-way Split-K reduction + `silu(0.25*x)` + E4M3/INT8
// quantization + optional `hc_inj` reduction for `B >= 32` (`256x` fewer `hc_low` reads than
// repeating reduction inside every `mix_up` CTA, `0 B` SMEM, `100% 0-ULP` bit-exact!).
// Grid: `(B, 1)`, Block: `64` (`2` warps = `cb = 0, 1`).
extern "C" __global__ void __launch_bounds__(64, 8) q4_vf_fp8_hc_low_reduce_quant(
    const float* hc_low,                // [B, 8, 256] + [B, 4, 4] (PDL upstream)
    uint32_t* __restrict__ xq_low_out,  // [B, 64] (`E4M3` or `INT8` packed u32)
    float* __restrict__ xsc_low_out,    // [B, 2]
    float* __restrict__ hc_inj_out,     // [B, 4] or nullptr
    int B_raw) {
    using namespace q4_bq;
    const bool is_q8 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = is_q8 ? (B_raw & 0x3FFFFFFF) : B_raw;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= B) return;
    const int tid = threadIdx.x;
    const int cb = tid >> 5;   // 0 or 1
    const int lane = tid & 31; // 0..31
    q4_pdl_wait();

    const size_t base_u = (static_cast<size_t>(row) * 8u) * 256u + cb * 128u + lane * 4u;
    const float4 p0 = *reinterpret_cast<const float4*>(hc_low + base_u + 0u * 256u);
    const float4 p1 = *reinterpret_cast<const float4*>(hc_low + base_u + 1u * 256u);
    const float4 p2 = *reinterpret_cast<const float4*>(hc_low + base_u + 2u * 256u);
    const float4 p3 = *reinterpret_cast<const float4*>(hc_low + base_u + 3u * 256u);
    const float4 p4 = *reinterpret_cast<const float4*>(hc_low + base_u + 4u * 256u);
    const float4 p5 = *reinterpret_cast<const float4*>(hc_low + base_u + 5u * 256u);
    const float4 p6 = *reinterpret_cast<const float4*>(hc_low + base_u + 6u * 256u);
    const float4 p7 = *reinterpret_cast<const float4*>(hc_low + base_u + 7u * 256u);
    auto red8 = [](float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
        return silu_f32((((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))) * 0.25f);
    };
    const float4 xv = make_float4(
        red8(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x),
        red8(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y),
        red8(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z),
        red8(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w));
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    uint32_t pk = 0u;
    float sc = 0.0f;
    if (is_q8) {
        sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
        const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
        const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
        const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
        const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
        pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    } else {
        sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
        pk = q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
    }
    xq_low_out[static_cast<size_t>(row) * 64u + cb * 32u + lane] = pk;
    if (lane == 0) {
        xsc_low_out[static_cast<size_t>(row) * 2u + cb] = sc;
    }
    if (hc_inj_out != nullptr && tid < 4) {
        const float* inj_part = hc_low + static_cast<size_t>(B) * 2048u;
        const float4 p = *reinterpret_cast<const float4*>(
            inj_part + static_cast<size_t>(row) * 16u + static_cast<size_t>(tid) * 4u);
        hc_inj_out[static_cast<size_t>(row) * 4u + tid] = (p.x + p.y) + (p.z + p.w);
    }
    q4_pdl_trigger();
}

// BQ6_fp8_b64 (#730). High-Batch (`BM = 64`, `BN = 8`, `Block = 128 = 4 Stream-warps`)
// Blackwell `mxf8f6f4` / `mma.m16n8k32.s8` Tensor Core `mix_up + hc_mix4` consuming pre-quantized
// `xq_low`/`xsc_low`. Loads `wu_main` (`cb = 0, 1`) ONCE into `sB[2][4][8][32]` (`14.2 KiB` SMEM ->
// `4 CTAs/SM` inside `64 KiB` carveout!), cuts `hc_low` reads `256x` & `wu_main` reads `4x` (`100% 0-ULP`!).
// Grid: `(256, ceil(B / 64))`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_fp8_hc_up_mix4_b64(
    const void* __restrict__ wu_main,
    const uint16_t* __restrict__ wu_sc_f16, // [8192, 2]
    const uint32_t* xq_low,                 // [B, 64] (PDL upstream: no __restrict__)
    const float* xsc_low,                   // [B, 2]  (PDL upstream: no __restrict__)
    const float* hc_normed,                 // [B, 8192]
    float* __restrict__ out_x,              // [B, 2048]
    int B_raw) {
    using namespace q4_bq;
    const bool is_q8 = (B_raw >= 0) && ((B_raw & 0x40000000) != 0);
    const int B = is_q8 ? (B_raw & 0x3FFFFFFF) : B_raw;
    const int tid = threadIdx.x;                  // 0..127
    const int sw = tid >> 5;                      // 0..3 (`1` warp per HC stream)
    const int lane = tid & 31;
    const int gid = lane >> 2;                    // 0..7
    const int tid4 = lane & 3;                    // 0..3
    const int r0_ld = lane >> 3;                  // 0..3
    const int c8_ld = lane & 7;                   // 0..7
    const int br = lane & 7;                      // 0..7
    const int c0 = tid4 * 2;                      // 0..6
    const int d_cta = static_cast<int>(blockIdx.x) * 8;
    const int bm_base = static_cast<int>(blockIdx.y) * 64;
    const int cnt_tot = B - bm_base;
    if (cnt_tot <= 0 || d_cta >= kQ4D) return;
    const int n_sub = ((cnt_tot + 15) >> 4) < 4 ? ((cnt_tot + 15) >> 4) : 4;

    __shared__ uint32_t sA[2][16][32];    // 4,096 B
    __shared__ uint32_t sB[2][4][8][32];  // 8,192 B (both `cb = 0` and `cb = 1` cached across all `4` tiles!)
    __shared__ float2 s_out[3][16][4];    // 1,536 B
    __shared__ float s_xsc[2][16];        //   128 B
    __shared__ float s_wsc[2][4][8];      //   256 B (`14,208 B` -> `4 CTAs/SM` inside `64 KiB` carveout!)

    const int row_base = sw * kQ4D + d_cta;
    // Preload ALL weights (`cb = 0` and `cb = 1`) BEFORE `q4_pdl_wait()` (overlapped with `hc_low_reduce_quant`!).
    const uint4 bv0_c0 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld), 256, 0, c8_ld);
    const uint4 bv1_c0 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld + 4), 256, 0, c8_ld);
    const uint4 bv0_c1 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld), 256, 1, c8_ld);
    const uint4 bv1_c1 = load_w16_tc(kFmtFp8, wu_main, nullptr, static_cast<size_t>(row_base + r0_ld + 4), 256, 1, c8_ld);
    *reinterpret_cast<uint4*>(&sB[0][sw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_c0;
    *reinterpret_cast<uint4*>(&sB[0][sw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_c0;
    *reinterpret_cast<uint4*>(&sB[1][sw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0_c1;
    *reinterpret_cast<uint4*>(&sB[1][sw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1_c1;
    if (lane < 8) {
        s_wsc[0][sw][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + lane) * 2u + 0]);
        s_wsc[1][sw][lane] = f16_to_f32(wu_sc_f16[static_cast<size_t>(row_base + lane) * 2u + 1]);
    }
    __syncwarp();
    const float sw0_c0 = s_wsc[0][sw][c0], sw1_c0 = s_wsc[0][sw][c0 + 1];
    const float sw0_c1 = s_wsc[1][sw][c0], sw1_c1 = s_wsc[1][sw][c0 + 1];
    const int ar = lane & 15;
    const int u_ld = tid >> 3;  // 0..15 (`16` rows across `128` threads!)
    const int c8_a = tid & 7;   // 0..7 (`8` uint4 chunks per row!)

    q4_pdl_wait();

    #pragma unroll 1
    for (int tm = 0; tm < n_sub; ++tm) {
        const int bm = bm_base + tm * 16;
        const int cnt_m = (B - bm < 16) ? (B - bm) : 16;
        // Cooperative L2-hot load of `sA[0..1][0..15]` (`2 uint4` loads per thread total!)
        if (u_ld < cnt_m) {
            const uint32_t* xrow = xq_low + static_cast<size_t>(bm + u_ld) * 64u;
            *reinterpret_cast<uint4*>(&sA[0][u_ld][(c8_a ^ (u_ld & 7)) * 4]) =
                reinterpret_cast<const uint4*>(xrow)[c8_a];
            *reinterpret_cast<uint4*>(&sA[1][u_ld][(c8_a ^ (u_ld & 7)) * 4]) =
                reinterpret_cast<const uint4*>(xrow + 32u)[c8_a];
        } else {
            *reinterpret_cast<uint4*>(&sA[0][u_ld][(c8_a ^ (u_ld & 7)) * 4]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[1][u_ld][(c8_a ^ (u_ld & 7)) * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32) {
            const int u_s = tid & 15;
            const int cb_s = tid >> 4;
            s_xsc[cb_s][u_s] = (u_s < cnt_m) ? xsc_low[static_cast<size_t>(bm + u_s) * 2u + cb_s] : 0.0f;
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        // `cb = 0`
        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3, b0, b1;
                q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[0][ar][(ac8 ^ (ar & 7)) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[0][sw][br][(bc8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if (is_q8) {
                d0 = static_cast<float>(id0); d1 = static_cast<float>(id1);
                d2 = static_cast<float>(id2); d3 = static_cast<float>(id3);
            }
            const float sx0 = s_xsc[0][gid];
            const float sx1 = s_xsc[0][gid + 8];
            acc0 = fmaf(d0, sw0_c0 * sx0, acc0);
            acc1 = fmaf(d1, sw1_c0 * sx0, acc1);
            acc2 = fmaf(d2, sw0_c0 * sx1, acc2);
            acc3 = fmaf(d3, sw1_c0 * sx1, acc3);
        }
        // `cb = 1` + prefetch `hc_normed`
        float2 h0 = make_float2(0.0f, 0.0f), h1 = make_float2(0.0f, 0.0f);
        if (gid < cnt_m) {
            h0 = *reinterpret_cast<const float2*>(
                hc_normed + static_cast<size_t>(bm + gid) * kQ4HcD + row_base + c0);
        }
        if (gid + 8 < cnt_m) {
            h1 = *reinterpret_cast<const float2*>(
                hc_normed + static_cast<size_t>(bm + gid + 8) * kQ4HcD + row_base + c0);
        }
        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + (lane >> 4);
                const int bc8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3, b0, b1;
                q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[1][ar][(ac8 ^ (ar & 7)) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[1][sw][br][(bc8 ^ br) * 4]);
                if (is_q8) q4_mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
                else mma_fp8_tc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if (is_q8) {
                d0 = static_cast<float>(id0); d1 = static_cast<float>(id1);
                d2 = static_cast<float>(id2); d3 = static_cast<float>(id3);
            }
            const float sx0 = s_xsc[1][gid];
            const float sx1 = s_xsc[1][gid + 8];
            acc0 = fmaf(d0, sw0_c1 * sx0, acc0);
            acc1 = fmaf(d1, sw1_c1 * sx0, acc1);
            acc2 = fmaf(d2, sw0_c1 * sx1, acc2);
            acc3 = fmaf(d3, sw1_c1 * sx1, acc3);
        }
        const float2 t0 = make_float2(sigmoid_f32(acc0) * h0.x, sigmoid_f32(acc1) * h0.y);
        const float2 t1 = make_float2(sigmoid_f32(acc2) * h1.x, sigmoid_f32(acc3) * h1.y);
        if (sw > 0) {
            if (gid < cnt_m) s_out[sw - 1][gid][tid4] = t0;
            if (gid + 8 < cnt_m) s_out[sw - 1][8 + gid][tid4] = t1;
        }
        __syncthreads();
        if (tm + 1 == n_sub) q4_pdl_trigger();
        if (sw == 0) {
            if (gid < cnt_m) {
                const float2 s1 = s_out[0][gid][tid4];
                const float2 s2 = s_out[1][gid][tid4];
                const float2 s3 = s_out[2][gid][tid4];
                const float ox0 = (((t0.x + s1.x) + s2.x) + s3.x) * 0.25f;
                const float ox1 = (((t0.y + s1.y) + s2.y) + s3.y) * 0.25f;
                *reinterpret_cast<float2*>(out_x + static_cast<size_t>(bm + gid) * kQ4D + d_cta + c0) =
                    make_float2(ox0, ox1);
            }
            if (gid + 8 < cnt_m) {
                const float2 s1 = s_out[0][8 + gid][tid4];
                const float2 s2 = s_out[1][8 + gid][tid4];
                const float2 s3 = s_out[2][8 + gid][tid4];
                const float ox2 = (((t1.x + s1.x) + s2.x) + s3.x) * 0.25f;
                const float ox3 = (((t1.y + s1.y) + s2.y) + s3.y) * 0.25f;
                *reinterpret_cast<float2*>(out_x + static_cast<size_t>(bm + gid + 8) * kQ4D + d_cta + c0) =
                    make_float2(ox2, ox3);
            }
        }
        if (tm + 1 < n_sub) __syncthreads();
    }
}

// BQ5b. 4-Warp-Split-K (`BN=8, BM=16, Block=128`) `0-ULP` Blackwell INT8 Tensor Core Verify & MultiSeq GEMM (`#524`).
// `4` K-warps (`kw = 0..3`) process `4` 128-col blocks in parallel (`1,024` active warps on `rows = 2048`!),
// streaming `Q8/Q6/Q4` weights via coalesced `load_w16_tc` (`MLP = 2 x uint4`/warp) and reducing in exact
// `cb = 0..n_cb-1` FMA order (`100% 0-ULP` bit-for-bit identical to `Solo B=1`!).
// Grid: `(rows / 8, ceil(B / 16))`, Block: `128` (`14.38 KiB` SMEM -> `4 CTAs/SM` inside `64 KiB` carveout!).
extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_bq_gemm_tc_m16(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16,
    const float* x_f32_unused,
    const int32_t* xq_pre,
    const float* xsc_pre,
    float* __restrict__ y,
    int rows,
    int cols,
    int B,
    int fmt,
    int post_op) {
    (void)x_f32_unused;
    using namespace q4_bq;
    const int bn = static_cast<int>(blockIdx.x) * 8;
    const int bm = static_cast<int>(blockIdx.y) * 16;
    if (bn >= rows || bm >= B) return;

    const int tid = threadIdx.x;     // 0..127
    const int kw = tid >> 5;         // 0..3 (`4` K-warps!)
    const int lane = tid & 31;       // 0..31
    const int gid = lane >> 2;       // 0..7
    const int tid4 = lane & 3;       // 0..3
    const int n_cb = cols >> 7;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(xq_pre);

    __shared__ uint32_t sA[4][16][32]; // 8,192 B
    __shared__ uint32_t sB[4][8][32];  // 4,096 B
    __shared__ union {
        struct {
            int32_t s_d[3][32][4];     // 1,536 B (`kw = 1..3`)
            float s_xsc[4][16];        //   256 B
            float s_wsc[4][8];         //   128 B (`1,920 B`)
        } m16;
        struct {
            int32_t s_d[2][3][32][2];  // 1,536 B (2-stage `d0,d1` -> 1 barrier/step!)
            float s_xsc[2][4][8];      //   256 B
            float s_wsc[2][4][8];      //   256 B (`2,048 B`, total `14,336 B` -> `4 CTAs/SM` in `64 KiB`!)
        } m8;
    } sr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const bool small_m = (B - bm <= 8);
    const int r0_ld = lane >> 3;  // 0..3
    const int c8_ld = lane & 7;   // 0..7
    uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t raw_wsc = 0u;
    if (kw < n_cb) {
        raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld), cols, kw, c8_ld);
        raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld + 4), cols, kw, c8_ld);
        if (lane >= 16 && lane < 24) {
            raw_wsc = w_sc_f16[static_cast<size_t>(bn + (lane - 16)) * n_cb + kw];
        }
    }
    q4_pdl_wait();
    for (int cb_base = 0; cb_base < n_cb; cb_base += 4) {
        const int cb = cb_base + kw;
        const int st = (cb_base >> 2) & 1;
        if (cb < n_cb) {
            const uint4 bv0 = unpack_w16_tc(fmt, raw0);
            const uint4 bv1 = unpack_w16_tc(fmt, raw1);
            if (small_m) {
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int idx = lane + s * 32; // 0..63 (`8` M-rows x `8` 16B chunks)
                    const int ar_ld = idx >> 3;
                    const int ac8_ld = idx & 7;
                    const int gm = (bm + ar_ld < B) ? (bm + ar_ld) : (B - 1);
                    *reinterpret_cast<uint4*>(&sA[kw][ar_ld][(ac8_ld ^ (ar_ld & 7)) * 4]) =
                        reinterpret_cast<const uint4*>(xq_u32 + static_cast<size_t>(gm) * (cols >> 2) + cb * 32)[ac8_ld];
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int idx = lane + s * 32; // 0..127 (`16` M-rows x `8` 16B chunks)
                    const int ar_ld = idx >> 3;
                    const int ac8_ld = idx & 7;
                    const int gm = (bm + ar_ld < B) ? (bm + ar_ld) : (B - 1);
                    *reinterpret_cast<uint4*>(&sA[kw][ar_ld][(ac8_ld ^ (ar_ld & 7)) * 4]) =
                        reinterpret_cast<const uint4*>(xq_u32 + static_cast<size_t>(gm) * (cols >> 2) + cb * 32)[ac8_ld];
                }
            }
            *reinterpret_cast<uint4*>(&sB[kw][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0;
            *reinterpret_cast<uint4*>(&sB[kw][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1;
            if (small_m) {
                if (lane < 8) {
                    const int gm = bm + lane;
                    sr.m8.s_xsc[st][kw][lane] = (gm < B) ? xsc_pre[static_cast<size_t>(gm) * n_cb + cb] : 0.0f;
                } else if (lane >= 16 && lane < 24) {
                    sr.m8.s_wsc[st][kw][lane - 16] = f16_to_f32(raw_wsc);
                }
            } else {
                if (lane < 16) {
                    const int gm = bm + lane;
                    sr.m16.s_xsc[kw][lane] = (gm < B) ? xsc_pre[static_cast<size_t>(gm) * n_cb + cb] : 0.0f;
                } else if (lane < 24) {
                    sr.m16.s_wsc[kw][lane - 16] = f16_to_f32(raw_wsc);
                }
            }
            __syncwarp();
            if (cb + 4 < n_cb) {
                raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld), cols, cb + 4, c8_ld);
                raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld + 4), cols, cb + 4, c8_ld);
                if (lane >= 16 && lane < 24) {
                    raw_wsc = w_sc_f16[static_cast<size_t>(bn + (lane - 16)) * n_cb + (cb + 4)];
                }
            }

            const int ar = lane & 15;
            const int br = lane & 7;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (small_m) {
                const int ar8 = lane & 7;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + ((lane >> 3) & 1);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a2, b0, b1;
                    ldmatrix_x2_b16(a0, a2, &sA[kw][ar8][(ac8 ^ ar8) * 4]);
                    ldmatrix_x2_b16(b0, b1, &sB[kw][br][(bc8 ^ br) * 4]);
                    q4_mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                }
                if (kw > 0) {
                    sr.m8.s_d[st][kw - 1][lane][0] = d0;
                    sr.m8.s_d[st][kw - 1][lane][1] = d1;
                } else {
                    const int c0 = tid4 * 2;
                    const float sx0 = sr.m8.s_xsc[st][0][gid];
                    const float sw0 = sr.m8.s_wsc[st][0][c0], sw1 = sr.m8.s_wsc[st][0][c0 + 1];
                    acc0 = fmaf(static_cast<float>(d0), sw0 * sx0, acc0);
                    acc1 = fmaf(static_cast<float>(d1), sw1 * sx0, acc1);
                }
            } else {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3, b0, b1;
                    q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[kw][ar][(ac8 ^ (ar & 7)) * 4]);
                    ldmatrix_x2_b16(b0, b1, &sB[kw][br][(bc8 ^ br) * 4]);
                    q4_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                if (kw > 0) {
                    sr.m16.s_d[kw - 1][lane][0] = d0;
                    sr.m16.s_d[kw - 1][lane][1] = d1;
                    sr.m16.s_d[kw - 1][lane][2] = d2;
                    sr.m16.s_d[kw - 1][lane][3] = d3;
                } else {
                    const int c0 = tid4 * 2;
                    const float sx0 = sr.m16.s_xsc[0][gid], sx1 = sr.m16.s_xsc[0][gid + 8];
                    const float sw0 = sr.m16.s_wsc[0][c0], sw1 = sr.m16.s_wsc[0][c0 + 1];
                    acc0 = fmaf(static_cast<float>(d0), sw0 * sx0, acc0);
                    acc1 = fmaf(static_cast<float>(d1), sw1 * sx0, acc1);
                    acc2 = fmaf(static_cast<float>(d2), sw0 * sx1, acc2);
                    acc3 = fmaf(static_cast<float>(d3), sw1 * sx1, acc3);
                }
            }
        }
        __syncthreads();
        if (kw == 0) {
            const int c0 = tid4 * 2;
            if (small_m) {
                #pragma unroll
                for (int k = 1; k < 4; ++k) {
                    if (cb_base + k < n_cb) {
                        const float sx0 = sr.m8.s_xsc[st][k][gid];
                        const float sw0 = sr.m8.s_wsc[st][k][c0], sw1 = sr.m8.s_wsc[st][k][c0 + 1];
                        acc0 = fmaf(static_cast<float>(sr.m8.s_d[st][k - 1][lane][0]), sw0 * sx0, acc0);
                        acc1 = fmaf(static_cast<float>(sr.m8.s_d[st][k - 1][lane][1]), sw1 * sx0, acc1);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 1; k < 4; ++k) {
                    if (cb_base + k < n_cb) {
                        const float sx0 = sr.m16.s_xsc[k][gid], sx1 = sr.m16.s_xsc[k][gid + 8];
                        const float sw0 = sr.m16.s_wsc[k][c0], sw1 = sr.m16.s_wsc[k][c0 + 1];
                        acc0 = fmaf(static_cast<float>(sr.m16.s_d[k - 1][lane][0]), sw0 * sx0, acc0);
                        acc1 = fmaf(static_cast<float>(sr.m16.s_d[k - 1][lane][1]), sw1 * sx0, acc1);
                        acc2 = fmaf(static_cast<float>(sr.m16.s_d[k - 1][lane][2]), sw0 * sx1, acc2);
                        acc3 = fmaf(static_cast<float>(sr.m16.s_d[k - 1][lane][3]), sw1 * sx1, acc3);
                    }
                }
            }
        }
        if (!small_m && cb_base + 4 < n_cb) {
            __syncthreads();
        }
    }

    q4_pdl_trigger();
    if (kw == 0) {
        const int r0 = bm + gid;
        const int r1 = r0 + 8;
        const int col = bn + tid4 * 2;
        if (r0 < B) {
            *reinterpret_cast<float2*>(y + static_cast<size_t>(r0) * rows + col) =
                make_float2(apply_post_op(acc0, post_op), apply_post_op(acc1, post_op));
        }
        if (r1 < B) {
            *reinterpret_cast<float2*>(y + static_cast<size_t>(r1) * rows + col) =
                make_float2(apply_post_op(acc2, post_op), apply_post_op(acc3, post_op));
        }
    }
}

// BQ5c. 2-Warp-Split-K x 4-N-Warp (`BN=32, BM=16, Block=256`) `0-ULP` Blackwell INT8 Tensor Core Multi-4 GEMM (`#524`).
// `8` warps (`2` K-warps x `4` N-warps = `3,072` / `2,448` active warps across `110` SMs!) stream `Q8/Q6/Q4` weights
// via coalesced `load_w16_tc`, share `sA` `4x` across `BN=32`, and reduce in exact `cb = 0..n_cb-1` `0-ULP` FMA order!
// Grid: `((rows0+rows1+rows2+rows3) / 32, ceil(B / 16))`, Block: `256` (`14.38 KiB` SMEM -> `4 CTAs/SM = 32 warps/SM`!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_bq_gemm_multi4_tc_m16(
    const void* __restrict__ wm0, const void* __restrict__ wa0, const uint16_t* __restrict__ ws0, float* __restrict__ y0, int rows0,
    const void* __restrict__ wm1, const void* __restrict__ wa1, const uint16_t* __restrict__ ws1, float* __restrict__ y1, int rows1,
    const void* __restrict__ wm2, const void* __restrict__ wa2, const uint16_t* __restrict__ ws2, float* __restrict__ y2, int rows2,
    const void* __restrict__ wm3, const void* __restrict__ wa3, const uint16_t* __restrict__ ws3, float* __restrict__ y3, int rows3,
    const float* __restrict__ x_f32_unused,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    int cols,
    int B,
    int fmt) {
    (void)x_f32_unused;
    using namespace q4_bq;
    const int vr0 = static_cast<int>(blockIdx.x) * 32;
    const int bm = static_cast<int>(blockIdx.y) * 16;
    const int e0 = rows0;
    const int e1 = e0 + rows1;
    const int e2 = e1 + rows2;
    const int e3 = e2 + rows3;
    if (vr0 >= e3 || bm >= B) return;

    const void* w_main = wm0;
    const void* w_aux = wa0;
    const uint16_t* w_sc_f16 = ws0;
    float* y = y0;
    int rows = rows0;
    int bn = vr0;
    if (vr0 >= e2) {
        w_main = wm3; w_aux = wa3; w_sc_f16 = ws3; y = y3; rows = rows3; bn = vr0 - e2;
    } else if (vr0 >= e1) {
        w_main = wm2; w_aux = wa2; w_sc_f16 = ws2; y = y2; rows = rows2; bn = vr0 - e1;
    } else if (vr0 >= e0) {
        w_main = wm1; w_aux = wa1; w_sc_f16 = ws1; y = y1; rows = rows1; bn = vr0 - e0;
    }

    const int tid = threadIdx.x;     // 0..255
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;       // 0..31
    const int kw = warp >> 2;        // 0..1 (`2` K-warps!)
    const int nw = warp & 3;         // 0..3 (`4` N-warps!)
    const int wn = nw * 8;           // 0, 8, 16, 24
    const int gid = lane >> 2;       // 0..7
    const int tid4 = lane & 3;       // 0..3
    const int n_cb = cols >> 7;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(xq_pre);

    __shared__ uint32_t sA[2][16][32]; // 4,096 B
    __shared__ uint32_t sB[2][32][32]; // 8,192 B
    __shared__ int32_t s_d[4][32][4];  // 2,048 B (`kw == 1` staging)
    __shared__ float s_xsc[2][16];     //   128 B
    __shared__ float s_wsc[2][32];     //   256 B (`14,720 B` -> `4 CTAs/SM` inside `64 KiB`!)

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const bool small_m = (B - bm <= 8);
    const int r0_ld = lane >> 3;       // 0..3
    const int c8_ld = lane & 7;        // 0..7
    uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
    if (kw < n_cb) {
        raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + wn + r0_ld), cols, kw, c8_ld);
        raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + wn + r0_ld + 4), cols, kw, c8_ld);
    }
    for (int cb_base = 0; cb_base < n_cb; cb_base += 2) {
        const int cb = cb_base + kw;
        const int sub_tid = nw * 32 + lane; // 0..127 inside `kw` half-CTA
        if (cb < n_cb) {
            const uint4 bv0 = unpack_w16_tc(fmt, raw0);
            const uint4 bv1 = unpack_w16_tc(fmt, raw1);
            if (!small_m || sub_tid < 64) {
                const int ar_ld = sub_tid >> 3; // 0..7 (`small_m`) or 0..15
                const int ac8_ld = sub_tid & 7; // 0..7
                const int gm = (bm + ar_ld < B) ? (bm + ar_ld) : (B - 1);
                *reinterpret_cast<uint4*>(&sA[kw][ar_ld][(ac8_ld ^ (ar_ld & 7)) * 4]) =
                    reinterpret_cast<const uint4*>(xq_u32 + static_cast<size_t>(gm) * (cols >> 2) + cb * 32)[ac8_ld];
            }
            *reinterpret_cast<uint4*>(&sB[kw][wn + r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0;
            *reinterpret_cast<uint4*>(&sB[kw][wn + r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1;
            if (sub_tid < 16) {
                const int gm = bm + sub_tid;
                s_xsc[kw][sub_tid] = (gm < B) ? xsc_pre[static_cast<size_t>(gm) * n_cb + cb] : 0.0f;
            } else if (sub_tid < 48) {
                const int rn = sub_tid - 16;
                s_wsc[kw][rn] = f16_to_f32(w_sc_f16[static_cast<size_t>(bn + rn) * n_cb + cb]);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        {
            const int bar_id = kw + 1;
            asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
        }
#else
        __syncthreads();
#endif
        if (cb + 2 < n_cb) {
            raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + wn + r0_ld), cols, cb + 2, c8_ld);
            raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + wn + r0_ld + 4), cols, cb + 2, c8_ld);
        }

        if (cb < n_cb) {
            const int ar = lane & 15;
            const int br = wn + (lane & 7);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (small_m) {
                const int ar8 = lane & 7;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + ((lane >> 3) & 1);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a2, b0, b1;
                    ldmatrix_x2_b16(a0, a2, &sA[kw][ar8][(ac8 ^ ar8) * 4]);
                    ldmatrix_x2_b16(b0, b1, &sB[kw][br][(bc8 ^ (br & 7)) * 4]);
                    q4_mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                }
            } else {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ac8 = kk * 2 + (lane >> 4);
                    const int bc8 = kk * 2 + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3, b0, b1;
                    q4_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[kw][ar][(ac8 ^ (ar & 7)) * 4]);
                    ldmatrix_x2_b16(b0, b1, &sB[kw][br][(bc8 ^ (br & 7)) * 4]);
                    q4_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            if (kw == 1) {
                s_d[nw][lane][0] = d0;
                s_d[nw][lane][1] = d1;
                s_d[nw][lane][2] = d2;
                s_d[nw][lane][3] = d3;
            } else {
                const int c0 = wn + tid4 * 2;
                const float sx0 = s_xsc[0][gid], sx1 = s_xsc[0][gid + 8];
                const float sw0 = s_wsc[0][c0], sw1 = s_wsc[0][c0 + 1];
                acc0 = fmaf(static_cast<float>(d0), sw0 * sx0, acc0);
                acc1 = fmaf(static_cast<float>(d1), sw1 * sx0, acc1);
                acc2 = fmaf(static_cast<float>(d2), sw0 * sx1, acc2);
                acc3 = fmaf(static_cast<float>(d3), sw1 * sx1, acc3);
            }
        }
        __syncthreads();

        if (kw == 0 && cb_base + 1 < n_cb) {
            const int c0 = wn + tid4 * 2;
            const float sx0 = s_xsc[1][gid], sx1 = s_xsc[1][gid + 8];
            const float sw0 = s_wsc[1][c0], sw1 = s_wsc[1][c0 + 1];
            acc0 = fmaf(static_cast<float>(s_d[nw][lane][0]), sw0 * sx0, acc0);
            acc1 = fmaf(static_cast<float>(s_d[nw][lane][1]), sw1 * sx0, acc1);
            acc2 = fmaf(static_cast<float>(s_d[nw][lane][2]), sw0 * sx1, acc2);
            acc3 = fmaf(static_cast<float>(s_d[nw][lane][3]), sw1 * sx1, acc3);
        }
        if (cb_base + 2 < n_cb) {
            __syncthreads();
        }
    }

    q4_pdl_trigger();
    if (kw == 0) {
        const int r0 = bm + gid;
        const int r1 = r0 + 8;
        const int col = bn + wn + tid4 * 2;
        if (r0 < B) {
            *reinterpret_cast<float2*>(y + static_cast<size_t>(r0) * rows + col) = make_float2(acc0, acc1);
        }
        if (r1 < B) {
            *reinterpret_cast<float2*>(y + static_cast<size_t>(r1) * rows + col) = make_float2(acc2, acc3);
        }
    }
}

// BQ5d. Double-Buffered `sA[2][8][32]` (`<= 64 KiB` Carveout!) `B <= 8` Blackwell INT8 TC Multi-4 GEMM (`#524`, Lean v3.2.0 SOL-map).
// Replaces legacy `25,088 B x 3 = 78.3 KiB > 64 KiB` carveout cliff (`L1 = 28 KiB`) with `2`-stage double-buffered `sA`:
// - `WARPS = 8` (`BN = 64`, `10,752 B` SMEM x `3 CTAs/SM` = `35.3 KiB <= 64 KiB` -> `64 KiB` L1 intact, `+6.09%` on RTX PRO 5000)
// - `WARPS = 4` (`BN = 32`, `6,656 B` SMEM x `4 CTAs/SM` = `30.7 KiB <= 32 KiB` -> `96 KiB` L1 intact, `+13.73%` on RTX PRO 4500)
// Preserves exact `cb = 0..15` `0-ULP` FMA order and Blackwell PDL weight prefetch overlap (`STACK: 0`).
template<int WARPS>
__device__ __forceinline__ void q4_vf_bq_gemm_multi4_tc_b8_db_body(
    const void* __restrict__ wm0, const void* __restrict__ wa0, const uint16_t* __restrict__ ws0, float* __restrict__ y0, int rows0,
    const void* __restrict__ wm1, const void* __restrict__ wa1, const uint16_t* __restrict__ ws1, float* __restrict__ y1, int rows1,
    const void* __restrict__ wm2, const void* __restrict__ wa2, const uint16_t* __restrict__ ws2, float* __restrict__ y2, int rows2,
    const void* __restrict__ wm3, const void* __restrict__ wa3, const uint16_t* __restrict__ ws3, float* __restrict__ y3, int rows3,
    const int32_t* __restrict__ xq_pre,
    const float* __restrict__ xsc_pre,
    int cols,
    int B,
    int fmt) {
    using namespace q4_bq;
    if (B <= 0) { q4_pdl_trigger(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r0_ld = lane >> 3;
    const int c8_ld = lane & 7;
    const int ar8 = lane & 7;
    const int br = lane & 7;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(xq_pre);

    __shared__ uint32_t sA_buf[2][8][32];    //  2,048 B (double-buffered `cb` stage!)
    __shared__ uint32_t sB[WARPS][8][32];    //  8,192 B (`BN=64`) or 4,096 B (`BN=32`)
    __shared__ float s_xsc_all[16][8];       //    512 B (total `10,752 B` or `6,656 B`)

    const int vr = static_cast<int>(blockIdx.x) * (WARPS * 8) + warp * 8;
    const int e0 = rows0;
    const int e1 = e0 + rows1;
    const int e2 = e1 + rows2;
    const int e3 = e2 + rows3;
    const void* w_main = wm0;
    const void* w_aux = wa0;
    const uint16_t* w_sc_f16 = ws0;
    float* y = y0;
    int rows = rows0;
    int bn = vr;
    if (vr >= e2) {
        w_main = wm3; w_aux = wa3; w_sc_f16 = ws3; y = y3; rows = rows3; bn = vr - e2;
    } else if (vr >= e1) {
        w_main = wm2; w_aux = wa2; w_sc_f16 = ws2; y = y2; rows = rows2; bn = vr - e1;
    } else if (vr >= e0) {
        w_main = wm1; w_aux = wa1; w_sc_f16 = ws1; y = y1; rows = rows1; bn = vr - e0;
    }
    const int c0 = tid4 * 2;
    uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t raw_sc0 = 0u, raw_sc1 = 0u;
    if (vr < e3) {
        raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld), cols, 0, c8_ld);
        raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld + 4), cols, 0, c8_ld);
        raw_sc0 = w_sc_f16[static_cast<size_t>(bn + c0) * 16u];
        raw_sc1 = w_sc_f16[static_cast<size_t>(bn + c0 + 1) * 16u];
    }
    q4_pdl_wait();

    if (tid < 64) {
        const int ar_ld = tid >> 3;
        const int ac8_ld = tid & 7;
        const int gm = (ar_ld < B) ? ar_ld : (B - 1);
        *reinterpret_cast<uint4*>(&sA_buf[0][ar_ld][(ac8_ld ^ ar_ld) * 4]) =
            __ldg(reinterpret_cast<const uint4*>(xq_u32 + static_cast<size_t>(gm) * 512u) + ac8_ld);
    }
    if (tid < 128) {
        const int cb = tid >> 3;
        const int u = tid & 7;
        s_xsc_all[cb][u] = (u < B) ? __ldg(xsc_pre + static_cast<size_t>(u) * 16u + cb) : 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int cb = 0; cb < 16; ++cb) {
        if (cb + 1 < 16 && tid < 64) {
            const int ar_ld = tid >> 3;
            const int ac8_ld = tid & 7;
            const int gm = (ar_ld < B) ? ar_ld : (B - 1);
            *reinterpret_cast<uint4*>(&sA_buf[(cb + 1) & 1][ar_ld][(ac8_ld ^ ar_ld) * 4]) =
                __ldg(reinterpret_cast<const uint4*>(xq_u32 + static_cast<size_t>(gm) * 512u + (cb + 1) * 32u) + ac8_ld);
        }
        if (vr < e3) {
            const uint4 bv0 = unpack_w16_tc(fmt, raw0);
            const uint4 bv1 = unpack_w16_tc(fmt, raw1);
            *reinterpret_cast<uint4*>(&sB[warp][r0_ld][(c8_ld ^ r0_ld) * 4]) = bv0;
            *reinterpret_cast<uint4*>(&sB[warp][r0_ld + 4][(c8_ld ^ (r0_ld + 4)) * 4]) = bv1;
            const float sw0 = f16_to_f32(raw_sc0);
            const float sw1 = f16_to_f32(raw_sc1);
            __syncwarp();
            if (cb + 1 < 16) {
                raw0 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld), cols, cb + 1, c8_ld);
                raw1 = prefetch_w16_tc(fmt, w_main, w_aux, static_cast<size_t>(bn + r0_ld + 4), cols, cb + 1, c8_ld);
                raw_sc0 = w_sc_f16[static_cast<size_t>(bn + c0) * 16u + (cb + 1)];
                raw_sc1 = w_sc_f16[static_cast<size_t>(bn + c0 + 1) * 16u + (cb + 1)];
            }
            const int sa_slot = cb & 1;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ac8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t a0, a2, b0, b1;
                ldmatrix_x2_b16(a0, a2, &sA_buf[sa_slot][ar8][(ac8 ^ ar8) * 4]);
                ldmatrix_x2_b16(b0, b1, &sB[warp][br][(ac8 ^ br) * 4]);
                q4_mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
            const float sx0 = s_xsc_all[cb][gid];
            acc0 = fmaf(static_cast<float>(d0), sw0 * sx0, acc0);
            acc1 = fmaf(static_cast<float>(d1), sw1 * sx0, acc1);
            __syncwarp();
        }
        __syncthreads();
    }

    q4_pdl_trigger();
    if (vr < e3 && gid < B) {
        *reinterpret_cast<float2*>(y + static_cast<size_t>(gid) * rows + bn + c0) = make_float2(acc0, acc1);
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) q4_vf_bq_gemm_multi4_tc_b8(
    const void* __restrict__ wm0, const void* __restrict__ wa0, const uint16_t* __restrict__ ws0, float* __restrict__ y0, int rows0,
    const void* __restrict__ wm1, const void* __restrict__ wa1, const uint16_t* __restrict__ ws1, float* __restrict__ y1, int rows1,
    const void* __restrict__ wm2, const void* __restrict__ wa2, const uint16_t* __restrict__ ws2, float* __restrict__ y2, int rows2,
    const void* __restrict__ wm3, const void* __restrict__ wa3, const uint16_t* __restrict__ ws3, float* __restrict__ y3, int rows3,
    const float* x_f32_unused,
    const int32_t* xq_pre,
    const float* xsc_pre,
    int cols,
    int B,
    int fmt) {
    (void)x_f32_unused;
    q4_vf_bq_gemm_multi4_tc_b8_db_body<8>(
        wm0, wa0, ws0, y0, rows0, wm1, wa1, ws1, y1, rows1,
        wm2, wa2, ws2, y2, rows2, wm3, wa3, ws3, y3, rows3,
        xq_pre, xsc_pre, cols, B, fmt);
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_bq_gemm_multi4_tc_bn32_b8(
    const void* __restrict__ wm0, const void* __restrict__ wa0, const uint16_t* __restrict__ ws0, float* __restrict__ y0, int rows0,
    const void* __restrict__ wm1, const void* __restrict__ wa1, const uint16_t* __restrict__ ws1, float* __restrict__ y1, int rows1,
    const void* __restrict__ wm2, const void* __restrict__ wa2, const uint16_t* __restrict__ ws2, float* __restrict__ y2, int rows2,
    const void* __restrict__ wm3, const void* __restrict__ wa3, const uint16_t* __restrict__ ws3, float* __restrict__ y3, int rows3,
    const float* x_f32_unused,
    const int32_t* xq_pre,
    const float* xsc_pre,
    int cols,
    int B,
    int fmt) {
    (void)x_f32_unused;
    q4_vf_bq_gemm_multi4_tc_b8_db_body<4>(
        wm0, wa0, ws0, y0, rows0, wm1, wa1, ws1, y1, rows1,
        wm2, wa2, ws2, y2, rows2, wm3, wa3, ws3, y3, rows3,
        xq_pre, xsc_pre, cols, B, fmt);
}

// BQ6. Single-Wave (`Grid = 512 <= 660` CTAs/wave!) Fused Hyper-Connection `mix_up [8192, 256]` + `sigmoid` + 4-Stream `hc_mix4`.
// - `cnt == 1 && fmt == kFmtFp8`: Zero-SMEM, zero-barrier fast path!
// - `cnt > 1`: Coalesced SMEM `hc_low` + `hc_normed` staging (`8.56 KiB` SMEM -> `6 CTAs/SM` inside `64 KiB` carveout!).
// Grid: `(512, ceil(B / 8))` (`4` channels `d` per CTA), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 6) q4_bq_hc_up_mix4_b8(
    const void* __restrict__ wu_main,
    const void* __restrict__ wu_aux,
    const uint16_t* __restrict__ wu_sc_f16, // [8192, 2]
    const float* __restrict__ hc_low,       // [B, 256]
    const float* __restrict__ hc_normed,    // [B, 8192]
    float* __restrict__ out_x,              // [B, 2048]
    int B,
    int fmt) {
    using namespace q4_bq;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int d_base = static_cast<int>(blockIdx.x) * 4;
    const int d = d_base + warp;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (cnt <= 0) return;

    if (fmt == kFmtFp8 && cnt == 1) {
        if (d >= kQ4D) return;
        const float4* xl = reinterpret_cast<const float4*>(hc_low + static_cast<size_t>(b0) * 256u) + lane * 2;
        const float4 x0 = xl[0], x1 = xl[1];
        float o0 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t r = static_cast<size_t>(s * kQ4D + d);
            const uint2 w8 = q4_ld_stream_u2(reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(wu_main) + r * 256u) + lane);
            const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(wu_sc_f16 + r * 2u);
            const float sw0 = f16_to_f32(sc_pair & 0xFFFFu);
            const float sw1 = f16_to_f32(sc_pair >> 16);
            float a0, a1, a2, a3, b0f, b1f, b2f, b3f;
            fp8x4_e4m3_to_f32x4(w8.x, a0, a1, a2, a3);
            fp8x4_e4m3_to_f32x4(w8.y, b0f, b1f, b2f, b3f);
            const float part = fmaf(b3f, x1.w, fmaf(b2f, x1.z, fmaf(b1f, x1.y, fmaf(b0f, x1.x,
                               fmaf(a3, x0.w, fmaf(a2, x0.z, fmaf(a1, x0.y, a0 * x0.x)))))));
            const float sb = subtile16_sum_f32(part);
            const float s0 = __shfl_sync(0xffffffffu, sb, 0);
            const float s1 = __shfl_sync(0xffffffffu, sb, 16);
            if (lane == 0) {
                const float acc = fmaf(s1, sw1, fmaf(s0, sw0, 0.0f));
                const float hn_v = hc_normed[static_cast<size_t>(b0) * kQ4HcD + r];
                o0 = fmaf(sigmoid_f32(acc), hn_v, o0);
            }
        }
        if (lane == 0) out_x[static_cast<size_t>(b0) * kQ4D + d] = o0 * 0.25f;
        return;
    }

    __shared__ float4 s_xl_buf[8][64];     // `8,192 B` (aliased with `int32_t sx_q[8][64]` when `fmt != kFmtFp8`)
    __shared__ float s_hn[8][4][4];        //   `512 B`
    __shared__ float sx_sc[8][2];          //    `64 B` (`8,768 B = 8.56 KiB` -> `6 CTAs/SM` inside `64 KiB` carveout!)
    int32_t (*sx_q)[64] = reinterpret_cast<int32_t (*)[64]>(s_xl_buf);

    {
        const int u_ld = tid >> 4;        // 0..7
        const int s_ld = (tid >> 2) & 3;  // 0..3
        const int w_ld = tid & 3;         // 0..3
        float hv = 0.0f;
        if (u_ld < cnt && d_base + w_ld < kQ4D) {
            hv = hc_normed[static_cast<size_t>(b0 + u_ld) * kQ4HcD + static_cast<size_t>(s_ld * kQ4D + d_base + w_ld)];
        }
        s_hn[u_ld][s_ld][w_ld] = hv;
    }

    if (fmt == kFmtFp8) {
        for (int idx = tid; idx < cnt * 64; idx += 128) {
            const int u = idx >> 6;
            const int c4 = idx & 63;
            s_xl_buf[u][c4] = reinterpret_cast<const float4*>(hc_low + static_cast<size_t>(b0 + u) * 256u)[c4];
        }
        __syncthreads();
        if (d < kQ4D) {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t r = static_cast<size_t>(s * kQ4D + d);
                const uint2 w8 = q4_ld_stream_u2(reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(wu_main) + r * 256u) + lane);
                const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(wu_sc_f16 + r * 2u);
                const float sw0 = f16_to_f32(sc_pair & 0xFFFFu);
                const float sw1 = f16_to_f32(sc_pair >> 16);
                float a0, a1, a2, a3, b0f, b1f, b2f, b3f;
                fp8x4_e4m3_to_f32x4(w8.x, a0, a1, a2, a3);
                fp8x4_e4m3_to_f32x4(w8.y, b0f, b1f, b2f, b3f);
                auto step_u = [&](int u, float& out_u) {
                    if (u < cnt) {
                        const float4 x0 = s_xl_buf[u][lane * 2 + 0];
                        const float4 x1 = s_xl_buf[u][lane * 2 + 1];
                        const float part = fmaf(b3f, x1.w, fmaf(b2f, x1.z, fmaf(b1f, x1.y, fmaf(b0f, x1.x,
                                           fmaf(a3, x0.w, fmaf(a2, x0.z, fmaf(a1, x0.y, a0 * x0.x)))))));
                        const float sb = subtile16_sum_f32(part);
                        const float s0 = __shfl_sync(0xffffffffu, sb, 0);
                        const float s1 = __shfl_sync(0xffffffffu, sb, 16);
                        if (lane == 0) {
                            const float acc = fmaf(s1, sw1, fmaf(s0, sw0, 0.0f));
                            out_u = fmaf(sigmoid_f32(acc), s_hn[u][s][warp], out_u);
                        }
                    }
                };
                step_u(0, o0); step_u(1, o1); step_u(2, o2); step_u(3, o3);
                step_u(4, o4); step_u(5, o5); step_u(6, o6); step_u(7, o7);
            }
            if (lane == 0) {
                s_hn[0][0][warp] = o0 * 0.25f; s_hn[1][0][warp] = o1 * 0.25f;
                s_hn[2][0][warp] = o2 * 0.25f; s_hn[3][0][warp] = o3 * 0.25f;
                s_hn[4][0][warp] = o4 * 0.25f; s_hn[5][0][warp] = o5 * 0.25f;
                s_hn[6][0][warp] = o6 * 0.25f; s_hn[7][0][warp] = o7 * 0.25f;
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int u_st = tid >> 2;
            const int w_st = tid & 3;
            if (u_st < cnt && d_base + w_st < kQ4D) {
                out_x[static_cast<size_t>(b0 + u_st) * kQ4D + d_base + w_st] = s_hn[u_st][0][w_st];
            }
        }
        return;
    }

    for (int u = warp; u < cnt; u += 4) {
        const float* low_u = hc_low + static_cast<size_t>(b0 + u) * 256u;
        quant_x128_warp_i8(low_u, 0, lane, sx_q[u], sx_sc[u]);
        quant_x128_warp_i8(low_u, 1, lane, sx_q[u], sx_sc[u]);
    }
    __syncthreads();

    if (d < kQ4D) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t r = static_cast<size_t>(s * kQ4D + d);
            const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(wu_sc_f16 + r * 2u);
            const float sw0 = f16_to_f32(sc_pair & 0xFFFFu);
            const float sw1 = f16_to_f32(sc_pair >> 16);
            const int32_t w0 = static_cast<int32_t>(load_w4_i8(fmt, wu_main, wu_aux, r, 256, 0, lane));
            const int32_t w1 = static_cast<int32_t>(load_w4_i8(fmt, wu_main, wu_aux, r, 256, 1, lane));
            auto step_u = [&](int u, float& out_u) {
                if (u < cnt) {
                    const int32_t d0 = warp_sum_i32(__dp4a(w0, sx_q[u][lane], 0));
                    const int32_t d1 = warp_sum_i32(__dp4a(w1, sx_q[u][32 + lane], 0));
                    if (lane == 0) {
                        const float acc = fmaf(static_cast<float>(d1), sw1 * sx_sc[u][1],
                                               fmaf(static_cast<float>(d0), sw0 * sx_sc[u][0], 0.0f));
                        out_u = fmaf(sigmoid_f32(acc), s_hn[u][s][warp], out_u);
                    }
                }
            };
            step_u(0, o0); step_u(1, o1); step_u(2, o2); step_u(3, o3);
            step_u(4, o4); step_u(5, o5); step_u(6, o6); step_u(7, o7);
        }
        if (lane == 0) {
            s_hn[0][0][warp] = o0 * 0.25f; s_hn[1][0][warp] = o1 * 0.25f;
            s_hn[2][0][warp] = o2 * 0.25f; s_hn[3][0][warp] = o3 * 0.25f;
            s_hn[4][0][warp] = o4 * 0.25f; s_hn[5][0][warp] = o5 * 0.25f;
            s_hn[6][0][warp] = o6 * 0.25f; s_hn[7][0][warp] = o7 * 0.25f;
        }
    }
    __syncthreads();
    if (tid < 32) {
        const int u_st = tid >> 2;
        const int w_st = tid & 3;
        if (u_st < cnt && d_base + w_st < kQ4D) {
            out_x[static_cast<size_t>(b0 + u_st) * kQ4D + d_base + w_st] = s_hn[u_st][0][w_st];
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

    q4_pdl_trigger();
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
    const uint32_t* x_q_u32,
    const float* x_sc,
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

    auto stage_load_a = [&](int stg, int st) {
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
    };

    auto stage_load_b = [&](int stg, int st) {
        const int cb_s = st >> 1;
        const int half_s = st & 1;
        if (fmt == kFmtQ8 || fmt == kFmtFp8) {
            const int r = tid >> 2;
            const int c4 = tid & 3;
            q4_cp_async_16B(
                &sB[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                static_cast<const uint8_t*>(w_main) + static_cast<size_t>(bn + r) * K + cb_s * 128 + half_s * 64 + c4 * 16);
        } else {
            if (tid < 128) {
                const int r = tid >> 1;
                const int h16 = tid & 1;
                q4_cp_async_16B(
                    &sB[stg][r][h16 * 4],
                    static_cast<const uint8_t*>(w_main) + static_cast<size_t>(bn + r) * static_cast<size_t>(K >> 1) + cb_s * 64 + half_s * 32 + h16 * 16);
            } else if (fmt == kFmtQ6 && tid < 192) {
                const int r = tid - 128;
                q4_cp_async_16B(
                    &sB[stg][r][8],
                    static_cast<const uint8_t*>(w_aux) + static_cast<size_t>(bn + r) * static_cast<size_t>(K >> 2) + cb_s * 32 + half_s * 16);
            }
        }
    };

    stage_load_b(0, 0);
    q4_pdl_wait();
    stage_load_a(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        const int cb = st >> 1;
        const int half = st & 1;
        if (st + 1 < n_stages) {
            const int nxt = (st + 1) & 1;
            stage_load_a(nxt, st + 1);
            stage_load_b(nxt, st + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::: "memory");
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

        if (fmt != kFmtQ8 && fmt != kFmtFp8) {
            const int r_u = tid >> 2;
            const int c4_u = tid & 3;
            const uint32_t hi0 = sB[cur][r_u][c4_u * 2 + 0];
            const uint32_t hi1 = sB[cur][r_u][c4_u * 2 + 1];
            const uint32_t lo = (fmt == kFmtQ6) ? sB[cur][r_u][8 + c4_u] : 0u;
            __syncwarp();
            const uint4 bv = unpack_w16_tc(fmt, make_uint4(hi0, hi1, lo, 0u));
            *reinterpret_cast<uint4*>(&sB[cur][r_u][(c4_u ^ ((r_u >> 1) & 3)) * 4]) = bv;
            __syncthreads();
        }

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

    q4_pdl_trigger();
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
    int fmt_flags) {
    using namespace q4_bq;
    const bool hn_is_bf16 = (fmt_flags & 0x100) != 0;
    const int fmt = fmt_flags & 0xFF;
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
                    float2 h0;
                    if (hn_is_bf16) {
                        const uint32_t u = *reinterpret_cast<const uint32_t*>(
                            reinterpret_cast<const uint16_t*>(hc_normed) + static_cast<size_t>(r0) * kQ4HcD + s * kQ4D + c0);
                        h0 = make_float2(bf16_to_f32(u & 0xFFFFu), bf16_to_f32(u >> 16));
                    } else {
                        h0 = *reinterpret_cast<const float2*>(
                            hc_normed + static_cast<size_t>(r0) * kQ4HcD + s * kQ4D + c0);
                    }
                    out_sum[im][in][0] = fmaf(sigmoid_f32(acc[im][in][0]), h0.x, out_sum[im][in][0]);
                    out_sum[im][in][1] = fmaf(sigmoid_f32(acc[im][in][1]), h0.y, out_sum[im][in][1]);
                }
                if (r1 < M) {
                    float2 h1;
                    if (hn_is_bf16) {
                        const uint32_t u = *reinterpret_cast<const uint32_t*>(
                            reinterpret_cast<const uint16_t*>(hc_normed) + static_cast<size_t>(r1) * kQ4HcD + s * kQ4D + c0);
                        h1 = make_float2(bf16_to_f32(u & 0xFFFFu), bf16_to_f32(u >> 16));
                    } else {
                        h1 = *reinterpret_cast<const float2*>(
                            hc_normed + static_cast<size_t>(r1) * kQ4HcD + s * kQ4D + c0);
                    }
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

// Shared expert Down for eight 512-wide rows. A fixed grid lets the routed
// expert kernels run concurrently. Each warp reuses a weight tile across rows.
extern "C" __global__ void __launch_bounds__(256, 4) q4_reuse_shared(
    const void* __restrict__ w_main,
    const void* __restrict__ w_aux,
    const uint16_t* __restrict__ w_sc_f16,
    const float* x_f32,
    const int32_t* xq_pre,
    const float* xsc_pre,
    float* __restrict__ y,
    int rows,
    int cols,
    int B,
    int fmt,
    int post_op) {

    using namespace q4_bq;
    __shared__ int32_t q[1024];
    __shared__ float sc[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    q4_pdl_wait();
    for (int j = warp; j < 32; j += nwarps)
        quant_x128_warp_i8(x_f32 + (j >> 2) * 512, j & 3, lane, q + (j >> 2) * 128, sc + (j >> 2) * 4);
    __syncthreads();
    for (int r = blockIdx.x * nwarps + warp; r < 2048; r += gridDim.x * nwarps) {
        const uint4 w0 = load_w16_tc(fmt, w_main, w_aux, r, 512, lane >> 3, lane & 7);
        const float sw = (lane & 7) == 0 ? f16_to_f32(w_sc_f16[r * 4 + (lane >> 3)]) : 0.0f;
        float ws[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) ws[k] = __shfl_sync(0xffffffffu, sw, k * 8);
        float acc = 0;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            const int4 x16 = reinterpret_cast<const int4*>(q + 128 * u)[lane];
            const float d = static_cast<float>(subtile8_sum_i32(dp4a_x4(w0, x16)));
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const float a = __shfl_sync(0xffffffffu, d, k * 8);
                if (lane == u) acc = fmaf(a, ws[k] * sc[u * 4 + k], acc);
            }
        }
        if (lane < 8) y[lane * 2048 + r] = acc;
    }
    q4_pdl_trigger();
}

// Each 8x128 tile occupies 768 bytes plus eight FP16 row scales in the trailing plane.
// A lane needs 8 words of B fragments, in (kk, low/high half) order.
// hi4 and lo2 are packed in MMA order, still six bits per weight.
namespace q4_shared_q6 {
struct Raw {
    uint4 h;
    uint2 l;
    uint32_t scales;
};
__device__ __forceinline__ Raw fetch(const uint8_t *p, const uint32_t *scale, int tile, int lane) {
    const uint8_t *v = p + tile * 768;
    const uint4 *h = reinterpret_cast<const uint4 *>(v) + lane;
    const uint2 *l = reinterpret_cast<const uint2 *>(v + 512) + lane;
    Raw r;
    r.h = q4_ld_stream_u4(h);
    r.l = q4_ld_stream_u2(l);
    r.scales = __ldg(scale + tile * 4 + (lane & 3));
    return r;
}
template <bool Fused = false> __device__ __forceinline__ int2 dot(const Raw &r, const uint32_t *x) {
    auto read_x = [](const uint32_t *p) {
        if constexpr (Fused)
            return *p;
        else
            return __ldg(p);
    };
    const uint4 b0 = q4_bq::unpack_w16_tc(q4_bq::kFmtQ6, make_uint4(r.h.x, r.h.y, r.l.x, 0));
    const uint4 b1 = q4_bq::unpack_w16_tc(q4_bq::kFmtQ6, make_uint4(r.h.z, r.h.w, r.l.y, 0));
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    q4_mma_m16n8k32_s8(d0, d1, d2, d3, read_x(x), 0u, read_x(x + 4), 0u, b0.x, b0.y);
    q4_mma_m16n8k32_s8(d0, d1, d2, d3, read_x(x + 8), 0u, read_x(x + 12), 0u, b0.z, b0.w);
    q4_mma_m16n8k32_s8(d0, d1, d2, d3, read_x(x + 16), 0u, read_x(x + 20), 0u, b1.x, b1.y);
    q4_mma_m16n8k32_s8(d0, d1, d2, d3, read_x(x + 24), 0u, read_x(x + 28), 0u, b1.z, b1.w);
    return make_int2(d0, d1);
}
__device__ __forceinline__ float2 factors(uint32_t s, float x) {
    return make_float2(f16_to_f32(s & 65535u) * x, f16_to_f32(s >> 16) * x);
}
__device__ __forceinline__ float2 step(float2 acc, int2 s, float2 f) {
    return make_float2(fmaf(float(s.x), f.x, acc.x), fmaf(float(s.y), f.y, acc.y));
}
} // namespace q4_shared_q6

template <int WARPS, int D, bool Fused = false>
__device__ __forceinline__ void
q4_shared_q6_input_core(const void *wm0, float *y0, int rows0, const void *wm1, float *y1, int rows1,
                        const void *wm2, float *y2, int rows2, const void *wm3, float *y3, int rows3,
                        const int32_t *xq_pre, const float *xsc_pre, int B) {
    using namespace q4_shared_q6;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, sub = lane & 3;
    int bn = (blockIdx.x * WARPS + warp) * 8;
    const void *ptr = wm0;
    float *y = y0;
    int rows = rows0;
    if (bn >= rows0 + rows1 + rows2) {
        bn -= rows0 + rows1 + rows2;
        ptr = wm3;
        y = y3;
        rows = rows3;
    } else if (bn >= rows0 + rows1) {
        bn -= rows0 + rows1;
        ptr = wm2;
        y = y2;
        rows = rows2;
    } else if (bn >= rows0) {
        bn -= rows0;
        ptr = wm1;
        y = y1;
        rows = rows1;
    }
    const bool live = bn < rows;
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    const uint32_t *sc = live ? reinterpret_cast<const uint32_t *>(p + rows * 1536) : nullptr;
    const int t = bn * 2;
    Raw q[D];
    if (live) {
#pragma unroll
        for (int j = 0; j < D; ++j)
            q[j] = fetch(p, sc, t + j, lane);
    }
    q4_pdl_wait();
    // Only the solo kernel materializes one activation in shared memory.
    if constexpr (Fused) {
        __shared__ int4 qx[128];
        __shared__ float sx[16];
        for (int i = warp; i < 16; i += WARPS)
            q4_bq::quant_x128_warp_i8(reinterpret_cast<const float *>(xq_pre), i, lane,
                                      reinterpret_cast<int32_t *>(qx), sx);
        __syncthreads();
        xq_pre = reinterpret_cast<const int32_t *>(qx);
        xsc_pre = sx;
    }
    float2 sum = make_float2(0.f, 0.f);
    if (live) {
        int gm = gid < B ? gid : B - 1;
        const uint32_t *x = reinterpret_cast<const uint32_t *>(xq_pre) + gm * 512 + sub;
#pragma unroll 1
        for (int cb = 0; cb < 16; cb++) {
            Raw r = q[0];
#pragma unroll
            for (int j = 1; j < D; j++)
                q[j - 1] = q[j];
            if (cb + D < 16)
                q[D - 1] = fetch(p, sc, t + cb + D, lane);
            float2 f = factors(r.scales, Fused ? xsc_pre[cb] : __ldg(xsc_pre + gm * 16 + cb));
            sum = step(sum, dot<Fused>(r, x + cb * 32), f);
        }
    }
    q4_pdl_trigger();
    if (live && gid < B)
        *reinterpret_cast<float2 *>(y + gid * rows + bn + sub * 2) = sum;
}

template <int NW>
__device__ __forceinline__ void q4_shared_q6_output_core(const void *wm, const int32_t *xq, const float *xs,
                                                         float *y, int B, int op,
                                                         int2 parts[2][NW - 1][32],
                                                         float2 fac[2][NW - 1][32]) {
    using namespace q4_shared_q6;
    using namespace q4_bq;
    const int lane = threadIdx.x & 31, kw = threadIdx.x >> 5;
    const int gid = lane >> 2, sub = lane & 3, gm = gid < B ? gid : B - 1;
    const uint8_t *p = static_cast<const uint8_t *>(wm);
    const uint32_t *scales = reinterpret_cast<const uint32_t *>(p + 2048 * 3072);
    const int t = blockIdx.x * 32;
    Raw cur = fetch(p, scales, t + kw, lane);
    q4_pdl_wait();
    const uint32_t *x = reinterpret_cast<const uint32_t *>(xq) + gm * 1024 + sub;
    float2 sum = make_float2(0.f, 0.f);
    // Ping-pong so warp 0 reduces K blocks in their original order.
#pragma unroll 1
    for (int j = 0; j < 32 / NW; j++) {
        const int cb = j * NW + kw, st = j & 1;
        Raw r = cur;
        if (cb + NW < 32)
            cur = fetch(p, scales, t + cb + NW, lane);
        float2 f = factors(r.scales, __ldg(xs + gm * 32 + cb));
        int2 v = dot(r, x + cb * 32);
        if (kw > 0) {
            parts[st][kw - 1][lane] = v;
            fac[st][kw - 1][lane] = f;
        } else
            sum = step(sum, v, f);
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int k = 0; k < NW - 1; k++)
                sum = step(sum, parts[st][k][lane], fac[st][k][lane]);
        }
    }
    q4_pdl_trigger();
    if (kw == 0 && gid < B)
        *reinterpret_cast<float2 *>(y + gid * 2048 + blockIdx.x * 8 + sub * 2) =
            make_float2(apply_post_op(sum.x, op), apply_post_op(sum.y, op));
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_share_input(
    const void *__restrict__ wm0, const void *__restrict__ wa0, const uint16_t *__restrict__ ws0,
    float *__restrict__ y0, int rows0, const void *__restrict__ wm1, const void *__restrict__ wa1,
    const uint16_t *__restrict__ ws1, float *__restrict__ y1, int rows1, const void *__restrict__ wm2,
    const void *__restrict__ wa2, const uint16_t *__restrict__ ws2, float *__restrict__ y2, int rows2,
    const void *__restrict__ wm3, const void *__restrict__ wa3, const uint16_t *__restrict__ ws3,
    float *__restrict__ y3, int rows3, const float *x_f32_unused, const int32_t *xq_pre, const float *xsc_pre,
    int cols, int B, int fmt) {
    q4_shared_q6_input_core<4, 2>(wm0, y0, rows0, wm1, y1, rows1, wm2, y2, rows2, wm3, y3, rows3, xq_pre,
                                  xsc_pre, B);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    q4_share_output(const void *__restrict__ w_main, const void *__restrict__ w_aux,
                    const uint16_t *__restrict__ w_sc_f16, const float *x_f32_unused, const int32_t *xq_pre,
                    const float *xsc_pre, float *__restrict__ y, int rows, int cols, int B, int fmt,
                    int post_op) {
    // Declare scratch per entry point so PTX exposes the launch contract.
    __shared__ int2 parts[2][7][32];
    __shared__ float2 fac[2][7][32];
    q4_shared_q6_output_core<8>(w_main, xq_pre, xsc_pre, y, B, post_op, parts, fac);
}

extern "C" __global__ void __launch_bounds__(128, 4)
    q4_share_one(const void *__restrict__ w_main, const void *__restrict__ w_aux,
                 const uint16_t *__restrict__ w_sc_f16, const float *x_f32_unused, const int32_t *xq_pre,
                 const float *xsc_pre, float *__restrict__ y, int rows, int cols, int B, int fmt,
                 int post_op) {
    const int m = blockIdx.y * 8;
    q4_shared_q6_input_core<4, 2>(w_main, y + m * rows, rows, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                  nullptr, nullptr, 0, xq_pre + m * 512, xsc_pre + m * 16, min(B - m, 8));
}
extern "C" __global__ void __launch_bounds__(128, 4)
    q4_share_b1(const void *__restrict__ wm0, const void *__restrict__ wa0, const uint16_t *__restrict__ ws0,
                float *__restrict__ y0, int rows0, const void *__restrict__ wm1, const void *__restrict__ wa1,
                const uint16_t *__restrict__ ws1, float *__restrict__ y1, int rows1,
                const void *__restrict__ wm2, const void *__restrict__ wa2, const uint16_t *__restrict__ ws2,
                float *__restrict__ y2, int rows2, const void *__restrict__ wm3, const void *__restrict__ wa3,
                const uint16_t *__restrict__ ws3, float *__restrict__ y3, int rows3,
                const float *x_f32_unused, const int32_t *xq_pre, const float *xsc_pre, int cols, int B,
                int fmt) {
    q4_shared_q6_input_core<4, 2, true>(wm0, y0, rows0, wm1, y1, rows1, wm2, y2, rows2, wm3, y3, rows3,
                                        reinterpret_cast<const int32_t *>(x_f32_unused), nullptr, 1);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    q4_share_unpack(const void *h, const void *l, const uint16_t *sc, uint8_t *out, uint16_t *os, int rows,
                    int cols, int stride, int fmt) {
    q4_pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane & 3, r = lane >> 2;
    const int n = cols / 128, t = blockIdx.x * 8 + warp, row = (t / n) * 8 + r, cb = t % n;
    if (row >= rows)
        return;
    const auto w = q4_shared_q6::fetch((const uint8_t *)h, (const uint32_t *)sc, t, lane);
    uint4 u = q4_bq::unpack_w16_tc(q4_bq::kFmtQ6, make_uint4(w.h.x, w.h.y, w.l.x, 0));
    uint4 v = q4_bq::unpack_w16_tc(q4_bq::kFmtQ6, make_uint4(w.h.z, w.h.w, w.l.y, 0));
    __shared__ uint32_t sm[8][8][36];
    uint32_t *p = sm[warp][r] + sub;
    p[0] = u.x;
    p[4] = u.y;
    p[8] = u.z;
    p[12] = u.w;
    p[16] = v.x;
    p[20] = v.y;
    p[24] = v.z;
    p[28] = v.w;
    __syncwarp();
    if (os && sub == 0)
        os[row * stride + cb] = sc[t * 8 + r];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int rr = t / n * 8 + j;
        reinterpret_cast<uint32_t *>(out + rr * cols + cb * 128)[lane] = sm[warp][j][lane];
    }
}
extern "C" __global__ void __launch_bounds__(256, 2)
    q4_share_many(const void *__restrict__ w_main, const void *__restrict__ w_aux,
                  const uint16_t *__restrict__ w_sc_f16, const float *x_f32_unused, const int32_t *xq_pre,
                  const float *xsc_pre, float *__restrict__ y, int rows, int cols, int B, int fmt,
                  int post_op) {
    // Declare scratch per entry point so PTX exposes the launch contract.
    __shared__ int2 parts[2][7][32];
    __shared__ float2 fac[2][7][32];
    q4_shared_q6_output_core<8>(w_main, xq_pre + blockIdx.y * 8192, xsc_pre + blockIdx.y * 256,
                                y + blockIdx.y * 16384, min(8, B - int(blockIdx.y) * 8), post_op, parts, fac);
}
