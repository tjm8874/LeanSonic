#pragma once
// ============================================================================
// Phase 2 (v2.4.2): Batched Blackwell Tensor Core Prefill Suite (`B <= 256`)
// ============================================================================

namespace {

__device__ __forceinline__ uint32_t q4_pack_bf16x2(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    uint32_t a = __float_as_uint(lo) >> 16;
    uint32_t b = __float_as_uint(hi) >> 16;
    return (a & 0xFFFFu) | (b << 16);
#endif
}

__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t q4_pack_f16x2(float lo, float hi) {
    const uint32_t a = static_cast<uint32_t>(f32_to_f16(lo));
    const uint32_t b = static_cast<uint32_t>(f32_to_f16(hi));
    return a | (b << 16);
}

__device__ __forceinline__ void q4_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void q4_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// `q4_f32_to_e4m3_sw` and `q4_pack_e4m3x4` live in `01_helpers_and_decode.cuh` (shared with `q4_hc_norm4`).

// Full-rate Blackwell `sm_120a` / `sm_121a` `mxf8f6f4` FP8 Tensor Core MMA (`581 TOP/s` on PRO 5000,
// bypasses 0.5x plain-FP8 cap on GeForce `sm_120` via neutral `0x7Fu = 1.0f` UE8M0 scale!).
__device__ __forceinline__ void q4_mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const uint32_t* sa_r0, const uint32_t* sa_r1,
    const uint32_t* sb_c0, const uint32_t* sb_c1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    (void)sa_r0; (void)sa_r1; (void)sb_c0; (void)sb_c1;
    constexpr unsigned short z = leansonic::verified::kQ4ZeroU16_1544;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    (void)sa_r0; (void)sa_r1; (void)sb_c0; (void)sb_c1;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    auto dot32 = [](const uint32_t* pa, const uint32_t* pb) -> float {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wa = pa[w], wb = pb[w];
            s = fmaf(fp8_e4m3_to_f32(wa & 0xFFu), fp8_e4m3_to_f32(wb & 0xFFu), s);
            s = fmaf(fp8_e4m3_to_f32((wa >> 8) & 0xFFu), fp8_e4m3_to_f32((wb >> 8) & 0xFFu), s);
            s = fmaf(fp8_e4m3_to_f32((wa >> 16) & 0xFFu), fp8_e4m3_to_f32((wb >> 16) & 0xFFu), s);
            s = fmaf(fp8_e4m3_to_f32((wa >> 24) & 0xFFu), fp8_e4m3_to_f32((wb >> 24) & 0xFFu), s);
        }
        return s;
    };
    d0 += dot32(sa_r0, sb_c0);
    d1 += dot32(sa_r0, sb_c1);
    d2 += dot32(sa_r1, sb_c0);
    d3 += dot32(sa_r1, sb_c1);
#endif
}

__device__ __forceinline__ void q4_cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void q4_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(s_addr) : "memory");
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void q4_ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(s_addr) : "memory");
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

} // namespace

// P1. Batched Embed -> HC `[B, 4, 2048]` (`B & 0x40000000` => BF16 `hc_out`). Grid: `(8, B_rows)`, Block: `256`.
extern "C" __global__ void q4_pf_embed_hc4(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ tok_ids,
    float* __restrict__ hc_out,
    int B_flags) {
    const bool out_bf16 = (B_flags & 0x40000000) != 0;
    const int B = B_flags & 0x3FFFFFFF;
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (t >= B || d >= kQ4D) return;
    const int tok = tok_ids[t];
    const uint16_t raw = embed_bf16[static_cast<size_t>(tok) * kQ4D + d];
    const float v = bf16_to_f32(raw);
    if (out_bf16) {
        const uint16_t h = static_cast<uint16_t>(q4_pack_f16x2(v * 0.25f, 0.0f) & 0xFFFFu);
        uint16_t* dst = reinterpret_cast<uint16_t*>(hc_out) + static_cast<size_t>(t) * kQ4HcD;
        dst[0 * kQ4D + d] = h;
        dst[1 * kQ4D + d] = h;
        dst[2 * kQ4D + d] = h;
        dst[3 * kQ4D + d] = h;
    } else {
        float* dst = hc_out + static_cast<size_t>(t) * kQ4HcD;
        dst[0 * kQ4D + d] = v;
        dst[1 * kQ4D + d] = v;
        dst[2 * kQ4D + d] = v;
        dst[3 * kQ4D + d] = v;
    }
}

// P2. Batched Blackwell Tensor Core BF16 GEMM (v2.5.1 128-bit uint4/float4 Vectorized, 4 CTAs/SM):
// `Y[M, N] = X_f32[M, K] * W_bf16[N, K]^T`.
// Tile: `BM=64, BN=64, BK=32`, Block: `128` (4 warps: 2x2 warp grid, 32x32/warp).
// SMEM: 10.0 KiB -> 4 CTAs/SM high occupancy across all N (including N=256, 512).
// Grid: `(ceil(N/64), ceil(M/64))`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_bf16_gemm_tc(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    const float* __restrict__ x_f32,     // [M, K]
    float* __restrict__ y_f32,           // [M, N]
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0 or 32
    const int wn = (warp & 1) * 32;  // 0 or 32
    const int gid = lane >> 2;       // 0..7
    const int tid4 = lane & 3;       // 0..3

    __shared__ uint32_t sA[64][20];
    __shared__ uint32_t sB[64][20];

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load sA[64][16 u32]: 512 float4 loads -> 4 per thread (128-bit coalesced!)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128;
            const int r = idx >> 3;      // 0..63
            const int c4 = idx & 7;      // 0..7
            const int gm = bm + r;
            const int gk = k0 + c4 * 4;
            uint32_t a0 = 0u, a1 = 0u;
            if (gm < M && gk + 3 < K) {
                const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(gm) * K + gk)[0];
                a0 = q4_pack_bf16x2(xv.x, xv.y);
                a1 = q4_pack_bf16x2(xv.z, xv.w);
            }
            sA[r][c4 * 2 + 0] = a0;
            sA[r][c4 * 2 + 1] = a1;
        }
        // Load sB[64][16 u32]: 256 uint4 loads -> 2 per thread (128-bit coalesced!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128;
            const int r = idx >> 2;      // 0..63
            const int c4 = idx & 3;      // 0..3
            const int gn = bn + r;
            const int gk = k0 + c4 * 8;
            uint4 wv = {0u, 0u, 0u, 0u};
            if (gn < N && gk + 7 < K) {
                wv = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(gn) * K + gk)[0];
            }
            sB[r][c4 * 4 + 0] = wv.x;
            sB[r][c4 * 4 + 1] = wv.y;
            sB[r][c4 * 4 + 2] = wv.z;
            sB[r][c4 * 4 + 3] = wv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[rm + gid][ko + tid4];
                a_reg[im][1] = sA[rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[rn + gid][ko + tid4];
                const uint32_t b1 = sB[rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r0) * N + c0] = apply_post(acc[im][in][0]);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r0) * N + c0 + 1] = apply_post(acc[im][in][1]);
            }
            if (r1 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r1) * N + c0] = apply_post(acc[im][in][2]);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r1) * N + c0 + 1] = apply_post(acc[im][in][3]);
            }
        }
    }
}

// P2a-vec. Fast F32 <-> BF16x2 vector converter (`n_f4 > 0`: F32 -> BF16x2, `n_f4 < 0`: BF16x2 -> F32 for `-n_f4` float4s).
// Grid: `(ceil(|n_f4| / 256), 1)`, Block: `256` (1 float4 = 2 u32 per thread, `|n_f4| = total_floats / 4`).
extern "C" __global__ void q4_pf_f32_to_bf16_vec(
    const float* __restrict__ src_f32,
    uint32_t* __restrict__ dst_bf16x2,
    int n_f4) {
    q4_pdl_wait();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (n_f4 >= 0) {
        if (idx >= n_f4) return;
        const float4 v = reinterpret_cast<const float4*>(src_f32)[idx];
        uint2 out;
        out.x = q4_pack_bf16x2(v.x, v.y);
        out.y = q4_pack_bf16x2(v.z, v.w);
        reinterpret_cast<uint2*>(dst_bf16x2)[idx] = out;
    } else {
        const int n_rev = -n_f4;
        if (idx >= n_rev) return;
        const uint2 u = reinterpret_cast<const uint2*>(src_f32)[idx];
        reinterpret_cast<float4*>(dst_bf16x2)[idx] = make_float4(
            f16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)) * 4.0f,
            f16_to_f32(static_cast<uint16_t>(u.x >> 16)) * 4.0f,
            f16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)) * 4.0f,
            f16_to_f32(static_cast<uint16_t>(u.y >> 16)) * 4.0f);
    }
}

// P2-128. 2-CTAs/SM 2-Stage `cp.async.cg` + `ldmatrix.x4` XOR-Swizzled Blackwell Tensor Core BF16 GEMM (`BM=64, BN=128, BK=32`).
// SMEM: `24,576 B = 24.00 KiB` (0 bank conflicts, 0 padding!) -> `2 CTAs/SM` inside `64 KiB` carveout (`64 KiB` L1 intact!),
// nullable `y_f32` + optional fused `y_bf16` output (`STACK: 0`, `0-ULP` exact).
// Grid: `(N / 128, ceil(M / 64))`, Block: `128` (4 warps: 2 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_bf16_gemm_tc_128(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    const uint16_t* __restrict__ x_bf16, // [M, K]
    float* __restrict__ y_f32,           // [M, N] or nullptr
    uint16_t* __restrict__ y_bf16,       // [M, N] BF16 or nullptr
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 128;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;         // 0..127
    const int warp = tid >> 5;           // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;     // 0, 32
    const int wn = (warp & 1) * 64;      // 0, 64
    const int gid = lane >> 2;           // 0..7
    const int tid4 = lane & 3;           // 0..3

    __shared__ uint32_t sA[2][64][16];   //  8,192 B (XOR-swizzled: u4_col = c4 ^ ((r >> 1) & 3))
    __shared__ uint32_t sB[2][128][16];  // 16,384 B (Total = 24,576 B = 24.00 KiB -> 2 CTAs/SM!)

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int n_stages = K >> 5;
    auto stage_load = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255 (`64` rows x `4` 16B chunks)
            const int r = idx >> 2;        // 0..63
            const int c4 = idx & 3;        // 0..3 (8 bf16 = 16B)
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &sA[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                x_bf16 + static_cast<size_t>(gm) * K + k0 + c4 * 8);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511 (`128` rows x `4` 16B chunks)
            const int r = idx >> 2;        // 0..127
            const int c4 = idx & 3;
            const int gn = bn + r;
            q4_cp_async_16B(
                &sB[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                w_bf16 + static_cast<size_t>(gn) * K + k0 + c4 * 8);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    stage_load(0, 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        if (st + 1 < n_stages) {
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
            for (int in = 0; in < 8; in += 2) {
                const int rn = wn + in * 8;
                const int br = rn + ((lane >> 4) * 8) + (lane & 7);
                const int bc4 = c4_base + ((lane >> 3) & 1);
                uint32_t b0_0, b0_1, b1_0, b1_1;
                q4_ldmatrix_x4_b16(
                    b0_0, b0_1, b1_0, b1_1,
                    &sB[cur][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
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

    auto apply_post = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                const float v0 = apply_post(acc[im][in][0]);
                const float v1 = apply_post(acc[im][in][1]);
                if (y_f32) {
                    *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r0) * N + c0) = make_float2(v0, v1);
                }
                if (y_bf16) {
                    *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r0) * N + c0) = q4_pack_bf16x2(v0, v1);
                }
            }
            if (r1 < M) {
                const float v2 = apply_post(acc[im][in][2]);
                const float v3 = apply_post(acc[im][in][3]);
                if (y_f32) {
                    *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r1) * N + c0) = make_float2(v2, v3);
                }
                if (y_bf16) {
                    *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r1) * N + c0) = q4_pack_bf16x2(v2, v3);
                }
            }
        }
    }
}

// P2-128x128. 2-CTAs/SM 2-Stage `cp.async.cg` + `ldmatrix.x4` XOR-Swizzled Blackwell Tensor Core BF16 GEMM (`BM=128, BN=128, BK=32`).
// Halves `w_bf16` DRAM/L2 loads vs `BM=64`, doubles CTA arithmetic intensity (`64 FLOP/B`), `32.00 KiB` SMEM (`2 CTAs/SM`, `STACK: 0`).
// Grid: `(N / 128, ceil(M / 128))`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_bf16_gemm_tc_128x128(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    const uint16_t* __restrict__ x_bf16, // [M, K]
    float* __restrict__ y_f32,           // [M, N] or nullptr
    uint16_t* __restrict__ y_bf16,       // [M, N] BF16 or nullptr
    int M, int N, int K, int post_op) {
    q4_pdl_wait();
    // Issue #976: 2D M-grouped CTA swizzle eliminates L2 thrashing on 32 MiB L2 Blackwell SKUs
    // (`RTX 5060 Ti`: DRAM read 628 MiB -> ~34 MiB, +27.7% speedup, 0 extra SMEM/regs, 0-ULP).
    // `post_op` bits 0..7 = activation op (`0` linear, `1` silu(0.25x), `2` sigmoid);
    // bits 8..15 = CTA swizzle config (`0` = default `GROUP_M=4` when `gx>=8 && gy>=8`,
    // `1` = linear no-swizzle, `>=2` = explicit `GROUP_M`).
    const int act_op = post_op & 0xFF;
    const int swz_cfg = (post_op >> 8) & 0xFF;
    const int gx = static_cast<int>(gridDim.x);
    const int gy = static_cast<int>(gridDim.y);
    int tile_n = static_cast<int>(blockIdx.x);
    int tile_m = static_cast<int>(blockIdx.y);
    const int group_m = (swz_cfg == 1) ? 1 : ((swz_cfg >= 2) ? swz_cfg : ((gx >= 8 && gy >= 8) ? 4 : 1));
    if (group_m > 1) {
        const int linear = tile_m * gx + tile_n;
        const int group_ctas = group_m * gx;
        const int group_id = linear / group_ctas;
        const int first_m = group_id * group_m;
        const int rem_m = gy - first_m;
        const int cur_gm = (rem_m < group_m) ? rem_m : group_m;
        const int in_group = linear - group_id * group_ctas;
        tile_m = first_m + (in_group % cur_gm);
        tile_n = in_group / cur_gm;
    }
    const int bn = tile_n * 128;
    const int bm = tile_m * 128;
    const int tid = threadIdx.x;         // 0..255
    const int warp = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;     // 0, 32, 64, 96
    const int wn = (warp & 1) * 64;      // 0, 64
    const int gid = lane >> 2;           // 0..7
    const int tid4 = lane & 3;           // 0..3

    __shared__ union {
        struct {
            uint32_t sA[2][128][16];     // 16,384 B (XOR-swizzled)
            uint32_t sB[2][128][16];     // 16,384 B (Total = 32,768 B = 32.00 KiB -> 2 CTAs/SM!)
        } g;
        float s_ep[64][128];             // 32,768 B (coalesced 128-bit epilogue!)
    } u;

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int n_stages = K >> 5;
    auto stage_load = [&](int stg, int k0) __attribute__((always_inline)) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256; // 0..511 (`128` rows x `4` 16B chunks)
            const int r = idx >> 2;        // 0..127
            const int c4 = idx & 3;        // 0..3 (8 bf16 = 16B)
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &u.g.sA[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                x_bf16 + static_cast<size_t>(gm) * K + k0 + c4 * 8);
            const int gn = bn + r;
            q4_cp_async_16B(
                &u.g.sB[stg][r][(c4 ^ ((r >> 1) & 3)) * 4],
                w_bf16 + static_cast<size_t>(gn) * K + k0 + c4 * 8);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    // Issue #757 Lever 12: 1-sync/stage 2-stage pipeline (`-50%` barriers!), PDL overlap,
    // and coalesced `float4`/`uint4` SMEM epilogue (`100% 0-ULP`!).
    stage_load(0, 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();
        if (st + 1 < n_stages) {
            stage_load(cur ^ 1, (st + 1) * 32);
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
                    &u.g.sA[cur][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            }
            #pragma unroll
            for (int in = 0; in < 8; in += 2) {
                const int rn = wn + in * 8;
                const int br = rn + ((lane >> 4) * 8) + (lane & 7);
                const int bc4 = c4_base + ((lane >> 3) & 1);
                uint32_t b0_0, b0_1, b1_0, b1_1;
                q4_ldmatrix_x4_b16(
                    b0_0, b0_1, b1_0, b1_1,
                    &u.g.sB[cur][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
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
    }
    __syncthreads();
    q4_pdl_trigger();

    auto apply_post = [&](float v) __attribute__((always_inline)) -> float {
        if (act_op == 1) return silu_f32(v * 0.25f);
        if (act_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int pass64 = 0; pass64 < 2; ++pass64) {
        const int m_half = pass64 * 64;
        if (bm + m_half >= M) break;
        if ((warp >> 2) == pass64) {
            const int wm_loc = ((warp >> 1) & 1) * 32;
            if (act_op == 0) {
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int r0 = wm_loc + im * 16 + gid;
                    const int r1 = r0 + 8;
                    #pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        const int c_loc = wn + in * 8 + tid4 * 2;
                        u.s_ep[r0][c_loc + 0] = acc[im][in][0];
                        u.s_ep[r0][c_loc + 1] = acc[im][in][1];
                        u.s_ep[r1][c_loc + 0] = acc[im][in][2];
                        u.s_ep[r1][c_loc + 1] = acc[im][in][3];
                    }
                }
            } else {
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int r0 = wm_loc + im * 16 + gid;
                    const int r1 = r0 + 8;
                    #pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        const int c_loc = wn + in * 8 + tid4 * 2;
                        u.s_ep[r0][c_loc + 0] = apply_post(acc[im][in][0]);
                        u.s_ep[r0][c_loc + 1] = apply_post(acc[im][in][1]);
                        u.s_ep[r1][c_loc + 0] = apply_post(acc[im][in][2]);
                        u.s_ep[r1][c_loc + 1] = apply_post(acc[im][in][3]);
                    }
                }
            }
        }
        __syncthreads();
        if (y_f32) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int r_loc = s * 8 + warp;
                const int gm = bm + m_half + r_loc;
                if (gm < M) {
                    reinterpret_cast<float4*>(
                        y_f32 + static_cast<size_t>(gm) * static_cast<size_t>(N) + bn)[lane] =
                        reinterpret_cast<const float4*>(u.s_ep[r_loc])[lane];
                }
            }
        }
        if (y_bf16) {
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
                        y_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(N) + bn)[c8] =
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

// P2b-q. Per-row Block-128 INT8 Activation Quantizer (`[M, cols] -> x_q_i32 [M, cols/4], x_sc [M, cols/128]`).
// Grid: `(cols / 128, M)`, Block: `32` (1 warp per 128-float block; quantizes `x` ONCE instead of per `bn` tile!).
extern "C" __global__ void q4_pf_q8_quant_act(
    const float* __restrict__ x_f32,
    int32_t* __restrict__ x_q_i32,
    float* __restrict__ x_sc,
    int cols) {
    const int cb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_cb = cols >> 7;
    const float4 xv = reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(m) * cols + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_sc[static_cast<size_t>(m) * n_cb + cb] = sc;
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
    x_q_i32[static_cast<size_t>(m) * (cols >> 2) + cb * 32 + lane] =
        static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// P2b-128. 2-CTAs/SM 2-Stage `cp.async.cg` Batched Blackwell INT8 Tensor Core Q8 Dense GEMM
// (`m16n8k32.s32.s8.s8.s32`, `BM=64, BN=128, BK=64`, `30,976 B = 30.25 KiB <= 31 KiB` SMEM -> `2 CTAs/SM`, `64 KiB` L1 intact!).
// Reads pre-quantized `x_q_i32 [M, K/4]` + `x_sc [M, K/128]` (eliminating 128x redundant SIMT quantization!).
// Grid: `(N / 128, ceil(M / 64))`, Block: `128` (4 warps: 2 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_q8_gemm_tc_128(
    const int8_t* __restrict__ w_i8,      // [N, K]
    const float* __restrict__ row_sc,     // [N]
    const int32_t* __restrict__ x_q_i32,  // [M, K / 4]
    const float* __restrict__ x_sc,       // [M, K / 128]
    float* __restrict__ y_f32,            // [M, N]
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 128;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;          // 0..127
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;      // 0, 32
    const int wn = (warp & 1) * 64;       // 0, 64
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int n_cb = K >> 7;

    __shared__ uint32_t sA[2][64][20];    // 10,240 B (16 u32 = 64 s8 + 4 pad)
    __shared__ uint32_t sB[2][128][20];   // 20,480 B
    __shared__ float s_xsc[64];           //    256 B (Total = 30,976 B = 30.25 KiB -> 2 CTAs/SM!)

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int n_stages = K >> 6;          // K / 64
    auto stage_load = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255
            const int r = idx >> 2;        // 0..63
            const int c4 = idx & 3;        // 0..3 (16 B = 4 u32)
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &sA[stg][r][c4 * 4],
                reinterpret_cast<const uint8_t*>(x_q_i32) + static_cast<size_t>(gm) * K + k0 + c4 * 16);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511
            const int r = idx >> 2;        // 0..127
            const int c4 = idx & 3;
            const int gn = bn + r;
            q4_cp_async_16B(
                &sB[stg][r][c4 * 4],
                w_i8 + static_cast<size_t>(gn) * K + k0 + c4 * 16);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    stage_load(0, 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        if (st + 1 < n_stages) {
            stage_load((st + 1) & 1, (st + 1) * 64);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        if ((st & 1) == 0 && tid < 64) {
            const int gm = bm + tid;
            s_xsc[tid] = (gm < M) ? x_sc[static_cast<size_t>(gm) * n_cb + (st >> 1)] : 0.0f;
        }
        __syncthreads();

        int32_t d_sub[2][8][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 8; ++in)
                d_sub[im][in][0] = d_sub[im][in][1] = d_sub[im][in][2] = d_sub[im][in][3] = 0;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[cur][rm + gid][ko + tid4];
                a_reg[im][1] = sA[cur][rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[cur][rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[cur][rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[cur][rn + gid][ko + tid4];
                const uint32_t b1 = sB[cur][rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k32_s8(
                        d_sub[im][in][0], d_sub[im][in][1], d_sub[im][in][2], d_sub[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const float sx0 = s_xsc[wm + im * 16 + gid];
            const float sx1 = s_xsc[wm + im * 16 + gid + 8];
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                acc[im][in][0] = fmaf(static_cast<float>(d_sub[im][in][0]), sx0, acc[im][in][0]);
                acc[im][in][1] = fmaf(static_cast<float>(d_sub[im][in][1]), sx0, acc[im][in][1]);
                acc[im][in][2] = fmaf(static_cast<float>(d_sub[im][in][2]), sx1, acc[im][in][2]);
                acc[im][in][3] = fmaf(static_cast<float>(d_sub[im][in][3]), sx1, acc[im][in][3]);
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v, int col) -> float {
        v *= row_sc[col];
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r0) * N + c0) =
                    make_float2(apply_post(acc[im][in][0], c0), apply_post(acc[im][in][1], c0 + 1));
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r1) * N + c0) =
                    make_float2(apply_post(acc[im][in][2], c0), apply_post(acc[im][in][3], c0 + 1));
            }
        }
    }
}

// P2b. Batched Blackwell INT8 Tensor Core Q8 Dense GEMM (`m16n8k32.s32.s8.s8.s32`, `BM=64, BN=64, BK=128`).
// Quantizes activations per-row per-128-block in SMEM + raw `uint4` INT8 weight loads (`581 TOP/s` INT8 TC!).
// Grid: `(ceil(N/64), ceil(M/64))`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_q8_gemm_tc(
    const int8_t* __restrict__ w_i8,     // [N, K]
    const float* __restrict__ row_sc,    // [N]
    const float* __restrict__ x_f32,     // [M, K]
    float* __restrict__ y_f32,           // [M, N]
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];
    __shared__ uint32_t sB[64][36];
    __shared__ float s_xsc[64];

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 128) {
        // 4 warps quantize 64 rows x 128 floats (16 iterations of 4 rows) into sA[64][32] + s_xsc[64]
        for (int r = warp; r < 64; r += 4) {
            const int gm = bm + r;
            float4 xv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gm < M && k0 + lane * 4 + 3 < K) {
                xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(gm) * K + k0 + lane * 4)[0];
            }
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) s_xsc[r] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            sA[r][lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        // 128 threads load 64 rows x 128 int8 = 512 uint4 -> 4 uint4 per thread!
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511
            const int r = idx >> 3;        // 0..63
            const int c4 = idx & 7;        // 0..7 (16 bytes = 4 u32)
            const int gn = bn + r;
            const int gk = k0 + c4 * 16;
            uint4 wv = {0u, 0u, 0u, 0u};
            if (gn < N && gk + 15 < K) {
                wv = q4_ld_stream_u4(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(gn) * K + gk));
            }
            sB[r][c4 * 4 + 0] = wv.x;
            sB[r][c4 * 4 + 1] = wv.y;
            sB[r][c4 * 4 + 2] = wv.z;
            sB[r][c4 * 4 + 3] = wv.w;
        }
        __syncthreads();

        int32_t d_blk[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                d_blk[im][in][0] = d_blk[im][in][1] = d_blk[im][in][2] = d_blk[im][in][3] = 0;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[rm + gid][ko + tid4];
                a_reg[im][1] = sA[rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[rn + gid][ko + tid4];
                const uint32_t b1 = sB[rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k32_s8(
                        d_blk[im][in][0], d_blk[im][in][1], d_blk[im][in][2], d_blk[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const float sx0 = s_xsc[wm + im * 16 + gid];
            const float sx1 = s_xsc[wm + im * 16 + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[im][in][0] = fmaf(static_cast<float>(d_blk[im][in][0]), sx0, acc[im][in][0]);
                acc[im][in][1] = fmaf(static_cast<float>(d_blk[im][in][1]), sx0, acc[im][in][1]);
                acc[im][in][2] = fmaf(static_cast<float>(d_blk[im][in][2]), sx1, acc[im][in][2]);
                acc[im][in][3] = fmaf(static_cast<float>(d_blk[im][in][3]), sx1, acc[im][in][3]);
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v, int col) -> float {
        v *= row_sc[col];
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r0) * N + c0] = apply_post(acc[im][in][0], c0);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r0) * N + c0 + 1] = apply_post(acc[im][in][1], c0 + 1);
            }
            if (r1 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r1) * N + c0] = apply_post(acc[im][in][2], c0);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r1) * N + c0 + 1] = apply_post(acc[im][in][3], c0 + 1);
            }
        }
    }
}

// P3. 128-bit Vectorized 4-Stream Fused Batched HC RMSNorm (+ optional fused Top-8 MoE Reduce + Shared Gate + BF16 output).
// 1 CTA per token `t` processes all 4 streams `s = 0..3`, reading `branch[t]` (or fusing `moe_down_out + sh_out`) ONCE in registers!
// Grid: `(B, 1)`, Block: `256` (`0-ULP` exact, zero 65535 grid-Y limit!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_hc_norm4(
    float* __restrict__ hc_state,             // [B, 4, 2048]
    const float* __restrict__ branch,         // [B, 2048] or nullptr
    const float* __restrict__ moe_down_out,   // [B, 8, 2048] or nullptr (fuses `pf_moe_reduce8_shared`!)
    const float* __restrict__ sh_out,         // [B, 2048] or nullptr
    const float* __restrict__ sh_gate,        // [B] or nullptr
    const float* __restrict__ inj_weights,    // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,       // [4, 2048] BF16
    float* __restrict__ hc_normed,            // [B, 4, 2048]
    uint16_t* __restrict__ hc_normed_bf16,    // [B, 4, 2048] BF16 or nullptr
    uint32_t* __restrict__ hc_q_out,          // [B, 2048] packed e4m3x4 / int8x4 or nullptr
    float* __restrict__ hc_sc_out,            // [B, 64] block-128 scales or nullptr
    int quant_fmt,                            // -1 = off, 0 = i8, 3 = fp8
    int zero_centered) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;              // 0..255 (`float4` x 2 = 2048 floats!)
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool md_is_bf16 = (zero_centered & 0x100) != 0;
    const float zadd = (zero_centered & 0xFF) ? 1.0f : 0.0f;

    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool has_inj = ((branch != nullptr || moe_down_out != nullptr) && inj_weights != nullptr);
    float4 w_inj4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has_inj) {
        if (moe_down_out != nullptr) {
            float4 t0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 t1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (md_is_bf16) {
                const uint2* md_b2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(moe_down_out)
                    + static_cast<size_t>(t) * kQ4TopK * kQ4D);
                #pragma unroll
                for (int k = 0; k < kQ4TopK; ++k) {
                    const uint2 u0 = md_b2[k * (kQ4D >> 2) + tid];
                    const uint2 u1 = md_b2[k * (kQ4D >> 2) + tid + 256];
                    t0.x += bf16_to_f32(u0.x & 0xFFFFu); t0.y += bf16_to_f32(u0.x >> 16);
                    t0.z += bf16_to_f32(u0.y & 0xFFFFu); t0.w += bf16_to_f32(u0.y >> 16);
                    t1.x += bf16_to_f32(u1.x & 0xFFFFu); t1.y += bf16_to_f32(u1.x >> 16);
                    t1.z += bf16_to_f32(u1.y & 0xFFFFu); t1.w += bf16_to_f32(u1.y >> 16);
                }
            } else {
                const float4* md4 = reinterpret_cast<const float4*>(moe_down_out)
                    + static_cast<size_t>(t) * kQ4TopK * (kQ4D >> 2);
                #pragma unroll
                for (int k = 0; k < kQ4TopK; ++k) {
                    const float4 m0 = md4[k * (kQ4D >> 2) + tid];
                    const float4 m1 = md4[k * (kQ4D >> 2) + tid + 256];
                    t0.x += m0.x; t0.y += m0.y; t0.z += m0.z; t0.w += m0.w;
                    t1.x += m1.x; t1.y += m1.y; t1.z += m1.z; t1.w += m1.w;
                }
            }
            const float sg = sigmoid_f32(sh_gate[t]);
            const float4* so4 = reinterpret_cast<const float4*>(sh_out) + static_cast<size_t>(t) * (kQ4D >> 2);
            const float4 s0 = so4[tid];
            const float4 s1 = so4[tid + 256];
            b0 = make_float4(fmaf(sg, s0.x, t0.x), fmaf(sg, s0.y, t0.y), fmaf(sg, s0.z, t0.z), fmaf(sg, s0.w, t0.w));
            b1 = make_float4(fmaf(sg, s1.x, t1.x), fmaf(sg, s1.y, t1.y), fmaf(sg, s1.z, t1.z), fmaf(sg, s1.w, t1.w));
        } else {
            const float4* br4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(t) * kQ4D);
            b0 = br4[tid];
            b1 = br4[tid + 256];
        }
        const float4 iw = reinterpret_cast<const float4*>(inj_weights)[t];
        w_inj4 = make_float4(
            2.0f * sigmoid_f32(iw.x * 0.25f),
            2.0f * sigmoid_f32(iw.y * 0.25f),
            2.0f * sigmoid_f32(iw.z * 0.25f),
            2.0f * sigmoid_f32(iw.w * 0.25f));
    }

    __shared__ float sm[4][8];
    __shared__ float inv_rms[4];

    auto emit_quant128 = [&](const float4& yv, int cb) {
        float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
        amax = warp_max(amax);
        if (quant_fmt == 3) {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) hc_sc_out[static_cast<size_t>(t) * 64u + cb] = sc;
            hc_q_out[static_cast<size_t>(t) * 2048u + cb * 32 + lane] =
                q4_pack_e4m3x4(yv.x * inv, yv.y * inv, yv.z * inv, yv.w * inv);
        } else {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) hc_sc_out[static_cast<size_t>(t) * 64u + cb] = sc;
            const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.x * inv)));
            const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.y * inv)));
            const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.z * inv)));
            const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.w * inv)));
            hc_q_out[static_cast<size_t>(t) * 2048u + cb * 32 + lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    };

    // Issue all 4 streams' global reads back-to-back BEFORE any barrier (`8 -> 2` barriers, `100% 0-ULP` exact!)
    float4 v0_0, v1_0, v0_1, v1_1, v0_2, v1_2, v0_3, v1_3;
    auto load_upd_stream = [&](int s, float wi, float4& v0, float4& v1) {
        float4* st4 = reinterpret_cast<float4*>(hc_state + static_cast<size_t>(t) * kQ4HcD + s * kQ4D);
        v0 = st4[tid];
        v1 = st4[tid + 256];
        if (has_inj) {
            v0 = make_float4(fmaf(wi, b0.x, v0.x), fmaf(wi, b0.y, v0.y), fmaf(wi, b0.z, v0.z), fmaf(wi, b0.w, v0.w));
            v1 = make_float4(fmaf(wi, b1.x, v1.x), fmaf(wi, b1.y, v1.y), fmaf(wi, b1.z, v1.z), fmaf(wi, b1.w, v1.w));
            st4[tid] = v0;
            st4[tid + 256] = v1;
        }
        const float sq = warp_sum(
            fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)))
          + fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w))));
        if (lane == 0) sm[s][warp] = sq;
    };
    load_upd_stream(0, w_inj4.x, v0_0, v1_0);
    load_upd_stream(1, w_inj4.y, v0_1, v1_1);
    load_upd_stream(2, w_inj4.z, v0_2, v1_2);
    load_upd_stream(3, w_inj4.w, v0_3, v1_3);
    __syncthreads();

    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[tid][i];
        inv_rms[tid] = ptx_rsqrt_nr(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();

    auto write_stream = [&](int s, const float4& v0, const float4& v1) {
        const size_t base_off = static_cast<size_t>(t) * kQ4HcD + s * kQ4D;
        float4* dst4 = hc_normed ? reinterpret_cast<float4*>(hc_normed + base_off) : nullptr;
        uint2* dst_b2 = hc_normed_bf16 ? reinterpret_cast<uint2*>(hc_normed_bf16 + base_off) : nullptr;
        const uint2* gm2 = reinterpret_cast<const uint2*>(gamma + s * kQ4D);
        const float ir = inv_rms[s];
        {
            const uint2 g = gm2[tid];
            const float4 y0 = make_float4(
                v0.x * ir * (bf16_to_f32(g.x & 0xFFFFu) + zadd),
                v0.y * ir * (bf16_to_f32(g.x >> 16) + zadd),
                v0.z * ir * (bf16_to_f32(g.y & 0xFFFFu) + zadd),
                v0.w * ir * (bf16_to_f32(g.y >> 16) + zadd));
            if (dst4) dst4[tid] = y0;
            if (dst_b2) dst_b2[tid] = make_uint2(q4_pack_bf16x2(y0.x, y0.y), q4_pack_bf16x2(y0.z, y0.w));
            if (hc_q_out != nullptr && quant_fmt >= 0) emit_quant128(y0, s * 16 + warp);
        }
        {
            const uint2 g = gm2[tid + 256];
            const float4 y1 = make_float4(
                v1.x * ir * (bf16_to_f32(g.x & 0xFFFFu) + zadd),
                v1.y * ir * (bf16_to_f32(g.x >> 16) + zadd),
                v1.z * ir * (bf16_to_f32(g.y & 0xFFFFu) + zadd),
                v1.w * ir * (bf16_to_f32(g.y >> 16) + zadd));
            if (dst4) dst4[tid + 256] = y1;
            if (dst_b2) dst_b2[tid + 256] = make_uint2(q4_pack_bf16x2(y1.x, y1.y), q4_pack_bf16x2(y1.z, y1.w));
            if (hc_q_out != nullptr && quant_fmt >= 0) emit_quant128(y1, s * 16 + 8 + warp);
        }
    };
    write_stream(0, v0_0, v1_0);
    write_stream(1, v0_1, v1_1);
    write_stream(2, v0_2, v1_2);
    write_stream(3, v0_3, v1_3);
}

// P4. 128-bit Vectorized Batched 4-Stream HC Mix (+ fused BF16 output). Grid: `(2, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_hc_mix4(
    const float* __restrict__ hc_normed,   // [B, 4, 2048]
    const float* __restrict__ mix_up_out,  // [B, 4, 2048]
    const float* __restrict__ block_inj,   // [B, 4] or nullptr
    float* __restrict__ x_out,             // [B, 2048]
    uint16_t* __restrict__ x_bf16_out,     // [B, 2048] BF16 or nullptr
    float* __restrict__ inj_out) {         // [B, 4] or nullptr
    const int d4 = blockIdx.x * 256 + threadIdx.x; // 0..511 (`512 * 4 = 2048` floats!)
    const int t = blockIdx.y;
    if (d4 >= (kQ4D >> 2)) return;
    const float4* hn4 = reinterpret_cast<const float4*>(hc_normed + static_cast<size_t>(t) * kQ4HcD);
    const float4* mu4 = reinterpret_cast<const float4*>(mix_up_out + static_cast<size_t>(t) * kQ4HcD);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float4 h = hn4[s * (kQ4D >> 2) + d4];
        const float4 m = mu4[s * (kQ4D >> 2) + d4];
        sum.x = fmaf(m.x, h.x, sum.x);
        sum.y = fmaf(m.y, h.y, sum.y);
        sum.z = fmaf(m.z, h.z, sum.z);
        sum.w = fmaf(m.w, h.w, sum.w);
    }
    const float4 out4 = make_float4(sum.x * 0.25f, sum.y * 0.25f, sum.z * 0.25f, sum.w * 0.25f);
    reinterpret_cast<float4*>(x_out + static_cast<size_t>(t) * kQ4D)[d4] = out4;
    if (x_bf16_out) {
        reinterpret_cast<uint2*>(x_bf16_out + static_cast<size_t>(t) * kQ4D)[d4] =
            make_uint2(q4_pack_bf16x2(out4.x, out4.y), q4_pack_bf16x2(out4.z, out4.w));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4 && inj_out && block_inj) {
        inj_out[t * 4 + threadIdx.x] = block_inj[t * 4 + threadIdx.x];
    }
}

// P4-fused. 3-CTAs/SM Tensor Core Fused `mix_up [8192, 256]` + `sigmoid` + 4-Stream `hc_mix4` + BF16 Output!
// Eliminates `22 GB` of `pf_hc_up` FP32 DRAM writes/reads per 4K prefill + all 81 `pf_hc_mix4` launches!
// SMEM: `18,432 B = 18.00 KiB <= 20.3 KiB` -> `3 CTAs/SM` (`12 warps/SM`, `64 KiB` L1 intact, `STACK: 0`).
// Grid: `(32, ceil(M / 64))` (`bd = blockIdx.x * 64` in `0..2047`), Block: `128` (`4` warps: `2x2` `32x32`).
extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_hc_up_mix4_tc(
    const uint16_t* __restrict__ w_up_bf16,    // [4 * 2048, 256] BF16
    const uint16_t* __restrict__ hc_low_bf16,  // [M, 256] BF16
    const float* __restrict__ hc_normed,       // [M, 4, 2048] FP32
    const float* __restrict__ block_inj,       // [M, 4] or nullptr
    float* __restrict__ x_out,                 // [M, 2048] FP32
    uint16_t* __restrict__ x_bf16_out,         // [M, 2048] BF16 or nullptr
    float* __restrict__ inj_out,               // [M, 4] or nullptr
    int M) {
    const int bd = blockIdx.x * 64;            // 0..1984 (`64` channels of `kQ4D = 2048`)
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;               // 0..127
    const int warp = tid >> 5;                 // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;           // 0, 32
    const int wn = (warp & 1) * 32;            // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];            // 9,216 B (`64` rows x `64` bf16 = `32` u32 + `4` pad)
    __shared__ uint32_t sB[64][36];            // 9,216 B (`18,432 B` total -> 3 CTAs/SM!)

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

        const uint16_t* w_s = w_up_bf16 + static_cast<size_t>(s * kQ4D + bd) * 256u;

        #pragma unroll 1
        for (int kb = 0; kb < 4; ++kb) {
            const int k0 = kb * 64;
            #pragma unroll
            for (int ld = 0; ld < 4; ++ld) {
                const int idx = tid + ld * 128; // 0..511 (`64` rows x `8` uint4)
                const int r = idx >> 3;         // 0..63
                const int c8 = idx & 7;         // 0..7
                const int gm = bm + r;
                const uint4 av = (gm < M)
                    ? reinterpret_cast<const uint4*>(hc_low_bf16 + static_cast<size_t>(gm) * 256u + k0 + c8 * 8)[0]
                    : make_uint4(0u, 0u, 0u, 0u);
                sA[r][c8 * 4 + 0] = av.x;
                sA[r][c8 * 4 + 1] = av.y;
                sA[r][c8 * 4 + 2] = av.z;
                sA[r][c8 * 4 + 3] = av.w;
                const uint4 bv = q4_ld_stream_u4(
                    reinterpret_cast<const uint4*>(w_s + static_cast<size_t>(r) * 256u + k0 + c8 * 8));
                sB[r][c8 * 4 + 0] = bv.x;
                sB[r][c8 * 4 + 1] = bv.y;
                sB[r][c8 * 4 + 2] = bv.z;
                sB[r][c8 * 4 + 3] = bv.w;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int rm = wm + im * 16;
                    a_reg[im][0] = sA[rm + gid][ko + tid4];
                    a_reg[im][1] = sA[rm + gid + 8][ko + tid4];
                    a_reg[im][2] = sA[rm + gid][ko + tid4 + 4];
                    a_reg[im][3] = sA[rm + gid + 8][ko + tid4 + 4];
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    const uint32_t b0 = sB[rn + gid][ko + tid4];
                    const uint32_t b1 = sB[rn + gid][ko + tid4 + 4];
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        q4_mma_m16n8k16_bf16(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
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

// P4b. SMEM-Tiled Single-Read Batched Small-N BF16 Projection (`N <= 32`, e.g., `block_inj` N=4, `a/b` N=32, `sh_gate` N=1).
// Tiles `x` (`512` cols/step = `16 KiB` SMEM) ONCE per 8-token CTA across ALL `N <= 32` rows (cutting activation DRAM reads by `N`x!)
// while preserving exact `i = lane; i < n8; i += 32` `fmaf` + `warp_sum` order (`100% 0-ULP` bit-exact!).
// Grid: `(1, ceil(M / 8))` (`or (ceil(N / 8), ceil(M / 8))` when `N > 8`), Block: `256` = 8 tokens/CTA.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_bf16_small_n(
    const uint16_t* __restrict__ w_bf16,   // [N, K]
    const float* __restrict__ x_f32,       // [M, K]
    const uint16_t* __restrict__ x_bf16,   // [M, K] BF16 or nullptr
    float* __restrict__ y_f32,             // [M, N]
    int M, int N, int K, int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 8 + warp;
    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= N) return;
    const int n_cnt = (N - n_base < 8) ? (N - n_base) : 8;
    const int n8 = K >> 3;

    if (n_cnt == 1) {
        if (m >= M) return;
        const int n = n_base;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(n) * K);
        float acc = 0.0f;
        if (x_bf16) {
            const uint4* xb4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
            for (int i = lane; i < n8; i += 32) {
                const uint4 wv = w4[i];
                const uint4 xv = xb4[i];
                acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(xv.x & 0xFFFFu), acc);
                acc = fmaf(bf16_to_f32(wv.x >> 16),     bf16_to_f32(xv.x >> 16),     acc);
                acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(xv.y & 0xFFFFu), acc);
                acc = fmaf(bf16_to_f32(wv.y >> 16),     bf16_to_f32(xv.y >> 16),     acc);
                acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(xv.z & 0xFFFFu), acc);
                acc = fmaf(bf16_to_f32(wv.z >> 16),     bf16_to_f32(xv.z >> 16),     acc);
                acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(xv.w & 0xFFFFu), acc);
                acc = fmaf(bf16_to_f32(wv.w >> 16),     bf16_to_f32(xv.w >> 16),     acc);
            }
        } else {
            const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
            for (int i = lane; i < n8; i += 32) {
                const uint4 wv = w4[i];
                const float4 xv0 = x4[i * 2 + 0];
                const float4 xv1 = x4[i * 2 + 1];
                acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
                acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
                acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
                acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
                acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
                acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
                acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
                acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            if (post_op == 1) acc = silu_f32(acc * 0.25f);
            else if (post_op == 2) acc = sigmoid_f32(acc);
            y_f32[static_cast<size_t>(m) * N + n] = acc;
        }
        return;
    }

    __shared__ uint4 sw_b16[4][128]; // 8 KiB (`4 CTAs/SM <= 64 KiB` carveout!)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_bf16 && n_cnt == 4 && (n8 & 127) == 0) {
        const uint4* xb4 = (m < M)
            ? reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K)
            : nullptr;
        for (int k_base = 0; k_base < n8; k_base += 128) {
            const int tid = static_cast<int>(threadIdx.x);
            #pragma unroll
            for (int ld = 0; ld < 2; ++ld) {
                const int idx = tid + ld * 256; // 0..511 = 4 rows x 128 uint4
                const int r_ld = idx >> 7;
                const int c_ld = idx & 127;
                sw_b16[r_ld][c_ld] = reinterpret_cast<const uint4*>(
                    w_bf16 + static_cast<size_t>(n_base + r_ld) * K)[k_base + c_ld];
            }
            __syncthreads();
            if (m < M) {
                #pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const int c = step * 32 + lane;
                    const uint4 xv = xb4[k_base + c];
                    const float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
                    const float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
                    const float x4v = bf16_to_f32(xv.z & 0xFFFFu), x5 = bf16_to_f32(xv.z >> 16);
                    const float x6 = bf16_to_f32(xv.w & 0xFFFFu), x7 = bf16_to_f32(xv.w >> 16);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint4 wv = sw_b16[r][c];
                        acc[r] = fmaf(bf16_to_f32(wv.x & 0xFFFFu), x0, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.x >> 16),     x1, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.y & 0xFFFFu), x2, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.y >> 16),     x3, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.z & 0xFFFFu), x4v, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.z >> 16),     x5, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.w & 0xFFFFu), x6, acc[r]);
                        acc[r] = fmaf(bf16_to_f32(wv.w >> 16),     x7, acc[r]);
                    }
                }
            }
            __syncthreads();
        }
        if (m >= M) return;
    } else if (x_bf16) {
        if (m >= M) return;
        const uint4* xb4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
        for (int i = lane; i < n8; i += 32) {
            const uint4 xv = xb4[i];
            const float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
            const float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
            const float x4v = bf16_to_f32(xv.z & 0xFFFFu), x5 = bf16_to_f32(xv.z >> 16);
            const float x6 = bf16_to_f32(xv.w & 0xFFFFu), x7 = bf16_to_f32(xv.w >> 16);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < n_cnt) {
                    const uint4 wv = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(n_base + r) * K)[i];
                    acc[r] = fmaf(bf16_to_f32(wv.x & 0xFFFFu), x0, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.x >> 16),     x1, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.y & 0xFFFFu), x2, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.y >> 16),     x3, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.z & 0xFFFFu), x4v, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.z >> 16),     x5, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.w & 0xFFFFu), x6, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.w >> 16),     x7, acc[r]);
                }
            }
        }
    } else {
        if (m >= M) return;
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
        for (int i = lane; i < n8; i += 32) {
            const float4 xv0 = x4[i * 2 + 0];
            const float4 xv1 = x4[i * 2 + 1];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < n_cnt) {
                    const uint4 wv = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(n_base + r) * K)[i];
                    acc[r] = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < n_cnt) {
            float v = warp_sum(acc[r]);
            if (lane == 0) {
                if (post_op == 1) v = silu_f32(v * 0.25f);
                else if (post_op == 2) v = sigmoid_f32(v);
                y_f32[static_cast<size_t>(m) * N + n_base + r] = v;
            }
        }
    }
}

// P5a. 2D Token-Parallel Layer-1 PLE Gate + Norm Step 1 (`0-ULP` exact, `4 * B` CTAs vs `4` CTAs!).
// Overwrites `key_raw [B, 4, 2048]` with `gated [B, 4, 2048]` and writes `inv_c_out [B, 4]`.
// Grid: `(4, B)`, Block: `256`.
extern "C" __global__ void q4_pf_ple_gate_conv(
    const float* __restrict__ hc_in,       // [B, 4, 2048] (BF16 if zero_centered & 0x400)
    float* __restrict__ key_gated_inout,   // [B, 4, 2048] (in: key_raw, out: gated)
    const float* __restrict__ val_raw,     // [B, 2048]
    const uint16_t* __restrict__ norm_k,   // [4, 2048]
    const uint16_t* __restrict__ norm_q,   // [4, 2048]
    float* __restrict__ inv_c_out,         // [B, 4]
    int zero_centered) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int off = s * kQ4D;
    const bool hc_is_bf16 = (zero_centered & 0x400) != 0;
    const float zadd = (zero_centered & 0xFF) ? 1.0f : 0.0f;
    __shared__ float sk[8], sq_s[8], sd[8], sc[8];
    __shared__ float inv_k, inv_q, gate_s;

    const size_t hc_off = static_cast<size_t>(t) * kQ4HcD + off;
    const float* hc_t = hc_in + hc_off;
    const uint16_t* hc_b16_t = reinterpret_cast<const uint16_t*>(hc_in) + hc_off;
    float* kg_t = key_gated_inout + hc_off;
    const float* vr_t = val_raw + static_cast<size_t>(t) * kQ4D;

    float k_v[8], q_v[8];
    float k_sq = 0.0f, q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        k_v[i] = kg_t[d];
        q_v[i] = hc_is_bf16 ? (f16_to_f32(hc_b16_t[d]) * 4.0f) : hc_t[d];
        k_sq = fmaf(k_v[i], k_v[i], k_sq);
        q_sq = fmaf(q_v[i], q_v[i], q_sq);
    }
    k_sq = warp_sum(k_sq);
    q_sq = warp_sum(q_sq);
    if ((tid & 31) == 0) { sk[tid >> 5] = k_sq; sq_s[tid >> 5] = q_sq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tk += sk[i]; tq += sq_s[i]; }
        inv_k = ptx_rsqrt_nr(tk * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
        inv_q = ptx_rsqrt_nr(tq * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float gk = bf16_to_f32(norm_k[off + d]) + zadd;
        const float gq = bf16_to_f32(norm_q[off + d]) + zadd;
        dot = fmaf(k_v[i] * inv_k * gk, q_v[i] * inv_q * gq, dot);
    }
    dot = warp_sum(dot);
    if ((tid & 31) == 0) sd[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) td += sd[i];
        const float raw = td * 0.02209708691207961f; // 1 / sqrt(2048)
        gate_s = sigmoid_f32(copysignf(ptx_sqrt(fabsf(raw) + 1e-6f), raw));
    }
    __syncthreads();

    const float g_val = gate_s;
    float c_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float gv = g_val * vr_t[d];
        kg_t[d] = gv;
        c_sq = fmaf(gv, gv, c_sq);
    }
    c_sq = warp_sum(c_sq);
    if ((tid & 31) == 0) sc[tid >> 5] = c_sq;
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tc += sc[i];
        inv_c_out[t * 4 + s] = ptx_rsqrt_nr(tc * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
}

// P5b. 2D Token-Parallel Layer-1 PLE Causal 4-Tap FIR Step 2 (read-only `conv_hist4`, 0 WAR race!).
// Grid: `(32, B)` (32 * 256 = 8192 channels), Block: `256`.
extern "C" __global__ void q4_pf_ple_conv_step2(
    float* __restrict__ hc_inout,          // [B, 8192] (BF16 if zero_centered & 0x400)
    const float* __restrict__ gated_in,    // [B, 8192]
    const float* __restrict__ inv_c_in,    // [B, 4]
    const uint16_t* __restrict__ norm_c,   // [8192]
    const uint16_t* __restrict__ conv_w,   // [8192, 4]
    const float* __restrict__ conv_hist4,  // [4, 8192] (read-only!)
    int start_pos,
    int zero_centered) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int s = ch >> 11;                // ch / 2048 in 0..3
    const int step_idx = start_pos + t;
    const bool hc_is_bf16 = (zero_centered & 0x400) != 0;
    const float ic = inv_c_in[t * 4 + s];
    const float nc = bf16_to_f32(norm_c[ch]) + ((zero_centered & 0xFF) ? 1.0f : 0.0f);

    float conv_acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int lag = 3 - tap;
        const int src_step = step_idx - lag;
        if (src_step >= 0) {
            const float hv = (t >= lag)
                ? gated_in[static_cast<size_t>(t - lag) * kQ4HcD + ch]
                : conv_hist4[static_cast<size_t>(src_step & 3) * kQ4HcD + ch];
            conv_acc = fmaf(hv * ic * nc, bf16_to_f32(conv_w[ch * 4 + tap]), conv_acc);
        }
    }
    const size_t idx = static_cast<size_t>(t) * kQ4HcD + ch;
    const float delta = gated_in[idx] + silu_f32(conv_acc);
    if (hc_is_bf16) {
        uint16_t* hc_b16 = reinterpret_cast<uint16_t*>(hc_inout);
        const float upd = (f16_to_f32(hc_b16[idx]) * 4.0f) + delta;
        hc_b16[idx] = static_cast<uint16_t>(q4_pack_f16x2(upd * 0.25f, 0.0f) & 0xFFFFu);
    } else {
        hc_inout[idx] += delta;
    }
}

// P5c. Commit trailing `min(B, 4)` tokens into `conv_hist4` ring (`Grid: (32, 1)`, Block: `256`).
extern "C" __global__ void q4_pf_ple_conv_commit(
    const float* __restrict__ gated_in,    // [B, 8192]
    float* __restrict__ conv_hist4,        // [4, 8192]
    int start_pos,
    int B) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t_beg = (B > 4) ? (B - 4) : 0;
    for (int t = t_beg; t < B; ++t) {
        const int slot = (start_pos + t) & 3;
        conv_hist4[static_cast<size_t>(slot) * kQ4HcD + ch] = gated_in[static_cast<size_t>(t) * kQ4HcD + ch];
    }
}

// P6a. 2D Token-Parallel Batched GDN Causal Conv1d + SiLU + L2 Norm (plus fused `Grid=(64,1)` Verify snapshot + commit when `conv_snap_out != nullptr`!).
// Grid: `(64, B)` (prefill/multiseq) or `(64, 1)` (verify fused commit), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_gdn_conv_norm(
    const float* qkv_in,                   // [B, 8192]
    const uint16_t* __restrict__ conv_w,   // [8192, 4] BF16
    float* conv_state,                     // [4, 8192]
    float* __restrict__ qkv_out,           // [B, 8192] (Q, K L2-normalized; V raw SiLU)
    int start_pos,
    int B,
    const int* step_meta,
    float* __restrict__ conv_snap_out) {
    const bool bf16_io = (B & 0x40000000) != 0;
    B &= 0x3FFFFFFF;
    const int blk = blockIdx.x;            // 0..15=Q, 16..31=K, 32..63=V
    const int d = threadIdx.x;             // 0..127
    const int ch = blk * 128 + d;
    const int wb = ch * 4;
    // SM120 PDL (#597 Track 1): preload `conv_w` (vectorized 64-bit `uint2`) before `q4_pdl_wait()`!
    const uint2 cw_u2 = *reinterpret_cast<const uint2*>(conv_w + wb);
    const float w0 = bf16_to_f32(static_cast<uint16_t>(cw_u2.x));
    const float w1 = bf16_to_f32(static_cast<uint16_t>(cw_u2.x >> 16));
    const float w2 = bf16_to_f32(static_cast<uint16_t>(cw_u2.y));
    const float w3 = bf16_to_f32(static_cast<uint16_t>(cw_u2.y >> 16));
    const uint16_t* qkv_in_bf16 = reinterpret_cast<const uint16_t*>(qkv_in);
    auto load_qkv_in = [&](int row) __attribute__((always_inline)) -> float {
        return bf16_io
            ? bf16_to_f32(qkv_in_bf16[static_cast<size_t>(row) * 8192u + ch])
            : qkv_in[static_cast<size_t>(row) * 8192u + ch];
    };

    if (conv_snap_out != nullptr && gridDim.y == 1) {
        __shared__ float s_norm[4];
        // Preload `conv_state` + write rollback snapshot BEFORE `q4_pdl_wait()` (`qkv_in` is the only producer dep)!
        const float s0 = conv_state[0 * 8192 + ch];
        const float s1 = conv_state[1 * 8192 + ch];
        const float s2 = conv_state[2 * 8192 + ch];
        const float s3 = conv_state[3 * 8192 + ch];
        conv_snap_out[0 * 8192 + ch] = s0;
        conv_snap_out[1 * 8192 + ch] = s1;
        conv_snap_out[2 * 8192 + ch] = s2;
        conv_snap_out[3 * 8192 + ch] = s3;
        q4_pdl_wait();
        const int sp = (step_meta != nullptr) ? step_meta[1] : start_pos;
        const int r1 = (sp + 1) & 3;
        const int r2 = (sp + 2) & 3;
        const int r3 = (sp + 3) & 3;
        const float c0_init = (r1 == 0) ? s0 : ((r1 == 1) ? s1 : ((r1 == 2) ? s2 : s3));
        const float c1_init = (r2 == 0) ? s0 : ((r2 == 1) ? s1 : ((r2 == 2) ? s2 : s3));
        const float c2_init = (r3 == 0) ? s0 : ((r3 == 1) ? s1 : ((r3 == 2) ? s2 : s3));
        float c0 = c0_init, c1 = c1_init, c2 = c2_init;
        float c0_f = c0, c1_f = c1, c2_f = c2;
        const int split_parent = (step_meta != nullptr) ? step_meta[32] : 0;
        const int split_m = (step_meta != nullptr) ? step_meta[33] : B;
        const int tree_mode = (step_meta != nullptr) ? step_meta[36] : 0;
        #pragma unroll 1
        for (int t = 0; t < B; ++t) {
            if (tree_mode != 0) {
                const int p1 = step_meta[37 + t];
                const int p2 = (p1 >= 0) ? step_meta[37 + p1] : -1;
                const int p3 = (p2 >= 0) ? step_meta[37 + p2] : -1;
                if (p3 >= 0) {
                    c0 = qkv_in[static_cast<size_t>(p3) * 8192 + ch];
                    c1 = qkv_in[static_cast<size_t>(p2) * 8192 + ch];
                    c2 = qkv_in[static_cast<size_t>(p1) * 8192 + ch];
                } else if (p2 >= 0) {
                    c0 = c2_init;
                    c1 = qkv_in[static_cast<size_t>(p2) * 8192 + ch];
                    c2 = qkv_in[static_cast<size_t>(p1) * 8192 + ch];
                } else if (p1 >= 0) {
                    c0 = c1_init;
                    c1 = c2_init;
                    c2 = qkv_in[static_cast<size_t>(p1) * 8192 + ch];
                } else {
                    c0 = c0_init;
                    c1 = c1_init;
                    c2 = c2_init;
                }
            } else if (t == split_m) {
                c0 = c0_f;
                c1 = c1_f;
                c2 = c2_f;
            }
            const float x = qkv_in[static_cast<size_t>(t) * 8192 + ch];
            float v = silu_f32(c0 * w0 + c1 * w1 + c2 * w2 + x * w3);
            if (blk < 32) {
                const float n2 = warp_sum(v * v);
                if ((d & 31) == 0) s_norm[d >> 5] = n2;
                __syncthreads();
                float inv = ptx_rsqrt_nr((s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3]) + 1e-6f);
                if (blk < 16) inv *= 0.08838834764831845f;
                v *= inv;
                __syncthreads();
            }
            qkv_out[static_cast<size_t>(t) * 8192 + ch] = v;
            c0 = c1;
            c1 = c2;
            c2 = x;
            if (tree_mode == 0 && t == split_parent) {
                c0_f = c0;
                c1_f = c1;
                c2_f = c2;
            }
        }
        const int end_pos = sp + B;
        conv_state[((end_pos + 1) & 3) * 8192 + ch] = c0;
        conv_state[((end_pos + 2) & 3) * 8192 + ch] = c1;
        conv_state[((end_pos + 3) & 3) * 8192 + ch] = c2;
        q4_pdl_trigger();
        return;
    }

    q4_pdl_wait();
    const int sp = (step_meta != nullptr) ? step_meta[1] : start_pos;
    if (conv_snap_out == nullptr && static_cast<int>(gridDim.y) < B) {
        const int t_start = static_cast<int>(blockIdx.y) * 16;
        if (t_start >= B) {
            q4_pdl_trigger();
            return;
        }
        const int t_lim = (t_start + 16 < B) ? (t_start + 16) : B;
        float c0 = (t_start >= 3) ? load_qkv_in(t_start - 3)
                                  : conv_state[((sp + t_start + 1) & 3) * 8192 + ch];
        float c1 = (t_start >= 2) ? load_qkv_in(t_start - 2)
                                  : conv_state[((sp + t_start + 2) & 3) * 8192 + ch];
        float c2 = (t_start >= 1) ? load_qkv_in(t_start - 1)
                                  : conv_state[((sp + t_start + 3) & 3) * 8192 + ch];
        __shared__ float s_norm16[2][4];
        for (int t = t_start; t < t_lim; ++t) {
            const int st = (t - t_start) & 1;
            const float x = load_qkv_in(t);
            float v = silu_f32(c0 * w0 + c1 * w1 + c2 * w2 + x * w3);
            c0 = c1;
            c1 = c2;
            c2 = x;
            if (blk < 32) {
                const float n2 = warp_sum(v * v);
                if ((d & 31) == 0) s_norm16[st][d >> 5] = n2;
                __syncthreads();
                float inv = ptx_rsqrt_nr((s_norm16[st][0] + s_norm16[st][1] + s_norm16[st][2] + s_norm16[st][3]) + 1e-6f);
                if (blk < 16) inv *= 0.08838834764831845f;
                v *= inv;
            }
            if (bf16_io) {
                reinterpret_cast<uint16_t*>(qkv_out)[static_cast<size_t>(t) * 4096u + ch] =
                    static_cast<uint16_t>(q4_pack_bf16x2(v, 0.0f));
            } else {
                qkv_out[static_cast<size_t>(t) * 8192 + ch] = v;
            }
        }
        q4_pdl_trigger();
        return;
    }

    const int t = blockIdx.y;
    const float c0 = (t >= 3) ? load_qkv_in(t - 3)
                              : conv_state[((sp + t + 1) & 3) * 8192 + ch];
    const float c1 = (t >= 2) ? load_qkv_in(t - 2)
                              : conv_state[((sp + t + 2) & 3) * 8192 + ch];
    const float c2 = (t >= 1) ? load_qkv_in(t - 1)
                              : conv_state[((sp + t + 3) & 3) * 8192 + ch];
    const float x  = load_qkv_in(t);

    float v = silu_f32(c0 * w0 + c1 * w1 + c2 * w2 + x * w3);

    if (blk < 32) {
        __shared__ float s_norm[4];
        const float n2 = warp_sum(v * v);
        if ((d & 31) == 0) s_norm[d >> 5] = n2;
        __syncthreads();
        float inv = ptx_rsqrt_nr((s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3]) + 1e-6f);
        if (blk < 16) inv *= 0.08838834764831845f; // * 1/sqrt(128)
        v *= inv;
    }
    if (bf16_io) {
        reinterpret_cast<uint16_t*>(qkv_out)[static_cast<size_t>(t) * 4096u + ch] =
            static_cast<uint16_t>(q4_pack_bf16x2(v, 0.0f));
    } else {
        qkv_out[static_cast<size_t>(t) * 8192 + ch] = v;
    }
    q4_pdl_trigger();
}

// P6a-commit. Commit trailing 3 GDN conv history slots (+ optional pre-commit snapshot `conv_snap_out` eliminating 30 DtoD nodes in Verify!).
extern "C" __global__ void q4_pf_gdn_conv_commit(
    const float* __restrict__ qkv_in,      // [B, 8192] (FP32 or BF16 when B & 0x40000000)
    float* __restrict__ conv_state,        // [4, 8192]
    int start_pos,
    int B,
    const int* __restrict__ step_meta,
    float* __restrict__ conv_snap_out) {
    const bool bf16_io = (B & 0x40000000) != 0;
    B &= 0x3FFFFFFF;
    const int sp = (step_meta != nullptr) ? step_meta[1] : start_pos;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const float s0 = conv_state[0 * 8192 + ch];
    const float s1 = conv_state[1 * 8192 + ch];
    const float s2 = conv_state[2 * 8192 + ch];
    const float s3 = conv_state[3 * 8192 + ch];
    if (conv_snap_out != nullptr) {
        conv_snap_out[0 * 8192 + ch] = s0;
        conv_snap_out[1 * 8192 + ch] = s1;
        conv_snap_out[2 * 8192 + ch] = s2;
        conv_snap_out[3 * 8192 + ch] = s3;
    }
    const float cs4[4] = {s0, s1, s2, s3};
    float c0 = cs4[(sp + 1) & 3];
    float c1 = cs4[(sp + 2) & 3];
    float c2 = cs4[(sp + 3) & 3];
    const int t0 = (B > 3) ? (B - 3) : 0;
    const uint16_t* qkv_in_bf16 = reinterpret_cast<const uint16_t*>(qkv_in);
    for (int t = t0; t < B; ++t) {
        c0 = c1;
        c1 = c2;
        c2 = bf16_io
            ? bf16_to_f32(qkv_in_bf16[static_cast<size_t>(t) * 8192u + ch])
            : qkv_in[static_cast<size_t>(t) * 8192 + ch];
    }
    const int end_pos = sp + B;
    conv_state[((end_pos + 1) & 3) * 8192 + ch] = c0;
    conv_state[((end_pos + 2) & 3) * 8192 + ch] = c1;
    conv_state[((end_pos + 3) & 3) * 8192 + ch] = c2;
}

// Issue #755: Ragged Multi-Slot (`C = 2..32`) GDN Causal Conv1d + SiLU + L2-Norm (`0-ULP` == `q4_pf_gdn_conv_norm`).
// Processes all `C` variable-length slot slices in 1 launch (`Grid = (32, total_16tiles)`, `Block = 128`).
// `slot_meta[s] = int4(slot_id, slot_row0, slot_len, slot_pos0)`
// `tile_meta[ty] = int4(s, global_row0, tile_len, local_t0)`
extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_gdn_conv_norm_ragged(
    const float* qkv_in,                     // [B_tot, 8192] (FP32 or BF16 when flags & 0x40000000)
    const uint16_t* __restrict__ conv_w,     // [8192, 4] BF16
    const uint64_t* __restrict__ conv_ptrs,  // [32] -> float[4, 8192]
    float* __restrict__ qkv_out,             // [B_tot, 4096] BF16 or [B_tot, 8192] FP32
    const int4* __restrict__ slot_meta,      // [C]
    const int4* __restrict__ tile_meta,      // [total_16tiles]
    int flags) {
    const bool bf16_io = (flags & 0x40000000) != 0;
    const int blk = static_cast<int>(blockIdx.x); // 0..15=Q, 16..31=K
    const int d = static_cast<int>(threadIdx.x);  // 0..127
    const int ch = blk * 128 + d;
    const uint2 cw_u2 = *reinterpret_cast<const uint2*>(conv_w + ch * 4);
    const float w0 = bf16_to_f32(static_cast<uint16_t>(cw_u2.x));
    const float w1 = bf16_to_f32(static_cast<uint16_t>(cw_u2.x >> 16));
    const float w2 = bf16_to_f32(static_cast<uint16_t>(cw_u2.y));
    const float w3 = bf16_to_f32(static_cast<uint16_t>(cw_u2.y >> 16));
    q4_pdl_wait();

    const int4 tm = tile_meta[blockIdx.y];
    const int4 sm = slot_meta[tm.x];
    const float* conv_state = reinterpret_cast<const float*>(conv_ptrs[sm.x]);
    const int slot_row0 = sm.y;
    const int sp = sm.w;
    const int global_row0 = tm.y;
    const int tile_len = tm.z;
    const int local_t0 = tm.w;

    const uint16_t* qkv_in_bf16 = reinterpret_cast<const uint16_t*>(qkv_in);
    auto load_qkv_in = [&](int row) __attribute__((always_inline)) -> float {
        return bf16_io
            ? bf16_to_f32(qkv_in_bf16[static_cast<size_t>(row) * 8192u + ch])
            : qkv_in[static_cast<size_t>(row) * 8192u + ch];
    };

    float c0 = (local_t0 >= 3) ? load_qkv_in(slot_row0 + local_t0 - 3)
                               : conv_state[((sp + local_t0 + 1) & 3) * 8192 + ch];
    float c1 = (local_t0 >= 2) ? load_qkv_in(slot_row0 + local_t0 - 2)
                               : conv_state[((sp + local_t0 + 2) & 3) * 8192 + ch];
    float c2 = (local_t0 >= 1) ? load_qkv_in(slot_row0 + local_t0 - 1)
                               : conv_state[((sp + local_t0 + 3) & 3) * 8192 + ch];
    __shared__ float s_norm16[2][4];
    for (int r = 0; r < tile_len; ++r) {
        const int st = r & 1;
        const int row = global_row0 + r;
        const float x = load_qkv_in(row);
        float v = silu_f32(c0 * w0 + c1 * w1 + c2 * w2 + x * w3);
        c0 = c1;
        c1 = c2;
        c2 = x;
        if (blk < 32) {
            const float n2 = warp_sum(v * v);
            if ((d & 31) == 0) s_norm16[st][d >> 5] = n2;
            __syncthreads();
            float inv = ptx_rsqrt_nr((s_norm16[st][0] + s_norm16[st][1] + s_norm16[st][2] + s_norm16[st][3]) + 1e-6f);
            if (blk < 16) inv *= 0.08838834764831845f;
            v *= inv;
        }
        if (bf16_io) {
            reinterpret_cast<uint16_t*>(qkv_out)[static_cast<size_t>(row) * 4096u + ch] =
                static_cast<uint16_t>(q4_pack_bf16x2(v, 0.0f));
        } else {
            qkv_out[static_cast<size_t>(row) * 8192u + ch] = v;
        }
    }
    q4_pdl_trigger();
}

// Issue #755: Ragged Multi-Slot (`C = 2..32`) GDN Trailing-3 Conv State Commit (`Grid = (32, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_gdn_conv_commit_ragged(
    const float* __restrict__ qkv_in,        // [B_tot, 8192]
    const uint64_t* __restrict__ conv_ptrs,  // [32] -> float[4, 8192]
    const int4* __restrict__ slot_meta,      // [C]: (slot_id, slot_row0, slot_len, slot_pos0)
    int flags) {
    const bool bf16_io = (flags & 0x40000000) != 0;
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int4 sm = slot_meta[blockIdx.y];
    float* conv_state = reinterpret_cast<float*>(conv_ptrs[sm.x]);
    const int row0 = sm.y;
    const int B = sm.z;
    const int sp = sm.w;
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    if (B < 3) {
        c0 = conv_state[((sp + 1) & 3) * 8192 + ch];
        c1 = conv_state[((sp + 2) & 3) * 8192 + ch];
        c2 = conv_state[((sp + 3) & 3) * 8192 + ch];
    }
    const int t0 = (B > 3) ? (B - 3) : 0;
    const uint16_t* qkv_in_bf16 = reinterpret_cast<const uint16_t*>(qkv_in);
    for (int t = t0; t < B; ++t) {
        c0 = c1;
        c1 = c2;
        c2 = bf16_io
            ? bf16_to_f32(qkv_in_bf16[static_cast<size_t>(row0 + t) * 8192u + ch])
            : qkv_in[static_cast<size_t>(row0 + t) * 8192u + ch];
    }
    const int end_pos = sp + B;
    conv_state[((end_pos + 1) & 3) * 8192 + ch] = c0;
    conv_state[((end_pos + 2) & 3) * 8192 + ch] = c1;
    conv_state[((end_pos + 3) & 3) * 8192 + ch] = c2;
}

// Issue #755: Ragged Multi-Slot Tail Gather (`Grid = (C, 1)`, `Block = 256`):
// Copies each slot's last-token `pf_hc` row (FP32 or BF16->FP32) into `d_hc_ptrs[slot_id]`
// and gathers last-token `pf_x` rows into contiguous `x_last_out[C, 2048]` for a single batched `lm_head`!
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_ragged_gather_tail(
    const void* __restrict__ pf_hc,          // [B_tot, 8192] FP32 or BF16
    const float* __restrict__ pf_x,          // [B_tot, 2048] FP32
    const uint64_t* __restrict__ d_hc_ptrs,  // [C] -> float[8192]
    float* __restrict__ x_last_out,          // [C, 2048] FP32 (optional, may be null)
    const int4* __restrict__ slot_meta,      // [C]: (slot_id, slot_row0, slot_len, want_logits)
    int hc_bf16) {
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int4 sm = slot_meta[s];
    const int last_row = sm.y + sm.z - 1;
    float* dst_hc = reinterpret_cast<float*>(d_hc_ptrs[s]);
    if (hc_bf16 != 0) {
        const uint16_t* src_b = reinterpret_cast<const uint16_t*>(pf_hc) + static_cast<size_t>(last_row) * 8192u;
        for (int i = tid; i < 8192; i += 256) {
            dst_hc[i] = f16_to_f32(src_b[i]) * 4.0f;
        }
    } else {
        const float* src_f = reinterpret_cast<const float*>(pf_hc) + static_cast<size_t>(last_row) * 8192u;
        for (int i = tid; i < 8192; i += 256) {
            dst_hc[i] = src_f[i];
        }
    }
    if (x_last_out != nullptr) {
        const float* src_x = pf_x + static_cast<size_t>(last_row) * 2048u;
        float* dst_x = x_last_out + static_cast<size_t>(s) * 2048u;
        for (int i = tid; i < 2048; i += 256) {
            dst_x[i] = src_x[i];
        }
    }
}

// P6b. Register-Resident Batched GDN Chunk Kernel (256x less GDDR7 traffic to ssm_state!).
// Grid: `(32, 2)` (32 V-heads x 2 halves of 64 rows = 64 CTAs), Block: `256` (8 warps, 8 rows/warp).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_gdn_chunk(
    const float* __restrict__ qkv_norm,    // [B, 8192]
    const float* __restrict__ a_in,        // [B, 32]
    const float* __restrict__ b_in,        // [B, 32]
    const uint16_t* __restrict__ a_log,    // [32] BF16
    const uint16_t* __restrict__ dt_bias,  // [32] BF16
    float* __restrict__ ssm_state,         // [32, 128, 128] FP32
    float* __restrict__ raw_out,           // [B, 4096]
    int B) {
    const int hv = blockIdx.x;
    const int half = blockIdx.y;
    const int hk = hv >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base = half * 64 + warp * 8;

    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float dtb = bf16_to_f32(dt_bias[hv]);

    float* s_head = ssm_state + static_cast<size_t>(hv) * 128 * 128;
    float4 sv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sv[i] = reinterpret_cast<const float4*>(s_head + (r_base + i) * 128)[lane];
    }

    for (int t = 0; t < B; ++t) {
        const float* row_t = qkv_norm + static_cast<size_t>(t) * 8192;
        const float4 q4 = reinterpret_cast<const float4*>(row_t + hk * 128)[lane];
        const float4 k4 = reinterpret_cast<const float4*>(row_t + 2048 + hk * 128)[lane];
        const float* v_t = row_t + 4096 + hv * 128;
        const float g_decay = ptx_exp(-al * softplus_f32(a_in[t * 32 + hv] + dtb));
        const float beta = sigmoid_f32(b_in[t * 32 + hv]);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 s = sv[i];
            s.x *= g_decay; s.y *= g_decay; s.z *= g_decay; s.w *= g_decay;
            const float pred = warp_sum(fmaf(s.x, k4.x, fmaf(s.y, k4.y, fmaf(s.z, k4.z, s.w * k4.w))));
            const float delta = (v_t[r_base + i] - pred) * beta;
            s.x = fmaf(delta, k4.x, s.x);
            s.y = fmaf(delta, k4.y, s.y);
            s.z = fmaf(delta, k4.z, s.z);
            s.w = fmaf(delta, k4.w, s.w);
            sv[i] = s;
            const float ov = warp_sum(fmaf(s.x, q4.x, fmaf(s.y, q4.y, fmaf(s.z, q4.z, s.w * q4.w))));
            if (lane == 0) raw_out[static_cast<size_t>(t) * 4096 + hv * 128 + (r_base + i)] = ov;
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<float4*>(s_head + (r_base + i) * 128)[lane] = sv[i];
    }
}

__device__ __forceinline__ void q4_wy_store_a_tri(float (&a_tri)[32][65], int r, int c, float val) {
    if (r > c) {
        if (r >= 32) a_tri[r - 32][c] = val;
        else a_tri[31 - r][63 - c] = val;
    }
}

__device__ __forceinline__ float q4_wy_load_a_tri(const float (&a_tri)[32][65], int r, int c) {
    return (r >= 32) ? a_tri[r - 32][c] : a_tri[31 - r][63 - c];
}

__device__ __forceinline__ float2 q4_unpack_f16x2(uint32_t u) {
    return make_float2(f16_to_f32(u & 0xFFFFu), f16_to_f32(u >> 16));
}

// P6b-WY1. Chunkwise-64 WY Tensor Core GDN Stage A (`2` CTAs/SM inside `64 KiB` carveout, `27.5 KiB` SMEM).
// Grid: `(32, n_chunks)`, Block: `128` (`4` warps; `Q` & `K` in `qkv_norm` are ALREADY L2-normalized!).
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_gdn_wy_prep_chunk64(
    const float* __restrict__ qkv_norm,         // [B, 8192] (Q `* 1/sqrt(128)`, K unit-norm, V raw SiLU)
    const float* __restrict__ a_in,             // [B, 32]
    const float* __restrict__ b_in,             // [B, 32]
    const uint16_t* __restrict__ a_log,         // [32] BF16
    const uint16_t* __restrict__ dt_bias,       // [32] BF16
    int32_t b_count,
    uint32_t* __restrict__ wy_u_f16,            // [n_chunks, 32, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* __restrict__ wy_w_f16,            // [n_chunks, 32, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* __restrict__ wy_qd_f16,           // [n_chunks, 32, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* __restrict__ wy_ket_f16,          // [n_chunks, 32, 128, 32] f16x2 (`K_end^T [128, 64]`)
    uint32_t* __restrict__ wy_m_f16,            // [n_chunks, 32, 64, 32] f16x2 (`M [64, 64]`)
    float* __restrict__ wy_gend_f32) {          // [n_chunks, 32] (`exp(G_{len-1})`)
    __shared__ union {
        uint32_t k[64][68];                     // 17,408 B
        float inv_t[64][65];                    // 16,640 B
        struct {
            uint32_t t16[64][36];               //  9,216 B
            uint32_t rhs_t[64][36];             //  9,216 B
        } tc_wu;
    } smem_main;
    __shared__ union {
        float a_tri[32][65];                    //  8,320 B
        uint32_t q_half[32][65];                //  8,320 B
    } smem_aux;
    __shared__ float smem_g_cum[64];
    __shared__ float smem_beta[64];

    const int vh = blockIdx.x;                  // 0..31
    const int kh = vh >> 1;                     // 0..15
    const int chunk_idx = blockIdx.y;
    const int t0 = chunk_idx * 64;
    const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
    const int tid = threadIdx.x;                // 0..127
    const int warp_id = tid >> 5;               // 0..3
    const int lane = tid & 31;
    if (len <= 0) return;

    const float al = ptx_exp(bf16_to_f32(a_log[vh]));
    const float dtb = bf16_to_f32(dt_bias[vh]);

    if (tid < 64) {
        float g = 0.0f, bt = 0.0f;
        if (tid < len) {
            const float a_raw = a_in[static_cast<size_t>(t0 + tid) * 32u + vh];
            const float b_raw = b_in[static_cast<size_t>(t0 + tid) * 32u + vh];
            g = -al * softplus_f32(a_raw + dtb);
            bt = sigmoid_f32(b_raw);
        }
        smem_g_cum[tid] = g;
        smem_beta[tid] = bt;
    }
    __syncthreads();

    if (tid == 0) {
        float run_g = 0.0f;
        for (int t = 0; t < 64; ++t) {
            run_g += smem_g_cum[t];
            smem_g_cum[t] = run_g;
        }
        wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh] = ptx_exp(smem_g_cum[len - 1]);
    }
    __syncthreads();

    const float g_end = smem_g_cum[len - 1];
    const size_t slot64 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
    const size_t slot32 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;

    // 1. Stage pre-normalized `K [64, 128]` into `smem_main.k`
    for (int r_base = 0; r_base < 64; r_base += 4) {
        const int r = r_base + warp_id;
        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < len) {
            const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
            kv4 = reinterpret_cast<const float4*>(row_qkv + 2048u + kh * 128)[lane];
        }
        smem_main.k[r][lane * 2 + 0] = q4_pack_f16x2(kv4.x, kv4.y);
        smem_main.k[r][lane * 2 + 1] = q4_pack_f16x2(kv4.z, kv4.w);
    }
    __syncthreads();

    // 2. Emit `K_end^T [128, 64]`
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

    // 3. Two-half `[32, 128]` `Q` staging + `wy_qd_f16` + Tensor Core `Q K^T -> M [64, 64]`
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    for (int half_q = 0; half_q < 2; ++half_q) {
        const int r_half_base = half_q * 32;
        for (int r_loc = warp_id; r_loc < 32; r_loc += 4) {
            const int r = r_half_base + r_loc;
            float4 qv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < len) {
                const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
                qv4 = reinterpret_cast<const float4*>(row_qkv + kh * 128)[lane];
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
            const int br = nt * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 8 + kp_off;
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    smem_aux.q_half[q_tile_loc + ar][k0],
                    smem_aux.q_half[q_tile_loc + ar + 8][k0],
                    smem_aux.q_half[q_tile_loc + ar][k0 + 4],
                    smem_aux.q_half[q_tile_loc + ar + 8][k0 + 4],
                    smem_main.k[br][k0], smem_main.k[br][k0 + 4]);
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

    // 4. Tensor Core `K K^T` -> folded strictly lower-triangular `smem_aux.a_tri [32, 65]`
    {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (row_base + 15 <= nt * 8) continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = nt * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 8 + kp_off;
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    smem_main.k[row_base + ar][k0],
                    smem_main.k[row_base + ar + 8][k0],
                    smem_main.k[row_base + ar][k0 + 4],
                    smem_main.k[row_base + ar + 8][k0 + 4],
                    smem_main.k[br][k0], smem_main.k[br][k0 + 4]);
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

    // 5a. Exact FP32 Column-Independent Inversion `T = (I + A)^{-1}` (`0` inner barriers!)
    if (tid < 64) {
        const int col = tid;
        for (int t = 0; t < 64; ++t) {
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

    // 5b. Tensor Core `W = T * K_beta` and `U = T * V_beta` (`[64, 64] x [64, 128]`)
    auto run_tc_wu = [&](bool is_u, uint32_t* dst_f16) {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0_half = d_half * 64;
            const int c0_lane = lane * 2;
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int tp = step * 4 + warp_id;
                const int r_even = tp * 2;
                const int r_odd = r_even + 1;
                float2 ve = make_float2(0.0f, 0.0f);
                float2 vo = make_float2(0.0f, 0.0f);
                if (r_even < len) {
                    const float* qkv_e = qkv_norm + static_cast<size_t>(t0 + r_even) * 8192u;
                    const float sc_e = is_u ? smem_beta[r_even] : (smem_beta[r_even] * ptx_exp(smem_g_cum[r_even]));
                    const float2 raw_e = *reinterpret_cast<const float2*>(
                        qkv_e + (is_u ? (4096u + vh * 128) : (2048u + kh * 128)) + d0_half + c0_lane);
                    ve = make_float2(raw_e.x * sc_e, raw_e.y * sc_e);
                }
                if (r_odd < len) {
                    const float* qkv_o = qkv_norm + static_cast<size_t>(t0 + r_odd) * 8192u;
                    const float sc_o = is_u ? smem_beta[r_odd] : (smem_beta[r_odd] * ptx_exp(smem_g_cum[r_odd]));
                    const float2 raw_o = *reinterpret_cast<const float2*>(
                        qkv_o + (is_u ? (4096u + vh * 128) : (2048u + kh * 128)) + d0_half + c0_lane);
                    vo = make_float2(raw_o.x * sc_o, raw_o.y * sc_o);
                }
                smem_main.tc_wu.rhs_t[c0_lane + 0][tp] = q4_pack_f16x2(ve.x, vo.x);
                smem_main.tc_wu.rhs_t[c0_lane + 1][tp] = q4_pack_f16x2(ve.y, vo.y);
            }
            __syncthreads();

            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks > warp_id) break;
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        acc[0], acc[1], acc[2], acc[3],
                        smem_main.tc_wu.t16[r0][k0],
                        smem_main.tc_wu.t16[r1][k0],
                        smem_main.tc_wu.t16[r0][k0 + 4],
                        smem_main.tc_wu.t16[r1][k0 + 4],
                        smem_main.tc_wu.rhs_t[br][k0],
                        smem_main.tc_wu.rhs_t[br][k0 + 4]);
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
}

// P6b-WY2. Chunkwise-64 WY Tensor Core GDN Stage B: Persistent Register-State Inter-Chunk Scan.
// Grid: `(64, 1)` (`vh = blockIdx.x >> 1` in `0..31`, `dv_half = blockIdx.x & 1`), Block: `128`.
// Transposes Qwen4's `[dv, dk]` `ssm_state` layout ONCE at entry/exit (`0` inner-loop state DRAM traffic!).
extern "C" __global__ void __launch_bounds__(128, 1) q4_pf_gdn_wy_scan_chunk64(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f16,
    const uint32_t* __restrict__ wy_qd_f16,
    const uint32_t* __restrict__ wy_ket_f16,
    const uint32_t* __restrict__ wy_m_f16,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state,              // [32, dv=128, dk=128]
    float* __restrict__ o_raw_batch) {          // [b_count, 4096]
    __shared__ union {
        uint32_t mat64x128[64][68];             // 17,408 B
        uint32_t ket[128][36];                  // 18,432 B
        uint32_t m64x64[64][36];                //  9,216 B
    } smem_a;
    __shared__ uint32_t smem_sb[4][16][68];     // 17,408 B (`35.0 KiB` total <= 48 KiB, `64 KiB` L1 intact!)

    const int vh = blockIdx.x >> 1;             // 0..31
    const int dv_half = blockIdx.x & 1;         // 0..1
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    const int dv_warp_base = dv_half * 64 + warp_id * 16;

    float* S_vh = ssm_state + static_cast<size_t>(vh) * 16384u;
    float s_acc[8][2][4];
    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;            // dk0
        const int r1 = r0 + 8;                  // dk1
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = dv_warp_base + nt * 8 + kp_off * 2; // dv0, dv1
            s_acc[mr][nt][0] = S_vh[(c0 + 0) * 128 + r0];
            s_acc[mr][nt][1] = S_vh[(c0 + 1) * 128 + r0];
            s_acc[mr][nt][2] = S_vh[(c0 + 0) * 128 + r1];
            s_acc[mr][nt][3] = S_vh[(c0 + 1) * 128 + r1];
        }
    }

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        const int t0 = chunk_idx * 64;
        const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        const size_t slot64 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
        const size_t slot32 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + kp_off * 2;
                const int col1 = col0 + 1;
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][0], 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][2], 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][3], 4);
                if ((ar & 1) == 0) {
                    const int dk_p0 = mr * 8 + (ar >> 1);
                    const int dk_p1 = dk_p0 + 4;
                    smem_sb[warp_id][col0][dk_p0] = q4_pack_f16x2(s_acc[mr][nt][0], p0);
                    smem_sb[warp_id][col1][dk_p0] = q4_pack_f16x2(s_acc[mr][nt][1], p1);
                    smem_sb[warp_id][col0][dk_p1] = q4_pack_f16x2(s_acc[mr][nt][2], p2);
                    smem_sb[warp_id][col1][dk_p1] = q4_pack_f16x2(s_acc[mr][nt][3], p3);
                }
            }
        }

        const uint4* w_src4 = reinterpret_cast<const uint4*>(wy_w_f16 + slot64);
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4;
            const int c4 = (i & 15) * 4;
            const uint4 v = w_src4[i];
            smem_a.mat64x128[r][c4 + 0] = v.x;
            smem_a.mat64x128[r][c4 + 1] = v.y;
            smem_a.mat64x128[r][c4 + 2] = v.z;
            smem_a.mat64x128[r][c4 + 3] = v.w;
        }
        __syncthreads();

        float delta_acc[4][2][4];
        const uint32_t* u_src = wy_u_f16 + slot64;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int pair_c = (dv_warp_base >> 1) + nt * 4 + kp_off;
                const float2 u0 = q4_unpack_f16x2(u_src[r0 * 64 + pair_c]);
                const float2 u1 = q4_unpack_f16x2(u_src[r1 * 64 + pair_c]);
                float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        ws[0], ws[1], ws[2], ws[3],
                        smem_a.mat64x128[r0][k0],
                        smem_a.mat64x128[r1][k0],
                        smem_a.mat64x128[r0][k0 + 4],
                        smem_a.mat64x128[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
                delta_acc[tm][nt][0] = (r0 < len) ? (u0.x - ws[0]) : 0.0f;
                delta_acc[tm][nt][1] = (r0 < len) ? (u0.y - ws[1]) : 0.0f;
                delta_acc[tm][nt][2] = (r1 < len) ? (u1.x - ws[2]) : 0.0f;
                delta_acc[tm][nt][3] = (r1 < len) ? (u1.y - ws[3]) : 0.0f;
            }
        }
        __syncthreads();

        const uint4* qd_src4 = reinterpret_cast<const uint4*>(wy_qd_f16 + slot64);
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4;
            const int c4 = (i & 15) * 4;
            const uint4 v = qd_src4[i];
            smem_a.mat64x128[r][c4 + 0] = v.x;
            smem_a.mat64x128[r][c4 + 1] = v.y;
            smem_a.mat64x128[r][c4 + 2] = v.z;
            smem_a.mat64x128[r][c4 + 3] = v.w;
        }
        __syncthreads();

        float o_acc[4][2][4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o_acc[tm][nt][0] = o_acc[tm][nt][1] = o_acc[tm][nt][2] = o_acc[tm][nt][3] = 0.0f;
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        o_acc[tm][nt][0], o_acc[tm][nt][1], o_acc[tm][nt][2], o_acc[tm][nt][3],
                        smem_a.mat64x128[r0][k0],
                        smem_a.mat64x128[r1][k0],
                        smem_a.mat64x128[r0][k0 + 4],
                        smem_a.mat64x128[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + kp_off * 2;
                const int col1 = col0 + 1;
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][0], 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][2], 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][3], 4);
                if ((ar & 1) == 0) {
                    const int tp0 = tm * 8 + (ar >> 1);
                    const int tp1 = tp0 + 4;
                    smem_sb[warp_id][col0][tp0] = q4_pack_f16x2(delta_acc[tm][nt][0], p0);
                    smem_sb[warp_id][col1][tp0] = q4_pack_f16x2(delta_acc[tm][nt][1], p1);
                    smem_sb[warp_id][col0][tp1] = q4_pack_f16x2(delta_acc[tm][nt][2], p2);
                    smem_sb[warp_id][col1][tp1] = q4_pack_f16x2(delta_acc[tm][nt][3], p3);
                }
            }
        }

        const uint4* m_src4 = reinterpret_cast<const uint4*>(wy_m_f16 + slot32);
        for (int i = tid; i < 64 * 8; i += 128) {
            const int r = i >> 3;
            const int c4 = (i & 7) * 4;
            const uint4 v = m_src4[i];
            smem_a.m64x64[r][c4 + 0] = v.x;
            smem_a.m64x64[r][c4 + 1] = v.y;
            smem_a.m64x64[r][c4 + 2] = v.z;
            smem_a.m64x64[r][c4 + 3] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks <= tm; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        o_acc[tm][nt][0], o_acc[tm][nt][1], o_acc[tm][nt][2], o_acc[tm][nt][3],
                        smem_a.m64x64[r0][k0],
                        smem_a.m64x64[r1][k0],
                        smem_a.m64x64[r0][k0 + 4],
                        smem_a.m64x64[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
                const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
                if (r0 < len) {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][nt][0], o_acc[tm][nt][1]);
                }
                if (r1 < len) {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][nt][2], o_acc[tm][nt][3]);
                }
            }
        }
        __syncthreads();

        const float g_end_exp = wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh];
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                s_acc[mr][nt][0] *= g_end_exp;
                s_acc[mr][nt][1] *= g_end_exp;
                s_acc[mr][nt][2] *= g_end_exp;
                s_acc[mr][nt][3] *= g_end_exp;
            }
        }

        const uint4* ket_src4 = reinterpret_cast<const uint4*>(wy_ket_f16 + slot64);
        for (int i = tid; i < 128 * 8; i += 128) {
            const int r = i >> 3;
            const int c4 = (i & 7) * 4;
            const uint4 v = ket_src4[i];
            smem_a.ket[r][c4 + 0] = v.x;
            smem_a.ket[r][c4 + 1] = v.y;
            smem_a.ket[r][c4 + 2] = v.z;
            smem_a.ket[r][c4 + 3] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int r0 = mr * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        s_acc[mr][nt][0], s_acc[mr][nt][1], s_acc[mr][nt][2], s_acc[mr][nt][3],
                        smem_a.ket[r0][k0],
                        smem_a.ket[r1][k0],
                        smem_a.ket[r0][k0 + 4],
                        smem_a.ket[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
            S_vh[(c0 + 0) * 128 + r0] = s_acc[mr][nt][0];
            S_vh[(c0 + 1) * 128 + r0] = s_acc[mr][nt][1];
            S_vh[(c0 + 0) * 128 + r1] = s_acc[mr][nt][2];
            S_vh[(c0 + 1) * 128 + r1] = s_acc[mr][nt][3];
        }
    }
}

// P6c. Batched GDN Output RMSNorm * sigmoid(z) (+ optional fused BF16 / Block-128 Quantized output). Grid: `(32, B)`, Block: `128`.
extern "C" __global__ void q4_pf_gdn_out_norm(
    const float* raw_out,                  // [B, 4096]
    const float* z_in,                     // [B, 4096]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ out_4096,          // [B, 4096] or nullptr
    uint16_t* __restrict__ out_bf16,       // [B, 4096] BF16 or nullptr
    uint32_t* __restrict__ out_q,          // [B, 1024] packed int8x4 / e4m3x4 or nullptr
    float* __restrict__ out_sc,            // [B, 32] block-128 scales or nullptr
    int quant_fmt) {                       // -1 = off, 0 = i8, 3 = fp8
    const int hv = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const size_t idx = static_cast<size_t>(t) * 4096 + hv * 128 + d;
    // Preload independent norm weight & z-gate before waiting on upstream GDN verify (`raw_out`, #742).
    const float nw = bf16_to_f32(norm_w[d]);
    const float z_gate = sigmoid_f32(z_in[idx]);
    q4_pdl_wait();
    const float o_val = raw_out[idx];
    float o2 = warp_sum(o_val * o_val);
    __shared__ float s_onorm[4];
    if ((d & 31) == 0) s_onorm[d >> 5] = o2;
    __syncthreads();
    const float o_inv = ptx_rsqrt_nr((s_onorm[0] + s_onorm[1] + s_onorm[2] + s_onorm[3]) * (1.0f / 128.0f) + 1e-6f);
    const float val = (o_val * o_inv * nw) * z_gate;
    if (out_4096) out_4096[idx] = val;
    const float val_hi = __shfl_down_sync(0xffffffffu, val, 1);
    if (out_bf16 && (d & 1) == 0) {
        *reinterpret_cast<uint32_t*>(out_bf16 + idx) = q4_pack_bf16x2(val, val_hi);
    }
    if (out_q != nullptr && quant_fmt >= 0) {
        float wmax = warp_max(fabsf(val));
        __syncthreads();
        if ((d & 31) == 0) s_onorm[d >> 5] = wmax;
        __syncthreads();
        const float amax = fmaxf(fmaxf(s_onorm[0], s_onorm[1]), fmaxf(s_onorm[2], s_onorm[3]));
        const float v1 = __shfl_down_sync(0xffffffffu, val, 1);
        const float v2 = __shfl_down_sync(0xffffffffu, val, 2);
        const float v3 = __shfl_down_sync(0xffffffffu, val, 3);
        if (quant_fmt == 3) {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (d == 0) out_sc[static_cast<size_t>(t) * 32u + hv] = sc;
            if ((d & 3) == 0) {
                out_q[static_cast<size_t>(t) * 1024u + hv * 32 + (d >> 2)] =
                    q4_pack_e4m3x4(val * inv, v1 * inv, v2 * inv, v3 * inv);
            }
        } else {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (d == 0) out_sc[static_cast<size_t>(t) * 32u + hv] = sc;
            if ((d & 3) == 0) {
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(val * inv)));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv)));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv)));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv)));
                out_q[static_cast<size_t>(t) * 1024u + hv * 32 + (d >> 2)] =
                    q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
    }
    q4_pdl_trigger();
}

// P7. Batched QSA Q/K RMSNorm + Partial RoPE + KV Cache Write. Grid: `(18, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_qsa_norm_rope_kv_write(
    const float* __restrict__ q_proj,      // [B, 8192]
    const float* __restrict__ k_proj,      // [B, 512]
    const float* __restrict__ v_proj,      // [B, 512]
    const uint16_t* __restrict__ q_norm_w, // [256]
    const uint16_t* __restrict__ k_norm_w, // [256]
    const float* __restrict__ inv_freq32,  // [32]
    float* __restrict__ q_out,             // [B, 4096]
    float* __restrict__ q_gate,            // [B, 4096]
    void* __restrict__ k_cache,            // [cap, 2, 256]
    void* __restrict__ v_cache,            // [cap, 2, 256]
    uint16_t* __restrict__ k_scales,       // [cap, 2] or nullptr
    uint16_t* __restrict__ v_scales,       // [cap, 2] or nullptr
    int start_pos,
    int kv_int8,
    int zero_centered) {
    q4_pdl_wait();
    const int d = threadIdx.x;
    const float zadd = zero_centered ? 1.0f : 0.0f;
    __shared__ float s_buf[256], s_red[8];

    // Issue #757 Lever 10C: 1-CTA/token fused mode (`gridDim.x == 1`, `gridDim.y == B`) computes
    // `ptx_sincos_rope` ONCE per token (`-94%` SFU calls), caches `q_norm_w`/`k_norm_w` in registers,
    // cuts CTA launches 18x, and preserves exact reduction order (`100% 0-ULP`!).
    if (gridDim.x == 1 && q_proj != nullptr) {
        const int t = blockIdx.y;
        const int pos = start_pos + t;
        float cos_r = 1.0f, sin_r = 0.0f;
        if (d < kQ4RopeD) {
            ptx_sincos_rope(pos, __ldg(&inv_freq32[d & 31]), &sin_r, &cos_r);
        }
        const float gw_q = bf16_to_f32(__ldg(&q_norm_w[d])) + zadd;
        const float* qp = q_proj + static_cast<size_t>(t) * 8192;
        float* qo_tok = q_out + static_cast<size_t>(t) * 4096;
        float* qg_tok = q_gate + static_cast<size_t>(t) * 4096;
        #pragma unroll 1
        for (int blk = 0; blk < kQ4QsaNQ; ++blk) {
            const float qv = qp[blk * 512 + d];
            const float gv = qp[blk * 512 + 256 + d];
            qg_tok[blk * 256 + d] = sigmoid_f32(gv);
            const float q2 = warp_sum(qv * qv);
            if ((d & 31) == 0) s_red[d >> 5] = q2;
            __syncthreads();
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
            const float qn = qv * inv * gw_q;
            if (d < kQ4RopeD) s_buf[d] = qn;
            __syncthreads();
            float out = qn;
            if (d < kQ4RopeD) {
                const int pair = d & 31;
                const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
                out = (d < 32) ? (x0 * cos_r - x1 * sin_r) : (x1 * cos_r + x0 * sin_r);
            }
            qo_tok[blk * 256 + d] = out;
        }
        const float gw_k = bf16_to_f32(__ldg(&k_norm_w[d])) + zadd;
        __shared__ float skm[8], svm[8];
        #pragma unroll 1
        for (int hkv = 0; hkv < kQ4QsaNKV; ++hkv) {
            const float kv = k_proj[static_cast<size_t>(t) * 512 + hkv * 256 + d];
            const float vv = v_proj[static_cast<size_t>(t) * 512 + hkv * 256 + d];
            const float k2 = warp_sum(kv * kv);
            if ((d & 31) == 0) s_red[d >> 5] = k2;
            __syncthreads();
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
            const float kn = kv * inv * gw_k;
            if (d < kQ4RopeD) s_buf[d] = kn;
            __syncthreads();
            float k_rot = kn;
            if (d < kQ4RopeD) {
                const int pair = d & 31;
                const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
                k_rot = (d < 32) ? (x0 * cos_r - x1 * sin_r) : (x1 * cos_r + x0 * sin_r);
            }
            const size_t dst_off = (static_cast<size_t>(pos) * kQ4QsaNKV + hkv) * 256 + d;
            if (kv_int8 == 0) {
                reinterpret_cast<uint16_t*>(k_cache)[dst_off] = f32_to_f16(k_rot);
                reinterpret_cast<uint16_t*>(v_cache)[dst_off] = f32_to_f16(vv);
            } else if (kv_int8 == 2) {
                const int lane = d & 31;
                const int grp = d >> 5;
                const float kmax = fmaxf(warp_max(fabsf(k_rot)), 1e-6f);
                const float vmax = fmaxf(warp_max(fabsf(vv)), 1e-6f);
                const float ks = kmax * (1.0f / 6.0f), vs = vmax * (1.0f / 6.0f);
                const float inv_ks = 6.0f * ptx_rcp_nr(kmax), inv_vs = 6.0f * ptx_rcp_nr(vmax);
                const size_t hs = static_cast<size_t>(pos) * kQ4QsaNKV + hkv;
                if (lane == 0) {
                    k_scales[hs * 8u + grp] = f32_to_f16(ks);
                    v_scales[hs * 8u + grp] = f32_to_f16(vs);
                }
                const uint32_t kn0 = q4_f32_to_e2m1_nibble(k_rot * inv_ks);
                const uint32_t vn0 = q4_f32_to_e2m1_nibble(vv * inv_vs);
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
                const float km = warp_max(fabsf(k_rot));
                const float vm = warp_max(fabsf(vv));
                if ((d & 31) == 0) { skm[d >> 5] = km; svm[d >> 5] = vm; }
                __syncthreads();
                float kmax = 1e-6f, vmax = 1e-6f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { kmax = fmaxf(kmax, skm[i]); vmax = fmaxf(vmax, svm[i]); }
                const float ks = kmax * (1.0f / 127.0f), vs = vmax * (1.0f / 127.0f);
                const float inv_ks = 127.0f * ptx_rcp_nr(kmax);
                const float inv_vs = 127.0f * ptx_rcp_nr(vmax);
                if (d == 0) {
                    k_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                    v_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
                }
                const int lane = d & 31;
                const uint32_t kb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_rot * inv_ks, -127.0f), 127.0f))));
                const uint32_t vb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv * inv_vs, -127.0f), 127.0f))));
                const uint32_t kb1 = __shfl_down_sync(0xffffffffu, kb0, 1);
                const uint32_t kb2 = __shfl_down_sync(0xffffffffu, kb0, 2);
                const uint32_t kb3 = __shfl_down_sync(0xffffffffu, kb0, 3);
                const uint32_t vb1 = __shfl_down_sync(0xffffffffu, vb0, 1);
                const uint32_t vb2 = __shfl_down_sync(0xffffffffu, vb0, 2);
                const uint32_t vb3 = __shfl_down_sync(0xffffffffu, vb0, 3);
                if ((lane & 3) == 0) {
                    reinterpret_cast<uint32_t*>(k_cache)[dst_off >> 2] = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                    reinterpret_cast<uint32_t*>(v_cache)[dst_off >> 2] = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
                }
            }
        }
        q4_pdl_trigger();
        return;
    }

    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = start_pos + t;

    if (q_proj != nullptr && blk < kQ4QsaNQ) {
        const float* qp = q_proj + static_cast<size_t>(t) * 8192;
        const float qv = qp[blk * 512 + d];
        const float gv = qp[blk * 512 + 256 + d];
        q_gate[static_cast<size_t>(t) * 4096 + blk * 256 + d] = sigmoid_f32(gv);
        float q2 = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = q2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(q_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = qv * inv * gw;
        __syncthreads();
        float out = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float c, s;
            ptx_sincos_rope(pos, inv_freq32[pair], &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[static_cast<size_t>(t) * 4096 + blk * 256 + d] = out;
    } else {
        const int hkv = (q_proj == nullptr) ? blk : (blk - kQ4QsaNQ);
        if (hkv >= kQ4QsaNKV) return;
        const float kv = k_proj[static_cast<size_t>(t) * 512 + hkv * 256 + d];
        const float vv = v_proj[static_cast<size_t>(t) * 512 + hkv * 256 + d];
        float k2 = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = k2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(k_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = kv * inv * gw;
        __syncthreads();
        float k_rot = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float c, s;
            ptx_sincos_rope(pos, inv_freq32[pair], &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            k_rot = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        const size_t dst_off = (static_cast<size_t>(pos) * kQ4QsaNKV + hkv) * 256 + d;
        if (kv_int8 == 0) {
            reinterpret_cast<uint16_t*>(k_cache)[dst_off] = f32_to_f16(k_rot);
            reinterpret_cast<uint16_t*>(v_cache)[dst_off] = f32_to_f16(vv);
        } else if (kv_int8 == 2) {
            const int lane = d & 31;
            const int grp = d >> 5;
            const float kmax = fmaxf(warp_max(fabsf(k_rot)), 1e-6f);
            const float vmax = fmaxf(warp_max(fabsf(vv)), 1e-6f);
            const float ks = kmax * (1.0f / 6.0f), vs = vmax * (1.0f / 6.0f);
            const float inv_ks = 6.0f * ptx_rcp_nr(kmax), inv_vs = 6.0f * ptx_rcp_nr(vmax);
            const size_t hs = static_cast<size_t>(pos) * kQ4QsaNKV + hkv;
            if (lane == 0) {
                k_scales[hs * 8u + grp] = f32_to_f16(ks);
                v_scales[hs * 8u + grp] = f32_to_f16(vs);
            }
            const uint32_t kn0 = q4_f32_to_e2m1_nibble(k_rot * inv_ks);
            const uint32_t vn0 = q4_f32_to_e2m1_nibble(vv * inv_vs);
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
            float km = warp_max(fabsf(k_rot));
            float vm = warp_max(fabsf(vv));
            __shared__ float skm[8], svm[8];
            if ((d & 31) == 0) { skm[d >> 5] = km; svm[d >> 5] = vm; }
            __syncthreads();
            float kmax = 1e-6f, vmax = 1e-6f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { kmax = fmaxf(kmax, skm[i]); vmax = fmaxf(vmax, svm[i]); }
            const float ks = kmax * (1.0f / 127.0f), vs = vmax * (1.0f / 127.0f);
            const float inv_ks = 127.0f * ptx_rcp_nr(kmax);
            const float inv_vs = 127.0f * ptx_rcp_nr(vmax);
            if (d == 0) {
                k_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                v_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
            }
            const int lane = d & 31;
            const uint32_t kb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_rot * inv_ks, -127.0f), 127.0f))));
            const uint32_t vb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv * inv_vs, -127.0f), 127.0f))));
            const uint32_t kb1 = __shfl_down_sync(0xffffffffu, kb0, 1);
            const uint32_t kb2 = __shfl_down_sync(0xffffffffu, kb0, 2);
            const uint32_t kb3 = __shfl_down_sync(0xffffffffu, kb0, 3);
            const uint32_t vb1 = __shfl_down_sync(0xffffffffu, vb0, 1);
            const uint32_t vb2 = __shfl_down_sync(0xffffffffu, vb0, 2);
            const uint32_t vb3 = __shfl_down_sync(0xffffffffu, vb0, 3);
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(k_cache)[dst_off >> 2] = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                reinterpret_cast<uint32_t*>(v_cache)[dst_off >> 2] = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        }
    }
}

// P8. 2-CTAs/SM Register-Q 4-Query x 8-Head (`BM=32, BN=32`) Blackwell FP16 Tensor Core GQA FlashAttention
// (`mma.m16n8k16`, Dense + Sparse QSA Top-512, `30,292 B = 29.58 KiB <= 31 KiB` SMEM -> `2 CTAs/SM` = `16 warps/SM`
// inside `64 KiB` carveout, preserving the full `64 KiB` L1 cache!).
// - Holds pre-scaled `Q * 0.0625f` in `q_reg[16][4]` registers (`0 B` sQ SMEM, `0` inner-loop sQ `LDS`!).
// - Partitions `BN = 32` KV columns across `dw = 0..3` (`8` cols/warp -> `0 B` `s_qk` partial-sum SMEM!).
// - 256-thread parallel bitmask union for `Top-512` sparse blocks (`<= 128K` tokens, 4-way merge fallback `> 128K`).
// Grid: `(2, ceil(B / 4))`, Block: `256` (8 warps: `qp = warp >> 2` in `0..1`, `dw = warp & 3` in `0..3`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_flash_attn(
    const float* __restrict__ q_in,              // [B, 4096]
    const float* __restrict__ q_gate,            // [B, 4096]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,                     // [B, 4096] or nullptr
    uint16_t* __restrict__ out_bf16,             // [B, 4096] BF16 or nullptr
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) { // nullptr or [B, 512]
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    kv_int8 &= 0xFF;
    const int hkv = blockIdx.x;                  // 0..1
    const int q_base = blockIdx.y * 4;           // 4 query tokens per CTA!
    const int tid = threadIdx.x;                 // 0..255
    const int warp = tid >> 5;                   // 0..7
    const int lane = tid & 31;
    const int qp = warp >> 2;                    // 0..1 (`q0,q1` vs `q2,q3`)
    const int dw = warp & 3;                     // 0..3 (`8` KV-cols in QK^T, `64` D-cols in PV)
    const int gid = lane >> 2;                   // 0..7 (`Q` head local index!)
    const int tid4 = lane & 3;                   // 0..3

    __shared__ union {
        uint32_t sK[32][132];                    // 16,896 B
        uint32_t sVt[256][16];                   // 16,384 B (XOR-swizzled: 0 bank conflicts!)
        uint32_t s_bmask[4][1024];               // 16,384 B (parallel sparse union up to 128K tokens!)
    } skv;
    __shared__ uint32_t sP[2][16][18];           //  2,304 B
    __shared__ float s_wmax[2][4][16];           //    512 B
    __shared__ float s_wsum[2][4][16];           //    512 B
    __shared__ uint32_t s_ublk[2052];            //  8,208 B (`(blk_id << 4) | mask4`)
    __shared__ int s_kv_tok[32];                 //    128 B
    __shared__ uint32_t s_kv_msk[32];            //    128 B
    __shared__ float s_ks[32], s_vs[32];         //    256 B (parallel INT8 scale preload!)
    __shared__ int s_wcnt[8];                    //     32 B
    __shared__ int s_nq[4], s_nbq[4];            //     32 B
    __shared__ int s_u_cnt;                      //      4 B -> Total = 30,292 B (`29.58 KiB` -> 2 CTAs/SM!)

    if (tid < 4) {
        const int nq = (q_base + tid < B) ? (start_pos + q_base + tid + 1) : 0;
        s_nq[tid] = nq;
        s_nbq[tid] = nq >> 2;
    }
    __syncthreads();

    const int max_seq = max(max(s_nq[0], s_nq[1]), max(s_nq[2], s_nq[3]));
    const int max_nb = (max_seq + 3) >> 2;
    const bool any_sparse = (sel_blocks_batch != nullptr)
        && ((s_nbq[0] > 512) || (s_nbq[1] > 512) || (s_nbq[2] > 512) || (s_nbq[3] > 512));

    if (any_sparse) {
        if (max_nb <= 32768) {
            const int words_needed = (max_nb + 31) >> 5;
            for (int w = tid; w < words_needed; w += 256) {
                skv.s_bmask[0][w] = 0u;
                skv.s_bmask[1][w] = 0u;
                skv.s_bmask[2][w] = 0u;
                skv.s_bmask[3][w] = 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                const int nq = s_nq[qs];
                const int nb = s_nbq[qs];
                if (nq <= 0) continue;
                if (nb <= 512) {
                    for (int w = tid; w < words_needed; w += 256) {
                        const int b_lo = w * 32;
                        uint32_t mw = 0u;
                        if (b_lo + 32 <= nb) mw = 0xFFFFFFFFu;
                        else if (b_lo < nb) mw = (1u << (nb - b_lo)) - 1u;
                        if ((nq & 3) != 0 && (nb >> 5) == w) mw |= (1u << (nb & 31));
                        skv.s_bmask[qs][w] = mw;
                    }
                } else {
                    const int32_t* sb = sel_blocks_batch + static_cast<size_t>(q_base + qs) * 512u;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int b_id = sb[p * 256 + tid];
                        if (b_id >= 0 && b_id < nb) {
                            atomicOr(&skv.s_bmask[qs][b_id >> 5], 1u << (b_id & 31));
                        }
                    }
                    if (tid == 0 && (nq & 3) != 0) {
                        atomicOr(&skv.s_bmask[qs][nb >> 5], 1u << (nb & 31));
                    }
                }
            }
            __syncthreads();

            int u_cur = 0;
            for (int base_w = 0; base_w < words_needed; base_w += 256) {
                const int w = base_w + tid;
                const uint32_t m0 = (w < words_needed) ? skv.s_bmask[0][w] : 0u;
                const uint32_t m1 = (w < words_needed) ? skv.s_bmask[1][w] : 0u;
                const uint32_t m2 = (w < words_needed) ? skv.s_bmask[2][w] : 0u;
                const uint32_t m3 = (w < words_needed) ? skv.s_bmask[3][w] : 0u;
                uint32_t uw = m0 | m1 | m2 | m3;
                const int my_cnt = __popc(uw);
                int pref = my_cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                    if (lane >= off) pref += v;
                }
                if (lane == 31) s_wcnt[warp] = pref;
                __syncthreads();
                if (warp == 0) {
                    int wc = (lane < 8) ? s_wcnt[lane] : 0;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        const int v = __shfl_up_sync(0xFFFFFFFFu, wc, off);
                        if (lane >= off) wc += v;
                    }
                    if (lane < 8) s_wcnt[lane] = wc;
                }
                __syncthreads();
                int out_idx = u_cur + ((warp > 0) ? s_wcnt[warp - 1] : 0) + pref - my_cnt;
                while (uw != 0u) {
                    const int bit = __ffs(uw) - 1;
                    uw &= (uw - 1u);
                    const uint32_t msk4 = (((m0 >> bit) & 1u) << 0)
                                        | (((m1 >> bit) & 1u) << 1)
                                        | (((m2 >> bit) & 1u) << 2)
                                        | (((m3 >> bit) & 1u) << 3);
                    s_ublk[out_idx++] = (static_cast<uint32_t>(w * 32 + bit) << 4) | msk4;
                }
                u_cur += s_wcnt[7];
                __syncthreads();
            }
            if (tid == 0) s_u_cnt = u_cur;
            __syncthreads();
        } else {
            if (tid == 0) {
                int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                const int n0s = s_nq[0], n1s = s_nq[1], n2s = s_nq[2], n3s = s_nq[3];
                const int ls0 = (n0s <= 0) ? 0 : (((s_nbq[0] > 512) ? 512 : s_nbq[0]) + (((n0s & 3) != 0) ? 1 : 0));
                const int ls1 = (n1s <= 0) ? 0 : (((s_nbq[1] > 512) ? 512 : s_nbq[1]) + (((n1s & 3) != 0) ? 1 : 0));
                const int ls2 = (n2s <= 0) ? 0 : (((s_nbq[2] > 512) ? 512 : s_nbq[2]) + (((n2s & 3) != 0) ? 1 : 0));
                const int ls3 = (n3s <= 0) ? 0 : (((s_nbq[3] > 512) ? 512 : s_nbq[3]) + (((n3s & 3) != 0) ? 1 : 0));
                auto peek_blk = [&](int qs, int p, int lsq) -> int {
                    if (p >= lsq) return 0x7fffffff;
                    const int nb = s_nbq[qs];
                    const int main_len = (nb > 512) ? 512 : nb;
                    if (p == main_len) return nb;
                    return (nb > 512) ? sel_blocks_batch[static_cast<size_t>(q_base + qs) * 512u + p] : p;
                };
                int u = 0;
                while (true) {
                    const int b0 = peek_blk(0, i0, ls0);
                    const int b1 = peek_blk(1, i1, ls1);
                    const int b2 = peek_blk(2, i2, ls2);
                    const int b3 = peek_blk(3, i3, ls3);
                    const int mn = min(min(b0, b1), min(b2, b3));
                    if (mn == 0x7fffffff) break;
                    uint32_t msk4 = 0u;
                    if (b0 == mn) { msk4 |= 1u; ++i0; if (peek_blk(0, i0, ls0) == mn) ++i0; }
                    if (b1 == mn) { msk4 |= 2u; ++i1; if (peek_blk(1, i1, ls1) == mn) ++i1; }
                    if (b2 == mn) { msk4 |= 4u; ++i2; if (peek_blk(2, i2, ls2) == mn) ++i2; }
                    if (b3 == mn) { msk4 |= 8u; ++i3; if (peek_blk(3, i3, ls3) == mn) ++i3; }
                    s_ublk[u++] = (static_cast<uint32_t>(mn) << 4) | msk4;
                }
                s_u_cnt = u;
            }
            __syncthreads();
        }
    }

    // Load pre-scaled `Q * 0.0625f` (`1 / sqrt(256)`) directly into `q_reg[16][4]` AFTER sparse setup!
    const int qt0 = q_base + qp * 2;
    const int qt1 = qt0 + 1;
    const int hq = hkv * 8 + gid;
    uint32_t q_reg[16][4];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int d_lo = ks * 16 + tid4 * 2;
        const int d_hi = d_lo + 8;
        if (qt0 < B) {
            const float* qp0 = q_in + static_cast<size_t>(qt0) * 4096u + hq * 256;
            const float2 f0 = *reinterpret_cast<const float2*>(qp0 + d_lo);
            const float2 f2 = *reinterpret_cast<const float2*>(qp0 + d_hi);
            q_reg[ks][0] = q4_pack_f16x2(f0.x * 0.0625f, f0.y * 0.0625f);
            q_reg[ks][2] = q4_pack_f16x2(f2.x * 0.0625f, f2.y * 0.0625f);
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][2] = 0u;
        }
        if (qt1 < B) {
            const float* qp1 = q_in + static_cast<size_t>(qt1) * 4096u + hq * 256;
            const float2 f1 = *reinterpret_cast<const float2*>(qp1 + d_lo);
            const float2 f3 = *reinterpret_cast<const float2*>(qp1 + d_hi);
            q_reg[ks][1] = q4_pack_f16x2(f1.x * 0.0625f, f1.y * 0.0625f);
            q_reg[ks][3] = q4_pack_f16x2(f3.x * 0.0625f, f3.y * 0.0625f);
        } else {
            q_reg[ks][1] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    float o_acc[8][4];
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        o_acc[id][0] = o_acc[id][1] = o_acc[id][2] = o_acc[id][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int n_tiles = any_sparse ? ((s_u_cnt + 7) >> 3) : ((max_seq + 31) >> 5);
    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tid < 32) {
            const int j = tid;
            const int n0s = s_nq[0], n1s = s_nq[1], n2s = s_nq[2], n3s = s_nq[3];
            if (!any_sparse) {
                const int t = tile * 32 + j;
                const uint32_t msk = ((t < n0s) ? 1u : 0u) | ((t < n1s) ? 2u : 0u)
                                   | ((t < n2s) ? 4u : 0u) | ((t < n3s) ? 8u : 0u);
                s_kv_tok[j] = t;
                s_kv_msk[j] = msk;
                if (kv_int8) {
                    const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                    s_ks[j] = (msk != 0u) ? f16_to_f32(k_scales[hs]) : 0.0f;
                    reinterpret_cast<uint32_t*>(s_vs)[j] =
                        (msk != 0u) ? (static_cast<uint32_t>(v_scales[hs]) * 0x00010001u) : 0u;
                }
            } else {
                const int ui = tile * 8 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = s_ublk[ui];
                    const int t = static_cast<int>(pk >> 4) * 4 + (j & 3);
                    const uint32_t bm = pk & 0xFu;
                    const uint32_t msk = (((bm & 1u) != 0u && t < n0s) ? 1u : 0u)
                                       | (((bm & 2u) != 0u && t < n1s) ? 2u : 0u)
                                       | (((bm & 4u) != 0u && t < n2s) ? 4u : 0u)
                                       | (((bm & 8u) != 0u && t < n3s) ? 8u : 0u);
                    s_kv_tok[j] = t;
                    s_kv_msk[j] = msk;
                    if (kv_int8) {
                        const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                        s_ks[j] = (msk != 0u) ? f16_to_f32(k_scales[hs]) : 0.0f;
                        reinterpret_cast<uint32_t*>(s_vs)[j] =
                            (msk != 0u) ? (static_cast<uint32_t>(v_scales[hs]) * 0x00010001u) : 0u;
                    }
                } else {
                    s_kv_tok[j] = 0;
                    s_kv_msk[j] = 0u;
                    if (kv_int8) {
                        s_ks[j] = 0.0f;
                        reinterpret_cast<uint32_t*>(s_vs)[j] = 0u;
                    }
                }
            }
        }
        __syncthreads();

        // 1. 128-bit coalesced load of 32 KV keys (`32` keys x `32` `uint4` = `1024` `uint4` across `256` threads = `4` `uint4`/thread!)
        if (!kv_int8) {
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int j = warp + s * 8;      // 0..31 (1 warp = 32 lanes = 32 uint4 = 256 FP16s!)
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                if (s_kv_msk[j] != 0u) {
                    const size_t hs = static_cast<size_t>(s_kv_tok[j]) * kQ4QsaNKV + hkv;
                    kv4 = reinterpret_cast<const uint4*>(k_cache)[hs * 32u + lane];
                }
                skv.sK[j][lane * 4 + 0] = kv4.x;
                skv.sK[j][lane * 4 + 1] = kv4.y;
                skv.sK[j][lane * 4 + 2] = kv4.z;
                skv.sK[j][lane * 4 + 3] = kv4.w;
            }
        } else {
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int j = warp + s * 8;      // 0..31 (1 warp = 32 lanes x `uint2` = 256 INT8s coalesced!)
                uint2 kw2 = make_uint2(0u, 0u);
                if (s_kv_msk[j] != 0u) {
                    const size_t hs = static_cast<size_t>(s_kv_tok[j]) * kQ4QsaNKV + hkv;
                    kw2 = reinterpret_cast<const uint2*>(k_cache)[hs * 32u + lane];
                }
                uint32_t k01, k23, k45, k67;
                q4_s8x4_to_f16x2x2(kw2.x, k01, k23);
                q4_s8x4_to_f16x2x2(kw2.y, k45, k67);
                skv.sK[j][lane * 4 + 0] = k01;
                skv.sK[j][lane * 4 + 1] = k23;
                skv.sK[j][lane * 4 + 2] = k45;
                skv.sK[j][lane * 4 + 3] = k67;
            }
        }
        __syncthreads();

        // 2. Tensor Core Q @ K^T (`dw` owns KV cols `dw*8 .. dw*8+7` over full `D = 256` -> 0 `s_qk` SMEM!)
        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int br_k = dw * 8 + gid;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int ko = ks * 8 + tid4;
            q4_mma_m16n8k16_f16(
                sp[0], sp[1], sp[2], sp[3],
                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                skv.sK[br_k][ko], skv.sK[br_k][ko + 4]);
        }
        if (kv_int8) {
            const float ks_c0 = s_ks[dw * 8 + tid4 * 2 + 0];
            const float ks_c1 = s_ks[dw * 8 + tid4 * 2 + 1];
            sp[0] *= ks_c0;
            sp[1] *= ks_c1;
            sp[2] *= ks_c0;
            sp[3] *= ks_c1;
        }
        const uint32_t m_c0 = s_kv_msk[dw * 8 + tid4 * 2 + 0];
        const uint32_t m_c1 = s_kv_msk[dw * 8 + tid4 * 2 + 1];
        const uint32_t qbit0 = 1u << (qp * 2);
        const uint32_t qbit1 = qbit0 << 1;
        sp[0] = ((m_c0 & qbit0) != 0u) ? sp[0] : -1e30f;
        sp[1] = ((m_c1 & qbit0) != 0u) ? sp[1] : -1e30f;
        sp[2] = ((m_c0 & qbit1) != 0u) ? sp[2] : -1e30f;
        sp[3] = ((m_c1 & qbit1) != 0u) ? sp[3] : -1e30f;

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
        __syncthreads();

        // 3. Online Softmax + Overlapped Load/Transpose of 32 KV Values into `skv.sVt[256][18]`!
        const float tm0 = fmaxf(fmaxf(s_wmax[qp][0][gid], s_wmax[qp][1][gid]),
                                fmaxf(s_wmax[qp][2][gid], s_wmax[qp][3][gid]));
        const float tm1 = fmaxf(fmaxf(s_wmax[qp][0][gid + 8], s_wmax[qp][1][gid + 8]),
                                fmaxf(s_wmax[qp][2][gid + 8], s_wmax[qp][3][gid + 8]));
        float mn0, mn1, eo0, eo1, p0, p1, p2, p3;
        if (!int_base2_max) {
            mn0 = fmaxf(m0, tm0);
            mn1 = fmaxf(m1, tm1);
            eo0 = (m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0);
            eo1 = (m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1);
            p0 = (sp[0] <= -1e29f) ? 0.0f : ptx_exp(sp[0] - mn0);
            p1 = (sp[1] <= -1e29f) ? 0.0f : ptx_exp(sp[1] - mn0);
            p2 = (sp[2] <= -1e29f) ? 0.0f : ptx_exp(sp[2] - mn1);
            p3 = (sp[3] <= -1e29f) ? 0.0f : ptx_exp(sp[3] - mn1);
        } else {
            const float t0c = q4_int_base2_ceil(tm0 * kQ4Log2E);
            const float t1c = q4_int_base2_ceil(tm1 * kQ4Log2E);
            mn0 = fmaxf(m0, t0c);
            mn1 = fmaxf(m1, t1c);
            eo0 = q4_int_base2_rescale(m0, mn0);
            eo1 = q4_int_base2_rescale(m1, mn1);
            p0 = (sp[0] <= -1e29f) ? 0.0f : ptx_exp2(sp[0] * kQ4Log2E - mn0);
            p1 = (sp[1] <= -1e29f) ? 0.0f : ptx_exp2(sp[1] * kQ4Log2E - mn0);
            p2 = (sp[2] <= -1e29f) ? 0.0f : ptx_exp2(sp[2] * kQ4Log2E - mn1);
            p3 = (sp[3] <= -1e29f) ? 0.0f : ptx_exp2(sp[3] * kQ4Log2E - mn1);
        }
        #pragma unroll
        for (int id = 0; id < 8; ++id) {
            o_acc[id][0] *= eo0;
            o_acc[id][1] *= eo0;
            o_acc[id][2] *= eo1;
            o_acc[id][3] *= eo1;
        }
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

        // Coalesced `uint32_t` V-cache load + 2x2 transpose (`STACK: 0`, `0-ULP`!):
        #pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            const int jp_w = s * 8 + warp;
            const int j0 = jp_w * 2;
            const bool ok0 = (s_kv_msk[j0] != 0u);
            const bool ok1 = (s_kv_msk[j0 + 1] != 0u);
            const size_t hs0 = ok0 ? (static_cast<size_t>(s_kv_tok[j0]) * kQ4QsaNKV + hkv) : 0u;
            const size_t hs1 = ok1 ? (static_cast<size_t>(s_kv_tok[j0 + 1]) * kQ4QsaNKV + hkv) : 0u;
            if (!kv_int8) {
                #pragma unroll 1
                for (int qd = 0; qd < 4; ++qd) {
                    const uint32_t v0 = ok0 ? reinterpret_cast<const uint32_t*>(v_cache)[hs0 * 128u + qd * 32u + lane] : 0u;
                    const uint32_t v1 = ok1 ? reinterpret_cast<const uint32_t*>(v_cache)[hs1 * 128u + qd * 32u + lane] : 0u;
                    const int d_base = qd * 64 + lane * 2;
                    const int swz = jp_w ^ (lane & 15);
                    skv.sVt[d_base + 0][swz] = (v0 & 0xFFFFu) | (v1 << 16);
                    skv.sVt[d_base + 1][swz] = (v0 >> 16)     | (v1 & 0xFFFF0000u);
                }
            } else {
                const uint32_t vs_h2_0 = reinterpret_cast<const uint32_t*>(s_vs)[j0];
                const uint32_t vs_h2_1 = reinterpret_cast<const uint32_t*>(s_vs)[j0 + 1];
                #pragma unroll 1
                for (int qd = 0; qd < 2; ++qd) {
                    const uint32_t vw0 = ok0 ? reinterpret_cast<const uint32_t*>(v_cache)[hs0 * 64u + qd * 32u + lane] : 0u;
                    const uint32_t vw1 = ok1 ? reinterpret_cast<const uint32_t*>(v_cache)[hs1 * 64u + qd * 32u + lane] : 0u;
                    const int d_base = qd * 128 + lane * 4;
                    uint32_t h0_lo, h0_hi, h1_lo, h1_hi;
                    q4_s8x4_to_f16x2x2(vw0, h0_lo, h0_hi);
                    q4_s8x4_to_f16x2x2(vw1, h1_lo, h1_hi);
                    const uint32_t a0 = q4_mul_f16x2(h0_lo, vs_h2_0);
                    const uint32_t b0 = q4_mul_f16x2(h1_lo, vs_h2_1);
                    const uint32_t a1 = q4_mul_f16x2(h0_hi, vs_h2_0);
                    const uint32_t b1 = q4_mul_f16x2(h1_hi, vs_h2_1);
                    const int swz0 = jp_w ^ ((d_base >> 1) & 15);
                    skv.sVt[d_base + 0][swz0] = (a0 & 0xFFFFu) | (b0 << 16);
                    skv.sVt[d_base + 1][swz0] = (a0 >> 16)     | (b0 & 0xFFFF0000u);
                    const int swz1 = jp_w ^ (((d_base + 2) >> 1) & 15);
                    skv.sVt[d_base + 2][swz1] = (a1 & 0xFFFFu) | (b1 << 16);
                    skv.sVt[d_base + 3][swz1] = (a1 >> 16)     | (b1 & 0xFFFF0000u);
                }
            }
        }
        __syncthreads();

        const float bl0 = (s_wsum[qp][0][gid] + s_wsum[qp][1][gid]) + (s_wsum[qp][2][gid] + s_wsum[qp][3][gid]);
        const float bl1 = (s_wsum[qp][0][gid + 8] + s_wsum[qp][1][gid + 8]) + (s_wsum[qp][2][gid + 8] + s_wsum[qp][3][gid + 8]);
        l0 = fmaf(l0, eo0, bl0);
        l1 = fmaf(l1, eo1, bl1);
        m0 = mn0;
        m1 = mn1;

        // 4. Tensor Core O += P @ V (`ks = 0..1` over 32 KV tokens, `id = 0..7` over `dw*64 .. dw*64+63`)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kp0 = ks * 8 + tid4;
            const uint32_t pr0 = sP[qp][gid][kp0];
            const uint32_t pr1 = sP[qp][gid + 8][kp0];
            const uint32_t pr2 = sP[qp][gid][kp0 + 4];
            const uint32_t pr3 = sP[qp][gid + 8][kp0 + 4];
            #pragma unroll
            for (int id = 0; id < 8; ++id) {
                const int rn = dw * 64 + id * 8 + gid;
                const int r_swz = (rn >> 1) & 15;
                q4_mma_m16n8k16_f16(
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                    pr0, pr1, pr2, pr3,
                    skv.sVt[rn][kp0 ^ r_swz], skv.sVt[rn][(kp0 + 4) ^ r_swz]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        const int d0 = dw * 64 + id * 8 + tid4 * 2;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float2 g0 = *reinterpret_cast<const float2*>(q_gate + off0);
            const float y0 = (o_acc[id][0] * inv_l0) * g0.x;
            const float y1 = (o_acc[id][1] * inv_l0) * g0.y;
            if (out) *reinterpret_cast<float2*>(out + off0) = make_float2(y0, y1);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off0) = q4_pack_bf16x2(y0, y1);
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float2 g1 = *reinterpret_cast<const float2*>(q_gate + off1);
            const float y2 = (o_acc[id][2] * inv_l1) * g1.x;
            const float y3 = (o_acc[id][3] * inv_l1) * g1.y;
            if (out) *reinterpret_cast<float2*>(out + off1) = make_float2(y2, y3);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off1) = q4_pack_bf16x2(y2, y3);
        }
    }
}

// Long-Context (`start_pos >= 4096`) 2-Query/CTA Sparse FlashAttention (`q4_pf_qsa_flash_attn_2q`):
// Unions only `2` adjacent `Top-512` sparse block sets (`m0 | m1` <= 1,026 blocks instead of 4-way ~1,350 blocks),
// slashing redundant masked KV tile loads at `16K–128K` by ~38–45% while preserving `16 warps/SM` (`128 x 4`, `22.7 KiB` SMEM).
// Grid: `(2, ceil(B / 2))`, Block: `128` (`4` warps: `dw = warp` in `0..3`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_flash_attn_2q(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) {
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    kv_int8 &= 0xFF;
    const int hkv = blockIdx.x;
    const int q_base = blockIdx.y * 2;
    const int tid = threadIdx.x;       // 0..127
    const int warp = tid >> 5;         // 0..3 (`== dw`)
    const int lane = tid & 31;
    const int dw = warp;               // 0..3
    const int gid = lane >> 2;         // 0..7
    const int tid4 = lane & 3;         // 0..3

    __shared__ union {
        uint32_t sK[32][132];          // 16,896 B
        uint32_t sVt[256][16];         // 16,384 B
        uint32_t s_bmask[2][1024];     //  8,192 B
    } skv;
    __shared__ uint32_t sP[16][18];    //  1,152 B
    __shared__ float s_wmax[4][16];    //    256 B
    __shared__ float s_wsum[4][16];    //    256 B
    __shared__ uint32_t s_ublk[1028];  //  4,112 B
    __shared__ int s_kv_tok[32];       //    128 B
    __shared__ uint32_t s_kv_msk[32];  //    128 B
    __shared__ float s_ks[32], s_vs[32]; //  256 B
    __shared__ int s_wcnt[4];          //     16 B
    __shared__ int s_nq[2], s_nbq[2];  //     16 B
    __shared__ int s_u_cnt;            //      4 B -> Total = 23,220 B (`22.68 KiB` -> 4 CTAs/SM!)

    if (tid < 2) {
        const int nq = (q_base + tid < B) ? (start_pos + q_base + tid + 1) : 0;
        s_nq[tid] = nq;
        s_nbq[tid] = nq >> 2;
    }
    __syncthreads();

    const int max_seq = max(s_nq[0], s_nq[1]);
    const int max_nb = (max_seq + 3) >> 2;
    const bool any_sparse = (sel_blocks_batch != nullptr)
        && ((s_nbq[0] > 512) || (s_nbq[1] > 512));

    if (any_sparse) {
        if (max_nb <= 32768) {
            const int words_needed = (max_nb + 31) >> 5;
            for (int w = tid; w < words_needed; w += 128) {
                skv.s_bmask[0][w] = 0u;
                skv.s_bmask[1][w] = 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int qs = 0; qs < 2; ++qs) {
                const int nq = s_nq[qs];
                const int nb = s_nbq[qs];
                if (nq <= 0) continue;
                if (nb <= 512) {
                    for (int w = tid; w < words_needed; w += 128) {
                        const int b_lo = w * 32;
                        uint32_t mw = 0u;
                        if (b_lo + 32 <= nb) mw = 0xFFFFFFFFu;
                        else if (b_lo < nb) mw = (1u << (nb - b_lo)) - 1u;
                        if ((nq & 3) != 0 && (nb >> 5) == w) mw |= (1u << (nb & 31));
                        skv.s_bmask[qs][w] = mw;
                    }
                } else {
                    const int32_t* sb = sel_blocks_batch + static_cast<size_t>(q_base + qs) * 512u;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int b_id = sb[p * 128 + tid];
                        if (b_id >= 0 && b_id < nb) {
                            atomicOr(&skv.s_bmask[qs][b_id >> 5], 1u << (b_id & 31));
                        }
                    }
                    if (tid == 0 && (nq & 3) != 0) {
                        atomicOr(&skv.s_bmask[qs][nb >> 5], 1u << (nb & 31));
                    }
                }
            }
            __syncthreads();

            int u_cur = 0;
            for (int base_w = 0; base_w < words_needed; base_w += 128) {
                const int w = base_w + tid;
                const uint32_t m0 = (w < words_needed) ? skv.s_bmask[0][w] : 0u;
                const uint32_t m1 = (w < words_needed) ? skv.s_bmask[1][w] : 0u;
                uint32_t uw = m0 | m1;
                const int my_cnt = __popc(uw);
                int pref = my_cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                    if (lane >= off) pref += v;
                }
                if (lane == 31) s_wcnt[warp] = pref;
                __syncthreads();
                if (warp == 0) {
                    int wc = (lane < 4) ? s_wcnt[lane] : 0;
                    #pragma unroll
                    for (int off = 1; off < 4; off <<= 1) {
                        const int v = __shfl_up_sync(0xFFFFFFFFu, wc, off);
                        if (lane >= off) wc += v;
                    }
                    if (lane < 4) s_wcnt[lane] = wc;
                }
                __syncthreads();
                int out_idx = u_cur + ((warp > 0) ? s_wcnt[warp - 1] : 0) + pref - my_cnt;
                while (uw != 0u) {
                    const int bit = __ffs(uw) - 1;
                    uw &= (uw - 1u);
                    const uint32_t msk2 = (((m0 >> bit) & 1u) << 0)
                                        | (((m1 >> bit) & 1u) << 1);
                    s_ublk[out_idx++] = (static_cast<uint32_t>(w * 32 + bit) << 4) | msk2;
                }
                u_cur += s_wcnt[3];
                __syncthreads();
            }
            if (tid == 0) s_u_cnt = u_cur;
            __syncthreads();
        } else {
            if (tid == 0) {
                int i0 = 0, i1 = 0;
                const int n0s = s_nq[0], n1s = s_nq[1];
                const int ls0 = (n0s <= 0) ? 0 : (((s_nbq[0] > 512) ? 512 : s_nbq[0]) + (((n0s & 3) != 0) ? 1 : 0));
                const int ls1 = (n1s <= 0) ? 0 : (((s_nbq[1] > 512) ? 512 : s_nbq[1]) + (((n1s & 3) != 0) ? 1 : 0));
                auto peek_blk = [&](int qs, int p, int lsq) -> int {
                    if (p >= lsq) return 0x7fffffff;
                    const int nb = s_nbq[qs];
                    const int main_len = (nb > 512) ? 512 : nb;
                    if (p == main_len) return nb;
                    return (nb > 512) ? sel_blocks_batch[static_cast<size_t>(q_base + qs) * 512u + p] : p;
                };
                int u = 0;
                while (true) {
                    const int b0 = peek_blk(0, i0, ls0);
                    const int b1 = peek_blk(1, i1, ls1);
                    const int mn = min(b0, b1);
                    if (mn == 0x7fffffff) break;
                    uint32_t msk2 = 0u;
                    if (b0 == mn) { msk2 |= 1u; ++i0; if (peek_blk(0, i0, ls0) == mn) ++i0; }
                    if (b1 == mn) { msk2 |= 2u; ++i1; if (peek_blk(1, i1, ls1) == mn) ++i1; }
                    s_ublk[u++] = (static_cast<uint32_t>(mn) << 4) | msk2;
                }
                s_u_cnt = u;
            }
            __syncthreads();
        }
    }

    const int qt0 = q_base;
    const int qt1 = q_base + 1;
    const int hq = hkv * 8 + gid;
    uint32_t q_reg[16][4];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int d_lo = ks * 16 + tid4 * 2;
        const int d_hi = d_lo + 8;
        if (qt0 < B) {
            const float* qp0 = q_in + static_cast<size_t>(qt0) * 4096u + hq * 256;
            const float2 f0 = *reinterpret_cast<const float2*>(qp0 + d_lo);
            const float2 f2 = *reinterpret_cast<const float2*>(qp0 + d_hi);
            q_reg[ks][0] = q4_pack_f16x2(f0.x * 0.0625f, f0.y * 0.0625f);
            q_reg[ks][2] = q4_pack_f16x2(f2.x * 0.0625f, f2.y * 0.0625f);
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][2] = 0u;
        }
        if (qt1 < B) {
            const float* qp1 = q_in + static_cast<size_t>(qt1) * 4096u + hq * 256;
            const float2 f1 = *reinterpret_cast<const float2*>(qp1 + d_lo);
            const float2 f3 = *reinterpret_cast<const float2*>(qp1 + d_hi);
            q_reg[ks][1] = q4_pack_f16x2(f1.x * 0.0625f, f1.y * 0.0625f);
            q_reg[ks][3] = q4_pack_f16x2(f3.x * 0.0625f, f3.y * 0.0625f);
        } else {
            q_reg[ks][1] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    float o_acc[8][4];
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        o_acc[id][0] = o_acc[id][1] = o_acc[id][2] = o_acc[id][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int n_tiles = any_sparse ? ((s_u_cnt + 7) >> 3) : ((max_seq + 31) >> 5);
    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tid < 32) {
            const int j = tid;
            const int n0s = s_nq[0], n1s = s_nq[1];
            if (!any_sparse) {
                const int t = tile * 32 + j;
                const uint32_t msk = ((t < n0s) ? 1u : 0u) | ((t < n1s) ? 2u : 0u);
                s_kv_tok[j] = t;
                s_kv_msk[j] = msk;
                if (kv_int8) {
                    const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                    s_ks[j] = (msk != 0u) ? f16_to_f32(k_scales[hs]) : 0.0f;
                    reinterpret_cast<uint32_t*>(s_vs)[j] =
                        (msk != 0u) ? (static_cast<uint32_t>(v_scales[hs]) * 0x00010001u) : 0u;
                }
            } else {
                const int ui = tile * 8 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = s_ublk[ui];
                    const int t = static_cast<int>(pk >> 4) * 4 + (j & 3);
                    const uint32_t bm = pk & 0x3u;
                    const uint32_t msk = (((bm & 1u) != 0u && t < n0s) ? 1u : 0u)
                                       | (((bm & 2u) != 0u && t < n1s) ? 2u : 0u);
                    s_kv_tok[j] = t;
                    s_kv_msk[j] = msk;
                    if (kv_int8) {
                        const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                        s_ks[j] = (msk != 0u) ? f16_to_f32(k_scales[hs]) : 0.0f;
                        reinterpret_cast<uint32_t*>(s_vs)[j] =
                            (msk != 0u) ? (static_cast<uint32_t>(v_scales[hs]) * 0x00010001u) : 0u;
                    }
                } else {
                    s_kv_tok[j] = 0;
                    s_kv_msk[j] = 0u;
                    if (kv_int8) {
                        s_ks[j] = 0.0f;
                        reinterpret_cast<uint32_t*>(s_vs)[j] = 0u;
                    }
                }
            }
        }
        __syncthreads();

        if (!kv_int8) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int j = warp + s * 4;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                if (s_kv_msk[j] != 0u) {
                    const size_t hs = static_cast<size_t>(s_kv_tok[j]) * kQ4QsaNKV + hkv;
                    kv4 = reinterpret_cast<const uint4*>(k_cache)[hs * 32u + lane];
                }
                skv.sK[j][lane * 4 + 0] = kv4.x;
                skv.sK[j][lane * 4 + 1] = kv4.y;
                skv.sK[j][lane * 4 + 2] = kv4.z;
                skv.sK[j][lane * 4 + 3] = kv4.w;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int j = warp + s * 4;
                uint2 kw2 = make_uint2(0u, 0u);
                if (s_kv_msk[j] != 0u) {
                    const size_t hs = static_cast<size_t>(s_kv_tok[j]) * kQ4QsaNKV + hkv;
                    kw2 = reinterpret_cast<const uint2*>(k_cache)[hs * 32u + lane];
                }
                uint32_t k01, k23, k45, k67;
                q4_s8x4_to_f16x2x2(kw2.x, k01, k23);
                q4_s8x4_to_f16x2x2(kw2.y, k45, k67);
                skv.sK[j][lane * 4 + 0] = k01;
                skv.sK[j][lane * 4 + 1] = k23;
                skv.sK[j][lane * 4 + 2] = k45;
                skv.sK[j][lane * 4 + 3] = k67;
            }
        }
        __syncthreads();

        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int br_k = dw * 8 + gid;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int ko = ks * 8 + tid4;
            q4_mma_m16n8k16_f16(
                sp[0], sp[1], sp[2], sp[3],
                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                skv.sK[br_k][ko], skv.sK[br_k][ko + 4]);
        }
        if (kv_int8) {
            const float ks_c0 = s_ks[dw * 8 + tid4 * 2 + 0];
            const float ks_c1 = s_ks[dw * 8 + tid4 * 2 + 1];
            sp[0] *= ks_c0;
            sp[1] *= ks_c1;
            sp[2] *= ks_c0;
            sp[3] *= ks_c1;
        }
        const uint32_t m_c0 = s_kv_msk[dw * 8 + tid4 * 2 + 0];
        const uint32_t m_c1 = s_kv_msk[dw * 8 + tid4 * 2 + 1];
        sp[0] = ((m_c0 & 1u) != 0u) ? sp[0] : -1e30f;
        sp[1] = ((m_c1 & 1u) != 0u) ? sp[1] : -1e30f;
        sp[2] = ((m_c0 & 2u) != 0u) ? sp[2] : -1e30f;
        sp[3] = ((m_c1 & 2u) != 0u) ? sp[3] : -1e30f;

        float rm0 = fmaxf(sp[0], sp[1]);
        float rm1 = fmaxf(sp[2], sp[3]);
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (tid4 == 0) {
            s_wmax[dw][gid] = rm0;
            s_wmax[dw][gid + 8] = rm1;
        }
        __syncthreads();

        const float tm0 = fmaxf(fmaxf(s_wmax[0][gid], s_wmax[1][gid]),
                                fmaxf(s_wmax[2][gid], s_wmax[3][gid]));
        const float tm1 = fmaxf(fmaxf(s_wmax[0][gid + 8], s_wmax[1][gid + 8]),
                                fmaxf(s_wmax[2][gid + 8], s_wmax[3][gid + 8]));
        float mn0, mn1, eo0, eo1, p0, p1, p2, p3;
        if (!int_base2_max) {
            mn0 = fmaxf(m0, tm0);
            mn1 = fmaxf(m1, tm1);
            eo0 = (m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0);
            eo1 = (m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1);
            p0 = (sp[0] <= -1e29f) ? 0.0f : ptx_exp(sp[0] - mn0);
            p1 = (sp[1] <= -1e29f) ? 0.0f : ptx_exp(sp[1] - mn0);
            p2 = (sp[2] <= -1e29f) ? 0.0f : ptx_exp(sp[2] - mn1);
            p3 = (sp[3] <= -1e29f) ? 0.0f : ptx_exp(sp[3] - mn1);
        } else {
            const float t0c = q4_int_base2_ceil(tm0 * kQ4Log2E);
            const float t1c = q4_int_base2_ceil(tm1 * kQ4Log2E);
            mn0 = fmaxf(m0, t0c);
            mn1 = fmaxf(m1, t1c);
            eo0 = q4_int_base2_rescale(m0, mn0);
            eo1 = q4_int_base2_rescale(m1, mn1);
            p0 = (sp[0] <= -1e29f) ? 0.0f : ptx_exp2(sp[0] * kQ4Log2E - mn0);
            p1 = (sp[1] <= -1e29f) ? 0.0f : ptx_exp2(sp[1] * kQ4Log2E - mn0);
            p2 = (sp[2] <= -1e29f) ? 0.0f : ptx_exp2(sp[2] * kQ4Log2E - mn1);
            p3 = (sp[3] <= -1e29f) ? 0.0f : ptx_exp2(sp[3] * kQ4Log2E - mn1);
        }
        #pragma unroll
        for (int id = 0; id < 8; ++id) {
            o_acc[id][0] *= eo0;
            o_acc[id][1] *= eo0;
            o_acc[id][2] *= eo1;
            o_acc[id][3] *= eo1;
        }
        sP[gid][dw * 4 + tid4]     = q4_pack_f16x2(p0, p1);
        sP[gid + 8][dw * 4 + tid4] = q4_pack_f16x2(p2, p3);

        float rsum0 = p0 + p1;
        float rsum1 = p2 + p3;
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        if (tid4 == 0) {
            s_wsum[dw][gid] = rsum0;
            s_wsum[dw][gid + 8] = rsum1;
        }

        if (!kv_int8) {
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int jp_w = s * 4 + warp;
                const int j0 = jp_w * 2;
                const bool ok0 = (s_kv_msk[j0] != 0u);
                const bool ok1 = (s_kv_msk[j0 + 1] != 0u);
                const size_t hs0 = ok0 ? (static_cast<size_t>(s_kv_tok[j0]) * kQ4QsaNKV + hkv) : 0u;
                const size_t hs1 = ok1 ? (static_cast<size_t>(s_kv_tok[j0 + 1]) * kQ4QsaNKV + hkv) : 0u;
                #pragma unroll 1
                for (int qd = 0; qd < 2; ++qd) {
                    const uint2 v0 = ok0 ? reinterpret_cast<const uint2*>(v_cache)[hs0 * 64u + qd * 32u + lane] : make_uint2(0u, 0u);
                    const uint2 v1 = ok1 ? reinterpret_cast<const uint2*>(v_cache)[hs1 * 64u + qd * 32u + lane] : make_uint2(0u, 0u);
                    const int d_base = qd * 128 + lane * 4;
                    const int sw0 = jp_w ^ ((lane * 2 + 0) & 15);
                    const int sw1 = jp_w ^ ((lane * 2 + 1) & 15);
                    skv.sVt[d_base + 0][sw0] = (v0.x & 0xFFFFu) | (v1.x << 16);
                    skv.sVt[d_base + 1][sw0] = (v0.x >> 16)     | (v1.x & 0xFFFF0000u);
                    skv.sVt[d_base + 2][sw1] = (v0.y & 0xFFFFu) | (v1.y << 16);
                    skv.sVt[d_base + 3][sw1] = (v0.y >> 16)     | (v1.y & 0xFFFF0000u);
                }
            }
        } else {
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int jp_w = s * 4 + warp;
                const int j0 = jp_w * 2;
                const bool ok0 = (s_kv_msk[j0] != 0u);
                const bool ok1 = (s_kv_msk[j0 + 1] != 0u);
                const uint32_t vs_h2_0 = reinterpret_cast<const uint32_t*>(s_vs)[j0];
                const uint32_t vs_h2_1 = reinterpret_cast<const uint32_t*>(s_vs)[j0 + 1];
                const uint2 vw0 = ok0
                    ? reinterpret_cast<const uint2*>(v_cache)[(static_cast<size_t>(s_kv_tok[j0]) * kQ4QsaNKV + hkv) * 32u + lane]
                    : make_uint2(0u, 0u);
                const uint2 vw1 = ok1
                    ? reinterpret_cast<const uint2*>(v_cache)[(static_cast<size_t>(s_kv_tok[j0 + 1]) * kQ4QsaNKV + hkv) * 32u + lane]
                    : make_uint2(0u, 0u);
                const int d_base = lane * 8;
                {
                    uint32_t h0_0, h0_1, h1_0, h1_1;
                    q4_s8x4_to_f16x2x2(vw0.x, h0_0, h0_1);
                    q4_s8x4_to_f16x2x2(vw1.x, h1_0, h1_1);
                    const uint32_t a0 = q4_mul_f16x2(h0_0, vs_h2_0), b0 = q4_mul_f16x2(h1_0, vs_h2_1);
                    const uint32_t a1 = q4_mul_f16x2(h0_1, vs_h2_0), b1 = q4_mul_f16x2(h1_1, vs_h2_1);
                    const int sw0 = jp_w ^ ((lane * 4 + 0) & 15);
                    const int sw1 = jp_w ^ ((lane * 4 + 1) & 15);
                    skv.sVt[d_base + 0][sw0] = (a0 & 0xFFFFu) | (b0 << 16);
                    skv.sVt[d_base + 1][sw0] = (a0 >> 16)     | (b0 & 0xFFFF0000u);
                    skv.sVt[d_base + 2][sw1] = (a1 & 0xFFFFu) | (b1 << 16);
                    skv.sVt[d_base + 3][sw1] = (a1 >> 16)     | (b1 & 0xFFFF0000u);
                }
                {
                    uint32_t h0_2, h0_3, h1_2, h1_3;
                    q4_s8x4_to_f16x2x2(vw0.y, h0_2, h0_3);
                    q4_s8x4_to_f16x2x2(vw1.y, h1_2, h1_3);
                    const uint32_t a2 = q4_mul_f16x2(h0_2, vs_h2_0), b2 = q4_mul_f16x2(h1_2, vs_h2_1);
                    const uint32_t a3 = q4_mul_f16x2(h0_3, vs_h2_0), b3 = q4_mul_f16x2(h1_3, vs_h2_1);
                    const int sw2 = jp_w ^ ((lane * 4 + 2) & 15);
                    const int sw3 = jp_w ^ ((lane * 4 + 3) & 15);
                    skv.sVt[d_base + 4][sw2] = (a2 & 0xFFFFu) | (b2 << 16);
                    skv.sVt[d_base + 5][sw2] = (a2 >> 16)     | (b2 & 0xFFFF0000u);
                    skv.sVt[d_base + 6][sw3] = (a3 & 0xFFFFu) | (b3 << 16);
                    skv.sVt[d_base + 7][sw3] = (a3 >> 16)     | (b3 & 0xFFFF0000u);
                }
            }
        }
        __syncthreads();

        const float bl0 = (s_wsum[0][gid] + s_wsum[1][gid]) + (s_wsum[2][gid] + s_wsum[3][gid]);
        const float bl1 = (s_wsum[0][gid + 8] + s_wsum[1][gid + 8]) + (s_wsum[2][gid + 8] + s_wsum[3][gid + 8]);
        l0 = fmaf(l0, eo0, bl0);
        l1 = fmaf(l1, eo1, bl1);
        m0 = mn0;
        m1 = mn1;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kp0 = ks * 8 + tid4;
            const uint32_t pr0 = sP[gid][kp0];
            const uint32_t pr1 = sP[gid + 8][kp0];
            const uint32_t pr2 = sP[gid][kp0 + 4];
            const uint32_t pr3 = sP[gid + 8][kp0 + 4];
            #pragma unroll
            for (int id = 0; id < 8; ++id) {
                const int rn = dw * 64 + id * 8 + gid;
                const int r_swz = (rn >> 1) & 15;
                q4_mma_m16n8k16_f16(
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                    pr0, pr1, pr2, pr3,
                    skv.sVt[rn][kp0 ^ r_swz], skv.sVt[rn][(kp0 + 4) ^ r_swz]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        const int d0 = dw * 64 + id * 8 + tid4 * 2;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float2 g0 = *reinterpret_cast<const float2*>(q_gate + off0);
            const float y0 = (o_acc[id][0] * inv_l0) * g0.x;
            const float y1 = (o_acc[id][1] * inv_l0) * g0.y;
            if (out) *reinterpret_cast<float2*>(out + off0) = make_float2(y0, y1);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off0) = q4_pack_bf16x2(y0, y1);
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float2 g1 = *reinterpret_cast<const float2*>(q_gate + off1);
            const float y2 = (o_acc[id][2] * inv_l1) * g1.x;
            const float y3 = (o_acc[id][3] * inv_l1) * g1.y;
            if (out) *reinterpret_cast<float2*>(out + off1) = make_float2(y2, y3);
            if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + off1) = q4_pack_bf16x2(y2, y3);
        }
    }
}

// In-Place Register-Decoded NVFP4 Prefill QSA FlashAttention (Dense & Top-512 Sparse, #543).
// Grid (2, B), Block 256 (8 warps = 8 Q-heads per KV group, 32 lanes = 8 dims/lane).
// Zero SMEM, zero temp dequant buffer, STACK: 0 on both sm_120a and sm_121a.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_qsa_flash_attn_nvfp4(
    const float* __restrict__ q_rot,        // [B, 16, 256]
    const float* __restrict__ q_gate,       // [B, 16, 256]
    const void* __restrict__ k_cache,       // [cap, 2, 32] uint32 (packed E2M1)
    const void* __restrict__ v_cache,       // [cap, 2, 32] uint32 (packed E2M1)
    const uint16_t* __restrict__ k_scales,  // [cap, 2, 8] FP16 (per-32-elem)
    const uint16_t* __restrict__ v_scales,  // [cap, 2, 8] FP16 (per-32-elem)
    float* __restrict__ out,                // [B, 16, 256] F32 (or nullptr)
    uint16_t* __restrict__ out_bf16,        // [B, 16, 256] BF16 (or nullptr)
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) // [B, 512] or nullptr
{
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    const int hkv = static_cast<int>(blockIdx.x); // 0..1
    const int qt = static_cast<int>(blockIdx.y);  // 0..B-1
    if (qt >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                    // 0..7
    const int lane = tid & 31;                    // 0..31 -> 8 dims/lane
    const int grp = lane >> 2;                    // 0..7 -> 32-elem group
    const int hq = hkv * 8 + warp;

    const int seq_len = start_pos + qt + 1;
    const int n_blocks = seq_len >> 2;
    const int32_t* sel_row = (sel_blocks != nullptr) ? (sel_blocks + static_cast<size_t>(qt) * 512u) : nullptr;
    const bool use_sparse = (sel_row != nullptr) && (n_blocks > 512);
    const int eff_len = use_sparse ? (2048 + (seq_len & 3)) : seq_len;

    const size_t q_off = static_cast<size_t>(qt) * 4096u + hq * 256 + lane * 8;
    float qv[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = q_rot[q_off + i];
        acc[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const float scale = 0.0625f;

    for (int it = 0; it < eff_len; ++it) {
        const int t = use_sparse
            ? ((it < 2048) ? (sel_row[it >> 2] * 4 + (it & 3)) : ((n_blocks << 2) + (it - 2048)))
            : it;
        const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
        const float ks = f16_to_f32(k_scales[hs * 8u + grp]);
        const float vs = f16_to_f32(v_scales[hs * 8u + grp]);
        const uint32_t kw = reinterpret_cast<const uint32_t*>(k_cache)[hs * 32u + lane];
        const uint32_t vw = reinterpret_cast<const uint32_t*>(v_cache)[hs * 32u + lane];

        float kf[8], vf[8];
        q4_e2m1x8_to_f32x8(kw, kf);
        float dot_raw = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_raw = fmaf(qv[i], kf[i], dot_raw);
        }

        const float score = warp_sum(dot_raw * ks) * scale;
        float exp_old, exp_cur;
        if (!int_base2_max) {
            const float m_new = fmaxf(m, score);
            exp_old = (m <= -1e29f) ? 0.0f : ptx_exp(m - m_new);
            exp_cur = ptx_exp(score - m_new);
            m = m_new;
        } else {
            const float s2 = score * kQ4Log2E;
            const float c = q4_int_base2_ceil(s2);
            const float m_new = fmaxf(m, c);
            exp_old = q4_int_base2_rescale(m, m_new);
            exp_cur = ptx_exp2(s2 - m_new);
            m = m_new;
        }
        const float wv = exp_cur * vs;

        q4_e2m1x8_to_f32x8(vw, vf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], exp_old, wv * vf[i]);
        }
        l = fmaf(l, exp_old, exp_cur);
    }

    const float inv_l = (l > 0.0f) ? ptx_rcp_nr(l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float y0 = (acc[i] * inv_l) * q_gate[q_off + i];
        const float y1 = (acc[i + 1] * inv_l) * q_gate[q_off + i + 1];
        if (out) *reinterpret_cast<float2*>(out + q_off + i) = make_float2(y0, y1);
        if (out_bf16) *reinterpret_cast<uint32_t*>(out_bf16 + q_off + i) = q4_pack_bf16x2(y0, y1);
    }
}


