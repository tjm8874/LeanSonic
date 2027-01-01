// LeanSonic — Issues #1423 / #1440 / #1441 / #1445 / #1446 / #1447:
// NVIDIA-Nemotron-Labs-Dory2.0-4B Blackwell sm_120a High-SOL Kernels
// ==================================================================================
// Clean-room CUDA kernels for Elastic Latent Recurrence × 3-Householder Rectangular GDP:
//   - Full-rate Blackwell sm_120a W8A8 INT8 Tensor Core (`BM=64, BN=128, BK=64`, `12 KiB` SMEM)
//     over 16-byte aligned SoA Q8_0 weights `(w_i8[N, K], w_scale[N, K/32])`
//   - Vectorized `int4` (`__ldcs` streaming `LDG.E.128`) DP4A GEMV/GEMM (`B=1..8`) +
//     `#1446` Fused Multi-Projection GDP-6 (`1,840` CTAs) & GQA-3 (`640` CTAs)
//   - Vectorized `uint4` (8-BF16) BF16 GEMV/GEMM for global `state_update` & BF16 parity
//   - `#1440` Direct History Write (`hist_rows` gated) + `#1445` K-contiguous `[96][32][64]`
//     3-Householder rectangular GDP (`H_v=96, H_k=8, d_k=64, d_v=32`)
//   - Fused Prologue/Epilogue Q8 Quantizers (`rmsnorm_adaln_q8`, `relu2_quant_q8`,
//     `gated_group_rms_norm_q8`, `seam_init_k0`, `ad_down` `accum_mode=3`, `argmax_stage2`)
//   - `#1441` 4-Warp Multi-Key `0-ULP` NoPE GQA + Long-Context Split-KV (`<= 16` splits) +
//     `#1447` Blackwell `HMMA.16816` BF16 FlashAttention-2 Prefill (`17 KiB` SMEM)
//   - Device-position `d_pos + pos_offset` support for full CUDA Graph capture
//
// Invariants enforced across ALL kernels:
//   - `STACK: 0`, `LOCAL: 0`, `0` spills, `0` `STL/LDL`, `userSmem <= 31,744 B` (`>= 2 CTAs/SM`).

#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#include "include/leansonic_verified.cuh"
#include "include/common/argmax_rank_key.cuh"

__device__ __forceinline__ float dory2_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t dory2_f32_to_bf16(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float dory2_fp16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float dory2_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float dory2_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float dory2_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ uint16_t dory2_f32_to_f16(float f) {
    float c = fminf(fmaxf(f, -65504.0f), 65504.0f);
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(c));
    return out;
}

__device__ __forceinline__ void dory2_mma_bf16_m16n8k16_f32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void dory2_mma_f16_m16n8k16_f32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1. Embedding Lookup (`Q8_0` SoA or `BF16`) -> FP32 `[B, D]`
// ============================================================================

extern "C" __global__ void dory2_embed_q8_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int B,
    int D
) {
    int b = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || col >= D) return;
    int tid = tok_ids[b];
    int blk = col >> 5;
    int k_blks = D >> 5;
    float s = dory2_fp16_to_f32(w_scale_f16[(size_t)tid * k_blks + blk]);
    int8_t q = w_i8[(size_t)tid * D + col];
    out[(size_t)b * D + col] = (float)q * s;
}

extern "C" __global__ void dory2_embed_bf16_f32(
    const uint16_t* __restrict__ w_bf16,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int B,
    int D
) {
    int b = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || col >= D) return;
    int tid = tok_ids[b];
    out[(size_t)b * D + col] = dory2_bf16_to_f32(w_bf16[(size_t)tid * D + col]);
}

// ============================================================================
// 2. Dynamic Per-32-Block Activation Quantizer: FP32 `[B, K]` -> `(x_i8, x_scale_f32)`
// ============================================================================

extern "C" __global__ void dory2_quant_x_q8_32(
    const float* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale,
    int B,
    int K
) {
    int b = blockIdx.y;
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    if (b >= B || blk >= n_blks) return;

    int col = (blk << 5) + lane;
    float v = x[(size_t)b * K + col];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_s);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_i8[(size_t)b * K + col] = (int8_t)q;
    if (lane == 0) {
        x_scale[(size_t)b * n_blks + blk] = scale;
    }
}

// ============================================================================
// 3. `B = 1` & `B = 1..8` Vectorized `int4` (`__ldcs` streaming) DP4A SoA Q8_0 GEMV/GEMM
//    8 warps / CTA (256 threads), 1 warp computes 1 output row (`8` rows / CTA).
//    accum_mode: 0 = overwrite, 1 = add, 2 = gated add, 3 = gated overwrite (`out_gate * sum`)
// ============================================================================

__device__ __forceinline__ void dory2_q8_dp4a_row_b1_impl(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int row,
    int K,
    int accum_mode
) {
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (size_t)row * K);
    const int4* x_vec = reinterpret_cast<const int4*>(x_i8);
    const uint16_t* ws_row = w_scale_f16 + (size_t)row * n_blks;

    float sum = 0.0f;
    for (int blk = lane; blk < n_blks; blk += 32) {
        int4 w0 = w_row[blk * 2];
        int4 w1 = w_row[blk * 2 + 1];
        int4 x0 = x_vec[blk * 2];
        int4 x1 = x_vec[blk * 2 + 1];
        int acc = 0;
        acc = __dp4a(w0.x, x0.x, acc);
        acc = __dp4a(w0.y, x0.y, acc);
        acc = __dp4a(w0.z, x0.z, acc);
        acc = __dp4a(w0.w, x0.w, acc);
        acc = __dp4a(w1.x, x1.x, acc);
        acc = __dp4a(w1.y, x1.y, acc);
        acc = __dp4a(w1.z, x1.z, acc);
        acc = __dp4a(w1.w, x1.w, acc);
        float ws = dory2_fp16_to_f32(ws_row[blk]);
        sum += (float)acc * (ws * x_scale[blk]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (accum_mode == 0) {
            out[row] = sum;
        } else if (accum_mode == 1) {
            out[row] += sum;
        } else if (accum_mode == 2) {
            out[row] += out_gate[row] * sum;
        } else {
            out[row] = out_gate[row] * sum;
        }
    }
}

extern "C" __global__ void dory2_q8_dp4a_gemv_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int N,
    int K,
    int accum_mode
) {
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    dory2_q8_dp4a_row_b1_impl(w_i8, w_scale_f16, x_i8, x_scale, out_gate, out, row, K, accum_mode);
}

// `#1447` Comment B.1: Asymmetric L2 Cache Protection (`__ldcs` evict-first on 1-pass Input/Output weights)
extern "C" __global__ void dory2_q8_dp4a_gemv_evict_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int N,
    int K,
    int accum_mode
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    int n_blks = K >> 5;
    const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (size_t)row * K);
    const int4* x_vec = reinterpret_cast<const int4*>(x_i8);
    const uint16_t* ws_row = w_scale_f16 + (size_t)row * n_blks;

    float sum = 0.0f;
    for (int blk = lane; blk < n_blks; blk += 32) {
        int4 w0 = __ldcs(&w_row[blk * 2]);
        int4 w1 = __ldcs(&w_row[blk * 2 + 1]);
        int4 x0 = x_vec[blk * 2];
        int4 x1 = x_vec[blk * 2 + 1];
        int acc = 0;
        acc = __dp4a(w0.x, x0.x, acc);
        acc = __dp4a(w0.y, x0.y, acc);
        acc = __dp4a(w0.z, x0.z, acc);
        acc = __dp4a(w0.w, x0.w, acc);
        acc = __dp4a(w1.x, x1.x, acc);
        acc = __dp4a(w1.y, x1.y, acc);
        acc = __dp4a(w1.z, x1.z, acc);
        acc = __dp4a(w1.w, x1.w, acc);
        float ws = dory2_fp16_to_f32(__ldcs(&ws_row[blk]));
        sum += (float)acc * (ws * x_scale[blk]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (accum_mode == 0) out[row] = sum;
        else if (accum_mode == 1) out[row] += sum;
        else if (accum_mode == 2) out[row] += out_gate[row] * sum;
        else out[row] = out_gate[row] * sum;
    }
}

// `#1447` Comment B.2: Fused Conditional Adapter `ad_up` (`[3072, 256]` Q8_0) + Residual `u_buf`
// + Q8 Activation Quantization (`q8_x_i8 / q8_x_scale`) in 1 Launch (`grid=(96, B, 1)`, `block=256`).
// Eliminates `2` launches (`quant_x(ad_mid)` + `quant_x(u_buf)`) per Recurrent layer (`-192` launches @ K=4)
// while preserving bit-exact `0-ULP` binary-tree reduction order (`(((t0+t1)+(t2+t3))+((t4+t5)+(t6+t7)))`)!
extern "C" __global__ void dory2_ad_up_res_q8_f32(
    const int8_t* __restrict__ w_i8,          // [3072, 256]
    const uint16_t* __restrict__ w_scale_f16, // [3072, 8]
    const float* __restrict__ ad_mid,         // [B, 256]
    float* __restrict__ u_buf,                // [B, 3072] in-place residual add
    int8_t* __restrict__ q8_x_i8,             // [B, 3072]
    float* __restrict__ q8_x_scale,           // [B, 96]
    int B
) {
    int out_blk = blockIdx.x; // 0..95 (`32` rows per CTA)
    int b = blockIdx.y;
    if (out_blk >= 96 || b >= B) return;

    int warp = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;

    __shared__ int8_t sm_qi[256];
    __shared__ float sm_qs[8];
    __shared__ float sm_out[32];

    // Stage 1: All 8 warps quantize `ad_mid[b, 0..256]` (1 Q8 block of 32 per warp), exact match to `dory2_quant_x_q8_32`
    {
        float v = ad_mid[(size_t)b * 256 + (warp << 5) + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_s);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        sm_qi[(warp << 5) + lane] = (int8_t)q;
        if (lane == 0) sm_qs[warp] = scale;
    }
    __syncthreads();

    // Stage 2: 8 warps × 4 sub-groups of 8 lanes = 32 output rows in 1 coalesced pass!
    int sub = lane >> 3; // 0..3
    int bk = lane & 7;   // 0..7 (`K = 256` -> 8 Q8 blocks)
    int local_r = (warp << 2) + sub; // 0..31
    int row = (out_blk << 5) + local_r;

    const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (size_t)row * 256);
    const int4* x_vec = reinterpret_cast<const int4*>(sm_qi);
    int4 w0 = w_row[bk * 2];
    int4 w1 = w_row[bk * 2 + 1];
    int4 x0 = x_vec[bk * 2];
    int4 x1 = x_vec[bk * 2 + 1];
    int acc = 0;
    acc = __dp4a(w0.x, x0.x, acc);
    acc = __dp4a(w0.y, x0.y, acc);
    acc = __dp4a(w0.z, x0.z, acc);
    acc = __dp4a(w0.w, x0.w, acc);
    acc = __dp4a(w1.x, x1.x, acc);
    acc = __dp4a(w1.y, x1.y, acc);
    acc = __dp4a(w1.z, x1.z, acc);
    acc = __dp4a(w1.w, x1.w, acc);
    float ws = dory2_fp16_to_f32(w_scale_f16[(size_t)row * 8 + bk]);
    float sum = (float)acc * (ws * sm_qs[bk]);

    // Exact 8-lane binary-tree reduction matching `__shfl_xor_sync` (`off=16,8,4,2,1` on 8 active lanes)
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    if (bk == 0) {
        float u_new = u_buf[(size_t)b * 3072 + row] + sum;
        u_buf[(size_t)b * 3072 + row] = u_new;
        sm_out[local_r] = u_new;
    }
    __syncthreads();

    // Stage 3: Warp 0 quantizes the 32 updated `u_buf` elements directly to `(q8_x_i8, q8_x_scale)`
    if (warp == 0) {
        float v = sm_out[lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_s);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q8_x_i8[(size_t)b * 3072 + (out_blk << 5) + lane] = (int8_t)q;
        if (lane == 0) {
            q8_x_scale[(size_t)b * 96 + out_blk] = scale;
        }
    }
}

template<int MAX_B>
__device__ __forceinline__ void dory2_q8_dp4a_row_small_b_impl(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int row,
    int K,
    int accum_mode
) {
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (size_t)row * K);
    const uint16_t* ws_row = w_scale_f16 + (size_t)row * n_blks;

    float sum[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) sum[b] = 0.0f;

    for (int blk = lane; blk < n_blks; blk += 32) {
        int4 w0 = w_row[blk * 2];
        int4 w1 = w_row[blk * 2 + 1];
        float ws = dory2_fp16_to_f32(ws_row[blk]);
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const int4* x_vec = reinterpret_cast<const int4*>(x_i8 + (size_t)b * K);
                int4 x0 = x_vec[blk * 2];
                int4 x1 = x_vec[blk * 2 + 1];
                int acc = 0;
                acc = __dp4a(w0.x, x0.x, acc);
                acc = __dp4a(w0.y, x0.y, acc);
                acc = __dp4a(w0.z, x0.z, acc);
                acc = __dp4a(w0.w, x0.w, acc);
                acc = __dp4a(w1.x, x1.x, acc);
                acc = __dp4a(w1.y, x1.y, acc);
                acc = __dp4a(w1.z, x1.z, acc);
                acc = __dp4a(w1.w, x1.w, acc);
                sum[b] += (float)acc * (ws * x_scale[(size_t)b * n_blks + blk]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float s = sum[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0) {
                size_t idx = (size_t)b * N + row;
                if (accum_mode == 0) {
                    out[idx] = s;
                } else if (accum_mode == 1) {
                    out[idx] += s;
                } else if (accum_mode == 2) {
                    out[idx] += out_gate[row] * s;
                } else {
                    out[idx] = out_gate[row] * s;
                }
            }
        }
    }
}

extern "C" __global__ void dory2_q8_dp4a_gemm_b8_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    dory2_q8_dp4a_row_small_b_impl<8>(
        w_i8, w_scale_f16, x_i8, x_scale, out_gate, out, B, N, row, K, accum_mode
    );
}

// Issue `#1682`: 18 KiB SMEM `x_i8`/`x_scale` tile-staged `0-ULP` Q8_0 DP4A (`1 <= B <= 16`).
// Stages `32` Q8 blocks (`1,024` K-elements = 1 warp stride) cooperatively across all 8 warps into
// conflict-free `sm_x0[16][32]` + `sm_x1[16][32]` + `sm_xs[16][32]` (`18,432 B <= 20,821 B` ->
// `3 CTAs/SM` under the `64 KiB` SMEM cliff, preserving the full `64 KiB` L1 cache!), cutting
// global `x` LSU traffic `16×`, eliminating `192 KiB > 64 KiB` L1 thrashing on `K = 12,288`, and
// preserving the exact `blk = lane, lane+32, ...` accumulation order (`100% 0-ULP`!).
__device__ __forceinline__ void dory2_q8_dp4a_row_small_b16_smem_impl(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int row,
    int K,
    int accum_mode,
    bool valid_row
) {
    constexpr int MAX_B = leansonic::verified::kDory2MaxSeqSlots1682;
    __shared__ int4 sm_x0[MAX_B][32];
    __shared__ int4 sm_x1[MAX_B][32];
    __shared__ float sm_xs[MAX_B][32];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_blks = K >> 5;
    if (B <= 0 || n_blks <= 0) return;

    const int4* w_row = valid_row ? reinterpret_cast<const int4*>(w_i8 + (size_t)row * K) : nullptr;
    const uint16_t* ws_row = valid_row ? (w_scale_f16 + (size_t)row * n_blks) : nullptr;

    float sum[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) sum[b] = 0.0f;

    int n_int4 = n_blks << 1;
    int idx64 = tid & 63;
    int sub_row = tid >> 6;
    int dst_blk = idx64 >> 1;
    int is_hi = idx64 & 1;

    for (int blk0 = 0; blk0 < n_blks; blk0 += 32) {
        int blk = blk0 + lane;
        int4 w0 = make_int4(0, 0, 0, 0);
        int4 w1 = make_int4(0, 0, 0, 0);
        float ws = 0.0f;
        if (valid_row && blk < n_blks) {
            w0 = __ldcs(&w_row[blk * 2]);
            w1 = __ldcs(&w_row[blk * 2 + 1]);
            ws = dory2_fp16_to_f32(__ldcs(&ws_row[blk]));
        }
        int g_int4 = (blk0 << 1) + idx64;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int b = pass * 4 + sub_row;
            int4 v = make_int4(0, 0, 0, 0);
            if (b < B && g_int4 < n_int4) {
                const int4* x_vec = reinterpret_cast<const int4*>(x_i8 + (size_t)b * K);
                v = x_vec[g_int4];
            }
            if (is_hi) {
                sm_x1[b][dst_blk] = v;
            } else {
                sm_x0[b][dst_blk] = v;
            }
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b = pass * 8 + warp;
            sm_xs[b][lane] = (b < B && blk < n_blks) ? x_scale[(size_t)b * n_blks + blk] : 0.0f;
        }
        __syncthreads();

        if (valid_row && blk < n_blks) {
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    int4 x0 = sm_x0[b][lane];
                    int4 x1 = sm_x1[b][lane];
                    int acc = 0;
                    acc = __dp4a(w0.x, x0.x, acc);
                    acc = __dp4a(w0.y, x0.y, acc);
                    acc = __dp4a(w0.z, x0.z, acc);
                    acc = __dp4a(w0.w, x0.w, acc);
                    acc = __dp4a(w1.x, x1.x, acc);
                    acc = __dp4a(w1.y, x1.y, acc);
                    acc = __dp4a(w1.z, x1.z, acc);
                    acc = __dp4a(w1.w, x1.w, acc);
                    sum[b] += (float)acc * (ws * sm_xs[b][lane]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        float g_val = (accum_mode >= 2) ? out_gate[row] : 1.0f;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                float s = sum[b];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
                }
                if (lane == 0) {
                    size_t idx = (size_t)b * N + row;
                    if (accum_mode == 0) {
                        out[idx] = s;
                    } else if (accum_mode == 1) {
                        out[idx] += s;
                    } else if (accum_mode == 2) {
                        out[idx] += g_val * s;
                    } else {
                        out[idx] = g_val * s;
                    }
                }
            }
        }
    }
}

// Issue `#1682`: 16× weight-shared `0-ULP` Q8_0 DP4A GEMM (`9 <= B <= 16`) for `C <= 16` batched decode.
extern "C" __global__ void __launch_bounds__(256, 3) dory2_q8_dp4a_gemm_b16_1682_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    dory2_q8_dp4a_row_small_b16_smem_impl(
        w_i8, w_scale_f16, x_i8, x_scale, out_gate, out, B, N, row, K, accum_mode, row < N
    );
}

// Issue `#1508`: Union-masked batched Q8_0 DP4A LM-head projection (`2 <= B <= 7`).
// Each warp computes the OR-union of `allow_masks[b][row >> 5]` across all rows `b = 0..B-1`
// BEFORE touching Q8 weights (`w_i8`, `w_scale_f16`). If the union bit for `row` is 0, the entire
// ============================================================================
// 3b. `#1446` Fused Multi-Projection DP4A Kernels (0 B extra VRAM, 100% 0-ULP)
//     - GDP 6-proj: [9216, 1536, 512, 3072, 96, 288] -> CTA bounds [0,1152,1344,1408,1792,1804,1840]
//     - GQA 3-proj: [3072, 1024, 1024] -> CTA bounds [0,384,512,640]
// ============================================================================

extern "C" __global__ void dory2_q8_dp4a_gdp6_b1_f32(
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wz_i8, const uint16_t* __restrict__ wz_s, float* __restrict__ out_z,
    const int8_t* __restrict__ wa_i8, const uint16_t* __restrict__ wa_s, float* __restrict__ out_a,
    const int8_t* __restrict__ wb_i8, const uint16_t* __restrict__ wb_s, float* __restrict__ out_b,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int K
) {
    int bx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    const int8_t* wi8;
    const uint16_t* ws;
    float* out;
    int row;
    if (bx < 1152) {
        wi8 = wv_i8; ws = wv_s; out = out_v; row = bx * 8 + warp;
    } else if (bx < 1344) {
        wi8 = wk_i8; ws = wk_s; out = out_k; row = (bx - 1152) * 8 + warp;
    } else if (bx < 1408) {
        wi8 = wq_i8; ws = wq_s; out = out_q; row = (bx - 1344) * 8 + warp;
    } else if (bx < 1792) {
        wi8 = wz_i8; ws = wz_s; out = out_z; row = (bx - 1408) * 8 + warp;
    } else if (bx < 1804) {
        wi8 = wa_i8; ws = wa_s; out = out_a; row = (bx - 1792) * 8 + warp;
    } else if (bx < 1840) {
        wi8 = wb_i8; ws = wb_s; out = out_b; row = (bx - 1804) * 8 + warp;
    } else {
        return;
    }
    dory2_q8_dp4a_row_b1_impl(wi8, ws, x_i8, x_scale, nullptr, out, row, K, 0);
}

extern "C" __global__ void dory2_q8_dp4a_gdp6_b8_f32(
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wz_i8, const uint16_t* __restrict__ wz_s, float* __restrict__ out_z,
    const int8_t* __restrict__ wa_i8, const uint16_t* __restrict__ wa_s, float* __restrict__ out_a,
    const int8_t* __restrict__ wb_i8, const uint16_t* __restrict__ wb_s, float* __restrict__ out_b,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int B,
    int K
) {
    int bx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    const int8_t* wi8;
    const uint16_t* ws;
    float* out;
    int row;
    int N;
    if (bx < 1152) {
        wi8 = wv_i8; ws = wv_s; out = out_v; row = bx * 8 + warp; N = 9216;
    } else if (bx < 1344) {
        wi8 = wk_i8; ws = wk_s; out = out_k; row = (bx - 1152) * 8 + warp; N = 1536;
    } else if (bx < 1408) {
        wi8 = wq_i8; ws = wq_s; out = out_q; row = (bx - 1344) * 8 + warp; N = 512;
    } else if (bx < 1792) {
        wi8 = wz_i8; ws = wz_s; out = out_z; row = (bx - 1408) * 8 + warp; N = 3072;
    } else if (bx < 1804) {
        wi8 = wa_i8; ws = wa_s; out = out_a; row = (bx - 1792) * 8 + warp; N = 96;
    } else if (bx < 1840) {
        wi8 = wb_i8; ws = wb_s; out = out_b; row = (bx - 1804) * 8 + warp; N = 288;
    } else {
        return;
    }
    dory2_q8_dp4a_row_small_b_impl<8>(wi8, ws, x_i8, x_scale, nullptr, out, B, N, row, K, 0);
}

// Issue `#1682`: Fused 6-projection `0-ULP` Q8_0 DP4A GDP (`9 <= B <= 16`).
extern "C" __global__ void __launch_bounds__(256, 3) dory2_q8_dp4a_gdp6_b16_1682_f32(
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wz_i8, const uint16_t* __restrict__ wz_s, float* __restrict__ out_z,
    const int8_t* __restrict__ wa_i8, const uint16_t* __restrict__ wa_s, float* __restrict__ out_a,
    const int8_t* __restrict__ wb_i8, const uint16_t* __restrict__ wb_s, float* __restrict__ out_b,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int B,
    int K
) {
    int bx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    const int8_t* wi8 = nullptr;
    const uint16_t* ws = nullptr;
    float* out = nullptr;
    int row = 0;
    int N = 0;
    bool valid_row = true;
    if (bx < 1152) {
        wi8 = wv_i8; ws = wv_s; out = out_v; row = bx * 8 + warp; N = 9216;
    } else if (bx < 1344) {
        wi8 = wk_i8; ws = wk_s; out = out_k; row = (bx - 1152) * 8 + warp; N = 1536;
    } else if (bx < 1408) {
        wi8 = wq_i8; ws = wq_s; out = out_q; row = (bx - 1344) * 8 + warp; N = 512;
    } else if (bx < 1792) {
        wi8 = wz_i8; ws = wz_s; out = out_z; row = (bx - 1408) * 8 + warp; N = 3072;
    } else if (bx < 1804) {
        wi8 = wa_i8; ws = wa_s; out = out_a; row = (bx - 1792) * 8 + warp; N = 96;
    } else if (bx < 1840) {
        wi8 = wb_i8; ws = wb_s; out = out_b; row = (bx - 1804) * 8 + warp; N = 288;
    } else {
        valid_row = false;
    }
    dory2_q8_dp4a_row_small_b16_smem_impl(
        wi8, ws, x_i8, x_scale, nullptr, out, B, N, row, K, 0, valid_row && (row < N)
    );
}

extern "C" __global__ void dory2_q8_dp4a_gqa3_b1_f32(
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int K
) {
    int bx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    const int8_t* wi8;
    const uint16_t* ws;
    float* out;
    int row;
    if (bx < 384) {
        wi8 = wq_i8; ws = wq_s; out = out_q; row = bx * 8 + warp;
    } else if (bx < 512) {
        wi8 = wk_i8; ws = wk_s; out = out_k; row = (bx - 384) * 8 + warp;
    } else if (bx < 640) {
        wi8 = wv_i8; ws = wv_s; out = out_v; row = (bx - 512) * 8 + warp;
    } else {
        return;
    }
    dory2_q8_dp4a_row_b1_impl(wi8, ws, x_i8, x_scale, nullptr, out, row, K, 0);
}

extern "C" __global__ void dory2_q8_dp4a_gqa3_b8_f32(
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int B,
    int K
) {
    int bx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    const int8_t* wi8;
    const uint16_t* ws;
    float* out;
    int row;
    int N;
    if (bx < 384) {
        wi8 = wq_i8; ws = wq_s; out = out_q; row = bx * 8 + warp; N = 3072;
    } else if (bx < 512) {
        wi8 = wk_i8; ws = wk_s; out = out_k; row = (bx - 384) * 8 + warp; N = 1024;
    } else if (bx < 640) {
        wi8 = wv_i8; ws = wv_s; out = out_v; row = (bx - 512) * 8 + warp; N = 1024;
    } else {
        return;
    }
    dory2_q8_dp4a_row_small_b_impl<8>(wi8, ws, x_i8, x_scale, nullptr, out, B, N, row, K, 0);
}

// Issue `#1682`: Fused 3-projection `0-ULP` Q8_0 DP4A GQA (`9 <= B <= 16`).
extern "C" __global__ void __launch_bounds__(256, 3) dory2_q8_dp4a_gqa3_b16_1682_f32(
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int B,
    int K
) {
    int bx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    const int8_t* wi8 = nullptr;
    const uint16_t* ws = nullptr;
    float* out = nullptr;
    int row = 0;
    int N = 0;
    bool valid_row = true;
    if (bx < 384) {
        wi8 = wq_i8; ws = wq_s; out = out_q; row = bx * 8 + warp; N = 3072;
    } else if (bx < 512) {
        wi8 = wk_i8; ws = wk_s; out = out_k; row = (bx - 384) * 8 + warp; N = 1024;
    } else if (bx < 640) {
        wi8 = wv_i8; ws = wv_s; out = out_v; row = (bx - 512) * 8 + warp; N = 1024;
    } else {
        valid_row = false;
    }
    dory2_q8_dp4a_row_small_b16_smem_impl(
        wi8, ws, x_i8, x_scale, nullptr, out, B, N, row, K, 0, valid_row && (row < N)
    );
}

// ============================================================================
// 4. Blackwell `sm_120a` Full-Rate W8A8 INT8 Tensor Core Prefill GEMM
//    `#1447`: `BM = 64, BN = 128, BK = 64`, 2-stage `cp.async.cg` double-buffered!
//    SMEM: `2 * (64*64 + 128*64) = 24,576 B <= 31,744 B` (`>= 2 CTAs/SM` under 64 KiB cliff!)
//    `__launch_bounds__(256, 2)` enforces `<= 128` regs -> 2 CTAs/SM + overlapped DRAM/TC!
// ============================================================================

__device__ __forceinline__ void dory2_cp_async16_pred(
    void* smem_ptr,
    const void* gmem_ptr,
    int valid
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory"
    );
}

extern "C" __global__ void __launch_bounds__(256, 2) dory2_w8a8_tc_gemm_bm64_bn128_bk64_f32(
    const int8_t* __restrict__ w_i8,          // [N, K]
    const uint16_t* __restrict__ w_scale_f16, // [N, K/32]
    const int8_t* __restrict__ x_i8,          // [B, K]
    const float* __restrict__ x_scale,        // [B, K/32]
    const float* __restrict__ out_gate,       // [N] optional
    float* __restrict__ out,                  // [B, N]
    int B,
    int N,
    int K,
    int accum_mode
) {
    // `#1452`: Coalesced double-buffered SMEM scale staging + L2-grouped CTA swizzle!
    // SMEM = 2*(64*64 + 128*64 + 64*2*4 + 128*2*4) = 27,648 B <= 31,744 B (>= 2 CTAs/SM!).
    __shared__ int8_t sm_a[2][64][64];
    __shared__ int8_t sm_b[2][128][64];
    __shared__ float sm_xs[2][64][2];
    __shared__ float sm_ws[2][128][2];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp >> 2; // 0..1 (32 rows/warp = 2 x m16)
    int warp_n = warp & 3;  // 0..3 (32 cols/warp = 4 x n8)
    int gid = lane >> 2;    // 0..7
    int tidg = lane & 3;    // 0..3

    // L2-grouped CTA swizzle (`GROUP_M = 8` M-tiles reuse each N-strip in L2!)
    int linear = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int GROUP_M = leansonic::verified::kDory2GroupM1465;
    int group_tiles = GROUP_M * (int)gridDim.x;
    int group_id = linear / group_tiles;
    int first_m = group_id * GROUP_M;
    int cur_gm = ((int)gridDim.y - first_m < GROUP_M) ? ((int)gridDim.y - first_m) : GROUP_M;
    int in_group = linear - group_id * group_tiles;
    int tile_m = first_m + (in_group % cur_gm);
    int tile_n = in_group / cur_gm;

    int m0 = tile_m * 64;
    int n0 = tile_n * 128;
    int n_blks = K >> 5;
    int k_tiles = K >> 6; // K / 64

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    int ar = tid >> 2;         // 0..63
    int ac16 = (tid & 3) * 16; // 0, 16, 32, 48

    int gr_a = m0 + ar;
    int gn_b0 = n0 + ar;
    int gn_b1 = n0 + ar + 64;
    int valid_a = (gr_a < B);
    int valid_b0 = (gn_b0 < N);
    int valid_b1 = (gn_b1 < N);
    int gr_a_safe = valid_a ? gr_a : 0;
    int gn_b0_safe = valid_b0 ? gn_b0 : 0;
    int gn_b1_safe = valid_b1 ? gn_b1 : 0;

    int xs_r = tid;
    int xs_gr = m0 + xs_r;
    int ws_c = tid - 64;
    int ws_gn = n0 + ws_c;

    int wm_base = warp_m * 32;
    int wn_base = warp_n * 32;

    // Prologue: async prefetch tile 0 + coalesced scale staging into stage 0
    if (k_tiles > 0) {
        dory2_cp_async16_pred(&sm_a[0][ar][ac16], x_i8 + (size_t)gr_a_safe * K + ac16, valid_a);
        dory2_cp_async16_pred(&sm_b[0][ar][ac16], w_i8 + (size_t)gn_b0_safe * K + ac16, valid_b0);
        dory2_cp_async16_pred(&sm_b[0][ar + 64][ac16], w_i8 + (size_t)gn_b1_safe * K + ac16, valid_b1);
        asm volatile("cp.async.commit_group;\n" :: : "memory");
        if (tid < 64) {
            if (xs_gr < B) {
                float2 xv = *reinterpret_cast<const float2*>(x_scale + (size_t)xs_gr * n_blks);
                sm_xs[0][xs_r][0] = xv.x;
                sm_xs[0][xs_r][1] = xv.y;
            } else {
                sm_xs[0][xs_r][0] = 0.0f;
                sm_xs[0][xs_r][1] = 0.0f;
            }
        } else if (tid < 192) {
            if (ws_gn < N) {
                uint32_t wv = *reinterpret_cast<const uint32_t*>(w_scale_f16 + (size_t)ws_gn * n_blks);
                sm_ws[0][ws_c][0] = dory2_fp16_to_f32((uint16_t)(wv & 0xFFFFu));
                sm_ws[0][ws_c][1] = dory2_fp16_to_f32((uint16_t)(wv >> 16));
            } else {
                sm_ws[0][ws_c][0] = 0.0f;
                sm_ws[0][ws_c][1] = 0.0f;
            }
        }
    }

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            int k_nxt = (kt + 1) << 6;
            int blk_nxt = (kt + 1) << 1;
            dory2_cp_async16_pred(&sm_a[nxt][ar][ac16], x_i8 + (size_t)gr_a_safe * K + k_nxt + ac16, valid_a);
            dory2_cp_async16_pred(&sm_b[nxt][ar][ac16], w_i8 + (size_t)gn_b0_safe * K + k_nxt + ac16, valid_b0);
            dory2_cp_async16_pred(&sm_b[nxt][ar + 64][ac16], w_i8 + (size_t)gn_b1_safe * K + k_nxt + ac16, valid_b1);
            asm volatile("cp.async.commit_group;\n" :: : "memory");
            if (tid < 64) {
                if (xs_gr < B) {
                    float2 xv = *reinterpret_cast<const float2*>(x_scale + (size_t)xs_gr * n_blks + blk_nxt);
                    sm_xs[nxt][xs_r][0] = xv.x;
                    sm_xs[nxt][xs_r][1] = xv.y;
                } else {
                    sm_xs[nxt][xs_r][0] = 0.0f;
                    sm_xs[nxt][xs_r][1] = 0.0f;
                }
            } else if (tid < 192) {
                if (ws_gn < N) {
                    uint32_t wv = *reinterpret_cast<const uint32_t*>(w_scale_f16 + (size_t)ws_gn * n_blks + blk_nxt);
                    sm_ws[nxt][ws_c][0] = dory2_fp16_to_f32((uint16_t)(wv & 0xFFFFu));
                    sm_ws[nxt][ws_c][1] = dory2_fp16_to_f32((uint16_t)(wv >> 16));
                } else {
                    sm_ws[nxt][ws_c][0] = 0.0f;
                    sm_ws[nxt][ws_c][1] = 0.0f;
                }
            }
            asm volatile("cp.async.wait_group 1;\n" :: : "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" :: : "memory");
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int ko = sub * 32;

            uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid][ko + tidg * 4]);
            uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid + 8][ko + tidg * 4]);
            uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid][ko + tidg * 4 + 16]);
            uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid + 8][ko + tidg * 4 + 16]);

            uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid][ko + tidg * 4]);
            uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid + 8][ko + tidg * 4]);
            uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid][ko + tidg * 4 + 16]);
            uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid + 8][ko + tidg * 4 + 16]);

            float xs00 = sm_xs[cur][wm_base + gid][sub];
            float xs01 = sm_xs[cur][wm_base + gid + 8][sub];
            float xs10 = sm_xs[cur][wm_base + 16 + gid][sub];
            float xs11 = sm_xs[cur][wm_base + 16 + gid + 8][sub];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int ln = wn_base + ni * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][ln][ko + tidg * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][ln][ko + tidg * 4 + 16]);
                int lc0 = wn_base + ni * 8 + tidg * 2;
                float ws0 = sm_ws[cur][lc0][sub];
                float ws1 = sm_ws[cur][lc0 + 1][sub];

                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0_0), "r"(a0_1), "r"(a0_2), "r"(a0_3),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[0][ni][0] = fmaf((float)d0, xs00 * ws0, acc[0][ni][0]);
                acc[0][ni][1] = fmaf((float)d1, xs00 * ws1, acc[0][ni][1]);
                acc[0][ni][2] = fmaf((float)d2, xs01 * ws0, acc[0][ni][2]);
                acc[0][ni][3] = fmaf((float)d3, xs01 * ws1, acc[0][ni][3]);

                int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3)
                    : "r"(a1_0), "r"(a1_1), "r"(a1_2), "r"(a1_3),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[1][ni][0] = fmaf((float)e0, xs10 * ws0, acc[1][ni][0]);
                acc[1][ni][1] = fmaf((float)e1, xs10 * ws1, acc[1][ni][1]);
                acc[1][ni][2] = fmaf((float)e2, xs11 * ws0, acc[1][ni][2]);
                acc[1][ni][3] = fmaf((float)e3, xs11 * ws1, acc[1][ni][3]);
            }
        }
        __syncthreads();
    }

    auto write_elem = [&](int r, int c, float val) {
        if (r < B && c < N) {
            size_t idx = (size_t)r * N + c;
            if (accum_mode == 0) {
                out[idx] = val;
            } else if (accum_mode == 1) {
                out[idx] += val;
            } else if (accum_mode == 2) {
                out[idx] += out_gate[c] * val;
            } else {
                out[idx] = out_gate[c] * val;
            }
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm_base + mi * 16 + gid;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = n0 + wn_base + ni * 8 + tidg * 2;
            int c1 = c0 + 1;
            write_elem(r0, c0, acc[mi][ni][0]);
            write_elem(r0, c1, acc[mi][ni][1]);
            write_elem(r1, c0, acc[mi][ni][2]);
            write_elem(r1, c1, acc[mi][ni][3]);
        }
    }
}

// Legacy `BM=16, BN=64, BK=32` fallback (for non-64-multiple K if ever invoked)
extern "C" __global__ void dory2_w8a8_tc_gemm_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    __shared__ int8_t sm_a[16][32];
    __shared__ int8_t sm_b[64][32];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int m0 = blockIdx.y * 16;
    int n0 = blockIdx.x * 64;
    int n_blks = K >> 5;

    int gid = lane >> 2;
    int tidg = lane & 3;
    int r0 = m0 + gid;
    int r1 = m0 + gid + 8;
    int c0 = n0 + warp * 8 + tidg * 2;
    int c1 = c0 + 1;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (int blk = 0; blk < n_blks; ++blk) {
        int k0 = blk << 5;
        if (tid < 128) {
            int ar = tid >> 3;
            int ac4 = (tid & 7) * 4;
            int gr = m0 + ar;
            uint32_t v = (gr < B) ? *reinterpret_cast<const uint32_t*>(x_i8 + (size_t)gr * K + k0 + ac4) : 0u;
            *reinterpret_cast<uint32_t*>(&sm_a[ar][ac4]) = v;
        }
        {
            int br = tid >> 2;
            int bc8 = (tid & 3) * 8;
            int gn = n0 + br;
            uint64_t v = (gn < N) ? *reinterpret_cast<const uint64_t*>(w_i8 + (size_t)gn * K + k0 + bc8) : 0ull;
            *reinterpret_cast<uint64_t*>(&sm_b[br][bc8]) = v;
        }
        __syncthreads();

        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][tidg * 4]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[gid + 8][tidg * 4]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][tidg * 4 + 16]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[gid + 8][tidg * 4 + 16]);
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[warp * 8 + gid][tidg * 4]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[warp * 8 + gid][tidg * 4 + 16]);

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(0), "r"(0), "r"(0), "r"(0)
        );

        float xs0 = (r0 < B) ? x_scale[(size_t)r0 * n_blks + blk] : 0.0f;
        float xs1 = (r1 < B) ? x_scale[(size_t)r1 * n_blks + blk] : 0.0f;
        float ws0 = (c0 < N) ? dory2_fp16_to_f32(w_scale_f16[(size_t)c0 * n_blks + blk]) : 0.0f;
        float ws1 = (c1 < N) ? dory2_fp16_to_f32(w_scale_f16[(size_t)c1 * n_blks + blk]) : 0.0f;

        f0 += (float)d0 * (xs0 * ws0);
        f1 += (float)d1 * (xs0 * ws1);
        f2 += (float)d2 * (xs1 * ws0);
        f3 += (float)d3 * (xs1 * ws1);
        __syncthreads();
    }

    auto write_elem = [&](int r, int c, float val) {
        if (r < B && c < N) {
            size_t idx = (size_t)r * N + c;
            if (accum_mode == 0) out[idx] = val;
            else if (accum_mode == 1) out[idx] += val;
            else if (accum_mode == 2) out[idx] += out_gate[c] * val;
            else out[idx] = out_gate[c] * val;
        }
    };
    write_elem(r0, c0, f0);
    write_elem(r0, c1, f1);
    write_elem(r1, c0, f2);
    write_elem(r1, c1, f3);
}

// `#1452` Track 1D: High-SOL `cuBLASLt` BF16 Prefill Helpers (`0` spills, `0` SMEM)
// 1) Vectorized `Q8_0` SoA -> BF16 weight dequantizer (`1` thread = `8` int8s -> `1` `STG.128`!)
extern "C" __global__ void dory2_dequant_q8_to_bf16(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    uint16_t* __restrict__ w_bf16,
    int total_octets
) {
    int g8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (g8 >= total_octets) return;
    int blk = g8 >> 2;
    float s = dory2_fp16_to_f32(w_scale_f16[blk]);
    uint2 w = *reinterpret_cast<const uint2*>(w_i8 + (size_t)g8 * 8);
    int8_t b0 = (int8_t)(w.x & 0xFFu);
    int8_t b1 = (int8_t)((w.x >> 8) & 0xFFu);
    int8_t b2 = (int8_t)((w.x >> 16) & 0xFFu);
    int8_t b3 = (int8_t)((w.x >> 24) & 0xFFu);
    int8_t b4 = (int8_t)(w.y & 0xFFu);
    int8_t b5 = (int8_t)((w.y >> 8) & 0xFFu);
    int8_t b6 = (int8_t)((w.y >> 16) & 0xFFu);
    int8_t b7 = (int8_t)((w.y >> 24) & 0xFFu);
    uint4 out;
    out.x = (uint32_t)dory2_f32_to_bf16((float)b0 * s) | ((uint32_t)dory2_f32_to_bf16((float)b1 * s) << 16);
    out.y = (uint32_t)dory2_f32_to_bf16((float)b2 * s) | ((uint32_t)dory2_f32_to_bf16((float)b3 * s) << 16);
    out.z = (uint32_t)dory2_f32_to_bf16((float)b4 * s) | ((uint32_t)dory2_f32_to_bf16((float)b5 * s) << 16);
    out.w = (uint32_t)dory2_f32_to_bf16((float)b6 * s) | ((uint32_t)dory2_f32_to_bf16((float)b7 * s) << 16);
    *reinterpret_cast<uint4*>(w_bf16 + (size_t)g8 * 8) = out;
}

// 2) Vectorized FP32 -> BF16 activation converter (`float4` -> `uint2`, `4` elems/thread)
extern "C" __global__ void dory2_f32_to_bf16_vec(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_quads
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total_quads) return;
    float4 v = *reinterpret_cast<const float4*>(src + (size_t)q * 4);
    uint2 out;
    out.x = (uint32_t)dory2_f32_to_bf16(v.x) | ((uint32_t)dory2_f32_to_bf16(v.y) << 16);
    out.y = (uint32_t)dory2_f32_to_bf16(v.z) | ((uint32_t)dory2_f32_to_bf16(v.w) << 16);
    *reinterpret_cast<uint2*>(dst + (size_t)q * 4) = out;
}

// 3) Fused Squared-ReLU + FP32 -> BF16 converter (`float4` -> `uint2`)
extern "C" __global__ void dory2_relu2_to_bf16_vec(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_quads
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total_quads) return;
    float4 v = *reinterpret_cast<const float4*>(src + (size_t)q * 4);
    float x0 = (v.x > 0.0f) ? (v.x * v.x) : 0.0f;
    float x1 = (v.y > 0.0f) ? (v.y * v.y) : 0.0f;
    float x2 = (v.z > 0.0f) ? (v.z * v.z) : 0.0f;
    float x3 = (v.w > 0.0f) ? (v.w * v.w) : 0.0f;
    uint2 out;
    out.x = (uint32_t)dory2_f32_to_bf16(x0) | ((uint32_t)dory2_f32_to_bf16(x1) << 16);
    out.y = (uint32_t)dory2_f32_to_bf16(x2) | ((uint32_t)dory2_f32_to_bf16(x3) << 16);
    *reinterpret_cast<uint2*>(dst + (size_t)q * 4) = out;
}

// 4) Vectorized Gated Epilogue (`add_mode=1`: `dst += gate * src`, `add_mode=0`: `dst = gate * src`)
extern "C" __global__ void dory2_gated_accum_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ gate,
    int B,
    int N,
    int add_mode
) {
    int b = blockIdx.y;
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int n_quads = N >> 2;
    if (b >= B || q >= n_quads) return;
    int col = q << 2;
    size_t off = (size_t)b * N + col;
    float4 g = *reinterpret_cast<const float4*>(gate + col);
    float4 s = *reinterpret_cast<const float4*>(src + off);
    if (add_mode) {
        float4 d = *reinterpret_cast<const float4*>(dst + off);
        d.x = fmaf(g.x, s.x, d.x);
        d.y = fmaf(g.y, s.y, d.y);
        d.z = fmaf(g.z, s.z, d.z);
        d.w = fmaf(g.w, s.w, d.w);
        *reinterpret_cast<float4*>(dst + off) = d;
    } else {
        float4 d = make_float4(g.x * s.x, g.y * s.y, g.z * s.z, g.w * s.w);
        *reinterpret_cast<float4*>(dst + off) = d;
    }
}

__device__ __forceinline__ uint16_t dory2_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    (void)a;
    (void)b;
    return 0u;
#endif
}

// 5) `#1452` FP8 E4M3 Prefill Helpers (`2x` Blackwell sm_120 TC rate, `0` spills!)
extern "C" __global__ void dory2_dequant_q8_to_fp8(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ d_w_scale,
    float inv_w_scale,
    float w_scale,
    int total_octets
) {
    int g8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (g8 == 0) d_w_scale[0] = w_scale;
    if (g8 >= total_octets) return;
    int blk = g8 >> 2;
    float s = dory2_fp16_to_f32(w_scale_f16[blk]) * inv_w_scale;
    uint2 w = *reinterpret_cast<const uint2*>(w_i8 + (size_t)g8 * 8);
    float f0 = (float)(int8_t)(w.x & 0xFFu) * s;
    float f1 = (float)(int8_t)((w.x >> 8) & 0xFFu) * s;
    float f2 = (float)(int8_t)((w.x >> 16) & 0xFFu) * s;
    float f3 = (float)(int8_t)((w.x >> 24) & 0xFFu) * s;
    float f4 = (float)(int8_t)(w.y & 0xFFu) * s;
    float f5 = (float)(int8_t)((w.y >> 8) & 0xFFu) * s;
    float f6 = (float)(int8_t)((w.y >> 16) & 0xFFu) * s;
    float f7 = (float)(int8_t)((w.y >> 24) & 0xFFu) * s;
    uint2 out;
    out.x = (uint32_t)dory2_f32x2_to_e4m3x2(f0, f1) | ((uint32_t)dory2_f32x2_to_e4m3x2(f2, f3) << 16);
    out.y = (uint32_t)dory2_f32x2_to_e4m3x2(f4, f5) | ((uint32_t)dory2_f32x2_to_e4m3x2(f6, f7) << 16);
    *reinterpret_cast<uint2*>(w_fp8 + (size_t)g8 * 8) = out;
}

extern "C" __global__ void dory2_f32_amax_f32(
    const float* __restrict__ src,
    uint32_t* __restrict__ d_amax_bits,
    int total_quads,
    int relu2_mode
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float mx = 0.0f;
    for (int q = tid; q < total_quads; q += stride) {
        float4 v = *reinterpret_cast<const float4*>(src + (size_t)q * 4);
        if (relu2_mode) {
            float x0 = (v.x > 0.0f) ? (v.x * v.x) : 0.0f;
            float x1 = (v.y > 0.0f) ? (v.y * v.y) : 0.0f;
            float x2 = (v.z > 0.0f) ? (v.z * v.z) : 0.0f;
            float x3 = (v.w > 0.0f) ? (v.w * v.w) : 0.0f;
            mx = fmaxf(mx, fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
        } else {
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    if ((threadIdx.x & 31) == 0 && mx > 0.0f) {
        atomicMax(d_amax_bits, __float_as_uint(mx));
    }
}

extern "C" __global__ void dory2_f32_to_fp8_vec(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint32_t* __restrict__ d_amax_bits,
    float* __restrict__ d_x_scale,
    int total_quads,
    int relu2_mode
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    float amax = __uint_as_float(d_amax_bits[0]);
    float s = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    if (q == 0) d_x_scale[0] = s;
    if (q >= total_quads) return;
    float inv_s = 1.0f / s;
    float4 v = *reinterpret_cast<const float4*>(src + (size_t)q * 4);
    float x0, x1, x2, x3;
    if (relu2_mode) {
        x0 = ((v.x > 0.0f) ? (v.x * v.x) : 0.0f) * inv_s;
        x1 = ((v.y > 0.0f) ? (v.y * v.y) : 0.0f) * inv_s;
        x2 = ((v.z > 0.0f) ? (v.z * v.z) : 0.0f) * inv_s;
        x3 = ((v.w > 0.0f) ? (v.w * v.w) : 0.0f) * inv_s;
    } else {
        x0 = v.x * inv_s;
        x1 = v.y * inv_s;
        x2 = v.z * inv_s;
        x3 = v.w * inv_s;
    }
    uint32_t packed = (uint32_t)dory2_f32x2_to_e4m3x2(x0, x1) |
                      ((uint32_t)dory2_f32x2_to_e4m3x2(x2, x3) << 16);
    *reinterpret_cast<uint32_t*>(dst + (size_t)q * 4) = packed;
}

// ============================================================================
// 5. Vectorized BF16 Linear (`uint4` 8-BF16 loads, `state_update` & BF16 parity)
// ============================================================================

extern "C" __global__ void dory2_bf16_linear_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    int row = blockIdx.x * 8 + warp;
    if (b >= B || row >= N) return;

    const uint16_t* w_row = w_bf16 + (size_t)row * K;
    const float* x_row = x + (size_t)b * K;
    float sum = 0.0f;
    if ((K & 7) == 0) {
        int k8_end = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (int k8 = lane; k8 < k8_end; k8 += 32) {
            uint4 wv = __ldcs(&w4[k8]);
            float4 xa = x4[k8 * 2];
            float4 xb = x4[k8 * 2 + 1];
            sum += dory2_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)) * xa.x;
            sum += dory2_bf16_to_f32((uint16_t)(wv.x >> 16))      * xa.y;
            sum += dory2_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)) * xa.z;
            sum += dory2_bf16_to_f32((uint16_t)(wv.y >> 16))      * xa.w;
            sum += dory2_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)) * xb.x;
            sum += dory2_bf16_to_f32((uint16_t)(wv.z >> 16))      * xb.y;
            sum += dory2_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)) * xb.z;
            sum += dory2_bf16_to_f32((uint16_t)(wv.w >> 16))      * xb.w;
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            sum += dory2_bf16_to_f32(w_row[k]) * x_row[k];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (bias != nullptr) sum += bias[row];
        size_t idx = (size_t)b * N + row;
        if (accum_mode == 0) out[idx] = sum;
        else if (accum_mode == 1) out[idx] += sum;
        else if (accum_mode == 2) out[idx] += out_gate[row] * sum;
        else out[idx] = out_gate[row] * sum;
    }
}

// 5a-fused (`#1447` Comment B.2): Fused `state_update_w * x_in + b_upd` + `state_update_exit_f32`
// Eliminates `y_buf` DRAM write/read and `K` kernel launches (`B <= 8`, `100% 0-ULP`!)
extern "C" __global__ void dory2_bf16_state_update_exit_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ x_in,
    float* __restrict__ state_s,
    const float* __restrict__ r_out,
    const float* __restrict__ state_alpha_sp,
    const float* __restrict__ exit_gate,
    int B,
    int D
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    int row = blockIdx.x * 8 + warp;
    if (b >= B || row >= D) return;

    const uint16_t* w_row = w_bf16 + (size_t)row * D;
    const float* x_row = x_in + (size_t)b * D;
    float sum = 0.0f;
    int k8_end = D >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    for (int k8 = lane; k8 < k8_end; k8 += 32) {
        uint4 wv = __ldcs(&w4[k8]);
        float4 xa = x4[k8 * 2];
        float4 xb = x4[k8 * 2 + 1];
        sum += dory2_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)) * xa.x;
        sum += dory2_bf16_to_f32((uint16_t)(wv.x >> 16))      * xa.y;
        sum += dory2_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)) * xa.z;
        sum += dory2_bf16_to_f32((uint16_t)(wv.y >> 16))      * xa.w;
        sum += dory2_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)) * xb.x;
        sum += dory2_bf16_to_f32((uint16_t)(wv.z >> 16))      * xb.y;
        sum += dory2_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)) * xb.z;
        sum += dory2_bf16_to_f32((uint16_t)(wv.w >> 16))      * xb.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (bias != nullptr) sum += bias[row];
        size_t idx = (size_t)b * D + row;
        float s = state_s[idx];
        float r = r_out[idx];
        float eta = dory2_sigmoid(sum) * state_alpha_sp[row];
        float s_tilde = s + eta * (r - s);
        state_s[idx] = s + exit_gate[row] * (s_tilde - s);
    }
}

// Issue `#1682`: 16× weight-shared `0-ULP` BF16 Linear (`1 <= B <= 16`).
// Loads `uint4 wv` ONCE per warp and accumulates `sum[16]` across `b < B`, eliminating `16×`
// `__ldcs` DRAM re-reads while matching `dory2_bf16_linear_f32` (`B = 1`) bit-for-bit!
extern "C" __global__ void dory2_bf16_linear_b16_1682_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    constexpr int MAX_B = leansonic::verified::kDory2MaxSeqSlots1682;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= N || B <= 0) return;

    const uint16_t* w_row = w_bf16 + (size_t)row * K;
    float sum[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) sum[b] = 0.0f;

    if ((K & 7) == 0) {
        int k8_end = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        for (int k8 = lane; k8 < k8_end; k8 += 32) {
            uint4 wv = __ldcs(&w4[k8]);
            float wf0 = dory2_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
            float wf1 = dory2_bf16_to_f32((uint16_t)(wv.x >> 16));
            float wf2 = dory2_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
            float wf3 = dory2_bf16_to_f32((uint16_t)(wv.y >> 16));
            float wf4 = dory2_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu));
            float wf5 = dory2_bf16_to_f32((uint16_t)(wv.z >> 16));
            float wf6 = dory2_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu));
            float wf7 = dory2_bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * K);
                    float4 xa = x4[k8 * 2];
                    float4 xb = x4[k8 * 2 + 1];
                    sum[b] += wf0 * xa.x;
                    sum[b] += wf1 * xa.y;
                    sum[b] += wf2 * xa.z;
                    sum[b] += wf3 * xa.w;
                    sum[b] += wf4 * xb.x;
                    sum[b] += wf5 * xb.y;
                    sum[b] += wf6 * xb.z;
                    sum[b] += wf7 * xb.w;
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wf = dory2_bf16_to_f32(w_row[k]);
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    sum[b] += wf * x[(size_t)b * K + k];
                }
            }
        }
    }
    float b_val = (bias != nullptr) ? bias[row] : 0.0f;
    float g_val = (accum_mode >= 2) ? out_gate[row] : 1.0f;
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float s = sum[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0) {
                if (bias != nullptr) s += b_val;
                size_t idx = (size_t)b * N + row;
                if (accum_mode == 0) out[idx] = s;
                else if (accum_mode == 1) out[idx] += s;
                else if (accum_mode == 2) out[idx] += g_val * s;
                else out[idx] = g_val * s;
            }
        }
    }
}

// Issue `#1682` + `#1714`: 16× weight-shared `0-ULP` fused `state_update_w * x_in + b_upd` + `state_update_exit`
// with `16 KiB` (`3 CTAs/SM`) cooperative `x_in` SMEM staging (`1 <= B <= 16`, uniform CTA barriers).
extern "C" __global__ void __launch_bounds__(256, 3) dory2_bf16_state_update_exit_b16_1682_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ x_in,
    float* __restrict__ state_s,
    const float* __restrict__ r_out,
    const float* __restrict__ state_alpha_sp,
    const float* __restrict__ exit_gate,
    int B,
    int D
) {
    constexpr int MAX_B = leansonic::verified::kDory2MaxSeqSlots1682;
    __shared__ float4 sm_x4[MAX_B][64]; // 16 * 64 * 16 B = 16,384 B (256 floats/row per tile)

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    bool valid_row = (row < D);
    if (B <= 0 || D <= 0) return;

    const uint4* w4 = valid_row
        ? reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * D)
        : nullptr;
    float sum[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) sum[b] = 0.0f;

    int k8_end = D >> 3;
    int xb_base = tid >> 6;   // 0..3
    int x4_idx  = tid & 63;   // 0..63 (64 float4s = 256 floats = 32 k8 steps)
    for (int k8_base = 0; k8_base < k8_end; k8_base += 32) {
        int g_f4 = (k8_base << 1) + x4_idx;
        int max_f4 = D >> 2;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int b = pass * 4 + xb_base;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b < B && g_f4 < max_f4) {
                xv = reinterpret_cast<const float4*>(x_in + (size_t)b * D)[g_f4];
            }
            sm_x4[b][x4_idx] = xv;
        }
        __syncthreads();

        int k8 = k8_base + lane;
        if (valid_row && k8 < k8_end) {
            uint4 wv = __ldcs(&w4[k8]);
            float wf0 = dory2_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
            float wf1 = dory2_bf16_to_f32((uint16_t)(wv.x >> 16));
            float wf2 = dory2_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
            float wf3 = dory2_bf16_to_f32((uint16_t)(wv.y >> 16));
            float wf4 = dory2_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu));
            float wf5 = dory2_bf16_to_f32((uint16_t)(wv.z >> 16));
            float wf6 = dory2_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu));
            float wf7 = dory2_bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    float4 xa = sm_x4[b][lane * 2];
                    float4 xb = sm_x4[b][lane * 2 + 1];
                    sum[b] += wf0 * xa.x;
                    sum[b] += wf1 * xa.y;
                    sum[b] += wf2 * xa.z;
                    sum[b] += wf3 * xa.w;
                    sum[b] += wf4 * xb.x;
                    sum[b] += wf5 * xb.y;
                    sum[b] += wf6 * xb.z;
                    sum[b] += wf7 * xb.w;
                }
            }
        }
        __syncthreads();
    }
    if (!valid_row) return;
    float b_val = (bias != nullptr) ? bias[row] : 0.0f;
    float alpha_val = state_alpha_sp[row];
    float egate_val = exit_gate[row];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float u = sum[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                u += __shfl_xor_sync(0xFFFFFFFFu, u, off);
            }
            if (lane == 0) {
                if (bias != nullptr) u += b_val;
                size_t idx = (size_t)b * D + row;
                float s = state_s[idx];
                float r = r_out[idx];
                float eta = dory2_sigmoid(u) * alpha_val;
                float s_tilde = s + eta * (r - s);
                state_s[idx] = s + egate_val * (s_tilde - s);
            }
        }
    }
}

// 5b. Fast BF16 Tensor Core GEMM (`HMMA.16816`, `BM=64, BN=64, BK=32`, `8 KiB` SMEM)
//     Accelerates `state_update` (`[3072, 3072]` BF16) during `B >= 16` Prefill by `40×+`!
extern "C" __global__ void __launch_bounds__(256, 2) dory2_bf16_tc_gemm_f32(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    const float* __restrict__ bias,      // optional [N]
    const float* __restrict__ x,         // [B, K]
    const float* __restrict__ out_gate,  // optional [N]
    float* __restrict__ out,             // [B, N]
    int B,
    int N,
    int K,
    int accum_mode
) {
    __shared__ uint16_t sm_a[64][32];
    __shared__ uint16_t sm_b[64][32];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp >> 1; // 0..3 (16 rows/warp)
    int warp_n = warp & 1;  // 0..1 (32 cols/warp = 4 x n8)
    int gid = lane >> 2;    // 0..7
    int tidg = lane & 3;    // 0..3

    int m0 = blockIdx.y * 64;
    int n0 = blockIdx.x * 64;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    int ar = tid >> 2;       // 0..63
    int ac8 = (tid & 3) * 8; // 0, 8, 16, 24
    int gr_a = m0 + ar;
    int gn_b = n0 + ar;
    int wm_base = warp_m * 16;
    int wn_base = warp_n * 32;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (gr_a < B) {
            const float* xp = x + (size_t)gr_a * K + k0 + ac8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_a[ar][ac8 + j] = dory2_f32_to_bf16(xp[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_a[ar][ac8 + j] = 0u;
        }
        if (gn_b < N) {
            *reinterpret_cast<uint4*>(&sm_b[ar][ac8]) =
                *reinterpret_cast<const uint4*>(w_bf16 + (size_t)gn_b * K + k0 + ac8);
        } else {
            *reinterpret_cast<uint4*>(&sm_b[ar][ac8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int ko = sub * 16 + tidg * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[wm_base + gid][ko]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[wm_base + gid + 8][ko]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[wm_base + gid][ko + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[wm_base + gid + 8][ko + 8]);

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int ln = wn_base + ni * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[ln][ko]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[ln][ko + 8]);
                dory2_mma_bf16_m16n8k16_f32(acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int r0 = m0 + wm_base + gid;
    int r1 = r0 + 8;
    auto write_elem = [&](int r, int c, float val) {
        if (r < B && c < N) {
            if (bias != nullptr) val += bias[c];
            size_t idx = (size_t)r * N + c;
            if (accum_mode == 0) out[idx] = val;
            else if (accum_mode == 1) out[idx] += val;
            else if (accum_mode == 2) out[idx] += out_gate[c] * val;
            else out[idx] = out_gate[c] * val;
        }
    };
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n0 + wn_base + ni * 8 + tidg * 2;
        int c1 = c0 + 1;
        write_elem(r0, c0, acc[ni][0]);
        write_elem(r0, c1, acc[ni][1]);
        write_elem(r1, c0, acc[ni][2]);
        write_elem(r1, c1, acc[ni][3]);
    }
}

// ============================================================================
// 6. Fused Elementwise / Norm / AdaLN / Seam Kernels (FP32 + Optional Q8 Quant)
// ============================================================================

// Register-cached 512-thread (16-warp) RMSNorm + AdaLN + optional fused Q8 quant!
// Cuts `D=3072` RMSNorm from `6.88 us` -> `~1.8 us` (`16` warps × `6` blocks, 0 re-reads of `x`).
extern "C" __global__ void dory2_rmsnorm_adaln_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    const float* __restrict__ gamma_1p,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int8_t* __restrict__ q8_i8,
    float* __restrict__ q8_scale,
    int B,
    int D,
    float eps
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* xr = x + (size_t)b * D;
    float* orow = out + (size_t)b * D;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5; // 16 when blockDim.x == 512
    int n_blks = D >> 5;

    __shared__ float sm[32];
    int8_t* qi_row = (q8_i8 != nullptr) ? (q8_i8 + (size_t)b * D) : nullptr;
    float* qs_row = (q8_scale != nullptr) ? (q8_scale + (size_t)b * n_blks) : nullptr;

    if (D == 3072 && n_warps == 16) {
        float xv[6];
        float ss = 0.0f;
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int col = ((warp + it * 16) << 5) + lane;
            float v = xr[col];
            xv[it] = v;
            ss += v * v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 16) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) sm[0] = rsqrtf(t / 3072.0f + eps);
        }
        __syncthreads();
        float inv_rms = sm[0];

        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int blk = warp + it * 16;
            int col = (blk << 5) + lane;
            float u = xv[it] * inv_rms * norm_w[col];
            if (gamma_1p != nullptr) {
                u = gamma_1p[col] * u + beta[col];
            }
            orow[col] = u;
            if (qi_row != nullptr) {
                float amax = fabsf(u);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(u * inv_s);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qi_row[col] = (int8_t)q;
                if (lane == 0) qs_row[blk] = scale;
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < n_warps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = sm[0];

    for (int blk = warp; blk < n_blks; blk += n_warps) {
        int col = (blk << 5) + lane;
        float u = xr[col] * inv_rms * norm_w[col];
        if (gamma_1p != nullptr) u = gamma_1p[col] * u + beta[col];
        orow[col] = u;
        if (qi_row != nullptr) {
            float amax = fabsf(u);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(u * inv_s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qi_row[col] = (int8_t)q;
            if (lane == 0) qs_row[blk] = scale;
        }
    }
}

extern "C" __global__ void dory2_relu2_f32(
    float* __restrict__ x,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = x[i];
    x[i] = (v > 0.0f) ? (v * v) : 0.0f;
}

// Fused Squared-ReLU + per-32-block Q8_0 quantization (eliminates `53` launches + DRAM roundtrip!)
extern "C" __global__ void dory2_relu2_quant_q8_f32(
    const float* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale,
    int B,
    int K
) {
    int b = blockIdx.y;
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    if (b >= B || blk >= n_blks) return;

    int col = (blk << 5) + lane;
    float v = x[(size_t)b * K + col];
    v = (v > 0.0f) ? (v * v) : 0.0f;

    float amax = v; // v >= 0
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_s);
    if (q > 127) q = 127;
    x_i8[(size_t)b * K + col] = (int8_t)q;
    if (lane == 0) {
        x_scale[(size_t)b * n_blks + blk] = scale;
    }
}

extern "C" __global__ void dory2_add_vec_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = a[i] + b[i];
}

// Fused Loop `k == 0` Seam Init: `state_s = h_in`, `x_in = h_in + h_in`, `x_buf = h_in + h_in`
// Eliminates 2 `cuMemcpyDtoDAsync_v2` + 1 `add_vec_f32` per forward sweep!
extern "C" __global__ void dory2_seam_init_k0_f32(
    const float* __restrict__ h_in,
    float* __restrict__ state_s,
    float* __restrict__ x_in,
    float* __restrict__ x_buf,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float h = h_in[i];
    float h2 = h + h;
    state_s[i] = h;
    x_in[i] = h2;
    x_buf[i] = h2;
}

// Seam Entry (`k >= 1`): `z = ent_gamma * RMSNorm(x_in, entry_norm_w) + ent_beta + ent_mix * h_in`
// Fuses `x_in = state_s + h_in` directly! Register-cached (`block = 512`, `D = 3072` -> `6` elems/thread, 0 second read!).
extern "C" __global__ void dory2_seam_entry_f32(
    const float* __restrict__ state_s,
    const float* __restrict__ h_in,
    float* __restrict__ x_in_out,
    const float* __restrict__ entry_norm_w,
    const float* __restrict__ ent_gamma_1p,
    const float* __restrict__ ent_beta,
    const float* __restrict__ ent_mix,
    float* __restrict__ z_out,
    int B,
    int D,
    float eps
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* sr = state_s + (size_t)b * D;
    const float* hr = h_in + (size_t)b * D;
    float* xr = x_in_out + (size_t)b * D;
    float* zr = z_out + (size_t)b * D;

    float xv_reg[6];
    float hv_reg[6];
    float ss = 0.0f;
    if (D == 3072 && blockDim.x == 512) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            int i = threadIdx.x + j * 512;
            float h = hr[i];
            float xv = sr[i] + h;
            hv_reg[j] = h;
            xv_reg[j] = xv;
            xr[i] = xv;
            ss += xv * xv;
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            float xv = sr[i] + hr[i];
            xr[i] = xv;
            ss += xv * xv;
        }
    }
    __shared__ float sm[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < n_warps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = sm[0];

    if (D == 3072 && blockDim.x == 512) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            int i = threadIdx.x + j * 512;
            float u = xv_reg[j] * inv_rms * entry_norm_w[i];
            zr[i] = ent_gamma_1p[i] * u + ent_beta[i] + ent_mix[i] * hv_reg[j];
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            float u = xr[i] * inv_rms * entry_norm_w[i];
            zr[i] = ent_gamma_1p[i] * u + ent_beta[i] + ent_mix[i] * hr[i];
        }
    }
}

extern "C" __global__ void dory2_state_update_exit_f32(
    float* __restrict__ state_s,
    const float* __restrict__ r_out,
    const float* __restrict__ upd_logits,
    const float* __restrict__ upd_bias,
    const float* __restrict__ state_alpha_sp,
    const float* __restrict__ exit_gate,
    int B,
    int D
) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= D) return;
    size_t idx = (size_t)b * D + c;
    float s = state_s[idx];
    float r = r_out[idx];
    float logit = upd_logits[idx] + (upd_bias != nullptr ? upd_bias[c] : 0.0f);
    float eta = dory2_sigmoid(logit) * state_alpha_sp[c];
    float s_tilde = s + eta * (r - s);
    state_s[idx] = s + exit_gate[c] * (s_tilde - s);
}

// ============================================================================
// 7. Depthwise Causal Conv1d (`width = 4`, `C = 11,264`) + SiLU + `#1440` Direct History
// ============================================================================

extern "C" __global__ void dory2_conv1d_silu_batch_f32(
    float* __restrict__ v_buf,      // [B, 9216]
    float* __restrict__ k_buf,      // [B, 1536]
    float* __restrict__ q_buf,      // [B, 512]
    const float* __restrict__ conv_w, // [11264, 4]
    float* __restrict__ conv_state, // [3, 11264]
    float* __restrict__ hist_state, // optional [hist_rows, 3, 11264] (`#1440` direct write!)
    int B,
    int hist_rows
) {
    constexpr int V_CH = leansonic::verified::kDory2GdpVCh1465;
    constexpr int K_CH = leansonic::verified::kDory2GdpKCh1465;
    constexpr int Q_CH = leansonic::verified::kDory2GdpQCh1465;
    constexpr int TOTAL_CH = leansonic::verified::kDory2GdpTotalCh1465;

    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= TOTAL_CH) return;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    float s0 = conv_state[0 * TOTAL_CH + c];
    float s1 = conv_state[1 * TOTAL_CH + c];
    float s2 = conv_state[2 * TOTAL_CH + c];

    for (int t = 0; t < B; ++t) {
        float x;
        if (c < V_CH) {
            x = v_buf[(size_t)t * V_CH + c];
        } else if (c < V_CH + K_CH) {
            x = k_buf[(size_t)t * K_CH + (c - V_CH)];
        } else {
            x = q_buf[(size_t)t * Q_CH + (c - V_CH - K_CH)];
        }
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        float sy = dory2_silu(y);
        if (c < V_CH) {
            v_buf[(size_t)t * V_CH + c] = sy;
        } else if (c < V_CH + K_CH) {
            k_buf[(size_t)t * K_CH + (c - V_CH)] = sy;
        } else {
            q_buf[(size_t)t * Q_CH + (c - V_CH - K_CH)] = sy;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (hist_state != nullptr && t < hist_rows) {
            size_t base = (size_t)t * 3 * TOTAL_CH;
            hist_state[base + 0 * TOTAL_CH + c] = s0;
            hist_state[base + 1 * TOTAL_CH + c] = s1;
            hist_state[base + 2 * TOTAL_CH + c] = s2;
        }
    }
    conv_state[0 * TOTAL_CH + c] = s0;
    conv_state[1 * TOTAL_CH + c] = s1;
    conv_state[2 * TOTAL_CH + c] = s2;
}

// `#1452` Track 1B: Token-Parallel Spatial Conv1d (`B >= 64`, `grid = (44, ceil(B/64), 1)`).
// Reads `v/k/q_buf` + `conv_state` strictly read-only, writes `[B, 11264]` + tail `3` state rows
// into idle `mlp_mid_buf` (`B * 12288 >= (B + 3) * 11264` proved in Lean 4 SSOT). 100% 0-ULP!
extern "C" __global__ void dory2_conv1d_silu_prefill_f32(
    const float* __restrict__ v_buf,      // [B, 9216] (read-only)
    const float* __restrict__ k_buf,      // [B, 1536] (read-only)
    const float* __restrict__ q_buf,      // [B, 512]  (read-only)
    const float* __restrict__ conv_w,     // [11264, 4]
    const float* __restrict__ conv_state, // [3, 11264] (read-only)
    float* __restrict__ conv_out,         // [B + 3, 11264] in idle `mlp_mid_buf`
    int B
) {
    constexpr int V_CH = leansonic::verified::kDory2GdpVCh1465;
    constexpr int K_CH = leansonic::verified::kDory2GdpKCh1465;
    constexpr int Q_CH = leansonic::verified::kDory2GdpQCh1465;
    constexpr int TOTAL_CH = leansonic::verified::kDory2GdpTotalCh1465;

    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= TOTAL_CH) return;

    int t_start = blockIdx.y * 64;
    if (t_start >= B) return;
    int t_end = (t_start + 64 < B) ? (t_start + 64) : B;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    auto load_x = [&](int t) -> float {
        if (t < 0) {
            return conv_state[(3 + t) * TOTAL_CH + c];
        }
        if (c < V_CH) return v_buf[(size_t)t * V_CH + c];
        if (c < V_CH + K_CH) return k_buf[(size_t)t * K_CH + (c - V_CH)];
        return q_buf[(size_t)t * Q_CH + (c - V_CH - K_CH)];
    };

    float s0 = load_x(t_start - 3);
    float s1 = load_x(t_start - 2);
    float s2 = load_x(t_start - 1);

    for (int t = t_start; t < t_end; ++t) {
        float x = load_x(t);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[(size_t)t * TOTAL_CH + c] = dory2_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if (t_end == B) {
        size_t tail = (size_t)B * TOTAL_CH;
        conv_out[tail + 0 * TOTAL_CH + c] = s0;
        conv_out[tail + 1 * TOTAL_CH + c] = s1;
        conv_out[tail + 2 * TOTAL_CH + c] = s2;
    }
}

extern "C" __global__ void dory2_conv1d_commit_state_f32(
    const float* __restrict__ conv_out,
    float* __restrict__ conv_state,
    int B
) {
    constexpr int TOTAL_CH = leansonic::verified::kDory2GdpTotalCh1465;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= TOTAL_CH) return;
    size_t tail = (size_t)B * TOTAL_CH;
    conv_state[0 * TOTAL_CH + c] = conv_out[tail + 0 * TOTAL_CH + c];
    conv_state[1 * TOTAL_CH + c] = conv_out[tail + 1 * TOTAL_CH + c];
    conv_state[2 * TOTAL_CH + c] = conv_out[tail + 2 * TOTAL_CH + c];
}

// ============================================================================
// 8. 3-Householder Rectangular GDP (`H_v = 96, H_k = 8, d_k = 64, d_v = 32`)
//    1-Warp D-Coalesced Zero-Barrier Engine (`grid = (96, 1, 1)`, `block = 32`):
//      - `lane = d ∈ 0..31` owns column `d` (`s[0..63]` in 64 FP32 registers -> 0 spills!)
//      - 100% coalesced 128 B warp state loads/stores (`[96][64][32]` = minimal 24,576 sectors!)
//      - ZERO `__syncthreads()` and ZERO inner-loop warp shuffles (`10×+` faster Prefill!)
//      - `#1440` Direct `hist_s` write gated by `t < hist_rows` (skips unused row `g`!)
// ============================================================================

extern "C" __global__ void dory2_gdp_rect_3h_f32(
    const float* __restrict__ q_buf,      // [B, 8, 64]
    const float* __restrict__ k_buf,      // [B, 3, 8, 64]
    const float* __restrict__ v_buf,      // [B, 3, 96, 32]
    const float* __restrict__ a_buf,      // [B, 96]
    const float* __restrict__ b_buf,      // [B, 3, 96]
    const float* __restrict__ ssm_a,      // [96]
    const float* __restrict__ ssm_dt_bias,// [96]
    float* __restrict__ state_s,          // [96, 64, 32] FP32 (D-coalesced across 32 lanes!)
    float* __restrict__ hist_s,           // optional [hist_rows, 96, 64, 32] FP32 (`#1440`)
    float* __restrict__ out_buf,          // [B, 96, 32] FP32
    int B,
    int hist_rows
) {
    int hv = blockIdx.x; // 0..95
    int hk = hv / 12;    // 0..7
    int d = threadIdx.x; // 0..31 (1 warp = all 32 value dims!)

    __shared__ float sm_k[64];

    float* head_base = state_s + (size_t)hv * 64 * 32 + d;
    float s[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        s[k] = head_base[k * 32];
    }

    float a_neg_exp = ssm_a[hv];
    float dt_b = ssm_dt_bias[hv];
    constexpr float L2_EPS = leansonic::verified::kDory2L2Eps1465;
    constexpr float Q_SCALE = leansonic::verified::kDory2QScale1465;

    for (int t = 0; t < B; ++t) {
        float g = a_neg_exp * dory2_softplus(a_buf[(size_t)t * 96 + hv] + dt_b);
        float decay = __expf(g);
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            s[k] *= decay;
        }

        for (int step = 0; step < 3; ++step) {
            const float* k_ptr = k_buf + (((size_t)t * 3 + step) * 8 + hk) * 64;
            float k0 = k_ptr[d];
            float k1 = k_ptr[d + 32];
            float ks2 = k0 * k0 + k1 * k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
            }
            float k_inv = rsqrtf(ks2 + L2_EPS);
            sm_k[d]      = k0 * k_inv;
            sm_k[d + 32] = k1 * k_inv;
            __syncwarp();

            float sk = 0.0f;
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                sk = fmaf(sm_k[k], s[k], sk);
            }
            float beta = dory2_sigmoid(b_buf[((size_t)t * 3 + step) * 96 + hv]);
            float v_val = v_buf[(((size_t)t * 3 + step) * 96 + hv) * 32 + d];
            float err = beta * (v_val - sk);
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                s[k] = fmaf(sm_k[k], err, s[k]);
            }
            __syncwarp();
        }

        const float* q_ptr = q_buf + ((size_t)t * 8 + hk) * 64;
        float q0 = q_ptr[d];
        float q1 = q_ptr[d + 32];
        float qs2 = q0 * q0 + q1 * q1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qs2 += __shfl_xor_sync(0xFFFFFFFFu, qs2, off);
        }
        float q_inv = rsqrtf(qs2 + L2_EPS) * Q_SCALE;
        sm_k[d]      = q0 * q_inv;
        sm_k[d + 32] = q1 * q_inv;
        __syncwarp();

        float o = 0.0f;
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            o = fmaf(sm_k[k], s[k], o);
        }
        out_buf[((size_t)t * 96 + hv) * 32 + d] = o;

        if (hist_s != nullptr && t < hist_rows) {
            float* hp_base = hist_s + ((size_t)t * 96 + hv) * 64 * 32 + d;
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                hp_base[k * 32] = s[k];
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        head_base[k * 32] = s[k];
    }
}

// `#1452` Track 3 (ABBA Candidate): 192-CTA Split-D/K Zero-Barrier 3-Householder GDP
// `grid = (192, 1, 1)`, `block = 32` (`d_local = tid & 15`, `k_half = tid >> 4`, 32 regs/thread!).
extern "C" __global__ void dory2_gdp_rect_3h_192cta_f32(
    const float* __restrict__ q_buf,
    const float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    float* __restrict__ state_s,
    float* __restrict__ hist_s,
    float* __restrict__ out_buf,
    int B,
    int hist_rows
) {
    int hv = blockIdx.x >> 1;      // 0..95
    int d_half = blockIdx.x & 1;   // 0..1 (`d = d_half * 16 + d_local`)
    int hk = hv / 12;              // 0..7
    int tid = threadIdx.x;         // 0..31
    int d_local = tid & 15;        // 0..15
    int k_half = tid >> 4;         // 0 (k=0..31) or 1 (k=32..63)
    int d = d_half * 16 + d_local;
    int k_off = k_half * 32;

    __shared__ float sm_k[64];

    float* head_base = state_s + (size_t)hv * 64 * 32 + d;
    float s[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        s[k] = head_base[(k_off + k) * 32];
    }

    float a_neg_exp = ssm_a[hv];
    float dt_b = ssm_dt_bias[hv];
    constexpr float L2_EPS = leansonic::verified::kDory2L2Eps1465;
    constexpr float Q_SCALE = leansonic::verified::kDory2QScale1465;

    for (int t = 0; t < B; ++t) {
        float g = a_neg_exp * dory2_softplus(a_buf[(size_t)t * 96 + hv] + dt_b);
        float decay = __expf(g);
        #pragma unroll
        for (int k = 0; k < 32; ++k) s[k] *= decay;

        for (int step = 0; step < 3; ++step) {
            const float* k_ptr = k_buf + (((size_t)t * 3 + step) * 8 + hk) * 64;
            float k0 = k_ptr[tid];
            float k1 = k_ptr[tid + 32];
            float ks2 = k0 * k0 + k1 * k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
            }
            float k_inv = rsqrtf(ks2 + L2_EPS);
            sm_k[tid]      = k0 * k_inv;
            sm_k[tid + 32] = k1 * k_inv;
            __syncwarp();

            float sk = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                sk = fmaf(sm_k[k_off + k], s[k], sk);
            }
            sk += __shfl_xor_sync(0xFFFFFFFFu, sk, 16);

            float beta = dory2_sigmoid(b_buf[((size_t)t * 3 + step) * 96 + hv]);
            float v_val = v_buf[(((size_t)t * 3 + step) * 96 + hv) * 32 + d];
            float err = beta * (v_val - sk);
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                s[k] = fmaf(sm_k[k_off + k], err, s[k]);
            }
            __syncwarp();
        }

        const float* q_ptr = q_buf + ((size_t)t * 8 + hk) * 64;
        float q0 = q_ptr[tid];
        float q1 = q_ptr[tid + 32];
        float qs2 = q0 * q0 + q1 * q1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qs2 += __shfl_xor_sync(0xFFFFFFFFu, qs2, off);
        }
        float q_inv = rsqrtf(qs2 + L2_EPS) * Q_SCALE;
        sm_k[tid]      = q0 * q_inv;
        sm_k[tid + 32] = q1 * q_inv;
        __syncwarp();

        float o = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            o = fmaf(sm_k[k_off + k], s[k], o);
        }
        o += __shfl_xor_sync(0xFFFFFFFFu, o, 16);
        if (k_half == 0) {
            out_buf[((size_t)t * 96 + hv) * 32 + d] = o;
        }
        if (hist_s != nullptr && t < hist_rows) {
            float* hp_base = hist_s + ((size_t)t * 96 + hv) * 64 * 32 + d;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                hp_base[(k_off + k) * 32] = s[k];
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        head_base[(k_off + k) * 32] = s[k];
    }
}

// ============================================================================
// 7b. Issue `#1682`: Multi-Slot (`C = 1..16`) Per-Slot Conv1d + 3-Householder GDP
//     Uses Lean-verified bijective pointer table `seq_slot * 56 + gdp_slot` (`0` cross-slot alias,
//     `100% 0-ULP` bit-exact with `B = 1` Solo decode).
// ============================================================================

extern "C" __global__ void dory2_conv1d_silu_multislot_1682_f32(
    float* __restrict__ v_buf,              // [B, 9216]
    float* __restrict__ k_buf,              // [B, 1536]
    float* __restrict__ q_buf,              // [B, 512]
    const float* __restrict__ conv_w,       // [11264, 4]
    const uint64_t* __restrict__ conv_ptrs, // [max_slots, 56]
    const int32_t* __restrict__ d_slot_ids, // [B]
    int gdp_slot,
    int B
) {
    constexpr int V_CH = leansonic::verified::kDory2GdpVCh1465;
    constexpr int K_CH = leansonic::verified::kDory2GdpKCh1465;
    constexpr int Q_CH = leansonic::verified::kDory2GdpQCh1465;
    constexpr int TOTAL_CH = leansonic::verified::kDory2GdpTotalCh1465;
    constexpr int GDP_SLOTS = leansonic::verified::kDory2TargetGdpSlots1682;

    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (c >= TOTAL_CH || r >= B) return;

    int seq_slot = d_slot_ids[r];
    float* conv_state = reinterpret_cast<float*>(
        conv_ptrs[(size_t)seq_slot * GDP_SLOTS + (size_t)gdp_slot]
    );

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    float s0 = conv_state[0 * TOTAL_CH + c];
    float s1 = conv_state[1 * TOTAL_CH + c];
    float s2 = conv_state[2 * TOTAL_CH + c];

    float x;
    if (c < V_CH) {
        x = v_buf[(size_t)r * V_CH + c];
    } else if (c < V_CH + K_CH) {
        x = k_buf[(size_t)r * K_CH + (c - V_CH)];
    } else {
        x = q_buf[(size_t)r * Q_CH + (c - V_CH - K_CH)];
    }
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    float sy = dory2_silu(y);
    if (c < V_CH) {
        v_buf[(size_t)r * V_CH + c] = sy;
    } else if (c < V_CH + K_CH) {
        k_buf[(size_t)r * K_CH + (c - V_CH)] = sy;
    } else {
        q_buf[(size_t)r * Q_CH + (c - V_CH - K_CH)] = sy;
    }
    conv_state[0 * TOTAL_CH + c] = s1;
    conv_state[1 * TOTAL_CH + c] = s2;
    conv_state[2 * TOTAL_CH + c] = x;
}

extern "C" __global__ void dory2_gdp_rect_3h_multislot_1682_f32(
    const float* __restrict__ q_buf,        // [B, 8, 64]
    const float* __restrict__ k_buf,        // [B, 3, 8, 64]
    const float* __restrict__ v_buf,        // [B, 3, 96, 32]
    const float* __restrict__ a_buf,        // [B, 96]
    const float* __restrict__ b_buf,        // [B, 3, 96]
    const float* __restrict__ ssm_a,        // [96]
    const float* __restrict__ ssm_dt_bias,  // [96]
    const uint64_t* __restrict__ gdp_ptrs,  // [max_slots, 56]
    const int32_t* __restrict__ d_slot_ids, // [B]
    float* __restrict__ out_buf,            // [B, 96, 32]
    int gdp_slot,
    int B
) {
    constexpr int GDP_SLOTS = leansonic::verified::kDory2TargetGdpSlots1682;
    constexpr float L2_EPS = leansonic::verified::kDory2L2Eps1465;
    constexpr float Q_SCALE = leansonic::verified::kDory2QScale1465;

    int hv = blockIdx.x; // 0..95
    int r = blockIdx.y;  // 0..B-1
    int hk = hv / 12;    // 0..7
    int d = threadIdx.x; // 0..31
    if (hv >= 96 || r >= B) return;

    __shared__ float sm_k[64];

    int seq_slot = d_slot_ids[r];
    float* state_s = reinterpret_cast<float*>(
        gdp_ptrs[(size_t)seq_slot * GDP_SLOTS + (size_t)gdp_slot]
    );
    float* head_base = state_s + (size_t)hv * 64 * 32 + d;
    float s[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        s[k] = head_base[k * 32];
    }

    float g = ssm_a[hv] * dory2_softplus(a_buf[(size_t)r * 96 + hv] + ssm_dt_bias[hv]);
    float decay = __expf(g);
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        s[k] *= decay;
    }

    for (int step = 0; step < 3; ++step) {
        const float* k_ptr = k_buf + (((size_t)r * 3 + step) * 8 + hk) * 64;
        float k0 = k_ptr[d];
        float k1 = k_ptr[d + 32];
        float ks2 = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
        }
        float k_inv = rsqrtf(ks2 + L2_EPS);
        sm_k[d]      = k0 * k_inv;
        sm_k[d + 32] = k1 * k_inv;
        __syncwarp();

        float sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            sk = fmaf(sm_k[k], s[k], sk);
        }
        float beta = dory2_sigmoid(b_buf[((size_t)r * 3 + step) * 96 + hv]);
        float v_val = v_buf[(((size_t)r * 3 + step) * 96 + hv) * 32 + d];
        float err = beta * (v_val - sk);
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            s[k] = fmaf(sm_k[k], err, s[k]);
        }
        __syncwarp();
    }

    const float* q_ptr = q_buf + ((size_t)r * 8 + hk) * 64;
    float q0 = q_ptr[d];
    float q1 = q_ptr[d + 32];
    float qs2 = q0 * q0 + q1 * q1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qs2 += __shfl_xor_sync(0xFFFFFFFFu, qs2, off);
    }
    float q_inv = rsqrtf(qs2 + L2_EPS) * Q_SCALE;
    sm_k[d]      = q0 * q_inv;
    sm_k[d + 32] = q1 * q_inv;
    __syncwarp();

    float o = 0.0f;
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        o = fmaf(sm_k[k], s[k], o);
    }
    out_buf[((size_t)r * 96 + hv) * 32 + d] = o;

    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        head_base[k * 32] = s[k];
    }
}

extern "C" __global__ void dory2_gdp_rect_3h_192cta_multislot_1682_f32(
    const float* __restrict__ q_buf,
    const float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    const uint64_t* __restrict__ gdp_ptrs,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ out_buf,
    int gdp_slot,
    int B
) {
    constexpr int GDP_SLOTS = leansonic::verified::kDory2TargetGdpSlots1682;
    constexpr float L2_EPS = leansonic::verified::kDory2L2Eps1465;
    constexpr float Q_SCALE = leansonic::verified::kDory2QScale1465;

    int hv = blockIdx.x >> 1;      // 0..95
    int d_half = blockIdx.x & 1;   // 0..1
    int r = blockIdx.y;            // 0..B-1
    int hk = hv / 12;              // 0..7
    int tid = threadIdx.x;         // 0..31
    int d_local = tid & 15;        // 0..15
    int k_half = tid >> 4;         // 0..1
    int d = d_half * 16 + d_local;
    int k_off = k_half * 32;
    if (hv >= 96 || r >= B) return;

    __shared__ float sm_k[64];

    int seq_slot = d_slot_ids[r];
    float* state_s = reinterpret_cast<float*>(
        gdp_ptrs[(size_t)seq_slot * GDP_SLOTS + (size_t)gdp_slot]
    );
    float* head_base = state_s + (size_t)hv * 64 * 32 + d;
    float s[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        s[k] = head_base[(k_off + k) * 32];
    }

    float g = ssm_a[hv] * dory2_softplus(a_buf[(size_t)r * 96 + hv] + ssm_dt_bias[hv]);
    float decay = __expf(g);
    #pragma unroll
    for (int k = 0; k < 32; ++k) s[k] *= decay;

    for (int step = 0; step < 3; ++step) {
        const float* k_ptr = k_buf + (((size_t)r * 3 + step) * 8 + hk) * 64;
        float k0 = k_ptr[tid];
        float k1 = k_ptr[tid + 32];
        float ks2 = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
        }
        float k_inv = rsqrtf(ks2 + L2_EPS);
        sm_k[tid]      = k0 * k_inv;
        sm_k[tid + 32] = k1 * k_inv;
        __syncwarp();

        float sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            sk = fmaf(sm_k[k_off + k], s[k], sk);
        }
        sk += __shfl_xor_sync(0xFFFFFFFFu, sk, 16);

        float beta = dory2_sigmoid(b_buf[((size_t)r * 3 + step) * 96 + hv]);
        float v_val = v_buf[(((size_t)r * 3 + step) * 96 + hv) * 32 + d];
        float err = beta * (v_val - sk);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            s[k] = fmaf(sm_k[k_off + k], err, s[k]);
        }
        __syncwarp();
    }

    const float* q_ptr = q_buf + ((size_t)r * 8 + hk) * 64;
    float q0 = q_ptr[tid];
    float q1 = q_ptr[tid + 32];
    float qs2 = q0 * q0 + q1 * q1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qs2 += __shfl_xor_sync(0xFFFFFFFFu, qs2, off);
    }
    float q_inv = rsqrtf(qs2 + L2_EPS) * Q_SCALE;
    sm_k[tid]      = q0 * q_inv;
    sm_k[tid + 32] = q1 * q_inv;
    __syncwarp();

    float o = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        o = fmaf(sm_k[k_off + k], s[k], o);
    }
    o += __shfl_xor_sync(0xFFFFFFFFu, o, 16);
    if (k_half == 0) {
        out_buf[((size_t)r * 96 + hv) * 32 + d] = o;
    }

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        head_base[(k_off + k) * 32] = s[k];
    }
}

// ============================================================================
// 8C. `#1452` Track 1A-v2: `HMMA.16816` FP16 (10-bit mantissa) Chunk-16 WY-GDP + `H_k = 8` Pre-Norm!
//     - Kernel 0 (`dory2_gdp_wy_norm_qk_f16`): `12x` less Q/K L2-norm work (`grid = (8, n_chunks)`)
//     - Kernel 1 (`dory2_gdp_wy_prep_f16_c16`): `HMMA.16816` FP16 (`4x` faster TC, `2x` less wy_ws,
//       `8x` tighter mantissa than BF16, `23,040 B <= 31,744 B` SMEM, exact FP32 `(I + L)^-1`)
//     - Kernel 2 (`dory2_gdp_wy_scan_f16_c16`): `HMMA.16816` FP16 + `uint4` coalesced loads +
//       exact FP32 recurrent state `s_s_f32[16][68]` (`19,008 B <= 31,744 B` SMEM)!
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 4) dory2_gdp_wy_norm_qk_f16(
    const float* __restrict__ conv_out, // optional [B, 11264]
    const float* __restrict__ q_buf,    // [B, 8, 64]
    const float* __restrict__ k_buf,    // [B, 3, 8, 64]
    uint16_t* __restrict__ kn_f16,      // [n_chunks, 8, 48, 64] FP16
    uint16_t* __restrict__ qn_f16,      // [n_chunks, 8, 16, 64] FP16
    int B
) {
    const int hk = blockIdx.x; // 0..7
    const int c = blockIdx.y;  // 0..n_chunks-1
    const int n_chunks = (B + 15) >> 4;
    if (hk >= 8 || c >= n_chunks) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t0 = c * 16;
    const int live_t = (B - t0 < 16) ? (B - t0) : 16;
    constexpr float L2_EPS = leansonic::verified::kDory2L2Eps1465;

    const size_t ch_hk = (size_t)c * 8 + hk;
    uint16_t* k_dst = kn_f16 + ch_hk * (48 * 64);
    uint16_t* q_dst = qn_f16 + ch_hk * (16 * 64);

    for (int m = warp; m < 48; m += 4) {
        const int dt = m / 3;
        const int j = m - dt * 3;
        if (dt < live_t) {
            const float* k_ptr = (conv_out != nullptr)
                ? (conv_out + (size_t)(t0 + dt) * 11264 + 9216 + (j * 8 + hk) * 64)
                : (k_buf + (((size_t)(t0 + dt) * 3 + j) * 8 + hk) * 64);
            float k0 = k_ptr[lane];
            float k1 = k_ptr[lane + 32];
            float ks2 = k0 * k0 + k1 * k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
            float inv = rsqrtf(ks2 + L2_EPS);
            k_dst[m * 64 + lane]      = dory2_f32_to_f16(k0 * inv);
            k_dst[m * 64 + lane + 32] = dory2_f32_to_f16(k1 * inv);
        } else {
            k_dst[m * 64 + lane]      = 0u;
            k_dst[m * 64 + lane + 32] = 0u;
        }
    }
    for (int dt = warp; dt < 16; dt += 4) {
        if (dt < live_t) {
            const float* q_ptr = (conv_out != nullptr)
                ? (conv_out + (size_t)(t0 + dt) * 11264 + 10752 + hk * 64)
                : (q_buf + ((size_t)(t0 + dt) * 8 + hk) * 64);
            float q0 = q_ptr[lane];
            float q1 = q_ptr[lane + 32];
            float qs2 = q0 * q0 + q1 * q1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qs2 += __shfl_xor_sync(0xFFFFFFFFu, qs2, off);
            float inv = rsqrtf(qs2 + L2_EPS);
            q_dst[dt * 64 + lane]      = dory2_f32_to_f16(q0 * inv);
            q_dst[dt * 64 + lane + 32] = dory2_f32_to_f16(q1 * inv);
        } else {
            q_dst[dt * 64 + lane]      = 0u;
            q_dst[dt * 64 + lane + 32] = 0u;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) dory2_gdp_wy_prep_f16_c16(
    const float* __restrict__ conv_out,
    const float* __restrict__ v_buf,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    const uint16_t* __restrict__ kn_f16,  // [n_chunks, 8, 48, 64] FP16
    const uint16_t* __restrict__ qn_f16,  // [n_chunks, 8, 16, 64] FP16
    uint16_t* __restrict__ wy_f16_ws,     // W[48*64] + U[48*32] + T[16*48] in FP16
    float* __restrict__ wy_g_f32,         // [n_chunks, 96, 16] FP32
    int B
) {
    const int hv = blockIdx.x;
    const int c = blockIdx.y;
    const int n_chunks = (B + 15) >> 4;
    if (hv >= 96 || c >= n_chunks) return;

    const int hk = hv / 12;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid4 = lane & 3;
    const int t0 = c * 16;
    const int live_t = (B - t0 < 16) ? (B - t0) : 16;

    const size_t total_ch = (size_t)n_chunks * 96;
    const size_t ch_idx = (size_t)c * 96 + hv;
    uint16_t* W_out = wy_f16_ws + ch_idx * (48 * 64);
    uint16_t* U_out = wy_f16_ws + total_ch * (48 * 64) + ch_idx * (48 * 32);
    uint16_t* T_out = wy_f16_ws + total_ch * (48 * 64 + 48 * 32) + ch_idx * (16 * 48);
    float* G_out = wy_g_f32 + ch_idx * 16;

    const size_t ch_hk = (size_t)c * 8 + hk;
    const uint16_t* K_in = kn_f16 + ch_hk * (48 * 64);
    const uint16_t* Q_in = qn_f16 + ch_hk * (16 * 64);

    __shared__ uint16_t s_k[48][64];  //  6,144 B
    __shared__ uint16_t s_q[16][64];  //  2,048 B
    __shared__ float s_a[48][52];     //  9,984 B
    __shared__ uint16_t s_ab[48][48]; //  4,608 B
    __shared__ float s_beta[48];      //    192 B
    __shared__ float s_g[16];         //     64 B

    // 1. Vectorized uint4 loads of K_in[48,64] and Q_in[16,64] + beta & cumulative g
    if (tid < 48) {
        const int dt = tid / 3;
        const int j = tid - dt * 3;
        s_beta[tid] = (dt < live_t)
            ? dory2_sigmoid(b_buf[((size_t)(t0 + dt) * 3 + j) * 96 + hv])
            : 0.0f;
    }
    if (tid == 0) {
        const float a_neg_exp = ssm_a[hv];
        const float dt_b = ssm_dt_bias[hv];
        float acc_g = 0.0f;
        for (int dt = 0; dt < 16; ++dt) {
            if (dt < live_t) {
                acc_g += a_neg_exp * dory2_softplus(a_buf[(size_t)(t0 + dt) * 96 + hv] + dt_b);
            }
            s_g[dt] = acc_g;
            G_out[dt] = acc_g;
        }
    }
    for (int idx = tid; idx < 48 * 8; idx += 128) {
        const int m = idx >> 3;
        const int c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&s_k[m][c8]) = *reinterpret_cast<const uint4*>(K_in + m * 64 + c8);
    }
    {
        const int dt = tid >> 3;
        const int c8 = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(&s_q[dt][c8]) = *reinterpret_cast<const uint4*>(Q_in + dt * 64 + c8);
    }
    __syncthreads();

    // 2. Strictly lower-triangular L = diag(beta) * exp(g[m/3]-g[p/3]) * (K @ K^T) via HMMA.16816 FP16!
    for (int tile = warp; tile < 18; tile += 4) {
        const int mt = tile / 6;
        const int nt = tile - mt * 6;
        const int m_base = mt * 16;
        const int n_base = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (n_base < m_base + 16) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                const int kc = kk + tid4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[m_base + grp][kc]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[m_base + grp + 8][kc]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[m_base + grp][kc + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[m_base + grp + 8][kc + 8]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n_base + grp][kc]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[n_base + grp][kc + 8]);
                dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
            }
        }
        const int r0 = m_base + grp;
        const int r1 = r0 + 8;
        const int p0 = n_base + 2 * tid4;
        const int p1 = p0 + 1;
        s_a[r0][p0] = (p0 < r0) ? (s_beta[r0] * __expf(s_g[r0 / 3] - s_g[p0 / 3]) * acc[0]) : ((p0 == r0) ? 1.0f : 0.0f);
        s_a[r0][p1] = (p1 < r0) ? (s_beta[r0] * __expf(s_g[r0 / 3] - s_g[p1 / 3]) * acc[1]) : ((p1 == r0) ? 1.0f : 0.0f);
        s_a[r1][p0] = (p0 < r1) ? (s_beta[r1] * __expf(s_g[r1 / 3] - s_g[p0 / 3]) * acc[2]) : ((p0 == r1) ? 1.0f : 0.0f);
        s_a[r1][p1] = (p1 < r1) ? (s_beta[r1] * __expf(s_g[r1 / 3] - s_g[p1 / 3]) * acc[3]) : ((p1 == r1) ? 1.0f : 0.0f);
    }
    __syncthreads();

    // 3. Exact FP32 Block-3x3 Parallel 16x16 Inversion of (I + L)^-1:
    //    Step 3a: Warps 0, 1, 2 invert the three 16x16 diagonal blocks A00, A11, A22 IN PARALLEL
    //             in 15 warp-local steps (`__syncwarp`, 0 CTA barriers!).
    if (warp < 3) {
        const int base = warp * 16;
        for (int m = 1; m < 16; ++m) {
            float val = 0.0f;
            if (lane < m) {
                float sum = s_a[base + m][base + lane];
                for (int q = lane + 1; q < m; ++q) {
                    sum = fmaf(s_a[base + m][base + q], s_a[base + q][base + lane], sum);
                }
                val = -sum;
            }
            __syncwarp();
            if (lane < m) s_a[base + m][base + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();
    //    Step 3b: Compute T10 = L10*A00, T21 = L21*A11, T20 = L20*A00 across all 128 threads
    //             (2 elements/thread per 16x16 block, exploiting lower-triangular A_kk -> q >= c).
    {
        const int c = tid & 15;
        const int r0 = tid >> 4;     // 0..7
        const int r1 = r0 + 8;       // 8..15
        float t10_0 = 0.0f, t10_1 = 0.0f;
        float t21_0 = 0.0f, t21_1 = 0.0f;
        float t20_0 = 0.0f, t20_1 = 0.0f;
        for (int q = c; q < 16; ++q) {
            const float a00 = s_a[q][c];
            const float a11 = s_a[16 + q][16 + c];
            t10_0 = fmaf(s_a[16 + r0][q], a00, t10_0);
            t10_1 = fmaf(s_a[16 + r1][q], a00, t10_1);
            t21_0 = fmaf(s_a[32 + r0][16 + q], a11, t21_0);
            t21_1 = fmaf(s_a[32 + r1][16 + q], a11, t21_1);
            t20_0 = fmaf(s_a[32 + r0][q], a00, t20_0);
            t20_1 = fmaf(s_a[32 + r1][q], a00, t20_1);
        }
        __syncthreads();
        s_a[16 + r0][c]      = t10_0;
        s_a[16 + r1][c]      = t10_1;
        s_a[32 + r0][16 + c] = t21_0;
        s_a[32 + r1][16 + c] = t21_1;
        s_a[32 + r0][c]      = t20_0;
        s_a[32 + r1][c]      = t20_1;
        __syncthreads();
        //    Step 3c: A21 = -A22*T21 and U20 = -A22*T20 (exact FP32, A22 lower-triangular -> q <= r)
        float a21_0 = 0.0f, a21_1 = 0.0f;
        float u20_0 = 0.0f, u20_1 = 0.0f;
        for (int q = 0; q <= r0; ++q) {
            const float a22 = s_a[32 + r0][32 + q];
            a21_0 = fmaf(a22, s_a[32 + q][16 + c], a21_0);
            u20_0 = fmaf(a22, s_a[32 + q][c], u20_0);
        }
        for (int q = 0; q <= r1; ++q) {
            const float a22 = s_a[32 + r1][32 + q];
            a21_1 = fmaf(a22, s_a[32 + q][16 + c], a21_1);
            u20_1 = fmaf(a22, s_a[32 + q][c], u20_1);
        }
        __syncthreads();
        s_a[32 + r0][16 + c] = -a21_0;
        s_a[32 + r1][16 + c] = -a21_1;
        s_a[32 + r0][c]      = -u20_0;
        s_a[32 + r1][c]      = -u20_1;
        __syncthreads();
        //    Step 3d: A20 = U20 - A21*T10 and A10 = -A11*T10 (using identity L21*A10 = -T21*T10!)
        float a20_0 = s_a[32 + r0][c];
        float a20_1 = s_a[32 + r1][c];
        float a10_0 = 0.0f, a10_1 = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            const float t10 = s_a[16 + q][c];
            a20_0 = fmaf(-s_a[32 + r0][16 + q], t10, a20_0);
            a20_1 = fmaf(-s_a[32 + r1][16 + q], t10, a20_1);
            if (q <= r0) a10_0 = fmaf(s_a[16 + r0][16 + q], t10, a10_0);
            if (q <= r1) a10_1 = fmaf(s_a[16 + r1][16 + q], t10, a10_1);
        }
        __syncthreads();
        s_a[32 + r0][c] = a20_0;
        s_a[32 + r1][c] = a20_1;
        s_a[16 + r0][c] = -a10_0;
        s_a[16 + r1][c] = -a10_1;
        __syncthreads();
    }
    // Pack A -> s_ab[48][48] FP16
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        const int r = idx / 48;
        const int col = idx - r * 48;
        s_ab[r][col] = dory2_f32_to_f16(s_a[r][col]);
    }

    // 4. Causal decayed T_out[16, 48] = f16(exp(g[t] - g[p/3]) * (Q @ K^T)) via HMMA.16816 FP16!
    for (int nt = warp; nt < 6; nt += 4) {
        const int n_base = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const int kc = kk + tid4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][kc]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kc]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][kc + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kc + 8]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n_base + grp][kc]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[n_base + grp][kc + 8]);
            dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = grp;
        const int r1 = grp + 8;
        const int p0 = n_base + 2 * tid4;
        const int p1 = p0 + 1;
        uint16_t t00 = (p0 < 3 * (r0 + 1)) ? dory2_f32_to_f16(__expf(s_g[r0] - s_g[p0 / 3]) * acc[0]) : 0u;
        uint16_t t01 = (p1 < 3 * (r0 + 1)) ? dory2_f32_to_f16(__expf(s_g[r0] - s_g[p1 / 3]) * acc[1]) : 0u;
        uint16_t t10 = (p0 < 3 * (r1 + 1)) ? dory2_f32_to_f16(__expf(s_g[r1] - s_g[p0 / 3]) * acc[2]) : 0u;
        uint16_t t11 = (p1 < 3 * (r1 + 1)) ? dory2_f32_to_f16(__expf(s_g[r1] - s_g[p1 / 3]) * acc[3]) : 0u;
        *reinterpret_cast<uint32_t*>(&T_out[r0 * 48 + p0]) = (uint32_t)t00 | ((uint32_t)t01 << 16);
        *reinterpret_cast<uint32_t*>(&T_out[r1 * 48 + p0]) = (uint32_t)t10 | ((uint32_t)t11 << 16);
    }
    __syncthreads();

    // 5. Transpose & scale s_k -> s_kt[64][50] (aliasing dead s_a[48][52] = 9,984 B!)
    //    Single 32-bit LDS.32 for b0/b1 with ZERO SMEM bank conflicts (gcd(25, 32) = 1)!
    uint16_t* s_kt = reinterpret_cast<uint16_t*>(&s_a[0][0]);
    for (int m = warp; m < 48; m += 4) {
        const float sc = s_beta[m] * __expf(s_g[m / 3]);
        s_kt[lane * 50 + m]        = dory2_f32_to_f16(dory2_fp16_to_f32(s_k[m][lane]) * sc);
        s_kt[(lane + 32) * 50 + m] = dory2_f32_to_f16(dory2_fp16_to_f32(s_k[m][lane + 32]) * sc);
    }
    __syncthreads();

    for (int tile = warp; tile < 24; tile += 4) {
        const int mt = tile >> 3;
        const int nt = tile & 7;
        const int m_base = mt * 16;
        const int n_base = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            if (kk >= m_base + 16) break;
            const int kc = kk + tid4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp][kc]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp + 8][kc]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp][kc + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp + 8][kc + 8]);
            const int nc = n_base + grp;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kt[nc * 50 + kc]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kt[nc * 50 + kc + 8]);
            dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = m_base + grp;
        const int r1 = r0 + 8;
        const int col = n_base + 2 * tid4;
        *reinterpret_cast<uint32_t*>(&W_out[r0 * 64 + col]) =
            (uint32_t)dory2_f32_to_f16(acc[0]) | ((uint32_t)dory2_f32_to_f16(acc[1]) << 16);
        *reinterpret_cast<uint32_t*>(&W_out[r1 * 64 + col]) =
            (uint32_t)dory2_f32_to_f16(acc[2]) | ((uint32_t)dory2_f32_to_f16(acc[3]) << 16);
    }
    __syncthreads();

    // 6. V_scaled transposed -> s_kt[32][50] -> U_out[48, 32] = f16(A @ V_scaled) via HMMA.16816!
    for (int m = warp; m < 48; m += 4) {
        const int dt = m / 3;
        const int j = m - dt * 3;
        if (dt < live_t) {
            const float* v_ptr = (conv_out != nullptr)
                ? (conv_out + (size_t)(t0 + dt) * 11264 + (j * 96 + hv) * 32)
                : (v_buf + (((size_t)(t0 + dt) * 3 + j) * 96 + hv) * 32);
            s_kt[lane * 50 + m] = dory2_f32_to_f16(s_beta[m] * v_ptr[lane]);
        } else {
            s_kt[lane * 50 + m] = 0u;
        }
    }
    __syncthreads();

    for (int tile = warp; tile < 12; tile += 4) {
        const int mt = tile >> 2;
        const int nt = tile & 3;
        const int m_base = mt * 16;
        const int n_base = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            if (kk >= m_base + 16) break;
            const int kc = kk + tid4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp][kc]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp + 8][kc]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp][kc + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_ab[m_base + grp + 8][kc + 8]);
            const int nc = n_base + grp;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kt[nc * 50 + kc]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kt[nc * 50 + kc + 8]);
            dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = m_base + grp;
        const int r1 = r0 + 8;
        const int col = n_base + 2 * tid4;
        *reinterpret_cast<uint32_t*>(&U_out[r0 * 32 + col]) =
            (uint32_t)dory2_f32_to_f16(acc[0]) | ((uint32_t)dory2_f32_to_f16(acc[1]) << 16);
        *reinterpret_cast<uint32_t*>(&U_out[r1 * 32 + col]) =
            (uint32_t)dory2_f32_to_f16(acc[2]) | ((uint32_t)dory2_f32_to_f16(acc[3]) << 16);
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) dory2_gdp_wy_scan_f16_c16(
    const uint16_t* __restrict__ kn_f16,    // [n_chunks, 8, 48, 64] FP16
    const uint16_t* __restrict__ qn_f16,    // [n_chunks, 8, 16, 64] FP16
    const uint16_t* __restrict__ wy_f16_ws, // W, U, T in FP16
    const float* __restrict__ wy_g_f32,     // [n_chunks, 96, 16] FP32
    float* __restrict__ state_s,            // [96, 64, 32] FP32 D-coalesced
    float* __restrict__ out_buf,            // [B, 96, 32] FP32
    int B
) {
    const int hv = blockIdx.x;
    const int sp = blockIdx.y; // 0..1 -> 192 CTAs!
    if (hv >= 96 || sp >= 2) return;

    const int hk = hv / 12;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid4 = lane & 3;
    const int v_base = sp * 16;
    const int n_chunks = (B + 15) >> 4;
    const size_t total_ch = (size_t)n_chunks * 96;
    constexpr float Q_SCALE = leansonic::verified::kDory2QScale1465;

    const uint16_t* W_base = wy_f16_ws;
    const uint16_t* U_base = wy_f16_ws + total_ch * (48 * 64);
    const uint16_t* T_base = wy_f16_ws + total_ch * (48 * 64 + 48 * 32);

    __shared__ float s_s_f32[16][68];   //  4,352 B (exact FP32 state!)
    __shared__ uint16_t s_s_h[16][64];  //  2,048 B (FP16 state shadow)
    __shared__ uint16_t s_wk[64][50];   //  6,400 B (W[48][64] -> Q[16][64] -> K^T[64][50], 0-bank-conflict!)
    __shared__ float s_u_f32[16][52];   //  3,328 B (exact FP32 U_true^T!)
    __shared__ uint16_t s_ut[16][48];   //  1,536 B (FP16 U_true^T / U_decayed^T)
    __shared__ uint16_t s_tqk[16][48];  //  1,536 B (FP16 T_qk)
    __shared__ float s_g[16];           //     64 B
    uint16_t* s_wk_raw = &s_wk[0][0];

    float* S_head = state_s + (size_t)hv * 64 * 32;
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int k = idx >> 4;
        const int v = idx & 15;
        float val = S_head[k * 32 + v_base + v];
        s_s_f32[v][k] = val;
        s_s_h[v][k] = dory2_f32_to_f16(val);
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * 16;
        const int live_t = (B - t0 < 16) ? (B - t0) : 16;
        const size_t ch_idx = (size_t)c * 96 + hv;
        const size_t ch_hk = (size_t)c * 8 + hk;
        const uint16_t* W_ch = W_base + ch_idx * (48 * 64);
        const uint16_t* U_ch = U_base + ch_idx * (48 * 32);
        const uint16_t* T_ch = T_base + ch_idx * (16 * 48);
        const float* G_ch = wy_g_f32 + ch_idx * 16;
        const uint16_t* Q_ch = qn_f16 + ch_hk * (16 * 64);
        const uint16_t* K_ch = kn_f16 + ch_hk * (48 * 64);

        // 1. Load s_g[16] and uint4-vectorized W_ch[48][64] into s_wk_raw
        if (tid < 16) s_g[tid] = G_ch[tid];
        for (int idx = tid; idx < 48 * 8; idx += 128) {
            const int m = idx >> 3;
            const int c8 = (idx & 7) << 3;
            *reinterpret_cast<uint4*>(&s_wk_raw[m * 64 + c8]) = *reinterpret_cast<const uint4*>(W_ch + m * 64 + c8);
        }
        __syncthreads();

        // 2. U_true^T[16, 48] = U_ch^T - S @ W_ch^T via HMMA.16816 FP16!
        for (int nt = warp; nt < 6; nt += 4) {
            const int n_base = nt * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                const int kc = kk + tid4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_s_h[grp][kc]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_s_h[grp + 8][kc]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_s_h[grp][kc + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_s_h[grp + 8][kc + 8]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_wk_raw[(n_base + grp) * 64 + kc]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_wk_raw[(n_base + grp) * 64 + kc + 8]);
                dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
            }
            const int v0 = grp;
            const int v1 = grp + 8;
            const int m0 = n_base + 2 * tid4;
            const int m1 = m0 + 1;
            float u00 = dory2_fp16_to_f32(U_ch[m0 * 32 + v_base + v0]) - acc[0];
            float u01 = dory2_fp16_to_f32(U_ch[m1 * 32 + v_base + v0]) - acc[1];
            float u10 = dory2_fp16_to_f32(U_ch[m0 * 32 + v_base + v1]) - acc[2];
            float u11 = dory2_fp16_to_f32(U_ch[m1 * 32 + v_base + v1]) - acc[3];
            s_u_f32[v0][m0] = u00; s_u_f32[v0][m1] = u01;
            s_u_f32[v1][m0] = u10; s_u_f32[v1][m1] = u11;
            *reinterpret_cast<uint32_t*>(&s_ut[v0][m0]) =
                (uint32_t)dory2_f32_to_f16(u00) | ((uint32_t)dory2_f32_to_f16(u01) << 16);
            *reinterpret_cast<uint32_t*>(&s_ut[v1][m0]) =
                (uint32_t)dory2_f32_to_f16(u10) | ((uint32_t)dory2_f32_to_f16(u11) << 16);
        }
        __syncthreads();

        // 3. Load T_ch[16,48] (uint4!) and Q_scaled[16,64] = exp(g[dt]) * Q_norm (from L2-cached Q_ch!)
        if (tid < 96) {
            const int tr = tid / 6;
            const int tc8 = (tid - tr * 6) << 3;
            *reinterpret_cast<uint4*>(&s_tqk[tr][tc8]) = *reinterpret_cast<const uint4*>(T_ch + tr * 48 + tc8);
        }
        {
            const int dt = tid >> 3;
            const int c8 = (tid & 7) << 3;
            const float eg = __expf(s_g[dt]);
            uint4 qv = *reinterpret_cast<const uint4*>(Q_ch + dt * 64 + c8);
            uint4 qo;
            qo.x = (uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.x & 0xFFFFu)) * eg) |
                   ((uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.x >> 16)) * eg) << 16);
            qo.y = (uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.y & 0xFFFFu)) * eg) |
                   ((uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.y >> 16)) * eg) << 16);
            qo.z = (uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.z & 0xFFFFu)) * eg) |
                   ((uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.z >> 16)) * eg) << 16);
            qo.w = (uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.w & 0xFFFFu)) * eg) |
                   ((uint32_t)dory2_f32_to_f16(dory2_fp16_to_f32((uint16_t)(qv.w >> 16)) * eg) << 16);
            *reinterpret_cast<uint4*>(&s_wk_raw[dt * 64 + c8]) = qo;
        }
        __syncthreads();

        // 4. O[16, 16] = Q_scaled @ S^T + T_qk @ U_true via HMMA.16816 FP16!
        if (warp < 2) {
            const int n_base = warp * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                const int kc = kk + tid4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_wk_raw[grp * 64 + kc]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_wk_raw[(grp + 8) * 64 + kc]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_wk_raw[grp * 64 + kc + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_wk_raw[(grp + 8) * 64 + kc + 8]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_s_h[n_base + grp][kc]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_s_h[n_base + grp][kc + 8]);
                dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const int kc = kk + tid4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_tqk[grp][kc]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_tqk[grp + 8][kc]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_tqk[grp][kc + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_tqk[grp + 8][kc + 8]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_ut[n_base + grp][kc]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_ut[n_base + grp][kc + 8]);
                dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
            }
            const int tr0 = grp;
            const int tr1 = grp + 8;
            const int vc0 = v_base + n_base + 2 * tid4;
            if (tr0 < live_t) {
                out_buf[((size_t)(t0 + tr0) * 96 + hv) * 32 + vc0]     = acc[0] * Q_SCALE;
                out_buf[((size_t)(t0 + tr0) * 96 + hv) * 32 + vc0 + 1] = acc[1] * Q_SCALE;
            }
            if (tr1 < live_t) {
                out_buf[((size_t)(t0 + tr1) * 96 + hv) * 32 + vc0]     = acc[2] * Q_SCALE;
                out_buf[((size_t)(t0 + tr1) * 96 + hv) * 32 + vc0 + 1] = acc[3] * Q_SCALE;
            }
        }
        __syncthreads();

        // 5. Scale s_u_f32 -> s_ut FP16 and load K_ch[48,64] transposed -> s_wk[64][50]!
        const float g_end = s_g[15];
        for (int idx = tid; idx < 16 * 48; idx += 128) {
            const int vr = idx / 48;
            const int mc = idx - vr * 48;
            s_ut[vr][mc] = dory2_f32_to_f16(s_u_f32[vr][mc] * __expf(g_end - s_g[mc / 3]));
        }
        for (int idx = tid; idx < 48 * 8; idx += 128) {
            const int m = idx >> 3;
            const int c8 = (idx & 7) << 3;
            uint4 kv = *reinterpret_cast<const uint4*>(K_ch + m * 64 + c8);
            s_wk[c8 + 0][m] = (uint16_t)(kv.x & 0xFFFFu);
            s_wk[c8 + 1][m] = (uint16_t)(kv.x >> 16);
            s_wk[c8 + 2][m] = (uint16_t)(kv.y & 0xFFFFu);
            s_wk[c8 + 3][m] = (uint16_t)(kv.y >> 16);
            s_wk[c8 + 4][m] = (uint16_t)(kv.z & 0xFFFFu);
            s_wk[c8 + 5][m] = (uint16_t)(kv.z >> 16);
            s_wk[c8 + 6][m] = (uint16_t)(kv.w & 0xFFFFu);
            s_wk[c8 + 7][m] = (uint16_t)(kv.w >> 16);
        }
        __syncthreads();

        // 6. S_f32[16, 64] = exp(g_end) * S_f32 + U_decayed^T @ K via HMMA.16816 FP16 (single LDS.32, 0 bank conflicts!)
        const float dec_end = __expf(g_end);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n_base = (warp * 2 + nt) * 8;
            const int col = n_base + 2 * tid4;
            float acc[4] = {
                s_s_f32[grp][col] * dec_end,
                s_s_f32[grp][col + 1] * dec_end,
                s_s_f32[grp + 8][col] * dec_end,
                s_s_f32[grp + 8][col + 1] * dec_end,
            };
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const int kc = kk + tid4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_ut[grp][kc]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_ut[grp + 8][kc]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_ut[grp][kc + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_ut[grp + 8][kc + 8]);
                const int nc = n_base + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_wk[nc][kc]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_wk[nc][kc + 8]);
                dory2_mma_f16_m16n8k16_f32(acc, a0, a1, a2, a3, b0, b1);
            }
            s_s_f32[grp][col]         = acc[0];
            s_s_f32[grp][col + 1]     = acc[1];
            s_s_f32[grp + 8][col]     = acc[2];
            s_s_f32[grp + 8][col + 1] = acc[3];
            *reinterpret_cast<uint32_t*>(&s_s_h[grp][col]) =
                (uint32_t)dory2_f32_to_f16(acc[0]) | ((uint32_t)dory2_f32_to_f16(acc[1]) << 16);
            *reinterpret_cast<uint32_t*>(&s_s_h[grp + 8][col]) =
                (uint32_t)dory2_f32_to_f16(acc[2]) | ((uint32_t)dory2_f32_to_f16(acc[3]) << 16);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int k = idx >> 4;
        const int v = idx & 15;
        S_head[k * 32 + v_base + v] = s_s_f32[v][k];
    }
}

// ============================================================================
// 9. Inner-Gated Group RMSNorm (Trap 2) + Optional Fused Q8_0 Quantize
//    grid = (8, B, 1), block = 256 (`GROUP_SZ = 384 = 12 * 32` blocks)
// ============================================================================

extern "C" __global__ void dory2_gated_group_rms_norm_q8_f32(
    float* __restrict__ o_buf,         // [B, 3072] in-place (or read-only when q8 != nullptr)
    const float* __restrict__ z_gate,  // [B, 3072]
    const float* __restrict__ norm_w,  // [3072]
    int8_t* __restrict__ q8_i8,        // optional [B, 3072]
    float* __restrict__ q8_scale,      // optional [B, 96]
    int B,
    float eps
) {
    constexpr int GROUP_SZ = leansonic::verified::kDory2GroupSz1465;
    int g = blockIdx.x; // 0..7
    int b = blockIdx.y;
    if (b >= B || g >= 8) return;

    int base = g * GROUP_SZ;
    float* orow = o_buf + (size_t)b * 3072 + base;
    const float* zrow = z_gate + (size_t)b * 3072 + base;
    const float* wrow = norm_w + base;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < GROUP_SZ; i += blockDim.x) {
        float gated = orow[i] * dory2_silu(zrow[i]);
        orow[i] = gated;
        ss += gated * gated;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / (float)GROUP_SZ + eps);
    }
    __syncthreads();
    float inv_rms = sm[0];

    int8_t* qi_row = (q8_i8 != nullptr) ? (q8_i8 + (size_t)b * 3072 + base) : nullptr;
    float* qs_row = (q8_scale != nullptr) ? (q8_scale + (size_t)b * 96 + g * 12) : nullptr;

    for (int bl = warp; bl < 12; bl += 8) {
        int col = (bl << 5) + lane;
        float u = orow[col] * inv_rms * wrow[col];
        if (qi_row != nullptr) {
            float amax = fabsf(u);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(u * inv_s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qi_row[col] = (int8_t)q;
            if (lane == 0) qs_row[bl] = scale;
        } else {
            orow[col] = u;
        }
    }
}

// ============================================================================
// 10. NoPE Causal GQA (`n_head = 24, n_kv = 8, head_dim = 128`, scale `1/sqrt(128)`)
//     - Device-position `d_pos + pos_offset` for CUDA Graph replay
//     - `#1441` 4-Warp Multi-Key `0-ULP` (2*ceil(L/4) barriers = 4× fewer than 2L!)
//     - `#1441` Split-KV (`splits = 2..16`) for long-context `B=1` SM saturation
//     - `#1447` Blackwell `HMMA.16816` BF16 FlashAttention-2 for `B >= 16` Prefill
// ============================================================================

extern "C" __global__ void dory2_kv_write_bf16(
    const float* __restrict__ k_in,    // [B, 1024]
    const float* __restrict__ v_in,    // [B, 1024]
    uint16_t* __restrict__ k_cache,    // [max_ctx, 1024]
    uint16_t* __restrict__ v_cache,    // [max_ctx, 1024]
    const int32_t* __restrict__ d_pos, // optional device pos scalar for CUDA Graphs
    int pos_offset,
    int B
) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || c >= 1024) return;
    int start_pos = (d_pos != nullptr) ? (d_pos[0] + pos_offset) : pos_offset;
    size_t dst = (size_t)(start_pos + t) * 1024 + c;
    size_t src = (size_t)t * 1024 + c;
    k_cache[dst] = dory2_f32_to_bf16(k_in[src]);
    v_cache[dst] = dory2_f32_to_bf16(v_in[src]);
}

// `#1441`: 4-Warp Multi-Key NoPE GQA (`0-ULP` identical reduction order, 4× fewer barriers!)
extern "C" __global__ void dory2_nope_gqa_attn_4w_f32(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const uint16_t* __restrict__ k_cache, // [max_ctx, 8, 128]
    const uint16_t* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ out,              // [B, 24, 128]
    const int32_t* __restrict__ d_pos,
    int pos_offset,
    int B
) {
    int h = blockIdx.x;  // 0..23
    int t = blockIdx.y;  // 0..B-1
    int d = threadIdx.x; // 0..127
    if (h >= 24 || t >= B || d >= 128) return;

    int kvh = h / 3;
    int start_pos = (d_pos != nullptr) ? (d_pos[0] + pos_offset) : pos_offset;
    int seq_len = start_pos + t + 1;
    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465; // 1.0 / sqrt(128.0)

    int warp = d >> 5; // 0..3
    int lane = d & 31; // 0..31

    const float* q_head = q_in + ((size_t)t * 24 + h) * 128;
    // Each thread holds 4 segments of Q matching original warps 0..3 (`d = lane + 32*j`)
    float q0 = q_head[lane]      * SCALE;
    float q1 = q_head[lane + 32] * SCALE;
    float q2 = q_head[lane + 64] * SCALE;
    float q3 = q_head[lane + 96] * SCALE;

    __shared__ float sm_scores[4];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int base = 0; base < seq_len; base += 4) {
        int pw = base + warp;
        if (pw < seq_len) {
            const uint16_t* k_ptr = k_cache + ((size_t)pw * 8 + kvh) * 128;
            float s0 = q0 * dory2_bf16_to_f32(k_ptr[lane]);
            float s1 = q1 * dory2_bf16_to_f32(k_ptr[lane + 32]);
            float s2 = q2 * dory2_bf16_to_f32(k_ptr[lane + 64]);
            float s3 = q3 * dory2_bf16_to_f32(k_ptr[lane + 96]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, off);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
                s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, off);
                s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, off);
            }
            if (lane == 0) {
                sm_scores[warp] = ((s0 + s1) + s2) + s3;
            }
        }
        __syncthreads();

        int rem = seq_len - base;
        int cnt = (rem < 4) ? rem : 4;
        for (int w = 0; w < cnt; ++w) {
            float score = sm_scores[w];
            float vv = dory2_bf16_to_f32(v_cache[((size_t)(base + w) * 8 + kvh) * 128 + d]);
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float wt = __expf(score - m_new);
            l_i = l_i * alpha + wt;
            acc = acc * alpha + wt * vv;
            m_i = m_new;
        }
        __syncthreads();
    }
    out[((size_t)t * 24 + h) * 128 + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
}

// `#1441` Long-Context Split-KV Stage 1 (`grid = (24, splits, B)`, `block = 128`, `B = 1..8`)
// Fixed `chunk_size` (e.g. `512` or `2048`) guarantees `Solo (B=1) == Verify (B=g+1)` `0-ULP`
// parity AND zero-recapture CUDA Graph compatibility as `d_pos` advances!
extern "C" __global__ void dory2_nope_gqa_splitkv_4w_f32(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const uint16_t* __restrict__ k_cache, // [max_ctx, 8, 128]
    const uint16_t* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ part_o,           // [B, 24, splits, 128]
    float* __restrict__ part_ml,          // [B, 24, splits, 2] (`m`, `l`)
    const int32_t* __restrict__ d_pos,
    int pos_offset,
    int splits,
    int chunk_size,
    int B
) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int t = blockIdx.z;
    int d = threadIdx.x;
    if (h >= 24 || sp >= splits || t >= B || d >= 128) return;

    int kvh = h / 3;
    int start_pos = (d_pos != nullptr) ? (d_pos[0] + pos_offset) : pos_offset;
    int seq_len = start_pos + t + 1;
    int lo = sp * chunk_size;
    int hi = (sp + 1 == splits) ? seq_len : (lo + chunk_size);
    if (hi > seq_len) hi = seq_len;

    size_t slot = ((size_t)t * 24 + h) * splits + sp;
    if (lo >= seq_len) {
        if (d == 0) {
            part_ml[slot * 2 + 0] = -1e30f;
            part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465;
    int warp = d >> 5;
    int lane = d & 31;

    const float* q_head = q_in + ((size_t)t * 24 + h) * 128;
    float q0 = q_head[lane]      * SCALE;
    float q1 = q_head[lane + 32] * SCALE;
    float q2 = q_head[lane + 64] * SCALE;
    float q3 = q_head[lane + 96] * SCALE;

    __shared__ float sm_scores[4];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int base = lo; base < hi; base += 4) {
        int pw = base + warp;
        if (pw < hi) {
            const uint16_t* k_ptr = k_cache + ((size_t)pw * 8 + kvh) * 128;
            float s0 = q0 * dory2_bf16_to_f32(k_ptr[lane]);
            float s1 = q1 * dory2_bf16_to_f32(k_ptr[lane + 32]);
            float s2 = q2 * dory2_bf16_to_f32(k_ptr[lane + 64]);
            float s3 = q3 * dory2_bf16_to_f32(k_ptr[lane + 96]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, off);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
                s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, off);
                s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, off);
            }
            if (lane == 0) sm_scores[warp] = ((s0 + s1) + s2) + s3;
        }
        __syncthreads();

        int rem = hi - base;
        int cnt = (rem < 4) ? rem : 4;
        for (int w = 0; w < cnt; ++w) {
            float score = sm_scores[w];
            float vv = dory2_bf16_to_f32(v_cache[((size_t)(base + w) * 8 + kvh) * 128 + d]);
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float wt = __expf(score - m_new);
            l_i = l_i * alpha + wt;
            acc = acc * alpha + wt * vv;
            m_i = m_new;
        }
        __syncthreads();
    }

    part_o[slot * 128 + d] = acc;
    if (d == 0) {
        part_ml[slot * 2 + 0] = m_i;
        part_ml[slot * 2 + 1] = l_i;
    }
}

// `#1447` Comment B.1: Asymmetric L2 Cache Protection (`__ldcs` evict-first on streaming KV cache)
extern "C" __global__ void dory2_nope_gqa_splitkv_4w_evict_f32(
    const float* __restrict__ q_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_pos,
    int pos_offset,
    int splits,
    int chunk_size,
    int B
) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int t = blockIdx.z;
    int d = threadIdx.x;
    if (h >= 24 || sp >= splits || t >= B) return;

    int kvh = h / 3;
    int start_pos = (d_pos != nullptr) ? (d_pos[0] + pos_offset) : pos_offset;
    int seq_len = start_pos + t + 1;
    int lo = sp * chunk_size;
    int hi = (sp + 1 == splits) ? seq_len : (lo + chunk_size);
    if (hi > seq_len) hi = seq_len;

    size_t slot = ((size_t)t * 24 + h) * splits + sp;
    if (lo >= seq_len) {
        if (d == 0) {
            part_ml[slot * 2 + 0] = -1e30f;
            part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465;
    int warp = d >> 5;
    int lane = d & 31;

    const float* q_head = q_in + ((size_t)t * 24 + h) * 128;
    float q0 = q_head[lane]      * SCALE;
    float q1 = q_head[lane + 32] * SCALE;
    float q2 = q_head[lane + 64] * SCALE;
    float q3 = q_head[lane + 96] * SCALE;

    __shared__ float sm_scores[4];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int base = lo; base < hi; base += 4) {
        int pw = base + warp;
        if (pw < hi) {
            const uint16_t* k_ptr = k_cache + ((size_t)pw * 8 + kvh) * 128;
            float s0 = q0 * dory2_bf16_to_f32(__ldcs(&k_ptr[lane]));
            float s1 = q1 * dory2_bf16_to_f32(__ldcs(&k_ptr[lane + 32]));
            float s2 = q2 * dory2_bf16_to_f32(__ldcs(&k_ptr[lane + 64]));
            float s3 = q3 * dory2_bf16_to_f32(__ldcs(&k_ptr[lane + 96]));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, off);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
                s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, off);
                s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, off);
            }
            if (lane == 0) sm_scores[warp] = ((s0 + s1) + s2) + s3;
        }
        __syncthreads();

        int rem = hi - base;
        int cnt = (rem < 4) ? rem : 4;
        for (int w = 0; w < cnt; ++w) {
            float score = sm_scores[w];
            float vv = dory2_bf16_to_f32(__ldcs(&v_cache[((size_t)(base + w) * 8 + kvh) * 128 + d]));
            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float wt = __expf(score - m_new);
            l_i = l_i * alpha + wt;
            acc = acc * alpha + wt * vv;
            m_i = m_new;
        }
        __syncthreads();
    }

    part_o[slot * 128 + d] = acc;
    if (d == 0) {
        part_ml[slot * 2 + 0] = m_i;
        part_ml[slot * 2 + 1] = l_i;
    }
}

// `#1441` Long-Context Split-KV Stage 2 Merge (`grid = (24, B, 1)`, `block = 128`)
extern "C" __global__ void dory2_nope_gqa_splitkv_merge_f32(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    float* __restrict__ out,
    int splits,
    int B
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    if (h >= 24 || t >= B || d >= 128) return;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float acc_tot = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        size_t slot = ((size_t)t * 24 + h) * splits + sp;
        float m_s = part_ml[slot * 2 + 0];
        float l_s = part_ml[slot * 2 + 1];
        if (l_s > 0.0f) {
            float o_s = part_o[slot * 128 + d];
            float m_new = fmaxf(m_tot, m_s);
            float a_tot = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
            float a_s   = __expf(m_s - m_new);
            l_tot = l_tot * a_tot + l_s * a_s;
            acc_tot = acc_tot * a_tot + o_s * a_s;
            m_tot = m_new;
        }
    }
    out[((size_t)t * 24 + h) * 128 + d] = (l_tot > 0.0f) ? (acc_tot / l_tot) : 0.0f;
}

// `#1452` Track 2: KV-Head Shared GQA-3 `uint4` (`128`-bit, `0` `LDG.E.U16`) Dynamic Split-KV!
// - `grid = (8, splits, B)` (`8` KV heads × `splits ∈ {1, 8, 16, 32}` × `B`):
//   1 CTA serves 1 KV head + ALL 3 Q heads (`h = 3*kvh + {0, 1, 2}`) -> `3×` less KV DRAM traffic!
// - `16` lanes × `uint4` (`8` BF16) = `128` head_dim (`2` keys/warp = `8` keys/iter, `2,144 B` SMEM).
// - Device-side `64`-key-aligned dynamic chunking (`0` empty splits at 16K/32K, CUDA Graph safe,
//   and exact same `(splits, chunk_size, lo, hi)` for `Solo (B=1)` vs `Verify (B=g+1)`!).
extern "C" __global__ void __launch_bounds__(128, 4) dory2_nope_gqa3_splitkv_u4_f32(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const uint16_t* __restrict__ k_cache, // [max_ctx, 8, 128]
    const uint16_t* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ part_o,           // [B, 24, splits, 128] (unused if splits == 1)
    float* __restrict__ part_ml,          // [B, 24, splits, 2]   (unused if splits == 1)
    float* __restrict__ direct_out,       // [B, 24, 128]         (used when splits == 1)
    const int32_t* __restrict__ d_pos,
    int pos_offset,
    int splits,
    int B
) {
    const int kvh = blockIdx.x; // 0..7
    const int sp = blockIdx.y;  // 0..splits-1
    const int t = blockIdx.z;   // 0..B-1
    const int tid = threadIdx.x; // 0..127
    if (kvh >= 8 || sp >= splits || t >= B) return;

    const int start_pos = (d_pos != nullptr) ? (d_pos[0] + pos_offset) : pos_offset;
    const int seq_len = start_pos + t + 1;
    int chunk_size = seq_len;
    if (splits > 1) {
        int raw = (seq_len + splits - 1) / splits;
        chunk_size = ((raw + 63) >> 6) << 6;
        if (chunk_size < 64) chunk_size = 64;
    }
    const int lo = sp * chunk_size;
    int hi = (sp + 1 == splits) ? seq_len : (lo + chunk_size);
    if (hi > seq_len) hi = seq_len;

    // 100% CTA-uniform early exit for empty splits (never precedes a divergent barrier)
    if (lo >= seq_len) {
        if (splits > 1 && tid < 3) {
            const int h = kvh * 3 + tid;
            const size_t slot = ((size_t)t * 24 + h) * splits + sp;
            part_ml[slot * 2 + 0] = -1e30f;
            part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int sub = lane >> 4;   // 0..1 (2 keys per warp)
    const int vec = lane & 15;   // 0..15 (8 BF16 per lane -> 128 head_dim)
    const int k_slot = warp * 2 + sub; // 0..7

    float q[3][8];
    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        const float* q_ptr = q_in + ((size_t)t * 24 + (kvh * 3 + qg)) * 128 + vec * 8;
        float4 qv0 = *reinterpret_cast<const float4*>(q_ptr);
        float4 qv1 = *reinterpret_cast<const float4*>(q_ptr + 4);
        q[qg][0] = qv0.x * SCALE; q[qg][1] = qv0.y * SCALE;
        q[qg][2] = qv0.z * SCALE; q[qg][3] = qv0.w * SCALE;
        q[qg][4] = qv1.x * SCALE; q[qg][5] = qv1.y * SCALE;
        q[qg][6] = qv1.z * SCALE; q[qg][7] = qv1.w * SCALE;
    }

    __shared__ uint16_t sm_v[8][128]; // 2,048 B
    __shared__ float sm_scores[3][8]; //    96 B

    float m_i[3] = {-1e30f, -1e30f, -1e30f};
    float l_i[3] = {0.0f, 0.0f, 0.0f};
    float acc[3] = {0.0f, 0.0f, 0.0f};

    for (int base = lo; base < hi; base += 8) {
        const int pw = base + k_slot;
        if (pw < hi) {
            const size_t kv_off = ((size_t)pw * 8 + kvh) * 128 + vec * 8;
            const uint4 kv = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_v[k_slot][vec * 8]) = vv;

            const float kf0 = dory2_bf16_to_f32((uint16_t)(kv.x & 0xFFFFu));
            const float kf1 = dory2_bf16_to_f32((uint16_t)(kv.x >> 16));
            const float kf2 = dory2_bf16_to_f32((uint16_t)(kv.y & 0xFFFFu));
            const float kf3 = dory2_bf16_to_f32((uint16_t)(kv.y >> 16));
            const float kf4 = dory2_bf16_to_f32((uint16_t)(kv.z & 0xFFFFu));
            const float kf5 = dory2_bf16_to_f32((uint16_t)(kv.z >> 16));
            const float kf6 = dory2_bf16_to_f32((uint16_t)(kv.w & 0xFFFFu));
            const float kf7 = dory2_bf16_to_f32((uint16_t)(kv.w >> 16));

            float s0 = fmaf(q[0][0], kf0, fmaf(q[0][1], kf1, fmaf(q[0][2], kf2, fmaf(q[0][3], kf3,
                       fmaf(q[0][4], kf4, fmaf(q[0][5], kf5, fmaf(q[0][6], kf6, q[0][7] * kf7)))))));
            float s1 = fmaf(q[1][0], kf0, fmaf(q[1][1], kf1, fmaf(q[1][2], kf2, fmaf(q[1][3], kf3,
                       fmaf(q[1][4], kf4, fmaf(q[1][5], kf5, fmaf(q[1][6], kf6, q[1][7] * kf7)))))));
            float s2 = fmaf(q[2][0], kf0, fmaf(q[2][1], kf1, fmaf(q[2][2], kf2, fmaf(q[2][3], kf3,
                       fmaf(q[2][4], kf4, fmaf(q[2][5], kf5, fmaf(q[2][6], kf6, q[2][7] * kf7)))))));

            // Half-warp uniform mask: all 16 lanes in `sub` share identical `pw`!
            const uint32_t hw_mask = sub ? 0xFFFF0000u : 0x0000FFFFu;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(hw_mask, s0, off, 16);
                s1 += __shfl_xor_sync(hw_mask, s1, off, 16);
                s2 += __shfl_xor_sync(hw_mask, s2, off, 16);
            }
            if (vec == 0) {
                sm_scores[0][k_slot] = s0;
                sm_scores[1][k_slot] = s1;
                sm_scores[2][k_slot] = s2;
            }
        }
        __syncthreads();

        const int rem = hi - base;
        const int cnt = (rem < 8) ? rem : 8;
        for (int w = 0; w < cnt; ++w) {
            const float v_val = dory2_bf16_to_f32(sm_v[w][tid]);
            #pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                const float score = sm_scores[qg][w];
                const float m_new = fmaxf(m_i[qg], score);
                const float alpha = __expf(m_i[qg] - m_new);
                const float wt = __expf(score - m_new);
                l_i[qg] = l_i[qg] * alpha + wt;
                acc[qg] = acc[qg] * alpha + wt * v_val;
                m_i[qg] = m_new;
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            const int h = kvh * 3 + qg;
            direct_out[((size_t)t * 24 + h) * 128 + tid] =
                (l_i[qg] > 0.0f) ? (acc[qg] / l_i[qg]) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            const int h = kvh * 3 + qg;
            const size_t slot = ((size_t)t * 24 + h) * splits + sp;
            part_o[slot * 128 + tid] = acc[qg];
            if (tid == 0) {
                part_ml[slot * 2 + 0] = m_i[qg];
                part_ml[slot * 2 + 1] = l_i[qg];
            }
        }
    }
}

// Issue `#1682`: Multi-Slot (`C = 1..16`) BF16 KV Write & GQA-3 `uint4` Dynamic Split-KV
// (`seq_slot * 15 + attn_slot` pointer table; each row `t` computes its exact own `row_splits`
// from `d_slot_pos[t]` so mixed prompt lengths stay `100% 0-ULP` bit-exact with `B = 1` Solo!).
extern "C" __global__ void dory2_kv_write_multislot_1682_bf16(
    const float* __restrict__ k_in,         // [B, 1024]
    const float* __restrict__ v_in,         // [B, 1024]
    const uint64_t* __restrict__ k_ptrs,    // [max_slots, 15]
    const uint64_t* __restrict__ v_ptrs,    // [max_slots, 15]
    const int32_t* __restrict__ d_slot_ids, // [B]
    const int32_t* __restrict__ d_slot_pos, // [B]
    int attn_slot,
    int B
) {
    constexpr int ATTN_SLOTS = leansonic::verified::kDory2TargetAttnSlots1682;
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B || c >= 1024) return;
    int seq_slot = d_slot_ids[r];
    int pos = d_slot_pos[r];
    size_t tbl_idx = (size_t)seq_slot * ATTN_SLOTS + (size_t)attn_slot;
    uint16_t* k_cache = reinterpret_cast<uint16_t*>(k_ptrs[tbl_idx]);
    uint16_t* v_cache = reinterpret_cast<uint16_t*>(v_ptrs[tbl_idx]);
    size_t dst = (size_t)pos * 1024 + c;
    size_t src = (size_t)r * 1024 + c;
    k_cache[dst] = dory2_f32_to_bf16(k_in[src]);
    v_cache[dst] = dory2_f32_to_bf16(v_in[src]);
}

extern "C" __global__ void __launch_bounds__(128, 4) dory2_nope_gqa3_splitkv_u4_multislot_1682_f32(
    const float* __restrict__ q_in,         // [B, 24, 128]
    const uint64_t* __restrict__ k_ptrs,    // [max_slots, 15]
    const uint64_t* __restrict__ v_ptrs,    // [max_slots, 15]
    float* __restrict__ part_o,             // [B, 24, max_splits, 128]
    float* __restrict__ part_ml,            // [B, 24, max_splits, 2]
    float* __restrict__ direct_out,         // [B, 24, 128] (used when max_splits == 1)
    const int32_t* __restrict__ d_slot_ids, // [B]
    const int32_t* __restrict__ d_slot_pos, // [B]
    int attn_slot,
    int max_splits,
    int B
) {
    constexpr int ATTN_SLOTS = leansonic::verified::kDory2TargetAttnSlots1682;
    const int kvh = blockIdx.x; // 0..7
    const int sp = blockIdx.y;  // 0..max_splits-1
    const int t = blockIdx.z;   // 0..B-1
    const int tid = threadIdx.x; // 0..127
    if (kvh >= 8 || sp >= max_splits || t >= B) return;

    const int seq_slot = d_slot_ids[t];
    const int pos = d_slot_pos[t];
    const int seq_len = pos + 1;
    int row_shift = (pos < 512) ? 0 : ((pos < 2048) ? 3 : ((pos < 8192) ? 4 : 5));
    int row_splits = 1 << row_shift;
    if (row_splits > max_splits) {
        row_splits = max_splits;
        row_shift = (max_splits <= 1) ? 0 : ((max_splits <= 8) ? 3 : ((max_splits <= 16) ? 4 : 5));
    }

    int chunk_size = seq_len;
    if (row_shift > 0) {
        int raw = (seq_len + (1 << row_shift) - 1) >> row_shift;
        chunk_size = ((raw + 63) >> 6) << 6;
        if (chunk_size < 64) chunk_size = 64;
    }
    const int lo = sp * chunk_size;
    int hi = (sp + 1 == row_splits) ? seq_len : (lo + chunk_size);
    if (hi > seq_len) hi = seq_len;

    if (sp >= row_splits || lo >= seq_len) {
        if (max_splits > 1 && tid < 3) {
            const int h = kvh * 3 + tid;
            const size_t slot = ((size_t)t * 24 + h) * max_splits + sp;
            part_ml[slot * 2 + 0] = -1e30f;
            part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    const size_t tbl_idx = (size_t)seq_slot * ATTN_SLOTS + (size_t)attn_slot;
    const uint16_t* __restrict__ k_cache = reinterpret_cast<const uint16_t*>(k_ptrs[tbl_idx]);
    const uint16_t* __restrict__ v_cache = reinterpret_cast<const uint16_t*>(v_ptrs[tbl_idx]);

    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane >> 4;
    const int vec = lane & 15;
    const int k_slot = warp * 2 + sub;

    float q[3][8];
    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        const float* q_ptr = q_in + ((size_t)t * 24 + (kvh * 3 + qg)) * 128 + vec * 8;
        float4 qv0 = *reinterpret_cast<const float4*>(q_ptr);
        float4 qv1 = *reinterpret_cast<const float4*>(q_ptr + 4);
        q[qg][0] = qv0.x * SCALE; q[qg][1] = qv0.y * SCALE;
        q[qg][2] = qv0.z * SCALE; q[qg][3] = qv0.w * SCALE;
        q[qg][4] = qv1.x * SCALE; q[qg][5] = qv1.y * SCALE;
        q[qg][6] = qv1.z * SCALE; q[qg][7] = qv1.w * SCALE;
    }

    __shared__ uint16_t sm_v[8][128];
    __shared__ float sm_scores[3][8];

    float m_i[3] = {-1e30f, -1e30f, -1e30f};
    float l_i[3] = {0.0f, 0.0f, 0.0f};
    float acc[3] = {0.0f, 0.0f, 0.0f};

    for (int base = lo; base < hi; base += 8) {
        const int pw = base + k_slot;
        if (pw < hi) {
            const size_t kv_off = ((size_t)pw * 8 + kvh) * 128 + vec * 8;
            const uint4 kv = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_v[k_slot][vec * 8]) = vv;

            const float kf0 = dory2_bf16_to_f32((uint16_t)(kv.x & 0xFFFFu));
            const float kf1 = dory2_bf16_to_f32((uint16_t)(kv.x >> 16));
            const float kf2 = dory2_bf16_to_f32((uint16_t)(kv.y & 0xFFFFu));
            const float kf3 = dory2_bf16_to_f32((uint16_t)(kv.y >> 16));
            const float kf4 = dory2_bf16_to_f32((uint16_t)(kv.z & 0xFFFFu));
            const float kf5 = dory2_bf16_to_f32((uint16_t)(kv.z >> 16));
            const float kf6 = dory2_bf16_to_f32((uint16_t)(kv.w & 0xFFFFu));
            const float kf7 = dory2_bf16_to_f32((uint16_t)(kv.w >> 16));

            float s0 = fmaf(q[0][0], kf0, fmaf(q[0][1], kf1, fmaf(q[0][2], kf2, fmaf(q[0][3], kf3,
                       fmaf(q[0][4], kf4, fmaf(q[0][5], kf5, fmaf(q[0][6], kf6, q[0][7] * kf7)))))));
            float s1 = fmaf(q[1][0], kf0, fmaf(q[1][1], kf1, fmaf(q[1][2], kf2, fmaf(q[1][3], kf3,
                       fmaf(q[1][4], kf4, fmaf(q[1][5], kf5, fmaf(q[1][6], kf6, q[1][7] * kf7)))))));
            float s2 = fmaf(q[2][0], kf0, fmaf(q[2][1], kf1, fmaf(q[2][2], kf2, fmaf(q[2][3], kf3,
                       fmaf(q[2][4], kf4, fmaf(q[2][5], kf5, fmaf(q[2][6], kf6, q[2][7] * kf7)))))));

            const uint32_t hw_mask = sub ? 0xFFFF0000u : 0x0000FFFFu;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(hw_mask, s0, off, 16);
                s1 += __shfl_xor_sync(hw_mask, s1, off, 16);
                s2 += __shfl_xor_sync(hw_mask, s2, off, 16);
            }
            if (vec == 0) {
                sm_scores[0][k_slot] = s0;
                sm_scores[1][k_slot] = s1;
                sm_scores[2][k_slot] = s2;
            }
        }
        __syncthreads();

        const int rem = hi - base;
        const int cnt = (rem < 8) ? rem : 8;
        for (int w = 0; w < cnt; ++w) {
            const float v_val = dory2_bf16_to_f32(sm_v[w][tid]);
            #pragma unroll
            for (int qg = 0; qg < 3; ++qg) {
                const float score = sm_scores[qg][w];
                const float m_new = fmaxf(m_i[qg], score);
                const float alpha = __expf(m_i[qg] - m_new);
                const float wt = __expf(score - m_new);
                l_i[qg] = l_i[qg] * alpha + wt;
                acc[qg] = acc[qg] * alpha + wt * v_val;
                m_i[qg] = m_new;
            }
        }
        __syncthreads();
    }

    if (max_splits == 1) {
        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            const int h = kvh * 3 + qg;
            direct_out[((size_t)t * 24 + h) * 128 + tid] =
                (l_i[qg] > 0.0f) ? (acc[qg] / l_i[qg]) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            const int h = kvh * 3 + qg;
            const size_t slot = ((size_t)t * 24 + h) * max_splits + sp;
            part_o[slot * 128 + tid] = acc[qg];
            if (tid == 0) {
                part_ml[slot * 2 + 0] = m_i[qg];
                part_ml[slot * 2 + 1] = l_i[qg];
            }
        }
    }
}

// `#1452` Track 1C: `BQ=64, BK_KV=32` Blackwell `HMMA.16816` BF16 FlashAttention-2 Prefill (`B >= 16`)
// 4 warps own 4 × 16 = 64 Q rows sharing a unified `8,704 B` K/V^T tile (`26,112 B <= 31,744 B` SMEM):
// - 2× wider KV tile (`BK_KV=32`): half the softmax rescales & barriers, early-skip `alpha == 1.0f`,
//   and transposed `sm_vt[128][34]` (`gcd(17,32)=1` zero bank conflicts, single `LDS.32` in `P @ V`)!
extern "C" __global__ void __launch_bounds__(128, 2) dory2_nope_gqa_prefill_tc_bq64_f32(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const uint16_t* __restrict__ k_cache, // [max_ctx, 8, 128]
    const uint16_t* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ out,              // [B, 24, 128]
    int start_pos,
    int B
) {
    const int h = blockIdx.x;       // 0..23
    const int b0 = blockIdx.y * 64; // 64 Q rows/CTA
    if (h >= 24 || b0 >= B) return;
    const int b_cnt = (B - b0 < 64) ? (B - b0) : 64;

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3 (each warp owns 16 Q rows!)
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid4 = lane & 3;
    const int kvh = h / 3;

    const int t_end = start_pos + b0 + b_cnt;
    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465;

    __shared__ uint16_t sm_q[64][136]; // 17,408 B
    __shared__ union {
        uint16_t k[32][136];           //  8,704 B (`[32, 128]` K tile)
        uint16_t vt[128][34];          //  8,704 B (`[128, 32]` transposed V tile, 0 bank conflicts!)
    } sm_kv;

    // Load 64 × 128 Q into sm_q (4 iterations of 16 rows × 16 elems/thread)
    const int q_c0 = (tid & 7) * 16;
    const int q_rbase = tid >> 3; // 0..15
    #pragma unroll
    for (int qg = 0; qg < 4; ++qg) {
        const int qr = qg * 16 + q_rbase;
        if (qr < b_cnt) {
            const float* qrow = q_in + ((size_t)(b0 + qr) * 24 + h) * 128 + q_c0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                sm_q[qr][q_c0 + j] = dory2_f32_to_bf16(qrow[j]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) sm_q[qr][q_c0 + j] = 0u;
        }
    }
    __syncthreads();

    const int wr = warp * 16;
    const int r0 = wr + grp;
    const int r1 = wr + grp + 8;
    const int q_pos0 = start_pos + b0 + r0;
    const int q_pos1 = start_pos + b0 + r1;

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int ld_t = tid >> 3;       // 0..15
    const int ld_c = (tid & 7) * 16; // 0, 16, ..., 112

    #pragma unroll 1
    for (int t0 = 0; t0 < t_end; t0 += 32) {
        const int u_cnt = (t_end - t0 < 32) ? (t_end - t0) : 32;
        // 1. Load 32 × 128 K tile via uint4 into sm_kv.k[32][136]
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int kt = half * 16 + ld_t;
            if (kt < u_cnt) {
                const size_t kv_off = ((size_t)(t0 + kt) * 8 + kvh) * 128 + ld_c;
                *reinterpret_cast<uint4*>(&sm_kv.k[kt][ld_c])     = *reinterpret_cast<const uint4*>(k_cache + kv_off);
                *reinterpret_cast<uint4*>(&sm_kv.k[kt][ld_c + 8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off + 8);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.k[kt][ld_c])     = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.k[kt][ld_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint32_t pa0_lo = 0u, pa1_lo = 0u, pa2_lo = 0u, pa3_lo = 0u;
        uint32_t pa0_hi = 0u, pa1_hi = 0u, pa2_hi = 0u, pa3_hi = 0u;
        const bool active_warp = (t0 <= start_pos + b0 + wr + 15);
        if (active_warp) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int kc = sub * 16 + tid4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[r0][kc]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[r1][kc]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[r0][kc + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[r1][kc + 8]);
                uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp][kc]);
                uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp][kc + 8]);
                dory2_mma_bf16_m16n8k16_f32(s0, a0, a1, a2, a3, b0_0, b0_1);
                uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp + 8][kc]);
                uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp + 8][kc + 8]);
                dory2_mma_bf16_m16n8k16_f32(s1, a0, a1, a2, a3, b1_0, b1_1);
                uint32_t b2_0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp + 16][kc]);
                uint32_t b2_1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp + 16][kc + 8]);
                dory2_mma_bf16_m16n8k16_f32(s2, a0, a1, a2, a3, b2_0, b2_1);
                uint32_t b3_0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp + 24][kc]);
                uint32_t b3_1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[grp + 24][kc + 8]);
                dory2_mma_bf16_m16n8k16_f32(s3, a0, a1, a2, a3, b3_0, b3_1);
            }

            const int c[8] = {
                tid4 * 2, tid4 * 2 + 1, 8 + tid4 * 2, 8 + tid4 * 2 + 1,
                16 + tid4 * 2, 16 + tid4 * 2 + 1, 24 + tid4 * 2, 24 + tid4 * 2 + 1
            };
            const float raw0[8] = {
                s0[0] * SCALE, s0[1] * SCALE, s1[0] * SCALE, s1[1] * SCALE,
                s2[0] * SCALE, s2[1] * SCALE, s3[0] * SCALE, s3[1] * SCALE
            };
            const float raw1[8] = {
                s0[2] * SCALE, s0[3] * SCALE, s1[2] * SCALE, s1[3] * SCALE,
                s2[2] * SCALE, s2[3] * SCALE, s3[2] * SCALE, s3[3] * SCALE
            };
            float v0[8], v1[8];
            float rmax0 = -1.0e30f, rmax1 = -1.0e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int cj = c[j];
                const int t_abs = t0 + cj;
                v0[j] = (r0 < b_cnt && cj < u_cnt && t_abs <= q_pos0) ? raw0[j] : -1.0e30f;
                v1[j] = (r1 < b_cnt && cj < u_cnt && t_abs <= q_pos1) ? raw1[j] : -1.0e30f;
                rmax0 = fmaxf(rmax0, v0[j]);
                rmax1 = fmaxf(rmax1, v1[j]);
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            const float m0_new = fmaxf(m0, rmax0);
            const float m1_new = fmaxf(m1, rmax1);
            const float alpha0 = (m0 > -1.0e29f) ? __expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1.0e29f) ? __expf(m1 - m1_new) : 0.0f;

            float p0_sum = 0.0f, p1_sum = 0.0f;
            float p0[8], p1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                p0[j] = (v0[j] > -1.0e29f) ? __expf(v0[j] - m0_new) : 0.0f;
                p1[j] = (v1[j] > -1.0e29f) ? __expf(v1[j] - m1_new) : 0.0f;
                p0_sum += p0[j];
                p1_sum += p1[j];
            }
            p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
            p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
            p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
            p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);

            l0 = l0 * alpha0 + p0_sum;
            l1 = l1 * alpha1 + p1_sum;
            m0 = m0_new;
            m1 = m1_new;

            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][0] *= alpha0;
                    o[nt][1] *= alpha0;
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }

            pa0_lo = (uint32_t)dory2_f32_to_bf16(p0[0]) | ((uint32_t)dory2_f32_to_bf16(p0[1]) << 16);
            pa1_lo = (uint32_t)dory2_f32_to_bf16(p1[0]) | ((uint32_t)dory2_f32_to_bf16(p1[1]) << 16);
            pa2_lo = (uint32_t)dory2_f32_to_bf16(p0[2]) | ((uint32_t)dory2_f32_to_bf16(p0[3]) << 16);
            pa3_lo = (uint32_t)dory2_f32_to_bf16(p1[2]) | ((uint32_t)dory2_f32_to_bf16(p1[3]) << 16);

            pa0_hi = (uint32_t)dory2_f32_to_bf16(p0[4]) | ((uint32_t)dory2_f32_to_bf16(p0[5]) << 16);
            pa1_hi = (uint32_t)dory2_f32_to_bf16(p1[4]) | ((uint32_t)dory2_f32_to_bf16(p1[5]) << 16);
            pa2_hi = (uint32_t)dory2_f32_to_bf16(p0[6]) | ((uint32_t)dory2_f32_to_bf16(p0[7]) << 16);
            pa3_hi = (uint32_t)dory2_f32_to_bf16(p1[6]) | ((uint32_t)dory2_f32_to_bf16(p1[7]) << 16);
        }
        __syncthreads();

        // 2. Load 32 × 128 V tile transposed into sm_kv.vt[128][34] (`gcd(17, 32) = 1`!)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int kt = half * 16 + ld_t;
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (kt < u_cnt) {
                const size_t kv_off = ((size_t)(t0 + kt) * 8 + kvh) * 128 + ld_c;
                v0 = *reinterpret_cast<const uint4*>(v_cache + kv_off);
                v1 = *reinterpret_cast<const uint4*>(v_cache + kv_off + 8);
            }
            sm_kv.vt[ld_c +  0][kt] = (uint16_t)(v0.x & 0xFFFFu);
            sm_kv.vt[ld_c +  1][kt] = (uint16_t)(v0.x >> 16);
            sm_kv.vt[ld_c +  2][kt] = (uint16_t)(v0.y & 0xFFFFu);
            sm_kv.vt[ld_c +  3][kt] = (uint16_t)(v0.y >> 16);
            sm_kv.vt[ld_c +  4][kt] = (uint16_t)(v0.z & 0xFFFFu);
            sm_kv.vt[ld_c +  5][kt] = (uint16_t)(v0.z >> 16);
            sm_kv.vt[ld_c +  6][kt] = (uint16_t)(v0.w & 0xFFFFu);
            sm_kv.vt[ld_c +  7][kt] = (uint16_t)(v0.w >> 16);
            sm_kv.vt[ld_c +  8][kt] = (uint16_t)(v1.x & 0xFFFFu);
            sm_kv.vt[ld_c +  9][kt] = (uint16_t)(v1.x >> 16);
            sm_kv.vt[ld_c + 10][kt] = (uint16_t)(v1.y & 0xFFFFu);
            sm_kv.vt[ld_c + 11][kt] = (uint16_t)(v1.y >> 16);
            sm_kv.vt[ld_c + 12][kt] = (uint16_t)(v1.z & 0xFFFFu);
            sm_kv.vt[ld_c + 13][kt] = (uint16_t)(v1.z >> 16);
            sm_kv.vt[ld_c + 14][kt] = (uint16_t)(v1.w & 0xFFFFu);
            sm_kv.vt[ld_c + 15][kt] = (uint16_t)(v1.w >> 16);
        }
        __syncthreads();

        // 3. P @ V via single LDS.32 (`0` bank conflicts, `2` HMMA.16816 per d-tile for 32 keys!)
        if (active_warp) {
            const int k_lo = tid4 * 2;
            const int k_hi = 16 + tid4 * 2;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d_col = nt * 8 + grp;
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_col][k_lo]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_col][k_lo + 8]);
                dory2_mma_bf16_m16n8k16_f32(o[nt], pa0_lo, pa1_lo, pa2_lo, pa3_lo, vb0, vb1);
                uint32_t vb2 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_col][k_hi]);
                uint32_t vb3 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_col][k_hi + 8]);
                dory2_mma_bf16_m16n8k16_f32(o[nt], pa0_hi, pa1_hi, pa2_hi, pa3_hi, vb2, vb3);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dc0 = nt * 8 + tid4 * 2;
        const int dc1 = dc0 + 1;
        if (r0 < b_cnt) {
            const size_t base0 = ((size_t)(b0 + r0) * 24 + h) * 128;
            out[base0 + dc0] = o[nt][0] * inv_l0;
            out[base0 + dc1] = o[nt][1] * inv_l0;
        }
        if (r1 < b_cnt) {
            const size_t base1 = ((size_t)(b0 + r1) * 24 + h) * 128;
            out[base1 + dc0] = o[nt][2] * inv_l1;
            out[base1 + dc1] = o[nt][3] * inv_l1;
        }
    }
}

// `#1447` Blackwell `HMMA.16816` BF16 FlashAttention-2 Prefill (`B >= 16`)
// Grid = `(24, ceil(B / 16), 1)`, Block = `128` (`4` warps split D=128 into 4×32), `17 KiB` SMEM!
extern "C" __global__ void __launch_bounds__(128, 4) dory2_nope_gqa_prefill_tc_f32(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const uint16_t* __restrict__ k_cache, // [max_ctx, 8, 128]
    const uint16_t* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ out,              // [B, 24, 128]
    int start_pos,
    int B
) {
    int h = blockIdx.x;
    int b0 = blockIdx.y * 16;
    int b_cnt = (B - b0 < 16) ? (B - b0) : 16;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int tid4 = lane & 3;
    int kvh = h / 3;

    int t_end = start_pos + b0 + b_cnt;
    constexpr float SCALE = leansonic::verified::kDory2AttnScale1465;

    __shared__ uint16_t sm_q[16][136];
    __shared__ uint16_t sm_k[16][136];
    __shared__ uint16_t sm_v[16][136];
    __shared__ float sm_s[4][16][16];

    int qr = tid >> 3;       // 0..15
    int qc = (tid & 7) * 16; // 0..112
    if (qr < b_cnt) {
        const float* qrow = q_in + ((size_t)(b0 + qr) * 24 + h) * 128 + qc;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            sm_q[qr][qc + j] = dory2_f32_to_bf16(qrow[j]);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) sm_q[qr][qc + j] = 0u;
    }
    __syncthreads();

    int r0 = grp;
    int r1 = grp + 8;
    int q_pos0 = start_pos + b0 + r0;
    int q_pos1 = start_pos + b0 + r1;

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    int ld_t = tid >> 3;
    int ld_c = (tid & 7) * 16;
    int d_base = warp * 32;

    #pragma unroll 1
    for (int t0 = 0; t0 < t_end; t0 += 16) {
        int u_cnt = (t_end - t0 < 16) ? (t_end - t0) : 16;
        if (ld_t < u_cnt) {
            size_t kv_off = ((size_t)(t0 + ld_t) * 8 + kvh) * 128 + ld_c;
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c])     = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off + 8);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c])     = *reinterpret_cast<const uint4*>(v_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(v_cache + kv_off + 8);
        } else {
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c])     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c])     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int kc = d_base + sub * 16 + tid4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[r0][kc]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[r1][kc]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[r0][kc + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[r1][kc + 8]);
            uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm_k[grp][kc]);
            uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm_k[grp][kc + 8]);
            dory2_mma_bf16_m16n8k16_f32(s0, a0, a1, a2, a3, b0_0, b0_1);
            uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm_k[grp + 8][kc]);
            uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm_k[grp + 8][kc + 8]);
            dory2_mma_bf16_m16n8k16_f32(s1, a0, a1, a2, a3, b1_0, b1_1);
        }
        sm_s[warp][r0][tid4 * 2]     = s0[0];
        sm_s[warp][r0][tid4 * 2 + 1] = s0[1];
        sm_s[warp][r1][tid4 * 2]     = s0[2];
        sm_s[warp][r1][tid4 * 2 + 1] = s0[3];
        sm_s[warp][r0][8 + tid4 * 2]     = s1[0];
        sm_s[warp][r0][8 + tid4 * 2 + 1] = s1[1];
        sm_s[warp][r1][8 + tid4 * 2]     = s1[2];
        sm_s[warp][r1][8 + tid4 * 2 + 1] = s1[3];
        __syncthreads();

        const int c[4] = {tid4 * 2, tid4 * 2 + 1, 8 + tid4 * 2, 8 + tid4 * 2 + 1};
        float v0[4], v1[4];
        float rmax0 = -1.0e30f, rmax1 = -1.0e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int cj = c[j];
            int t_abs = t0 + cj;
            float sum0 = (sm_s[0][r0][cj] + sm_s[1][r0][cj] + sm_s[2][r0][cj] + sm_s[3][r0][cj]) * SCALE;
            float sum1 = (sm_s[0][r1][cj] + sm_s[1][r1][cj] + sm_s[2][r1][cj] + sm_s[3][r1][cj]) * SCALE;
            v0[j] = (r0 < b_cnt && cj < u_cnt && t_abs <= q_pos0) ? sum0 : -1.0e30f;
            v1[j] = (r1 < b_cnt && cj < u_cnt && t_abs <= q_pos1) ? sum1 : -1.0e30f;
            rmax0 = fmaxf(rmax0, v0[j]);
            rmax1 = fmaxf(rmax1, v1[j]);
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float alpha0 = (m0 > -1.0e29f) ? __expf(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1.0e29f) ? __expf(m1 - m1_new) : 0.0f;

        float p0_sum = 0.0f, p1_sum = 0.0f;
        float p0[4], p1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j] = (v0[j] > -1.0e29f) ? __expf(v0[j] - m0_new) : 0.0f;
            p1[j] = (v1[j] > -1.0e29f) ? __expf(v1[j] - m1_new) : 0.0f;
            p0_sum += p0[j];
            p1_sum += p1[j];
        }
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);

        l0 = l0 * alpha0 + p0_sum;
        l1 = l1 * alpha1 + p1_sum;
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= alpha0;
            o[nt][1] *= alpha0;
            o[nt][2] *= alpha1;
            o[nt][3] *= alpha1;
        }

        uint32_t pa0 = (uint32_t)dory2_f32_to_bf16(p0[0]) | ((uint32_t)dory2_f32_to_bf16(p0[1]) << 16);
        uint32_t pa1 = (uint32_t)dory2_f32_to_bf16(p1[0]) | ((uint32_t)dory2_f32_to_bf16(p1[1]) << 16);
        uint32_t pa2 = (uint32_t)dory2_f32_to_bf16(p0[2]) | ((uint32_t)dory2_f32_to_bf16(p0[3]) << 16);
        uint32_t pa3 = (uint32_t)dory2_f32_to_bf16(p1[2]) | ((uint32_t)dory2_f32_to_bf16(p1[3]) << 16);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int d_col = d_base + nt * 8 + grp;
            uint32_t vb0 = (uint32_t)sm_v[tid4 * 2][d_col] | ((uint32_t)sm_v[tid4 * 2 + 1][d_col] << 16);
            uint32_t vb1 = (uint32_t)sm_v[8 + tid4 * 2][d_col] | ((uint32_t)sm_v[8 + tid4 * 2 + 1][d_col] << 16);
            dory2_mma_bf16_m16n8k16_f32(o[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int dc0 = d_base + nt * 8 + tid4 * 2;
        int dc1 = dc0 + 1;
        if (r0 < b_cnt) {
            size_t base0 = ((size_t)(b0 + r0) * 24 + h) * 128;
            out[base0 + dc0] = o[nt][0] * inv_l0;
            out[base0 + dc1] = o[nt][1] * inv_l0;
        }
        if (r1 < b_cnt) {
            size_t base1 = ((size_t)(b0 + r1) * 24 + h) * 128;
            out[base1 + dc0] = o[nt][2] * inv_l1;
            out[base1 + dc1] = o[nt][3] * inv_l1;
        }
    }
}

// ============================================================================
// 11. Two-Stage GPU Argmax (`vocab = 131,072`, Stage 2 writes winning `int32_t` on GPU!)
// ============================================================================

extern "C" __global__ void dory2_argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int B,
    int vocab
) {
    int b = blockIdx.y;
    int blk = blockIdx.x;
    if (b >= B) return;

    const float* row = logits + (size_t)b * vocab;
    int chunk = (vocab + 127) >> 7;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > vocab) end = vocab;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -3.402823466e+38f;
        int32_t bi = (lane < 8) ? sm_i[lane] : vocab;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_vals[(size_t)b * 128 + blk] = bv;
            out_ids[(size_t)b * 128 + blk] = bi;
        }
    }
}

// Stage 2: Reduces 128 Stage-1 pairs on GPU and writes `out_tok_ids[b]` (`grid = (1, B, 1)`, `block = 128`)
extern "C" __global__ void dory2_argmax_stage2_f32(
    const float* __restrict__ in_vals,
    const int32_t* __restrict__ in_ids,
    int32_t* __restrict__ out_tok_ids,
    int B
) {
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (launched with block = 128)
    if (b >= B) return;

    float bv = (tid < 128) ? in_vals[(size_t)b * 128 + tid] : -3.402823466e+38f;
    int32_t bi = (tid < 128) ? in_ids[(size_t)b * 128 + tid] : 0x7FFFFFFF;

    __shared__ float sm_v[4];
    __shared__ int32_t sm_i[4];
    int lane = tid & 31;
    int warp = tid >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 4) ? sm_v[lane] : -3.402823466e+38f;
        int32_t fi = (lane < 4) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            out_tok_ids[b] = fi;
        }
    }
}

// ============================================================================
// 12. Issue `#1454`: FTZ-Safe Masked 2-Stage GPU Argmax (`0 B` extra VRAM!)
// ============================================================================
// Converts FP32 logits to a strictly monotonic `uint32_t` order key using raw
// bit patterns (`__float_as_uint`), immune to `--ftz=true` subnormal flushing:
//   - Masked / NaN / `-inf` -> `0u` (excluded sentinel)
//   - `-0.0` and `+0.0` -> `0x80000000u` (equal, lowest token ID wins)
//   - Negative finite (`-FLT_MAX .. -min_subnorm`) -> `~bits` (`0x00800000 .. 0x7FFFFFFE`)
//   - Positive finite & `+inf` -> `bits | 0x80000000u` (`0x80000001 .. 0xFF800000`)

__device__ __forceinline__ uint32_t dory2_f32_to_order_key_1454(float v) {
    return leansonic::common::f32_sortable_rank_u32(v);
}

extern "C" __global__ void dory2_argmax_masked_stage1_f32(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ allow_mask,
    uint32_t* __restrict__ out_keys,
    int32_t* __restrict__ out_ids,
    int vocab
) {
    int blk = blockIdx.x;
    int chunk = (vocab + 127) >> 7;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > vocab) end = vocab;

    uint32_t best_k = 0u;
    int32_t best_i = 0x7FFFFFFF;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint32_t w = allow_mask[i >> 5];
        if (((w >> (i & 31)) & 1u) != 0u) {
            uint32_t k = dory2_f32_to_order_key_1454(logits[i]);
            if (k > best_k || (k == best_k && k != 0u && i < best_i)) {
                best_k = k;
                best_i = i;
            }
        }
    }

    __shared__ uint32_t sm_k[8];
    __shared__ int32_t sm_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ok > best_k || (ok == best_k && ok != 0u && oi < best_i)) {
            best_k = ok;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_k[warp] = best_k;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t bk = (lane < 8) ? sm_k[lane] : 0u;
        int32_t bi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_keys[blk] = bk;
            out_ids[blk] = bi;
        }
    }
}

extern "C" __global__ void dory2_argmax_masked_stage2_f32(
    const uint32_t* __restrict__ in_keys,
    const int32_t* __restrict__ in_ids,
    int32_t* __restrict__ out_tok_id,
    int32_t fallback_tok_id
) {
    int tid = threadIdx.x;
    uint32_t bk = (tid < 128) ? in_keys[tid] : 0u;
    int32_t bi = (tid < 128) ? in_ids[tid] : 0x7FFFFFFF;

    __shared__ uint32_t sm_k[4];
    __shared__ int32_t sm_i[4];
    int lane = tid & 31;
    int warp = tid >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
            bk = ok;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_k[warp] = bk;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t fk = (lane < 4) ? sm_k[lane] : 0u;
        int32_t fi = (lane < 4) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, fk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            if (ok > fk || (ok == fk && ok != 0u && oi < fi)) {
                fk = ok;
                fi = oi;
            }
        }
        if (lane == 0) {
            out_tok_id[0] = (fk == 0u) ? fallback_tok_id : fi;
        }
    }
}

// ============================================================================
// 13. Issue `#1484`: Direct Masked Q8_0 DP4A LM Head + 1,024-CTA Argmax (`+0 B` VRAM)
// ============================================================================
// Computes the EXACT same DP4A + FP16 scale + XOR warp-sum FP32 dot product as
// `dory2_q8_dp4a_row_b1_impl`, evaluating ONLY rows whose allow-bitset bit is 1.
// Partitioning: 1,024 CTAs × 8 warps = 4,096 mask words split into even/odd bits
// (`m = allow_mask[j] & (0x55555555u << (warp & 1))`), bijectively covering all 131,072
// vocab IDs with <= 16 rows/warp and writing 1,024 (key, id) pairs directly into the
// pre-allocated `8 × 128 = 1,024` `argmax_vals` / `argmax_ids` buffers (`+0 B` VRAM).

__device__ __forceinline__ float dory2_q8_dp4a_row_b1_val_1484(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int row,
    int K
) {
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (size_t)row * K);
    const int4* x_vec = reinterpret_cast<const int4*>(x_i8);
    const uint16_t* ws_row = w_scale_f16 + (size_t)row * n_blks;

    float sum = 0.0f;
    for (int blk = lane; blk < n_blks; blk += 32) {
        int4 w0 = w_row[blk * 2];
        int4 w1 = w_row[blk * 2 + 1];
        int4 x0 = x_vec[blk * 2];
        int4 x1 = x_vec[blk * 2 + 1];
        int acc = 0;
        acc = __dp4a(w0.x, x0.x, acc);
        acc = __dp4a(w0.y, x0.y, acc);
        acc = __dp4a(w0.z, x0.z, acc);
        acc = __dp4a(w0.w, x0.w, acc);
        acc = __dp4a(w1.x, x1.x, acc);
        acc = __dp4a(w1.y, x1.y, acc);
        acc = __dp4a(w1.z, x1.z, acc);
        acc = __dp4a(w1.w, x1.w, acc);
        float ws = dory2_fp16_to_f32(ws_row[blk]);
        sum += (float)acc * (ws * x_scale[blk]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    return sum;
}

extern "C" __global__ void dory2_q8_dp4a_masked_lmhead_argmax_stage1_1484(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ allow_mask,
    uint32_t* __restrict__ out_keys,
    int32_t* __restrict__ out_ids,
    int K
) {
    int cta = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int word_idx = cta + ((warp >> 1) << 10); // 0..4095
    uint32_t m = allow_mask[word_idx] & (0x55555555u << (warp & 1));

    uint32_t best_k = 0u;
    int32_t best_i = 0x7FFFFFFF;
    while (m != 0u) {
        int bit = __ffs(m) - 1;
        m &= (m - 1u);
        int row = (word_idx << 5) + bit;
        float val = dory2_q8_dp4a_row_b1_val_1484(w_i8, w_scale_f16, x_i8, x_scale, row, K);
        if (lane == 0) {
            uint32_t k = dory2_f32_to_order_key_1454(val);
            if (k > best_k || (k == best_k && k != 0u && row < best_i)) {
                best_k = k;
                best_i = row;
            }
        }
    }

    __shared__ uint32_t sm_k[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) {
        sm_k[warp] = best_k;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t bk = (lane < 8) ? sm_k[lane] : 0u;
        int32_t bi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_keys[cta] = bk;
            out_ids[cta] = bi;
        }
    }
}

extern "C" __global__ void dory2_argmax_masked_stage2_1024_1484(
    const uint32_t* __restrict__ in_keys,
    const int32_t* __restrict__ in_ids,
    int32_t* __restrict__ out_tok_id,
    int32_t fallback_tok_id
) {
    int tid = threadIdx.x; // 0..255
    uint32_t bk = 0u;
    int32_t bi = 0x7FFFFFFF;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = tid + (s << 8);
        uint32_t k = in_keys[idx];
        int32_t id = in_ids[idx];
        if (k > bk || (k == bk && k != 0u && id < bi)) {
            bk = k;
            bi = id;
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
            bk = ok;
            bi = oi;
        }
    }
    __shared__ uint32_t sm_k[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) {
        sm_k[warp] = bk;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t rk = (lane < 8) ? sm_k[lane] : 0u;
        int32_t ri = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t nk = __shfl_xor_sync(0xFFFFFFFFu, rk, off);
            int32_t ni = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (nk > rk || (nk == rk && nk != 0u && ni < ri)) {
                rk = nk;
                ri = ni;
            }
        }
        if (lane == 0) {
            out_tok_id[0] = (rk == 0u) ? fallback_tok_id : ri;
        }
    }
}

// ============================================================================
// 13b. Issue `#1508`: Fused 1,024-CTA Union-Masked Batched Q8_0 DP4A LM Head + Argmax
// ============================================================================
extern "C" __global__ void dory2_q8_dp4a_masked_batch_lmhead_argmax_stage1_1508(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ allow_masks,
    uint32_t* __restrict__ out_keys,
    int32_t* __restrict__ out_ids,
    int B,
    int K,
    int mask_words
) {
    int cta = blockIdx.x;        // 0..1023
    int warp = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31; // 0..31
    int word_idx = cta + ((warp >> 1) << 10); // 0..4095
    uint32_t eo = 0x55555555u << (warp & 1);

    uint32_t mb[7];
    uint32_t union_m = 0u;
    #pragma unroll
    for (int b = 0; b < 7; ++b) {
        uint32_t m = (b < B) ? (allow_masks[(size_t)b * mask_words + word_idx] & eo) : 0u;
        mb[b] = m;
        union_m |= m;
    }

    uint32_t best_k[7];
    int32_t best_i[7];
    #pragma unroll
    for (int b = 0; b < 7; ++b) {
        best_k[b] = 0u;
        best_i[b] = 0x7FFFFFFF;
    }

    int n_blks = K >> 5;
    while (union_m != 0u) {
        int bit = __ffs(union_m) - 1;
        union_m &= (union_m - 1u);
        int row = (word_idx << 5) + bit;
        uint32_t bit_mask = 1u << bit;

        const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (size_t)row * K);
        const uint16_t* ws_row = w_scale_f16 + (size_t)row * n_blks;

        float sum[7];
        #pragma unroll
        for (int b = 0; b < 7; ++b) sum[b] = 0.0f;

        for (int blk = lane; blk < n_blks; blk += 32) {
            int4 w0 = w_row[blk * 2];
            int4 w1 = w_row[blk * 2 + 1];
            float ws = dory2_fp16_to_f32(ws_row[blk]);
            #pragma unroll
            for (int b = 0; b < 7; ++b) {
                if ((mb[b] & bit_mask) != 0u) {
                    const int4* x_vec = reinterpret_cast<const int4*>(x_i8 + (size_t)b * K);
                    int4 x0 = x_vec[blk * 2];
                    int4 x1 = x_vec[blk * 2 + 1];
                    int acc = 0;
                    acc = __dp4a(w0.x, x0.x, acc);
                    acc = __dp4a(w0.y, x0.y, acc);
                    acc = __dp4a(w0.z, x0.z, acc);
                    acc = __dp4a(w0.w, x0.w, acc);
                    acc = __dp4a(w1.x, x1.x, acc);
                    acc = __dp4a(w1.y, x1.y, acc);
                    acc = __dp4a(w1.z, x1.z, acc);
                    acc = __dp4a(w1.w, x1.w, acc);
                    sum[b] += (float)acc * (ws * x_scale[(size_t)b * n_blks + blk]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 7; ++b) {
            if ((mb[b] & bit_mask) != 0u) {
                float s = sum[b];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
                }
                if (lane == 0) {
                    uint32_t k = dory2_f32_to_order_key_1454(s);
                    if (k > best_k[b] || (k == best_k[b] && k != 0u && row < best_i[b])) {
                        best_k[b] = k;
                        best_i[b] = row;
                    }
                }
            }
        }
    }

    __shared__ uint32_t sm_k[7][8];
    __shared__ int32_t sm_i[7][8];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < 7; ++b) {
            sm_k[b][warp] = best_k[b];
            sm_i[b][warp] = best_i[b];
        }
    }
    __syncthreads();
    if (warp < B) {
        uint32_t bk = (lane < 8) ? sm_k[warp][lane] : 0u;
        int32_t bi = (lane < 8) ? sm_i[warp][lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_keys[(size_t)warp * 1024 + cta] = bk;
            out_ids[(size_t)warp * 1024 + cta] = bi;
        }
    }
}

extern "C" __global__ void dory2_argmax_masked_batch_stage2_1024_1508(
    const uint32_t* __restrict__ in_keys,
    const int32_t* __restrict__ in_ids,
    int32_t* __restrict__ out_tok_ids,
    int32_t fallback_tok_id
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const uint32_t* row_k = in_keys + (size_t)b * 1024;
    const int32_t* row_i = in_ids + (size_t)b * 1024;
    uint32_t bk = 0u;
    int32_t bi = 0x7FFFFFFF;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = tid + (s << 8);
        uint32_t k = row_k[idx];
        int32_t id = row_i[idx];
        if (k > bk || (k == bk && k != 0u && id < bi)) {
            bk = k;
            bi = id;
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
            bk = ok;
            bi = oi;
        }
    }
    __shared__ uint32_t sm_k[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) {
        sm_k[warp] = bk;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t rk = (lane < 8) ? sm_k[lane] : 0u;
        int32_t ri = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t nk = __shfl_xor_sync(0xFFFFFFFFu, rk, off);
            int32_t ni = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (nk > rk || (nk == rk && nk != 0u && ni < ri)) {
                rk = nk;
                ri = ni;
            }
        }
        if (lane == 0) {
            out_tok_ids[b] = (rk == 0u) ? fallback_tok_id : ri;
        }
    }
}

// ============================================================================
// 14. Issue `#1480`: Per-Row Batched Masked 2-Stage Argmax (`B <= 7`, Row 7 Masks)
// ============================================================================

extern "C" __global__ void dory2_argmax_masked_batch_stage1_1480(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ allow_masks,
    uint32_t* __restrict__ out_keys,
    int32_t* __restrict__ out_ids,
    int vocab,
    int mask_words
) {
    int blk = blockIdx.x; // 0..127
    int row = blockIdx.y; // 0..B-1
    const float* row_logits = logits + (size_t)row * vocab;
    const uint32_t* row_mask = allow_masks + (size_t)row * mask_words;
    int chunk = (vocab + 127) >> 7;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > vocab) end = vocab;

    uint32_t best_k = 0u;
    int32_t best_i = 0x7FFFFFFF;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint32_t w = row_mask[i >> 5];
        if (((w >> (i & 31)) & 1u) != 0u) {
            uint32_t k = dory2_f32_to_order_key_1454(row_logits[i]);
            if (k > best_k || (k == best_k && k != 0u && i < best_i)) {
                best_k = k;
                best_i = i;
            }
        }
    }

    __shared__ uint32_t sm_k[8];
    __shared__ int32_t sm_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ok > best_k || (ok == best_k && ok != 0u && oi < best_i)) {
            best_k = ok;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_k[warp] = best_k;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t bk = (lane < 8) ? sm_k[lane] : 0u;
        int32_t bi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_keys[row * 128 + blk] = bk;
            out_ids[row * 128 + blk] = bi;
        }
    }
}

extern "C" __global__ void dory2_argmax_masked_batch_stage2_1480(
    const uint32_t* __restrict__ in_keys,
    const int32_t* __restrict__ in_ids,
    int32_t* __restrict__ out_tok_ids,
    int32_t fallback_tok_id
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    uint32_t bk = (tid < 128) ? in_keys[row * 128 + tid] : 0u;
    int32_t bi = (tid < 128) ? in_ids[row * 128 + tid] : 0x7FFFFFFF;

    __shared__ uint32_t sm_k[4];
    __shared__ int32_t sm_i[4];
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
            bk = ok;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_k[warp] = bk;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t fk = (lane < 4) ? sm_k[lane] : 0u;
        int32_t fi = (lane < 4) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, fk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            if (ok > fk || (ok == fk && ok != 0u && oi < fi)) {
                fk = ok;
                fi = oi;
            }
        }
        if (lane == 0) {
            out_tok_ids[row] = (fk == 0u) ? fallback_tok_id : fi;
        }
    }
}

// ============================================================================
// 15. Issue `#1514`: Named Tool-Choice Single-Row Q8_0 DP4A Batch Verifier
// ============================================================================
// Grid = `(B, 1, 1)` (`3 <= B <= 7`), Block = `(32, 1, 1)` (1 warp per row).
// Shares `draft_toks_dev[0..B+1]` (`[cur, f_1, ..., f_B]`): row `j` reads its
// unique allowed vocab ID `target_id = draft_toks_dev[j + 1]`, evaluates ONLY
// that 1 row of the Q8_0 LM head via `dory2_q8_dp4a_row_b1_val_1484` (0-ULP
// identical to Solo `#1484` & dense LM head), and maps NaN/`-inf` (order key 0)
// to `fallback_tok_id` (`IM_END`). `+0 B` SMEM, `+0 B` VRAM, `0` mask H2D.
extern "C" __global__ void dory2_q8_dp4a_named_single_batch_1514(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ draft_toks_shifted,
    int32_t* __restrict__ out_tok_ids,
    int K,
    int vocab_size,
    int32_t fallback_tok_id
) {
    int row = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    int target_id = (int)draft_toks_shifted[row + 1];
    if (target_id < 0 || target_id >= vocab_size) {
        if (lane == 0) {
            out_tok_ids[row] = fallback_tok_id;
        }
        return;
    }
    int n_blks = K >> 5;
    float v = dory2_q8_dp4a_row_b1_val_1484(
        w_i8,
        w_scale_f16,
        x_i8 + (size_t)row * (size_t)K,
        x_scale + (size_t)row * (size_t)n_blks,
        target_id,
        K
    );
    if (lane == 0) {
        uint32_t key = dory2_f32_to_order_key_1454(v);
        out_tok_ids[row] = (key == 0u) ? fallback_tok_id : (int32_t)target_id;
    }
}

// ============================================================================
// 16. Wave 3 (`#1714` & `#1706`):
//     - `100% 0-ULP` 8-Warp Butterfly Split-K `W8A8 IMMA.16832` (`18,432 B` SMEM, `3 CTAs/SM`)
//     - `+0 B` Device VRAM Subset-Row Masked GPU Argmax (`dory2_argmax_masked_subset_*_1706`)
// ============================================================================

union Dory2ImmaB16Smem1714 {
    struct {
        uint32_t x_u32[32][leansonic::verified::kDory2ImmaMaxB1714][8]; // 16,384 B
        float xs[leansonic::verified::kDory2ImmaMaxB1714][32];          // 2,048 B
    } stage;
    float red[leansonic::verified::kDory2ImmaWarps1714][leansonic::verified::kDory2ImmaMaxB1714][16]; // 8,192 B
};

template <int BN_TILES>
__device__ __forceinline__ void dory2_w8a8_imma_0ulp_b16_impl_1714(
    Dory2ImmaB16Smem1714& sm,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int n0,
    int K,
    int accum_mode
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tidg = lane & 3;
    int r0 = gid;
    int r1 = gid + 8;
    int hi_lo = (gid >> 2) & 1;
    int hi_hi = hi_lo ^ 1;
    int n_blks = K >> 5;
    int max_int4 = n_blks << 1;

    float p[4][BN_TILES][4];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        #pragma unroll
        for (int ni = 0; ni < BN_TILES; ++ni) {
            p[sub][ni][0] = 0.0f;
            p[sub][ni][1] = 0.0f;
            p[sub][ni][2] = 0.0f;
            p[sub][ni][3] = 0.0f;
        }
    }

    for (int blk0 = 0; blk0 < n_blks; blk0 += 32) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 256 + tid;
            int b = idx >> 6;
            int lb = (idx >> 1) & 31;
            int hi = idx & 1;
            int g_i4 = (blk0 << 1) + (idx & 63);
            int4 xv = make_int4(0, 0, 0, 0);
            if (b < B && g_i4 < max_int4) {
                xv = reinterpret_cast<const int4*>(x_i8 + (size_t)b * K)[g_i4];
            }
            int hi_swz = hi ^ ((b >> 2) & 1);
            *reinterpret_cast<int4*>(&sm.stage.x_u32[lb][b][hi_swz * 4]) = xv;
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b = pass * 8 + warp;
            int gb = blk0 + lane;
            sm.stage.xs[b][lane] = (b < B && gb < n_blks)
                ? x_scale[(size_t)b * n_blks + gb]
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lb = (sub << 3) + warp;
            int blk = blk0 + lb;
            if (blk < n_blks) {
                uint32_t a0 = sm.stage.x_u32[lb][r0][hi_lo * 4 + tidg];
                uint32_t a1 = sm.stage.x_u32[lb][r1][hi_lo * 4 + tidg];
                uint32_t a2 = sm.stage.x_u32[lb][r0][hi_hi * 4 + tidg];
                uint32_t a3 = sm.stage.x_u32[lb][r1][hi_hi * 4 + tidg];
                float xs0 = sm.stage.xs[r0][lb];
                float xs1 = sm.stage.xs[r1][lb];

                #pragma unroll
                for (int ni = 0; ni < BN_TILES; ++ni) {
                    int col_base = n0 + ni * 8;
                    int wn = col_base + gid;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (wn < N) {
                        const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                            w_i8 + (size_t)wn * K + ((size_t)blk << 5)
                        );
                        b0 = __ldcs(&wp[tidg]);
                        b1 = __ldcs(&wp[tidg + 4]);
                    }
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                    );
                    int c0 = col_base + tidg * 2;
                    int c1 = c0 + 1;
                    float ws0 = (c0 < N) ? dory2_fp16_to_f32(__ldcs(&w_scale_f16[(size_t)c0 * n_blks + blk])) : 0.0f;
                    float ws1 = (c1 < N) ? dory2_fp16_to_f32(__ldcs(&w_scale_f16[(size_t)c1 * n_blks + blk])) : 0.0f;
                    p[sub][ni][0] = fmaf((float)d0, __fmul_rn(ws0, xs0), p[sub][ni][0]);
                    p[sub][ni][1] = fmaf((float)d1, __fmul_rn(ws1, xs0), p[sub][ni][1]);
                    p[sub][ni][2] = fmaf((float)d2, __fmul_rn(ws0, xs1), p[sub][ni][2]);
                    p[sub][ni][3] = fmaf((float)d3, __fmul_rn(ws1, xs1), p[sub][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < BN_TILES; ++ni) {
        int lc0 = ni * 8 + tidg * 2;
        sm.red[warp][r0][lc0]     = __fadd_rn(__fadd_rn(p[0][ni][0], p[2][ni][0]), __fadd_rn(p[1][ni][0], p[3][ni][0]));
        sm.red[warp][r0][lc0 + 1] = __fadd_rn(__fadd_rn(p[0][ni][1], p[2][ni][1]), __fadd_rn(p[1][ni][1], p[3][ni][1]));
        sm.red[warp][r1][lc0]     = __fadd_rn(__fadd_rn(p[0][ni][2], p[2][ni][2]), __fadd_rn(p[1][ni][2], p[3][ni][2]));
        sm.red[warp][r1][lc0 + 1] = __fadd_rn(__fadd_rn(p[0][ni][3], p[2][ni][3]), __fadd_rn(p[1][ni][3], p[3][ni][3]));
    }
    __syncthreads();

    constexpr int BN = BN_TILES * leansonic::verified::kDory2W8BnPerTile1738;
    if (tid < 16 * BN) {
        int b = tid / BN;
        int lc = tid - b * BN;
        int col = n0 + lc;
        if (b < B && col < N) {
            float e0 = __fadd_rn(
                __fadd_rn(sm.red[0][b][lc], sm.red[4][b][lc]),
                __fadd_rn(sm.red[2][b][lc], sm.red[6][b][lc])
            );
            float e1 = __fadd_rn(
                __fadd_rn(sm.red[1][b][lc], sm.red[5][b][lc]),
                __fadd_rn(sm.red[3][b][lc], sm.red[7][b][lc])
            );
            float s = __fadd_rn(e0, e1);
            size_t idx = (size_t)b * N + col;
            if (accum_mode == 0) {
                out[idx] = s;
            } else if (accum_mode == 1) {
                out[idx] = __fadd_rn(out[idx], s);
            } else if (accum_mode == 2) {
                out[idx] = fmaf(out_gate[col], s, out[idx]);
            } else {
                out[idx] = __fmul_rn(out_gate[col], s);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) dory2_w8a8_imma_0ulp_bn8_b16_1714_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    __shared__ Dory2ImmaB16Smem1714 sm;
    int n0 = (int)blockIdx.x * 8;
    if (B <= 0 || N <= 0 || K <= 0) return;
    dory2_w8a8_imma_0ulp_b16_impl_1714<1>(
        sm, w_i8, w_scale_f16, x_i8, x_scale, out_gate, out, B, N, n0, K, accum_mode
    );
}

extern "C" __global__ void __launch_bounds__(256, 3) dory2_w8a8_imma_0ulp_bn16_b16_1714_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    int B,
    int N,
    int K,
    int accum_mode
) {
    __shared__ Dory2ImmaB16Smem1714 sm;
    int n0 = (int)blockIdx.x * 16;
    if (B <= 0 || N <= 0 || K <= 0) return;
    dory2_w8a8_imma_0ulp_b16_impl_1714<2>(
        sm, w_i8, w_scale_f16, x_i8, x_scale, out_gate, out, B, N, n0, K, accum_mode
    );
}

extern "C" __global__ void __launch_bounds__(256, 3) dory2_w8a8_imma_gdp6_0ulp_b16_1714_f32(
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wz_i8, const uint16_t* __restrict__ wz_s, float* __restrict__ out_z,
    const int8_t* __restrict__ wa_i8, const uint16_t* __restrict__ wa_s, float* __restrict__ out_a,
    const int8_t* __restrict__ wb_i8, const uint16_t* __restrict__ wb_s, float* __restrict__ out_b,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int B,
    int K
) {
    __shared__ Dory2ImmaB16Smem1714 sm;
    int bx = (int)blockIdx.x;
    if (bx >= leansonic::verified::kDory2Gdp6ImmaCtaTotal1714 || B <= 0 || K <= 0) return;
    const int8_t* wi8;
    const uint16_t* ws;
    float* out;
    int n0;
    int N;
    if (bx < 576) {
        wi8 = wv_i8; ws = wv_s; out = out_v; n0 = bx * 16; N = 9216;
    } else if (bx < 672) {
        wi8 = wk_i8; ws = wk_s; out = out_k; n0 = (bx - 576) * 16; N = 1536;
    } else if (bx < 704) {
        wi8 = wq_i8; ws = wq_s; out = out_q; n0 = (bx - 672) * 16; N = 512;
    } else if (bx < 896) {
        wi8 = wz_i8; ws = wz_s; out = out_z; n0 = (bx - 704) * 16; N = 3072;
    } else if (bx < 902) {
        wi8 = wa_i8; ws = wa_s; out = out_a; n0 = (bx - 896) * 16; N = 96;
    } else {
        wi8 = wb_i8; ws = wb_s; out = out_b; n0 = (bx - 902) * 16; N = 288;
    }
    dory2_w8a8_imma_0ulp_b16_impl_1714<2>(
        sm, wi8, ws, x_i8, x_scale, nullptr, out, B, N, n0, K, 0
    );
}

extern "C" __global__ void __launch_bounds__(256, 3) dory2_w8a8_imma_gqa3_0ulp_b16_1714_f32(
    const int8_t* __restrict__ wq_i8, const uint16_t* __restrict__ wq_s, float* __restrict__ out_q,
    const int8_t* __restrict__ wk_i8, const uint16_t* __restrict__ wk_s, float* __restrict__ out_k,
    const int8_t* __restrict__ wv_i8, const uint16_t* __restrict__ wv_s, float* __restrict__ out_v,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int B,
    int K
) {
    __shared__ Dory2ImmaB16Smem1714 sm;
    int bx = (int)blockIdx.x;
    if (bx >= leansonic::verified::kDory2Gqa3ImmaCtaTotal1714 || B <= 0 || K <= 0) return;
    const int8_t* wi8;
    const uint16_t* ws;
    float* out;
    int n0;
    int N;
    if (bx < 192) {
        wi8 = wq_i8; ws = wq_s; out = out_q; n0 = bx * 16; N = 3072;
    } else if (bx < 256) {
        wi8 = wk_i8; ws = wk_s; out = out_k; n0 = (bx - 192) * 16; N = 1024;
    } else {
        wi8 = wv_i8; ws = wv_s; out = out_v; n0 = (bx - 256) * 16; N = 1024;
    }
    dory2_w8a8_imma_0ulp_b16_impl_1714<2>(
        sm, wi8, ws, x_i8, x_scale, nullptr, out, B, N, n0, K, 0
    );
}

// Issue `#1706`: Subset-Row (`R` bitmask) Masked GPU Argmax Stage 1 (`+0 B` device VRAM).
// Non-selected rows (`((row_mask_r >> row) & 1u) == 0u`) exit uniformly across the entire CTA;
// selected rows map to packed mask slot `popc(row_mask_r & ((1u << row) - 1u))` without touching `logits`.
extern "C" __global__ void dory2_argmax_masked_subset_stage1_1706(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ packed_allow_masks,
    uint32_t* __restrict__ out_keys,
    int32_t* __restrict__ out_ids,
    uint32_t row_mask_r,
    int vocab,
    int mask_words
) {
    int blk = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    if (((row_mask_r >> row) & 1u) == 0u) return;

    int mask_idx = __popc(row_mask_r & ((1u << row) - 1u));
    const float* row_logits = logits + (size_t)row * (size_t)vocab;
    const uint32_t* row_mask = packed_allow_masks + (size_t)mask_idx * (size_t)mask_words;
    int chunk = (vocab + 127) >> 7;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > vocab) end = vocab;

    uint32_t best_k = 0u;
    int32_t best_i = 0x7FFFFFFF;
    for (int i = start + (int)threadIdx.x; i < end; i += (int)blockDim.x) {
        uint32_t w = row_mask[i >> 5];
        if (((w >> (i & 31)) & 1u) != 0u) {
            uint32_t k = dory2_f32_to_order_key_1454(row_logits[i]);
            if (k > best_k || (k == best_k && k != 0u && i < best_i)) {
                best_k = k;
                best_i = i;
            }
        }
    }

    __shared__ uint32_t sm_k[8];
    __shared__ int32_t sm_i[8];
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ok > best_k || (ok == best_k && ok != 0u && oi < best_i)) {
            best_k = ok;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_k[warp] = best_k;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t bk = (lane < 8) ? sm_k[lane] : 0u;
        int32_t bi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_keys[row * leansonic::verified::kDory2JsonStage1Chunks1706 + blk] = bk;
            out_ids[row * leansonic::verified::kDory2JsonStage1Chunks1706 + blk] = bi;
        }
    }
}

extern "C" __global__ void dory2_argmax_masked_subset_stage2_1706(
    const uint32_t* __restrict__ in_keys,
    const int32_t* __restrict__ in_ids,
    int32_t* __restrict__ out_tok_ids,
    uint32_t row_mask_r,
    int32_t fallback_tok_id
) {
    int row = (int)blockIdx.x;
    if (((row_mask_r >> row) & 1u) == 0u) return;

    int tid = (int)threadIdx.x;
    uint32_t bk = (tid < leansonic::verified::kDory2JsonStage1Chunks1706)
        ? in_keys[row * leansonic::verified::kDory2JsonStage1Chunks1706 + tid]
        : 0u;
    int32_t bi = (tid < leansonic::verified::kDory2JsonStage1Chunks1706)
        ? in_ids[row * leansonic::verified::kDory2JsonStage1Chunks1706 + tid]
        : 0x7FFFFFFF;

    __shared__ uint32_t sm_k[4];
    __shared__ int32_t sm_i[4];
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
            bk = ok;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_k[warp] = bk;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t fk = (lane < 4) ? sm_k[lane] : 0u;
        int32_t fi = (lane < 4) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, fk, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            if (ok > fk || (ok == fk && ok != 0u && oi < fi)) {
                fk = ok;
                fi = oi;
            }
        }
        if (lane == 0) {
            out_tok_ids[row] = (fk == 0u) ? fallback_tok_id : fi;
        }
    }
}
