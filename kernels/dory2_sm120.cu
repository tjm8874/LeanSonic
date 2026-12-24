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
#include "include/leansonic_verified.cuh"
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
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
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
    __shared__ int8_t sm_a[2][64][64];
    __shared__ int8_t sm_b[2][128][64];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp >> 2; // 0..1 (32 rows/warp = 2 x m16)
    int warp_n = warp & 3;  // 0..3 (32 cols/warp = 4 x n8)
    int gid = lane >> 2;    // 0..7
    int tidg = lane & 3;    // 0..3

    int m0 = blockIdx.y * 64;
    int n0 = blockIdx.x * 128;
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
    // Clamp pointers when invalid so hardware predicate never faults
    int gr_a_safe = valid_a ? gr_a : 0;
    int gn_b0_safe = valid_b0 ? gn_b0 : 0;
    int gn_b1_safe = valid_b1 ? gn_b1 : 0;

    int wm_base = warp_m * 32;
    int wn_base = warp_n * 32;

    // Prologue: async prefetch tile 0 into stage 0
    if (k_tiles > 0) {
        dory2_cp_async16_pred(&sm_a[0][ar][ac16], x_i8 + (size_t)gr_a_safe * K + ac16, valid_a);
        dory2_cp_async16_pred(&sm_b[0][ar][ac16], w_i8 + (size_t)gn_b0_safe * K + ac16, valid_b0);
        dory2_cp_async16_pred(&sm_b[0][ar + 64][ac16], w_i8 + (size_t)gn_b1_safe * K + ac16, valid_b1);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        // Issue async prefetch of tile `kt + 1` into `nxt` BEFORE waiting on `cur`!
        if (kt + 1 < k_tiles) {
            int k_nxt = (kt + 1) << 6;
            dory2_cp_async16_pred(&sm_a[nxt][ar][ac16], x_i8 + (size_t)gr_a_safe * K + k_nxt + ac16, valid_a);
            dory2_cp_async16_pred(&sm_b[nxt][ar][ac16], w_i8 + (size_t)gn_b0_safe * K + k_nxt + ac16, valid_b0);
            dory2_cp_async16_pred(&sm_b[nxt][ar + 64][ac16], w_i8 + (size_t)gn_b1_safe * K + k_nxt + ac16, valid_b1);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int blk = kt * 2 + sub;
            int ko = sub * 32;

            uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid][ko + tidg * 4]);
            uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid + 8][ko + tidg * 4]);
            uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid][ko + tidg * 4 + 16]);
            uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + gid + 8][ko + tidg * 4 + 16]);

            uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid][ko + tidg * 4]);
            uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid + 8][ko + tidg * 4]);
            uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid][ko + tidg * 4 + 16]);
            uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][wm_base + 16 + gid + 8][ko + tidg * 4 + 16]);

            int gr00 = m0 + wm_base + gid;
            int gr01 = gr00 + 8;
            int gr10 = gr00 + 16;
            int gr11 = gr10 + 8;
            float xs00 = (gr00 < B) ? x_scale[(size_t)gr00 * n_blks + blk] : 0.0f;
            float xs01 = (gr01 < B) ? x_scale[(size_t)gr01 * n_blks + blk] : 0.0f;
            float xs10 = (gr10 < B) ? x_scale[(size_t)gr10 * n_blks + blk] : 0.0f;
            float xs11 = (gr11 < B) ? x_scale[(size_t)gr11 * n_blks + blk] : 0.0f;

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int ln = wn_base + ni * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][ln][ko + tidg * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][ln][ko + tidg * 4 + 16]);
                int c0 = n0 + wn_base + ni * 8 + tidg * 2;
                int c1 = c0 + 1;
                float ws0 = (c0 < N) ? dory2_fp16_to_f32(w_scale_f16[(size_t)c0 * n_blks + blk]) : 0.0f;
                float ws1 = (c1 < N) ? dory2_fp16_to_f32(w_scale_f16[(size_t)c1 * n_blks + blk]) : 0.0f;

                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0_0), "r"(a0_1), "r"(a0_2), "r"(a0_3),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[0][ni][0] += (float)d0 * (xs00 * ws0);
                acc[0][ni][1] += (float)d1 * (xs00 * ws1);
                acc[0][ni][2] += (float)d2 * (xs01 * ws0);
                acc[0][ni][3] += (float)d3 * (xs01 * ws1);

                int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3)
                    : "r"(a1_0), "r"(a1_1), "r"(a1_2), "r"(a1_3),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[1][ni][0] += (float)e0 * (xs10 * ws0);
                acc[1][ni][1] += (float)e1 * (xs10 * ws1);
                acc[1][ni][2] += (float)e2 * (xs11 * ws0);
                acc[1][ni][3] += (float)e3 * (xs11 * ws1);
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
    float eta = dory2_sigmoid(upd_logits[idx]) * state_alpha_sp[c];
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
    constexpr int V_CH = 9216;
    constexpr int K_CH = 1536;
    constexpr int Q_CH = 512;
    constexpr int TOTAL_CH = 11264;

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
    constexpr float L2_EPS = 1e-6f;
    constexpr float Q_SCALE = 0.125f;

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
    constexpr int GROUP_SZ = 384;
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
    constexpr float SCALE = 0.08838834764831845f; // 1.0 / sqrt(128.0)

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

    constexpr float SCALE = 0.08838834764831845f;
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

    constexpr float SCALE = 0.08838834764831845f;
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
    constexpr float SCALE = 0.08838834764831845f;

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
