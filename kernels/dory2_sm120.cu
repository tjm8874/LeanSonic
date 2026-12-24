// LeanSonic — Issue #1423: NVIDIA-Nemotron-Labs-Dory2.0-4B Blackwell sm_120a Kernels
// ==================================================================================
// Clean-room CUDA kernels for Elastic Latent Recurrence × 3-Householder Rectangular GDP:
//   - Full-rate Blackwell sm_120a W8A8 INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
//     over 16-byte aligned SoA Q8_0 weights `(w_i8[N, K], w_scale[N, K/32])`
//   - Vectorized `int4` (`LDG.E.128`) DP4A GEMV for `B = 1` Decode / Draft
//   - BF16 GEMV/GEMM for global BF16 seam weights (`state_update`) & BF16 parity checkpoint
//   - 3-Householder rectangular `(H_v=96, H_k=8, d_k=64, d_v=32)` register-resident FP32 GDP
//   - Causal depthwise Conv1d (width=4, 11,264 ch) + SiLU + state update
//   - Inner-gated Group RMSNorm (`RMSNorm_{group=384}(o * SiLU(z)) * w`, Trap 2)
//   - NoPE Causal GQA (`n_head=24, n_kv=8, head_dim=128`, scale 1/sqrt(128), NO RoPE)
//   - RMSNorm + AdaLN, Squared-ReLU, Loop Seam Entry/Exit/StateUpdate, GPU Argmax
//
// Invariants enforced across ALL kernels:
//   - `STACK: 0`, `LOCAL: 0`, `0` spills, `0` `STL/LDL`, `userSmem <= 31,744 B` (`>= 2 CTAs/SM`).

#if !defined(__CUDACC_RTC__)
#include "include/leansonic_verified.cuh"
#include <stdint.h>
#else
// Zero-header NVRTC-compatible definitions (no <stdint.h> / <cuda_bf16.h> / <cuda_fp16.h>)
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
// 3. `B = 1` Vectorized `int4` DP4A SoA Q8_0 GEMV (`out[N]` or `out[N] += gate * y`)
//    8 warps / CTA (256 threads), 1 warp computes 1 output row (`8` rows / CTA).
// ============================================================================

extern "C" __global__ void dory2_q8_dp4a_gemv_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scale_f16,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const float* __restrict__ out_gate, // optional: if non-null, `out[n] += out_gate[n] * val`
    float* __restrict__ out,
    int N,
    int K,
    int accum_mode // 0 = overwrite, 1 = add (`out += val`), 2 = gated add (`out += out_gate * val`)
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
        } else {
            out[row] += out_gate[row] * sum;
        }
    }
}

// ============================================================================
// 3b. `B = 1..8` Unified Multi-Token Vectorized `int4` DP4A SoA Q8_0 GEMM
//     Reads `w_i8` ONCE per warp (`8` rows/CTA -> 384..16,384 CTAs = 100% SM saturation!)
//     and accumulates `b = 0..B-1` in registers with the IDENTICAL `lane`-strided `__dp4a` +
//     `shfl_xor` FP32 reduction order as `B = 1`, guaranteeing 100% `0-ULP` parity between
//     `Solo (B=1)` and `loop_draft Verify (B=gamma+1)` while saturating GDDR7 bandwidth!
// ============================================================================

template<int MAX_B>
__device__ __forceinline__ void dory2_q8_dp4a_small_b_impl(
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
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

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
                } else {
                    out[idx] += out_gate[row] * s;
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
    dory2_q8_dp4a_small_b_impl<8>(w_i8, w_scale_f16, x_i8, x_scale, out_gate, out, B, N, K, accum_mode);
}

// ============================================================================
// 4. `B >= 2` Blackwell `sm_120a` Full-Rate W8A8 INT8 Tensor Core GEMM
//    `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` over per-32-block scales!
//    Tile: `BM = 16`, `BN = 64` (8 warps × 8 cols/warp = 64 cols/CTA), `BK = 32`.
//    SMEM: `A[16][32] = 512 B` + `B[64][32] = 2,048 B` = `2,560 B` (`>= 4 CTAs/SM`!).
// ============================================================================

extern "C" __global__ void dory2_w8a8_tc_gemm_f32(
    const int8_t* __restrict__ w_i8,        // [N, K]
    const uint16_t* __restrict__ w_scale_f16, // [N, K/32]
    const int8_t* __restrict__ x_i8,        // [B, K]
    const float* __restrict__ x_scale,      // [B, K/32]
    const float* __restrict__ out_gate,     // [N] optional
    float* __restrict__ out,                // [B, N]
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

    // MMA m16n8k32 fragment mapping:
    // groupID = lane >> 2 (0..7), threadID_in_group = lane & 3 (0..3)
    // D0: (groupID, 2*t), D1: (groupID, 2*t+1), D2: (groupID+8, 2*t), D3: (groupID+8, 2*t+1)
    int gid = lane >> 2;
    int tidg = lane & 3;
    int r0 = m0 + gid;
    int r1 = m0 + gid + 8;
    int c0 = n0 + warp * 8 + tidg * 2;
    int c1 = c0 + 1;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (int blk = 0; blk < n_blks; ++blk) {
        int k0 = blk << 5;
        // Cooperative 256-thread load of sm_a (16x32 = 512 B = 128 x u32)
        if (tid < 128) {
            int ar = tid >> 3;       // 0..15
            int ac4 = (tid & 7) * 4; // 0..28
            int gr = m0 + ar;
            uint32_t v = 0u;
            if (gr < B) {
                v = *reinterpret_cast<const uint32_t*>(x_i8 + (size_t)gr * K + k0 + ac4);
            }
            *reinterpret_cast<uint32_t*>(&sm_a[ar][ac4]) = v;
        }
        // Cooperative 256-thread load of sm_b (64x32 = 2048 B = 256 x uint64_t = 8B/thread!)
        {
            int br = tid >> 2;       // 0..63
            int bc8 = (tid & 3) * 8; // 0..24
            int gn = n0 + br;
            uint64_t v = 0ull;
            if (gn < N) {
                v = *reinterpret_cast<const uint64_t*>(w_i8 + (size_t)gn * K + k0 + bc8);
            }
            *reinterpret_cast<uint64_t*>(&sm_b[br][bc8]) = v;
        }
        __syncthreads();

        // Pack A fragment (4 x uint32_t: a0=(gid, tidg*4), a1=(gid+8, tidg*4), a2=(gid, tidg*4+16), a3=(gid+8, tidg*4+16))
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][tidg * 4]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[gid + 8][tidg * 4]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[gid][tidg * 4 + 16]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[gid + 8][tidg * 4 + 16]);

        // Pack B fragment for this warp's 8 rows `warp*8 + gid`: b0=(warp*8+gid, tidg*4), b1=(warp*8+gid, tidg*4+16)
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
            if (accum_mode == 0) {
                out[idx] = val;
            } else if (accum_mode == 1) {
                out[idx] += val;
            } else {
                out[idx] += out_gate[c] * val;
            }
        }
    };
    write_elem(r0, c0, f0);
    write_elem(r0, c1, f1);
    write_elem(r1, c0, f2);
    write_elem(r1, c1, f3);
}

// ============================================================================
// 5. BF16 Linear (`state_update` & BF16 parity checkpoint): `[B, K] × [N, K]^T -> [B, N]`
// ============================================================================

extern "C" __global__ void dory2_bf16_linear_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias, // optional
    const float* __restrict__ x,
    const float* __restrict__ out_gate, // optional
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
    for (int k = lane; k < K; k += 32) {
        sum += dory2_bf16_to_f32(w_row[k]) * x_row[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        if (bias != nullptr) sum += bias[row];
        size_t idx = (size_t)b * N + row;
        if (accum_mode == 0) {
            out[idx] = sum;
        } else if (accum_mode == 1) {
            out[idx] += sum;
        } else {
            out[idx] += out_gate[row] * sum;
        }
    }
}

// ============================================================================
// 6. Elementwise / Norm / AdaLN / Adapter Gate / Seam Kernels (FP32)
// ============================================================================

extern "C" __global__ void dory2_rmsnorm_adaln_f32(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    const float* __restrict__ gamma_1p, // precomputed `1 + W_gamma*c + b_gamma` (or nullptr for Input block)
    const float* __restrict__ beta,     // precomputed `W_beta*c + b_beta` (or nullptr)
    float* __restrict__ out,
    int B,
    int D,
    float eps
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* xr = x + (size_t)b * D;
    float* orow = out + (size_t)b * D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        }
        if (lane == 0) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = sm[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float u = xr[i] * inv_rms * norm_w[i];
        if (gamma_1p != nullptr) {
            u = gamma_1p[i] * u + beta[i];
        }
        orow[i] = u;
    }
}

extern "C" __global__ void dory2_mul_vec_f32(
    float* __restrict__ x,
    const float* __restrict__ scale_vec,
    int B,
    int D
) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= D) return;
    x[(size_t)b * D + c] *= scale_vec[c];
}

extern "C" __global__ void dory2_relu2_f32(
    float* __restrict__ x,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = x[i];
    v = (v > 0.0f) ? (v * v) : 0.0f;
    x[i] = v;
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

// Seam Entry (`k >= 1`): `z = ent_gamma * RMSNorm(x_in, entry_norm_w) + ent_beta + ent_mix * h_in`
extern "C" __global__ void dory2_seam_entry_f32(
    const float* __restrict__ x_in,
    const float* __restrict__ h_in,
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
    const float* xr = x_in + (size_t)b * D;
    const float* hr = h_in + (size_t)b * D;
    float* zr = z_out + (size_t)b * D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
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
        if (lane == 0) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = sm[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float u = xr[i] * inv_rms * entry_norm_w[i];
        zr[i] = ent_gamma_1p[i] * u + ent_beta[i] + ent_mix[i] * hr[i];
    }
}

// State Update + Seam Exit:
//   eta = sigmoid(upd_logits) * softplus(state_alpha)
//   s_tilde = s + eta * (r - s)
//   s_next = s + exit_gate * (s_tilde - s)  ==  s + (exit_gate * eta) * (r - s)
extern "C" __global__ void dory2_state_update_exit_f32(
    float* __restrict__ state_s,
    const float* __restrict__ r_out,
    const float* __restrict__ upd_logits,
    const float* __restrict__ state_alpha_sp, // precomputed softplus(state_alpha)
    const float* __restrict__ exit_gate,      // precomputed (k==0 ? 1 : 0) + W_exit*c_k + b_exit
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
// 7. Depthwise Causal Conv1d (`width = 4`, `C = 11,264`) + SiLU + State Shift
//    Inputs: separate `v[B, 9216]`, `k[B, 1536]`, `q[B, 512]`, outputs overwrite them in-place!
//    `conv_state` shape: `[3, 11264]` (`[0]` oldest = t-3, `[2]` newest = t-1).
// ============================================================================

extern "C" __global__ void dory2_conv1d_silu_batch_f32(
    float* __restrict__ v_buf,      // [B, 9216]
    float* __restrict__ k_buf,      // [B, 1536]
    float* __restrict__ q_buf,      // [B, 512]
    const float* __restrict__ conv_w, // [11264, 4] (w[c*4 + tap])
    float* __restrict__ conv_state, // [3, 11264]
    float* __restrict__ hist_state, // optional [B, 3, 11264] for O(1) speculative rollback
    int B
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
        if (hist_state != nullptr) {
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
//    96 CTAs (1 CTA per value head `hv`), 64 threads/CTA (`tid = 0..63` owns row `k = tid`,
//    holding 32 FP32 state registers `s[0..31]` across the entire `B`-token batch!).
//    SMEM: `sm_red[2][32]` = `256 B`! `STACK: 0`, `STL/LDL: 0`!
// ============================================================================

extern "C" __global__ void dory2_gdp_rect_3h_f32(
    const float* __restrict__ q_buf,      // [B, 8, 64]
    const float* __restrict__ k_buf,      // [B, 3, 8, 64]
    const float* __restrict__ v_buf,      // [B, 3, 96, 32]
    const float* __restrict__ a_buf,      // [B, 96]
    const float* __restrict__ b_buf,      // [B, 3, 96]
    const float* __restrict__ ssm_a,      // [96] (GGUF: pre-negated `-exp(A_log) <= 0`)
    const float* __restrict__ ssm_dt_bias,// [96]
    float* __restrict__ state_s,          // [96, 64, 32] FP32
    float* __restrict__ hist_s,           // optional [B, 96, 64, 32] FP32 for O(1) verify rollback
    float* __restrict__ out_buf,          // [B, 96, 32] FP32
    int B
) {
    int hv = blockIdx.x; // 0..95
    int hk = hv / 12;    // 0..7 (GVA ratio 96/8 = 12)
    int k_idx = threadIdx.x; // 0..63
    int lane = k_idx & 31;
    int warp = k_idx >> 5;

    __shared__ float sm_red[2][32];
    __shared__ float sm_norm[2];

    float* s_ptr = state_s + ((size_t)hv * 64 + k_idx) * 32;
    float s[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        s[d] = s_ptr[d];
    }

    float a_neg_exp = ssm_a[hv];
    float dt_b = ssm_dt_bias[hv];
    constexpr float L2_EPS = 1e-6f;
    constexpr float Q_SCALE = 0.125f; // 1.0f / sqrt(64.0f)

    for (int t = 0; t < B; ++t) {
        // 1. Decay once at start of token: `g = ssm_a * softplus(a + dt_bias)`
        float g = a_neg_exp * dory2_softplus(a_buf[(size_t)t * 96 + hv] + dt_b);
        float decay = __expf(g);
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            s[d] *= decay;
        }

        // 2. Three sequential Householder delta-rule updates (`step = 0, 1, 2`)
        for (int step = 0; step < 3; ++step) {
            float kv = k_buf[(((size_t)t * 3 + step) * 8 + hk) * 64 + k_idx];
            float ks2 = kv * kv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
            }
            if (lane == 0) sm_norm[warp] = ks2;
            __syncthreads();
            float k_inv = rsqrtf(sm_norm[0] + sm_norm[1] + L2_EPS);
            kv *= k_inv;

            float beta = dory2_sigmoid(b_buf[((size_t)t * 3 + step) * 96 + hv]);
            const float* v_ptr = v_buf + (((size_t)t * 3 + step) * 96 + hv) * 32;

            // Compute `sk[d] = sum_{k=0..63} kv * s[d]` for d=0..31
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float p = kv * s[d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    p += __shfl_xor_sync(0xFFFFFFFFu, p, off);
                }
                if (lane == 0) sm_red[warp][d] = p;
            }
            __syncthreads();

            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float sk = sm_red[0][d] + sm_red[1][d];
                float err = beta * (v_ptr[d] - sk);
                s[d] += kv * err;
            }
            __syncthreads();
        }

        // 3. Read output `o = S^T (q_l2norm * 1/sqrt(64))`
        float qv = q_buf[((size_t)t * 8 + hk) * 64 + k_idx];
        float qs2 = qv * qv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qs2 += __shfl_xor_sync(0xFFFFFFFFu, qs2, off);
        }
        if (lane == 0) sm_norm[warp] = qs2;
        __syncthreads();
        qv *= rsqrtf(sm_norm[0] + sm_norm[1] + L2_EPS) * Q_SCALE;

        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            float p = qv * s[d];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                p += __shfl_xor_sync(0xFFFFFFFFu, p, off);
            }
            if (lane == 0) sm_red[warp][d] = p;
        }
        __syncthreads();

        if (k_idx < 32) {
            out_buf[((size_t)t * 96 + hv) * 32 + k_idx] = sm_red[0][k_idx] + sm_red[1][k_idx];
        }
        if (hist_s != nullptr) {
            float* hp = hist_s + (((size_t)t * 96 + hv) * 64 + k_idx) * 32;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                hp[d] = s[d];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        s_ptr[d] = s[d];
    }
}

// ============================================================================
// 9. Inner-Gated Group RMSNorm (Trap 2: `RMSNorm_{group=384, eps=1e-5}(o * SiLU(z)) * w`)
//    grid = (8, B, 1), block = 256 (1 CTA per 384-channel group per token)
// ============================================================================

extern "C" __global__ void dory2_gated_group_rms_norm_f32(
    float* __restrict__ o_buf,         // [B, 3072] in-place
    const float* __restrict__ z_gate,  // [B, 3072]
    const float* __restrict__ norm_w,  // [3072]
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

    for (int i = threadIdx.x; i < GROUP_SZ; i += blockDim.x) {
        orow[i] = orow[i] * inv_rms * wrow[i];
    }
}

// ============================================================================
// 10. NoPE Causal GQA (`n_head = 24, n_kv = 8, head_dim = 128`, scale `1/sqrt(128)`, NO RoPE)
//     1) Write K, V (`[B, 8, 128]` FP32 -> BF16 cache at `[start_pos..start_pos+B)`)
//     2) Online-softmax causal attention (`grid = (24, B, 1)`, `block = 128`)
// ============================================================================

extern "C" __global__ void dory2_kv_write_bf16(
    const float* __restrict__ k_in,  // [B, 1024]
    const float* __restrict__ v_in,  // [B, 1024]
    uint16_t* __restrict__ k_cache,  // [max_ctx, 1024]
    uint16_t* __restrict__ v_cache,  // [max_ctx, 1024]
    int start_pos,
    int B
) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || c >= 1024) return;
    size_t dst = (size_t)(start_pos + t) * 1024 + c;
    size_t src = (size_t)t * 1024 + c;
    k_cache[dst] = dory2_f32_to_bf16(k_in[src]);
    v_cache[dst] = dory2_f32_to_bf16(v_in[src]);
}

extern "C" __global__ void dory2_nope_gqa_attn_f32(
    const float* __restrict__ q_in,     // [B, 24, 128]
    const uint16_t* __restrict__ k_cache, // [max_ctx, 8, 128]
    const uint16_t* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ out,            // [B, 24, 128]
    int start_pos,
    int B
) {
    int h = blockIdx.x;     // 0..23
    int t = blockIdx.y;     // 0..B-1
    int d = threadIdx.x;    // 0..127
    if (h >= 24 || t >= B || d >= 128) return;

    int kvh = h / 3; // 24 / 8 = 3
    int seq_len = start_pos + t + 1;
    constexpr float SCALE = 0.08838834764831845f; // 1.0 / sqrt(128.0)

    float qv = q_in[((size_t)t * 24 + h) * 128 + d] * SCALE;

    __shared__ float sm_dot[4];
    int lane = d & 31;
    int warp = d >> 5;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int p = 0; p < seq_len; ++p) {
        size_t kv_off = ((size_t)p * 8 + kvh) * 128 + d;
        float kv = dory2_bf16_to_f32(k_cache[kv_off]);
        float vv = dory2_bf16_to_f32(v_cache[kv_off]);

        float prod = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        }
        if (lane == 0) sm_dot[warp] = prod;
        __syncthreads();
        float score = sm_dot[0] + sm_dot[1] + sm_dot[2] + sm_dot[3];

        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float w = __expf(score - m_new);
        l_i = l_i * alpha + w;
        acc = acc * alpha + w * vv;
        m_i = m_new;
        __syncthreads();
    }
    out[((size_t)t * 24 + h) * 128 + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
}

// ============================================================================
// 11. Batched GPU Argmax (`vocab = 131,072`, `grid = (128, B, 1)`, `block = 256`)
// ============================================================================

extern "C" __global__ void dory2_argmax_stage1_f32(
    const float* __restrict__ logits, // [B, vocab]
    float* __restrict__ out_vals,     // [B, 128]
    int32_t* __restrict__ out_ids,    // [B, 128]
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
