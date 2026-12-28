#pragma once
// LeanSonic Unified 4-bit/5-bit GS=64 BF16 Tensor Core (`m16n8k16`) Certified LM Head (`#1602`)
// =============================================================================================
// Clean-room model-agnostic `blocks/head` CUDA kernels across `sm_80..sm_121`:
//   - Coalesced `[ceil(V/8), K/64, 32]` 4-bit (`0..15`) & 5-bit (`0..31`) exact-integer-code
//     weight packing (`256 B` / `320 B` per `(tile8, group64)` = exact 4 / 5 bits/elem).
//   - Zero activation quantization (`||x_err|| = 0`, no `prep_act` pass): unquantized BF16
//     activations feed `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` directly.
//   - Single-term Higham outward-rounded Cauchy-Schwarz upper bound (`fma.rp.f32` / `add.rp.f32`)
//     with deep-subnormal (`< 2^-105`) and NaN/Inf fail-closed full-vocab exact fallback.
//   - Supports arbitrary `V >= 1` (including non-multiple-of-32 `V`), `K % 64 == 0`, `M in 1..=16`,
//     Greedy, Top-K (`1..=64`), and analytical `min_p`, with `<= 64` regs and `0` register spills.
//
// Attribution (Clean-Room Conceptual Inspiration, zero code copied):
//   `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks#361` (Apache-2.0) &
//   `ashhart/TensorFold#11924#issuecomment-8129208095`.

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
#include "leansonic_verified.cuh"
#include "warp_pdl.cuh"
#include "argmax_rank_key.cuh"

namespace leansonic::common::cert_head_bf16tc {

static constexpr uint32_t kGs = leansonic::verified::kCertHeadBf16TcGs1602;       // 64
static constexpr uint32_t kTileV = leansonic::verified::kCertHeadBf16TcTileV1602; // 8
static constexpr uint32_t kVecK = leansonic::verified::kCertHeadBf16TcVecK1602;   // 32
static constexpr uint32_t kMaxM = leansonic::verified::kCertHeadBf16TcMaxM1602;   // 16
static_assert(kGs == 64u && kTileV == 8u && kVecK == 32u && kMaxM == 16u, "Lean #1602 SSOT geometry");
static constexpr uint32_t kMaxSuspects = leansonic::verified::kCertHeadMaxSuspectRows; // 16384
static constexpr uint32_t kMaxSmemXVec4 = leansonic::verified::kCertHeadBf16TcMaxSmemXVec4_1615; // 16 KiB -> K <= 8,192 in SMEM

__device__ __forceinline__ float add_ru(float a, float b) { return leansonic::common::add_ru(a, b); }
__device__ __forceinline__ float mul_ru(float a, float b) { return leansonic::common::mul_ru(a, b); }
__device__ __forceinline__ float fma_ru(float a, float b, float c) { return leansonic::common::fma_ru(a, b, c); }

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

__device__ __forceinline__ float mul_rd(float a, float b) {
    float r;
    asm("mul.rm.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fma_rd(float a, float b, float c) {
    float r;
    asm("fma.rm.f32 %0, %1, %2, %3;\n" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float pos_inf() { return __uint_as_float(0x7F800000u); }
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return leansonic::common::bf16_to_f32(b);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // NaN
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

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
        uint32_t u = __float_as_uint(y);
        if (u >= 0x7F7FFFFFu) return pos_inf();
        y = __uint_as_float(u + 1u);
    }
    return (mul_rd(y, y) >= s_eff) ? y : pos_inf();
}

__device__ __forceinline__ float warp_min(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (o < v || !(v == v)) ? o : v;
    }
    return v;
}

__device__ __forceinline__ float warp_max_nan_prop(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (o > v || !(v == v)) ? o : v;
    }
    return v;
}

__device__ __forceinline__ float warp_sum_exact(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

// Exact integer code pair (c0, c1 in [0..31]) -> BF16x2 with ZERO conversion error.
// IEEE-754 BF16 `0x4300 | q` represents `128.0 + q` exactly (exponent 7, ULP = 1.0).
__device__ __forceinline__ uint32_t codes2_to_bf16x2(uint32_t c0, uint32_t c1) {
    const uint32_t biased = (0x4300u | c0) | ((0x4300u | c1) << 16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t out;
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(biased), "r"(0x43004300u));
    return out;
#else
    const float f0 = __uint_as_float((0x4300u | c0) << 16) - 128.0f;
    const float f1 = __uint_as_float((0x4300u | c1) << 16) - 128.0f;
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
#endif
}

// Exact BF16 dot product over row `v`, matching canonical uint4 FMA reduction order across K.
__device__ __forceinline__ float eval_bf16_exact_warp(
    const uint16_t* __restrict__ w_bf16,
    int32_t v,
    int32_t K,
    const uint4* __restrict__ sm_x_u4,
    const uint4* __restrict__ g_x_u4,
    int lane) {
    const int n_u4 = K >> 3; // 8 BF16 elements per uint4
    const uint4* w_row = reinterpret_cast<const uint4*>(
        w_bf16 + static_cast<size_t>(v) * static_cast<size_t>(K));
    const uint4* x_src = (n_u4 <= static_cast<int>(kMaxSmemXVec4)) ? sm_x_u4 : g_x_u4;
    float acc = 0.0f;
    for (int kv = lane; kv < n_u4; kv += 32) {
        const uint4 wv = w_row[kv];
        const uint4 xv = x_src[kv];
        acc = fmaf(__int_as_float(static_cast<int>(wv.x << 16)),         __int_as_float(static_cast<int>(xv.x << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.x & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.y << 16)),         __int_as_float(static_cast<int>(xv.y << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.y & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.z << 16)),         __int_as_float(static_cast<int>(xv.z << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.z & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.w << 16)),         __int_as_float(static_cast<int>(xv.w << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.w & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), acc);
    }
    return warp_sum_exact(acc);
}

} // namespace leansonic::common::cert_head_bf16tc

// ============================================================================
// 1. Load-Time Coalesced `[ceil(V/8), K/64, 32]` 4-bit / 5-bit GS=64 Packer +
//    Outward-Rounded Single-Term Cauchy-Schwarz Row Error Calibrator.
// Grid: `(ceil(V/8), 1, 1)`, Block: `256` (`8` warps = 1 warp per row in tile8).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) cert_head_bf16tc_pack_calibrate(
    const uint16_t* __restrict__ w_bf16,
    int32_t V,
    int32_t K,
    int32_t bits, // 4 or 5
    uint2* __restrict__ out_lo4,       // [v_tiles8, K/64, 32]
    uint16_t* __restrict__ out_hi1,    // [v_tiles8, K/64, 32] (non-null iff bits == 5)
    uint32_t* __restrict__ out_sz,     // [v_tiles8, K/64, 8] packed BF16x2 (s, z)
    float* __restrict__ out_row_err,   // [V] single-term outward-rounded CS+Higham coeff
    int32_t fault_mode) {              // 0=normal, 1=planted red control (err_norm = 0)
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint8_t sm_q[8][64]; // 512 B

    const int t8 = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..7 -> row r within tile8
    const int lane = tid & 31;    // 0..31 -> 2 cols per lane = 64 cols
    const int v = t8 * 8 + warp_id;
    const int n_grp = K >> 6;
    const float qmax_f = (bits == 5)
        ? static_cast<float>(leansonic::verified::kCertHeadBf16TcQ5Max1602)
        : static_cast<float>(leansonic::verified::kCertHeadBf16TcQ4Max1602);
    const int qmax_i = (bits == 5)
        ? static_cast<int>(leansonic::verified::kCertHeadBf16TcQ5Max1602)
        : static_cast<int>(leansonic::verified::kCertHeadBf16TcQ4Max1602);

    float err_sq = 0.0f;
    float w_sq = 0.0f;
    float wh_sq = 0.0f;
    bool bad_row = (v >= V);

    for (int g = 0; g < n_grp; ++g) {
        uint8_t q0 = 0u, q1 = 0u;
        uint32_t sz_packed = 0u;
        if (v < V) {
            const size_t base = static_cast<size_t>(v) * static_cast<size_t>(K)
                              + static_cast<size_t>(g) * 64u
                              + static_cast<size_t>(lane) * 2u;
            const float w0 = bf16_to_f32(w_bf16[base + 0u]);
            const float w1 = bf16_to_f32(w_bf16[base + 1u]);
            const bool fin_ok = (w0 == w0) && (w1 == w1)
                             && (fabsf(w0) < 3.4e38f) && (fabsf(w1) < 3.4e38f);
            const uint32_t all_fin = __all_sync(0xFFFFFFFFu, fin_ok);
            if (!all_fin) {
                bad_row = true;
            } else {
                const float lmin = (w0 < w1) ? w0 : w1;
                const float lmax = (w0 > w1) ? w0 : w1;
                const float wmin = warp_min(lmin);
                const float wmax = warp_max_nan_prop(lmax);
                const uint16_t z_bf = f32_to_bf16_rn(wmin);
                const float z_ex = bf16_to_f32(z_bf);
                const float span = wmax - z_ex;
                const float s_raw = (span > 0.0f) ? (span / qmax_f) : 0.0f;
                const uint16_t s_bf = f32_to_bf16_rn(s_raw);
                const float s_ex = bf16_to_f32(s_bf);
                sz_packed = static_cast<uint32_t>(s_bf) | (static_cast<uint32_t>(z_bf) << 16);

                const float inv_s = (s_ex > 0.0f) ? (1.0f / s_ex) : 0.0f;
                int qi0 = (s_ex > 0.0f) ? __float2int_rn((w0 - z_ex) * inv_s) : 0;
                int qi1 = (s_ex > 0.0f) ? __float2int_rn((w1 - z_ex) * inv_s) : 0;
                qi0 = (qi0 < 0) ? 0 : ((qi0 > qmax_i) ? qmax_i : qi0);
                qi1 = (qi1 < 0) ? 0 : ((qi1 > qmax_i) ? qmax_i : qi1);
                q0 = static_cast<uint8_t>(qi0);
                q1 = static_cast<uint8_t>(qi1);

                // Outward-rounded residual norm accumulation for both elements
                const float ws[2] = {w0, w1};
                const float qs[2] = {static_cast<float>(qi0), static_cast<float>(qi1)};
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float wh_lo = fma_rd(s_ex, qs[e], z_ex);
                    const float wh_hi = fma_ru(s_ex, qs[e], z_ex);
                    const float d_lo = sub_rd(ws[e], wh_hi);
                    const float d_hi = sub_ru(ws[e], wh_lo);
                    const float abs_d = fmaxf(fabsf(d_lo), fabsf(d_hi));
                    err_sq = fma_ru(abs_d, abs_d, err_sq);
                    const float aw = fabsf(ws[e]);
                    w_sq = fma_ru(aw, aw, w_sq);
                    const float awh = fmaxf(fabsf(wh_lo), fabsf(wh_hi));
                    wh_sq = fma_ru(awh, awh, wh_sq);
                }
            }
        }

        sm_q[warp_id][lane * 2 + 0] = q0;
        sm_q[warp_id][lane * 2 + 1] = q1;
        if (lane == 0) {
            out_sz[(static_cast<size_t>(t8) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 8u
                   + static_cast<size_t>(warp_id)] = sz_packed;
        }
        __syncthreads();

        // Warp 0 packs 32 coalesced lanes matching mma.m16n8k16 B-operand lane layout!
        if (warp_id == 0) {
            const int r = lane >> 2; // 0..7 vocab row within tile8
            const int t = lane & 3;  // 0..3 K-thread within quad
            uint32_t lo_x = 0u;
            uint32_t lo_y = 0u;
            uint32_t hi_bits = 0u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t c0 = sm_q[r][s * 16 + 2 * t + 0];
                const uint32_t c1 = sm_q[r][s * 16 + 2 * t + 1];
                const uint32_t c2 = sm_q[r][s * 16 + 2 * t + 8];
                const uint32_t c3 = sm_q[r][s * 16 + 2 * t + 9];
                const uint32_t nib4 = (c0 & 0xFu) | ((c1 & 0xFu) << 4)
                                    | ((c2 & 0xFu) << 8) | ((c3 & 0xFu) << 12);
                if (s == 0) lo_x |= nib4;
                else if (s == 1) lo_x |= (nib4 << 16);
                else if (s == 2) lo_y |= nib4;
                else lo_y |= (nib4 << 16);

                const uint32_t h4 = ((c0 >> 4) & 1u)
                                  | (((c1 >> 4) & 1u) << 1)
                                  | (((c2 >> 4) & 1u) << 2)
                                  | (((c3 >> 4) & 1u) << 3);
                hi_bits |= (h4 << (s * 4));
            }
            const size_t dst = (static_cast<size_t>(t8) * static_cast<size_t>(n_grp)
                               + static_cast<size_t>(g)) * 32u + static_cast<size_t>(lane);
            out_lo4[dst] = make_uint2(lo_x, lo_y);
            if (bits == 5 && out_hi1 != nullptr) {
                out_hi1[dst] = static_cast<uint16_t>(hi_bits);
            }
        }
        __syncthreads();
    }

    if (v < V) {
        const float e_tot = leansonic::common::warp_sum_ru(err_sq);
        const float w_tot = leansonic::common::warp_sum_ru(w_sq);
        const float wh_tot = leansonic::common::warp_sum_ru(wh_sq);
        if (lane == 0) {
            if (bad_row) {
                out_row_err[v] = pos_inf();
            } else if (fault_mode == 1) {
                // Planted Red Control #1: zero err_norm -> must fail 0-ULP!
                out_row_err[v] = 0.0f;
            } else {
                const float err_norm = sqrt_up_certified(e_tot);
                const float w_norm = sqrt_up_certified(w_tot);
                const float wh_norm = sqrt_up_certified(wh_tot);
                // Higham gamma_{K+8} outward-rounded with conservative 2x factor for exact + TC proxy
                const float nu = mul_ru(static_cast<float>(K + 16), 5.9604645e-8f); // u = 2^-24
                const float gamma = mul_ru(2.0f, mul_ru(nu, 1.0f / (1.0f - nu)));
                const float round_coeff = mul_ru(gamma, add_ru(w_norm, wh_norm));
                out_row_err[v] = add_ru(err_norm, round_coeff);
            }
        }
    }
}

// ============================================================================
// 2. Zero-`prep_act` Activation Norm & Per-Group-64 Sum + Workspace Reset.
//    Deep subnormals (`0 < ||x||_2 < 2^-105`) and NaN/Inf fail-closed to `+Inf`.
// Grid: `(M, 1, 1)`, Block: `256`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) cert_head_bf16tc_act_stats(
    const uint16_t* __restrict__ x_bf16,
    int32_t M,
    int32_t K,
    float* __restrict__ out_x_norm,         // [M]
    float* __restrict__ out_x_gsum,         // [M, K/64]
    uint64_t* __restrict__ proxy_best_u64,  // [M]
    int32_t* __restrict__ suspect_count,    // [M]
    int32_t* __restrict__ retired_ctas) {   // [M]
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ float sm_sq[8];
    __shared__ int sm_bad;
    __shared__ int sm_nz;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 6;

    if (tid == 0) {
        proxy_best_u64[m] = 0ULL;
        suspect_count[m] = 0;
        retired_ctas[m] = 0;
        sm_bad = 0;
        sm_nz = 0;
    }
    __syncthreads();

    const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K);
    float sq_ru = 0.0f;
    int local_bad = 0;
    int local_nz = 0;

    for (int g = warp_id; g < n_grp; g += 8) {
        const float x0 = bf16_to_f32(x_row[g * 64 + lane * 2 + 0]);
        const float x1 = bf16_to_f32(x_row[g * 64 + lane * 2 + 1]);
        if (!(x0 == x0) || !(x1 == x1) || !(fabsf(x0) < 3.4e38f) || !(fabsf(x1) < 3.4e38f)) {
            local_bad = 1;
        }
        if (x0 != 0.0f || x1 != 0.0f) {
            local_nz = 1;
        }
        sq_ru = fma_ru(fabsf(x0), fabsf(x0), sq_ru);
        sq_ru = fma_ru(fabsf(x1), fabsf(x1), sq_ru);
        const float gsum = warp_sum_exact(__fadd_rn(x0, x1));
        if (lane == 0) {
            out_x_gsum[static_cast<size_t>(m) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)] = gsum;
        }
    }

    const float w_sq = leansonic::common::warp_sum_ru(sq_ru);
    if (lane == 0) sm_sq[warp_id] = w_sq;
    if (__any_sync(0xFFFFFFFFu, local_bad != 0) && lane == 0) atomicOr(&sm_bad, 1);
    if (__any_sync(0xFFFFFFFFu, local_nz != 0) && lane == 0) atomicOr(&sm_nz, 1);
    __syncthreads();

    if (warp_id == 0) {
        float tot_sq = (lane < 8) ? sm_sq[lane] : 0.0f;
        tot_sq = leansonic::common::warp_sum_ru(tot_sq);
        if (lane == 0) {
            if (sm_bad != 0) {
                out_x_norm[m] = pos_inf();
            } else if (sm_nz == 0) {
                out_x_norm[m] = 0.0f;
            } else {
                const float xn = sqrt_up_certified(tot_sq);
                // Deep-subnormal fail-closed threshold `2^-105 ~= 2.4651903e-32f`
                out_x_norm[m] = (xn < 2.4651903e-32f) ? pos_inf() : xn;
            }
        }
    }
}

// ============================================================================
// 3. Multi-Row BF16 Tensor Core `m16n8k16` Coalesced Proxy Scan (4-bit / 5-bit GS=64).
// Grid: `(ceil(ceil(V/8) / 8), 1, 1)`, Block: `256` (`8` warps = `64` vocab rows/CTA).
// SMEM: `5,248 B` (`<= 64 KiB` carveout). Target regs `<= 64`, `0` register spills.
// ============================================================================
template <int BITS>
__device__ __forceinline__ void cert_head_bf16tc_proxy_scan_body(
    const uint2* __restrict__ proxy_lo4,
    const uint16_t* __restrict__ proxy_hi1,
    const uint32_t* __restrict__ proxy_sz,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_gsum,
    float* __restrict__ out_hat_d,
    uint64_t* __restrict__ proxy_best_u64,
    int32_t V,
    int32_t K,
    int32_t M) {
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint32_t sm_x[2][16][32]; // 4,096 B: [stage][tok][32 bf16x2 pairs = 64 cols]
    __shared__ float sm_gsum[2][16];     //   128 B
    __shared__ uint64_t sm_best[16][8];  // 1,024 B -> Total 5,248 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2; // 0..7 (A rows g_row and g_row + 8)
    const int t = lane & 3;      // 0..3 (B cols 2*t and 2*t + 1)
    const int t8 = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int v_tiles8 = (V + 7) >> 3;
    const int n_grp = K >> 6;

    for (int idx = tid; idx < 16 * 8; idx += 256) {
        sm_best[idx >> 3][idx & 7] = 0ULL;
    }

    auto load_x_group = [&](int st, int g) {
        // 16 tokens * 8 uint4 (64 BF16) = 128 uint4 loads across 256 threads
        if (tid < 128) {
            const int tok = tid >> 3;
            const int q4 = tid & 7;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(K)
                    + static_cast<size_t>(g) * 64u);
                val = src[q4];
            }
            *reinterpret_cast<uint4*>(&sm_x[st][tok][q4 * 4]) = val;
        } else if (tid < 128 + 16) {
            const int tok = tid - 128;
            sm_gsum[st][tok] = (tok < M)
                ? x_gsum[static_cast<size_t>(tok) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)]
                : 0.0f;
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (n_grp > 0) {
        load_x_group(0, 0);
        __syncthreads();
    }

    const size_t tile_base = static_cast<size_t>(t8) * static_cast<size_t>(n_grp);
    for (int g = 0; g < n_grp; ++g) {
        const int st = g & 1;
        if (g + 1 < n_grp) {
            load_x_group(st ^ 1, g + 1);
        }

        if (t8 < v_tiles8) {
            const size_t g_idx = tile_base + static_cast<size_t>(g);
            const uint2 lo4 = proxy_lo4[g_idx * 32u + static_cast<size_t>(lane)];
            const uint32_t hi1 = (BITS == 5)
                ? static_cast<uint32_t>(proxy_hi1[g_idx * 32u + static_cast<size_t>(lane)])
                : 0u;
            const uint32_t sz_lane = (lane < 8)
                ? proxy_sz[g_idx * 8u + static_cast<size_t>(lane)]
                : 0u;
            const uint32_t sz0 = __shfl_sync(0xFFFFFFFFu, sz_lane, 2 * t);
            const uint32_t sz1 = __shfl_sync(0xFFFFFFFFu, sz_lane, 2 * t + 1);
            const float s0 = __int_as_float(static_cast<int>(sz0 << 16));
            const float z0 = __int_as_float(static_cast<int>(sz0 & 0xFFFF0000u));
            const float s1 = __int_as_float(static_cast<int>(sz1 << 16));
            const float z1 = __int_as_float(static_cast<int>(sz1 & 0xFFFF0000u));

            float gdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int k_pair = s * 8 + t; // BF16x2 pair index in [0..31]
                const uint32_t a0 = sm_x[st][g_row][k_pair];
                const uint32_t a1 = sm_x[st][g_row + 8][k_pair];
                const uint32_t a2 = sm_x[st][g_row][k_pair + 4];
                const uint32_t a3 = sm_x[st][g_row + 8][k_pair + 4];

                const uint32_t w16 = (s == 0) ? (lo4.x & 0xFFFFu)
                                   : (s == 1) ? (lo4.x >> 16)
                                   : (s == 2) ? (lo4.y & 0xFFFFu)
                                              : (lo4.y >> 16);
                uint32_t c0 = w16 & 0xFu;
                uint32_t c1 = (w16 >> 4) & 0xFu;
                uint32_t c2 = (w16 >> 8) & 0xFu;
                uint32_t c3 = (w16 >> 12) & 0xFu;
                if constexpr (BITS == 5) {
                    const uint32_t h4 = (hi1 >> (s * 4)) & 0xFu;
                    c0 |= (h4 & 1u) << 4;
                    c1 |= ((h4 >> 1) & 1u) << 4;
                    c2 |= ((h4 >> 2) & 1u) << 4;
                    c3 |= ((h4 >> 3) & 1u) << 4;
                }
                const uint32_t b0 = codes2_to_bf16x2(c0, c1);
                const uint32_t b1 = codes2_to_bf16x2(c2, c3);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(gdot[0]), "+f"(gdot[1]), "+f"(gdot[2]), "+f"(gdot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const float gs0 = sm_gsum[st][g_row];
            const float gs1 = sm_gsum[st][g_row + 8];
            acc[0] = fmaf(s0, gdot[0], fmaf(z0, gs0, acc[0]));
            acc[1] = fmaf(s1, gdot[1], fmaf(z1, gs0, acc[1]));
            acc[2] = fmaf(s0, gdot[2], fmaf(z0, gs1, acc[2]));
            acc[3] = fmaf(s1, gdot[3], fmaf(z1, gs1, acc[3]));
        }
        __syncthreads();
    }

    if (t8 < v_tiles8) {
        const int v0 = t8 * 8 + 2 * t;
        const int v1 = v0 + 1;
        // Token m0 = g_row (0..7) — warp-uniform shfl_xor_u64 across all 32 lanes!
        uint64_t key0 = 0ULL;
        if (g_row < M) {
            float* dst0 = out_hat_d + static_cast<size_t>(g_row) * static_cast<size_t>(V);
            if (v0 < V) {
                dst0[v0] = acc[0];
                key0 = leansonic::common::pack_lex_key(acc[0], v0);
            }
            if (v1 < V) {
                dst0[v1] = acc[1];
                const uint64_t k1 = leansonic::common::pack_lex_key(acc[1], v1);
                if (k1 > key0) key0 = k1;
            }
        }
        // Reduce across t = 0..3 (lanes with same g_row differ by xor 1 and 2)
        {
            uint64_t o1 = leansonic::common::shfl_xor_u64(key0, 1);
            if (o1 > key0) key0 = o1;
            uint64_t o2 = leansonic::common::shfl_xor_u64(key0, 2);
            if (o2 > key0) key0 = o2;
        }
        if (t == 0 && g_row < M) sm_best[g_row][warp_id] = key0;

        // Token m1 = g_row + 8 (8..15) — warp-uniform shfl_xor_u64 across all 32 lanes!
        uint64_t key1 = 0ULL;
        if (g_row + 8 < M) {
            float* dst1 = out_hat_d + static_cast<size_t>(g_row + 8) * static_cast<size_t>(V);
            if (v0 < V) {
                dst1[v0] = acc[2];
                key1 = leansonic::common::pack_lex_key(acc[2], v0);
            }
            if (v1 < V) {
                dst1[v1] = acc[3];
                const uint64_t k1 = leansonic::common::pack_lex_key(acc[3], v1);
                if (k1 > key1) key1 = k1;
            }
        }
        {
            uint64_t o1 = leansonic::common::shfl_xor_u64(key1, 1);
            if (o1 > key1) key1 = o1;
            uint64_t o2 = leansonic::common::shfl_xor_u64(key1, 2);
            if (o2 > key1) key1 = o2;
        }
        if (t == 0 && g_row + 8 < M) sm_best[g_row + 8][warp_id] = key1;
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

extern "C" __global__ void __launch_bounds__(256, 4) cert_head_bf16tc_proxy_scan_q4(
    const uint2* __restrict__ proxy_lo4,
    const uint32_t* __restrict__ proxy_sz,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_gsum,
    float* __restrict__ out_hat_d,
    uint64_t* __restrict__ proxy_best_u64,
    int32_t V,
    int32_t K,
    int32_t M) {
    cert_head_bf16tc_proxy_scan_body<4>(
        proxy_lo4, nullptr, proxy_sz, x_bf16, x_gsum, out_hat_d, proxy_best_u64, V, K, M);
}

extern "C" __global__ void __launch_bounds__(256, 4) cert_head_bf16tc_proxy_scan_q5(
    const uint2* __restrict__ proxy_lo4,
    const uint16_t* __restrict__ proxy_hi1,
    const uint32_t* __restrict__ proxy_sz,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_gsum,
    float* __restrict__ out_hat_d,
    uint64_t* __restrict__ proxy_best_u64,
    int32_t V,
    int32_t K,
    int32_t M) {
    cert_head_bf16tc_proxy_scan_body<5>(
        proxy_lo4, proxy_hi1, proxy_sz, x_bf16, x_gsum, out_hat_d, proxy_best_u64, V, K, M);
}

// ============================================================================
// 4. Exact Seed Cutoff (`mode_flag = 0` Greedy, `mode_flag = 2` Analytical `min_p`).
// Grid: `(1, M, 1)`, Block: `256`. SMEM: `16,456 B`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) cert_head_bf16tc_seed_cutoff(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint64_t* __restrict__ proxy_best_u64,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    uint64_t* __restrict__ out_final_best_u64,
    int32_t V,
    int32_t K,
    int32_t mode_flag,
    float min_p_gap_ru) {
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint4 sm_x_u4[kMaxSmemXVec4]; // 16 KiB
    __shared__ uint64_t sm_keys[9];

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = K >> 3;
    const uint4* g_x_u4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K));
    if (n_u4 <= static_cast<int>(kMaxSmemXVec4)) {
        for (int i = tid; i < n_u4; i += 256) sm_x_u4[i] = g_x_u4[i];
    }
    __syncthreads();

    const int32_t hat_v_raw = leansonic::common::unpack_lex_id(proxy_best_u64[m]);
    const int32_t hat_v = (hat_v_raw < 0) ? 0 : ((hat_v_raw >= V) ? (V - 1) : hat_v_raw);
    int32_t seed_base = hat_v & ~7;
    if (seed_base + 8 > V) seed_base = (V > 8) ? (V - 8) : 0;

    if (warp_id == 0) {
        const float s0 = eval_bf16_exact_warp(w_bf16, 0, K, sm_x_u4, g_x_u4, lane);
        if (lane == 0) {
            sm_keys[0] = (s0 == s0)
                ? leansonic::common::pack_lex_key(s0, 0)
                : leansonic::common::pack_lex_key(-1.0e30f, 0);
        }
    }
    const int32_t cand_v = seed_base + warp_id;
    if (cand_v < V) {
        const float sc = eval_bf16_exact_warp(w_bf16, cand_v, K, sm_x_u4, g_x_u4, lane);
        if (lane == 0) sm_keys[1 + warp_id] = leansonic::common::pack_lex_key(sc, cand_v);
    } else if (lane == 0) {
        sm_keys[1 + warp_id] = 0ULL;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = sm_keys[0];
        #pragma unroll
        for (int i = 1; i < 9; ++i) {
            if (sm_keys[i] > best_key) best_key = sm_keys[i];
        }
        out_seed_base[m] = seed_base;
        out_final_best_u64[m] = best_key;
        const float s_star = leansonic::common::ord_u32_to_float(static_cast<uint32_t>(best_key >> 32));
        if (!(s_star == s_star) || s_star <= -1.0e29f) {
            out_tau[m] = neg_inf();
        } else if (mode_flag == 2) {
            out_tau[m] = sub_rd(s_star, min_p_gap_ru);
        } else {
            out_tau[m] = s_star;
        }
    }
}

// ============================================================================
// 4b. Top-K Seed Cutoff (`1 <= K <= 64`).
// Grid: `(1, M, 1)`, Block: `256`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) cert_head_bf16tc_topk_seed_cutoff(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ hat_d_buf,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    int32_t V,
    int32_t K,
    int32_t top_k) {
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint4 sm_x_u4[kMaxSmemXVec4]; // 16 KiB
    __shared__ uint64_t sm_cand[256];        //  2 KiB
    __shared__ int32_t sm_seeds[64];         //  256 B
    __shared__ float sm_scores[64];          //  256 B

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_clamped = (top_k < 1) ? 1 : ((top_k > 64) ? 64 : ((top_k > V) ? V : top_k));
    const int n_u4 = K >> 3;
    const uint4* g_x_u4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K));
    if (n_u4 <= static_cast<int>(kMaxSmemXVec4)) {
        for (int i = tid; i < n_u4; i += 256) sm_x_u4[i] = g_x_u4[i];
    }

    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * static_cast<size_t>(V);
    uint64_t local_best = 0ULL;
    for (int v = tid; v < V; v += 256) {
        const uint64_t key = leansonic::common::pack_lex_key(hat_row[v], v);
        if (key > local_best) local_best = key;
    }
    sm_cand[tid] = local_best;
    __syncthreads();

    if (tid == 0) {
        const int n_pool = (V < 256) ? V : 256;
        for (int s = 0; s < k_clamped; ++s) {
            int best_idx = s;
            uint64_t best_key = sm_cand[s];
            for (int j = s + 1; j < n_pool; ++j) {
                if (sm_cand[j] > best_key) {
                    best_key = sm_cand[j];
                    best_idx = j;
                }
            }
            const uint64_t tmp = sm_cand[s];
            sm_cand[s] = sm_cand[best_idx];
            sm_cand[best_idx] = tmp;
            sm_seeds[s] = leansonic::common::unpack_lex_id(best_key);
        }
    }
    __syncthreads();

    for (int s = warp_id; s < k_clamped; s += 8) {
        const int32_t v = sm_seeds[s];
        const float sc = eval_bf16_exact_warp(w_bf16, v, K, sm_x_u4, g_x_u4, lane);
        if (lane == 0) sm_scores[s] = sc;
    }
    __syncthreads();

    if (tid == 0) {
        float min_sc = pos_inf();
        for (int s = 0; s < k_clamped; ++s) {
            const float sc = sm_scores[s];
            if (!(sc == sc)) {
                min_sc = neg_inf();
                break;
            }
            if (sc < min_sc) min_sc = sc;
        }
        out_seed_base[m] = -16;
        out_tau[m] = (min_sc <= -1.0e29f || !(min_sc < 3.4e38f)) ? neg_inf() : min_sc;
    }
}

// ============================================================================
// 5. Single-Term Higham Outward-Rounded Cauchy-Schwarz Prune Ballot (`0 B` SMEM).
// Grid: `(ceil(V / 1024), M, 1)`, Block: `256`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 6) cert_head_bf16tc_prune_ballot(
    const float* __restrict__ hat_d_buf,
    const float* __restrict__ row_err_bound,
    const float* __restrict__ x_norm_buf,
    const float* __restrict__ tau_buf,
    const int32_t* __restrict__ seed_base,
    int32_t* __restrict__ suspect_rows,
    int32_t* __restrict__ suspect_count,
    int32_t V,
    int32_t K,
    int32_t keep_seeds) {
    using namespace leansonic::common::cert_head_bf16tc;

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float x_norm = x_norm_buf[m];
    const float tau = tau_buf[m];
    const int32_t sb = seed_base[m];
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * static_cast<size_t>(V);
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * static_cast<size_t>(kMaxSuspects);
    // Conservative outward-rounded subnormal drift margin >= 4 * K * 2^-149
    const float eps_sub = mul_ru(static_cast<float>(K), 1.0e-7f);
    const int base_v = static_cast<int>(blockIdx.x) * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < V && (keep_seeds != 0 || (v != 0 && !(v >= sb && v < sb + 8)))) {
            if (!(x_norm < 3.4e38f) || !(tau > -3.4e38f)) {
                keep = true; // fail-closed on Inf/NaN/deep-subnormal
            } else {
                const float hat_d = hat_row[v];
                const float err = fma_ru(row_err_bound[v], x_norm, eps_sub);
                const float U = add_ru(hat_d, err);
                keep = !(U < tau);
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
                if (slot < static_cast<int>(kMaxSuspects)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

// ============================================================================
// 6. Exact BF16 Suspect Verify (Greedy + Graph-Safe Overflow Fallback).
// Grid: `(32, M, 1)`, Block: `256`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) cert_head_bf16tc_exact_verify_greedy(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ suspect_rows,
    const int32_t* __restrict__ suspect_count,
    const uint64_t* __restrict__ proxy_best_u64,
    uint64_t* __restrict__ final_best_u64,
    int32_t* __restrict__ retired_ctas,
    uint32_t* __restrict__ out_tokens,
    int32_t V,
    int32_t K,
    int32_t fault_mode) { // 0=normal, 2=planted red control (skip exact rescore!)
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint4 sm_x_u4[kMaxSmemXVec4]; // 16 KiB
    __shared__ uint64_t sm_warp_best[8];

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 2) {
        // Planted Red Control #2: skip exact rescore and emit raw proxy argmax!
        if (blockIdx.x == 0 && tid == 0) {
            out_tokens[m] = static_cast<uint32_t>(leansonic::common::unpack_lex_id(proxy_best_u64[m]));
        }
        return;
    }

    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int32_t cnt = suspect_count[m];
    uint64_t warp_best = 0ULL;

    if (cnt > 0) {
        const int n_u4 = K >> 3;
        const uint4* g_x_u4 = reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K));
        if (n_u4 <= static_cast<int>(kMaxSmemXVec4)) {
            for (int i = tid; i < n_u4; i += 256) sm_x_u4[i] = g_x_u4[i];
        }
        __syncthreads();

        if (cnt <= static_cast<int>(kMaxSuspects)) {
            const int32_t* sus = suspect_rows + static_cast<size_t>(m) * static_cast<size_t>(kMaxSuspects);
            for (int idx = global_warp; idx < cnt; idx += total_warps) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < V) {
                    const float sc = eval_bf16_exact_warp(w_bf16, v, K, sm_x_u4, g_x_u4, lane);
                    const uint64_t key = leansonic::common::pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        } else {
            for (int32_t v = global_warp; v < V; v += total_warps) {
                const float sc = eval_bf16_exact_warp(w_bf16, v, K, sm_x_u4, g_x_u4, lane);
                const uint64_t key = leansonic::common::pack_lex_key(sc, v);
                if (key > warp_best) warp_best = key;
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
            out_tokens[m] = static_cast<uint32_t>(leansonic::common::unpack_lex_id(win_key));
        }
    }
}

// ============================================================================
// 6b. Exact BF16 Shortlist Score Materialization (Top-K & Analytical `min_p`).
// Grid: `(32, M, 1)`, Block: `256`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) cert_head_bf16tc_exact_verify_shortlist(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ suspect_rows,
    const int32_t* __restrict__ suspect_count,
    const float* __restrict__ hat_d_buf,
    float* __restrict__ out_scores,
    int32_t V,
    int32_t K,
    int32_t fault_mode) { // 0=normal, 2=planted red control (copy proxy scores instead of exact!)
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint4 sm_x_u4[kMaxSmemXVec4];

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;

    const int32_t cnt = suspect_count[m];
    if (cnt <= 0 || cnt > static_cast<int>(kMaxSuspects)) return;

    const int n_u4 = K >> 3;
    const uint4* g_x_u4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K));
    if (fault_mode != 2 && n_u4 <= static_cast<int>(kMaxSmemXVec4)) {
        for (int i = tid; i < n_u4; i += 256) sm_x_u4[i] = g_x_u4[i];
    }
    __syncthreads();

    const int32_t* sus = suspect_rows + static_cast<size_t>(m) * static_cast<size_t>(kMaxSuspects);
    float* dst_sc = out_scores + static_cast<size_t>(m) * static_cast<size_t>(kMaxSuspects);
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * static_cast<size_t>(V);
    for (int idx = global_warp; idx < cnt; idx += total_warps) {
        const int32_t v = sus[idx];
        float sc = neg_inf();
        if (v >= 0 && v < V) {
            sc = (fault_mode == 2)
                ? hat_row[v]
                : eval_bf16_exact_warp(w_bf16, v, K, sm_x_u4, g_x_u4, lane);
        }
        if (lane == 0) dst_sc[idx] = sc;
    }
}

// ============================================================================
// 7. Full-Vocab Exact BF16 Reference LM Head (Golden Oracle & ABBA Baseline).
// Grid: `(ceil(V / 8), M, 1)`, Block: `256` (`8` warps = `8` vocab rows/CTA).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) cert_head_bf16tc_full_exact_ref(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out_logits, // [M, V]
    int32_t V,
    int32_t K) {
    using namespace leansonic::common::cert_head_bf16tc;
    __shared__ uint4 sm_x_u4[kMaxSmemXVec4];

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int v = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int n_u4 = K >> 3;
    const uint4* g_x_u4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K));
    if (n_u4 <= static_cast<int>(kMaxSmemXVec4)) {
        for (int i = tid; i < n_u4; i += 256) sm_x_u4[i] = g_x_u4[i];
    }
    __syncthreads();

    if (v < V) {
        const float sc = eval_bf16_exact_warp(w_bf16, v, K, sm_x_u4, g_x_u4, lane);
        if (lane == 0) {
            out_logits[static_cast<size_t>(m) * static_cast<size_t>(V) + static_cast<size_t>(v)] = sc;
        }
    }
}
