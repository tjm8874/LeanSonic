// LeanSonic — `Qwen4-35B-A3B` Native DFlash 2 Block-Diffusion Drafter Kernels (`sm_120`, #495)
// ============================================================================================
// Separate translation unit from `qwen4_sm120.cu`: compiled on demand only when a DFlash 2
// checkpoint (`RadixArk/Qwen4-35B-A3B-Dflash2` or `--drafter <path>`) is loaded, leaving the
// target model's cubin/PTX code generation 100% untouched.
//
// Exact `Qwen4-35B-A3B-Dflash2` dimensions (`395.16M` params):
//   - `kD = 2048`, `kDf2Block = 8` (`anchor + 7` `<|MASK|>` = `248077` tokens)
//   - `kDf2Layers = 5`, `kDf2Taps = 5` (`target_layer_ids = [19, 23, 27, 31, 35]` -> `fc [2048, 10240]`)
//   - `kDf2Q = 2048` (`16 x 128`), `kDf2Kv = 256` (`2 x 128`, GQA `8:1`), `rope_theta = 10,000,000`
//   - `kDf2Ff = 6144`, `kDf2Groups = 128` (`2048 / 16`), `kDf2Dyn = 512` (`4 x 128`)
//   - `kDf2Rank = 256`, `kDf2Top = 16`, `kDf2Vocab = 248320`, `final_logit_softcapping = null` (`cap <= 0`)
//   - `use_gemma_norm = false` (standard RMSNorm `w`, NOT `1 + w`), `has_embed_tokens = false` (raw target embed)
//
// Obeys Gate 2 static SASS rules (`ci/audit_sass.py`): `STACK: 0`, `0` spills, `0` `CALL.REL.NOINC`,
// `0` scalar 8-bit `LDG.E.U8`, and `<= 31 KiB` SMEM (`<= 100 KiB` SM120 limit).
//
// Clean-room attribution (#495):
//   - `RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion drafter architecture & weights
//   - Architectural inspiration from `jesdga95/basalt#1303` (MIT) and `ggml-org/llama.cpp#33695` (MIT)
//   - Zero external code copied. See `CREDITS.md`.

#ifndef __CUDACC_RTC__
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#include "include/leansonic_verified.cuh"

namespace leansonic::qwen4_df2 {

static constexpr int kD = leansonic::verified::kQ4Df2D1501;
static constexpr int kDf2Q = leansonic::verified::kQ4Df2Q1501;          // 16 Q heads x 128
static constexpr int kDf2Kv = leansonic::verified::kQ4Df2Kv1501;          // 2 KV heads x 128 (GQA 8:1!)
static constexpr int kDf2Groups = leansonic::verified::kQ4Df2Groups1501;  // 128
static constexpr int kDf2Dyn = leansonic::verified::kQ4Df2Dyn1501; // 512
static constexpr int kDf2Rank = leansonic::verified::kQ4Df2Rank1501;
static constexpr int kDf2Top = leansonic::verified::kQ4Df2Top1501;
static constexpr int kDf2Taps = leansonic::verified::kQ4Df2Taps1501;          // [19, 23, 27, 31, 35] -> 5 * 2048 = 10240
static constexpr int kDf2Chunks = leansonic::verified::kQ4Df2Chunks1501;       // 248320 / 32 = 7760 <= 31 * 256 = 7936 (enables 1-warp zero-sync merge!)
static constexpr int kDf2Vocab = leansonic::verified::kQ4Df2Vocab1501;

__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sigmoid(float x) {
    return ptx_rcp(1.0f + ptx_exp(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float y;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(y) : "h"(h));
    return y;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ void ptx_sincos_rope(int pos, float inv_freq, float* s_out, float* c_out) {
    const float pf = static_cast<float>(pos);
    const float prod_hi = pf * inv_freq;
    const float prod_lo = fmaf(pf, inv_freq, -prod_hi);
    const float turns = floorf(prod_hi * 0.15915494309189535f + 0.5f);
    float r = fmaf(-turns, 6.2831854820251465f, prod_hi);
    r = fmaf(-turns, -1.7484555314695172e-7f, r);
    r += prod_lo;
    float sv, cv;
    asm("sin.approx.ftz.f32 %0, %1;\n" : "=f"(sv) : "f"(r));
    asm("cos.approx.ftz.f32 %0, %1;\n" : "=f"(cv) : "f"(r));
    *s_out = sv;
    *c_out = cv;
}

__device__ __forceinline__ void ptx_sincos_reduced(float angle, float* s_out, float* c_out) {
    float turns = floorf(angle * 0.15915494309189535f + 0.5f);
    float r = fmaf(-turns, 6.2831854820251465f, angle);
    r = fmaf(-turns, -1.7484555314695172e-7f, r);
    float sv, cv;
    asm("sin.approx.ftz.f32 %0, %1;\n" : "=f"(sv) : "f"(r));
    asm("cos.approx.ftz.f32 %0, %1;\n" : "=f"(cv) : "f"(r));
    *s_out = sv;
    *c_out = cv;
}

__device__ __forceinline__ float head_norm_neox_rope128(
    float x,
    const uint32_t* __restrict__ w_bf16_pairs, // [64] (`128` BF16)
    const float* __restrict__ inv_freq64,      // [64] (`theta = 1e7`)
    int pos,
    float* smem_hd) {                          // [128]
    const int d = threadIdx.x;                 // 0..127 (`4` warps)
    const int warp_id = d >> 5;
    const int lane = d & 31;

    float sq = warp_sum(x * x);
    if (lane == 0) smem_hd[warp_id] = sq;
    __syncthreads();
    float bsum = smem_hd[0] + smem_hd[1] + smem_hd[2] + smem_hd[3];
    float inv_rms = ptx_rsqrt(bsum * (1.0f / 128.0f) + 1e-6f);
    __syncthreads();

    uint32_t wp = w_bf16_pairs[d >> 1];
    float g = ((d & 1) == 0)
        ? bf16_to_f32(static_cast<uint16_t>(wp & 0xFFFFu))
        : bf16_to_f32(static_cast<uint16_t>(wp >> 16));
    smem_hd[d] = x * inv_rms * g;
    __syncthreads();

    const int i = d & 63;
    float s, c;
    ptx_sincos_rope(pos, inv_freq64[i], &s, &c);
    float rot = (d < 64)
        ? (smem_hd[d] * c - smem_hd[d + 64] * s)
        : (smem_hd[d - 64] * s + smem_hd[d] * c);
    __syncthreads();
    return rot;
}

__device__ __forceinline__ int dp4a_u128(uint4 w, uint4 x) {
    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), 0);
    d = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), d);
    d = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), d);
    return __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), d);
}

__device__ __forceinline__ void df2_ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void df2_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void df2_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void df2_quant_group(
    float v0, float v1, int lane, uint32_t* q_row_u32, float* sc_row, int c64) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
    const int q0 = min(127, max(-127, __float2int_rn(v0 * inv)));
    const int q1 = min(127, max(-127, __float2int_rn(v1 * inv)));
    const uint32_t pair16 = static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8);
    const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
    if ((lane & 1) == 0) q_row_u32[c64 * 16 + (lane >> 1)] = pack32;
    if (lane == 0) sc_row[c64] = amax * (1.0f / 127.0f);
}

// 0. Target Hidden-State Tap Extractor (`target_layer_ids = [19, 23, 27, 31, 35]`).
// Extracts `rows` `[2048]` representations into `tap_dst` (`[5, tap_cap, 2048]`):
//   - `repr == 0..7`: Legacy representations (`x_mixed`, `hc_normed`, `hc_post`)
//   - `repr == 8`: `sum_{s=0..3} unit_rmsnorm(hc_post[s])` (pure unit RMSNorm per stream without next-layer gamma!)
//   - `repr == 9`: `unit_rmsnorm(sum_{s=0..3} hc_post[s])`
// Grid: `(1, rows)`, Block: `256` (`8` floats/thread).
extern "C" __global__ void q4_df2_tap_extract(
    const float* __restrict__ hc_post,   // [rows_src, 4 * 2048]
    const float* __restrict__ hc_normed, // [rows_src, 4 * 2048] or nullptr
    const float* __restrict__ x_mixed,   // [rows_src, 2048] or nullptr
    float* __restrict__ tap_dst,         // `taps_base + tap_idx * tap_cap * 2048 + dst_row0 * 2048`
    int32_t src_row0,
    int32_t repr_mode) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.y;
    const int src_r = src_row0 + r;
    const bool hc_is_f16s = (repr_mode & 0x400) != 0;
    repr_mode &= 0xFF;
    const size_t h_base = static_cast<size_t>(src_r) * (4 * kD);
    const uint16_t* hc_f16 = reinterpret_cast<const uint16_t*>(hc_post) + h_base;
    const float* hc_f32 = hc_post + h_base;
    auto load_h = [&](int off) __attribute__((always_inline)) -> float {
        return hc_is_f16s ? (f16_to_f32(hc_f16[off]) * 4.0f) : hc_f32[off];
    };

    if (repr_mode == 8 || repr_mode == 9) {
        __shared__ float s_red[4][8];
        __shared__ float s_inv[4];
        if (repr_mode == 8) {
            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                const float v0 = load_h(d), v1 = load_h(kD + d), v2 = load_h(2 * kD + d), v3 = load_h(3 * kD + d);
                sq0 = fmaf(v0, v0, sq0); sq1 = fmaf(v1, v1, sq1);
                sq2 = fmaf(v2, v2, sq2); sq3 = fmaf(v3, v3, sq3);
            }
            sq0 = warp_sum(sq0); sq1 = warp_sum(sq1); sq2 = warp_sum(sq2); sq3 = warp_sum(sq3);
            if (lane == 0) {
                s_red[0][warp] = sq0; s_red[1][warp] = sq1;
                s_red[2][warp] = sq2; s_red[3][warp] = sq3;
            }
            __syncthreads();
            if (tid < 4) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
                s_inv[tid] = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
            __syncthreads();
            const float i0 = s_inv[0], i1 = s_inv[1], i2 = s_inv[2], i3 = s_inv[3];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                tap_dst[static_cast<size_t>(r) * kD + d] =
                    load_h(d) * i0 + load_h(kD + d) * i1 + load_h(2 * kD + d) * i2 + load_h(3 * kD + d) * i3;
            }
        } else {
            float vals[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                const float sv = load_h(d) + load_h(kD + d) + load_h(2 * kD + d) + load_h(3 * kD + d);
                vals[i] = sv;
                sq = fmaf(sv, sv, sq);
            }
            sq = warp_sum(sq);
            if (lane == 0) s_red[0][warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_red[0][w];
                s_inv[0] = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
            __syncthreads();
            const float inv = s_inv[0];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tap_dst[static_cast<size_t>(r) * kD + tid + i * 256] = vals[i] * inv;
            }
        }
        return;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float v = 0.0f;
        if ((repr_mode == 0 || repr_mode == 1) && x_mixed != nullptr) {
            const float xm = x_mixed[static_cast<size_t>(src_r) * kD + d];
            v = (repr_mode == 1) ? (4.0f * xm) : xm;
        } else if ((repr_mode == 2 || repr_mode == 3 || repr_mode == 6) && hc_normed != nullptr) {
            const float* hn = hc_normed + static_cast<size_t>(src_r) * (4 * kD);
            if (repr_mode == 6) {
                v = hn[d];
            } else {
                const float s = hn[d] + hn[kD + d] + hn[2 * kD + d] + hn[3 * kD + d];
                v = (repr_mode == 3) ? s : (0.25f * s);
            }
        } else {
            if (repr_mode == 7) {
                v = load_h(d);
            } else {
                const float s = load_h(d) + load_h(kD + d) + load_h(2 * kD + d) + load_h(3 * kD + d);
                v = (repr_mode == 5) ? s : (0.25f * s);
            }
        }
        tap_dst[static_cast<size_t>(r) * kD + d] = v;
    }
}

// 1. Block Init: `x[0] = embed[anchor]`, `x[1..7] = embed[mask_tok]` (`248077`, cached in `mask_row`).
// Note: Qwen4 `embed_tokens` has NO `embed_norm` or `sqrt(D)` scaling (`kD / 8 = 256` -> 1 `uint4`/thread!).
// Grid: `8`, Block: `256`.
extern "C" __global__ void q4_df2_block_init(
    const uint4* __restrict__ embed_bf16, // [vocab, 2048 / 8 = 256]
    int32_t anchor,
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,         // [2048]
    float* __restrict__ x,                // [8, 2048]
    const int32_t* __restrict__ step_meta) { // optional [anchor, pos0, lo, hi]
    pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;          // 0..255 (`256 * 8 = 2048` BF16s!)
    float* out = x + static_cast<size_t>(t) * kD;
    if (t > 0 && use_cache) {
        reinterpret_cast<float4*>(out)[tid]          = reinterpret_cast<const float4*>(mask_row)[tid];
        reinterpret_cast<float4*>(out)[tid + 256]    = reinterpret_cast<const float4*>(mask_row)[tid + 256];
        pdl_trigger();
        return;
    }
    const int eff_anchor = (step_meta != nullptr) ? step_meta[0] : anchor;
    const int tok = (t == 0) ? eff_anchor : mask_tok;
    const uint4 w = embed_bf16[static_cast<size_t>(tok) * (kD / 8) + tid];
    const float4 a = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.y >> 16)));
    const float4 b = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.w >> 16)));
    reinterpret_cast<float4*>(out)[tid * 2 + 0] = a;
    reinterpret_cast<float4*>(out)[tid * 2 + 1] = b;
    if (t == 1) {
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 0] = a;
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 1] = b;
    }
    pdl_trigger();
}

// 2. `xn = rms_norm(x) * nw` (FP32 + Q8_64) for all 8 block rows (`8 * 32 = 256` groups -> Grid `32`, Block `256`).
extern "C" __global__ void q4_df2_norm_quant8(
    const float* __restrict__ x,          // [8, 2048]
    const float* __restrict__ nw,         // [2048]
    float* __restrict__ xn,               // [8, 2048]
    uint32_t* __restrict__ xq,            // [8, 512]
    float* __restrict__ xs) {             // [8, 32]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..255
    const int t = gw >> 5;                              // 0..7 (`kD / 64 = 32`)
    const int c64 = gw & 31;                            // 0..31
    const float4* row4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kD);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kD / 128; ++i) {
        const float4 v = row4[lane + 32 * i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = ptx_rsqrt(warp_sum(sq) * (1.0f / static_cast<float>(kD)) + 1e-6f);
    const int c = c64 * 64 + lane * 2;
    const float2 xv = *reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * kD + c);
    const float2 wv = *reinterpret_cast<const float2*>(nw + c);
    const float v0 = xv.x * inv * wv.x, v1 = xv.y * inv * wv.y;
    *reinterpret_cast<float2*>(xn + static_cast<size_t>(t) * kD + c) = make_float2(v0, v1);
    df2_quant_group(v0, v1, lane, xq + static_cast<size_t>(t) * (kD / 4), xs + t * (kD / 64), c64);
    pdl_trigger();
}

// 3. `rms_norm(sum_s x_s[r]) * w` -> Q8_64 (+ optional FP32 `xn_out`) for `rows` rows. Grid `rows`, Block `256`.
extern "C" __global__ void q4_df2_rmsnorm_quant(
    const float* __restrict__ x,          // [nsplit][rows, 2048]
    int32_t nsplit,
    int64_t split_stride,
    const float* __restrict__ w,          // [2048]
    uint32_t* __restrict__ xq,            // [rows, 512]
    float* __restrict__ xs,               // [rows, 32]
    float* __restrict__ xn_out) {         // optional [rows, 2048] FP32 for CertHead proxy scan
    pdl_wait();
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* in = x + static_cast<size_t>(r) * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += in[s * split_stride + c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        float v0 = 0.0f, v1 = 0.0f;
        for (int s = 0; s < nsplit; ++s) {
            const float2 p = *reinterpret_cast<const float2*>(in + s * split_stride + c);
            v0 += p.x;
            v1 += p.y;
        }
        const float n0 = v0 * scale * w[c];
        const float n1 = v1 * scale * w[c + 1];
        if (xn_out != nullptr) {
            *reinterpret_cast<float2*>(xn_out + static_cast<size_t>(r) * kD + c) = make_float2(n0, n1);
        }
        df2_quant_group(n0, n1, lane,
                        xq + static_cast<size_t>(r) * (kD / 4), xs + static_cast<size_t>(r) * (kD / 64), c64);
    }
    pdl_trigger();
}

// 4. Dynamic 2-tap group-16 causal pre-conv -> Q8_64. Grid `32`, Block `256`.
extern "C" __global__ void q4_df2_conv2_quant(
    const float* __restrict__ z,          // [8, 2048]
    const float* __restrict__ dyn,        // [ndyn][8, 512]
    int32_t ndyn,
    const float* __restrict__ base,       // [4, 2048]
    uint32_t* __restrict__ xq,            // [8, 512]
    float* __restrict__ xs) {             // [8, 32]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw >> 5;
    const int c64 = gw & 31;
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;                 // 0..127
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (s * 8 + t) * kDf2Dyn;
        d0 += dr[g];
        d1 += dr[kDf2Groups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t) * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t - 1) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    df2_quant_group(v0, v1, lane, xq + static_cast<size_t>(t) * (kD / 4), xs + t * (kD / 64), c64);
    pdl_trigger();
}

// 5. Dynamic 2-tap group-16 causal post-conv residual. Grid `(8, 8)`, Block `256`.
extern "C" __global__ void q4_df2_conv2_post(
    const float* __restrict__ zp,         // [nsplit][8, 2048]
    int32_t nsplit,
    const float* __restrict__ dyn,        // [ndyn][8, 512]
    int32_t ndyn,
    const float* __restrict__ base,       // [4, 2048]
    float* __restrict__ x) {              // [8, 2048]
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int g = c >> 4;
    const size_t ss = static_cast<size_t>(8) * kD;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[s * ss + static_cast<size_t>(t) * kD + c];
        if (t > 0) z1 += zp[s * ss + static_cast<size_t>(t - 1) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (s * 8 + t) * kDf2Dyn;
        d2 += dr[2 * kDf2Groups + g];
        d3 += dr[3 * kDf2Groups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[static_cast<size_t>(t) * kD + c] += a;
    pdl_trigger();
}

// 6. INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (`slice16 <= 64`, multiple of 4).
// `4` warps x `16` weight rows x `8` tokens = `64` rows/CTA (`13.2 KiB` SMEM -> `4 CTAs/SM`, `0` K-loop CTA barriers!).
// Grid `(rows / 64, cols16 / slice16)`, Block `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_gemm_sk(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off) {
    __shared__ uint32_t sB[16][8][16];    // 8,192 B (`slice64 <= 16`, conflict-free `bc4 ^ ((br >> 1) & 3)`)
    __shared__ uint32_t sA[4][16][16];    // 4,096 B (`4` warps x `16` rows x `64 B`)
    __shared__ float sxs[8][16];          //   512 B
    __shared__ float sws[4][16];          //   256 B (`13,056 B` <= `64 KiB` carveout!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;            // 0..7
    const int tid4 = lane & 3;            // 0..3
    const int r_ld = lane >> 1;           // 0..15
    const int h_ld = lane & 1;            // 0..1
    const int ar = lane & 15;             // 0..15
    const int br = lane & 7;              // 0..7
    const int cols16 = cols >> 4, cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0_16 = blockIdx.y * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (blockIdx.x * 4 + warp) * 16;
    const int prow_base = (row_base / seg) * seg_stride + seg_off + (row_base % seg);

    pdl_wait();
    for (int idx = tid; idx < 8 * slice16; idx += 128) {
        const int t = idx / slice16;
        const int j16 = idx - t * slice16;
        const int g = j16 >> 2;
        const int c4 = j16 & 3;
        *reinterpret_cast<uint4*>(&sB[g][t][(c4 ^ ((t >> 1) & 3)) * 4]) =
            x_q8[static_cast<size_t>(t) * cols16 + c0_16 + j16];
    }
    for (int idx = tid; idx < 8 * slice64; idx += 128) {
        const int t = idx / slice64;
        const int g = idx - t * slice64;
        sxs[t][g] = x_sc64[static_cast<size_t>(t) * cols64 + c0_64 + g];
    }
    __syncthreads();

    const uint4* w_ptr = w_q8 + static_cast<size_t>(prow_base + r_ld) * cols16 + c0_16;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(prow_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Issue #1001 Arm C (`q4_df2_ws4_lane_group_aligned_and_in_bounds_1001` &
    // `q4_df2_ws4_extract_equiv_scalar_1001`): coalesce `w_sc64` weight-scale loads into 16 B
    // `float4` (`LDG.E.128`, 4 groups per load) whenever `(slice64, cols64, c0_64)` are multiples
    // of 4 and `ws_ptr` is 16-byte aligned. Empirically drops `q4_df2_gemm_sk` registers from
    // `66 -> 59` (clearing Blackwell's 64-reg occupancy cliff) and cuts kernel time `-20.7%`
    // (`+0.71%` E2E, `10/10` ABBA wins, `0-ULP` exact).
    const int c4_0 = h_ld * 2 + 0;
    const int c4_1 = h_ld * 2 + 1;
    uint4 nw0 = w_ptr[c4_0];
    uint4 nw1 = w_ptr[c4_1];
    const bool use_ws4 = (slice64 > 0) && (((slice64 | cols64 | c0_64) & 3) == 0) &&
                         ((reinterpret_cast<unsigned long long>(ws_ptr) & 15ULL) == 0ULL);
    float4 ws4_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float nws = 0.0f;
    if (lane < 16) {
        if (use_ws4) {
            ws4_cur = *reinterpret_cast<const float4*>(ws_ptr + static_cast<size_t>(lane) * cols64);
            nws = ws4_cur.x;
        } else {
            nws = ws_ptr[static_cast<size_t>(lane) * cols64];
        }
    }
    for (int g = 0; g < slice64; ++g) {
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = nw0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = nw1;
        if (lane < 16) {
            sws[warp][lane] = nws;
        }
        __syncwarp();
        if (g + 1 < slice64) {
            nw0 = w_ptr[(g + 1) * 4 + c4_0];
            nw1 = w_ptr[(g + 1) * 4 + c4_1];
            if (lane < 16) {
                const int ng = g + 1;
                if (use_ws4) {
                    const int sub = ng & 3;
                    if (sub == 0) {
                        ws4_cur = *reinterpret_cast<const float4*>(
                            ws_ptr + static_cast<size_t>(lane) * cols64 + ng);
                        nws = ws4_cur.x;
                    } else if (sub == 1) {
                        nws = ws4_cur.y;
                    } else if (sub == 2) {
                        nws = ws4_cur.z;
                    } else {
                        nws = ws4_cur.w;
                    }
                } else {
                    nws = ws_ptr[static_cast<size_t>(lane) * cols64 + ng];
                }
            }
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ac4 = kk * 2 + (lane >> 4);
            const int bc4 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3, b0, b1;
            df2_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[warp][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            df2_ldmatrix_x2_b16(b0, b1, &sB[g][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
            df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        const float xs0 = sxs[t0][g];
        const float xs1 = sxs[t1][g];
        acc0 = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0);
        acc1 = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1);
        acc2 = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2);
        acc3 = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3);
        __syncwarp();
    }

    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.y) * 8 * rows;
    dst[static_cast<size_t>(t0) * rows + row_base + gid] = acc0;
    dst[static_cast<size_t>(t1) * rows + row_base + gid] = acc1;
    dst[static_cast<size_t>(t0) * rows + row_base + gid + 8] = acc2;
    dst[static_cast<size_t>(t1) * rows + row_base + gid + 8] = acc3;
}

// 7. Per-head RMSNorm + NeoX RoPE (`theta = 1e7`) for Qwen4-DFlash2 (`2` KV heads + `16` Q heads!).
// Grid `(do_q ? 18 : 2, rows, layers)`, Block `128`: `blockIdx.x < 2` = KV head, else Q head - 2.
extern "C" __global__ void q4_df2_qk_prep(
    const float* __restrict__ qkv,            // [nsplit][rows, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    int32_t layer_cols,
    float* __restrict__ q_out,                // [rows, 2048]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [layers, 64]
    const float* __restrict__ inv_freq64,     // [64]
    int32_t pos0,
    int32_t cap,
    int64_t ring_layer,
    void* __restrict__ k_ring,                // [layers, cap, 256] FP32 or BF16
    void* __restrict__ v_ring,                // [layers, cap, 256] FP32 or BF16
    int32_t kv_bf16,
    const int32_t* __restrict__ step_meta) {  // optional [anchor, pos0, lo, hi]
    pdl_wait();
    __shared__ float smem_hd[128];
    const int hh = blockIdx.x;
    const int r = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x;
    const int eff_pos0 = (step_meta != nullptr) ? step_meta[1] : pos0;
    const int pos = eff_pos0 + r;
    const float* row = qkv + static_cast<size_t>(r) * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 2) {
        const int col = k_col + l * layer_cols + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p + l * 64, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kDf2Kv);
        const size_t cell = static_cast<size_t>(l) * static_cast<size_t>(ring_layer) +
                            static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
        if (kv_bf16) {
            const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
            const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
            const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
            const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
            if ((d & 1) == 0) {
                static_cast<uint32_t*>(k_ring)[cell >> 1] = kp;
                static_cast<uint32_t*>(v_ring)[cell >> 1] = vp;
            }
        } else {
            static_cast<float*>(k_ring)[cell] = kr;
            static_cast<float*>(v_ring)[cell] = vr;
        }
    } else {
        const int col = (hh - 2) * 128 + d;
        q_out[static_cast<size_t>(r) * kDf2Q + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
    pdl_trigger();
}

// 8a. Single-Launch Window Block Attention (`hi - lo <= 1024`, `16` Q heads over `2` KV heads, GQA `8:1`).
// Grid `(16, 8)` (`128` CTAs), Block `256` (`8` warps, `4.6 KiB` SMEM -> `6 CTAs/SM`, CUDA-Graph safe via `step_meta`!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_attn_q8(
    const float* __restrict__ q,       // [8, 2048]
    const void* __restrict__ k_ring,   // [cap, 256] FP32 or BF16
    const void* __restrict__ v_ring,   // [cap, 256] FP32 or BF16
    int32_t lo_arg,
    int32_t hi_arg,
    int32_t cap,
    uint32_t* __restrict__ xq,         // [8, 512]
    float* __restrict__ xs,            // [8, 32]
    int32_t kv_bf16,
    int32_t is_causal,
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    const int32_t lo = (step_meta != nullptr) ? step_meta[2] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[3] : hi_arg;
    constexpr int kW = leansonic::verified::kQ4Df2AttnWarps1501;
    __shared__ float smem_m[kW];
    __shared__ float smem_l[kW];
    __shared__ float smem_o[kW][128];
    __shared__ float smem_out[128];
    const int h = blockIdx.x;          // 0..15
    const int t = blockIdx.y;          // 0..7
    const int kvh = h >> 3;            // 0..1 (GQA 8:1!)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4 q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t) * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;
    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int hi_t = is_causal ? (hi - 7 + t) : hi;
    for (int p = lo + warp; p < hi_t; p += kW) {
        const size_t cell = static_cast<size_t>(p % cap) * kDf2Kv + kvh * 128;
        float4 k4, v4;
        if (kv_bf16) {
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + lane];
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + lane];
            k4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            v4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        } else {
            k4 = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring) + cell)[lane];
            v4 = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring) + cell)[lane];
        }
        const float dot = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = ptx_exp(m - m_new);
        const float pr = ptx_exp(dot - m_new);
        l = l * alpha + pr;
        m = m_new;
        o0 = o0 * alpha + pr * v4.x;
        o1 = o1 * alpha + pr * v4.y;
        o2 = o2 * alpha + pr * v4.z;
        o3 = o3 * alpha + pr * v4.w;
    }
    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    smem_o[warp][lane * 4 + 0] = o0;
    smem_o[warp][lane * 4 + 1] = o1;
    smem_o[warp][lane * 4 + 2] = o2;
    smem_o[warp][lane * 4 + 3] = o3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < kW; ++w) m_max = fmaxf(m_max, smem_m[w]);
        float den = 0.0f, num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kW; ++w) {
            const float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
            den += smem_l[w] * s;
            num += smem_o[w][threadIdx.x] * s;
        }
        smem_out[threadIdx.x] = num * ptx_rcp(fmaxf(den, 1e-20f));
    }
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + static_cast<size_t>(t) * (kDf2Q / 4), xs + t * (kDf2Q / 64), h * 2 + warp);
    }
    pdl_trigger();
}

// 8b. GQA 8x4 Fused Window Attention (`16` fixed KV splits, `32` queries per KV sweep!):
// Grid `(2, 16, 2)` (`kvh in 0..1`, `sp in 0..15`, `tg in 0..1` = 64 CTAs), Block `512` (16 warps:
// `qh = warp & 7` in `0..7`, `tr = warp >> 3` in `0..1` -> rows `t0 = tg * 4 + tr` and `t1 = t0 + 2`).
extern "C" __global__ void __launch_bounds__(512, 2) q4_df2_attn_gqa8x8_split(
    const float* __restrict__ q,        // [8, 2048]
    const void* __restrict__ k_ring,    // [cap, 256] FP32 or BF16
    const void* __restrict__ v_ring,    // [cap, 256] FP32 or BF16
    int32_t lo_arg,
    int32_t hi_arg,
    int32_t cap,
    int32_t kv_bf16,
    float* __restrict__ split_out,      // [16, 8, 16, 130]: [split, t, h, (m, l, o[128])]
    const int32_t* __restrict__ step_meta, // optional [anchor, pos0, lo, hi]
    int32_t is_causal,
    int32_t prune_empty) {
    pdl_wait();
    pdl_trigger();
    const int32_t lo = (step_meta != nullptr) ? step_meta[2] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[3] : hi_arg;
    constexpr int kSplits = leansonic::verified::kQ4Df2SplitKvSplits1501;
    constexpr int kTile = leansonic::verified::kQ4Df2SplitKvTile1501;
    const int sp = blockIdx.y;          // 0..15
    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int p_lo = lo + sp * chunk;
    const int p_hi = min(hi, p_lo + chunk);
    // Issue #1351 (#1272 rollout): skip empty splits before Q loads and split_out writes (0-ULP).
    if (prune_empty && p_lo >= p_hi) {
        return;
    }

    __shared__ float4 s_k[kTile][32];   // 4,096 B
    __shared__ float4 s_v[kTile][32];   // 4,096 B (`8 KiB` SMEM -> 2 CTAs/SM!)

    const int kvh = blockIdx.x;         // 0..1
    const int tg = blockIdx.z;          // 0..1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;          // 0..15
    const int lane = tid & 31;
    const int qh = warp & 7;            // 0..7 (all 8 GQA query heads!)
    const int t0 = tg * 4 + (warp >> 3);// 0..1 or 4..5
    const int t1 = t0 + 2;              // 2..3 or 6..7
    const int h = kvh * 8 + qh;         // 0..15

    const float4 q0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t0) * kDf2Q + h * 128)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t1) * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;

    float m0 = -1e30f, l0 = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

    for (int base = p_lo; base < p_hi; base += kTile) {
        const int n_cur = min(kTile, p_hi - base);
        if (tid < n_cur * 32) {
            const int j = tid >> 5;
            const int l = tid & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kDf2Kv + kvh * 128;
            if (kv_bf16) {
                const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + l];
                s_k[j][l] = make_float4(
                    bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                    bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            } else {
                s_k[j][l] = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring) + cell)[l];
            }
        } else if (tid >= 256 && (tid - 256) < n_cur * 32) {
            const int idx = tid - 256;
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kDf2Kv + kvh * 128;
            if (kv_bf16) {
                const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + l];
                s_v[j][l] = make_float4(
                    bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                    bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
            } else {
                s_v[j][l] = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring) + cell)[l];
            }
        }
        __syncthreads();

        const int hi_t0 = is_causal ? (hi - 7 + t0) : hi;
        const int hi_t1 = is_causal ? (hi - 7 + t1) : hi;
        for (int j = 0; j < n_cur; ++j) {
            const int p_cur = base + j;
            const float4 k4 = s_k[j][lane];
            const float4 v4 = s_v[j][lane];
            if (p_cur < hi_t0) {
                const float d0 = warp_sum(q0.x * k4.x + q0.y * k4.y + q0.z * k4.z + q0.w * k4.w) * scale;
                const float mn0 = fmaxf(m0, d0);
                const float a0 = ptx_exp(m0 - mn0);
                const float pr0 = ptx_exp(d0 - mn0);
                l0 = l0 * a0 + pr0;
                m0 = mn0;
                o0x = o0x * a0 + pr0 * v4.x;
                o0y = o0y * a0 + pr0 * v4.y;
                o0z = o0z * a0 + pr0 * v4.z;
                o0w = o0w * a0 + pr0 * v4.w;
            }
            if (p_cur < hi_t1) {
                const float d1 = warp_sum(q1.x * k4.x + q1.y * k4.y + q1.z * k4.z + q1.w * k4.w) * scale;
                const float mn1 = fmaxf(m1, d1);
                const float a1 = ptx_exp(m1 - mn1);
                const float pr1 = ptx_exp(d1 - mn1);
                l1 = l1 * a1 + pr1;
                m1 = mn1;
                o1x = o1x * a1 + pr1 * v4.x;
                o1y = o1y * a1 + pr1 * v4.y;
                o1z = o1z * a1 + pr1 * v4.z;
                o1w = o1w * a1 + pr1 * v4.w;
            }
        }
        __syncthreads();
    }

    float* dst0 = split_out + ((static_cast<size_t>(sp) * 8 + t0) * 16 + h) * 130;
    float* dst1 = split_out + ((static_cast<size_t>(sp) * 8 + t1) * 16 + h) * 130;
    if (lane == 0) {
        dst0[0] = m0;
        dst0[1] = l0;
        dst1[0] = m1;
        dst1[1] = l1;
    }
    dst0[2 + lane * 4 + 0] = o0x;
    dst0[2 + lane * 4 + 1] = o0y;
    dst0[2 + lane * 4 + 2] = o0z;
    dst0[2 + lane * 4 + 3] = o0w;
    dst1[2 + lane * 4 + 0] = o1x;
    dst1[2 + lane * 4 + 1] = o1y;
    dst1[2 + lane * 4 + 2] = o1z;
    dst1[2 + lane * 4 + 3] = o1w;
}

// 8c. Stage 2 Merge of active KV splits -> Q8_64 (`Grid (16, 8)`, Block `128`).
extern "C" __global__ void __launch_bounds__(128, 6) q4_df2_attn_gqa8x8_merge(
    const float* __restrict__ split_out, // [16, 8, 16, 130]
    uint32_t* __restrict__ xq,           // [8, 512]
    float* __restrict__ xs,              // [8, 32]
    int32_t lo_arg,
    int32_t hi_arg,
    const int32_t* __restrict__ step_meta, // optional [anchor, pos0, lo, hi]
    int32_t prune_empty) {
    pdl_wait();
    pdl_trigger();
    constexpr int kSplits = leansonic::verified::kQ4Df2SplitKvSplits1501;
    const int32_t lo = (step_meta != nullptr) ? step_meta[2] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[3] : hi_arg;
    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int active_splits = prune_empty
        ? ((total > 0 && chunk > 0) ? min(kSplits, (total + chunk - 1) / chunk) : 0)
        : kSplits;
    __shared__ float smem_out[128];
    const int h = blockIdx.x;            // 0..15
    const int t = blockIdx.y;            // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_max = -1e30f;
    for (int sp = 0; sp < active_splits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * 8 + t) * 16 + h) * 130;
        if (src[1] > 0.0f) m_max = fmaxf(m_max, src[0]);
    }
    float den = 0.0f, num = 0.0f;
    for (int sp = 0; sp < active_splits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * 8 + t) * 16 + h) * 130;
        const float sl = src[1];
        if (sl > 0.0f) {
            const float s = ptx_exp(src[0] - m_max);
            den += sl * s;
            num += src[2 + tid] * s;
        }
    }
    smem_out[tid] = num * ptx_rcp(fmaxf(den, 1e-20f));
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + static_cast<size_t>(t) * (kDf2Q / 4), xs + t * (kDf2Q / 64), h * 2 + warp);
    }
}

// 9. SwiGLU `silu(gate) * up` -> Q8_64 (`ff = 6144` -> `8 * 6144 / 512 = 96` CTAs, Block `256`).
extern "C" __global__ void q4_df2_silu_quant(
    const float* __restrict__ gu,      // [nsplit][8, 2 * ff]
    int32_t nsplit,
    int32_t ff,
    uint32_t* __restrict__ xq,         // [8, ff / 4]
    float* __restrict__ xs) {          // [8, ff / 64]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int groups = ff >> 6;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw / groups;
    const int c64 = gw - t * groups;
    const int c = c64 * 64 + lane * 2;
    const size_t ss = static_cast<size_t>(8) * 2 * ff;
    float2 g = make_float2(0.0f, 0.0f), u = g;
    for (int s = 0; s < nsplit; ++s) {
        const float* row = gu + s * ss + static_cast<size_t>(t) * 2 * ff;
        const float2 gs = *reinterpret_cast<const float2*>(row + c);
        const float2 us = *reinterpret_cast<const float2*>(row + ff + c);
        g.x += gs.x;
        g.y += gs.y;
        u.x += us.x;
        u.y += us.y;
    }
    df2_quant_group((g.x * ptx_sigmoid(g.x)) * u.x, (g.y * ptx_sigmoid(g.y)) * u.y, lane,
                    xq + static_cast<size_t>(t) * (ff >> 2), xs + static_cast<size_t>(t) * groups, c64);
    pdl_trigger();
}

// 10. Gathers 5 target taps `[5, tap_cap, 2048]` rows `row0 .. row0 + rows` into Q8_64 rows of `5 * 2048 = 10240` cols!
// `10240 / 64 = 160` groups (`160 / 8 = 20` CTAs). Grid `(20, rows)`, Block `256`.
extern "C" __global__ void q4_df2_tap_quant(
    const float* __restrict__ taps,
    int64_t tap_stride,                // `tap_cap * 2048`
    int32_t row0,
    uint32_t* __restrict__ xq,         // [rows, 5 * 2048 / 4 = 2560]
    float* __restrict__ xs) {          // [rows, 5 * 2048 / 64 = 160]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int c64 = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..159
    const int k = c64 >> 5;                              // `c64 / 32` in `0..4`!
    const int c = (c64 & 31) * 64 + lane * 2;            // `0..2046`!
    const float2 v = *reinterpret_cast<const float2*>(
        taps + static_cast<size_t>(k) * tap_stride + static_cast<size_t>(row0 + r) * kD + c);
    df2_quant_group(v.x, v.y, lane,
                    xq + static_cast<size_t>(r) * (kDf2Taps * kD / 4),
                    xs + static_cast<size_t>(r) * (kDf2Taps * kD / 64),
                    c64);
}

__device__ __forceinline__ bool df2_before(float va, int ia, float vb, int ib) {
    if (ib == 0x7fffffff) return ia != 0x7fffffff;
    if (ia == 0x7fffffff) return false;
    return va > vb || (va == vb && ia < ib);
}

// 11a. Stage 1 of Top-16 over `vocab = 248320` (`kDf2Chunks = 32` -> `7760` tokens/chunk <= `31 * 256 = 7936`!).
// Maintains a compact 6-register sorted top-list per thread (`tv[6], ti[6]` vs `rv[31], ri[31]` -> `-50` regs, `4 CTAs/SM`,
// `99%+` fast single-compare skip!) while accumulating exact online chunk LSE.
// Grid `(rows, 32)`, Block `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_top16_part(
    const float* __restrict__ logits,  // [rows, vocab]
    int32_t vocab,
    float cap,
    float* __restrict__ part,          // [rows, 32, 34]
    const int32_t* __restrict__ vocab_ids) { // optional [vocab] compact -> full token IDs
    pdl_wait();
    pdl_trigger();
    const bool use_cap = (cap > 0.0f);
    const float inv_cap = use_cap ? __fdividef(1.0f, cap) : 0.0f;
    constexpr int kPer = leansonic::verified::kQ4Df2Top16PartPer1501;           // 31 * 256 = 7,936 >= 248320 / 32 = 7,760!
    constexpr int kKeep = leansonic::verified::kQ4Df2Top16PartKeep1501;
    __shared__ float red_m[8];
    __shared__ float red_l[8];
    __shared__ alignas(16) float sw_v[8][kDf2Top];
    __shared__ alignas(16) int sw_i[8][kDf2Top];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int ch = blockIdx.y;
    const int n_chunks = static_cast<int>(gridDim.y);
    const bool shortlist100k = (vocab < 0);
    const int head_vocab = shortlist100k ? (-vocab) : vocab;
    const int row_stride = shortlist100k ? kDf2Vocab : vocab;
    const int head_chunks = shortlist100k ? (n_chunks - 1) : n_chunks;
    const int per = (head_vocab + head_chunks - 1) / head_chunks;
    const int i0 = (shortlist100k && ch == head_chunks) ? 247936 : (ch * per);
    const int i_end = (shortlist100k && ch == head_chunks) ? kDf2Vocab : min(head_vocab, i0 + per);
    const int n = max(0, i_end - i0);
    const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(row_stride);
    float tv[kKeep];
    int ti[kKeep];
    #pragma unroll
    for (int q = 0; q < kKeep; ++q) {
        tv[q] = -3.0e38f;
        ti[q] = 0x7fffffff;
    }
    float m = -3.0e38f, l = 0.0f;
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j >= n) break;
        const int vid = (vocab_ids != nullptr) ? vocab_ids[i0 + j] : (i0 + j);
        if (vid >= 0) {
            const float v = row[i0 + j];
            const float c = use_cap ? (cap * ptx_tanh(v * inv_cap)) : v;
            if (c > m) {
                l = l * ptx_exp(m - c) + 1.0f;
                m = c;
            } else {
                l += ptx_exp(c - m);
            }
            if (df2_before(v, vid, tv[kKeep - 1], ti[kKeep - 1])) {
                tv[kKeep - 1] = v;
                ti[kKeep - 1] = vid;
                #pragma unroll
                for (int q = kKeep - 1; q > 0; --q) {
                    if (df2_before(tv[q], ti[q], tv[q - 1], ti[q - 1])) {
                        const float sv = tv[q - 1]; tv[q - 1] = tv[q]; tv[q] = sv;
                        const int si = ti[q - 1]; ti[q - 1] = ti[q]; ti[q] = si;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, mask);
        const float ol = __shfl_xor_sync(0xffffffffu, l, mask);
        const float nm = fmaxf(m, om);
        l = l * ptx_exp(m - nm) + ol * ptx_exp(om - nm);
        m = nm;
    }
    if (lane == 0) {
        red_m[warp] = m;
        red_l[warp] = l;
    }
    int cur = 0;
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int q = 0; q < kKeep; ++q) {
            if (q == cur) {
                bv = tv[q];
                bi = ti[q];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp][k] = bv;
            sw_i[warp][k] = bi;
        }
        #pragma unroll
        for (int q = 0; q < kKeep; ++q) {
            if (q == cur && ti[q] == bi) {
                cur = q + 1;
            }
        }
    }
    __syncthreads();
    if (warp != 0) return;

    float* out = part + (static_cast<size_t>(r) * kDf2Chunks + ch) * 34;
    if (lane == 0) {
        float bm = red_m[0], bl = red_l[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float om = red_m[w], ol = red_l[w];
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        out[32] = bm;
        out[33] = bl;
    }
    // 128-bit vectorized SMEM loads (`2x LDS.128` vs `8x LDS.32`, strict total order `df2_before` -> `0-ULP`, #742).
    const float4 mv4 = reinterpret_cast<const float4*>(&sw_v[0][0])[lane];
    const int4 mi4 = reinterpret_cast<const int4*>(&sw_i[0][0])[lane];
    float mv[4] = {mv4.x, mv4.y, mv4.z, mv4.w};
    int mi[4] = {mi4.x, mi4.y, mi4.z, mi4.w};
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = mv[0];
        int bi = mi[0];
        #pragma unroll
        for (int u = 1; u < 4; ++u) {
            if (df2_before(mv[u], mi[u], bv, bi)) {
                bv = mv[u];
                bi = mi[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out[k] = bv;
            out[16 + k] = __int_as_float(bi);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (mi[u] == bi) {
                mv[u] = -3.0e38f;
                mi[u] = 0x7fffffff;
            }
        }
    }
}

// 11b. Stage 2 Top-16 merge:
//   - Fast 0-barrier 1-warp path (`Block = 32`) when `n_chunks <= 8` (`128` candidates = `4` items/lane!).
//   - General 8-warp path (`Block = 256`) when `n_chunks > 8` (`640` candidates = `3` items/thread).
extern "C" __global__ void __launch_bounds__(256) q4_df2_top16_merge(
    const float* __restrict__ part,  // [rows, 40, 34]
    int32_t* __restrict__ cand,      // [rows, 32]
    float* __restrict__ lse,         // [rows, 2]
    int32_t n_chunks) {
    pdl_wait();
    pdl_trigger();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const float* in = part + static_cast<size_t>(r) * kDf2Chunks * 34;

    if (n_chunks <= 10) {
        if (tid >= 32) return;
        float rv[5];
        int ri[5];
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            const int j = lane + 32 * u;
            const int ch = j >> 4, k = j & 15;
            if (ch < n_chunks) {
                rv[u] = in[ch * 34 + k];
                ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
            } else {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
        float bm = (lane < n_chunks) ? in[lane * 34 + 32] : -3.0e38f;
        float bl = (lane < n_chunks) ? in[lane * 34 + 33] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            lse[r * 2] = bm;
            lse[r * 2 + 1] = bl;
        }
        for (int k = 0; k < kDf2Top; ++k) {
            float bv = rv[0];
            int bi = ri[0];
            #pragma unroll
            for (int u = 1; u < 5; ++u) {
                if (df2_before(rv[u], ri[u], bv, bi)) {
                    bv = rv[u];
                    bi = ri[u];
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (df2_before(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = bi;
                cand[r * 32 + 16 + k] = __float_as_int(bv);
            }
            #pragma unroll
            for (int u = 0; u < 5; ++u) {
                if (ri[u] == bi) {
                    rv[u] = -3.0e38f;
                    ri[u] = 0x7fffffff;
                }
            }
        }
        return;
    }

    if (n_chunks <= 16) {
        if (tid >= 32) return;
        float rv[8];
        int ri[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = lane + 32 * u;
            const int ch = j >> 4, k = j & 15;
            if (ch < n_chunks) {
                rv[u] = in[ch * 34 + k];
                ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
            } else {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
        float bm = (lane < n_chunks) ? in[lane * 34 + 32] : -3.0e38f;
        float bl = (lane < n_chunks) ? in[lane * 34 + 33] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            lse[r * 2] = bm;
            lse[r * 2 + 1] = bl;
        }
        for (int k = 0; k < kDf2Top; ++k) {
            float bv = rv[0];
            int bi = ri[0];
            #pragma unroll
            for (int u = 1; u < 8; ++u) {
                if (df2_before(rv[u], ri[u], bv, bi)) {
                    bv = rv[u];
                    bi = ri[u];
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (df2_before(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = bi;
                cand[r * 32 + 16 + k] = __float_as_int(bv);
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (ri[u] == bi) {
                    rv[u] = -3.0e38f;
                    ri[u] = 0x7fffffff;
                }
            }
        }
        return;
    }

    if (n_chunks <= 32) {
        if (tid >= 32) return;
        float rv[16];
        int ri[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int j = lane + 32 * u;
            const int ch = j >> 4, k = j & 15;
            if (ch < n_chunks) {
                rv[u] = in[ch * 34 + k];
                ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
            } else {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
        float bm = (lane < n_chunks) ? in[lane * 34 + 32] : -3.0e38f;
        float bl = (lane < n_chunks) ? in[lane * 34 + 33] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            lse[r * 2] = bm;
            lse[r * 2 + 1] = bl;
        }
        for (int k = 0; k < kDf2Top; ++k) {
            float bv = rv[0];
            int bi = ri[0];
            #pragma unroll
            for (int u = 1; u < 16; ++u) {
                if (df2_before(rv[u], ri[u], bv, bi)) {
                    bv = rv[u];
                    bi = ri[u];
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (df2_before(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = bi;
                cand[r * 32 + 16 + k] = __float_as_int(bv);
            }
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                if (ri[u] == bi) {
                    rv[u] = -3.0e38f;
                    ri[u] = 0x7fffffff;
                }
            }
        }
        return;
    }

    constexpr int kPer = leansonic::verified::kQ4Df2SelectPer1501;          // 256 * 3 = 768 >= 640
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ int s_best_i;

    const int warp = tid >> 5;
    float rv[kPer];
    int ri[kPer];
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j < n_chunks * kDf2Top) {
            const int ch = j >> 4, k = j & 15;
            rv[u] = in[ch * 34 + k];
            ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
        } else {
            rv[u] = -3.0e38f;
            ri[u] = 0x7fffffff;
        }
    }

    float bm = -3.0e38f, bl = 0.0f;
    if (tid < n_chunks) {
        bm = in[tid * 34 + 32];
        bl = in[tid * 34 + 33];
    }
    if (warp < 2) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            s_wm[warp] = bm;
            s_wl[warp] = bl;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float m0 = s_wm[0], l0 = s_wl[0];
        const float m1 = s_wm[1], l1 = s_wl[1];
        const float nm = fmaxf(m0, m1);
        lse[r * 2] = nm;
        lse[r * 2 + 1] = l0 * ptx_exp(m0 - nm) + l1 * ptx_exp(m1 - nm);
    }

    for (int k = 0; k < kDf2Top; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        #pragma unroll
        for (int u = 1; u < kPer; ++u) {
            if (df2_before(rv[u], ri[u], bv, bi)) {
                bv = rv[u];
                bi = ri[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? s_wv[lane] : -3.0e38f;
            int gi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, mask);
                if (df2_before(ov, oi, gv, gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = gi;
                cand[r * 32 + 16 + k] = __float_as_int(gv);
                s_best_i = gi;
            }
        }
        __syncthreads();
        const int win_i = s_best_i;
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            if (ri[u] == win_i) {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
    }
}

// 12. Rank-256 Bilinear Candidate Path Selector (`vocab = 248320`, supports `cap <= 0.0f`!).
// Shared `__device__` implementation used by both single-slot `q4_df2_select` and batched
// `q4_df2_select_batch` (`Grid = (C, 1, 1)`, Issue #651).
__device__ __forceinline__ void df2_select_impl(
    int32_t anchor,
    const int32_t* __restrict__ cand,     // [n, 32]
    const float* __restrict__ tail,       // [n, 2]
    const float* __restrict__ g,          // [g_splits][..., 256]
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,    // [248320, 128] BF16 pairs
    const uint32_t* __restrict__ succ,    // [248320, 128] BF16 pairs
    int32_t n,
    float cap,
    int32_t* __restrict__ ids,            // [n]
    float* __restrict__ conf,             // [n]
    const int32_t* __restrict__ step_meta) { // optional [anchor, pos0, lo, hi]
    const int32_t eff_anchor = (step_meta != nullptr) ? step_meta[0] : anchor;
    const bool use_cap = (cap > 0.0f);
    const float inv_cap = use_cap ? __fdividef(1.0f, cap) : 0.0f;
    auto softcap = [&](float v) { return use_cap ? (cap * ptx_tanh(v * inv_cap)) : v; };

    __shared__ float sg[8][kDf2Rank];     // 8,192 B
    __shared__ float s_sc[kDf2Top];
    __shared__ float s_raw[kDf2Top];
    __shared__ int s_id[kDf2Top];
    __shared__ float s_qp[kDf2Top];
    __shared__ float s_path_align;
    __shared__ int s_prev;
    __shared__ int s_stop;
    const float inv_temp = (step_meta != nullptr) ? __int_as_float(step_meta[4]) : 0.0f;
    const float top_p = (step_meta != nullptr) ? __int_as_float(step_meta[5]) : 1.0f;
    const uint64_t seed_u64 = (step_meta != nullptr)
        ? ((static_cast<uint64_t>(static_cast<uint32_t>(step_meta[7])) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(step_meta[6])))
        : 42ULL;
    const int32_t eff_pos0 = (step_meta != nullptr) ? step_meta[1] : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int idx = threadIdx.x; idx < n * kDf2Rank; idx += 512) {
        float v = 0.0f;
        for (int s = 0; s < g_splits; ++s) {
            v += g[static_cast<size_t>(s) * g_split_stride + idx];
        }
        sg[idx >> 8][idx & 255] = v;
    }
    if (threadIdx.x == 0) {
        s_prev = eff_anchor;
        s_path_align = 1.0f;
        s_stop = (eff_anchor < 0 || eff_anchor >= kDf2Vocab) ? 1 : 0;
    }
    __syncthreads();
    for (int d = 0; d < n; ++d) {
        if (s_stop) {
            if (threadIdx.x == 0) {
                ids[d] = -1;
                conf[d] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        const int prev = s_prev;
        const int cid = cand[d * 32 + warp];
        const bool valid_c = (cid >= 0 && cid < kDf2Vocab);
        const float raw = valid_c ? __int_as_float(cand[d * 32 + 16 + warp]) : -3.0e38f;
        float acc = 0.0f;
        if (valid_c) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j;
                const uint32_t pp = pred[static_cast<size_t>(prev) * 128 + pi];
                const uint32_t sp = succ[static_cast<size_t>(cid) * 128 + pi];
                const float g0 = sg[d][2 * pi];
                const float g1 = sg[d][2 * pi + 1];
                acc += (bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g0) *
                       bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu));
                acc += (bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1) *
                       bf16_to_f32(static_cast<uint16_t>(sp >> 16));
            }
            acc = warp_sum(acc);
        }
        if (lane == 0) {
            s_sc[warp] = valid_c ? (raw + acc) : -3.0e38f;
            s_raw[warp] = valid_c ? raw : -3.0e38f;
            s_id[warp] = valid_c ? cid : 0x7fffffff;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int c = 1; c < kDf2Top; ++c) {
                if (df2_before(s_sc[c], s_id[c], s_sc[best], s_id[best])) best = c;
            }
            if (s_id[best] < 0 || s_id[best] >= kDf2Vocab) {
                ids[d] = -1;
                conf[d] = 0.0f;
                s_stop = 1;
            } else if (inv_temp > 0.0f) {
                for (int i = 0; i < kDf2Top - 1; ++i) {
                    int b_idx = i;
                    for (int j = i + 1; j < kDf2Top; ++j) {
                        if (df2_before(s_sc[j], s_id[j], s_sc[b_idx], s_id[b_idx])) b_idx = j;
                    }
                    if (b_idx != i) {
                        const float tv = s_sc[i]; s_sc[i] = s_sc[b_idx]; s_sc[b_idx] = tv;
                        const float tr = s_raw[i]; s_raw[i] = s_raw[b_idx]; s_raw[b_idx] = tr;
                        const int ti = s_id[i]; s_id[i] = s_id[b_idx]; s_id[b_idx] = ti;
                    }
                }
                const float top = softcap(s_sc[0]);
                const float m_t = tail[d * 2], l_t = tail[d * 2 + 1];
                const float m_ref = fmaxf(top, m_t);
                float z = l_t * ptx_exp(m_t - m_ref);
                float q_max = -3.0e38f;
                float z_top16 = 0.0f;
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float sc_c = softcap(s_sc[c]);
                        const float raw_c = softcap(s_raw[c]);
                        const float e_sc = ptx_exp(sc_c - m_ref);
                        z_top16 += e_sc;
                        z += e_sc - ptx_exp(raw_c - m_ref);
                        s_qp[c] = sc_c;
                        if (sc_c > q_max) q_max = sc_c;
                    } else {
                        s_qp[c] = -3.0e38f;
                    }
                }
                z = fmaxf(z, fmaxf(z_top16, ptx_exp(top - m_ref)));
                const float inv_q_temp = inv_temp;
                float p_sum = 0.0f;
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float un = ptx_exp((s_qp[c] - q_max) * inv_q_temp);
                        s_qp[c] = un;
                        p_sum += un;
                    } else {
                        s_qp[c] = 0.0f;
                    }
                }
                const float inv_p = (p_sum > 0.0f) ? __fdividef(1.0f, p_sum) : 1.0f;
                float cum = 0.0f, kept_sum = 0.0f;
                int k_keep = kDf2Top;
                for (int c = 0; c < kDf2Top; ++c) {
                    const float p = s_qp[c] * inv_p;
                    if (c == 0 || cum < top_p) {
                        s_qp[c] = p;
                        cum += p;
                        kept_sum += p;
                    } else {
                        if (k_keep == kDf2Top) k_keep = c;
                        s_qp[c] = 0.0f;
                    }
                }
                const float inv_kept = (kept_sum > 0.0f) ? __fdividef(1.0f, kept_sum) : 1.0f;
                int32_t* q_out = ids + 32 + d * 32;
                for (int c = 0; c < kDf2Top; ++c) {
                    s_qp[c] *= inv_kept;
                    q_out[c] = (s_qp[c] > 0.0f) ? s_id[c] : -1;
                    q_out[16 + c] = __float_as_int(s_qp[c]);
                }
                uint64_t zz = seed_u64 + static_cast<uint64_t>(eff_pos0 + d) * 0x9E3779B97F4A7C15ULL;
                zz = (zz ^ (zz >> 30)) * 0xBF58476D1CE4E5B9ULL;
                zz = (zz ^ (zz >> 27)) * 0x94D049BB133111EBULL;
                zz = zz ^ (zz >> 31);
                const float u01 = static_cast<float>((zz >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
                int chosen = 0;
                float run_p = 0.0f;
                for (int c = 0; c < k_keep; ++c) {
                    run_p += s_qp[c];
                    if (u01 < run_p || c + 1 == k_keep) {
                        chosen = c;
                        break;
                    }
                }
                const float top16_mass = fminf(1.0f, __fdividef(z_top16, z));
                const float align_cur = s_path_align;
                const float step_conf = (chosen == 0)
                    ? (top16_mass * fminf(1.0f, 0.75f * s_qp[0] + 0.30f))
                    : ((d == 0)
                        ? (top16_mass * fminf(0.85f, 1.50f * s_qp[chosen] + 0.16f))
                        : (top16_mass * s_qp[chosen]));
                const float stay = (chosen == 0)
                    ? fminf(1.0f, 0.90f * s_qp[0] + 0.12f)
                    : (0.50f * s_qp[chosen]);
                s_path_align = align_cur * stay;
                ids[d] = s_id[chosen];
                conf[d] = align_cur * step_conf;
                s_prev = s_id[chosen];
            } else {
                const float top = softcap(s_sc[best]);
                const float m_t = tail[d * 2], l_t = tail[d * 2 + 1];
                const float m_ref = fmaxf(top, m_t);
                float z = l_t * ptx_exp(m_t - m_ref);
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float raw_c = __int_as_float(cand[d * 32 + 16 + c]);
                        z += ptx_exp(softcap(s_sc[c]) - m_ref) - ptx_exp(softcap(raw_c) - m_ref);
                    }
                }
                z = fmaxf(z, ptx_exp(top - m_ref));
                ids[d] = s_id[best];
                conf[d] = __fdividef(ptx_exp(top - m_ref), z);
                if (d == 0) {
                    int best2 = -1;
                    for (int c = 0; c < kDf2Top; ++c) {
                        if (c == best || s_id[c] < 0 || s_id[c] >= kDf2Vocab) continue;
                        if (best2 < 0 || df2_before(s_sc[c], s_id[c], s_sc[best2], s_id[best2])) {
                            best2 = c;
                        }
                    }
                    if (best2 >= 0) {
                        const float sc2 = softcap(s_sc[best2]);
                        ids[28] = s_id[best2];
                        ids[29] = __float_as_int(__fdividef(ptx_exp(sc2 - m_ref), z));
                    } else {
                        ids[28] = -1;
                        ids[29] = 0;
                    }
                }
                s_prev = s_id[best];
            }
        }
        __syncthreads();
        // Zero-cost parent-conditioned step-1 continuation (`m_2 | alt_step0`) using existing
        // 512 threads (`16` warps) when `d == 0 && inv_temp == 0` (`#529`).
        if (d == 0 && inv_temp <= 0.0f && n >= 2) {
            const int alt0 = ids[28];
            const float alt0_p = __int_as_float(ids[29]);
            if (alt0 >= 0 && alt0 < kDf2Vocab && alt0_p >= 0.08f) {
                const int cid1 = cand[1 * 32 + warp];
                const bool vc1 = (cid1 >= 0 && cid1 < kDf2Vocab);
                const float raw1 = vc1 ? __int_as_float(cand[1 * 32 + 16 + warp]) : -3.0e38f;
                float acc1 = 0.0f;
                if (vc1) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pi = lane * 4 + j;
                        const uint32_t pp = pred[static_cast<size_t>(alt0) * 128 + pi];
                        const uint32_t sp = succ[static_cast<size_t>(cid1) * 128 + pi];
                        const float g0 = sg[1][2 * pi];
                        const float g1 = sg[1][2 * pi + 1];
                        acc1 += (bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g0) *
                                bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu));
                        acc1 += (bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1) *
                                bf16_to_f32(static_cast<uint16_t>(sp >> 16));
                    }
                    acc1 = warp_sum(acc1);
                }
                if (lane == 0) {
                    s_sc[warp] = vc1 ? (raw1 + acc1) : -3.0e38f;
                    s_id[warp] = vc1 ? cid1 : 0x7fffffff;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    int b1 = 0;
                    for (int c = 1; c < kDf2Top; ++c) {
                        if (df2_before(s_sc[c], s_id[c], s_sc[b1], s_id[b1])) b1 = c;
                    }
                    if (s_id[b1] >= 0 && s_id[b1] < kDf2Vocab) {
                        const float top1 = softcap(s_sc[b1]);
                        const float m_t1 = tail[1 * 2], l_t1 = tail[1 * 2 + 1];
                        const float m_ref1 = fmaxf(top1, m_t1);
                        float z1 = l_t1 * ptx_exp(m_t1 - m_ref1);
                        for (int c = 0; c < kDf2Top; ++c) {
                            if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                                const float rc1 = __int_as_float(cand[1 * 32 + 16 + c]);
                                z1 += ptx_exp(softcap(s_sc[c]) - m_ref1) - ptx_exp(softcap(rc1) - m_ref1);
                            }
                        }
                        z1 = fmaxf(z1, ptx_exp(top1 - m_ref1));
                        ids[30] = s_id[b1];
                        ids[31] = __float_as_int(__fdividef(ptx_exp(top1 - m_ref1), z1));
                    } else {
                        ids[30] = -1;
                        ids[31] = 0;
                    }
                }
                __syncthreads();
            } else if (threadIdx.x == 0) {
                ids[30] = -1;
                ids[31] = 0;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512) q4_df2_select(
    int32_t anchor,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail,
    const float* __restrict__ g,
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,
    const uint32_t* __restrict__ succ,
    int32_t n,
    float cap,
    int32_t* __restrict__ ids,
    float* __restrict__ conf,
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    pdl_trigger();
    df2_select_impl(anchor, cand, tail, g, g_splits, g_split_stride, pred, succ, n, cap, ids, conf, step_meta);
}

// 12b. Batched Rank-256 Candidate Selector (`Grid = (C, 1, 1)`, `Block = 512`, Issue #651).
extern "C" __global__ void __launch_bounds__(512) q4_df2_select_batch(
    const int32_t* __restrict__ anchors,     // [C]
    const int32_t* __restrict__ slot_metas,  // [C, 4]: [ring_seq, pos0, lo, hi]
    const int32_t* __restrict__ cand_all,    // [C, n, 32]
    const float* __restrict__ tail_all,      // [C, n, 2]
    const float* __restrict__ g_all,         // [g_splits][C * 8, 256]
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,
    const uint32_t* __restrict__ succ,
    int32_t n,
    float cap,
    uint8_t* __restrict__ pinned_out_base) { // [n_seqs, 2048 B]
    pdl_wait();
    pdl_trigger();
    const int si = static_cast<int>(blockIdx.x);
    const int sl = slot_metas[si * 4 + 0];
    uint8_t* slot_base = pinned_out_base + static_cast<size_t>(sl) * 2048u;
    df2_select_impl(
        anchors[si],
        cand_all + static_cast<size_t>(si) * static_cast<size_t>(n) * 32u,
        tail_all + static_cast<size_t>(si) * static_cast<size_t>(n) * 2u,
        g_all + (static_cast<size_t>(si) * 8u + 1u) * kDf2Rank,
        g_splits,
        g_split_stride,
        pred,
        succ,
        n,
        cap,
        reinterpret_cast<int32_t*>(slot_base),
        reinterpret_cast<float*>(slot_base + 32u),
        reinterpret_cast<const int32_t*>(slot_base + 64u));
}

// 13a. GPU BF16 -> Planar Q4_64 Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_bf16_to_q4(
    const uint32_t* __restrict__ w_bf16x2, // [vocab, cols / 2]
    uint32_t* __restrict__ w_q4_u32,       // [rows, cols / 8]
    float* __restrict__ w_q4_sc64,         // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) { // optional [rows] source row IDs
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t pair = w_bf16x2[src_r * (cols >> 1) + g * 32 + lane];
    const float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
    const float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float inv = (amax > 0.0f) ? (7.0f * ptx_rcp(amax)) : 0.0f;
    const int n0 = min(7, max(-7, __float2int_rn(v0 * inv))) & 0xF;
    const int n1 = min(7, max(-7, __float2int_rn(v1 * inv))) & 0xF;
    uint32_t* out = w_q4_u32 + r * (cols >> 3) + g * 8;
    auto put = [&](int c, int n) { return static_cast<uint32_t>(n) << (((c & 3) * 8) + ((c >> 2) & 1) * 4); };
    const int c0 = 2 * lane, c1 = 2 * lane + 1;
    uint32_t v = put(c0, n0) | put(c1, n1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if ((lane & 3) == 0) out[lane >> 2] = v;
    if (lane == 0) w_q4_sc64[r * (cols >> 6) + g] = amax * (1.0f / 7.0f);
}

// 13b. GPU Row-Scaled Q8 (`DenseWeight::Q8`) -> Planar Q4_64 Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_q8row_to_q4(
    const uint32_t* __restrict__ w_i8_u32, // [vocab, cols / 4]
    const float* __restrict__ row_scales,  // [vocab]
    uint32_t* __restrict__ w_q4_u32,       // [rows, cols / 8]
    float* __restrict__ w_q4_sc64,         // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) { // optional [rows] source row IDs
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t word = w_i8_u32[src_r * (cols >> 2) + g * 16 + (lane >> 1)];
    const int sh = (lane & 1) * 16;
    const int q0 = static_cast<int8_t>((word >> sh) & 0xFFu);
    const int q1 = static_cast<int8_t>((word >> (sh + 8)) & 0xFFu);
    int amax = max(abs(q0), abs(q1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float inv = (amax > 0) ? (7.0f * ptx_rcp(static_cast<float>(amax))) : 0.0f;
    const int n0 = min(7, max(-7, __float2int_rn(static_cast<float>(q0) * inv))) & 0xF;
    const int n1 = min(7, max(-7, __float2int_rn(static_cast<float>(q1) * inv))) & 0xF;
    uint32_t* out = w_q4_u32 + r * (cols >> 3) + g * 8;
    auto put = [&](int c, int n) { return static_cast<uint32_t>(n) << (((c & 3) * 8) + ((c >> 2) & 1) * 4); };
    const int c0 = 2 * lane, c1 = 2 * lane + 1;
    uint32_t v = put(c0, n0) | put(c1, n1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if ((lane & 3) == 0) out[lane >> 2] = v;
    if (lane == 0) w_q4_sc64[r * (cols >> 6) + g] = row_scales[src_r] * static_cast<float>(amax) * (1.0f / 7.0f);
}

__device__ __forceinline__ void df2_unpack_q4(uint32_t w, int& lo, int& hi) {
    const uint32_t m = 0x0F0F0F0Fu, b8 = 0x08080808u;
    lo = static_cast<int>(__vsub4((w & m) ^ b8, b8));
    hi = static_cast<int>(__vsub4(((w >> 4) & m) ^ b8, b8));
}

// 14a. Persistent Pipelined Q4 Draft Head (`kD = 2048` -> `kC32 = 64 = 2 * 32` exact, zero tail branch!).
// Grid `<= ceil(rows / 16)`, Block `256`.
extern "C" __global__ void __launch_bounds__(256) q4_df2_q4_head(
    const uint4* __restrict__ w_q4,          // [rows_padded, 64]
    const float* __restrict__ w_sc64,        // [rows_padded, 32]
    const uint4* __restrict__ x_q8,          // [B, 128]
    const float* __restrict__ x_sc64,        // [B, 32]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 16,384 B
    __shared__ float sxs[8][kD / 64];        //  1,024 B
    constexpr int kC32 = leansonic::verified::kQ4Df2C32_1501;
    constexpr int kC64 = leansonic::verified::kQ4Df2C64_1501; // 64, 32
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;
    uint4 w0[2], w1[2];
    float ws0[2], ws1[2];
    auto load = [&](int tile) {
        const int row0 = (tile * 8 + warp) * 2;
        const uint4* w0p = w_q4 + static_cast<size_t>(row0) * kC32;
        const float* s0p = w_sc64 + static_cast<size_t>(row0) * kC64;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c32 = lane + 32 * i;
            w0[i] = w0p[c32];
            w1[i] = w0p[kC32 + c32];
            ws0[i] = s0p[c32 >> 1];
            ws1[i] = s0p[kC64 + (c32 >> 1)];
        }
    };
    int tile = blockIdx.x;
    if (tile < tiles) load(tile);
    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        const int t = i >> 7, j = i & 127;
        sx[t][j] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * kC64; i += 256) {
        const int t = i >> 5, j = i & 31;
        sxs[t][j] = x_sc64[i];
    }
    __syncthreads();
    for (; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        int l0[2][8], l1[2][8];
        float s0[2], s1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t a4[4] = {w0[i].x, w0[i].y, w0[i].z, w0[i].w};
            const uint32_t b4[4] = {w1[i].x, w1[i].y, w1[i].z, w1[i].w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                df2_unpack_q4(a4[k], l0[i][2 * k], l0[i][2 * k + 1]);
                df2_unpack_q4(b4[k], l1[i][2 * k], l1[i][2 * k + 1]);
            }
            s0[i] = ws0[i];
            s1[i] = ws1[i];
        }
        if (tile + static_cast<int>(gridDim.x) < tiles) load(tile + gridDim.x);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c32 = lane + 32 * i;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < B) {
                    const uint4 xa = sx[t][2 * c32], xb = sx[t][2 * c32 + 1];
                    const int xw[8] = {static_cast<int>(xa.x), static_cast<int>(xa.y),
                                       static_cast<int>(xa.z), static_cast<int>(xa.w),
                                       static_cast<int>(xb.x), static_cast<int>(xb.y),
                                       static_cast<int>(xb.z), static_cast<int>(xb.w)};
                    int d0 = 0, d1 = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        d0 = __dp4a(l0[i][k], xw[k], d0);
                        d1 = __dp4a(l1[i][k], xw[k], d1);
                    }
                    const float xs = sxs[t][c32 >> 1];
                    a[t] = __fmaf_rn(static_cast<float>(d0), s0[i] * xs, a[t]);
                    b[t] = __fmaf_rn(static_cast<float>(d1), s1[i] * xs, b[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]);
                const float v1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (row0 < rows) y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// 14b. Zero-Extra-VRAM Row-Scaled Q8 Draft Head Fallback (for 16 GB cards with tight free VRAM!).
// Reads `DenseWeight::Q8` (`[248320, 2048]` INT8 + `[248320]` FP32 row scales) directly!
extern "C" __global__ void __launch_bounds__(256) q4_df2_q8row_head(
    const uint4* __restrict__ w_i8,          // [rows, 128]
    const float* __restrict__ row_scales,    // [rows]
    const uint4* __restrict__ x_q8,          // [B, 128]
    const float* __restrict__ x_sc64,        // [B, 32]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 16,384 B
    __shared__ float sxs[8][kD / 64];        //  1,024 B
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        sx[i >> 7][i & 127] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * (kD / 64); i += 256) {
        sxs[i >> 5][i & 31] = x_sc64[i];
    }
    __syncthreads();

    const int tiles = (rows + 15) >> 4;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        if (row0 >= rows) break;
        const uint4* w0p = w_i8 + static_cast<size_t>(row0) * 128u;
        const uint4* w1p = (row0 + 1 < rows) ? (w0p + 128u) : w0p;
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            const uint4 w0 = w0p[c16];
            const uint4 w1 = w1p[c16];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < B) {
                    const uint4 xv = sx[t][c16];
                    const float xs = sxs[t][c16 >> 2];
                    a[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w0, xv)), xs, a[t]);
                    b[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w1, xv)), xs, b[t]);
                }
            }
        }
        const float rs0 = row_scales[row0];
        const float rs1 = (row0 + 1 < rows) ? row_scales[row0 + 1] : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]) * rs0;
                const float v1 = warp_sum(b[t]) * rs1;
                if (lane == 0) {
                    y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// 14c. GPU BF16 -> Planar Q8_64 Compact Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_bf16_to_q8_64(
    const uint32_t* __restrict__ w_bf16x2, // [vocab, cols / 2]
    uint32_t* __restrict__ w_q8_u32,       // [rows, cols / 4]
    float* __restrict__ w_sc64,            // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) {
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t pair = w_bf16x2[src_r * (cols >> 1) + g * 32 + lane];
    const float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
    const float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
    df2_quant_group(v0, v1, lane, w_q8_u32 + r * (cols >> 2), w_sc64 + r * (cols >> 6), g);
}

// 14d. GPU Row-Scaled Q8 -> Planar Q8_64 Compact Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_q8row_to_q8_64(
    const uint32_t* __restrict__ w_src_u32, // [vocab, cols / 4]
    const float* __restrict__ row_scales,   // [vocab]
    uint32_t* __restrict__ w_q8_u32,        // [rows, cols / 4]
    float* __restrict__ w_sc64,             // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) {
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    if (lane < 16) {
        w_q8_u32[r * (cols >> 2) + g * 16 + lane] = w_src_u32[src_r * (cols >> 2) + g * 16 + lane];
    }
    if (lane == 0) {
        w_sc64[r * (cols >> 6) + g] = row_scales[src_r];
    }
}

// 14e. High-Precision Persistent Q8_64 Compact Draft Head (`18x` lower quant noise than Q4_64!).
// Grid `<= ceil(rows / 16)`, Block `256` (`17.0 KiB` SMEM -> `2–3 CTAs/SM`, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_df2_q8_64_head(
    const uint4* __restrict__ w_i8,          // [rows_padded, 128]
    const float* __restrict__ w_sc64,        // [rows_padded, 32]
    const uint4* __restrict__ x_q8,          // [B, 128]
    const float* __restrict__ x_sc64,        // [B, 32]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 16,384 B
    __shared__ float sxs[8][kD / 64];        //  1,024 B
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        sx[i >> 7][i & 127] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * (kD / 64); i += 256) {
        sxs[i >> 5][i & 31] = x_sc64[i];
    }
    __syncthreads();

    const int tiles = (rows + 15) >> 4;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        if (row0 >= rows) break;
        const uint4* w0p = w_i8 + static_cast<size_t>(row0) * 128u;
        const uint4* w1p = (row0 + 1 < rows) ? (w0p + 128u) : w0p;
        const float* s0p = w_sc64 + static_cast<size_t>(row0) * 32u;
        const float* s1p = (row0 + 1 < rows) ? (s0p + 32u) : s0p;
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            const int g64 = c16 >> 2;
            const uint4 w0 = w0p[c16];
            const uint4 w1 = w1p[c16];
            const float ws0 = s0p[g64];
            const float ws1 = s1p[g64];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < B) {
                    const uint4 xv = sx[t][c16];
                    const float xs = sxs[t][g64];
                    a[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w0, xv)), ws0 * xs, a[t]);
                    b[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w1, xv)), ws1 * xs, b[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]);
                const float v1 = warp_sum(b[t]);
                if (lane == 0) {
                    y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// 15. INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Q4 MLP GEMM (`slice32 <= 32`, even).
// `4` warps x `16` weight rows x `8` tokens = `64` rows/CTA (`13.2 KiB` SMEM -> `4 CTAs/SM`, `0` K-loop CTA barriers!).
// Grid `(rows / 64, cols32 / slice32)`, Block `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_gemm_sk_q4(
    const uint4* __restrict__ w_q4,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice32) {
    __shared__ uint32_t sB[16][8][16];    // 8,192 B (`slice64 <= 16`)
    __shared__ uint32_t sA[4][16][16];    // 4,096 B
    __shared__ float sxs[8][16];          //   512 B
    __shared__ float sws[4][16];          //   256 B (`13,056 B` <= `64 KiB` carveout!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;            // 0..7
    const int tid4 = lane & 3;            // 0..3
    const int r_ld = lane >> 1;           // 0..15
    const int h_ld = lane & 1;            // 0..1
    const int ar = lane & 15;             // 0..15
    const int br = lane & 7;              // 0..7
    const int cols16 = cols >> 4, cols32 = cols >> 5, cols64 = cols >> 6;
    const int slice16 = slice32 * 2;
    const int slice64 = slice32 >> 1;
    const int c0_32 = blockIdx.y * slice32;
    const int c0_16 = c0_32 * 2;
    const int c0_64 = c0_32 >> 1;
    const int row_base = (blockIdx.x * 4 + warp) * 16;

    pdl_wait();
    for (int idx = tid; idx < 8 * slice16; idx += 128) {
        const int t = idx / slice16;
        const int j16 = idx - t * slice16;
        const int g = j16 >> 2;
        const int c4 = j16 & 3;
        *reinterpret_cast<uint4*>(&sB[g][t][(c4 ^ ((t >> 1) & 3)) * 4]) =
            x_q8[static_cast<size_t>(t) * cols16 + c0_16 + j16];
    }
    for (int idx = tid; idx < 8 * slice64; idx += 128) {
        const int t = idx / slice64;
        const int g = idx - t * slice64;
        sxs[t][g] = x_sc64[static_cast<size_t>(t) * cols64 + c0_64 + g];
    }
    __syncthreads();

    const uint4* w_ptr = w_q4 + static_cast<size_t>(row_base + r_ld) * cols32 + c0_32;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(row_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g = 0; g < slice64; ++g) {
        const uint4 q = w_ptr[g * 2 + h_ld];
        const uint4 u0 = make_uint4(
            (q.x & 0x0F0F0F0Fu) << 4, q.x & 0xF0F0F0F0u,
            (q.y & 0x0F0F0F0Fu) << 4, q.y & 0xF0F0F0F0u);
        const uint4 u1 = make_uint4(
            (q.z & 0x0F0F0F0Fu) << 4, q.z & 0xF0F0F0F0u,
            (q.w & 0x0F0F0F0Fu) << 4, q.w & 0xF0F0F0F0u);
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = u0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = u1;
        if (lane < 16) {
            sws[warp][lane] = ws_ptr[static_cast<size_t>(lane) * cols64 + g] * 0.0625f;
        }
        __syncwarp();

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ac4 = kk * 2 + (lane >> 4);
            const int bc4 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3, b0, b1;
            df2_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[warp][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            df2_ldmatrix_x2_b16(b0, b1, &sB[g][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
            df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        const float xs0 = sxs[t0][g];
        const float xs1 = sxs[t1][g];
        acc0 = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0);
        acc1 = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1);
        acc2 = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2);
        acc3 = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3);
        __syncwarp();
    }

    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.y) * 8 * rows;
    dst[static_cast<size_t>(t0) * rows + row_base + gid] = acc0;
    dst[static_cast<size_t>(t1) * rows + row_base + gid] = acc1;
    dst[static_cast<size_t>(t0) * rows + row_base + gid + 8] = acc2;
    dst[static_cast<size_t>(t1) * rows + row_base + gid + 8] = acc3;
}

// =================================================================================================
// Phase 13 (Issue #531): Batched Multi-Slot DFlash 2 Drafter (`C = 2..=32`, `1x` Weight Read!).
// =================================================================================================

// B1. Batched Block Init (`Grid = (8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_block_init_batch(
    const uint4* __restrict__ embed_bf16,
    const int32_t* __restrict__ anchors,  // [C]
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,         // [2048]
    float* __restrict__ x) {              // [C * 8, 2048]
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    float* out = x + (static_cast<size_t>(sl) * 8u + static_cast<size_t>(t)) * kD;
    if (t > 0 && use_cache) {
        reinterpret_cast<float4*>(out)[tid]       = reinterpret_cast<const float4*>(mask_row)[tid];
        reinterpret_cast<float4*>(out)[tid + 256] = reinterpret_cast<const float4*>(mask_row)[tid + 256];
        return;
    }
    const int tok = (t == 0) ? anchors[sl] : mask_tok;
    const uint4 w = embed_bf16[static_cast<size_t>(tok) * (kD / 8) + tid];
    const float4 a = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.y >> 16)));
    const float4 b = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.w >> 16)));
    reinterpret_cast<float4*>(out)[tid * 2 + 0] = a;
    reinterpret_cast<float4*>(out)[tid * 2 + 1] = b;
    if (sl == 0 && t == 1) {
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 0] = a;
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 1] = b;
    }
}

// B2. Batched Causal Pre-Conv -> Q8_64 (`Grid = (32, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_conv2_quant_batch(
    const float* __restrict__ z,          // [C * 8, 2048]
    const float* __restrict__ dyn,        // [ndyn][C * 8, 512]
    int32_t ndyn,
    int32_t C,
    const float* __restrict__ base,       // [4, 2048]
    uint32_t* __restrict__ xq,            // [C * 8, 512]
    float* __restrict__ xs) {             // [C * 8, 32]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int sl = static_cast<int>(blockIdx.y);
    const int gw = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int t = gw >> 5;
    const int c64 = gw & 31;
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t dyn_split = static_cast<size_t>(C) * 8u * kDf2Dyn;
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + static_cast<size_t>(s) * dyn_split + row * kDf2Dyn;
        d0 += dr[g];
        d1 += dr[kDf2Groups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + row * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + (row - 1u) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    df2_quant_group(v0, v1, lane, xq + row * (kD / 4), xs + row * (kD / 64), c64);
}

// B3. Batched Causal Post-Conv Residual (`Grid = (8, 8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_conv2_post_batch(
    const float* __restrict__ zp,         // [nsplit][C * 8, 2048]
    int32_t nsplit,
    const float* __restrict__ dyn,        // [ndyn][C * 8, 512]
    int32_t ndyn,
    int32_t C,
    const float* __restrict__ base,       // [4, 2048]
    float* __restrict__ x) {              // [C * 8, 2048]
    pdl_wait();
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int g = c >> 4;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t ss = static_cast<size_t>(C) * 8u * kD;
    const size_t dyn_split = static_cast<size_t>(C) * 8u * kDf2Dyn;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[static_cast<size_t>(s) * ss + row * kD + c];
        if (t > 0) z1 += zp[static_cast<size_t>(s) * ss + (row - 1u) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + static_cast<size_t>(s) * dyn_split + row * kDf2Dyn;
        d2 += dr[2 * kDf2Groups + g];
        d3 += dr[3 * kDf2Groups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[row * kD + c] += a;
}

// B4. Batched INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (`1x` weight read per 4 slots!).
// `Grid = (rows / 64, (C + 3) / 4, cols16 / slice16)`, `Block = 128`, `SMEM = 6,528 B` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_gemm_sk_batch(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,       // [C * 8, cols / 16]
    const float* __restrict__ x_sc64,     // [C * 8, cols / 64]
    float* __restrict__ part,             // [nsplit][C * 8, rows]
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off,
    int32_t C) {
    pdl_wait();
    __shared__ uint32_t sA[4][16][16];    // 4,096 B (4 warps x 16 weight rows x 64 B)
    __shared__ uint32_t sB[4][8][16];     // 2,048 B (up to 4 slots x 8 tokens x 64 B)
    __shared__ float sws[4][16];          //   256 B
    __shared__ float sxs[4][8];           //   128 B (`6,528 B` total SMEM!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_ld = lane >> 1;
    const int h_ld = lane & 1;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4, cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0 = static_cast<int>(blockIdx.y) * 4;
    const int nc = (C - c0 < 4) ? (C - c0) : 4;
    const int c0_16 = static_cast<int>(blockIdx.z) * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
    const int prow_base = (row_base / seg) * seg_stride + seg_off + (row_base % seg);

    const uint4* w_ptr = w_q8 + static_cast<size_t>(prow_base + r_ld) * cols16 + c0_16;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(prow_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < slice64; ++g) {
        const uint4 wv0 = w_ptr[g * 4 + h_ld * 2 + 0];
        const uint4 wv1 = w_ptr[g * 4 + h_ld * 2 + 1];
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = wv0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = wv1;
        if (lane < 16) {
            sws[warp][lane] = ws_ptr[static_cast<size_t>(lane) * cols64 + g];
        }
        // Cooperative load of up to 4 slots x 8 tokens x 64 B (`128` uint4s = `1` uint4/thread!)
        {
            const int u = tid >> 5;       // 0..3
            const int tok = (tid >> 2) & 7;
            const int c4 = tid & 3;
            if (u < nc) {
                const size_t xrow = static_cast<size_t>(c0 + u) * 8u + static_cast<size_t>(tok);
                *reinterpret_cast<uint4*>(&sB[u][tok][(c4 ^ ((tok >> 1) & 3)) * 4]) =
                    x_q8[xrow * cols16 + c0_16 + g * 4 + c4];
                if (c4 == 0) {
                    sxs[u][tok] = x_sc64[xrow * cols64 + c0_64 + g];
                }
            }
        }
        __syncthreads();

        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        {
            const int ac4_0 = 0 + (lane >> 4);
            const int ac4_1 = 2 + (lane >> 4);
            df2_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &sA[warp][ar][(ac4_0 ^ ((ar >> 1) & 3)) * 4]);
            df2_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &sA[warp][ar][(ac4_1 ^ ((ar >> 1) & 3)) * 4]);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < nc) {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t b0, b1;
                const int bc4_0 = 0 + ((lane >> 3) & 1);
                const int bc4_1 = 2 + ((lane >> 3) & 1);
                df2_ldmatrix_x2_b16(b0, b1, &sB[u][br][(bc4_0 ^ ((br >> 1) & 3)) * 4]);
                df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                df2_ldmatrix_x2_b16(b0, b1, &sB[u][br][(bc4_1 ^ ((br >> 1) & 3)) * 4]);
                df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                const float xs0 = sxs[u][t0];
                const float xs1 = sxs[u][t1];
                acc0[u] = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0[u]);
                acc1[u] = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1[u]);
                acc2[u] = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2[u]);
                acc3[u] = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3[u]);
            }
        }
        __syncthreads();
    }

    float* dst = part + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(C) * 8u * rows;
    for (int u = 0; u < nc; ++u) {
        const size_t base_r = static_cast<size_t>(c0 + u) * 8u;
        dst[(base_r + t0) * rows + row_base + gid] = acc0[u];
        dst[(base_r + t1) * rows + row_base + gid] = acc1[u];
        dst[(base_r + t0) * rows + row_base + gid + 8] = acc2[u];
        dst[(base_r + t1) * rows + row_base + gid + 8] = acc3[u];
    }
}

// B4b. Wide Batched INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (#929).
// 2-Column-Warp `CS=2 x NT=4` (`Block = 256`, `8` warps, `8` slots = `64` tokens/CTA, `2`-stage
// `cp.async.ca` double-buffered `sA`/`sB`/`sws`/`sxs`, `17,408 B` SMEM -> `3 CTAs/SM` in `64 KiB`,
// `REG: 75`, `STACK: 0`, `LOCAL: 0`, `0` odd-UR `LDGSTS`).
// Halves `grid.y` (`ceil(C / 8)`) & weight reads vs `q4_df2_gemm_sk_batch` with exact `0-ULP` parity.
extern "C" __global__ void __launch_bounds__(256, 3) q4_df2_gemm_sk_wide_batch(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off,
    int32_t C) {
    pdl_wait();
    __shared__ alignas(16) uint32_t sA[2][4][16][16];  //  8,192 B
    __shared__ alignas(16) uint32_t sB[2][8][8][16];   //  8,192 B
    __shared__ alignas(16) float sws[2][4][16];        //    512 B
    __shared__ alignas(16) float sxs[2][8][8];         //    512 B (`17,408 B` total SMEM!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int rw = warp >> 1;        // 0..3 (`16` weight rows/warp = `64` rows/CTA)
    const int cw = warp & 1;         // 0..1 (`4` slots/warp = `8` slots = `64` tokens/CTA)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4;
    const int cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0 = static_cast<int>(blockIdx.y) * 8;
    const int nc = (C - c0 < 8) ? (C - c0) : 8;
    const int c0_16 = static_cast<int>(blockIdx.z) * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + rw) * 16;

    const int a_row64 = tid >> 2;
    const int a_rw = a_row64 >> 4;
    const int a_r16 = a_row64 & 15;
    const int a_c4 = tid & 3;
    const int a_swz = (a_c4 ^ ((a_r16 >> 1) & 3)) * 4;
    const int a_grow = static_cast<int>(blockIdx.x) * 64 + a_row64;
    const int a_prow = (a_grow / seg) * seg_stride + seg_off + (a_grow % seg);
    const uint4* a_gptr = w_q8 + static_cast<size_t>(a_prow) * cols16 + c0_16 + a_c4;
    const float* as_gptr = w_sc64 + static_cast<size_t>(a_prow) * cols64 + c0_64;

    const int b_u = tid >> 5;
    const int b_tok = (tid >> 2) & 7;
    const int b_c4 = tid & 3;
    const int b_swz = (b_c4 ^ ((b_tok >> 1) & 3)) * 4;
    const bool b_valid = (b_u < nc);
    const size_t b_xrow = static_cast<size_t>(c0 + (b_valid ? b_u : 0)) * 8u + static_cast<size_t>(b_tok);
    const uint4* b_gptr = x_q8 + b_xrow * cols16 + c0_16 + b_c4;
    const float* bs_gptr = x_sc64 + b_xrow * cols64 + c0_64;

    auto issue_stage = [&](int st, int g) {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[st][a_rw][a_r16][a_swz]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa_addr), "l"(a_gptr + static_cast<size_t>(g) * 4u) : "memory");
        if (a_c4 == 0) {
            const uint32_t sws_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sws[st][a_rw][a_r16]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sws_addr), "l"(as_gptr + g) : "memory");
        }
        if (b_valid) {
            const uint32_t sb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[st][b_u][b_tok][b_swz]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sb_addr), "l"(b_gptr + static_cast<size_t>(g) * 4u) : "memory");
            if (b_c4 == 0) {
                const uint32_t sxs_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sxs[st][b_u][b_tok]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sxs_addr), "l"(bs_gptr + g) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    const int u_base = cw * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (slice64 > 0) {
        issue_stage(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    const int ac4_0 = 0 + (lane >> 4), ac4_1 = 2 + (lane >> 4);
    const int a_off0 = (ac4_0 ^ ((ar >> 1) & 3)) * 4;
    const int a_off1 = (ac4_1 ^ ((ar >> 1) & 3)) * 4;
    const int bc4_0 = 0 + ((lane >> 3) & 1), bc4_1 = 2 + ((lane >> 3) & 1);
    const int b_off0 = (bc4_0 ^ ((br >> 1) & 3)) * 4;
    const int b_off1 = (bc4_1 ^ ((br >> 1) & 3)) * 4;

    for (int g = 0; g < slice64; ++g) {
        const int st = g & 1;
        if (g + 1 < slice64) {
            issue_stage(st ^ 1, g + 1);
        }
        if (u_base < nc) {
            const float ws0 = sws[st][rw][gid];
            const float ws1 = sws[st][rw][gid + 8];
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            df2_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &sA[st][rw][ar][a_off0]);
            df2_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &sA[st][rw][ar][a_off1]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int u = u_base + k;
                if (u < nc) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    uint32_t b0, b1;
                    df2_ldmatrix_x2_b16(b0, b1, &sB[st][u][br][b_off0]);
                    df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                    df2_ldmatrix_x2_b16(b0, b1, &sB[st][u][br][b_off1]);
                    df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                    const float xs0 = sxs[st][u][t0];
                    const float xs1 = sxs[st][u][t1];
                    acc0[k] = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0[k]);
                    acc1[k] = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1[k]);
                    acc2[k] = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2[k]);
                    acc3[k] = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3[k]);
                }
            }
        }
        if (g + 1 < slice64) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    float* dst = part + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(C) * 8u * rows;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int u = u_base + k;
        if (u < nc) {
            const size_t base_r = static_cast<size_t>(c0 + u) * 8u;
            dst[(base_r + t0) * rows + row_base + gid] = acc0[k];
            dst[(base_r + t1) * rows + row_base + gid] = acc1[k];
            dst[(base_r + t0) * rows + row_base + gid + 8] = acc2[k];
            dst[(base_r + t1) * rows + row_base + gid + 8] = acc3[k];
        }
    }
}

// B5. Batched QK Prep + Ring Write (`Grid = (18, 8, C)`, `Block = 128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_qk_prep_batch(
    const float* __restrict__ qkv,            // [nsplit][C * 8, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    float* __restrict__ q_out,                // [C * 8, 2048]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [64] (for this layer)
    const float* __restrict__ inv_freq64,     // [64]
    int32_t cap,
    int64_t ring_layer_off_elems,             // layer offset in elems
    int64_t ring_seq_stride_elems,            // seq stride in elems
    void* __restrict__ k_ring_all,
    void* __restrict__ v_ring_all,
    int32_t kv_bf16,
    const int32_t* __restrict__ slot_metas) { // [C, 4]: [ring_seq, pos0, lo, hi]
    pdl_wait();
    __shared__ float smem_hd[128];
    const int hh = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);
    const int ring_seq = slot_metas[sl * 4 + 0];
    const int pos = slot_metas[sl * 4 + 1] + r;
    const size_t global_r = static_cast<size_t>(sl) * 8u + static_cast<size_t>(r);
    const float* row = qkv + global_r * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 2) {
        const int col = k_col + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kDf2Kv);
        const size_t cell = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                            static_cast<size_t>(ring_layer_off_elems) +
                            static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
        if (kv_bf16) {
            const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
            const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
            const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
            const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
            if ((d & 1) == 0) {
                static_cast<uint32_t*>(k_ring_all)[cell >> 1] = kp;
                static_cast<uint32_t*>(v_ring_all)[cell >> 1] = vp;
            }
        } else {
            static_cast<float*>(k_ring_all)[cell] = kr;
            static_cast<float*>(v_ring_all)[cell] = vr;
        }
    } else {
        const int col = (hh - 2) * 128 + d;
        q_out[global_r * kDf2Q + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
}

// B6. Batched Window Block Attention (`Grid = (16, 8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_attn_q8_batch(
    const float* __restrict__ q,              // [C * 8, 2048]
    const void* __restrict__ k_ring_all,
    const void* __restrict__ v_ring_all,
    int64_t ring_layer_off_elems,
    int64_t ring_seq_stride_elems,
    int32_t cap,
    uint32_t* __restrict__ xq,                // [C * 8, 512]
    float* __restrict__ xs,                   // [C * 8, 32]
    int32_t kv_bf16,
    int32_t is_causal,
    const int32_t* __restrict__ slot_metas) { // [C, 4]: [ring_seq, pos0, lo, hi]
    pdl_wait();
    constexpr int kW = leansonic::verified::kQ4Df2AttnWarps1501;
    __shared__ float smem_m[kW];
    __shared__ float smem_l[kW];
    __shared__ float smem_o[kW][128];
    __shared__ float smem_out[128];
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int ring_seq = slot_metas[sl * 4 + 0];
    const int lo = slot_metas[sl * 4 + 2];
    const int hi = slot_metas[sl * 4 + 3];
    const int kvh = h >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t global_r = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const float4 q4 = reinterpret_cast<const float4*>(q + global_r * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;
    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int hi_t = is_causal ? (hi - 7 + t) : hi;
    const size_t ring_base = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                             static_cast<size_t>(ring_layer_off_elems);
    for (int p = lo + warp; p < hi_t; p += kW) {
        const size_t cell = ring_base + static_cast<size_t>(p % cap) * kDf2Kv + kvh * 128;
        float4 k4, v4;
        if (kv_bf16) {
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring_all)[(cell >> 2) + lane];
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring_all)[(cell >> 2) + lane];
            k4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            v4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        } else {
            k4 = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring_all) + cell)[lane];
            v4 = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring_all) + cell)[lane];
        }
        const float dot = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = ptx_exp(m - m_new);
        const float pr = ptx_exp(dot - m_new);
        l = l * alpha + pr;
        m = m_new;
        o0 = o0 * alpha + pr * v4.x;
        o1 = o1 * alpha + pr * v4.y;
        o2 = o2 * alpha + pr * v4.z;
        o3 = o3 * alpha + pr * v4.w;
    }
    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    smem_o[warp][lane * 4 + 0] = o0;
    smem_o[warp][lane * 4 + 1] = o1;
    smem_o[warp][lane * 4 + 2] = o2;
    smem_o[warp][lane * 4 + 3] = o3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < kW; ++w) m_max = fmaxf(m_max, smem_m[w]);
        float den = 0.0f, num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kW; ++w) {
            const float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
            den += smem_l[w] * s;
            num += smem_o[w][threadIdx.x] * s;
        }
        smem_out[threadIdx.x] = num * ptx_rcp(fmaxf(den, 1e-20f));
    }
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + global_r * (kDf2Q / 4), xs + global_r * (kDf2Q / 64), h * 2 + warp);
    }
}

// B7. Batched SwiGLU -> Q8_64 (`Grid = (96, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_silu_quant_batch(
    const float* __restrict__ gu,         // [nsplit][C * 8, 2 * ff]
    int32_t nsplit,
    int32_t ff,
    int32_t C,
    uint32_t* __restrict__ xq,            // [C * 8, ff / 4]
    float* __restrict__ xs) {             // [C * 8, ff / 64]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int sl = static_cast<int>(blockIdx.y);
    const int groups = ff >> 6;
    const int gw = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int t = gw / groups;
    const int c64 = gw - t * groups;
    const int c = c64 * 64 + lane * 2;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t ss = static_cast<size_t>(C) * 8u * 2 * ff;
    float2 g = make_float2(0.0f, 0.0f), u = g;
    for (int s = 0; s < nsplit; ++s) {
        const float* rptr = gu + static_cast<size_t>(s) * ss + row * 2 * ff;
        const float2 gs = *reinterpret_cast<const float2*>(rptr + c);
        const float2 us = *reinterpret_cast<const float2*>(rptr + ff + c);
        g.x += gs.x; g.y += gs.y;
        u.x += us.x; u.y += us.y;
    }
    df2_quant_group((g.x * ptx_sigmoid(g.x)) * u.x, (g.y * ptx_sigmoid(g.y)) * u.y, lane,
                    xq + row * (ff >> 2), xs + row * groups, c64);
}

// B8. Batched Draft Head RMSNorm + Contiguous Pack (`Grid = (n_draft, C)`, `Block = 256`).
// Reads `x[(sl * 8 + 1 + j) * kD]`, writes contiguous row `out_r = sl * n_draft + j` into `xq/xs/xn_out`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_pack_draft_norm(
    const float* __restrict__ x,          // [C * 8, 2048]
    const float* __restrict__ w,          // [2048]
    uint32_t* __restrict__ xq,            // [C * n_draft, 512]
    float* __restrict__ xs,               // [C * n_draft, 32]
    float* __restrict__ xn_out,           // [C * n_draft, 2048]
    int32_t n_draft) {
    pdl_wait();
    __shared__ float red[8];
    const int j = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t in_r = static_cast<size_t>(sl) * 8u + 1u + static_cast<size_t>(j);
    const size_t out_r = static_cast<size_t>(sl) * static_cast<size_t>(n_draft) + static_cast<size_t>(j);
    const float* in = x + in_r * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        const float v = in[c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        const float2 p = *reinterpret_cast<const float2*>(in + c);
        const float n0 = p.x * scale * w[c];
        const float n1 = p.y * scale * w[c + 1];
        if (xn_out != nullptr) {
            *reinterpret_cast<float2*>(xn_out + out_r * kD + c) = make_float2(n0, n1);
        }
        df2_quant_group(n0, n1, lane, xq + out_r * (kD / 4), xs + out_r * (kD / 64), c64);
    }
}

// B9. Batched 5-Tap Gather + Q8_64 Quantization (`Grid = (20, C * 8, 1)`, `Block = 256`, Issue #651).
// `commit_metas[si * 4 + {0..3}] = [ring_seq, pos0, row_start, k_keep]`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_tap_quant_batch(
    const float* __restrict__ taps,          // [5, tap_cap, 2048]
    int64_t tap_stride,                      // `tap_cap * 2048`
    const int32_t* __restrict__ commit_metas,// [C, 4]
    uint32_t* __restrict__ xq,               // [C * 8, 10240 / 4 = 2560]
    float* __restrict__ xs) {                // [C * 8, 10240 / 64 = 160]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.y);
    const int si = r >> 3;
    const int t = r & 7;
    const int row_start = commit_metas[si * 4 + 2];
    const int k_keep = commit_metas[si * 4 + 3];
    const int c64 = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5); // 0..159
    const int k = c64 >> 5;
    const int c = (c64 & 31) * 64 + lane * 2;
    float2 v = make_float2(0.0f, 0.0f);
    if (t < k_keep) {
        v = *reinterpret_cast<const float2*>(
            taps + static_cast<size_t>(k) * tap_stride + static_cast<size_t>(row_start + t) * kD + c);
    }
    df2_quant_group(v.x, v.y, lane,
                    xq + static_cast<size_t>(r) * (kDf2Taps * kD / 4),
                    xs + static_cast<size_t>(r) * (kDf2Taps * kD / 64),
                    c64);
}

// B10. Batched 5-Layer KV Ring Commit (`Grid = (10, 8, C)`, `Block = 128`, Issue #651).
// Writes accepted `0..k_keep` K/V rows for all 5 DFlash 2 layers and all `C` slots in 1 launch.
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_qk_prep_commit_batch(
    const float* __restrict__ kv_all,        // [nsplit][C * 8, 5 * 512 = 2560]
    int32_t nsplit,
    int64_t split_stride,                    // C * 8 * 2560
    const uint32_t* __restrict__ k_norm_all, // [5, 64] BF16 pairs
    const float* __restrict__ inv_freq64,    // [64]
    int32_t cap,
    int64_t ring_layer_stride_elems,         // cap * 256
    int64_t ring_seq_stride_elems,           // 5 * cap * 256
    void* __restrict__ k_ring_all,
    void* __restrict__ v_ring_all,
    int32_t kv_bf16,
    const int32_t* __restrict__ commit_metas) { // [C, 4]: [ring_seq, pos0, row_start, k_keep]
    pdl_wait();
    pdl_trigger();
    const int si = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(blockIdx.y);
    const int k_keep = commit_metas[si * 4 + 3];
    if (t >= k_keep) return;

    __shared__ float smem_hd[128];
    const int blk = static_cast<int>(blockIdx.x); // 0..9 (5 layers x 2 KV heads)
    const int layer = blk >> 1;
    const int hh = blk & 1;
    const int d = static_cast<int>(threadIdx.x);
    const int ring_seq = commit_metas[si * 4 + 0];
    const int pos = commit_metas[si * 4 + 1] + t;

    const size_t global_r = static_cast<size_t>(si) * 8u + static_cast<size_t>(t);
    const int row_stride = 5 * 2 * kDf2Kv; // 2560 (5 layers x 2 * 256)
    const float* row = kv_all + global_r * static_cast<size_t>(row_stride);
    const int col_k = layer * (2 * kDf2Kv) + hh * 128 + d;
    const int col_v = col_k + kDf2Kv;
    float ks = 0.0f, vs = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const size_t off = static_cast<size_t>(s) * static_cast<size_t>(split_stride);
        ks += row[off + col_k];
        vs += row[off + col_v];
    }
    const float kr = head_norm_neox_rope128(
        ks, k_norm_all + static_cast<size_t>(layer) * 64u, inv_freq64, pos, smem_hd);
    const size_t cell = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                        static_cast<size_t>(layer) * static_cast<size_t>(ring_layer_stride_elems) +
                        static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
    if (kv_bf16) {
        const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
        const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vs));
        const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
        const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
        if ((d & 1) == 0) {
            static_cast<uint32_t*>(k_ring_all)[cell >> 1] = kp;
            static_cast<uint32_t*>(v_ring_all)[cell >> 1] = vp;
        }
    } else {
        static_cast<float*>(k_ring_all)[cell] = kr;
        static_cast<float*>(v_ring_all)[cell] = vs;
    }
}

} // namespace leansonic::qwen4_df2
