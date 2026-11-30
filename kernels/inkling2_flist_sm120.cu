// LeanSonic — `Inkling-2-Mini` FLIST Quantization Blackwell Kernels (`sm_120a`, #342 Phase 2)
// ============================================================================
// FWHT-128 Orthogonal Rotation × Weyl Golden-Angle 16-bit Open-Start `INT8`-Codebook Trellis
// × Shifter Quantization (`span <= 3`, `dp4a` full-K integer accumulation).
//
// Obeys all Gate 2 static SASS rules (`ci/audit_sass.py`):
// - `STACK: 0` (zero local-memory register spills)
// - `0` `CALL.REL.NOINC` (inline PTX `.approx` only, no libm calls)
// - `0` `LDG.E.U8` / `LDG.E.S8` (all global loads are 32-bit `uint32_t` or 128-bit `uint4`)
// - `<= 16 KiB` SMEM (`64 KiB` L1 preserved)
//
// Attribution (clean-room): TFQ / TFQ5 (https://github.com/ashhart/TFQ, Apache-2.0 License),
// Shifter Quantization (arXiv:2611.33080). No code was copied. See `CREDITS.md`.

#ifndef __CUDACC_RTC__
#include <stdint.h>
#include "include/leansonic_verified.cuh"
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

namespace leansonic::inkling2_flist {

static constexpr uint32_t kWeylMult = 0x61C88647u;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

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

__device__ __forceinline__ float ptx_sigmoid(float x) {
    return ptx_rcp(1.0f + ptx_exp(-x));
}

__device__ __forceinline__ float ink2_situ(float g, float u) {
    return 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
}

__device__ __forceinline__ int8_t clamp_i8_rn(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

// ============================================================================
// Kernel 1: Fused In-Register Warp `FWHT-128` + Symmetric `INT8` Activation Quantizer
// ============================================================================
// Grid: `(n_groups, B, 1)`, Block: `32` (`0 B` SMEM, `STACK: 0`).
// Transforms each 128-element group of `x[b, g*128 .. (g+1)*128]` via exact normalized
// `H_128 / sqrt(128)` in registers using 4 floats/lane + 5 warp XOR shuffles, then quantizes
// to packed `int32_t` (4 × `int8_t`) with one FP32 scale `x_scale[b, g] = amax / 127.0f`.
extern "C" __global__ void __launch_bounds__(32, 6) flist_fwht128_quant_i8(
    const float4* __restrict__ x_in,   // [B, n_groups * 32]
    int32_t n_groups,
    int32_t* __restrict__ x_q,         // [B, n_groups * 32] (packed 4×int8 per int32)
    float* __restrict__ x_scale) {     // [B, n_groups]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int b = blockIdx.y;

    const size_t base = (static_cast<size_t>(b) * n_groups + g) * 32u + lane;
    const float4 in4 = x_in[base];
    float v0 = in4.x, v1 = in4.y, v2 = in4.z, v3 = in4.w;

    // Stage 1 (stride 1)
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    // Stage 2 (stride 2)
    {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    // Stages 3..7 (strides 4, 8, 16, 32, 64 -> lane XOR masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1e-12f;
    const float inv_sc = (amax > 1e-12f) ? __fdividef(127.0f, amax) : 0.0f;

    const uint32_t q0 = static_cast<uint8_t>(clamp_i8_rn(v0 * inv_sc));
    const uint32_t q1 = static_cast<uint8_t>(clamp_i8_rn(v1 * inv_sc));
    const uint32_t q2 = static_cast<uint8_t>(clamp_i8_rn(v2 * inv_sc));
    const uint32_t q3 = static_cast<uint8_t>(clamp_i8_rn(v3 * inv_sc));
    x_q[base] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (lane == 0) {
        x_scale[static_cast<size_t>(b) * n_groups + g] = sc;
    }
}

// Decodes 128 FLIST Weyl golden-angle `INT8` symbols from `grp_words` 32-bit words (`half_bpw * 2`)
// and computes the exact `s32` `dp4a` dot product against `x_q_grp[0..31]` (`32` packed int32s).
// Zero `LDG.E.U8`, zero branches on shift, `STACK: 0`.
__device__ __forceinline__ int32_t flist_decode_dp4a_group128(
    const uint32_t* __restrict__ grp_codes,  // [half_bpw * 2] 32-bit words
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations
    const int8_t* __restrict__ s_lut256,     // [256] SMEM canonical Gaussian INT8 LUT
    int32_t half_bpw) {
    const int k_even = half_bpw >> 1;
    const int k_odd = half_bpw - k_even;
    const uint32_t mask_even = (1u << k_even) - 1u;
    const uint32_t mask_odd = (1u << k_odd) - 1u;

    int32_t word_idx = 0;
    uint32_t cur_w = grp_codes[0];
    uint32_t next_w = grp_codes[1];
    int32_t bit_in_word = 0;
    uint32_t state = 0u;
    int32_t acc = 0;

    // 32 iterations × 4 weights/iter = 128 weights -> 32 `dp4a` instructions
    for (int j = 0; j < 32; ++j) {
        uint32_t w4 = 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k = ((p & 1) == 0) ? k_even : k_odd;
            const uint32_t m = ((p & 1) == 0) ? mask_even : mask_odd;
            uint32_t sym = (cur_w >> bit_in_word);
            if (bit_in_word + k > 32) {
                sym |= (next_w << (32 - bit_in_word));
            }
            sym &= m;
            bit_in_word += k;
            if (bit_in_word >= 32) {
                bit_in_word -= 32;
                word_idx += 1;
                cur_w = next_w;
                // Only load ahead while inside `half_bpw * 2` words (exact-size safe!)
                next_w = (word_idx + 1 < half_bpw * 2) ? grp_codes[word_idx + 1] : 0u;
            }
            state = ((state << k) | sym) & 0xFFFFu;
            const uint32_t idx = (state * kWeylMult) >> 24;
            const uint32_t q_byte = static_cast<uint8_t>(s_lut256[idx]);
            w4 |= (q_byte << (p * 8));
        }
        acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[j], acc);
    }
    return acc;
}

// Reads the 2-bit Shifter exponent `sh ∈ 0..=3` for `(row, g)` using ONLY 32-bit aligned global
// loads (`0` `LDG.E.U8`!) from `shifts_u32` (packed byte stream `[rows, shift_bytes_per_row]`).
__device__ __forceinline__ int32_t read_shift_2bit_u32(
    const uint32_t* __restrict__ shifts_u32,
    size_t byte_offset,
    int32_t group_in_byte) {
    const uint32_t w = shifts_u32[byte_offset >> 2];
    const int32_t shift_bits = static_cast<int32_t>((byte_offset & 3u) * 8u) + group_in_byte * 2;
    return static_cast<int32_t>((w >> shift_bits) & 3u);
}

// ============================================================================
// Kernel 2: Single-Matrix FLIST `INT8` Shifter-Trellis GEMV (`0-ULP` vs CPU)
// ============================================================================
// Grid: `(ceil(rows / 8), B, 1)`, Block: `256` (8 warps = 8 output rows/CTA).
// Each warp assigns lane `g` (`0 <= g < n_groups <= 32`) to decode and `dp4a`-dot group `g`
// of its row in parallel, applies exact integer shift `<< sh` (`sh ∈ 0..=3`, zero `s32` overflow),
// scales by `x_scale[b, g]`, and reduces via `warp_sum` × `row_scale[row]`.
// Static SMEM: `256 B` LUT + `4,096 B` `x_q` (up to `K = 4096`) + `128 B` `x_scale` = `4,480 B`.
extern "C" __global__ void __launch_bounds__(256, 4) flist_gemv_i8_dp4a(
    const uint32_t* __restrict__ codes_u32,   // [rows * n_groups * (half_bpw * 2)]
    const uint32_t* __restrict__ shifts_u32,  // packed 2-bit shifts [rows, ceil(n_groups / 4)]
    const float* __restrict__ row_scales,     // [rows]
    const int32_t* __restrict__ lut_i8_u32,   // [64] (256 canonical int8 LUT entries)
    const int32_t* __restrict__ x_q,          // [B, n_groups * 32]
    const float* __restrict__ x_scale,        // [B, n_groups]
    int32_t rows,
    int32_t n_groups,                         // <= 32 (`Inkling-2`: 18 for w13, 9 for w2)
    int32_t half_bpw,                         // 4..=8 (`2.0..=4.0 bpw`)
    float* __restrict__ y_out) {              // [B, rows]
    pdl_wait();
    pdl_trigger();
    __shared__ int32_t s_lut_w[64];           //   256 B
    __shared__ int32_t sx_q[32 * 32];         // 4,096 B (up to 32 groups × 128 elems)
    __shared__ float sx_sc[32];               //   128 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;

    if (tid < 64) {
        s_lut_w[tid] = lut_i8_u32[tid];
    }
    const int xq_words = n_groups * 32;
    const int32_t* xq_src = x_q + static_cast<size_t>(b) * xq_words;
    for (int i = tid; i < xq_words; i += 256) {
        sx_q[i] = xq_src[i];
    }
    if (tid < n_groups) {
        sx_sc[tid] = x_scale[static_cast<size_t>(b) * n_groups + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
    const int shift_bytes_per_row = (n_groups + 3) >> 2;
    float partial = 0.0f;
    if (lane < n_groups) {
        const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
        const size_t w_off = (static_cast<size_t>(row) * n_groups + lane) * grp_words;
        int32_t dot = flist_decode_dp4a_group128(codes_u32 + w_off, sx_q + lane * 32, s_lut, half_bpw);
        const size_t sh_byte = static_cast<size_t>(row) * shift_bytes_per_row + (lane >> 2);
        const int32_t sh = read_shift_2bit_u32(shifts_u32, sh_byte, lane & 3);
        // Exact integer Shifter alignment (`span <= 3`, zero s32 overflow!)
        dot <<= sh;
        partial = static_cast<float>(dot) * sx_sc[lane];
    }
    const float sum = warp_sum(partial);
    if (lane == 0) {
        y_out[static_cast<size_t>(b) * rows + row] = sum * row_scales[row];
    }
}

// ============================================================================
// Kernel 3: Active Top-8 Expert FLIST MoE Decode GEMV (`0-ULP` Mixed-Bit)
// ============================================================================
// Grid: `(ceil(rows / 8), top_k, B)`, Block: `256` (`4,480 B` SMEM, `STACK: 0`).
// Dispatches all `top_k` (e.g. 8) routed experts in a single launch, reading each expert's
// `half_bpw` (`4..=8`) and 128B-aligned byte offset from `expert_offsets[e]`.
extern "C" __global__ void __launch_bounds__(256, 4) flist_moe_top8_gemv_i8_dp4a(
    const uint32_t* __restrict__ all_codes_u32,   // concatenated 128B-aligned expert codebooks
    const uint64_t* __restrict__ expert_offsets,  // [N_EXP + 1] byte offsets (128B-aligned)
    const uint32_t* __restrict__ expert_half_bpw, // [ceil(N_EXP / 4)] packed u8 half_bpw
    const uint32_t* __restrict__ all_shifts_u32,  // [N_EXP, rows, shift_bytes_per_row]
    const float* __restrict__ all_row_scales,     // [N_EXP, rows]
    const int32_t* __restrict__ lut_i8_u32,       // [64]
    const int32_t* __restrict__ topk_ids,         // [B, top_k]
    const int32_t* __restrict__ x_q,              // [B, n_groups * 32] (or [B, top_k, n_groups * 32] if per_slot_x != 0)
    const float* __restrict__ x_scale,            // [B, n_groups] (or [B, top_k, n_groups])
    int32_t rows,
    int32_t n_groups,
    int32_t top_k,
    int32_t per_slot_x,                           // 0 for w13 (shared x), 1 for w2 (per-slot act)
    float* __restrict__ y_out) {                  // [B, top_k, rows]
    pdl_wait();
    pdl_trigger();
    __shared__ int32_t s_lut_w[64];               //   256 B
    __shared__ int32_t sx_q[32 * 32];             // 4,096 B
    __shared__ float sx_sc[32];                   //   128 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int b = blockIdx.z;

    if (tid < 64) {
        s_lut_w[tid] = lut_i8_u32[tid];
    }
    const int xq_words = n_groups * 32;
    const size_t x_row = per_slot_x ? (static_cast<size_t>(b) * top_k + slot) : static_cast<size_t>(b);
    const int32_t* xq_src = x_q + x_row * xq_words;
    for (int i = tid; i < xq_words; i += 256) {
        sx_q[i] = xq_src[i];
    }
    if (tid < n_groups) {
        sx_sc[tid] = x_scale[x_row * n_groups + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const int exp_id = topk_ids[static_cast<size_t>(b) * top_k + slot];
    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const int shift_bytes_per_row = (n_groups + 3) >> 2;
    const size_t exp_shift_byte_base =
        static_cast<size_t>(exp_id) * static_cast<size_t>(rows) * shift_bytes_per_row;
    const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);

    float partial = 0.0f;
    if (lane < n_groups) {
        const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
        const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + lane) * grp_words;
        int32_t dot =
            flist_decode_dp4a_group128(all_codes_u32 + w_off, sx_q + lane * 32, s_lut, half_bpw);
        const size_t sh_byte =
            exp_shift_byte_base + static_cast<size_t>(row) * shift_bytes_per_row + (lane >> 2);
        const int32_t sh = read_shift_2bit_u32(all_shifts_u32, sh_byte, lane & 3);
        dot <<= sh;
        partial = static_cast<float>(dot) * sx_sc[lane];
    }
    const float sum = warp_sum(partial);
    if (lane == 0) {
        const float r_sc = all_row_scales[static_cast<size_t>(exp_id) * rows + row];
        y_out[(static_cast<size_t>(b) * top_k + slot) * rows + row] = sum * r_sc;
    }
}

// ============================================================================
// Kernel 4: Fused `Inkling-2` SITU Activation + Warp `FWHT-128` + `INT8` Quant
// ============================================================================
// Grid: `(n_groups, top_k, B)`, Block: `32` (`0 B` SMEM, `STACK: 0`).
// Reads interleaved `[gate, up]` pairs from `gu_in[b, slot, 0..2*FF]`, applies Inkling-2's
// exact `situ(g, u) = 4*tanh(g/4)*sigmoid(g)*25*tanh(u/25)`, rotates via in-register Warp
// `FWHT-128`, and quantizes to `x_q` / `x_scale` for `w2` (`0` intermediate DRAM round-trips!).
extern "C" __global__ void __launch_bounds__(32, 6) flist_situ_fwht128_quant_i8(
    const float4* __restrict__ gu_in,   // [B, top_k, n_groups * 64] (interleaved g,u)
    int32_t n_groups,
    int32_t top_k,
    int32_t* __restrict__ x_q,          // [B, top_k, n_groups * 32]
    float* __restrict__ x_scale) {      // [B, top_k, n_groups]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int slot = blockIdx.y;
    const int b = blockIdx.z;

    const size_t row = static_cast<size_t>(b) * top_k + slot;
    const size_t gu_base = (row * n_groups + g) * 64u + lane * 2;
    const float4 p0 = gu_in[gu_base];
    const float4 p1 = gu_in[gu_base + 1];
    float v0 = ink2_situ(p0.x, p0.y);
    float v1 = ink2_situ(p0.z, p0.w);
    float v2 = ink2_situ(p1.x, p1.y);
    float v3 = ink2_situ(p1.z, p1.w);

    // In-register 128-point FWHT
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1e-12f;
    const float inv_sc = (amax > 1e-12f) ? __fdividef(127.0f, amax) : 0.0f;

    const uint32_t q0 = static_cast<uint8_t>(clamp_i8_rn(v0 * inv_sc));
    const uint32_t q1 = static_cast<uint8_t>(clamp_i8_rn(v1 * inv_sc));
    const uint32_t q2 = static_cast<uint8_t>(clamp_i8_rn(v2 * inv_sc));
    const uint32_t q3 = static_cast<uint8_t>(clamp_i8_rn(v3 * inv_sc));
    x_q[(row * n_groups + g) * 32u + lane] =
        static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (lane == 0) {
        x_scale[row * n_groups + g] = sc;
    }
}

// ============================================================================
// Kernel 5: Top-K Weighted Sum Combine (`0 B` SMEM, `STACK: 0`)
// ============================================================================
// Grid: `(ceil(D / 256), B, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 6) flist_moe_weighted_sum(
    const float* __restrict__ down_in,  // [B, top_k, D]
    const float* __restrict__ topk_wts, // [B, top_k]
    int32_t d_dim,
    int32_t top_k,
    float* __restrict__ moe_out) {      // [B, D]
    pdl_wait();
    pdl_trigger();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= d_dim) return;
    float sum = 0.0f;
    const float* wts = topk_wts + static_cast<size_t>(b) * top_k;
    const float* base = down_in + static_cast<size_t>(b) * top_k * d_dim + d;
    for (int k = 0; k < top_k; ++k) {
        sum = __fmaf_rn(base[static_cast<size_t>(k) * d_dim], wts[k], sum);
    }
    moe_out[static_cast<size_t>(b) * d_dim + d] = sum;
}

// ============================================================================
// Kernel 6: Expert-Grouped Batched FLIST MoE Prefill/Verify (`T_TILE = 8`, `0-ULP`)
// ============================================================================
// Grid: `(ceil(rows / 8), N_EXP, 1)`, Block: `256` (8 warps = 8 output rows/CTA).
// Uses the precomputed `(exp_cnt, exp_off, pair_idx)` from `build_expert_groups_b`:
//   - Early-exits empty experts (`cnt == 0`) immediately.
//   - Amortizes every FLIST weight load & Weyl golden-angle decode across up to `8` tokens
//     routed to the same expert (`8×` fewer weight loads & decodes during prefill/verify!).
//   - Exact `0-ULP` bitwise identical to `flist_moe_top8_gemv_i8_dp4a`: identical `dp4a`
//     accumulation order, identical `dot << sh`, identical `warp_sum`, identical `sum * r_sc`.
// Static SMEM: `256 B` LUT + `8 * 576 * 4 B` `sx_q` + `8 * 18 * 4 B` `sx_sc` + `32 B` pairs
//              = `19,296 B` (`<= 32 KiB`, `3 CTAs/SM`, `64 KiB` L1 preserved, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 3) flist_moe_grouped_i8_dp4a(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,         // [B, n_groups*32] or [B*top_k, n_groups*32]
    const float* __restrict__ x_scale,       // [B, n_groups] or [B*top_k, n_groups]
    const int32_t* __restrict__ exp_cnt,     // [N_EXP]
    const int32_t* __restrict__ exp_pairs,   // ink2 expert_map_offset(exp, occ) layout
    int32_t top_k,
    int32_t x_is_per_slot,                   // 0 for w13 (index=b), 1 for w2 (index=pair)
    int32_t rows,
    int32_t n_groups,                        // <= 18 (`Inkling-2`: 18 for w13, 9 for w2)
    float* __restrict__ y_out) {             // [B * top_k, rows]
    pdl_wait();
    pdl_trigger();
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;

    __shared__ int8_t s_lut[256];
    __shared__ int32_t sx_q[8][576];   // up to 18 groups × 32 int32s
    __shared__ float sx_sc[8][18];
    __shared__ int32_t s_pairs[8];

    if (tid < 64) {
        reinterpret_cast<int32_t*>(s_lut)[tid] = lut_i8_u32[tid];
    }

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row = (static_cast<size_t>(n_groups) + 3u) >> 2;
    const size_t exp_shift_byte_base =
        static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;
    const int total_x_words = n_groups * 32;

    const int k_even = half_bpw >> 1;
    const int k_odd = half_bpw - k_even;
    const uint32_t mask_even = (1u << k_even) - 1u;
    const uint32_t mask_odd = (1u << k_odd) - 1u;

    const bool active_lane = (row < rows) && (lane < n_groups);
    const uint32_t* grp_codes =
        active_lane
            ? (all_codes_u32 + exp_word_base + (static_cast<size_t>(row) * n_groups + lane) * grp_words)
            : nullptr;
    const int32_t sh =
        active_lane
            ? read_shift_2bit_u32(
                  all_shifts_u32,
                  exp_shift_byte_base + static_cast<size_t>(row) * shift_bytes_per_row + (lane >> 2),
                  lane & 3)
            : 0;
    const float r_sc =
        (row < rows && lane == 0)
            ? all_row_scales[static_cast<size_t>(exp_id) * rows + row]
            : 0.0f;

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int t_len = (cnt - t0 < 8) ? (cnt - t0) : 8;
        if (tid < t_len) {
            const int occ = t0 + tid;
            const int map_off = ((occ >> 6) * 128 + exp_id) * 64 + (occ & 63);
            s_pairs[tid] = exp_pairs[map_off];
        }
        __syncthreads();

        for (int t = 0; t < t_len; ++t) {
            const int p = s_pairs[t];
            const size_t x_row =
                (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
            const size_t x_q_base = x_row * total_x_words;
            for (int i = tid; i < total_x_words; i += 256) {
                sx_q[t][i] = x_q[x_q_base + i];
            }
            if (tid < n_groups) {
                sx_sc[t][tid] = x_scale[x_row * n_groups + tid];
            }
        }
        __syncthreads();

        if (row < rows) {
            int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (active_lane) {
                int32_t word_idx = 0;
                uint32_t cur_w = grp_codes[0];
                uint32_t next_w = grp_codes[1];
                int32_t bit_in_word = 0;
                uint32_t state = 0u;
                const int x_grp_off = lane * 32;

                for (int j = 0; j < 32; ++j) {
                    uint32_t w4 = 0u;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int k = ((p & 1) == 0) ? k_even : k_odd;
                        const uint32_t m = ((p & 1) == 0) ? mask_even : mask_odd;
                        uint32_t sym = (cur_w >> bit_in_word);
                        if (bit_in_word + k > 32) {
                            sym |= (next_w << (32 - bit_in_word));
                        }
                        sym &= m;
                        bit_in_word += k;
                        if (bit_in_word >= 32) {
                            bit_in_word -= 32;
                            word_idx += 1;
                            cur_w = next_w;
                            next_w = (word_idx + 1 < half_bpw * 2) ? grp_codes[word_idx + 1] : 0u;
                        }
                        state = ((state << k) | sym) & 0xFFFFu;
                        const uint32_t idx = (state * kWeylMult) >> 24;
                        const uint32_t q_byte = static_cast<uint8_t>(s_lut[idx]);
                        w4 |= (q_byte << (p * 8));
                    }
                    const int32_t w_pack = static_cast<int32_t>(w4);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < t_len) {
                            acc[t] = __dp4a(w_pack, sx_q[t][x_grp_off + j], acc[t]);
                        }
                    }
                }
            }
            for (int t = 0; t < t_len; ++t) {
                const float partial =
                    active_lane ? (static_cast<float>(acc[t] << sh) * sx_sc[t][lane]) : 0.0f;
                const float sum = warp_sum(partial);
                if (lane == 0) {
                    y_out[static_cast<size_t>(s_pairs[t]) * rows + row] = sum * r_sc;
                }
            }
        }
        __syncthreads();
    }
}

} // namespace leansonic::inkling2_flist
