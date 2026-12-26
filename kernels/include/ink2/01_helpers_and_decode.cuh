// LeanSonic — Full-GPU `Inkling-2-Mini` (`sm_120`) Kernel Suite (`inkling2_sm120.cu`)
// ============================================================================
// Executes ALL 24 physical layers (`48` scheduled visits: `0..19` NVFP4 MoE +
// `20..23` MXFP8 MoE, depthwise attention residuals, loop core controllers,
// 4-tap static/dynamic short-convs, L2 clips, log-scaled global attention, and
// 1024-extent relative-bias + sink GQA) 100% on NVIDIA Blackwell GPUs.
//
// Obeys all Gate 2 static SASS rules (`ci/audit_sass.py`):
//   - `STACK: 0` (zero local-memory spills)
//   - Zero `CALL.REL.NOINC` (inline PTX `tanh.approx.f32`, `ex2.approx.ftz.f32`)
//   - Zero 8-bit scalar `LDG.E.[U/S]8` (all byte/nibble tables read as 32/64/128-bit words)
//
// Clean-room design note (Issue #316): Decode/Verify MoE `L1::no_allocate` + `L2::evict_first`
// streaming weight cache hints, `Pre-pdl_wait` immutable weight prefetch ordering, and zero-atomic
// `M = 1..8` fused `W2 + Top-8 + short_conv4` verify epilogue draw inspiration from
// `Alexintosh/Frankengine` (Apache-2.0 License); see `CREDITS.md`.
// Clean-room design note (Issue #325): Single-KV-sweep `B = 2..8` speculative-verify global GQA
// attention (`cp.async` 1x KV staging + warp-register online softmax, `2 CTAs/SM`, `0-ULP` solo
// parity) draws inspiration from `ashhart/TensorFold` (Apache-2.0 License); see `CREDITS.md`.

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
#include "include/common/rope_dekker.cuh"
#include "include/common/rmsnorm_common.cuh"

namespace leansonic::inkling2 {

static constexpr int kD = leansonic::verified::kInk2D1520;
[[maybe_unused]] static constexpr int kHead = leansonic::verified::kInk2Head1520;
[[maybe_unused]] static constexpr int kKv = leansonic::verified::kInk2Kv1520;
static constexpr int kHd = leansonic::verified::kInk2Hd1520;
static constexpr int kRel = leansonic::verified::kInk2Rel1520;
static constexpr int kExtent = leansonic::verified::kInk2Extent1520;
[[maybe_unused]] static constexpr int kExp = leansonic::verified::kInk2Exp1520;
static constexpr int kTopK = leansonic::verified::kInk2TopK1520;
static constexpr int kFf = leansonic::verified::kInk2Ff1520;
[[maybe_unused]] static constexpr int kRank = leansonic::verified::kInk2Rank1520;
static constexpr int kVocab = leansonic::verified::kInk2Vocab1520;

__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp(float x) {
    float y;
    // exp(x) = 2^(x * log2(e))
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float ptx_ln(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y * 0.6931471805599453f;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sqrt(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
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

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float v) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    float v;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(v) : "h"(h));
    return v;
}

// PDL contract (#152 P0-B): every `extern "C"` kernel below executes `pdl_wait()` before its
// first access to global memory that a preceding kernel may write (reads of constant weights
// may come first).  The host therefore launches *every* kernel with programmatic stream
// serialization when the cubin exports `ink2_pdl_all_marker`, hiding the launch gap between
// dependent kernels in the verify, drafter and prefill paths as well as single-sequence decode.
// `crates/leansonic-core` has a unit test that rejects a kernel without `pdl_wait()`.
//
// The speculative-verify and drafter kernels also call `pdl_trigger()` right after the wait, so
// their successor becomes resident early and loads its constant weights before its own wait
// (`ink2_q8_dp4a_gemm_b8_fast`, `ink2_bf16_gemv_router_b`, `ctrl_down_rows`).  Kernels shared
// with prefill, C=64 rounds and single-sequence decode keep their existing trigger points: an
// early trigger there measured 1-2% slower.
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

// Exported only so the host can tell that this cubin honours the PDL contract above.
extern "C" __global__ void ink2_pdl_all_marker() {
    pdl_wait();
}

// Breaks `ptxas` parameter-space provenance (`c[0x0][...]`) on mutable input pointers after `pdl_wait()`,
// guaranteeing (1) coherent `LDG.E` instead of non-coherent `LDG.E.CONSTANT`, and (2) strict SSA ordering
// after `ACQBULK` (`griddepcontrol.wait;`) so mutable loads are never hoisted into the PDL overlap window.
template <typename T>
__device__ __forceinline__ const T* pdl_in(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

template <typename T>
__device__ __forceinline__ T* pdl_in_mut(T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

__device__ __forceinline__ int32_t ld_ca_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

// Streaming L2 `evict_first` cache policy + `L1::no_allocate` vector loads (`Issue #316`):
// 1. Prevents ~570 MiB/step of single-use routed expert weights from evicting activations,
//    SWA KV rings, and constant tables out of Blackwell's L1 and 32-48 MiB L2 caches.
// 2. Uses `asm volatile` so `ptxas` cannot sink pre-`pdl_wait()` weight loads past `ACQBULK`
//    (`griddepcontrol.wait;`), guaranteeing true hardware PDL overlap during `moe_up`'s tail.
__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_stream_ef_u128(const uint4* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(policy)
        : "memory");
    return v;
#else
    (void)policy;
    return *p;
#endif
}

__device__ __forceinline__ uint2 ld_stream_ef_u64(const uint2* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(p), "l"(policy)
        : "memory");
    return v;
#else
    (void)policy;
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_nc_ef_u32(const uint32_t* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile(
        "ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(p), "l"(policy));
    return v;
#else
    (void)policy;
    return *p;
#endif
}

template <class Weight>
__device__ __forceinline__ Weight ld_stream_ef_weight(const Weight* p, uint64_t policy) {
    if constexpr (sizeof(Weight) == sizeof(uint2)) {
        return ld_stream_ef_u64(p, policy);
    } else {
        return ld_stream_ef_u128(p, policy);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

// ----------------------------------------------------------------------------
// Opt-in INT8 KV for Full-attention (global) layers (`LEANSONIC_KV=int8`, #14 / T011).
// A row holds `8 x 128` int8 values (1,024 B) plus one FP32 absmax scale per
// (row, KV head) in a separate `[kv_cap, 8]` array. `scale == nullptr` selects the
// original FP16 layout, so FP16 numerics are unchanged bit-for-bit.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void kv_load4(
    const uint16_t* __restrict__ cache, const float* __restrict__ scale,
    int row, int kvh, int lane, float& x0, float& x1, float& x2, float& x3) {
    if (scale == nullptr) {
        const uint64_t w = reinterpret_cast<const uint64_t*>(
            cache + static_cast<size_t>(row) * 1024u + kvh * 128)[lane];
        x0 = fp16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
        x1 = fp16_bits_to_f32(static_cast<uint16_t>((w >> 16) & 0xFFFFu));
        x2 = fp16_bits_to_f32(static_cast<uint16_t>((w >> 32) & 0xFFFFu));
        x3 = fp16_bits_to_f32(static_cast<uint16_t>((w >> 48) & 0xFFFFu));
    } else {
        const uint32_t w = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const int8_t*>(cache) + static_cast<size_t>(row) * 1024u + kvh * 128)[lane];
        const float sc = scale[static_cast<size_t>(row) * 8u + kvh];
        x0 = __fmul_rn(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), sc);
        x1 = __fmul_rn(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), sc);
        x2 = __fmul_rn(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), sc);
        x3 = __fmul_rn(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), sc);
    }
}

// Compile-time KV format for kernels instantiated per format (keeps FP16 register use unchanged).
template <bool kInt8>
__device__ __forceinline__ void kv_load4_t(
    const uint16_t* __restrict__ cache, const float* __restrict__ scale,
    int row, int kvh, int lane, float& x0, float& x1, float& x2, float& x3) {
    kv_load4(cache, kInt8 ? scale : nullptr, row, kvh, lane, x0, x1, x2, x3);
}

// Raw INT8 KV word (4 values) + its per-row/head scale, for software-pipelined loops.
__device__ __forceinline__ void kv_raw_i8(
    const uint16_t* __restrict__ cache, const float* __restrict__ scale,
    int row, int kvh, int lane, uint32_t& w, float& sc) {
    w = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const int8_t*>(cache) + static_cast<size_t>(row) * 1024u + kvh * 128)[lane];
    sc = scale[static_cast<size_t>(row) * 8u + kvh];
}

// Raw FP16 KV word (4 values) and its unpacking, matching `kv_load4`'s FP16 branch.
__device__ __forceinline__ uint64_t kv_raw_f16(
    const uint16_t* __restrict__ cache, int row, int kvh, int lane) {
    return reinterpret_cast<const uint64_t*>(
        cache + static_cast<size_t>(row) * 1024u + kvh * 128)[lane];
}

__device__ __forceinline__ void kv_unpack_f16(
    uint64_t w, float& x0, float& x1, float& x2, float& x3) {
    x0 = fp16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
    x1 = fp16_bits_to_f32(static_cast<uint16_t>((w >> 16) & 0xFFFFu));
    x2 = fp16_bits_to_f32(static_cast<uint16_t>((w >> 32) & 0xFFFFu));
    x3 = fp16_bits_to_f32(static_cast<uint16_t>((w >> 48) & 0xFFFFu));
}

// Same dequantization as `kv_load4` (INT8 branch).
__device__ __forceinline__ void kv_dequant_i8(
    uint32_t w, float sc, float& x0, float& x1, float& x2, float& x3) {
    x0 = __fmul_rn(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), sc);
    x1 = __fmul_rn(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), sc);
    x2 = __fmul_rn(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), sc);
    x3 = __fmul_rn(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), sc);
}

__device__ __forceinline__ uint32_t kv_q8(float x, float inv) {
    int q = __float2int_rn(__fmul_rn(x, inv));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    return static_cast<uint32_t>(q) & 0xFFu;
}

// Whole warp stores one KV head row (4 values per lane).
__device__ __forceinline__ void kv_store4(
    uint16_t* __restrict__ cache, float* __restrict__ scale,
    int row, int kvh, int lane, float x0, float x1, float x2, float x3) {
    if (scale == nullptr) {
        uint16_t* dst = cache + static_cast<size_t>(row) * 1024u + kvh * 128;
        dst[lane * 4] = f32_to_fp16_bits(x0);
        dst[lane * 4 + 1] = f32_to_fp16_bits(x1);
        dst[lane * 4 + 2] = f32_to_fp16_bits(x2);
        dst[lane * 4 + 3] = f32_to_fp16_bits(x3);
    } else {
        float a = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, m));
        // `rcp.approx` (deterministic, no IEEE-division subroutine call in the hot path).
        const float inv = (a > 0.0f) ? __fmul_rn(127.0f, ptx_rcp(a)) : 0.0f;
        const uint32_t packed = kv_q8(x0, inv) | (kv_q8(x1, inv) << 8) |
                                (kv_q8(x2, inv) << 16) | (kv_q8(x3, inv) << 24);
        reinterpret_cast<uint32_t*>(
            reinterpret_cast<int8_t*>(cache) + static_cast<size_t>(row) * 1024u + kvh * 128)[lane] = packed;
        if (lane == 0) scale[static_cast<size_t>(row) * 8u + kvh] = __fmul_rn(a, 1.0f / 127.0f);
    }
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint32_t b) {
    uint32_t mag = (b & 0x7Fu) << 20;
    uint32_t sgn = (b & 0x80u) << 24;
    return __uint_as_float(mag | sgn) * __uint_as_float(247u << 23);
}

// Verified `__byte_perm` LUT (`LeanSonic.Proofs.e2m1_all_16_codes_exact`):
// Decodes 4 contiguous 4-bit `E2M1` nibbles in `nibbles_lo16` (`bits 15..0`) into
// 4 packed signed `int8` values (`2 * E2M1`) in bytes `0..3`!
__device__ __forceinline__ uint32_t decode_4x_e2m1_nibbles16_to_2x_s8(uint32_t nibbles_lo16) {
    uint32_t sel = nibbles_lo16 & 0x7777u;
    uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    // Byte i selects pos[i] or neg[i]. Each nibble's sign becomes bit 2
    // of its permutation selector; the low two bits identify the byte.
    const uint32_t select_sign = ((nibbles_lo16 >> 1) & 0x4444u) | 0x3210u;
    return __byte_perm(pos, neg, select_sign);
}

} // namespace leansonic::inkling2

using namespace leansonic::inkling2;

// ----------------------------------------------------------------------------
// 1. Token Embedding Lookup (from BF16 row) + RMSNorm (`[D = 2304]`)
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_embed_rmsnorm(
    const uint32_t* __restrict__ embed_bf16_pairs, // [vocab_padded, D / 2]
    const uint32_t* __restrict__ norm_bf16_pairs,  // [D / 2]
    const int32_t* __restrict__ token_buf_ptr,
    const int32_t* __restrict__ pos_idx_ptr,       // used when `use_pos_idx == 1`
    int32_t use_pos_idx,
    float* __restrict__ out_x) {
    __shared__ float smem_red[8];
    const int tid = threadIdx.x; // 256 threads
    uint32_t nw_reg[5];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        nw_reg[t] = norm_bf16_pairs[tid + t * 256];
    }
    nw_reg[4] = (tid < 128) ? norm_bf16_pairs[tid + 1024] : 0u;

    pdl_wait();
    pdl_trigger();

    token_buf_ptr = pdl_in(token_buf_ptr);
    pos_idx_ptr = pdl_in(pos_idx_ptr);
    const int32_t token_id = use_pos_idx ? token_buf_ptr[*pos_idx_ptr] : token_buf_ptr[0];
    const uint32_t* row = embed_bf16_pairs + static_cast<size_t>(token_id) * (kD / 2);

    float v0_reg[5], v1_reg[5];
    float sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t pair = row[tid + t * 256];
        float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
        float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        v0_reg[t] = v0;
        v1_reg[t] = v1;
        sq = __fadd_rn(sq, __fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
    }
    if (tid < 128) {
        uint32_t pair = row[tid + 1024];
        float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
        float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        v0_reg[4] = v0;
        v1_reg[4] = v1;
        sq = __fadd_rn(sq, __fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
    } else {
        v0_reg[4] = 0.0f;
        v1_reg[4] = 0.0f;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem_red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float scale = smem_red[0];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int idx = tid + t * 256;
        out_x[idx * 2] = __fmul_rn(v0_reg[t], __fmul_rn(scale, bf16_to_f32(static_cast<uint16_t>(nw_reg[t] & 0xFFFFu))));
        out_x[idx * 2 + 1] = __fmul_rn(v1_reg[t], __fmul_rn(scale, bf16_to_f32(static_cast<uint16_t>(nw_reg[t] >> 16))));
    }
    if (tid < 128) {
        const int idx = tid + 1024;
        out_x[idx * 2] = __fmul_rn(v0_reg[4], __fmul_rn(scale, bf16_to_f32(static_cast<uint16_t>(nw_reg[4] & 0xFFFFu))));
        out_x[idx * 2 + 1] = __fmul_rn(v1_reg[4], __fmul_rn(scale, bf16_to_f32(static_cast<uint16_t>(nw_reg[4] >> 16))));
    }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm (in-place or out-of-place, optional BF16 gamma, `len = 2304`)
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_rmsnorm_d(
    const float* __restrict__ inp,
    const uint32_t* __restrict__ gamma_bf16_pairs, // nullable if `has_gamma == 0`
    float* __restrict__ out,
    int32_t has_gamma) {
    __shared__ float smem_red[8];
    const int tid = threadIdx.x;
    uint32_t gw_reg[5];
    if (has_gamma) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) gw_reg[t] = gamma_bf16_pairs[tid + t * 256];
        gw_reg[4] = (tid < 128) ? gamma_bf16_pairs[tid + 1024] : 0u;
    }

    pdl_wait();
    pdl_trigger();
    inp = pdl_in(inp);

    float sq = 0.0f;
    for (int i = tid; i < kD; i += 256) {
        float v = inp[i];
        sq = __fmaf_rn(v, v, sq);
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem_red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];
    if (has_gamma) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int idx = tid + t * 256;
            uint32_t gw = gw_reg[t];
            float x0 = inp[idx * 2];
            float x1 = inp[idx * 2 + 1];
            out[idx * 2] = __fmul_rn(__fmul_rn(x0, k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            out[idx * 2 + 1] = __fmul_rn(__fmul_rn(x1, k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
        }
        if (tid < 128) {
            const int idx = tid + 1024;
            uint32_t gw = gw_reg[4];
            float x0 = inp[idx * 2];
            float x1 = inp[idx * 2 + 1];
            out[idx * 2] = __fmul_rn(__fmul_rn(x0, k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            out[idx * 2 + 1] = __fmul_rn(__fmul_rn(x1, k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
        }
    } else {
        for (int i = tid; i < kD; i += 256) {
            out[i] = __fmul_rn(inp[i], k);
        }
    }
}

// Fused Batched RMSNorm (`[count, 2304]` with BF16 gamma) + Planar `Q8_64` Quantizer!
// Grid: `(count, 1)`, Block: `256` threads (`8` warps; `1` warp quantizes `1` 64-elem block!).
extern "C" __global__ void ink2_rmsnorm_quant_q8_64(
    const float* __restrict__ inp_base,            // [count, 2304]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [count, 1152]
    uint32_t* __restrict__ out_q8_u32,             // [count, 576]
    float* __restrict__ out_sc64) {                // [count, 36]
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* inp = inp_base + static_cast<size_t>(b) * kD;
    const uint32_t* gamma = gamma_bf16_pairs + static_cast<size_t>(b) * (kD / 2);
    uint32_t* dst_q8 = out_q8_u32 + static_cast<size_t>(b) * (kD / 4);
    float* dst_sc = out_sc64 + static_cast<size_t>(b) * (kD / 64);

    uint32_t gw_reg[5];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        gw_reg[it] = gamma[(warp_id + it * 8) * 32 + lane];
    }
    gw_reg[4] = (warp_id < 4) ? gamma[(warp_id + 32) * 32 + lane] : 0u;

    pdl_wait();
    pdl_trigger();
    inp = pdl_in(inp);

    float sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        float v = inp[tid + t * 256];
        sq = __fmaf_rn(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) smem_red[warp_id] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];

    // Each warp (`32` lanes) normalizes & quantizes one `64`-element block (`2` elems/lane)!
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int blk = warp_id + it * 8;
        if (blk < (kD / 64)) {
            uint32_t gw = gw_reg[it];
            int base = blk * 64 + lane * 2;
            float y0 = __fmul_rn(__fmul_rn(inp[base], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            float y1 = __fmul_rn(__fmul_rn(inp[base + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            float amax = fmaxf(fabsf(y0), fabsf(y1));
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
            }
            float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            int q0 = __float2int_rn(y0 * inv);
            int q1 = __float2int_rn(y1 * inv);
            if (q0 < -127) q0 = -127;
            if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127;
            if (q1 > 127) q1 = 127;
            uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
            if ((lane & 1) == 0) {
                dst_q8[blk * 16 + (lane >> 1)] = pack32;
            }
            if (lane == 0) {
                dst_sc[blk] = amax * (1.0f / 127.0f);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Depthwise Attention-Residual `mix(states, queries)` (`n_states <= 6`, `n_q <= 4`)
//    Fused dual `(sq, dq)` reduction per state + optional `broadcast3`!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void depth_mix_body(
    const float* __restrict__ blocks_buf,
    int32_t n_blocks,
    const float* __restrict__ cur_opt,
    int32_t append_cur,
    const float* __restrict__ queries,
    float* __restrict__ out_mixed,
    int32_t broadcast3,
    float* __restrict__ out_inv) {
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];

    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    const float* q = queries + static_cast<size_t>(q_idx) * kD;
    const float inv_sqrt_d = 0.020833333333333332f; // 1.0 / 48.0

    float q_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        q_reg[t] = q[tid + t * 256];
    }

    pdl_wait();
    pdl_trigger();
    blocks_buf = pdl_in(blocks_buf);
    cur_opt = pdl_in(cur_opt);

    float st_reg[6][9];
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            const float* st = (s < n_blocks) ? (blocks_buf + static_cast<size_t>(s) * kD) : cur_opt;
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                st_reg[s][t] = st[tid + t * 256];
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            float sq = 0.0f;
            float dq = 0.0f;
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                float v = st_reg[s][t];
                sq = __fmaf_rn(v, v, sq);
                dq = __fmaf_rn(v, q_reg[t], dq);
            }
            sq = warp_sum(sq);
            dq = warp_sum(dq);
            if (lane == 0) {
                smem_sq[s][warp_id] = sq;
                smem_dq[s][warp_id] = dq;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int s = 0; s < total_states; ++s) {
            float total_sq = (lane < 8) ? smem_sq[s][lane] : 0.0f;
            float total_dq = (lane < 8) ? smem_dq[s][lane] : 0.0f;
            total_sq = warp_sum(total_sq);
            total_dq = warp_sum(total_dq);
            if (lane == 0) {
                float inv = ptx_rsqrt(total_sq * (1.0f / static_cast<float>(kD)) + 1e-6f);
                smem_inv[s] = inv;
                smem_scores[s] = total_dq * inv * inv_sqrt_d;
            }
        }
        if (lane == 0) {
            float m = -1e30f;
            for (int s = 0; s < total_states; ++s) {
                if (smem_scores[s] > m) m = smem_scores[s];
            }
            float z = 0.0f;
            for (int s = 0; s < total_states; ++s) {
                float e = ptx_exp(smem_scores[s] - m);
                smem_probs[s] = e;
                z += e;
            }
            float inv_z = ptx_rcp(z);
            for (int s = 0; s < total_states; ++s) {
                smem_probs[s] = smem_probs[s] * inv_z * smem_inv[s];
            }
        }
    }
    __syncthreads();

    float* dst = out_mixed + static_cast<size_t>(q_idx) * kD;
    float sq_out = 0.0f;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int i = tid + t * 256;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            if (s < total_states) {
                acc = __fmaf_rn(smem_probs[s], st_reg[s][t], acc);
            }
        }
        dst[i] = acc;
        if (broadcast3) {
            dst[kD + i] = acc;
            dst[2 * kD + i] = acc;
        }
        if (out_inv != nullptr) {
            sq_out = __fmaf_rn(acc, acc, sq_out);
        }
    }
    if (out_inv != nullptr) {
        sq_out = warp_sum(sq_out);
        if (lane == 0) smem_sq[0][warp_id] = sq_out;
        __syncthreads();
        if (warp_id == 0) {
            float sa = (lane < 8) ? smem_sq[0][lane] : 0.0f;
            sa = warp_sum(sa);
            if (lane == 0) {
                float inv = ptx_rsqrt(sa * (1.0f / static_cast<float>(kD)) + 1e-6f);
                out_inv[q_idx] = inv;
                if (broadcast3) {
                    out_inv[1] = inv;
                    out_inv[2] = inv;
                }
            }
        }
    }
}

extern "C" __global__ void ink2_depth_mix(
    const float* __restrict__ blocks_buf, // [max_blocks, D]
    int32_t n_blocks,
    const float* __restrict__ cur_opt,    // [D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ queries,    // [n_q, D]
    float* __restrict__ out_mixed,        // [n_q, D] (or `[3, D]` if `broadcast3 == 1`)
    int32_t broadcast3) {
    // Executes `pdl_wait()` inside `depth_mix_body` after preloading immutable `queries`.
    depth_mix_body(blocks_buf, n_blocks, cur_opt, append_cur, queries, out_mixed, broadcast3, nullptr);
}

extern "C" __global__ void ink2_depth_mix_inv(
    const float* __restrict__ blocks_buf, // [max_blocks, D]
    int32_t n_blocks,
    const float* __restrict__ cur_opt,    // [D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ queries,    // [n_q, D]
    float* __restrict__ out_mixed,        // [n_q, D] (or `[3, D]` if `broadcast3 == 1`)
    int32_t broadcast3,
    float* __restrict__ out_inv) {        // [n_q] (or `[3]` if `broadcast3 == 1`)
    // Executes `pdl_wait()` inside `depth_mix_body` after preloading immutable `queries`.
    depth_mix_body(blocks_buf, n_blocks, cur_opt, append_cur, queries, out_mixed, broadcast3, out_inv);
}

// Zero-Prologue-Barrier 4-Rows/CTA Controller Down (`Grid: (16, n_ctrls)`, `Block: 256`):
// Consumes precomputed `0-ULP` identical `(inv_cur, inv_msg)` from `ink2_depth_mix_inv`, hoists all
// `4` rows' BF16 weights before `pdl_wait()`, and shares `cur` + `msg` loads `4x` with 1 barrier!
extern "C" __global__ void ink2_ctrl_down_r4_fast(
    const float* __restrict__ cur_base,       // [n_ctrls, D]
    const float* __restrict__ msg_base,       // [n_ctrls, D]
    const float* __restrict__ inv_cur,        // [n_ctrls]
    const float* __restrict__ inv_msg,        // [n_ctrls]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base) {         // [n_ctrls, 64]
    constexpr int kRows = leansonic::verified::kInk2Rows4_1520;
    __shared__ float partial[kRows][8];

    const int first_row = blockIdx.x * kRows; // 0..60
    const int c_idx = blockIdx.y;             // 0..n_ctrls-1
    const int tid = threadIdx.x;              // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    uint4 w_main[kRows][2];
    uint4 w_tail[kRows];
    const bool has_tail = (tid < 64);
    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const uint4* w_row = down_bf16_u128 + (static_cast<size_t>(c_idx) * 64u + first_row + r) * 576u;
        w_main[r][0] = w_row[tid];
        w_main[r][1] = w_row[tid + 256];
        w_tail[r] = has_tail ? w_row[tid + 512] : make_uint4(0u, 0u, 0u, 0u);
    }

    pdl_wait();
    pdl_trigger();
    cur_base = pdl_in(cur_base);
    msg_base = pdl_in(msg_base);
    inv_cur = pdl_in(inv_cur);
    inv_msg = pdl_in(inv_msg);

    const float* cur = cur_base + static_cast<size_t>(c_idx) * kD;
    const float* msg = msg_base + static_cast<size_t>(c_idx) * kD;
    const float ka = inv_cur[c_idx];
    const float kb = inv_msg[c_idx];

    float dot[kRows] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto accum_c8 = [&](int it_idx, int c8, const uint4 w_step[kRows]) {
        (void)it_idx;
        const int base = c8 * 8;
        const float* src = (base < kD) ? (cur + base) : (msg + (base - kD));
        const float k_scale = (base < kD) ? ka : kb;
        float s_vals[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_vals[i] = src[i];
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
            uint32_t wu[4] = {w_step[r].x, w_step[r].y, w_step[r].z, w_step[r].w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float w0 = bf16_to_f32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
                float w1 = bf16_to_f32(static_cast<uint16_t>(wu[p] >> 16));
                float pair_dot = __fmaf_rn(w0, s_vals[p * 2], __fmul_rn(w1, s_vals[p * 2 + 1]));
                dot[r] = __fmaf_rn(pair_dot, k_scale, dot[r]);
            }
        }
    };

    {
        uint4 ws0[kRows] = {w_main[0][0], w_main[1][0], w_main[2][0], w_main[3][0]};
        accum_c8(0, tid, ws0);
    }
    {
        uint4 ws1[kRows] = {w_main[0][1], w_main[1][1], w_main[2][1], w_main[3][1]};
        accum_c8(1, tid + 256, ws1);
    }
    if (has_tail) {
        accum_c8(2, tid + 512, w_tail);
    }

    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        float s = warp_sum(dot[r]);
        if (lane == 0) partial[r][warp_id] = s;
    }
    __syncthreads();
    if (warp_id < kRows) {
        float s = (lane < 8) ? partial[warp_id][lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) g_out_base[c_idx * 64 + first_row + warp_id] = s;
    }
}

// ----------------------------------------------------------------------------
// 4. Batched Loop Controller Blend (`n_ctrls = 1` or `3` via `blockIdx.y`!)
//    - `ink2_ctrl_down`: Grid `(64, n_ctrls)`, Block `256` (`2` barriers instead of `4`!)
//    - `ink2_ctrl_apply`: Grid `(9, n_ctrls)`, Block `256`
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_ctrl_down(
    const float* __restrict__ cur_base,       // [n_ctrls, D]
    const float* __restrict__ msg_base,       // [n_ctrls, D]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base) {         // [n_ctrls, 64]
    pdl_wait();
    __shared__ float smem_red_a[8];
    __shared__ float smem_red_b[8];
    __shared__ float inv_ab[2];

    const int r = blockIdx.x;     // 0..63
    const int c_idx = blockIdx.y; // 0..n_ctrls-1
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* cur = cur_base + static_cast<size_t>(c_idx) * kD;
    const float* msg = msg_base + static_cast<size_t>(c_idx) * kD;

    float sq_a = 0.0f;
    float sq_b = 0.0f;
    for (int i = tid; i < kD; i += 256) {
        float va = cur[i];
        float vb = msg[i];
        sq_a += va * va;
        sq_b += vb * vb;
    }
    sq_a = warp_sum(sq_a);
    sq_b = warp_sum(sq_b);
    if (lane == 0) {
        smem_red_a[warp_id] = sq_a;
        smem_red_b[warp_id] = sq_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sa = (lane < 8) ? smem_red_a[lane] : 0.0f;
        float sb = (lane < 8) ? smem_red_b[lane] : 0.0f;
        sa = warp_sum(sa);
        sb = warp_sum(sb);
        if (lane == 0) {
            inv_ab[0] = ptx_rsqrt(sa * (1.0f / static_cast<float>(kD)) + 1e-6f);
            inv_ab[1] = ptx_rsqrt(sb * (1.0f / static_cast<float>(kD)) + 1e-6f);
        }
    }
    __syncthreads();

    const uint4* w_row = down_bf16_u128 + (static_cast<size_t>(c_idx) * 64u + r) * 576u;
    const float ka = inv_ab[0];
    const float kb = inv_ab[1];
    float dot_acc = 0.0f;
    for (int c8 = tid; c8 < 576; c8 += 256) {
        uint4 pack = w_row[c8];
        uint32_t w_u32[4] = {pack.x, pack.y, pack.z, pack.w};
        int base = c8 * 8;
        const float* src = (base < kD) ? (cur + base) : (msg + (base - kD));
        float k_scale = (base < kD) ? ka : kb;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float w0 = bf16_to_f32(static_cast<uint16_t>(w_u32[p] & 0xFFFFu));
            float w1 = bf16_to_f32(static_cast<uint16_t>(w_u32[p] >> 16));
            dot_acc += (w0 * src[p * 2] + w1 * src[p * 2 + 1]) * k_scale;
        }
    }
    dot_acc = warp_sum(dot_acc);
    if (lane == 0) smem_red_a[warp_id] = dot_acc;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? smem_red_a[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) g_out_base[c_idx * 64 + r] = s;
    }
}

extern "C" __global__ void ink2_ctrl_apply(
    float* __restrict__ cur_inout_base,       // [n_ctrls, D]
    const float* __restrict__ msg_base,       // [n_ctrls, D]
    const float* __restrict__ g_vec_base,     // [n_ctrls, 64]
    const uint4* __restrict__ gain_bf16_u128, // [n_ctrls, D, 8]
    const uint4* __restrict__ forget_bf16_u128) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c_idx = blockIdx.y;
    if (i >= kD) return;
    float* cur_inout = cur_inout_base + static_cast<size_t>(c_idx) * kD;
    const float* msg = msg_base + static_cast<size_t>(c_idx) * kD;
    const float* g_vec = g_vec_base + c_idx * 64;
    const size_t row_idx = static_cast<size_t>(c_idx) * kD + i;

    float gain_acc = 0.0f;
    float forget_acc = 0.0f;
    const uint4* g_row = gain_bf16_u128 + row_idx * 8u;
    const uint4* f_row = forget_bf16_u128 + row_idx * 8u;
    #pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) {
        uint4 gp = g_row[c8];
        uint4 fp = f_row[c8];
        uint32_t gu[4] = {gp.x, gp.y, gp.z, gp.w};
        uint32_t fu[4] = {fp.x, fp.y, fp.z, fp.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float gv0 = g_vec[c8 * 8 + p * 2];
            float gv1 = g_vec[c8 * 8 + p * 2 + 1];
            gain_acc += bf16_to_f32(static_cast<uint16_t>(gu[p] & 0xFFFFu)) * gv0
                      + bf16_to_f32(static_cast<uint16_t>(gu[p] >> 16)) * gv1;
            forget_acc += bf16_to_f32(static_cast<uint16_t>(fu[p] & 0xFFFFu)) * gv0
                        + bf16_to_f32(static_cast<uint16_t>(fu[p] >> 16)) * gv1;
        }
    }
    float c = cur_inout[i];
    cur_inout[i] = c - ptx_tanh(forget_acc) * c + ptx_tanh(gain_acc) * msg[i];
}

// ----------------------------------------------------------------------------
// 5. Coalesced 128-Bit BF16 GEMV (`8` warps = `256` threads/CTA -> `8` rows/CTA)
//    Optional `softcap > 0.0f` applies `softcap * tanh(y / softcap)` (for `unembed`!)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float accum_bf16_8(float acc, uint4 pack, float4 u, float4 v) {
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.x & 0xFFFFu)), u.x, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.x >> 16)), u.y, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.y & 0xFFFFu)), u.z, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.y >> 16)), u.w, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.z & 0xFFFFu)), v.x, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.z >> 16)), v.y, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.w & 0xFFFFu)), v.z, acc);
    acc = __fmaf_rn(bf16_to_f32(static_cast<uint16_t>(pack.w >> 16)), v.w, acc);
    return acc;
}

__device__ __forceinline__ float eval_conv4_step(
    float4 w, float h0, float h1, float h2, float x, int has_dyn, float4 d, int do_res_add, float res) {
    float conv_o = __fmaf_rn(w.w, x, __fmaf_rn(w.z, h2, __fmaf_rn(w.y, h1, __fmul_rn(w.x, h0))));
    float inv_scale = 0.4472135954999579f;
    if (has_dyn) {
        float dyn_o = __fmaf_rn(d.w, h0, __fmaf_rn(d.z, h1, __fmaf_rn(d.y, h2, __fmul_rn(d.x, x))));
        conv_o = __fadd_rn(conv_o, dyn_o);
        inv_scale = 0.3333333333333333f;
    }
    float y = __fmul_rn(__fadd_rn(x, conv_o), inv_scale);
    if (do_res_add) {
        y = __fadd_rn(y, res);
    }
    return y;
}

extern "C" __global__ void ink2_bf16_gemv(
    const uint4* __restrict__ w_bf16_u128, // [rows, cols / 8]
    const float* __restrict__ x,           // [cols]
    float* __restrict__ y,                 // [rows]
    int32_t rows,
    int32_t cols,
    float softcap) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // One warp per row with any multiple of 32 threads per CTA: the 128-row router launches one
    // warp per CTA so its rows spread over many SMs instead of 16.
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    const int cols8 = cols >> 3;
    const uint4* w_row = w_bf16_u128 + static_cast<size_t>(row < rows ? row : 0) * cols8;

    if (cols8 == 288) {
        // D = 2304 (router): issue all 9 weight loads of this lane before `pdl_wait()` and the FMA
        // chain, keeping the same per-lane order (c8 = lane + 32 i) and therefore the same result.
        constexpr int kIters = leansonic::verified::kInk2Iters288Div32_1520;
        uint4 w[kIters];
        if (row < rows) {
            #pragma unroll
            for (int i = 0; i < kIters; ++i) w[i] = w_row[lane + 32 * i];
        }
        pdl_wait();
        pdl_trigger();
        const float4* x4 = pdl_in(reinterpret_cast<const float4*>(x));
        float acc = 0.0f;
        if (row < rows) {
            #pragma unroll
            for (int i = 0; i < kIters; ++i) {
                const int c8 = lane + 32 * i;
                acc = accum_bf16_8(acc, w[i], x4[c8 * 2], x4[c8 * 2 + 1]);
            }
            acc = warp_sum(acc);
        }
        if (row < rows && lane == 0) {
            if (softcap > 0.0f) {
                acc = softcap * ptx_tanh(acc * ptx_rcp(softcap));
            }
            y[row] = acc;
        }
        return;
    }

    pdl_wait();
    pdl_trigger();
    const float4* x4 = pdl_in(reinterpret_cast<const float4*>(x));
    float acc = 0.0f;
    if (row < rows) {
        for (int c8 = lane; c8 < cols8; c8 += 32) {
            acc = accum_bf16_8(acc, w_row[c8], x4[c8 * 2], x4[c8 * 2 + 1]);
        }
        acc = warp_sum(acc);
    }
    if (row < rows && lane == 0) {
        if (softcap > 0.0f) {
            acc = softcap * ptx_tanh(acc * ptx_rcp(softcap));
        }
        y[row] = acc;
    }
}

// ----------------------------------------------------------------------------
// 6. Causal 4-Tap Short-Convolution (`sconv`) + Optional Residual Add
//    `w_conv4` is `[channels, 4]` (`f32`), `hist` is `[channels, 3]` (`t-3, t-2, t-1`).
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_short_conv4(
    const float* __restrict__ cur,      // [channels]
    const float4* __restrict__ w_conv4, // [channels] (`x=t-3, y=t-2, z=t-1, w=t`)
    const float4* __restrict__ dyn_tap, // nullable (`has_dyn == 1`: `[8, 4]` lag0..3)
    float* __restrict__ hist3,          // [channels * 3] updated in-place
    float* out,                         // [channels] (may alias `res_add`)
    const float* res_add,               // nullable (`do_res_add == 1`: `out += res_add`)
    int32_t channels,
    int32_t has_dyn,
    int32_t do_res_add) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 w = (c < channels) ? w_conv4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    pdl_wait();
    pdl_trigger();
    if (c >= channels) return;
    cur = pdl_in(cur);
    dyn_tap = pdl_in(dyn_tap);
    hist3 = pdl_in_mut(hist3);
    res_add = pdl_in(res_add);

    const float x = cur[c];
    float* h = hist3 + c * 3;
    const float h0 = h[0];
    const float h1 = h[1];
    const float h2 = h[2];
    const float4 d = has_dyn ? dyn_tap[c >> 7] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float res = do_res_add ? res_add[c] : 0.0f;

    h[0] = h1;
    h[1] = h2;
    h[2] = x;

    out[c] = eval_conv4_step(w, h0, h1, h2, x, has_dyn, d, do_res_add, res);
}

// ----------------------------------------------------------------------------
// 7. Q/R/K Clip + V Head-RMSNorm + Log-Scaling (`tau`) + FP16 KV Cache Write
//    Grid: `40` warps (`5` CTAs × `256` threads = `40` warps):
//      - Warps `0..23` : Q heads `0..23` (`clip` `22.627417` + `rel` `clip` `8.0` + `tau`)
//      - Warps `24..31`: K heads `0..7`  (`clip` `22.627417` -> write `k_cache_fp16`)
//      - Warps `32..39`: V heads `0..7`  (`rmsnorm` no-gamma -> write `v_cache_fp16`)
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_prep_qkv_and_cache(
    float* __restrict__ q_buf,                 // [24 * 128]
    float* __restrict__ r_buf,                 // [24 * 16]
    const float* __restrict__ k_in,            // [8 * 128]
    const float* __restrict__ v_in,            // [8 * 128]
    const uint32_t* __restrict__ q_clip_bf16,  // [24 * 128 / 2]
    const uint32_t* __restrict__ r_clip_bf16,  // [24 * 16 / 2]
    uint16_t* __restrict__ k_cache_fp16,       // [kv_cap, 8 * 128]
    uint16_t* __restrict__ v_cache_fp16,       // [kv_cap, 8 * 128]
    float* __restrict__ k_scale,               // [kv_cap, 8] INT8 KV scales, or nullptr (FP16)
    float* __restrict__ v_scale,               // [kv_cap, 8] INT8 KV scales, or nullptr (FP16)
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global) {
    const int g_warp = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    uint32_t cp0 = 0u, cp1 = 0u, rp = 0u;
    if (g_warp < 24) {
        const uint32_t* qc = q_clip_bf16 + g_warp * 64;
        cp0 = qc[lane * 2];
        cp1 = qc[lane * 2 + 1];
        if (lane < 8) {
            rp = (r_clip_bf16 + g_warp * 8)[lane];
        }
    }

    pdl_wait();
    pdl_trigger();
    q_buf = pdl_in_mut(q_buf);
    r_buf = pdl_in_mut(r_buf);
    k_in = pdl_in(k_in);
    v_in = pdl_in(v_in);
    pos_ptr = pdl_in(pos_ptr);

    const int pos = *pos_ptr;
    const int cache_row = is_global ? pos : (pos % kv_cap);

    float tau = 1.0f;
    if (is_global) {
        float ratio = static_cast<float>(pos + 1) * (1.0f / 8192.0f);
        if (ratio > 1.0f) {
            tau = 1.0f + 0.1f * ptx_ln(ratio);
        }
    }

    if (g_warp < 24) {
        // Q head (`128` dims = `4` per lane) + R head (`16` dims)
        const int h = g_warp;
        float* qh = q_buf + h * 128;
        float qv0 = qh[lane * 4] * bf16_to_f32(static_cast<uint16_t>(cp0 & 0xFFFFu));
        float qv1 = qh[lane * 4 + 1] * bf16_to_f32(static_cast<uint16_t>(cp0 >> 16));
        float qv2 = qh[lane * 4 + 2] * bf16_to_f32(static_cast<uint16_t>(cp1 & 0xFFFFu));
        float qv3 = qh[lane * 4 + 3] * bf16_to_f32(static_cast<uint16_t>(cp1 >> 16));
        float q_sq = warp_sum(__fadd_rn(
            __fmaf_rn(qv1, qv1, __fmul_rn(qv0, qv0)),
            __fmaf_rn(qv3, qv3, __fmul_rn(qv2, qv2))));
        float q_norm = ptx_sqrt(q_sq) + 1e-6f;
        float q_f = 22.627416997969522f * ptx_rcp(q_norm);
        if (q_f > 1.0f) q_f = 1.0f;
        q_f *= tau;
        qh[lane * 4] = qv0 * q_f;
        qh[lane * 4 + 1] = qv1 * q_f;
        qh[lane * 4 + 2] = qv2 * q_f;
        qh[lane * 4 + 3] = qv3 * q_f;

        // Relative query `r_h` (`16` dims -> lanes `0..7` hold 2 dims each)
        float* rh = r_buf + h * 16;
        float rv0 = 0.0f, rv1 = 0.0f;
        if (lane < 8) {
            rv0 = rh[lane * 2] * bf16_to_f32(static_cast<uint16_t>(rp & 0xFFFFu));
            rv1 = rh[lane * 2 + 1] * bf16_to_f32(static_cast<uint16_t>(rp >> 16));
        }
        float r_sq = warp_sum(__fmaf_rn(rv1, rv1, __fmul_rn(rv0, rv0)));
        float r_f = 8.0f * ptx_rcp(ptx_sqrt(r_sq) + 1e-6f);
        if (r_f > 1.0f) r_f = 1.0f;
        r_f *= tau;
        if (lane < 8) {
            rh[lane * 2] = rv0 * r_f;
            rh[lane * 2 + 1] = rv1 * r_f;
        }
    } else if (g_warp < 32) {
        // K head (`128` dims = `4` per lane)
        const int kh = g_warp - 24;
        const float* ks = k_in + kh * 128;
        float kv0 = ks[lane * 4], kv1 = ks[lane * 4 + 1], kv2 = ks[lane * 4 + 2], kv3 = ks[lane * 4 + 3];
        float k_sq = warp_sum(__fadd_rn(
            __fmaf_rn(kv1, kv1, __fmul_rn(kv0, kv0)),
            __fmaf_rn(kv3, kv3, __fmul_rn(kv2, kv2))));
        float k_f = 22.627416997969522f * ptx_rcp(ptx_sqrt(k_sq) + 1e-6f);
        if (k_f > 1.0f) k_f = 1.0f;
        kv_store4(k_cache_fp16, k_scale, cache_row, kh, lane,
                  kv0 * k_f, kv1 * k_f, kv2 * k_f, kv3 * k_f);
    } else if (g_warp < 40) {
        // V head (`128` dims = `4` per lane, no-gamma RMSNorm)
        const int vh = g_warp - 32;
        const float* vs = v_in + vh * 128;
        float vv0 = vs[lane * 4], vv1 = vs[lane * 4 + 1], vv2 = vs[lane * 4 + 2], vv3 = vs[lane * 4 + 3];
        float v_sq = warp_sum(__fadd_rn(
            __fmaf_rn(vv1, vv1, __fmul_rn(vv0, vv0)),
            __fmaf_rn(vv3, vv3, __fmul_rn(vv2, vv2))));
        float v_inv = ptx_rsqrt(v_sq * (1.0f / 128.0f) + 1e-6f);
        kv_store4(v_cache_fp16, v_scale, cache_row, vh, lane,
                  vv0 * v_inv, vv1 * v_inv, vv2 * v_inv, vv3 * v_inv);
    }
}

// ----------------------------------------------------------------------------
// 8. GQA Attention (`24` Q-heads = `24` CTAs, `256` threads = `8` warps/CTA!)
//    8-way Split-KV Online Softmax (`m = sinks[h], l = 1.0f`) + 1024 rel bias!
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_gqa_rel_sink_attn(
    const float* __restrict__ q_buf,            // [24, 128]
    const float* __restrict__ r_buf,            // [24, 16]
    const float* __restrict__ gate_buf,         // [24, 128]
    const float* __restrict__ sinks_buf,        // [24]
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 1024 / 2 = 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 8, 128]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 8, 128]
    const float* __restrict__ k_scale,          // [kv_cap, 8] INT8 KV scales, or nullptr (FP16)
    const float* __restrict__ v_scale,          // [kv_cap, 8] INT8 KV scales, or nullptr (FP16)
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    float* __restrict__ attn_out) {             // [24, 128]
    pdl_wait();
    __shared__ float smem_rel[kExtent];
    __shared__ float smem_q[kHd];
    __shared__ float smem_r[kRel];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][kHd];

    const int h = blockIdx.x; // 0..23
    const int kvh = h / 3;
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = *pos_ptr;
    const int n = pos + 1;
    const int first = is_global ? 0 : ((n > kExtent) ? (n - kExtent) : 0);

    if (tid < kHd) {
        smem_q[tid] = q_buf[h * kHd + tid];
    }
    if (tid < kRel) {
        smem_r[tid] = r_buf[h * kRel + tid];
    }
    __syncthreads();

    const int max_dist = (n < kExtent) ? n : kExtent;
    for (int pair_d = tid; pair_d < (max_dist + 1) / 2; pair_d += 256) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < kRel; ++i) {
            uint32_t p = rel_proj_bf16[i * 512 + pair_d];
            float r_val = smem_r[i];
            acc0 += r_val * bf16_to_f32(static_cast<uint16_t>(p & 0xFFFFu));
            acc1 += r_val * bf16_to_f32(static_cast<uint16_t>(p >> 16));
        }
        smem_rel[pair_d * 2] = acc0;
        if (pair_d * 2 + 1 < kExtent) {
            smem_rel[pair_d * 2 + 1] = acc1;
        }
    }
    __syncthreads();

    const float q0 = smem_q[lane * 4];
    const float q1 = smem_q[lane * 4 + 1];
    const float q2 = smem_q[lane * 4 + 2];
    const float q3 = smem_q[lane * 4 + 3];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    float m_w = (warp_id == 0) ? sinks_buf[h] : -1e30f;
    float l_w = (warp_id == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int j = first + warp_id; j < n; j += 8) {
        const int slot_row = is_global ? j : (j % kv_cap);
        float k0, k1, k2, k3;
        kv_load4(k_cache_fp16, k_scale, slot_row, kvh, lane, k0, k1, k2, k3);

        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
        int d = pos - j;
        if (d < kExtent) {
            dot += smem_rel[d];
        }

        float m_new = (dot > m_w) ? dot : m_w;
        float alpha = ptx_exp(m_w - m_new);
        float p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        float v0, v1, v2, v3;
        kv_load4(v_cache_fp16, v_scale, slot_row, kvh, lane, v0, v1, v2, v3);
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    smem_o[warp_id][lane * 4] = o0;
    smem_o[warp_id][lane * 4 + 1] = o1;
    smem_o[warp_id][lane * 4 + 2] = o2;
    smem_o[warp_id][lane * 4 + 3] = o3;
    __syncthreads();

    if (tid < kHd) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (smem_m[w] > m_max) m_max = smem_m[w];
        }
        float denom = 0.0f;
        float sum_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float s = ptx_exp(smem_m[w] - m_max);
            denom += smem_l[w] * s;
            sum_d += smem_o[w][tid] * s;
        }
        float g = ptx_sigmoid(gate_buf[h * kHd + tid]);
        attn_out[h * kHd + tid] = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * g;
    }
}

// ----------------------------------------------------------------------------
// 9. Single-Warp Register-Butterfly Router Top-8 Selection (`1` CTA, `32` threads)
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_router_topk8(
    const float* __restrict__ logits128, // [128]
    const float* __restrict__ bias128,   // [128]
    int32_t* __restrict__ sel_ids,       // [8]
    float* __restrict__ sel_wts) {       // [8]
    __shared__ int smem_ids[8];
    __shared__ float smem_ps[8];

    const int lane = threadIdx.x & 31;
    const int base = lane * 4;
    const float b0 = bias128[base + 0];
    const float b1 = bias128[base + 1];
    const float b2 = bias128[base + 2];
    const float b3 = bias128[base + 3];

    pdl_wait();
    pdl_trigger();
    logits128 = pdl_in(logits128);

    float p0 = ptx_sigmoid(logits128[base + 0]);
    float p1 = ptx_sigmoid(logits128[base + 1]);
    float p2 = ptx_sigmoid(logits128[base + 2]);
    float p3 = ptx_sigmoid(logits128[base + 3]);
    float s0 = p0 + b0;
    float s1 = p1 + b1;
    float s2 = p2 + b2;
    float s3 = p3 + b3;

    float sum_p = 1e-20f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_s = s0;
        int best_e = base + 0;
        float best_p = p0;
        if (s1 > best_s) { best_s = s1; best_e = base + 1; best_p = p1; }
        if (s2 > best_s) { best_s = s2; best_e = base + 2; best_p = p2; }
        if (s3 > best_s) { best_s = s3; best_e = base + 3; best_p = p3; }

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, mask);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
            float op = __shfl_xor_sync(0xFFFFFFFFu, best_p, mask);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
                best_p = op;
            }
        }
        int win_e = __shfl_sync(0xFFFFFFFFu, best_e, 0);
        float win_p = __shfl_sync(0xFFFFFFFFu, best_p, 0);
        sum_p += win_p;
        if (lane == 0) {
            smem_ids[k] = win_e;
            smem_ps[k] = win_p;
        }
        if (win_e == base + 0) s0 = -1e30f;
        if (win_e == base + 1) s1 = -1e30f;
        if (win_e == base + 2) s2 = -1e30f;
        if (win_e == base + 3) s3 = -1e30f;
    }
    __syncwarp();
    if (lane < 8) {
        float inv = 8.0f * ptx_rcp(sum_p);
        sel_ids[lane] = smem_ids[lane];
        sel_wts[lane] = smem_ps[lane] * inv;
    }
}

// Fused 128-CTA BF16 Router GEMV (`[128, 2304]`) + Last-CTA Warp-Butterfly Top-8 (`Grid: 128`, `Block: 32`):
// Eliminates 48 kernel launches + 48 inter-kernel `ACQBULK` drains per token (`0-ULP` exact)!
// Each CTA (`1` warp) preloads all 9 BF16 `uint4` weight vectors AND `bias128` before `pdl_wait()`,
// writes `logits128[row]`, and synchronizes via GPU-scope `fence.acq_rel.gpu` + `atom.global.gpu.add.s32`
// on self-resetting `done_cnt` (`0 -> 128 -> 0`, CUDA-Graph replay safe!).
extern "C" __global__ void ink2_router_gemv_topk8(
    const uint4* __restrict__ w_bf16_u128, // [128, 288]
    const float* __restrict__ x,           // [2304]
    float* __restrict__ logits128,         // [128]
    const float* __restrict__ bias128,     // [128]
    int32_t* __restrict__ sel_ids,         // [8]
    float* __restrict__ sel_wts,           // [8]
    int32_t* __restrict__ done_cnt) {      // [1], zero-initialized & self-resetting
    __shared__ int smem_ids[8];
    __shared__ float smem_ps[8];

    const int row = blockIdx.x;            // 0..127
    const int lane = threadIdx.x & 31;     // 0..31
    const uint4* w_row = w_bf16_u128 + static_cast<size_t>(row) * 288u;

    constexpr int kIters = leansonic::verified::kInk2Iters288Div32_1520;       // 9
    uint4 w[kIters];
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        w[i] = w_row[lane + 32 * i];
    }
    const int base = lane * 4;
    const float4 b4 = reinterpret_cast<const float4*>(bias128)[lane];

    pdl_wait();
    const float4* x4 = pdl_in(reinterpret_cast<const float4*>(x));
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int c8 = lane + 32 * i;
        acc = accum_bf16_8(acc, w[i], x4[c8 * 2], x4[c8 * 2 + 1]);
    }
    acc = warp_sum(acc);

    int is_last = 0;
    if (lane == 0) {
        logits128[row] = acc;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        int prev = 0;
        asm volatile("atom.global.gpu.add.s32 %0, [%1], 1;"
                     : "=r"(prev) : "l"(done_cnt) : "memory");
        if (prev == 127) {
            is_last = 1;
        }
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (!is_last) {
        return;
    }

    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    if (lane == 0) {
        asm volatile("st.global.wb.s32 [%0], 0;" :: "l"(done_cnt) : "memory");
    }

    float l0, l1, l2, l3;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(l0), "=f"(l1), "=f"(l2), "=f"(l3)
                 : "l"(logits128 + base)
                 : "memory");

    float p0 = ptx_sigmoid(l0);
    float p1 = ptx_sigmoid(l1);
    float p2 = ptx_sigmoid(l2);
    float p3 = ptx_sigmoid(l3);
    float s0 = p0 + b4.x;
    float s1 = p1 + b4.y;
    float s2 = p2 + b4.z;
    float s3 = p3 + b4.w;

    float sum_p = 1e-20f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_s = s0;
        int best_e = base + 0;
        float best_p = p0;
        if (s1 > best_s) { best_s = s1; best_e = base + 1; best_p = p1; }
        if (s2 > best_s) { best_s = s2; best_e = base + 2; best_p = p2; }
        if (s3 > best_s) { best_s = s3; best_e = base + 3; best_p = p3; }

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, mask);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
            float op = __shfl_xor_sync(0xFFFFFFFFu, best_p, mask);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
                best_p = op;
            }
        }
        int win_e = __shfl_sync(0xFFFFFFFFu, best_e, 0);
        float win_p = __shfl_sync(0xFFFFFFFFu, best_p, 0);
        sum_p += win_p;
        if (lane == 0) {
            smem_ids[k] = win_e;
            smem_ps[k] = win_p;
        }
        if (win_e == base + 0) s0 = -1e30f;
        if (win_e == base + 1) s1 = -1e30f;
        if (win_e == base + 2) s2 = -1e30f;
        if (win_e == base + 3) s3 = -1e30f;
    }
    __syncwarp();
    if (lane < 8) {
        float inv = 8.0f * ptx_rcp(sum_p);
        sel_ids[lane] = smem_ids[lane];
        sel_wts[lane] = smem_ps[lane] * inv;
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 10. Full-GPU NVFP4 (`layers 0..19`) MoE Up+SITU & Down Kernels (`0` scalar LDG8!)
//     - `ink2_moe_nvfp4_up_situ`: Grid `(1152 / 4 = 288, 8)`, `256` threads (`8` warps)
//       4 warp-pairs (`2` warps = `gate` + `up`) compute 4 `act[k, m]` outputs per CTA!
//     - `ink2_moe_nvfp4_down`   : Grid `2304 / 8 = 288`, `256` threads (`8` warps)
//       Each warp computes row `d` summed over all `k = 0..8` selected experts!
// ----------------------------------------------------------------------------
// Keep the raw entry points compatible with existing hosts. Each packed entry
// reconstructs four original scale bytes before the existing arithmetic.
#define INK2_SCALE_KERNEL(name, params, args) \
    template<bool PackedScales> __device__ __forceinline__ void name##_impl params; \
    extern "C" __global__ void name params { pdl_wait(); name##_impl<false> args; } \
    extern "C" __global__ void name##_packed_scales params { pdl_wait(); name##_impl<true> args; } \
    template<bool PackedScales> __device__ __forceinline__ void name##_impl params

#define INK2_SCALE_KERNEL_LB(name, lb_threads, lb_blocks, params, args) \
    template<bool PackedScales> __device__ __forceinline__ void name##_impl params; \
    extern "C" __global__ __launch_bounds__(lb_threads, lb_blocks) void name params { pdl_wait(); name##_impl<false> args; } \
    extern "C" __global__ __launch_bounds__(lb_threads, lb_blocks) void name##_packed_scales params { pdl_wait(); name##_impl<true> args; } \
    template<bool PackedScales> __device__ __forceinline__ void name##_impl params

template<bool PackedScales, int Bits, unsigned Base>
__device__ __forceinline__ unsigned expert_scale_word(const unsigned* scales, unsigned index) {
    if constexpr (!PackedScales) return scales[index];
    // The final zero word makes the second aligned load valid at the end.
    const unsigned bit = index * (4u * Bits);
    const unsigned word = bit >> 5;
    const unsigned fields = __funnelshift_r(scales[word], scales[word + 1], bit & 31);
    constexpr unsigned mask = (leansonic::verified::kInk2OneU1520 << Bits) - leansonic::verified::kInk2OneU1520;
    return Base * 0x01010101u | (fields & mask)
        | (((fields >> Bits) & mask) << 8)
        | (((fields >> (2 * Bits)) & mask) << 16)
        | (((fields >> (3 * Bits)) & mask) << 24);
}

template<bool PackedScales, int Bits, unsigned Base>
__device__ __forceinline__ unsigned expert_scale_word_ef(
    const unsigned* scales,
    unsigned index,
    uint64_t policy) {
    (void)policy;
    return expert_scale_word<PackedScales, Bits, Base>(scales, index);
}

template<bool PackedScales>
__device__ __forceinline__ float warp_dot_nvfp4_row(
    const uint2* __restrict__ row_packed_u64,  // [n_blocks16] (8 bytes = 16 nibbles/blk)
    const uint32_t* __restrict__ row_scale_u32, unsigned scale_start, // [n_blocks16 / 4]
    const float4* __restrict__ x4,             // [cols / 4]
    int n_blocks16,
    int lane) {
    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks16; blk += 32) {
        uint2 pk = row_packed_u64[blk];
        uint32_t sc4 = expert_scale_word<PackedScales, 6, 64>(row_scale_u32, scale_start + (blk >> 2));
        uint32_t sc_byte = (sc4 >> ((blk & 3) * 8)) & 0xFFu;
        float sc = e4m3_byte_to_f32(sc_byte) * 0.5f; // `* 0.5f` cancels `2x` E2M1 LUT!

        uint32_t words[2] = {pk.x, pk.y};
        float blk_dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t raw = words[u];
            uint32_t lo4 = decode_4x_e2m1_nibbles16_to_2x_s8(raw & 0xFFFFu);
            uint32_t hi4 = decode_4x_e2m1_nibbles16_to_2x_s8(raw >> 16);
            float4 xa = x4[blk * 4 + u * 2];
            float4 xb = x4[blk * 4 + u * 2 + 1];

            blk_dot += static_cast<float>(static_cast<int8_t>(lo4 & 0xFFu)) * xa.x;
            blk_dot += static_cast<float>(static_cast<int8_t>((lo4 >> 8) & 0xFFu)) * xa.y;
            blk_dot += static_cast<float>(static_cast<int8_t>((lo4 >> 16) & 0xFFu)) * xa.z;
            blk_dot += static_cast<float>(static_cast<int8_t>((lo4 >> 24) & 0xFFu)) * xa.w;
            blk_dot += static_cast<float>(static_cast<int8_t>(hi4 & 0xFFu)) * xb.x;
            blk_dot += static_cast<float>(static_cast<int8_t>((hi4 >> 8) & 0xFFu)) * xb.y;
            blk_dot += static_cast<float>(static_cast<int8_t>((hi4 >> 16) & 0xFFu)) * xb.z;
            blk_dot += static_cast<float>(static_cast<int8_t>((hi4 >> 24) & 0xFFu)) * xb.w;
        }
        acc += blk_dot * sc;
    }
    return warp_sum(acc);
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_up_situ, (
    const uint2* __restrict__ w13_u64,     // [128, 2304, 144]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const float4* __restrict__ x4,         // [2304 / 4]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out),
    (w13_u64, s13_u32, a13, x4, sel_ids, act_out)) {         // [8, 1152]
    __shared__ float smem_gu[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.y; // 0..7
    const int m = blockIdx.x * 4 + (warp_id >> 1); // 0..1151
    const int is_up = warp_id & 1;
    const int r = m * 2 + is_up;
    const int ex = sel_ids[k];

    const size_t row_idx = static_cast<size_t>(ex) * (2u * kFf) + r;
    float dot = warp_dot_nvfp4_row<PackedScales>(
        w13_u64 + row_idx * 144u,
        s13_u32, row_idx * 36u,
        x4,
        144,
        lane);
    if (lane == 0) {
        smem_gu[warp_id] = dot * (a13[ex] * (1.0f / 2688.0f));
    }
    __syncthreads();
    if (lane == 0 && is_up == 0) {
        float g = smem_gu[warp_id];
        float u = smem_gu[warp_id + 1];
        float situ = 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
        act_out[k * kFf + m] = situ;
    }
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_down, (
    const uint2* __restrict__ w2_u64,      // [128, 2304, 72]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 18]
    const float* __restrict__ a2,          // [128]
    const float4* __restrict__ act4,       // [8, 1152 / 4 = 288]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    float* __restrict__ moe_out),
    (w2_u64, s2_u32, a2, act4, sel_ids, sel_wts, moe_out)) {         // [2304]
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= kD) return;

    float sum_y = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int ex = sel_ids[k];
        const size_t r_idx = static_cast<size_t>(ex) * kD + row;
        float dot = warp_dot_nvfp4_row<PackedScales>(
            w2_u64 + r_idx * 72u,
            s2_u32, r_idx * 18u,
            act4 + k * 288,
            72,
            lane);
        sum_y = __fmaf_rn(__fmul_rn(dot, a2[ex] * (1.0f / 2688.0f)), sel_wts[k], sum_y);
    }
    if (lane == 0) {
        moe_out[row] = sum_y;
    }
}

// ----------------------------------------------------------------------------
// 11. Unit-Stride `512B` Coalesced MXFP8 (`layers 20..23`) MoE (`<= 42` regs!)
//     `Grid (288, 8)` & `Grid 288` (`100%` SM120 occupancy across all SMs + `512B` PCIe burst!)
// ----------------------------------------------------------------------------
template <int Stride = 1>
__device__ __forceinline__ float dot_mxfp8_u128_exact(uint4 p, const float4* __restrict__ x4_sub) {
    float sub = 0.0f;
    float4 xv0 = x4_sub[0];
    sub = __fmaf_rn(e4m3_byte_to_f32(p.x & 0xFFu), xv0.x, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.x >> 8) & 0xFFu), xv0.y, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.x >> 16) & 0xFFu), xv0.z, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.x >> 24) & 0xFFu), xv0.w, sub);
    float4 xv1 = x4_sub[Stride];
    sub = __fmaf_rn(e4m3_byte_to_f32(p.y & 0xFFu), xv1.x, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.y >> 8) & 0xFFu), xv1.y, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.y >> 16) & 0xFFu), xv1.z, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.y >> 24) & 0xFFu), xv1.w, sub);
    float4 xv2 = x4_sub[2 * Stride];
    sub = __fmaf_rn(e4m3_byte_to_f32(p.z & 0xFFu), xv2.x, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.z >> 8) & 0xFFu), xv2.y, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.z >> 16) & 0xFFu), xv2.z, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.z >> 24) & 0xFFu), xv2.w, sub);
    float4 xv3 = x4_sub[3 * Stride];
    sub = __fmaf_rn(e4m3_byte_to_f32(p.w & 0xFFu), xv3.x, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.w >> 8) & 0xFFu), xv3.y, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.w >> 16) & 0xFFu), xv3.z, sub);
    sub = __fmaf_rn(e4m3_byte_to_f32((p.w >> 24) & 0xFFu), xv3.w, sub);
    return sub;
}

template<bool PackedScales, typename WeightRow>
__device__ __forceinline__ float warp_dot_mxfp8_u128_row(
    WeightRow row_fp8_u128,     // [n_u128]
    const uint32_t* __restrict__ row_e8m0_u32, unsigned scale_start, // [n_u128 / 8]
    const float4* __restrict__ x4,              // [n_u128 * 4]
    int n_u128,
    int lane) {
    float acc = 0.0f;
    for (int u16 = lane; u16 < n_u128; u16 += 32) {
        const int blk32 = u16 >> 1;
        uint32_t s4 = expert_scale_word<PackedScales, 3, 112>(row_e8m0_u32, scale_start + (blk32 >> 2));
        uint32_t s_e8m0 = (s4 >> ((blk32 & 3) * 8)) & 0xFFu;
        float exp_scale = __uint_as_float(s_e8m0 << 23);
        acc = __fmaf_rn(dot_mxfp8_u128_exact(row_fp8_u128[u16], x4 + u16 * 4), exp_scale, acc);
    }
    return warp_sum(acc);
}

// PRMT indexes eight bytes. Select between the two eight-entry table halves per byte.
__device__ __forceinline__ unsigned expand_four_indices(uint4 table, unsigned indices) {
    const unsigned lanes = indices & 0x7777u;
    const unsigned upper = __byte_perm(0u, ~0u, (indices >> 1) & 0x4444u);
    const unsigned lo = __byte_perm(table.x, table.y, lanes);
    const unsigned hi = __byte_perm(table.z, table.w, lanes);
    return (upper & hi) | (~upper & lo);
}

__device__ __forceinline__ uint4 load_indexed_mxfp8(const uint4* plane, uint4 table, size_t index) {
    const uint2 packed = reinterpret_cast<const uint2*>(plane + 1)[index];
    return make_uint4(expand_four_indices(table, packed.x), expand_four_indices(table, packed.x >> 16),
                      expand_four_indices(table, packed.y), expand_four_indices(table, packed.y >> 16));
}

__device__ __forceinline__ uint4 load_indexed_mxfp8_ef(
    const uint4* plane,
    uint4 table,
    size_t index,
    uint64_t policy) {
    const uint2 packed = ld_stream_ef_u64(reinterpret_cast<const uint2*>(plane + 1) + index, policy);
    return make_uint4(expand_four_indices(table, packed.x), expand_four_indices(table, packed.x >> 16),
                      expand_four_indices(table, packed.y), expand_four_indices(table, packed.y >> 16));
}

// The remaining MXFP8 paths use the same logical 16-weight vector offsets for
// either storage format. In the indexed specialization only the payload is halved.
template<bool Indexed>
struct Mxfp8Row {
    const uint4* plane;
    size_t base;
    uint4 table;

    __device__ Mxfp8Row(const uint4* weights, size_t offset) : plane(weights), base(offset) {
        if constexpr (Indexed) table = weights[0];
    }
    __device__ __forceinline__ uint4 operator[](unsigned column) const {
        if constexpr (Indexed) return load_indexed_mxfp8(plane, table, base + column);
        return plane[base + column];
    }
};

template<bool Indexed>
struct Mxfp8RowEf {
    const uint4* plane;
    size_t base;
    uint4 table;
    uint64_t policy;

    __device__ Mxfp8RowEf(const uint4* weights, size_t offset, uint64_t evict_pol)
        : plane(weights), base(offset), policy(evict_pol) {
        if constexpr (Indexed) table = weights[0];
    }
    __device__ __forceinline__ uint4 operator[](unsigned column) const {
        if constexpr (Indexed) return load_indexed_mxfp8_ef(plane, table, base + column, policy);
        return ld_stream_ef_u128(plane + base + column, policy);
    }
};

#define INK2_INDEXED_KERNEL(name, bounds, params, args) \
    template<bool PackedScales, bool Indexed> __device__ __forceinline__ void name##_impl params; \
    extern "C" __global__ bounds void name params { name##_impl<false, false> args; } \
    extern "C" __global__ bounds void name##_packed_scales params { name##_impl<true, false> args; } \
    extern "C" __global__ bounds void name##_u4 params { name##_impl<false, true> args; } \
    extern "C" __global__ bounds void name##_u4_packed_scales params { name##_impl<true, true> args; } \
    template<bool PackedScales, bool Indexed> __device__ __forceinline__ void name##_impl params

template<bool PackedScales, bool Indexed>
__device__ __forceinline__ void mxfp8_up_situ_body(
    const uint4* __restrict__ w13_u128,    // [128, 2304, 144]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 18]
    const float4* __restrict__ x4,         // [576]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out) {
    __shared__ float4 smem_x4[576];
    __shared__ float smem_gu[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k = blockIdx.y;
    const int m = blockIdx.x * 4 + (warp_id >> 1);
    const int is_up = warp_id & 1;
    const int r = m * 2 + is_up;

    pdl_wait();
    x4 = pdl_in(x4);
    sel_ids = pdl_in(sel_ids);

    smem_x4[tid] = x4[tid];
    smem_x4[tid + 256] = x4[tid + 256];
    if (tid < 64) {
        smem_x4[tid + 512] = x4[tid + 512];
    }
    const int ex = sel_ids[k];
    const size_t row_idx = static_cast<size_t>(ex) * (2u * kFf) + r;
    const uint64_t evict_pol = make_l2_evict_first_policy();
    const Mxfp8RowEf<Indexed> row_fp8(w13_u128, row_idx * 144u, evict_pol);
    const unsigned sc_start = static_cast<unsigned>(row_idx * 18u);

    uint4 wp[4];
    float esc[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u16 = lane + 32 * it;
        wp[it] = row_fp8[u16];
        const int blk32 = u16 >> 1;
        uint32_t s4 = expert_scale_word_ef<PackedScales, 3, 112>(s13_u32, sc_start + (blk32 >> 2), evict_pol);
        esc[it] = __uint_as_float(((s4 >> ((blk32 & 3) * 8)) & 0xFFu) << 23);
    }
    uint4 wp4 = make_uint4(0u, 0u, 0u, 0u);
    float esc4 = 0.0f;
    if (lane < 16) {
        const int u16 = lane + 128;
        wp4 = row_fp8[u16];
        const int blk32 = u16 >> 1;
        uint32_t s4 = expert_scale_word_ef<PackedScales, 3, 112>(s13_u32, sc_start + (blk32 >> 2), evict_pol);
        esc4 = __uint_as_float(((s4 >> ((blk32 & 3) * 8)) & 0xFFu) << 23);
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[it], smem_x4 + (lane + 32 * it) * 4), esc[it], acc);
    }
    if (lane < 16) {
        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp4, smem_x4 + (lane + 128) * 4), esc4, acc);
    }
    float dot = warp_sum(acc);
    if (lane == 0) {
        smem_gu[warp_id] = dot;
    }
    __syncthreads();
    pdl_trigger();
    if (lane == 0 && is_up == 0) {
        float g = smem_gu[warp_id];
        float u = smem_gu[warp_id + 1];
        float situ = 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
        act_out[k * kFf + m] = situ;
    }
}

INK2_SCALE_KERNEL(ink2_moe_mxfp8_up_situ, (    const uint4* __restrict__ w13_u128,    // [128, 2304, 144]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 18]
    const float4* __restrict__ x4,         // [576]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out),
    (w13_u128, s13_u32, x4, sel_ids, act_out)) {
    mxfp8_up_situ_body<PackedScales, false>(w13_u128, s13_u32, x4, sel_ids, act_out);
}

INK2_SCALE_KERNEL(ink2_moe_mxfp8_up_situ_u4, (    const uint4* __restrict__ w13_u128,    // [128, 2304, 144]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 18]
    const float4* __restrict__ x4,         // [576]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out),
    (w13_u128, s13_u32, x4, sel_ids, act_out)) {
    mxfp8_up_situ_body<PackedScales, true>(w13_u128, s13_u32, x4, sel_ids, act_out);
}

INK2_INDEXED_KERNEL(ink2_moe_mxfp8_down, , (
    const uint4* __restrict__ w2_u128,     // [128, 2304, 72]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 9]
    const float4* __restrict__ act4,       // [8, 288]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    float* __restrict__ moe_out),
    (w2_u128, s2_u32, act4, sel_ids, sel_wts, moe_out)) {         // [2304]
    pdl_wait();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= kD) return;

    float sum_y = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int ex = sel_ids[k];
        const size_t r_idx = static_cast<size_t>(ex) * kD + row;
        float dot = warp_dot_mxfp8_u128_row<PackedScales>(
            Mxfp8Row<Indexed>(w2_u128, r_idx * 72u),
            s2_u32, r_idx * 9u,
            act4 + k * 288,
            72,
            lane);
        sum_y = __fmaf_rn(dot, sel_wts[k], sum_y);
    }
    if (lane == 0) {
        moe_out[row] = sum_y;
    }
}

// Expert-parallel MXFP8 MoE Down (`Grid: 1152`, `Block: 256`, `2` output rows/CTA, `0-ULP` exact!):
// Warp `k` owns selected expert `k`; since `router_topk8` completed prior to `mxfp8_up_situ`,
// `sel_ids[k]` is already visible before `pdl_wait()`, allowing `w2` weights to stream during `up_situ`'s tail!
INK2_INDEXED_KERNEL(ink2_moe_mxfp8_down_xw, , (
    const uint4* __restrict__ w2_u128,     // [128, 2304, 72]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 9]
    const float4* __restrict__ act4,       // [8, 288]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    float* __restrict__ moe_out),
    (w2_u128, s2_u32, act4, sel_ids, sel_wts, moe_out)) {
    constexpr int kRows = leansonic::verified::kInk2Rows2_1520;
    __shared__ float smem_dot[kRows][kTopK];

    const int tid = threadIdx.x;
    const int k = tid >> 5;
    const int lane = tid & 31;
    const int ex = ld_ca_i32(sel_ids + k);
    const int row0 = blockIdx.x * kRows;
    const bool tail = (lane < 8);

    uint4 wp[kRows][2];
    uint4 wp_tail[kRows];
    float esc[kRows][2];
    float esc_tail[kRows];
    const uint64_t evict_pol = make_l2_evict_first_policy();
    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const size_t r_idx = static_cast<size_t>(ex) * kD + (row0 + r);
        const Mxfp8RowEf<Indexed> row_fp8(w2_u128, r_idx * 72u, evict_pol);
        const unsigned sc_start = static_cast<unsigned>(r_idx * 9u);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u16 = lane + 32 * it;
            wp[r][it] = row_fp8[u16];
            const int blk32 = u16 >> 1;
            uint32_t s4 = expert_scale_word_ef<PackedScales, 3, 112>(s2_u32, sc_start + (blk32 >> 2), evict_pol);
            esc[r][it] = __uint_as_float(((s4 >> ((blk32 & 3) * 8)) & 0xFFu) << 23);
        }
        if (tail) {
            const int u16 = lane + 64;
            wp_tail[r] = row_fp8[u16];
            const int blk32 = u16 >> 1;
            uint32_t s4 = expert_scale_word_ef<PackedScales, 3, 112>(s2_u32, sc_start + (blk32 >> 2), evict_pol);
            esc_tail[r] = __uint_as_float(((s4 >> ((blk32 & 3) * 8)) & 0xFFu) << 23);
        }
    }

    pdl_wait();
    act4 = pdl_in(act4);
    sel_wts = pdl_in(sel_wts);

    const float4* ak = act4 + k * 288;
    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        float acc = 0.0f;
        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[r][0], ak + lane * 4), esc[r][0], acc);
        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[r][1], ak + (lane + 32) * 4), esc[r][1], acc);
        if (tail) {
            acc = __fmaf_rn(dot_mxfp8_u128_exact(wp_tail[r], ak + (lane + 64) * 4), esc_tail[r], acc);
        }
        const float dot = warp_sum(acc);
        if (lane == 0) smem_dot[r][k] = dot;
    }
    __syncthreads();
    pdl_trigger();
    if (tid < kRows) {
        float sum_y = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kTopK; ++kk) {
            sum_y = __fmaf_rn(smem_dot[tid][kk], sel_wts[kk], sum_y);
        }
        moe_out[row0 + tid] = sum_y;
    }
}

// ----------------------------------------------------------------------------
// 12. Wave 1 Optimizations (`<= 42` Regs SM120 Full-Occupancy Verified!):
//     Planar `Q8_64` 2-Rows/Warp `__dp4a` GEMV (`38` regs -> `48` warps/SM!) &
//     Wide `uint4` (`16B` `LDG.E.128`) `__dp4a` `NVFP4` MoE (`Grid (288,8)` & `288`!)
// ----------------------------------------------------------------------------

extern "C" __global__ void ink2_quant_q8_64(
    const float* __restrict__ x,
    uint32_t* __restrict__ out_q8_u32, // [cols / 4]
    float* __restrict__ out_sc64) {    // [cols / 64]
    pdl_wait();
    __shared__ float smem_max[2];
    __shared__ float smem_inv;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float v = x[blk * 64 + tid];
    float amax = fabsf(v);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    if (lane == 0) smem_max[warp_id] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(smem_max[0], smem_max[1]);
        out_sc64[blk] = m * (1.0f / 127.0f);
        smem_inv = (m > 0.0f) ? (127.0f * ptx_rcp(m)) : 0.0f;
    }
    __syncthreads();

    int q = __float2int_rn(v * smem_inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    uint32_t p4 = qb
        | (__shfl_sync(0xFFFFFFFFu, qb, lane + 1) << 8)
        | (__shfl_sync(0xFFFFFFFFu, qb, lane + 2) << 16)
        | (__shfl_sync(0xFFFFFFFFu, qb, lane + 3) << 24);
    if ((lane & 3) == 0) {
        out_q8_u32[blk * 16 + warp_id * 8 + (lane >> 2)] = p4;
    }
}

extern "C" __global__ void ink2_quant_q8_16_packed(
    const float* __restrict__ x,       // [n_vecs, cols]
    uint32_t* __restrict__ out_q8_u32, // [n_vecs, cols / 4]
    float* __restrict__ out_sc16,      // [n_vecs, cols / 16]
    int32_t cols) {
    // Each half warp quantizes one independent 16-value group.
    const int blk16 = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int lane = threadIdx.x & 15;
    const int vec_id = blockIdx.y;
    pdl_wait();
    pdl_trigger();
    x = pdl_in(x);
    const unsigned active = __ballot_sync(0xffffffffu, blk16 < cols / 16);
    if (blk16 >= cols / 16) return;
    float v = x[vec_id * cols + blk16 * 16 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(active, amax, mask, 16));
    }
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    uint32_t p4 = qb
        | (__shfl_sync(active, qb, lane + 1, 16) << 8)
        | (__shfl_sync(active, qb, lane + 2, 16) << 16)
        | (__shfl_sync(active, qb, lane + 3, 16) << 24);
    if ((lane & 3) == 0) {
        out_q8_u32[(vec_id * (cols >> 2)) + blk16 * 4 + (lane >> 2)] = p4;
    }
    if (lane == 0) {
        out_sc16[vec_id * (cols >> 4) + blk16] = sc;
    }
}

// Planar `Q8_64` SMEM-Staged 2-Rows-Per-Warp `__dp4a` GEMV (`16` rows/CTA, `38 <= 42` regs -> `48` warps/SM!)
extern "C" __global__ void ink2_q8_dp4a_gemv(
    const uint4* __restrict__ w_q8_u128,   // [rows, cols / 16]
    const float* __restrict__ w_sc64,      // [rows, cols / 64]
    const uint4* __restrict__ x_q8_u128,   // [cols / 16]
    const float* __restrict__ x_sc64,      // [cols / 64]
    float* __restrict__ y,                 // [rows]
    int32_t rows,
    int32_t cols,
    float softcap) {
    pdl_wait();
    __shared__ uint4 smem_x[192];  // max `3072 / 16 = 192` (`3,072` B)
    __shared__ float smem_xsc[48]; // max `3072 / 64 = 48`  (`192` B)

    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int cols16 = cols >> 4;
    const int cols64 = cols >> 6;

    for (int i = tid; i < cols16; i += 256) {
        smem_x[i] = x_q8_u128[i];
    }
    if (tid < cols64) {
        smem_xsc[tid] = x_sc64[tid];
    }
    __syncthreads();

    const int row0 = (blockIdx.x * 8 + warp_id) * 2;
    if (row0 >= rows) return;
    const bool has_row1 = (row0 + 1 < rows);

    const uint4* w_r0 = w_q8_u128 + static_cast<size_t>(row0) * cols16;
    const uint4* w_r1 = has_row1 ? (w_r0 + cols16) : w_r0;
    const float* s_r0 = w_sc64 + static_cast<size_t>(row0) * cols64;
    const float* s_r1 = has_row1 ? (s_r0 + cols64) : s_r0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int c16 = lane; c16 < cols16; c16 += 32) {
        uint4 xq = smem_x[c16];
        float xsc = smem_xsc[c16 >> 2];

        uint4 w0 = w_r0[c16];
        int d0 = __dp4a(static_cast<int>(w0.x), static_cast<int>(xq.x), 0);
        d0 = __dp4a(static_cast<int>(w0.y), static_cast<int>(xq.y), d0);
        d0 = __dp4a(static_cast<int>(w0.z), static_cast<int>(xq.z), d0);
        d0 = __dp4a(static_cast<int>(w0.w), static_cast<int>(xq.w), d0);
        acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(s_r0[c16 >> 2], xsc), acc0);

        if (has_row1) {
            uint4 w1 = w_r1[c16];
            int d1 = __dp4a(static_cast<int>(w1.x), static_cast<int>(xq.x), 0);
            d1 = __dp4a(static_cast<int>(w1.y), static_cast<int>(xq.y), d1);
            d1 = __dp4a(static_cast<int>(w1.z), static_cast<int>(xq.z), d1);
            d1 = __dp4a(static_cast<int>(w1.w), static_cast<int>(xq.w), d1);
            acc1 = __fmaf_rn(static_cast<float>(d1), __fmul_rn(s_r1[c16 >> 2], xsc), acc1);
        }
    }

    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        if (softcap > 0.0f) {
            float inv_sc = ptx_rcp(softcap);
            acc0 = softcap * ptx_tanh(acc0 * inv_sc);
            acc1 = softcap * ptx_tanh(acc1 * inv_sc);
        }
        y[row0] = acc0;
        if (has_row1) y[row0 + 1] = acc1;
    }
}

// `ink2_q8_dp4a_gemv` specialised for `cols = 3072` (the attention output projection `wo`,
// 2,304 x 3,072): each lane loads all 6 of its weight `uint4`s for both rows before the
// `__dp4a` / FMA chain. Same lanes, same per-lane order (c16 = lane + 32 i) and the same
// `warp_sum`, so the output is bit-identical; only the loads are hoisted.
extern "C" __global__ void ink2_q8_dp4a_gemv_c3072(
    const uint4* __restrict__ w_q8_u128,   // [rows, 192]
    const float* __restrict__ w_sc64,      // [rows, 48]
    const uint4* __restrict__ x_q8_u128,   // [192]
    const float* __restrict__ x_sc64,      // [48]
    float* __restrict__ y,                 // [rows]
    int32_t rows,
    int32_t cols,
    float softcap) {
    constexpr int kCols16 = leansonic::verified::kInk2Cols16Q_1520;
    constexpr int kCols64 = leansonic::verified::kInk2Cols64Q_1520;
    constexpr int kIters = leansonic::verified::kInk2ItersQ_1520;
    __shared__ uint4 smem_x[kCols16];
    __shared__ float smem_xsc[kCols64];

    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    (void)cols;

    const int row0 = (blockIdx.x * 8 + warp_id) * 2;
    const bool has_row0 = (row0 < rows);
    const bool has_row1 = (row0 + 1 < rows);

    uint4 w0[kIters], w1[kIters];
    float ws0[kIters], ws1[kIters];
    if (has_row0) {
        const uint4* w_r0 = w_q8_u128 + static_cast<size_t>(row0) * kCols16;
        const uint4* w_r1 = has_row1 ? (w_r0 + kCols16) : w_r0;
        const float* s_r0 = w_sc64 + static_cast<size_t>(row0) * kCols64;
        const float* s_r1 = has_row1 ? (s_r0 + kCols64) : s_r0;
        #pragma unroll
        for (int i = 0; i < kIters; ++i) {
            const int c16 = lane + 32 * i;
            w0[i] = w_r0[c16];
            w1[i] = w_r1[c16];
            ws0[i] = s_r0[c16 >> 2];
            ws1[i] = s_r1[c16 >> 2];
        }
    }

    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc64 = pdl_in(x_sc64);

    if (tid < kCols16) smem_x[tid] = x_q8_u128[tid];
    if (tid < kCols64) smem_xsc[tid] = x_sc64[tid];
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has_row0) {
        #pragma unroll
        for (int i = 0; i < kIters; ++i) {
            const int c16 = lane + 32 * i;
            uint4 xq = smem_x[c16];
            float xsc = smem_xsc[c16 >> 2];

            int d0 = __dp4a(static_cast<int>(w0[i].x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(w0[i].y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(w0[i].z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(w0[i].w), static_cast<int>(xq.w), d0);
            acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0[i], xsc), acc0);

            if (has_row1) {
                int d1 = __dp4a(static_cast<int>(w1[i].x), static_cast<int>(xq.x), 0);
                d1 = __dp4a(static_cast<int>(w1[i].y), static_cast<int>(xq.y), d1);
                d1 = __dp4a(static_cast<int>(w1[i].z), static_cast<int>(xq.z), d1);
                d1 = __dp4a(static_cast<int>(w1[i].w), static_cast<int>(xq.w), d1);
                acc1 = __fmaf_rn(static_cast<float>(d1), __fmul_rn(ws1[i], xsc), acc1);
            }
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
    }
    pdl_trigger();
    if (has_row0 && lane == 0) {
        if (softcap > 0.0f) {
            float inv_sc = ptx_rcp(softcap);
            acc0 = softcap * ptx_tanh(acc0 * inv_sc);
            acc1 = softcap * ptx_tanh(acc1 * inv_sc);
        }
        y[row0] = acc0;
        if (has_row1) y[row0 + 1] = acc1;
    }
}

// 1-Row/Warp `c3072` (`Grid: 288`, `Block: 256`, `<= 40` regs -> `6` CTAs/SM = `48` warps/SM):
// Doubles grid CTAs from `144` to `288` on `wo` (`2304 x 3072`), eliminating `76`-SM Wave-2 starvation
// on 110-SM RTX PRO 5000 while preserving `0-ULP` bitwise identity!
extern "C" __global__ __launch_bounds__(256, 6) void ink2_q8_dp4a_gemv_c3072_r1(
    const uint4* __restrict__ w_q8_u128,   // [rows, 192]
    const float* __restrict__ w_sc64,      // [rows, 48]
    const uint4* __restrict__ x_q8_u128,   // [192]
    const float* __restrict__ x_sc64,      // [48]
    float* __restrict__ y,                 // [rows]
    int32_t rows,
    int32_t cols,
    float softcap) {
    constexpr int kCols16 = leansonic::verified::kInk2Cols16Q_1520;
    constexpr int kCols64 = leansonic::verified::kInk2Cols64Q_1520;
    constexpr int kIters = leansonic::verified::kInk2ItersQ_1520; // 6
    __shared__ uint4 smem_x[kCols16];
    __shared__ float smem_xsc[kCols64];

    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    (void)cols;

    const int row = blockIdx.x * 8 + warp_id;
    const bool has_row = (row < rows);

    uint4 w0[kIters];
    float ws0[kIters];
    if (has_row) {
        const uint4* w_r0 = w_q8_u128 + static_cast<size_t>(row) * kCols16;
        const float* s_r0 = w_sc64 + static_cast<size_t>(row) * kCols64;
        #pragma unroll
        for (int i = 0; i < kIters; ++i) {
            const int c16 = lane + 32 * i;
            w0[i] = w_r0[c16];
            ws0[i] = s_r0[c16 >> 2];
        }
    }

    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc64 = pdl_in(x_sc64);

    if (tid < kCols16) smem_x[tid] = x_q8_u128[tid];
    if (tid < kCols64) smem_xsc[tid] = x_sc64[tid];
    __syncthreads();

    float acc0 = 0.0f;
    if (has_row) {
        #pragma unroll
        for (int i = 0; i < kIters; ++i) {
            const int c16 = lane + 32 * i;
            uint4 xq = smem_x[c16];
            float xsc = smem_xsc[c16 >> 2];

            int d0 = __dp4a(static_cast<int>(w0[i].x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(w0[i].y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(w0[i].z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(w0[i].w), static_cast<int>(xq.w), d0);
            acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0[i], xsc), acc0);
        }
        acc0 = warp_sum(acc0);
    }
    pdl_trigger();
    if (has_row && lane == 0) {
        if (softcap > 0.0f) {
            acc0 = softcap * ptx_tanh(acc0 * ptx_rcp(softcap));
        }
        y[row] = acc0;
    }
}

// `ink2_q8_dp4a_gemv` specialised for `cols = 2304` (`wq_all` 8,600 x 2,304 and `unembed` 200,058 x 2,304):
// Hoists all 4 full + 1 half-warp (`lane < 16`) weight `uint4`s and scales BEFORE `pdl_wait()`,
// preserving exact per-lane accumulation order (`c16 = lane + 32*i`) and `0-ULP` bitwise identity!
extern "C" __global__ void ink2_q8_dp4a_gemv_c2304(
    const uint4* __restrict__ w_q8_u128,   // [rows, 144]
    const float* __restrict__ w_sc64,      // [rows, 36]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc64,      // [36]
    float* __restrict__ y,                 // [rows]
    int32_t rows,
    int32_t cols,
    float softcap) {
    constexpr int kCols16 = leansonic::verified::kInk2Cols16D_1520; // 144 = 4 * 32 + 16
    constexpr int kCols64 = leansonic::verified::kInk2Cols64D_1520; // 36
    __shared__ uint4 smem_x[kCols16];
    __shared__ float smem_xsc[kCols64];

    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    (void)cols;

    const int row0 = (blockIdx.x * 8 + warp_id) * 2;
    const bool has_row0 = (row0 < rows);
    const bool has_row1 = (row0 + 1 < rows);
    const bool tail16 = (lane < 16);

    uint4 w0[4], w1[4];
    float ws0[4], ws1[4];
    uint4 w0_4 = make_uint4(0u, 0u, 0u, 0u), w1_4 = w0_4;
    float ws0_4 = 0.0f, ws1_4 = 0.0f;
    if (has_row0) {
        const uint4* w_r0 = w_q8_u128 + static_cast<size_t>(row0) * kCols16;
        const uint4* w_r1 = has_row1 ? (w_r0 + kCols16) : w_r0;
        const float* s_r0 = w_sc64 + static_cast<size_t>(row0) * kCols64;
        const float* s_r1 = has_row1 ? (s_r0 + kCols64) : s_r0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            w0[i] = w_r0[c16];
            w1[i] = w_r1[c16];
            ws0[i] = s_r0[c16 >> 2];
            ws1[i] = s_r1[c16 >> 2];
        }
        if (tail16) {
            const int c16 = lane + 128;
            w0_4 = w_r0[c16];
            w1_4 = w_r1[c16];
            ws0_4 = s_r0[c16 >> 2];
            ws1_4 = s_r1[c16 >> 2];
        }
    }

    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc64 = pdl_in(x_sc64);

    if (tid < kCols16) smem_x[tid] = x_q8_u128[tid];
    if (tid < kCols64) smem_xsc[tid] = x_sc64[tid];
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has_row0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            uint4 xq = smem_x[c16];
            float xsc = smem_xsc[c16 >> 2];

            int d0 = __dp4a(static_cast<int>(w0[i].x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(w0[i].y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(w0[i].z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(w0[i].w), static_cast<int>(xq.w), d0);
            acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0[i], xsc), acc0);

            if (has_row1) {
                int d1 = __dp4a(static_cast<int>(w1[i].x), static_cast<int>(xq.x), 0);
                d1 = __dp4a(static_cast<int>(w1[i].y), static_cast<int>(xq.y), d1);
                d1 = __dp4a(static_cast<int>(w1[i].z), static_cast<int>(xq.z), d1);
                d1 = __dp4a(static_cast<int>(w1[i].w), static_cast<int>(xq.w), d1);
                acc1 = __fmaf_rn(static_cast<float>(d1), __fmul_rn(ws1[i], xsc), acc1);
            }
        }
        if (tail16) {
            const int c16 = lane + 128;
            uint4 xq = smem_x[c16];
            float xsc = smem_xsc[c16 >> 2];

            int d0 = __dp4a(static_cast<int>(w0_4.x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(w0_4.y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(w0_4.z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(w0_4.w), static_cast<int>(xq.w), d0);
            acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0_4, xsc), acc0);

            if (has_row1) {
                int d1 = __dp4a(static_cast<int>(w1_4.x), static_cast<int>(xq.x), 0);
                d1 = __dp4a(static_cast<int>(w1_4.y), static_cast<int>(xq.y), d1);
                d1 = __dp4a(static_cast<int>(w1_4.z), static_cast<int>(xq.z), d1);
                d1 = __dp4a(static_cast<int>(w1_4.w), static_cast<int>(xq.w), d1);
                acc1 = __fmaf_rn(static_cast<float>(d1), __fmul_rn(ws1_4, xsc), acc1);
            }
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
    }
    pdl_trigger();
    if (has_row0 && lane == 0) {
        if (softcap > 0.0f) {
            float inv_sc = ptx_rcp(softcap);
            acc0 = softcap * ptx_tanh(acc0 * inv_sc);
            acc1 = softcap * ptx_tanh(acc1 * inv_sc);
        }
        y[row0] = acc0;
        if (has_row1) y[row0 + 1] = acc1;
    }
}

// 1-Row/Warp `c2304` (`Grid: ceil(rows / 8)`, `Block: 256`, `<= 40` regs -> `6` CTAs/SM = `48` warps/SM):
// Turns `538`-CTA `wq_all` (`440 + 98` Wave-2 tail starvation at `63` regs) into `1,075` CTAs
// (`660 + 415` at `6` CTAs/SM on PRO 5000) while preserving exact `0-ULP` identity!
extern "C" __global__ __launch_bounds__(256, 5) void ink2_q8_dp4a_gemv_c2304_r1(
    const uint4* __restrict__ w_q8_u128,   // [rows, 144]
    const float* __restrict__ w_sc64,      // [rows, 36]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc64,      // [36]
    float* __restrict__ y,                 // [rows]
    int32_t rows,
    int32_t cols,
    float softcap) {
    constexpr int kCols16 = leansonic::verified::kInk2Cols16D_1520; // 144 = 4 * 32 + 16
    constexpr int kCols64 = leansonic::verified::kInk2Cols64D_1520; // 36
    __shared__ uint4 smem_x[kCols16];
    __shared__ float smem_xsc[kCols64];

    const int tid = threadIdx.x; // 256
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    (void)cols;

    const int row = blockIdx.x * 8 + warp_id;
    const bool has_row = (row < rows);
    const bool tail16 = (lane < 16);

    uint4 w0[4];
    float ws0[4];
    uint4 w0_4 = make_uint4(0u, 0u, 0u, 0u);
    float ws0_4 = 0.0f;
    if (has_row) {
        const uint4* w_r0 = w_q8_u128 + static_cast<size_t>(row) * kCols16;
        const float* s_r0 = w_sc64 + static_cast<size_t>(row) * kCols64;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            w0[i] = w_r0[c16];
            ws0[i] = s_r0[c16 >> 2];
        }
        if (tail16) {
            const int c16 = lane + 128;
            w0_4 = w_r0[c16];
            ws0_4 = s_r0[c16 >> 2];
        }
    }

    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc64 = pdl_in(x_sc64);

    if (tid < kCols16) smem_x[tid] = x_q8_u128[tid];
    if (tid < kCols64) smem_xsc[tid] = x_sc64[tid];
    __syncthreads();

    float acc0 = 0.0f;
    if (has_row) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            uint4 xq = smem_x[c16];
            float xsc = smem_xsc[c16 >> 2];
            int d0 = __dp4a(static_cast<int>(w0[i].x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(w0[i].y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(w0[i].z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(w0[i].w), static_cast<int>(xq.w), d0);
            acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0[i], xsc), acc0);
        }
        if (tail16) {
            const int c16 = lane + 128;
            uint4 xq = smem_x[c16];
            float xsc = smem_xsc[c16 >> 2];
            int d0 = __dp4a(static_cast<int>(w0_4.x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(w0_4.y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(w0_4.z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(w0_4.w), static_cast<int>(xq.w), d0);
            acc0 = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0_4, xsc), acc0);
        }
        acc0 = warp_sum(acc0);
    }
    pdl_trigger();
    if (has_row && lane == 0) {
        if (softcap > 0.0f) {
            acc0 = softcap * ptx_tanh(acc0 * ptx_rcp(softcap));
        }
        y[row] = acc0;
    }
}

template<bool PackedScales>
__device__ __forceinline__ float lane_dot_nvfp4_dp4a_u128_row(
    const uint4* __restrict__ row_u128,         // [n_u128] (`16B` = `32` nibbles = `2` blocks of 16!)
    const uint32_t* __restrict__ row_scale_u32, unsigned scale_start, // [n_u128 / 2]
    const uint4* __restrict__ xq16,        // [n_u128 * 2]
    const float* __restrict__ xsc16,       // [n_u128 * 2]
    int n_u128,
    int lane) {
    float acc = 0.0f;
    for (int u16 = lane; u16 < n_u128; u16 += 32) {
        uint4 pk16 = row_u128[u16];
        uint32_t sc4 = expert_scale_word<PackedScales, 6, 64>(row_scale_u32, scale_start + (u16 >> 1));
        int sh = (u16 & 1) * 16;
        float s0 = __fmul_rn(e4m3_byte_to_f32((sc4 >> sh) & 0xFFu) * 0.5f, xsc16[u16 * 2]);
        float s1 = __fmul_rn(e4m3_byte_to_f32((sc4 >> (sh + 8)) & 0xFFu) * 0.5f, xsc16[u16 * 2 + 1]);

        uint4 xq0 = xq16[u16 * 2];
        uint4 xq1 = xq16[u16 * 2 + 1];
        int d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x & 0xFFFFu)), static_cast<int>(xq0.x), 0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x >> 16)), static_cast<int>(xq0.y), d0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y & 0xFFFFu)), static_cast<int>(xq0.z), d0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y >> 16)), static_cast<int>(xq0.w), d0);
        int d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z & 0xFFFFu)), static_cast<int>(xq1.x), 0);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z >> 16)), static_cast<int>(xq1.y), d1);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w & 0xFFFFu)), static_cast<int>(xq1.z), d1);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w >> 16)), static_cast<int>(xq1.w), d1);
        acc = __fmaf_rn(static_cast<float>(d1), s1, __fmaf_rn(static_cast<float>(d0), s0, acc));
    }
    return acc;
}

template<bool PackedScales>
__device__ __forceinline__ float warp_dot_nvfp4_dp4a_u128_row(
    const uint4* __restrict__ row_u128,         // [n_u128] (`16B` = `32` nibbles = `2` blocks of 16!)
    const uint32_t* __restrict__ row_scale_u32, unsigned scale_start, // [n_u128 / 2]
    const uint4* __restrict__ smem_xq16,        // [n_u128 * 2]
    const float* __restrict__ smem_xsc16,       // [n_u128 * 2]
    int n_u128,
    int lane) {
    return warp_sum(lane_dot_nvfp4_dp4a_u128_row<PackedScales>(
        row_u128, row_scale_u32, scale_start, smem_xq16, smem_xsc16, n_u128, lane));
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_up_situ, (
    const uint4* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out),
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, act_out)) {         // [8, 1152]
    __shared__ uint4 smem_xq[144];
    __shared__ float smem_xsc[144];
    __shared__ float smem_gu[8];

    const int tid = threadIdx.x;
    if (tid < 144) {
        smem_xq[tid] = x_q8_u128[tid];
        smem_xsc[tid] = x_sc16[tid];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k = blockIdx.y;
    const int m = blockIdx.x * 4 + (warp_id >> 1);
    const int is_up = warp_id & 1;
    const int r = m * 2 + is_up;
    const int ex = sel_ids[k];

    const size_t row_idx = static_cast<size_t>(ex) * (2u * kFf) + r;
    float dot = warp_dot_nvfp4_dp4a_u128_row<PackedScales>(
        w13_u128 + row_idx * 72u,
        s13_u32, row_idx * 36u,
        smem_xq,
        smem_xsc,
        72,
        lane);
    if (lane == 0) {
        smem_gu[warp_id] = dot * (a13[ex] * (1.0f / 2688.0f));
    }
    __syncthreads();
    if (lane == 0 && is_up == 0) {
        float g = smem_gu[warp_id];
        float u = smem_gu[warp_id + 1];
        float situ = 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
        act_out[k * kFf + m] = situ;
    }
}

// Four pair selectors produce eight E2M1 nibbles. Selector 15 replicates
// the high bit of byte 7 (0xf7), producing the ninth possible pair, 0xff.
__device__ __forceinline__ unsigned ternary_nibbles(unsigned selectors) {
    unsigned weights;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(weights)
        : "r"(0x700f0700u), "r"(0xf7f07f77u), "r"(selectors));
    return weights;
}

__device__ __forceinline__ unsigned ternary_four_s8(unsigned nibbles) {
    // Low three bits after shifting each E2M1 nibble: 0 -> 0, 7 -> 3, 15 -> 7.
    return __byte_perm(0x0c000000u, 0xf4000000u, (nibbles >> 1) & 0x7777u);
}

__device__ __forceinline__ int ternary_block_dp4a(unsigned codes, uint4 activation) {
    const unsigned lo = ternary_nibbles(codes);
    const unsigned hi = ternary_nibbles(codes >> 16);
    int dot = __dp4a(static_cast<int>(ternary_four_s8(lo)), static_cast<int>(activation.x), 0);
    dot = __dp4a(static_cast<int>(ternary_four_s8(lo >> 16)), static_cast<int>(activation.y), dot);
    dot = __dp4a(static_cast<int>(ternary_four_s8(hi)), static_cast<int>(activation.z), dot);
    return __dp4a(static_cast<int>(ternary_four_s8(hi >> 16)), static_cast<int>(activation.w), dot);
}

template<class Weight>
__device__ __forceinline__ float accum_nvfp4_dp4a_u128_step(
    float acc,
    Weight pk16,
    uint32_t sc4,
    int u16,
    const uint4* xq16,
    const float* xsc16) {
    int sh = (u16 & 1) * 16;
    float s0 = __fmul_rn(e4m3_byte_to_f32((sc4 >> sh) & 0xFFu) * 0.5f, xsc16[u16 * 2]);
    float s1 = __fmul_rn(e4m3_byte_to_f32((sc4 >> (sh + 8)) & 0xFFu) * 0.5f, xsc16[u16 * 2 + 1]);
    uint4 xq0 = xq16[u16 * 2];
    uint4 xq1 = xq16[u16 * 2 + 1];
    int d0, d1;
    if constexpr (sizeof(Weight) == sizeof(uint2)) {
        d0 = ternary_block_dp4a(pk16.x, xq0);
        d1 = ternary_block_dp4a(pk16.y, xq1);
    } else {
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x & 0xFFFFu)), static_cast<int>(xq0.x), 0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x >> 16)), static_cast<int>(xq0.y), d0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y & 0xFFFFu)), static_cast<int>(xq0.z), d0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y >> 16)), static_cast<int>(xq0.w), d0);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z & 0xFFFFu)), static_cast<int>(xq1.x), 0);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z >> 16)), static_cast<int>(xq1.y), d1);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w & 0xFFFFu)), static_cast<int>(xq1.z), d1);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w >> 16)), static_cast<int>(xq1.w), d1);
    }
    return __fmaf_rn(static_cast<float>(d1), s1, __fmaf_rn(static_cast<float>(d0), s0, acc));
}

template<bool PackedScales, bool TriggerPdl = false>
__device__ __forceinline__ void nvfp4_half_warp_situ(
    const uint4* weights, const uint32_t* scales, unsigned scale_offset, float alpha,
    const uint4* x_q8_u128, const float* x_sc16, int lane, float* output) {
    const int index = lane & 15;
    const bool has4 = (index < 8);
    const int u0 = index;
    const int u1 = index + 16;
    const int u2 = index + 32;
    const int u3 = index + 48;
    const int u4 = index + 64;

    // Issue all 5 weight uint4 loads + scale words up front before the first __dp4a,
    // preserving exact per-half (lo: u0->u2->[u4], hi: u1->u3) 0-ULP accumulation order!
    const uint4 pk0 = weights[u0];
    const uint4 pk1 = weights[u1];
    const uint4 pk2 = weights[u2];
    const uint4 pk3 = weights[u3];
    uint4 pk4 = make_uint4(0u, 0u, 0u, 0u);
    if (has4) {
        pk4 = weights[u4];
    }
    const uint32_t sc0 = expert_scale_word<PackedScales, 6, 64>(scales, scale_offset + (u0 >> 1));
    const uint32_t sc1 = expert_scale_word<PackedScales, 6, 64>(scales, scale_offset + (u1 >> 1));
    const uint32_t sc2 = expert_scale_word<PackedScales, 6, 64>(scales, scale_offset + (u2 >> 1));
    const uint32_t sc3 = expert_scale_word<PackedScales, 6, 64>(scales, scale_offset + (u3 >> 1));
    uint32_t sc4 = 0u;
    if (has4) {
        sc4 = expert_scale_word<PackedScales, 6, 64>(scales, scale_offset + (u4 >> 1));
    }

    float lo = accum_nvfp4_dp4a_u128_step(0.0f, pk0, sc0, u0, x_q8_u128, x_sc16);
    lo = accum_nvfp4_dp4a_u128_step(lo, pk2, sc2, u2, x_q8_u128, x_sc16);
    if (has4) {
        lo = accum_nvfp4_dp4a_u128_step(lo, pk4, sc4, u4, x_q8_u128, x_sc16);
    }
    float hi = accum_nvfp4_dp4a_u128_step(0.0f, pk1, sc1, u1, x_q8_u128, x_sc16);
    hi = accum_nvfp4_dp4a_u128_step(hi, pk3, sc3, u3, x_q8_u128, x_sc16);

    float dot = lo + hi;
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, mask);
    }
    dot *= alpha * (1.0f / 2688.0f);
    const float u = __shfl_sync(0xffffffffu, dot, 16);
    if constexpr (TriggerPdl) {
        pdl_trigger();
    }
    if (lane == 0) {
        const float g = dot;
        *output =
            4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
    }
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_up_half, (
    const uint4* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out),
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, act_out)) {         // [8, 1152]
    // Four warps produce four channels. Each half warp handles one of the
    // two interleaved rows (gate/up), so their SiTU needs no CTA barrier.
    const int lane = threadIdx.x & 31;
    const int channel = blockIdx.x * 4 + threadIdx.x / 32;
    const int k = blockIdx.y;
    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc16 = pdl_in(x_sc16);
    sel_ids = pdl_in(sel_ids);
    const int ex = sel_ids[k];
    const size_t row = (static_cast<size_t>(ex) * kFf + channel) * 2 + (lane >> 4);
    nvfp4_half_warp_situ<PackedScales, true>(w13_u128 + row * 72u, s13_u32, row * 36u,
        a13[ex], x_q8_u128, x_sc16, lane, act_out + k * kFf + channel);
}

// Fused 16-Warp Half-Warp NVFP4 Gate/Up + In-Block `Q8_16` Epilogue (`Grid: (72, 8)`, `Block: 512`):
// Stages `x_q8_u128`/`x_sc16` (`2,880 B` SMEM, `2 * (2,944 + 1,024) = 7,936 B <= 8 KiB` -> `120 KiB` L1!)
// concurrently with all 5 `uint4` GDDR7 weight fetches (`pk0..pk4`) + 5 scale words BEFORE `__syncthreads()`,
// eliminating sequential `__dp4a` load stalls while preserving exact `0-ULP` arithmetic!
// Address of a logical row-major gate/up uint4 in a 256-row stage-major tile.
__device__ __forceinline__ size_t gate_stage_offset(size_t row, unsigned group) {
    const unsigned r = static_cast<unsigned>(row) & 255;
    const unsigned lane_row = (r / 16) * 16 + (r % 2) * 8 + (r % 16) / 2;
    return ((row / 256 * (kD / 64) + group / 2) * 256 + lane_row) * 2 + group % 2;
}

template<bool PackedScales, bool StageMajor = false, class Weight>
__device__ __forceinline__ void fused_gate_up_q8(
    const Weight* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    uint32_t* __restrict__ out_q8_u32,     // [8, 288]
    float* __restrict__ out_sc16) {
    __shared__ uint4 smem_xq[144];         // 2,304 B
    __shared__ float smem_xsc[144];        //   576 B
    __shared__ float smem_ch[16];          //    64 B -> 2,944 B user SMEM
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;          // 0..15
    const int lane = tid & 31;             // 0..31
    // A warp fetches one 512-byte slab of 16 consecutive physical rows.
    // Keep pairs of uint4 words together and distribute K over eight warps.
    const int physical_row = (warp_id & 8) * 2 + (lane >> 1);
    const int row_in_block = StageMajor
        ? (physical_row & 16) + ((physical_row & 7) << 1) + ((physical_row >> 3) & 1)
        : warp_id * 2 + (lane >> 4);
    const int index = StageMajor ? (warp_id & 7) * 2 + (lane & 1) : (lane & 15);
    const int blk16 = blockIdx.x;          // 0..71
    const int channel = blk16 * 16 + (row_in_block >> 1);
    const int k = blockIdx.y;              // 0..7
    const bool has4 = (index < 8);

    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc16 = pdl_in(x_sc16);
    sel_ids = pdl_in(sel_ids);

    if (tid < 144) {
        smem_xq[tid] = x_q8_u128[tid];
        smem_xsc[tid] = x_sc16[tid];
    }

    const int ex = sel_ids[k];
    const float alpha = a13[ex];
    const uint64_t evict_pol = make_l2_evict_first_policy();
    const size_t row = (static_cast<size_t>(ex) * kFf + channel) * 2 + (row_in_block & 1);
    auto weight = [&](unsigned u) {
        if constexpr (StageMajor) {
            return ld_stream_ef_weight(w13_u128 + gate_stage_offset(row, u), evict_pol);
        } else {
            return ld_stream_ef_weight(w13_u128 + (row * 72u + u), evict_pol);
        }
    };
    const unsigned sc_off = static_cast<unsigned>(row * 36u);

    const int u0 = index;
    const int u1 = index + 16;
    const int u2 = index + 32;
    const int u3 = index + 48;
    const int u4 = index + 64;

    const Weight pk0 = weight(u0);
    const Weight pk1 = weight(u1);
    const Weight pk2 = weight(u2);
    const Weight pk3 = weight(u3);
    Weight pk4{};
    if (has4) {
        pk4 = weight(u4);
    }
    const uint32_t sc0 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + (u0 >> 1), evict_pol);
    const uint32_t sc1 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + (u1 >> 1), evict_pol);
    const uint32_t sc2 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + (u2 >> 1), evict_pol);
    const uint32_t sc3 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + (u3 >> 1), evict_pol);
    uint32_t sc4 = 0u;
    if (has4) {
        sc4 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + (u4 >> 1), evict_pol);
    }

    __syncthreads();

    float lo = accum_nvfp4_dp4a_u128_step(0.0f, pk0, sc0, u0, smem_xq, smem_xsc);
    lo = accum_nvfp4_dp4a_u128_step(lo, pk2, sc2, u2, smem_xq, smem_xsc);
    if (has4) {
        lo = accum_nvfp4_dp4a_u128_step(lo, pk4, sc4, u4, smem_xq, smem_xsc);
    }
    float hi = accum_nvfp4_dp4a_u128_step(0.0f, pk1, sc1, u1, smem_xq, smem_xsc);
    hi = accum_nvfp4_dp4a_u128_step(hi, pk3, sc3, u3, smem_xq, smem_xsc);

    float dot = lo + hi;
    if constexpr (StageMajor) {
        // Transpose only the partial sums. The original XOR tree below then
        // reduces the same sixteen summands in exactly the same order.
        __shared__ float partial[32][17];
        partial[row_in_block][index] = dot;
        __syncthreads();
        dot = partial[warp_id * 2 + (lane >> 4)][lane & 15];
    }
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, mask);
    }
    dot *= alpha * (1.0f / 2688.0f);
    const float u = __shfl_sync(0xffffffffu, dot, 16);
    if (lane == 0) {
        const float g = dot;
        smem_ch[warp_id] =
            4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < 16) {
        const int lane16 = threadIdx.x;
        float v = smem_ch[lane16];
        float amax = fabsf(v);
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0x0000FFFFu, amax, mask, 16));
        }
        float sc = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        uint32_t p4 = qb
            | (__shfl_sync(0x0000FFFFu, qb, lane16 + 1, 16) << 8)
            | (__shfl_sync(0x0000FFFFu, qb, lane16 + 2, 16) << 16)
            | (__shfl_sync(0x0000FFFFu, qb, lane16 + 3, 16) << 24);
        if ((lane16 & 3) == 0) {
            out_q8_u32[(k * 288) + blk16 * 4 + (lane16 >> 2)] = p4;
        }
        if (lane16 == 0) {
            out_sc16[(k * 72) + blk16] = sc;
        }
    }
}

INK2_SCALE_KERNEL_LB(ink2_moe_nvfp4_dp4a_up_half_q8, 512, 2, (
    const uint4* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    uint32_t* __restrict__ out_q8_u32,     // [8, 288]
    float* __restrict__ out_sc16),         // [8, 72]
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16)) {
    fused_gate_up_q8<PackedScales>(w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16);
}

INK2_SCALE_KERNEL_LB(ink2_moe_nvfp4_dp4a_up_stage_q8, 512, 2, (
    const uint4* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    uint32_t* __restrict__ out_q8_u32,     // [8, 288]
    float* __restrict__ out_sc16),         // [8, 72]
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16)) {
    fused_gate_up_q8<PackedScales, true>(w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16);
}

INK2_SCALE_KERNEL_LB(ink2_moe_ternary_dp4a_up_half_q8, 512, 2, (
    const uint2* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    uint32_t* __restrict__ out_q8_u32,     // [8, 288]
    float* __restrict__ out_sc16),         // [8, 72]
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16)) {
    fused_gate_up_q8<PackedScales>(w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16);
}

// Copy contiguous spans of the selected host-backed rows before their dot products.
extern "C" __global__ void ink2_gather_nvfp4_up_192(
    const uint4* __restrict__ mapped, const int32_t* __restrict__ selected,
    uint4* __restrict__ staged, int first_channel) {
    pdl_wait();
    constexpr int vectors_per_channel = leansonic::verified::kInk2VecsPerCh1520;
    constexpr int tile_vectors = leansonic::verified::kInk2TileVecs1520;
    const int slot = blockIdx.y;
    const int first = (selected[slot] * kFf + first_channel) * vectors_per_channel;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tile_vectors;
         i += gridDim.x * blockDim.x) {
        staged[slot * tile_vectors + i] = mapped[first + i];
    }
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_up_half_staged, (
    const uint4* __restrict__ w13_u128,    // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,  // [128, 2304, 36]
    const float* __restrict__ a13,         // [128]
    const uint4* __restrict__ x_q8_u128,   // [144]
    const float* __restrict__ x_sc16,      // [144]
    const int32_t* __restrict__ sel_ids,   // [8]
    float* __restrict__ act_out, int first_channel),
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, act_out, first_channel)) {         // [8, 1152]
    // Four warps produce four channels. Each half warp handles one of the
    // two interleaved rows (gate/up), so their SiTU needs no CTA barrier.
    const int lane = threadIdx.x & 31;
    constexpr int tile_channels = leansonic::verified::kInk2TileCh1520;
    const int local_channel = blockIdx.x * 4 + threadIdx.x / 32;
    const int channel = first_channel + local_channel;
    const int k = blockIdx.y;
    const int ex = sel_ids[k];
    const size_t row = (static_cast<size_t>(ex) * kFf + channel) * 2 + (lane >> 4);
    const size_t staged_row = (k * tile_channels + local_channel) * 2 + (lane >> 4);
    nvfp4_half_warp_situ<PackedScales>(w13_u128 + staged_row * 72u, s13_u32, row * 36u,
        a13[ex], x_q8_u128, x_sc16, lane, act_out + k * kFf + channel);
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_down, (
    const uint4* __restrict__ w2_u128,     // [128, 2304, 36]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 18]
    const float* __restrict__ a2,          // [128]
    const uint4* __restrict__ act_q8_u128, // [8, 72]
    const float* __restrict__ act_sc16,    // [8, 72]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    float* __restrict__ moe_out),
    (w2_u128, s2_u32, a2, act_q8_u128, act_sc16, sel_ids, sel_wts, moe_out)) {         // [2304]
    __shared__ uint4 smem_aq[8 * 72];      // 9,216 B
    __shared__ float smem_asc[8 * 72];     // 2,304 B

    const int tid = threadIdx.x;
    for (int i = tid; i < 8 * 72; i += 256) {
        smem_aq[i] = act_q8_u128[i];
        smem_asc[i] = act_sc16[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= kD) return;

    float sum_y = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int ex = sel_ids[k];
        const size_t r_idx = static_cast<size_t>(ex) * kD + row;
        float dot = warp_dot_nvfp4_dp4a_u128_row<PackedScales>(
            w2_u128 + r_idx * 36u,
            s2_u32, r_idx * 18u,
            smem_aq + k * 72,
            smem_asc + k * 72,
            36,
            lane);
        sum_y = __fmaf_rn(__fmul_rn(dot, a2[ex] * (1.0f / 2688.0f)), sel_wts[k], sum_y);
    }
    if (lane == 0) {
        moe_out[row] = sum_y;
    }
}

// Expert-parallel NVFP4 `__dp4a` MoE Down for the single decode row. Warp `k` of a CTA owns
// selected expert `k` and computes its dot for `kRows = 2` consecutive output rows; one
// thread per row then folds the 8 dots in expert order. Every dot uses the lane -> `u16` mapping,
// scale products, `__dp4a` chains and `warp_sum` tree of `warp_dot_nvfp4_dp4a_u128_row`, and the
// fold is the same `__fmaf_rn` chain over `k = 0..7`, so `moe_out` is bit-identical to
// `ink2_moe_nvfp4_dp4a_down`. The 8 independent expert rows per CTA (vs. 8 sequential rows per
// warp) give 8x the warps and loads in flight; the activations stay in registers (no smem copy).
template<bool PackedScales, class Weight> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_down_xw_impl(
    const Weight* __restrict__ weights, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts, float* __restrict__ moe_out);
extern "C" __global__ void ink2_moe_nvfp4_dp4a_down_xw(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts, float* __restrict__ moe_out) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_down_xw_impl<false>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, sel_ids, sel_wts, moe_out);
}
extern "C" __global__ void ink2_moe_nvfp4_dp4a_down_xw_packed_scales(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts, float* __restrict__ moe_out) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_down_xw_impl<true>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, sel_ids, sel_wts, moe_out);
}
// Two bits per resident ternary weight (00 = 0, 01 = +6, 11 = -6).
// The shared implementation executes pdl_wait() after immutable weight prefetch.
extern "C" __global__ void ink2_moe_ternary_dp4a_down_xw_packed_scales(
    const uint2* __restrict__ weights, const uint32_t* __restrict__ scales, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8, const float* __restrict__ act_scales,
    const int32_t* __restrict__ ids, const float* __restrict__ gates, float* __restrict__ out) {
    // pdl_wait() is in the same implementation as the NVFP4 path.
    ink2_moe_nvfp4_dp4a_down_xw_impl<true>(weights, scales, a2, act_q8, act_scales, ids, gates, out);
}


template<bool PackedScales, class Weight> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_down_xw_impl(
    const Weight* __restrict__ weights,     // [128, 2304, 36]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 18]
    const float* __restrict__ a2,          // [128]
    const uint4* __restrict__ act_q8_u128, // [8, 72]
    const float* __restrict__ act_sc16,    // [8, 72]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    float* __restrict__ moe_out) {         // [2304]
    constexpr int kRows = leansonic::verified::kInk2Rows2_1520;           // grid = kD / 2 = 1,152 CTAs
    __shared__ float smem_dot[kRows][kTopK];

    const int tid = threadIdx.x;
    const int k = tid >> 5;                // 8 warps = 8 selected experts
    const int lane = tid & 31;
    // `router_topk8` completed prior to `up_situ` + `quant_q8_16_packed`, so `sel_ids[k]` is already
    // visible before `pdl_wait()`, allowing `w2` weights to prefetch while `quant_q8_16_packed` finishes!
    const int ex = ld_ca_i32(sel_ids + k);
    const int row0 = blockIdx.x * kRows;
    const bool tail = lane < 4;

    Weight pk_a[kRows] = {}, pk_b[kRows] = {};
    uint32_t sc_a[kRows] = {}, sc_b[kRows] = {};
    const uint64_t evict_pol = make_l2_evict_first_policy();
    // Runtime-opaque guard (`ex` is `0..127`) forms a CFG diamond that prevents `ptxas`'s SASS
    // scheduler from hoisting `ACQBULK` (`pdl_wait()`) above the in-flight `LDG.E.NA.LTC256B` loads
    // without introducing a `DEPBAR` stall before `ACQBULK`!
    if ((ex & 0x40000000) == 0) {
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const size_t r_idx = static_cast<size_t>(ex) * kD + (row0 + r);
            const Weight* row = weights + r_idx * 36u;
            const size_t sc_start = r_idx * 18u;
            pk_a[r] = ld_stream_ef_weight(row + lane, evict_pol);
            sc_a[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + (lane >> 1), evict_pol);
            if (tail) {
                const int u16_b = lane + 32;
                pk_b[r] = ld_stream_ef_weight(row + u16_b, evict_pol);
                sc_b[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + (u16_b >> 1), evict_pol);
            }
        }
    }

    pdl_wait();
    pdl_trigger();
    act_q8_u128 = pdl_in(act_q8_u128);
    act_sc16 = pdl_in(act_sc16);
    sel_ids = pdl_in(sel_ids);
    sel_wts = pdl_in(sel_wts);

    const uint4* aq = act_q8_u128 + k * 72;
    const float* asc = act_sc16 + k * 72;
    const uint4 xa0 = aq[lane * 2];
    const uint4 xa1 = aq[lane * 2 + 1];
    const float sa0 = asc[lane * 2];
    const float sa1 = asc[lane * 2 + 1];
    uint4 xb0 = make_uint4(0u, 0u, 0u, 0u), xb1 = xb0;
    float sb0 = 0.0f, sb1 = 0.0f;
    if (tail) {
        xb0 = aq[(lane + 32) * 2];
        xb1 = aq[(lane + 32) * 2 + 1];
        sb0 = asc[(lane + 32) * 2];
        sb1 = asc[(lane + 32) * 2 + 1];
    }

    auto step_hoisted = [&](float acc, int u16, const Weight& pk16, uint32_t sc4,
                            const uint4& xq0, const uint4& xq1, float xs0, float xs1) {
        int sh = (u16 & 1) * 16;
        float s0 = __fmul_rn(e4m3_byte_to_f32((sc4 >> sh) & 0xFFu) * 0.5f, xs0);
        float s1 = __fmul_rn(e4m3_byte_to_f32((sc4 >> (sh + 8)) & 0xFFu) * 0.5f, xs1);
        int d0, d1;
        if constexpr (sizeof(Weight) == sizeof(uint2)) {
            d0 = ternary_block_dp4a(pk16.x, xq0);
            d1 = ternary_block_dp4a(pk16.y, xq1);
        } else {
            d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x & 0xFFFFu)), static_cast<int>(xq0.x), 0);
            d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x >> 16)), static_cast<int>(xq0.y), d0);
            d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y & 0xFFFFu)), static_cast<int>(xq0.z), d0);
            d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y >> 16)), static_cast<int>(xq0.w), d0);
            d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z & 0xFFFFu)), static_cast<int>(xq1.x), 0);
            d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z >> 16)), static_cast<int>(xq1.y), d1);
            d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w & 0xFFFFu)), static_cast<int>(xq1.z), d1);
            d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w >> 16)), static_cast<int>(xq1.w), d1);
        }
        return __fmaf_rn(static_cast<float>(d1), s1, __fmaf_rn(static_cast<float>(d0), s0, acc));
    };

    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        float acc = step_hoisted(0.0f, lane, pk_a[r], sc_a[r], xa0, xa1, sa0, sa1);
        if (tail) acc = step_hoisted(acc, lane + 32, pk_b[r], sc_b[r], xb0, xb1, sb0, sb1);
        const float dot = warp_sum(acc);
        if (lane == 0) smem_dot[r][k] = dot;
    }
    __syncthreads();
    if (tid < kRows) {
        float sum_y = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kTopK; ++kk) {
            const int e = sel_ids[kk];
            sum_y = __fmaf_rn(__fmul_rn(smem_dot[tid][kk], a2[e] * (1.0f / 2688.0f)), sel_wts[kk], sum_y);
        }
        moe_out[row0 + tid] = sum_y;
    }
}

extern "C" __global__ void ink2_inc_pos(int32_t* __restrict__ pos_ptr) {
    pdl_wait();
    pdl_trigger();
    pos_ptr = pdl_in_mut(pos_ptr);
    if (threadIdx.x == 0) {
        *pos_ptr += 1;
    }
}

// ----------------------------------------------------------------------------
// 13. Utility Device Copy & Greedy ArgMax (`[VOCAB = 200058]`) + Increment `pos`
// ----------------------------------------------------------------------------
extern "C" __global__ void ink2_copy_d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t n) {
    pdl_wait();
    pdl_trigger();
    src = pdl_in(src);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void ink2_argmax_and_inc_pos(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ pos_ptr) {
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];

    const int tid = threadIdx.x; // 256
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    pdl_wait();
    logits = pdl_in(logits);
    pos_ptr = pdl_in_mut(pos_ptr);

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < kVocab; i += 256) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_val[warp_id] = best_v;
        smem_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = smem_val[0];
        int fi = smem_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_val[w] > fv || (smem_val[w] == fv && smem_idx[w] < fi)) {
                fv = smem_val[w];
                fi = smem_idx[w];
            }
        }
        *out_tok = fi;
        *pos_ptr += 1;
    }
}

// ============================================================================
// 14. Cycle 1 (`v0.2.0`) & Cycle 2 (`v0.3.0`) Unified Multi-Token Batch Suite
//     (`1 <= B <= 64`):
//     - Planar `Q8_64` 16-row x 8-token integer MMA GEMM (`ink2_q8_dp4a_gemm_b`)
//     - Register-Persistent Causal `short_conv4` across `0..B` (`0-ULP` exact!)
//     - Collision-Free Ring-Buffer Batched QKV Prep + Online-Softmax GQA (`SafeHybridStatePool`)
//     - Zero-Atomic Register-Resident Grouped-Expert `NVFP4` (`__dp4a`) & `MXFP8` MoE
// ============================================================================

extern "C" __global__ void ink2_embed_rmsnorm_b(
    const uint32_t* __restrict__ embed_bf16_pairs, // [vocab_padded, D / 2]
    const uint32_t* __restrict__ norm_bf16_pairs,  // [D / 2]
    const int32_t* __restrict__ token_buf_ptr,     // [B]
    float* __restrict__ out_x_base) {              // [B, D]
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t token_id = token_buf_ptr[b];
    const uint32_t* row = embed_bf16_pairs + static_cast<size_t>(token_id) * (kD / 2);
    float* out_x = out_x_base + static_cast<size_t>(b) * kD;

    float sq = 0.0f;
    for (int idx = tid; idx < kD / 2; idx += 256) {
        uint32_t pair = row[idx];
        float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
        float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        out_x[idx * 2] = v0;
        out_x[idx * 2 + 1] = v1;
        sq = __fadd_rn(sq, __fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem_red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float scale = smem_red[0];
    for (int idx = tid; idx < kD / 2; idx += 256) {
        uint32_t nw = norm_bf16_pairs[idx];
        out_x[idx * 2] = __fmul_rn(out_x[idx * 2], __fmul_rn(scale, bf16_to_f32(static_cast<uint16_t>(nw & 0xFFFFu))));
        out_x[idx * 2 + 1] = __fmul_rn(out_x[idx * 2 + 1], __fmul_rn(scale, bf16_to_f32(static_cast<uint16_t>(nw >> 16))));
    }
}

extern "C" __global__ void ink2_rmsnorm_d_b(
    const float* __restrict__ inp_base,             // [B, D]
    const uint32_t* __restrict__ gamma_bf16_pairs,  // [D / 2]
    float* __restrict__ out_base,                   // [B, D]
    int32_t has_gamma) {
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* inp = inp_base + static_cast<size_t>(b) * kD;
    float* out = out_base + static_cast<size_t>(b) * kD;

    float sq = 0.0f;
    for (int i = tid; i < kD; i += 256) {
        float v = inp[i];
        sq = __fmaf_rn(v, v, sq);
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem_red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];
    if (has_gamma) {
        for (int idx = tid; idx < kD / 2; idx += 256) {
            uint32_t gw = gamma_bf16_pairs[idx];
            float x0 = inp[idx * 2];
            float x1 = inp[idx * 2 + 1];
            out[idx * 2] = __fmul_rn(__fmul_rn(x0, k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            out[idx * 2 + 1] = __fmul_rn(__fmul_rn(x1, k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
        }
    } else {
        for (int i = tid; i < kD; i += 256) {
            out[i] = __fmul_rn(inp[i], k);
        }
    }
}

// Grid: `(B_out, count)`, Block: `256` (`b = blockIdx.x`, `c_idx = blockIdx.y`)
extern "C" __global__ void ink2_rmsnorm_quant_q8_64_b(
    const float* __restrict__ inp_base,            // [count, B_out, 2304]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [count, 1152]
    uint32_t* __restrict__ out_q8_u32,             // [count, B_out, 576]
    float* __restrict__ out_sc64,                  // [count, B_out, 36]
    int32_t B_out) {
    __shared__ float smem_x[kD];
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int c_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t vec_idx = static_cast<size_t>(c_idx) * B_out + b;
    const float* inp = inp_base + vec_idx * kD;
    const uint32_t* gamma = gamma_bf16_pairs + static_cast<size_t>(c_idx) * (kD / 2);
    uint32_t* dst_q8 = out_q8_u32 + vec_idx * (kD / 4);
    float* dst_sc = out_sc64 + vec_idx * (kD / 64);

    uint32_t gw_reg[5];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        gw_reg[it] = gamma[(warp_id + it * 8) * 32 + lane];
    }
    gw_reg[4] = (warp_id < 4) ? gamma[(warp_id + 32) * 32 + lane] : 0u;

    pdl_wait();
    pdl_trigger();
    inp = pdl_in(inp);

    float sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int i = tid + t * 256;
        const float v = inp[i];
        smem_x[i] = v;
        sq = __fmaf_rn(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) smem_red[warp_id] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int blk = warp_id + it * 8;
        if (blk < (kD / 64)) {
            const uint32_t gw = gw_reg[it];
            const int base = blk * 64 + lane * 2;
            const float y0 = __fmul_rn(__fmul_rn(smem_x[base], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            const float y1 = __fmul_rn(__fmul_rn(smem_x[base + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            float amax = fmaxf(fabsf(y0), fabsf(y1));
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
            }
            const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            int q0 = __float2int_rn(y0 * inv);
            int q1 = __float2int_rn(y1 * inv);
            if (q0 < -127) q0 = -127;
            if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127;
            if (q1 > 127) q1 = 127;
            const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
            if ((lane & 1) == 0) {
                dst_q8[blk * 16 + (lane >> 1)] = pack32;
            }
            if (lane == 0) {
                dst_sc[blk] = amax * (1.0f / 127.0f);
            }
        }
    }
}

// Grid: `(cols / 64, B)`, Block: `64`
extern "C" __global__ void ink2_quant_q8_64_b(
    const float* __restrict__ x_base,   // [B, cols]
    uint32_t* __restrict__ out_q8_u32,  // [B, cols / 4]
    float* __restrict__ out_sc64,       // [B, cols / 64]
    int32_t cols) {
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_max[2];
    __shared__ float smem_inv;
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* x = x_base + static_cast<size_t>(b) * cols;
    float v = x[blk * 64 + tid];
    float amax = fabsf(v);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    if (lane == 0) smem_max[warp_id] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(smem_max[0], smem_max[1]);
        out_sc64[static_cast<size_t>(b) * (cols >> 6) + blk] = m * (1.0f / 127.0f);
        smem_inv = (m > 0.0f) ? (127.0f * ptx_rcp(m)) : 0.0f;
    }
    __syncthreads();

    int q = __float2int_rn(v * smem_inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    uint32_t p4 = qb
        | (__shfl_sync(0xFFFFFFFFu, qb, lane + 1) << 8)
        | (__shfl_sync(0xFFFFFFFFu, qb, lane + 2) << 16)
        | (__shfl_sync(0xFFFFFFFFu, qb, lane + 3) << 24);
    if ((lane & 3) == 0) {
        out_q8_u32[static_cast<size_t>(b) * (cols >> 2) + blk * 16 + warp_id * 8 + (lane >> 2)] = p4;
    }
}

// Zero-barrier 8-lane (`16`-float) 2-term `Q8_16` activation quantizer (`[2, cols / 4]` `u32` + `[2, cols / 16]` `f32`):
// Each warp (`32` lanes = `64` floats = `4` sub-blocks of `16` floats) computes Term 0 (`q_hi, sc_hi`)
// and Term 1 (`q_lo, sc_lo` on `r = y - q_hi * sc_hi`) using 3-step `__shfl_xor_sync` (`mask = 4, 2, 1`).
__device__ __forceinline__ void quant_warp64_q8_16_2t(
    float y0,
    float y1,
    int lane,
    size_t out_blk,
    size_t cols_u32,
    uint32_t* __restrict__ vec_q8,
    float* __restrict__ vec_sc) {
    float amax0 = fmaxf(fabsf(y0), fabsf(y1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 4));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
    const float sc0 = amax0 * (1.0f / 127.0f);
    const float inv0 = (amax0 > 0.0f) ? (127.0f * ptx_rcp(amax0)) : 0.0f;
    int q0_hi = __float2int_rn(y0 * inv0);
    int q1_hi = __float2int_rn(y1 * inv0);
    if (q0_hi < -127) q0_hi = -127;
    if (q0_hi > 127) q0_hi = 127;
    if (q1_hi < -127) q1_hi = -127;
    if (q1_hi > 127) q1_hi = 127;

    const float r0 = __fmaf_rn(-static_cast<float>(q0_hi), sc0, y0);
    const float r1 = __fmaf_rn(-static_cast<float>(q1_hi), sc0, y1);
    float amax1 = fmaxf(fabsf(r0), fabsf(r1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 4));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
    const float sc1 = amax1 * (1.0f / 127.0f);
    const float inv1 = (amax1 > 0.0f) ? (127.0f * ptx_rcp(amax1)) : 0.0f;
    int q0_lo = __float2int_rn(r0 * inv1);
    int q1_lo = __float2int_rn(r1 * inv1);
    if (q0_lo < -127) q0_lo = -127;
    if (q0_lo > 127) q0_lo = 127;
    if (q1_lo < -127) q1_lo = -127;
    if (q1_lo > 127) q1_lo = 127;

    const uint32_t pair_hi = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0_hi)))
        | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_hi))) << 8);
    const uint32_t pack_hi = pair_hi | (__shfl_xor_sync(0xFFFFFFFFu, pair_hi, 1) << 16);
    const uint32_t pair_lo = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0_lo)))
        | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1_lo))) << 8);
    const uint32_t pack_lo = pair_lo | (__shfl_xor_sync(0xFFFFFFFFu, pair_lo, 1) << 16);

    if ((lane & 1) == 0) {
        const size_t off_u32 = out_blk * 16u + static_cast<size_t>(lane >> 1);
        vec_q8[off_u32] = pack_hi;
        vec_q8[cols_u32 + off_u32] = pack_lo;
    }
    if ((lane & 7) == 0) {
        const size_t cols16 = cols_u32 >> 2;
        const size_t off_sc = out_blk * 4u + static_cast<size_t>(lane >> 3);
        vec_sc[off_sc] = sc0;
        vec_sc[cols16 + off_sc] = sc1;
    }
}

// Grid: `(B_out, count)`, Block: `256` (`b = blockIdx.x`, `c_idx = blockIdx.y`)
extern "C" __global__ void ink2_rmsnorm_quant_q8_16_2t_b(
    const float* __restrict__ inp_base,            // [count, B_out, 2304]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [count, 1152]
    uint32_t* __restrict__ out_q8_u32,             // [count, B_out, 2, 576]
    float* __restrict__ out_sc16,                  // [count, B_out, 2, 144]
    int32_t B_out) {
    __shared__ float smem_x[kD];
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int c_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t vec_idx = static_cast<size_t>(c_idx) * B_out + b;
    const float* inp = inp_base + vec_idx * kD;
    const uint32_t* gamma = gamma_bf16_pairs + static_cast<size_t>(c_idx) * (kD / 2);
    uint32_t* vec_q8 = out_q8_u32 + vec_idx * (2u * (kD / 4));
    float* vec_sc = out_sc16 + vec_idx * (2u * (kD / 16));

    uint32_t gw_reg[5];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        gw_reg[it] = gamma[(warp_id + it * 8) * 32 + lane];
    }
    gw_reg[4] = (warp_id < 4) ? gamma[(warp_id + 32) * 32 + lane] : 0u;

    pdl_wait();
    pdl_trigger();
    inp = pdl_in(inp);

    float sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int i = tid + t * 256;
        const float v = inp[i];
        smem_x[i] = v;
        sq = __fmaf_rn(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) smem_red[warp_id] = sq;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int blk = warp_id + it * 8;
        if (blk < (kD / 64)) {
            const uint32_t gw = gw_reg[it];
            const int base = blk * 64 + lane * 2;
            const float y0 = __fmul_rn(__fmul_rn(smem_x[base], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            const float y1 = __fmul_rn(__fmul_rn(smem_x[base + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            quant_warp64_q8_16_2t(y0, y1, lane, static_cast<size_t>(blk), kD / 4, vec_q8, vec_sc);
        }
    }
}

// Grid: `(cols / 64, B)`, Block: `32` (`0` SMEM, `0` barriers)
extern "C" __global__ void ink2_quant_q8_16_2t_b(
    const float* __restrict__ x_base,   // [B, cols]
    uint32_t* __restrict__ out_q8_u32,  // [B, 2, cols / 4]
    float* __restrict__ out_sc16,       // [B, 2, cols / 16]
    int32_t cols) {
    pdl_wait();
    pdl_trigger();
    x_base = pdl_in(x_base);
    const size_t blk = blockIdx.x;
    const size_t b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const size_t cols_u32 = static_cast<size_t>(cols >> 2);
    const size_t cols16 = static_cast<size_t>(cols >> 4);
    const float* x = x_base + b * static_cast<size_t>(cols) + blk * 64u;
    const float y0 = x[lane * 2];
    const float y1 = x[lane * 2 + 1];
    quant_warp64_q8_16_2t(
        y0,
        y1,
        lane,
        blk,
        cols_u32,
        out_q8_u32 + b * (2u * cols_u32),
        out_sc16 + b * (2u * cols16));
}

// Grid: `(n_q, B_out)`, Block: `256`
// Supports `stride_B` + `b_offset` so `LastOnly` (`b_offset = B - 1, B_out = 1`) reads directly!
extern "C" __global__ void ink2_depth_mix_b(
    const float* __restrict__ blocks_buf, // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    int32_t B_out,
    const float* __restrict__ cur_opt,    // [stride_B, D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ queries,    // [n_q, D]
    float* __restrict__ out_mixed,        // [n_q, B_out, D] (or `[3, B_out, D]` if `broadcast3`)
    int32_t broadcast3) {
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];

    const int q_idx = blockIdx.x;
    const int b_out = blockIdx.y;
    const int b_src = b_offset + b_out;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    const float* q = queries + static_cast<size_t>(q_idx) * kD;
    const float inv_sqrt_d = 0.020833333333333332f;

    // Preload static `queries` before `pdl_wait()`, and keep `st_reg[6][9]` in registers so
    // `blocks_buf`/`cur_opt` are read ONCE instead of twice (`0-ULP` exact to `ink2_depth_mix`!).
    float q_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        q_reg[t] = q[tid + t * 256];
    }

    pdl_wait();
    pdl_trigger();
    blocks_buf = pdl_in(blocks_buf);
    cur_opt = pdl_in(cur_opt);

    float st_reg[6][9];
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            const float* st = (s < n_blocks)
                ? (blocks_buf + (static_cast<size_t>(s) * stride_B + b_src) * kD)
                : (cur_opt + static_cast<size_t>(b_src) * kD);
            float sq = 0.0f;
            float dq = 0.0f;
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                const float v = st[tid + t * 256];
                st_reg[s][t] = v;
                sq = __fmaf_rn(v, v, sq);
                dq = __fmaf_rn(v, q_reg[t], dq);
            }
            sq = warp_sum(sq);
            dq = warp_sum(dq);
            if (lane == 0) {
                smem_sq[s][warp_id] = sq;
                smem_dq[s][warp_id] = dq;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int s = 0; s < total_states; ++s) {
            float total_sq = (lane < 8) ? smem_sq[s][lane] : 0.0f;
            float total_dq = (lane < 8) ? smem_dq[s][lane] : 0.0f;
            total_sq = warp_sum(total_sq);
            total_dq = warp_sum(total_dq);
            if (lane == 0) {
                float inv = ptx_rsqrt(total_sq * (1.0f / static_cast<float>(kD)) + 1e-6f);
                smem_inv[s] = inv;
                smem_scores[s] = total_dq * inv * inv_sqrt_d;
            }
        }
        if (lane == 0) {
            float m = -1e30f;
            for (int s = 0; s < total_states; ++s) {
                if (smem_scores[s] > m) m = smem_scores[s];
            }
            float z = 0.0f;
            for (int s = 0; s < total_states; ++s) {
                float e = ptx_exp(smem_scores[s] - m);
                smem_probs[s] = e;
                z += e;
            }
            float inv_z = ptx_rcp(z);
            for (int s = 0; s < total_states; ++s) {
                smem_probs[s] = smem_probs[s] * inv_z * smem_inv[s];
            }
        }
    }
    __syncthreads();

    float* dst = out_mixed + (static_cast<size_t>(q_idx) * B_out + b_out) * kD;
    const size_t plane_stride = static_cast<size_t>(B_out) * kD;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int idx = tid + t * 256;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            if (s < total_states) {
                acc = __fmaf_rn(smem_probs[s], st_reg[s][t], acc);
            }
        }
        dst[idx] = acc;
        if (broadcast3) {
            dst[plane_stride + idx] = acc;
            dst[2u * plane_stride + idx] = acc;
        }
    }
}

template<int Rows>
__device__ __forceinline__ void ctrl_down_rows(
    const float* __restrict__ cur_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base,           // [n_ctrls, B, 64]
    int32_t B) {
    __shared__ float smem_red_a[8];
    __shared__ float smem_red_b[8];
    __shared__ float inv_ab[2];

    __shared__ float cur_tile[Rows == 1 ? 1 : kD];
    __shared__ float msg_tile[Rows == 1 ? 1 : kD];
    const int first_row = blockIdx.x * Rows;
    const int cb = blockIdx.y;
    const int c_idx = cb / B;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // The first `c8` pass of the (constant) weights is loaded before `pdl_wait()` (#152 P0-B).
    uint4 pre[Rows];
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const size_t rank = static_cast<size_t>(c_idx) * 64 + first_row + row;
        pre[row] = down_bf16_u128[rank * 576 + tid];
    }
    pdl_wait();
    cur_base = pdl_in(cur_base);
    msg_base = pdl_in(msg_base);

    const float* cur = cur_base + static_cast<size_t>(cb) * kD;
    const float* msg = msg_base + static_cast<size_t>(cb) * kD;

    float sq_a = 0.0f;
    float sq_b = 0.0f;
    for (int i = tid; i < kD; i += 256) {
        float va = cur[i];
        float vb = msg[i];
        if (Rows > 1) {
            cur_tile[i] = va;
            msg_tile[i] = vb;
        }
        sq_a = __fmaf_rn(va, va, sq_a);
        sq_b = __fmaf_rn(vb, vb, sq_b);
    }
    sq_a = warp_sum(sq_a);
    sq_b = warp_sum(sq_b);
    if (lane == 0) {
        smem_red_a[warp_id] = sq_a;
        smem_red_b[warp_id] = sq_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sa = (lane < 8) ? smem_red_a[lane] : 0.0f;
        float sb = (lane < 8) ? smem_red_b[lane] : 0.0f;
        sa = warp_sum(sa);
        sb = warp_sum(sb);
        if (lane == 0) {
            inv_ab[0] = ptx_rsqrt(sa * (1.0f / static_cast<float>(kD)) + 1e-6f);
            inv_ab[1] = ptx_rsqrt(sb * (1.0f / static_cast<float>(kD)) + 1e-6f);
        }
    }
    __syncthreads();

    // Reuse one normalized input across Rows rank projections. Each row keeps
    // the scalar kernel's accumulation order and its eight-warp reduction tree.
    __shared__ float partial[Rows][8];
    float dot[Rows] = {};
    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int c8 = tid + pass * 256;
        if (c8 >= 576) break;
        const int offset = c8 * 8;
        const float* src = offset < kD
            ? (Rows > 1 ? cur_tile : cur) + offset
            : (Rows > 1 ? msg_tile : msg) + (offset - kD);
        const float scale = inv_ab[offset < kD ? 0 : 1];
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            size_t rank = static_cast<size_t>(c_idx) * 64 + first_row + row;
            const uint4 pack = pass == 0 ? pre[row] : down_bf16_u128[rank * 576 + c8];
            uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float w0 = bf16_to_f32(static_cast<uint16_t>(words[p]));
                float w1 = bf16_to_f32(static_cast<uint16_t>(words[p] >> 16));
                float pair_dot = __fmaf_rn(w0, src[2 * p], __fmul_rn(w1, src[2 * p + 1]));
                dot[row] = __fmaf_rn(pair_dot, scale, dot[row]);
            }
        }
    }
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        float sum = warp_sum(dot[row]);
        if (lane == 0) partial[row][warp_id] = sum;
    }
    __syncthreads();
    if (warp_id < Rows) {
        float sum = lane < 8 ? partial[warp_id][lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) g_out_base[cb * 64 + first_row + warp_id] = sum;
    }
}

extern "C" __global__ void ink2_ctrl_down_b(
    const float* __restrict__ cur_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base,           // [n_ctrls, B, 64]
    int32_t B) {
    // pdl_wait() runs inside ctrl_down_rows, after the weight prefetch.
    ctrl_down_rows<1>(cur_base, msg_base, down_bf16_u128, g_out_base, B);
}

extern "C" __global__ void ink2_ctrl_down_r8_b(
    const float* __restrict__ cur_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base,           // [n_ctrls, B, 64]
    int32_t B) {
    // pdl_wait() runs inside ctrl_down_rows, after the weight prefetch.
    ctrl_down_rows<8>(cur_base, msg_base, down_bf16_u128, g_out_base, B);
}

extern "C" __global__ void ink2_ctrl_down_r4_b(
    const float* __restrict__ cur_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base,           // [n_ctrls, B, 64]
    int32_t B) {
    // pdl_wait() runs inside ctrl_down_rows, after the weight prefetch (`Grid: (16, n_ctrls * B)`).
    ctrl_down_rows<4>(cur_base, msg_base, down_bf16_u128, g_out_base, B);
}

extern "C" __global__ void ink2_ctrl_down_r8_t2_b(
    const float* __restrict__ cur_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base,           // [n_ctrls, B, 64]
    int32_t B) {
    pdl_wait();
    constexpr int Rows = leansonic::verified::kInk2Rows8_1520, Tokens = leansonic::verified::kInk2Toks2_1520;
    __shared__ float norm_sums[Tokens][2][8];
    __shared__ float inv[Tokens][2];
    __shared__ float cur_tile[Tokens][kD];
    __shared__ float msg_tile[Tokens][kD];
    __shared__ float partial[Tokens][Rows][8];
    const int tiles = (B + Tokens - 1) / Tokens;
    const int ctrl = blockIdx.y / tiles;
    const int first_token = (blockIdx.y % tiles) * Tokens;
    const int cb = ctrl * B + first_token;
    const int first_row = blockIdx.x * Rows;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        // A partial tile reuses its first valid input for the unwritten lane.
        const size_t row = cb + (first_token + t < B ? t : 0);
        const float* cur = cur_base + row * kD;
        const float* msg = msg_base + row * kD;
        float sq_cur = 0.0f, sq_msg = 0.0f;
        for (int i = tid; i < kD; i += 256) {
            const float c = cur[i], m = msg[i];
            cur_tile[t][i] = c;
            msg_tile[t][i] = m;
            sq_cur += c * c;
            sq_msg += m * m;
        }
        sq_cur = warp_sum(sq_cur);
        sq_msg = warp_sum(sq_msg);
        if (lane == 0) {
            norm_sums[t][0][warp] = sq_cur;
            norm_sums[t][1][warp] = sq_msg;
        }
    }
    __syncthreads();
    if (warp < Tokens * 2) {
        const int t = warp / 2, source = warp % 2;
        float sum = warp_sum(lane < 8 ? norm_sums[t][source][lane] : 0.0f);
        if (lane == 0) inv[t][source] = ptx_rsqrt(sum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();

    // Rank rows share the input. Tokens share the converted weights. The inner
    // product order and the two warp reductions match the single-token path.
    float dot[Tokens][Rows] = {};
    for (int c8 = tid; c8 < 576; c8 += 256) {
        const int source = c8 * 8 >= kD;
        const int offset = c8 * 8 - source * kD;
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const size_t rank = static_cast<size_t>(ctrl) * 64 + first_row + row;
            const uint4 pack = down_bf16_u128[rank * 576 + c8];
            const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float w0 = bf16_to_f32(static_cast<uint16_t>(words[p]));
                float w1 = bf16_to_f32(static_cast<uint16_t>(words[p] >> 16));
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const float* src = (source ? msg_tile[t] : cur_tile[t]) + offset;
                    dot[t][row] += (w0 * src[2 * p] + w1 * src[2 * p + 1]) * inv[t][source];
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            float sum = warp_sum(dot[t][row]);
            if (lane == 0) partial[t][row][warp] = sum;
        }
    }
    __syncthreads();
    if (warp < Rows) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float sum = warp_sum(lane < 8 ? partial[t][warp][lane] : 0.0f);
            if (lane == 0 && first_token + t < B) {
                g_out_base[(cb + t) * 64 + first_row + warp] = sum;
            }
        }
    }
}

// Grid: `(9, n_ctrls * B)`, Block: `256`
extern "C" __global__ void ink2_ctrl_apply_b(
    float* __restrict__ cur_inout_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const float* __restrict__ g_vec_base,     // [n_ctrls, B, 64]
    const uint4* __restrict__ gain_bf16_u128, // [n_ctrls, D, 8]
    const uint4* __restrict__ forget_bf16_u128,
    int32_t B) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int cb = blockIdx.y;
    if (i >= kD) return;
    const int c_idx = cb / B;
    float* cur_inout = cur_inout_base + static_cast<size_t>(cb) * kD;
    const float* msg = msg_base + static_cast<size_t>(cb) * kD;
    const float* g_vec = g_vec_base + cb * 64;
    const size_t row_idx = static_cast<size_t>(c_idx) * kD + i;

    float gain_acc = 0.0f;
    float forget_acc = 0.0f;
    const uint4* g_row = gain_bf16_u128 + row_idx * 8u;
    const uint4* f_row = forget_bf16_u128 + row_idx * 8u;
    #pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) {
        uint4 gp = g_row[c8];
        uint4 fp = f_row[c8];
        uint32_t gu[4] = {gp.x, gp.y, gp.z, gp.w};
        uint32_t fu[4] = {fp.x, fp.y, fp.z, fp.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float gv0 = g_vec[c8 * 8 + p * 2];
            float gv1 = g_vec[c8 * 8 + p * 2 + 1];
            gain_acc += bf16_to_f32(static_cast<uint16_t>(gu[p] & 0xFFFFu)) * gv0
                      + bf16_to_f32(static_cast<uint16_t>(gu[p] >> 16)) * gv1;
            forget_acc += bf16_to_f32(static_cast<uint16_t>(fu[p] & 0xFFFFu)) * gv0
                        + bf16_to_f32(static_cast<uint16_t>(fu[p] >> 16)) * gv1;
        }
    }
    float c = cur_inout[i];
    cur_inout[i] = c - ptx_tanh(forget_acc) * c + ptx_tanh(gain_acc) * msg[i];
}

// Grid: (9, n_ctrls * ceil(B / 8)), Block: 256
