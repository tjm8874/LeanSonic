// LeanSonic — `Qwen3.8-Flash-Next` DMTP Block-Diffusion Parallel Drafter Kernels (`sm_120`, #845)
// ===============================================================================================
// Separate translation unit from `qwen38_sm120.cu`: compiled on demand only when a DMTP / DFlash2
// checkpoint (`Piggy12/Qwen3.8-next-120b-dmtp` or `--drafter <path>`) is loaded, leaving the
// target model's cubin/PTX code generation 100% untouched.
//
// Exact `Qwen3.8-next-120b-dmtp` dimensions (`616.18M` params):
//   - `kD = 2560`, `kBlock = 8` (`[A, T1, MASK*6]`, `mask_token_id = 248077`)
//   - `kLayers = 5`, `kTaps = 5` (`target_layer_ids = [5, 15, 25, 35, 45]` -> `fc [2560, 12800]`)
//   - `kQ = 4096` (`32 x 128`), `kKv = 1024` (`8 x 128`, GQA `4:1`), `rope_theta = 10,000`
//   - `kFf = 7680`, `kGroups = 160` (`2560 / 16`), `kDyn = 640` (`4 x 160`)
//   - `kRank = 256`, `kTop = 16`, `kVocab = 248320`, `kWindow = 2048`
//   - DMTP T1 residual conditioner: `E(T1) <- E(T1) + W_cond [RMS(E(T1)); RMS(h_MTP)]`
//   - Standard RMSNorm (`w`, NOT Gemma `1 + w`), NeoX full RoPE (`partial_rotary_factor = 1.0`).
//
// Obeys Gate 2 static SASS rules (`ci/audit_sass.py`): `STACK: 0`, `0` spills, `0` `CALL.REL.NOINC`,
// `0` scalar 8-bit `LDG.E.[U/S]8`, and `<= 16 KiB` SMEM (`<= 64 KiB` carveout).
//
// Clean-room attribution (#845):
//   - `arXiv:2611.37561` (DMTP: A Better First Token for Block Drafting via MTP)
//   - `Piggy12/Qwen3.8-next-120b-dmtp` (Apache-2.0) & `jesdga95/basalt#2583` (MIT)
//   - Zero external code copied. See `CREDITS.md`.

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

namespace leansonic::qwen38_dmtp {

static constexpr int kD = 2560;
static constexpr int kBlock = 8;
static constexpr int kQ = 4096;               // 32 Q heads x 128
static constexpr int kKv = 1024;              // 8 KV heads x 128 (GQA 4:1)
static constexpr int kFf = 7680;              // 120 Q8_64 groups
static constexpr int kGroups = kD / 16;       // 160
static constexpr int kDyn = 4 * kGroups;      // 640
static constexpr int kRank = 256;
static constexpr int kTop = 16;
static constexpr int kTaps = 5;               // [5, 15, 25, 35, 45] -> 5 * 2560 = 12800
static constexpr int kVocab = 248320;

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

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t ld_global_u32(const uint32_t* ptr) {
    uint32_t val;
    asm("ld.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ float load_bf16_from_u32(const uint32_t* p, int idx) {
    uint32_t w = ld_global_u32(p + (idx >> 1));
    uint16_t h = ((idx & 1) == 0) ? static_cast<uint16_t>(w & 0xFFFFu) : static_cast<uint16_t>(w >> 16);
    return bf16_to_f32(h);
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

__device__ __forceinline__ float head_norm_neox_rope128(
    float x,
    const uint32_t* __restrict__ w_bf16_pairs, // [64] (`128` BF16)
    const float* __restrict__ inv_freq64,      // [64] (`theta = 10000.0`)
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

    uint32_t wp = ld_global_u32(w_bf16_pairs + (d >> 1));
    float g = ((d & 1) == 0)
        ? bf16_to_f32(static_cast<uint16_t>(wp & 0xFFFFu))
        : bf16_to_f32(static_cast<uint16_t>(wp >> 16));
    smem_hd[d] = x * inv_rms * g;
    __syncthreads();

    const int pair = d & 63;
    float s, c;
    ptx_sincos_rope(pos, inv_freq64[pair], &s, &c);
    float x_lo = smem_hd[pair];
    float x_hi = smem_hd[pair + 64];
    return (d < 64) ? (x_lo * c - x_hi * s) : (x_hi * c + x_lo * s);
}

__device__ __forceinline__ void dmtp_quant_group64(
    float v0, float v1, int lane,
    uint32_t* __restrict__ q_row, float* __restrict__ s_row, int g) {
    float am = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    const float sc = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f * ptx_rcp(am)) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const uint32_t pair = (static_cast<uint32_t>(q0) & 0xFFu) |
                          ((static_cast<uint32_t>(q1) & 0xFFu) << 8);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, pair, 1);
    if ((lane & 1) == 0) q_row[g * 16 + (lane >> 1)] = pair | (hi << 16);
    if (lane == 0) s_row[g] = sc;
}

__device__ __forceinline__ void dmtp_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void dmtp_ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void dmtp_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ bool dmtp_before(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}

__device__ __forceinline__ void dmtp_ins16(float* sc, int* id, float s, int i) {
    if (!dmtp_before(s, i, sc[kTop - 1], id[kTop - 1])) return;
    int p = kTop - 1;
    while (p > 0 && dmtp_before(s, i, sc[p - 1], id[p - 1])) {
        sc[p] = sc[p - 1];
        id[p] = id[p - 1];
        --p;
    }
    sc[p] = s;
    id[p] = i;
}

// ============================================================================
// 0. Target Layer HC-4 Stream Mean Tap (`target_hidden_source = layer_output_mean`)
//    hc4: [rows, 4, 2560] FP32 -> taps_dst[row, tap_slot, 2560] FP32
//    Grid `(10, rows)`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_tap_hc4_mean(
    const float* __restrict__ hc4,     // [rows, 4, 2560]
    float* __restrict__ taps_dst,      // [rows, 5, 2560]
    int32_t tap_slot,                  // 0..4
    int32_t rows) {
    pdl_wait();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (d < kD && r < rows) {
        const float* base = hc4 + static_cast<size_t>(r) * (4u * kD) + d;
        const float m = 0.25f * (base[0] + base[kD] + base[2 * kD] + base[3 * kD]);
        taps_dst[(static_cast<size_t>(r) * kTaps + tap_slot) * kD + d] = m;
    }
    pdl_trigger();
}

// ============================================================================
// 1. Tap Quantization: `[rows, 5 * 2560 = 12800]` FP32 -> Planar Q8_64 (`200` groups/row).
//    Grid `(25, rows)` (`25 * 8 = 200` groups exact), Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_tap_quant(
    const float* __restrict__ taps,    // [rows, 12800]
    uint32_t* __restrict__ xq,         // [rows, 3200]
    float* __restrict__ xs,            // [rows, 200]
    int32_t rows) {
    pdl_wait();
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..199
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (r < rows && g < (kTaps * kD) / 64) {
        const int c = g * 64 + lane * 2;
        const float2 v = *reinterpret_cast<const float2*>(
            taps + static_cast<size_t>(r) * (kTaps * kD) + c);
        dmtp_quant_group64(v.x, v.y, lane,
                           xq + static_cast<size_t>(r) * ((kTaps * kD) / 4),
                           xs + static_cast<size_t>(r) * ((kTaps * kD) / 64), g);
    }
    pdl_trigger();
}

// ============================================================================
// 2. DMTP Block Input Init: `[A, T1, MASK*6]` directly from Qwen3.8 Q4/Q8 `embed_tokens`.
//    `step_meta` (optional, CUDA-Graph safe): `[anchor, t1_tok, pos0, lo, hi, use_t1_cond]`.
//    Grid `(8, 10)`, Block `256` (`10 * 256 = 2560`).
// ============================================================================
extern "C" __global__ void q38_dmtp_block_init(
    const uint4* __restrict__ emb_w,       // Q4: [vocab, 80] uint4; Q8: [vocab, 640] uint32_t
    const uint32_t* __restrict__ emb_sc,   // [vocab, 40] (`80` BF16)
    const uint32_t* __restrict__ emb_bi,   // Q4: [vocab, 40] (`80` BF16); Q8: nullptr
    int32_t anchor,
    int32_t t1_tok,
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,          // [2560]
    float* __restrict__ t1_emb,            // [2560]
    float* __restrict__ x,                 // [8, 2560]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    const int t = blockIdx.x;              // 0..7
    const int d = blockIdx.y * 256 + threadIdx.x; // 0..2559
    if (d < kD) {
        float val;
        if (t >= 2 && use_cache) {
            val = mask_row[d];
        } else {
            const int eff_anchor = (step_meta != nullptr) ? step_meta[0] : anchor;
            const int eff_t1 = (step_meta != nullptr) ? step_meta[1] : t1_tok;
            const int tok = (t == 0) ? eff_anchor : ((t == 1) ? eff_t1 : mask_tok);
            const int g = d >> 5;          // 0..79
            const float sc = load_bf16_from_u32(emb_sc + static_cast<size_t>(tok) * 40u, g);
            if (emb_bi != nullptr) {
                const int sub = d & 31;
                const int w_idx = sub >> 3;
                const int sh = (sub & 7) * 4;
                const uint4 pk = emb_w[static_cast<size_t>(tok) * 80u + g];
                const uint32_t word = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
                const float bi = load_bf16_from_u32(emb_bi + static_cast<size_t>(tok) * 40u, g);
                val = __fmaf_rn(static_cast<float>((word >> sh) & 0xFu), sc, bi);
            } else {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(emb_w);
                const size_t off = static_cast<size_t>(tok) * kD + d;
                const uint32_t word = ld_global_u32(w32 + (off >> 2));
                const int code = static_cast<int8_t>((word >> ((d & 3) * 8)) & 0xFFu);
                val = static_cast<float>(code) * sc;
            }
            if (t == 2) mask_row[d] = val;
        }
        x[static_cast<size_t>(t) * kD + d] = val;
        if (t == 1) t1_emb[d] = val;
    }
    pdl_trigger();
}

// ============================================================================
// 3. DMTP T1 Conditioner Prep: `[RMSNorm(E(T1), norm1); RMSNorm(h_MTP, norm2)]` -> Q8_64 [5120]
//    Writes row 0 of `xq [8, 1280]` & `xs [8, 80]` so `q38_dmtp_gemm_sk` computes `linear_fc`!
//    Grid `2` (`0` = `t1_emb`, `1` = `h_mtp`), Block `256` (`8` warps x `5` iters = `40` groups).
// ============================================================================
extern "C" __global__ void q38_dmtp_t1_cond_prep(
    const float* __restrict__ t1_emb,  // [2560]
    const float* __restrict__ h_mtp,   // [2560]
    const float* __restrict__ norm1,   // [2560]
    const float* __restrict__ norm2,   // [2560]
    uint32_t* __restrict__ xq,         // [8, 1280] (`5120 / 4`)
    float* __restrict__ xs) {          // [8, 80]   (`5120 / 64`)
    pdl_wait();
    __shared__ float red[8];
    const int half = blockIdx.x;       // 0 or 1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* src = (half == 0) ? t1_emb : h_mtp;
    const float* nw = (half == 0) ? norm1 : norm2;

    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        const float v = src[c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int g_local = it * 8 + warp; // 0..39
        const int c = g_local * 64 + lane * 2;
        const float2 sv = *reinterpret_cast<const float2*>(src + c);
        const float2 wv = *reinterpret_cast<const float2*>(nw + c);
        dmtp_quant_group64(sv.x * inv * wv.x, sv.y * inv * wv.y, lane,
                           xq, xs, half * 40 + g_local);
    }
    pdl_trigger();
}

// ============================================================================
// 4. DMTP T1 Residual Add: `x[1, d] += sum_s part[s * 8 * kD + d]` (when `use_t1_cond != 0`).
//    Grid `10`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_t1_cond_add(
    const float* __restrict__ part,        // [nsplit][8, 2560]
    int32_t nsplit,
    float* __restrict__ x_row1,            // [2560]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    if (step_meta != nullptr && step_meta[5] == 0) {
        pdl_trigger();
        return;
    }
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < kD) {
        float acc = 0.0f;
        const size_t stride = static_cast<size_t>(kBlock) * kD;
        for (int s = 0; s < nsplit; ++s) {
            acc += part[static_cast<size_t>(s) * stride + d];
        }
        x_row1[d] += acc;
    }
    pdl_trigger();
}

// ============================================================================
// 5. Block RMSNorm + Q8_64 for all `8` rows (`8 * 40 = 320` groups -> Grid `40`, Block `256`).
// ============================================================================
extern "C" __global__ void q38_dmtp_norm_quant8(
    const float* __restrict__ x,       // [8, 2560]
    const float* __restrict__ nw,      // [2560]
    float* __restrict__ xn,            // [8, 2560]
    uint32_t* __restrict__ xq,         // [8, 640]
    float* __restrict__ xs) {          // [8, 40]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..319
    const int t = gw / 40;                              // 0..7
    const int c64 = gw - t * 40;                        // 0..39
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
    dmtp_quant_group64(v0, v1, lane,
                       xq + static_cast<size_t>(t) * (kD / 4),
                       xs + static_cast<size_t>(t) * (kD / 64), c64);
    pdl_trigger();
}

// ============================================================================
// 6. Split-K Reduce + RMSNorm + Q8_64 (+ optional FP32 `xn_out`) for `rows` rows.
//    Grid `rows`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_rmsnorm_quant(
    const float* __restrict__ x,       // [nsplit][rows, 2560]
    int32_t nsplit,
    int64_t split_stride,
    const float* __restrict__ w,       // [2560]
    uint32_t* __restrict__ xq,         // [rows, 640]
    float* __restrict__ xs,            // [rows, 40]
    float* __restrict__ xn_out) {      // optional [rows, 2560]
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
        dmtp_quant_group64(n0, n1, lane,
                           xq + static_cast<size_t>(r) * (kD / 4),
                           xs + static_cast<size_t>(r) * (kD / 64), c64);
    }
    pdl_trigger();
}

// ============================================================================
// 6b. Quantize `[rows, 2560]` FP32 -> Group-32 INT8 (`xq32 [rows, 640]`, `xs32 [rows, 80]`,
//     `xsum32 [rows, 80]`) for zero-extra-VRAM Qwen3.8 affine-Q4/Q8 `lm_head`.
//     Grid `(10, rows)` (`10 * 8 = 80` groups exact), Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_quant_q8_32(
    const float* __restrict__ xn,      // [rows, 2560]
    uint32_t* __restrict__ xq32,       // [rows, 640] (`80` groups x `8` uint32 = `2560` bytes)
    float* __restrict__ xs32,          // [rows, 80]
    float* __restrict__ xsum32,        // [rows, 80]
    int32_t rows) {
    pdl_wait();
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..79
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (r < rows && g < 80) {
        const float v = xn[static_cast<size_t>(r) * kD + g * 32 + lane];
        float am = fabsf(v);
        float sum = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f * ptx_rcp(am)) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * inv)));
        const uint32_t b = static_cast<uint32_t>(q) & 0xFFu;
        const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
        const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b, 2);
        const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b, 3);
        if ((lane & 3) == 0) {
            xq32[static_cast<size_t>(r) * 640u + g * 8 + (lane >> 2)] =
                b | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) {
            xs32[static_cast<size_t>(r) * 80u + g] = sc;
            xsum32[static_cast<size_t>(r) * 80u + g] = sum;
        }
    }
    pdl_trigger();
}

// ============================================================================
// 7. Dynamic 2-Tap Group-16 Causal Pre-Conv -> Q8_64 (`kD = 2560`, `kGroups = 160`).
//    Grid `40` (`40 * 8 = 320` groups = `8 * 40`), Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_conv2_quant(
    const float* __restrict__ z,       // [8, 2560]
    const float* __restrict__ dyn,     // [ndyn][8, 640]
    int32_t ndyn,
    const float* __restrict__ base,    // [4, 2560]
    uint32_t* __restrict__ xq,         // [8, 640]
    float* __restrict__ xs) {          // [8, 40]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..319
    const int t = gw / 40;                              // 0..7
    const int c64 = gw - t * 40;                        // 0..39
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;                               // 0..159
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (static_cast<size_t>(s) * kBlock + t) * kDyn;
        d0 += dr[g];
        d1 += dr[kGroups + g];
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
    dmtp_quant_group64(v0, v1, lane,
                       xq + static_cast<size_t>(t) * (kD / 4),
                       xs + static_cast<size_t>(t) * (kD / 64), c64);
    pdl_trigger();
}

// ============================================================================
// 8. Dynamic 2-Tap Group-16 Causal Post-Conv Residual.
//    Grid `(10, 8)`, Block `256` (`10 * 256 = 2560`).
// ============================================================================
extern "C" __global__ void q38_dmtp_conv2_post(
    const float* __restrict__ zp,      // [nsplit][8, 2560]
    int32_t nsplit,
    const float* __restrict__ dyn,     // [ndyn][8, 640]
    int32_t ndyn,
    const float* __restrict__ base,    // [4, 2560]
    float* __restrict__ x) {           // [8, 2560]
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int g = c >> 4;
    const size_t ss = static_cast<size_t>(kBlock) * kD;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[static_cast<size_t>(s) * ss + static_cast<size_t>(t) * kD + c];
        if (t > 0) z1 += zp[static_cast<size_t>(s) * ss + static_cast<size_t>(t - 1) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (static_cast<size_t>(s) * kBlock + t) * kDyn;
        d2 += dr[2 * kGroups + g];
        d3 += dr[3 * kGroups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[static_cast<size_t>(t) * kD + c] += a;
    pdl_trigger();
}

// ============================================================================
// 9. INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM
//    `4` warps x `16` rows x `8` tokens = `64` rows/CTA (`13,056 B` SMEM -> `4 CTAs/SM`).
//    Supports arbitrary `batch_n <= 8` (`part` stride = `batch_n * rows`, reads `min(t, batch_n - 1)`).
//    Grid `(rows / 64, cols16 / slice16)`, Block `128`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) q38_dmtp_gemm_sk(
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
    int32_t batch_n) {
    __shared__ uint32_t sB[16][8][16];    // 8,192 B (`slice64 <= 16`)
    __shared__ uint32_t sA[4][16][16];    // 4,096 B
    __shared__ float sxs[8][16];          //   512 B
    __shared__ float sws[4][16];          //   256 B (`13,056 B` total)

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
        const int tr = (t < batch_n) ? t : 0;
        *reinterpret_cast<uint4*>(&sB[g][t][(c4 ^ ((t >> 1) & 3)) * 4]) =
            x_q8[static_cast<size_t>(tr) * cols16 + c0_16 + j16];
    }
    for (int idx = tid; idx < 8 * slice64; idx += 128) {
        const int t = idx / slice64;
        const int g = idx - t * slice64;
        const int tr = (t < batch_n) ? t : 0;
        sxs[t][g] = x_sc64[static_cast<size_t>(tr) * cols64 + c0_64 + g];
    }
    __syncthreads();

    const uint4* w_ptr = w_q8 + static_cast<size_t>(prow_base + r_ld) * cols16 + c0_16;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(prow_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    uint4 nw0 = w_ptr[h_ld * 2 + 0];
    uint4 nw1 = w_ptr[h_ld * 2 + 1];
    float nws = (lane < 16) ? ws_ptr[static_cast<size_t>(lane) * cols64] : 0.0f;
    for (int g = 0; g < slice64; ++g) {
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = nw0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = nw1;
        if (lane < 16) sws[warp][lane] = nws;
        __syncwarp();
        if (g + 1 < slice64) {
            nw0 = w_ptr[(g + 1) * 4 + h_ld * 2 + 0];
            nw1 = w_ptr[(g + 1) * 4 + h_ld * 2 + 1];
            if (lane < 16) nws = ws_ptr[static_cast<size_t>(lane) * cols64 + (g + 1)];
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ac4 = kk * 2 + (lane >> 4);
            const int bc4 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3, b0, b1;
            dmtp_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[warp][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            dmtp_ldmatrix_x2_b16(b0, b1, &sB[g][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
            dmtp_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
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
    float* dst = part + static_cast<size_t>(blockIdx.y) * static_cast<size_t>(batch_n) * rows;
    if (t0 < batch_n) {
        dst[static_cast<size_t>(t0) * rows + row_base + gid] = acc0;
        dst[static_cast<size_t>(t0) * rows + row_base + gid + 8] = acc2;
    }
    if (t1 < batch_n) {
        dst[static_cast<size_t>(t1) * rows + row_base + gid] = acc1;
        dst[static_cast<size_t>(t1) * rows + row_base + gid + 8] = acc3;
    }
}

// ============================================================================
// 10. Per-Head RMSNorm + NeoX RoPE (`theta = 10000.0`) for `8` KV + `32` Q heads.
//     Grid `(do_q ? 40 : 8, rows, layers)`, Block `128`.
// ============================================================================
extern "C" __global__ void q38_dmtp_qk_prep(
    const float* __restrict__ qkv,            // [nsplit][rows, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    int32_t layer_cols,
    float* __restrict__ q_out,                // [rows, 4096]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [layers, 64]
    const float* __restrict__ inv_freq64,     // [64]
    int32_t pos0,
    int32_t cap,
    int64_t ring_layer,
    void* __restrict__ k_ring,                // [layers, cap, 1024] BF16
    void* __restrict__ v_ring,                // [layers, cap, 1024] BF16
    const int32_t* __restrict__ step_meta) {  // optional [anchor, t1_tok, pos0, lo, hi, use_t1_cond]
    pdl_wait();
    __shared__ float smem_hd[128];
    const int hh = blockIdx.x;
    const int r = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x;
    const int eff_pos0 = (step_meta != nullptr) ? step_meta[2] : pos0;
    const int pos = eff_pos0 + r;
    const float* row = qkv + static_cast<size_t>(r) * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 8) {
        const int col = k_col + l * layer_cols + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p + l * 64, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kKv);
        const size_t cell = static_cast<size_t>(l) * static_cast<size_t>(ring_layer) +
                            static_cast<size_t>(pos % cap) * kKv + hh * 128 + d;
        const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
        const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
        const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
        const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
        if ((d & 1) == 0) {
            static_cast<uint32_t*>(k_ring)[cell >> 1] = kp;
            static_cast<uint32_t*>(v_ring)[cell >> 1] = vp;
        }
    } else {
        const int col = (hh - 8) * 128 + d;
        q_out[static_cast<size_t>(r) * kQ + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
    pdl_trigger();
}

// ============================================================================
// 11a. GQA 4x8 Fused Sliding-Window Attention (`8` KV splits, `32` queries per KV sweep!).
//      Grid `(8, 8)` (`kvh in 0..7`, `sp in 0..7` = `64` CTAs), Block `512` (`16` warps:
//      `qh = warp & 3` in `0..3`, `tr = warp >> 2` in `0..3` -> `t0 = tr`, `t1 = tr + 4`).
//      `8 KiB` SMEM (`<= 64 KiB` carveout), `STACK: 0`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) q38_dmtp_attn_gqa4x8_split(
    const float* __restrict__ q,           // [8, 4096]
    const void* __restrict__ k_ring,       // [cap, 1024] BF16
    const void* __restrict__ v_ring,       // [cap, 1024] BF16
    int32_t lo_arg,
    int32_t hi_arg,
    int32_t cap,
    float* __restrict__ split_out,         // [8, 8, 32, 130]: [split, t, h, (m, l, o[128])]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    pdl_trigger();
    const int32_t lo = (step_meta != nullptr) ? step_meta[3] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[4] : hi_arg;
    constexpr int kSplits = 8;
    constexpr int kTile = 8;
    __shared__ float4 s_k[kTile][32];      // 4,096 B
    __shared__ float4 s_v[kTile][32];      // 4,096 B

    const int kvh = blockIdx.x;            // 0..7
    const int sp = blockIdx.y;             // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..15
    const int lane = tid & 31;
    const int qh = warp & 3;               // 0..3
    const int t0 = warp >> 2;              // 0..3
    const int t1 = t0 + 4;                 // 4..7
    const int h = kvh * 4 + qh;            // 0..31

    const float4 q0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t0) * kQ + h * 128)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t1) * kQ + h * 128)[lane];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    float m0 = -1e30f, l0 = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int p_lo = lo + sp * chunk;
    const int p_hi = min(hi, p_lo + chunk);

    for (int base = p_lo; base < p_hi; base += kTile) {
        const int n_cur = min(kTile, p_hi - base);
        if (tid < n_cur * 32) {
            const int j = tid >> 5;
            const int l = tid & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kKv + kvh * 128;
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + l];
            s_k[j][l] = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
        } else if (tid >= 256 && (tid - 256) < n_cur * 32) {
            const int idx = tid - 256;
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kKv + kvh * 128;
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + l];
            s_v[j][l] = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        }
        __syncthreads();

        for (int j = 0; j < n_cur; ++j) {
            const float4 k4 = s_k[j][lane];
            const float4 v4 = s_v[j][lane];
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
        __syncthreads();
    }

    float* dst0 = split_out + ((static_cast<size_t>(sp) * kBlock + t0) * 32 + h) * 130;
    float* dst1 = split_out + ((static_cast<size_t>(sp) * kBlock + t1) * 32 + h) * 130;
    if (lane == 0) {
        dst0[0] = m0; dst0[1] = l0;
        dst1[0] = m1; dst1[1] = l1;
    }
    dst0[2 + lane * 4 + 0] = o0x; dst0[2 + lane * 4 + 1] = o0y;
    dst0[2 + lane * 4 + 2] = o0z; dst0[2 + lane * 4 + 3] = o0w;
    dst1[2 + lane * 4 + 0] = o1x; dst1[2 + lane * 4 + 1] = o1y;
    dst1[2 + lane * 4 + 2] = o1z; dst1[2 + lane * 4 + 3] = o1w;
}

// ============================================================================
// 11b. Stage 2 Merge of 8 KV Splits -> Q8_64 `[8, 1024]` (`kQ = 4096`).
//      Grid `(32, 8)`, Block `128`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 6) q38_dmtp_attn_gqa4x8_merge(
    const float* __restrict__ split_out, // [8, 8, 32, 130]
    uint32_t* __restrict__ xq,           // [8, 1024]
    float* __restrict__ xs) {            // [8, 64]
    pdl_wait();
    pdl_trigger();
    constexpr int kSplits = 8;
    __shared__ float smem_out[128];
    const int h = blockIdx.x;            // 0..31
    const int t = blockIdx.y;            // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * kBlock + t) * 32 + h) * 130;
        if (src[1] > 0.0f) m_max = fmaxf(m_max, src[0]);
    }
    float den = 0.0f, num = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * kBlock + t) * 32 + h) * 130;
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
        dmtp_quant_group64(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                           xq + static_cast<size_t>(t) * (kQ / 4),
                           xs + static_cast<size_t>(t) * (kQ / 64), h * 2 + warp);
    }
}

// ============================================================================
// 12. SwiGLU + Q8_64 Quant (`kFf = 7680` -> `120` groups/row x `8` rows = `960` warps).
//     Grid `120`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_silu_quant(
    const float* __restrict__ gu,      // [nsplit][8, 2 * 7680]
    int32_t nsplit,
    uint32_t* __restrict__ xq,         // [8, 1920]
    float* __restrict__ xs) {          // [8, 120]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..959
    const int t = gw / 120;                             // 0..7
    const int c64 = gw - t * 120;                       // 0..119
    const int c = c64 * 64 + lane * 2;
    const size_t ss = static_cast<size_t>(kBlock) * (2 * kFf);
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float* row = gu + static_cast<size_t>(s) * ss + static_cast<size_t>(t) * (2 * kFf);
        const float2 gp = *reinterpret_cast<const float2*>(row + c);
        const float2 up = *reinterpret_cast<const float2*>(row + kFf + c);
        g0 += gp.x; g1 += gp.y; u0 += up.x; u1 += up.y;
    }
    const float v0 = (g0 * ptx_sigmoid(g0)) * u0;
    const float v1 = (g1 * ptx_sigmoid(g1)) * u1;
    dmtp_quant_group64(v0, v1, lane,
                       xq + static_cast<size_t>(t) * (kFf / 4),
                       xs + static_cast<size_t>(t) * (kFf / 64), c64);
    pdl_trigger();
}

// ============================================================================
// 13a. Zero-Extra-VRAM Persistent Group-32 Affine-Q4 LM Head (`[248320, 2560]` -> `[B, 248320]`).
//      Reads target's existing `lm_head` (`w_u128 [V, 80]`, `sc_u32 [V, 40]`, `bi_u32 [V, 40]`).
//      Uses `15.36 KiB` SMEM (`sx[8][640]`, `sxs[8][80]`, `sxb[8][80]`) + `__dp4a`.
//      Grid `<= 880`, Block `256` (`8` warps, `2` rows/warp = `16` rows/tile).
// ============================================================================
__device__ __forceinline__ void unpack_u4_to_i8x4(uint32_t w, int& lo, int& hi) {
    // 8 unsigned 4-bit nibbles `q0..q7` in `w`:
    // q0=(w>>0)&F, q1=(w>>4)&F, q2=(w>>8)&F, q3=(w>>12)&F -> packed into `lo` (bytes 0..3)
    // q4=(w>>16)&F, q5=(w>>20)&F, q6=(w>>24)&F, q7=(w>>28)&F -> packed into `hi` (bytes 0..3)
    const uint32_t w0 = w & 0x0000FFFFu;
    const uint32_t w1 = w >> 16;
    lo = static_cast<int>(
        ((w0 & 0x000Fu)) |
        ((w0 & 0x00F0u) << 4) |
        ((w0 & 0x0F00u) << 8) |
        ((w0 & 0xF000u) << 12));
    hi = static_cast<int>(
        ((w1 & 0x000Fu)) |
        ((w1 & 0x00F0u) << 4) |
        ((w1 & 0x0F00u) << 8) |
        ((w1 & 0xF000u) << 12));
}

extern "C" __global__ void __launch_bounds__(256) q38_dmtp_lm_head_q4(
    const uint4* __restrict__ w_u128,      // [rows, 80]
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ bi_u32,   // [rows, 40]
    const uint32_t* __restrict__ xq32,     // [B, 640]
    const float* __restrict__ xs32,        // [B, 80]
    const float* __restrict__ xsum32,      // [B, 80]
    float* __restrict__ y,                 // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint32_t sx[8][640];        // 20,480 B (8 x 80 groups x 8 words)
    __shared__ float sxs[8][80];           //  2,560 B
    __shared__ float sxb[8][80];           //  2,560 B (`25,600 B` total <= 64 KiB!)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;

    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * 640; i += 256) {
        const int t = i / 640;
        const int j = i - t * 640;
        sx[t][j] = xq32[i];
    }
    for (int i = threadIdx.x; i < B * 80; i += 256) {
        const int t = i / 80;
        const int j = i - t * 80;
        sxs[t][j] = xs32[i];
        sxb[t][j] = xsum32[i];
    }
    __syncthreads();

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        const int row1 = row0 + 1;
        const bool v0 = (row0 < rows);
        const bool v1 = (row1 < rows);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int g = pass * 32 + lane;
            if (g < 80) {
                uint4 pk0 = v0 ? w_u128[static_cast<size_t>(row0) * 80u + g] : make_uint4(0, 0, 0, 0);
                uint4 pk1 = v1 ? w_u128[static_cast<size_t>(row1) * 80u + g] : make_uint4(0, 0, 0, 0);
                const float sc0 = v0 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row0) * 40u, g) : 0.0f;
                const float bi0 = v0 ? load_bf16_from_u32(bi_u32 + static_cast<size_t>(row0) * 40u, g) : 0.0f;
                const float sc1 = v1 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row1) * 40u, g) : 0.0f;
                const float bi1 = v1 ? load_bf16_from_u32(bi_u32 + static_cast<size_t>(row1) * 40u, g) : 0.0f;

                int q0[8], q1[8];
                unpack_u4_to_i8x4(pk0.x, q0[0], q0[1]);
                unpack_u4_to_i8x4(pk0.y, q0[2], q0[3]);
                unpack_u4_to_i8x4(pk0.z, q0[4], q0[5]);
                unpack_u4_to_i8x4(pk0.w, q0[6], q0[7]);
                unpack_u4_to_i8x4(pk1.x, q1[0], q1[1]);
                unpack_u4_to_i8x4(pk1.y, q1[2], q1[3]);
                unpack_u4_to_i8x4(pk1.z, q1[4], q1[5]);
                unpack_u4_to_i8x4(pk1.w, q1[6], q1[7]);

                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < B) {
                        int d0 = 0, d1 = 0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int xv = static_cast<int>(sx[t][g * 8 + k]);
                            d0 = __dp4a(q0[k], xv, d0);
                            d1 = __dp4a(q1[k], xv, d1);
                        }
                        const float xs = sxs[t][g];
                        const float xb = sxb[t][g];
                        a[t] = __fmaf_rn(static_cast<float>(d0), sc0 * xs, __fmaf_rn(bi0, xb, a[t]));
                        b[t] = __fmaf_rn(static_cast<float>(d1), sc1 * xs, __fmaf_rn(bi1, xb, b[t]));
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float r0 = warp_sum(a[t]);
                const float r1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (v0) y[static_cast<size_t>(t) * y_stride + row0] = r0;
                    if (v1) y[static_cast<size_t>(t) * y_stride + row1] = r1;
                }
            }
        }
    }
}

// ============================================================================
// 13b. Zero-Extra-VRAM Persistent Group-32 Symmetric-Q8 LM Head fallback (`bi == nullptr`).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q38_dmtp_lm_head_q8(
    const uint4* __restrict__ w_u128,      // [rows, 160] (2 uint4 per 32-group)
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ xq32,     // [B, 640]
    const float* __restrict__ xs32,        // [B, 80]
    float* __restrict__ y,                 // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint32_t sx[8][640];        // 20,480 B
    __shared__ float sxs[8][80];           //  2,560 B
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;

    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * 640; i += 256) {
        const int t = i / 640;
        const int j = i - t * 640;
        sx[t][j] = xq32[i];
    }
    for (int i = threadIdx.x; i < B * 80; i += 256) {
        const int t = i / 80;
        const int j = i - t * 80;
        sxs[t][j] = xs32[i];
    }
    __syncthreads();

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        const int row1 = row0 + 1;
        const bool v0 = (row0 < rows);
        const bool v1 = (row1 < rows);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int g = pass * 32 + lane;
            if (g < 80) {
                uint4 a0 = v0 ? w_u128[static_cast<size_t>(row0) * 160u + 2 * g] : make_uint4(0, 0, 0, 0);
                uint4 a1 = v0 ? w_u128[static_cast<size_t>(row0) * 160u + 2 * g + 1] : make_uint4(0, 0, 0, 0);
                uint4 b0 = v1 ? w_u128[static_cast<size_t>(row1) * 160u + 2 * g] : make_uint4(0, 0, 0, 0);
                uint4 b1 = v1 ? w_u128[static_cast<size_t>(row1) * 160u + 2 * g + 1] : make_uint4(0, 0, 0, 0);
                const float sc0 = v0 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row0) * 40u, g) : 0.0f;
                const float sc1 = v1 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row1) * 40u, g) : 0.0f;
                const int q0[8] = {static_cast<int>(a0.x), static_cast<int>(a0.y), static_cast<int>(a0.z), static_cast<int>(a0.w),
                                   static_cast<int>(a1.x), static_cast<int>(a1.y), static_cast<int>(a1.z), static_cast<int>(a1.w)};
                const int q1[8] = {static_cast<int>(b0.x), static_cast<int>(b0.y), static_cast<int>(b0.z), static_cast<int>(b0.w),
                                   static_cast<int>(b1.x), static_cast<int>(b1.y), static_cast<int>(b1.z), static_cast<int>(b1.w)};
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < B) {
                        int d0 = 0, d1 = 0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int xv = static_cast<int>(sx[t][g * 8 + k]);
                            d0 = __dp4a(q0[k], xv, d0);
                            d1 = __dp4a(q1[k], xv, d1);
                        }
                        const float xs = sxs[t][g];
                        a[t] = __fmaf_rn(static_cast<float>(d0), sc0 * xs, a[t]);
                        b[t] = __fmaf_rn(static_cast<float>(d1), sc1 * xs, b[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float r0 = warp_sum(a[t]);
                const float r1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (v0) y[static_cast<size_t>(t) * y_stride + row0] = r0;
                    if (v1) y[static_cast<size_t>(t) * y_stride + row1] = r1;
                }
            }
        }
    }
}

// ============================================================================
// 14. Exact Top-16 + Tail LSE Partition & Merge (`kVocab = 248320`, `kChunks = 32`).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q38_dmtp_top16_part(
    const float* __restrict__ logits,  // [n, V]
    int32_t V,
    int32_t* __restrict__ part) {      // [n, kChunks, 34]
    pdl_wait();
    __shared__ float s_sc[8][kTop];
    __shared__ int s_id[8][kTop];
    __shared__ float m_sc[kTop];
    __shared__ int m_id[kTop];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const int d = blockIdx.x;
    const int ch = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (V + n_chunks - 1) / n_chunks;
    const int lo = ch * chunk;
    const int hi = min(V, lo + chunk);
    const float* row = logits + static_cast<size_t>(d) * V;

    float lm = -3.0e38f;
    float ll = 0.0f;
    float best_s = -3.0e38f;
    int best_i = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = row[i];
        if (v > lm) {
            ll = ll * ptx_exp(lm - v) + 1.0f;
            lm = v;
        } else {
            ll += ptx_exp(v - lm);
        }
        if (dmtp_before(v, i, best_s, best_i)) {
            best_s = v;
            best_i = i;
        }
    }

    // Reduce warp LSE
    float wm = lm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
    }
    float wl = warp_sum(ll * ptx_exp(lm - wm));
    if (lane == 0) {
        s_m[warp] = wm;
        s_l[warp] = wl;
    }

    // Each thread tracks its local top-2 across its stride (~31 items) -> 64 items/warp -> exact top-16.
    float t_sc[2] = {-3.0e38f, -3.0e38f};
    int t_id[2] = {0x7fffffff, 0x7fffffff};
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = row[i];
        if (dmtp_before(v, i, t_sc[0], t_id[0])) {
            t_sc[1] = t_sc[0]; t_id[1] = t_id[0];
            t_sc[0] = v; t_id[0] = i;
        } else if (dmtp_before(v, i, t_sc[1], t_id[1])) {
            t_sc[1] = v; t_id[1] = i;
        }
    }
    int cur_slot = 0;
    float cs = t_sc[0];
    int ci = t_id[0];
    for (int k = 0; k < kTop; ++k) {
        float ms = cs;
        int mi = ci;
        int ml = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xFFFFFFFFu, ms, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            const int ol = __shfl_xor_sync(0xFFFFFFFFu, ml, off);
            if (dmtp_before(os, oi, ms, mi)) { ms = os; mi = oi; ml = ol; }
        }
        if (lane == 0) {
            s_sc[warp][k] = ms;
            s_id[warp][k] = mi;
        }
        if (lane == ml) {
            cur_slot++;
            if (cur_slot == 1) { cs = t_sc[1]; ci = t_id[1]; }
            else { cs = -3.0e38f; ci = 0x7fffffff; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bm = s_m[0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_m[w]);
        float bl = 0.0f;
        for (int w = 0; w < 8; ++w) bl += s_l[w] * ptx_exp(s_m[w] - bm);

        #pragma unroll
        for (int k = 0; k < kTop; ++k) { m_sc[k] = -3.0e38f; m_id[k] = 0x7fffffff; }
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < kTop; ++k) {
                dmtp_ins16(m_sc, m_id, s_sc[w][k], s_id[w][k]);
            }
        }
        int32_t* out = part + (static_cast<size_t>(d) * n_chunks + ch) * 34;
        for (int k = 0; k < kTop; ++k) {
            out[k] = m_id[k];
            out[16 + k] = __float_as_int(m_sc[k]);
        }
        out[32] = __float_as_int(bm);
        out[33] = __float_as_int(bl);
    }
    pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(32) q38_dmtp_top16_merge(
    const int32_t* __restrict__ part,  // [n, n_chunks, 34]
    int32_t* __restrict__ cand,        // [n, 32]
    float* __restrict__ tail,          // [n, 2]
    int32_t n_chunks) {
    pdl_wait();
    const int d = blockIdx.x;
    const int lane = threadIdx.x;
    const int32_t* base = part + static_cast<size_t>(d) * n_chunks * 34;

    float cm = (lane < n_chunks) ? __int_as_float(base[lane * 34 + 32]) : -3.0e38f;
    float cl = (lane < n_chunks) ? __int_as_float(base[lane * 34 + 33]) : 0.0f;
    float gm = cm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
    }
    float gl = warp_sum((lane < n_chunks) ? (cl * ptx_exp(cm - gm)) : 0.0f);

    __shared__ float sc[kTop];
    __shared__ int id[kTop];
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < kTop; ++k) { sc[k] = -3.0e38f; id[k] = 0x7fffffff; }
        for (int c = 0; c < n_chunks; ++c) {
            const int32_t* p = base + c * 34;
            for (int k = 0; k < kTop; ++k) {
                dmtp_ins16(sc, id, __int_as_float(p[16 + k]), p[k]);
            }
        }
        int32_t* co = cand + static_cast<size_t>(d) * 32;
        for (int k = 0; k < kTop; ++k) {
            co[k] = id[k];
            co[16 + k] = __float_as_int(sc[k]);
        }
        tail[d * 2 + 0] = gm;
        tail[d * 2 + 1] = gl;
    }
    pdl_trigger();
}

// ============================================================================
// 15. Rank-256 Bilinear Path Selector seeded by `s_prev = T1` (`step_meta[1]`)!
//     Walks `d = 0..n-1` (`n <= 7`) over scored slots `1..=n` to emit `[T2..T_{n+1}]`.
//     Grid `1`, Block `512` (`16` warps = `16` candidates in parallel!).
// ============================================================================
extern "C" __global__ void __launch_bounds__(512) q38_dmtp_select(
    int32_t seed_tok,                  // T1 (when step_meta == nullptr)
    const int32_t* __restrict__ cand,  // [n, 32]
    const float* __restrict__ tail,    // [n, 2]
    const float* __restrict__ g,       // [g_splits][8, 256] (reads slots 1..=n!)
    int32_t g_splits,
    int32_t g_split_stride,            // 8 * 256 = 2048
    const uint32_t* __restrict__ pred, // [vocab, 128] BF16 pairs
    const uint32_t* __restrict__ succ, // [vocab, 128] BF16 pairs
    int32_t n,                         // 1..7
    int32_t* __restrict__ ids,         // [n] -> T2..T_{n+1}
    float* __restrict__ conf,          // [n]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sg[7][kRank];     // 7,168 B
    __shared__ float s_sc[kTop];
    __shared__ int s_id[kTop];
    __shared__ int s_prev;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;         // 0..15
    const int lane = tid & 31;

    // Reduce Split-K `g` for scored query slots `1..=n` into `sg[0..n-1]`.
    for (int idx = tid; idx < n * kRank; idx += 512) {
        const int d = idx >> 8;        // 0..n-1 -> block slot `d + 1`!
        const int k = idx & 255;
        float v = 0.0f;
        for (int s = 0; s < g_splits; ++s) {
            v += g[static_cast<size_t>(s) * g_split_stride + static_cast<size_t>(d + 1) * kRank + k];
        }
        sg[d][k] = v;
    }
    if (tid == 0) {
        s_prev = (step_meta != nullptr) ? step_meta[1] : seed_tok;
    }
    __syncthreads();

    for (int d = 0; d < n; ++d) {
        const int prev = s_prev;
        const int cid = cand[d * 32 + warp];
        const bool valid = (cid >= 0 && cid < kVocab && prev >= 0 && prev < kVocab);
        const float raw = valid ? __int_as_float(cand[d * 32 + 16 + warp]) : -3.0e38f;
        float acc = 0.0f;
        if (valid) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j; // 0..127
                const uint32_t pp = ld_global_u32(pred + static_cast<size_t>(prev) * 128u + pi);
                const uint32_t sp = ld_global_u32(succ + static_cast<size_t>(cid) * 128u + pi);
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
            s_sc[warp] = valid ? (raw + acc) : -3.0e38f;
            s_id[warp] = valid ? cid : 0x7fffffff;
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int c = 1; c < kTop; ++c) {
                if (dmtp_before(s_sc[c], s_id[c], s_sc[best], s_id[best])) best = c;
            }
            const float top = s_sc[best];
            const float m_t = tail[d * 2 + 0];
            const float l_t = tail[d * 2 + 1];
            const float m_ref = fmaxf(top, m_t);
            float z = l_t * ptx_exp(m_t - m_ref);
            for (int c = 0; c < kTop; ++c) {
                if (s_id[c] >= 0 && s_id[c] < kVocab) {
                    const float raw_c = __int_as_float(cand[d * 32 + 16 + c]);
                    z += ptx_exp(s_sc[c] - m_ref) - ptx_exp(raw_c - m_ref);
                }
            }
            z = fmaxf(z, ptx_exp(top - m_ref));
            ids[d] = s_id[best];
            conf[d] = __fdividef(ptx_exp(top - m_ref), z);
            s_prev = s_id[best];
        }
        __syncthreads();
    }
}

} // namespace leansonic::qwen38_dmtp
