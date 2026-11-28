// ============================================================================
// LeanSonic — Qwen3.8-Flash-Next Tiered VRAM / Host-Pinned GPU Engram Gather
// Target: NVIDIA Blackwell (`sm_120a` — RTX PRO 6000/5000/4500, RTX 5070 Ti / 5060 Ti)
//
// Architecture & Attribution:
//   - Direct GPU-side `Q38TILE4` (`370 B` 4-row tiles + VRAM 10-bit BF16 dictionaries)
//     and `Planes` (raw BF16 & `Q38DICT1` variable-bitwidth frames) gather + dequantization,
//     cutting per-token PCIe traffic by ~6.8x (`~1.48 KiB/tok` from Pinned Host RAM, `0 B`
//     from VRAM-resident shards) and eliminating host CPU decompression loops (#298).
//   - Dedicated side-stream (`ple_stream`) Layer-0 asynchronous fork-join overlap inspired by
//     Basalt (https://github.com/jesdga95/basalt, MIT License) and
//     Strata (https://github.com/Niko1221/Strata, MIT License).
//
// Obeys all Gate 2 static SASS rules (`ci/audit_sass.py`):
//   - `STACK: 0` (zero local-memory register spills)
//   - Zero `CALL.REL.NOINC` subroutine calls
//   - Zero 8-bit scalar `LDG.E.[U/S]8` (all descriptors/weights/indices read via 16/32/128-bit loads)
//   - Exact IEEE-754 `fma.rn.f32` (non-FTZ) matching Rust `f32::mul_add` at `0-ULP`
// ============================================================================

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

namespace leansonic::qwen38_engram {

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

struct __align__(16) Q38ShardGpuDesc {
    uint64_t w_ptr;       // Tile4: shard base ptr; Planes: weight plane ptr (`[rows, 20]` u32)
    uint64_t sc_ptr;      // Planes: scale plane ptr (raw `[rows, 5]` u16 or Q38DICT1 payload ptr)
    uint64_t bi_ptr;      // Planes: bias plane ptr  (raw `[rows, 5]` u16 or Q38DICT1 payload ptr)
    uint32_t tile_off;    // Tile4: `bias_end` byte offset (2-byte aligned); Planes: 0
    uint32_t mode_packed; // [7:0]=format (0=Tile4, 1=Planes), [15:8]=sc_bits (255=raw), [23:16]=bi_bits (255=raw)
    uint32_t sc_dict_off; // Offset (in `u16` words) into `dict_pool`
    uint32_t bi_dict_off; // Offset (in `u16` words) into `dict_pool`
    uint32_t sc_dict_len; // Dictionary word count
    uint32_t bi_dict_len; // Dictionary word count
    uint32_t _pad0;
    uint32_t _pad1;
};

struct __align__(16) Q38PleMetaGpu {
    int64_t multipliers[4]; // [0..2] active, [3] pad
    int64_t head_sizes[16];
    int64_t head_offsets[16];
    int64_t shard_rows;
    uint32_t num_shards;
    uint32_t _pad;
};

} // namespace leansonic::qwen38_engram

extern "C" __global__ __launch_bounds__(256, 6) void q38_engram_gather_gpu(
    const int4* __restrict__ trigrams,
    const leansonic::qwen38_engram::Q38PleMetaGpu* __restrict__ meta,
    const leansonic::qwen38_engram::Q38ShardGpuDesc* __restrict__ descs,
    const uint16_t* __restrict__ dict_pool,
    float* __restrict__ out_ple,
    int32_t early_pdl)
{
    using namespace leansonic::qwen38_engram;
    pdl_wait();
    if (early_pdl != 0) {
        // Safe only when the immediately following kernel on the same stream (e.g. `embed_init_hc4`)
        // does not read `out_ple`, allowing `embed_init_hc4` to overlap with our PCIe zero-copy gather!
        pdl_trigger();
    }

    const int b = static_cast<int>(blockIdx.y);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int h = static_cast<int>(blockIdx.x * 8u) + warp_id;

    const int4 tri = trigrams[b];
    const int64_t s0 = static_cast<int64_t>(tri.y);
    const int64_t s1 = static_cast<int64_t>(tri.z);
    const int64_t s2 = static_cast<int64_t>(tri.w);

    uint64_t mix_u = (static_cast<uint64_t>(s0) * static_cast<uint64_t>(meta->multipliers[0]))
                   ^ (static_cast<uint64_t>(s1) * static_cast<uint64_t>(meta->multipliers[1]));
    if (h >= 8) {
        mix_u ^= (static_cast<uint64_t>(s2) * static_cast<uint64_t>(meta->multipliers[2]));
    }
    const int64_t mixed = static_cast<int64_t>(mix_u);
    const uint32_t h_sz = static_cast<uint32_t>(meta->head_sizes[h]);
    const bool neg = (mixed < 0);
    const uint64_t u = neg ? (~mix_u) : mix_u;
    uint32_t rem = (static_cast<uint32_t>(u >> 32)) % h_sz;
    const uint32_t lo = static_cast<uint32_t>(u);
#pragma unroll
    for (int bit = 31; bit >= 0; --bit) {
        rem = (rem << 1) | ((lo >> bit) & 1u);
        if (rem >= h_sz) {
            rem -= h_sz;
        }
    }
    if (neg) {
        rem = (h_sz - 1u) - rem;
    }
    const uint32_t gid = rem + static_cast<uint32_t>(meta->head_offsets[h]);
    const uint32_t s_rows = static_cast<uint32_t>(meta->shard_rows);
    const uint32_t shard_idx = gid / s_rows;
    const uint32_t row_idx = gid % s_rows;

    const Q38ShardGpuDesc desc = descs[shard_idx];
    const uint32_t fmt = desc.mode_packed & 0xffu;

    uint32_t w32 = 0u;
    float my_param = 0.0f;

    if (fmt == 0u) {
        const uint64_t tile_idx = static_cast<uint64_t>(row_idx >> 2);
        const uint32_t slot = row_idx & 3u;
        const uint64_t tile_byte_off = static_cast<uint64_t>(desc.tile_off) + tile_idx * 370ull;
        const uint64_t w_byte_off = tile_byte_off + static_cast<uint64_t>(slot) * 80ull;
        const bool unaligned2 = ((w_byte_off & 2ull) != 0ull);
        const uint64_t u32_base = w_byte_off >> 2;

        const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(desc.w_ptr);
        const uint16_t* base_u16 = reinterpret_cast<const uint16_t*>(desc.w_ptr);

        uint32_t wd = 0u;
        if (lane < 20 || (lane == 20 && unaligned2)) {
            wd = base_u32[u32_base + static_cast<uint64_t>(lane)];
        }
        const uint32_t wd_next = __shfl_down_sync(0xffffffffu, wd, 1);
        w32 = unaligned2 ? __funnelshift_r(wd, wd_next, 16u) : wd;

        if (lane < 10) {
            const bool is_bias = (lane >= 5);
            const uint32_t g_idx = is_bias ? static_cast<uint32_t>(lane - 5) : static_cast<uint32_t>(lane);
            const uint64_t plane_byte_off = tile_byte_off + (is_bias ? 345ull : 320ull);
            const uint64_t total_bit =
                (plane_byte_off << 3) + static_cast<uint64_t>(slot * 5u + g_idx) * 10ull;
            const uint64_t h_idx = total_bit >> 4;
            const uint32_t shift = static_cast<uint32_t>(total_bit & 15ull);
            uint32_t raw32 = static_cast<uint32_t>(base_u16[h_idx]);
            if (shift > 6u) {
                raw32 |= static_cast<uint32_t>(base_u16[h_idx + 1ull]) << 16;
            }
            const uint32_t code = (raw32 >> shift) & 0x3ffu;
            const uint32_t dict_off = is_bias ? desc.bi_dict_off : desc.sc_dict_off;
            const uint16_t bf16 = dict_pool[dict_off + code];
            my_param = __uint_as_float(static_cast<uint32_t>(bf16) << 16);
        }
    } else {
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(desc.w_ptr);
        if (lane < 20) {
            w32 = w_u32[static_cast<uint64_t>(row_idx) * 20ull + static_cast<uint64_t>(lane)];
        }
        if (lane < 10) {
            const bool is_bias = (lane >= 5);
            const uint32_t g_idx = is_bias ? static_cast<uint32_t>(lane - 5) : static_cast<uint32_t>(lane);
            const uint32_t bits = is_bias ? ((desc.mode_packed >> 16) & 0xffu)
                                          : ((desc.mode_packed >> 8) & 0xffu);
            const uint16_t* p_u16 =
                reinterpret_cast<const uint16_t*>(is_bias ? desc.bi_ptr : desc.sc_ptr);
            const uint32_t dict_off = is_bias ? desc.bi_dict_off : desc.sc_dict_off;
            uint16_t bf16;
            if (bits == 255u) {
                bf16 = p_u16[static_cast<uint64_t>(row_idx) * 5ull + static_cast<uint64_t>(g_idx)];
            } else if (bits == 0u) {
                bf16 = dict_pool[dict_off];
            } else {
                const uint64_t word_idx =
                    static_cast<uint64_t>(row_idx) * 5ull + static_cast<uint64_t>(g_idx);
                const uint64_t total_bit = word_idx * static_cast<uint64_t>(bits);
                const uint64_t h_idx = total_bit >> 4;
                const uint32_t shift = static_cast<uint32_t>(total_bit & 15ull);
                uint32_t raw32 = static_cast<uint32_t>(p_u16[h_idx]);
                if (shift + bits > 16u) {
                    raw32 |= static_cast<uint32_t>(p_u16[h_idx + 1ull]) << 16;
                }
                const uint32_t mask = (1u << bits) - 1u;
                const uint32_t code = (raw32 >> shift) & mask;
                bf16 = dict_pool[dict_off + code];
            }
            my_param = __uint_as_float(static_cast<uint32_t>(bf16) << 16);
        }
    }

    float* out_h =
        out_ple + (static_cast<uint64_t>(b) * 2560ull + static_cast<uint64_t>(h) * 160ull);
    const int sub_word = lane >> 3;
    const uint32_t nib_shift = static_cast<uint32_t>((lane & 7) * 4);

#pragma unroll
    for (int g = 0; g < 5; ++g) {
        const float sc = __shfl_sync(0xffffffffu, my_param, g);
        const float bi = __shfl_sync(0xffffffffu, my_param, 5 + g);
        const uint32_t word = __shfl_sync(0xffffffffu, w32, g * 4 + sub_word);
        const float nib_f = static_cast<float>((word >> nib_shift) & 0xfu);
        float val;
        asm("fma.rn.f32 %0, %1, %2, %3;\n" : "=f"(val) : "f"(nib_f), "f"(sc), "f"(bi));
        out_h[g * 32 + lane] = val;
    }

    if (early_pdl == 0) {
        pdl_trigger();
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void q38_engram_unpack_compact16_gpu(
    const uint32_t* __restrict__ compact16,
    float* __restrict__ out_ple)
{
    using namespace leansonic::qwen38_engram;
    pdl_wait();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int h = static_cast<int>(blockIdx.x * 8u) + warp_id;

    const uint32_t* head_u32 = compact16 + h * 28; // 112 bytes/head (80B Q4 + 20B BF16 + 12B align)
    const uint16_t* head_u16 = reinterpret_cast<const uint16_t*>(head_u32);
    const uint32_t w32 = (lane < 20) ? head_u32[lane] : 0u;
    float my_param = 0.0f;
    if (lane < 10) {
        const uint16_t bf16 = head_u16[40 + lane];
        my_param = __uint_as_float(static_cast<uint32_t>(bf16) << 16);
    }

    float* out_h = out_ple + static_cast<uint64_t>(h) * 160ull;
    const int sub_word = lane >> 3;
    const uint32_t nib_shift = static_cast<uint32_t>((lane & 7) * 4);

#pragma unroll
    for (int g = 0; g < 5; ++g) {
        const float sc = __shfl_sync(0xffffffffu, my_param, g);
        const float bi = __shfl_sync(0xffffffffu, my_param, 5 + g);
        const uint32_t word = __shfl_sync(0xffffffffu, w32, g * 4 + sub_word);
        const float nib_f = static_cast<float>((word >> nib_shift) & 0xfu);
        float val;
        asm("fma.rn.f32 %0, %1, %2, %3;\n" : "=f"(val) : "f"(nib_f), "f"(sc), "f"(bi));
        out_h[g * 32 + lane] = val;
    }

    pdl_trigger();
}
