#pragma once
// Wide prompt kernels. Algorithmic inspiration: Basalt (jesdga95/basalt, MIT),
// Strata (Niko1221/Strata, MIT), and TensorFold (ashhart/TensorFold, MIT — PR #5602 by @shantanugoel).
// Included after the common Qwen primitives.

#ifndef __CUDACC_RTC__
#include "include/leansonic_verified.cuh"
#endif

// One CTA builds the histogram and scatters into disjoint expert ranges.
// Pair order within a range is immaterial: expert outputs use the original
// (token, top-k slot), and the combine kernel sums those slots in fixed order.
extern "C" __global__ __launch_bounds__(512) void q38_moe_build_plan_wide(const int *ids, int rows,
                                                                          int *offsets,
                                                                          int *pairs) {
    __shared__ int cursor[512];
    __shared__ int warp_counts[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    pdl_wait();
    cursor[tid] = 0;
    __syncthreads();
    for (int i = tid; i < rows * kTopK; i += 512)
        atomicAdd(&cursor[ids[i]], 1);
    __syncthreads();
    const int count = cursor[tid];
    int sum = count;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        int other = __shfl_up_sync(0xffffffff, sum, delta);
        if (lane >= delta)
            sum += other;
    }
    if (lane == 31)
        warp_counts[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int subtotal = lane < 16 ? warp_counts[lane] : 0;
#pragma unroll
        for (int delta = 1; delta < 16; delta *= 2) {
            int other = __shfl_up_sync(0xffffffff, subtotal, delta);
            if (lane >= delta)
                subtotal += other;
        }
        if (lane < 16)
            warp_counts[lane] = subtotal;
    }
    __syncthreads();
    const int begin = sum - count + (warp == 0 ? 0 : warp_counts[warp - 1]);
    offsets[tid] = cursor[tid] = begin;
    if (tid == 511)
        offsets[512] = begin + count;
    __syncthreads();
    for (int i = tid; i < rows * kTopK; i += 512) {
        int dst = atomicAdd(&cursor[ids[i]], 1);
        pairs[dst] = ((i / kTopK) << 8) | (i % kTopK);
    }
    pdl_trigger();
}

// All tiles read the same immutable incoming history. The last three rows
// publish the next history into separate storage to avoid inter-CTA races.
extern "C" __global__ __launch_bounds__(256) void q38_gdn_conv_silu_wide(const float *input,
                                                                         const float4 *weights,
                                                                         const float *history,
                                                                         float *output, float *next,
                                                                         int rows) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int first = blockIdx.y * 8;
    pdl_wait();
    const float4 w = weights[c];
    float a = first < 3 ? history[c * 3] : input[(first - 3) * 16480 + c];
    float b = first < 3 ? history[c * 3 + 1] : input[(first - 2) * 16480 + c];
    float d = first < 3 ? history[c * 3 + 2] : input[(first - 1) * 16480 + c];
    for (int row = first; row < first + 8 && row < rows; ++row) {
        float x = input[row * 16480 + c];
        output[row * 10240 + c] = ptx_silu(w.x * a + w.y * b + w.z * d + w.w * x);
        if (row >= rows - 3)
            next[3 * c + row - (rows - 3)] = x;
        a = b;
        b = d;
        d = x;
    }
    pdl_trigger();
}

namespace q38_prefill {
__device__ __forceinline__ unsigned half_pair(float lo, float hi) {
    unsigned result;
    asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(result) : "f"(lo), "f"(hi));
    return result;
}

__device__ __forceinline__ void copy16(void *dst, const void *src, bool valid) {
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared), "l"(src),
                 "r"(valid ? 16 : 0)
                 : "memory");
}

// Three independently committed K groups, each covering 32 input channels.
// A CTA accumulates 32 token rows by 64 output features in four warps.
template <int Bits> struct DenseTile {
    float input[32][32];
    unsigned weight[64][Bits];
};

template <int Bits>
__device__ __forceinline__ void fetch(DenseTile<Bits> &dst, const float *x, const unsigned *w,
                                      int group, int groups, int tokens, int rows) {
    int tid = threadIdx.x;
#pragma unroll
    for (int v = tid; v < 256; v += 128) {
        int row = blockIdx.y * 32 + v / 8;
        bool valid = row < tokens && group < groups;
        int start = valid ? (row * groups + group) * 32 + (v % 8) * 4 : 0;
        copy16(&dst.input[v / 8][(v % 8) * 4], x + start, valid);
    }
    constexpr int vectors = Bits / leansonic::verified::kQ38PrefillBitsPerVec1597;
    for (int i = tid; i < 64 * vectors; i += 128) {
        int row = blockIdx.x * 64 + i / vectors;
        bool valid = row < rows && group < groups;
        int start = valid ? ((row * groups + group) * vectors + i % vectors) * 4 : 0;
        copy16(&dst.weight[i / vectors][(i % vectors) * 4], w + start, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                    unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int Bits, bool Gr = false>
__device__ __forceinline__ void dense(const unsigned *w, const unsigned *scales,
                                      const unsigned *biases, const float *x, float *y, int rows,
                                      int cols, int tokens, const float *rs = nullptr,
                                      const float *gamma = nullptr, bool activation = false) {
    __shared__ DenseTile<Bits> ring[3];
    __shared__ unsigned a16[32][17];
    __shared__ unsigned b16[64][17];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int groups = cols / 32;
    float acc[4][4] = {};
    pdl_wait();
    fetch(ring[0], x, w, 0, groups, tokens, rows);
    fetch(ring[1], x, w, 1, groups, tokens, rows);
    for (int g = 0; g < groups; ++g) {
        fetch(ring[(g + 2) % 3], x, w, g + 2, groups, tokens, rows);
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        const auto &tile = ring[g % 3];
#pragma unroll
        for (int i = tid; i < 512; i += 128) {
            const float *pair = &tile.input[i / 16][(i % 16) * 2];
            float lo = pair[0], hi = pair[1];
            if constexpr (Gr) {
                int token = blockIdx.y * 32 + i / 16, col = g * 32 + (i % 16) * 2;
                float inv = token < tokens ? rs[token * 4 + col / kD] : 0.f;
                lo = lo * inv * gamma[col];
                hi = hi * inv * gamma[col + 1];
            }
            a16[i / 16][i % 16] = half_pair(lo, hi);
        }
#pragma unroll
        for (int i = tid; i < 1024; i += 128) {
            int r = i / 16, pair = i % 16;
            int row = blockIdx.x * 64 + r;
            float scale =
                Bits != 16 && row < rows ? load_bf16_from_u32_array(scales, row * groups + g) : 0.f;
            float lo, hi;
            if constexpr (Bits == 16) {
                unsigned bits = tile.weight[r][pair];
                lo = __uint_as_float(bits << 16);
                hi = __uint_as_float(bits & 0xffff0000u);
            } else if constexpr (Bits == 8) {
                unsigned bits = tile.weight[r][pair / 2] >> ((pair % 2) * 16);
                unsigned bf =
                    q38_scaled_q8_pair<0x4140>(bits, (__float_as_uint(scale) >> 16) * 0x10001u);
                lo = __uint_as_float(bf << 16);
                hi = __uint_as_float(bf & 0xffff0000u);
            } else {
                unsigned bits = tile.weight[r][pair / 4] >> ((pair % 4) * 8);
                float bias = row < rows ? load_bf16_from_u32_array(biases, row * groups + g) : 0.f;
                lo = fmaf(float(bits & 15), scale, bias);
                hi = fmaf(float((bits >> 4) & 15), scale, bias);
            }
            b16[r][pair] = half_pair(lo, hi);
        }
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int ar = (warp / 2) * 16 + lane / 4, k = 8 * half + lane % 4;
            unsigned a[4] = {a16[ar][k], a16[ar + 8][k], a16[ar][k + 4], a16[ar + 8][k + 4]};
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                int br = (warp % 2) * 32 + n * 8 + lane / 4;
                mma(acc[n], a, b16[br][k], b16[br][k + 4]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            int row = blockIdx.y * 32 + (warp / 2) * 16 + lane / 4 + (v / 2) * 8;
            int col = blockIdx.x * 64 + (warp % 2) * 32 + n * 8 + (lane % 4) * 2 + v % 2;
            if (row < tokens && col < rows)
                y[row * rows + col] = Gr && activation ? ptx_silu(acc[n][v] * 0.25f) : acc[n][v];
        }
    }
    pdl_trigger();
}
} // namespace q38_prefill

extern "C" __global__
__launch_bounds__(128) void q38_prefill_dense_tc_q4(const unsigned *w, const unsigned *sc,
                                                    const unsigned *bi, const float *x, float *y,
                                                    int rows, int cols, int tokens) {
    q38_prefill::dense<4>(w, sc, bi, x, y, rows, cols, tokens);
}

extern "C" __global__ __launch_bounds__(128) void q38_prefill_dense_tc_q8(const unsigned *w,
                                                                          const unsigned *sc,
                                                                          const float *x, float *y,
                                                                          int rows, int cols,
                                                                          int tokens) {
    q38_prefill::dense<8>(w, sc, nullptr, x, y, rows, cols, tokens);
}

extern "C" __global__ __launch_bounds__(128) void q38_prefill_router_tc(const unsigned *w,
                                                                        const float *x, float *y,
                                                                        int tokens) {
    q38_prefill::dense<16>(w, nullptr, nullptr, x, y, 512, kD, tokens);
}

// The MoE up and down GEMMs consume the same row many times. Pack it once
// into the inactive HC-normalization buffer before dispatching the experts.
extern "C" __global__ __launch_bounds__(256) void q38_prefill_pack_fp16(const float4 *input,
                                                                        uint2 *packed, int vectors,
                                                                        const float *rs,
                                                                        const float4 *gamma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    pdl_wait();
    if (i < vectors) {
        float4 v = input[i];
        if (rs) {
            float inv = rs[i / (kD / 4)];
            float4 g = gamma[i % (kHcD / 4)];
            v = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
        }
        packed[i] = make_uint2(q38_prefill::half_pair(v.x, v.y), q38_prefill::half_pair(v.z, v.w));
    }
    pdl_trigger();
}

namespace q38_prefill {
// Per-expert view. The existing resolver also accepts a table of device or
// mapped host addresses. Shared experts have ordinary affine Q4 or symmetric Q8.
struct Expert {
    const unsigned *codes;
    const unsigned *lo;
    const unsigned *hi;
    size_t row;
    unsigned bases;
    bool z24;
};
__device__ __forceinline__ Expert routed(const uint4 *w, const unsigned *lo, const unsigned *hi,
                                         int ex, int rows, int row, unsigned bases) {
    auto p = resolve_z24_expert_proj(w, lo, hi, ex, rows, row);
    return {reinterpret_cast<const unsigned *>(p.w), p.sb_lo, p.sb_hi, p.row_offset, bases, true};
}
__device__ __forceinline__ Expert shared(const uint4 *w, const unsigned *sc, const unsigned *bi,
                                         int row) {
    return {reinterpret_cast<const unsigned *>(w), sc, bi, static_cast<size_t>(row), 0, false};
}
__device__ __forceinline__ unsigned expert_pair(const Expert &p, size_t group, int pair, float sc,
                                                float bi) {
    if (!p.z24 && !p.hi) {
        unsigned bits = p.codes[group * 8 + pair / 2] >> ((pair % 2) * 16);
        unsigned bf = q38_scaled_q8_pair<0x4140>(bits, (__float_as_uint(sc) >> 16) * 0x10001u);
        return half_pair(__uint_as_float(bf << 16), __uint_as_float(bf & 0xffff0000u));
    }
    unsigned bits = p.codes[group * 4 + pair / 4] >> ((pair % 4) * 8);
    return half_pair(fmaf(float(bits & 15), sc, bi), fmaf(float((bits >> 4) & 15), sc, bi));
}
__device__ __forceinline__ void expert_fragment(const Expert &p, int groups, int g,
                                                unsigned (&b)[4]) {
    size_t idx = p.row * groups + g;
    float scale, bias = 0;
    if (p.z24)
        load_z24_sb_pair(p.lo, p.hi, idx, p.bases & 255, (p.bases >> 8) & 255, &scale, &bias);
    else {
        scale = load_bf16_from_u32_array(p.lo, idx);
        if (p.hi)
            bias = load_bf16_from_u32_array(p.hi, idx);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        b[j] = expert_pair(p, idx, (threadIdx.x % 4) + 4 * j, scale, bias);
}
__device__ __forceinline__ int pair_at(int i, int end, bool is_shared, const int *pairs) {
    return i >= end ? -1 : (is_shared ? ((i << 8) | 10) : pairs[i]);
}
template <bool Down>
__device__ __forceinline__ void grouped(const uint4 *w, const unsigned *lo, const unsigned *hi,
                                        const uint4 *uw, const unsigned *ulo, const unsigned *uhi,
                                        unsigned bases, const uint4 *sw, const unsigned *sc,
                                        const unsigned *bi, const unsigned *x, const int *offsets,
                                        const int *pairs, float *route, int rows, float *y) {
    const int lane = threadIdx.x % 32;
    const int row0 = blockIdx.x * 32 + (threadIdx.x / 32) * 8;
    const int weight_row = row0 + lane / 4;
    const int ex = blockIdx.y;
    const bool sh = ex >= kExp;
    constexpr int groups = Down
        ? (leansonic::verified::kQ38MoeFf1481 / leansonic::verified::kQ38PrefillGroupElems1597)
        : (leansonic::verified::kQ38Hidden1481 / leansonic::verified::kQ38PrefillGroupElems1597);
    constexpr int outputs = Down
        ? leansonic::verified::kQ38Hidden1481
        : leansonic::verified::kQ38MoeFf1481;
    pdl_wait();
    int start = sh ? (ex - kExp) * 16 : offsets[ex];
    int end = sh ? min(start + 16, rows) : offsets[ex + 1];
    if (start >= end) {
        pdl_trigger();
        return;
    }
    auto gate =
        sh ? shared(sw, sc, bi, weight_row) : routed(w, lo, hi, ex, outputs, weight_row, bases);
    Expert up = gate;
    if constexpr (!Down)
        up = sh ? shared(sw, sc, bi, weight_row + kMoeFf)
                : routed(uw, ulo, uhi, ex, kMoeFf, weight_row, bases >> 16);
    // The shared gating scalar is an additional row of the gate/up matrix.
    auto scalar = shared(sw, sc, bi, 2 * kMoeFf);
    for (int t = start; t < end; t += 16) {
        int ids[2] = {pair_at(t + lane / 4, end, sh, pairs),
                      pair_at(t + lane / 4 + 8, end, sh, pairs)};
        const unsigned *in[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int id = max(0, ids[h]), token = id >> 8, slot = token * 11 + (id & 255);
            in[h] = x + (Down ? slot : token) * groups * 16;
        }
        float ga[4] = {}, ua[4] = {}, sa[4] = {};

        if (!sh) {
            // Each four-lane group reads four adjacent K groups (64 contiguous
            // bytes). Broadcast scales, biases and packed Q4 row fragments
            // inside the group. Both MMA inputs retain their original order.
            for (int base = 0; base < groups; base += 4) {
                int local = base + lane % 4;
                uint4 gc = reinterpret_cast<const uint4 *>(gate.codes)[gate.row * groups + local];
                float gs, gb, us = 0, ub = 0;
                load_z24_sb_pair(gate.lo, gate.hi, gate.row * groups + local, gate.bases & 255,
                                 (gate.bases >> 8) & 255, &gs, &gb);
                uint4 uc = {};
                if constexpr (!Down) {
                    uc = reinterpret_cast<const uint4 *>(up.codes)[up.row * groups + local];
                    load_z24_sb_pair(up.lo, up.hi, up.row * groups + local, up.bases & 255,
                                     (up.bases >> 8) & 255, &us, &ub);
                }
                const unsigned gate_words[4] = {gc.x, gc.y, gc.z, gc.w};
                const unsigned up_words[4] = {uc.x, uc.y, uc.z, uc.w};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    float gsc = __shfl_sync(0xffffffff, gs, l, 4),
                          gbi = __shfl_sync(0xffffffff, gb, l, 4);
                    float usc = __shfl_sync(0xffffffff, us, l, 4),
                          ubi = __shfl_sync(0xffffffff, ub, l, 4);
                    unsigned bg[4], bu[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unsigned gw =
                            __shfl_sync(0xffffffff, gate_words[j], l, 4) >> ((lane % 4) * 8);
                        bg[j] = half_pair(fmaf(float(gw & 15), gsc, gbi),
                                          fmaf(float((gw >> 4) & 15), gsc, gbi));
                        if constexpr (!Down) {
                            unsigned uw =
                                __shfl_sync(0xffffffff, up_words[j], l, 4) >> ((lane % 4) * 8);
                            bu[j] = half_pair(fmaf(float(uw & 15), usc, ubi),
                                              fmaf(float((uw >> 4) & 15), usc, ubi));
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        unsigned a[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a[j] = in[j % 2][(base + l) * 16 + h * 8 + (j / 2) * 4 + lane % 4];
                        }
                        mma(ga, a, bg[h * 2], bg[h * 2 + 1]);
                        if constexpr (!Down)
                            mma(ua, a, bu[h * 2], bu[h * 2 + 1]);
                    }
                }
            }
        } else
            for (int g = 0; g < groups; ++g) {
                unsigned bg[4], bu[4], bs[4];
                expert_fragment(gate, groups, g, bg);
                if constexpr (!Down) {
                    expert_fragment(up, groups, g, bu);
                    if (sh && row0 == 0)
                        expert_fragment(scalar, groups, g, bs);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned a[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[j] = in[j % 2][g * 16 + h * 8 + (j / 2) * 4 + lane % 4];
                    }
                    mma(ga, a, bg[h * 2], bg[h * 2 + 1]);
                    if constexpr (!Down) {
                        mma(ua, a, bu[h * 2], bu[h * 2 + 1]);
                        if (sh && row0 == 0)
                            mma(sa, a, bs[h * 2], bs[h * 2 + 1]);
                    }
                }
            }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = ids[j / 2];
            if (id < 0)
                continue;
            int slot = (id >> 8) * 11 + (id & 255);
            int feature = row0 + (lane % 4) * 2 + j % 2;
            if constexpr (Down)
                y[slot * kD + feature] = ga[j] * route[slot];
            else {
                y[slot * kMoeFf + feature] = ptx_silu(ga[j]) * ua[j];
                if (sh && feature == 0)
                    route[slot] = ptx_sigmoid(sa[j]);
            }
        }
    }
    pdl_trigger();
}
} // namespace q38_prefill

extern "C" __global__ __launch_bounds__(128) void q38_moe_prefill_tc_z24_up(
    const uint4 *gate, const unsigned *glo, const unsigned *ghi, const uint4 *up,
    const unsigned *ulo, const unsigned *uhi, unsigned bases, const uint4 *shared,
    const unsigned *sc, const unsigned *bi, const unsigned *x, const int *offsets, const int *pairs,
    int rows, float *route, float *y) {
    q38_prefill::grouped<false>(gate, glo, ghi, up, ulo, uhi, bases, shared, sc, bi, x, offsets,
                                pairs, route, rows, y);
}

extern "C" __global__ __launch_bounds__(128) void q38_moe_prefill_tc_z24_down(
    const uint4 *w, const unsigned *lo, const unsigned *hi, unsigned bases, const uint4 *shared,
    const unsigned *sc, const unsigned *bi, const unsigned *x, const int *offsets, const int *pairs,
    float *route, int rows, float *y) {
    q38_prefill::grouped<true>(w, lo, hi, nullptr, nullptr, nullptr, bases, shared, sc, bi, x,
                               offsets, pairs, route, rows, y);
}

// Track 1 (#314): LPT Work-Item Planner (`q38_moe_build_items_wide`).
// Splits routed experts + Shared Expert (`ex = 512`) into `R_tc`-row work items
// (`R_tc = 32` when `rows * 10 >= 512 * 32`, else `16`), scheduling multi-tile hot items first
// and writing exact `*out_item_count` so `blockIdx.y >= *item_count` exits immediately.
extern "C" __global__ __launch_bounds__(512) void q38_moe_build_items_wide(
    const int32_t *offsets,
    int32_t rows,
    int32_t max_items,
    int4 *out_items,
    int32_t *out_item_count) {
    __shared__ int32_t smem_hot_w[16];
    __shared__ int32_t smem_cold_w[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const bool r32 = (rows * 10 >= 512 * 32);
    const int r_tc = r32 ? 32 : 16;
    const int sh_items = r32 ? ((rows + 31) >> 5) : ((rows + 15) >> 4);

    pdl_wait();
    for (int k = tid; k < sh_items; k += 512) {
        const int s0 = k * r_tc;
        const int c = ((rows - s0) < r_tc) ? (rows - s0) : r_tc;
        if (k < max_items) {
            out_items[k] = make_int4(kExp, s0, c, 0);
        }
    }

    const int start = offsets[tid];
    const int end = offsets[tid + 1];
    const int cnt = end - start;
    const int n_items = r32 ? ((cnt + 31) >> 5) : ((cnt + 15) >> 4);
    const int hot_cnt = (n_items > 1) ? n_items : 0;
    const int cold_cnt = (n_items == 1) ? 1 : 0;

    int hot_pref = hot_cnt;
    int cold_pref = cold_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int nh = __shfl_up_sync(0xFFFFFFFFu, hot_pref, off);
        int nc = __shfl_up_sync(0xFFFFFFFFu, cold_pref, off);
        if (lane >= off) {
            hot_pref += nh;
            cold_pref += nc;
        }
    }
    if (lane == 31) {
        smem_hot_w[warp_id] = hot_pref;
        smem_cold_w[warp_id] = cold_pref;
    }
    __syncthreads();

    if (warp_id == 0) {
        int wh = (lane < 16) ? smem_hot_w[lane] : 0;
        int wc = (lane < 16) ? smem_cold_w[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int nh = __shfl_up_sync(0xFFFFFFFFu, wh, off);
            int nc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            if (lane >= off) {
                wh += nh;
                wc += nc;
            }
        }
        if (lane < 16) {
            smem_hot_w[lane] = wh;
            smem_cold_w[lane] = wc;
        }
    }
    __syncthreads();

    const int hot_excl = ((warp_id > 0) ? smem_hot_w[warp_id - 1] : 0) + hot_pref - hot_cnt;
    const int cold_excl = ((warp_id > 0) ? smem_cold_w[warp_id - 1] : 0) + cold_pref - cold_cnt;
    const int total_hot = smem_hot_w[15];
    const int total_cold = smem_cold_w[15];
    const int total_all = sh_items + total_hot + total_cold;

    if (hot_cnt > 0) {
        for (int k = 0; k < hot_cnt; ++k) {
            const int s0 = start + k * r_tc;
            const int c = ((end - s0) < r_tc) ? (end - s0) : r_tc;
            const int dst = sh_items + hot_excl + k;
            if (dst < max_items) {
                out_items[dst] = make_int4(tid, s0, c, 0);
            }
        }
    } else if (cold_cnt == 1) {
        const int dst = sh_items + total_hot + cold_excl;
        if (dst < max_items) {
            out_items[dst] = make_int4(tid, start, cnt, 0);
        }
    }

    if (tid == 0) {
        *out_item_count = (total_all < max_items) ? total_all : max_items;
    }
    pdl_trigger();
}

namespace q38_prefill {
// Track 1 (#314): 32-Row Weight-Sharing Tensor Core MoE (`threads = 128`, `0 B` SMEM, `4 CTAs/SM`).
// When `count > 16`, shares decoded Z24 weight registers `bg[4]` / `bu[4]` across two `m16n8k16` tiles!
template <bool Down>
__device__ __forceinline__ void grouped_items(
    const uint4 *w, const unsigned *lo, const unsigned *hi,
    const uint4 *uw, const unsigned *ulo, const unsigned *uhi,
    unsigned bases, const uint4 *sw, const unsigned *sc,
    const unsigned *bi, const unsigned *x, const int4 *items,
    const int32_t *item_count, const int *pairs, float *route, float *y) {
    pdl_wait();
    if (static_cast<int>(blockIdx.y) >= *item_count) {
        pdl_trigger();
        return;
    }
    const int4 item = items[blockIdx.y];
    const int ex = item.x;
    const int start = item.y;
    const int count = item.z;
    const int end = start + count;
    if (ex < 0 || count <= 0) {
        pdl_trigger();
        return;
    }

    const int lane = threadIdx.x % 32;
    const int row0 = blockIdx.x * 32 + (threadIdx.x / 32) * 8;
    const int weight_row = row0 + lane / 4;
    const bool sh = (ex >= kExp);
    const bool two_tiles = (count > 16);
    constexpr int groups = Down
        ? (leansonic::verified::kQ38MoeFf1481 / leansonic::verified::kQ38PrefillGroupElems1597)
        : (leansonic::verified::kQ38Hidden1481 / leansonic::verified::kQ38PrefillGroupElems1597);
    constexpr int outputs = Down
        ? leansonic::verified::kQ38Hidden1481
        : leansonic::verified::kQ38MoeFf1481;

    auto gate =
        sh ? shared(sw, sc, bi, weight_row) : routed(w, lo, hi, ex, outputs, weight_row, bases);
    Expert up = gate;
    if constexpr (!Down) {
        up = sh ? shared(sw, sc, bi, weight_row + kMoeFf)
                : routed(uw, ulo, uhi, ex, kMoeFf, weight_row, bases >> 16);
    }
    auto scalar = shared(sw, sc, bi, 2 * kMoeFf);

    int ids0[2] = {pair_at(start + lane / 4, end, sh, pairs),
                   pair_at(start + lane / 4 + 8, end, sh, pairs)};
    int ids1[2] = {two_tiles ? pair_at(start + 16 + lane / 4, end, sh, pairs) : -1,
                   two_tiles ? pair_at(start + 24 + lane / 4, end, sh, pairs) : -1};
    const unsigned *in0[2], *in1[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int id0 = max(0, ids0[h]);
        int tok0 = id0 >> 8, slot0 = tok0 * 11 + (id0 & 255);
        in0[h] = x + static_cast<size_t>(Down ? slot0 : tok0) * (groups * 16u);

        int id1 = max(0, ids1[h]);
        int tok1 = id1 >> 8, slot1 = tok1 * 11 + (id1 & 255);
        in1[h] = x + static_cast<size_t>(Down ? slot1 : tok1) * (groups * 16u);
    }

    float ga0[4] = {}, ua0[4] = {}, sa0[4] = {};
    float ga1[4] = {}, ua1[4] = {}, sa1[4] = {};

    if (!sh) {
        for (int base = 0; base < groups; base += 4) {
            int local = base + lane % 4;
            uint4 gc = reinterpret_cast<const uint4 *>(gate.codes)[gate.row * groups + local];
            float gs, gb, us = 0, ub = 0;
            load_z24_sb_pair(gate.lo, gate.hi, gate.row * groups + local, gate.bases & 255,
                             (gate.bases >> 8) & 255, &gs, &gb);
            uint4 uc = {};
            if constexpr (!Down) {
                uc = reinterpret_cast<const uint4 *>(up.codes)[up.row * groups + local];
                load_z24_sb_pair(up.lo, up.hi, up.row * groups + local, up.bases & 255,
                                 (up.bases >> 8) & 255, &us, &ub);
            }
            const unsigned gate_words[4] = {gc.x, gc.y, gc.z, gc.w};
            const unsigned up_words[4] = {uc.x, uc.y, uc.z, uc.w};
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                float gsc = __shfl_sync(0xffffffff, gs, l, 4),
                      gbi = __shfl_sync(0xffffffff, gb, l, 4);
                float usc = __shfl_sync(0xffffffff, us, l, 4),
                      ubi = __shfl_sync(0xffffffff, ub, l, 4);
                unsigned bg[4], bu[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned gw =
                        __shfl_sync(0xffffffff, gate_words[j], l, 4) >> ((lane % 4) * 8);
                    bg[j] = half_pair(fmaf(float(gw & 15), gsc, gbi),
                                      fmaf(float((gw >> 4) & 15), gsc, gbi));
                    if constexpr (!Down) {
                        unsigned uw_w =
                            __shfl_sync(0xffffffff, up_words[j], l, 4) >> ((lane % 4) * 8);
                        bu[j] = half_pair(fmaf(float(uw_w & 15), usc, ubi),
                                          fmaf(float((uw_w >> 4) & 15), usc, ubi));
                    }
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned a0[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a0[j] = in0[j % 2][(base + l) * 16 + h * 8 + (j / 2) * 4 + lane % 4];
                    }
                    mma(ga0, a0, bg[h * 2], bg[h * 2 + 1]);
                    if constexpr (!Down)
                        mma(ua0, a0, bu[h * 2], bu[h * 2 + 1]);

                    if (two_tiles) {
                        unsigned a1[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a1[j] = in1[j % 2][(base + l) * 16 + h * 8 + (j / 2) * 4 + lane % 4];
                        }
                        mma(ga1, a1, bg[h * 2], bg[h * 2 + 1]);
                        if constexpr (!Down)
                            mma(ua1, a1, bu[h * 2], bu[h * 2 + 1]);
                    }
                }
            }
        }
    } else {
        for (int g = 0; g < groups; ++g) {
            unsigned bg[4], bu[4], bs[4];
            expert_fragment(gate, groups, g, bg);
            if constexpr (!Down) {
                expert_fragment(up, groups, g, bu);
                if (row0 == 0)
                    expert_fragment(scalar, groups, g, bs);
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned a0[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a0[j] = in0[j % 2][g * 16 + h * 8 + (j / 2) * 4 + lane % 4];
                }
                mma(ga0, a0, bg[h * 2], bg[h * 2 + 1]);
                if constexpr (!Down) {
                    mma(ua0, a0, bu[h * 2], bu[h * 2 + 1]);
                    if (row0 == 0)
                        mma(sa0, a0, bs[h * 2], bs[h * 2 + 1]);
                }

                if (two_tiles) {
                    unsigned a1[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a1[j] = in1[j % 2][g * 16 + h * 8 + (j / 2) * 4 + lane % 4];
                    }
                    mma(ga1, a1, bg[h * 2], bg[h * 2 + 1]);
                    if constexpr (!Down) {
                        mma(ua1, a1, bu[h * 2], bu[h * 2 + 1]);
                        if (row0 == 0)
                            mma(sa1, a1, bs[h * 2], bs[h * 2 + 1]);
                    }
                }
            }
        }
    }

    auto write_tile = [&](const int (&ids_t)[2], const float (&ga_t)[4], const float (&ua_t)[4],
                          const float (&sa_t)[4]) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = ids_t[j / 2];
            if (id < 0)
                continue;
            size_t slot = static_cast<size_t>(id >> 8) * 11u + static_cast<size_t>(id & 255);
            int feature = row0 + (lane % 4) * 2 + j % 2;
            if constexpr (Down) {
                y[slot * kD + feature] = ga_t[j] * route[slot];
            } else {
                y[slot * kMoeFf + feature] = ptx_silu(ga_t[j]) * ua_t[j];
                if (sh && feature == 0)
                    route[slot] = ptx_sigmoid(sa_t[j]);
            }
        }
    };
    write_tile(ids0, ga0, ua0, sa0);
    if (two_tiles) {
        write_tile(ids1, ga1, ua1, sa1);
    }
    pdl_trigger();
}
} // namespace q38_prefill

extern "C" __global__ __launch_bounds__(128, 5) void q38_moe_prefill_tc_z24_up_items(
    const uint4 *gate, const unsigned *glo, const unsigned *ghi, const uint4 *up,
    const unsigned *ulo, const unsigned *uhi, unsigned bases, const uint4 *shared,
    const unsigned *sc, const unsigned *bi, const unsigned *x, const int4 *items,
    const int32_t *item_count, const int *pairs, float *route, float *y) {
    q38_prefill::grouped_items<false>(gate, glo, ghi, up, ulo, uhi, bases, shared, sc, bi, x,
                                      items, item_count, pairs, route, y);
}

extern "C" __global__ __launch_bounds__(128, 5) void q38_moe_prefill_tc_z24_down_items(
    const uint4 *w, const unsigned *lo, const unsigned *hi, unsigned bases, const uint4 *shared,
    const unsigned *sc, const unsigned *bi, const unsigned *x, const int4 *items,
    const int32_t *item_count, const int *pairs, float *route, float *y) {
    q38_prefill::grouped_items<true>(w, lo, hi, nullptr, nullptr, nullptr, bases, shared, sc, bi, x,
                                     items, item_count, pairs, route, y);
}

namespace q38_prefill {
template <bool Write>
__device__ __forceinline__ void gr_rs(float *hc, const float *branch, const float *inj, float *rs) {
    const int tid = threadIdx.x, stream = blockIdx.x, t = blockIdx.y;
    __shared__ float warp_sum_sq[8];
    float4 *dst = reinterpret_cast<float4 *>(hc) + (t * 4 + stream) * 640;
    pdl_wait();
    float factor = 0.f;
    if constexpr (Write)
        factor = 2.f * ptx_sigmoid(inj[t * 4 + stream] * 0.25f);
    float sq = 0.f;
#pragma unroll
    for (int v = tid; v < 640; v += 256) {
        float4 x = dst[v];
        if constexpr (Write) {
            float4 b = reinterpret_cast<const float4 *>(branch)[t * 640 + v];
            x = make_float4(x.x + b.x * factor, x.y + b.y * factor, x.z + b.z * factor,
                            x.w + b.w * factor);
            dst[v] = x;
        }
        sq += (x.x * x.x + x.y * x.y);
        sq += (x.z * x.z + x.w * x.w);
    }
    sq = warp_sum(sq);
    if (tid % 32 == 0)
        warp_sum_sq[tid / 32] = sq;
    __syncthreads();
    if (tid < 32) {
        float total = warp_sum(tid < 8 ? warp_sum_sq[tid] : 0.f);
        if (tid == 0)
            rs[t * 4 + stream] = ptx_rsqrt(total * (1.f / 2560.f) + 1.e-6f);
    }
    pdl_trigger();
}
} // namespace q38_prefill

extern "C" __global__ __launch_bounds__(256) void q38_gr_norm_rs_batch(float *hc, float *rs) {
    q38_prefill::gr_rs<false>(hc, nullptr, nullptr, rs);
}
extern "C" __global__ __launch_bounds__(256) void q38_gr_write_norm_rs_batch(float *hc,
                                                                             const float *branch,
                                                                             const float *inj,
                                                                             float *rs) {
    q38_prefill::gr_rs<true>(hc, branch, inj, rs);
}
extern "C" __global__
__launch_bounds__(128) void q38_gr_down_inj_tc(const unsigned *w, const unsigned *sc,
                                               const unsigned *bi, const float *hc, const float *rs,
                                               const float *gamma, float *y, int rows, int tokens) {
    if (bi)
        q38_prefill::dense<4, true>(w, sc, bi, hc, y, rows, kHcD, tokens, rs, gamma, rows == 320);
    else
        q38_prefill::dense<8, true>(w, sc, nullptr, hc, y, rows, kHcD, tokens, rs, gamma,
                                    rows == 320);
}

// One warp per residual stream. The CTA reduces the four projections directly
// to a 16-token by eight-feature tile, reconstructing only the needed normed rows.
extern "C" __global__
__launch_bounds__(128) void q38_gr_up_mix_tc(const uint4 *w, const unsigned *sc, const unsigned *bi,
                                             const float *low, const float *hc, const float *rs,
                                             const float *gamma, float *mixed, int tokens) {
    const int lane = threadIdx.x % 32, stream = threadIdx.x / 32, t0 = blockIdx.y * 16,
              col0 = blockIdx.x * 8;
    __shared__ float out[4][16][8];
    auto weight = q38_prefill::shared(w, sc, bi, stream * kD + col0 + lane / 4);
    float acc[4] = {};
    pdl_wait();
    for (int g = 0; g < 10; ++g) {
        unsigned b[4];
        q38_prefill::expert_fragment(weight, 10, g, b);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int t = t0 + lane / 4 + (j % 2) * 8;
                float2 z = t < tokens ? reinterpret_cast<const float2 *>(
                                            low)[t * 160 + g * 16 + h * 8 + (j / 2) * 4 + lane % 4]
                                      : make_float2(0, 0);
                a[j] = q38_prefill::half_pair(z.x, z.y);
            }
            q38_prefill::mma(acc, a, b[h * 2], b[h * 2 + 1]);
        }
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        int r = lane / 4 + (v / 2) * 8, c = (lane % 4) * 2 + v % 2;
        int t = t0 + r, col = stream * kD + col0 + c;
        if (t < tokens)
            out[stream][r][c] =
                ptx_sigmoid(acc[v]) * ((hc[t * kHcD + col] * rs[t * 4 + stream]) * gamma[col]);
    }
    __syncthreads();
    int r = threadIdx.x / 8, c = threadIdx.x % 8;
    if (t0 + r < tokens)
        mixed[(t0 + r) * kD + col0 + c] =
            ((out[0][r][c] + out[2][r][c]) + (out[1][r][c] + out[3][r][c])) * 0.25f;
    pdl_trigger();
}

namespace q38_prefill {
struct PackedTile {
    __align__(16) unsigned short a[64][40], b[64][40];
};
__device__ __forceinline__ void stage(PackedTile &tile, const unsigned short *x,
                                      const unsigned short *w, int k, int depth, int rows,
                                      int tokens) {
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 128) {
        const int r = i >> 2, ofs = (i & 3) * 8;
        const int t = blockIdx.y * 64 + r, n = blockIdx.x * 64 + r;
        const bool ax = t < tokens && k < depth, bw = n < rows && k < depth;
        copy16(&tile.a[r][ofs], x + (ax ? t * depth + k + ofs : 0), ax);
        copy16(&tile.b[r][ofs], w + (bw ? n * depth + k + ofs : 0), bw);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
} // namespace q38_prefill
extern "C" __global__ __launch_bounds__(128) void q38_prefill_packed_gemm(
    const unsigned short *x, const unsigned short *w, float *y, int tokens, int rows, int depth,
    int stride, int silu_quarter) {
    using namespace q38_prefill;
    __shared__ PackedTile tile[3];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc[2][4][4] = {};
    pdl_wait();
    stage(tile[0], x, w, 0, depth, rows, tokens);
    stage(tile[1], x, w, 32, depth, rows, tokens);
    for (int k = 0; k < depth; k += 32) {
        int slot = (k / 32) % 3;
        stage(tile[(slot + 2) % 3], x, w, k + 64, depth, rows, tokens);
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                unsigned addr = __cvta_generic_to_shared(
                    &tile[slot].a[(warp / 2) * 32 + i * 16 + lane % 16][h * 16 + (lane / 16) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(addr) : "memory");
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned addr = __cvta_generic_to_shared(
                    &tile[slot]
                         .b[(warp % 2) * 32 + j * 8 + lane % 8][h * 16 + ((lane / 8) % 2) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                             : "=r"(b[j][0]), "=r"(b[j][1])
                             : "r"(addr) : "memory");
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma(acc[i][j], a[i], b[j][0], b[j][1]);
            }
        }
        // All warps must finish reading the current tile before any warp
        // issues the asynchronous copies that recycle it on the next iteration.
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                int t = blockIdx.y * 64 + (warp / 2) * 32 + i * 16 + lane / 4 + (v / 2) * 8;
                int n = blockIdx.x * 64 + (warp % 2) * 32 + j * 8 + (lane % 4) * 2 + v % 2;
                if (t < tokens && n < rows)
                    y[t * stride + n] =
                        silu_quarter ? ptx_silu(acc[i][j][v] * 0.25f) : acc[i][j][v];
            }
        }
    }
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256) void q38_prefill_unpack_weights(const unsigned *w,
                                                                             const unsigned *scales,
                                                                             const unsigned *biases,
                                                                             unsigned *packed,
                                                                             int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    pdl_wait();
    if (i < groups * 4) {
        int g = i / 4;
        float scale = scales ? load_bf16_from_u32_array(scales, g) : 0.f;
        uint4 out;
        unsigned words[4];
        if (!scales) {
            uint4 bf = reinterpret_cast<const uint4 *>(w)[i];
            const unsigned value[4] = {bf.x, bf.y, bf.z, bf.w};
#pragma unroll
            for (int p = 0; p < 4; ++p)
                words[p] = q38_prefill::half_pair(__uint_as_float(value[p] << 16),
                                                  __uint_as_float(value[p] & 0xffff0000u));
        } else if (biases) {
            float bias = load_bf16_from_u32_array(biases, g);
            unsigned q = w[i];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                words[p] =
                    q38_prefill::half_pair(fmaf(float((q >> (8 * p)) & 15), scale, bias),
                                           fmaf(float((q >> (8 * p + 4)) & 15), scale, bias));
            }
        } else {
            uint2 q = reinterpret_cast<const uint2 *>(w)[i];
            unsigned sc = (__float_as_uint(scale) >> 16) * 0x10001u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                unsigned z = q38_scaled_q8_pair<0x4140>((p < 2 ? q.x : q.y) >> ((p % 2) * 16), sc);
                words[p] = q38_prefill::half_pair(__uint_as_float(z << 16),
                                                  __uint_as_float(z & 0xffff0000u));
            }
        }
        out = make_uint4(words[0], words[1], words[2], words[3]);
        reinterpret_cast<uint4 *>(packed)[i] = out;
    }
    pdl_trigger();
}
