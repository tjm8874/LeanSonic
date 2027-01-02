#pragma once
// P9. Batched 256-Expert Top-8 Router (+ optional fused `x_f32 [B, 2048] -> INT8` quantizer, `-40` launches/win!).
// Grid: `(B, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_router_top8(
    const float* logits,                   // [B, 256]
    int* __restrict__ top8_ids,            // [B, 8]
    float* __restrict__ top8_weights,      // [B, 8]
    const float* x_f32_opt,                // Optional [B, 2048]
    int32_t* __restrict__ xq_out_opt,      // Optional [B, 512]
    float* __restrict__ xsc_out_opt) {     // Optional [B, 16]
    q4_pdl_wait();
    const int t = blockIdx.x;
    const int e = threadIdx.x;
    const int warp = e >> 5;
    const int lane = e & 31;
    if (x_f32_opt != nullptr && xq_out_opt != nullptr && xsc_out_opt != nullptr) {
        const float* xr = x_f32_opt + static_cast<size_t>(t) * kQ4D;
        int32_t* dq = xq_out_opt + static_cast<size_t>(t) * (kQ4D >> 2);
        float* ds = xsc_out_opt + static_cast<size_t>(t) * 16u;
        q4_quant_x128_warp_i8(xr, warp * 2 + 0, lane, dq, ds);
        q4_quant_x128_warp_i8(xr, warp * 2 + 1, lane, dq, ds);
    }
    const float v = logits[static_cast<size_t>(t) * 256 + e];

    __shared__ float s_wm[8], s_ws[8], s_p[256];

    float wm = q4_warp_max_redux(v);
    if (lane == 0) s_wm[warp] = wm;
    __syncthreads();
    float mx = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_wm[i]);

    float p = ptx_exp(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    s_p[e] = p * ptx_rcp_nr(sum);
    __syncthreads();

    if (warp != 0) return;

    // Issue #751 Track 1: 3-barrier (18 -> 3) 19-CAS 8-elem sort + `redux.sync.max.u32` Top-8 pop (`0-ULP`).
    q4_router_warp0_top8_bitonic_redux(s_p, top8_ids + t * kQ4TopK, top8_weights + t * kQ4TopK, lane);
    q4_pdl_trigger();
}

// P10. 128-bit Vectorized Batched Shared SwiGLU (`[B, 512]`, + optional fused BF16 / Block-128 Quantized output). Grid: `(1, B)`, Block: `128`.
extern "C" __global__ void q4_pf_shared_swiglu(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    int quant_fmt) {
    const int d4 = threadIdx.x; // 0..127 (`128 * 4 = 512` floats!)
    const int warp = d4 >> 5;   // 0..3 (`cb`)
    const int lane = d4 & 31;
    const int t = blockIdx.y;
    const size_t idx4 = static_cast<size_t>(t) * (kQ4MoeFf >> 2) + d4;
    const float4 gv = reinterpret_cast<const float4*>(g)[idx4];
    const float4 uv = reinterpret_cast<const float4*>(u)[idx4];
    const float4 yv = make_float4(
        silu_f32(gv.x) * uv.x,
        silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z,
        silu_f32(gv.w) * uv.w);
    if (out) reinterpret_cast<float4*>(out)[idx4] = yv;
    if (out_bf16) {
        reinterpret_cast<uint2*>(out_bf16)[idx4] =
            make_uint2(q4_pack_bf16x2(yv.x, yv.y), q4_pack_bf16x2(yv.z, yv.w));
    }
    if (out_q != nullptr && quant_fmt >= 0) {
        float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
        amax = warp_max(amax);
        if (quant_fmt == 3) {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) out_sc[static_cast<size_t>(t) * 4u + warp] = sc;
            out_q[idx4] = q4_pack_e4m3x4(yv.x * inv, yv.y * inv, yv.z * inv, yv.w * inv);
        } else {
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) out_sc[static_cast<size_t>(t) * 4u + warp] = sc;
            const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.x * inv)));
            const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.y * inv)));
            const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.z * inv)));
            const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv.w * inv)));
            out_q[idx4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
}

// P11. Initialize `pf_branch[B, 2048] = sigmoid(sh_gate[t]) * sh_out[t, d]`. Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void q4_pf_branch_init_shared(
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate,
    float* __restrict__ branch_out) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const float sg = sigmoid_f32(sh_gate[t]);
    const size_t idx = static_cast<size_t>(t) * kQ4D + d;
    branch_out[idx] = sg * sh_out[idx];
}

// P12.0. On-device 0-sync MoE Expert Histogram + Exclusive Prefix Sum + Load-Balanced Non-Empty Tile Queue!
// Emits:
//   - `exp_offsets[0..256]`: exclusive prefix sums (`exp_offsets[256] = total_pairs`)
//   - `exp_offsets[257]`: `total_tiles = sum_{e=0..255} ceil(cnt_e / 64)`
//   - `exp_offsets[258 .. 258 + total_tiles]`: `(exp << 16) | mt` for every non-empty 64-token tile!
// Grid: `(1, 1)`, Block: `256` (1 thread per expert `e in 0..255`). Eliminates hot-expert straggler tails!
extern "C" __global__ void q4_pf_moe_group_sort(
    const int* top8_ids,                   // [B * 8]
    int* __restrict__ exp_offsets,         // [258 + max_tiles]
    int* __restrict__ exp_tok_idx,         // [B * 8]
    int* __restrict__ exp_slot_idx,        // [B * 8]
    int total_pairs) {                     // B * 8
    const int tid = threadIdx.x;
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_warp_tot[8];

    s_cnt[tid] = 0;
    __syncthreads();
    q4_pdl_wait();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 1. Exclusive prefix sum over 256 counts (8 warps x 32 lanes)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int val = s_cnt[tid];
    int scan = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += up;
        }
        if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const int warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
    const int excl = warp_base + scan - val;
    exp_offsets[tid] = excl;
    s_off[tid] = excl;
    if (tid == 255) exp_offsets[256] = warp_base + scan;
    __syncthreads();

    // 2. Build contiguous non-empty 64-token `(exp, mt)` tile work-queue!
    const int nt = (val + 63) >> 6;
    int tscan = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, tscan, off);
        if (lane >= off) tscan += up;
    }
    if (lane == 31) s_warp_tot[warp] = tscan;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += up;
        }
        if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const int tw_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
    const int texcl = tw_base + tscan - nt;
    if (tid == 255) exp_offsets[257] = tw_base + tscan;
    for (int mt = 0; mt < nt; ++mt) {
        exp_offsets[258 + texcl + mt] = (tid << 16) | mt;
    }

    // 2b. Build universal `BM = 128` (`<= 2` `BM=64` tiles/job -> `0` hot-expert straggler!) queue at `exp_offsets[4096..]`
    // for all `total_pairs <= 163840` (`B <= 20480`), plus legacy `exp_offsets[1282..]` when `total_pairs <= 32768`.
    if (total_pairs <= 163840) {
        __syncthreads();
        const int nt128 = (val + 127) >> 7;
        int u128_scan = nt128;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, u128_scan, off);
            if (lane >= off) u128_scan += up;
        }
        if (lane == 31) s_warp_tot[warp] = u128_scan;
        __syncthreads();
        if (warp == 0) {
            int wt = (lane < 8) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        const int uw_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
        const int uexcl = uw_base + u128_scan - nt128;
        if (tid == 255) {
            exp_offsets[4096] = uw_base + u128_scan;
            if (total_pairs <= 32768) exp_offsets[1282] = uw_base + u128_scan;
        }
        for (int u = 0; u < nt128; ++u) {
            const int pk = (tid << 16) | (u * 2);
            exp_offsets[4097 + uexcl + u] = pk;
            if (total_pairs <= 32768) exp_offsets[1283 + uexcl + u] = pk;
        }
    }

    // 2b2. Build `u256` (`<= 2` `BM=128` tiles/job at `exp_offsets[6144..]`) and `u512` (`<= 8` `BM=64`
    // tiles/job at `exp_offsets[8192..]`) queues for `pf_scratch.exp_offsets` (`16384` ints) when `B > 256`!
    if (total_pairs > 2048 && total_pairs <= 163840) {
        __syncthreads();
        const int nt256 = (val + 255) >> 8;
        int u256_scan = nt256;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, u256_scan, off);
            if (lane >= off) u256_scan += up;
        }
        if (lane == 31) s_warp_tot[warp] = u256_scan;
        __syncthreads();
        if (warp == 0) {
            int wt = (lane < 8) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        const int u256_wbase = (warp > 0) ? s_warp_tot[warp - 1] : 0;
        const int u256_excl = u256_wbase + u256_scan - nt256;
        if (tid == 255) exp_offsets[6144] = u256_wbase + u256_scan;
        for (int u = 0; u < nt256; ++u) {
            exp_offsets[6145 + u256_excl + u] = (tid << 16) | (u * 2);
        }

        __syncthreads();
        const int nt512 = (val + 511) >> 9;
        int u512_scan = nt512;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, u512_scan, off);
            if (lane >= off) u512_scan += up;
        }
        if (lane == 31) s_warp_tot[warp] = u512_scan;
        __syncthreads();
        if (warp == 0) {
            int wt = (lane < 8) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        const int u512_wbase = (warp > 0) ? s_warp_tot[warp - 1] : 0;
        const int u512_excl = u512_wbase + u512_scan - nt512;
        if (tid == 255) exp_offsets[8192] = u512_wbase + u512_scan;
        for (int u = 0; u < nt512; ++u) {
            exp_offsets[8193 + u512_excl + u] = (tid << 16) | (u * 8);
        }
    }

    // 2c. Build `BN_tok = 8` work queue at `exp_offsets[2307..]` when `total_pairs <= 2048` (`B <= 256` Solo/Verify/MultiSeq)!
    if (total_pairs <= 2048) {
        __syncthreads();
        const int nt8 = (val + 7) >> 3;
        int u8_scan = nt8;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, u8_scan, off);
            if (lane >= off) u8_scan += up;
        }
        if (lane == 31) s_warp_tot[warp] = u8_scan;
        __syncthreads();
        if (warp == 0) {
            int wt = (lane < 8) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        const int u8_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
        const int u8_excl = u8_base + u8_scan - nt8;
        if (tid == 255) exp_offsets[2307] = u8_base + u8_scan;
        for (int u = 0; u < nt8; ++u) {
            exp_offsets[2308 + u8_excl + u] = (tid << 16) | u;
        }
    }

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) {
            const int pos = atomicAdd(&s_off[e], 1);
            exp_tok_idx[pos] = i >> 3;
            exp_slot_idx[pos] = i & 7;
        }
    }
    q4_pdl_trigger();
}

// Issue #757 Lever 10A: 64-CTA Parallel PDL MoE Group-Sort (`hist` + `scan` + `scatter`).
// Replaces 1-CTA `q4_pf_moe_group_sort` (`5.53 ms` at 16K / `22.1 ms` at 64K) with `64x` parallelism
// using `64 KiB` of unused `pf_moe_mid` as `part_cnt[64][256]` (`0` global atomics in scatter, `100% 0-ULP`!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_sort_hist(
    const int* __restrict__ top8_ids,
    int* __restrict__ part_cnt,            // [64, 256]
    int total_pairs) {
    q4_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);
    __shared__ int s_cnt[256];
    s_cnt[tid] = 0;
    __syncthreads();
    const int chunk = (total_pairs + n_ctas - 1) / n_ctas;
    const int beg = b * chunk;
    const int end = (beg + chunk < total_pairs) ? (beg + chunk) : total_pairs;
    for (int i = beg + tid; i < end; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    part_cnt[b * 256 + tid] = s_cnt[tid];
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_moe_sort_scan(
    int* __restrict__ part_cnt,            // [n_ctas, 256] in: counts, out: per-CTA exclusive offsets
    int* __restrict__ exp_offsets,         // [16384]
    int total_pairs,
    int n_ctas) {
    q4_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int s_warp_tot[8];

    int val = 0;
    for (int b = 0; b < n_ctas; ++b) {
        const int c = part_cnt[b * 256 + tid];
        part_cnt[b * 256 + tid] = val;
        val += c;
    }

    auto excl_scan_256 = [&](int x, int& total_out) __attribute__((always_inline)) -> int {
        int sc = x;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            if (lane >= off) sc += up;
        }
        if (lane == 31) s_warp_tot[warp] = sc;
        __syncthreads();
        if (warp == 0) {
            int wt = (lane < 8) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        const int wb = (warp > 0) ? s_warp_tot[warp - 1] : 0;
        total_out = wb + sc;
        return total_out - x;
    };

    int tot0 = 0;
    const int excl = excl_scan_256(val, tot0);
    exp_offsets[tid] = excl;
    if (tid == 255) exp_offsets[256] = tot0;

    __syncthreads();
    const int nt = (val + 63) >> 6;
    int tot64 = 0;
    const int texcl = excl_scan_256(nt, tot64);
    if (tid == 255) exp_offsets[257] = tot64;
    for (int mt = 0; mt < nt; ++mt) {
        exp_offsets[258 + texcl + mt] = (tid << 16) | mt;
    }

    if (total_pairs <= 163840) {
        __syncthreads();
        const int nt128 = (val + 127) >> 7;
        int tot128 = 0;
        const int uexcl = excl_scan_256(nt128, tot128);
        if (tid == 255) {
            exp_offsets[4096] = tot128;
            if (total_pairs <= 32768) exp_offsets[1282] = tot128;
        }
        for (int u = 0; u < nt128; ++u) {
            const int pk = (tid << 16) | (u * 2);
            exp_offsets[4097 + uexcl + u] = pk;
            if (total_pairs <= 32768) exp_offsets[1283 + uexcl + u] = pk;
        }
    }

    if (total_pairs > 2048 && total_pairs <= 163840) {
        __syncthreads();
        const int nt256 = (val + 255) >> 8;
        int tot256 = 0;
        const int u256_excl = excl_scan_256(nt256, tot256);
        if (tid == 255) exp_offsets[6144] = tot256;
        for (int u = 0; u < nt256; ++u) {
            exp_offsets[6145 + u256_excl + u] = (tid << 16) | (u * 2);
        }

        __syncthreads();
        const int nt512 = (val + 511) >> 9;
        int tot512 = 0;
        const int u512_excl = excl_scan_256(nt512, tot512);
        if (tid == 255) exp_offsets[8192] = tot512;
        for (int u = 0; u < nt512; ++u) {
            exp_offsets[8193 + u512_excl + u] = (tid << 16) | (u * 8);
        }
    }

    if (total_pairs <= 2048) {
        __syncthreads();
        const int nt8 = (val + 7) >> 3;
        int tot8 = 0;
        const int u8_excl = excl_scan_256(nt8, tot8);
        if (tid == 255) exp_offsets[2307] = tot8;
        for (int u = 0; u < nt8; ++u) {
            exp_offsets[2308 + u8_excl + u] = (tid << 16) | u;
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_sort_scatter(
    const int* __restrict__ top8_ids,
    const int* __restrict__ part_cnt,      // [64, 256] per-CTA exclusive offsets
    const int* __restrict__ exp_offsets,   // [256]
    int* __restrict__ exp_tok_idx,
    int* __restrict__ exp_slot_idx,
    int total_pairs) {
    q4_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);
    __shared__ int s_off[256];
    s_off[tid] = exp_offsets[tid] + part_cnt[b * 256 + tid];
    __syncthreads();
    const int chunk = (total_pairs + n_ctas - 1) / n_ctas;
    const int beg = b * chunk;
    const int end = (beg + chunk < total_pairs) ? (beg + chunk) : total_pairs;
    for (int i = beg + tid; i < end; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) {
            const int pos = atomicAdd(&s_off[e], 1);
            exp_tok_idx[pos] = i >> 3;
            exp_slot_idx[pos] = i & 7;
        }
    }
    q4_pdl_trigger();
}

// P12.0b. Per-row Block-128 FP8 E4M3 Activation Quantizer (`[M, cols] -> x_fp8 [M, cols], x_sc [M, cols/128]`).
// Grid: `(cols / 128, M)`, Block: `32` (1 warp per 128-float block).
extern "C" __global__ void q4_pf_quant_act_fp8_blk128(
    const float* __restrict__ x_f32,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_sc,
    int cols) {
    const int cb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_cb = cols >> 7;
    const float4 xv = reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(m) * cols + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_sc[static_cast<size_t>(m) * n_cb + cb] = sc;
    reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * cols + cb * 128)[lane] =
        q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
}

// P12a. Blackwell Native `mxf8f6f4` FP8 Tensor Core Grouped MoE Up+Gate+SwiGLU
// (`BM=64, BN=64, BK=64`, Contiguous-Slice Non-Empty Tile Queue -> zero empty CTAs & zero hot-expert tail!).
// Grid: `(8, tile_slots)`, Block: `256` (`15.75 KiB` SMEM -> `2+ CTAs/SM`, `64 KiB` L1 intact!).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_fp8_up_grouped(
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_sc,
    const uint8_t* __restrict__ x_fp8,     // [B, 2048] E4M3
    const float* __restrict__ x_sc,        // [B, 16] F32
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int n_blk = bn >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48 (4 M-warps = BM=64!)
    const int wn = (warp & 1) * 32;        // 0, 32 (2 N-warps = BN=64!)
    const int gid = lane >> 2;             // 0..7
    const int tid4 = lane & 3;             // 0..3

    __shared__ uint32_t sA[64][20];        // 64 rows x 64 e4m3 (16 u32 + 4 pad = 5,120 B)
    __shared__ uint32_t sBg[64][20];       // 64 rows x 64 e4m3 (5,120 B)
    __shared__ uint32_t sBu[64][20];       // 64 rows x 64 e4m3 (5,120 B)
    __shared__ float s_xsc[64];
    __shared__ int s_tok[64], s_slot[64];

    const int a_r = tid >> 2;              // 0..63
    const int a_c4 = tid & 3;              // 0..3 (16 B = 4 u32)
    const int gr = bn + a_r;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        const uint8_t* exp_fp8 = gate_up_fp8 + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
        const float* exp_sc = gate_up_sc + static_cast<size_t>(exp) * 8u * 16u;

        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float acc_u[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        const int my_tok = s_tok[a_r];
        const bool a_valid = (a_r < cnt);

        for (int cb = 0; cb < 16; ++cb) {
            if (tid < 64) {
                s_xsc[tid] = (tid < cnt) ? x_sc[static_cast<size_t>(s_tok[tid]) * 16 + cb] : 0.0f;
            }
            float bg[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            float bu[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int k0 = cb * 128 + kb * 64;
                uint4 av = {0u, 0u, 0u, 0u};
                if (a_valid) {
                    av = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(my_tok) * kQ4D + k0 + a_c4 * 16)[0];
                }
                sA[a_r][a_c4 * 4 + 0] = av.x;
                sA[a_r][a_c4 * 4 + 1] = av.y;
                sA[a_r][a_c4 * 4 + 2] = av.z;
                sA[a_r][a_c4 * 4 + 3] = av.w;

                const uint4 wvg = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
                    exp_fp8 + static_cast<size_t>(gr) * kQ4D + k0 + a_c4 * 16));
                const uint4 wvu = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
                    exp_fp8 + static_cast<size_t>(kQ4MoeFf + gr) * kQ4D + k0 + a_c4 * 16));
                sBg[a_r][a_c4 * 4 + 0] = wvg.x;
                sBg[a_r][a_c4 * 4 + 1] = wvg.y;
                sBg[a_r][a_c4 * 4 + 2] = wvg.z;
                sBg[a_r][a_c4 * 4 + 3] = wvg.w;
                sBu[a_r][a_c4 * 4 + 0] = wvu.x;
                sBu[a_r][a_c4 * 4 + 1] = wvu.y;
                sBu[a_r][a_c4 * 4 + 2] = wvu.z;
                sBu[a_r][a_c4 * 4 + 3] = wvu.w;
                __syncthreads();

                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int ko = kk * 8;
                    const uint32_t a0 = sA[wm + gid][ko + tid4];
                    const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                    const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                    const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                    const uint32_t* sa0 = &sA[wm + gid][ko];
                    const uint32_t* sa1 = &sA[wm + gid + 8][ko];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int rn = wn + in * 8;
                        q4_mma_m16n8k32_fp8(
                            bg[in][0], bg[in][1], bg[in][2], bg[in][3],
                            a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4],
                            sa0, sa1, &sBg[rn + tid4 * 2][ko], &sBg[rn + tid4 * 2 + 1][ko]);
                        q4_mma_m16n8k32_fp8(
                            bu[in][0], bu[in][1], bu[in][2], bu[in][3],
                            a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4],
                            sa0, sa1, &sBu[rn + tid4 * 2][ko], &sBu[rn + tid4 * 2 + 1][ko]);
                    }
                }
                __syncthreads();
            }

            const float sg = exp_sc[n_blk * 16 + cb];
            const float su = exp_sc[(4 + n_blk) * 16 + cb];
            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc_g[in][0] = fmaf(bg[in][0], sg * sx0, acc_g[in][0]);
                acc_g[in][1] = fmaf(bg[in][1], sg * sx0, acc_g[in][1]);
                acc_g[in][2] = fmaf(bg[in][2], sg * sx1, acc_g[in][2]);
                acc_g[in][3] = fmaf(bg[in][3], sg * sx1, acc_g[in][3]);
                acc_u[in][0] = fmaf(bu[in][0], su * sx0, acc_u[in][0]);
                acc_u[in][1] = fmaf(bu[in][1], su * sx0, acc_u[in][1]);
                acc_u[in][2] = fmaf(bu[in][2], su * sx1, acc_u[in][2]);
                acc_u[in][3] = fmaf(bu[in][3], su * sx1, acc_u[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (m0 < cnt) {
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4MoeFf;
                mid_out[o0 + c0]     = silu_f32(acc_g[in][0]) * acc_u[in][0];
                mid_out[o0 + c0 + 1] = silu_f32(acc_g[in][1]) * acc_u[in][1];
            }
            if (m1 < cnt) {
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4MoeFf;
                mid_out[o1 + c0]     = silu_f32(acc_g[in][2]) * acc_u[in][2];
                mid_out[o1 + c0 + 1] = silu_f32(acc_g[in][3]) * acc_u[in][3];
            }
        }
        __syncthreads();
    }
}

// P12b. Blackwell Native `mxf8f6f4` FP8 Tensor Core Grouped MoE Down (`BM=64, BN=64, K=512`).
// Contiguous-slice non-empty tile queue + `loaded_exp` SMEM `sB` reuse across adjacent M-tiles!
// Grid: `(32, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_moe_fp8_down_grouped(
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_sc,
    const uint8_t* __restrict__ mid_fp8,   // [B * 8, 512] E4M3
    const float* __restrict__ mid_sc,      // [B * 8, 4] F32
    const float* __restrict__ top8_w,      // [B, 8]
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ branch_out) {      // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int n_blk = bn >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;        // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sB[64][132];       // Full 64 x 512 e4m3 (128 u32 + 4 pad = 33,792 B)
    __shared__ uint32_t sA[64][36];        // 64 x 128 e4m3 (32 u32 + 4 pad = 9,216 B)
    __shared__ float s_xsc[64];
    __shared__ int s_tok[64], s_slot[64];
    __shared__ float s_w[64];

    int loaded_exp = -1;
    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;
        const float* exp_sc = down_sc + static_cast<size_t>(exp) * 16u * 4u;

        if (exp != loaded_exp) {
            const uint8_t* exp_fp8 = down_fp8 + static_cast<size_t>(exp) * kQ4D * kQ4MoeFf;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int idx = tid + s * 256;     // 0..2047
                const int wr = idx >> 5;           // 0..63
                const int c4 = idx & 31;           // 0..31 (16 B = 4 u32)
                const uint4 wv = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
                    exp_fp8 + static_cast<size_t>(bn + wr) * kQ4MoeFf + c4 * 16));
                sB[wr][c4 * 4 + 0] = wv.x;
                sB[wr][c4 * 4 + 1] = wv.y;
                sB[wr][c4 * 4 + 2] = wv.z;
                sB[wr][c4 * 4 + 3] = wv.w;
            }
            loaded_exp = exp;
        }
        if (tid < 64) {
            if (tid < cnt) {
                const int tk = exp_tok_idx[p0 + tid];
                const int sl = exp_slot_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl];
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 4; ++cb) {
            // Load 64 rows x 128 e4m3 = 512 uint4 -> 2 uint4 per thread!
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256;
                const int r = idx >> 3;    // 0..63
                const int c4 = idx & 7;    // 0..7
                uint4 av = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    const size_t pair_idx = static_cast<size_t>(s_tok[r]) * kQ4TopK + s_slot[r];
                    av = reinterpret_cast<const uint4*>(
                        mid_fp8 + pair_idx * kQ4MoeFf + cb * 128 + c4 * 16)[0];
                }
                sA[r][c4 * 4 + 0] = av.x;
                sA[r][c4 * 4 + 1] = av.y;
                sA[r][c4 * 4 + 2] = av.z;
                sA[r][c4 * 4 + 3] = av.w;
            }
            if (tid < 64) {
                const size_t pair_idx = static_cast<size_t>(s_tok[tid]) * kQ4TopK + s_slot[tid];
                s_xsc[tid] = (tid < cnt) ? mid_sc[pair_idx * 4 + cb] : 0.0f;
            }
            __syncthreads();

            float blk[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const int bo = cb * 32 + ko;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                const uint32_t* sa0 = &sA[wm + gid][ko];
                const uint32_t* sa1 = &sA[wm + gid + 8][ko];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_fp8(
                        blk[in][0], blk[in][1], blk[in][2], blk[in][3],
                        a0, a1, a2, a3, sB[rn + gid][bo + tid4], sB[rn + gid][bo + tid4 + 4],
                        sa0, sa1, &sB[rn + tid4 * 2][bo], &sB[rn + tid4 * 2 + 1][bo]);
                }
            }
            const float sc = exp_sc[n_blk * 4 + cb];
            const float sx0 = s_xsc[wm + gid] * sc;
            const float sx1 = s_xsc[wm + gid + 8] * sc;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[in][0] = fmaf(blk[in][0], sx0, acc[in][0]);
                acc[in][1] = fmaf(blk[in][1], sx0, acc[in][1]);
                acc[in][2] = fmaf(blk[in][2], sx1, acc[in][2]);
                acc[in][3] = fmaf(blk[in][3], sx1, acc[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (m0 < cnt) {
                const float w0 = s_w[m0];
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4D;
                branch_out[o0 + c0]     = w0 * acc[in][0];
                branch_out[o0 + c0 + 1] = w0 * acc[in][1];
            }
            if (m1 < cnt) {
                const float w1 = s_w[m1];
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4D;
                branch_out[o1 + c0]     = w1 * acc[in][2];
                branch_out[o1 + c0 + 1] = w1 * acc[in][3];
            }
        }
        __syncthreads();
    }
}

// P12c. 128-bit Vectorized Deterministic 0-ULP Top-8 MoE reduce + Shared Expert gate.
// Grid: `(2, B)`, Block: `256` (`512` `float4` = `2048` floats/token).
extern "C" __global__ void q4_pf_moe_reduce8_shared(
    const float* __restrict__ moe_down_out, // [B, 8, 2048]
    const float* __restrict__ sh_out,       // [B, 2048]
    const float* __restrict__ sh_gate,      // [B]
    float* __restrict__ branch_out) {       // [B, 2048]
    const int d4 = blockIdx.x * 256 + threadIdx.x; // 0..511
    const int t = blockIdx.y;
    const float4* md4 = reinterpret_cast<const float4*>(moe_down_out)
        + static_cast<size_t>(t) * kQ4TopK * (kQ4D >> 2) + d4;
    float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const float4 v = md4[static_cast<size_t>(k) * (kQ4D >> 2)];
        tot.x += v.x;
        tot.y += v.y;
        tot.z += v.z;
        tot.w += v.w;
    }
    const size_t idx4 = static_cast<size_t>(t) * (kQ4D >> 2) + d4;
    const float sg = sigmoid_f32(sh_gate[t]);
    const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx4];
    reinterpret_cast<float4*>(branch_out)[idx4] = make_float4(
        fmaf(sg, sv.x, tot.x),
        fmaf(sg, sv.y, tot.y),
        fmaf(sg, sv.z, tot.z),
        fmaf(sg, sv.w, tot.w));
}

// P13a. Batched BF16 MoE Up+Gate+SwiGLU. Grid: `(64, B * 8)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_bf16_up_swiglu(
    const uint16_t* __restrict__ gate_up_bf16,
    const float* __restrict__ x_f32,       // [B, 2048]
    const int* __restrict__ top8_ids,      // [B, 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int ts = blockIdx.y;
    const int tok = ts >> 3;
    const int exp = top8_ids[ts];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4MoeFf) return;
    const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
    const uint4* wg = reinterpret_cast<const uint4*>(gate_up_bf16 + base + static_cast<size_t>(r) * kQ4D);
    const uint4* wu = reinterpret_cast<const uint4*>(gate_up_bf16 + base + static_cast<size_t>(kQ4MoeFf + r) * kQ4D);
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * kQ4D);
    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < (kQ4D >> 3); i += 32) {
        const uint4 g = wg[i], u = wu[i];
        const float4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
        ag = fmaf(bf16_to_f32(g.x & 0xFFFFu), x0.x, ag); au = fmaf(bf16_to_f32(u.x & 0xFFFFu), x0.x, au);
        ag = fmaf(bf16_to_f32(g.x >> 16),     x0.y, ag); au = fmaf(bf16_to_f32(u.x >> 16),     x0.y, au);
        ag = fmaf(bf16_to_f32(g.y & 0xFFFFu), x0.z, ag); au = fmaf(bf16_to_f32(u.y & 0xFFFFu), x0.z, au);
        ag = fmaf(bf16_to_f32(g.y >> 16),     x0.w, ag); au = fmaf(bf16_to_f32(u.y >> 16),     x0.w, au);
        ag = fmaf(bf16_to_f32(g.z & 0xFFFFu), x1.x, ag); au = fmaf(bf16_to_f32(u.z & 0xFFFFu), x1.x, au);
        ag = fmaf(bf16_to_f32(g.z >> 16),     x1.y, ag); au = fmaf(bf16_to_f32(u.z >> 16),     x1.y, au);
        ag = fmaf(bf16_to_f32(g.w & 0xFFFFu), x1.z, ag); au = fmaf(bf16_to_f32(u.w & 0xFFFFu), x1.z, au);
        ag = fmaf(bf16_to_f32(g.w >> 16),     x1.w, ag); au = fmaf(bf16_to_f32(u.w >> 16),     x1.w, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        mid_out[static_cast<size_t>(ts) * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// P13b. Batched BF16 MoE Down+Reduce. Grid: `(256, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_bf16_down_reduce(
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ mid_in,      // [B, 8, 512]
    const int* __restrict__ top8_ids,      // [B, 8]
    const float* __restrict__ top8_w,      // [B, 8]
    const float* __restrict__ sh_out,      // [B, 2048]
    const float* __restrict__ sh_gate,     // [B]
    float* __restrict__ branch_out) {      // [B, 2048]
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4D) return;
    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[t * kQ4TopK + k];
        const uint4* w4 = reinterpret_cast<const uint4*>(
            down_bf16 + (static_cast<size_t>(exp) * kQ4D + r) * kQ4MoeFf);
        const float4* x4 = reinterpret_cast<const float4*>(
            mid_in + (static_cast<size_t>(t) * kQ4TopK + k) * kQ4MoeFf);
        float acc = 0.0f;
        for (int i = lane; i < (kQ4MoeFf >> 3); i += 32) {
            const uint4 wv = w4[i];
            const float4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
            acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), x0.x, acc);
            acc = fmaf(bf16_to_f32(wv.x >> 16),     x0.y, acc);
            acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), x0.z, acc);
            acc = fmaf(bf16_to_f32(wv.y >> 16),     x0.w, acc);
            acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), x1.x, acc);
            acc = fmaf(bf16_to_f32(wv.z >> 16),     x1.y, acc);
            acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), x1.z, acc);
            acc = fmaf(bf16_to_f32(wv.w >> 16),     x1.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) total = fmaf(top8_w[t * kQ4TopK + k], acc, total);
    }
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(t) * kQ4D + r;
        branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
    }
}

// P14a. Batched FLIST FWHT-128 INT8 Quantize for `N` vectors of `cols` floats.
// Grid: `(cols / 128, N)`, Block: `32`.
extern "C" __global__ void q4_pf_flist_quant_act_fwht128(
    const float* __restrict__ x_f32,       // [N, cols]
    int32_t* __restrict__ x_q_i32,         // [N, cols / 4]
    float* __restrict__ x_scales,          // [N, cols / 128]
    int cols) {
    q4_pdl_wait();
    const bool in_bf16 = (cols & 0x10000) != 0;
    const int c_len = cols & 0xFFFF;
    const int g = blockIdx.x;
    const int n = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_groups = c_len >> 7;
    float a0, a1, a2, a3;
    if (in_bf16) {
        const uint2 v = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(x_f32) + static_cast<size_t>(n) * c_len + g * 128)[lane];
        a0 = bf16_to_f32(v.x & 0xFFFFu);
        a1 = bf16_to_f32(v.x >> 16);
        a2 = bf16_to_f32(v.y & 0xFFFFu);
        a3 = bf16_to_f32(v.y >> 16);
    } else {
        const float4 v = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(n) * c_len + g * 128)[lane];
        a0 = v.x; a1 = v.y; a2 = v.z; a3 = v.w;
    }
    fwht128_warp4(a0, a1, a2, a3, lane);
    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_scales[static_cast<size_t>(n) * n_groups + g] = sc;
    auto q8 = [&](float v) -> uint32_t {
        int qi = __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint32_t packed = q8(a0) | (q8(a1) << 8) | (q8(a2) << 16) | (q8(a3) << 24);
    x_q_i32[static_cast<size_t>(n) * (c_len >> 2) + g * 32 + lane] = static_cast<int32_t>(packed);
    q4_pdl_trigger();
}

// P14b. Batched FLIST-v2 MoE Up+Gate+SwiGLU. Grid: `(32, B * 8)`, Block: `256` (16 rows/CTA, 16 threads/row).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_flist_up_swiglu(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,   // [B, 512]
    const float* __restrict__ x_scales,    // [B, 16]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ top8_ids,      // [B, 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int ts = blockIdx.y;
    const int tok = ts >> 3;
    const int exp = top8_ids[ts];
    const int tid = threadIdx.x;

    __shared__ uint8_t s_lut[256];
    __shared__ int32_t s_xq[512];
    __shared__ float s_xsc[16];
    if (tid < 64) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = reinterpret_cast<const uint32_t*>(lut_u8)[tid];
    }
    s_xq[tid] = x_q_i32[static_cast<size_t>(tok) * 512 + tid];
    s_xq[tid + 256] = x_q_i32[static_cast<size_t>(tok) * 512 + tid + 256];
    if (tid < 16) s_xsc[tid] = x_scales[static_cast<size_t>(tok) * 16 + tid];
    __syncthreads();

    const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
    const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
    const size_t gw = static_cast<size_t>(half_bpw) * 2u;

    const int row_in_cta = tid >> 4;
    const int g = tid & 15;
    const int r = blockIdx.x * 16 + row_in_cta;
    if (r >= kQ4MoeFf) return;

    const int rg = r;
    const int ru = kQ4MoeFf + r;
    const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(rg) * 16u + g) * gw;
    const uint32_t* cu = w13_codes + exp_word_base + (static_cast<size_t>(ru) * 16u + g) * gw;
    const int32_t dg = q4_flist_dp4a_group128(cg, s_xq + g * 32, s_lut, half_bpw);
    const int32_t du = q4_flist_dp4a_group128(cu, s_xq + g * 32, s_lut, half_bpw);
    const float qg = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g));
    const float qu = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g));
    float ag = static_cast<float>(dg) * qg * s_xsc[g];
    float au = static_cast<float>(du) * qu * s_xsc[g];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, off);
        au += __shfl_xor_sync(0xffffffffu, au, off);
    }
    if (g == 0) {
        ag *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg];
        au *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru];
        mid_out[static_cast<size_t>(ts) * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// P14c. Batched FLIST-v2 MoE Down+Reduce. Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_flist_down_reduce(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ mid_q_i32, // [B * 8, 128]
    const float* __restrict__ mid_scales,  // [B * 8, 4]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ top8_ids,      // [B, 8]
    const float* __restrict__ top8_w,      // [B, 8]
    const float* __restrict__ sh_out,      // [B, 2048]
    const float* __restrict__ sh_gate,     // [B]
    float* __restrict__ branch_out) {      // [B, 2048]
    const int t = blockIdx.y;
    const int r = blockIdx.x * 256 + threadIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint8_t s_lut[256];
    __shared__ int32_t s_mq[kQ4TopK * 128];
    __shared__ float s_msc[kQ4TopK * 4];
    if (tid < 64) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = reinterpret_cast<const uint32_t*>(lut_u8)[tid];
    }
    const size_t base_q = static_cast<size_t>(t) * kQ4TopK * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_mq[i * 256 + tid] = mid_q_i32[base_q + i * 256 + tid];
    if (tid < kQ4TopK * 4) s_msc[tid] = mid_scales[static_cast<size_t>(t) * kQ4TopK * 4 + tid];
    __syncthreads();

    if (r >= kQ4D) return;
    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[t * kQ4TopK + k];
        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t word_off = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* r_codes = w2_codes + word_off + static_cast<size_t>(r) * (4u * gw);
        const size_t g_base = (static_cast<size_t>(exp) * kQ4D + r) * 4u;
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int32_t dot = q4_flist_dp4a_group128(
                r_codes + g * gw, s_mq + k * 128 + g * 32, s_lut, half_bpw);
            const float gsc = static_cast<float>(q4_ld_u8(w2_u8_scales, g_base + g));
            acc = fmaf(static_cast<float>(dot) * gsc, s_msc[k * 4 + g], acc);
        }
        acc *= w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];
        total = fmaf(top8_w[t * kQ4TopK + k], acc, total);
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + r;
    branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
}

// P14d. Expert-Grouped Blackwell INT8 Tensor Core FLIST-v2 MoE Up+Gate+SwiGLU
// (`m16n8k32.s32.s8.s8.s32`, `BM=64, BN=64, BK=128`, `28.5 KiB` SMEM -> `2 CTAs/SM`, `64 KiB` L1 intact!).
// - Contiguous non-empty `(exp, mt)` tile queue eliminates the `8.57 ms` hot-expert straggler tail!
// - ALL 256 threads cooperatively load `sA` AND unpack 128 FLIST weight groups in parallel via
// P14d. Expert-Grouped Blackwell INT8 Tensor Core FLIST-v2 MoE Up+SwiGLU (`BM=64 (x2 paired), BN=32, K=2048`, #716/#768).
//   - Pairs consecutive M-tiles of the same expert (`ti` + `ti+1`) so `sBg`/`sBu` are unpacked ONCE
//     per 128 tokens (`-40..45%` FLIST unpack & global weight reads!) with ZERO extra `sBg`/`sBu` SMEM!
//   - 4-way bank-spread `s_lut4[4][256]` (`1 KiB`) cuts SMEM bank conflicts while staying `<= 22 KiB`.
// Grid: `(16, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
// P14d. Expert-Grouped Blackwell INT8 Tensor Core FLIST-v2 MoE Up+SwiGLU (`BM=64, BN=32, K=2048`, #716/#768).
// Short-context (`b < 1024`): `3 CTAs/SM` (`19 KiB` SMEM, 64 KiB L1 intact), 4-way bank-spread `s_lut[4][256]`
// preloaded before `q4_pdl_wait()`.
// Grid: `(16, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_moe_flist_up_grouped_tc(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,   // [B, 512]
    const float* __restrict__ x_scales,    // [B, 16]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    __shared__ uint32_t sA[64][36];
    __shared__ uint32_t sBg[32][36];
    __shared__ uint32_t sBu[32][36];
    __shared__ uint8_t s_lut[4][256];
    __shared__ float s_xsc[64];
    __shared__ float s_wg[32], s_wu[32];
    __shared__ int s_tok[64], s_slot[64];

    const int tid = threadIdx.x;
    {
        const uint32_t lw = reinterpret_cast<const uint32_t*>(lut_u8)[tid & 63];
        reinterpret_cast<uint32_t*>(s_lut[tid >> 6])[tid & 63] = lw;
    }
    q4_pdl_wait();
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) { q4_pdl_trigger(); return; }
    __syncthreads();

    const int bn = static_cast<int>(blockIdx.x) * 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int qtr_id = tid & 3;
    const int grp_id = tid >> 2;
    const int is_up = grp_id >> 5;
    const int wr = grp_id & 31;
    const int gr = (is_up ? kQ4MoeFf : 0) + bn + wr;
    const uint8_t* __restrict__ my_lut = &s_lut[qtr_id][0];

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;

        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float acc_u[2][4] = {{0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 16; ++cb) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256;
                const int r = idx >> 3;
                const int c4 = idx & 7;
                uint4 xv = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    xv = reinterpret_cast<const uint4*>(
                        x_q_i32 + static_cast<size_t>(s_tok[r]) * 512 + cb * 32 + c4 * 4)[0];
                }
                sA[r][c4 * 4 + 0] = xv.x;
                sA[r][c4 * 4 + 1] = xv.y;
                sA[r][c4 * 4 + 2] = xv.z;
                sA[r][c4 * 4 + 3] = xv.w;
            }
            if (tid < 64) {
                s_xsc[tid] = (tid < cnt) ? x_scales[static_cast<size_t>(s_tok[tid]) * 16 + cb] : 0.0f;
            }

            const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(gr) * 16u + cb) * gw;
            uint32_t* dst = is_up ? &sBu[wr][0] : &sBg[wr][0];
            q4_flist_unpack_group128_qtr_u32(cg, my_lut, half_bpw, qtr_id, dst);
            if (qtr_id == 0) {
                const float gsc = static_cast<float>(
                    q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + gr) * 16u + cb));
                if (is_up) s_wu[wr] = gsc; else s_wg[wr] = gsc;
            }
            __syncthreads();

            int32_t dg[2][4] = {{0,0,0,0}, {0,0,0,0}};
            int32_t du[2][4] = {{0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_s8(
                        dg[in][0], dg[in][1], dg[in][2], dg[in][3],
                        a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4]);
                    q4_mma_m16n8k32_s8(
                        du[in][0], du[in][1], du[in][2], du[in][3],
                        a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4]);
                }
            }

            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int rl = wn + in * 8 + tid4 * 2;
                const float wg0 = s_wg[rl + 0], wg1 = s_wg[rl + 1];
                const float wu0 = s_wu[rl + 0], wu1 = s_wu[rl + 1];
                acc_g[in][0] = fmaf(static_cast<float>(dg[in][0]) * wg0, sx0, acc_g[in][0]);
                acc_g[in][1] = fmaf(static_cast<float>(dg[in][1]) * wg1, sx0, acc_g[in][1]);
                acc_g[in][2] = fmaf(static_cast<float>(dg[in][2]) * wg0, sx1, acc_g[in][2]);
                acc_g[in][3] = fmaf(static_cast<float>(dg[in][3]) * wg1, sx1, acc_g[in][3]);
                acc_u[in][0] = fmaf(static_cast<float>(du[in][0]) * wu0, sx0, acc_u[in][0]);
                acc_u[in][1] = fmaf(static_cast<float>(du[in][1]) * wu1, sx0, acc_u[in][1]);
                acc_u[in][2] = fmaf(static_cast<float>(du[in][2]) * wu0, sx1, acc_u[in][2]);
                acc_u[in][3] = fmaf(static_cast<float>(du[in][3]) * wu1, sx1, acc_u[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        uint16_t* __restrict__ mid_bf16 = reinterpret_cast<uint16_t*>(mid_out);
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            const float rg0 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + c0];
            const float rg1 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + c0 + 1];
            const float ru0 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + c0];
            const float ru1 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + c0 + 1];
            if (m0 < cnt) {
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4MoeFf;
                const float v0 = silu_f32(acc_g[in][0] * rg0) * (acc_u[in][0] * ru0);
                const float v1 = silu_f32(acc_g[in][1] * rg1) * (acc_u[in][1] * ru1);
                reinterpret_cast<uint32_t*>(mid_bf16 + o0 + c0)[0] = q4_pack_bf16x2(v0, v1);
            }
            if (m1 < cnt) {
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4MoeFf;
                const float v2 = silu_f32(acc_g[in][2] * rg0) * (acc_u[in][2] * ru0);
                const float v3 = silu_f32(acc_g[in][3] * rg1) * (acc_u[in][3] * ru1);
                reinterpret_cast<uint32_t*>(mid_bf16 + o1 + c0)[0] = q4_pack_bf16x2(v2, v3);
            }
        }
        __syncthreads();
    }
    q4_pdl_trigger();
}

// P14d-2m. Long-context (`b >= 1024`) 2-M-tile Paired FLIST-v2 MoE Up+SwiGLU (#768):
// Pairs two adjacent M-tiles of the same expert to halve FLIST weight unpack instructions (`-8.2%` on 16K!).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_flist_up_grouped_tc_2m(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,   // [B, 512]
    const float* __restrict__ x_scales,    // [B, 16]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    __shared__ uint32_t sA[64][36];
    __shared__ uint32_t sBg[32][36];
    __shared__ uint32_t sBu[32][36];
    __shared__ uint8_t s_lut[4][256];
    __shared__ float s_xsc[64];
    __shared__ float s_wg[32], s_wu[32];
    __shared__ int s_tok0[64], s_slot0[64];
    __shared__ int s_tok1[64], s_slot1[64];

    const int tid = threadIdx.x;
    const uint32_t lut_w = reinterpret_cast<const uint32_t*>(lut_u8)[tid & 63];
    reinterpret_cast<uint32_t*>(s_lut[tid >> 6])[tid & 63] = lut_w;
    q4_pdl_wait();
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) { q4_pdl_trigger(); return; }
    __syncthreads();

    const int bn = static_cast<int>(blockIdx.x) * 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48
    const int wn = (warp & 1) * 16;        // 0, 16
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int qtr_id = tid & 3;            // 0..3 (`4` consecutive lanes share 1 FLIST group!)
    const int grp_id = tid >> 2;           // 0..63 (`0..31` = gate, `32..63` = up)
    const int is_up = grp_id >> 5;
    const int wr = grp_id & 31;
    const int gr = (is_up ? kQ4MoeFf : 0) + bn + wr;
    const uint8_t* __restrict__ my_lut = &s_lut[qtr_id][0];

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;

        bool has_pair = false;
        int cnt1 = 0;
        if (ti + 1 < ti_end) {
            const uint32_t pk1 = static_cast<uint32_t>(exp_offsets[258 + ti + 1]);
            if (static_cast<int>(pk1 >> 16) == exp) {
                has_pair = true;
                const int mt1 = static_cast<int>(pk1 & 0xFFFFu);
                const int p1 = beg + mt1 * 64;
                cnt1 = (end - p1 < 64) ? (end - p1) : 64;
                if (tid < 64) {
                    s_tok1[tid] = (tid < cnt1) ? exp_tok_idx[p1 + tid] : 0;
                    s_slot1[tid] = (tid < cnt1) ? exp_slot_idx[p1 + tid] : 0;
                }
            }
        }

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;

        if (tid < 64) {
            s_tok0[tid] = (tid < cnt0) ? exp_tok_idx[p0 + tid] : 0;
            s_slot0[tid] = (tid < cnt0) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g0[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float acc_u0[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float acc_g1[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float acc_u1[2][4] = {{0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 16; ++cb) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256; // 0..511 (64 rows x 8 uint4)
                const int r = idx >> 3;        // 0..63
                const int c4 = idx & 7;        // 0..7 (4 u32)
                uint4 xv = {0u, 0u, 0u, 0u};
                if (r < cnt0) {
                    xv = reinterpret_cast<const uint4*>(
                        x_q_i32 + static_cast<size_t>(s_tok0[r]) * 512 + cb * 32 + c4 * 4)[0];
                }
                sA[r][c4 * 4 + 0] = xv.x;
                sA[r][c4 * 4 + 1] = xv.y;
                sA[r][c4 * 4 + 2] = xv.z;
                sA[r][c4 * 4 + 3] = xv.w;
            }
            if (tid < 64) {
                s_xsc[tid] = (tid < cnt0) ? x_scales[static_cast<size_t>(s_tok0[tid]) * 16 + cb] : 0.0f;
            }

            const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(gr) * 16u + cb) * gw;
            uint32_t* dst = is_up ? &sBu[wr][0] : &sBg[wr][0];
            q4_flist_unpack_group128_qtr_u32(cg, my_lut, half_bpw, qtr_id, dst);
            if (qtr_id == 0) {
                const float gsc = static_cast<float>(
                    q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + gr) * 16u + cb));
                if (is_up) s_wu[wr] = gsc; else s_wg[wr] = gsc;
            }
            __syncthreads();

            int32_t dg[2][4] = {{0,0,0,0}, {0,0,0,0}};
            int32_t du[2][4] = {{0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_s8(
                        dg[in][0], dg[in][1], dg[in][2], dg[in][3],
                        a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4]);
                    q4_mma_m16n8k32_s8(
                        du[in][0], du[in][1], du[in][2], du[in][3],
                        a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4]);
                }
            }
            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int rl = wn + in * 8 + tid4 * 2;
                const float wg0 = s_wg[rl + 0], wg1 = s_wg[rl + 1];
                const float wu0 = s_wu[rl + 0], wu1 = s_wu[rl + 1];
                acc_g0[in][0] = fmaf(static_cast<float>(dg[in][0]) * wg0, sx0, acc_g0[in][0]);
                acc_g0[in][1] = fmaf(static_cast<float>(dg[in][1]) * wg1, sx0, acc_g0[in][1]);
                acc_g0[in][2] = fmaf(static_cast<float>(dg[in][2]) * wg0, sx1, acc_g0[in][2]);
                acc_g0[in][3] = fmaf(static_cast<float>(dg[in][3]) * wg1, sx1, acc_g0[in][3]);
                acc_u0[in][0] = fmaf(static_cast<float>(du[in][0]) * wu0, sx0, acc_u0[in][0]);
                acc_u0[in][1] = fmaf(static_cast<float>(du[in][1]) * wu1, sx0, acc_u0[in][1]);
                acc_u0[in][2] = fmaf(static_cast<float>(du[in][2]) * wu0, sx1, acc_u0[in][2]);
                acc_u0[in][3] = fmaf(static_cast<float>(du[in][3]) * wu1, sx1, acc_u0[in][3]);
            }

            if (has_pair) {
                __syncthreads();
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int idx = tid + s * 256;
                    const int r = idx >> 3;
                    const int c4 = idx & 7;
                    uint4 xv = {0u, 0u, 0u, 0u};
                    if (r < cnt1) {
                        xv = reinterpret_cast<const uint4*>(
                            x_q_i32 + static_cast<size_t>(s_tok1[r]) * 512 + cb * 32 + c4 * 4)[0];
                    }
                    sA[r][c4 * 4 + 0] = xv.x;
                    sA[r][c4 * 4 + 1] = xv.y;
                    sA[r][c4 * 4 + 2] = xv.z;
                    sA[r][c4 * 4 + 3] = xv.w;
                }
                if (tid < 64) {
                    s_xsc[tid] = (tid < cnt1) ? x_scales[static_cast<size_t>(s_tok1[tid]) * 16 + cb] : 0.0f;
                }
                __syncthreads();
                int32_t dg1[2][4] = {{0,0,0,0}, {0,0,0,0}};
                int32_t du1[2][4] = {{0,0,0,0}, {0,0,0,0}};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ko = kk * 8;
                    const uint32_t a0 = sA[wm + gid][ko + tid4];
                    const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                    const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                    const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                    #pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        const int rn = wn + in * 8;
                        q4_mma_m16n8k32_s8(
                            dg1[in][0], dg1[in][1], dg1[in][2], dg1[in][3],
                            a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4]);
                        q4_mma_m16n8k32_s8(
                            du1[in][0], du1[in][1], du1[in][2], du1[in][3],
                            a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4]);
                    }
                }
                const float p_sx0 = s_xsc[wm + gid];
                const float p_sx1 = s_xsc[wm + gid + 8];
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int rl = wn + in * 8 + tid4 * 2;
                    const float wg0 = s_wg[rl + 0], wg1 = s_wg[rl + 1];
                    const float wu0 = s_wu[rl + 0], wu1 = s_wu[rl + 1];
                    acc_g1[in][0] = fmaf(static_cast<float>(dg1[in][0]) * wg0, p_sx0, acc_g1[in][0]);
                    acc_g1[in][1] = fmaf(static_cast<float>(dg1[in][1]) * wg1, p_sx0, acc_g1[in][1]);
                    acc_g1[in][2] = fmaf(static_cast<float>(dg1[in][2]) * wg0, p_sx1, acc_g1[in][2]);
                    acc_g1[in][3] = fmaf(static_cast<float>(dg1[in][3]) * wg1, p_sx1, acc_g1[in][3]);
                    acc_u1[in][0] = fmaf(static_cast<float>(du1[in][0]) * wu0, p_sx0, acc_u1[in][0]);
                    acc_u1[in][1] = fmaf(static_cast<float>(du1[in][1]) * wu1, p_sx0, acc_u1[in][1]);
                    acc_u1[in][2] = fmaf(static_cast<float>(du1[in][2]) * wu0, p_sx1, acc_u1[in][2]);
                    acc_u1[in][3] = fmaf(static_cast<float>(du1[in][3]) * wu1, p_sx1, acc_u1[in][3]);
                }
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        uint16_t* __restrict__ mid_bf16 = reinterpret_cast<uint16_t*>(mid_out);
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            const float rg0 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + c0];
            const float rg1 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + c0 + 1];
            const float ru0 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + c0];
            const float ru1 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + c0 + 1];
            if (m0 < cnt0) {
                const size_t o0 = (static_cast<size_t>(s_tok0[m0]) * kQ4TopK + s_slot0[m0]) * kQ4MoeFf;
                const float v0 = silu_f32(acc_g0[in][0] * rg0) * (acc_u0[in][0] * ru0);
                const float v1 = silu_f32(acc_g0[in][1] * rg1) * (acc_u0[in][1] * ru1);
                reinterpret_cast<uint32_t*>(mid_bf16 + o0 + c0)[0] = q4_pack_bf16x2(v0, v1);
            }
            if (m1 < cnt0) {
                const size_t o1 = (static_cast<size_t>(s_tok0[m1]) * kQ4TopK + s_slot0[m1]) * kQ4MoeFf;
                const float v2 = silu_f32(acc_g0[in][2] * rg0) * (acc_u0[in][2] * ru0);
                const float v3 = silu_f32(acc_g0[in][3] * rg1) * (acc_u0[in][3] * ru1);
                reinterpret_cast<uint32_t*>(mid_bf16 + o1 + c0)[0] = q4_pack_bf16x2(v2, v3);
            }
            if (has_pair) {
                if (m0 < cnt1) {
                    const size_t o0 = (static_cast<size_t>(s_tok1[m0]) * kQ4TopK + s_slot1[m0]) * kQ4MoeFf;
                    const float v0 = silu_f32(acc_g1[in][0] * rg0) * (acc_u1[in][0] * ru0);
                    const float v1 = silu_f32(acc_g1[in][1] * rg1) * (acc_u1[in][1] * ru1);
                    reinterpret_cast<uint32_t*>(mid_bf16 + o0 + c0)[0] = q4_pack_bf16x2(v0, v1);
                }
                if (m1 < cnt1) {
                    const size_t o1 = (static_cast<size_t>(s_tok1[m1]) * kQ4TopK + s_slot1[m1]) * kQ4MoeFf;
                    const float v2 = silu_f32(acc_g1[in][2] * rg0) * (acc_u1[in][2] * ru0);
                    const float v3 = silu_f32(acc_g1[in][3] * rg1) * (acc_u1[in][3] * ru1);
                    reinterpret_cast<uint32_t*>(mid_bf16 + o1 + c0)[0] = q4_pack_bf16x2(v2, v3);
                }
            }
        }
        if (has_pair) ti += 1;
        __syncthreads();
    }
    q4_pdl_trigger();
}

// P14e. Expert-Grouped Blackwell INT8 Tensor Core FLIST-v2 MoE Down (`BM=64, BN=64, K=512`, #768).
// `Block=256` (`4` M-warps x `2` N-warps = 64 cols), 1-shot 4-group parallel unpack (`wr = tid>>2, cb = tid&3`),
// 4-way bank-spread `s_lut[4][256]` preloaded before `q4_pdl_wait()` + `loaded_exp` SMEM `sB` reuse!
// Grid: `(32, tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_moe_flist_down_grouped_tc(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ mid_q_i32, // [B * 8, 128]
    const float* __restrict__ mid_scales,  // [B * 8, 4]
    const uint8_t* __restrict__ lut_u8,
    const float* __restrict__ top8_w,      // [B, 8]
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ branch_out,        // [B, 8, 2048] (FP32, or E4M3 bytes if branch_sc_f16 != nullptr)
    uint16_t* __restrict__ branch_sc_f16) {// [B, 8, 64] FP16 block-32 scales, or nullptr
    __shared__ uint32_t sB[64][132];       // Full 64 x 512 int8 (128 u32 + 4 pad = 33,792 B)
    __shared__ uint32_t sA[64][36];        // 64 x 128 int8 (9,216 B)
    __shared__ uint8_t s_lut[4][256];      // 1,024 B (4x bank-spread)
    __shared__ float s_wb[64][4];
    __shared__ float s_xsc[64];
    __shared__ int s_tok[64], s_slot[64];
    __shared__ float s_w[64];

    const int tid = threadIdx.x;
    {
        const uint32_t lw = reinterpret_cast<const uint32_t*>(lut_u8)[tid & 63];
        reinterpret_cast<uint32_t*>(s_lut[tid >> 6])[tid & 63] = lw;
    }
    q4_pdl_wait();
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) { q4_pdl_trigger(); return; }
    __syncthreads();

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;        // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wr = tid >> 2;               // 0..63
    const int cb_w = tid & 3;              // 0..3
    const uint8_t* __restrict__ my_lut = &s_lut[cb_w][0];

    int loaded_exp = -1;
    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        if (exp != loaded_exp) {
            const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
            const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
            const size_t gw = static_cast<size_t>(half_bpw) * 2u;
            const int gr = bn + wr;
            const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(gr) * 4u + cb_w) * gw;
            q4_flist_unpack_group128_u32(cw, my_lut, half_bpw, &sB[wr][cb_w * 32]);
            s_wb[wr][cb_w] = static_cast<float>(q4_ld_u8(w2_u8_scales, (static_cast<size_t>(exp) * kQ4D + gr) * 4u + cb_w));
            loaded_exp = exp;
        }
        if (tid < 64) {
            if (tid < cnt) {
                const int tk = exp_tok_idx[p0 + tid];
                const int sl = exp_slot_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl];
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 4; ++cb) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256; // 0..511
                const int r = idx >> 3;        // 0..63
                const int c4 = idx & 7;        // 0..7
                uint4 xv = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    const size_t pair_idx = static_cast<size_t>(s_tok[r]) * kQ4TopK + s_slot[r];
                    xv = reinterpret_cast<const uint4*>(
                        mid_q_i32 + pair_idx * 128 + cb * 32 + c4 * 4)[0];
                }
                sA[r][c4 * 4 + 0] = xv.x;
                sA[r][c4 * 4 + 1] = xv.y;
                sA[r][c4 * 4 + 2] = xv.z;
                sA[r][c4 * 4 + 3] = xv.w;
            }
            if (tid < 64) {
                const size_t pair_idx = static_cast<size_t>(s_tok[tid]) * kQ4TopK + s_slot[tid];
                s_xsc[tid] = (tid < cnt) ? mid_scales[pair_idx * 4 + cb] : 0.0f;
            }
            __syncthreads();

            int32_t d_blk[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const int bo = cb * 32 + ko;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_s8(
                        d_blk[in][0], d_blk[in][1], d_blk[in][2], d_blk[in][3],
                        a0, a1, a2, a3, sB[rn + gid][bo + tid4], sB[rn + gid][bo + tid4 + 4]);
                }
            }

            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rl = wn + in * 8 + tid4 * 2;
                const float wb0 = s_wb[rl + 0][cb];
                const float wb1 = s_wb[rl + 1][cb];
                acc[in][0] = fmaf(static_cast<float>(d_blk[in][0]) * wb0, sx0, acc[in][0]);
                acc[in][1] = fmaf(static_cast<float>(d_blk[in][1]) * wb1, sx0, acc[in][1]);
                acc[in][2] = fmaf(static_cast<float>(d_blk[in][2]) * wb0, sx1, acc[in][2]);
                acc[in][3] = fmaf(static_cast<float>(d_blk[in][3]) * wb1, sx1, acc[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        if (branch_sc_f16 != nullptr) {
            const float w0 = (m0 < cnt) ? s_w[m0] : 0.0f;
            const float w1 = (m1 < cnt) ? s_w[m1] : 0.0f;
            float v0[8], v1[8];
            float amax0 = 0.0f, amax1 = 0.0f;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = bn + wn + in * 8 + tid4 * 2;
                const float rs0 = w2_row_scales[static_cast<size_t>(exp) * kQ4D + c0];
                const float rs1 = w2_row_scales[static_cast<size_t>(exp) * kQ4D + c0 + 1];
                v0[in * 2 + 0] = w0 * (acc[in][0] * rs0);
                v0[in * 2 + 1] = w0 * (acc[in][1] * rs1);
                v1[in * 2 + 0] = w1 * (acc[in][2] * rs0);
                v1[in * 2 + 1] = w1 * (acc[in][3] * rs1);
                amax0 = fmaxf(amax0, fmaxf(fabsf(v0[in * 2 + 0]), fabsf(v0[in * 2 + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(v1[in * 2 + 0]), fabsf(v1[in * 2 + 1])));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const float sc0 = (amax0 > 1e-12f) ? (amax0 * (1.0f / 448.0f)) : 1.0f;
            const float inv0 = (amax0 > 1e-12f) ? (448.0f * ptx_rcp_nr(amax0)) : 0.0f;
            const float sc1 = (amax1 > 1e-12f) ? (amax1 * (1.0f / 448.0f)) : 1.0f;
            const float inv1 = (amax1 > 1e-12f) ? (448.0f * ptx_rcp_nr(amax1)) : 0.0f;
            const int blk32 = (bn + wn) >> 5;
            if (m0 < cnt) {
                const size_t p0_idx = static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0];
                if (tid4 == 0) branch_sc_f16[p0_idx * 64u + blk32] = f32_to_f16(sc0);
                uint16_t* bo16 = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(branch_out) + p0_idx * kQ4D);
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = bn + wn + in * 8 + tid4 * 2;
                    const uint32_t q2 = q4_pack_e4m3x4(
                        v0[in * 2 + 0] * inv0, v0[in * 2 + 1] * inv0, 0.0f, 0.0f);
                    bo16[c0 >> 1] = static_cast<uint16_t>(q2 & 0xFFFFu);
                }
            }
            if (m1 < cnt) {
                const size_t p1_idx = static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1];
                if (tid4 == 0) branch_sc_f16[p1_idx * 64u + blk32] = f32_to_f16(sc1);
                uint16_t* bo16 = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(branch_out) + p1_idx * kQ4D);
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = bn + wn + in * 8 + tid4 * 2;
                    const uint32_t q2 = q4_pack_e4m3x4(
                        v1[in * 2 + 0] * inv1, v1[in * 2 + 1] * inv1, 0.0f, 0.0f);
                    bo16[c0 >> 1] = static_cast<uint16_t>(q2 & 0xFFFFu);
                }
            }
        } else {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = bn + wn + in * 8 + tid4 * 2;
                const float rs0 = w2_row_scales[static_cast<size_t>(exp) * kQ4D + c0];
                const float rs1 = w2_row_scales[static_cast<size_t>(exp) * kQ4D + c0 + 1];
                if (m0 < cnt) {
                    const float w0 = s_w[m0];
                    const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4D;
                    branch_out[o0 + c0]     = w0 * (acc[in][0] * rs0);
                    branch_out[o0 + c0 + 1] = w0 * (acc[in][1] * rs1);
                }
                if (m1 < cnt) {
                    const float w1 = s_w[m1];
                    const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4D;
                    branch_out[o1 + c0]     = w1 * (acc[in][2] * rs0);
                    branch_out[o1 + c0 + 1] = w1 * (acc[in][3] * rs1);
                }
            }
        }
        __syncthreads();
    }
    q4_pdl_trigger();
}

// ============================================================================
// Phase 3 (v2.4.3): Multi-Slot C = 1..4 Weight-Sharing Decode GEMV (0-ULP == C=1)
// ============================================================================

// M1. Weight-sharing BF16 GEMV for `C in 1..=4` concurrent slots (loads each weight ONCE!).
// Grid: `(ceil(rows / 8), 1)`, Block: `256` (8 warps = 8 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_c4(
    const uint16_t* __restrict__ w_bf16, // [rows, cols]
    const float* __restrict__ x,         // [C, cols]
    float* __restrict__ y,               // [C, rows]
    int rows,
    int cols,
    int C,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const int n8 = cols >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + (C > 1 ? static_cast<size_t>(cols) : 0u));
    const float4* x2 = reinterpret_cast<const float4*>(x + (C > 2 ? static_cast<size_t>(2) * cols : 0u));
    const float4* x3 = reinterpret_cast<const float4*>(x + (C > 3 ? static_cast<size_t>(3) * cols : 0u));

    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = w4[i];
        const float f0 = bf16_to_f32(wv.x & 0xFFFFu);
        const float f1 = bf16_to_f32(wv.x >> 16);
        const float f2 = bf16_to_f32(wv.y & 0xFFFFu);
        const float f3 = bf16_to_f32(wv.y >> 16);
        const float f4 = bf16_to_f32(wv.z & 0xFFFFu);
        const float f5 = bf16_to_f32(wv.z >> 16);
        const float f6 = bf16_to_f32(wv.w & 0xFFFFu);
        const float f7 = bf16_to_f32(wv.w >> 16);
        {
            const float4 a = x0[i * 2 + 0], b = x0[i * 2 + 1];
            acc0 = fmaf(f0, a.x, acc0); acc0 = fmaf(f1, a.y, acc0);
            acc0 = fmaf(f2, a.z, acc0); acc0 = fmaf(f3, a.w, acc0);
            acc0 = fmaf(f4, b.x, acc0); acc0 = fmaf(f5, b.y, acc0);
            acc0 = fmaf(f6, b.z, acc0); acc0 = fmaf(f7, b.w, acc0);
        }
        if (C > 1) {
            const float4 a = x1[i * 2 + 0], b = x1[i * 2 + 1];
            acc1 = fmaf(f0, a.x, acc1); acc1 = fmaf(f1, a.y, acc1);
            acc1 = fmaf(f2, a.z, acc1); acc1 = fmaf(f3, a.w, acc1);
            acc1 = fmaf(f4, b.x, acc1); acc1 = fmaf(f5, b.y, acc1);
            acc1 = fmaf(f6, b.z, acc1); acc1 = fmaf(f7, b.w, acc1);
        }
        if (C > 2) {
            const float4 a = x2[i * 2 + 0], b = x2[i * 2 + 1];
            acc2 = fmaf(f0, a.x, acc2); acc2 = fmaf(f1, a.y, acc2);
            acc2 = fmaf(f2, a.z, acc2); acc2 = fmaf(f3, a.w, acc2);
            acc2 = fmaf(f4, b.x, acc2); acc2 = fmaf(f5, b.y, acc2);
            acc2 = fmaf(f6, b.z, acc2); acc2 = fmaf(f7, b.w, acc2);
        }
        if (C > 3) {
            const float4 a = x3[i * 2 + 0], b = x3[i * 2 + 1];
            acc3 = fmaf(f0, a.x, acc3); acc3 = fmaf(f1, a.y, acc3);
            acc3 = fmaf(f2, a.z, acc3); acc3 = fmaf(f3, a.w, acc3);
            acc3 = fmaf(f4, b.x, acc3); acc3 = fmaf(f5, b.y, acc3);
            acc3 = fmaf(f6, b.z, acc3); acc3 = fmaf(f7, b.w, acc3);
        }
    }

    auto fin = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    acc0 = warp_sum(acc0);
    if (lane == 0) y[r] = fin(acc0);
    if (C > 1) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y[static_cast<size_t>(rows) + r] = fin(acc1);
    }
    if (C > 2) {
        acc2 = warp_sum(acc2);
        if (lane == 0) y[static_cast<size_t>(2) * rows + r] = fin(acc2);
    }
    if (C > 3) {
        acc3 = warp_sum(acc3);
        if (lane == 0) y[static_cast<size_t>(3) * rows + r] = fin(acc3);
    }
}

// M2. Weight-sharing Q8 GEMV for `C in 1..=4` concurrent slots via SMEM Block-128 `__dp4a` (`0-ULP == q4_q8_gemv`).
// Grid: `(ceil(rows / 8), 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_q8_gemv_c4(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int C,
    int post_op) {
    __shared__ int32_t sx_q[4][1024];
    __shared__ float sx_sc[4][32];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = cols >> 7;
    for (int c = 0; c < C; ++c) {
        const float* xc = x + static_cast<size_t>(c) * cols;
        for (int g = warp; g < n_blk; g += 8) {
            const float4 xv = reinterpret_cast<const float4*>(xc + g * 128 + lane * 4)[0];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) sx_sc[c][g] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            sx_q[c][g * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    __syncthreads();

    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r) * cols);
    const int n16 = cols >> 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const int g = i >> 3;
        {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[0][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[0][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[0][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[0][i * 4 + 3], d);
            acc0 = fmaf(static_cast<float>(d), sx_sc[0][g], acc0);
        }
        if (C > 1) {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[1][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[1][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[1][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[1][i * 4 + 3], d);
            acc1 = fmaf(static_cast<float>(d), sx_sc[1][g], acc1);
        }
        if (C > 2) {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[2][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[2][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[2][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[2][i * 4 + 3], d);
            acc2 = fmaf(static_cast<float>(d), sx_sc[2][g], acc2);
        }
        if (C > 3) {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[3][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[3][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[3][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[3][i * 4 + 3], d);
            acc3 = fmaf(static_cast<float>(d), sx_sc[3][g], acc3);
        }
    }

    const float sc = row_scales[r];
    auto fin = [&](float v) -> float {
        v *= sc;
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    acc0 = warp_sum(acc0);
    if (lane == 0) y[r] = fin(acc0);
    if (C > 1) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y[static_cast<size_t>(rows) + r] = fin(acc1);
    }
    if (C > 2) {
        acc2 = warp_sum(acc2);
        if (lane == 0) y[static_cast<size_t>(2) * rows + r] = fin(acc2);
    }
    if (C > 3) {
        acc3 = warp_sum(acc3);
        if (lane == 0) y[static_cast<size_t>(3) * rows + r] = fin(acc3);
    }
}

// M3. Split-K Small-Rows BF16 GEMV for `C in 1..=4` concurrent slots (0-ULP == q4_bf16_gemv_small).
// Grid: `(rows, 1)`, Block: `256` (8 warps = 1 row/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_small_c4(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int C,
    int post_op) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const int n8 = cols >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + (C > 1 ? static_cast<size_t>(cols) : 0u));
    const float4* x2 = reinterpret_cast<const float4*>(x + (C > 2 ? static_cast<size_t>(2) * cols : 0u));
    const float4* x3 = reinterpret_cast<const float4*>(x + (C > 3 ? static_cast<size_t>(3) * cols : 0u));

    for (int i = tid; i < n8; i += 256) {
        const uint4 wv = w4[i];
        const float f0 = bf16_to_f32(wv.x & 0xFFFFu);
        const float f1 = bf16_to_f32(wv.x >> 16);
        const float f2 = bf16_to_f32(wv.y & 0xFFFFu);
        const float f3 = bf16_to_f32(wv.y >> 16);
        const float f4 = bf16_to_f32(wv.z & 0xFFFFu);
        const float f5 = bf16_to_f32(wv.z >> 16);
        const float f6 = bf16_to_f32(wv.w & 0xFFFFu);
        const float f7 = bf16_to_f32(wv.w >> 16);
        {
            const float4 a = x0[i * 2 + 0], b = x0[i * 2 + 1];
            acc0 = fmaf(f0, a.x, acc0); acc0 = fmaf(f1, a.y, acc0);
            acc0 = fmaf(f2, a.z, acc0); acc0 = fmaf(f3, a.w, acc0);
            acc0 = fmaf(f4, b.x, acc0); acc0 = fmaf(f5, b.y, acc0);
            acc0 = fmaf(f6, b.z, acc0); acc0 = fmaf(f7, b.w, acc0);
        }
        if (C > 1) {
            const float4 a = x1[i * 2 + 0], b = x1[i * 2 + 1];
            acc1 = fmaf(f0, a.x, acc1); acc1 = fmaf(f1, a.y, acc1);
            acc1 = fmaf(f2, a.z, acc1); acc1 = fmaf(f3, a.w, acc1);
            acc1 = fmaf(f4, b.x, acc1); acc1 = fmaf(f5, b.y, acc1);
            acc1 = fmaf(f6, b.z, acc1); acc1 = fmaf(f7, b.w, acc1);
        }
        if (C > 2) {
            const float4 a = x2[i * 2 + 0], b = x2[i * 2 + 1];
            acc2 = fmaf(f0, a.x, acc2); acc2 = fmaf(f1, a.y, acc2);
            acc2 = fmaf(f2, a.z, acc2); acc2 = fmaf(f3, a.w, acc2);
            acc2 = fmaf(f4, b.x, acc2); acc2 = fmaf(f5, b.y, acc2);
            acc2 = fmaf(f6, b.z, acc2); acc2 = fmaf(f7, b.w, acc2);
        }
        if (C > 3) {
            const float4 a = x3[i * 2 + 0], b = x3[i * 2 + 1];
            acc3 = fmaf(f0, a.x, acc3); acc3 = fmaf(f1, a.y, acc3);
            acc3 = fmaf(f2, a.z, acc3); acc3 = fmaf(f3, a.w, acc3);
            acc3 = fmaf(f4, b.x, acc3); acc3 = fmaf(f5, b.y, acc3);
            acc3 = fmaf(f6, b.z, acc3); acc3 = fmaf(f7, b.w, acc3);
        }
    }

    acc0 = warp_sum(acc0);
    if (C > 1) acc1 = warp_sum(acc1);
    if (C > 2) acc2 = warp_sum(acc2);
    if (C > 3) acc3 = warp_sum(acc3);

    __shared__ float s_w[4][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_w[0][w] = acc0;
        if (C > 1) s_w[1][w] = acc1;
        if (C > 2) s_w[2][w] = acc2;
        if (C > 3) s_w[3][w] = acc3;
    }
    __syncthreads();
    if (tid < C) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[tid][i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[static_cast<size_t>(tid) * rows + r] = tot;
    }
}

// ============================================================================
// Issue #491 (v2.5.1): Decode Kernel Fusion + 8-Col Value-Tile GDN Verify
// ============================================================================

// F1. Fused Dual Small-Rows BF16 GEMV (0-ULP == two q4_bf16_gemv_small launches!).
// Eliminates 160 launches/tok: HC mix_down+block_inj (80), GDN in_proj_a+b (30),
// QSA k_proj+v_proj (10), MoE router_gate+shared_gate (40).
// Grid: `(rows_a + rows_b, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_small_pair(
    const uint16_t* __restrict__ wa_bf16,
    const uint16_t* __restrict__ wb_bf16,
    const float* x,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int rows_a,
    int rows_b,
    int cols,
    int post_op_a,
    int post_op_b) {
    q4_pdl_wait();
    const int idx = blockIdx.x;
    const bool is_b = (idx >= rows_a);
    const int r = is_b ? (idx - rows_a) : idx;
    if (is_b ? (r >= rows_b) : (r >= rows_a)) {
        q4_pdl_trigger();
        return;
    }
    const uint16_t* w_bf16 = is_b ? wb_bf16 : wa_bf16;
    float* y = is_b ? yb : ya;
    const int post_op = is_b ? post_op_b : post_op_a;

    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[r] = tot;
    }
    q4_pdl_trigger();
}

// F2. Fused Shared-Expert Gate+Up+SwiGLU BF16 GEMV (0-ULP == 2x q4_bf16_gemv_small + shared_swiglu!).
// Eliminates 80 launches/tok (40 up_proj + 40 shared_swiglu) and reads `x[2048]` once.
// Grid: `(rows, 1)` (512 CTAs), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_shared_gate_up_swiglu(
    const uint16_t* __restrict__ wg_bf16,
    const uint16_t* __restrict__ wu_bf16,
    const float* __restrict__ x,
    float* __restrict__ mid_out,
    int rows,
    int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_bf16 + static_cast<size_t>(r) * cols);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float ag = 0.0f, au = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 gv = q4_ld_stream_u4(wg4 + i);
        const uint4 uv = q4_ld_stream_u4(wu4 + i);
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        ag = fmaf(bf16_to_f32(gv.x & 0xFFFFu), xv0.x, ag); au = fmaf(bf16_to_f32(uv.x & 0xFFFFu), xv0.x, au);
        ag = fmaf(bf16_to_f32(gv.x >> 16),     xv0.y, ag); au = fmaf(bf16_to_f32(uv.x >> 16),     xv0.y, au);
        ag = fmaf(bf16_to_f32(gv.y & 0xFFFFu), xv0.z, ag); au = fmaf(bf16_to_f32(uv.y & 0xFFFFu), xv0.z, au);
        ag = fmaf(bf16_to_f32(gv.y >> 16),     xv0.w, ag); au = fmaf(bf16_to_f32(uv.y >> 16),     xv0.w, au);
        ag = fmaf(bf16_to_f32(gv.z & 0xFFFFu), xv1.x, ag); au = fmaf(bf16_to_f32(uv.z & 0xFFFFu), xv1.x, au);
        ag = fmaf(bf16_to_f32(gv.z >> 16),     xv1.y, ag); au = fmaf(bf16_to_f32(uv.z >> 16),     xv1.y, au);
        ag = fmaf(bf16_to_f32(gv.w & 0xFFFFu), xv1.z, ag); au = fmaf(bf16_to_f32(uv.w & 0xFFFFu), xv1.z, au);
        ag = fmaf(bf16_to_f32(gv.w >> 16),     xv1.w, ag); au = fmaf(bf16_to_f32(uv.w >> 16),     xv1.w, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    __shared__ float sg[8], su[8];
    if ((tid & 31) == 0) {
        sg[tid >> 5] = ag;
        su[tid >> 5] = au;
    }
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tg += sg[i]; tu += su[i]; }
        mid_out[r] = silu_f32(tg) * tu;
    }
}

// F3. Issue #491 Insight B + #627: 2-Tile (16-Row) Wave-Tail-Free GDN Verify + 8-Token SMEM Staging (`0-ULP == q4_gdn_decode_step!`).
// Grid: `(32 * 8 = 256, 1)` (32 heads x 8 value tiles of 16 rows), Block: `256` (8 warps = 2 rows/warp).
// Fits in `1` single GPU wave across all Blackwell SKUs (PRO 5000 440, PRO 4500 328, RTX 5070 Ti 280 CTAs/wave)
// with `8.75 KiB` SMEM (`4 CTAs/SM`), `0` inner-loop global `v` loads, and a `no_spare` linear fast path (zero `s_fork` regs).
template<bool EightRows>
__device__ __forceinline__ void q4_gdn_verify_8col_impl(
    const float* qkv_norm,                 // [B, 8192] (post conv+silu+L2norm)
    const float* a_raw,                    // [B, 32]
    const float* b_raw,                    // [B, 32]
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    const float* ssm_in,                   // [32, 128, 128] optional snapshot source (nullptr -> ssm_state)
    float* ssm_state,                      // [32, 128, 128]
    float* __restrict__ raw_out,           // [B, 4096] or nullptr during rollback
    int rows,
    const int* step_meta) {
    const int B = EightRows ? 8 : rows;
    const int hv = blockIdx.x >> 3;        // 0..31
    const int tile = blockIdx.x & 7;       // 0..7 (16 rows per tile)
    const int hk = hv >> 1;                // 0..15
    const int warp = threadIdx.x >> 5;     // 0..7
    const int lane = threadIdx.x & 31;     // 0..31 (handles 4 cols = float4)
    const int tile_row0 = tile * 16;

    const int split_parent = (step_meta != nullptr) ? step_meta[32] : 0;
    const int split_m = (step_meta != nullptr) ? step_meta[33] : B;
    const int tree_mode = (step_meta != nullptr) ? step_meta[36] : 0;
    const bool is_linear = (tree_mode == 0) && (split_m >= B);

    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float db = bf16_to_f32(dt_bias[hv]);
    q4_pdl_wait();

    __shared__ float4 s_q[8][32];
    __shared__ float4 s_k[8][32];
    __shared__ float s_v[8][16];
    __shared__ float s_dec[8];
    __shared__ float s_bet[8];

    if (is_linear) {
        const int row0 = tile_row0 + warp;
        const int row1 = tile_row0 + 8 + warp;
        const size_t off0 = (static_cast<size_t>(hv) * 128u + row0) * 128u;
        const size_t off1 = (static_cast<size_t>(hv) * 128u + row1) * 128u;
        const float* S_src0 = (ssm_in != nullptr) ? (ssm_in + off0) : (ssm_state + off0);
        const float* S_src1 = (ssm_in != nullptr) ? (ssm_in + off1) : (ssm_state + off1);
        float4 s0 = reinterpret_cast<const float4*>(S_src0)[lane];
        float4 s1 = reinterpret_cast<const float4*>(S_src1)[lane];

        for (int t0 = 0; t0 < B; t0 += 8) {
            const int cnt = (B - t0 < 8) ? (B - t0) : 8;
            if (warp < cnt) {
                const float* base = qkv_norm + static_cast<size_t>(t0 + warp) * 8192u;
                if (raw_out != nullptr) {
                    s_q[warp][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
                }
                s_k[warp][lane] = reinterpret_cast<const float4*>(base + 2048 + hk * 128)[lane];
                if (lane < 4) {
                    reinterpret_cast<float4*>(s_v[warp])[lane] =
                        reinterpret_cast<const float4*>(base + 4096u + hv * 128 + tile_row0)[lane];
                }
            }
            if (warp == 0 && lane < cnt) {
                const int t = t0 + lane;
                const float sp = softplus_f32(a_raw[t * 32 + hv] + db);
                s_dec[lane] = ptx_exp(-al * sp);
                s_bet[lane] = sigmoid_f32(b_raw[t * 32 + hv]);
            }
            __syncthreads();

            #pragma unroll (EightRows ? 8 : 1)
            for (int j = 0; j < cnt; ++j) {
                const int t = t0 + j;
                const float4 kv = s_k[j][lane];
                const float v0 = s_v[j][warp];
                const float v1 = s_v[j][8 + warp];
                const float decay = s_dec[j];
                const float beta = s_bet[j];

                s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
                s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
                float p0 = fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w)));
                float p1 = fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w)));
                p0 = warp_sum(p0);
                p1 = warp_sum(p1);
                const float d0 = (v0 - p0) * beta;
                const float d1 = (v1 - p1) * beta;
                s0.x = fmaf(d0, kv.x, s0.x); s0.y = fmaf(d0, kv.y, s0.y);
                s0.z = fmaf(d0, kv.z, s0.z); s0.w = fmaf(d0, kv.w, s0.w);
                s1.x = fmaf(d1, kv.x, s1.x); s1.y = fmaf(d1, kv.y, s1.y);
                s1.z = fmaf(d1, kv.z, s1.z); s1.w = fmaf(d1, kv.w, s1.w);

                if (raw_out != nullptr) {
                    const float4 qv = s_q[j][lane];
                    float y0 = fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w)));
                    float y1 = fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w)));
                    y0 = warp_sum(y0);
                    y1 = warp_sum(y1);
                    if (lane == 0) {
                        const size_t ob = static_cast<size_t>(t) * 4096u + hv * 128;
                        raw_out[ob + row0] = y0;
                        raw_out[ob + row1] = y1;
                    }
                }
            }
            __syncthreads();
        }
        reinterpret_cast<float4*>(ssm_state + off0)[lane] = s0;
        reinterpret_cast<float4*>(ssm_state + off1)[lane] = s1;
        q4_pdl_trigger();
        return;
    }

    const uint32_t fork_save_lo = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[101]) : 0xFFFFFFFFu;
    const uint32_t fork_save_hi = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[102]) : 0xFFFFFFFFu;
    const uint32_t fork_load_lo = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[103]) : 0xFFFFFFFFu;
    const uint32_t fork_load_hi = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[104]) : 0xFFFFFFFFu;

    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int loc_row = sub * 8 + warp;
        const int row = tile_row0 + loc_row;
        const size_t row_off = (static_cast<size_t>(hv) * 128u + row) * 128u;
        const float* S_src = (ssm_in != nullptr) ? (ssm_in + row_off) : (ssm_state + row_off);
        float* S_dst = ssm_state + row_off;
        float4 s = reinterpret_cast<const float4*>(S_src)[lane];
        float4 s_fork = s;
        float4 s_fork1 = s;
        float4 s_fork2 = s;
        float4 s_fork3 = s;

        for (int t0 = 0; t0 < B; t0 += 8) {
            const int cnt = (B - t0 < 8) ? (B - t0) : 8;
            if (warp < cnt) {
                const float* base = qkv_norm + static_cast<size_t>(t0 + warp) * 8192u;
                if (raw_out != nullptr) {
                    s_q[warp][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
                }
                s_k[warp][lane] = reinterpret_cast<const float4*>(base + 2048 + hk * 128)[lane];
                if (lane < 4) {
                    reinterpret_cast<float4*>(s_v[warp])[lane] =
                        reinterpret_cast<const float4*>(base + 4096u + hv * 128 + tile_row0)[lane];
                }
            }
            if (warp == 0 && lane < cnt) {
                const int t = t0 + lane;
                const float sp = softplus_f32(a_raw[t * 32 + hv] + db);
                s_dec[lane] = ptx_exp(-al * sp);
                s_bet[lane] = sigmoid_f32(b_raw[t * 32 + hv]);
            }
            __syncthreads();

            #pragma unroll (EightRows ? 8 : 1)
            for (int j = 0; j < cnt; ++j) {
                const int t = t0 + j;
                if (tree_mode != 0) {
                    const uint32_t fl = (((t < 8) ? fork_load_lo : fork_load_hi) >> ((t & 7) * 4)) & 0xFu;
                    if (fl == 0u) s = s_fork;
                    else if (fl == 1u) s = s_fork1;
                    else if (fl == 2u) s = s_fork2;
                    else if (fl == 3u) s = s_fork3;
                } else if (t == split_m) {
                    s = s_fork;
                }
                const float4 kv = s_k[j][lane];
                const float v_row = s_v[j][loc_row];
                const float decay = s_dec[j];
                const float beta = s_bet[j];

                s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
                float pred = fmaf(s.x, kv.x, fmaf(s.y, kv.y, fmaf(s.z, kv.z, s.w * kv.w)));
                pred = warp_sum(pred);
                const float delta = (v_row - pred) * beta;
                s.x = fmaf(delta, kv.x, s.x);
                s.y = fmaf(delta, kv.y, s.y);
                s.z = fmaf(delta, kv.z, s.z);
                s.w = fmaf(delta, kv.w, s.w);
                if (tree_mode != 0) {
                    const uint32_t fs = (((t < 8) ? fork_save_lo : fork_save_hi) >> ((t & 7) * 4)) & 0xFu;
                    if (fs == 0u) s_fork = s;
                    else if (fs == 1u) s_fork1 = s;
                    else if (fs == 2u) s_fork2 = s;
                    else if (fs == 3u) s_fork3 = s;
                } else if (t == split_parent) {
                    s_fork = s;
                }

                if (raw_out != nullptr) {
                    const float4 qv = s_q[j][lane];
                    float y = fmaf(s.x, qv.x, fmaf(s.y, qv.y, fmaf(s.z, qv.z, s.w * qv.w)));
                    y = warp_sum(y);
                    if (lane == 0) {
                        raw_out[static_cast<size_t>(t) * 4096u + hv * 128 + row] = y;
                    }
                }
            }
            __syncthreads();
        }
        reinterpret_cast<float4*>(S_dst)[lane] = s;
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_gdn_verify_8col(
    const float* qkv_norm,                 // [B, 8192] (post conv+silu+L2norm)
    const float* a_raw,                    // [B, 32]
    const float* b_raw,                    // [B, 32]
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    const float* ssm_in,                   // [32, 128, 128] optional snapshot source (nullptr -> ssm_state)
    float* ssm_state,                      // [32, 128, 128]
    float* __restrict__ raw_out,           // [B, 4096] or nullptr during rollback
    int B,
    const int* step_meta) {
    q4_gdn_verify_8col_impl<false>(qkv_norm, a_raw, b_raw, a_log, dt_bias, ssm_in, ssm_state, raw_out, B, step_meta);
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_front_gdn(
    const float* qkv_norm,                 // [B, 8192] (post conv+silu+L2norm)
    const float* a_raw,                    // [B, 32]
    const float* b_raw,                    // [B, 32]
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    const float* ssm_in,                   // [32, 128, 128] optional snapshot source (nullptr -> ssm_state)
    float* ssm_state,                      // [32, 128, 128]
    float* __restrict__ raw_out,           // [B, 4096] or nullptr during rollback
    int B,
    const int* step_meta) {
    q4_gdn_verify_8col_impl<true>(qkv_norm, a_raw, b_raw, a_log, dt_bias, ssm_in, ssm_state, raw_out, B, step_meta);
}

// =================================================================================================
// Phase 13 (Issue #531): Multi-Slot (`C = 2..=32`) Wide-Batch (`B = C * M <= 256`, `M <= 8`)
// `0-ULP` Speculative Verify & Batched Commit Kernels (`STACK: 0`, read-only verify state!).
// =================================================================================================

// M1. Read-only Multi-Slot PLE Gate + Conv1d Verify (`Grid = (4, C)`, `Block = 256`).
// Saves original `conv_hist4` in SMEM (`32 KiB`), runs `M` tokens sequentially (`0-ULP`),
// writes each token's new ring entry into `key_inout[(sl*M + t)*kQ4HcD]` for commit, and restores `conv_hist4`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_ms_ple_gate_conv_verify(
    float* __restrict__ hc_b,                 // [C * M, 4, 2048]
    float* __restrict__ key_inout,            // [C * M, 4, 2048] (in: key_raw, out: ring entry per tok)
    const float* __restrict__ val_b,          // [C * M, 2048]
    const uint16_t* __restrict__ norm_k,      // [4, 2048]
    const uint16_t* __restrict__ norm_q,      // [4, 2048]
    const uint16_t* __restrict__ norm_c,      // [4, 2048]
    const uint16_t* __restrict__ conv_w,      // [4, 2048, 4]
    const uint64_t* __restrict__ ch_ptrs,     // [32] conv_hist4 ptrs
    const int* __restrict__ slot_pos0,        // [C] start pos per slot
    int M,
    int zero_centered) {
    __shared__ float s_orig[4][kQ4D];         // 32,768 B (`2 CTAs/SM` inside 64 KiB carveout)
    const int s = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int off = s * kQ4D;
    float* ch = reinterpret_cast<float*>(ch_ptrs[sl]);
    const int pos0 = slot_pos0[sl];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = tid + i * 256;
        const int d = off + col;
        s_orig[0][col] = ch[0 * kQ4HcD + d];
        s_orig[1][col] = ch[1 * kQ4HcD + d];
        s_orig[2][col] = ch[2 * kQ4HcD + d];
        s_orig[3][col] = ch[3 * kQ4HcD + d];
    }
    __syncthreads();

    #pragma unroll 1
    for (int t = 0; t < M; ++t) {
        const size_t row = static_cast<size_t>(sl) * static_cast<size_t>(M) + static_cast<size_t>(t);
        const int pos = pos0 + t;
        q4_ple_gate_conv_body(
            hc_b + row * kQ4HcD,
            key_inout + row * kQ4HcD,
            val_b + row * kQ4D,
            norm_k, norm_q, norm_c, conv_w,
            ch, pos, zero_centered);
        __syncthreads();
        const int rslot = pos & 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = off + tid + i * 256;
            key_inout[row * kQ4HcD + d] = ch[rslot * kQ4HcD + d];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = tid + i * 256;
        const int d = off + col;
        ch[0 * kQ4HcD + d] = s_orig[0][col];
        ch[1 * kQ4HcD + d] = s_orig[1][col];
        ch[2 * kQ4HcD + d] = s_orig[2][col];
        ch[3 * kQ4HcD + d] = s_orig[3][col];
    }
}

// M2. Multi-Slot PLE Conv1d Commit (`Grid = (4, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_ple_gate_conv_commit(
    const float* __restrict__ key_saved,      // [C * M, 4, 2048]
    const uint64_t* __restrict__ ch_ptrs,     // [32] conv_hist4 ptrs
    const int* __restrict__ slot_pos0,        // [C]
    const int* __restrict__ commit_keeps,     // [C] in 1..=M
    int M) {
    const int s = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int off = s * kQ4D;
    float* ch = reinterpret_cast<float*>(ch_ptrs[sl]);
    const int pos0 = slot_pos0[sl];
    const int k_keep = commit_keeps[sl];
    const int t0 = (k_keep > 4) ? (k_keep - 4) : 0;
    for (int t = t0; t < k_keep; ++t) {
        const size_t row = static_cast<size_t>(sl) * static_cast<size_t>(M) + static_cast<size_t>(t);
        const int rslot = (pos0 + t) & 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = off + tid + i * 256;
            ch[rslot * kQ4HcD + d] = key_saved[row * kQ4HcD + d];
        }
    }
}

// M3. Read-only Multi-Slot GDN Conv1d + SiLU + L2-Norm Verify (`Grid = (64, C)`, `Block = 128`).
// Does NOT mutate `conv_state`; saves raw `qkv_in` and normalized `(K, V)` into layer snap for 1-launch commit.
extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_gdn_conv_norm_verify(
    const float* qkv_in,                      // [C * M, 8192] (upstream-written -> no __restrict__ for PDL)
    const uint16_t* __restrict__ conv_w,      // [8192, 4] BF16
    const uint64_t* __restrict__ cs_ptrs,     // [32] conv_state ptrs
    float* __restrict__ qkv_out,              // [C * M, 8192]
    float* __restrict__ qkv_raw_snap,         // [C * M, 8192]
    float* __restrict__ kv_norm_snap,         // [C * M, 6144] (K[2048] + V[4096])
    const int* __restrict__ slot_pos0,        // [C]
    int M) {
    __shared__ float s_norm[4];
    const int blk = static_cast<int>(blockIdx.x); // 0..15=Q, 16..31=K, 32..63=V
    const int sl = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);  // 0..127
    const int ch = blk * 128 + d;
    const int wb = ch * 4;
    const float* cs = reinterpret_cast<const float*>(cs_ptrs[sl]);
    const int sp = slot_pos0[sl];

    // Preload independent ring-state & conv weights before waiting on upstream qkv_in GEMM (SM120 PDL, #742).
    const float s0 = cs[0 * 8192 + ch];
    const float s1 = cs[1 * 8192 + ch];
    const float s2 = cs[2 * 8192 + ch];
    const float s3 = cs[3 * 8192 + ch];
    const int r1 = (sp + 1) & 3;
    const int r2 = (sp + 2) & 3;
    const int r3 = (sp + 3) & 3;
    float c0 = (r1 == 0) ? s0 : ((r1 == 1) ? s1 : ((r1 == 2) ? s2 : s3));
    float c1 = (r2 == 0) ? s0 : ((r2 == 1) ? s1 : ((r2 == 2) ? s2 : s3));
    float c2 = (r3 == 0) ? s0 : ((r3 == 1) ? s1 : ((r3 == 2) ? s2 : s3));

    const uint2 cw_u2 = *reinterpret_cast<const uint2*>(conv_w + wb);
    const float w0 = bf16_to_f32(static_cast<uint16_t>(cw_u2.x));
    const float w1 = bf16_to_f32(static_cast<uint16_t>(cw_u2.x >> 16));
    const float w2 = bf16_to_f32(static_cast<uint16_t>(cw_u2.y));
    const float w3 = bf16_to_f32(static_cast<uint16_t>(cw_u2.y >> 16));

    q4_pdl_wait();

    #pragma unroll 1
    for (int t = 0; t < M; ++t) {
        const size_t row = static_cast<size_t>(sl) * static_cast<size_t>(M) + static_cast<size_t>(t);
        const float x = qkv_in[row * 8192u + ch];
        qkv_raw_snap[row * 8192u + ch] = x;
        float v = silu_f32(c0 * w0 + c1 * w1 + c2 * w2 + x * w3);
        if (blk < 32) {
            const float n2 = warp_sum(v * v);
            if ((d & 31) == 0) s_norm[d >> 5] = n2;
            __syncthreads();
            float inv = ptx_rsqrt_nr((s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3]) + 1e-6f);
            if (blk < 16) inv *= 0.08838834764831845f;
            v *= inv;
            __syncthreads();
        }
        qkv_out[row * 8192u + ch] = v;
        if (blk >= 16) {
            kv_norm_snap[row * 6144u + (ch - 2048)] = v;
        }
        c0 = c1;
        c1 = c2;
        c2 = x;
    }
    q4_pdl_trigger();
}

// M4. Read-only Multi-Slot GDN 8-Col SSM Verify (`Grid = (64, C)`, `Block = 256`, `M <= 32`, `0-ULP`).
// 8x CTA-coarsened (2 CTAs per `(hv, sl)`, 8 tiles x 8 rows = 64 rows/CTA) with coalesced `s_q`, `s_k`, `s_v`
// SMEM preload (`10,304 B` SMEM -> `4 CTAs/SM`), `__ldcs` + next-tile prefetch on read-only `S_head`,
// SM120 PDL preload/trigger, and 32-lane warp-ballot 32-row extension (`#578`, `#742`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_gdn_verify_8col(
    const float* qkv_norm,                    // [C * M, 8192] (upstream-written -> no __restrict__ for PDL)
    const float* a_raw,                       // [C * M, 32]
    const float* b_raw,                       // [C * M, 32]
    const uint16_t* __restrict__ a_log,       // [32]
    const uint16_t* __restrict__ dt_bias,     // [32]
    const uint64_t* __restrict__ ss_ptrs,     // [32] ssm_state ptrs
    float* __restrict__ raw_out,              // [C * M, 4096]
    int M) {
    const int hv = static_cast<int>(blockIdx.x) >> 1;   // 0..31
    const int half = static_cast<int>(blockIdx.x) & 1;  // 0..1 (`64` rows/CTA)
    const int sl = static_cast<int>(blockIdx.y);        // 0..C-1
    const int hk = hv >> 1;                             // 0..15
    const int warp = static_cast<int>(threadIdx.x) >> 5;// 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;// 0..31

    // Preload independent SSM head pointer, decay params, and tile-0 streaming state before PDL wait (#742).
    const float* S_head = reinterpret_cast<const float*>(ss_ptrs[sl])
        + static_cast<size_t>(hv) * 128u * 128u;
    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float db = bf16_to_f32(dt_bias[hv]);
    const float4* S_tile0 = reinterpret_cast<const float4*>(
        S_head + static_cast<size_t>(half * 64 + warp) * 128u);
    float4 s_cur = __ldcs(S_tile0 + lane);

    __shared__ float4 s_q[8][32];
    __shared__ float4 s_k[8][32];
    __shared__ float s_v[8][64];
    __shared__ float s_dec[8];
    __shared__ float s_bet[8];

    const size_t base_row = static_cast<size_t>(sl) * static_cast<size_t>(M);
    q4_pdl_wait();

    if (M <= 8) {
        if (warp < M) {
            const float* base = qkv_norm + (base_row + warp) * 8192u;
            s_q[warp][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
            s_k[warp][lane] = reinterpret_cast<const float4*>(base + 2048 + hk * 128)[lane];
            if (lane < 16) {
                reinterpret_cast<float4*>(s_v[warp])[lane] =
                    reinterpret_cast<const float4*>(base + 4096u + hv * 128 + half * 64)[lane];
            }
        }
        if (warp == 0 && lane < M) {
            const size_t r = base_row + lane;
            const float sp = softplus_f32(a_raw[r * 32u + hv] + db);
            s_dec[lane] = ptx_exp(-al * sp);
            s_bet[lane] = sigmoid_f32(b_raw[r * 32u + hv]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tile = 0; tile < 4; ++tile) {
            const int loc0 = tile * 16 + warp;
            const int loc1 = loc0 + 8;
            const int row0 = half * 64 + loc0;
            const int row1 = half * 64 + loc1;
            float4 s0 = (tile == 0)
                ? s_cur
                : __ldcs(reinterpret_cast<const float4*>(S_head + static_cast<size_t>(row0) * 128u) + lane);
            float4 s1 = __ldcs(reinterpret_cast<const float4*>(S_head + static_cast<size_t>(row1) * 128u) + lane);
            #pragma unroll 1
            for (int j = 0; j < M; ++j) {
                const size_t r = base_row + j;
                const float4 kv = s_k[j][lane];
                const float v0 = s_v[j][loc0];
                const float v1 = s_v[j][loc1];
                const float decay = s_dec[j];
                const float beta = s_bet[j];

                s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
                s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
                float pred0 = fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w)));
                float pred1 = fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    pred0 += __shfl_xor_sync(0xffffffffu, pred0, off);
                    pred1 += __shfl_xor_sync(0xffffffffu, pred1, off);
                }
                const float d0 = (v0 - pred0) * beta;
                const float d1 = (v1 - pred1) * beta;
                s0.x = fmaf(d0, kv.x, s0.x); s0.y = fmaf(d0, kv.y, s0.y);
                s0.z = fmaf(d0, kv.z, s0.z); s0.w = fmaf(d0, kv.w, s0.w);
                s1.x = fmaf(d1, kv.x, s1.x); s1.y = fmaf(d1, kv.y, s1.y);
                s1.z = fmaf(d1, kv.z, s1.z); s1.w = fmaf(d1, kv.w, s1.w);

                const float4 qv = s_q[j][lane];
                float y0 = fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w)));
                float y1 = fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    y0 += __shfl_xor_sync(0xffffffffu, y0, off);
                    y1 += __shfl_xor_sync(0xffffffffu, y1, off);
                }
                if (lane == 0) {
                    raw_out[r * 4096u + hv * 128 + row0] = y0;
                    raw_out[r * 4096u + hv * 128 + row1] = y1;
                }
            }
        }
    } else {
        // 32-lane warp-ballot bounded 32-row extension (`8 < M <= 32`, reads `S_head` ONCE, `10,304 B` SMEM, `0-ULP`).
        const uint32_t m_mask = __ballot_sync(0xffffffffu, lane < M);
        const int m_clamped = __popc(m_mask);
        #pragma unroll 1
        for (int tile = 0; tile < 8; ++tile) {
            const int loc_row = tile * 8 + warp;
            const int row = half * 64 + loc_row;
            float4 s = s_cur;
            if (tile + 1 < 8) {
                const float4* S_next = reinterpret_cast<const float4*>(
                    S_head + static_cast<size_t>(half * 64 + (tile + 1) * 8 + warp) * 128u);
                s_cur = __ldcs(S_next + lane);
            }
            #pragma unroll 1
            for (int t0 = 0; t0 < m_clamped; t0 += 8) {
                const int chunk_m = (m_clamped - t0 < 8) ? (m_clamped - t0) : 8;
                if (warp < chunk_m) {
                    const float* base = qkv_norm + (base_row + t0 + warp) * 8192u;
                    s_q[warp][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
                    s_k[warp][lane] = reinterpret_cast<const float4*>(base + 2048 + hk * 128)[lane];
                    if (lane < 16) {
                        reinterpret_cast<float4*>(s_v[warp])[lane] =
                            reinterpret_cast<const float4*>(base + 4096u + hv * 128 + half * 64)[lane];
                    }
                }
                if (warp == 0 && lane < chunk_m) {
                    const size_t r = base_row + t0 + lane;
                    const float sp = softplus_f32(a_raw[r * 32u + hv] + db);
                    s_dec[lane] = ptx_exp(-al * sp);
                    s_bet[lane] = sigmoid_f32(b_raw[r * 32u + hv]);
                }
                __syncthreads();
                #pragma unroll 1
                for (int j = 0; j < chunk_m; ++j) {
                    const size_t r = base_row + t0 + j;
                    const float4 kv = s_k[j][lane];
                    const float v_row = s_v[j][loc_row];
                    const float decay = s_dec[j];
                    const float beta = s_bet[j];

                    s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
                    float pred = fmaf(s.x, kv.x, fmaf(s.y, kv.y, fmaf(s.z, kv.z, s.w * kv.w)));
                    pred = warp_sum(pred);
                    const float delta = (v_row - pred) * beta;
                    s.x = fmaf(delta, kv.x, s.x);
                    s.y = fmaf(delta, kv.y, s.y);
                    s.z = fmaf(delta, kv.z, s.z);
                    s.w = fmaf(delta, kv.w, s.w);

                    const float4 qv = s_q[j][lane];
                    float y = fmaf(s.x, qv.x, fmaf(s.y, qv.y, fmaf(s.z, qv.z, s.w * qv.w)));
                    y = warp_sum(y);
                    if (lane == 0) {
                        raw_out[r * 4096u + hv * 128 + row] = y;
                    }
                }
                __syncthreads();
            }
        }
    }
    q4_pdl_trigger();
}

// M5. All-30-Layer Multi-Slot GDN Conv State Commit in 1 Launch (`Grid = (64, C, 30)`, `Block = 128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_gdn_conv_commit_all(
    const float* __restrict__ qkv_raw_all,    // [30, B_stride, 8192]
    const uint64_t* __restrict__ d_slot_ptrs, // [121, 32] (GDN gi cs_ptrs at (1 + gi*2)*32)
    const int* __restrict__ slot_pos0,        // [C]
    const int* __restrict__ commit_keeps,     // [C] in 1..=M
    int M,
    int B_stride) {
    const int blk = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int gi = static_cast<int>(blockIdx.z);
    const int ch = blk * 128 + static_cast<int>(threadIdx.x);
    float* cs = reinterpret_cast<float*>(d_slot_ptrs[(1 + gi * 2) * 32 + sl]);
    const int pos0 = slot_pos0[sl];
    const int k_keep = commit_keeps[sl];
    const int t0 = (k_keep > 4) ? (k_keep - 4) : 0;
    const size_t layer_off = static_cast<size_t>(gi) * static_cast<size_t>(B_stride) * 8192u;
    const size_t base_row = static_cast<size_t>(sl) * static_cast<size_t>(M);
    for (int t = t0; t < k_keep; ++t) {
        const int rslot = (pos0 + t) & 3;
        cs[rslot * 8192 + ch] = qkv_raw_all[layer_off + (base_row + t) * 8192u + ch];
    }
}

// M6. All-30-Layer Multi-Slot GDN SSM Commit in 1 Launch (`Grid = (32, C, 30)`, `Block = 256`, `0-ULP`).
// 16x CTA-coarsened (1 CTA per `(hv, sl, gi)`, 16 tiles x 8 rows = 128 rows) with coalesced `s_k` + `s_v`
// SMEM preload once per head (`8.1 KiB` SMEM -> `4 CTAs/SM`, `0` inner-loop global loads, `#578`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_gdn_ssm_commit_all(
    const float* __restrict__ kv_norm_all,    // [30, B_stride, 6144]
    const float* __restrict__ a_all,          // [30, B_stride, 32]
    const float* __restrict__ b_all,          // [30, B_stride, 32]
    const uint64_t* __restrict__ gdn_meta_u64,// [60]: [0..30]=a_log ptrs, [30..60]=dt_bias ptrs
    const uint64_t* __restrict__ d_slot_ptrs, // [121, 32] (GDN gi ss_ptrs at (2 + gi*2)*32)
    const int* __restrict__ commit_keeps,     // [C] in 1..=M
    int M,
    int B_stride) {
    const int hv = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int gi = static_cast<int>(blockIdx.z);
    const int hk = hv >> 1;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int k_keep = commit_keeps[sl];
    float* S_head = reinterpret_cast<float*>(d_slot_ptrs[(2 + gi * 2) * 32 + sl])
        + static_cast<size_t>(hv) * 128u * 128u;

    const int n_gdn = static_cast<int>(gridDim.z);
    const uint16_t* a_log = reinterpret_cast<const uint16_t*>(gdn_meta_u64[gi]);
    const uint16_t* dt_bias = reinterpret_cast<const uint16_t*>(gdn_meta_u64[n_gdn + gi]);
    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float db = bf16_to_f32(dt_bias[hv]);

    __shared__ float4 s_k[8][32];
    __shared__ float s_v[8][128];
    __shared__ float s_dec[8];
    __shared__ float s_bet[8];

    const size_t kv_layer_off = static_cast<size_t>(gi) * static_cast<size_t>(B_stride) * 6144u;
    const size_t ab_layer_off = static_cast<size_t>(gi) * static_cast<size_t>(B_stride) * 32u;
    const size_t base_row = static_cast<size_t>(sl) * static_cast<size_t>(M);

    if (warp < k_keep) {
        const float* base = kv_norm_all + kv_layer_off + (base_row + warp) * 6144u;
        s_k[warp][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
        reinterpret_cast<float4*>(s_v[warp])[lane] =
            reinterpret_cast<const float4*>(base + 2048u + hv * 128)[lane];
    }
    if (warp == 0 && lane < k_keep) {
        const size_t r = base_row + lane;
        const float sp = softplus_f32(a_all[ab_layer_off + r * 32u + hv] + db);
        s_dec[lane] = ptx_exp(-al * sp);
        s_bet[lane] = sigmoid_f32(b_all[ab_layer_off + r * 32u + hv]);
    }
    __syncthreads();

    #pragma unroll 1
    for (int tile = 0; tile < 16; ++tile) {
        const int row = tile * 8 + warp;
        float* S_dst = S_head + static_cast<size_t>(row) * 128u;
        float4 s = reinterpret_cast<const float4*>(S_dst)[lane];
        #pragma unroll 1
        for (int j = 0; j < k_keep; ++j) {
            const float4 kv = s_k[j][lane];
            const float v_row = s_v[j][row];
            const float decay = s_dec[j];
            const float beta = s_bet[j];
            s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
            float pred = fmaf(s.x, kv.x, fmaf(s.y, kv.y, fmaf(s.z, kv.z, s.w * kv.w)));
            pred = warp_sum(pred);
            const float delta = (v_row - pred) * beta;
            s.x = fmaf(delta, kv.x, s.x);
            s.y = fmaf(delta, kv.y, s.y);
            s.z = fmaf(delta, kv.z, s.z);
            s.w = fmaf(delta, kv.w, s.w);
        }
        reinterpret_cast<float4*>(S_dst)[lane] = s;
    }
}

// M6b. Persistent-CTA Multi-Slot GDN SSM Commit (`Grid = (n_ctas, 1, 1)`, `Block = 256`, `0-ULP`).
// Runs on an auxiliary non-blocking `commit_stream` concurrently with DFlash 2 drafting on
// `compute_stream` (Issue #648). Bounding `gridDim.x` (e.g., 64-96 CTAs on a 110-SM Blackwell GPU)
// reserves SMs for DFlash 2 while executing the exact same per-`(gi, sl, hv)` floating-point
// sequence as `q4_ms_gdn_ssm_commit_all` (`0-ULP` bit-exact, `STACK: 0`, `LOCAL: 0`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_gdn_ssm_commit_all_persist(
    const float* __restrict__ kv_norm_all,    // [30, B_stride, 6144]
    const float* __restrict__ a_all,          // [30, B_stride, 32]
    const float* __restrict__ b_all,          // [30, B_stride, 32]
    const uint64_t* __restrict__ gdn_meta_u64,// [60]: [0..30]=a_log ptrs, [30..60]=dt_bias ptrs
    const uint64_t* __restrict__ d_slot_ptrs, // [121, 32] (GDN gi ss_ptrs at (2 + gi*2)*32)
    const int* __restrict__ commit_keeps,     // [C] in 1..=M
    int M,
    int B_stride,
    int C_raw) {
    const int n_gdn = ((C_raw >> 16) > 0) ? (C_raw >> 16) : 30;
    const int C = C_raw & 0xFFFF;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    __shared__ float4 s_k[8][32];
    __shared__ float s_v[8][128];
    __shared__ float s_dec[8];
    __shared__ float s_bet[8];

    const int total_tasks = n_gdn * C * 32;
    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int hv = task & 31;
        const int rem = task >> 5;
        const int sl = rem % C;
        const int gi = rem / C;
        const int hk = hv >> 1;

        const int k_keep = commit_keeps[sl];
        float* S_head = reinterpret_cast<float*>(d_slot_ptrs[(2 + gi * 2) * 32 + sl])
            + static_cast<size_t>(hv) * 128u * 128u;

        const uint16_t* a_log = reinterpret_cast<const uint16_t*>(gdn_meta_u64[gi]);
        const uint16_t* dt_bias = reinterpret_cast<const uint16_t*>(gdn_meta_u64[n_gdn + gi]);
        const float al = ptx_exp(bf16_to_f32(a_log[hv]));
        const float db = bf16_to_f32(dt_bias[hv]);

        const size_t kv_layer_off = static_cast<size_t>(gi) * static_cast<size_t>(B_stride) * 6144u;
        const size_t ab_layer_off = static_cast<size_t>(gi) * static_cast<size_t>(B_stride) * 32u;
        const size_t base_row = static_cast<size_t>(sl) * static_cast<size_t>(M);

        if (warp < k_keep) {
            const float* base = kv_norm_all + kv_layer_off + (base_row + warp) * 6144u;
            s_k[warp][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
            reinterpret_cast<float4*>(s_v[warp])[lane] =
                reinterpret_cast<const float4*>(base + 2048u + hv * 128)[lane];
        }
        if (warp == 0 && lane < k_keep) {
            const size_t r = base_row + lane;
            const float sp = softplus_f32(a_all[ab_layer_off + r * 32u + hv] + db);
            s_dec[lane] = ptx_exp(-al * sp);
            s_bet[lane] = sigmoid_f32(b_all[ab_layer_off + r * 32u + hv]);
        }
        __syncthreads();

        float4 s0_next = __ldcs(reinterpret_cast<const float4*>(S_head + static_cast<size_t>(warp) * 128u) + lane);
        float4 s1_next = __ldcs(reinterpret_cast<const float4*>(S_head + static_cast<size_t>(warp + 8) * 128u) + lane);
        #pragma unroll 1
        for (int tile = 0; tile < 8; ++tile) {
            const int row0 = tile * 16 + warp;
            const int row1 = row0 + 8;
            float4* S_dst0 = reinterpret_cast<float4*>(S_head + static_cast<size_t>(row0) * 128u) + lane;
            float4* S_dst1 = reinterpret_cast<float4*>(S_head + static_cast<size_t>(row1) * 128u) + lane;
            // 2-row interleaved cache-streaming (.cs) update with next-pair prefetch:
            // hides GDDR7 read latency behind k_keep FMA + interleaved warp_sum (`100% 0-ULP`, `#770`).
            float4 s0 = s0_next;
            float4 s1 = s1_next;
            if (tile + 1 < 8) {
                s0_next = __ldcs(reinterpret_cast<const float4*>(S_head + static_cast<size_t>(row0 + 16) * 128u) + lane);
                s1_next = __ldcs(reinterpret_cast<const float4*>(S_head + static_cast<size_t>(row1 + 16) * 128u) + lane);
            }
            #pragma unroll 1
            for (int j = 0; j < k_keep; ++j) {
                const float4 kv = s_k[j][lane];
                const float v0 = s_v[j][row0];
                const float v1 = s_v[j][row1];
                const float decay = s_dec[j];
                const float beta = s_bet[j];
                s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
                s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
                float pred0 = fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w)));
                float pred1 = fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    pred0 += __shfl_xor_sync(0xffffffffu, pred0, off);
                    pred1 += __shfl_xor_sync(0xffffffffu, pred1, off);
                }
                const float d0 = (v0 - pred0) * beta;
                const float d1 = (v1 - pred1) * beta;
                s0.x = fmaf(d0, kv.x, s0.x); s0.y = fmaf(d0, kv.y, s0.y);
                s0.z = fmaf(d0, kv.z, s0.z); s0.w = fmaf(d0, kv.w, s0.w);
                s1.x = fmaf(d1, kv.x, s1.x); s1.y = fmaf(d1, kv.y, s1.y);
                s1.z = fmaf(d1, kv.z, s1.z); s1.w = fmaf(d1, kv.w, s1.w);
            }
            __stcs(S_dst0, s0);
            __stcs(S_dst1, s1);
        }
        __syncthreads();
    }
}

// M7. Multi-Slot QSA Norm + RoPE + KV Write for `B = C * M` Verify Rows (`Grid = (18, C * M)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_norm_rope_kv_write_m(
    const float* __restrict__ q_proj_8192,
    const float* __restrict__ k_proj_512,
    const float* __restrict__ v_proj_512,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq32,
    float* __restrict__ q_out_4096,
    float* __restrict__ q_gate_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    const int* __restrict__ step_metas,       // [C * M, 2]
    int m_per_slot,
    int kv_int8,
    int zero_centered) {
    q4_pdl_wait();
    const int bt_i = static_cast<int>(blockIdx.y);
    const size_t bt = static_cast<size_t>(bt_i);
    const size_t sl = static_cast<size_t>(bt_i / m_per_slot);
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_norm_rope_kv_write_body(
        q_proj_8192 + bt * 8192u,
        k_proj_512 + bt * 512u,
        v_proj_512 + bt * 512u,
        q_norm_w, k_norm_w, inv_freq32,
        q_out_4096 + bt * 4096u,
        q_gate_4096 + bt * 4096u,
        reinterpret_cast<void*>(kc_ptrs[sl]),
        reinterpret_cast<void*>(vc_ptrs[sl]),
        reinterpret_cast<uint16_t*>(ks_ptrs[sl]),
        reinterpret_cast<uint16_t*>(vs_ptrs[sl]),
        pos,
        pos,
        kv_int8, zero_centered);
    q4_pdl_trigger();
}

// M8. Multi-Slot QSA Split-KV Decode Attention for `sub_b <= 32` Verify Rows (`Grid = (2, 32, sub_b)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_attn_decode_m(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,       // [C * M, 2]
    int row0,
    int m_per_slot,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) {
    q4_pdl_wait();
    const int local_bt_i = static_cast<int>(blockIdx.z);
    const int bt_i = row0 + local_bt_i;
    const size_t local_bt = static_cast<size_t>(local_bt_i);
    const size_t bt = static_cast<size_t>(bt_i);
    const size_t sl = static_cast<size_t>(bt_i / m_per_slot);
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_body(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[sl]),
        reinterpret_cast<const void*>(vc_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
        split_out + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1,
        0,
        pos,
        kv_int8,
        sel_blocks ? (sel_blocks + local_bt * 512u) : nullptr);
    q4_pdl_trigger();
}

// M8-2q. Multi-Slot Dense 2-Query Shared-KV Verify (`Grid = (2, 32, sub_b / 2)`, `Block = 256`, `#693` Track 1).
extern "C" __global__ void __launch_bounds__(256, 2) q4_ms_qsa_attn_verify_dense_2q(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,       // [C * M, 2]
    int row0,
    int m_per_slot,
    int kv_int8) {
    q4_pdl_wait();
    const int local_bt0_i = static_cast<int>(blockIdx.z) * 2;
    const int bt0_i = row0 + local_bt0_i;
    const size_t local_bt0 = static_cast<size_t>(local_bt0_i);
    const size_t local_bt1 = local_bt0 + 1u;
    const size_t bt0 = static_cast<size_t>(bt0_i);
    const size_t bt1 = bt0 + 1u;
    const size_t sl = static_cast<size_t>(bt0_i / m_per_slot);
    const int pos0 = step_metas[bt0 * 2 + 1];
    const int pos1 = step_metas[bt1 * 2 + 1];
    q4_qsa_attn_decode_dense_2q_body<false>(
        q_4096 + bt0 * 4096u,
        q_4096 + bt1 * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[sl]),
        reinterpret_cast<const void*>(vc_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
        split_out + local_bt0 * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + local_bt0 * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        split_out + local_bt1 * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + local_bt1 * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos0 + 1,
        pos1 + 1,
        kv_int8);
    q4_pdl_trigger();
}

// ============================================================================
// #870 — Tensor-Core Direct-Decode NVFP4 QSA (`HMMA.16816`, 4-Warp Zero-Barrier)
//        & Template-Specialized Split-KV Merge (`q4_qsa_attn_reduce_s32_*`)
// ============================================================================

__device__ __forceinline__ uint32_t q4_e2m1x2_to_f16x2_scaled(uint32_t byte_val, uint32_t sc_h2) {
    uint32_t h;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "}\n"
        : "=r"(h)
        : "r"(byte_val));
#else
    h = q4_pack_f16x2_hw(
        q4_e2m1_to_f32(byte_val & 0xFu),
        q4_e2m1_to_f32((byte_val >> 4) & 0xFu));
#endif
    return q4_mul_f16x2(h, sc_h2);
}

// 4-Warp (`Block = 128`, `11.07 KiB` SMEM -> `<= 64 KiB` carveout, `0` barriers in KV loop)
// Direct-Decode NVFP4 Tensor-Core Split-KV QSA Attention (`K * Q^T` + `V^T * P^T`, 16 keys/tile):
// - Eliminates 8x redundant per-Q-head E2M1 unpack & 16x per-token online softmax rescaling.
// - Row-independent split/tile schedule guarantees `C=1 == C=N` and `spec=0 == spec=K` `0-ULP`.
template <bool USE_PREFIX = false>
__device__ __forceinline__ void q4_qsa_attn_decode_nvfp4_tc_body(
    const float* __restrict__ q_4096,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    int seq_len,
    int skip_d,
    int fork_pos,
    int kv_flags,
    const int32_t* __restrict__ sel_blocks,
    int tree_base_pos = -1,
    uint32_t anc_lo = 0u,
    uint32_t anc_hi = 0u,
    const void* __restrict__ pk_cache = nullptr,
    const void* __restrict__ pv_cache = nullptr,
    const uint16_t* __restrict__ pk_scales = nullptr,
    const uint16_t* __restrict__ pv_scales = nullptr,
    int prefix_len = 0) {
    const int hkv = blockIdx.x;              // 0..1
    const int sp = blockIdx.y;               // 0..n_splits-1
    const int n_splits = static_cast<int>(gridDim.y);
    const int tid = threadIdx.x;             // 0..127
    const int warp = tid >> 5;               // 0..3
    const int lane = tid & 31;               // 0..31
    const int g = lane >> 2;                 // 0..7
    const int t = lane & 3;                  // 0..3
    const bool int_base2_max = (kv_flags & kQ4KvFlagIntBase2Max) != 0;

    const int n_blocks = seq_len >> 2;
    const bool use_sparse = (sel_blocks != nullptr) && (n_blocks > 512);
    const int eff_len = use_sparse ? (2048 + (seq_len & 3)) : seq_len;

    const int chunk = (eff_len + n_splits - 1) / n_splits;
    const int i_beg = sp * chunk;
    const int i_end = (i_beg + chunk < eff_len) ? (i_beg + chunk) : eff_len;

    if (i_beg >= i_end) {
        if (tid < 8) {
            const int hq = hkv * 8 + tid;
            split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] = -__int_as_float(0x7f800000);
            split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
        }
        return;
    }

    // Exact 0-ULP boundary fallback for short/dense rows (`!use_sparse`, e.g., mixed-length
    // multi-slot batches or a verify window straddling `seq_len = 2051 -> 2052`):
    // Each of the 4 warps executes 2 Q-heads using the identical FP32 SIMT formula as
    // `q4_qsa_attn_decode_body`, preserving bit-exact `Solo == DFlash2 == C=1..32` parity.
    if (!use_sparse) {
        const int grp_s = lane >> 2;
        const float scale_s = 0.0625f;
        #pragma unroll
        for (int h_pass = 0; h_pass < 2; ++h_pass) {
            const int hq = hkv * 8 + warp + h_pass * 4;
            float qv[8], acc[8];
            const float* q_ptr = q_4096 + hq * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[i] = q_ptr[lane * 8 + i];
                acc[i] = 0.0f;
            }
            float ms = -__int_as_float(0x7f800000);
            float ls = 0.0f;
            for (int it = i_beg; it < i_end; ++it) {
                const int raw_t = it;
                const int tok = (tree_base_pos >= 0 && raw_t >= tree_base_pos)
                    ? (tree_base_pos + static_cast<int>(
                        (((raw_t - tree_base_pos) < 8)
                            ? (anc_lo >> ((raw_t - tree_base_pos) * 4))
                            : (anc_hi >> ((raw_t - tree_base_pos - 8) * 4))) & 0xFu))
                    : ((skip_d > 0 && raw_t > fork_pos) ? (raw_t + skip_d) : raw_t);
                const size_t hs = static_cast<size_t>(tok) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (tok < prefix_len);
                const float ks = f16_to_f32((from_pfx ? pk_scales : k_scales)[hs * 8u + grp_s]);
                const float vs = f16_to_f32((from_pfx ? pv_scales : v_scales)[hs * 8u + grp_s]);
                const uint32_t kw = reinterpret_cast<const uint32_t*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane];
                const uint32_t vw = reinterpret_cast<const uint32_t*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane];
                float kf[8], vf[8];
                q4_e2m1x8_to_f32x8(kw, kf);
                float dot_raw = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot_raw = fmaf(qv[i], kf[i], dot_raw);
                }
                const float score = warp_sum(dot_raw * ks) * scale_s;
                float m_new, exp_old, exp_cur;
                if (int_base2_max) {
                    const float u = score * kQ4Log2E;
                    m_new = fmaxf(ms, q4_int_base2_ceil(u));
                    exp_old = q4_int_base2_rescale(ms, m_new);
                    exp_cur = ptx_exp2(u - m_new);
                } else {
                    m_new = fmaxf(ms, score);
                    exp_old = ptx_exp(ms - m_new);
                    exp_cur = ptx_exp(score - m_new);
                }
                const float wv = exp_cur * vs;
                q4_e2m1x8_to_f32x8(vw, vf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = fmaf(acc[i], exp_old, wv * vf[i]);
                }
                ls = fmaf(ls, exp_old, exp_cur);
                ms = m_new;
            }
            float* dst = split_out + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = acc[i];
            if (lane == 0) {
                split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] = ms;
                split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1] = ls;
            }
        }
        return;
    }

    // Total static SMEM: 9,472 + 4,128 + 1,088 + 256 + 256 = 15,200 B (14.84 KiB -> 4 CTAs/SM <= 64 KiB).
    union Q4TcNvfp4Smem {
        struct {
            uint32_t words[4][16][33];   // 8,448 B (odd stride 33 -> 0 bank conflicts)
            uint16_t scales[4][16][8];   // 1,024 B
            uint32_t s_q[8][129];        // 4,128 B (odd stride 129 -> 0 bank conflicts; frees 32 regs/lane!)
        } kv;                            // 13,600 B
        float merge_o[4][2][256];        // 8,192 B (fits strictly inside kv)
    };
    __shared__ Q4TcNvfp4Smem smem;
    __shared__ uint16_t s_p[4][8][17];   // 1,088 B
    __shared__ float s_ml[4][8][2];      //   256 B
    __shared__ int s_tok[4][16];         //   256 B

    // Cooperatively load & pack Q[hkv*8 + 0..7, 0..255] -> FP16x2 into SMEM (`4x` fewer Q loads, `-32` regs/lane).
    #pragma unroll
    for (int h_rel = 0; h_rel < 8; ++h_rel) {
        const float* q_row = q_4096 + (hkv * 8 + h_rel) * 256;
        smem.kv.s_q[h_rel][tid] = q4_pack_f16x2_hw(q_row[tid * 2], q_row[tid * 2 + 1]);
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) {
        o_acc[tm][0] = 0.0f;
        o_acc[tm][1] = 0.0f;
        o_acc[tm][2] = 0.0f;
        o_acc[tm][3] = 0.0f;
    }

    const float neg_inf = -__int_as_float(0x7f800000);
    float m0 = neg_inf, l0 = 0.0f;  // Q-head `2*t + 0`
    float m1 = neg_inf, l1 = 0.0f;  // Q-head `2*t + 1`

    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache);
    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache);
    const uint32_t* pk_u32 = reinterpret_cast<const uint32_t*>(pk_cache);
    const uint32_t* pv_u32 = reinterpret_cast<const uint32_t*>(pv_cache);

    // Each warp sweeps 16-key tiles independently with stride 64 (0 `__syncthreads()` in loop!).
    for (int tile_beg = i_beg + warp * 16; tile_beg < i_end; tile_beg += 64) {
        // 1) Resolve 16 physical token indices & stage raw NVFP4 K (`144 B/key`) into warp SMEM.
        if (lane < 16) {
            const int it = tile_beg + lane;
            int tok = -1;
            if (it < i_end) {
                const int raw_t = use_sparse
                    ? ((it < 2048) ? (sel_blocks[it >> 2] * 4 + (it & 3)) : ((n_blocks << 2) + (it - 2048)))
                    : it;
                tok = (tree_base_pos >= 0 && raw_t >= tree_base_pos)
                    ? (tree_base_pos + static_cast<int>(
                        (((raw_t - tree_base_pos) < 8)
                            ? (anc_lo >> ((raw_t - tree_base_pos) * 4))
                            : (anc_hi >> ((raw_t - tree_base_pos - 8) * 4))) & 0xFu))
                    : ((skip_d > 0 && raw_t > fork_pos) ? (raw_t + skip_d) : raw_t);
            }
            s_tok[warp][lane] = tok;
        }
        __syncwarp();

        #pragma unroll 2
        for (int ki = 0; ki < 16; ++ki) {
            const int tok = s_tok[warp][ki];
            if (tok >= 0) {
                const size_t hs = static_cast<size_t>(tok) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (tok < prefix_len);
                smem.kv.words[warp][ki][lane] = (from_pfx ? pk_u32 : k_u32)[hs * 32u + lane];
                if (lane < 8) {
                    smem.kv.scales[warp][ki][lane] = (from_pfx ? pk_scales : k_scales)[hs * 8u + lane];
                }
            } else {
                smem.kv.words[warp][ki][lane] = 0u;
                if (lane < 8) {
                    smem.kv.scales[warp][ki][lane] = 0u;
                }
            }
        }
        __syncwarp();

        // 2) Stage 1 Tensor Core MMA: `S[16, 8] = K[16, 256] * Q^T[256, 8]` (16x `m16n8k16`).
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const uint32_t byte_shift = static_cast<uint32_t>(t * 8);
        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            uint32_t sc_lo = static_cast<uint32_t>(smem.kv.scales[warp][g][grp]);
            sc_lo |= (sc_lo << 16);
            uint32_t sc_hi = static_cast<uint32_t>(smem.kv.scales[warp][g + 8][grp]);
            sc_hi |= (sc_hi << 16);

            // ks = 2*grp (dims [32*grp .. 32*grp + 15])
            const uint32_t qb0_0 = smem.kv.s_q[g][grp * 16 + t];
            const uint32_t qb1_0 = smem.kv.s_q[g][grp * 16 + 4 + t];
            const uint32_t a0_0 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g][grp * 4 + 0] >> byte_shift, sc_lo);
            const uint32_t a1_0 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g + 8][grp * 4 + 0] >> byte_shift, sc_hi);
            const uint32_t a2_0 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g][grp * 4 + 1] >> byte_shift, sc_lo);
            const uint32_t a3_0 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g + 8][grp * 4 + 1] >> byte_shift, sc_hi);
            q4_mma_m16n8k16_f16(s0, s1, s2, s3, a0_0, a1_0, a2_0, a3_0, qb0_0, qb1_0);

            // ks = 2*grp + 1 (dims [32*grp + 16 .. 32*grp + 31])
            const uint32_t qb0_1 = smem.kv.s_q[g][grp * 16 + 8 + t];
            const uint32_t qb1_1 = smem.kv.s_q[g][grp * 16 + 12 + t];
            const uint32_t a0_1 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g][grp * 4 + 2] >> byte_shift, sc_lo);
            const uint32_t a1_1 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g + 8][grp * 4 + 2] >> byte_shift, sc_hi);
            const uint32_t a2_1 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g][grp * 4 + 3] >> byte_shift, sc_lo);
            const uint32_t a3_1 = q4_e2m1x2_to_f16x2_scaled(smem.kv.words[warp][g + 8][grp * 4 + 3] >> byte_shift, sc_hi);
            q4_mma_m16n8k16_f16(s0, s1, s2, s3, a0_1, a1_1, a2_1, a3_1, qb0_1, qb1_1);
        }

        s0 *= 0.0625f; s1 *= 0.0625f; s2 *= 0.0625f; s3 *= 0.0625f;
        const bool valid_lo = (tile_beg + g) < i_end;
        const bool valid_hi = (tile_beg + g + 8) < i_end;
        if (!valid_lo) { s0 = neg_inf; s1 = neg_inf; }
        if (!valid_hi) { s2 = neg_inf; s3 = neg_inf; }

        // 3) 16-Key Tile Online Softmax (3-step warp xor reduction per Q-head, 16x fewer exp/rescales).
        float tmax0 = fmaxf(s0, s2);
        float tmax1 = fmaxf(s1, s3);
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 4));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 8));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 16));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 4));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 8));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 16));

        float m_new0, eo0, p0, p2;
        float m_new1, eo1, p1, p3;
        if (int_base2_max) {
            const float tmax0_b2 = (tmax0 > -1e30f) ? q4_int_base2_ceil(tmax0 * kQ4Log2E) : neg_inf;
            const float tmax1_b2 = (tmax1 > -1e30f) ? q4_int_base2_ceil(tmax1 * kQ4Log2E) : neg_inf;
            m_new0 = fmaxf(m0, tmax0_b2);
            m_new1 = fmaxf(m1, tmax1_b2);
            eo0 = (m0 > -1e30f) ? q4_int_base2_rescale(m0, m_new0) : 0.0f;
            eo1 = (m1 > -1e30f) ? q4_int_base2_rescale(m1, m_new1) : 0.0f;
            p0 = valid_lo ? ptx_exp2(s0 * kQ4Log2E - m_new0) : 0.0f;
            p2 = valid_hi ? ptx_exp2(s2 * kQ4Log2E - m_new0) : 0.0f;
            p1 = valid_lo ? ptx_exp2(s1 * kQ4Log2E - m_new1) : 0.0f;
            p3 = valid_hi ? ptx_exp2(s3 * kQ4Log2E - m_new1) : 0.0f;
        } else {
            m_new0 = fmaxf(m0, tmax0);
            m_new1 = fmaxf(m1, tmax1);
            eo0 = (m0 > -1e30f) ? ptx_exp(m0 - m_new0) : 0.0f;
            eo1 = (m1 > -1e30f) ? ptx_exp(m1 - m_new1) : 0.0f;
            p0 = valid_lo ? ptx_exp(s0 - m_new0) : 0.0f;
            p2 = valid_hi ? ptx_exp(s2 - m_new0) : 0.0f;
            p1 = valid_lo ? ptx_exp(s1 - m_new1) : 0.0f;
            p3 = valid_hi ? ptx_exp(s3 - m_new1) : 0.0f;
        }

        float tsum0 = p0 + p2;
        float tsum1 = p1 + p3;
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 4);
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 8);
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 16);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 4);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 8);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 16);
        l0 = fmaf(l0, eo0, tsum0);
        l1 = fmaf(l1, eo1, tsum1);
        m0 = m_new0;
        m1 = m_new1;

        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            o_acc[tm][0] *= eo0;
            o_acc[tm][1] *= eo1;
            o_acc[tm][2] *= eo0;
            o_acc[tm][3] *= eo1;
        }

        s_p[warp][2 * t + 0][g]     = f32_to_f16(p0);
        s_p[warp][2 * t + 1][g]     = f32_to_f16(p1);
        s_p[warp][2 * t + 0][g + 8] = f32_to_f16(p2);
        s_p[warp][2 * t + 1][g + 8] = f32_to_f16(p3);
        __syncwarp();

        const uint32_t p_b0 = static_cast<uint32_t>(s_p[warp][g][2 * t])
            | (static_cast<uint32_t>(s_p[warp][g][2 * t + 1]) << 16);
        const uint32_t p_b1 = static_cast<uint32_t>(s_p[warp][g][2 * t + 8])
            | (static_cast<uint32_t>(s_p[warp][g][2 * t + 9]) << 16);

        // 4) Stage raw NVFP4 V (`144 B/key`) into the same warp SMEM buffer.
        #pragma unroll 2
        for (int ki = 0; ki < 16; ++ki) {
            const int tok = s_tok[warp][ki];
            if (tok >= 0) {
                const size_t hs = static_cast<size_t>(tok) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (tok < prefix_len);
                smem.kv.words[warp][ki][lane] = (from_pfx ? pv_u32 : v_u32)[hs * 32u + lane];
                if (lane < 8) {
                    smem.kv.scales[warp][ki][lane] = (from_pfx ? pv_scales : v_scales)[hs * 8u + lane];
                }
            } else {
                smem.kv.words[warp][ki][lane] = 0u;
                if (lane < 8) {
                    smem.kv.scales[warp][ki][lane] = 0u;
                }
            }
        }
        __syncwarp();

        // 5) Stage 2 Tensor Core MMA: `O^T[256, 8] += V^T[256, 16] * P^T[16, 8]` (16x `m16n8k16`).
        const uint32_t nib_shift = static_cast<uint32_t>(g * 4);
        const int k0 = 2 * t;
        const int k1 = 2 * t + 1;
        const int k2 = 2 * t + 8;
        const int k3 = 2 * t + 9;
        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const uint32_t sc01 = static_cast<uint32_t>(smem.kv.scales[warp][k0][grp])
                | (static_cast<uint32_t>(smem.kv.scales[warp][k1][grp]) << 16);
            const uint32_t sc23 = static_cast<uint32_t>(smem.kv.scales[warp][k2][grp])
                | (static_cast<uint32_t>(smem.kv.scales[warp][k3][grp]) << 16);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int tm = grp * 2 + sub;
                const int w_lo = tm * 2;
                const int w_hi = tm * 2 + 1;

                const uint32_t b0_lo = ((smem.kv.words[warp][k0][w_lo] >> nib_shift) & 0xFu)
                    | (((smem.kv.words[warp][k1][w_lo] >> nib_shift) & 0xFu) << 4);
                const uint32_t b1_hi = ((smem.kv.words[warp][k0][w_hi] >> nib_shift) & 0xFu)
                    | (((smem.kv.words[warp][k1][w_hi] >> nib_shift) & 0xFu) << 4);
                const uint32_t b2_lo = ((smem.kv.words[warp][k2][w_lo] >> nib_shift) & 0xFu)
                    | (((smem.kv.words[warp][k3][w_lo] >> nib_shift) & 0xFu) << 4);
                const uint32_t b3_hi = ((smem.kv.words[warp][k2][w_hi] >> nib_shift) & 0xFu)
                    | (((smem.kv.words[warp][k3][w_hi] >> nib_shift) & 0xFu) << 4);

                const uint32_t a0 = q4_e2m1x2_to_f16x2_scaled(b0_lo, sc01);
                const uint32_t a1 = q4_e2m1x2_to_f16x2_scaled(b1_hi, sc01);
                const uint32_t a2 = q4_e2m1x2_to_f16x2_scaled(b2_lo, sc23);
                const uint32_t a3 = q4_e2m1x2_to_f16x2_scaled(b3_hi, sc23);
                q4_mma_m16n8k16_f16(
                    o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3],
                    a0, a1, a2, a3, p_b0, p_b1);
            }
        }
        __syncwarp();
    }

    // 6) Final 4-Warp Cooperative Merge into `split_out` / `split_ml` (4 passes x 2 heads, 0 extra SMEM).
    if (g == 0) {
        s_ml[warp][2 * t + 0][0] = m0;
        s_ml[warp][2 * t + 0][1] = l0;
        s_ml[warp][2 * t + 1][0] = m1;
        s_ml[warp][2 * t + 1][1] = l1;
    }
    __syncthreads();

    #pragma unroll
    for (int hp = 0; hp < 4; ++hp) {
        if (t == hp) {
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                smem.merge_o[warp][0][tm * 16 + g]     = o_acc[tm][0];
                smem.merge_o[warp][1][tm * 16 + g]     = o_acc[tm][1];
                smem.merge_o[warp][0][tm * 16 + g + 8] = o_acc[tm][2];
                smem.merge_o[warp][1][tm * 16 + g + 8] = o_acc[tm][3];
            }
        }
        __syncthreads();

        // All 128 threads merge 2 Q-heads (`2*hp` by warps 0..1, `2*hp+1` by warps 2..3; 4 dims/thread).
        const int h_sub = warp >> 1;      // 0 or 1
        const int h_rel = hp * 2 + h_sub; // 0..7
        const int hq = hkv * 8 + h_rel;
        const int d_base = ((warp & 1) * 128) + lane * 4;

        float m_tot = neg_inf;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_ml[w][h_rel][1] > 0.0f) {
                m_tot = fmaxf(m_tot, s_ml[w][h_rel][0]);
            }
        }
        float ew[4];
        float l_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = s_ml[w][h_rel][1];
            if (lw > 0.0f) {
                const float mw = s_ml[w][h_rel][0];
                ew[w] = int_base2_max ? q4_int_base2_rescale(mw, m_tot) : ptx_exp(mw - m_tot);
                l_tot = fmaf(ew[w], lw, l_tot);
            } else {
                ew[w] = 0.0f;
            }
        }

        float* dst = split_out + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = d_base + i;
            float v = 0.0f;
            v = fmaf(ew[0], smem.merge_o[0][h_sub][d], v);
            v = fmaf(ew[1], smem.merge_o[1][h_sub][d], v);
            v = fmaf(ew[2], smem.merge_o[2][h_sub][d], v);
            v = fmaf(ew[3], smem.merge_o[3][h_sub][d], v);
            dst[d] = v;
        }
        if ((warp & 1) == 0 && lane == 0) {
            split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] = m_tot;
            split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1] = l_tot;
        }
        if (hp < 3) {
            __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_qsa_attn_decode_nvfp4_tc(
    const float* __restrict__ q_4096,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_meta,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) {
    q4_pdl_wait();
    const size_t bt = blockIdx.z;
    const int base_pos = step_meta[1];
    const int rope_pos = step_meta[bt * 2 + 1];
    const int phys_pos = base_pos + static_cast<int>(bt);
    const int skip_d = phys_pos - rope_pos;
    const int tree_mode = (gridDim.z > 1u) ? step_meta[36] : 0;
    const int fork_pos = (tree_mode == 0 && skip_d > 0) ? (base_pos + step_meta[32]) : phys_pos;
    const int tree_base_pos = (tree_mode != 0) ? base_pos : -1;
    const uint32_t anc_lo = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[53 + bt]) : 0u;
    const uint32_t anc_hi = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[69 + bt]) : 0u;
    q4_qsa_attn_decode_nvfp4_tc_body(
        q_4096 + bt * 4096u,
        k_cache, v_cache, k_scales, v_scales,
        split_out + bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        rope_pos + 1,
        skip_d,
        fork_pos,
        kv_int8,
        sel_blocks ? (sel_blocks + bt * 512u) : nullptr,
        tree_base_pos,
        anc_lo,
        anc_hi);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_qsa_attn_decode_nvfp4_tc(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) {
    q4_pdl_wait();
    const size_t bt = blockIdx.z;
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_nvfp4_tc_body(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[bt]),
        reinterpret_cast<const void*>(vc_ptrs[bt]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[bt]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[bt]),
        split_out + bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1,
        0,
        pos,
        kv_int8,
        sel_blocks ? (sel_blocks + bt * 512u) : nullptr);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_qsa_attn_decode_m_nvfp4_tc(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int row0,
    int m_per_slot,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) {
    q4_pdl_wait();
    const int local_bt_i = static_cast<int>(blockIdx.z);
    const int bt_i = row0 + local_bt_i;
    const size_t local_bt = static_cast<size_t>(local_bt_i);
    const size_t bt = static_cast<size_t>(bt_i);
    const size_t sl = static_cast<size_t>(bt_i / m_per_slot);
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_nvfp4_tc_body(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[sl]),
        reinterpret_cast<const void*>(vc_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
        split_out + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1,
        0,
        pos,
        kv_int8,
        sel_blocks ? (sel_blocks + local_bt * 512u) : nullptr);
    q4_pdl_trigger();
}

// Template-specialized 32-split Flash-Decoding QSA Reduce (`#870`):
// Compile-time `FUSE_I8` & `N_SPLITS=32` eliminates runtime branching and unrolls split loops.
template <bool FUSE_I8>
__device__ __forceinline__ void q4_qsa_attn_reduce_s32_body(
    const float* __restrict__ split_out,
    const float* __restrict__ split_ml,
    const float* __restrict__ q_gate_4096,
    float* __restrict__ out_4096,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc,
    int flags) {
    q4_pdl_wait();
    const size_t bt = blockIdx.y;
    split_out   += bt * (kQ4QsaSplits * kQ4QsaNQ * 256u);
    split_ml    += bt * (kQ4QsaSplits * kQ4QsaNQ * 2u);
    q_gate_4096 += bt * 4096u;
    out_4096    += bt * 4096u;
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    const bool int_base2_max = (flags & 1) != 0;

    float m_max = -__int_as_float(0x7f800000);
    #pragma unroll 8
    for (int sp = 0; sp < kQ4QsaSplits; ++sp) {
        const float l = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1];
        if (l > 0.0f) m_max = fmaxf(m_max, split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0]);
    }
    float acc = 0.0f, l_tot = 0.0f;
    #pragma unroll 8
    for (int sp = 0; sp < kQ4QsaSplits; ++sp) {
        const float l = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1];
        if (l > 0.0f) {
            const float m_sp = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0];
            const float w = int_base2_max ? q4_int_base2_rescale(m_sp, m_max) : ptx_exp(m_sp - m_max);
            acc = fmaf(w, split_out[(static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256 + d], acc);
            l_tot = fmaf(w, l, l_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? ptx_rcp_nr(l_tot) : 0.0f;
    const float yv = (acc * inv_l) * q_gate_4096[hq * 256 + d];
    out_4096[hq * 256 + d] = yv;
    if constexpr (FUSE_I8) {
        __shared__ float s_y[256];
        s_y[d] = yv;
        __syncthreads();
        const int warp = d >> 5;
        const int lane = d & 31;
        if (warp < 2) {
            const float4 xv = reinterpret_cast<const float4*>(s_y + warp * 128)[lane];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            const size_t cb = static_cast<size_t>(hq * 2 + warp);
            if (lane == 0) out_xsc[bt * 32u + cb] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            out_xq[bt * 1024u + cb * 32u + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_reduce_s32_f32(
    const float* __restrict__ split_out,
    const float* __restrict__ split_ml,
    const float* __restrict__ q_gate_4096,
    float* __restrict__ out_4096,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc,
    int flags) {
    q4_qsa_attn_reduce_s32_body<false>(split_out, split_ml, q_gate_4096, out_4096, out_xq, out_xsc, flags);
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_reduce_s32_i8(
    const float* __restrict__ split_out,
    const float* __restrict__ split_ml,
    const float* __restrict__ q_gate_4096,
    float* __restrict__ out_4096,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc,
    int flags) {
    q4_qsa_attn_reduce_s32_body<true>(split_out, split_ml, q_gate_4096, out_4096, out_xq, out_xsc, flags);
}

// ============================================================================
// #770 — Zero-Copy Read-Only Shared-Prefix Multi-Slot QSA (`pc=6`, `100% 0-ULP`)
//        + 4-Query Shared-KV Dense Verify (`2x` fewer KV loads & unpacks vs `2q`)
// ============================================================================

template <bool USE_PREFIX>
__device__ __forceinline__ void q4_qsa_attn_decode_dense_4q_body(
    const float* __restrict__ q0_4096,
    const float* __restrict__ q1_4096,
    const float* __restrict__ q2_4096,
    const float* __restrict__ q3_4096,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len,
    float* __restrict__ split_out0,
    float* __restrict__ split_ml0,
    float* __restrict__ split_out1,
    float* __restrict__ split_ml1,
    float* __restrict__ split_out2,
    float* __restrict__ split_ml2,
    float* __restrict__ split_out3,
    float* __restrict__ split_ml3,
    int seq_len0,
    int seq_len1,
    int seq_len2,
    int seq_len3,
    int kv_int8) {
    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + warp;

    const int chunk0 = (seq_len0 + 31) >> 5;
    const int chunk3 = (seq_len3 + 31) >> 5;
    if (chunk0 != chunk3) {
        q4_qsa_attn_decode_body<USE_PREFIX>(
            q0_4096, k_cache, v_cache, k_scales, v_scales,
            split_out0, split_ml0, seq_len0, 0, seq_len0 - 1, kv_int8, nullptr,
            -1, 0u, 0u, pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
        q4_qsa_attn_decode_body<USE_PREFIX>(
            q1_4096, k_cache, v_cache, k_scales, v_scales,
            split_out1, split_ml1, seq_len1, 0, seq_len1 - 1, kv_int8, nullptr,
            -1, 0u, 0u, pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
        q4_qsa_attn_decode_body<USE_PREFIX>(
            q2_4096, k_cache, v_cache, k_scales, v_scales,
            split_out2, split_ml2, seq_len2, 0, seq_len2 - 1, kv_int8, nullptr,
            -1, 0u, 0u, pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
        q4_qsa_attn_decode_body<USE_PREFIX>(
            q3_4096, k_cache, v_cache, k_scales, v_scales,
            split_out3, split_ml3, seq_len3, 0, seq_len3 - 1, kv_int8, nullptr,
            -1, 0u, 0u, pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
        return;
    }

    const int chunk = chunk3;
    const int i_beg = sp * chunk;
    const int i_end3 = (i_beg + chunk < seq_len3) ? (i_beg + chunk) : seq_len3;
    const int i_end2 = (i_end3 < seq_len2) ? i_end3 : seq_len2;
    const int i_end1 = (i_end3 < seq_len1) ? i_end3 : seq_len1;
    const int i_end0 = (i_end3 < seq_len0) ? i_end3 : seq_len0;

    if (i_beg >= i_end3) {
        if (lane == 0) {
            const float ni = -__int_as_float(0x7f800000);
            split_ml0[(sp * kQ4QsaNQ + hq) * 2 + 0] = ni; split_ml0[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
            split_ml1[(sp * kQ4QsaNQ + hq) * 2 + 0] = ni; split_ml1[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
            split_ml2[(sp * kQ4QsaNQ + hq) * 2 + 0] = ni; split_ml2[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
            split_ml3[(sp * kQ4QsaNQ + hq) * 2 + 0] = ni; split_ml3[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
        }
        return;
    }

    float qv0[8], qv1[8], qv2[8], qv3[8];
    float acc0[8], acc1[8], acc2[8], acc3[8];
    const float4* qp0 = reinterpret_cast<const float4*>(q0_4096 + hq * 256 + lane * 8);
    const float4* qp1 = reinterpret_cast<const float4*>(q1_4096 + hq * 256 + lane * 8);
    const float4* qp2 = reinterpret_cast<const float4*>(q2_4096 + hq * 256 + lane * 8);
    const float4* qp3 = reinterpret_cast<const float4*>(q3_4096 + hq * 256 + lane * 8);
    {
        const float4 a0 = qp0[0], b0 = qp0[1];
        const float4 a1 = qp1[0], b1 = qp1[1];
        const float4 a2 = qp2[0], b2 = qp2[1];
        const float4 a3 = qp3[0], b3 = qp3[1];
        qv0[0]=a0.x; qv0[1]=a0.y; qv0[2]=a0.z; qv0[3]=a0.w; qv0[4]=b0.x; qv0[5]=b0.y; qv0[6]=b0.z; qv0[7]=b0.w;
        qv1[0]=a1.x; qv1[1]=a1.y; qv1[2]=a1.z; qv1[3]=a1.w; qv1[4]=b1.x; qv1[5]=b1.y; qv1[6]=b1.z; qv1[7]=b1.w;
        qv2[0]=a2.x; qv2[1]=a2.y; qv2[2]=a2.z; qv2[3]=a2.w; qv2[4]=b2.x; qv2[5]=b2.y; qv2[6]=b2.z; qv2[7]=b2.w;
        qv3[0]=a3.x; qv3[1]=a3.y; qv3[2]=a3.z; qv3[3]=a3.w; qv3[4]=b3.x; qv3[5]=b3.y; qv3[6]=b3.z; qv3[7]=b3.w;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = 0.0f; acc1[i] = 0.0f; acc2[i] = 0.0f; acc3[i] = 0.0f;
    }

    const float neg_inf = -__int_as_float(0x7f800000);
    float m0 = neg_inf, l0 = 0.0f;
    float m1 = neg_inf, l1 = 0.0f;
    float m2 = neg_inf, l2 = 0.0f;
    float m3 = neg_inf, l3 = 0.0f;
    const float scale = 0.0625f;
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    kv_int8 &= 0xFF;

    auto update_q = [&](const float qv[8], float acc[8], float& mq, float& lq,
                        const float kf[8], const float vf[8], float ks_mul, float vs_mul) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], kf[i], dot);
        const float s = warp_sum(dot * ks_mul) * scale;
        float mn, eo, ec;
        if (int_base2_max) {
            const float u = s * kQ4Log2E;
            mn = fmaxf(mq, q4_int_base2_ceil(u));
            eo = q4_int_base2_rescale(mq, mn);
            ec = ptx_exp2(u - mn);
        } else {
            mn = fmaxf(mq, s);
            eo = ptx_exp(mq - mn);
            ec = ptx_exp(s - mn);
        }
        const float wv = ec * vs_mul;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], eo, wv * vf[i]);
        lq = fmaf(lq, eo, ec);
        mq = mn;
    };

    auto sweep_range = [&](int t_beg, int t_end,
                           const void* kc, const void* vc,
                           const uint16_t* ksc, const uint16_t* vsc,
                           bool all_unmasked) {
        if (kv_int8 == 2) {
            const int grp = lane >> 2;
            if (all_unmasked) {
                for (int t = t_beg; t < t_end; ++t) {
                    const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                    const float ks = f16_to_f32(ksc[hs * 8u + grp]);
                    const float vs = f16_to_f32(vsc[hs * 8u + grp]);
                    const uint32_t kw = reinterpret_cast<const uint32_t*>(kc)[hs * 32u + lane];
                    const uint32_t vw = reinterpret_cast<const uint32_t*>(vc)[hs * 32u + lane];
                    float kf[8], vf[8];
                    q4_e2m1x8_to_f32x8(kw, kf);
                    q4_e2m1x8_to_f32x8(vw, vf);
                    update_q(qv0, acc0, m0, l0, kf, vf, ks, vs);
                    update_q(qv1, acc1, m1, l1, kf, vf, ks, vs);
                    update_q(qv2, acc2, m2, l2, kf, vf, ks, vs);
                    update_q(qv3, acc3, m3, l3, kf, vf, ks, vs);
                }
            } else {
                for (int t = t_beg; t < t_end; ++t) {
                    const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                    const float ks = f16_to_f32(ksc[hs * 8u + grp]);
                    const float vs = f16_to_f32(vsc[hs * 8u + grp]);
                    const uint32_t kw = reinterpret_cast<const uint32_t*>(kc)[hs * 32u + lane];
                    const uint32_t vw = reinterpret_cast<const uint32_t*>(vc)[hs * 32u + lane];
                    float kf[8], vf[8];
                    q4_e2m1x8_to_f32x8(kw, kf);
                    q4_e2m1x8_to_f32x8(vw, vf);
                    if (t < i_end0) update_q(qv0, acc0, m0, l0, kf, vf, ks, vs);
                    if (t < i_end1) update_q(qv1, acc1, m1, l1, kf, vf, ks, vs);
                    if (t < i_end2) update_q(qv2, acc2, m2, l2, kf, vf, ks, vs);
                    update_q(qv3, acc3, m3, l3, kf, vf, ks, vs);
                }
            }
        } else if (kv_int8 == 1) {
            if (all_unmasked) {
                for (int t = t_beg; t < t_end; ++t) {
                    const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                    const float ks = f16_to_f32(ksc[hs]);
                    const float vs = f16_to_f32(vsc[hs]);
                    const uint2 kw2 = reinterpret_cast<const uint2*>(kc)[hs * 32u + lane];
                    const uint2 vw2 = reinterpret_cast<const uint2*>(vc)[hs * 32u + lane];
                    const float kf[8] = {
                        static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.x >> 24) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.y >> 24) & 0xFFu)) * ks
                    };
                    const float vf[8] = {
                        static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.x >> 24) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.y >> 24) & 0xFFu)) * vs
                    };
                    update_q(qv0, acc0, m0, l0, kf, vf, 1.0f, 1.0f);
                    update_q(qv1, acc1, m1, l1, kf, vf, 1.0f, 1.0f);
                    update_q(qv2, acc2, m2, l2, kf, vf, 1.0f, 1.0f);
                    update_q(qv3, acc3, m3, l3, kf, vf, 1.0f, 1.0f);
                }
            } else {
                for (int t = t_beg; t < t_end; ++t) {
                    const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                    const float ks = f16_to_f32(ksc[hs]);
                    const float vs = f16_to_f32(vsc[hs]);
                    const uint2 kw2 = reinterpret_cast<const uint2*>(kc)[hs * 32u + lane];
                    const uint2 vw2 = reinterpret_cast<const uint2*>(vc)[hs * 32u + lane];
                    const float kf[8] = {
                        static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.x >> 24) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw2.y >> 24) & 0xFFu)) * ks
                    };
                    const float vf[8] = {
                        static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.x >> 24) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu)) * vs,
                        static_cast<float>(static_cast<int8_t>((vw2.y >> 24) & 0xFFu)) * vs
                    };
                    if (t < i_end0) update_q(qv0, acc0, m0, l0, kf, vf, 1.0f, 1.0f);
                    if (t < i_end1) update_q(qv1, acc1, m1, l1, kf, vf, 1.0f, 1.0f);
                    if (t < i_end2) update_q(qv2, acc2, m2, l2, kf, vf, 1.0f, 1.0f);
                    update_q(qv3, acc3, m3, l3, kf, vf, 1.0f, 1.0f);
                }
            }
        } else {
            for (int t = t_beg; t < t_end; ++t) {
                const size_t vec_idx = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 32u + lane;
                const uint4 ku4 = reinterpret_cast<const uint4*>(kc)[vec_idx];
                const uint4 vu4 = reinterpret_cast<const uint4*>(vc)[vec_idx];
                const float kf[8] = {
                    f16_to_f32(ku4.x & 0xFFFFu), f16_to_f32(ku4.x >> 16),
                    f16_to_f32(ku4.y & 0xFFFFu), f16_to_f32(ku4.y >> 16),
                    f16_to_f32(ku4.z & 0xFFFFu), f16_to_f32(ku4.z >> 16),
                    f16_to_f32(ku4.w & 0xFFFFu), f16_to_f32(ku4.w >> 16)
                };
                const float vf[8] = {
                    f16_to_f32(vu4.x & 0xFFFFu), f16_to_f32(vu4.x >> 16),
                    f16_to_f32(vu4.y & 0xFFFFu), f16_to_f32(vu4.y >> 16),
                    f16_to_f32(vu4.z & 0xFFFFu), f16_to_f32(vu4.z >> 16),
                    f16_to_f32(vu4.w & 0xFFFFu), f16_to_f32(vu4.w >> 16)
                };
                if (all_unmasked || t < i_end0) update_q(qv0, acc0, m0, l0, kf, vf, 1.0f, 1.0f);
                if (all_unmasked || t < i_end1) update_q(qv1, acc1, m1, l1, kf, vf, 1.0f, 1.0f);
                if (all_unmasked || t < i_end2) update_q(qv2, acc2, m2, l2, kf, vf, 1.0f, 1.0f);
                update_q(qv3, acc3, m3, l3, kf, vf, 1.0f, 1.0f);
            }
        }
    };

    if constexpr (USE_PREFIX) {
        const int pfx_end = (i_end3 < prefix_len) ? i_end3 : prefix_len;
        if (i_beg < pfx_end) {
            // Every attached slot satisfies `prefix_len <= seq_len0`, so `t < pfx_end <= i_end0`
            // is unconditionally unmasked for all 4 queries (0 branch overhead + 100% L2 hit!).
            sweep_range(i_beg, pfx_end, pk_cache, pv_cache, pk_scales, pv_scales, pfx_end <= i_end0);
        }
        const int tail_beg = (i_beg > prefix_len) ? i_beg : prefix_len;
        if (tail_beg < i_end3) {
            sweep_range(tail_beg, i_end3, k_cache, v_cache, k_scales, v_scales, false);
        }
    } else {
        sweep_range(i_beg, i_end3, k_cache, v_cache, k_scales, v_scales, false);
    }

    auto write_q = [&](float* so, float* sml, const float acc[8], float mq, float lq) {
        float* dst = so + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256 + lane * 8;
        reinterpret_cast<float4*>(dst)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4*>(dst)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            sml[(sp * kQ4QsaNQ + hq) * 2 + 0] = mq;
            sml[(sp * kQ4QsaNQ + hq) * 2 + 1] = lq;
        }
    };
    write_q(split_out0, split_ml0, acc0, m0, l0);
    write_q(split_out1, split_ml1, acc1, m1, l1);
    write_q(split_out2, split_ml2, acc2, m2, l2);
    write_q(split_out3, split_ml3, acc3, m3, l3);
}

// 4-Query Shared-KV Dense Verify with optional Zero-Copy Read-Only Shared Prefix (`#770`).
// Grid: `(2, 32, sub_b / 4)`, Block: `256` (`100% 0-ULP == C=1 Solo`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_ms_qsa_attn_verify_dense_4q_prefix(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int row0,
    int m_per_slot,
    int kv_int8,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len) {
    q4_pdl_wait();
    const int local_bt0_i = static_cast<int>(blockIdx.z) * 4;
    const int bt0_i = row0 + local_bt0_i;
    const size_t l0 = static_cast<size_t>(local_bt0_i);
    const size_t bt0 = static_cast<size_t>(bt0_i);
    const size_t sl = static_cast<size_t>(bt0_i / m_per_slot);
    const int pos0 = step_metas[bt0 * 2 + 1];
    const int pos1 = step_metas[(bt0 + 1u) * 2 + 1];
    const int pos2 = step_metas[(bt0 + 2u) * 2 + 1];
    const int pos3 = step_metas[(bt0 + 3u) * 2 + 1];
    const size_t so_stride = kQ4QsaSplits * kQ4QsaNQ * 256u;
    const size_t ml_stride = kQ4QsaSplits * kQ4QsaNQ * 2u;
    if (prefix_len > 0 && pk_cache != nullptr) {
        q4_qsa_attn_decode_dense_4q_body<true>(
            q_4096 + bt0 * 4096u,
            q_4096 + (bt0 + 1u) * 4096u,
            q_4096 + (bt0 + 2u) * 4096u,
            q_4096 + (bt0 + 3u) * 4096u,
            reinterpret_cast<const void*>(kc_ptrs[sl]),
            reinterpret_cast<const void*>(vc_ptrs[sl]),
            reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
            reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
            pk_cache, pv_cache, pk_scales, pv_scales, prefix_len,
            split_out + l0 * so_stride,         split_ml + l0 * ml_stride,
            split_out + (l0 + 1u) * so_stride,  split_ml + (l0 + 1u) * ml_stride,
            split_out + (l0 + 2u) * so_stride,  split_ml + (l0 + 2u) * ml_stride,
            split_out + (l0 + 3u) * so_stride,  split_ml + (l0 + 3u) * ml_stride,
            pos0 + 1, pos1 + 1, pos2 + 1, pos3 + 1, kv_int8);
    } else {
        q4_qsa_attn_decode_dense_4q_body<false>(
            q_4096 + bt0 * 4096u,
            q_4096 + (bt0 + 1u) * 4096u,
            q_4096 + (bt0 + 2u) * 4096u,
            q_4096 + (bt0 + 3u) * 4096u,
            reinterpret_cast<const void*>(kc_ptrs[sl]),
            reinterpret_cast<const void*>(vc_ptrs[sl]),
            reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
            reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
            nullptr, nullptr, nullptr, nullptr, 0,
            split_out + l0 * so_stride,         split_ml + l0 * ml_stride,
            split_out + (l0 + 1u) * so_stride,  split_ml + (l0 + 1u) * ml_stride,
            split_out + (l0 + 2u) * so_stride,  split_ml + (l0 + 2u) * ml_stride,
            split_out + (l0 + 3u) * so_stride,  split_ml + (l0 + 3u) * ml_stride,
            pos0 + 1, pos1 + 1, pos2 + 1, pos3 + 1, kv_int8);
    }
    q4_pdl_trigger();
}

// Prefix-aware Multi-Slot QSA Split-KV Decode Attention (dense & sparse, `100% 0-ULP`, `#770`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_attn_decode_prefix(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len) {
    q4_pdl_wait();
    const size_t bt = blockIdx.z;
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_body<true>(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[bt]),
        reinterpret_cast<const void*>(vc_ptrs[bt]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[bt]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[bt]),
        split_out + bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1, 0, pos, kv_int8,
        sel_blocks ? (sel_blocks + bt * 512u) : nullptr,
        -1, 0u, 0u,
        pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_attn_decode_m_prefix(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int row0,
    int m_per_slot,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len) {
    q4_pdl_wait();
    const int local_bt_i = static_cast<int>(blockIdx.z);
    const int bt_i = row0 + local_bt_i;
    const size_t local_bt = static_cast<size_t>(local_bt_i);
    const size_t bt = static_cast<size_t>(bt_i);
    const size_t sl = static_cast<size_t>(bt_i / m_per_slot);
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_body<true>(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[sl]),
        reinterpret_cast<const void*>(vc_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
        split_out + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1, 0, pos, kv_int8,
        sel_blocks ? (sel_blocks + local_bt * 512u) : nullptr,
        -1, 0u, 0u,
        pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_qsa_attn_decode_m_nvfp4_tc_prefix(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int row0,
    int m_per_slot,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len) {
    q4_pdl_wait();
    const int local_bt_i = static_cast<int>(blockIdx.z);
    const int bt_i = row0 + local_bt_i;
    const size_t local_bt = static_cast<size_t>(local_bt_i);
    const size_t bt = static_cast<size_t>(bt_i);
    const size_t sl = static_cast<size_t>(bt_i / m_per_slot);
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_nvfp4_tc_body<true>(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[sl]),
        reinterpret_cast<const void*>(vc_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[sl]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[sl]),
        split_out + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + local_bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1, 0, pos, kv_int8,
        sel_blocks ? (sel_blocks + local_bt * 512u) : nullptr,
        -1, 0u, 0u,
        pk_cache, pv_cache, pk_scales, pv_scales, prefix_len);
    q4_pdl_trigger();
}

// ============================================================================
// #884 — Fused Shared-Prefill Recurrent State Broadcast (`0 B` extra VRAM)
//
// Pointer table `ptr_table[72][32]` (`18,432 B`, reusing `ms_decode_scratch.d_slot_ptrs`):
//   row  0      : d_hc            ( 32,768 B =   2,048 uint4)
//   row  1      : ple_conv_hist4  (131,072 B =   8,192 uint4)
//   rows  2..31 : gdn_conv[0..29] (131,072 B =   8,192 uint4 each)
//   rows 32..41 : qsa_idx_ring    (  2,048 B =     128 uint4 each)
//   rows 42..71 : gdn_ssm[0..29]  (  2 MiB   = 131,072 uint4 each)
// Column 0 is the read-only `owner` slot; columns `1..n_dst` are unique destinations.
// Each CTA reads each 16-byte `uint4` ONCE from `owner` and broadcasts to up to 4 destinations.
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_bcast_small_regions_884(
    const uint64_t* __restrict__ ptr_table,
    int n_dst_raw) {
    const int n_dst = n_dst_raw & 0xFF;
    const int n_gdn = (((n_dst_raw >> 8) & 0xFF) > 0) ? ((n_dst_raw >> 8) & 0xFF) : 30;
    const int tile = static_cast<int>(blockIdx.x);   // 0..7
    const int reg = static_cast<int>(blockIdx.y);    // 0..(1 + n_gdn + n_qsa)
    const int grp = static_cast<int>(blockIdx.z);    // 0..ceil(n_dst/4)-1
    const int n_u4 = (reg == 0) ? 2048 : ((reg < (2 + n_gdn)) ? 8192 : 128);
    const int base = tile * 1024;
    if (base >= n_u4) return;
    const int d0 = grp * 4;
    if (d0 >= n_dst) return;

    const uint64_t* row = ptr_table + static_cast<size_t>(reg) * 32u;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(row[0]);
    uint4* dst0 = reinterpret_cast<uint4*>(row[1 + d0]);
    uint4* dst1 = (d0 + 1 < n_dst) ? reinterpret_cast<uint4*>(row[1 + d0 + 1]) : nullptr;
    uint4* dst2 = (d0 + 2 < n_dst) ? reinterpret_cast<uint4*>(row[1 + d0 + 2]) : nullptr;
    uint4* dst3 = (d0 + 3 < n_dst) ? reinterpret_cast<uint4*>(row[1 + d0 + 3]) : nullptr;

    const int end_i = ((base + 1024) < n_u4) ? 1024 : (n_u4 - base);
    #pragma unroll
    for (int i = static_cast<int>(threadIdx.x); i < end_i; i += 256) {
        const size_t idx = static_cast<size_t>(base + i);
        const uint4 v = src[idx];
        dst0[idx] = v;
        if (dst1 != nullptr) dst1[idx] = v;
        if (dst2 != nullptr) dst2[idx] = v;
        if (dst3 != nullptr) dst3[idx] = v;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_bcast_ssm_regions_884(
    const uint64_t* __restrict__ ptr_table,
    int n_dst_raw) {
    const int n_dst = n_dst_raw & 0xFF;
    const int n_gdn = (((n_dst_raw >> 8) & 0xFF) > 0) ? ((n_dst_raw >> 8) & 0xFF) : 30;
    const int n_qsa = (((n_dst_raw >> 16) & 0xFF) > 0) ? ((n_dst_raw >> 16) & 0xFF) : 10;
    const int tile = static_cast<int>(blockIdx.x);   // 0..63 (2048 uint4 = 32 KiB / tile)
    const int reg = (2 + n_gdn + n_qsa) + static_cast<int>(blockIdx.y); // SSM rows after small regions
    const int grp = static_cast<int>(blockIdx.z);    // 0..ceil(n_dst/4)-1
    const int d0 = grp * 4;
    if (d0 >= n_dst) return;

    const uint64_t* row = ptr_table + static_cast<size_t>(reg) * 32u;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(row[0]);
    uint4* dst0 = reinterpret_cast<uint4*>(row[1 + d0]);
    uint4* dst1 = (d0 + 1 < n_dst) ? reinterpret_cast<uint4*>(row[1 + d0 + 1]) : nullptr;
    uint4* dst2 = (d0 + 2 < n_dst) ? reinterpret_cast<uint4*>(row[1 + d0 + 2]) : nullptr;
    uint4* dst3 = (d0 + 3 < n_dst) ? reinterpret_cast<uint4*>(row[1 + d0 + 3]) : nullptr;

    const size_t base = static_cast<size_t>(tile) * 2048u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const size_t idx = base + static_cast<size_t>(k * 256 + static_cast<int>(threadIdx.x));
        const uint4 v = src[idx];
        dst0[idx] = v;
        if (dst1 != nullptr) dst1[idx] = v;
        if (dst2 != nullptr) dst2[idx] = v;
        if (dst3 != nullptr) dst3[idx] = v;
    }
}

// ============================================================================
// #1598 — Zero-Scratch Single-CTA 2-Warp (`Block = 64`) Fused Multi-Span QSA Verify
//         & Direct-from-SMEM XOR-Swizzled Tensor-Core INT8/NVFP4 Decode (`basalt#5132` clean-room)
//
// Activated by Lean 4 LowRustIR `q4_ms_qsa_fused_eligible_1598_ir` when
// `n_rows * n_kv_heads >= 2 * sm_count` (high-concurrency `C=16..32, M=8`):
//   - `Block = 64` (2 warps) + Q in registers (`q_reg[16][2]`, zero `s_q` SMEM, zero Q `LDS`)
//     unlocks `6-8 CTAs/SM` (`660-880` CTAs/wave on `RTX PRO 5000` 110 SMs), eliminating the
//     `512 > 440` tail-wave cliff at `C=32, M=8` while staying strictly within `64 KiB` carveout!
//   - INT8: `m16n8k16` FP16 Tensor Core direct from XOR-swizzled (`c ^ (ki & 7)`) raw INT8 SMEM
//     (`~9,024 B` SMEM, `6 CTAs/SM <= 64 KiB`, `0` bank conflicts), zero `split_out`/`reduce_s32`.
//   - NVFP4: 2-warp `m16n8k16` FP16 Tensor Core (`~5,536 B` SMEM, `8 CTAs/SM <= 64 KiB`),
//     in-register fused `q_gate` + zero-SMEM in-register `out_xq/out_xsc` quantization.
// ============================================================================

// Exact 3-instruction IEEE-754 FP16 conversion for packed signed INT8 pair `(b0, b1)` in low 16 bits:
//   `u = b ^ 0x80` maps `[-128..127]` -> `[0..255]`, `0x6400 | u` is exact `1024.0 + u = 1152.0 + b`
//   (FP16 exponent 25 -> ULP = 1.0), and `sub.rn.f16x2(..., 0x64806480)` recovers `(f16(b0), f16(b1))`
//   with ZERO rounding error and ZERO I2F/F2FP stalls (proved in `QsaFusedVerify1598.lean`).
__device__ __forceinline__ uint32_t q4_s8x2_lo16_to_f16x2_exact(uint32_t packed_lo16) {
    uint32_t biased;
    asm("prmt.b32 %0, %1, 0x00006400, 0x5150;\n" : "=r"(biased) : "r"(packed_lo16));
    biased ^= 0x00800080u;
    uint32_t out;
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(biased), "r"(0x64806480u));
    return out;
}

__device__ __forceinline__ uint32_t q4_s8_pair_to_f16x2_scaled(uint32_t b0_u8, uint32_t b1_u8, uint32_t sc_f16x2) {
    const uint32_t packed = (b0_u8 & 0xFFu) | ((b1_u8 & 0xFFu) << 8);
    const uint32_t raw = q4_s8x2_lo16_to_f16x2_exact(packed);
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(raw), "r"(sc_f16x2));
    return out;
}

template <bool FUSE_I8>
__device__ __forceinline__ void q4_ms_qsa_attn_i8_fused_body(
    const float* __restrict__ q_4096,
    const float* __restrict__ q_gate_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    const int* __restrict__ step_metas,
    const int32_t* __restrict__ sel_blocks,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len,
    int m_per_slot,
    int kv_flags,
    float* __restrict__ out_4096,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc) {
    q4_pdl_wait();
    const int hkv = static_cast<int>(blockIdx.x); // 0..1
    const int bt_i = static_cast<int>(blockIdx.z);
    const size_t bt = static_cast<size_t>(bt_i);
    const size_t sl = static_cast<size_t>(bt_i / m_per_slot);
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int warp = tid >> 5;                     // 0..1
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3

    const int seq_len = step_metas[bt * 2u + 1u] + 1;
    const int n_blocks = seq_len >> 2;
    const int32_t* row_sel = sel_blocks ? (sel_blocks + bt * 512u) : nullptr;
    const bool use_sparse = (row_sel != nullptr) && (n_blocks > 512);
    const int eff_len = use_sparse ? (2048 + (seq_len & 3)) : seq_len;
    const bool int_base2_max = (kv_flags & kQ4KvFlagIntBase2Max) != 0;

    static constexpr int kXorMask = static_cast<int>(leansonic::verified::kQ4QsaFusedXorMask1598); // 7

    // Total static SMEM: 8,192 + 64 + 544 + 128 + 128 = 9,056 B (8.84 KiB -> 6 CTAs/SM <= 64 KiB!).
    union Q4FusedI8TcSmem {
        uint32_t words[2][16][64];   // 8,192 B: [warp][ki][word ^ (ki & 7)], 0 bank conflicts!
        float merge_o[2][2][256];    // 4,096 B: aliased in epilogue
    };
    __shared__ Q4FusedI8TcSmem smem;
    __shared__ uint16_t s_sc[2][16];   //    64 B
    __shared__ uint16_t s_p[2][8][17]; //   544 B
    __shared__ float s_ml[2][8][2];    //   128 B
    __shared__ int s_tok[2][16];       //   128 B

    // Load Q directly into registers (`32` regs/thread, 0 SMEM, 0 Q-LDS in hot loop!).
    const float* q_head = q_4096 + bt * 4096u + static_cast<size_t>(hkv * 8 + g) * 256u;
    uint32_t q_reg[16][2];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int base = ks * 16 + 2 * t;
        q_reg[ks][0] = q4_pack_f16x2_hw(q_head[base + 0], q_head[base + 1]);
        q_reg[ks][1] = q4_pack_f16x2_hw(q_head[base + 8], q_head[base + 9]);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) {
        o_acc[tm][0] = 0.0f;
        o_acc[tm][1] = 0.0f;
        o_acc[tm][2] = 0.0f;
        o_acc[tm][3] = 0.0f;
    }

    const float neg_inf = -__int_as_float(0x7f800000);
    float m0 = neg_inf, l0 = 0.0f;
    float m1 = neg_inf, l1 = 0.0f;

    const uint2* k_u2 = reinterpret_cast<const uint2*>(kc_ptrs[sl]);
    const uint2* v_u2 = reinterpret_cast<const uint2*>(vc_ptrs[sl]);
    const uint16_t* ks_base = reinterpret_cast<const uint16_t*>(ks_ptrs[sl]);
    const uint16_t* vs_base = reinterpret_cast<const uint16_t*>(vs_ptrs[sl]);
    const uint2* pk_u2 = reinterpret_cast<const uint2*>(pk_cache);
    const uint2* pv_u2 = reinterpret_cast<const uint2*>(pv_cache);

    // 2 warps sweep 16-key tiles independently with stride 32 (0 `__syncthreads()` in loop!).
    for (int tile_beg = warp * 16; tile_beg < eff_len; tile_beg += 32) {
        if (lane < 16) {
            const int it = tile_beg + lane;
            int tok = -1;
            if (it < eff_len) {
                tok = use_sparse
                    ? ((it < 2048) ? (row_sel[it >> 2] * 4 + (it & 3)) : ((n_blocks << 2) + (it - 2048)))
                    : it;
            }
            s_tok[warp][lane] = tok;
        }
        __syncwarp();

        // 1) Stage raw INT8 K (`256 B/key`) into XOR-swizzled SMEM (`w ^ (ki & 7)`).
        const int w_even = lane * 2;
        const int w_odd = lane * 2 + 1;
        #pragma unroll 2
        for (int ki = 0; ki < 16; ++ki) {
            const int tok = s_tok[warp][ki];
            const int sw = ki & kXorMask;
            if (tok >= 0) {
                const size_t hs = static_cast<size_t>(tok) * kQ4QsaNKV + static_cast<size_t>(hkv);
                const bool from_pfx = (prefix_len > 0) && (tok < prefix_len);
                const uint2 kw2 = (from_pfx ? pk_u2 : k_u2)[hs * 32u + static_cast<size_t>(lane)];
                smem.words[warp][ki][w_even ^ sw] = kw2.x;
                smem.words[warp][ki][w_odd ^ sw] = kw2.y;
                if (lane == 0) {
                    s_sc[warp][ki] = (from_pfx ? pk_scales : ks_base)[hs];
                }
            } else {
                smem.words[warp][ki][w_even ^ sw] = 0u;
                smem.words[warp][ki][w_odd ^ sw] = 0u;
                if (lane == 0) s_sc[warp][ki] = 0u;
            }
        }
        __syncwarp();

        // 2) Stage 1 Tensor Core MMA: `S[16, 8] = K_i8[16, 256] * Q^T[256, 8]` (16x `m16n8k16`).
        //    No per-group scale multiply inside the K loop — single `ks` multiply after!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int sw_lo = g & kXorMask; // `(g + 8) & 7 == g & 7`!
        const int word_sub = t >> 1;    // 0 or 1
        const int pair_shift = (t & 1) * 16;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int w0 = (ks * 4 + word_sub) ^ sw_lo;
            const int w2 = (ks * 4 + 2 + word_sub) ^ sw_lo;
            const uint32_t k0 = smem.words[warp][g][w0] >> pair_shift;
            const uint32_t k1 = smem.words[warp][g + 8][w0] >> pair_shift;
            const uint32_t k2 = smem.words[warp][g][w2] >> pair_shift;
            const uint32_t k3 = smem.words[warp][g + 8][w2] >> pair_shift;

            const uint32_t a0 = q4_s8x2_lo16_to_f16x2_exact(k0);
            const uint32_t a1 = q4_s8x2_lo16_to_f16x2_exact(k1);
            const uint32_t a2 = q4_s8x2_lo16_to_f16x2_exact(k2);
            const uint32_t a3 = q4_s8x2_lo16_to_f16x2_exact(k3);
            q4_mma_m16n8k16_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_reg[ks][0], q_reg[ks][1]);
        }

        const float ks_lo = f16_to_f32(s_sc[warp][g]) * 0.0625f;
        const float ks_hi = f16_to_f32(s_sc[warp][g + 8]) * 0.0625f;
        s0 *= ks_lo; s1 *= ks_lo;
        s2 *= ks_hi; s3 *= ks_hi;
        const bool valid_lo = (tile_beg + g) < eff_len;
        const bool valid_hi = (tile_beg + g + 8) < eff_len;
        if (!valid_lo) { s0 = neg_inf; s1 = neg_inf; }
        if (!valid_hi) { s2 = neg_inf; s3 = neg_inf; }

        // 3) 16-Key Tile Online Softmax
        float tmax0 = fmaxf(s0, s2);
        float tmax1 = fmaxf(s1, s3);
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 4));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 8));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 16));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 4));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 8));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 16));

        float m_new0, eo0, p0, p2;
        float m_new1, eo1, p1, p3;
        if (int_base2_max) {
            const float tmax0_b2 = (tmax0 > -1e30f) ? q4_int_base2_ceil(tmax0 * kQ4Log2E) : neg_inf;
            const float tmax1_b2 = (tmax1 > -1e30f) ? q4_int_base2_ceil(tmax1 * kQ4Log2E) : neg_inf;
            m_new0 = fmaxf(m0, tmax0_b2);
            m_new1 = fmaxf(m1, tmax1_b2);
            eo0 = (m0 > -1e30f) ? q4_int_base2_rescale(m0, m_new0) : 0.0f;
            eo1 = (m1 > -1e30f) ? q4_int_base2_rescale(m1, m_new1) : 0.0f;
            p0 = valid_lo ? ptx_exp2(s0 * kQ4Log2E - m_new0) : 0.0f;
            p2 = valid_hi ? ptx_exp2(s2 * kQ4Log2E - m_new0) : 0.0f;
            p1 = valid_lo ? ptx_exp2(s1 * kQ4Log2E - m_new1) : 0.0f;
            p3 = valid_hi ? ptx_exp2(s3 * kQ4Log2E - m_new1) : 0.0f;
        } else {
            m_new0 = fmaxf(m0, tmax0);
            m_new1 = fmaxf(m1, tmax1);
            eo0 = (m0 > -1e30f) ? ptx_exp(m0 - m_new0) : 0.0f;
            eo1 = (m1 > -1e30f) ? ptx_exp(m1 - m_new1) : 0.0f;
            p0 = valid_lo ? ptx_exp(s0 - m_new0) : 0.0f;
            p2 = valid_hi ? ptx_exp(s2 - m_new0) : 0.0f;
            p1 = valid_lo ? ptx_exp(s1 - m_new1) : 0.0f;
            p3 = valid_hi ? ptx_exp(s3 - m_new1) : 0.0f;
        }

        float tsum0 = p0 + p2;
        float tsum1 = p1 + p3;
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 4);
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 8);
        tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 16);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 4);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 8);
        tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 16);
        l0 = fmaf(l0, eo0, tsum0);
        l1 = fmaf(l1, eo1, tsum1);
        m0 = m_new0;
        m1 = m_new1;

        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            o_acc[tm][0] *= eo0;
            o_acc[tm][1] *= eo1;
            o_acc[tm][2] *= eo0;
            o_acc[tm][3] *= eo1;
        }

        s_p[warp][2 * t + 0][g]     = f32_to_f16(p0);
        s_p[warp][2 * t + 1][g]     = f32_to_f16(p1);
        s_p[warp][2 * t + 0][g + 8] = f32_to_f16(p2);
        s_p[warp][2 * t + 1][g + 8] = f32_to_f16(p3);
        __syncwarp();

        const uint32_t p_b0 = static_cast<uint32_t>(s_p[warp][g][2 * t])
            | (static_cast<uint32_t>(s_p[warp][g][2 * t + 1]) << 16);
        const uint32_t p_b1 = static_cast<uint32_t>(s_p[warp][g][2 * t + 8])
            | (static_cast<uint32_t>(s_p[warp][g][2 * t + 9]) << 16);

        // 4) Stage raw INT8 V (`256 B/key`) into the same XOR-swizzled warp SMEM buffer.
        #pragma unroll 2
        for (int ki = 0; ki < 16; ++ki) {
            const int tok = s_tok[warp][ki];
            const int sw = ki & kXorMask;
            if (tok >= 0) {
                const size_t hs = static_cast<size_t>(tok) * kQ4QsaNKV + static_cast<size_t>(hkv);
                const bool from_pfx = (prefix_len > 0) && (tok < prefix_len);
                const uint2 vw2 = (from_pfx ? pv_u2 : v_u2)[hs * 32u + static_cast<size_t>(lane)];
                smem.words[warp][ki][w_even ^ sw] = vw2.x;
                smem.words[warp][ki][w_odd ^ sw] = vw2.y;
                if (lane == 0) {
                    s_sc[warp][ki] = (from_pfx ? pv_scales : vs_base)[hs];
                }
            } else {
                smem.words[warp][ki][w_even ^ sw] = 0u;
                smem.words[warp][ki][w_odd ^ sw] = 0u;
                if (lane == 0) s_sc[warp][ki] = 0u;
            }
        }
        __syncwarp();

        // 5) Stage 2 Tensor Core MMA: `O^T[256, 8] += (V_i8 * vs)^T[256, 16] * P^T[16, 8]`.
        const int k0 = 2 * t;
        const int k1 = 2 * t + 1;
        const int k2 = 2 * t + 8;
        const int k3 = 2 * t + 9;
        const int sw0 = k0 & kXorMask;
        const int sw1 = k1 & kXorMask;
        const uint32_t sc01 = static_cast<uint32_t>(s_sc[warp][k0])
            | (static_cast<uint32_t>(s_sc[warp][k1]) << 16);
        const uint32_t sc23 = static_cast<uint32_t>(s_sc[warp][k2])
            | (static_cast<uint32_t>(s_sc[warp][k3]) << 16);
        const int g_word = g >> 2;        // 0 or 1
        const int b_shift = (g & 3) * 8;  // 0, 8, 16, 24

        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const int w_lo = tm * 4 + g_word;
            const int w_hi = tm * 4 + 2 + g_word;

            const uint32_t v0_lo = (smem.words[warp][k0][w_lo ^ sw0] >> b_shift) & 0xFFu;
            const uint32_t v1_lo = (smem.words[warp][k1][w_lo ^ sw1] >> b_shift) & 0xFFu;
            const uint32_t v0_hi = (smem.words[warp][k0][w_hi ^ sw0] >> b_shift) & 0xFFu;
            const uint32_t v1_hi = (smem.words[warp][k1][w_hi ^ sw1] >> b_shift) & 0xFFu;
            const uint32_t v2_lo = (smem.words[warp][k2][w_lo ^ sw0] >> b_shift) & 0xFFu;
            const uint32_t v3_lo = (smem.words[warp][k3][w_lo ^ sw1] >> b_shift) & 0xFFu;
            const uint32_t v2_hi = (smem.words[warp][k2][w_hi ^ sw0] >> b_shift) & 0xFFu;
            const uint32_t v3_hi = (smem.words[warp][k3][w_hi ^ sw1] >> b_shift) & 0xFFu;

            const uint32_t a0 = q4_s8_pair_to_f16x2_scaled(v0_lo, v1_lo, sc01);
            const uint32_t a1 = q4_s8_pair_to_f16x2_scaled(v0_hi, v1_hi, sc01);
            const uint32_t a2 = q4_s8_pair_to_f16x2_scaled(v2_lo, v3_lo, sc23);
            const uint32_t a3 = q4_s8_pair_to_f16x2_scaled(v2_hi, v3_hi, sc23);
            q4_mma_m16n8k16_f16(
                o_acc[tm][0], o_acc[tm][1], o_acc[tm][2], o_acc[tm][3],
                a0, a1, a2, a3, p_b0, p_b1);
        }
        __syncwarp();
    }

    // 6) Cooperative 2-warp merge directly into out_4096 + in-register q_gate + zero-SMEM INT8 quant!
    if (g == 0) {
        s_ml[warp][2 * t + 0][0] = m0;
        s_ml[warp][2 * t + 0][1] = l0;
        s_ml[warp][2 * t + 1][0] = m1;
        s_ml[warp][2 * t + 1][1] = l1;
    }
    __syncthreads();

    const float* qg_bt = q_gate_4096 + bt * 4096u;
    float* out_bt = out_4096 + bt * 4096u;

    #pragma unroll
    for (int hp = 0; hp < 4; ++hp) {
        if (t == hp) {
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                smem.merge_o[warp][0][tm * 16 + g]     = o_acc[tm][0];
                smem.merge_o[warp][1][tm * 16 + g]     = o_acc[tm][1];
                smem.merge_o[warp][0][tm * 16 + g + 8] = o_acc[tm][2];
                smem.merge_o[warp][1][tm * 16 + g + 8] = o_acc[tm][3];
            }
        }
        __syncthreads();

        // Warp 0 handles Q-head `2*hp + 0`, Warp 1 handles Q-head `2*hp + 1` (2 halves x 128 dims).
        const int h_sub = warp;           // 0 or 1
        const int h_rel = hp * 2 + h_sub; // 0..7
        const int hq = hkv * 8 + h_rel;

        const float l0w = s_ml[0][h_rel][1];
        const float l1w = s_ml[1][h_rel][1];
        float m_tot = neg_inf;
        if (l0w > 0.0f) m_tot = fmaxf(m_tot, s_ml[0][h_rel][0]);
        if (l1w > 0.0f) m_tot = fmaxf(m_tot, s_ml[1][h_rel][0]);
        const float ew0 = (l0w > 0.0f)
            ? (int_base2_max ? q4_int_base2_rescale(s_ml[0][h_rel][0], m_tot) : ptx_exp(s_ml[0][h_rel][0] - m_tot))
            : 0.0f;
        const float ew1 = (l1w > 0.0f)
            ? (int_base2_max ? q4_int_base2_rescale(s_ml[1][h_rel][0], m_tot) : ptx_exp(s_ml[1][h_rel][0] - m_tot))
            : 0.0f;
        const float l_tot = fmaf(ew1, l1w, ew0 * l0w);
        const float inv_l = (l_tot > 0.0f) ? ptx_rcp_nr(l_tot) : 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d_base = half * 128 + lane * 4;
            const float4 qg4 = *reinterpret_cast<const float4*>(qg_bt + static_cast<size_t>(hq) * 256u + d_base);
            const float qgs[4] = {qg4.x, qg4.y, qg4.z, qg4.w};
            float yv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = d_base + i;
                const float v = fmaf(ew1, smem.merge_o[1][h_sub][d], ew0 * smem.merge_o[0][h_sub][d]);
                yv[i] = (v * inv_l) * qgs[i];
            }
            *reinterpret_cast<float4*>(out_bt + static_cast<size_t>(hq) * 256u + d_base) =
                make_float4(yv[0], yv[1], yv[2], yv[3]);
            if constexpr (FUSE_I8) {
                float amax = fmaxf(fmaxf(fabsf(yv[0]), fabsf(yv[1])), fmaxf(fabsf(yv[2]), fabsf(yv[3])));
                amax = warp_max(amax);
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                const size_t cb = static_cast<size_t>(hq * 2 + half);
                if (lane == 0) out_xsc[bt * 32u + cb] = sc;
                const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv[0] * inv)));
                const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv[1] * inv)));
                const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv[2] * inv)));
                const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(yv[3] * inv)));
                out_xq[bt * 1024u + cb * 32u + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }

        if (hp < 3) {
            __syncthreads();
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(64, 6) q4_ms_qsa_attn_i8_fused_f32(
    const float* __restrict__ q_4096,
    const float* __restrict__ q_gate_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    const int* __restrict__ step_metas,
    const int32_t* __restrict__ sel_blocks,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len,
    int m_per_slot,
    int kv_flags,
    float* __restrict__ out_4096,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc) {
    q4_ms_qsa_attn_i8_fused_body<false>(
        q_4096, q_gate_4096, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
        step_metas, sel_blocks, pk_cache, pv_cache, pk_scales, pv_scales,
        prefix_len, m_per_slot, kv_flags, out_4096, out_xq, out_xsc);
}

extern "C" __global__ void __launch_bounds__(64, 6) q4_ms_qsa_attn_i8_fused_i8(
    const float* __restrict__ q_4096,
    const float* __restrict__ q_gate_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    const int* __restrict__ step_metas,
    const int32_t* __restrict__ sel_blocks,
    const void* __restrict__ pk_cache,
    const void* __restrict__ pv_cache,
    const uint16_t* __restrict__ pk_scales,
    const uint16_t* __restrict__ pv_scales,
    int prefix_len,
    int m_per_slot,
    int kv_flags,
    float* __restrict__ out_4096,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc) {
    q4_ms_qsa_attn_i8_fused_body<true>(
        q_4096, q_gate_4096, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
        step_metas, sel_blocks, pk_cache, pv_cache, pk_scales, pv_scales,
        prefix_len, m_per_slot, kv_flags, out_4096, out_xq, out_xsc);
}
