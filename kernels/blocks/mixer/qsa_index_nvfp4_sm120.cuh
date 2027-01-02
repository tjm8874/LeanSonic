#pragma once
// ============================================================================
// Phase 4 (v2.5.2): Qwen4-35B-A3B Built-in MTP Drafter Fusion Kernels
// ============================================================================

// M4. Zero-centered RMSNorm for MTP (`dim = 2048` or `8192`, `m = gridDim.y` rows).
// Grid: `(1, m)`, Block: `256`.
extern "C" __global__ void q4_mtp_rmsnorm(
    const float* x_in,
    const uint16_t* __restrict__ gamma_bf16,
    float* __restrict__ y_out,
    int dim,
    int zero_centered) {
    q4_pdl_wait();
    const size_t row_off = static_cast<size_t>(blockIdx.y) * static_cast<size_t>(dim);
    const float* x_row = x_in + row_off;
    float* y_row = y_out + row_off;
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = x_row[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = ptx_rsqrt_nr(tot * ptx_rcp_nr(static_cast<float>(dim)) + 1e-6f);
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int i = tid; i < dim; i += 256) {
        const float g = bf16_to_f32(gamma_bf16[i]) + (zero_centered ? 1.0f : 0.0f);
        y_row[i] = x_row[i] * ir * g;
    }
    q4_pdl_trigger();
}

// M5. Fuse MTP `fc_hidden(h_s) + fc_embedding(e)` into 4-stream HC state `[m, 4, 2048]`.
// Grid: `(8, 4 * m)`, Block: `256`.
extern "C" __global__ void q4_mtp_fuse_hc(
    const float* h_proj,                   // [m, 4, 2048]
    const float* e_proj,                   // [m, 2048]
    float* __restrict__ hc_out) {          // [m, 4, 2048]
    q4_pdl_wait();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y >> 2;
    const int s = blockIdx.y & 3;
    if (d < kQ4D) {
        const size_t hs_off = (static_cast<size_t>(row) * 4u + static_cast<size_t>(s)) * kQ4D + d;
        hc_out[hs_off] = h_proj[hs_off] + e_proj[static_cast<size_t>(row) * kQ4D + d];
    }
    q4_pdl_trigger();
}

// M6. Lookup `m = gridDim.y` BF16 token embeddings -> F32 `[m, 2048]` (for MTP input).
// Grid: `(8, m)`, Block: `256`.
extern "C" __global__ void q4_mtp_embed_f32(
    const uint16_t* __restrict__ embed_bf16,
    int tok_id,
    const int* tok_ids_opt,
    float* __restrict__ out_f32) {
    q4_pdl_wait();
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < kQ4D) {
        const int row = static_cast<int>(blockIdx.y);
        const int tid = (tok_ids_opt != nullptr) ? tok_ids_opt[row] : tok_id;
        out_f32[static_cast<size_t>(row) * kQ4D + d] =
            bf16_to_f32(embed_bf16[static_cast<size_t>(tid) * kQ4D + d]);
    }
    q4_pdl_trigger();
}

// M7. L2-Resident Single-Pass `float4` Online Softmax Top-1 + Calibrated Probability (`#524`).
// Consumes `d_hat_d` (`[248320]` F32 = `993 KiB` hot in `96 MiB` L2 from `q4_cert_head_proxy_scan_mxf4`)
// in `~5 us` (`Block = 512` 16-warp greedy fast-path; `Block = 256` when `emit_top16`) and writes `(best_id, p_top1)`.
// Grid: `(1, 1)`, Block: `256` or `512`.
extern "C" __global__ void __launch_bounds__(512, 1) q4_mtp_proxy_top1_prob(
    const float* logits,
    int forbid_id,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_prob) {
    q4_pdl_wait();
    const int mode_bits = (forbid_id >= 0) ? (forbid_id & 0x70000000) : 0;
    const bool emit_top16 = (forbid_id >= 0) && ((forbid_id & 0x08000000) != 0);
    const bool shortlist32k = (mode_bits == 0x10000000);
    const bool shortlist100k = (mode_bits == 0x20000000);
    const bool shortlist64k = (mode_bits == 0x30000000);
    const bool shortlist48k = (mode_bits == 0x50000000);
    const bool shortlist = shortlist32k || shortlist48k || shortlist64k || shortlist100k;
    const bool keep_existing_id = (mode_bits == 0x40000000);
    const int masked_id = (forbid_id >= 0) ? (forbid_id & 0x07FFFFFF) : forbid_id;
    const int real_forbid = (shortlist || keep_existing_id || emit_top16)
        ? ((masked_id == 0x07FFFFFF) ? -1 : masked_id)
        : forbid_id;
    const int tid = threadIdx.x;
    const int nthreads = static_cast<int>(blockDim.x);
    const int nwarps = nthreads >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float4* lg4 = reinterpret_cast<const float4*>(logits);
    const int head_n4 = shortlist32k
        ? (32768 >> 2)
        : (shortlist48k
            ? (49152 >> 2)
            : (shortlist64k ? (65536 >> 2) : (shortlist100k ? (100352 >> 2) : (kQ4Vocab >> 2))));

    float m = -1.0e30f;
    float s = 0.0f;
    int best = 0;
    float m2 = -1.0e30f;
    int best2 = 0x7fffffff;

    #pragma unroll 1
    for (int seg = 0; seg < (shortlist ? 2 : 1); ++seg) {
        const int beg4 = (seg == 0) ? 0 : (247936 >> 2);
        const int end4 = (seg == 0) ? head_n4 : (kQ4Vocab >> 2);
        for (int i4 = beg4 + tid; i4 < end4; i4 += nthreads) {
            const float4 v = lg4[i4];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            const int base = i4 << 2;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = base + u;
                const float x = (idx == real_forbid) ? -1.0e30f : vals[u];
                if (x > m) {
                    s = s * ptx_exp(m - x) + 1.0f;
                    m2 = m;
                    best2 = best;
                    m = x;
                    best = idx;
                } else {
                    s += ptx_exp(x - m);
                    if (x > m2) {
                        m2 = x;
                        best2 = idx;
                    }
                }
            }
        }
    }

    // Warp reduction of `(m, best)` (deterministic lowest-index tie-break)
    float wm = m;
    int wb = best;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, wm, off);
        const int ob = __shfl_xor_sync(0xffffffffu, wb, off);
        if (om > wm || (om == wm && ob < wb)) {
            wm = om;
            wb = ob;
        }
    }

    __shared__ float sm_m[32], sm_s[32];
    __shared__ int sm_b[32];
    __shared__ float sw_v[32];
    __shared__ int sw_i[32];
    if (lane == 0) {
        sm_m[warp] = wm;
        sm_b[warp] = wb;
    }
    if (emit_top16 && warp < 8) {
        float tv0 = m, tv1 = m2;
        int ti0 = best, ti1 = best2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float cv = tv0;
            int ci = ti0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cv || (ov == cv && oi < ci)) {
                    cv = ov;
                    ci = oi;
                }
            }
            if (lane == 0) {
                sw_v[warp * 4 + k] = cv;
                sw_i[warp * 4 + k] = ci;
            }
            if (ti0 == ci) {
                tv0 = tv1;
                ti0 = ti1;
                tv1 = -1.0e30f;
                ti1 = 0x7fffffff;
            } else if (ti1 == ci) {
                tv1 = -1.0e30f;
                ti1 = 0x7fffffff;
            }
        }
    }
    __syncthreads();

    __shared__ float g_max;
    __shared__ int g_best;
    if (warp == 0) {
        float gm = (lane < nwarps) ? sm_m[lane] : -1.0e30f;
        int gb = (lane < nwarps) ? sm_b[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, gm, off);
            const int ob = __shfl_xor_sync(0xffffffffu, gb, off);
            if (om > gm || (om == gm && ob < gb)) {
                gm = om;
                gb = ob;
            }
        }
        if (lane == 0) {
            g_max = gm;
            g_best = gb;
        }
    }
    __syncthreads();

    const float gm = g_max;
    const float ws = warp_sum(s * ptx_exp(m - gm));
    if (lane == 0) sm_s[warp] = ws;
    __syncthreads();

    if (emit_top16 && warp == 0) {
        float mv = sw_v[lane];
        int mi = sw_i[lane];
        for (int k = 0; k < 16; ++k) {
            float cv = mv;
            int ci = mi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cv || (ov == cv && oi < ci)) {
                    cv = ov;
                    ci = oi;
                }
            }
            if (lane == 0) {
                out_id[k] = ci;
                out_prob[k] = cv;
            }
            if (mi == ci) {
                mv = -1.0e30f;
                mi = 0x7fffffff;
            }
        }
        if (lane == 0) {
            float tot_s = 0.0f;
            for (int w = 0; w < nwarps; ++w) tot_s += sm_s[w];
            out_prob[16] = gm;
            out_prob[17] = tot_s;
        }
        q4_pdl_trigger();
        return;
    }

    if (warp == 0) {
        const float part_s = (lane < nwarps) ? sm_s[lane] : 0.0f;
        const float tot_s = warp_sum(part_s);
        if (lane == 0) {
            if (keep_existing_id) {
                const int eid = out_id[0];
                const float num = (eid >= 0 && eid < kQ4Vocab && eid != real_forbid)
                    ? ptx_exp(fminf(logits[eid] - gm, 0.0f))
                    : 0.0f;
                out_prob[0] = num * ptx_rcp_nr(fmaxf(tot_s, 1.0f));
            } else {
                out_id[0] = g_best;
                out_prob[0] = ptx_rcp_nr(fmaxf(tot_s, 1.0f));
            }
        }
    }
    q4_pdl_trigger();
}

// ============================================================================
// Phase 5 (v2.5.3 / v2.5.4): Native ModelOpt NVFP4 (PRMT Register Decode + BM=64 TC)
// ============================================================================

// N1. Decode/Small-Batch Top-8 NVFP4 MoE Up + Gate + SwiGLU (`0 B` SMEM, `0` barriers, `128 KiB` L1, `0-ULP` Exact `#506`/`#524`).
// `2` `r` (`2 gate + 2 up` = `4` rows) per warp (`16` `r`/CTA, `Grid = (32, B * 8)`, `Block = 256`, `4 CTAs/SM = 32 warps/SM`, `STACK: 0`, `#595`).
// Shares `x0..x3` registers across `r0` & `r1` (`2x` fewer `x_f32` L1 loads & `2x` fewer CTAs, `0-ULP` Exact!).
template<bool Early>
__device__ __forceinline__ void q4_moe_nvfp4_up_swiglu_impl(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2] (gate_sc2, up_sc2)
    const float* x_f32,                      // [B, 2048]
    int pair, int exp,
    float* __restrict__ mid_out) {           // [B * 8, 512]
    const int tok = pair >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    if (r0 >= kQ4MoeFf) return;
    const int r1 = r0 + 1;

    const size_t w_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
    const size_t s_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
    const uint2* wg0 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r0) * (kQ4D / 2));
    const uint2* wu0 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r0) * (kQ4D / 2));
    const uint2* wg1 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r1) * (kQ4D / 2));
    const uint2* wu1 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r1) * (kQ4D / 2));
    const uint8_t* sg0_row = gate_up_sc + s_base + static_cast<size_t>(r0) * (kQ4D / 16);
    const uint8_t* su0_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r0) * (kQ4D / 16);
    const uint8_t* sg1_row = gate_up_sc + s_base + static_cast<size_t>(r1) * (kQ4D / 16);
    const uint8_t* su1_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r1) * (kQ4D / 16);
    const float g_sc2 = gate_up_sc2[exp * 2 + 0];
    const float u_sc2 = gate_up_sc2[exp * 2 + 1];
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * kQ4D);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    // #609: L2-cached (`ld.global.cg`) + 1-stage pipelined `it+1` weight prefetch (`0-ULP` exact).
    uint2 gv0 = q4_ld_cg_u2(wg0 + lane);
    uint2 uv0 = q4_ld_cg_u2(wu0 + lane);
    uint2 gv1 = q4_ld_cg_u2(wg1 + lane);
    uint2 uv1 = q4_ld_cg_u2(wu1 + lane);
    uint8_t sg0_b = q4_ld_u8(sg0_row, static_cast<size_t>(lane));
    uint8_t su0_b = q4_ld_u8(su0_row, static_cast<size_t>(lane));
    uint8_t sg1_b = q4_ld_u8(sg1_row, static_cast<size_t>(lane));
    uint8_t su1_b = q4_ld_u8(su1_row, static_cast<size_t>(lane));
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int blk = lane + it * 32;
        const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
        const uint2 c_gv0 = gv0, c_uv0 = uv0, c_gv1 = gv1, c_uv1 = uv1;
        const float sg0 = fp8_e4m3_hw_f32(sg0_b);
        const float su0 = fp8_e4m3_hw_f32(su0_b);
        const float sg1 = fp8_e4m3_hw_f32(sg1_b);
        const float su1 = fp8_e4m3_hw_f32(su1_b);
        if (it + 1 < 4) {
            const int nblk = blk + 32;
            gv0 = q4_ld_cg_u2(wg0 + nblk);
            uv0 = q4_ld_cg_u2(wu0 + nblk);
            gv1 = q4_ld_cg_u2(wg1 + nblk);
            uv1 = q4_ld_cg_u2(wu1 + nblk);
            sg0_b = q4_ld_u8(sg0_row, static_cast<size_t>(nblk));
            su0_b = q4_ld_u8(su0_row, static_cast<size_t>(nblk));
            sg1_b = q4_ld_u8(sg1_row, static_cast<size_t>(nblk));
            su1_b = q4_ld_u8(su1_row, static_cast<size_t>(nblk));
        }
        ag0 = fmaf(dot16_nvfp4_u2_f32(c_gv0, x0, x1, x2, x3), sg0, ag0);
        au0 = fmaf(dot16_nvfp4_u2_f32(c_uv0, x0, x1, x2, x3), su0, au0);
        ag1 = fmaf(dot16_nvfp4_u2_f32(c_gv1, x0, x1, x2, x3), sg1, ag1);
        au1 = fmaf(dot16_nvfp4_u2_f32(c_uv1, x0, x1, x2, x3), su1, au1);
    }
    ag0 = warp_sum(ag0) * g_sc2;
    au0 = warp_sum(au0) * u_sc2;
    ag1 = warp_sum(ag1) * g_sc2;
    au1 = warp_sum(au1) * u_sc2;
    if (!Early) q4_pdl_trigger();
    if (lane == 0) {
        const size_t base_out = static_cast<size_t>(pair) * kQ4MoeFf + r0;
        mid_out[base_out + 0] = silu_f32(ag0) * au0;
        mid_out[base_out + 1] = silu_f32(ag1) * au1;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_nvfp4_up_swiglu(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2] (gate_sc2, up_sc2)
    const float* x_f32,                      // [B, 2048]
    const int* top8_ids,                     // [B * 8]
    float* __restrict__ mid_out) {
    q4_pdl_wait();
    const int pair = static_cast<int>(blockIdx.y);
    q4_moe_nvfp4_up_swiglu_impl<false>(gate_up_u8, gate_up_sc, gate_up_sc2, x_f32, pair, top8_ids[pair], mid_out);
}

// N1b. Issue `#1664` (Phase A): Zero-Sync Dual-Tier Device-LUT NVFP4 MoE Up + Gate + SwiGLU (`0 B` SMEM, `0-ULP` Exact).
// Resolves `sl = slot_lut[orig_e]` in CTA-uniform registers: `sl >= 0` reads GDDR7 VRAM pool slot `sl`;
// `sl < 0` reads coalesced `256 B` warp `HostPinned` (`DEVICEMAP`) expert `orig_e` (`0` CPU syncs, CUDA-Graph-safe).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_nvfp4_up_dual_1664(
    const uint8_t* __restrict__ vram_gu_u8,  // [cap_slots, 1024, 1024]
    const uint8_t* __restrict__ vram_gu_sc,  // [cap_slots, 1024, 128] E4M3
    const float* __restrict__ vram_gu_sc2,   // [cap_slots, 2]
    const uint8_t* __restrict__ host_gu_u8,  // [256, 1024, 1024] DEVICEMAP
    const uint8_t* __restrict__ host_gu_sc,  // [256, 1024, 128] DEVICEMAP
    const float* __restrict__ host_gu_sc2,   // [256, 2] DEVICEMAP
    const int* __restrict__ slot_lut,        // [256]
    const float* x_f32,                      // [B, 2048]
    const int* top8_ids,                     // [B * 8]
    float* __restrict__ mid_out) {           // [B * 8, 512]
    q4_pdl_wait();
    const int pair = static_cast<int>(blockIdx.y);
    const int orig_e = top8_ids[pair];
    const int safe_orig = orig_e & 255;
    const int sl = ((orig_e & ~255) == 0) ? slot_lut[safe_orig] : -1;
    const bool hit = (sl >= 0);
    const int eff_e = hit ? sl : safe_orig;
    const uint8_t* gu_u8 = hit ? vram_gu_u8 : host_gu_u8;
    const uint8_t* gu_sc = hit ? vram_gu_sc : host_gu_sc;
    const float* gu_sc2 = hit ? vram_gu_sc2 : host_gu_sc2;
    q4_moe_nvfp4_up_swiglu_impl<false>(gu_u8, gu_sc, gu_sc2, x_f32, pair, eff_e, mid_out);
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_up_early(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2] (gate_sc2, up_sc2)
    const float* x_f32,                      // [B, 2048]
    const int* top8_ids,                     // [B * 8]
    float* __restrict__ mid_out) {
    q4_pdl_wait();
    // Down may fetch routed weights now. It still waits before consuming mid_out.
    q4_pdl_trigger();
    const int pair = static_cast<int>(blockIdx.y);
    q4_moe_nvfp4_up_swiglu_impl<true>(gate_up_u8, gate_up_sc, gate_up_sc2, x_f32, pair, top8_ids[pair], mid_out);
}

// N2. Decode/Small-Batch Top-8 NVFP4 MoE Down + Weighted Reduce + Shared Expert (`0 B` SMEM, `0` barriers, `128 KiB` L1, `0-ULP` Exact `#506`/`#524`/`#595`).
// `4` rows/warp (`16` rows/CTA, `Grid = (128, B)`, `Block = 128`) + SM120 PDL expert-0 weight preload before `q4_pdl_wait()`!
template<bool Split>
__device__ __forceinline__ void q4_moe_nvfp4_down_reduce_impl(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const float* mid_in,                     // [B * 8, 512]
    const int* top8_ids,                     // [B * 8]
    const float* top8_w,                     // [B * 8]
    const float* sh_out,                     // [B, 2048]
    const float* sh_gate,                    // [B]
    float* __restrict__ branch_out) {        // [B, 2048]
    const int tok = static_cast<int>(blockIdx.y);
    mid_in += static_cast<size_t>(tok) * (kQ4TopK * kQ4MoeFf);
    top8_ids += tok * kQ4TopK;
    top8_w += tok * kQ4TopK;
    if constexpr (!Split) {
        sh_out += static_cast<size_t>(tok) * kQ4D;
        sh_gate += tok;
    }
    branch_out += static_cast<size_t>(tok) * kQ4D;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 4;
    if (r0 >= kQ4D) return;

    // SM120 PDL (#595) + L2-cached `ld.global.cg` & `k+1` expert prefetch (#609, `0-ULP` exact)!
    const int exp0 = top8_ids[0];
    float w_cur = top8_w[0] * down_sc2[exp0];
    const size_t eb0 = static_cast<size_t>(exp0) * kQ4D + r0;
    uint2 dv0 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (eb0 + 0) * (kQ4MoeFf / 2)) + lane);
    uint2 dv1 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (eb0 + 1) * (kQ4MoeFf / 2)) + lane);
    uint2 dv2 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (eb0 + 2) * (kQ4MoeFf / 2)) + lane);
    uint2 dv3 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (eb0 + 3) * (kQ4MoeFf / 2)) + lane);
    uint8_t sd0_b = q4_ld_u8(down_sc + (eb0 + 0) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
    uint8_t sd1_b = q4_ld_u8(down_sc + (eb0 + 1) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
    uint8_t sd2_b = q4_ld_u8(down_sc + (eb0 + 2) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
    uint8_t sd3_b = q4_ld_u8(down_sc + (eb0 + 3) * (kQ4MoeFf / 16), static_cast<size_t>(lane));

    q4_pdl_wait();

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const float4* m4 = reinterpret_cast<const float4*>(mid_in + k * kQ4MoeFf) + lane * 4;
        const float4 m0 = m4[0], m1 = m4[1], m2 = m4[2], m3 = m4[3];
        const uint2 c_dv0 = dv0, c_dv1 = dv1, c_dv2 = dv2, c_dv3 = dv3;
        const float sd0 = fp8_e4m3_hw_f32(sd0_b);
        const float sd1 = fp8_e4m3_hw_f32(sd1_b);
        const float sd2 = fp8_e4m3_hw_f32(sd2_b);
        const float sd3 = fp8_e4m3_hw_f32(sd3_b);
        const float w_k = w_cur;
        if (k + 1 < kQ4TopK) {
            const int nexp = top8_ids[k + 1];
            w_cur = top8_w[k + 1] * down_sc2[nexp];
            const size_t neb = static_cast<size_t>(nexp) * kQ4D + r0;
            dv0 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (neb + 0) * (kQ4MoeFf / 2)) + lane);
            dv1 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (neb + 1) * (kQ4MoeFf / 2)) + lane);
            dv2 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (neb + 2) * (kQ4MoeFf / 2)) + lane);
            dv3 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(down_u8 + (neb + 3) * (kQ4MoeFf / 2)) + lane);
            sd0_b = q4_ld_u8(down_sc + (neb + 0) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
            sd1_b = q4_ld_u8(down_sc + (neb + 1) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
            sd2_b = q4_ld_u8(down_sc + (neb + 2) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
            sd3_b = q4_ld_u8(down_sc + (neb + 3) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
        }
        const float d0 = warp_sum(dot16_nvfp4_u2_f32(c_dv0, m0, m1, m2, m3) * sd0);
        const float d1 = warp_sum(dot16_nvfp4_u2_f32(c_dv1, m0, m1, m2, m3) * sd1);
        const float d2 = warp_sum(dot16_nvfp4_u2_f32(c_dv2, m0, m1, m2, m3) * sd2);
        const float d3 = warp_sum(dot16_nvfp4_u2_f32(c_dv3, m0, m1, m2, m3) * sd3);
        if (lane == 0) {
            t0 = fmaf(w_k, d0, t0);
            t1 = fmaf(w_k, d1, t1);
            t2 = fmaf(w_k, d2, t2);
            t3 = fmaf(w_k, d3, t3);
        }
    }
    q4_pdl_trigger();
    if (lane == 0) {
        if (Split) {
            *reinterpret_cast<float4*>(branch_out + r0) = make_float4(t0, t1, t2, t3);
            return;
        }
        const float sg = sigmoid_f32(sh_gate[0]);
        const float4 sv = *reinterpret_cast<const float4*>(sh_out + r0);
        *reinterpret_cast<float4*>(branch_out + r0) = make_float4(
            fmaf(sg, sv.x, t0), fmaf(sg, sv.y, t1), fmaf(sg, sv.z, t2), fmaf(sg, sv.w, t3));
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) q4_moe_nvfp4_down_reduce(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const float* mid_in,                     // [B * 8, 512]
    const int* top8_ids,                     // [B * 8]
    const float* top8_w,                     // [B * 8]
    const float* sh_out,                     // [B, 2048]
    const float* sh_gate,                    // [B]
    float* __restrict__ branch_out) {
    q4_moe_nvfp4_down_reduce_impl<false>(down_u8, down_sc, down_sc2, mid_in, top8_ids, top8_w, sh_out, sh_gate, branch_out);
}

// N2b. Issue `#1664` (Phase A): Zero-Sync Dual-Tier Device-LUT NVFP4 MoE Down + Weighted Reduce + Shared (`0 B` SMEM, `0-ULP` Exact).
extern "C" __global__ void __launch_bounds__(128, 6) q4_moe_nvfp4_down_dual_1664(
    const uint8_t* __restrict__ vram_dn_u8,  // [cap_slots, 2048, 256]
    const uint8_t* __restrict__ vram_dn_sc,  // [cap_slots, 2048, 32] E4M3
    const float* __restrict__ vram_dn_sc2,   // [cap_slots]
    const uint8_t* __restrict__ host_dn_u8,  // [256, 2048, 256] DEVICEMAP
    const uint8_t* __restrict__ host_dn_sc,  // [256, 2048, 32] DEVICEMAP
    const float* __restrict__ host_dn_sc2,   // [256] DEVICEMAP
    const int* __restrict__ slot_lut,        // [256]
    const float* mid_in,                     // [B * 8, 512]
    const int* top8_ids,                     // [B * 8]
    const float* top8_w,                     // [B * 8]
    const float* sh_out,                     // [B, 2048]
    const float* sh_gate,                    // [B]
    float* __restrict__ branch_out) {        // [B, 2048]
    const int tok = static_cast<int>(blockIdx.y);
    mid_in += static_cast<size_t>(tok) * (kQ4TopK * kQ4MoeFf);
    top8_ids += tok * kQ4TopK;
    top8_w += tok * kQ4TopK;
    sh_out += static_cast<size_t>(tok) * kQ4D;
    sh_gate += tok;
    branch_out += static_cast<size_t>(tok) * kQ4D;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 4;
    if (r0 >= kQ4D) return;

    const int orig0 = top8_ids[0];
    const int sorig0 = orig0 & 255;
    const int sl0 = ((orig0 & ~255) == 0) ? slot_lut[sorig0] : -1;
    const bool hit0 = (sl0 >= 0);
    const int exp0 = hit0 ? sl0 : sorig0;
    const uint8_t* d0_u8 = hit0 ? vram_dn_u8 : host_dn_u8;
    const uint8_t* d0_sc = hit0 ? vram_dn_sc : host_dn_sc;
    const float* d0_sc2 = hit0 ? vram_dn_sc2 : host_dn_sc2;
    float w_cur = top8_w[0] * d0_sc2[exp0];
    const size_t eb0 = static_cast<size_t>(exp0) * kQ4D + r0;
    uint2 dv0 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(d0_u8 + (eb0 + 0) * (kQ4MoeFf / 2)) + lane);
    uint2 dv1 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(d0_u8 + (eb0 + 1) * (kQ4MoeFf / 2)) + lane);
    uint2 dv2 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(d0_u8 + (eb0 + 2) * (kQ4MoeFf / 2)) + lane);
    uint2 dv3 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(d0_u8 + (eb0 + 3) * (kQ4MoeFf / 2)) + lane);
    uint8_t sd0_b = q4_ld_u8(d0_sc + (eb0 + 0) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
    uint8_t sd1_b = q4_ld_u8(d0_sc + (eb0 + 1) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
    uint8_t sd2_b = q4_ld_u8(d0_sc + (eb0 + 2) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
    uint8_t sd3_b = q4_ld_u8(d0_sc + (eb0 + 3) * (kQ4MoeFf / 16), static_cast<size_t>(lane));

    q4_pdl_wait();

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const float4* m4 = reinterpret_cast<const float4*>(mid_in + k * kQ4MoeFf) + lane * 4;
        const float4 m0 = m4[0], m1 = m4[1], m2 = m4[2], m3 = m4[3];
        const uint2 c_dv0 = dv0, c_dv1 = dv1, c_dv2 = dv2, c_dv3 = dv3;
        const float sd0 = fp8_e4m3_hw_f32(sd0_b);
        const float sd1 = fp8_e4m3_hw_f32(sd1_b);
        const float sd2 = fp8_e4m3_hw_f32(sd2_b);
        const float sd3 = fp8_e4m3_hw_f32(sd3_b);
        const float w_k = w_cur;
        if (k + 1 < kQ4TopK) {
            const int norig = top8_ids[k + 1];
            const int nsorig = norig & 255;
            const int nsl = ((norig & ~255) == 0) ? slot_lut[nsorig] : -1;
            const bool nhit = (nsl >= 0);
            const int nexp = nhit ? nsl : nsorig;
            const uint8_t* nd_u8 = nhit ? vram_dn_u8 : host_dn_u8;
            const uint8_t* nd_sc = nhit ? vram_dn_sc : host_dn_sc;
            const float* nd_sc2 = nhit ? vram_dn_sc2 : host_dn_sc2;
            w_cur = top8_w[k + 1] * nd_sc2[nexp];
            const size_t neb = static_cast<size_t>(nexp) * kQ4D + r0;
            dv0 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(nd_u8 + (neb + 0) * (kQ4MoeFf / 2)) + lane);
            dv1 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(nd_u8 + (neb + 1) * (kQ4MoeFf / 2)) + lane);
            dv2 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(nd_u8 + (neb + 2) * (kQ4MoeFf / 2)) + lane);
            dv3 = q4_ld_cg_u2(reinterpret_cast<const uint2*>(nd_u8 + (neb + 3) * (kQ4MoeFf / 2)) + lane);
            sd0_b = q4_ld_u8(nd_sc + (neb + 0) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
            sd1_b = q4_ld_u8(nd_sc + (neb + 1) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
            sd2_b = q4_ld_u8(nd_sc + (neb + 2) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
            sd3_b = q4_ld_u8(nd_sc + (neb + 3) * (kQ4MoeFf / 16), static_cast<size_t>(lane));
        }
        const float d0 = warp_sum(dot16_nvfp4_u2_f32(c_dv0, m0, m1, m2, m3) * sd0);
        const float d1 = warp_sum(dot16_nvfp4_u2_f32(c_dv1, m0, m1, m2, m3) * sd1);
        const float d2 = warp_sum(dot16_nvfp4_u2_f32(c_dv2, m0, m1, m2, m3) * sd2);
        const float d3 = warp_sum(dot16_nvfp4_u2_f32(c_dv3, m0, m1, m2, m3) * sd3);
        if (lane == 0) {
            t0 = fmaf(w_k, d0, t0);
            t1 = fmaf(w_k, d1, t1);
            t2 = fmaf(w_k, d2, t2);
            t3 = fmaf(w_k, d3, t3);
        }
    }
    q4_pdl_trigger();
    if (lane == 0) {
        const float sg = sigmoid_f32(sh_gate[0]);
        const float4 sv = *reinterpret_cast<const float4*>(sh_out + r0);
        *reinterpret_cast<float4*>(branch_out + r0) = make_float4(
            fmaf(sg, sv.x, t0), fmaf(sg, sv.y, t1), fmaf(sg, sv.z, t2), fmaf(sg, sv.w, t3));
    }
}

extern "C" __global__ void __launch_bounds__(128, 5) q4_moe_down_only(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const float* mid_in,                     // [B * 8, 512]
    const int* top8_ids,                     // [B * 8]
    const float* top8_w,                     // [B * 8]
    const float* sh_out,                     // [B, 2048]
    const float* sh_gate,                    // [B]
    float* __restrict__ branch_out) {
    q4_moe_nvfp4_down_reduce_impl<true>(down_u8, down_sc, down_sc2, mid_in, top8_ids, top8_w, sh_out, sh_gate, branch_out);
}

extern "C" __global__ void q4_moe_combine(const float* __restrict__ shared,
    const float* __restrict__ gate, float* __restrict__ branch) {
    q4_pdl_wait();
    const int i = blockIdx.y * (kQ4D / 4) + blockIdx.x * blockDim.x + threadIdx.x;
    const float4 sv = reinterpret_cast<const float4*>(shared)[i];
    const float4 t = reinterpret_cast<const float4*>(branch)[i];
    const float sg = sigmoid_f32(gate[blockIdx.y]);
    q4_pdl_trigger();
    reinterpret_cast<float4*>(branch)[i] = make_float4(
        fmaf(sg, sv.x, t.x), fmaf(sg, sv.y, t.y), fmaf(sg, sv.z, t.z), fmaf(sg, sv.w, t.w));
}

// B=8 verify: sort the 64 (token, top-k rank) slots by expert, breaking ties by slot.
// Pair adjacent occurrences of each expert. Bits 0..7 hold the expert, 8..15 the
// original slot, and 16..23 its partner (64 for an unpaired occurrence).
extern "C" __global__ void q4_reuse_plan(const int* ids, int* plan, int live) {
    __shared__ int keys[64];
    q4_pdl_wait();
    const int i = threadIdx.x;
    // Keep all 64 lanes through the barrier. Inactive keys sort after expert 255.
    const int e = i < live ? ids[i] : 256;
    keys[i] = e;
    __syncthreads();
    int rank = 0, before = 0, prev = -1, next = 64;
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        const int other = keys[j];
        rank += (other < e);
        if (other == e && j < i) {
            before++;
            prev = j;
        }
        if (other == e && j > i) next = min(next, j);
    }
    const int mate = (before & 1) ? prev : next;
    if (i < live) plan[rank + before] = e | (i << 8) | (mate << 16);
    q4_pdl_trigger();
}

// The two CTAs for a pair partition channels by parity. Each load of gate/up
// weights then serves both token rows. Singletons use the regular two-row path.
extern "C" __global__ void __launch_bounds__(256, 3) q4_reuse_pair(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2] (gate_sc2, up_sc2)
    const float* x_f32,                      // [B, 2048]
    const int* plan,                         // [64] packed by q4_reuse_plan
    float* __restrict__ mid_out) {

    q4_pdl_wait();
    q4_pdl_trigger();
    const int meta = plan[blockIdx.y];
    const int pair = (meta >> 8) & 255, exp = meta & 255, mate = meta >> 16;

    if (mate < 64) {
        const int lane = threadIdx.x & 31;
        const int r = blockIdx.x * 16 + (threadIdx.x >> 5) * 2 + int(pair > mate);
        const int pair0 = min(pair, mate), pair1 = max(pair, mate);
        const int off = exp * 1024 + r;
        const uint2* wg = reinterpret_cast<const uint2*>(gate_up_u8) + off * 128;
        const uint2* wu = wg + 512 * 128;
        const uint8_t* sg = gate_up_sc + off * 128;
        const uint8_t* su = sg + 512 * 128;
        const float4* xa = reinterpret_cast<const float4*>(x_f32 + (pair0 >> 3) * 2048);
        const float4* xb = reinterpret_cast<const float4*>(x_f32 + (pair1 >> 3) * 2048);
        float ga = 0, ua = 0, gb = 0, ub = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int j = lane + k * 32;
            const uint2 g = q4_ld_cg_u2(wg + j), u = q4_ld_cg_u2(wu + j);
            const float gs = fp8_e4m3_hw_f32(q4_ld_u8(sg, j)), us = fp8_e4m3_hw_f32(q4_ld_u8(su, j));
            const float4 *x = xa + 4 * j, *y = xb + 4 * j;
            ga = fmaf(dot16_nvfp4_u2_f32(g, x[0], x[1], x[2], x[3]), gs, ga);
            ua = fmaf(dot16_nvfp4_u2_f32(u, x[0], x[1], x[2], x[3]), us, ua);
            gb = fmaf(dot16_nvfp4_u2_f32(g, y[0], y[1], y[2], y[3]), gs, gb);
            ub = fmaf(dot16_nvfp4_u2_f32(u, y[0], y[1], y[2], y[3]), us, ub);
        }
        ga = warp_sum(ga) * gate_up_sc2[exp * 2];
        ua = warp_sum(ua) * gate_up_sc2[exp * 2 + 1];
        gb = warp_sum(gb) * gate_up_sc2[exp * 2];
        ub = warp_sum(ub) * gate_up_sc2[exp * 2 + 1];
        if (lane == 0) {
            mid_out[pair0 * 512 + r] = silu_f32(ga) * ua;
            mid_out[pair1 * 512 + r] = silu_f32(gb) * ub;
        }
        return;
    }

    q4_moe_nvfp4_up_swiglu_impl<true>(gate_up_u8, gate_up_sc, gate_up_sc2, x_f32, pair, exp, mid_out);
}

// Each warp computes exactly four results per iteration. Paired slots
// partition the four channels (0,1 vs 2,3), then each evaluates both rows.
template<bool Pair>
__device__ __forceinline__ void q4_down_fixed_impl(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ mid, float* __restrict__ parts, int expert, int p, int mate) {
    constexpr int Steps = leansonic::verified::kQ4DownSteps1544;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int base = blockIdx.x * Steps * 16 + warp * 4 + (Pair && p > mate ? 2 : 0);
    const int first = Pair ? min(p, mate) : p, second = max(p, mate);
    constexpr int R = Pair ? leansonic::verified::kQ4DownPairR1544 : leansonic::verified::kQ4DownSingleR1544;
    const int off = (expert * 2048 + base) * 32 + lane;
    const uint2* wc = reinterpret_cast<const uint2*>(codes) + off;
    const uint8_t* ws = scales + off;
    uint2 w[R];
    uint8_t sc[R];
    #pragma unroll
    for (int j = 0; j < R; j++) {
        w[j] = q4_ld_cg_u2(wc + 32 * j);
        sc[j] = q4_ld_u8(ws, 32 * j);
    }
    q4_pdl_wait();
    const float4* a = reinterpret_cast<const float4*>(mid + first * 512) + lane * 4;
    const float4* b = reinterpret_cast<const float4*>(mid + second * 512) + lane * 4;
    const float4 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    float4 b0, b1, b2, b3;
    if (Pair) {
        b0 = b[0];
        b1 = b[1];
        b2 = b[2];
        b3 = b[3];
    }
    #pragma unroll
    for (int t = 0; t < Steps; t++) {
        float d[4];
        #pragma unroll
        for (int j = 0; j < R; j++) {
            const uint2 v = w[j];
            const float s = fp8_e4m3_hw_f32(sc[j]);
            if (t + 1 < Steps) {
                w[j] = q4_ld_cg_u2(wc + 512 * (t + 1) + 32 * j);
                sc[j] = q4_ld_u8(ws, 512 * (t + 1) + 32 * j);
            }
            d[j] = warp_sum(dot16_nvfp4_u2_f32(v, a0, a1, a2, a3) * s);
            if (Pair) d[j + 2] = warp_sum(dot16_nvfp4_u2_f32(v, b0, b1, b2, b3) * s);
        }
        if (lane == 0) {
            const int r = base + 16 * t;
            if (Pair) {
                *reinterpret_cast<float2*>(parts + first * 2048 + r) = make_float2(d[0], d[1]);
                *reinterpret_cast<float2*>(parts + second * 2048 + r) = make_float2(d[2], d[3]);
            } else
                *reinterpret_cast<float4*>(parts + first * 2048 + r) = make_float4(d[0], d[1], d[2], d[3]);
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 6) q4_down_fix6occ(
    const uint8_t* codes, const uint8_t* scales, const float* mid, const int* plan, float* parts) {
    const int meta = plan[blockIdx.y], e = meta & 255, slot = (meta >> 8) & 255, other = meta >> 16;
    if (other < 64)
        q4_down_fixed_impl<true>(codes, scales, mid, parts, e, slot, other);
    else
        q4_down_fixed_impl<false>(codes, scales, mid, parts, e, slot, slot);
}

// Read the partials in original router order to preserve the sequential FP32 FMAs.
extern "C" __global__ void q4_down_ordered(const float* __restrict__ parts, const int* __restrict__ ids,
                                           const float* __restrict__ weights, const float* __restrict__ sc2,
                                           float* __restrict__ branch) {
    const int tok = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float w[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) w[j] = weights[8 * tok + j] * sc2[ids[8 * tok + j]];
    q4_pdl_wait();
    float4 acc = make_float4(0, 0, 0, 0);
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const float4 v = reinterpret_cast<const float4*>(parts)[(8 * tok + j) * 512 + i];
        acc.x = fmaf(w[j], v.x, acc.x);
        acc.y = fmaf(w[j], v.y, acc.y);
        acc.z = fmaf(w[j], v.z, acc.z);
        acc.w = fmaf(w[j], v.w, acc.w);
    }
    reinterpret_cast<float4*>(branch)[tok * 512 + i] = acc;
    q4_pdl_trigger();
}

// N3. Dual-Tile `BM=128, BK=64` + `ldmatrix.x4` XOR-Swizzled Tensor Core Grouped NVFP4 MoE Up+Gate+SwiGLU -> Fused `mid_bf16` (`#506`).
// - Fuses `BM=128` (`ti` + `ti+1` when `next_exp == exp`, cutting NVFP4 weight reads & PRMT unpacks in HALF!),
// - `BK=64` (`64` barriers vs `128` at `BK=32`!) XOR-swizzled `sA[128][32] + sBg[64][32] + sBu[64][32]` = `33.0 KiB` SMEM -> `2 CTAs/SM` (`100 KiB` carveout!),
// - Writes `uint16_t* mid_bf16` directly (`-160` `f32_to_bf16_vec` launches & `-3.84 GiB` HBM per 16K prefill, `0-ULP` exact!).
// Grid: `(8, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_up_grouped(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2]
    const uint16_t* __restrict__ x_bf16,     // [B, 2048] BF16
    const int* __restrict__ exp_offsets,     // [1283 + total_units128]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    uint16_t* __restrict__ mid_bf16) {       // [B, 8, 512] BF16
    const int u_idx = static_cast<int>(blockIdx.y);
    const int total_units = exp_offsets[1282];
    if (u_idx >= total_units) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;         // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;          // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[128][32];         // 16,384 B (XOR-swizzled: u4_col = c8 ^ (r & 7))
    __shared__ uint32_t sBg[64][32];         //  8,192 B (XOR-swizzled)
    __shared__ uint32_t sBu[64][32];         //  8,192 B (XOR-swizzled)
    __shared__ int s_tok[128], s_slot[128];  //  1,024 B (Total = 33,792 B = 33.00 KiB -> 2 CTAs/SM!)

    const int wr = tid >> 2;                 // 0..63
    const int wblk = tid & 3;                // 0..3 (`16` BF16s = `2` `16B` chunks per `wblk`)
    const size_t w_row_g = static_cast<size_t>(bn + wr);
    const size_t w_row_u = static_cast<size_t>(kQ4MoeFf + bn + wr);
    const int swz_w0 = ((wblk * 2 + 0) ^ (wr & 7)) * 4;
    const int swz_w1 = ((wblk * 2 + 1) ^ (wr & 7)) * 4;

    {
        const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[1283 + u_idx]);
        const int exp = static_cast<int>(pk0 >> 16);
        const int mt0 = static_cast<int>(pk0 & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt0 * 64;
        const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;
        const int p1 = p0 + 64;
        const int cnt1 = (end > p1) ? ((end - p1 < 64) ? (end - p1) : 64) : 0;

        const uint8_t* exp_w = gate_up_u8 + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
        const uint8_t* exp_s = gate_up_sc + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
        const float g_sc2 = gate_up_sc2[exp * 2 + 0];
        const float u_sc2 = gate_up_sc2[exp * 2 + 1];

        if (tid < 64) {
            s_tok[tid] = (tid < cnt0) ? exp_tok_idx[p0 + tid] : -1;
            s_slot[tid] = (tid < cnt0) ? exp_slot_idx[p0 + tid] : 0;
        } else if (tid < 128) {
            const int r1 = tid - 64;
            s_tok[tid] = (r1 < cnt1) ? exp_tok_idx[p1 + r1] : -1;
            s_slot[tid] = (r1 < cnt1) ? exp_slot_idx[p1 + r1] : 0;
        }
        __syncthreads();

        float acc_g[2][4][4];
        float acc_u[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc_g[im][in][0] = acc_g[im][in][1] = acc_g[im][in][2] = acc_g[im][in][3] = 0.0f;
                acc_u[im][in][0] = acc_u[im][in][1] = acc_u[im][in][2] = acc_u[im][in][3] = 0.0f;
            }
        }

        auto store_blk16_swz = [&](uint2 wv, float sc, uint32_t (*dstB)[32]) {
            *reinterpret_cast<uint4*>(&dstB[wr][swz_w0]) = make_uint4(
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >>  4) & 0xFu) * sc),
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 12) & 0xFu) * sc),
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 20) & 0xFu) * sc),
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 28) & 0xFu) * sc));
            *reinterpret_cast<uint4*>(&dstB[wr][swz_w1]) = make_uint4(
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >>  4) & 0xFu) * sc),
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 12) & 0xFu) * sc),
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 20) & 0xFu) * sc),
                q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 28) & 0xFu) * sc));
        };

        uint2 wv_g = q4_ld_stream_u2(reinterpret_cast<const uint2*>(exp_w + w_row_g * (kQ4D / 2) + wblk * 8));
        uint2 wv_u = q4_ld_stream_u2(reinterpret_cast<const uint2*>(exp_w + w_row_u * (kQ4D / 2) + wblk * 8));
        float sc_g = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row_g * (kQ4D / 16) + static_cast<size_t>(wblk)));
        float sc_u = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row_u * (kQ4D / 16) + static_cast<size_t>(wblk)));

        for (int k0 = 0; k0 < kQ4D; k0 += 64) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256; // 0..511 (`64` rows x `8` uint4)
                const int r = idx >> 3;        // 0..63
                const int c8 = idx & 7;        // 0..7
                const int swz = (c8 ^ (r & 7)) * 4;
                const int tok0 = s_tok[r];
                *reinterpret_cast<uint4*>(&sA[r][swz]) = (tok0 >= 0)
                    ? reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok0) * kQ4D + k0 + c8 * 8)[0]
                    : make_uint4(0u, 0u, 0u, 0u);
                if (cnt1 > 0) {
                    const int tok1 = s_tok[64 + r];
                    *reinterpret_cast<uint4*>(&sA[64 + r][swz]) = (tok1 >= 0)
                        ? reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok1) * kQ4D + k0 + c8 * 8)[0]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            store_blk16_swz(wv_g, sc_g, sBg);
            store_blk16_swz(wv_u, sc_u, sBu);
            __syncthreads();

            if (k0 + 64 < kQ4D) {
                const int blk_nxt = ((k0 + 64) >> 4) + wblk;
                wv_g = q4_ld_stream_u2(reinterpret_cast<const uint2*>(exp_w + w_row_g * (kQ4D / 2) + blk_nxt * 8));
                wv_u = q4_ld_stream_u2(reinterpret_cast<const uint2*>(exp_w + w_row_u * (kQ4D / 2) + blk_nxt * 8));
                sc_g = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row_g * (kQ4D / 16) + static_cast<size_t>(blk_nxt)));
                sc_u = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row_u * (kQ4D / 16) + static_cast<size_t>(blk_nxt)));
            }

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c8_base = kk * 2;
                const int ar = wm + (lane & 15);
                const int ac8 = c8_base + (lane >> 4);
                const int aswz = (ac8 ^ (ar & 7)) * 4;
                uint32_t a0_0, a0_1, a0_2, a0_3;
                q4_ldmatrix_x4_b16(a0_0, a0_1, a0_2, a0_3, &sA[ar][aswz]);
                uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
                if (cnt1 > 0) {
                    q4_ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &sA[64 + ar][aswz]);
                }
                #pragma unroll
                for (int in = 0; in < 4; in += 2) {
                    const int rn = wn + in * 8;
                    const int br = rn + ((lane >> 4) * 8) + (lane & 7);
                    const int bc8 = c8_base + ((lane >> 3) & 1);
                    const int bswz = (bc8 ^ (br & 7)) * 4;
                    uint32_t bg0_0, bg0_1, bg1_0, bg1_1;
                    uint32_t bu0_0, bu0_1, bu1_0, bu1_1;
                    q4_ldmatrix_x4_b16(bg0_0, bg0_1, bg1_0, bg1_1, &sBg[br][bswz]);
                    q4_ldmatrix_x4_b16(bu0_0, bu0_1, bu1_0, bu1_1, &sBu[br][bswz]);

                    q4_mma_m16n8k16_bf16(acc_g[0][in][0], acc_g[0][in][1], acc_g[0][in][2], acc_g[0][in][3], a0_0, a0_1, a0_2, a0_3, bg0_0, bg0_1);
                    q4_mma_m16n8k16_bf16(acc_g[0][in + 1][0], acc_g[0][in + 1][1], acc_g[0][in + 1][2], acc_g[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, bg1_0, bg1_1);
                    q4_mma_m16n8k16_bf16(acc_u[0][in][0], acc_u[0][in][1], acc_u[0][in][2], acc_u[0][in][3], a0_0, a0_1, a0_2, a0_3, bu0_0, bu0_1);
                    q4_mma_m16n8k16_bf16(acc_u[0][in + 1][0], acc_u[0][in + 1][1], acc_u[0][in + 1][2], acc_u[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, bu1_0, bu1_1);

                    if (cnt1 > 0) {
                        q4_mma_m16n8k16_bf16(acc_g[1][in][0], acc_g[1][in][1], acc_g[1][in][2], acc_g[1][in][3], a1_0, a1_1, a1_2, a1_3, bg0_0, bg0_1);
                        q4_mma_m16n8k16_bf16(acc_g[1][in + 1][0], acc_g[1][in + 1][1], acc_g[1][in + 1][2], acc_g[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, bg1_0, bg1_1);
                        q4_mma_m16n8k16_bf16(acc_u[1][in][0], acc_u[1][in][1], acc_u[1][in][2], acc_u[1][in][3], a1_0, a1_1, a1_2, a1_3, bu0_0, bu0_1);
                        q4_mma_m16n8k16_bf16(acc_u[1][in + 1][0], acc_u[1][in + 1][1], acc_u[1][in + 1][2], acc_u[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, bu1_0, bu1_1);
                    }
                }
            }
            if (k0 + 64 < kQ4D) {
                __syncthreads();
            }
        }

        const int cnt_im[2] = {cnt0, cnt1};
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            if (cnt_im[im] > 0) {
                const int m0 = wm + gid;
                const int m1 = wm + gid + 8;
                const int base_m = im * 64;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = bn + wn + in * 8 + tid4 * 2;
                    if (m0 < cnt_im[im]) {
                        const size_t o0 = (static_cast<size_t>(s_tok[base_m + m0]) * kQ4TopK + s_slot[base_m + m0]) * kQ4MoeFf;
                        const float v0 = silu_f32(acc_g[im][in][0] * g_sc2) * (acc_u[im][in][0] * u_sc2);
                        const float v1 = silu_f32(acc_g[im][in][1] * g_sc2) * (acc_u[im][in][1] * u_sc2);
                        *reinterpret_cast<uint32_t*>(mid_bf16 + o0 + c0) = q4_pack_bf16x2(v0, v1);
                    }
                    if (m1 < cnt_im[im]) {
                        const size_t o1 = (static_cast<size_t>(s_tok[base_m + m1]) * kQ4TopK + s_slot[base_m + m1]) * kQ4MoeFf;
                        const float v2 = silu_f32(acc_g[im][in][2] * g_sc2) * (acc_u[im][in][2] * u_sc2);
                        const float v3 = silu_f32(acc_g[im][in][3] * g_sc2) * (acc_u[im][in][3] * u_sc2);
                        *reinterpret_cast<uint32_t*>(mid_bf16 + o1 + c0) = q4_pack_bf16x2(v2, v3);
                    }
                }
            }
        }
    }
}

// N4. Hardware-Load-Balanced Dual-Tile `BM=128` + 2-Stage `cp.async.cg` Tensor Core Grouped NVFP4 MoE Down -> deterministic `[B, 8, 2048]`.
// - Dispatches exact `BM=128` units (`exp_offsets[1283 + u]`) dynamically across all SMs (`zero` hot/cold stragglers!),
// - 2-Stage `cp.async.cg` `sA[2][128][16] + sB[2][64][16]` = `25.50 KiB` SMEM -> `2 CTAs/SM` inside `64 KiB` carveout (`64 KiB` L1 intact!),
//   with register-prefetched NVFP4 weights overlapping GDDR7 latency behind Tensor Core `mma.sync` (`100% 0-ULP` exact!).
// Grid: `(32, max_units128)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const uint16_t* __restrict__ mid_bf16,   // [B * 8, 512] BF16
    const float* __restrict__ top8_w,        // [B, 8]
    const int* __restrict__ exp_offsets,     // [1283 + total_units128]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ branch_out) {        // [B, 8, 2048]
    const int u_idx = static_cast<int>(blockIdx.y);
    const int total_units = exp_offsets[1282];
    if (u_idx >= total_units) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[2][128][16];      // 16,384 B (2-stage XOR-swizzled)
    __shared__ uint32_t sB[2][64][16];       //  8,192 B (2-stage XOR-swizzled)
    __shared__ int s_tok[128], s_slot[128];  //  1,024 B
    __shared__ float s_w[128];               //    512 B (Total = 26,112 B = 25.50 KiB -> 2 CTAs/SM inside 64 KiB carveout!)

    const int wr = (tid >> 1) & 63;          // 0..63 (used by tid < 128)
    const int wblk = tid & 1;                // 0..1
    const size_t w_row = static_cast<size_t>(bn + wr);

    {
        const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[1283 + u_idx]);
        const int exp = static_cast<int>(pk0 >> 16);
        const int mt0 = static_cast<int>(pk0 & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt0 * 64;
        const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;
        const int p1 = p0 + 64;
        const int cnt1 = (end > p1) ? ((end - p1 < 64) ? (end - p1) : 64) : 0;

        const uint8_t* exp_w = down_u8 + static_cast<size_t>(exp) * kQ4D * (kQ4MoeFf / 2);
        const uint8_t* exp_s = down_sc + static_cast<size_t>(exp) * kQ4D * (kQ4MoeFf / 16);
        const float d_sc2 = down_sc2[exp];

        if (tid < 64) {
            if (tid < cnt0) {
                const int tk = exp_tok_idx[p0 + tid];
                const int sl = exp_slot_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl] * d_sc2;
            } else {
                s_tok[tid] = -1; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        } else if (tid < 128) {
            const int r1 = tid - 64;
            if (r1 < cnt1) {
                const int tk = exp_tok_idx[p1 + r1];
                const int sl = exp_slot_idx[p1 + r1];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl] * d_sc2;
            } else {
                s_tok[tid] = -1; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;
            }
        }

        const int r_a0 = tid >> 2;           // 0..63
        const int c4_a = tid & 3;            // 0..3
        const int tok0 = s_tok[r_a0];
        const int slt0 = s_slot[r_a0];
        const int tok1 = s_tok[64 + r_a0];
        const int slt1 = s_slot[64 + r_a0];
        const size_t pair0 = (tok0 >= 0) ? (static_cast<size_t>(tok0) * kQ4TopK + slt0) : 0u;
        const size_t pair1 = (tok1 >= 0) ? (static_cast<size_t>(tok1) * kQ4TopK + slt1) : 0u;
        const int swz_a0 = (c4_a ^ ((r_a0 >> 1) & 3)) * 4;
        const int swz_w0 = ((wblk * 2 + 0) ^ ((wr >> 1) & 3)) * 4;
        const int swz_w1 = ((wblk * 2 + 1) ^ ((wr >> 1) & 3)) * 4;

        auto issue_a_stage = [&](int stg, int k0) {
            if (tok0 >= 0) {
                q4_cp_async_16B(&sA[stg][r_a0][swz_a0], mid_bf16 + pair0 * kQ4MoeFf + k0 + c4_a * 8);
            } else {
                *reinterpret_cast<uint4*>(&sA[stg][r_a0][swz_a0]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (cnt1 > 0) {
                if (tok1 >= 0) {
                    q4_cp_async_16B(&sA[stg][64 + r_a0][swz_a0], mid_bf16 + pair1 * kQ4MoeFf + k0 + c4_a * 8);
                } else {
                    *reinterpret_cast<uint4*>(&sA[stg][64 + r_a0][swz_a0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        };

        auto store_b_stage = [&](int stg, uint2 wv, float sc) {
            if (tid < 128) {
                *reinterpret_cast<uint4*>(&sB[stg][wr][swz_w0]) = make_uint4(
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >>  4) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 12) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 20) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 28) & 0xFu) * sc));
                *reinterpret_cast<uint4*>(&sB[stg][wr][swz_w1]) = make_uint4(
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >>  4) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 12) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 20) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 28) & 0xFu) * sc));
            }
        };

        constexpr int n_stages = leansonic::verified::kQ4MoeStages32_1544; // 16
        issue_a_stage(0, 0);
        uint2 wv_pf = make_uint2(0u, 0u);
        float sc_pf = 0.0f;
        if (tid < 128) {
            const int blk0 = wblk;
            wv_pf = q4_ld_stream_u2(reinterpret_cast<const uint2*>(exp_w + w_row * (kQ4MoeFf / 2) + blk0 * 8));
            sc_pf = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row * (kQ4MoeFf / 16) + static_cast<size_t>(blk0)));
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        store_b_stage(0, wv_pf, sc_pf);
        __syncthreads();

        for (int st = 0; st < n_stages; ++st) {
            const int cur = st & 1;
            const int nxt = (st + 1) & 1;
            if (st + 1 < n_stages) {
                const int k_nxt = (st + 1) * 32;
                issue_a_stage(nxt, k_nxt);
                if (tid < 128) {
                    const int blk_nxt = (k_nxt >> 4) + wblk;
                    wv_pf = q4_ld_stream_u2(reinterpret_cast<const uint2*>(exp_w + w_row * (kQ4MoeFf / 2) + blk_nxt * 8));
                    sc_pf = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row * (kQ4MoeFf / 16) + static_cast<size_t>(blk_nxt)));
                }
            }

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int c4_base = kk * 2;
                const int ar = wm + (lane & 15);
                const int ac4 = c4_base + (lane >> 4);
                const int aswz = (ac4 ^ ((ar >> 1) & 3)) * 4;
                uint32_t a0_0, a0_1, a0_2, a0_3;
                q4_ldmatrix_x4_b16(a0_0, a0_1, a0_2, a0_3, &sA[cur][ar][aswz]);
                uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
                if (cnt1 > 0) {
                    q4_ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &sA[cur][64 + ar][aswz]);
                }
                #pragma unroll
                for (int in = 0; in < 4; in += 2) {
                    const int rn = wn + in * 8;
                    const int br = rn + ((lane >> 4) * 8) + (lane & 7);
                    const int bc4 = c4_base + ((lane >> 3) & 1);
                    const int bswz = (bc4 ^ ((br >> 1) & 3)) * 4;
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[cur][br][bswz]);

                    q4_mma_m16n8k16_bf16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                    q4_mma_m16n8k16_bf16(acc[0][in + 1][0], acc[0][in + 1][1], acc[0][in + 1][2], acc[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                    if (cnt1 > 0) {
                        q4_mma_m16n8k16_bf16(acc[1][in][0], acc[1][in][1], acc[1][in][2], acc[1][in][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                        q4_mma_m16n8k16_bf16(acc[1][in + 1][0], acc[1][in + 1][1], acc[1][in + 1][2], acc[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                    }
                }
            }
            if (st + 1 < n_stages) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                store_b_stage(nxt, wv_pf, sc_pf);
                __syncthreads();
            }
        }

        const int cnt_im[2] = {cnt0, cnt1};
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            if (cnt_im[im] > 0) {
                const int m0 = wm + gid;
                const int m1 = wm + gid + 8;
                const int base_m = im * 64;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = bn + wn + in * 8 + tid4 * 2;
                    if (m0 < cnt_im[im]) {
                        const float w0 = s_w[base_m + m0];
                        const size_t o0 = (static_cast<size_t>(s_tok[base_m + m0]) * kQ4TopK + s_slot[base_m + m0]) * kQ4D;
                        *reinterpret_cast<float2*>(branch_out + o0 + c0) = make_float2(w0 * acc[im][in][0], w0 * acc[im][in][1]);
                    }
                    if (m1 < cnt_im[im]) {
                        const float w1 = s_w[base_m + m1];
                        const size_t o1 = (static_cast<size_t>(s_tok[base_m + m1]) * kQ4TopK + s_slot[base_m + m1]) * kQ4D;
                        *reinterpret_cast<float2*>(branch_out + o1 + c0) = make_float2(w1 * acc[im][in][2], w1 * acc[im][in][3]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Phase 9 (v2.9.0 / Issue #516): Native SM120a 2-Term `mxf4nvf4.block_scale`
// (`1,160 TFLOPS`) Grouped NVFP4 MoE Prefill Suite (`2 CTAs/SM`, `<= 28.5 KiB` SMEM)
// ============================================================================
namespace q4_mxf4 {

__device__ __forceinline__ float ue4m3_to_f32_exact(uint32_t b) {
    b &= 0x7Fu;
    if (b == 0u || b == 0x7Fu) return 0.0f;
    if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
    return __uint_as_float((b + (120u << 3)) << 20);
}

__device__ __forceinline__ uint8_t cvt_f32_to_ue4m3_byte(float x) {
    if (!(x > 0.0f)) return 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(pair) : "f"(x), "f"(0.0f));
    const uint32_t raw = static_cast<uint32_t>(pair & 0x7Fu);
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#else
    if (x >= 448.0f) return 0x7Eu;
    const uint32_t bits = __float_as_uint(x);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -6) {
        const uint32_t q = static_cast<uint32_t>(rintf(x * 512.0f));
        return static_cast<uint8_t>(q > 7u ? 8u : q);
    }
    const uint32_t round_bit = (mant >> 19) & 1u;
    const uint32_t sticky = (mant & 0x7FFFFu) != 0u ? 1u : 0u;
    uint32_t m3 = mant >> 20;
    uint32_t e4 = static_cast<uint32_t>(exp + 7);
    if (round_bit && (sticky || (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) { m3 = 0u; e4 += 1u; }
    }
    const uint32_t raw = (e4 << 3) | m3;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#endif
}

__device__ __forceinline__ uint32_t f32_to_e2m1_sw(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return sgn | m;
}

__device__ __forceinline__ uint2 pack_e2m1_subblock16(const float (&x)[16], float inv) {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) || (__CUDA_ARCH__ == 1210 && (defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))))
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint16_t c0, c1;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
            : "=h"(c0) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
            : "=h"(c1) : "f"(x[j + 4] * inv), "f"(x[j + 12] * inv));
        w0 |= static_cast<uint32_t>(c0 & 0xFFu) << (8 * j);
        w1 |= static_cast<uint32_t>(c1 & 0xFFu) << (8 * j);
    }
#else
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = f32_to_e2m1_sw(x[j] * inv) | (f32_to_e2m1_sw(x[j + 8] * inv) << 4);
        const uint32_t b1 = f32_to_e2m1_sw(x[j + 4] * inv) | (f32_to_e2m1_sw(x[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
#endif
    return make_uint2(w0, w1);
}

__device__ __forceinline__ uint32_t interleave_nvfp4_sub_sel(uint32_t lo32, uint32_t hi32, uint32_t prmt_sel) {
    const uint32_t p = __byte_perm(lo32, hi32, prmt_sel);
    return (p & 0xF00FF00Fu) | ((p << 4) & 0x0F000F00u) | ((p >> 4) & 0x00F000F0u);
}

__device__ __forceinline__ uint32_t sanitize_ue4m3x4(uint32_t raw) {
    const uint32_t v = raw & 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}

__device__ __forceinline__ void cp_async16_cg_pred(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = valid ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async8_ca_pred(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
#else
    *reinterpret_cast<uint2*>(smem_dst) = valid ? *reinterpret_cast<const uint2*>(gmem_src) : make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async4_ca(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sa), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async4_ca_pred(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
#else
    *reinterpret_cast<uint32_t*>(smem_dst) = valid ? *reinterpret_cast<const uint32_t*>(gmem_src) : 0u;
#endif
}

__device__ __forceinline__ void mma_nvfp4_sm120_m16n8k64(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) || (__CUDA_ARCH__ == 1210 && (defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))))
    constexpr unsigned short kId = leansonic::verified::kQ4ZeroU16_1544;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

} // namespace q4_mxf4

// N5. 1-Pass Register-Cached 2-Term `(x_hi + x_lo)` NVFP4 Activation Quantizer (`#516`).
// - `cols == 2048` (`is_bf16 == 0`): `Grid: (n_rows, 1)`, `Block: 128` (`1` CTA = `1` row, `16` floats/thread in regs).
// - `cols == 512`  (`is_bf16 != 0`): `Grid: (ceil(n_rows / 4), 1)`, `Block: 128` (`1` warp = `1` row, `0` barriers!).
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_quant_nvfp4_2term(
    const void* src_ptr,                      // PDL upstream: no __restrict__
    uint2* __restrict__ out_codes_u64,        // [n_rows, 2 * (cols / 16)]
    uint2* __restrict__ out_sc_u64,           // [n_rows, cols / 64]
    float* __restrict__ out_gs,               // [n_rows]
    int32_t n_rows,
    int32_t cols,
    int32_t is_bf16) {
    using namespace q4_mxf4;
    q4_pdl_wait();
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (is_bf16 != 0) {
        // `cols == 512` (`nb = 32`, `n64 = 8`): 1 warp = 1 full row, 4 rows/CTA, 0 __syncthreads()!
        const int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
        if (r >= n_rows) {
            q4_pdl_trigger();
            return;
        }
        const uint4* xr_bf16 = reinterpret_cast<const uint4*>(src_ptr) + static_cast<size_t>(r) * 64u + lane * 2;
        float x[16];
        float bm = 0.0f;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 v = xr_bf16[q];
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
                const float b = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16));
                x[8 * q + 2 * w + 0] = a;
                x[8 * q + 2 * w + 1] = b;
                bm = fmaxf(bm, fmaxf(fabsf(a), fabsf(b)));
            }
        }
        const float amax = warp_max(bm);
        const float g_tok = amax * (1.0f / 2688.0f);
        if (lane == 0) out_gs[r] = g_tok;
        const float inv_g = (amax > 0.0f) ? ptx_rcp(g_tok) : 0.0f;

        const uint8_t sb0 = cvt_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
        const float sd0 = ue4m3_to_f32_exact(sb0) * g_tok;
        const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
        const uint2 w0 = pack_e2m1_subblock16(x, inv0);

        float m2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b0 = (w0.x >> (8 * j)) & 0xFFu;
            const uint32_t b1 = (w0.y >> (8 * j)) & 0xFFu;
            x[j]      -= nvfp4_e2m1_prmt_f32(b0 & 0xFu) * sd0;
            x[j + 8]  -= nvfp4_e2m1_prmt_f32(b0 >> 4)   * sd0;
            x[j + 4]  -= nvfp4_e2m1_prmt_f32(b1 & 0xFu) * sd0;
            x[j + 12] -= nvfp4_e2m1_prmt_f32(b1 >> 4)   * sd0;
            m2 = fmaxf(m2, fmaxf(fmaxf(fabsf(x[j]), fabsf(x[j + 8])), fmaxf(fabsf(x[j + 4]), fabsf(x[j + 12]))));
        }
        const uint8_t sb1 = cvt_f32_to_ue4m3_byte(m2 * inv_g * (1.0f / 6.0f));
        const float sd1 = ue4m3_to_f32_exact(sb1) * g_tok;
        const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
        const uint2 w1 = pack_e2m1_subblock16(x, inv1);

        uint2* row_codes = out_codes_u64 + static_cast<size_t>(r) * 64u;
        const int ks64 = lane >> 2;
        const int sub4 = lane & 3;
        row_codes[(2 * ks64) * 4 + sub4] = w0;
        row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;

        const uint32_t sb0_u = sb0;
        const uint32_t sb1_u = sb1;
        uint32_t p0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
        p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
        uint32_t p1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
        p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2) << 16;
        if ((lane & 3) == 0) {
            out_sc_u64[static_cast<size_t>(r) * 8u + ks64] = make_uint2(p0, p1);
        }
        q4_pdl_trigger();
        return;
    }

    // `cols == 2048` (`nb = 128`, `n64 = 32`): 1 CTA (128 threads) = 1 row.
    __shared__ float sm_wmax[4];
    __shared__ float sm_gtok[2];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) {
        q4_pdl_trigger();
        return;
    }
    const int nb = cols >> 4;
    const int n64 = cols >> 6;
    const float4* xr4 = reinterpret_cast<const float4*>(src_ptr) + static_cast<size_t>(r) * (cols >> 2) + tid * 4;
    float x[16];
    float bm = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 v = xr4[q];
        x[4 * q + 0] = v.x;
        x[4 * q + 1] = v.y;
        x[4 * q + 2] = v.z;
        x[4 * q + 3] = v.w;
        bm = fmaxf(bm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float wmax = warp_max(bm);
    if (lane == 0) sm_wmax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float amax = (lane < 4) ? sm_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            const float g_tok = amax * (1.0f / 2688.0f);
            out_gs[r] = g_tok;
            sm_gtok[0] = g_tok;
            sm_gtok[1] = (amax > 0.0f) ? ptx_rcp(g_tok) : 0.0f;
        }
    }
    __syncthreads();

    const float g_tok = sm_gtok[0];
    const float inv_g = sm_gtok[1];
    const uint8_t sb0 = cvt_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
    const float sd0 = ue4m3_to_f32_exact(sb0) * g_tok;
    const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
    const uint2 w0 = pack_e2m1_subblock16(x, inv0);

    float m2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (w0.x >> (8 * j)) & 0xFFu;
        const uint32_t b1 = (w0.y >> (8 * j)) & 0xFFu;
        x[j]      -= nvfp4_e2m1_prmt_f32(b0 & 0xFu) * sd0;
        x[j + 8]  -= nvfp4_e2m1_prmt_f32(b0 >> 4)   * sd0;
        x[j + 4]  -= nvfp4_e2m1_prmt_f32(b1 & 0xFu) * sd0;
        x[j + 12] -= nvfp4_e2m1_prmt_f32(b1 >> 4)   * sd0;
        m2 = fmaxf(m2, fmaxf(fmaxf(fabsf(x[j]), fabsf(x[j + 8])), fmaxf(fabsf(x[j + 4]), fabsf(x[j + 12]))));
    }
    const uint8_t sb1 = cvt_f32_to_ue4m3_byte(m2 * inv_g * (1.0f / 6.0f));
    const float sd1 = ue4m3_to_f32_exact(sb1) * g_tok;
    const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
    const uint2 w1 = pack_e2m1_subblock16(x, inv1);

    uint2* row_codes = out_codes_u64 + static_cast<size_t>(r) * (2 * nb);
    const int ks64 = tid >> 2;
    const int sub4 = tid & 3;
    row_codes[(2 * ks64) * 4 + sub4] = w0;
    row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;

    const uint32_t sb0_u = sb0;
    const uint32_t sb1_u = sb1;
    uint32_t p0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2) << 16;
    uint32_t p1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2) << 16;
    if ((lane & 3) == 0) {
        out_sc_u64[static_cast<size_t>(r) * n64 + ks64] = make_uint2(p0, p1);
    }
    q4_pdl_trigger();
}

// N6. Native SM120a 2-Term `mxf4nvf4.block_scale` (`m16n8k64`) Grouped NVFP4 MoE Up+Gate+SwiGLU (`#516`).
// - `28.50 KiB` 2-stage `cp.async` SMEM -> `2 CTAs/SM` (`16` warps/SM) inside default `64 KiB` carveout (`64 KiB` L1 intact!).
// - Coalesced `uint4` (`16 B` = `8` BF16s) epilogue via zero-overhead union overlay.
// Grid: `(8, nvfp4_up_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_up_mxf4(
    const uint4* __restrict__ gate_up_u128,   // [256, 1024, 64]
    const uint32_t* __restrict__ gate_up_sc4, // [256, 1024, 32]
    const float* __restrict__ gate_up_sc2,    // [256, 2]
    const uint4* __restrict__ x_codes_u128,   // [B, 128] (2-term: 4 uint4s per ks64)
    const uint2* __restrict__ x_sc_u64,       // [B, 32]
    const float* __restrict__ x_gs,           // [B]
    const int* __restrict__ exp_offsets,      // [1283 + total_units128]
    const int* __restrict__ exp_tok_idx,      // [B * 8]
    const int* __restrict__ exp_slot_idx,     // [B * 8]
    uint16_t* __restrict__ mid_bf16) {        // [B, 8, 512] BF16
    using namespace q4_mxf4;
    const int u_idx = static_cast<int>(blockIdx.y);
    const int total_units = exp_offsets[1282];
    if (u_idx >= total_units) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;                // 0..3 (4 weight-row warps x 16 = 64 gate + 64 up)
    const int wt = warp & 1;                 // 0..1 (2 token warps x 64 = 128 tokens)
    const int g = lane >> 2;                 // 0..7
    const int t = lane & 3;                  // 0..3
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ union {
        struct {
            uint4 sm_w[2][128][2];           //  8,192 B
            uint4 sm_x[2][128][4];           // 16,384 B
            uint32_t sm_wsc[2][128];         //  1,024 B
            uint2 sm_xsc[2][128];            //  2,048 B (27,648 B)
        } p;
        uint32_t sm_ep[128][33];             // 16,896 B (<= 27,648 B -> 0 B extra SMEM!)
    } u;
    __shared__ int s_tok[128], s_slot[128];  //  1,024 B
    __shared__ float s_xgs[128];             //    512 B (Total = 29,184 B = 28.50 KiB <= 32 KiB -> 2 CTAs/SM!)

    const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[1283 + u_idx]);
    const int exp = static_cast<int>(pk0 >> 16);
    const int mt0 = static_cast<int>(pk0 & 0xFFFFu);
    const int beg = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    const int p0 = beg + mt0 * 64;
    const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;
    const int p1 = p0 + 64;
    const int cnt1 = (end > p1) ? ((end - p1 < 64) ? (end - p1) : 64) : 0;

    const float g_sc2 = gate_up_sc2[exp * 2 + 0];
    const float u_sc2 = gate_up_sc2[exp * 2 + 1];

    if (tid < 64) {
        if (tid < cnt0) {
            const int tk = exp_tok_idx[p0 + tid];
            s_tok[tid] = tk;
            s_slot[tid] = exp_slot_idx[p0 + tid];
            s_xgs[tid] = x_gs[tk];
        } else {
            s_tok[tid] = -1; s_slot[tid] = 0; s_xgs[tid] = 0.0f;
        }
    } else if (tid < 128) {
        const int r1 = tid - 64;
        if (r1 < cnt1) {
            const int tk = exp_tok_idx[p1 + r1];
            s_tok[tid] = tk;
            s_slot[tid] = exp_slot_idx[p1 + r1];
            s_xgs[tid] = x_gs[tk];
        } else {
            s_tok[tid] = -1; s_slot[tid] = 0; s_xgs[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Weight producer indices (`256` threads = `128` rows x `2` uint4)
    const int w_loc = tid >> 1;              // 0..127 (`0..63` gate, `64..127` up)
    const int wq2 = tid & 1;                 // 0..1
    const size_t w_row_glob = static_cast<size_t>(exp) * (2 * kQ4MoeFf)
        + static_cast<size_t>((w_loc < 64) ? (bn + w_loc) : (kQ4MoeFf + bn + (w_loc - 64)));
    const int w_swz = wq2 ^ ((w_loc >> 2) & 1);

    const size_t wsc_row_glob = (tid < 128)
        ? (static_cast<size_t>(exp) * (2 * kQ4MoeFf)
           + static_cast<size_t>((tid < 64) ? (bn + tid) : (kQ4MoeFf + bn + (tid - 64))))
        : 0u;

    // Activation producer indices (`2` passes of `64` rows x `4` uint4)
    const int xr0 = tid >> 2;                // 0..63
    const int xq4 = tid & 3;                 // 0..3
    const int x_swz = xq4 ^ ((xr0 >> 1) & 3);
    const int tok_a0 = s_tok[xr0];
    const int tok_a1 = s_tok[64 + xr0];
    const int xr_sc = (tid >= 128) ? (tid - 128) : 0;
    const int tok_sc = (tid >= 128) ? s_tok[xr_sc] : -1;

    auto issue_stage = [&](int st, int ks64) {
        q4_cp_async_16B(&u.p.sm_w[st][w_loc][w_swz], gate_up_u128 + w_row_glob * 64u + ks64 * 2 + wq2);
        cp_async16_cg_pred(
            &u.p.sm_x[st][xr0][x_swz],
            x_codes_u128 + static_cast<size_t>(tok_a0 >= 0 ? tok_a0 : 0) * 128u + ks64 * 4 + xq4,
            tok_a0 >= 0);
        if (cnt1 > 0) {
            cp_async16_cg_pred(
                &u.p.sm_x[st][64 + xr0][x_swz],
                x_codes_u128 + static_cast<size_t>(tok_a1 >= 0 ? tok_a1 : 0) * 128u + ks64 * 4 + xq4,
                tok_a1 >= 0);
        }
        if (tid < 128) {
            cp_async4_ca(&u.p.sm_wsc[st][tid], gate_up_sc4 + wsc_row_glob * 32u + ks64);
        } else if (xr_sc < 64 || cnt1 > 0) {
            cp_async8_ca_pred(
                &u.p.sm_xsc[st][xr_sc],
                x_sc_u64 + static_cast<size_t>(tok_sc >= 0 ? tok_sc : 0) * 32u + ks64,
                tok_sc >= 0);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    float acc_g[8][4] = {};
    float acc_u[8][4] = {};
    const int live_wt = (wt == 0) ? cnt0 : cnt1;

    constexpr int kStages = leansonic::verified::kQ4DStages64_1544; // 32
    issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
    __syncthreads();

    for (int ks64 = 0; ks64 < kStages; ++ks64) {
        const int cur = ks64 & 1;
        const int nxt = cur ^ 1;
        if (ks64 + 1 < kStages) {
            issue_stage(nxt, ks64 + 1);
        }

        if (live_wt > 0) {
            const int rg_base = wr * 16;
            const int ru_base = 64 + wr * 16;
            const int lr_g = rg_base + (lane & 15);
            const int lr_u = ru_base + (lane & 15);
            const int col_g = (lane >> 4) ^ ((lr_g >> 2) & 1);
            const int col_u = (lane >> 4) ^ ((lr_u >> 2) & 1);

            uint32_t ug0, ug1, ug2, ug3;
            uint32_t uu0, uu1, uu2, uu3;
            q4_ldmatrix_x4_b16(ug0, ug1, ug2, ug3, &u.p.sm_w[cur][lr_g][col_g]);
            q4_ldmatrix_x4_b16(uu0, uu1, uu2, uu3, &u.p.sm_w[cur][lr_u][col_u]);

            const uint32_t wag0 = interleave_nvfp4_sub_sel(ug0, __shfl_xor_sync(0xFFFFFFFFu, ug0, 1), prmt_ldsm);
            const uint32_t wag1 = interleave_nvfp4_sub_sel(ug1, __shfl_xor_sync(0xFFFFFFFFu, ug1, 1), prmt_ldsm);
            const uint32_t wag2 = interleave_nvfp4_sub_sel(ug2, __shfl_xor_sync(0xFFFFFFFFu, ug2, 1), prmt_ldsm);
            const uint32_t wag3 = interleave_nvfp4_sub_sel(ug3, __shfl_xor_sync(0xFFFFFFFFu, ug3, 1), prmt_ldsm);

            const uint32_t wau0 = interleave_nvfp4_sub_sel(uu0, __shfl_xor_sync(0xFFFFFFFFu, uu0, 1), prmt_ldsm);
            const uint32_t wau1 = interleave_nvfp4_sub_sel(uu1, __shfl_xor_sync(0xFFFFFFFFu, uu1, 1), prmt_ldsm);
            const uint32_t wau2 = interleave_nvfp4_sub_sel(uu2, __shfl_xor_sync(0xFFFFFFFFu, uu2, 1), prmt_ldsm);
            const uint32_t wau3 = interleave_nvfp4_sub_sel(uu3, __shfl_xor_sync(0xFFFFFFFFu, uu3, 1), prmt_ldsm);

            const uint32_t wsfa_g = sanitize_ue4m3x4(u.p.sm_wsc[cur][rg_base + sfa_row]);
            const uint32_t wsfa_u = sanitize_ue4m3x4(u.p.sm_wsc[cur][ru_base + sfa_row]);

            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                if (nt * 8 < live_wt) {
                    const int tok_b0 = wt * 64 + nt * 8;
                    const uint2 xsc0 = u.p.sm_xsc[cur][tok_b0 + g];
                    const bool has1 = ((nt + 1) * 8 < live_wt);
                    const uint2 xsc1 = has1 ? u.p.sm_xsc[cur][tok_b0 + 8 + g] : make_uint2(0u, 0u);
                    const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);

                    #pragma unroll
                    for (int term = 0; term < 2; ++term) {
                        const int col_x = (2 * term + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                        uint32_t b00, b01, b10, b11;
                        q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p.sm_x[cur][lr_x][col_x]);
                        const uint32_t sfb0 = (term == 0) ? xsc0.x : xsc0.y;
                        mma_nvfp4_sm120_m16n8k64(acc_g[nt], wag0, wag1, wag2, wag3, b00, b01, wsfa_g, sfb0);
                        mma_nvfp4_sm120_m16n8k64(acc_u[nt], wau0, wau1, wau2, wau3, b00, b01, wsfa_u, sfb0);
                        if (has1) {
                            const uint32_t sfb1 = (term == 0) ? xsc1.x : xsc1.y;
                            mma_nvfp4_sm120_m16n8k64(acc_g[nt + 1], wag0, wag1, wag2, wag3, b10, b11, wsfa_g, sfb1);
                            mma_nvfp4_sm120_m16n8k64(acc_u[nt + 1], wau0, wau1, wau2, wau3, b10, b11, wsfa_u, sfb1);
                        }
                    }
                }
            }
        }

        if (ks64 + 1 < kStages) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
            __syncthreads();
        }
    }

    __syncthreads();
    if (live_wt > 0) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok_in_wt = nt * 8 + 2 * t + c;
                const int tok_loc = wt * 64 + tok_in_wt;
                const float xgs = (tok_in_wt < live_wt) ? s_xgs[tok_loc] : 0.0f;
                const float sg = g_sc2 * xgs;
                const float su = u_sc2 * xgs;
                const float v0 = (tok_in_wt < live_wt)
                    ? (silu_f32(acc_g[nt][c] * sg) * (acc_u[nt][c] * su))
                    : 0.0f;
                const float v1 = (tok_in_wt < live_wt)
                    ? (silu_f32(acc_g[nt][2 + c] * sg) * (acc_u[nt][2 + c] * su))
                    : 0.0f;
                const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
                const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
                if (tok_in_wt < live_wt && (g & 1) == 0) {
                    u.sm_ep[tok_loc][(wr * 16 + g) >> 1] = q4_pack_bf16x2(v0, v0_odd);
                    u.sm_ep[tok_loc][(wr * 16 + 8 + g) >> 1] = q4_pack_bf16x2(v1, v1_odd);
                }
            }
        }
    }
    __syncthreads();

    // Coalesced `uint4` (`16 B` = `8` BF16s) stores per `(tok, slot)` row!
    const int ep_r = tid >> 2;               // 0..63
    const int ep_q = tid & 3;                // 0..3 (`ep_q * 4` u32 = `16` BF16s? Wait: `32` u32 = `64` BF16s -> `8` uint4s per row!)
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int col_u4 = ep_q * 2 + s;     // 0..7 (`8` uint4s = `32` u32 = `64` BF16s!)
        if (ep_r < cnt0) {
            const size_t o0 = (static_cast<size_t>(s_tok[ep_r]) * kQ4TopK + s_slot[ep_r]) * kQ4MoeFf + bn + col_u4 * 8;
            const uint32_t* sr0 = &u.sm_ep[ep_r][col_u4 * 4];
            *reinterpret_cast<uint4*>(mid_bf16 + o0) = make_uint4(sr0[0], sr0[1], sr0[2], sr0[3]);
        }
        if (ep_r < cnt1) {
            const size_t o1 = (static_cast<size_t>(s_tok[64 + ep_r]) * kQ4TopK + s_slot[64 + ep_r]) * kQ4MoeFf + bn + col_u4 * 8;
            const uint32_t* sr1 = &u.sm_ep[64 + ep_r][col_u4 * 4];
            *reinterpret_cast<uint4*>(mid_bf16 + o1) = make_uint4(sr1[0], sr1[1], sr1[2], sr1[3]);
        }
    }
}

// N7. Native SM120a 2-Term `mxf4nvf4.block_scale` (`m16n8k64`) Grouped NVFP4 MoE Down -> `[B, 8, 2048]` (`#516`).
// - `23.50 KiB` 2-stage `cp.async` SMEM -> `2 CTAs/SM` (`16` warps/SM) inside default `64 KiB` carveout (`64 KiB` L1 intact!).
// - Coalesced `float4` (`16 B`) epilogue via zero-overhead union overlay.
// Grid: `(32, nvfp4_down_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_down_mxf4(
    const uint4* __restrict__ down_u128,      // [256, 2048, 16]
    const uint32_t* __restrict__ down_sc4,    // [256, 2048, 8]
    const float* __restrict__ down_sc2,       // [256]
    const uint4* __restrict__ mid_codes_u128, // [B * 8, 32] (2-term: 4 uint4s per ks64)
    const uint2* __restrict__ mid_sc_u64,     // [B * 8, 8]
    const float* __restrict__ mid_gs,         // [B * 8]
    const float* __restrict__ top8_w,         // [B * 8]
    const int* __restrict__ exp_offsets,      // [1283 + total_units128]
    const int* __restrict__ exp_tok_idx,      // [B * 8]
    const int* __restrict__ exp_slot_idx,     // [B * 8]
    float* __restrict__ branch_out) {         // [B, 8, 2048] packed BF16 (as uint16_t*)
    using namespace q4_mxf4;
    const int u_idx = static_cast<int>(blockIdx.y);
    const int total_units = exp_offsets[1282];
    if (u_idx >= total_units) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;                // 0..3 (4 weight-row warps x 16 = 64 rows)
    const int wt = warp & 1;                 // 0..1 (2 token warps x 64 = 128 pairs)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ union {
        struct {
            uint4 sm_w[2][64][2];            //  4,096 B
            uint4 sm_x[2][128][4];           // 16,384 B
            uint32_t sm_wsc[2][64];          //    512 B
            uint2 sm_xsc[2][128];            //  2,048 B (23,040 B)
        } p;
        float sm_ep[64][65];                 // 16,640 B (<= 23,040 B -> 0 B extra SMEM!)
    } u;
    __shared__ int s_pair[128];              //    512 B
    __shared__ float s_tot_sc[128];          //    512 B (Total = 24,064 B = 23.50 KiB <= 32 KiB -> 2 CTAs/SM!)

    const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[1283 + u_idx]);
    const int exp = static_cast<int>(pk0 >> 16);
    const int mt0 = static_cast<int>(pk0 & 0xFFFFu);
    const int beg = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    const int p0 = beg + mt0 * 64;
    const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;
    const int p1 = p0 + 64;
    const int cnt1 = (end > p1) ? ((end - p1 < 64) ? (end - p1) : 64) : 0;
    const float d_sc2 = down_sc2[exp];

    if (tid < 64) {
        if (tid < cnt0) {
            const int pr = exp_tok_idx[p0 + tid] * kQ4TopK + exp_slot_idx[p0 + tid];
            s_pair[tid] = pr;
            s_tot_sc[tid] = top8_w[pr] * d_sc2 * mid_gs[pr];
        } else {
            s_pair[tid] = -1; s_tot_sc[tid] = 0.0f;
        }
    } else if (tid < 128) {
        const int r1 = tid - 64;
        if (r1 < cnt1) {
            const int pr = exp_tok_idx[p1 + r1] * kQ4TopK + exp_slot_idx[p1 + r1];
            s_pair[tid] = pr;
            s_tot_sc[tid] = top8_w[pr] * d_sc2 * mid_gs[pr];
        } else {
            s_pair[tid] = -1; s_tot_sc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int w_loc = (tid >> 1) & 63;
    const int wq2 = tid & 1;
    const size_t w_row_glob = static_cast<size_t>(exp) * kQ4D + static_cast<size_t>(bn + w_loc);
    const int w_swz = wq2 ^ ((w_loc >> 2) & 1);
    const size_t wsc_row_glob = (tid < 64) ? (static_cast<size_t>(exp) * kQ4D + static_cast<size_t>(bn + tid)) : 0u;

    const int xr0 = tid >> 2;
    const int xq4 = tid & 3;
    const int x_swz = xq4 ^ ((xr0 >> 1) & 3);
    const int pr_a0 = s_pair[xr0];
    const int pr_a1 = s_pair[64 + xr0];
    const int xr_sc = (tid >= 128) ? (tid - 128) : 0;
    const int pr_sc = (tid >= 128) ? s_pair[xr_sc] : -1;

    auto issue_stage = [&](int st, int ks64) {
        if (tid < 128) {
            q4_cp_async_16B(&u.p.sm_w[st][w_loc][w_swz], down_u128 + w_row_glob * 16u + ks64 * 2 + wq2);
        }
        cp_async16_cg_pred(
            &u.p.sm_x[st][xr0][x_swz],
            mid_codes_u128 + static_cast<size_t>(pr_a0 >= 0 ? pr_a0 : 0) * 32u + ks64 * 4 + xq4,
            pr_a0 >= 0);
        if (cnt1 > 0) {
            cp_async16_cg_pred(
                &u.p.sm_x[st][64 + xr0][x_swz],
                mid_codes_u128 + static_cast<size_t>(pr_a1 >= 0 ? pr_a1 : 0) * 32u + ks64 * 4 + xq4,
                pr_a1 >= 0);
        }
        if (tid < 64) {
            cp_async4_ca(&u.p.sm_wsc[st][tid], down_sc4 + wsc_row_glob * 8u + ks64);
        } else if (tid >= 128 && (xr_sc < 64 || cnt1 > 0)) {
            cp_async8_ca_pred(
                &u.p.sm_xsc[st][xr_sc],
                mid_sc_u64 + static_cast<size_t>(pr_sc >= 0 ? pr_sc : 0) * 8u + ks64,
                pr_sc >= 0);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    float acc[8][4] = {};
    const int live_wt = (wt == 0) ? cnt0 : cnt1;

    constexpr int kStages = leansonic::verified::kQ4MoeStages64_1544; // 8
    issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
    __syncthreads();

    for (int ks64 = 0; ks64 < kStages; ++ks64) {
        const int cur = ks64 & 1;
        const int nxt = cur ^ 1;
        if (ks64 + 1 < kStages) {
            issue_stage(nxt, ks64 + 1);
        }

        if (live_wt > 0) {
            const int r_base = wr * 16;
            const int lr_w = r_base + (lane & 15);
            const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
            uint32_t uw0, uw1, uw2, uw3;
            q4_ldmatrix_x4_b16(uw0, uw1, uw2, uw3, &u.p.sm_w[cur][lr_w][col_w]);

            const uint32_t wa0 = interleave_nvfp4_sub_sel(uw0, __shfl_xor_sync(0xFFFFFFFFu, uw0, 1), prmt_ldsm);
            const uint32_t wa1 = interleave_nvfp4_sub_sel(uw1, __shfl_xor_sync(0xFFFFFFFFu, uw1, 1), prmt_ldsm);
            const uint32_t wa2 = interleave_nvfp4_sub_sel(uw2, __shfl_xor_sync(0xFFFFFFFFu, uw2, 1), prmt_ldsm);
            const uint32_t wa3 = interleave_nvfp4_sub_sel(uw3, __shfl_xor_sync(0xFFFFFFFFu, uw3, 1), prmt_ldsm);
            const uint32_t wsfa = sanitize_ue4m3x4(u.p.sm_wsc[cur][r_base + sfa_row]);

            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                if (nt * 8 < live_wt) {
                    const int tok_b0 = wt * 64 + nt * 8;
                    const uint2 xsc0 = u.p.sm_xsc[cur][tok_b0 + g];
                    const bool has1 = ((nt + 1) * 8 < live_wt);
                    const uint2 xsc1 = has1 ? u.p.sm_xsc[cur][tok_b0 + 8 + g] : make_uint2(0u, 0u);
                    const int lr_x = tok_b0 + (lane & 7) + ((lane >> 4) << 3);

                    #pragma unroll
                    for (int term = 0; term < 2; ++term) {
                        const int col_x = (2 * term + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                        uint32_t b00, b01, b10, b11;
                        q4_ldmatrix_x4_b16(b00, b01, b10, b11, &u.p.sm_x[cur][lr_x][col_x]);
                        const uint32_t sfb0 = (term == 0) ? xsc0.x : xsc0.y;
                        mma_nvfp4_sm120_m16n8k64(acc[nt], wa0, wa1, wa2, wa3, b00, b01, wsfa, sfb0);
                        if (has1) {
                            const uint32_t sfb1 = (term == 0) ? xsc1.x : xsc1.y;
                            mma_nvfp4_sm120_m16n8k64(acc[nt + 1], wa0, wa1, wa2, wa3, b10, b11, wsfa, sfb1);
                        }
                    }
                }
            }
        }

        if (ks64 + 1 < kStages) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
            __syncthreads();
        }
    }

    __syncthreads();
    const int n_halves = (cnt1 > 0) ? 2 : 1;
    for (int half = 0; half < n_halves; ++half) {
        const int live_h = (half == 0) ? cnt0 : cnt1;
        const int base_h = half * 64;
        if (wt == half) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r_in_h = nt * 8 + 2 * t + c;
                    if (r_in_h < live_h) {
                        const float sc = s_tot_sc[base_h + r_in_h];
                        u.sm_ep[r_in_h][wr * 16 + g] = acc[nt][c] * sc;
                        u.sm_ep[r_in_h][wr * 16 + 8 + g] = acc[nt][2 + c] * sc;
                    }
                }
            }
        }
        __syncthreads();

        // Stream out coalesced `uint4` (`16` threads/row x `8` BF16s = `64` cols = `128 B` -> `-50%` GDDR7 writes!)
        uint16_t* branch_bf16 = reinterpret_cast<uint16_t*>(branch_out);
        for (int r = tid >> 3; r < live_h; r += 32) {
            const int q8 = tid & 7;
            const size_t o = static_cast<size_t>(s_pair[base_h + r]) * kQ4D + bn + q8 * 8;
            const float* sr = &u.sm_ep[r][q8 * 8];
            *reinterpret_cast<uint4*>(branch_bf16 + o) = make_uint4(
                q4_pack_bf16x2(sr[0], sr[1]),
                q4_pack_bf16x2(sr[2], sr[3]),
                q4_pack_bf16x2(sr[4], sr[5]),
                q4_pack_bf16x2(sr[6], sr[7]));
        }
        if (half + 1 < n_halves) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void q4_ldmatrix_x2_mxf4(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(s_addr) : "memory");
#else
    (void)smem_ptr;
    r0 = r1 = 0u;
#endif
}

// N6b. `BN_tok = 8` (`10.22 KiB` 2-stage `cp.async`, `4 CTAs/SM`, `0-ULP` across Solo/Verify/Multi-Slot/Prefill!)
// Native SM120a 2-Term `mxf4nvf4.block_scale` (`m16n8k64`) Grouped NVFP4 MoE Up+Gate+SwiGLU (`#524`).
// Grid: `(8, max_units8)`, Block: `128` (`4` warps = `64` gate + `64` up rows per CTA).
extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_moe_nvfp4_up_mxf4_n8(
    const uint4* __restrict__ gate_up_u128,   // [256 or cap, 1024, 64]
    const uint32_t* __restrict__ gate_up_sc4, // [256 or cap, 1024, 32]
    const float* __restrict__ gate_up_sc2,    // [256 or cap, 2]
    const uint4* x_codes_u128,                // [B, 128] (PDL upstream: no __restrict__)
    const uint2* x_sc_u64,                    // [B, 32]
    const float* x_gs,                        // [B]
    const int* exp_offsets,                   // [2308 + total_units8]
    const int* __restrict__ exp_tok_idx,      // [B * 8]
    const int* __restrict__ exp_slot_idx,     // [B * 8]
    uint16_t* __restrict__ mid_bf16,          // [B, 8, 512] BF16
    const int* __restrict__ slot_lut) {       // Optional [256] expert -> global cache slot (#1191)
    using namespace q4_mxf4;
    q4_pdl_wait();
    const bool solo_direct = (exp_offsets == nullptr);
    const int total_units = solo_direct ? kQ4TopK : exp_offsets[2307];
    if (static_cast<int>(blockIdx.y) >= total_units) {
        q4_pdl_trigger();
        return;
    }

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;       // 0..127
    const int wr = tid >> 5;           // 0..3 (`4` warps = `64` gate + `64` up rows!)
    const int lane = tid & 31;
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ union {
        struct {
            uint4 sm_w[2][128][2];     // 8,192 B
            uint4 sm_x[2][8][4];       // 1,024 B
            uint32_t sm_wsc[2][128];   // 1,024 B
            uint2 sm_xsc[2][8];        //   128 B (`10,368 B`)
        } p;
        uint32_t sm_ep[8][36];         // 1,152 B (`16 B` aligned, bank-conflict-reduced)
    } u;
    __shared__ int s_tok[8], s_slot[8];
    __shared__ float s_xgs[8];         // Total = `10,464 B` (`10.22 KiB` -> `4 CTAs/SM` inside `64 KiB`!)

    for (int u_idx = static_cast<int>(blockIdx.y); u_idx < total_units; u_idx += static_cast<int>(gridDim.y)) {
        int exp = 0;
        int p0 = 0;
        int cnt0 = 1;
        if (solo_direct) {
            exp = exp_tok_idx[u_idx];
        } else {
            const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[2308 + u_idx]);
            exp = static_cast<int>(pk0 >> 16);
            const int mt8 = static_cast<int>(pk0 & 0xFFFFu);
            const int beg = exp_offsets[exp];
            const int end = exp_offsets[exp + 1];
            p0 = beg + mt8 * 8;
            cnt0 = (end - p0 < 8) ? (end - p0) : 8;
        }

        if (tid < 8) {
            if (solo_direct) {
                if (tid == 0) {
                    s_tok[0] = 0;
                    s_slot[0] = u_idx;
                    s_xgs[0] = x_gs[0];
                } else {
                    s_tok[tid] = -1; s_slot[tid] = 0; s_xgs[tid] = 0.0f;
                }
            } else if (tid < cnt0) {
                const int tk = exp_tok_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = exp_slot_idx[p0 + tid];
                s_xgs[tid] = x_gs[tk];
            } else {
                s_tok[tid] = -1; s_slot[tid] = 0; s_xgs[tid] = 0.0f;
            }
        }
        __syncthreads();

        const int w_exp = (!solo_direct && slot_lut != nullptr) ? slot_lut[exp] : exp;
        // Issue #1351 (#1319 rollout): skip masked slots (`< 0`) so Resident-First wave 1 & miss wave 2 partition cleanly (`0-ULP`).
        if (w_exp < 0) continue;
        const float g_sc2 = gate_up_sc2[w_exp * 2 + 0];
        const float u_sc2 = gate_up_sc2[w_exp * 2 + 1];

        const size_t w_row_glob = static_cast<size_t>(w_exp) * (2 * kQ4MoeFf)
            + static_cast<size_t>((tid < 64) ? (bn + tid) : (kQ4MoeFf + bn + (tid - 64)));
        const int w_swz0 = 0 ^ ((tid >> 2) & 1);
        const int w_swz1 = 1 ^ ((tid >> 2) & 1);

        const int xr0 = tid >> 2;      // 0..7 when tid < 32
        const int xq4 = tid & 3;
        const int x_swz = xq4 ^ ((xr0 >> 1) & 3);
        const int tok_a0 = (tid < 32) ? s_tok[xr0] : -1;
        const int xr_sc = tid - 32;    // 0..7 when 32 <= tid < 40
        const int tok_sc = (tid >= 32 && tid < 40) ? s_tok[xr_sc] : -1;

        auto issue_stage = [&](int st, int ks64) {
            q4_cp_async_16B(&u.p.sm_w[st][tid][w_swz0], gate_up_u128 + w_row_glob * 64u + ks64 * 2 + 0);
            q4_cp_async_16B(&u.p.sm_w[st][tid][w_swz1], gate_up_u128 + w_row_glob * 64u + ks64 * 2 + 1);
            if (tid < 32) {
                cp_async16_cg_pred(
                    &u.p.sm_x[st][xr0][x_swz],
                    x_codes_u128 + static_cast<size_t>(tok_a0 >= 0 ? tok_a0 : 0) * 128u + ks64 * 4 + xq4,
                    tok_a0 >= 0);
            }
            cp_async4_ca(&u.p.sm_wsc[st][tid], gate_up_sc4 + w_row_glob * 32u + ks64);
            if (tid >= 32 && tid < 40) {
                cp_async8_ca_pred(
                    &u.p.sm_xsc[st][xr_sc],
                    x_sc_u64 + static_cast<size_t>(tok_sc >= 0 ? tok_sc : 0) * 32u + ks64,
                    tok_sc >= 0);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        };

        float acc_g[4] = {};
        float acc_u[4] = {};
        constexpr int kStages = leansonic::verified::kQ4DStages64_1544; // 32
        issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        for (int ks64 = 0; ks64 < kStages; ++ks64) {
            const int cur = ks64 & 1;
            const int nxt = cur ^ 1;
            if (ks64 + 1 < kStages) {
                issue_stage(nxt, ks64 + 1);
            }

            const int rg_base = wr * 16;
            const int ru_base = 64 + wr * 16;
            const int lr_g = rg_base + (lane & 15);
            const int lr_u = ru_base + (lane & 15);
            const int col_g = (lane >> 4) ^ ((lr_g >> 2) & 1);
            const int col_u = (lane >> 4) ^ ((lr_u >> 2) & 1);

            uint32_t ug0, ug1, ug2, ug3;
            uint32_t uu0, uu1, uu2, uu3;
            q4_ldmatrix_x4_b16(ug0, ug1, ug2, ug3, &u.p.sm_w[cur][lr_g][col_g]);
            q4_ldmatrix_x4_b16(uu0, uu1, uu2, uu3, &u.p.sm_w[cur][lr_u][col_u]);

            const uint32_t wag0 = interleave_nvfp4_sub_sel(ug0, __shfl_xor_sync(0xFFFFFFFFu, ug0, 1), prmt_ldsm);
            const uint32_t wag1 = interleave_nvfp4_sub_sel(ug1, __shfl_xor_sync(0xFFFFFFFFu, ug1, 1), prmt_ldsm);
            const uint32_t wag2 = interleave_nvfp4_sub_sel(ug2, __shfl_xor_sync(0xFFFFFFFFu, ug2, 1), prmt_ldsm);
            const uint32_t wag3 = interleave_nvfp4_sub_sel(ug3, __shfl_xor_sync(0xFFFFFFFFu, ug3, 1), prmt_ldsm);

            const uint32_t wau0 = interleave_nvfp4_sub_sel(uu0, __shfl_xor_sync(0xFFFFFFFFu, uu0, 1), prmt_ldsm);
            const uint32_t wau1 = interleave_nvfp4_sub_sel(uu1, __shfl_xor_sync(0xFFFFFFFFu, uu1, 1), prmt_ldsm);
            const uint32_t wau2 = interleave_nvfp4_sub_sel(uu2, __shfl_xor_sync(0xFFFFFFFFu, uu2, 1), prmt_ldsm);
            const uint32_t wau3 = interleave_nvfp4_sub_sel(uu3, __shfl_xor_sync(0xFFFFFFFFu, uu3, 1), prmt_ldsm);

            const uint32_t wsfa_g = sanitize_ue4m3x4(u.p.sm_wsc[cur][rg_base + sfa_row]);
            const uint32_t wsfa_u = sanitize_ue4m3x4(u.p.sm_wsc[cur][ru_base + sfa_row]);
            const uint2 xsc0 = u.p.sm_xsc[cur][g];
            const int lr_x = lane & 7;

            #pragma unroll
            for (int term = 0; term < 2; ++term) {
                const int col_x = (2 * term + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                uint32_t b00, b01;
                q4_ldmatrix_x2_mxf4(b00, b01, &u.p.sm_x[cur][lr_x][col_x]);
                const uint32_t sfb0 = (term == 0) ? xsc0.x : xsc0.y;
                mma_nvfp4_sm120_m16n8k64(acc_g, wag0, wag1, wag2, wag3, b00, b01, wsfa_g, sfb0);
                mma_nvfp4_sm120_m16n8k64(acc_u, wau0, wau1, wau2, wau3, b00, b01, wsfa_u, sfb0);
            }

            if (ks64 + 1 < kStages) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                __syncthreads();
            }
        }

        __syncthreads();
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tok_in = 2 * t + c;
            const float xgs = (tok_in < cnt0) ? s_xgs[tok_in] : 0.0f;
            const float sg = g_sc2 * xgs;
            const float su = u_sc2 * xgs;
            const float v0 = (tok_in < cnt0) ? (silu_f32(acc_g[c] * sg) * (acc_u[c] * su)) : 0.0f;
            const float v1 = (tok_in < cnt0) ? (silu_f32(acc_g[2 + c] * sg) * (acc_u[2 + c] * su)) : 0.0f;
            const float v0_odd = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
            const float v1_odd = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
            if (tok_in < cnt0 && (g & 1) == 0) {
                u.sm_ep[tok_in][(wr * 16 + g) >> 1] = q4_pack_bf16x2(v0, v0_odd);
                u.sm_ep[tok_in][(wr * 16 + 8 + g) >> 1] = q4_pack_bf16x2(v1, v1_odd);
            }
        }
        __syncthreads();

        if (tid < 64) {
            const int ep_r = tid >> 3;   // 0..7
            const int col_u4 = tid & 7;  // 0..7 (`8` uint4 = `32` u32 = `64` BF16s!)
            if (ep_r < cnt0) {
                const size_t o0 = (static_cast<size_t>(s_tok[ep_r]) * kQ4TopK + s_slot[ep_r]) * kQ4MoeFf + bn + col_u4 * 8;
                const uint32_t* sr0 = &u.sm_ep[ep_r][col_u4 * 4];
                *reinterpret_cast<uint4*>(mid_bf16 + o0) = make_uint4(sr0[0], sr0[1], sr0[2], sr0[3]);
            }
        }
        if (u_idx + static_cast<int>(gridDim.y) < total_units) {
            __syncthreads();
        }
    }
    q4_pdl_trigger();
}

// N7b. `BN_tok = 8` (`5.69 KiB` 2-stage `cp.async`, `5 CTAs/SM`, `0-ULP` across Solo/Verify/Multi-Slot!)
// Native SM120a 2-Term `mxf4nvf4.block_scale` (`m16n8k64`) Grouped NVFP4 MoE Down -> `branch_part [B, 8, 2048]` (`#524`).
// Multiplies by `mid_gs[pr]` only so `q4_vf_moe_reduce8_shared(..., down_sc2)` finishes in exact `k = 0..7` order!
// Grid: `(32, max_units8)`, Block: `128` (`4` warps = `64` rows per CTA).
extern "C" __global__ void __launch_bounds__(128, 5) q4_vf_moe_nvfp4_down_mxf4_n8(
    const uint4* __restrict__ down_u128,      // [256 or cap, 2048, 16]
    const uint32_t* __restrict__ down_sc4,    // [256 or cap, 2048, 8]
    const uint4* mid_codes_u128,              // [B * 8, 32] (PDL upstream: no __restrict__)
    const uint2* mid_sc_u64,                  // [B * 8, 8]
    const float* mid_gs,                      // [B * 8]
    const int* exp_offsets,                   // [2308 + total_units8]
    const int* exp_tok_idx,                   // [B * 8]
    const int* exp_slot_idx,                  // [B * 8]
    float* __restrict__ branch_part,          // [B, 8, 2048]
    const int* __restrict__ slot_lut) {       // Optional [256] expert -> global cache slot (#1191)
    using namespace q4_mxf4;
    q4_pdl_wait();
    const bool solo_direct = (exp_offsets == nullptr);
    const int total_units = solo_direct ? kQ4TopK : exp_offsets[2307];
    if (static_cast<int>(blockIdx.y) >= total_units) {
        q4_pdl_trigger();
        return;
    }

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;        // 0..127
    const int wr = tid >> 5;            // 0..3 (`4` warps = `64` rows!)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ union {
        struct {
            uint4 sm_w[2][64][2];       // 4,096 B
            uint4 sm_x[2][8][4];        // 1,024 B
            uint32_t sm_wsc[2][64];     //   512 B
            uint2 sm_xsc[2][8];         //   128 B (`5,760 B`)
        } p;
        float sm_ep[8][68];             // 2,176 B (`16 B` aligned)
    } u;
    __shared__ int s_pair[8];
    __shared__ float s_mid_gs[8];       // Total = `5,824 B` (`5.69 KiB` -> `5 CTAs/SM` inside `64 KiB`!)

    for (int u_idx = static_cast<int>(blockIdx.y); u_idx < total_units; u_idx += static_cast<int>(gridDim.y)) {
        int exp = 0;
        int p0 = 0;
        int cnt0 = 1;
        if (solo_direct) {
            exp = exp_tok_idx[u_idx];
        } else {
            const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[2308 + u_idx]);
            exp = static_cast<int>(pk0 >> 16);
            const int mt8 = static_cast<int>(pk0 & 0xFFFFu);
            const int beg = exp_offsets[exp];
            const int end = exp_offsets[exp + 1];
            p0 = beg + mt8 * 8;
            cnt0 = (end - p0 < 8) ? (end - p0) : 8;
        }

        if (tid < 8) {
            if (solo_direct) {
                if (tid == 0) {
                    s_pair[0] = u_idx;
                    s_mid_gs[0] = mid_gs[u_idx];
                } else {
                    s_pair[tid] = -1; s_mid_gs[tid] = 0.0f;
                }
            } else if (tid < cnt0) {
                const int pr = exp_tok_idx[p0 + tid] * kQ4TopK + exp_slot_idx[p0 + tid];
                s_pair[tid] = pr;
                s_mid_gs[tid] = mid_gs[pr];
            } else {
                s_pair[tid] = -1; s_mid_gs[tid] = 0.0f;
            }
        }
        __syncthreads();

        const int w_loc = tid >> 1;     // 0..63
        const int wq2 = tid & 1;        // 0..1
        const int w_exp = (!solo_direct && slot_lut != nullptr) ? slot_lut[exp] : exp;
        // Issue #1351 (#1319 rollout): skip masked slots (`< 0`) so Resident-First wave 1 & miss wave 2 partition cleanly (`0-ULP`).
        if (w_exp < 0) continue;
        const size_t w_row_glob = static_cast<size_t>(w_exp) * kQ4D + static_cast<size_t>(bn + w_loc);
        const int w_swz = wq2 ^ ((w_loc >> 2) & 1);
        const size_t wsc_row_glob = (tid < 64) ? (static_cast<size_t>(w_exp) * kQ4D + static_cast<size_t>(bn + tid)) : 0u;

        const int xr0 = tid >> 2;       // 0..7 when tid < 32
        const int xq4 = tid & 3;
        const int x_swz = xq4 ^ ((xr0 >> 1) & 3);
        const int pr_a0 = (tid < 32) ? s_pair[xr0] : -1;
        const int xr_sc = tid - 64;     // 0..7 when 64 <= tid < 72
        const int pr_sc = (tid >= 64 && tid < 72) ? s_pair[xr_sc] : -1;

        auto issue_stage = [&](int st, int ks64) {
            q4_cp_async_16B(&u.p.sm_w[st][w_loc][w_swz], down_u128 + w_row_glob * 16u + ks64 * 2 + wq2);
            if (tid < 32) {
                cp_async16_cg_pred(
                    &u.p.sm_x[st][xr0][x_swz],
                    mid_codes_u128 + static_cast<size_t>(pr_a0 >= 0 ? pr_a0 : 0) * 32u + ks64 * 4 + xq4,
                    pr_a0 >= 0);
            }
            if (tid < 64) {
                cp_async4_ca(&u.p.sm_wsc[st][tid], down_sc4 + wsc_row_glob * 8u + ks64);
            } else if (tid < 72) {
                cp_async8_ca_pred(
                    &u.p.sm_xsc[st][xr_sc],
                    mid_sc_u64 + static_cast<size_t>(pr_sc >= 0 ? pr_sc : 0) * 8u + ks64,
                    pr_sc >= 0);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        };

        float acc[4] = {};
        constexpr int kStages = leansonic::verified::kQ4MoeStages64_1544; // 8
        issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        for (int ks64 = 0; ks64 < kStages; ++ks64) {
            const int cur = ks64 & 1;
            const int nxt = cur ^ 1;
            if (ks64 + 1 < kStages) {
                issue_stage(nxt, ks64 + 1);
            }

            const int r_base = wr * 16;
            const int lr_w = r_base + (lane & 15);
            const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
            uint32_t uw0, uw1, uw2, uw3;
            q4_ldmatrix_x4_b16(uw0, uw1, uw2, uw3, &u.p.sm_w[cur][lr_w][col_w]);
            const uint32_t wa0 = interleave_nvfp4_sub_sel(uw0, __shfl_xor_sync(0xFFFFFFFFu, uw0, 1), prmt_ldsm);
            const uint32_t wa1 = interleave_nvfp4_sub_sel(uw1, __shfl_xor_sync(0xFFFFFFFFu, uw1, 1), prmt_ldsm);
            const uint32_t wa2 = interleave_nvfp4_sub_sel(uw2, __shfl_xor_sync(0xFFFFFFFFu, uw2, 1), prmt_ldsm);
            const uint32_t wa3 = interleave_nvfp4_sub_sel(uw3, __shfl_xor_sync(0xFFFFFFFFu, uw3, 1), prmt_ldsm);
            const uint32_t wsfa = sanitize_ue4m3x4(u.p.sm_wsc[cur][r_base + sfa_row]);
            const uint2 xsc0 = u.p.sm_xsc[cur][g];
            const int lr_x = lane & 7;

            #pragma unroll
            for (int term = 0; term < 2; ++term) {
                const int col_x = (2 * term + ((lane >> 3) & 1)) ^ ((lr_x >> 1) & 3);
                uint32_t b00, b01;
                q4_ldmatrix_x2_mxf4(b00, b01, &u.p.sm_x[cur][lr_x][col_x]);
                const uint32_t sfb0 = (term == 0) ? xsc0.x : xsc0.y;
                mma_nvfp4_sm120_m16n8k64(acc, wa0, wa1, wa2, wa3, b00, b01, wsfa, sfb0);
            }

            if (ks64 + 1 < kStages) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                __syncthreads();
            }
        }

        __syncthreads();
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int r_in = 2 * t + c;
            if (r_in < cnt0) {
                const float sc = s_mid_gs[r_in];
                u.sm_ep[r_in][wr * 16 + g] = acc[c] * sc;
                u.sm_ep[r_in][wr * 16 + 8 + g] = acc[2 + c] * sc;
            }
        }
        __syncthreads();

        const int ep_r = tid >> 4;   // 0..7
        const int q16 = tid & 15;    // 0..15 (`16` float4 = `64` floats!)
        if (ep_r < cnt0) {
            const size_t o = static_cast<size_t>(s_pair[ep_r]) * kQ4D + bn + q16 * 4;
            const float* sr = &u.sm_ep[ep_r][q16 * 4];
            *reinterpret_cast<float4*>(branch_part + o) = make_float4(sr[0], sr[1], sr[2], sr[3]);
        }
        if (u_idx + static_cast<int>(gridDim.y) < total_units) {
            __syncthreads();
        }
    }
    q4_pdl_trigger();
}

// ============================================================================
// Phase 6 (v2.5.4 / Issue #495): QSA Sparse Indexer (`indexer_budget = 2048`)
// & SM120 `<= 100 KiB` SMEM Deterministic Graph-Safe Radix Top-512 Selector
// ============================================================================
// Qwen4 QSA Indexer (`index_qk_proj [640, 2048]`, `q_layernorm [128]`, `k_layernorm [128]`,
// `indexer_compress_ratio = 4`, `indexer_budget = 2048` = `512` 4-token blocks):
//   - Avoids `sglang#55251` (`128 KiB` SMEM crash on `sm_120`): uses `33,872 B` (`33.08 KiB`
//     << `100 KiB` `kSm120MaxSmemPerSmBytes`, inside the `64 KiB` carveout!)
//   - 100% CUDA Graph capturable (`step_meta[1]` device-resident)
//   - `0-ULP` deterministic smallest-index tie-breaking with strictly ascending block output!

// Q1. Single-Token QSA Indexer Prep + 4-Token Block Pooling (CUDA-Graph Safe).
__device__ __forceinline__ void q4_qsa_idx_prep_decode_body(
    const float* __restrict__ idx_proj_640,
    const uint16_t* __restrict__ iq_norm_w,
    const uint16_t* __restrict__ ik_norm_w,
    const float* __restrict__ inv_freq32,
    int pos,
    int zero_centered,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_raw_k_ring,
    uint16_t* __restrict__ idx_block_k_fp16) {
    const int blk = blockIdx.x;
    const int d = threadIdx.x;                // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];

    if (blk < 4) {
        const float qv = idx_proj_640[blk * 128 + d];
        const float sq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(iq_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = qv * inv * gw;
        __syncthreads();
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_out[blk * 128 + d] = out;
    } else {
        const float rk = idx_proj_640[512 + d];
        idx_raw_k_ring[(pos & 3) * 128 + d] = rk;
        if ((pos & 3) == 3) {
            const int b_idx = pos >> 2;
            const int g_start = pos - 3;
            const float pooled = 0.25f * (
                idx_raw_k_ring[0 * 128 + d] +
                idx_raw_k_ring[1 * 128 + d] +
                idx_raw_k_ring[2 * 128 + d] +
                rk);
            const float sq = warp_sum(pooled * pooled);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
            const float gw = bf16_to_f32(ik_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
            s_vec[d] = pooled * inv * gw;
            __syncthreads();
            float out = s_vec[d];
            if (d < kQ4RopeD) {
                const int pair = d & 31;
                float s, c;
                ptx_sincos_rope(g_start, inv_freq32[pair], &s, &c);
                const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
                out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_block_k_fp16[static_cast<size_t>(b_idx) * 128u + d] = f32_to_f16(out);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_qsa_idx_prep_decode(
    const float* idx_proj_640,
    const uint16_t* __restrict__ iq_norm_w,
    const uint16_t* __restrict__ ik_norm_w,
    const float* __restrict__ inv_freq32,
    const int* step_meta,
    int zero_centered,
    float* __restrict__ idx_q_out,
    float* idx_raw_k_ring,
    uint16_t* __restrict__ idx_block_k_fp16) {
    q4_pdl_wait();
    q4_qsa_idx_prep_decode_body(
        idx_proj_640, iq_norm_w, ik_norm_w, inv_freq32, step_meta[1], zero_centered,
        idx_q_out, idx_raw_k_ring, idx_block_k_fp16);
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_qsa_idx_prep_decode(
    const float* __restrict__ idx_proj_640,
    const uint16_t* __restrict__ iq_norm_w,
    const uint16_t* __restrict__ ik_norm_w,
    const float* __restrict__ inv_freq32,
    const int* __restrict__ step_metas,
    int zero_centered,
    float* __restrict__ idx_q_out,
    const uint64_t* __restrict__ irk_ptrs,
    const uint64_t* __restrict__ ibk_ptrs) {
    q4_pdl_wait();
    const size_t sl = blockIdx.y;
    q4_qsa_idx_prep_decode_body(
        idx_proj_640 + sl * 640u,
        iq_norm_w, ik_norm_w, inv_freq32,
        step_metas[sl * 2 + 1],
        zero_centered,
        idx_q_out + sl * 512u,
        reinterpret_cast<float*>(irk_ptrs[sl]),
        reinterpret_cast<uint16_t*>(ibk_ptrs[sl]));
    q4_pdl_trigger();
}

// Q2. Batched Prefill QSA Indexer Prep + Race-Free 4-Token Block Pooling (`Grid (5, B)`, Block `128`)
// + Ring Commit (`q4_pf_qsa_idx_ring_commit`, `Grid (1, 1)`, Block `128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_idx_prep(
    const float* __restrict__ idx_proj,       // [B, 640]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const float* __restrict__ idx_raw_k_ring, // [4, 128] read-only prior history
    int start_pos,
    int zero_centered,
    uint16_t* __restrict__ idx_q_fp16,        // [B, 4, 128] FP16
    uint16_t* __restrict__ idx_block_k_fp16) {// [max_ctx / 4, 128] FP16
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = start_pos + t;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];
    q4_pdl_wait();

    if (blk < 4) {
        if (idx_q_fp16 == nullptr) return;
        const float qv = idx_proj[static_cast<size_t>(t) * 640u + blk * 128 + d];
        const float sq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(iq_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = qv * inv * gw;
        __syncthreads();
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_fp16[(static_cast<size_t>(t) * 4u + blk) * 128u + d] = f32_to_f16(out);
    } else if ((pos & 3) == 3) {
        auto get_rk = [&](int lag) -> float {
            return (t >= lag)
                ? idx_proj[static_cast<size_t>(t - lag) * 640u + 512 + d]
                : idx_raw_k_ring[((pos - lag) & 3) * 128 + d];
        };
        const float pooled = 0.25f * (get_rk(3) + get_rk(2) + get_rk(1) + get_rk(0));
        const float sq = warp_sum(pooled * pooled);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(ik_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = pooled * inv * gw;
        __syncthreads();
        const int g_start = pos - 3;
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_rope(g_start, inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_block_k_fp16[static_cast<size_t>(pos >> 2) * 128u + d] = f32_to_f16(out);
    }
}

extern "C" __global__ void q4_pf_qsa_idx_ring_commit(
    const float* __restrict__ idx_proj,       // [B, 640]
    float* __restrict__ idx_raw_k_ring,       // [4, 128]
    int start_pos,
    int B) {
    const int d = threadIdx.x;
    const int t0 = (B > 4) ? (B - 4) : 0;
    for (int t = t0; t < B; ++t) {
        idx_raw_k_ring[((start_pos + t) & 3) * 128 + d] =
            idx_proj[static_cast<size_t>(t) * 640u + 512 + d];
    }
}

// Q3. CUDA-Graph Safe Grid-Stride Decode Block Scorer (`Grid (min(ceil(max_blocks / 8), 256), 1)`, Block `256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_score_blocks_decode(
    const float* idx_q_4x128,                     // [4, 128] F32
    const uint16_t* idx_block_k_fp16,             // [max_blocks, 128] FP16
    const int* step_meta,                         // seq_len = step_meta[1] + 1
    float* __restrict__ block_scores) {           // [max_blocks]
    q4_pdl_wait();
    const int n_blocks = (step_meta[1] + 1) >> 2;
    if (n_blocks <= 512) { q4_pdl_trigger(); return; }

    __shared__ float4 s_q[4][32];
    if (threadIdx.x < 128) {
        s_q[threadIdx.x >> 5][threadIdx.x & 31] = reinterpret_cast<const float4*>(idx_q_4x128)[threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int blk = blockIdx.x * 8 + warp; blk < n_blocks; blk += gridDim.x * 8) {
        const uint2 kv2 = reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[lane];
        const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
        const float k1 = f16_to_f32(kv2.x >> 16);
        const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
        const float k3 = f16_to_f32(kv2.y >> 16);

        float tot = 0.0f;
        #pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            const float4 qv = s_q[ih][lane];
            const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
            tot += fmaxf(d, 0.0f);
        }
        if (lane == 0) {
            block_scores[blk] = tot * 0.08838834764831845f; // * 1/sqrt(128)
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_score_blocks_decode(
    const float* __restrict__ idx_q_b,
    const uint64_t* __restrict__ ibk_ptrs,
    const int* __restrict__ step_metas,
    int mask_stride,
    float* __restrict__ block_scores_b) {
    q4_pdl_wait();
    const size_t sl = blockIdx.y;
    const int n_blocks = (step_metas[sl * 2 + 1] + 1) >> 2;
    if (n_blocks <= 512) { q4_pdl_trigger(); return; }
    __shared__ float4 s_q[4][32];
    if (threadIdx.x < 128) {
        s_q[threadIdx.x >> 5][threadIdx.x & 31] =
            reinterpret_cast<const float4*>(idx_q_b + sl * 512u)[threadIdx.x];
    }
    __syncthreads();
    const uint16_t* idx_block_k_fp16 = reinterpret_cast<const uint16_t*>(ibk_ptrs[sl]);
    float* block_scores = block_scores_b + sl * static_cast<size_t>(mask_stride);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int blk = blockIdx.x * 8 + warp; blk < n_blocks; blk += gridDim.x * 8) {
        const uint2 kv2 = reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[lane];
        const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
        const float k1 = f16_to_f32(kv2.x >> 16);
        const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
        const float k3 = f16_to_f32(kv2.y >> 16);
        float tot = 0.0f;
        #pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            const float4 qv = s_q[ih][lane];
            const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
            tot += fmaxf(d, 0.0f);
        }
        if (lane == 0) {
            block_scores[blk] = tot * 0.08838834764831845f;
        }
    }
    q4_pdl_trigger();
}

// Q3a-m. Multi-Slot Verify (`B = C * M <= 256`, `M in 2..=8`) QSA Indexer Prep + 4-Token Block
// Pooling + Raw-K Snapshot (`Grid: (5, B)`, `Block: 128`, Issue #669 Track 2).
extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_qsa_idx_prep_m(
    const float* __restrict__ idx_proj_b,     // [B, 640]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const uint64_t* __restrict__ irk_ptrs,    // [C] -> float[4, 128]
    const uint64_t* __restrict__ ibk_ptrs,    // [C] -> uint16_t[max_blocks, 128]
    const int* __restrict__ step_metas,       // [B, 2] -> step_metas[row * 2 + 1] = pos
    int m_per_slot,
    int zero_centered,
    float* __restrict__ idx_q_out_b,          // Optional [B, 4, 128] F32 (nullptr if all dense)
    float* __restrict__ raw_k_snap_out) {     // [B, 128] F32 for accepted-prefix ring commit
    q4_pdl_wait();
    const int blk = blockIdx.x;
    const int row = static_cast<int>(blockIdx.y);
    const int sl = row / m_per_slot;
    const int row_base = sl * m_per_slot;
    const int base_pos = step_metas[row_base * 2 + 1];
    const int pos = step_metas[row * 2 + 1];
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];

    if (blk < 4) {
        if (idx_q_out_b == nullptr) { q4_pdl_trigger(); return; }
        const float qv = idx_proj_b[static_cast<size_t>(row) * 640u + blk * 128 + d];
        const float sq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(iq_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = qv * inv * gw;
        __syncthreads();
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_out_b[(static_cast<size_t>(row) * 4u + blk) * 128u + d] = out;
    } else {
        const float rk_cur = idx_proj_b[static_cast<size_t>(row) * 640u + 512u + d];
        if (raw_k_snap_out != nullptr) {
            raw_k_snap_out[static_cast<size_t>(row) * 128u + d] = rk_cur;
        }
        if ((pos & 3) == 3) {
            const float* idx_raw_k_ring = reinterpret_cast<const float*>(irk_ptrs[sl]);
            uint16_t* idx_block_k_fp16 = reinterpret_cast<uint16_t*>(ibk_ptrs[sl]);
            auto get_rk = [&](int lag) -> float {
                const int u = pos - lag;
                if (u < base_pos) {
                    return idx_raw_k_ring[(u & 3) * 128 + d];
                }
                const int src_row = row_base + (u - base_pos);
                return idx_proj_b[static_cast<size_t>(src_row) * 640u + 512u + d];
            };
            const float pooled = 0.25f * (get_rk(3) + get_rk(2) + get_rk(1) + get_rk(0));
            const float sq = warp_sum(pooled * pooled);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
            const float gw = bf16_to_f32(ik_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
            s_vec[d] = pooled * inv * gw;
            __syncthreads();
            const int g_start = pos - 3;
            float out = s_vec[d];
            if (d < kQ4RopeD) {
                const int pair = d & 31;
                float s, c;
                ptx_sincos_rope(g_start, inv_freq32[pair], &s, &c);
                const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
                out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_block_k_fp16[static_cast<size_t>(pos >> 2) * 128u + d] = f32_to_f16(out);
        }
    }
    q4_pdl_trigger();
}

// Q3a-rc. 1-Launch Multi-Slot QSA `idx_raw_k_ring` Accepted-Prefix Commit across all 10 QSA layers
// (`Grid: (1, C, 10)`, `Block: 128`, Issue #669 Track 2).
extern "C" __global__ void __launch_bounds__(128, 4) q4_ms_qsa_idx_ring_commit_all(
    const float* __restrict__ qsa_idx_k_snap, // [10, snap_max_b, 128] F32
    const uint64_t* __restrict__ d_slot_ptrs, // [121, 32] u64; irk at (61 + qi * 6 + 4) * 32 + sl
    const int* __restrict__ slot_pos0,        // [C]
    const int* __restrict__ commit_keeps,     // [C]
    int m_per_slot,
    int snap_max_b) {
    const int sl = static_cast<int>(blockIdx.y);
    const int qi = static_cast<int>(blockIdx.z);
    const int d = threadIdx.x;
    const int k_keep = commit_keeps[sl];
    if (k_keep <= 0) return;
    const int pos0 = slot_pos0[sl];
    const int qsa_base = 1 + 2 * (static_cast<int>(gridDim.z) * 3);
    float* idx_raw_k_ring = reinterpret_cast<float*>(d_slot_ptrs[(qsa_base + qi * 6 + 4) * 32 + sl]);
    const float* layer_snap = qsa_idx_k_snap + (static_cast<size_t>(qi) * static_cast<size_t>(snap_max_b)) * 128u;
    const int t0 = (k_keep > 4) ? (k_keep - 4) : 0;
    const int row_base = sl * m_per_slot;
    for (int t = t0; t < k_keep; ++t) {
        idx_raw_k_ring[((pos0 + t) & 3) * 128 + d] =
            layer_snap[static_cast<size_t>(row_base + t) * 128u + d];
    }
}

// Q3a-s. Multi-Slot Verify (`sub <= 32` rows) Multi-Query Shared `idx_block_k_fp16` QSA Block Scorer
// (`Grid: (score_ctas, n_slots_sub * ceil(m_per_slot / 8))`, `Block: 256`, Issue #693 Track 3).
// Shares each `idx_block_k_fp16` load across up to 8 verify queries of the same slot (`16 KiB` SMEM,
// `4 CTAs/SM`, `0-ULP` bit-exact FMA order!). Rows with `n_blocks <= 512` early-return cleanly so
// dense (`< 2048`) and sparse (`>= 2048`) slots can coexist in the same batch at 0-ULP!
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_score_blocks_m(
    const float* __restrict__ idx_q_b,        // [B, 4, 128] F32
    const uint64_t* __restrict__ ibk_ptrs,    // [C] -> uint16_t[max_blocks, 128]
    const int* __restrict__ step_metas,       // [B, 2]
    int row0,
    int m_per_slot,
    int mask_stride,
    float* __restrict__ block_scores_b) {     // [sub, mask_stride]
    q4_pdl_wait();
    const int q_groups = (m_per_slot + 7) >> 3;
    const int sl_local = static_cast<int>(blockIdx.y) / q_groups;
    const int qg = static_cast<int>(blockIdx.y) - sl_local * q_groups;
    const int q_off = qg * 8;
    const int q_cnt = (m_per_slot - q_off < 8) ? (m_per_slot - q_off) : 8;
    const int local_row0 = sl_local * m_per_slot + q_off;
    const int row_base = row0 + local_row0;

    int n_blocks_q[8];
    int max_n_blocks = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q < q_cnt) {
            const int nb = (step_metas[(row_base + q) * 2 + 1] + 1) >> 2;
            n_blocks_q[q] = nb;
            if (nb > max_n_blocks) max_n_blocks = nb;
        } else {
            n_blocks_q[q] = 0;
        }
    }
    if (max_n_blocks <= 512) { q4_pdl_trigger(); return; }

    const int sl = row_base / m_per_slot;
    __shared__ float4 s_q[8][4][32];
    const int total_f4 = q_cnt * 128;
    for (int idx = threadIdx.x; idx < total_f4; idx += 256) {
        const int q = idx >> 7;
        const int rem = idx & 127;
        s_q[q][rem >> 5][rem & 31] =
            reinterpret_cast<const float4*>(idx_q_b + static_cast<size_t>(row_base + q) * 512u)[rem];
    }
    __syncthreads();

    const uint16_t* idx_block_k_fp16 = reinterpret_cast<const uint16_t*>(ibk_ptrs[sl]);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_stride = static_cast<int>(gridDim.x) * 8;
    const int blk0 = static_cast<int>(blockIdx.x) * 8 + warp;
    uint2 next_kv2 = (blk0 < max_n_blocks)
        ? __ldcs(reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk0) * 128u) + lane)
        : make_uint2(0u, 0u);
    for (int blk = blk0; blk < max_n_blocks; blk += blk_stride) {
        const uint2 kv2 = next_kv2;
        if (blk + blk_stride < max_n_blocks) {
            next_kv2 = __ldcs(
                reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk + blk_stride) * 128u) + lane);
        }
        const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
        const float k1 = f16_to_f32(kv2.x >> 16);
        const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
        const float k3 = f16_to_f32(kv2.y >> 16);
        for (int q = 0; q < q_cnt; ++q) {
            if (n_blocks_q[q] > 512 && blk < n_blocks_q[q]) {
                float tot = 0.0f;
                #pragma unroll
                for (int ih = 0; ih < 4; ++ih) {
                    const float4 qv = s_q[q][ih][lane];
                    const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
                    tot += fmaxf(d, 0.0f);
                }
                if (lane == 0) {
                    block_scores_b[static_cast<size_t>(local_row0 + q) * static_cast<size_t>(mask_stride) + blk] =
                        tot * 0.08838834764831845f;
                }
            }
        }
    }
    q4_pdl_trigger();
}

// Prefix-aware Multi-Slot QSA Block Scorer (`#770`): blocks `blk < prefix_blocks` read from a
// single shared Read-Only `prefix_ibk` (100% L2 hit across all C=16/32 slots); `blk >= prefix_blocks`
// read from slot-private `ibk_ptrs[sl]` (`100% 0-ULP` bit-exact with `q4_ms_qsa_score_blocks_m`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_score_blocks_prefix_m(
    const float* __restrict__ idx_q_b,
    const uint64_t* __restrict__ ibk_ptrs,
    const int* __restrict__ step_metas,
    int row0,
    int m_per_slot,
    int mask_stride,
    float* __restrict__ block_scores_b,
    const uint16_t* __restrict__ prefix_ibk,
    int prefix_blocks) {
    q4_pdl_wait();
    const int q_groups = (m_per_slot + 7) >> 3;
    const int sl_local = static_cast<int>(blockIdx.y) / q_groups;
    const int qg = static_cast<int>(blockIdx.y) - sl_local * q_groups;
    const int q_off = qg * 8;
    const int q_cnt = (m_per_slot - q_off < 8) ? (m_per_slot - q_off) : 8;
    const int local_row0 = sl_local * m_per_slot + q_off;
    const int row_base = row0 + local_row0;

    int n_blocks_q[8];
    int max_n_blocks = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q < q_cnt) {
            const int nb = (step_metas[(row_base + q) * 2 + 1] + 1) >> 2;
            n_blocks_q[q] = nb;
            if (nb > max_n_blocks) max_n_blocks = nb;
        } else {
            n_blocks_q[q] = 0;
        }
    }
    if (max_n_blocks <= 512) { q4_pdl_trigger(); return; }

    const int sl = row_base / m_per_slot;
    __shared__ float4 s_q[8][4][32];
    const int total_f4 = q_cnt * 128;
    for (int idx = threadIdx.x; idx < total_f4; idx += 256) {
        const int q = idx >> 7;
        const int rem = idx & 127;
        s_q[q][rem >> 5][rem & 31] =
            reinterpret_cast<const float4*>(idx_q_b + static_cast<size_t>(row_base + q) * 512u)[rem];
    }
    __syncthreads();

    const uint16_t* slot_ibk = reinterpret_cast<const uint16_t*>(ibk_ptrs[sl]);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_stride = static_cast<int>(gridDim.x) * 8;
    for (int blk = static_cast<int>(blockIdx.x) * 8 + warp; blk < max_n_blocks; blk += blk_stride) {
        const uint16_t* src_ibk = (blk < prefix_blocks && prefix_ibk != nullptr) ? prefix_ibk : slot_ibk;
        const uint2 kv2 = reinterpret_cast<const uint2*>(src_ibk + static_cast<size_t>(blk) * 128u)[lane];
        const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
        const float k1 = f16_to_f32(kv2.x >> 16);
        const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
        const float k3 = f16_to_f32(kv2.y >> 16);
        for (int q = 0; q < q_cnt; ++q) {
            if (n_blocks_q[q] > 512 && blk < n_blocks_q[q]) {
                float tot = 0.0f;
                #pragma unroll
                for (int ih = 0; ih < 4; ++ih) {
                    const float4 qv = s_q[q][ih][lane];
                    const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
                    tot += fmaxf(d, 0.0f);
                }
                if (lane == 0) {
                    block_scores_b[static_cast<size_t>(local_row0 + q) * static_cast<size_t>(mask_stride) + blk] =
                        tot * 0.08838834764831845f;
                }
            }
        }
    }
    q4_pdl_trigger();
}

// Q3b. Batched Verify CUDA-Graph-Safe QSA Indexer Prep + Ring Commit + Block Scorer (`B <= 16`, `0-ULP` == `Q1`+`Q3` loop!).
extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_qsa_idx_prep(
    const float* idx_proj_b,                  // [B, 640]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const float* idx_raw_k_ring,              // [4, 128] read-only prior history
    const int* step_metas,                    // [B, 2] -> step_metas[t * 2 + 1] = base_pos + t
    int zero_centered,
    float* __restrict__ idx_q_out_b,          // [B, 4, 128] F32
    uint16_t* __restrict__ idx_block_k_fp16,  // [max_ctx / 4, 128] FP16
    uint16_t* __restrict__ alt_idx_block_k_fp16) { // Optional [4, 128] FP16 scratch for Branch M
    q4_pdl_wait();
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = step_metas[t * 2 + 1];
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];

    if (blk < 4) {
        if (idx_q_out_b == nullptr) { q4_pdl_trigger(); return; }
        const float qv = idx_proj_b[static_cast<size_t>(t) * 640u + blk * 128 + d];
        const float sq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(iq_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = qv * inv * gw;
        __syncthreads();
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_out_b[(static_cast<size_t>(t) * 4u + blk) * 128u + d] = out;
    } else if ((pos & 3) == 3) {
        const int base_pos = step_metas[1];
        const int split_parent = (alt_idx_block_k_fp16 != nullptr) ? step_metas[32] : 0;
        const int split_m = (alt_idx_block_k_fp16 != nullptr) ? step_metas[33] : 65536;
        const int tree_mode = (alt_idx_block_k_fp16 != nullptr) ? step_metas[36] : 0;
        const uint32_t anc_lo = (tree_mode != 0) ? static_cast<uint32_t>(step_metas[53 + t]) : 0u;
        const uint32_t anc_hi = (tree_mode != 0) ? static_cast<uint32_t>(step_metas[69 + t]) : 0u;
        auto get_rk = [&](int lag) -> float {
            const int u = pos - lag;
            if (u < base_pos) {
                return idx_raw_k_ring[(u & 3) * 128 + d];
            }
            const int src_row = (tree_mode != 0)
                ? static_cast<int>((((u - base_pos) < 8)
                    ? (anc_lo >> ((u - base_pos) * 4))
                    : (anc_hi >> ((u - base_pos - 8) * 4))) & 0xFu)
                : ((t >= split_m && u > base_pos + split_parent) ? (t - lag) : (u - base_pos));
            return idx_proj_b[static_cast<size_t>(src_row) * 640u + 512u + d];
        };
        const float pooled = 0.25f * (get_rk(3) + get_rk(2) + get_rk(1) + get_rk(0));
        const float sq = warp_sum(pooled * pooled);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(ik_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = pooled * inv * gw;
        __syncthreads();
        const int g_start = pos - 3;
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_rope(g_start, inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        if (alt_idx_block_k_fp16 != nullptr && tree_mode != 0) {
            alt_idx_block_k_fp16[static_cast<size_t>(t) * 128u + d] = f32_to_f16(out);
        } else if (alt_idx_block_k_fp16 != nullptr && t >= split_m) {
            alt_idx_block_k_fp16[static_cast<size_t>((pos >> 2) & 3) * 128u + d] = f32_to_f16(out);
        } else {
            idx_block_k_fp16[static_cast<size_t>(pos >> 2) * 128u + d] = f32_to_f16(out);
        }
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_qsa_idx_ring_commit(
    const float* idx_proj_b,                  // [B, 640]
    float* idx_raw_k_ring,                    // [4, 128]
    const int* step_metas,                    // step_metas[1] = base_pos
    int B,
    float* __restrict__ ring_snap_out) {      // Optional [4, 128] pre-commit snapshot
    q4_pdl_wait();
    const int start_pos = step_metas[1];
    const int d = threadIdx.x;
    if (ring_snap_out != nullptr) {
        ring_snap_out[0 * 128 + d] = idx_raw_k_ring[0 * 128 + d];
        ring_snap_out[1 * 128 + d] = idx_raw_k_ring[1 * 128 + d];
        ring_snap_out[2 * 128 + d] = idx_raw_k_ring[2 * 128 + d];
        ring_snap_out[3 * 128 + d] = idx_raw_k_ring[3 * 128 + d];
    }
    const int t0 = (B > 4) ? (B - 4) : 0;
    for (int t = t0; t < B; ++t) {
        idx_raw_k_ring[((start_pos + t) & 3) * 128 + d] =
            idx_proj_b[static_cast<size_t>(t) * 640u + 512 + d];
    }
    q4_pdl_trigger();
}

// Q3c. Solo Verify Multi-Query Shared `idx_block_k_fp16` QSA Block Scorer
// (`Grid: (score_ctas, ceil(B / 8))`, `Block: 256`, Issue #693 Track 3).
// Shares each `idx_block_k_fp16` load across up to 8 verify queries (`16 KiB` SMEM, `4 CTAs/SM`,
// `0-ULP` bit-exact FMA order!). Preserves exact dual-branch `alt_idx_block_k_fp16` semantics.
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_qsa_score_blocks(
    const float* idx_q_b,                         // [B, 4, 128] F32
    const uint16_t* idx_block_k_fp16,             // [max_blocks, 128] FP16
    const int* step_metas,                        // [B, 2]
    int mask_stride,
    float* __restrict__ block_scores_b,           // [B, mask_stride]
    const uint16_t* alt_idx_block_k_fp16,         // Optional [4, 128] FP16 scratch for Branch M
    int B_total) {
    q4_pdl_wait();
    const int q0 = static_cast<int>(blockIdx.y) * 8;
    const int q_cnt = (B_total - q0 < 8) ? (B_total - q0) : 8;
    if (q_cnt <= 0) { q4_pdl_trigger(); return; }

    int n_blocks_q[8];
    int max_n_blocks = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q < q_cnt) {
            const int nb = (step_metas[(q0 + q) * 2 + 1] + 1) >> 2;
            n_blocks_q[q] = nb;
            if (nb > max_n_blocks) max_n_blocks = nb;
        } else {
            n_blocks_q[q] = 0;
        }
    }
    if (max_n_blocks <= 512) { q4_pdl_trigger(); return; }

    const bool has_alt = (alt_idx_block_k_fp16 != nullptr);
    const int fork_pos = step_metas[1] + (has_alt ? step_metas[32] : 0);
    const int split_m = has_alt ? step_metas[33] : 65536;

    __shared__ float4 s_q[8][4][32];
    const int total_f4 = q_cnt * 128;
    for (int idx = threadIdx.x; idx < total_f4; idx += 256) {
        const int q = idx >> 7;
        const int rem = idx & 127;
        s_q[q][rem >> 5][rem & 31] =
            reinterpret_cast<const float4*>(idx_q_b + static_cast<size_t>(q0 + q) * 512u)[rem];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_stride = static_cast<int>(gridDim.x) * 8;
    const int blk0 = static_cast<int>(blockIdx.x) * 8 + warp;
    uint2 next_kv2_m = (blk0 < max_n_blocks)
        ? __ldcs(reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk0) * 128u) + lane)
        : make_uint2(0u, 0u);
    for (int blk = blk0; blk < max_n_blocks; blk += blk_stride) {
        const uint2 kv2_main = next_kv2_m;
        if (blk + blk_stride < max_n_blocks) {
            next_kv2_m = __ldcs(
                reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk + blk_stride) * 128u) + lane);
        }
        const float k0_m = f16_to_f32(kv2_main.x & 0xFFFFu);
        const float k1_m = f16_to_f32(kv2_main.x >> 16);
        const float k2_m = f16_to_f32(kv2_main.y & 0xFFFFu);
        const float k3_m = f16_to_f32(kv2_main.y >> 16);

        const bool past_fork = has_alt && ((blk * 4 + 3) > fork_pos);
        float k0_a = k0_m, k1_a = k1_m, k2_a = k2_m, k3_a = k3_m;
        if (past_fork) {
            const uint2 kv2_alt = reinterpret_cast<const uint2*>(
                alt_idx_block_k_fp16 + static_cast<size_t>(blk & 3) * 128u)[lane];
            k0_a = f16_to_f32(kv2_alt.x & 0xFFFFu);
            k1_a = f16_to_f32(kv2_alt.x >> 16);
            k2_a = f16_to_f32(kv2_alt.y & 0xFFFFu);
            k3_a = f16_to_f32(kv2_alt.y >> 16);
        }

        for (int q = 0; q < q_cnt; ++q) {
            if (n_blocks_q[q] > 512 && blk < n_blocks_q[q]) {
                const bool use_alt = past_fork && ((q0 + q) >= split_m);
                const float k0 = use_alt ? k0_a : k0_m;
                const float k1 = use_alt ? k1_a : k1_m;
                const float k2 = use_alt ? k2_a : k2_m;
                const float k3 = use_alt ? k3_a : k3_m;
                float tot = 0.0f;
                #pragma unroll
                for (int ih = 0; ih < 4; ++ih) {
                    const float4 qv = s_q[q][ih][lane];
                    const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
                    tot += fmaxf(d, 0.0f);
                }
                if (lane == 0) {
                    block_scores_b[static_cast<size_t>(q0 + q) * static_cast<size_t>(mask_stride) + blk] =
                        tot * 0.08838834764831845f;
                }
            }
        }
    }
    q4_pdl_trigger();
}

__device__ __forceinline__ void q4_radix_pick_bin_warp0(
    const uint32_t (*w_hist)[256],
    int rem_in,
    int shift,
    uint32_t pref,
    uint32_t msk,
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem,
    int& s_done) {
    const int l = threadIdx.x; // 0..31
    const int b_hi = 255 - l * 8;
    int c[8];
    int grp_sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int b = b_hi - j;
        uint32_t sum_b = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum_b += w_hist[w][b];
        c[j] = static_cast<int>(sum_b);
        grp_sum += c[j];
    }
    int inc = grp_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, off);
        if (l >= off) inc += v;
    }
    const uint32_t hit_mask = __ballot_sync(0xffffffffu, inc >= rem_in);
    const int win_lane = (hit_mask != 0u) ? (__ffs(hit_mask) - 1) : 31;
    if (l == win_lane) {
        int rem = rem_in - (inc - grp_sum);
        uint32_t chosen = 0u;
        int chosen_cnt = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c[j] >= rem) {
                chosen = static_cast<uint32_t>(b_hi - j);
                chosen_cnt = c[j];
                break;
            }
            rem -= c[j];
        }
        s_prefix = pref | (chosen << shift);
        s_mask = msk | (0xFFu << shift);
        s_k_rem = rem;
        if (chosen_cnt == rem) s_done = 1;
    }
}

__device__ __forceinline__ void q4_cp_async16_cg_pred(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = valid ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Q4. Issue #748 Track 2: 4-CTA/SM (`16.0 KiB` SMEM) Register-Q + 2-Stage `cp.async.cg` Persistent
// `BM = 32` x `BN = 32` FP16 Tensor Core `m16n8k16` QSA Block Scorer (`0-ULP` bit-exact!).
// - Eliminates `sA[4][16][68]` (`17.4 KiB -> 0 B` SMEM) by holding each warp's 4 queries directly
//   in 32 `uint32_t` registers across the entire persistent `blk_base += gridDim.x * 32` loop
//   (`16x-28x` fewer `idx_q_fp16` loads!).
// - Doubles `BM` (`16 -> 32`, `8` warps = `8` Q-groups of `4` queries) -> `2x` fewer `idx_block_k_fp16` loads!
// - XOR-swizzled `sB[2][32][64]` (`16,384 B` exact, 0 bank conflicts) -> `4 CTAs/SM` inside `64 KiB` carveout!
// Grid: `(gx, ceil(B / 32))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_qsa_score_blocks_tc(
    const uint16_t* __restrict__ idx_q_fp16,      // [B, 4, 128] FP16
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    int start_pos,
    int B,
    int mask_stride,
    float* __restrict__ block_scores_batch) {     // [B, mask_stride]
    // Issue #1696 Track 1: Tile-first L2-aware grid (`blockIdx.x = q_tile`, `blockIdx.y = k_stripe`)
    // so sibling query tiles execute concurrently in the same wave on the active key stripe in L2!
    const int q_cta = static_cast<int>(blockIdx.x) * 32;
    const int blk_start = static_cast<int>(blockIdx.y) * 32;
    const int last_q = (q_cta + 31 < B) ? (q_cta + 31) : (B - 1);
    const int max_n_blocks = (last_q >= q_cta) ? ((start_pos + last_q + 1) >> 2) : 0;
    if (max_n_blocks <= 512 || blk_start >= max_n_blocks) { q4_pdl_wait(); q4_pdl_trigger(); return; }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                    // 0..7 (`8` Q-groups of `4` queries = `32` queries!)
    const int lane = tid & 31;
    const int ar = lane >> 2;                     // 0..7
    const int kp_off = lane & 3;                  // 0..3
    const int q_local = ar & 3;                   // 0..3
    const int ih0 = ar >> 2;                      // 0 (lane < 16) or 1 (lane >= 16)
    const int ih1 = ih0 + 2;                      // 2 (lane < 16) or 3 (lane >= 16)
    const int qt = q_cta + warp * 4 + q_local;
    const bool q_valid = (qt < B);
    const int nb_q = q_valid ? ((start_pos + qt + 1) >> 2) : 0;

    __shared__ alignas(16) uint32_t sB[2][32][64]; // 16,384 B exact -> `3..4 CTAs/SM` inside `64 KiB` carveout!

    q4_pdl_wait();

    // Load warp's 4 queries ONCE into 32 `uint32_t` registers (`0 B` SMEM, reused across all K-tiles!).
    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if (q_valid) {
        const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(
            idx_q_fp16 + (static_cast<size_t>(qt) * 4u + ih0) * 128u);
        const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(
            idx_q_fp16 + (static_cast<size_t>(qt) * 4u + ih1) * 128u);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k0 = ks * 8 + kp_off;
            qa0[ks] = qp0[k0];
            qa1[ks] = qp1[k0];
            qa2[ks] = qp0[k0 + 4];
            qa3[ks] = qp1[k0 + 4];
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = 0u; qa1[ks] = 0u; qa2[ks] = 0u; qa3[ks] = 0u;
        }
    }

    const int c0 = tid >> 4;                      // 0..15 (`s=0`)
    const int c1 = c0 + 16;                       // 16..31 (`s=1`)
    const int q16 = tid & 15;                     // 0..15 (`uint4` = `8` FP16s)
    const int sq16_0 = q16 ^ (c0 & 7);
    const int sq16_1 = q16 ^ (c1 & 7);
    const int blk_step = static_cast<int>(gridDim.y) * 32;

    // Prologue: prefetch first 32-block K tile into stage 0 via `cp.async.cg`.
    {
        const int b0 = blk_start + c0;
        const int b1 = blk_start + c1;
        const bool v0 = (b0 < max_n_blocks);
        const bool v1 = (b1 < max_n_blocks);
        q4_cp_async16_cg_pred(
            &sB[0][c0][sq16_0 * 4],
            reinterpret_cast<const uint4*>(idx_block_k_fp16 + static_cast<size_t>(v0 ? b0 : 0) * 128u) + q16,
            v0);
        q4_cp_async16_cg_pred(
            &sB[0][c1][sq16_1 * 4],
            reinterpret_cast<const uint4*>(idx_block_k_fp16 + static_cast<size_t>(v1 ? b1 : 0) * 128u) + q16,
            v1);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    float* dst = q_valid
        ? (block_scores_batch + static_cast<size_t>(qt) * static_cast<size_t>(mask_stride))
        : nullptr;
    const int ld_r = lane & 7;                    // 0..7 (`ldmatrix.x4` row within sub-matrix)
    const int ld_sub = lane >> 3;                 // 0..3 (`ldmatrix.x4` sub-matrix index)

    int stage = 0;
    for (int blk_base = blk_start; blk_base < max_n_blocks; blk_base += blk_step) {
        const int next_blk = blk_base + blk_step;
        const bool has_next = (next_blk < max_n_blocks);
        if (has_next) {
            const int nstg = stage ^ 1;
            const int b0 = next_blk + c0;
            const int b1 = next_blk + c1;
            const bool v0 = (b0 < max_n_blocks);
            const bool v1 = (b1 < max_n_blocks);
            q4_cp_async16_cg_pred(
                &sB[nstg][c0][sq16_0 * 4],
                reinterpret_cast<const uint4*>(idx_block_k_fp16 + static_cast<size_t>(v0 ? b0 : 0) * 128u) + q16,
                v0);
            q4_cp_async16_cg_pred(
                &sB[nstg][c1][sq16_1 * 4],
                reinterpret_cast<const uint4*>(idx_block_k_fp16 + static_cast<size_t>(v1 ? b1 : 0) * 128u) + q16,
                v1);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int ld_row = kh * 8 + ld_r;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ksp = 0; ksp < 4; ++ksp) {
                uint32_t b0, b1, b2, b3;
                q4_ldmatrix_x4_b16(
                    b0, b1, b2, b3,
                    &sB[stage][ld_row][((ksp * 4 + ld_sub) ^ ld_r) * 4]);
                const int ks0 = ksp * 2;
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    qa0[ks0], qa1[ks0], qa2[ks0], qa3[ks0],
                    b0, b1);
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    qa0[ks0 + 1], qa1[ks0 + 1], qa2[ks0 + 1], qa3[ks0 + 1],
                    b2, b3);
            }
            float s0 = fmaxf(acc[0], 0.0f) + fmaxf(acc[2], 0.0f);
            float s1 = fmaxf(acc[1], 0.0f) + fmaxf(acc[3], 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
            if (lane < 16 && nb_q > 512) {
                const int out_b0 = blk_base + kh * 8 + kp_off * 2;
                if (out_b0 < nb_q) dst[out_b0] = s0 * 0.08838834764831845f;
                if (out_b0 + 1 < nb_q) dst[out_b0 + 1] = s1 * 0.08838834764831845f;
            }
        }
        if (has_next) __syncthreads();
        stage ^= 1;
    }
    q4_pdl_trigger();
}

// Issue #1696 Track 2 (`PrefillAndSwizzle.lean::q4_v3150_qsa_indexer_1696_sm120_resources`):
// `BM = 128` (`512` threads = `16` warps × `2` A-tiles/warp = `128` queries/CTA, `16,384 B` SMEM,
// `1 CTA/SM`, `REG <= 128`, `STACK: 0`) `4×` pooled-key-reuse QSA block scorer (`0-ULP`).
extern "C" __global__ void __launch_bounds__(512, 1) q4_pf_qsa_score_blocks_tc_bm128_1696(
    const uint16_t* __restrict__ idx_q_fp16,      // [B, 4, 128] FP16
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    int start_pos,
    int B,
    int mask_stride,
    float* __restrict__ block_scores_batch) {     // [B, mask_stride]
    const int q_cta = static_cast<int>(blockIdx.x) * 128;
    const int blk_start = static_cast<int>(blockIdx.y) * 32;
    const int last_q = (q_cta + 127 < B) ? (q_cta + 127) : (B - 1);
    const int max_n_blocks = (last_q >= q_cta) ? ((start_pos + last_q + 1) >> 2) : 0;
    if (max_n_blocks <= 512 || blk_start >= max_n_blocks) { q4_pdl_wait(); q4_pdl_trigger(); return; }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                    // 0..15 (`16` warps × `8` queries = `128` queries!)
    const int lane = tid & 31;
    const int ar = lane >> 2;                     // 0..7
    const int kp_off = lane & 3;                  // 0..3
    const int q_local = ar & 3;                   // 0..3
    const int ih0 = ar >> 2;                      // 0 (lane < 16) or 1 (lane >= 16)
    const int ih1 = ih0 + 2;                      // 2 (lane < 16) or 3 (lane >= 16)
    const int qt0 = q_cta + warp * 8 + q_local;
    const int qt1 = qt0 + 4;
    const bool q0_valid = (qt0 < B);
    const bool q1_valid = (qt1 < B);
    const int nb_q0 = q0_valid ? ((start_pos + qt0 + 1) >> 2) : 0;
    const int nb_q1 = q1_valid ? ((start_pos + qt1 + 1) >> 2) : 0;

    __shared__ alignas(16) uint32_t sB[2][32][64]; // 16,384 B exact inside `64 KiB` carveout (`64 KiB` L1 preserved!)

    q4_pdl_wait();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    uint32_t qb0[8], qb1[8], qb2[8], qb3[8];
    if (q0_valid) {
        const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(
            idx_q_fp16 + (static_cast<size_t>(qt0) * 4u + ih0) * 128u);
        const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(
            idx_q_fp16 + (static_cast<size_t>(qt0) * 4u + ih1) * 128u);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k0 = ks * 8 + kp_off;
            qa0[ks] = qp0[k0];
            qa1[ks] = qp1[k0];
            qa2[ks] = qp0[k0 + 4];
            qa3[ks] = qp1[k0 + 4];
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = 0u; qa1[ks] = 0u; qa2[ks] = 0u; qa3[ks] = 0u;
        }
    }
    if (q1_valid) {
        const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(
            idx_q_fp16 + (static_cast<size_t>(qt1) * 4u + ih0) * 128u);
        const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(
            idx_q_fp16 + (static_cast<size_t>(qt1) * 4u + ih1) * 128u);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k0 = ks * 8 + kp_off;
            qb0[ks] = qp0[k0];
            qb1[ks] = qp1[k0];
            qb2[ks] = qp0[k0 + 4];
            qb3[ks] = qp1[k0 + 4];
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qb0[ks] = 0u; qb1[ks] = 0u; qb2[ks] = 0u; qb3[ks] = 0u;
        }
    }

    const int c0 = tid >> 4;                      // 0..31 (`512` threads × `16 B` = `8,192 B` = full 32-block K tile!)
    const int q16 = tid & 15;                     // 0..15 (`uint4` = `8` FP16s)
    const int sq16_0 = q16 ^ (c0 & 7);
    const int blk_step = static_cast<int>(gridDim.y) * 32;

    {
        const int b_idx = blk_start + c0;
        const bool v0 = (b_idx < max_n_blocks);
        q4_cp_async16_cg_pred(
            &sB[0][c0][sq16_0 * 4],
            reinterpret_cast<const uint4*>(idx_block_k_fp16 + static_cast<size_t>(v0 ? b_idx : 0) * 128u) + q16,
            v0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    float* dst0 = q0_valid
        ? (block_scores_batch + static_cast<size_t>(qt0) * static_cast<size_t>(mask_stride))
        : nullptr;
    float* dst1 = q1_valid
        ? (block_scores_batch + static_cast<size_t>(qt1) * static_cast<size_t>(mask_stride))
        : nullptr;
    const int ld_r = lane & 7;
    const int ld_sub = lane >> 3;

    int stage = 0;
    for (int blk_base = blk_start; blk_base < max_n_blocks; blk_base += blk_step) {
        const int next_blk = blk_base + blk_step;
        const bool has_next = (next_blk < max_n_blocks);
        if (has_next) {
            const int nstg = stage ^ 1;
            const int b_idx = next_blk + c0;
            const bool v0 = (b_idx < max_n_blocks);
            q4_cp_async16_cg_pred(
                &sB[nstg][c0][sq16_0 * 4],
                reinterpret_cast<const uint4*>(idx_block_k_fp16 + static_cast<size_t>(v0 ? b_idx : 0) * 128u) + q16,
                v0);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int ld_row = kh * 8 + ld_r;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ksp = 0; ksp < 4; ++ksp) {
                uint32_t b0, b1, b2, b3;
                q4_ldmatrix_x4_b16(
                    b0, b1, b2, b3,
                    &sB[stage][ld_row][((ksp * 4 + ld_sub) ^ ld_r) * 4]);
                const int ks0 = ksp * 2;
                q4_mma_m16n8k16_f16(
                    acc0[0], acc0[1], acc0[2], acc0[3],
                    qa0[ks0], qa1[ks0], qa2[ks0], qa3[ks0],
                    b0, b1);
                q4_mma_m16n8k16_f16(
                    acc1[0], acc1[1], acc1[2], acc1[3],
                    qb0[ks0], qb1[ks0], qb2[ks0], qb3[ks0],
                    b0, b1);
                q4_mma_m16n8k16_f16(
                    acc0[0], acc0[1], acc0[2], acc0[3],
                    qa0[ks0 + 1], qa1[ks0 + 1], qa2[ks0 + 1], qa3[ks0 + 1],
                    b2, b3);
                q4_mma_m16n8k16_f16(
                    acc1[0], acc1[1], acc1[2], acc1[3],
                    qb0[ks0 + 1], qb1[ks0 + 1], qb2[ks0 + 1], qb3[ks0 + 1],
                    b2, b3);
            }
            float s00 = fmaxf(acc0[0], 0.0f) + fmaxf(acc0[2], 0.0f);
            float s01 = fmaxf(acc0[1], 0.0f) + fmaxf(acc0[3], 0.0f);
            float s10 = fmaxf(acc1[0], 0.0f) + fmaxf(acc1[2], 0.0f);
            float s11 = fmaxf(acc1[1], 0.0f) + fmaxf(acc1[3], 0.0f);
            s00 += __shfl_xor_sync(0xffffffffu, s00, 16);
            s01 += __shfl_xor_sync(0xffffffffu, s01, 16);
            s10 += __shfl_xor_sync(0xffffffffu, s10, 16);
            s11 += __shfl_xor_sync(0xffffffffu, s11, 16);
            if (lane < 16) {
                const int out_b0 = blk_base + kh * 8 + kp_off * 2;
                if (nb_q0 > 512) {
                    if (out_b0 < nb_q0) dst0[out_b0] = s00 * 0.08838834764831845f;
                    if (out_b0 + 1 < nb_q0) dst0[out_b0 + 1] = s01 * 0.08838834764831845f;
                }
                if (nb_q1 > 512) {
                    if (out_b0 < nb_q1) dst1[out_b0] = s10 * 0.08838834764831845f;
                    if (out_b0 + 1 < nb_q1) dst1[out_b0 + 1] = s11 * 0.08838834764831845f;
                }
            }
        }
        if (has_next) __syncthreads();
        stage ^= 1;
    }
    q4_pdl_trigger();
}

// Q5. SM120-Verified Deterministic Radix Top-512 Compact Selector (`57,492 B = 56.14 KiB <= 64 KiB` carveout!).
// Per-warp private `w_hist[8][256]` (zero cross-warp atomic stalls on `0xBF`/`0xBE`!) + Pass-1 candidate compaction
// (`s_cand`) + 1-barrier double-buffered output compaction.
// Works identically for Decode (`Grid (1, 1)`, `step_meta != nullptr`) and Batched Prefill (`Grid (1, B)`, `step_meta == nullptr`).
// Produces strictly ascending `sel_blocks[0 .. min(n_blocks, 512) - 1]` with `0-ULP` smallest-index tie-breaking!
constexpr int kQ4RadixSmemCap = leansonic::verified::kQ4RadixSmemCap1544; // 32,768 B static (`32K` tokens at 0 dyn SMEM; `+40,960 B` dyn -> `73.7K` tokens in SMEM!)
extern "C" __global__ void __launch_bounds__(256, 1) q4_qsa_select_top512_radix(
    const float* scores_batch,                    // [B_or_1, mask_stride]
    const int* step_meta,                         // if non-null: pos = step_meta[1]; else pos = start_pos + blockIdx.y
    int start_pos,
    int mask_stride,
    int32_t* __restrict__ sel_blocks_batch) {     // [B_or_1, 512]
    q4_pdl_wait();
    extern __shared__ uint32_t dyn_u[];
    __shared__ uint32_t smem_u[kQ4RadixSmemCap];  // 32,768 B
    __shared__ uint16_t s_cand[kQ4RadixSmemCap];  // 16,384 B
    __shared__ uint32_t w_hist[8][256];           //  8,192 B
    __shared__ int s_w_eq[2][8];                  //     64 B
    __shared__ int s_w_gt[2][8];                  //     64 B
    __shared__ uint32_t s_prefix, s_mask;         //      8 B
    __shared__ int s_k_rem, s_done, s_cand_cnt;   //     12 B -> Total static = 57,492 B (`56.14 KiB <= 64 KiB` carveout!)

    uint32_t dyn_bytes = 0u;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn_bytes));
    const int smem_u_cap = kQ4RadixSmemCap + static_cast<int>(dyn_bytes >> 2);
    auto rd_smem_u = [&](int idx) -> uint32_t {
        return (idx < kQ4RadixSmemCap) ? smem_u[idx] : dyn_u[idx - kQ4RadixSmemCap];
    };
    auto wr_smem_u = [&](int idx, uint32_t val) {
        if (idx < kQ4RadixSmemCap) smem_u[idx] = val;
        else dyn_u[idx - kQ4RadixSmemCap] = val;
    };

    const int b_tok = blockIdx.y;
    const int pos = (step_meta != nullptr) ? step_meta[b_tok * 2 + 1] : (start_pos + b_tok);
    const int n_blocks = (pos + 1) >> 2;
    const float* scores = scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
    int32_t* out_sel = sel_blocks_batch + static_cast<size_t>(b_tok) * 512u;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    if (n_blocks <= 512) {
        for (int i = tid; i < n_blocks; i += 256) {
            out_sel[i] = i;
        }
        q4_pdl_trigger();
        return;
    }

    auto clear_whist = [&]() {
        #pragma unroll
        for (int w = 0; w < 8; ++w) w_hist[w][tid] = 0u;
    };

    const bool cache_smem = (n_blocks <= smem_u_cap);
    clear_whist();
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = 512;
        s_done = 0;
        s_cand_cnt = 0;
    }
    __syncthreads();

    if (cache_smem) {
        for (int base = 0; base < n_blocks; base += 256) {
            const int i = base + tid;
            const bool valid = (i < n_blocks);
            const uint32_t u = valid ? q4_float_to_ord_u32(scores[i]) : 0u;
            if (valid) wr_smem_u(i, u);
            const uint32_t active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t bin = u >> 24;
                const uint32_t peers = __match_any_sync(active, bin);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            q4_radix_pick_bin_warp0(w_hist, 512, 24, 0u, 0u, s_prefix, s_mask, s_k_rem, s_done);
        }
        __syncthreads();

        // Pass 1 (`shift = 16`): histogram matching items AND compact matching indices into `s_cand`!
        if (!s_done) {
            clear_whist();
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const uint32_t u = (i < n_blocks) ? rd_smem_u(i) : 0u;
                const bool match = (i < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                int w_base = 0;
                if (lane == 0) w_base = atomicAdd(&s_cand_cnt, __popc(active));
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (match) {
                    const int slot = w_base + __popc(active & lane_mask_lt);
                    if (slot < kQ4RadixSmemCap) s_cand[slot] = static_cast<uint16_t>(i);
                    const uint32_t bin = (u >> 16) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(w_hist, s_k_rem, 16, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }

        // Passes 2 & 3 (`shift = 8, 0`): scan ONLY the compacted `s_cand[0..cand_cnt-1]` (or SMEM `rd_smem_u` if `cand_cnt > 8192`)!
        const int cand_cnt = s_cand_cnt;
        const bool cand_fits = (cand_cnt <= kQ4RadixSmemCap);
        #pragma unroll
        for (int pass = 2; pass < 4; ++pass) {
            if (s_done) break;
            const int shift = 24 - pass * 8;
            clear_whist();
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            const int scan_n = cand_fits ? cand_cnt : n_blocks;
            for (int base = 0; base < scan_n; base += 256) {
                const int ci = base + tid;
                const uint32_t u = (ci < scan_n)
                    ? rd_smem_u(cand_fits ? static_cast<int>(s_cand[ci]) : ci)
                    : 0u;
                const bool match = (ci < scan_n) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                if (match) {
                    const uint32_t bin = (u >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(w_hist, s_k_rem, shift, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }
    } else {
        // Pass 0 (`shift = 24`) over global `scores`:
        {
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const bool valid = (i < n_blocks);
                const uint32_t u = valid ? q4_float_to_ord_u32(scores[i]) : 0u;
                const uint32_t active = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const uint32_t bin = u >> 24;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(w_hist, 512, 24, 0u, 0u, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }
        // Pass 1 (`shift = 16`): compact matching `u` values into `smem_u[0..kQ4RadixSmemCap-1]`!
        if (!s_done) {
            clear_whist();
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const uint32_t u = (i < n_blocks) ? q4_float_to_ord_u32(scores[i]) : 0u;
                const bool match = (i < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                int w_base = 0;
                if (lane == 0) w_base = atomicAdd(&s_cand_cnt, __popc(active));
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (match) {
                    const int slot = w_base + __popc(active & lane_mask_lt);
                    if (slot < kQ4RadixSmemCap) smem_u[slot] = u;
                    const uint32_t bin = (u >> 16) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(w_hist, s_k_rem, 16, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }
        const int cand_cnt = s_cand_cnt;
        const bool compacted = (cand_cnt <= kQ4RadixSmemCap);
        #pragma unroll
        for (int pass = 2; pass < 4; ++pass) {
            if (s_done) break;
            const int shift = 24 - pass * 8;
            clear_whist();
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            if (compacted) {
                for (int base = 0; base < cand_cnt; base += 256) {
                    const int ci = base + tid;
                    const uint32_t u = (ci < cand_cnt) ? smem_u[ci] : 0u;
                    const bool match = (ci < cand_cnt) && ((u & msk) == pref);
                    const uint32_t active = __ballot_sync(0xffffffffu, match);
                    if (active == 0u) continue;
                    if (match) {
                        const uint32_t bin = (u >> shift) & 0xFFu;
                        const uint32_t peers = __match_any_sync(active, bin);
                        if (lane == (__ffs(peers) - 1)) {
                            atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
                }
            } else {
                for (int base = 0; base < n_blocks; base += 256) {
                    const int i = base + tid;
                    const uint32_t u = (i < n_blocks) ? q4_float_to_ord_u32(scores[i]) : 0u;
                    const bool match = (i < n_blocks) && ((u & msk) == pref);
                    const uint32_t active = __ballot_sync(0xffffffffu, match);
                    if (active == 0u) continue;
                    if (match) {
                        const uint32_t bin = (u >> shift) & 0xFFu;
                        const uint32_t peers = __match_any_sync(active, bin);
                        if (lane == (__ffs(peers) - 1)) {
                            atomicAdd(&w_hist[warp_id][bin], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(w_hist, s_k_rem, shift, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }
    }

    const uint32_t thr_u = s_prefix;
    const uint32_t final_mask = s_mask;
    const int k_rem = s_k_rem;

    int out_cursor = 0;
    int eq_consumed = 0;
    for (int base = 0, step = 0; base < n_blocks; base += 256, ++step) {
        const int ping = step & 1;
        const int i = base + tid;
        const uint32_t raw_u = (i < n_blocks)
            ? (cache_smem ? rd_smem_u(i) : q4_float_to_ord_u32(scores[i]))
            : 0u;
        const uint32_t u = raw_u & final_mask;
        const bool is_gt = (i < n_blocks) && (u > thr_u);
        const bool is_eq = (i < n_blocks) && (u == thr_u);
        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t gt_ballot = __ballot_sync(0xffffffffu, is_gt);
        const int eq_w_prefix = __popc(eq_ballot & lane_mask_lt);
        const int gt_w_prefix = __popc(gt_ballot & lane_mask_lt);
        if (lane == 0) {
            s_w_eq[ping][warp_id] = __popc(eq_ballot);
            s_w_gt[ping][warp_id] = __popc(gt_ballot);
        }
        __syncthreads();

        int eq_before_warp = eq_consumed;
        int taken_before_warp = 0;
        int total_eq_chunk = 0, total_gt_chunk = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int weq = s_w_eq[ping][w];
            const int wgt = s_w_gt[ping][w];
            if (w < warp_id) {
                const int rem_for_w = k_rem - eq_before_warp;
                const int eq_take_w = (rem_for_w > 0) ? ((rem_for_w < weq) ? rem_for_w : weq) : 0;
                taken_before_warp += wgt + eq_take_w;
                eq_before_warp += weq;
            }
            total_eq_chunk += weq;
            total_gt_chunk += wgt;
        }
        const int rem_chunk = k_rem - eq_consumed;
        const int eq_taken_chunk = (rem_chunk > 0)
            ? ((rem_chunk < total_eq_chunk) ? rem_chunk : total_eq_chunk)
            : 0;
        const bool take_eq = is_eq && ((eq_before_warp + eq_w_prefix) < k_rem);
        if (is_gt || take_eq) {
            const int rem_this_w = k_rem - eq_before_warp;
            const int eq_before_lane = is_gt
                ? ((rem_this_w > 0) ? ((rem_this_w < eq_w_prefix) ? rem_this_w : eq_w_prefix) : 0)
                : eq_w_prefix;
            out_sel[out_cursor + taken_before_warp + gt_w_prefix + eq_before_lane] = i;
        }
        out_cursor += total_gt_chunk + eq_taken_chunk;
        eq_consumed += total_eq_chunk;
    }
    q4_pdl_trigger();
}

// ============================================================================
// Issue `#1567` (Clean-Room `basalt#4963`): Exact `0-ULP` Two-Pass `INT8-g16`
// Decode QSA Block Selector (`256 -> 160 B/block`, `-37.5%` QSA Indexer VRAM)
// ============================================================================
// Chunk-64 Interleaved Layout (`10,240 B / 64 blocks = 160 B/block`, 16B & 128B aligned):
//   [   0 ..  8192): q_i8[64][128]      (128 B/block = 8 groups x 16 int8)
//   [8192 ..  9216): scales_f16[64][8]  ( 16 B/block = 8 x FP16 scales)
//   [9216 ..  9472): r_eff_f32[64]      (  4 B/block = upward-rounded error radius)
//   [9472 .. 10240): pad[768]           ( 12 B/block, untouched during cp.async.cg.16)
// Lean 4 Proofs: `spec/LeanSonic/Proofs/QsaInt8ExactSelect1567.lean`.

constexpr int kQsaDecQ8MinBlocks1567        = leansonic::verified::kQsaDecQ8MinBlocks1567;
constexpr int kQsaDecQ8BlockBytes1567       = leansonic::verified::kQsaDecQ8BlockBytes1567;
constexpr int kQsaDecQ8ChunkBlocks1567      = leansonic::verified::kQsaDecQ8ChunkBlocks1567;
constexpr int kQsaDecQ8ChunkBytes1567       = leansonic::verified::kQsaDecQ8ChunkBytes1567;
constexpr int kQsaDecQ8ChunkActiveBytes1567 = leansonic::verified::kQsaDecQ8ChunkActiveBytes1567;
constexpr int kQsaDecQ8SampleBlocks1567     = leansonic::verified::kQsaDecQ8SampleBlocks1567;
constexpr int kQsaDecQ8MaxSurvivors1567     = leansonic::verified::kQsaDecQ8MaxSurvivors1567;
constexpr int kQsaDecQ8MaxUncertain1567     = leansonic::verified::kQsaDecQ8MaxUncertain1567;
constexpr int kQsaDecQ8TopK1567             = leansonic::verified::kQsaDecQ8TopK1567;

__device__ __forceinline__ float q4_ptx_sqrt_ru_1567(float x) {
    float r;
    asm("sqrt.rp.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float q4_ptx_rcp_rn_1567(float x) {
    float r;
    asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float q4_warp_sum_ru_1567(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_ru(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void q4_qsa_q8_quant_one_block_warp_1567(
    const uint16_t* __restrict__ idx_block_k_fp16,
    uint8_t* __restrict__ idx_q8,
    int blk) {
    const int lane = threadIdx.x & 31;
    const uint2 kv2 = reinterpret_cast<const uint2*>(
        idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[lane];
    const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
    const float k1 = f16_to_f32(kv2.x >> 16);
    const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
    const float k3 = f16_to_f32(kv2.y >> 16);

    const bool bad = !(isfinite(k0) && isfinite(k1) && isfinite(k2) && isfinite(k3));
    float amax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint16_t s_f16 = (amax > 0.0f && isfinite(amax))
        ? f32_to_f16(amax * (1.0f / 127.0f))
        : static_cast<uint16_t>(0u);
    const float s_f32 = f16_to_f32(s_f16);
    const float inv_s = (s_f32 > 0.0f) ? q4_ptx_rcp_rn_1567(s_f32) : 0.0f;

    auto q_clip = [&](float x) -> int {
        int q = __float2int_rn(x * inv_s);
        return (q < -127) ? -127 : ((q > 127) ? 127 : q);
    };
    const int q0 = q_clip(k0);
    const int q1 = q_clip(k1);
    const int q2 = q_clip(k2);
    const int q3 = q_clip(k3);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);

    const size_t chunk_off = static_cast<size_t>(blk >> 6) * static_cast<size_t>(kQsaDecQ8ChunkBytes1567);
    const int lb = blk & 63;
    uint8_t* chunk_ptr = idx_q8 + chunk_off;
    *reinterpret_cast<uint32_t*>(chunk_ptr + lb * 128 + lane * 4) = packed;
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint16_t*>(chunk_ptr + 8192 + lb * 16 + (lane >> 2) * 2) = s_f16;
    }

    auto err_hi = [&](float kv, int qv) -> float {
        const float dq = static_cast<float>(qv) * s_f32;
        return fmaxf(fabsf(__fsub_ru(kv, dq)), fabsf(__fsub_rd(kv, dq)));
    };
    const float e0 = err_hi(k0, q0);
    const float e1 = err_hi(k1, q1);
    const float e2 = err_hi(k2, q2);
    const float e3 = err_hi(k3, q3);
    const float e2_sum = q4_warp_sum_ru_1567(
        __fmaf_ru(e0, e0, __fmaf_ru(e1, e1, __fmaf_ru(e2, e2, __fmul_ru(e3, e3)))));
    const float k2_sum = q4_warp_sum_ru_1567(
        __fmaf_ru(k0, k0, __fmaf_ru(k1, k1, __fmaf_ru(k2, k2, __fmul_ru(k3, k3)))));
    const bool any_bad = (__ballot_sync(0xffffffffu, bad) != 0u);
    if (lane == 0) {
        const float r_eff = any_bad
            ? __int_as_float(0x7F800000)
            : __fmaf_ru(1.0f / 262144.0f, q4_ptx_sqrt_ru_1567(k2_sum), q4_ptx_sqrt_ru_1567(e2_sum));
        *reinterpret_cast<float*>(chunk_ptr + 9216 + lb * 4) = r_eff;
    }
}

__device__ __forceinline__ float q4_qsa_q8_score_warp_1567(
    const float4 s_q[4][32],
    uint32_t q_packed,
    float s_f32) {
    const int lane = threadIdx.x & 31;
    const float k0 = static_cast<float>(static_cast<int8_t>(q_packed & 0xFFu)) * s_f32;
    const float k1 = static_cast<float>(static_cast<int8_t>((q_packed >> 8) & 0xFFu)) * s_f32;
    const float k2 = static_cast<float>(static_cast<int8_t>((q_packed >> 16) & 0xFFu)) * s_f32;
    const float k3 = static_cast<float>(static_cast<int8_t>((q_packed >> 24) & 0xFFu)) * s_f32;
    float tot = 0.0f;
    #pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        const float4 qv = s_q[ih][lane];
        const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
        tot += fmaxf(d, 0.0f);
    }
    return tot * 0.08838834764831845f;
}

__device__ __forceinline__ float q4_qsa_exact_score_warp_1567(
    const float4 s_q[4][32],
    const uint16_t* __restrict__ idx_block_k_fp16,
    int blk) {
    const int lane = threadIdx.x & 31;
    const uint2 kv2 = reinterpret_cast<const uint2*>(
        idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[lane];
    const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
    const float k1 = f16_to_f32(kv2.x >> 16);
    const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
    const float k3 = f16_to_f32(kv2.y >> 16);
    float tot = 0.0f;
    #pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        const float4 qv = s_q[ih][lane];
        const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
        tot += fmaxf(d, 0.0f);
    }
    return tot * 0.08838834764831845f;
}

__device__ __forceinline__ void q4_radix_pick_bin_warp0_flat_1567(
    const uint32_t* s_hist,
    int rem_in,
    int shift,
    uint32_t pref,
    uint32_t msk,
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem,
    int& s_done) {
    const int l = threadIdx.x; // 0..31
    const int b_hi = 255 - l * 8;
    int c[8];
    int grp_sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = static_cast<int>(s_hist[b_hi - j]);
        grp_sum += c[j];
    }
    int inc = grp_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, off);
        if (l >= off) inc += v;
    }
    const uint32_t hit_mask = __ballot_sync(0xffffffffu, inc >= rem_in);
    const int win_lane = (hit_mask != 0u) ? (__ffs(hit_mask) - 1) : 31;
    if (l == win_lane) {
        int rem = rem_in - (inc - grp_sum);
        uint32_t chosen = 0u;
        int chosen_cnt = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c[j] >= rem) {
                chosen = static_cast<uint32_t>(b_hi - j);
                chosen_cnt = c[j];
                break;
            }
            rem -= c[j];
        }
        s_prefix = pref | (chosen << shift);
        s_mask = msk | (0xFFu << shift);
        s_k_rem = rem;
        if (chosen_cnt == rem) s_done = 1;
    }
}

template <typename Getter>
__device__ __forceinline__ void q4_qsa_radix_kth_1567(
    int count,
    int k_target,
    int max_passes,
    Getter get_key,
    uint32_t* s_hist,
    uint32_t& s_prefix,
    uint32_t& s_mask,
    int& s_k_rem,
    int& s_done) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    __syncthreads();
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = k_target;
        s_done = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < max_passes; ++pass) {
        if (s_done) break;
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int base = 0; base < count; base += 256) {
            const int i = base + tid;
            const bool valid = (i < count);
            const uint32_t u = valid ? get_key(i) : 0u;
            const bool match = valid && ((u & msk) == pref);
            const uint32_t active = __ballot_sync(0xffffffffu, match);
            if (active == 0u) continue;
            if (match) {
                const uint32_t bin = (u >> shift) & 0xFFu;
                const uint32_t peers = __match_any_sync(active, bin);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            q4_radix_pick_bin_warp0_flat_1567(
                s_hist, s_k_rem, shift, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
        }
        __syncthreads();
    }
}

// K1 (#1567): Range quantizer from FP16 `idx_block_k_fp16[start_blk .. start_blk+n_new)` -> `idx_q8`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_quant_idx_q8_blocks_1567(
    const uint16_t* __restrict__ idx_block_k_fp16,
    uint8_t* __restrict__ idx_q8,
    int start_blk,
    int n_new_blocks) {
    q4_pdl_wait();
    const int warp = threadIdx.x >> 5;
    for (int off = blockIdx.x * 8 + warp; off < n_new_blocks; off += gridDim.x * 8) {
        q4_qsa_q8_quant_one_block_warp_1567(idx_block_k_fp16, idx_q8, start_blk + off);
    }
    q4_pdl_trigger();
}

// K2 (#1567): CUDA-Graph safe single-step decode quantizer (solo or multi-slot via `ibk_ptrs`).
extern "C" __global__ void __launch_bounds__(32, 4) q4_qsa_quant_idx_q8_decode_1567(
    const uint16_t* __restrict__ ibk_single,
    uint8_t* __restrict__ iq8_single,
    const uint64_t* __restrict__ ibk_ptrs,
    const uint64_t* __restrict__ iq8_ptrs,
    const int* __restrict__ step_metas) {
    q4_pdl_wait();
    const size_t sl = blockIdx.y;
    const int pos = step_metas[sl * 2 + 1];
    if ((pos & 3) == 3) {
        const uint16_t* ibk = (ibk_ptrs != nullptr)
            ? reinterpret_cast<const uint16_t*>(ibk_ptrs[sl])
            : ibk_single;
        uint8_t* iq8 = (iq8_ptrs != nullptr)
            ? reinterpret_cast<uint8_t*>(iq8_ptrs[sl])
            : iq8_single;
        if (iq8 != nullptr) {
            q4_qsa_q8_quant_one_block_warp_1567(ibk, iq8, pos >> 2);
        }
    }
    q4_pdl_trigger();
}

// K3 (#1567): Pass 1 — 16-CTA Parallel Contiguous Chunk-64 Sample (`1,024` blocks across 16 SMs,
// `11.3 KiB` SMEM, zero atomics, zero inter-CTA races, `~3 us`!).
// `meta` layout per slot (`1056` x `u32` = `4,224 B`):
//   [0]: Q_bound_bits, [1]: surv_cnt (0), [2]: fallback_flag (0), [3]: diag (n_def<<16 | n_unc)
//   [4 .. 1028): sample_lo[1024]
//   [1028 .. 1044): sample_bad[16] (1 per CTA -> race-free!)
constexpr int kQsaDecQ8MetaStride1567 = leansonic::verified::kQsaDecQ8MetaStride1597;

extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_q8_sample_floor_1567(
    const float* __restrict__ idx_q_b,            // [B_or_1, 4, 128] F32
    const uint8_t* __restrict__ iq8_single,
    const uint64_t* __restrict__ iq8_ptrs,
    const int* __restrict__ step_metas,
    float delta_scale,                            // 1.0f normally; 0.0f ONLY for Gate 5 Red->Green test
    uint32_t* __restrict__ meta_b) {              // [B_or_1, kQsaDecQ8MetaStride1567]
    q4_pdl_wait();
    __shared__ float4 s_q[4][32];                 //  2,048 B
    __shared__ __align__(16) uint8_t s_chunk[kQsaDecQ8ChunkActiveBytes1567]; // 9,472 B
    __shared__ float s_hnorm[4];                  //     16 B
    __shared__ uint32_t s_bad;                    //      4 B -> Total = 11,540 B (`11.3 KiB`)

    const size_t sl = blockIdx.y;
    const int si = blockIdx.x;                    // 0..15
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = (step_metas[sl * 2 + 1] + 1) >> 2;
    uint32_t* meta = meta_b + sl * static_cast<size_t>(kQsaDecQ8MetaStride1567);
    const uint8_t* iq8 = (iq8_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(iq8_ptrs[sl])
        : iq8_single;

    if (n_blocks < kQsaDecQ8MinBlocks1567 || iq8 == nullptr) {
        if (tid == 0) {
            if (si == 0) {
                meta[0] = 0u;
                meta[1] = 0u;
                meta[2] = 1u;
                meta[3] = 0u;
            }
            meta[1028 + si] = 1u;
        }
        q4_pdl_trigger();
        return;
    }

    if (tid == 0) s_bad = 0u;
    if (tid < 128) {
        const float4 qv = reinterpret_cast<const float4*>(idx_q_b + sl * 512u)[tid];
        s_q[tid >> 5][tid & 31] = qv;
        const bool q_bad = !(isfinite(qv.x) && isfinite(qv.y) && isfinite(qv.z) && isfinite(qv.w));
        if (q_bad) atomicOr(&s_bad, 1u);
        const float q2 = q4_warp_sum_ru_1567(
            __fmaf_ru(qv.x, qv.x, __fmaf_ru(qv.y, qv.y, __fmaf_ru(qv.z, qv.z, __fmul_ru(qv.w, qv.w)))));
        if (lane == 0) s_hnorm[warp_id] = q4_ptx_sqrt_ru_1567(q2);
    }

    const int n_chunks = (n_blocks + kQsaDecQ8ChunkBlocks1567 - 1) / kQsaDecQ8ChunkBlocks1567;
    const int mid_chunks = n_chunks - 12;
    const int c = (si < 4) ? si : ((si < 12) ? (n_chunks - 8 + (si - 4)) : (4 + (((si - 12) * mid_chunks) >> 2)));
    const uint8_t* src = iq8 + static_cast<size_t>(c) * static_cast<size_t>(kQsaDecQ8ChunkBytes1567);
    for (int v = tid; v < (kQsaDecQ8ChunkActiveBytes1567 >> 4); v += 256) {
        q4_cp_async16_cg_pred(s_chunk + (v << 4), src + (v << 4), true);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const float sum_h = __fadd_ru(__fadd_ru(s_hnorm[0], s_hnorm[1]), __fadd_ru(s_hnorm[2], s_hnorm[3]));
    const float q_bound = __fmul_ru(0.088388355f, __fmul_ru(1.0001f, sum_h)) * delta_scale;
    if (tid == 0 && !isfinite(q_bound)) atomicOr(&s_bad, 1u);

    uint32_t* sample_lo = meta + 4;
    const int blk_base = c * kQsaDecQ8ChunkBlocks1567;
    const int ord_base = si * kQsaDecQ8ChunkBlocks1567;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int lb = iter * 8 + warp_id;
        const int blk = blk_base + lb;
        if (blk < n_blocks) {
            const uint32_t q_packed = *reinterpret_cast<const uint32_t*>(s_chunk + lb * 128 + lane * 4);
            const uint16_t s_f16 = *reinterpret_cast<const uint16_t*>(s_chunk + 8192 + lb * 16 + (lane >> 2) * 2);
            const float s_hat = q4_qsa_q8_score_warp_1567(s_q, q_packed, f16_to_f32(s_f16));
            if (lane == 0) {
                const float r_eff = *reinterpret_cast<const float*>(s_chunk + 9216 + lb * 4);
                const float delta = __fmul_ru(q_bound, r_eff);
                const float lo = __fadd_rd(s_hat, -delta);
                if (!(isfinite(s_hat) && isfinite(r_eff) && isfinite(delta) && isfinite(lo))) {
                    atomicOr(&s_bad, 1u);
                    sample_lo[ord_base + lb] = 0u;
                } else {
                    sample_lo[ord_base + lb] = q4_float_to_ord_u32(lo);
                }
            }
        } else if (lane == 0) {
            sample_lo[ord_base + lb] = 0u;
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (si == 0) {
            meta[0] = __float_as_uint(q_bound);
            meta[1] = 0u;
            meta[2] = 0u;
            meta[3] = 0u;
        }
        meta[1028 + si] = s_bad;
    }
    q4_pdl_trigger();
}

// K4 (#1567): Pass 2 — L2-Broadcast 2-Pass Floor Pick + 2-Stage `cp.async.cg.16` `INT8-g16` Fast-Reject Scan.
extern "C" __global__ void __launch_bounds__(256, 2) q4_qsa_q8_scan_filter_1567(
    const float* __restrict__ idx_q_b,
    const uint8_t* __restrict__ iq8_single,
    const uint64_t* __restrict__ iq8_ptrs,
    const int* __restrict__ step_metas,
    uint32_t* __restrict__ meta_b,
    int32_t* __restrict__ surv_blk_b,             // [B_or_1, kQsaDecQ8MaxSurvivors1567]
    uint32_t* __restrict__ surv_lo_b,             // [B_or_1, kQsaDecQ8MaxSurvivors1567]
    uint32_t* __restrict__ surv_hi_b) {           // [B_or_1, kQsaDecQ8MaxSurvivors1567]
    q4_pdl_wait();
    __shared__ float4 s_q[4][32];                 //  2,048 B
    __shared__ __align__(16) uint8_t s_chunk[2][kQsaDecQ8ChunkActiveBytes1567]; // 18,944 B
    __shared__ uint32_t s_hist[256];              //  1,024 B
    __shared__ uint32_t s_prefix, s_mask, s_any_bad; //  12 B
    __shared__ int s_k_rem, s_done;               //      8 B -> Total = 22,036 B (`21.5 KiB <= 31 KiB`!)

    const size_t sl = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = (step_metas[sl * 2 + 1] + 1) >> 2;
    uint32_t* meta = meta_b + sl * static_cast<size_t>(kQsaDecQ8MetaStride1567);
    if (n_blocks < kQsaDecQ8MinBlocks1567) {
        q4_pdl_trigger();
        return;
    }
    if (tid == 0) s_any_bad = meta[2];
    __syncthreads();
    if (tid < 16 && meta[1028 + tid] != 0u) atomicOr(&s_any_bad, 1u);
    __syncthreads();
    if (s_any_bad != 0u) {
        if (tid == 0 && blockIdx.x == 0) atomicOr(&meta[2], 1u);
        q4_pdl_trigger();
        return;
    }

    const uint8_t* iq8 = (iq8_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(iq8_ptrs[sl])
        : iq8_single;
    if (tid < 128) {
        s_q[tid >> 5][tid & 31] = reinterpret_cast<const float4*>(idx_q_b + sl * 512u)[tid];
    }
    const float q_bound = __uint_as_float(meta[0]);
    const uint32_t* sample_lo = meta + 4;
    q4_qsa_radix_kth_1567(
        1024, kQsaDecQ8TopK1567, 2,
        [&](int i) { return sample_lo[i]; },
        s_hist, s_prefix, s_mask, s_k_rem, s_done);
    const uint32_t f_floor_ord = s_prefix;
    int32_t* surv_blk = surv_blk_b + sl * static_cast<size_t>(kQsaDecQ8MaxSurvivors1567);
    uint32_t* surv_lo = surv_lo_b + sl * static_cast<size_t>(kQsaDecQ8MaxSurvivors1567);
    uint32_t* surv_hi = surv_hi_b + sl * static_cast<size_t>(kQsaDecQ8MaxSurvivors1567);

    const int n_chunks = (n_blocks + kQsaDecQ8ChunkBlocks1567 - 1) / kQsaDecQ8ChunkBlocks1567;
    const int c0 = blockIdx.x;
    if (c0 >= n_chunks) {
        q4_pdl_trigger();
        return;
    }

    auto issue_chunk = [&](int stg, int c) {
        const uint8_t* src = iq8 + static_cast<size_t>(c) * static_cast<size_t>(kQsaDecQ8ChunkBytes1567);
        for (int v = tid; v < (kQsaDecQ8ChunkActiveBytes1567 >> 4); v += 256) {
            q4_cp_async16_cg_pred(s_chunk[stg] + (v << 4), src + (v << 4), true);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    int stg = 0;
    issue_chunk(0, c0);
    for (int c = c0; c < n_chunks; c += gridDim.x) {
        const int c_next = c + gridDim.x;
        const bool has_next = (c_next < n_chunks);
        if (has_next) {
            issue_chunk(stg ^ 1, c_next);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const uint8_t* ch = s_chunk[stg];
        const int blk_base = c * kQsaDecQ8ChunkBlocks1567;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int lb = iter * 8 + warp_id;
            const int blk = blk_base + lb;
            if (blk >= n_blocks) break;
            const uint32_t q_packed = *reinterpret_cast<const uint32_t*>(ch + lb * 128 + lane * 4);
            const uint16_t s_f16 = *reinterpret_cast<const uint16_t*>(ch + 8192 + lb * 16 + (lane >> 2) * 2);
            const float s_hat = q4_qsa_q8_score_warp_1567(s_q, q_packed, f16_to_f32(s_f16));
            if (lane == 0) {
                const float r_eff = *reinterpret_cast<const float*>(ch + 9216 + lb * 4);
                const float delta = __fmul_ru(q_bound, r_eff);
                const float hi = __fadd_ru(s_hat, delta);
                const float lo = __fadd_rd(s_hat, -delta);
                if (!(isfinite(s_hat) && isfinite(r_eff) && isfinite(delta) && isfinite(hi) && isfinite(lo))) {
                    atomicOr(&meta[2], 1u);
                } else {
                    const uint32_t hi_ord = q4_float_to_ord_u32(hi);
                    if (hi_ord >= f_floor_ord) {
                        const uint32_t slot = atomicAdd(&meta[1], 1u);
                        if (slot < static_cast<uint32_t>(kQsaDecQ8MaxSurvivors1567)) {
                            surv_blk[slot] = blk;
                            surv_lo[slot] = q4_float_to_ord_u32(lo);
                            surv_hi[slot] = hi_ord;
                        } else {
                            atomicOr(&meta[2], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        stg ^= 1;
    }
    q4_pdl_trigger();
}

// K5 (#1567): Pass 3 — 3-Way Bracket + Uncertain-Only Exact FP16 Rescore + Bitwise-Identical
// Ascending Top-512 Emit (with built-in Graph-safe Fail-Closed Exact FP16 Fallback).
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_q8_bracket_rescore_emit_1567(
    const float* __restrict__ idx_q_b,
    const uint16_t* __restrict__ ibk_single,
    const uint64_t* __restrict__ ibk_ptrs,
    const int* __restrict__ step_metas,
    uint32_t* __restrict__ meta_b,
    int32_t* __restrict__ surv_blk_b,
    uint32_t* __restrict__ surv_lo_b,
    uint32_t* __restrict__ surv_hi_b,
    float* __restrict__ fallback_scores_b,
    int mask_stride,
    int32_t* __restrict__ out_sel_b) {
    q4_pdl_wait();
    __shared__ float4 s_q[4][32];                       //  2,048 B
    __shared__ uint32_t s_hist[256];                    //  1,024 B (`1 KiB` flat histogram -> 8x less clear/read!)
    __shared__ int32_t s_def_blks[kQsaDecQ8TopK1567];   //  2,048 B
    __shared__ int32_t s_unc_blks[kQsaDecQ8MaxUncertain1567]; // 16,384 B
    __shared__ uint32_t s_unc_ord[kQsaDecQ8MaxUncertain1567]; // 16,384 B
    __shared__ int32_t s_top512[kQsaDecQ8TopK1567];     //  2,048 B
    __shared__ int s_w_eq[2][8];                        //     64 B
    __shared__ int s_w_gt[2][8];                        //     64 B
    __shared__ uint32_t s_prefix, s_mask;               //      8 B
    __shared__ int s_k_rem, s_done, s_def_cnt, s_unc_cnt, s_top_cnt, s_eq_cnt, s_fb; // 28 B
    // Total static SMEM = 40,100 B (`39.16 KiB <= 64 KiB` carveout!)

    const size_t sl = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const int n_blocks = (step_metas[sl * 2 + 1] + 1) >> 2;
    int32_t* out_sel = out_sel_b + sl * static_cast<size_t>(kQsaDecQ8TopK1567);

    if (n_blocks <= kQsaDecQ8TopK1567) {
        for (int i = tid; i < n_blocks; i += 256) out_sel[i] = i;
        q4_pdl_trigger();
        return;
    }

    if (tid < 128) {
        s_q[tid >> 5][tid & 31] = reinterpret_cast<const float4*>(idx_q_b + sl * 512u)[tid];
    }
    const uint16_t* ibk = (ibk_ptrs != nullptr)
        ? reinterpret_cast<const uint16_t*>(ibk_ptrs[sl])
        : ibk_single;
    uint32_t* meta = meta_b + sl * static_cast<size_t>(kQsaDecQ8MetaStride1567);
    int32_t* surv_blk = surv_blk_b + sl * static_cast<size_t>(kQsaDecQ8MaxSurvivors1567);
    uint32_t* surv_lo = surv_lo_b + sl * static_cast<size_t>(kQsaDecQ8MaxSurvivors1567);
    uint32_t* surv_hi = surv_hi_b + sl * static_cast<size_t>(kQsaDecQ8MaxSurvivors1567);

    const uint32_t surv_cnt_u = meta[1];
    if (tid == 0) {
        const bool ok = (meta[2] == 0u) &&
            (surv_cnt_u >= static_cast<uint32_t>(kQsaDecQ8TopK1567)) &&
            (surv_cnt_u <= static_cast<uint32_t>(kQsaDecQ8MaxSurvivors1567));
        s_fb = ok ? 0 : 1;
        s_def_cnt = 0;
        s_unc_cnt = 0;
        s_top_cnt = 0;
        s_eq_cnt = 0;
    }
    __syncthreads();

    if (s_fb == 0) {
        const int surv_cnt = static_cast<int>(surv_cnt_u);
        // 3-pass 24-bit sound brackets (`0.003%` tight -> minimizes Uncertain rescore!)
        q4_qsa_radix_kth_1567(
            surv_cnt, kQsaDecQ8TopK1567, 3,
            [&](int i) { return surv_lo[i]; },
            s_hist, s_prefix, s_mask, s_k_rem, s_done);
        const uint32_t f_tight = s_prefix;

        q4_qsa_radix_kth_1567(
            surv_cnt, kQsaDecQ8TopK1567, 3,
            [&](int i) { return surv_hi[i]; },
            s_hist, s_prefix, s_mask, s_k_rem, s_done);
        const uint32_t u_tight = s_prefix | (~s_mask);

        for (int base = 0; base < surv_cnt; base += 256) {
            const int i = base + tid;
            const bool valid = (i < surv_cnt);
            const uint32_t hi = valid ? surv_hi[i] : 0u;
            const uint32_t lo = valid ? surv_lo[i] : 0u;
            const bool is_def = valid && (lo > u_tight);
            const bool is_unc = valid && !is_def && (hi >= f_tight);
            const uint32_t m_def = __ballot_sync(0xffffffffu, is_def);
            if (m_def != 0u) {
                int w_base = 0;
                if (lane == 0) w_base = atomicAdd(&s_def_cnt, __popc(m_def));
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (is_def) {
                    const int slot = w_base + __popc(m_def & lane_mask_lt);
                    if (slot < kQsaDecQ8TopK1567) s_def_blks[slot] = surv_blk[i];
                    else atomicOr(&s_fb, 1);
                }
            }
            const uint32_t m_unc = __ballot_sync(0xffffffffu, is_unc);
            if (m_unc != 0u) {
                int w_base = 0;
                if (lane == 0) w_base = atomicAdd(&s_unc_cnt, __popc(m_unc));
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (is_unc) {
                    const int slot = w_base + __popc(m_unc & lane_mask_lt);
                    if (slot < kQsaDecQ8MaxUncertain1567) s_unc_blks[slot] = surv_blk[i];
                    else atomicOr(&s_fb, 1);
                }
            }
        }
        __syncthreads();

        const int n_def = s_def_cnt;
        const int n_unc = s_unc_cnt;
        if (tid == 0) {
            meta[3] = (static_cast<uint32_t>(n_def) << 16) | (static_cast<uint32_t>(n_unc) & 0xFFFFu);
            if (n_def > kQsaDecQ8TopK1567 || n_def + n_unc < kQsaDecQ8TopK1567 || n_unc > kQsaDecQ8MaxUncertain1567) {
                s_fb = 1;
            }
        }
        __syncthreads();

        if (s_fb == 0) {
            // 2x-pipelined Uncertain-Only Exact FP16->FP32 Rescore (doubles PCIe/DRAM MLP while
            // preserving bit-identical FMA order!).
            int u = warp_id;
            if (u < n_unc) {
                uint2 kv_cur = reinterpret_cast<const uint2*>(
                    ibk + static_cast<size_t>(s_unc_blks[u]) * 128u)[lane];
                while (u < n_unc) {
                    const int u_next = u + 8;
                    uint2 kv_nxt = make_uint2(0u, 0u);
                    if (u_next < n_unc) {
                        kv_nxt = reinterpret_cast<const uint2*>(
                            ibk + static_cast<size_t>(s_unc_blks[u_next]) * 128u)[lane];
                    }
                    const float k0 = f16_to_f32(kv_cur.x & 0xFFFFu);
                    const float k1 = f16_to_f32(kv_cur.x >> 16);
                    const float k2 = f16_to_f32(kv_cur.y & 0xFFFFu);
                    const float k3 = f16_to_f32(kv_cur.y >> 16);
                    float tot = 0.0f;
                    #pragma unroll
                    for (int ih = 0; ih < 4; ++ih) {
                        const float4 qv = s_q[ih][lane];
                        const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
                        tot += fmaxf(d, 0.0f);
                    }
                    const float sc = tot * 0.08838834764831845f;
                    if (lane == 0) {
                        if (!isfinite(sc)) atomicOr(&s_fb, 1);
                        s_unc_ord[u] = q4_float_to_ord_u32(sc);
                    }
                    kv_cur = kv_nxt;
                    u = u_next;
                }
            }
            __syncthreads();
        }

        if (s_fb == 0) {
            for (int i = tid; i < n_def; i += 256) s_top512[i] = s_def_blks[i];
            if (tid == 0) s_top_cnt = n_def;
            __syncthreads();

            const int k_need = kQsaDecQ8TopK1567 - n_def;
            if (k_need > 0) {
                q4_qsa_radix_kth_1567(
                    n_unc, k_need, 4,
                    [&](int i) { return s_unc_ord[i]; },
                    s_hist, s_prefix, s_mask, s_k_rem, s_done);
                const uint32_t thr_u = s_prefix;
                const uint32_t final_mask = s_mask;
                const int k_rem_eq = s_k_rem;

                for (int base = 0; base < n_unc; base += 256) {
                    const int i = base + tid;
                    const bool valid = (i < n_unc);
                    const uint32_t u = valid ? (s_unc_ord[i] & final_mask) : 0u;
                    const bool is_gt = valid && (u > thr_u);
                    const bool is_eq = valid && (u == thr_u);
                    const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
                    if (m_gt != 0u) {
                        int w_base = 0;
                        if (lane == 0) w_base = atomicAdd(&s_top_cnt, __popc(m_gt));
                        w_base = __shfl_sync(0xffffffffu, w_base, 0);
                        if (is_gt) {
                            const int slot = w_base + __popc(m_gt & lane_mask_lt);
                            if (slot < kQsaDecQ8TopK1567) s_top512[slot] = s_unc_blks[i];
                            else atomicOr(&s_fb, 1);
                        }
                    }
                    const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
                    if (m_eq != 0u) {
                        int w_base = 0;
                        if (lane == 0) w_base = atomicAdd(&s_eq_cnt, __popc(m_eq));
                        w_base = __shfl_sync(0xffffffffu, w_base, 0);
                        if (is_eq) {
                            const int slot = w_base + __popc(m_eq & lane_mask_lt);
                            surv_lo[slot] = static_cast<uint32_t>(s_unc_blks[i]);
                        }
                    }
                }
                __syncthreads();

                const int n_eq = s_eq_cnt;
                if (s_fb == 0 && k_rem_eq > 0) {
                    if (n_eq <= k_rem_eq) {
                        for (int i = tid; i < n_eq; i += 256) {
                            const int slot = s_top_cnt + i;
                            if (slot < kQsaDecQ8TopK1567) s_top512[slot] = static_cast<int32_t>(surv_lo[i]);
                            else atomicOr(&s_fb, 1);
                        }
                        __syncthreads();
                        if (tid == 0) s_top_cnt += n_eq;
                        __syncthreads();
                    } else {
                        q4_qsa_radix_kth_1567(
                            n_eq, k_rem_eq, 4,
                            [&](int i) { return ~surv_lo[i]; },
                            s_hist, s_prefix, s_mask, s_k_rem, s_done);
                        const uint32_t inv_thr = s_prefix;
                        const uint32_t inv_msk = s_mask;
                        for (int base = 0; base < n_eq; base += 256) {
                            const int i = base + tid;
                            const bool take = (i < n_eq) && (((~surv_lo[i]) & inv_msk) >= inv_thr);
                            const uint32_t m_tk = __ballot_sync(0xffffffffu, take);
                            if (m_tk != 0u) {
                                int w_base = 0;
                                if (lane == 0) w_base = atomicAdd(&s_top_cnt, __popc(m_tk));
                                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                                if (take) {
                                    const int slot = w_base + __popc(m_tk & lane_mask_lt);
                                    if (slot < kQsaDecQ8TopK1567) s_top512[slot] = static_cast<int32_t>(surv_lo[i]);
                                    else atomicOr(&s_fb, 1);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            if (s_fb == 0 && s_top_cnt == kQsaDecQ8TopK1567) {
                // Warp-local bitonic for k <= 64 (j <= 32 stays within 1 warp -> cuts 21 CTA barriers!)
                for (int k = 2; k <= 64; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int idx0 = ((tid / j) * 2 * j) + (tid % j);
                        const int idx1 = idx0 + j;
                        const int32_t a = s_top512[idx0];
                        const int32_t b = s_top512[idx1];
                        const bool asc = ((idx0 & k) == 0);
                        if ((a > b) == asc) {
                            s_top512[idx0] = b;
                            s_top512[idx1] = a;
                        }
                        __syncwarp();
                    }
                }
                __syncthreads();
                for (int k = 128; k <= kQsaDecQ8TopK1567; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int idx0 = ((tid / j) * 2 * j) + (tid % j);
                        const int idx1 = idx0 + j;
                        const int32_t a = s_top512[idx0];
                        const int32_t b = s_top512[idx1];
                        const bool asc = ((idx0 & k) == 0);
                        if ((a > b) == asc) {
                            s_top512[idx0] = b;
                            s_top512[idx1] = a;
                        }
                        if (j >= 64) __syncthreads();
                        else __syncwarp();
                    }
                    __syncthreads();
                }
                out_sel[tid] = s_top512[tid];
                out_sel[tid + 256] = s_top512[tid + 256];
                q4_pdl_trigger();
                return;
            }
        }
    }

    // Built-in Fail-Closed Exact FP16 Fallback (NaN/Inf, overflow, degen ties, <64K)
    if (tid == 0) meta[2] = 1u;
    float* fb_scores = fallback_scores_b + sl * static_cast<size_t>(mask_stride);
    for (int blk = warp_id; blk < n_blocks; blk += 8) {
        const float sc = q4_qsa_exact_score_warp_1567(s_q, ibk, blk);
        if (lane == 0) fb_scores[blk] = sc;
    }
    __syncthreads();

    q4_qsa_radix_kth_1567(
        n_blocks, kQsaDecQ8TopK1567, 4,
        [&](int i) { return q4_float_to_ord_u32(fb_scores[i]); },
        s_hist, s_prefix, s_mask, s_k_rem, s_done);

    const uint32_t thr_u = s_prefix;
    const uint32_t final_mask = s_mask;
    const int k_rem = s_k_rem;
    int out_cursor = 0;
    int eq_consumed = 0;
    for (int base = 0, step = 0; base < n_blocks; base += 256, ++step) {
        const int ping = step & 1;
        const int i = base + tid;
        const uint32_t u = (i < n_blocks) ? (q4_float_to_ord_u32(fb_scores[i]) & final_mask) : 0u;
        const bool is_gt = (i < n_blocks) && (u > thr_u);
        const bool is_eq = (i < n_blocks) && (u == thr_u);
        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t gt_ballot = __ballot_sync(0xffffffffu, is_gt);
        const int eq_w_prefix = __popc(eq_ballot & lane_mask_lt);
        const int gt_w_prefix = __popc(gt_ballot & lane_mask_lt);
        if (lane == 0) {
            s_w_eq[ping][warp_id] = __popc(eq_ballot);
            s_w_gt[ping][warp_id] = __popc(gt_ballot);
        }
        __syncthreads();
        int eq_before_warp = eq_consumed;
        int taken_before_warp = 0;
        int total_eq_chunk = 0, total_gt_chunk = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int weq = s_w_eq[ping][w];
            const int wgt = s_w_gt[ping][w];
            if (w < warp_id) {
                const int rem_for_w = k_rem - eq_before_warp;
                const int eq_take_w = (rem_for_w > 0) ? ((rem_for_w < weq) ? rem_for_w : weq) : 0;
                taken_before_warp += wgt + eq_take_w;
                eq_before_warp += weq;
            }
            total_eq_chunk += weq;
            total_gt_chunk += wgt;
        }
        const int rem_chunk = k_rem - eq_consumed;
        const int eq_taken_chunk = (rem_chunk > 0)
            ? ((rem_chunk < total_eq_chunk) ? rem_chunk : total_eq_chunk)
            : 0;
        const bool take_eq = is_eq && ((eq_before_warp + eq_w_prefix) < k_rem);
        if (is_gt || take_eq) {
            const int rem_this_w = k_rem - eq_before_warp;
            const int eq_before_lane = is_gt
                ? ((rem_this_w > 0) ? ((rem_this_w < eq_w_prefix) ? rem_this_w : eq_w_prefix) : 0)
                : eq_w_prefix;
            out_sel[out_cursor + taken_before_warp + gt_w_prefix + eq_before_lane] = i;
        }
        out_cursor += total_gt_chunk + eq_taken_chunk;
        eq_consumed += total_eq_chunk;
    }
    q4_pdl_trigger();
}

// ============================================================================
