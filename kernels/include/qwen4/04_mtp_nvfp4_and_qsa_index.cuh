// ============================================================================
// Phase 4 (v2.5.2): Qwen4-35B-A3B Built-in MTP Drafter Fusion Kernels
// ============================================================================

// M4. Zero-centered RMSNorm for MTP (`dim = 2048` or `8192`).
// Grid: `(1, 1)`, Block: `256`.
extern "C" __global__ void q4_mtp_rmsnorm(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ gamma_bf16,
    float* __restrict__ y_out,
    int dim,
    int zero_centered) {
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = x_in[i];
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
        y_out[i] = x_in[i] * ir * g;
    }
}

// M5. Fuse MTP `fc_hidden(h_s) + fc_embedding(e)` into 4-stream HC state `[4, 2048]`.
// Grid: `(8, 4)`, Block: `256`.
extern "C" __global__ void q4_mtp_fuse_hc(
    const float* __restrict__ h_proj,      // [4, 2048]
    const float* __restrict__ e_proj,      // [2048]
    float* __restrict__ hc_out) {          // [4, 2048]
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int s = blockIdx.y;
    if (d >= kQ4D) return;
    hc_out[s * kQ4D + d] = h_proj[s * kQ4D + d] + e_proj[d];
}

// M6. Lookup 1 token BF16 embedding -> F32 `[2048]` (for MTP input).
// Grid: `(8, 1)`, Block: `256`.
extern "C" __global__ void q4_mtp_embed_f32(
    const uint16_t* __restrict__ embed_bf16,
    int tok_id,
    float* __restrict__ out_f32) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= kQ4D) return;
    out_f32[d] = bf16_to_f32(embed_bf16[static_cast<size_t>(tok_id) * kQ4D + d]);
}

// ============================================================================
// Phase 5 (v2.5.3 / v2.5.4): Native ModelOpt NVFP4 (PRMT Register Decode + BM=64 TC)
// ============================================================================

// N1. Decode Top-8 NVFP4 MoE Up + Gate + SwiGLU (`0 B` SMEM, `0` barriers, `128 KiB` L1, `0-ULP` Exact `#506`).
// Grid: `(64, 8)`, Block: `256` (`8` warps = `8` rows/CTA, `512` CTAs saturating all `110` SMs).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_nvfp4_up_swiglu(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2] (gate_sc2, up_sc2)
    const float* __restrict__ x_f32,         // [2048]
    const int* __restrict__ top8_ids,        // [8]
    float* __restrict__ mid_out) {           // [8, 512]
    const int slot = blockIdx.y;
    const int exp = top8_ids[slot];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= kQ4MoeFf) return;

    const size_t w_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
    const size_t s_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
    const uint2* wg2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r) * (kQ4D / 2));
    const uint2* wu2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 2));
    const uint8_t* sg_row = gate_up_sc + s_base + static_cast<size_t>(r) * (kQ4D / 16);
    const uint8_t* su_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 16);
    const float g_sc2 = gate_up_sc2[exp * 2 + 0];
    const float u_sc2 = gate_up_sc2[exp * 2 + 1];
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int blk = lane + it * 32;
        const uint2 gv = q4_ld_stream_u2(wg2 + blk);
        const uint2 uv = q4_ld_stream_u2(wu2 + blk);
        const float sg = fp8_e4m3_to_f32(q4_ld_u8(sg_row, static_cast<size_t>(blk)));
        const float su = fp8_e4m3_to_f32(q4_ld_u8(su_row, static_cast<size_t>(blk)));
        const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
        float bg = 0.0f, bu = 0.0f;
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  0) & 0xFu), x0.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  0) & 0xFu), x0.x, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  4) & 0xFu), x0.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  4) & 0xFu), x0.y, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  8) & 0xFu), x0.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  8) & 0xFu), x0.z, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 12) & 0xFu), x0.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 12) & 0xFu), x0.w, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 16) & 0xFu), x1.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 16) & 0xFu), x1.x, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 20) & 0xFu), x1.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 20) & 0xFu), x1.y, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 24) & 0xFu), x1.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 24) & 0xFu), x1.z, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 28) & 0xFu), x1.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 28) & 0xFu), x1.w, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  0) & 0xFu), x2.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  0) & 0xFu), x2.x, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  4) & 0xFu), x2.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  4) & 0xFu), x2.y, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  8) & 0xFu), x2.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  8) & 0xFu), x2.z, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 12) & 0xFu), x2.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 12) & 0xFu), x2.w, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 16) & 0xFu), x3.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 16) & 0xFu), x3.x, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 20) & 0xFu), x3.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 20) & 0xFu), x3.y, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 24) & 0xFu), x3.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 24) & 0xFu), x3.z, bu);
        bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 28) & 0xFu), x3.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 28) & 0xFu), x3.w, bu);
        ag = fmaf(bg, sg, ag);
        au = fmaf(bu, su, au);
    }
    ag = warp_sum(ag) * g_sc2;
    au = warp_sum(au) * u_sc2;
    if (lane == 0) mid_out[slot * kQ4MoeFf + r] = silu_f32(ag) * au;
}

// N2. Decode Top-8 NVFP4 MoE Down + Weighted Reduce + Shared Expert (`0 B` SMEM, `0` barriers, `128 KiB` L1, `0-ULP` Exact `#506`).
// Grid: `(256, 1)`, Block: `256` (`8` warps = `8` rows/CTA, `256` CTAs = `1` full wave at `4 CTAs/SM`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_nvfp4_down_reduce(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const float* __restrict__ mid_in,        // [8, 512]
    const int* __restrict__ top8_ids,        // [8]
    const float* __restrict__ top8_w,        // [8]
    const float* __restrict__ sh_out,        // [2048]
    const float* __restrict__ sh_gate,       // [1]
    float* __restrict__ branch_out) {        // [2048]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= kQ4D) return;

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[k];
        const float w_k = top8_w[k] * down_sc2[exp];
        const uint2* wd2 = reinterpret_cast<const uint2*>(
            down_u8 + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 2));
        const uint8_t* sd_row = down_sc + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 16);
        const float4* m4 = reinterpret_cast<const float4*>(mid_in + k * kQ4MoeFf);
        const uint2 dv = q4_ld_stream_u2(wd2 + lane);
        const float sd = fp8_e4m3_to_f32(q4_ld_u8(sd_row, static_cast<size_t>(lane)));
        const float4 m0 = m4[lane * 4 + 0], m1 = m4[lane * 4 + 1], m2 = m4[lane * 4 + 2], m3 = m4[lane * 4 + 3];
        float bd = 0.0f;
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >>  0) & 0xFu), m0.x, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >>  4) & 0xFu), m0.y, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >>  8) & 0xFu), m0.z, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 12) & 0xFu), m0.w, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 16) & 0xFu), m1.x, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 20) & 0xFu), m1.y, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 24) & 0xFu), m1.z, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 28) & 0xFu), m1.w, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >>  0) & 0xFu), m2.x, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >>  4) & 0xFu), m2.y, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >>  8) & 0xFu), m2.z, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 12) & 0xFu), m2.w, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 16) & 0xFu), m3.x, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 20) & 0xFu), m3.y, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 24) & 0xFu), m3.z, bd);
        bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 28) & 0xFu), m3.w, bd);
        const float dot = warp_sum(bd * sd);
        if (lane == 0) total = fmaf(w_k, dot, total);
    }
    if (lane == 0) {
        branch_out[r] = fmaf(sigmoid_f32(sh_gate[0]), sh_out[r], total);
    }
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
    const int* __restrict__ exp_offsets,     // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    uint16_t* __restrict__ mid_bf16) {       // [B, 8, 512] BF16
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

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

    for (int ti = ti_beg; ti < ti_end;) {
        const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk0 >> 16);
        const int mt0 = static_cast<int>(pk0 & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt0 * 64;
        const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;
        int cnt1 = 0;
        int p1 = 0;
        if (ti + 1 < ti_end) {
            const uint32_t pk1 = static_cast<uint32_t>(exp_offsets[258 + ti + 1]);
            if (static_cast<int>(pk1 >> 16) == exp) {
                const int mt1 = static_cast<int>(pk1 & 0xFFFFu);
                p1 = beg + mt1 * 64;
                cnt1 = (end - p1 < 64) ? (end - p1) : 64;
            }
        }
        ti += (cnt1 > 0) ? 2 : 1;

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

        auto unpack_blk16_swz = [&](size_t w_row, int blk, uint32_t (*dstB)[32]) {
            const uint2 wv = q4_ld_stream_u2(
                reinterpret_cast<const uint2*>(exp_w + w_row * (kQ4D / 2) + blk * 8));
            const float sc = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row * (kQ4D / 16) + static_cast<size_t>(blk)));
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
            const int blk = (k0 >> 4) + wblk;
            unpack_blk16_swz(w_row_g, blk, sBg);
            unpack_blk16_swz(w_row_u, blk, sBu);
            __syncthreads();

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
            __syncthreads();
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
        __syncthreads();
    }
}

// N4. Dual-Tile `BM=128` + `ldmatrix.x4` XOR-Swizzled Tensor Core Grouped NVFP4 MoE Down -> deterministic `[B, 8, 2048]` (`#506`).
// - Fuses `BM=128` (`ti` + `ti+1` when `next_exp == exp`, cutting `down` weight reads & PRMT unpacks in HALF!),
// - `BK=32` XOR-swizzled `sA[128][16] + sB[64][16]` = `13.50 KiB` SMEM -> `3 CTAs/SM` (`24 warps/SM`, `64 KiB` L1 intact!).
// Grid: `(32, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const uint16_t* __restrict__ mid_bf16,   // [B * 8, 512] BF16
    const float* __restrict__ top8_w,        // [B, 8]
    const int* __restrict__ exp_offsets,     // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ branch_out) {        // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[128][16];         // 8,192 B (XOR-swizzled)
    __shared__ uint32_t sB[64][16];          // 4,096 B (XOR-swizzled)
    __shared__ int s_tok[128], s_slot[128];  // 1,024 B
    __shared__ float s_w[128];               //   512 B (Total = 13,824 B = 13.50 KiB -> 3 CTAs/SM!)

    const int wr = (tid >> 1) & 63;          // 0..63 (used by tid < 128)
    const int wblk = tid & 1;                // 0..1
    const size_t w_row = static_cast<size_t>(bn + wr);

    for (int ti = ti_beg; ti < ti_end;) {
        const uint32_t pk0 = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk0 >> 16);
        const int mt0 = static_cast<int>(pk0 & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt0 * 64;
        const int cnt0 = (end - p0 < 64) ? (end - p0) : 64;
        int cnt1 = 0;
        int p1 = 0;
        if (ti + 1 < ti_end) {
            const uint32_t pk1 = static_cast<uint32_t>(exp_offsets[258 + ti + 1]);
            if (static_cast<int>(pk1 >> 16) == exp) {
                const int mt1 = static_cast<int>(pk1 & 0xFFFFu);
                p1 = beg + mt1 * 64;
                cnt1 = (end - p1 < 64) ? (end - p1) : 64;
            }
        }
        ti += (cnt1 > 0) ? 2 : 1;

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
        const int swz_a0 = (c4_a ^ ((r_a0 >> 1) & 3)) * 4;
        const int swz_w0 = ((wblk * 2 + 0) ^ ((wr >> 1) & 3)) * 4;
        const int swz_w1 = ((wblk * 2 + 1) ^ ((wr >> 1) & 3)) * 4;

        for (int k0 = 0; k0 < kQ4MoeFf; k0 += 32) {
            {
                uint4 av0 = make_uint4(0u, 0u, 0u, 0u);
                if (tok0 >= 0) {
                    const size_t pair0 = static_cast<size_t>(tok0) * kQ4TopK + slt0;
                    av0 = reinterpret_cast<const uint4*>(mid_bf16 + pair0 * kQ4MoeFf + k0 + c4_a * 8)[0];
                }
                *reinterpret_cast<uint4*>(&sA[r_a0][swz_a0]) = av0;
                if (cnt1 > 0) {
                    uint4 av1 = make_uint4(0u, 0u, 0u, 0u);
                    if (tok1 >= 0) {
                        const size_t pair1 = static_cast<size_t>(tok1) * kQ4TopK + slt1;
                        av1 = reinterpret_cast<const uint4*>(mid_bf16 + pair1 * kQ4MoeFf + k0 + c4_a * 8)[0];
                    }
                    *reinterpret_cast<uint4*>(&sA[64 + r_a0][swz_a0]) = av1;
                }
            }
            if (tid < 128) {
                const int blk = (k0 >> 4) + wblk;
                const uint2 wv = q4_ld_stream_u2(
                    reinterpret_cast<const uint2*>(exp_w + w_row * (kQ4MoeFf / 2) + blk * 8));
                const float sc = fp8_e4m3_to_f32(q4_ld_u8(exp_s, w_row * (kQ4MoeFf / 16) + static_cast<size_t>(blk)));
                *reinterpret_cast<uint4*>(&sB[wr][swz_w0]) = make_uint4(
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >>  4) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 12) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 20) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 28) & 0xFu) * sc));
                *reinterpret_cast<uint4*>(&sB[wr][swz_w1]) = make_uint4(
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >>  4) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 12) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 20) & 0xFu) * sc),
                    q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 28) & 0xFu) * sc));
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int c4_base = kk * 2;
                const int ar = wm + (lane & 15);
                const int ac4 = c4_base + (lane >> 4);
                const int aswz = (ac4 ^ ((ar >> 1) & 3)) * 4;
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
                    const int bc4 = c4_base + ((lane >> 3) & 1);
                    const int bswz = (bc4 ^ ((br >> 1) & 3)) * 4;
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    q4_ldmatrix_x4_b16(b0_0, b0_1, b1_0, b1_1, &sB[br][bswz]);

                    q4_mma_m16n8k16_bf16(acc[0][in][0], acc[0][in][1], acc[0][in][2], acc[0][in][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                    q4_mma_m16n8k16_bf16(acc[0][in + 1][0], acc[0][in + 1][1], acc[0][in + 1][2], acc[0][in + 1][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                    if (cnt1 > 0) {
                        q4_mma_m16n8k16_bf16(acc[1][in][0], acc[1][in][1], acc[1][in][2], acc[1][in][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                        q4_mma_m16n8k16_bf16(acc[1][in + 1][0], acc[1][in + 1][1], acc[1][in + 1][2], acc[1][in + 1][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                    }
                }
            }
            __syncthreads();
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
        __syncthreads();
    }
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
// Grid: `(5, 1)` (`0..3` = 4 `idx_q` heads, `4` = `idx_raw_k` ring + 4-token pooled `idx_block_k`), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_qsa_idx_prep_decode(
    const float* __restrict__ idx_proj_640,   // [640] = [4 x 128 Q, 128 raw_K]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const int* __restrict__ step_meta,        // step_meta[1] = pos
    int zero_centered,
    float* __restrict__ idx_q_out,            // [4, 128] F32
    float* __restrict__ idx_raw_k_ring,       // [4, 128] F32 ring buffer (`2 KiB`)
    uint16_t* __restrict__ idx_block_k_fp16) {// [max_ctx / 4, 128] FP16
    const int pos = step_meta[1];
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
            ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[pair], &s, &c);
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
                ptx_sincos_reduced(static_cast<float>(g_start) * inv_freq32[pair], &s, &c);
                const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
                out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_block_k_fp16[static_cast<size_t>(b_idx) * 128u + d] = f32_to_f16(out);
        }
    }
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

    if (blk < 4) {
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
            ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[pair], &s, &c);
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
            ptx_sincos_reduced(static_cast<float>(g_start) * inv_freq32[pair], &s, &c);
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
    const float* __restrict__ idx_q_4x128,        // [4, 128] F32
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    const int* __restrict__ step_meta,            // seq_len = step_meta[1] + 1
    float* __restrict__ block_scores) {           // [max_blocks]
    const int n_blocks = (step_meta[1] + 1) >> 2;
    if (n_blocks <= 512) return;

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
}

// Q3b. Batched Verify CUDA-Graph-Safe QSA Indexer Prep + Ring Commit + Block Scorer (`B <= 16`, `0-ULP` == `Q1`+`Q3` loop!).
extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_qsa_idx_prep(
    const float* __restrict__ idx_proj_b,     // [B, 640]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const float* __restrict__ idx_raw_k_ring, // [4, 128] read-only prior history
    const int* __restrict__ step_metas,       // [B, 2] -> step_metas[t * 2 + 1] = base_pos + t
    int zero_centered,
    float* __restrict__ idx_q_out_b,          // [B, 4, 128] F32
    uint16_t* __restrict__ idx_block_k_fp16) {// [max_ctx / 4, 128] FP16
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = step_metas[t * 2 + 1];
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];

    if (blk < 4) {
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
            ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_out_b[(static_cast<size_t>(t) * 4u + blk) * 128u + d] = out;
    } else if ((pos & 3) == 3) {
        auto get_rk = [&](int lag) -> float {
            return (t >= lag)
                ? idx_proj_b[static_cast<size_t>(t - lag) * 640u + 512 + d]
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
            ptx_sincos_reduced(static_cast<float>(g_start) * inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_block_k_fp16[static_cast<size_t>(pos >> 2) * 128u + d] = f32_to_f16(out);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) q4_vf_qsa_idx_ring_commit(
    const float* __restrict__ idx_proj_b,     // [B, 640]
    float* __restrict__ idx_raw_k_ring,       // [4, 128]
    const int* __restrict__ step_metas,       // step_metas[1] = base_pos
    int B) {
    const int start_pos = step_metas[1];
    const int d = threadIdx.x;
    const int t0 = (B > 4) ? (B - 4) : 0;
    for (int t = t0; t < B; ++t) {
        idx_raw_k_ring[((start_pos + t) & 3) * 128 + d] =
            idx_proj_b[static_cast<size_t>(t) * 640u + 512 + d];
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_qsa_score_blocks(
    const float* __restrict__ idx_q_b,            // [B, 4, 128] F32
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    const int* __restrict__ step_metas,           // [B, 2]
    int mask_stride,
    float* __restrict__ block_scores_b) {         // [B, mask_stride]
    const int t = blockIdx.y;
    const int n_blocks = (step_metas[t * 2 + 1] + 1) >> 2;
    if (n_blocks <= 512) return;

    __shared__ float4 s_q[4][32];
    if (threadIdx.x < 128) {
        s_q[threadIdx.x >> 5][threadIdx.x & 31] =
            reinterpret_cast<const float4*>(idx_q_b + static_cast<size_t>(t) * 512u)[threadIdx.x];
    }
    __syncthreads();

    float* out_scores = block_scores_b + static_cast<size_t>(t) * static_cast<size_t>(mask_stride);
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
            out_scores[blk] = tot * 0.08838834764831845f;
        }
    }
}

__device__ __forceinline__ void q4_radix_pick_bin_warp0(
    const uint32_t* hist,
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
        c[j] = static_cast<int>(hist[b_hi - j]);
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

// Q4. Batched FP16 Tensor Core `m16n8k16` QSA Block Scorer (`Grid (ceil(max_blocks / 32), ceil(B / 4))`, Block `128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_score_blocks_tc(
    const uint16_t* __restrict__ idx_q_fp16,      // [B, 4, 128] FP16
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    int start_pos,
    int B,
    int mask_stride,
    float* __restrict__ block_scores_batch) {     // [B, mask_stride]
    const int q_base = blockIdx.y * 4;
    const int blk_base = blockIdx.x * 32;
    const int max_q_pos = start_pos + ((q_base + 3 < B) ? (q_base + 3) : (B - 1));
    const int max_n_blocks = (max_q_pos + 1) >> 2;
    if (max_n_blocks <= 512 || blk_base >= max_n_blocks) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ uint32_t sA[16][68];               // 4,352 B
    __shared__ uint32_t sB[32][68];               // 8,704 B (`12.75 KiB` total SMEM!)

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int idx = tid + s * 128;            // 0..1023
        const int r = idx >> 6;                   // 0..15
        const int kp = idx & 63;                  // 0..63 (`f16x2`)
        const int q_local = r & 3;
        const int ih = ((r >> 3) << 1) | ((r >> 2) & 1);
        const int qt = q_base + q_local;
        sA[r][kp] = (qt < B)
            ? reinterpret_cast<const uint32_t*>(idx_q_fp16 + (static_cast<size_t>(qt) * 4u + ih) * 128u)[kp]
            : 0u;
    }
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int idx = tid + s * 128;            // 0..2047
        const int c = idx >> 6;                   // 0..31
        const int kp = idx & 63;                  // 0..63
        const int blk = blk_base + c;
        sB[c][kp] = (blk < max_n_blocks)
            ? reinterpret_cast<const uint32_t*>(idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[kp]
            : 0u;
    }
    __syncthreads();

    const int ar = lane >> 2;
    const int br = warp * 8 + (lane >> 2);
    const int kp_off = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 8 + kp_off;
        q4_mma_m16n8k16_f16(
            acc[0], acc[1], acc[2], acc[3],
            sA[ar][k0], sA[ar + 8][k0], sA[ar][k0 + 4], sA[ar + 8][k0 + 4],
            sB[br][k0], sB[br][k0 + 4]);
    }
    float s0 = fmaxf(acc[0], 0.0f) + fmaxf(acc[2], 0.0f);
    float s1 = fmaxf(acc[1], 0.0f) + fmaxf(acc[3], 0.0f);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
    if (lane < 16) {
        const int qt = q_base + (lane >> 2);
        if (qt < B) {
            const int nb_q = (start_pos + qt + 1) >> 2;
            if (nb_q > 512) {
                const int b0 = blk_base + warp * 8 + (lane & 3) * 2;
                float* dst = block_scores_batch + static_cast<size_t>(qt) * static_cast<size_t>(mask_stride);
                if (b0 < nb_q) dst[b0] = s0 * 0.08838834764831845f;
                if (b0 + 1 < nb_q) dst[b0 + 1] = s1 * 0.08838834764831845f;
            }
        }
    }
}

// Q5. SM120-Verified Deterministic Radix Top-512 Compact Selector (`33,872 B = 33.08 KiB <= 100 KiB` SMEM!).
// Works identically for Decode (`Grid (1, 1)`, `step_meta != nullptr`) and Batched Prefill (`Grid (1, B)`, `step_meta == nullptr`).
// Produces strictly ascending `sel_blocks[0 .. min(n_blocks, 512) - 1]` with `0-ULP` smallest-index tie-breaking!
constexpr int kQ4RadixSmemCap = 8192; // 32,768 B (`32K` tokens cached in SMEM; streaming fallback up to `1M`!)
extern "C" __global__ void __launch_bounds__(256, 1) q4_qsa_select_top512_radix(
    const float* __restrict__ scores_batch,       // [B_or_1, mask_stride]
    const int* __restrict__ step_meta,            // if non-null: pos = step_meta[1]; else pos = start_pos + blockIdx.y
    int start_pos,
    int mask_stride,
    int32_t* __restrict__ sel_blocks_batch) {     // [B_or_1, 512]
    __shared__ uint32_t smem_u[kQ4RadixSmemCap];  // 32,768 B
    __shared__ uint32_t hist[256];                //  1,024 B
    __shared__ int s_w_eq[8];                     //     32 B
    __shared__ int s_w_gt[8];                     //     32 B
    __shared__ uint32_t s_prefix, s_mask;         //      8 B
    __shared__ int s_k_rem, s_done;               //      8 B -> Total = 33,872 B <= 102,400 B (`kSm120MaxSmemPerSmBytes`)!

    const int b_tok = blockIdx.y;
    const int pos = (step_meta != nullptr) ? step_meta[b_tok * 2 + 1] : (start_pos + b_tok);
    const int n_blocks = (pos + 1) >> 2;
    const float* scores = scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
    int32_t* out_sel = sel_blocks_batch + static_cast<size_t>(b_tok) * 512u;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (n_blocks <= 512) {
        for (int i = tid; i < n_blocks; i += 256) {
            out_sel[i] = i;
        }
        return;
    }

    const bool cache_smem = (n_blocks <= kQ4RadixSmemCap);
    hist[tid] = 0u;
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = 512;
        s_done = 0;
    }
    __syncthreads();

    if (cache_smem) {
        for (int base = 0; base < n_blocks; base += 256) {
            const int i = base + tid;
            const bool valid = (i < n_blocks);
            const uint32_t u = valid ? q4_float_to_ord_u32(scores[i]) : 0u;
            if (valid) smem_u[i] = u;
            const uint32_t active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t bin = u >> 24;
                const uint32_t peers = __match_any_sync(active, bin);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            q4_radix_pick_bin_warp0(hist, 512, 24, 0u, 0u, s_prefix, s_mask, s_k_rem, s_done);
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            if (s_done) break;
            const int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const uint32_t u = (i < n_blocks) ? smem_u[i] : 0u;
                const bool match = (i < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                if (match) {
                    const uint32_t bin = (u >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(hist, s_k_rem, shift, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            if (s_done) break;
            const int shift = 24 - pass * 8;
            if (pass > 0) { hist[tid] = 0u; __syncthreads(); }
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const uint32_t u = (i < n_blocks) ? q4_float_to_ord_u32(scores[i]) : 0u;
                const bool match = (i < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (match) {
                    const uint32_t bin = (u >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
                q4_radix_pick_bin_warp0(hist, s_k_rem, shift, pref, msk, s_prefix, s_mask, s_k_rem, s_done);
            }
            __syncthreads();
        }
    }

    const uint32_t thr_u = s_prefix;
    const uint32_t final_mask = s_mask;
    const int k_rem = s_k_rem;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    int out_cursor = 0;
    int eq_consumed = 0;
    for (int base = 0; base < n_blocks; base += 256) {
        const int i = base + tid;
        const uint32_t raw_u = (i < n_blocks)
            ? (cache_smem ? smem_u[i] : q4_float_to_ord_u32(scores[i]))
            : 0u;
        const uint32_t u = raw_u & final_mask;
        const bool is_gt = (i < n_blocks) && (u > thr_u);
        const bool is_eq = (i < n_blocks) && (u == thr_u);
        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t gt_ballot = __ballot_sync(0xffffffffu, is_gt);
        const int eq_w_prefix = __popc(eq_ballot & lane_mask_lt);
        const int gt_w_prefix = __popc(gt_ballot & lane_mask_lt);
        if (lane == 0) {
            s_w_eq[warp_id] = __popc(eq_ballot);
            s_w_gt[warp_id] = __popc(gt_ballot);
        }
        __syncthreads();

        int eq_before_warp = eq_consumed;
        int taken_before_warp = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) {
                const int weq = s_w_eq[w];
                const int wgt = s_w_gt[w];
                const int rem_for_w = k_rem - eq_before_warp;
                const int eq_take_w = (rem_for_w > 0) ? ((rem_for_w < weq) ? rem_for_w : weq) : 0;
                taken_before_warp += wgt + eq_take_w;
                eq_before_warp += weq;
            }
        }
        int total_eq_chunk = 0, total_gt_chunk = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_eq_chunk += s_w_eq[w];
            total_gt_chunk += s_w_gt[w];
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
        __syncthreads();
    }
}

// ============================================================================
