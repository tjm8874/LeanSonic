extern "C" __global__ void ink2_flash_attn_split_combine_q8_b(
    const uint32_t* __restrict__ part_o_f16x2, // [n_splits, B, 24, 64]
    const float2* __restrict__ part_ml,        // [n_splits, B, 24]
    const float* __restrict__ qrgs_base,       // [B, qrgs_stride]
    int32_t qrgs_stride,
    int32_t B,
    int32_t n_splits,
    uint32_t* __restrict__ out_q8_u32,         // [B, 768]
    float* __restrict__ out_sc64) {            // [B, 48]
    pdl_wait();
    const int h = blockIdx.x; // 0..23
    const int b = blockIdx.y; // 0..B-1
    if (h >= 24 || b >= B) return;

    const int half64 = threadIdx.x >> 5; // 0..1
    const int lane = threadIdx.x & 31;   // 0..31 (`f16x2` -> `64` dims!)
    const size_t stride_split_qh = static_cast<size_t>(B) * 24u;
    const size_t base_qh = static_cast<size_t>(b) * 24u + h;

    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[static_cast<size_t>(s) * stride_split_qh + base_qh];
        if (ml.y > 0.0f && ml.x > m_max) {
            m_max = ml.x;
        }
    }

    float l_sum = 0.0f;
    float2 o_sum = make_float2(0.0f, 0.0f);
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[static_cast<size_t>(s) * stride_split_qh + base_qh];
        if (ml.y > 0.0f) {
            const float alpha = ptx_exp(ml.x - m_max);
            const float w = ml.y * alpha;
            l_sum += w;
            const uint32_t op = part_o_f16x2[(static_cast<size_t>(s) * stride_split_qh + base_qh) * 64u + half64 * 32 + lane];
            o_sum.x = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(op & 0xFFFFu)), w, o_sum.x);
            o_sum.y = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(op >> 16)), w, o_sum.y);
        }
    }

    const float inv_l = ptx_rcp(fmaxf(l_sum, 1e-20f));
    const float2 g2 = reinterpret_cast<const float2*>(
        qrgs_base + static_cast<size_t>(b) * qrgs_stride + 3456 + h * kHd + half64 * 64)[lane];
    const float v0 = (o_sum.x * inv_l) * ptx_sigmoid(g2.x);
    const float v1 = (o_sum.y * inv_l) * ptx_sigmoid(g2.y);

    float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float inv_q = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
    int q0 = __float2int_rn(v0 * inv_q);
    int q1 = __float2int_rn(v1 * inv_q);
    if (q0 < -127) q0 = -127;
    if (q0 > 127) q0 = 127;
    if (q1 < -127) q1 = -127;
    if (q1 > 127) q1 = 127;

    const uint32_t pair16 =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
    const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
    const int blk64_idx = h * 2 + half64;
    if ((lane & 1) == 0) {
        out_q8_u32[static_cast<size_t>(b) * 768u + blk64_idx * 16 + (lane >> 1)] = pack32;
    }
    if (lane == 0) {
        out_sc64[static_cast<size_t>(b) * 48u + blk64_idx] = amax * (1.0f / 127.0f);
    }
}

// 18.6 BF16 Tensor Core Router & Loop-Controller Down-Projection (`mma.m16n8k16.f32.bf16.bf16.f32`)
// Eliminates `35.5 ms` of SIMT BF16 GEMMs (`ctrl_down_r8_b` + `bf16_gemm_router_b`) at 2K!
extern "C" __global__ void ink2_f32_to_bf16_b(
    const float4* __restrict__ src_f4,   // [n_vec8 * 2]
    uint4* __restrict__ dst_bf16_u128,   // [n_vec8]
    int32_t n_vec8) {
    pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    const float4 a = src_f4[2 * idx];
    const float4 b = src_f4[2 * idx + 1];
    dst_bf16_u128[idx] = make_uint4(
        pack_bf16x2_rn(a.x, a.y),
        pack_bf16x2_rn(a.z, a.w),
        pack_bf16x2_rn(b.x, b.y),
        pack_bf16x2_rn(b.z, b.w));
}

// Grid: `(n_ctrls * B, 1)`, Block: `256` — 1-Pass SMEM+Register `(cur, msg)` BF16 normalizer (`0-ULP` exact, `-50%` DRAM reads)!
extern "C" __global__ void ink2_ctrl_norm_bf16_b(
    const float4* __restrict__ cur4_base,    // [n_ctrls * B, 576]
    const float4* __restrict__ msg4_base,    // [n_ctrls * B, 576]
    uint4* __restrict__ out_bf16_u128) {     // [n_ctrls * B, 576]
    pdl_wait();
    __shared__ float4 sm_vec4[576];          // 9,216 B (`6` CTAs/SM = `48` warps/SM preserved!)
    __shared__ float sm_red_a[8];
    __shared__ float sm_red_b[8];
    __shared__ float inv_ab[2];

    const int cb = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float4* cur4 = cur4_base + static_cast<size_t>(cb) * 576u;
    const float4* msg4 = msg4_base + static_cast<size_t>(cb) * 576u;

    float4 vb_reg[3];
    float sq_a = 0.0f;
    float sq_b = 0.0f;
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int i = p * 256 + tid;
        if (i < 576) {
            const float4 va = cur4[i];
            const float4 vb = msg4[i];
            sm_vec4[i] = va;
            vb_reg[p] = vb;
            sq_a += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w;
            sq_b += vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
        }
    }
    sq_a = warp_sum(sq_a);
    sq_b = warp_sum(sq_b);
    if (lane == 0) {
        sm_red_a[warp_id] = sq_a;
        sm_red_b[warp_id] = sq_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sa = (lane < 8) ? sm_red_a[lane] : 0.0f;
        float sb = (lane < 8) ? sm_red_b[lane] : 0.0f;
        sa = warp_sum(sa);
        sb = warp_sum(sb);
        if (lane == 0) {
            inv_ab[0] = ptx_rsqrt(sa * (1.0f / static_cast<float>(kD)) + 1e-6f);
            inv_ab[1] = ptx_rsqrt(sb * (1.0f / static_cast<float>(kD)) + 1e-6f);
        }
    }
    __syncthreads();

    const float sc_a = inv_ab[0];
    const float sc_b = inv_ab[1];
    uint4* dst = out_bf16_u128 + static_cast<size_t>(cb) * 576u;

    for (int c8 = tid; c8 < 288; c8 += 256) {
        const float4 a0 = sm_vec4[2 * c8];
        const float4 a1 = sm_vec4[2 * c8 + 1];
        dst[c8] = make_uint4(
            pack_bf16x2_rn(a0.x * sc_a, a0.y * sc_a),
            pack_bf16x2_rn(a0.z * sc_a, a0.w * sc_a),
            pack_bf16x2_rn(a1.x * sc_a, a1.y * sc_a),
            pack_bf16x2_rn(a1.z * sc_a, a1.w * sc_a));
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int i = p * 256 + tid;
        if (i < 576) {
            sm_vec4[i] = vb_reg[p];
        }
    }
    __syncthreads();

    for (int c8 = tid; c8 < 288; c8 += 256) {
        const float4 b0 = sm_vec4[2 * c8];
        const float4 b1 = sm_vec4[2 * c8 + 1];
        dst[288 + c8] = make_uint4(
            pack_bf16x2_rn(b0.x * sc_b, b0.y * sc_b),
            pack_bf16x2_rn(b0.z * sc_b, b0.w * sc_b),
            pack_bf16x2_rn(b1.x * sc_b, b1.y * sc_b),
            pack_bf16x2_rn(b1.z * sc_b, b1.w * sc_b));
    }
}

// Double-Buffered `cp.async.cg` `64x64` Batched BF16 Tensor Core GEMM (`n_groups = 1` for Router, `n_ctrls` for CtrlDown)
// Grid: `(ceil(rows / 64), ceil(B / 64) * n_groups)`, Block: `256`
// Static SMEM: `20,480` B (`2` CTAs/SM -> `42.0 KiB <= 64 KiB` carveout -> `64 KiB` full L1 preserved!)
extern "C" __global__ void ink2_bf16_tc_gemm_b(
    const uint4* __restrict__ w_bf16_u128,   // [n_groups, rows, cols / 8]
    const uint4* __restrict__ x_bf16_u128,   // [n_groups, B, cols / 8]
    float* __restrict__ y_base,              // [n_groups, B, rows]
    int32_t rows,
    int32_t cols,
    int32_t B,
    int32_t t_blocks_per_group) {
    pdl_wait();
    __shared__ uint4 sm_w[2][64][5]; // 10,240 B (`K_STAGE = 32` BF16 cols = `4` `uint4`s, stride = 20 dwords -> 32-bank bijection!)
    __shared__ uint4 sm_x[2][64][5]; // 10,240 B

    const int grp = blockIdx.y / t_blocks_per_group;
    const int t_blk = blockIdx.y % t_blocks_per_group;
    const int r_cta = blockIdx.x * 64;
    const int t_cta = t_blk * 64;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp_id >> 1; // 0..3
    const int wt = warp_id & 1;  // 0..1
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    const int cols8 = cols >> 3;
    const int stages = cols >> 5; // cols / 32 (72 for 2304, 144 for 4608)
    const int lr = tid >> 2;      // 0..63
    const int lq = tid & 3;       // 0..3
    const int gr = r_cta + lr;
    const int gt = t_cta + lr;

    const uint4* w_grp = w_bf16_u128 + static_cast<size_t>(grp) * rows * cols8;
    const uint4* x_grp = x_bf16_u128 + static_cast<size_t>(grp) * B * cols8;
    float* y_grp = y_base + static_cast<size_t>(grp) * B * rows;

    auto issue_stage = [&](int st, int ks) {
        cp_async16_cg_pred(&sm_w[st][lr][lq], w_grp + static_cast<size_t>(gr) * cols8 + ks * 4 + lq, gr < rows);
        cp_async16_cg_pred(&sm_x[st][lr][lq], x_grp + static_cast<size_t>(gt) * cols8 + ks * 4 + lq, gt < B);
        cp_async_commit_grp();
    };

    float acc[4][4] = {};
    issue_stage(0, 0);

    for (int ks = 0; ks < stages; ++ks) {
        if (ks + 1 < stages) {
            issue_stage((ks + 1) & 1, ks + 1);
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        const int st = ks & 1;
        const uint32_t* w0_row = reinterpret_cast<const uint32_t*>(sm_w[st][wr * 16 + g]);
        const uint32_t* w1_row = reinterpret_cast<const uint32_t*>(sm_w[st][wr * 16 + 8 + g]);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const unsigned a0 = w0_row[sub * 8 + t];
            const unsigned a1 = w1_row[sub * 8 + t];
            const unsigned a2 = w0_row[sub * 8 + 4 + t];
            const unsigned a3 = w1_row[sub * 8 + 4 + t];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* x_row = reinterpret_cast<const uint32_t*>(sm_x[st][wt * 32 + nt * 8 + g]);
                mma_bf16_m16n8k16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3,
                    x_row[sub * 8 + t], x_row[sub * 8 + 4 + t]);
            }
        }
        __syncthreads();
    }

    const int out_r0 = r_cta + wr * 16 + g;
    const int out_r1 = out_r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int out_t = t_cta + wt * 32 + nt * 8 + 2 * t + c;
            if (out_t < B) {
                float* dst = y_grp + static_cast<size_t>(out_t) * rows;
                if (out_r0 < rows) dst[out_r0] = acc[nt][c];
                if (out_r1 < rows) dst[out_r1] = acc[nt][2 + c];
            }
        }
    }
}

// 18.7 `2-Term` (`g_hi + g_lo/256`) BF16 Tensor Core Loop-Controller Apply (`ink2_ctrl_apply_tc_b`)
// Grid: `(72, ceil(B / 64) * n_ctrls)`, Block: `256` (`32` channels x `64` tokens, `gain` & `forget` paired in registers!)
// Static SMEM: `27,648` B (`2` CTAs/SM -> `56.0 KiB <= 64 KiB` carveout -> `64 KiB` full L1 preserved!)
extern "C" __global__ void ink2_ctrl_apply_tc_b(
    float* __restrict__ cur_inout_base,         // [n_ctrls, B, D]
    const float* __restrict__ msg_base,         // [n_ctrls, B, D]
    const float4* __restrict__ g_vec4_base,     // [n_ctrls, B, 16]
    const uint4* __restrict__ gain_bf16_u128,   // [n_ctrls, D, 8]
    const uint4* __restrict__ forget_bf16_u128, // [n_ctrls, D, 8]
    int32_t B,
    int32_t t_blocks_per_ctrl) {
    pdl_wait();
    __shared__ uint4 sm_gf[64][9];    // 9,216 B (`32` gain + `32` forget rows x `8` `uint4`s, stride = 36 dwords -> 32-bank bijection!)
    __shared__ uint4 sm_ghi[64][9];   // 9,216 B
    __shared__ uint4 sm_glo[64][9];   // 9,216 B

    const int grp = blockIdx.y / t_blocks_per_ctrl;
    const int t_blk = blockIdx.y % t_blocks_per_ctrl;
    const int c_cta = blockIdx.x * 32; // 0..2272 (`72 * 32 = 2304`)
    const int t_cta = t_blk * 64;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp_id >> 1; // 0..3 (`8` channels = `8` gain + `8` forget rows per warp!)
    const int wt = warp_id & 1;  // 0..1 (`32` tokens per warp!)
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    // 1. Async-load `32` `gain` rows and `32` `forget` rows (`64 x 8 = 512` `uint4`s = `2` per thread!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lin = p * 256 + tid;
        const int sr = lin >> 3;   // 0..63
        const int col8 = lin & 7;  // 0..7
        const int wr_s = sr >> 4;
        const int is_forget = (sr >> 3) & 1;
        const int ch_local = wr_s * 8 + (sr & 7);
        const size_t row_idx = static_cast<size_t>(grp) * kD + c_cta + ch_local;
        const uint4* src_w = is_forget ? forget_bf16_u128 : gain_bf16_u128;
        cp_async16_cg(&sm_gf[sr][col8], src_w + row_idx * 8u + col8);
    }

    // 2. Load & split `64` token `g_vec` rows into `2-term` `(g_hi, g_lo * 256)` BF16 (`64 x 8 = 512` `uint4`s = `2` per thread!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lin = p * 256 + tid;
        const int tr = lin >> 3;   // 0..63
        const int col8 = lin & 7;  // 0..7
        const int gt = t_cta + tr;
        uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 lo4 = make_uint4(0u, 0u, 0u, 0u);
        if (gt < B) {
            const float4* gv4 = g_vec4_base + (static_cast<size_t>(grp) * B + gt) * 16u + col8 * 2;
            const float4 a = gv4[0];
            const float4 b = gv4[1];
            hi4 = make_uint4(
                pack_bf16x2_rn(a.x, a.y),
                pack_bf16x2_rn(a.z, a.w),
                pack_bf16x2_rn(b.x, b.y),
                pack_bf16x2_rn(b.z, b.w));
            auto res_pair = [](float v0, float v1, uint32_t h2) -> uint32_t {
                const float r0 = (v0 - bf16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu))) * 256.0f;
                const float r1 = (v1 - bf16_to_f32(static_cast<uint16_t>(h2 >> 16))) * 256.0f;
                return pack_bf16x2_rn(r0, r1);
            };
            lo4 = make_uint4(
                res_pair(a.x, a.y, hi4.x),
                res_pair(a.z, a.w, hi4.y),
                res_pair(b.x, b.y, hi4.z),
                res_pair(b.z, b.w, hi4.w));
        }
        sm_ghi[tr][col8] = hi4;
        sm_glo[tr][col8] = lo4;
    }

    cp_async_commit_grp();
    cp_async_wait_grp<0>();
    __syncthreads();

    float acc_hi[4][4] = {};
    float acc_lo[4][4] = {};
    const uint32_t* w_gain = reinterpret_cast<const uint32_t*>(sm_gf[wr * 16 + g]);
    const uint32_t* w_forg = reinterpret_cast<const uint32_t*>(sm_gf[wr * 16 + 8 + g]);

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const unsigned a0 = w_gain[sub * 8 + t];
        const unsigned a1 = w_forg[sub * 8 + t];
        const unsigned a2 = w_gain[sub * 8 + 4 + t];
        const unsigned a3 = w_forg[sub * 8 + 4 + t];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tok_row = wt * 32 + nt * 8 + g;
            const uint32_t* xh = reinterpret_cast<const uint32_t*>(sm_ghi[tok_row]);
            const uint32_t* xl = reinterpret_cast<const uint32_t*>(sm_glo[tok_row]);
            mma_bf16_m16n8k16(
                acc_hi[nt][0], acc_hi[nt][1], acc_hi[nt][2], acc_hi[nt][3],
                a0, a1, a2, a3, xh[sub * 8 + t], xh[sub * 8 + 4 + t]);
            mma_bf16_m16n8k16(
                acc_lo[nt][0], acc_lo[nt][1], acc_lo[nt][2], acc_lo[nt][3],
                a0, a1, a2, a3, xl[sub * 8 + t], xl[sub * 8 + 4 + t]);
        }
    }

    // Transpose `ptx_tanh(gain_acc)` and `ptx_tanh(forg_acc)` through dead `sm_ghi`/`sm_glo` (`9,216 B` each!)
    // padded to `36` floats (`9` `float4`s = `144 B`) so `float4` (`128-bit`) epilogue reads/writes `32` contiguous
    // channels of `cur_inout` & `msg` in `2` steps instead of `8` (`0-ULP` exact, Issue #462)!
    __syncthreads();
    float (*sm_tg)[36] = reinterpret_cast<float (*)[36]>(sm_ghi);
    float (*sm_tf)[36] = reinterpret_cast<float (*)[36]>(sm_glo);
    const int ch_local = wr * 8 + g;
    constexpr float kInv256 = leansonic::verified::kInk2Inv256_1520;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int c_sub = 0; c_sub < 2; ++c_sub) {
            const int tr = wt * 32 + nt * 8 + 2 * t + c_sub;
            const float gain_acc = acc_hi[nt][c_sub] + acc_lo[nt][c_sub] * kInv256;
            const float forg_acc = acc_hi[nt][2 + c_sub] + acc_lo[nt][2 + c_sub] * kInv256;
            sm_tg[tr][ch_local] = ptx_tanh(gain_acc);
            sm_tf[tr][ch_local] = ptx_tanh(forg_acc);
        }
    }
    __syncthreads();

    const int tr_in_warp = lane >> 3; // 0..3 (4 token rows per warp per step)
    const int c4 = lane & 7;          // 0..7 (8 float4s = 32 contiguous floats = 128 B)
    const int c_cta4 = c_cta >> 2;
    constexpr int kD4 = leansonic::verified::kInk2D4_1520;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int tr = p * 32 + warp_id * 4 + tr_in_warp;
        const int gt = t_cta + tr;
        if (gt < B) {
            const size_t idx4 = (static_cast<size_t>(grp) * B + gt) * kD4 + c_cta4 + c4;
            float4* cur4_p = reinterpret_cast<float4*>(cur_inout_base) + idx4;
            const float4* msg4_p = reinterpret_cast<const float4*>(msg_base) + idx4;
            const float4 cur_v = *cur4_p;
            const float4 msg_v = *msg4_p;
            const float4 tf = reinterpret_cast<const float4*>(sm_tf[tr])[c4];
            const float4 tg = reinterpret_cast<const float4*>(sm_tg[tr])[c4];
            *cur4_p = make_float4(
                cur_v.x - tf.x * cur_v.x + tg.x * msg_v.x,
                cur_v.y - tf.y * cur_v.y + tg.y * msg_v.y,
                cur_v.z - tf.z * cur_v.z + tg.z * msg_v.z,
                cur_v.w - tf.w * cur_v.w + tg.w * msg_v.w);
        }
    }
    pdl_trigger();
}

// 18.8 `0.0000-ULP` `float4`-Vectorized `Top-8` MoE Combine (`Grid: (3, B)`, `Block: 192` -> `3 * 192 = 576` `float4`s = `2304`!)
extern "C" __global__ void ink2_moe_combine_top8_vec4_b(
    const float4* __restrict__ pair_y4,  // [B * 8, 576]
    const float4* __restrict__ sel_wts4, // [B * 2]
    float4* __restrict__ moe_out4,       // [B, 576]
    int32_t B) {
    pdl_wait();
    pdl_trigger();
    const int d4 = blockIdx.x * 192 + threadIdx.x;
    const int b = blockIdx.y;
    if (d4 >= 576 || b >= B) return;

    const float4 w03 = sel_wts4[2 * b];
    const float4 w47 = sel_wts4[2 * b + 1];
    const float w[8] = {w03.x, w03.y, w03.z, w03.w, w47.x, w47.y, w47.z, w47.w};

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t base_pair = static_cast<size_t>(b) * 8u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 y = pair_y4[(base_pair + k) * 576u + d4];
        const float wk = w[k];
        sum.x = __fmaf_rn(y.x, wk, sum.x);
        sum.y = __fmaf_rn(y.y, wk, sum.y);
        sum.z = __fmaf_rn(y.z, wk, sum.z);
        sum.w = __fmaf_rn(y.w, wk, sum.w);
    }
    moe_out4[static_cast<size_t>(b) * 576u + d4] = sum;
}

// Speculative verify: `ink2_moe_combine_top8_vec4_b` + the MLP `ink2_short_conv4_b` (no dynamic
// taps, residual add into `cur`) per channel in one launch. The top-8 sum keeps the `k = 0..7`
// FMA order per channel and the conv step is the same `eval_conv4_step`, so both outputs are
// bit-identical to the two kernels. `Grid (ceil(D / 256), 1)`, `Block 256`.
extern "C" __global__ void ink2_moe_combine_conv4_b(
    const float* __restrict__ pair_y,     // [B * 8, D]
    const float* __restrict__ sel_wts,    // [B, 8]
    float* __restrict__ moe_out,          // nullable (`[B, D]`)
    const float4* __restrict__ w_conv4,   // [D]
    float* __restrict__ hist3,            // [D * 3]
    float* cur,                           // [B, D] residual in, conv output out
    float* __restrict__ seq_out,          // nullable (`[3 + B, D]`)
    int32_t B) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 w = (c < kD) ? w_conv4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    pdl_trigger();
    if (c >= kD) return;
    float* h = hist3 + c * 3;
    float h0 = h[0];
    float h1 = h[1];
    float h2 = h[2];
    if (seq_out != nullptr) {
        seq_out[c] = h0;
        seq_out[kD + c] = h1;
        seq_out[2 * kD + c] = h2;
    }
    const float4 no_dyn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int b = 0; b < B; ++b) {
        float x = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            x = __fmaf_rn(pair_y[(static_cast<size_t>(b) * 8u + k) * kD + c], sel_wts[b * 8 + k], x);
        }
        if (moe_out != nullptr) {
            moe_out[static_cast<size_t>(b) * kD + c] = x;
        }
        if (seq_out != nullptr) {
            seq_out[static_cast<size_t>(3 + b) * kD + c] = x;
        }
        const float res = cur[static_cast<size_t>(b) * kD + c];
        const float y = eval_conv4_step(w, h0, h1, h2, x, 0, no_dyn, 1, res);
        h0 = h1;
        h1 = h2;
        h2 = x;
        cur[static_cast<size_t>(b) * kD + c] = y;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// 18.9 `0-ULP` Multi-Query (`n_q = 1..4`) `100%` Occupancy (`<= 40` regs, `48` warps/SM) `float4` `depth_mix`
// Eliminates `3x–4x` redundant `blocks_buf` DRAM sweeps across `n_q = 3` (Global Attn) and `n_q = 4` (Loop Msgs)!
// Grid: `(1, B_out)`, Block: `256`
extern "C" __global__ void ink2_depth_mix_multi_b(
    const float* __restrict__ blocks_buf, // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    int32_t B_out,
    const float* __restrict__ cur_opt,    // [stride_B, D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ queries,    // [n_q, D] (`<= 36 KB` -> 100% L1 cache resident!)
    float* __restrict__ out_mixed,        // [n_q, B_out, D] (or `[3, B_out, D]` if `broadcast3`)
    int32_t broadcast3,
    int32_t n_q) {
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[4][6][8];
    __shared__ float smem_probs[4][6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];

    const int b_out = blockIdx.y;
    const int b_src = b_offset + b_out;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    constexpr float inv_sqrt_d = leansonic::verified::kInk2InvSqrtD1520;

    for (int s = 0; s < total_states; ++s) {
        // Same element -> thread mapping and accumulation order as `ink2_depth_mix` (#88).
        const float* st = (s < n_blocks)
            ? (blocks_buf + (static_cast<size_t>(s) * stride_B + b_src) * kD)
            : (cur_opt + static_cast<size_t>(b_src) * kD);
        float sq = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int i = tid + t * 256;
            const float v = st[i];
            sq += v * v;
            dq0 += v * queries[i];
            if (n_q > 1) dq1 += v * queries[kD + i];
            if (n_q > 2) dq2 += v * queries[2 * kD + i];
            if (n_q > 3) dq3 += v * queries[3 * kD + i];
        }
        sq = warp_sum(sq);
        dq0 = warp_sum(dq0);
        if (n_q > 1) dq1 = warp_sum(dq1);
        if (n_q > 2) dq2 = warp_sum(dq2);
        if (n_q > 3) dq3 = warp_sum(dq3);
        if (lane == 0) {
            smem_sq[s][warp_id] = sq;
            smem_dq[0][s][warp_id] = dq0;
            if (n_q > 1) smem_dq[1][s][warp_id] = dq1;
            if (n_q > 2) smem_dq[2][s][warp_id] = dq2;
            if (n_q > 3) smem_dq[3][s][warp_id] = dq3;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int s = 0; s < total_states; ++s) {
            float total_sq = (lane < 8) ? smem_sq[s][lane] : 0.0f;
            total_sq = warp_sum(total_sq);
            if (lane == 0) {
                smem_inv[s] = ptx_rsqrt(total_sq * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
        }
        __syncwarp();
        for (int qi = 0; qi < n_q; ++qi) {
            for (int s = 0; s < total_states; ++s) {
                float total_dq = (lane < 8) ? smem_dq[qi][s][lane] : 0.0f;
                total_dq = warp_sum(total_dq);
                if (lane == 0) {
                    smem_scores[s] = total_dq * smem_inv[s] * inv_sqrt_d;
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
                    smem_scores[s] = e;
                    z += e;
                }
                const float inv_z = ptx_rcp(z);
                for (int s = 0; s < total_states; ++s) {
                    smem_probs[qi][s] = smem_scores[s] * inv_z * smem_inv[s];
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    const size_t plane_stride4 = static_cast<size_t>(B_out) * 576u;
    float4* dst_base4 = reinterpret_cast<float4*>(out_mixed + static_cast<size_t>(b_out) * kD);
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int i4 = p * 256 + tid;
        if (i4 < 576) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < total_states; ++s) {
                const float4* st4 = reinterpret_cast<const float4*>((s < n_blocks)
                    ? (blocks_buf + (static_cast<size_t>(s) * stride_B + b_src) * kD)
                    : (cur_opt + static_cast<size_t>(b_src) * kD));
                const float4 sv = st4[i4];
                const float pr0 = smem_probs[0][s];
                acc0.x += pr0 * sv.x; acc0.y += pr0 * sv.y; acc0.z += pr0 * sv.z; acc0.w += pr0 * sv.w;
                if (n_q > 1) {
                    const float pr1 = smem_probs[1][s];
                    acc1.x += pr1 * sv.x; acc1.y += pr1 * sv.y; acc1.z += pr1 * sv.z; acc1.w += pr1 * sv.w;
                }
                if (n_q > 2) {
                    const float pr2 = smem_probs[2][s];
                    acc2.x += pr2 * sv.x; acc2.y += pr2 * sv.y; acc2.z += pr2 * sv.z; acc2.w += pr2 * sv.w;
                }
                if (n_q > 3) {
                    const float pr3 = smem_probs[3][s];
                    acc3.x += pr3 * sv.x; acc3.y += pr3 * sv.y; acc3.z += pr3 * sv.z; acc3.w += pr3 * sv.w;
                }
            }
            dst_base4[i4] = acc0;
            if (broadcast3) {
                dst_base4[plane_stride4 + i4] = acc0;
                dst_base4[2u * plane_stride4 + i4] = acc0;
            } else {
                if (n_q > 1) dst_base4[plane_stride4 + i4] = acc1;
                if (n_q > 2) dst_base4[2u * plane_stride4 + i4] = acc2;
                if (n_q > 3) dst_base4[3u * plane_stride4 + i4] = acc3;
            }
        }
    }
}

// 18.10 `FP16` `uint4` (`8` `FP16`s = `16B` `LDG.E.128`) Ordered `Top-8` MoE Combine (`Grid: (1, B)`, `Block: 288` -> `288 * 8 = 2304`!)
extern "C" __global__ void ink2_moe_combine_top8_f16_b(
    const uint4* __restrict__ pair_y_f16_u128, // [B * 8, 288]
    const float4* __restrict__ sel_wts4,       // [B * 2]
    float4* __restrict__ moe_out4,             // [B, 576]
    int32_t B) {
    pdl_wait();
    const int d8 = threadIdx.x; // 0..287
    const int b = blockIdx.y;
    if (d8 >= 288 || b >= B) return;

    const float4 w03 = sel_wts4[2 * b];
    const float4 w47 = sel_wts4[2 * b + 1];
    const float w[8] = {w03.x, w03.y, w03.z, w03.w, w47.x, w47.y, w47.z, w47.w};

    float4 sum0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t base_pair = static_cast<size_t>(b) * 8u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4 u = pair_y_f16_u128[(base_pair + k) * 288u + d8];
        const float wk = w[k];
        sum0.x = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)), wk, sum0.x);
        sum0.y = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)), wk, sum0.y);
        sum0.z = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)), wk, sum0.z);
        sum0.w = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)), wk, sum0.w);
        sum1.x = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu)), wk, sum1.x);
        sum1.y = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.z >> 16)), wk, sum1.y);
        sum1.z = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu)), wk, sum1.z);
        sum1.w = __fmaf_rn(fp16_bits_to_f32(static_cast<uint16_t>(u.w >> 16)), wk, sum1.w);
    }
    float4* dst = moe_out4 + static_cast<size_t>(b) * 576u + 2 * d8;
    dst[0] = sum0;
    dst[1] = sum1;
}

// 18.11 `0-ULP` Fused `depth_mix_multi_b` + `ctrl_norm_bf16_b` (`Grid: (1, B_out)`, `Block: 256`)
// Writes `out_mixed` (`[n_ctrls, B_out, D]`) AND normalized `(cur, msg)` BF16 (`[n_ctrls, B_out, 4608]`) in ONE launch,
// eliminating `60` `ctrl_norm_bf16_b` launches per prefill chunk AND avoiding re-reading `out_mixed` from DRAM!
extern "C" __global__ void ink2_depth_mix_multi_ctrl_norm_bf16_b(
    const float* __restrict__ blocks_buf, // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    int32_t B_out,
    const float* __restrict__ cur_opt,    // [stride_B, D]
    int32_t append_cur,
    const float* __restrict__ queries,    // [n_q, D] (`n_q = 1` or `3`)
    float* __restrict__ out_mixed,        // [n_ctrls, B_out, D] (`n_ctrls = broadcast3 ? 3 : n_q`)
    int32_t broadcast3,
    int32_t n_q,
    const float4* __restrict__ msg4_base, // [n_ctrls, B_out, 576]
    uint4* __restrict__ out_bf16_u128) {  // [n_ctrls, B_out, 576]
    pdl_wait();
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[3][6][8];
    __shared__ float smem_probs[3][6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];
    __shared__ float sm_red_a[3][8];
    __shared__ float sm_red_b[3][8];
    __shared__ float sm_sc_a[3];
    __shared__ float sm_sc_b[3];

    const int b_out = blockIdx.y;
    const int b_src = b_offset + b_out;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    const int n_ctrls = broadcast3 ? 3 : n_q;
    constexpr float inv_sqrt_d = leansonic::verified::kInk2InvSqrtD1520;

    const float4* q4_base = reinterpret_cast<const float4*>(queries);
    float4 q0_r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q0_r1 = q0_r0, q0_r2 = q0_r0;
    float4 q1_r0 = q0_r0, q1_r1 = q0_r0, q1_r2 = q0_r0;
    float4 q2_r0 = q0_r0, q2_r1 = q0_r0, q2_r2 = q0_r0;
    q0_r0 = q4_base[tid];
    q0_r1 = q4_base[256 + tid];
    if (tid < 64) q0_r2 = q4_base[512 + tid];
    if (n_q > 1) {
        q1_r0 = q4_base[576 + tid];
        q1_r1 = q4_base[576 + 256 + tid];
        if (tid < 64) q1_r2 = q4_base[576 + 512 + tid];
    }
    if (n_q > 2) {
        q2_r0 = q4_base[1152 + tid];
        q2_r1 = q4_base[1152 + 256 + tid];
        if (tid < 64) q2_r2 = q4_base[1152 + 512 + tid];
    }

    for (int s = 0; s < total_states; ++s) {
        const float4* st4 = reinterpret_cast<const float4*>((s < n_blocks)
            ? (blocks_buf + (static_cast<size_t>(s) * stride_B + b_src) * kD)
            : (cur_opt + static_cast<size_t>(b_src) * kD));
        float sq = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
        auto acc_v4 = [&](const float4& v, const float4& q0, const float4& q1, const float4& q2) {
            sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            dq0 += (v.x * q0.x + v.y * q0.y) + (v.z * q0.z + v.w * q0.w);
            if (n_q > 1) dq1 += (v.x * q1.x + v.y * q1.y) + (v.z * q1.z + v.w * q1.w);
            if (n_q > 2) dq2 += (v.x * q2.x + v.y * q2.y) + (v.z * q2.z + v.w * q2.w);
        };
        acc_v4(st4[tid], q0_r0, q1_r0, q2_r0);
        acc_v4(st4[256 + tid], q0_r1, q1_r1, q2_r1);
        if (tid < 64) {
            acc_v4(st4[512 + tid], q0_r2, q1_r2, q2_r2);
        }
        sq = warp_sum(sq);
        dq0 = warp_sum(dq0);
        if (n_q > 1) dq1 = warp_sum(dq1);
        if (n_q > 2) dq2 = warp_sum(dq2);
        if (lane == 0) {
            smem_sq[s][warp_id] = sq;
            smem_dq[0][s][warp_id] = dq0;
            if (n_q > 1) smem_dq[1][s][warp_id] = dq1;
            if (n_q > 2) smem_dq[2][s][warp_id] = dq2;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int s = 0; s < total_states; ++s) {
            float total_sq = (lane < 8) ? smem_sq[s][lane] : 0.0f;
            total_sq = warp_sum(total_sq);
            if (lane == 0) {
                smem_inv[s] = ptx_rsqrt(total_sq * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
        }
        __syncwarp();
        for (int qi = 0; qi < n_q; ++qi) {
            for (int s = 0; s < total_states; ++s) {
                float total_dq = (lane < 8) ? smem_dq[qi][s][lane] : 0.0f;
                total_dq = warp_sum(total_dq);
                if (lane == 0) {
                    smem_scores[s] = total_dq * smem_inv[s] * inv_sqrt_d;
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
                    smem_scores[s] = e;
                    z += e;
                }
                const float inv_z = ptx_rcp(z);
                for (int s = 0; s < total_states; ++s) {
                    smem_probs[qi][s] = smem_scores[s] * inv_z * smem_inv[s];
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    const size_t plane_stride4 = static_cast<size_t>(B_out) * 576u;
    float4* dst_base4 = reinterpret_cast<float4*>(out_mixed + static_cast<size_t>(b_out) * kD);

    float4 acc0_r[3] = {};
    float4 acc1_r[3] = {};
    float4 acc2_r[3] = {};
    float sq_a0 = 0.0f, sq_a1 = 0.0f, sq_a2 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int i4 = p * 256 + tid;
        if (i4 < 576) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < total_states; ++s) {
                const float4* st4 = reinterpret_cast<const float4*>((s < n_blocks)
                    ? (blocks_buf + (static_cast<size_t>(s) * stride_B + b_src) * kD)
                    : (cur_opt + static_cast<size_t>(b_src) * kD));
                const float4 sv = st4[i4];
                const float pr0 = smem_probs[0][s];
                acc0.x += pr0 * sv.x; acc0.y += pr0 * sv.y; acc0.z += pr0 * sv.z; acc0.w += pr0 * sv.w;
                if (n_q > 1) {
                    const float pr1 = smem_probs[1][s];
                    acc1.x += pr1 * sv.x; acc1.y += pr1 * sv.y; acc1.z += pr1 * sv.z; acc1.w += pr1 * sv.w;
                }
                if (n_q > 2) {
                    const float pr2 = smem_probs[2][s];
                    acc2.x += pr2 * sv.x; acc2.y += pr2 * sv.y; acc2.z += pr2 * sv.z; acc2.w += pr2 * sv.w;
                }
            }
            dst_base4[i4] = acc0;
            sq_a0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
            acc0_r[p] = acc0;
            if (broadcast3) {
                dst_base4[plane_stride4 + i4] = acc0;
                dst_base4[2u * plane_stride4 + i4] = acc0;
                acc1_r[p] = acc0;
                acc2_r[p] = acc0;
            } else {
                if (n_q > 1) {
                    dst_base4[plane_stride4 + i4] = acc1;
                    sq_a1 += acc1.x * acc1.x + acc1.y * acc1.y + acc1.z * acc1.z + acc1.w * acc1.w;
                    acc1_r[p] = acc1;
                }
                if (n_q > 2) {
                    dst_base4[2u * plane_stride4 + i4] = acc2;
                    sq_a2 += acc2.x * acc2.x + acc2.y * acc2.y + acc2.z * acc2.z + acc2.w * acc2.w;
                    acc2_r[p] = acc2;
                }
            }
        }
    }

    sq_a0 = warp_sum(sq_a0);
    if (broadcast3) {
        sq_a1 = sq_a0;
        sq_a2 = sq_a0;
    } else {
        if (n_q > 1) sq_a1 = warp_sum(sq_a1);
        if (n_q > 2) sq_a2 = warp_sum(sq_a2);
    }
    if (lane == 0) {
        sm_red_a[0][warp_id] = sq_a0;
        if (n_ctrls > 1) {
            sm_red_a[1][warp_id] = sq_a1;
            sm_red_a[2][warp_id] = sq_a2;
        }
    }

    for (int ci = 0; ci < n_ctrls; ++ci) {
        const size_t cb = static_cast<size_t>(ci) * B_out + b_out;
        const float4* msg4 = msg4_base + cb * 576u;
        float4 vb_reg[3];
        float sq_b = 0.0f;
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int i4 = p * 256 + tid;
            if (i4 < 576) {
                const float4 vb = msg4[i4];
                vb_reg[p] = vb;
                sq_b += vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
            }
        }
        sq_b = warp_sum(sq_b);
        if (lane == 0) {
            sm_red_b[ci][warp_id] = sq_b;
        }
        __syncthreads();

        if (warp_id == 0) {
            float sa = (lane < 8) ? sm_red_a[ci][lane] : 0.0f;
            float sb = (lane < 8) ? sm_red_b[ci][lane] : 0.0f;
            sa = warp_sum(sa);
            sb = warp_sum(sb);
            if (lane == 0) {
                sm_sc_a[ci] = ptx_rsqrt(sa * (1.0f / static_cast<float>(kD)) + 1e-6f);
                sm_sc_b[ci] = ptx_rsqrt(sb * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
        }
        __syncthreads();

        const float sc_a = sm_sc_a[ci];
        const float sc_b = sm_sc_b[ci];
        uint2* dst2 = reinterpret_cast<uint2*>(out_bf16_u128 + cb * 576u);
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int i4 = p * 256 + tid;
            if (i4 < 576) {
                const float4 a0 = (ci == 0) ? acc0_r[p] : ((ci == 1) ? acc1_r[p] : acc2_r[p]);
                dst2[i4] = make_uint2(
                    pack_bf16x2_rn(a0.x * sc_a, a0.y * sc_a),
                    pack_bf16x2_rn(a0.z * sc_a, a0.w * sc_a));
                const float4 b0 = vb_reg[p];
                dst2[576 + i4] = make_uint2(
                    pack_bf16x2_rn(b0.x * sc_b, b0.y * sc_b),
                    pack_bf16x2_rn(b0.z * sc_b, b0.w * sc_b));
            }
        }
    }
    pdl_trigger();
}

// Experimental lossless device representation of low-alphabet E4M3 expert weights.
// Each block expands part of one expert and preserves the original byte-addressed layout.
extern "C" __global__ void ink2_expand_ternary_pair_selectors(
    const unsigned* __restrict__ packed, uint2* __restrict__ raw, unsigned words) {
    pdl_wait();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        const unsigned code = packed[i];
        raw[i] = make_uint2(ternary_nibbles(code & 65535u), ternary_nibbles(code >> 16));
    }
}

extern "C" __global__ void ink2_expand_mxfp8_indices(
    const unsigned char* __restrict__ plane, ushort4* __restrict__ output,
    const int* __restrict__ selected, unsigned vectors_per_expert) {
    pdl_wait();
    __shared__ unsigned short pair[256];
    const unsigned lane = threadIdx.x;
    const uint4 lut16 = reinterpret_cast<const uint4*>(plane)[0];
    auto lut_byte = [&](unsigned idx) -> unsigned {
        const unsigned w = (idx < 8u) ? ((idx < 4u) ? lut16.x : lut16.y) : ((idx < 12u) ? lut16.z : lut16.w);
        return (w >> ((idx & 3u) * 8u)) & 0xFFu;
    };
    pair[lane] = static_cast<unsigned short>(lut_byte(lane & 15u) | (lut_byte(lane >> 4u) << 8u));
    __syncthreads();
    const unsigned expert = selected ? unsigned(selected[blockIdx.y]) : blockIdx.y;
    const unsigned offset = expert * vectors_per_expert;
    const uint32_t* indices_u32 = reinterpret_cast<const uint32_t*>(plane + 16);
    for (unsigned i = blockIdx.x * blockDim.x + lane; i < vectors_per_expert; i += blockDim.x * gridDim.x) {
        const uint32_t v = indices_u32[offset + i];
        output[offset + i] = make_ushort4(
            pair[v & 0xFFu],
            pair[(v >> 8) & 0xFFu],
            pair[(v >> 16) & 0xFFu],
            pair[(v >> 24) & 0xFFu]);
    }
}

// ============================================================================
// 19. `v0.9.0` Solo Decode `220+ tok/s` Breakthrough Kernels (`#152` / `#106`):
//     1) Parallel `512`-Thread (`16`-Warp) Exact Counting-Rank `0-ULP` Top-8 Router
//     2) `8`-CTA (`3` GQA Heads/CTA) `1x` KV Load + Early `pdl_trigger()` + Zero-Barrier
//        `Q8_64` Short-Context Decode/Verify Attention (`0-ULP` `spec 0 == spec K`)
// ============================================================================

__device__ __forceinline__ void router_topk8_par_body(
    const float* __restrict__ logits128,
    const float* __restrict__ bias128,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_wts) {
    __shared__ alignas(16) float sm_s[128];
    __shared__ float sm_p[128];
    __shared__ int smem_ids[8];
    __shared__ float smem_ps[8];

    const int tid = threadIdx.x; // 0..511
    const float b = (tid < 128) ? bias128[tid] : 0.0f;

    pdl_wait();
    pdl_trigger();
    logits128 = pdl_in(logits128);

    if (tid < 128) {
        const float p = ptx_sigmoid(logits128[tid]);
        sm_s[tid] = p + b;
        sm_p[tid] = p;
    }
    __syncthreads();

    const int e = tid >> 2;  // 0..127 (expert being ranked)
    const int q = tid & 3;   // 0..3   (scans `j in [q*32 .. q*32 + 31]`)
    const float my_s = sm_s[e];
    int cnt = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int j0 = q * 32 + u * 4;
        const float4 v = *reinterpret_cast<const float4*>(&sm_s[j0]);
        cnt += (v.x > my_s || (v.x == my_s && j0 + 0 < e)) ? 1 : 0;
        cnt += (v.y > my_s || (v.y == my_s && j0 + 1 < e)) ? 1 : 0;
        cnt += (v.z > my_s || (v.z == my_s && j0 + 2 < e)) ? 1 : 0;
        cnt += (v.w > my_s || (v.w == my_s && j0 + 3 < e)) ? 1 : 0;
    }
    cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, 1);
    cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, 2);
    if (q == 0 && cnt < 8) {
        smem_ids[cnt] = e;
        smem_ps[cnt] = sm_p[e];
    }
    __syncthreads();

    if (tid < 8) {
        float sum_p = 1e-20f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum_p = __fadd_rn(sum_p, smem_ps[k]);
        }
        const float inv = __fmul_rn(8.0f, ptx_rcp(sum_p));
        sel_ids[tid] = smem_ids[tid];
        sel_wts[tid] = __fmul_rn(smem_ps[tid], inv);
    }
}

extern "C" __global__ __launch_bounds__(512, 2) void ink2_router_topk8_par(
    const float* __restrict__ logits128,
    const float* __restrict__ bias128,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_wts) {
    // Executes `pdl_wait()` inside `router_topk8_par_body` after preloading immutable `bias128`.
    router_topk8_par_body(logits128, bias128, sel_ids, sel_wts);
}

extern "C" __global__ __launch_bounds__(512, 2) void ink2_router_topk8_par_b(
    const float* __restrict__ logits_base,
    const float* __restrict__ bias128,
    int32_t* __restrict__ sel_ids_base,
    float* __restrict__ sel_wts_base) {
    // Executes `pdl_wait()` inside `router_topk8_par_body` after preloading immutable `bias128`.
    const size_t b = blockIdx.x;
    router_topk8_par_body(
        logits_base + b * 128u,
        bias128,
        sel_ids_base + b * 8u,
        sel_wts_base + b * 8u);
}

template <bool kInt8, bool kQ8_16_2t = false>
__device__ __forceinline__ void gqa_attn_g1_q8_decode_body(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 1024]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 1024]
    const float* __restrict__ k_scale,          // [kv_cap, 8] (INT8) or nullptr
    const float* __restrict__ v_scale,          // [kv_cap, 8] (INT8) or nullptr
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    uint32_t* __restrict__ out_q8_u32,          // [B, 768]
    float* __restrict__ out_sc64) {             // [B, 48]
    __shared__ float smem_q[3][kHd];
    __shared__ float smem_r[3][kRel];
    __shared__ float smem_m[8][3];
    __shared__ float smem_l[8][3];
    union SharedRelOrO {
        float rel[3][kExtent];
        float o[8][3][kHd];
    };
    __shared__ SharedRelOrO sm_u;

    const int kvh = blockIdx.x; // 0..7
    const int b = blockIdx.y;   // 0..B-1
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();
    pos_ptr = pdl_in(pos_ptr);
    qrgs_base = pdl_in(qrgs_base);
    k_cache_fp16 = pdl_in(k_cache_fp16);
    v_cache_fp16 = pdl_in(v_cache_fp16);
    k_scale = pdl_in(k_scale);
    v_scale = pdl_in(v_scale);

    const int pos = (*pos_ptr) + b;
    const int n = pos + 1;
    const int first = is_global ? 0 : ((n > kExtent) ? (n - kExtent) : 0);

    const float* qrgs = qrgs_base + static_cast<size_t>(b) * qrgs_stride;
    const float* q_buf = qrgs;
    const float* r_buf = qrgs + 3072;
    const float* gate_buf = qrgs + 3456;
    const float* sinks_buf = qrgs + 6528;

    for (int i = tid; i < 3 * kHd; i += 256) {
        smem_q[i / kHd][i % kHd] = q_buf[(kvh * 3) * kHd + i];
    }
    if (tid < 3 * kRel) {
        smem_r[tid / kRel][tid % kRel] = r_buf[(kvh * 3) * kRel + tid];
    }
    __syncthreads();

    const int max_dist = (n < kExtent) ? n : kExtent;
    const int pair_cnt = (max_dist + 1) >> 1;
    for (int idx = tid; idx < 3 * pair_cnt; idx += 256) {
        const int hh = idx / pair_cnt;
        const int pair_d = idx % pair_cnt;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < kRel; ++i) {
            uint32_t p = rel_proj_bf16[i * 512 + pair_d];
            float r_val = smem_r[hh][i];
            acc0 += r_val * bf16_to_f32(static_cast<uint16_t>(p & 0xFFFFu));
            acc1 += r_val * bf16_to_f32(static_cast<uint16_t>(p >> 16));
        }
        sm_u.rel[hh][pair_d * 2] = acc0;
        if (pair_d * 2 + 1 < kExtent) {
            sm_u.rel[hh][pair_d * 2 + 1] = acc1;
        }
    }
    __syncthreads();

    float qa[3][4];
    float m_w[3], l_w[3], o[3][4];
    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qa[hh][k] = smem_q[hh][lane * 4 + k];
            o[hh][k] = 0.0f;
        }
        m_w[hh] = (warp_id == 0) ? sinks_buf[kvh * 3 + hh] : -1e30f;
        l_w[hh] = (warp_id == 0) ? 1.0f : 0.0f;
    }
    const float scale = 0.08838834764831845f;
    const int ring_off = is_global ? 0 : (first - first % kv_cap);
    auto ring_row = [&](int key) {
        const int r = key - ring_off;
        return r < kv_cap ? r : r - kv_cap;
    };

    int j = first + warp_id;
    if constexpr (kInt8) {
        uint32_t wk = 0u, wv = 0u;
        float sk = 0.0f, sv = 0.0f;
        if (j < n) {
            const int sr = ring_row(j);
            kv_raw_i8(k_cache_fp16, k_scale, sr, kvh, lane, wk, sk);
            kv_raw_i8(v_cache_fp16, v_scale, sr, kvh, lane, wv, sv);
        }
        while (j < n) {
            const int jn = j + 8;
            uint32_t nwk = 0u, nwv = 0u;
            float nsk = 0.0f, nsv = 0.0f;
            if (jn < n) {
                const int nsr = ring_row(jn);
                kv_raw_i8(k_cache_fp16, k_scale, nsr, kvh, lane, nwk, nsk);
                kv_raw_i8(v_cache_fp16, v_scale, nsr, kvh, lane, nwv, nsv);
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            kv_dequant_i8(wk, sk, k0, k1, k2, k3);
            kv_dequant_i8(wv, sv, v0, v1, v2, v3);
            float dots[3];
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                dots[hh] = qa[hh][0] * k0 + qa[hh][1] * k1 + qa[hh][2] * k2 + qa[hh][3] * k3;
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    dots[hh] += __shfl_xor_sync(0xFFFFFFFFu, dots[hh], mask);
                }
            }
            const int d = pos - j;
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                float dot = __fmul_rn(dots[hh], scale);
                if (d < kExtent) dot = __fadd_rn(dot, sm_u.rel[hh][d]);
                const float m_new = (dot > m_w[hh]) ? dot : m_w[hh];
                const float alpha = ptx_exp(m_w[hh] - m_new);
                const float p = ptx_exp(dot - m_new);
                l_w[hh] = l_w[hh] * alpha + p;
                m_w[hh] = m_new;
                o[hh][0] = o[hh][0] * alpha + p * v0;
                o[hh][1] = o[hh][1] * alpha + p * v1;
                o[hh][2] = o[hh][2] * alpha + p * v2;
                o[hh][3] = o[hh][3] * alpha + p * v3;
            }
            wk = nwk; wv = nwv; sk = nsk; sv = nsv;
            j = jn;
        }
    } else {
        uint64_t wk = 0u, wv = 0u;
        if (j < n) {
            const int sr = ring_row(j);
            wk = kv_raw_f16(k_cache_fp16, sr, kvh, lane);
            wv = kv_raw_f16(v_cache_fp16, sr, kvh, lane);
        }
        while (j < n) {
            const int jn = j + 8;
            uint64_t nwk = 0u, nwv = 0u;
            if (jn < n) {
                const int nsr = ring_row(jn);
                nwk = kv_raw_f16(k_cache_fp16, nsr, kvh, lane);
                nwv = kv_raw_f16(v_cache_fp16, nsr, kvh, lane);
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            kv_unpack_f16(wk, k0, k1, k2, k3);
            kv_unpack_f16(wv, v0, v1, v2, v3);
            float dots[3];
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                dots[hh] = qa[hh][0] * k0 + qa[hh][1] * k1 + qa[hh][2] * k2 + qa[hh][3] * k3;
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    dots[hh] += __shfl_xor_sync(0xFFFFFFFFu, dots[hh], mask);
                }
            }
            const int d = pos - j;
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                float dot = __fmul_rn(dots[hh], scale);
                if (d < kExtent) dot = __fadd_rn(dot, sm_u.rel[hh][d]);
                const float m_new = (dot > m_w[hh]) ? dot : m_w[hh];
                const float alpha = ptx_exp(m_w[hh] - m_new);
                const float p = ptx_exp(dot - m_new);
                l_w[hh] = __fmaf_rn(l_w[hh], alpha, p);
                m_w[hh] = m_new;
                // Match the FP16 per-head fallback: round p*v before fusing the rescaled state.
                o[hh][0] = __fmaf_rn(o[hh][0], alpha, __fmul_rn(p, v0));
                o[hh][1] = __fmaf_rn(o[hh][1], alpha, __fmul_rn(p, v1));
                o[hh][2] = __fmaf_rn(o[hh][2], alpha, __fmul_rn(p, v2));
                o[hh][3] = __fmaf_rn(o[hh][3], alpha, __fmul_rn(p, v3));
            }
            wk = nwk; wv = nwv;
            j = jn;
        }
    }
    float g0 = 0.0f, g1 = 0.0f;
    if (warp_id < 6) {
        const int blk = warp_id;
        const int hh = blk >> 1;
        const int h = kvh * 3 + hh;
        const int d0 = (blk & 1) * 64 + lane * 2;
        g0 = gate_buf[h * kHd + d0];
        g1 = gate_buf[h * kHd + d0 + 1];
    }
    __syncthreads();

    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        if (lane == 0) {
            smem_m[warp_id][hh] = m_w[hh];
            smem_l[warp_id][hh] = l_w[hh];
        }
        sm_u.o[warp_id][hh][lane * 4 + 0] = o[hh][0];
        sm_u.o[warp_id][hh][lane * 4 + 1] = o[hh][1];
        sm_u.o[warp_id][hh][lane * 4 + 2] = o[hh][2];
        sm_u.o[warp_id][hh][lane * 4 + 3] = o[hh][3];
    }
    __syncthreads();

    // Zero-barrier 6-warp `Q8_64` epilogue (`warp_id = 0..5` -> `6` blocks of `64` dims):
    if (warp_id < 6) {
        const int blk = warp_id;       // 0..5
        const int hh = blk >> 1;       // 0..2
        const int d0 = (blk & 1) * 64 + lane * 2;
        const int d1 = d0 + 1;

        float m_max = smem_m[0][hh];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (smem_m[w][hh] > m_max) m_max = smem_m[w][hh];
        }
        float denom = 0.0f;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float s = ptx_exp(smem_m[w][hh] - m_max);
            denom += smem_l[w][hh] * s;
            sum0 += sm_u.o[w][hh][d0] * s;
            sum1 += sm_u.o[w][hh][d1] * s;
        }
        const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
        const float y0 = (sum0 * inv_denom) * ptx_sigmoid(g0);
        const float y1 = (sum1 * inv_denom) * ptx_sigmoid(g1);

        const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
        if constexpr (kQ8_16_2t) {
            quant_warp64_q8_16_2t(
                y0,
                y1,
                lane,
                out_blk,
                768u,
                out_q8_u32 + static_cast<size_t>(b) * 1536u,
                out_sc64 + static_cast<size_t>(b) * 384u);
        } else {
            float amax = fmaxf(fabsf(y0), fabsf(y1));
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
            }
            const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            int q0 = __float2int_rn(y0 * qinv);
            int q1 = __float2int_rn(y1 * qinv);
            if (q0 < -127) q0 = -127;
            if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127;
            if (q1 > 127) q1 = 127;
            const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
            if ((lane & 1) == 0) {
                out_q8_u32[static_cast<size_t>(b) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
            }
            if (lane == 0) {
                out_sc64[static_cast<size_t>(b) * 48u + out_blk] = amax * (1.0f / 127.0f);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ink2_gqa_attn_g1_q8_decode(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_g1_q8_decode_body<false, false>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc64);
}

extern "C" __global__ __launch_bounds__(256, 4) void ink2_gqa_attn_g1_q8_16_2t_decode(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc16) {
    pdl_wait();
    gqa_attn_g1_q8_decode_body<false, true>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc16);
}

extern "C" __global__ __launch_bounds__(256, 4) void ink2_gqa_attn_g1_q8_decode_i8(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_g1_q8_decode_body<true>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc64);
}

// 1-Row/CTA Wave-Spread Controller Down (`Grid: (64, n_ctrls)`, `Block: 256`, `<= 32` regs):
// Spreads `n_ctrls = 1` across `64` SMs (`4x` vs `(16, 1)`) and `n_ctrls = 3` across `192` CTAs,
// hoisting all `3` `uint4` weight loads per thread before `pdl_wait()` with exact `0-ULP` parity.
extern "C" __global__ __launch_bounds__(256, 6) void ink2_ctrl_down_r1_256_fast(
    const float* __restrict__ cur_base,       // [n_ctrls, D]
    const float* __restrict__ msg_base,       // [n_ctrls, D]
    const float* __restrict__ inv_cur,        // [n_ctrls]
    const float* __restrict__ inv_msg,        // [n_ctrls]
    const uint4* __restrict__ down_bf16_u128, // [n_ctrls, 64, 576]
    float* __restrict__ g_out_base) {         // [n_ctrls, 64]
    __shared__ float partial[8];

    const int row = blockIdx.x;   // 0..63
    const int c_idx = blockIdx.y; // 0..n_ctrls-1
    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint4* w_row = down_bf16_u128 + (static_cast<size_t>(c_idx) * 64u + row) * 576u;
    const uint4 w0 = w_row[tid];
    const uint4 w1 = w_row[tid + 256];
    const bool has_tail = (tid < 64);
    const uint4 w2 = has_tail ? w_row[tid + 512] : make_uint4(0u, 0u, 0u, 0u);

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

    float dot = 0.0f;
    auto accum_one = [&](int c8, const uint4& w_step) {
        const int base = c8 * 8;
        const float* src = (base < kD) ? (cur + base) : (msg + (base - kD));
        const float k_scale = (base < kD) ? ka : kb;
        uint32_t wu[4] = {w_step.x, w_step.y, w_step.z, w_step.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a0 = bf16_to_f32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
            float a1 = bf16_to_f32(static_cast<uint16_t>(wu[p] >> 16));
            float pair_dot = __fmaf_rn(a0, src[p * 2], __fmul_rn(a1, src[p * 2 + 1]));
            dot = __fmaf_rn(pair_dot, k_scale, dot);
        }
    };
    accum_one(tid, w0);
    accum_one(tid + 256, w1);
    if (has_tail) {
        accum_one(tid + 512, w2);
    }

    float s = warp_sum(dot);
    if (lane == 0) partial[warp_id] = s;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? partial[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) g_out_base[c_idx * 64 + row] = v;
    }
}

// Fused Post-`wo` `short_conv4_save` + `depth_mix` + `rmsnorm_d` + `quant_q8_16` (`Grid: (1, 1)`, `Block: 256`):
// Eliminates `24` Pass-0 `ink2_short_conv4_save` launches/tok (`0-ULP` exact) and triggers router GEMV early!
extern "C" __global__ void ink2_sc_save_depth_mix_rmsnorm_d_quant_q8_16(
    const float* __restrict__ wo_out,              // [D]
    const float4* __restrict__ w_conv4,            // [D]
    float* __restrict__ hist3,                     // [D * 3]
    float* __restrict__ cur_inout,                 // [D]
    float* __restrict__ save_prev_out,             // nullable (`is_block_start`: `d_blocks[n_blocks - 1]`)
    int32_t do_res_add,
    const float* __restrict__ blocks_buf,          // [max_blocks, D]
    int32_t n_blocks,                              // already incremented if `save_prev_out != nullptr`
    const float* __restrict__ query,               // [D]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [D / 2]
    float* __restrict__ out_normed,                // [D]
    int32_t do_q8_16,
    uint32_t* __restrict__ out_q8_u32,             // [D / 4]
    float* __restrict__ out_sc16) {                // [D / 16]
    __shared__ float smem_x[kD];
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];
    __shared__ float smem_red[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + 1;
    const float inv_sqrt_d = 0.020833333333333332f;

    float q_reg[9];
    float4 wc_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int c = tid + t * 256;
        q_reg[t] = query[c];
        wc_reg[t] = w_conv4[c];
    }
    uint32_t gw_reg[5];
    #pragma unroll
    for (int t = 0; t < 4; ++t) gw_reg[t] = gamma_bf16_pairs[tid + t * 256];
    gw_reg[4] = (tid < 128) ? gamma_bf16_pairs[tid + 1024] : 0u;

    pdl_wait();
    pdl_trigger();
    wo_out = pdl_in(wo_out);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);
    blocks_buf = pdl_in(blocks_buf);

    float old_cur_reg[9];
    float new_cur_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int c = tid + t * 256;
        const float prev_c = cur_inout[c];
        old_cur_reg[t] = prev_c;
        if (save_prev_out != nullptr) {
            save_prev_out[c] = prev_c;
        }
        const float x = wo_out[c];
        float* h = hist3 + c * 3;
        const float h0 = h[0], h1 = h[1], h2 = h[2];
        h[0] = h1;
        h[1] = h2;
        h[2] = x;
        const float res = do_res_add ? prev_c : 0.0f;
        const float y = eval_conv4_step(wc_reg[t], h0, h1, h2, x, 0, make_float4(0.0f, 0.0f, 0.0f, 0.0f), do_res_add, res);
        cur_inout[c] = y;
        new_cur_reg[t] = y;
    }

    const int saved_slot = (save_prev_out != nullptr) ? (n_blocks - 1) : -1;
    float st_reg[6][9];
    #pragma unroll 6
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            const bool is_cur = (s == n_blocks);
            const bool is_saved = (s == saved_slot);
            const float* st = (!is_cur && !is_saved)
                ? (blocks_buf + static_cast<size_t>(s) * kD)
                : nullptr;
            #pragma unroll 9
            for (int t = 0; t < 9; ++t) {
                st_reg[s][t] = is_cur ? new_cur_reg[t] : (is_saved ? old_cur_reg[t] : st[tid + t * 256]);
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            float sq = 0.0f, dq = 0.0f;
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

    float mix_reg[9];
    float sq_norm = 0.0f;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            if (s < total_states) {
                acc = __fmaf_rn(smem_probs[s], st_reg[s][t], acc);
            }
        }
        mix_reg[t] = acc;
        sq_norm = __fmaf_rn(acc, acc, sq_norm);
    }
    sq_norm = warp_sum(sq_norm);
    if (lane == 0) smem_red[warp_id] = sq_norm;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];

    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        smem_x[tid + t * 256] = mix_reg[t];
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int idx = tid + t * 256;
        if (idx < kD / 2) {
            uint32_t gw = gw_reg[t];
            float y0 = __fmul_rn(__fmul_rn(smem_x[idx * 2], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            float y1 = __fmul_rn(__fmul_rn(smem_x[idx * 2 + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            out_normed[idx * 2] = y0;
            out_normed[idx * 2 + 1] = y1;
            if (do_q8_16) {
                smem_x[idx * 2] = y0;
                smem_x[idx * 2 + 1] = y1;
            }
        }
    }
    if (!do_q8_16) return;
    __syncthreads();

    const int hw = tid >> 4;
    const int lane16 = tid & 15;
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int blk16 = hw + it * 16;
        float v = smem_x[blk16 * 16 + lane16];
        float amax = fabsf(v);
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 16));
        }
        float sc = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
        int qv = __float2int_rn(v * inv);
        if (qv < -127) qv = -127;
        if (qv > 127) qv = 127;
        uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv)));
        uint32_t p4 = qb
            | (__shfl_sync(0xFFFFFFFFu, qb, lane16 + 1, 16) << 8)
            | (__shfl_sync(0xFFFFFFFFu, qb, lane16 + 2, 16) << 16)
            | (__shfl_sync(0xFFFFFFFFu, qb, lane16 + 3, 16) << 24);
        if ((lane16 & 3) == 0) {
            out_q8_u32[blk16 * 4 + (lane16 >> 2)] = p4;
        }
        if (lane16 == 0) {
            out_sc16[blk16] = sc;
        }
    }
}

// Fused Post-`wo` `short_conv4_save` + `depth_mix_inv` (`Grid: (1, 1)`, `Block: 256`):
// Eliminates `24` Pass-1&2 `ink2_short_conv4_save` launches/tok (`0-ULP` exact) and triggers `ctrl_down` early!
extern "C" __global__ void ink2_sc_save_depth_mix_inv(
    const float* __restrict__ wo_out,    // [D]
    const float4* __restrict__ w_conv4,  // [D]
    float* __restrict__ hist3,           // [D * 3]
    float* __restrict__ cur_inout,       // [D]
    float* __restrict__ save_prev_out,   // nullable (`is_block_start`: `d_blocks[n_blocks - 1]`)
    int32_t do_res_add,
    const float* __restrict__ blocks_buf,// [max_blocks, D]
    int32_t n_blocks,
    const float* __restrict__ query,     // [D]
    float* __restrict__ out_mixed,       // [D]
    float* __restrict__ out_inv) {       // [1]
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + 1;
    const float inv_sqrt_d = 0.020833333333333332f;

    float q_reg[9];
    float4 wc_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int c = tid + t * 256;
        q_reg[t] = query[c];
        wc_reg[t] = w_conv4[c];
    }

    pdl_wait();
    pdl_trigger();
    wo_out = pdl_in(wo_out);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);
    blocks_buf = pdl_in(blocks_buf);

    float old_cur_reg[9];
    float new_cur_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int c = tid + t * 256;
        const float prev_c = cur_inout[c];
        old_cur_reg[t] = prev_c;
        if (save_prev_out != nullptr) {
            save_prev_out[c] = prev_c;
        }
        const float x = wo_out[c];
        float* h = hist3 + c * 3;
        const float h0 = h[0], h1 = h[1], h2 = h[2];
        h[0] = h1;
        h[1] = h2;
        h[2] = x;
        const float res = do_res_add ? prev_c : 0.0f;
        const float y = eval_conv4_step(wc_reg[t], h0, h1, h2, x, 0, make_float4(0.0f, 0.0f, 0.0f, 0.0f), do_res_add, res);
        cur_inout[c] = y;
        new_cur_reg[t] = y;
    }

    const int saved_slot = (save_prev_out != nullptr) ? (n_blocks - 1) : -1;
    float st_reg[6][9];
    #pragma unroll 6
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            const bool is_cur = (s == n_blocks);
            const bool is_saved = (s == saved_slot);
            const float* st = (!is_cur && !is_saved)
                ? (blocks_buf + static_cast<size_t>(s) * kD)
                : nullptr;
            #pragma unroll 9
            for (int t = 0; t < 9; ++t) {
                st_reg[s][t] = is_cur ? new_cur_reg[t] : (is_saved ? old_cur_reg[t] : st[tid + t * 256]);
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < total_states) {
            float sq = 0.0f, dq = 0.0f;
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
        out_mixed[i] = acc;
        sq_out = __fmaf_rn(acc, acc, sq_out);
    }
    sq_out = warp_sum(sq_out);
    if (lane == 0) smem_sq[0][warp_id] = sq_out;
    __syncthreads();
    if (warp_id == 0) {
        float sa = (lane < 8) ? smem_sq[0][lane] : 0.0f;
        sa = warp_sum(sa);
        if (lane == 0) {
            out_inv[0] = ptx_rsqrt(sa * (1.0f / static_cast<float>(kD)) + 1e-6f);
        }
    }
}

// Single-Launch Retirement-Counter Split-KV + 6-Warp `Q8_64` Epilogue (`Grid: (8 * B, G)`, `Block: 256`):
// Eliminates `48` `ink2_gqa_attn_combine_q8_dyn` launches/step across BOTH Solo Decode (`B=1`) and
// Speculative Verify (`B<=8`, `0..128K`), keeps `G`-way KV parallelism (`<= 8` KV steps/warp at short ctx),
// and fires `pdl_trigger()` at entry so `wo` (`288` CTAs) overlaps 100% with attention (`0-ULP` exact)!
template <bool kInt8, bool kQ8_16_2t = false, bool kUseSlotBias = false>
__device__ __forceinline__ void gqa_attn_split_fused_q8_dec_impl(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 8, 128]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 8, 128]
    const float* __restrict__ k_scale,          // nullable
    const float* __restrict__ v_scale,          // nullable
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    float* part_ml,                             // [B, 24, G, 2]
    float* part_o,                              // [B, 24, G, 128]
    uint32_t* done_cnt,                         // [B * 8] zeroed retirement counters
    uint32_t* __restrict__ out_q8_u32,          // [B, 768]
    float* __restrict__ out_sc64,               // [B, 48]
    const float* __restrict__ slot_bias = nullptr) {
    constexpr int kChunk = leansonic::verified::kInk2Chunk64_1520;
    __shared__ float smem_q[3][kHd];
    __shared__ float smem_r[3][kRel];
    __shared__ float smem_m[8][3];
    __shared__ float smem_l[8][3];
    __shared__ int sm_is_last;
    union SplitFusedSmem {
        float rel[3][kChunk];
        float o[8][3][kHd];
    };
    __shared__ SplitFusedSmem sm_u;

    const int b = blockIdx.x >> 3;
    const int kvh = blockIdx.x & 7;
    const int g = blockIdx.y;
    const int G = gridDim.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Caller wrapper already executed `pdl_wait()` on entry!
    pdl_trigger();
    pos_ptr = pdl_in(pos_ptr);
    qrgs_base = pdl_in(qrgs_base);
    k_cache_fp16 = pdl_in(k_cache_fp16);
    v_cache_fp16 = pdl_in(v_cache_fp16);
    k_scale = pdl_in(k_scale);
    v_scale = pdl_in(v_scale);

    const int pos = (*pos_ptr) + b;
    const int n = pos + 1;
    const int first = is_global ? 0 : ((n > kExtent) ? (n - kExtent) : 0);
    const int total = n - first;
    const int n_chunks = (total + kChunk - 1) / kChunk;
    const int active_g = (n_chunks > 1) ? ((n_chunks < G) ? n_chunks : G) : 1;
    if (g >= active_g) {
        return;
    }

    const float* qrgs = qrgs_base + static_cast<size_t>(b) * qrgs_stride;
    const float* q_buf = qrgs;
    const float* r_buf = qrgs + 3072;
    const float* gate_buf = qrgs + 3456;
    const float* sinks_buf = qrgs + 6528;

    for (int i = tid; i < 3 * kHd; i += 256) {
        smem_q[i / kHd][i % kHd] = q_buf[(kvh * 3) * kHd + i];
    }
    if (tid < 3 * kRel) {
        smem_r[tid / kRel][tid % kRel] = r_buf[(kvh * 3) * kRel + tid];
    }
    __syncthreads();

    float qa[3][4];
    float m_w[3], l_w[3], o[3][4];
    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qa[hh][k] = smem_q[hh][lane * 4 + k];
            o[hh][k] = 0.0f;
        }
        const bool own_sink = (g == 0 && warp_id == 0);
        m_w[hh] = own_sink ? sinks_buf[kvh * 3 + hh] : -1e30f;
        l_w[hh] = own_sink ? 1.0f : 0.0f;
    }
    const float scale = 0.08838834764831845f;
    const int ring_off = is_global ? 0 : (first - first % kv_cap);
    auto ring_row = [&](int key) {
        const int r = key - ring_off;
        return r < kv_cap ? r : r - kv_cap;
    };

    for (int c = g; c < n_chunks; c += G) {
        const int j0 = first + c * kChunk;
        if (tid < 3 * kChunk) {
            const int hh = tid / kChunk;
            const int jj = tid % kChunk;
            const int j = j0 + jj;
            const int d = pos - j;
            float acc = 0.0f;
            if (j < n && d < kExtent) {
                const int pair_d = d >> 1;
                const int hi = d & 1;
                #pragma unroll
                for (int i = 0; i < kRel; ++i) {
                    uint32_t p = rel_proj_bf16[i * 512 + pair_d];
                    acc += smem_r[hh][i] * bf16_to_f32(static_cast<uint16_t>(hi ? (p >> 16) : (p & 0xFFFFu)));
                }
            }
            if constexpr (kUseSlotBias) {
                if (j < n) {
                    acc += __ldg(&slot_bias[static_cast<size_t>(j) * 8u + kvh]);
                }
            }
            sm_u.rel[hh][jj] = acc;
        }
        __syncthreads();

        if constexpr (kInt8) {
            int jj = warp_id;
            int j = j0 + jj;
            uint32_t wk = 0u, wv = 0u;
            float sk = 0.0f, sv = 0.0f;
            if (jj < kChunk && j < n) {
                kv_raw_i8(k_cache_fp16, k_scale, ring_row(j), kvh, lane, wk, sk);
                kv_raw_i8(v_cache_fp16, v_scale, ring_row(j), kvh, lane, wv, sv);
            }
            while (jj < kChunk && j < n) {
                const int jn = jj + 8;
                const int jnx = j0 + jn;
                uint32_t nwk = 0u, nwv = 0u;
                float nsk = 0.0f, nsv = 0.0f;
                if (jn < kChunk && jnx < n) {
                    kv_raw_i8(k_cache_fp16, k_scale, ring_row(jnx), kvh, lane, nwk, nsk);
                    kv_raw_i8(v_cache_fp16, v_scale, ring_row(jnx), kvh, lane, nwv, nsv);
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                kv_dequant_i8(wk, sk, k0, k1, k2, k3);
                kv_dequant_i8(wv, sv, v0, v1, v2, v3);
                float dots[3];
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    dots[hh] = __fmaf_rn(
                        qa[hh][3],
                        k3,
                        __fmaf_rn(qa[hh][2], k2, __fmaf_rn(qa[hh][1], k1, __fmul_rn(qa[hh][0], k0))));
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    #pragma unroll
                    for (int hh = 0; hh < 3; ++hh) {
                        dots[hh] = __fadd_rn(dots[hh], __shfl_xor_sync(0xFFFFFFFFu, dots[hh], mask));
                    }
                }
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    float dot = __fmul_rn(dots[hh], scale);
                    if (kUseSlotBias || pos - j < kExtent) dot = __fadd_rn(dot, sm_u.rel[hh][jj]);
                    const float m_new = (dot > m_w[hh]) ? dot : m_w[hh];
                    const float alpha = ptx_exp(m_w[hh] - m_new);
                    const float p = ptx_exp(dot - m_new);
                    l_w[hh] = __fmaf_rn(l_w[hh], alpha, p);
                    m_w[hh] = m_new;
                    o[hh][0] = __fmaf_rn(o[hh][0], alpha, __fmul_rn(p, v0));
                    o[hh][1] = __fmaf_rn(o[hh][1], alpha, __fmul_rn(p, v1));
                    o[hh][2] = __fmaf_rn(o[hh][2], alpha, __fmul_rn(p, v2));
                    o[hh][3] = __fmaf_rn(o[hh][3], alpha, __fmul_rn(p, v3));
                }
                wk = nwk; wv = nwv; sk = nsk; sv = nsv;
                jj = jn;
                j = jnx;
            }
        } else {
            // Keys in pairs (`jj`, `jj + 8`): both dot products and their independent 5-stage
            // shuffle trees execute concurrently before the two sequential online-softmax updates,
            // overlapping shuffle latency + next-pair KV loads while preserving exact `0-ULP` order!
            auto dots3 = [&](uint64_t wk_v, float (&dots)[3]) {
                float k0, k1, k2, k3;
                kv_unpack_f16(wk_v, k0, k1, k2, k3);
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    dots[hh] = __fmaf_rn(
                        qa[hh][3],
                        k3,
                        __fmaf_rn(qa[hh][2], k2, __fmaf_rn(qa[hh][1], k1, __fmul_rn(qa[hh][0], k0))));
                }
            };
            auto update = [&](const float (&dots)[3], uint64_t wv_v, int jj_u, int j_u) {
                float v0, v1, v2, v3;
                kv_unpack_f16(wv_v, v0, v1, v2, v3);
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    float dot = __fmul_rn(dots[hh], scale);
                    if (kUseSlotBias || pos - j_u < kExtent) dot = __fadd_rn(dot, sm_u.rel[hh][jj_u]);
                    const float m_new = (dot > m_w[hh]) ? dot : m_w[hh];
                    const float alpha = ptx_exp(m_w[hh] - m_new);
                    const float p = ptx_exp(dot - m_new);
                    l_w[hh] = __fmaf_rn(l_w[hh], alpha, p);
                    m_w[hh] = m_new;
                    o[hh][0] = __fmaf_rn(o[hh][0], alpha, __fmul_rn(p, v0));
                    o[hh][1] = __fmaf_rn(o[hh][1], alpha, __fmul_rn(p, v1));
                    o[hh][2] = __fmaf_rn(o[hh][2], alpha, __fmul_rn(p, v2));
                    o[hh][3] = __fmaf_rn(o[hh][3], alpha, __fmul_rn(p, v3));
                }
            };
            constexpr int kGroup = leansonic::verified::kInk2Group2_1520;
            int jj = warp_id;
            int j = j0 + jj;
            uint64_t wk[kGroup], wv[kGroup];
            #pragma unroll
            for (int u = 0; u < kGroup; ++u) {
                wk[u] = 0u;
                wv[u] = 0u;
                if (jj + 8 * u < kChunk && j + 8 * u < n) {
                    wk[u] = kv_raw_f16(k_cache_fp16, ring_row(j + 8 * u), kvh, lane);
                    wv[u] = kv_raw_f16(v_cache_fp16, ring_row(j + 8 * u), kvh, lane);
                }
            }
            while (jj < kChunk && j < n) {
                const int jn = jj + 8 * kGroup;
                const int jnx = j0 + jn;
                uint64_t nwk[kGroup], nwv[kGroup];
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    nwk[u] = 0u;
                    nwv[u] = 0u;
                    if (jn + 8 * u < kChunk && jnx + 8 * u < n) {
                        nwk[u] = kv_raw_f16(k_cache_fp16, ring_row(jnx + 8 * u), kvh, lane);
                        nwv[u] = kv_raw_f16(v_cache_fp16, ring_row(jnx + 8 * u), kvh, lane);
                    }
                }
                float dk[kGroup][3];
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) dots3(wk[u], dk[u]);
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    #pragma unroll
                    for (int u = 0; u < kGroup; ++u) {
                        #pragma unroll
                        for (int hh = 0; hh < 3; ++hh) {
                            dk[u][hh] += __shfl_xor_sync(0xFFFFFFFFu, dk[u][hh], mask);
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    if (jj + 8 * u < kChunk && j + 8 * u < n) update(dk[u], wv[u], jj + 8 * u, j + 8 * u);
                }
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    wk[u] = nwk[u];
                    wv[u] = nwv[u];
                }
                jj = jn;
                j = jnx;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        if (lane == 0) {
            smem_m[warp_id][hh] = m_w[hh];
            smem_l[warp_id][hh] = l_w[hh];
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sm_u.o[warp_id][hh][lane * 4 + k] = o[hh][k];
        }
    }
    __syncthreads();

    if (active_g == 1) {
        if (warp_id < 6) {
            const int blk = warp_id;
            const int hh = blk >> 1;
            const int h = kvh * 3 + hh;
            const int d0 = (blk & 1) * 64 + lane * 2;
            const int d1 = d0 + 1;

            float m0 = smem_m[0][hh];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                m0 = fmaxf(m0, smem_m[w][hh]);
            }
            float l0 = 0.0f, s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float sw = ptx_exp(smem_m[w][hh] - m0);
                l0 += smem_l[w][hh] * sw;
                s0 += sm_u.o[w][hh][d0] * sw;
                s1 += sm_u.o[w][hh][d1] * sw;
            }
            const float m_max = fmaxf(-1e30f, m0);
            const float sc = ptx_exp(m0 - m_max);
            const float denom = l0 * sc;
            const float sum0 = s0 * sc;
            const float sum1 = s1 * sc;
            const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
            const float y0 = (sum0 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d0]);
            const float y1 = (sum1 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d1]);

            const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
            if constexpr (kQ8_16_2t) {
                quant_warp64_q8_16_2t(
                    y0,
                    y1,
                    lane,
                    out_blk,
                    768u,
                    out_q8_u32 + static_cast<size_t>(b) * 1536u,
                    out_sc64 + static_cast<size_t>(b) * 384u);
            } else {
                float amax = fmaxf(fabsf(y0), fabsf(y1));
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
                }
                const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
                int q0 = __float2int_rn(y0 * qinv);
                int q1 = __float2int_rn(y1 * qinv);
                if (q0 < -127) q0 = -127;
                if (q0 > 127) q0 = 127;
                if (q1 < -127) q1 = -127;
                if (q1 > 127) q1 = 127;
                const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
                if ((lane & 1) == 0) {
                    out_q8_u32[static_cast<size_t>(b) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
                }
                if (lane == 0) {
                    out_sc64[static_cast<size_t>(b) * 48u + out_blk] = amax * (1.0f / 127.0f);
                }
            }
        }
        return;
    }

    for (int i = tid; i < 3 * kHd; i += 256) {
        const int hh = i / kHd;
        const int dd = i % kHd;
        float m_max = smem_m[0][hh];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            m_max = fmaxf(m_max, smem_m[w][hh]);
        }
        float denom = 0.0f;
        float sum_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float s = ptx_exp(smem_m[w][hh] - m_max);
            denom += smem_l[w][hh] * s;
            sum_d += sm_u.o[w][hh][dd] * s;
        }
        const int h = kvh * 3 + hh;
        const size_t bh = static_cast<size_t>(b) * 24u + h;
        part_o[(bh * G + g) * kHd + dd] = sum_d;
        if (dd == 0) {
            part_ml[(bh * G + g) * 2] = m_max;
            part_ml[(bh * G + g) * 2 + 1] = denom;
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        const int slot = b * 8 + kvh;
        const uint32_t prev = atomicAdd(&done_cnt[slot], 1u);
        if (prev + 1u == static_cast<uint32_t>(active_g)) {
            atomicExch(&done_cnt[slot], 0u);
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) {
        return;
    }

    part_ml = pdl_in_mut(part_ml);
    part_o = pdl_in_mut(part_o);
    if (warp_id < 6) {
        const int blk = warp_id;
        const int hh = blk >> 1;
        const int h = kvh * 3 + hh;
        const size_t bh = static_cast<size_t>(b) * 24u + h;
        const int d0 = (blk & 1) * 64 + lane * 2;
        const int d1 = d0 + 1;

        float m_max = -1e30f;
        for (int gg = 0; gg < active_g; ++gg) {
            m_max = fmaxf(m_max, part_ml[(bh * G + gg) * 2]);
        }
        float denom = 0.0f;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int gg = 0; gg < active_g; ++gg) {
            const float s = ptx_exp(part_ml[(bh * G + gg) * 2] - m_max);
            denom += part_ml[(bh * G + gg) * 2 + 1] * s;
            sum0 += part_o[(bh * G + gg) * kHd + d0] * s;
            sum1 += part_o[(bh * G + gg) * kHd + d1] * s;
        }
        const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
        const float y0 = (sum0 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d0]);
        const float y1 = (sum1 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d1]);

        const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
        if constexpr (kQ8_16_2t) {
            quant_warp64_q8_16_2t(
                y0,
                y1,
                lane,
                out_blk,
                768u,
                out_q8_u32 + static_cast<size_t>(b) * 1536u,
                out_sc64 + static_cast<size_t>(b) * 384u);
        } else {
            float amax = fmaxf(fabsf(y0), fabsf(y1));
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
            }
            const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            int q0 = __float2int_rn(y0 * qinv);
            int q1 = __float2int_rn(y1 * qinv);
            if (q0 < -127) q0 = -127;
            if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127;
            if (q1 > 127) q1 = 127;
            const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
            if ((lane & 1) == 0) {
                out_q8_u32[static_cast<size_t>(b) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
            }
            if (lane == 0) {
                out_sc64[static_cast<size_t>(b) * 48u + out_blk] = amax * (1.0f / 127.0f);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void ink2_gqa_attn_split_fused_q8_dec(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_split_fused_q8_dec_impl<false, false>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc64);
}

extern "C" __global__ __launch_bounds__(256, 3) void ink2_gqa_attn_split_fused_q8_16_2t_dec(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc16) {
    pdl_wait();
    gqa_attn_split_fused_q8_dec_impl<false, true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc16);
}

extern "C" __global__ __launch_bounds__(256, 4) void ink2_gqa_attn_split_fused_q8_dec_i8(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_split_fused_q8_dec_impl<true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc64);
}

// Multi-Row Shared-KV Speculative Verify Global GQA (`Grid: (8 * ceil(B / 2), G)`, `Block: 256`, `3 CTAs/SM`, Issue #325):
// Each 8-warp CTA processes `kRowsPerCta = 2` verify rows (`6` `(b, hh)` query heads) at `3 CTAs/SM` (`24` warps/SM,
// `<= 80` regs, `15,952 B` user SMEM -> `50,928 B <= 65,536 B`, full `64 KiB` L1 preserved), streaming `kGroup = 2`
// KV pairs into registers (`0` inner-loop barriers on far chunks) and collapsing `12` scalar `ptx_exp` (`MUFU.EX2`)
// calls per key into `1` warp-lane-parallel `MUFU.EX2` (`12x` SFU reduction, `0-ULP` bitwise parity with solo decode)!
template <bool kInt8, bool kQ8_16_2t = false, int kRowsPerCta = 4>
__device__ __forceinline__ void gqa_attn_split_fused_q8_verify_impl(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 8, 128]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 8, 128]
    const float* __restrict__ k_scale,          // nullable
    const float* __restrict__ v_scale,          // nullable
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    int32_t b_len,
    float* part_ml,                             // [B, 24, G, 2]
    float* part_o,                              // [B, 24, G, 128]
    uint32_t* done_cnt,                         // [B * 8] zeroed retirement counters
    uint32_t* __restrict__ out_q8_u32,          // [B, 768] or [B, 1536]
    float* __restrict__ out_sc64) {             // [B, 48] or [B, 384]
    constexpr int kChunk = leansonic::verified::kInk2Chunk64_1520;
    __shared__ float smem_q[kRowsPerCta][3][kHd];
    __shared__ float smem_r[kRowsPerCta][3][kRel];
    __shared__ float smem_m[8][3];
    __shared__ float smem_l[8][3];
    __shared__ int sm_is_last;
    union VerifyAttnSmem {
        float rel[kRowsPerCta][3][kChunk];
        float o[8][3][kHd];
    };
    __shared__ VerifyAttnSmem sm_u;

    const int b_base = (blockIdx.x >> 3) * kRowsPerCta;
    const int kvh = blockIdx.x & 7;
    const int g = blockIdx.y;
    const int G = gridDim.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_trigger();
    pos_ptr = pdl_in(pos_ptr);
    qrgs_base = pdl_in(qrgs_base);
    k_cache_fp16 = pdl_in(k_cache_fp16);
    v_cache_fp16 = pdl_in(v_cache_fp16);
    k_scale = pdl_in(k_scale);
    v_scale = pdl_in(v_scale);

    const int b_sub = ((b_len - b_base) < kRowsPerCta) ? (b_len - b_base) : kRowsPerCta;
    if (b_sub <= 0) {
        return;
    }
    (void)is_global;
    const int base_pos = (*pos_ptr) + b_base;
    const int max_n = base_pos + b_sub;
    const int n_chunks_max = (max_n + kChunk - 1) / kChunk;
    const int active_g_max = (n_chunks_max > 1) ? ((n_chunks_max < G) ? n_chunks_max : G) : 1;
    if (g >= active_g_max) {
        return;
    }

    for (int bb = 0; bb < b_sub; ++bb) {
        const float* qrgs = qrgs_base + static_cast<size_t>(b_base + bb) * qrgs_stride;
        const float* q_buf = qrgs;
        const float* r_buf = qrgs + 3072;
        for (int i = tid; i < 3 * kHd; i += 256) {
            smem_q[bb][i / kHd][i % kHd] = q_buf[(kvh * 3) * kHd + i];
        }
        if (tid < 3 * kRel) {
            smem_r[bb][tid / kRel][tid % kRel] = r_buf[(kvh * 3) * kRel + tid];
        }
    }
    __syncthreads();

    float o[kRowsPerCta][3][4];
    float m_w[kRowsPerCta][3];
    float l_w[kRowsPerCta][3];
    #pragma unroll
    for (int bb = 0; bb < kRowsPerCta; ++bb) {
        const float* sinks_bb = (bb < b_sub)
            ? (qrgs_base + static_cast<size_t>(b_base + bb) * qrgs_stride + 6528)
            : nullptr;
        const bool own_sink = (bb < b_sub && g == 0 && warp_id == 0);
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            m_w[bb][hh] = own_sink ? sinks_bb[kvh * 3 + hh] : -1e30f;
            l_w[bb][hh] = own_sink ? 1.0f : 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                o[bb][hh][k] = 0.0f;
            }
        }
    }

    const float scale = 0.08838834764831845f;
    auto ring_row = [&](int key) {
        return key < kv_cap ? key : key - kv_cap;
    };

    for (int c = g; c < n_chunks_max; c += G) {
        const int j0 = c * kChunk;
        const bool has_rel = (base_pos - (j0 + (kChunk - 1)) < kExtent);
        if (has_rel) {
            const int total_rel = b_sub * 3 * kChunk;
            for (int idx = tid; idx < total_rel; idx += 256) {
                const int jj = idx & 63;
                const int bh = idx >> 6;
                const int bb = bh / 3;
                const int hh = bh - bb * 3;
                const int j = j0 + jj;
                const int pos_b = base_pos + bb;
                const int d = pos_b - j;
                float acc = 0.0f;
                if (j <= pos_b && d < kExtent) {
                    const int pair_d = d >> 1;
                    const int hi = d & 1;
                    #pragma unroll
                    for (int i = 0; i < kRel; ++i) {
                        uint32_t p = rel_proj_bf16[i * 512 + pair_d];
                        acc += smem_r[bb][hh][i] * bf16_to_f32(static_cast<uint16_t>(hi ? (p >> 16) : (p & 0xFFFFu)));
                    }
                }
                sm_u.rel[bb][hh][jj] = acc;
            }
            __syncthreads();
        }

        auto kv_raw_f16_cg = [&](const uint16_t* cache, int row) -> uint64_t {
            const uint64_t* p = reinterpret_cast<const uint64_t*>(
                cache + static_cast<size_t>(row) * 1024u + kvh * 128) + lane;
            uint64_t v;
            asm volatile("ld.global.cg.b64 %0, [%1];" : "=l"(v) : "l"(p));
            return v;
        };
        auto kv_raw_i8_cg = [&](const uint16_t* cache, const float* sc_buf, int row, uint32_t& w, float& sc) {
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const int8_t*>(cache) + static_cast<size_t>(row) * 1024u + kvh * 128) + lane;
            asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(w) : "l"(pw));
            sc = sc_buf[static_cast<size_t>(row) * 8u + kvh];
        };

        constexpr int kGroup = leansonic::verified::kInk2Group2_1520;
        int jj = warp_id;
        int j = j0 + jj;
        if constexpr (kInt8) {
            uint32_t wk[kGroup], wv[kGroup];
            float sk[kGroup], sv[kGroup];
            #pragma unroll
            for (int u = 0; u < kGroup; ++u) {
                wk[u] = 0u;
                wv[u] = 0u;
                sk[u] = 0.0f;
                sv[u] = 0.0f;
                if (jj + 8 * u < kChunk && j + 8 * u < max_n) {
                    const int row = ring_row(j + 8 * u);
                    kv_raw_i8_cg(k_cache_fp16, k_scale, row, wk[u], sk[u]);
                    kv_raw_i8_cg(v_cache_fp16, v_scale, row, wv[u], sv[u]);
                }
            }
            while (jj < kChunk && j < max_n) {
                const int jn = jj + 8 * kGroup;
                const int jnx = j0 + jn;
                uint32_t nwk[kGroup], nwv[kGroup];
                float nsk[kGroup], nsv[kGroup];
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    nwk[u] = 0u;
                    nwv[u] = 0u;
                    nsk[u] = 0.0f;
                    nsv[u] = 0.0f;
                    if (jn + 8 * u < kChunk && jnx + 8 * u < max_n) {
                        const int row = ring_row(jnx + 8 * u);
                        kv_raw_i8_cg(k_cache_fp16, k_scale, row, nwk[u], nsk[u]);
                        kv_raw_i8_cg(v_cache_fp16, v_scale, row, nwv[u], nsv[u]);
                    }
                }
                float k0[kGroup], k1[kGroup], k2[kGroup], k3[kGroup];
                float v0[kGroup], v1[kGroup], v2[kGroup], v3[kGroup];
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    kv_dequant_i8(wk[u], sk[u], k0[u], k1[u], k2[u], k3[u]);
                    kv_dequant_i8(wv[u], sv[u], v0[u], v1[u], v2[u], v3[u]);
                }
                #pragma unroll
                for (int bb = 0; bb < kRowsPerCta; ++bb) {
                    const int pos_b = base_pos + bb;
                    if (bb < b_sub && j <= pos_b) {
                        float dk[kGroup][3];
                        #pragma unroll
                        for (int hh = 0; hh < 3; ++hh) {
                            const float4 qv = reinterpret_cast<const float4*>(smem_q[bb][hh])[lane];
                            #pragma unroll
                            for (int u = 0; u < kGroup; ++u) {
                                dk[u][hh] = __fmaf_rn(
                                    qv.w,
                                    k3[u],
                                    __fmaf_rn(qv.z, k2[u], __fmaf_rn(qv.y, k1[u], __fmul_rn(qv.x, k0[u]))));
                            }
                        }
                        #pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) {
                            #pragma unroll
                            for (int u = 0; u < kGroup; ++u) {
                                #pragma unroll
                                for (int hh = 0; hh < 3; ++hh) {
                                    dk[u][hh] = __fadd_rn(dk[u][hh], __shfl_xor_sync(0xFFFFFFFFu, dk[u][hh], mask));
                                }
                            }
                        }
                        #pragma unroll
                        for (int u = 0; u < kGroup; ++u) {
                            const int jj_u = jj + 8 * u;
                            const int j_u = j + 8 * u;
                            if (jj_u < kChunk && j_u <= pos_b) {
                                #pragma unroll
                                for (int hh = 0; hh < 3; ++hh) {
                                    float dot = __fmul_rn(dk[u][hh], scale);
                                    if (has_rel && (pos_b - j_u < kExtent)) {
                                        dot = __fadd_rn(dot, sm_u.rel[bb][hh][jj_u]);
                                    }
                                    const float m_new = (dot > m_w[bb][hh]) ? dot : m_w[bb][hh];
                                    const float alpha = ptx_exp(m_w[bb][hh] - m_new);
                                    const float p = ptx_exp(dot - m_new);
                                    l_w[bb][hh] = __fmaf_rn(l_w[bb][hh], alpha, p);
                                    m_w[bb][hh] = m_new;
                                    o[bb][hh][0] = __fmaf_rn(o[bb][hh][0], alpha, __fmul_rn(p, v0[u]));
                                    o[bb][hh][1] = __fmaf_rn(o[bb][hh][1], alpha, __fmul_rn(p, v1[u]));
                                    o[bb][hh][2] = __fmaf_rn(o[bb][hh][2], alpha, __fmul_rn(p, v2[u]));
                                    o[bb][hh][3] = __fmaf_rn(o[bb][hh][3], alpha, __fmul_rn(p, v3[u]));
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    wk[u] = nwk[u];
                    wv[u] = nwv[u];
                    sk[u] = nsk[u];
                    sv[u] = nsv[u];
                }
                jj = jn;
                j = jnx;
            }
        } else {
            uint64_t wk[kGroup], wv[kGroup];
            #pragma unroll
            for (int u = 0; u < kGroup; ++u) {
                wk[u] = 0u;
                wv[u] = 0u;
                if (jj + 8 * u < kChunk && j + 8 * u < max_n) {
                    const int row = ring_row(j + 8 * u);
                    wk[u] = kv_raw_f16_cg(k_cache_fp16, row);
                    wv[u] = kv_raw_f16_cg(v_cache_fp16, row);
                }
            }
            while (jj < kChunk && j < max_n) {
                const int jn = jj + 8 * kGroup;
                const int jnx = j0 + jn;
                uint64_t nwk[kGroup], nwv[kGroup];
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    nwk[u] = 0u;
                    nwv[u] = 0u;
                    if (jn + 8 * u < kChunk && jnx + 8 * u < max_n) {
                        const int row = ring_row(jnx + 8 * u);
                        nwk[u] = kv_raw_f16_cg(k_cache_fp16, row);
                        nwv[u] = kv_raw_f16_cg(v_cache_fp16, row);
                    }
                }
                float k0[kGroup], k1[kGroup], k2[kGroup], k3[kGroup];
                float v0[kGroup], v1[kGroup], v2[kGroup], v3[kGroup];
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    kv_unpack_f16(wk[u], k0[u], k1[u], k2[u], k3[u]);
                    kv_unpack_f16(wv[u], v0[u], v1[u], v2[u], v3[u]);
                }
                #pragma unroll
                for (int bb = 0; bb < kRowsPerCta; ++bb) {
                    const int pos_b = base_pos + bb;
                    if (bb < b_sub && j <= pos_b) {
                        float dk[kGroup][3];
                        #pragma unroll
                        for (int hh = 0; hh < 3; ++hh) {
                            const float4 qv = reinterpret_cast<const float4*>(smem_q[bb][hh])[lane];
                            #pragma unroll
                            for (int u = 0; u < kGroup; ++u) {
                                dk[u][hh] = __fmaf_rn(
                                    qv.w,
                                    k3[u],
                                    __fmaf_rn(qv.z, k2[u], __fmaf_rn(qv.y, k1[u], __fmul_rn(qv.x, k0[u]))));
                            }
                        }
                        #pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) {
                            #pragma unroll
                            for (int u = 0; u < kGroup; ++u) {
                                #pragma unroll
                                for (int hh = 0; hh < 3; ++hh) {
                                    dk[u][hh] = __fadd_rn(dk[u][hh], __shfl_xor_sync(0xFFFFFFFFu, dk[u][hh], mask));
                                }
                            }
                        }
                        #pragma unroll
                        for (int u = 0; u < kGroup; ++u) {
                            const int jj_u = jj + 8 * u;
                            const int j_u = j + 8 * u;
                            if (jj_u < kChunk && j_u <= pos_b) {
                                #pragma unroll
                                for (int hh = 0; hh < 3; ++hh) {
                                    float dot = __fmul_rn(dk[u][hh], scale);
                                    if (has_rel && (pos_b - j_u < kExtent)) {
                                        dot = __fadd_rn(dot, sm_u.rel[bb][hh][jj_u]);
                                    }
                                    const float m_new = (dot > m_w[bb][hh]) ? dot : m_w[bb][hh];
                                    const float alpha = ptx_exp(m_w[bb][hh] - m_new);
                                    const float p = ptx_exp(dot - m_new);
                                    l_w[bb][hh] = __fmaf_rn(l_w[bb][hh], alpha, p);
                                    m_w[bb][hh] = m_new;
                                    o[bb][hh][0] = __fmaf_rn(o[bb][hh][0], alpha, __fmul_rn(p, v0[u]));
                                    o[bb][hh][1] = __fmaf_rn(o[bb][hh][1], alpha, __fmul_rn(p, v1[u]));
                                    o[bb][hh][2] = __fmaf_rn(o[bb][hh][2], alpha, __fmul_rn(p, v2[u]));
                                    o[bb][hh][3] = __fmaf_rn(o[bb][hh][3], alpha, __fmul_rn(p, v3[u]));
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < kGroup; ++u) {
                    wk[u] = nwk[u];
                    wv[u] = nwv[u];
                }
                jj = jn;
                j = jnx;
            }
        }
        if (has_rel) {
            __syncthreads();
        }
    }

    #pragma unroll 1
    for (int bb_idx = 0; bb_idx < b_sub; ++bb_idx) {
        const int b = b_base + bb_idx;
        const int n_b = base_pos + bb_idx + 1;
        const int n_chunks_b = (n_b + kChunk - 1) / kChunk;
        const int active_g_b = (n_chunks_b > 1) ? ((n_chunks_b < G) ? n_chunks_b : G) : 1;
        if (g >= active_g_b) {
            continue;
        }
        const float* gate_buf = qrgs_base + static_cast<size_t>(b) * qrgs_stride + 3456;

        float o_cur[3][4];
        float m_cur[3] = {-1e30f, -1e30f, -1e30f};
        float l_cur[3] = {0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                o_cur[hh][k] = 0.0f;
            }
        }
        #pragma unroll
        for (int bb = 0; bb < kRowsPerCta; ++bb) {
            if (bb == bb_idx) {
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    m_cur[hh] = m_w[bb][hh];
                    l_cur[hh] = l_w[bb][hh];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        o_cur[hh][k] = o[bb][hh][k];
                    }
                }
            }
        }

        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            if (lane == 0) {
                smem_m[warp_id][hh] = m_cur[hh];
                smem_l[warp_id][hh] = l_cur[hh];
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sm_u.o[warp_id][hh][lane * 4 + k] = o_cur[hh][k];
            }
        }
        __syncthreads();

        if (active_g_b == 1) {
            if (warp_id < 6) {
                const int blk = warp_id;
                const int hh = blk >> 1;
                const int h = kvh * 3 + hh;
                const int d0 = (blk & 1) * 64 + lane * 2;
                const int d1 = d0 + 1;

                float m0 = smem_m[0][hh];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    m0 = fmaxf(m0, smem_m[w][hh]);
                }
                float l0 = 0.0f, s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float sw = ptx_exp(smem_m[w][hh] - m0);
                    l0 += smem_l[w][hh] * sw;
                    s0 += sm_u.o[w][hh][d0] * sw;
                    s1 += sm_u.o[w][hh][d1] * sw;
                }
                const float m_max = fmaxf(-1e30f, m0);
                const float sc = ptx_exp(m0 - m_max);
                const float denom = l0 * sc;
                const float sum0 = s0 * sc;
                const float sum1 = s1 * sc;
                const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
                const float y0 = (sum0 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d0]);
                const float y1 = (sum1 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d1]);

                const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
                if constexpr (kQ8_16_2t) {
                    quant_warp64_q8_16_2t(
                        y0,
                        y1,
                        lane,
                        out_blk,
                        768u,
                        out_q8_u32 + static_cast<size_t>(b) * 1536u,
                        out_sc64 + static_cast<size_t>(b) * 384u);
                } else {
                    float amax = fmaxf(fabsf(y0), fabsf(y1));
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
                    }
                    const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
                    int q0 = __float2int_rn(y0 * qinv);
                    int q1 = __float2int_rn(y1 * qinv);
                    if (q0 < -127) q0 = -127;
                    if (q0 > 127) q0 = 127;
                    if (q1 < -127) q1 = -127;
                    if (q1 > 127) q1 = 127;
                    const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                        | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                    const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
                    if ((lane & 1) == 0) {
                        out_q8_u32[static_cast<size_t>(b) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
                    }
                    if (lane == 0) {
                        out_sc64[static_cast<size_t>(b) * 48u + out_blk] = amax * (1.0f / 127.0f);
                    }
                }
            }
            __syncthreads();
            continue;
        }

        for (int i = tid; i < 3 * kHd; i += 256) {
            const int hh = i / kHd;
            const int dd = i % kHd;
            float m_max = smem_m[0][hh];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                m_max = fmaxf(m_max, smem_m[w][hh]);
            }
            float denom = 0.0f;
            float sum_d = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float s = ptx_exp(smem_m[w][hh] - m_max);
                denom += smem_l[w][hh] * s;
                sum_d += sm_u.o[w][hh][dd] * s;
            }
            const int h = kvh * 3 + hh;
            const size_t bh = static_cast<size_t>(b) * 24u + h;
            part_o[(bh * G + g) * kHd + dd] = sum_d;
            if (dd == 0) {
                part_ml[(bh * G + g) * 2] = m_max;
                part_ml[(bh * G + g) * 2 + 1] = denom;
            }
        }
        __syncthreads();
        __threadfence();

        if (tid == 0) {
            const int slot = b * 8 + kvh;
            const uint32_t prev = atomicAdd(&done_cnt[slot], 1u);
            if (prev + 1u == static_cast<uint32_t>(active_g_b)) {
                atomicExch(&done_cnt[slot], 0u);
                sm_is_last = 1;
            } else {
                sm_is_last = 0;
            }
        }
        __syncthreads();

        if (sm_is_last) {
            float* p_ml = pdl_in_mut(part_ml);
            float* p_o = pdl_in_mut(part_o);
            if (warp_id < 6) {
                const int blk = warp_id;
                const int hh = blk >> 1;
                const int h = kvh * 3 + hh;
                const size_t bh = static_cast<size_t>(b) * 24u + h;
                const int d0 = (blk & 1) * 64 + lane * 2;
                const int d1 = d0 + 1;

                float m_max = -1e30f;
                for (int gg = 0; gg < active_g_b; ++gg) {
                    m_max = fmaxf(m_max, p_ml[(bh * G + gg) * 2]);
                }
                float denom = 0.0f;
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                for (int gg = 0; gg < active_g_b; ++gg) {
                    const float s = ptx_exp(p_ml[(bh * G + gg) * 2] - m_max);
                    denom += p_ml[(bh * G + gg) * 2 + 1] * s;
                    sum0 += p_o[(bh * G + gg) * kHd + d0] * s;
                    sum1 += p_o[(bh * G + gg) * kHd + d1] * s;
                }
                const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
                const float y0 = (sum0 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d0]);
                const float y1 = (sum1 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d1]);

                const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
                if constexpr (kQ8_16_2t) {
                    quant_warp64_q8_16_2t(
                        y0,
                        y1,
                        lane,
                        out_blk,
                        768u,
                        out_q8_u32 + static_cast<size_t>(b) * 1536u,
                        out_sc64 + static_cast<size_t>(b) * 384u);
                } else {
                    float amax = fmaxf(fabsf(y0), fabsf(y1));
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
                    }
                    const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
                    int q0 = __float2int_rn(y0 * qinv);
                    int q1 = __float2int_rn(y1 * qinv);
                    if (q0 < -127) q0 = -127;
                    if (q0 > 127) q0 = 127;
                    if (q1 < -127) q1 = -127;
                    if (q1 > 127) q1 = 127;
                    const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                        | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                    const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
                    if ((lane & 1) == 0) {
                        out_q8_u32[static_cast<size_t>(b) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
                    }
                    if (lane == 0) {
                        out_sc64[static_cast<size_t>(b) * 48u + out_blk] = amax * (1.0f / 127.0f);
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ink2_gqa_attn_split_fused_q8_verify(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global, int32_t b_len,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_split_fused_q8_verify_impl<false, false, 4>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global, b_len,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc64);
}

extern "C" __global__ __launch_bounds__(256, 2) void ink2_gqa_attn_split_fused_q8_16_2t_verify(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global, int32_t b_len,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc16) {
    pdl_wait();
    gqa_attn_split_fused_q8_verify_impl<false, true, 4>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global, b_len,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc16);
}

extern "C" __global__ __launch_bounds__(256, 2) void ink2_gqa_attn_split_fused_q8_verify_i8(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global, int32_t b_len,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_split_fused_q8_verify_impl<true, false, 4>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        k_scale, v_scale, pos_ptr, kv_cap, is_global, b_len,
        part_ml, part_o, done_cnt, out_q8_u32, out_sc64);
}

// Single-Sweep FP16 Tensor Core (`mma.m16n8k16.f32.f16.f16.f32`) Multi-Token Global GQA Verify
// (`B <= 16` -> `<= 48` query rows per KV head = 3 exact `m16` TC tiles, `192` threads = `3 M-warps x 2 N-warps`).
// Reads the entire FP16 KV cache ONCE across all `B <= 16` tokens (`4x` less HBM traffic than `kRowsPerCta=4`
// and `~6x` faster on 16K+ context!).
template <bool kQ8_16_2t>
__device__ __forceinline__ void gqa_attn_split_fused_q8_verify_tc16_impl(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 8, 128]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 8, 128]
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t b_len,
    float* part_ml,                             // [B, 24, G, 2]
    float* part_o,                              // [B, 24, G, 128]
    uint32_t* done_cnt,                         // [B * 8]
    uint32_t* __restrict__ out_q8_u32,          // [B, 768] or [B, 1536]
    float* __restrict__ out_sc64) {             // [B, 48] or [B, 384]
    constexpr int kChunk = leansonic::verified::kInk2Chunk64_1520;
    constexpr int kStride = leansonic::verified::kInk2SmemStride136_1520; // 128 + 8 halfs (+16 B padding -> 0 bank conflicts)
    __shared__ uint16_t smem_q[48][kStride];    // 13,056 B
    union KvMergeSmem {
        struct {
            uint16_t k[kChunk][kStride];        // 17,408 B
            uint16_t v[kChunk][kStride];        // 17,408 B
        } kv;
        struct {
            float o[48][128];                   // 24,576 B
            float m[2][48];                     // 384 B
            float l[2][48];                     // 384 B
        } mg;
    };
    __shared__ KvMergeSmem sm;
    __shared__ int sm_is_last;

    const int kvh = blockIdx.x;
    const int g = blockIdx.y;
    const int G = gridDim.y;
    const int tid = threadIdx.x;        // 0..191
    const int warp_id = tid >> 5;       // 0..5
    const int lane = tid & 31;
    const int warp_m = warp_id % 3;     // 0..2 (each owns 16 query rows)
    const int warp_n = warp_id / 3;     // 0..1 (each owns 32 keys of kChunk=64)
    const int gid = lane >> 2;          // 0..7
    const int tid4 = lane & 3;          // 0..3

    pdl_trigger();
    pos_ptr = pdl_in(pos_ptr);
    qrgs_base = pdl_in(qrgs_base);
    k_cache_fp16 = pdl_in(k_cache_fp16);
    v_cache_fp16 = pdl_in(v_cache_fp16);

    const int base_pos = *pos_ptr;
    const int max_n = base_pos + b_len;
    const int n_chunks_max = (max_n + kChunk - 1) / kChunk;
    const int active_g_max = (n_chunks_max > 1) ? ((n_chunks_max < G) ? n_chunks_max : G) : 1;
    if (g >= active_g_max) {
        return;
    }

    // Load Q[b_len * 3][128] -> FP16 in smem_q[48][kStride] (3072 pairs across 192 threads = 16 pairs/thread)
    for (int idx = tid; idx < 48 * 64; idx += 192) {
        const int qr = idx >> 6;        // 0..47
        const int c2 = idx & 63;        // 0..63 (pair of halfs)
        const int bb = qr / 3;
        const int hh = qr - bb * 3;
        uint32_t p16 = 0u;
        if (bb < b_len) {
            const float* q_ptr = qrgs_base + static_cast<size_t>(bb) * qrgs_stride
                + (kvh * 3 + hh) * kHd + c2 * 2;
            p16 = pack_f16x2_rn(q_ptr[0], q_ptr[1]);
        }
        *reinterpret_cast<uint32_t*>(&smem_q[qr][c2 * 2]) = p16;
    }
    __syncthreads();

    const int m0 = warp_m * 16;
    const int n0 = warp_n * 32;
    const int r0 = m0 + gid;
    const int r1 = m0 + gid + 8;
    const int bb0 = r0 / 3;
    const int hh0 = r0 - bb0 * 3;
    const int bb1 = r1 / 3;
    const int hh1 = r1 - bb1 * 3;
    const int pos0 = base_pos + bb0;
    const int pos1 = base_pos + bb1;

    float m_w0 = -1e30f, l_w0 = 0.0f;
    float m_w1 = -1e30f, l_w1 = 0.0f;
    if (g == 0 && warp_n == 0) {
        if (bb0 < b_len) {
            m_w0 = qrgs_base[static_cast<size_t>(bb0) * qrgs_stride + 6528 + kvh * 3 + hh0];
            l_w0 = 1.0f;
        }
        if (bb1 < b_len) {
            m_w1 = qrgs_base[static_cast<size_t>(bb1) * qrgs_stride + 6528 + kvh * 3 + hh1];
            l_w1 = 1.0f;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f; o[n][1] = 0.0f; o[n][2] = 0.0f; o[n][3] = 0.0f;
    }

    const float scale = 0.08838834764831845f;
    auto ring_row = [&](int key) {
        return key < kv_cap ? key : key - kv_cap;
    };

    for (int c = g; c < n_chunks_max; c += G) {
        const int j0 = c * kChunk;
        for (int idx = tid; idx < 1024; idx += 192) {
            const int jj = idx >> 4;    // 0..63
            const int c8 = idx & 15;    // 0..15 (16 B = 8 halfs)
            const int j = j0 + jj;
            const bool valid = (j < max_n);
            const int row = valid ? ring_row(j) : 0;
            const size_t kv_off = static_cast<size_t>(row) * 1024u + kvh * 128 + c8 * 8;
            const int src_sz = valid ? 16 : 0;
            const uint32_t sk_addr = smem_u32_ptr(&sm.kv.k[jj][c8 * 8]);
            const uint32_t sv_addr = smem_u32_ptr(&sm.kv.v[jj][c8 * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sk_addr), "l"(k_cache_fp16 + kv_off), "r"(src_sz) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sv_addr), "l"(v_cache_fp16 + kv_off), "r"(src_sz) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Q @ K^T: 16 x 32 x 128 via FP16 Tensor Cores
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k0 = kt * 16;
            unsigned a0, a1, a2, a3;
            ldsm_x4_b16(a0, a1, a2, a3, &smem_q[m0 + (lane & 15)][k0 + ((lane >> 4) * 8)]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned b0, b1;
                ldsm_x2_b16(b0, b1, &sm.kv.k[n0 + nt * 8 + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]);
                mma_f16_m16n8k16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        const bool has_rel = (base_pos - (j0 + (kChunk - 1)) < kExtent);
        const float* r_buf0 = (has_rel && bb0 < b_len)
            ? (qrgs_base + static_cast<size_t>(bb0) * qrgs_stride + 3072 + (kvh * 3 + hh0) * kRel)
            : nullptr;
        const float* r_buf1 = (has_rel && bb1 < b_len)
            ? (qrgs_base + static_cast<size_t>(bb1) * qrgs_stride + 3072 + (kvh * 3 + hh1) * kRel)
            : nullptr;

        auto apply_score = [&](float val, int bb, int pos_b, int j, const float* r_buf) -> float {
            if (bb >= b_len || j > pos_b) {
                return -1e30f;
            }
            float dot = val * scale;
            if (r_buf != nullptr) {
                const int d = pos_b - j;
                if (d < kExtent) {
                    const int pair_d = d >> 1;
                    const int hi = d & 1;
                    float racc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kRel; ++i) {
                        uint32_t p = rel_proj_bf16[i * 512 + pair_d];
                        racc += r_buf[i] * bf16_to_f32(static_cast<uint16_t>(hi ? (p >> 16) : (p & 0xFFFFu)));
                    }
                    dot += racc;
                }
            }
            return dot;
        };

        float m_c0 = -1e30f;
        float m_c1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j_c0 = j0 + n0 + nt * 8 + tid4 * 2;
            const int j_c1 = j_c0 + 1;
            s[nt][0] = apply_score(s[nt][0], bb0, pos0, j_c0, r_buf0);
            s[nt][1] = apply_score(s[nt][1], bb0, pos0, j_c1, r_buf0);
            s[nt][2] = apply_score(s[nt][2], bb1, pos1, j_c0, r_buf1);
            s[nt][3] = apply_score(s[nt][3], bb1, pos1, j_c1, r_buf1);
            m_c0 = fmaxf(m_c0, fmaxf(s[nt][0], s[nt][1]));
            m_c1 = fmaxf(m_c1, fmaxf(s[nt][2], s[nt][3]));
        }
        m_c0 = fmaxf(m_c0, __shfl_xor_sync(0xFFFFFFFFu, m_c0, 2));
        m_c0 = fmaxf(m_c0, __shfl_xor_sync(0xFFFFFFFFu, m_c0, 1));
        m_c1 = fmaxf(m_c1, __shfl_xor_sync(0xFFFFFFFFu, m_c1, 2));
        m_c1 = fmaxf(m_c1, __shfl_xor_sync(0xFFFFFFFFu, m_c1, 1));

        const float m_new0 = fmaxf(m_w0, m_c0);
        const float m_new1 = fmaxf(m_w1, m_c1);
        const float alpha0 = (m_new0 > -1e29f && m_w0 > -1e29f) ? ptx_exp(m_w0 - m_new0) : 0.0f;
        const float alpha1 = (m_new1 > -1e29f && m_w1 > -1e29f) ? ptx_exp(m_w1 - m_new1) : 0.0f;

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o[n][0] *= alpha0;
            o[n][1] *= alpha0;
            o[n][2] *= alpha1;
            o[n][3] *= alpha1;
        }

        float p[4][4];
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p[nt][0] = (s[nt][0] > -1e29f) ? ptx_exp(s[nt][0] - m_new0) : 0.0f;
            p[nt][1] = (s[nt][1] > -1e29f) ? ptx_exp(s[nt][1] - m_new0) : 0.0f;
            p[nt][2] = (s[nt][2] > -1e29f) ? ptx_exp(s[nt][2] - m_new1) : 0.0f;
            p[nt][3] = (s[nt][3] > -1e29f) ? ptx_exp(s[nt][3] - m_new1) : 0.0f;
            p_sum0 += p[nt][0] + p[nt][1];
            p_sum1 += p[nt][2] + p[nt][3];
        }
        p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
        p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
        p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
        p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);

        l_w0 = l_w0 * alpha0 + p_sum0;
        l_w1 = l_w1 * alpha1 + p_sum1;
        m_w0 = m_new0;
        m_w1 = m_new1;

        const unsigned pa0_0 = pack_f16x2_rn(p[0][0], p[0][1]);
        const unsigned pa0_1 = pack_f16x2_rn(p[0][2], p[0][3]);
        const unsigned pa0_2 = pack_f16x2_rn(p[1][0], p[1][1]);
        const unsigned pa0_3 = pack_f16x2_rn(p[1][2], p[1][3]);
        const unsigned pa1_0 = pack_f16x2_rn(p[2][0], p[2][1]);
        const unsigned pa1_1 = pack_f16x2_rn(p[2][2], p[2][3]);
        const unsigned pa1_2 = pack_f16x2_rn(p[3][0], p[3][1]);
        const unsigned pa1_3 = pack_f16x2_rn(p[3][2], p[3][3]);

        // P @ V: 16 x 128 x 32 via FP16 Tensor Cores
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16;
            unsigned b0, b1, b2, b3;
            ldsm_x4_trans_b16(b0, b1, b2, b3, &sm.kv.v[n0 + (lane & 15)][d0 + ((lane >> 4) * 8)]);
            mma_f16_m16n8k16(o[2 * dt][0], o[2 * dt][1], o[2 * dt][2], o[2 * dt][3], pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            mma_f16_m16n8k16(o[2 * dt + 1][0], o[2 * dt + 1][1], o[2 * dt + 1][2], o[2 * dt + 1][3], pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            ldsm_x4_trans_b16(b0, b1, b2, b3, &sm.kv.v[n0 + 16 + (lane & 15)][d0 + ((lane >> 4) * 8)]);
            mma_f16_m16n8k16(o[2 * dt][0], o[2 * dt][1], o[2 * dt][2], o[2 * dt][3], pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            mma_f16_m16n8k16(o[2 * dt + 1][0], o[2 * dt + 1][1], o[2 * dt + 1][2], o[2 * dt + 1][3], pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
        }
        __syncthreads();
    }

    // Merge warp_n=0 and warp_n=1 in sm.mg
    if (tid4 == 0) {
        sm.mg.m[warp_n][r0] = m_w0;
        sm.mg.l[warp_n][r0] = l_w0;
        sm.mg.m[warp_n][r1] = m_w1;
        sm.mg.l[warp_n][r1] = l_w1;
    }
    __syncthreads();

    const float m_max0 = fmaxf(sm.mg.m[0][r0], sm.mg.m[1][r0]);
    const float m_max1 = fmaxf(sm.mg.m[0][r1], sm.mg.m[1][r1]);
    const float sc0 = (m_max0 > -1e29f && m_w0 > -1e29f) ? ptx_exp(m_w0 - m_max0) : 0.0f;
    const float sc1 = (m_max1 > -1e29f && m_w1 > -1e29f) ? ptx_exp(m_w1 - m_max1) : 0.0f;

    if (warp_n == 0) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int d0 = n * 8 + tid4 * 2;
            sm.mg.o[r0][d0] = o[n][0] * sc0;
            sm.mg.o[r0][d0 + 1] = o[n][1] * sc0;
            sm.mg.o[r1][d0] = o[n][2] * sc1;
            sm.mg.o[r1][d0 + 1] = o[n][3] * sc1;
        }
    }
    __syncthreads();
    if (warp_n == 1) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int d0 = n * 8 + tid4 * 2;
            sm.mg.o[r0][d0] += o[n][0] * sc0;
            sm.mg.o[r0][d0 + 1] += o[n][1] * sc0;
            sm.mg.o[r1][d0] += o[n][2] * sc1;
            sm.mg.o[r1][d0 + 1] += o[n][3] * sc1;
        }
        if (tid4 == 0) {
            const float s0_0 = (m_max0 > -1e29f && sm.mg.m[0][r0] > -1e29f) ? ptx_exp(sm.mg.m[0][r0] - m_max0) : 0.0f;
            const float s0_1 = (m_max1 > -1e29f && sm.mg.m[0][r1] > -1e29f) ? ptx_exp(sm.mg.m[0][r1] - m_max1) : 0.0f;
            sm.mg.m[0][r0] = m_max0;
            sm.mg.l[0][r0] = sm.mg.l[0][r0] * s0_0 + l_w0 * sc0;
            sm.mg.m[0][r1] = m_max1;
            sm.mg.l[0][r1] = sm.mg.l[0][r1] * s0_1 + l_w1 * sc1;
        }
    }
    __syncthreads();

    // Per-token writeout + split-K atomic reduction + Q8 quantization (identical to verify_impl!)
    for (int bb = 0; bb < b_len; ++bb) {
        const int pos_b = base_pos + bb;
        const int n_chunks_b = (pos_b + 1 + kChunk - 1) / kChunk;
        const int active_g_b = (n_chunks_b > 1) ? ((n_chunks_b < G) ? n_chunks_b : G) : 1;
        if (g >= active_g_b) {
            continue;
        }
        const float* gate_buf = qrgs_base + static_cast<size_t>(bb) * qrgs_stride + 3456;

        if (active_g_b == 1) {
            // 6 warps directly quantize the 6 blocks (3 heads x 2 blocks of 64)
            const int blk = warp_id;
            const int hh = blk >> 1;
            const int qr = bb * 3 + hh;
            const int h = kvh * 3 + hh;
            const int d0 = (blk & 1) * 64 + lane * 2;
            const int d1 = d0 + 1;
            const float inv_denom = ptx_rcp(fmaxf(sm.mg.l[0][qr], 1e-20f));
            const float y0 = (sm.mg.o[qr][d0] * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d0]);
            const float y1 = (sm.mg.o[qr][d1] * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d1]);
            const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
            if constexpr (kQ8_16_2t) {
                quant_warp64_q8_16_2t(
                    y0, y1, lane, out_blk, 768u,
                    out_q8_u32 + static_cast<size_t>(bb) * 1536u,
                    out_sc64 + static_cast<size_t>(bb) * 384u);
            } else {
                float amax = fmaxf(fabsf(y0), fabsf(y1));
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
                }
                const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
                int q0 = __float2int_rn(y0 * qinv);
                int q1 = __float2int_rn(y1 * qinv);
                if (q0 < -127) q0 = -127;
                if (q0 > 127) q0 = 127;
                if (q1 < -127) q1 = -127;
                if (q1 > 127) q1 = 127;
                const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
                if ((lane & 1) == 0) {
                    out_q8_u32[static_cast<size_t>(bb) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
                }
                if (lane == 0) {
                    out_sc64[static_cast<size_t>(bb) * 48u + out_blk] = amax * (1.0f / 127.0f);
                }
            }
            continue;
        }

        for (int i = tid; i < 3 * kHd; i += 192) {
            const int hh = i / kHd;
            const int dd = i % kHd;
            const int qr = bb * 3 + hh;
            const int h = kvh * 3 + hh;
            const size_t bh = static_cast<size_t>(bb) * 24u + h;
            part_o[(bh * G + g) * kHd + dd] = sm.mg.o[qr][dd];
            if (dd == 0) {
                part_ml[(bh * G + g) * 2] = sm.mg.m[0][qr];
                part_ml[(bh * G + g) * 2 + 1] = sm.mg.l[0][qr];
            }
        }
        __syncthreads();
        __threadfence();

        if (tid == 0) {
            const int slot = bb * 8 + kvh;
            const uint32_t prev = atomicAdd(&done_cnt[slot], 1u);
            if (prev + 1u == static_cast<uint32_t>(active_g_b)) {
                atomicExch(&done_cnt[slot], 0u);
                sm_is_last = 1;
            } else {
                sm_is_last = 0;
            }
        }
        __syncthreads();

        if (sm_is_last) {
            float* p_ml = pdl_in_mut(part_ml);
            float* p_o = pdl_in_mut(part_o);
            const int blk = warp_id;
            const int hh = blk >> 1;
            const int h = kvh * 3 + hh;
            const size_t bh = static_cast<size_t>(bb) * 24u + h;
            const int d0 = (blk & 1) * 64 + lane * 2;
            const int d1 = d0 + 1;

            float m_max = -1e30f;
            for (int gg = 0; gg < active_g_b; ++gg) {
                m_max = fmaxf(m_max, p_ml[(bh * G + gg) * 2]);
            }
            float denom = 0.0f;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (int gg = 0; gg < active_g_b; ++gg) {
                const float s = ptx_exp(p_ml[(bh * G + gg) * 2] - m_max);
                denom += p_ml[(bh * G + gg) * 2 + 1] * s;
                sum0 += p_o[(bh * G + gg) * kHd + d0] * s;
                sum1 += p_o[(bh * G + gg) * kHd + d1] * s;
            }
            const float inv_denom = ptx_rcp(fmaxf(denom, 1e-20f));
            const float y0 = (sum0 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d0]);
            const float y1 = (sum1 * inv_denom) * ptx_sigmoid(gate_buf[h * kHd + d1]);

            const size_t out_blk = static_cast<size_t>(kvh * 6 + blk);
            if constexpr (kQ8_16_2t) {
                quant_warp64_q8_16_2t(
                    y0, y1, lane, out_blk, 768u,
                    out_q8_u32 + static_cast<size_t>(bb) * 1536u,
                    out_sc64 + static_cast<size_t>(bb) * 384u);
            } else {
                float amax = fmaxf(fabsf(y0), fabsf(y1));
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
                }
                const float qinv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
                int q0 = __float2int_rn(y0 * qinv);
                int q1 = __float2int_rn(y1 * qinv);
                if (q0 < -127) q0 = -127;
                if (q0 > 127) q0 = 127;
                if (q1 < -127) q1 = -127;
                if (q1 > 127) q1 = 127;
                const uint32_t pair16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
                if ((lane & 1) == 0) {
                    out_q8_u32[static_cast<size_t>(bb) * 768u + out_blk * 16u + (lane >> 1)] = pack32;
                }
                if (lane == 0) {
                    out_sc64[static_cast<size_t>(bb) * 48u + out_blk] = amax * (1.0f / 127.0f);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(192, 2) void ink2_gqa_attn_split_fused_q8_verify_tc16(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t b_len,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_attn_split_fused_q8_verify_tc16_impl<false>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        pos_ptr, kv_cap, b_len, part_ml, part_o, done_cnt, out_q8_u32, out_sc64);
}

extern "C" __global__ __launch_bounds__(192, 2) void ink2_gqa_attn_split_fused_q8_16_2t_verify_tc16(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t b_len,
    float* part_ml, float* part_o, uint32_t* done_cnt,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc16) {
    pdl_wait();
    gqa_attn_split_fused_q8_verify_tc16_impl<true>(
        qrgs_base, qrgs_stride, rel_proj_bf16, k_cache_fp16, v_cache_fp16,
        pos_ptr, kv_cap, b_len, part_ml, part_o, done_cnt, out_q8_u32, out_sc16);
}

// Single-Launch 32-CTA L2-Parallel `0-ULP` ArgMax (`Grid: (32, 1)`, `Block: 256`):
// Cuts `200,058`-float vocabulary argmax from `24.3 us` (`1` CTA) -> `~2.2 us` (`32` CTAs)!
extern "C" __global__ __launch_bounds__(256, 6) void ink2_argmax_par_and_inc_pos(
    const float* __restrict__ logits,
    float* part_val,          // [32]
    int32_t* part_idx,        // [32]
    uint32_t* done_cnt,       // [1] zeroed retirement counter
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ pos_ptr) {
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];
    __shared__ int sm_is_last;

    const int bx = blockIdx.x;   // 0..31
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    pdl_wait();
    logits = pdl_in(logits);
    pos_ptr = pdl_in_mut(pos_ptr);

    float best_v = -1e30f;
    int best_i = 0;
    const float4* logits4 = reinterpret_cast<const float4*>(logits);
    constexpr int kVec4 = leansonic::verified::kInk2VocabVec4_1520; // 50,014 (`200,056` floats)
    for (int i4 = bx * 256 + tid; i4 < kVec4; i4 += 32 * 256) {
        const float4 v4 = logits4[i4];
        const int base = i4 * 4;
        if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
        if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
        if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
        if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
    }
    if (bx == 31 && tid < (kVocab & 3)) {
        const int tail_idx = kVec4 * 4 + tid;
        const float vt = logits[tail_idx];
        if (vt > best_v || (vt == best_v && tail_idx < best_i)) {
            best_v = vt;
            best_i = tail_idx;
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
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (smem_val[w] > fv || (smem_val[w] == fv && smem_idx[w] < fi)) {
                fv = smem_val[w];
                fi = smem_idx[w];
            }
        }
        part_val[bx] = fv;
        part_idx[bx] = fi;
        __threadfence();
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        if (prev == 31u) {
            atomicExch(done_cnt, 0u);
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) {
        return;
    }

    part_val = pdl_in_mut(part_val);
    part_idx = pdl_in_mut(part_idx);
    if (warp_id == 0) {
        float cv = part_val[lane];
        int ci = part_idx[lane];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, mask);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, ci, mask);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
            }
        }
        if (lane == 0) {
            *out_tok = ci;
            *pos_ptr += 1;
        }
    }
}

// Batched 32-CTA/Row L2-Parallel `0-ULP` ArgMax (`Grid: (32, B_out)`, `Block: 256`):
// Uses 8-byte aligned `float2` (`LDG.64`, since `kVocab = 200,058 = 2 * 100,029`) so every row `b`
// is naturally aligned, cutting `8 * 200,058` speculative verify argmax from `~25 us` (`8` CTAs) -> `~2.5 us` (`256` CTAs)!
extern "C" __global__ __launch_bounds__(256, 6) void ink2_argmax_par_b(
    const float* __restrict__ logits_base, // [B_out, VOCAB]
    float* part_val_base,                  // [B_out, 32]
    int32_t* part_idx_base,                // [B_out, 32]
    uint32_t* done_cnt_base,               // [B_out] zeroed retirement counters
    int32_t* __restrict__ out_toks) {      // [B_out]
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];
    __shared__ int sm_is_last;

    const int bx = blockIdx.x;   // 0..31
    const int b = blockIdx.y;    // 0..B_out-1
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    pdl_wait();
    logits_base = pdl_in(logits_base);

    const float2* logits2 = reinterpret_cast<const float2*>(logits_base + static_cast<size_t>(b) * kVocab);
    constexpr int kVec2 = leansonic::verified::kInk2VocabVec2_1520; // 100,029 (`200,058` floats exact!)
    float best_v = -1e30f;
    int best_i = 0;
    for (int i2 = bx * 256 + tid; i2 < kVec2; i2 += 32 * 256) {
        const float2 v2 = logits2[i2];
        const int base = i2 * 2;
        if (v2.x > best_v || (v2.x == best_v && base < best_i)) { best_v = v2.x; best_i = base; }
        if (v2.y > best_v || (v2.y == best_v && base + 1 < best_i)) { best_v = v2.y; best_i = base + 1; }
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

    float* part_val = part_val_base + b * 32;
    int32_t* part_idx = part_idx_base + b * 32;
    uint32_t* done_cnt = done_cnt_base + b;

    if (tid == 0) {
        float fv = smem_val[0];
        int fi = smem_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (smem_val[w] > fv || (smem_val[w] == fv && smem_idx[w] < fi)) {
                fv = smem_val[w];
                fi = smem_idx[w];
            }
        }
        part_val[bx] = fv;
        part_idx[bx] = fi;
        __threadfence();
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        if (prev == 31u) {
            atomicExch(done_cnt, 0u);
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) {
        return;
    }

    part_val = pdl_in_mut(part_val);
    part_idx = pdl_in_mut(part_idx);
    if (warp_id == 0) {
        float cv = part_val[lane];
        int ci = part_idx[lane];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, mask);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, ci, mask);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
            }
        }
        if (lane == 0) {
            out_toks[b] = ci;
        }
    }
}

// Fused `output_query` `depth_mix` + `final_norm` (`F32` `tap3` + `Q8_64` `unembed` input) (`Grid: (1, B_out)`, `Block: 256`):
// Eliminates the duplicate `output_query + final_norm` launch at the end of every speculative verify step (`0-ULP` exact)!
extern "C" __global__ void ink2_depth_mix_rmsnorm_f32_quant_q8_64_b(
    const float* __restrict__ blocks_buf,          // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    int32_t B_out,
    const float* __restrict__ cur_opt,             // [stride_B, D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ query,               // [D]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [1152]
    float* __restrict__ out_normed_f32,            // [B_out, D] (`tap 3` destination)
    uint32_t* __restrict__ out_q8_u32,             // [B_out, 576]
    float* __restrict__ out_sc64) {                // [B_out, 36]
    __shared__ float smem_mix[kD];
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];
    __shared__ float smem_red[8];

    const int b_out = blockIdx.y;
    const int b_src = b_offset + b_out;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    const float inv_sqrt_d = 0.020833333333333332f;

    float q_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        q_reg[t] = query[tid + t * 256];
    }
    uint32_t gw_reg[5];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        gw_reg[it] = gamma_bf16_pairs[(warp_id + it * 8) * 32 + lane];
    }
    gw_reg[4] = (warp_id < 4) ? gamma_bf16_pairs[(warp_id + 32) * 32 + lane] : 0u;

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

    float sq_norm = 0.0f;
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
        smem_mix[i] = acc;
        sq_norm = __fmaf_rn(acc, acc, sq_norm);
    }
    sq_norm = warp_sum(sq_norm);
    if (lane == 0) smem_red[warp_id] = sq_norm;
    __syncthreads();
    if (tid < 32) {
        float bsum = (tid < 8) ? smem_red[tid] : 0.0f;
        bsum = warp_sum(bsum);
        if (tid == 0) smem_red[0] = ptx_rsqrt(bsum * (1.0f / static_cast<float>(kD)) + 1e-6f);
    }
    __syncthreads();
    const float k = smem_red[0];

    float* dst_f32 = out_normed_f32 + static_cast<size_t>(b_out) * kD;
    uint32_t* dst_q8 = out_q8_u32 + static_cast<size_t>(b_out) * (kD / 4);
    float* dst_sc = out_sc64 + static_cast<size_t>(b_out) * (kD / 64);

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int blk = warp_id + it * 8;
        if (blk < (kD / 64)) {
            uint32_t gw = gw_reg[it];
            int base = blk * 64 + lane * 2;
            float y0 = __fmul_rn(__fmul_rn(smem_mix[base], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            float y1 = __fmul_rn(__fmul_rn(smem_mix[base + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            dst_f32[base] = y0;
            dst_f32[base + 1] = y1;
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

// ============================================================================
// Issue #315: Certified Proxy Greedy LM Head (`cert_head_*` entry points)
// ============================================================================
#include "include/certified_head_sm120.cuh"

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_calibrate_nvfp4(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const float* chan_scale,
    uint4* out_proxy_w_u128,
    uint32_t* out_proxy_sc_u32,
    float* out_row_scale,
    float2* out_bounds,
    int32_t vocab,
    int32_t cols,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_calibrate_nvfp4_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, chan_scale,
        out_proxy_w_u128, out_proxy_sc_u32, out_row_scale, out_bounds,
        vocab, cols, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_prep_act_nvfp4(
    int32_t act_mode,
    const void* x_ptr,
    const void* x_sc_ptr,
    const float* inv_chan_scale,
    uint2* out_x_codes_u64,
    uint2* out_x_sc_u64,
    float* out_x_gs,
    float2* out_nu_delta,
    uint64_t* proxy_best_u64,
    int32_t* suspect_count,
    int32_t* retired_ctas,
    int32_t M,
    int32_t cols,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_prep_act_nvfp4_impl(
        act_mode, x_ptr, x_sc_ptr, inv_chan_scale,
        out_x_codes_u64, out_x_sc_u64, out_x_gs, out_nu_delta,
        proxy_best_u64, suspect_count, retired_ctas, M, cols, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 5) void cert_head_proxy_scan_mxf4(
    const uint4* proxy_w_u128,
    const uint32_t* proxy_sc_u32,
    const float* row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* out_hat_d,
    uint64_t* proxy_best_u64,
    int32_t vocab,
    int32_t vocab_stride,
    int32_t cols,
    int32_t M,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_proxy_scan_mxf4_impl(
        proxy_w_u128, proxy_sc_u32, row_scale,
        x_codes_u64, x_sc_u64, x_gs, out_hat_d, proxy_best_u64,
        vocab, vocab_stride, cols, M, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_seed_cutoff(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const void* x_ptr,
    const void* x_sc_ptr,
    const uint64_t* proxy_best_u64,
    int32_t* out_seed_base,
    float* out_tau,
    uint64_t* out_final_best_u64,
    int32_t vocab,
    int32_t cols,
    float softcap,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_seed_cutoff_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, x_ptr, x_sc_ptr,
        proxy_best_u64, out_seed_base, out_tau, out_final_best_u64,
        vocab, cols, softcap, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 6) void cert_head_prune_ballot(
    const float* hat_d_buf,
    const float2* bounds,
    const float2* nu_delta,
    const float* tau_buf,
    const int32_t* seed_base,
    int32_t* suspect_rows,
    int32_t* suspect_count,
    int32_t vocab,
    int32_t vocab_stride,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_prune_ballot_impl(
        hat_d_buf, bounds, nu_delta, tau_buf, seed_base,
        suspect_rows, suspect_count, vocab, vocab_stride, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_exact_verify(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const void* x_ptr,
    const void* x_sc_ptr,
    const int32_t* suspect_rows,
    const int32_t* suspect_count,
    uint64_t* final_best_u64,
    int32_t* retired_ctas,
    int32_t* out_tokens,
    int32_t* pos_ptr,
    int32_t pos_delta,
    int32_t vocab,
    int32_t cols,
    float softcap,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_exact_verify_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, x_ptr, x_sc_ptr,
        suspect_rows, suspect_count, final_best_u64, retired_ctas,
        out_tokens, pos_ptr, pos_delta, vocab, cols, softcap, fault_mode);
    pdl_trigger();
}

// 21.1 End-to-End Packed `uint32_t` Grammar Allow-Bitset Mask (`0-ULP` for allowed tokens, Issue #454)
// Grid: `(ceil(vocab_size / 256), 1, 1)`, Block: `256`.
// Reads `(vocab_size + 31) / 32` packed `uint32_t` allow bits (~25 KB for Inkling-2, 32x smaller than `f32[vocab]`)
// and masks bit-0 tokens to `-INFINITY` while leaving bit-1 logits untouched (`0-ULP`).
extern "C" __global__ __launch_bounds__(256, 6) void ink2_apply_bitset_mask_f32(
    float* __restrict__ logits,
    const uint32_t* __restrict__ allow_bitset,
    int32_t vocab_size) {
    pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vocab_size) {
        const uint32_t word = __ldg(allow_bitset + (idx >> 5));
        if (((word >> (idx & 31)) & 1u) == 0u) {
            logits[idx] = -__int_as_float(0x7f800000);
        }
    }
    pdl_trigger();
}
