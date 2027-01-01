#pragma once
extern "C" __global__ void ink2_depth_mix_rmsnorm_quant_q8_64_b(
    const float* __restrict__ blocks_buf,          // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    int32_t B_out,
    const float* __restrict__ cur_opt,             // [stride_B, D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ queries,             // [n_q, D]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [n_q, 1152]
    uint32_t* __restrict__ out_q8_u32,             // [n_q, B_out, 576]
    float* __restrict__ out_sc64) {                // [n_q, B_out, 36]
    __shared__ float smem_mix[kD];
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];
    __shared__ float smem_red[8];

    const int q_idx = blockIdx.x;
    const int b_out = blockIdx.y;
    const int b_src = b_offset + b_out;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    const float* q = queries + static_cast<size_t>(q_idx) * kD;
    const uint32_t* gamma = gamma_bf16_pairs + static_cast<size_t>(q_idx) * (kD / 2);
    const float inv_sqrt_d = 0.020833333333333332f;

    float q_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        q_reg[t] = q[tid + t * 256];
    }
    uint32_t gw_reg[5];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        gw_reg[it] = gamma[(warp_id + it * 8) * 32 + lane];
    }
    gw_reg[4] = (warp_id < 4) ? gamma[(warp_id + 32) * 32 + lane] : 0u;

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

    const size_t vec_idx = static_cast<size_t>(q_idx) * B_out + b_out;
    uint32_t* dst_q8 = out_q8_u32 + vec_idx * (kD / 4);
    float* dst_sc = out_sc64 + vec_idx * (kD / 64);

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int blk = warp_id + it * 8;
        if (blk < (kD / 64)) {
            uint32_t gw = gw_reg[it];
            int base = blk * 64 + lane * 2;
            float y0 = __fmul_rn(__fmul_rn(smem_mix[base], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            float y1 = __fmul_rn(__fmul_rn(smem_mix[base + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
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

// Fused `depth_mix` + `rmsnorm_quant_q8_16_2t` (`Grid: (n_q, B_out)`, `Block: 256`):
extern "C" __global__ void ink2_depth_mix_rmsnorm_quant_q8_16_2t_b(
    const float* __restrict__ blocks_buf,          // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    int32_t B_out,
    const float* __restrict__ cur_opt,             // [stride_B, D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ queries,             // [n_q, D]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [n_q, 1152]
    uint32_t* __restrict__ out_q8_u32,             // [n_q, B_out, 2, 576]
    float* __restrict__ out_sc16) {                // [n_q, B_out, 2, 144]
    __shared__ float smem_mix[kD];
    __shared__ float smem_sq[6][8];
    __shared__ float smem_dq[6][8];
    __shared__ float smem_probs[6];
    __shared__ float smem_inv[6];
    __shared__ float smem_scores[6];
    __shared__ float smem_red[8];

    const int q_idx = blockIdx.x;
    const int b_out = blockIdx.y;
    const int b_src = b_offset + b_out;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_states = n_blocks + append_cur;
    const float* q = queries + static_cast<size_t>(q_idx) * kD;
    const uint32_t* gamma = gamma_bf16_pairs + static_cast<size_t>(q_idx) * (kD / 2);
    const float inv_sqrt_d = 0.020833333333333332f;

    float q_reg[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        q_reg[t] = q[tid + t * 256];
    }
    uint32_t gw_reg[5];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        gw_reg[it] = gamma[(warp_id + it * 8) * 32 + lane];
    }
    gw_reg[4] = (warp_id < 4) ? gamma[(warp_id + 32) * 32 + lane] : 0u;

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
                const float v = st_reg[s][t];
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
                const float inv = ptx_rsqrt(total_sq * (1.0f / static_cast<float>(kD)) + 1e-6f);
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
                const float e = ptx_exp(smem_scores[s] - m);
                smem_probs[s] = e;
                z += e;
            }
            const float inv_z = ptx_rcp(z);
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

    const size_t vec_idx = static_cast<size_t>(q_idx) * B_out + b_out;
    uint32_t* vec_q8 = out_q8_u32 + vec_idx * (2u * (kD / 4));
    float* vec_sc = out_sc16 + vec_idx * (2u * (kD / 16));

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int blk = warp_id + it * 8;
        if (blk < (kD / 64)) {
            const uint32_t gw = gw_reg[it];
            const int base = blk * 64 + lane * 2;
            const float y0 = __fmul_rn(__fmul_rn(smem_mix[base], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            const float y1 = __fmul_rn(__fmul_rn(smem_mix[base + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            quant_warp64_q8_16_2t(y0, y1, lane, static_cast<size_t>(blk), kD / 4, vec_q8, vec_sc);
        }
    }
}

// Fused `depth_mix` + `rmsnorm_d` + optional `quant_q8_16_packed` (`Grid: (1, B_out)`, `Block: 256`):
// Collapses 3 MLP prologue kernels (`depth_mix -> rmsnorm_d -> quant_q8_16`) into 1 (`0-ULP` exact)!
extern "C" __global__ void ink2_depth_mix_rmsnorm_d_quant_q8_16_b(
    const float* __restrict__ blocks_buf,          // [max_blocks, stride_B, D]
    int32_t n_blocks,
    int32_t stride_B,
    int32_t b_offset,
    const float* __restrict__ cur_opt,             // [stride_B, D] if `append_cur == 1`
    int32_t append_cur,
    const float* __restrict__ query,               // [D]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [D / 2]
    float* __restrict__ out_normed,                // [B_out, D] (for BF16 router / tap3)
    int32_t do_q8_16,
    uint32_t* __restrict__ out_q8_u32,             // [B_out, D / 4] when `do_q8_16 == 1`
    float* __restrict__ out_sc16) {                // [B_out, D / 16] when `do_q8_16 == 1`
    __shared__ float smem_x[kD];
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
    for (int t = 0; t < 4; ++t) gw_reg[t] = gamma_bf16_pairs[tid + t * 256];
    gw_reg[4] = (tid < 128) ? gamma_bf16_pairs[tid + 1024] : 0u;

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

    // Write `mix_reg` to `smem_x` once (`tid + t*256`), then normalize with `idx * 2` (`1` fewer barrier)!
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        smem_x[tid + t * 256] = mix_reg[t];
    }
    __syncthreads();

    float* dst_f32 = out_normed + static_cast<size_t>(b_out) * kD;
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int idx = tid + t * 256;
        if (idx < kD / 2) {
            uint32_t gw = gw_reg[t];
            float y0 = __fmul_rn(__fmul_rn(smem_x[idx * 2], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            float y1 = __fmul_rn(__fmul_rn(smem_x[idx * 2 + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            dst_f32[idx * 2] = y0;
            dst_f32[idx * 2 + 1] = y1;
            if (do_q8_16) {
                smem_x[idx * 2] = y0;
                smem_x[idx * 2 + 1] = y1;
            }
        }
    }
    if (!do_q8_16) return;
    __syncthreads();

    const int hw = tid >> 4;     // 0..15 (16 half-warps)
    const int lane16 = tid & 15; // 0..15
    uint32_t* dst_q8 = out_q8_u32 + static_cast<size_t>(b_out) * (kD >> 2);
    float* dst_sc = out_sc16 + static_cast<size_t>(b_out) * (kD >> 4);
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
            dst_q8[blk16 * 4 + (lane16 >> 2)] = p4;
        }
        if (lane16 == 0) {
            dst_sc[blk16] = sc;
        }
    }
}

// Fused `rmsnorm_d` + `quant_q8_16_packed` (`Grid: (1, B)`, `Block: 256`) for `has_msgs` Loop Core MLP!
extern "C" __global__ void ink2_rmsnorm_d_quant_q8_16_b(
    const float* __restrict__ inp_base,            // [B, D]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [D / 2]
    float* __restrict__ out_normed,                // [B, D] (may alias `inp_base`)
    uint32_t* __restrict__ out_q8_u32,             // [B, D / 4]
    float* __restrict__ out_sc16) {                // [B, D / 16]
    __shared__ float smem_x[kD];
    __shared__ float smem_red[8];

    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* inp = inp_base + static_cast<size_t>(b) * kD;
    float* dst_f32 = out_normed + static_cast<size_t>(b) * kD;

    uint32_t gw_reg[5];
    #pragma unroll
    for (int t = 0; t < 4; ++t) gw_reg[t] = gamma_bf16_pairs[tid + t * 256];
    gw_reg[4] = (tid < 128) ? gamma_bf16_pairs[tid + 1024] : 0u;

    pdl_wait();
    pdl_trigger();
    inp = pdl_in(inp);

    float sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int i = tid + t * 256;
        float v = inp[i];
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
    for (int t = 0; t < 5; ++t) {
        const int idx = tid + t * 256;
        if (idx < kD / 2) {
            uint32_t gw = gw_reg[t];
            float y0 = __fmul_rn(__fmul_rn(smem_x[idx * 2], k), bf16_to_f32(static_cast<uint16_t>(gw & 0xFFFFu)));
            float y1 = __fmul_rn(__fmul_rn(smem_x[idx * 2 + 1], k), bf16_to_f32(static_cast<uint16_t>(gw >> 16)));
            dst_f32[idx * 2] = y0;
            dst_f32[idx * 2 + 1] = y1;
            smem_x[idx * 2] = y0;
            smem_x[idx * 2 + 1] = y1;
        }
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int lane16 = tid & 15;
    uint32_t* dst_q8 = out_q8_u32 + static_cast<size_t>(b) * (kD >> 2);
    float* dst_sc = out_sc16 + static_cast<size_t>(b) * (kD >> 4);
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
            dst_q8[blk16 * 4 + (lane16 >> 2)] = p4;
        }
        if (lane16 == 0) {
            dst_sc[blk16] = sc;
        }
    }
}

// Coalesced `512B`-Burst Controller Apply (`Grid: (36, n_ctrls * B)`, `Block: 64` = `2` warps):
// Replaces `9`-CTA `128B`-strided reads with `108`-CTA contiguous `LDG.E.128` SMEM bursts (`0-ULP` exact)!
extern "C" __global__ void ink2_ctrl_apply_coalesced_b(
    float* __restrict__ cur_inout_base,       // [n_ctrls, B, D]
    const float* __restrict__ msg_base,       // [n_ctrls, B, D]
    const float* __restrict__ g_vec_base,     // [n_ctrls, B, 64]
    const uint4* __restrict__ gain_bf16_u128, // [n_ctrls, D, 8]
    const uint4* __restrict__ forget_bf16_u128,
    int32_t B) {
    __shared__ float smem_gv[64];
    __shared__ uint4 smem_buf[2][32][9];

    const int tid = threadIdx.x; // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int cb = blockIdx.y;
    const int c_idx = cb / B;
    const int row_base = (blockIdx.x * 2 + warp_id) * 32;
    const int row = row_base + lane;

    const size_t tile_row_offset = (static_cast<size_t>(c_idx) * kD + row_base) * 8u;
    const uint4* g_tile = gain_bf16_u128 + tile_row_offset;
    const uint4* f_tile = forget_bf16_u128 + tile_row_offset;

    uint4 fp_reg[8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 32 + lane;
        smem_buf[warp_id][idx >> 3][idx & 7] = g_tile[idx];
        fp_reg[it] = f_tile[idx];
    }

    pdl_wait();
    pdl_trigger();
    g_vec_base = pdl_in(g_vec_base);
    cur_inout_base = pdl_in_mut(cur_inout_base);
    msg_base = pdl_in(msg_base);

    smem_gv[tid] = g_vec_base[cb * 64 + tid];
    __syncthreads();

    float gain_acc = 0.0f;
    #pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) {
        uint4 gp = smem_buf[warp_id][lane][c8];
        uint32_t gu[4] = {gp.x, gp.y, gp.z, gp.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float gv0 = smem_gv[c8 * 8 + p * 2];
            float gv1 = smem_gv[c8 * 8 + p * 2 + 1];
            gain_acc += bf16_to_f32(static_cast<uint16_t>(gu[p] & 0xFFFFu)) * gv0
                      + bf16_to_f32(static_cast<uint16_t>(gu[p] >> 16)) * gv1;
        }
    }
    __syncwarp();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 32 + lane;
        smem_buf[warp_id][idx >> 3][idx & 7] = fp_reg[it];
    }
    __syncwarp();

    float forget_acc = 0.0f;
    #pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) {
        uint4 fp = smem_buf[warp_id][lane][c8];
        uint32_t fu[4] = {fp.x, fp.y, fp.z, fp.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float gv0 = smem_gv[c8 * 8 + p * 2];
            float gv1 = smem_gv[c8 * 8 + p * 2 + 1];
            forget_acc += bf16_to_f32(static_cast<uint16_t>(fu[p] & 0xFFFFu)) * gv0
                        + bf16_to_f32(static_cast<uint16_t>(fu[p] >> 16)) * gv1;
        }
    }

    float* cur_inout = cur_inout_base + static_cast<size_t>(cb) * kD;
    const float* msg = msg_base + static_cast<size_t>(cb) * kD;
    float c = cur_inout[row];
    float m = msg[row];
    cur_inout[row] = c - ptx_tanh(forget_acc) * c + ptx_tanh(gain_acc) * m;
}

// Unified `G=0` Attention + In-Register `Q8_64` Epilogue (`Grid: (24, B)`, `Block: 256`):
// Eliminates `d_attn_out` DRAM writes/reads and `48` `ink2_quant_q8_64` launches per token/step!
template<bool kInt8, bool PipelineDecode>
__device__ __forceinline__ void gqa_rel_sink_attn_q8(
    const float* __restrict__ qrgs_base,        // [B, qrgs_stride]
    int32_t qrgs_stride,
    const uint32_t* __restrict__ rel_proj_bf16, // [16, 512]
    const uint16_t* __restrict__ k_cache_fp16,  // [kv_cap, 1024]
    const uint16_t* __restrict__ v_cache_fp16,  // [kv_cap, 1024]
    const float* __restrict__ k_scale,          // [kv_cap, 8] INT8 KV scales (unused for FP16)
    const float* __restrict__ v_scale,          // [kv_cap, 8] INT8 KV scales (unused for FP16)
    const int32_t* __restrict__ pos_ptr,
    int32_t kv_cap,
    int32_t is_global,
    uint32_t* __restrict__ out_q8_u32,          // [B, 768]
    float* __restrict__ out_sc64) {             // [B, 48]
    __shared__ float smem_rel[kExtent];
    __shared__ float smem_q[kHd];
    __shared__ float smem_r[kRel];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][kHd];
    __shared__ float smem_qmax[2][2];
    __shared__ float smem_qinv[2];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int kvh = h / 3;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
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

    if (tid < kHd) smem_q[tid] = q_buf[h * kHd + tid];
    if (tid < kRel) smem_r[tid] = r_buf[h * kRel + tid];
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
    const float scale = 0.08838834764831845f;

    float m_w = (warp_id == 0) ? sinks_buf[h] : -1e30f;
    float l_w = (warp_id == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto score = [&](int j, uint64_t kw) {
        float k0 = fp16_bits_to_f32(static_cast<uint16_t>(kw & 0xFFFFu));
        float k1 = fp16_bits_to_f32(static_cast<uint16_t>((kw >> 16) & 0xFFFFu));
        float k2 = fp16_bits_to_f32(static_cast<uint16_t>((kw >> 32) & 0xFFFFu));
        float k3 = fp16_bits_to_f32(static_cast<uint16_t>((kw >> 48) & 0xFFFFu));

        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
        int d = pos - j;
        if (d < kExtent) {
            dot += smem_rel[d];
        }
        return dot;
    };
    auto advance_softmax = [&](float dot, float& alpha, float& p) {
        float m_new = (dot > m_w) ? dot : m_w;
        alpha = ptx_exp(m_w - m_new);
        p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
    };
    auto add_value = [&](uint64_t vw, float alpha, float p) {
        o0 = o0 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vw & 0xFFFFu));
        o1 = o1 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>((vw >> 16) & 0xFFFFu));
        o2 = o2 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>((vw >> 32) & 0xFFFFu));
        o3 = o3 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>((vw >> 48) & 0xFFFFu));
    };
    int j = first + warp_id;
    if constexpr (kInt8) {
        // INT8 KV: same staging as the FP16 path, on raw INT8 words + per-row/head scales.
        // Ring rows without a per-key `%` (see `gqa_attn_split_body`).
        const int ring_off = is_global ? 0 : first - first % kv_cap;
        auto ring_row = [&](int key) {
            const int r = key - ring_off;
            return r < kv_cap ? r : r - kv_cap;
        };
        auto score_i8 = [&](int j, uint32_t kw, float ks) {
            float k0, k1, k2, k3;
            kv_dequant_i8(kw, ks, k0, k1, k2, k3);
            float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
            int d = pos - j;
            if (d < kExtent) {
                dot += smem_rel[d];
            }
            return dot;
        };
        auto add_value_i8 = [&](uint32_t vw, float vs, float alpha, float p) {
            float v0, v1, v2, v3;
            kv_dequant_i8(vw, vs, v0, v1, v2, v3);
            o0 = o0 * alpha + p * v0;
            o1 = o1 * alpha + p * v1;
            o2 = o2 * alpha + p * v2;
            o3 = o3 * alpha + p * v3;
        };
        if constexpr (PipelineDecode) {
            constexpr int steps = leansonic::verified::kInk2Steps8_1520;
            for (; j + (steps - 1) * 8 < n; j += steps * 8) {
                uint32_t keys[steps], values[steps];
                float kscales[steps], vscales[steps], scores[steps];
                #pragma unroll
                for (int i = 0; i < steps; ++i) {
                    const int position = j + i * 8;
                    const int row = ring_row(position);
                    kv_raw_i8(k_cache_fp16, k_scale, row, kvh, lane, keys[i], kscales[i]);
                    kv_raw_i8(v_cache_fp16, v_scale, row, kvh, lane, values[i], vscales[i]);
                }
                #pragma unroll
                for (int i = 0; i < steps; ++i) {
                    scores[i] = score_i8(j + i * 8, keys[i], kscales[i]);
                }
                #pragma unroll
                for (int i = 0; i < steps; ++i) {
                    float alpha, p;
                    advance_softmax(scores[i], alpha, p);
                    add_value_i8(values[i], vscales[i], alpha, p);
                }
            }
        }
        for (; j < n; j += 8) {
            const int slot_row = ring_row(j);
            uint32_t kw, vw;
            float ks, vs;
            kv_raw_i8(k_cache_fp16, k_scale, slot_row, kvh, lane, kw, ks);
            const float dot = score_i8(j, kw, ks);
            float alpha, p;
            advance_softmax(dot, alpha, p);
            kv_raw_i8(v_cache_fp16, v_scale, slot_row, kvh, lane, vw, vs);
            add_value_i8(vw, vs, alpha, p);
        }
    } else {
        if constexpr (PipelineDecode) {
            // Only 24 CTAs serve one token. Issue independent K/V loads and
            // dot products ahead of the sequential online-softmax recurrence.
            constexpr int steps = leansonic::verified::kInk2Steps8_1520;
            for (; j + (steps - 1) * 8 < n; j += steps * 8) {
                uint64_t keys[steps], values[steps];
                float scores[steps];
                #pragma unroll
                for (int i = 0; i < steps; ++i) {
                    const int position = j + i * 8;
                    const int row = is_global ? position : position % kv_cap;
                    const size_t index = static_cast<size_t>(row) * 1024 + kvh * kHd + lane * 4;
                    keys[i] = *reinterpret_cast<const uint64_t*>(k_cache_fp16 + index);
                    values[i] = *reinterpret_cast<const uint64_t*>(v_cache_fp16 + index);
                }
                #pragma unroll
                for (int i = 0; i < steps; ++i) {
                    scores[i] = score(j + i * 8, keys[i]);
                }
                #pragma unroll
                for (int i = 0; i < steps; ++i) {
                    float alpha, p;
                    advance_softmax(scores[i], alpha, p);
                    add_value(values[i], alpha, p);
                }
            }
        }
        auto attend = [&](int key, int slot_row) {
            const uint64_t* kp = reinterpret_cast<const uint64_t*>(
                k_cache_fp16 + static_cast<size_t>(slot_row) * 1024u + kvh * 128);
            uint64_t kw = kp[lane];
            const float dot = score(key, kw);
            float alpha, p;
            advance_softmax(dot, alpha, p);

            const uint64_t* vp = reinterpret_cast<const uint64_t*>(
                v_cache_fp16 + static_cast<size_t>(slot_row) * 1024u + kvh * 128);
            uint64_t vw = vp[lane];
            add_value(vw, alpha, p);
        };
        if constexpr (PipelineDecode) {
            for (; j < n; j += 8) attend(j, is_global ? j : j % kv_cap);
        } else if (is_global || n <= kv_cap) {
            for (; j < n; j += 8) attend(j, j);
        } else {
            // A sliding window spans at most kv_cap rows. Compute its ring
            // offset once, then each physical row needs at most one wrap.
            const int offset = first - first % kv_cap;
            for (; j < n; j += 8) {
                const int row = j - offset;
                attend(j, row < kv_cap ? row : row - kv_cap);
            }
        }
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

    float out_val = 0.0f;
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
        out_val = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * g;
    }
    pdl_trigger();
    quant_head128_epilogue_q8_64(tid, h, b, out_val, smem_qmax, smem_qinv, out_q8_u32, out_sc64);
}

extern "C" __global__ void ink2_gqa_rel_sink_attn_q8_b(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_rel_sink_attn_q8<false, false>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc64);
}

extern "C" __global__ void ink2_gqa_rel_sink_attn_q8_decode(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_rel_sink_attn_q8<false, true>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc64);
}

// INT8-KV instantiations (`LEANSONIC_KV=int8`); the FP16 kernels above keep main's codegen.
extern "C" __global__ void ink2_gqa_rel_sink_attn_q8_b_i8(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_rel_sink_attn_q8<true, false>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc64);
}

extern "C" __global__ void ink2_gqa_rel_sink_attn_q8_decode_i8(
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, const uint32_t* __restrict__ rel_proj_bf16,
    const uint16_t* __restrict__ k_cache_fp16, const uint16_t* __restrict__ v_cache_fp16,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr, int32_t kv_cap, int32_t is_global,
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64) {
    pdl_wait();
    gqa_rel_sink_attn_q8<true, true>(qrgs_base, qrgs_stride, rel_proj_bf16,
        k_cache_fp16, v_cache_fp16, k_scale, v_scale, pos_ptr, kv_cap, is_global, out_q8_u32, out_sc64);
}

// Split-KV Combine + In-Register `Q8_64` Epilogue (`Grid: (24, B)`, `Block: 128`):
extern "C" __global__ void ink2_gqa_attn_combine_q8(
    const float* __restrict__ part_ml,   // [B, 24, G, 2]
    const float* __restrict__ part_o,    // [B, 24, G, 128]
    const float* __restrict__ qrgs_base, // [B, qrgs_stride] (`gate @ 3456`)
    int32_t qrgs_stride,
    int32_t G,
    uint32_t* __restrict__ out_q8_u32,   // [B, 768]
    float* __restrict__ out_sc64) {      // [B, 48]
    __shared__ float smem_qmax[2][2];
    __shared__ float smem_qinv[2];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int dd = threadIdx.x; // 0..127
    const size_t bh = static_cast<size_t>(b) * 24u + h;
    pdl_wait();
    pdl_trigger();
    part_ml = pdl_in(part_ml);
    part_o = pdl_in(part_o);
    qrgs_base = pdl_in(qrgs_base);
    const float* gate_buf = qrgs_base + static_cast<size_t>(b) * qrgs_stride + 3456;

    float m_max = -1e30f;
    for (int g = 0; g < G; ++g) {
        m_max = fmaxf(m_max, part_ml[(bh * G + g) * 2]);
    }
    float denom = 0.0f;
    float sum_d = 0.0f;
    for (int g = 0; g < G; ++g) {
        const float s = ptx_exp(part_ml[(bh * G + g) * 2] - m_max);
        denom += part_ml[(bh * G + g) * 2 + 1] * s;
        sum_d += part_o[(bh * G + g) * kHd + dd] * s;
    }
    const float gt = ptx_sigmoid(gate_buf[h * kHd + dd]);
    const float out_val = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * gt;
    quant_head128_epilogue_q8_64(dd, h, b, out_val, smem_qmax, smem_qinv, out_q8_u32, out_sc64);
}

// Dynamic Active-Split Combine + In-Register `Q8_64` Epilogue (`Grid: (24, B)`, `Block: 128`):
// Reads ONLY the `active_g = clamp(ceil((n - first) / 64), 1, G)` non-empty splits produced by
// `gqa_attn_split_body`, eliminating up to `31/32` (`97%`) empty DRAM partial reads at short context
// while remaining `0-ULP` bit-for-bit identical across Solo (`B=1`) and Speculative Verify (`B<=8`)!
template <bool kMs>
__device__ __forceinline__ void gqa_attn_combine_q8_dyn_body(
    const float* __restrict__ part_ml,   // [B, 24, G, 2]
    const float* __restrict__ part_o,    // [B, 24, G, 128]
    const float* __restrict__ qrgs_base, // [B, qrgs_stride] (`gate @ 3456`)
    int32_t qrgs_stride,
    int32_t G,
    const int32_t* __restrict__ pos_ptr, // kMs: `int2 {pos, seq}` per row (#107)
    int32_t is_global,
    uint32_t* __restrict__ out_q8_u32,   // [B, 768]
    float* __restrict__ out_sc64) {      // [B, 48]
    __shared__ float smem_qmax[2][2];
    __shared__ float smem_qinv[2];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int dd = threadIdx.x; // 0..127
    const size_t bh = static_cast<size_t>(b) * 24u + h;
    pdl_wait();
    pdl_trigger();
    part_ml = pdl_in(part_ml);
    part_o = pdl_in(part_o);
    qrgs_base = pdl_in(qrgs_base);
    pos_ptr = pdl_in(pos_ptr);

    const int pos = kMs ? reinterpret_cast<const int2*>(pos_ptr)[b].x : (*pos_ptr) + b;
    const int n = pos + 1;
    const int first = is_global ? 0 : ((n > kExtent) ? (n - kExtent) : 0);
    const int n_chunks = ((n - first) + 63) >> 6;
    const int active_g = (n_chunks > 1) ? ((n_chunks < G) ? n_chunks : G) : 1;
    const float* gate_buf = qrgs_base + static_cast<size_t>(b) * qrgs_stride + 3456;

    float m_max = -1e30f;
    for (int g = 0; g < active_g; ++g) {
        m_max = fmaxf(m_max, part_ml[(bh * G + g) * 2]);
    }
    float denom = 0.0f;
    float sum_d = 0.0f;
    for (int g = 0; g < active_g; ++g) {
        const float s = ptx_exp(part_ml[(bh * G + g) * 2] - m_max);
        denom += part_ml[(bh * G + g) * 2 + 1] * s;
        sum_d += part_o[(bh * G + g) * kHd + dd] * s;
    }
    const float gt = ptx_sigmoid(gate_buf[h * kHd + dd]);
    const float out_val = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * gt;
    quant_head128_epilogue_q8_64(dd, h, b, out_val, smem_qmax, smem_qinv, out_q8_u32, out_sc64);
}

#define INK2_COMBINE_DYN_PARAMS \
    const float* __restrict__ part_ml, const float* __restrict__ part_o, \
    const float* __restrict__ qrgs_base, int32_t qrgs_stride, int32_t G, \
    const int32_t* __restrict__ pos_ptr, int32_t is_global, \
    uint32_t* __restrict__ out_q8_u32, float* __restrict__ out_sc64
extern "C" __global__ void ink2_gqa_attn_combine_q8_dyn(INK2_COMBINE_DYN_PARAMS) {
    pdl_wait();
    gqa_attn_combine_q8_dyn_body<false>(part_ml, part_o, qrgs_base, qrgs_stride, G, pos_ptr, is_global, out_q8_u32, out_sc64);
}
// Multi-sequence rows (#107): `pos_ptr` points at the `int2 {pos, seq}` row table.
extern "C" __global__ void ink2_gqa_attn_combine_q8_dyn_ms(INK2_COMBINE_DYN_PARAMS) {
    pdl_wait();
    gqa_attn_combine_q8_dyn_body<true>(part_ml, part_o, qrgs_base, qrgs_stride, G, pos_ptr, is_global, out_q8_u32, out_sc64);
}
#undef INK2_COMBINE_DYN_PARAMS

// Causal 4-Tap Short-Conv + Fused Pre-Overwrite Block Save (`save_prev_out` nullable):
extern "C" __global__ void ink2_short_conv4_save(
    const float* __restrict__ cur,
    const float4* __restrict__ w_conv4,
    const float4* __restrict__ dyn_tap,
    float* __restrict__ hist3,
    float* out,
    const float* res_add,
    float* __restrict__ save_prev_out,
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
    out = pdl_in_mut(out);
    res_add = pdl_in(res_add);

    if (save_prev_out != nullptr) {
        save_prev_out[c] = out[c];
    }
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

// Batched Causal 4-Tap Short-Conv + Fused Pre-Overwrite Block Save (`save_prev_base` nullable):
extern "C" __global__ void ink2_short_conv4_save_b(
    const float* __restrict__ cur_base,
    int32_t in_stride,
    const float4* __restrict__ w_conv4,
    const float4* __restrict__ dyn_base,
    int32_t dyn_f4_stride,
    float* __restrict__ hist3,
    float* out_base,
    int32_t out_stride,
    const float* res_base,
    int32_t res_stride,
    float* __restrict__ save_prev_base,
    float* __restrict__ seq_out,
    int32_t channels,
    int32_t B,
    int32_t has_dyn,
    int32_t do_res_add) {
    pdl_wait();
    pdl_trigger();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    if (save_prev_base != nullptr) {
        for (int b = 0; b < B; ++b) {
            save_prev_base[static_cast<size_t>(b) * out_stride + c] =
                out_base[static_cast<size_t>(b) * out_stride + c];
        }
    }
    float* h = hist3 + c * 3;
    float h0 = h[0];
    float h1 = h[1];
    float h2 = h[2];
    if (seq_out != nullptr) {
        seq_out[0 * channels + c] = h0;
        seq_out[1 * channels + c] = h1;
        seq_out[2 * channels + c] = h2;
    }
    const float4 w = w_conv4[c];
    const int head = c >> 7;

    for (int b = 0; b < B; ++b) {
        const float x = cur_base[static_cast<size_t>(b) * in_stride + c];
        if (seq_out != nullptr) {
            seq_out[static_cast<size_t>(3 + b) * channels + c] = x;
        }
        const float4 d = has_dyn ? dyn_base[static_cast<size_t>(b) * dyn_f4_stride + head] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float res = do_res_add ? res_base[static_cast<size_t>(b) * res_stride + c] : 0.0f;
        const float y = eval_conv4_step(w, h0, h1, h2, x, has_dyn, d, do_res_add, res);
        h0 = h1;
        h1 = h2;
        h2 = x;
        out_base[static_cast<size_t>(b) * out_stride + c] = y;
    }

    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// One CTA owns 32 channels and their history. Its eight warps handle disjoint
// token ranges, seeding each range from the three preceding raw input rows.
__device__ __forceinline__ void short_conv4_tiled(
    const float* cur, int in_stride, const float4* weights, const float4* dyn, int dyn_stride,
    float* hist3, float* out, int out_stride, const float* residual, int res_stride,
    float* save_prev, float* seq, int channels, int B, int has_dyn, int do_res_add) {
    __shared__ float initial[3][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int c = blockIdx.x * 32 + lane;
    if (warp == 0 && c < channels) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            initial[j][lane] = hist3[3 * c + j];
            if (seq) seq[j * channels + c] = initial[j][lane];
        }
    }
    __syncthreads(); // capture incoming history before the last warp updates it

    const int span = (B + 7) / 8;
    const int first = warp * span;
    const int end = first + span < B ? first + span : B;
    if (c >= channels || first >= end) return;
    auto preceding = [&](int t) {
        return t < 0 ? initial[t + 3][lane] : cur[static_cast<size_t>(t) * in_stride + c];
    };
    float h0 = preceding(first - 3);
    float h1 = preceding(first - 2);
    float h2 = preceding(first - 1);
    const float4 w = weights[c];
    for (int b = first; b < end; ++b) {
        const size_t dst = static_cast<size_t>(b) * out_stride + c;
        const float x = cur[static_cast<size_t>(b) * in_stride + c];
        if (save_prev) save_prev[dst] = out[dst];
        if (seq) seq[static_cast<size_t>(3 + b) * channels + c] = x;
        const float4 d = has_dyn ? dyn[static_cast<size_t>(b) * dyn_stride + (c >> 7)] : make_float4(0.f, 0.f, 0.f, 0.f);
        const float res = do_res_add ? residual[static_cast<size_t>(b) * res_stride + c] : 0.f;
        out[dst] = eval_conv4_step(w, h0, h1, h2, x, has_dyn, d, do_res_add, res);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (end == B) {
        hist3[3 * c] = h0;
        hist3[3 * c + 1] = h1;
        hist3[3 * c + 2] = h2;
    }
}

extern "C" __global__ void ink2_short_conv4_tiled_b(
    const float* cur, int in_stride, const float4* weights, const float4* dyn, int dyn_stride,
    float* hist3, float* out, int out_stride, const float* residual, int res_stride,
    float* seq, int channels, int B, int has_dyn, int do_res_add) {
    pdl_wait();
    short_conv4_tiled(cur, in_stride, weights, dyn, dyn_stride, hist3, out, out_stride, residual, res_stride,
                      nullptr, seq, channels, B, has_dyn, do_res_add);
}

extern "C" __global__ void ink2_short_conv4_tiled_save_b(
    const float* cur, int in_stride, const float4* weights, const float4* dyn, int dyn_stride,
    float* hist3, float* out, int out_stride, const float* residual, int res_stride,
    float* save_prev, float* seq, int channels, int B, int has_dyn, int do_res_add) {
    pdl_wait();
    short_conv4_tiled(cur, in_stride, weights, dyn, dyn_stride, hist3, out, out_stride, residual, res_stride,
                      save_prev, seq, channels, B, has_dyn, do_res_add);
}

// Fused Prelude Save (`mode == 0`) & Loop Pass Transition (`mode == 1`) (`Grid: (9, B)`, `Block: 256`):
extern "C" __global__ void ink2_loop_pass_setup_b(
    float* __restrict__ cur_buf,            // [B, D]
    float* __restrict__ blocks_buf,         // [6, B, D]
    float* __restrict__ prelude_x_buf,      // [B, D]
    float* __restrict__ prelude_block0_buf, // [B, D]
    float* __restrict__ bank_buf,           // [2, B, D]
    int32_t B,
    int32_t mode) {
    pdl_wait();
    pdl_trigger();
    cur_buf = pdl_in_mut(cur_buf);
    blocks_buf = pdl_in_mut(blocks_buf);
    prelude_x_buf = pdl_in_mut(prelude_x_buf);
    prelude_block0_buf = pdl_in_mut(prelude_block0_buf);
    bank_buf = pdl_in_mut(bank_buf);
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= kD || b >= B) return;
    const size_t bd = static_cast<size_t>(b) * kD + d;
    const size_t plane = static_cast<size_t>(B) * kD;

    if (mode == 0) {
        prelude_x_buf[bd] = cur_buf[bd];
        prelude_block0_buf[bd] = blocks_buf[bd];
    } else {
        bank_buf[bd] = blocks_buf[2u * plane + bd];
        bank_buf[plane + bd] = cur_buf[bd];
        cur_buf[bd] = prelude_x_buf[bd];
        blocks_buf[bd] = prelude_block0_buf[bd];
    }
}

// SM-Wave-Balanced 4-Rows/CTA (`Block: 64` = `2` warps × `2` rows/warp) Planar `Q8_64` `__dp4a` GEMV:
// Eliminates `40%–73%` idle SMs on `wo` (`576` CTAs vs `144`) and `wq_all` (`2,150` CTAs vs `538`)!
extern "C" __global__ void ink2_q8_dp4a_gemv_4r(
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

    const int tid = threadIdx.x; // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int cols16 = cols >> 4;
    const int cols64 = cols >> 6;

    for (int i = tid; i < cols16; i += 64) {
        smem_x[i] = x_q8_u128[i];
    }
    if (tid < cols64) {
        smem_xsc[tid] = x_sc64[tid];
    }
    __syncthreads();

    const int row0 = (blockIdx.x * 2 + warp_id) * 2;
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

// Fused 3-Projection `(Q, K, V)` Planar `Q8_64` `__dp4a` GEMV (`cols = kD = 2304`, `Block: 256` = `16` rows/CTA):
// Collapses `3` separate GEMVs (`wq`, `wk`, `wv`) across `32` `distinct_k_v` visits into `1` `542`-CTA wave!
// Capped at `<= 64` regs (`4` CTAs/SM = `32` warps/SM, matching `c2304` instead of falling to `3` CTAs/SM at `70` regs).
extern "C" __global__ __launch_bounds__(256, 4) void ink2_q8_dp4a_qkv3_gemv(
    const uint4* __restrict__ wq_u128,
    const float* __restrict__ wq_sc64,
    int32_t rows_q,
    float* __restrict__ y_q,
    const uint4* __restrict__ wk_u128,
    const float* __restrict__ wk_sc64,
    int32_t rows_k,
    float* __restrict__ y_k,
    const uint4* __restrict__ wv_u128,
    const float* __restrict__ wv_sc64,
    int32_t rows_v,
    float* __restrict__ y_v,
    const uint4* __restrict__ x_q8_3_u128, // [3, 144]
    const float* __restrict__ x_sc64_3) {  // [3, 36]
    __shared__ uint4 smem_x[144];
    __shared__ float smem_xsc[36];

    const int cta_q = (rows_q + 15) >> 4;
    const int cta_k = (rows_k + 15) >> 4;
    const int bx = blockIdx.x;

    int slot;
    int cta_local;
    int rows;
    const uint4* w_u128;
    const float* w_sc;
    float* y;
    if (bx < cta_q) {
        slot = 0;
        cta_local = bx;
        rows = rows_q;
        w_u128 = wq_u128;
        w_sc = wq_sc64;
        y = y_q;
    } else if (bx < cta_q + cta_k) {
        slot = 1;
        cta_local = bx - cta_q;
        rows = rows_k;
        w_u128 = wk_u128;
        w_sc = wk_sc64;
        y = y_k;
    } else {
        slot = 2;
        cta_local = bx - cta_q - cta_k;
        rows = rows_v;
        w_u128 = wv_u128;
        w_sc = wv_sc64;
        y = y_v;
    }

    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (cta_local * 8 + warp_id) * 2;
    const bool has_row0 = (row0 < rows);
    const bool has_row1 = (row0 + 1 < rows);
    const bool tail16 = (lane < 16);

    uint4 w0[4], w1[4];
    float ws0[4], ws1[4];
    uint4 w0_4 = make_uint4(0u, 0u, 0u, 0u), w1_4 = w0_4;
    float ws0_4 = 0.0f, ws1_4 = 0.0f;
    if (has_row0) {
        const uint4* w_r0 = w_u128 + static_cast<size_t>(row0) * 144u;
        const uint4* w_r1 = has_row1 ? (w_r0 + 144u) : w_r0;
        const float* s_r0 = w_sc + static_cast<size_t>(row0) * 36u;
        const float* s_r1 = has_row1 ? (s_r0 + 36u) : s_r0;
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
    x_q8_3_u128 = pdl_in(x_q8_3_u128);
    x_sc64_3 = pdl_in(x_sc64_3);

    const uint4* x_q8 = x_q8_3_u128 + slot * 144;
    const float* x_sc = x_sc64_3 + slot * 36;
    if (tid < 144) {
        smem_x[tid] = x_q8[tid];
    }
    if (tid < 36) {
        smem_xsc[tid] = x_sc[tid];
    }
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
        y[row0] = acc0;
        if (has_row1) y[row0 + 1] = acc1;
    }
}

// 1-Row/Warp Fused 3-Projection `(Q, K, V)` Planar `Q8_64` `__dp4a` GEMV (`Block: 256` = `8` rows/CTA,
// `<= 40` regs -> `6` CTAs/SM = `48` warps/SM = `660` CTAs/wave on PRO 5000, `0-ULP` exact!):
extern "C" __global__ __launch_bounds__(256, 5) void ink2_q8_dp4a_qkv3_gemv_r1(
    const uint4* __restrict__ wq_u128,
    const float* __restrict__ wq_sc64,
    int32_t rows_q,
    float* __restrict__ y_q,
    const uint4* __restrict__ wk_u128,
    const float* __restrict__ wk_sc64,
    int32_t rows_k,
    float* __restrict__ y_k,
    const uint4* __restrict__ wv_u128,
    const float* __restrict__ wv_sc64,
    int32_t rows_v,
    float* __restrict__ y_v,
    const uint4* __restrict__ x_q8_3_u128, // [3, 144]
    const float* __restrict__ x_sc64_3) {  // [3, 36]
    __shared__ uint4 smem_x[144];
    __shared__ float smem_xsc[36];

    const int cta_q = (rows_q + 7) >> 3;
    const int cta_k = (rows_k + 7) >> 3;
    const int bx = blockIdx.x;

    int slot;
    int cta_local;
    int rows;
    const uint4* w_u128;
    const float* w_sc;
    float* y;
    if (bx < cta_q) {
        slot = 0;
        cta_local = bx;
        rows = rows_q;
        w_u128 = wq_u128;
        w_sc = wq_sc64;
        y = y_q;
    } else if (bx < cta_q + cta_k) {
        slot = 1;
        cta_local = bx - cta_q;
        rows = rows_k;
        w_u128 = wk_u128;
        w_sc = wk_sc64;
        y = y_k;
    } else {
        slot = 2;
        cta_local = bx - cta_q - cta_k;
        rows = rows_v;
        w_u128 = wv_u128;
        w_sc = wv_sc64;
        y = y_v;
    }

    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = cta_local * 8 + warp_id;
    const bool has_row = (row < rows);
    const bool tail16 = (lane < 16);

    uint4 w0[4];
    float ws0[4];
    uint4 w0_4 = make_uint4(0u, 0u, 0u, 0u);
    float ws0_4 = 0.0f;
    if (has_row) {
        const uint4* w_r0 = w_u128 + static_cast<size_t>(row) * 144u;
        const float* s_r0 = w_sc + static_cast<size_t>(row) * 36u;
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
    x_q8_3_u128 = pdl_in(x_q8_3_u128);
    x_sc64_3 = pdl_in(x_sc64_3);

    const uint4* x_q8 = x_q8_3_u128 + slot * 144;
    const float* x_sc = x_sc64_3 + slot * 36;
    if (tid < 144) smem_x[tid] = x_q8[tid];
    if (tid < 36) smem_xsc[tid] = x_sc[tid];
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
        y[row] = acc0;
    }
}

// SM-Wave-Balanced 2-Warps/CTA (`Grid: 1152`, `Block: 64`) NVFP4 `__dp4a` MoE Down:
// Eliminates the `288`-CTA (`240 + 48`) 2-wave stall on 240-SM `RTX PRO 5000` (`5` CTAs/SM co-resident)!
extern "C" __global__ void ink2_moe_nvfp4_dp4a_down_2w(
    const uint4* __restrict__ w2_u128,     // [128, 2304, 36]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 18]
    const float* __restrict__ a2,          // [128]
    const uint4* __restrict__ act_q8_u128, // [8, 72]
    const float* __restrict__ act_sc16,    // [8, 72]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    float* __restrict__ moe_out) {         // [2304]
    pdl_wait();
    __shared__ uint4 smem_aq[8 * 72];      // 9,216 B
    __shared__ float smem_asc[8 * 72];     // 2,304 B

    const int tid = threadIdx.x; // 0..63
    for (int i = tid; i < 8 * 72; i += 64) {
        smem_aq[i] = act_q8_u128[i];
        smem_asc[i] = act_sc16[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 2 + warp_id;
    if (row >= kD) return;

    float sum_y = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int ex = sel_ids[k];
        const size_t r_idx = static_cast<size_t>(ex) * kD + row;
        float dot = warp_dot_nvfp4_dp4a_u128_row<false>(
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

// SM-Wave-Balanced 2-Warps/CTA (`Grid: 1152`, `Block: 64`) MXFP8 MoE Down:
extern "C" __global__ void ink2_moe_mxfp8_down_2w(
    const uint4* __restrict__ w2_u128,
    const uint32_t* __restrict__ s2_u32,
    const float4* __restrict__ act4,
    const int32_t* __restrict__ sel_ids,
    const float* __restrict__ sel_wts,
    float* __restrict__ moe_out) {
    pdl_wait();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp_id;
    if (row >= kD) return;

    float sum_y = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int ex = sel_ids[k];
        const size_t r_idx = static_cast<size_t>(ex) * kD + row;
        float dot = warp_dot_mxfp8_u128_row<false>(
            w2_u128 + r_idx * 72u,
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

// Fused Dual K+V Causal 4-Tap Short-Conv (`Grid: (4, 2)`, `Block: 256` -> `-48` launches/tok!):
extern "C" __global__ void ink2_short_conv4_kv2(
    const float* __restrict__ cur_k,
    const float4* __restrict__ w_k,
    const float4* __restrict__ dyn_k,
    float* __restrict__ hist_k,
    float* __restrict__ out_k,
    const float* __restrict__ cur_v,
    const float4* __restrict__ w_v,
    const float4* __restrict__ dyn_v,
    float* __restrict__ hist_v,
    float* __restrict__ out_v,
    int32_t has_dyn) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const bool is_v = (blockIdx.y != 0);
    const float4* w_conv4 = is_v ? w_v : w_k;
    const float4 w = (c < 1024) ? w_conv4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    pdl_wait();
    pdl_trigger();
    if (c >= 1024) return;

    const float* cur = pdl_in(is_v ? cur_v : cur_k);
    const float4* dyn_tap = pdl_in(is_v ? dyn_v : dyn_k);
    float* hist3 = pdl_in_mut(is_v ? hist_v : hist_k);
    float* out = is_v ? out_v : out_k;

    const float x = cur[c];
    float* h = hist3 + c * 3;
    const float h0 = h[0];
    const float h1 = h[1];
    const float h2 = h[2];
    const float4 d = has_dyn ? dyn_tap[c >> 7] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    h[0] = h1;
    h[1] = h2;
    h[2] = x;

    out[c] = eval_conv4_step(w, h0, h1, h2, x, has_dyn, d, 0, 0.0f);
}

// ============================================================================
// 17b. `v0.8.0` Solo Decode `short_conv4` Producer-Consumer Fusions (`#106`)
//      & Speculative Verify (`1 <= B <= 8`) Active-Expert `0-ULP` MoE (`#104`)
// ============================================================================

// Fused K+V `short_conv4` + Q/R/K Clip + V RMSNorm + KV Cache Write (`Grid: (5, 1)`, `Block: 256`, `0 B` SMEM):
// Eliminates `ink2_short_conv4_kv2` (`-48` launches/tok) and `d_k_conv`/`d_v_conv` DRAM round-trips (`0-ULP` exact).
extern "C" __global__ void ink2_kv_conv4_prep_cache(
    float* __restrict__ q_buf,                 // [24 * 128]
    float* __restrict__ r_buf,                 // [24 * 16]
    const float* __restrict__ k_raw,           // [1024 (+ 32 if global)]
    const float4* __restrict__ w_k,            // [1024]
    float* __restrict__ hist_k,                // [1024 * 3]
    const float* __restrict__ v_raw,           // [1024 (+ 32 if global)]
    const float4* __restrict__ w_v,            // [1024]
    float* __restrict__ hist_v,                // [1024 * 3]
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
    float4 w_conv[4];
    if (g_warp < 24) {
        const uint32_t* qc = q_clip_bf16 + g_warp * 64;
        cp0 = qc[lane * 2];
        cp1 = qc[lane * 2 + 1];
        if (lane < 8) {
            rp = (r_clip_bf16 + g_warp * 8)[lane];
        }
    } else if (g_warp < 40) {
        const bool is_v = (g_warp >= 32);
        const int h = is_v ? (g_warp - 32) : (g_warp - 24);
        const float4* wc_base = (is_v ? w_v : w_k) + h * 128 + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_conv[j] = wc_base[j];
        }
    }

    pdl_wait();
    pdl_trigger();
    q_buf = pdl_in_mut(q_buf);
    r_buf = pdl_in_mut(r_buf);
    k_raw = pdl_in(k_raw);
    hist_k = pdl_in_mut(hist_k);
    v_raw = pdl_in(v_raw);
    hist_v = pdl_in_mut(hist_v);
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
        const int kh = g_warp - 24;
        const int c_base = kh * 128 + lane * 4;
        const float4 dk = is_global
            ? reinterpret_cast<const float4*>(k_raw + 1024)[kh]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float kv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c_base + j;
            const float x = k_raw[c];
            float* h = hist_k + c * 3;
            const float h0 = h[0], h1 = h[1], h2 = h[2];
            h[0] = h1;
            h[1] = h2;
            h[2] = x;
            kv[j] = eval_conv4_step(w_conv[j], h0, h1, h2, x, is_global, dk, 0, 0.0f);
        }
        float k_sq = warp_sum(__fadd_rn(
            __fmaf_rn(kv[1], kv[1], __fmul_rn(kv[0], kv[0])),
            __fmaf_rn(kv[3], kv[3], __fmul_rn(kv[2], kv[2]))));
        float k_f = 22.627416997969522f * ptx_rcp(ptx_sqrt(k_sq) + 1e-6f);
        if (k_f > 1.0f) k_f = 1.0f;
        kv_store4(k_cache_fp16, k_scale, cache_row, kh, lane,
                  kv[0] * k_f, kv[1] * k_f, kv[2] * k_f, kv[3] * k_f);
    } else if (g_warp < 40) {
        const int vh = g_warp - 32;
        const int c_base = vh * 128 + lane * 4;
        const float4 dv = is_global
            ? reinterpret_cast<const float4*>(v_raw + 1024)[vh]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float vv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c_base + j;
            const float x = v_raw[c];
            float* h = hist_v + c * 3;
            const float h0 = h[0], h1 = h[1], h2 = h[2];
            h[0] = h1;
            h[1] = h2;
            h[2] = x;
            vv[j] = eval_conv4_step(w_conv[j], h0, h1, h2, x, is_global, dv, 0, 0.0f);
        }
        float v_sq = warp_sum(__fadd_rn(
            __fmaf_rn(vv[1], vv[1], __fmul_rn(vv[0], vv[0])),
            __fmaf_rn(vv[3], vv[3], __fmul_rn(vv[2], vv[2]))));
        float v_inv = ptx_rsqrt(v_sq * (1.0f / 128.0f) + 1e-6f);
        kv_store4(v_cache_fp16, v_scale, cache_row, vh, lane,
                  vv[0] * v_inv, vv[1] * v_inv, vv[2] * v_inv, vv[3] * v_inv);
    }
}

// Fused `wo` `c3072` GEMV + `attn_sconv` + Pre-Overwrite Block Save (`Grid: (144, 1)`, `Block: 256`, `3,264 B` SMEM):
// Eliminates `ink2_short_conv4_save` (`-48` launches/tok) and `d_wo_out` DRAM round-trips (`0-ULP` exact).
extern "C" __global__ void ink2_wo_conv4_save_c3072(
    const uint4* __restrict__ w_q8_u128,   // [2304, 192]
    const float* __restrict__ w_sc64,      // [2304, 48]
    const uint4* __restrict__ x_q8_u128,   // [192]
    const float* __restrict__ x_sc64,      // [48]
    const float4* __restrict__ w_conv4,    // [2304]
    float* __restrict__ hist3,             // [2304 * 3]
    float* __restrict__ cur_inout,         // [2304]
    float* __restrict__ save_prev_out,     // nullable (`d_blocks[blk]` when `is_block_start`)
    int32_t do_res_add) {
    constexpr int kCols16 = leansonic::verified::kInk2Cols16Q_1520;
    constexpr int kCols64 = leansonic::verified::kInk2Cols64Q_1520;
    constexpr int kIters = leansonic::verified::kInk2ItersQ_1520;
    __shared__ uint4 smem_x[kCols16];
    __shared__ float smem_xsc[kCols64];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp_id) * 2; // 144 * 16 = 2304 exact

    uint4 w0[kIters], w1[kIters];
    float ws0[kIters], ws1[kIters];
    const uint4* w_r0 = w_q8_u128 + static_cast<size_t>(row0) * kCols16;
    const uint4* w_r1 = w_r0 + kCols16;
    const float* s_r0 = w_sc64 + static_cast<size_t>(row0) * kCols64;
    const float* s_r1 = s_r0 + kCols64;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int c16 = lane + 32 * i;
        w0[i] = w_r0[c16];
        w1[i] = w_r1[c16];
        ws0[i] = s_r0[c16 >> 2];
        ws1[i] = s_r1[c16 >> 2];
    }
    const float4 wc = (lane < 2) ? w_conv4[row0 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    pdl_wait();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc64 = pdl_in(x_sc64);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);

    if (tid < kCols16) smem_x[tid] = x_q8_u128[tid];
    if (tid < kCols64) smem_xsc[tid] = x_sc64[tid];
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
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

        int d1 = __dp4a(static_cast<int>(w1[i].x), static_cast<int>(xq.x), 0);
        d1 = __dp4a(static_cast<int>(w1[i].y), static_cast<int>(xq.y), d1);
        d1 = __dp4a(static_cast<int>(w1[i].z), static_cast<int>(xq.z), d1);
        d1 = __dp4a(static_cast<int>(w1[i].w), static_cast<int>(xq.w), d1);
        acc1 = __fmaf_rn(static_cast<float>(d1), __fmul_rn(ws1[i], xsc), acc1);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    const float x1 = __shfl_sync(0xffffffffu, acc1, 0);
    pdl_trigger();

    if (lane < 2) {
        const int c = row0 + lane;
        const float x = (lane == 0) ? acc0 : x1;
        if (save_prev_out != nullptr) {
            save_prev_out[c] = cur_inout[c];
        }
        const float res = do_res_add ? cur_inout[c] : 0.0f;
        float* h = hist3 + c * 3;
        const float h0 = h[0], h1 = h[1], h2 = h[2];
        h[0] = h1;
        h[1] = h2;
        h[2] = x;
        cur_inout[c] = eval_conv4_step(wc, h0, h1, h2, x, 0, make_float4(0.0f, 0.0f, 0.0f, 0.0f), do_res_add, res);
    }
}

// Fused Expert-Parallel NVFP4 MoE Down + `mlp_sconv` + Residual Add (`Grid: 1152`, `Block: 256`, `64 B` SMEM):
// Eliminates `mlp_sconv` (`-44` launches/tok) and `d_moe_y` DRAM round-trips (`0-ULP` exact).
template<bool PackedScales, class Weight> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_down_xw_conv_impl(
    const Weight* __restrict__ weights, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3, float* __restrict__ cur_inout);
extern "C" __global__ __launch_bounds__(256, 5) void ink2_moe_nvfp4_dp4a_down_xw_conv(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3, float* __restrict__ cur_inout) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_down_xw_conv_impl<false>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, sel_ids, sel_wts, w_conv4, hist3, cur_inout);
}
extern "C" __global__ __launch_bounds__(256, 5) void ink2_moe_nvfp4_dp4a_down_xw_conv_packed_scales(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3, float* __restrict__ cur_inout) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_down_xw_conv_impl<true>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, sel_ids, sel_wts, w_conv4, hist3, cur_inout);
}
extern "C" __global__ __launch_bounds__(256, 5) void ink2_moe_ternary_dp4a_down_xw_conv_packed_scales(
    const uint2* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3, float* __restrict__ cur_inout) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_down_xw_conv_impl<true>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, sel_ids, sel_wts, w_conv4, hist3, cur_inout);
}
template<bool PackedScales, class Weight> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_down_xw_conv_impl(
    const Weight* __restrict__ weights,     // [128, 2304, 36]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 18]
    const float* __restrict__ a2,          // [128]
    const uint4* __restrict__ act_q8_u128, // [8, 72]
    const float* __restrict__ act_sc16,    // [8, 72]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    const float4* __restrict__ w_conv4,    // [2304]
    float* __restrict__ hist3,             // [2304 * 3]
    float* __restrict__ cur_inout) {       // [2304]
    constexpr int kRows = leansonic::verified::kInk2Rows2_1520;
    __shared__ float smem_dot[kRows][kTopK];

    const int tid = threadIdx.x;
    const int k = tid >> 5;
    const int lane = tid & 31;
    const int ex = ld_ca_i32(sel_ids + k);
    const int row0 = blockIdx.x * kRows;
    const bool tail = lane < 4;

    Weight pk_a[kRows] = {}, pk_b[kRows] = {};
    uint32_t sc_a[kRows] = {}, sc_b[kRows] = {};
    const uint64_t evict_pol = make_l2_evict_first_policy();
    if ((ex & 0x40000000) == 0) {
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const size_t r_idx = static_cast<size_t>(ex) * kD + (row0 + r);
            const Weight* row_u128 = weights + r_idx * 36u;
            const size_t sc_start = r_idx * 18u;
            pk_a[r] = ld_stream_ef_weight(row_u128 + lane, evict_pol);
            sc_a[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + (lane >> 1), evict_pol);
            if (tail) {
                const int u16_b = lane + 32;
                pk_b[r] = ld_stream_ef_weight(row_u128 + u16_b, evict_pol);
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
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);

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
        const int c = row0 + tid;
        const float4 wc = w_conv4[c];
        const float res = cur_inout[c];
        float* h = hist3 + c * 3;
        const float h0 = h[0], h1 = h[1], h2 = h[2];
        h[0] = h1;
        h[1] = h2;
        h[2] = sum_y;
        cur_inout[c] = eval_conv4_step(wc, h0, h1, h2, sum_y, 0, make_float4(0.0f, 0.0f, 0.0f, 0.0f), 1, res);
    }
}

// Fused Expert-Parallel MXFP8 MoE Down + `mlp_sconv` + Residual Add (`Grid: 1152`, `Block: 256`, `64 B` SMEM):
// Eliminates `mlp_sconv` (`-4` launches/tok) and `d_moe_y` DRAM round-trips (`0-ULP` exact).
INK2_INDEXED_KERNEL(ink2_moe_mxfp8_down_xw_conv, , (
    const uint4* __restrict__ w2_u128,     // [128, 2304, 72]
    const uint32_t* __restrict__ s2_u32,   // [128, 2304, 9]
    const float4* __restrict__ act4,       // [8, 288]
    const int32_t* __restrict__ sel_ids,   // [8]
    const float* __restrict__ sel_wts,     // [8]
    const float4* __restrict__ w_conv4,    // [2304]
    float* __restrict__ hist3,             // [2304 * 3]
    float* __restrict__ cur_inout),        // [2304]
    (w2_u128, s2_u32, act4, sel_ids, sel_wts, w_conv4, hist3, cur_inout)) {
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
    pdl_trigger();
    act4 = pdl_in(act4);
    sel_wts = pdl_in(sel_wts);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);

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
    if (tid < kRows) {
        float sum_y = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kTopK; ++kk) {
            sum_y = __fmaf_rn(smem_dot[tid][kk], sel_wts[kk], sum_y);
        }
        const int c = row0 + tid;
        const float4 wc = w_conv4[c];
        const float res = cur_inout[c];
        float* h = hist3 + c * 3;
        const float h0 = h[0], h1 = h[1], h2 = h[2];
        h[0] = h1;
        h[1] = h2;
        h[2] = sum_y;
        cur_inout[c] = eval_conv4_step(wc, h0, h1, h2, sum_y, 0, make_float4(0.0f, 0.0f, 0.0f, 0.0f), 1, res);
    }
}

// Active-Expert Grouping + Compaction (`Grid: 1`, `Block: 128`, `1 <= B <= 64`):
// Builds `exp_counts`/`exp_toks`/`exp_pairs` AND writes compacted active expert IDs into
// `active_exps[0 .. n_active)` (`-1` for `[n_active .. 127]`) in deterministic ascending order.
extern "C" __global__ void ink2_build_expert_groups_active_b(
    const int32_t* __restrict__ sel_ids, // [B * 8]
    int32_t* __restrict__ exp_counts,    // [128]
    int32_t* __restrict__ exp_toks,      // [128, 64]
    int32_t* __restrict__ exp_pairs,     // [128, 64]
    int32_t* __restrict__ active_exps,   // [128]
    int32_t B) {
    pdl_wait();
    pdl_trigger();
    __shared__ int32_t smem_sel[leansonic::verified::kInk2RouterActiveMaxPairs1710];
    __shared__ int32_t sm_wcnt[4];

    const int ex = threadIdx.x; // 0..127
    const int warp = ex >> 5;
    const int lane = ex & 31;
    const int total_pairs = B * 8;
    for (int i = ex; i < total_pairs; i += 128) {
        smem_sel[i] = sel_ids[i];
    }
    __syncthreads();

    int cnt = 0;
    int32_t* dst_tok = exp_toks + ex * 64;
    int32_t* dst_pair = exp_pairs + ex * 64;
    for (int p = 0; p < total_pairs; ++p) {
        if (smem_sel[p] == ex) {
            dst_tok[cnt] = p >> 3;
            dst_pair[cnt] = p;
            ++cnt;
        }
    }
    exp_counts[ex] = cnt;

    const bool active = (cnt > 0);
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (lane == 0) {
        sm_wcnt[warp] = __popc(mask);
    }
    __syncthreads();

    int base = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < warp) base += sm_wcnt[w];
    }
    const int total_active = sm_wcnt[0] + sm_wcnt[1] + sm_wcnt[2] + sm_wcnt[3];
    if (active) {
        const int dst = base + __popc(mask & ((1u << lane) - 1u));
        active_exps[dst] = ex;
    }
    if (total_active + ex < 128) {
        active_exps[total_active + ex] = -1;
    }
}

// Speculative verify (`1 <= B <= 8`): `ink2_router_topk8_b` (warp `w` = token `w`) followed by
// `ink2_build_expert_groups_active_b` (threads `0..127` = experts) in one CTA, reading the
// selected ids from shared memory. Same per-token top-8 and the same grouping order.
// `Grid (1, 1)`, `Block 256`.
extern "C" __global__ void ink2_router_topk8_groups_b(
    const float* __restrict__ logits128_base, // [B, 128]
    const float* __restrict__ bias128,        // [128]
    int32_t* __restrict__ sel_ids_base,       // [B, 8]
    float* __restrict__ sel_wts_base,         // [B, 8]
    int32_t* __restrict__ exp_counts,         // [128]
    int32_t* __restrict__ exp_toks,           // [128, 64]
    int32_t* __restrict__ exp_pairs,          // [128, 64]
    int32_t* __restrict__ active_exps,        // [128]
    int32_t B) {
    pdl_wait();
    pdl_trigger();
    __shared__ int smem_ids[8][8];
    __shared__ float smem_ps[8][8];
    __shared__ int32_t smem_sel[64];
    __shared__ int32_t sm_wcnt[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < B) {
        router_topk8_row(logits128_base, bias128, sel_ids_base, sel_wts_base, smem_ids[warp],
                         smem_ps[warp], warp, lane);
        if (lane < 8) smem_sel[warp * 8 + lane] = smem_ids[warp][lane];
    }
    __syncthreads();
    if (tid >= 128) return;

    const int ex = tid;
    const int total_pairs = B * 8;
    int cnt = 0;
    int32_t* dst_tok = exp_toks + ex * 64;
    int32_t* dst_pair = exp_pairs + ex * 64;
    for (int p = 0; p < total_pairs; ++p) {
        if (smem_sel[p] == ex) {
            dst_tok[cnt] = p >> 3;
            dst_pair[cnt] = p;
            ++cnt;
        }
    }
    exp_counts[ex] = cnt;

    const bool active = (cnt > 0);
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (lane == 0) {
        sm_wcnt[warp] = __popc(mask);
    }
    // Only the 128 expert threads remain: named barrier 1 instead of `__syncthreads()`.
    asm volatile("bar.sync 1, 128;" ::: "memory");

    int base = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < warp) base += sm_wcnt[w];
    }
    const int total_active = sm_wcnt[0] + sm_wcnt[1] + sm_wcnt[2] + sm_wcnt[3];
    if (active) {
        const int dst = base + __popc(mask & ((1u << lane) - 1u));
        active_exps[dst] = ex;
    }
    if (total_active + ex < 128) {
        active_exps[total_active + ex] = -1;
    }
}

// Fused Verify `wo` (`c3072`) + `attn_sconv` + Pre-Overwrite Block Save + `seq_out` (`Grid: (288, 1)`, `Block: 256`):
// `3` CTAs/SM (`330` CTA slots >= `288` blocks = single wave on PRO 5000, `13,056 B` SMEM, `64 KiB` L1),
// completely eliminating `ink2_short_conv4_save_b` (`-48` launches/step) and `wo_out` DRAM round-trips (`0-ULP` exact!).
extern "C" __global__ void __launch_bounds__(256, 3) ink2_wo_conv4_save_c3072_r8_b8(
    const uint4* __restrict__ w_q8_u128,   // [2304, 192]
    const float* __restrict__ w_sc64,      // [2304, 48]
    const uint4* __restrict__ x_q8_u128,   // [B, 192]
    const float* __restrict__ x_sc64,      // [B, 48]
    const float4* __restrict__ w_conv4,    // [2304]
    float* __restrict__ hist3,             // [2304 * 3]
    float* __restrict__ cur_inout,         // [B, 2304]
    float* __restrict__ save_prev_base,    // nullable (`[B, 2304]`)
    float* __restrict__ seq_out,           // nullable (`[11, 2304]`)
    int32_t B,
    int32_t do_res_add) {
    __shared__ uint4 smem_x[4][192];   // 12,288 B
    __shared__ float smem_xsc[4][48];  //    768 B -> 13,056 B (`3` CTAs/SM!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id; // 288 * 8 = 2304 exact

    const uint4* wr = w_q8_u128 + static_cast<size_t>(row) * 192;
    const float* sr = w_sc64 + static_cast<size_t>(row) * 48;
    uint4 w0[6];
    float ws0[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int c16 = lane + 32 * i;
        w0[i] = wr[c16];
        ws0[i] = sr[c16 >> 2];
    }
    const float4 wc = (lane == 0) ? w_conv4[row] : make_float4(0.f, 0.f, 0.f, 0.f);

    pdl_wait();
    pdl_trigger();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc64 = pdl_in(x_sc64);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);

    float h0 = 0.f, h1 = 0.f, h2 = 0.f;
    if (lane == 0) {
        h0 = hist3[row * 3 + 0];
        h1 = hist3[row * 3 + 1];
        h2 = hist3[row * 3 + 2];
        if (seq_out != nullptr) {
            seq_out[0 * kD + row] = h0;
            seq_out[1 * kD + row] = h1;
            seq_out[2 * kD + row] = h2;
        }
    }

    for (int base_t = 0; base_t < B; base_t += 4) {
        if (base_t > 0) __syncthreads();
        const int chunk = min(4, B - base_t);
        for (int t = 0; t < chunk; ++t) {
            if (tid < 192) smem_x[t][tid] = x_q8_u128[static_cast<size_t>(base_t + t) * 192 + tid];
            if (tid < 48) smem_xsc[t][tid] = x_sc64[static_cast<size_t>(base_t + t) * 48 + tid];
        }
        __syncthreads();

        float a[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int c16 = lane + 32 * i;
            const int c64 = c16 >> 2;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < chunk) {
                    const uint4 xq = smem_x[t][c16];
                    const float xs = smem_xsc[t][c64];
                    const int d0 = dp4a_u128(w0[i], xq);
                    a[t] = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws0[i], xs), a[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < chunk) {
                const float x = warp_sum(a[t]);
                if (lane == 0) {
                    const int b = base_t + t;
                    const size_t idx = static_cast<size_t>(b) * kD + row;
                    const float prev = cur_inout[idx];
                    if (save_prev_base != nullptr) {
                        save_prev_base[idx] = prev;
                    }
                    if (seq_out != nullptr) {
                        seq_out[static_cast<size_t>(3 + b) * kD + row] = x;
                    }
                    const float res = do_res_add ? prev : 0.0f;
                    const float y = eval_conv4_step(
                        wc, h0, h1, h2, x, 0, make_float4(0.f, 0.f, 0.f, 0.f), do_res_add, res);
                    h0 = h1;
                    h1 = h2;
                    h2 = x;
                    cur_inout[idx] = y;
                }
            }
        }
    }
    if (lane == 0) {
        hist3[row * 3 + 0] = h0;
        hist3[row * 3 + 1] = h1;
        hist3[row * 3 + 2] = h2;
    }
}

// Fused Solo + Verify `wo` (`c3072`, `W_q8_16` x `X_2term`) + `attn_sconv` + Block Save + `seq_out` (`Grid: (288, 1)`, `Block: 256`):
// `4` CTAs/SM (`320` CTA slots on 80-SM PRO 4500 & `440` on 110-SM PRO 5000 >= `288` CTAs = SINGLE WAVE on both!).
extern "C" __global__ void __launch_bounds__(256, 4) ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8(
    const uint4* __restrict__ w_q8_u128,      // [2304, 192]
    const uint16_t* __restrict__ w_sc16_bf16, // [2304, 192]
    const uint4* __restrict__ x_q8_u128,      // [B, 2, 192]
    const float* __restrict__ x_sc16,         // [B, 2, 192]
    const float4* __restrict__ w_conv4,       // [2304]
    float* __restrict__ hist3,                // [2304 * 3]
    float* __restrict__ cur_inout,            // [B, 2304]
    float* __restrict__ save_prev_base,       // nullable (`[B, 2304]`)
    float* __restrict__ seq_out,              // nullable (`[11, 2304]`)
    int32_t B,
    int32_t do_res_add) {
    __shared__ uint4 smem_x[2][2][192];   // 12,288 B
    __shared__ float smem_xsc[2][2][192]; //  3,072 B -> 15,360 B (`4` CTAs/SM!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id; // 288 * 8 = 2304 exact

    const uint4* wr = w_q8_u128 + static_cast<size_t>(row) * 192u;
    const uint16_t* sr = w_sc16_bf16 + static_cast<size_t>(row) * 192u;
    uint4 w0[6];
    float ws0[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int c16 = lane + 32 * i;
        w0[i] = wr[c16];
        ws0[i] = bf16_to_f32(sr[c16]);
    }
    const float4 wc = (lane == 0) ? w_conv4[row] : make_float4(0.f, 0.f, 0.f, 0.f);

    pdl_wait();
    pdl_trigger();
    x_q8_u128 = pdl_in(x_q8_u128);
    x_sc16 = pdl_in(x_sc16);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);

    float h0 = 0.f, h1 = 0.f, h2 = 0.f;
    if (lane == 0) {
        h0 = hist3[row * 3 + 0];
        h1 = hist3[row * 3 + 1];
        h2 = hist3[row * 3 + 2];
        if (seq_out != nullptr) {
            seq_out[0 * kD + row] = h0;
            seq_out[1 * kD + row] = h1;
            seq_out[2 * kD + row] = h2;
        }
    }

    for (int base_t = 0; base_t < B; base_t += 2) {
        if (base_t > 0) __syncthreads();
        const int chunk = min(2, B - base_t);
        for (int t = 0; t < chunk; ++t) {
            const uint4* x_src = x_q8_u128 + static_cast<size_t>(base_t + t) * 384u;
            const float* s_src = x_sc16 + static_cast<size_t>(base_t + t) * 384u;
            for (int idx = tid; idx < 384; idx += 256) {
                const int term = idx >= 192 ? 1 : 0;
                const int col = idx >= 192 ? (idx - 192) : idx;
                smem_x[t][term][col] = x_src[idx];
                smem_xsc[t][term][col] = s_src[idx];
            }
        }
        __syncthreads();

        float a[2] = {0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int c16 = lane + 32 * i;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t < chunk) {
                    const int d_hi = dp4a_u128(w0[i], smem_x[t][0][c16]);
                    const int d_lo = dp4a_u128(w0[i], smem_x[t][1][c16]);
                    const float x_dot = __fmaf_rn(
                        static_cast<float>(d_lo),
                        smem_xsc[t][1][c16],
                        __fmul_rn(static_cast<float>(d_hi), smem_xsc[t][0][c16]));
                    a[t] = __fmaf_rn(ws0[i], x_dot, a[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (t < chunk) {
                const float x = warp_sum(a[t]);
                if (lane == 0) {
                    const int b = base_t + t;
                    const size_t idx = static_cast<size_t>(b) * kD + row;
                    const float prev = cur_inout[idx];
                    if (save_prev_base != nullptr) {
                        save_prev_base[idx] = prev;
                    }
                    if (seq_out != nullptr) {
                        seq_out[static_cast<size_t>(3 + b) * kD + row] = x;
                    }
                    const float res = do_res_add ? prev : 0.0f;
                    const float y = eval_conv4_step(
                        wc, h0, h1, h2, x, 0, make_float4(0.f, 0.f, 0.f, 0.f), do_res_add, res);
                    h0 = h1;
                    h1 = h2;
                    h2 = x;
                    cur_inout[idx] = y;
                }
            }
        }
    }
    if (lane == 0) {
        hist3[row * 3 + 0] = h0;
        hist3[row * 3 + 1] = h1;
        hist3[row * 3 + 2] = h2;
    }
}

// Single-Pass All-8-Token BF16 Router GEMV (`Grid: (128, 1)`, `Block: 32`, `0 B` SMEM -> `120 KiB` L1):
// Reads `router_w` (`589 KiB`) ONCE across all `B <= 8` tokens instead of twice (`ceil(8/4) = 2`), `0-ULP` exact!
extern "C" __global__ void ink2_bf16_gemv_router_b8(
    const uint4* __restrict__ w_bf16_u128, // [128, 288]
    const float4* __restrict__ x4_base,    // [B, 576]
    float* __restrict__ y_base,            // [B, 128]
    int32_t B) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const uint4* w_row = w_bf16_u128 + static_cast<size_t>(row) * 288u;
    constexpr int kIters = leansonic::verified::kInk2Iters288Div32_1520;
    uint4 w[kIters];
    #pragma unroll
    for (int i = 0; i < kIters; ++i) w[i] = w_row[lane + 32 * i];

    pdl_wait();
    pdl_trigger();
    x4_base = pdl_in(x4_base);
    #pragma unroll 1
    for (int t = 0; t < B; ++t) {
        const float4* x4 = x4_base + static_cast<size_t>(t) * 576u;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < kIters; ++i) {
            const int c8 = lane + 32 * i;
            acc = accum_bf16_8(acc, w[i], x4[c8 * 2], x4[c8 * 2 + 1]);
        }
        acc = warp_sum(acc);
        if (lane == 0) y_base[t * kExp + row] = acc;
    }
}

// Parallel `O(1)` Rank-Count Router Top-8 + Active-Expert Groups (`Grid: (1, 1)`, `Block: 1024`):
// Preloads `bias128` before `pdl_wait()`, ranks all `B <= 64 x 128` experts in `16`-token SMEM tiles
// (`19,472 B` user SMEM -> `32 KiB` carveout, `96 KiB` L1), and writes `(sel_ids, sel_wts)` +
// `(active_exps, exp_counts, exp_toks, exp_pairs)` (`0-ULP` exact!).
extern "C" __global__ void __launch_bounds__(1024, 1) ink2_router_topk8_groups_par_b(
    const float* __restrict__ logits128_base, // [B, 128]
    const float* __restrict__ bias128,        // [128]
    int32_t* __restrict__ sel_ids_base,       // [B, 8]
    float* __restrict__ sel_wts_base,         // [B, 8]
    int32_t* __restrict__ exp_counts,         // [128]
    int32_t* __restrict__ exp_toks,           // [128, 64]
    int32_t* __restrict__ exp_pairs,          // [128, 64]
    int32_t* __restrict__ active_exps,        // [128]
    int32_t B) {
    __shared__ alignas(16) float sm_s[16][128];
    __shared__ float sm_p[16][128];
    __shared__ int smem_ids[16][8];
    __shared__ float smem_ps[16][8];
    __shared__ int32_t smem_sel[leansonic::verified::kInk2RouterActiveMaxPairs1710];
    __shared__ int32_t sm_wcnt[4];

    const int tid = threadIdx.x;
    const int tok0 = tid >> 7;  // 0..7
    const int ex = tid & 127;   // 0..127
    const float b_val = bias128[ex];

    pdl_wait();
    pdl_trigger();
    logits128_base = pdl_in(logits128_base);

    for (int t_base = 0; t_base < B; t_base += 16) {
        if (t_base > 0) __syncthreads();
        const int chunk = min(16, B - t_base);
        for (int tok = tok0; tok < chunk; tok += 8) {
            const float p = ptx_sigmoid(logits128_base[(t_base + tok) * kExp + ex]);
            sm_s[tok][ex] = p + b_val;
            sm_p[tok][ex] = p;
        }
        __syncthreads();

        for (int tok = tok0; tok < chunk; tok += 8) {
            const float my_s = sm_s[tok][ex];
            int cnt = 0;
            #pragma unroll
            for (int u = 0; u < 32; ++u) {
                const int j0 = u * 4;
                const float4 v = *reinterpret_cast<const float4*>(&sm_s[tok][j0]);
                cnt += (v.x > my_s || (v.x == my_s && j0 + 0 < ex)) ? 1 : 0;
                cnt += (v.y > my_s || (v.y == my_s && j0 + 1 < ex)) ? 1 : 0;
                cnt += (v.z > my_s || (v.z == my_s && j0 + 2 < ex)) ? 1 : 0;
                cnt += (v.w > my_s || (v.w == my_s && j0 + 3 < ex)) ? 1 : 0;
            }
            if (cnt < 8) {
                smem_ids[tok][cnt] = ex;
                smem_ps[tok][cnt] = sm_p[tok][ex];
                smem_sel[(t_base + tok) * 8 + cnt] = ex;
            }
        }
        __syncthreads();

        if (tid < 128) {
            const int t = tid >> 3;
            const int k = tid & 7;
            if (t < chunk) {
                float sum_p = 1e-20f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum_p = __fadd_rn(sum_p, smem_ps[t][j]);
                }
                const float inv = __fmul_rn(8.0f, ptx_rcp(sum_p));
                const int out_idx = (t_base + t) * 8 + k;
                sel_ids_base[out_idx] = smem_ids[t][k];
                sel_wts_base[out_idx] = __fmul_rn(smem_ps[t][k], inv);
            }
        }
    }
    const int warp_id = tid >> 5;
    int gcnt = 0;
    unsigned mask = 0u;
    if (warp_id >= 4 && warp_id < 8) {
        const int ge = tid - 128; // 0..127
        const int gwarp = warp_id - 4;
        const int total_pairs = B * 8;
        int32_t* dst_tok = exp_toks + ge * 64;
        int32_t* dst_pair = exp_pairs + ge * 64;
        for (int p = 0; p < total_pairs; ++p) {
            if (smem_sel[p] == ge) {
                dst_tok[gcnt] = p >> 3;
                dst_pair[gcnt] = p;
                ++gcnt;
            }
        }
        exp_counts[ge] = gcnt;

        mask = __ballot_sync(0xffffffffu, gcnt > 0);
        if ((tid & 31) == 0) {
            sm_wcnt[gwarp] = __popc(mask);
        }
    }
    __syncthreads();

    if (warp_id >= 4 && warp_id < 8) {
        const int ge = tid - 128;
        const int gwarp = warp_id - 4;
        const int lane = tid & 31;
        int base = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < gwarp) base += sm_wcnt[w];
        }
        const int total_active = sm_wcnt[0] + sm_wcnt[1] + sm_wcnt[2] + sm_wcnt[3];
        if (gcnt > 0) {
            const int dst = base + __popc(mask & ((1u << lane) - 1u));
            active_exps[dst] = ge;
        }
        if (total_active + ge < 128) {
            active_exps[total_active + ge] = -1;
        }
    }
}

// Active-Expert Register-Cached Half-Warp NVFP4 / 2-Bit Ternary Gate/Up + Fused `Q8_16` Epilogue (`1 <= B <= 8`):
// `Grid: (72, min(128, B * 8))`, `Block: 512`, `__launch_bounds__(512, 2)` (`2` CTAs/SM = `32` warps/SM, `<= 8,976 B` SMEM, `96-120 KiB` L1!).
// - Uses `StageMajor` `512B` contiguous slab coalescing (`physical_row` / `index` + `partial` transpose) so `w13`
//   never scatters across `8 KiB` strides, plus `L1::no_allocate` + `L2::evict_first` streaming weight loads.
// - Supports both 4-bit `NVFP4` (`uint4`) and direct 2-bit `Ternary` (`uint2`, zero scratch expansion!),
//   matching `fused_gate_up_q8` (`M = 1`) bit-for-bit (`0.0000-ULP`).
template<bool PackedScales, bool StageMajor = false, class Weight = uint4>
__device__ __forceinline__ void verify_gate_up_q8(
    const Weight* __restrict__ w13_u128,       // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,      // [128, 2304, 36]
    const float* __restrict__ a13,             // [128]
    const uint4* __restrict__ x_q8_u128,       // [B, 144]
    const float* __restrict__ x_sc16,          // [B, 144]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_toks,      // [128, 64]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    uint32_t* __restrict__ out_q8_u32,         // [B * 8, 288]
    float* __restrict__ out_sc16) {
    pdl_trigger();
    const int ex = active_exps[blockIdx.y];
    if (ex < 0) return;
    const int cnt = exp_counts[ex];
    if (cnt <= 0) return;

    constexpr int kTileT = StageMajor ? leansonic::verified::kInk2Toks4_1520 : leansonic::verified::kInk2Toks8_1520;
    __shared__ float smem_ch[kTileT][16];
    __shared__ int32_t smem_pairs[kTileT];

    const int warp_id = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;      // 0..31
    const int physical_row = (warp_id & 8) * 2 + (lane >> 1);
    const int row_in_block = StageMajor
        ? (physical_row & 16) + ((physical_row & 7) << 1) + ((physical_row >> 3) & 1)
        : warp_id * 2 + (lane >> 4);
    const int index = StageMajor ? (warp_id & 7) * 2 + (lane & 1) : (lane & 15);
    const int blk16 = blockIdx.x;           // 0..71
    const int channel = blk16 * 16 + (row_in_block >> 1);
    const bool tail8 = (index < 8);
    const size_t row = (static_cast<size_t>(ex) * kFf + channel) * 2u + (row_in_block & 1);
    const uint64_t evict_pol = make_l2_evict_first_policy();
    auto weight = [&](unsigned u) {
        if constexpr (StageMajor) {
            return ld_stream_ef_weight(w13_u128 + gate_stage_offset(row, u), evict_pol);
        } else {
            return ld_stream_ef_weight(w13_u128 + (row * 72u + u), evict_pol);
        }
    };
    const unsigned sc_start = static_cast<unsigned>(row * 36u);
    const float alpha_scaled = a13[ex] * (1.0f / 2688.0f);

    const Weight pk0 = weight(index);
    const Weight pk1 = weight(index + 16);
    const Weight pk2 = weight(index + 32);
    const Weight pk3 = weight(index + 48);
    Weight pk4{};
    if (tail8) {
        pk4 = weight(index + 64);
    }
    const uint32_t sc0 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + (index >> 1), evict_pol);
    const uint32_t sc1 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 16) >> 1), evict_pol);
    const uint32_t sc2 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 32) >> 1), evict_pol);
    const uint32_t sc3 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 48) >> 1), evict_pol);
    const uint32_t sc4 = tail8 ? expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 64) >> 1), evict_pol) : 0u;

    auto step_u16 = [](float acc, int u16, const Weight& pk16, uint32_t sc_word,
                       const uint4* xq16, const float* xsc16) {
        const int sh = (u16 & 1) * 16;
        const float s0 = __fmul_rn(e4m3_byte_to_f32((sc_word >> sh) & 0xFFu) * 0.5f, xsc16[u16 * 2]);
        const float s1 = __fmul_rn(e4m3_byte_to_f32((sc_word >> (sh + 8)) & 0xFFu) * 0.5f, xsc16[u16 * 2 + 1]);
        const uint4 xq0 = xq16[u16 * 2];
        const uint4 xq1 = xq16[u16 * 2 + 1];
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

    for (int t_base = 0; t_base < cnt; t_base += kTileT) {
        if (t_base > 0) __syncthreads();
        const int tile_t = min(kTileT, cnt - t_base);
        if (threadIdx.x < tile_t) {
            smem_pairs[threadIdx.x] = exp_pairs[ex * 64 + t_base + threadIdx.x];
        }
        if constexpr (StageMajor) {
            __shared__ float partial[kTileT][32][17];
            for (int t = 0; t < tile_t; ++t) {
                const int tok = exp_toks[ex * 64 + t_base + t];
                const uint4* xq_tok = x_q8_u128 + static_cast<size_t>(tok) * 144u;
                const float* xs_tok = x_sc16 + static_cast<size_t>(tok) * 144u;

                float lo = step_u16(0.0f, index, pk0, sc0, xq_tok, xs_tok);
                lo = step_u16(lo, index + 32, pk2, sc2, xq_tok, xs_tok);
                if (tail8) {
                    lo = step_u16(lo, index + 64, pk4, sc4, xq_tok, xs_tok);
                }
                float hi = step_u16(0.0f, index + 16, pk1, sc1, xq_tok, xs_tok);
                hi = step_u16(hi, index + 48, pk3, sc3, xq_tok, xs_tok);
                partial[t][row_in_block][index] = __fadd_rn(lo, hi);
            }
            __syncthreads();
            for (int t = 0; t < tile_t; ++t) {
                float dot = partial[t][warp_id * 2 + (lane >> 4)][lane & 15];
                #pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, mask));
                }
                dot = __fmul_rn(dot, alpha_scaled);
                const float u = __shfl_sync(0xffffffffu, dot, 16);
                if (lane == 0) {
                    const float g = dot;
                    smem_ch[t][warp_id] =
                        4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
                }
            }
        } else {
            for (int t = 0; t < tile_t; ++t) {
                const int tok = exp_toks[ex * 64 + t_base + t];
                const uint4* xq_tok = x_q8_u128 + static_cast<size_t>(tok) * 144u;
                const float* xs_tok = x_sc16 + static_cast<size_t>(tok) * 144u;

                float lo = step_u16(0.0f, index, pk0, sc0, xq_tok, xs_tok);
                lo = step_u16(lo, index + 32, pk2, sc2, xq_tok, xs_tok);
                if (tail8) {
                    lo = step_u16(lo, index + 64, pk4, sc4, xq_tok, xs_tok);
                }
                float hi = step_u16(0.0f, index + 16, pk1, sc1, xq_tok, xs_tok);
                hi = step_u16(hi, index + 48, pk3, sc3, xq_tok, xs_tok);

                float dot = __fadd_rn(lo, hi);
                #pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, mask));
                }
                dot = __fmul_rn(dot, alpha_scaled);
                const float u = __shfl_sync(0xffffffffu, dot, 16);
                if (lane == 0) {
                    const float g = dot;
                    smem_ch[t][warp_id] =
                        4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
                }
            }
        }
        __syncthreads();

        if (warp_id < tile_t) {
            const int pair = smem_pairs[warp_id];
            const float v = (lane < 16) ? smem_ch[warp_id][lane] : 0.0f;
            float amax = fabsf(v);
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            }
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            int q = __float2int_rn(v * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
            const uint32_t p4 = qb
                | (__shfl_sync(0xffffffffu, qb, (lane + 1) & 15) << 8)
                | (__shfl_sync(0xffffffffu, qb, (lane + 2) & 15) << 16)
                | (__shfl_sync(0xffffffffu, qb, (lane + 3) & 15) << 24);
            if (lane < 16 && (lane & 3) == 0) {
                out_q8_u32[static_cast<size_t>(pair) * 288u + blk16 * 4 + (lane >> 2)] = p4;
            }
            if (lane == 0) {
                out_sc16[static_cast<size_t>(pair) * 72u + blk16] = sc;
            }
        }
    }
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_verify_up_half_q8, (
    const uint4* __restrict__ w13_u128,        // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,      // [128, 2304, 36]
    const float* __restrict__ a13,             // [128]
    const uint4* __restrict__ x_q8_u128,       // [B, 144]
    const float* __restrict__ x_sc16,          // [B, 144]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_toks,      // [128, 64]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    uint32_t* __restrict__ out_q8_u32,         // [B * 8, 288]
    float* __restrict__ out_sc16),             // [B * 8, 72]
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16)) {
    verify_gate_up_q8<PackedScales, false>(w13_u128, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16);
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_verify_up_stage_q8, (
    const uint4* __restrict__ w13_u128,        // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,      // [128, 2304, 36]
    const float* __restrict__ a13,             // [128]
    const uint4* __restrict__ x_q8_u128,       // [B, 144]
    const float* __restrict__ x_sc16,          // [B, 144]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_toks,      // [128, 64]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    uint32_t* __restrict__ out_q8_u32,         // [B * 8, 288]
    float* __restrict__ out_sc16),             // [B * 8, 72]
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16)) {
    verify_gate_up_q8<PackedScales, true>(w13_u128, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16);
}

INK2_SCALE_KERNEL_LB(ink2_moe_ternary_dp4a_verify_up_half_q8, 512, 2, (
    const uint2* __restrict__ w13_u128,        // [128, 2304, 72]
    const uint32_t* __restrict__ s13_u32,      // [128, 2304, 36]
    const float* __restrict__ a13,             // [128]
    const uint4* __restrict__ x_q8_u128,       // [B, 144]
    const float* __restrict__ x_sc16,          // [B, 144]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_toks,      // [128, 64]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    uint32_t* __restrict__ out_q8_u32,         // [B * 8, 288]
    float* __restrict__ out_sc16),             // [B * 8, 72]
    (w13_u128, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16)) {
    verify_gate_up_q8<PackedScales, false>(w13_u128, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16);
}

// =================================================================================================
// Issue #1711: 16 GB Sub-Layer Dual-Tier Hot-Expert VRAM Pool + Coalesced Cold-Only PCIe Staging
// =================================================================================================

// Copies ONLY cold-miss (`slot_lut[ex] < 0`) NVFP4 `w13` experts (`165,888` `uint4`s = `2,654,208 B`
// each) from `HostPinned` into `cold_stage[s, 165888]` (`0` PCIe bytes for hot VRAM hits or `ex < 0`),
// while thread `(0, s)` optionally records per-layer expert hit telemetry (`0-ULP` non-greedy counter).
// `Grid: (32..64, n_slots)`, `Block: 256`.
extern "C" __global__ void __launch_bounds__(256, 4) ink2_stage_cold_nvfp4_w13_b(
    const uint4* __restrict__ host_w13,      // [128, 165888]
    const int32_t* __restrict__ ids,         // [n_slots]: sel_ids (`B=1`) or active_exps + off (`B>=2`)
    const int32_t* __restrict__ slot_lut,    // [128]: `>= 0` GDDR7 pool slot, `-1` HostPinned
    uint4* __restrict__ cold_stage,          // [n_slots, 165888]
    uint32_t* __restrict__ hit_counts) {     // nullable [128]
    pdl_wait();
    const int s = static_cast<int>(blockIdx.y);
    const int ex = ids[s];
    if (ex >= 0 && ex < kExp && blockIdx.x == 0 && threadIdx.x == 0 && hit_counts != nullptr) {
        atomicAdd(hit_counts + ex, 1u);
    }
    if (ex < 0 || ex >= kExp || slot_lut[ex] >= 0) {
        pdl_trigger();
        return;
    }
    constexpr uint32_t kExpU128 = leansonic::verified::kInk2PoolExpU128_1738; // 165,888 uint4s = 2,654,208 B
    const uint4* src = host_w13 + static_cast<size_t>(ex) * kExpU128;
    uint4* dst = cold_stage + static_cast<size_t>(s) * kExpU128;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < kExpU128; i += stride) {
        dst[i] = src[i];
    }
    pdl_trigger();
}

template<bool PackedScales>
__device__ __forceinline__ void fused_gate_up_lut_q8_1711(
    const uint4* __restrict__ pool_w13_u128, // [K_pool, 2304, 72]
    const uint4* __restrict__ cold_w13_u128, // [8, 2304, 72]
    const int32_t* __restrict__ slot_lut,    // [128]
    const uint32_t* __restrict__ s13_u32,    // [128, 2304, 36]
    const float* __restrict__ a13,           // [128]
    const uint4* __restrict__ x_q8_u128,     // [144]
    const float* __restrict__ x_sc16,        // [144]
    const int32_t* __restrict__ sel_ids,     // [8]
    uint32_t* __restrict__ out_q8_u32,       // [8, 288]
    float* __restrict__ out_sc16) {          // [8, 72]
    __shared__ uint4 smem_xq[144];
    __shared__ float smem_xsc[144];
    __shared__ float smem_ch[16];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_in_block = warp_id * 2 + (lane >> 4);
    const int index = lane & 15;
    const int blk16 = blockIdx.x;
    const int channel = blk16 * 16 + (row_in_block >> 1);
    const int k = blockIdx.y;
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
    const int slot = slot_lut[ex];
    const float alpha = a13[ex];
    const uint64_t evict_pol = make_l2_evict_first_policy();
    constexpr size_t kExpU128 = leansonic::verified::kInk2PoolExpU128_1738;
    const uint4* exp_base = (slot >= 0)
        ? (pool_w13_u128 + static_cast<size_t>(slot) * kExpU128)
        : (cold_w13_u128 + static_cast<size_t>(k) * kExpU128);
    const size_t local_row = static_cast<size_t>(channel) * 2u + (row_in_block & 1);
    const size_t scale_row = (static_cast<size_t>(ex) * kFf + channel) * 2u + (row_in_block & 1);
    auto weight = [&](unsigned u) {
        return ld_stream_ef_weight(exp_base + (local_row * 72u + u), evict_pol);
    };
    const unsigned sc_off = static_cast<unsigned>(scale_row * 36u);

    const uint4 pk0 = weight(index);
    const uint4 pk1 = weight(index + 16);
    const uint4 pk2 = weight(index + 32);
    const uint4 pk3 = weight(index + 48);
    uint4 pk4 = make_uint4(0u, 0u, 0u, 0u);
    if (has4) pk4 = weight(index + 64);

    const uint32_t sc0 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + (index >> 1), evict_pol);
    const uint32_t sc1 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + ((index + 16) >> 1), evict_pol);
    const uint32_t sc2 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + ((index + 32) >> 1), evict_pol);
    const uint32_t sc3 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + ((index + 48) >> 1), evict_pol);
    const uint32_t sc4 = has4 ? expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_off + ((index + 64) >> 1), evict_pol) : 0u;

    __syncthreads();

    float lo = accum_nvfp4_dp4a_u128_step(0.0f, pk0, sc0, index, smem_xq, smem_xsc);
    lo = accum_nvfp4_dp4a_u128_step(lo, pk2, sc2, index + 32, smem_xq, smem_xsc);
    if (has4) lo = accum_nvfp4_dp4a_u128_step(lo, pk4, sc4, index + 64, smem_xq, smem_xsc);
    float hi = accum_nvfp4_dp4a_u128_step(0.0f, pk1, sc1, index + 16, smem_xq, smem_xsc);
    hi = accum_nvfp4_dp4a_u128_step(hi, pk3, sc3, index + 48, smem_xq, smem_xsc);

    float dot = lo + hi;
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, mask);
    }
    dot *= alpha * (1.0f / 2688.0f);
    const float u = __shfl_sync(0xffffffffu, dot, 16);
    if (lane == 0) {
        const float g = dot;
        smem_ch[warp_id] = 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
    }
    __syncthreads();
    pdl_trigger();
    if (warp_id == 0) {
        const float v = (lane < 16) ? smem_ch[lane] : 0.0f;
        float amax = fabsf(v);
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        }
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        const uint32_t p4 = qb
            | (__shfl_sync(0xffffffffu, qb, (lane + 1) & 15) << 8)
            | (__shfl_sync(0xffffffffu, qb, (lane + 2) & 15) << 16)
            | (__shfl_sync(0xffffffffu, qb, (lane + 3) & 15) << 24);
        if (lane < 16 && (lane & 3) == 0) {
            out_q8_u32[(k * 288) + blk16 * 4 + (lane >> 2)] = p4;
        }
        if (lane == 0) {
            out_sc16[(k * 72) + blk16] = sc;
        }
    }
}

INK2_SCALE_KERNEL_LB(ink2_moe_nvfp4_dp4a_up_lut_q8, 512, 2, (
    const uint4* __restrict__ pool_w13_u128,
    const uint4* __restrict__ cold_w13_u128,
    const int32_t* __restrict__ slot_lut,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ x_q8_u128,
    const float* __restrict__ x_sc16,
    const int32_t* __restrict__ sel_ids,
    uint32_t* __restrict__ out_q8_u32,
    float* __restrict__ out_sc16),
    (pool_w13_u128, cold_w13_u128, slot_lut, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16)) {
    fused_gate_up_lut_q8_1711<PackedScales>(
        pool_w13_u128, cold_w13_u128, slot_lut, s13_u32, a13, x_q8_u128, x_sc16, sel_ids, out_q8_u32, out_sc16);
}

template<bool PackedScales>
__device__ __forceinline__ void verify_gate_up_lut_q8_1711(
    const uint4* __restrict__ pool_w13_u128,   // [K_pool, 2304, 72]
    const uint4* __restrict__ cold_w13_u128,   // [tile_slots, 2304, 72]
    const int32_t* __restrict__ slot_lut,      // [128]
    const uint32_t* __restrict__ s13_u32,      // [128, 2304, 36]
    const float* __restrict__ a13,             // [128]
    const uint4* __restrict__ x_q8_u128,       // [B, 144]
    const float* __restrict__ x_sc16,          // [B, 144]
    const int32_t* __restrict__ active_exps,   // [tile_slots] (offset pointer `active_exps + a_off`)
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_toks,      // [128, 64]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    uint32_t* __restrict__ out_q8_u32,         // [B * 8, 288]
    float* __restrict__ out_sc16) {            // [B * 8, 72]
    pdl_wait();
    pdl_trigger();
    const int s = static_cast<int>(blockIdx.y);
    const int ex = active_exps[s];
    if (ex < 0) return;
    const int cnt = exp_counts[ex];
    if (cnt <= 0) return;

    constexpr int kTileT = leansonic::verified::kInk2Toks8_1520;
    __shared__ float smem_ch[kTileT][16];
    __shared__ int32_t smem_pairs[kTileT];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_block = warp_id * 2 + (lane >> 4);
    const int index = lane & 15;
    const int blk16 = blockIdx.x;
    const int channel = blk16 * 16 + (row_in_block >> 1);
    const bool tail8 = (index < 8);

    const int slot = slot_lut[ex];
    constexpr size_t kExpU128 = leansonic::verified::kInk2PoolExpU128_1738;
    const uint4* exp_base = (slot >= 0)
        ? (pool_w13_u128 + static_cast<size_t>(slot) * kExpU128)
        : (cold_w13_u128 + static_cast<size_t>(s) * kExpU128);
    const size_t local_row = static_cast<size_t>(channel) * 2u + (row_in_block & 1);
    const size_t scale_row = (static_cast<size_t>(ex) * kFf + channel) * 2u + (row_in_block & 1);
    const uint64_t evict_pol = make_l2_evict_first_policy();
    auto weight = [&](unsigned u) {
        return ld_stream_ef_weight(exp_base + (local_row * 72u + u), evict_pol);
    };
    const unsigned sc_start = static_cast<unsigned>(scale_row * 36u);
    const float alpha_scaled = a13[ex] * (1.0f / 2688.0f);

    const uint4 pk0 = weight(index);
    const uint4 pk1 = weight(index + 16);
    const uint4 pk2 = weight(index + 32);
    const uint4 pk3 = weight(index + 48);
    uint4 pk4 = make_uint4(0u, 0u, 0u, 0u);
    if (tail8) pk4 = weight(index + 64);

    const uint32_t sc0 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + (index >> 1), evict_pol);
    const uint32_t sc1 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 16) >> 1), evict_pol);
    const uint32_t sc2 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 32) >> 1), evict_pol);
    const uint32_t sc3 = expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 48) >> 1), evict_pol);
    const uint32_t sc4 = tail8 ? expert_scale_word_ef<PackedScales, 6, 64>(s13_u32, sc_start + ((index + 64) >> 1), evict_pol) : 0u;

    auto step_u16 = [](float acc, int u16, const uint4& pk16, uint32_t sc_word,
                       const uint4* xq16, const float* xsc16) {
        const int sh = (u16 & 1) * 16;
        const float s0 = __fmul_rn(e4m3_byte_to_f32((sc_word >> sh) & 0xFFu) * 0.5f, xsc16[u16 * 2]);
        const float s1 = __fmul_rn(e4m3_byte_to_f32((sc_word >> (sh + 8)) & 0xFFu) * 0.5f, xsc16[u16 * 2 + 1]);
        const uint4 xq0 = xq16[u16 * 2];
        const uint4 xq1 = xq16[u16 * 2 + 1];
        int d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x & 0xFFFFu)), static_cast<int>(xq0.x), 0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.x >> 16)), static_cast<int>(xq0.y), d0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y & 0xFFFFu)), static_cast<int>(xq0.z), d0);
        d0 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.y >> 16)), static_cast<int>(xq0.w), d0);
        int d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z & 0xFFFFu)), static_cast<int>(xq1.x), 0);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.z >> 16)), static_cast<int>(xq1.y), d1);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w & 0xFFFFu)), static_cast<int>(xq1.z), d1);
        d1 = __dp4a(static_cast<int>(decode_4x_e2m1_nibbles16_to_2x_s8(pk16.w >> 16)), static_cast<int>(xq1.w), d1);
        return __fmaf_rn(static_cast<float>(d1), s1, __fmaf_rn(static_cast<float>(d0), s0, acc));
    };

    for (int t_base = 0; t_base < cnt; t_base += kTileT) {
        if (t_base > 0) __syncthreads();
        const int tile_t = min(kTileT, cnt - t_base);
        if (threadIdx.x < tile_t) {
            smem_pairs[threadIdx.x] = exp_pairs[ex * 64 + t_base + threadIdx.x];
        }
        for (int t = 0; t < tile_t; ++t) {
            const int tok = exp_toks[ex * 64 + t_base + t];
            const uint4* xq_tok = x_q8_u128 + static_cast<size_t>(tok) * 144u;
            const float* xs_tok = x_sc16 + static_cast<size_t>(tok) * 144u;
            float lo = step_u16(0.0f, index, pk0, sc0, xq_tok, xs_tok);
            lo = step_u16(lo, index + 32, pk2, sc2, xq_tok, xs_tok);
            if (tail8) lo = step_u16(lo, index + 64, pk4, sc4, xq_tok, xs_tok);
            float hi = step_u16(0.0f, index + 16, pk1, sc1, xq_tok, xs_tok);
            hi = step_u16(hi, index + 48, pk3, sc3, xq_tok, xs_tok);
            float dot = __fadd_rn(lo, hi);
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, mask));
            }
            dot = __fmul_rn(dot, alpha_scaled);
            const float u = __shfl_sync(0xffffffffu, dot, 16);
            if (lane == 0) {
                const float g = dot;
                smem_ch[t][warp_id] = 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
            }
        }
        __syncthreads();
        if (warp_id < tile_t) {
            const int pair = smem_pairs[warp_id];
            const float v = (lane < 16) ? smem_ch[warp_id][lane] : 0.0f;
            float amax = fabsf(v);
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            }
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
            int q = __float2int_rn(v * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
            const uint32_t p4 = qb
                | (__shfl_sync(0xffffffffu, qb, (lane + 1) & 15) << 8)
                | (__shfl_sync(0xffffffffu, qb, (lane + 2) & 15) << 16)
                | (__shfl_sync(0xffffffffu, qb, (lane + 3) & 15) << 24);
            if (lane < 16 && (lane & 3) == 0) {
                out_q8_u32[static_cast<size_t>(pair) * 288u + blk16 * 4 + (lane >> 2)] = p4;
            }
            if (lane == 0) {
                out_sc16[static_cast<size_t>(pair) * 72u + blk16] = sc;
            }
        }
    }
}

INK2_SCALE_KERNEL(ink2_moe_nvfp4_dp4a_verify_up_lut_q8, (
    const uint4* __restrict__ pool_w13_u128,
    const uint4* __restrict__ cold_w13_u128,
    const int32_t* __restrict__ slot_lut,
    const uint32_t* __restrict__ s13_u32,
    const float* __restrict__ a13,
    const uint4* __restrict__ x_q8_u128,
    const float* __restrict__ x_sc16,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    const int32_t* __restrict__ exp_pairs,
    uint32_t* __restrict__ out_q8_u32,
    float* __restrict__ out_sc16),
    (pool_w13_u128, cold_w13_u128, slot_lut, s13_u32, a13, x_q8_u128, x_sc16, active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16)) {
    verify_gate_up_lut_q8_1711<PackedScales>(
        pool_w13_u128, cold_w13_u128, slot_lut, s13_u32, a13, x_q8_u128, x_sc16,
        active_exps, exp_counts, exp_toks, exp_pairs, out_q8_u32, out_sc16);
}

// Active-Expert Register-Cached NVFP4 / 2-Bit Ternary MoE Down (`Grid: (288, min(128, B * 8))`, `Block: 256`):
// Kept for multi-sequence (`ms_rows != 0`) verify rounds; upgraded with `Pre-pdl_wait` `L1::no_allocate` + `L2::evict_first`.
template<bool PackedScales, class Weight = uint4> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_verify_down_impl(
    const Weight* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, float* __restrict__ pair_y);
extern "C" __global__ void ink2_moe_nvfp4_dp4a_verify_down(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, float* __restrict__ pair_y) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_verify_down_impl<false>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, active_exps, exp_counts, exp_pairs, pair_y);
}
extern "C" __global__ void ink2_moe_nvfp4_dp4a_verify_down_packed_scales(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, float* __restrict__ pair_y) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_verify_down_impl<true>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, active_exps, exp_counts, exp_pairs, pair_y);
}
extern "C" __global__ void ink2_moe_ternary_dp4a_verify_down_packed_scales(
    const uint2* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, float* __restrict__ pair_y) {
    // Executes `pdl_wait()` inside `_impl` after prefetching `w2` weights.
    ink2_moe_nvfp4_dp4a_verify_down_impl<true>(w2_u128, s2_u32, a2, act_q8_u128, act_sc16, active_exps, exp_counts, exp_pairs, pair_y);
}
template<bool PackedScales, class Weight> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_verify_down_impl(
    const Weight* __restrict__ w2_u128,        // [128, 2304, 36]
    const uint32_t* __restrict__ s2_u32,       // [128, 2304, 18]
    const float* __restrict__ a2,              // [128]
    const uint4* __restrict__ act_q8_u128,     // [B * 8, 72]
    const float* __restrict__ act_sc16,        // [B * 8, 72]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    float* __restrict__ pair_y) {              // [B * 8, 2304]
    const int ex = ld_ca_i32(active_exps + blockIdx.y);
    if (ex < 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const int cnt = ld_ca_i32(exp_counts + ex);
    if (cnt <= 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id; // 288 * 8 = 2304 exact
    const bool tail = (lane < 4);
    const size_t r_idx = static_cast<size_t>(ex) * kD + row;
    const Weight* row_u128 = w2_u128 + r_idx * 36u;
    const size_t sc_start = r_idx * 18u;
    const float expert_scale = a2[ex] * (1.0f / 2688.0f);
    const uint64_t evict_pol = make_l2_evict_first_policy();

    Weight pk_a{}, pk_b{};
    uint32_t sc_a = 0u, sc_b = 0u;
    if ((ex & 0x40000000) == 0) {
        pk_a = ld_stream_ef_weight(row_u128 + lane, evict_pol);
        sc_a = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + (lane >> 1), evict_pol);
        if (tail) {
            pk_b = ld_stream_ef_weight(row_u128 + lane + 32, evict_pol);
            sc_b = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + ((lane + 32) >> 1), evict_pol);
        }
    }

    pdl_wait();
    pdl_trigger();
    act_q8_u128 = pdl_in(act_q8_u128);
    act_sc16 = pdl_in(act_sc16);
    exp_pairs = pdl_in(exp_pairs);

    auto step_hoisted = [](float acc, int u16, const Weight& pk16, uint32_t sc4,
                           const uint4* aq, const float* asc) {
        const int sh = (u16 & 1) * 16;
        const float s0 = __fmul_rn(e4m3_byte_to_f32((sc4 >> sh) & 0xFFu) * 0.5f, asc[u16 * 2]);
        const float s1 = __fmul_rn(e4m3_byte_to_f32((sc4 >> (sh + 8)) & 0xFFu) * 0.5f, asc[u16 * 2 + 1]);
        const uint4 xq0 = aq[u16 * 2];
        const uint4 xq1 = aq[u16 * 2 + 1];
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

    for (int t = 0; t < cnt; ++t) {
        const int pair = exp_pairs[ex * 64 + t];
        const uint4* aq = act_q8_u128 + static_cast<size_t>(pair) * 72u;
        const float* asc = act_sc16 + static_cast<size_t>(pair) * 72u;
        float acc = step_hoisted(0.0f, lane, pk_a, sc_a, aq, asc);
        if (tail) {
            acc = step_hoisted(acc, lane + 32, pk_b, sc_b, aq, asc);
        }
        const float dot = warp_sum(acc);
        if (lane == 0) {
            pair_y[static_cast<size_t>(pair) * kD + row] = __fmul_rn(dot, expert_scale);
        }
    }
}

// Zero-`pair_y` Fused Active-Expert NVFP4 / 2-Bit Ternary Verify Down + Top-8 Combine + `short_conv4` + Residual (`Issue #316`):
// `Grid: (1152, 1)`, `Block: 256` (`8` warps, `kRows = 2` channels/CTA, `576 B` SMEM -> `120 KiB` L1, `0` atomics!).
// - Preloads Wave 0 (`active_exps[0..7]`) `w2` + `s2` with `asm volatile` `L1::no_allocate` + `L2::evict_first` BEFORE `pdl_wait()`.
// - Loads each unique active expert's `w2` rows EXACTLY ONCE across all `B = 1..8` verify tokens, writing `smem_pair_y[64][2]`.
// - Folds `k = 0..7` in fixed IEEE-754 FMA order and steps `eval_conv4_step` across `b = 0..B-1` (`0.0000-ULP` batch invariant!).
template<bool PackedScales, class Weight = uint4> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_verify_down_conv_impl(
    const Weight* __restrict__ weights, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3,
    float* __restrict__ cur_inout, float* __restrict__ seq_out, int32_t B);
extern "C" __global__ __launch_bounds__(256, 3) void ink2_moe_nvfp4_dp4a_verify_down_conv(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3,
    float* __restrict__ cur_inout, float* __restrict__ seq_out, int32_t B) {
    // Executes `pdl_wait()` inside `_impl` after prefetching Wave-0 `w2` weights.
    ink2_moe_nvfp4_dp4a_verify_down_conv_impl<false>(
        w2_u128, s2_u32, a2, act_q8_u128, act_sc16, active_exps, exp_counts,
        exp_pairs, sel_wts, w_conv4, hist3, cur_inout, seq_out, B);
}
extern "C" __global__ __launch_bounds__(256, 3) void ink2_moe_nvfp4_dp4a_verify_down_conv_packed_scales(
    const uint4* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3,
    float* __restrict__ cur_inout, float* __restrict__ seq_out, int32_t B) {
    // Executes `pdl_wait()` inside `_impl` after prefetching Wave-0 `w2` weights.
    ink2_moe_nvfp4_dp4a_verify_down_conv_impl<true>(
        w2_u128, s2_u32, a2, act_q8_u128, act_sc16, active_exps, exp_counts,
        exp_pairs, sel_wts, w_conv4, hist3, cur_inout, seq_out, B);
}
extern "C" __global__ __launch_bounds__(256, 5) void ink2_moe_ternary_dp4a_verify_down_conv_packed_scales(
    const uint2* __restrict__ w2_u128, const uint32_t* __restrict__ s2_u32, const float* __restrict__ a2,
    const uint4* __restrict__ act_q8_u128, const float* __restrict__ act_sc16,
    const int32_t* __restrict__ active_exps, const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_pairs, const float* __restrict__ sel_wts,
    const float4* __restrict__ w_conv4, float* __restrict__ hist3,
    float* __restrict__ cur_inout, float* __restrict__ seq_out, int32_t B) {
    // Executes `pdl_wait()` inside `_impl` after prefetching Wave-0 `w2` weights.
    ink2_moe_nvfp4_dp4a_verify_down_conv_impl<true>(
        w2_u128, s2_u32, a2, act_q8_u128, act_sc16, active_exps, exp_counts,
        exp_pairs, sel_wts, w_conv4, hist3, cur_inout, seq_out, B);
}
template<bool PackedScales, class Weight> __device__ __forceinline__ void ink2_moe_nvfp4_dp4a_verify_down_conv_impl(
    const Weight* __restrict__ weights,        // [128, 2304, 36]
    const uint32_t* __restrict__ s2_u32,       // [128, 2304, 18]
    const float* __restrict__ a2,              // [128]
    const uint4* __restrict__ act_q8_u128,     // [B * 8, 72]
    const float* __restrict__ act_sc16,        // [B * 8, 72]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    const float* __restrict__ sel_wts,         // [B * 8]
    const float4* __restrict__ w_conv4,        // [2304]
    float* __restrict__ hist3,                 // [2304 * 3]
    float* __restrict__ cur_inout,             // [B, 2304]
    float* __restrict__ seq_out,               // nullable ([3 + B, 2304])
    int32_t B) {
    constexpr int kRows = leansonic::verified::kInk2Rows2_1520;
    __shared__ float smem_pair_y[64][kRows];   // 512 B
    __shared__ float smem_x[8][kRows];         //  64 B -> 576 B total user SMEM

    const int tid = threadIdx.x;
    const int w = tid >> 5;                    // 0..7 (8 warps = 8 unique experts/wave)
    const int lane = tid & 31;
    const int row0 = blockIdx.x * kRows;
    const bool tail = (lane < 4);
    const int max_active = min(128, B * 8);
    const uint64_t evict_pol = make_l2_evict_first_policy();

    // Pre-`pdl_wait()` Wave-0 weight preload: `router_topk8_groups_*` completed prior to `verify_up`'s
    // `pdl_wait()`, so `active_exps` and `exp_counts` are guaranteed committed on entry!
    const int ex0 = (w < max_active) ? ld_ca_i32(active_exps + w) : -1;
    const int cnt0 = (ex0 >= 0) ? ld_ca_i32(exp_counts + ex0) : 0;
    Weight pk_a[kRows], pk_b[kRows];
    uint32_t sc_a[kRows], sc_b[kRows];
    float alpha0 = 0.0f;
    if (cnt0 > 0) {
        alpha0 = a2[ex0] * (1.0f / 2688.0f);
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const size_t r_idx = static_cast<size_t>(ex0) * kD + (row0 + r);
            const Weight* row_ptr = weights + r_idx * 36u;
            const size_t sc_start = r_idx * 18u;
            pk_a[r] = ld_stream_ef_weight(row_ptr + lane, evict_pol);
            sc_a[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + (lane >> 1), evict_pol);
            if (tail) {
                pk_b[r] = ld_stream_ef_weight(row_ptr + lane + 32, evict_pol);
                sc_b[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + ((lane + 32) >> 1), evict_pol);
            } else {
                pk_b[r] = {};
                sc_b[r] = 0u;
            }
        }
    }

    pdl_wait();
    pdl_trigger();
    act_q8_u128 = pdl_in(act_q8_u128);
    act_sc16 = pdl_in(act_sc16);
    exp_pairs = pdl_in(exp_pairs);
    sel_wts = pdl_in(sel_wts);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);
    seq_out = pdl_in_mut(seq_out);

    auto step_hoisted = [](float acc, int u16, const Weight& pk16, uint32_t sc4,
                           const uint4* aq, const float* asc) {
        const int sh = (u16 & 1) * 16;
        const float s0 = __fmul_rn(e4m3_byte_to_f32((sc4 >> sh) & 0xFFu) * 0.5f, asc[u16 * 2]);
        const float s1 = __fmul_rn(e4m3_byte_to_f32((sc4 >> (sh + 8)) & 0xFFu) * 0.5f, asc[u16 * 2 + 1]);
        const uint4 xq0 = aq[u16 * 2];
        const uint4 xq1 = aq[u16 * 2 + 1];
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

    if (cnt0 > 0) {
        for (int t = 0; t < cnt0; ++t) {
            const int pair = exp_pairs[ex0 * 64 + t];
            const uint4* aq = act_q8_u128 + static_cast<size_t>(pair) * 72u;
            const float* asc = act_sc16 + static_cast<size_t>(pair) * 72u;
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                float acc = step_hoisted(0.0f, lane, pk_a[r], sc_a[r], aq, asc);
                if (tail) acc = step_hoisted(acc, lane + 32, pk_b[r], sc_b[r], aq, asc);
                const float dot = warp_sum(acc);
                if (lane == 0) {
                    smem_pair_y[pair][r] = __fmul_rn(dot, alpha0);
                }
            }
        }
    }

    for (int u_base = 8; u_base < max_active; u_base += 8) {
        const int ex_head = ld_ca_i32(active_exps + u_base);
        if (ex_head < 0) break;
        const int u = u_base + w;
        const int ex = (u < max_active) ? ((w == 0) ? ex_head : ld_ca_i32(active_exps + u)) : -1;
        const int cnt = (ex >= 0) ? ld_ca_i32(exp_counts + ex) : 0;
        if (cnt > 0) {
            const float alpha = a2[ex] * (1.0f / 2688.0f);
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const size_t r_idx = static_cast<size_t>(ex) * kD + (row0 + r);
                const Weight* row_ptr = weights + r_idx * 36u;
                const size_t sc_start = r_idx * 18u;
                pk_a[r] = ld_stream_ef_weight(row_ptr + lane, evict_pol);
                sc_a[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + (lane >> 1), evict_pol);
                if (tail) {
                    pk_b[r] = ld_stream_ef_weight(row_ptr + lane + 32, evict_pol);
                    sc_b[r] = expert_scale_word_ef<PackedScales, 6, 64>(s2_u32, sc_start + ((lane + 32) >> 1), evict_pol);
                }
            }
            for (int t = 0; t < cnt; ++t) {
                const int pair = exp_pairs[ex * 64 + t];
                const uint4* aq = act_q8_u128 + static_cast<size_t>(pair) * 72u;
                const float* asc = act_sc16 + static_cast<size_t>(pair) * 72u;
                #pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    float acc = step_hoisted(0.0f, lane, pk_a[r], sc_a[r], aq, asc);
                    if (tail) acc = step_hoisted(acc, lane + 32, pk_b[r], sc_b[r], aq, asc);
                    const float dot = warp_sum(acc);
                    if (lane == 0) {
                        smem_pair_y[pair][r] = __fmul_rn(dot, alpha);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid < 32) {
        if (tid < B * kRows) {
            const int b = tid >> 1;
            const int r = tid & 1;
            float x = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                x = __fmaf_rn(smem_pair_y[b * 8 + k][r], sel_wts[b * 8 + k], x);
            }
            smem_x[b][r] = x;
        }
        __syncwarp();
        if (tid < kRows) {
            const int c = row0 + tid;
            const float4 wc = w_conv4[c];
            float* h = hist3 + c * 3;
            float h0 = h[0], h1 = h[1], h2 = h[2];
            if (seq_out != nullptr) {
                seq_out[c] = h0;
                seq_out[kD + c] = h1;
                seq_out[2 * kD + c] = h2;
            }
            const float4 no_dyn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int b = 0; b < B; ++b) {
                const float x = smem_x[b][tid];
                if (seq_out != nullptr) {
                    seq_out[static_cast<size_t>(3 + b) * kD + c] = x;
                }
                const float res = cur_inout[static_cast<size_t>(b) * kD + c];
                cur_inout[static_cast<size_t>(b) * kD + c] = eval_conv4_step(wc, h0, h1, h2, x, 0, no_dyn, 1, res);
                h0 = h1;
                h1 = h2;
                h2 = x;
            }
            h[0] = h0;
            h[1] = h1;
            h[2] = h2;
        }
    }
}

// Active-Expert Register-Cached MXFP8 Gate/Up + SiTU (`Grid: (288, min(128, B * 8))`, `Block: 256`, `288 B` SMEM!):
// Replaces `36 KiB`-SMEM (`16.7%` occ) `mxfp8_grouped_up_situ` at `1 <= B <= 8` (`0.0000-ULP` exact!).
INK2_INDEXED_KERNEL(ink2_moe_mxfp8_verify_up_situ, __launch_bounds__(256, 2), (
    const uint4* __restrict__ w13_u128,        // [128, 2304, 144]
    const uint32_t* __restrict__ s13_u32,      // [128, 2304, 18]
    const float4* __restrict__ x4_base,        // [B, 576]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_toks,      // [128, 64]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    float* __restrict__ act_out),              // [B * 8, 1152]
    (w13_u128, s13_u32, x4_base, active_exps, exp_counts, exp_toks, exp_pairs, act_out)) {
    pdl_wait();
    pdl_trigger();
    const int ex = active_exps[blockIdx.y];
    if (ex < 0) return;
    const int cnt = exp_counts[ex];
    if (cnt <= 0) return;

    __shared__ float smem_gu[8][8];
    __shared__ int32_t smem_pairs[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x * 4 + (warp_id >> 1);
    const int is_up = warp_id & 1;
    const int r = m * 2 + is_up;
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
        esc[it] = load_e8m0_scale_ef<PackedScales>(s13_u32, sc_start, u16, evict_pol);
    }
    const bool tail16 = (lane < 16);
    const uint4 wp4 = tail16 ? row_fp8[lane + 128] : make_uint4(0u, 0u, 0u, 0u);
    const float esc4 = tail16 ? load_e8m0_scale_ef<PackedScales>(s13_u32, sc_start, lane + 128, evict_pol) : 0.0f;

    for (int t_base = 0; t_base < cnt; t_base += 8) {
        if (t_base > 0) __syncthreads();
        const int tile_t = min(8, cnt - t_base);
        if (tid < tile_t) {
            smem_pairs[tid] = exp_pairs[ex * 64 + t_base + tid];
        }
        for (int t = 0; t < tile_t; ++t) {
            const int tok = exp_toks[ex * 64 + t_base + t];
            const float4* x4 = x4_base + static_cast<size_t>(tok) * 576u;
            float acc = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[it], x4 + (lane + 32 * it) * 4), esc[it], acc);
            }
            if (tail16) {
                acc = __fmaf_rn(dot_mxfp8_u128_exact(wp4, x4 + (lane + 128) * 4), esc4, acc);
            }
            const float dot = warp_sum(acc);
            if (lane == 0) {
                smem_gu[t][warp_id] = dot;
            }
        }
        __syncthreads();
        if (is_up == 0 && lane < tile_t) {
            const float g = smem_gu[lane][warp_id];
            const float u = smem_gu[lane][warp_id + 1];
            const float situ = 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
            act_out[static_cast<size_t>(smem_pairs[lane]) * kFf + m] = situ;
        }
    }
}

// Active-Expert Register-Cached MXFP8 Down (`Grid: (288, min(128, B * 8))`, `Block: 256`, `0 B` SMEM!):
// Kept for multi-sequence (`ms_rows != 0`) verify rounds; upgraded with `Pre-pdl_wait` `L1::no_allocate` + `L2::evict_first`.
INK2_INDEXED_KERNEL(ink2_moe_mxfp8_verify_down, , (
    const uint4* __restrict__ w2_u128,         // [128, 2304, 72]
    const uint32_t* __restrict__ s2_u32,       // [128, 2304, 9]
    const float4* __restrict__ act4_base,      // [B * 8, 288]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    float* __restrict__ pair_y),               // [B * 8, 2304]
    (w2_u128, s2_u32, act4_base, active_exps, exp_counts, exp_pairs, pair_y)) {
    const int ex = ld_ca_i32(active_exps + blockIdx.y);
    if (ex < 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const int cnt = ld_ca_i32(exp_counts + ex);
    if (cnt <= 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id; // 288 * 8 = 2304 exact
    const bool tail8 = (lane < 8);
    const size_t r_idx = static_cast<size_t>(ex) * kD + row;
    const uint64_t evict_pol = make_l2_evict_first_policy();
    const Mxfp8RowEf<Indexed> row_fp8(w2_u128, r_idx * 72u, evict_pol);
    const unsigned sc_start = static_cast<unsigned>(r_idx * 9u);

    uint4 wp[2];
    float esc[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int u16 = lane + 32 * it;
        wp[it] = row_fp8[u16];
        esc[it] = load_e8m0_scale_ef<PackedScales>(s2_u32, sc_start, u16, evict_pol);
    }
    const uint4 wp_tail = tail8 ? row_fp8[lane + 64] : make_uint4(0u, 0u, 0u, 0u);
    const float esc_tail = tail8 ? load_e8m0_scale_ef<PackedScales>(s2_u32, sc_start, lane + 64, evict_pol) : 0.0f;

    pdl_wait();
    pdl_trigger();
    act4_base = pdl_in(act4_base);
    exp_pairs = pdl_in(exp_pairs);

    for (int t = 0; t < cnt; ++t) {
        const int pair = exp_pairs[ex * 64 + t];
        const float4* ak = act4_base + static_cast<size_t>(pair) * 288u;
        float acc = 0.0f;
        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[0], ak + lane * 4), esc[0], acc);
        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[1], ak + (lane + 32) * 4), esc[1], acc);
        if (tail8) {
            acc = __fmaf_rn(dot_mxfp8_u128_exact(wp_tail, ak + (lane + 64) * 4), esc_tail, acc);
        }
        const float dot = warp_sum(acc);
        if (lane == 0) {
            pair_y[static_cast<size_t>(pair) * kD + row] = dot;
        }
    }
}

// Zero-`pair_y` Fused Active-Expert MXFP8 Verify Down + Top-8 Combine + `short_conv4` + Residual (`Issue #316`):
// `Grid: (1152, 1)`, `Block: 256` (`8` warps, `kRows = 2` channels/CTA, `576 B` SMEM -> `120 KiB` L1, `0` atomics!).
INK2_INDEXED_KERNEL(ink2_moe_mxfp8_verify_down_conv, __launch_bounds__(256, 2), (
    const uint4* __restrict__ w2_u128,         // [128, 2304, 72]
    const uint32_t* __restrict__ s2_u32,       // [128, 2304, 9]
    const float4* __restrict__ act4_base,      // [B * 8, 288]
    const int32_t* __restrict__ active_exps,   // [128]
    const int32_t* __restrict__ exp_counts,    // [128]
    const int32_t* __restrict__ exp_pairs,     // [128, 64]
    const float* __restrict__ sel_wts,         // [B * 8]
    const float4* __restrict__ w_conv4,        // [2304]
    float* __restrict__ hist3,                 // [2304 * 3]
    float* __restrict__ cur_inout,             // [B, 2304]
    float* __restrict__ seq_out,               // nullable ([3 + B, 2304])
    int32_t B),
    (w2_u128, s2_u32, act4_base, active_exps, exp_counts, exp_pairs, sel_wts, w_conv4, hist3, cur_inout, seq_out, B)) {
    constexpr int kRows = leansonic::verified::kInk2Rows2_1520;
    __shared__ float smem_pair_y[64][kRows];
    __shared__ float smem_x[8][kRows];

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * kRows;
    const bool tail8 = (lane < 8);
    const int max_active = min(128, B * 8);
    const uint64_t evict_pol = make_l2_evict_first_policy();

    const int ex0 = (w < max_active) ? ld_ca_i32(active_exps + w) : -1;
    const int cnt0 = (ex0 >= 0) ? ld_ca_i32(exp_counts + ex0) : 0;
    uint4 wp[kRows][2];
    uint4 wp_tail[kRows];
    float esc[kRows][2];
    float esc_tail[kRows];
    if (cnt0 > 0) {
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const size_t r_idx = static_cast<size_t>(ex0) * kD + (row0 + r);
            const Mxfp8RowEf<Indexed> row_fp8(w2_u128, r_idx * 72u, evict_pol);
            const unsigned sc_start = static_cast<unsigned>(r_idx * 9u);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u16 = lane + 32 * it;
                wp[r][it] = row_fp8[u16];
                esc[r][it] = load_e8m0_scale_ef<PackedScales>(s2_u32, sc_start, u16, evict_pol);
            }
            if (tail8) {
                wp_tail[r] = row_fp8[lane + 64];
                esc_tail[r] = load_e8m0_scale_ef<PackedScales>(s2_u32, sc_start, lane + 64, evict_pol);
            } else {
                wp_tail[r] = make_uint4(0u, 0u, 0u, 0u);
                esc_tail[r] = 0.0f;
            }
        }
    }

    pdl_wait();
    pdl_trigger();
    act4_base = pdl_in(act4_base);
    exp_pairs = pdl_in(exp_pairs);
    sel_wts = pdl_in(sel_wts);
    hist3 = pdl_in_mut(hist3);
    cur_inout = pdl_in_mut(cur_inout);
    seq_out = pdl_in_mut(seq_out);

    if (cnt0 > 0) {
        for (int t = 0; t < cnt0; ++t) {
            const int pair = exp_pairs[ex0 * 64 + t];
            const float4* ak = act4_base + static_cast<size_t>(pair) * 288u;
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                float acc = 0.0f;
                acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[r][0], ak + lane * 4), esc[r][0], acc);
                acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[r][1], ak + (lane + 32) * 4), esc[r][1], acc);
                if (tail8) {
                    acc = __fmaf_rn(dot_mxfp8_u128_exact(wp_tail[r], ak + (lane + 64) * 4), esc_tail[r], acc);
                }
                const float dot = warp_sum(acc);
                if (lane == 0) {
                    smem_pair_y[pair][r] = dot;
                }
            }
        }
    }

    for (int u_base = 8; u_base < max_active; u_base += 8) {
        const int ex_head = ld_ca_i32(active_exps + u_base);
        if (ex_head < 0) break;
        const int u = u_base + w;
        const int ex = (u < max_active) ? ((w == 0) ? ex_head : ld_ca_i32(active_exps + u)) : -1;
        const int cnt = (ex >= 0) ? ld_ca_i32(exp_counts + ex) : 0;
        if (cnt > 0) {
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const size_t r_idx = static_cast<size_t>(ex) * kD + (row0 + r);
                const Mxfp8RowEf<Indexed> row_fp8(w2_u128, r_idx * 72u, evict_pol);
                const unsigned sc_start = static_cast<unsigned>(r_idx * 9u);
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int u16 = lane + 32 * it;
                    wp[r][it] = row_fp8[u16];
                    esc[r][it] = load_e8m0_scale_ef<PackedScales>(s2_u32, sc_start, u16, evict_pol);
                }
                if (tail8) {
                    wp_tail[r] = row_fp8[lane + 64];
                    esc_tail[r] = load_e8m0_scale_ef<PackedScales>(s2_u32, sc_start, lane + 64, evict_pol);
                }
            }
            for (int t = 0; t < cnt; ++t) {
                const int pair = exp_pairs[ex * 64 + t];
                const float4* ak = act4_base + static_cast<size_t>(pair) * 288u;
                #pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    float acc = 0.0f;
                    acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[r][0], ak + lane * 4), esc[r][0], acc);
                    acc = __fmaf_rn(dot_mxfp8_u128_exact(wp[r][1], ak + (lane + 32) * 4), esc[r][1], acc);
                    if (tail8) {
                        acc = __fmaf_rn(dot_mxfp8_u128_exact(wp_tail[r], ak + (lane + 64) * 4), esc_tail[r], acc);
                    }
                    const float dot = warp_sum(acc);
                    if (lane == 0) {
                        smem_pair_y[pair][r] = dot;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid < 32) {
        if (tid < B * kRows) {
            const int b = tid >> 1;
            const int r = tid & 1;
            float x = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                x = __fmaf_rn(smem_pair_y[b * 8 + k][r], sel_wts[b * 8 + k], x);
            }
            smem_x[b][r] = x;
        }
        __syncwarp();
        if (tid < kRows) {
            const int c = row0 + tid;
            const float4 wc = w_conv4[c];
            float* h = hist3 + c * 3;
            float h0 = h[0], h1 = h[1], h2 = h[2];
            if (seq_out != nullptr) {
                seq_out[c] = h0;
                seq_out[kD + c] = h1;
                seq_out[2 * kD + c] = h2;
            }
            const float4 no_dyn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int b = 0; b < B; ++b) {
                const float x = smem_x[b][tid];
                if (seq_out != nullptr) {
                    seq_out[static_cast<size_t>(3 + b) * kD + c] = x;
                }
                const float res = cur_inout[static_cast<size_t>(b) * kD + c];
                cur_inout[static_cast<size_t>(b) * kD + c] = eval_conv4_step(wc, h0, h1, h2, x, 0, no_dyn, 1, res);
                h0 = h1;
                h1 = h2;
                h2 = x;
            }
            h[0] = h0;
            h[1] = h1;
            h[2] = h2;
        }
    }
}

#undef INK2_INDEXED_KERNEL
#undef INK2_SCALE_KERNEL_LB
#undef INK2_SCALE_KERNEL

// ============================================================================
// 18. `v0.7.0` SM120a Wide Tensor Core Prefill Suite (`Issue #10` -> `14K+ tok/s`)
//     - Parallel 2D Causal 4-Tap FIR `short_conv4` (`0.0000-ULP` bitwise exact!)
//     - Double-Buffered `cp.async.cg` `64x64` Multi-Warp `Q8_64` `IMMA.16832` GEMM
//     - Resident-Weight `32x32` Multi-Warp `NVFP4` `IMMA.16832` Grouped MoE (`0` `partials` SMEM!)
//     - Native SM120a `mxf8f6f4` (`m16n8k32.e4m3.ue8m0`) `64x64` `MXFP8` Grouped MoE
//     - `22-Bit` (`q_hi + q_lo/2048`) FP16 Tensor Core FlashAttention + In-Register `Q8_64` Epilogue
// ============================================================================

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 1200 || __CUDA_ARCH_SPECIFIC__ == 1210)) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200 || __CUDA_ARCH_FAMILY_SPECIFIC__ == 1210))
#define INK2_HAS_SM120_BLOCKSCALE INK2_SSOT_SM120_BLOCKSCALE_ON_1520
#else
#define INK2_HAS_SM120_BLOCKSCALE INK2_SSOT_SM120_BLOCKSCALE_OFF_1520
#endif

namespace leansonic::inkling2 {

__device__ __forceinline__ uint32_t smem_u32_ptr(const void* ptr) {
    uint64_t s64;
    asm("cvta.to.shared.u64 %0, %1;\n" : "=l"(s64) : "l"(ptr));
    return static_cast<uint32_t>(s64);
}

__device__ __forceinline__ void cp_async16_cg_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t sa = smem_u32_ptr(smem_dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_commit_grp() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Keep>
__device__ __forceinline__ void cp_async_wait_grp() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Keep) : "memory");
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int& d0, int& d1, int& d2, int& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_s8_m16n8k16_via_k32(
    int& d0, int& d1, int& d2, int& d3,
    unsigned a0, unsigned a1, unsigned b0) {
    mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, 0u, 0u, b0, 0u, 0, 0, 0, 0);
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32_ptr(smem_dst)), "l"(gmem_src) : "memory");
}

// Issue #378: On Hopper / Blackwell (`__CUDA_ARCH__ >= 900`: `sm_90a`, `sm_100a`, `sm_120a`,
// `sm_121a`), CUDA 13 `ptxas` can mis-allocate the 64-bit L2 cache policy descriptor for
// `cp.async.cg.shared.global.L2::cache_hint` into an odd Uniform Register (`desc[UR1]`, etc.),
// triggering `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)` at runtime. Omitting the `L2::cache_hint`
// modifier on `sm_90+` is a pure cache-policy elision that leaves loaded values, shared-memory
// writes, and synchronization ordering strictly unchanged (`0-ULP` exact parity).
__device__ __forceinline__ void cp_async16_cg_evict_last_tile(
    void* smem_dst,
    const void* gmem_src,
    bool is_last_tile,
    uint64_t evict_policy) {
    const uint32_t sa = smem_u32_ptr(smem_dst);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
    if (is_last_tile) {
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
            :: "r"(sa), "l"(gmem_src), "l"(evict_policy) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src) : "memory");
    }
#else
    (void)is_last_tile;
    (void)evict_policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src) : "memory");
#endif
}

__device__ __forceinline__ void cp_async4_ca(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32_ptr(smem_dst)), "l"(gmem_src) : "memory");
}

template <int TileTokens>
__device__ __forceinline__ bool resolve_flat_expert_tile(
    const int32_t* __restrict__ exp_counts,
    int32_t (&sm_blk_off)[129],
    int32_t (&sm_row_off)[129],
    int& out_expert,
    int& out_first,
    int& out_count,
    size_t& out_sorted_base) {
    __shared__ int32_t sm_warp_b[4];
    __shared__ int32_t sm_warp_r[4];
    const int tid = threadIdx.x;
    if (tid < 128) {
        const int lane = tid & 31;
        const int wid = tid >> 5;
        const int c = exp_counts[tid];
        int b_scan = (c + TileTokens - 1) / TileTokens;
        int r_scan = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int nb = __shfl_up_sync(0xFFFFFFFFu, b_scan, o);
            const int nr = __shfl_up_sync(0xFFFFFFFFu, r_scan, o);
            if (lane >= o) {
                b_scan += nb;
                r_scan += nr;
            }
        }
        sm_blk_off[tid + 1] = b_scan;
        sm_row_off[tid + 1] = r_scan;
        if (lane == 31) {
            sm_warp_b[wid] = b_scan;
            sm_warp_r[wid] = r_scan;
        }
    } else if (tid == 128) {
        sm_blk_off[0] = 0;
        sm_row_off[0] = 0;
    }
    __syncthreads();
    if (tid >= 32 && tid < 128) {
        const int wid = tid >> 5;
        int add_b = 0;
        int add_r = 0;
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
            if (w < wid) {
                add_b += sm_warp_b[w];
                add_r += sm_warp_r[w];
            }
        }
        sm_blk_off[tid + 1] += add_b;
        sm_row_off[tid + 1] += add_r;
    }
    __syncthreads();
    const int tile_y = static_cast<int>(blockIdx.y);
    if (tile_y >= sm_blk_off[128]) {
        return false;
    }
    int lo = 0;
    int hi = 128;
    #pragma unroll
    for (int step = 0; step < 7; ++step) {
        const int mid = (lo + hi) >> 1;
        if (sm_blk_off[mid] <= tile_y) lo = mid;
        else hi = mid;
    }
    out_expert = lo;
    const int tp = tile_y - sm_blk_off[lo];
    out_first = tp * TileTokens;
    out_count = sm_row_off[lo + 1] - sm_row_off[lo];
    out_sorted_base = static_cast<size_t>(sm_row_off[lo] + out_first);
    return true;
}

__device__ __forceinline__ void cp_async4_ca_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t sa = smem_u32_ptr(smem_dst);
    const int sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async8_ca_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t sa = smem_u32_ptr(smem_dst);
    const int sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
}

__device__ __forceinline__ void ldsm_x2_b16(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_u32_ptr(p)) : "memory");
}

__device__ __forceinline__ void ldsm_x4_b16(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32_ptr(p)) : "memory");
}

__device__ __forceinline__ void ldsm_x4_trans_b16(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32_ptr(p)) : "memory");
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f16x2_rn(float lo, float hi) {
    uint32_t packed;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(lo), "f"(hi));
    return packed;
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(lo), "f"(hi));
    return packed;
}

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
    return static_cast<uint8_t>(pair & 0x7Fu);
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
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1u;
        }
    }
    const uint32_t raw = (e4 << 3) | m3;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#endif
}

__device__ __forceinline__ float e2m1_code_to_f32(uint32_t c) {
    const uint32_t m = c & 7u;
    const float mag = (m < 2u)
        ? (0.5f * static_cast<float>(m))
        : (((m & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((m >> 1) - 1u)));
    return (c & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t f32_to_e2m1_nibble_sw(float v) {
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
#if INK2_HAS_SM120_BLOCKSCALE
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
        const uint32_t b0 = f32_to_e2m1_nibble_sw(x[j] * inv) | (f32_to_e2m1_nibble_sw(x[j + 8] * inv) << 4);
        const uint32_t b1 = f32_to_e2m1_nibble_sw(x[j + 4] * inv) | (f32_to_e2m1_nibble_sw(x[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
#endif
    return make_uint2(w0, w1);
}

// Spreads 4 nibbles `[n3 n2 n1 n0]` in `x16` into `[0 n3 0 n2 0 n1 0 n0]` in 4 integer ops!
__device__ __forceinline__ uint32_t spread4_nibbles(uint32_t x16) {
    const uint32_t u = (x16 | (x16 << 8)) & 0x00FF00FFu;
    return (u | (u << 4)) & 0x0F0F0F0Fu;
}

// Converts linear safetensors NVFP4 `(lo32 = v[0..7], hi32 = v[8..15])` into `mxf4nvf4` sub-block layout `(v[j+8]<<4)|v[j]` in 5 PTX ops!
__device__ __forceinline__ uint32_t interleave_nvfp4_sub_sel(uint32_t lo32, uint32_t hi32, uint32_t prmt_sel) {
    const uint32_t p = __byte_perm(lo32, hi32, prmt_sel);
    return (p & 0xF00FF00Fu) | ((p << 4) & 0x0F000F00u) | ((p >> 4) & 0x00F000F0u);
}

__device__ __forceinline__ uint32_t sanitize_ue4m3x4(uint32_t raw) {
    const uint32_t v = raw & 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&c)[4],
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    unsigned sfa, unsigned sfb,
    const uint32_t* sm_a_r0_lo, const uint32_t* sm_a_r0_hi,
    const uint32_t* sm_a_r1_lo, const uint32_t* sm_a_r1_hi,
    const uint32_t* sm_b_c0_lo, const uint32_t* sm_b_c0_hi,
    const uint32_t* sm_b_c1_lo, const uint32_t* sm_b_c1_hi,
    uint32_t sfa_r0, uint32_t sfa_r1, uint32_t sfb_c0, uint32_t sfb_c1) {
#if INK2_HAS_SM120_BLOCKSCALE
    (void)sm_a_r0_lo; (void)sm_a_r0_hi; (void)sm_a_r1_lo; (void)sm_a_r1_hi;
    (void)sm_b_c0_lo; (void)sm_b_c0_hi; (void)sm_b_c1_lo; (void)sm_b_c1_hi;
    (void)sfa_r0; (void)sfa_r1; (void)sfb_c0; (void)sfb_c1;
    constexpr unsigned short kId = leansonic::verified::kInk2ZeroU16_1520;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
    auto dot64_sw = [](const uint32_t* w_lo, const uint32_t* w_hi, const uint32_t* x_lo, const uint32_t* x_hi, uint32_t ws4, uint32_t xs4) -> float {
        float acc = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float ws = ue4m3_to_f32_exact((ws4 >> (sb * 8)) & 0x7Fu);
            const float xs = ue4m3_to_f32_exact((xs4 >> (sb * 8)) & 0x7Fu);
            const uint32_t* w_p = (sb < 2) ? (w_lo + 2 * sb) : (w_hi + 2 * (sb - 2));
            const uint32_t* x_p = (sb < 2) ? (x_lo + 2 * sb) : (x_hi + 2 * (sb - 2));
            const uint32_t wl0 = w_p[0], wl1 = w_p[1];
            const uint32_t xl0 = x_p[0], xl1 = x_p[1];
            float sub_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t xb0 = (xl0 >> (8 * j)) & 0xFFu;
                const uint32_t xb1 = (xl1 >> (8 * j)) & 0xFFu;
                sub_sum += e2m1_code_to_f32((wl0 >> (4 * j)) & 0xFu) * e2m1_code_to_f32(xb0 & 0xFu);
                sub_sum += e2m1_code_to_f32((wl1 >> (4 * j)) & 0xFu) * e2m1_code_to_f32((xb0 >> 4) & 0xFu);
                sub_sum += e2m1_code_to_f32((wl0 >> (16 + 4 * j)) & 0xFu) * e2m1_code_to_f32(xb1 & 0xFu);
                sub_sum += e2m1_code_to_f32((wl1 >> (16 + 4 * j)) & 0xFu) * e2m1_code_to_f32((xb1 >> 4) & 0xFu);
            }
            acc += sub_sum * (ws * xs);
        }
        return acc;
    };
    c[0] += dot64_sw(sm_a_r0_lo, sm_a_r0_hi, sm_b_c0_lo, sm_b_c0_hi, sfa_r0, sfb_c0);
    c[1] += dot64_sw(sm_a_r0_lo, sm_a_r0_hi, sm_b_c1_lo, sm_b_c1_hi, sfa_r0, sfb_c1);
    c[2] += dot64_sw(sm_a_r1_lo, sm_a_r1_hi, sm_b_c0_lo, sm_b_c0_hi, sfa_r1, sfb_c0);
    c[3] += dot64_sw(sm_a_r1_lo, sm_a_r1_hi, sm_b_c1_lo, sm_b_c1_hi, sfa_r1, sfb_c1);
#endif
}

template <int V>
struct KsConst {
    static constexpr int k = V + leansonic::verified::kInk2Zero1520;
};

template <int KS>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa, unsigned sfb,
    const uint32_t* smem_a_row0, const uint32_t* smem_a_row1,
    const uint32_t* smem_b_col0, const uint32_t* smem_b_col1,
    float sfa0_f, float sfa1_f, float sfb0_f, float sfb1_f) {
#if INK2_HAS_SM120_BLOCKSCALE
    (void)smem_a_row0; (void)smem_a_row1; (void)smem_b_col0; (void)smem_b_col1;
    (void)sfa0_f; (void)sfa1_f; (void)sfb0_f; (void)sfb1_f;
    constexpr unsigned short kBid = static_cast<unsigned short>(KS + leansonic::verified::kInk2Zero1520);
    constexpr unsigned short kTid = leansonic::verified::kInk2ZeroU16_1520;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb), "h"(kBid), "h"(kTid));
#else
    (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
    auto dot32_e4m3 = [](const uint32_t* pa, const uint32_t* pb) -> float {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t wa = pa[KS * 8 + w];
            uint32_t wb = pb[KS * 8 + w];
            s += e4m3_byte_to_f32(wa & 0xFFu) * e4m3_byte_to_f32(wb & 0xFFu);
            s += e4m3_byte_to_f32((wa >> 8) & 0xFFu) * e4m3_byte_to_f32((wb >> 8) & 0xFFu);
            s += e4m3_byte_to_f32((wa >> 16) & 0xFFu) * e4m3_byte_to_f32((wb >> 16) & 0xFFu);
            s += e4m3_byte_to_f32((wa >> 24) & 0xFFu) * e4m3_byte_to_f32((wb >> 24) & 0xFFu);
        }
        return s;
    };
    c[0] += dot32_e4m3(smem_a_row0, smem_b_col0) * (sfa0_f * sfb0_f);
    c[1] += dot32_e4m3(smem_a_row0, smem_b_col1) * (sfa0_f * sfb1_f);
    c[2] += dot32_e4m3(smem_a_row1, smem_b_col0) * (sfa1_f * sfb0_f);
    c[3] += dot32_e4m3(smem_a_row1, smem_b_col1) * (sfa1_f * sfb1_f);
#endif
}

} // namespace leansonic::inkling2

// 18.1 `0.0000-ULP` 2D Token-Parallel Causal 4-Tap FIR `short_conv4` (`Grid: (ceil(ch/256), ceil(B/32))`, `Block: 256`):
// Eliminates the `40.3 ms` 9-CTA serial `b = 0..B-1` bottleneck in wide prefill while keeping `hist3` read-only (`0` WAR race)!
