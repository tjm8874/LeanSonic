#pragma once
// ============================================================================
// LeanSonic — Qwen3.8 Register-Cached Single-Read GDN (`B=1` & `T=2..8` 0-ULP),
// Chunkwise-64 WY Tensor Core GDN Prefill, Wide-64 MoE Prefill, Grouped Verify
// MoE & SM120 Occupancy-Tuned Solo Decode (`Issue #304`)
// Algorithmic inspiration for chunkwise WY linear-attention, decode scheduling & spilled MoE:
//   - Basalt (`jesdga95/basalt`, MIT)
//   - Strata (`Niko1221/Strata`, MIT)
//   - TensorFold (`ashhart/TensorFold`, MIT — PR #5602 by `@shantanugoel`)
// Included at the end of `kernels/qwen38_sm120.cu` (shares `leansonic::qwen38`
// and `q38_prefill` helpers).
// ============================================================================

#ifndef __CUDACC_RTC__
#include "include/leansonic_verified.cuh"
#endif
#include "blocks/mixer/gdn_sm120.cuh"

namespace q38_gdn_wy {

using leansonic::qwen38::bf16_to_f32;
using leansonic::qwen38::dot_q4_group32_smem9;
using ::gdn_update_value;
using leansonic::qwen38::kD;
using leansonic::qwen38::kExp;
using leansonic::qwen38::kHcD;
using leansonic::qwen38::kMoeFf;
using leansonic::qwen38::kTopK;
using leansonic::qwen38::load_bf16_from_u32_array;
using leansonic::qwen38::load_z24_sb_pair;
using leansonic::qwen38::pdl_trigger;
using leansonic::qwen38::pdl_wait;
using leansonic::qwen38::ptx_exp;
using leansonic::qwen38::ptx_rsqrt;
using leansonic::qwen38::ptx_sigmoid;
using leansonic::qwen38::ptx_silu;
using leansonic::qwen38::ptx_softplus;
using leansonic::qwen38::ptx_sqrt;
using leansonic::qwen38::shared_group_dot;
using leansonic::qwen38::stage_x_groups_smem9;
using leansonic::qwen38::warp_sum;

__device__ __forceinline__ void store_a_tri(float (&a_tri)[32][65], int r, int c, float val) {
    leansonic::blocks::gdn::gdn_wy_store_a_tri<32>(a_tri, r, c, val);
}

__device__ __forceinline__ float load_a_tri(const float (&a_tri)[32][65], int r, int c) {
    return leansonic::blocks::gdn::gdn_wy_load_a_tri<32>(a_tri, r, c);
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    return leansonic::blocks::gdn::gdn_wy_pack_f16x2(lo, hi);
}

__device__ __forceinline__ float2 unpack_f16x2(uint32_t u) {
    return leansonic::blocks::gdn::gdn_wy_unpack_f16x2(u);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    leansonic::blocks::gdn::gdn_wy_mma_m16n8k16_f16(d, a, b0, b1);
}

} // namespace q38_gdn_wy

// ----------------------------------------------------------------------------
// 1. `B = 1` Single-Read Register-Cached GDN Step (`Grid (48, 1)`, `Block 512`)
// Holds all `128 x 128 = 16,384` state floats in `32` registers per thread (`ty = 0..3`,
// `dv = 0..127`), eliminating the L1-thrashing double global state read (`226 MB -> 113 MB`)
// and quadrupling active warps (`16` warps/CTA).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void q38_gdn_recurrent_step_r32(
    const float* qkv_conv,                // [10240]: `Q[2048], K[2048], V[6144]`
    const float* zba_buf,                 // [6240]:  `Z[6144], B[48], A[48]`
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    const float* __restrict__ norm_w,     // [128]
    int32_t use_sigmoid_gate,
    float* state_f32,                     // [48 * 128 * 128]
    float* gdn_out) {                     // [6144]
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_part[4][129];
    __shared__ float smem_q_red[4];
    __shared__ float smem_k_red[4];
    __shared__ float smem_gate[2];        // [decay, beta]

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int tid = threadIdx.x;
    const int ty = tid >> 7;              // 0..3 (`32` `dk` rows per stripe)
    const int dv = tid & 127;             // 0..127
    const int warp_in_stripe = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int dk_base = ty * 32;
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    q38_gdn_wy::pdl_wait();

    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = S_vh[(dk_base + i) * 128 + dv];
    }

    if (ty == 0) {
        float qv = qkv_conv[kh * 128 + dv];
        float kv = qkv_conv[2048 + kh * 128 + dv];
        float q_sq = q38_gdn_wy::warp_sum(qv * qv);
        float k_sq = q38_gdn_wy::warp_sum(kv * kv);
        if (lane == 0) {
            smem_q_red[warp_in_stripe] = q_sq;
            smem_k_red[warp_in_stripe] = k_sq;
        }
        smem_q[dv] = qv;
        smem_k[dv] = kv;
        if (dv == 0) {
            float b_raw = zba_buf[6144 + vh];
            float a_raw = zba_buf[6192 + vh];
            float g = -q38_gdn_wy::ptx_exp(a_log[vh]) * q38_gdn_wy::ptx_softplus(a_raw + dt_bias[vh]);
            smem_gate[0] = q38_gdn_wy::ptx_exp(g);
            smem_gate[1] = q38_gdn_wy::ptx_sigmoid(b_raw);
        }
    }
    __syncthreads();

    if (ty == 0) {
        float q_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
        float k_tot = smem_k_red[0] + smem_k_red[1] + smem_k_red[2] + smem_k_red[3];
        float q_inv = q38_gdn_wy::ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
        float k_inv = q38_gdn_wy::ptx_rsqrt(k_tot + 1e-6f);
        smem_q[dv] *= q_inv;
        smem_k[dv] *= k_inv;
    }
    __syncthreads();

    const float decay = smem_gate[0];
    const float beta = smem_gate[1];

    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        kv_p += (s_reg[i] * decay) * smem_k[dk_base + i];
    }
    smem_part[ty][dv] = kv_p;
    __syncthreads();

    const float kv_mem = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
    const float v_val = qkv_conv[4096 + vh * 128 + dv];
    const float delta = (v_val - kv_mem) * beta;

    float out_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float s_new = q38_gdn_wy::gdn_update_value(s_reg[i], decay, smem_k[dk_base + i], delta);
        S_vh[(dk_base + i) * 128 + dv] = s_new;
        out_p += s_new * smem_q[dk_base + i];
    }
    __syncthreads();
    smem_part[ty][dv] = out_p;
    __syncthreads();

    if (ty == 0) {
        float out_v = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
        float o_sq = q38_gdn_wy::warp_sum(out_v * out_v);
        if (lane == 0) smem_q_red[warp_in_stripe] = o_sq;
        smem_q[dv] = out_v;
    }
    __syncthreads();

    if (ty == 0) {
        float o_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
        float inv_rms = q38_gdn_wy::ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
        float z_val = zba_buf[vh * 128 + dv];
        float gate_act = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z_val) : q38_gdn_wy::ptx_silu(z_val);
        gdn_out[vh * 128 + dv] = smem_q[dv] * inv_rms * norm_w[dv] * gate_act;
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 2. `T = 2..8` `0-ULP`-Paired Register-Cached Verify GDN (`Grid (48, 1)`, `Block 512`)
// Exact `0-ULP` bitwise partner to `q38_gdn_recurrent_step_r32`!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void q38_gdn_recurrent_step_ckpt_b8_r32(
    const float* qkv_conv_batch,          // [b_count, 10240]
    const float* gdn_in_batch,            // [b_count, 16480]
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    const float* __restrict__ norm_w,     // [128]
    int32_t use_sigmoid_gate,
    int32_t b_count,
    float* state_f32,                     // [48 * 128 * 128]
    float* state_ckpt_out,                // nullable: `[b_count - 1, 48 * 128 * 128]`
    float* gdn_out_batch) {               // [b_count, 6144]
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_part[4][129];
    __shared__ float smem_q_red[4];
    __shared__ float smem_k_red[4];
    __shared__ float smem_gate[2];

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int tid = threadIdx.x;
    const int ty = tid >> 7;
    const int dv = tid & 127;
    const int warp_in_stripe = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int dk_base = ty * 32;
    const float nw_dv = (ty == 0) ? norm_w[dv] : 0.0f;
    const float al_vh = (tid == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (tid == 0) ? dt_bias[vh] : 0.0f;
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    q38_gdn_wy::pdl_wait();
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = S_vh[(dk_base + i) * 128 + dv];
    }

    for (int b = 0; b < b_count; ++b) {
        const float* qkv_conv = qkv_conv_batch + static_cast<size_t>(b) * 10240u;
        const float* zba_buf = gdn_in_batch + static_cast<size_t>(b) * 16480u + 10240u;

        if (ty == 0) {
            float qv = qkv_conv[kh * 128 + dv];
            float kv = qkv_conv[2048 + kh * 128 + dv];
            float q_sq = q38_gdn_wy::warp_sum(qv * qv);
            float k_sq = q38_gdn_wy::warp_sum(kv * kv);
            if (lane == 0) {
                smem_q_red[warp_in_stripe] = q_sq;
                smem_k_red[warp_in_stripe] = k_sq;
            }
            smem_q[dv] = qv;
            smem_k[dv] = kv;
            if (dv == 0) {
                float b_raw = zba_buf[6144 + vh];
                float a_raw = zba_buf[6192 + vh];
                float g = -q38_gdn_wy::ptx_exp(al_vh) * q38_gdn_wy::ptx_softplus(a_raw + dt_vh);
                smem_gate[0] = q38_gdn_wy::ptx_exp(g);
                smem_gate[1] = q38_gdn_wy::ptx_sigmoid(b_raw);
            }
        }
        __syncthreads();

        if (ty == 0) {
            float q_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
            float k_tot = smem_k_red[0] + smem_k_red[1] + smem_k_red[2] + smem_k_red[3];
            smem_q[dv] *= q38_gdn_wy::ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
            smem_k[dv] *= q38_gdn_wy::ptx_rsqrt(k_tot + 1e-6f);
        }
        __syncthreads();

        const float decay = smem_gate[0];
        const float beta = smem_gate[1];

        float kv_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            kv_p += (s_reg[i] * decay) * smem_k[dk_base + i];
        }
        smem_part[ty][dv] = kv_p;
        __syncthreads();

        const float kv_mem = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
        const float v_val = qkv_conv[4096 + vh * 128 + dv];
        const float delta = (v_val - kv_mem) * beta;

        float* rep_row = (state_ckpt_out != nullptr && (b + 1) < b_count)
            ? (state_ckpt_out + static_cast<size_t>(b) * 8288u)
            : nullptr;
        if (rep_row != nullptr && ty == 0) {
            if (vh < 16) {
                rep_row[vh * 128 + dv] = qkv_conv[2048 + vh * 128 + dv];
            }
            rep_row[2048 + vh * 128 + dv] = v_val;
            if (dv == 0) {
                rep_row[8192 + vh] = zba_buf[6144 + vh];
                rep_row[8240 + vh] = zba_buf[6192 + vh];
            }
        }

        float out_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float s_new = q38_gdn_wy::gdn_update_value(s_reg[i], decay, smem_k[dk_base + i], delta);
            s_reg[i] = s_new;
            out_p += s_new * smem_q[dk_base + i];
        }
        __syncthreads();
        smem_part[ty][dv] = out_p;
        __syncthreads();

        if (ty == 0) {
            float out_v = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
            float o_sq = q38_gdn_wy::warp_sum(out_v * out_v);
            if (lane == 0) smem_q_red[warp_in_stripe] = o_sq;
            smem_q[dv] = out_v;
        }
        __syncthreads();

        if (ty == 0) {
            float o_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
            float inv_rms = q38_gdn_wy::ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
            float z_val = zba_buf[vh * 128 + dv];
            float gate_act = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z_val) : q38_gdn_wy::ptx_silu(z_val);
            gdn_out_batch[static_cast<size_t>(b) * 6144u + vh * 128 + dv] =
                smem_q[dv] * inv_rms * nw_dv * gate_act;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        S_vh[(dk_base + i) * 128 + dv] = s_reg[i];
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 2a-ReplaySSM. Read-Only Speculative Verify GDN (`Grid (48, 1)`, `Block 512`, Issue #449)
// Keeps `state_f32` immutable at `pos0` (0 B full-state write-back, 0 B pre-verify snapshot)
// and records ALL `b_count` compact replay rows (`[b_count, 8288]`) into an independent
// transient buffer so permanent Prefix/KV block granularity is 100% preserved!
// Exact `0-ULP` bitwise partner to `q38_gdn_recurrent_step_r32` + `q38_gdn_replay_state_r32`.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void q38_gdn_recurrent_step_replay_ssm_b8_r32(
    const float* qkv_conv_batch,          // [b_count, 10240]
    const float* gdn_in_batch,            // [b_count, 16480]
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    const float* __restrict__ norm_w,     // [128]
    int32_t use_sigmoid_gate,
    int32_t b_count,
    const float* state_f32,               // [48 * 128 * 128] (READ-ONLY!)
    float* replay_rows_out,               // [b_count, 8288] independent transient buffer
    float* gdn_out_batch) {               // [b_count, 6144]
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_part[4][129];
    __shared__ float smem_q_red[4];
    __shared__ float smem_k_red[4];
    __shared__ float smem_gate[2];

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int tid = threadIdx.x;
    const int ty = tid >> 7;
    const int dv = tid & 127;
    const int warp_in_stripe = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int dk_base = ty * 32;
    const float nw_dv = (ty == 0) ? norm_w[dv] : 0.0f;
    const float al_vh = (tid == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (tid == 0) ? dt_bias[vh] : 0.0f;
    const float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    q38_gdn_wy::pdl_wait();
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = S_vh[(dk_base + i) * 128 + dv];
    }

    for (int b = 0; b < b_count; ++b) {
        const float* qkv_conv = qkv_conv_batch + static_cast<size_t>(b) * 10240u;
        const float* zba_buf = gdn_in_batch + static_cast<size_t>(b) * 16480u + 10240u;

        if (ty == 0) {
            float qv = qkv_conv[kh * 128 + dv];
            float kv = qkv_conv[2048 + kh * 128 + dv];
            float q_sq = q38_gdn_wy::warp_sum(qv * qv);
            float k_sq = q38_gdn_wy::warp_sum(kv * kv);
            if (lane == 0) {
                smem_q_red[warp_in_stripe] = q_sq;
                smem_k_red[warp_in_stripe] = k_sq;
            }
            smem_q[dv] = qv;
            smem_k[dv] = kv;
            if (dv == 0) {
                float b_raw = zba_buf[6144 + vh];
                float a_raw = zba_buf[6192 + vh];
                float g = -q38_gdn_wy::ptx_exp(al_vh) * q38_gdn_wy::ptx_softplus(a_raw + dt_vh);
                smem_gate[0] = q38_gdn_wy::ptx_exp(g);
                smem_gate[1] = q38_gdn_wy::ptx_sigmoid(b_raw);
            }
        }
        __syncthreads();

        if (ty == 0) {
            float q_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
            float k_tot = smem_k_red[0] + smem_k_red[1] + smem_k_red[2] + smem_k_red[3];
            smem_q[dv] *= q38_gdn_wy::ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
            smem_k[dv] *= q38_gdn_wy::ptx_rsqrt(k_tot + 1e-6f);
        }
        __syncthreads();

        const float decay = smem_gate[0];
        const float beta = smem_gate[1];

        float kv_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            kv_p += (s_reg[i] * decay) * smem_k[dk_base + i];
        }
        smem_part[ty][dv] = kv_p;
        __syncthreads();

        const float kv_mem = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
        const float v_val = qkv_conv[4096 + vh * 128 + dv];
        const float delta = (v_val - kv_mem) * beta;

        if (replay_rows_out != nullptr && ty == 0) {
            float* rep_row = replay_rows_out + static_cast<size_t>(b) * 8288u;
            if (vh < 16) {
                rep_row[vh * 128 + dv] = qkv_conv[2048 + vh * 128 + dv];
            }
            rep_row[2048 + vh * 128 + dv] = v_val;
            if (dv == 0) {
                rep_row[8192 + vh] = zba_buf[6144 + vh];
                rep_row[8240 + vh] = zba_buf[6192 + vh];
            }
        }

        float out_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float s_new = q38_gdn_wy::gdn_update_value(s_reg[i], decay, smem_k[dk_base + i], delta);
            s_reg[i] = s_new;
            out_p += s_new * smem_q[dk_base + i];
        }
        __syncthreads();
        smem_part[ty][dv] = out_p;
        __syncthreads();

        if (ty == 0) {
            float out_v = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
            float o_sq = q38_gdn_wy::warp_sum(out_v * out_v);
            if (lane == 0) smem_q_red[warp_in_stripe] = o_sq;
            smem_q[dv] = out_v;
        }
        __syncthreads();

        if (ty == 0) {
            float o_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
            float inv_rms = q38_gdn_wy::ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
            float z_val = zba_buf[vh * 128 + dv];
            float gate_act = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z_val) : q38_gdn_wy::ptx_silu(z_val);
            gdn_out_batch[static_cast<size_t>(b) * 6144u + vh * 128 + dv] =
                smem_q[dv] * inv_rms * nw_dv * gate_act;
        }
        __syncthreads();
    }
    // Intentionally omit writing `s_reg` back to `S_vh`: `state_f32` remains exact `pos0` checkpoint!
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 2a-DualSlot. DualSlotReplaySSM Verify GDN (`Grid (48, 1)`, `Block 512`, Issue #1270)
// Keeps `state_f32` immutable at `pos0` (`0 B` pre-verify snapshot, `0 B` partial-reject restore),
// records compact `[b_count, 8288]` replay rows, and writes final `s_reg` to `state_alt_out` so
// full-accept commits via `O(1)` pointer swap (`0 µs`, `0 B` replay, `-49%` GDDR7 traffic!).
// Exact `0-ULP` bitwise partner to `q38_gdn_recurrent_step_r32` + `q38_gdn_replay_state_r32`.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void q38_gdn_recurrent_step_dualslot_b8_r32(
    const float* qkv_conv_batch,          // [b_count, 10240]
    const float* gdn_in_batch,            // [b_count, 16480]
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    const float* __restrict__ norm_w,     // [128]
    int32_t use_sigmoid_gate,
    int32_t b_count,
    const float* state_f32,               // [48 * 128 * 128] (READ-ONLY at pos0!)
    float* state_alt_out,                 // [48 * 128 * 128] (receives pos0 + b_count!)
    float* replay_rows_out,               // [b_count, 8288] independent transient buffer
    float* gdn_out_batch) {               // [b_count, 6144]
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_part[4][129];
    __shared__ float smem_q_red[4];
    __shared__ float smem_k_red[4];
    __shared__ float smem_gate[2];

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int tid = threadIdx.x;
    const int ty = tid >> 7;
    const int dv = tid & 127;
    const int warp_in_stripe = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int dk_base = ty * 32;
    const float nw_dv = (ty == 0) ? norm_w[dv] : 0.0f;
    const float al_vh = (tid == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (tid == 0) ? dt_bias[vh] : 0.0f;
    const float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;
    float* S_alt_vh = state_alt_out + static_cast<size_t>(vh) * 16384u;

    q38_gdn_wy::pdl_wait();
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = S_vh[(dk_base + i) * 128 + dv];
    }

    for (int b = 0; b < b_count; ++b) {
        const float* qkv_conv = qkv_conv_batch + static_cast<size_t>(b) * 10240u;
        const float* zba_buf = gdn_in_batch + static_cast<size_t>(b) * 16480u + 10240u;

        if (ty == 0) {
            float qv = qkv_conv[kh * 128 + dv];
            float kv = qkv_conv[2048 + kh * 128 + dv];
            float q_sq = q38_gdn_wy::warp_sum(qv * qv);
            float k_sq = q38_gdn_wy::warp_sum(kv * kv);
            if (lane == 0) {
                smem_q_red[warp_in_stripe] = q_sq;
                smem_k_red[warp_in_stripe] = k_sq;
            }
            smem_q[dv] = qv;
            smem_k[dv] = kv;
            if (dv == 0) {
                float b_raw = zba_buf[6144 + vh];
                float a_raw = zba_buf[6192 + vh];
                float g = -q38_gdn_wy::ptx_exp(al_vh) * q38_gdn_wy::ptx_softplus(a_raw + dt_vh);
                smem_gate[0] = q38_gdn_wy::ptx_exp(g);
                smem_gate[1] = q38_gdn_wy::ptx_sigmoid(b_raw);
            }
        }
        __syncthreads();

        if (ty == 0) {
            float q_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
            float k_tot = smem_k_red[0] + smem_k_red[1] + smem_k_red[2] + smem_k_red[3];
            smem_q[dv] *= q38_gdn_wy::ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
            smem_k[dv] *= q38_gdn_wy::ptx_rsqrt(k_tot + 1e-6f);
        }
        __syncthreads();

        const float decay = smem_gate[0];
        const float beta = smem_gate[1];

        float kv_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            kv_p += (s_reg[i] * decay) * smem_k[dk_base + i];
        }
        smem_part[ty][dv] = kv_p;
        __syncthreads();

        const float kv_mem = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
        const float v_val = qkv_conv[4096 + vh * 128 + dv];
        const float delta = (v_val - kv_mem) * beta;

        if (replay_rows_out != nullptr && ty == 0) {
            float* rep_row = replay_rows_out + static_cast<size_t>(b) * 8288u;
            if (vh < 16) {
                rep_row[vh * 128 + dv] = qkv_conv[2048 + vh * 128 + dv];
            }
            rep_row[2048 + vh * 128 + dv] = v_val;
            if (dv == 0) {
                rep_row[8192 + vh] = zba_buf[6144 + vh];
                rep_row[8240 + vh] = zba_buf[6192 + vh];
            }
        }

        float out_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float s_new = q38_gdn_wy::gdn_update_value(s_reg[i], decay, smem_k[dk_base + i], delta);
            s_reg[i] = s_new;
            out_p += s_new * smem_q[dk_base + i];
        }
        __syncthreads();
        smem_part[ty][dv] = out_p;
        __syncthreads();

        if (ty == 0) {
            float out_v = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
            float o_sq = q38_gdn_wy::warp_sum(out_v * out_v);
            if (lane == 0) smem_q_red[warp_in_stripe] = o_sq;
            smem_q[dv] = out_v;
        }
        __syncthreads();

        if (ty == 0) {
            float o_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
            float inv_rms = q38_gdn_wy::ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
            float z_val = zba_buf[vh * 128 + dv];
            float gate_act = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z_val) : q38_gdn_wy::ptx_silu(z_val);
            gdn_out_batch[static_cast<size_t>(b) * 6144u + vh * 128 + dv] =
                smem_q[dv] * inv_rms * nw_dv * gate_act;
        }
        __syncthreads();
    }

    // Write final post-batch state to `state_alt_out` so full-accept is an O(1) pointer swap!
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        S_alt_vh[(dk_base + i) * 128 + dv] = s_reg[i];
    }
    q38_gdn_wy::pdl_trigger();
}

// 2b. `0-ULP` State-Only Mismatch Replay (`Grid (48, 1)`, `Block 512`)
// Advances `state_f32` (restored to `pos0`) across `0 .. replay_steps - 1` from compact
// `8,288`-float per-row `(k_conv[2048], v_conv[6144], b_raw[48], a_raw[48])` records!
extern "C" __global__ __launch_bounds__(512, 2) void q38_gdn_replay_state_r32(
    const float* replay_kv_ab,            // [replay_steps, 8288]
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    int32_t replay_steps,
    float* state_f32) {                   // [48 * 128 * 128]
    __shared__ float smem_k[128];
    __shared__ float smem_part[4][129];
    __shared__ float smem_k_red[4];
    __shared__ float smem_gate[2];

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int tid = threadIdx.x;
    const int ty = tid >> 7;
    const int dv = tid & 127;
    const int warp_in_stripe = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int dk_base = ty * 32;
    const float al_vh = (tid == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (tid == 0) ? dt_bias[vh] : 0.0f;
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    q38_gdn_wy::pdl_wait();
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = S_vh[(dk_base + i) * 128 + dv];
    }

    for (int b = 0; b < replay_steps; ++b) {
        const float* rep = replay_kv_ab + static_cast<size_t>(b) * 8288u;
        if (ty == 0) {
            float kv = rep[kh * 128 + dv];
            float k_sq = q38_gdn_wy::warp_sum(kv * kv);
            if (lane == 0) {
                smem_k_red[warp_in_stripe] = k_sq;
            }
            smem_k[dv] = kv;
            if (dv == 0) {
                float b_raw = rep[8192 + vh];
                float a_raw = rep[8240 + vh];
                float g = -q38_gdn_wy::ptx_exp(al_vh) * q38_gdn_wy::ptx_softplus(a_raw + dt_vh);
                smem_gate[0] = q38_gdn_wy::ptx_exp(g);
                smem_gate[1] = q38_gdn_wy::ptx_sigmoid(b_raw);
            }
        }
        __syncthreads();

        if (ty == 0) {
            float k_tot = smem_k_red[0] + smem_k_red[1] + smem_k_red[2] + smem_k_red[3];
            smem_k[dv] *= q38_gdn_wy::ptx_rsqrt(k_tot + 1e-6f);
        }
        __syncthreads();

        const float decay = smem_gate[0];
        const float beta = smem_gate[1];
        float kv_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            kv_p += (s_reg[i] * decay) * smem_k[dk_base + i];
        }
        smem_part[ty][dv] = kv_p;
        __syncthreads();

        const float kv_mem = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
        const float v_val = rep[2048 + vh * 128 + dv];
        const float delta = (v_val - kv_mem) * beta;

        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_reg[i] = q38_gdn_wy::gdn_update_value(s_reg[i], decay, smem_k[dk_base + i], delta);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        S_vh[(dk_base + i) * 128 + dv] = s_reg[i];
    }
    q38_gdn_wy::pdl_trigger();
}


// ----------------------------------------------------------------------------
// 3. Chunkwise-64 WY Tensor Core GDN Stage A: `2`-CTA/SM Tensor Core Intra-Chunk Prep
// Grid: `(48, n_chunks)`, Block: `128` (`4` warps, `27.5 KiB` SMEM -> `2` CTAs/SM!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void q38_gdn_wy_prep_chunk64(
    const float* qkv_conv_batch,                // [b_count, 10240]
    const float* gdn_in_batch,                  // [b_count, 16480]
    const float* __restrict__ a_log,            // [48]
    const float* __restrict__ dt_bias,          // [48]
    int32_t b_count,
    uint32_t* wy_u_f16,                         // [n_chunks, 48, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* wy_w_f16,                         // [n_chunks, 48, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* wy_qd_f16,                        // [n_chunks, 48, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* wy_ket_f16,                       // [n_chunks, 48, 128, 32] f16x2 (`K_end^T [128, 64]`)
    uint32_t* wy_m_f16,                         // [n_chunks, 48, 64, 32] f16x2 (`M [64, 64]`)
    float* wy_gend_f32) {                       // [n_chunks, 48] (`exp(G_{len-1})`)
    __shared__ union {
        uint32_t k[64][68];                     // [64, 64] f16x2 (`17,408 B`)
        float inv_t[64][65];                    // [64, 65] f32 (`16,640 B`, exact `(I + A)^{-1}`)
        struct {
            uint32_t t16[64][36];               // [64, 32] f16x2 (`9,216 B`)
            uint32_t rhs_t[64][36];             // [64, 32] f16x2 (`9,216 B`)
        } tc_wu;
    } smem_main;
    __shared__ union {
        float a_tri[32][65];                    // folded strictly-lower `A [64, 64]` (`8,320 B` exact f32)
        uint32_t q_half[32][65];                // temporary `[32, 64]` f16x2 (`8,320 B`) during Step 3!
    } smem_aux;
    __shared__ float smem_g_cum[64];
    __shared__ float smem_beta[64];
    __shared__ float smem_kinv[64];

    const int vh = blockIdx.x;                  // 0..47
    const int kh = vh / 3;                      // 0..15
    const int chunk_idx = blockIdx.y;
    const int t0 = chunk_idx * 64;
    const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
    const int tid = threadIdx.x;                // 0..127
    const int warp_id = tid >> 5;               // 0..3
    const int lane = tid & 31;                  // 0..31

    q38_gdn_wy::pdl_wait();
    if (len <= 0) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    if (tid < 64) {
        float g = 0.0f;
        float bt = 0.0f;
        if (tid < len) {
            const float* zba = gdn_in_batch + static_cast<size_t>(t0 + tid) * 16480u + 10240u;
            float b_raw = zba[6144 + vh];
            float a_raw = zba[6192 + vh];
            g = -q38_gdn_wy::ptx_exp(a_log[vh]) * q38_gdn_wy::ptx_softplus(a_raw + dt_bias[vh]);
            bt = q38_gdn_wy::ptx_sigmoid(b_raw);
        }
        smem_g_cum[tid] = g;
        smem_beta[tid] = bt;
    }
    __syncthreads();

    if (tid == 0) {
        float run_g = 0.0f;
        for (int t = 0; t < 64; ++t) {
            run_g += smem_g_cum[t];
            smem_g_cum[t] = run_g;
        }
        wy_gend_f32[static_cast<size_t>(chunk_idx) * 48u + vh] = q38_gdn_wy::ptx_exp(smem_g_cum[len - 1]);
    }
    __syncthreads();

    const float g_end = smem_g_cum[len - 1];
    const size_t slot64 = (static_cast<size_t>(chunk_idx) * 48u + static_cast<size_t>(vh)) * 4096u;
    const size_t slot32 = (static_cast<size_t>(chunk_idx) * 48u + static_cast<size_t>(vh)) * 2048u;

    // 2. Stage normalized `K[64, 128]` into `smem_main.k`
    for (int r_base = 0; r_base < 64; r_base += 4) {
        const int r = r_base + warp_id;
        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < len) {
            const float* row_qkv = qkv_conv_batch + static_cast<size_t>(t0 + r) * 10240u;
            kv4 = *reinterpret_cast<const float4*>(row_qkv + 2048u + kh * 128 + lane * 4);
        }
        float ksq = q38_gdn_wy::warp_sum(kv4.x * kv4.x + kv4.y * kv4.y + kv4.z * kv4.z + kv4.w * kv4.w);
        float k_inv = (r < len) ? q38_gdn_wy::ptx_rsqrt(ksq + 1e-6f) : 0.0f;
        if (lane == 0) {
            smem_kinv[r] = k_inv;
        }
        smem_main.k[r][lane * 2 + 0] = q38_gdn_wy::pack_f16x2(kv4.x * k_inv, kv4.y * k_inv);
        smem_main.k[r][lane * 2 + 1] = q38_gdn_wy::pack_f16x2(kv4.z * k_inv, kv4.w * k_inv);
    }
    __syncthreads();

    // Emit `K_end^T [128, 64]` with `64` precomputed `exp`s and `128`-byte coalesced warp stores
    if (tid < 64) {
        smem_aux.a_tri[0][tid] =
            (tid < len) ? q38_gdn_wy::ptx_exp(g_end - smem_g_cum[tid]) : 0.0f;
    }
    __syncthreads();
    {
        const int tp = lane;
        const int t_even = tp * 2;
        const int t_odd = tp * 2 + 1;
        const float exp_even = smem_aux.a_tri[0][t_even];
        const float exp_odd = smem_aux.a_tri[0][t_odd];
        #pragma unroll 4
        for (int d = warp_id; d < 128; d += 4) {
            const int pair_idx = d >> 1;
            const bool is_hi = (d & 1) != 0;
            const float2 p_even = q38_gdn_wy::unpack_f16x2(smem_main.k[t_even][pair_idx]);
            const float2 p_odd = q38_gdn_wy::unpack_f16x2(smem_main.k[t_odd][pair_idx]);
            const float ke0 = (t_even < len) ? ((is_hi ? p_even.y : p_even.x) * exp_even) : 0.0f;
            const float ke1 = (t_odd < len) ? ((is_hi ? p_odd.y : p_odd.x) * exp_odd) : 0.0f;
            wy_ket_f16[slot64 + static_cast<size_t>(d) * 32u + static_cast<size_t>(tp)] =
                q38_gdn_wy::pack_f16x2(ke0, ke1);
        }
    }
    __syncthreads();

    // 3. Two-half `[32, 128]` `Q` staging in `smem_aux.q_half` + `wy_qd_f16` + Tensor Core `Q K^T -> M [64, 64]`
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    for (int half_q = 0; half_q < 2; ++half_q) {
        const int r_half_base = half_q * 32;
        for (int r_loc = warp_id; r_loc < 32; r_loc += 4) {
            const int r = r_half_base + r_loc;
            float4 qv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < len) {
                const float* row_qkv = qkv_conv_batch + static_cast<size_t>(t0 + r) * 10240u;
                qv4 = *reinterpret_cast<const float4*>(row_qkv + kh * 128 + lane * 4);
            }
            float qsq = q38_gdn_wy::warp_sum(qv4.x * qv4.x + qv4.y * qv4.y + qv4.z * qv4.z + qv4.w * qv4.w);
            float q_inv = (r < len) ? (q38_gdn_wy::ptx_rsqrt(qsq + 1e-6f) * 0.08838834764831845f) : 0.0f;
            float q0 = qv4.x * q_inv, q1 = qv4.y * q_inv, q2 = qv4.z * q_inv, q3 = qv4.w * q_inv;
            smem_aux.q_half[r_loc][lane * 2 + 0] = q38_gdn_wy::pack_f16x2(q0, q1);
            smem_aux.q_half[r_loc][lane * 2 + 1] = q38_gdn_wy::pack_f16x2(q2, q3);

            float dec = (r < len) ? q38_gdn_wy::ptx_exp(smem_g_cum[r]) : 0.0f;
            wy_qd_f16[slot64 + static_cast<size_t>(r) * 64u + lane * 2 + 0] =
                q38_gdn_wy::pack_f16x2(q0 * dec, q1 * dec);
            wy_qd_f16[slot64 + static_cast<size_t>(r) * 64u + lane * 2 + 1] =
                q38_gdn_wy::pack_f16x2(q2 * dec, q3 * dec);
        }
        __syncthreads();

        const int q_tile_loc = (warp_id >> 1) * 16;
        const int col_half_nt = (warp_id & 1) * 4;
        #pragma unroll
        for (int nt_loc = 0; nt_loc < 4; ++nt_loc) {
            const int nt = col_half_nt + nt_loc;
            const int r0 = r_half_base + q_tile_loc + ar;
            const int r1 = r0 + 8;
            if (r_half_base + q_tile_loc + 15 < nt * 8) {
                wy_m_f16[slot32 + static_cast<size_t>(r0) * 32u + nt * 4 + kp_off] = 0u;
                wy_m_f16[slot32 + static_cast<size_t>(r1) * 32u + nt * 4 + kp_off] = 0u;
                continue;
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = nt * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 8 + kp_off;
                uint32_t a_frag[4] = {
                    smem_aux.q_half[q_tile_loc + ar][k0],
                    smem_aux.q_half[q_tile_loc + ar + 8][k0],
                    smem_aux.q_half[q_tile_loc + ar][k0 + 4],
                    smem_aux.q_half[q_tile_loc + ar + 8][k0 + 4]
                };
                q38_gdn_wy::mma_m16n8k16_f16(acc, a_frag, smem_main.k[br][k0], smem_main.k[br][k0 + 4]);
            }
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;

            float m00 = (r0 < len && r0 >= c0) ? (q38_gdn_wy::ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f;
            float m01 = (r0 < len && r0 >= c1) ? (q38_gdn_wy::ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f;
            float m10 = (r1 < len && r1 >= c0) ? (q38_gdn_wy::ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f;
            float m11 = (r1 < len && r1 >= c1) ? (q38_gdn_wy::ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f;

            wy_m_f16[slot32 + static_cast<size_t>(r0) * 32u + nt * 4 + kp_off] = q38_gdn_wy::pack_f16x2(m00, m01);
            wy_m_f16[slot32 + static_cast<size_t>(r1) * 32u + nt * 4 + kp_off] = q38_gdn_wy::pack_f16x2(m10, m11);
        }
        __syncthreads();
    }

    // 4. Tensor Core `K K^T` -> folded strictly lower-triangular `smem_aux.a_tri [32, 65]` (exact FP32!)
    {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (row_base + 15 <= nt * 8) {
                continue;
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = nt * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 8 + kp_off;
                uint32_t a_frag[4] = {
                    smem_main.k[row_base + ar][k0],
                    smem_main.k[row_base + ar + 8][k0],
                    smem_main.k[row_base + ar][k0 + 4],
                    smem_main.k[row_base + ar + 8][k0 + 4]
                };
                q38_gdn_wy::mma_m16n8k16_f16(acc, a_frag, smem_main.k[br][k0], smem_main.k[br][k0 + 4]);
            }
            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;

            q38_gdn_wy::store_a_tri(
                smem_aux.a_tri, r0, c0,
                (r0 < len && r0 > c0) ? (smem_beta[r0] * q38_gdn_wy::ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f);
            q38_gdn_wy::store_a_tri(
                smem_aux.a_tri, r0, c1,
                (r0 < len && r0 > c1) ? (smem_beta[r0] * q38_gdn_wy::ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f);
            q38_gdn_wy::store_a_tri(
                smem_aux.a_tri, r1, c0,
                (r1 < len && r1 > c0) ? (smem_beta[r1] * q38_gdn_wy::ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f);
            q38_gdn_wy::store_a_tri(
                smem_aux.a_tri, r1, c1,
                (r1 < len && r1 > c1) ? (smem_beta[r1] * q38_gdn_wy::ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f);
        }
    }
    __syncthreads();

    // 5a. Exact FP32 Column-Independent Inversion `T = (I + A)^{-1}` (`0` barriers inside `t = 0..63`!)
    if (tid < 64) {
        const int col = tid;
        for (int t = 0; t < 64; ++t) {
            float val = 0.0f;
            if (col < len && t < len) {
                if (t == col) {
                    val = 1.0f;
                } else if (t > col) {
                    float sum = 0.0f;
                    for (int s = col; s < t; ++s) {
                        sum = fmaf(-q38_gdn_wy::load_a_tri(smem_aux.a_tri, t, s), smem_main.inv_t[s][col], sum);
                    }
                    val = sum;
                }
            }
            smem_main.inv_t[t][col] = val;
        }
    }
    __syncthreads();

    uint32_t t16_reg[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 128 + tid;
        const int r = idx >> 5;
        const int cp = idx & 31;
        t16_reg[p] = q38_gdn_wy::pack_f16x2(
            smem_main.inv_t[r][cp * 2],
            smem_main.inv_t[r][cp * 2 + 1]);
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 128 + tid;
        smem_main.tc_wu.t16[idx >> 5][idx & 31] = t16_reg[p];
    }
    __syncthreads();

    // 5b. Tensor Core `W = T * K_beta` and `U = T * V_beta` (`[64, 64] x [64, 128]`)
    auto run_tc_wu = [&](bool is_u, uint32_t* dst_f16) {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0_half = d_half * 64;
            const int c0_lane = lane * 2;
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int tp = step * 4 + warp_id;
                const int r_even = tp * 2;
                const int r_odd = r_even + 1;
                float2 ve = make_float2(0.0f, 0.0f);
                float2 vo = make_float2(0.0f, 0.0f);
                if (r_even < len) {
                    const float* qkv_e = qkv_conv_batch + static_cast<size_t>(t0 + r_even) * 10240u;
                    float sc_e = is_u
                        ? smem_beta[r_even]
                        : (smem_beta[r_even] * q38_gdn_wy::ptx_exp(smem_g_cum[r_even]) * smem_kinv[r_even]);
                    float2 raw_e = *reinterpret_cast<const float2*>(
                        qkv_e + (is_u ? (4096u + vh * 128) : (2048u + kh * 128)) + d0_half + c0_lane);
                    ve = make_float2(raw_e.x * sc_e, raw_e.y * sc_e);
                }
                if (r_odd < len) {
                    const float* qkv_o = qkv_conv_batch + static_cast<size_t>(t0 + r_odd) * 10240u;
                    float sc_o = is_u
                        ? smem_beta[r_odd]
                        : (smem_beta[r_odd] * q38_gdn_wy::ptx_exp(smem_g_cum[r_odd]) * smem_kinv[r_odd]);
                    float2 raw_o = *reinterpret_cast<const float2*>(
                        qkv_o + (is_u ? (4096u + vh * 128) : (2048u + kh * 128)) + d0_half + c0_lane);
                    vo = make_float2(raw_o.x * sc_o, raw_o.y * sc_o);
                }
                smem_main.tc_wu.rhs_t[c0_lane + 0][tp] = q38_gdn_wy::pack_f16x2(ve.x, vo.x);
                smem_main.tc_wu.rhs_t[c0_lane + 1][tp] = q38_gdn_wy::pack_f16x2(ve.y, vo.y);
            }
            __syncthreads();

            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks > warp_id) break;
                    const int k0 = ks * 8 + kp_off;
                    uint32_t a_frag[4] = {
                        smem_main.tc_wu.t16[r0][k0],
                        smem_main.tc_wu.t16[r1][k0],
                        smem_main.tc_wu.t16[r0][k0 + 4],
                        smem_main.tc_wu.t16[r1][k0 + 4]
                    };
                    q38_gdn_wy::mma_m16n8k16_f16(
                        acc, a_frag, smem_main.tc_wu.rhs_t[br][k0], smem_main.tc_wu.rhs_t[br][k0 + 4]);
                }
                const int pair_out = d_half * 32 + nt * 4 + kp_off;
                dst_f16[slot64 + static_cast<size_t>(r0) * 64u + pair_out] =
                    q38_gdn_wy::pack_f16x2((r0 < len) ? acc[0] : 0.0f, (r0 < len) ? acc[1] : 0.0f);
                dst_f16[slot64 + static_cast<size_t>(r1) * 64u + pair_out] =
                    q38_gdn_wy::pack_f16x2((r1 < len) ? acc[2] : 0.0f, (r1 < len) ? acc[3] : 0.0f);
            }
            __syncthreads();
        }
    };
    run_tc_wu(false, wy_w_f16);
    run_tc_wu(true, wy_u_f16);
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 4. Chunkwise-64 WY Tensor Core GDN Stage B: Persistent Register-State Inter-Chunk Scan
// Grid: `(96, 1)`, Block: `128` (`4` warps)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 1) void q38_gdn_wy_scan_chunk64(
    const uint32_t* wy_u_f16,                   // [n_chunks, 48, 64, 64]
    const uint32_t* wy_w_f16,                   // [n_chunks, 48, 64, 64]
    const uint32_t* wy_qd_f16,                  // [n_chunks, 48, 64, 64]
    const uint32_t* wy_ket_f16,                 // [n_chunks, 48, 128, 32]
    const uint32_t* wy_m_f16,                   // [n_chunks, 48, 64, 32]
    const float* wy_gend_f32,                   // [n_chunks, 48]
    int32_t b_count,
    int32_t n_chunks,
    float* state_f32,                           // [48 * 128 * 128]
    float* o_raw_batch) {                       // [b_count, 6144]
    __shared__ union {
        uint32_t mat64x128[64][68];             // `17,408 B`
        uint32_t ket[128][36];                  // `18,432 B`
        uint32_t m64x64[64][36];                // `9,216 B`
    } smem_a;
    __shared__ uint32_t smem_sb[4][16][68];     // `17,408 B`

    const int vh = blockIdx.x >> 1;             // 0..47
    const int dv_half = blockIdx.x & 1;         // 0..1
    const int tid = threadIdx.x;                // 0..127
    const int warp_id = tid >> 5;               // 0..3
    const int lane = tid & 31;                  // 0..31
    const int ar = lane >> 2;                   // 0..7
    const int kp_off = lane & 3;                // 0..3
    const int dv_warp_base = dv_half * 64 + warp_id * 16;

    q38_gdn_wy::pdl_wait();
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    float s_acc[8][2][4];
    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
            float2 v0 = *reinterpret_cast<const float2*>(S_vh + r0 * 128 + c0);
            float2 v1 = *reinterpret_cast<const float2*>(S_vh + r1 * 128 + c0);
            s_acc[mr][nt][0] = v0.x;
            s_acc[mr][nt][1] = v0.y;
            s_acc[mr][nt][2] = v1.x;
            s_acc[mr][nt][3] = v1.y;
        }
    }

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        const int t0 = chunk_idx * 64;
        const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        const size_t slot64 = (static_cast<size_t>(chunk_idx) * 48u + static_cast<size_t>(vh)) * 4096u;
        const size_t slot32 = (static_cast<size_t>(chunk_idx) * 48u + static_cast<size_t>(vh)) * 2048u;

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + kp_off * 2;
                const int col1 = col0 + 1;

                float partner_0 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][0], 4);
                float partner_1 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][1], 4);
                float partner_2 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][2], 4);
                float partner_3 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][3], 4);

                if ((ar & 1) == 0) {
                    const int dk_p0 = mr * 8 + (ar >> 1);
                    const int dk_p1 = dk_p0 + 4;
                    smem_sb[warp_id][col0][dk_p0] = q38_gdn_wy::pack_f16x2(s_acc[mr][nt][0], partner_0);
                    smem_sb[warp_id][col1][dk_p0] = q38_gdn_wy::pack_f16x2(s_acc[mr][nt][1], partner_1);
                    smem_sb[warp_id][col0][dk_p1] = q38_gdn_wy::pack_f16x2(s_acc[mr][nt][2], partner_2);
                    smem_sb[warp_id][col1][dk_p1] = q38_gdn_wy::pack_f16x2(s_acc[mr][nt][3], partner_3);
                }
            }
        }

        const uint4* w_src4 = reinterpret_cast<const uint4*>(wy_w_f16 + slot64);
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4;
            const int c4 = (i & 15) * 4;
            uint4 v = w_src4[i];
            smem_a.mat64x128[r][c4 + 0] = v.x;
            smem_a.mat64x128[r][c4 + 1] = v.y;
            smem_a.mat64x128[r][c4 + 2] = v.z;
            smem_a.mat64x128[r][c4 + 3] = v.w;
        }
        __syncthreads();

        float delta_acc[4][2][4];
        const uint32_t* u_src = wy_u_f16 + slot64;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int pair_c = (dv_warp_base >> 1) + nt * 4 + kp_off;
                float2 u0 = q38_gdn_wy::unpack_f16x2(u_src[r0 * 64 + pair_c]);
                float2 u1 = q38_gdn_wy::unpack_f16x2(u_src[r1 * 64 + pair_c]);
                float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    uint32_t a_frag[4] = {
                        smem_a.mat64x128[r0][k0],
                        smem_a.mat64x128[r1][k0],
                        smem_a.mat64x128[r0][k0 + 4],
                        smem_a.mat64x128[r1][k0 + 4]
                    };
                    q38_gdn_wy::mma_m16n8k16_f16(
                        ws, a_frag, smem_sb[warp_id][br][k0], smem_sb[warp_id][br][k0 + 4]);
                }
                delta_acc[tm][nt][0] = (r0 < len) ? (u0.x - ws[0]) : 0.0f;
                delta_acc[tm][nt][1] = (r0 < len) ? (u0.y - ws[1]) : 0.0f;
                delta_acc[tm][nt][2] = (r1 < len) ? (u1.x - ws[2]) : 0.0f;
                delta_acc[tm][nt][3] = (r1 < len) ? (u1.y - ws[3]) : 0.0f;
            }
        }
        __syncthreads();

        const uint4* qd_src4 = reinterpret_cast<const uint4*>(wy_qd_f16 + slot64);
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4;
            const int c4 = (i & 15) * 4;
            uint4 v = qd_src4[i];
            smem_a.mat64x128[r][c4 + 0] = v.x;
            smem_a.mat64x128[r][c4 + 1] = v.y;
            smem_a.mat64x128[r][c4 + 2] = v.z;
            smem_a.mat64x128[r][c4 + 3] = v.w;
        }
        __syncthreads();

        float o_acc[4][2][4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o_acc[tm][nt][0] = 0.0f;
                o_acc[tm][nt][1] = 0.0f;
                o_acc[tm][nt][2] = 0.0f;
                o_acc[tm][nt][3] = 0.0f;
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    uint32_t a_frag[4] = {
                        smem_a.mat64x128[r0][k0],
                        smem_a.mat64x128[r1][k0],
                        smem_a.mat64x128[r0][k0 + 4],
                        smem_a.mat64x128[r1][k0 + 4]
                    };
                    q38_gdn_wy::mma_m16n8k16_f16(
                        o_acc[tm][nt], a_frag, smem_sb[warp_id][br][k0], smem_sb[warp_id][br][k0 + 4]);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + kp_off * 2;
                const int col1 = col0 + 1;

                float p0 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][0], 4);
                float p1 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][1], 4);
                float p2 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][2], 4);
                float p3 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][3], 4);

                if ((ar & 1) == 0) {
                    const int tp0 = tm * 8 + (ar >> 1);
                    const int tp1 = tp0 + 4;
                    smem_sb[warp_id][col0][tp0] = q38_gdn_wy::pack_f16x2(delta_acc[tm][nt][0], p0);
                    smem_sb[warp_id][col1][tp0] = q38_gdn_wy::pack_f16x2(delta_acc[tm][nt][1], p1);
                    smem_sb[warp_id][col0][tp1] = q38_gdn_wy::pack_f16x2(delta_acc[tm][nt][2], p2);
                    smem_sb[warp_id][col1][tp1] = q38_gdn_wy::pack_f16x2(delta_acc[tm][nt][3], p3);
                }
            }
        }

        const uint4* m_src4 = reinterpret_cast<const uint4*>(wy_m_f16 + slot32);
        for (int i = tid; i < 64 * 8; i += 128) {
            const int r = i >> 3;
            const int c4 = (i & 7) * 4;
            uint4 v = m_src4[i];
            smem_a.m64x64[r][c4 + 0] = v.x;
            smem_a.m64x64[r][c4 + 1] = v.y;
            smem_a.m64x64[r][c4 + 2] = v.z;
            smem_a.m64x64[r][c4 + 3] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks <= tm; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    uint32_t a_frag[4] = {
                        smem_a.m64x64[r0][k0],
                        smem_a.m64x64[r1][k0],
                        smem_a.m64x64[r0][k0 + 4],
                        smem_a.m64x64[r1][k0 + 4]
                    };
                    q38_gdn_wy::mma_m16n8k16_f16(
                        o_acc[tm][nt], a_frag, smem_sb[warp_id][br][k0], smem_sb[warp_id][br][k0 + 4]);
                }
                const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
                if (r0 < len) {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r0) * 6144u + vh * 128 + c0) =
                        make_float2(o_acc[tm][nt][0], o_acc[tm][nt][1]);
                }
                if (r1 < len) {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r1) * 6144u + vh * 128 + c0) =
                        make_float2(o_acc[tm][nt][2], o_acc[tm][nt][3]);
                }
            }
        }
        __syncthreads();

        const float g_end_exp = wy_gend_f32[static_cast<size_t>(chunk_idx) * 48u + vh];
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                s_acc[mr][nt][0] *= g_end_exp;
                s_acc[mr][nt][1] *= g_end_exp;
                s_acc[mr][nt][2] *= g_end_exp;
                s_acc[mr][nt][3] *= g_end_exp;
            }
        }

        const uint4* ket_src4 = reinterpret_cast<const uint4*>(wy_ket_f16 + slot64);
        for (int i = tid; i < 128 * 8; i += 128) {
            const int r = i >> 3;
            const int c4 = (i & 7) * 4;
            uint4 v = ket_src4[i];
            smem_a.ket[r][c4 + 0] = v.x;
            smem_a.ket[r][c4 + 1] = v.y;
            smem_a.ket[r][c4 + 2] = v.z;
            smem_a.ket[r][c4 + 3] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int r0 = mr * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    uint32_t a_frag[4] = {
                        smem_a.ket[r0][k0],
                        smem_a.ket[r1][k0],
                        smem_a.ket[r0][k0 + 4],
                        smem_a.ket[r1][k0 + 4]
                    };
                    q38_gdn_wy::mma_m16n8k16_f16(
                        s_acc[mr][nt], a_frag, smem_sb[warp_id][br][k0], smem_sb[warp_id][br][k0 + 4]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
            *reinterpret_cast<float2*>(S_vh + r0 * 128 + c0) =
                make_float2(s_acc[mr][nt][0], s_acc[mr][nt][1]);
            *reinterpret_cast<float2*>(S_vh + r1 * 128 + c0) =
                make_float2(s_acc[mr][nt][2], s_acc[mr][nt][3]);
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 5. Chunkwise-64 WY GDN Stage C: Parallel `RMSNormGated` (`Grid (48, ceil(B / 4))`, `Block 128`)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void q38_gdn_wy_norm_gate(
    float* o_io_batch,                          // [b_count, 6144] (in-place!)
    const float* gdn_in_batch,                  // [b_count, 16480] (`+10240` = `Z[6144]`)
    const float* __restrict__ norm_w,           // [128]
    int32_t use_sigmoid_gate,
    int32_t b_count) {
    const int vh = blockIdx.x;                  // 0..47
    const int warp_id = threadIdx.x >> 5;       // 0..3
    const int lane = threadIdx.x & 31;          // 0..31
    const int b = blockIdx.y * 4 + warp_id;

    q38_gdn_wy::pdl_wait();
    if (b < b_count) {
        float4* row_ptr4 = reinterpret_cast<float4*>(
            o_io_batch + static_cast<size_t>(b) * 6144u + vh * 128) + lane;
        const float4* z_ptr4 = reinterpret_cast<const float4*>(
            gdn_in_batch + static_cast<size_t>(b) * 16480u + 10240u + vh * 128) + lane;
        const float4 nw4 = reinterpret_cast<const float4*>(norm_w)[lane];

        float4 o4 = *row_ptr4;
        float sq = q38_gdn_wy::warp_sum(o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w);
        float inv_rms = q38_gdn_wy::ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
        float4 z4 = *z_ptr4;

        float g0 = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z4.x) : q38_gdn_wy::ptx_silu(z4.x);
        float g1 = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z4.y) : q38_gdn_wy::ptx_silu(z4.y);
        float g2 = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z4.z) : q38_gdn_wy::ptx_silu(z4.z);
        float g3 = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z4.w) : q38_gdn_wy::ptx_silu(z4.w);

        *row_ptr4 = make_float4(
            o4.x * inv_rms * nw4.x * g0,
            o4.y * inv_rms * nw4.y * g1,
            o4.z * inv_rms * nw4.z * g2,
            o4.w * inv_rms * nw4.w * g3);
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 6. High-Occupancy `0-ULP` Solo `hc_down_inj_10k` (`Grid (324|320, 1)`, `Block 320` = `10` warps)
// Each thread (`g = threadIdx.x`, `0..319`) computes ONE group (`0` loop stalls!) using `112 KiB` L1
// (`4` CTAs/SM = `40` warps/SM = `83.3%` occupancy vs `5.9` warps/SM before), then warps `0..1`
// reduce the `5` stride-64 partials in exact `0..4` order (`0.000000 ULP` match to `q38_hc_down_inj_10k`!).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(320, 4) void q38_hc_down_inj_10k_fast(
    const uint4* __restrict__ down_w,     // [320, 320]
    const uint32_t* __restrict__ down_sc, // [320, 160]
    const uint32_t* __restrict__ down_bi, // [320, 160]
    const uint4* __restrict__ inj_w,      // [4, 320] (nullable when `has_inject == 0`)
    const uint32_t* __restrict__ inj_sc,  // [4, 160]
    const uint32_t* __restrict__ inj_bi,  // [4, 160]
    const float4* hc_normed4,             // [2560] (`10,240` floats)
    float* hc_low_out,                    // [320]
    float* hc_inj4_out,                   // [4]
    int32_t has_inject) {
    __shared__ float smem_grp[2][5][2][32]; // `2,560 B` (`2` rows/CTA -> halves `hc_normed4` L2 traffic!)
    __shared__ float smem_pair[2][2];       // `16 B`

    const int row0 = blockIdx.x * 2;
    const int row1 = row0 + 1;
    const int max_rows = has_inject ? 324 : 320;
    const int tid = threadIdx.x;          // 0..319 (`g = tid`)
    const int warp_id = tid >> 5;         // 0..9
    const int half_id = warp_id & 1;      // 0 or 1
    const int iter_k = warp_id >> 1;      // 0..4
    const int lane = tid & 31;

    q38_gdn_wy::pdl_wait();
    if (row0 < max_rows) {
        const bool has_r1 = (row1 < max_rows);
        const uint4* rw0 = (row0 < 320)
            ? (down_w + static_cast<size_t>(row0) * 320u)
            : (inj_w + static_cast<size_t>(row0 - 320) * 320u);
        const uint32_t* rsc0 = (row0 < 320)
            ? (down_sc + static_cast<size_t>(row0) * 160u)
            : (inj_sc + static_cast<size_t>(row0 - 320) * 160u);
        const uint32_t* rbi0 = (row0 < 320)
            ? (down_bi + static_cast<size_t>(row0) * 160u)
            : (inj_bi + static_cast<size_t>(row0 - 320) * 160u);
        const uint4* rw1 = has_r1
            ? ((row1 < 320) ? (down_w + static_cast<size_t>(row1) * 320u)
                            : (inj_w + static_cast<size_t>(row1 - 320) * 320u))
            : rw0;
        const uint32_t* rsc1 = has_r1
            ? ((row1 < 320) ? (down_sc + static_cast<size_t>(row1) * 160u)
                            : (inj_sc + static_cast<size_t>(row1 - 320) * 160u))
            : rsc0;
        const uint32_t* rbi1 = has_r1
            ? ((row1 < 320) ? (down_bi + static_cast<size_t>(row1) * 160u)
                            : (inj_bi + static_cast<size_t>(row1 - 320) * 160u))
            : rbi0;

        const int g = tid;
        uint4 pk0, pk1;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pk0.x), "=r"(pk0.y), "=r"(pk0.z), "=r"(pk0.w)
                     : "l"(rw0 + g));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pk1.x), "=r"(pk1.y), "=r"(pk1.z), "=r"(pk1.w)
                     : "l"(rw1 + g));
        float sc0 = q38_gdn_wy::load_bf16_from_u32_array(rsc0, g);
        float bi0 = q38_gdn_wy::load_bf16_from_u32_array(rbi0, g);
        float sc1 = q38_gdn_wy::load_bf16_from_u32_array(rsc1, g);
        float bi1 = q38_gdn_wy::load_bf16_from_u32_array(rbi1, g);
        const float4* xg = hc_normed4 + g * 8;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        float s_even[4], s_odd[4];
        #pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            uint32_t w0 = (w_idx == 0) ? pk0.x : ((w_idx == 1) ? pk0.y : ((w_idx == 2) ? pk0.z : pk0.w));
            uint32_t w1 = (w_idx == 0) ? pk1.x : ((w_idx == 1) ? pk1.y : ((w_idx == 2) ? pk1.z : pk1.w));
            float4 x0 = xg[w_idx * 2];
            float4 x1 = xg[w_idx * 2 + 1];
            s_even[w_idx] = (x0.x + x0.y) + (x0.z + x0.w);
            s_odd[w_idx] = (x1.x + x1.y) + (x1.z + x1.w);

            a00 = __fmaf_rn(static_cast<float>(w0 & 0xFu), x0.x, a00);
            a01 = __fmaf_rn(static_cast<float>((w0 >> 4) & 0xFu), x0.y, a01);
            a02 = __fmaf_rn(static_cast<float>((w0 >> 8) & 0xFu), x0.z, a02);
            a03 = __fmaf_rn(static_cast<float>((w0 >> 12) & 0xFu), x0.w, a03);
            a00 = __fmaf_rn(static_cast<float>((w0 >> 16) & 0xFu), x1.x, a00);
            a01 = __fmaf_rn(static_cast<float>((w0 >> 20) & 0xFu), x1.y, a01);
            a02 = __fmaf_rn(static_cast<float>((w0 >> 24) & 0xFu), x1.z, a02);
            a03 = __fmaf_rn(static_cast<float>((w0 >> 28) & 0xFu), x1.w, a03);

            a10 = __fmaf_rn(static_cast<float>(w1 & 0xFu), x0.x, a10);
            a11 = __fmaf_rn(static_cast<float>((w1 >> 4) & 0xFu), x0.y, a11);
            a12 = __fmaf_rn(static_cast<float>((w1 >> 8) & 0xFu), x0.z, a12);
            a13 = __fmaf_rn(static_cast<float>((w1 >> 12) & 0xFu), x0.w, a13);
            a10 = __fmaf_rn(static_cast<float>((w1 >> 16) & 0xFu), x1.x, a10);
            a11 = __fmaf_rn(static_cast<float>((w1 >> 20) & 0xFu), x1.y, a11);
            a12 = __fmaf_rn(static_cast<float>((w1 >> 24) & 0xFu), x1.z, a12);
            a13 = __fmaf_rn(static_cast<float>((w1 >> 28) & 0xFu), x1.w, a13);
        }
        float grp_sum = ((s_even[0] + s_even[2]) + (s_even[1] + s_even[3]))
                      + ((s_odd[0] + s_odd[2]) + (s_odd[1] + s_odd[3]));
        smem_grp[0][iter_k][half_id][lane] = __fmaf_rn((a00 + a01) + (a02 + a03), sc0, bi0 * grp_sum);
        smem_grp[1][iter_k][half_id][lane] = __fmaf_rn((a10 + a11) + (a12 + a13), sc1, bi1 * grp_sum);
    }
    __syncthreads();

    // Warps 0..1 reduce row0, warps 2..3 reduce row1 in parallel!
    if (row0 < max_rows && warp_id < 4) {
        const int r_local = warp_id >> 1;
        const int h_local = warp_id & 1;
        float part = ((((smem_grp[r_local][0][h_local][lane] + smem_grp[r_local][1][h_local][lane])
                      + smem_grp[r_local][2][h_local][lane])
                      + smem_grp[r_local][3][h_local][lane])
                      + smem_grp[r_local][4][h_local][lane]);
        part = q38_gdn_wy::warp_sum(part);
        if (lane == 0) {
            smem_pair[r_local][h_local] = part;
        }
    }
    __syncthreads();

    if (row0 < max_rows && tid < 2) {
        const int r = row0 + tid;
        if (r < max_rows) {
            float v = smem_pair[tid][0] + smem_pair[tid][1];
            if (r < 320) {
                hc_low_out[r] = q38_gdn_wy::ptx_silu(v * 0.25f);
            } else {
                hc_inj4_out[r - 320] = v;
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 7. Full-SM `0-ULP` Solo BF16 Router (`Grid (128, 1)`, `Block 128` = `4` rows/CTA)
// Replaces `64`-CTA router (which left `46` of `110` SMs idle) with `128` CTAs.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void q38_bf16_router_512_fast(
    const uint4* __restrict__ w_bf16_u128, // [512, 320]
    const float4* x4,                      // [640]
    float* logits512) {                    // [512]
    __shared__ float4 smem_x9[80 * 9];     // `11,520 B` SMEM
    const int tid = threadIdx.x;
    q38_gdn_wy::pdl_wait();
    for (int i = tid; i < 640; i += 128) {
        smem_x9[(i >> 3) * 9 + (i & 7)] = x4[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row < q38_gdn_wy::kExp) {
        const uint4* w_row = w_bf16_u128 + static_cast<size_t>(row) * 320u;
        float a0 = 0.0f, a1 = 0.0f;
        for (int c8 = lane; c8 < 320; c8 += 32) {
            uint4 pk = w_row[c8];
            const int idx4 = c8 * 2;
            const int base9 = (idx4 >> 3) * 9 + (idx4 & 7);
            float4 u = smem_x9[base9];
            float4 v = smem_x9[base9 + 1];
            a0 += q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)) * u.x
                + q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)) * u.z
                + q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu)) * v.x
                + q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu)) * v.z;
            a1 += q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)) * u.y
                + q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)) * u.w
                + q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.z >> 16)) * v.y
                + q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>(pk.w >> 16)) * v.w;
        }
        float acc = q38_gdn_wy::warp_sum(a0 + a1);
        if (lane == 0) logits512[row] = acc;
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 8, 9, 13 & 14. Wide-64 (`Block 128`) & Wide-128 (`Block 256`) Token-Tiled Grouped Z24 MoE
// Tensor Core Prefill with `cp.async.cg` SMEM staging + register weight prefetching!
// ----------------------------------------------------------------------------
namespace q38_gdn_wy {

template <bool Down, int TileTokens, int Threads>
__device__ __forceinline__ void grouped_wide(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    const uint4* uw,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const uint4* sw,
    const unsigned* sc,
    const unsigned* bi,
    const unsigned* x,
    const int* offsets,
    const int* pairs,
    float* route,
    int rows,
    float* y) {
    __shared__ __align__(16) unsigned smem_a[TileTokens][68];
    __shared__ int smem_ids[TileTokens];
    __shared__ int smem_in_row[TileTokens];

    const int tid = threadIdx.x;
    const int m_half = (Threads == 256) ? (tid >> 7) : 0; // 0..1 when `TileTokens == 128`
    const int n_warp = (tid >> 5) & 3;                    // 0..3
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int row0 = blockIdx.x * 32 + n_warp * 8;
    const int weight_row = row0 + ar;
    const int ex = blockIdx.y;
    const bool sh = ex >= kExp;
    constexpr int groups = Down ? leansonic::verified::kQ38MoeGroups32_1481 : leansonic::verified::kQ38DGroups32_1481;
    constexpr int outputs = Down ? leansonic::verified::kQ38Hidden1481 : leansonic::verified::kQ38MoeFf1481;

    pdl_wait();
    const int start = sh ? (ex - kExp) * TileTokens : offsets[ex];
    const int end = sh ? ((start + TileTokens < rows) ? (start + TileTokens) : rows) : offsets[ex + 1];
    if (start >= end) {
        pdl_trigger();
        return;
    }

    auto gate = sh
        ? q38_prefill::shared(sw, sc, bi, weight_row)
        : q38_prefill::routed(w, lo, hi, ex, outputs, weight_row, bases);
    q38_prefill::Expert up = gate;
    if constexpr (!Down) {
        up = sh
            ? q38_prefill::shared(sw, sc, bi, weight_row + kMoeFf)
            : q38_prefill::routed(uw, ulo, uhi, ex, kMoeFf, weight_row, bases >> 16);
    }
    auto scalar = q38_prefill::shared(sw, sc, bi, 2 * kMoeFf);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    for (int t = start; t < end; t += TileTokens) {
        const int n_valid = ((end - t) < TileTokens) ? (end - t) : TileTokens;
        const int n_tiles = (n_valid + 15) >> 4;
        const int padded_rows = n_tiles * 16;

        if (tid < TileTokens) {
            int id = q38_prefill::pair_at(t + tid, end, sh, pairs);
            smem_ids[tid] = id;
            int safe_id = (id < 0) ? 0 : id;
            int tok = safe_id >> 8;
            int slot = tok * 11 + (safe_id & 255);
            smem_in_row[tid] = Down ? slot : tok;
        }
        __syncthreads();

        float ga[4][4] = {};
        float ua[4][4] = {};
        float sa[4][4] = {};

        if (!sh) {
            const bool active_m = (m_half * 4 < n_tiles);
            uint4 gc_next = {};
            float gs_next = 0.0f, gb_next = 0.0f;
            uint4 uc_next = {};
            float us_next = 0.0f, ub_next = 0.0f;

            if (active_m) {
                const int local0 = kp;
                gc_next = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + local0];
                load_z24_sb_pair(
                    gate.lo, gate.hi, gate.row * groups + local0,
                    gate.bases & 255u, (gate.bases >> 8) & 255u, &gs_next, &gb_next);
                if constexpr (!Down) {
                    uc_next = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + local0];
                    load_z24_sb_pair(
                        up.lo, up.hi, up.row * groups + local0,
                        up.bases & 255u, (up.bases >> 8) & 255u, &us_next, &ub_next);
                }
            }

            for (int base = 0; base < groups; base += 4) {
                for (int idx = tid; idx < padded_rows * 16; idx += Threads) {
                    const int r = idx >> 4;
                    const int c16 = idx & 15;
                    const bool valid = (r < n_valid);
                    const size_t in_r = valid ? static_cast<size_t>(smem_in_row[r]) : 0u;
                    const uint4* src_ptr = x4 + (valid
                        ? ((in_r * groups + static_cast<size_t>(base)) * 4u + static_cast<size_t>(c16))
                        : 0u);
                    q38_prefill::copy16(&smem_a[r][c16 * 4], src_ptr, valid);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");

                uint4 gc = gc_next;
                float gs = gs_next, gb = gb_next;
                uint4 uc = uc_next;
                float us = us_next, ub = ub_next;

                if (active_m && (base + 4 < groups)) {
                    const int next_local = base + 4 + kp;
                    gc_next = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + next_local];
                    load_z24_sb_pair(
                        gate.lo, gate.hi, gate.row * groups + next_local,
                        gate.bases & 255u, (gate.bases >> 8) & 255u, &gs_next, &gb_next);
                    if constexpr (!Down) {
                        uc_next = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + next_local];
                        load_z24_sb_pair(
                            up.lo, up.hi, up.row * groups + next_local,
                            up.bases & 255u, (up.bases >> 8) & 255u, &us_next, &ub_next);
                    }
                }

                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();

                if (active_m) {
                    const unsigned gate_words[4] = {gc.x, gc.y, gc.z, gc.w};
                    const unsigned up_words[4] = {uc.x, uc.y, uc.z, uc.w};

                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        float gsc = __shfl_sync(0xFFFFFFFFu, gs, l, 4);
                        float gbi = __shfl_sync(0xFFFFFFFFu, gb, l, 4);
                        float usc = __shfl_sync(0xFFFFFFFFu, us, l, 4);
                        float ubi = __shfl_sync(0xFFFFFFFFu, ub, l, 4);
                        unsigned bg[4], bu[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            unsigned gw = __shfl_sync(0xFFFFFFFFu, gate_words[j], l, 4) >> (kp * 8);
                            bg[j] = q38_prefill::half_pair(
                                fmaf(static_cast<float>(gw & 15u), gsc, gbi),
                                fmaf(static_cast<float>((gw >> 4) & 15u), gsc, gbi));
                            if constexpr (!Down) {
                                unsigned uw_bits = __shfl_sync(0xFFFFFFFFu, up_words[j], l, 4) >> (kp * 8);
                                bu[j] = q38_prefill::half_pair(
                                    fmaf(static_cast<float>(uw_bits & 15u), usc, ubi),
                                    fmaf(static_cast<float>((uw_bits >> 4) & 15u), usc, ubi));
                            }
                        }

                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int g_nt = m_half * 4 + nt;
                            if (g_nt < n_tiles) {
                                const int r0 = g_nt * 16 + ar;
                                #pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    const int k0 = l * 16 + h * 8 + kp;
                                    unsigned a[4] = {
                                        smem_a[r0][k0],
                                        smem_a[r0 + 8][k0],
                                        smem_a[r0][k0 + 4],
                                        smem_a[r0 + 8][k0 + 4]
                                    };
                                    q38_prefill::mma(ga[nt], a, bg[h * 2], bg[h * 2 + 1]);
                                    if constexpr (!Down) {
                                        q38_prefill::mma(ua[nt], a, bu[h * 2], bu[h * 2 + 1]);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            for (int base = 0; base < groups; base += 4) {
                for (int idx = tid; idx < padded_rows * 16; idx += Threads) {
                    const int r = idx >> 4;
                    const int c16 = idx & 15;
                    const bool valid = (r < n_valid);
                    const size_t in_r = valid ? static_cast<size_t>(smem_in_row[r]) : 0u;
                    const uint4* src_ptr = x4 + (valid
                        ? ((in_r * groups + static_cast<size_t>(base)) * 4u + static_cast<size_t>(c16))
                        : 0u);
                    q38_prefill::copy16(&smem_a[r][c16 * 4], src_ptr, valid);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();

                if (m_half * 4 < n_tiles) {
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int g = base + l;
                        unsigned bg[4], bu[4], bs[4];
                        q38_prefill::expert_fragment(gate, groups, g, bg);
                        if constexpr (!Down) {
                            q38_prefill::expert_fragment(up, groups, g, bu);
                            if (row0 == 0) {
                                q38_prefill::expert_fragment(scalar, groups, g, bs);
                            }
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int g_nt = m_half * 4 + nt;
                            if (g_nt < n_tiles) {
                                const int r0 = g_nt * 16 + ar;
                                #pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    const int k0 = l * 16 + h * 8 + kp;
                                    unsigned a[4] = {
                                        smem_a[r0][k0],
                                        smem_a[r0 + 8][k0],
                                        smem_a[r0][k0 + 4],
                                        smem_a[r0 + 8][k0 + 4]
                                    };
                                    q38_prefill::mma(ga[nt], a, bg[h * 2], bg[h * 2 + 1]);
                                    if constexpr (!Down) {
                                        q38_prefill::mma(ua[nt], a, bu[h * 2], bu[h * 2 + 1]);
                                        if (row0 == 0) {
                                            q38_prefill::mma(sa[nt], a, bs[h * 2], bs[h * 2 + 1]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int g_nt = m_half * 4 + nt;
            if (g_nt < n_tiles) {
                const int r0 = g_nt * 16 + ar;
                const int ids_pair[2] = {smem_ids[r0], smem_ids[r0 + 8]};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int id = ids_pair[j >> 1];
                    if (id < 0) continue;
                    size_t slot = static_cast<size_t>(id >> 8) * 11u + static_cast<size_t>(id & 255);
                    int feature = row0 + kp * 2 + (j & 1);
                    if constexpr (Down) {
                        y[slot * kD + feature] = ga[nt][j] * route[slot];
                    } else {
                        y[slot * kMoeFf + feature] = ptx_silu(ga[nt][j]) * ua[nt][j];
                        if (sh && feature == 0) {
                            route[slot] = ptx_sigmoid(sa[nt][j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    pdl_trigger();
}

} // namespace q38_gdn_wy

extern "C" __global__ __launch_bounds__(128) void q38_moe_prefill_tc_z24_up_wide64(
    const uint4* gate,
    const unsigned* glo,
    const unsigned* ghi,
    const uint4* up,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const uint4* shared,
    const unsigned* sc,
    const unsigned* bi,
    const unsigned* x,
    const int* offsets,
    const int* pairs,
    int rows,
    float* route,
    float* y) {
    q38_gdn_wy::grouped_wide<false, 64, 128>(
        gate, glo, ghi, up, ulo, uhi, bases, shared, sc, bi, x, offsets, pairs, route, rows, y);
}

extern "C" __global__ __launch_bounds__(128) void q38_moe_prefill_tc_z24_down_wide64(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    unsigned bases,
    const uint4* shared,
    const unsigned* sc,
    const unsigned* bi,
    const unsigned* x,
    const int* offsets,
    const int* pairs,
    float* route,
    int rows,
    float* y) {
    q38_gdn_wy::grouped_wide<true, 64, 128>(
        w, lo, hi, nullptr, nullptr, nullptr, bases, shared, sc, bi, x, offsets, pairs, route, rows, y);
}

// ----------------------------------------------------------------------------
// 10, 11 & 12. Compact Active-Expert `0-ULP` Grouped MoE for `T = 2..8` Verify
// Eliminates `513`-slice empty-CTA wave drain AND deduplicates shared + repeated
// routed experts (`~43%` less weight bandwidth than `moe_up_swiglu11_z24_bn`)
// with a 100% static grid per `b_count` (`Grid (80, 10*B+1)` / `(40, 10*B+1)`).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512) void q38_moe_build_active_b8(
    const int32_t* sel_ids10_batch,        // [b_count, 10]
    int32_t b_count,
    int32_t* expert_offsets,               // [513]
    int32_t* expert_pairs,                 // [b_count * 10]
    int32_t* active_experts) {             // [b_count * 10 + 1] (`512` = shared, `-1` = inactive)
    __shared__ int32_t smem_sel[leansonic::verified::kQ38MoeBuildActiveMaxPairs1712];
    __shared__ int32_t smem_warp_tot[16];
    __shared__ int32_t smem_act_tot[16];

    const int tid = threadIdx.x;           // 0..511
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_pairs = b_count * q38_gdn_wy::kTopK;

    q38_gdn_wy::pdl_wait();
    if (tid < total_pairs) {
        smem_sel[tid] = sel_ids10_batch[tid];
    }
    __syncthreads();

    int cnt = 0;
    for (int i = 0; i < total_pairs; ++i) {
        if (smem_sel[i] == tid) cnt += 1;
    }
    int is_act = (cnt > 0) ? 1 : 0;

    int prefix = cnt;
    int act_prefix = is_act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, prefix, off);
        int a = __shfl_up_sync(0xFFFFFFFFu, act_prefix, off);
        if (lane >= off) {
            prefix += n;
            act_prefix += a;
        }
    }
    if (lane == 31) {
        smem_warp_tot[warp_id] = prefix;
        smem_act_tot[warp_id] = act_prefix;
    }
    __syncthreads();

    if (warp_id == 0) {
        int wt = (lane < 16) ? smem_warp_tot[lane] : 0;
        int at = (lane < 16) ? smem_act_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int nw = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            int na = __shfl_up_sync(0xFFFFFFFFu, at, off);
            if (lane >= off) {
                wt += nw;
                at += na;
            }
        }
        if (lane < 16) {
            smem_warp_tot[lane] = wt;
            smem_act_tot[lane] = at;
        }
    }
    __syncthreads();

    const int warp_base = (warp_id > 0) ? smem_warp_tot[warp_id - 1] : 0;
    const int excl_start = warp_base + prefix - cnt;
    expert_offsets[tid] = excl_start;
    if (tid == 511) {
        expert_offsets[512] = excl_start + cnt;
    }

    if (cnt > 0) {
        int wr = excl_start;
        for (int i = 0; i < total_pairs; ++i) {
            if (smem_sel[i] == tid) {
                int b = i / q38_gdn_wy::kTopK;
                int k = i - b * q38_gdn_wy::kTopK;
                expert_pairs[wr] = (b << 8) | k;
                wr += 1;
            }
        }
    }

    const int act_warp_base = (warp_id > 0) ? smem_act_tot[warp_id - 1] : 0;
    const int act_excl = act_warp_base + act_prefix - is_act;
    const int total_routed_active = smem_act_tot[15];

    if (tid == 0) {
        active_experts[0] = 512; // Schedule Shared Expert first!
    }
    if (is_act) {
        active_experts[1 + act_excl] = tid;
    }
    if (1 + total_routed_active + tid <= total_pairs) {
        active_experts[1 + total_routed_active + tid] = -1;
    }
    q38_gdn_wy::pdl_trigger();
}

extern "C" __global__ __launch_bounds__(512) void q38_moe_verify_grouped_z24_up81(
    const uint4* __restrict__ sw_gate_w,
    const uint32_t* __restrict__ sw_gate_sb_lo,
    const uint32_t* __restrict__ sw_gate_sb_hi,
    const uint4* __restrict__ sw_up_w,
    const uint32_t* __restrict__ sw_up_sb_lo,
    const uint32_t* __restrict__ sw_up_sb_hi,
    uint32_t packed_bases_m1,
    const uint4* __restrict__ sh_gu_gate_w,
    const uint32_t* __restrict__ sh_gu_sc,
    const uint32_t* __restrict__ sh_gu_bi,
    const float4* x4_batch,                // [b_count, 640]
    const int32_t* expert_offsets,         // [513]
    const int32_t* expert_pairs,           // [b_count * 10]
    const int32_t* active_experts,         // [b_count * 10 + 1]
    int32_t b_count,
    float* sel_wts11_batch,                // [b_count, 11]
    float* act11_batch) {                  // [b_count, 11, 640]
    // Dynamic SMEM sized `min(b_count, 4) * 80 * 9 * 16 B` (`23,040 B` at `B = 2` -> `2 CTAs/SM`!)
    extern __shared__ float4 smem_x9[];
    __shared__ float smem_gu[4][16];

    q38_gdn_wy::pdl_wait();
    const int ex = active_experts[blockIdx.y];
    if (ex < 0) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int start = (ex < q38_gdn_wy::kExp) ? expert_offsets[ex] : 0;
    const int end = (ex < q38_gdn_wy::kExp) ? expert_offsets[ex + 1] : b_count;
    if (start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x * 8 + (warp_id >> 1);
    const int is_up = warp_id & 1;

    const int tile_t = (b_count < 4) ? ((b_count > 0) ? b_count : 1) : 4;
    for (int base_i = start; base_i < end; base_i += tile_t) {
        const int n_sub = ((end - base_i) < tile_t) ? (end - base_i) : tile_t;
        int pairs_t[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_sub) {
                int pr = (ex < q38_gdn_wy::kExp) ? expert_pairs[base_i + t] : (((base_i + t) << 8) | 10);
                pairs_t[t] = pr;
                int b_t = pr >> 8;
                const float4* src_x = x4_batch + static_cast<size_t>(b_t) * 640u;
                q38_gdn_wy::stage_x_groups_smem9(src_x, smem_x9 + t * 80 * 9, 80, tid, 512);
            }
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ex < q38_gdn_wy::kExp) {
            const Z24ExpertProj p = resolve_z24_expert_proj(
                is_up ? sw_up_w : sw_gate_w,
                is_up ? sw_up_sb_lo : sw_gate_sb_lo,
                is_up ? sw_up_sb_hi : sw_gate_sb_hi,
                ex, q38_gdn_wy::kMoeFf, m);
            const uint4* w_ptr = p.w + p.row_offset * 80u;
            const uint32_t base_sc_m1 = is_up ? ((packed_bases_m1 >> 16) & 0xFFu) : (packed_bases_m1 & 0xFFu);
            const uint32_t base_bi_m1 = is_up ? ((packed_bases_m1 >> 24) & 0xFFu) : ((packed_bases_m1 >> 8) & 0xFFu);

            for (int g = lane; g < 80; g += 32) {
                uint4 pk = w_ptr[g];
                float sc, bi;
                q38_gdn_wy::load_z24_sb_pair(
                    p.sb_lo, p.sb_hi, p.row_offset * 80u + static_cast<size_t>(g),
                    base_sc_m1, base_bi_m1, &sc, &bi);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_sub) {
                        acc[t] += q38_gdn_wy::dot_q4_group32_smem9(pk, sc, bi, smem_x9 + (t * 80 + g) * 9);
                    }
                }
            }
        } else {
            const size_t row = static_cast<size_t>(is_up * q38_gdn_wy::kMoeFf + m);
            for (int g = lane; g < 80; g += 32) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_sub) {
                        acc[t] += q38_gdn_wy::shared_group_dot(
                            sh_gu_gate_w, sh_gu_sc, sh_gu_bi, row * 80u + g, smem_x9 + (t * 80 + g) * 9);
                    }
                }
            }
            if (blockIdx.x == 0 && warp_id == 0) {
                float sg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int g = lane; g < 80; g += 32) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_sub) {
                            sg_acc[t] += q38_gdn_wy::shared_group_dot(
                                sh_gu_gate_w, sh_gu_sc, sh_gu_bi, 1280u * 80u + g, smem_x9 + (t * 80 + g) * 9);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_sub) {
                        float sg = q38_gdn_wy::warp_sum(sg_acc[t]);
                        if (lane == 0) {
                            int b_t = pairs_t[t] >> 8;
                            sel_wts11_batch[static_cast<size_t>(b_t) * 11u + 10u] = q38_gdn_wy::ptx_sigmoid(sg);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_sub) {
                float dot = q38_gdn_wy::warp_sum(acc[t]);
                if (lane == 0) smem_gu[t][warp_id] = dot;
            }
        }
        __syncthreads();

        if (lane == 0 && is_up == 0) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_sub) {
                    int b_t = pairs_t[t] >> 8;
                    int k_t = pairs_t[t] & 0xFF;
                    float g = smem_gu[t][warp_id];
                    float u = smem_gu[t][warp_id + 1];
                    act11_batch[(static_cast<size_t>(b_t) * 11u + k_t) * q38_gdn_wy::kMoeFf + m] =
                        q38_gdn_wy::ptx_silu(g) * u;
                }
            }
        }
        __syncthreads();
    }
    q38_gdn_wy::pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256) void q38_moe_verify_grouped_z24_down81(
    const uint4* __restrict__ sw_down_w,
    const uint32_t* __restrict__ sw_down_sb_lo,
    const uint32_t* __restrict__ sw_down_sb_hi,
    uint32_t down_bases_m1,
    const uint4* __restrict__ sh_down_w,
    const uint32_t* __restrict__ sh_down_sc,
    const uint32_t* __restrict__ sh_down_bi,
    const float4* act11_4_batch,           // [b_count * 11, 160]
    const int32_t* expert_offsets,         // [513]
    const int32_t* expert_pairs,           // [b_count * 10]
    const int32_t* active_experts,         // [b_count * 10 + 1]
    const float* sel_wts11_batch,          // [b_count, 11]
    int32_t b_count,
    float* down_part_out) {                // [b_count, 11, 2560]
    // Dynamic SMEM sized `min(b_count, 8) * 20 * 9 * 16 B` (`5,760 B` at `B = 2` -> `6 CTAs/SM`!)
    extern __shared__ float4 smem_a9[];

    q38_gdn_wy::pdl_wait();
    const int ex = active_experts[blockIdx.y];
    if (ex < 0) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int start = (ex < q38_gdn_wy::kExp) ? expert_offsets[ex] : 0;
    const int end = (ex < q38_gdn_wy::kExp) ? expert_offsets[ex + 1] : b_count;
    if (start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_row = lane >> 2;
    const int sub_lane = lane & 3;
    const int row = blockIdx.x * 64 + warp_id * 8 + sub_row;
    const uint32_t lane4_mask = 0xFu << (sub_row * 4);
    const uint32_t base_sc_m1 = down_bases_m1 & 0xFFu;
    const uint32_t base_bi_m1 = (down_bases_m1 >> 8) & 0xFFu;

    const int tile_t = (b_count < 8) ? ((b_count > 0) ? b_count : 1) : 8;
    for (int base_i = start; base_i < end; base_i += tile_t) {
        const int n_sub = ((end - base_i) < tile_t) ? (end - base_i) : tile_t;
        int pairs_t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n_sub) {
                int pr = (ex < q38_gdn_wy::kExp) ? expert_pairs[base_i + t] : (((base_i + t) << 8) | 10);
                pairs_t[t] = pr;
                int b_t = pr >> 8;
                int k_t = pr & 0xFF;
                const float4* src_a = act11_4_batch + (static_cast<size_t>(b_t) * 11u + k_t) * 160u;
                q38_gdn_wy::stage_x_groups_smem9(src_a, smem_a9 + t * 20 * 9, 20, tid);
            }
        }
        __syncthreads();

        if (row < q38_gdn_wy::kD) {
            float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (ex < q38_gdn_wy::kExp) {
                const Z24ExpertProj p = resolve_z24_expert_proj(
                    sw_down_w, sw_down_sb_lo, sw_down_sb_hi, ex, q38_gdn_wy::kD, row);
                const uint4* rw = p.w + p.row_offset * 20u;
                const size_t g_base = p.row_offset * 20u;
                if (n_sub == 1) {
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int g = it * 4 + sub_lane;
                        uint4 pk = rw[g];
                        float sc, bi;
                        q38_gdn_wy::load_z24_sb_pair(
                            p.sb_lo, p.sb_hi, g_base + static_cast<size_t>(g),
                            base_sc_m1, base_bi_m1, &sc, &bi);
                        dot[0] += q38_gdn_wy::dot_q4_group32_smem9(pk, sc, bi, smem_a9 + g * 9);
                    }
                } else if (n_sub == 2) {
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int g = it * 4 + sub_lane;
                        uint4 pk = rw[g];
                        float sc, bi;
                        q38_gdn_wy::load_z24_sb_pair(
                            p.sb_lo, p.sb_hi, g_base + static_cast<size_t>(g),
                            base_sc_m1, base_bi_m1, &sc, &bi);
                        dot[0] += q38_gdn_wy::dot_q4_group32_smem9(pk, sc, bi, smem_a9 + g * 9);
                        dot[1] += q38_gdn_wy::dot_q4_group32_smem9(pk, sc, bi, smem_a9 + (20 + g) * 9);
                    }
                } else {
                    #pragma unroll 1
                    for (int it = 0; it < 5; ++it) {
                        const int g = it * 4 + sub_lane;
                        uint4 pk = rw[g];
                        float sc, bi;
                        q38_gdn_wy::load_z24_sb_pair(
                            p.sb_lo, p.sb_hi, g_base + static_cast<size_t>(g),
                            base_sc_m1, base_bi_m1, &sc, &bi);
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < n_sub) {
                                dot[t] += q38_gdn_wy::dot_q4_group32_smem9(pk, sc, bi, smem_a9 + (t * 20 + g) * 9);
                            }
                        }
                    }
                }
            } else {
                #pragma unroll 1
                for (int it = 0; it < 5; ++it) {
                    const int g = it * 4 + sub_lane;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < n_sub) {
                            dot[t] += q38_gdn_wy::shared_group_dot(
                                sh_down_w, sh_down_sc, sh_down_bi, row * 20u + g, smem_a9 + (t * 20 + g) * 9);
                        }
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < n_sub) {
                    float d_val = dot[t];
                    d_val += __shfl_xor_sync(lane4_mask, d_val, 2);
                    d_val += __shfl_xor_sync(lane4_mask, d_val, 1);
                    if (sub_lane == 0) {
                        int b_t = pairs_t[t] >> 8;
                        int k_t = pairs_t[t] & 0xFF;
                        size_t slot = static_cast<size_t>(b_t) * 11u + k_t;
                        down_part_out[slot * q38_gdn_wy::kD + row] = d_val * sel_wts11_batch[slot];
                    }
                }
            }
        }
        __syncthreads();
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 15. `128 x 128 x 32` 2-Stage `cp.async.cg` Tensor Core Packed GEMM (`Block 256`)
// Doubles arithmetic intensity (`64 FLOP/B` vs `32 FLOP/B`) and quadruples per-CTA
// MMA density (`64 x 32` per warp across `2 x 4` warps, `40,960 B <= 48 KiB` SMEM).
// ----------------------------------------------------------------------------
namespace q38_gdn_wy {

__device__ __forceinline__ int swz32_u16(int r, int ofs) {
    return ofs ^ (((r >> 1) & 3) << 3);
}

__device__ __forceinline__ int swz64_u16(int r, int ofs) {
    return ofs ^ ((r & 7) << 3);
}

struct PackedTile128 {
    __align__(16) unsigned short a[128][32];
    __align__(16) unsigned short b[128][32];
};

struct PackedTile64x128 {
    __align__(16) unsigned short a[64][32];
    __align__(16) unsigned short b[128][32];
};

__device__ __forceinline__ void stage_packed_128(
    PackedTile128& tile,
    const unsigned short* x,
    const unsigned short* w,
    int k,
    int depth,
    int rows,
    int tokens) {
    const int tid = threadIdx.x; // 0..511 (`Block 512`: 1 `cp.async` per thread per operand, 0 loop!)
    const int r = tid >> 2;
    const int ofs = (tid & 3) * 8;
    const int swz = swz32_u16(r, ofs);
    const int t = blockIdx.y * 128 + r;
    const int n = blockIdx.x * 128 + r;
    const bool ax = (t < tokens) && (k + ofs < depth);
    const bool bw = (n < rows) && (k + ofs < depth);
    q38_prefill::copy16(&tile.a[r][swz], x + (ax ? (static_cast<size_t>(t) * depth + k + ofs) : 0u), ax);
    q38_prefill::copy16(&tile.b[r][swz], w + (bw ? (static_cast<size_t>(n) * depth + k + ofs) : 0u), bw);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void stage_packed_64x128(
    PackedTile64x128& tile,
    const unsigned short* x,
    const unsigned short* w,
    int k,
    int depth,
    int rows,
    int tokens,
    int block_threads) {
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += block_threads) {
        const int r = i >> 2;
        const int ofs = (i & 3) * 8;
        const int t = blockIdx.y * 64 + r;
        const bool ax = (t < tokens) && (k + ofs < depth);
        q38_prefill::copy16(
            &tile.a[r][swz32_u16(r, ofs)],
            x + (ax ? (static_cast<size_t>(t) * depth + k + ofs) : 0u),
            ax);
    }
    for (int i = tid; i < 512; i += block_threads) {
        const int r = i >> 2;
        const int ofs = (i & 3) * 8;
        const int n = blockIdx.x * 128 + r;
        const bool bw = (n < rows) && (k + ofs < depth);
        q38_prefill::copy16(
            &tile.b[r][swz32_u16(r, ofs)],
            w + (bw ? (static_cast<size_t>(n) * depth + k + ofs) : 0u),
            bw);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

} // namespace q38_gdn_wy

extern "C" __global__ __launch_bounds__(512, 1) void q38_prefill_packed_gemm_128(
    const unsigned short* x,
    const unsigned short* w,
    float* y,
    float* y_inj,
    int tokens,
    int rows,
    int depth,
    int stride,
    int silu_quarter) {
    extern __shared__ q38_gdn_wy::PackedTile128 smem_tiles128[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 2; // 0..3 (`32` rows each, `16` warps/SM = `4` warps/sub-partition!)
    const int warp_n = warp & 3;  // 0..3 (`32` cols each)
    const int n_stages = depth >> 5;

    float acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_packed_128(smem_tiles128[0], x, w, 0, depth, rows, tokens);
    if (n_stages > 1) {
        q38_gdn_wy::stage_packed_128(smem_tiles128[1], x, w, 32, depth, rows, tokens);
    }

    for (int s = 0; s < n_stages; ++s) {
        const int slot = s % 3;
        if (s + 2 < n_stages) {
            q38_gdn_wy::stage_packed_128(
                smem_tiles128[(s + 2) % 3], x, w, (s + 2) * 32, depth, rows, tokens);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (s + 1 < n_stages) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_all;" ::: "memory");
        }
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned a[2][4], b[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, h * 16 + (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_tiles128[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, h * 16 + ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_tiles128[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b[j][0]), "=r"(b[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_prefill::mma(acc[i][j], a[i], b[j][0], b[j][1]);
                }
            }
        }
        __syncthreads();
    }

    const bool can_vec2 = (y_inj == nullptr) && ((stride & 1) == 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n0 = blockIdx.x * 128 + warp_n * 32 + j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                const int t = blockIdx.y * 128 + warp_m * 32 + i * 16 + (lane >> 2) + r_sub * 8;
                if (t < tokens) {
                    float v0 = acc[i][j][r_sub * 2 + 0];
                    float v1 = acc[i][j][r_sub * 2 + 1];
                    if (can_vec2 && n0 + 1 < rows) {
                        if (silu_quarter) {
                            v0 = q38_gdn_wy::ptx_silu(v0 * 0.25f);
                            v1 = q38_gdn_wy::ptx_silu(v1 * 0.25f);
                        }
                        *reinterpret_cast<float2*>(y + static_cast<size_t>(t) * stride + n0) =
                            make_float2(v0, v1);
                    } else {
                        #pragma unroll
                        for (int c_sub = 0; c_sub < 2; ++c_sub) {
                            const int n = n0 + c_sub;
                            if (n < rows) {
                                const float val = (c_sub == 0) ? v0 : v1;
                                if (y_inj != nullptr) {
                                    if (n < 320) {
                                        y[static_cast<size_t>(t) * 320u + n] = q38_gdn_wy::ptx_silu(val * 0.25f);
                                    } else {
                                        y_inj[static_cast<size_t>(t) * 4u + (n - 320)] = val;
                                    }
                                } else {
                                    y[static_cast<size_t>(t) * stride + n] =
                                        silu_quarter ? q38_gdn_wy::ptx_silu(val * 0.25f) : val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// 15b. `64 x 128 x 32` 2-Stage XOR-Swizzled Packed GEMM (`Block 256`, `24 KiB` SMEM -> `2` CTAs/SM = `16` warps/SM!)
// Saturates all `110` SMs on narrow/medium `N` projections (`hc.down+inj`, `router`, `sh_gu`, `out_proj`).
extern "C" __global__ __launch_bounds__(256, 2) void q38_prefill_packed_gemm_64x128(
    const unsigned short* x,
    const unsigned short* w,
    float* y,
    float* y_inj,
    int tokens,
    int rows,
    int depth,
    int stride,
    int silu_quarter) {
    __shared__ q38_gdn_wy::PackedTile64x128 tile[2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 2; // 0..1 (`32` rows each)
    const int warp_n = warp & 3;  // 0..3 (`32` cols each)

    float acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_packed_64x128(tile[0], x, w, 0, depth, rows, tokens, 256);

    for (int k = 0; k < depth; k += 32) {
        const int slot = (k >> 5) & 1;
        q38_gdn_wy::stage_packed_64x128(tile[slot ^ 1], x, w, k + 32, depth, rows, tokens, 256);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned a[2][4], b[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, h * 16 + (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, h * 16 + ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b[j][0]), "=r"(b[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_prefill::mma(acc[i][j], a[i], b[j][0], b[j][1]);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int t = blockIdx.y * 64 + warp_m * 32 + i * 16 + (lane >> 2) + (v >> 1) * 8;
                const int n = blockIdx.x * 128 + warp_n * 32 + j * 8 + (lane & 3) * 2 + (v & 1);
                if (t < tokens && n < rows) {
                    const float val = acc[i][j][v];
                    if (y_inj != nullptr) {
                        if (n < 320) {
                            y[static_cast<size_t>(t) * 320u + n] = q38_gdn_wy::ptx_silu(val * 0.25f);
                        } else {
                            y_inj[static_cast<size_t>(t) * 4u + (n - 320)] = val;
                        }
                    } else {
                        y[static_cast<size_t>(t) * stride + n] =
                            silu_quarter ? q38_gdn_wy::ptx_silu(val * 0.25f) : val;
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// 16b. `64 x 128` Unpacked-Weight Tensor Core `hc.up` + 4-Stream Mix + Dual FP32/FP16 Output
// (`Grid (20, ceil(tokens / 64))`, `Block 256`, `24 KiB` SMEM -> `2` CTAs/SM = `16` warps/SM!)
extern "C" __global__ __launch_bounds__(256, 2) void q38_gr_up_mix_packed64(
    const unsigned short* low_fp16,        // [tokens, 320]
    const unsigned short* up_fp16,         // [10240, 320]
    const uint32_t* normed_hc_fp16,        // [tokens, 5120] (`f16x2` `[tokens, 10240]`)
    float* mixed_f32,                      // optional `[tokens, 2560]` (`nullptr` when `tokens >= 256`!)
    uint32_t* packed_mixed_fp16,           // [tokens, 1280] (`f16x2` `[tokens, 2560]`)
    uint32_t* mixed_i8_u32,                // optional `[tokens, 640]` (`int8x4` `[tokens, 2560]`)
    float* mixed_sc,                       // optional `[40, mixed_sc_stride]`
    int32_t mixed_sc_stride,
    int tokens) {
    __shared__ q38_gdn_wy::PackedTile64x128 tile[2];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;          // 0..1 (`32` tokens each)
    const int warp_n = warp & 3;           // 0..3 (`32` cols each)
    const int t0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 128;

    float mix_acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();

    for (int s = 0; s < 4; ++s) {
        const unsigned short* w_s = up_fp16 + static_cast<size_t>(s * q38_gdn_wy::kD) * 320u;
        float acc[2][4][4] = {};
        q38_gdn_wy::stage_packed_64x128(tile[0], low_fp16, w_s, 0, 320, q38_gdn_wy::kD, tokens, 256);

        #pragma unroll
        for (int k = 0; k < 320; k += 32) {
            const int slot = (k >> 5) & 1;
            q38_gdn_wy::stage_packed_64x128(tile[slot ^ 1], low_fp16, w_s, k + 32, 320, q38_gdn_wy::kD, tokens, 256);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned a[2][4], b[4][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int ra = warp_m * 32 + i * 16 + (lane & 15);
                    const int oa = q38_gdn_wy::swz32_u16(ra, h * 16 + (lane >> 4) * 8);
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].a[ra][oa]));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                        : "r"(addr) : "memory");
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int rb = warp_n * 32 + j * 8 + (lane & 7);
                    const int ob = q38_gdn_wy::swz32_u16(rb, h * 16 + ((lane >> 3) & 1) * 8);
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].b[rb][ob]));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                        : "=r"(b[j][0]), "=r"(b[j][1])
                        : "r"(addr) : "memory");
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        q38_prefill::mma(acc[i][j], a[i], b[j][0], b[j][1]);
                    }
                }
            }
            __syncthreads();
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();

        uint32_t* smem_nh = reinterpret_cast<uint32_t*>(&tile[0]); // [64][68] (`17,408 B <= 24,576 B`)
        const int r_ld_base = tid >> 4;
        const int c16 = tid & 15;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_loc = p * 16 + r_ld_base;
            const int t = t0 + r_loc;
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            if (t < tokens) {
                const size_t base_u32 =
                    (static_cast<size_t>(t) * q38_gdn_wy::kHcD + s * q38_gdn_wy::kD + col0) >> 1;
                v4 = reinterpret_cast<const uint4*>(normed_hc_fp16 + base_u32)[c16];
            }
            *reinterpret_cast<uint4*>(&smem_nh[r_loc * 68 + c16 * 4]) = v4;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    const int r_loc = warp_m * 32 + i * 16 + (lane >> 2) + r_sub * 8;
                    const int c_u32 = warp_n * 16 + j * 4 + (lane & 3);
                    if (t0 + r_loc < tokens) {
                        float2 nh = q38_gdn_wy::unpack_f16x2(smem_nh[r_loc * 68 + c_u32]);
                        mix_acc[i][j][r_sub * 2 + 0] += q38_gdn_wy::ptx_sigmoid(acc[i][j][r_sub * 2 + 0]) * nh.x;
                        mix_acc[i][j][r_sub * 2 + 1] += q38_gdn_wy::ptx_sigmoid(acc[i][j][r_sub * 2 + 1]) * nh.y;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (mixed_f32 == nullptr && mixed_i8_u32 != nullptr) {
        float* smem_ep = reinterpret_cast<float*>(&tile[0]); // [32][132] (`16,896 B <= 24,576 B`)
        const int ep_r_base = tid >> 5;       // 0..7
        const int ep_gsub = (tid >> 4) & 1;   // 0..1
        const int ep_sub16 = tid & 15;        // 0..15
        #pragma unroll
        for (int half_m = 0; half_m < 2; ++half_m) {
            if (warp_m == half_m) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c_loc = warp_n * 32 + j * 8 + (lane & 3) * 2;
                        #pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r32 = i * 16 + (lane >> 2) + r_sub * 8;
                            *reinterpret_cast<float2*>(&smem_ep[r32 * 132 + c_loc]) = make_float2(
                                mix_acc[i][j][r_sub * 2 + 0] * 0.25f,
                                mix_acc[i][j][r_sub * 2 + 1] * 0.25f);
                        }
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r32 = it * 8 + ep_r_base;
                const int t = t0 + half_m * 32 + r32;
                const float4 v =
                    *reinterpret_cast<const float4*>(&smem_ep[r32 * 132 + ep_gsub * 64 + ep_sub16 * 4]);
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                if (t < tokens) {
                    const size_t base_col = static_cast<size_t>(t) * q38_gdn_wy::kD + col0;
                    reinterpret_cast<uint2*>(packed_mixed_fp16 + (base_col >> 1))[ep_gsub * 16 + ep_sub16] =
                        make_uint2(q38_gdn_wy::pack_f16x2(v.x, v.y), q38_gdn_wy::pack_f16x2(v.z, v.w));
                    if (mixed_i8_u32 != nullptr) {
                        const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const float inv = (amax > 0.0f) ? (127.0f * leansonic::qwen38::ptx_rcp(amax)) : 0.0f;
                        auto cl = [](int q) -> uint32_t {
                            int c = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                            return static_cast<uint32_t>(c) & 0xFFu;
                        };
                        mixed_i8_u32[(base_col >> 2) + ep_gsub * 16 + ep_sub16] =
                            cl(__float2int_rn(v.x * inv))
                            | (cl(__float2int_rn(v.y * inv)) << 8)
                            | (cl(__float2int_rn(v.z * inv)) << 16)
                            | (cl(__float2int_rn(v.w * inv)) << 24);
                        if (ep_sub16 == 0) {
                            const size_t g64 = static_cast<size_t>(blockIdx.x * 2 + ep_gsub);
                            mixed_sc[g64 * static_cast<size_t>(mixed_sc_stride) + t] = sx;
                        }
                    }
                }
            }
            if (half_m == 0) {
                __syncthreads();
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    const int t = t0 + warp_m * 32 + i * 16 + (lane >> 2) + r_sub * 8;
                    const int c = col0 + warp_n * 32 + j * 8 + (lane & 3) * 2;
                    if (t < tokens) {
                        const float m0 = mix_acc[i][j][r_sub * 2 + 0] * 0.25f;
                        const float m1 = mix_acc[i][j][r_sub * 2 + 1] * 0.25f;
                        const size_t off = static_cast<size_t>(t) * q38_gdn_wy::kD + c;
                        if (mixed_f32 != nullptr) {
                            *reinterpret_cast<float2*>(mixed_f32 + off) = make_float2(m0, m1);
                        }
                        packed_mixed_fp16[off >> 1] = q38_gdn_wy::pack_f16x2(m0, m1);
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// ----------------------------------------------------------------------------
// 16. `64`-Token-Tiled Tensor Core `hc.up` + 4-Stream Mix (`Grid (320, ceil(T/64))`, `Block 128`)
// Uses `20,480 B` SMEM (`3` CTAs/SM = `12` warps/SM under `64 KiB` carveout!) across two 5-group
// stages while reusing unpacked Q4/Q8 `hc.up` weights across `4` `M=16` tiles (`0-ULP` vs `gr_up_mix_tc`).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 3) void q38_gr_up_mix_tc_wide64(
    const uint4* w,
    const unsigned* sc,
    const unsigned* bi,
    const float* low,
    const float* hc,
    const float* rs,
    const float* gamma,
    float* mixed,
    int tokens) {
    __shared__ union {
        unsigned low16[64][80];  // `20,480 B` (`[64, 80]` f16x2 = `5` groups)
        float out[4][32][9];     // `4,608 B` (`32`-row epilogue stage)
    } smem_u;

    const int tid = threadIdx.x;
    const int stream = tid >> 5;
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int t0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 8;
    const int n_valid = ((tokens - t0) < 64) ? (tokens - t0) : 64;
    const int n_tiles = (n_valid + 15) >> 4;

    q38_gdn_wy::pdl_wait();
    if (n_valid <= 0) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const float4* low4 = reinterpret_cast<const float4*>(low);
    auto weight = q38_prefill::shared(w, sc, bi, stream * q38_gdn_wy::kD + col0 + ar);
    float acc[4][4] = {};

    #pragma unroll
    for (int half_g = 0; half_g < 2; ++half_g) {
        for (int idx = tid; idx < 64 * 40; idx += 128) {
            const int r = idx / 40;
            const int c40 = idx % 40;
            float4 z = (r < n_valid)
                ? low4[static_cast<size_t>(t0 + r) * 80u + half_g * 40 + c40]
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            smem_u.low16[r][c40 * 2 + 0] = q38_prefill::half_pair(z.x, z.y);
            smem_u.low16[r][c40 * 2 + 1] = q38_prefill::half_pair(z.z, z.w);
        }
        __syncthreads();

        #pragma unroll
        for (int g_loc = 0; g_loc < 5; ++g_loc) {
            unsigned b[4];
            q38_prefill::expert_fragment(weight, 10, half_g * 5 + g_loc, b);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt < n_tiles) {
                    const int r0 = nt * 16 + ar;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int k0 = g_loc * 16 + h * 8 + kp;
                        unsigned a[4] = {
                            smem_u.low16[r0][k0],
                            smem_u.low16[r0 + 8][k0],
                            smem_u.low16[r0][k0 + 4],
                            smem_u.low16[r0 + 8][k0 + 4]
                        };
                        q38_prefill::mma(acc[nt], a, b[h * 2], b[h * 2 + 1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int half_r = 0; half_r < 2; ++half_r) {
        const int r_base = half_r * 32;
        if (r_base < n_valid) {
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const int nt = half_r * 2 + nt_loc;
                if (nt < n_tiles) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int r_loc = nt_loc * 16 + ar + (v >> 1) * 8;
                        const int c = kp * 2 + (v & 1);
                        const int t = t0 + r_base + r_loc;
                        const int col = stream * q38_gdn_wy::kD + col0 + c;
                        if (t < tokens) {
                            smem_u.out[stream][r_loc][c] = q38_gdn_wy::ptx_sigmoid(acc[nt][v])
                                * ((hc[static_cast<size_t>(t) * q38_gdn_wy::kHcD + col] * rs[t * 4 + stream]) * gamma[col]);
                        }
                    }
                }
            }
            __syncthreads();

            const int valid_half = ((n_valid - r_base) < 32) ? (n_valid - r_base) : 32;
            for (int idx = tid; idx < valid_half * 8; idx += 128) {
                const int r_loc = idx >> 3;
                const int c = idx & 7;
                mixed[static_cast<size_t>(t0 + r_base + r_loc) * q38_gdn_wy::kD + col0 + c] =
                    ((smem_u.out[0][r_loc][c] + smem_u.out[2][r_loc][c])
                   + (smem_u.out[1][r_loc][c] + smem_u.out[3][r_loc][c])) * 0.25f;
            }
            if (half_r == 0) {
                __syncthreads();
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 17 & 18. Parallel `0-ULP` Layer-1 PLE Gate + Dilated-3 Conv4 for Wide Prefill
// Replaces 4-CTA sequential `q38_ple_inject_seq_b` (`26.5 ms` at `4K`) with
// `Grid (4, B)` gate/norm prep + `Grid (40, ceil(B/8))` parallel causal conv (`< 0.5 ms`).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void q38_ple_prep_wide(
    const float* hc_batch,                    // [b_count, 10240]
    const float* kv_batch,                    // [b_count, 12800]
    const float* __restrict__ norm_key_w,     // [4, 2560]
    const float* __restrict__ norm_query_w,   // [4, 2560]
    const float* __restrict__ norm_conv_w,    // [4, 2560]
    float* gv_out,                            // [b_count, 10240]
    float* gvn_out) {                         // [b_count, 10240]
    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float smem_c[8];
    __shared__ float smem_scalars[4];

    const int s = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* nk_s = norm_key_w + s * q38_gdn_wy::kD;
    const float* nq_s = norm_query_w + s * q38_gdn_wy::kD;
    const float* nc_s = norm_conv_w + s * q38_gdn_wy::kD;

    q38_gdn_wy::pdl_wait();
    const float* hc_s = hc_batch + static_cast<size_t>(b) * q38_gdn_wy::kHcD + s * q38_gdn_wy::kD;
    const float* kv_b = kv_batch + static_cast<size_t>(b) * (q38_gdn_wy::kHcD + q38_gdn_wy::kD);
    const float* kr_s = kv_b + s * q38_gdn_wy::kD;
    const float* val_raw = kv_b + q38_gdn_wy::kHcD;

    float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
    for (int d = tid; d < q38_gdn_wy::kD; d += 256) {
        float kv = kr_s[d];
        float qv = hc_s[d];
        float vv = val_raw[d];
        sq_k += kv * kv;
        sq_q += qv * qv;
        sq_v += vv * vv;
    }
    sq_k = q38_gdn_wy::warp_sum(sq_k);
    sq_q = q38_gdn_wy::warp_sum(sq_q);
    sq_v = q38_gdn_wy::warp_sum(sq_v);
    if (lane == 0) {
        smem_a[warp_id] = sq_k;
        smem_b[warp_id] = sq_q;
        smem_c[warp_id] = sq_v;
    }
    __syncthreads();

    if (warp_id == 0) {
        float tk = (lane < 8) ? smem_a[lane] : 0.0f;
        float tq = (lane < 8) ? smem_b[lane] : 0.0f;
        float tv = (lane < 8) ? smem_c[lane] : 0.0f;
        tk = q38_gdn_wy::warp_sum(tk);
        tq = q38_gdn_wy::warp_sum(tq);
        tv = q38_gdn_wy::warp_sum(tv);
        if (lane == 0) {
            smem_scalars[0] = q38_gdn_wy::ptx_rsqrt(tk * (1.0f / 2560.0f) + 1e-6f);
            smem_scalars[1] = q38_gdn_wy::ptx_rsqrt(tq * (1.0f / 2560.0f) + 1e-6f);
            smem_scalars[3] = tv * (1.0f / 2560.0f);
        }
    }
    __syncthreads();

    const float inv_k = smem_scalars[0];
    const float inv_q = smem_scalars[1];
    float dot = 0.0f;
    for (int d = tid; d < q38_gdn_wy::kD; d += 256) {
        dot += (kr_s[d] * inv_k * nk_s[d]) * (hc_s[d] * inv_q * nq_s[d]);
    }
    dot = q38_gdn_wy::warp_sum(dot);
    if (lane == 0) smem_a[warp_id] = dot;
    __syncthreads();

    if (warp_id == 0) {
        float td = (lane < 8) ? smem_a[lane] : 0.0f;
        td = q38_gdn_wy::warp_sum(td);
        if (lane == 0) {
            float g = td * 0.01976423537605237f;
            float g_abs = fabsf(g);
            float g_clamp = (g_abs < 1e-6f) ? 1e-6f : g_abs;
            float signed_sqrt = (g > 0.0f)
                ? q38_gdn_wy::ptx_sqrt(g_clamp)
                : ((g < 0.0f) ? -q38_gdn_wy::ptx_sqrt(g_clamp) : 0.0f);
            float sig = q38_gdn_wy::ptx_sigmoid(signed_sqrt);
            smem_scalars[2] = sig;
            smem_scalars[3] = q38_gdn_wy::ptx_rsqrt(sig * sig * smem_scalars[3] + 1e-6f);
        }
    }
    __syncthreads();

    const float sig_g = smem_scalars[2];
    const float inv_gv = smem_scalars[3];
    const size_t base_off = static_cast<size_t>(b) * q38_gdn_wy::kHcD + s * q38_gdn_wy::kD;
    for (int d = tid; d < q38_gdn_wy::kD; d += 256) {
        float gv = sig_g * val_raw[d];
        gv_out[base_off + d] = gv;
        gvn_out[base_off + d] = gv * inv_gv * nc_s[d];
    }
    q38_gdn_wy::pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256) void q38_ple_conv_wide(
    float* hc_batch,                          // [b_count, 10240]
    const float* gv_in,                       // [b_count, 10240]
    const float* gvn_in,                      // [b_count, 10240]
    const float4* __restrict__ conv_w4,       // [10240]
    const float* ple_hist9,                   // [9, 10240] (immutable incoming history)
    float* ple_next_hist9,                    // [9, 10240] (outgoing history)
    const int32_t* pos0_ptr,
    int32_t b_count) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int first = blockIdx.y * 8;

    q38_gdn_wy::pdl_wait();
    if (ch < q38_gdn_wy::kHcD) {
        const int pos0 = *pos0_ptr;
        const float4 cw = conv_w4[ch];
        for (int row = first; row < first + 8 && row < b_count; ++row) {
            const int pos = pos0 + row;
            const float x_m9 = (row >= 9)
                ? gvn_in[static_cast<size_t>(row - 9) * q38_gdn_wy::kHcD + ch]
                : ple_hist9[static_cast<size_t>(pos % 9) * q38_gdn_wy::kHcD + ch];
            const float x_m6 = (row >= 6)
                ? gvn_in[static_cast<size_t>(row - 6) * q38_gdn_wy::kHcD + ch]
                : ple_hist9[static_cast<size_t>((pos + 3) % 9) * q38_gdn_wy::kHcD + ch];
            const float x_m3 = (row >= 3)
                ? gvn_in[static_cast<size_t>(row - 3) * q38_gdn_wy::kHcD + ch]
                : ple_hist9[static_cast<size_t>((pos + 6) % 9) * q38_gdn_wy::kHcD + ch];
            const float gvn = gvn_in[static_cast<size_t>(row) * q38_gdn_wy::kHcD + ch];
            const float gv = gv_in[static_cast<size_t>(row) * q38_gdn_wy::kHcD + ch];

            if (row >= b_count - 9) {
                ple_next_hist9[static_cast<size_t>(pos % 9) * q38_gdn_wy::kHcD + ch] = gvn;
            }
            const float c_out = q38_gdn_wy::ptx_silu(cw.x * x_m9 + cw.y * x_m6 + cw.z * x_m3 + cw.w * gvn);
            hc_batch[static_cast<size_t>(row) * q38_gdn_wy::kHcD + ch] += gv + c_out;
        }
        if (b_count < 9 && first == 0) {
            for (int r = b_count; r < 9; ++r) {
                const int slot = (pos0 + r) % 9;
                ple_next_hist9[static_cast<size_t>(slot) * q38_gdn_wy::kHcD + ch] =
                    ple_hist9[static_cast<size_t>(slot) * q38_gdn_wy::kHcD + ch];
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 19. Full-40-Warp/SM `0-ULP` 2-Row/Warp Q4 GEMV (`cols = 2560`, `Block 256`, `5` CTAs/SM!)
// Preserves full `5 CTAs * 8 warps = 40 warps/SM` (`83.3%` occupancy!) while halving CTA count
// and `smem_x9` reads (`0.000000 ULP` match to `q38_q4_gemv_2560`).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 5) void q38_q4_gemv_2560_r2(
    const uint4* __restrict__ w_u128,      // [rows, 80]
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ bi_u32,   // [rows, 40]
    const float4* x4,                      // [640]
    float* y,                              // [rows]
    int32_t rows,
    int32_t post_mode) {
    __shared__ float4 smem_x9[80 * 9];

    const int tid = threadIdx.x;
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_x_groups_smem9(x4, smem_x9, 80, tid, 256);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 16 + warp_id * 2;
    const int row1 = row0 + 1;

    if (row0 < rows) {
        const bool has_r1 = (row1 < rows);
        const uint4* rw0 = w_u128 + static_cast<size_t>(row0) * 80u;
        const uint32_t* rsc0 = sc_u32 + static_cast<size_t>(row0) * 40u;
        const uint32_t* rbi0 = bi_u32 + static_cast<size_t>(row0) * 40u;
        const uint4* rw1 = has_r1 ? (w_u128 + static_cast<size_t>(row1) * 80u) : rw0;
        const uint32_t* rsc1 = has_r1 ? (sc_u32 + static_cast<size_t>(row1) * 40u) : rsc0;
        const uint32_t* rbi1 = has_r1 ? (bi_u32 + static_cast<size_t>(row1) * 40u) : rbi0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g = lane; g < 80; g += 32) {
            const float4* smem_grp9 = smem_x9 + g * 9;
            const float grp_sum = smem_grp9[8].x;

            uint4 pk0 = rw0[g];
            uint4 pk1 = rw1[g];
            float sc0 = q38_gdn_wy::load_bf16_from_u32_array(rsc0, g);
            float bi0 = q38_gdn_wy::load_bf16_from_u32_array(rbi0, g);
            float sc1 = q38_gdn_wy::load_bf16_from_u32_array(rsc1, g);
            float bi1 = q38_gdn_wy::load_bf16_from_u32_array(rbi1, g);

            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

            #pragma unroll
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                const float4 x0 = smem_grp9[w_idx * 2];
                const float4 x1 = smem_grp9[w_idx * 2 + 1];
                uint32_t w0 = (w_idx == 0) ? pk0.x : ((w_idx == 1) ? pk0.y : ((w_idx == 2) ? pk0.z : pk0.w));
                uint32_t w1 = (w_idx == 0) ? pk1.x : ((w_idx == 1) ? pk1.y : ((w_idx == 2) ? pk1.z : pk1.w));

                a00 = __fmaf_rn(static_cast<float>(w0 & 0xFu), x0.x, a00);
                a01 = __fmaf_rn(static_cast<float>((w0 >> 4) & 0xFu), x0.y, a01);
                a02 = __fmaf_rn(static_cast<float>((w0 >> 8) & 0xFu), x0.z, a02);
                a03 = __fmaf_rn(static_cast<float>((w0 >> 12) & 0xFu), x0.w, a03);
                a00 = __fmaf_rn(static_cast<float>((w0 >> 16) & 0xFu), x1.x, a00);
                a01 = __fmaf_rn(static_cast<float>((w0 >> 20) & 0xFu), x1.y, a01);
                a02 = __fmaf_rn(static_cast<float>((w0 >> 24) & 0xFu), x1.z, a02);
                a03 = __fmaf_rn(static_cast<float>((w0 >> 28) & 0xFu), x1.w, a03);

                a10 = __fmaf_rn(static_cast<float>(w1 & 0xFu), x0.x, a10);
                a11 = __fmaf_rn(static_cast<float>((w1 >> 4) & 0xFu), x0.y, a11);
                a12 = __fmaf_rn(static_cast<float>((w1 >> 8) & 0xFu), x0.z, a12);
                a13 = __fmaf_rn(static_cast<float>((w1 >> 12) & 0xFu), x0.w, a13);
                a10 = __fmaf_rn(static_cast<float>((w1 >> 16) & 0xFu), x1.x, a10);
                a11 = __fmaf_rn(static_cast<float>((w1 >> 20) & 0xFu), x1.y, a11);
                a12 = __fmaf_rn(static_cast<float>((w1 >> 24) & 0xFu), x1.z, a12);
                a13 = __fmaf_rn(static_cast<float>((w1 >> 28) & 0xFu), x1.w, a13);
            }

            acc0 += __fmaf_rn((a00 + a01) + (a02 + a03), sc0, bi0 * grp_sum);
            acc1 += __fmaf_rn((a10 + a11) + (a12 + a13), sc1, bi1 * grp_sum);
        }

        float v0 = q38_gdn_wy::warp_sum(acc0);
        float v1 = q38_gdn_wy::warp_sum(acc1);
        if (lane == 0) {
            if (post_mode == 1) {
                v0 = q38_gdn_wy::ptx_silu(v0 * 0.25f);
                v1 = q38_gdn_wy::ptx_silu(v1 * 0.25f);
            } else if (post_mode == 2) {
                v0 = q38_gdn_wy::ptx_sigmoid(v0);
                v1 = q38_gdn_wy::ptx_sigmoid(v1);
            }
            y[row0] = v0;
            if (has_r1) {
                y[row1] = v1;
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 22, 23 & 24. LPT Work-Tile Queue MoE Prefill (`Block 128`, `3` CTAs/SM = `330` CTAs/wave!)
// Splits multi-tile hot experts (`cnt > 64`) + shared expert (`512`) into parallel `<= 64`-token
// work tiles scheduled FIRST across all `110` SMs (`0` single-SM straggler tail!), and accumulates
// `down` directly into `d_b_branch_out` via hardware L2 `atomicAdd` (`0 B` `down_part` traffic!).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512) void q38_moe_build_tiles_wide(
    const int32_t* offsets,                // [513]
    int32_t tile_tokens,                   // `64` or `128`
    int32_t max_tiles,
    int4* out_tiles) {                     // [max_tiles] `{ex, start, end, 0}`
    __shared__ int32_t smem_hot_w[16];
    __shared__ int32_t smem_cold_w[16];

    const int tid = threadIdx.x;           // 0..511
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile_step = (tile_tokens == 112) ? 112 : ((tile_tokens == 96) ? 96 : ((tile_tokens == 128) ? 128 : 64));

    q38_gdn_wy::pdl_wait();
    const int start = offsets[tid];
    const int end = offsets[tid + 1];
    const int cnt = end - start;
    const int n_tiles = (tile_step == 112)
        ? static_cast<int>((static_cast<unsigned>(cnt + 111) >> 4) / 7u)
        : ((tile_step == 96)
            ? static_cast<int>((static_cast<unsigned>(cnt + 95) >> 5) / 3u)
            : ((tile_step == 128) ? ((cnt + 127) >> 7) : ((cnt + 63) >> 6)));
    const int hot_cnt = (n_tiles > 1) ? n_tiles : 0;
    const int cold_cnt = (n_tiles == 1) ? 1 : 0;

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
    const int total_active = total_hot + total_cold;

    if (hot_cnt > 0) {
        for (int k = 0; k < hot_cnt; ++k) {
            int s0 = start + k * tile_step;
            int s1 = (s0 + tile_step < end) ? (s0 + tile_step) : end;
            int dst = hot_excl + k;
            if (dst < max_tiles) {
                out_tiles[dst] = make_int4(tid, s0, s1, 0);
            }
        }
    } else if (cold_cnt == 1) {
        int dst = total_hot + cold_excl;
        if (dst < max_tiles) {
            out_tiles[dst] = make_int4(tid, start, end, 0);
        }
    }

    for (int idx = total_active + tid; idx < max_tiles; idx += 512) {
        out_tiles[idx] = make_int4(-1, 0, 0, 0);
    }
    q38_gdn_wy::pdl_trigger();
}

namespace q38_gdn_wy {

template <bool Down>
__device__ __forceinline__ void grouped_tile128(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    const uint4* uw,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const unsigned* x,
    const int4* tiles,
    const int* pairs,
    const float* route,
    int col_block_off,
    int out_stride,
    void* y_out) {
    __shared__ __align__(16) unsigned short smem_a[2][128][32]; // `16,384 B` (`64 KiB` L1 preserved!)
    __shared__ int smem_ids[128];
    __shared__ int smem_in_row[128];

    q38_gdn_wy::pdl_wait();
    const int4 tile = tiles[blockIdx.y];
    const int ex = tile.x;
    const int start = tile.y;
    const int end = tile.z;
    if (ex < 0 || ex >= kExp || start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;        // 0..255 (`8` warps, `2` CTAs/SM = `16` warps/SM!)
    const int m_half = tid >> 7;        // 0..1 (`64` tokens each)
    const int n_warp = (tid >> 5) & 3;  // 0..3 (`8` output rows each)
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int local_row0 = blockIdx.x * 32 + n_warp * 8;
    const int row0 = (col_block_off + static_cast<int>(blockIdx.x)) * 32 + n_warp * 8;
    const int weight_row = row0 + ar;
    constexpr int groups = Down ? leansonic::verified::kQ38MoeGroups32_1481 : leansonic::verified::kQ38DGroups32_1481;
    constexpr int outputs = Down ? leansonic::verified::kQ38Hidden1481 : leansonic::verified::kQ38MoeFf1481;

    auto gate = q38_prefill::routed(w, lo, hi, ex, outputs, weight_row, bases);
    q38_prefill::Expert up = gate;
    if constexpr (!Down) {
        up = q38_prefill::routed(uw, ulo, uhi, ex, kMoeFf, weight_row, bases >> 16);
    }
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    const int n_valid = end - start;
    const int n_tiles = (n_valid + 15) >> 4;
    const int padded_rows = n_tiles * 16;
    const bool active_m = (m_half * 4 < n_tiles);

    if (tid < 128) {
        int id = (start + tid < end) ? pairs[start + tid] : -1;
        smem_ids[tid] = id;
        int safe_id = (id < 0) ? 0 : id;
        int tok = safe_id >> 8;
        int slot10 = tok * 10 + (safe_id & 255);
        smem_in_row[tid] = Down ? slot10 : tok;
    }
    __syncthreads();

    auto stage_moe_a128 = [&](int stg, int grp) {
        for (int idx = tid; idx < padded_rows * 4; idx += 256) {
            const int r = idx >> 2;
            const int c4 = idx & 3;
            const int ofs = c4 * 8;
            const bool valid = (r < n_valid) && (grp < groups);
            const size_t in_r = valid ? static_cast<size_t>(smem_in_row[r]) : 0u;
            const uint4* src_ptr = x4 + (valid
                ? ((in_r * groups + static_cast<size_t>(grp)) * 4u + static_cast<size_t>(c4))
                : 0u);
            q38_prefill::copy16(&smem_a[stg][r][swz32_u16(r, ofs)], src_ptr, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float ga[4][4] = {};
    float ua[4][4] = {};

    stage_moe_a128(0, 0);

    uint4 gc_next = {};
    float gs_next = 0.0f, gb_next = 0.0f;
    uint4 uc_next = {};
    float us_next = 0.0f, ub_next = 0.0f;
    if (active_m) {
        gc_next = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + kp];
        load_z24_sb_pair(
            gate.lo, gate.hi, gate.row * groups + kp,
            gate.bases & 255u, (gate.bases >> 8) & 255u, &gs_next, &gb_next);
        if constexpr (!Down) {
            uc_next = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + kp];
            load_z24_sb_pair(
                up.lo, up.hi, up.row * groups + kp,
                up.bases & 255u, (up.bases >> 8) & 255u, &us_next, &ub_next);
        }
    }

    uint4 gc = {};
    float gs = 0.0f, gb = 0.0f;
    uint4 uc = {};
    float us = 0.0f, ub = 0.0f;

    for (int grp = 0; grp < groups; ++grp) {
        const int stg = grp & 1;
        stage_moe_a128(stg ^ 1, grp + 1);

        if (active_m && (grp & 3) == 0) {
            gc = gc_next;
            gs = gs_next;
            gb = gb_next;
            uc = uc_next;
            us = us_next;
            ub = ub_next;
            if (grp + 4 < groups) {
                const int next_local = grp + 4 + kp;
                gc_next = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + next_local];
                load_z24_sb_pair(
                    gate.lo, gate.hi, gate.row * groups + next_local,
                    gate.bases & 255u, (gate.bases >> 8) & 255u, &gs_next, &gb_next);
                if constexpr (!Down) {
                    uc_next = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + next_local];
                    load_z24_sb_pair(
                        up.lo, up.hi, up.row * groups + next_local,
                        up.bases & 255u, (up.bases >> 8) & 255u, &us_next, &ub_next);
                }
            }
        }

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        if (active_m) {
            const unsigned gate_words[4] = {gc.x, gc.y, gc.z, gc.w};
            const unsigned up_words[4] = {uc.x, uc.y, uc.z, uc.w};
            const int l = grp & 3;
            float gsc = __shfl_sync(0xFFFFFFFFu, gs, l, 4);
            float gbi = __shfl_sync(0xFFFFFFFFu, gb, l, 4);
            float usc = __shfl_sync(0xFFFFFFFFu, us, l, 4);
            float ubi = __shfl_sync(0xFFFFFFFFu, ub, l, 4);
            unsigned bg[4], bu[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned gw = __shfl_sync(0xFFFFFFFFu, gate_words[j], l, 4) >> (kp * 8);
                bg[j] = q38_prefill::half_pair(
                    fmaf(static_cast<float>(gw & 15u), gsc, gbi),
                    fmaf(static_cast<float>((gw >> 4) & 15u), gsc, gbi));
                if constexpr (!Down) {
                    unsigned uw_bits = __shfl_sync(0xFFFFFFFFu, up_words[j], l, 4) >> (kp * 8);
                    bu[j] = q38_prefill::half_pair(
                        fmaf(static_cast<float>(uw_bits & 15u), usc, ubi),
                        fmaf(static_cast<float>((uw_bits >> 4) & 15u), usc, ubi));
                }
            }

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int g_nt = m_half * 4 + nt;
                if (g_nt < n_tiles) {
                    const int ra = g_nt * 16 + (lane & 15);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int oa = swz32_u16(ra, h * 16 + (lane >> 4) * 8);
                        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[stg][ra][oa]));
                        unsigned a[4];
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                            : "r"(addr) : "memory");
                        q38_prefill::mma(ga[nt], a, bg[h * 2], bg[h * 2 + 1]);
                        if constexpr (!Down) {
                            q38_prefill::mma(ua[nt], a, bu[h * 2], bu[h * 2 + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    if (active_m) {
        const int local_feat0 = local_row0 + kp * 2;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int g_nt = m_half * 4 + nt;
            if (g_nt < n_tiles) {
                const int r0 = g_nt * 16 + ar;
                const int ids_pair[2] = {smem_ids[r0], smem_ids[r0 + 8]};
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    int id = ids_pair[r_sub];
                    if (id < 0) continue;
                    size_t tok = static_cast<size_t>(id >> 8);
                    size_t slot10 = tok * 10u + static_cast<size_t>(id & 255);
                    uint32_t* y_f16x2 = reinterpret_cast<uint32_t*>(y_out);
                    if constexpr (Down) {
                        float w_rt = route[tok * 11u + static_cast<size_t>(id & 255)];
                        y_f16x2[(slot10 * static_cast<size_t>(out_stride) + local_feat0) >> 1] = pack_f16x2(
                            ga[nt][r_sub * 2 + 0] * w_rt,
                            ga[nt][r_sub * 2 + 1] * w_rt);
                    } else {
                        float o0 = ptx_silu(ga[nt][r_sub * 2 + 0]) * ua[nt][r_sub * 2 + 0];
                        float o1 = ptx_silu(ga[nt][r_sub * 2 + 1]) * ua[nt][r_sub * 2 + 1];
                        y_f16x2[(slot10 * kMoeFf + local_feat0) >> 1] = pack_f16x2(o0, o1);
                    }
                }
            }
        }
    }
    pdl_trigger();
}

template <bool Down>
__device__ __forceinline__ void grouped_tile64(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    const uint4* uw,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const unsigned* x,
    const int4* tiles,
    const int* pairs,
    const float* route,
    int col_block_off,
    int out_stride,
    void* y_out) {
    __shared__ __align__(16) unsigned short smem_a[2][64][64]; // `16,384 B` 2-stage XOR-swizzled!
    __shared__ int smem_ids[64];
    __shared__ int smem_in_row[64];

    q38_gdn_wy::pdl_wait();
    const int4 tile = tiles[blockIdx.y];
    const int ex = tile.x;
    const int start = tile.y;
    const int end = tile.z;
    if (ex < 0 || ex >= kExp || start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int local_row0 = blockIdx.x * 32 + (tid >> 5) * 8;
    const int row0 = (col_block_off + static_cast<int>(blockIdx.x)) * 32 + (tid >> 5) * 8;
    const int weight_row = row0 + ar;
    constexpr int groups = Down ? leansonic::verified::kQ38MoeGroups32_1481 : leansonic::verified::kQ38DGroups32_1481;
    constexpr int outputs = Down ? leansonic::verified::kQ38Hidden1481 : leansonic::verified::kQ38MoeFf1481;

    auto gate = q38_prefill::routed(w, lo, hi, ex, outputs, weight_row, bases);
    q38_prefill::Expert up = gate;
    if constexpr (!Down) {
        up = q38_prefill::routed(uw, ulo, uhi, ex, kMoeFf, weight_row, bases >> 16);
    }
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    const int n_valid = end - start;
    const int n_tiles = (n_valid + 15) >> 4;
    const int padded_rows = n_tiles * 16;

    if (tid < 64) {
        int id = (start + tid < end) ? pairs[start + tid] : -1;
        smem_ids[tid] = id;
        int safe_id = (id < 0) ? 0 : id;
        int tok = safe_id >> 8;
        int slot10 = tok * 10 + (safe_id & 255);
        smem_in_row[tid] = Down ? slot10 : tok;
    }
    __syncthreads();

    auto stage_moe_a = [&](int stg, int base2) {
        for (int idx = tid; idx < padded_rows * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int ofs = c8 * 8;
            const bool valid = (r < n_valid) && (base2 < groups);
            const size_t in_r = valid ? static_cast<size_t>(smem_in_row[r]) : 0u;
            const uint4* src_ptr = x4 + (valid
                ? ((in_r * groups + static_cast<size_t>(base2)) * 4u + static_cast<size_t>(c8))
                : 0u);
            q38_prefill::copy16(&smem_a[stg][r][swz64_u16(r, ofs)], src_ptr, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float ga[4][4] = {};
    float ua[4][4] = {};

    stage_moe_a(0, 0);

    uint4 gc_next = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + kp];
    float gs_next = 0.0f, gb_next = 0.0f;
    load_z24_sb_pair(
        gate.lo, gate.hi, gate.row * groups + kp,
        gate.bases & 255u, (gate.bases >> 8) & 255u, &gs_next, &gb_next);
    uint4 uc_next = {};
    float us_next = 0.0f, ub_next = 0.0f;
    if constexpr (!Down) {
        uc_next = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + kp];
        load_z24_sb_pair(
            up.lo, up.hi, up.row * groups + kp,
            up.bases & 255u, (up.bases >> 8) & 255u, &us_next, &ub_next);
    }

    uint4 gc = {};
    float gs = 0.0f, gb = 0.0f;
    uint4 uc = {};
    float us = 0.0f, ub = 0.0f;

    for (int base2 = 0; base2 < groups; base2 += 2) {
        const int stg = (base2 >> 1) & 1;
        stage_moe_a(stg ^ 1, base2 + 2);

        if ((base2 & 2) == 0) {
            gc = gc_next;
            gs = gs_next;
            gb = gb_next;
            uc = uc_next;
            us = us_next;
            ub = ub_next;
            if (base2 + 4 < groups) {
                const int next_local = base2 + 4 + kp;
                gc_next = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + next_local];
                load_z24_sb_pair(
                    gate.lo, gate.hi, gate.row * groups + next_local,
                    gate.bases & 255u, (gate.bases >> 8) & 255u, &gs_next, &gb_next);
                if constexpr (!Down) {
                    uc_next = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + next_local];
                    load_z24_sb_pair(
                        up.lo, up.hi, up.row * groups + next_local,
                        up.bases & 255u, (up.bases >> 8) & 255u, &us_next, &ub_next);
                }
            }
        }

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        const unsigned gate_words[4] = {gc.x, gc.y, gc.z, gc.w};
        const unsigned up_words[4] = {uc.x, uc.y, uc.z, uc.w};
        const int l_base = base2 & 2;

        #pragma unroll
        for (int l_sub = 0; l_sub < 2; ++l_sub) {
            const int l = l_base + l_sub;
            float gsc = __shfl_sync(0xFFFFFFFFu, gs, l, 4);
            float gbi = __shfl_sync(0xFFFFFFFFu, gb, l, 4);
            float usc = __shfl_sync(0xFFFFFFFFu, us, l, 4);
            float ubi = __shfl_sync(0xFFFFFFFFu, ub, l, 4);
            unsigned bg[4], bu[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned gw = __shfl_sync(0xFFFFFFFFu, gate_words[j], l, 4) >> (kp * 8);
                bg[j] = q38_prefill::half_pair(
                    fmaf(static_cast<float>(gw & 15u), gsc, gbi),
                    fmaf(static_cast<float>((gw >> 4) & 15u), gsc, gbi));
                if constexpr (!Down) {
                    unsigned uw_bits = __shfl_sync(0xFFFFFFFFu, up_words[j], l, 4) >> (kp * 8);
                    bu[j] = q38_prefill::half_pair(
                        fmaf(static_cast<float>(uw_bits & 15u), usc, ubi),
                        fmaf(static_cast<float>((uw_bits >> 4) & 15u), usc, ubi));
                }
            }

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt < n_tiles) {
                    const int ra = nt * 16 + (lane & 15);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int oa = swz64_u16(ra, l_sub * 32 + h * 16 + (lane >> 4) * 8);
                        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[stg][ra][oa]));
                        unsigned a[4];
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                            : "r"(addr) : "memory");
                        q38_prefill::mma(ga[nt], a, bg[h * 2], bg[h * 2 + 1]);
                        if constexpr (!Down) {
                            q38_prefill::mma(ua[nt], a, bu[h * 2], bu[h * 2 + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    const int local_feat0 = local_row0 + kp * 2;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < n_tiles) {
            const int r0 = nt * 16 + ar;
            const int ids_pair[2] = {smem_ids[r0], smem_ids[r0 + 8]};
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                int id = ids_pair[r_sub];
                if (id < 0) continue;
                size_t tok = static_cast<size_t>(id >> 8);
                size_t slot10 = tok * 10u + static_cast<size_t>(id & 255);
                uint32_t* y_f16x2 = reinterpret_cast<uint32_t*>(y_out);
                if constexpr (Down) {
                    float w_rt = route[tok * 11u + static_cast<size_t>(id & 255)];
                    y_f16x2[(slot10 * static_cast<size_t>(out_stride) + local_feat0) >> 1] = pack_f16x2(
                        ga[nt][r_sub * 2 + 0] * w_rt,
                        ga[nt][r_sub * 2 + 1] * w_rt);
                } else {
                    float o0 = ptx_silu(ga[nt][r_sub * 2 + 0]) * ua[nt][r_sub * 2 + 0];
                    float o1 = ptx_silu(ga[nt][r_sub * 2 + 1]) * ua[nt][r_sub * 2 + 1];
                    y_f16x2[(slot10 * kMoeFf + local_feat0) >> 1] = pack_f16x2(o0, o1);
                }
            }
        }
    }
    pdl_trigger();
}

} // namespace q38_gdn_wy

extern "C" __global__ __launch_bounds__(128, 3) void q38_moe_prefill_tc_z24_up_tile64(
    const uint4* gate,
    const unsigned* glo,
    const unsigned* ghi,
    const uint4* up,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const unsigned* x,
    const int4* tiles,
    const int* pairs,
    uint32_t* y_act10_fp16) {
    q38_gdn_wy::grouped_tile64<false>(
        gate, glo, ghi, up, ulo, uhi, bases, x, tiles, pairs, nullptr, 0, q38_gdn_wy::kMoeFf, y_act10_fp16);
}

extern "C" __global__ __launch_bounds__(128, 3) void q38_moe_prefill_tc_z24_down_tile64(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    unsigned bases,
    const unsigned* x_act10_fp16,
    const int4* tiles,
    const int* pairs,
    const float* route_wts11,
    int32_t col_block_off,
    int32_t out_stride,
    uint32_t* y_down10_fp16) {
    q38_gdn_wy::grouped_tile64<true>(
        w, lo, hi, nullptr, nullptr, nullptr, bases, x_act10_fp16, tiles, pairs,
        route_wts11, col_block_off, out_stride, y_down10_fp16);
}

// ----------------------------------------------------------------------------
// Track 2 (#314): HostPinned Spilled Single-PCIe-Read Routing, Staging & K-Outer MoE
// Inspired by TensorFold (`ashhart/TensorFold`, MIT — PR #5602 by `@shantanugoel`).
// 1) `q38_moe_build_spilled_plan_wide` partitions active experts into:
//    - Resident `tile64` items (VRAM hot experts + up to `max_stage` multi-tile `cnt > 64`
//      cold experts staged once into GDDR7 scratch via `override_ptrs`), and
//    - Spilled `R_spill = 64` items (`1 <= cnt <= 64` cold HostPinned experts, never split at 16!).
// 2) `q38_moe_stage_spilled_experts` copies any `cnt > 64` cold expert once over PCIe into VRAM.
// 3) `q38_moe_prefill_tc_z24_{up,down}_spilled` (`Block 128`, `3 CTAs/SM`, `16,384 B` SMEM,
//    `64 KiB` L1) runs K-outer (`4` groups = `128` FP16s/slice) so PCIe Z24 weights are read
//    strictly ONCE across up to `64` routed rows!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void q38_moe_build_spilled_plan_wide(
    const int32_t* offsets,                // [513]
    const uint64_t* src_ptr_table,         // `[3, 512]` for Mixed, or `nullptr` for pure HostPinned
    uint64_t hot_vram_lo,
    uint64_t hot_vram_hi,
    int32_t max_res_tiles,
    int32_t max_spilled_items,
    int32_t max_stage,
    uint64_t stage_vram_base,
    uint64_t* override_ptrs,               // `[3, 512]` (`nullptr` if `max_stage == 0 && src_ptr_table != nullptr`)
    int4* out_res_tiles,                   // `[max_res_tiles]`
    int4* out_spilled_items,               // `[max_spilled_items]`
    int32_t* out_stage_list,               // `[max(1, max_stage)]`
    int32_t* out_counts3) {                // `[3]` = `{res_count, spilled_count, stage_count}`
    __shared__ int32_t smem_res_hot[16];
    __shared__ int32_t smem_res_cold[16];
    __shared__ int32_t smem_spilled[16];
    __shared__ int32_t smem_stage_cnt;

    const int tid = threadIdx.x;           // 0..511 (`1` thread per expert!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    q38_gdn_wy::pdl_wait();
    if (tid == 0) {
        smem_stage_cnt = 0;
    }
    if (override_ptrs != nullptr) {
        if (src_ptr_table != nullptr) {
            override_ptrs[tid] = src_ptr_table[tid];
            override_ptrs[512 + tid] = src_ptr_table[512 + tid];
            override_ptrs[1024 + tid] = src_ptr_table[1024 + tid];
        } else {
            override_ptrs[tid] = 0ull;
            override_ptrs[512 + tid] = 0ull;
            override_ptrs[1024 + tid] = 0ull;
        }
    }
    __syncthreads();

    const int start = offsets[tid];
    const int end = offsets[tid + 1];
    const int cnt = end - start;

    bool is_res = false;
    if ((hot_vram_hi > hot_vram_lo) && (src_ptr_table != nullptr)) {
        const uint64_t p = src_ptr_table[tid];
        is_res = (p >= hot_vram_lo) && (p < hot_vram_hi);
    }

    if (!is_res && cnt > 64 && max_stage > 0 && override_ptrs != nullptr && out_stage_list != nullptr) {
        const int slot = atomicAdd(&smem_stage_cnt, 1);
        if (slot < max_stage) {
            out_stage_list[slot] = tid;
            const uint64_t rec_base = stage_vram_base + static_cast<uint64_t>(slot) * (3ull * 972800ull);
            override_ptrs[tid] = rec_base;
            override_ptrs[512 + tid] = rec_base + 972800ull;
            override_ptrs[1024 + tid] = rec_base + 2ull * 972800ull;
            is_res = true;
        }
    }
    __syncthreads();

    const int n_tiles64 = (cnt + 63) >> 6;
    const int r_hot = (is_res && n_tiles64 > 1) ? n_tiles64 : 0;
    const int r_cold = (is_res && n_tiles64 == 1) ? 1 : 0;
    const int sp_cnt = (!is_res && cnt > 0) ? n_tiles64 : 0;

    int rh_p = r_hot, rc_p = r_cold, sp_p = sp_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int nh = __shfl_up_sync(0xFFFFFFFFu, rh_p, off);
        int nc = __shfl_up_sync(0xFFFFFFFFu, rc_p, off);
        int ns = __shfl_up_sync(0xFFFFFFFFu, sp_p, off);
        if (lane >= off) {
            rh_p += nh;
            rc_p += nc;
            sp_p += ns;
        }
    }
    if (lane == 31) {
        smem_res_hot[warp_id] = rh_p;
        smem_res_cold[warp_id] = rc_p;
        smem_spilled[warp_id] = sp_p;
    }
    __syncthreads();

    if (warp_id == 0) {
        int wh = (lane < 16) ? smem_res_hot[lane] : 0;
        int wc = (lane < 16) ? smem_res_cold[lane] : 0;
        int ws = (lane < 16) ? smem_spilled[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int nh = __shfl_up_sync(0xFFFFFFFFu, wh, off);
            int nc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            int ns = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) {
                wh += nh;
                wc += nc;
                ws += ns;
            }
        }
        if (lane < 16) {
            smem_res_hot[lane] = wh;
            smem_res_cold[lane] = wc;
            smem_spilled[lane] = ws;
        }
    }
    __syncthreads();

    const int rh_excl = ((warp_id > 0) ? smem_res_hot[warp_id - 1] : 0) + rh_p - r_hot;
    const int rc_excl = ((warp_id > 0) ? smem_res_cold[warp_id - 1] : 0) + rc_p - r_cold;
    const int sp_excl = ((warp_id > 0) ? smem_spilled[warp_id - 1] : 0) + sp_p - sp_cnt;
    const int tot_rh = smem_res_hot[15];
    const int tot_rc = smem_res_cold[15];
    const int tot_res = tot_rh + tot_rc;
    const int tot_sp = smem_spilled[15];

    if (r_hot > 0) {
        for (int k = 0; k < r_hot; ++k) {
            const int s0 = start + k * 64;
            const int s1 = (s0 + 64 < end) ? (s0 + 64) : end;
            const int dst = rh_excl + k;
            if (dst < max_res_tiles) {
                out_res_tiles[dst] = make_int4(tid, s0, s1, 0);
            }
        }
    } else if (r_cold == 1) {
        const int dst = tot_rh + rc_excl;
        if (dst < max_res_tiles) {
            out_res_tiles[dst] = make_int4(tid, start, end, 0);
        }
    } else if (sp_cnt > 0) {
        for (int k = 0; k < sp_cnt; ++k) {
            const int s0 = start + k * 64;
            const int c = ((end - s0) < 64) ? (end - s0) : 64;
            const int dst = sp_excl + k;
            if (dst < max_spilled_items) {
                out_spilled_items[dst] = make_int4(tid, s0, c, 1);
            }
        }
    }

    for (int idx = tot_res + tid; idx < max_res_tiles; idx += 512) {
        out_res_tiles[idx] = make_int4(-1, 0, 0, 0);
    }

    if (tid == 0) {
        int stg = smem_stage_cnt;
        if (stg > max_stage) stg = max_stage;
        out_counts3[0] = (tot_res < max_res_tiles) ? tot_res : max_res_tiles;
        out_counts3[1] = (tot_sp < max_spilled_items) ? tot_sp : max_spilled_items;
        out_counts3[2] = stg;
    }
    q38_gdn_wy::pdl_trigger();
}

// Coalesced single-PCIe-read staging of multi-tile (`cnt > 64`) cold HostPinned experts into GDDR7 VRAM.
// Each expert record is `3 * 972,800 B = 182,400 uint4`s (`Grid (713, max_stage)`, `Block 256`).
extern "C" __global__ __launch_bounds__(256, 6) void q38_moe_stage_spilled_experts(
    const uint64_t* src_ptr_table,
    const uint4* gw_contig, const uint32_t* glo_contig, const uint32_t* ghi_contig,
    const uint4* uw_contig, const uint32_t* ulo_contig, const uint32_t* uhi_contig,
    const uint4* dw_contig, const uint32_t* dlo_contig, const uint32_t* dhi_contig,
    const int32_t* stage_list,
    const int32_t* counts3,
    uint4* stage_vram_base) {
    const int slot = blockIdx.y;
    q38_gdn_wy::pdl_wait();
    if (slot >= counts3[2]) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int ex = stage_list[slot];
    const int vec_idx = blockIdx.x * 256 + threadIdx.x;
    if (ex >= 0 && ex < q38_gdn_wy::kExp && vec_idx < 182400) {
        const int proj = vec_idx / 60800;
        const int off = vec_idx - proj * 60800; // 0..60799 (`0..51199` w, `51200..57599` lo, `57600..60799` hi)
        uint4 val;
        if (src_ptr_table != nullptr) {
            const uint4* rec = reinterpret_cast<const uint4*>(src_ptr_table[proj * 512 + ex]);
            val = rec[off];
        } else {
            const uint4* w_base = (proj == 0) ? gw_contig : ((proj == 1) ? uw_contig : dw_contig);
            const uint4* lo_base = reinterpret_cast<const uint4*>(
                (proj == 0) ? glo_contig : ((proj == 1) ? ulo_contig : dlo_contig));
            const uint4* hi_base = reinterpret_cast<const uint4*>(
                (proj == 0) ? ghi_contig : ((proj == 1) ? uhi_contig : dhi_contig));
            if (off < 51200) {
                val = w_base[static_cast<size_t>(ex) * 51200u + static_cast<size_t>(off)];
            } else if (off < 57600) {
                val = lo_base[static_cast<size_t>(ex) * 6400u + static_cast<size_t>(off - 51200)];
            } else {
                val = hi_base[static_cast<size_t>(ex) * 3200u + static_cast<size_t>(off - 57600)];
            }
        }
        stage_vram_base[static_cast<size_t>(slot) * 182400u + static_cast<size_t>(vec_idx)] = val;
    }
    q38_gdn_wy::pdl_trigger();
}

namespace q38_gdn_wy {

template <bool Down>
__device__ __forceinline__ void grouped_spilled64(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    const uint4* uw,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const unsigned* x,
    const int4* items,
    const int32_t* counts3,
    const int* pairs,
    const float* route,
    int col_block_off,
    int out_stride,
    void* y_out) {
    __shared__ __align__(16) uint2 smem_x_fp16[64][32]; // `16,384 B` exact (`3 CTAs/SM`, `64 KiB` L1!)

    q38_gdn_wy::pdl_wait();
    if (static_cast<int>(blockIdx.y) >= counts3[1]) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int4 item = items[blockIdx.y];
    const int ex = item.x;
    const int start = item.y;
    const int count = item.z;
    if (ex < 0 || ex >= kExp || count <= 0) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;        // 0..127 (`4` warps)
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int local_row0 = blockIdx.x * 32 + (tid >> 5) * 8;
    const int row0 = (col_block_off + static_cast<int>(blockIdx.x)) * 32 + (tid >> 5) * 8;
    const int weight_row = row0 + ar;
    constexpr int groups = Down ? leansonic::verified::kQ38MoeGroups32_1481 : leansonic::verified::kQ38DGroups32_1481; // `20` or `80`
    constexpr int outputs = Down ? leansonic::verified::kQ38Hidden1481 : leansonic::verified::kQ38MoeFf1481;

    auto gate = q38_prefill::routed(w, lo, hi, ex, outputs, weight_row, bases);
    q38_prefill::Expert up = gate;
    if constexpr (!Down) {
        up = q38_prefill::routed(uw, ulo, uhi, ex, kMoeFf, weight_row, bases >> 16);
    }
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* smem_x4 = reinterpret_cast<uint4*>(&smem_x_fp16[0][0]);

    const int n_valid = (count < 64) ? count : 64;
    const int n_tiles = (n_valid + 15) >> 4;
    const int padded_rows = n_tiles * 16;

    float ga[4][4] = {};
    float ua[4][4] = {};

    // Outer K-slice loop (`4` groups = `128` FP16s): reads HostPinned Z24 weights over PCIe ONCE!
    for (int base4 = 0; base4 < groups; base4 += 4) {
        for (int idx = tid; idx < padded_rows * 16; idx += 128) {
            const int r = idx >> 4;
            const int c16 = idx & 15;
            const bool valid = (r < n_valid);
            int in_r = 0;
            if (valid) {
                int id = pairs[start + r];
                int safe_id = (id < 0) ? 0 : id;
                int tok = safe_id >> 8;
                in_r = Down ? (tok * 10 + (safe_id & 255)) : tok;
            }
            const uint4* src = x4 + (valid
                ? (static_cast<size_t>(in_r) * (groups * 4u) + static_cast<size_t>(base4 * 4 + c16))
                : 0u);
            q38_prefill::copy16(&smem_x4[r * 16 + (c16 ^ (r & 7))], src, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        const int local_g = base4 + kp;
        const uint4 gc = reinterpret_cast<const uint4*>(gate.codes)[gate.row * groups + local_g];
        float gs = 0.0f, gb = 0.0f;
        load_z24_sb_pair(
            gate.lo, gate.hi, gate.row * groups + local_g,
            gate.bases & 255u, (gate.bases >> 8) & 255u, &gs, &gb);
        uint4 uc = {};
        float us = 0.0f, ub = 0.0f;
        if constexpr (!Down) {
            uc = reinterpret_cast<const uint4*>(up.codes)[up.row * groups + local_g];
            load_z24_sb_pair(
                up.lo, up.hi, up.row * groups + local_g,
                up.bases & 255u, (up.bases >> 8) & 255u, &us, &ub);
        }

        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();

        const unsigned gate_words[4] = {gc.x, gc.y, gc.z, gc.w};
        const unsigned up_words[4] = {uc.x, uc.y, uc.z, uc.w};

        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            float gsc = __shfl_sync(0xFFFFFFFFu, gs, l, 4);
            float gbi = __shfl_sync(0xFFFFFFFFu, gb, l, 4);
            float usc = __shfl_sync(0xFFFFFFFFu, us, l, 4);
            float ubi = __shfl_sync(0xFFFFFFFFu, ub, l, 4);
            unsigned bg[4], bu[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned gw = __shfl_sync(0xFFFFFFFFu, gate_words[j], l, 4) >> (kp * 8);
                bg[j] = q38_prefill::half_pair(
                    fmaf(static_cast<float>(gw & 15u), gsc, gbi),
                    fmaf(static_cast<float>((gw >> 4) & 15u), gsc, gbi));
                if constexpr (!Down) {
                    unsigned uw_bits = __shfl_sync(0xFFFFFFFFu, up_words[j], l, 4) >> (kp * 8);
                    bu[j] = q38_prefill::half_pair(
                        fmaf(static_cast<float>(uw_bits & 15u), usc, ubi),
                        fmaf(static_cast<float>((uw_bits >> 4) & 15u), usc, ubi));
                }
            }

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt < n_tiles) {
                    const int ra = nt * 16 + (lane & 15);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int c16_m = (l * 4 + h * 2 + (lane >> 4)) ^ (ra & 7);
                        unsigned addr = static_cast<unsigned>(
                            __cvta_generic_to_shared(&smem_x4[ra * 16 + c16_m]));
                        unsigned a[4];
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                            : "r"(addr) : "memory");
                        q38_prefill::mma(ga[nt], a, bg[h * 2], bg[h * 2 + 1]);
                        if constexpr (!Down) {
                            q38_prefill::mma(ua[nt], a, bu[h * 2], bu[h * 2 + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const int local_feat0 = local_row0 + kp * 2;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < n_tiles) {
            const int r0 = nt * 16 + ar;
            const int id0 = (r0 < n_valid) ? pairs[start + r0] : -1;
            const int id1 = (r0 + 8 < n_valid) ? pairs[start + r0 + 8] : -1;
            const int ids_pair[2] = {id0, id1};
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                int id = ids_pair[r_sub];
                if (id < 0) continue;
                size_t tok = static_cast<size_t>(id >> 8);
                size_t slot10 = tok * 10u + static_cast<size_t>(id & 255);
                uint32_t* y_f16x2 = reinterpret_cast<uint32_t*>(y_out);
                if constexpr (Down) {
                    float w_rt = route[tok * 11u + static_cast<size_t>(id & 255)];
                    y_f16x2[(slot10 * static_cast<size_t>(out_stride) + local_feat0) >> 1] = pack_f16x2(
                        ga[nt][r_sub * 2 + 0] * w_rt,
                        ga[nt][r_sub * 2 + 1] * w_rt);
                } else {
                    float o0 = ptx_silu(ga[nt][r_sub * 2 + 0]) * ua[nt][r_sub * 2 + 0];
                    float o1 = ptx_silu(ga[nt][r_sub * 2 + 1]) * ua[nt][r_sub * 2 + 1];
                    y_f16x2[(slot10 * kMoeFf + local_feat0) >> 1] = pack_f16x2(o0, o1);
                }
            }
        }
    }
    pdl_trigger();
}

} // namespace q38_gdn_wy

extern "C" __global__ __launch_bounds__(128, 5) void q38_moe_prefill_tc_z24_up_spilled(
    const uint4* gate,
    const unsigned* glo,
    const unsigned* ghi,
    const uint4* up,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const unsigned* x,
    const int4* items,
    const int32_t* counts3,
    const int* pairs,
    uint32_t* y_act10_fp16) {
    q38_gdn_wy::grouped_spilled64<false>(
        gate, glo, ghi, up, ulo, uhi, bases, x, items, counts3, pairs,
        nullptr, 0, q38_gdn_wy::kMoeFf, y_act10_fp16);
}

extern "C" __global__ __launch_bounds__(128, 5) void q38_moe_prefill_tc_z24_down_spilled(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    unsigned bases,
    const unsigned* x_act10_fp16,
    const int4* items,
    const int32_t* counts3,
    const int* pairs,
    const float* route_wts11,
    int32_t col_block_off,
    int32_t out_stride,
    uint32_t* y_down10_fp16) {
    q38_gdn_wy::grouped_spilled64<true>(
        w, lo, hi, nullptr, nullptr, nullptr, bases, x_act10_fp16, items, counts3, pairs,
        route_wts11, col_block_off, out_stride, y_down10_fp16);
}

// 25. Shared-Expert SwiGLU + Scalar Gate + FP16 Pack (`Grid (ceil(tokens * 320 / 256), 1)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_moe_sh_swiglu_pack(
    const float* sh_gu_out,                // [tokens, 1281]
    int32_t tokens,
    uint32_t* sh_act_fp16_out,             // [tokens, 320] (`f16x2` `[tokens, 640]`)
    float* sel_wts11) {                    // [tokens, 11]
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = tokens * 320;
    q38_gdn_wy::pdl_wait();
    if (idx < total) {
        const int t = idx / 320;
        const int pair = idx - t * 320;
        const int d0 = pair * 2;
        const float* row = sh_gu_out + static_cast<size_t>(t) * 1281u;
        const float a0 = q38_gdn_wy::ptx_silu(row[d0]) * row[640 + d0];
        const float a1 = q38_gdn_wy::ptx_silu(row[d0 + 1]) * row[640 + d0 + 1];
        sh_act_fp16_out[idx] = q38_gdn_wy::pack_f16x2(a0, a1);
        if (pair == 0) {
            sel_wts11[static_cast<size_t>(t) * 11u + 10u] = q38_gdn_wy::ptx_sigmoid(row[1280]);
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 26. Vectorized `uint2` (`f16x4`) 10-Routed + Weighted-Shared MoE Combine (`Grid (ceil(part_cols4/256), tokens)`, `Block 256`)
extern "C" __global__ __launch_bounds__(256) void q38_moe_combine10_sh_batch(
    const uint2* down_part10_f16x4,        // [tokens, 10, part_cols4] (`4` FP16s per `uint2`)
    const float* sel_wts11,                // [tokens, 11]
    float4* sh_and_out4,                   // in: unweighted `sh_down` `[tokens, 640]`, out: combined!
    int32_t col4_off,
    int32_t part_cols4) {
    const int c4_loc = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    q38_gdn_wy::pdl_wait();
    if (c4_loc < part_cols4) {
        const size_t stride4 = static_cast<size_t>(part_cols4);
        const size_t base10 = static_cast<size_t>(t) * 10u * stride4 + static_cast<size_t>(c4_loc);
        const size_t out_idx = static_cast<size_t>(t) * 640u + static_cast<size_t>(col4_off + c4_loc);
        const float w_sh = sel_wts11[static_cast<size_t>(t) * 11u + 10u];
        float4 sh = sh_and_out4[out_idx];
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            uint2 pk = down_part10_f16x4[base10 + static_cast<size_t>(k) * stride4];
            float2 v01 = q38_gdn_wy::unpack_f16x2(pk.x);
            float2 v23 = q38_gdn_wy::unpack_f16x2(pk.y);
            s.x += v01.x;
            s.y += v01.y;
            s.z += v23.x;
            s.w += v23.y;
        }
        s.x = fmaf(sh.x, w_sh, s.x);
        s.y = fmaf(sh.y, w_sh, s.y);
        s.z = fmaf(sh.z, w_sh, s.z);
        s.w = fmaf(sh.w, w_sh, s.w);
        sh_and_out4[out_idx] = s;
    }
    q38_gdn_wy::pdl_trigger();
}

// 29 & 30. Register-Fused `float4` Hyper-Connection Write + RMSNorm + FP16 Pack (`Grid (4, tokens)`, `Block 320`)
// Holds all `2,560` stream elements in `2` `float4` registers/thread (`40` warps/SM = `83.3%` occupancy),
// eliminating `61.44 GiB` of redundant `d_b_hc` GDDR7 re-reads across `48` layers at `16K` prefill!
namespace q38_gdn_wy {

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ int clamp_i8_sym(int q) {
    return (q < -127) ? -127 : ((q > 127) ? 127 : q);
}

template <bool Write>
__device__ __forceinline__ void gr_rs_pack(
    float4* hc4,
    const float4* branch4,
    const float* inj4,
    float* rs,
    const float4* __restrict__ gamma4,
    uint2* packed_hc,
    uint32_t* hc_i8_u32,
    float* hc_sc,
    int32_t hc_sc_stride) {
    __shared__ float smem_wsq[10];
    __shared__ float smem_inv;
    const int tid = threadIdx.x; // 0..319
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t t = static_cast<size_t>(blockIdx.y);
    const int s_begin = (gridDim.x == 1) ? 0 : static_cast<int>(blockIdx.x);
    const int s_end = (gridDim.x == 1) ? 4 : (s_begin + 1);

    pdl_wait();
    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (Write) {
        b0 = branch4[t * 640u + tid];
        b1 = branch4[t * 640u + tid + 320];
    }

    for (int stream = s_begin; stream < s_end; ++stream) {
        const size_t base = (t * 4u + static_cast<size_t>(stream)) * 640u;
        float4 x0 = hc4[base + tid];
        float4 x1 = hc4[base + tid + 320];
        if constexpr (Write) {
            const float factor = 2.0f * ptx_sigmoid(inj4[t * 4u + static_cast<size_t>(stream)] * 0.25f);
            x0 = make_float4(
                x0.x + b0.x * factor, x0.y + b0.y * factor, x0.z + b0.z * factor, x0.w + b0.w * factor);
            x1 = make_float4(
                x1.x + b1.x * factor, x1.y + b1.y * factor, x1.z + b1.z * factor, x1.w + b1.w * factor);
            hc4[base + tid] = x0;
            hc4[base + tid + 320] = x1;
        }

        float sq = ((x0.x * x0.x + x0.y * x0.y) + (x0.z * x0.z + x0.w * x0.w))
                 + ((x1.x * x1.x + x1.y * x1.y) + (x1.z * x1.z + x1.w * x1.w));
        sq = warp_sum(sq);
        if (lane == 0) {
            smem_wsq[warp_id] = sq;
        }
        __syncthreads();

        if (warp_id == 0) {
            float tot = warp_sum((lane < 10) ? smem_wsq[lane] : 0.0f);
            if (lane == 0) {
                float inv = ptx_rsqrt(tot * (1.0f / 2560.0f) + 1e-6f);
                smem_inv = inv;
                rs[t * 4u + static_cast<size_t>(stream)] = inv;
            }
        }
        if (packed_hc != nullptr) {
            __syncthreads();
            const float inv = smem_inv;
            const size_t g_base = static_cast<size_t>(stream) * 640u;
            const float4 g0 = gamma4[g_base + tid];
            const float4 g1 = gamma4[g_base + tid + 320];
            const float4 y0 = make_float4(
                x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
            const float4 y1 = make_float4(
                x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);
            packed_hc[base + tid] = make_uint2(
                q38_prefill::half_pair(y0.x, y0.y),
                q38_prefill::half_pair(y0.z, y0.w));
            packed_hc[base + tid + 320] = make_uint2(
                q38_prefill::half_pair(y1.x, y1.y),
                q38_prefill::half_pair(y1.z, y1.w));
            if (hc_i8_u32 != nullptr) {
                auto quant_half = [&](float4 v, size_t elem4_off, int g64_loc) {
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv_s = (amax > 0.0f) ? (127.0f * ptx_rcp_f32(amax)) : 0.0f;
                    const int q0 = clamp_i8_sym(__float2int_rn(v.x * inv_s));
                    const int q1 = clamp_i8_sym(__float2int_rn(v.y * inv_s));
                    const int q2 = clamp_i8_sym(__float2int_rn(v.z * inv_s));
                    const int q3 = clamp_i8_sym(__float2int_rn(v.w * inv_s));
                    hc_i8_u32[elem4_off] =
                        (static_cast<uint32_t>(q0) & 0xFFu)
                        | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                        | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                        | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                    if ((lane & 15) == 0) {
                        const size_t g64 = static_cast<size_t>(stream * 40 + g64_loc);
                        hc_sc[g64 * static_cast<size_t>(hc_sc_stride) + t] = sx;
                    }
                };
                quant_half(y0, base + tid, tid >> 4);
                quant_half(y1, base + tid + 320, 20 + (tid >> 4));
            }
        }
        if (stream + 1 < s_end) {
            __syncthreads();
        }
    }
    pdl_trigger();
}

} // namespace q38_gdn_wy

extern "C" __global__ __launch_bounds__(320, 4) void q38_gr_norm_pack_batch(
    float4* hc4,
    float* rs,
    const float4* __restrict__ gamma4,
    uint2* packed_hc,
    uint32_t* hc_i8_u32,
    float* hc_sc,
    int32_t hc_sc_stride) {
    q38_gdn_wy::gr_rs_pack<false>(
        hc4, nullptr, nullptr, rs, gamma4, packed_hc, hc_i8_u32, hc_sc, hc_sc_stride);
}

extern "C" __global__ __launch_bounds__(320, 4) void q38_gr_write_norm_pack_batch(
    float4* hc4,
    const float4* branch4,
    const float* inj4,
    float* rs,
    const float4* __restrict__ gamma4,
    uint2* packed_hc,
    uint32_t* hc_i8_u32,
    float* hc_sc,
    int32_t hc_sc_stride) {
    q38_gdn_wy::gr_rs_pack<true>(
        hc4, branch4, inj4, rs, gamma4, packed_hc, hc_i8_u32, hc_sc, hc_sc_stride);
}

// ============================================================================
// 31..36. SM120 Full-Rate (`581.8 TOP/s`) Block-32 `INT8` Tensor Core Prefill
// (`m16n8k32.s32.s8.s8.s32`, `2.0x` FP16 Tensor Core throughput + `1 B/weight`
// lossless Q4/Q8 SMEM staging + Cooperative-SMEM `128`-Token Z24 MoE!)
// ============================================================================
namespace q38_gdn_wy {

__device__ __forceinline__ void cp_async4_ca(void* smem_dst, const void* gmem_src, bool pred) {
    unsigned dst_u32 = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    int src_sz = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;"
        :: "r"(dst_u32), "l"(gmem_src), "r"(src_sz) : "memory");
}

__device__ __forceinline__ void cp_async8_ca(void* smem_dst, const void* gmem_src, bool pred) {
    unsigned dst_u32 = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    int src_sz = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;"
        :: "r"(dst_u32), "l"(gmem_src), "r"(src_sz) : "memory");
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int (&d)[4],
    const unsigned (&a)[4],
    unsigned b0,
    unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

__device__ __forceinline__ void mma_s8_m16n8k32_acc(
    int (&d)[4],
    const unsigned (&a)[4],
    unsigned b0,
    unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1));
}

// 16.16 fixed-point Q4 -> symmetric `int8` nibble packer (`0` `I2F`, `0` float ops per nibble!)
__device__ __forceinline__ uint32_t pack_q4_nibbles_fx16(
    uint32_t word_half,
    int sc_fx,
    int bi_fx) {
    uint32_t out = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int nib = static_cast<int>((word_half >> (b * 4)) & 0xFu);
        int qi = clamp_i8_sym((nib * sc_fx + bi_fx) >> 16);
        out |= (static_cast<uint32_t>(qi) & 0xFFu) << (b * 8);
    }
    return out;
}

__device__ __forceinline__ uint4 ld_cs_u128(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

struct Z24PrefetchRegs128 {
    uint4 pk4;
    uint32_t sb24;
};

template <bool StreamCs = true>
__device__ __forceinline__ Z24PrefetchRegs128 prefetch_z24_group128(
    const Z24ExpertProj& p,
    int groups32,
    int base32,
    int tid) {
    const int r_loc = tid >> 2;          // 0..127 (`Block 512` -> `128` rows!)
    const int sub4 = tid & 3;            // 0..3 (`1` `group32` = `16`B `uint4` per thread -> `64`B coalesced!)
    const size_t g_base4 = (p.row_offset + static_cast<size_t>(r_loc)) * static_cast<size_t>(groups32)
                         + static_cast<size_t>(base32);
    Z24PrefetchRegs128 r;
    if constexpr (StreamCs) {
        r.pk4 = ld_cs_u128(p.w + g_base4 + static_cast<size_t>(sub4));
        const uint32_t lo_pair = ld_cs_u32(p.sb_lo + (g_base4 >> 1) + static_cast<size_t>(sub4 >> 1));
        const uint32_t lo16 = (lo_pair >> ((sub4 & 1) * 16)) & 0xFFFFu;
        const uint32_t hi_quad = ld_cs_u32(p.sb_hi + (g_base4 >> 2));
        const uint32_t hi8 = (hi_quad >> (sub4 * 8)) & 0xFFu;
        r.sb24 = lo16 | (hi8 << 16);
    } else {
        r.pk4 = p.w[g_base4 + static_cast<size_t>(sub4)];
        const uint32_t lo_pair = p.sb_lo[(g_base4 >> 1) + static_cast<size_t>(sub4 >> 1)];
        const uint32_t lo16 = (lo_pair >> ((sub4 & 1) * 16)) & 0xFFFFu;
        const uint32_t hi_quad = p.sb_hi[g_base4 >> 2];
        const uint32_t hi8 = (hi_quad >> (sub4 * 8)) & 0xFFu;
        r.sb24 = lo16 | (hi8 << 16);
    }
    return r;
}

__device__ __forceinline__ void store_z24_group128_both_fx16_smem(
    const Z24PrefetchRegs128& r,
    uint32_t sc_b,
    uint32_t bi_b,
    int tid,
    unsigned short (*smem_b)[128][32],
    float (*smem_bsc)[128]) {
    const int r_loc = tid >> 2;
    const int sub4 = tid & 3;
    const int dst_slot = sub4 >> 1;
    const int half_ofs = (sub4 & 1) * 16;

    const uint32_t lo16 = r.sb24 & 0xFFFFu;
    const uint32_t hi8 = r.sb24 >> 16;
    const uint32_t sc_sm = lo16 & 0xFFu;
    const uint32_t sc_c = hi8 & 0xFu;
    const uint32_t sc_exp = (sc_c == 0u) ? 0u : (sc_b + sc_c);
    const float sc = __uint_as_float(((sc_sm & 0x80u) << 24) | (sc_exp << 23) | ((sc_sm & 0x7Fu) << 16));

    const uint32_t bi_sm = lo16 >> 8;
    const uint32_t bi_c = hi8 >> 4;
    const uint32_t bi_exp = (bi_c == 0u) ? 0u : (bi_b + bi_c);
    const float bi = __uint_as_float(((bi_sm & 0x80u) << 24) | (bi_exp << 23) | ((bi_sm & 0x7Fu) << 16));

    float amax = fmaxf(fabsf(bi), fabsf(fmaf(15.0f, sc, bi)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float sw = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv65k = (amax > 0.0f) ? ((127.0f * 65536.0f) * ptx_rcp_f32(amax)) : 0.0f;
    const int sc_fx = __float2int_rn(sc * inv65k);
    const int bi_fx = __float2int_rn(bi * inv65k) + 32768;

    const uint4 q_lo = make_uint4(
        pack_q4_nibbles_fx16(r.pk4.x, sc_fx, bi_fx),
        pack_q4_nibbles_fx16(r.pk4.x >> 16, sc_fx, bi_fx),
        pack_q4_nibbles_fx16(r.pk4.y, sc_fx, bi_fx),
        pack_q4_nibbles_fx16(r.pk4.y >> 16, sc_fx, bi_fx));
    const uint4 q_hi = make_uint4(
        pack_q4_nibbles_fx16(r.pk4.z, sc_fx, bi_fx),
        pack_q4_nibbles_fx16(r.pk4.z >> 16, sc_fx, bi_fx),
        pack_q4_nibbles_fx16(r.pk4.w, sc_fx, bi_fx),
        pack_q4_nibbles_fx16(r.pk4.w >> 16, sc_fx, bi_fx));
    *reinterpret_cast<uint4*>(&smem_b[dst_slot][r_loc][swz32_u16(r_loc, half_ofs)]) = q_lo;
    *reinterpret_cast<uint4*>(&smem_b[dst_slot][r_loc][swz32_u16(r_loc, half_ofs + 8)]) = q_hi;
    if ((sub4 & 1) == 0) {
        smem_bsc[dst_slot][r_loc] = sw;
    }
}

struct MoeUpTile96Smem {
    __align__(16) unsigned short a[2][112][32];  // `14,336 B`
    __align__(16) float sx[2][112];              // `896 B`
    __align__(16) unsigned short bg[2][128][32]; // `16,384 B`
    __align__(16) unsigned short bu[2][128][32]; // `16,384 B`
    __align__(16) float gsc[2][128];             // `1,024 B`
    __align__(16) float usc[2][128];             // `1,024 B`
    int ids[112];                                // `448 B`
    int tok[112];                                // `448 B`
}; // `50,944 B <= 64 KiB` carveout (`1` CTA/SM, `64 KiB` L1!)

struct PackedI8Tile128 {
    __align__(16) unsigned short a[128][32]; // `8,192 B` (`128 x 64` int8)
    __align__(16) unsigned short b[128][32]; // `8,192 B` (`128 x 64` int8)
    __align__(16) float a_sc[128];           // `512 B`   (`1` scale per 64)
    __align__(16) float b_sc[128];           // `512 B`   (`1` scale per 64)
}; // `17,408 B` (`3` stages = `52,224 B <= 64 KiB` carveout -> `64 KiB` L1!)

struct PackedI8Tile64x128 {
    __align__(16) unsigned short a[64][32];  // `4,096 B`
    __align__(16) unsigned short b[128][32]; // `8,192 B`
    __align__(16) float a_sc[64];            // `256 B`
    __align__(16) float b_sc[128];           // `512 B`
}; // `13,056 B` (`2` stages = `26,112 B` -> `2` CTAs/SM, `64 KiB` L1!)

__device__ __forceinline__ void stage_i8_128(
    PackedI8Tile128& tile,
    const uint8_t* x_i8,
    const float* x_sc,
    const uint8_t* w_i8,
    const float* w_sc,
    int k,
    int depth,
    int rows,
    int tokens,
    int x_sc_stride,
    int w_sc_stride,
    int tile_x = -1,
    int tile_y = -1) {
    const int bx = (tile_x >= 0) ? tile_x : static_cast<int>(blockIdx.x);
    const int by = (tile_y >= 0) ? tile_y : static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x; // 0..511
    const int groups64 = depth >> 6;
    const int g64 = k >> 6;
    {
        const int r = tid >> 2;
        const int c4 = tid & 3;
        const int ofs_u16 = c4 * 8;
        const int k_byte = k + c4 * 16;
        const int swz = swz32_u16(r, ofs_u16);
        const int t = by * 128 + r;
        const int n = bx * 128 + r;
        const bool ax = (t < tokens) && (k_byte < depth);
        const bool bw = (n < rows) && (k_byte < depth);
        q38_prefill::copy16(
            &tile.a[r][swz],
            x_i8 + (ax ? (static_cast<size_t>(t) * depth + k_byte) : 0u),
            ax);
        q38_prefill::copy16(
            &tile.b[r][swz],
            w_i8 + (bw ? (static_cast<size_t>(n) * depth + k_byte) : 0u),
            bw);
    }
    if (tid < 32) {
        const int off = tid * 4;
        const int t = by * 128 + off;
        const size_t base = static_cast<size_t>(g64) * static_cast<size_t>(x_sc_stride);
        if (t + 3 < tokens && g64 < groups64) {
            q38_prefill::copy16(&tile.a_sc[off], x_sc + base + static_cast<size_t>(t), true);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                tile.a_sc[off + u] = (t + u < tokens && g64 < groups64)
                    ? x_sc[base + static_cast<size_t>(t + u)]
                    : 0.0f;
            }
        }
    } else if (tid >= 32 && tid < 64) {
        const int off = (tid - 32) * 4;
        const int n = bx * 128 + off;
        const size_t base = static_cast<size_t>(g64) * static_cast<size_t>(w_sc_stride);
        if (n + 3 < rows && g64 < groups64) {
            q38_prefill::copy16(&tile.b_sc[off], w_sc + base + static_cast<size_t>(n), true);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                tile.b_sc[off + u] = (n + u < rows && g64 < groups64)
                    ? w_sc[base + static_cast<size_t>(n + u)]
                    : 0.0f;
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void stage_i8_64x128(
    PackedI8Tile64x128& tile,
    const uint8_t* x_i8,
    const float* x_sc,
    const uint8_t* w_i8,
    const float* w_sc,
    int k,
    int depth,
    int rows,
    int tokens,
    int x_sc_stride,
    int w_sc_stride) {
    const int tid = threadIdx.x; // 0..255
    const int groups64 = depth >> 6;
    const int g64 = k >> 6;
    {
        const int r = tid >> 2; // 0..63
        const int c4 = tid & 3;
        const int ofs_u16 = c4 * 8;
        const int k_byte = k + c4 * 16;
        const int t = blockIdx.y * 64 + r;
        const bool ax = (t < tokens) && (k_byte < depth);
        q38_prefill::copy16(
            &tile.a[r][swz32_u16(r, ofs_u16)],
            x_i8 + (ax ? (static_cast<size_t>(t) * depth + k_byte) : 0u),
            ax);
    }
    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 2;
        const int c4 = i & 3;
        const int ofs_u16 = c4 * 8;
        const int k_byte = k + c4 * 16;
        const int n = blockIdx.x * 128 + r;
        const bool bw = (n < rows) && (k_byte < depth);
        q38_prefill::copy16(
            &tile.b[r][swz32_u16(r, ofs_u16)],
            w_i8 + (bw ? (static_cast<size_t>(n) * depth + k_byte) : 0u),
            bw);
    }
    if (tid < 16) {
        const int off = tid * 4;
        const int t = blockIdx.y * 64 + off;
        const size_t base = static_cast<size_t>(g64) * static_cast<size_t>(x_sc_stride);
        if (t + 3 < tokens && g64 < groups64) {
            q38_prefill::copy16(&tile.a_sc[off], x_sc + base + static_cast<size_t>(t), true);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                tile.a_sc[off + u] = (t + u < tokens && g64 < groups64)
                    ? x_sc[base + static_cast<size_t>(t + u)]
                    : 0.0f;
            }
        }
    } else if (tid >= 32 && tid < 64) {
        const int off = (tid - 32) * 4;
        const int n = blockIdx.x * 128 + off;
        const size_t base = static_cast<size_t>(g64) * static_cast<size_t>(w_sc_stride);
        if (n + 3 < rows && g64 < groups64) {
            q38_prefill::copy16(&tile.b_sc[off], w_sc + base + static_cast<size_t>(n), true);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                tile.b_sc[off + u] = (n + u < rows && g64 < groups64)
                    ? w_sc[base + static_cast<size_t>(n + u)]
                    : 0.0f;
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

} // namespace q38_gdn_wy

// Group-64 Symmetric `INT8` Activation Quantizer (`Block 256` = `16` Group-64s/CTA)
extern "C" __global__ __launch_bounds__(256) void q38_prefill_quant_i8(
    const float4* x_f32,
    const uint2* x_f16,
    int32_t groups64,
    int32_t k_groups64,
    int32_t sc_stride,
    uint32_t* out_i8_u32,
    float* out_sc) {
    const int grp = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int sub = threadIdx.x & 15;
    q38_gdn_wy::pdl_wait();
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (grp < groups64) {
        const size_t idx = static_cast<size_t>(grp) * 16u + static_cast<size_t>(sub);
        if (x_f32 != nullptr) {
            v = x_f32[idx];
        } else {
            uint2 u = x_f16[idx];
            float2 lo = q38_gdn_wy::unpack_f16x2(u.x);
            float2 hi = q38_gdn_wy::unpack_f16x2(u.y);
            v = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f * q38_gdn_wy::ptx_rcp_f32(amax)) : 0.0f;
    const int q0 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.x * inv));
    const int q1 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.y * inv));
    const int q2 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.z * inv));
    const int q3 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.w * inv));

    if (grp < groups64) {
        const size_t idx = static_cast<size_t>(grp) * 16u + static_cast<size_t>(sub);
        out_i8_u32[idx] = (static_cast<uint32_t>(q0) & 0xFFu)
                        | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                        | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                        | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        if (sub == 0) {
            const int t = grp / k_groups64;
            const int g64 = grp - t * k_groups64;
            out_sc[static_cast<size_t>(g64) * static_cast<size_t>(sc_stride) + static_cast<size_t>(t)] = sx;
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// Group-64 Symmetric `INT8` Q4/Q8 Weight Unpacker (`Block 256` = `16` Group-64s/CTA)
extern "C" __global__ __launch_bounds__(256) void q38_prefill_unpack_w_i8(
    const uint32_t* __restrict__ w_src,
    const uint32_t* __restrict__ sc_bf16,
    const uint32_t* __restrict__ bi_bf16,
    int32_t groups64,
    int32_t k_groups64,
    int32_t w_sc_stride,
    uint32_t* w_i8_u32,
    float* w_sc) {
    const int grp64 = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int sub16 = threadIdx.x & 15;
    const int g_sub = sub16 >> 3;  // 0..1
    const int sub8 = sub16 & 7;    // 0..7 (`4` weights per thread)
    q38_gdn_wy::pdl_wait();

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (grp64 < groups64) {
        const size_t grp32 = static_cast<size_t>(grp64) * 2u + static_cast<size_t>(g_sub);
        if (bi_bf16 != nullptr) {
            const uint32_t word = q38_gdn_wy::ld_cs_u32(w_src + grp32 * 4u + static_cast<size_t>(sub8 >> 1));
            const uint32_t nib4 = (word >> ((sub8 & 1) * 16)) & 0xFFFFu;
            const uint32_t sc_pair = q38_gdn_wy::ld_cs_u32(sc_bf16 + (grp32 >> 1));
            const uint32_t bi_pair = q38_gdn_wy::ld_cs_u32(bi_bf16 + (grp32 >> 1));
            const float sc = q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>((sc_pair >> ((grp32 & 1u) * 16u)) & 0xFFFFu));
            const float bi = q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>((bi_pair >> ((grp32 & 1u) * 16u)) & 0xFFFFu));
            v.x = fmaf(static_cast<float>(nib4 & 0xFu), sc, bi);
            v.y = fmaf(static_cast<float>((nib4 >> 4) & 0xFu), sc, bi);
            v.z = fmaf(static_cast<float>((nib4 >> 8) & 0xFu), sc, bi);
            v.w = fmaf(static_cast<float>((nib4 >> 12) & 0xFu), sc, bi);
        } else {
            const uint32_t word = q38_gdn_wy::ld_cs_u32(w_src + grp32 * 8u + static_cast<size_t>(sub8));
            const uint16_t sc16 = static_cast<uint16_t>(
                (q38_gdn_wy::ld_cs_u32(sc_bf16 + (grp32 >> 1)) >> ((grp32 & 1u) * 16u)) & 0xFFFFu);
            v = q38_scaled_q8_word(word, sc16);
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float sw = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f * q38_gdn_wy::ptx_rcp_f32(amax)) : 0.0f;
    const int q0 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.x * inv));
    const int q1 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.y * inv));
    const int q2 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.z * inv));
    const int q3 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.w * inv));

    if (grp64 < groups64) {
        const size_t idx = static_cast<size_t>(grp64) * 16u + static_cast<size_t>(sub16);
        w_i8_u32[idx] = (static_cast<uint32_t>(q0) & 0xFFu)
                      | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                      | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                      | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        if (sub16 == 0) {
            const int n = grp64 / k_groups64;
            const int g64 = grp64 - n * k_groups64;
            w_sc[static_cast<size_t>(g64) * static_cast<size_t>(w_sc_stride) + static_cast<size_t>(n)] = sw;
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 2-MMA S32-Accumulated Group-64 Symmetric `INT8` Dense GEMM (`128x128`, `Block 512`, `3` stages = `52,224 B` SMEM)
extern "C" __global__ __launch_bounds__(512, 1) void q38_prefill_i8_gemm_128(
    const uint8_t* x_i8,
    const float* x_sc,
    const uint8_t* w_i8,
    const float* w_sc,
    float* y,
    float* y_inj,
    int tokens,
    int rows,
    int depth,
    int stride,
    int silu_quarter,
    int x_sc_stride,
    int w_sc_stride) {
    extern __shared__ q38_gdn_wy::PackedI8Tile128 smem_i8_tiles[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 2; // 0..3 (`32` rows each)
    const int warp_n = warp & 3;  // 0..3 (`32` cols each)
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int n_stages = (depth + 63) >> 6;

    float acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_i8_128(
        smem_i8_tiles[0], x_i8, x_sc, w_i8, w_sc, 0, depth, rows, tokens, x_sc_stride, w_sc_stride);
    if (n_stages > 1) {
        q38_gdn_wy::stage_i8_128(
            smem_i8_tiles[1], x_i8, x_sc, w_i8, w_sc, 64, depth, rows, tokens, x_sc_stride, w_sc_stride);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
        asm volatile("cp.async.wait_all;" ::: "memory");
    }
    __syncthreads();

    for (int s = 0; s < n_stages; ++s) {
        const int slot = s % 3;
        if (s + 2 < n_stages) {
            q38_gdn_wy::stage_i8_128(
                smem_i8_tiles[(s + 2) % 3], x_i8, x_sc, w_i8, w_sc,
                (s + 2) * 64, depth, rows, tokens, x_sc_stride, w_sc_stride);
        }

        int d[2][4][4];
        {
            unsigned a0[2][4], b0[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_i8_tiles[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a0[i][0]), "=r"(a0[i][1]), "=r"(a0[i][2]), "=r"(a0[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_i8_tiles[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0[j][0]), "=r"(b0[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_s8_m16n8k32(d[i][j], a0[i], b0[j][0], b0[j][1]);
                }
            }
        }
        if (s * 64 + 32 < depth) {
            unsigned a1[2][4], b1[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, 16 + (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_i8_tiles[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a1[i][0]), "=r"(a1[i][1]), "=r"(a1[i][2]), "=r"(a1[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, 16 + ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_i8_tiles[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b1[j][0]), "=r"(b1[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_s8_m16n8k32_acc(d[i][j], a1[i], b1[j][0], b1[j][1]);
                }
            }
        }

        float asc0[2], asc1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r_m = warp_m * 32 + i * 16 + ar;
            asc0[i] = smem_i8_tiles[slot].a_sc[r_m];
            asc1[i] = smem_i8_tiles[slot].a_sc[r_m + 8];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_m = warp_n * 32 + j * 8 + kp * 2;
            const float2 bsc = *reinterpret_cast<const float2*>(&smem_i8_tiles[slot].b_sc[c_m]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float ab0x = asc0[i] * bsc.x;
                const float ab0y = asc0[i] * bsc.y;
                const float ab1x = asc1[i] * bsc.x;
                const float ab1y = asc1[i] * bsc.y;
                acc[i][j][0] = fmaf(static_cast<float>(d[i][j][0]), ab0x, acc[i][j][0]);
                acc[i][j][1] = fmaf(static_cast<float>(d[i][j][1]), ab0y, acc[i][j][1]);
                acc[i][j][2] = fmaf(static_cast<float>(d[i][j][2]), ab1x, acc[i][j][2]);
                acc[i][j][3] = fmaf(static_cast<float>(d[i][j][3]), ab1y, acc[i][j][3]);
            }
        }
        if (s + 2 < n_stages) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else if (s + 1 < n_stages) {
            asm volatile("cp.async.wait_all;" ::: "memory");
        }
        __syncthreads();
    }

    const bool can_vec2 = (y_inj == nullptr) && ((stride & 1) == 0);
    if (can_vec2 && !silu_quarter && ((stride & 3) == 0) && (blockIdx.x * 128 + 128 <= rows)) {
        float* smem_ep = reinterpret_cast<float*>(&smem_i8_tiles[0]); // [64][132] (`33,792 B <= 52,224 B`)
        const int col_base = blockIdx.x * 128 + lane * 4;
        #pragma unroll
        for (int half_m = 0; half_m < 2; ++half_m) {
            if ((warp_m >> 1) == half_m) {
                const int r_loc_base = (warp_m & 1) * 32;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c_ep = warp_n * 32 + j * 8 + kp * 2;
                        #pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r_ep = r_loc_base + i * 16 + ar + r_sub * 8;
                            *reinterpret_cast<float2*>(&smem_ep[r_ep * 132 + c_ep]) =
                                make_float2(acc[i][j][r_sub * 2 + 0], acc[i][j][r_sub * 2 + 1]);
                        }
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r_ep = it * 16 + warp;
                const int t = blockIdx.y * 128 + half_m * 64 + r_ep;
                if (t < tokens) {
                    *reinterpret_cast<float4*>(y + static_cast<size_t>(t) * stride + col_base) =
                        *reinterpret_cast<const float4*>(&smem_ep[r_ep * 132 + lane * 4]);
                }
            }
            if (half_m == 0) {
                __syncthreads();
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n0 = blockIdx.x * 128 + warp_n * 32 + j * 8 + kp * 2;
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    const int t = blockIdx.y * 128 + warp_m * 32 + i * 16 + ar + r_sub * 8;
                    if (t < tokens) {
                        float v0 = acc[i][j][r_sub * 2 + 0];
                        float v1 = acc[i][j][r_sub * 2 + 1];
                        if (can_vec2 && n0 + 1 < rows) {
                            if (silu_quarter) {
                                v0 = q38_gdn_wy::ptx_silu(v0 * 0.25f);
                                v1 = q38_gdn_wy::ptx_silu(v1 * 0.25f);
                            }
                            *reinterpret_cast<float2*>(y + static_cast<size_t>(t) * stride + n0) =
                                make_float2(v0, v1);
                        } else {
                            #pragma unroll
                            for (int c_sub = 0; c_sub < 2; ++c_sub) {
                                const int n = n0 + c_sub;
                                if (n < rows) {
                                    const float val = (c_sub == 0) ? v0 : v1;
                                    if (y_inj != nullptr && n >= 320) {
                                        y_inj[static_cast<size_t>(t) * 4u + (n - 320)] = val;
                                    } else {
                                        y[static_cast<size_t>(t) * stride + n] =
                                            silu_quarter ? q38_gdn_wy::ptx_silu(val * 0.25f) : val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// 2-MMA S32-Accumulated Group-64 Symmetric `INT8` Dense GEMM (`64x128`, `Block 256`, `2` CTAs/SM)
extern "C" __global__ __launch_bounds__(256, 2) void q38_prefill_i8_gemm_64x128(
    const uint8_t* x_i8,
    const float* x_sc,
    const uint8_t* w_i8,
    const float* w_sc,
    float* y,
    float* y_inj,
    int tokens,
    int rows,
    int depth,
    int stride,
    int silu_quarter,
    int x_sc_stride,
    int w_sc_stride) {
    __shared__ q38_gdn_wy::PackedI8Tile64x128 tile[2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 2; // 0..1 (`32` rows each)
    const int warp_n = warp & 3;  // 0..3 (`32` cols each)
    const int ar = lane >> 2;
    const int kp = lane & 3;

    float acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_i8_64x128(
        tile[0], x_i8, x_sc, w_i8, w_sc, 0, depth, rows, tokens, x_sc_stride, w_sc_stride);

    for (int k = 0; k < depth; k += 64) {
        const int slot = (k >> 6) & 1;
        q38_gdn_wy::stage_i8_64x128(
            tile[slot ^ 1], x_i8, x_sc, w_i8, w_sc, k + 64, depth, rows, tokens, x_sc_stride, w_sc_stride);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        int d[2][4][4];
        {
            unsigned a0[2][4], b0[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a0[i][0]), "=r"(a0[i][1]), "=r"(a0[i][2]), "=r"(a0[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0[j][0]), "=r"(b0[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_s8_m16n8k32(d[i][j], a0[i], b0[j][0], b0[j][1]);
                }
            }
        }
        if (k + 32 < depth) {
            unsigned a1[2][4], b1[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, 16 + (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a1[i][0]), "=r"(a1[i][1]), "=r"(a1[i][2]), "=r"(a1[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, 16 + ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b1[j][0]), "=r"(b1[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_s8_m16n8k32_acc(d[i][j], a1[i], b1[j][0], b1[j][1]);
                }
            }
        }

        float asc0[2], asc1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r_m = warp_m * 32 + i * 16 + ar;
            asc0[i] = tile[slot].a_sc[r_m];
            asc1[i] = tile[slot].a_sc[r_m + 8];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_m = warp_n * 32 + j * 8 + kp * 2;
            const float2 bsc = *reinterpret_cast<const float2*>(&tile[slot].b_sc[c_m]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float ab0x = asc0[i] * bsc.x;
                const float ab0y = asc0[i] * bsc.y;
                const float ab1x = asc1[i] * bsc.x;
                const float ab1y = asc1[i] * bsc.y;
                acc[i][j][0] = fmaf(static_cast<float>(d[i][j][0]), ab0x, acc[i][j][0]);
                acc[i][j][1] = fmaf(static_cast<float>(d[i][j][1]), ab0y, acc[i][j][1]);
                acc[i][j][2] = fmaf(static_cast<float>(d[i][j][2]), ab1x, acc[i][j][2]);
                acc[i][j][3] = fmaf(static_cast<float>(d[i][j][3]), ab1y, acc[i][j][3]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    const bool can_vec2 = (y_inj == nullptr) && ((stride & 1) == 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n0 = blockIdx.x * 128 + warp_n * 32 + j * 8 + kp * 2;
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                const int t = blockIdx.y * 64 + warp_m * 32 + i * 16 + ar + r_sub * 8;
                if (t < tokens) {
                    float v0 = acc[i][j][r_sub * 2 + 0];
                    float v1 = acc[i][j][r_sub * 2 + 1];
                    if (can_vec2 && n0 + 1 < rows) {
                        if (silu_quarter) {
                            v0 = q38_gdn_wy::ptx_silu(v0 * 0.25f);
                            v1 = q38_gdn_wy::ptx_silu(v1 * 0.25f);
                        }
                        *reinterpret_cast<float2*>(y + static_cast<size_t>(t) * stride + n0) =
                            make_float2(v0, v1);
                    } else {
                        #pragma unroll
                        for (int c_sub = 0; c_sub < 2; ++c_sub) {
                            const int n = n0 + c_sub;
                            if (n < rows) {
                                const float val = (c_sub == 0) ? v0 : v1;
                                if (y_inj != nullptr && n >= 320) {
                                    y_inj[static_cast<size_t>(t) * 4u + (n - 320)] = val;
                                } else {
                                    y[static_cast<size_t>(t) * stride + n] =
                                        silu_quarter ? q38_gdn_wy::ptx_silu(val * 0.25f) : val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// 35. Zero-Dead-Warp `16-warp_n` (`Block 512`, `N = 128` cols/CTA, `Tile = 112` tokens)
// Register-Prefetched `fx16` 2-MMA S32-Accumulated Group-64 Symmetric `INT8 x Z24` MoE Up + SwiGLU
// (`Grid (5, max_tiles)`, `1` CTA/SM = `16` warps/SM, `33,408 B` SMEM -> `64 KiB` L1!)
extern "C" __global__ __launch_bounds__(512, 1) void q38_moe_prefill_i8_z24_up_tile96(
    const uint4* gate_w,
    const unsigned* glo,
    const unsigned* ghi,
    const uint4* up_w,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const uint4* x_i8_4,
    const float* x_sc,
    int32_t x_sc_stride,
    const int4* tiles,
    const int* pairs,
    uint32_t* y_act10_i8_u32,              // [tokens * 10, 160] (`640` int8 bytes = `10` Group-64s)
    float* y_act10_sc) {                   // [tokens * 10, 10]  (`1` float scale per Group-64)
    extern __shared__ q38_gdn_wy::MoeUpTile96Smem up_smem[];
    auto& smem_a = up_smem[0].a;
    auto& smem_sx = up_smem[0].sx;
    auto& smem_bg = up_smem[0].bg;
    auto& smem_bu = up_smem[0].bu;
    auto& smem_gsc = up_smem[0].gsc;
    auto& smem_usc = up_smem[0].usc;
    auto& smem_ids = up_smem[0].ids;
    auto& smem_tok = up_smem[0].tok;

    q38_gdn_wy::pdl_wait();
    const int4 tile = tiles[blockIdx.y];
    const int ex = tile.x;
    const int start = tile.y;
    const int end = tile.z;
    if (ex < 0 || ex >= q38_gdn_wy::kExp || start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;        // 0..511
    const int warp = tid >> 5;          // 0..15 (`8` cols along `N` per warp = `128` cols/CTA, `0` dead warps!)
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int row0 = blockIdx.x * 128;
    constexpr int groups32 = leansonic::verified::kQ38DGroups32_1481; // `80`
    constexpr int groups64 = leansonic::verified::kQ38DGroups64_1481; // `40`

    const Z24ExpertProj gate_p0 = resolve_z24_expert_proj(gate_w, glo, ghi, ex, q38_gdn_wy::kMoeFf, row0);
    const Z24ExpertProj up_p0 = resolve_z24_expert_proj(up_w, ulo, uhi, ex, q38_gdn_wy::kMoeFf, row0);
    const uint32_t g_sc_b = bases & 0xFFu, g_bi_b = (bases >> 8) & 0xFFu;
    const uint32_t u_sc_b = (bases >> 16) & 0xFFu, u_bi_b = (bases >> 24) & 0xFFu;

    int n_valid = end - start;
    if (n_valid > 112) n_valid = 112;
    const int n_tiles = (n_valid + 15) >> 4; // `1..7`
    const int padded_rows = n_tiles * 16;

    if (tid < 112) {
        int id = (tid < n_valid) ? pairs[start + tid] : -1;
        smem_ids[tid] = id;
        smem_tok[tid] = (id < 0) ? 0 : (id >> 8);
    }
    __syncthreads();

    auto stage_a_pair = [&](int g64_even) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int g64 = g64_even + s;
            if (tid < padded_rows * 4) {
                const int r = tid >> 2;
                const int c4 = tid & 3;
                const bool valid = (r < n_valid) && (g64 < groups64);
                const size_t tok = valid ? static_cast<size_t>(smem_tok[r]) : 0u;
                q38_prefill::copy16(
                    &smem_a[s][r][q38_gdn_wy::swz32_u16(r, c4 * 8)],
                    x_i8_4 + (valid ? ((tok * groups64 + g64) * 4u + c4) : 0u),
                    valid);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto prefetch_sx_pair = [&](int g64_even) -> float {
        if (tid >= 288 && tid < 288 + padded_rows) {
            const int r = tid - 288;
            if (r < n_valid && g64_even < groups64) {
                return x_sc[static_cast<size_t>(g64_even) * static_cast<size_t>(x_sc_stride)
                            + static_cast<size_t>(smem_tok[r])];
            }
        } else if (tid >= 400 && tid < 400 + padded_rows) {
            const int r = tid - 400;
            if (r < n_valid && g64_even + 1 < groups64) {
                return x_sc[static_cast<size_t>(g64_even + 1) * static_cast<size_t>(x_sc_stride)
                            + static_cast<size_t>(smem_tok[r])];
            }
        }
        return 0.0f;
    };

    float ga[7][4] = {};
    float ua[7][4] = {};
    stage_a_pair(0);
    float sx_cur = prefetch_sx_pair(0);
    q38_gdn_wy::Z24PrefetchRegs128 g_cur =
        q38_gdn_wy::prefetch_z24_group128(gate_p0, groups32, 0, tid);
    q38_gdn_wy::Z24PrefetchRegs128 u_cur =
        q38_gdn_wy::prefetch_z24_group128(up_p0, groups32, 0, tid);

    const int rb = warp * 8 + (lane & 7);
    const int ob0 = q38_gdn_wy::swz32_u16(rb, ((lane >> 3) & 1) * 8);
    const int ob1 = q38_gdn_wy::swz32_u16(rb, 16 + ((lane >> 3) & 1) * 8);
    const int c_m = warp * 8 + kp * 2;

    for (int g64 = 0; g64 < groups64; g64 += 2) {
        q38_gdn_wy::store_z24_group128_both_fx16_smem(
            g_cur, g_sc_b, g_bi_b, tid, smem_bg, smem_gsc);
        q38_gdn_wy::store_z24_group128_both_fx16_smem(
            u_cur, u_sc_b, u_bi_b, tid, smem_bu, smem_usc);
        if (tid >= 288 && tid < 288 + padded_rows) {
            smem_sx[0][tid - 288] = sx_cur;
        } else if (tid >= 400 && tid < 400 + padded_rows) {
            smem_sx[1][tid - 400] = sx_cur;
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float sx_next = 0.0f;
        if (g64 + 2 < groups64) {
            sx_next = prefetch_sx_pair(g64 + 2);
            g_cur = q38_gdn_wy::prefetch_z24_group128(gate_p0, groups32, (g64 + 2) * 2, tid);
            u_cur = q38_gdn_wy::prefetch_z24_group128(up_p0, groups32, (g64 + 2) * 2, tid);
        }

        #pragma unroll 1
        for (int stg = 0; stg < 2; ++stg) {
            unsigned bg0[2], bg1[2], bu0[2], bu1[2];
            {
                unsigned addr_bg0 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_bg[stg][rb][ob0]));
                unsigned addr_bg1 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_bg[stg][rb][ob1]));
                unsigned addr_bu0 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_bu[stg][rb][ob0]));
                unsigned addr_bu1 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_bu[stg][rb][ob1]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bg0[0]), "=r"(bg0[1]) : "r"(addr_bg0) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bg1[0]), "=r"(bg1[1]) : "r"(addr_bg1) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bu0[0]), "=r"(bu0[1]) : "r"(addr_bu0) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bu1[0]), "=r"(bu1[1]) : "r"(addr_bu1) : "memory");
            }
            const float2 gsc = *reinterpret_cast<const float2*>(&smem_gsc[stg][c_m]);
            const float2 usc = *reinterpret_cast<const float2*>(&smem_usc[stg][c_m]);

            #pragma unroll
            for (int nt = 0; nt < 7; ++nt) {
                if (nt >= n_tiles) break;
                unsigned a0[4], a1[4];
                const int ra = nt * 16 + (lane & 15);
                const int oa0 = q38_gdn_wy::swz32_u16(ra, (lane >> 4) * 8);
                const int oa1 = q38_gdn_wy::swz32_u16(ra, 16 + (lane >> 4) * 8);
                unsigned addr_a0 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[stg][ra][oa0]));
                unsigned addr_a1 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[stg][ra][oa1]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(addr_a0) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(addr_a1) : "memory");

                const float asc0 = smem_sx[stg][nt * 16 + ar];
                const float asc1 = smem_sx[stg][nt * 16 + ar + 8];

                int dg[4], du[4];
                q38_gdn_wy::mma_s8_m16n8k32(dg, a0, bg0[0], bg0[1]);
                q38_gdn_wy::mma_s8_m16n8k32_acc(dg, a1, bg1[0], bg1[1]);
                q38_gdn_wy::mma_s8_m16n8k32(du, a0, bu0[0], bu0[1]);
                q38_gdn_wy::mma_s8_m16n8k32_acc(du, a1, bu1[0], bu1[1]);

                const float abg0x = asc0 * gsc.x, abg0y = asc0 * gsc.y;
                const float abg1x = asc1 * gsc.x, abg1y = asc1 * gsc.y;
                const float abu0x = asc0 * usc.x, abu0y = asc0 * usc.y;
                const float abu1x = asc1 * usc.x, abu1y = asc1 * usc.y;

                ga[nt][0] = fmaf(static_cast<float>(dg[0]), abg0x, ga[nt][0]);
                ga[nt][1] = fmaf(static_cast<float>(dg[1]), abg0y, ga[nt][1]);
                ga[nt][2] = fmaf(static_cast<float>(dg[2]), abg1x, ga[nt][2]);
                ga[nt][3] = fmaf(static_cast<float>(dg[3]), abg1y, ga[nt][3]);

                ua[nt][0] = fmaf(static_cast<float>(du[0]), abu0x, ua[nt][0]);
                ua[nt][1] = fmaf(static_cast<float>(du[1]), abu0y, ua[nt][1]);
                ua[nt][2] = fmaf(static_cast<float>(du[2]), abu1x, ua[nt][2]);
                ua[nt][3] = fmaf(static_cast<float>(du[3]), abu1y, ua[nt][3]);
            }
        }
        __syncthreads();
        if (g64 + 2 < groups64) {
            stage_a_pair(g64 + 2);
        }
        sx_cur = sx_next;
    }

    // Coalesced Group-64 Symmetric `INT8` Epilogue via bank-conflict-free `smem_ep[16][132]` (`8,448 B <= 14,336 B`)
    float* smem_ep = reinterpret_cast<float*>(&smem_a[0][0][0]);
    const int ep_r = tid >> 5;            // 0..15 (`1` warp = `1` row of `128` cols = `2` Group-64s!)
    const int ep_gsub = (tid >> 4) & 1;   // 0..1
    const int ep_sub16 = tid & 15;        // 0..15 (`4` cols per thread)

    #pragma unroll
    for (int nt = 0; nt < 7; ++nt) {
        if (nt >= n_tiles) break;
        const float o0 = q38_gdn_wy::ptx_silu(ga[nt][0]) * ua[nt][0];
        const float o1 = q38_gdn_wy::ptx_silu(ga[nt][1]) * ua[nt][1];
        const float o2 = q38_gdn_wy::ptx_silu(ga[nt][2]) * ua[nt][2];
        const float o3 = q38_gdn_wy::ptx_silu(ga[nt][3]) * ua[nt][3];
        *reinterpret_cast<float2*>(&smem_ep[ar * 132 + c_m]) = make_float2(o0, o1);
        *reinterpret_cast<float2*>(&smem_ep[(ar + 8) * 132 + c_m]) = make_float2(o2, o3);
        __syncthreads();

        const float4 v = *reinterpret_cast<const float4*>(&smem_ep[ep_r * 132 + ep_gsub * 64 + ep_sub16 * 4]);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f * q38_gdn_wy::ptx_rcp_f32(amax)) : 0.0f;
        const int q0 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.x * inv));
        const int q1 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.y * inv));
        const int q2 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.z * inv));
        const int q3 = q38_gdn_wy::clamp_i8_sym(__float2int_rn(v.w * inv));

        const int id = smem_ids[nt * 16 + ep_r];
        if (id >= 0) {
            const size_t slot10 = static_cast<size_t>(id >> 8) * 10u + static_cast<size_t>(id & 255);
            const size_t grp64_out = slot10 * 10u + static_cast<size_t>(blockIdx.x) * 2u + static_cast<size_t>(ep_gsub);
            y_act10_i8_u32[grp64_out * 16u + static_cast<size_t>(ep_sub16)] =
                (static_cast<uint32_t>(q0) & 0xFFu)
                | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            if (ep_sub16 == 0) {
                y_act10_sc[grp64_out] = sx;
            }
        }
        if (nt + 1 < n_tiles) {
            __syncthreads();
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 36. Zero-Dead-Warp `16-warp_n` (`Block 512`, `N = 128` cols/CTA, `Tile = 112` tokens)
// Register-Prefetched `fx16` 2-MMA S32-Accumulated Group-64 Symmetric `INT8 x Z24` MoE Down
// (`Grid (10, max_tiles)` per `1,280`-col half, `1` CTA/SM = `16` warps/SM, `24,704 B` SMEM -> `64 KiB` L1!)
extern "C" __global__ __launch_bounds__(512, 1) void q38_moe_prefill_i8_z24_down_tile96(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    unsigned bases,
    const uint4* x_act10_i8_4,
    const float* x_act10_sc,
    const int4* tiles,
    const int* pairs,
    const float* route_wts11,
    int32_t col_block128_off,
    int32_t out_stride,
    uint32_t* y_down10_fp16) {
    __shared__ __align__(16) unsigned short smem_a[2][112][32];  // `14,336 B`
    __shared__ __align__(16) float smem_sx[2][112];              // `896 B`
    __shared__ __align__(16) unsigned short smem_bg[2][128][32]; // `16,384 B`
    __shared__ __align__(16) float smem_gsc[2][128];             // `1,024 B`
    __shared__ int smem_ids[112];                                // `448 B`
    __shared__ int smem_slot10[112];                             // `448 B`

    q38_gdn_wy::pdl_wait();
    const int4 tile = tiles[blockIdx.y];
    const int ex = tile.x;
    const int start = tile.y;
    const int end = tile.z;
    if (ex < 0 || ex >= q38_gdn_wy::kExp || start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..15 (`8` cols along `N` per warp = `128` cols/CTA, `0` dead warps!)
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int local_col0 = blockIdx.x * 128;
    const int global_row0 = (col_block128_off + static_cast<int>(blockIdx.x)) * 128;
    constexpr int groups32 = leansonic::verified::kQ38MoeGroups32_1481; // `20`
    constexpr int groups64 = leansonic::verified::kQ38MoeGroups64_1481; // `10`

    const Z24ExpertProj p0 = resolve_z24_expert_proj(w, lo, hi, ex, q38_gdn_wy::kD, global_row0);
    const uint32_t sc_b = bases & 0xFFu, bi_b = (bases >> 8) & 0xFFu;

    int n_valid = end - start;
    if (n_valid > 112) n_valid = 112;
    const int n_tiles = (n_valid + 15) >> 4;
    const int padded_rows = n_tiles * 16;

    if (tid < 112) {
        int id = (tid < n_valid) ? pairs[start + tid] : -1;
        smem_ids[tid] = id;
        int safe_id = (id < 0) ? 0 : id;
        smem_slot10[tid] = (safe_id >> 8) * 10 + (safe_id & 255);
    }
    __syncthreads();

    auto stage_a_pair = [&](int g64_even) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int g64 = g64_even + s;
            if (tid < padded_rows * 4) {
                const int r = tid >> 2;
                const int c4 = tid & 3;
                const bool valid = (r < n_valid) && (g64 < groups64);
                const size_t sl = valid ? static_cast<size_t>(smem_slot10[r]) : 0u;
                q38_prefill::copy16(
                    &smem_a[s][r][q38_gdn_wy::swz32_u16(r, c4 * 8)],
                    x_act10_i8_4 + (valid ? ((sl * groups64 + g64) * 4u + c4) : 0u),
                    valid);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto prefetch_sx_pair = [&](int g64_even) -> float {
        if (tid >= 288 && tid < 288 + padded_rows) {
            const int r = tid - 288;
            if (r < n_valid && g64_even < groups64) {
                return x_act10_sc[static_cast<size_t>(smem_slot10[r]) * groups64 + g64_even];
            }
        } else if (tid >= 400 && tid < 400 + padded_rows) {
            const int r = tid - 400;
            if (r < n_valid && g64_even + 1 < groups64) {
                return x_act10_sc[static_cast<size_t>(smem_slot10[r]) * groups64 + (g64_even + 1)];
            }
        }
        return 0.0f;
    };

    float ga[7][4] = {};
    stage_a_pair(0);
    float sx_cur = prefetch_sx_pair(0);
    q38_gdn_wy::Z24PrefetchRegs128 p_cur =
        q38_gdn_wy::prefetch_z24_group128(p0, groups32, 0, tid);

    const int rb = warp * 8 + (lane & 7);
    const int ob0 = q38_gdn_wy::swz32_u16(rb, ((lane >> 3) & 1) * 8);
    const int ob1 = q38_gdn_wy::swz32_u16(rb, 16 + ((lane >> 3) & 1) * 8);
    const int c_m = warp * 8 + kp * 2;

    for (int g64 = 0; g64 < groups64; g64 += 2) {
        q38_gdn_wy::store_z24_group128_both_fx16_smem(
            p_cur, sc_b, bi_b, tid, smem_bg, smem_gsc);
        if (tid >= 288 && tid < 288 + padded_rows) {
            smem_sx[0][tid - 288] = sx_cur;
        } else if (tid >= 400 && tid < 400 + padded_rows) {
            smem_sx[1][tid - 400] = sx_cur;
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float sx_next = 0.0f;
        if (g64 + 2 < groups64) {
            sx_next = prefetch_sx_pair(g64 + 2);
            p_cur = q38_gdn_wy::prefetch_z24_group128(p0, groups32, (g64 + 2) * 2, tid);
        }

        #pragma unroll 1
        for (int stg = 0; stg < 2; ++stg) {
            unsigned bg0[2], bg1[2];
            {
                unsigned addr_b0 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_bg[stg][rb][ob0]));
                unsigned addr_b1 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_bg[stg][rb][ob1]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bg0[0]), "=r"(bg0[1]) : "r"(addr_b0) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bg1[0]), "=r"(bg1[1]) : "r"(addr_b1) : "memory");
            }
            const float2 bsc = *reinterpret_cast<const float2*>(&smem_gsc[stg][c_m]);

            #pragma unroll
            for (int nt = 0; nt < 7; ++nt) {
                if (nt >= n_tiles) break;
                unsigned a0[4], a1[4];
                const int ra = nt * 16 + (lane & 15);
                const int oa0 = q38_gdn_wy::swz32_u16(ra, (lane >> 4) * 8);
                const int oa1 = q38_gdn_wy::swz32_u16(ra, 16 + (lane >> 4) * 8);
                unsigned addr_a0 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[stg][ra][oa0]));
                unsigned addr_a1 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[stg][ra][oa1]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(addr_a0) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(addr_a1) : "memory");

                const float asc0 = smem_sx[stg][nt * 16 + ar];
                const float asc1 = smem_sx[stg][nt * 16 + ar + 8];

                int d[4];
                q38_gdn_wy::mma_s8_m16n8k32(d, a0, bg0[0], bg0[1]);
                q38_gdn_wy::mma_s8_m16n8k32_acc(d, a1, bg1[0], bg1[1]);

                const float ab0x = asc0 * bsc.x, ab0y = asc0 * bsc.y;
                const float ab1x = asc1 * bsc.x, ab1y = asc1 * bsc.y;
                ga[nt][0] = fmaf(static_cast<float>(d[0]), ab0x, ga[nt][0]);
                ga[nt][1] = fmaf(static_cast<float>(d[1]), ab0y, ga[nt][1]);
                ga[nt][2] = fmaf(static_cast<float>(d[2]), ab1x, ga[nt][2]);
                ga[nt][3] = fmaf(static_cast<float>(d[3]), ab1y, ga[nt][3]);
            }
        }
        __syncthreads();
        if (g64 + 2 < groups64) {
            stage_a_pair(g64 + 2);
        }
        sx_cur = sx_next;
    }

    const int local_feat0 = local_col0 + c_m;
    #pragma unroll
    for (int nt = 0; nt < 7; ++nt) {
        if (nt >= n_tiles) break;
        const int r0 = nt * 16 + ar;
        const int ids_pair[2] = {smem_ids[r0], smem_ids[r0 + 8]};
        #pragma unroll
        for (int r_sub = 0; r_sub < 2; ++r_sub) {
            const int id = ids_pair[r_sub];
            if (id < 0) continue;
            const size_t tok = static_cast<size_t>(id >> 8);
            const size_t slot10 = tok * 10u + static_cast<size_t>(id & 255);
            const float w_rt = route_wts11[tok * 11u + static_cast<size_t>(id & 255)];
            y_down10_fp16[(slot10 * static_cast<size_t>(out_stride) + local_feat0) >> 1] =
                q38_gdn_wy::pack_f16x2(
                    ga[nt][r_sub * 2 + 0] * w_rt,
                    ga[nt][r_sub * 2 + 1] * w_rt);
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// ----------------------------------------------------------------------------
// Issue #338: 4-Way 0-ULP (`AVX-512 == AVX2 == Scalar == Blackwell`) Group-32
// `S8 x U8 -> S32` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32`) Z24 MoE
// ----------------------------------------------------------------------------
namespace q38_gdn_wy {

__device__ __forceinline__ void mma_s8u8_m16n8k32(
    int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float rcp_0ulp_dev(float d) {
    float y = __uint_as_float(0x7EF311C3u - __float_as_uint(d));
    y = fmaf(y, fmaf(-d, y, 1.0f), y);
    y = fmaf(y, fmaf(-d, y, 1.0f), y);
    y = fmaf(y, fmaf(-d, y, 1.0f), y);
    return y;
}

__device__ __forceinline__ float silu_0ulp_dev(float x) {
    float neg_x = fminf(fmaxf(-x, -88.0f), 88.0f);
    float t = __fmul_rn(neg_x, 1.4426950408889634f);
    float n = floorf(t);
    float f = __fsub_rn(t, n);
    float p = fmaf(0.0018775767f, f, 0.00898934f);
    p = fmaf(p, f, 0.055826318f);
    p = fmaf(p, f, 0.24015362f);
    p = fmaf(p, f, 0.69315308f);
    p = fmaf(p, f, 1.0f);
    int ni = static_cast<int>(n);
    float exp_neg = (ni >= -126)
        ? __fmul_rn(__uint_as_float(static_cast<uint32_t>(ni + 127) << 23), p)
        : 0.0f;
    return __fmul_rn(x, rcp_0ulp_dev(__fadd_rn(1.0f, exp_neg)));
}

__device__ __forceinline__ uint32_t unpack_4nibbles_u8x4(uint32_t raw16) {
    uint32_t b0 = raw16 & 0xFFu;
    uint32_t b1 = (raw16 >> 8) & 0xFFu;
    return (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
}

__device__ __forceinline__ void decode_z24_g32_sc_bi(
    const Z24ExpertProj& p, size_t gi, uint32_t sc_b, uint32_t bi_b, float& sc, float& bi) {
    uint32_t lo_pair = p.sb_lo[gi >> 1];
    uint32_t lo16 = (lo_pair >> ((gi & 1u) * 16u)) & 0xFFFFu;
    uint32_t hi_quad = p.sb_hi[gi >> 2];
    uint32_t hi8 = (hi_quad >> ((gi & 3u) * 8u)) & 0xFFu;
    uint32_t sc_sm = lo16 & 0xFFu;
    uint32_t sc_c = hi8 & 0xFu;
    uint32_t sc_exp = (sc_c == 0u) ? 0u : (sc_b + sc_c);
    sc = __uint_as_float(((sc_sm & 0x80u) << 24) | (sc_exp << 23) | ((sc_sm & 0x7Fu) << 16));
    uint32_t bi_sm = lo16 >> 8;
    uint32_t bi_c = hi8 >> 4;
    uint32_t bi_exp = (bi_c == 0u) ? 0u : (bi_b + bi_c);
    bi = __uint_as_float(((bi_sm & 0x80u) << 24) | (bi_exp << 23) | ((bi_sm & 0x7Fu) << 16));
}

} // namespace q38_gdn_wy

// 37. Exact Group-32 Symmetric `INT8` Quantizer (`Grid: (10, tokens)`, `Block: 256` = `8` warps/CTA)
// Bit-for-bit `0-ULP` identical to CPU `quantize_row_g32_i8_f32`.
extern "C" __global__ __launch_bounds__(256, 4) void q38_quantize_x_g32_i8(
    const unsigned* x_fp16_u32,  // [tokens, 1280] (`2560` FP16s)
    int8_t* out_i8,              // [tokens, 2560]
    float* out_sc,               // [tokens, 80]
    int32_t* out_sum) {          // [tokens, 80]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp; // 0..79
    const int tok = blockIdx.y;
    q38_gdn_wy::pdl_wait();
    const size_t base = static_cast<size_t>(tok) * 2560u + static_cast<size_t>(g) * 32u;
    const uint32_t pk = x_fp16_u32[(base + static_cast<size_t>(lane)) >> 1];
    const float2 fv = q38_gdn_wy::unpack_f16x2(pk);
    const float x = ((lane & 1) == 0) ? fv.x : fv.y;
    float amax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sa = __fmul_rn(amax, 1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? __fmul_rn(127.0f, q38_gdn_wy::rcp_0ulp_dev(amax)) : 0.0f;
    int q = __float2int_rn(__fmul_rn(x, inv));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    out_i8[base + static_cast<size_t>(lane)] = static_cast<int8_t>(q);
    int sum_a = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
    }
    if (lane == 0) {
        const size_t g_idx = static_cast<size_t>(tok) * 80u + static_cast<size_t>(g);
        out_sc[g_idx] = sa;
        out_sum[g_idx] = sum_a;
    }
    q38_gdn_wy::pdl_trigger();
}

// 38. 4-Way `0-ULP` Group-32 `S8 x U8 -> S32` Z24 MoE Up + `silu_0ulp` + Group-32 Re-Quant
// (`Grid: (20, n_tiles)`, `Block: 128`, `3 CTAs/SM`, `64 KiB` L1, `STACK: 0`)
extern "C" __global__ __launch_bounds__(128, 3) void q38_moe_prefill_i8g32_z24_up_tile64(
    const uint4* gate_w,
    const unsigned* glo,
    const unsigned* ghi,
    const uint4* up_w,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const int8_t* x_i8,          // [tokens, 2560]
    const float* x_sc,           // [tokens, 80]
    const int32_t* x_sum,        // [tokens, 80]
    const int4* tiles,           // {ex, start, end, _}
    const int* pairs,
    int8_t* y_act10_i8,          // [tokens * 10, 640]
    float* y_act10_sc,           // [tokens * 10, 20]
    int32_t* y_act10_sum) {      // [tokens * 10, 20]
    __shared__ __align__(16) float smem_ep[64][32]; // `8,192 B` (aliased for `smem_a` during K loop)
    __shared__ float smem_sx[64];                   // `256 B`
    __shared__ int32_t smem_sxa[64];                // `256 B`
    __shared__ int32_t smem_ids[64];                // `256 B`
    __shared__ int32_t smem_tok[64];                // `256 B`

    q38_gdn_wy::pdl_wait();
    const int4 tile = tiles[blockIdx.y];
    const int ex = tile.x;
    const int start = tile.y;
    const int end = tile.z;
    if (ex < 0 || ex >= q38_gdn_wy::kExp || start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 (`8` cols/warp = `32` cols/CTA = `1` Group-32!)
    const int lane = tid & 31;
    const int ar = lane >> 2;    // 0..7
    const int kp = lane & 3;     // 0..3
    const int col0 = blockIdx.x * 32;
    constexpr int groups32 = leansonic::verified::kQ38DGroups32_1481; // `80`

    int n_valid = end - start;
    if (n_valid > 64) n_valid = 64;
    const int n_tiles = (n_valid + 15) >> 4;

    if (tid < 64) {
        int id = (tid < n_valid) ? pairs[start + tid] : -1;
        smem_ids[tid] = id;
        smem_tok[tid] = (id < 0) ? 0 : (id >> 8);
    }
    __syncthreads();

    const Z24ExpertProj gp0 = resolve_z24_expert_proj(gate_w, glo, ghi, ex, q38_gdn_wy::kMoeFf, col0);
    const Z24ExpertProj up0 = resolve_z24_expert_proj(up_w, ulo, uhi, ex, q38_gdn_wy::kMoeFf, col0);
    const uint32_t g_sc_b = bases & 0xFFu, g_bi_b = (bases >> 8) & 0xFFu;
    const uint32_t u_sc_b = (bases >> 16) & 0xFFu, u_bi_b = (bases >> 24) & 0xFFu;
    const uint32_t* gw_u32 = reinterpret_cast<const uint32_t*>(gp0.w);
    const uint32_t* uw_u32 = reinterpret_cast<const uint32_t*>(up0.w);

    int8_t (*smem_a)[32] = reinterpret_cast<int8_t (*)[32]>(&smem_ep[0][0]);
    float ga[4][4] = {};
    float ua[4][4] = {};

    const size_t my_row_gbase = (gp0.row_offset + static_cast<size_t>(warp * 8 + ar)) * groups32;
    const size_t my_row_ubase = (up0.row_offset + static_cast<size_t>(warp * 8 + ar)) * groups32;

    for (int g = 0; g < groups32; ++g) {
        {
            const int r = tid >> 1;      // 0..63
            const int half = tid & 1;    // 0..1 (`16` bytes each)
            if (r < n_valid) {
                const int tok = smem_tok[r];
                *reinterpret_cast<uint4*>(&smem_a[r][half * 16]) =
                    *reinterpret_cast<const uint4*>(
                        x_i8 + static_cast<size_t>(tok) * 2560u + static_cast<size_t>(g) * 32u + half * 16);
                if (half == 0) {
                    const size_t gi_x = static_cast<size_t>(tok) * 80u + static_cast<size_t>(g);
                    smem_sx[r] = x_sc[gi_x];
                    smem_sxa[r] = x_sum[gi_x];
                }
            } else {
                *reinterpret_cast<uint4*>(&smem_a[r][half * 16]) = make_uint4(0, 0, 0, 0);
                if (half == 0) {
                    smem_sx[r] = 0.0f;
                    smem_sxa[r] = 0;
                }
            }
        }
        __syncthreads();

        const size_t gi_g = my_row_gbase + static_cast<size_t>(g);
        const size_t gi_u = my_row_ubase + static_cast<size_t>(g);
        const uint32_t g_w0 = gw_u32[gi_g * 4u + (kp >> 1)];
        const uint32_t g_w1 = gw_u32[gi_g * 4u + 2u + (kp >> 1)];
        const uint32_t bg0 = q38_gdn_wy::unpack_4nibbles_u8x4(g_w0 >> ((kp & 1) * 16));
        const uint32_t bg1 = q38_gdn_wy::unpack_4nibbles_u8x4(g_w1 >> ((kp & 1) * 16));

        const uint32_t u_w0 = uw_u32[gi_u * 4u + (kp >> 1)];
        const uint32_t u_w1 = uw_u32[gi_u * 4u + 2u + (kp >> 1)];
        const uint32_t bu0 = q38_gdn_wy::unpack_4nibbles_u8x4(u_w0 >> ((kp & 1) * 16));
        const uint32_t bu1 = q38_gdn_wy::unpack_4nibbles_u8x4(u_w1 >> ((kp & 1) * 16));

        float gsc_l = 0.0f, gbi_l = 0.0f, usc_l = 0.0f, ubi_l = 0.0f;
        if (lane < 8) {
            q38_gdn_wy::decode_z24_g32_sc_bi(
                gp0, (gp0.row_offset + static_cast<size_t>(warp * 8 + lane)) * groups32 + g,
                g_sc_b, g_bi_b, gsc_l, gbi_l);
            q38_gdn_wy::decode_z24_g32_sc_bi(
                up0, (up0.row_offset + static_cast<size_t>(warp * 8 + lane)) * groups32 + g,
                u_sc_b, u_bi_b, usc_l, ubi_l);
        }
        const float gsc0 = __shfl_sync(0xFFFFFFFFu, gsc_l, kp * 2);
        const float gsc1 = __shfl_sync(0xFFFFFFFFu, gsc_l, kp * 2 + 1);
        const float gbi0 = __shfl_sync(0xFFFFFFFFu, gbi_l, kp * 2);
        const float gbi1 = __shfl_sync(0xFFFFFFFFu, gbi_l, kp * 2 + 1);
        const float usc0 = __shfl_sync(0xFFFFFFFFu, usc_l, kp * 2);
        const float usc1 = __shfl_sync(0xFFFFFFFFu, usc_l, kp * 2 + 1);
        const float ubi0 = __shfl_sync(0xFFFFFFFFu, ubi_l, kp * 2);
        const float ubi1 = __shfl_sync(0xFFFFFFFFu, ubi_l, kp * 2 + 1);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt >= n_tiles) break;
            const int r0 = nt * 16 + ar;
            const int r1 = r0 + 8;
            unsigned a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&smem_a[r0][kp * 4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&smem_a[r1][kp * 4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&smem_a[r0][16 + kp * 4]);
            a[3] = *reinterpret_cast<const uint32_t*>(&smem_a[r1][16 + kp * 4]);
            int dg[4], du[4];
            q38_gdn_wy::mma_s8u8_m16n8k32(dg, a, bg0, bg1);
            q38_gdn_wy::mma_s8u8_m16n8k32(du, a, bu0, bu1);

            const float sa0 = smem_sx[r0], sa1 = smem_sx[r1];
            const float sum0 = static_cast<float>(smem_sxa[r0]);
            const float sum1 = static_cast<float>(smem_sxa[r1]);

            ga[nt][0] = fmaf(sum0, __fmul_rn(gbi0, sa0), fmaf(static_cast<float>(dg[0]), __fmul_rn(gsc0, sa0), ga[nt][0]));
            ga[nt][1] = fmaf(sum0, __fmul_rn(gbi1, sa0), fmaf(static_cast<float>(dg[1]), __fmul_rn(gsc1, sa0), ga[nt][1]));
            ga[nt][2] = fmaf(sum1, __fmul_rn(gbi0, sa1), fmaf(static_cast<float>(dg[2]), __fmul_rn(gsc0, sa1), ga[nt][2]));
            ga[nt][3] = fmaf(sum1, __fmul_rn(gbi1, sa1), fmaf(static_cast<float>(dg[3]), __fmul_rn(gsc1, sa1), ga[nt][3]));

            ua[nt][0] = fmaf(sum0, __fmul_rn(ubi0, sa0), fmaf(static_cast<float>(du[0]), __fmul_rn(usc0, sa0), ua[nt][0]));
            ua[nt][1] = fmaf(sum0, __fmul_rn(ubi1, sa0), fmaf(static_cast<float>(du[1]), __fmul_rn(usc1, sa0), ua[nt][1]));
            ua[nt][2] = fmaf(sum1, __fmul_rn(ubi0, sa1), fmaf(static_cast<float>(du[2]), __fmul_rn(usc0, sa1), ua[nt][2]));
            ua[nt][3] = fmaf(sum1, __fmul_rn(ubi1, sa1), fmaf(static_cast<float>(du[3]), __fmul_rn(usc1, sa1), ua[nt][3]));
        }
        __syncthreads();
    }

    const int c_loc0 = warp * 8 + kp * 2;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt >= n_tiles) break;
        const int r0 = nt * 16 + ar;
        const int r1 = r0 + 8;
        smem_ep[r0][c_loc0 + 0] = __fmul_rn(q38_gdn_wy::silu_0ulp_dev(ga[nt][0]), ua[nt][0]);
        smem_ep[r0][c_loc0 + 1] = __fmul_rn(q38_gdn_wy::silu_0ulp_dev(ga[nt][1]), ua[nt][1]);
        smem_ep[r1][c_loc0 + 0] = __fmul_rn(q38_gdn_wy::silu_0ulp_dev(ga[nt][2]), ua[nt][2]);
        smem_ep[r1][c_loc0 + 1] = __fmul_rn(q38_gdn_wy::silu_0ulp_dev(ga[nt][3]), ua[nt][3]);
    }
    __syncthreads();

    for (int r = warp; r < n_valid; r += 4) {
        const int id = smem_ids[r];
        if (id < 0) continue;
        const size_t tok = static_cast<size_t>(id >> 8);
        const size_t slot10 = tok * 10u + static_cast<size_t>(id & 255);
        const float x = smem_ep[r][lane];
        float amax = fabsf(x);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float sa = __fmul_rn(amax, 1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? __fmul_rn(127.0f, q38_gdn_wy::rcp_0ulp_dev(amax)) : 0.0f;
        int q = __float2int_rn(__fmul_rn(x, inv));
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        y_act10_i8[slot10 * 640u + static_cast<size_t>(col0 + lane)] = static_cast<int8_t>(q);
        int sum_a = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
        }
        if (lane == 0) {
            const size_t gi_o = slot10 * 20u + static_cast<size_t>(blockIdx.x);
            y_act10_sc[gi_o] = sa;
            y_act10_sum[gi_o] = sum_a;
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 39. 4-Way `0-ULP` Group-32 `S8 x U8 -> S32` Z24 MoE Down
// (`Grid: (blk32_per_slice, n_tiles)`, `Block: 128`, `3 CTAs/SM`, `64 KiB` L1, `STACK: 0`)
extern "C" __global__ __launch_bounds__(128, 3) void q38_moe_prefill_i8g32_z24_down_tile64(
    const uint4* w,
    const unsigned* lo,
    const unsigned* hi,
    unsigned bases,
    const int8_t* x_act10_i8,    // [tokens * 10, 640]
    const float* x_act10_sc,     // [tokens * 10, 20]
    const int32_t* x_act10_sum,  // [tokens * 10, 20]
    const int4* tiles,
    const int* pairs,
    const float* route_wts11,
    int32_t col_block_off,
    int32_t out_stride,
    uint32_t* y_down10_fp16) {
    __shared__ __align__(16) int8_t smem_a[64][32]; // `2,048 B`
    __shared__ float smem_sx[64];                   // `256 B`
    __shared__ int32_t smem_sxa[64];                // `256 B`
    __shared__ int32_t smem_ids[64];                // `256 B`
    __shared__ int32_t smem_slot10[64];             // `256 B`

    q38_gdn_wy::pdl_wait();
    const int4 tile = tiles[blockIdx.y];
    const int ex = tile.x;
    const int start = tile.y;
    const int end = tile.z;
    if (ex < 0 || ex >= q38_gdn_wy::kExp || start >= end) {
        q38_gdn_wy::pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int local_col0 = blockIdx.x * 32;
    const int global_col0 = (col_block_off + static_cast<int>(blockIdx.x)) * 32;
    constexpr int groups32 = leansonic::verified::kQ38MoeGroups32_1481; // `20`

    int n_valid = end - start;
    if (n_valid > 64) n_valid = 64;
    const int n_tiles = (n_valid + 15) >> 4;

    if (tid < 64) {
        int id = (tid < n_valid) ? pairs[start + tid] : -1;
        smem_ids[tid] = id;
        int safe_id = (id < 0) ? 0 : id;
        smem_slot10[tid] = (safe_id >> 8) * 10 + (safe_id & 255);
    }
    __syncthreads();

    const Z24ExpertProj p0 = resolve_z24_expert_proj(w, lo, hi, ex, q38_gdn_wy::kD, global_col0);
    const uint32_t sc_b = bases & 0xFFu, bi_b = (bases >> 8) & 0xFFu;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(p0.w);
    const size_t my_row_base = (p0.row_offset + static_cast<size_t>(warp * 8 + ar)) * groups32;

    float acc[4][4] = {};
    for (int g = 0; g < groups32; ++g) {
        {
            const int r = tid >> 1;
            const int half = tid & 1;
            if (r < n_valid) {
                const size_t slot10 = static_cast<size_t>(smem_slot10[r]);
                *reinterpret_cast<uint4*>(&smem_a[r][half * 16]) =
                    *reinterpret_cast<const uint4*>(
                        x_act10_i8 + slot10 * 640u + static_cast<size_t>(g) * 32u + half * 16);
                if (half == 0) {
                    const size_t gi_x = slot10 * 20u + static_cast<size_t>(g);
                    smem_sx[r] = x_act10_sc[gi_x];
                    smem_sxa[r] = x_act10_sum[gi_x];
                }
            } else {
                *reinterpret_cast<uint4*>(&smem_a[r][half * 16]) = make_uint4(0, 0, 0, 0);
                if (half == 0) {
                    smem_sx[r] = 0.0f;
                    smem_sxa[r] = 0;
                }
            }
        }
        __syncthreads();

        const size_t gi = my_row_base + static_cast<size_t>(g);
        const uint32_t w0 = w_u32[gi * 4u + (kp >> 1)];
        const uint32_t w1 = w_u32[gi * 4u + 2u + (kp >> 1)];
        const uint32_t b0 = q38_gdn_wy::unpack_4nibbles_u8x4(w0 >> ((kp & 1) * 16));
        const uint32_t b1 = q38_gdn_wy::unpack_4nibbles_u8x4(w1 >> ((kp & 1) * 16));

        float sc_l = 0.0f, bi_l = 0.0f;
        if (lane < 8) {
            q38_gdn_wy::decode_z24_g32_sc_bi(
                p0, (p0.row_offset + static_cast<size_t>(warp * 8 + lane)) * groups32 + g,
                sc_b, bi_b, sc_l, bi_l);
        }
        const float sc0 = __shfl_sync(0xFFFFFFFFu, sc_l, kp * 2);
        const float sc1 = __shfl_sync(0xFFFFFFFFu, sc_l, kp * 2 + 1);
        const float bi0 = __shfl_sync(0xFFFFFFFFu, bi_l, kp * 2);
        const float bi1 = __shfl_sync(0xFFFFFFFFu, bi_l, kp * 2 + 1);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt >= n_tiles) break;
            const int r0 = nt * 16 + ar;
            const int r1 = r0 + 8;
            unsigned a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&smem_a[r0][kp * 4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&smem_a[r1][kp * 4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&smem_a[r0][16 + kp * 4]);
            a[3] = *reinterpret_cast<const uint32_t*>(&smem_a[r1][16 + kp * 4]);
            int d[4];
            q38_gdn_wy::mma_s8u8_m16n8k32(d, a, b0, b1);

            const float sa0 = smem_sx[r0], sa1 = smem_sx[r1];
            const float sum0 = static_cast<float>(smem_sxa[r0]);
            const float sum1 = static_cast<float>(smem_sxa[r1]);

            acc[nt][0] = fmaf(sum0, __fmul_rn(bi0, sa0), fmaf(static_cast<float>(d[0]), __fmul_rn(sc0, sa0), acc[nt][0]));
            acc[nt][1] = fmaf(sum0, __fmul_rn(bi1, sa0), fmaf(static_cast<float>(d[1]), __fmul_rn(sc1, sa0), acc[nt][1]));
            acc[nt][2] = fmaf(sum1, __fmul_rn(bi0, sa1), fmaf(static_cast<float>(d[2]), __fmul_rn(sc0, sa1), acc[nt][2]));
            acc[nt][3] = fmaf(sum1, __fmul_rn(bi1, sa1), fmaf(static_cast<float>(d[3]), __fmul_rn(sc1, sa1), acc[nt][3]));
        }
        __syncthreads();
    }

    const int local_feat0 = local_col0 + warp * 8 + kp * 2;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt >= n_tiles) break;
        const int r0 = nt * 16 + ar;
        const int ids_pair[2] = {smem_ids[r0], smem_ids[r0 + 8]};
        #pragma unroll
        for (int r_sub = 0; r_sub < 2; ++r_sub) {
            const int id = ids_pair[r_sub];
            if (id < 0) continue;
            const size_t tok = static_cast<size_t>(id >> 8);
            const size_t slot10 = tok * 10u + static_cast<size_t>(id & 255);
            const float w_rt = route_wts11[tok * 11u + static_cast<size_t>(id & 255)];
            y_down10_fp16[(slot10 * static_cast<size_t>(out_stride) + local_feat0) >> 1] =
                q38_gdn_wy::pack_f16x2(
                    __fmul_rn(acc[nt][r_sub * 2 + 0], w_rt),
                    __fmul_rn(acc[nt][r_sub * 2 + 1], w_rt));
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 40. Vectorized `uint4` (`8` FP16s/lane, `256` threads = `2,048` + `512` = `2,560` FP16s/slot)
// Compact CPU-computed `dpart10` scatter into GPU `dpart10[slot10, 2560]` (`Grid: (n_slots, 1)`, `Block: 320`)
extern "C" __global__ __launch_bounds__(320, 4) void q38_scatter_dpart10_f16(
    const uint4* src_compact,    // [n_slots, 320] (`320` uint4s = `2,560` FP16s)
    const int32_t* slot10_ids,   // [n_slots]
    uint4* dst_dpart10) {        // [tokens * 10, 320]
    const int s = blockIdx.x;
    const int c8 = threadIdx.x;  // 0..319
    q38_gdn_wy::pdl_wait();
    const int slot10 = slot10_ids[s];
    if (slot10 >= 0) {
        dst_dpart10[static_cast<size_t>(slot10) * 320u + static_cast<size_t>(c8)] =
            src_compact[static_cast<size_t>(s) * 320u + static_cast<size_t>(c8)];
    }
    q38_gdn_wy::pdl_trigger();
}

// ============================================================================
// Issue #344: B=1 5-Way 0-ULP (`AVX-512 == AVX-VNNI == AVX2 == Scalar == dp4a`)
// Hybrid Spilled MoE Decode Kernels (`sel_ids10_gpu[slot] < 0` skips CPU slots!)
// ============================================================================
namespace q38_gdn_wy {

__device__ __forceinline__ int dp4a_z24_g32(uint4 w16, uint4 a_lo, uint4 a_hi) {
    int acc = 0;
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.x & 0xFFFFu)), static_cast<int>(a_lo.x), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.x >> 16)),     static_cast<int>(a_lo.y), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.y & 0xFFFFu)), static_cast<int>(a_lo.z), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.y >> 16)),     static_cast<int>(a_lo.w), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.z & 0xFFFFu)), static_cast<int>(a_hi.x), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.z >> 16)),     static_cast<int>(a_hi.y), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.w & 0xFFFFu)), static_cast<int>(a_hi.z), acc);
    acc = __dp4a(static_cast<int>(unpack_4nibbles_u8x4(w16.w >> 16)),     static_cast<int>(a_hi.w), acc);
    return acc;
}

} // namespace q38_gdn_wy

// 41. Single-row FP32 -> Group-32 INT8 quantizer (`Grid: (10, 1)`, `Block: 256`)
// Bit-for-bit `0-ULP` identical to CPU `quantize_row_g32_i8_f32`.
extern "C" __global__ __launch_bounds__(256, 4) void q38_quantize_x_f32_g32_i8(
    const float* x_f32,          // [2560]
    int8_t* out_i8,              // [2560]
    float* out_sc,               // [80]
    int32_t* out_sum) {          // [80]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp; // 0..79
    q38_gdn_wy::pdl_wait();
    const float x = x_f32[g * 32 + lane];
    float amax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sa = __fmul_rn(amax, 1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? __fmul_rn(127.0f, q38_gdn_wy::rcp_0ulp_dev(amax)) : 0.0f;
    int q = __float2int_rn(__fmul_rn(x, inv));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    out_i8[g * 32 + lane] = static_cast<int8_t>(q);
    int sum_a = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
    }
    if (lane == 0) {
        out_sc[g] = sa;
        out_sum[g] = sum_a;
    }
    q38_gdn_wy::pdl_trigger();
}

// 42. B=1 5-Way `0-ULP` `dp4a` Z24 MoE Gate+Up + `silu_0ulp` (`Grid: (80, 10)`, `Block: 256`)
// Skips CPU-assigned slots (`sel_ids10_gpu[slot] < 0`) with zero PCIe reads!
extern "C" __global__ __launch_bounds__(256, 4) void q38_moe_decode_i8g32_z24_up(
    const uint4* gate_w,
    const unsigned* glo,
    const unsigned* ghi,
    const uint4* up_w,
    const unsigned* ulo,
    const unsigned* uhi,
    unsigned bases,
    const uint4* x_i8_16,        // [160] uint4 (`2560` i8)
    const float* x_sc,           // [80]
    const int32_t* x_sum,        // [80]
    const int32_t* sel_ids10_gpu,// [10] (`-1` = computed on CPU!)
    float* y_act10_f32) {        // [10, 640]
    q38_gdn_wy::pdl_wait();
    const int slot = blockIdx.y;
    const int ex = sel_ids10_gpu[slot];
    if (ex < 0 || ex >= q38_gdn_wy::kExp) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int warp = threadIdx.x >> 5;   // 0..7 (`8` rows/CTA)
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp; // 0..639
    constexpr int groups32 = leansonic::verified::kQ38DGroups32_1481;

    const Z24ExpertProj gp0 = resolve_z24_expert_proj(gate_w, glo, ghi, ex, q38_gdn_wy::kMoeFf, row);
    const Z24ExpertProj up0 = resolve_z24_expert_proj(up_w, ulo, uhi, ex, q38_gdn_wy::kMoeFf, row);
    const uint32_t g_sc_b = bases & 0xFFu, g_bi_b = (bases >> 8) & 0xFFu;
    const uint32_t u_sc_b = (bases >> 16) & 0xFFu, u_bi_b = (bases >> 24) & 0xFFu;
    const size_t g_rbase = gp0.row_offset * groups32;
    const size_t u_rbase = up0.row_offset * groups32;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    #pragma unroll
    for (int g_base = 0; g_base < 80; g_base += 32) {
        const int g = g_base + lane;
        int dg = 0, du = 0;
        float gsc = 0.0f, gbi = 0.0f, usc = 0.0f, ubi = 0.0f, sa = 0.0f, sum_f = 0.0f;
        if (g < 80) {
            const uint4 a_lo = x_i8_16[g * 2 + 0];
            const uint4 a_hi = x_i8_16[g * 2 + 1];
            const size_t gi_g = g_rbase + static_cast<size_t>(g);
            const size_t gi_u = u_rbase + static_cast<size_t>(g);
            dg = q38_gdn_wy::dp4a_z24_g32(gp0.w[gi_g], a_lo, a_hi);
            du = q38_gdn_wy::dp4a_z24_g32(up0.w[gi_u], a_lo, a_hi);
            q38_gdn_wy::decode_z24_g32_sc_bi(gp0, gi_g, g_sc_b, g_bi_b, gsc, gbi);
            q38_gdn_wy::decode_z24_g32_sc_bi(up0, gi_u, u_sc_b, u_bi_b, usc, ubi);
            sa = x_sc[g];
            sum_f = static_cast<float>(x_sum[g]);
        }
        const int cnt = ((80 - g_base) < 32) ? (80 - g_base) : 32;
        const float dg_f = static_cast<float>(dg);
        const float du_f = static_cast<float>(du);
        const float g_sw_sa = __fmul_rn(gsc, sa);
        const float g_bw_sa = __fmul_rn(gbi, sa);
        const float u_sw_sa = __fmul_rn(usc, sa);
        const float u_bw_sa = __fmul_rn(ubi, sa);
        for (int l = 0; l < cnt; ++l) {
            const float l_dg = __shfl_sync(0xFFFFFFFFu, dg_f, l);
            const float l_du = __shfl_sync(0xFFFFFFFFu, du_f, l);
            const float l_sum = __shfl_sync(0xFFFFFFFFu, sum_f, l);
            const float l_gsw = __shfl_sync(0xFFFFFFFFu, g_sw_sa, l);
            const float l_gbw = __shfl_sync(0xFFFFFFFFu, g_bw_sa, l);
            const float l_usw = __shfl_sync(0xFFFFFFFFu, u_sw_sa, l);
            const float l_ubw = __shfl_sync(0xFFFFFFFFu, u_bw_sa, l);
            if (lane == 0) {
                g_acc = fmaf(l_sum, l_gbw, fmaf(l_dg, l_gsw, g_acc));
                u_acc = fmaf(l_sum, l_ubw, fmaf(l_du, l_usw, u_acc));
            }
        }
    }
    if (lane == 0) {
        y_act10_f32[slot * 640 + row] = __fmul_rn(q38_gdn_wy::silu_0ulp_dev(g_acc), u_acc);
    }
    q38_gdn_wy::pdl_trigger();
}

// 43. B=1 Group-32 INT8 quantizer for GPU-computed `y_act10_f32` (`Grid: (10, 1)`, `Block: 256`)
extern "C" __global__ __launch_bounds__(256, 4) void q38_quantize_act10_g32_i8(
    const float* act10_f32,      // [10, 640]
    const int32_t* sel_ids10_gpu,// [10]
    int8_t* out_i8,              // [10, 640]
    float* out_sc,               // [10, 20]
    int32_t* out_sum) {          // [10, 20]
    q38_gdn_wy::pdl_wait();
    const int slot = blockIdx.x;
    if (sel_ids10_gpu[slot] < 0) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int g = warp; g < 20; g += 8) {
        const size_t base = static_cast<size_t>(slot) * 640u + static_cast<size_t>(g) * 32u;
        const float x = act10_f32[base + static_cast<size_t>(lane)];
        float amax = fabsf(x);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float sa = __fmul_rn(amax, 1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? __fmul_rn(127.0f, q38_gdn_wy::rcp_0ulp_dev(amax)) : 0.0f;
        int q = __float2int_rn(__fmul_rn(x, inv));
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        out_i8[base + static_cast<size_t>(lane)] = static_cast<int8_t>(q);
        int sum_a = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
        }
        if (lane == 0) {
            const size_t gi = static_cast<size_t>(slot) * 20u + static_cast<size_t>(g);
            out_sc[gi] = sa;
            out_sum[gi] = sum_a;
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 44. B=1 5-Way `0-ULP` `dp4a` Z24 MoE Down -> `dpart10[slot, 2560]` FP16 (`Grid: (320, 10)`, `Block: 256`)
extern "C" __global__ __launch_bounds__(256, 4) void q38_moe_decode_i8g32_z24_down(
    const uint4* down_w,
    const unsigned* dlo,
    const unsigned* dhi,
    unsigned bases,
    const uint4* act10_i8_16,    // [10, 40] uint4 (`640` i8/slot)
    const float* act10_sc,       // [10, 20]
    const int32_t* act10_sum,    // [10, 20]
    const int32_t* sel_ids10_gpu,// [10] (`-1` = computed on CPU!)
    const float* route_wts11,    // [11]
    uint16_t* y_dpart10_f16) {   // [10, 2560]
    q38_gdn_wy::pdl_wait();
    const int slot = blockIdx.y;
    const int ex = sel_ids10_gpu[slot];
    if (ex < 0 || ex >= q38_gdn_wy::kExp) {
        q38_gdn_wy::pdl_trigger();
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp; // 0..2559
    constexpr int groups32 = leansonic::verified::kQ38MoeGroups32_1481;

    const Z24ExpertProj dp0 = resolve_z24_expert_proj(down_w, dlo, dhi, ex, q38_gdn_wy::kD, row);
    const uint32_t sc_b = bases & 0xFFu, bi_b = (bases >> 8) & 0xFFu;
    const size_t rbase = dp0.row_offset * groups32;

    int dd = 0;
    float sc = 0.0f, bi = 0.0f, sa = 0.0f, sum_f = 0.0f;
    if (lane < 20) {
        const size_t a_off = static_cast<size_t>(slot) * 40u + static_cast<size_t>(lane) * 2u;
        dd = q38_gdn_wy::dp4a_z24_g32(dp0.w[rbase + static_cast<size_t>(lane)], act10_i8_16[a_off], act10_i8_16[a_off + 1u]);
        q38_gdn_wy::decode_z24_g32_sc_bi(dp0, rbase + static_cast<size_t>(lane), sc_b, bi_b, sc, bi);
        const size_t gi = static_cast<size_t>(slot) * 20u + static_cast<size_t>(lane);
        sa = act10_sc[gi];
        sum_f = static_cast<float>(act10_sum[gi]);
    }
    const float dd_f = static_cast<float>(dd);
    const float sw_sa = __fmul_rn(sc, sa);
    const float bw_sa = __fmul_rn(bi, sa);
    float acc = 0.0f;
    #pragma unroll
    for (int l = 0; l < 20; ++l) {
        const float l_dd = __shfl_sync(0xFFFFFFFFu, dd_f, l);
        const float l_sum = __shfl_sync(0xFFFFFFFFu, sum_f, l);
        const float l_sw = __shfl_sync(0xFFFFFFFFu, sw_sa, l);
        const float l_bw = __shfl_sync(0xFFFFFFFFu, bw_sa, l);
        if (lane == 0) {
            acc = fmaf(l_sum, l_bw, fmaf(l_dd, l_sw, acc));
        }
    }
    if (lane == 0) {
        const float w_rt = route_wts11[slot];
        y_dpart10_f16[static_cast<size_t>(slot) * 2560u + static_cast<size_t>(row)] =
            static_cast<uint16_t>(q38_gdn_wy::pack_f16x2(__fmul_rn(acc, w_rt), 0.0f) & 0xFFFFu);
    }
    q38_gdn_wy::pdl_trigger();
}

// 45. B=1 Shared-Expert SwiGLU + Scalar Gate Sigmoid -> FP32 (`Grid: (3, 1)`, `Block: 256`)
extern "C" __global__ __launch_bounds__(256) void q38_moe_sh_swiglu_f32(
    const float* sh_gu_out,      // [1281] (`gate[640], up[640], sg[1]`)
    float* sh_act_f32,           // [640]
    float* sel_wts11) {          // [11] (writes slot 10)
    const int idx = blockIdx.x * 256 + threadIdx.x;
    q38_gdn_wy::pdl_wait();
    if (idx < q38_gdn_wy::kMoeFf) {
        sh_act_f32[idx] = q38_gdn_wy::ptx_silu(sh_gu_out[idx]) * sh_gu_out[q38_gdn_wy::kMoeFf + idx];
        if (idx == 0) {
            sel_wts11[10] = q38_gdn_wy::ptx_sigmoid(sh_gu_out[2 * q38_gdn_wy::kMoeFf]);
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// =============================================================================
// Issue #318: GeForce Full-Rate `mxf8f6f4` Unit-Scale `0x7F` Dense Prefill
// Bypasses the consumer GeForce `sm_120a` `0.5x` Plain-FP8 / INT8 throttle by
// driving `kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`
// with unit `UE8M0` scale `0x7F7F7F7Fu` (`2^0 = 1.0`, proved in `Qwen38PrefillTc.lean`).
// =============================================================================
namespace q38_gdn_wy {

__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v0), "f"(v1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v2), "f"(v3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    (void)v0; (void)v1; (void)v2; (void)v3;
    __trap();
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t ue8m0_from_amax(float amax, float& inv_out) {
    if (!(amax > 1e-30f)) {
        inv_out = 0.0f;
        return 127u;
    }
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw);
    uint32_t exp8 = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp8 < 253u) {
        exp8 += 1u;
    }
    if (exp8 < 1u) {
        exp8 = 1u;
    } else if (exp8 > 253u) {
        exp8 = 253u;
    }
    inv_out = __uint_as_float((254u - exp8) << 23);
    return exp8;
}

template <int KBID>
__device__ __forceinline__ void mma_mxfp8_ue8m0_m16n8k32_acc(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr unsigned short kBid = static_cast<unsigned short>(KBID + leansonic::verified::kQ38Mxfp8ScaleBidBase1481);
    constexpr unsigned short kTid = static_cast<unsigned short>(leansonic::verified::kQ38Mxfp8ScaleTid1481);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb), "h"(kBid), "h"(kTid));
#else
    (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

} // namespace q38_gdn_wy

// 46. Group-64 Symmetric `E4M3` Activation Quantizer (`Block 256` = `16` Group-64s/CTA)
extern "C" __global__ __launch_bounds__(256) void q38_prefill_quant_e4m3(
    const float4* x_f32,
    const uint2* x_f16,
    int32_t groups64,
    int32_t k_groups64,
    int32_t sc_stride,
    uint32_t* out_e4m3_u32,
    float* out_sc) {
    const int grp = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int sub = threadIdx.x & 15;
    q38_gdn_wy::pdl_wait();
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (grp < groups64) {
        const size_t idx = static_cast<size_t>(grp) * 16u + static_cast<size_t>(sub);
        if (x_f32 != nullptr) {
            v = x_f32[idx];
        } else {
            uint2 u = x_f16[idx];
            float2 lo = q38_gdn_wy::unpack_f16x2(u.x);
            float2 hi = q38_gdn_wy::unpack_f16x2(u.y);
            v = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    float inv = 0.0f;
    const uint32_t sx_u8 = q38_gdn_wy::ue8m0_from_amax(amax, inv);
    const uint32_t sx_hi = __shfl_xor_sync(0xFFFFFFFFu, sx_u8, 8);
    const uint32_t pk = q38_gdn_wy::pack_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);

    if (grp < groups64) {
        const size_t idx = static_cast<size_t>(grp) * 16u + static_cast<size_t>(sub);
        out_e4m3_u32[idx] = pk;
        if (sub == 0) {
            const int t = grp / k_groups64;
            const int g64 = grp - t * k_groups64;
            reinterpret_cast<uint32_t*>(out_sc)[static_cast<size_t>(g64) * static_cast<size_t>(sc_stride) + static_cast<size_t>(t)] =
                sx_u8 | (sx_hi << 8);
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 47. Group-64 Symmetric `E4M3` Q4/Q8 Weight Unpacker (`Block 256` = `16` Group-64s/CTA)
extern "C" __global__ __launch_bounds__(256) void q38_prefill_unpack_w_e4m3(
    const uint32_t* __restrict__ w_src,
    const uint32_t* __restrict__ sc_bf16,
    const uint32_t* __restrict__ bi_bf16,
    int32_t groups64,
    int32_t k_groups64,
    int32_t w_sc_stride,
    uint32_t* w_e4m3_u32,
    float* w_sc) {
    const int grp64 = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int sub16 = threadIdx.x & 15;
    const int g_sub = sub16 >> 3;  // 0..1
    const int sub8 = sub16 & 7;    // 0..7 (`4` weights per thread)
    q38_gdn_wy::pdl_wait();

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (grp64 < groups64) {
        const size_t grp32 = static_cast<size_t>(grp64) * 2u + static_cast<size_t>(g_sub);
        if (bi_bf16 != nullptr) {
            const uint32_t word = q38_gdn_wy::ld_cs_u32(w_src + grp32 * 4u + static_cast<size_t>(sub8 >> 1));
            const uint32_t nib4 = (word >> ((sub8 & 1) * 16)) & 0xFFFFu;
            const uint32_t sc_pair = q38_gdn_wy::ld_cs_u32(sc_bf16 + (grp32 >> 1));
            const uint32_t bi_pair = q38_gdn_wy::ld_cs_u32(bi_bf16 + (grp32 >> 1));
            const float sc = q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>((sc_pair >> ((grp32 & 1u) * 16u)) & 0xFFFFu));
            const float bi = q38_gdn_wy::bf16_to_f32(static_cast<uint16_t>((bi_pair >> ((grp32 & 1u) * 16u)) & 0xFFFFu));
            v.x = fmaf(static_cast<float>(nib4 & 0xFu), sc, bi);
            v.y = fmaf(static_cast<float>((nib4 >> 4) & 0xFu), sc, bi);
            v.z = fmaf(static_cast<float>((nib4 >> 8) & 0xFu), sc, bi);
            v.w = fmaf(static_cast<float>((nib4 >> 12) & 0xFu), sc, bi);
        } else {
            const uint32_t word = q38_gdn_wy::ld_cs_u32(w_src + grp32 * 8u + static_cast<size_t>(sub8));
            const uint16_t sc16 = static_cast<uint16_t>(
                (q38_gdn_wy::ld_cs_u32(sc_bf16 + (grp32 >> 1)) >> ((grp32 & 1u) * 16u)) & 0xFFFFu);
            v = q38_scaled_q8_word(word, sc16);
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    float inv = 0.0f;
    const uint32_t sw_u8 = q38_gdn_wy::ue8m0_from_amax(amax, inv);
    const uint32_t sw_hi = __shfl_xor_sync(0xFFFFFFFFu, sw_u8, 8);
    const uint32_t pk = q38_gdn_wy::pack_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);

    if (grp64 < groups64) {
        const size_t idx = static_cast<size_t>(grp64) * 16u + static_cast<size_t>(sub16);
        w_e4m3_u32[idx] = pk;
        if (sub16 == 0) {
            const int n = grp64 / k_groups64;
            const int g64 = grp64 - n * k_groups64;
            reinterpret_cast<uint32_t*>(w_sc)[static_cast<size_t>(g64) * static_cast<size_t>(w_sc_stride) + static_cast<size_t>(n)] =
                sw_u8 | (sw_hi << 8);
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// 48. Full-Rate GeForce `mxf8f6f4` Unit-Scale `0x7F` Dense GEMM (`128x128`, `Block 512`, `3` stages = `52,224 B` SMEM)
extern "C" __global__ __launch_bounds__(512, 1) void q38_prefill_mxfp8_gemm_128(
    const uint8_t* x_e4m3,
    const float* x_sc,
    const uint8_t* w_e4m3,
    const float* w_sc,
    float* y,
    float* y_inj,
    int tokens,
    int rows,
    int depth,
    int stride,
    int silu_quarter,
    int x_sc_stride,
    int w_sc_stride) {
    extern __shared__ q38_gdn_wy::PackedI8Tile128 smem_fp8_tiles[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int ar = lane >> 2;
    const int kp = lane & 3;
    const int n_stages = (depth + 63) >> 6;
    int tile_x = static_cast<int>(blockIdx.x);
    int tile_y = static_cast<int>(blockIdx.y);
    if (gridDim.x >= 64 && gridDim.y >= 16) {
        const int gx = static_cast<int>(gridDim.x);
        const int gy = static_cast<int>(gridDim.y);
        const int linear = tile_y * gx + tile_x;
        const int panel_sz = 8 * gy;
        const int panel = linear / panel_sz;
        const int rem = linear - panel * panel_sz;
        const int rem_x = gx - panel * 8;
        const int w_p = (rem_x < 8) ? rem_x : 8;
        tile_x = panel * 8 + (rem % w_p);
        tile_y = rem / w_p;
    }

    float acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_i8_128(
        smem_fp8_tiles[0], x_e4m3, x_sc, w_e4m3, w_sc, 0, depth, rows, tokens, x_sc_stride, w_sc_stride, tile_x, tile_y);
    if (n_stages > 1) {
        q38_gdn_wy::stage_i8_128(
            smem_fp8_tiles[1], x_e4m3, x_sc, w_e4m3, w_sc, 64, depth, rows, tokens, x_sc_stride, w_sc_stride, tile_x, tile_y);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
        asm volatile("cp.async.wait_all;" ::: "memory");
    }
    __syncthreads();

    for (int s = 0; s < n_stages; ++s) {
        const int slot = s % 3;
        if (s + 2 < n_stages) {
            q38_gdn_wy::stage_i8_128(
                smem_fp8_tiles[(s + 2) % 3], x_e4m3, x_sc, w_e4m3, w_sc,
                (s + 2) * 64, depth, rows, tokens, x_sc_stride, w_sc_stride, tile_x, tile_y);
        }

        const int sfa_row = ((lane & 1) << 3) | ar;
        unsigned sfa[2];
        sfa[0] = __float_as_uint(smem_fp8_tiles[slot].a_sc[warp_m * 32 + sfa_row]);
        sfa[1] = __float_as_uint(smem_fp8_tiles[slot].a_sc[warp_m * 32 + 16 + sfa_row]);
        unsigned sfb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sfb[j] = __float_as_uint(smem_fp8_tiles[slot].b_sc[warp_n * 32 + j * 8 + ar]);
        }
        {
            unsigned a0[2][4], b0[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_fp8_tiles[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a0[i][0]), "=r"(a0[i][1]), "=r"(a0[i][2]), "=r"(a0[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_fp8_tiles[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0[j][0]), "=r"(b0[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_mxfp8_ue8m0_m16n8k32_acc<0>(
                        acc[i][j], a0[i], b0[j][0], b0[j][1], sfa[i], sfb[j]);
                }
            }
        }
        if (s * 64 + 32 < depth) {
            unsigned a1[2][4], b1[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, 16 + (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_fp8_tiles[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a1[i][0]), "=r"(a1[i][1]), "=r"(a1[i][2]), "=r"(a1[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, 16 + ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&smem_fp8_tiles[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b1[j][0]), "=r"(b1[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_mxfp8_ue8m0_m16n8k32_acc<1>(
                        acc[i][j], a1[i], b1[j][0], b1[j][1], sfa[i], sfb[j]);
                }
            }
        }
        if (s + 2 < n_stages) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else if (s + 1 < n_stages) {
            asm volatile("cp.async.wait_all;" ::: "memory");
        }
        __syncthreads();
    }

    const bool can_vec2 = (y_inj == nullptr) && ((stride & 1) == 0);
    if (can_vec2 && !silu_quarter && ((stride & 3) == 0) && (tile_x * 128 + 128 <= rows)) {
        float* smem_ep = reinterpret_cast<float*>(&smem_fp8_tiles[0]);
        const int col_base = tile_x * 128 + lane * 4;
        #pragma unroll
        for (int half_m = 0; half_m < 2; ++half_m) {
            if ((warp_m >> 1) == half_m) {
                const int r_loc_base = (warp_m & 1) * 32;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c_ep = warp_n * 32 + j * 8 + kp * 2;
                        #pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r_ep = r_loc_base + i * 16 + ar + r_sub * 8;
                            *reinterpret_cast<float2*>(&smem_ep[r_ep * 132 + c_ep]) =
                                make_float2(acc[i][j][r_sub * 2 + 0], acc[i][j][r_sub * 2 + 1]);
                        }
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r_ep = it * 16 + warp;
                const int t = tile_y * 128 + half_m * 64 + r_ep;
                if (t < tokens) {
                    const float4 v = *reinterpret_cast<const float4*>(&smem_ep[r_ep * 132 + lane * 4]);
                    asm volatile(
                        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                        :: "l"(y + static_cast<size_t>(t) * stride + col_base),
                           "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                        : "memory");
                }
            }
            if (half_m == 0) {
                __syncthreads();
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n0 = tile_x * 128 + warp_n * 32 + j * 8 + kp * 2;
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    const int t = tile_y * 128 + warp_m * 32 + i * 16 + ar + r_sub * 8;
                    if (t < tokens) {
                        float v0 = acc[i][j][r_sub * 2 + 0];
                        float v1 = acc[i][j][r_sub * 2 + 1];
                        if (can_vec2 && n0 + 1 < rows) {
                            if (silu_quarter) {
                                v0 = q38_gdn_wy::ptx_silu(v0 * 0.25f);
                                v1 = q38_gdn_wy::ptx_silu(v1 * 0.25f);
                            }
                            *reinterpret_cast<float2*>(y + static_cast<size_t>(t) * stride + n0) =
                                make_float2(v0, v1);
                        } else {
                            #pragma unroll
                            for (int c_sub = 0; c_sub < 2; ++c_sub) {
                                const int n = n0 + c_sub;
                                if (n < rows) {
                                    const float val = (c_sub == 0) ? v0 : v1;
                                    if (y_inj != nullptr && n >= 320) {
                                        y_inj[static_cast<size_t>(t) * 4u + (n - 320)] = val;
                                    } else {
                                        y[static_cast<size_t>(t) * stride + n] =
                                            silu_quarter ? q38_gdn_wy::ptx_silu(val * 0.25f) : val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}


// 49. Full-Rate GeForce `mxf8f6f4` Unit-Scale `0x7F` Dense GEMM (`64x128`, `Block 256`, `2` CTAs/SM)
extern "C" __global__ __launch_bounds__(256, 2) void q38_prefill_mxfp8_gemm_64x128(
    const uint8_t* x_e4m3,
    const float* x_sc,
    const uint8_t* w_e4m3,
    const float* w_sc,
    float* y,
    float* y_inj,
    int tokens,
    int rows,
    int depth,
    int stride,
    int silu_quarter,
    int x_sc_stride,
    int w_sc_stride) {
    __shared__ q38_gdn_wy::PackedI8Tile64x128 tile[2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int ar = lane >> 2;
    const int kp = lane & 3;

    float acc[2][4][4] = {};
    q38_gdn_wy::pdl_wait();
    q38_gdn_wy::stage_i8_64x128(
        tile[0], x_e4m3, x_sc, w_e4m3, w_sc, 0, depth, rows, tokens, x_sc_stride, w_sc_stride);

    for (int k = 0; k < depth; k += 64) {
        const int slot = (k >> 6) & 1;
        q38_gdn_wy::stage_i8_64x128(
            tile[slot ^ 1], x_e4m3, x_sc, w_e4m3, w_sc, k + 64, depth, rows, tokens, x_sc_stride, w_sc_stride);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        const int sfa_row = ((lane & 1) << 3) | ar;
        unsigned sfa[2];
        sfa[0] = __float_as_uint(tile[slot].a_sc[warp_m * 32 + sfa_row]);
        sfa[1] = __float_as_uint(tile[slot].a_sc[warp_m * 32 + 16 + sfa_row]);
        unsigned sfb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sfb[j] = __float_as_uint(tile[slot].b_sc[warp_n * 32 + j * 8 + ar]);
        }
        {
            unsigned a0[2][4], b0[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a0[i][0]), "=r"(a0[i][1]), "=r"(a0[i][2]), "=r"(a0[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0[j][0]), "=r"(b0[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_mxfp8_ue8m0_m16n8k32_acc<0>(
                        acc[i][j], a0[i], b0[j][0], b0[j][1], sfa[i], sfb[j]);
                }
            }
        }
        if (k + 32 < depth) {
            unsigned a1[2][4], b1[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ra = warp_m * 32 + i * 16 + (lane & 15);
                const int oa = q38_gdn_wy::swz32_u16(ra, 16 + (lane >> 4) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].a[ra][oa]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(a1[i][0]), "=r"(a1[i][1]), "=r"(a1[i][2]), "=r"(a1[i][3])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rb = warp_n * 32 + j * 8 + (lane & 7);
                const int ob = q38_gdn_wy::swz32_u16(rb, 16 + ((lane >> 3) & 1) * 8);
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[slot].b[rb][ob]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b1[j][0]), "=r"(b1[j][1])
                    : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q38_gdn_wy::mma_mxfp8_ue8m0_m16n8k32_acc<1>(
                        acc[i][j], a1[i], b1[j][0], b1[j][1], sfa[i], sfb[j]);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    const bool can_vec2 = (y_inj == nullptr) && ((stride & 1) == 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n0 = blockIdx.x * 128 + warp_n * 32 + j * 8 + kp * 2;
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                const int t = blockIdx.y * 64 + warp_m * 32 + i * 16 + ar + r_sub * 8;
                if (t < tokens) {
                    float v0 = acc[i][j][r_sub * 2 + 0];
                    float v1 = acc[i][j][r_sub * 2 + 1];
                    if (can_vec2 && n0 + 1 < rows) {
                        if (silu_quarter) {
                            v0 = q38_gdn_wy::ptx_silu(v0 * 0.25f);
                            v1 = q38_gdn_wy::ptx_silu(v1 * 0.25f);
                        }
                        *reinterpret_cast<float2*>(y + static_cast<size_t>(t) * stride + n0) =
                            make_float2(v0, v1);
                    } else {
                        #pragma unroll
                        for (int c_sub = 0; c_sub < 2; ++c_sub) {
                            const int n = n0 + c_sub;
                            if (n < rows) {
                                const float val = (c_sub == 0) ? v0 : v1;
                                if (y_inj != nullptr && n >= 320) {
                                    y_inj[static_cast<size_t>(t) * 4u + (n - 320)] = val;
                                } else {
                                    y[static_cast<size_t>(t) * stride + n] =
                                        silu_quarter ? q38_gdn_wy::ptx_silu(val * 0.25f) : val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    q38_gdn_wy::pdl_trigger();
}

// ----------------------------------------------------------------------------
// Issue `#1713`: Batched Multi-Slot (`M = 2..16`) `0-ULP` Register-Cached GDN Step
// (`Grid (48, M)`, `Block 512`, `__launch_bounds__(512, 2)`).
// Collapses `16 * 36 = 576` serial `48`-CTA launches into `36` `768`-CTA full-SM sweeps!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 2) void q38_gdn_recurrent_step_r32_multislot_1713(
    const float* qkv_conv_batch,              // [M, 10240]
    const float* gdn_in_batch,                // [M, 16480] (`zba` at `+ 10240`)
    const float* __restrict__ a_log,          // [48]
    const float* __restrict__ dt_bias,        // [48]
    const float* __restrict__ norm_w,         // [128]
    int32_t use_sigmoid_gate,
    const int32_t* __restrict__ active_slots, // [M]
    uint64_t* const __restrict__ layer_state_ptrs, // [16] (`float*` per slot)
    float* gdn_out_batch) {                   // [M, 6144]
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_part[4][129];
    __shared__ float smem_q_red[4];
    __shared__ float smem_k_red[4];
    __shared__ float smem_gate[2];

    const int vh = blockIdx.x;
    const int r = blockIdx.y;
    const int kh = vh / 3;
    const int tid = threadIdx.x;
    const int ty = tid >> 7;
    const int dv = tid & 127;
    const int warp_in_stripe = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int dk_base = ty * 32;

    q38_gdn_wy::pdl_wait();
    const int slot = active_slots[r];
    float* state_f32 = reinterpret_cast<float*>(layer_state_ptrs[slot]);
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;
    const float* qkv_conv = qkv_conv_batch + static_cast<size_t>(r) * 10240u;
    const float* zba_buf = gdn_in_batch + static_cast<size_t>(r) * 16480u + 10240u;
    float* gdn_out = gdn_out_batch + static_cast<size_t>(r) * 6144u;

    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = S_vh[(dk_base + i) * 128 + dv];
    }

    if (ty == 0) {
        float qv = qkv_conv[kh * 128 + dv];
        float kv = qkv_conv[2048 + kh * 128 + dv];
        float q_sq = q38_gdn_wy::warp_sum(qv * qv);
        float k_sq = q38_gdn_wy::warp_sum(kv * kv);
        if (lane == 0) {
            smem_q_red[warp_in_stripe] = q_sq;
            smem_k_red[warp_in_stripe] = k_sq;
        }
        smem_q[dv] = qv;
        smem_k[dv] = kv;
        if (dv == 0) {
            float b_raw = zba_buf[6144 + vh];
            float a_raw = zba_buf[6192 + vh];
            float g = -q38_gdn_wy::ptx_exp(a_log[vh]) * q38_gdn_wy::ptx_softplus(a_raw + dt_bias[vh]);
            smem_gate[0] = q38_gdn_wy::ptx_exp(g);
            smem_gate[1] = q38_gdn_wy::ptx_sigmoid(b_raw);
        }
    }
    __syncthreads();

    if (ty == 0) {
        float q_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
        float k_tot = smem_k_red[0] + smem_k_red[1] + smem_k_red[2] + smem_k_red[3];
        float q_inv = q38_gdn_wy::ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
        float k_inv = q38_gdn_wy::ptx_rsqrt(k_tot + 1e-6f);
        smem_q[dv] *= q_inv;
        smem_k[dv] *= k_inv;
    }
    __syncthreads();

    const float decay = smem_gate[0];
    const float beta = smem_gate[1];

    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        kv_p += (s_reg[i] * decay) * smem_k[dk_base + i];
    }
    smem_part[ty][dv] = kv_p;
    __syncthreads();

    const float kv_mem = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
    const float v_val = qkv_conv[4096 + vh * 128 + dv];
    const float delta = (v_val - kv_mem) * beta;

    float out_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float s_new = q38_gdn_wy::gdn_update_value(s_reg[i], decay, smem_k[dk_base + i], delta);
        S_vh[(dk_base + i) * 128 + dv] = s_new;
        out_p += s_new * smem_q[dk_base + i];
    }
    __syncthreads();
    smem_part[ty][dv] = out_p;
    __syncthreads();

    if (ty == 0) {
        float out_v = (smem_part[0][dv] + smem_part[1][dv]) + (smem_part[2][dv] + smem_part[3][dv]);
        float o_sq = q38_gdn_wy::warp_sum(out_v * out_v);
        if (lane == 0) smem_q_red[warp_in_stripe] = o_sq;
        smem_q[dv] = out_v;
    }
    __syncthreads();

    if (ty == 0) {
        float o_tot = smem_q_red[0] + smem_q_red[1] + smem_q_red[2] + smem_q_red[3];
        float inv_rms = q38_gdn_wy::ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
        float z_val = zba_buf[vh * 128 + dv];
        float gate_act = use_sigmoid_gate ? q38_gdn_wy::ptx_sigmoid(z_val) : q38_gdn_wy::ptx_silu(z_val);
        gdn_out[vh * 128 + dv] = smem_q[dv] * inv_rms * norm_w[dv] * gate_act;
    }
    q38_gdn_wy::pdl_trigger();
}
