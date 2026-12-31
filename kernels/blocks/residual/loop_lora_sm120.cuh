#pragma once
// LeanSonic Qwen3.8-Flash-Next Modular Looped Adapter kernels (v2.1.0, Issue #399).
// Clean-room FP32 CUDA kernels for gated_workspace HCWorkspaceEntry, HCCrossPassMixer,
// and pass-conditioned rank-16 LoRAs. Supports arbitrary batch B >= 1, STACK: 0.
#ifndef __CUDACC_RTC__
#include "include/leansonic_verified.cuh"
#endif

extern "C" __global__ void q38_loop_grouped_rmsnorm_entry_f32(
    const float* __restrict__ anchor,  // [B, 10240]
    const float* __restrict__ m_prev,  // [B, 10240]
    const float* __restrict__ norm_s,  // [10240]
    const float* __restrict__ norm_a,  // [10240]
    float* __restrict__ cat_out,       // [B, 20480] = [ns, na]
    float* __restrict__ s_hat_out      // [B, 10240] = ns * rms_a
) {
    const int stream_id = static_cast<int>(blockIdx.x); // 0..3
    const int row = static_cast<int>(blockIdx.y);       // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int base_off = row * 10240 + stream_id * 2560;
    const int w_off = stream_id * 2560;

    float sum_s = 0.0f;
    float sum_a = 0.0f;
    for (int i = tid; i < 640; i += 256) {
        float4 vs = reinterpret_cast<const float4*>(m_prev + base_off)[i];
        float4 va = reinterpret_cast<const float4*>(anchor + base_off)[i];
        sum_s += vs.x * vs.x + vs.y * vs.y + vs.z * vs.z + vs.w * vs.w;
        sum_a += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_s += __shfl_down_sync(0xffffffffu, sum_s, off);
        sum_a += __shfl_down_sync(0xffffffffu, sum_a, off);
    }

    __shared__ float sm_s[8];
    __shared__ float sm_a[8];
    if (lane == 0) {
        sm_s[warp] = sum_s;
        sm_a[warp] = sum_a;
    }
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 8) ? sm_s[lane] : 0.0f;
        float ba = (lane < 8) ? sm_a[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bs += __shfl_down_sync(0xffffffffu, bs, off);
            ba += __shfl_down_sync(0xffffffffu, ba, off);
        }
        if (lane == 0) {
            float inv_s = rsqrtf(bs * (1.0f / 2560.0f) + 1e-6f);
            float rms_a = sqrtf(ba * (1.0f / 2560.0f) + 1e-6f);
            sm_s[0] = inv_s;
            sm_a[0] = rms_a;
            sm_a[1] = 1.0f / rms_a;
        }
    }
    __syncthreads();

    const float inv_s = sm_s[0];
    const float rms_a = sm_a[0];
    const float inv_a = sm_a[1];

    float4* dst_ns = reinterpret_cast<float4*>(cat_out + row * 20480 + stream_id * 2560);
    float4* dst_na = reinterpret_cast<float4*>(cat_out + row * 20480 + 10240 + stream_id * 2560);
    float4* dst_sh = reinterpret_cast<float4*>(s_hat_out + base_off);
    const float4* src_s = reinterpret_cast<const float4*>(m_prev + base_off);
    const float4* src_a = reinterpret_cast<const float4*>(anchor + base_off);
    const float4* w_s = reinterpret_cast<const float4*>(norm_s + w_off);
    const float4* w_a = reinterpret_cast<const float4*>(norm_a + w_off);

    for (int i = tid; i < 640; i += 256) {
        float4 vs = src_s[i];
        float4 va = src_a[i];
        float4 ws = w_s[i];
        float4 wa = w_a[i];
        float4 ns = make_float4(
            vs.x * inv_s * ws.x,
            vs.y * inv_s * ws.y,
            vs.z * inv_s * ws.z,
            vs.w * inv_s * ws.w
        );
        float4 na = make_float4(
            va.x * inv_a * wa.x,
            va.y * inv_a * wa.y,
            va.z * inv_a * wa.z,
            va.w * inv_a * wa.w
        );
        float4 sh = make_float4(
            ns.x * rms_a,
            ns.y * rms_a,
            ns.z * rms_a,
            ns.w * rms_a
        );
        dst_ns[i] = ns;
        dst_na[i] = na;
        dst_sh[i] = sh;
    }
}

extern "C" __global__ void q38_loop_grouped_rmsnorm_f32(
    const float* __restrict__ m_prev,  // [B, 10240]
    const float* __restrict__ norm_w,  // [10240]
    float* __restrict__ u_out          // [B, 10240]
) {
    const int stream_id = static_cast<int>(blockIdx.x); // 0..3
    const int row = static_cast<int>(blockIdx.y);       // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int base_off = row * 10240 + stream_id * 2560;
    const int w_off = stream_id * 2560;

    float sum_s = 0.0f;
    const float4* src = reinterpret_cast<const float4*>(m_prev + base_off);
    for (int i = tid; i < 640; i += 256) {
        float4 v = src[i];
        sum_s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_s += __shfl_down_sync(0xffffffffu, sum_s, off);
    }

    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum_s;
    __syncthreads();

    if (warp == 0) {
        float b = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            b += __shfl_down_sync(0xffffffffu, b, off);
        }
        if (lane == 0) {
            sm[0] = rsqrtf(b * (1.0f / 2560.0f) + 1e-6f);
        }
    }
    __syncthreads();

    const float inv = sm[0];
    const float4* nw = reinterpret_cast<const float4*>(norm_w + w_off);
    float4* dst = reinterpret_cast<float4*>(u_out + base_off);
    for (int i = tid; i < 640; i += 256) {
        float4 v = src[i];
        float4 w = nw[i];
        dst[i] = make_float4(
            v.x * inv * w.x,
            v.y * inv * w.y,
            v.z * inv * w.z,
            v.w * inv * w.w
        );
    }
}

extern "C" __global__ void q38_loop_lowrank_a_f32(
    const float* __restrict__ x,       // [B, in_stride]
    const float* __restrict__ mat_a,   // [rank, in_dim]
    float* __restrict__ mid_out,       // [B, rank]
    int in_dim,                        // multiple of 4
    int in_stride,
    int rank
) {
    const int r = static_cast<int>(blockIdx.x);   // 0..rank-1
    const int row = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int n4 = in_dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * in_stride);
    const float4* a4 = reinterpret_cast<const float4*>(mat_a + static_cast<size_t>(r) * in_dim);

    float acc = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = x4[i];
        float4 av = a4[i];
        acc += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }

    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float b = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            b += __shfl_down_sync(0xffffffffu, b, off);
        }
        if (lane == 0) {
            mid_out[static_cast<size_t>(row) * rank + r] = b;
        }
    }
}

extern "C" __global__ void q38_loop_entry_finalize_f32(
    const float* __restrict__ anchor,  // [B, 10240]
    const float* __restrict__ s_hat,   // [B, 10240]
    const float* __restrict__ mid,     // [B, 128]
    const float* __restrict__ entry_b, // [10240, 128]
    const float* __restrict__ gs_eff,  // [10240]
    const float* __restrict__ gm_eff,  // [10240]
    float* __restrict__ x_out          // [B, 10240]
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * 256 + tid;

    __shared__ float sm_mid[128];
    if (tid < 128) {
        sm_mid[tid] = mid[static_cast<size_t>(row) * 128 + tid];
    }
    __syncthreads();

    if (j >= 10240) return;

    const float4* b4 = reinterpret_cast<const float4*>(entry_b + static_cast<size_t>(j) * 128);
    const float4* m4 = reinterpret_cast<const float4*>(sm_mid);
    float delta = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        float4 bv = b4[i];
        float4 mv = m4[i];
        delta += bv.x * mv.x + bv.y * mv.y + bv.z * mv.z + bv.w * mv.w;
    }

    const size_t idx = static_cast<size_t>(row) * 10240 + j;
    const float a = anchor[idx];
    const float sh = s_hat[idx];
    x_out[idx] = a + gs_eff[j] * (sh - a) + gm_eff[j] * delta;
}

extern "C" __global__ void q38_loop_mixer_finalize_f32(
    float* __restrict__ x_io,          // [B, 10240]
    const float* __restrict__ mid,     // [B, 128]
    const float* __restrict__ mix_b,   // [10240, 128]
    const float* __restrict__ dk_eff,  // [10240]
    const float* __restrict__ g_eff    // [10240]
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * 256 + tid;

    __shared__ float sm_mid[128];
    if (tid < 128) {
        sm_mid[tid] = mid[static_cast<size_t>(row) * 128 + tid];
    }
    __syncthreads();

    if (j >= 10240) return;

    const float4* b4 = reinterpret_cast<const float4*>(mix_b + static_cast<size_t>(j) * 128);
    const float4* m4 = reinterpret_cast<const float4*>(sm_mid);
    float delta = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        float4 bv = b4[i];
        float4 mv = m4[i];
        delta += bv.x * mv.x + bv.y * mv.y + bv.z * mv.z + bv.w * mv.w;
    }

    const size_t idx = static_cast<size_t>(row) * 10240 + j;
    const float xv = x_io[idx];
    x_io[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

extern "C" __global__ void q38_loop_lora_b_add_f32(
    const float* __restrict__ mid,       // [B, 16]
    const float* __restrict__ scale_r,   // [16]
    const float* __restrict__ lora_b,    // [out_dim, 16]
    float* __restrict__ y_io,            // [B, out_stride]
    int out_dim,
    int out_stride,
    int out_offset,
    const float* __restrict__ row_scale, // nullable; if non-null, multiply by row_scale[row * row_scale_stride + row_scale_off]
    int row_scale_stride,
    int row_scale_off
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * 256 + tid;

    __shared__ float sm_mid[16];
    if (tid < 16) {
        sm_mid[tid] = mid[static_cast<size_t>(row) * 16 + tid] * scale_r[tid];
    }
    __syncthreads();

    if (j >= out_dim) return;

    const float4* b4 = reinterpret_cast<const float4*>(lora_b + static_cast<size_t>(j) * 16);
    const float4* m4 = reinterpret_cast<const float4*>(sm_mid);
    float d = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 bv = b4[i];
        float4 mv = m4[i];
        d += bv.x * mv.x + bv.y * mv.y + bv.z * mv.z + bv.w * mv.w;
    }
    if (row_scale != nullptr) {
        d *= row_scale[static_cast<size_t>(row) * row_scale_stride + row_scale_off];
    }
    y_io[static_cast<size_t>(row) * out_stride + out_offset + j] += d;
}

extern "C" __global__ void q38_loop_sh_swiglu_f32(
    const float* __restrict__ sh_gu,   // [B, 1281] = [gate(640), up(640), gate_logit(1)]
    float* __restrict__ sh_act,        // [B, act_stride] -> writes [row * act_stride + act_off .. +640]
    float* __restrict__ swts,          // [B, 11] -> writes swts[row * 11 + 10] = sigmoid(gate_logit)
    int act_stride,
    int act_off
) {
    const int row = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const float* row_gu = sh_gu + static_cast<size_t>(row) * 1281;
    if (j < 640) {
        float g = row_gu[j];
        float u = row_gu[640 + j];
        float silu_g = g / (1.0f + __expf(-g));
        sh_act[static_cast<size_t>(row) * act_stride + act_off + j] = silu_g * u;
    }
    if (j == 0 && swts != nullptr) {
        float gl = row_gu[1280];
        swts[static_cast<size_t>(row) * 11 + 10] = 1.0f / (1.0f + __expf(-gl));
    }
}

