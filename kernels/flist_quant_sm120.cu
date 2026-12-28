// LeanSonic — CUDA GPU FLIST Quantization Kernels (Issue #381)
// ============================================================================
// Bit-exact (`CPU == GPU`, identical SHA-256) FWHT-128 + Open-Start Weyl 16-bit
// Trellis Beam Viterbi Search (`beam = 4..=32`) + 2-Step CD Scale Polish.
//
// Obeys all Gate 2 static SASS rules (`ci/audit_sass.py`):
// - `STACK: 0` (zero local-memory spills)
// - `0` `CALL.REL.NOINC` (inline PTX / IEEE-754 intrinsics only)
// - `0` `LDG.E.U8` / `LDG.E.S8` (all global loads are 32-bit aligned)
// - Cross-arch clean (`sm_86`, `sm_89`, `sm_90a`, `sm_120a`, `sm_121a`)

#ifndef __CUDACC_RTC__
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#include "include/leansonic_verified.cuh"

namespace leansonic::flist_quant {

static constexpr uint32_t kWeylMult = leansonic::verified::kFlistWeylMult1565;
static constexpr float kInvSqrt128 = leansonic::verified::kFlistInvSqrt128_1597; // Lean #1597 SSOT

__device__ __forceinline__ int32_t f32_total_key(float f) {
    int32_t bits = __float_as_int(f);
    return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (o > v) ? o : v;
    }
    return v;
}

// ============================================================================
// Kernel 1: BF16 -> Exact IEEE-754 FWHT-128 + Per-Group Amax & Row Energy
// ============================================================================
// Grid: `(rows, 1)`, Block: `32` (1 warp per row, `STACK: 0`, `0` `CALL.REL.NOINC`, `0` `LDG.E.U8`).
extern "C" __global__ void __launch_bounds__(32, 8) flist_quant_fwht128_prep(
    const uint32_t* __restrict__ bf16_u32,   // [rows, cols / 2] (packed 2×BF16 per u32)
    int32_t rows,
    int32_t n_groups_arg,                    // > 0 => group_amax; < 0 => group_rms (flist_v2 u8)
    float* __restrict__ fwht_out,            // [rows, n_groups * 128]
    float* __restrict__ group_amax_out,      // [rows, n_groups] (amax or rms)
    double* __restrict__ row_energy) {       // [rows]
    const int row = blockIdx.x;
    if (row >= rows) return;
    const bool want_rms = (n_groups_arg < 0);
    const int32_t n_groups = want_rms ? -n_groups_arg : n_groups_arg;
    const int lane = threadIdx.x;            // 0..31

    __shared__ double s_e[32];
    __shared__ double s_g[32];

    const size_t row_u32_base = static_cast<size_t>(row) * static_cast<size_t>(n_groups) * 64u;
    const size_t row_f32_base = static_cast<size_t>(row) * static_cast<size_t>(n_groups) * 128u;

    double lane_e = 0.0;

    for (int g = 0; g < n_groups; ++g) {
        const size_t u_off = row_u32_base + static_cast<size_t>(g) * 64u + static_cast<size_t>(lane) * 2u;
        const uint32_t p0 = bf16_u32[u_off + 0];
        const uint32_t p1 = bf16_u32[u_off + 1];

        float v0 = __int_as_float(static_cast<int32_t>((p0 & 0xFFFFu) << 16));
        float v1 = __int_as_float(static_cast<int32_t>(p0 & 0xFFFF0000u));
        float v2 = __int_as_float(static_cast<int32_t>((p1 & 0xFFFFu) << 16));
        float v3 = __int_as_float(static_cast<int32_t>(p1 & 0xFFFF0000u));

        lane_e += static_cast<double>(v0) * static_cast<double>(v0);
        lane_e += static_cast<double>(v1) * static_cast<double>(v1);
        lane_e += static_cast<double>(v2) * static_cast<double>(v2);
        lane_e += static_cast<double>(v3) * static_cast<double>(v3);

        // Stage 1 (stride 1): exact non-FMA butterfly
        {
            const float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
            const float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
            v0 = a0; v1 = b0; v2 = a1; v3 = b1;
        }
        // Stage 2 (stride 2)
        {
            const float a0 = __fadd_rn(v0, v2), b0 = __fsub_rn(v0, v2);
            const float a1 = __fadd_rn(v1, v3), b1 = __fsub_rn(v1, v3);
            v0 = a0; v1 = a1; v2 = b0; v3 = b1;
        }
        // Stages 3..7 (strides 4, 8, 16, 32, 64 -> lane XOR masks 1, 2, 4, 8, 16)
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
            const bool hi = (lane & mask) != 0;
            v0 = hi ? __fsub_rn(o0, v0) : __fadd_rn(v0, o0);
            v1 = hi ? __fsub_rn(o1, v1) : __fadd_rn(v1, o1);
            v2 = hi ? __fsub_rn(o2, v2) : __fadd_rn(v2, o2);
            v3 = hi ? __fsub_rn(o3, v3) : __fadd_rn(v3, o3);
        }

        v0 = __fmul_rn(v0, kInvSqrt128);
        v1 = __fmul_rn(v1, kInvSqrt128);
        v2 = __fmul_rn(v2, kInvSqrt128);
        v3 = __fmul_rn(v3, kInvSqrt128);

        const size_t f_off = row_f32_base + static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
        fwht_out[f_off + 0] = v0;
        fwht_out[f_off + 1] = v1;
        fwht_out[f_off + 2] = v2;
        fwht_out[f_off + 3] = v3;

        if (want_rms) {
            float am = fabsf(v0);
            float a1 = fabsf(v1); if (a1 > am) am = a1;
            float a2 = fabsf(v2); if (a2 > am) am = a2;
            float a3 = fabsf(v3); if (a3 > am) am = a3;
            am = warp_max_f32(am);
            double g_lane =
                static_cast<double>(v0) * static_cast<double>(v0) +
                static_cast<double>(v1) * static_cast<double>(v1) +
                static_cast<double>(v2) * static_cast<double>(v2) +
                static_cast<double>(v3) * static_cast<double>(v3);
            s_g[lane] = g_lane;
            __syncwarp();
            if (lane == 0) {
                double g_sq = 0.0;
                for (int i = 0; i < 32; ++i) g_sq += s_g[i];
                // Hybrid outlier-protected mean-square (Issue #402):
                // `max(mean_sq, (amax * 41 / 127)^2)` keeps optimal Gaussian RMS on normal blocks
                // while preventing >3.1-sigma heavy-tail clipping on Qwen3.8 intermediate MoE layers.
                double ms = g_sq * (1.0 / 128.0);
                double am_d = static_cast<double>(am);
                double guard_ms = am_d * am_d * 0.10422220844441689;
                group_amax_out[static_cast<size_t>(row) * static_cast<size_t>(n_groups) + g] =
                    static_cast<float>((guard_ms > ms) ? guard_ms : ms);
            }
            __syncwarp();
        } else {
            float am = fabsf(v0);
            float a1 = fabsf(v1); if (a1 > am) am = a1;
            float a2 = fabsf(v2); if (a2 > am) am = a2;
            float a3 = fabsf(v3); if (a3 > am) am = a3;
            am = warp_max_f32(am);
            if (lane == 0) {
                group_amax_out[static_cast<size_t>(row) * static_cast<size_t>(n_groups) + g] = am;
            }
        }
    }

    s_e[lane] = lane_e;
    __syncwarp();

    if (lane == 0) {
        double tot_e = 0.0;
        for (int i = 0; i < 32; ++i) tot_e += s_e[i];
        row_energy[row] = tot_e;
    }
}

// ============================================================================
// Kernel 2: Parallel Open-Start Weyl 16-bit Trellis Beam Viterbi (`beam <= 32`)
// ============================================================================
// Grid: `(rows * n_groups, 1)`, Block: `128` (4 warps, `~22 KiB` SMEM, `STACK: 0`, `0` `CALL.REL.NOINC`).
// Matches CPU `encode_flist_group128` bit-for-bit (explicit non-FMA IEEE-754 +
// exact `(f32_total_key(cost), state)` tie-breaking).
extern "C" __global__ void __launch_bounds__(128, 3) flist_quant_trellis_group128(
    const float* __restrict__ fwht_in,       // [rows * n_groups, 128]
    const float* __restrict__ eff_scales,    // [rows * n_groups] (host-computed exact IEEE-754)
    const float* __restrict__ inv_effs,      // [rows * n_groups] (host-computed exact 1.0f / eff_scale)
    const uint32_t* __restrict__ shifts_u32, // [rows * n_groups]
    const int32_t* __restrict__ lut_i8_u32,  // [64] (256 × int8_t)
    int32_t total_groups,                    // rows * n_groups
    int32_t half_bpw,                        // 4..=8
    int32_t beam_width,                      // 4..=32
    uint32_t* __restrict__ out_codes_u32,    // [rows * n_groups, half_bpw * 2]
    double* __restrict__ group_num,          // [rows * n_groups]
    double* __restrict__ group_den,          // [rows * n_groups]
    double* __restrict__ group_mse) {        // [rows * n_groups]
    const int gid = blockIdx.x;
    if (gid >= total_groups) return;

    const int tid = threadIdx.x;             // 0..127
    const int warp = tid >> 5;               // 0..3
    const int lane = tid & 31;               // 0..31

    __shared__ alignas(256) int32_t s_lut_w[64];
    __shared__ float s_target[128];
    __shared__ uint16_t s_cur_state[32];
    __shared__ float s_cur_cost[32];
    __shared__ int32_t s_next_key[512];
    __shared__ uint16_t s_next_state[512];
    __shared__ float s_next_cost[512];
    __shared__ uint16_t s_next_prev[512];
    __shared__ uint8_t s_next_sym[512];
    __shared__ uint16_t s_back_prev[128 * 32]; // 8 KiB
    __shared__ uint8_t s_back_sym[128 * 32];   // 4 KiB
    __shared__ int32_t s_w_key[4];
    __shared__ uint32_t s_w_st[4];
    __shared__ int32_t s_w_idx[4];
    __shared__ uint8_t s_syms_buf[128];
    __shared__ float s_res_bias;

    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    s_target[tid] = fwht_in[static_cast<size_t>(gid) * 128u + tid];
    if (tid == 0) {
        s_cur_state[0] = 0u;
        s_cur_cost[0] = 0.0f;
        s_res_bias = 0.0f;
    }
    __syncthreads();

    const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
    const int k_even = half_bpw >> 1;
    const int k_odd = half_bpw - k_even;
    const int k_max = (k_even > k_odd) ? k_even : k_odd;
    const int max_w = 512 >> k_max;
    const int w_raw = (beam_width < 4) ? 4 : ((beam_width > 32) ? 32 : beam_width);
    const int w = (w_raw < max_w) ? w_raw : max_w;
    const uint32_t shift = shifts_u32[gid];
    const float eff_scale = eff_scales[gid];
    const float inv_eff = inv_effs[gid];

    int cur_len = 1;
    for (int t = 0; t < 128; ++t) {
        const int k = ((t & 1) == 0) ? k_even : k_odd;
        const int n_sym = 1 << k;
        const int next_len = cur_len * n_sym;
        const float wt = s_target[t];
        const float tgt_q = __fmul_rn(__fadd_rn(wt, s_res_bias), inv_eff);

        // Evaluate all `next_len` candidate transitions in parallel
        for (int idx = tid; idx < next_len; idx += 128) {
            const int pi = idx >> k;
            const int sym = idx & (n_sym - 1);
            const uint32_t ns = ((static_cast<uint32_t>(s_cur_state[pi]) << k) | static_cast<uint32_t>(sym)) & 0xFFFFu;
            const float qv = static_cast<float>(s_lut[(ns * kWeylMult) >> 24]);
            const float diff = __fsub_rn(tgt_q, qv);
            const float cost = __fadd_rn(s_cur_cost[pi], __fmul_rn(diff, diff));
            s_next_key[idx] = f32_total_key(cost);
            s_next_state[idx] = static_cast<uint16_t>(ns);
            s_next_cost[idx] = cost;
            s_next_prev[idx] = static_cast<uint16_t>(pi);
            s_next_sym[idx] = static_cast<uint8_t>(sym);
        }
        __syncthreads();

        const int out_len = (next_len < w) ? next_len : w;
        // Deterministic parallel top-`out_len` selection ordered by `(f32_total_key(cost), state)`
        for (int bi = 0; bi < out_len; ++bi) {
            int32_t my_key = 0x7FFFFFFF;
            uint32_t my_st = 0xFFFFFFFFu;
            int32_t my_idx = -1;
            for (int idx = tid; idx < next_len; idx += 128) {
                const int32_t ck = s_next_key[idx];
                const uint32_t cs = static_cast<uint32_t>(s_next_state[idx]);
                if (ck < my_key || (ck == my_key && ck != 0x7FFFFFFF && cs < my_st)) {
                    my_key = ck;
                    my_st = cs;
                    my_idx = idx;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const int32_t ok = __shfl_xor_sync(0xFFFFFFFFu, my_key, mask);
                const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, my_st, mask);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, my_idx, mask);
                if (ok < my_key || (ok == my_key && ok != 0x7FFFFFFF && os < my_st)) {
                    my_key = ok;
                    my_st = os;
                    my_idx = oi;
                }
            }
            if (lane == 0) {
                s_w_key[warp] = my_key;
                s_w_st[warp] = my_st;
                s_w_idx[warp] = my_idx;
            }
            __syncthreads();
            if (tid == 0) {
                int32_t bk = s_w_key[0];
                uint32_t bs = s_w_st[0];
                int32_t bidx = s_w_idx[0];
                #pragma unroll
                for (int q = 1; q < 4; ++q) {
                    const int32_t qk = s_w_key[q];
                    const uint32_t qs = s_w_st[q];
                    const int32_t qi = s_w_idx[q];
                    if (qk < bk || (qk == bk && qk != 0x7FFFFFFF && qs < bs)) {
                        bk = qk;
                        bs = qs;
                        bidx = qi;
                    }
                }
                s_next_key[bidx] = 0x7FFFFFFF;
                s_cur_state[bi] = s_next_state[bidx];
                s_cur_cost[bi] = s_next_cost[bidx];
                s_back_prev[t * w + bi] = s_next_prev[bidx];
                s_back_sym[t * w + bi] = s_next_sym[bidx];
                if (bi == 0) {
                    const float best_qv = static_cast<float>(s_lut[(static_cast<uint32_t>(s_cur_state[0]) * kWeylMult) >> 24]);
                    const float best_q = __fmul_rn(best_qv, eff_scale);
                    s_res_bias = __fmul_rn(0.125f, __fsub_rn(wt, best_q));
                }
            }
            __syncthreads();
        }
        cur_len = out_len;
    }

    // Backtrace, LSB-first u32 bitstream pack, and exact FP64 CD stats (thread 0)
    if (tid == 0) {
        int idx = 0;
        for (int t = 127; t >= 0; --t) {
            s_syms_buf[t] = s_back_sym[t * w + idx];
            idx = static_cast<int>(s_back_prev[t * w + idx]);
        }

        const int grp_words = half_bpw * 2;
        uint32_t* dst = out_codes_u32 + static_cast<size_t>(gid) * static_cast<size_t>(grp_words);
        uint32_t cur_word = 0u;
        int word_i = 0;
        int bit_in_word = 0;
        uint32_t state = 0u;
        const double mult = static_cast<double>(shift);
        const double eff_d = static_cast<double>(eff_scale);
        double num = 0.0;
        double den = 0.0;
        double mse = 0.0;

        for (int t = 0; t < 128; ++t) {
            const int k = ((t & 1) == 0) ? k_even : k_odd;
            const uint32_t sym = static_cast<uint32_t>(s_syms_buf[t]);
            cur_word |= (sym << bit_in_word);
            bit_in_word += k;
            if (bit_in_word >= 32) {
                dst[word_i++] = cur_word;
                bit_in_word -= 32;
                cur_word = (bit_in_word > 0) ? (sym >> (k - bit_in_word)) : 0u;
            }
            state = ((state << k) | sym) & 0xFFFFu;
            const int8_t qi = s_lut[(state * kWeylMult) >> 24];
            const double q = static_cast<double>(qi) * mult;
            const double target_d = static_cast<double>(s_target[t]);
            num += target_d * q;
            den += q * q;
            const double d = target_d - static_cast<double>(qi) * eff_d;
            mse += d * d;
        }
        if (word_i < grp_words) {
            dst[word_i] = cur_word;
        }
        group_num[gid] = num;
        group_den[gid] = den;
        group_mse[gid] = mse;
    }
}

// ============================================================================
// Kernel 3: Exact FP64 Coordinate Descent (CD) Row Reduction (Zero Divisions!)
// ============================================================================
// Grid: `(ceil(rows / 256), 1)`, Block: `256` (`STACK: 0`, `0` `CALL.REL.NOINC`).
extern "C" __global__ void __launch_bounds__(256, 4) flist_quant_cd_reduce_rows(
    const double* __restrict__ group_num,
    const double* __restrict__ group_den,
    const double* __restrict__ group_mse,
    int32_t rows,
    int32_t n_groups,
    double* __restrict__ row_num_out,
    double* __restrict__ row_den_out,
    double* __restrict__ row_mse_out) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= rows) return;
    double num = 0.0;
    double den = 0.0;
    double mse = 0.0;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        num += group_num[base + g];
        den += group_den[base + g];
        mse += group_mse[base + g];
    }
    row_num_out[row] = num;
    row_den_out[row] = den;
    row_mse_out[row] = mse;
}

// ============================================================================
// Kernel 4: Wide-Beam (`beam <= 128`) + Optional Per-Expert Hessian-LDLQ-H
//           Parallel Bitonic-Sort Open-Start Weyl 16-bit Trellis (Issue #436)
// ============================================================================
// Grid: `(rows * n_groups, 1)`, Block: `256` (8 warps).
// Dynamic SMEM: `42,496 B` for `beam <= 64` (`2 CTAs/SM` inside `99 KiB`!) or
// `82,688 B` for `beam <= 128` (`1 CTA/SM` inside `99 KiB`).
// Uses 64-bit packed `(ukey, state, idx)` parallel bitonic sort (`0` serial top-k scans),
// obeying all Gate 2 static SASS rules (`STACK: 0`, `0` `CALL.REL.NOINC`, `0` `LDG.E.U8`).
extern "C" __global__ void __launch_bounds__(256, 2) flist_quant_trellis_group128_wide(
    const float* __restrict__ fwht_in,       // [rows * n_groups, 128]
    const float* __restrict__ eff_scales,    // [rows * n_groups]
    const float* __restrict__ inv_effs,      // [rows * n_groups]
    const uint32_t* __restrict__ shifts_u32, // [rows * n_groups]
    const int32_t* __restrict__ lut_i8_u32,  // [64] (256 × int8_t)
    const float* __restrict__ h_diag,        // optional [n_groups, 128] or nullptr
    const float* __restrict__ ldlq_f,        // optional [n_groups, 128, 128] or nullptr
    int32_t total_groups,                    // rows * n_groups
    int32_t n_groups,                        // groups per row
    int32_t half_bpw,                        // 4..=12
    int32_t beam_width,                      // 4..=128
    uint32_t* __restrict__ out_codes_u32,    // [rows * n_groups, half_bpw * 2]
    double* __restrict__ group_num,          // [rows * n_groups]
    double* __restrict__ group_den,          // [rows * n_groups]
    double* __restrict__ group_mse) {        // [rows * n_groups]
    const int gid = blockIdx.x;
    if (gid >= total_groups) return;

    const int tid = threadIdx.x;             // 0..255
    const int warp = tid >> 5;               // 0..7
    const int lane = tid & 31;               // 0..31
    const int g_idx = gid % n_groups;

    const int k_even = half_bpw >> 1;
    const int k_odd = half_bpw - k_even;
    const int k_max = (k_even > k_odd) ? k_even : k_odd;
    const int max_w = 2048 >> k_max;
    const int w_raw = (beam_width < 4) ? 4 : ((beam_width > 128) ? 128 : beam_width);
    const int w = (w_raw < max_w) ? w_raw : max_w;
    const int max_next = ((w << k_max) <= 1024) ? 1024 : 2048;
    const int w_cap = (w <= 64) ? 64 : 128;

    extern __shared__ uint8_t smem_raw[];
    // Fixed-size 2,560 B header (8-byte aligned)
    int32_t*  s_lut_w      = reinterpret_cast<int32_t*>(smem_raw + 0);       // 256 B
    float*    s_target     = reinterpret_cast<float*>(smem_raw + 256);       // 512 B
    float*    s_hdiag      = reinterpret_cast<float*>(smem_raw + 768);       // 512 B
    float*    s_err        = reinterpret_cast<float*>(smem_raw + 1280);      // 512 B
    float*    s_cur_cost   = reinterpret_cast<float*>(smem_raw + 1792);      // 512 B (<=128)
    uint16_t* s_cur_state  = reinterpret_cast<uint16_t*>(smem_raw + 2304);   // 256 B (<=128)
    uint8_t*  s_syms_buf   = reinterpret_cast<uint8_t*>(smem_raw + 2560);    // 128 B
    float*    s_res_bias_p = reinterpret_cast<float*>(smem_raw + 2688);      // 4 B (pad to 2816)

    // Variable-size arrays sized by (max_next, w_cap):
    //   max_next=1024, w_cap=64  -> 2816 + 15360 + 24576 = 42,752 B (2 CTAs/SM!)
    //   max_next=2048, w_cap=128 -> 2816 + 30720 + 49152 = 82,688 B (1 CTA/SM!)
    uint8_t*  p = smem_raw + 2816;
    uint64_t* s_next_kv    = reinterpret_cast<uint64_t*>(p); p += max_next * 8;
    float*    s_next_cost  = reinterpret_cast<float*>(p);    p += max_next * 4;
    uint16_t* s_next_prev  = reinterpret_cast<uint16_t*>(p); p += max_next * 2;
    uint16_t* s_back_prev  = reinterpret_cast<uint16_t*>(p); p += 128 * w_cap * 2;
    uint8_t*  s_next_sym   = p;                              p += max_next;
    uint8_t*  s_back_sym   = p;

    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    if (tid < 128) {
        s_target[tid] = fwht_in[static_cast<size_t>(gid) * 128u + tid];
        s_hdiag[tid] = (h_diag != nullptr) ? h_diag[static_cast<size_t>(g_idx) * 128u + tid] : 1.0f;
        s_err[tid] = 0.0f;
    }
    if (tid == 0) {
        s_cur_state[0] = 0u;
        s_cur_cost[0] = 0.0f;
        *s_res_bias_p = 0.0f;
    }
    __syncthreads();

    const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
    const uint32_t shift = shifts_u32[gid];
    const float eff_scale = eff_scales[gid];
    const float inv_eff = inv_effs[gid];
    const bool use_ldlq_f = (ldlq_f != nullptr);
    const size_t f_group_base = static_cast<size_t>(g_idx) * 16384u;

    int cur_len = 1;
    for (int t = 0; t < 128; ++t) {
        if (use_ldlq_f && tid == 0) {
            float bias = 0.0f;
            if (t > 0) {
                const float* f_row = ldlq_f + f_group_base + static_cast<size_t>(t) * 128u;
                for (int j = 0; j < t; ++j) {
                    bias = __fadd_rn(bias, __fmul_rn(s_err[j], f_row[j]));
                }
            }
            *s_res_bias_p = bias;
        }
        if (use_ldlq_f) __syncthreads();

        const int k = ((t & 1) == 0) ? k_even : k_odd;
        const int n_sym = 1 << k;
        const int next_len = cur_len * n_sym;
        int pow2_len = 16;
        while (pow2_len < next_len) pow2_len <<= 1;

        const float wt = s_target[t];
        const float hd = s_hdiag[t];
        const float tgt_q = __fmul_rn(__fadd_rn(wt, *s_res_bias_p), inv_eff);

        // Evaluate all `next_len` candidate transitions in parallel across 256 threads
        for (int idx = tid; idx < pow2_len; idx += 256) {
            if (idx < next_len) {
                const int pi = idx >> k;
                const int sym = idx & (n_sym - 1);
                const uint32_t ns = ((static_cast<uint32_t>(s_cur_state[pi]) << k) | static_cast<uint32_t>(sym)) & 0xFFFFu;
                const float qv = static_cast<float>(s_lut[(ns * kWeylMult) >> 24]);
                const float diff = __fsub_rn(tgt_q, qv);
                const float sq = __fmul_rn(diff, diff);
                const float wsq = (h_diag != nullptr) ? __fmul_rn(hd, sq) : sq;
                const float cost = __fadd_rn(s_cur_cost[pi], wsq);
                const uint32_t ukey = static_cast<uint32_t>(f32_total_key(cost)) ^ 0x80000000u;
                s_next_kv[idx] = (static_cast<uint64_t>(ukey) << 32)
                               | (static_cast<uint64_t>(ns) << 16)
                               | static_cast<uint64_t>(idx);
                s_next_cost[idx] = cost;
                s_next_prev[idx] = static_cast<uint16_t>(pi);
                s_next_sym[idx] = static_cast<uint8_t>(sym);
            } else {
                s_next_kv[idx] = 0xFFFFFFFFFFFFFFFFull;
            }
        }
        __syncthreads();

        // Exact warp-accelerated parallel bitonic sort on `s_next_kv[0..pow2_len]`.
        // Stages with `stride <= 16` run entirely inside warp registers via `__shfl_xor_sync`
        // (0 SMEM traffic, 0 `__syncthreads()` barriers), cutting barriers by ~3x!
        const int n_chunks32 = (pow2_len >= 32) ? (pow2_len >> 5) : 1;
        // Phase 1: sort every 32-element chunk in warp registers (size = 2, 4, 8, 16, 32).
        for (int c = warp; c < n_chunks32; c += 8) {
            const int base = c << 5;
            uint64_t v = (base + lane < pow2_len) ? s_next_kv[base + lane] : 0xFFFFFFFFFFFFFFFFull;
            // size = 2
            {
                const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                const bool asc = ((lane & 2) == 0);
                const bool want_max = (((lane & 1) != 0) == asc);
                v = want_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
            }
            // size = 4
            #pragma unroll
            for (int st = 2; st >= 1; st >>= 1) {
                const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, st);
                const bool asc = ((lane & 4) == 0);
                const bool want_max = (((lane & st) != 0) == asc);
                v = want_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
            }
            // size = 8
            #pragma unroll
            for (int st = 4; st >= 1; st >>= 1) {
                const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, st);
                const bool asc = ((lane & 8) == 0);
                const bool want_max = (((lane & st) != 0) == asc);
                v = want_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
            }
            // size = 16
            #pragma unroll
            for (int st = 8; st >= 1; st >>= 1) {
                const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, st);
                const bool asc = (pow2_len == 16) ? true : ((lane & 16) == 0);
                const bool want_max = (((lane & st) != 0) == asc);
                v = want_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
            }
            // size = 32
            if (pow2_len >= 32) {
                const bool asc = (pow2_len == 32) ? true : ((c & 1) == 0);
                #pragma unroll
                for (int st = 16; st >= 1; st >>= 1) {
                    const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, st);
                    const bool want_max = (((lane & st) != 0) == asc);
                    v = want_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
                }
            }
            if (base + lane < pow2_len) {
                s_next_kv[base + lane] = v;
            }
        }
        __syncthreads();

        // Phase 2: outer bitonic merges for `size = 64..=pow2_len`.
        const int n_pairs = pow2_len >> 1;
        for (int size = 64; size <= pow2_len; size <<= 1) {
            const bool is_final = (size == pow2_len);
            for (int stride = size >> 1; stride >= 32; stride >>= 1) {
                const int active_pairs = is_final ? ((stride >= w) ? stride : n_pairs) : n_pairs;
                const int pair_lim = (active_pairs < n_pairs) ? active_pairs : n_pairs;
                for (int p_i = tid; p_i < pair_lim; p_i += 256) {
                    const int blk = p_i & ~(stride - 1);
                    const int pos = (blk << 1) | (p_i & (stride - 1));
                    const int partner = pos | stride;
                    const uint64_t a = s_next_kv[pos];
                    const uint64_t b = s_next_kv[partner];
                    const bool asc = is_final ? true : ((pos & size) == 0);
                    if ((a > b) == asc) {
                        s_next_kv[pos] = b;
                        s_next_kv[partner] = a;
                    }
                }
                __syncthreads();
            }
            // Inner `stride = 16, 8, 4, 2, 1` in warp registers (0 barriers!)
            const int active_chunks = is_final ? ((w + 31) >> 5) : n_chunks32;
            const int chunk_lim = (active_chunks < n_chunks32) ? active_chunks : n_chunks32;
            for (int c = warp; c < chunk_lim; c += 8) {
                const int base = c << 5;
                uint64_t v = s_next_kv[base + lane];
                const bool asc = is_final ? true : (((base & size) == 0));
                #pragma unroll
                for (int st = 16; st >= 1; st >>= 1) {
                    const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, st);
                    const bool want_max = (((lane & st) != 0) == asc);
                    v = want_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
                }
                s_next_kv[base + lane] = v;
            }
            __syncthreads();
        }

        const int out_len = (next_len < w) ? next_len : w;
        if (tid < out_len) {
            const uint64_t kv = s_next_kv[tid];
            const int bidx = static_cast<int>(kv & 0xFFFFu);
            const uint16_t bst = static_cast<uint16_t>((kv >> 16) & 0xFFFFu);
            s_cur_state[tid] = bst;
            s_cur_cost[tid] = s_next_cost[bidx];
            s_back_prev[t * w + tid] = s_next_prev[bidx];
            s_back_sym[t * w + tid] = s_next_sym[bidx];
            if (tid == 0) {
                const float best_qv = static_cast<float>(s_lut[(static_cast<uint32_t>(bst) * kWeylMult) >> 24]);
                const float best_q = __fmul_rn(best_qv, eff_scale);
                const float err_t = __fsub_rn(wt, best_q);
                if (use_ldlq_f) {
                    s_err[t] = err_t;
                } else {
                    *s_res_bias_p = __fmul_rn(0.125f, err_t);
                }
            }
        }
        __syncthreads();
        cur_len = out_len;
    }

    // Backtrace, LSB-first u32 bitstream pack, and exact FP64 (Hessian-weighted) CD stats
    if (tid == 0) {
        int idx = 0;
        for (int t = 127; t >= 0; --t) {
            s_syms_buf[t] = s_back_sym[t * w + idx];
            idx = static_cast<int>(s_back_prev[t * w + idx]);
        }

        const int grp_words = half_bpw * 2;
        uint32_t* dst = out_codes_u32 + static_cast<size_t>(gid) * static_cast<size_t>(grp_words);
        uint32_t cur_word = 0u;
        int word_i = 0;
        int bit_in_word = 0;
        uint32_t state = 0u;
        const double mult = static_cast<double>(shift);
        const double eff_d = static_cast<double>(eff_scale);
        double num = 0.0;
        double den = 0.0;
        double mse = 0.0;

        for (int t = 0; t < 128; ++t) {
            const int k = ((t & 1) == 0) ? k_even : k_odd;
            const uint32_t sym = static_cast<uint32_t>(s_syms_buf[t]);
            cur_word |= (sym << bit_in_word);
            bit_in_word += k;
            if (bit_in_word >= 32) {
                dst[word_i++] = cur_word;
                bit_in_word -= 32;
                cur_word = (bit_in_word > 0) ? (sym >> (k - bit_in_word)) : 0u;
            }
            state = ((state << k) | sym) & 0xFFFFu;
            const int8_t qi = s_lut[(state * kWeylMult) >> 24];
            const double q = static_cast<double>(qi) * mult;
            const double target_d = static_cast<double>(s_target[t]);
            const double hd = static_cast<double>(s_hdiag[t]);
            num += hd * target_d * q;
            den += hd * q * q;
            const double d = target_d - static_cast<double>(qi) * eff_d;
            mse += d * d;
        }
        if (word_i < grp_words) {
            dst[word_i] = cur_word;
        }
        group_num[gid] = num;
        group_den[gid] = den;
        group_mse[gid] = mse;
    }
}

} // namespace leansonic::flist_quant
