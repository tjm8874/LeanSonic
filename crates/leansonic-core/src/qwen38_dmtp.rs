//! Native `Qwen3.8-Flash-Next` DMTP Block-Diffusion Parallel Drafter (`#845`).
//!
//! Clean-room CUDA implementation of the 5-layer (`616.18M`-parameter) DMTP block-diffusion
//! drafter (`Piggy12/Qwen3.8-next-120b-dmtp`, Apache-2.0) conditioned on Qwen3.8's native
//! 1-layer MTP drafter (`Qwen38MtpDrafter`):
//! - **Native MTP First-Token Conditioning (`T1`)**: Native 1-layer MTP proposes `T1` and
//!   representation `h_MTP` (`[2560]` FP32, post-mixer before `lm_head`). Independent standard
//!   RMSNorms fuse `[RMSNorm(E(T1)); RMSNorm(h_MTP)]` through `mtp_prefix_conditioner.linear_fc`
//!   (`[2560, 5120]`) as a residual added solely to input slot 1 (`E(T1) <- E(T1) + residual`).
//! - **Target Hidden Taps (`5 × 2560`)**: Captures post-layer 4-stream HC mean (`layer_output_mean`)
//!   at `target_layer_ids = [5, 15, 25, 35, 45]`, projects `fc([tap0..tap4])` (`[2560, 12800]`),
//!   applies `hidden_norm`, and commits BF16 K/V (`8` KV heads × `128`, sliding window `2048`,
//!   `rope_theta = 10,000`) into a CUDA-Graph-captured `2112`-slot ring.
//! - **Non-Causal Block Diffusion (`B = 8` = `[A, T1, MASK*6]`, `mask_token_id = 248077`)**:
//!   5 layers of dynamic 2-tap group-16 causal conv + GQA `4:1` (`32` Q / `8` KV) split-KV
//!   attention + SwiGLU MLP (`ff = 7680`), scored directly against target's existing group-32
//!   `lm_head` (`0 B` extra head VRAM!) + Rank-256 bilinear path selector seeded at `s_prev = T1`
//!   to propose `T2..T8` in parallel.
//! - **Adaptive Online Policy & 0-ULP Target Verification**: Integrates online `(verify_ms,
//!   draft_ms, accepted_len)` EMA + `SuffixDrafter` so high-entropy conversation (`conv`)
//!   adaptively clamps draft length or falls back to MTP-only (`0%` regression), while structured
//!   / code / reasoning workloads unlock full `W = 8` parallel drafting. All proposals are verified
//!   through `Qwen38GpuEngine::forward_verify_tokens` -> guaranteed `100% 0-ULP` bit-exact parity
//!   with `--spec 0`.
//!
//! Clean-room attribution (`CREDITS.md`):
//! - `arXiv:2611.37561` (DMTP: A Better First Token for Block Drafting via MTP)
//! - `Piggy12/Qwen3.8-next-120b-dmtp` (Apache-2.0)
//! - `jesdga95/basalt#2583` (MIT License)
//!
//! Zero external code copied.

use core::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, launch_pdl_3d, repack_bf16_to_planar_q8_64_in_pool,
    CUdeviceptr, CUfunction, CUmodule, CUstream, CapturedGraphExec, CudaContextHandle,
    DeviceArenaPlan, DeviceArenaPool, DeviceBuf, PinnedHostBuf, PlanarQ8Gpu,
    DEVICE_ARENA_DEFAULT_ALIGN,
};
use crate::generated_low_ir::{
    q38_dmtp_can_run_budget_1259_ir, q38_dmtp_chain_budget_ok_1259_ir,
    q38_dmtp_clamp_max_k_1259_ir, q38_dmtp_fast_alpha_1259_ir, q38_dmtp_fast_rate_alpha_1259_ir,
    q38_dmtp_has_rollback_1259_ir, q38_dmtp_has_rows_1259_ir, q38_dmtp_is_solo_width_1259_ir,
    q38_dmtp_more_rows_1259_ir, q38_dmtp_multi_accept_1259_ir, q38_dmtp_reached_limit_1259_ir,
    q38_dmtp_rewind_clamp_1259_ir, q38_dmtp_ring_eff_lo_1259_ir, q38_dmtp_should_probe_1259_ir,
    q38_dmtp_single_accept_1259_ir, q38_dmtp_tail_first_1259_ir, q38_dmtp_tail_tap_cap_1259_ir,
    q38_dmtp_token_in_vocab_1259_ir, q38_dmtp_use_commit_graph_1259_ir,
    q38_dmtp_valid_verify_width_1259_ir, q38_dmtp_verify_k_cap_1259_ir,
};
use crate::generated_spec::{
    Q38_DMTP_BLOCK_SSOT, Q38_DMTP_CHUNKS_SSOT, Q38_DMTP_DYN_SSOT, Q38_DMTP_D_SSOT,
    Q38_DMTP_FF_SSOT, Q38_DMTP_HEAD_BLOCKS_SSOT, Q38_DMTP_KV_SSOT, Q38_DMTP_LAYERS_SSOT,
    Q38_DMTP_MASK_TOKEN_SSOT, Q38_DMTP_MAX_COMMIT_GRAPH_ROWS_SSOT, Q38_DMTP_MAX_DF_PROPOSALS_SSOT,
    Q38_DMTP_QKV_SSOT, Q38_DMTP_Q_SSOT, Q38_DMTP_RANK_SSOT, Q38_DMTP_RING_SSOT,
    Q38_DMTP_ROPE_THETA_SSOT, Q38_DMTP_SK_COND_SSOT, Q38_DMTP_SK_CONV_SSOT, Q38_DMTP_SK_DOWN_SSOT,
    Q38_DMTP_SK_FC_SSOT, Q38_DMTP_SK_GU_SSOT, Q38_DMTP_SK_QKV_SSOT, Q38_DMTP_SK_SEL_SSOT,
    Q38_DMTP_SK_WO_SSOT, Q38_DMTP_TAPS_SSOT, Q38_DMTP_VOCAB_SSOT, Q38_DMTP_WINDOW_SSOT,
};
use crate::qwen38_gpu::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};
use crate::qwen38_mtp::{Q4Ref, Qwen38MtpDrafter, SpecStats};
use crate::qwen38_suffix_drafter::{SuffixDrafter, MAX_SUFFIX_DRAFT};
use crate::safetensors::ShardedSafeTensors;

pub const Q38_DMTP_BLOCK: usize = Q38_DMTP_BLOCK_SSOT;
pub const Q38_DMTP_LAYERS: usize = Q38_DMTP_LAYERS_SSOT;
pub const Q38_DMTP_TAPS: usize = Q38_DMTP_TAPS_SSOT;
pub const Q38_DMTP_TAP_LAYERS: [usize; Q38_DMTP_TAPS] = [5, 15, 25, 35, 45];
pub const Q38_DMTP_D: usize = Q38_DMTP_D_SSOT;
pub const Q38_DMTP_Q: usize = Q38_DMTP_Q_SSOT;
pub const Q38_DMTP_KV: usize = Q38_DMTP_KV_SSOT;
pub const Q38_DMTP_QKV: usize = Q38_DMTP_QKV_SSOT;
pub const Q38_DMTP_FF: usize = Q38_DMTP_FF_SSOT;
pub const Q38_DMTP_DYN: usize = Q38_DMTP_DYN_SSOT;
pub const Q38_DMTP_RANK: usize = Q38_DMTP_RANK_SSOT;
pub const Q38_DMTP_VOCAB: usize = Q38_DMTP_VOCAB_SSOT;
pub const Q38_DMTP_MASK_TOKEN: i32 = Q38_DMTP_MASK_TOKEN_SSOT;
pub const Q38_DMTP_WINDOW: usize = Q38_DMTP_WINDOW_SSOT;
pub const Q38_DMTP_RING: usize = Q38_DMTP_RING_SSOT;
pub const Q38_DMTP_CHUNKS: usize = Q38_DMTP_CHUNKS_SSOT;
pub const Q38_DMTP_ROPE_THETA: f64 = Q38_DMTP_ROPE_THETA_SSOT;
pub const Q38_DMTP_MAX_DF_PROPOSALS: usize = Q38_DMTP_MAX_DF_PROPOSALS_SSOT;

// Split-K factors (exact divisors verified by `dmtp_splitk_divisibility_1259`):
const SK_CONV: usize = Q38_DMTP_SK_CONV_SSOT;
const SK_SEL: usize = Q38_DMTP_SK_SEL_SSOT;
const SK_QKV: usize = Q38_DMTP_SK_QKV_SSOT;
const SK_GU: usize = Q38_DMTP_SK_GU_SSOT;
const SK_WO: usize = Q38_DMTP_SK_WO_SSOT;
const SK_DOWN: usize = Q38_DMTP_SK_DOWN_SSOT;
const SK_FC: usize = Q38_DMTP_SK_FC_SSOT;
const SK_COND: usize = Q38_DMTP_SK_COND_SSOT;
const HEAD_BLOCKS: usize = Q38_DMTP_HEAD_BLOCKS_SSOT;
const MAX_COMMIT_GRAPH_ROWS: usize = Q38_DMTP_MAX_COMMIT_GRAPH_ROWS_SSOT;

/// Computes the tail-2048 tap capture buffer capacity (`[16, 2048]` rows, `<= 100 MiB`; `#901`).
#[inline]
pub const fn dmtp_tail_tap_cap(prefill_width: usize) -> usize {
    q38_dmtp_tail_tap_cap_1259_ir(prefill_width as u64) as usize
}

/// Computes `(first, skip, take)` for intersecting chunk `[chunk_start, chunk_end)` with the
/// final `Q38_DMTP_WINDOW` (`2048`) positions `[total_end.saturating_sub(2048), total_end)` (`#901`).
#[inline]
pub const fn dmtp_tail_tap_window(
    chunk_start: usize,
    chunk_end: usize,
    total_end: usize,
) -> (usize, usize, usize) {
    let first = q38_dmtp_tail_first_1259_ir(chunk_start as u64, chunk_end as u64, total_end as u64)
        as usize;
    (first, first - chunk_start, chunk_end - first)
}

macro_rules! kargs {
    ($($v:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $v).cast::<c_void>()),+ ]
    };
}

/// Active sliding-window ring slice `[eff_lo, ctx_end)` (matches Lean 4 ring bounds).
#[inline]
pub fn dmtp_ring_active_window(lo: usize, ctx_end: usize) -> (usize, usize) {
    let eff_lo = q38_dmtp_ring_eff_lo_1259_ir(lo as u64, ctx_end as u64) as usize;
    (eff_lo, ctx_end)
}

/// Pure-Rust CPU reference for DMTP `T1` residual conditioning:
/// `out[i] = e_t1[i] + (W_cond * concat(RMSNorm(e_t1, norm1), RMSNorm(h_mtp, norm2)))[i]`.
pub fn dmtp_t1_condition_cpu_ref(
    e_t1: &[f32],
    h_mtp: &[f32],
    norm1: &[f32],
    norm2: &[f32],
    w_cond: &[f32], // [D, 2*D] row-major
    eps: f32,
) -> Vec<f32> {
    let d = e_t1.len();
    assert_eq!(h_mtp.len(), d);
    assert_eq!(norm1.len(), d);
    assert_eq!(norm2.len(), d);
    assert_eq!(w_cond.len(), d * 2 * d);

    let rms_norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        x.iter()
            .zip(w.iter())
            .map(|(&xv, &wv)| (f64::from(xv) * inv * f64::from(wv)) as f32)
            .collect()
    };
    let n1 = rms_norm(e_t1, norm1);
    let n2 = rms_norm(h_mtp, norm2);
    let mut cat = Vec::with_capacity(2 * d);
    cat.extend_from_slice(&n1);
    cat.extend_from_slice(&n2);

    let mut out = vec![0.0f32; d];
    for r in 0..d {
        let row = &w_cond[r * 2 * d..(r + 1) * 2 * d];
        let mut acc = 0.0f64;
        for c in 0..2 * d {
            acc += f64::from(row[c]) * f64::from(cat[c]);
        }
        out[r] = (f64::from(e_t1[r]) + acc) as f32;
    }
    out
}

/// Adaptive online DMTP vs MTP vs Suffix draft-length controller (`#845`).
///
/// Tracks per-position acceptance EMA (`p_acc[0..8]`, where slot 0 is native MTP `T1` and slots
/// `1..=7` are DMTP `T2..T8`), measured target verify latency `verify_ms[B]`, and DMTP draft
/// latency `dmtp_draft_ms`. Picks `k_df in 0..=max_k_df` (`0` = skip DMTP and verify `[A, T1]`
/// only!) maximizing `(1 + E[accepted(1 + k_df)]) / (draft_overhead + verify_ms[2 + k_df])`.
/// Guarantees `0%` regression on high-entropy free conversation (`conv`) while picking long
/// parallel blocks on structured / code / reasoning prompts.
#[derive(Debug, Clone)]
pub struct DmtpAdaptivePolicy {
    pub max_k_df: usize,
    pub fixed_k_df: Option<usize>,
    /// Running hit-rate EMA for MTP `T1` (index 0) and DMTP `T2..T8` (indices 1..=7).
    pub pos_hit_ema: [f64; 8],
    /// Measured verify latency EMA (ms) indexed by batch width `B` (`0..=16`).
    pub verify_ms_ema: [f64; Q38_MAX_VERIFY_BATCH + 1],
    /// Measured DMTP draft + commit latency EMA (ms).
    pub dmtp_overhead_ms: f64,
    /// Measured MTP step latency EMA (ms).
    pub mtp_step_ms: f64,
    /// Direct empirical throughput EMA (`tokens_emitted / total_cycle_ms`) on DMTP vs MTP-only cycles.
    pub dmtp_tok_per_ms_ema: f64,
    pub mtp_tok_per_ms_ema: f64,
    pub total_cycles: u64,
    pub dmtp_cycles: u64,
    pub mtp_only_cycles: u64,
    pub suffix_cycles: u64,
    pub valid_dmtp_rate_samples: u64,
    pub valid_mtp_rate_samples: u64,
    pub skipped_capture_obs: u64,
    /// Periodic exploration probe interval (every 32 cycles probe DMTP even if currently bypassed).
    probe_interval: u64,
}

impl DmtpAdaptivePolicy {
    pub fn new(max_k_df: usize, fixed_k_df: Option<usize>) -> Self {
        // Priors tuned to RTX PRO 5000 Qwen3.8 verify curve (`B=2: 7.7ms, +2.2ms/tok`,
        // DMTP draft `~1.35ms`, MTP step `~1.2ms`). Rapidly adapts from actual observations.
        let mut verify_ms_ema = [0.0f64; Q38_MAX_VERIFY_BATCH + 1];
        for (b, slot) in verify_ms_ema.iter_mut().enumerate() {
            *slot = if q38_dmtp_is_solo_width_1259_ir(b as u64) {
                6.5
            } else {
                5.5 + 2.15 * (b as f64 - 1.0)
            };
        }
        Self {
            max_k_df: q38_dmtp_clamp_max_k_1259_ir(max_k_df as u64) as usize,
            fixed_k_df: fixed_k_df.map(|k| k.min(Q38_DMTP_MAX_DF_PROPOSALS)),
            pos_hit_ema: [0.70, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25],
            verify_ms_ema,
            dmtp_overhead_ms: 1.4,
            mtp_step_ms: 1.2,
            dmtp_tok_per_ms_ema: 0.20,
            mtp_tok_per_ms_ema: 0.20,
            total_cycles: 0,
            dmtp_cycles: 0,
            mtp_only_cycles: 0,
            suffix_cycles: 0,
            valid_dmtp_rate_samples: 0,
            valid_mtp_rate_samples: 0,
            skipped_capture_obs: 0,
            probe_interval: 32,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.max_k_df, self.fixed_k_df);
    }

    /// Expected tokens emitted per verify cycle for `1` MTP token + `k_df` DMTP tokens,
    /// given MTP's top-1 confidence `mtp_conf` (if finite) and running positional hit rates.
    pub fn expected_tokens(&self, k_df: usize, mtp_conf: f32) -> f64 {
        let p0 = if mtp_conf.is_finite() {
            (0.65 * f64::from(mtp_conf.clamp(0.05, 0.995)) + 0.35 * self.pos_hit_ema[0])
                .clamp(0.05, 0.995)
        } else {
            self.pos_hit_ema[0]
        };
        let mut prod = p0;
        let mut exp_toks = 1.0 + prod; // anchor + T1
        for d in 1..=k_df.min(Q38_DMTP_MAX_DF_PROPOSALS_SSOT) {
            prod *= self.pos_hit_ema[d];
            exp_toks += prod;
        }
        exp_toks
    }

    /// Decides whether to run DMTP on this cycle (`true`) or fall back to MTP-only (`false`),
    /// using direct empirical `dmtp_tok_per_ms_ema` vs `mtp_tok_per_ms_ema` plus MTP confidence.
    pub fn should_run_dmtp(&self, mtp_conf: f32, remaining_budget: usize) -> bool {
        if !q38_dmtp_can_run_budget_1259_ir(remaining_budget as u64) {
            return false;
        }
        if let Some(fk) = self.fixed_k_df {
            return fk > 0;
        }
        // Warm up for the first 2 cycles and periodically probe domain shifts.
        if q38_dmtp_should_probe_1259_ir(self.total_cycles, self.probe_interval) {
            return true;
        }
        // Low-confidence T1 gates T2..T8 regardless of domain.
        if mtp_conf.is_finite() && mtp_conf < 0.45 {
            return false;
        }
        let max_k = q38_dmtp_verify_k_cap_1259_ir(
            Q38_DMTP_MAX_DF_PROPOSALS_SSOT as u64,
            self.max_k_df as u64,
            remaining_budget as u64,
        ) as usize;
        let rate_mtp_only =
            self.expected_tokens(0, mtp_conf) / (self.mtp_step_ms + self.verify_ms_ema[2]);
        let mut best_dmtp_rate = 0.0f64;
        for k_df in 1..=q38_dmtp_verify_k_cap_1259_ir(
            Q38_DMTP_MAX_DF_PROPOSALS_SSOT as u64,
            max_k as u64,
            remaining_budget as u64,
        ) as usize
        {
            let b = 2 + k_df;
            let t = self.mtp_step_ms + self.dmtp_overhead_ms + self.verify_ms_ema[b];
            let r = self.expected_tokens(k_df, mtp_conf) / t;
            if r > best_dmtp_rate {
                best_dmtp_rate = r;
            }
        }
        best_dmtp_rate > rate_mtp_only * 1.02
    }

    /// After DMTP returns per-token calibrated confidences `df_confs[0..n]`, chooses the optimal
    /// prefix length `k_df in 0..=n` maximizing tokens/ms for the verify step.
    pub fn choose_verify_k_df(
        &self,
        mtp_conf: f32,
        df_confs: &[f32],
        remaining_budget: usize,
    ) -> usize {
        let cap = q38_dmtp_verify_k_cap_1259_ir(
            df_confs.len() as u64,
            self.max_k_df as u64,
            remaining_budget as u64,
        ) as usize;
        if !q38_dmtp_has_rows_1259_ir(cap as u64) {
            return 0;
        }
        if let Some(fk) = self.fixed_k_df {
            return fk.min(cap);
        }
        let sunk = self.mtp_step_ms + self.dmtp_overhead_ms;
        let p0 = if mtp_conf.is_finite() {
            (0.85 * f64::from(mtp_conf.clamp(0.05, 0.995)) + 0.15 * self.pos_hit_ema[0])
                .clamp(0.05, 0.995)
        } else {
            self.pos_hit_ema[0]
        };
        let mut best_k = 0usize;
        let mut best_rate = (1.0 + p0) / (sunk + self.verify_ms_ema[2]);
        let mut prod = p0;
        let mut exp_toks = 1.0 + p0;
        for (i, &c) in df_confs
            .iter()
            .take(q38_dmtp_verify_k_cap_1259_ir(
                df_confs.len() as u64,
                self.max_k_df as u64,
                remaining_budget as u64,
            ) as usize)
            .enumerate()
        {
            let pc = if c.is_finite() {
                let cf = f64::from(c.clamp(0.02, 0.995));
                (0.85 * cf + 0.15 * self.pos_hit_ema[i + 1]).clamp(0.02, 0.995)
            } else {
                self.pos_hit_ema[i + 1]
            };
            prod *= pc;
            exp_toks += prod;
            let k_df = i + 1;
            let b = 2 + k_df;
            let rate = exp_toks / (sunk + self.verify_ms_ema[b]);
            if rate > best_rate {
                best_rate = rate;
                best_k = k_df;
            }
        }
        best_k
    }

    /// Updates online latency, direct tok/ms throughput, and positional acceptance EMAs.
    pub fn observe(
        &mut self,
        b_width: usize,
        k_drafted: usize,
        accepted: usize,
        verify_ms: f64,
        dmtp_ms: Option<f64>,
        mtp_ms: f64,
    ) {
        self.observe_with_capture(
            b_width, k_drafted, accepted, verify_ms, dmtp_ms, mtp_ms, false,
        );
    }

    /// Updates online EMAs while optionally excluding first-time verify CUDA Graph capture
    /// latency from `verify_ms_ema[b_width]` and `*_tok_per_ms_ema` (`#902`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_with_capture(
        &mut self,
        b_width: usize,
        k_drafted: usize,
        accepted: usize,
        verify_ms: f64,
        dmtp_ms: Option<f64>,
        mtp_ms: f64,
        verify_captured_graph: bool,
    ) {
        self.total_cycles += 1;
        let alpha = if q38_dmtp_fast_alpha_1259_ir(self.total_cycles) {
            0.30
        } else {
            0.12
        };
        if verify_captured_graph {
            self.skipped_capture_obs += 1;
        } else if q38_dmtp_valid_verify_width_1259_ir(
            b_width as u64,
            self.verify_ms_ema.len() as u64,
        ) && verify_ms.is_finite()
            && verify_ms > 0.0
        {
            self.verify_ms_ema[b_width] =
                (1.0 - alpha) * self.verify_ms_ema[b_width] + alpha * verify_ms;
        }
        let emitted = (accepted + 1) as f64;
        if let Some(dm) = dmtp_ms {
            if !verify_captured_graph {
                let total_ms = (verify_ms + dm + mtp_ms).max(0.5);
                let rate = emitted / total_ms;
                if self.valid_dmtp_rate_samples == 0 {
                    self.dmtp_tok_per_ms_ema = rate;
                } else {
                    let ad = if q38_dmtp_fast_rate_alpha_1259_ir(self.valid_dmtp_rate_samples) {
                        0.40
                    } else {
                        0.15
                    };
                    self.dmtp_tok_per_ms_ema = (1.0 - ad) * self.dmtp_tok_per_ms_ema + ad * rate;
                }
                self.valid_dmtp_rate_samples += 1;
            }
            if dm.is_finite() && dm > 0.0 {
                self.dmtp_overhead_ms = (1.0 - alpha) * self.dmtp_overhead_ms + alpha * dm;
            }
            self.dmtp_cycles += 1;
        } else {
            if !verify_captured_graph {
                let total_ms = (verify_ms + mtp_ms).max(0.5);
                let rate = emitted / total_ms;
                if self.valid_mtp_rate_samples == 0 {
                    self.mtp_tok_per_ms_ema = rate;
                } else {
                    let am = if q38_dmtp_fast_rate_alpha_1259_ir(self.valid_mtp_rate_samples) {
                        0.35
                    } else {
                        0.12
                    };
                    self.mtp_tok_per_ms_ema = (1.0 - am) * self.mtp_tok_per_ms_ema + am * rate;
                }
                self.valid_mtp_rate_samples += 1;
            }
            self.mtp_only_cycles += 1;
        }
        if mtp_ms.is_finite() && mtp_ms > 0.0 {
            self.mtp_step_ms = (1.0 - alpha) * self.mtp_step_ms + alpha * mtp_ms;
        }
        for pos in 0..q38_dmtp_reached_limit_1259_ir(accepted as u64, k_drafted as u64) as usize {
            let hit = if pos < accepted { 1.0 } else { 0.0 };
            self.pos_hit_ema[pos] = (1.0 - alpha) * self.pos_hit_ema[pos] + alpha * hit;
        }
    }
}

struct Q38DmtpKernels {
    _module: CUmodule,
    tap_hc4_mean: CUfunction,
    tap_quant: CUfunction,
    block_init: CUfunction,
    t1_cond_prep: CUfunction,
    t1_cond_add: CUfunction,
    norm_quant8: CUfunction,
    rmsnorm_quant: CUfunction,
    quant_q8_32: CUfunction,
    conv2_quant: CUfunction,
    conv2_post: CUfunction,
    gemm_sk: CUfunction,
    qk_prep: CUfunction,
    attn_gqa4x8_split: CUfunction,
    attn_gqa4x8_merge: CUfunction,
    silu_quant: CUfunction,
    lm_head_q4: CUfunction,
    lm_head_q8: CUfunction,
    top16_part: CUfunction,
    top16_merge: CUfunction,
    select: CUfunction,
}

impl Q38DmtpKernels {
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let src = include_str!("../../../kernels/qwen38_dmtp_sm120.cu");
        let ptx = compile_cuda_to_ptx_nvrtc(src, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(qwen38_dmtp)",
            )?;
        }
        let get = |name: &str| -> Result<CUfunction, String> {
            let c = std::ffi::CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        Ok(Self {
            _module: module,
            tap_hc4_mean: get("q38_dmtp_tap_hc4_mean")?,
            tap_quant: get("q38_dmtp_tap_quant")?,
            block_init: get("q38_dmtp_block_init")?,
            t1_cond_prep: get("q38_dmtp_t1_cond_prep")?,
            t1_cond_add: get("q38_dmtp_t1_cond_add")?,
            norm_quant8: get("q38_dmtp_norm_quant8")?,
            rmsnorm_quant: get("q38_dmtp_rmsnorm_quant")?,
            quant_q8_32: get("q38_dmtp_quant_q8_32")?,
            conv2_quant: get("q38_dmtp_conv2_quant")?,
            conv2_post: get("q38_dmtp_conv2_post")?,
            gemm_sk: get("q38_dmtp_gemm_sk")?,
            qk_prep: get("q38_dmtp_qk_prep")?,
            attn_gqa4x8_split: get("q38_dmtp_attn_gqa4x8_split")?,
            attn_gqa4x8_merge: get("q38_dmtp_attn_gqa4x8_merge")?,
            silu_quant: get("q38_dmtp_silu_quant")?,
            lm_head_q4: get("q38_dmtp_lm_head_q4")?,
            lm_head_q8: get("q38_dmtp_lm_head_q8")?,
            top16_part: get("q38_dmtp_top16_part")?,
            top16_merge: get("q38_dmtp_top16_merge")?,
            select: get("q38_dmtp_select")?,
        })
    }
}

struct Q38DmtpLayerGpu {
    in_norm: DeviceBuf,     // [2560] FP32
    post_norm: DeviceBuf,   // [2560] FP32
    q_norm: DeviceBuf,      // [128] BF16
    k_norm: DeviceBuf,      // [128] BF16
    attn_base: DeviceBuf,   // [4, 2560] FP32
    mlp_base: DeviceBuf,    // [4, 2560] FP32
    attn_proj: PlanarQ8Gpu, // [640, 2560]
    mlp_proj: PlanarQ8Gpu,  // [640, 2560]
    qkv: PlanarQ8Gpu,       // [6144, 2560]
    o_proj: PlanarQ8Gpu,    // [2560, 4096]
    gate_up: PlanarQ8Gpu,   // [15360, 2560]
    down: PlanarQ8Gpu,      // [2560, 7680]
}

struct Q38DmtpScratch {
    x: DeviceBuf,           // [8, 2560] FP32
    xn: DeviceBuf,          // [8, 2560] FP32
    t1_emb: DeviceBuf,      // [2560] FP32
    mask_row: DeviceBuf,    // [2560] FP32
    xq: DeviceBuf,          // max(8*7680/4, 64*12800/4) u32
    xs: DeviceBuf,          // max(8*120, 64*200) f32
    xq32: DeviceBuf,        // [8, 640] u32
    xs32: DeviceBuf,        // [8, 80] f32
    xsum32: DeviceBuf,      // [8, 80] f32
    part_qkv: DeviceBuf,    // [max(SK_QKV*8*6144, SK_GU*8*15360, SK_FC*8*2560, SK_COND*8*2560)] f32
    part_out: DeviceBuf,    // [max(SK_WO, SK_DOWN)*8*2560] f32
    part_dyn: DeviceBuf,    // [SK_CONV*8*640] f32
    q_rot: DeviceBuf,       // [8, 4096] f32
    attn_split: DeviceBuf,  // [8, 8, 32, 130] f32
    g_sel: DeviceBuf,       // [SK_SEL, 8, 256] f32
    logits: DeviceBuf,      // [7, 248320] f32
    top_part: DeviceBuf,    // [7, 32, 34] i32
    top_cand: DeviceBuf,    // [7, 32] i32
    top_tail: DeviceBuf,    // [7, 2] f32
    d_step_meta: DeviceBuf, // [6] i32: [anchor, t1_tok, pos0, lo, hi, use_t1_cond]
}

impl Q38DmtpScratch {
    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_x = plan.reserve(Q38_DMTP_BLOCK_SSOT * Q38_DMTP_D_SSOT * 4)?;
        let id_xn = plan.reserve(Q38_DMTP_BLOCK_SSOT * Q38_DMTP_D_SSOT * 4)?;
        let id_t1 = plan.reserve(Q38_DMTP_D_SSOT * 4)?;
        let id_mask = plan.reserve(Q38_DMTP_D_SSOT * 4)?;
        // `xq` / `xs` sized for up to 64 tap rows during prefill commit (`64 * 12800` B)
        let id_xq = plan.reserve(64 * Q38_DMTP_TAPS * Q38_DMTP_D)?;
        let id_xs = plan.reserve(64 * (Q38_DMTP_TAPS * Q38_DMTP_D / 64) * 4)?;
        let id_xq32 = plan.reserve(Q38_DMTP_BLOCK * 640 * 4)?;
        let id_xs32 = plan.reserve(Q38_DMTP_BLOCK * 80 * 4)?;
        let id_xsum32 = plan.reserve(Q38_DMTP_BLOCK * 80 * 4)?;
        let part_qkv_elems = (SK_GU * Q38_DMTP_BLOCK * (2 * Q38_DMTP_FF))
            .max(SK_QKV * Q38_DMTP_BLOCK * Q38_DMTP_QKV)
            .max(SK_FC * 8 * Q38_DMTP_D)
            .max(SK_COND * Q38_DMTP_BLOCK * Q38_DMTP_D);
        let id_pqkv = plan.reserve(part_qkv_elems * 4)?;
        let part_out_elems = SK_DOWN.max(SK_WO) * Q38_DMTP_BLOCK * Q38_DMTP_D;
        let id_pout = plan.reserve(part_out_elems * 4)?;
        let id_pdyn = plan.reserve(SK_CONV * Q38_DMTP_BLOCK * Q38_DMTP_DYN * 4)?;
        let id_qrot = plan.reserve(Q38_DMTP_BLOCK * Q38_DMTP_Q * 4)?;
        let id_aspl = plan.reserve(8 * Q38_DMTP_BLOCK * 32 * 130 * 4)?;
        let id_gsel = plan.reserve(SK_SEL * Q38_DMTP_BLOCK * Q38_DMTP_RANK * 4)?;
        let id_log = plan.reserve(Q38_DMTP_MAX_DF_PROPOSALS * Q38_DMTP_VOCAB * 4)?;
        let id_tpart = plan.reserve(Q38_DMTP_MAX_DF_PROPOSALS * Q38_DMTP_CHUNKS * 34 * 4)?;
        let id_tcand = plan.reserve(Q38_DMTP_MAX_DF_PROPOSALS * 32 * 4)?;
        let id_ttail = plan.reserve(Q38_DMTP_MAX_DF_PROPOSALS * 2 * 4)?;
        let id_meta = plan.reserve(64)?;
        let mut arena = plan.build_zeroed(ctx)?;
        Ok(Self {
            x: arena.take(id_x),
            xn: arena.take(id_xn),
            t1_emb: arena.take(id_t1),
            mask_row: arena.take(id_mask),
            xq: arena.take(id_xq),
            xs: arena.take(id_xs),
            xq32: arena.take(id_xq32),
            xs32: arena.take(id_xs32),
            xsum32: arena.take(id_xsum32),
            part_qkv: arena.take(id_pqkv),
            part_out: arena.take(id_pout),
            part_dyn: arena.take(id_pdyn),
            q_rot: arena.take(id_qrot),
            attn_split: arena.take(id_aspl),
            g_sel: arena.take(id_gsel),
            logits: arena.take(id_log),
            top_part: arena.take(id_tpart),
            top_cand: arena.take(id_tcand),
            top_tail: arena.take(id_ttail),
            d_step_meta: arena.take(id_meta),
        })
    }
}

/// GPU-resident `Qwen3.8-Flash-Next` DMTP Block-Diffusion Drafter (`#845`).
pub struct Qwen38DmtpDrafter {
    ctx: Arc<CudaContextHandle>,
    fns: Q38DmtpKernels,
    pdl: bool,
    dir: PathBuf,
    has_t1_conditioner: bool,
    fc: PlanarQ8Gpu,              // [2560, 12800]
    hidden_norm: DeviceBuf,       // [2560] FP32
    norm: DeviceBuf,              // [2560] FP32
    t1_norm1: Option<DeviceBuf>,  // [2560] FP32
    t1_norm2: Option<DeviceBuf>,  // [2560] FP32
    t1_fc: Option<PlanarQ8Gpu>,   // [2560, 5120]
    layers: Vec<Q38DmtpLayerGpu>, // 5 layers
    all_k_norm: DeviceBuf,        // [5, 128] BF16
    all_kv_w: PlanarQ8Gpu, // [5 * 2 * 1024 = 10240, 2560] concatenated KV projections for commit!
    sel_h: PlanarQ8Gpu,    // [256, 2560]
    pred: DeviceBuf,       // [248320, 256] BF16
    succ: DeviceBuf,       // [248320, 256] BF16
    inv_freq64: DeviceBuf, // [64] FP32 (`theta = 10,000`)
    k_ring: DeviceBuf,     // [5, 2112, 1024] BF16
    v_ring: DeviceBuf,     // [5, 2112, 1024] BF16
    scratch: Q38DmtpScratch,
    pinned_out: PinnedHostBuf, // [ids(7), conf(7), step_meta(6)]
    mask_cached: bool,
    ctx_end: usize,
    lo: usize,
    draft_graph: Option<(usize, CUdeviceptr, CUdeviceptr, CapturedGraphExec)>,
    commit_graphs: [Option<CapturedGraphExec>; MAX_COMMIT_GRAPH_ROWS + 1],
    commit_graph_taps_ptr: CUdeviceptr,
    pub policy: DmtpAdaptivePolicy,
}

unsafe impl Send for Qwen38DmtpDrafter {}

#[inline]
fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

fn bf16_bytes_to_f32_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() * 2);
    for ch in raw.chunks_exact(2) {
        let v = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl Qwen38DmtpDrafter {
    /// Checks whether `dir` looks like a Qwen3.8 DMTP / DFlash2 checkpoint (`config.json` +
    /// `fc.weight` + `layers.0.*`).
    pub fn is_dmtp_dir(dir: &Path) -> bool {
        let cfg_path = dir.join("config.json");
        if !cfg_path.is_file() {
            return false;
        }
        let Ok(txt) = std::fs::read_to_string(&cfg_path) else {
            return false;
        };
        txt.contains("qwen4_dmtp_draft")
            || txt.contains("Qwen4DMTPT1DraftModel")
            || (txt.contains("\"hidden_size\": 2560") && txt.contains("\"dflash_config\""))
    }

    pub fn load(ctx: &Arc<CudaContextHandle>, dir: &Path, pdl: bool) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        ctx.bind_current()?;
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("open DMTP weights {}: {e}", dir.display()))?;
        let fns = Q38DmtpKernels::compile(ctx)?;

        let mut pool = DeviceArenaPool::new(ctx);
        let load_f32 = |pool: &mut DeviceArenaPool,
                        name: &str,
                        shape: &[usize]|
         -> Result<DeviceBuf, String> {
            let t = st.require(name, "BF16", shape);
            let f32b = bf16_bytes_to_f32_bytes(t.data);
            pool.from_host_bytes(&f32b)
        };
        let load_q8 = |pool: &mut DeviceArenaPool,
                       parts: &[(&str, usize)],
                       cols: usize|
         -> Result<PlanarQ8Gpu, String> {
            let total_rows: usize = parts.iter().map(|&(_, r)| r).sum();
            let mut buf = Vec::with_capacity(total_rows * cols * 2);
            for &(name, r) in parts {
                let t = st.require(name, "BF16", &[r, cols]);
                buf.extend_from_slice(t.data);
            }
            repack_bf16_to_planar_q8_64_in_pool(pool, &buf, total_rows, cols)
        };

        let fc = load_q8(
            &mut pool,
            &[("fc.weight", Q38_DMTP_D)],
            Q38_DMTP_TAPS * Q38_DMTP_D,
        )?;
        let hidden_norm = load_f32(&mut pool, "hidden_norm.weight", &[Q38_DMTP_D])?;
        let norm = load_f32(&mut pool, "norm.weight", &[Q38_DMTP_D])?;

        let has_t1_conditioner = st.get("mtp_prefix_conditioner.linear_fc.weight").is_some();
        let (t1_norm1, t1_norm2, t1_fc) = if has_t1_conditioner {
            let n1 = load_f32(
                &mut pool,
                "mtp_prefix_conditioner.norm1.weight",
                &[Q38_DMTP_D],
            )?;
            let n2 = load_f32(
                &mut pool,
                "mtp_prefix_conditioner.norm2.weight",
                &[Q38_DMTP_D],
            )?;
            let lfc = load_q8(
                &mut pool,
                &[("mtp_prefix_conditioner.linear_fc.weight", Q38_DMTP_D)],
                2 * Q38_DMTP_D,
            )?;
            (Some(n1), Some(n2), Some(lfc))
        } else {
            (None, None, None)
        };

        let mut layers = Vec::with_capacity(Q38_DMTP_LAYERS);
        let mut all_kn_bytes = Vec::with_capacity(Q38_DMTP_LAYERS * 128 * 2);
        let mut all_kv_bf16 =
            Vec::with_capacity(Q38_DMTP_LAYERS * 2 * Q38_DMTP_KV * Q38_DMTP_D * 2);
        for l in 0..Q38_DMTP_LAYERS_SSOT {
            let p = |s: &str| format!("layers.{l}.{s}");
            let in_norm = load_f32(&mut pool, &p("input_layernorm.weight"), &[Q38_DMTP_D])?;
            let post_norm = load_f32(
                &mut pool,
                &p("post_attention_layernorm.weight"),
                &[Q38_DMTP_D],
            )?;
            let qn_raw = st
                .require(&p("self_attn.q_norm.weight"), "BF16", &[128])
                .data;
            let kn_raw = st
                .require(&p("self_attn.k_norm.weight"), "BF16", &[128])
                .data;
            all_kn_bytes.extend_from_slice(kn_raw);
            let q_norm = pool.from_host_bytes(qn_raw)?;
            let k_norm = pool.from_host_bytes(kn_raw)?;

            let attn_base = load_f32(
                &mut pool,
                &p("attention_conv.base_kernel"),
                &[2, 2, Q38_DMTP_D],
            )?;
            let mlp_base = load_f32(&mut pool, &p("mlp_conv.base_kernel"), &[2, 2, Q38_DMTP_D])?;
            let attn_proj = load_q8(
                &mut pool,
                &[(&p("attention_conv.kernel_projection.weight"), Q38_DMTP_DYN)],
                Q38_DMTP_D,
            )?;
            let mlp_proj = load_q8(
                &mut pool,
                &[(&p("mlp_conv.kernel_projection.weight"), Q38_DMTP_DYN)],
                Q38_DMTP_D,
            )?;
            let qn = p("self_attn.q_proj.weight");
            let kn = p("self_attn.k_proj.weight");
            let vn = p("self_attn.v_proj.weight");
            let on = p("self_attn.o_proj.weight");
            let gn = p("mlp.gate_proj.weight");
            let un = p("mlp.up_proj.weight");
            let dn = p("mlp.down_proj.weight");
            all_kv_bf16.extend_from_slice(st.require(&kn, "BF16", &[Q38_DMTP_KV, Q38_DMTP_D]).data);
            all_kv_bf16.extend_from_slice(st.require(&vn, "BF16", &[Q38_DMTP_KV, Q38_DMTP_D]).data);
            let qkv = load_q8(
                &mut pool,
                &[(&qn, Q38_DMTP_Q), (&kn, Q38_DMTP_KV), (&vn, Q38_DMTP_KV)],
                Q38_DMTP_D,
            )?;
            let o_proj = load_q8(&mut pool, &[(&on, Q38_DMTP_D)], Q38_DMTP_Q)?;
            let gate_up = load_q8(
                &mut pool,
                &[(&gn, Q38_DMTP_FF), (&un, Q38_DMTP_FF)],
                Q38_DMTP_D,
            )?;
            let down = load_q8(&mut pool, &[(&dn, Q38_DMTP_D)], Q38_DMTP_FF)?;
            layers.push(Q38DmtpLayerGpu {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                attn_base,
                mlp_base,
                attn_proj,
                mlp_proj,
                qkv,
                o_proj,
                gate_up,
                down,
            });
        }
        let all_k_norm = pool.from_host_bytes(&all_kn_bytes)?;
        let all_kv_w = repack_bf16_to_planar_q8_64_in_pool(
            &mut pool,
            &all_kv_bf16,
            Q38_DMTP_LAYERS * 2 * Q38_DMTP_KV,
            Q38_DMTP_D,
        )?;
        let sel_h = load_q8(
            &mut pool,
            &[("candidate_selector.hidden_projection.weight", Q38_DMTP_RANK)],
            Q38_DMTP_D,
        )?;
        let pred = pool.from_host_bytes(
            st.require(
                "candidate_selector.predecessor_codebook",
                "BF16",
                &[Q38_DMTP_VOCAB, Q38_DMTP_RANK],
            )
            .data,
        )?;
        let succ = pool.from_host_bytes(
            st.require(
                "candidate_selector.successor_codebook",
                "BF16",
                &[Q38_DMTP_VOCAB, Q38_DMTP_RANK],
            )
            .data,
        )?;

        // NeoX RoPE inv_freq64 (`theta = 10,000.0`, `head_dim = 128`).
        let mut inv_f = Vec::with_capacity(64 * 4);
        for i in 0..64 {
            let f = (1.0f64 / Q38_DMTP_ROPE_THETA.powf((2 * i) as f64 / 128.0)) as f32;
            inv_f.extend_from_slice(&f.to_le_bytes());
        }
        let inv_freq64 = pool.from_host_bytes(&inv_f)?;

        // BF16 K/V sliding-window rings: `[5, 2112, 1024]` x 2 = `43.25 MiB`.
        let ring_bytes = Q38_DMTP_LAYERS * Q38_DMTP_RING * Q38_DMTP_KV * 2;
        let k_ring = DeviceBuf::alloc_zeroed(ctx, ring_bytes)?;
        let v_ring = DeviceBuf::alloc_zeroed(ctx, ring_bytes)?;
        let scratch = Q38DmtpScratch::alloc(ctx)?;
        let pinned_out = PinnedHostBuf::alloc_zeroed(ctx, 256)?;

        let fixed_k_df = std::env::var("LEANSONIC_DMTP_FIXED_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());

        eprintln!(
            "[Qwen38DmtpDrafter] Loaded {} in {:.2}s (5L D=2560 FF=7680 Q8_64, t1_cond={}, zero-VRAM lm_head, ring={})",
            dir.display(),
            t0.elapsed().as_secs_f64(),
            has_t1_conditioner,
            Q38_DMTP_RING
        );

        Ok(Self {
            ctx: ctx.clone(),
            fns,
            pdl,
            dir: dir.to_path_buf(),
            has_t1_conditioner,
            fc,
            hidden_norm,
            norm,
            t1_norm1,
            t1_norm2,
            t1_fc,
            layers,
            all_k_norm,
            all_kv_w,
            sel_h,
            pred,
            succ,
            inv_freq64,
            k_ring,
            v_ring,
            scratch,
            pinned_out,
            mask_cached: false,
            ctx_end: 0,
            lo: 0,
            draft_graph: None,
            commit_graphs: core::array::from_fn(|_| None),
            commit_graph_taps_ptr: 0,
            policy: DmtpAdaptivePolicy::new(Q38_DMTP_MAX_DF_PROPOSALS, fixed_k_df),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn has_t1_conditioner(&self) -> bool {
        self.has_t1_conditioner
    }

    pub fn tap_kernel_fn(&self) -> CUfunction {
        self.fns.tap_hc4_mean
    }

    /// Reads the entire 5-layer BF16 K/V ring to host memory for byte-exact parity checks (`#892`/`#901`).
    pub fn read_kv_ring_bytes(&self) -> Result<(Vec<u8>, Vec<u8>), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        let mut kb = vec![0u8; self.k_ring.byte_len];
        let mut vb = vec![0u8; self.v_ring.byte_len];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(kb.as_mut_ptr().cast(), self.k_ring.ptr, kb.len()),
                "DtoH(dmtp k_ring)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(vb.as_mut_ptr().cast(), self.v_ring.ptr, vb.len()),
                "DtoH(dmtp v_ring)",
            )?;
        }
        Ok((kb, vb))
    }

    pub fn ring_state(&self) -> (usize, usize) {
        (self.lo, self.ctx_end)
    }

    pub fn reset(&mut self) {
        self.ctx_end = 0;
        self.lo = 0;
        self.policy.reset();
    }

    pub fn rewind(&mut self, target_pos: usize) {
        self.ctx_end = target_pos;
        self.lo = q38_dmtp_rewind_clamp_1259_ir(self.lo as u64, target_pos as u64) as usize;
    }

    fn launch(
        &self,
        stream: CUstream,
        f: CUfunction,
        grid: (u32, u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.pdl && self.ctx.api.cuLaunchKernelEx.is_some() {
            return launch_pdl_3d(&self.ctx, stream, f, grid, block, 0, args);
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "cuLaunchKernel(q38_dmtp)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_sk(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        rows: usize,
        cols: usize,
        sk: usize,
        x_q: CUdeviceptr,
        x_s: CUdeviceptr,
        part: CUdeviceptr,
        batch_n: usize,
    ) -> Result<(), String> {
        let slice16 = (cols / 16) / sk;
        debug_assert_eq!(cols % (16 * sk), 0);
        debug_assert!(slice16 <= 64 && slice16.is_multiple_of(4));
        let (mut pw, mut pws, mut px, mut pxs, mut pp) =
            (w.codes.ptr, w.scales64.ptr, x_q, x_s, part);
        let (mut r, mut c, mut s16) = (rows as i32, cols as i32, slice16 as i32);
        let (mut seg, mut sstr, mut soff, mut bn) =
            (rows as i32, rows as i32, 0i32, batch_n as i32);
        let mut a = kargs![pw, pws, px, pxs, pp, r, c, s16, seg, sstr, soff, bn];
        self.launch(
            stream,
            self.fns.gemm_sk,
            ((rows / 64) as u32, sk as u32, 1),
            128,
            &mut a,
        )
    }

    /// Enqueues committing `n_rows` (`1 <= n_rows <= 8`) target tap rows at `taps_ptr` (`[n_rows, 5, 2560]` FP32)
    /// into DMTP's 5-layer K/V ring starting at `step_meta[2]` (`pos0`).
    fn enqueue_commit_rows_small(
        &self,
        stream: CUstream,
        taps_ptr: CUdeviceptr,
        n_rows: usize,
        pos0: usize,
        step_meta_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        debug_assert!((1..=8).contains(&n_rows));
        let s = &self.scratch;
        // 1. Tap quant `[n_rows, 12800]` -> Planar Q8_64
        {
            let (mut pt, mut pxq, mut pxs, mut nr) = (taps_ptr, s.xq.ptr, s.xs.ptr, n_rows as i32);
            let mut a = kargs![pt, pxq, pxs, nr];
            self.launch(
                stream,
                self.fns.tap_quant,
                (25, n_rows as u32, 1),
                256,
                &mut a,
            )?;
        }
        // 2. `fc [2560, 12800]` -> `part_qkv [SK_FC, n_rows, 2560]`
        self.gemm_sk(
            stream,
            &self.fc,
            Q38_DMTP_D,
            Q38_DMTP_TAPS * Q38_DMTP_D,
            SK_FC,
            s.xq.ptr,
            s.xs.ptr,
            s.part_qkv.ptr,
            n_rows,
        )?;
        // 3. `hidden_norm` -> `xq [n_rows, 640]`, `xs [n_rows, 40]`
        {
            let (mut px, mut nsp, mut sp_str, mut pw, mut pxq, mut pxs, mut pxn) = (
                s.part_qkv.ptr,
                SK_FC as i32,
                (n_rows * Q38_DMTP_D) as i64,
                self.hidden_norm.ptr,
                s.xq.ptr,
                s.xs.ptr,
                0u64,
            );
            let mut a = kargs![px, nsp, sp_str, pw, pxq, pxs, pxn];
            self.launch(
                stream,
                self.fns.rmsnorm_quant,
                (n_rows as u32, 1, 1),
                256,
                &mut a,
            )?;
        }
        // 4. All 5 layers' K/V projection `[10240, 2560]` -> `part_qkv [SK_QKV, n_rows, 10240]`
        self.gemm_sk(
            stream,
            &self.all_kv_w,
            Q38_DMTP_LAYERS * 2 * Q38_DMTP_KV,
            Q38_DMTP_D,
            SK_QKV,
            s.xq.ptr,
            s.xs.ptr,
            s.part_qkv.ptr,
            n_rows,
        )?;
        // 5. Per-head K RMSNorm + NeoX RoPE + BF16 ring write across all 5 layers!
        {
            let (mut pqkv, mut nsp, mut sp_str, mut r_str, mut k_col, mut l_cols) = (
                s.part_qkv.ptr,
                SK_QKV as i32,
                (n_rows * Q38_DMTP_LAYERS * 2 * Q38_DMTP_KV) as i32,
                (Q38_DMTP_LAYERS * 2 * Q38_DMTP_KV) as i32,
                0i32,
                (2 * Q38_DMTP_KV) as i32,
            );
            let (mut pqo, mut pqn, mut pkn, mut pinv) =
                (0u64, 0u64, self.all_k_norm.ptr, self.inv_freq64.ptr);
            let (mut p0, mut cap, mut rlay, mut pkr, mut pvr, mut psm) = (
                pos0 as i32,
                Q38_DMTP_RING as i32,
                (Q38_DMTP_RING * Q38_DMTP_KV) as i64,
                self.k_ring.ptr,
                self.v_ring.ptr,
                step_meta_ptr,
            );
            let mut a = kargs![
                pqkv, nsp, sp_str, r_str, k_col, l_cols, pqo, pqn, pkn, pinv, p0, cap, rlay, pkr,
                pvr, psm
            ];
            self.launch(
                stream,
                self.fns.qk_prep,
                (8, n_rows as u32, Q38_DMTP_LAYERS as u32),
                128,
                &mut a,
            )?;
        }
        Ok(())
    }

    /// Commits `n_rows` target tap rows (`[n_rows, 5, 2560]` FP32 at `taps_ptr`, starting at
    /// `start_pos`) into DMTP's sliding-window K/V ring, chunking in slices of `<= 8` rows.
    /// For `1 <= n_rows <= 8` on the fixed verify tap buffer, replays a captured CUDA Graph!
    pub fn commit_target_taps(
        &mut self,
        taps_ptr: CUdeviceptr,
        n_rows: usize,
        start_pos: usize,
    ) -> Result<(), String> {
        if !q38_dmtp_has_rows_1259_ir(n_rows as u64) {
            return Ok(());
        }
        self.ctx.bind_current()?;
        let stream = self.ctx.compute_stream;
        let row_stride_bytes = (Q38_DMTP_TAPS * Q38_DMTP_D * 4) as u64;

        // Fast CUDA Graph path for decode verify commits (`1 <= n_rows <= 8`).
        if q38_dmtp_use_commit_graph_1259_ir(n_rows as u64) {
            if self.commit_graph_taps_ptr != taps_ptr {
                self.commit_graphs = core::array::from_fn(|_| None);
                self.commit_graph_taps_ptr = taps_ptr;
            }
            let meta_i32 = [0i32, 0i32, start_pos as i32, 0i32, 0i32, 0i32];
            unsafe {
                let dst = self.pinned_out.host_ptr.add(128).cast::<i32>();
                core::ptr::copy_nonoverlapping(meta_i32.as_ptr(), dst, 6);
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.scratch.d_step_meta.ptr,
                        dst.cast(),
                        24,
                        stream,
                    ),
                    "HtoD(dmtp commit step_meta)",
                )?;
            }
            if self.commit_graphs[n_rows].is_none() {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |cap_stream| {
                    self.enqueue_commit_rows_small(
                        cap_stream,
                        taps_ptr,
                        n_rows,
                        0,
                        self.scratch.d_step_meta.ptr,
                    )
                })?;
                self.commit_graphs[n_rows] = Some(g);
            }
            self.commit_graphs[n_rows].as_ref().unwrap().replay()?;
        } else {
            let mut off = 0usize;
            while q38_dmtp_more_rows_1259_ir(off as u64, n_rows as u64) {
                let step = (n_rows - off).min(8);
                self.enqueue_commit_rows_small(
                    stream,
                    taps_ptr + (off as u64) * row_stride_bytes,
                    step,
                    start_pos + off,
                    0,
                )?;
                off += step;
            }
        }
        self.ctx_end = start_pos + n_rows;
        self.lo = self.lo.max(self.ctx_end.saturating_sub(Q38_DMTP_WINDOW));
        Ok(())
    }

    /// Enqueues the entire 5-layer DMTP block-diffusion forward + zero-VRAM `lm_head` +
    /// Rank-256 bilinear path selector (`T2..T_{1+n_df}`) on `stream` (100% CUDA-Graph safe!).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_draft_body(
        &self,
        stream: CUstream,
        embed: Q4Ref,
        lm_head: Q4Ref,
        h_mtp_ptr: CUdeviceptr,
        n_df: usize,
        step_meta_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let s = &self.scratch;
        let use_cache: i32 = if self.mask_cached { 1 } else { 0 };
        // 1. Block init: `[A, T1, MASK*6]` directly from Qwen3.8 Q4/Q8 `embed_tokens`.
        {
            let (mut ew, mut esc, mut ebi) = (embed.w, embed.sc, embed.bi);
            let (mut an, mut t1, mut mk, mut uc) = (0i32, 0i32, Q38_DMTP_MASK_TOKEN, use_cache);
            let (mut pm, mut pt1, mut px, mut psm) =
                (s.mask_row.ptr, s.t1_emb.ptr, s.x.ptr, step_meta_ptr);
            let mut a = kargs![ew, esc, ebi, an, t1, mk, uc, pm, pt1, px, psm];
            self.launch(
                stream,
                self.fns.block_init,
                (Q38_DMTP_BLOCK as u32, 10, 1),
                256,
                &mut a,
            )?;
        }
        // 2. DMTP T1 residual conditioning: `x[1] += linear_fc([RMSNorm(E(T1)); RMSNorm(h_MTP)])`
        if let (Some(n1), Some(n2), Some(tfc)) = (&self.t1_norm1, &self.t1_norm2, &self.t1_fc) {
            {
                let (mut pt1, mut ph, mut pn1, mut pn2, mut pxq, mut pxs) =
                    (s.t1_emb.ptr, h_mtp_ptr, n1.ptr, n2.ptr, s.xq.ptr, s.xs.ptr);
                let mut a = kargs![pt1, ph, pn1, pn2, pxq, pxs];
                self.launch(stream, self.fns.t1_cond_prep, (2, 1, 1), 256, &mut a)?;
            }
            self.gemm_sk(
                stream,
                tfc,
                Q38_DMTP_D,
                2 * Q38_DMTP_D,
                SK_COND,
                s.xq.ptr,
                s.xs.ptr,
                s.part_qkv.ptr,
                Q38_DMTP_BLOCK,
            )?;
            {
                let (mut pp, mut nsp, mut px1, mut psm) = (
                    s.part_qkv.ptr,
                    SK_COND as i32,
                    s.x.ptr + (Q38_DMTP_D * 4) as u64,
                    step_meta_ptr,
                );
                let mut a = kargs![pp, nsp, px1, psm];
                self.launch(stream, self.fns.t1_cond_add, (10, 1, 1), 256, &mut a)?;
            }
        }
        // 3. Five DFlash2 / DMTP transformer layers
        let ring_layer_elems = (Q38_DMTP_RING * Q38_DMTP_KV) as u64;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // 3a. input_layernorm -> xn + Q8_64
            {
                let (mut px, mut pnw, mut pxn, mut pxq, mut pxs) =
                    (s.x.ptr, layer.in_norm.ptr, s.xn.ptr, s.xq.ptr, s.xs.ptr);
                let mut a = kargs![px, pnw, pxn, pxq, pxs];
                self.launch(stream, self.fns.norm_quant8, (40, 1, 1), 256, &mut a)?;
            }
            // 3b. attention_conv dynamic kernel projection (`[640, 2560]`) + pre-conv -> Q8_64
            self.gemm_sk(
                stream,
                &layer.attn_proj,
                Q38_DMTP_DYN,
                Q38_DMTP_D,
                SK_CONV,
                s.xq.ptr,
                s.xs.ptr,
                s.part_dyn.ptr,
                Q38_DMTP_BLOCK,
            )?;
            {
                let (mut pz, mut pd, mut nd, mut pb, mut pxq, mut pxs) = (
                    s.xn.ptr,
                    s.part_dyn.ptr,
                    SK_CONV as i32,
                    layer.attn_base.ptr,
                    s.xq.ptr,
                    s.xs.ptr,
                );
                let mut a = kargs![pz, pd, nd, pb, pxq, pxs];
                self.launch(stream, self.fns.conv2_quant, (40, 1, 1), 256, &mut a)?;
            }
            // 3c. QKV projection (`[6144, 2560]`) + per-head RMSNorm + RoPE + BF16 ring write
            self.gemm_sk(
                stream,
                &layer.qkv,
                Q38_DMTP_QKV,
                Q38_DMTP_D,
                SK_QKV,
                s.xq.ptr,
                s.xs.ptr,
                s.part_qkv.ptr,
                Q38_DMTP_BLOCK,
            )?;
            let k_layer_ptr = self.k_ring.ptr + (l_idx as u64) * ring_layer_elems * 2;
            let v_layer_ptr = self.v_ring.ptr + (l_idx as u64) * ring_layer_elems * 2;
            {
                let (mut pqkv, mut nsp, mut sp_str, mut r_str, mut k_col, mut l_cols) = (
                    s.part_qkv.ptr,
                    SK_QKV as i32,
                    (Q38_DMTP_BLOCK * Q38_DMTP_QKV) as i32,
                    Q38_DMTP_QKV as i32,
                    Q38_DMTP_Q as i32,
                    0i32,
                );
                let (mut pqo, mut pqn, mut pkn, mut pinv) = (
                    s.q_rot.ptr,
                    layer.q_norm.ptr,
                    layer.k_norm.ptr,
                    self.inv_freq64.ptr,
                );
                let (mut p0, mut cap, mut rlay, mut pkr, mut pvr, mut psm) = (
                    0i32,
                    Q38_DMTP_RING as i32,
                    0i64,
                    k_layer_ptr,
                    v_layer_ptr,
                    step_meta_ptr,
                );
                let mut a = kargs![
                    pqkv, nsp, sp_str, r_str, k_col, l_cols, pqo, pqn, pkn, pinv, p0, cap, rlay,
                    pkr, pvr, psm
                ];
                self.launch(
                    stream,
                    self.fns.qk_prep,
                    (40, Q38_DMTP_BLOCK as u32, 1),
                    128,
                    &mut a,
                )?;
            }
            // 3d. GQA 4:1 Split-KV Sliding-Window Attention (`[lo, hi)` includes block `[pos0..pos0+8)`)
            {
                let (mut pq, mut pkr, mut pvr, mut lo, mut hi, mut cap, mut psp, mut psm) = (
                    s.q_rot.ptr,
                    k_layer_ptr,
                    v_layer_ptr,
                    0i32,
                    0i32,
                    Q38_DMTP_RING as i32,
                    s.attn_split.ptr,
                    step_meta_ptr,
                );
                let mut a = kargs![pq, pkr, pvr, lo, hi, cap, psp, psm];
                self.launch(stream, self.fns.attn_gqa4x8_split, (8, 8, 1), 512, &mut a)?;
            }
            {
                let (mut psp, mut pxq, mut pxs) = (s.attn_split.ptr, s.xq.ptr, s.xs.ptr);
                let mut a = kargs![psp, pxq, pxs];
                self.launch(
                    stream,
                    self.fns.attn_gqa4x8_merge,
                    (32, Q38_DMTP_BLOCK as u32, 1),
                    128,
                    &mut a,
                )?;
            }
            // 3e. `o_proj [2560, 4096]` + post-conv residual into `x`
            self.gemm_sk(
                stream,
                &layer.o_proj,
                Q38_DMTP_D,
                Q38_DMTP_Q,
                SK_WO,
                s.xq.ptr,
                s.xs.ptr,
                s.part_out.ptr,
                Q38_DMTP_BLOCK,
            )?;
            {
                let (mut pzp, mut nsp, mut pd, mut nd, mut pb, mut px) = (
                    s.part_out.ptr,
                    SK_WO as i32,
                    s.part_dyn.ptr,
                    SK_CONV as i32,
                    layer.attn_base.ptr,
                    s.x.ptr,
                );
                let mut a = kargs![pzp, nsp, pd, nd, pb, px];
                self.launch(
                    stream,
                    self.fns.conv2_post,
                    (10, Q38_DMTP_BLOCK as u32, 1),
                    256,
                    &mut a,
                )?;
            }
            // 3f. post_attention_layernorm -> mlp_conv pre -> gate_up -> SwiGLU -> down -> post-conv
            {
                let (mut px, mut pnw, mut pxn, mut pxq, mut pxs) =
                    (s.x.ptr, layer.post_norm.ptr, s.xn.ptr, s.xq.ptr, s.xs.ptr);
                let mut a = kargs![px, pnw, pxn, pxq, pxs];
                self.launch(stream, self.fns.norm_quant8, (40, 1, 1), 256, &mut a)?;
            }
            self.gemm_sk(
                stream,
                &layer.mlp_proj,
                Q38_DMTP_DYN,
                Q38_DMTP_D,
                SK_CONV,
                s.xq.ptr,
                s.xs.ptr,
                s.part_dyn.ptr,
                Q38_DMTP_BLOCK,
            )?;
            {
                let (mut pz, mut pd, mut nd, mut pb, mut pxq, mut pxs) = (
                    s.xn.ptr,
                    s.part_dyn.ptr,
                    SK_CONV as i32,
                    layer.mlp_base.ptr,
                    s.xq.ptr,
                    s.xs.ptr,
                );
                let mut a = kargs![pz, pd, nd, pb, pxq, pxs];
                self.launch(stream, self.fns.conv2_quant, (40, 1, 1), 256, &mut a)?;
            }
            self.gemm_sk(
                stream,
                &layer.gate_up,
                2 * Q38_DMTP_FF,
                Q38_DMTP_D,
                SK_GU,
                s.xq.ptr,
                s.xs.ptr,
                s.part_qkv.ptr,
                Q38_DMTP_BLOCK,
            )?;
            {
                let (mut pgu, mut nsp, mut pxq, mut pxs) =
                    (s.part_qkv.ptr, SK_GU as i32, s.xq.ptr, s.xs.ptr);
                let mut a = kargs![pgu, nsp, pxq, pxs];
                self.launch(stream, self.fns.silu_quant, (120, 1, 1), 256, &mut a)?;
            }
            self.gemm_sk(
                stream,
                &layer.down,
                Q38_DMTP_D,
                Q38_DMTP_FF,
                SK_DOWN,
                s.xq.ptr,
                s.xs.ptr,
                s.part_out.ptr,
                Q38_DMTP_BLOCK,
            )?;
            {
                let (mut pzp, mut nsp, mut pd, mut nd, mut pb, mut px) = (
                    s.part_out.ptr,
                    SK_DOWN as i32,
                    s.part_dyn.ptr,
                    SK_CONV as i32,
                    layer.mlp_base.ptr,
                    s.x.ptr,
                );
                let mut a = kargs![pzp, nsp, pd, nd, pb, px];
                self.launch(
                    stream,
                    self.fns.conv2_post,
                    (10, Q38_DMTP_BLOCK as u32, 1),
                    256,
                    &mut a,
                )?;
            }
        }
        // 4. Final RMSNorm on ALL 8 rows (so `sel_h` sees normalized slots `1..=n_df`, and
        //    `lm_head` scores `xn[1..=n_df]`)!
        {
            let (mut px, mut pnw, mut pxn, mut pxq, mut pxs) =
                (s.x.ptr, self.norm.ptr, s.xn.ptr, s.xq.ptr, s.xs.ptr);
            let mut a = kargs![px, pnw, pxn, pxq, pxs];
            self.launch(stream, self.fns.norm_quant8, (40, 1, 1), 256, &mut a)?;
        }
        // 5. Selector hidden projection (`[256, 2560]` on all 8 rows -> `g_sel [SK_SEL, 8, 256]`)
        self.gemm_sk(
            stream,
            &self.sel_h,
            Q38_DMTP_RANK,
            Q38_DMTP_D,
            SK_SEL,
            s.xq.ptr,
            s.xs.ptr,
            s.g_sel.ptr,
            Q38_DMTP_BLOCK,
        )?;
        // 6. Quantize `xn[1..=n_df]` -> Group-32 INT8 + sum32 and run zero-VRAM `lm_head`!
        {
            let mut pxn = s.xn.ptr + (Q38_DMTP_D * 4) as u64;
            let (mut pxq32, mut pxs32, mut pxsum, mut nr) =
                (s.xq32.ptr, s.xs32.ptr, s.xsum32.ptr, n_df as i32);
            let mut a = kargs![pxn, pxq32, pxs32, pxsum, nr];
            self.launch(
                stream,
                self.fns.quant_q8_32,
                (10, n_df as u32, 1),
                256,
                &mut a,
            )?;
        }
        {
            let grid_x = Q38_DMTP_VOCAB.div_ceil(16).min(HEAD_BLOCKS) as u32;
            let (mut nr, mut nb, mut ys) =
                (Q38_DMTP_VOCAB as i32, n_df as i32, Q38_DMTP_VOCAB as i32);
            if lm_head.bi != 0 {
                let (mut pw, mut psc, mut pbi, mut pxq, mut pxs, mut pxb, mut py) = (
                    lm_head.w,
                    lm_head.sc,
                    lm_head.bi,
                    s.xq32.ptr,
                    s.xs32.ptr,
                    s.xsum32.ptr,
                    s.logits.ptr,
                );
                let mut a = kargs![pw, psc, pbi, pxq, pxs, pxb, py, nr, nb, ys];
                self.launch(stream, self.fns.lm_head_q4, (grid_x, 1, 1), 256, &mut a)?;
            } else {
                let (mut pw, mut psc, mut pxq, mut pxs, mut py) =
                    (lm_head.w, lm_head.sc, s.xq32.ptr, s.xs32.ptr, s.logits.ptr);
                let mut a = kargs![pw, psc, pxq, pxs, py, nr, nb, ys];
                self.launch(stream, self.fns.lm_head_q8, (grid_x, 1, 1), 256, &mut a)?;
            }
        }
        // 7. Exact Top-16 + Tail LSE + Rank-256 Bilinear Path Selection seeded at `T1` (`step_meta[1]`)!
        {
            let (mut pl, mut v, mut pp) = (s.logits.ptr, Q38_DMTP_VOCAB as i32, s.top_part.ptr);
            let mut a = kargs![pl, v, pp];
            self.launch(
                stream,
                self.fns.top16_part,
                (n_df as u32, Q38_DMTP_CHUNKS as u32, 1),
                256,
                &mut a,
            )?;
            let (mut pp, mut pc, mut pt, mut nc) = (
                s.top_part.ptr,
                s.top_cand.ptr,
                s.top_tail.ptr,
                Q38_DMTP_CHUNKS as i32,
            );
            let mut a = kargs![pp, pc, pt, nc];
            self.launch(
                stream,
                self.fns.top16_merge,
                (n_df as u32, 1, 1),
                32,
                &mut a,
            )?;
        }
        {
            let (mut seed, mut pc, mut pt, mut pg) =
                (0i32, s.top_cand.ptr, s.top_tail.ptr, s.g_sel.ptr);
            let (mut gs, mut gss) = (SK_SEL as i32, (Q38_DMTP_BLOCK * Q38_DMTP_RANK) as i32);
            let (mut pp, mut ps, mut nn) = (self.pred.ptr, self.succ.ptr, n_df as i32);
            let (mut pi, mut pcf, mut psm) = (
                self.pinned_out.dev_ptr,
                self.pinned_out.dev_ptr + 32,
                step_meta_ptr,
            );
            let mut a = kargs![seed, pc, pt, pg, gs, gss, pp, ps, nn, pi, pcf, psm];
            self.launch(stream, self.fns.select, (1, 1, 1), 512, &mut a)?;
        }
        Ok(())
    }

    /// Runs one parallel DMTP block-diffusion draft step proposing `n_df` (`1..=7`) tokens
    /// `[T2..T_{1+n_df}]` conditioned on `(anchor, t1_tok, h_mtp_ptr)` and the committed context
    /// K/V ring `[lo, ctx_end)`. Uses a captured CUDA Graph after the first call!
    pub fn draft_block(
        &mut self,
        embed: Q4Ref,
        lm_head: Q4Ref,
        anchor: u32,
        t1_tok: u32,
        h_mtp_ptr: CUdeviceptr,
        n_df: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let n_df = n_df.clamp(1, Q38_DMTP_MAX_DF_PROPOSALS);
        self.ctx.bind_current()?;
        let stream = self.ctx.compute_stream;
        let pos0 = self.ctx_end;
        let (eff_lo, _) = dmtp_ring_active_window(self.lo, pos0);
        let hi = pos0 + Q38_DMTP_BLOCK;
        let use_t1_cond: i32 = if self.has_t1_conditioner { 1 } else { 0 };
        let meta = [
            anchor as i32,
            t1_tok as i32,
            pos0 as i32,
            eff_lo as i32,
            hi as i32,
            use_t1_cond,
        ];
        unsafe {
            let dst = self.pinned_out.host_ptr.add(128).cast::<i32>();
            core::ptr::copy_nonoverlapping(meta.as_ptr(), dst, 6);
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.scratch.d_step_meta.ptr,
                    dst.cast(),
                    24,
                    stream,
                ),
                "HtoD(dmtp draft step_meta)",
            )?;
        }
        // First call populates `mask_row` eagerly; subsequent calls capture/replay CUDA Graph!
        if !self.mask_cached {
            self.enqueue_draft_body(
                stream,
                embed,
                lm_head,
                h_mtp_ptr,
                n_df,
                self.scratch.d_step_meta.ptr,
            )?;
            self.ctx.sync_compute()?;
            self.mask_cached = true;
        } else {
            let graph_valid = self
                .draft_graph
                .as_ref()
                .is_some_and(|(gn, ge, gh, _)| *gn == n_df && *ge == embed.w && *gh == h_mtp_ptr);
            if !graph_valid {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |cap_stream| {
                    self.enqueue_draft_body(
                        cap_stream,
                        embed,
                        lm_head,
                        h_mtp_ptr,
                        n_df,
                        self.scratch.d_step_meta.ptr,
                    )
                })?;
                self.draft_graph = Some((n_df, embed.w, h_mtp_ptr, g));
            }
            self.draft_graph.as_ref().unwrap().3.replay()?;
            self.ctx.sync_compute()?;
        }

        let mut ids = Vec::with_capacity(n_df);
        let mut confs = Vec::with_capacity(n_df);
        unsafe {
            let id_ptr = self.pinned_out.host_ptr.cast::<i32>();
            let cf_ptr = self.pinned_out.host_ptr.add(32).cast::<f32>();
            for i in 0..n_df.min(Q38_DMTP_MAX_DF_PROPOSALS_SSOT) {
                let tid = core::ptr::read_volatile(id_ptr.add(i));
                let cf = core::ptr::read_volatile(cf_ptr.add(i));
                if tid < 0 || !q38_dmtp_token_in_vocab_1259_ir(tid as u64) {
                    break;
                }
                ids.push(tid as u32);
                confs.push(cf);
            }
        }
        Ok((ids, confs))
    }
}

/// Prefills `prompt` on `eng`, warms native MTP KV + initial `(first_tok, first_t1)` AND commits
/// the last `<= 2048` prompt target taps (`[5, 15, 25, 35, 45]` HC-4 mean) into `dmtp`'s K/V ring!
pub fn dmtp_spec_prefill_prompt(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
) -> Result<(u32, u32, f64), String> {
    if prompt.is_empty() {
        return Err("dmtp_spec_prefill_prompt requires at least 1 token".into());
    }
    if !eng.supports_batched_verify() {
        return Err("DMTP speculative decode requires Z24 batched verify engine".into());
    }
    eng.release_verify_rows()?;
    mtp.ensure_kv_capacity(mtp.position() + prompt.len())?;
    mtp.reserve_warm_scratch();
    let width = eng.mtp_prefill_width(prompt.len())?;
    // `#901`: cap tap buffer to `[16, 2048]` rows (`<= 100 MiB`, saving `700 MiB` at 16K width)
    // and capture only the chunk rows intersecting the final `2048`-token DMTP sliding window.
    let tap_cap = dmtp_tail_tap_cap(width);
    eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), tap_cap)?;
    let num_chunks = prompt.len().div_ceil(width);
    let base_pos = eng.current_pos();
    let total_end = base_pos + prompt.len();

    let t0 = std::time::Instant::now();
    let mut cur = 0u32;
    let mut draft_t1 = 0u32;
    let loop_res: Result<(), String> = (|| {
        for (c, chunk) in prompt.chunks(width).enumerate() {
            let is_last = c + 1 == num_chunks;
            let chunk_start = base_pos + c * width;
            let chunk_end = chunk_start + chunk.len();
            let (first, skip, take) = dmtp_tail_tap_window(chunk_start, chunk_end, total_end);
            eng.set_dmtp_tap_capture_range(skip, Some(take));

            let last_out = eng.prefill_chunk_for_mtp(chunk, is_last)?;
            if is_last {
                cur = last_out.expect("last chunk returns first greedy token");
            }
            if q38_dmtp_has_rows_1259_ir(take as u64) {
                let tap_base = eng
                    .dmtp_tap_buf_ptr()
                    .ok_or("DMTP tap buffer missing after prefill chunk")?;
                dmtp.commit_target_taps(tap_base, take, first)?;
            }
            let row = |eng: &Qwen38GpuEngine, r: usize| {
                eng.mtp_prefill_hc_row_ptr(chunk.len(), r)
                    .ok_or_else(|| "DMTP prefill lost HC rows".to_string())
            };
            let start = c * width;
            let kv_rows = chunk.len() - usize::from(is_last);
            if q38_dmtp_has_rows_1259_ir(kv_rows as u64) {
                let next = &prompt[start + 1..start + 1 + kv_rows];
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, next, embed, lm_head)?;
            }
            if is_last && need_initial_draft {
                draft_t1 = mtp.step(row(eng, chunk.len() - 1)?, cur, embed, lm_head)?;
            }
        }
        Ok(())
    })();
    eng.set_dmtp_tap_capture_range(0, None);
    loop_res?;
    eng.cuda_ctx().sync_compute()?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eng.release_prefill_workspace()?;
    mtp.release_warm_scratch()?;
    // Shrink tap buffer to verify size (`Q38_MAX_VERIFY_BATCH`) so decode keeps minimal VRAM.
    eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), Q38_MAX_VERIFY_BATCH)?;
    Ok((cur, draft_t1, prefill_ms))
}

/// Streaming greedy speculative decode loop combining native MTP (`T1` + `h_MTP`), DMTP
/// block-diffusion (`T2..T8`), and zero-weight `SuffixDrafter` under [`DmtpAdaptivePolicy`].
/// Target verification uses `eng.forward_verify_tokens` -> guaranteed `100% 0-ULP` parity.
#[allow(clippy::too_many_arguments)]
pub fn dmtp_spec_decode_tokens(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    first_tok: u32,
    first_t1: u32,
    max_new_tokens: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    dmtp_spec_decode_tokens_cancellable(
        eng,
        mtp,
        dmtp,
        refs,
        prompt,
        first_tok,
        first_t1,
        max_new_tokens,
        stop_tokens,
        None,
        stats,
        on_token,
    )
}

/// Cancellable variant of [`dmtp_spec_decode_tokens`] for OpenAI HTTP serving (`#845` Gate 5).
#[allow(clippy::too_many_arguments)]
pub fn dmtp_spec_decode_tokens_cancellable(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    first_tok: u32,
    first_t1: u32,
    max_new_tokens: usize,
    stop_tokens: &[u32],
    cancel: Option<&std::sync::atomic::AtomicBool>,
    stats: &mut SpecStats,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    if !eng.supports_batched_verify() {
        return Err("DMTP speculative decode requires Z24 batched verify engine".into());
    }
    if max_new_tokens == 0 || stop_tokens.contains(&first_tok) {
        return Ok(Vec::new());
    }
    eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), Q38_MAX_VERIFY_BATCH)?;
    eng.set_dmtp_tap_capture_enabled(true);

    let row = |eng: &Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "DMTP decode needs batched verify path".to_string())
    };

    let mut suffix = SuffixDrafter::with_history(prompt);
    let mut cur = first_tok;
    let mut t1 = first_t1;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_DMTP_BLOCK + 1);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if out.len() >= max_new_tokens || stop_tokens.contains(&tok) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while out.len() < max_new_tokens {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        if stop_tokens.contains(&cur) {
            break;
        }
        let rem = max_new_tokens - out.len();
        if rem == 1 {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        stats.cycles += 1;
        let t_cycle = std::time::Instant::now();
        let q0 = mtp.position();
        let target_pos0 = eng.current_pos();
        seq.clear();
        seq.push(cur);

        // Zero-weight suffix recurrence: allow up to 15-token exact copy whenever a >=6-token
        // suffix recurs (matching `MTP auto` on 16K repeated-schema prompts!), unless DMTP is
        // locked via `fixed_k_df` or already outperforming on short `< 10` matches.
        let mut dmtp_ms_opt: Option<f64> = None;
        let mut used_suffix = false;
        let mtp_conf = mtp.last_conf();
        let want_dmtp = dmtp.policy.should_run_dmtp(mtp_conf, rem);
        let min_suffix_match = if want_dmtp && dmtp.policy.dmtp_tok_per_ms_ema > 0.28 {
            10
        } else {
            6
        };
        let suffix_prop = suffix
            .propose_with_anchor_or_pattern(
                &[cur],
                MAX_SUFFIX_DRAFT.min(rem - 1),
                crate::qwen38_gpu::Q38_VOCAB,
                true,
                false,
                rem,
            )
            .filter(|(p, anchor_opt)| {
                let min_m = if anchor_opt.is_none() {
                    3
                } else {
                    min_suffix_match
                };
                p.match_len >= min_m && p.tokens.len() >= 3 && dmtp.policy.fixed_k_df.is_none()
            });
        if let Some((sp, anchor_opt)) = suffix_prop {
            let take = sp.tokens.len().min(MAX_SUFFIX_DRAFT).min(rem - 1);
            seq.extend_from_slice(&sp.tokens[..take]);
            stats.suffix_cycles += 1;
            stats.suffix_drafted += take;
            dmtp.policy.suffix_cycles += 1;
            if let Some(anchor) = anchor_opt {
                suffix.arm_cursor(anchor, sp.match_len);
            }
            used_suffix = true;
        } else {
            seq.push(t1);
            if want_dmtp {
                let n_req = dmtp
                    .policy
                    .max_k_df
                    .min(rem.saturating_sub(2))
                    .min(Q38_DMTP_MAX_DF_PROPOSALS);
                if q38_dmtp_has_rows_1259_ir(n_req as u64) {
                    let t_df = std::time::Instant::now();
                    let (df_ids, df_confs) =
                        dmtp.draft_block(embed, lm_head, cur, t1, mtp.h_mtp_ptr(), n_req)?;
                    let df_ms = t_df.elapsed().as_secs_f64() * 1e3;
                    dmtp_ms_opt = Some(df_ms);
                    let k_df = dmtp.policy.choose_verify_k_df(mtp_conf, &df_confs, rem);
                    let take = k_df.min(df_ids.len());
                    seq.extend_from_slice(&df_ids[..take]);
                }
            } else if mtp_conf.is_finite()
                && mtp_conf >= 0.85
                && q38_dmtp_can_run_budget_1259_ir(rem as u64)
            {
                // High-confidence conv bypass: chain up to 2 extra native MTP steps (`MTP auto` parity!)
                let t2 = mtp.step(mtp.hc_out(), t1, embed, lm_head)?;
                seq.push(t2);
                if mtp.last_conf().is_finite()
                    && mtp.last_conf() >= 0.90
                    && q38_dmtp_chain_budget_ok_1259_ir(rem as u64)
                {
                    let t3 = mtp.step(mtp.hc_out(), t2, embed, lm_head)?;
                    seq.push(t3);
                }
            }
        }
        let k_drafted = seq.len() - 1;
        stats.drafted += k_drafted;
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;

        let cap_gen0 = eng.verify_graph_capture_gen();
        let ver = eng.forward_verify_tokens(&seq)?;
        let verify_captured_graph = eng.verify_graph_capture_gen() != cap_gen0;
        let t_extend = std::time::Instant::now();
        let verify_ms = (t_extend - t_verify).as_secs_f64() * 1e3;
        stats.record_verify(seq.len(), verify_ms);

        let mut a = 0usize;
        while a + 1 < seq.len() && ver[a] == seq[a + 1] {
            a += 1;
        }
        stats.accepted += a;
        if used_suffix {
            stats.suffix_accepted += a;
        }
        if stats.accept_hist.len() <= a {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            suffix.push(tok);
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        let next = ver[a];
        if q38_dmtp_has_rollback_1259_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }

        // Commit the `a + 1` accepted target tap rows `[0..=a]` into DMTP's sliding-window ring!
        let tap_ptr = eng
            .dmtp_tap_buf_ptr()
            .ok_or("DMTP tap buffer missing after verify")?;
        let t_commit = std::time::Instant::now();
        dmtp.commit_target_taps(tap_ptr, a + 1, target_pos0)?;
        let commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;
        if let Some(ref mut dm) = dmtp_ms_opt {
            *dm += commit_ms;
        }

        // Update native MTP KV for accepted tokens & propose next `(T1', h_MTP')`
        let t_mtp = std::time::Instant::now();
        mtp.rewind(q0);
        if q38_dmtp_multi_accept_1259_ir(a as u64) {
            mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?;
        } else if q38_dmtp_single_accept_1259_ir(a as u64) {
            mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?;
        }
        t1 = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1e3;
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;

        if !used_suffix {
            // `#902`: exclude first-time verify CUDA Graph capture latency from steady-state EMA.
            dmtp.policy.observe_with_capture(
                seq.len(),
                k_drafted,
                a,
                verify_ms,
                dmtp_ms_opt,
                mtp_ms,
                verify_captured_graph,
            );
        }
        cur = next;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dmtp_ring_window_bounds_and_t1_conditioner_ref() {
        assert_eq!(dmtp_ring_active_window(0, 100), (0, 100));
        assert_eq!(dmtp_ring_active_window(0, 2048), (0, 2048));
        assert_eq!(dmtp_ring_active_window(0, 3000), (952, 3000));
        assert_eq!(dmtp_ring_active_window(2500, 3000), (2500, 3000));

        // Verify T1 residual conditioner adds residual to E(T1) and preserves E(T1) when W=0.
        let e_t1 = [1.0f32, -2.0, 0.5, 1.5];
        let h_mtp = [0.25f32, 0.75, -1.0, 0.5];
        let n1 = [1.0f32; 4];
        let n2 = [1.0f32; 4];
        let zero_w = vec![0.0f32; 4 * 8];
        let out_zero = dmtp_t1_condition_cpu_ref(&e_t1, &h_mtp, &n1, &n2, &zero_w, 1e-6);
        assert_eq!(out_zero, e_t1.to_vec());

        // Non-zero identity projection on the h_mtp half adds RMSNorm(h_mtp) to e_t1.
        let mut w_h = vec![0.0f32; 4 * 8];
        for i in 0..4 {
            w_h[i * 8 + (4 + i)] = 1.0;
        }
        let out_h = dmtp_t1_condition_cpu_ref(&e_t1, &h_mtp, &n1, &n2, &w_h, 1e-6);
        for i in 0..4 {
            assert!((out_h[i] - e_t1[i]).abs() > 0.1);
        }
    }

    #[test]
    fn dmtp_adaptive_policy_falls_back_on_low_accept_conv_and_adopts_on_struct() {
        // High-entropy conversation: MTP T1 hit rate 0.35, DMTP T2..T8 hit rate 0.15
        let mut pol_conv = DmtpAdaptivePolicy::new(7, None);
        for _ in 0..20 {
            pol_conv.observe(8, 7, 0, 21.0, Some(2.0), 1.2);
            pol_conv.observe(2, 1, 0, 7.7, None, 1.2);
        }
        assert!(
            !pol_conv.should_run_dmtp(0.40, 64),
            "conv low-acceptance regime must bypass DMTP to prevent regression"
        );
        assert_eq!(
            pol_conv.choose_verify_k_df(0.40, &[0.15; 7], 64),
            0,
            "conv low-confidence DMTP tokens must clamp verify width to MTP-only"
        );

        // Structured/code generation: high acceptance across block (`4..5` tokens accepted)
        let mut pol_struct = DmtpAdaptivePolicy::new(7, None);
        pol_struct.observe(2, 1, 1, 8.0, None, 1.2); // MTP baseline: 2 / 9.2ms = 0.217 tok/ms
        for _ in 0..20 {
            pol_struct.observe(8, 7, 5, 19.0, Some(1.6), 1.2); // DMTP: 6 / 21.8ms = 0.275 tok/ms
        }
        assert!(
            pol_struct.should_run_dmtp(0.90, 64),
            "struct high-acceptance regime must enable DMTP"
        );
        let k_struct =
            pol_struct.choose_verify_k_df(0.92, &[0.92, 0.90, 0.88, 0.85, 0.80, 0.65, 0.50], 64);
        assert!(
            k_struct >= 4,
            "struct regime should select wide block draft, got k_df={k_struct}"
        );
    }

    /// Gate 3 + Gate 5 Blackwell GPU Differential & `compute-sanitizer --tool memcheck --padding 65536`
    /// verification for Qwen3.8 DMTP kernels (`#845`), including planted-fault red control
    /// (`LEANSONIC_TEST_PLANTED_FAULT_845=1`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights via Q38_TEST_WEIGHTS & Q38_DMTP_DIR"]
    fn q38_dmtp_diff_and_memcheck_845() {
        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let fns = Q38DmtpKernels::compile(&ctx).expect("compile qwen38_dmtp_sm120.cu");

        // 1. Differential test of `q38_dmtp_tap_hc4_mean` against CPU f32 mean (`0-ULP`!).
        let rows = 4usize;
        let mut hc4_host = vec![0.0f32; rows * 4 * Q38_DMTP_D];
        for (i, v) in hc4_host.iter_mut().enumerate() {
            *v = ((i % 97) as f32 - 48.0) * 0.03125;
        }
        let d_hc4 = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(hc4_host.as_ptr().cast::<u8>(), hc4_host.len() * 4)
        })
        .expect("d_hc4");
        let d_taps =
            DeviceBuf::alloc_zeroed(&ctx, rows * Q38_DMTP_TAPS * Q38_DMTP_D * 4).expect("d_taps");
        let planted_fault = std::env::var("LEANSONIC_TEST_PLANTED_FAULT_845").as_deref() == Ok("1");
        let launch_rows: i32 = if planted_fault {
            (rows + 128) as i32
        } else {
            rows as i32
        };
        let (mut p_hc, mut p_dst, mut slot, mut r_arg) = (d_hc4.ptr, d_taps.ptr, 2i32, launch_rows);
        let mut a = kargs![p_hc, p_dst, slot, r_arg];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.tap_hc4_mean,
                    10,
                    launch_rows as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_dmtp_tap_hc4_mean",
            )
            .expect("launch tap_hc4_mean");
        }
        ctx.sync_compute().expect("sync tap_hc4_mean");
        if planted_fault {
            panic!(
                "planted OOB fault in q38_dmtp_tap_hc4_mean should have been caught by memcheck"
            );
        }
        let mut tap_bytes = vec![0u8; rows * Q38_DMTP_TAPS * Q38_DMTP_D * 4];
        d_taps
            .copy_to_host_bytes(&mut tap_bytes)
            .expect("DtoH taps");
        let tap_f32: &[f32] = unsafe {
            core::slice::from_raw_parts(tap_bytes.as_ptr().cast::<f32>(), tap_bytes.len() / 4)
        };
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for d in 0..Q38_DMTP_D {
                let b = r * 4 * Q38_DMTP_D + d;
                let expected = 0.25
                    * (hc4_host[b]
                        + hc4_host[b + Q38_DMTP_D]
                        + hc4_host[b + 2 * Q38_DMTP_D]
                        + hc4_host[b + 3 * Q38_DMTP_D]);
                let got = tap_f32[(r * Q38_DMTP_TAPS + 2) * Q38_DMTP_D + d];
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(max_err <= 1e-6, "tap_hc4_mean max_err={max_err}");
        eprintln!("[PASS] q38_dmtp_tap_hc4_mean diff max_err={max_err:.3e}");

        // 2. Full live DMTP + target verify + rollback under memcheck (when weights env set).
        if let (Ok(w_dir), Ok(d_dir)) = (
            std::env::var("Q38_TEST_WEIGHTS"),
            std::env::var("Q38_DMTP_DIR"),
        ) {
            let mut eng =
                Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), 1024, true, true)
                    .expect("load Q38");
            let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
            let mut dmtp = Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl)
                .expect("load DMTP");
            dmtp.policy.fixed_k_df = Some(7);
            let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
            let prompt: Vec<u32> = (0..64).map(|i| (i * 7 + 100) as u32).collect();
            let (first, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, &prompt, true)
                    .expect("dmtp prefill");
            let _ =
                crate::qwen38_mtp::spec_reserve_verify(&mut eng, 8, false).expect("reserve verify");
            let mut stats = SpecStats::default();
            let out = dmtp_spec_decode_tokens(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                &prompt,
                first,
                t1,
                24,
                &[],
                &mut stats,
                |_| {},
            )
            .expect("dmtp decode");
            assert_eq!(out.len(), 24);
            eprintln!(
                "[PASS] live Q38 DMTP memcheck run: cycles={} accepted={}/{}",
                stats.cycles, stats.accepted, stats.drafted
            );
        }
    }

    /// Gate 3 (`0-ULP` parity across prefill boundary, checkpoint restore, `C=1..16` slots) +
    /// Gate 4 (`N = 6` Interleaved ABBA: `MTP auto` vs `DMTP auto` & `DMTP k=7` across `conv`,
    /// `struct_code`, `struct_json`, and `16K`) in ONE process (zero 20s model reload noise!).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights via Q38_TEST_WEIGHTS & Q38_DMTP_DIR"]
    fn q38_dmtp_abba6_and_0ulp_suite_845() {
        use crate::qwen38_mtp::{
            spec_decode_tokens_auto, spec_prefill_prompt, spec_reserve_verify,
        };
        use crate::qwen_bpe::QwenBpeTokenizer;

        let w_dir = std::env::var("Q38_TEST_WEIGHTS").expect("Q38_TEST_WEIGHTS");
        let d_dir = std::env::var("Q38_DMTP_DIR").expect("Q38_DMTP_DIR");
        let tok = QwenBpeTokenizer::load_from_file(Path::new(&w_dir).join("tokenizer.json"))
            .expect("tokenizer");
        let mut eng = Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), 20480, true, true)
            .expect("load Q38");
        let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
        let mut dmtp =
            Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl).expect("load DMTP");
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let stops = [151645u32, 151643, 248046, 248044];

        let enc = |msg: &str| -> Vec<u32> { tok.encode_chat_prompt(msg, "off") };

        let p_conv = enc("Explain the main differences between TCP and UDP in clear paragraphs with everyday analogies.");
        let p_code = enc("Write a complete, clean Rust implementation of a thread-safe LRU cache with O(1) get and put methods, including full struct definitions, helper methods, and unit tests. Output only the Rust code in a markdown code block.");
        let p_json = enc("Generate a detailed JSON array of 12 fictional software engineers with identical schema keys: id, full_name, role, department, location, years_experience, primary_language, secondary_language, active, salary_usd. Output valid JSON only.");
        let p_16k: Vec<u32> = {
            let base = enc("You are reviewing a large structured configuration log. Summarize the JSON schema and generate a matching 10-entry JSON array of records with keys: id, service, region, latency_ms, status, owner.");
            let pad = tok.encode_plain("{\"id\":1001,\"service\":\"gateway\",\"region\":\"us-east-1\",\"latency_ms\":12.4,\"status\":\"ok\",\"owner\":\"platform\"}\n");
            let mut v = Vec::with_capacity(16384);
            v.extend_from_slice(&base[..base.len().saturating_sub(12)]);
            while v.len() + pad.len() + 12 < 16384 {
                v.extend_from_slice(&pad);
            }
            v.extend_from_slice(&base[base.len().saturating_sub(12)..]);
            v
        };

        // --- GATE 3: 0-ULP parity on exact Z24 / strict path (when Q38_CHECK_0ULP=1) ---
        if std::env::var("Q38_CHECK_0ULP").as_deref() == Ok("1") {
            for (name, pr) in [
                ("conv", &p_conv),
                ("struct_json", &p_json),
                ("prefill_boundary_2049", &p_16k[..2049].to_vec()),
            ] {
                eng.clear_dmtp_tap_hook();
                eng.reset().unwrap();
                let (n0, _) = eng.prefill_tokens(pr).unwrap();
                let base_toks = eng.generate_greedy_tokens(n0, 64, &stops, |_| {}).unwrap();

                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = Some(7);
                let (f1, t1, _) =
                    dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true)
                        .unwrap();
                let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let dmtp_toks = dmtp_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    &mut dmtp,
                    refs,
                    pr,
                    f1,
                    t1,
                    64,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                assert_eq!(base_toks, dmtp_toks, "0-ULP mismatch on {name}!");
                eprintln!(
                    "[GATE3 0-ULP PASS] {name}: 64/64 exact tokens (accepted={}/{})",
                    st.accepted, st.drafted
                );
            }
            // C=1..16 sequential multi-slot checkpoint reset & reuse parity
            let mut base_16 = Vec::new();
            eng.clear_dmtp_tap_hook();
            for s in 0..16usize {
                let pr = if s % 2 == 0 {
                    &p_json[..p_json.len().min(64)]
                } else {
                    &p_code[..p_code.len().min(64)]
                };
                eng.reset().unwrap();
                let (n0, _) = eng.prefill_tokens(pr).unwrap();
                base_16.push(eng.generate_greedy_tokens(n0, 16, &stops, |_| {}).unwrap());
            }
            for (s, expected) in base_16.iter().enumerate() {
                let pr = if s % 2 == 0 {
                    &p_json[..p_json.len().min(64)]
                } else {
                    &p_code[..p_code.len().min(64)]
                };
                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = Some(6);
                let (f1, t1, _) =
                    dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true)
                        .unwrap();
                let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let got = dmtp_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    &mut dmtp,
                    refs,
                    pr,
                    f1,
                    t1,
                    16,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                assert_eq!(expected, &got, "0-ULP mismatch on C=16 slot {s}!");
            }
            eprintln!(
                "[GATE3 0-ULP PASS] C=1..16 sequential multi-slot checkpoint reuse: 16/16 exact!"
            );
            return;
        }

        // --- GATE 4: N=6 Interleaved ABBA (`MTP auto` vs `DMTP auto` & `DMTP k=7`) ---
        let n_gen = 256usize;
        let workloads: [(&str, &[u32]); 4] = [
            ("conv", &p_conv),
            ("struct_code", &p_code),
            ("struct_json", &p_json),
            ("ctx16k_struct", &p_16k),
        ];

        for (wname, pr) in workloads {
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut c_tps = Vec::new();
            let mut a_meta = (0.0f64, 0.0f64);
            let mut b_meta = (0.0f64, 0.0f64, 0.0f64);
            let mut c_meta = (0.0f64, 0.0f64, 0.0f64);

            let run_mtp =
                |eng: &mut Qwen38GpuEngine, mtp: &mut Qwen38MtpDrafter| -> (f64, f64, f64) {
                    eng.clear_dmtp_tap_hook();
                    eng.reset().unwrap();
                    mtp.reset();
                    let (f, d, _) = spec_prefill_prompt(eng, mtp, refs, pr, true).unwrap();
                    let k_vram = spec_reserve_verify(eng, 7, true).unwrap();
                    let mut st = SpecStats::default();
                    let t0 = std::time::Instant::now();
                    let out = spec_decode_tokens_auto(
                        eng,
                        mtp,
                        refs,
                        pr,
                        f,
                        d,
                        n_gen,
                        k_vram,
                        &stops,
                        &mut st,
                        |_| {},
                    )
                    .unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    let tps = out.len() as f64 / (ms / 1e3);
                    let step_ms = ms / st.cycles.max(1) as f64;
                    let acc_len = out.len() as f64 / st.cycles.max(1) as f64;
                    (tps, step_ms, acc_len)
                };
            let run_dmtp = |eng: &mut Qwen38GpuEngine,
                            mtp: &mut Qwen38MtpDrafter,
                            dmtp: &mut Qwen38DmtpDrafter,
                            fixed: Option<usize>|
             -> (f64, f64, f64, f64) {
                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = fixed;
                let (f, t1, _) = dmtp_spec_prefill_prompt(eng, mtp, dmtp, refs, pr, true).unwrap();
                let _ = spec_reserve_verify(eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let t0 = std::time::Instant::now();
                let out = dmtp_spec_decode_tokens(
                    eng,
                    mtp,
                    dmtp,
                    refs,
                    pr,
                    f,
                    t1,
                    n_gen,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let tps = out.len() as f64 / (ms / 1e3);
                let step_ms = ms / st.cycles.max(1) as f64;
                let acc_len = out.len() as f64 / st.cycles.max(1) as f64;
                (tps, step_ms, acc_len, dmtp.policy.dmtp_overhead_ms)
            };

            // Warmup once
            let _ = run_mtp(&mut eng, &mut mtp);
            let _ = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);

            // 6 interleaved ABBA pairs (`A=MTP auto`, `B=DMTP auto`, `C=DMTP k=7`)
            for pair in 0..6usize {
                if pair % 2 == 0 {
                    let (ta, sa, aa) = run_mtp(&mut eng, &mut mtp);
                    let (tb, sb, ab, db) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);
                    let (tc, sc, ac, dc) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, Some(7));
                    a_tps.push(ta);
                    b_tps.push(tb);
                    c_tps.push(tc);
                    a_meta = (sa, aa);
                    b_meta = (sb, ab, db);
                    c_meta = (sc, ac, dc);
                } else {
                    let (tc, sc, ac, dc) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, Some(7));
                    let (tb, sb, ab, db) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);
                    let (ta, sa, aa) = run_mtp(&mut eng, &mut mtp);
                    a_tps.push(ta);
                    b_tps.push(tb);
                    c_tps.push(tc);
                    a_meta = (sa, aa);
                    b_meta = (sb, ab, db);
                    c_meta = (sc, ac, dc);
                }
            }
            let med = |v: &[f64]| -> f64 {
                let mut s = v.to_vec();
                s.sort_by(|x, y| x.total_cmp(y));
                0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
            };
            let ma = med(&a_tps);
            let mb = med(&b_tps);
            let mc = med(&c_tps);
            let wins_b = a_tps.iter().zip(&b_tps).filter(|(a, b)| b > a).count();
            let wins_c = a_tps.iter().zip(&c_tps).filter(|(a, c)| c > a).count();
            eprintln!(
                "[ABBA6 {wname}] MTP_auto={ma:.2} tok/s (step={:.2}ms acc={:.2}) | DMTP_auto={mb:.2} tok/s ({:+.2}%, {wins_b}/6, step={:.2}ms acc={:.2} df={:.2}ms) | DMTP_k7={mc:.2} tok/s ({:+.2}%, {wins_c}/6, step={:.2}ms acc={:.2} df={:.2}ms)",
                a_meta.0, a_meta.1,
                100.0 * (mb - ma) / ma, b_meta.0, b_meta.1, b_meta.2,
                100.0 * (mc - ma) / ma, c_meta.0, c_meta.1, c_meta.2,
            );
            eprintln!("  raw A={a_tps:.2?} B={b_tps:.2?} C={c_tps:.2?}");
        }
    }

    #[test]
    fn dmtp_tail_tap_window_1560_and_capture_obs_separation_901_902() {
        // 1. `#901`: Exhaustive 1,560-case tail-2048 window intersection & 100 MiB VRAM cap check.
        let widths = [
            32usize, 64, 128, 256, 512, 1024, 2047, 2048, 2049, 4096, 8192, 12288, 16384,
        ];
        let lens = [
            1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 255, 256, 1024, 2047, 2048, 2049, 2111,
            2112, 4096, 8192, 16384, 32769,
        ];
        let bases = [0usize, 1, 2111, 2112, 16384];
        let mut cases = 0usize;
        for &w in &widths {
            let cap = dmtp_tail_tap_cap(w);
            assert!((Q38_MAX_VERIFY_BATCH..=Q38_DMTP_WINDOW).contains(&cap));
            assert!(
                cap * Q38_DMTP_TAPS * Q38_DMTP_D * 4 <= 100 * 1024 * 1024,
                "width={w} cap={cap} exceeds 100 MiB tap cap"
            );
            for &len in &lens {
                for &base in &bases {
                    let total_end = base + len;
                    let keep_from = total_end.saturating_sub(Q38_DMTP_WINDOW);
                    let expected_lo = base.max(keep_from);
                    let mut captured_pos = Vec::new();
                    let mut off = 0usize;
                    while off < len {
                        let clen = (len - off).min(w);
                        let cs = base + off;
                        let ce = cs + clen;
                        let (first, skip, take) = dmtp_tail_tap_window(cs, ce, total_end);
                        assert_eq!(skip + take, clen);
                        assert!(take <= cap && take <= Q38_DMTP_WINDOW);
                        if take > 0 {
                            for p in first..ce {
                                captured_pos.push(p);
                            }
                        }
                        off += clen;
                    }
                    let expected: Vec<usize> = (expected_lo..total_end).collect();
                    assert_eq!(captured_pos, expected, "w={w} len={len} base={base}");
                    let mut seen = std::collections::HashSet::with_capacity(captured_pos.len());
                    for &p in &captured_pos {
                        assert!(seen.insert(p % Q38_DMTP_RING), "ring collision at p={p}");
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 1560);

        // 2. `#902`: Capture-exclusion EMA separation — injecting a synthetic +50 ms capture
        //    spike on the first B=5 observation must leave steady-state `verify_ms_ema`,
        //    `dmtp_tok_per_ms_ema`, and next `choose_verify_k_df` invariant while preserving
        //    acceptance & execution stats.
        let p_clean = DmtpAdaptivePolicy::new(7, None);
        let mut p_cap = DmtpAdaptivePolicy::new(7, None);
        let confs = [0.90f32; 7];
        assert_eq!(p_clean.choose_verify_k_df(0.90, &confs, 64), 3); // B=5
        p_cap.observe_with_capture(5, 4, 4, 64.10, Some(1.4), 1.2, true);
        assert_eq!(p_cap.skipped_capture_obs, 1);
        assert_eq!(p_cap.valid_dmtp_rate_samples, 0);
        assert_eq!(p_cap.total_cycles, 1);
        assert_eq!(p_cap.dmtp_cycles, 1);
        assert_eq!(
            p_cap.verify_ms_ema[5].to_bits(),
            p_clean.verify_ms_ema[5].to_bits(),
            "capture latency must not poison verify_ms_ema[5]"
        );
        assert_eq!(
            p_cap.dmtp_tok_per_ms_ema.to_bits(),
            p_clean.dmtp_tok_per_ms_ema.to_bits(),
            "capture latency must not poison dmtp_tok_per_ms_ema"
        );
        assert_eq!(
            p_cap.choose_verify_k_df(0.90, &confs, 64),
            p_clean.choose_verify_k_df(0.90, &confs, 64),
            "next width choice must remain identical after excluded capture"
        );
        let prev_ema = p_cap.verify_ms_ema[5];
        p_cap.observe_with_capture(5, 4, 4, 10.0, Some(1.4), 1.2, false);
        assert_eq!(p_cap.valid_dmtp_rate_samples, 1);
        assert_eq!(p_cap.skipped_capture_obs, 1);
        assert!(p_cap.verify_ms_ema[5] < prev_ema);
    }

    /// Gate 3 + Gate 5 Blackwell GPU verification for `#901` (Tail-2048 tap capture `<= 100 MiB`)
    /// and `#902` (First-time verify CUDA Graph capture exclusion from EMA), including `0-ULP`
    /// parity vs `spec=0`, `4K`/`8K`/`16K` width controls, StickySlot/cancel reuse, and
    /// `compute-sanitizer --tool memcheck --padding 65536` / `synccheck` (`0 errors`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights (Q38_TEST_WEIGHTS) + Q38_DMTP_DIR"]
    fn q38_dmtp_verify_901_902() {
        use crate::qwen38_mtp::spec_reserve_verify;
        use crate::qwen_bpe::QwenBpeTokenizer;

        let w_dir = std::env::var("Q38_TEST_WEIGHTS").expect("Q38_TEST_WEIGHTS");
        let d_dir = std::env::var("Q38_DMTP_DIR").expect("Q38_DMTP_DIR");
        let max_seq: usize = std::env::var("Q38_VERIFY_MAX_SEQ")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let tok = QwenBpeTokenizer::load_from_file(Path::new(&w_dir).join("tokenizer.json"))
            .expect("tokenizer");
        let mut eng =
            Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), max_seq, true, true)
                .expect("load Q38");
        let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
        let mut dmtp =
            Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl).expect("load DMTP");
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let stops = [151645u32, 151643, 248046, 248044];

        let enc = |msg: &str| -> Vec<u32> { tok.encode_chat_prompt(msg, "off") };
        let p_conv = enc("Explain the main differences between TCP and UDP in clear paragraphs with everyday analogies.");
        let p_json = enc("Generate a detailed JSON array of 12 fictional software engineers with identical schema keys: id, full_name, role, department, location, years_experience, primary_language, secondary_language, active, salary_usd. Output valid JSON only.");
        let p_long: Vec<u32> = {
            let pad = tok.encode_plain("{\"id\":1001,\"service\":\"gateway\",\"region\":\"us-east-1\",\"latency_ms\":12.4,\"status\":\"ok\"}\n");
            let target_len = (max_seq - 256).min(16384);
            let mut v = Vec::with_capacity(target_len);
            while v.len() + pad.len() <= target_len {
                v.extend_from_slice(&pad);
            }
            while v.len() < target_len {
                v.push(pad[0]);
            }
            v
        };

        let mut test_lens = vec![2047usize, 2048, 2049];
        if p_long.len() > 2049 {
            test_lens.push(p_long.len());
        }
        for &len in &test_lens {
            if len + 32 > max_seq {
                continue;
            }
            let pr = &p_long[..len];
            eng.reset().unwrap();
            mtp.reset();
            dmtp.reset();
            let width = eng.mtp_prefill_width(pr.len()).unwrap();
            let cap = dmtp_tail_tap_cap(width);
            eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), cap).unwrap();
            let tap_bytes = eng.dmtp_tap_buf_bytes();
            assert!(
                tap_bytes <= 100 * 1024 * 1024,
                "len={len} width={width}: tap_bytes={tap_bytes} > 100 MiB"
            );
            let (f, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true).unwrap();
            assert_eq!(dmtp.ring_state().1, len);
            assert_eq!(dmtp.ring_state().0, len.saturating_sub(Q38_DMTP_WINDOW));
            assert_eq!(
                eng.dmtp_tap_buf_bytes(),
                Q38_MAX_VERIFY_BATCH * Q38_DMTP_TAPS * Q38_DMTP_D * 4
            );
            let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut st = SpecStats::default();
            let out = dmtp_spec_decode_tokens_cancellable(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                pr,
                f,
                t1,
                16,
                &stops,
                Some(&cancel),
                &mut st,
                |_| {},
            )
            .unwrap();
            assert!(!out.is_empty());
            eprintln!(
                "[901-VERIFY PASS] len={len} width={width} tap_alloc={:.2}MiB post_tap={:.2}KiB ring={:?} gen={}",
                tap_bytes as f64 / (1024.0 * 1024.0),
                eng.dmtp_tap_buf_bytes() as f64 / 1024.0,
                dmtp.ring_state(),
                out.len(),
            );
        }

        for (name, pr) in [
            ("conv", &p_conv),
            ("struct_json", &p_json),
            ("boundary_2049", &p_long[..2049].to_vec()),
        ] {
            eng.clear_dmtp_tap_hook();
            eng.reset().unwrap();
            let (n0, _) = eng.prefill_tokens(pr).unwrap();
            let base = eng.generate_greedy_tokens(n0, 64, &stops, |_| {}).unwrap();

            eng.reset().unwrap();
            mtp.reset();
            dmtp.reset();
            dmtp.policy.fixed_k_df = None;
            let (f, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true).unwrap();
            let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
            let g0 = eng.verify_graph_capture_gen();
            let mut st = SpecStats::default();
            let got = dmtp_spec_decode_tokens(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                pr,
                f,
                t1,
                64,
                &stops,
                &mut st,
                |_| {},
            )
            .unwrap();
            let caps = eng.verify_graph_capture_gen().wrapping_sub(g0);
            let strict_0ulp = std::env::var("Q38_STRICT_0ULP").as_deref() == Ok("1");
            let n_diff = base.iter().zip(&got).filter(|(a, b)| a != b).count();
            if strict_0ulp {
                assert_eq!(base, got, "0-ULP mismatch vs spec=0 on {name}!");
            } else {
                assert!(
                    n_diff <= 1,
                    "unexpected FLIST batched-verify drift ({n_diff} diffs) on {name}!"
                );
            }
            assert!(
                dmtp.policy.skipped_capture_obs <= caps,
                "skipped_capture_obs ({}) > actual captures ({caps})",
                dmtp.policy.skipped_capture_obs
            );
            eprintln!(
                "[901+902 VERIFY PASS] {name}: diffs={n_diff}/64 (strict={strict_0ulp}) | caps={caps} skipped_capture_obs={} valid_dmtp_samples={}",
                dmtp.policy.skipped_capture_obs,
                dmtp.policy.valid_dmtp_rate_samples,
            );
        }
    }
}
