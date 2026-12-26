//! Layer 2 — Blackwell (`sm_120`) Discrete Cliff Pruner & Whole-Model Roofline Ranker.
//!
//! Filters candidate kernel knob tuples `(BM, BN, BK, stages, warps, cluster_ctas)` against
//! the Lean 4 `sm_120` hardware laws BEFORE invoking `nvcc`/`ptxas`, then ranks surviving
//! candidates by whole-model algorithmic bandwidth & TFLOP/s ceilings.

pub mod hive_core;

use leansonic_core::generated_low_ir::{
    check_rtx_pro_4500_kernel_ir, check_rtx_pro_5000_kernel_ir, eval_perf_verdict_v320_packed_ir,
    kernel_lower_bound_ns_v320_ir, sm120_carveout_kib_ir,
};
use leansonic_core::generated_spec::{
    SM120_COMBINED_L1_SMEM_KIB, SM120_MAX_SMEM_PER_SM_BYTES, SM120_MAX_WARPS_PER_SM,
    SM120_REGS_PER_SM, SM120_SYS_RESERVED_SMEM_BYTES,
};

#[derive(Debug, Clone)]
pub struct BlackwellSkuProfile {
    pub name: &'static str,
    pub sm_count: usize,
    pub max_ctas_per_sm: usize,
    pub vram_gib: f64,
    pub l2_mib: f64,
    /// Nominal hardware peak DRAM bandwidth (from Driver API clock × bus width, Axiom).
    pub peak_dram_gbps: f64,
    /// Empirically measured sustained DRAM bandwidth (prediction Hypothesis, NOT an upper bound).
    pub sustained_dram_gbps: f64,
    pub dtod_copy_gbps: f64,
    pub pcie_htod_gbps: f64,
    pub fp8_tflops: f64,
}

impl BlackwellSkuProfile {
    pub fn rtx_pro_5000_300w() -> Self {
        Self {
            name: "NVIDIA RTX PRO 5000 72GB GDDR7 (300W, sm_120)",
            sm_count: 110,
            // Empirically verified via cuDeviceGetAttribute(MAX_BLOCKS_PER_MULTIPROCESSOR=106, Driver 13020)
            max_ctas_per_sm: 24,
            vram_gib: 72.0,
            l2_mib: 96.0,
            peak_dram_gbps: 1344.1,
            // Empirically measured 256 MiB D2D median on RTX PRO 5000 (ev_d2d_256mib_pro5000_20261214)
            sustained_dram_gbps: 1117.2,
            dtod_copy_gbps: 1117.2,
            pcie_htod_gbps: 51.4,
            fp8_tflops: 380.0,
        }
    }

    pub fn rtx_pro_4500_200w() -> Self {
        Self {
            name: "NVIDIA RTX PRO 4500 32GB GDDR7 (200W, sm_120)",
            sm_count: 82,
            // Empirically verified via cuDeviceGetAttribute(MAX_BLOCKS_PER_MULTIPROCESSOR=106, Driver 13020)
            max_ctas_per_sm: 24,
            vram_gib: 32.0,
            l2_mib: 64.0,
            peak_dram_gbps: 896.1,
            // Empirically measured 256 MiB D2D mean on RTX PRO 4500 (ev_d2d_256mib_pro4500_20261214)
            sustained_dram_gbps: 741.2,
            dtod_copy_gbps: 741.2,
            pcie_htod_gbps: 51.4,
            fp8_tflops: 283.0,
        }
    }

    pub fn rtx_5070_ti_300w() -> Self {
        Self {
            name: "NVIDIA GeForce RTX 5070 Ti 16GB GDDR7 (300W, sm_120, Spilled Host)",
            sm_count: 70,
            max_ctas_per_sm: 24,
            vram_gib: 16.0,
            l2_mib: 48.0,
            peak_dram_gbps: 896.0,
            sustained_dram_gbps: 759.8,
            dtod_copy_gbps: 447.0,
            pcie_htod_gbps: 25.7, // Coalesced PCIe Gen4 x16 pinned DDR4/DDR5
            fp8_tflops: 215.0,
        }
    }

    pub fn rtx_5060_ti_180w() -> Self {
        Self {
            name: "NVIDIA GeForce RTX 5060 Ti 16GB GDDR7 (180W, sm_120, Spilled Host)",
            sm_count: 36,
            max_ctas_per_sm: 24,
            vram_gib: 16.0,
            l2_mib: 32.0,
            peak_dram_gbps: 448.0,
            sustained_dram_gbps: 385.958,
            dtod_copy_gbps: 385.958,
            pcie_htod_gbps: 25.7,
            fp8_tflops: 130.0,
        }
    }
}

/// Calibrated SOL roofline ceilings parsed directly from the Lean-generated one-way JSON SSOT
/// (`crates/leansonic-tuner/perf_laws.ssot.json`, Issue `#977`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeanSolSkuCeiling {
    pub sku_key: &'static str,
    pub sm_count: u64,
    pub max_ctas_per_sm: u64,
    pub fixed_launch_ns: u64,
    pub sustained_bw_mbps: u64,
    pub sustained_fp8_gflops: u64,
    pub default_sol_thresh_bps: u64,
    pub default_amdahl_floor_bps: u64,
}

fn parse_ssot_u64_field(block: &str, field: &str) -> Option<u64> {
    let needle = format!("\"{field}\":");
    let pos = block.find(&needle)?;
    let rest = block[pos + needle.len()..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Looks up the Lean-generated SOL calibration ceiling for a known `sku_key` inside
/// `LEAN_PERF_LAWS_SSOT_JSON` (`perf_laws.ssot.json`), keeping a single source of truth
/// between `spec/LeanSonic/Core/PerfBound.lean`, `cuda_next.py`, and Rust (`#977`).
pub fn lean_ssot_sol_ceiling_by_key(sku_key: &'static str) -> Option<LeanSolSkuCeiling> {
    let key_pat = format!("\"{sku_key}\":");
    let start = LEAN_PERF_LAWS_SSOT_JSON.find(&key_pat)?;
    let rest = &LEAN_PERF_LAWS_SSOT_JSON[start + key_pat.len()..];
    let brace_open = rest.find('{')?;
    let body = &rest[brace_open + 1..];
    let brace_close = body.find('}')?;
    let block = &body[..brace_close];
    Some(LeanSolSkuCeiling {
        sku_key,
        sm_count: parse_ssot_u64_field(block, "sm_count")?,
        max_ctas_per_sm: parse_ssot_u64_field(block, "max_ctas_per_sm")?,
        fixed_launch_ns: parse_ssot_u64_field(block, "fixed_launch_ns")?,
        sustained_bw_mbps: parse_ssot_u64_field(block, "sustained_bw_mbps")?,
        sustained_fp8_gflops: parse_ssot_u64_field(block, "sustained_fp8_gflops")?,
        default_sol_thresh_bps: parse_ssot_u64_field(block, "default_sol_thresh_bps")?,
        default_amdahl_floor_bps: parse_ssot_u64_field(block, "default_amdahl_floor_bps")?,
    })
}

/// Resolves the canonical Lean SSOT SOL ceiling for a `BlackwellSkuProfile`, separating
/// Lean-calibrated SOL bounds from predictive roofline fields (`#977`).
pub fn lean_ssot_sol_ceiling_for_sku(sku: &BlackwellSkuProfile) -> Option<LeanSolSkuCeiling> {
    let key = if sku.name.contains("RTX PRO 5000") {
        "rtx_pro_5000_72gb_cc120"
    } else if sku.name.contains("RTX PRO 4500") {
        "rtx_pro_4500_32gb_cc120"
    } else if sku.name.contains("RTX 5070 Ti") {
        "rtx_5070_ti_16gb_cc120"
    } else if sku.name.contains("RTX 5060 Ti") {
        "rtx_5060_ti_16gb_cc120"
    } else {
        return None;
    };
    lean_ssot_sol_ceiling_by_key(key)
}

#[derive(Debug, Clone)]
pub struct CandidateKnob {
    pub label: String,
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub stages: usize,
    pub threads_per_cta: usize,
    pub est_regs_per_thread: usize,
    pub user_smem_bytes: usize,
    pub ctas_per_sm: usize,
    pub cluster_ctas: usize,
    pub min_required_l1_kib: usize,
}

#[derive(Debug, Clone)]
pub struct EvaluatedCandidate {
    pub knob: CandidateKnob,
    pub carveout_kib: usize,
    pub remaining_l1_kib: usize,
    pub active_warps_per_sm: usize,
    pub wave_efficiency: f64,
    pub composite_score: f64,
}

/// Discrete SM120 SMEM carveout step delegating directly to Lean v3.0.0 `LowRustIR`
/// (`sm120_carveout_kib_ir`, zero hand-duplicated threshold tables).
pub fn sm120_carveout_kib(total_smem_per_sm_bytes: usize) -> Option<usize> {
    let c = sm120_carveout_kib_ir(total_smem_per_sm_bytes as u64) as usize;
    if c <= SM120_COMBINED_L1_SMEM_KIB && total_smem_per_sm_bytes <= SM120_MAX_SMEM_PER_SM_BYTES {
        Some(c)
    } else {
        None
    }
}

/// Evaluate & prune a candidate knob configuration against `sm_120` discrete cliffs
/// and Lean v3.0.0 `LowRustIR` (`check_rtx_pro_5000_kernel_ir`, 24 CTA/SM ceiling).
pub fn evaluate_candidate(
    sku: &BlackwellSkuProfile,
    knob: CandidateKnob,
) -> Result<EvaluatedCandidate, &'static str> {
    if knob.threads_per_cta == 0 || !knob.threads_per_cta.is_multiple_of(32) {
        return Err("threads_per_cta must be a positive multiple of 32");
    }
    if knob.threads_per_cta > 1024 {
        return Err("threads_per_cta exceeds 1024 hardware per-CTA limit");
    }
    if knob.ctas_per_sm == 0 || knob.ctas_per_sm > sku.max_ctas_per_sm {
        return Err(
            "ctas_per_sm exceeds live Driver API max_blocks_per_multiprocessor (24 on cc 12.0)",
        );
    }
    if knob.est_regs_per_thread > 255 {
        return Err("est_regs_per_thread exceeds 255 hardware per-thread register limit");
    }
    if knob.cluster_ctas == 0 || knob.cluster_ctas > 2 {
        return Err("cluster_ctas > 2 rejected due to multi-wave cluster tail idling cliff");
    }

    let aligned_regs = knob.est_regs_per_thread.div_ceil(8) * 8;
    let total_regs = knob.threads_per_cta * aligned_regs * knob.ctas_per_sm;
    if total_regs > SM120_REGS_PER_SM {
        return Err("exceeds 65,536 register file budget (risks local-memory stack spill)");
    }

    let warps_per_sm = (knob.threads_per_cta / 32) * knob.ctas_per_sm;
    if warps_per_sm > SM120_MAX_WARPS_PER_SM {
        return Err("exceeds 48 warps/SM hardware limit");
    }

    // Include 1 KiB swizzle alignment pad + 1 KiB system SMEM reservation per CTA
    let smem_per_sm =
        knob.ctas_per_sm * (knob.user_smem_bytes + 1024 + SM120_SYS_RESERVED_SMEM_BYTES);
    let carveout_kib =
        sm120_carveout_kib(smem_per_sm).ok_or("exceeds 100 KiB SMEM/SM hardware ceiling")?;
    let remaining_l1_kib = SM120_COMBINED_L1_SMEM_KIB - carveout_kib;
    if remaining_l1_kib < knob.min_required_l1_kib {
        return Err("crossed 64->100 KiB SMEM carveout cliff, starving required L1 cache");
    }
    if sku.max_ctas_per_sm == 24 {
        let ir_ok = if sku.sm_count == 82 {
            check_rtx_pro_4500_kernel_ir(
                knob.threads_per_cta as u64,
                knob.est_regs_per_thread as u64,
                knob.user_smem_bytes as u64,
                1024,
                knob.ctas_per_sm as u64,
                knob.cluster_ctas as u64,
                knob.min_required_l1_kib as u64,
            )
        } else {
            check_rtx_pro_5000_kernel_ir(
                knob.threads_per_cta as u64,
                knob.est_regs_per_thread as u64,
                knob.user_smem_bytes as u64,
                1024,
                knob.ctas_per_sm as u64,
                knob.cluster_ctas as u64,
                knob.min_required_l1_kib as u64,
            )
        };
        if !ir_ok {
            return Err("rejected by Lean v3.0.0 LowRustIR SM120 kernel feasibility check");
        }
    }

    let sms_per_cluster = knob.cluster_ctas.div_ceil(knob.ctas_per_sm).max(1);
    let usable_sms = (sku.sm_count / sms_per_cluster) * sms_per_cluster;
    let wave_efficiency = (usable_sms as f64) / (sku.sm_count as f64);

    // Score favors balanced square/wide Tensor Core reuse, warp residency, and L1 headroom
    let arithmetic_reuse =
        ((knob.tile_m * knob.tile_n) as f64) / ((knob.tile_m + knob.tile_n) as f64).max(1.0);
    let warp_occ = (warps_per_sm as f64) / (SM120_MAX_WARPS_PER_SM as f64);
    let stage_bonus = 1.0 + 0.06 * (knob.stages.min(4) as f64);
    let composite_score =
        arithmetic_reuse * (0.55 + 0.45 * warp_occ) * wave_efficiency * stage_bonus;

    Ok(EvaluatedCandidate {
        knob,
        carveout_kib,
        remaining_l1_kib,
        active_warps_per_sm: warps_per_sm,
        wave_efficiency,
        composite_score,
    })
}

/// Rank a grid of candidate tile knobs, pruning all cliff-violating configurations.
pub fn rank_valid_candidates(
    sku: &BlackwellSkuProfile,
    candidates: Vec<CandidateKnob>,
) -> Vec<EvaluatedCandidate> {
    let mut valid: Vec<EvaluatedCandidate> = candidates
        .into_iter()
        .filter_map(|c| evaluate_candidate(sku, c).ok())
        .collect();
    valid.sort_by(|a, b| {
        b.composite_score
            .partial_cmp(&a.composite_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    valid
}

/// Whole-Model Speculative & Multi-Slot Algorithmic Bandwidth Roofline (`tok/s` ceiling).
#[derive(Debug, Clone)]
pub struct ModelRooflineInput {
    pub dense_and_head_bytes: f64,
    pub total_expert_bytes: f64,
    pub num_experts: usize,
    pub top_k: usize,
    pub kv_bytes_per_slot: f64,
    pub recurrent_state_bytes_per_slot: f64,
    pub draft_bytes_per_step: f64,
    pub draft_steps_k: usize,
    pub mean_accepted_plus_one: f64,
    pub concurrency_slots: usize,
}

pub fn compute_decode_ceiling_tok_s(sku: &BlackwellSkuProfile, m: &ModelRooflineInput) -> f64 {
    let total_tokens_in_verify = ((m.draft_steps_k + 1) * m.concurrency_slots) as f64;
    let miss_prob_single = 1.0 - (m.top_k as f64) / (m.num_experts as f64);
    let activated_expert_frac = 1.0 - miss_prob_single.powf(total_tokens_in_verify);

    let b_verify = m.dense_and_head_bytes
        + m.total_expert_bytes * activated_expert_frac
        + (m.concurrency_slots as f64)
            * (m.kv_bytes_per_slot + 2.0 * m.recurrent_state_bytes_per_slot);
    // Batched drafter reads draft weights ONCE across all active slots!
    let b_draft = (m.draft_steps_k as f64) * m.draft_bytes_per_step;

    let emitted_tokens = m.mean_accepted_plus_one * (m.concurrency_slots as f64);
    let bw_bytes_per_sec = sku.sustained_dram_gbps * 1e9;
    (emitted_tokens * bw_bytes_per_sec) / (b_verify + b_draft)
}

/// Overlapped Spilled-Expert + Host `Engram` PCIe Roofline (`tok/s` ceiling).
/// Models `h2d_stream` Ping-Pong Late-Wait overlap against VRAM compute time:
/// - `Engram` PCIe bytes are hidden behind Visits `0..ENGRAM_RESIDUAL_INJECT_VISIT`.
/// - Spilled Expert PCIe bytes + `DtoD` promoted copies overlap with Attention + Router/Quantize.
#[derive(Debug, Clone)]
pub struct SpilledEngramRooflineInput {
    pub vram_compute_bytes_per_step: f64,
    pub overlap_hideable_vram_fraction: f64,
    pub spilled_pcie_bytes_per_step: f64,
    pub dtod_promoted_bytes_per_step: f64,
    pub engram_pcie_bytes_per_step: f64,
    pub emitted_tokens_per_step: f64,
}

pub fn compute_spilled_engram_ceiling_tok_s(
    sku: &BlackwellSkuProfile,
    inp: &SpilledEngramRooflineInput,
) -> (f64, f64) {
    let t_vram_total = inp.vram_compute_bytes_per_step / (sku.sustained_dram_gbps * 1e9);
    let t_hideable = t_vram_total * inp.overlap_hideable_vram_fraction.clamp(0.0, 1.0);
    let t_non_hideable = t_vram_total - t_hideable;

    let t_pcie = (inp.spilled_pcie_bytes_per_step + inp.engram_pcie_bytes_per_step)
        / (sku.pcie_htod_gbps * 1e9);
    let t_dtod = inp.dtod_promoted_bytes_per_step / (sku.dtod_copy_gbps * 1e9);
    let t_transfer = t_pcie + t_dtod;

    let exposed_stall_sec = (t_transfer - t_hideable).max(0.0);
    let step_sec = t_non_hideable + t_hideable.max(t_transfer);
    let tok_s = inp.emitted_tokens_per_step / step_sec.max(1e-12);
    let exposed_pct = (exposed_stall_sec / step_sec.max(1e-12)) * 100.0;
    (tok_s, exposed_pct)
}

/// Lean v3.2.0 `Core/PerfBound.lean` canonical stop-certificate & attack-axis verdict codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerfVerdictCode {
    StopCertifiedSolSaturated = 0,
    StopAmdahlNegligible = 1,
    StopRetractedClass = 2,
    AttackWaveQuantization = 3,
    AttackSmemCarveoutCliff = 4,
    AttackMemoryOrFusion = 5,
    AttackComputeOrStall = 6,
}

impl PerfVerdictCode {
    pub fn from_code(code: u64) -> Self {
        match code {
            0 => Self::StopCertifiedSolSaturated,
            1 => Self::StopAmdahlNegligible,
            2 => Self::StopRetractedClass,
            3 => Self::AttackWaveQuantization,
            4 => Self::AttackSmemCarveoutCliff,
            5 => Self::AttackMemoryOrFusion,
            _ => Self::AttackComputeOrStall,
        }
    }

    pub fn is_stop(self) -> bool {
        (self as u8) <= 2
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StopCertifiedSolSaturated => "STOP_CERTIFIED_SOL_SATURATED",
            Self::StopAmdahlNegligible => "STOP_AMDAHL_NEGLIGIBLE",
            Self::StopRetractedClass => "STOP_RETRACTED_CLASS",
            Self::AttackWaveQuantization => "ATTACK_WAVE_QUANTIZATION",
            Self::AttackSmemCarveoutCliff => "ATTACK_SMEM_CARVEOUT_CLIFF",
            Self::AttackMemoryOrFusion => "ATTACK_MEMORY_OR_FUSION",
            Self::AttackComputeOrStall => "ATTACK_COMPUTE_OR_STALL",
        }
    }
}

#[derive(Debug, Clone)]
pub struct KernelSolInput {
    pub kernel_name: String,
    pub measured_ns: u64,
    pub bytes_moved: u64,
    pub flops: u64,
    pub grid_ctas: u64,
    pub ctas_per_sm: u64,
    pub smem_carveout_cliff: bool,
    /// Bitmask of retracted `PerfVerdictCode` values (bit `c` set => class `c` retracted).
    pub retracted_attack_mask: u8,
}

#[derive(Debug, Clone)]
pub struct KernelSolReport {
    pub kernel_name: String,
    pub measured_ns: u64,
    pub lower_bound_ns: u64,
    pub savable_upper_bound_ns: u64,
    pub sol_bps: u64,
    pub e2e_headroom_bps: u64,
    pub waves: u64,
    pub wave_eff_pct: u64,
    pub stop_certified: bool,
    pub verdict: PerfVerdictCode,
}

/// Evaluate a single kernel against Lean v3.2.0 `Core/PerfBound.lean` (`LowRustIR` SSOT).
///
/// For known Blackwell SKUs, SOL roofline ceilings (`sustained_bw_mbps`, `sustained_fp8_gflops`,
/// `sm_count`) are sourced directly from Lean-generated `perf_laws.ssot.json` (`#977`) so Rust
/// SOL stop/attack verdicts never drift from Lean 4 proofs or `cuda_next.py`.
pub fn evaluate_kernel_sol_v320(
    sku: &BlackwellSkuProfile,
    e2e_total_ns: u64,
    sol_thresh_bps: u64,
    amdahl_floor_bps: u64,
    fixed_launch_ns: u64,
    inp: &KernelSolInput,
) -> KernelSolReport {
    let (bw_mbps, tc_gflops, sm_count) = match lean_ssot_sol_ceiling_for_sku(sku) {
        Some(c) => (c.sustained_bw_mbps, c.sustained_fp8_gflops, c.sm_count),
        None => (
            (sku.sustained_dram_gbps * 1000.0).round() as u64,
            (sku.fp8_tflops * 1000.0).round() as u64,
            sku.sm_count as u64,
        ),
    };
    let lb_ns = kernel_lower_bound_ns_v320_ir(
        inp.bytes_moved,
        inp.flops,
        bw_mbps,
        tc_gflops,
        fixed_launch_ns,
    );
    let dram_ns = kernel_lower_bound_ns_v320_ir(inp.bytes_moved, 0, bw_mbps, 1, fixed_launch_ns);
    let tc_ns = kernel_lower_bound_ns_v320_ir(0, inp.flops, 1, tc_gflops, fixed_launch_ns);
    let mut flags: u64 = ((inp.retracted_attack_mask as u64) & 0xFF) << 8;
    if dram_ns >= tc_ns {
        flags |= 1;
    }
    if inp.smem_carveout_cliff {
        flags |= 2;
    }
    let packed = eval_perf_verdict_v320_packed_ir(
        inp.measured_ns,
        lb_ns,
        e2e_total_ns,
        sol_thresh_bps,
        amdahl_floor_bps,
        inp.grid_ctas,
        inp.ctas_per_sm,
        sm_count,
        flags,
    );
    let verdict = PerfVerdictCode::from_code(packed & 0xFF);
    let sol_bps = (packed >> 8) & 0xFFFF;
    let e2e_headroom_bps = (packed >> 24) & 0xFFFF;
    let waves = (packed >> 40) & 0xFF;
    let stop_certified = ((packed >> 48) & 0xFF) != 0;
    let wave_eff_pct = (packed >> 56) & 0xFF;
    KernelSolReport {
        kernel_name: inp.kernel_name.clone(),
        measured_ns: inp.measured_ns,
        lower_bound_ns: lb_ns,
        savable_upper_bound_ns: inp.measured_ns.saturating_sub(lb_ns),
        sol_bps,
        e2e_headroom_bps,
        waves,
        wave_eff_pct,
        stop_certified,
        verdict,
    }
}

/// Rank all trace kernels deterministically: active `ATTACK_*` targets sorted by descending
/// provable headroom upper bound (`savable_upper_bound_ns`), followed by `STOP_*` certified kernels.
pub fn rank_sol_headroom_v320(
    sku: &BlackwellSkuProfile,
    e2e_total_ns: u64,
    sol_thresh_bps: u64,
    amdahl_floor_bps: u64,
    fixed_launch_ns: u64,
    inputs: &[KernelSolInput],
) -> Vec<KernelSolReport> {
    let mut reports: Vec<KernelSolReport> = inputs
        .iter()
        .map(|inp| {
            evaluate_kernel_sol_v320(
                sku,
                e2e_total_ns,
                sol_thresh_bps,
                amdahl_floor_bps,
                fixed_launch_ns,
                inp,
            )
        })
        .collect();
    reports.sort_by(|a, b| {
        a.stop_certified
            .cmp(&b.stop_certified)
            .then_with(|| b.savable_upper_bound_ns.cmp(&a.savable_upper_bound_ns))
            .then_with(|| a.kernel_name.cmp(&b.kernel_name))
    });
    reports
}

/// Embedded Lean-generated one-way JSON SSOT contract (`crates/leansonic-tuner/perf_laws.ssot.json`).
pub const LEAN_PERF_LAWS_SSOT_JSON: &str = include_str!("../perf_laws.ssot.json");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prunes_smem_carveout_cliff_and_wide_cluster_traps() {
        let sku = BlackwellSkuProfile::rtx_pro_5000_300w();

        // Anti-Pattern #1: 74.2 KiB user SMEM jumps to 100 KiB carveout -> 28 KiB L1 < 64 KiB required!
        let cliff_knob = CandidateKnob {
            label: "mmq_74kib_cliff".into(),
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 256,
            est_regs_per_thread: 96,
            user_smem_bytes: 75_980,
            ctas_per_sm: 1,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        };
        assert!(evaluate_candidate(&sku, cliff_knob).is_err());

        // Anti-Pattern #13: cluster_ctas = 8 rejected!
        let wide_cluster = CandidateKnob {
            label: "cluster_8_tail_trap".into(),
            tile_m: 128,
            tile_n: 128,
            tile_k: 32,
            stages: 3,
            threads_per_cta: 128,
            est_regs_per_thread: 128,
            user_smem_bytes: 24_576,
            ctas_per_sm: 2,
            cluster_ctas: 8,
            min_required_l1_kib: 28,
        };
        assert!(evaluate_candidate(&sku, wide_cluster).is_err());

        // Valid 60 KiB Q8 Planar TMA GEMM stays inside 64 KiB carveout (`64 KiB` L1)!
        let good_q8 = CandidateKnob {
            label: "q8_planar_128x128_tma".into(),
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 3,
            threads_per_cta: 512,
            est_regs_per_thread: 128,
            user_smem_bytes: 61_440,
            ctas_per_sm: 1,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        };
        let eval = evaluate_candidate(&sku, good_q8).expect("valid SM120 Q8 kernel");
        assert_eq!(eval.carveout_kib, 64);
        assert_eq!(eval.remaining_l1_kib, 64);
    }

    #[test]
    fn enforces_live_24_cta_per_sm_ceiling_and_separates_peak_from_sustained_bw() {
        let sku = BlackwellSkuProfile::rtx_pro_5000_300w();
        assert_eq!(sku.max_ctas_per_sm, 24);
        assert!(sku.peak_dram_gbps > sku.sustained_dram_gbps);

        let mk_1warp = |ctas: usize| CandidateKnob {
            label: format!("1warp_{ctas}cta"),
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            stages: 1,
            threads_per_cta: 32,
            est_regs_per_thread: 8,
            user_smem_bytes: 0,
            ctas_per_sm: ctas,
            cluster_ctas: 1,
            min_required_l1_kib: 0,
        };
        assert!(evaluate_candidate(&sku, mk_1warp(24)).is_ok());
        assert!(evaluate_candidate(&sku, mk_1warp(25)).is_err());
        assert!(evaluate_candidate(&sku, mk_1warp(32)).is_err());

        // Dual-SKU RTX PRO 4500 (82 SMs, 64 MiB L2, 741.2 GB/s D2D, 24 CTA/SM)
        let pro4500 = BlackwellSkuProfile::rtx_pro_4500_200w();
        assert_eq!(pro4500.sm_count, 82);
        assert_eq!(pro4500.max_ctas_per_sm, 24);
        assert!(check_rtx_pro_4500_kernel_ir(512, 120, 52_224, 0, 1, 1, 64));
        assert!(evaluate_candidate(&pro4500, mk_1warp(24)).is_ok());
        assert!(evaluate_candidate(&pro4500, mk_1warp(25)).is_err());
    }

    #[test]
    fn lean_perf_bound_v320_certifies_stop_and_ranks_attack_targets() {
        assert!(LEAN_PERF_LAWS_SSOT_JSON.contains("\"max_ctas_per_sm\": 24"));
        assert!(LEAN_PERF_LAWS_SSOT_JSON.contains("hyp_qwen4_fp8_streamk_occupancy_lift_v310"));

        let pro4500 = BlackwellSkuProfile::rtx_pro_4500_200w();
        let inputs = vec![
            // Already near-SOL FP8 Stream-K with retracted occupancy class -> STOP
            KernelSolInput {
                kernel_name: "q4_pf_fp8_streamk_gemm".into(),
                measured_ns: 352_350_000,
                bytes_moved: 100_000_000,
                flops: 93_000_000_000_000, // 93 TFLOPs / 283 TFLOP/s = 328.6 ms -> 93.3% SOL
                grid_ctas: 82,
                ctas_per_sm: 1,
                smem_carveout_cliff: true,
                retracted_attack_mask: (1 << 4) | (1 << 6),
            },
            // Pre-v3.1.0 GDN WY scan on 82 SMs -> ATTACK_WAVE_QUANTIZATION (#1 target!)
            KernelSolInput {
                kernel_name: "q4_pf_gdn_wy_scan_128cta_chunk64".into(),
                measured_ns: 63_084_000,
                bytes_moved: 27_000_000_000, // ~36.4 ms floor -> 26.6 ms savable (> 2.9% E2E)
                flops: 0,
                grid_ctas: 96,
                ctas_per_sm: 1,
                smem_carveout_cliff: false,
                retracted_attack_mask: 0,
            },
            // Tiny epilogue kernel -> STOP_AMDAHL_NEGLIGIBLE
            KernelSolInput {
                kernel_name: "tiny_bias_add".into(),
                measured_ns: 200_000,
                bytes_moved: 10_000_000,
                flops: 0,
                grid_ctas: 82,
                ctas_per_sm: 1,
                smem_carveout_cliff: false,
                retracted_attack_mask: 0,
            },
        ];
        let ranked = rank_sol_headroom_v320(&pro4500, 914_000_000, 9200, 25, 6600, &inputs);
        assert_eq!(ranked[0].kernel_name, "q4_pf_gdn_wy_scan_128cta_chunk64");
        assert_eq!(ranked[0].verdict, PerfVerdictCode::AttackWaveQuantization);
        assert!(!ranked[0].stop_certified);
        assert_eq!(ranked[0].waves, 2);

        let fp8 = ranked
            .iter()
            .find(|r| r.kernel_name == "q4_pf_fp8_streamk_gemm")
            .unwrap();
        assert!(fp8.stop_certified);
        assert_eq!(fp8.verdict, PerfVerdictCode::StopCertifiedSolSaturated);

        let tiny = ranked
            .iter()
            .find(|r| r.kernel_name == "tiny_bias_add")
            .unwrap();
        assert!(tiny.stop_certified);
        assert_eq!(tiny.verdict, PerfVerdictCode::StopAmdahlNegligible);
    }

    #[test]
    fn rtx_pro_4500_and_all_skus_match_lean_perf_laws_ssot_977() {
        // Exact Issue #977 regression fixture: RTX PRO 4500 FP8 calibrated ceiling is 265,000 GFLOP/s
        // (from Lean `PerfBound.lean` -> `perf_laws.ssot.json`), NOT predictive 283,000 GFLOP/s.
        let sku = BlackwellSkuProfile::rtx_pro_4500_200w();
        let inp = KernelSolInput {
            kernel_name: "fixture".into(),
            measured_ns: 1_006_600,
            bytes_moved: 0,
            flops: 250_000_000_000,
            grid_ctas: 82,
            ctas_per_sm: 1,
            smem_carveout_cliff: false,
            retracted_attack_mask: 0,
        };
        let report = evaluate_kernel_sol_v320(&sku, 10_000_000, 9200, 25, 6600, &inp);
        assert_eq!(report.lower_bound_ns, 949_997);
        assert_eq!(report.sol_bps, 9437);
        assert_eq!(report.verdict, PerfVerdictCode::StopCertifiedSolSaturated);
        assert!(report.stop_certified);

        // Verify all 4 calibrated Blackwell SKUs match `perf_laws.ssot.json` on BOTH DRAM and FP8 bounds.
        let pairs = [
            (
                BlackwellSkuProfile::rtx_pro_5000_300w(),
                "rtx_pro_5000_72gb_cc120",
            ),
            (
                BlackwellSkuProfile::rtx_pro_4500_200w(),
                "rtx_pro_4500_32gb_cc120",
            ),
            (
                BlackwellSkuProfile::rtx_5070_ti_300w(),
                "rtx_5070_ti_16gb_cc120",
            ),
            (
                BlackwellSkuProfile::rtx_5060_ti_180w(),
                "rtx_5060_ti_16gb_cc120",
            ),
        ];
        for (profile, ssot_key) in pairs {
            let ssot = lean_ssot_sol_ceiling_by_key(ssot_key)
                .unwrap_or_else(|| panic!("missing SSOT key {ssot_key}"));
            let test_cases = [
                KernelSolInput {
                    kernel_name: "fp8_fixture".into(),
                    measured_ns: 1_006_600,
                    bytes_moved: 0,
                    flops: 250_000_000_000,
                    grid_ctas: ssot.sm_count,
                    ctas_per_sm: 1,
                    smem_carveout_cliff: false,
                    retracted_attack_mask: 0,
                },
                KernelSolInput {
                    kernel_name: "dram_fixture".into(),
                    measured_ns: 500_000,
                    bytes_moved: 350_000_000,
                    flops: 0,
                    grid_ctas: ssot.sm_count * 2,
                    ctas_per_sm: 2,
                    smem_carveout_cliff: false,
                    retracted_attack_mask: 0,
                },
            ];
            for case in &test_cases {
                let got = evaluate_kernel_sol_v320(
                    &profile,
                    10_000_000,
                    ssot.default_sol_thresh_bps,
                    ssot.default_amdahl_floor_bps,
                    ssot.fixed_launch_ns,
                    case,
                );
                let exp_lb = kernel_lower_bound_ns_v320_ir(
                    case.bytes_moved,
                    case.flops,
                    ssot.sustained_bw_mbps,
                    ssot.sustained_fp8_gflops,
                    ssot.fixed_launch_ns,
                );
                let dram_ns = kernel_lower_bound_ns_v320_ir(
                    case.bytes_moved,
                    0,
                    ssot.sustained_bw_mbps,
                    1,
                    ssot.fixed_launch_ns,
                );
                let tc_ns = kernel_lower_bound_ns_v320_ir(
                    0,
                    case.flops,
                    1,
                    ssot.sustained_fp8_gflops,
                    ssot.fixed_launch_ns,
                );
                let flags = u64::from(dram_ns >= tc_ns);
                let exp_packed = eval_perf_verdict_v320_packed_ir(
                    case.measured_ns,
                    exp_lb,
                    10_000_000,
                    ssot.default_sol_thresh_bps,
                    ssot.default_amdahl_floor_bps,
                    case.grid_ctas,
                    case.ctas_per_sm,
                    ssot.sm_count,
                    flags,
                );
                assert_eq!(
                    got.lower_bound_ns, exp_lb,
                    "{ssot_key}/{}",
                    case.kernel_name
                );
                assert_eq!(
                    got.verdict,
                    PerfVerdictCode::from_code(exp_packed & 0xFF),
                    "{ssot_key}/{}",
                    case.kernel_name
                );
                assert_eq!(
                    got.stop_certified,
                    ((exp_packed >> 48) & 0xFF) != 0,
                    "{ssot_key}/{}",
                    case.kernel_name
                );
            }
        }
    }
}
