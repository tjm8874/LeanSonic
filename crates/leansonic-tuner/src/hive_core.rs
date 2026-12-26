//! LeanSonic Private Hive — Pure Lean-Verified Candidate, Lease, Budget & Promotion Core (`#1498`).
//!
//! Zero third-party dependencies, zero IO, zero `unsafe`: every state transition is pure safe Rust
//! backed by Lean 4 SSOT guards (`PrivateHive1498.lean` -> `generated_low_ir.rs`) and designed to
//! be directly verifiable by the `#1499` Aeneas/Charon Rust->LLBC->Lean refinement pipeline.

use crate::{
    evaluate_candidate, lean_ssot_sol_ceiling_for_sku, rank_valid_candidates, BlackwellSkuProfile,
    CandidateKnob,
};
use leansonic_core::generated_low_ir::{
    hive_auth_role_admit_1498_ir, hive_can_promote_1498_ir, hive_evidence_passes_1498_ir,
    hive_idle_gpu_admit_1498_ir, hive_idle_streak_next_1498_ir, hive_idle_trigger_ready_1498_ir,
    hive_lease_eligible_1498_ir, hive_lease_reclaimable_1498_ir,
    hive_merge_absorb_published_dedup_1498_ir, hive_merge_take_incoming_1498_ir,
    hive_publish_admit_1498_ir, hive_schedule_family_eligible_1498_ir, hive_watchdog_admit_1498_ir,
};
use leansonic_core::generated_spec::{
    HIVE_DEFAULT_DAILY_ISSUE_CAP_1498_SSOT, HIVE_DEFAULT_MAX_IDLE_VRAM_MIB_1498_SSOT,
    HIVE_DEFAULT_MAX_RETRIES_1498_SSOT, HIVE_DEFAULT_MAX_TEMP_C_1498_SSOT,
    HIVE_DEFAULT_MIN_GAIN_BPS_1498_SSOT, HIVE_DEFAULT_MIN_IDLE_SECS_1498_SSOT,
    HIVE_MIN_ABBA_ROUNDS_GATE4_1498_SSOT, HIVE_MIN_ABBA_ROUNDS_PILOT_1498_SSOT,
    HIVE_ROLE_COORDINATOR_1498_SSOT, HIVE_ROLE_PUBLISHER_1498_SSOT, HIVE_ROLE_WORKER_1498_SSOT,
};
use leansonic_core::sha256::sha256_hex;

/// Closed exact schedule family enum (Phase 1 Private Hive, `#1498`).
/// Only order/precision/memory-semantics-preserving schedule knobs (`0..=2`) are eligible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiveScheduleFamily {
    /// `#1452/#1455` Track 3 Dory2 GDP CTA sweep (`96` vs `192` CTAs, `0-ULP` exact).
    Dory2GdpCta = 0,
    /// Dory2 prefill chunk width sweep (`512..=4096`, `0-ULP` exact).
    Dory2PrefillChunk = 1,
    /// Dory2 CUDA Graph toggle (`off` vs `on`, `0-ULP` exact).
    Dory2CudaGraph = 2,
    /// Forbidden in automated schedule search: alters FP reduction order (must be manual research Issue).
    IneligibleSplitKOrderChange = 3,
    /// Forbidden: arbitrary command / unsafe source / quantization change.
    IneligibleArbitraryOrQuant = 4,
}

impl HiveScheduleFamily {
    pub const fn code(self) -> u64 {
        self as u64
    }

    pub const fn exact_order_preserving(self) -> bool {
        matches!(
            self,
            Self::Dory2GdpCta | Self::Dory2PrefillChunk | Self::Dory2CudaGraph
        )
    }

    pub const fn is_eligible(self) -> bool {
        hive_schedule_family_eligible_1498_ir(self.code(), self.exact_order_preserving())
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dory2GdpCta => "dory2_gdp_cta",
            Self::Dory2PrefillChunk => "dory2_prefill_chunk",
            Self::Dory2CudaGraph => "dory2_cuda_graph",
            Self::IneligibleSplitKOrderChange => "ineligible_splitk_order_change",
            Self::IneligibleArbitraryOrQuant => "ineligible_arbitrary_or_quant",
        }
    }

    pub fn from_str_strict(s: &str) -> Option<Self> {
        match s {
            "dory2_gdp_cta" => Some(Self::Dory2GdpCta),
            "dory2_prefill_chunk" => Some(Self::Dory2PrefillChunk),
            "dory2_cuda_graph" => Some(Self::Dory2CudaGraph),
            "ineligible_splitk_order_change" => Some(Self::IneligibleSplitKOrderChange),
            "ineligible_arbitrary_or_quant" => Some(Self::IneligibleArbitraryOrQuant),
            _ => None,
        }
    }
}

/// Task role separating novel schedule discovery from historical positive/noise controls (`#1498`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiveTaskRole {
    /// Genuine unexplored schedule candidate counted in novel-winner KPI.
    NovelCandidate,
    /// Known historical positive control (e.g. `#1452/#1455` Track 3 `96 -> 192 CTA`), excluded from novel KPI.
    PositiveControl,
    /// Unmodified binary noise control (`A == B`), must be rejected by ABBA gate and excluded from novel KPI.
    NoiseControl,
}

impl HiveTaskRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NovelCandidate => "novel_candidate",
            Self::PositiveControl => "positive_control",
            Self::NoiseControl => "noise_control",
        }
    }

    pub fn from_str_strict(s: &str) -> Option<Self> {
        match s {
            "novel_candidate" => Some(Self::NovelCandidate),
            "positive_control" => Some(Self::PositiveControl),
            "noise_control" => Some(Self::NoiseControl),
            _ => None,
        }
    }
}

/// Durable Private Hive task lifecycle (`PrivateHive1498.lean` state codes `0..=6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiveTaskState {
    Queued = 0,
    Leased = 1,
    Discovered = 2,
    VerificationQueued = 3,
    Validated = 4,
    Rejected = 5,
    Interrupted = 6,
}

impl HiveTaskState {
    pub const fn code(self) -> u64 {
        self as u64
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Validated | Self::Rejected)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Leased => "leased",
            Self::Discovered => "discovered",
            Self::VerificationQueued => "verification_queued",
            Self::Validated => "validated",
            Self::Rejected => "rejected",
            Self::Interrupted => "interrupted",
        }
    }

    pub fn from_str_strict(s: &str) -> Option<Self> {
        match s {
            "queued" => Some(Self::Queued),
            "leased" => Some(Self::Leased),
            "discovered" => Some(Self::Discovered),
            "verification_queued" => Some(Self::VerificationQueued),
            "validated" => Some(Self::Validated),
            "rejected" => Some(Self::Rejected),
            "interrupted" => Some(Self::Interrupted),
            _ => None,
        }
    }
}

/// Pure rejection error enum for fail-closed Private Hive transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiveError {
    IneligibleScheduleFamily,
    GpuNotIdleOrDisallowed,
    BudgetExhaustedOrOverflow,
    TerminalStateImmutable,
    ActiveLeaseConflict,
    RetriesExhausted,
    StaleOrInvalidEpoch,
    InvalidStateTransition,
    EvidenceFailedGate,
    TargetDigestMismatch,
    AlreadyPromoted,
    DailyIssueCapReached,
    EpochOverflow,
}

/// Policy thresholds (initialized from Lean 4 SSOT constants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HivePolicy {
    pub max_idle_vram_mib: u64,
    pub max_temp_c: u64,
    pub min_idle_secs: u64,
    pub max_retries: u64,
    pub min_abba_rounds: u64,
    pub min_gain_bps: u64,
    pub daily_issue_cap: u64,
}

impl Default for HivePolicy {
    fn default() -> Self {
        Self {
            max_idle_vram_mib: HIVE_DEFAULT_MAX_IDLE_VRAM_MIB_1498_SSOT,
            max_temp_c: HIVE_DEFAULT_MAX_TEMP_C_1498_SSOT,
            min_idle_secs: HIVE_DEFAULT_MIN_IDLE_SECS_1498_SSOT,
            max_retries: HIVE_DEFAULT_MAX_RETRIES_1498_SSOT,
            min_abba_rounds: HIVE_MIN_ABBA_ROUNDS_PILOT_1498_SSOT as u64,
            min_gain_bps: HIVE_DEFAULT_MIN_GAIN_BPS_1498_SSOT,
            daily_issue_cap: HIVE_DEFAULT_DAILY_ISSUE_CAP_1498_SSOT,
        }
    }
}

/// Pure idle-GPU telemetry snapshot checked before leasing any trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiveIdleTelemetry {
    pub allowlisted: bool,
    pub telemetry_ok: bool,
    pub foreign_procs: u64,
    pub used_vram_mib: u64,
    pub free_vram_mib: u64,
    pub req_vram_mib: u64,
    pub temp_c: u64,
    pub idle_secs: u64,
}

impl HiveIdleTelemetry {
    #[inline]
    pub const fn admits(self, policy: HivePolicy) -> bool {
        hive_idle_gpu_admit_1498_ir(
            self.allowlisted,
            self.telemetry_ok,
            self.foreign_procs,
            self.used_vram_mib,
            policy.max_idle_vram_mib,
            self.free_vram_mib,
            self.req_vram_mib,
            self.temp_c,
            policy.max_temp_c,
            self.idle_secs,
            policy.min_idle_secs,
        )
    }
}

/// Monotonic per-device GPU-second budget ledger (`checked_add` overflow-safe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiveBudgetLedger {
    pub used_secs: u64,
    pub daily_cap_secs: u64,
}

impl HiveBudgetLedger {
    pub const fn new(daily_cap_secs: u64) -> Self {
        Self {
            used_secs: 0,
            daily_cap_secs,
        }
    }

    #[inline]
    pub const fn remaining_secs(self) -> u64 {
        self.daily_cap_secs.saturating_sub(self.used_secs)
    }

    #[inline]
    pub const fn can_admit(self, trial_secs: u64) -> bool {
        if trial_secs == 0 {
            return false;
        }
        match self.used_secs.checked_add(trial_secs) {
            Some(next) => next <= self.daily_cap_secs,
            None => false,
        }
    }

    /// Atomically charge `trial_secs`; leaves `self.used_secs` untouched on any error.
    pub fn try_charge(&mut self, trial_secs: u64) -> Result<(), HiveError> {
        if trial_secs == 0 {
            return Err(HiveError::BudgetExhaustedOrOverflow);
        }
        let Some(next) = self.used_secs.checked_add(trial_secs) else {
            return Err(HiveError::BudgetExhaustedOrOverflow);
        };
        if next > self.daily_cap_secs {
            return Err(HiveError::BudgetExhaustedOrOverflow);
        }
        self.used_secs = next;
        Ok(())
    }
}

/// Pure verification evidence summary evaluated against Lean SSOT promotion rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiveVerificationEvidence {
    pub exact_0ulp: bool,
    pub held_out: bool,
    pub foreground_ok: bool,
    pub target_digest_match: bool,
    pub abba_rounds: u64,
    pub abba_mean_gain_bps: i64,
    pub abba_ci_lo_bps: i64,
    pub abba_ci_hi_bps: i64,
}

impl HiveVerificationEvidence {
    #[inline]
    pub const fn passes(self, policy: HivePolicy) -> bool {
        let gain_u64 = if self.abba_mean_gain_bps > 0 {
            self.abba_mean_gain_bps as u64
        } else {
            0
        };
        let ci_lo_u64 = if self.abba_ci_lo_bps > 0 {
            self.abba_ci_lo_bps as u64
        } else {
            0
        };
        let ci_lo_pos = self.abba_ci_lo_bps > 0;
        let min_rounds = if policy.min_abba_rounds < HIVE_MIN_ABBA_ROUNDS_GATE4_1498_SSOT as u64 {
            HIVE_MIN_ABBA_ROUNDS_GATE4_1498_SSOT as u64
        } else {
            policy.min_abba_rounds
        };
        hive_evidence_passes_1498_ir(
            self.exact_0ulp,
            self.held_out,
            self.foreground_ok,
            self.target_digest_match,
            ci_lo_pos,
            self.abba_rounds,
            min_rounds,
            gain_u64,
            policy.min_gain_bps,
            ci_lo_u64,
        )
    }
}

/// Pure numeric task state core (Aeneas-verifiable `&mut self` transitions with zero `String`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiveTaskCore {
    pub family: HiveScheduleFamily,
    pub state: HiveTaskState,
    pub epoch: u64,
    pub attempts: u64,
    pub lease_expiry_secs: u64,
    pub promoted: bool,
    pub target_digest_hi: u64,
    pub target_digest_lo: u64,
}

impl HiveTaskCore {
    pub const fn new(
        family: HiveScheduleFamily,
        target_digest_hi: u64,
        target_digest_lo: u64,
    ) -> Self {
        Self {
            family,
            state: HiveTaskState::Queued,
            epoch: 0,
            attempts: 0,
            lease_expiry_secs: 0,
            promoted: false,
            target_digest_hi,
            target_digest_lo,
        }
    }

    pub const fn matches_target(&self, hi: u64, lo: u64) -> bool {
        self.target_digest_hi == hi && self.target_digest_lo == lo
    }

    /// Acquire a single live lease (monotonic `epoch`, fails closed on active conflict/terminal/unidle/budget).
    pub fn try_lease(
        &mut self,
        now_secs: u64,
        lease_ttl_secs: u64,
        trial_budget_secs: u64,
        idle: HiveIdleTelemetry,
        budget: &mut HiveBudgetLedger,
        policy: HivePolicy,
    ) -> Result<u64, HiveError> {
        if !self.family.is_eligible() {
            return Err(HiveError::IneligibleScheduleFamily);
        }
        if self.state.is_terminal() {
            return Err(HiveError::TerminalStateImmutable);
        }
        let idle_ok = idle.admits(policy);
        if !idle_ok {
            return Err(HiveError::GpuNotIdleOrDisallowed);
        }
        let budget_ok = budget.can_admit(trial_budget_secs);
        if !budget_ok {
            return Err(HiveError::BudgetExhaustedOrOverflow);
        }
        if self.state == HiveTaskState::Leased && now_secs < self.lease_expiry_secs {
            return Err(HiveError::ActiveLeaseConflict);
        }
        if !hive_lease_eligible_1498_ir(
            self.state.code(),
            self.attempts,
            policy.max_retries,
            now_secs,
            self.lease_expiry_secs,
            budget_ok,
            idle_ok,
            true,
        ) {
            return Err(HiveError::RetriesExhausted);
        }
        let Some(next_epoch) = self.epoch.checked_add(1) else {
            return Err(HiveError::EpochOverflow);
        };
        let Some(next_attempts) = self.attempts.checked_add(1) else {
            return Err(HiveError::RetriesExhausted);
        };
        let Some(next_expiry) = now_secs.checked_add(lease_ttl_secs) else {
            return Err(HiveError::EpochOverflow);
        };
        budget.try_charge(trial_budget_secs)?;
        self.state = HiveTaskState::Leased;
        self.epoch = next_epoch;
        self.attempts = next_attempts;
        self.lease_expiry_secs = next_expiry;
        Ok(next_epoch)
    }

    /// Record discovery result for `msg_epoch`; rejects stale epochs fail-closed.
    pub fn record_discovery(
        &mut self,
        msg_epoch: u64,
        candidate_promising: bool,
    ) -> Result<HiveTaskState, HiveError> {
        if self.state.is_terminal() {
            return Err(HiveError::TerminalStateImmutable);
        }
        if self.state != HiveTaskState::Leased {
            return Err(HiveError::InvalidStateTransition);
        }
        if self.epoch == 0 || msg_epoch != self.epoch {
            return Err(HiveError::StaleOrInvalidEpoch);
        }
        self.state = if candidate_promising {
            HiveTaskState::Discovered
        } else {
            HiveTaskState::Rejected
        };
        Ok(self.state)
    }

    /// Move a discovered candidate into independent held-out verification queue.
    pub fn queue_verification(&mut self, msg_epoch: u64) -> Result<(), HiveError> {
        if self.state != HiveTaskState::Discovered {
            return Err(HiveError::InvalidStateTransition);
        }
        if self.epoch == 0 || msg_epoch != self.epoch {
            return Err(HiveError::StaleOrInvalidEpoch);
        }
        self.state = HiveTaskState::VerificationQueued;
        Ok(())
    }

    /// Record independent held-out verification outcome (`Validated` or `Rejected`).
    pub fn record_verification(
        &mut self,
        msg_epoch: u64,
        evidence: HiveVerificationEvidence,
        policy: HivePolicy,
    ) -> Result<HiveTaskState, HiveError> {
        if self.state.is_terminal() {
            return Err(HiveError::TerminalStateImmutable);
        }
        if self.state != HiveTaskState::VerificationQueued {
            return Err(HiveError::InvalidStateTransition);
        }
        if self.epoch == 0 || msg_epoch != self.epoch {
            return Err(HiveError::StaleOrInvalidEpoch);
        }
        self.state = if evidence.passes(policy) {
            HiveTaskState::Validated
        } else {
            HiveTaskState::Rejected
        };
        Ok(self.state)
    }

    /// Safely interrupt an active lease on foreground demand, thermal spike, or shutdown.
    pub fn record_interrupt(&mut self, msg_epoch: u64) -> Result<(), HiveError> {
        if self.state.is_terminal() {
            return Err(HiveError::TerminalStateImmutable);
        }
        if self.state != HiveTaskState::Leased {
            return Err(HiveError::InvalidStateTransition);
        }
        if self.epoch == 0 || msg_epoch != self.epoch {
            return Err(HiveError::StaleOrInvalidEpoch);
        }
        self.state = HiveTaskState::Interrupted;
        self.lease_expiry_secs = 0;
        Ok(())
    }

    /// One-shot idempotent Issue-draft promotion guard (never promotes twice or on stale epoch/wrong target).
    pub fn try_promote_once(
        &mut self,
        msg_epoch: u64,
        msg_target_hi: u64,
        msg_target_lo: u64,
        evidence: HiveVerificationEvidence,
        daily_issues_emitted: u64,
        policy: HivePolicy,
    ) -> Result<(), HiveError> {
        if self.promoted {
            return Err(HiveError::AlreadyPromoted);
        }
        if self.epoch == 0 || msg_epoch != self.epoch {
            return Err(HiveError::StaleOrInvalidEpoch);
        }
        let target_ok = self.matches_target(msg_target_hi, msg_target_lo);
        if !target_ok {
            return Err(HiveError::TargetDigestMismatch);
        }
        let ev_ok = evidence.passes(policy);
        if !ev_ok {
            return Err(HiveError::EvidenceFailedGate);
        }
        let cap_ok = daily_issues_emitted < policy.daily_issue_cap;
        if !cap_ok {
            return Err(HiveError::DailyIssueCapReached);
        }
        if !hive_can_promote_1498_ir(
            self.state.code(),
            self.epoch,
            msg_epoch,
            self.promoted,
            ev_ok,
            target_ok,
            cap_ok,
        ) {
            return Err(HiveError::InvalidStateTransition);
        }
        self.promoted = true;
        Ok(())
    }
}

/// Canonical privacy-clean target identity (`SHA-256` hashed).
/// Deliberately excludes GPU UUID, hostname, local home paths, weights, and user prompts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiveTargetIdentity {
    pub source_commit: String,
    pub contract_rev: String,
    pub model_digest: String,
    pub shape_key: String,
    pub family: HiveScheduleFamily,
    pub baseline_knob: String,
    pub candidate_knob: String,
    pub sku_key: String,
    pub driver_key: String,
    pub power_profile: String,
    pub fixture_digest: String,
}

impl HiveTargetIdentity {
    pub fn canonical_serialization(&self) -> String {
        format!(
            "v1|commit={}|contract={}|model={}|shape={}|family={}|base={}|cand={}|sku={}|driver={}|power={}|fixture={}",
            self.source_commit,
            self.contract_rev,
            self.model_digest,
            self.shape_key,
            self.family.as_str(),
            self.baseline_knob,
            self.candidate_knob,
            self.sku_key,
            self.driver_key,
            self.power_profile,
            self.fixture_digest,
        )
    }

    pub fn sha256_id(&self) -> String {
        sha256_hex(self.canonical_serialization().as_bytes())
    }

    pub fn digest_u64_pair(&self) -> (u64, u64) {
        let hex = self.sha256_id();
        let hi = u64::from_str_radix(&hex[0..16], 16).unwrap_or(0);
        let lo = u64::from_str_radix(&hex[16..32], 16).unwrap_or(0);
        (hi, lo)
    }
}

/// Planned candidate emitted by existing `leansonic-tuner` SM120 cliff pruner + SOL ceiling.
#[derive(Debug, Clone)]
pub struct PlannedHiveCandidate {
    pub label: String,
    pub family: HiveScheduleFamily,
    pub role: HiveTaskRole,
    pub baseline_knob: String,
    pub candidate_knob: String,
    pub shape_key: String,
    pub tuner_score: f64,
    pub sol_bw_mbps: u64,
    pub hypothesis: String,
}

/// Generate Lean-pruned exact Dory2 Phase 1 schedule candidates using existing `leansonic-tuner`
/// (`CandidateKnob` / `evaluate_candidate` / `rank_valid_candidates` / `perf_laws.ssot.json`).
/// Returns `Err` fail-closed on unknown SKU profiles (`lean_ssot_sol_ceiling_for_sku == None`).
pub fn plan_dory2_phase1_candidates(
    sku: &BlackwellSkuProfile,
) -> Result<Vec<PlannedHiveCandidate>, String> {
    let ceiling = lean_ssot_sol_ceiling_for_sku(sku).ok_or_else(|| {
        format!(
            "fail-closed: unknown GPU SKU `{}` not in Lean SSOT",
            sku.name
        )
    })?;

    // Static SM120 discrete-cliff screening via existing `rank_valid_candidates`
    let knobs = vec![
        CandidateKnob {
            label: "dory2_prefill_chunk_2048_to_4096_pos_ctrl".into(),
            tile_m: 64,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 256,
            est_regs_per_thread: 64,
            user_smem_bytes: 16384,
            ctas_per_sm: 2,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
        CandidateKnob {
            label: "dory2_gdp_cta_192_noise_ctrl".into(),
            tile_m: 16,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 128,
            est_regs_per_thread: 48,
            user_smem_bytes: 2560,
            ctas_per_sm: 2,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
        CandidateKnob {
            label: "dory2_prefill_chunk_2048_vs_4096".into(),
            tile_m: 64,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 256,
            est_regs_per_thread: 64,
            user_smem_bytes: 16384,
            ctas_per_sm: 2,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
    ];

    let ranked = rank_valid_candidates(sku, knobs.clone());
    if ranked.len() != knobs.len() {
        return Err(format!(
            "SM120 discrete-cliff pruner rejected {}/{} Dory2 candidates on `{}`",
            knobs.len() - ranked.len(),
            knobs.len(),
            sku.name
        ));
    }

    let score_for = |lbl: &str| -> f64 {
        knobs
            .iter()
            .find(|k| k.label == lbl)
            .and_then(|k| evaluate_candidate(sku, k.clone()).ok())
            .map(|e| e.composite_score)
            .unwrap_or(0.0)
    };

    Ok(vec![
        PlannedHiveCandidate {
            label: "dory2_prefill_chunk_2048_to_4096_pos_ctrl".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::PositiveControl,
            baseline_knob: "prefill_chunk=2048,wy_gdp=1,k=4".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=4".into(),
            shape_key: "dory2_4b_q8_k4_p8192_prefill".into(),
            tuner_score: score_for("dory2_prefill_chunk_2048_to_4096_pos_ctrl"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Historical #1452 Track 1 positive control: widen Dory2 prefill chunk from 2048 to 4096 with WY-GDP to amortize Blackwell GEMM/kernel launch overhead at 0-ULP.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_gdp_cta_192_noise_ctrl".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NoiseControl,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=1,k=4".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,k=4".into(),
            shape_key: "dory2_4b_q8_k4_p128_gen256_solo".into(),
            tuner_score: score_for("dory2_gdp_cta_192_noise_ctrl"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Unmodified-binary A-vs-A noise control: must fail Gate 4 positive-speedup threshold and never promote.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_prefill_chunk_2048_vs_4096".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=4096,wy_gdp=1,k=4".into(),
            candidate_knob: "prefill_chunk=2048,wy_gdp=1,k=4".into(),
            shape_key: "dory2_4b_q8_k4_p8192_prefill".into(),
            tuner_score: score_for("dory2_prefill_chunk_2048_vs_4096"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Novel chunk-width sweep (current default 4096 -> 2048) on 8K prefill to test L2 working-set residency vs GEMM launch amortization at 0-ULP.".into(),
        },
    ])
}

// ---------------------------------------------------------------------------
// Phase 2 Multi-Host Coordination, Watchdog & Isolated Publisher Helpers
// ---------------------------------------------------------------------------

/// Strict caller role separating GPU workers from the isolated opt-in Issue publisher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiveCallerRole {
    Worker = 0,
    Publisher = 1,
    Coordinator = 2,
}

impl HiveCallerRole {
    pub const fn code(self) -> u64 {
        match self {
            Self::Worker => HIVE_ROLE_WORKER_1498_SSOT,
            Self::Publisher => HIVE_ROLE_PUBLISHER_1498_SSOT,
            Self::Coordinator => HIVE_ROLE_COORDINATOR_1498_SSOT,
        }
    }
}

/// Constant-time byte-slice comparison for bearer tokens (zero external crates).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Lean-verified reboot-safe & expiry-only lease reclamation check (`PrivateHivePhase2_1498.lean`).
/// `same_host` scopes `boot_id` reboot detection strictly to the host that holds the lease so
/// multi-host workers with distinct `boot_id`s never reclaim each other's active leases.
#[allow(clippy::too_many_arguments)]
pub const fn is_lease_reclaimable(
    state: HiveTaskState,
    now_secs: u64,
    lease_expiry_secs: u64,
    same_host: bool,
    lease_boot_hi: u64,
    lease_boot_lo: u64,
    host_boot_hi: u64,
    host_boot_lo: u64,
) -> bool {
    hive_lease_reclaimable_1498_ir(
        state.code(),
        now_secs,
        lease_expiry_secs,
        same_host,
        lease_boot_hi,
        lease_boot_lo,
        host_boot_hi,
        host_boot_lo,
    )
}

/// Lean-verified monotonic idempotent coordinator merge predicate (`PrivateHivePhase2_1498.lean`).
pub const fn merge_should_take_incoming(
    same_target: bool,
    loc_state: HiveTaskState,
    loc_epoch: u64,
    loc_promoted: bool,
    inc_state: HiveTaskState,
    inc_epoch: u64,
    inc_promoted: bool,
) -> bool {
    hive_merge_take_incoming_1498_ir(
        same_target,
        loc_state.code(),
        loc_epoch,
        loc_promoted,
        inc_state.code(),
        inc_epoch,
        inc_promoted,
    )
}

/// Lean-verified cross-epoch published-dedup absorption predicate (`#1526`):
/// absorbs duplicate-prevention status without mutating terminal `epoch`, `promoted`, or `verify_receipt`.
pub const fn merge_should_absorb_published_dedup(
    same_target: bool,
    loc_state: HiveTaskState,
    loc_published_dedup: bool,
    inc_state: HiveTaskState,
    inc_published: bool,
) -> bool {
    hive_merge_absorb_published_dedup_1498_ir(
        same_target,
        loc_state.code(),
        loc_published_dedup,
        inc_state.code(),
        inc_published,
    )
}

/// Lean-verified bearer-token & role isolation guard (`Worker` can never authorize `Publisher`).
pub const fn authorize_role(
    token_match: bool,
    caller_role: HiveCallerRole,
    required_role: HiveCallerRole,
) -> bool {
    hive_auth_role_admit_1498_ir(token_match, caller_role.code(), required_role.code())
}

/// Lean-verified isolated opt-in Issue publisher dedup & daily-cap guard.
#[allow(clippy::too_many_arguments)]
pub const fn can_publish_issue(
    opt_in_enabled: bool,
    caller_role: HiveCallerRole,
    state: HiveTaskState,
    already_promoted: bool,
    existing_issue_found: bool,
    hygiene_clean: bool,
    daily_published: u64,
    daily_cap: u64,
) -> bool {
    hive_publish_admit_1498_ir(
        opt_in_enabled,
        caller_role.code(),
        state.code(),
        already_promoted,
        existing_issue_found,
        hygiene_clean,
        daily_published,
        daily_cap,
    )
}

/// Lean-verified 24/7 opportunistic watchdog fail-closed cycle admission guard.
#[allow(clippy::too_many_arguments)]
pub const fn watchdog_admits_cycle(
    stop_sentinel: bool,
    foreground_active: bool,
    telemetry_ok: bool,
    cooldown_elapsed: bool,
    disk_free_mib: u64,
    min_disk_mib: u64,
    trial_budget_secs: u64,
    remaining_budget_secs: u64,
) -> bool {
    hive_watchdog_admit_1498_ir(
        stop_sentinel,
        foreground_active,
        telemetry_ok,
        cooldown_elapsed,
        disk_free_mib,
        min_disk_mib,
        trial_budget_secs,
        remaining_budget_secs,
    )
}

/// Lean-verified Phase 3 continuous idle-streak transition (`PrivateHivePhase2_1498.lean`, `#1525`):
/// - Returns `0` on the first observation or immediately after any reset (`has_prev_idle_sample == false`).
/// - Otherwise advances `prev_streak_secs` by `min(requested_step_secs, monotonic_elapsed_secs)` iff
///   the GPU is idle with no foreground demand and no `STOP` sentinel; resets immediately to `0` on activity.
pub const fn idle_streak_next(
    prev_streak_secs: u64,
    requested_step_secs: u64,
    monotonic_elapsed_secs: u64,
    has_prev_idle_sample: bool,
    gpu_idle_ok: bool,
    fg_active: bool,
    stop_sentinel: bool,
) -> u64 {
    hive_idle_streak_next_1498_ir(
        prev_streak_secs,
        requested_step_secs,
        monotonic_elapsed_secs,
        has_prev_idle_sample,
        gpu_idle_ok,
        fg_active,
        stop_sentinel,
    )
}

/// Lean-verified Phase 3 continuous idle-trigger readiness (`streak_secs >= trigger_secs`,
/// default `900s = 15 min` via `HIVE_DEFAULT_IDLE_TRIGGER_SECS_1498_SSOT`).
pub const fn idle_trigger_ready(streak_secs: u64, trigger_secs: u64) -> bool {
    hive_idle_trigger_ready_1498_ir(streak_secs, trigger_secs)
}

/// Phase 2 expanded exact `0-ULP` candidate set across chunk widths & CUDA Graph capture,
/// statically screened by `rank_valid_candidates` and bound strictly per target SKU.
pub fn plan_dory2_phase2_candidates(
    sku: &BlackwellSkuProfile,
) -> Result<Vec<PlannedHiveCandidate>, String> {
    let mut cands = plan_dory2_phase1_candidates(sku)?;
    let ceiling = lean_ssot_sol_ceiling_for_sku(sku).ok_or_else(|| {
        format!(
            "fail-closed: unknown GPU SKU `{}` not in Lean SSOT",
            sku.name
        )
    })?;

    let extra_knobs = vec![
        CandidateKnob {
            label: "dory2_prefill_chunk_4096_to_1024_sweep".into(),
            tile_m: 64,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 256,
            est_regs_per_thread: 64,
            user_smem_bytes: 16384,
            ctas_per_sm: 2,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
        CandidateKnob {
            label: "dory2_cuda_graph_off_to_on_ctrl".into(),
            tile_m: 16,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 128,
            est_regs_per_thread: 48,
            user_smem_bytes: 2560,
            ctas_per_sm: 2,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
    ];
    let ranked = rank_valid_candidates(sku, extra_knobs.clone());
    if ranked.len() != extra_knobs.len() {
        return Err(format!(
            "SM120 discrete-cliff pruner rejected {}/{} Phase 2 Dory2 candidates on `{}`",
            extra_knobs.len() - ranked.len(),
            extra_knobs.len(),
            sku.name
        ));
    }
    let score_for = |lbl: &str| -> f64 {
        extra_knobs
            .iter()
            .find(|k| k.label == lbl)
            .and_then(|k| evaluate_candidate(sku, k.clone()).ok())
            .map(|e| e.composite_score)
            .unwrap_or(0.0)
    };

    cands.push(PlannedHiveCandidate {
        label: "dory2_prefill_chunk_4096_to_1024_sweep".into(),
        family: HiveScheduleFamily::Dory2PrefillChunk,
        role: HiveTaskRole::NovelCandidate,
        baseline_knob: "prefill_chunk=4096,wy_gdp=1,k=4".into(),
        candidate_knob: "prefill_chunk=1024,wy_gdp=1,k=4".into(),
        shape_key: "dory2_4b_q8_k4_p8192_prefill".into(),
        tuner_score: score_for("dory2_prefill_chunk_4096_to_1024_sweep"),
        sol_bw_mbps: ceiling.sustained_bw_mbps,
        hypothesis: "Phase 2 novel chunk-width sweep (4096 -> 1024) on 8K prefill to measure finer L2 residency vs GEMM launch amortization at 0-ULP.".into(),
    });
    cands.push(PlannedHiveCandidate {
        label: "dory2_cuda_graph_off_to_on_ctrl".into(),
        family: HiveScheduleFamily::Dory2CudaGraph,
        role: HiveTaskRole::PositiveControl,
        baseline_knob: "gdp_cta=192,gqa3_splitkv=1,graph=0,k=4".into(),
        candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=4".into(),
        shape_key: "dory2_4b_q8_k4_p128_gen256_solo".into(),
        tuner_score: score_for("dory2_cuda_graph_off_to_on_ctrl"),
        sol_bw_mbps: ceiling.sustained_bw_mbps,
        hypothesis: "Phase 2 decode positive control: enable CUDA Graph replay on K=4 solo decode to eliminate host launch overhead at 0-ULP.".into(),
    });
    Ok(cands)
}

/// Phase 2 extended exact `0-ULP` 12-candidate schedule matrix across 8K/16K prefill chunks,
/// WY-GDP, K=1/K=4 GDP CTA counts, 4K-context GQA3 Split-KV, and K=1/K=4 CUDA Graph replay.
pub fn plan_dory2_phase2_extended_candidates(
    sku: &BlackwellSkuProfile,
) -> Result<Vec<PlannedHiveCandidate>, String> {
    let mut cands = plan_dory2_phase2_candidates(sku)?;
    let ceiling = lean_ssot_sol_ceiling_for_sku(sku).ok_or_else(|| {
        format!(
            "fail-closed: unknown GPU SKU `{}` not in Lean SSOT",
            sku.name
        )
    })?;

    let prefill_knob = |lbl: &str| CandidateKnob {
        label: lbl.into(),
        tile_m: 64,
        tile_n: 128,
        tile_k: 64,
        stages: 2,
        threads_per_cta: 256,
        est_regs_per_thread: 64,
        user_smem_bytes: 16384,
        ctas_per_sm: 2,
        cluster_ctas: 1,
        min_required_l1_kib: 64,
    };
    let decode_knob = |lbl: &str| CandidateKnob {
        label: lbl.into(),
        tile_m: 16,
        tile_n: 128,
        tile_k: 64,
        stages: 2,
        threads_per_cta: 128,
        est_regs_per_thread: 48,
        user_smem_bytes: 2560,
        ctas_per_sm: 2,
        cluster_ctas: 1,
        min_required_l1_kib: 64,
    };

    let extra_knobs = vec![
        prefill_knob("dory2_prefill_chunk_2048_to_4096_p16k"),
        prefill_knob("dory2_prefill_chunk_4096_to_3072_p16k"),
        prefill_knob("dory2_prefill_wy_gdp_off_to_on_p8k"),
        decode_knob("dory2_gdp_cta_192_to_96_k4_decode"),
        decode_knob("dory2_gdp_cta_192_to_96_k1_decode"),
        decode_knob("dory2_gqa3_splitkv_off_to_on_p4k"),
        decode_knob("dory2_cuda_graph_k1_off_to_on"),
    ];
    let ranked = rank_valid_candidates(sku, extra_knobs.clone());
    if ranked.len() != extra_knobs.len() {
        return Err(format!(
            "SM120 discrete-cliff pruner rejected {}/{} extended Dory2 candidates on `{}`",
            extra_knobs.len() - ranked.len(),
            extra_knobs.len(),
            sku.name
        ));
    }
    let score_for = |lbl: &str| -> f64 {
        extra_knobs
            .iter()
            .find(|k| k.label == lbl)
            .and_then(|k| evaluate_candidate(sku, k.clone()).ok())
            .map(|e| e.composite_score)
            .unwrap_or(0.0)
    };

    cands.extend([
        PlannedHiveCandidate {
            label: "dory2_prefill_chunk_2048_to_4096_p16k".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=2048,wy_gdp=1,k=4,p=16384".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=4,p=16384".into(),
            shape_key: "dory2_4b_q8_k4_p16384_prefill".into(),
            tuner_score: score_for("dory2_prefill_chunk_2048_to_4096_p16k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "16K prefill chunk widening (2048 -> 4096) across SKUs to test whether longer prompts unlock chunk-4096 wins even on lower-TDP GPUs.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_prefill_chunk_4096_to_3072_p16k".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=4096,wy_gdp=1,k=4,p=16384".into(),
            candidate_knob: "prefill_chunk=3072,wy_gdp=1,k=4,p=16384".into(),
            shape_key: "dory2_4b_q8_k4_p16384_prefill".into(),
            tuner_score: score_for("dory2_prefill_chunk_4096_to_3072_p16k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Intermediate 3072-token prefill chunk on 16K prompts to test L2 working-set residency vs GEMM tile efficiency at 0-ULP.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_prefill_wy_gdp_off_to_on_p8k".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=4096,wy_gdp=0,k=4,p=8192".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=4,p=8192".into(),
            shape_key: "dory2_4b_q8_k4_p8192_prefill".into(),
            tuner_score: score_for("dory2_prefill_wy_gdp_off_to_on_p8k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Quantify WY-GDP prefill exact speedup per Blackwell SKU on 8K prefill at chunk=4096.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_gdp_cta_192_to_96_k4_decode".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=4,p=128,gen=256".into(),
            candidate_knob: "gdp_cta=96,gqa3_splitkv=1,graph=1,k=4,p=128,gen=256".into(),
            shape_key: "dory2_4b_q8_k4_p128_gen256_solo".into(),
            tuner_score: score_for("dory2_gdp_cta_192_to_96_k4_decode"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Test whether lower-SM Blackwell SKUs (5060 Ti 36 SMs / 5070 Ti 70 SMs / PRO 4500 82 SMs) benefit from 96 vs 192 GDP CTAs on K=4 solo decode.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_gdp_cta_192_to_96_k1_decode".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=1,p=128,gen=256".into(),
            candidate_knob: "gdp_cta=96,gqa3_splitkv=1,graph=1,k=1,p=128,gen=256".into(),
            shape_key: "dory2_4b_q8_k1_p128_gen256_solo".into(),
            tuner_score: score_for("dory2_gdp_cta_192_to_96_k1_decode"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Test 192 -> 96 GDP CTA schedule on K=1 solo decode across distinct Blackwell SM counts at 0-ULP.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_gqa3_splitkv_off_to_on_p4k".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=0,graph=1,k=4,p=4096,gen=128".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=4,p=4096,gen=128".into(),
            shape_key: "dory2_4b_q8_k4_p4096_gen128_solo".into(),
            tuner_score: score_for("dory2_gqa3_splitkv_off_to_on_p4k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Measure GQA3 uint4 dynamic Split-KV exact gain on 4K-context K=4 decode across 4 Blackwell SKUs.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_cuda_graph_k1_off_to_on".into(),
            family: HiveScheduleFamily::Dory2CudaGraph,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=1,graph=0,k=1,p=128,gen=256".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=1,p=128,gen=256".into(),
            shape_key: "dory2_4b_q8_k1_p128_gen256_solo".into(),
            tuner_score: score_for("dory2_cuda_graph_k1_off_to_on"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Quantify CUDA Graph capture speedup on K=1 fast solo decode across all 4 Blackwell SKUs at 0-ULP.".into(),
        },
    ]);
    Ok(cands)
}

/// Phase 3 Wave 2 exact `0-ULP` 8-candidate schedule matrix:
/// - 3-point GQA3 Split-KV context sweep (`p=1024, 2048, 8192`) to diagnose the `5060 Ti`
///   `p=4096` `0-ULP` boundary and cross-SKU Split-KV breakeven points,
/// - Elastic mid-loop (`K=2`, `K=3`) decode CTA, CUDA Graph, and 8K/16K prefill chunk sweeps,
/// - 16K long-context WY-GDP exact gain probe.
pub fn plan_dory2_wave2_candidates(
    sku: &BlackwellSkuProfile,
) -> Result<Vec<PlannedHiveCandidate>, String> {
    let ceiling = lean_ssot_sol_ceiling_for_sku(sku).ok_or_else(|| {
        format!(
            "fail-closed: unknown GPU SKU `{}` not in Lean SSOT",
            sku.name
        )
    })?;
    let prefill_knob = |lbl: &str| CandidateKnob {
        label: lbl.into(),
        tile_m: 64,
        tile_n: 128,
        tile_k: 64,
        stages: 2,
        threads_per_cta: 256,
        est_regs_per_thread: 64,
        user_smem_bytes: 16384,
        ctas_per_sm: 2,
        cluster_ctas: 1,
        min_required_l1_kib: 64,
    };
    let decode_knob = |lbl: &str| CandidateKnob {
        label: lbl.into(),
        tile_m: 16,
        tile_n: 128,
        tile_k: 64,
        stages: 2,
        threads_per_cta: 128,
        est_regs_per_thread: 48,
        user_smem_bytes: 2560,
        ctas_per_sm: 2,
        cluster_ctas: 1,
        min_required_l1_kib: 64,
    };
    let knobs = vec![
        decode_knob("dory2_w2_gqa3_splitkv_p1024"),
        decode_knob("dory2_w2_gqa3_splitkv_p2048"),
        decode_knob("dory2_w2_gqa3_splitkv_p8192"),
        decode_knob("dory2_w2_gdp_cta_192_to_96_k2"),
        prefill_knob("dory2_w2_prefill_chunk_2048_to_4096_k2_p8k"),
        prefill_knob("dory2_w2_prefill_chunk_2048_to_4096_k3_p16k"),
        decode_knob("dory2_w2_cuda_graph_k2_ctrl"),
        prefill_knob("dory2_w2_wy_gdp_off_to_on_p16k"),
    ];
    let ranked = rank_valid_candidates(sku, knobs.clone());
    if ranked.len() != knobs.len() {
        return Err(format!(
            "SM120 discrete-cliff pruner rejected {}/{} Wave 2 Dory2 candidates on `{}`",
            knobs.len() - ranked.len(),
            knobs.len(),
            sku.name
        ));
    }
    let score_for = |lbl: &str| -> f64 {
        knobs
            .iter()
            .find(|k| k.label == lbl)
            .and_then(|k| evaluate_candidate(sku, k.clone()).ok())
            .map(|e| e.composite_score)
            .unwrap_or(0.0)
    };
    Ok(vec![
        PlannedHiveCandidate {
            label: "dory2_w2_gqa3_splitkv_p1024".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=0,graph=1,k=4,p=1024,gen=128".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=4,p=1024,gen=128".into(),
            shape_key: "dory2_4b_q8_k4_p1024_gen128_solo".into(),
            tuner_score: score_for("dory2_w2_gqa3_splitkv_p1024"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 GQA3 Split-KV 1K-context crossover & 0-ULP diagnostic across 4 Blackwell SKUs.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_gqa3_splitkv_p2048".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=0,graph=1,k=4,p=2048,gen=128".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=4,p=2048,gen=128".into(),
            shape_key: "dory2_4b_q8_k4_p2048_gen128_solo".into(),
            tuner_score: score_for("dory2_w2_gqa3_splitkv_p2048"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 GQA3 Split-KV 2K-context crossover & 0-ULP diagnostic across 4 Blackwell SKUs.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_gqa3_splitkv_p8192".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=0,graph=1,k=4,p=8192,gen=128".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=4,p=8192,gen=128".into(),
            shape_key: "dory2_4b_q8_k4_p8192_gen128_solo".into(),
            tuner_score: score_for("dory2_w2_gqa3_splitkv_p8192"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 GQA3 Split-KV 8K-context scaling & 0-ULP diagnostic across 4 Blackwell SKUs.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_gdp_cta_192_to_96_k2".into(),
            family: HiveScheduleFamily::Dory2GdpCta,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=2,p=128,gen=256".into(),
            candidate_knob: "gdp_cta=96,gqa3_splitkv=1,graph=1,k=2,p=128,gen=256".into(),
            shape_key: "dory2_4b_q8_k2_p128_gen256_solo".into(),
            tuner_score: score_for("dory2_w2_gdp_cta_192_to_96_k2"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 elastic K=2 GDP CTA 192 -> 96 wave-quantization test across 36..110 SM Blackwell SKUs.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_prefill_chunk_2048_to_4096_k2_p8k".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=2048,wy_gdp=1,k=2,p=8192".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=2,p=8192".into(),
            shape_key: "dory2_4b_q8_k2_p8192_prefill".into(),
            tuner_score: score_for("dory2_w2_prefill_chunk_2048_to_4096_k2_p8k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 elastic K=2 8K prefill chunk widening (2048 -> 4096) at 0-ULP.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_prefill_chunk_2048_to_4096_k3_p16k".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=2048,wy_gdp=1,k=3,p=16384".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=3,p=16384".into(),
            shape_key: "dory2_4b_q8_k3_p16384_prefill".into(),
            tuner_score: score_for("dory2_w2_prefill_chunk_2048_to_4096_k3_p16k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 elastic K=3 16K prefill chunk widening (2048 -> 4096) at 0-ULP.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_cuda_graph_k2_ctrl".into(),
            family: HiveScheduleFamily::Dory2CudaGraph,
            role: HiveTaskRole::PositiveControl,
            baseline_knob: "gdp_cta=192,gqa3_splitkv=1,graph=0,k=2,p=128,gen=256".into(),
            candidate_knob: "gdp_cta=192,gqa3_splitkv=1,graph=1,k=2,p=128,gen=256".into(),
            shape_key: "dory2_4b_q8_k2_p128_gen256_solo".into(),
            tuner_score: score_for("dory2_w2_cuda_graph_k2_ctrl"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 K=2 positive control: CUDA Graph replay off -> on at 0-ULP.".into(),
        },
        PlannedHiveCandidate {
            label: "dory2_w2_wy_gdp_off_to_on_p16k".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            role: HiveTaskRole::NovelCandidate,
            baseline_knob: "prefill_chunk=4096,wy_gdp=0,k=4,p=16384".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=4,p=16384".into(),
            shape_key: "dory2_4b_q8_k4_p16384_prefill".into(),
            tuner_score: score_for("dory2_w2_wy_gdp_off_to_on_p16k"),
            sol_bw_mbps: ceiling.sustained_bw_mbps,
            hypothesis: "Wave 2 long-context 16K WY-GDP exact speedup quantification across all 4 Blackwell SKUs.".into(),
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_ok() -> HiveIdleTelemetry {
        HiveIdleTelemetry {
            allowlisted: true,
            telemetry_ok: true,
            foreign_procs: 0,
            used_vram_mib: 8,
            free_vram_mib: 70_000,
            req_vram_mib: 6_000,
            temp_c: 40,
            idle_secs: 300,
        }
    }

    fn good_evidence() -> HiveVerificationEvidence {
        HiveVerificationEvidence {
            exact_0ulp: true,
            held_out: true,
            foreground_ok: true,
            target_digest_match: true,
            abba_rounds: 6,
            abba_mean_gain_bps: 260,
            abba_ci_lo_bps: 180,
            abba_ci_hi_bps: 340,
        }
    }

    #[test]
    fn hive_core_enforces_all_lean_1498_invariants() {
        let pol = HivePolicy::default();
        let mut bud = HiveBudgetLedger::new(600);

        // 1. Ineligible schedule families rejected fail-closed
        let mut bad_fam = HiveTaskCore::new(HiveScheduleFamily::IneligibleSplitKOrderChange, 1, 2);
        assert_eq!(
            bad_fam.try_lease(100, 60, 30, idle_ok(), &mut bud, pol),
            Err(HiveError::IneligibleScheduleFamily)
        );
        assert_eq!(bud.used_secs, 0);

        // 2. Unidle / non-allowlisted / unobservable / foreign-proc / thermal / VRAM GPUs rejected
        let mut task = HiveTaskCore::new(HiveScheduleFamily::Dory2GdpCta, 0xAA, 0xBB);
        for bad_idle in [
            HiveIdleTelemetry {
                allowlisted: false,
                ..idle_ok()
            },
            HiveIdleTelemetry {
                telemetry_ok: false,
                ..idle_ok()
            },
            HiveIdleTelemetry {
                foreign_procs: 1,
                ..idle_ok()
            },
            HiveIdleTelemetry {
                used_vram_mib: 600,
                ..idle_ok()
            },
            HiveIdleTelemetry {
                free_vram_mib: 4_000,
                ..idle_ok()
            },
            HiveIdleTelemetry {
                temp_c: 75,
                ..idle_ok()
            },
            HiveIdleTelemetry {
                idle_secs: 10,
                ..idle_ok()
            },
        ] {
            assert_eq!(
                task.try_lease(100, 60, 30, bad_idle, &mut bud, pol),
                Err(HiveError::GpuNotIdleOrDisallowed)
            );
        }
        assert_eq!(bud.used_secs, 0);

        // 3. Single live lease + monotonic epoch + double-lease conflict rejected
        let ep1 = task
            .try_lease(100, 60, 120, idle_ok(), &mut bud, pol)
            .unwrap();
        assert_eq!(ep1, 1);
        assert_eq!(bud.used_secs, 120);
        assert_eq!(
            task.try_lease(120, 60, 120, idle_ok(), &mut bud, pol),
            Err(HiveError::ActiveLeaseConflict)
        );
        // Expired lease can be reclaimed and increments epoch to 2
        let ep2 = task
            .try_lease(200, 60, 120, idle_ok(), &mut bud, pol)
            .unwrap();
        assert_eq!(ep2, 2);
        assert_eq!(bud.used_secs, 240);

        // 4. Stale epoch 1 cannot discover, queue, validate, interrupt, or promote
        assert_eq!(
            task.record_discovery(ep1, true),
            Err(HiveError::StaleOrInvalidEpoch)
        );
        assert_eq!(
            task.record_interrupt(ep1),
            Err(HiveError::StaleOrInvalidEpoch)
        );

        // 5. Full valid path: Leased -> Discovered -> VerificationQueued -> Validated -> Promoted once
        assert_eq!(
            task.record_discovery(ep2, true).unwrap(),
            HiveTaskState::Discovered
        );
        task.queue_verification(ep2).unwrap();

        // Forged 0-ULP or insufficient gain evidence MUST reject
        let mut fake_ev = good_evidence();
        fake_ev.exact_0ulp = false;
        assert!(!fake_ev.passes(pol));
        let mut low_gain = good_evidence();
        low_gain.abba_mean_gain_bps = 100; // < 150 bps
        assert!(!low_gain.passes(pol));
        let mut neg_ci = good_evidence();
        neg_ci.abba_ci_lo_bps = -5;
        assert!(!neg_ci.passes(pol));

        assert_eq!(
            task.record_verification(ep2, good_evidence(), pol).unwrap(),
            HiveTaskState::Validated
        );

        // 6. Terminal state immutability: Validated cannot be leased or re-validated
        assert_eq!(
            task.try_lease(500, 60, 60, idle_ok(), &mut bud, pol),
            Err(HiveError::TerminalStateImmutable)
        );

        // 7. Target digest mismatch & stale epoch & daily cap rejected before promotion
        assert_eq!(
            task.try_promote_once(ep1, 0xAA, 0xBB, good_evidence(), 0, pol),
            Err(HiveError::StaleOrInvalidEpoch)
        );
        assert_eq!(
            task.try_promote_once(ep2, 0xAA, 0xCC, good_evidence(), 0, pol),
            Err(HiveError::TargetDigestMismatch)
        );
        assert_eq!(
            task.try_promote_once(ep2, 0xAA, 0xBB, good_evidence(), pol.daily_issue_cap, pol),
            Err(HiveError::DailyIssueCapReached)
        );

        // 8. One-shot idempotent promotion succeeds ONCE, then rejects duplicate
        task.try_promote_once(ep2, 0xAA, 0xBB, good_evidence(), 0, pol)
            .unwrap();
        assert!(task.promoted);
        assert_eq!(
            task.try_promote_once(ep2, 0xAA, 0xBB, good_evidence(), 1, pol),
            Err(HiveError::AlreadyPromoted)
        );

        // 9. Budget overflow & exhaustion fail closed without mutation
        let mut max_bud = HiveBudgetLedger::new(u64::MAX);
        max_bud.try_charge(1).unwrap();
        assert_eq!(
            max_bud.try_charge(u64::MAX),
            Err(HiveError::BudgetExhaustedOrOverflow)
        );
        assert_eq!(max_bud.used_secs, 1);
    }

    #[test]
    fn planner_prunes_via_tuner_and_rejects_unknown_sku() {
        let pro5000 = BlackwellSkuProfile::rtx_pro_5000_300w();
        let cands = plan_dory2_phase1_candidates(&pro5000).unwrap();
        assert_eq!(cands.len(), 3);
        assert!(cands.iter().all(|c| c.family.is_eligible()));
        assert_eq!(cands[0].role, HiveTaskRole::PositiveControl);
        assert_eq!(cands[1].role, HiveTaskRole::NoiseControl);
        assert_eq!(cands[2].role, HiveTaskRole::NovelCandidate);

        let mut unknown = pro5000.clone();
        unknown.name = "Unknown Experimental GPU";
        assert!(plan_dory2_phase1_candidates(&unknown).is_err());
    }

    #[test]
    fn hive_phase2_lean_invariants_reclaim_merge_auth_publish_watchdog() {
        // 1. Reboot-safe, host-scoped & expiry-only lease reclamation
        assert!(!is_lease_reclaimable(
            HiveTaskState::Leased,
            100,
            200,
            true,
            0x11,
            0x22,
            0x11,
            0x22
        ));
        assert!(is_lease_reclaimable(
            HiveTaskState::Leased,
            200,
            200,
            true,
            0x11,
            0x22,
            0x11,
            0x22
        ));
        // Same-host reboot (`same_host = true`, distinct boot_id) reclaims immediately
        assert!(is_lease_reclaimable(
            HiveTaskState::Leased,
            100,
            200,
            true,
            0x11,
            0x22,
            0x99,
            0x22
        ));
        // Cross-host unexpired lease (`same_host = false`, distinct boot_id) is NEVER stolen!
        assert!(!is_lease_reclaimable(
            HiveTaskState::Leased,
            100,
            200,
            false,
            0x11,
            0x22,
            0x99,
            0x88
        ));
        // Cross-host EXPIRED lease IS reclaimable
        assert!(is_lease_reclaimable(
            HiveTaskState::Leased,
            200,
            200,
            false,
            0x11,
            0x22,
            0x99,
            0x88
        ));
        assert!(!is_lease_reclaimable(
            HiveTaskState::Validated,
            999,
            1,
            true,
            0,
            0,
            1,
            1
        ));

        // 2. Monotonic idempotent coordinator merge
        // Cross-target rejected fail-closed
        assert!(!merge_should_take_incoming(
            false,
            HiveTaskState::Queued,
            0,
            false,
            HiveTaskState::Validated,
            5,
            true
        ));
        // Idempotent self-merge returns false
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            true,
            HiveTaskState::Validated,
            2,
            true
        ));
        // Terminal Validated NEVER regresses or flips to Rejected
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            false,
            HiveTaskState::Queued,
            9,
            false
        ));
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            false,
            HiveTaskState::Rejected,
            9,
            false
        ));
        // Terminal Validated absorbs promoted: false -> true ONLY on exact matching epoch (`#1526`)
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            false,
            HiveTaskState::Validated,
            1, // stale epoch=1 must NEVER overwrite epoch=2
            true
        ));
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            false,
            HiveTaskState::Validated,
            3, // cross-epoch must NEVER overwrite terminal epoch=2 record
            true
        ));
        assert!(merge_should_absorb_published_dedup(
            true,
            HiveTaskState::Validated,
            false,
            HiveTaskState::Validated,
            true
        ));
        assert!(!merge_should_absorb_published_dedup(
            true,
            HiveTaskState::Validated,
            true,
            HiveTaskState::Validated,
            true
        ));
        assert!(merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            false,
            HiveTaskState::Validated,
            2,
            true
        ));
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Validated,
            2,
            true,
            HiveTaskState::Validated,
            2,
            false
        ));
        // Non-terminal -> terminal accepted if epoch >= local && epoch > 0
        assert!(merge_should_take_incoming(
            true,
            HiveTaskState::Leased,
            1,
            false,
            HiveTaskState::Validated,
            1,
            false
        ));
        assert!(!merge_should_take_incoming(
            true,
            HiveTaskState::Leased,
            2,
            false,
            HiveTaskState::Validated,
            1,
            false
        ));

        // 3. Strict worker / publisher role isolation
        assert!(constant_time_eq(b"secret-token-1498", b"secret-token-1498"));
        assert!(!constant_time_eq(
            b"secret-token-1498",
            b"secret-token-1499"
        ));
        assert!(!authorize_role(
            true,
            HiveCallerRole::Worker,
            HiveCallerRole::Publisher
        ));
        assert!(authorize_role(
            true,
            HiveCallerRole::Publisher,
            HiveCallerRole::Publisher
        ));

        // 4. Isolated opt-in publisher dedup & cap
        assert!(!can_publish_issue(
            false,
            HiveCallerRole::Publisher,
            HiveTaskState::Validated,
            false,
            false,
            true,
            0,
            2
        ));
        assert!(!can_publish_issue(
            true,
            HiveCallerRole::Worker,
            HiveTaskState::Validated,
            false,
            false,
            true,
            0,
            2
        ));
        assert!(!can_publish_issue(
            true,
            HiveCallerRole::Publisher,
            HiveTaskState::Validated,
            false,
            true, // existing issue found
            true,
            0,
            2
        ));
        assert!(!can_publish_issue(
            true,
            HiveCallerRole::Publisher,
            HiveTaskState::Validated,
            false,
            false,
            false, // hygiene failed
            0,
            2
        ));
        assert!(can_publish_issue(
            true,
            HiveCallerRole::Publisher,
            HiveTaskState::Validated,
            false,
            false,
            true,
            1,
            2
        ));
        assert!(!can_publish_issue(
            true,
            HiveCallerRole::Publisher,
            HiveTaskState::Validated,
            false,
            false,
            true,
            2, // cap reached
            2
        ));

        // 5. Watchdog fail-closed admission
        assert!(watchdog_admits_cycle(
            false, false, true, true, 4096, 2048, 120, 600
        ));
        assert!(!watchdog_admits_cycle(
            true, false, true, true, 4096, 2048, 120, 600
        ));
        assert!(!watchdog_admits_cycle(
            false, true, true, true, 4096, 2048, 120, 600
        ));
        assert!(!watchdog_admits_cycle(
            false, false, true, true, 1024, 2048, 120, 600
        ));

        // 6. Phase 2 5-candidate & extended 12-candidate planners pass SM120 cliff pruner on all 4 Blackwell SKUs
        for sku in [
            BlackwellSkuProfile::rtx_pro_5000_300w(),
            BlackwellSkuProfile::rtx_pro_4500_200w(),
            BlackwellSkuProfile::rtx_5070_ti_300w(),
            BlackwellSkuProfile::rtx_5060_ti_180w(),
        ] {
            let p2 = plan_dory2_phase2_candidates(&sku).unwrap();
            assert_eq!(p2.len(), 5);
            assert!(p2.iter().all(|c| c.family.is_eligible()));
            let ext = plan_dory2_phase2_extended_candidates(&sku).unwrap();
            assert_eq!(ext.len(), 12);
            assert!(ext.iter().all(|c| c.family.is_eligible()));
            let w2 = plan_dory2_wave2_candidates(&sku).unwrap();
            assert_eq!(w2.len(), 8);
            assert!(w2.iter().all(|c| c.family.is_eligible()));
        }

        // 7. Phase 3 continuous 15-minute idle-streak state machine invariants (`#1525`)
        // First observation or immediately after reset (`has_prev_idle_sample = false`) ALWAYS credits 0s
        assert_eq!(idle_streak_next(0, 900, 900, false, true, false, false), 0);
        assert_eq!(idle_streak_next(0, 30, 0, true, true, false, false), 0);
        // Bounded strictly by monotonic_elapsed_secs
        assert_eq!(idle_streak_next(0, 900, 30, true, true, false, false), 30);
        assert_eq!(idle_streak_next(0, 30, 30, true, true, false, false), 30);
        assert_eq!(idle_streak_next(870, 30, 30, true, true, false, false), 900);
        assert_eq!(idle_streak_next(870, 30, 30, true, false, false, false), 0);
        assert_eq!(idle_streak_next(870, 30, 30, true, true, true, false), 0);
        assert_eq!(idle_streak_next(870, 30, 30, true, true, false, true), 0);
        assert!(!idle_trigger_ready(899, 900));
        assert!(idle_trigger_ready(900, 900));
        assert!(idle_trigger_ready(930, 900));
        assert!(idle_trigger_ready(0, 0));
    }
}
