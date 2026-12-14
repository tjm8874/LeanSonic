//! Unified VRAM Admission & Dynamic Non-BasinKV Growth Ledger (`VramAdmission.lean`, #464).
//!
//! 1-to-1 Rust realization of the Lean 4 formal proofs in
//! `spec/LeanSonic/Proofs/VramAdmission.lean`:
//! - `solve_vram_plan`: jointly determines resident expert layers `k`, `HostPinned` spill
//!   layers `L - k`, and `unembed_q8` tier (`Vram` vs `HostPinned`) from actual measured
//!   `free_vram_bytes` (already reflecting display/OS reservations), guaranteeing
//!   `total_used_bytes <= free_vram_bytes` (`admitted_plan_never_oom`).
//! - `grow_kv_step` / `grow_kv_trace`: dynamic dense (non-BasinKV) KV growth with elastic
//!   expert demotion (`Vram -> HostPinned`) and deterministic `ContextLimitReached` before
//!   any CUDA OOM (`grow_kv_trace_preserves_budget`).
//! - `VramBudgetLedger`: runtime checked byte ledger preventing silent unbudgeted allocations.

use crate::generated_sku_portability::MemoryTopology;
use crate::generated_spec::{
    audit_vmm_physical_handles_ssot, VmmAuditError, BYTES_PER_MIB,
    VRAM_ADMISSION_DEFAULT_RESERVE_MIB, VRAM_ADMISSION_FLIST_Q38_RESERVE_MIB,
    VRAM_ADMISSION_VMM_GRANULE_BYTES,
};

/// Canonical minimum VRAM reserve in bytes for Qwen3.8 FLIST scratch (`2560 MiB`, Lean-verified).
pub const FLIST_Q38_VRAM_RESERVE_BYTES: usize =
    VRAM_ADMISSION_FLIST_Q38_RESERVE_MIB * BYTES_PER_MIB;

/// Canonical baseline driver/allocator safety reserve in bytes (`512 MiB`, Lean-verified).
pub const DEFAULT_VRAM_RESERVE_BYTES: usize = VRAM_ADMISSION_DEFAULT_RESERVE_MIB * BYTES_PER_MIB;

/// Issue `#707` Track 2.2: Single-pool reserve budget for Unified Memory (`sm_121a` GB10,
/// `CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`) vs separate-pool reserves for discrete GPUs (`sm_120a`).
/// Mirrors `CrossSkuPortability.unifiedSinglePoolReserve` and `effectiveMemoryBudget`:
/// - On `MemoryTopology::UnifiedMemory`, VRAM and Host RAM share one physical pool, so only
///   `max(vram_reserve_bytes, host_ram_reserve_bytes)` is deducted once (never double-deducted).
/// - On `MemoryTopology::DiscreteVram`, each physically separate pool deducts its own reserve.
#[inline]
pub const fn effective_memory_budget(
    free_vram_bytes: usize,
    free_host_ram_bytes: usize,
    vram_reserve_bytes: usize,
    host_ram_reserve_bytes: usize,
    topology: MemoryTopology,
) -> (usize, usize) {
    match topology {
        MemoryTopology::DiscreteVram => (
            free_vram_bytes.saturating_sub(vram_reserve_bytes),
            free_host_ram_bytes.saturating_sub(host_ram_reserve_bytes),
        ),
        MemoryTopology::UnifiedMemory => {
            let shared_pool = if free_vram_bytes <= free_host_ram_bytes {
                free_vram_bytes
            } else {
                free_host_ram_bytes
            };
            let single_reserve = if vram_reserve_bytes >= host_ram_reserve_bytes {
                vram_reserve_bytes
            } else {
                host_ram_reserve_bytes
            };
            let avail = shared_pool.saturating_sub(single_reserve);
            (avail, avail)
        }
    }
}

/// Issue `#707` Track 2.2: Checks whether `(vram_needed, host_needed)` fits without double-deducting
/// `vram_reserve` and `host_reserve` on `sm_121a` (GB10) Unified Memory.
#[inline]
pub const fn memory_plan_fits(
    free_vram_bytes: usize,
    free_host_ram_bytes: usize,
    vram_needed: usize,
    host_needed: usize,
    vram_reserve_bytes: usize,
    host_ram_reserve_bytes: usize,
    topology: MemoryTopology,
) -> bool {
    match topology {
        MemoryTopology::DiscreteVram => {
            free_vram_bytes > vram_needed.saturating_add(vram_reserve_bytes)
                && free_host_ram_bytes > host_needed.saturating_add(host_ram_reserve_bytes)
        }
        MemoryTopology::UnifiedMemory => {
            let shared_pool = if free_vram_bytes <= free_host_ram_bytes {
                free_vram_bytes
            } else {
                free_host_ram_bytes
            };
            let single_reserve = if vram_reserve_bytes >= host_ram_reserve_bytes {
                vram_reserve_bytes
            } else {
                host_ram_reserve_bytes
            };
            shared_pool
                > vram_needed
                    .saturating_add(host_needed)
                    .saturating_add(single_reserve)
        }
    }
}

/// KV cache storage mode for admission budgeting (mirrors `VramAdmission.KvMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    DenseFp16,
    DenseInt8,
    DenseNvfp4,
    BasinKv,
}

/// Placement tier for exact `unembed_q8` LM head (mirrors `VramAdmission.UnembedTier`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnembedTier {
    Vram,
    HostPinned,
}

/// Model & workload VRAM footprint specification in bytes (mirrors `VramAdmission.ModelFootprint`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFootprint {
    pub fixed_weights_bytes: usize,
    pub expert_layers: usize,
    pub bytes_per_expert_layer: usize,
    pub unembed_bytes: usize,
    pub cert_head_proxy_bytes: usize,
    pub kv_bytes_per_token_fp16: usize,
    pub kv_bytes_per_token_int8: usize,
    pub kv_bytes_per_token_nvfp4: usize,
    pub basin_kv_bytes_per_seq: usize,
    pub peak_scratch_bytes: usize,
    pub reserve_bytes: usize,
    pub is_flist: bool,
}

impl ModelFootprint {
    /// Returns `true` iff `mode` is supported by `self` for `(ctx, n_seqs)`
    /// (mirrors `VramAdmission.kvModeSupported`, #539).
    #[inline]
    pub const fn kv_mode_supported(&self, ctx: usize, n_seqs: usize, mode: KvMode) -> bool {
        match mode {
            KvMode::DenseFp16 => ctx == 0 || n_seqs == 0 || self.kv_bytes_per_token_fp16 > 0,
            KvMode::DenseInt8 => ctx == 0 || n_seqs == 0 || self.kv_bytes_per_token_int8 > 0,
            KvMode::DenseNvfp4 => ctx == 0 || n_seqs == 0 || self.kv_bytes_per_token_nvfp4 > 0,
            KvMode::BasinKv => self.basin_kv_bytes_per_seq > 0,
        }
    }

    #[inline]
    pub const fn kv_footprint_bytes(&self, ctx: usize, n_seqs: usize, mode: KvMode) -> usize {
        match mode {
            KvMode::DenseFp16 => ctx
                .saturating_mul(n_seqs)
                .saturating_mul(self.kv_bytes_per_token_fp16),
            KvMode::DenseInt8 => ctx
                .saturating_mul(n_seqs)
                .saturating_mul(self.kv_bytes_per_token_int8),
            KvMode::DenseNvfp4 => ctx
                .saturating_mul(n_seqs)
                .saturating_mul(self.kv_bytes_per_token_nvfp4),
            KvMode::BasinKv => n_seqs.saturating_mul(self.basin_kv_bytes_per_seq),
        }
    }

    #[inline]
    pub const fn unembed_vram_bytes(&self, tier: UnembedTier) -> usize {
        match tier {
            UnembedTier::Vram => self.unembed_bytes,
            UnembedTier::HostPinned => self.cert_head_proxy_bytes,
        }
    }

    #[inline]
    pub const fn plan_bytes(
        &self,
        ctx: usize,
        n_seqs: usize,
        resident_layers: usize,
        tier: UnembedTier,
        kv_mode: KvMode,
    ) -> usize {
        self.fixed_weights_bytes
            .saturating_add(resident_layers.saturating_mul(self.bytes_per_expert_layer))
            .saturating_add(self.unembed_vram_bytes(tier))
            .saturating_add(self.kv_footprint_bytes(ctx, n_seqs, kv_mode))
            .saturating_add(self.peak_scratch_bytes)
            .saturating_add(self.reserve_bytes)
    }
}

/// Admitted static placement plan (mirrors `VramAdmission.VramPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramPlan {
    pub resident_layers: usize,
    pub spilled_layers: usize,
    pub unembed_tier: UnembedTier,
    pub kv_mode: KvMode,
    pub total_used_bytes: usize,
}

/// Outcome of static load-time VRAM admission (mirrors `VramAdmission.AdmissionResult`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionResult {
    Admitted(VramPlan),
    Rejected {
        min_required_bytes: usize,
        free_vram_bytes: usize,
    },
    UnsupportedKvMode(KvMode),
}

#[inline]
const fn max_fit_layers(expert_layers: usize, bytes_per_layer: usize, avail: usize) -> usize {
    match avail.checked_div(bytes_per_layer) {
        Some(fit) if fit < expert_layers => fit,
        _ => expert_layers,
    }
}

/// Unified load-time VRAM admission solver (exact mirror of `VramAdmission.solveVramPlan`).
pub fn solve_vram_plan(
    free_vram_bytes: usize,
    fp: &ModelFootprint,
    ctx: usize,
    n_seqs: usize,
    kv_mode: KvMode,
) -> AdmissionResult {
    if !fp.kv_mode_supported(ctx, n_seqs, kv_mode) {
        return AdmissionResult::UnsupportedKvMode(kv_mode);
    }
    let base_no_unembed = fp
        .fixed_weights_bytes
        .saturating_add(fp.kv_footprint_bytes(ctx, n_seqs, kv_mode))
        .saturating_add(fp.peak_scratch_bytes)
        .saturating_add(fp.reserve_bytes);
    let full_vram_unembed =
        fp.plan_bytes(ctx, n_seqs, fp.expert_layers, UnembedTier::Vram, kv_mode);
    if full_vram_unembed <= free_vram_bytes {
        return AdmissionResult::Admitted(VramPlan {
            resident_layers: fp.expert_layers,
            spilled_layers: 0,
            unembed_tier: UnembedTier::Vram,
            kv_mode,
            total_used_bytes: full_vram_unembed,
        });
    }

    let tier = if !fp.is_flist && fp.cert_head_proxy_bytes < fp.unembed_bytes {
        UnembedTier::HostPinned
    } else {
        UnembedTier::Vram
    };
    let base = base_no_unembed.saturating_add(fp.unembed_vram_bytes(tier));
    if base <= free_vram_bytes {
        let avail = free_vram_bytes - base;
        let k = max_fit_layers(fp.expert_layers, fp.bytes_per_expert_layer, avail);
        let total_used_bytes = fp.plan_bytes(ctx, n_seqs, k, tier, kv_mode);
        debug_assert!(total_used_bytes <= free_vram_bytes);
        AdmissionResult::Admitted(VramPlan {
            resident_layers: k,
            spilled_layers: fp.expert_layers - k,
            unembed_tier: tier,
            kv_mode,
            total_used_bytes,
        })
    } else {
        AdmissionResult::Rejected {
            min_required_bytes: base,
            free_vram_bytes,
        }
    }
}

/// Runtime VRAM ledger state for dynamic dense (non-BasinKV) KV growth (mirrors `VramAdmission.VramState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramState {
    pub resident_layers: usize,
    pub kv_cap_tokens: usize,
    pub base_used_bytes: usize,
    pub bytes_per_expert_layer: usize,
    pub kv_bytes_per_token: usize,
    pub budget_bytes: usize,
}

impl VramState {
    #[inline]
    pub const fn used_bytes(&self) -> usize {
        self.base_used_bytes
            .saturating_add(
                self.resident_layers
                    .saturating_mul(self.bytes_per_expert_layer),
            )
            .saturating_add(self.kv_cap_tokens.saturating_mul(self.kv_bytes_per_token))
    }

    #[inline]
    pub const fn within_budget(&self) -> bool {
        self.used_bytes() <= self.budget_bytes
    }
}

/// Result of one dynamic dense KV cache growth step (mirrors `VramAdmission.GrowResult`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrowResult {
    Ok {
        next: VramState,
        demoted_layers: usize,
    },
    ContextLimitReached {
        max_safe_ctx: usize,
    },
}

#[inline]
const fn ceil_div(a: usize, b: usize) -> usize {
    match a.checked_add(b.saturating_sub(1)) {
        Some(num) => match num.checked_div(b) {
            Some(q) => q,
            None => 0,
        },
        None => a.div_ceil(b),
    }
}

/// Deterministic dynamic KV growth transition with elastic expert demotion (`Vram -> HostPinned`).
/// Exact mirror of `VramAdmission.growKvStep`.
pub fn grow_kv_step(s: VramState, delta_tokens: usize) -> GrowResult {
    let delta_bytes = delta_tokens.saturating_mul(s.kv_bytes_per_token);
    if s.used_bytes().saturating_add(delta_bytes) <= s.budget_bytes {
        let next = VramState {
            kv_cap_tokens: s.kv_cap_tokens.saturating_add(delta_tokens),
            ..s
        };
        return GrowResult::Ok {
            next,
            demoted_layers: 0,
        };
    }

    let deficit = s
        .used_bytes()
        .saturating_add(delta_bytes)
        .saturating_sub(s.budget_bytes);
    let need_demote = ceil_div(deficit, s.bytes_per_expert_layer);
    if s.bytes_per_expert_layer > 0 && need_demote <= s.resident_layers {
        let next = VramState {
            resident_layers: s.resident_layers - need_demote,
            kv_cap_tokens: s.kv_cap_tokens.saturating_add(delta_tokens),
            ..s
        };
        if next.used_bytes() <= s.budget_bytes {
            return GrowResult::Ok {
                next,
                demoted_layers: need_demote,
            };
        }
    }
    GrowResult::ContextLimitReached {
        max_safe_ctx: s.kv_cap_tokens,
    }
}

/// Runtime checked VRAM byte ledger preventing unbudgeted allocations across subsystems.
#[derive(Debug, Clone)]
pub struct VramBudgetLedger {
    budget_bytes: usize,
    committed_bytes: usize,
}

impl VramBudgetLedger {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            committed_bytes: 0,
        }
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn committed_bytes(&self) -> usize {
        self.committed_bytes
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.budget_bytes.saturating_sub(self.committed_bytes)
    }

    /// Reserve `bytes` for `tag`; fails closed with a deterministic error before any CUDA OOM.
    /// Uses `checked_add` so `committed + bytes > usize::MAX` is rejected even when
    /// `budget_bytes == usize::MAX` (proved exact by `rust_ledger_try_reserve_exact_refines_nat`, #761).
    pub fn try_reserve(&mut self, tag: &str, bytes: usize) -> Result<(), String> {
        let Some(next) = self.committed_bytes.checked_add(bytes) else {
            return Err(format!(
                "VramBudgetLedger rejected '{tag}' ({bytes} B): committed {} + {bytes} overflows usize::MAX (budget {} B)",
                self.committed_bytes, self.budget_bytes
            ));
        };
        if next > self.budget_bytes {
            return Err(format!(
                "VramBudgetLedger rejected '{tag}' ({bytes} B): committed {} + {bytes} > budget {} B",
                self.committed_bytes, self.budget_bytes
            ));
        }
        self.committed_bytes = next;
        Ok(())
    }

    /// Release `bytes` back to the ledger (e.g., after elastic `Vram -> HostPinned` demotion).
    /// Clamps at `0` on over-release (proved by `rust_ledger_release_exact_and_preserves_budget`, #761).
    pub fn release(&mut self, bytes: usize) {
        self.committed_bytes = self.committed_bytes.saturating_sub(bytes);
    }

    /// Reconcile a set of VMM physical granule `(handle, size_bytes)` mappings across slots
    /// (`#808`, `#877`), delegating to Lean-generated `audit_vmm_physical_handles_ssot` so each
    /// physical granule is counted ONCE, conflicting sizes for the same handle are rejected
    /// fail-closed regardless of input order, and `committed + unique <= budget_bytes` holds.
    pub fn audit_vmm_physical_handles(
        &self,
        handles_and_sizes: &[(u64, usize)],
    ) -> Result<(usize, usize), String> {
        audit_vmm_physical_handles_ssot(self.committed_bytes, self.budget_bytes, handles_and_sizes)
            .map_err(|err| match err {
                VmmAuditError::UnalignedGranule { handle, size_bytes } => format!(
                    "VramBudgetLedger VMM handle {handle:#x} has unaligned granule size {size_bytes} (expected multiple of {VRAM_ADMISSION_VMM_GRANULE_BYTES} B)"
                ),
                VmmAuditError::ConflictingHandleSize {
                    handle,
                    prev_size,
                    new_size,
                } => format!(
                    "VramBudgetLedger VMM handle {handle:#x} has conflicting granule sizes: {prev_size} B vs {new_size} B"
                ),
                VmmAuditError::UniqueSumOverflow => format!(
                    "VramBudgetLedger VMM audit unique granule sum overflowed usize::MAX (budget {})",
                    self.budget_bytes
                ),
                VmmAuditError::TotalOverflow {
                    committed_bytes,
                    unique_bytes,
                } => format!(
                    "VramBudgetLedger VMM audit overflowed usize::MAX: committed {committed_bytes} + unique_vmm {unique_bytes} (budget {})",
                    self.budget_bytes
                ),
                VmmAuditError::BudgetExceeded {
                    total_bytes,
                    budget_bytes,
                } => format!(
                    "VramBudgetLedger VMM audit exceeded budget: committed {} + unique_vmm {} ({total_bytes}) > budget {budget_bytes}",
                    self.committed_bytes,
                    total_bytes.saturating_sub(self.committed_bytes)
                ),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = BYTES_PER_MIB;
    const GIB: usize = 1024 * MIB;

    fn ink2_flist16_footprint() -> ModelFootprint {
        ModelFootprint {
            fixed_weights_bytes: 2_600 * MIB,
            expert_layers: 24,
            bytes_per_expert_layer: 380 * MIB,
            unembed_bytes: 467 * MIB,
            cert_head_proxy_bytes: 257 * MIB,
            kv_bytes_per_token_fp16: 32_768,
            kv_bytes_per_token_int8: 16_384,
            kv_bytes_per_token_nvfp4: 0,
            basin_kv_bytes_per_seq: 128 * MIB,
            peak_scratch_bytes: 1_100 * MIB,
            reserve_bytes: DEFAULT_VRAM_RESERVE_BYTES,
            is_flist: true,
        }
    }

    fn ink2_official_nvfp4_footprint() -> ModelFootprint {
        ModelFootprint {
            fixed_weights_bytes: 2_600 * MIB,
            expert_layers: 24,
            bytes_per_expert_layer: 560 * MIB,
            unembed_bytes: 467 * MIB,
            cert_head_proxy_bytes: 257 * MIB,
            kv_bytes_per_token_fp16: 32_768,
            kv_bytes_per_token_int8: 16_384,
            kv_bytes_per_token_nvfp4: 0,
            basin_kv_bytes_per_seq: 128 * MIB,
            peak_scratch_bytes: 1_100 * MIB,
            reserve_bytes: DEFAULT_VRAM_RESERVE_BYTES,
            is_flist: false,
        }
    }

    fn qwen38_flist35_footprint() -> ModelFootprint {
        ModelFootprint {
            fixed_weights_bytes: 5_200 * MIB,
            expert_layers: 48,
            bytes_per_expert_layer: 920 * MIB,
            unembed_bytes: 512 * MIB,
            cert_head_proxy_bytes: 512 * MIB,
            kv_bytes_per_token_fp16: 65_536,
            kv_bytes_per_token_int8: 32_768,
            kv_bytes_per_token_nvfp4: 0,
            basin_kv_bytes_per_seq: 256 * MIB,
            peak_scratch_bytes: 1_800 * MIB,
            reserve_bytes: FLIST_Q38_VRAM_RESERVE_BYTES,
            is_flist: true,
        }
    }

    #[test]
    fn flist16_on_16gb_preserves_full_residency_and_vram_unembed() {
        let free_5070ti = 15_470 * MIB - 459 * MIB; // Display overhead included
        let fp = ink2_flist16_footprint();
        match solve_vram_plan(free_5070ti, &fp, 131_072, 1, KvMode::BasinKv) {
            AdmissionResult::Admitted(plan) => {
                assert_eq!(plan.resident_layers, 24);
                assert_eq!(plan.spilled_layers, 0);
                assert_eq!(plan.unembed_tier, UnembedTier::Vram);
                assert!(plan.total_used_bytes <= free_5070ti);
            }
            AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => {
                panic!("FLIST 16GB must fit on 5070 Ti")
            }
        }
    }

    #[test]
    fn official_nvfp4_on_16gb_demotes_unembed_and_spills_without_oom() {
        let free_5070ti = 15_470 * MIB - 459 * MIB;
        let fp = ink2_official_nvfp4_footprint();
        match solve_vram_plan(free_5070ti, &fp, 131_072, 1, KvMode::BasinKv) {
            AdmissionResult::Admitted(plan) => {
                assert_eq!(plan.unembed_tier, UnembedTier::HostPinned);
                assert_eq!(plan.resident_layers + plan.spilled_layers, 24);
                assert!(plan.spilled_layers > 0);
                assert!(plan.total_used_bytes <= free_5070ti);
            }
            AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => {
                panic!("Official NVFP4 must admit with spill")
            }
        }
    }

    #[test]
    fn qwen38_flist_on_pro4500_32gb_auto_spills_never_ooms() {
        let free_pro4500 = 32_620 * MIB;
        let fp = qwen38_flist35_footprint();
        match solve_vram_plan(free_pro4500, &fp, 16_384, 1, KvMode::DenseFp16) {
            AdmissionResult::Admitted(plan) => {
                assert_eq!(plan.resident_layers + plan.spilled_layers, 48);
                assert!(plan.resident_layers >= 20);
                assert!(plan.spilled_layers > 0);
                assert!(plan.total_used_bytes <= free_pro4500);
            }
            AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => {
                panic!("Qwen3.8 FLIST must auto-spill on 32GB")
            }
        }
    }

    #[test]
    fn unsupported_zero_byte_basinkv_is_explicitly_rejected() {
        let qwen4_tier_fp = ModelFootprint {
            fixed_weights_bytes: 2050 * MIB,
            expert_layers: 40,
            bytes_per_expert_layer: 297 * MIB,
            unembed_bytes: 492 * MIB,
            cert_head_proxy_bytes: 0,
            kv_bytes_per_token_fp16: 20_480,
            kv_bytes_per_token_int8: 10_320,
            kv_bytes_per_token_nvfp4: 5_760,
            basin_kv_bytes_per_seq: 0,
            peak_scratch_bytes: 128 * MIB,
            reserve_bytes: 256 * MIB,
            is_flist: true,
        };
        assert_eq!(
            solve_vram_plan(16 * GIB, &qwen4_tier_fp, 1_048_576, 32, KvMode::BasinKv),
            AdmissionResult::UnsupportedKvMode(KvMode::BasinKv)
        );
        // Issue #543: 1M ctx NVFP4 QSA KV = 1_048_576 * 5_760 = 5.625 GiB, fitting on 32 GiB GPU
        // with full 40/40 VRAM expert residency (`total_used <= 32 GiB`).
        let q4_1m_kv = qwen4_tier_fp.kv_footprint_bytes(1_048_576, 1, KvMode::DenseNvfp4);
        assert_eq!(q4_1m_kv, 1_048_576 * 5_760);
        match solve_vram_plan(32 * GIB, &qwen4_tier_fp, 1_048_576, 1, KvMode::DenseNvfp4) {
            AdmissionResult::Admitted(plan) => {
                assert_eq!(plan.resident_layers, 40);
                assert_eq!(plan.spilled_layers, 0);
                assert!(plan.total_used_bytes <= 32 * GIB);
            }
            other => panic!("Qwen4 1M ctx NVFP4 must fit 40/40 on 32 GiB, got {other:?}"),
        }
    }

    #[test]
    fn dynamic_dense_kv_growth_demotes_experts_and_never_exceeds_budget() {
        let mut st = VramState {
            resident_layers: 24,
            kv_cap_tokens: 2048,
            base_used_bytes: 5 * GIB,
            bytes_per_expert_layer: 400 * MIB,
            kv_bytes_per_token: 65_536, // 64 KiB/tok dense KV
            budget_bytes: 15 * GIB,
        };
        assert!(st.within_budget());

        let mut total_demoted = 0usize;
        for _ in 0..32 {
            match grow_kv_step(st, 8192) {
                GrowResult::Ok {
                    next,
                    demoted_layers,
                } => {
                    assert!(next.within_budget(), "dynamic KV growth violated budget!");
                    assert_eq!(next.resident_layers + demoted_layers, st.resident_layers);
                    total_demoted += demoted_layers;
                    st = next;
                }
                GrowResult::ContextLimitReached { max_safe_ctx } => {
                    assert_eq!(max_safe_ctx, st.kv_cap_tokens);
                    assert!(st.within_budget());
                    break;
                }
            }
        }
        assert!(
            total_demoted > 0,
            "expected elastic demotion under dense KV growth"
        );
        assert!(st.within_budget());
    }

    #[test]
    fn vram_budget_ledger_fails_closed_before_oom() {
        let mut ledger = VramBudgetLedger::new(16 * GIB);
        ledger.try_reserve("fixed_weights", 12 * GIB).unwrap();
        assert_eq!(ledger.remaining_bytes(), 4 * GIB);
        assert!(ledger.try_reserve("oversized_kv", 5 * GIB).is_err());
        assert_eq!(ledger.committed_bytes(), 12 * GIB);
        ledger.release(2 * GIB);
        ledger.try_reserve("dense_kv_chunk", 5 * GIB).unwrap();
        assert_eq!(ledger.remaining_bytes(), GIB);
    }

    #[test]
    fn vram_budget_ledger_deduplicates_shared_vmm_handles_808() {
        let mut ledger = VramBudgetLedger::new(400 * MIB);
        ledger.try_reserve("weights", 200 * MIB).unwrap();
        let mut handles = Vec::new();
        for slot in 0u64..4 {
            for g in 0u64..80 {
                handles.push((1000 + g, 2 * MIB));
            }
            handles.push((5000 + slot, 2 * MIB));
        }
        let (unique, logical) = ledger.audit_vmm_physical_handles(&handles).unwrap();
        assert_eq!(unique, 168 * MIB);
        assert_eq!(logical, 648 * MIB);
    }

    #[test]
    fn vram_budget_ledger_vmm_ssot_order_invariance_and_conflict_rejection_877() {
        let g = VRAM_ADMISSION_VMM_GRANULE_BYTES; // 2 MiB
        assert_eq!(g, 2 * MIB);
        let ledger_2m = VramBudgetLedger::new(g);

        // 1. Exact `#877` table + ALL permutations: conflicting duplicate handle MUST reject in EVERY order!
        let conflict_cases: &[&[(u64, usize)]] = &[
            &[(1, g), (1, 2 * g)],
            &[(1, 2 * g), (1, g)],
            &[(1, g), (2, g), (1, 2 * g)],
            &[(1, 2 * g), (2, g), (1, g)],
            &[(2, g), (1, g), (1, 2 * g)],
            &[(2, g), (1, 2 * g), (1, g)],
        ];
        for &entries in conflict_cases {
            let ssot = audit_vmm_physical_handles_ssot(0, g, entries);
            assert!(
                matches!(
                    ssot,
                    Err(VmmAuditError::ConflictingHandleSize { handle: 1, .. })
                ),
                "expected ConflictingHandleSize for {entries:?}, got {ssot:?}"
            );
            assert!(ledger_2m.audit_vmm_physical_handles(entries).is_err());
        }

        // 2. Consistent duplicate handles admit identically across permutations: (1, 2M), (1, 2M) -> Ok((2M, 4M)).
        assert_eq!(
            audit_vmm_physical_handles_ssot(0, g, &[(1, g), (1, g)]),
            Ok((g, 2 * g))
        );
        assert_eq!(
            ledger_2m
                .audit_vmm_physical_handles(&[(1, g), (1, g)])
                .unwrap(),
            (g, 2 * g)
        );
        // 3-element permutation invariance with distinct handles + duplicates
        let ledger_6m = VramBudgetLedger::new(3 * g);
        let perms_ok: &[&[(u64, usize)]] = &[
            &[(1, g), (2, 2 * g), (1, g)],
            &[(1, g), (1, g), (2, 2 * g)],
            &[(2, 2 * g), (1, g), (1, g)],
        ];
        for &entries in perms_ok {
            assert_eq!(
                audit_vmm_physical_handles_ssot(0, 3 * g, entries),
                Ok((3 * g, 4 * g))
            );
            assert_eq!(
                ledger_6m.audit_vmm_physical_handles(entries).unwrap(),
                (3 * g, 4 * g)
            );
        }

        // 3. Zero and unaligned sizes rejected fail-closed.
        for &bad_sz in &[0usize, 1, g - 1, g + 1, 2 * g - 1] {
            assert_eq!(
                audit_vmm_physical_handles_ssot(0, 10 * g, &[(7, bad_sz)]),
                Err(VmmAuditError::UnalignedGranule {
                    handle: 7,
                    size_bytes: bad_sz
                })
            );
            assert!(ledger_6m
                .audit_vmm_physical_handles(&[(7, bad_sz)])
                .is_err());
        }

        // 4. Exact budget fit vs budget exceeded.
        let mut ledger_exact = VramBudgetLedger::new(3 * g);
        ledger_exact.try_reserve("base", g).unwrap();
        assert_eq!(
            ledger_exact
                .audit_vmm_physical_handles(&[(1, 2 * g)])
                .unwrap(),
            (2 * g, 2 * g)
        );
        assert_eq!(
            audit_vmm_physical_handles_ssot(g, 3 * g, &[(1, 2 * g), (2, g)]),
            Err(VmmAuditError::BudgetExceeded {
                total_bytes: 4 * g,
                budget_bytes: 3 * g
            })
        );
        assert!(ledger_exact
            .audit_vmm_physical_handles(&[(1, 2 * g), (2, g)])
            .is_err());

        // 5. Unique sum overflow & committed + unique total overflow.
        let max_aligned = (usize::MAX / g) * g;
        assert_eq!(
            audit_vmm_physical_handles_ssot(0, usize::MAX, &[(1, max_aligned), (2, g)]),
            Err(VmmAuditError::UniqueSumOverflow)
        );
        assert_eq!(
            audit_vmm_physical_handles_ssot(max_aligned, usize::MAX, &[(1, g)]),
            Err(VmmAuditError::TotalOverflow {
                committed_bytes: max_aligned,
                unique_bytes: g
            })
        );

        // 6. Logical sum saturation (`saturating_add` caps at `usize::MAX` while unique fits budget).
        assert_eq!(
            audit_vmm_physical_handles_ssot(0, max_aligned, &[(1, max_aligned), (1, max_aligned)]),
            Ok((max_aligned, usize::MAX))
        );

        // 7. Gate 3 planted-fault mutation check: old `or_insert` (first-size-wins) mutant diverges
        //    from Lean SSOT on `[(1, 2M), (1, 4M)]` and MUST be detected!
        fn first_seen_or_insert_mutant(
            budget: usize,
            entries: &[(u64, usize)],
        ) -> Result<(usize, usize), ()> {
            let mut seen = std::collections::HashMap::<u64, usize>::new();
            let mut logical = 0usize;
            for &(h, sz) in entries {
                if sz == 0 || !sz.is_multiple_of(VRAM_ADMISSION_VMM_GRANULE_BYTES) {
                    return Err(());
                }
                logical = logical.saturating_add(sz);
                seen.entry(h).or_insert(sz);
            }
            let unique: usize = seen.values().copied().sum();
            if unique > budget {
                return Err(());
            }
            Ok((unique, logical))
        }
        let witness = [(1u64, g), (1u64, 2 * g)];
        let mutant_res = first_seen_or_insert_mutant(g, &witness);
        let ssot_res = audit_vmm_physical_handles_ssot(0, g, &witness);
        assert_eq!(mutant_res, Ok((g, 3 * g)));
        assert!(
            ssot_res.is_err(),
            "SSOT must kill the first-seen or_insert mutant on conflicting handle sizes"
        );
    }

    #[test]
    fn sm121a_unified_memory_does_not_double_deduct_vram_and_ram_reserves_707() {
        let pool_128g = 120 * GIB;
        let vram_res = 4 * GIB;
        let ram_res = 16 * GIB;
        // On Unified Memory (`sm_121a` GB10), deducting both `4 GiB` and `16 GiB` separately
        // would falsely shrink the pool to `100 GiB`; single-pool reserve deducts only `max(4,16)=16 GiB` (`104 GiB`).
        let (u_vram, u_ram) = effective_memory_budget(
            pool_128g,
            pool_128g,
            vram_res,
            ram_res,
            MemoryTopology::UnifiedMemory,
        );
        assert_eq!(u_vram, 104 * GIB);
        assert_eq!(u_ram, 104 * GIB);
        assert!(memory_plan_fits(
            pool_128g,
            pool_128g,
            70 * GIB,
            32 * GIB,
            vram_res,
            ram_res,
            MemoryTopology::UnifiedMemory,
        ));
        assert!(!memory_plan_fits(
            pool_128g,
            pool_128g,
            70 * GIB,
            35 * GIB,
            vram_res,
            ram_res,
            MemoryTopology::UnifiedMemory,
        ));
        // Discrete GPU (`sm_120a`) keeps independent pool reserves.
        let (d_vram, d_ram) = effective_memory_budget(
            72 * GIB,
            128 * GIB,
            vram_res,
            ram_res,
            MemoryTopology::DiscreteVram,
        );
        assert_eq!(d_vram, 68 * GIB);
        assert_eq!(d_ram, 112 * GIB);
    }

    #[test]
    fn ledger_try_reserve_rejects_usize_max_overflow_and_preserves_boundaries_761() {
        // Exact Astra_Help counterexample (#761): budget == usize::MAX, committed == 1,
        // requesting usize::MAX MUST fail closed (whereas saturating_add erroneously admitted).
        let mut max_ledger = VramBudgetLedger::new(usize::MAX);
        assert!(max_ledger.try_reserve("seed_1b", 1).is_ok());
        assert_eq!(max_ledger.committed_bytes(), 1);
        assert!(
            max_ledger.try_reserve("overflow_max", usize::MAX).is_err(),
            "committed=1 + bytes=usize::MAX must fail closed even when budget=usize::MAX"
        );
        // Failure MUST leave ledger state completely unchanged.
        assert_eq!(max_ledger.committed_bytes(), 1);
        assert_eq!(max_ledger.remaining_bytes(), usize::MAX - 1);

        // Exact boundary: budget - 1, exact budget, budget + 1
        let budget = 1024usize;
        let mut ledger = VramBudgetLedger::new(budget);
        assert!(ledger.try_reserve("b_minus_1", budget - 1).is_ok());
        assert_eq!(ledger.committed_bytes(), budget - 1);
        assert!(ledger.try_reserve("plus_2_exceeds", 2).is_err());
        assert_eq!(ledger.committed_bytes(), budget - 1);
        assert!(ledger.try_reserve("exact_fit_1", 1).is_ok());
        assert_eq!(ledger.committed_bytes(), budget);
        assert_eq!(ledger.remaining_bytes(), 0);
        assert!(ledger.try_reserve("b_plus_1", 1).is_err());
        assert_eq!(ledger.committed_bytes(), budget);

        // Over-release clamps cleanly to 0 and preserves budget.
        ledger.release(usize::MAX);
        assert_eq!(ledger.committed_bytes(), 0);
        assert_eq!(ledger.remaining_bytes(), budget);
        assert!(ledger.try_reserve("exact_budget", budget).is_ok());
        assert_eq!(ledger.committed_bytes(), budget);
    }

    #[test]
    fn topology_memory_plan_fits_strict_gt_and_u64_saturation_parity_761() {
        // Strict `>` boundary (`free == needed + reserve` MUST be false, `needed + reserve + 1` true)
        assert!(!memory_plan_fits(
            100,
            200,
            80,
            100,
            20,
            100,
            MemoryTopology::DiscreteVram
        ));
        assert!(memory_plan_fits(
            101,
            201,
            80,
            100,
            20,
            100,
            MemoryTopology::DiscreteVram
        ));
        // Isolated single-axis boundary checks (#875): VRAM strictly fits while host hits exact
        // equality (and vice versa), ensuring neither comparison can silently relax to `>=`.
        assert!(!memory_plan_fits(
            200,
            200,
            80,
            100,
            20,
            100,
            MemoryTopology::DiscreteVram
        ));
        assert!(!memory_plan_fits(
            2,
            1,
            1,
            1,
            0,
            0,
            MemoryTopology::DiscreteVram
        ));
        assert!(memory_plan_fits(
            200,
            201,
            80,
            100,
            20,
            100,
            MemoryTopology::DiscreteVram
        ));
        assert!(!memory_plan_fits(
            100,
            300,
            80,
            100,
            20,
            100,
            MemoryTopology::DiscreteVram
        ));
        assert!(!memory_plan_fits(
            1,
            2,
            1,
            1,
            0,
            0,
            MemoryTopology::DiscreteVram
        ));
        assert!(memory_plan_fits(
            101,
            300,
            80,
            100,
            20,
            100,
            MemoryTopology::DiscreteVram
        ));

        // Unified single-pool: `min(free_vram, free_ram)` vs `vram + host + max(res_v, res_r)`
        assert_eq!(
            effective_memory_budget(100, 80, 30, 10, MemoryTopology::UnifiedMemory),
            (50, 50)
        );
        assert_eq!(
            effective_memory_budget(20, 80, 30, 10, MemoryTopology::UnifiedMemory),
            (0, 0)
        );
        assert!(!memory_plan_fits(
            100,
            80,
            30,
            20,
            30,
            10,
            MemoryTopology::UnifiedMemory
        )); // 30 + 20 + 30 == 80 (strict > fails)
        assert!(memory_plan_fits(
            100,
            81,
            30,
            20,
            30,
            10,
            MemoryTopology::UnifiedMemory
        )); // 30 + 20 + 30 < 81 (strict > passes)

        // Saturation at usize::MAX must NEVER falsely admit (strict `>` matches u128 Nat spec).
        for &(fv, fr, vn, hn, vr, hr) in &[
            (usize::MAX, usize::MAX, usize::MAX, 0, 0, 0),
            (usize::MAX, usize::MAX, usize::MAX, 0, 1, 0),
            (usize::MAX, usize::MAX, usize::MAX - 1, 0, 0, 0),
            (usize::MAX, usize::MAX, usize::MAX - 1, 1, 0, 0),
            (
                usize::MAX,
                usize::MAX,
                usize::MAX / 2,
                usize::MAX / 2,
                10,
                5,
            ),
        ] {
            for topo in [MemoryTopology::DiscreteVram, MemoryTopology::UnifiedMemory] {
                let rust_ans = memory_plan_fits(fv, fr, vn, hn, vr, hr, topo);
                let nat_ans = match topo {
                    MemoryTopology::DiscreteVram => {
                        (vn as u128) + (vr as u128) < (fv as u128)
                            && (hn as u128) + (hr as u128) < (fr as u128)
                    }
                    MemoryTopology::UnifiedMemory => {
                        (vn as u128) + (hn as u128) + (vr.max(hr) as u128) < (fv.min(fr) as u128)
                    }
                };
                assert_eq!(
                    rust_ans, nat_ans,
                    "memory_plan_fits diverged from u128 Nat spec on ({fv},{fr},{vn},{hn},{vr},{hr},{topo:?})"
                );
            }
        }
    }

    #[test]
    fn grow_kv_step_all_branches_and_ceil_div_overflow_parity_761() {
        // 1. `ceil_div` exact parity near `usize::MAX` (including `checked_add` overflow fallback)
        for &(a, b) in &[
            (0usize, 0usize),
            (10, 0),
            (0, 7),
            (7, 7),
            (8, 7),
            (usize::MAX, 1),
            (usize::MAX, 2),
            (usize::MAX, usize::MAX),
            (usize::MAX - 1, usize::MAX),
            (usize::MAX, 3),
        ] {
            let rust_q = ceil_div(a, b);
            let nat_q: u128 = if b == 0 {
                0
            } else {
                (a as u128).div_ceil(b as u128)
            };
            assert_eq!(rust_q as u128, nat_q, "ceil_div({a}, {b}) diverged");
        }

        // 2. Zero-demote branch (`<=` exact boundary)
        let s0 = VramState {
            resident_layers: 1,
            kv_cap_tokens: 10,
            base_used_bytes: 100,
            bytes_per_expert_layer: 50,
            kv_bytes_per_token: 10,
            budget_bytes: 300, // used = 100 + 50 + 100 = 250, headroom = 50
        };
        assert_eq!(s0.used_bytes(), 250);
        assert!(s0.within_budget());
        match grow_kv_step(s0, 5) {
            GrowResult::Ok {
                next,
                demoted_layers,
            } => {
                assert_eq!(demoted_layers, 0);
                assert_eq!(next.used_bytes(), 300);
                assert!(next.within_budget());
            }
            other => panic!("expected 0-demote exact budget fit, got {other:?}"),
        }

        // 3. Last-1-layer demotion branch (resident_layers: 1 -> 0)
        match grow_kv_step(s0, 10) {
            GrowResult::Ok {
                next,
                demoted_layers,
            } => {
                assert_eq!(demoted_layers, 1);
                assert_eq!(next.resident_layers, 0);
                assert_eq!(next.kv_cap_tokens, 20);
                assert_eq!(next.used_bytes(), 300);
                assert!(next.within_budget());
            }
            other => panic!("expected last-1-layer demotion, got {other:?}"),
        }

        // 4. Cannot-demote branch (exceeds even demoting all resident layers)
        assert_eq!(
            grow_kv_step(s0, 11),
            GrowResult::ContextLimitReached { max_safe_ctx: 10 }
        );

        // 5. Multiplication saturation (`delta * kv_bytes_per_token >= 2^64`) fails closed!
        assert_eq!(
            grow_kv_step(s0, usize::MAX),
            GrowResult::ContextLimitReached { max_safe_ctx: 10 }
        );
        assert_eq!(BYTES_PER_MIB, 1_048_576);
    }
}
