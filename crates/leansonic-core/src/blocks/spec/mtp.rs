//! Verified `blocks/spec/mtp` — Native Multi-Token Prediction (`MTP`) / Loop-Draft Block
//! (`#1529` Milestone B).

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, QuantFormat};
use crate::cuda_ffi::CUdeviceptr;
use crate::generated_low_ir::{
    blueprint_rollback_pos_1529_ir, spec_runner_accept_prefix_valid_1554_ir,
    spec_runner_draft_width_1554_ir,
};
use crate::spec_sampling::{
    counter_uniform_f64, leviathan_verify_step_bounded_unique_1560, proposal_only_max_prob,
    sample_from_sparse, truncated_distribution_with_mode, SamplingConfig, TruncatedDistSortMode,
};

/// Target-owned group-32 weight planes shared across MTP/DMTP drafters (`#1554` Wave 2A).
/// For affine Q4, `bi` points to BF16 biases and `w` packs eight nibbles per word.
/// Symmetric Q8 sets `bi == 0` and stores one signed code per byte.
#[derive(Clone, Copy, Debug)]
pub struct Group32Ref {
    pub w: CUdeviceptr,
    pub sc: CUdeviceptr,
    pub bi: CUdeviceptr,
    pub rows: i32,
    pub cols: i32,
}

/// Source-compatible alias for [`Group32Ref`].
pub type Q4Ref = Group32Ref;

/// Unified speculative decoding telemetry shared across MTP / DMTP / DFlash-2 runners (`#1554`).
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub rollbacks: usize,
    /// `accept_hist[a]`: cycles that accepted exactly `a` drafts.
    pub accept_hist: Vec<usize>,
    /// Wall time of the prompt phase (s).
    pub prompt_s: f64,
    /// `--spec auto`: cycles that verified a suffix draft instead of MTP drafts.
    pub suffix_cycles: usize,
    /// `--spec auto`: suffix drafts proposed / accepted.
    pub suffix_drafted: usize,
    pub suffix_accepted: usize,
    /// `verify_by_width[b - 1]`: `(cycles, total ms)` of `forward_verify_tokens` with `b` rows.
    pub verify_by_width: [(usize, f64); 8],
    /// Drafter time inside cycles (chained MTP steps), and draft-extend time after verify (ms).
    pub draft_ms: f64,
    pub extend_ms: f64,
}

impl SpecStats {
    #[inline]
    pub fn record_verify(&mut self, b: usize, ms: f64) {
        let e = &mut self.verify_by_width
            [crate::generated_low_ir::q38_mtp_verify_bucket_idx_1117_ir(b as u64) as usize];
        e.0 += 1;
        e.1 += ms;
    }

    /// `B:cycles@mean_ms` for every verify width used, e.g. `2:120@7.8 4:30@12.4`.
    pub fn verify_summary(&self) -> String {
        self.verify_by_width
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                crate::generated_low_ir::q38_mtp_verify_bucket_active_1117_ir(e.0 as u64)
            })
            .map(|(i, e)| format!("{}:{}@{:.1}", i + 1, e.0, e.1 / e.0 as f64))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Target model contract for [`SpecVerifyRunner`] (`#1554` Wave 2A).
pub trait SpecTargetModel {
    fn vocab_size(&self) -> usize;
    fn max_verify_batch(&self) -> usize;
    fn forward_verify_tokens(&mut self, seq: &[u32]) -> Result<Vec<u32>, String>;
    fn copy_verify_logits_row(&self, row: usize, out: &mut [f32]) -> Result<(), String>;
    fn commit_or_rollback_verify_row(&mut self, commit_row: usize) -> Result<(), String>;
}

/// Unified Lean 4–verified speculative verification runner (`#1554` Wave 2A).
///
/// Enforces:
/// 1. Proposal-only draft width selection (`spec_runner_draft_width_1554_ir` +
///    `proposal_only_max_prob`, preventing `#1546`-class draft-token-dependent bias).
/// 2. Unbiased `0-ULP` Leviathan rejection sampling with `#1560` `O(V + |p| + |q|)` indexed
///    residual lookup via a single reusable `scratch_q` buffer (`0 B` GPU VRAM).
/// 3. Greedy `0-ULP` prefix matching (`spec_runner_accept_prefix_valid_1554_ir`).
pub struct SpecVerifyRunner {
    scratch_q: Vec<f64>,
    sort_mode: TruncatedDistSortMode,
}

impl Default for SpecVerifyRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecVerifyRunner {
    #[inline]
    pub fn new() -> Self {
        Self {
            scratch_q: Vec::new(),
            sort_mode: TruncatedDistSortMode::Auto,
        }
    }

    /// Selects verify draft width purely from pre-draw `(cap, remaining, policy_allowed)`
    /// metadata — never inspecting realized draft token IDs (`Wave2AServingAndSpec1554.lean`).
    #[inline]
    pub fn select_draft_width(cap: usize, remaining: usize, policy_allowed: bool) -> usize {
        spec_runner_draft_width_1554_ir(cap as u64, remaining as u64, policy_allowed) as usize
    }

    /// Computes proposal-only confidence summary BEFORE drawing a draft token (`#1546`).
    #[inline]
    pub fn proposal_confidence(q_dist: &[(u32, f64)]) -> f32 {
        proposal_only_max_prob(q_dist)
    }

    /// Exact greedy speculative prefix verification (`0-ULP` matching against target predictions).
    /// Returns `(accepted_count, next_token)` satisfying `accepted_count <= drafted.len()`.
    pub fn verify_greedy_prefix(drafted: &[u32], target_preds: &[u32]) -> (usize, u32) {
        let mut a = 0usize;
        while a < drafted.len() && a < target_preds.len() && target_preds[a] == drafted[a] {
            a += 1;
        }
        debug_assert!(spec_runner_accept_prefix_valid_1554_ir(
            a as u64,
            drafted.len() as u64
        ));
        let next = target_preds
            .get(a)
            .copied()
            .unwrap_or_else(|| target_preds.last().copied().unwrap_or(0));
        (a, next)
    }

    /// Exact Leviathan rejection-sampling verification over `draft_qs` with `#1560` indexed
    /// residual lookup and reusable `scratch_q`, returning `(accepted_count, next_token)`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_sampled_batch<M: SpecTargetModel>(
        &mut self,
        target: &M,
        seq: &[u32],
        draft_qs: &[Vec<(u32, f64)>],
        sampling: SamplingConfig,
        step_counter: u64,
        row_logits: &mut [f32],
    ) -> Result<(usize, u32), String> {
        let vocab = target.vocab_size();
        let max_b = target.max_verify_batch();
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().take(max_b).enumerate() {
            target.copy_verify_logits_row(pos, row_logits)?;
            let p_pos = truncated_distribution_with_mode(row_logits, sampling, self.sort_mode);
            let u_acc = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 1);
            let u_res = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 2);
            let (ok, emit) = leviathan_verify_step_bounded_unique_1560(
                &p_pos,
                q_pos,
                seq[pos + 1],
                u_acc,
                u_res,
                vocab,
                &mut self.scratch_q,
            );
            if ok {
                a += 1;
            } else {
                next_tok = Some(emit);
                break;
            }
        }
        debug_assert!(spec_runner_accept_prefix_valid_1554_ir(
            a as u64,
            draft_qs.len() as u64
        ));
        let next = match next_tok {
            Some(t) => t,
            None => {
                target.copy_verify_logits_row(a, row_logits)?;
                let p_bonus =
                    truncated_distribution_with_mode(row_logits, sampling, self.sort_mode);
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };
        Ok((a, next))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpBlockSpec {
    pub hidden_dim: usize,
    pub max_depth: usize,
    pub uses_loop_draft: bool,
    pub weight_format: QuantFormat,
}

impl MtpBlockSpec {
    pub const fn dory2_loop_draft() -> Self {
        Self {
            hidden_dim: 2560,
            max_depth: 8,
            uses_loop_draft: true,
            weight_format: QuantFormat::Q8_0,
        }
    }

    pub const fn nemochonk_mtp() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            max_depth: 4,
            uses_loop_draft: false,
            weight_format: QuantFormat::Nvfp4,
        }
    }

    pub const fn qwen38_mtp() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
            max_depth: 4,
            uses_loop_draft: false,
            weight_format: QuantFormat::Flist,
        }
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::None,
            per_slot_bytes: 0,
            rollback_reversible: true,
            smem_bytes: 16_384,
            max_grid_y: self.max_depth,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MtpBlock {
    spec: MtpBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl MtpBlock {
    pub fn new(spec: MtpBlockSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("MtpBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> MtpBlockSpec {
        self.spec
    }
}

impl BlockStateOps for MtpBlock {
    #[inline]
    fn state_layout(&self) -> BlockStateLayout {
        self.spec.layout()
    }
    #[inline]
    fn max_slots(&self) -> usize {
        self.max_slots
    }
    #[inline]
    fn slot_pos(&self, slot: usize) -> usize {
        self.slot_pos.get(slot).copied().unwrap_or(0)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.max_slots {
            return Err(format!("MtpBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("MtpBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("MtpBlock: n_drop {n_drop} > pos {cur}"));
        }
        self.slot_pos[slot] = blueprint_rollback_pos_1529_ir(cur as u64, n_drop as u64) as usize;
        Ok(self.slot_pos[slot])
    }
    #[inline]
    fn snapshot_bytes(&self, _slot: usize) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockTarget {
        vocab: usize,
        max_b: usize,
        rows: Vec<Vec<f32>>,
    }

    impl SpecTargetModel for MockTarget {
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn max_verify_batch(&self) -> usize {
            self.max_b
        }
        fn forward_verify_tokens(&mut self, _seq: &[u32]) -> Result<Vec<u32>, String> {
            Ok(vec![1, 2, 3])
        }
        fn copy_verify_logits_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
            let src = self
                .rows
                .get(row)
                .ok_or_else(|| format!("row {row} out of range"))?;
            dst[..src.len()].copy_from_slice(src);
            Ok(())
        }
        fn commit_or_rollback_verify_row(&mut self, _commit_row: usize) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn red_green_1554_spec_verify_runner_width_greedy_and_sampled() {
        // Proposal-only draft width is bounded by `min(cap, remaining)` when allowed, else 0.
        assert_eq!(SpecVerifyRunner::select_draft_width(8, 10, true), 8);
        assert_eq!(SpecVerifyRunner::select_draft_width(8, 3, true), 3);
        assert_eq!(SpecVerifyRunner::select_draft_width(8, 0, true), 0);
        assert_eq!(SpecVerifyRunner::select_draft_width(8, 10, false), 0);

        // Greedy verification: exact prefix match + bonus token.
        let (acc, next) = SpecVerifyRunner::verify_greedy_prefix(&[20, 30, 40], &[20, 30, 99, 50]);
        assert_eq!(acc, 2);
        assert_eq!(next, 99);

        // Sampled Leviathan verification via `#1560` indexed residual lookup (`SpecVerifyRunner`).
        let mut runner = SpecVerifyRunner::new();
        let target = MockTarget {
            vocab: 4,
            max_b: 4,
            rows: vec![
                vec![-10.0, 10.0, -10.0, -10.0], // strongly favors token 1
                vec![-10.0, -10.0, 10.0, -10.0], // strongly favors token 2
                vec![-10.0, -10.0, -10.0, 10.0], // bonus favors token 3
            ],
        };
        let draft_qs = vec![vec![(1u32, 1.0f64)], vec![(2u32, 1.0f64)]];
        let mut buf = vec![0.0f32; 4];
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
        };
        let (a, bonus) = runner
            .verify_sampled_batch(&target, &[0, 1, 2], &draft_qs, cfg, 0, &mut buf)
            .expect("verify_sampled_batch must succeed");
        assert_eq!(a, 2);
        assert_eq!(bonus, 3);
    }
}
