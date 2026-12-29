//! CurveK (`arXiv:2612.05252`): Zero-Training Throughput-Curve Estimation for Batched
//! Speculative Decoding (`#496` / `v2.6.0`).
//!
//! Clean-room inference-time controller implementing position-specific conditional survival
//! curve estimation and discrete CUDA-Graph-compatible `k*` throughput maximization across
//! `MTP`, `DFlash2`, `SuffixDrafter`, and `Cascade2D`:
//! - Estimates per-position survival probabilities `P_hat(accept >= j)` (`j in 1..=K_max`)
//!   online from verifier accepted-token depths via monotone-clamped EMA.
//! - Evaluates expected batch emission `E[emit(B, k)] = B + sum_{s} sum_{j=1..k} P_hat_s(>= j)`
//!   against Blackwell roofline + online EMA step time `T_step(B, k) = T_draft(B, k) + T_verify(B, k)`.
//! - Selects `k* = argmax_{k in valid_buckets} E[emit(B, k)] / T_step(B, k)` in `O(K_max)` CPU time,
//!   preserving `0-ULP` greedy output invariance (`SpecVerify.lean` / `FeatureZeroUlpContract.lean`).
//!
//! Clean-room attribution (`CREDITS.md`):
//! - Guanghui Wang, Ting Ma, Zhiyong Yang, Zitai Wang, Meizhen Liu, Jinfeng Li et al.,
//!   *"CurveK: Throughput-Curve Estimation for Batched Speculative Decoding"*, `arXiv:2612.05252`
//!   (2026). Zero external code copied; zero external crates added.

pub const CURVEK_MAX_K: usize = crate::generated_spec::CURVEK_MAX_K_SSOT;
pub const CURVEK_DEFAULT_BUCKETS: &[usize] = crate::generated_spec::CURVEK_DEFAULT_BUCKETS_SSOT;
pub const CURVEK_DFLASH2_BUCKETS: &[usize] = crate::generated_spec::CURVEK_DFLASH2_BUCKETS_SSOT;

/// Per-slot position-specific acceptance survival curve `P_hat(accept >= j)` for `j = 1..=16`.
#[derive(Clone, Debug)]
pub struct CurveKSlotCurve {
    /// `survival[j - 1]` stores `P_hat(accept >= j)` in `[0.0, 1.0]`, monotone non-increasing in `j`.
    pub survival: [f64; CURVEK_MAX_K],
    pub observations: u64,
}

impl Default for CurveKSlotCurve {
    fn default() -> Self {
        Self::new()
    }
}

impl CurveKSlotCurve {
    pub fn new() -> Self {
        let mut survival = [0.0f64; CURVEK_MAX_K];
        let mut p = 1.0f64;
        let mut idx = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(
            idx as u64,
            crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
        ) {
            p *= 0.85;
            survival[idx] = p;
            idx += 1;
        }
        Self {
            survival,
            observations: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates `P_hat(accept >= j)` for tested positions `1..=drafted` from verifier `accepted` depth.
    #[inline]
    pub fn observe(&mut self, drafted: usize, accepted: usize, alpha: f64) {
        let d = crate::generated_low_ir::curvek_clamp_k_1007_ir(drafted as u64) as usize;
        if !crate::generated_low_ir::curvek_idx_lt_1007_ir(0, d as u64) {
            return;
        }
        let acc = accepted.min(d);
        let a = alpha.clamp(0.02, 0.80);
        self.observations += 1;
        let mut j = 1usize;
        while crate::generated_low_ir::curvek_idx_le_1007_ir(j as u64, d as u64) {
            let indicator = if crate::generated_low_ir::curvek_idx_le_1007_ir(j as u64, acc as u64)
            {
                1.0
            } else {
                0.0
            };
            self.survival[j - 1] = (1.0 - a) * self.survival[j - 1] + a * indicator;
            j += 1;
        }
        // Enforce probability monotonicity `P(accept >= j) <= P(accept >= j - 1)`.
        let f64_ord = |x: f64| -> u64 {
            let b = (x + 0.0).to_bits();
            b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
        };
        let mut m = 1usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(
            m as u64,
            crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
        ) {
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(
                f64_ord(self.survival[m]),
                f64_ord(self.survival[m - 1]),
            ) {
                self.survival[m] = self.survival[m - 1];
            }
            m += 1;
        }
        // Right-censored conditional tail extrapolation (`arXiv:2612.05252`): when `d < CURVEK_MAX_K`
        // and survival at depth `d` remains positive, extrapolate conditional survival rate into
        // untested positions `d + 1 ..= CURVEK_MAX_K` so `k*` can climb `2 -> 4 -> 7/8`.
        if crate::generated_low_ir::curvek_idx_lt_1007_ir(
            d as u64,
            crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
        ) && (crate::generated_low_ir::curvek_eq_u64_r2_ir(acc as u64, d as u64)
            || crate::generated_low_ir::curvek_ord_gt_r2_ir(
                f64_ord(self.survival[d - 1]),
                f64_ord(0.25),
            ))
        {
            let tail_p = self.survival[d - 1].clamp(0.05, 0.96);
            let step_rate = tail_p.powf(1.0 / (d as f64));
            let blend = if crate::generated_low_ir::curvek_eq_u64_r2_ir(acc as u64, d as u64) {
                0.55
            } else {
                0.35
            };
            let mut prev = tail_p;
            let mut tj = d + 1;
            while crate::generated_low_ir::curvek_idx_le_1007_ir(
                tj as u64,
                crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
            ) {
                prev *= step_rate;
                if crate::generated_low_ir::curvek_ord_gt_r2_ir(
                    f64_ord(prev),
                    f64_ord(self.survival[tj - 1]),
                ) {
                    self.survival[tj - 1] = (1.0 - blend) * self.survival[tj - 1] + blend * prev;
                }
                tj += 1;
            }
        }
    }

    /// Expected emitted tokens `1 + sum_{j=1..k} P_hat(accept >= j)` for draft length `k`.
    #[inline]
    pub fn expected_emitted(&self, k: usize) -> f64 {
        let kk = crate::generated_low_ir::curvek_clamp_k_1007_ir(k as u64) as usize;
        let mut s = 1.0f64;
        let mut idx = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(idx as u64, kk as u64) {
            s += self.survival[idx];
            idx += 1;
        }
        s
    }

    /// Zero-extra-row shadow calibration for 1-based depth `depth_1based` (`#1635`):
    /// updates `survival[depth_1based - 1]` with monotone clamping without altering earlier steps.
    pub fn observe_shadow_depth(&mut self, depth_1based: usize, hit: bool, alpha: f64) {
        if !crate::generated_low_ir::curvek_shadow_depth_valid_1635_ir(
            depth_1based as u64,
            crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
        ) {
            return;
        }
        let a = alpha.clamp(0.05, 0.5);
        let obs = if crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(!hit)) {
            1.0
        } else {
            0.0
        };
        let pos = depth_1based - 1;
        self.survival[pos] = ((1.0 - a) * self.survival[pos] + a * obs).clamp(0.0, 1.0);
        let f64_ord = |x: f64| -> u64 {
            let b = (x + 0.0).to_bits();
            b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
        };
        let mut m = 1usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(
            m as u64,
            crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
        ) {
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(
                f64_ord(self.survival[m]),
                f64_ord(self.survival[m - 1]),
            ) {
                self.survival[m] = self.survival[m - 1];
            }
            m += 1;
        }
    }
}

/// Hardware-aware Blackwell (`sm_120`) + online-EMA step-latency model `T_step(B, k)` (in ms).
#[derive(Clone, Debug)]
pub struct CurveKCostModel {
    pub num_experts: usize,
    pub top_k: usize,
    /// Single-token (`B=1, k=0`) base step latency in ms (`~6.2 ms` Qwen4 FP8, `~1.4 ms` Inkling-2).
    pub solo_verify_ms: f64,
    /// Drafter latency for `k > 0` (block-parallel for DFlash2, linear in `k` for MTP).
    pub draft_base_ms: f64,
    pub draft_per_tok_ms: f64,
    /// Whether the drafter batches across `B` active slots in a single pass (`MTP`/`DSpark`).
    pub batched_drafter: bool,
    /// Fraction of `(B=1, k=0)` step latency attributable to routed MoE reads (`~0.17` resident, `~0.68` spilled).
    pub moe_solo_frac: f64,
    /// Online EMA of measured `T_step(B, k)` indexed by `(k <= 16)` for the most recent `B`.
    measured_ms: [f64; CURVEK_MAX_K + 1],
    measured_b: usize,
}

impl CurveKCostModel {
    /// Default cost profile for `Qwen4-35B-A3B` + CUDA-Graphed `DFlash2` (`B = 8` block diffusion).
    pub fn qwen4_dflash2(spilled: bool) -> Self {
        Self {
            num_experts: crate::generated_low_ir::curvek_cost_default_experts_1007_ir() as usize,
            top_k: crate::generated_low_ir::curvek_cost_default_top_k_1007_ir() as usize,
            solo_verify_ms: if crate::generated_low_ir::curvek_uses_spilled_profile_1114_ir(spilled)
            {
                14.5
            } else {
                4.10
            },
            draft_base_ms: if crate::generated_low_ir::curvek_uses_spilled_profile_1114_ir(spilled)
            {
                1.00
            } else {
                0.68
            },
            draft_per_tok_ms: if crate::generated_low_ir::curvek_uses_spilled_profile_1114_ir(
                spilled,
            ) {
                0.01
            } else {
                0.004
            },
            batched_drafter: false,
            moe_solo_frac: if crate::generated_low_ir::curvek_uses_spilled_profile_1114_ir(spilled)
            {
                0.68
            } else {
                0.12
            },
            measured_ms: [0.0; CURVEK_MAX_K + 1],
            measured_b: 0,
        }
    }

    pub fn reset(&mut self) {
        self.measured_ms = [0.0; crate::generated_spec::CURVEK_MAX_K_SSOT + 1];
        self.measured_b = 0;
    }

    /// Default cost profile for autoregressive `MTP` / `DSpark` (`Inkling-2-Mini` / `Qwen3.8` / `Qwen4`).
    pub fn autoregressive_mtp(num_experts: usize, solo_verify_ms: f64, spilled: bool) -> Self {
        Self {
            num_experts: crate::generated_low_ir::curvek_clamp_experts_1007_ir(num_experts as u64)
                as usize,
            top_k: crate::generated_low_ir::curvek_cost_default_top_k_1007_ir() as usize,
            solo_verify_ms: solo_verify_ms.max(0.25),
            draft_base_ms: solo_verify_ms * 0.06,
            draft_per_tok_ms: solo_verify_ms * 0.08,
            batched_drafter: true,
            moe_solo_frac: if crate::generated_low_ir::curvek_uses_spilled_profile_1114_ir(spilled)
            {
                0.70
            } else {
                0.22
            },
            measured_ms: [0.0; CURVEK_MAX_K + 1],
            measured_b: 0,
        }
    }

    /// Roofline prior `T_step(B, k) = T_draft(B, k) + T_verify(B, k)` in milliseconds.
    #[inline]
    pub fn prior_step_ms(&self, b_slots: usize, k: usize) -> f64 {
        let b = crate::generated_low_ir::curvek_clamp_b_1007_ir(b_slots as u64) as f64;
        let m_rows = b * ((1 + k) as f64);
        let e = self.num_experts as f64;
        let tk = self.top_k as f64;
        // MoE Coupon-Collector unique active expert amplification relative to `(B=1, k=0)`:
        let p_single = tk / e;
        let unique_frac = 1.0 - (1.0 - p_single).powf(m_rows);
        let moe_amp = (unique_frac / p_single).max(1.0);
        // Dense weights are shared across 8-row tiles (`1.0x` at `M <= 8`, linear tile step for `M > 8`):
        let extra_tiles = ((m_rows - 1.0) / 8.0).floor().max(0.0);
        let dense_amp = 1.0 + 0.42 * extra_tiles + 0.012 * (m_rows - 1.0);
        let moe_frac = self.moe_solo_frac.clamp(0.10, 0.85);
        let dense_frac = 1.0 - moe_frac;
        let verify_ms = self.solo_verify_ms * (dense_frac * dense_amp + moe_frac * moe_amp);
        let draft_ms = if !crate::generated_low_ir::curvek_idx_lt_1007_ir(0, k as u64) {
            0.0
        } else {
            let b_scale = if crate::generated_low_ir::curvek_uses_batched_drafter_scaling_1114_ir(
                self.batched_drafter,
            ) {
                1.0 + 0.12 * (b - 1.0)
            } else {
                b
            };
            b_scale * (self.draft_base_ms + self.draft_per_tok_ms * (k as f64))
        };
        (draft_ms + verify_ms).max(1e-3)
    }

    /// Estimated `T_step(B, k)` blending the Blackwell roofline prior with online EMA observations.
    /// Calibrates unobserved buckets by the mean `measured / prior` scale of observed `k > 0` buckets
    /// so `CurveK` never abandons a measured `k = 7` bucket for an uncalibrated optimistic prior (`#524`).
    #[inline]
    pub fn estimate_step_ms(&self, b_slots: usize, k: usize) -> f64 {
        let b = crate::generated_low_ir::curvek_clamp_b_1007_ir(b_slots as u64) as usize;
        let kk = crate::generated_low_ir::curvek_clamp_k_1007_ir(k as u64) as usize;
        let prior = self.prior_step_ms(b, kk);
        let f64_ord = |x: f64| -> u64 {
            let b = (x + 0.0).to_bits();
            b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
        };
        if crate::generated_low_ir::curvek_eq_u64_r2_ir(self.measured_b as u64, b as u64) {
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(
                f64_ord(self.measured_ms[kk]),
                f64_ord(0.0),
            ) {
                return 0.20 * prior + 0.80 * self.measured_ms[kk];
            }
            if crate::generated_low_ir::curvek_idx_lt_1007_ir(0, kk as u64) {
                let mut ratio_sum = 0.0f64;
                let mut ratio_cnt = 0usize;
                let mut obs_k = 1usize;
                while crate::generated_low_ir::curvek_idx_le_1007_ir(
                    obs_k as u64,
                    crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
                ) {
                    let m_obs = self.measured_ms[obs_k];
                    if crate::generated_low_ir::curvek_ord_gt_r2_ir(f64_ord(m_obs), f64_ord(0.0)) {
                        ratio_sum += m_obs / self.prior_step_ms(b, obs_k);
                        ratio_cnt += 1;
                    }
                    obs_k += 1;
                }
                if crate::generated_low_ir::curvek_idx_lt_1007_ir(0, ratio_cnt as u64) {
                    let scale = (ratio_sum / (ratio_cnt as f64)).clamp(0.70, 1.85);
                    return prior * scale;
                }
            }
        }
        prior
    }

    #[inline]
    pub fn observe_step_ms(&mut self, b_slots: usize, k: usize, elapsed_ms: f64) {
        let f64_ord = |x: f64| -> u64 {
            let b = (x + 0.0).to_bits();
            b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
        };
        if !elapsed_ms.is_finite()
            || crate::generated_low_ir::curvek_ord_le_r2_ir(f64_ord(elapsed_ms), f64_ord(0.0))
        {
            return;
        }
        let b = crate::generated_low_ir::curvek_clamp_b_1007_ir(b_slots as u64) as usize;
        let kk = crate::generated_low_ir::curvek_clamp_k_1007_ir(k as u64) as usize;
        if !crate::generated_low_ir::curvek_eq_u64_r2_ir(self.measured_b as u64, b as u64) {
            self.measured_ms = [0.0; CURVEK_MAX_K + 1];
            self.measured_b = b;
        }
        let clamped = elapsed_ms.min(self.prior_step_ms(b, kk) * 2.2);
        let cur = self.measured_ms[kk];
        self.measured_ms[kk] =
            if crate::generated_low_ir::curvek_ord_le_r2_ir(f64_ord(cur), f64_ord(0.0)) {
                clamped
            } else {
                0.80 * cur + 0.20 * clamped
            };
    }
}

/// Discrete pre-captured CUDA Graph verify batch buckets for single-slot (`C = 1`) TAPS (`#533`, `#928` Lean SSOT).
pub const TAPS_GRAPH_BUCKETS_C1: &[usize] = crate::generated_spec::TAPS_GRAPH_BUCKETS_C1_SSOT;
/// Discrete pre-captured CUDA Graph verify batch buckets for multi-slot (`C >= 2`, `#531` + `#533`, `#928` Lean SSOT).
pub const TAPS_GRAPH_BUCKETS_MS: &[usize] = crate::generated_spec::TAPS_GRAPH_BUCKETS_MS_SSOT;

/// Candidate node for TAPS prefix-conditioned tree pruning (`#533`, `arXiv:2606.00487` adaptation).
#[derive(Clone, Copy, Debug)]
pub struct TapsCandidateNode {
    /// Parent index in the candidate array (`None` for root `0`; `Some(p)` with `p < idx` for `idx > 0`).
    pub parent: Option<usize>,
    /// Estimated conditional acceptance probability `P(accept node | parent accepted) in [0, 1]`.
    pub cond_prob: f64,
    /// Candidate token ID.
    pub token: u32,
}

/// Output of unified `CurveKCostModel::taps_prune_prefix_tree` (`#533`).
#[derive(Clone, Debug)]
pub struct TapsPruningDecision {
    /// Selected candidate indices in ascending (topological, prefix-closed) order; always includes `0`.
    pub selected_indices: Vec<usize>,
    /// Selected discrete CUDA Graph budget bucket (`in buckets`, `<= max_budget`).
    pub budget_bucket: usize,
    /// Expected accepted tokens (`1.0 + sum_{i in selected, i > 0} q[i]`).
    pub expected_tokens: f64,
    /// Estimated step latency `T_step(b_slots, budget_bucket - 1)` from `CurveKCostModel` (ms).
    pub est_step_ms: f64,
    /// Objective value `expected_tokens / est_step_ms` (tok/ms).
    pub score_tok_per_ms: f64,
}

impl CurveKCostModel {
    /// Snaps an arbitrary requested budget `b` to the largest discrete CUDA Graph bucket `<= b`
    /// (falling back to the smallest bucket if `b` is below all entries).
    #[inline]
    pub fn snap_to_graph_bucket(b: usize, buckets: &[usize]) -> usize {
        let mut best = buckets.first().copied().unwrap_or(1);
        let mut bi = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(bi as u64, buckets.len() as u64) {
            let bk = buckets[bi];
            if crate::generated_low_ir::curvek_snap_bucket_fits_1007_ir(bk as u64, b as u64) {
                best = bk;
            }
            bi += 1;
        }
        best
    }

    /// Selects the highest-throughput (`E[tokens] / T_step(B_bucket)`) **prefix-closed** subtree
    /// within a discrete pre-captured CUDA Graph bucket (`#533`, unified with `CurveKCostModel`).
    ///
    /// Because `q[i] = q[parent[i]] * cond_prob[i]` with `cond_prob[i] in [0, 1]`, we have
    /// `q[parent[i]] >= q[i]`; breaking ties by ascending index guarantees that any top-`B`
    /// prefix of the descending-`q` ordering is strictly **prefix-closed**.
    pub fn taps_prune_prefix_tree(
        &self,
        candidates: &[TapsCandidateNode],
        b_slots: usize,
        max_budget: usize,
        buckets: &[usize],
    ) -> TapsPruningDecision {
        let n = candidates.len();
        if crate::generated_low_ir::curvek_idx_le_1007_ir(n as u64, 1) {
            let bk = Self::snap_to_graph_bucket(1, buckets);
            let ms = self.estimate_step_ms(b_slots, bk.saturating_sub(1));
            return TapsPruningDecision {
                selected_indices: if crate::generated_low_ir::curvek_eq_u64_r2_ir(n as u64, 1) {
                    vec![0]
                } else {
                    Vec::new()
                },
                budget_bucket: bk,
                expected_tokens: 1.0,
                est_step_ms: ms,
                score_tok_per_ms: 1.0 / ms,
            };
        }

        let mut q = vec![0.0f64; n];
        q[0] = 1.0;
        let mut i = 1usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(i as u64, n as u64) {
            let p_idx = crate::generated_low_ir::taps_parent_idx_clamped_1007_ir(
                candidates[i].parent.unwrap_or(0) as u64,
                i as u64,
            ) as usize;
            let cp = candidates[i].cond_prob.clamp(0.0, 1.0);
            q[i] = q[p_idx] * cp;
            i += 1;
        }

        // Order non-root nodes by descending prefix survival `q[i]`, tie-breaking by ascending index `i`
        // so parents (`p_idx < i`, `q[p_idx] >= q[i]`) ALWAYS precede their children!
        let mut order: Vec<usize> = (1..n).collect();
        order.sort_by(|&a, &b| q[b].total_cmp(&q[a]).then_with(|| a.cmp(&b)));

        let mut best_bucket = Self::snap_to_graph_bucket(1, buckets);
        let mut best_take = 1usize;
        let mut best_exp = 1.0f64;
        let mut best_ms = self.estimate_step_ms(b_slots, best_bucket.saturating_sub(1));
        let mut best_score = best_exp / best_ms;

        let mut bi = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(bi as u64, buckets.len() as u64) {
            let bk = buckets[bi];
            bi += 1;
            if !crate::generated_low_ir::taps_bucket_valid_1007_ir(bk as u64, max_budget as u64) {
                continue;
            }
            let take = bk.min(n);
            let mut exp_tok = 1.0f64;
            let mut ti = 0usize;
            let take_non_root = take - 1;
            while crate::generated_low_ir::curvek_idx_lt_1007_ir(ti as u64, take_non_root as u64) {
                exp_tok += q[order[ti]];
                ti += 1;
            }
            let ms = self.estimate_step_ms(b_slots, bk.saturating_sub(1));
            let score = exp_tok / ms;
            let f64_ord = |x: f64| -> u64 {
                let b = (x + 0.0).to_bits();
                b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
            };
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(f64_ord(score), f64_ord(best_score)) {
                best_score = score;
                best_bucket = bk;
                best_take = take;
                best_exp = exp_tok;
                best_ms = ms;
            }
        }

        let mut selected = Vec::with_capacity(best_take);
        selected.push(0);
        selected.extend(order.iter().take(best_take - 1).copied());
        selected.sort_unstable();

        TapsPruningDecision {
            selected_indices: selected,
            budget_bucket: best_bucket,
            expected_tokens: best_exp,
            est_step_ms: best_ms,
            score_tok_per_ms: best_score,
        }
    }
}

/// Unified `CurveK` dynamic draft-length controller (`GlueStage::SpecVerify`, `#496`).
#[derive(Clone, Debug)]
pub struct CurveKController {
    pub slots: Vec<CurveKSlotCurve>,
    buckets: Vec<usize>,
    pub cost: CurveKCostModel,
    pub alpha: f64,
    pub probe_interval: u32,
    zero_streak: u32,
    pub depth_probe_interval: u32,
    shallow_streak: u32,
    pub steps: u64,
    pub bucket_hist: [u64; CURVEK_MAX_K + 1],
}

impl CurveKController {
    pub fn new(n_slots: usize, buckets: &[usize], cost: CurveKCostModel) -> Self {
        let mut clean_buckets: Vec<usize> = buckets
            .iter()
            .copied()
            .filter(|&k| {
                crate::generated_low_ir::curvek_idx_le_1007_ir(
                    k as u64,
                    crate::generated_spec::CURVEK_MAX_K_SSOT as u64,
                )
            })
            .collect();
        if crate::generated_low_ir::curvek_needs_solo_bucket_zero_1114_ir(
            clean_buckets.contains(&0),
        ) {
            clean_buckets.push(0);
        }
        clean_buckets.sort_unstable();
        clean_buckets.dedup();
        let slot_cnt = crate::generated_low_ir::curvek_clamp_b_1007_ir(n_slots as u64) as usize;
        Self {
            slots: (0..slot_cnt).map(|_| CurveKSlotCurve::new()).collect(),
            buckets: clean_buckets,
            cost,
            alpha: 0.22,
            probe_interval: crate::generated_low_ir::curvek_ctrl_probe_interval_1007_ir() as u32,
            zero_streak: 0,
            depth_probe_interval: crate::generated_low_ir::curvek_depth_probe_interval_1635_ir()
                as u32,
            shallow_streak: 0,
            steps: 0,
            bucket_hist: [0; CURVEK_MAX_K + 1],
        }
    }

    pub fn for_qwen4_dflash2(n_slots: usize, spilled: bool) -> Self {
        Self::new(
            n_slots,
            crate::generated_spec::CURVEK_DFLASH2_BUCKETS_SSOT,
            CurveKCostModel::qwen4_dflash2(spilled),
        )
    }

    pub fn for_mtp(n_slots: usize, num_experts: usize, solo_ms: f64, spilled: bool) -> Self {
        Self::new(
            n_slots,
            crate::generated_spec::CURVEK_DEFAULT_BUCKETS_SSOT,
            CurveKCostModel::autoregressive_mtp(num_experts, solo_ms, spilled),
        )
    }

    pub fn reset(&mut self) {
        let mut idx = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(idx as u64, self.slots.len() as u64) {
            self.slots[idx].reset();
            idx += 1;
        }
        self.cost.reset();
        self.zero_streak = 0;
        self.shallow_streak = 0;
        self.steps = 0;
        self.bucket_hist = [0; CURVEK_MAX_K + 1];
    }

    pub fn ensure_slots(&mut self, n_slots: usize) {
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(
            self.slots.len() as u64,
            n_slots as u64,
        ) {
            self.slots.push(CurveKSlotCurve::new());
        }
    }

    /// Discrete CUDA-Graph-compatible candidate buckets clamped to `max_k` (`0` always included).
    pub fn valid_buckets(&self, max_k: usize) -> Vec<usize> {
        let cap = crate::generated_low_ir::curvek_clamp_k_1007_ir(max_k as u64) as usize;
        let mut out: Vec<usize> = self
            .buckets
            .iter()
            .copied()
            .filter(|&b| crate::generated_low_ir::curvek_idx_le_1007_ir(b as u64, cap as u64))
            .collect();
        if crate::generated_low_ir::curvek_needs_solo_bucket_zero_1114_ir(out.contains(&0)) {
            out.insert(0, 0);
        }
        if crate::generated_low_ir::curvek_idx_lt_1007_ir(0, cap as u64) && !out.contains(&cap) {
            out.push(cap);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Evaluates estimated batch throughput `(tok/s)` for candidate draft length `k` across `active_slots`.
    #[inline]
    pub fn estimated_throughput_tok_s(&self, active_slots: &[usize], k: usize) -> f64 {
        if crate::generated_low_ir::curvek_is_zero_r2_ir(active_slots.len() as u64) {
            return 0.0;
        }
        let kk = crate::generated_low_ir::curvek_clamp_k_1007_ir(k as u64) as usize;
        let mut total_emit = 0.0f64;
        let mut si = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(si as u64, active_slots.len() as u64) {
            let s = active_slots[si];
            let idx = s.min(self.slots.len() - 1);
            total_emit += self.slots[idx].expected_emitted(kk);
            si += 1;
        }
        let t_ms = self.cost.estimate_step_ms(active_slots.len(), kk);
        (total_emit * 1000.0) / t_ms
    }

    /// Selects `k* = argmax_{k in valid_buckets(max_k)} Throughput(B, k)` with periodic re-probe.
    pub fn recommend_k(&mut self, active_slots: &[usize], max_k: usize) -> usize {
        let cap = crate::generated_low_ir::curvek_clamp_k_1007_ir(max_k as u64) as usize;
        if !crate::generated_low_ir::curvek_idx_lt_1007_ir(0, cap as u64) || active_slots.is_empty()
        {
            self.bucket_hist[0] += 1;
            return 0;
        }
        self.ensure_slots(active_slots.iter().copied().max().unwrap_or(0) + 1);
        let cands = self.valid_buckets(cap);
        let mut best_k = 0usize;
        let mut best_thr = self.estimated_throughput_tok_s(active_slots, 0);
        let f64_ord = |x: f64| -> u64 {
            let b = (x + 0.0).to_bits();
            b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
        };
        let mut ci = 1usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(ci as u64, cands.len() as u64) {
            let k = cands[ci];
            let thr = self.estimated_throughput_tok_s(active_slots, k);
            // Require >= 1.5% margin over `k = 0` so borderline prose cleanly picks `k* = 0`.
            let margin = if crate::generated_low_ir::curvek_is_zero_r2_ir(best_k as u64) {
                1.015
            } else {
                1.0
            };
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(
                f64_ord(thr),
                f64_ord(best_thr * margin),
            ) {
                best_thr = thr;
                best_k = k;
            }
            ci += 1;
        }
        if crate::generated_low_ir::curvek_is_zero_r2_ir(best_k as u64) {
            self.zero_streak += 1;
            self.shallow_streak = 0;
            if crate::generated_low_ir::curvek_ctrl_should_probe_1007_ir(
                self.probe_interval as u64,
                self.zero_streak as u64,
            ) {
                self.zero_streak = 0;
                // Pick smallest positive probe bucket (`>= 2` if available, else `1`) to re-sample curve
                best_k = cands
                    .iter()
                    .copied()
                    .rfind(|&b| (2..=4).contains(&b))
                    .or_else(|| cands.iter().copied().find(|&b| b >= 1))
                    .unwrap_or(0);
            }
        } else {
            self.zero_streak = 0;
            // Issue `#1635`: Escape shallow-depth (`1 <= best_k < cap`) lock-in by periodically
            // probing the smallest valid bucket strictly larger than `best_k` (capped at `cap`).
            if crate::generated_low_ir::curvek_is_shallow_locked_1635_ir(best_k as u64, cap as u64)
            {
                self.shallow_streak += 1;
                if crate::generated_low_ir::curvek_should_depth_probe_1635_ir(
                    self.depth_probe_interval as u64,
                    self.shallow_streak as u64,
                ) {
                    self.shallow_streak = 0;
                    let mut pi = 0usize;
                    while crate::generated_low_ir::curvek_idx_lt_1007_ir(
                        pi as u64,
                        cands.len() as u64,
                    ) {
                        let cand_k = cands[pi];
                        if crate::generated_low_ir::curvek_next_probe_bucket_guard_1635_ir(
                            cand_k as u64,
                            best_k as u64,
                            cap as u64,
                        ) {
                            best_k = cand_k;
                            break;
                        }
                        pi += 1;
                    }
                }
            } else {
                self.shallow_streak = 0;
            }
        }
        self.steps += 1;
        self.bucket_hist[best_k] += 1;
        best_k
    }

    /// Convenience single-slot (`C = 1`) selector for `slot`.
    #[inline]
    pub fn recommend_slot_k(&mut self, slot: usize, max_k: usize) -> usize {
        let cap = crate::generated_low_ir::curvek_clamp_k_1007_ir(max_k as u64) as usize;
        self.recommend_k(&[slot], cap)
    }

    /// Updates slot `slot`'s survival curve after verifying `drafted` tokens with `accepted` matches.
    #[inline]
    pub fn observe_slot(&mut self, slot: usize, drafted: usize, accepted: usize) {
        let clamped_d = crate::generated_low_ir::curvek_clamp_k_1007_ir(drafted as u64) as usize;
        self.ensure_slots(slot + 1);
        self.slots[slot].observe(clamped_d, accepted, self.alpha);
    }

    /// Updates both per-slot survival curves and online step-time EMA after a batched step.
    pub fn observe_batch_step(
        &mut self,
        slot_outcomes: &[(usize, usize, usize)],
        chosen_k: usize,
        elapsed_ms: f64,
    ) {
        let mut oi = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(oi as u64, slot_outcomes.len() as u64)
        {
            let (slot, drafted, accepted) = slot_outcomes[oi];
            self.observe_slot(slot, drafted, accepted);
            oi += 1;
        }
        if crate::generated_low_ir::curvek_idx_lt_1007_ir(0, slot_outcomes.len() as u64) {
            self.cost
                .observe_step_ms(slot_outcomes.len(), chosen_k, elapsed_ms);
        }
    }

    /// Formats a compact human-readable summary of selected `k*` bucket counts (`Gate 4` receipt).
    pub fn format_bucket_summary(&self) -> String {
        let mut parts = Vec::new();
        let mut k = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(
            k as u64,
            self.bucket_hist.len() as u64,
        ) {
            let cnt = self.bucket_hist[k];
            if crate::generated_low_ir::curvek_idx_lt_1007_ir(0, cnt) {
                parts.push(format!("k={k}:{cnt}"));
            }
            k += 1;
        }
        if crate::generated_low_ir::curvek_is_zero_r2_ir(parts.len() as u64) {
            "none".to_string()
        } else {
            parts.join(",")
        }
    }
}

/// Zero-VRAM N-Gram Suffix Drafter shared across speculative engines (`common`, `#499`).
pub struct SuffixDrafter;

impl SuffixDrafter {
    /// Searches backwards in `history` (`prompt + accepted + next_tok`) for the longest
    /// suffix match (`n = 4, 3, 2`) and returns up to `max_k` continuation tokens.
    pub fn draft_from_history(history: &[u32], next_tok: u32, max_k: usize) -> Vec<u32> {
        let min_hist = crate::generated_low_ir::suffix_short_gram_1007_ir(0) as usize;
        if !crate::generated_low_ir::curvek_idx_lt_1007_ir(0, max_k as u64)
            || crate::generated_low_ir::curvek_idx_lt_1007_ir(history.len() as u64, min_hist as u64)
        {
            return Vec::new();
        }
        let mut full = Vec::with_capacity(history.len() + 1);
        full.extend_from_slice(history);
        full.push(next_tok);
        let n_tot = full.len();
        let search_limit = n_tot.saturating_sub(max_k + 1);
        let search_win = crate::generated_low_ir::suffix_short_search_win_1007_ir() as usize;
        let num_grams = crate::generated_low_ir::suffix_short_num_grams_1007_ir();

        let mut gi = 0u64;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(gi, num_grams) {
            let gram = crate::generated_low_ir::suffix_short_gram_1007_ir(gi) as usize;
            gi += 1;
            if crate::generated_low_ir::curvek_idx_le_1007_ir(n_tot as u64, (gram + max_k) as u64) {
                continue;
            }
            let needle = &full[n_tot - gram..];
            let start_min = search_limit.saturating_sub(search_win);
            let mut pos = search_limit;
            while crate::generated_low_ir::suffix_short_pos_continue_1007_ir(
                pos as u64,
                start_min as u64,
                gram as u64,
            ) {
                pos -= 1;
                if crate::generated_low_ir::suffix_ngram_match_verified_1114_ir(
                    &full[pos + 1 - gram..=pos] == needle,
                    gram as u64,
                ) {
                    let avail = (n_tot - 1 - pos).min(max_k);
                    return full[pos + 1..pos + 1 + avail].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Context copy for a neural drafter's round (`#177`, `#999`).
    ///
    /// Reverse scan bounds (`min_match <= end < n`) and cyclic output-reuse indexing
    /// (`i - (n - end) < i`) are driven by Lean 4 `LowRustIR` (`suffix_rev_end_in_bounds_999`,
    /// `suffix_cyclic_out_idx_strictly_lt_999`).
    pub fn copy_run(history: &[u32], next_tok: u32, min_match: usize, max_k: usize) -> Vec<u32> {
        use crate::generated_low_ir::{
            suffix_cyclic_out_idx_999_ir, suffix_emit_step_continue_999_ir,
            suffix_reuse_from_history_999_ir, suffix_rev_end_continue_999_ir,
        };
        let n = history.len() + 1;
        if crate::generated_low_ir::curvek_is_zero_r2_ir(min_match as u64)
            || crate::generated_low_ir::curvek_is_zero_r2_ir(max_k as u64)
            || crate::generated_low_ir::curvek_idx_le_1007_ir(n as u64, min_match as u64)
        {
            return Vec::new();
        }
        let at = |i: usize| {
            if crate::generated_low_ir::curvek_eq_u64_r2_ir((i + 1) as u64, n as u64) {
                next_tok
            } else {
                history[i]
            }
        };
        let mut end = n - 1;
        while suffix_rev_end_continue_999_ir(end as u64, min_match as u64) {
            if crate::generated_low_ir::suffix_ngram_match_verified_1114_ir(
                (1..=min_match).all(|j| at(end - j) == at(n - j)),
                min_match as u64,
            ) {
                let mut out = Vec::with_capacity(max_k);
                let mut i = 0usize;
                while suffix_emit_step_continue_999_ir(i as u64, max_k as u64) {
                    let t = if suffix_reuse_from_history_999_ir(end as u64, i as u64, n as u64) {
                        at(end + i)
                    } else {
                        let out_idx =
                            suffix_cyclic_out_idx_999_ir(end as u64, i as u64, n as u64) as usize;
                        out[out_idx]
                    };
                    out.push(t);
                    i += 1;
                }
                return out;
            }
            if crate::generated_low_ir::curvek_eq_u64_r2_ir(end as u64, min_match as u64) {
                break;
            }
            end -= 1;
        }
        Vec::new()
    }

    /// Multi-occurrence suffix consensus copy (`#524`, `#979`):
    /// Inspects up to the 6 latest occurrences of the `min_match`-token suffix, selects the
    /// longest backward match, and—when `>= 2` occurrences exist—truncates the continuation right
    /// at the first divergent variable slot (`0` wasted over-draft tokens & `0` rollback on
    /// incrementing IDs/numbers, while unlocking up to `consensus_cap` on invariant spans!).
    ///
    /// All loop bounds, hit-capacity checks, consensus length rules, and cyclic output-reuse
    /// indices are driven by Lean 4 `LowRustIR` (`copy_consensus_scan_guard_bounds_979`,
    /// `copy_consensus_extend_guard_bounds_979`, `copy_consensus_best_and_agree_bounds_979`,
    /// `copy_consensus_cont_idx_in_bounds_979`, `copy_consensus_cyclic_reuse_strictly_lt_979`,
    /// `copy_consensus_cyclic_reuse_equiv_mod_979`).
    pub fn copy_consensus(
        history: &[u32],
        next_tok: u32,
        min_match: usize,
        single_cap: usize,
        consensus_cap: usize,
    ) -> Vec<u32> {
        let n = history.len() + 1;
        if !crate::generated_low_ir::copy_consensus_valid_input_979_ir(
            n as u64,
            min_match as u64,
            consensus_cap as u64,
        ) {
            return Vec::new();
        }
        let at = |i: usize| {
            if crate::generated_low_ir::curvek_eq_u64_r2_ir((i + 1) as u64, n as u64) {
                next_tok
            } else {
                history[i]
            }
        };
        let min_end =
            crate::generated_low_ir::copy_consensus_min_end_979_ir(n as u64, min_match as u64)
                as usize;
        let mut hits = [(0usize, 0usize); 6];
        let mut n_hits = 0usize;
        let mut end = n - 1;
        let mut has_more = true;
        while crate::generated_low_ir::copy_consensus_scan_continue_979_ir(
            has_more,
            end as u64,
            min_end as u64,
            n as u64,
            n_hits as u64,
        ) {
            if crate::generated_low_ir::suffix_ngram_match_verified_1114_ir(
                (1..=min_match).all(|j| at(end - j) == at(n - j)),
                min_match as u64,
            ) {
                let mut m = min_match;
                while crate::generated_low_ir::copy_consensus_extend_continue_979_ir(
                    m as u64, end as u64, n as u64,
                ) && at(end - m - 1) == at(n - m - 1)
                {
                    m += 1;
                }
                if crate::generated_low_ir::copy_consensus_can_push_hit_979_ir(n_hits as u64) {
                    hits[n_hits] = (end, m);
                    n_hits += 1;
                }
            }
            if crate::generated_low_ir::curvek_eq_u64_r2_ir(end as u64, min_end as u64) {
                has_more = false;
            } else {
                end -= 1;
            }
        }
        if crate::generated_low_ir::curvek_is_zero_r2_ir(n_hits as u64) {
            return Vec::new();
        }
        let cont = |end_pos: usize, off: usize| -> u32 {
            let idx = crate::generated_low_ir::copy_consensus_cont_idx_979_ir(
                end_pos as u64,
                off as u64,
                n as u64,
            ) as usize;
            at(idx)
        };
        let mut best_idx = 0usize;
        let mut bi = 1usize;
        while crate::generated_low_ir::copy_consensus_best_continue_979_ir(bi as u64, n_hits as u64)
        {
            if crate::generated_low_ir::copy_consensus_better_hit_979_ir(
                hits[bi].1 as u64,
                hits[best_idx].1 as u64,
            ) {
                best_idx = bi;
            }
            bi += 1;
        }
        let (best_end, best_m) = hits[best_idx];
        let mut max_agree = 0usize;
        let mut second_m = 0usize;
        if crate::generated_low_ir::curvek_idx_le_1007_ir(2, n_hits as u64) {
            let mut oi = 0usize;
            while crate::generated_low_ir::copy_consensus_agree_continue_979_ir(
                oi as u64,
                n_hits as u64,
            ) {
                if !crate::generated_low_ir::curvek_eq_u64_r2_ir(oi as u64, best_idx as u64) {
                    let (other_end, other_m) = hits[oi];
                    second_m = second_m.max(other_m);
                    let ag = (0..consensus_cap)
                        .take_while(|&k| cont(best_end, k) == cont(other_end, k))
                        .count();
                    max_agree = max_agree.max(ag);
                }
                oi += 1;
            }
        }
        let take_len = crate::generated_low_ir::copy_consensus_take_len_979_ir(
            n_hits as u64,
            best_m as u64,
            max_agree as u64,
            second_m as u64,
            single_cap as u64,
            consensus_cap as u64,
        ) as usize;
        if crate::generated_low_ir::curvek_is_zero_r2_ir(take_len as u64) {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(take_len);
        let mut i = 0usize;
        while crate::generated_low_ir::copy_consensus_emit_continue_979_ir(
            i as u64,
            take_len as u64,
            best_end as u64,
            n as u64,
        ) {
            let t = if crate::generated_low_ir::copy_consensus_is_direct_read_979_ir(
                i as u64,
                best_end as u64,
                n as u64,
            ) {
                at(best_end + i)
            } else {
                let reuse = crate::generated_low_ir::copy_consensus_cyclic_reuse_idx_979_ir(
                    i as u64,
                    best_end as u64,
                    n as u64,
                ) as usize;
                out[reuse]
            };
            out.push(t);
            i += 1;
        }
        out
    }

    /// Pure match-length-adaptive suffix burst width (`#841`, `#928`), delegated 1-to-1 to
    /// Lean 4 `LowRustIR` (`generated_low_ir::adaptive_suffix_burst_k_928_ir`).
    #[inline]
    pub const fn adaptive_burst_k(
        match_len: usize,
        min_match: usize,
        max_burst_k: usize,
        c_slots: usize,
        max_c: usize,
    ) -> usize {
        crate::generated_low_ir::adaptive_suffix_burst_k_928_ir(
            match_len as u64,
            min_match as u64,
            max_burst_k as u64,
            c_slots as u64,
            max_c as u64,
        ) as usize
    }

    /// Zero-allocation long-context N-gram suffix drafter (`[8, 6, 4]` full history + `3`-gram
    /// trailing `4096` + `2`-gram trailing `2048`; `#999`).
    ///
    /// All gram schedules, window lower bounds (`suffix_window_min_end_bounds_999`), reverse scan
    /// guards (`suffix_rev_end_in_bounds_999`), and cyclic output-reuse indices
    /// (`suffix_cyclic_out_idx_strictly_lt_999`) are generated from Lean 4 `LowRustIR`.
    pub fn draft_long_context(history: &[u32], next_tok: u32, max_k: usize) -> Vec<u32> {
        use crate::generated_low_ir::{
            draft_long_ctx_gram_999_ir, draft_long_ctx_win_999_ir, suffix_cyclic_out_idx_999_ir,
            suffix_emit_step_continue_999_ir, suffix_gram_loop_continue_999_ir,
            suffix_reuse_from_history_999_ir, suffix_rev_end_continue_999_ir,
            suffix_window_min_end_999_ir,
        };
        let n = history.len() + 1;
        if crate::generated_low_ir::curvek_is_zero_r2_ir(max_k as u64)
            || crate::generated_low_ir::curvek_idx_lt_1007_ir(n as u64, 5)
        {
            return Vec::new();
        }
        let at = |i: usize| {
            if crate::generated_low_ir::curvek_eq_u64_r2_ir((i + 1) as u64, n as u64) {
                next_tok
            } else {
                history[i]
            }
        };
        let mut g_idx = 0u64;
        while suffix_gram_loop_continue_999_ir(g_idx) {
            let gram = draft_long_ctx_gram_999_ir(g_idx) as usize;
            let win = draft_long_ctx_win_999_ir(g_idx);
            g_idx += 1;
            if crate::generated_low_ir::curvek_idx_le_1007_ir(n as u64, gram as u64) {
                continue;
            }
            let min_end = suffix_window_min_end_999_ir(n as u64, gram as u64, win) as usize;
            let mut end = n - 1;
            while suffix_rev_end_continue_999_ir(end as u64, min_end as u64) {
                if crate::generated_low_ir::suffix_ngram_match_verified_1114_ir(
                    (1..=gram).all(|j| at(end - j) == at(n - j)),
                    gram as u64,
                ) {
                    let mut out = Vec::with_capacity(max_k);
                    let mut i = 0usize;
                    while suffix_emit_step_continue_999_ir(i as u64, max_k as u64) {
                        let t = if suffix_reuse_from_history_999_ir(end as u64, i as u64, n as u64)
                        {
                            at(end + i)
                        } else {
                            let out_idx =
                                suffix_cyclic_out_idx_999_ir(end as u64, i as u64, n as u64)
                                    as usize;
                            out[out_idx]
                        };
                        out.push(t);
                        i += 1;
                    }
                    return out;
                }
                if crate::generated_low_ir::curvek_eq_u64_r2_ir(end as u64, min_end as u64) {
                    break;
                }
                end -= 1;
            }
        }
        Vec::new()
    }
}

/// Per-slot stateful O(1) source cursor for Qwen4 Solo & Multi-Slot speculative copy (`#912`,
/// clean-room distillation of `jesdga95/basalt#2682`, MIT License).
///
/// Tracks `(src_pos, match_len, anchored_n)` where `anchored_n = history.len() + 1` at the round
/// the cursor was anchored/advanced. On the next round, verifies in `O(delta)` (`delta <= 16`)
/// that all newly committed tokens match `history[src_pos .. src_pos + delta]` verbatim; if so,
/// continues drafting directly from `history[src_pos + delta..]` in `O(1)` without scanning
/// history or jumping to later duplicate n-grams, even when `src_pos` lies > 32K tokens back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4SlotSuffixCursor {
    pub src_pos: usize,
    pub match_len: usize,
    pub anchored_n: usize,
}

/// Fixed-capacity (`Q4_SUFFIX_BANK_SLOTS_SSOT = 32`) stateful suffix cursor bank for
/// `Qwen4GpuEngine` (`#912`, `#928` Lean SSOT + `LowRustIR` guarded).
#[derive(Clone, Debug)]
pub struct Q4SlotSuffixBank {
    pub enabled: bool,
    slots: [Option<Q4SlotSuffixCursor>; crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT],
}

impl Default for Q4SlotSuffixBank {
    fn default() -> Self {
        Self::new()
    }
}

impl Q4SlotSuffixBank {
    pub const fn new() -> Self {
        Self {
            enabled: true,
            slots: [None; crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT],
        }
    }

    #[inline]
    pub fn clear_slot(&mut self, slot: usize) {
        if slot < crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT {
            self.slots[slot] = None;
        }
    }

    #[inline]
    pub fn clear_all(&mut self) {
        self.slots = [None; crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT];
    }

    #[inline]
    pub fn swap_with_slot0(&mut self, slot: usize) {
        if slot > 0 && slot < crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT {
            self.slots.swap(0, slot);
        }
    }

    #[inline]
    pub fn get(&self, slot: usize) -> Option<Q4SlotSuffixCursor> {
        if crate::generated_low_ir::curvek_idx_lt_1007_ir(
            slot as u64,
            crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT as u64,
        ) {
            self.slots[slot]
        } else {
            None
        }
    }

    #[inline]
    pub fn arm(&mut self, slot: usize, src_pos: usize, match_len: usize, anchored_n: usize) {
        if !crate::generated_low_ir::q4_suffix_arm_valid_928_ir(
            self.enabled,
            slot as u64,
            src_pos as u64,
            anchored_n as u64,
        ) {
            return;
        }
        self.slots[slot] = Some(Q4SlotSuffixCursor {
            src_pos,
            match_len: match_len.min(crate::generated_spec::Q4_SUFFIX_MATCH_LEN_CAP_SSOT),
            anchored_n,
        });
    }

    /// Pure read-only O(1) continuation peek (`#912`, `#928` Lean `LowRustIR` bounds-guarded):
    /// returns `Some((new_src_pos, new_match_len, draft_tokens))` iff the stored cursor for `slot`
    /// passes `q4_suffix_peek_bounds_928_ir` and matches every newly committed token since `anchored_n`.
    pub fn peek_continuation(
        &self,
        slot: usize,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Option<(usize, usize, Vec<u32>)> {
        if !self.enabled || max_k == 0 || slot >= crate::generated_spec::Q4_SUFFIX_BANK_SLOTS_SSOT {
            return None;
        }
        let c = self.slots[slot]?;
        let packed = crate::generated_low_ir::q4_suffix_peek_bounds_928_ir(
            self.enabled,
            slot as u64,
            c.src_pos as u64,
            c.match_len as u64,
            c.anchored_n as u64,
            history.len() as u64,
            max_k as u64,
        );
        if !crate::generated_low_ir::q4_suffix_peek_is_valid_r2_ir(packed) {
            return None;
        }
        let take = crate::generated_low_ir::q4_suffix_peek_take_r2_ir(packed) as usize;
        let delta = crate::generated_low_ir::q4_suffix_peek_delta_r2_ir(packed) as usize;
        let new_m = crate::generated_low_ir::q4_suffix_peek_new_m_r2_ir(packed) as usize;
        let n = history.len() + 1;
        let new_src = c.src_pos + delta;
        // Verify all `delta` newly committed tokens match `history[c.src_pos .. new_src]`.
        let at = |i: usize| {
            if crate::generated_low_ir::curvek_eq_u64_r2_ir((i + 1) as u64, n as u64) {
                cur_tok
            } else {
                history[i]
            }
        };
        let mut j = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(j as u64, delta as u64) {
            if !crate::generated_low_ir::curvek_eq_u64_r2_ir(
                at(c.anchored_n + j) as u64,
                history[c.src_pos + j] as u64,
            ) {
                return None;
            }
            j += 1;
        }
        Some((new_src, new_m, history[new_src..new_src + take].to_vec()))
    }
}

/// FORESPARK (`Issue #715`, `ashhart/TensorFold#7468` clean-room design):
/// Zero-floor, CUDA-Graph bucket-aware joint per-slot draft-length allocator for continuous
/// multi-slot batches (`C = 1..64`).
#[derive(Clone, Debug)]
pub struct ForesparkConfig {
    /// Minimum position-1 survival `P_hat_s(>= 1)` required to consider drafting on slot `s`.
    /// Slots below this threshold receive zero-floor `k_s = 0` (draft skip).
    pub min_first_survival: f64,
    /// Maximum per-slot draft length (`<= CURVEK_MAX_K`).
    pub max_per_slot_k: usize,
    /// Discrete CUDA Graph verify row buckets (ascending).
    pub buckets: &'static [usize],
    /// Weight on continuous MoE routing row cost (`0.65`).
    pub continuous_weight: f64,
    /// Weight on discrete CUDA Graph bucket transition cost (`0.35`).
    pub bucket_weight: f64,
    /// Fixed per-step draft/launch overhead in ms.
    pub fixed_overhead_ms: f64,
}

pub const FORESPARK_DEFAULT_BUCKETS: &[usize] =
    crate::generated_spec::FORESPARK_DEFAULT_BUCKETS_SSOT;

impl Default for ForesparkConfig {
    fn default() -> Self {
        Self {
            min_first_survival: 0.15,
            max_per_slot_k: crate::generated_low_ir::forespark_default_max_k_1007_ir() as usize,
            buckets: crate::generated_spec::FORESPARK_DEFAULT_BUCKETS_SSOT,
            continuous_weight: 0.65,
            bucket_weight: 0.35,
            fixed_overhead_ms: 0.68,
        }
    }
}

/// Output of [`ForesparkAllocator::allocate`].
#[derive(Clone, Debug, PartialEq)]
pub struct ForesparkAllocation {
    /// Per-slot draft lengths `k_s ∈ 0..=max_per_slot_k` (`0` = zero-floor draft skip).
    pub per_slot_k: Vec<usize>,
    /// Total verify rows `R = C + sum_s k_s`.
    pub total_rows: usize,
    /// Selected CUDA Graph bucket `>= total_rows`.
    pub bucket_rows: usize,
    /// Expected emitted tokens `C + sum_s sum_{j=1..k_s} P_hat_s(>= j)`.
    pub expected_tokens: f64,
    /// Maximized throughput `expected_tokens / (T_eff(R) + T_fixed)`.
    pub throughput_tok_per_ms: f64,
}

pub struct ForesparkAllocator;

impl ForesparkAllocator {
    #[inline]
    pub fn next_bucket(rows: usize, buckets: &[usize]) -> usize {
        let mut bi = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(bi as u64, buckets.len() as u64) {
            let b = buckets[bi];
            if crate::generated_low_ir::forespark_bucket_covers_1007_ir(b as u64, rows as u64) {
                return b;
            }
            bi += 1;
        }
        rows
    }

    /// Jointly allocates heterogeneous per-slot draft lengths `k_s ∈ 0..=max_per_slot_k` across
    /// `slot_curves` (`C = slot_curves.len()`), maximizing:
    /// `Throughput(m) = (C + sum_{(s, j) ∈ S_m} P_hat_s(>= j)) / (T_eff(C + m) + T_fixed)`
    /// where `T_eff(r) = 0.65 * T_rows(r) + 0.35 * T_rows(bucket(r))`.
    ///
    /// Deterministic tie-breaking ensures bit-exact reproducibility; `C = 1` reduces identically
    /// to single-slot throughput curve optimization (`0-ULP` invariant).
    pub fn allocate(
        slot_curves: &[CurveKSlotCurve],
        row_cost_ms: impl Fn(usize) -> f64,
        cfg: &ForesparkConfig,
    ) -> ForesparkAllocation {
        let c = slot_curves.len();
        if !crate::generated_low_ir::curvek_idx_lt_1007_ir(0, c as u64) {
            return ForesparkAllocation {
                per_slot_k: Vec::new(),
                total_rows: 0,
                bucket_rows: 0,
                expected_tokens: 0.0,
                throughput_tok_per_ms: 0.0,
            };
        }
        let max_k =
            crate::generated_low_ir::curvek_clamp_k_1007_ir(cfg.max_per_slot_k as u64) as usize;
        let mut cands: Vec<(usize, usize, f64)> = Vec::with_capacity(c * max_k);
        let mut s = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(s as u64, c as u64) {
            let curve = &slot_curves[s];
            if !crate::generated_low_ir::curvek_idx_lt_1007_ir(0, max_k as u64)
                || curve.survival[0] < cfg.min_first_survival
            {
                // Zero-floor: slot stays at k_s = 0 (draft skip).
                s += 1;
                continue;
            }
            let mut j = 1usize;
            while crate::generated_low_ir::curvek_idx_le_1007_ir(j as u64, max_k as u64) {
                let p = curve.survival[j - 1].clamp(0.0, 1.0);
                cands.push((s, j, p));
                j += 1;
            }
            s += 1;
        }
        // Deterministic descending sort by marginal survival probability, then slot asc, depth asc.
        cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });

        let eval_t_eff = |rows: usize| -> (usize, f64) {
            let b = Self::next_bucket(rows, cfg.buckets);
            let t_rows = row_cost_ms(rows).max(1e-6);
            let t_buck = row_cost_ms(b).max(1e-6);
            let t_eff = cfg.continuous_weight * t_rows + cfg.bucket_weight * t_buck;
            (b, t_eff + cfg.fixed_overhead_ms.max(0.0))
        };

        let mut best_m = 0usize;
        let mut best_exp = c as f64;
        let (mut best_bucket, t0) = eval_t_eff(c);
        let mut best_tp = best_exp / t0;

        let f64_ord = |x: f64| -> u64 {
            let b = (x + 0.0).to_bits();
            b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
        };
        let tp_tie_eps = 1e-12_f64;
        let mut cum_exp = c as f64;
        let mut idx = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(idx as u64, cands.len() as u64) {
            let (_, _, p) = cands[idx];
            cum_exp += p;
            let m = idx + 1;
            let rows = c + m;
            let (b, t_tot) = eval_t_eff(rows);
            let tp = cum_exp / t_tot;
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(
                f64_ord(tp),
                f64_ord(best_tp + tp_tie_eps),
            ) {
                best_tp = tp;
                best_m = m;
                best_exp = cum_exp;
                best_bucket = b;
            }
            idx += 1;
        }

        let mut per_slot_k = vec![0usize; c];
        let mut mi = 0usize;
        while crate::generated_low_ir::curvek_idx_lt_1007_ir(mi as u64, best_m as u64) {
            per_slot_k[cands[mi].0] += 1;
            mi += 1;
        }
        let total_rows = c + best_m;
        debug_assert_eq!(total_rows, c + per_slot_k.iter().sum::<usize>());

        ForesparkAllocation {
            per_slot_k,
            total_rows,
            bucket_rows: best_bucket,
            expected_tokens: best_exp,
            throughput_tok_per_ms: best_tp,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curvek_selects_max_bucket_on_code_and_zero_on_prose_then_recovers() {
        let mut ctrl = CurveKController::for_qwen4_dflash2(1, false);
        // Structured code (`6/7` accepted) -> `k* = 7`
        for _ in 0..8 {
            let k = ctrl.recommend_slot_k(0, 7);
            assert!(ctrl.valid_buckets(7).contains(&k));
            ctrl.observe_slot(0, k, k.saturating_sub(1));
        }
        assert_eq!(ctrl.recommend_slot_k(0, 7), 7);

        // Transition to creative prose (`0/k` accepted) -> drops to `k* = 0`
        for _ in 0..16 {
            let k = ctrl.recommend_slot_k(0, 7);
            assert!(ctrl.valid_buckets(7).contains(&k));
            if k > 0 {
                ctrl.observe_slot(0, k, 0);
            }
        }
        assert_eq!(ctrl.recommend_slot_k(0, 7), 0);

        // Periodic probe fires within `probe_interval` steps and full acceptance recovers `k* = 7`
        let mut probed_k = 0;
        for _ in 0..15 {
            let k = ctrl.recommend_slot_k(0, 7);
            if k > 0 {
                probed_k = k;
                ctrl.observe_slot(0, k, k);
                break;
            }
        }
        assert!(probed_k >= 2, "expected periodic probe, got {probed_k}");
        for _ in 0..6 {
            let k = ctrl.recommend_slot_k(0, 7);
            ctrl.observe_slot(0, k, k);
        }
        assert_eq!(ctrl.recommend_slot_k(0, 7), 7);
    }

    #[test]
    fn curvek_mixed_batch_adapts_between_solo_and_high_concurrency() {
        let mut ctrl = CurveKController::for_mtp(16, 128, 1.4, false);
        // 4-slot mixed batch: 2 code slots (`acc = k`), 1 conversation (`acc = 2`), 1 prose (`acc = 0`)
        for _ in 0..12 {
            ctrl.observe_slot(0, 8, 7);
            ctrl.observe_slot(1, 8, 6);
            ctrl.observe_slot(2, 8, 2);
            ctrl.observe_slot(3, 8, 0);
        }
        let k_c4 = ctrl.recommend_k(&[0, 1, 2, 3], 8);
        assert!(
            ctrl.valid_buckets(8).contains(&k_c4) && (1..=4).contains(&k_c4),
            "expected intermediate k* in {{1,2,4}} for mixed C=4, got {k_c4}"
        );

        // At C=16 with mostly low-acceptance slots, CurveK throttles down to `<= k_c4`
        for s in 4..16 {
            for _ in 0..10 {
                ctrl.observe_slot(s, 8, 0);
            }
        }
        let all16: Vec<usize> = (0..16).collect();
        let k_c16 = ctrl.recommend_k(&all16, 8);
        assert!(
            ctrl.valid_buckets(8).contains(&k_c16) && k_c16 <= k_c4,
            "expected k_c16 ({k_c16}) <= k_c4 ({k_c4})"
        );
    }

    #[test]
    fn curvek_spilled_profile_is_at_most_resident_k() {
        let mut res = CurveKController::for_qwen4_dflash2(2, false);
        let mut sp = CurveKController::for_qwen4_dflash2(2, true);
        for _ in 0..10 {
            res.observe_slot(0, 7, 2);
            res.observe_slot(1, 7, 1);
            sp.observe_slot(0, 7, 2);
            sp.observe_slot(1, 7, 1);
        }
        let k_res = res.recommend_k(&[0, 1], 7);
        let k_sp = sp.recommend_k(&[0, 1], 7);
        assert!(
            k_sp <= k_res,
            "expected spilled k* ({k_sp}) <= resident k* ({k_res})"
        );
    }

    #[test]
    fn copy_consensus_truncates_at_variable_slot_and_extends_on_invariant_span() {
        // Two earlier structured records sharing a 4-token key `[10, 11, 12, 13]` followed by
        // 4 invariant delimiter tokens `[20, 21, 22, 23]` and a changing ID (`91` vs `92`).
        let mut h = Vec::new();
        h.extend_from_slice(&[10, 11, 12, 13, 20, 21, 22, 23, 91, 30, 31]);
        h.extend_from_slice(&[10, 11, 12, 13, 20, 21, 22, 23, 92, 30, 31]);
        h.extend_from_slice(&[10, 11, 12]);
        assert_eq!(
            SuffixDrafter::copy_consensus(&h, 13, 4, 5, 15),
            vec![20, 21, 22, 23]
        );

        // Immediate variable slot (`0` consensus continuation) returns empty so neural drafter runs.
        let h_var = [1, 2, 3, 4, 81, 9, 1, 2, 3, 4, 82, 9, 1, 2, 3];
        assert!(SuffixDrafter::copy_consensus(&h_var, 4, 4, 5, 15).is_empty());

        // Long `>= 10`-token invariant span unlocks up to `consensus_cap`.
        let span = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51];
        let mut h_long = Vec::new();
        h_long.extend_from_slice(&[1, 2, 3, 4]);
        h_long.extend_from_slice(&span);
        h_long.push(71);
        h_long.extend_from_slice(&[1, 2, 3, 4]);
        h_long.extend_from_slice(&span);
        h_long.push(72);
        h_long.extend_from_slice(&[1, 2, 3]);
        assert_eq!(SuffixDrafter::copy_consensus(&h_long, 4, 4, 5, 15), span);
    }

    /// Pure reference oracle mirroring the Lean 4 specification (`SpecVerify.lean`, `#979`)
    /// with configurable `max_hits` and `cyclic_shift` (0 = exact oracle; ±1 = planted mutant).
    fn lean_copy_consensus_oracle_979(
        history: &[u32],
        next_tok: u32,
        min_match: usize,
        single_cap: usize,
        consensus_cap: usize,
        max_hits: usize,
        cyclic_shift: isize,
    ) -> Vec<u32> {
        let n = history.len() + 1;
        if min_match == 0 || consensus_cap == 0 || n <= min_match {
            return Vec::new();
        }
        let at = |i: usize| if i + 1 == n { next_tok } else { history[i] };
        let min_end = if min_match >= 10 {
            min_match
        } else {
            min_match.max((n - 1).saturating_sub(8192))
        };
        let mut hits: Vec<(usize, usize)> = Vec::new();
        for end in (min_end..n).rev() {
            if hits.len() >= max_hits {
                break;
            }
            if crate::generated_low_ir::suffix_ngram_match_verified_1114_ir(
                (1..=min_match).all(|j| at(end - j) == at(n - j)),
                min_match as u64,
            ) {
                let mut m = min_match;
                while m < 32 && m < end && m < n && at(end - m - 1) == at(n - m - 1) {
                    m += 1;
                }
                hits.push((end, m));
            }
        }
        if hits.is_empty() {
            return Vec::new();
        }
        let cont = |end: usize, off: usize| at(end + (off % (n - end)));
        let mut best_idx = 0usize;
        for i in 1..hits.len() {
            if hits[i].1 > hits[best_idx].1 {
                best_idx = i;
            }
        }
        let (best_end, best_m) = hits[best_idx];
        let take_len = if hits.len() == 1 {
            if best_m >= 10 {
                single_cap
            } else if best_m >= 7 {
                single_cap.min(5)
            } else {
                0
            }
        } else {
            let mut max_agree = 0usize;
            let mut second_m = 0usize;
            for (i, &(oe, om)) in hits.iter().enumerate() {
                if i == best_idx {
                    continue;
                }
                second_m = second_m.max(om);
                let ag = (0..consensus_cap)
                    .take_while(|&k| cont(best_end, k) == cont(oe, k))
                    .count();
                max_agree = max_agree.max(ag);
            }
            if max_agree >= 10 {
                max_agree.min(consensus_cap)
            } else if max_agree >= 3 {
                max_agree.min(single_cap.max(7))
            } else if best_m >= second_m.saturating_add(2) && best_m >= 8 {
                single_cap.min(5)
            } else {
                0
            }
        };
        let mut out = Vec::with_capacity(take_len);
        for i in 0..take_len {
            let t = if i < n - best_end {
                at(best_end + i)
            } else {
                let base = (i - (n - best_end)) as isize + cyclic_shift;
                if base < 0 || (base as usize) >= out.len() {
                    u32::MAX
                } else {
                    out[base as usize]
                }
            };
            out.push(t);
        }
        out
    }

    #[test]
    fn copy_consensus_lean_oracle_parity_and_mutants_979() {
        // 1. 0 candidates, cap=0, min_match=0
        let h0 = [1, 2, 3, 4, 5, 6];
        for (mm, sc, cc) in [(4, 5, 15), (0, 5, 15), (4, 5, 0), (4, 0, 15)] {
            assert_eq!(
                SuffixDrafter::copy_consensus(&h0, 7, mm, sc, cc),
                lean_copy_consensus_oracle_979(&h0, 7, mm, sc, cc, 6, 0)
            );
        }

        // 2. 1 candidate (best_m = 6 -> empty, best_m = 7 -> min(single_cap, 5), best_m = 10 -> single_cap)
        let h1_short = [1, 2, 3, 4, 5, 6, 99, 1, 2, 3, 4, 5];
        assert_eq!(
            SuffixDrafter::copy_consensus(&h1_short, 6, 4, 8, 15),
            lean_copy_consensus_oracle_979(&h1_short, 6, 4, 8, 15, 6, 0)
        );
        let h1_mid = [
            1, 2, 3, 4, 5, 6, 7, 91, 92, 93, 94, 95, 96, 1, 2, 3, 4, 5, 6,
        ];
        assert_eq!(
            SuffixDrafter::copy_consensus(&h1_mid, 7, 4, 8, 15),
            vec![91, 92, 93, 94, 95]
        );
        let h1_long = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 51, 52, 53, 54, 55, 56, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        ];
        assert_eq!(
            SuffixDrafter::copy_consensus(&h1_long, 10, 4, 7, 15),
            vec![50, 51, 52, 53, 54, 55, 56]
        );

        // 3. Longest-match tie-break: two equal-length matches -> most recent (`best_idx = 0`) wins!
        let mut h_tie = Vec::new();
        h_tie.extend_from_slice(&[88, 1, 2, 3, 4, 101, 102, 103, 900]);
        h_tie.extend_from_slice(&[77, 1, 2, 3, 4, 101, 102, 103, 901]);
        h_tie.extend_from_slice(&[66, 1, 2, 3]);
        assert_eq!(
            SuffixDrafter::copy_consensus(&h_tie, 4, 4, 5, 15),
            vec![101, 102, 103]
        );
        assert_eq!(
            SuffixDrafter::copy_consensus(&h_tie, 4, 4, 5, 15),
            lean_copy_consensus_oracle_979(&h_tie, 4, 4, 5, 15, 6, 0)
        );

        // 4. Period-1 cyclic reuse (`best_end = n - 1`, `span = 1`): repeating single token `7`
        let h_per1 = vec![7u32; 12];
        let got_per1 = SuffixDrafter::copy_consensus(&h_per1, 7, 4, 5, 12);
        assert_eq!(got_per1, vec![7u32; 12]);
        assert_eq!(
            got_per1,
            lean_copy_consensus_oracle_979(&h_per1, 7, 4, 5, 12, 6, 0)
        );

        // 5. Multi-token cyclic reuse (span = 3, `[10, 20, 30]` repeating past history end)
        // AND planted-fault kill for cyclic reuse index ±1 shift!
        let mut h_cyc = Vec::new();
        for _ in 0..4 {
            h_cyc.extend_from_slice(&[10, 20, 30]);
        }
        h_cyc.extend_from_slice(&[10, 20]); // next_tok = 30 -> ends with [10,20,30], best_end = n-3
        let got_cyc = SuffixDrafter::copy_consensus(&h_cyc, 30, 4, 5, 12);
        let oracle_cyc = lean_copy_consensus_oracle_979(&h_cyc, 30, 4, 5, 12, 6, 0);
        assert_eq!(got_cyc, oracle_cyc);
        assert_eq!(
            got_cyc,
            vec![10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30]
        );
        // Kill cyclic index -1 and +1 mutants!
        assert_ne!(
            got_cyc,
            lean_copy_consensus_oracle_979(&h_cyc, 30, 4, 5, 12, 6, -1),
            "cyclic reuse -1 mutant must be killed"
        );
        assert_ne!(
            got_cyc,
            lean_copy_consensus_oracle_979(&h_cyc, 30, 4, 5, 12, 6, 1),
            "cyclic reuse +1 mutant must be killed"
        );

        // 6. 6 vs 7 candidates: oldest (7th) candidate has a longer match (m=10) & longer agreement,
        // while the 6 latest candidates have m=4 and agree on 3 tokens `[50, 51, 52]`.
        // Exact cap=6 ignores the 7th; cap=7 (mutant) picks the 7th; cap=5 (mutant) loses 6th!
        let mut h_7 = Vec::new();
        // 7th (oldest) candidate: matches 10 tokens `[100..109]` + 12-token continuation `[60..71]`
        h_7.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        h_7.extend_from_slice(&[60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71]);
        // 6th candidate (6th most recent): agrees with 5th..1st on 5 tokens `[50,51,52,53,54]`
        h_7.extend_from_slice(&[200, 106, 107, 108, 109, 50, 51, 52, 53, 54, 801]);
        // 5th..1st candidates (5 most recent): only agree on 3 tokens `[50,51,52]` with each other,
        // except 1st & 6th agree on 5 tokens `[50,51,52,53,54]`!
        for k in 0..4u32 {
            h_7.extend_from_slice(&[201 + k, 106, 107, 108, 109, 50, 51, 52, 900 + k, 999]);
        }
        // 1st (most recent) candidate: matches `[50, 51, 52, 53, 54]` with 6th candidate!
        h_7.extend_from_slice(&[210, 106, 107, 108, 109, 50, 51, 52, 53, 54, 802]);
        // Query tail matching `[100..109]` (next_tok = 109)
        h_7.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 108]);
        let got_7 = SuffixDrafter::copy_consensus(&h_7, 109, 4, 5, 15);
        let oracle_6 = lean_copy_consensus_oracle_979(&h_7, 109, 4, 5, 15, 6, 0);
        assert_eq!(got_7, oracle_6);
        assert_eq!(got_7, vec![50, 51, 52, 53, 54]);
        // Kill max_hits = 5 (-1 mutant) and max_hits = 7 (+1 mutant)!
        assert_ne!(
            got_7,
            lean_copy_consensus_oracle_979(&h_7, 109, 4, 5, 15, 5, 0),
            "6-hit cap -1 mutant (cap=5) must be killed"
        );
        assert_ne!(
            got_7,
            lean_copy_consensus_oracle_979(&h_7, 109, 4, 5, 15, 7, 0),
            "6-hit cap +1 mutant (cap=7) must be killed"
        );
    }

    #[test]
    fn taps_pruner_preserves_prefix_closure_and_discrete_graph_buckets() {
        let cost = CurveKCostModel::qwen4_dflash2(false);
        let cands = [
            TapsCandidateNode {
                parent: None,
                cond_prob: 1.0,
                token: 10,
            },
            TapsCandidateNode {
                parent: Some(0),
                cond_prob: 0.85,
                token: 20,
            },
            TapsCandidateNode {
                parent: Some(1),
                cond_prob: 0.80,
                token: 30,
            },
            TapsCandidateNode {
                parent: Some(2),
                cond_prob: 0.75,
                token: 40,
            },
            TapsCandidateNode {
                parent: Some(0),
                cond_prob: 0.10,
                token: 99,
            },
            TapsCandidateNode {
                parent: Some(4),
                cond_prob: 0.90,
                token: 77,
            },
        ];
        for &max_b in &[4usize, 6, 16] {
            let dec = cost.taps_prune_prefix_tree(&cands, 1, max_b, TAPS_GRAPH_BUCKETS_C1);
            assert!(TAPS_GRAPH_BUCKETS_C1.contains(&dec.budget_bucket));
            assert!(dec.budget_bucket <= max_b);
            assert!(dec.selected_indices.len() <= dec.budget_bucket);
            assert_eq!(dec.selected_indices[0], 0);
            // Prefix closure: every selected node's parent must also be selected.
            for &idx in &dec.selected_indices {
                if let Some(p) = cands[idx].parent {
                    assert!(
                        dec.selected_indices.contains(&p),
                        "parent {p} missing for {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn forespark_zero_floor_and_bucket_aware_mixed_batch_715() {
        // Mixed C=4 batch: 2 high-confidence code-edit slots + 2 low-confidence prose slots.
        let mut code_curve = CurveKSlotCurve::new();
        for _ in 0..16 {
            code_curve.observe(7, 7, 0.35);
        }
        let mut prose_curve = CurveKSlotCurve::new();
        for _ in 0..16 {
            prose_curve.observe(4, 0, 0.45);
        }
        assert!(prose_curve.survival[0] < 0.15);

        let curves = [
            code_curve.clone(),
            prose_curve.clone(),
            code_curve,
            prose_curve,
        ];
        let row_cost = |r: usize| 3.2 + 0.08 * (r as f64);
        let cfg = ForesparkConfig::default();
        let alloc = ForesparkAllocator::allocate(&curves, row_cost, &cfg);

        // Zero-floor skips the 2 low-confidence prose slots while giving code slots long drafts.
        assert_eq!(alloc.per_slot_k[1], 0);
        assert_eq!(alloc.per_slot_k[3], 0);
        assert!(
            alloc.per_slot_k[0] >= 4,
            "code slot 0 got k={}",
            alloc.per_slot_k[0]
        );
        assert!(
            alloc.per_slot_k[2] >= 4,
            "code slot 2 got k={}",
            alloc.per_slot_k[2]
        );
        assert_eq!(alloc.total_rows, 4 + alloc.per_slot_k.iter().sum::<usize>());
        assert!(alloc.bucket_rows >= alloc.total_rows);
    }

    #[test]
    fn q4_slot_suffix_bank_swap_and_clear_slot0_preserves_peer_962() {
        let mut bank = Q4SlotSuffixBank::new();
        bank.arm(0, 10, 12, 40);
        bank.arm(5, 22, 16, 80);

        // Simulate `prefill_slot(5)` / `reset_slot(5)`:
        // swap slot 5 into index 0 -> clear index 0 -> swap back.
        bank.swap_with_slot0(5);
        bank.clear_slot(0);
        bank.swap_with_slot0(5);

        assert!(bank.get(5).is_none(), "slot 5 must be cleared after reset");
        let c0 = bank.get(0).expect("slot 0 cursor must remain intact");
        assert_eq!((c0.src_pos, c0.match_len, c0.anchored_n), (10, 12, 40));
    }

    #[test]
    fn copy_run_lean_ssot_cyclic_and_mutants_999() {
        use crate::generated_low_ir::{
            suffix_cyclic_out_idx_999_ir, suffix_reuse_from_history_999_ir,
            suffix_window_min_end_999_ir,
        };

        // Period-1 cyclic wraparound: history = [7, 7], next = 7 => match at end=2 (n=3),
        // n - end = 1 => every continuation token wraps out[i - 1] = 7.
        assert_eq!(SuffixDrafter::copy_run(&[7, 7], 7, 2, 6), vec![7; 6]);

        // Period-2 cyclic wraparound: history = [10, 20, 10], next = 20 => n=4, match at end=2,
        // n - end = 2 => continues [10, 20, 10, 20, 10, 20].
        assert_eq!(
            SuffixDrafter::copy_run(&[10, 20, 10], 20, 2, 6),
            vec![10, 20, 10, 20, 10, 20]
        );

        // Full-history match beyond 2048 tokens (Issue #999 reproduction):
        // L=2050 and L=2051 both find [1, 2] at index 0 -> returns [3, 8, 8].
        for &len in &[2050usize, 2051usize] {
            let mut h = vec![8u32; len];
            h[0] = 1;
            h[1] = 2;
            h[2] = 3;
            h[len - 1] = 1;
            assert_eq!(SuffixDrafter::copy_run(&h, 2, 2, 3), vec![3, 8, 8]);
        }

        // Mutant-killing check: shifting cyclic reuse index by ±1 breaks period-2 sequence!
        let end = 2u64;
        let n = 4u64;
        assert!(suffix_reuse_from_history_999_ir(end, 1, n));
        assert!(!suffix_reuse_from_history_999_ir(end, 2, n));
        assert_eq!(suffix_cyclic_out_idx_999_ir(end, 2, n), 0);
        assert_eq!(suffix_cyclic_out_idx_999_ir(end, 3, n), 1);
        assert_ne!(suffix_cyclic_out_idx_999_ir(end, 3, n), 0); // -1 mutant killed
        assert_ne!(suffix_cyclic_out_idx_999_ir(end, 3, n), 2); // +1 mutant killed
        assert_eq!(suffix_window_min_end_999_ir(4, 2, u64::MAX), 2);
    }

    #[test]
    fn draft_long_context_lean_ssot_window_cyclic_and_mutants_999() {
        use crate::generated_low_ir::{
            draft_long_ctx_gram_999_ir, draft_long_ctx_win_999_ir, suffix_window_min_end_999_ir,
        };

        // 1. Exact 2-gram trailing-2048 window boundary from Issue #999:
        //    L=2050 (n=2051): min_end = max(2, 2050 - 2048) = 2 -> matches [1,2] -> [3,8,8].
        //    L=2051 (n=2052): min_end = max(2, 2051 - 2048) = 3 -> [1,2] out of window -> [].
        let mut h_in = vec![8u32; 2050];
        h_in[0] = 1;
        h_in[1] = 2;
        h_in[2] = 3;
        h_in[2049] = 1;
        assert_eq!(
            SuffixDrafter::draft_long_context(&h_in, 2, 3),
            vec![3, 8, 8]
        );
        let mut h_out = vec![8u32; 2051];
        h_out[0] = 1;
        h_out[1] = 2;
        h_out[2] = 3;
        h_out[2050] = 1;
        assert_eq!(
            SuffixDrafter::draft_long_context(&h_out, 2, 3),
            Vec::<u32>::new()
        );

        // 2. Exact 3-gram trailing-4096 window boundary:
        //    L=4099 (n=4100): min_end = max(3, 4099 - 4096) = 3 -> matches [1,2,3] -> [4,9,9].
        //    L=4100 (n=4101): min_end = max(3, 4100 - 4096) = 4 -> [1,2,3] out of window -> [].
        let mut h3_in = vec![9u32; 4099];
        h3_in[0] = 1;
        h3_in[1] = 2;
        h3_in[2] = 3;
        h3_in[3] = 4;
        h3_in[4097] = 1;
        h3_in[4098] = 2;
        assert_eq!(
            SuffixDrafter::draft_long_context(&h3_in, 3, 3),
            vec![4, 9, 9]
        );
        let mut h3_out = vec![9u32; 4100];
        h3_out[0] = 1;
        h3_out[1] = 2;
        h3_out[2] = 3;
        h3_out[3] = 4;
        h3_out[4098] = 1;
        h3_out[4099] = 2;
        assert_eq!(
            SuffixDrafter::draft_long_context(&h3_out, 3, 3),
            Vec::<u32>::new()
        );

        // 3. Period-1 and period-2 cyclic wraparound inside `draft_long_context` (n >= 5)
        assert_eq!(
            SuffixDrafter::draft_long_context(&[5, 5, 5, 5], 5, 5),
            vec![5; 5]
        );
        assert_eq!(
            SuffixDrafter::draft_long_context(&[99, 10, 20, 10], 20, 6),
            vec![10, 20, 10, 20, 10, 20]
        );

        // 4. Mutant-killing schedule & min_end boundary assertions
        assert_eq!(draft_long_ctx_gram_999_ir(3), 3);
        assert_eq!(draft_long_ctx_win_999_ir(3), 4096);
        assert_eq!(draft_long_ctx_gram_999_ir(4), 2);
        assert_eq!(draft_long_ctx_win_999_ir(4), 2048);
        assert_eq!(suffix_window_min_end_999_ir(2051, 2, 2048), 2);
        assert_eq!(suffix_window_min_end_999_ir(2052, 2, 2048), 3);
        assert_ne!(suffix_window_min_end_999_ir(2051, 2, 2048), 3); // +1 min_end mutant killed
        assert_ne!(suffix_window_min_end_999_ir(2052, 2, 2048), 2); // -1 min_end mutant killed
    }
}
