//! Issue #321 Track 1: Temperature-Sampling Probabilistic MTP Drafting & Exact Leviathan
//! Rejection Verification.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/SpecVerify.lean`:
//! - `leviathan_pointwise_identity`
//! - `leviathan_reject_mass_eq_residual_mass`
//! - `leviathan_marginal_eq_target`
//!
//! Attribution: clean-room distillation of probabilistic MTP drafting and rejection verification
//! credited to fngine (<https://github.com/satellitedown/fngine>, Apache-2.0 License, commit
//! `eb18deb`). No code was copied. See `CREDITS.md`.

/// Sampling parameters for speculative decode (`temperature <= 0.0` = `0-ULP` Greedy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    #[inline]
    pub fn is_greedy(&self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 0.0
    }
}

/// Counter-based deterministic SplitMix64 uniform RNG in `(0, 1)`.
///
/// Keyed exclusively by `(seed, step, subkey)` so draft/verify randomness is 100% reproducible
/// and strictly independent of wall-clock timing or adaptive policy state.
#[inline]
pub fn counter_uniform_f64(seed: u64, step: u64, subkey: u64) -> f64 {
    let mut z = seed
        .wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(subkey.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map top 53 bits into open interval (0, 1) so `u * q(d) < p(d)` never hits exact 0.0 edge.
    let mantissa = (z >> 11) | 1;
    (mantissa as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Computes the exact temperature-scaled, `top_k` & `top_p` truncated probability distribution
/// over `logits`, returned as normalized `(token_id, prob)` pairs sorted by descending probability.
///
/// When `cfg.is_greedy()`, returns `[(argmax_id, 1.0)]`.
pub fn truncated_distribution(logits: &[f32], cfg: SamplingConfig) -> Vec<(u32, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    if cfg.is_greedy() {
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i as u32;
            }
        }
        return vec![(best_id, 1.0)];
    }

    let inv_t = 1.0 / (cfg.temperature as f64);
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }

    // Fast path for large vocabularies (e.g. 248,320): filter out negligible tail logits
    // (`(l - max_l) / T < -20.0` has relative weight `< 2e-9`), then apply exact `top_k` & `top_p`.
    let cutoff = max_l - 20.0 * cfg.temperature;
    let mut cands: Vec<(u32, f64)> = Vec::with_capacity(256);
    for (i, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            let w = (((v - max_l) as f64) * inv_t).exp();
            if w > 0.0 {
                cands.push((i as u32, w));
            }
        }
    }
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }

    // Sort descending by weight (tie-break by ascending token ID for deterministic 0-ULP order).
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if cfg.top_k > 0 && cands.len() > cfg.top_k {
        cands.truncate(cfg.top_k);
    }

    let sum_all: f64 = cands.iter().map(|&(_, w)| w).sum();
    if sum_all <= 0.0 || !sum_all.is_finite() {
        return vec![(cands[0].0, 1.0)];
    }

    // Apply nucleus `top_p` truncation (always keeping at least the top-1 token).
    let top_p = (cfg.top_p as f64).clamp(1e-6, 1.0);
    if top_p < 1.0 {
        let mut cum = 0.0;
        let mut keep = 0;
        for &(_, w) in &cands {
            cum += w / sum_all;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }

    let sum_kept: f64 = cands.iter().map(|&(_, w)| w).sum();
    let inv_sum = 1.0 / sum_kept;
    for (_, w) in &mut cands {
        *w *= inv_sum;
    }
    cands
}

/// Samples a single `(token_id, prob)` from a normalized sparse distribution using `u ∈ (0, 1)`.
pub fn sample_from_sparse(dist: &[(u32, f64)], u: f64) -> (u32, f64) {
    debug_assert!(!dist.is_empty());
    let mut cdf = 0.0;
    for &(tok, p) in dist {
        cdf += p;
        if u <= cdf {
            return (tok, p);
        }
    }
    *dist.last().unwrap()
}

/// Looks up `prob(tok)` in a sparse distribution (`0.0` if outside support).
#[inline]
pub fn sparse_prob(dist: &[(u32, f64)], tok: u32) -> f64 {
    dist.iter()
        .find_map(|&(id, p)| if id == tok { Some(p) } else { None })
        .unwrap_or(0.0)
}

/// Exact Leviathan speculative rejection-sampling verification step:
///
/// 1. Accepts `draft_tok` (drawn from `draft_q`) iff `u_accept * q(d) < p(d)`.
/// 2. On rejection, samples from the exact residual distribution `r(v) ∝ max(0, p(v) - q(v))`
///    using `u_resample`, guaranteeing `P(emit = v) == p(v)` identically for every token `v`
///    (formally proved in `SpecVerify.lean::leviathan_marginal_eq_target`).
///
/// Returns `(accepted, emitted_token)`.
pub fn leviathan_verify_step(
    target_p: &[(u32, f64)],
    draft_q: &[(u32, f64)],
    draft_tok: u32,
    u_accept: f64,
    u_resample: f64,
) -> (bool, u32) {
    let p_d = sparse_prob(target_p, draft_tok);
    let q_d = sparse_prob(draft_q, draft_tok);
    if q_d > 0.0 && u_accept * q_d < p_d {
        return (true, draft_tok);
    }
    // Residual distribution `max(0, p(v) - q(v))` only has non-zero mass on `target_p`'s support.
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(target_p.len());
    let mut z = 0.0;
    for &(tok, p) in target_p {
        let q = sparse_prob(draft_q, tok);
        let diff = p - q;
        if diff > 0.0 {
            res.push((tok, diff));
            z += diff;
        }
    }
    if z <= 0.0 {
        // Distributions are numerically identical; sample directly from `target_p`.
        return (false, sample_from_sparse(target_p, u_resample).0);
    }
    let inv_z = 1.0 / z;
    for (_, w) in &mut res {
        *w *= inv_z;
    }
    (false, sample_from_sparse(&res, u_resample).0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_config_matches_exact_argmax() {
        let logits = [0.5f32, 2.3, -1.0, 2.3001, 1.9];
        let dist = truncated_distribution(&logits, SamplingConfig::default());
        assert_eq!(dist, vec![(3, 1.0)]);
    }

    #[test]
    fn leviathan_rejection_sampling_matches_target_distribution_statistically() {
        // Synthetic 8-token target distribution vs intentionally skewed draft distribution
        let target_logits = [2.2f32, 1.8, 1.4, 1.0, 0.5, 0.1, -0.3, -0.8];
        let draft_logits = [1.0f32, 2.5, 0.2, 1.9, 1.2, -0.5, 0.8, -1.5];
        let cfg = SamplingConfig {
            temperature: 0.7,
            top_k: 8,
            top_p: 0.95,
            seed: 20260321,
        };
        let target_p = truncated_distribution(&target_logits, cfg);
        let draft_q = truncated_distribution(&draft_logits, cfg);

        let n_trials = 100_000usize;
        let mut counts = [0usize; 8];
        let mut accepted = 0usize;
        for step in 0..n_trials as u64 {
            let u_draft = counter_uniform_f64(cfg.seed, step, 0);
            let u_accept = counter_uniform_f64(cfg.seed, step, 1);
            let u_resample = counter_uniform_f64(cfg.seed, step, 2);
            let (d_tok, _) = sample_from_sparse(&draft_q, u_draft);
            let (ok, emit) =
                leviathan_verify_step(&target_p, &draft_q, d_tok, u_accept, u_resample);
            if ok {
                accepted += 1;
            }
            counts[emit as usize] += 1;
        }

        // Verify Total Variation distance < 0.006 and chi-square within 99.9% bound (df = 7 -> 24.32)
        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        for &(tok, p) in &target_p {
            let emp = counts[tok as usize] as f64 / n_trials as f64;
            tv += 0.5 * (emp - p).abs();
            let exp_cnt = p * n_trials as f64;
            if exp_cnt >= 5.0 {
                let diff = counts[tok as usize] as f64 - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
            }
        }
        assert!(
            tv < 0.006,
            "Leviathan marginal TV distance too large: {tv:.5}"
        );
        assert!(
            chi2 < 24.32,
            "Leviathan chi-square {chi2:.2} exceeded 99.9% critical value (24.32)"
        );
        // Also verify non-trivial acceptance rate (theoretical sum min(p, q))
        let theo_accept: f64 = target_p
            .iter()
            .map(|&(t, p)| p.min(sparse_prob(&draft_q, t)))
            .sum();
        let emp_accept = accepted as f64 / n_trials as f64;
        assert!(
            (emp_accept - theo_accept).abs() < 0.01,
            "acceptance mismatch: emp={emp_accept:.4} vs theo={theo_accept:.4}"
        );
    }
}
