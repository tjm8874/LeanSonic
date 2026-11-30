//! Issue #321 Track 1 & Issue #317 Tracks 1–2: Temperature-Sampling Probabilistic Drafting,
//! Zero-Buffer Single-Pass Shortlist Leviathan Rejection Verification, and 64-bit `clzll`
//! Tail-Exact Gumbel-Max Sampling.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/SpecVerify.lean`:
//! - `leviathan_pointwise_identity`
//! - `leviathan_reject_mass_eq_residual_mass`
//! - `leviathan_marginal_eq_target`
//! - `shortlist_outside_residual_eq_target`
//! - `shortlist_single_pass_residual_mass_eq_full`
//! - `clzll_gumbel_uniform_strictly_bounded`
//!
//! Attribution: clean-room distillation of probabilistic MTP drafting and rejection verification
//! credited to fngine (<https://github.com/satellitedown/fngine>, Apache-2.0 License, commit
//! `eb18deb`), and zero-buffer shortlist outside-LSE rejection + 64-bit `clzll` Gumbel-Max
//! credited to Frankengine (<https://github.com/Alexintosh/Frankengine>, Apache-2.0 License).
//! No code was copied. See `CREDITS.md`.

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

/// Shortlist support size (`K_sup = 16`) for zero-buffer single-pass rejection sampling (#317).
pub const SHORTLIST_K_SUP: usize = 16;

/// Counter-based SplitMix64 64-bit hash for deterministic GPU/CPU Gumbel-Max sampling (#317).
#[inline]
pub fn splitmix64_counter(seed: u64, step: u64, row: u32, vocab_id: u32) -> u64 {
    let mut z = seed
        .wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(((row as u64) << 32 | vocab_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Converts a 64-bit RNG word `k` into a strictly bounded tail-exact uniform `v ∈ (0, 1)`
/// using `z = min(clz(k), 40)` (`SpecVerify.lean::clzll_gumbel_uniform_strictly_bounded`).
///
/// Guarantees `2^-64 <= v <= 1 - 2^-24`, eliminating 24-bit `u == 1.0` singularities while
/// resolving rare-token probability ratios down to `e^-44`.
#[inline]
pub fn clzll_uniform_f32(k: u64) -> f32 {
    let k1 = if k == 0 { 1u64 } else { k };
    let z = k1.leading_zeros().min(40);
    let m = (((k1 << z) >> 40) as u32) | 1u32;
    debug_assert!((1..(1u32 << 24)).contains(&m));
    let exp_bits = (127u32 - (24 + z)) << 23;
    (m as f32) * f32::from_bits(exp_bits)
}

/// Tail-exact standard Gumbel variate `-ln(-ln(1 - v))` from a 64-bit RNG word (#317 Track 2).
///
/// Matches the CUDA `__clzll` device helper: uses `-log1p(-v)` for `v < 0.5` and `-log(1 - v)`
/// for `v >= 0.5`, strictly finite for all 2^64 inputs.
#[inline]
pub fn clzll_gumbel_f32(k: u64) -> f32 {
    let v = clzll_uniform_f32(k);
    let e = if v < 0.5f32 {
        -((-v).ln_1p())
    } else {
        -(1.0f32 - v).ln()
    };
    -e.ln()
}

/// Compact single-pass LM-head epilogue summary (`0 B` `[M, V]` DRAM logit buffer, #317 Track 1).
#[derive(Debug, Clone, Copy)]
pub struct ShortlistOutsideSummary {
    /// Exact target logits `z_r(v)` for the up to `K_sup = 16` shortlist tokens (`-inf` if unused).
    pub support_logits: [f32; SHORTLIST_K_SUP],
    /// Online Log-Sum-Exp maximum `m_out` over `z_r(v) / T` for `v ∉ S_r`.
    pub m_out: f32,
    /// Online Log-Sum-Exp sum `s_out = ∑_{v ∉ S_r} exp(z_r(v) / T - m_out)`.
    pub s_out: f32,
    /// Best outside Gumbel-Max key (or raw logit when greedy) for `v ∉ S_r`.
    pub best_key: f32,
    /// Representative token ID winning the outside Gumbel-Max race (`u32::MAX` if none).
    pub best_tok: u32,
}

/// Single-pass zero-logit-buffer epilogue reduction over target logits `z_r(0..V)`.
///
/// Records exact logits for `v ∈ support_ids`, and reduces all `v ∉ support_ids` into
/// `(m_out, s_out, best_key, best_tok)` in one streaming pass (`0 B` intermediate logit buffer).
pub fn shortlist_single_pass_scan(
    logits: &[f32],
    support_ids: &[u32],
    temperature: f32,
    seed: u64,
    step: u64,
    row: u32,
) -> ShortlistOutsideSummary {
    let k_sup = support_ids.len().min(SHORTLIST_K_SUP);
    let mut support_logits = [f32::NEG_INFINITY; SHORTLIST_K_SUP];
    let greedy = !temperature.is_finite() || temperature <= 0.0;
    let inv_t = if greedy { 1.0f32 } else { 1.0f32 / temperature };

    let mut m_out = f32::NEG_INFINITY;
    let mut s_out = 0.0f32;
    let mut best_key = f32::NEG_INFINITY;
    let mut best_tok = u32::MAX;

    for (vid_usize, &z) in logits.iter().enumerate() {
        let vid = vid_usize as u32;
        let mut sup_slot = None;
        for (j, &sid) in support_ids[..k_sup].iter().enumerate() {
            if sid == vid {
                sup_slot = Some(j);
                break;
            }
        }
        if let Some(j) = sup_slot {
            support_logits[j] = z;
        } else {
            let scaled = z * inv_t;
            if scaled > m_out {
                s_out = if m_out.is_finite() {
                    s_out * (m_out - scaled).exp() + 1.0
                } else {
                    1.0
                };
                m_out = scaled;
            } else if m_out.is_finite() {
                s_out += (scaled - m_out).exp();
            }
            let key = if greedy {
                z
            } else {
                scaled + clzll_gumbel_f32(splitmix64_counter(seed, step, row, vid))
            };
            if key > best_key || (key == best_key && vid < best_tok) {
                best_key = key;
                best_tok = vid;
            }
        }
    }

    ShortlistOutsideSummary {
        support_logits,
        m_out,
        s_out,
        best_key,
        best_tok,
    }
}

/// Exact 17-way Leviathan rejection verification from a [`ShortlistOutsideSummary`] (#317 Track 1).
///
/// Uses only the 16 shortlist logits + `(m_out, s_out, best_tok)` (zero `[M, V]` logit DRAM):
/// - When `temperature <= 0.0`, performs `0-ULP` exact greedy argmax across the 16 shortlist
///   tokens and the outside winner `best_tok`, matching Solo Greedy `100%`.
/// - When `temperature > 0.0`, computes exact `Z_r`, accepts `draft_tok` iff `u_accept * q_d < p_d`,
///   and on rejection resamples from the exact 17-way residual distribution (`16` shortlist tokens
///   plus collapsed outside representative `best_tok`, backed by
///   `SpecVerify.lean::shortlist_single_pass_residual_mass_eq_full`).
pub fn shortlist_leviathan_verify(
    summary: &ShortlistOutsideSummary,
    support_ids: &[u32],
    support_q: &[f64],
    draft_idx: usize,
    temperature: f32,
    u_accept: f64,
    u_resample: f64,
) -> (bool, u32) {
    let k_sup = support_ids.len().min(support_q.len()).min(SHORTLIST_K_SUP);
    let greedy = !temperature.is_finite() || temperature <= 0.0;
    if greedy {
        let mut best_v = summary.best_key;
        let mut best_id = summary.best_tok;
        for (j, &id) in support_ids.iter().enumerate().take(k_sup) {
            let v = summary.support_logits[j];
            if v > best_v || (v == best_v && id < best_id) {
                best_v = v;
                best_id = id;
            }
        }
        let draft_tok = support_ids.get(draft_idx).copied().unwrap_or(u32::MAX);
        return (best_id == draft_tok, best_id);
    }

    let inv_t = 1.0 / (temperature as f64);
    let mut m_all = summary.m_out as f64;
    for &z in summary.support_logits.iter().take(k_sup) {
        let s = (z as f64) * inv_t;
        if s > m_all {
            m_all = s;
        }
    }
    let out_w = if summary.m_out.is_finite() && summary.s_out > 0.0 {
        (summary.s_out as f64) * ((summary.m_out as f64) - m_all).exp()
    } else {
        0.0
    };
    let mut sup_w = [0.0f64; SHORTLIST_K_SUP];
    let mut z_total = out_w;
    for (slot_w, &z) in sup_w
        .iter_mut()
        .zip(summary.support_logits.iter())
        .take(k_sup)
    {
        let s = (z as f64) * inv_t;
        if s.is_finite() {
            let w = (s - m_all).exp();
            *slot_w = w;
            z_total += w;
        }
    }
    if z_total <= 0.0 || !z_total.is_finite() {
        return (false, summary.best_tok);
    }
    let inv_z = 1.0 / z_total;
    if draft_idx < k_sup {
        let p_d = sup_w[draft_idx] * inv_z;
        let q_d = support_q[draft_idx];
        if q_d > 0.0 && u_accept * q_d < p_d {
            return (true, support_ids[draft_idx]);
        }
    }

    // 17-way residual resampling: 16 shortlist residuals + 1 collapsed outside mass `p_out`.
    let mut res_w = [0.0f64; SHORTLIST_K_SUP + 1];
    let mut res_sum = 0.0;
    for j in 0..k_sup {
        let p_j = sup_w[j] * inv_z;
        let diff = p_j - support_q[j];
        if diff > 0.0 {
            res_w[j] = diff;
            res_sum += diff;
        }
    }
    let p_out = out_w * inv_z;
    if p_out > 0.0 && summary.best_tok != u32::MAX {
        res_w[SHORTLIST_K_SUP] = p_out;
        res_sum += p_out;
    }
    if res_sum <= 0.0 {
        let target_tok = if summary.best_tok != u32::MAX {
            summary.best_tok
        } else {
            support_ids[0]
        };
        return (false, target_tok);
    }

    let thresh = u_resample * res_sum;
    let mut cdf = 0.0;
    for j in 0..k_sup {
        cdf += res_w[j];
        if res_w[j] > 0.0 && thresh <= cdf {
            return (false, support_ids[j]);
        }
    }
    if res_w[SHORTLIST_K_SUP] > 0.0 {
        return (false, summary.best_tok);
    }
    (false, support_ids[0])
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
    fn clzll_gumbel_bounds_and_tail_resolution() {
        // Edge inputs: 0, 1, powers of 2, u64::MAX must all yield strictly bounded v in (0, 1)
        // and finite Gumbel variates.
        for &k in &[0u64, 1, 2, 1 << 23, 1 << 40, u64::MAX - 1, u64::MAX] {
            let v = clzll_uniform_f32(k);
            assert!(v > 0.0 && v < 1.0, "v={v} out of (0, 1) for k={k}");
            let g = clzll_gumbel_f32(k);
            assert!(g.is_finite(), "non-finite Gumbel {g} for k={k}");
        }
        // Tail resolution check: k = 1 has z = 40 -> v = 2^-64 -> -ln(E) ~= 44.36
        let g_tail = clzll_gumbel_f32(1);
        assert!(
            g_tail > 40.0 && g_tail < 45.0,
            "expected tail Gumbel ~44.36, got {g_tail}"
        );
    }

    #[test]
    fn shortlist_single_pass_greedy_matches_exact_argmax() {
        let logits = [
            -1.0f32, 0.2, 3.7, 1.5, 2.9, 4.1, -0.5, 0.0, 3.7, 4.1, 1.2, 0.8,
        ];
        // Shortlist excludes the argmax (token 5, tied with token 9 -> lower ID 5 wins).
        let support_ids = [0u32, 2, 4, 8];
        let support_q = [0.1, 0.4, 0.3, 0.2];
        let summary = shortlist_single_pass_scan(&logits, &support_ids, 0.0, 42, 0, 0);
        let (acc, tok) =
            shortlist_leviathan_verify(&summary, &support_ids, &support_q, 1, 0.0, 0.5, 0.5);
        assert!(!acc);
        assert_eq!(tok, 5);
        // Now put token 5 inside the shortlist and verify acceptance + exact match.
        let support_ids2 = [5u32, 2, 4, 9];
        let summary2 = shortlist_single_pass_scan(&logits, &support_ids2, 0.0, 42, 0, 0);
        let (acc2, tok2) =
            shortlist_leviathan_verify(&summary2, &support_ids2, &support_q, 0, 0.0, 0.5, 0.5);
        assert!(acc2);
        assert_eq!(tok2, 5);
    }

    #[test]
    fn shortlist_single_pass_matches_full_vocab_softmax_statistically() {
        // 24-token vocabulary where drafter shortlist covers only 6 tokens (18 outside tokens).
        let logits: [f32; 24] = [
            2.1, 1.7, 1.3, 0.9, 0.5, 0.2, 1.5, 1.1, 0.7, 0.3, -0.1, -0.4, 0.8, 0.4, 0.0, -0.2,
            -0.6, -0.9, 0.6, 0.1, -0.3, -0.7, -1.0, -1.2,
        ];
        let support_ids: [u32; 6] = [0, 1, 2, 3, 4, 5];
        let support_q: [f64; 6] = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05];
        let temp = 0.8f32;

        // Exact full-vocabulary softmax distribution
        let full_p = truncated_distribution(
            &logits,
            SamplingConfig {
                temperature: temp,
                top_k: 0,
                top_p: 1.0,
                seed: 1,
            },
        );
        let mut p_vec = [0.0f64; 24];
        for &(id, p) in &full_p {
            p_vec[id as usize] = p;
        }

        let n_trials = 80_000usize;
        let mut counts = [0usize; 24];
        let seed = 0x517C_C1B7_2722_0A95u64;
        for step in 0..n_trials as u64 {
            let u_draft = counter_uniform_f64(seed, step, 0);
            let u_accept = counter_uniform_f64(seed, step, 1);
            let u_resample = counter_uniform_f64(seed, step, 2);
            // Sample draft index from shortlist q
            let mut cdf = 0.0;
            let mut d_idx = support_q.len() - 1;
            for (j, &q) in support_q.iter().enumerate() {
                cdf += q;
                if u_draft <= cdf {
                    d_idx = j;
                    break;
                }
            }
            let summary = shortlist_single_pass_scan(&logits, &support_ids, temp, seed, step, 0);
            let (_acc, emit) = shortlist_leviathan_verify(
                &summary,
                &support_ids,
                &support_q,
                d_idx,
                temp,
                u_accept,
                u_resample,
            );
            counts[emit as usize] += 1;
        }

        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        for (tok, &p) in p_vec.iter().enumerate() {
            let emp = counts[tok] as f64 / n_trials as f64;
            tv += 0.5 * (emp - p).abs();
            let exp_cnt = p * n_trials as f64;
            if exp_cnt >= 5.0 {
                let diff = counts[tok] as f64 - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
            }
        }
        assert!(
            tv < 0.008,
            "Shortlist single-pass TV distance too large: {tv:.5}"
        );
        // df = 23 -> 99.9% critical value is 49.73
        assert!(
            chi2 < 49.73,
            "Shortlist single-pass chi-square {chi2:.2} exceeded 99.9% critical value (49.73)"
        );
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
