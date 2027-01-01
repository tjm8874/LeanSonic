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
            top_k: crate::generated_low_ir::sampling_default_top_k_1008_ir() as usize,
            top_p: 1.0,
            seed: crate::generated_low_ir::sampling_default_seed_1008_ir(),
        }
    }
}

impl SamplingConfig {
    #[inline]
    pub fn is_greedy(&self) -> bool {
        crate::generated_low_ir::sampling_is_greedy_bits_1008_ir(
            u64::from(self.temperature.is_finite()),
            u64::from(self.temperature > 0.0),
        )
    }
}

/// Counter-based deterministic SplitMix64 uniform RNG in `(0, 1)`.
///
/// Keyed exclusively by `(seed, step, subkey)` through Lean-generated scalar domain key
/// `rng_domain_key_scalar_ssot` (`bit 63 = 0`, `#907`), guaranteeing strict non-overlap with
/// `splitmix64_counter` (`bit 63 = 1`).
#[inline]
pub fn counter_uniform_f64(seed: u64, step: u64, subkey: u64) -> f64 {
    use crate::generated_spec::{rng_domain_key_scalar_ssot, splitmix64_from_lane_key_ssot};

    let lane_key = rng_domain_key_scalar_ssot(subkey);
    let z = splitmix64_from_lane_key_ssot(seed, step, lane_key);
    // Map top 53 bits into open interval (0, 1) so `u * q(d) < p(d)` never hits exact 0.0 edge.
    let mantissa = (z >> 11) | 1;
    (mantissa as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Exact common-integer-unit dyadic nucleus (`top_p`) keep count (`#1020`).
///
/// Every positive finite `f64` weight `w_i = m_i * 2^{e_i}` (`<= 1.0`, `e_i ∈ [-1074, -52]`)
/// is scaled losslessly into common integer units `2^{min_e}` in a stack-allocated 1,280-bit
/// accumulator (`[u64; 20]`, zero heap allocations), matching Lean's `nucleusKeepCount` with
/// zero floating-point absorption or rounding error.
fn exact_dyadic_nucleus_keep_count_1020(cands: &[(u32, f64)], top_p: f64) -> usize {
    let limbs = 20usize;
    let decompose = |x: f64| -> (u64, i32) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let is_norm = i32::from(exp_bits != 0);
        let mant = ((is_norm as u64) << 52) | (bits & ((1u64 << 52) - 1));
        let exp = exp_bits * is_norm - 1074 - is_norm;
        (mant, exp)
    };
    let add_shifted = |acc: &mut [u64; 20], val: u64, shift: usize| {
        let word = shift >> 6;
        let bit = shift & 63;
        let lo = val << bit;
        let hi = val.checked_shr((64 - bit) as u32).unwrap_or(0);
        let mut carry = lo as u128;
        let mut idx = word;
        while crate::generated_low_ir::sampling_index_continue_995_ir(idx as u64, limbs as u64) {
            let add_hi = if crate::generated_low_ir::tree_child_token_matches_1021_ir(
                idx as u64,
                (word + 1) as u64,
            ) {
                hi as u128
            } else {
                0u128
            };
            let s = (acc[idx] as u128) + carry + add_hi;
            acc[idx] = s as u64;
            carry = s >> 64;
            idx += 1;
        }
    };

    let mut min_exp = i32::MAX;
    let mut i = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, cands.len() as u64) {
        let (_, e) = decompose(cands[i].1);
        min_exp = min_exp.min(e);
        i += 1;
    }

    let mut total = [0u64; 20];
    let mut j = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(j as u64, cands.len() as u64) {
        let (m, e) = decompose(cands[j].1);
        add_shifted(&mut total, m, (e - min_exp) as usize);
        j += 1;
    }

    let (p_m_raw, p_e_raw) = decompose(top_p);
    let tz = p_m_raw.trailing_zeros();
    let p_m = p_m_raw >> tz;
    let p_e = p_e_raw + (tz as i32);
    let denom_shift = (-p_e).max(0) as usize;
    let num_shift = p_e.max(0) as usize;

    // target = total * p_m * 2^{num_shift}
    let mut target = [0u64; 20];
    let mut carry = 0u128;
    let mut li = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(li as u64, limbs as u64) {
        let prod = (total[li] as u128) * (p_m as u128) + carry;
        target[li] = prod as u64;
        carry = prod >> 64;
        li += 1;
    }
    if crate::generated_low_ir::tree_has_children_1021_ir(num_shift as u64) {
        let mut shifted = [0u64; 20];
        let mut si = 0usize;
        while crate::generated_low_ir::sampling_index_continue_995_ir(si as u64, limbs as u64) {
            add_shifted(&mut shifted, target[si], si * 64 + num_shift);
            si += 1;
        }
        target = shifted;
    }

    let mut lhs = [0u64; 20];
    let mut k = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(k as u64, cands.len() as u64) {
        let (m, e) = decompose(cands[k].1);
        add_shifted(&mut lhs, m, (e - min_exp) as usize + denom_shift);
        k += 1;
        // Exact lexicographical limb comparison `lhs >= target`
        let mut ge = true;
        let mut ci = limbs;
        while crate::generated_low_ir::tree_has_children_1021_ir(ci as u64) {
            ci -= 1;
            if !crate::generated_low_ir::tree_child_token_matches_1021_ir(lhs[ci], target[ci]) {
                ge = crate::generated_low_ir::sampling_nucleus_stop_1013_ir(lhs[ci], target[ci]);
                break;
            }
        }
        if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(ge)) {
            return k;
        }
    }
    cands.len().max(1)
}

/// Sort strategy for [`truncated_distribution_with_mode`] (`#1564`, `#1612`).
///
/// Honest Keep-or-Revert on `RTX PRO 5000 72 GB` (`qwen38-z24`, `N=6` ABBA):
/// - **Path B (`select_nth_unstable_by(k) + sort(prefix k)`, extended in `#1612` Arm B2 to
///   `1 <= k <= 128 && n > k` across ALL `0 < top_p <= 1.0`)**:
///   KEPT (`Auto`) — `k=32/64, p=0.95` E2E `-7.84% / -8.28%` (`6/6` wins), dist build
///   `-56.67% / -60.45%`, `p95 ITL -4.22% / -5.77%`; `k=32, p=1.00` E2E `-16.30%` (`6/6`),
///   `+0 B` VRAM, `0 KiB` 1,000-iter RSS delta, `0-ULP` exact parity.
/// - **`#1612` Arm C (streaming bounded-`2k` selection during scan)**:
///   REVERTED from runtime — `+2.03%..+2.39%` slower dist build than Arm B2 on real Qwen3.8
///   logits (median `39..904` candidates/row; fails `>= 10%` dist & `>= 2%` E2E hurdle vs B2).
/// - **`#1564` Path C (16-bit bucket partition, `k == 0 && n == 248320`)**:
///   REVERTED from runtime — real-logits sort `-8.76% < -20%` and E2E `-4.04% < -5%` vs Rust `sort_unstable_by`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TruncatedDistSortMode {
    /// Reference full `sort_unstable_by` over all candidates (Arm A).
    Reference,
    /// Path B (`#1564`/`#1612` Arm B2): `select_nth_unstable_by(k) + sort(prefix k)` when `1 <= k <= 128 && n > k`.
    #[default]
    Auto,
}

/// Full-vocabulary max & prefilter scan strategy for [`truncated_distribution_with_modes`] (`#1627`).
///
/// Backed by Lean 4 proofs in `spec/LeanSonic/Proofs/Qwen38MtpAvx2Prefilter1627.lean`:
/// - `Auto` selects `Avx2F32CeilMask` (Arm D) on x86_64 CPUs with `avx2 + popcnt` and standard
///   IEEE-754 `MXCSR` (`FTZ=0, DAZ=0, RNE`), failing closed to `Avx2F64Mask` (Arm C) whenever
///   `next_up_f32_ge_f64_1627(cutoff_f64)` is out of finite `f32` range, and failing closed to
///   exact scalar on any `NaN`/`±Inf`, `max_l == ±0.0`, `force_all == 1`, `Reference`, `greedy`,
///   `!(1 <= top_k <= 128 && n >= 1024)`, or non-AVX2 CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TruncatedDistScanMode {
    /// Exact scalar reference (Arm A).
    Scalar,
    /// AVX2 32-wide max + all-finite guard only, scalar prefilter (Arm B).
    Avx2MaxOnly,
    /// AVX2 32-wide max + 8-wide exact `f64` cutoff mask (`_mm256_cvtps_pd`, Arm C).
    Avx2F64Mask,
    /// AVX2 32-wide max + 32-wide exact ceiling `f32` cutoff mask (`next_up_f32_ge_f64_1627`, Arm D).
    Avx2F32CeilMask,
    /// Production default: Arm D with automatic fail-closed fallback to Arm C and exact scalar.
    #[default]
    Auto,
}

/// Issue `#1653` & `#1658`: Pre-sort exponent-histogram & excluded-mass `u128` bound mode on
/// `top_k = 0, 0.5 <= top_p < 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TruncatedDistToppBoundMode {
    /// Disabled (`#1653` Arm B / `#1658` Arm A): full candidate sort, fallback directly to `force_all = 1`.
    Off,
    /// Opt-in (`#1653` Arm C): full candidate sort + exact `u128` excluded-mass bound before `force_all = 1`.
    ExactU128,
    /// Explicit (`#1658` Arm B): 30-bucket exact `u128` exponent histogram + prefix-only sort before full sort.
    ExpHist1658,
    /// Production default: `#1658` 30-bucket exact `u128` exponent histogram (`ExpHist1658`) on eligible AVX2 Pass-1 rows.
    #[default]
    Auto,
}

/// Issue `#1658` (Arm B): 30-bucket exact `u128` exponent histogram + prefix-only partition sort
/// for Qwen3.8 `top_k = 0, 0.5 <= top_p < 1, V = 248,320, force_all = 0`.
///
/// Backed by Lean 4 proofs in `spec/LeanSonic/Proofs/Qwen38TopPExpHist1658.lean`:
/// - `topp_exp_hist_exact_int_repr_1658` & `bucket_sum_shift_distributes_1658`: every `f64` weight
///   `w ∈ [2^-29, 1.0]` scales without rounding to `w * 2^81 = M << (29 - j)` (`600 B` stack state:
///   `[u128; 30]` + `[u32; 30]`, zero heap allocations).
/// - `topp_exp_hist_u128_no_overflow_1658`: `(S + U) * P < 2^123 < 2^128` and `m_sums[j] < 2^71`.
/// - `topp_exp_hist_bucket_strict_order_1658`, `topp_exp_hist_b29_cannot_certify_1658`, &
///   `topp_exp_hist_step5_early_abort_sound_1658`: bucket `j1 < j2 ==> w(j1) > w(j2)`, and
///   pre-partition aborts (`b >= 29`, `m > n / 2`, `P * U >= 2^(106 - b)`) incur zero swaps.
/// - `topp_exp_hist_minimality_connects_to_1013_1658`: certified `r` (`w_{r-1} > 2^-28` and
///   `F * D >= (S + U) * P`) equals the unique `#1013` full-vocabulary `nucleusKeepCount` in exact
///   `2^-1074` units with identical top-`r` `(w desc, id asc)` prefix.
/// - `cand_strict_order_perm_recover_1658`: on post-partition fallback (`return false`), no
///   candidate was dropped (`swap` is an in-place permutation), so `sort_and_truncate_cands_1564`
///   recovers the bit-identical Arm-A order.
#[allow(clippy::too_many_arguments)]
pub fn try_topp_exp_hist_truncate_1658(
    cands: &mut Vec<(u32, f64)>,
    top_k: usize,
    top_p_f32: f32,
    top_p_f64: f64,
    top_p_bits: u64,
    vocab_len: usize,
    force_all: u64,
    dropped_finite: u64,
    w_excl_bound_bits: u64,
    min_cands: usize,
) -> bool {
    let n = cands.len();
    if !crate::generated_low_ir::sampling_topp_exp_hist_eligible_1658_ir(
        top_k as u64,
        top_p_bits,
        vocab_len as u64,
        force_all,
        n as u64,
        dropped_finite,
        min_cands as u64,
    ) || !crate::generated_low_ir::sampling_topp_exp_hist_excl_bound_ok_1658_ir(
        w_excl_bound_bits,
    ) {
        return false;
    }

    let denom = crate::generated_spec::TOPP_EXACT_DENOM_1653_SSOT;
    let p_f64 = top_p_f32 as f64;
    let p_scaled = p_f64 * (denom as f64);
    let p_num = p_scaled as u128;
    if !crate::generated_low_ir::sampling_topp_exact_p_num_valid_1653_ir(p_num as u64)
        || !crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(
            (p_num as f64) != p_scaled || p_f64.to_bits() != top_p_f64.to_bits(),
        ))
    {
        return false;
    }

    let buckets = crate::generated_spec::TOPP_EXP_HIST_BUCKETS_1658_SSOT;
    let max_bucket = crate::generated_spec::TOPP_EXP_HIST_MAX_BUCKET_1658_SSOT;
    let mant_mask = crate::generated_spec::TOPP_EXP_HIST_F64_MANT_MASK_1658_SSOT;
    let hidden_bit = crate::generated_spec::TOPP_EXP_HIST_F64_HIDDEN_BIT_1658_SSOT;
    let excl_shift = crate::generated_spec::TOPP_EXP_HIST_EXCL_SHIFT_1658_SSOT;
    let denom_shift = crate::generated_spec::TOPP_EXP_HIST_DENOM_SHIFT_1658_SSOT;
    let early_base_shift = crate::generated_spec::TOPP_EXP_HIST_EARLY_BASE_SHIFT_1658_SSOT;

    // 600-byte fixed stack histogram: 30 * 16 B (`u128`) + 30 * 4 B (`u32`).
    let mut m_sums = [0u128; crate::generated_spec::TOPP_EXP_HIST_BUCKETS_1658_SSOT];
    let mut counts = [0u32; crate::generated_spec::TOPP_EXP_HIST_BUCKETS_1658_SSOT];

    let mut i = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, n as u64) {
        let bits = cands[i].1.to_bits();
        if !crate::generated_low_ir::sampling_topp_exp_hist_weight_in_range_1658_ir(bits) {
            return false;
        }
        let j = crate::generated_low_ir::sampling_topp_exp_hist_bucket_idx_1658_ir(bits) as usize;
        let mant = hidden_bit | (bits & mant_mask);
        m_sums[j] += mant as u128;
        counts[j] += 1;
        i += 1;
    }

    let mut s_total = 0u128;
    let mut bj = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(bj as u64, buckets as u64) {
        let shifted = m_sums[bj] << ((max_bucket - bj) as u32);
        m_sums[bj] = shifted;
        s_total += shifted;
        bj += 1;
    }

    let sp = s_total * p_num;
    let mut cum_s = 0u128;
    let mut m_cnt = 0usize;
    let mut b_idx = buckets;
    let mut cj = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(cj as u64, buckets as u64) {
        cum_s += m_sums[cj];
        m_cnt += counts[cj] as usize;
        if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
            (cum_s << denom_shift) >= sp,
        )) {
            b_idx = cj;
            break;
        }
        cj += 1;
    }

    if crate::generated_low_ir::sampling_topp_exp_hist_partition_abort_1658_ir(
        b_idx as u64,
        m_cnt as u64,
        n as u64,
    ) {
        return false;
    }

    let u_excl = (dropped_finite as u128) << excl_shift;
    let early_shift = (early_base_shift - b_idx) as u32;
    if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
        (p_num * u_excl) >= (1u128 << early_shift),
    )) {
        return false;
    }

    let min_bucket_bits =
        crate::generated_low_ir::sampling_topp_exp_hist_min_bucket_bits_1658_ir(b_idx as u64);
    let mut write_pos = 0usize;
    let mut pi = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(pi as u64, n as u64) {
        if crate::generated_low_ir::sampling_topp_exp_hist_in_prefix_1658_ir(
            cands[pi].1.to_bits(),
            min_bucket_bits,
        ) {
            cands.swap(write_pos, pi);
            write_pos += 1;
        }
        pi += 1;
    }
    if !crate::generated_low_ir::tree_child_token_matches_1021_ir(write_pos as u64, m_cnt as u64) {
        return false;
    }

    let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    cands[..m_cnt].sort_unstable_by(cmp);

    let mut f_sum = 0u128;
    let mut r = 0usize;
    let mut ri = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(ri as u64, m_cnt as u64) {
        let bits = cands[ri].1.to_bits();
        let j = crate::generated_low_ir::sampling_topp_exp_hist_bucket_idx_1658_ir(bits) as usize;
        let mant = hidden_bit | (bits & mant_mask);
        f_sum += (mant as u128) << ((max_bucket - j) as u32);
        if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
            (f_sum << denom_shift) >= sp,
        )) {
            r = ri + 1;
            break;
        }
        ri += 1;
    }
    if crate::generated_low_ir::curvek_is_zero_r2_ir(r as u64) {
        return false;
    }
    if !crate::generated_low_ir::sampling_topp_exp_hist_tail_strict_gt_1658_ir(
        cands[r - 1].1.to_bits(),
    ) {
        return false;
    }
    let total_target = (s_total + u_excl) * p_num;
    if !crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
        (f_sum << denom_shift) >= total_target,
    )) {
        return false;
    }

    cands.truncate(r);
    true
}

/// Issue `#1653` (Arm C): Exact `u128` excluded-mass upper-bound check before `force_all = 1`.
///
/// Backed by Lean 4 proofs in `spec/LeanSonic/Proofs/Qwen38TopPExactBound1653.lean`:
/// - `topp_exact_u128_no_overflow_1653`: intermediate products `< 2^95 << 2^128`.
/// - `topp_exact_excluded_bound_certifies_cutoff_1653` & `topp_exact_connects_to_1013_nucleus_keep_1653`:
///   whenever `G*D < P*L`, `F*D >= P*H`, `E <= (F*D - P*H)/P`, and every positive excluded weight
///   satisfies `w < cands.last().1`, the exact full-vocab nucleus keep count is `keep` with
///   identical top-`keep` candidate order (zero vocab-length array allocation, zero full-vocab sort).
#[allow(clippy::too_many_arguments)]
fn try_certify_topp_excluded_bound_1653(
    logits: &[f32],
    cands: &[(u32, f64)],
    keep: usize,
    top_p_f32: f32,
    top_p_f64: f64,
    max_l_f64: f64,
    cutoff_ord: u64,
    h_f32_opt: Option<f32>,
    inv_t: f64,
) -> bool {
    let denom = crate::generated_spec::TOPP_EXACT_DENOM_1653_SSOT;
    let scale_shift = crate::generated_spec::TOPP_EXACT_SCALE_SHIFT_1653_SSOT;
    let scale_f64 = (1u64 << scale_shift) as f64;
    let p_f64 = top_p_f32 as f64;
    let p_scaled = p_f64 * (denom as f64);
    let p_num = p_scaled as u128;
    if !crate::generated_low_ir::sampling_topp_exact_p_num_valid_1653_ir(p_num as u64)
        || !crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(
            (p_num as f64) != p_scaled || p_f64.to_bits() != top_p_f64.to_bits(),
        ))
    {
        return false;
    }
    let one_bits = 1.0_f64.to_bits();
    let mut l_sum = 0u128;
    let mut h_sum = 0u128;
    let mut f_sum = 0u128;
    let mut g_sum = 0u128;
    let mut ci = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(ci as u64, cands.len() as u64) {
        let w = cands[ci].1;
        if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
            w.to_bits(),
            one_bits,
        ) {
            return false;
        }
        let sw = w * scale_f64;
        let fl = sw.floor() as u128;
        let ce = sw.ceil() as u128;
        l_sum += fl;
        h_sum += ce;
        if crate::generated_low_ir::sampling_index_continue_995_ir(ci as u64, keep as u64) {
            f_sum += fl;
        }
        if crate::generated_low_ir::sampling_index_continue_995_ir((ci + 1) as u64, keep as u64) {
            g_sum += ce;
        }
        ci += 1;
    }
    let gd = g_sum * denom;
    let pl = p_num * l_sum;
    let fd = f_sum * denom;
    let ph = p_num * h_sum;
    if !crate::generated_low_ir::tree_has_children_1021_ir(u64::from(gd < pl && fd >= ph)) {
        return false;
    }
    let limit = (fd - ph) / p_num;
    let tail_min_bits = cands[cands.len() - 1].1.to_bits();
    let mut e_sum = 0u128;
    let mut i = 0usize;
    if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(h_f32_opt.is_some())) {
        let h_f32 = h_f32_opt.unwrap_or(0.0);
        while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, logits.len() as u64)
        {
            let v = logits[i];
            if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(v < h_f32)) {
                let w = ((v as f64 - max_l_f64) * inv_t).exp();
                if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(w != 0.0)) {
                    let w_bits = w.to_bits();
                    if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                        w_bits, one_bits,
                    ) || !crate::generated_low_ir::sampling_index_continue_995_ir(
                        w_bits,
                        tail_min_bits,
                    ) {
                        return false;
                    }
                    e_sum += (w * scale_f64).ceil() as u128;
                    if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(e_sum > limit))
                    {
                        return false;
                    }
                }
            }
            i += 1;
        }
    } else {
        while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, logits.len() as u64)
        {
            let v_f64 = logits[i] as f64;
            let v_finite = crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                (v_f64.abs() + 1.0).to_bits(),
                f64::MAX.to_bits(),
            );
            let v_bits = (v_f64 + 0.0).to_bits();
            let v_ord = v_bits ^ ((((v_bits as i64) >> 63) as u64) | (1u64 << 63));
            if v_finite
                && !crate::generated_low_ir::sampling_prefilter_include_1013_ir(
                    v_ord, cutoff_ord, 0,
                )
            {
                let w = ((v_f64 - max_l_f64) * inv_t).exp();
                if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(w != 0.0)) {
                    let w_bits = w.to_bits();
                    if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                        w_bits, one_bits,
                    ) || !crate::generated_low_ir::sampling_index_continue_995_ir(
                        w_bits,
                        tail_min_bits,
                    ) {
                        return false;
                    }
                    e_sum += (w * scale_f64).ceil() as u128;
                    if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(e_sum > limit))
                    {
                        return false;
                    }
                }
            }
            i += 1;
        }
    }
    true
}

/// Issue `#1627` (Arm D): Smallest finite `f32` `h` satisfying `(h as f64) >= c`.
///
/// Guarantees `x >= h <==> (x as f64) >= c` for EVERY finite `f32` `x`
/// (`Qwen38MtpAvx2Prefilter1627.lean::arm_d_ceil_f32_cutoff_equiv_1627`).
/// Returns `None` if `c` or the ceiling `h` is non-finite (caller fails closed to Arm C).
#[inline]
pub fn next_up_f32_ge_f64_1627(c: f64) -> Option<f32> {
    let f64_ord = |v: f64| -> u64 {
        let b = (v + 0.0).to_bits();
        b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
    };
    if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
        (c.abs() + 1.0).to_bits(),
        f64::MAX.to_bits(),
    ) {
        return None;
    }
    let mut h = c as f32;
    if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
        ((h as f64).abs() + 1.0).to_bits(),
        f64::MAX.to_bits(),
    ) {
        return None;
    }
    if crate::generated_low_ir::curvek_ord_gt_r2_ir(f64_ord(c), f64_ord(h as f64)) {
        h = h.next_up();
        if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
            ((h as f64).abs() + 1.0).to_bits(),
            f64::MAX.to_bits(),
        ) {
            return None;
        }
    }
    Some(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn find_max_and_all_finite_avx2_1627(logits: &[f32]) -> Option<f32> {
    use std::arch::x86_64::*;

    let mut mxcsr: u32 = 0;
    std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
    if !crate::generated_low_ir::sampling_mxcsr_std_ieee754_1627_ir(mxcsr as u64) {
        return None;
    }
    let n = logits.len();
    let stride = crate::generated_low_ir::sampling_avx2_max_stride_1627_ir() as usize;
    let lane8 = crate::generated_low_ir::sampling_avx2_f64_mask_stride_1627_ir() as usize;
    if !crate::generated_low_ir::sampling_avx2_chunk_fits_1627_ir(0, stride as u64, n as u64) {
        return None;
    }
    let ptr = logits.as_ptr();
    let abs_u32 = crate::generated_low_ir::sampling_f32_abs_mask_1627_ir() as u32;
    let abs_mask = _mm256_set1_epi32(abs_u32 as i32);
    let mut m0 = _mm256_loadu_ps(ptr);
    let mut m1 = _mm256_loadu_ps(ptr.add(lane8));
    let mut m2 = _mm256_loadu_ps(ptr.add(lane8 * 2));
    let mut m3 = _mm256_loadu_ps(ptr.add(lane8 * 3));
    let mut a0 = _mm256_and_si256(_mm256_castps_si256(m0), abs_mask);
    let mut a1 = _mm256_and_si256(_mm256_castps_si256(m1), abs_mask);
    let mut a2 = _mm256_and_si256(_mm256_castps_si256(m2), abs_mask);
    let mut a3 = _mm256_and_si256(_mm256_castps_si256(m3), abs_mask);

    let mut i = stride;
    while crate::generated_low_ir::sampling_avx2_chunk_fits_1627_ir(
        i as u64,
        stride as u64,
        n as u64,
    ) {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + lane8));
        let v2 = _mm256_loadu_ps(ptr.add(i + lane8 * 2));
        let v3 = _mm256_loadu_ps(ptr.add(i + lane8 * 3));
        m0 = _mm256_max_ps(m0, v0);
        m1 = _mm256_max_ps(m1, v1);
        m2 = _mm256_max_ps(m2, v2);
        m3 = _mm256_max_ps(m3, v3);
        a0 = _mm256_max_epu32(a0, _mm256_and_si256(_mm256_castps_si256(v0), abs_mask));
        a1 = _mm256_max_epu32(a1, _mm256_and_si256(_mm256_castps_si256(v1), abs_mask));
        a2 = _mm256_max_epu32(a2, _mm256_and_si256(_mm256_castps_si256(v2), abs_mask));
        a3 = _mm256_max_epu32(a3, _mm256_and_si256(_mm256_castps_si256(v3), abs_mask));
        i += stride;
    }

    let m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    let a = _mm256_max_epu32(_mm256_max_epu32(a0, a1), _mm256_max_epu32(a2, a3));
    let mut mb = [0.0f32; 8];
    let mut ab = [0u32; 8];
    _mm256_storeu_ps(mb.as_mut_ptr(), m);
    _mm256_storeu_si256(ab.as_mut_ptr().cast::<__m256i>(), a);

    let mut max_abs = ab.into_iter().fold(0u32, u32::max);
    let mut max_l = mb.into_iter().fold(mb[0], f32::max);
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, n as u64) {
        let v = *logits.get_unchecked(i);
        max_abs = max_abs.max(v.to_bits() & abs_u32);
        max_l = max_l.max(v);
        i += 1;
    }
    if !crate::generated_low_ir::sampling_f32_max_nonzero_finite_1627_ir(
        max_abs as u64,
        (max_l.to_bits() & abs_u32) as u64,
    ) {
        return None;
    }
    Some(max_l)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn prefilter_avx2_f64_1627(
    logits: &[f32],
    max_l_f64: f64,
    cutoff_f64: f64,
    cutoff_ord: u64,
    inv_t: f64,
    cands: &mut Vec<(u32, f64)>,
) -> u64 {
    use std::arch::x86_64::*;

    let n = logits.len();
    let stride = crate::generated_low_ir::sampling_avx2_f64_mask_stride_1627_ir() as usize;
    let half = stride >> 1;
    let ptr = logits.as_ptr();
    let v_cut = _mm256_set1_pd(cutoff_f64);
    let mut dropped_finite = 0u64;
    let mut i = 0usize;
    while crate::generated_low_ir::sampling_avx2_chunk_fits_1627_ir(
        i as u64,
        stride as u64,
        n as u64,
    ) {
        let d_lo = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
        let d_hi = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + half)));
        let m_lo = _mm256_movemask_pd(_mm256_cmp_pd(d_lo, v_cut, _CMP_GE_OQ)) as u32;
        let m_hi = _mm256_movemask_pd(_mm256_cmp_pd(d_hi, v_cut, _CMP_GE_OQ)) as u32;
        let mut mask = m_lo | (m_hi << half);
        dropped_finite += crate::generated_low_ir::sampling_avx2_dropped_in_chunk_1627_ir(
            stride as u64,
            mask.count_ones() as u64,
        );
        while crate::generated_low_ir::tree_has_children_1021_ir(mask as u64) {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let idx = i + bit;
            let v_f64 = (*logits.get_unchecked(idx)) as f64;
            let w = ((v_f64 - max_l_f64) * inv_t).exp();
            if crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                w.to_bits(),
                f64::MAX.to_bits(),
            ) {
                cands.push((idx as u32, w));
            }
        }
        i += stride;
    }
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, n as u64) {
        let v_f64 = (*logits.get_unchecked(i)) as f64;
        let v_bits = (v_f64 + 0.0).to_bits();
        let v_ord = v_bits ^ ((((v_bits as i64) >> 63) as u64) | (1u64 << 63));
        if crate::generated_low_ir::sampling_prefilter_include_1013_ir(v_ord, cutoff_ord, 0) {
            let w = ((v_f64 - max_l_f64) * inv_t).exp();
            if crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                w.to_bits(),
                f64::MAX.to_bits(),
            ) {
                cands.push((i as u32, w));
            }
        } else {
            dropped_finite += 1;
        }
        i += 1;
    }
    dropped_finite
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn prefilter_avx2_f32_ceil_1627(
    logits: &[f32],
    max_l_f64: f64,
    h_f32: f32,
    cutoff_ord: u64,
    inv_t: f64,
    cands: &mut Vec<(u32, f64)>,
) -> u64 {
    use std::arch::x86_64::*;

    let n = logits.len();
    let stride = crate::generated_low_ir::sampling_avx2_max_stride_1627_ir() as usize;
    let lane8 = crate::generated_low_ir::sampling_avx2_f64_mask_stride_1627_ir() as usize;
    let ptr = logits.as_ptr();
    let v_cut = _mm256_set1_ps(h_f32);
    let mut dropped_finite = 0u64;
    let mut i = 0usize;
    while crate::generated_low_ir::sampling_avx2_chunk_fits_1627_ir(
        i as u64,
        stride as u64,
        n as u64,
    ) {
        let m0 = _mm256_movemask_ps(_mm256_cmp_ps(
            _mm256_loadu_ps(ptr.add(i)),
            v_cut,
            _CMP_GE_OQ,
        )) as u32;
        let m1 = _mm256_movemask_ps(_mm256_cmp_ps(
            _mm256_loadu_ps(ptr.add(i + lane8)),
            v_cut,
            _CMP_GE_OQ,
        )) as u32;
        let m2 = _mm256_movemask_ps(_mm256_cmp_ps(
            _mm256_loadu_ps(ptr.add(i + lane8 * 2)),
            v_cut,
            _CMP_GE_OQ,
        )) as u32;
        let m3 = _mm256_movemask_ps(_mm256_cmp_ps(
            _mm256_loadu_ps(ptr.add(i + lane8 * 3)),
            v_cut,
            _CMP_GE_OQ,
        )) as u32;
        let mut mask = m0 | (m1 << lane8) | (m2 << (lane8 * 2)) | (m3 << (lane8 * 3));
        dropped_finite += crate::generated_low_ir::sampling_avx2_dropped_in_chunk_1627_ir(
            stride as u64,
            mask.count_ones() as u64,
        );
        while crate::generated_low_ir::tree_has_children_1021_ir(mask as u64) {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let idx = i + bit;
            let v_f64 = (*logits.get_unchecked(idx)) as f64;
            let w = ((v_f64 - max_l_f64) * inv_t).exp();
            if crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                w.to_bits(),
                f64::MAX.to_bits(),
            ) {
                cands.push((idx as u32, w));
            }
        }
        i += stride;
    }
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, n as u64) {
        let v_f64 = (*logits.get_unchecked(i)) as f64;
        let v_bits = (v_f64 + 0.0).to_bits();
        let v_ord = v_bits ^ ((((v_bits as i64) >> 63) as u64) | (1u64 << 63));
        if crate::generated_low_ir::sampling_prefilter_include_1013_ir(v_ord, cutoff_ord, 0) {
            let w = ((v_f64 - max_l_f64) * inv_t).exp();
            if crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                w.to_bits(),
                f64::MAX.to_bits(),
            ) {
                cands.push((i as u32, w));
            }
        } else {
            dropped_finite += 1;
        }
        i += 1;
    }
    dropped_finite
}

/// Issue `#1637`: Qwen3.8 full-vocabulary (`248,320`) top-32-bit 8-bit LSD stable radix sort
/// with local equal-key repair.
///
/// Backed by Lean 4 proofs in `spec/LeanSonic/Proofs/Qwen38MtpRadixSort1637.lean`:
/// - `pos_f64_top32_inv_order_1637`: smaller `!((w.to_bits() >> 32) as u32)` implies strictly larger `w`.
/// - `lsd_prefix_sum_disjoint_1637` & `lsd_single_bucket_skip_noop_1637`: 4-pass 8-bit LSD scatter
///   is a stable permutation, skipping any single-bucket digit without altering order.
/// - `equal_key_no_adj_inversion_sorted_1637` & `repaired_global_total_order_1637`: sorting only
///   equal-key runs containing an adjacent weight increase yields bit-exact `(w desc, id asc)` order.
///
/// Fails closed (returns `false` for caller fallback to `sort_unstable_by`) if any weight is
/// non-positive/non-finite, token IDs are not strictly ascending, LSB max bucket count `>= n / 2`,
/// or scratch allocation fails.
fn radix_sort_top32_lsd_1637(cands: &mut Vec<(u32, f64)>) -> bool {
    let n = cands.len();
    let buckets = crate::generated_low_ir::sampling_radix_buckets_1637_ir() as usize;
    let passes = crate::generated_low_ir::sampling_radix_passes_1637_ir() as usize;
    let byte_bits = crate::generated_low_ir::sampling_radix_byte_bits_1637_ir() as u32;
    let byte_mask = crate::generated_low_ir::sampling_radix_byte_mask_1637_ir() as u32;
    let top32_shift = crate::generated_low_ir::sampling_radix_top32_shift_1637_ir() as u32;
    let max_f64_bits = f64::MAX.to_bits();

    let mut counts = [[0u32; 256]; 4];
    let mut prev_id = 0u32;
    let mut i = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, n as u64) {
        let (id, w) = cands[i];
        let bits = w.to_bits();
        if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(bits, max_f64_bits) {
            return false;
        }
        if crate::generated_low_ir::tree_has_children_1021_ir(i as u64)
            && !crate::generated_low_ir::curvek_ord_gt_r2_ir(id as u64, prev_id as u64)
        {
            return false;
        }
        prev_id = id;
        let mut k = !((bits >> top32_shift) as u32);
        counts[0][(k & byte_mask) as usize] += 1;
        k >>= byte_bits;
        counts[1][(k & byte_mask) as usize] += 1;
        k >>= byte_bits;
        counts[2][(k & byte_mask) as usize] += 1;
        k >>= byte_bits;
        counts[3][(k & byte_mask) as usize] += 1;
        i += 1;
    }

    let mut max_lsb = 0u32;
    let mut b = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(b as u64, buckets as u64) {
        max_lsb = max_lsb.max(counts[0][b]);
        b += 1;
    }
    if crate::generated_low_ir::sampling_radix_lsb_concentrated_1637_ir(max_lsb as u64, n as u64) {
        return false;
    }

    let mut work: Vec<(u32, f64)> = Vec::new();
    if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
        work.try_reserve_exact(n).is_err(),
    )) {
        return false;
    }

    let mut passes_done = 0u64;
    let mut pass = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(pass as u64, passes as u64) {
        let mut max_b = 0u32;
        let mut sum = 0usize;
        let mut offsets = [0usize; 256];
        let mut bi = 0usize;
        while crate::generated_low_ir::sampling_index_continue_995_ir(bi as u64, buckets as u64) {
            let c = counts[pass][bi];
            max_b = max_b.max(c);
            offsets[bi] = sum;
            sum += c as usize;
            bi += 1;
        }
        if !crate::generated_low_ir::sampling_radix_skip_digit_1637_ir(max_b as u64, n as u64) {
            let shift = (pass as u32) * byte_bits;
            if crate::generated_low_ir::curvek_is_zero_r2_ir(passes_done) {
                let dst = work.spare_capacity_mut();
                let mut si = 0usize;
                while crate::generated_low_ir::sampling_index_continue_995_ir(si as u64, n as u64) {
                    let item = cands[si];
                    let key = !((item.1.to_bits() >> top32_shift) as u32);
                    let digit = ((key >> shift) & byte_mask) as usize;
                    let pos = offsets[digit];
                    offsets[digit] = pos + 1;
                    dst[pos].write(item);
                    si += 1;
                }
                // SAFETY: Exclusive prefix sum of `counts[pass]` summing to `n` partitions `0..n`
                // bijectively (`lsd_prefix_sum_disjoint_1637`); all `n` slots were initialized.
                unsafe {
                    work.set_len(n);
                }
            } else if crate::generated_low_ir::sampling_radix_odd_passes_1637_ir(passes_done) {
                let mut si = 0usize;
                while crate::generated_low_ir::sampling_index_continue_995_ir(si as u64, n as u64) {
                    let item = work[si];
                    let key = !((item.1.to_bits() >> top32_shift) as u32);
                    let digit = ((key >> shift) & byte_mask) as usize;
                    let pos = offsets[digit];
                    offsets[digit] = pos + 1;
                    cands[pos] = item;
                    si += 1;
                }
            } else {
                let mut si = 0usize;
                while crate::generated_low_ir::sampling_index_continue_995_ir(si as u64, n as u64) {
                    let item = cands[si];
                    let key = !((item.1.to_bits() >> top32_shift) as u32);
                    let digit = ((key >> shift) & byte_mask) as usize;
                    let pos = offsets[digit];
                    offsets[digit] = pos + 1;
                    work[pos] = item;
                    si += 1;
                }
            }
            passes_done += 1;
        }
        pass += 1;
    }

    if crate::generated_low_ir::sampling_radix_odd_passes_1637_ir(passes_done) {
        core::mem::swap(cands, &mut work);
    }
    drop(work);

    let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let mut j = 1usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(j as u64, n as u64) {
        let cur_bits = cands[j].1.to_bits();
        let prev_bits = cands[j - 1].1.to_bits();
        if crate::generated_low_ir::curvek_ord_gt_r2_ir(cur_bits, prev_bits) {
            let target_hi = cur_bits >> top32_shift;
            let mut run_lo = j - 1;
            while crate::generated_low_ir::tree_has_children_1021_ir(run_lo as u64)
                && crate::generated_low_ir::tree_child_token_matches_1021_ir(
                    cands[run_lo - 1].1.to_bits() >> top32_shift,
                    target_hi,
                )
            {
                run_lo -= 1;
            }
            let mut run_hi = j + 1;
            while crate::generated_low_ir::sampling_index_continue_995_ir(run_hi as u64, n as u64)
                && crate::generated_low_ir::tree_child_token_matches_1021_ir(
                    cands[run_hi].1.to_bits() >> top32_shift,
                    target_hi,
                )
            {
                run_hi += 1;
            }
            cands[run_lo..run_hi].sort_unstable_by(cmp);
            j = run_hi;
        } else {
            j += 1;
        }
    }
    true
}

/// Issue `#1564`, `#1612`, `#1637`: Exact `0-ULP` candidate-count-adaptive sort & `top_k` truncation.
///
/// Always returns the original `pre_topk_len = n` prior to any `top_k` truncation so `#1013`
/// tail exclusion receives the exact un-truncated count.
fn sort_and_truncate_cands_1564(
    cands: &mut Vec<(u32, f64)>,
    top_k: usize,
    top_p_bits: u64,
    one_bits: u64,
    vocab_len: usize,
    sort_mode: TruncatedDistSortMode,
) -> u64 {
    let pre_topk_len = cands.len() as u64;
    let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let allow_b = sort_mode == TruncatedDistSortMode::Auto;
    if allow_b
        && crate::generated_low_ir::sampling_sort_path_b_topp_eligible_1612_ir(
            top_k as u64,
            pre_topk_len,
        )
    {
        cands.select_nth_unstable_by(top_k, cmp);
        cands.truncate(top_k);
        cands.sort_unstable_by(cmp);
    } else if allow_b
        && crate::generated_low_ir::sampling_radix_full_vocab_eligible_1637_ir(
            top_k as u64,
            top_p_bits,
            one_bits,
            vocab_len as u64,
            pre_topk_len,
        )
        && radix_sort_top32_lsd_1637(cands)
    {
        // Sorted in exact `(w desc, id asc)` order by `#1637` LSD radix sort + local repair.
    } else {
        cands.sort_unstable_by(cmp);
        if crate::generated_low_ir::sampling_should_truncate_topk_995_ir(top_k as u64, pre_topk_len)
        {
            cands.truncate(top_k);
        }
    }
    pre_topk_len
}

/// Computes the exact temperature-scaled, `top_k` & `top_p` truncated probability distribution
/// over `logits`, returned as normalized `(token_id, prob)` pairs sorted by descending probability.
///
/// When `cfg.is_greedy()`, returns `[(argmax_id, 1.0)]`.
pub fn truncated_distribution(logits: &[f32], cfg: SamplingConfig) -> Vec<(u32, f64)> {
    if !crate::generated_low_ir::sampling_index_continue_995_ir(0, logits.len() as u64) {
        return Vec::new();
    }
    truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Auto)
}

/// Same as [`truncated_distribution`], with explicit `#1564` sort-mode selection (`Reference` vs `Auto`).
pub fn truncated_distribution_with_mode(
    logits: &[f32],
    cfg: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
) -> Vec<(u32, f64)> {
    let scan_mode = if crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(
        sort_mode == TruncatedDistSortMode::Auto,
    )) {
        TruncatedDistScanMode::Scalar
    } else {
        TruncatedDistScanMode::Auto
    };
    truncated_distribution_with_modes(logits, cfg, sort_mode, scan_mode)
}

/// Same as [`truncated_distribution_with_mode`], with explicit `#1627` scan-mode selection
/// (`Scalar`, `Avx2MaxOnly`, `Avx2F64Mask`, `Avx2F32CeilMask`, `Auto`).
pub fn truncated_distribution_with_modes(
    logits: &[f32],
    cfg: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
    scan_mode: TruncatedDistScanMode,
) -> Vec<(u32, f64)> {
    let topp_bound_mode = if crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(
        sort_mode == TruncatedDistSortMode::Auto && scan_mode != TruncatedDistScanMode::Scalar,
    )) {
        TruncatedDistToppBoundMode::Off
    } else {
        TruncatedDistToppBoundMode::Auto
    };
    truncated_distribution_with_all_modes(logits, cfg, sort_mode, scan_mode, topp_bound_mode)
}

/// Same as [`truncated_distribution_with_modes`], with explicit `#1653` exact `u128` excluded-mass
/// bound mode (`Off` = Arm A/B, `ExactU128` = Arm C, `Auto` = production default).
pub fn truncated_distribution_with_all_modes(
    logits: &[f32],
    cfg: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
    scan_mode: TruncatedDistScanMode,
    topp_bound_mode: TruncatedDistToppBoundMode,
) -> Vec<(u32, f64)> {
    if !crate::generated_low_ir::sampling_index_continue_995_ir(0, logits.len() as u64) {
        return Vec::new();
    }
    let f32_ord = |v: f32| -> u64 {
        let b = (v + 0.0).to_bits();
        let ord = (b ^ ((((b as i32) >> 31) as u32) | (1u32 << 31))) as u64;
        ord * u64::from(!v.is_nan())
    };
    if crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(!cfg.is_greedy())) {
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        let mut i = 0usize;
        while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, logits.len() as u64)
        {
            let v = logits[i];
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(f32_ord(v), f32_ord(best_v)) {
                best_v = v;
                best_id = i as u32;
            }
            i += 1;
        }
        return vec![(best_id, 1.0)];
    }

    let inv_t = 1.0 / (cfg.temperature as f64);
    let top_p = (cfg.top_p as f64).clamp(1e-6, 1.0);
    let top_p_bits = top_p.to_bits();
    let one_bits = 1.0_f64.to_bits();
    let mut force_all = crate::generated_low_ir::sampling_initial_force_all_1020_ir(
        top_p_bits,
        one_bits,
        cfg.top_k as u64,
    );

    // Issue `#1627` + `#1653`: AVX2+POPCNT Pass 1 (32-wide 4-acc max + all-finite & non-zero guard).
    // Strictly gated to `Auto` sort mode, non-`Scalar` scan mode, finite positive `T`,
    // (`1 <= top_k <= 128 && n >= 1024` OR `top_k == 0 && 0.5 <= top_p < 1.0 && n == 248320`),
    // initial `force_all == 0`, and runtime AVX2+POPCNT.
    let simd_eligible = sort_mode == TruncatedDistSortMode::Auto
        && scan_mode != TruncatedDistScanMode::Scalar
        && cfg.temperature.is_finite()
        && cfg.temperature > 0.0
        && crate::generated_low_ir::sampling_avx2_any_prefilter_eligible_1653_ir(
            cfg.top_k as u64,
            top_p_bits,
            logits.len() as u64,
            force_all,
        );

    #[cfg(target_arch = "x86_64")]
    let avx2_max_l: Option<f32> = if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
        simd_eligible
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt"),
    )) {
        // SAFETY: Runtime check verified `avx2` and `popcnt` support; `find_max_and_all_finite_avx2_1627`
        // verifies standard IEEE-754 MXCSR and reads strictly within `0..logits.len()`.
        unsafe { find_max_and_all_finite_avx2_1627(logits) }
    } else {
        None
    };
    #[cfg(not(target_arch = "x86_64"))]
    let avx2_max_l: Option<f32> = {
        let _ = simd_eligible;
        None
    };

    let all_finite_avx2 = avx2_max_l.is_some();
    let max_l = avx2_max_l.unwrap_or_else(|| {
        logits.iter().copied().fold(f32::NEG_INFINITY, |a, b| {
            if crate::generated_low_ir::curvek_ord_gt_r2_ir(f32_ord(b), f32_ord(a)) {
                b
            } else {
                a
            }
        })
    });
    if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
        ((max_l as f64).abs() + 1.0).to_bits(),
        f64::MAX.to_bits(),
    ) {
        return vec![(0, 1.0)];
    }

    // Fast path for large vocabularies (e.g. 248,320): filter out negligible tail logits
    // (`(l - max_l) / T < -20.0` has relative weight `< exp(-20) ≈ 2.06e-9`), then verify
    // via the Lean-certified tail-exclusion mass bound (`#1013`) that `top_p` cutoff count `keep`
    // is invariant to all excluded candidates; if not certified, recompute over all candidates.
    let max_l_f64 = max_l as f64;
    let cutoff_f64 = max_l_f64 - 20.0 * (cfg.temperature as f64);
    let cutoff_bits = (cutoff_f64 + 0.0).to_bits();
    let cutoff_ord = cutoff_bits ^ ((((cutoff_bits as i64) >> 63) as u64) | (1u64 << 63));
    let mut cands: Vec<(u32, f64)> = Vec::with_capacity(256);
    let mut reusable_sum_all: Option<f64> = None;

    while crate::generated_low_ir::sampling_index_continue_995_ir(force_all, 2) {
        cands.clear();
        reusable_sum_all = None;
        let mut dropped_finite = 0u64;
        #[allow(unused_mut)]
        let mut avx2_ceil_h_f32: Option<f32> = None;
        #[cfg(target_arch = "x86_64")]
        let used_avx2_prefilter =
            if crate::generated_low_ir::sampling_avx2_any_prefilter_eligible_1653_ir(
                cfg.top_k as u64,
                top_p_bits,
                logits.len() as u64,
                force_all,
            ) && crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
                all_finite_avx2 && cutoff_f64.is_finite(),
            )) {
                let use_f32_ceil = matches!(
                    scan_mode,
                    TruncatedDistScanMode::Auto | TruncatedDistScanMode::Avx2F32CeilMask
                );
                let use_f64_mask = scan_mode == TruncatedDistScanMode::Avx2F64Mask;
                if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(use_f32_ceil)) {
                    let h_opt = next_up_f32_ge_f64_1627(cutoff_f64);
                    if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
                        h_opt.is_some(),
                    )) {
                        let h_val = h_opt.unwrap_or(0.0);
                        avx2_ceil_h_f32 = Some(h_val);
                        // SAFETY: `all_finite_avx2` verified `avx2 + popcnt`, standard MXCSR,
                        // and all elements finite; `h_val` satisfies exact ceiling equivalence.
                        dropped_finite = unsafe {
                            prefilter_avx2_f32_ceil_1627(
                                logits, max_l_f64, h_val, cutoff_ord, inv_t, &mut cands,
                            )
                        };
                    } else {
                        // Fail-closed to Arm C (`f64` exact mask) when `cutoff_f64` exceeds `f32` range.
                        dropped_finite = unsafe {
                            prefilter_avx2_f64_1627(
                                logits, max_l_f64, cutoff_f64, cutoff_ord, inv_t, &mut cands,
                            )
                        };
                    }
                    true
                } else if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
                    use_f64_mask,
                )) {
                    // SAFETY: `all_finite_avx2` verified `avx2 + popcnt`, standard MXCSR, and all finite.
                    dropped_finite = unsafe {
                        prefilter_avx2_f64_1627(
                            logits, max_l_f64, cutoff_f64, cutoff_ord, inv_t, &mut cands,
                        )
                    };
                    true
                } else {
                    false
                }
            } else {
                false
            };
        #[cfg(not(target_arch = "x86_64"))]
        let used_avx2_prefilter = {
            let _ = all_finite_avx2;
            false
        };

        if crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(used_avx2_prefilter)) {
            let mut i = 0usize;
            while crate::generated_low_ir::sampling_index_continue_995_ir(
                i as u64,
                logits.len() as u64,
            ) {
                let v_f64 = logits[i] as f64;
                let v_finite = crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                    (v_f64.abs() + 1.0).to_bits(),
                    f64::MAX.to_bits(),
                );
                let v_bits = (v_f64 + 0.0).to_bits();
                let v_ord = v_bits ^ ((((v_bits as i64) >> 63) as u64) | (1u64 << 63));
                if v_finite
                    && crate::generated_low_ir::sampling_prefilter_include_1013_ir(
                        v_ord, cutoff_ord, force_all,
                    )
                {
                    let w = ((v_f64 - max_l_f64) * inv_t).exp();
                    if crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                        w.to_bits(),
                        f64::MAX.to_bits(),
                    ) {
                        cands.push((i as u32, w));
                    }
                } else {
                    dropped_finite += u64::from(v_finite);
                }
                i += 1;
            }
        }
        if !crate::generated_low_ir::sampling_index_continue_995_ir(0, cands.len() as u64) {
            return vec![(0, 1.0)];
        }

        // Issue `#1658`: 30-bucket exact `u128` exponent histogram + prefix-only partition sort
        // strictly gated to AVX2 Pass-1 success, `Auto` sort mode, `Auto`/`ExpHist1658` bound mode,
        // `V = 248,320`, `force_all == 0`, `top_k == 0`, `0.5 <= top_p < 1.0`, and `n >= 4,096`.
        let use_exp_hist_1658 = topp_bound_mode == TruncatedDistToppBoundMode::Auto
            || topp_bound_mode == TruncatedDistToppBoundMode::ExpHist1658;
        let try_hist_1658 =
            sort_mode == TruncatedDistSortMode::Auto && used_avx2_prefilter && use_exp_hist_1658;
        if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(try_hist_1658)) {
            let excl_cut_f64 = if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
                avx2_ceil_h_f32.is_some(),
            )) {
                avx2_ceil_h_f32.unwrap_or(0.0) as f64
            } else {
                cutoff_f64
            };
            let w_excl_bound_bits = (((excl_cut_f64 - max_l_f64) * inv_t).exp()).to_bits();
            if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
                try_topp_exp_hist_truncate_1658(
                    &mut cands,
                    cfg.top_k,
                    cfg.top_p,
                    top_p,
                    top_p_bits,
                    logits.len(),
                    force_all,
                    dropped_finite,
                    w_excl_bound_bits,
                    crate::generated_spec::TOPP_EXP_HIST_MIN_CANDS_1658_SSOT,
                ),
            )) {
                break;
            }
        }

        // Sort descending by weight (tie-break by ascending token ID for deterministic 0-ULP order).
        // Issue `#1564`: preserve original `pre_topk_len = n` prior to any `top_k` truncation.
        let pre_topk_len = sort_and_truncate_cands_1564(
            &mut cands,
            cfg.top_k,
            top_p_bits,
            one_bits,
            logits.len(),
            sort_mode,
        );

        // Ascending Neumaier summation prevents small tail weights from being absorbed (#1020).
        let mut sum_acc = 0.0f64;
        let mut sum_comp = 0.0f64;
        let mut si = cands.len();
        while crate::generated_low_ir::tree_has_children_1021_ir(si as u64) {
            si -= 1;
            let w = cands[si].1;
            let t = sum_acc + w;
            let diff = if crate::generated_low_ir::sampling_nucleus_stop_1013_ir(
                sum_acc.to_bits(),
                w.to_bits(),
            ) {
                (sum_acc - t) + w
            } else {
                (w - t) + sum_acc
            };
            sum_comp += diff;
            sum_acc = t;
        }
        let sum_all = sum_acc + sum_comp;
        if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
            sum_all.to_bits(),
            f64::MAX.to_bits(),
        ) {
            return vec![(cands[0].0, 1.0)];
        }

        let dropped_tail = crate::generated_low_ir::sampling_prefilter_tail_count_1013_ir(
            cfg.top_k as u64,
            pre_topk_len,
            dropped_finite,
        );
        let top_p_active =
            crate::generated_low_ir::sampling_nucleus_active_1013_ir(top_p_bits, one_bits);

        // Apply nucleus `top_p` truncation (always keeping at least the top-1 token) and
        // check both the Lean-certified tail-exclusion bound (#1013) and rounding-band
        // uncertainty (#1020 -> exact common-integer-unit dyadic fallback).
        if crate::generated_low_ir::sampling_nucleus_active_1013_ir(top_p_bits, one_bits) {
            let mut prefix_mass = 0.0f64;
            let mut prev_prefix = 0.0f64;
            let mut keep = 0usize;
            while crate::generated_low_ir::sampling_index_continue_995_ir(
                keep as u64,
                cands.len() as u64,
            ) {
                prev_prefix = prefix_mass;
                prefix_mass += cands[keep].1;
                keep += 1;
                let cum = prefix_mass / sum_all;
                if crate::generated_low_ir::sampling_nucleus_stop_1013_ir(cum.to_bits(), top_p_bits)
                {
                    break;
                }
            }
            let err_rad = ((cands.len() as f64) * 4.0 + 16.0) * f64::EPSILON * sum_all;
            let sum_lo = (sum_all - err_rad).max(f64::MIN_POSITIVE);
            let sum_hi = sum_all + err_rad;
            let tail_upper_safe = (dropped_tail as f64) * (-20.0_f64).exp() * (1.0 + 1e-12)
                + 64.0 * f64::EPSILON * sum_all;
            let lower_cum = (prefix_mass - err_rad).max(0.0) / (sum_hi + tail_upper_safe);
            if crate::generated_low_ir::sampling_prefilter_needs_recompute_1020_ir(
                dropped_tail,
                u64::from(top_p_active),
                lower_cum.to_bits(),
                top_p_bits,
            ) {
                let try_exact_1653 = sort_mode == TruncatedDistSortMode::Auto
                    && topp_bound_mode == TruncatedDistToppBoundMode::ExactU128
                    && crate::generated_low_ir::sampling_topp_exact_bound_eligible_1653_ir(
                        cfg.top_k as u64,
                        top_p_bits,
                        logits.len() as u64,
                        force_all,
                        dropped_tail,
                        keep as u64,
                        cands.len() as u64,
                    );
                let certified_1653 = if crate::generated_low_ir::tree_has_children_1021_ir(
                    u64::from(try_exact_1653),
                ) {
                    try_certify_topp_excluded_bound_1653(
                        logits,
                        &cands,
                        keep,
                        cfg.top_p,
                        top_p,
                        max_l_f64,
                        cutoff_ord,
                        avx2_ceil_h_f32,
                        inv_t,
                    )
                } else {
                    false
                };
                if crate::generated_low_ir::curvek_is_zero_r2_ir(u64::from(certified_1653)) {
                    force_all = 1;
                    continue;
                }
            }
            let prev_high = ((prev_prefix + err_rad) / sum_lo).min(1.0);
            let cur_low = (prefix_mass - err_rad).max(0.0) / sum_hi;
            let exact_keep = if crate::generated_low_ir::sampling_nucleus_band_uncertain_1020_ir(
                keep as u64,
                prev_high.to_bits(),
                cur_low.to_bits(),
                top_p_bits,
                cands.len() as u64,
            ) {
                exact_dyadic_nucleus_keep_count_1020(&cands, top_p)
            } else {
                keep.max(1)
            };
            // Issue #1030: `lower_cum` above certified `keep` (the approximate cutoff). If exact
            // dyadic evaluation changed the keep count while dropped finite tail candidates remain,
            // that certificate no longer covers `exact_keep` (`hCert` mismatch), so recompute on
            // the full vocabulary (`force_all = 1`).
            if crate::generated_low_ir::sampling_exact_keep_needs_tail_recheck_1030_ir(
                dropped_tail,
                exact_keep as u64,
                keep as u64,
            ) {
                force_all = 1;
                continue;
            }
            cands.truncate(exact_keep.max(1));
        } else if crate::generated_low_ir::sampling_prefilter_needs_recompute_1020_ir(
            dropped_tail,
            0,
            0,
            top_p_bits,
        ) {
            force_all = 1;
            continue;
        }
        if sort_mode == TruncatedDistSortMode::Auto
            && crate::generated_low_ir::sampling_norm_reuse_sum_all_1646_ir(
                cfg.top_k as u64,
                top_p_bits,
                one_bits,
                logits.len() as u64,
                cands.len() as u64,
                dropped_tail,
            )
        {
            reusable_sum_all = Some(sum_all);
        }
        break;
    }

    let sum_kept = if crate::generated_low_ir::tree_has_children_1021_ir(u64::from(
        reusable_sum_all.is_some(),
    )) {
        reusable_sum_all.unwrap_or(0.0)
    } else {
        let mut sum_kept_acc = 0.0f64;
        let mut sum_kept_comp = 0.0f64;
        let mut ki = cands.len();
        while crate::generated_low_ir::tree_has_children_1021_ir(ki as u64) {
            ki -= 1;
            let w = cands[ki].1;
            let t = sum_kept_acc + w;
            let diff = if crate::generated_low_ir::sampling_nucleus_stop_1013_ir(
                sum_kept_acc.to_bits(),
                w.to_bits(),
            ) {
                (sum_kept_acc - t) + w
            } else {
                (w - t) + sum_kept_acc
            };
            sum_kept_comp += diff;
            sum_kept_acc = t;
        }
        sum_kept_acc + sum_kept_comp
    };
    if !crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
        sum_kept.to_bits(),
        f64::MAX.to_bits(),
    ) {
        return vec![(cands[0].0, 1.0)];
    }
    let inv_sum = 1.0 / sum_kept;
    let mut k = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(k as u64, cands.len() as u64) {
        cands[k].1 *= inv_sum;
        k += 1;
    }
    cands
}

/// Proposal-only draft confidence summary `max_x q(x)` (`#1546`, `basalt#4933`).
///
/// Depends solely on the normalized proposal distribution `dist` and is strictly independent
/// of any realized draw `d ~ dist`, preserving exact `0-TV` Leviathan target-distribution
/// invariance (`HardeningAudit1545_1546.lean::independent_gate_preserves_target_0tv_1546`).
#[inline]
pub fn proposal_only_max_prob(dist: &[(u32, f64)]) -> f32 {
    debug_assert!(crate::generated_low_ir::spec_width_proposal_only_ok_1546_ir(true, false));
    dist.iter().fold(0.0f64, |acc, &(_, p)| acc.max(p)) as f32
}

/// Samples a single `(token_id, prob)` from a normalized sparse distribution using `u ∈ (0, 1)`.
pub fn sample_from_sparse(dist: &[(u32, f64)], u: f64) -> (u32, f64) {
    debug_assert!(!dist.is_empty());
    let mut cdf = 0.0;
    let mut i = 0usize;
    let f64_ord = |x: f64| -> u64 {
        let b = (x + 0.0).to_bits();
        b ^ ((((b as i64) >> 63) as u64) | (1u64 << 63))
    };
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, dist.len() as u64) {
        let (tok, p) = dist[i];
        cdf += p;
        if !u.is_nan()
            && !cdf.is_nan()
            && crate::generated_low_ir::curvek_ord_le_r2_ir(f64_ord(u), f64_ord(cdf))
        {
            return (tok, p);
        }
        i += 1;
    }
    *dist.last().unwrap()
}

/// Looks up `prob(tok)` in a sparse distribution (`0.0` if outside support).
#[inline]
pub fn sparse_prob(dist: &[(u32, f64)], tok: u32) -> f64 {
    dist.iter()
        .find_map(|&(id, p)| {
            if crate::generated_low_ir::sparse_prob_id_matches_1008_ir(id as u64, tok as u64) {
                Some(p)
            } else {
                None
            }
        })
        .unwrap_or(0.0)
}

/// Constructs the unnormalized Leviathan rejection residual `r(v) = max(0, p(v) - q(v))`
/// and its total mass `z = sum_v r(v)` using reference `O(|p| * |q|)` linear `sparse_prob`
/// lookup. Preserves first-match semantics even when `draft_q` contains duplicate IDs.
pub fn leviathan_residual_linear(
    target_p: &[(u32, f64)],
    draft_q: &[(u32, f64)],
) -> (Vec<(u32, f64)>, f64) {
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(target_p.len());
    let mut z = 0.0;
    let mut i = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, target_p.len() as u64) {
        let (tok, p) = target_p[i];
        let q = sparse_prob(draft_q, tok);
        let diff = p - q;
        if crate::generated_low_ir::leviathan_residual_mass_positive_1114_ir(diff > 0.0) {
            res.push((tok, diff));
            z += diff;
        }
        i += 1;
    }
    (res, z)
}

/// Constructs the unnormalized Leviathan rejection residual `r(v) = max(0, p(v) - q(v))`
/// and total mass `z` using an `O(V + |p| + |q|)` reusable indexed table (`#1560`) when
/// `draft_q` has pairwise distinct IDs `< vocab_size` and `|p| * |q| >= 1 << 20`.
///
/// Falls back fail-closed to [`leviathan_residual_linear`] for small distributions, empty vocab,
/// or `vocab_size > 248_320`. `scratch_q` must start empty (or all-zero) and be exclusively
/// owned by this helper; every touched entry is cleared back to `0.0` before return (`0` RSS
/// growth across calls, `<= 1,986,560 B` peak for `V = 248_320`).
pub fn leviathan_residual_indexed_1560(
    target_p: &[(u32, f64)],
    draft_q: &[(u32, f64)],
    vocab_size: usize,
    scratch_q: &mut Vec<f64>,
) -> (Vec<(u32, f64)>, f64) {
    if !crate::generated_low_ir::spec_indexed_residual_eligible_1560_ir(
        target_p.len() as u64,
        draft_q.len() as u64,
        vocab_size as u64,
        true,
    ) {
        return leviathan_residual_linear(target_p, draft_q);
    }
    if crate::generated_low_ir::spec_indexed_residual_need_alloc_1560_ir(
        scratch_q.len() as u64,
        vocab_size as u64,
    ) {
        scratch_q.resize(vocab_size, 0.0);
    }
    let table_len = scratch_q.len() as u64;
    let mut qi = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(qi as u64, draft_q.len() as u64) {
        let (id, qv) = draft_q[qi];
        if crate::generated_low_ir::spec_indexed_residual_id_in_bounds_1560_ir(id as u64, table_len)
        {
            scratch_q[id as usize] = qv;
        }
        qi += 1;
    }
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(target_p.len());
    let mut z = 0.0;
    let mut i = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(i as u64, target_p.len() as u64) {
        let (tok, p) = target_p[i];
        let q = if crate::generated_low_ir::spec_indexed_residual_id_in_bounds_1560_ir(
            tok as u64, table_len,
        ) {
            scratch_q[tok as usize]
        } else {
            0.0
        };
        let diff = p - q;
        if crate::generated_low_ir::leviathan_residual_mass_positive_1114_ir(diff > 0.0) {
            res.push((tok, diff));
            z += diff;
        }
        i += 1;
    }
    let mut ci = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(ci as u64, draft_q.len() as u64) {
        let id = draft_q[ci].0;
        if crate::generated_low_ir::spec_indexed_residual_id_in_bounds_1560_ir(id as u64, table_len)
        {
            scratch_q[id as usize] = 0.0;
        }
        ci += 1;
    }
    (res, z)
}

#[inline]
fn sample_from_residual_1560(
    target_p: &[(u32, f64)],
    mut res: Vec<(u32, f64)>,
    z: f64,
    u_resample: f64,
) -> (bool, u32) {
    if crate::generated_low_ir::leviathan_residual_fallback_required_1114_ir(z <= 0.0) {
        // Distributions are numerically identical; sample directly from `target_p`.
        return (false, sample_from_sparse(target_p, u_resample).0);
    }
    let inv_z = 1.0 / z;
    let mut r = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(r as u64, res.len() as u64) {
        res[r].1 *= inv_z;
        r += 1;
    }
    (false, sample_from_sparse(&res, u_resample).0)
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
    if crate::generated_low_ir::leviathan_accept_draft_1114_ir(q_d > 0.0, u_accept * q_d < p_d) {
        return (true, draft_tok);
    }
    // Residual distribution `max(0, p(v) - q(v))` only has non-zero mass on `target_p`'s support.
    let (res, z) = leviathan_residual_linear(target_p, draft_q);
    sample_from_residual_1560(target_p, res, z, u_resample)
}

/// Exact Leviathan rejection-sampling verification step for internal callers whose `draft_q`
/// IDs are pairwise distinct and `< vocab_size` (`#1560`).
///
/// Identical (`0-ULP`) to [`leviathan_verify_step`] on every unique in-bounds distribution
/// (`SpecSamplingIndexedResidual1560.lean::indexed_residual_preserves_order_and_mass_1560`),
/// using `O(V + |p| + |q|)` indexed residual lookup via a single reusable `scratch_q` when
/// `|p| * |q| >= 1 << 20`, and zero allocation on acceptance or small distributions.
pub fn leviathan_verify_step_bounded_unique_1560(
    target_p: &[(u32, f64)],
    draft_q: &[(u32, f64)],
    draft_tok: u32,
    u_accept: f64,
    u_resample: f64,
    vocab_size: usize,
    scratch_q: &mut Vec<f64>,
) -> (bool, u32) {
    let p_d = sparse_prob(target_p, draft_tok);
    let q_d = sparse_prob(draft_q, draft_tok);
    if crate::generated_low_ir::leviathan_accept_draft_1114_ir(q_d > 0.0, u_accept * q_d < p_d) {
        return (true, draft_tok);
    }
    let (res, z) = leviathan_residual_indexed_1560(target_p, draft_q, vocab_size, scratch_q);
    sample_from_residual_1560(target_p, res, z, u_resample)
}

/// Shortlist support size (`K_sup = 16`) for zero-buffer single-pass rejection sampling (#317, #995 SSOT).
pub const SHORTLIST_K_SUP: usize = crate::generated_spec::SHORTLIST_NORM_K_SUP_SSOT;

/// Counter-based SplitMix64 64-bit hash for deterministic GPU/CPU Gumbel-Max sampling (#317, #907).
///
/// Uses Lean-generated candidate domain key `rng_domain_key_gumbel_ssot` (`bit 63 = 1`) so
/// `(row = 0, vocab_id = 1)` NEVER collides with `counter_uniform_f64(..., subkey = 1)`.
#[inline]
pub fn splitmix64_counter(seed: u64, step: u64, row: u32, vocab_id: u32) -> u64 {
    use crate::generated_spec::{rng_domain_key_gumbel_ssot, splitmix64_from_lane_key_ssot};

    let lane_key = rng_domain_key_gumbel_ssot(row, vocab_id);
    splitmix64_from_lane_key_ssot(seed, step, lane_key)
}

/// Converts a 64-bit RNG word `k` into a strictly bounded tail-exact uniform `v ∈ (0, 1)`
/// using `z = min(clz(k), 40)` (`SpecVerify.lean::clzll_gumbel_uniform_strictly_bounded`).
///
/// Guarantees `2^-64 <= v <= 1 - 2^-24`, eliminating 24-bit `u == 1.0` singularities while
/// resolving rare-token probability ratios down to `e^-44`.
#[inline]
pub fn clzll_uniform_f32(k: u64) -> f32 {
    let k1 = crate::generated_low_ir::clzll_sanitize_word_995_ir(k);
    let z = crate::generated_low_ir::clzll_shift_cap_995_ir(k1.leading_zeros() as u64) as u32;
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
    let e = if crate::generated_low_ir::clzll_gumbel_uses_log1p_1008_ir(u64::from(v < 0.5f32)) {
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
    /// Online Log-Sum-Exp raw-logit maximum `m_out` over `z_r(v)` for `v ∉ S_r` (`#900` SSOT).
    pub m_out: f32,
    /// Online Log-Sum-Exp sum `s_out = ∑_{v ∉ S_r} exp((z_r(v) - m_out) / T)`.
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
/// Uses Lean-generated common-reference normalization (`#900`, `SpecVerify.lean::shortlist_common_ref_shift_invariant_900`).
pub fn shortlist_single_pass_scan(
    logits: &[f32],
    support_ids: &[u32],
    temperature: f32,
    seed: u64,
    step: u64,
    row: u32,
) -> ShortlistOutsideSummary {
    use crate::generated_spec::{
        shortlist_common_ref_scaled_delta_ssot, shortlist_find_support_slot_ssot,
        shortlist_outside_candidate_beats_ssot, shortlist_scan_outside_lse_step_ssot,
    };

    // Issue #998 (`shortlist_support_partition_preserves_all_scanned_998`):
    // Both scan and verify use the exact same Lean SSOT support length `min(support_ids.len(), 16)`.
    let k_sup =
        crate::generated_low_ir::shortlist_support_len_998_ir(support_ids.len() as u64) as usize;
    let mut support_logits = [f32::NEG_INFINITY; SHORTLIST_K_SUP];
    let greedy = !temperature.is_finite() || temperature <= 0.0;

    let mut m_out = f32::NEG_INFINITY;
    let mut s_out = 0.0f64;
    let mut best_logit = f32::NEG_INFINITY;
    let mut best_gumbel = f64::NEG_INFINITY;
    let mut best_tok = u32::MAX;

    let mut vid_usize = 0usize;
    while crate::generated_low_ir::sampling_index_continue_995_ir(
        vid_usize as u64,
        logits.len() as u64,
    ) {
        let z = logits[vid_usize];
        let vid = vid_usize as u32;
        if let Some(j) = shortlist_find_support_slot_ssot(support_ids, k_sup, vid) {
            support_logits[j] = z;
        } else {
            (m_out, s_out) =
                shortlist_scan_outside_lse_step_ssot(z, m_out, s_out, temperature, greedy);
            let cand_gumbel = if crate::generated_low_ir::sampling_is_greedy_mode_1114_ir(greedy) {
                0.0
            } else {
                clzll_gumbel_f32(splitmix64_counter(seed, step, row, vid)) as f64
            };
            if shortlist_outside_candidate_beats_ssot(
                z,
                cand_gumbel,
                vid,
                best_logit,
                best_gumbel,
                best_tok,
                temperature,
                greedy,
            ) {
                best_logit = z;
                best_gumbel = cand_gumbel;
                best_tok = vid;
            }
        }
        vid_usize += 1;
    }

    let best_key = if crate::generated_low_ir::shortlist_is_sentinel_tok_1114_ir(
        best_tok as u64,
        u32::MAX as u64,
    ) {
        f32::NEG_INFINITY
    } else if crate::generated_low_ir::sampling_is_greedy_mode_1114_ir(greedy) {
        best_logit
    } else {
        (shortlist_common_ref_scaled_delta_ssot(best_logit, m_out, temperature) + best_gumbel)
            as f32
    };

    ShortlistOutsideSummary {
        support_logits,
        m_out,
        s_out: s_out as f32,
        best_key,
        best_tok,
    }
}

/// Exact 17-way Leviathan rejection verification from a [`ShortlistOutsideSummary`] (#317 Track 1).
///
/// Uses only the 16 shortlist logits + `(m_out, s_out, best_tok)` (zero `[M, V]` logit DRAM):
/// - When `temperature <= 0.0`, performs `0-ULP` exact greedy argmax across the 16 shortlist
///   tokens and the outside winner `best_tok`, matching Solo Greedy `100%`.
/// - When `temperature > 0.0`, normalizes both inside and outside weights against the common
///   raw-logit maximum `m_all` via Lean-generated `shortlist_common_ref_scaled_delta_ssot` (`#900`),
///   computes exact `Z_r`, accepts `draft_tok` iff `u_accept * q_d < p_d`, and on rejection
///   resamples from the exact 17-way residual distribution (`16` shortlist tokens plus collapsed
///   outside representative `best_tok`, backed by `SpecVerify.lean::shortlist_single_pass_residual_mass_eq_full`).
pub fn shortlist_leviathan_verify(
    summary: &ShortlistOutsideSummary,
    support_ids: &[u32],
    support_q: &[f64],
    draft_idx: usize,
    temperature: f32,
    u_accept: f64,
    u_resample: f64,
) -> (bool, u32) {
    use crate::generated_spec::shortlist_common_ref_scaled_delta_ssot;

    // Issue #998 (`shortlist_support_partition_preserves_all_scanned_998`):
    // Use the exact same support length as `shortlist_single_pass_scan` (`min(support_ids.len(), 16)`),
    // independent of `support_q.len()`. Missing `support_q[j]` entries default to `0.0` so no
    // scanned support candidate can ever disappear from verification.
    let k_sup =
        crate::generated_low_ir::shortlist_support_len_998_ir(support_ids.len() as u64) as usize;
    let greedy = !temperature.is_finite() || temperature <= 0.0;
    if crate::generated_low_ir::sampling_is_greedy_mode_1114_ir(greedy) {
        let mut best_v = summary.best_key;
        let mut best_id = summary.best_tok;
        let mut j = 0usize;
        while crate::generated_low_ir::shortlist_loop_continue_995_ir(j as u64, k_sup as u64) {
            let id = support_ids[j];
            let v = summary.support_logits[j];
            if crate::generated_low_ir::shortlist_strictly_better_tiebreak_1114_ir(
                v > best_v,
                v == best_v,
                id as u64,
                best_id as u64,
            ) {
                best_v = v;
                best_id = id;
            }
            j += 1;
        }
        let draft_tok = if crate::generated_low_ir::shortlist_draft_in_support_995_ir(
            draft_idx as u64,
            k_sup as u64,
        ) {
            support_ids[draft_idx]
        } else {
            u32::MAX
        };
        return (best_id == draft_tok && draft_tok != u32::MAX, best_id);
    }

    let mut m_all = summary.m_out;
    let mut j = 0usize;
    while crate::generated_low_ir::shortlist_loop_continue_995_ir(j as u64, k_sup as u64) {
        let z = summary.support_logits[j];
        if crate::generated_low_ir::shortlist_logit_updates_max_1114_ir(z > m_all) {
            m_all = z;
        }
        j += 1;
    }
    let out_w = if crate::generated_low_ir::shortlist_outside_mass_valid_1114_ir(
        summary.m_out.is_finite(),
        summary.s_out > 0.0,
    ) {
        (summary.s_out as f64)
            * shortlist_common_ref_scaled_delta_ssot(summary.m_out, m_all, temperature).exp()
    } else {
        0.0
    };
    let mut sup_w = [0.0f64; SHORTLIST_K_SUP];
    let mut z_total = out_w;
    let mut j = 0usize;
    while crate::generated_low_ir::shortlist_loop_continue_995_ir(j as u64, k_sup as u64) {
        let z = summary.support_logits[j];
        if crate::generated_low_ir::shortlist_logit_is_finite_1114_ir(z.is_finite()) {
            let w = shortlist_common_ref_scaled_delta_ssot(z, m_all, temperature).exp();
            sup_w[j] = w;
            z_total += w;
        }
        j += 1;
    }
    if crate::generated_low_ir::shortlist_z_total_invalid_1114_ir(
        z_total <= 0.0,
        z_total.is_finite(),
    ) {
        return (false, summary.best_tok);
    }
    let inv_z = 1.0 / z_total;
    if crate::generated_low_ir::shortlist_draft_in_support_995_ir(draft_idx as u64, k_sup as u64) {
        let p_d = sup_w[draft_idx] * inv_z;
        let q_d = if crate::generated_low_ir::shortlist_q_slot_in_bounds_998_ir(
            draft_idx as u64,
            support_q.len() as u64,
        ) {
            support_q[draft_idx]
        } else {
            0.0
        };
        if crate::generated_low_ir::leviathan_accept_draft_1114_ir(q_d > 0.0, u_accept * q_d < p_d)
        {
            return (true, support_ids[draft_idx]);
        }
    }

    // 17-way residual resampling: 16 shortlist residuals + 1 collapsed outside mass `p_out`.
    let mut res_w = [0.0f64; SHORTLIST_K_SUP + 1];
    let mut res_sum = 0.0;
    let mut j = 0usize;
    while crate::generated_low_ir::shortlist_loop_continue_995_ir(j as u64, k_sup as u64) {
        let p_j = sup_w[j] * inv_z;
        let q_j = if crate::generated_low_ir::shortlist_q_slot_in_bounds_998_ir(
            j as u64,
            support_q.len() as u64,
        ) {
            support_q[j]
        } else {
            0.0
        };
        let diff = p_j - q_j;
        if crate::generated_low_ir::leviathan_residual_mass_positive_1114_ir(diff > 0.0) {
            res_w[j] = diff;
            res_sum += diff;
        }
        j += 1;
    }
    let p_out = out_w * inv_z;
    if crate::generated_low_ir::shortlist_outside_residual_active_1114_ir(
        p_out > 0.0,
        summary.best_tok as u64,
        u32::MAX as u64,
    ) {
        res_w[SHORTLIST_K_SUP] = p_out;
        res_sum += p_out;
    }
    if crate::generated_low_ir::leviathan_residual_fallback_required_1114_ir(res_sum <= 0.0) {
        let target_tok = if crate::generated_low_ir::shortlist_has_valid_tok_1114_ir(
            summary.best_tok as u64,
            u32::MAX as u64,
        ) {
            summary.best_tok
        } else {
            support_ids.first().copied().unwrap_or(u32::MAX)
        };
        return (false, target_tok);
    }

    let thresh = u_resample * res_sum;
    let mut cdf = 0.0;
    let mut j = 0usize;
    while crate::generated_low_ir::shortlist_loop_continue_995_ir(j as u64, k_sup as u64) {
        cdf += res_w[j];
        if crate::generated_low_ir::shortlist_cdf_bucket_selected_1114_ir(
            res_w[j] > 0.0,
            thresh <= cdf,
        ) {
            return (false, support_ids[j]);
        }
        j += 1;
    }
    if crate::generated_low_ir::shortlist_outside_bucket_selected_1114_ir(
        res_w[SHORTLIST_K_SUP] > 0.0,
    ) {
        return (false, summary.best_tok);
    }
    (
        false,
        support_ids.first().copied().unwrap_or(summary.best_tok),
    )
}

/// Configuration for a zero-sync tail-grafted MTP verification tree (`#442` Track 3).
///
/// Builds a compact branching root (`root_width` siblings × `branch_depth` depth) with a linear
/// tail grafted onto the highest-probability branch, strictly bounded to `<= max_verify_batch`
/// total nodes (mirroring Lean 4 `SpecVerify::tail_grafted_tree_nodes_bounded`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailGraftedTreeConfig {
    pub root_width: usize,
    pub branch_depth: usize,
    pub tail_len: usize,
    pub max_verify_batch: usize,
}

impl Default for TailGraftedTreeConfig {
    fn default() -> Self {
        Self {
            root_width: crate::generated_low_ir::tree_cfg_default_root_width_1008_ir() as usize,
            branch_depth: crate::generated_low_ir::tree_cfg_default_branch_depth_1008_ir() as usize,
            tail_len: crate::generated_low_ir::tree_cfg_default_tail_len_1008_ir() as usize,
            max_verify_batch: crate::generated_low_ir::tree_cfg_default_max_verify_batch_1008_ir()
                as usize,
        }
    }
}

/// One node in a [`TailGraftedTree`].
#[derive(Debug, Clone, PartialEq)]
pub struct TreeNode {
    pub token: u32,
    pub parent: Option<usize>,
    /// Draft probability `q(token | parent)` used for exact tree rejection sampling.
    pub draft_prob: f64,
    pub depth: usize,
}

/// Zero-sync tail-grafted MTP verification tree (`nodes.len() <= max_verify_batch`).
#[derive(Debug, Clone)]
pub struct TailGraftedTree {
    pub nodes: Vec<TreeNode>,
}

impl TailGraftedTree {
    /// Build a bounded tail-grafted tree from:
    /// - `root_token`: already-accepted current token (node 0, depth 0)
    /// - `branches`: up to `cfg.root_width` branches, each a sequence of `(token, draft_prob)`
    /// - `tail`: linear continuation grafted onto branch 0's leaf
    ///
    /// Strictly enforces `nodes.len() <= cfg.max_verify_batch.max(1)`.
    pub fn build(
        root_token: u32,
        branches: &[&[(u32, f64)]],
        tail: &[(u32, f64)],
        cfg: TailGraftedTreeConfig,
    ) -> Self {
        let cap =
            crate::generated_low_ir::tree_verify_cap_995_ir(cfg.max_verify_batch as u64) as usize;
        let mut nodes = Vec::with_capacity(cap);
        nodes.push(TreeNode {
            token: root_token,
            parent: None,
            draft_prob: 1.0,
            depth: 0,
        });

        let mut primary_leaf = 0usize;
        let width = crate::generated_low_ir::tree_root_width_995_ir(
            cfg.root_width as u64,
            branches.len() as u64,
        ) as usize;
        let mut b_idx = 0usize;
        while crate::generated_low_ir::sampling_index_continue_995_ir(b_idx as u64, width as u64) {
            let branch = branches[b_idx];
            let mut parent = 0usize;
            let mut d = 0usize;
            while crate::generated_low_ir::tree_branch_step_continue_995_ir(
                d as u64,
                branch.len() as u64,
                cfg.branch_depth as u64,
                nodes.len() as u64,
                cap as u64,
            ) {
                let (tok, q) = branch[d];
                let idx = nodes.len();
                nodes.push(TreeNode {
                    token: tok,
                    parent: Some(parent),
                    draft_prob: q.clamp(1e-9, 1.0),
                    depth: crate::generated_low_ir::tree_child_depth_995_ir(0, d as u64) as usize,
                });
                parent = idx;
                if crate::generated_low_ir::curvek_is_zero_r2_ir(b_idx as u64) {
                    primary_leaf = idx;
                }
                d += 1;
            }
            b_idx += 1;
        }

        // Graft linear tail onto the primary branch's leaf while within verify batch `cap`.
        let mut parent = primary_leaf;
        let base_depth = nodes[parent].depth;
        let mut offset = 0usize;
        while crate::generated_low_ir::tree_branch_step_continue_995_ir(
            offset as u64,
            tail.len() as u64,
            cfg.tail_len as u64,
            nodes.len() as u64,
            cap as u64,
        ) {
            let (tok, q) = tail[offset];
            let idx = nodes.len();
            nodes.push(TreeNode {
                token: tok,
                parent: Some(parent),
                draft_prob: q.clamp(1e-9, 1.0),
                depth: crate::generated_low_ir::tree_child_depth_995_ir(
                    base_depth as u64,
                    offset as u64,
                ) as usize,
            });
            parent = idx;
            offset += 1;
        }

        Self { nodes }
    }

    /// Direct children indices of `node_idx`, preserving sibling priority order.
    pub fn children_of(&self, node_idx: usize) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                let (has_parent, parent_idx) = n.parent.map_or((0u64, 0u64), |p| (1u64, p as u64));
                if crate::generated_low_ir::tree_node_has_parent_1008_ir(
                    has_parent,
                    parent_idx,
                    node_idx as u64,
                ) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Outcome of exact single-pass tree traversal verification (`#442` Track 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyResult {
    /// Emitted tokens along the accepted tree path + final bonus/resampled target token.
    pub emitted: Vec<u32>,
    /// Index of the deepest accepted node in `tree.nodes` (used for KV/GDN rollback).
    pub accepted_node_idx: usize,
    /// Number of drafted tokens accepted (`emitted.len() - 1`).
    pub accepted_drafts: usize,
}

/// Exact Tree Traversal Verification (`#442` Track 3):
/// - **Greedy (`cfg.is_greedy()`):** checks sibling children against exact `argmax(target_logits)`
///   for `0-ULP` equivalence with solo greedy decode (including sibling branch recovery).
/// - **Sampling (`T > 0`):** runs sequential multi-sibling Leviathan residual rejection sampling
///   so the marginal distribution at every depth equals `truncated_distribution(target_logits, cfg)`
///   with `0.00%` distortion.
pub fn verify_exact_tree_traversal(
    tree: &TailGraftedTree,
    target_logits_per_node: &[&[f32]],
    cfg: SamplingConfig,
    step_seed: u64,
) -> TreeVerifyResult {
    assert_eq!(
        tree.nodes.len(),
        target_logits_per_node.len(),
        "target_logits_per_node must match tree.nodes.len()"
    );
    let mut cur_node = 0usize;
    let mut emitted = Vec::with_capacity(tree.nodes.len() + 1);
    let mut accepted_drafts = 0usize;
    let mut subkey = 0u64;

    while crate::generated_low_ir::tree_traversal_active_995_ir(
        cur_node as u64,
        tree.nodes.len() as u64,
    ) {
        let target_dist = truncated_distribution(target_logits_per_node[cur_node], cfg);
        let children = tree.children_of(cur_node);

        if !crate::generated_low_ir::tree_has_children_1021_ir(children.len() as u64) {
            // Reached a verified leaf: emit exact bonus token from target distribution.
            let u = counter_uniform_f64(cfg.seed, step_seed, subkey);
            let (bonus, _) = sample_from_sparse(&target_dist, u);
            emitted.push(bonus);
            return TreeVerifyResult {
                emitted,
                accepted_node_idx: cur_node,
                accepted_drafts,
            };
        }

        if crate::generated_low_ir::sampling_is_greedy_bits_1008_ir(
            u64::from(cfg.temperature.is_finite()),
            u64::from(cfg.temperature > 0.0),
        ) {
            let target_tok = target_dist[0].0;
            let mut greedy_slot_plus1 = 0u64;
            let mut gi = 0usize;
            while crate::generated_low_ir::sampling_index_continue_995_ir(
                gi as u64,
                children.len() as u64,
            ) {
                if crate::generated_low_ir::tree_child_token_matches_1021_ir(
                    tree.nodes[children[gi]].token as u64,
                    target_tok as u64,
                ) {
                    greedy_slot_plus1 = (gi + 1) as u64;
                    break;
                }
                gi += 1;
            }
            if crate::generated_low_ir::tree_step_accepted_1021_ir(greedy_slot_plus1) {
                let slot = crate::generated_low_ir::tree_step_child_slot_1021_ir(greedy_slot_plus1)
                    as usize;
                let hit_child = children[slot];
                emitted.push(tree.nodes[hit_child].token);
                accepted_drafts = crate::generated_low_ir::tree_step_next_drafts_1021_ir(
                    accepted_drafts as u64,
                    greedy_slot_plus1,
                ) as usize;
                cur_node = crate::generated_low_ir::tree_step_next_node_1021_ir(
                    cur_node as u64,
                    hit_child as u64,
                    greedy_slot_plus1,
                ) as usize;
                continue;
            }
            emitted.push(target_tok);
            return TreeVerifyResult {
                emitted,
                accepted_node_idx: cur_node,
                accepted_drafts,
            };
        }

        // Exact sequential conditioning for a deterministic zero-sync sibling set `{c_1, ..., c_w}`:
        // Accept sibling `d_tok` with probability `p_rem(d_tok)`; on rejection, condition on
        // `X != d_tok` (zero `p_rem(d_tok)` and renormalize). By the chain rule of conditional
        // probability, `P(emit = t) = p(t)` identically for every token `t` (0.00% distortion).
        let mut p_rem = target_dist;
        let mut accepted_slot_plus1 = 0u64;
        let mut ci = 0usize;
        while crate::generated_low_ir::sampling_index_continue_995_ir(
            ci as u64,
            children.len() as u64,
        ) {
            let child_idx = children[ci];
            let d_tok = tree.nodes[child_idx].token;
            let p_d = sparse_prob(&p_rem, d_tok).clamp(0.0, 1.0);
            let u_acc = counter_uniform_f64(cfg.seed, step_seed, subkey);
            subkey += 1;
            if crate::generated_low_ir::tree_stochastic_accept_1021_ir(
                u_acc.to_bits(),
                p_d.to_bits(),
            ) {
                accepted_slot_plus1 = (ci + 1) as u64;
                break;
            }
            // Condition `p_rem` on `X != d_tok` and renormalize.
            let mut z = 0.0f64;
            let mut pi = 0usize;
            while crate::generated_low_ir::sampling_index_continue_995_ir(
                pi as u64,
                p_rem.len() as u64,
            ) {
                if crate::generated_low_ir::tree_child_token_matches_1021_ir(
                    p_rem[pi].0 as u64,
                    d_tok as u64,
                ) {
                    p_rem[pi].1 = 0.0;
                }
                z += p_rem[pi].1;
                pi += 1;
            }
            if crate::generated_low_ir::sampling_positive_finite_f64_bits_1013_ir(
                z.to_bits(),
                f64::MAX.to_bits(),
            ) {
                let inv_z = 1.0 / z;
                let mut ri = 0usize;
                while crate::generated_low_ir::sampling_index_continue_995_ir(
                    ri as u64,
                    p_rem.len() as u64,
                ) {
                    p_rem[ri].1 *= inv_z;
                    ri += 1;
                }
            }
            ci += 1;
        }

        if crate::generated_low_ir::tree_step_accepted_1021_ir(accepted_slot_plus1) {
            let slot =
                crate::generated_low_ir::tree_step_child_slot_1021_ir(accepted_slot_plus1) as usize;
            let hit_child = children[slot];
            emitted.push(tree.nodes[hit_child].token);
            accepted_drafts = crate::generated_low_ir::tree_step_next_drafts_1021_ir(
                accepted_drafts as u64,
                accepted_slot_plus1,
            ) as usize;
            cur_node = crate::generated_low_ir::tree_step_next_node_1021_ir(
                cur_node as u64,
                hit_child as u64,
                accepted_slot_plus1,
            ) as usize;
        } else {
            let u_res = counter_uniform_f64(cfg.seed, step_seed, subkey);
            let (tok, _) = sample_from_sparse(&p_rem, u_res);
            emitted.push(tok);
            return TreeVerifyResult {
                emitted,
                accepted_node_idx: cur_node,
                accepted_drafts,
            };
        }
    }
    TreeVerifyResult {
        emitted,
        accepted_node_idx: cur_node,
        accepted_drafts,
    }
}

/// Issue #715 (`kindlingai/tessera#2848` clean-room design):
/// Exact `0-TV` Dirac point-mass suffix verification step (`q = δ_{draft_tok}`).
///
/// - When `target_p` is greedy (`[(argmax, 1.0)]`), accepts iff `draft_tok == argmax` and
///   otherwise emits `argmax` (`0-ULP` exact).
/// - When `T > 0`, accepts `draft_tok` iff `u_accept < p(draft_tok)`; on rejection, resamples
///   from the exact conditional residual `r(v) = p(v) / (1 - p(draft_tok))` for `v != draft_tok`.
///   Proved `0-TV` (`P(emit = v) == p(v)` for all `v`) in `SpecVerify.lean::dirac_suffix_and_draft_temp_cap_zero_tv_715`.
pub fn dirac_suffix_verify_step(
    target_p: &[(u32, f64)],
    draft_tok: u32,
    u_accept: f64,
    u_resample: f64,
) -> (bool, u32) {
    let dirac_q = [(draft_tok, 1.0f64)];
    let sup_len = crate::generated_low_ir::dirac_suffix_support_len_1008_ir() as usize;
    leviathan_verify_step(
        target_p,
        &dirac_q[..sup_len],
        draft_tok,
        u_accept,
        u_resample,
    )
}

/// Issue #715 (`kindlingai/tessera#2850` & `ashhart/TensorFold#7467` clean-room design):
/// `0-TV` EMA confidence-gated `draft_temp_cap` controller separating draft proposal temperature
/// `T_draft = min(T_target, T_cap(c_ema))` from exact target verification temperature `T_target`.
///
/// Default `base_cap = 0.0` disables temperature capping (zero behavior change).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftTempCapController {
    /// Base draft temperature cap (`<= 0.0` = disabled).
    pub base_cap: f32,
    /// Continuous EMA of draft acceptance/confidence in `[0.0, 1.0]`.
    pub ema_conf: f32,
    /// EMA smoothing factor in `(0.0, 1.0]`.
    pub alpha: f32,
}

impl Default for DraftTempCapController {
    fn default() -> Self {
        Self {
            base_cap: 0.0,
            ema_conf: (crate::generated_low_ir::draft_temp_default_conf_pct_1008_ir() as f32)
                * 0.01f32,
            alpha: (crate::generated_low_ir::draft_temp_default_alpha_pct_1008_ir() as f32)
                * 0.01f32,
        }
    }
}

impl DraftTempCapController {
    pub fn new(base_cap: f32) -> Self {
        Self {
            base_cap,
            ema_conf: (crate::generated_low_ir::draft_temp_default_conf_pct_1008_ir() as f32)
                * 0.01f32,
            alpha: (crate::generated_low_ir::draft_temp_default_alpha_pct_1008_ir() as f32)
                * 0.01f32,
        }
    }

    /// Computes effective proposal temperature `T_draft = min(T_target, T_cap(ema_conf))`:
    /// as `ema_conf -> 1.0`, `T_cap -> T_target` (avoiding over-sharpening on high-confidence
    /// streams); on low-confidence high-entropy streams, `T_cap -> base_cap`.
    #[inline]
    pub fn effective_draft_temp(&self, target_temp: f32) -> f32 {
        if crate::generated_low_ir::draft_temp_cap_disabled_1008_ir(
            u64::from(self.base_cap > 0.0),
            u64::from(target_temp.is_finite()),
            u64::from(target_temp > 0.0),
        ) {
            return target_temp;
        }
        let c = self.ema_conf.clamp(0.0, 1.0);
        let ramped_cap = self.base_cap + (target_temp - self.base_cap).max(0.0) * c;
        target_temp.min(ramped_cap).max(1e-4)
    }

    /// Updates `ema_conf` from a speculative cycle `(drafted, accepted)`.
    #[inline]
    pub fn observe_acceptance(&mut self, drafted: usize, accepted: usize) {
        if !crate::generated_low_ir::draft_temp_observe_valid_1008_ir(drafted as u64) {
            return;
        }
        let clamped = crate::generated_low_ir::draft_temp_accepted_clamped_1008_ir(
            accepted as u64,
            drafted as u64,
        );
        let rate = (clamped as f32) / (drafted as f32);
        let a = self.alpha.clamp(0.01, 1.0);
        self.ema_conf = ((1.0 - a) * self.ema_conf + a * rate).clamp(0.0, 1.0);
    }
}

/// Coupled deterministic `(seed, step)` draft-temperature-capped verification step (`0-TV`).
///
/// Proposes from `draft_logits` at `draft_temp = ctrl.effective_draft_temp(target_cfg.temperature)`
/// and verifies against `target_logits` at `target_cfg.temperature` using exact Leviathan
/// rejection sampling. Because `seed`/`step` are counter-keyed, `C = 1 == C = 64` identically!
pub fn coupled_draft_temp_verify_step(
    target_logits: &[f32],
    draft_logits: &[f32],
    target_cfg: SamplingConfig,
    draft_temp: f32,
    seed: u64,
    step: u64,
) -> (bool, u32) {
    let target_p = truncated_distribution(target_logits, target_cfg);
    if crate::generated_low_ir::sampling_is_greedy_bits_1008_ir(
        u64::from(target_cfg.temperature.is_finite()),
        u64::from(target_cfg.temperature > 0.0),
    ) {
        let draft_q = truncated_distribution(draft_logits, target_cfg);
        let draft_tok = draft_q[0].0;
        let target_tok = target_p[0].0;
        return (draft_tok == target_tok, target_tok);
    }
    let draft_cfg = SamplingConfig {
        temperature: draft_temp,
        ..target_cfg
    };
    let draft_q = truncated_distribution(draft_logits, draft_cfg);
    let u_draft = counter_uniform_f64(
        seed,
        step,
        crate::generated_low_ir::coupled_verify_subkey_1008_ir(0),
    );
    let u_accept = counter_uniform_f64(
        seed,
        step,
        crate::generated_low_ir::coupled_verify_subkey_1008_ir(1),
    );
    let u_resample = counter_uniform_f64(
        seed,
        step,
        crate::generated_low_ir::coupled_verify_subkey_1008_ir(2),
    );
    let (draft_tok, _) = sample_from_sparse(&draft_q, u_draft);
    leviathan_verify_step(&target_p, &draft_q, draft_tok, u_accept, u_resample)
}

#[cfg(test)]
#[path = "spec_sampling_tests.rs"]
mod spec_sampling_tests_host;
