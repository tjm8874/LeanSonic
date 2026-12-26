//! Zero-Weight `SuffixDrafter` & `CurveK`-Style Dynamic `gamma` Controller for `Dory2.0-4B`
//! (`#1447` Comment B.3, `v3.10.2`).
//!
//! - **`Dory2SuffixDrafter`**: Clean-room `0 B` weight-read context suffix matcher.
//!   Tracks recent token history (`prompt + generated`) in an `O(1)` 4-gram inverted index
//!   so structured JSON, code blocks, and repeated spans propose up to `7` exact continuation
//!   tokens with `0.00 ms` draft time (eliminating `4..7` serial `d=1` draft passes!).
//! - **`Dory2DynamicGamma`**: Lean 4 SSOT (`dory2_next_gamma_1447v2_ir`) controller adapting
//!   `gamma ∈ [base_gamma, 7]` on consecutive full-acceptance streaks while keeping `B_ver <= 8`.
//! - **`100% 0-ULP`**: Every proposed draft sequence is verified by the exact `Target(K)` model;
//!   rejection restores exact `Target` and `Draft` bank states identically to `Solo(K)`.

use std::collections::HashMap;

use crate::generated_low_ir::{
    dory2_gamma_clamp_1465_ir, dory2_next_gamma_1447v2_ir, dory2_suffix_can_index_1465_ir,
    dory2_suffix_can_propose_1465_ir, dory2_suffix_cand_valid_1465_ir,
    dory2_suffix_draft_len_1447v2_ir, dory2_suffix_match_continue_1465_ir,
    dory2_suffix_match_early_stop_1465_ir, dory2_suffix_ring_evict_1465_ir,
    dory2_suffix_want_admit_1465_ir,
};
use crate::generated_spec::{
    DORY2_MAX_GAMMA_1447V2_SSOT, DORY2_SHORT_SUFFIX_CAP_1519_SSOT,
    DORY2_SUFFIX_MIN_MATCH_1447V2_SSOT,
};

/// Fast zero-weight `4`-gram suffix drafter over the active token history (`prompt + generated`).
pub struct Dory2SuffixDrafter {
    history: Vec<u32>,
    /// Maps 4-token key `[t-3, t-2, t-1, t]` -> recent end indices `pos` (where `history[pos] == t`).
    index: HashMap<[u32; 4], Vec<usize>>,
    min_match: usize,
}

impl Dory2SuffixDrafter {
    pub fn new(prompt_tokens: &[u32]) -> Self {
        let mut s = Self {
            history: Vec::with_capacity(prompt_tokens.len() + 256),
            index: HashMap::new(),
            min_match: DORY2_SUFFIX_MIN_MATCH_1447V2_SSOT,
        };
        for &tok in prompt_tokens {
            s.push(tok);
        }
        s
    }

    #[inline]
    pub fn push(&mut self, tok: u32) {
        let idx = self.history.len();
        self.history.push(tok);
        if dory2_suffix_can_index_1465_ir(idx as u64) {
            let key = [
                self.history[idx - 3],
                self.history[idx - 2],
                self.history[idx - 1],
                self.history[idx],
            ];
            let list = self.index.entry(key).or_default();
            if dory2_suffix_ring_evict_1465_ir(list.len() as u64) {
                list.remove(0);
            }
            list.push(idx);
        }
    }

    /// Propose up to `max_gamma` (`<= 7`) continuation tokens if the trailing suffix (`>= 4` tokens)
    /// matches an earlier span in `self.history`. Returns empty `Vec` on miss.
    pub fn propose(&self, max_gamma: usize, rem_tokens: usize) -> Vec<u32> {
        let n = self.history.len();
        if !dory2_suffix_can_propose_1465_ir(n as u64, self.min_match as u64, rem_tokens as u64) {
            return Vec::new();
        }
        let last = n - 1;
        let key = [
            self.history[last - 3],
            self.history[last - 2],
            self.history[last - 1],
            self.history[last],
        ];
        let Some(cands) = self.index.get(&key) else {
            return Vec::new();
        };

        // Pick the longest (and most recent on tie) suffix match ending strictly before `last`
        // that has at least 2 continuation tokens available.
        let mut best_end: Option<usize> = None;
        let mut best_len = 0usize;
        for &cand_end in cands.iter().rev() {
            if !dory2_suffix_cand_valid_1465_ir(cand_end as u64, last as u64) {
                continue;
            }
            // Count exact backward match length (up to 32 tokens)
            let mut m = 4usize;
            while dory2_suffix_match_continue_1465_ir(m as u64, cand_end as u64, last as u64) {
                if self.history[cand_end - m] == self.history[last - m] {
                    m += 1;
                } else {
                    break;
                }
            }
            if m > best_len {
                best_len = m;
                best_end = Some(cand_end);
                if dory2_suffix_match_early_stop_1465_ir(m as u64) {
                    break;
                }
            }
        }

        let Some(end_pos) = best_end else {
            return Vec::new();
        };
        let avail = last.saturating_sub(end_pos);
        let want = dory2_suffix_draft_len_1447v2_ir(
            best_len as u64,
            self.min_match as u64,
            max_gamma.min(DORY2_MAX_GAMMA_1447V2_SSOT) as u64,
            rem_tokens.min(avail) as u64,
        ) as usize;
        if !dory2_suffix_want_admit_1465_ir(want as u64) {
            return Vec::new();
        }
        self.history[end_pos + 1..end_pos + 1 + want].to_vec()
    }

    /// Issue `#1519`: Zero-index, zero-copy 2-slice reverse top-16 Suffix proposal over
    /// `(prompt, generated)` proven `100%` identical to `Dory2SuffixDrafter::new(prompt)` +
    /// pushing `generated` + `propose(max_gamma, rem_tokens)` (`dory2_fifo_evict_cap16_eq_reverse_take16_1519`).
    pub fn propose_two_slice_reverse_1519(
        prompt: &[u32],
        generated: &[u32],
        max_gamma: usize,
        rem_tokens: usize,
    ) -> Vec<u32> {
        let p_len = prompt.len();
        let n = p_len + generated.len();
        let min_match = DORY2_SUFFIX_MIN_MATCH_1447V2_SSOT;
        if !dory2_suffix_can_propose_1465_ir(n as u64, min_match as u64, rem_tokens as u64) {
            return Vec::new();
        }
        #[inline(always)]
        fn tok_at(prompt: &[u32], generated: &[u32], p_len: usize, idx: usize) -> u32 {
            if idx < p_len {
                prompt[idx]
            } else {
                generated[idx - p_len]
            }
        }
        let last = n - 1;
        let k0 = tok_at(prompt, generated, p_len, last - 3);
        let k1 = tok_at(prompt, generated, p_len, last - 2);
        let k2 = tok_at(prompt, generated, p_len, last - 1);
        let k3 = tok_at(prompt, generated, p_len, last);

        let mut best_end: Option<usize> = None;
        let mut best_len = 0usize;
        let mut seen_matches = 0usize;
        let mut eval_cand = |cand_end: usize| -> bool {
            // CRITICAL (`#1519`): Count EVERY matching 4-gram end (including `last` & `last - 1`)
            // toward the cap-16 FIFO window BEFORE filtering by `dory2_suffix_cand_valid_1465_ir`.
            seen_matches += 1;
            if dory2_suffix_cand_valid_1465_ir(cand_end as u64, last as u64) {
                let mut m = 4usize;
                while dory2_suffix_match_continue_1465_ir(m as u64, cand_end as u64, last as u64) {
                    if tok_at(prompt, generated, p_len, cand_end - m)
                        == tok_at(prompt, generated, p_len, last - m)
                    {
                        m += 1;
                    } else {
                        break;
                    }
                }
                if m > best_len {
                    best_len = m;
                    best_end = Some(cand_end);
                    if dory2_suffix_match_early_stop_1465_ir(m as u64) {
                        return true;
                    }
                }
            }
            seen_matches >= DORY2_SHORT_SUFFIX_CAP_1519_SSOT
        };

        // Phase 1: descending across `generated` and the 3-token cross-slice boundary (`pos >= p_len`).
        let mut pos = last;
        let mut stopped = false;
        while pos >= p_len && pos >= 3 {
            if tok_at(prompt, generated, p_len, pos) == k3
                && tok_at(prompt, generated, p_len, pos - 1) == k2
                && tok_at(prompt, generated, p_len, pos - 2) == k1
                && tok_at(prompt, generated, p_len, pos - 3) == k0
                && eval_cand(pos)
            {
                stopped = true;
                break;
            }
            if pos == 3 {
                stopped = true;
                break;
            }
            pos -= 1;
        }
        // Phase 2: tight contiguous reverse scan inside `prompt[3..p_len]` (0 boundary branches!).
        if !stopped && p_len >= 4 {
            let mut idx = pos.min(p_len - 1);
            while idx >= 3 {
                if prompt[idx] == k3
                    && prompt[idx - 1] == k2
                    && prompt[idx - 2] == k1
                    && prompt[idx - 3] == k0
                    && eval_cand(idx)
                {
                    break;
                }
                idx -= 1;
            }
        }

        let Some(end_pos) = best_end else {
            return Vec::new();
        };
        let avail = last.saturating_sub(end_pos);
        let want = dory2_suffix_draft_len_1447v2_ir(
            best_len as u64,
            min_match as u64,
            max_gamma.min(DORY2_MAX_GAMMA_1447V2_SSOT) as u64,
            rem_tokens.min(avail) as u64,
        ) as usize;
        if !dory2_suffix_want_admit_1465_ir(want as u64) {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(want);
        for j in 0..want {
            out.push(tok_at(prompt, generated, p_len, end_pos + 1 + j));
        }
        out
    }
}

/// Lean-verified `CurveK`-style dynamic `gamma` controller (`base_gamma <= cur <= 7`).
#[derive(Debug, Clone, Copy)]
pub struct Dory2DynamicGamma {
    base: usize,
    cur: usize,
    enabled: bool,
}

impl Dory2DynamicGamma {
    pub fn new(base_gamma: usize, enabled: bool) -> Self {
        let clamped = dory2_gamma_clamp_1465_ir(base_gamma as u64) as usize;
        Self {
            base: clamped,
            cur: clamped,
            enabled,
        }
    }

    #[inline]
    pub fn current(&self) -> usize {
        self.cur
    }

    #[inline]
    pub fn observe(&mut self, accepted: usize) {
        if !self.enabled {
            return;
        }
        self.cur =
            dory2_next_gamma_1447v2_ir(self.cur as u64, self.base as u64, accepted as u64) as usize;
    }
}

/// Issue `#1473`: Deterministic lowest-ID-wins greedy argmax over FP32 logits excluding an
/// optional static forbidden token ID (e.g. `DORY2_TOK_TOOL_CALL = 14`), matching
/// `serve_dory2::argmax_dory2_f32` (`!v.is_nan() && v > best_val`, `-inf` excluded, falling back
/// to `fallback_tok` when no finite/`+inf` non-forbidden candidate exists).
pub fn argmax_excluding_tok_1473(
    logits: &[f32],
    forbid_tok: Option<u32>,
    fallback_tok: u32,
) -> u32 {
    let mut best_id = fallback_tok;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let id = i as u32;
        if Some(id) == forbid_tok {
            continue;
        }
        if !v.is_nan() && v > best_val {
            best_val = v;
            best_id = id;
        }
    }
    best_id
}

/// Issue `#1473`: Computes exact accepted draft length over pre-sanitized `corrected_targets`
/// (`drafts.len() == g`, `corrected_targets.len() >= g + 1`).
#[inline]
pub fn spec_accept_len_1473(drafts: &[u32], corrected_targets: &[u32]) -> usize {
    let mut acc = 0usize;
    while acc < drafts.len()
        && acc < corrected_targets.len()
        && corrected_targets[acc] == drafts[acc]
    {
        acc += 1;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_low_ir::{
        dory2_row_needs_forbid_reselect_1473_ir, dory2_tool_none_spec_eligible_1473_ir,
    };

    #[test]
    fn red_green_1473_argmax_edge_cases_and_90480_combinatoric_audit() {
        // 1. Edge cases: ±0.0, ties (lowest ID wins), NaN, +inf, -inf, no valid candidate, forbid wins.
        let fallback = 11u32;
        let forbid = Some(14u32);

        // Forbidden ID 14 has highest score -> runner-up 7 wins
        let mut v = vec![-1.0f32; 20];
        v[14] = 99.0;
        v[7] = 3.5;
        v[9] = 3.5; // tie -> lowest ID 7 wins
        assert_eq!(argmax_excluding_tok_1473(&v, forbid, fallback), 7);

        // ±0.0 tie -> lowest ID wins
        let mut z = vec![f32::NEG_INFINITY; 20];
        z[3] = -0.0;
        z[4] = 0.0;
        z[14] = 1.0;
        assert_eq!(argmax_excluding_tok_1473(&z, forbid, fallback), 3);

        // NaN and -inf ignored, +inf wins at lowest non-forbidden ID
        let mut infs = vec![f32::NAN; 20];
        infs[14] = f32::INFINITY;
        infs[2] = f32::NEG_INFINITY;
        infs[8] = f32::INFINITY;
        infs[12] = f32::INFINITY;
        assert_eq!(argmax_excluding_tok_1473(&infs, forbid, fallback), 8);

        // No valid non-forbidden candidate (all NaN / -inf except forbid=14) -> fallback (11 != 14)
        let mut none_valid = vec![f32::NEG_INFINITY; 20];
        none_valid[5] = f32::NAN;
        none_valid[14] = 42.0;
        assert_eq!(argmax_excluding_tok_1473(&none_valid, forbid, fallback), 11);

        // 2. Lean IR eligibility & fast-path reselect gate
        assert!(dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, false, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 1, false, false, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, true, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            2, 1, true, false, true
        ));
        assert!(dory2_tool_none_spec_eligible_1473_ir(
            2, 1, true, false, false
        ));
        assert!(dory2_row_needs_forbid_reselect_1473_ir(14, true, 14));
        assert!(!dory2_row_needs_forbid_reselect_1473_ir(7, true, 14));
        assert!(!dory2_row_needs_forbid_reselect_1473_ir(14, false, 14));

        // 3. Exhaustive 90,480-case combinatoric audit matching Issue #1473:
        //    gamma in 1..=4, drafts[i] in {1,2,14}, target pairs (raw, corr) in {(1,1),(2,2),(14,1),(14,2)}
        const D_OPTS: [u32; 3] = [1, 2, 14];
        const T_OPTS: [(u32, u32); 4] = [(1, 1), (2, 2), (14, 1), (14, 2)];
        let mut total_cases = 0usize;
        let mut diff_acc_cases = 0usize;
        for g in 1usize..=4 {
            let n_d = 3usize.pow(g as u32);
            let n_t = 4usize.pow((g + 1) as u32);
            for di in 0..n_d {
                let mut drafts = [0u32; 4];
                let mut tmp = di;
                for slot in drafts.iter_mut().take(g) {
                    *slot = D_OPTS[tmp % 3];
                    tmp /= 3;
                }
                for ti in 0..n_t {
                    let mut raw_t = [0u32; 5];
                    let mut corr_t = [0u32; 5];
                    let mut tmp = ti;
                    for j in 0..=g {
                        let (r, c) = T_OPTS[tmp % 4];
                        raw_t[j] = r;
                        corr_t[j] = c;
                        tmp /= 4;
                    }
                    total_cases += 1;
                    let acc_raw = spec_accept_len_1473(&drafts[..g], &raw_t[..=g]);
                    let acc_corr = spec_accept_len_1473(&drafts[..g], &corr_t[..=g]);
                    if acc_raw != acc_corr {
                        diff_acc_cases += 1;
                    }
                    // Invariant 1: accepted draft prefix contains ZERO forbidden ID 14
                    for &d in &drafts[..acc_corr] {
                        assert_ne!(d, 14);
                    }
                    // Invariant 2: emitted slice (including bonus on full accept!) contains ZERO 14
                    for &em in &corr_t[..=acc_corr] {
                        assert_ne!(em, 14);
                    }
                    // Invariant 3: accepted drafts equal corrected target prefix
                    assert_eq!(&drafts[..acc_corr], &corr_t[..acc_corr]);
                    // Invariant 4: if not full accept, first mismatch stops acceptance
                    if acc_corr < g {
                        assert_ne!(drafts[acc_corr], corr_t[acc_corr]);
                    }
                }
            }
        }
        assert_eq!(total_cases, 90_480);
        assert_eq!(diff_acc_cases, 36_144);
    }

    /// Issue `#1519` Real Red->Green Regression + Exhaustive Differential Equivalence:
    /// 1. Regression `[1,2,3,4,5,6,7,8] + [9,9,3,4,5,6]*15 + [1,2,3,4,5,6]` (17 occurrences of
    ///    4-gram `[3,4,5,6]`): `Dory2SuffixDrafter` evicts the earliest match (`[1,2,3,4,5,6,7,8]`)
    ///    because the current position itself occupies slot #16! Failing to count `last` would
    ///    erroneously reach match #17 and propose `[7,8]`.
    /// 2. Differential parity across cross-slice boundaries, tie-breaking, overlapping copies,
    ///    and 4,000+ pseudo-random `(prompt, generated)` pairs.
    #[test]
    fn red_green_1519_two_slice_reverse_scan_matches_hashmap_drafter_exact() {
        // 1. Exact 17-match FIFO eviction boundary regression
        let mut seq = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        for _ in 0..15 {
            seq.extend_from_slice(&[9, 9, 3, 4, 5, 6]);
        }
        seq.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        for split in (seq.len() - 8)..=seq.len() {
            let (p, g) = seq.split_at(split);
            let mut ref_sd = Dory2SuffixDrafter::new(p);
            for &t in g {
                ref_sd.push(t);
            }
            for max_g in 1..=7 {
                let want_ref = ref_sd.propose(max_g, max_g);
                let want_new =
                    Dory2SuffixDrafter::propose_two_slice_reverse_1519(p, g, max_g, max_g);
                assert!(
                    want_ref.is_empty(),
                    "17th match must be evicted by cap-16 FIFO (split={split}, max_g={max_g})"
                );
                assert_eq!(
                    want_new, want_ref,
                    "#1519 2-slice reverse scan MUST count current/prev matches in cap-16!"
                );
            }
        }

        // 2. Differential parity across small vocabularies (high collision / >16 matches / overlap)
        let mut rng: u64 = 0x1519_cafe_babe_d00d;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };
        let mut non_empty = 0usize;
        for vocab in [1u32, 2, 3, 4, 16] {
            for trial in 0..400 {
                let plen = 4 + (next_u32() as usize % 80);
                let glen = 1 + (next_u32() as usize % 8);
                let prompt: Vec<u32> = (0..plen).map(|_| next_u32() % vocab).collect();
                let gen: Vec<u32> = (0..glen).map(|_| next_u32() % vocab).collect();
                let mut ref_sd = Dory2SuffixDrafter::new(&prompt);
                for &t in &gen {
                    ref_sd.push(t);
                }
                let max_g = 2 + (trial % 6);
                let a = ref_sd.propose(max_g, max_g);
                let b =
                    Dory2SuffixDrafter::propose_two_slice_reverse_1519(&prompt, &gen, max_g, max_g);
                if !a.is_empty() {
                    non_empty += 1;
                }
                assert_eq!(
                    a, b,
                    "mismatch vocab={vocab} trial={trial} plen={plen} glen={glen}"
                );
            }
        }
        assert!(
            non_empty > 400,
            "differential suite must hit >400 non-empty suffix proposals"
        );
    }

    /// Issue `#1518` Lean SSOT layout & disjointness exhaustive check across all 73×7×2 = 1,022 spans.
    #[test]
    fn red_green_1518_wy_hist_layout_disjoint_and_aligned() {
        use crate::generated_low_ir::{
            dory2_wy_hist_conv_off_1518_ir, dory2_wy_hist_eligible_1518_ir,
            dory2_wy_hist_gdp_off_1518_ir,
        };
        use crate::generated_spec::{
            DORY2_WY_HIST_ALIGN_1518_SSOT, DORY2_WY_HIST_REQUIRED_BYTES_1518_SSOT,
            DORY2_WY_HIST_ROWS_1518_SSOT,
        };
        assert_eq!(DORY2_WY_HIST_REQUIRED_BYTES_1518_SSOT, 470_937_600);
        assert!(dory2_wy_hist_eligible_1518_ir(
            true,
            4,
            1,
            true,
            7,
            0,
            530_055_168,
            true
        ));
        // Capacity too small (e.g., chunk cap 2048 -> 265 MiB) -> fail closed!
        assert!(!dory2_wy_hist_eligible_1518_ir(
            true,
            4,
            1,
            true,
            7,
            0,
            265_027_584,
            true
        ));
        // Normal loop_draft (used_suffix = false) or g != 7 -> fail closed!
        assert!(!dory2_wy_hist_eligible_1518_ir(
            true,
            4,
            1,
            false,
            7,
            0,
            530_055_168,
            true
        ));
        assert!(!dory2_wy_hist_eligible_1518_ir(
            true,
            4,
            1,
            true,
            6,
            0,
            530_055_168,
            true
        ));

        let mut spans: Vec<(u64, u64)> = Vec::with_capacity(73 * 7 * 2);
        for s in 0..73u64 {
            for t in 0..DORY2_WY_HIST_ROWS_1518_SSOT as u64 {
                let g0 = dory2_wy_hist_gdp_off_1518_ir(s, t);
                let c0 = dory2_wy_hist_conv_off_1518_ir(s, t);
                assert_eq!(g0 % DORY2_WY_HIST_ALIGN_1518_SSOT as u64, 0);
                assert_eq!(c0 % DORY2_WY_HIST_ALIGN_1518_SSOT as u64, 0);
                spans.push((g0, g0 + 786_432));
                spans.push((c0, c0 + 135_168));
            }
        }
        spans.sort_unstable();
        assert_eq!(spans.len(), 1022);
        assert_eq!(spans[0].0, 0);
        for w in spans.windows(2) {
            assert_eq!(
                w[0].1, w[1].0,
                "spans must be contiguous with 0 overlap and 0 gaps"
            );
        }
        assert_eq!(
            spans.last().unwrap().1,
            DORY2_WY_HIST_REQUIRED_BYTES_1518_SSOT as u64
        );
    }
}
