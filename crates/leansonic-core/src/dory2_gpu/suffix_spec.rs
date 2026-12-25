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
use crate::generated_spec::{DORY2_MAX_GAMMA_1447V2_SSOT, DORY2_SUFFIX_MIN_MATCH_1447V2_SSOT};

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
}
