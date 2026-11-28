//! Zero-weight suffix drafting and an online draft policy for Qwen3.8 speculative decode (#297).
//!
//! [`SuffixDrafter`] proposes the tokens that followed the latest earlier occurrence of the
//! current context suffix (prompt + generated tokens). It holds no weights, uses no GPU memory and
//! launches no kernels, so structured output, tool calls and code edits that repeat earlier text
//! get long drafts for free. [`DraftPolicy`] picks, per verify cycle, between a suffix draft and
//! the built-in MTP drafter at depth `1..=k_max`, from running acceptance and measured cycle times.
//!
//! Every draft is still checked by the target's greedy verify, which emits the target's own argmax
//! at the first mismatch, so the output equals plain greedy decode for any drafter (`0-ULP`;
//! `spec/LeanSonic/Proofs/SpecVerify.lean`).
//!
//! Attribution: the ideas of a suffix (n-gram) drafter combined with an adaptive draft policy are
//! credited to Basalt (<https://github.com/jesdga95/basalt>, MIT License, Copyright (c) jesdga95
//! and contributors) and Strata (<https://github.com/Niko1221/Strata>, MIT License, Copyright (c)
//! 2026 Niko1221 and the Strata contributors). This file is a clean-room implementation; no code
//! was copied. See `CREDITS.md`.

use std::collections::HashMap;

/// The longest draft one verify can check (`Q38_MAX_VERIFY_BATCH - 1`).
pub const MAX_SUFFIX_DRAFT: usize = 7;

/// n-gram orders tried longest first.
const ORDERS: [usize; 3] = [8, 4, 3];

/// Longest backward match measured for confidence.
const MAX_MATCH: usize = 32;

/// A suffix proposal: the continuation after the latest earlier occurrence of the context suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixProposal {
    pub tokens: Vec<u32>,
    /// Length of the matched suffix (`3..=MAX_MATCH`).
    pub match_len: usize,
}

/// Prompt + generated-token history with one `n-gram -> latest end` index per order.
///
/// An n-gram is indexed only once the token after it exists, so a lookup of the current suffix
/// always returns an earlier occurrence that has a continuation.
#[derive(Debug, Default, Clone)]
pub struct SuffixDrafter {
    history: Vec<u32>,
    index: [HashMap<u64, u32>; 3],
}

fn ngram_hash(tokens: &[u32]) -> u64 {
    // FNV-1a over the token ids; collisions are rejected by comparing the tokens.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_history(tokens: &[u32]) -> Self {
        let mut d = Self::new();
        d.extend(tokens);
        d
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    pub fn clear(&mut self) {
        self.history.clear();
        for m in &mut self.index {
            m.clear();
        }
    }

    pub fn push(&mut self, tok: u32) {
        let t = self.history.len();
        for (o, &n) in ORDERS.iter().enumerate() {
            if t >= n {
                let key = ngram_hash(&self.history[t - n..t]);
                self.index[o].insert(key, t as u32);
            }
        }
        self.history.push(tok);
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// Up to `max_len` tokens that followed the latest earlier occurrence of the longest
    /// matching suffix (orders 8, 4, 3), or `None` when no suffix of length 3 recurs.
    pub fn propose(&self, max_len: usize) -> Option<SuffixProposal> {
        let len = self.history.len();
        let max_len = max_len.min(MAX_SUFFIX_DRAFT);
        if max_len == 0 {
            return None;
        }
        for (o, &n) in ORDERS.iter().enumerate() {
            if len < n {
                continue;
            }
            let tail = &self.history[len - n..];
            let Some(&end) = self.index[o].get(&ngram_hash(tail)) else {
                continue;
            };
            let end = end as usize;
            if end < n || end >= len || self.history[end - n..end] != *tail {
                continue;
            }
            // Measure the real match length backwards (for confidence).
            let mut m = n;
            while m < MAX_MATCH && m < end && self.history[end - m - 1] == self.history[len - m - 1]
            {
                m += 1;
            }
            let stop = (end + max_len).min(len);
            return Some(SuffixProposal {
                tokens: self.history[end..stop].to_vec(),
                match_len: m,
            });
        }
        None
    }
}

/// The source of one verify cycle's drafts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftPlan {
    /// Chain the MTP drafter `k` times.
    Mtp(usize),
    /// Verify these suffix tokens.
    Suffix { tokens: Vec<u32>, tier: usize },
}

impl DraftPlan {
    pub fn drafts(&self) -> usize {
        match self {
            Self::Mtp(k) => *k,
            Self::Suffix { tokens, .. } => tokens.len(),
        }
    }
}

/// Suffix confidence tiers by match length: `3..=4`, `5..=7`, `8..=15`, `16+`.
const SUFFIX_TIERS: usize = 4;

fn suffix_tier(match_len: usize) -> usize {
    match match_len {
        0..=4 => 0,
        5..=7 => 1,
        8..=15 => 2,
        _ => 3,
    }
}

/// Relative cost of verifying `B = 1..=8` rows, from `forward_verify_tokens` on RTX PRO 5000
/// (5.9, 7.8, 10.75, 12.4, 17.0, 24.1, 29.5, 36.8 ms). Only a prior: measured cycle times replace it.
const VERIFY_REL: [f64; 8] = [1.0, 1.32, 1.82, 2.10, 2.88, 4.07, 5.0, 6.2];

/// Picks the draft source and depth per cycle by expected tokens per millisecond.
///
/// * MTP at depth `k` yields `1 + p1 + p1 p2 + ..` tokens, `pd` being the running conditional
///   acceptance of draft `d`.
/// * A suffix draft of `L` tokens yields `1 + q + q^2 + .. + q^L`, `q` being the running
///   per-token acceptance of its match-length tier.
/// * Cycle time is the running mean measured for that source and verify width, else the nearest
///   measured width scaled by [`VERIFY_REL`].
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    k_max: usize,
    mtp_accept: Vec<f64>,
    suffix_accept: [f64; SUFFIX_TIERS],
    /// `[source][B - 1]`: running cycle ms (`source 0` = MTP, `1` = suffix).
    cycle_ms: [[Option<f64>; 8]; 2],
}

impl DraftPolicy {
    const ALPHA: f64 = 0.1;
    const TIME_ALPHA: f64 = 0.2;

    pub fn new(k_max: usize) -> Self {
        let k_max = k_max.clamp(1, MAX_SUFFIX_DRAFT);
        Self {
            k_max,
            mtp_accept: (0..k_max)
                .map(|d| (0.8 - 0.1 * d as f64).max(0.3))
                .collect(),
            suffix_accept: [0.55, 0.7, 0.85, 0.92],
            cycle_ms: [[None; 8]; 2],
        }
    }

    pub fn k_max(&self) -> usize {
        self.k_max
    }

    fn time_ms(&self, source: usize, b: usize) -> f64 {
        let b = b.clamp(1, 8);
        if let Some(t) = self.cycle_ms[source][b - 1] {
            return t;
        }
        // Anchor on any measured width (same source first), scaled by the verify prior.
        let anchor = self.cycle_ms[source]
            .iter()
            .enumerate()
            .chain(self.cycle_ms[1 - source].iter().enumerate())
            .find_map(|(i, t)| t.map(|t| t / VERIFY_REL[i]))
            .unwrap_or(6.0);
        anchor * VERIFY_REL[b - 1]
    }

    fn mtp_tokens(&self, k: usize) -> f64 {
        let (mut e, mut run) = (1.0, 1.0);
        for &p in &self.mtp_accept[..k.min(self.mtp_accept.len())] {
            run *= p.clamp(0.0, 1.0);
            e += run;
        }
        e
    }

    fn suffix_tokens(&self, tier: usize, len: usize) -> f64 {
        let q = self.suffix_accept[tier].clamp(0.0, 1.0);
        let (mut e, mut run) = (1.0, 1.0);
        for _ in 0..len {
            run *= q;
            e += run;
        }
        e
    }

    /// The plan for the next cycle, at most `cap` drafts (`>= 1`).
    pub fn choose(&self, suffix: Option<&SuffixProposal>, cap: usize) -> DraftPlan {
        let cap = cap.clamp(1, MAX_SUFFIX_DRAFT);
        let mut best = DraftPlan::Mtp(1);
        let mut best_rate = self.mtp_tokens(1) / self.time_ms(0, 2);
        for k in 2..=self.k_max.min(cap) {
            let r = self.mtp_tokens(k) / self.time_ms(0, k + 1);
            if r > best_rate {
                best_rate = r;
                best = DraftPlan::Mtp(k);
            }
        }
        if let Some(p) = suffix {
            let tier = suffix_tier(p.match_len);
            for l in 1..=p.tokens.len().min(cap) {
                let r = self.suffix_tokens(tier, l) / self.time_ms(1, l + 1);
                if r > best_rate {
                    best_rate = r;
                    best = DraftPlan::Suffix {
                        tokens: p.tokens[..l].to_vec(),
                        tier,
                    };
                }
            }
        }
        best
    }

    /// Records a verify of `plan` that accepted `accepted` drafts in `ms` milliseconds.
    pub fn observe(&mut self, plan: &DraftPlan, accepted: usize, ms: f64) {
        let drafts = plan.drafts();
        match plan {
            DraftPlan::Mtp(_) => {
                for d in 0..drafts.min(self.mtp_accept.len()) {
                    if d > accepted {
                        break;
                    }
                    let hit = if d < accepted { 1.0 } else { 0.0 };
                    self.mtp_accept[d] += Self::ALPHA * (hit - self.mtp_accept[d]);
                }
            }
            DraftPlan::Suffix { tier, .. } => {
                for d in 0..drafts {
                    if d > accepted {
                        break;
                    }
                    let hit = if d < accepted { 1.0 } else { 0.0 };
                    let q = &mut self.suffix_accept[*tier];
                    *q += Self::ALPHA * (hit - *q);
                }
            }
        }
        let source = usize::from(matches!(plan, DraftPlan::Suffix { .. }));
        let b = (drafts + 1).clamp(1, 8);
        let t = &mut self.cycle_ms[source][b - 1];
        *t = Some(t.map_or(ms, |old| old + Self::TIME_ALPHA * (ms - old)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_the_continuation_of_the_latest_earlier_match() {
        // "a b c d e f" ... later "c d e" -> propose "f g".
        let mut d = SuffixDrafter::with_history(&[1, 2, 3, 4, 5, 6, 7, 9, 9, 3, 4, 5]);
        let p = d.propose(7).unwrap();
        assert_eq!(p.tokens, vec![6, 7, 9, 9, 3, 4, 5]);
        assert_eq!(p.match_len, 3);
        // A longer, more recent match wins over an older one and caps at `max_len`.
        d.extend(&[6, 7, 9, 9, 3, 4, 5]);
        let p = d.propose(2).unwrap();
        assert_eq!(p.tokens, vec![6, 7]);
        assert!(p.match_len >= 8, "{}", p.match_len);
    }

    #[test]
    fn no_proposal_without_a_recurring_trigram() {
        let d = SuffixDrafter::with_history(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(d.propose(7).is_none());
        assert!(SuffixDrafter::new().propose(7).is_none());
        let d = SuffixDrafter::with_history(&[1, 2, 3, 1, 2]);
        assert!(d.propose(7).is_none(), "a bigram is not enough");
    }

    #[test]
    fn the_current_suffix_never_matches_itself() {
        // The only occurrence of the trigram is the suffix itself.
        let d = SuffixDrafter::with_history(&[5, 1, 2, 3]);
        assert!(d.propose(3).is_none());
        // Repeated token runs propose the run's continuation, bounded by the history.
        let d = SuffixDrafter::with_history(&[7, 7, 7, 7]);
        assert_eq!(d.propose(7).unwrap().tokens, vec![7]);
    }

    #[test]
    fn hash_collisions_are_rejected_by_token_comparison() {
        let mut d = SuffixDrafter::with_history(&[1, 2, 3, 4, 10, 11, 12]);
        // Corrupt the index so the suffix hash points at a non-matching earlier n-gram.
        let key = ngram_hash(&[10, 11, 12]);
        d.index[2].insert(key, 3);
        assert!(d.propose(7).is_none());
    }

    #[test]
    fn incremental_and_bulk_histories_agree() {
        let toks: Vec<u32> = (0..500).map(|i| (i * 7 % 13) as u32).collect();
        let mut a = SuffixDrafter::new();
        for (i, &t) in toks.iter().enumerate() {
            a.push(t);
            let b = SuffixDrafter::with_history(&toks[..=i]);
            assert_eq!(a.propose(7), b.propose(7), "at {i}");
        }
    }

    #[test]
    fn policy_prefers_long_suffix_drafts_once_they_are_accepted() {
        let mut p = DraftPolicy::new(3);
        let prop = SuffixProposal {
            tokens: vec![1, 2, 3, 4, 5, 6, 7],
            match_len: 20,
        };
        // Learn real costs: MTP K=1 9 ms, suffix widths as measured on PRO 5000.
        for _ in 0..30 {
            p.observe(&DraftPlan::Mtp(1), 1, 9.0);
            p.observe(
                &DraftPlan::Suffix {
                    tokens: vec![0; 3],
                    tier: 3,
                },
                3,
                11.5,
            );
        }
        match p.choose(Some(&prop), 7) {
            DraftPlan::Suffix { tokens, tier } => {
                assert_eq!(tier, 3);
                assert!(tokens.len() >= 3, "{tokens:?}");
            }
            other => panic!("expected a suffix draft, got {other:?}"),
        }
        // A suffix tier that keeps failing falls back to MTP.
        for _ in 0..60 {
            p.observe(
                &DraftPlan::Suffix {
                    tokens: vec![0; 3],
                    tier: 3,
                },
                0,
                11.5,
            );
        }
        assert_eq!(p.choose(Some(&prop), 7), DraftPlan::Mtp(1));
    }

    #[test]
    fn policy_respects_the_cap_and_the_mtp_depth_limit() {
        let mut p = DraftPolicy::new(2);
        for _ in 0..50 {
            p.observe(&DraftPlan::Mtp(2), 2, 10.0);
            p.observe(&DraftPlan::Mtp(1), 1, 9.0);
        }
        let plan = p.choose(None, 7);
        assert!(matches!(plan, DraftPlan::Mtp(k) if (1..=2).contains(&k)));
        let prop = SuffixProposal {
            tokens: vec![1, 2, 3, 4, 5],
            match_len: 30,
        };
        assert!(p.choose(Some(&prop), 1).drafts() <= 1);
        assert_eq!(p.choose(None, 1), DraftPlan::Mtp(1));
    }
}
