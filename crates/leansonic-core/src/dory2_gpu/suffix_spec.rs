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
