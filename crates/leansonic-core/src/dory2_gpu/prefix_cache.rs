//! `(num_loops, kv_mode)`-salted Multi-Turn Prefix Snapshot Cache for `Dory2.0-4B` (`#1447` Phase 5).
//!
//! Stores exact CPU-side snapshots of active GDP state (`[96, 32, 64]` K-contiguous FP32),
//! Conv1d state (`[3, 11264]` FP32), and BF16 KV cache rows `[0..prefix_len)` keyed by
//! `(tokens, num_loops, kv_mode)` so repeated system prompts & multi-turn conversations
//! restore at `100% 0-ULP` without re-running Prefill (`cached_tokens == prefix_len`).

use std::collections::VecDeque;

use crate::generated_low_ir::dory2_prefix_salt_match_1447_ir;
use crate::generated_spec::{
    DORY2_ATTN_HEAD_DIM_1423_SSOT, DORY2_ATTN_KV_HEADS_1423_SSOT, DORY2_CONV_CHANNELS_1423_SSOT,
    DORY2_GDP_K_HEAD_DIM_1423_SSOT, DORY2_GDP_V_HEADS_1423_SSOT, DORY2_GDP_V_HEAD_DIM_1423_SSOT,
};

use super::{Dory2GpuEngine, Dory2KvMode};

const DORY2_KV_ROW_BYTES: usize = DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
const DORY2_GDP_SLOT_BYTES: usize = DORY2_GDP_V_HEADS_1423_SSOT
    * DORY2_GDP_K_HEAD_DIM_1423_SSOT
    * DORY2_GDP_V_HEAD_DIM_1423_SSOT
    * 4;
const DORY2_CONV_SLOT_BYTES: usize = 3 * DORY2_CONV_CHANNELS_1423_SSOT * 4;

/// Active GDP and Attention slot indices for a given `(num_loops, kv_mode, has_draft)`.
pub(crate) fn active_slots_for_config(
    num_loops: usize,
    kv_mode: Dory2KvMode,
    include_draft: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut gdp = Vec::with_capacity(73);
    let target_gdp_end = 6 + num_loops * 11 + 6;
    for s in 0..target_gdp_end {
        gdp.push(s);
    }
    if include_draft {
        for s in 56..73 {
            gdp.push(s);
        }
    }
    let mut attn = Vec::with_capacity(19);
    let target_attn_end = if kv_mode == Dory2KvMode::LastLoop {
        2 + 3 + 1
    } else {
        2 + num_loops * 3 + 1
    };
    for s in 0..target_attn_end {
        attn.push(s);
    }
    if include_draft {
        for s in 15..19 {
            attn.push(s);
        }
    }
    (gdp, attn)
}

/// Exact CPU-side snapshot of a Dory2 prompt prefix state (target + optional draft bank).
pub struct Dory2PrefixSnapshot {
    pub tokens: Vec<u32>,
    pub num_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub has_draft: bool,
    pub first_tok: u32,
    gdp_slots: Vec<(usize, Vec<u8>)>,
    conv_slots: Vec<(usize, Vec<u8>)>,
    k_slots: Vec<(usize, Vec<u8>)>,
    v_slots: Vec<(usize, Vec<u8>)>,
}

/// Bounded LRU cache of `(num_loops, kv_mode)`-salted Dory2 prefix snapshots (`#1447`).
pub struct Dory2PrefixCache {
    cap: usize,
    entries: VecDeque<Dory2PrefixSnapshot>,
}

impl Dory2PrefixCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    /// Find the longest cached prefix matching `tokens[..]` under exact `(num_loops, kv_mode)` salt.
    /// Requires `need_draft => entry.has_draft` so `loop_draft` never starts with an unsynced draft bank.
    pub fn find_best(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        let last_req = kv_mode == Dory2KvMode::LastLoop;
        let mut best: Option<&Dory2PrefixSnapshot> = None;
        for entry in &self.entries {
            let last_ent = entry.kv_mode == Dory2KvMode::LastLoop;
            if !dory2_prefix_salt_match_1447_ir(
                entry.num_loops as u64,
                num_loops as u64,
                last_ent,
                last_req,
            ) {
                continue;
            }
            if need_draft && !entry.has_draft {
                continue;
            }
            let n = entry.tokens.len();
            if n == 0 || n > tokens.len() {
                continue;
            }
            if tokens[..n] == entry.tokens[..] && best.is_none_or(|b| n > b.tokens.len()) {
                best = Some(entry);
            }
        }
        best
    }

    pub fn insert(&mut self, snap: Dory2PrefixSnapshot) {
        if let Some(pos) = self.entries.iter().position(|e| {
            e.num_loops == snap.num_loops
                && e.kv_mode == snap.kv_mode
                && e.has_draft == snap.has_draft
                && e.tokens == snap.tokens
        }) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(snap);
    }
}

impl Dory2GpuEngine {
    /// Capture an exact CPU-side snapshot of the current GPU state (`0..self.pos`) for prefix reuse.
    pub fn capture_prefix_snapshot(
        &self,
        tokens: &[u32],
        has_draft: bool,
        first_tok: u32,
    ) -> Result<Dory2PrefixSnapshot, String> {
        if tokens.len() != self.pos {
            return Err(format!(
                "capture_prefix_snapshot: tokens.len() {} != engine.pos {}",
                tokens.len(),
                self.pos
            ));
        }
        self.ctx.sync_compute()?;
        let (gdp_ids, attn_ids) = active_slots_for_config(self.num_loops, self.kv_mode, has_draft);
        let kv_bytes = self.pos * DORY2_KV_ROW_BYTES;

        let mut gdp_slots = Vec::with_capacity(gdp_ids.len());
        let mut conv_slots = Vec::with_capacity(gdp_ids.len());
        for s in gdp_ids {
            let mut gb = vec![0u8; DORY2_GDP_SLOT_BYTES];
            self.gdp_state[s].copy_to_host_bytes(&mut gb)?;
            gdp_slots.push((s, gb));
            let mut cb = vec![0u8; DORY2_CONV_SLOT_BYTES];
            self.conv_state[s].copy_to_host_bytes(&mut cb)?;
            conv_slots.push((s, cb));
        }
        let mut k_slots = Vec::with_capacity(attn_ids.len());
        let mut v_slots = Vec::with_capacity(attn_ids.len());
        for s in attn_ids {
            let mut kb = vec![0u8; kv_bytes];
            let mut vb = vec![0u8; kv_bytes];
            if kv_bytes > 0 {
                self.k_cache[s].copy_to_host_bytes(&mut kb)?;
                self.v_cache[s].copy_to_host_bytes(&mut vb)?;
            }
            k_slots.push((s, kb));
            v_slots.push((s, vb));
        }
        Ok(Dory2PrefixSnapshot {
            tokens: tokens.to_vec(),
            num_loops: self.num_loops,
            kv_mode: self.kv_mode,
            has_draft,
            first_tok,
            gdp_slots,
            conv_slots,
            k_slots,
            v_slots,
        })
    }

    /// Restore an exact CPU-side snapshot into GPU state (`pos = snap.tokens.len()`).
    pub fn restore_prefix_snapshot(&mut self, snap: &Dory2PrefixSnapshot) -> Result<(), String> {
        let last_self = self.kv_mode == Dory2KvMode::LastLoop;
        let last_snap = snap.kv_mode == Dory2KvMode::LastLoop;
        if !dory2_prefix_salt_match_1447_ir(
            self.num_loops as u64,
            snap.num_loops as u64,
            last_self,
            last_snap,
        ) {
            return Err("Dory2 prefix snapshot salt mismatch".into());
        }
        for (s, gb) in &snap.gdp_slots {
            self.gdp_state[*s].copy_from_host_bytes(gb)?;
        }
        for (s, cb) in &snap.conv_slots {
            self.conv_state[*s].copy_from_host_bytes(cb)?;
        }
        for (s, kb) in &snap.k_slots {
            if !kb.is_empty() {
                self.k_cache[*s].copy_from_host_bytes(kb)?;
            }
        }
        for (s, vb) in &snap.v_slots {
            if !vb.is_empty() {
                self.v_cache[*s].copy_from_host_bytes(vb)?;
            }
        }
        self.ctx.sync_compute()?;
        self.pos = snap.tokens.len();
        Ok(())
    }

    /// Prefill only the uncached tail `tokens[prefix_len..]` after `restore_prefix_snapshot`,
    /// or full prefill if `prefix_len == 0`. Returns `(first_tok, cached_tokens)`.
    pub fn prefill_with_prefix_cache(
        &mut self,
        tokens: &[u32],
        sync_draft_bank: bool,
        cache: &mut Dory2PrefixCache,
    ) -> Result<(u32, usize), String> {
        if tokens.is_empty() {
            return Err("Dory2 prefill_with_prefix_cache: empty prompt".into());
        }
        if tokens.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds max_ctx {}",
                tokens.len(),
                self.max_ctx
            ));
        }

        if let Some(snap) = cache.find_best(tokens, self.num_loops, self.kv_mode, sync_draft_bank) {
            let n = snap.tokens.len();
            if n == tokens.len() {
                let first_tok = snap.first_tok;
                let cloned = Dory2PrefixSnapshot {
                    tokens: snap.tokens.clone(),
                    num_loops: snap.num_loops,
                    kv_mode: snap.kv_mode,
                    has_draft: snap.has_draft,
                    first_tok,
                    gdp_slots: snap.gdp_slots.clone(),
                    conv_slots: snap.conv_slots.clone(),
                    k_slots: snap.k_slots.clone(),
                    v_slots: snap.v_slots.clone(),
                };
                self.restore_prefix_snapshot(&cloned)?;
                return Ok((first_tok, n));
            }
            // Partial prefix hit: restore `0..n` and prefill ONLY the tail `n..tokens.len()`!
            let cloned = Dory2PrefixSnapshot {
                tokens: snap.tokens.clone(),
                num_loops: snap.num_loops,
                kv_mode: snap.kv_mode,
                has_draft: snap.has_draft,
                first_tok: snap.first_tok,
                gdp_slots: snap.gdp_slots.clone(),
                conv_slots: snap.conv_slots.clone(),
                k_slots: snap.k_slots.clone(),
                v_slots: snap.v_slots.clone(),
            };
            self.restore_prefix_snapshot(&cloned)?;
            let first_tok = self.prefill_tail_tokens(&tokens[n..], n, sync_draft_bank)?;
            if tokens.len() <= 16_384 {
                if let Ok(new_snap) =
                    self.capture_prefix_snapshot(tokens, sync_draft_bank, first_tok)
                {
                    cache.insert(new_snap);
                }
            }
            return Ok((first_tok, n));
        }

        // Cache miss: full prefill + save snapshot for subsequent turns/requests
        let first_tok = self.prefill_tokens(tokens, sync_draft_bank)?;
        if tokens.len() <= 16_384 {
            if let Ok(snap) = self.capture_prefix_snapshot(tokens, sync_draft_bank, first_tok) {
                cache.insert(snap);
            }
        }
        Ok((first_tok, 0))
    }
}
