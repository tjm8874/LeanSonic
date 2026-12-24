//! Tiered `(num_loops, kv_mode)`-Salted Prefix Snapshot Cache for `Dory2.0-4B`
//! (`#1447` Phase 5 & Comment B.4, `v3.10.2`).
//!
//! Two formally-governed tiers (`dory2_prefix_tier_select_1447v2_ir`):
//! 1. **Tier 2 (`FullState`)**: Exact zero-clone CPU snapshot of active GDP (`56`/`73`),
//!    Conv1d, and BF16 KV cache rows keyed by `(tokens, num_loops, kv_mode)`. Restores at
//!    `100% 0-ULP` with zero host `.clone()` overhead (`cached_tokens == prefix_len`).
//! 2. **Tier 1 (`Input14Boundary`)**: Loop-count-agnostic lightweight checkpoint storing ONLY
//!    the `6` Input-14 GDP slots + `6` Conv slots + `2` Attn KV slots (`9.3×` fewer GDP /
//!    `7.5×` fewer Attn slots than `K=4` Full!) plus exact `h_in` embeddings, allowing
//!    `100% 0-ULP` cross-loop reuse (e.g., `K=1` → `K=4`) or memory-bounded caching.

use std::collections::VecDeque;

use crate::generated_low_ir::{
    dory2_prefix_salt_match_1447_ir, dory2_prefix_tier_select_1447v2_ir,
};
use crate::generated_spec::{
    DORY2_ATTN_HEAD_DIM_1423_SSOT, DORY2_ATTN_KV_HEADS_1423_SSOT, DORY2_CONV_CHANNELS_1423_SSOT,
    DORY2_GDP_K_HEAD_DIM_1423_SSOT, DORY2_GDP_V_HEADS_1423_SSOT, DORY2_GDP_V_HEAD_DIM_1423_SSOT,
    DORY2_HIDDEN_1423_SSOT, DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT,
    DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT, DORY2_PREFIX_TIER_FULL_1447V2_SSOT,
    DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT,
};

use super::{Dory2GpuEngine, Dory2KvMode};

const DORY2_KV_ROW_BYTES: usize = DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
const DORY2_GDP_SLOT_BYTES: usize = DORY2_GDP_V_HEADS_1423_SSOT
    * DORY2_GDP_K_HEAD_DIM_1423_SSOT
    * DORY2_GDP_V_HEAD_DIM_1423_SSOT
    * 4;
const DORY2_CONV_SLOT_BYTES: usize = 3 * DORY2_CONV_CHANNELS_1423_SSOT * 4;
const DORY2_HIN_ROW_BYTES: usize = DORY2_HIDDEN_1423_SSOT * 4;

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

/// Exact estimated host byte footprint for `(FullState, Input14Boundary)`.
pub fn estimate_prefix_tier_bytes(
    prompt_len: usize,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    include_draft: bool,
) -> (usize, usize) {
    let (gdp, attn) = active_slots_for_config(num_loops, kv_mode, include_draft);
    let kv_bytes = prompt_len * DORY2_KV_ROW_BYTES;
    let full =
        gdp.len() * (DORY2_GDP_SLOT_BYTES + DORY2_CONV_SLOT_BYTES) + attn.len() * 2 * kv_bytes;
    let input14 = DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT
        * (DORY2_GDP_SLOT_BYTES + DORY2_CONV_SLOT_BYTES)
        + DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT * 2 * kv_bytes
        + prompt_len * DORY2_HIN_ROW_BYTES;
    (full, input14)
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

impl Dory2PrefixSnapshot {
    pub fn byte_len(&self) -> usize {
        self.gdp_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.conv_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.k_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.v_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
    }
}

/// Loop-count-agnostic lightweight `Input-14` boundary checkpoint (`6` GDP + `2` Attn + `h_in`).
/// Reusable across any `K ∈ {1, 2, 3, 4}` and `per_loop` / `last_loop` KV mode at `100% 0-ULP`!
pub struct Dory2Input14Checkpoint {
    pub tokens: Vec<u32>,
    gdp_slots: Vec<(usize, Vec<u8>)>,  // slots 0..6
    conv_slots: Vec<(usize, Vec<u8>)>, // slots 0..6
    k_slots: Vec<(usize, Vec<u8>)>,    // slots 0..2
    v_slots: Vec<(usize, Vec<u8>)>,    // slots 0..2
    h_in_bytes: Vec<u8>,               // [tokens.len(), 3072] f32 exact
}

impl Dory2Input14Checkpoint {
    pub fn byte_len(&self) -> usize {
        self.gdp_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.conv_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.k_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.v_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.h_in_bytes.len()
    }
}

/// Bounded LRU tiered cache of `FullState` (`(K, kv_mode)`-salted) + `Input-14` checkpoints.
pub struct Dory2PrefixCache {
    cap: usize,
    host_budget_bytes: usize,
    entries: VecDeque<Dory2PrefixSnapshot>,
    input14_entries: VecDeque<Dory2Input14Checkpoint>,
}

impl Dory2PrefixCache {
    pub fn new(cap: usize) -> Self {
        Self::with_budget(cap, 2 * 1024 * 1024 * 1024) // 2 GiB default host snapshot budget
    }

    pub fn with_budget(cap: usize, host_budget_bytes: usize) -> Self {
        Self {
            cap: cap.max(1),
            host_budget_bytes,
            entries: VecDeque::with_capacity(cap.max(1)),
            input14_entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    pub fn set_host_budget_bytes(&mut self, budget: usize) {
        self.host_budget_bytes = budget;
    }

    pub fn find_best_idx(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<usize> {
        let last_req = kv_mode == Dory2KvMode::LastLoop;
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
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
            if tokens[..n] == entry.tokens[..] && best.is_none_or(|(_, bn)| n > bn) {
                best = Some((idx, n));
            }
        }
        best.map(|(i, _)| i)
    }

    pub fn find_best(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_best_idx(tokens, num_loops, kv_mode, need_draft)
            .map(|i| &self.entries[i])
    }

    pub fn find_exact_input14_idx(&self, tokens: &[u32]) -> Option<usize> {
        self.input14_entries
            .iter()
            .position(|e| e.tokens.as_slice() == tokens)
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

    pub fn insert_input14(&mut self, ckpt: Dory2Input14Checkpoint) {
        if let Some(pos) = self
            .input14_entries
            .iter()
            .position(|e| e.tokens == ckpt.tokens)
        {
            self.input14_entries.remove(pos);
        }
        while self.input14_entries.len() >= self.cap {
            self.input14_entries.pop_front();
        }
        self.input14_entries.push_back(ckpt);
    }
}

impl Dory2GpuEngine {
    /// Capture an exact CPU-side `FullState` snapshot (`0..self.pos`) for zero-clone prefix reuse.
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

    /// Restore an exact CPU-side snapshot directly by reference (ZERO host `.clone()`!).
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
            self.gdp_state[*s].copy_from_host_bytes_fenced(gb)?;
        }
        for (s, cb) in &snap.conv_slots {
            self.conv_state[*s].copy_from_host_bytes_fenced(cb)?;
        }
        for (s, kb) in &snap.k_slots {
            if !kb.is_empty() {
                self.k_cache[*s].copy_from_host_bytes_fenced(kb)?;
            }
        }
        for (s, vb) in &snap.v_slots {
            if !vb.is_empty() {
                self.v_cache[*s].copy_from_host_bytes_fenced(vb)?;
            }
        }
        self.ctx.sync_compute()?;
        self.pos = snap.tokens.len();
        Ok(())
    }

    /// Capture a loop-count-agnostic lightweight `Input-14` boundary checkpoint (`6` GDP + `2` Attn + `h_in`).
    pub fn capture_input14_checkpoint(
        &mut self,
        tokens: &[u32],
    ) -> Result<Dory2Input14Checkpoint, String> {
        if tokens.is_empty() || tokens.len() >= self.max_ctx {
            return Err("capture_input14_checkpoint: invalid token len".into());
        }
        self.reset()?;
        let mut h_in_bytes = vec![0u8; tokens.len() * DORY2_HIN_ROW_BYTES];
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(self.effective_prefill_chunk);
            let tier = if chunk >= 16 {
                0
            } else {
                Self::gqa_tier_for_pos(offset)
            };
            self.run_input_block(
                &tokens[offset..offset + chunk],
                self.h_in_buf.ptr,
                offset,
                tier,
                None,
            )?;
            self.ctx.sync_compute()?;
            let dst = &mut h_in_bytes
                [offset * DORY2_HIN_ROW_BYTES..(offset + chunk) * DORY2_HIN_ROW_BYTES];
            self.h_in_buf.copy_to_host_bytes(dst)?;
            offset += chunk;
        }
        self.ctx.sync_compute()?;
        let kv_bytes = tokens.len() * DORY2_KV_ROW_BYTES;
        let mut gdp_slots = Vec::with_capacity(DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT);
        let mut conv_slots = Vec::with_capacity(DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT);
        for s in 0..DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT {
            let mut gb = vec![0u8; DORY2_GDP_SLOT_BYTES];
            self.gdp_state[s].copy_to_host_bytes(&mut gb)?;
            gdp_slots.push((s, gb));
            let mut cb = vec![0u8; DORY2_CONV_SLOT_BYTES];
            self.conv_state[s].copy_to_host_bytes(&mut cb)?;
            conv_slots.push((s, cb));
        }
        let mut k_slots = Vec::with_capacity(DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT);
        let mut v_slots = Vec::with_capacity(DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT);
        for s in 0..DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT {
            let mut kb = vec![0u8; kv_bytes];
            let mut vb = vec![0u8; kv_bytes];
            self.k_cache[s].copy_to_host_bytes(&mut kb)?;
            self.v_cache[s].copy_to_host_bytes(&mut vb)?;
            k_slots.push((s, kb));
            v_slots.push((s, vb));
        }
        Ok(Dory2Input14Checkpoint {
            tokens: tokens.to_vec(),
            gdp_slots,
            conv_slots,
            k_slots,
            v_slots,
            h_in_bytes,
        })
    }

    /// Restore an `Input-14` lightweight boundary (`6` GDP + `2` Attn) and run ONLY Recurrent + Output
    /// for the current `(num_loops, kv_mode)` — skipping all 14 Input layers at `100% 0-ULP`!
    pub fn prefill_from_input14_checkpoint(
        &mut self,
        ckpt: &Dory2Input14Checkpoint,
        sync_draft_bank: bool,
    ) -> Result<u32, String> {
        self.reset()?;
        for (s, gb) in &ckpt.gdp_slots {
            self.gdp_state[*s].copy_from_host_bytes_fenced(gb)?;
        }
        for (s, cb) in &ckpt.conv_slots {
            self.conv_state[*s].copy_from_host_bytes_fenced(cb)?;
        }
        for (s, kb) in &ckpt.k_slots {
            if !kb.is_empty() {
                self.k_cache[*s].copy_from_host_bytes_fenced(kb)?;
            }
        }
        for (s, vb) in &ckpt.v_slots {
            if !vb.is_empty() {
                self.v_cache[*s].copy_from_host_bytes_fenced(vb)?;
            }
        }
        let len = ckpt.tokens.len();
        let mut offset = 0usize;
        while offset < len {
            let chunk = (len - offset).min(self.effective_prefill_chunk);
            let is_last = offset + chunk == len;
            let tier = if chunk >= 16 {
                0
            } else {
                Self::gqa_tier_for_pos(offset)
            };
            let src = &ckpt.h_in_bytes
                [offset * DORY2_HIN_ROW_BYTES..(offset + chunk) * DORY2_HIN_ROW_BYTES];
            self.h_in_buf.copy_from_host_bytes_fenced(src)?;
            self.run_recurrent_and_output_dev(
                self.h_in_buf.ptr,
                chunk,
                0,
                offset as i32,
                tier,
                false,
                self.num_loops,
                None,
                false,
                is_last,
            )?;
            if sync_draft_bank && self.num_loops > 1 {
                self.run_recurrent_and_output_dev(
                    self.h_in_buf.ptr,
                    chunk,
                    0,
                    offset as i32,
                    tier,
                    true,
                    self.draft_loops,
                    None,
                    false,
                    false,
                )?;
            }
            self.ctx.sync_compute()?;
            offset += chunk;
        }
        self.pos = len;
        self.last_prompt_tokens = ckpt.tokens.clone();
        Ok(self.argmax_logits_rows(1)?[0])
    }

    /// Tiered zero-clone prefix cache prefill (`FullState` -> `Input14Boundary` -> Cold Prefill).
    /// Returns `(first_tok, cached_tokens)`.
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

        // 1. Tier 2 (`FullState`) zero-clone exact or partial prefix hit under `(K, kv_mode)` salt
        if let Some(idx) =
            cache.find_best_idx(tokens, self.num_loops, self.kv_mode, sync_draft_bank)
        {
            let (n, first_tok) = {
                let snap = &cache.entries[idx];
                self.restore_prefix_snapshot(snap)?;
                (snap.tokens.len(), snap.first_tok)
            };
            self.last_prompt_tokens = tokens.to_vec();
            if n == tokens.len() {
                return Ok((first_tok, n));
            }
            let next_first = self.prefill_tail_tokens(&tokens[n..], n, sync_draft_bank)?;
            let (fb, ib) = estimate_prefix_tier_bytes(
                tokens.len(),
                self.num_loops,
                self.kv_mode,
                sync_draft_bank,
            );
            let tier = dory2_prefix_tier_select_1447v2_ir(
                fb as u64,
                ib as u64,
                cache.host_budget_bytes as u64,
            );
            if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT && tokens.len() <= 16_384 {
                if let Ok(new_snap) =
                    self.capture_prefix_snapshot(tokens, sync_draft_bank, next_first)
                {
                    cache.insert(new_snap);
                }
            }
            return Ok((next_first, n));
        }

        // 2. Tier 1 (`Input14Boundary`) cross-loop / memory-bounded exact hit (`0-ULP`!)
        if let Some(i14_idx) = cache.find_exact_input14_idx(tokens) {
            let first_tok = {
                let ckpt = &cache.input14_entries[i14_idx];
                self.prefill_from_input14_checkpoint(ckpt, sync_draft_bank)?
            };
            let (fb, ib) = estimate_prefix_tier_bytes(
                tokens.len(),
                self.num_loops,
                self.kv_mode,
                sync_draft_bank,
            );
            let tier = dory2_prefix_tier_select_1447v2_ir(
                fb as u64,
                ib as u64,
                cache.host_budget_bytes as u64,
            );
            if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT && tokens.len() <= 16_384 {
                if let Ok(snap) = self.capture_prefix_snapshot(tokens, sync_draft_bank, first_tok) {
                    cache.insert(snap);
                }
            }
            return Ok((first_tok, tokens.len()));
        }

        // 3. Cache miss: full prefill + save under Lean 4 cost-model tier!
        let (fb, ib) =
            estimate_prefix_tier_bytes(tokens.len(), self.num_loops, self.kv_mode, sync_draft_bank);
        let tier = dory2_prefix_tier_select_1447v2_ir(
            fb as u64,
            ib as u64,
            cache.host_budget_bytes as u64,
        );
        if tier == DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT && tokens.len() <= 16_384 {
            let ckpt = self.capture_input14_checkpoint(tokens)?;
            let first_tok = self.prefill_from_input14_checkpoint(&ckpt, sync_draft_bank)?;
            cache.insert_input14(ckpt);
            return Ok((first_tok, 0));
        }
        let first_tok = self.prefill_tokens(tokens, sync_draft_bank)?;
        if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT && tokens.len() <= 16_384 {
            if let Ok(snap) = self.capture_prefix_snapshot(tokens, sync_draft_bank, first_tok) {
                cache.insert(snap);
            }
        }
        Ok((first_tok, 0))
    }
}
