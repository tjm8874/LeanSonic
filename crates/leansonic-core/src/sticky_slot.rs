//! Issue #334 Track 2: In-Place Sticky-Slot (`IdleCached`) Multi-Turn KV + GDN/ShortConv/PLE
//! State Persistence for `leansonic serve`.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`:
//! - `sticky_slot_reuse_strict_prefix_bound` (`L_reuse < prompt.len()`)
//! - `sticky_slot_delta_prefill_eq_cold` (`0-ULP` bit-exact equivalence vs cold full prefill)
//! - `sticky_slot_ple_seed_exact` (`9`-token PLE / Engram tail sync, `tessera#1247`)
//! - `sticky_slot_state_partition` (mutually exclusive `Free | Active | IdleCached`, zero leaks)
//!
//! Attribution: clean-room design avoiding host KV copy thrashing (`Niko1221/Strata#4450`, MIT),
//! adopting zero-copy in-place LRU slot pinning (`ashhart/TensorFold#5681`, Apache-2.0) and
//! PLE prefix tail seeding (`kindlingai/tessera#1247`, MIT). No code was copied. See `CREDITS.md`.

use crate::generated_low_ir::{
    serve_q4_len_non_zero_1170_ir, serve_q4_u64_eq_1170_ir, serve_q4_u64_ge_1170_ir,
    sticky_respell_aligned_boundary_1170_ir, sticky_respell_can_scan_1170_ir,
    sticky_respell_nl_scan_continue_1170_ir, sticky_respell_pair_in_bounds_1170_ir,
    sticky_respell_strict_prefix_valid_1170_ir, sticky_slot_budget_can_fit_1170_ir,
    sticky_slot_strict_reuse_valid_1170_ir,
};
use crate::generated_spec::{
    COLD_PREFIX_SHARE_MIN_TOKENS_SSOT, DEFAULT_LONG_CONTEXT_THRESHOLD_SSOT,
    DEFAULT_MAX_IDLE_AGE_SSOT, DEFAULT_PROMPT_PARK_GIB_SSOT, PROMPT_PARK_DISK_GIB_DEFAULT_SSOT,
    PROMPT_PARK_DISK_GIB_MAX_SSOT, PROMPT_PARK_DISK_GIB_MIN_SSOT,
    PROMPT_PARK_MAX_SPARE_KV_BYTES_SSOT, PROMPT_PARK_MIN_TOKENS_SSOT, Q4KVPK01_HEADER_BYTES_SSOT,
    Q4RECP01_HEADER_BYTES_NO_RING_SSOT, Q4RECP01_HEADER_BYTES_WITH_RING_SSOT,
    STICKY_SLOT_HASH_CHUNK_SSOT,
};

/// Decoder interface for byte-level BPE respelling prefix reconciliation (`#682`).
///
/// Allows `StickySlotTable`, `PromptParkPool`, and `GdnPromptEndStore` to reconcile
/// non-canonical BPE splits (`encode(decode(generated_ids)) != generated_ids`) across turns
/// while strictly forbidding byte-level merging or splitting across special/control tokens.
pub trait TokenByteDecoder {
    /// Returns the raw decoded UTF-8/byte slice for token `id`.
    fn token_bytes(&self, id: u32) -> &[u8];
    /// Returns `true` iff `id` is a special/control token that MUST match 1:1 by exact token ID.
    fn is_special_token(&self, id: u32) -> bool;
}

/// Result of unlimited linear byte-level BPE respelling prefix reconciliation (`#682`).
///
/// Invariants (proven in Lean 4 `respell_preserves_byte_identity_and_strict_prefix`):
/// - `held_end <= held.len()` and `prompt_end < prompt.len()` (strict prefix whenever `prompt.len() > 0`)
/// - `concat(decode(held[..held_end])) == concat(decode(prompt[..prompt_end]))`
/// - Every special/control token in `held[..held_end]` matches the exact same token ID at the
///   exact same byte boundary in `prompt[..prompt_end]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RespelledPrefixMatch {
    pub held_end: usize,
    pub prompt_end: usize,
}

/// Unlimited linear byte-level BPE respelling reconciliation (`#682`; `Strata#9193`, `Basalt#2167`).
///
/// Starts at exact token-ID `lcp = common_prefix_len(held, prompt)` and scans forward in `O(bytes)`
/// time with no fixed length cap, recording the longest safe strict-prefix token boundary
/// `(held_end, prompt_end)` with `prompt_end < prompt.len()`.
/// Special/control tokens (`dec.is_special_token(id)`) are NEVER matched across byte splits:
/// they may only advance at an aligned byte boundary (`hi_off == 0 && pj_off == 0`) with identical
/// token IDs (`held[i] == prompt[j]`).
pub fn reconcile_respelled_prefix<D: TokenByteDecoder + ?Sized>(
    held: &[u32],
    prompt: &[u32],
    dec: &D,
) -> RespelledPrefixMatch {
    if !sticky_respell_can_scan_1170_ir(held.len() as u64, prompt.len() as u64) {
        return RespelledPrefixMatch {
            held_end: 0,
            prompt_end: 0,
        };
    }
    let max_strict = prompt.len() - 1;
    let lcp = StickySlotTable::common_prefix_len(held, prompt);
    if serve_q4_u64_ge_1170_ir(lcp as u64, max_strict as u64) {
        let clamped = max_strict.min(held.len());
        return RespelledPrefixMatch {
            held_end: clamped,
            prompt_end: clamped,
        };
    }

    let mut best_held = lcp;
    let mut best_prompt = lcp;
    let mut i = lcp;
    let mut j = lcp;
    let mut hi_off = 0usize;
    let mut pj_off = 0usize;

    while sticky_respell_pair_in_bounds_1170_ir(
        i as u64,
        held.len() as u64,
        j as u64,
        prompt.len() as u64,
    ) {
        if sticky_respell_aligned_boundary_1170_ir(hi_off as u64, pj_off as u64) {
            if serve_q4_u64_eq_1170_ir(held[i] as u64, prompt[j] as u64) {
                i += 1;
                j += 1;
                if sticky_respell_strict_prefix_valid_1170_ir(j as u64, max_strict as u64) {
                    best_held = i;
                    best_prompt = j;
                }
                continue;
            }
            if dec.is_special_token(held[i]) || dec.is_special_token(prompt[j]) {
                // Issue #802 (`Strata#9566`): Parallel `</tool_call>` -> `<tool_call>` boundary
                // protection. Live models may emit 0..=2 newlines (`\n` / `\n\n`) between adjacent
                // special `</tool_call>` and `<tool_call>` control tokens while template re-render
                // emits a fixed separator. Reconcile ONLY pure-newline non-special tokens strictly
                // framed by verified special `</tool_call>` (previous) and `<tool_call>` (next),
                // preserving 0-ULP held slot KV/GDN history and control-token isolation.
                let prev_is_tc_close = i > 0
                    && j > 0
                    && held[i - 1] == prompt[j - 1]
                    && dec.is_special_token(held[i - 1])
                    && dec.token_bytes(held[i - 1]) == b"</tool_call>";
                if prev_is_tc_close {
                    let scan_nl = |seq: &[u32], start: usize| -> usize {
                        let mut k = start;
                        let mut total_bytes = 0usize;
                        while sticky_respell_nl_scan_continue_1170_ir(
                            k as u64,
                            seq.len() as u64,
                            start as u64,
                            seq.get(k).is_some_and(|&tok| dec.is_special_token(tok)),
                        ) {
                            let tb = dec.token_bytes(seq[k]);
                            if !serve_q4_len_non_zero_1170_ir(tb.len() as u64)
                                || !sticky_slot_budget_can_fit_1170_ir(
                                    total_bytes as u64,
                                    tb.len() as u64,
                                    4,
                                )
                                || !tb.iter().all(|&b| b == b'\n' || b == b'\r')
                            {
                                break;
                            }
                            total_bytes += tb.len();
                            k += 1;
                        }
                        k
                    };
                    let i_nl = scan_nl(held, i);
                    let j_nl = scan_nl(prompt, j);
                    if sticky_respell_pair_in_bounds_1170_ir(
                        i_nl as u64,
                        held.len() as u64,
                        j_nl as u64,
                        prompt.len() as u64,
                    ) && serve_q4_u64_eq_1170_ir(held[i_nl] as u64, prompt[j_nl] as u64)
                        && dec.is_special_token(held[i_nl])
                        && dec.token_bytes(held[i_nl]) == b"<tool_call>"
                    {
                        i = i_nl + 1;
                        j = j_nl + 1;
                        if sticky_respell_strict_prefix_valid_1170_ir(j as u64, max_strict as u64) {
                            best_held = i;
                            best_prompt = j;
                        }
                        continue;
                    }
                }
                break;
            }
        } else {
            if serve_q4_u64_eq_1170_ir(hi_off as u64, 0) && dec.is_special_token(held[i]) {
                break;
            }
            if serve_q4_u64_eq_1170_ir(pj_off as u64, 0) && dec.is_special_token(prompt[j]) {
                break;
            }
        }

        let hb = dec.token_bytes(held[i]);
        let pb = dec.token_bytes(prompt[j]);
        if !serve_q4_len_non_zero_1170_ir(hb.len() as u64)
            || !serve_q4_len_non_zero_1170_ir(pb.len() as u64)
        {
            if !serve_q4_len_non_zero_1170_ir(hb.len() as u64) {
                i += 1;
                hi_off = 0;
            }
            if !serve_q4_len_non_zero_1170_ir(pb.len() as u64) {
                j += 1;
                pj_off = 0;
            }
            if sticky_respell_aligned_boundary_1170_ir(hi_off as u64, pj_off as u64)
                && sticky_respell_strict_prefix_valid_1170_ir(j as u64, max_strict as u64)
            {
                best_held = i;
                best_prompt = j;
            }
            continue;
        }

        let rem_h = &hb[hi_off..];
        let rem_p = &pb[pj_off..];
        let n = rem_h.len().min(rem_p.len());
        if rem_h[..n] != rem_p[..n] {
            break;
        }
        hi_off += n;
        pj_off += n;
        if serve_q4_u64_eq_1170_ir(hi_off as u64, hb.len() as u64) {
            i += 1;
            hi_off = 0;
        }
        if serve_q4_u64_eq_1170_ir(pj_off as u64, pb.len() as u64) {
            j += 1;
            pj_off = 0;
        }
        if sticky_respell_aligned_boundary_1170_ir(hi_off as u64, pj_off as u64)
            && sticky_respell_strict_prefix_valid_1170_ir(j as u64, max_strict as u64)
        {
            best_held = i;
            best_prompt = j;
        }
    }

    RespelledPrefixMatch {
        held_end: best_held,
        prompt_end: best_prompt,
    }
}

/// Reconciles an entire held token sequence `held` against a strict prefix of `prompt` (`#682`).
/// Returns `Some(effective_prompt)` where `effective_prompt = [held, &prompt[prompt_end..]].concat()`
/// iff `held` is non-empty, `held_end == held.len()`, and `prompt_end < prompt.len()`.
pub fn reconcile_full_held_prefix<D: TokenByteDecoder + ?Sized>(
    held: &[u32],
    prompt: &[u32],
    dec: &D,
) -> Option<Vec<u32>> {
    if !sticky_respell_can_scan_1170_ir(held.len() as u64, prompt.len() as u64) {
        return None;
    }
    let m = reconcile_respelled_prefix(held, prompt, dec);
    if serve_q4_u64_eq_1170_ir(m.held_end as u64, held.len() as u64)
        && sticky_slot_strict_reuse_valid_1170_ir(m.prompt_end as u64, prompt.len() as u64)
    {
        let mut eff = Vec::with_capacity(held.len() + (prompt.len() - m.prompt_end));
        eff.extend_from_slice(held);
        eff.extend_from_slice(&prompt[m.prompt_end..]);
        Some(eff)
    } else {
        None
    }
}

/// Lifecycle state of one physical engine slot (`0..n_slots`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StickySlotState {
    Free,
    Active,
    /// Slot retains its exact in-place VRAM KV + recurrent (`GDN`/`ShortConv`/`PLE`) state
    /// at the committed token history `tokens`. Zero host copies are performed on release.
    IdleCached {
        tokens: Vec<u32>,
        last_used: u64,
    },
}

/// Result of acquiring a physical slot for an incoming prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotAcquisition {
    pub slot_id: usize,
    /// Number of leading prompt tokens already resident in `slot_id`'s in-place VRAM state.
    /// Guaranteed `reuse_len < prompt.len()` whenever `prompt.len() > 0`.
    /// When `reuse_len == 0`, the caller MUST reset the slot before prefilling `prompt`.
    /// When `reuse_len > 0`, the caller skips `reset()` and prefills only `&prompt[reuse_len..]`.
    pub reuse_len: usize,
}

/// Default token threshold separating short vs protected long-context sessions (Issue #438).
pub const DEFAULT_LONG_CONTEXT_THRESHOLD: usize = DEFAULT_LONG_CONTEXT_THRESHOLD_SSOT;

/// Default maximum idle ticks a long-context slot retains protection tier `1` (starvation-free).
pub const DEFAULT_MAX_IDLE_AGE: u64 = DEFAULT_MAX_IDLE_AGE_SSOT;

/// Cost-aware (long-context protecting) & starvation-free eviction policy (Issue #438).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictionPolicy {
    pub long_threshold_tokens: usize,
    pub max_idle_age: u64,
    pub min_park_tokens: usize,
}

impl Default for EvictionPolicy {
    fn default() -> Self {
        Self {
            long_threshold_tokens: DEFAULT_LONG_CONTEXT_THRESHOLD,
            max_idle_age: DEFAULT_MAX_IDLE_AGE,
            min_park_tokens: PROMPT_PARK_MIN_TOKENS,
        }
    }
}

/// Metadata for an `IdleCached` slot evicted during acquisition (used for auto Host-RAM Park).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictedSlot {
    pub slot_id: usize,
    pub tokens: Vec<u32>,
    pub last_used: u64,
    pub should_park: bool,
}

/// Minimum shared prefix length (tokens) required before a cold incoming request coalesces
/// behind an in-flight leader (`#829`, mirrors Lean 4 `coldPrefixShareMinTokens829`).
pub const COLD_PREFIX_SHARE_MIN_TOKENS: usize = COLD_PREFIX_SHARE_MIN_TOKENS_SSOT;

/// Pure predicate deciding whether a cold request (`reuse_len == 0`) should coalesce into
/// `waiting_followers` behind an in-flight leader sharing `leader_lcp` leading tokens (`#829`).
/// Mirrors Lean 4 `shouldCoalesceColdFollower829` in `ServingAndPrompt.lean`.
#[inline]
pub fn should_coalesce_cold_follower(
    prompt_len: usize,
    reuse_len: usize,
    leader_lcp: usize,
    min_tokens: usize,
) -> bool {
    reuse_len == 0
        && prompt_len >= min_tokens
        && leader_lcp >= min_tokens
        && leader_lcp < prompt_len
}

/// Issue `#1058`: Selects the largest `0-ULP`-valid `64`-aligned single-flight shared prefix
/// boundary `K` (`512 <= K <= upper_h`, `K % 64 == 0`, `K < len` for leader + every follower)
/// passing Lean 4 `#1032` (`can_reuse_qwen4_prefix_zero_ulp_1032_ir`) for `leader_len` and EVERY
/// length in `follower_lens` under `(max_b, is_exact_fp32)`, or `0` if none exists.
///
/// For a single follower (`follower_lens.len() == 1`), delegates directly to the Lean 4 `LowRustIR`
/// provably-optimal `O(1)` 4-probe selector `select_single_flight_shared_pos_pair_1058_ir`.
/// For multi-follower groups (`>= 2`), descends from `(upper_h / 64) * 64` (jumping straight to
/// `(upper_h / max_b) * max_b` if any member has `last_chunk(len, max_b) < 32`), checking
/// `can_reuse_qwen4_prefix_zero_ulp_1032_ir` on every participant.
pub fn select_single_flight_shared_pos_group_1058(
    leader_len: usize,
    follower_lens: &[usize],
    upper_h: usize,
    max_b: usize,
    is_exact_fp32: bool,
) -> usize {
    if !is_exact_fp32
        || !serve_q4_len_non_zero_1170_ir(follower_lens.len() as u64)
        || !serve_q4_u64_ge_1170_ir(max_b as u64, 64)
        || !max_b.is_multiple_of(64)
        || !sticky_slot_strict_reuse_valid_1170_ir(
            COLD_PREFIX_SHARE_MIN_TOKENS as u64,
            leader_len as u64,
        )
    {
        return 0;
    }
    if serve_q4_u64_eq_1170_ir(follower_lens.len() as u64, 1) {
        return crate::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
            leader_len as u64,
            follower_lens[0] as u64,
            upper_h as u64,
            max_b as u64,
            is_exact_fp32,
        ) as usize;
    }
    let mut h = upper_h.min(leader_len.saturating_sub(3));
    let mut fi = 0usize;
    while sticky_respell_pair_in_bounds_1170_ir(fi as u64, follower_lens.len() as u64, 0, 1) {
        let fl = follower_lens[fi];
        if !sticky_slot_strict_reuse_valid_1170_ir(COLD_PREFIX_SHARE_MIN_TOKENS as u64, fl as u64) {
            return 0;
        }
        h = h.min(fl.saturating_sub(3));
        fi += 1;
    }
    if !serve_q4_u64_ge_1170_ir(h as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
        return 0;
    }
    let mb = max_b as u64;
    let all_ok = |k: usize| -> bool {
        if !serve_q4_u64_ge_1170_ir(k as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
            return false;
        }
        let ku = k as u64;
        if !crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            leader_len as u64,
            ku,
            mb,
            true,
            false,
        ) {
            return false;
        }
        follower_lens.iter().all(|&fl| {
            crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                fl as u64, ku, mb, true, false,
            )
        })
    };
    let last_chunk_lt32 = |len: usize| -> bool {
        let rem = len % max_b;
        rem != 0 && rem < 32
    };
    if last_chunk_lt32(leader_len) || follower_lens.iter().any(|&fl| last_chunk_lt32(fl)) {
        let km = (h / max_b) * max_b;
        return if all_ok(km) { km } else { 0 };
    }
    let mut k = (h / 64) * 64;
    while serve_q4_u64_ge_1170_ir(k as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
        if all_ok(k) {
            return k;
        }
        if !serve_q4_u64_ge_1170_ir(k as u64, 64) {
            break;
        }
        k -= 64;
    }
    0
}

/// Issue `#1045`: Plans two-stage cold single-flight publication `(k1, k2)` for a same-round
/// bimodal follower group joining a cold leader (`cursor == 0`).
///
/// Given `(follower_len, lcp)` for each cold follower matching the leader:
/// - Computes each follower's `#1058`-aligned pairwise boundary `k_i`.
/// - Enables Stage 2 ONLY when there are **exactly 2** distinct aligned depths `raw_k1 < raw_k2`,
///   at least `2` deep followers, `k2 - k1 >= min_gap` (default `4,096`), `is_exact_fp32`, and
///   both `k1` (validated across ALL followers for safe fallback) and `k2` (validated across deep
///   followers) satisfy `#1032` `0-ULP` and Lean 4 `can_enable_two_stage_single_flight_1045_ir`.
pub fn plan_two_stage_single_flight_1045(
    leader_len: usize,
    follower_entries: &[(usize, usize)],
    max_b: usize,
    min_gap: usize,
    is_exact_fp32: bool,
) -> Option<(usize, usize)> {
    if !is_exact_fp32
        || !serve_q4_len_non_zero_1170_ir(min_gap as u64)
        || !serve_q4_u64_ge_1170_ir(follower_entries.len() as u64, 3)
    {
        return None;
    }
    let mut aligned: Vec<(usize, usize)> = Vec::with_capacity(follower_entries.len());
    let mut distinct: Vec<usize> = Vec::new();
    let mut ei = 0usize;
    while sticky_respell_pair_in_bounds_1170_ir(ei as u64, follower_entries.len() as u64, 0, 1) {
        let (flen, lcp) = follower_entries[ei];
        let k = crate::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
            leader_len as u64,
            flen as u64,
            lcp as u64,
            max_b as u64,
            is_exact_fp32,
        ) as usize;
        if !serve_q4_u64_ge_1170_ir(k as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
            ei += 1;
            continue;
        }
        aligned.push((flen, k));
        if !distinct.contains(&k) {
            distinct.push(k);
        }
        ei += 1;
    }
    if !serve_q4_u64_eq_1170_ir(distinct.len() as u64, 2) {
        return None;
    }
    distinct.sort_unstable();
    let raw_k1 = distinct[0];
    let raw_k2 = distinct[1];
    let all_lens: Vec<usize> = aligned.iter().map(|&(flen, _)| flen).collect();
    let deep_lens: Vec<usize> = aligned
        .iter()
        .filter(|&&(_, k)| k == raw_k2)
        .map(|&(flen, _)| flen)
        .collect();
    let k1 = select_single_flight_shared_pos_group_1058(
        leader_len,
        &all_lens,
        raw_k1,
        max_b,
        is_exact_fp32,
    );
    let k2 = select_single_flight_shared_pos_group_1058(
        leader_len,
        &deep_lens,
        raw_k2,
        max_b,
        is_exact_fp32,
    );
    let k1_ok = k1 >= COLD_PREFIX_SHARE_MIN_TOKENS;
    let k2_ok = k2 >= COLD_PREFIX_SHARE_MIN_TOKENS;
    if crate::generated_low_ir::can_enable_two_stage_single_flight_1045_ir(
        leader_len as u64,
        k1 as u64,
        k2 as u64,
        distinct.len() as u64,
        deep_lens.len() as u64,
        min_gap as u64,
        is_exact_fp32,
        k1_ok,
        k2_ok,
    ) {
        Some((k1, k2))
    } else {
        None
    }
}

/// Issue `#1075`: Pre-slot bimodal cold leader swap decision (`O(C)` linear scan against
/// `prompts[0]` and `prompts[1]` only; zero `O(C^2)` table, zero token cloning).
///
/// Returns `true` ONLY when swapping `prompts[0]` and `prompts[1]` before slot acquisition:
/// 1. `4 <= C <= 16`, `free_slots >= C`, `is_exact_fp32`, `min_gap > 0`, `max_b >= 64 && max_b % 64 == 0`.
/// 2. Under initial head `prompts[0]`, all `C - 1` followers share the exact same `#1058`-aligned
///    pairwise boundary `k1_old >= 512` (confirmed by group `#1058` validation).
/// 3. Under candidate leader `prompts[1]`, all `C - 1` pairs are `#1058`-valid, existing `#1045`
///    `plan_two_stage_single_flight_1045` plans `(k1_new, k2_new)` with `k1_new == k1_old`,
///    original head `prompts[0]` is strictly on the shallow side (verified by the exact Stage 2
///    dispatch predicate so `prompts[0]` never waits for `k2_new`), AND all `C - 2` remaining
///    followers plus `prompts[1]` satisfy Stage 2 deep dispatch and `#1032` `0-ULP` at `k2_new`.
/// 4. Final gate is proven in Lean 4 `should_swap_bimodal_leader_1075_ir` (permutation preservation,
///    `k1` preservation, strict prefill-row reduction `(C - 2) * (k2_new - k1_new) > 0`).
pub fn should_swap_cold_bimodal_leader_1075(
    prompts: &[&[u32]],
    free_slots: usize,
    max_b: usize,
    min_gap: usize,
    is_exact_fp32: bool,
) -> bool {
    let batch_len = prompts.len();
    if !is_exact_fp32
        || !serve_q4_len_non_zero_1170_ir(min_gap as u64)
        || !(4..=16).contains(&batch_len)
        || !serve_q4_u64_ge_1170_ir(free_slots as u64, batch_len as u64)
        || !serve_q4_u64_ge_1170_ir(max_b as u64, 64)
        || !max_b.is_multiple_of(64)
    {
        return false;
    }

    // Pass 1: Linear scan against initial head `prompts[0]`.
    // Require ALL `C - 1` followers to yield the exact same `#1058`-aligned `k1_raw >= 512`.
    let p0 = prompts[0];
    if !sticky_slot_strict_reuse_valid_1170_ir(COLD_PREFIX_SHARE_MIN_TOKENS as u64, p0.len() as u64)
    {
        return false;
    }
    let mut k1_raw_opt: Option<usize> = None;
    let mut old_follower_lens: Vec<usize> = Vec::with_capacity(batch_len - 1);
    let mut p_idx = 1usize;
    while sticky_respell_pair_in_bounds_1170_ir(p_idx as u64, prompts.len() as u64, 0, 1) {
        let pi = prompts[p_idx];
        if !sticky_slot_strict_reuse_valid_1170_ir(
            COLD_PREFIX_SHARE_MIN_TOKENS as u64,
            pi.len() as u64,
        ) {
            return false;
        }
        let max_strict = p0.len().saturating_sub(1).min(pi.len().saturating_sub(1));
        let lcp = StickySlotTable::common_prefix_len(p0, pi).min(max_strict);
        if !serve_q4_u64_ge_1170_ir(lcp as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
            return false;
        }
        let pair_k = crate::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
            p0.len() as u64,
            pi.len() as u64,
            lcp as u64,
            max_b as u64,
            true,
        ) as usize;
        if !serve_q4_u64_ge_1170_ir(pair_k as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
            return false;
        }
        match k1_raw_opt {
            None => k1_raw_opt = Some(pair_k),
            Some(prev) if prev == pair_k => {}
            Some(_) => return false,
        }
        old_follower_lens.push(pi.len());
        p_idx += 1;
    }
    let Some(k1_raw) = k1_raw_opt else {
        return false;
    };
    let k1_old = select_single_flight_shared_pos_group_1058(
        p0.len(),
        &old_follower_lens,
        k1_raw,
        max_b,
        true,
    );
    if !serve_q4_u64_ge_1170_ir(k1_old as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
        return false;
    }

    // Pass 2: Linear scan against candidate leader `prompts[1]`.
    // Require ALL `C - 1` pairs to be `#1058`-valid and plan bimodal `(k1_new, k2_new)` via `#1045`.
    let p1 = prompts[1];
    let mut entries: Vec<(usize, usize)> = Vec::with_capacity(batch_len - 1);
    let mut idx = 0usize;
    while sticky_respell_pair_in_bounds_1170_ir(idx as u64, prompts.len() as u64, 0, 1) {
        if serve_q4_u64_eq_1170_ir(idx as u64, 1) {
            idx += 1;
            continue;
        }
        let pi = prompts[idx];
        let max_strict = p1.len().saturating_sub(1).min(pi.len().saturating_sub(1));
        let lcp = StickySlotTable::common_prefix_len(p1, pi).min(max_strict);
        if !serve_q4_u64_ge_1170_ir(lcp as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
            return false;
        }
        let pair_k = crate::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
            p1.len() as u64,
            pi.len() as u64,
            lcp as u64,
            max_b as u64,
            true,
        ) as usize;
        if !serve_q4_u64_ge_1170_ir(pair_k as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64) {
            return false;
        }
        entries.push((pi.len(), lcp));
        idx += 1;
    }

    let Some((k1_new, k2_new)) =
        plan_two_stage_single_flight_1045(p1.len(), &entries, max_b, min_gap, true)
    else {
        return false;
    };

    // Confirm original head `prompts[0]` (`entries[0]`) is strictly on the shallow side
    // using the exact Stage 2 dispatch predicate so it releases immediately at `k1_new`.
    let lcp_p0 = entries[0].1;
    let old_head_waits_stage2 =
        lcp_p0 >= k2_new && p0.len() > k2_new && p1.len() > k2_new && p1[..k2_new] == p0[..k2_new];
    let old_head_is_shallow = !old_head_waits_stage2
        && lcp_p0 >= k1_new
        && p0.len() > k1_new
        && p1.len() > k1_new
        && p1[..k1_new] == p0[..k1_new];

    // Confirm `p1` and ALL remaining `C - 2` followers (`prompts[2..C]`, i.e., `entries[1..]`)
    // dispatch to Stage 2 AND pass `#1032` `0-ULP` at `k2_new`.
    let mut deep_count = 0usize;
    let mut all_deep_ok = crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        p1.len() as u64,
        k2_new as u64,
        max_b as u64,
        true,
        false,
    );
    if all_deep_ok {
        for (entry_idx, &(flen, lcp)) in entries.iter().enumerate().skip(1) {
            let pi = prompts[entry_idx + 1];
            let dispatches_deep =
                lcp >= k2_new && flen > k2_new && p1.len() > k2_new && p1[..k2_new] == pi[..k2_new];
            let zero_ulp_ok = crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                flen as u64,
                k2_new as u64,
                max_b as u64,
                true,
                false,
            );
            if dispatches_deep && zero_ulp_ok {
                deep_count += 1;
            } else {
                all_deep_ok = false;
                break;
            }
        }
    }

    crate::generated_low_ir::should_swap_bimodal_leader_1075_ir(
        batch_len as u64,
        free_slots as u64,
        k1_old as u64,
        k1_new as u64,
        k2_new as u64,
        deep_count as u64,
        min_gap as u64,
        true,
        true,
        old_head_is_shallow,
        all_deep_ok,
    )
}

/// Published immutable prefix metadata for an `Active` slot whose `[0..immutable_prefix_len)`
/// QSA KV pages and checkpoint are strictly read-only while the slot decodes (`#829`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveImmutablePrefix {
    pub tokens: Vec<u32>,
    pub immutable_prefix_len: usize,
}

/// Zero-copy in-place sticky-slot table (`Free | Active | IdleCached`) with cost-aware
/// long-context protection and starvation-free eviction (Issue #334, #438).
///
/// For stateful recurrent models (`Inkling-2` ShortConv / `Qwen3.8` GDN + PLE), an in-place
/// slot's recurrent tip is valid specifically at `cached.len()`, so an exact prefix match
/// (`prompt.starts_with(cached) && cached.len() < prompt.len()`) reuses all `cached.len()`
/// tokens with `0-ULP` equivalence to cold full prefill and zero KV copies!
///
/// Issue `#1617`: Verified disk-park restore provenance bound to a live sticky slot.
///
/// Tracks the verified on-disk base snapshot so a subsequent append-only re-park (`P -> P + Δ`)
/// can skip GPU->Host D2H DMA and CPU SHA-256 over complete immutable prefix blocks `[0..imm_kv)`
/// while ALWAYS re-transferring mutable recurrent state (`GDN`/`Conv`/`MTP`/ring).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedSnapshotProvenance {
    pub base_session_id: u64,
    pub base_key: PromptParkKey,
    pub verified_tokens: usize,
    pub dirty_prefix_tokens: usize,
    pub kv_mode: u32,
    pub qsa_layers: usize,
    pub has_scales: bool,
    pub delta_depth: u64,
    pub base_payload_sha256: String,
}

impl ParkedSnapshotProvenance {
    /// Invalidates all immutable-prefix claims (forces clean full park on next eviction).
    #[inline]
    pub fn invalidate(&mut self) {
        self.dirty_prefix_tokens = 0;
    }

    /// Clamps the immutable prefix floor after an in-place prefix truncation/edit.
    #[inline]
    pub fn truncate_to(&mut self, new_len: usize) {
        self.dirty_prefix_tokens = self.dirty_prefix_tokens.min(new_len);
    }

    /// Returns `true` iff no out-of-band prefix overwrite occurred below `verified_tokens`.
    #[inline]
    pub const fn is_clean(&self) -> bool {
        self.verified_tokens > 0 && self.dirty_prefix_tokens >= self.verified_tokens
    }
}

#[derive(Debug, Clone)]
pub struct StickySlotTable {
    slots: Vec<StickySlotState>,
    active_prefixes: Vec<Option<ActiveImmutablePrefix>>,
    /// Per-slot canonical 64-bit tenant isolation tag (`0` = unsalted; Issue `#1616`).
    slot_salt_tags: Vec<u64>,
    /// Per-slot verified disk-park restore provenance (`None` if cold/invalidated; Issue `#1617`).
    slot_provenance: Vec<Option<ParkedSnapshotProvenance>>,
    tick: u64,
    policy: EvictionPolicy,
    pub total_acquisitions: u64,
    pub cache_hits: u64,
    pub reused_tokens: u64,
    pub auto_parked_evictions: u64,
}

impl StickySlotTable {
    pub fn new(n_slots: usize) -> Self {
        Self::with_policy(n_slots, EvictionPolicy::default())
    }

    pub fn with_policy(n_slots: usize, policy: EvictionPolicy) -> Self {
        Self {
            slots: vec![StickySlotState::Free; n_slots],
            active_prefixes: vec![None; n_slots],
            slot_salt_tags: vec![0u64; n_slots],
            slot_provenance: vec![None; n_slots],
            tick: 0,
            policy,
            total_acquisitions: 0,
            cache_hits: 0,
            reused_tokens: 0,
            auto_parked_evictions: 0,
        }
    }

    /// Returns the verified disk-park provenance for `slot_id`, if any (`#1617`).
    #[inline]
    pub fn slot_provenance(&self, slot_id: usize) -> Option<&ParkedSnapshotProvenance> {
        self.slot_provenance.get(slot_id).and_then(|p| p.as_ref())
    }

    /// Records verified disk-park restore provenance on `slot_id` (`#1617`).
    #[inline]
    pub fn set_slot_provenance(&mut self, slot_id: usize, prov: Option<ParkedSnapshotProvenance>) {
        if let Some(slot) = self.slot_provenance.get_mut(slot_id) {
            *slot = prov;
        }
    }

    /// Invalidates any recorded disk-park provenance on `slot_id` (fail-closed full park; `#1617`).
    #[inline]
    pub fn invalidate_slot_provenance(&mut self, slot_id: usize) {
        if let Some(slot) = self.slot_provenance.get_mut(slot_id) {
            *slot = None;
        }
    }

    /// Returns the canonical 64-bit tenant isolation tag currently bound to `slot_id` (`#1616`).
    #[inline]
    pub fn slot_salt_tag(&self, slot_id: usize) -> u64 {
        self.slot_salt_tags.get(slot_id).copied().unwrap_or(0)
    }

    /// Issue `#1616`: Tenant-isolated strict-prefix check requiring `cache_salt_tag` equality
    /// via Lean 4 `cache_salt_prefix_match_1616_ir`.
    pub fn has_strict_prefix_hit_with_salt(&self, prompt: &[u32], cache_salt_tag: u64) -> bool {
        if prompt.len() < 2 {
            return false;
        }
        self.slots.iter().enumerate().any(|(slot_id, st)| match st {
            StickySlotState::IdleCached { tokens, .. } => {
                crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                    !tokens.is_empty() && tokens.len() < prompt.len() && prompt.starts_with(tokens),
                    self.slot_salt_tags[slot_id],
                    cache_salt_tag,
                )
            }
            _ => false,
        })
    }

    #[inline]
    pub fn policy(&self) -> EvictionPolicy {
        self.policy
    }

    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Advances the logical idle clock (useful for aging idle slots across ticks).
    #[inline]
    pub fn advance_tick(&mut self, delta: u64) {
        self.tick = self.tick.saturating_add(delta);
    }

    /// Deterministic cost-aware eviction priority key `(tier, score, last_used, slot_id)`.
    /// Mirrors Lean 4 `costAwareEvictTier` and `costAwareEvictScore` in `HadamardKvStickySlot.lean`.
    #[inline]
    fn eviction_key(
        &self,
        slot_id: usize,
        token_len: usize,
        last_used: u64,
    ) -> (u8, u64, u64, usize) {
        let age = self.tick.saturating_sub(last_used);
        let tier: u8 =
            if token_len >= self.policy.long_threshold_tokens && age < self.policy.max_idle_age {
                1
            } else {
                0
            };
        let score = (token_len as u64) / age.saturating_add(1);
        (tier, score, last_used, slot_id)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Returns `true` if at least one slot is `Free` or `IdleCached` (immediately acquirable).
    pub fn has_available(&self) -> bool {
        self.slots
            .iter()
            .any(|s| !matches!(s, StickySlotState::Active))
    }

    /// Returns the exact count of currently `Free` slots (`#1075`: excludes `IdleCached` and
    /// `Active` slots so cold single-flight leader selection never fires on warm/occupied tables).
    pub fn free_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, StickySlotState::Free))
            .count()
    }

    /// Returns `true` if any `IdleCached` slot is an exact strict prefix of `prompt` (`#668`).
    pub fn has_strict_prefix_hit(&self, prompt: &[u32]) -> bool {
        self.slots.iter().any(|st| match st {
            StickySlotState::IdleCached { tokens, .. } => {
                let n = tokens.len();
                n > 0 && n < prompt.len() && prompt[..n] == tokens[..]
            }
            _ => false,
        })
    }

    /// Returns `true` if any `IdleCached` slot matches a strict prefix of `prompt` either by
    /// exact token IDs or via byte-equivalent BPE respelling (`#682`).
    pub fn has_strict_prefix_hit_respelled(
        &self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> bool {
        self.has_strict_prefix_hit_respelled_filtered(prompt, dec, |_, _, _| true)
    }

    /// Issue `#1032`: Like [`Self::has_strict_prefix_hit_respelled`], filtering live `IdleCached`
    /// candidates by `allow_live(slot_id, eff_prompt_len, reuse_len)`.
    pub fn has_strict_prefix_hit_respelled_filtered(
        &self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_live: impl Fn(usize, usize, usize) -> bool,
    ) -> bool {
        if serve_q4_u64_ge_1170_ir(prompt.len() as u64, 2) {
            let mut slot_id = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(
                slot_id as u64,
                self.slots.len() as u64,
                0,
                1,
            ) {
                if let StickySlotState::IdleCached { tokens, .. } = &self.slots[slot_id] {
                    if sticky_slot_strict_reuse_valid_1170_ir(
                        tokens.len() as u64,
                        prompt.len() as u64,
                    ) && prompt.starts_with(tokens.as_slice())
                        && allow_live(slot_id, prompt.len(), tokens.len())
                    {
                        return true;
                    }
                }
                slot_id += 1;
            }
        }
        let Some(dec) = dec else {
            return false;
        };
        self.slots.iter().enumerate().any(|(slot_id, st)| match st {
            StickySlotState::IdleCached { tokens, .. } => {
                let m = reconcile_respelled_prefix(tokens, prompt, dec);
                if !tokens.is_empty() && m.held_end == tokens.len() && m.prompt_end < prompt.len() {
                    let eff_len = tokens.len() + (prompt.len() - m.prompt_end);
                    allow_live(slot_id, eff_len, tokens.len())
                } else {
                    false
                }
            }
            _ => false,
        })
    }

    /// Acquires a slot for `prompt` with optional BPE respelling reconciliation (`#682`).
    /// Backward-compatible wrapper calling [`Self::acquire_with_eviction_info_respelled_filtered`]
    /// with an unconditional acceptance predicate (`|_, _, _| true`).
    pub fn acquire_with_eviction_info_respelled(
        &mut self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(SlotAcquisition, Option<EvictedSlot>, Option<Vec<u32>>)> {
        self.acquire_with_eviction_info_respelled_filtered(prompt, dec, |_, _, _| true)
    }

    /// Issue `#1084`: Acquires a slot for `prompt` filtering `IdleCached` live strict-prefix
    /// candidates by `allow_live(slot_id, eff_len, reuse_len)` BEFORE choosing the longest match
    /// (via Lean 4 `LowRustIR` `idle_candidate_better_1084_ir`).
    ///
    /// - Exact-ID matches take priority over BPE respelling matches.
    /// - An ineligible longer candidate (`B = 16,448`) NEVER hides a shorter eligible candidate
    ///   (`A = 16,384`), NEVER mutates unselected slots, and NEVER falsely increments `cache_hits`
    ///   or `reused_tokens`.
    /// - When no eligible live `IdleCached` candidate exists, falls back cleanly to a cold
    ///   acquisition (`Free` slot first, else lowest-cost victim eviction with `reuse_len = 0`).
    pub fn acquire_with_eviction_info_respelled_filtered(
        &mut self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_live: impl Fn(usize, usize, usize) -> bool,
    ) -> Option<(SlotAcquisition, Option<EvictedSlot>, Option<Vec<u32>>)> {
        self.acquire_with_eviction_info_respelled_filtered_with_salt(prompt, dec, 0, allow_live)
    }

    /// Issue `#1616`: Tenant-isolated variant of
    /// [`Self::acquire_with_eviction_info_respelled_filtered`] gating every live `IdleCached`
    /// prefix hit on `cache_salt_prefix_match_1616_ir(slot_salt_tags[id], cache_salt_tag)`.
    pub fn acquire_with_eviction_info_respelled_filtered_with_salt(
        &mut self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        cache_salt_tag: u64,
        allow_live: impl Fn(usize, usize, usize) -> bool,
    ) -> Option<(SlotAcquisition, Option<EvictedSlot>, Option<Vec<u32>>)> {
        // Phase 1: Exact-ID eligible strict-prefix scan (deterministic first-slot tie-break).
        if serve_q4_u64_ge_1170_ir(prompt.len() as u64, 2) {
            let mut best_exact: Option<(usize, usize)> = None;
            let mut id = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(id as u64, self.slots.len() as u64, 0, 1) {
                if let StickySlotState::IdleCached { tokens, .. } = &self.slots[id] {
                    let n = tokens.len();
                    if !crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                        self.slot_salt_tags[id],
                        cache_salt_tag,
                    ) {
                        id += 1;
                        continue;
                    }
                    if sticky_slot_strict_reuse_valid_1170_ir(n as u64, prompt.len() as u64)
                        && prompt[..n] == tokens[..]
                    {
                        let eligible = allow_live(id, prompt.len(), n);
                        let (has_best, best_len) = match best_exact {
                            Some((_, bn)) => (true, bn as u64),
                            None => (false, 0u64),
                        };
                        if crate::generated_low_ir::idle_candidate_better_1084_ir(
                            eligible, n as u64, has_best, best_len,
                        ) {
                            best_exact = Some((id, n));
                        }
                    }
                }
                id += 1;
            }
            if let Some((slot_id, reuse_len)) = best_exact {
                self.slots[slot_id] = StickySlotState::Active;
                self.active_prefixes[slot_id] = None;
                self.total_acquisitions += 1;
                self.cache_hits += 1;
                self.reused_tokens += reuse_len as u64;
                return Some((SlotAcquisition { slot_id, reuse_len }, None, None));
            }
        }

        // Phase 2: BPE respelling eligible strict-prefix scan (only when no eligible exact-ID hit).
        if let Some(dec) = dec {
            let mut best_respell: Option<(usize, usize, usize)> = None; // (slot_id, held_len, prompt_end)
            let mut id = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(id as u64, self.slots.len() as u64, 0, 1) {
                if let StickySlotState::IdleCached { tokens, .. } = &self.slots[id] {
                    if !crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                        self.slot_salt_tags[id],
                        cache_salt_tag,
                    ) {
                        id += 1;
                        continue;
                    }
                    if !serve_q4_len_non_zero_1170_ir(tokens.len() as u64) {
                        id += 1;
                        continue;
                    }
                    let m = reconcile_respelled_prefix(tokens, prompt, dec);
                    if serve_q4_u64_eq_1170_ir(m.held_end as u64, tokens.len() as u64)
                        && sticky_slot_strict_reuse_valid_1170_ir(
                            m.prompt_end as u64,
                            prompt.len() as u64,
                        )
                    {
                        let eff_len = tokens.len() + (prompt.len() - m.prompt_end);
                        let eligible = allow_live(id, eff_len, tokens.len());
                        let (has_best, best_len) = match best_respell {
                            Some((_, bn, _)) => (true, bn as u64),
                            None => (false, 0u64),
                        };
                        if crate::generated_low_ir::idle_candidate_better_1084_ir(
                            eligible,
                            tokens.len() as u64,
                            has_best,
                            best_len,
                        ) {
                            best_respell = Some((id, tokens.len(), m.prompt_end));
                        }
                    }
                }
                id += 1;
            }
            if let Some((slot_id, reuse_len, prompt_end)) = best_respell {
                let eff = match &self.slots[slot_id] {
                    StickySlotState::IdleCached { tokens, .. } => {
                        let mut v = Vec::with_capacity(tokens.len() + (prompt.len() - prompt_end));
                        v.extend_from_slice(tokens);
                        v.extend_from_slice(&prompt[prompt_end..]);
                        v
                    }
                    _ => unreachable!(),
                };
                self.slots[slot_id] = StickySlotState::Active;
                self.active_prefixes[slot_id] = None;
                self.total_acquisitions += 1;
                self.cache_hits += 1;
                self.reused_tokens += reuse_len as u64;
                return Some((SlotAcquisition { slot_id, reuse_len }, None, Some(eff)));
            }
        }

        // Phase 3: No eligible live prefix hit -> cold acquisition without fake hit stats.
        self.acquire_cold_with_eviction_info()
            .map(|(acq, ev)| (acq, ev, None))
    }

    /// Acquires a cold slot (`Free` first, else lowest-cost `IdleCached` victim) with `reuse_len = 0`
    /// and without touching `cache_hits` or `reused_tokens` (`#1084`).
    pub fn acquire_cold_with_eviction_info(
        &mut self,
    ) -> Option<(SlotAcquisition, Option<EvictedSlot>)> {
        if let Some(slot_id) = self
            .slots
            .iter()
            .position(|s| matches!(s, StickySlotState::Free))
        {
            self.slots[slot_id] = StickySlotState::Active;
            self.active_prefixes[slot_id] = None;
            self.slot_salt_tags[slot_id] = 0;
            self.slot_provenance[slot_id] = None;
            self.total_acquisitions += 1;
            return Some((
                SlotAcquisition {
                    slot_id,
                    reuse_len: 0,
                },
                None,
            ));
        }

        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(id, st)| match st {
                StickySlotState::IdleCached { tokens, last_used } => {
                    Some((id, self.eviction_key(id, tokens.len(), *last_used)))
                }
                _ => None,
            })
            .min_by_key(|&(_, key)| key);

        if let Some((slot_id, _)) = victim {
            let prev = std::mem::replace(&mut self.slots[slot_id], StickySlotState::Active);
            self.active_prefixes[slot_id] = None;
            self.slot_salt_tags[slot_id] = 0;
            self.slot_provenance[slot_id] = None;
            self.total_acquisitions += 1;
            let evicted = match prev {
                StickySlotState::IdleCached { tokens, last_used } => {
                    let should_park = tokens.len() >= self.policy.min_park_tokens;
                    Some(EvictedSlot {
                        slot_id,
                        tokens,
                        last_used,
                        should_park,
                    })
                }
                _ => None,
            };
            return Some((
                SlotAcquisition {
                    slot_id,
                    reuse_len: 0,
                },
                evicted,
            ));
        }
        None
    }

    /// Acquires a slot for `prompt`, preferring:
    /// 1. The `IdleCached` slot with the longest exact strict prefix (`cached.len() < prompt.len()`
    ///    and `prompt.starts_with(cached)`), reusing all `cached.len()` tokens in-place (`0-ULP`).
    /// 2. Any `Free` slot (`reuse_len = 0`).
    /// 3. The lowest-cost `IdleCached` victim under cost-aware long-context protection
    ///    (`(tier, token_len / (age + 1), last_used, slot_id)`).
    pub fn acquire(&mut self, prompt: &[u32]) -> Option<SlotAcquisition> {
        self.acquire_with_eviction_info(prompt).map(|(acq, _)| acq)
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::acquire`].
    pub fn acquire_with_salt(
        &mut self,
        prompt: &[u32],
        cache_salt_tag: u64,
    ) -> Option<SlotAcquisition> {
        self.acquire_with_eviction_info_with_salt(prompt, cache_salt_tag)
            .map(|(acq, _)| acq)
    }

    /// Same as [`Self::acquire`], but also returns [`EvictedSlot`] when an `IdleCached` slot had
    /// to be evicted so the caller can park long-context VRAM state to Host RAM before reset.
    pub fn acquire_with_eviction_info(
        &mut self,
        prompt: &[u32],
    ) -> Option<(SlotAcquisition, Option<EvictedSlot>)> {
        self.acquire_with_eviction_info_with_salt(prompt, 0)
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::acquire_with_eviction_info`].
    /// An `IdleCached` slot is eligible for prefix reuse ONLY when
    /// `cache_salt_tag_matches_1616_ir(slot_salt_tags[id], cache_salt_tag)` holds.
    pub fn acquire_with_eviction_info_with_salt(
        &mut self,
        prompt: &[u32],
        cache_salt_tag: u64,
    ) -> Option<(SlotAcquisition, Option<EvictedSlot>)> {
        let mut best_hit: Option<(usize, usize)> = None;
        let mut id = 0usize;
        while sticky_respell_pair_in_bounds_1170_ir(id as u64, self.slots.len() as u64, 0, 1) {
            if let StickySlotState::IdleCached { tokens, .. } = &self.slots[id] {
                let n = tokens.len();
                if crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                    sticky_slot_strict_reuse_valid_1170_ir(n as u64, prompt.len() as u64)
                        && prompt[..n] == tokens[..],
                    self.slot_salt_tags[id],
                    cache_salt_tag,
                ) && best_hit.is_none_or(|(_, best_n)| n > best_n)
                {
                    best_hit = Some((id, n));
                }
            }
            id += 1;
        }

        if let Some((slot_id, reuse_len)) = best_hit {
            self.slots[slot_id] = StickySlotState::Active;
            self.active_prefixes[slot_id] = None;
            self.total_acquisitions += 1;
            self.cache_hits += 1;
            self.reused_tokens += reuse_len as u64;
            return Some((SlotAcquisition { slot_id, reuse_len }, None));
        }

        if let Some(slot_id) = self
            .slots
            .iter()
            .position(|s| matches!(s, StickySlotState::Free))
        {
            self.slots[slot_id] = StickySlotState::Active;
            self.active_prefixes[slot_id] = None;
            self.total_acquisitions += 1;
            return Some((
                SlotAcquisition {
                    slot_id,
                    reuse_len: 0,
                },
                None,
            ));
        }

        // Cost-aware, starvation-free victim selection among `IdleCached` slots (never touches `Active`).
        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(id, st)| match st {
                StickySlotState::IdleCached { tokens, last_used } => {
                    Some((id, self.eviction_key(id, tokens.len(), *last_used)))
                }
                _ => None,
            })
            .min_by_key(|&(_, key)| key);

        if let Some((slot_id, _)) = victim {
            let prev = std::mem::replace(&mut self.slots[slot_id], StickySlotState::Active);
            self.active_prefixes[slot_id] = None;
            self.total_acquisitions += 1;
            let evicted = match prev {
                StickySlotState::IdleCached { tokens, last_used } => {
                    let should_park = tokens.len() >= self.policy.min_park_tokens;
                    Some(EvictedSlot {
                        slot_id,
                        tokens,
                        last_used,
                        should_park,
                    })
                }
                _ => None,
            };
            return Some((
                SlotAcquisition {
                    slot_id,
                    reuse_len: 0,
                },
                evicted,
            ));
        }
        None
    }

    /// Issue #438 + #398 integrated acquisition: if a long-context `IdleCached` slot
    /// (`token_len >= policy.min_park_tokens`) must be evicted, automatically invokes
    /// `capture_snapshot(slot_id, &evicted_tokens)` and parks the snapshot into `park_pool`
    /// BEFORE returning the slot for overwrite (`0-ULP` transparent recovery on next turn!).
    pub fn acquire_with_auto_park<F>(
        &mut self,
        prompt: &[u32],
        park_pool: &mut PromptParkPool,
        model_sha: &str,
        quant_mode: &str,
        capture_snapshot: F,
    ) -> Option<SlotAcquisition>
    where
        F: FnOnce(usize, &[u32]) -> Option<ParkedPromptSnapshot>,
    {
        let (acq, evicted) = self.acquire_with_eviction_info(prompt)?;
        if let Some(ev) = evicted {
            if ev.should_park {
                if let Some(snap) = capture_snapshot(ev.slot_id, &ev.tokens) {
                    let key = PromptParkKey::from_tokens(model_sha, quant_mode, &ev.tokens);
                    if park_pool.park(key, ev.tokens, snap) {
                        self.auto_parked_evictions += 1;
                    }
                }
            }
        }
        Some(acq)
    }

    /// Issue #668 Track 2 / #673 (`<think>` strip / turn-branch zero-copy recovery):
    /// Scans `IdleCached` slots for a slot whose cached history shares a common prefix `lcp`
    /// with `prompt` AND has a slot-bound `GdnPromptEndCheckpoint` at `0 < T0 <= lcp < prompt.len()`
    /// whose `prefix_hash` matches `prompt[..T0]`. Acquires the slot with the longest valid `T0`
    /// WITHOUT resetting its append-only QSA KV `[0, T0)` and returns a zero-copy borrow
    /// `&GdnPromptEndCheckpoint` (`0 B` host payload allocation/copy per hit).
    pub fn find_and_acquire_checkpoint_slot<'a>(
        &mut self,
        prompt: &[u32],
        store: &'a mut GdnPromptEndStore,
    ) -> Option<(usize, &'a GdnPromptEndCheckpoint)> {
        self.find_and_acquire_checkpoint_slot_respelled(prompt, store, None)
            .map(|(slot_id, ckpt, _)| (slot_id, ckpt))
    }

    /// Issue #668 Track 2 / #673 / #682 (`<think>` strip + BPE respelling zero-copy recovery):
    /// Tries exact-ID checkpoint recovery first; when `dec` is provided and no exact hit exists,
    /// scans `IdleCached` slots using `reconcile_respelled_prefix` to recover a slot-bound
    /// `GdnPromptEndCheckpoint` whose held prefix `tokens[..pos]` is byte-equivalent (with 1:1
    /// control tokens) to a strict prefix `prompt[..prompt_end]`.
    pub fn find_and_acquire_checkpoint_slot_respelled<'a>(
        &mut self,
        prompt: &[u32],
        store: &'a mut GdnPromptEndStore,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(usize, &'a GdnPromptEndCheckpoint, Option<Vec<u32>>)> {
        self.find_and_acquire_checkpoint_slot_respelled_filtered(prompt, store, dec, |_, _, _| true)
    }

    /// Issue `#1599` (`basalt#5145`/`#5153`): returns `true` when a partial shared-prefix hit
    /// (`2 * reuse_len < prompt_len && 2 * reuse_len < matched_slot_len`) should yield to a
    /// `Free` or older comparable `IdleCached` slot so independent serial sessions spread across
    /// slots instead of thrashing a single slot.
    fn should_yield_short_shared_hit_1599(
        &self,
        matched_slot_id: usize,
        prompt: &[u32],
        reuse_len: usize,
        prompt_len: usize,
    ) -> bool {
        let StickySlotState::IdleCached {
            tokens: matched_tokens,
            last_used: matched_last_used,
        } = &self.slots[matched_slot_id]
        else {
            return false;
        };
        let matched_slot_len = matched_tokens.len();
        let mut has_older_comparable_idle = false;
        let mut best_older_len = u64::MAX;
        for (other_id, st) in self.slots.iter().enumerate() {
            if other_id == matched_slot_id {
                continue;
            }
            match st {
                StickySlotState::Free => {
                    if reuse_len < EDIT_DEFAULT_CHUNK_ALIGN {
                        has_older_comparable_idle = true;
                        best_older_len = 0;
                        break;
                    }
                }
                StickySlotState::IdleCached { tokens, last_used } => {
                    // Only treat an older `IdleCached` slot as a comparable spreading victim if
                    // it belongs to a different session (`lcp(other, prompt) < reuse_len`), so
                    // recurring `#787` interior edits of the same conversation keep recovering
                    // their interior checkpoint cleanly.
                    if *last_used < *matched_last_used
                        && Self::common_prefix_len(tokens, prompt) < reuse_len
                    {
                        has_older_comparable_idle = true;
                        let olen = tokens.len() as u64;
                        if olen < best_older_len {
                            best_older_len = olen;
                        }
                    }
                }
                StickySlotState::Active => {}
            }
        }
        let older_slot_len = if has_older_comparable_idle {
            best_older_len
        } else {
            0
        };
        crate::generated_low_ir::sticky_should_yield_short_shared_hit_1599_ir(
            reuse_len as u64,
            prompt_len as u64,
            matched_slot_len as u64,
            older_slot_len,
            has_older_comparable_idle,
        )
    }

    /// Issue `#1032`: Like [`Self::find_and_acquire_checkpoint_slot_respelled`], additionally
    /// filtering candidate checkpoints by `allow_ckpt(eff_prompt_len, ckpt_pos, ckpt_mode)` so
    /// non-`0-ULP` checkpoints (e.g. `RestingInt8ValueAxis` or non-64-aligned splits) are skipped
    /// and fail closed cleanly.
    pub fn find_and_acquire_checkpoint_slot_respelled_filtered<'a>(
        &mut self,
        prompt: &[u32],
        store: &'a mut GdnPromptEndStore,
        dec: Option<&dyn TokenByteDecoder>,
        allow_ckpt: impl Fn(usize, usize, GdnRestQuantMode) -> bool,
    ) -> Option<(usize, &'a GdnPromptEndCheckpoint, Option<Vec<u32>>)> {
        if !serve_q4_u64_ge_1170_ir(prompt.len() as u64, 2) {
            return None;
        }
        let max_strict = prompt.len() - 1;
        let mut best_exact: Option<(usize, usize)> = None;
        let mut id = 0usize;
        while sticky_respell_pair_in_bounds_1170_ir(id as u64, self.slots.len() as u64, 0, 1) {
            if let StickySlotState::IdleCached { tokens, .. } = &self.slots[id] {
                let lcp = Self::common_prefix_len(tokens, prompt).min(max_strict);
                if !serve_q4_len_non_zero_1170_ir(lcp as u64) {
                    id += 1;
                    continue;
                }
                if let Some(pos) = store.peek_longest_pos_for_slot_filtered(
                    id,
                    prompt,
                    lcp,
                    |ckpt_pos, ckpt_mode| allow_ckpt(prompt.len(), ckpt_pos, ckpt_mode),
                ) {
                    if !self.should_yield_short_shared_hit_1599(id, prompt, pos, prompt.len())
                        && best_exact.is_none_or(|(_, best_pos)| pos > best_pos)
                    {
                        best_exact = Some((id, pos));
                    }
                }
            }
            id += 1;
        }
        if let Some((slot_id, target_pos)) = best_exact {
            let ckpt = store.get_for_slot(slot_id, prompt, target_pos)?;
            self.slots[slot_id] = StickySlotState::Active;
            self.active_prefixes[slot_id] = None;
            self.total_acquisitions += 1;
            self.cache_hits += 1;
            self.reused_tokens += ckpt.prompt_end_pos as u64;
            return Some((slot_id, ckpt, None));
        }

        let dec = dec?;
        // Respelling path: find longest checkpoint `pos <= m.held_end` whose held prefix
        // `tokens[..pos]` reconciles byte-identically (with 1:1 control tokens) to a strict
        // prefix `prompt[..prompt_end]` AND satisfies `allow_ckpt(eff_len, pos, mode)`.
        let mut best_respell: Option<(usize, usize, u64, usize)> = None; // (slot_id, pos, hash, prompt_end)
        let mut rid = 0usize;
        while sticky_respell_pair_in_bounds_1170_ir(rid as u64, self.slots.len() as u64, 0, 1) {
            if let StickySlotState::IdleCached { tokens, .. } = &self.slots[rid] {
                let m = reconcile_respelled_prefix(tokens, prompt, dec);
                if !serve_q4_len_non_zero_1170_ir(m.held_end as u64) {
                    rid += 1;
                    continue;
                }
                if let Some(pos) = store.peek_longest_pos_for_slot_by_held_filtered(
                    rid,
                    tokens,
                    m.held_end,
                    |ckpt_pos, ckpt_mode| {
                        let held_prefix = &tokens[..ckpt_pos];
                        let m_pos = reconcile_respelled_prefix(held_prefix, prompt, dec);
                        if serve_q4_u64_eq_1170_ir(m_pos.held_end as u64, ckpt_pos as u64)
                            && sticky_slot_strict_reuse_valid_1170_ir(
                                m_pos.prompt_end as u64,
                                prompt.len() as u64,
                            )
                        {
                            let eff_len = ckpt_pos + (prompt.len() - m_pos.prompt_end);
                            allow_ckpt(eff_len, ckpt_pos, ckpt_mode)
                        } else {
                            false
                        }
                    },
                ) {
                    if best_respell.is_some_and(|(_, best_pos, _, _)| pos <= best_pos) {
                        rid += 1;
                        continue;
                    }
                    let held_prefix = &tokens[..pos];
                    let m_pos = reconcile_respelled_prefix(held_prefix, prompt, dec);
                    if serve_q4_u64_eq_1170_ir(m_pos.held_end as u64, pos as u64)
                        && sticky_slot_strict_reuse_valid_1170_ir(
                            m_pos.prompt_end as u64,
                            prompt.len() as u64,
                        )
                    {
                        let eff_len = pos + (prompt.len() - m_pos.prompt_end);
                        if !self.should_yield_short_shared_hit_1599(rid, prompt, pos, eff_len) {
                            best_respell =
                                Some((rid, pos, prefix_token_hash(held_prefix), m_pos.prompt_end));
                        }
                    }
                }
            }
            rid += 1;
        }
        let (slot_id, target_pos, hash, prompt_end) = best_respell?;
        let eff = match &self.slots[slot_id] {
            StickySlotState::IdleCached { tokens, .. } => {
                let mut v = Vec::with_capacity(target_pos + (prompt.len() - prompt_end));
                v.extend_from_slice(&tokens[..target_pos]);
                v.extend_from_slice(&prompt[prompt_end..]);
                v
            }
            _ => return None,
        };
        let ckpt = store.get_for_slot_by_hash(slot_id, hash, target_pos)?;
        self.slots[slot_id] = StickySlotState::Active;
        self.active_prefixes[slot_id] = None;
        self.total_acquisitions += 1;
        self.cache_hits += 1;
        self.reused_tokens += ckpt.prompt_end_pos as u64;
        Some((slot_id, ckpt, Some(eff)))
    }

    /// Publishes an immutable prefix `[0..prefix_tokens.len())` for an `Active` slot (`#829`).
    /// Subsequent decode writes only touch `pos >= immutable_prefix_len`, so other slots can safely
    /// clone `[0..pos)` QSA KV + checkpoint from `slot_id` with `0-ULP` parity.
    pub fn register_active_immutable_prefix(&mut self, slot_id: usize, prefix_tokens: Vec<u32>) {
        if slot_id >= self.slots.len()
            || !matches!(self.slots[slot_id], StickySlotState::Active)
            || prefix_tokens.is_empty()
        {
            return;
        }
        let len = prefix_tokens.len();
        if let Some(existing) = &self.active_prefixes[slot_id] {
            if existing.immutable_prefix_len >= len && existing.tokens[..len] == prefix_tokens[..] {
                return;
            }
        }
        self.active_prefixes[slot_id] = Some(ActiveImmutablePrefix {
            tokens: prefix_tokens,
            immutable_prefix_len: len,
        });
    }

    /// Returns the currently published immutable prefix length for `slot_id` (`0` if none/inactive).
    #[inline]
    pub fn active_immutable_prefix_len(&self, slot_id: usize) -> usize {
        if slot_id < self.slots.len() && matches!(self.slots[slot_id], StickySlotState::Active) {
            self.active_prefixes[slot_id]
                .as_ref()
                .map_or(0, |p| p.immutable_prefix_len)
        } else {
            0
        }
    }

    /// Scans `Active` slots with published immutable prefixes (`#829`) for the longest strict-prefix
    /// `GdnPromptEndCheckpoint` (`0 < pos <= immutable_prefix_len` and `pos < prompt.len()`)
    /// matching `prompt[..pos]`. Does NOT acquire or modify the source slot.
    pub fn find_active_checkpoint_source(
        &self,
        prompt: &[u32],
        store: &GdnPromptEndStore,
    ) -> Option<(usize, usize)> {
        self.find_active_checkpoint_source_filtered(prompt, store, |_, _| true)
    }

    /// Issue `#1058`: Filtered variant of [`Self::find_active_checkpoint_source`] that evaluates
    /// `allow_ckpt(pos, mode)` before accepting a candidate active checkpoint, ensuring both
    /// pre-wait admission peeks and clone-time lookup skip non-`0-ULP` checkpoints cleanly.
    pub fn find_active_checkpoint_source_filtered(
        &self,
        prompt: &[u32],
        store: &GdnPromptEndStore,
        allow_ckpt: impl Fn(usize, GdnRestQuantMode) -> bool,
    ) -> Option<(usize, usize)> {
        if prompt.len() <= 1 {
            return None;
        }
        let max_strict = prompt.len() - 1;
        let mut best: Option<(usize, usize)> = None;
        for (id, st) in self.slots.iter().enumerate() {
            if !matches!(st, StickySlotState::Active) {
                continue;
            }
            let Some(ap) = &self.active_prefixes[id] else {
                continue;
            };
            let imm = ap.immutable_prefix_len.min(ap.tokens.len());
            if imm == 0 {
                continue;
            }
            let lcp = Self::common_prefix_len(&ap.tokens[..imm], prompt).min(max_strict);
            if lcp == 0 {
                continue;
            }
            if let Some(pos) =
                store.peek_longest_pos_for_slot_filtered(id, prompt, lcp, &allow_ckpt)
            {
                if pos <= imm && best.is_none_or(|(_, best_pos)| pos > best_pos) {
                    best = Some((id, pos));
                }
            }
        }
        best
    }

    /// Issue `#1085`: Side-effect-free variant of [`Self::find_active_checkpoint_source_filtered`]
    /// returning `(src_slot, pos, imm_len, lcp)` so callers can verify both `imm_len` and real
    /// token `lcp` against Lean 4 `should_prefer_active_ckpt_over_idle_1085_ir` before acquiring
    /// a `Free`-only destination slot.
    pub fn find_active_checkpoint_source_details_filtered(
        &self,
        prompt: &[u32],
        store: &GdnPromptEndStore,
        allow_ckpt: impl Fn(usize, usize, GdnRestQuantMode) -> bool,
    ) -> Option<(usize, usize, usize, usize)> {
        if prompt.len() <= 1 {
            return None;
        }
        let max_strict = prompt.len() - 1;
        let mut best: Option<(usize, usize, usize, usize)> = None;
        for (id, st) in self.slots.iter().enumerate() {
            if !matches!(st, StickySlotState::Active) {
                continue;
            }
            let Some(ap) = &self.active_prefixes[id] else {
                continue;
            };
            let imm = ap.immutable_prefix_len.min(ap.tokens.len());
            if imm == 0 {
                continue;
            }
            let lcp = Self::common_prefix_len(&ap.tokens[..imm], prompt).min(max_strict);
            if lcp == 0 {
                continue;
            }
            if let Some(pos) =
                store.peek_longest_pos_for_slot_filtered(id, prompt, lcp, |ckpt_pos, ckpt_mode| {
                    allow_ckpt(id, ckpt_pos, ckpt_mode)
                })
            {
                if pos <= imm && best.is_none_or(|(_, best_pos, _, _)| pos > best_pos) {
                    best = Some((id, pos, imm, lcp));
                }
            }
        }
        best
    }

    /// Issue `#1085`: Acquires ONLY a genuine `StickySlotState::Free` slot as a clone destination
    /// (returns `None` when no `Free` slot exists — NEVER evicts `IdleCached`, NEVER touches
    /// `Active`). Leaves `cache_hits` and `reused_tokens` unchanged so the caller credits reuse
    /// via [`Self::record_clone_reuse_hit`] strictly after the GPU clone succeeds.
    pub fn acquire_free_destination_slot_for_clone(&mut self) -> Option<usize> {
        let slot_id = self
            .slots
            .iter()
            .position(|s| matches!(s, StickySlotState::Free))?;
        self.slots[slot_id] = StickySlotState::Active;
        self.active_prefixes[slot_id] = None;
        self.total_acquisitions += 1;
        Some(slot_id)
    }

    /// Issue `#1085`: Credits `cache_hits` and `reused_tokens` after a `Free`-only clone succeeds.
    #[inline]
    pub fn record_clone_reuse_hit(&mut self, reused_tokens: usize) {
        if reused_tokens > 0 {
            self.cache_hits += 1;
            self.reused_tokens += reused_tokens as u64;
        }
    }

    /// Acquires a `Free` slot or cost-aware-evicted `IdleCached` slot as a fresh destination slot
    /// (never selects an `Active` slot — used for `#829` active-prefix cloning where `dst != src`).
    pub fn acquire_destination_slot_for_clone(
        &mut self,
        reused_tokens_from_clone: usize,
    ) -> Option<(usize, Option<EvictedSlot>)> {
        if let Some(slot_id) = self
            .slots
            .iter()
            .position(|s| matches!(s, StickySlotState::Free))
        {
            self.slots[slot_id] = StickySlotState::Active;
            self.active_prefixes[slot_id] = None;
            self.total_acquisitions += 1;
            if reused_tokens_from_clone > 0 {
                self.cache_hits += 1;
                self.reused_tokens += reused_tokens_from_clone as u64;
            }
            return Some((slot_id, None));
        }

        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(id, st)| match st {
                StickySlotState::IdleCached { tokens, last_used } => {
                    Some((id, self.eviction_key(id, tokens.len(), *last_used)))
                }
                _ => None,
            })
            .min_by_key(|&(_, key)| key);

        if let Some((slot_id, _)) = victim {
            let prev = std::mem::replace(&mut self.slots[slot_id], StickySlotState::Active);
            self.active_prefixes[slot_id] = None;
            self.total_acquisitions += 1;
            if reused_tokens_from_clone > 0 {
                self.cache_hits += 1;
                self.reused_tokens += reused_tokens_from_clone as u64;
            }
            let evicted = match prev {
                StickySlotState::IdleCached { tokens, last_used } => {
                    let should_park = tokens.len() >= self.policy.min_park_tokens;
                    Some(EvictedSlot {
                        slot_id,
                        tokens,
                        last_used,
                        should_park,
                    })
                }
                _ => None,
            };
            return Some((slot_id, evicted));
        }
        None
    }

    /// Issue `#1046`: Side-effect-free peek returning the longest `IdleCached` exact-ID strict-prefix
    /// length (`0 < tokens.len() < prompt.len()`, `prompt.starts_with(tokens)`) accepted by
    /// `allow_live(slot_id, prompt.len(), tokens.len())`. Does not consider BPE respelling or mutate state.
    pub fn peek_exact_idle_strict_reuse_len_filtered(
        &self,
        prompt: &[u32],
        allow_live: impl Fn(usize, usize, usize) -> bool,
    ) -> usize {
        if prompt.len() <= 1 {
            return 0;
        }
        let mut best = 0usize;
        for (slot_id, st) in self.slots.iter().enumerate() {
            if let StickySlotState::IdleCached { tokens, .. } = st {
                let n = tokens.len();
                if n > best
                    && n < prompt.len()
                    && prompt.starts_with(tokens.as_slice())
                    && allow_live(slot_id, prompt.len(), n)
                {
                    best = n;
                }
            }
        }
        best
    }

    /// Issue `#1046`: Side-effect-free peek returning `(slot_id, ckpt_pos, lcp)` for the longest
    /// `IdleCached` slot checkpoint passing `allow_ckpt(slot_id, ckpt_pos, ckpt_mode)` and verified
    /// against real token LCP (`ckpt_pos <= lcp < prompt.len()`) and prefix hash. Mutates nothing.
    pub fn peek_best_idle_checkpoint_candidate_filtered(
        &self,
        prompt: &[u32],
        store: &GdnPromptEndStore,
        allow_ckpt: impl Fn(usize, usize, GdnRestQuantMode) -> bool,
    ) -> Option<(usize, usize, usize)> {
        if prompt.len() <= 1 {
            return None;
        }
        let max_strict = prompt.len() - 1;
        let mut best: Option<(usize, usize, usize)> = None;
        for (id, st) in self.slots.iter().enumerate() {
            if let StickySlotState::IdleCached { tokens, .. } = st {
                let lcp = Self::common_prefix_len(tokens, prompt).min(max_strict);
                if lcp == 0 {
                    continue;
                }
                if let Some(pos) = store.peek_longest_pos_for_slot_filtered(
                    id,
                    prompt,
                    lcp,
                    |ckpt_pos, ckpt_mode| allow_ckpt(id, ckpt_pos, ckpt_mode),
                ) {
                    if best.is_none_or(|(_, best_pos, _)| pos > best_pos) {
                        best = Some((id, pos, lcp));
                    }
                }
            }
        }
        best
    }

    /// Issue `#1046`: Acquires specifically `slot_id` (must currently be `IdleCached`) to restore
    /// its verified `GdnPromptEndCheckpoint` at `target_pos`, leaving all other slots untouched.
    pub fn acquire_specific_idle_checkpoint_slot<'a>(
        &mut self,
        slot_id: usize,
        prompt: &[u32],
        target_pos: usize,
        store: &'a mut GdnPromptEndStore,
    ) -> Option<&'a GdnPromptEndCheckpoint> {
        if slot_id >= self.slots.len()
            || !matches!(self.slots[slot_id], StickySlotState::IdleCached { .. })
        {
            return None;
        }
        let ckpt = store.get_for_slot(slot_id, prompt, target_pos)?;
        self.slots[slot_id] = StickySlotState::Active;
        self.active_prefixes[slot_id] = None;
        self.total_acquisitions += 1;
        self.cache_hits += 1;
        self.reused_tokens += ckpt.prompt_end_pos as u64;
        Some(ckpt)
    }

    /// Read-only peek returning the longest `IdleCached` strict-prefix reuse length (exact or
    /// respelled) without mutating slot state (`#829`).
    pub fn peek_idle_strict_reuse_len(
        &self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> usize {
        self.peek_idle_strict_reuse_len_filtered(prompt, dec, |_, _, _| true)
    }

    /// Issue `#1070`: Filtered read-only peek returning the longest `IdleCached` strict-prefix
    /// reuse length (exact or BPE-respelled) passing `allow_live(slot_id, eff_len, reuse_len)`.
    /// Matches [`Self::has_strict_prefix_hit_respelled_filtered`] 1-to-1 (`> 0` iff acquire hits).
    pub fn peek_idle_strict_reuse_len_filtered(
        &self,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_live: impl Fn(usize, usize, usize) -> bool,
    ) -> usize {
        let mut best = 0usize;
        if serve_q4_u64_ge_1170_ir(prompt.len() as u64, 2) {
            let mut slot_id = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(
                slot_id as u64,
                self.slots.len() as u64,
                0,
                1,
            ) {
                if let StickySlotState::IdleCached { tokens, .. } = &self.slots[slot_id] {
                    let n = tokens.len();
                    if sticky_slot_strict_reuse_valid_1170_ir(n as u64, prompt.len() as u64)
                        && n > best
                        && prompt.starts_with(tokens.as_slice())
                        && allow_live(slot_id, prompt.len(), n)
                    {
                        best = n;
                    }
                }
                slot_id += 1;
            }
        }
        if let Some(dec) = dec {
            let mut slot_id = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(
                slot_id as u64,
                self.slots.len() as u64,
                0,
                1,
            ) {
                if let StickySlotState::IdleCached { tokens, .. } = &self.slots[slot_id] {
                    if !serve_q4_len_non_zero_1170_ir(tokens.len() as u64) {
                        slot_id += 1;
                        continue;
                    }
                    let m = reconcile_respelled_prefix(tokens, prompt, dec);
                    if serve_q4_u64_eq_1170_ir(m.held_end as u64, tokens.len() as u64)
                        && sticky_slot_strict_reuse_valid_1170_ir(
                            m.prompt_end as u64,
                            prompt.len() as u64,
                        )
                    {
                        let eff_len = tokens.len() + (prompt.len() - m.prompt_end);
                        if !serve_q4_u64_ge_1170_ir(best as u64, tokens.len() as u64)
                            && allow_live(slot_id, eff_len, tokens.len())
                        {
                            best = tokens.len();
                        }
                    }
                }
                slot_id += 1;
            }
        }
        best
    }

    /// Read-only peek returning the longest `IdleCached` checkpoint reuse length (`#829`).
    pub fn peek_idle_checkpoint_reuse_len(
        &self,
        prompt: &[u32],
        store: &GdnPromptEndStore,
    ) -> usize {
        self.peek_idle_checkpoint_reuse_len_filtered(prompt, store, |_, _| true)
    }

    /// Issue `#1058`: Filtered variant of [`Self::peek_idle_checkpoint_reuse_len`] checking
    /// `allow_ckpt(pos, mode)` so unqualified checkpoints never mask single-flight coalescing.
    pub fn peek_idle_checkpoint_reuse_len_filtered(
        &self,
        prompt: &[u32],
        store: &GdnPromptEndStore,
        allow_ckpt: impl Fn(usize, GdnRestQuantMode) -> bool,
    ) -> usize {
        if prompt.len() <= 1 {
            return 0;
        }
        let max_strict = prompt.len() - 1;
        let mut best = 0usize;
        for (id, st) in self.slots.iter().enumerate() {
            if let StickySlotState::IdleCached { tokens, .. } = st {
                let lcp = Self::common_prefix_len(tokens, prompt).min(max_strict);
                if lcp > best {
                    if let Some(pos) =
                        store.peek_longest_pos_for_slot_filtered(id, prompt, lcp, &allow_ckpt)
                    {
                        best = best.max(pos);
                    }
                }
            }
        }
        best
    }

    /// Longest common prefix length between two token slices (`#668`).
    /// Uses 64-token chunk comparison so `memcmp`/SIMD accelerates 32K+ LCP scans in both
    /// debug and release builds while preserving exact token-by-token semantics.
    #[inline]
    pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        const CHUNK: usize = STICKY_SLOT_HASH_CHUNK_SSOT;
        let n = a.len().min(b.len());
        let mut i = 0usize;
        while sticky_slot_budget_can_fit_1170_ir(i as u64, CHUNK as u64, n as u64)
            && a[i..i + CHUNK] == b[i..i + CHUNK]
        {
            i += CHUNK;
        }
        while sticky_respell_pair_in_bounds_1170_ir(i as u64, n as u64, 0, 1) && a[i] == b[i] {
            i += 1;
        }
        i
    }

    /// Issue #787: Observes whether `prompt` diverges from any `IdleCached` slot at an interior
    /// offset (`512 <= div_pos < held.len()`), and updates `tracker`.
    /// Returns `None` immediately (zero state mutation) when any `IdleCached` slot is a strict
    /// append-only prefix of `prompt`, or when no interior divergence meets `EDIT_MIN_DIV_POS`.
    pub fn observe_interior_edit(
        &self,
        prompt: &[u32],
        tracker: &mut EditBoundaryTracker,
        align_rows: usize,
    ) -> Option<usize> {
        if prompt.len() <= EDIT_MIN_DIV_POS {
            return None;
        }
        let mut best_div: usize = 0;
        for st in &self.slots {
            if let StickySlotState::IdleCached { tokens, .. } = st {
                let lcp = Self::common_prefix_len(tokens, prompt);
                if lcp == tokens.len() && lcp < prompt.len() {
                    // Append-only workload: never place speculative interior checkpoints.
                    return None;
                }
                if lcp >= EDIT_MIN_DIV_POS && lcp < tokens.len() && lcp < prompt.len() {
                    best_div = best_div.max(lcp);
                }
            }
        }
        if best_div >= EDIT_MIN_DIV_POS {
            tracker.observe_divergence(prompt, best_div, align_rows)
        } else {
            None
        }
    }

    /// Releases `slot_id` into `IdleCached` retaining its exact committed token history.
    pub fn release_cached(&mut self, slot_id: usize, committed_tokens: Vec<u32>) {
        self.release_cached_with_salt(slot_id, committed_tokens, 0);
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::release_cached`] binding `cache_salt_tag`
    /// to `slot_id` so only requests carrying the identical salt tag can reuse this slot.
    pub fn release_cached_with_salt(
        &mut self,
        slot_id: usize,
        committed_tokens: Vec<u32>,
        cache_salt_tag: u64,
    ) {
        debug_assert!(slot_id < self.slots.len());
        self.active_prefixes[slot_id] = None;
        self.tick = self.tick.saturating_add(1);
        if committed_tokens.is_empty() {
            self.slots[slot_id] = StickySlotState::Free;
            self.slot_salt_tags[slot_id] = 0;
        } else {
            self.slots[slot_id] = StickySlotState::IdleCached {
                tokens: committed_tokens,
                last_used: self.tick,
            };
            self.slot_salt_tags[slot_id] = cache_salt_tag;
        }
    }

    /// Releases `slot_id` as `Free` (e.g. after an error or explicit reset).
    pub fn release_free(&mut self, slot_id: usize) {
        debug_assert!(slot_id < self.slots.len());
        self.active_prefixes[slot_id] = None;
        self.slot_salt_tags[slot_id] = 0;
        self.slot_provenance[slot_id] = None;
        self.slots[slot_id] = StickySlotState::Free;
    }

    /// Issue #352 Track 2: Cancel-safe partial Prefill checkpoint publication.
    /// When a long-context Prefill is cancelled after `completed_chunks` full chunks of size
    /// `chunk_size`, safely truncates `prompt_tokens` to `min(completed_chunks * chunk_size, prompt.len())`
    /// and publishes `IdleCached` so a subsequent retry reuses all completed chunks (`0` wasted work!).
    pub fn release_cancelled_prefix_checkpoint(
        &mut self,
        slot_id: usize,
        prompt_tokens: &[u32],
        completed_chunks: usize,
        chunk_size: usize,
    ) -> usize {
        let committed_len = completed_chunks
            .saturating_mul(chunk_size)
            .min(prompt_tokens.len());
        if committed_len == 0 {
            self.release_free(slot_id);
        } else {
            self.release_cached(slot_id, prompt_tokens[..committed_len].to_vec());
        }
        committed_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_two_sessions_never_thrash_on_two_slots() {
        let mut tbl = StickySlotTable::new(2);
        // Turn 1 Session A
        let a1 = tbl.acquire(&[1, 2, 3, 4]).unwrap();
        assert_eq!(a1.reuse_len, 0);
        tbl.release_cached(a1.slot_id, vec![1, 2, 3, 4, 10, 11]);

        // Turn 1 Session B -> takes second free slot (does NOT evict A!)
        let b1 = tbl.acquire(&[9, 8, 7]).unwrap();
        assert_eq!(b1.reuse_len, 0);
        assert_ne!(a1.slot_id, b1.slot_id);
        tbl.release_cached(b1.slot_id, vec![9, 8, 7, 20, 21]);

        // Turn 2 Session A -> 100% in-place hit on A's slot!
        let a2 = tbl.acquire(&[1, 2, 3, 4, 10, 11, 5, 6]).unwrap();
        assert_eq!(a2.slot_id, a1.slot_id);
        assert_eq!(a2.reuse_len, 6);
        tbl.release_cached(a2.slot_id, vec![1, 2, 3, 4, 10, 11, 5, 6, 12]);

        // Turn 2 Session B -> 100% in-place hit on B's slot!
        let b2 = tbl.acquire(&[9, 8, 7, 20, 21, 99]).unwrap();
        assert_eq!(b2.slot_id, b1.slot_id);
        assert_eq!(b2.reuse_len, 5);
        tbl.release_cached(b2.slot_id, vec![9, 8, 7, 20, 21, 99, 22]);

        assert_eq!(tbl.cache_hits, 2);
        assert_eq!(tbl.reused_tokens, 11);
    }

    #[test]
    fn lru_evicts_oldest_idle_slot_and_enforces_strict_prefix_bound() {
        let mut tbl = StickySlotTable::new(2);
        let s0 = tbl.acquire(&[1, 2, 3]).unwrap();
        tbl.release_cached(s0.slot_id, vec![1, 2, 3]);
        let s1 = tbl.acquire(&[4, 5, 6]).unwrap();
        tbl.release_cached(s1.slot_id, vec![4, 5, 6]);

        // Identical prompt (not strict prefix: `cached.len() == prompt.len()`) must NOT reuse
        // because at least 1 token must be evaluated to produce fresh logits (`L_reuse < prompt.len()`).
        let exact_same = tbl.acquire(&[1, 2, 3]).unwrap();
        assert_eq!(exact_same.reuse_len, 0);
        // Evicted LRU slot s0 (`last_used = 1 < 2`)
        assert_eq!(exact_same.slot_id, s0.slot_id);
    }

    #[test]
    fn cancelled_long_prefill_preserves_completed_chunks_for_retry() {
        let mut tbl = StickySlotTable::new(2);
        let prompt: Vec<u32> = (1..=5000).collect();
        let acq1 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq1.reuse_len, 0);
        let committed = tbl.release_cancelled_prefix_checkpoint(acq1.slot_id, &prompt, 2, 2048);
        assert_eq!(committed, 4096);

        let acq2 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq2.slot_id, acq1.slot_id);
        assert_eq!(acq2.reuse_len, 4096);

        let committed0 = tbl.release_cancelled_prefix_checkpoint(acq2.slot_id, &prompt, 0, 2048);
        assert_eq!(committed0, 0);
        let acq3 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq3.reuse_len, 0);
    }

    #[test]
    fn prompt_park_compaction_warmup_16k_restore_0ulp() {
        // Simulate single-slot 16 GB GPU (`StickySlotTable::new(1)`) + 2 GiB Host-RAM Park Pool:
        //   1. Session A (16K tokens) finishes turn 1 on slot 0.
        //   2. Compaction warm-up B (`max_tokens=1`, 512 tokens) arrives and evicts slot 0.
        //      - Session A (`16384` tokens, ~512 MiB KV+recurrent) is parked to Host RAM (cost model: H2D ~21 ms << Prefill ~3,200 ms).
        //      - Warm-up B (`512` tokens) is bypassed by cost model (`< 2048` tokens -> never parked).
        //   3. Session A (turn 2, `16384 + 64` tokens) arrives -> restores exact `0-ULP` KV+recurrent
        //      bytes from Host RAM and prefills only the 64-token tail!
        let mut pool = PromptParkPool::new(2 * (1024 * 1024 * 1024));
        let prompt_a: Vec<u32> = (1..=16_384).collect();
        let prompt_b_warmup: Vec<u32> = (90_000..90_512).collect();
        let mut prompt_a_turn2 = prompt_a.clone();
        prompt_a_turn2.extend(50_000..50_064);

        // Cost model check: 16K parks (`true`), 512-token warmup bypasses (`false`)
        assert!(should_park_or_restore(
            prompt_a.len(),
            512 * 1024 * 1024,
            24.0,
            5000.0
        ));
        assert!(!should_park_or_restore(
            prompt_b_warmup.len(),
            16 * 1024 * 1024,
            24.0,
            5000.0
        ));

        // Park Inkling-2-Mini & Qwen3.8 indivisible KV + recurrent snapshots
        for (model_sha, quant) in [
            ("inkling2-flist-v2-4.0", "flist_v2_4bpw"),
            ("qwen38-flist-3.5", "flist_v1_3.5bpw"),
        ] {
            let kv_ref: Vec<u8> = (0..65_536).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
            let rec_ref: Vec<u8> = (0..16_384).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
            let snap = ParkedPromptSnapshot {
                kv_bytes: kv_ref.clone(),
                recurrent_bytes: rec_ref.clone(),
            };
            let key = PromptParkKey::from_tokens(model_sha, quant, &prompt_a);
            assert!(pool.park(key, prompt_a.clone(), snap));

            // Turn 2 restores exact 0-ULP bytes + metadata
            let restored = pool
                .restore_longest_prefix(model_sha, quant, &prompt_a_turn2)
                .expect("16K session must restore after warmup interruption");
            assert_eq!(restored.key.token_len, prompt_a.len());
            assert_eq!(restored.key.prefix_token_hash, prefix_token_hash(&prompt_a));
            assert_eq!(restored.snapshot.kv_bytes, kv_ref);
            assert_eq!(restored.snapshot.recurrent_bytes, rec_ref);
        }
        assert!(pool.used_bytes() <= pool.budget_bytes());
    }

    #[test]
    fn prompt_park_lru_eviction_a_b_c_a_zero_leaks() {
        // Budget fits exactly 2 snapshots (2 × 4096 = 8192 B):
        // Park A -> Park B -> Park C (evicts LRU A) -> A misses, B & C hit, used_bytes exact!
        let mut pool = PromptParkPool::new(8192);
        let mk = |tag: u32| -> (Vec<u32>, ParkedPromptSnapshot) {
            let toks: Vec<u32> = (0..2048).map(|i| tag * 10_000 + i).collect();
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![tag as u8; 3072],
                recurrent_bytes: vec![(tag + 1) as u8; 1024],
            };
            (toks, snap)
        };
        let (ta, sa) = mk(1);
        let (tb, sb) = mk(2);
        let (tc, sc) = mk(3);

        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &ta), ta.clone(), sa));
        assert_eq!(pool.used_bytes(), 4096);
        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &tb), tb.clone(), sb));
        assert_eq!(pool.used_bytes(), 8192);
        // Touch B so A remains LRU
        let mut tb_ext = tb.clone();
        tb_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &tb_ext).is_some());

        // Park C -> must evict LRU A, preserving `used_bytes <= 8192` with 0 leaks
        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &tc), tc.clone(), sc));
        assert_eq!(pool.used_bytes(), 8192);
        assert_eq!(pool.evictions, 1);

        let mut ta_ext = ta.clone();
        ta_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &ta_ext).is_none());
        let mut tc_ext = tc.clone();
        tc_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &tc_ext).is_some());

        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn basalt_1183_short_request_evicts_short_slot_preserving_150k_session() {
        // Reproduce basalt#1183: 2-slot server (`--parallel 2`):
        // - Slot 0 holds a 150,000-token coding session (`last_used = 10`).
        // - Slot 1 holds a 500-token short utility prompt (`last_used = 11`, MORE RECENT!).
        // - A 341-token short request arrives: pure LRU would evict Slot 0 (150K!).
        //   Cost-aware eviction MUST evict Slot 1 (500 tokens) and keep Slot 0 (150K) intact!
        let mut tbl = StickySlotTable::new(2);
        tbl.advance_tick(9);

        let long_150k: Vec<u32> = (1..=150_000).collect();
        let s0 = tbl.acquire(&long_150k).unwrap();
        assert_eq!(s0.slot_id, 0);
        tbl.release_cached(s0.slot_id, long_150k.clone()); // last_used = 10

        let short_500: Vec<u32> = (500_000..500_500).collect();
        let s1 = tbl.acquire(&short_500).unwrap();
        assert_eq!(s1.slot_id, 1);
        tbl.release_cached(s1.slot_id, short_500); // last_used = 11

        // 341-token interrupting request (e.g. title summary / tool query)
        let short_341: Vec<u32> = (900_000..900_341).collect();
        let (acq_short, evicted) = tbl.acquire_with_eviction_info(&short_341).unwrap();
        assert_eq!(
            acq_short.slot_id, s1.slot_id,
            "must evict short Slot 1 (500 toks), NOT 150K Slot 0!"
        );
        assert_eq!(acq_short.reuse_len, 0);
        let ev = evicted.expect("Slot 1 was IdleCached");
        assert_eq!(ev.tokens.len(), 500);
        assert!(
            !ev.should_park,
            "500-token short slot must bypass Host-RAM Park"
        );
        tbl.release_cached(acq_short.slot_id, short_341);

        // Next turn of the 150K coding session: 100% in-place VRAM hit (zero re-prefill!)
        let mut long_turn2 = long_150k;
        long_turn2.extend(700_000..700_032);
        let acq_long = tbl.acquire(&long_turn2).unwrap();
        assert_eq!(acq_long.slot_id, s0.slot_id);
        assert_eq!(acq_long.reuse_len, 150_000);
        assert_eq!(tbl.cache_hits, 1);
        assert_eq!(tbl.reused_tokens, 150_000);
    }

    #[test]
    fn starvation_free_abandoned_long_slot_reclaimed_after_max_idle_age() {
        let policy = EvictionPolicy {
            long_threshold_tokens: 4_096,
            max_idle_age: 16,
            min_park_tokens: 2_048,
        };
        let mut tbl = StickySlotTable::with_policy(2, policy);

        // Slot 0: 20K long session (will become abandoned)
        let s0 = tbl.acquire(&[1, 2]).unwrap();
        tbl.release_cached(s0.slot_id, (1..=20_000).collect()); // last_used = 1

        // Advance logical clock past `max_idle_age = 16`
        tbl.advance_tick(20);

        // Slot 1: fresh 500-token short session (`age = 0`) -> score = 500
        // Slot 0: expired 20K session (`age = 21 >= 16`, tier drops 1 -> 0)
        // Advance enough so Slot 0's decayed score `20_000 / (age + 1)` < 500 -> `age >= 40`
        tbl.advance_tick(30);
        let s1 = tbl.acquire(&[9, 10]).unwrap();
        tbl.release_cached(s1.slot_id, (100_000..100_500).collect()); // last_used = 52, age = 0, score = 500
                                                                      // Slot 0 now has age = 51 >= max_idle_age (tier = 0) and score = 20_000 / 52 = 384 < 500!

        let (acq, ev) = tbl.acquire_with_eviction_info(&[777, 778]).unwrap();
        assert_eq!(
            acq.slot_id, s0.slot_id,
            "abandoned long slot must be reclaimed once expired and decayed (starvation-free)"
        );
        assert!(ev.is_some());
    }

    #[test]
    fn forced_long_slot_eviction_auto_parks_to_host_ram_and_restores_0ulp() {
        // Both slots hold protected long sessions (Slot 0 = 16K, Slot 1 = 32K).
        // A third session arrives -> cost-aware policy picks the cheaper 16K Slot 0
        // AND automatically parks Slot 0's KV+recurrent snapshot into Host-RAM PromptParkPool!
        let mut tbl = StickySlotTable::new(2);
        let mut pool = PromptParkPool::new(16 * 1024 * 1024);

        let sess_a: Vec<u32> = (1..=16_384).collect();
        let sess_b: Vec<u32> = (100_000..132_768).collect();
        let sess_c: Vec<u32> = (500_000..500_256).collect();

        let a = tbl.acquire(&sess_a).unwrap();
        tbl.release_cached(a.slot_id, sess_a.clone());
        let b = tbl.acquire(&sess_b).unwrap();
        tbl.release_cached(b.slot_id, sess_b.clone());

        let ref_kv: Vec<u8> = (0..4096).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let ref_rec: Vec<u8> = (0..1024).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();

        let acq_c = tbl
            .acquire_with_auto_park(
                &sess_c,
                &mut pool,
                "ink2-flist-v2",
                "3.5bpw",
                |evicted_slot, evicted_toks| {
                    assert_eq!(evicted_slot, a.slot_id);
                    assert_eq!(evicted_toks.len(), 16_384);
                    Some(ParkedPromptSnapshot {
                        kv_bytes: ref_kv.clone(),
                        recurrent_bytes: ref_rec.clone(),
                    })
                },
            )
            .unwrap();
        assert_eq!(
            acq_c.slot_id, a.slot_id,
            "cheaper 16K Slot 0 must be evicted before heavier 32K Slot 1"
        );
        assert_eq!(tbl.auto_parked_evictions, 1);
        assert_eq!(pool.parks, 1);

        // Session A returns on next turn -> restores exact 0-ULP KV+recurrent bytes from Host RAM!
        let mut sess_a_turn2 = sess_a;
        sess_a_turn2.extend(900_000..900_016);
        let restored = pool
            .restore_longest_prefix("ink2-flist-v2", "3.5bpw", &sess_a_turn2)
            .expect("auto-parked 16K Session A must restore from Host RAM");
        assert_eq!(restored.key.token_len, 16_384);
        assert_eq!(restored.snapshot.kv_bytes, ref_kv);
        assert_eq!(restored.snapshot.recurrent_bytes, ref_rec);
    }

    #[test]
    fn single_flight_cold_follower_threshold_and_active_prefix_sharing_829() {
        // 1. Threshold predicate matches Lean 4 `shouldCoalesceColdFollower829`:
        assert!(!should_coalesce_cold_follower(
            256,
            0,
            255,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(!should_coalesce_cold_follower(
            4096,
            512,
            2048,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(!should_coalesce_cold_follower(
            4096,
            0,
            511,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(!should_coalesce_cold_follower(
            4096,
            0,
            4096,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(should_coalesce_cold_follower(
            4096,
            0,
            512,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(should_coalesce_cold_follower(
            32_128,
            0,
            32_000,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));

        // 2. Active-slot immutable prefix registration + checkpoint discovery + destination slot:
        let mut tbl = StickySlotTable::new(4);
        let mut store = GdnPromptEndStore::new(8);
        let shared: Vec<u32> = (1..=1024).collect();
        let mut p0 = shared.clone();
        p0.extend(2000..2032);
        let mut p1 = shared.clone();
        p1.extend(3000..3032);

        // Slot 0 becomes Active and publishes its immutable prefix [0..1024).
        let acq0 = tbl.acquire(&p0).unwrap();
        assert_eq!(acq0.slot_id, 0);
        assert_eq!(tbl.active_immutable_prefix_len(0), 0);
        tbl.register_active_immutable_prefix(0, shared.clone());
        assert_eq!(tbl.active_immutable_prefix_len(0), 1024);
        store.save_for_slot(
            0,
            2,
            prefix_token_hash(&shared),
            shared.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1, 2, 3],
            vec![0.5],
            1,
            1,
            vec![],
        );

        // While Slot 0 is STILL Active, Follower p1 discovers (src=0, pos=1024) and acquires dst != 0.
        let found = tbl.find_active_checkpoint_source(&p1, &store);
        assert_eq!(found, Some((0, 1024)));
        let (dst, evicted) = tbl.acquire_destination_slot_for_clone(1024).unwrap();
        assert_ne!(dst, 0);
        assert!(evicted.is_none());

        // Releasing Slot 0 clears its Active immutable prefix entry.
        tbl.release_cached(0, p0);
        assert_eq!(tbl.active_immutable_prefix_len(0), 0);
        assert_eq!(tbl.find_active_checkpoint_source(&p1, &store), None);
    }

    #[test]
    fn red_green_1058_single_flight_aligned_pos_matches_oracle_all_25600_cases() {
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, select_single_flight_shared_pos_pair_1058_ir,
        };

        // Concrete C=8 identical 32,768 case from #1058: H=32,767 fails #1032, K=32,704 passes!
        assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            32_768, 32_767, 4096, true, false
        ));
        assert_eq!(
            select_single_flight_shared_pos_pair_1058_ir(32_768, 32_768, 32_768, 4096, true),
            32_704
        );
        assert_eq!(
            select_single_flight_shared_pos_group_1058(32_768, &[32_768; 7], 32_767, 4096, true),
            32_704
        );
        // Non-FP32 mode returns 0 so followers never stall on an unusable INT8 checkpoint.
        assert_eq!(
            select_single_flight_shared_pos_pair_1058_ir(32_768, 32_768, 32_768, 4096, false),
            0
        );
        assert_eq!(
            select_single_flight_shared_pos_group_1058(32_768, &[32_768; 7], 32_767, 4096, false),
            0
        );

        // Exact #1058 25,600-case exhaustive matrix vs ascending brute-force oracle:
        // L = 32,768..=32,831 (64), suffix_l in 10 values, suffix_f in 10 values, max_b in 4 values.
        let suffixes = [0usize, 1, 16, 31, 32, 33, 63, 64, 95, 128];
        let max_bs = [4096usize, 8192, 16384, 32768];
        let mut raw_h_pass = 0usize;
        let mut max_mult64_pass = 0usize;
        let mut ir_pass = 0usize;
        for l in 32_768usize..=32_831 {
            for &sl in &suffixes {
                let leader_len = l + sl;
                for &sf in &suffixes {
                    let follower_len = l + sf;
                    let h = l.min(leader_len - 1).min(follower_len - 1);
                    let k64 = (h / 64) * 64;
                    for &mb in &max_bs {
                        let mbu = mb as u64;
                        let both = |k: usize| -> bool {
                            k >= COLD_PREFIX_SHARE_MIN_TOKENS
                                && can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    leader_len as u64,
                                    k as u64,
                                    mbu,
                                    true,
                                    false,
                                )
                                && can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    follower_len as u64,
                                    k as u64,
                                    mbu,
                                    true,
                                    false,
                                )
                        };
                        if both(h) {
                            raw_h_pass += 1;
                        }
                        if both(k64) {
                            max_mult64_pass += 1;
                        }
                        let got_ir = select_single_flight_shared_pos_pair_1058_ir(
                            leader_len as u64,
                            follower_len as u64,
                            l as u64,
                            mbu,
                            true,
                        ) as usize;
                        // Exhaustive brute-force descending reference over all 64-multiples >= 512:
                        let mut oracle = 0usize;
                        let mut cand = k64;
                        while cand >= COLD_PREFIX_SHARE_MIN_TOKENS {
                            if both(cand) {
                                oracle = cand;
                                break;
                            }
                            cand -= 64;
                        }
                        assert_eq!(
                            got_ir, oracle,
                            "mismatch L={l} leader={leader_len} follower={follower_len} max_b={mb}"
                        );
                        if got_ir > 0 {
                            ir_pass += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(raw_h_pass, 256);
        assert_eq!(max_mult64_pass, 25_288);
        assert_eq!(ir_pass, 25_522);

        // Multi-follower shrinking re-checks every existing follower against the smaller K.
        // Leader=32,800 (rem=32), F1=32,805 (rem=37), F2=32,769 (rem=1 < 32 under max_b=4096!):
        // Under #1207 (`suffix >= 3`), K=32,768 leaves F2 with suffix=1 (invalid), so BOTH upper_h
        // bounds shrink cleanly to K=28,672!
        assert_eq!(
            select_single_flight_shared_pos_group_1058(
                32_800,
                &[32_805, 32_769],
                32_768,
                4096,
                true
            ),
            28_672
        );
        assert_eq!(
            select_single_flight_shared_pos_group_1058(
                32_800,
                &[32_805, 32_769],
                32_760,
                4096,
                true
            ),
            28_672
        );
    }

    #[test]
    fn red_green_1046_idle_ckpt_cost_select_192_matrix_and_isolation() {
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_prefer_longer_idle_ckpt_1046_ir,
        };

        // Exact #1046 192-condition matrix:
        // s in [512, 2048, 4096, 8192, 16384, 20480] (6)
        // d in [4096, 8192, 16384, 20480] (4)
        // mismatch_at_d_minus_1 in [false, true] (2)
        // mode in [ExactFp32, RestingInt8] (2)
        // slot_order in [(0,1), (1,0)] (2) => 6 * 4 * 2 * 2 * 2 = 192 cases!
        let s_vals = [512usize, 2048, 4096, 8192, 16_384, 20_480];
        let d_vals = [4096usize, 8192, 16_384, 20_480];
        let q: Vec<u32> = (0..20_571usize)
            .map(|i| 1000 + (i as u32 % 30_000))
            .collect();
        let delta = 4096usize;
        let max_b = 18_432u64;

        let mut switched_to_b = 0usize;
        let mut kept_a = 0usize;

        for &s in &s_vals {
            for &d in &d_vals {
                for &corrupt_last in &[false, true] {
                    for &mode in &[
                        GdnRestQuantMode::ExactFp32,
                        GdnRestQuantMode::RestingInt8ValueAxis,
                    ] {
                        for &(slot_a, slot_b) in &[(0usize, 1usize), (1usize, 0usize)] {
                            let mut tbl = StickySlotTable::new(2);
                            let mut store = GdnPromptEndStore::new(8);
                            let tok_a = q[..s].to_vec();
                            let mut tok_b = q[..d].to_vec();
                            if corrupt_last {
                                tok_b[d - 1] += 1;
                            }
                            for i in 0..128usize {
                                tok_b.push(1000 + ((999 + i) as u32 % 30_000));
                            }
                            // Place A and B in exact order into IdleCached.
                            let _ = tbl.acquire(&tok_a);
                            let _ = tbl.acquire(&tok_b);
                            tbl.release_cached(slot_a, tok_a.clone());
                            tbl.release_cached(slot_b, tok_b.clone());
                            store.save_for_slot(
                                slot_b,
                                d / 512,
                                prefix_token_hash(&tok_b[..d]),
                                d,
                                mode,
                                vec![7u8; 16],
                                vec![1.0f32; 4],
                                1,
                                4,
                                Vec::new(),
                            );

                            let live_s = tbl.peek_exact_idle_strict_reuse_len_filtered(
                                &q,
                                |_, eff_len, rlen| {
                                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                        eff_len as u64,
                                        rlen as u64,
                                        max_b,
                                        true,
                                        false,
                                    )
                                },
                            );
                            assert_eq!(live_s, s);
                            let cand = tbl.peek_best_idle_checkpoint_candidate_filtered(
                                &q,
                                &store,
                                |_, pos, m| {
                                    m == GdnRestQuantMode::ExactFp32
                                        && can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                            q.len() as u64,
                                            pos as u64,
                                            max_b,
                                            true,
                                            false,
                                        )
                                },
                            );
                            let choose_b = cand.is_some_and(|(sid, pos, lcp)| {
                                sid == slot_b
                                    && should_prefer_longer_idle_ckpt_1046_ir(
                                        q.len() as u64,
                                        live_s as u64,
                                        pos as u64,
                                        tok_b.len() as u64,
                                        lcp as u64,
                                        delta as u64,
                                        true,
                                        true,
                                    )
                            });
                            if choose_b {
                                assert!(!corrupt_last, "1-ID mismatch MUST NEVER switch to B");
                                assert_eq!(
                                    mode,
                                    GdnRestQuantMode::ExactFp32,
                                    "INT8 checkpoint MUST NEVER switch to B"
                                );
                                assert!(d >= s + delta);
                                // Acquiring B MUST leave unselected Slot A untouched in IdleCached!
                                let ckpt = tbl
                                    .acquire_specific_idle_checkpoint_slot(
                                        slot_b, &q, d, &mut store,
                                    )
                                    .expect("acquire slot B");
                                assert_eq!(ckpt.prompt_end_pos, d);
                                assert_eq!(
                                    tbl.peek_exact_idle_strict_reuse_len_filtered(&q, |_, _, _| {
                                        true
                                    }),
                                    s,
                                    "unselected Slot A must remain intact in IdleCached"
                                );
                                switched_to_b += 1;
                            } else {
                                kept_a += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            switched_to_b, 24,
            "#1046: expected exactly 24 switches to B"
        );
        assert_eq!(kept_a, 168, "#1046: expected exactly 168 kept live A");
    }

    #[test]
    fn statetier_vaxis_int8_compresses_gdn_by_74pct_and_expands_slot_capacity_388x() {
        // Issue #554 (StateTier, arXiv:2612.07603):
        // Value-axis symmetric INT8 + FP32 scale: 132 B/row vs 512 B/row FP32 (-74.22% / 3.88x).
        let n_rows = 32 * 128; // 1 GDN layer = 4096 value channels x 128 key dims
        let cols = 128usize;
        let fp32_bytes = GdnRestQuantMode::ExactFp32.compressed_bytes(n_rows, cols);
        let i8_bytes = GdnRestQuantMode::RestingInt8ValueAxis.compressed_bytes(n_rows, cols);
        assert_eq!(fp32_bytes, 2 * 1024 * 1024); // 2.00 MiB/layer
        assert_eq!(i8_bytes, 4096 * 132); // 540,672 B/layer
        let reduction_pct = 100.0 * (1.0 - (i8_bytes as f64) / (fp32_bytes as f64));
        assert!(
            reduction_pct > 74.0,
            "expected > 74% reduction, got {reduction_pct:.2}%"
        );

        // Synthetic GDN state with distinct per-value-channel dynamic ranges (0.01x .. 100x)
        let mut gdn = vec![0.0f32; n_rows * cols];
        for r in 0..n_rows {
            let amp = if r % 17 == 0 {
                0.0 // test exact zero row
            } else {
                0.01 * ((r % 100) + 1) as f32
            };
            for c in 0..cols {
                let phase = ((r * 31 + c * 17) as f32).sin();
                gdn[r * cols + c] = amp * phase;
            }
        }

        // Value-axis INT8 roundtrip error strictly bounded by amax_r / 254.0 + tiny fp32 eps
        let snap_i8 = ParkedPromptSnapshot::from_gdn_fp32(
            Vec::new(),
            &gdn,
            cols,
            GdnRestQuantMode::RestingInt8ValueAxis,
        );
        assert_eq!(snap_i8.recurrent_bytes.len(), i8_bytes);
        let deq = snap_i8
            .restore_gdn_fp32(n_rows, cols, GdnRestQuantMode::RestingInt8ValueAxis)
            .unwrap();
        for r in 0..n_rows {
            let row = &gdn[r * cols..(r + 1) * cols];
            let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_err = row
                .iter()
                .zip(&deq[r * cols..(r + 1) * cols])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= amax / 254.0 + 1e-6,
                "row {r}: max_err={max_err} exceeded half-step bound {}",
                amax / 254.0
            );
        }

        // Opt-out ExactFp32 mode preserves 0-ULP bit-exact roundtrip
        let snap_fp32 = ParkedPromptSnapshot::from_gdn_fp32(
            Vec::new(),
            &gdn,
            cols,
            GdnRestQuantMode::ExactFp32,
        );
        let restored_fp32 = snap_fp32
            .restore_gdn_fp32(n_rows, cols, GdnRestQuantMode::ExactFp32)
            .unwrap();
        assert_eq!(
            gdn.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            restored_fp32
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );

        // Same PromptParkPool budget (8 MiB) holds 3 exact FP32 layers (6 MiB) vs 15 INT8 layers (>= 3.5x!)
        let budget = 8 * 1024 * 1024;
        let mut pool_fp32 = PromptParkPool::new(budget);
        let mut pool_i8 = PromptParkPool::new(budget);
        for s in 0..16u32 {
            let toks = vec![s; 2048];
            let k = PromptParkKey::from_tokens("q4-nvfp4", "nvfp4", &toks);
            pool_fp32.park(k.clone(), toks.clone(), snap_fp32.clone());
            pool_i8.park(k, toks, snap_i8.clone());
        }
        assert_eq!(pool_fp32.len(), 4);
        assert_eq!(pool_i8.len(), 15);
        assert!(
            (pool_i8.len() as f64) / (pool_fp32.len() as f64) >= 3.5,
            "expected >= 3.5x slot capacity, got {}/{}",
            pool_i8.len(),
            pool_fp32.len()
        );
        assert!(pool_i8.used_bytes() <= budget);
    }
}

// ============================================================================
// Issue #398: Bounded Host-RAM Prompt/Recurrent State Parking (`0-ULP`)
// ============================================================================

/// Default safe Host-RAM parking budget (`4 GiB`) when `--prompt-park-gib` /
/// `LEANSONIC_PROMPT_PARK_GIB` is not explicitly specified.
pub const DEFAULT_PROMPT_PARK_GIB: usize = DEFAULT_PROMPT_PARK_GIB_SSOT;

/// Minimum context length (`2048` tokens) before PCIe D2H/H2D parking is considered;
/// short prompts (including `max_tokens=1` compaction warmups) are automatically bypassed.
pub const PROMPT_PARK_MIN_TOKENS: usize = PROMPT_PARK_MIN_TOKENS_SSOT;

/// Deterministic 64-bit FNV-1a prefix hash over token IDs (paired with exact token comparison
/// on lookup so hash collisions can never cause false prefix restores).
#[inline]
pub fn prefix_token_hash(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// PCIe transfer vs re-prefill cost bypass gate (Issue #398).
///
/// Returns `true` iff `token_len >= PROMPT_PARK_MIN_TOKENS` (`2048`) AND estimated H2D restore
/// time (`snapshot_bytes / (pcie_gbps * 1e9)`) is strictly less than estimated cold re-prefill
/// time (`token_len / prefill_tps`).
#[inline]
pub fn should_park_or_restore(
    token_len: usize,
    snapshot_bytes: usize,
    pcie_gbps: f64,
    prefill_tps: f64,
) -> bool {
    if token_len < PROMPT_PARK_MIN_TOKENS || snapshot_bytes == 0 {
        return false;
    }
    if pcie_gbps <= 0.0 || prefill_tps <= 0.0 {
        return false;
    }
    let t_h2d_s = (snapshot_bytes as f64) / (pcie_gbps * 1e9);
    let t_prefill_s = (token_len as f64) / prefill_tps;
    t_h2d_s < t_prefill_s
}

/// Computes a sound zero-GPU-read lower bound on the serialized QSA K/V + block-index byte size
/// of a `Qwen4` parked slot snapshot (`#688`).
///
/// Counts ONLY mandatory per-layer `k_cache` (`pos * row_bytes`), `v_cache` (`pos * row_bytes`),
/// and `idx_block_k` (`(pos >> 2) * 256`, naturally handling `pos < 4` remainders as `0`) using
/// checked arithmetic so it NEVER overestimates the actual snapshot size.
/// Returns `None` on arithmetic overflow (treated as exceeding any finite budget).
#[inline]
pub fn qwen4_park_kv_lower_bound_bytes(
    pos: usize,
    qsa_layers: usize,
    kv_mode: u32,
) -> Option<usize> {
    let row_bytes: usize = match kv_mode {
        2 => 2 * 128,     // NVFP4 KV
        1 => 2 * 256,     // INT8 KV
        _ => 2 * 256 * 2, // FP16 KV
    };
    let kv_slice_bytes = pos.checked_mul(row_bytes)?;
    let two_kv = kv_slice_bytes.checked_mul(2)?;
    let blk_slice_bytes = (pos >> 2).checked_mul(256)?;
    let per_layer = two_kv.checked_add(blk_slice_bytes)?;
    qsa_layers.checked_mul(per_layer)
}

/// Fixed `Q4KVPK01` header length in bytes (`magic: 8`, `pos: 8`, `kv_mode: 4`, `qsa_layers: 4`).
pub const Q4KVPK01_HEADER_BYTES: usize = Q4KVPK01_HEADER_BYTES_SSOT;

/// Fixed `Q4RECP01` header/framing bytes when `df2_ring_blob` is empty
/// (`magic: 8` + `ssm_len: 8` + `conv_len: 8` + `extra_len: 8`).
pub const Q4RECP01_HEADER_BYTES_NO_RING: usize = Q4RECP01_HEADER_BYTES_NO_RING_SSOT;

/// Fixed `Q4RECP01` header/framing bytes when `df2_ring_blob` is non-empty
/// (`Q4RECP01_HEADER_BYTES_NO_RING` + `df2_ring_len: 8`).
pub const Q4RECP01_HEADER_BYTES_WITH_RING: usize = Q4RECP01_HEADER_BYTES_WITH_RING_SSOT;

/// Exact serialized byte length of a `Q4KVPK01` host park buffer (`#736`).
///
/// Mirrors Lean 4 `q4_park_snapshot_exact_reservation_736`: uses `24 B` header + checked
/// arithmetic over `qsa_layers` (`k_cache`, `v_cache`, `idx_block_k`) and actual present
/// `scale_slices` (`k_scales` / `v_scales` when `sc_row_bytes > 0`), guaranteeing `0` `Vec`
/// reallocations during D2H serialization without changing the wire format.
#[inline]
pub fn qwen4_park_kv_exact_bytes(
    pos: usize,
    qsa_layers: usize,
    scale_slices: usize,
    kv_mode: u32,
) -> Option<usize> {
    let row_bytes: usize = match kv_mode {
        2 => 2 * 128,     // NVFP4 KV
        1 => 2 * 256,     // INT8 KV
        _ => 2 * 256 * 2, // FP16 KV
    };
    let sc_row_bytes: usize = match kv_mode {
        2 => 2 * 8 * 2, // NVFP4 KV scales
        1 => 4,         // INT8 KV scales
        _ => 0,         // FP16 KV (no scales)
    };
    let kv_slice_bytes = pos.checked_mul(row_bytes)?;
    let two_kv = kv_slice_bytes.checked_mul(2)?;
    let blk_slice_bytes = (pos >> 2).checked_mul(256)?;
    let per_layer_mandatory = two_kv.checked_add(blk_slice_bytes)?;
    let mandatory_total = qsa_layers.checked_mul(per_layer_mandatory)?;
    let sc_slice_bytes = pos.checked_mul(sc_row_bytes)?;
    let scales_total = scale_slices.checked_mul(sc_slice_bytes)?;
    Q4KVPK01_HEADER_BYTES
        .checked_add(mandatory_total)?
        .checked_add(scales_total)
}

/// Exact serialized byte length of a `Q4RECP01` host park buffer (`#736`).
///
/// Mirrors Lean 4 `q4_park_snapshot_exact_reservation_736`: uses `32 B` framing when
/// `df2_ring_len == 0` and `40 B` when `df2_ring_len > 0` with checked arithmetic,
/// guaranteeing `0` `Vec` reallocations even when a non-empty DFlash 2 KV ring is appended.
#[inline]
pub fn qwen4_park_rec_exact_bytes(
    ssm_len: usize,
    conv_f32_len: usize,
    extra_len: usize,
    df2_ring_len: usize,
) -> Option<usize> {
    let header = if df2_ring_len == 0 {
        Q4RECP01_HEADER_BYTES_NO_RING
    } else {
        Q4RECP01_HEADER_BYTES_WITH_RING
    };
    let conv_bytes = conv_f32_len.checked_mul(4)?;
    header
        .checked_add(ssm_len)?
        .checked_add(conv_bytes)?
        .checked_add(extra_len)?
        .checked_add(df2_ring_len)
}

/// Returns `true` iff a snapshot whose sound byte lower bound is `lower_bound_bytes` is
/// guaranteed to exceed the TOTAL `PromptParkPool` capacity `total_budget_bytes` (`#688`).
///
/// Mirrors Lean 4 `prompt_park_pre_d2h_reject_sound`:
/// - Strictly compares against `total_budget_bytes` (NOT remaining free space) so snapshots that
///   fit after LRU eviction are never prematurely discarded.
/// - Returns `false` when `lower_bound == total_budget_bytes` (boundary deferred to exact check).
/// - Returns `true` when `lower_bound > total_budget_bytes` or `lower_bound_bytes.is_none()`.
#[inline]
pub const fn prompt_park_exceeds_total_budget(
    lower_bound_bytes: Option<usize>,
    total_budget_bytes: usize,
) -> bool {
    match lower_bound_bytes {
        Some(lb) => lb > total_budget_bytes,
        None => true,
    }
}

/// Typed separation between `PromptParkPool` total-budget impossibility vs current free capacity
/// (`#846`, mirrors Lean 4 `PromptParkFit` / `classifyPromptParkFit` in `HadamardKvStickySlot.lean`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptParkFit {
    /// Fits in currently free RAM (`entry_bytes <= budget_bytes - used_bytes`) without eviction.
    FitsNow,
    /// Fits within total RAM budget (`entry_bytes <= budget_bytes`), requiring LRU eviction of older entries.
    FitsAfterEviction,
    /// Impossible to hold in Host-RAM pool (`budget_bytes == 0 || entry_bytes > budget_bytes`).
    ExceedsTotalBudget,
}

/// CLI / config `--prompt-park-mode` policy (`#846`, mirrors Lean 4 `PromptParkMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptParkMode {
    /// Default: park in Host-RAM when it fits total budget; fall back to `StreamingDiskEvictor` when oversized.
    #[default]
    Auto,
    /// Prefer direct bounded-RAM (`<= 32 MiB`) NVMe streaming eviction whenever disk cache is attached.
    Stream,
    /// Legacy Host-RAM-only image parking (never routes to streaming disk).
    Image,
}

impl PromptParkMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "stream" => Ok(Self::Stream),
            "image" => Ok(Self::Image),
            other => Err(format!(
                "invalid --prompt-park-mode `{other}` (expected `auto`, `stream`, or `image`)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Stream => "stream",
            Self::Image => "image",
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var("LEANSONIC_PROMPT_PARK_MODE") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v),
            _ => Ok(Self::Auto),
        }
    }
}

/// Resolved eviction routing target (`#846`, mirrors Lean 4 `PromptParkRoute`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptParkRoute {
    RamImage,
    StreamDisk,
    Drop,
}

/// Pure device-aware routing decision between Host-RAM image park, `StreamingDiskEvictor`,
/// and drop (`#846`, `#1503` `basalt#4675`).
/// Backed by Lean 4 `HardeningAudit1503.decidePromptParkRoute1503` (`decide_prompt_park_route_1503_ir`):
/// on integrated/unified-memory GPUs (`is_integrated_gpu = true`), `Auto` bypasses pointless
/// same-pool Host-RAM D2H copies (routing directly to `StreamDisk` if available, else `Drop`),
/// while discrete GPUs (`is_integrated_gpu = false`) preserve exact `0-ULP` parity.
#[inline]
pub const fn decide_prompt_park_route_for_device(
    mode: PromptParkMode,
    fit: PromptParkFit,
    has_disk_evictor: bool,
    is_integrated_gpu: bool,
) -> PromptParkRoute {
    let mode_code: u64 = match mode {
        PromptParkMode::Auto => 0,
        PromptParkMode::Stream => 1,
        PromptParkMode::Image => 2,
    };
    let fit_code: u64 = match fit {
        PromptParkFit::FitsNow => 0,
        PromptParkFit::FitsAfterEviction => 1,
        PromptParkFit::ExceedsTotalBudget => 2,
    };
    match crate::generated_low_ir::decide_prompt_park_route_1503_ir(
        mode_code,
        fit_code,
        has_disk_evictor,
        is_integrated_gpu,
    ) {
        0 => PromptParkRoute::RamImage,
        1 => PromptParkRoute::StreamDisk,
        _ => PromptParkRoute::Drop,
    }
}

/// Pure routing decision between Host-RAM image park, `StreamingDiskEvictor`, and drop (`#846`).
/// Mirrors Lean 4 `decidePromptParkRoute` (`streaming_disk_park_routing_and_staging_cap_846`)
/// for discrete GPUs (`is_integrated_gpu = false`).
#[inline]
pub const fn decide_prompt_park_route(
    mode: PromptParkMode,
    fit: PromptParkFit,
    has_disk_evictor: bool,
) -> PromptParkRoute {
    decide_prompt_park_route_for_device(mode, fit, has_disk_evictor, false)
}

/// Safe Host-RAM ceiling for `PromptParkPool` derived from currently available Host/cgroup RAM
/// (`avail_host_bytes / 2`, reserving >= 50% headroom to avoid Linux OOM-Kill; #683).
/// Mirrors Lean 4 `safePromptParkHostCap` in `HadamardKvStickySlot.lean`.
#[inline]
pub const fn safe_prompt_park_host_cap(avail_host_bytes: usize) -> usize {
    avail_host_bytes / 2
}

/// Pure helper clamping a requested `PromptParkPool` budget against available Host/cgroup RAM
/// (`min(requested_bytes, avail_host_bytes / 2)`; #683).
/// Mirrors Lean 4 `prompt_park_budget_clamped_to_host_avail` in `HadamardKvStickySlot.lean`.
#[inline]
pub const fn clamp_prompt_park_budget_to_avail(
    requested_bytes: usize,
    avail_host_bytes: usize,
) -> usize {
    let cap = safe_prompt_park_host_cap(avail_host_bytes);
    if requested_bytes < cap {
        requested_bytes
    } else {
        cap
    }
}

/// Pure resolver for `PromptParkPool` budget bytes given optional CLI override, optional env
/// override, and optional probed Host/cgroup available RAM (#683).
///
/// Returns `(budget_bytes, exceeded_host_avail)`:
/// - When neither CLI nor env override is set (default `4 GiB`), automatically clamps to
///   `safe_prompt_park_host_cap(avail)` whenever `avail_host_bytes` is `Some(avail)`.
/// - When explicitly overridden via CLI or env, honors the explicit request and sets
///   `exceeded_host_avail = true` if `requested_bytes > avail` so the caller can log a warning.
pub fn resolve_prompt_park_budget_bytes_with_avail(
    cli_gib: Option<usize>,
    env_gib: Option<usize>,
    avail_host_bytes: Option<usize>,
) -> (usize, bool) {
    let explicit = cli_gib.or(env_gib);
    match explicit {
        Some(gib) => {
            let requested = gib.saturating_mul(1024 * 1024 * 1024);
            let exceeded = avail_host_bytes.is_some_and(|avail| requested > avail);
            (requested, exceeded)
        }
        None => {
            let default_bytes = DEFAULT_PROMPT_PARK_GIB.saturating_mul(1024 * 1024 * 1024);
            let clamped = match avail_host_bytes {
                Some(avail) => clamp_prompt_park_budget_to_avail(default_bytes, avail),
                None => default_bytes,
            };
            (clamped, false)
        }
    }
}

/// Resolves the Host-RAM parking budget in bytes from CLI override (`--prompt-park-gib`) or
/// `LEANSONIC_PROMPT_PARK_GIB` env var (falling back to `DEFAULT_PROMPT_PARK_GIB = 4 GiB`,
/// automatically clamped to `safe_prompt_park_host_cap(avail_host_ram_bytes)` on Linux hosts and
/// cgroup-constrained containers; #683).
pub fn resolve_prompt_park_budget_bytes(cli_gib: Option<usize>) -> usize {
    let env_gib = std::env::var("LEANSONIC_PROMPT_PARK_GIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    let avail = crate::host_ram::probe_available_host_ram_bytes();
    let (budget, exceeded) = resolve_prompt_park_budget_bytes_with_avail(cli_gib, env_gib, avail);
    if exceeded {
        if let Some(avail_bytes) = avail {
            eprintln!(
                "[leansonic] WARNING: explicit PromptPark budget ({} MiB) exceeds available Host/cgroup RAM ({} MiB); OOM-Kill risk",
                budget / (1024 * 1024),
                avail_bytes / (1024 * 1024),
            );
        }
    }
    budget
}

/// Minimum, maximum, and default disk parking budget in GiB matching Lean 4
/// `ConfigSchema.lean` (`memory.prompt_park_disk_gib`, `domain := .natRange 0 1024`,
/// `defaultVal := .vNat 32`; `#864`).
pub const PROMPT_PARK_DISK_GIB_MIN: usize = PROMPT_PARK_DISK_GIB_MIN_SSOT;
pub const PROMPT_PARK_DISK_GIB_MAX: usize = PROMPT_PARK_DISK_GIB_MAX_SSOT;
pub const PROMPT_PARK_DISK_GIB_DEFAULT: usize = PROMPT_PARK_DISK_GIB_DEFAULT_SSOT;

/// Fail-closed parser for `--prompt-park-disk-gib` / `LEANSONIC_PROMPT_PARK_DISK_GIB`
/// matching Lean 4 `ConfigSchema.lean` (`0..=1024` GiB; `#864`).
pub fn parse_prompt_park_disk_gib(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!(
            "invalid --prompt-park-disk-gib / LEANSONIC_PROMPT_PARK_DISK_GIB `{raw}` \
             (expected integer in {PROMPT_PARK_DISK_GIB_MIN}..={PROMPT_PARK_DISK_GIB_MAX})"
        ));
    }
    let gib = trimmed.parse::<usize>().map_err(|_| {
        format!(
            "invalid --prompt-park-disk-gib / LEANSONIC_PROMPT_PARK_DISK_GIB `{raw}` \
             (expected integer in {PROMPT_PARK_DISK_GIB_MIN}..={PROMPT_PARK_DISK_GIB_MAX})"
        )
    })?;
    if gib > PROMPT_PARK_DISK_GIB_MAX {
        return Err(format!(
            "out-of-range --prompt-park-disk-gib / LEANSONIC_PROMPT_PARK_DISK_GIB `{gib}` \
             (expected integer in {PROMPT_PARK_DISK_GIB_MIN}..={PROMPT_PARK_DISK_GIB_MAX})"
        ));
    }
    Ok(gib)
}

/// Resolves disk parking budget in GiB with CLI precedence over `LEANSONIC_PROMPT_PARK_DISK_GIB`,
/// using the `32 GiB` default ONLY when both CLI and env are unset (`#864`).
pub fn resolve_prompt_park_disk_gib(
    cli_gib: Option<usize>,
    env_raw: Option<&str>,
) -> Result<usize, String> {
    if let Some(gib) = cli_gib {
        if gib > PROMPT_PARK_DISK_GIB_MAX {
            return Err(format!(
                "out-of-range --prompt-park-disk-gib `{gib}` \
                 (expected integer in {PROMPT_PARK_DISK_GIB_MIN}..={PROMPT_PARK_DISK_GIB_MAX})"
            ));
        }
        return Ok(gib);
    }
    match env_raw {
        None => Ok(PROMPT_PARK_DISK_GIB_DEFAULT),
        Some(raw) => parse_prompt_park_disk_gib(raw),
    }
}

/// Resolves disk parking budget in GiB from optional CLI flag or `LEANSONIC_PROMPT_PARK_DISK_GIB`
/// environment variable (`#864`).
pub fn resolve_prompt_park_disk_gib_from_env(cli_gib: Option<usize>) -> Result<usize, String> {
    let env_raw = std::env::var("LEANSONIC_PROMPT_PARK_DISK_GIB").ok();
    resolve_prompt_park_disk_gib(cli_gib, env_raw.as_deref())
}

/// Composite key identifying an indivisible parked prompt + recurrent state snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptParkKey {
    pub model_sha: String,
    pub quant_mode: String,
    pub prefix_token_hash: u64,
    pub token_len: usize,
    /// Optional Looped Adapter SHA-256 (empty when no adapter is attached; Issue #399).
    pub loop_adapter_sha: String,
    /// Active loop pass count (`1` = standard 48L, `2` = effective 64L; Issue #399).
    pub loop_passes: u32,
    /// Canonical 64-bit tenant isolation tag (`0` = unsalted; Issue `#1616`).
    pub cache_salt_tag: u64,
}

impl PromptParkKey {
    pub fn from_tokens(model_sha: &str, quant_mode: &str, tokens: &[u32]) -> Self {
        Self::from_tokens_with_loop(model_sha, quant_mode, tokens, "", 1)
    }

    pub fn from_tokens_with_loop(
        model_sha: &str,
        quant_mode: &str,
        tokens: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
    ) -> Self {
        Self {
            model_sha: model_sha.to_string(),
            quant_mode: quant_mode.to_string(),
            prefix_token_hash: prefix_token_hash(tokens),
            token_len: tokens.len(),
            loop_adapter_sha: loop_adapter_sha.to_string(),
            loop_passes,
            cache_salt_tag: 0,
        }
    }

    /// Attaches a canonical 64-bit tenant isolation tag (`#1616`).
    #[inline]
    pub const fn with_cache_salt_tag(mut self, cache_salt_tag: u64) -> Self {
        self.cache_salt_tag = cache_salt_tag;
        self
    }
}

/// Compression mode for resting (parked / prefix-cached) GDN recurrent states
/// (`StateTier`, arXiv:2612.07603, Issue #554).
///
/// Active (Running) slots ALWAYS execute in exact FP32 (`statetier_running_exact_invariant`),
/// preserving `0-ULP` decode/prefill non-interference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GdnRestQuantMode {
    /// Uncompressed exact FP32 (`512 B` per 128-key value row, `0-ULP` restore).
    ExactFp32,
    /// Per-value-channel symmetric INT8 + FP32 scale (`132 B` per 128-key value row,
    /// `-74.22%` memory reduction / `3.88x` slot capacity).
    #[default]
    RestingInt8ValueAxis,
}

impl GdnRestQuantMode {
    /// Resolve resting GDN quantization mode given whether KV cache is NVFP4 (`#570`).
    ///
    /// When `LEANSONIC_GDN_REST_QUANT` is explicitly set, honors the user override.
    /// Otherwise, defaults to `ExactFp32` (`ΔKLD = 0.00000000`, `0-ULP` restore) under
    /// `--kv nvfp4` (where compounded NVFP4 KV + INT8 GDN resting noise exceeded the
    /// `ΔKLD <= 0.002` budget in `#570`), and `RestingInt8ValueAxis` for FP16/INT8 KV.
    pub fn resolve_for_kv(env_val: Option<&str>, kv_is_nvfp4: bool) -> Self {
        match env_val.map(str::trim).filter(|s| !s.is_empty()) {
            Some(v) => Self::parse_str(v),
            None if kv_is_nvfp4 => Self::ExactFp32,
            None => Self::RestingInt8ValueAxis,
        }
    }

    /// Parse from `LEANSONIC_GDN_REST_QUANT` (`off|fp32|exact|0` -> `ExactFp32`),
    /// automatically defaulting to `ExactFp32` when `LEANSONIC_KV=nvfp4` (`#570`).
    pub fn from_env() -> Self {
        let kv_is_nvfp4 = std::env::var("LEANSONIC_KV")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("nvfp4"));
        let env_val = std::env::var("LEANSONIC_GDN_REST_QUANT").ok();
        Self::resolve_for_kv(env_val.as_deref(), kv_is_nvfp4)
    }

    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("fp32")
            || s.eq_ignore_ascii_case("exact")
            || s == "0"
            || s.eq_ignore_ascii_case("false")
        {
            Self::ExactFp32
        } else {
            Self::RestingInt8ValueAxis
        }
    }

    /// Exact byte size for `n_rows` value channels of width `cols` (`cols = 128` for Qwen4/Qwen3.8).
    /// Per-value-channel symmetric INT8 stores `cols` INT8 bytes + `4` FP32 scale bytes
    /// (`132 B` vs `512 B` per 128-key row = `-74.22%` / `3.88x` slot capacity).
    #[inline]
    pub const fn compressed_bytes(self, n_rows: usize, cols: usize) -> usize {
        match self {
            Self::ExactFp32 => n_rows.saturating_mul(cols).saturating_mul(4),
            Self::RestingInt8ValueAxis => n_rows.saturating_mul(cols.saturating_add(4)),
        }
    }
}

/// Quantize a resting FP32 GDN recurrent state `[n_rows, cols]` along the value axis
/// (one symmetric INT8 scale per value row) into a compact byte buffer:
/// `[n_rows * cols] i8` followed by `[n_rows * 4] f32` little-endian scales.
pub fn quantize_gdn_state_vaxis_i8(fp32: &[f32], cols: usize) -> Vec<u8> {
    assert!(cols > 0 && fp32.len().is_multiple_of(cols));
    let n_rows = fp32.len() / cols;
    let q_bytes = n_rows * cols;
    let mut out = vec![0u8; q_bytes + n_rows * 4];
    let (q_slice, sc_slice) = out.split_at_mut(q_bytes);
    for r in 0..n_rows {
        let row = &fp32[r * cols..(r + 1) * cols];
        let mut amax = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax * (1.0f32 / 127.0f32);
        let inv = if amax > 0.0f32 {
            127.0f32 / amax
        } else {
            0.0f32
        };
        sc_slice[r * 4..(r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let dst = &mut q_slice[r * cols..(r + 1) * cols];
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            *d = q as u8;
        }
    }
    out
}

/// Dequantize a value-axis INT8 resting GDN state buffer back into exact FP32 Running Slot memory.
pub fn dequantize_gdn_state_vaxis_i8(
    blob: &[u8],
    n_rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let q_bytes = n_rows.saturating_mul(cols);
    let expected = q_bytes.saturating_add(n_rows.saturating_mul(4));
    if blob.len() != expected {
        return Err(format!(
            "StateTier GDN INT8 blob size mismatch: got {}, expected {} (rows={n_rows}, cols={cols})",
            blob.len(),
            expected
        ));
    }
    let (q_slice, sc_slice) = blob.split_at(q_bytes);
    let mut out = vec![0.0f32; q_bytes];
    for r in 0..n_rows {
        let scale = f32::from_le_bytes(sc_slice[r * 4..(r + 1) * 4].try_into().unwrap());
        let src = &q_slice[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (d, &b) in dst.iter_mut().zip(src.iter()) {
            *d = (b as i8 as f32) * scale;
        }
    }
    Ok(out)
}

/// Indivisible Host-RAM snapshot of VRAM KV cache + recurrent (`SWA`/`DFlash2` or `GDN`/`Conv`/`PLE`) state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedPromptSnapshot {
    pub kv_bytes: Vec<u8>,
    pub recurrent_bytes: Vec<u8>,
}

impl ParkedPromptSnapshot {
    /// Pack a running FP32 GDN recurrent state into a resting snapshot under `mode`
    /// (`RestingInt8ValueAxis` achieves `-74.22%` / `3.88x` reduction for `cols = 128`).
    pub fn from_gdn_fp32(
        kv_bytes: Vec<u8>,
        gdn_fp32: &[f32],
        cols: usize,
        mode: GdnRestQuantMode,
    ) -> Self {
        let recurrent_bytes = match mode {
            GdnRestQuantMode::ExactFp32 => {
                let mut raw = Vec::with_capacity(gdn_fp32.len() * 4);
                for &v in gdn_fp32 {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                raw
            }
            GdnRestQuantMode::RestingInt8ValueAxis => quantize_gdn_state_vaxis_i8(gdn_fp32, cols),
        };
        Self {
            kv_bytes,
            recurrent_bytes,
        }
    }

    /// Restore a resting snapshot's GDN state back into exact FP32 Running Slot memory.
    pub fn restore_gdn_fp32(
        &self,
        n_rows: usize,
        cols: usize,
        mode: GdnRestQuantMode,
    ) -> Result<Vec<f32>, String> {
        match mode {
            GdnRestQuantMode::ExactFp32 => {
                let expected = n_rows.saturating_mul(cols).saturating_mul(4);
                if self.recurrent_bytes.len() != expected {
                    return Err(format!(
                        "ExactFp32 GDN blob mismatch: got {}, expected {expected}",
                        self.recurrent_bytes.len()
                    ));
                }
                Ok(self
                    .recurrent_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect())
            }
            GdnRestQuantMode::RestingInt8ValueAxis => {
                dequantize_gdn_state_vaxis_i8(&self.recurrent_bytes, n_rows, cols)
            }
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.kv_bytes
            .len()
            .saturating_add(self.recurrent_bytes.len())
    }

    /// Resident host memory footprint including any slack capacity in a reused `kv_bytes` buffer
    /// (`#812`). Identical to [`Self::byte_len`] for exact-reserved buffers (`capacity == len`).
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.kv_bytes
            .capacity()
            .max(self.kv_bytes.len())
            .saturating_add(self.recurrent_bytes.len())
    }
}

/// Hard upper cap (`2 GiB`) on a single recycled pageable `kv_bytes` buffer held in
/// [`PromptParkPool`] for alternating-conversation reuse (`#812`).
pub const PROMPT_PARK_MAX_SPARE_KV_BYTES: usize = PROMPT_PARK_MAX_SPARE_KV_BYTES_SSOT;

/// One LRU-tracked entry in `PromptParkPool`.
#[derive(Debug, Clone)]
pub struct ParkedPromptEntry {
    pub key: PromptParkKey,
    pub tokens: Vec<u32>,
    pub snapshot: ParkedPromptSnapshot,
    pub last_used: u64,
    /// Issue `#1098`: `true` iff this snapshot was captured from a verified pure-prefill slot
    /// (`!slot_has_decode_tokens`) without post-decode GEMV contamination.
    pub pure_prefill_verified: bool,
    /// Issue `#1098`: `true` iff this snapshot's GDN state was captured in `ExactFp32`.
    pub gdn_exact_fp32: bool,
}

/// Bounded LRU Host-RAM Prompt/Recurrent State Parking Pool (Issue #398).
///
/// Backed by Lean 4 theorems in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`:
/// - `host_park_pool_capacity_conservation`: `∑ bytes(e) ≤ H_budget` at every step
/// - `host_park_lru_eviction_recovers_capacity`: exact capacity recovery, zero leaks
/// - `host_park_restore_metadata_invariant`: `Park -> Restore` preserves `(token_len, prefix_hash)` & `0-ULP`
#[derive(Debug, Clone)]
pub struct PromptParkPool {
    budget_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: Vec<ParkedPromptEntry>,
    /// At most one cleared pageable `kv_bytes` buffer retained after a successful synchronous H2D
    /// restore (`#812`) to eliminate 64K first-touch minor page faults on the next alternating
    /// eviction. Strictly bounded by `min(2 GiB, budget/2, budget - used_bytes)` and always
    /// released before evicting any valid entry.
    spare_kv_buf: Option<Vec<u8>>,
    /// Issue `#1670`: Host-RAM payload bytes reserved for in-flight background NVMe restores so
    /// concurrently finishing GPU slots do not overcommit `budget_bytes`.
    async_restore_holdback_bytes_1670: usize,
    pub parks: u64,
    pub restores: u64,
    pub evictions: u64,
    pub spare_kv_recycles: u64,
    pub spare_kv_reuses: u64,
    /// Number of threshold-qualified (`>= 8 MiB`) Linux `glibc` `malloc_trim(0)` invocations (`#830`).
    pub heap_trims: u64,
    /// Number of superseded (strict-prefix or `<= 25%` checkpoint-covered tail-rewritten)
    /// entries reclaimed before LRU eviction (`#966`).
    pub superseded_drops: u64,
    /// Issue `#1098`: Number of matched parked RAM entries preserved (NOT popped) because the
    /// caller's pre-take eligibility guard (e.g. `#1032` short suffix / mode / purity) rejected
    /// reuse for the current prompt alone (whole-request non-destructive miss).
    pub pre_take_rejects_1098: u64,
    /// Issue `#1132`: Number of individual matched parked RAM candidates rejected by the pre-take
    /// eligibility guard (counted per rejected candidate, including longest `P` rejected before
    /// a shorter exact-ID fallback `S` rescues the request, and all rejected candidates on miss).
    pub pre_take_candidate_rejects_1132: u64,
    /// Issue `#1132`: Number of requests rescued by popping a shorter eligible exact-ID parked
    /// snapshot `S` when the longest pure `ExactFp32` exact-ID snapshot `P` was rejected solely
    /// by `#1032` tail-length eligibility (while leaving `P` untouched for subsequent turns).
    pub pre_take_fallback_rescues_1132: u64,
    /// Issue `#1132`: Number of fallback evaluations where `>= 2` exact-ID prefix candidates
    /// coexisted in the RAM pool.
    pub pre_take_multi_exact_on_fallback_1132: u64,
}

/// Longest common token prefix length (`#966`).
#[inline]
pub fn lcp_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Computes the token index immediately following the first post-preamble user turn (`#1695` /
/// `Strata#12649`), or `0` when `tokens` does not contain a multi-turn ChatML / Inkling boundary.
///
/// - Qwen4 / Qwen3.8 ChatML (`QWEN_TOK_IM_START_SSOT .. QWEN_TOK_IM_END_SSOT`): returns
///   `second_im_end + 1` once two closed `<|im_start|>...<|im_end|>` blocks exist (or
///   `tokens.len()` when a second `<|im_start|>` turn has opened after a closed system preamble).
/// - Inkling-2-Mini (`INK2_TOK_MSG_USER_1597_SSOT .. INK2_TOK_END_MESSAGE_1597_SSOT`): when a
///   system preamble (`INK2_TOK_MSG_SYSTEM_1597_SSOT`) precedes `TOK_MSG_USER`, returns the index
///   after the user turn's closing `TOK_END_MESSAGE` (or `tokens.len()` if still open).
pub fn first_post_preamble_turn_end_1695(tokens: &[u32]) -> usize {
    use crate::generated_spec::{
        INK2_TOK_END_MESSAGE_1597_SSOT, INK2_TOK_MSG_SYSTEM_1597_SSOT, INK2_TOK_MSG_USER_1597_SSOT,
        QWEN_TOK_IM_END_SSOT, QWEN_TOK_IM_START_SSOT,
    };

    let mut saw_ink_system = false;
    let mut in_ink_first_user = false;
    for (idx, &tok) in tokens.iter().enumerate() {
        if tok == INK2_TOK_MSG_SYSTEM_1597_SSOT {
            saw_ink_system = true;
        } else if saw_ink_system && !in_ink_first_user && tok == INK2_TOK_MSG_USER_1597_SSOT {
            in_ink_first_user = true;
        } else if in_ink_first_user && tok == INK2_TOK_END_MESSAGE_1597_SSOT {
            return idx + 1;
        }
    }
    if in_ink_first_user {
        return tokens.len();
    }

    let mut closed_qwen_turns = 0usize;
    let mut in_qwen_turn = false;
    for (idx, &tok) in tokens.iter().enumerate() {
        if tok == QWEN_TOK_IM_START_SSOT {
            in_qwen_turn = true;
        } else if in_qwen_turn && tok == QWEN_TOK_IM_END_SSOT {
            closed_qwen_turns += 1;
            in_qwen_turn = false;
            if closed_qwen_turns == 2 {
                return idx + 1;
            }
        }
    }
    if closed_qwen_turns == 1 && in_qwen_turn {
        return tokens.len();
    }
    0
}

/// Pure Lean 4 SSOT (`LowRustIR` `is_superseded_tail_snapshot_1695_ir`) predicate certifying
/// whether an already-parked snapshot `(e_key, e_tokens)` is superseded by an incoming
/// `(c_key, c_tokens)` via strict extension or `<= 25%` checkpoint-covered tail rewrite while
/// preserving distinct multi-agent sessions sharing a long system/tools preamble (`#966`, `#1695`).
#[inline]
pub fn is_superseded_tail_snapshot_1695(
    e_key: &PromptParkKey,
    e_tokens: &[u32],
    c_key: &PromptParkKey,
    c_tokens: &[u32],
    e_deepest_shared_ckpt: usize,
    c_covers_shared_ckpt: bool,
    e_first_user_turn_end: usize,
) -> bool {
    let same_identity = e_key.model_sha == c_key.model_sha
        && e_key.quant_mode == c_key.quant_mode
        && e_key.loop_adapter_sha == c_key.loop_adapter_sha
        && e_key.loop_passes == c_key.loop_passes;
    let lcp = lcp_len(e_tokens, c_tokens);
    crate::generated_low_ir::is_superseded_tail_snapshot_1695_ir(
        same_identity,
        e_tokens.len() as u64,
        c_tokens.len() as u64,
        lcp as u64,
        e_deepest_shared_ckpt as u64,
        c_covers_shared_ckpt,
        e_first_user_turn_end as u64,
    )
}

/// Pure Lean 4 SSOT (`LowRustIR` `is_superseded_tail_snapshot_1695_ir`) predicate certifying
/// whether an already-parked snapshot `(e_key, e_tokens)` is superseded by an incoming
/// `(c_key, c_tokens)` via strict extension or `<= 25%` checkpoint-covered tail rewrite (`#966`, `#1695`).
#[inline]
pub fn is_superseded_tail_snapshot_966(
    e_key: &PromptParkKey,
    e_tokens: &[u32],
    c_key: &PromptParkKey,
    c_tokens: &[u32],
    e_deepest_shared_ckpt: usize,
    c_covers_shared_ckpt: bool,
) -> bool {
    let first_user_end = first_post_preamble_turn_end_1695(e_tokens);
    is_superseded_tail_snapshot_1695(
        e_key,
        e_tokens,
        c_key,
        c_tokens,
        e_deepest_shared_ckpt,
        c_covers_shared_ckpt,
        first_user_end,
    )
}

#[derive(Default)]
struct RamSelectOutcome1132 {
    selected: Option<(usize, Option<usize>, usize)>,
    used_shorter_fallback: bool,
    candidate_rejects: u64,
    request_miss: bool,
    multi_exact_seen: bool,
}

impl PromptParkPool {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            tick: 0,
            entries: Vec::new(),
            spare_kv_buf: None,
            async_restore_holdback_bytes_1670: 0,
            parks: 0,
            restores: 0,
            evictions: 0,
            spare_kv_recycles: 0,
            spare_kv_reuses: 0,
            heap_trims: 0,
            superseded_drops: 0,
            pre_take_rejects_1098: 0,
            pre_take_candidate_rejects_1132: 0,
            pre_take_fallback_rescues_1132: 0,
            pre_take_multi_exact_on_fallback_1132: 0,
        }
    }

    #[inline]
    fn maybe_trim_heap(&mut self, destroyed_bytes: usize) {
        if crate::host_ram::should_trim_heap(destroyed_bytes) {
            let _ = crate::host_ram::release_free_heap_if_linux();
            self.heap_trims = self.heap_trims.saturating_add(1);
        }
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn entries(&self) -> &[ParkedPromptEntry] {
        &self.entries
    }

    /// Returns `true` iff `entry_bytes` can fit inside the pool's total configured budget
    /// (`budget_bytes > 0 && entry_bytes <= budget_bytes`), independent of current occupancy (`#846`).
    #[inline]
    pub fn holds_total_budget(&self, entry_bytes: usize) -> bool {
        self.budget_bytes > 0 && entry_bytes <= self.budget_bytes
    }

    /// Returns `true` iff `entry_bytes` fits in currently free RAM without evicting any entry (`#846`).
    #[inline]
    pub fn has_free_capacity(&self, entry_bytes: usize) -> bool {
        self.budget_bytes > 0 && entry_bytes <= self.budget_bytes.saturating_sub(self.used_bytes)
    }

    /// Classifies `entry_bytes` into `FitsNow` / `FitsAfterEviction` / `ExceedsTotalBudget` (`#846`).
    /// Mirrors Lean 4 `classifyPromptParkFit` (`streaming_disk_park_routing_and_staging_cap_846`).
    #[inline]
    pub fn classify_fit(&self, entry_bytes: usize) -> PromptParkFit {
        if !self.holds_total_budget(entry_bytes) {
            PromptParkFit::ExceedsTotalBudget
        } else if self.has_free_capacity(entry_bytes) {
            PromptParkFit::FitsNow
        } else {
            PromptParkFit::FitsAfterEviction
        }
    }

    /// Classifies an optional pre-D2H lower-bound byte estimate (`None` fails closed as
    /// `ExceedsTotalBudget`, `#846`).
    #[inline]
    pub fn classify_lower_bound_fit(&self, lower_bound_bytes: Option<usize>) -> PromptParkFit {
        match lower_bound_bytes {
            Some(lb) => self.classify_fit(lb),
            None => PromptParkFit::ExceedsTotalBudget,
        }
    }

    /// Capacity in bytes of the currently held spare recycled `kv_bytes` buffer (`0` if none, `#812`).
    #[inline]
    pub fn spare_kv_bytes(&self) -> usize {
        self.spare_kv_buf.as_ref().map_or(0, Vec::capacity)
    }

    /// Maximum allowed spare `kv_bytes` capacity under `#812` budget conservation:
    /// `min(2 GiB, budget / 2, budget - used_bytes)`.
    #[inline]
    pub fn spare_kv_cap_limit(&self) -> usize {
        PROMPT_PARK_MAX_SPARE_KV_BYTES
            .min(self.budget_bytes / 2)
            .min(self.budget_bytes.saturating_sub(self.used_bytes))
    }

    /// Takes ownership of the recycled spare `kv_bytes` buffer (if any) for the next D2H capture (`#812`).
    pub fn take_spare_kv_buf(&mut self) -> Option<Vec<u8>> {
        let buf = self.spare_kv_buf.take();
        if buf.is_some() {
            self.spare_kv_reuses = self.spare_kv_reuses.saturating_add(1);
        }
        buf
    }

    /// Clears and retains a restored `kv_bytes` buffer for reuse on the next alternating eviction
    /// (`#812`) iff `0 < cap <= min(2 GiB, budget / 2, budget - used_bytes)`. Returns `true` if
    /// retained, `false` if dropped due to budget or size bounds.
    pub fn recycle_kv_buf(&mut self, mut buf: Vec<u8>) -> bool {
        buf.clear();
        let cap = buf.capacity();
        if cap == 0 || cap > self.spare_kv_cap_limit() {
            // Also re-validate any existing spare against current free budget.
            if self.spare_kv_bytes() > self.spare_kv_cap_limit() {
                self.spare_kv_buf = None;
            }
            return false;
        }
        self.spare_kv_buf = Some(buf);
        self.spare_kv_recycles = self.spare_kv_recycles.saturating_add(1);
        true
    }

    /// Explicitly releases the retained spare `kv_bytes` buffer (e.g., on memory pressure or invalidation).
    pub fn release_spare_kv_buf(&mut self) {
        let destroyed = self.spare_kv_buf.take().map_or(0, |b| {
            let cap = b.capacity();
            drop(b);
            cap
        });
        self.maybe_trim_heap(destroyed);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        let mut destroyed: usize = 0;
        for e in self.entries.drain(..) {
            destroyed = destroyed
                .saturating_add(e.snapshot.kv_bytes.capacity())
                .saturating_add(e.snapshot.recurrent_bytes.capacity());
            drop(e);
        }
        self.used_bytes = 0;
        if let Some(b) = self.spare_kv_buf.take() {
            destroyed = destroyed.saturating_add(b.capacity());
            drop(b);
        }
        self.maybe_trim_heap(destroyed);
    }

    /// Reclaims existing parked entries superseded by `(incoming_key, incoming_tokens, incoming_checkpoints)`
    /// via Lean 4 SSOT `is_superseded_tail_snapshot_966_ir` (`#966`), returning
    /// `(dropped_entries, destroyed_heap_bytes)` so the caller can aggregate `malloc_trim(0)` (`#830`).
    pub fn drop_superseded(
        &mut self,
        incoming_key: &PromptParkKey,
        incoming_tokens: &[u32],
        incoming_checkpoints: &[usize],
    ) -> (usize, usize) {
        let mut dropped = 0usize;
        let mut destroyed_bytes = 0usize;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let lcp = lcp_len(&self.entries[idx].tokens, incoming_tokens);
            let shared_ckpt = incoming_checkpoints
                .iter()
                .copied()
                .filter(|&p| p > 0 && p <= lcp)
                .max()
                .unwrap_or(0);
            let superseded = is_superseded_tail_snapshot_966(
                &self.entries[idx].key,
                &self.entries[idx].tokens,
                incoming_key,
                incoming_tokens,
                shared_ckpt,
                shared_ckpt > 0,
            );
            if superseded {
                let evicted = self.entries.swap_remove(idx);
                let old_bytes = evicted.snapshot.resident_bytes();
                destroyed_bytes = destroyed_bytes
                    .saturating_add(evicted.snapshot.kv_bytes.capacity())
                    .saturating_add(evicted.snapshot.recurrent_bytes.capacity());
                drop(evicted);
                self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
                self.superseded_drops = self.superseded_drops.saturating_add(1);
                dropped += 1;
            } else {
                idx += 1;
            }
        }
        (dropped, destroyed_bytes)
    }

    /// Reclaims superseded entries and triggers at most one threshold-gated heap trim (`#966` / `#830`).
    pub fn drop_superseded_and_trim(
        &mut self,
        incoming_key: &PromptParkKey,
        incoming_tokens: &[u32],
        incoming_checkpoints: &[usize],
    ) -> usize {
        let (dropped, destroyed_bytes) =
            self.drop_superseded(incoming_key, incoming_tokens, incoming_checkpoints);
        self.maybe_trim_heap(destroyed_bytes);
        dropped
    }

    /// Issue `#1670`: Reserves host-RAM payload bytes for an in-flight background NVMe restore.
    #[inline]
    pub fn reserve_async_restore_holdback_1670(&mut self, bytes: usize) {
        self.async_restore_holdback_bytes_1670 =
            self.async_restore_holdback_bytes_1670.saturating_add(bytes);
    }

    /// Issue `#1670`: Releases host-RAM payload holdback on restore completion, cancellation, or error.
    #[inline]
    pub fn release_async_restore_holdback_1670(&mut self, bytes: usize) {
        self.async_restore_holdback_bytes_1670 =
            self.async_restore_holdback_bytes_1670.saturating_sub(bytes);
    }

    /// Issue `#1670`: Current host-RAM bytes held back for in-flight background NVMe restores.
    #[inline]
    pub fn async_restore_holdback_bytes_1670(&self) -> usize {
        self.async_restore_holdback_bytes_1670
    }

    /// Parks `(key, tokens, snapshot)` with explicit pure-prefill & `ExactFp32` provenance (`#1098`),
    /// reclaiming any superseded snapshots (`#966`) and spare recycled buffer BEFORE evicting
    /// unrelated entries. Returns `false` if `snapshot.resident_bytes() > budget_bytes`.
    pub fn park_with_checkpoints_and_provenance(
        &mut self,
        key: PromptParkKey,
        tokens: Vec<u32>,
        snapshot: ParkedPromptSnapshot,
        checkpoints: &[usize],
        pure_prefill_verified: bool,
        gdn_exact_fp32: bool,
    ) -> bool {
        let entry_bytes = snapshot.resident_bytes();
        let holdback_1670 = self.async_restore_holdback_bytes_1670 as u64;
        if !serve_q4_len_non_zero_1170_ir(entry_bytes as u64)
            || !crate::generated_low_ir::park_budget_fits_with_async_holdback_1670_ir(
                0,
                holdback_1670,
                entry_bytes as u64,
                self.budget_bytes as u64,
            )
        {
            return false;
        }
        let mut destroyed_bytes: usize = 0;
        // Replace existing entry with identical key if present
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.tokens == tokens)
        {
            let evicted = self.entries.swap_remove(pos);
            let old_bytes = evicted.snapshot.resident_bytes();
            destroyed_bytes = destroyed_bytes
                .saturating_add(evicted.snapshot.kv_bytes.capacity())
                .saturating_add(evicted.snapshot.recurrent_bytes.capacity());
            drop(evicted);
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }
        // Issue #966: Drop superseded strict-prefix / <=25% checkpoint-covered tail-rewritten
        // snapshots of the same session BEFORE touching spare buffers or evicting unrelated sessions.
        let (_, sup_destroyed) = self.drop_superseded(&key, &tokens, checkpoints);
        destroyed_bytes = destroyed_bytes.saturating_add(sup_destroyed);
        // Issue #812: Always drop any spare buffer BEFORE evicting a valid entry.
        if !crate::generated_low_ir::park_budget_fits_with_async_holdback_1670_ir(
            self.used_bytes.saturating_add(entry_bytes) as u64,
            holdback_1670,
            self.spare_kv_bytes() as u64,
            self.budget_bytes as u64,
        ) {
            if let Some(b) = self.spare_kv_buf.take() {
                destroyed_bytes = destroyed_bytes.saturating_add(b.capacity());
                drop(b);
            }
        }
        while !crate::generated_low_ir::park_budget_fits_with_async_holdback_1670_ir(
            self.used_bytes as u64,
            holdback_1670,
            entry_bytes as u64,
            self.budget_bytes as u64,
        ) {
            let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(lru_idx);
            let ev_bytes = evicted.snapshot.resident_bytes();
            destroyed_bytes = destroyed_bytes
                .saturating_add(evicted.snapshot.kv_bytes.capacity())
                .saturating_add(evicted.snapshot.recurrent_bytes.capacity());
            drop(evicted);
            self.used_bytes = self.used_bytes.saturating_sub(ev_bytes);
            self.evictions += 1;
        }
        self.tick = self.tick.saturating_add(1);
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.entries.push(ParkedPromptEntry {
            key,
            tokens,
            snapshot,
            last_used: self.tick,
            pure_prefill_verified,
            gdn_exact_fp32,
        });
        if self.spare_kv_bytes() > self.spare_kv_cap_limit() {
            if let Some(b) = self.spare_kv_buf.take() {
                destroyed_bytes = destroyed_bytes.saturating_add(b.capacity());
                drop(b);
            }
        }
        self.parks += 1;
        // Issue #830: Aggregate destroyed bytes across replacement/superseded/eviction/spare drops and
        // trim Linux glibc `[heap]` at most once per `park()` call (`destroyed_bytes >= 8 MiB`).
        self.maybe_trim_heap(destroyed_bytes);
        true
    }

    /// Parks `(key, tokens, snapshot)` into the bounded LRU pool, reclaiming any superseded
    /// strict-prefix or `<= 25%` checkpoint-covered tail-rewritten snapshots (`#966`) and
    /// releasing any spare recycled buffer BEFORE evicting unrelated entries.
    /// Returns `false` if `snapshot.resident_bytes() > budget_bytes`.
    pub fn park_with_checkpoints(
        &mut self,
        key: PromptParkKey,
        tokens: Vec<u32>,
        snapshot: ParkedPromptSnapshot,
        checkpoints: &[usize],
    ) -> bool {
        self.park_with_checkpoints_and_provenance(key, tokens, snapshot, checkpoints, false, false)
    }

    /// Parks `(key, tokens, snapshot)` into the bounded LRU pool, releasing any superseded
    /// strict-prefix snapshots (`#966`) and spare recycled buffer BEFORE evicting oldest entries.
    /// Returns `false` if `snapshot.resident_bytes() > budget_bytes`.
    pub fn park(
        &mut self,
        key: PromptParkKey,
        tokens: Vec<u32>,
        snapshot: ParkedPromptSnapshot,
    ) -> bool {
        self.park_with_checkpoints(key, tokens, snapshot, &[])
    }

    /// Looks up the longest strict-prefix (`entry.tokens.len() < prompt.len()`) parked snapshot
    /// matching `(model_sha, quant_mode)` and returns a `0-ULP` clone while refreshing LRU recency.
    pub fn restore_longest_prefix(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
    ) -> Option<ParkedPromptEntry> {
        self.restore_longest_prefix_respelled(model_sha, quant_mode, prompt, None)
            .map(|(entry, _)| entry)
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::restore_longest_prefix`].
    pub fn restore_longest_prefix_with_salt(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        cache_salt_tag: u64,
    ) -> Option<ParkedPromptEntry> {
        self.restore_longest_prefix_respelled_ref_with_salt(
            model_sha,
            quant_mode,
            prompt,
            None,
            cache_salt_tag,
        )
        .map(|(entry, _)| entry.clone())
    }

    /// Zero-copy borrowed variant of [`Self::restore_longest_prefix`] (`#701`).
    ///
    /// Returns a direct reference into the parked entry without cloning `kv_bytes`
    /// or `recurrent_bytes`, eliminating `200+ MiB` host-to-host memcpy on park hits.
    pub fn restore_longest_prefix_ref(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
    ) -> Option<&ParkedPromptEntry> {
        self.restore_longest_prefix_respelled_ref(model_sha, quant_mode, prompt, None)
            .map(|(entry, _)| entry)
    }

    /// Zero-copy borrowed variant of [`Self::restore_longest_prefix_respelled`] (`#701`).
    ///
    /// Looks up the longest strict-prefix parked snapshot matching `(model_sha, quant_mode)`,
    /// falling back to byte-equivalent BPE respelling reconciliation (`#682`) when `dec` is
    /// provided and no exact token-ID prefix exists. Updates LRU metadata in-place and returns
    /// `&ParkedPromptEntry` with `0` bytes of snapshot cloning.
    pub fn restore_longest_prefix_respelled_ref(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(&ParkedPromptEntry, Option<Vec<u32>>)> {
        self.restore_longest_prefix_respelled_ref_with_salt(model_sha, quant_mode, prompt, dec, 0)
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::restore_longest_prefix_respelled_ref`].
    pub fn restore_longest_prefix_respelled_ref_with_salt(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        cache_salt_tag: u64,
    ) -> Option<(&ParkedPromptEntry, Option<Vec<u32>>)> {
        let mut best_exact: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && n > 0
                    && n < prompt.len()
                    && prompt[..n] == e.tokens[..],
                e.key.cache_salt_tag,
                cache_salt_tag,
            ) && best_exact.is_none_or(|(_, best_n)| n > best_n)
            {
                best_exact = Some((idx, n));
            }
        }
        if let Some((idx, _)) = best_exact {
            self.tick = self.tick.saturating_add(1);
            self.entries[idx].last_used = self.tick;
            self.restores += 1;
            return Some((&self.entries[idx], None));
        }

        let dec = dec?;
        let mut best_respell: Option<(usize, usize, usize)> = None; // (idx, held_len, prompt_end)
        for (idx, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                e.key.model_sha == model_sha && e.key.quant_mode == quant_mode && n > 0,
                e.key.cache_salt_tag,
                cache_salt_tag,
            ) {
                let m = reconcile_respelled_prefix(&e.tokens, prompt, dec);
                if m.held_end == n
                    && m.prompt_end < prompt.len()
                    && best_respell.is_none_or(|(_, best_n, _)| n > best_n)
                {
                    best_respell = Some((idx, n, m.prompt_end));
                }
            }
        }
        let (idx, _, prompt_end) = best_respell?;
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used = self.tick;
        self.restores += 1;
        let entry = &self.entries[idx];
        let mut eff = Vec::with_capacity(entry.tokens.len() + (prompt.len() - prompt_end));
        eff.extend_from_slice(&entry.tokens);
        eff.extend_from_slice(&prompt[prompt_end..]);
        Some((entry, Some(eff)))
    }

    /// Looks up the longest strict-prefix parked snapshot matching `(model_sha, quant_mode)`,
    /// falling back to byte-equivalent BPE respelling reconciliation (`#682`) when `dec` is
    /// provided and no exact token-ID prefix exists.
    pub fn restore_longest_prefix_respelled(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(ParkedPromptEntry, Option<Vec<u32>>)> {
        self.restore_longest_prefix_respelled_ref(model_sha, quant_mode, prompt, dec)
            .map(|(entry, eff)| (entry.clone(), eff))
    }

    /// Issue `#1112`: Pure read-only candidate selection shared 1-to-1 between
    /// [`Self::peek_longest_prefix_respelled_matching_if`] and
    /// [`Self::take_longest_prefix_respelled_matching_if`]: exact-ID priority, first-seen
    /// tie-breaking, BPE respell fallback + effective length, and `(model_sha, quant_mode,
    /// loop_passes)` filtering with zero mutation and zero buffer clone.
    fn select_longest_prefix_respelled_matching(
        &self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(usize, Option<usize>, usize)> {
        let loop_ok =
            |e: &ParkedPromptEntry| expected_loop_passes.is_none_or(|lp| e.key.loop_passes == lp);
        let mut best_exact: Option<(usize, usize)> = None;
        let mut idx = 0usize;
        while sticky_respell_pair_in_bounds_1170_ir(idx as u64, self.entries.len() as u64, 0, 1) {
            let e = &self.entries[idx];
            let n = e.tokens.len();
            if e.key.model_sha == model_sha
                && e.key.quant_mode == quant_mode
                && loop_ok(e)
                && sticky_slot_strict_reuse_valid_1170_ir(n as u64, prompt.len() as u64)
                && prompt[..n] == e.tokens[..]
                && best_exact.is_none_or(|(_, best_n)| n > best_n)
            {
                best_exact = Some((idx, n));
            }
            idx += 1;
        }
        let selected: Option<(usize, Option<usize>)> = if let Some((idx, _)) = best_exact {
            Some((idx, None))
        } else if let Some(dec) = dec {
            let mut best_respell: Option<(usize, usize, usize)> = None;
            let mut ridx = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(
                ridx as u64,
                self.entries.len() as u64,
                0,
                1,
            ) {
                let e = &self.entries[ridx];
                let n = e.tokens.len();
                if e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && loop_ok(e)
                    && serve_q4_len_non_zero_1170_ir(n as u64)
                {
                    let m = reconcile_respelled_prefix(&e.tokens, prompt, dec);
                    if serve_q4_u64_eq_1170_ir(m.held_end as u64, n as u64)
                        && sticky_slot_strict_reuse_valid_1170_ir(
                            m.prompt_end as u64,
                            prompt.len() as u64,
                        )
                        && best_respell.is_none_or(|(_, best_n, _)| n > best_n)
                    {
                        best_respell = Some((ridx, n, m.prompt_end));
                    }
                }
                ridx += 1;
            }
            best_respell.map(|(idx, _, prompt_end)| (idx, Some(prompt_end)))
        } else {
            None
        };
        let (idx, respell_prompt_end) = selected?;
        let eff_len = match respell_prompt_end {
            None => prompt.len(),
            Some(prompt_end) => self.entries[idx]
                .tokens
                .len()
                .saturating_add(prompt.len().saturating_sub(prompt_end)),
        };
        Some((idx, respell_prompt_end, eff_len))
    }

    /// Issue `#1132`: Pure read-only candidate selection with optional shorter exact-ID fallback,
    /// shared 1-to-1 between [`Self::peek_longest_prefix_respelled_matching_with_fallback_1132`]
    /// and [`Self::take_longest_prefix_respelled_matching_with_fallback_1132`].
    ///
    /// - Fast path: evaluates `allow_selected` on the longest candidate first with ZERO extra
    ///   prefix scans when accepted.
    /// - Fallback path (`#1132`): ONLY when the longest candidate was an exact-ID match
    ///   (`respell_prompt_end.is_none()`) AND `allow_shorter_exact_fallback(&entry, eff_len)`
    ///   returns `true` (certified by Lean 4 `should_fallback_shorter_ram_exact_1132_ir` as
    ///   pure-prefill `ExactFp32` + matching loop + rejected solely by `#1032` tail length),
    ///   scans remaining exact-ID strict-prefix candidates (`idx != longest_idx`), independently
    ///   validates each via `allow_selected`, and selects the longest eligible one (first-seen
    ///   tie-breaking). Never falls back to BPE respelling when an exact match existed.
    #[allow(clippy::too_many_arguments)]
    fn select_eligible_prefix_respelled_matching_1132(
        &self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_selected: impl Fn(&ParkedPromptEntry, usize) -> bool,
        allow_shorter_exact_fallback: impl Fn(&ParkedPromptEntry, usize) -> bool,
    ) -> RamSelectOutcome1132 {
        let Some((idx, respell_prompt_end, eff_len)) = self
            .select_longest_prefix_respelled_matching(
                model_sha,
                quant_mode,
                expected_loop_passes,
                prompt,
                dec,
            )
        else {
            return RamSelectOutcome1132::default();
        };
        if allow_selected(&self.entries[idx], eff_len) {
            return RamSelectOutcome1132 {
                selected: Some((idx, respell_prompt_end, eff_len)),
                used_shorter_fallback: false,
                candidate_rejects: 0,
                request_miss: false,
                multi_exact_seen: false,
            };
        }
        if respell_prompt_end.is_none() && allow_shorter_exact_fallback(&self.entries[idx], eff_len)
        {
            let loop_ok = |e: &ParkedPromptEntry| {
                expected_loop_passes.is_none_or(|lp| e.key.loop_passes == lp)
            };
            let mut best_fb: Option<(usize, usize)> = None;
            let mut fb_rejects: u64 = 0;
            let mut saw_other_exact = false;
            let mut cand_idx = 0usize;
            while sticky_respell_pair_in_bounds_1170_ir(
                cand_idx as u64,
                self.entries.len() as u64,
                0,
                1,
            ) {
                if serve_q4_u64_eq_1170_ir(cand_idx as u64, idx as u64) {
                    cand_idx += 1;
                    continue;
                }
                let e = &self.entries[cand_idx];
                let n = e.tokens.len();
                if e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && loop_ok(e)
                    && sticky_slot_strict_reuse_valid_1170_ir(n as u64, prompt.len() as u64)
                    && prompt[..n] == e.tokens[..]
                {
                    saw_other_exact = true;
                    if allow_selected(e, prompt.len()) {
                        if best_fb.is_none_or(|(_, best_n)| n > best_n) {
                            best_fb = Some((cand_idx, n));
                        }
                    } else {
                        fb_rejects = fb_rejects.saturating_add(1);
                    }
                }
                cand_idx += 1;
            }
            if let Some((fb_idx, _)) = best_fb {
                return RamSelectOutcome1132 {
                    selected: Some((fb_idx, None, prompt.len())),
                    used_shorter_fallback: true,
                    candidate_rejects: 1u64.saturating_add(fb_rejects),
                    request_miss: false,
                    multi_exact_seen: saw_other_exact,
                };
            }
            return RamSelectOutcome1132 {
                selected: None,
                used_shorter_fallback: false,
                candidate_rejects: 1u64.saturating_add(fb_rejects),
                request_miss: true,
                multi_exact_seen: saw_other_exact,
            };
        }
        RamSelectOutcome1132 {
            selected: None,
            used_shorter_fallback: false,
            candidate_rejects: 1,
            request_miss: true,
            multi_exact_seen: false,
        }
    }

    /// Issue `#1112` + `#1132`: Read-only, non-destructive candidate peek matching
    /// [`Self::take_longest_prefix_respelled_matching_with_fallback_1132`] 1-to-1 without
    /// `swap_remove`, LRU/stat mutation, or buffer clone.
    #[allow(clippy::too_many_arguments)]
    pub fn peek_longest_prefix_respelled_matching_with_fallback_1132(
        &self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_selected: impl Fn(&ParkedPromptEntry, usize) -> bool,
        allow_shorter_exact_fallback: impl Fn(&ParkedPromptEntry, usize) -> bool,
    ) -> Option<usize> {
        let out = self.select_eligible_prefix_respelled_matching_1132(
            model_sha,
            quant_mode,
            expected_loop_passes,
            prompt,
            dec,
            allow_selected,
            allow_shorter_exact_fallback,
        );
        out.selected
            .map(|(idx, _, _)| self.entries[idx].tokens.len())
    }

    /// Issue `#1112`: Read-only, non-destructive candidate peek matching
    /// [`Self::take_longest_prefix_respelled_matching_if`] 1-to-1 without `swap_remove`,
    /// LRU/stat mutation, or buffer clone.
    pub fn peek_longest_prefix_respelled_matching_if(
        &self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_selected: impl Fn(&ParkedPromptEntry, usize) -> bool,
    ) -> Option<usize> {
        self.peek_longest_prefix_respelled_matching_with_fallback_1132(
            model_sha,
            quant_mode,
            expected_loop_passes,
            prompt,
            dec,
            allow_selected,
            |_, _| false,
        )
    }

    /// Issue `#1098` + `#728` + `#1132`: Like [`Self::take_longest_prefix_respelled_matching_if`],
    /// additionally supporting Lean 4–verified shorter exact-ID fallback when the longest exact-ID
    /// candidate fails `allow_selected` AND passes `allow_shorter_exact_fallback`
    /// (`should_fallback_shorter_ram_exact_1132_ir`).
    ///
    /// - Pops ONLY the selected entry (`swap_remove`), leaving any rejected longer entry `P`
    ///   (and its `last_used` LRU timestamp) completely untouched.
    /// - Separately accounts for per-candidate rejections (`pre_take_candidate_rejects_1132`),
    ///   whole-request misses (`pre_take_rejects_1098`), and shorter-history rescues
    ///   (`pre_take_fallback_rescues_1132`).
    #[allow(clippy::too_many_arguments)]
    pub fn take_longest_prefix_respelled_matching_with_fallback_1132(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_selected: impl Fn(&ParkedPromptEntry, usize) -> bool,
        allow_shorter_exact_fallback: impl Fn(&ParkedPromptEntry, usize) -> bool,
    ) -> Option<(ParkedPromptEntry, Option<Vec<u32>>)> {
        let out = self.select_eligible_prefix_respelled_matching_1132(
            model_sha,
            quant_mode,
            expected_loop_passes,
            prompt,
            dec,
            allow_selected,
            allow_shorter_exact_fallback,
        );
        if out.candidate_rejects > 0 {
            self.pre_take_candidate_rejects_1132 = self
                .pre_take_candidate_rejects_1132
                .saturating_add(out.candidate_rejects);
        }
        if out.multi_exact_seen {
            self.pre_take_multi_exact_on_fallback_1132 =
                self.pre_take_multi_exact_on_fallback_1132.saturating_add(1);
        }
        let Some((idx, respell_prompt_end, _eff_len)) = out.selected else {
            if out.request_miss {
                self.pre_take_rejects_1098 = self.pre_take_rejects_1098.saturating_add(1);
            }
            return None;
        };
        if out.used_shorter_fallback {
            self.pre_take_fallback_rescues_1132 =
                self.pre_take_fallback_rescues_1132.saturating_add(1);
        }
        let entry = self.entries.swap_remove(idx);
        self.used_bytes = self
            .used_bytes
            .saturating_sub(entry.snapshot.resident_bytes());
        self.restores += 1;
        let eff = respell_prompt_end.map(|prompt_end| {
            let mut v = Vec::with_capacity(entry.tokens.len() + (prompt.len() - prompt_end));
            v.extend_from_slice(&entry.tokens);
            v.extend_from_slice(&prompt[prompt_end..]);
            v
        });
        Some((entry, eff))
    }

    /// Issue `#1098` + `#728`: Separates selection (exact token-ID prefix first, else BPE-respelled
    /// longest strict prefix) from destructive ownership pop (`swap_remove`).
    ///
    /// Computes the effective prompt length (`prompt.len()` for exact match, or
    /// `entry.tokens.len() + (prompt.len() - prompt_end)` for BPE respelling) and invokes
    /// `allow_selected(&entry, eff_len)` **BEFORE** mutating the pool or allocating `eff`.
    /// - If `allow_selected` returns `false`: increments `pre_take_rejects_1098` and returns `None`
    ///   with `entries` order, LRU `last_used`, `used_bytes`, `restores`, and `spare_kv_buf`
    ///   completely unchanged (verified in `RamPreTakeGuard1098.lean`).
    /// - If `allow_selected` returns `true`: pops via `swap_remove`, subtracts `resident_bytes()`,
    ///   increments `restores`, and builds `eff` only when respelled (preserving `#728` order).
    pub fn take_longest_prefix_respelled_matching_if(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        allow_selected: impl Fn(&ParkedPromptEntry, usize) -> bool,
    ) -> Option<(ParkedPromptEntry, Option<Vec<u32>>)> {
        self.take_longest_prefix_respelled_matching_with_fallback_1132(
            model_sha,
            quant_mode,
            expected_loop_passes,
            prompt,
            dec,
            allow_selected,
            |_, _| false,
        )
    }

    /// Issue #728 (`Pop-Before-Park`, `HadamardKvStickySlot.lean::host_park_pop_before_park_ping_pong`):
    /// Zero-copy ownership pop (`swap_remove`, `0 B` clone) of the longest strict-prefix parked
    /// snapshot matching `(model_sha, quant_mode)` and optional `expected_loop_passes`.
    /// Immediately releases `entry.snapshot.byte_len()` from `used_bytes` so a subsequent
    /// `park(evicted)` of another conversation `B` succeeds whenever `max(size(A), size(B)) <= budget`
    /// without evicting `A` or failing under `size(A) + size(B) > budget`.
    pub fn take_longest_prefix_respelled_matching(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        expected_loop_passes: Option<u32>,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(ParkedPromptEntry, Option<Vec<u32>>)> {
        self.take_longest_prefix_respelled_matching_if(
            model_sha,
            quant_mode,
            expected_loop_passes,
            prompt,
            dec,
            |_, _| true,
        )
    }

    pub fn take_longest_prefix_respelled(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(ParkedPromptEntry, Option<Vec<u32>>)> {
        self.take_longest_prefix_respelled_matching(model_sha, quant_mode, None, prompt, dec)
    }
}

/// Lightweight GDN Prompt-End state checkpoint (`#613` Track 3, `#668` Tracks 2 & 3).
///
/// Snapshots post-prefill non-KV states (GDN recurrent + conv1d + opaque per-engine non-KV
/// metadata such as PLE/HC/QSA-idx-ring/drafter pointers) using `StateTier` (`ExactFp32` under
/// `--kv nvfp4` for `0-ULP` restore, or `RestingInt8ValueAxis` under FP16/INT8 KV for `-74.2%` RAM),
/// bound to `slot_id` and keyed by `(slot_id, prefix_hash, prompt_end_pos)` so multi-turn
/// Closed 3-role checkpoint protection enum generated from Lean 4 SSOT (`#1023`, `#1082`).
pub use crate::generated_spec::GdnCheckpointRole;

/// `<think>`-stripped / retried prefixes recover in-place without cold prefill and without
/// orphaned landmarks on slot eviction (`kindlingai/tessera#2007`).
#[derive(Debug, Clone)]
pub struct GdnPromptEndCheckpoint {
    pub slot_id: usize,
    pub turn_bucket: usize,
    pub prefix_hash: u64,
    pub prompt_end_pos: usize,
    pub mode: GdnRestQuantMode,
    pub ssm_blob: Vec<u8>,
    pub conv_f32: Vec<f32>,
    pub n_rows: usize,
    pub cols: usize,
    pub extra_non_kv: Vec<u8>,
    /// Marks a pre-tool-call turn anchor checkpoint (`#1023`): protected from same-bucket
    /// overwrites by non-anchor tool-call turns and evicted only after all non-anchor entries.
    pub is_anchor: bool,
    /// Marks a front interior edit-boundary anchor (`#1082`): protected independently from
    /// `is_anchor` (`TurnAnchor`) so subsequent turn-end/turn-anchor saves never clear or
    /// prematurely evict the front interior checkpoint.
    pub is_front_anchor: bool,
    /// Canonical 64-bit tenant isolation tag (`0` = unsalted; Issue `#1616`).
    pub cache_salt_tag: u64,
    last_used: u64,
}

impl GdnPromptEndCheckpoint {
    /// Returns the Lean 4 SSOT checkpoint protection role (`#1082`).
    #[inline]
    pub const fn role(&self) -> GdnCheckpointRole {
        if self.is_front_anchor {
            GdnCheckpointRole::FrontInteriorAnchor
        } else if self.is_anchor {
            GdnCheckpointRole::TurnAnchor
        } else {
            GdnCheckpointRole::TurnEnd
        }
    }

    /// Total allocated host heap capacity in bytes owned by this checkpoint (`#830`).
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.ssm_blob
            .capacity()
            .saturating_add(
                self.conv_f32
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(self.extra_non_kv.capacity())
    }
}

/// Bounded LRU store of `GdnPromptEndCheckpoint` snapshots (`#613` Track 3, `#668` Track 3).
#[derive(Debug, Clone)]
pub struct GdnPromptEndStore {
    max_entries: usize,
    entries: Vec<GdnPromptEndCheckpoint>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
    pub purges: u64,
    /// Number of threshold-qualified (`>= 8 MiB`) Linux `glibc` `malloc_trim(0)` invocations (`#830`).
    pub heap_trims: u64,
}

/// Minimum interior divergence offset (`512` tokens, Lean 4 SSOT `#787`, `#1082`).
pub const EDIT_MIN_DIV_POS: usize = crate::generated_spec::EDIT_MIN_DIV_POS_SSOT;

/// Default chunk alignment for interior checkpoints (`4,096` tokens, Lean 4 SSOT `#787`, `#1082`).
pub const EDIT_DEFAULT_CHUNK_ALIGN: usize = crate::generated_spec::EDIT_DEFAULT_CHUNK_ALIGN_SSOT;

/// Maximum bounded entries retained by [`EditBoundaryTracker`] (`64`, Lean 4 SSOT `#787`, `#1082`).
pub const EDIT_TRACKER_MAX_ENTRIES: usize = crate::generated_spec::EDIT_TRACKER_MAX_ENTRIES_SSOT;

/// Computes the aligned interior checkpoint position `floor_aligned(div_pos, align)` (`Issue #787`,
/// Lean 4 `LowRustIR` SSOT `#1082`: `FrontAnchorEdit1082.lean::interior_checkpoint_pos_aligned_and_bounded_1082`).
///
/// Aligns to `chunk_rows` whenever `div_pos >= chunk_rows && chunk_rows >= 512`, otherwise falls
/// back to the `512`-token `GdnPromptEndStore` bucket stride. Returns `None` for `div_pos < 512`.
#[inline]
pub const fn interior_checkpoint_pos(div_pos: usize, chunk_rows: usize) -> Option<usize> {
    let pos =
        crate::generated_low_ir::interior_checkpoint_pos_1082_ir(div_pos as u64, chunk_rows as u64)
            as usize;
    if pos == 0 {
        None
    } else {
        Some(pos)
    }
}

#[derive(Debug, Clone, Copy)]
struct EditBoundaryEntry {
    prefix_root_hash: u64,
    last_div_pos: usize,
    target_ckpt: usize,
    hits: u32,
    last_used: u64,
}

/// Bounded (`<= 64` entries) recurring interior-edit boundary tracker (`Issue #787`, clean-room
/// distillation of `ashhart/TensorFold#7636`).
///
/// Tracks `(prefix_root_hash, div_pos, hits)` across requests sharing the first `512` tokens.
/// When an interior divergence (`512 <= div_pos < prev.len()`) recurs (`hits >= 2` within
/// `|div_pos - prev_div| <= align_rows`), recommends placing a `GdnPromptEndStore` checkpoint at
/// `floor_aligned(div_pos, align_rows)` during prefill so subsequent edits resume at `0-ULP`
/// without cold recomputation from token `0`. Append-only workloads never fire (`0%` overhead).
#[derive(Debug, Clone)]
pub struct EditBoundaryTracker {
    max_entries: usize,
    entries: Vec<EditBoundaryEntry>,
    tick: u64,
}

impl Default for EditBoundaryTracker {
    fn default() -> Self {
        Self::new(EDIT_TRACKER_MAX_ENTRIES)
    }
}

impl EditBoundaryTracker {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Vec::new(),
            tick: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Observes an interior divergence at `div_pos` (`512 <= div_pos < prompt.len()`) and returns
    /// `Some(aligned_pos)` once recurring or multi-offset front edits (`hits >= 2`) are confirmed.
    ///
    /// Issue `#1082`: Instead of resetting `hits = 1` when alternating front edits occur more than
    /// `align_rows` apart (e.g., `16K` and `25K`), monotonically promotes the earliest common
    /// stable front boundary `min(prev_target, cand_ckpt)` via Lean 4 `LowRustIR` guards.
    pub fn observe_divergence(
        &mut self,
        prompt: &[u32],
        div_pos: usize,
        align_rows: usize,
    ) -> Option<usize> {
        if prompt.len() <= EDIT_MIN_DIV_POS || div_pos < EDIT_MIN_DIV_POS || div_pos >= prompt.len()
        {
            return None;
        }
        let cand_ckpt = interior_checkpoint_pos(div_pos, align_rows)?;
        let root_hash = prefix_token_hash(&prompt[..EDIT_MIN_DIV_POS]);
        self.tick = self.tick.saturating_add(1);

        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.prefix_root_hash == root_hash)
        {
            e.last_used = self.tick;
            e.hits = crate::generated_low_ir::edit_tracker_next_hits_1082_ir(e.hits as u64) as u32;
            e.last_div_pos = div_pos;
            e.target_ckpt = crate::generated_low_ir::edit_tracker_next_target_1082_ir(
                e.target_ckpt as u64,
                cand_ckpt as u64,
            ) as usize;
            return if crate::generated_low_ir::edit_tracker_can_recommend_1082_ir(
                e.hits as u64,
                e.target_ckpt as u64,
                0,
                prompt.len() as u64,
            ) {
                Some(e.target_ckpt)
            } else {
                None
            };
        }

        if self.entries.len() >= self.max_entries {
            if let Some((ev_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(ev_idx);
            }
        }
        self.entries.push(EditBoundaryEntry {
            prefix_root_hash: root_hash,
            last_div_pos: div_pos,
            target_ckpt: cand_ckpt,
            hits: 1,
            last_used: self.tick,
        });
        None
    }

    /// Queries an already-confirmed (`hits >= 2`) interior checkpoint recommendation for `prompt`
    /// that strictly advances past `reuse_len` (`reuse_len < ckpt_pos < prompt.len()`).
    pub fn recommended_ckpt(&self, prompt: &[u32], reuse_len: usize) -> Option<usize> {
        if prompt.len() <= EDIT_MIN_DIV_POS {
            return None;
        }
        let root_hash = prefix_token_hash(&prompt[..EDIT_MIN_DIV_POS]);
        let e = self
            .entries
            .iter()
            .find(|e| e.prefix_root_hash == root_hash)?;
        if crate::generated_low_ir::edit_tracker_can_recommend_1082_ir(
            e.hits as u64,
            e.target_ckpt as u64,
            reuse_len as u64,
            prompt.len() as u64,
        ) {
            Some(e.target_ckpt)
        } else {
            None
        }
    }
}

/// Restored `(ssm_f32, conv_f32)` pair returned by `GdnPromptEndStore::restore`.
pub type GdnRestoredState = (Vec<f32>, Vec<f32>);

impl GdnPromptEndStore {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Vec::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            purges: 0,
            heap_trims: 0,
        }
    }

    #[inline]
    fn maybe_trim_heap(&mut self, destroyed_bytes: usize) {
        if crate::host_ram::should_trim_heap(destroyed_bytes) {
            let _ = crate::host_ram::release_free_heap_if_linux();
            self.heap_trims = self.heap_trims.saturating_add(1);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Total host heap bytes currently retained across all stored checkpoints (`#1058`).
    #[inline]
    pub fn total_allocated_bytes(&self) -> usize {
        self.entries
            .iter()
            .fold(0usize, |acc, e| acc.saturating_add(e.allocated_bytes()))
    }

    /// Purges all checkpoints bound to `slot_id` (Track 3 orphan landmark prevention, `#668`).
    /// Must be called whenever `slot_id` is evicted, reset, or freed.
    pub fn purge_slot(&mut self, slot_id: usize) -> usize {
        let before = self.entries.len();
        let mut destroyed_bytes: usize = 0;
        self.entries.retain(|e| {
            if e.slot_id == slot_id {
                destroyed_bytes = destroyed_bytes.saturating_add(e.allocated_bytes());
                false
            } else {
                true
            }
        });
        let removed = before.saturating_sub(self.entries.len());
        self.purges += removed as u64;
        self.maybe_trim_heap(destroyed_bytes);
        removed
    }

    /// Issue `#1064`: Returns the `prompt_end_pos` of an existing live `is_anchor` checkpoint
    /// stored on `(slot_id, turn_bucket)`, if any.
    pub fn existing_bucket_anchor_pos(&self, slot_id: usize, turn_bucket: usize) -> Option<usize> {
        self.entries
            .iter()
            .find(|e| e.slot_id == slot_id && e.turn_bucket == turn_bucket && e.is_anchor)
            .map(|e| e.prompt_end_pos)
    }

    /// Saves a pre-packed slot-bound prompt-end checkpoint with bucket-overwrite and bounded
    /// LRU eviction (`entries.len() <= max_entries`, `#668` Track 3).
    /// Backward-compatible wrapper calling [`Self::save_for_slot_with_anchor`] with `is_anchor = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn save_for_slot(
        &mut self,
        slot_id: usize,
        turn_bucket: usize,
        prefix_hash: u64,
        prompt_end_pos: usize,
        mode: GdnRestQuantMode,
        ssm_blob: Vec<u8>,
        conv_f32: Vec<f32>,
        n_rows: usize,
        cols: usize,
        extra_non_kv: Vec<u8>,
    ) {
        self.save_for_slot_with_anchor(
            slot_id,
            turn_bucket,
            prefix_hash,
            prompt_end_pos,
            mode,
            ssm_blob,
            conv_f32,
            n_rows,
            cols,
            extra_non_kv,
            false,
        );
    }

    /// Saves a pre-packed slot-bound prompt-end checkpoint with `#1023` turn-anchor protection.
    /// Delegates to [`Self::save_for_slot_with_role`] with `TurnAnchor` / `TurnEnd`.
    #[allow(clippy::too_many_arguments)]
    pub fn save_for_slot_with_anchor(
        &mut self,
        slot_id: usize,
        turn_bucket: usize,
        prefix_hash: u64,
        prompt_end_pos: usize,
        mode: GdnRestQuantMode,
        ssm_blob: Vec<u8>,
        conv_f32: Vec<f32>,
        n_rows: usize,
        cols: usize,
        extra_non_kv: Vec<u8>,
        is_anchor: bool,
    ) {
        let role = if is_anchor {
            GdnCheckpointRole::TurnAnchor
        } else {
            GdnCheckpointRole::TurnEnd
        };
        self.save_for_slot_with_role(
            slot_id,
            turn_bucket,
            prefix_hash,
            prompt_end_pos,
            mode,
            ssm_blob,
            conv_f32,
            n_rows,
            cols,
            extra_non_kv,
            role,
        );
    }

    /// Saves a pre-packed slot-bound checkpoint with Lean 4 SSOT 3-role protection (`#1023`, `#1082`):
    /// - Each slot independently protects up to 1 `FrontInteriorAnchor` and 1 `TurnAnchor`:
    ///   saving a `TurnAnchor` clears only previous `TurnAnchor` markers on `slot_id` and NEVER
    ///   clears `FrontInteriorAnchor` (gated by `gdn_ckpt_should_clear_role_1082_ir`).
    /// - Same-bucket overwrite eligibility is gated by `gdn_ckpt_can_overwrite_role_1082_ir` and
    ///   exact-match role promotion by `gdn_ckpt_merge_exact_role_1082_ir`.
    /// - Bounded eviction (`entries.len() >= max_entries`) uses `gdn_ckpt_victim_better_role_1082_ir`
    ///   to evict unprotected `TurnEnd` entries before either `TurnAnchor` or `FrontInteriorAnchor`.
    #[allow(clippy::too_many_arguments)]
    pub fn save_for_slot_with_role(
        &mut self,
        slot_id: usize,
        turn_bucket: usize,
        prefix_hash: u64,
        prompt_end_pos: usize,
        mode: GdnRestQuantMode,
        ssm_blob: Vec<u8>,
        conv_f32: Vec<f32>,
        n_rows: usize,
        cols: usize,
        extra_non_kv: Vec<u8>,
        role: GdnCheckpointRole,
    ) {
        self.save_for_slot_with_role_and_salt(
            slot_id,
            turn_bucket,
            prefix_hash,
            prompt_end_pos,
            mode,
            ssm_blob,
            conv_f32,
            n_rows,
            cols,
            extra_non_kv,
            role,
            0,
        );
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::save_for_slot_with_role`] binding
    /// `cache_salt_tag` to the stored checkpoint so cross-tenant reads never match.
    #[allow(clippy::too_many_arguments)]
    pub fn save_for_slot_with_role_and_salt(
        &mut self,
        slot_id: usize,
        turn_bucket: usize,
        prefix_hash: u64,
        prompt_end_pos: usize,
        mode: GdnRestQuantMode,
        ssm_blob: Vec<u8>,
        conv_f32: Vec<f32>,
        n_rows: usize,
        cols: usize,
        extra_non_kv: Vec<u8>,
        role: GdnCheckpointRole,
        cache_salt_tag: u64,
    ) {
        self.tick = self.tick.saturating_add(1);
        let incoming_role_u64 = role.as_u64();
        for e in &mut self.entries {
            if crate::generated_low_ir::gdn_ckpt_should_clear_role_1082_ir(
                e.slot_id == slot_id,
                e.role().as_u64(),
                incoming_role_u64,
            ) {
                e.is_anchor = false;
                e.is_front_anchor = false;
            }
        }
        // Issue `#1094`: 2-pass target selection — search exact `(slot_id, prefix_hash,
        // prompt_end_pos, cache_salt_tag)` match FIRST across all entries so an earlier same-bucket
        // `TurnEnd` entry can never clobber a different checkpoint or create duplicate keys.
        let exact_idx = self.entries.iter().position(|e| {
            crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                crate::generated_low_ir::gdn_ckpt_is_exact_key_1094_ir(
                    e.slot_id as u64,
                    slot_id as u64,
                    e.prefix_hash,
                    prefix_hash,
                    e.prompt_end_pos as u64,
                    prompt_end_pos as u64,
                ),
                e.cache_salt_tag,
                cache_salt_tag,
            )
        });
        let target_idx = exact_idx.or_else(|| {
            self.entries.iter().position(|e| {
                crate::generated_low_ir::gdn_ckpt_can_overwrite_role_1082_ir(
                    e.slot_id == slot_id,
                    e.turn_bucket == turn_bucket,
                    false,
                    e.role().as_u64(),
                    incoming_role_u64,
                )
            })
        });
        if let Some(idx) = target_idx {
            let exact_match = exact_idx.is_some();
            let e = &mut self.entries[idx];
            let prev_role_u64 = e.role().as_u64();
            let next_role = if exact_match {
                GdnCheckpointRole::from_u64(
                    crate::generated_low_ir::gdn_ckpt_merge_exact_role_1082_ir(
                        prev_role_u64,
                        incoming_role_u64,
                    ),
                )
            } else {
                role
            };
            if !exact_match
                || crate::generated_low_ir::gdn_ckpt_should_update_bucket_on_exact_1094_ir(
                    prev_role_u64,
                    incoming_role_u64,
                )
            {
                e.turn_bucket = turn_bucket;
            }
            e.prefix_hash = prefix_hash;
            e.prompt_end_pos = prompt_end_pos;
            e.mode = mode;
            e.is_anchor = matches!(next_role, GdnCheckpointRole::TurnAnchor);
            e.is_front_anchor = matches!(next_role, GdnCheckpointRole::FrontInteriorAnchor);
            e.cache_salt_tag = cache_salt_tag;
            let old_ssm = std::mem::replace(&mut e.ssm_blob, ssm_blob);
            let old_conv = std::mem::replace(&mut e.conv_f32, conv_f32);
            let old_extra = std::mem::replace(&mut e.extra_non_kv, extra_non_kv);
            e.n_rows = n_rows;
            e.cols = cols;
            e.last_used = self.tick;
            let destroyed_bytes = old_ssm
                .capacity()
                .saturating_add(
                    old_conv
                        .capacity()
                        .saturating_mul(std::mem::size_of::<f32>()),
                )
                .saturating_add(old_extra.capacity());
            drop(old_ssm);
            drop(old_conv);
            drop(old_extra);
            self.maybe_trim_heap(destroyed_bytes);
            return;
        }
        let mut destroyed_bytes: usize = 0;
        if self.entries.len() >= self.max_entries && !self.entries.is_empty() {
            let mut ev_idx = 0usize;
            for idx in 1..self.entries.len() {
                let cand = &self.entries[idx];
                let best = &self.entries[ev_idx];
                if crate::generated_low_ir::gdn_ckpt_victim_better_role_1082_ir(
                    cand.role().as_u64(),
                    best.role().as_u64(),
                    cand.last_used,
                    best.last_used,
                ) {
                    ev_idx = idx;
                }
            }
            let evicted = self.entries.swap_remove(ev_idx);
            destroyed_bytes = destroyed_bytes.saturating_add(evicted.allocated_bytes());
            drop(evicted);
        }
        self.entries.push(GdnPromptEndCheckpoint {
            slot_id,
            turn_bucket,
            prefix_hash,
            prompt_end_pos,
            mode,
            ssm_blob,
            conv_f32,
            n_rows,
            cols,
            extra_non_kv,
            is_anchor: matches!(role, GdnCheckpointRole::TurnAnchor),
            is_front_anchor: matches!(role, GdnCheckpointRole::FrontInteriorAnchor),
            cache_salt_tag,
            last_used: self.tick,
        });
        self.maybe_trim_heap(destroyed_bytes);
    }

    /// Returns all valid `prompt_end_pos` (`0 < pos <= tokens.len()`) bound to `slot_id`
    /// whose `prefix_hash` matches `prefix_token_hash(&tokens[..pos])` (`#966`).
    pub fn checkpoint_lens_for_slot(&self, slot_id: usize, tokens: &[u32]) -> Vec<usize> {
        let mut out = Vec::new();
        for e in &self.entries {
            if e.slot_id == slot_id
                && e.prompt_end_pos > 0
                && e.prompt_end_pos <= tokens.len()
                && prefix_token_hash(&tokens[..e.prompt_end_pos]) == e.prefix_hash
                && !out.contains(&e.prompt_end_pos)
            {
                out.push(e.prompt_end_pos);
            }
        }
        out
    }

    /// Returns the longest valid `prompt_end_pos` (`0 < pos <= max_pos < prompt.len()`) bound to
    /// `slot_id` whose `prefix_hash` matches `prefix_token_hash(&prompt[..pos])`.
    pub fn peek_longest_pos_for_slot(
        &self,
        slot_id: usize,
        prompt: &[u32],
        max_pos: usize,
    ) -> Option<usize> {
        self.peek_longest_pos_for_slot_filtered(slot_id, prompt, max_pos, |_, _| true)
    }

    /// Issue `#1032`: Filtered variant of [`Self::peek_longest_pos_for_slot`] checking
    /// `allow_ckpt(prompt_end_pos, mode)` before accepting a candidate checkpoint.
    pub fn peek_longest_pos_for_slot_filtered(
        &self,
        slot_id: usize,
        prompt: &[u32],
        max_pos: usize,
        allow_ckpt: impl Fn(usize, GdnRestQuantMode) -> bool,
    ) -> Option<usize> {
        let cap = max_pos.min(prompt.len().saturating_sub(1));
        if cap == 0 {
            return None;
        }
        let mut best_pos: Option<usize> = None;
        for e in &self.entries {
            if e.slot_id == slot_id
                && e.prompt_end_pos > 0
                && e.prompt_end_pos <= cap
                && best_pos.is_none_or(|b| e.prompt_end_pos > b)
                && allow_ckpt(e.prompt_end_pos, e.mode)
                && prefix_token_hash(&prompt[..e.prompt_end_pos]) == e.prefix_hash
            {
                best_pos = Some(e.prompt_end_pos);
            }
        }
        best_pos
    }

    /// Returns the longest valid `prompt_end_pos` (`0 < pos <= max_held_pos <= held_tokens.len()`)
    /// bound to `slot_id` whose `prefix_hash` matches `prefix_token_hash(&held_tokens[..pos])`
    /// (used for BPE respelling checkpoint recovery; `#682`).
    pub fn peek_longest_pos_for_slot_by_held(
        &self,
        slot_id: usize,
        held_tokens: &[u32],
        max_held_pos: usize,
    ) -> Option<usize> {
        self.peek_longest_pos_for_slot_by_held_filtered(
            slot_id,
            held_tokens,
            max_held_pos,
            |_, _| true,
        )
    }

    /// Issue `#1032`: Filtered variant of [`Self::peek_longest_pos_for_slot_by_held`].
    pub fn peek_longest_pos_for_slot_by_held_filtered(
        &self,
        slot_id: usize,
        held_tokens: &[u32],
        max_held_pos: usize,
        allow_ckpt: impl Fn(usize, GdnRestQuantMode) -> bool,
    ) -> Option<usize> {
        let cap = max_held_pos.min(held_tokens.len());
        if cap == 0 {
            return None;
        }
        let mut best_pos: Option<usize> = None;
        for e in &self.entries {
            if e.slot_id == slot_id
                && e.prompt_end_pos > 0
                && e.prompt_end_pos <= cap
                && best_pos.is_none_or(|b| e.prompt_end_pos > b)
                && allow_ckpt(e.prompt_end_pos, e.mode)
                && prefix_token_hash(&held_tokens[..e.prompt_end_pos]) == e.prefix_hash
            {
                best_pos = Some(e.prompt_end_pos);
            }
        }
        best_pos
    }

    /// Returns a zero-copy borrow of the matching checkpoint at `(slot_id, prefix_hash, target_pos)`
    /// (`#682` respelling path).
    pub fn get_for_slot_by_hash(
        &mut self,
        slot_id: usize,
        prefix_hash: u64,
        target_pos: usize,
    ) -> Option<&GdnPromptEndCheckpoint> {
        self.get_for_slot_by_hash_with_salt(slot_id, prefix_hash, target_pos, 0)
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::get_for_slot_by_hash`].
    pub fn get_for_slot_by_hash_with_salt(
        &mut self,
        slot_id: usize,
        prefix_hash: u64,
        target_pos: usize,
        cache_salt_tag: u64,
    ) -> Option<&GdnPromptEndCheckpoint> {
        let idx = self.entries.iter().position(|e| {
            crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                e.slot_id == slot_id
                    && e.prompt_end_pos == target_pos
                    && e.prefix_hash == prefix_hash,
                e.cache_salt_tag,
                cache_salt_tag,
            )
        });
        let Some(idx) = idx else {
            self.misses += 1;
            return None;
        };
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used = self.tick;
        self.hits += 1;
        Some(&self.entries[idx])
    }

    /// Returns a zero-copy borrow of the matching checkpoint at `(slot_id, target_pos)` and
    /// updates LRU recency & hit counters without cloning the payload (`0 B` copied, `#673`).
    pub fn get_for_slot(
        &mut self,
        slot_id: usize,
        prompt: &[u32],
        target_pos: usize,
    ) -> Option<&GdnPromptEndCheckpoint> {
        self.get_for_slot_with_salt(slot_id, prompt, target_pos, 0)
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::get_for_slot`].
    pub fn get_for_slot_with_salt(
        &mut self,
        slot_id: usize,
        prompt: &[u32],
        target_pos: usize,
        cache_salt_tag: u64,
    ) -> Option<&GdnPromptEndCheckpoint> {
        if target_pos == 0 || target_pos >= prompt.len() {
            self.misses += 1;
            return None;
        }
        let want_hash = prefix_token_hash(&prompt[..target_pos]);
        let Some(idx) = self.entries.iter().position(|e| {
            crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                e.slot_id == slot_id
                    && e.prompt_end_pos == target_pos
                    && e.prefix_hash == want_hash,
                e.cache_salt_tag,
                cache_salt_tag,
            )
        }) else {
            self.misses += 1;
            return None;
        };
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used = self.tick;
        self.hits += 1;
        Some(&self.entries[idx])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save(
        &mut self,
        prefix_hash: u64,
        prompt_end_pos: usize,
        mode: GdnRestQuantMode,
        ssm_f32: &[f32],
        conv_f32: &[f32],
        n_rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if ssm_f32.len() != n_rows.saturating_mul(cols) {
            return Err(format!(
                "GDN prompt-end checkpoint len mismatch: got {}, expected {}",
                ssm_f32.len(),
                n_rows * cols
            ));
        }
        let ssm_blob = match mode {
            GdnRestQuantMode::ExactFp32 => {
                let mut b = Vec::with_capacity(ssm_f32.len() * 4);
                for &v in ssm_f32 {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b
            }
            GdnRestQuantMode::RestingInt8ValueAxis => quantize_gdn_state_vaxis_i8(ssm_f32, cols),
        };
        self.tick = self.tick.saturating_add(1);
        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.prefix_hash == prefix_hash && e.prompt_end_pos == prompt_end_pos)
        {
            e.mode = mode;
            e.ssm_blob = ssm_blob;
            e.conv_f32 = conv_f32.to_vec();
            e.n_rows = n_rows;
            e.cols = cols;
            e.last_used = self.tick;
            return Ok(());
        }
        if self.entries.len() >= self.max_entries {
            if let Some((ev_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(ev_idx);
            }
        }
        self.entries.push(GdnPromptEndCheckpoint {
            slot_id: 0,
            turn_bucket: prompt_end_pos,
            prefix_hash,
            prompt_end_pos,
            mode,
            ssm_blob,
            conv_f32: conv_f32.to_vec(),
            n_rows,
            cols,
            extra_non_kv: Vec::new(),
            is_anchor: false,
            is_front_anchor: false,
            cache_salt_tag: 0,
            last_used: self.tick,
        });
        Ok(())
    }

    /// Restores `(ssm_f32, conv_f32)` iff both `prefix_hash` and `prompt_end_pos` match exactly.
    pub fn restore(
        &mut self,
        prefix_hash: u64,
        expected_pos: usize,
    ) -> Result<Option<GdnRestoredState>, String> {
        let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.prefix_hash == prefix_hash && e.prompt_end_pos == expected_pos)
        else {
            self.misses += 1;
            return Ok(None);
        };
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used = self.tick;
        self.hits += 1;
        let e = &self.entries[idx];
        let ssm = match e.mode {
            GdnRestQuantMode::ExactFp32 => {
                let expected = e.n_rows.saturating_mul(e.cols).saturating_mul(4);
                if e.ssm_blob.len() != expected {
                    return Err("GDN ExactFp32 checkpoint blob size mismatch".into());
                }
                e.ssm_blob
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            }
            GdnRestQuantMode::RestingInt8ValueAxis => {
                dequantize_gdn_state_vaxis_i8(&e.ssm_blob, e.n_rows, e.cols)?
            }
        };
        Ok(Some((ssm, e.conv_f32.clone())))
    }
}

#[cfg(test)]
mod statetier_nvfp4_tests {
    use super::{GdnPromptEndStore, GdnRestQuantMode};

    #[test]
    fn statetier_nvfp4_kv_defaults_safely_to_exact_fp32_unless_opted_in() {
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(None, true),
            GdnRestQuantMode::ExactFp32
        );
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(Some("int8"), true),
            GdnRestQuantMode::RestingInt8ValueAxis
        );
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(None, false),
            GdnRestQuantMode::RestingInt8ValueAxis
        );
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(Some("off"), false),
            GdnRestQuantMode::ExactFp32
        );
    }

    #[test]
    fn gdn_prompt_end_checkpoint_exact_fp32_0ulp_and_pos_alignment() {
        let mut store = GdnPromptEndStore::new(4);
        let ssm: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.03125).collect();
        let conv: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        store
            .save(
                0xABCD_1234,
                1024,
                GdnRestQuantMode::ExactFp32,
                &ssm,
                &conv,
                2,
                128,
            )
            .unwrap();
        // Mismatched position MUST fail closed!
        assert!(store.restore(0xABCD_1234, 1023).unwrap().is_none());
        // Exact match restores 100% 0-ULP bit-identically!
        let (r_ssm, r_conv) = store.restore(0xABCD_1234, 1024).unwrap().unwrap();
        assert_eq!(
            r_ssm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ssm.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            r_conv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            conv.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        // RestingInt8ValueAxis compresses by 74.2% and restores within tight tolerance.
        store
            .save(
                0xDEAD_BEEF,
                2048,
                GdnRestQuantMode::RestingInt8ValueAxis,
                &ssm,
                &conv,
                2,
                128,
            )
            .unwrap();
        let (q_ssm, _) = store.restore(0xDEAD_BEEF, 2048).unwrap().unwrap();
        let max_err = ssm
            .iter()
            .zip(&q_ssm)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.05,
            "unexpected INT8 GDN checkpoint max_err={max_err}"
        );
    }

    #[test]
    fn think_strip_branch_recovery_orphan_purge_and_100_turn_bound() {
        use super::{prefix_token_hash, StickySlotTable};
        let mut slots = StickySlotTable::new(2);
        let mut store = GdnPromptEndStore::new(8);

        // Turn 1: prompt [1..=10], model generates <think> [99, 98, 97] + visible [42, 43]
        let p1: Vec<u32> = (1..=10).collect();
        let acq1 = slots.acquire(&p1).unwrap();
        assert_eq!(acq1.reuse_len, 0);
        store.save_for_slot(
            acq1.slot_id,
            p1.len() / 512,
            prefix_token_hash(&p1),
            p1.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1, 2, 3, 4],
            vec![0.5],
            1,
            1,
            vec![0xAA],
        );
        let mut hist1 = p1.clone();
        hist1.extend_from_slice(&[99, 98, 97, 42, 43]);
        slots.release_cached(acq1.slot_id, hist1);

        // Turn 2: client stripped <think> [99, 98, 97] -> prompt2 = [1..=10, 42, 43, 50, 51]
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[42, 43, 50, 51]);
        // Exact strict-prefix match would fail; checkpoint match MUST recover T0 = 10 on slot 0
        // with 0 B host payload clone (#673)!
        let (slot_hit, first_ptr) = {
            let (slot_hit, ckpt) = slots
                .find_and_acquire_checkpoint_slot(&p2, &mut store)
                .expect("must recover T0 = 10 checkpoint after <think> strip");
            assert_eq!(slot_hit, acq1.slot_id);
            assert_eq!(ckpt.prompt_end_pos, 10);
            assert_eq!(ckpt.extra_non_kv, vec![0xAA]);
            (slot_hit, ckpt.ssm_blob.as_ptr())
        };
        assert_eq!(store.hits, 1);

        // Issue #673: Repeated hit on the same checkpoint MUST NOT consume or clone payload (same ptr!)
        let mut hist2 = p1.clone();
        hist2.extend_from_slice(&[77, 78, 79]);
        slots.release_cached(slot_hit, hist2);
        let second_ptr = {
            let (slot_hit2, ckpt2) = slots
                .find_and_acquire_checkpoint_slot(&p2, &mut store)
                .expect("repeated hit must succeed without consuming entry");
            assert_eq!(slot_hit2, acq1.slot_id);
            ckpt2.ssm_blob.as_ptr()
        };
        assert_eq!(
            first_ptr, second_ptr,
            "zero-copy borrow must return identical payload pointer (0 B host clone)"
        );
        assert_eq!(store.hits, 2);

        // Track 3: 100 consecutive turns on slot 0 MUST stay strictly bounded <= max_entries (8)
        for turn in 0..100usize {
            let prompt: Vec<u32> = (0..(20 + turn * 4)).map(|x| x as u32 + 1).collect();
            store.save_for_slot(
                slot_hit,
                prompt.len() / 512,
                prefix_token_hash(&prompt),
                prompt.len(),
                GdnRestQuantMode::ExactFp32,
                vec![turn as u8; 4],
                vec![turn as f32],
                1,
                1,
                Vec::new(),
            );
            assert!(store.len() <= store.max_entries());
        }
        assert!(!store.is_empty() && store.len() <= 8);

        // Track 3: purge_slot MUST eliminate ALL landmarks for slot_hit (zero orphans!)
        let purged = store.purge_slot(slot_hit);
        assert!(purged > 0);
        assert_eq!(store.len(), 0);
        assert!(store
            .peek_longest_pos_for_slot(slot_hit, &p2, p2.len() - 1)
            .is_none());
    }

    #[test]
    fn prompt_park_budget_clamped_to_host_avail_boundaries_683() {
        use super::{
            clamp_prompt_park_budget_to_avail, resolve_prompt_park_budget_bytes_with_avail,
            ParkedPromptSnapshot, PromptParkKey, PromptParkPool, DEFAULT_PROMPT_PARK_GIB,
        };
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        let default_req = DEFAULT_PROMPT_PARK_GIB * GIB; // 4 GiB

        // 0 B available -> 0 B budget
        assert_eq!(clamp_prompt_park_budget_to_avail(default_req, 0), 0);
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(0)),
            (0, false)
        );
        // 512 MiB available -> 256 MiB safe cap
        assert_eq!(
            clamp_prompt_park_budget_to_avail(default_req, 512 * MIB),
            256 * MIB
        );
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(512 * MIB)),
            (256 * MIB, false)
        );
        // 2 GiB available -> 1 GiB safe cap
        assert_eq!(clamp_prompt_park_budget_to_avail(default_req, 2 * GIB), GIB);
        // 32 GiB available -> default 4 GiB preserved (no regression on large-RAM hosts)
        assert_eq!(
            clamp_prompt_park_budget_to_avail(default_req, 32 * GIB),
            default_req
        );
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(32 * GIB)),
            (default_req, false)
        );
        // Unknown host RAM (non-Linux) -> default 4 GiB preserved
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, None),
            (default_req, false)
        );
        // Explicit override exceeding available RAM -> honored with exceeded warning flag
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(Some(8), None, Some(2 * GIB)),
            (8 * GIB, true)
        );
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(Some(1), None, Some(2 * GIB)),
            (GIB, false)
        );

        // Tight memory E2E: PromptParkPool never exceeds clamped host budget
        let (tight_budget, _) =
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(2 * MIB));
        assert_eq!(tight_budget, MIB);
        let mut pool = PromptParkPool::new(tight_budget);
        for i in 0..8u32 {
            let toks: Vec<u32> = (0..1024).map(|k| i * 2000 + k).collect();
            let key = PromptParkKey::from_tokens("sha", "nvfp4", &toks);
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![i as u8; 400 * 1024],
                recurrent_bytes: vec![0u8; 4 * 1024],
            };
            pool.park(key, toks, snap);
            assert!(
                pool.used_bytes() <= tight_budget,
                "PromptParkPool used_bytes {} exceeded clamped host budget {}",
                pool.used_bytes(),
                tight_budget
            );
        }
    }

    #[test]
    fn bpe_respelling_reconciles_all_three_layers_and_guards_special_tokens_682() {
        use super::{
            prefix_token_hash, reconcile_full_held_prefix, reconcile_respelled_prefix,
            GdnPromptEndStore, GdnRestQuantMode, ParkedPromptSnapshot, PromptParkKey,
            PromptParkPool, RespelledPrefixMatch, StickySlotTable, TokenByteDecoder,
        };

        struct MockDec;
        impl TokenByteDecoder for MockDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"hello ",
                    2 => b"foo",
                    3 => b"bar",
                    4 => b"foobar",
                    5 => b" world",
                    6 => b"!",
                    7 => b"<|",
                    8 => b"im_end",
                    9 => b"|>",
                    10 => b"foo<|im_end|>",
                    11 => b" next",
                    248_045 => b"<|im_start|>",
                    248_046 => b"<|im_end|>",
                    _ => b"?",
                }
            }

            fn is_special_token(&self, id: u32) -> bool {
                id >= 248_044
            }
        }
        let dec = MockDec;

        // 1. Non-canonical 2-token split [2("foo"), 3("bar")] vs canonical 1-token [4("foobar")]
        //    with special tokens [248045, ..., 248046] preserved 1:1!
        let held = vec![248_045, 1, 2, 3, 248_046];
        let prompt = vec![248_045, 1, 4, 248_046, 5, 6];
        let m = reconcile_respelled_prefix(&held, &prompt, &dec);
        assert_eq!(
            m,
            RespelledPrefixMatch {
                held_end: 5,
                prompt_end: 4
            }
        );
        let eff = reconcile_full_held_prefix(&held, &prompt, &dec).expect("must reconcile");
        assert_eq!(eff, vec![248_045, 1, 2, 3, 248_046, 5, 6]);
        // Byte-identity check: decoded bytes of `eff` == decoded bytes of `prompt`
        let dec_bytes = |ts: &[u32]| -> Vec<u8> {
            ts.iter()
                .flat_map(|&t| dec.token_bytes(t).iter().copied())
                .collect()
        };
        assert_eq!(dec_bytes(&eff), dec_bytes(&prompt));

        // 2. Security fail-closed: ordinary text tokens ["<|", "im_end", "|>"] MUST NOT match
        //    special token 248_046 (`<|im_end|>`) even though their raw bytes are identical!
        let held_special = vec![1, 248_046];
        let prompt_injected = vec![1, 7, 8, 9, 5];
        let m_inj = reconcile_respelled_prefix(&held_special, &prompt_injected, &dec);
        assert_eq!(
            m_inj,
            RespelledPrefixMatch {
                held_end: 1,
                prompt_end: 1
            }
        );
        assert!(reconcile_full_held_prefix(&held_special, &prompt_injected, &dec).is_none());

        // 3. Security fail-closed: regular token spanning across a special token boundary ("foo<|im_end|>")
        let held_span = vec![2, 248_046];
        let prompt_span = vec![10, 5];
        assert_eq!(
            reconcile_respelled_prefix(&held_span, &prompt_span, &dec),
            RespelledPrefixMatch {
                held_end: 0,
                prompt_end: 0
            }
        );

        // 4. Layer 1 (StickySlotTable): recovers full held slot despite non-canonical BPE split
        let mut table = StickySlotTable::new(2);
        let acq0 = table.acquire(&held).unwrap();
        table.release_cached(acq0.slot_id, held.clone());
        assert!(!table.has_strict_prefix_hit(&prompt));
        assert!(table.has_strict_prefix_hit_respelled(&prompt, Some(&dec)));
        let (acq1, ev1, eff1) = table
            .acquire_with_eviction_info_respelled(&prompt, Some(&dec))
            .unwrap();
        assert!(ev1.is_none());
        assert_eq!(acq1.slot_id, acq0.slot_id);
        assert_eq!(acq1.reuse_len, held.len());
        assert_eq!(eff1.unwrap(), vec![248_045, 1, 2, 3, 248_046, 5, 6]);
        table.release_cached(acq1.slot_id, held.clone());

        // 5. Layer 2 (GdnPromptEndStore): recovers checkpoint at `T0 = 5` even when slot has
        //    extra trailing `<think>` tokens and incoming prompt has canonicalized BPE!
        let mut store = GdnPromptEndStore::new(8);
        let held_with_think = vec![248_045, 1, 2, 3, 248_046, 11, 11];
        table.release_cached(acq0.slot_id, held_with_think);
        store.save_for_slot(
            acq0.slot_id,
            0,
            prefix_token_hash(&held),
            held.len(),
            GdnRestQuantMode::ExactFp32,
            vec![7u8; 8],
            vec![1.0f32],
            1,
            1,
            Vec::new(),
        );
        // Exact lookup misses because `prompt[2] == 4 != held[2] == 2`
        assert!(table
            .find_and_acquire_checkpoint_slot(&prompt, &mut store)
            .is_none());
        // Respelling lookup hits checkpoint at `prompt_end_pos == 5`!
        let (ckpt_slot, ckpt, eff_ckpt) = table
            .find_and_acquire_checkpoint_slot_respelled(&prompt, &mut store, Some(&dec))
            .expect("GdnPromptEndStore must recover via respelling");
        assert_eq!(ckpt_slot, acq0.slot_id);
        assert_eq!(ckpt.prompt_end_pos, held.len());
        assert_eq!(eff_ckpt.unwrap(), vec![248_045, 1, 2, 3, 248_046, 5, 6]);

        // 6. Layer 3 (PromptParkPool): recovers parked snapshot despite non-canonical BPE split
        let mut pool = PromptParkPool::new(1024 * 1024);
        let key = PromptParkKey::from_tokens("sha", "nvfp4", &held);
        let snap = ParkedPromptSnapshot {
            kv_bytes: vec![42u8; 64],
            recurrent_bytes: vec![9u8; 16],
        };
        assert!(pool.park(key, held.clone(), snap));
        assert!(pool
            .restore_longest_prefix("sha", "nvfp4", &prompt)
            .is_none());
        let (entry, eff_park) = pool
            .restore_longest_prefix_respelled("sha", "nvfp4", &prompt, Some(&dec))
            .expect("PromptParkPool must recover via respelling");
        assert_eq!(entry.tokens, held);
        assert_eq!(eff_park.unwrap(), vec![248_045, 1, 2, 3, 248_046, 5, 6]);
    }

    #[test]
    fn pre_d2h_prompt_park_lower_bound_boundaries_688() {
        use super::{
            prompt_park_exceeds_total_budget, qwen4_park_kv_lower_bound_bytes,
            ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
        };

        // FP16 KV (kv_mode=0), pos=65,536, 10 QSA layers:
        // K=1024 B/tok, V=1024 B/tok, idx=256 B/4 tok -> 132 MiB/layer * 10 = 1,320 MiB
        let lb_64k_fp16 = qwen4_park_kv_lower_bound_bytes(65_536, 10, 0).unwrap();
        assert_eq!(lb_64k_fp16, 1_320 * 1024 * 1024);

        // 1 GiB budget -> strictly exceeded -> pre-D2H reject!
        let budget_1gib = 1024 * 1024 * 1024;
        assert!(prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            budget_1gib
        ));

        // 4 GiB budget -> fits -> do NOT pre-reject!
        let budget_4gib = 4 * budget_1gib;
        assert!(!prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            budget_4gib
        ));

        // Exact boundary: lb == total_budget -> NOT rejected (deferred to exact check)
        assert!(!prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            lb_64k_fp16
        ));
        // 1 B over boundary: lb == total_budget + 1 -> rejected!
        assert!(prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            lb_64k_fp16 - 1
        ));

        // pos < 4 remainder handling: (pos >> 2) == 0 -> blk_slice_bytes == 0
        assert_eq!(
            qwen4_park_kv_lower_bound_bytes(3, 10, 0),
            Some(3 * 2048 * 10)
        );
        assert_eq!(qwen4_park_kv_lower_bound_bytes(0, 10, 0), Some(0));

        // Checked arithmetic overflow -> None -> fail-closed reject
        assert_eq!(qwen4_park_kv_lower_bound_bytes(usize::MAX, 10, 0), None);
        assert!(prompt_park_exceeds_total_budget(None, budget_4gib));

        // Remaining-capacity-only shortage (pool nearly full, but entry <= total_budget):
        // pre-check MUST NOT reject so LRU eviction still admits the new entry!
        let mut pool = PromptParkPool::new(1024);
        let k1 = PromptParkKey::from_tokens("sha", "fp16", &[1, 2]);
        assert!(pool.park(
            k1,
            vec![1, 2],
            ParkedPromptSnapshot {
                kv_bytes: vec![0u8; 700],
                recurrent_bytes: vec![0u8; 100],
            }
        ));
        assert_eq!(pool.used_bytes(), 800);
        // New snapshot lower bound = 600 B: remaining free is 224 B (< 600 B),
        // but total budget is 1024 B (>= 600 B) -> pre-check allows, LRU evicts k1!
        assert!(!prompt_park_exceeds_total_budget(
            Some(600),
            pool.budget_bytes()
        ));
        let k2 = PromptParkKey::from_tokens("sha", "fp16", &[3, 4]);
        assert!(pool.park(
            k2,
            vec![3, 4],
            ParkedPromptSnapshot {
                kv_bytes: vec![1u8; 600],
                recurrent_bytes: vec![1u8; 100],
            }
        ));
        assert_eq!(pool.used_bytes(), 700);
        assert_eq!(pool.evictions, 1);
    }

    #[test]
    fn park_snapshot_exact_header_reservation_zero_realloc_736() {
        use super::{
            qwen4_park_kv_exact_bytes, qwen4_park_rec_exact_bytes, Q4KVPK01_HEADER_BYTES,
            Q4RECP01_HEADER_BYTES_NO_RING, Q4RECP01_HEADER_BYTES_WITH_RING,
        };

        // 1. 64K FP16 KV (10 QSA layers): payload = 1,320 MiB, exact = 1,320 MiB + 24 B
        let kv_64k_fp16 = qwen4_park_kv_exact_bytes(65_536, 10, 0, 0).unwrap();
        assert_eq!(kv_64k_fp16, 1_320 * 1024 * 1024 + Q4KVPK01_HEADER_BYTES);
        // Legacy reservation (16 + payload) was strictly 8 B short -> triggered Vec growth at tail!
        assert_eq!(kv_64k_fp16 - (1_320 * 1024 * 1024 + 16), 8);

        // 2. INT8 KV (20 scale slices) & NVFP4 KV (20 scale slices) & mixed-scale partial layers
        let kv_4k_i8 = qwen4_park_kv_exact_bytes(4_096, 10, 20, 1).unwrap();
        assert_eq!(
            kv_4k_i8,
            24 + 10 * (2 * 4_096 * 512 + 1_024 * 256) + 20 * (4_096 * 4)
        );
        let kv_4k_fp4 = qwen4_park_kv_exact_bytes(4_096, 10, 20, 2).unwrap();
        assert_eq!(
            kv_4k_fp4,
            24 + 10 * (2 * 4_096 * 256 + 1_024 * 256) + 20 * (4_096 * 32)
        );
        let kv_mixed = qwen4_park_kv_exact_bytes(17, 3, 2, 1).unwrap();
        assert_eq!(
            kv_mixed,
            24 + 3 * (2 * 17 * 512 + (17 >> 2) * 256) + 2 * (17 * 4)
        );

        // 3. Checked overflow -> None
        assert_eq!(qwen4_park_kv_exact_bytes(usize::MAX, 10, 0, 0), None);
        assert_eq!(qwen4_park_rec_exact_bytes(usize::MAX, 1, 0, 0), None);
        assert_eq!(qwen4_park_rec_exact_bytes(0, usize::MAX / 2, 0, 0), None);

        // 4. Simulate exact wire serialization for Q4KVPK01 (pos=64, 2 layers, FP16/INT8/NVFP4)
        //    and assert 0 reallocations (capacity & ptr unchanged from initial reservation to end).
        for (kv_mode, scale_slices) in [(0u32, 0usize), (1, 4), (2, 4), (1, 1)] {
            let pos = 64usize;
            let qsa_layers = 2usize;
            let row_bytes = match kv_mode {
                2 => 2 * 128,
                1 => 2 * 256,
                _ => 2 * 256 * 2,
            };
            let sc_row_bytes = match kv_mode {
                2 => 2 * 8 * 2,
                1 => 4,
                _ => 0,
            };
            let exact = qwen4_park_kv_exact_bytes(pos, qsa_layers, scale_slices, kv_mode).unwrap();
            let mut kv_bytes = Vec::new();
            kv_bytes.try_reserve_exact(exact).unwrap();
            let init_cap = kv_bytes.capacity();
            let init_ptr = kv_bytes.as_ptr();
            kv_bytes.extend_from_slice(b"Q4KVPK01");
            kv_bytes.extend_from_slice(&(pos as u64).to_le_bytes());
            kv_bytes.extend_from_slice(&kv_mode.to_le_bytes());
            kv_bytes.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            let kv_slice = pos * row_bytes;
            let sc_slice = pos * sc_row_bytes;
            let blk_slice = (pos >> 2) * 256;
            let mut rem_scales = scale_slices;
            for _ in 0..qsa_layers {
                kv_bytes.resize(kv_bytes.len() + kv_slice, 0x11);
                kv_bytes.resize(kv_bytes.len() + kv_slice, 0x22);
                if sc_slice > 0 {
                    for _ in 0..2 {
                        if rem_scales > 0 {
                            kv_bytes.resize(kv_bytes.len() + sc_slice, 0x33);
                            rem_scales -= 1;
                        }
                    }
                }
                kv_bytes.resize(kv_bytes.len() + blk_slice, 0x44);
            }
            assert_eq!(kv_bytes.len(), exact);
            assert_eq!(
                kv_bytes.capacity(),
                init_cap,
                "kv_bytes must not reallocate"
            );
            assert_eq!(
                kv_bytes.as_ptr(),
                init_ptr,
                "kv_bytes pointer must not move"
            );
        }

        // 5. Simulate exact wire serialization for Q4RECP01 (ring empty AND ring non-empty)
        //    and assert 0 reallocations (capacity & ptr unchanged).
        for ring_len in [0usize, 1, 4096] {
            let ssm = vec![0xAAu8; 1024];
            let conv = vec![1.25f32; 64];
            let extra = vec![0xBBu8; 128];
            let ring = vec![0xCCu8; ring_len];
            let expected_hdr = if ring_len == 0 {
                Q4RECP01_HEADER_BYTES_NO_RING
            } else {
                Q4RECP01_HEADER_BYTES_WITH_RING
            };
            let exact =
                qwen4_park_rec_exact_bytes(ssm.len(), conv.len(), extra.len(), ring.len()).unwrap();
            assert_eq!(
                exact,
                expected_hdr + ssm.len() + conv.len() * 4 + extra.len() + ring.len()
            );
            let mut rec = Vec::new();
            rec.try_reserve_exact(exact).unwrap();
            let init_cap = rec.capacity();
            let init_ptr = rec.as_ptr();
            rec.extend_from_slice(b"Q4RECP01");
            rec.extend_from_slice(&(ssm.len() as u64).to_le_bytes());
            rec.extend_from_slice(&ssm);
            rec.extend_from_slice(&((conv.len() * 4) as u64).to_le_bytes());
            for &v in &conv {
                rec.extend_from_slice(&v.to_le_bytes());
            }
            rec.extend_from_slice(&(extra.len() as u64).to_le_bytes());
            rec.extend_from_slice(&extra);
            if !ring.is_empty() {
                rec.extend_from_slice(&(ring.len() as u64).to_le_bytes());
                rec.extend_from_slice(&ring);
            }
            assert_eq!(rec.len(), exact);
            assert_eq!(rec.capacity(), init_cap, "rec must not reallocate");
            assert_eq!(rec.as_ptr(), init_ptr, "rec pointer must not move");
        }
    }

    #[test]
    fn prompt_park_zero_copy_borrow_restore_701() {
        use super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool, TokenByteDecoder};

        struct ToyDec;
        impl TokenByteDecoder for ToyDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    10 => b"<think>",
                    11 => b"hello",
                    12 => b"</think>",
                    13 => b"\n\n",
                    14 => b"next",
                    20 => b"</think>\n\n",
                    _ => b"",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }

        let kv = vec![0xA5u8; 4096];
        let rec = vec![0x5Au8; 1024];
        let kv_ptr = kv.as_ptr();
        let rec_ptr = rec.as_ptr();

        let held = vec![10u32, 11, 12, 13];
        let mut pool = PromptParkPool::new(16 * 1024);
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-701", "nvfp4", &held),
            held.clone(),
            ParkedPromptSnapshot {
                kv_bytes: kv,
                recurrent_bytes: rec,
            },
        ));

        // 1. Exact prefix hit returns a direct borrow with identical heap pointers (0 B copied).
        let exact_prompt = vec![10u32, 11, 12, 13, 14];
        {
            let (entry, eff) = pool
                .restore_longest_prefix_respelled_ref("sha-701", "nvfp4", &exact_prompt, None)
                .expect("exact prefix hit");
            assert!(eff.is_none());
            assert_eq!(entry.tokens, held);
            assert_eq!(entry.snapshot.kv_bytes.as_ptr(), kv_ptr);
            assert_eq!(entry.snapshot.recurrent_bytes.as_ptr(), rec_ptr);
        }
        assert_eq!(pool.restores, 1);

        // 2. Respelled prefix hit also returns identical heap pointers (0 B copied).
        let respelled_prompt = vec![10u32, 11, 20, 14];
        {
            let (entry, eff) = pool
                .restore_longest_prefix_respelled_ref(
                    "sha-701",
                    "nvfp4",
                    &respelled_prompt,
                    Some(&ToyDec),
                )
                .expect("respelled prefix hit");
            assert_eq!(eff, Some(vec![10, 11, 12, 13, 14]));
            assert_eq!(entry.snapshot.kv_bytes.as_ptr(), kv_ptr);
            assert_eq!(entry.snapshot.recurrent_bytes.as_ptr(), rec_ptr);
        }
        assert_eq!(pool.restores, 2);

        // 3. Miss does not bump restores.
        assert!(pool
            .restore_longest_prefix_respelled_ref("sha-701", "nvfp4", &[99, 100], Some(&ToyDec))
            .is_none());
        assert_eq!(pool.restores, 2);

        // 4. Borrowed restore refreshes LRU so older sibling is evicted first.
        let held_b = vec![11u32, 12];
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-701", "nvfp4", &held_b),
            held_b.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBBu8; 4096],
                recurrent_bytes: vec![0xCCu8; 1024],
            },
        ));
        // Touch `held` via borrowed restore -> `held` becomes MRU, `held_b` is LRU.
        assert!(pool
            .restore_longest_prefix_ref("sha-701", "nvfp4", &exact_prompt)
            .is_some());
        assert_eq!(pool.restores, 3);
        // Park a 10 KiB entry -> forces eviction of `held_b`, keeping `held` intact.
        let held_c = vec![14u32, 14];
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-701", "nvfp4", &held_c),
            held_c,
            ParkedPromptSnapshot {
                kv_bytes: vec![0xDDu8; 10 * 1024],
                recurrent_bytes: vec![0u8; 128],
            },
        ));
        assert!(pool
            .restore_longest_prefix_ref("sha-701", "nvfp4", &exact_prompt)
            .is_some());
        assert!(pool
            .restore_longest_prefix_ref("sha-701", "nvfp4", &[11, 12, 14])
            .is_none());
    }

    #[test]
    fn prompt_park_pop_before_park_ping_pong_728() {
        use crate::sticky_slot::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool};
        // Budget = 250 KiB; two conversations A and B each 177 KiB (sum 354 KiB > 250 KiB).
        let budget = 250 * 1024usize;
        let sz = 177 * 1024usize;
        let tok_a = vec![1u32, 2, 3, 4];
        let tok_b = vec![9u32, 8, 7, 6];
        let next_a = vec![1u32, 2, 3, 4, 5];
        let next_b = vec![9u32, 8, 7, 6, 5];

        // 1. Old Park-Before-Restore order: parking B while A is still in pool evicts A -> MISS!
        let mut old_pool = PromptParkPool::new(budget);
        assert!(old_pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_a),
            tok_a.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xAA; sz],
                recurrent_bytes: Vec::new(),
            },
        ));
        assert!(old_pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_b),
            tok_b.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBB; sz],
                recurrent_bytes: Vec::new(),
            },
        ));
        assert_eq!(old_pool.evictions, 1);
        assert!(old_pool
            .restore_longest_prefix_ref("sha-728", "nvfp4", &next_a)
            .is_none());

        // 2. Pop-Before-Park order: 3 consecutive ping-pong swaps A -> B -> A -> B with 0 evictions
        //    and 100% hit + zero-copy pointer identity!
        let mut pool = PromptParkPool::new(budget);
        let snap_a = ParkedPromptSnapshot {
            kv_bytes: vec![0xAA; sz],
            recurrent_bytes: Vec::new(),
        };
        let ptr_a = snap_a.kv_bytes.as_ptr();
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_a),
            tok_a.clone(),
            snap_a,
        ));
        // Swap 1: incoming A popped before parking B
        let (popped_a, _) = pool
            .take_longest_prefix_respelled_matching("sha-728", "nvfp4", Some(1), &next_a, None)
            .expect("swap 1 hit A");
        assert_eq!(popped_a.snapshot.kv_bytes.as_ptr(), ptr_a);
        assert_eq!(pool.used_bytes(), 0);
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_b),
            tok_b.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBB; sz],
                recurrent_bytes: Vec::new(),
            },
        ));
        // Swap 2: incoming B popped before parking A
        let (_popped_b, _) = pool
            .take_longest_prefix_respelled_matching("sha-728", "nvfp4", Some(1), &next_b, None)
            .expect("swap 2 hit B");
        assert_eq!(pool.used_bytes(), 0);
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_a),
            tok_a.clone(),
            popped_a.snapshot,
        ));
        // Swap 3: incoming A popped before parking B
        let (_popped_a2, _) = pool
            .take_longest_prefix_respelled_matching("sha-728", "nvfp4", Some(1), &next_a, None)
            .expect("swap 3 hit A");
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.restores, 3);
        assert!(pool.used_bytes() <= budget);
    }

    #[test]
    fn edit_boundary_tracker_learns_recurring_interior_edit_and_stays_silent_on_append_787() {
        use super::{
            interior_checkpoint_pos, prefix_token_hash, EditBoundaryTracker, GdnPromptEndStore,
            GdnRestQuantMode, StickySlotTable, EDIT_DEFAULT_CHUNK_ALIGN, EDIT_TRACKER_MAX_ENTRIES,
        };
        assert_eq!(interior_checkpoint_pos(4808, 4096), Some(4096));
        assert_eq!(interior_checkpoint_pos(2500, 4096), Some(2048));
        assert_eq!(interior_checkpoint_pos(511, 4096), None);

        let mut slots = StickySlotTable::new(2);
        let mut store = GdnPromptEndStore::new(8);
        let mut tracker = EditBoundaryTracker::default();

        let make_prompt = |tag: u32| -> Vec<u32> {
            let mut v: Vec<u32> = (1u32..=12_336u32).collect();
            for x in &mut v[4808..4840] {
                *x = x.wrapping_add(tag * 100_000);
            }
            v
        };
        let p0 = make_prompt(0);
        let p1 = make_prompt(1);
        let p2 = make_prompt(2);
        let p3 = make_prompt(3);

        // Turn 1 (P0): cold prefill, only prompt-end checkpoint at 12,336 saved.
        let s0 = slots.acquire(&p0).unwrap().slot_id;
        store.save_for_slot(
            s0,
            p0.len() / 512,
            prefix_token_hash(&p0),
            p0.len(),
            GdnRestQuantMode::ExactFp32,
            vec![0u8; 16],
            vec![0.0; 4],
            1,
            4,
            Vec::new(),
        );
        slots.release_cached(s0, p0.clone());

        // Append-only check: extending P0 must NEVER trigger EditBoundaryTracker (0% overhead).
        let mut p0_append = p0.clone();
        p0_append.extend_from_slice(&[777_001, 777_002, 777_003]);
        assert_eq!(
            slots.observe_interior_edit(&p0_append, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert!(tracker.is_empty());

        // Turn 2 (P1, 1st interior edit at 4,808): Fail-Before proof — prompt-end checkpoint alone
        // yields NO checkpoint recovery (`cached = 0`); tracker records hits = 1.
        assert!(slots
            .find_and_acquire_checkpoint_slot(&p1, &mut store)
            .is_none());
        assert_eq!(
            slots.observe_interior_edit(&p1, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert_eq!(tracker.len(), 1);
        assert_eq!(tracker.recommended_ckpt(&p1, 0), None);

        // Turn 3 (P2, 2nd interior edit at 4,808): recurring edit confirmed (`hits = 2`) -> recommends 4,096!
        assert_eq!(
            slots.observe_interior_edit(&p2, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(4096)
        );
        assert_eq!(tracker.recommended_ckpt(&p2, 0), Some(4096));
        let s2 = slots.acquire(&p2).unwrap().slot_id;
        store.save_for_slot(
            s2,
            4096 / 512,
            prefix_token_hash(&p2[..4096]),
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
        );
        store.save_for_slot(
            s2,
            p2.len() / 512,
            prefix_token_hash(&p2),
            p2.len(),
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0; 4],
            1,
            4,
            Vec::new(),
        );
        slots.release_cached(s2, p2.clone());

        // Turn 4 (P3, 3rd interior edit at 4,808): Pass-After — immediately recovers cached = 4,096!
        let (hit_slot, ckpt, eff) = slots
            .find_and_acquire_checkpoint_slot_respelled(&p3, &mut store, None)
            .expect("interior checkpoint at 4,096 must recover P3");
        assert_eq!(hit_slot, s2);
        assert_eq!(ckpt.prompt_end_pos, 4096);
        assert!(eff.is_none());
        assert_eq!(tracker.recommended_ckpt(&p3, 4096), None);

        // Disjoint bucket check: prompt-end at 20,599 (`bucket = 40`) must NOT overwrite
        // interior checkpoint at 20,480 (`bucket = 40 | HIGH_BIT`).
        let p_long: Vec<u32> = (1u32..=20_599u32).collect();
        let mut p_long_edit = p_long.clone();
        p_long_edit[20_560] = 999_999;
        let high_bit = 1usize << (usize::BITS - 1);
        store.save_for_slot(
            s2,
            (20_480 / 512) | high_bit,
            prefix_token_hash(&p_long[..20_480]),
            20_480,
            GdnRestQuantMode::ExactFp32,
            vec![3u8; 16],
            vec![3.0; 4],
            1,
            4,
            Vec::new(),
        );
        store.save_for_slot(
            s2,
            20_599 / 512,
            prefix_token_hash(&p_long),
            20_599,
            GdnRestQuantMode::ExactFp32,
            vec![4u8; 16],
            vec![4.0; 4],
            1,
            4,
            Vec::new(),
        );
        assert_eq!(
            store.peek_longest_pos_for_slot(s2, &p_long_edit, 20_560),
            Some(20_480),
            "prompt-end save in same 512-token bucket must never clobber interior checkpoint"
        );

        // Bounded capacity check: inserting 128 distinct roots never exceeds max_entries = 64.
        for r in 0u32..128u32 {
            let mut pr: Vec<u32> = (0u32..6000u32).map(|k| k + r * 10_000).collect();
            pr[0] = r.wrapping_mul(7919) + 1;
            let _ = tracker.observe_divergence(&pr, 4808, EDIT_DEFAULT_CHUNK_ALIGN);
            assert!(tracker.len() <= EDIT_TRACKER_MAX_ENTRIES);
        }
    }

    #[test]
    fn red_green_1082_front_interior_anchor_survives_ten_turns_of_turn_anchor_and_turn_end() {
        use super::{prefix_token_hash, GdnCheckpointRole, GdnPromptEndStore, GdnRestQuantMode};
        // Gate 5(a): Under the C=2 default (`max_entries = 8`), saving a `FrontInteriorAnchor`
        // at 16K and then running 12 consecutive turns of `TurnEnd` + `TurnAnchor` saves on the
        // same slot MUST keep the `FrontInteriorAnchor` intact and restorable.
        let mut store = GdnPromptEndStore::new(8);
        let base_prompt: Vec<u32> = (1u32..=40_000u32).collect();
        let front_pos = 16_384usize;
        let high_bit = 1usize << (usize::BITS - 1);

        store.save_for_slot_with_role(
            0,
            (front_pos / 512) | high_bit,
            prefix_token_hash(&base_prompt[..front_pos]),
            front_pos,
            GdnRestQuantMode::ExactFp32,
            vec![0xAAu8; 32],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
            GdnCheckpointRole::FrontInteriorAnchor,
        );

        // Simulate 12 subsequent turns with alternating TurnAnchor and TurnEnd saves in distinct
        // buckets (exceeding `max_entries = 8` by > 2x).
        for turn in 1..=12usize {
            let pos = 18_000 + turn * 1_024;
            let is_anchor = turn % 2 == 1;
            store.save_for_slot_with_anchor(
                0,
                pos / 512,
                prefix_token_hash(&base_prompt[..pos]),
                pos,
                GdnRestQuantMode::ExactFp32,
                vec![turn as u8; 32],
                vec![turn as f32; 4],
                1,
                4,
                Vec::new(),
                is_anchor,
            );
            // Also save a tool-call TurnEnd in a separate bucket
            let tc_pos = pos + 512;
            store.save_for_slot(
                0,
                tc_pos / 512,
                prefix_token_hash(&base_prompt[..tc_pos]),
                tc_pos,
                GdnRestQuantMode::ExactFp32,
                vec![(turn + 100) as u8; 32],
                vec![0.0; 4],
                1,
                4,
                Vec::new(),
            );
        }

        // Front-edited prompt diverging right after 16,384 MUST still recover the FrontInteriorAnchor!
        let mut edited = base_prompt[..32_000].to_vec();
        edited[16_500] = 999_999;
        assert_eq!(
            store.peek_longest_pos_for_slot(0, &edited, 16_500),
            Some(front_pos),
            "FrontInteriorAnchor at 16,384 must survive >= 10 turns of TurnAnchor + TurnEnd saves"
        );
        let ckpt = store
            .get_for_slot(0, &edited, front_pos)
            .expect("FrontInteriorAnchor payload must remain retrievable");
        assert_eq!(ckpt.role(), GdnCheckpointRole::FrontInteriorAnchor);
        assert!(ckpt.is_front_anchor);
        assert!(!ckpt.is_anchor);
        assert_eq!(ckpt.ssm_blob, vec![0xAAu8; 32]);
    }

    #[test]
    fn red_green_1082_multi_offset_16k_25k_alternating_edits_promote_front_boundary() {
        use super::{EditBoundaryTracker, StickySlotTable, EDIT_DEFAULT_CHUNK_ALIGN};
        // Gate 5(b): Alternating injected-block edits at 16K and 25K (|25K - 16K| > 4,096)
        // must promote the earliest common stable front boundary (16,384) instead of resetting
        // `hits = 1`, in EITHER edit order (16K->25K or 25K->16K), while append-only stays 0%.
        let base: Vec<u32> = (1u32..=32_000u32).collect();
        let make_edit = |offset: usize, salt: u32| -> Vec<u32> {
            let mut v = base.clone();
            for x in &mut v[offset..offset + 32] {
                *x = x.wrapping_add(salt * 100_000 + 7);
            }
            v
        };

        // Append-only control: 0% overhead, tracker remains empty.
        let mut slots = StickySlotTable::new(2);
        let mut tracker = EditBoundaryTracker::default();
        let s0 = slots.acquire(&base).unwrap().slot_id;
        slots.release_cached(s0, base.clone());
        let mut append = base.clone();
        append.extend_from_slice(&[888_001, 888_002, 888_003]);
        assert_eq!(
            slots.observe_interior_edit(&append, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert!(tracker.is_empty());

        // Order 1: 16.5K edit then 25K edit -> promotes 16,384 on 2nd interior edit!
        let p_16k = make_edit(16_500, 1);
        let p_25k = make_edit(25_000, 2);
        assert_eq!(
            slots.observe_interior_edit(&p_16k, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert_eq!(
            slots.observe_interior_edit(&p_25k, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(16_384),
            "alternating 16K -> 25K edit (> 4,096 apart) must promote front boundary 16,384"
        );
        assert_eq!(tracker.recommended_ckpt(&p_25k, 0), Some(16_384));

        // Order 2: 25K edit first, then 16.5K edit -> also promotes 16,384!
        let mut tracker_rev = EditBoundaryTracker::default();
        assert_eq!(
            tracker_rev.observe_divergence(&p_25k, 25_000, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert_eq!(
            tracker_rev.observe_divergence(&p_16k, 16_500, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(16_384),
            "alternating 25K -> 16K edit (> 4,096 apart) must converge monotonically to 16,384"
        );
    }

    #[test]
    fn red_green_1084_idle_multi_select_filters_before_longest_and_preserves_unselected() {
        use super::StickySlotTable;
        use crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir;

        let max_b: u64 = 18_432;
        let q16464: Vec<u32> = (0..16_464u32).map(|i| 1000 + (i % 30_000)).collect();
        let q16576: Vec<u32> = (0..16_576u32).map(|i| 1000 + (i % 30_000)).collect();

        // Case 1 & 1b: Q=16,464, A=16,384 (suffix 80, eligible), B=16,448 (suffix 16 < 64, ineligible)
        // Tested in BOTH slot orders: (A=0, B=1) and (B=0, A=1).
        for &(slot_a, slot_b) in &[(0usize, 1usize), (1usize, 0usize)] {
            let mut tbl = StickySlotTable::new(2);
            let s0 = tbl.acquire(&q16464[..16_384]).unwrap().slot_id;
            let s1 = tbl.acquire(&q16464[..16_448]).unwrap().slot_id;
            assert_eq!((s0, s1), (0, 1));
            tbl.release_cached(slot_a, q16464[..16_384].to_vec());
            tbl.release_cached(slot_b, q16464[..16_448].to_vec());

            let (acq, ev, eff) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16464,
                    None,
                    |_sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            false,
                        )
                    },
                )
                .unwrap();
            assert_eq!(acq.slot_id, slot_a);
            assert_eq!(acq.reuse_len, 16_384);
            assert!(ev.is_none());
            assert!(eff.is_none());
            assert_eq!(tbl.cache_hits, 1);
            assert_eq!(tbl.reused_tokens, 16_384);
            // Unselected slot B remains IdleCached untouched!
            assert!(matches!(
                &tbl.slots[slot_b],
                super::StickySlotState::IdleCached { tokens, .. } if tokens.len() == 16_448
            ));
        }

        // Case 2: Q=16,576, A=16,384 (no decode), B=16,448 (has decode -> ineligible)
        {
            let mut tbl = StickySlotTable::new(2);
            let _ = tbl.acquire(&q16576[..16_384]).unwrap();
            let _ = tbl.acquire(&q16576[..16_448]).unwrap();
            tbl.release_cached(0, q16576[..16_384].to_vec());
            tbl.release_cached(1, q16576[..16_448].to_vec());

            let (acq, _, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16576,
                    None,
                    |sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            sid == 1, // Slot 1 (B) has decode tokens
                        )
                    },
                )
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (0, 16_384));
            assert!(matches!(
                &tbl.slots[1],
                super::StickySlotState::IdleCached { tokens, .. } if tokens.len() == 16_448
            ));
        }

        // Case 3 (control): Q=16,576, BOTH eligible -> picks longest B=16,448
        {
            let mut tbl = StickySlotTable::new(2);
            let _ = tbl.acquire(&q16576[..16_384]).unwrap();
            let _ = tbl.acquire(&q16576[..16_448]).unwrap();
            tbl.release_cached(0, q16576[..16_384].to_vec());
            tbl.release_cached(1, q16576[..16_448].to_vec());
            let (acq, _, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16576,
                    None,
                    |_sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            false,
                        )
                    },
                )
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (1, 16_448));
        }

        // Case 4: Equal-length tie — Slot 0 ineligible, Slot 1 eligible -> picks Slot 1;
        // both eligible -> deterministic first-slot Slot 0.
        {
            let mut tbl = StickySlotTable::new(2);
            let _ = tbl.acquire(&q16464[..16_384]).unwrap();
            let _ = tbl.acquire(&q16464[..16_384]).unwrap();
            tbl.release_cached(0, q16464[..16_384].to_vec());
            tbl.release_cached(1, q16464[..16_384].to_vec());
            let (acq, _, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(&q16464, None, |sid, _, _| sid == 1)
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (1, 16_384));
        }

        // Case 5: All ineligible -> cold acquisition (reuse_len=0, cache_hits=0, reused_tokens=0)
        {
            let mut tbl = StickySlotTable::new(3);
            let _ = tbl.acquire(&q16464[..16_448]).unwrap();
            let _ = tbl.acquire(&q16464[..16_448]).unwrap();
            tbl.release_cached(0, q16464[..16_448].to_vec());
            tbl.release_cached(1, q16464[..16_448].to_vec());
            let (acq, ev, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16464,
                    None,
                    |_sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            false,
                        )
                    },
                )
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (2, 0));
            assert!(ev.is_none());
            assert_eq!(tbl.cache_hits, 0);
            assert_eq!(tbl.reused_tokens, 0);
        }
    }

    #[test]
    fn red_green_1085_active_vs_idle_ckpt_free_only_isolation_and_bounds() {
        use super::{prefix_token_hash, GdnPromptEndStore, GdnRestQuantMode, StickySlotTable};
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_prefer_active_ckpt_over_idle_1085_ir,
        };

        let max_b: u64 = 18_432;
        let delta: u64 = 4096;

        // Exhaustive 1,152-condition boundary matrix matching Issue #1085 spec:
        // s={2048,4096,16384}, d={4096,8192,16384,20480}, N=max(s,d)+{16,91,128},
        // B mode={ExactFp32, INT8}, d-1 mismatch={false,true}, Free={false,true},
        // published={false,true}, single_flight={false,true}.
        let mut switchable_count = 0usize;
        let mut total_cases = 0usize;
        for &s in &[2048u64, 4096, 16_384] {
            for &d in &[4096u64, 8192, 16_384, 20_480] {
                for &tail in &[16u64, 91, 128] {
                    let n = s.max(d) + tail;
                    for &fp32 in &[true, false] {
                        for &mismatch_d_minus_1 in &[false, true] {
                            for &has_free in &[true, false] {
                                for &published in &[true, false] {
                                    for &sf in &[true, false] {
                                        total_cases += 1;
                                        let imm = if published { d } else { 0 };
                                        let lcp = if mismatch_d_minus_1 { d - 1 } else { d };
                                        let active_zero_ulp =
                                            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                n, d, max_b, fp32, false,
                                            );
                                        let idle_zero_ulp = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                            n, s, max_b, true, false,
                                        );
                                        let prefer = should_prefer_active_ckpt_over_idle_1085_ir(
                                            n,
                                            s,
                                            d,
                                            imm,
                                            lcp,
                                            d + 64,
                                            delta,
                                            sf,
                                            has_free,
                                            fp32,
                                            active_zero_ulp,
                                            true,
                                        );
                                        assert!(!should_prefer_active_ckpt_over_idle_1085_ir(
                                            n,
                                            s,
                                            d,
                                            imm,
                                            lcp,
                                            d + 64,
                                            delta,
                                            sf,
                                            has_free,
                                            fp32,
                                            active_zero_ulp,
                                            false,
                                        ));
                                        // Must NEVER fire if Free=false, sf=false, !fp32, !published,
                                        // mismatch, or d < s + delta!
                                        if !has_free
                                            || !sf
                                            || !fp32
                                            || !published
                                            || mismatch_d_minus_1
                                            || !active_zero_ulp
                                            || d < s + delta
                                        {
                                            assert!(!prefer);
                                        } else {
                                            assert!(prefer);
                                            if idle_zero_ulp {
                                                switchable_count += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(total_cases, 1152);
        assert_eq!(
            switchable_count, 14,
            "expected exact 14 both-eligible switchable boundary cases across 1,152 matrix"
        );

        // Slot isolation test: A (slot 0, IdleCached ckpt 2048), B (slot 1, Active published ckpt
        // 20480), C (slot 2, Free). Acquiring Free-only destination must select C=2, keep A=0
        // IdleCached and B=1 Active untouched, and return None when no Free slot exists.
        let q: Vec<u32> = (0..20_571u32).map(|i| 1000 + (i % 30_000)).collect();
        let mut a_hist = q[..2048].to_vec();
        a_hist.extend((0..64u32).map(|i| 50_000 + i));
        let mut tbl = StickySlotTable::new(3);
        let mut store = GdnPromptEndStore::new(12);
        let sa = tbl.acquire(&a_hist).unwrap().slot_id;
        let sb = tbl.acquire(&q[..20_480]).unwrap().slot_id;
        assert_eq!((sa, sb), (0, 1));
        store.save_for_slot(
            sa,
            2048 / 512,
            prefix_token_hash(&q[..2048]),
            2048,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
        );
        tbl.release_cached(sa, a_hist.clone());
        store.save_for_slot(
            sb,
            (20_480 / 512) | (1usize << (usize::BITS - 1)),
            prefix_token_hash(&q[..20_480]),
            20_480,
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0; 4],
            1,
            4,
            Vec::new(),
        );
        tbl.register_active_immutable_prefix(sb, q[..20_480].to_vec());

        let (src, d, imm, lcp) = tbl
            .find_active_checkpoint_source_details_filtered(&q, &store, |_, _, m| {
                m == GdnRestQuantMode::ExactFp32
            })
            .expect("must find Active B published ckpt");
        assert_eq!((src, d, imm, lcp), (1, 20_480, 20_480, 20_480));
        let dst = tbl
            .acquire_free_destination_slot_for_clone()
            .expect("must acquire Free slot C=2");
        assert_eq!(dst, 2);
        assert_eq!(tbl.cache_hits, 0, "must not credit reuse before GPU clone");
        assert!(matches!(
            &tbl.slots[0],
            super::StickySlotState::IdleCached { tokens, .. } if tokens == &a_hist
        ));
        assert!(matches!(&tbl.slots[1], super::StickySlotState::Active));
        assert_eq!(tbl.active_immutable_prefix_len(1), 20_480);
        // No Free slots left -> returns None without evicting A!
        assert_eq!(tbl.acquire_free_destination_slot_for_clone(), None);
        assert!(matches!(
            &tbl.slots[0],
            super::StickySlotState::IdleCached { .. }
        ));
    }

    #[test]
    fn red_green_802_parallel_tool_call_newline_boundary_preserves_prefix_reuse() {
        use super::{reconcile_respelled_prefix, RespelledPrefixMatch, TokenByteDecoder};
        // Real Red->Green regression test (#802, Strata#9566):
        // Live model emits `</tool_call>\n<tool_call>` (token 198 between special tokens), while
        // re-rendered template emits `</tool_call><tool_call>` (or vice versa). Prefix reuse
        // MUST NOT break at the second `<tool_call>` boundary!
        struct TcDec;
        impl TokenByteDecoder for TcDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"call1",
                    2 => b"call2",
                    3 => b"tool_resp",
                    198 => b"\n",
                    271 => b"\n\n",
                    248_045 => b"<|im_start|>",
                    248_046 => b"<|im_end|>",
                    248_058 => b"<tool_call>",
                    248_059 => b"</tool_call>",
                    _ => b"?",
                }
            }
            fn is_special_token(&self, id: u32) -> bool {
                matches!(id, 248_045 | 248_046 | 248_058 | 248_059)
            }
        }
        let dec = TcDec;
        let held = vec![
            248_045, 248_058, 1, 248_059, 198, 248_058, 2, 248_059, 248_046,
        ];
        let prompt = vec![
            248_045, 248_058, 1, 248_059, 248_058, 2, 248_059, 248_046, 3,
        ];
        let m = reconcile_respelled_prefix(&held, &prompt, &dec);
        assert_eq!(
            m,
            RespelledPrefixMatch {
                held_end: held.len(),
                prompt_end: prompt.len() - 1
            },
            "parallel </tool_call>\\n<tool_call> vs </tool_call><tool_call> MUST preserve full held prefix reuse"
        );
        let held_tight = vec![248_045, 248_058, 1, 248_059, 248_058, 2, 248_059, 248_046];
        let prompt_nl2 = vec![
            248_045, 248_058, 1, 248_059, 271, 248_058, 2, 248_059, 248_046, 3,
        ];
        let m2 = reconcile_respelled_prefix(&held_tight, &prompt_nl2, &dec);
        assert_eq!(
            m2,
            RespelledPrefixMatch {
                held_end: held_tight.len(),
                prompt_end: prompt_nl2.len() - 1
            }
        );
        let held_other = vec![248_045, 1, 248_046, 198, 248_045, 2];
        let prompt_other = vec![248_045, 1, 248_046, 248_045, 2, 3];
        let m_other = reconcile_respelled_prefix(&held_other, &prompt_other, &dec);
        assert_eq!(
            m_other.held_end, 3,
            "non-tool_call boundary must remain strict"
        );
    }

    #[test]
    fn prompt_park_spare_kv_buf_budget_non_eviction_and_clear_812() {
        use super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool};
        let budget = 4096usize;
        let mut pool = PromptParkPool::new(budget);
        // 1. Cap limit is `min(2 GiB, budget/2, free)` = 2048 when empty.
        assert_eq!(pool.spare_kv_cap_limit(), 2048);

        // Oversized spare (> budget/2 = 2048) is rejected and dropped.
        let big = Vec::with_capacity(2049);
        assert!(!pool.recycle_kv_buf(big));
        assert_eq!(pool.spare_kv_bytes(), 0);

        // Eligible spare (1536 <= 2048) is cleared & retained.
        let mut eligible = Vec::with_capacity(1536);
        eligible.extend_from_slice(&[0xAB; 512]);
        assert!(pool.recycle_kv_buf(eligible));
        assert_eq!(pool.spare_kv_bytes(), 1536);
        assert_eq!(pool.spare_kv_recycles, 1);

        // 2. Parking two valid entries (1600 + 1600 = 3200 <= 4096) MUST release spare BEFORE
        //    evicting any valid entry (`0` extra evictions!).
        let mk = |id: u32, sz: usize| {
            let toks = vec![id, id + 1, id + 2];
            let key = PromptParkKey::from_tokens("m", "q", &toks);
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![id as u8; sz],
                recurrent_bytes: Vec::new(),
            };
            (key, toks, snap)
        };
        let (k1, t1, s1) = mk(1, 1600);
        assert!(pool.park(k1, t1, s1));
        assert_eq!(pool.evictions, 0);
        assert!(pool.used_bytes() + pool.spare_kv_bytes() <= budget);

        let (k2, t2, s2) = mk(2, 1600);
        assert!(pool.park(k2, t2, s2));
        // Spare was released instead of evicting entry 1!
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.spare_kv_bytes(), 0);
        assert_eq!(pool.used_bytes(), 3200);

        // 3. After popping entry 1 (free = 2496, budget/2 = 2048), recycling a 1600 B buffer
        //    succeeds, and `take_spare_kv_buf` hands out a cleared (`len == 0`) buffer with cap 1600.
        let (popped, _) = pool
            .take_longest_prefix_respelled("m", "q", &[1, 2, 3, 4], None)
            .expect("entry 1 must hit");
        assert!(pool.recycle_kv_buf(popped.snapshot.kv_bytes));
        assert_eq!(pool.spare_kv_bytes(), 1600);
        let taken = pool
            .take_spare_kv_buf()
            .expect("spare buf must be handed out");
        assert_eq!(taken.len(), 0);
        assert_eq!(taken.capacity(), 1600);
        assert_eq!(pool.spare_kv_bytes(), 0);
        assert_eq!(pool.spare_kv_reuses, 1);

        // 4. `clear()` drops both valid entries and any retained spare buffer.
        assert!(pool.recycle_kv_buf(taken));
        assert_eq!(pool.spare_kv_bytes(), 1600);
        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.spare_kv_bytes(), 0);
        assert_eq!(
            pool.heap_trims, 0,
            "sub-8 MiB test buffers must never trigger spurious malloc_trim"
        );
    }

    #[test]
    fn prompt_park_and_gdn_store_selective_heap_trim_and_812_zero_trim_830() {
        use super::{
            GdnPromptEndStore, GdnRestQuantMode, ParkedPromptSnapshot, PromptParkKey,
            PromptParkPool,
        };
        let sz = 12 * 1024 * 1024usize; // 12 MiB (> 8 MiB threshold)
        let budget = 26 * 1024 * 1024usize; // fits 2 entries (24 MiB), 3rd evicts 1 (12 MiB)
        let mut pool = PromptParkPool::new(budget);

        let mk = |tag: u8| {
            let toks = vec![tag as u32, tag as u32 + 10, tag as u32 + 20];
            let key = PromptParkKey::from_tokens("m830", "nvfp4", &toks);
            let mut kv = vec![tag; sz];
            // Write distinct sentinel bytes at start, middle, end to verify 0-ULP integrity.
            kv[0] = tag.wrapping_add(1);
            kv[sz / 2] = tag.wrapping_add(2);
            kv[sz - 1] = tag.wrapping_add(3);
            (
                key,
                toks,
                ParkedPromptSnapshot {
                    kv_bytes: kv,
                    recurrent_bytes: Vec::new(),
                },
            )
        };

        // 1. Zero-eviction parks must NOT trigger heap trim.
        let (k1, t1, s1) = mk(1);
        let (k2, t2, s2) = mk(2);
        assert!(pool.park(k1, t1, s1));
        assert!(pool.park(k2, t2, s2));
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.heap_trims, 0);

        // 2. Evicting entry 1 (>= 8 MiB) triggers exactly 1 aggregated heap trim and preserves entry 2 & 3 byte-exact.
        let (k3, t3, s3) = mk(3);
        assert!(pool.park(k3, t3, s3));
        assert_eq!(pool.evictions, 1);
        assert_eq!(pool.heap_trims, 1);
        let e2 = pool
            .restore_longest_prefix_ref("m830", "nvfp4", &[2, 12, 22, 99])
            .expect("entry 2 must survive eviction intact");
        assert_eq!(e2.snapshot.kv_bytes.len(), sz);
        assert_eq!(e2.snapshot.kv_bytes[0], 3);
        assert_eq!(e2.snapshot.kv_bytes[sz / 2], 4);
        assert_eq!(e2.snapshot.kv_bytes[sz - 1], 5);
        let e3 = pool
            .restore_longest_prefix_ref("m830", "nvfp4", &[3, 13, 23, 99])
            .expect("entry 3 must survive eviction intact");
        assert_eq!(e3.snapshot.kv_bytes[0], 4);
        assert_eq!(e3.snapshot.kv_bytes[sz - 1], 6);

        // 3. `clear()` destroys 24 MiB -> exactly 1 aggregated trim.
        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.heap_trims, 2);

        // 4. `#812` alternating Pop-Before-Park ping-pong with `recycle_kv_buf`/`take_spare_kv_buf`
        //    must perform ZERO heap trims (`heap_trims` stays 0 across 6 alternating turns).
        let mut ping = PromptParkPool::new(budget);
        let (ka, ta, sa) = mk(10);
        assert!(ping.park(ka, ta, sa));
        for round in 0..6u8 {
            let active_tag = if round % 2 == 0 { 10u8 } else { 20u8 };
            let next_tag = if round % 2 == 0 { 20u8 } else { 10u8 };
            let (popped, _) = ping
                .take_longest_prefix_respelled(
                    "m830",
                    "nvfp4",
                    &[
                        active_tag as u32,
                        active_tag as u32 + 10,
                        active_tag as u32 + 20,
                        77,
                    ],
                    None,
                )
                .expect("ping-pong partner must hit");
            assert!(ping.recycle_kv_buf(popped.snapshot.kv_bytes));
            let mut reused = ping
                .take_spare_kv_buf()
                .expect("recycled spare buffer must be handed out");
            reused.resize(sz, next_tag);
            let toks = vec![next_tag as u32, next_tag as u32 + 10, next_tag as u32 + 20];
            let key = PromptParkKey::from_tokens("m830", "nvfp4", &toks);
            assert!(ping.park(
                key,
                toks,
                ParkedPromptSnapshot {
                    kv_bytes: reused,
                    recurrent_bytes: Vec::new(),
                }
            ));
        }
        assert_eq!(
            ping.heap_trims, 0,
            "#812 alternating recycle ping-pong must trigger zero heap trims"
        );
        // Explicit `release_spare_kv_buf()` of >= 8 MiB buffer triggers exactly 1 trim.
        let (popped, _) = ping
            .take_longest_prefix_respelled("m830", "nvfp4", &[10, 20, 30, 77], None)
            .expect("final ping-pong entry must hit");
        assert!(ping.recycle_kv_buf(popped.snapshot.kv_bytes));
        ping.release_spare_kv_buf();
        assert_eq!(ping.heap_trims, 1);

        // 5. `GdnPromptEndStore`: non-evicting save -> 0 trims; >=8 MiB overwrite, LRU eviction,
        //    and `purge_slot` each trigger exactly 1 trim while preserving surviving entries.
        let mut gdn = GdnPromptEndStore::new(2);
        gdn.save_for_slot(
            0,
            1,
            0xAAA1,
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![0x11u8; sz],
            vec![1.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        gdn.save_for_slot(
            1,
            1,
            0xBBB1,
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![0x22u8; sz],
            vec![2.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        assert_eq!(gdn.heap_trims, 0);
        // Overwrite slot 0 bucket 1 -> destroys 12 MiB -> trim #1
        gdn.save_for_slot(
            0,
            1,
            0xAAA2,
            8192,
            GdnRestQuantMode::ExactFp32,
            vec![0x33u8; sz],
            vec![3.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        assert_eq!(gdn.heap_trims, 1);
        // LRU eviction (slot 2 evicts slot 1) -> destroys 12 MiB -> trim #2
        gdn.save_for_slot(
            2,
            1,
            0xCCC1,
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![0x44u8; sz],
            vec![4.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        assert_eq!(gdn.heap_trims, 2);
        // `purge_slot(0)` destroys 12 MiB -> trim #3, slot 2 remains intact
        assert_eq!(gdn.purge_slot(0), 1);
        assert_eq!(gdn.heap_trims, 3);
        assert_eq!(gdn.len(), 1);
    }

    /// Issue `#1135`: Explicit 3-way verdict separating genuinely observed reclamation from
    /// unobserved allocations (e.g. worker-thread non-`[heap]` arena noise) and retained buffers.
    #[derive(Debug, PartialEq, Eq)]
    enum HeapReclaimVerdict1135 {
        Reclaimed {
            observed_growth_bytes: usize,
            reclaimed_bytes: usize,
        },
        UnobservedAllocation {
            baseline_bytes: usize,
            loaded_bytes: usize,
            min_expected_growth_bytes: usize,
        },
        NotReclaimed {
            loaded_bytes: usize,
            after_bytes: usize,
            min_expected_reclaim_bytes: usize,
        },
    }

    fn classify_heap_reclaim_1135(
        baseline_bytes: usize,
        loaded_bytes: usize,
        after_bytes: usize,
        min_expected_bytes: usize,
    ) -> HeapReclaimVerdict1135 {
        let observed_growth_bytes = loaded_bytes.saturating_sub(baseline_bytes);
        if observed_growth_bytes < min_expected_bytes {
            return HeapReclaimVerdict1135::UnobservedAllocation {
                baseline_bytes,
                loaded_bytes,
                min_expected_growth_bytes: min_expected_bytes,
            };
        }
        let reclaimed_bytes = loaded_bytes.saturating_sub(after_bytes);
        if reclaimed_bytes < min_expected_bytes {
            return HeapReclaimVerdict1135::NotReclaimed {
                loaded_bytes,
                after_bytes,
                min_expected_reclaim_bytes: min_expected_bytes,
            };
        }
        HeapReclaimVerdict1135::Reclaimed {
            observed_growth_bytes,
            reclaimed_bytes,
        }
    }

    #[test]
    fn heap_reclaim_verdict_classifier_distinguishes_unobserved_and_retained_1135() {
        let min_24mib = 24 * 1024 * 1024usize;
        // 1. Unobserved allocation (exact #1135 CI symptom: 364 KiB -> 364 KiB -> 364 KiB or 372 KiB)
        // MUST NOT pass as `Reclaimed`.
        assert_eq!(
            classify_heap_reclaim_1135(364 * 1024, 364 * 1024, 364 * 1024, min_24mib),
            HeapReclaimVerdict1135::UnobservedAllocation {
                baseline_bytes: 364 * 1024,
                loaded_bytes: 364 * 1024,
                min_expected_growth_bytes: min_24mib,
            }
        );
        // 2. Observed 36 MiB allocation, but buffers retained (planted leak mutant) -> `NotReclaimed`.
        assert_eq!(
            classify_heap_reclaim_1135(1024 * 1024, 37 * 1024 * 1024, 37 * 1024 * 1024, min_24mib,),
            HeapReclaimVerdict1135::NotReclaimed {
                loaded_bytes: 37 * 1024 * 1024,
                after_bytes: 37 * 1024 * 1024,
                min_expected_reclaim_bytes: min_24mib,
            }
        );
        // 3. Observed 36 MiB allocation and full 36 MiB reclaimed -> `Reclaimed`.
        assert_eq!(
            classify_heap_reclaim_1135(1024 * 1024, 37 * 1024 * 1024, 1024 * 1024, min_24mib,),
            HeapReclaimVerdict1135::Reclaimed {
                observed_growth_bytes: 36 * 1024 * 1024,
                reclaimed_bytes: 36 * 1024 * 1024,
            }
        );
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn linux_glibc_smaps_heap_rss_reclaimed_after_park_eviction_830() {
        use super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool};

        // Issue `#1135`: Run inside a dedicated single-threaded subprocess pinned to the single
        // glibc `[heap]` `brk` arena (`MALLOC_ARENA_MAX=1`, `MALLOC_MMAP_THRESHOLD_=33554432`,
        // `GLIBC_TUNABLES`) because Rust's `libtest` executes tests on a spawned worker thread
        // whose allocations would otherwise go to an anonymous per-thread `mmap` arena outside `[heap]`.
        if std::env::var_os("TEST_830_GLIBC_HEAP_CHILD").is_none() {
            let exe = std::env::current_exe().expect("current_exe for #1135 child process");
            let out = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "sticky_slot::statetier_nvfp4_tests::linux_glibc_smaps_heap_rss_reclaimed_after_park_eviction_830",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("TEST_830_GLIBC_HEAP_CHILD", "1")
                .env("MALLOC_ARENA_MAX", "1")
                .env("MALLOC_MMAP_THRESHOLD_", "33554432")
                .env(
                    "GLIBC_TUNABLES",
                    "glibc.malloc.arena_max=1:glibc.malloc.mmap_threshold=33554432",
                )
                .output()
                .expect("spawn dedicated #1135 RSS measurement child process");
            assert!(
                out.status.success(),
                "dedicated #1135 child process failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            return;
        }

        let _ = crate::host_ram::release_free_heap_if_linux();
        let rss_baseline = crate::host_ram::probe_proc_self_heap_rss_bytes()
            .expect("Linux /proc/self/smaps [heap] RSS must be readable in child process");

        let sz = 12 * 1024 * 1024usize;
        let min_observed_bytes = 24 * 1024 * 1024usize;
        let mut pool = PromptParkPool::new(40 * 1024 * 1024);
        for tag in 1u8..=3u8 {
            let toks = vec![tag as u32, tag as u32 + 100];
            let key = PromptParkKey::from_tokens("m830_linux", "nvfp4", &toks);
            let mut kv = vec![tag; sz];
            for i in (0..kv.len()).step_by(4096) {
                kv[i] = tag.wrapping_add((i >> 12) as u8);
            }
            assert!(pool.park(
                key,
                toks,
                ParkedPromptSnapshot {
                    kv_bytes: kv,
                    recurrent_bytes: Vec::new(),
                }
            ));
        }
        // Keep a live top-of-heap sentinel so `sbrk` cannot shrink on `drop` without `malloc_trim(0)`.
        let top_sentinel = vec![0xEEu8; 4096];
        std::hint::black_box(&top_sentinel);
        let rss_loaded = crate::host_ram::probe_proc_self_heap_rss_bytes()
            .expect("Linux /proc/self/smaps [heap] RSS after 36 MiB park");

        // Planted retention check (#1135): before `pool.clear()`, holding the 36 MiB buffers MUST
        // register as `NotReclaimed` (proving BOTH >= 24 MiB growth was observed in `[heap]` AND
        // a leak/retention mutant cannot pass!).
        let retained_verdict =
            classify_heap_reclaim_1135(rss_baseline, rss_loaded, rss_loaded, min_observed_bytes);
        assert!(
            matches!(retained_verdict, HeapReclaimVerdict1135::NotReclaimed { .. }),
            "expected observed >= 24 MiB [heap] growth (NotReclaimed before clear), got {retained_verdict:?} (baseline={rss_baseline}, loaded={rss_loaded})"
        );

        // Now clear the pool and verify `malloc_trim(0)` strictly reclaims >= 24 MiB from `[heap]`.
        pool.clear();
        assert_eq!(pool.heap_trims, 1);
        std::hint::black_box(&top_sentinel);
        let rss_after_clear = crate::host_ram::probe_proc_self_heap_rss_bytes()
            .expect("Linux /proc/self/smaps [heap] RSS after clear()");
        let verdict = classify_heap_reclaim_1135(
            rss_baseline,
            rss_loaded,
            rss_after_clear,
            min_observed_bytes,
        );
        assert!(
            matches!(verdict, HeapReclaimVerdict1135::Reclaimed { .. }),
            "expected [heap] RSS reclaim >= 24 MiB after clear()+malloc_trim(0), got {verdict:?} (baseline={rss_baseline}, loaded={rss_loaded}, after={rss_after_clear})"
        );
    }

    #[test]
    fn superseded_tail_snapshot_reclaim_preserves_unrelated_session_966() {
        use super::{
            is_superseded_tail_snapshot_966, ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
        };
        let mk_snap = |tag: u8| ParkedPromptSnapshot {
            kv_bytes: vec![tag; 1024],
            recurrent_bytes: vec![tag; 256],
        };
        // Budget fits strictly 2 snapshots (2 * 1280 = 2560 B).
        let mut pool = PromptParkPool::new(2 * 1280);

        // Session A Turn 1 (100 tokens: 20-tok shared system prompt + 70-tok history + 10-tok tail).
        let sys: Vec<u32> = (1..=20).collect();
        let mut turn1_a = sys.clone();
        turn1_a.extend(100..170);
        turn1_a.extend(900..910);
        let key1_a = PromptParkKey::from_tokens("q4", "int8", &turn1_a);
        assert!(pool.park(key1_a.clone(), turn1_a.clone(), mk_snap(1)));

        // Unrelated Session B (100 tokens: shares ONLY the 20-tok system prompt -> 80% tail diff > 25%).
        let mut sess_b = sys.clone();
        sess_b.extend(2000..2080);
        let key_b = PromptParkKey::from_tokens("q4", "int8", &sess_b);
        assert!(pool.park(key_b.clone(), sess_b.clone(), mk_snap(2)));

        // Non-clobber check: Session B diverges by 80% > 25% -> MUST NOT be superseded even with ckpt at 20.
        assert!(!is_superseded_tail_snapshot_966(
            &key_b, &sess_b, &key1_a, &turn1_a, 20, true
        ));

        // Session A Turn 2 rewrites last 10% (10 tokens <= 25%) and appends 20 new tokens,
        // holding a valid shared checkpoint at pos=90 (<= lcp=90).
        let mut turn2_a = sys.clone();
        turn2_a.extend(100..170);
        turn2_a.extend(950..980);
        let key2_a = PromptParkKey::from_tokens("q4", "int8", &turn2_a);
        assert!(pool.park_with_checkpoints(key2_a, turn2_a.clone(), mk_snap(3), &[90]));

        // Turn 1 of Session A must be reclaimed, unrelated Session B must remain intact (0 LRU evictions)!
        assert_eq!(pool.superseded_drops, 1);
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.len(), 2);
        assert!(pool.used_bytes() <= pool.budget_bytes());

        // Session B still hits 100% prefix restore!
        let mut query_b = sess_b.clone();
        query_b.push(9999);
        let hit_b = pool
            .restore_longest_prefix("q4", "int8", &query_b)
            .expect("unrelated Session B must not be evicted by Session A tail rewrite");
        assert_eq!(hit_b.tokens, sess_b);

        // Turn 3 extending Turn 2 hits Turn 2 directly!
        let mut query_a3 = turn2_a.clone();
        query_a3.push(8888);
        let hit_a = pool
            .restore_longest_prefix("q4", "int8", &query_a3)
            .expect("Session A Turn 2 must be parked");
        assert_eq!(hit_a.tokens, turn2_a);
    }

    #[test]
    fn red_green_1023_pre_tool_call_anchor_survives_same_bucket_and_long_tool_chain() {
        use super::{prefix_token_hash, StickySlotTable};
        use crate::generated_low_ir::{
            gdn_ckpt_can_overwrite_1023_ir, gdn_ckpt_should_mark_anchor_1023_ir,
            gdn_ckpt_victim_better_1023_ir,
        };

        let mut table = StickySlotTable::new(2);
        let mut store = GdnPromptEndStore::new(8);

        // 1. Same-512-token-bucket protection:
        //    Turn 0 (cold -> is_anchor=true) at pos = 17,000 (bucket 33).
        let anchor_prompt: Vec<u32> = (1..=17_000u32).collect();
        let acq0 = table.acquire(&anchor_prompt).unwrap();
        let slot = acq0.slot_id;
        assert!(gdn_ckpt_should_mark_anchor_1023_ir(false));
        store.save_for_slot_with_anchor(
            slot,
            anchor_prompt.len() / 512,
            prefix_token_hash(&anchor_prompt),
            anchor_prompt.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0f32; 4],
            1,
            4,
            Vec::new(),
            true,
        );
        let mut cur_hist = anchor_prompt.clone();
        cur_hist.extend(100_000..100_050u32);
        table.release_cached(slot, cur_hist.clone());

        // Tool turn 1 (+200 tokens -> pos = 17,200, STILL bucket 33, strict continuation -> is_anchor=false!)
        let mut tool1 = cur_hist.clone();
        tool1.extend(100_050..100_200u32);
        let acq1 = table.acquire(&tool1).unwrap();
        assert_eq!(acq1.reuse_len, cur_hist.len());
        assert!(!gdn_ckpt_should_mark_anchor_1023_ir(true));
        store.save_for_slot_with_anchor(
            slot,
            tool1.len() / 512,
            prefix_token_hash(&tool1),
            tool1.len(),
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0f32; 4],
            1,
            4,
            Vec::new(),
            false,
        );
        cur_hist = tool1;
        cur_hist.extend(100_200..100_250u32);
        table.release_cached(slot, cur_hist.clone());

        // User turn stripping `<think>` back to anchor_prompt (pos = 17,000) MUST still hit!
        let mut next_user = anchor_prompt.clone();
        next_user.extend(900_000..900_020u32);
        let (hit_slot, hit_pos) = {
            let (s, ckpt) = table
                .find_and_acquire_checkpoint_slot(&next_user, &mut store)
                .expect("same-bucket tool turn must not clobber pre-tool-call anchor at 17,000");
            assert!(ckpt.is_anchor);
            (s, ckpt.prompt_end_pos)
        };
        assert_eq!(hit_slot, slot);
        assert_eq!(hit_pos, 17_000);
        table.release_cached(hit_slot, cur_hist.clone());

        // 2. 12 consecutive tool-call turns (> max_entries = 8) across distinct 512-token buckets:
        //    anchor at 17,000 MUST survive non-anchor-first LRU eviction!
        for step in 2..=13usize {
            let mut t_prompt = cur_hist.clone();
            let base = 200_000u32 + (step as u32) * 1000;
            t_prompt.extend(base..(base + 600));
            let acq = table.acquire(&t_prompt).unwrap();
            assert_eq!(acq.slot_id, slot);
            assert_eq!(acq.reuse_len, cur_hist.len());
            store.save_for_slot_with_anchor(
                slot,
                t_prompt.len() / 512,
                prefix_token_hash(&t_prompt),
                t_prompt.len(),
                GdnRestQuantMode::ExactFp32,
                vec![step as u8; 16],
                vec![step as f32; 4],
                1,
                4,
                Vec::new(),
                false,
            );
            cur_hist = t_prompt;
            cur_hist.push(base + 999);
            table.release_cached(slot, cur_hist.clone());
        }
        assert!(store.len() <= store.max_entries());

        // Post-tool-chain user turn stripping `<think>` back to 17,000 MUST still hit anchor!
        let (hit_slot2, hit_pos2) = {
            let (s, ckpt) = table
                .find_and_acquire_checkpoint_slot(&next_user, &mut store)
                .expect("12+ tool-call turns must not evict Turn-0 pre-tool-call anchor");
            assert!(ckpt.is_anchor);
            (s, ckpt.prompt_end_pos)
        };
        assert_eq!(hit_slot2, slot);
        assert_eq!(hit_pos2, 17_000);

        // 3. Lean LowRustIR contract & all-anchors fallback check:
        assert!(!gdn_ckpt_can_overwrite_1023_ir(
            true, true, false, true, false
        ));
        assert!(gdn_ckpt_can_overwrite_1023_ir(
            true, true, true, true, false
        ));
        assert!(gdn_ckpt_can_overwrite_1023_ir(
            true, true, false, false, false
        ));
        assert!(gdn_ckpt_can_overwrite_1023_ir(
            true, true, false, true, true
        ));
        assert!(gdn_ckpt_victim_better_1023_ir(false, true, 999, 1));
        assert!(!gdn_ckpt_victim_better_1023_ir(true, false, 1, 999));
        assert!(gdn_ckpt_victim_better_1023_ir(true, true, 1, 2));
        assert!(!gdn_ckpt_victim_better_1023_ir(true, true, 2, 1));

        // All-anchors fallback (capacity = 2, 3 distinct slots all anchors -> evicts oldest anchor)
        let mut tiny = GdnPromptEndStore::new(2);
        for s_id in 0..3usize {
            let p: Vec<u32> = (1..=(600 + s_id as u32)).collect();
            tiny.save_for_slot_with_anchor(
                s_id,
                p.len() / 512,
                prefix_token_hash(&p),
                p.len(),
                GdnRestQuantMode::ExactFp32,
                vec![0u8; 8],
                vec![0.0f32; 2],
                1,
                2,
                Vec::new(),
                true,
            );
        }
        assert_eq!(tiny.len(), 2);
        let probe: Vec<u32> = (1..=610u32).collect();
        assert!(tiny.get_for_slot(0, &probe, 600).is_none());
        assert!(tiny.get_for_slot(1, &probe, 601).is_some());
        assert!(tiny.get_for_slot(2, &probe, 602).is_some());
    }

    #[test]
    fn red_green_1045_two_stage_bimodal_plan_and_wait_guard() {
        use super::plan_two_stage_single_flight_1045;
        use crate::generated_low_ir::{
            can_enable_two_stage_single_flight_1045_ir, should_keep_waiting_stage2_1045_ir,
        };

        // 1. Concrete C=8 bimodal workload from #1045: 7 long (32768+128), 1 short (4096+128).
        // Regardless of arrival position of the short follower in the same admission round,
        // planner returns Some((4096, 32768)), cutting total prefill 205,824 -> 33,792 (-83.58%).
        for short_idx in 0..7usize {
            let mut entries = vec![(32_896usize, 32_768usize); 7];
            entries[short_idx] = (4_224, 4_096);
            assert_eq!(
                plan_two_stage_single_flight_1045(32_896, &entries, 18_432, 4_096, true),
                Some((4_096, 32_768)),
                "short_idx={short_idx} must plan bimodal (4096, 32768)"
            );
        }

        // 2. Concrete C=16 bimodal (15 long, 1 short).
        let mut c16 = vec![(32_896usize, 32_768usize); 15];
        c16[0] = (4_224, 4_096);
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &c16, 18_432, 4_096, true),
            Some((4_096, 32_768))
        );

        // 3. Unaligned bimodal (4109 vs 32805) snaps via #1058 to 0-ULP (4096, 32768).
        let unaligned = vec![
            (4_237, 4_109),
            (32_933, 32_805),
            (32_933, 32_805),
            (32_933, 32_805),
        ];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_933, &unaligned, 18_432, 4_096, true),
            Some((4_096, 32_768))
        );

        // 4. Rejects uniform (1 depth), trimodal (3 depths), <2 deep followers, narrow gap,
        //    non-ExactFp32, or disabled (min_gap == 0).
        let uniform = vec![(32_896, 32_768); 7];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &uniform, 18_432, 4_096, true),
            None
        );
        let trimodal = vec![
            (4_224, 4_096),
            (16_512, 16_384),
            (32_896, 32_768),
            (32_896, 32_768),
        ];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &trimodal, 18_432, 4_096, true),
            None
        );
        let one_deep = vec![(4_224, 4_096), (4_224, 4_096), (32_896, 32_768)];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &one_deep, 18_432, 4_096, true),
            None
        );
        let narrow_gap = vec![(4_224, 4_096), (8_000, 7_872), (8_000, 7_872)];
        assert_eq!(
            plan_two_stage_single_flight_1045(8_000, &narrow_gap, 18_432, 4_096, true),
            None
        );
        let bimodal_ok = vec![(4_224, 4_096), (32_896, 32_768), (32_896, 32_768)];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &bimodal_ok, 18_432, 4_096, false),
            None
        );
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &bimodal_ok, 18_432, 0, true),
            None
        );

        // 5. Lean LowRustIR wait guard: holds ONLY while same gen, armed, exact match, not cancelled,
        //    not stage2_done, and cursor < k2 < lens; wakes immediately on every hazard!
        assert!(can_enable_two_stage_single_flight_1045_ir(
            32_896, 4_096, 32_768, 2, 6, 4_096, true, true, true
        ));
        assert!(should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, true, false, false
        ));
        // Leader generation changed (slot reused by another request) -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 8, 7, true, true, false, false
        ));
        // Stage 2 disarmed (save succeeded OR save failed) -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, false, true, false, false
        ));
        // Prefix mismatch -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, false, false, false
        ));
        // Leader cancelled -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, true, true, false
        ));
        // Already waited once (stage2_done = true) -> zero re-wait!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, true, false, true
        ));
        // Cursor reached k2 -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            32_768, 32_768, 32_896, 32_896, 7, 7, true, true, false, false
        ));
    }

    /// Issue `#1075` Red→Green exhaustive CPU verification:
    /// 1. All `8! = 40,320` permutations of `C=8` bimodal (`1×4K+128` vs `7×32K+128`):
    ///    exactly `5,040` short-first permutations swap -> `40,320/40,320` achieve `33,792` rows.
    /// 2. All `8! = 40,320` permutations of adversarial long-tail shallow branch (`4K+30K = 34,096`
    ///    vs `7×32K+128`): simple length-sort keeps the `34,096`-tok shallow branch at head,
    ///    whereas `#1075` swaps all `5,040` head-shallow orders (`235,696 -> 63,664` rows).
    /// 3. Negative guards: narrow gap (`4096/6144`), unaligned `max_b = 18,431`, `C = 3` (all `3! = 6`),
    ///    `free_slots < C`, `is_exact_fp32 = false`, and `min_gap = 0` all produce `0` swaps.
    #[test]
    fn red_green_1075_bimodal_leader_swap_all_40320_perms_and_counterexample() {
        use super::{
            plan_two_stage_single_flight_1045, select_single_flight_shared_pos_group_1058,
            should_swap_cold_bimodal_leader_1075, StickySlotTable,
        };

        fn next_perm(a: &mut [usize]) -> bool {
            let n = a.len();
            if n < 2 {
                return false;
            }
            let mut i = n - 2;
            while a[i] >= a[i + 1] {
                if i == 0 {
                    return false;
                }
                i -= 1;
            }
            let mut j = n - 1;
            while a[j] <= a[i] {
                j -= 1;
            }
            a.swap(i, j);
            a[i + 1..].reverse();
            true
        }

        let simulate_prefill_rows = |order: &[&[u32]], max_b: usize, min_gap: usize| -> usize {
            let leader = order[0];
            let entries: Vec<(usize, usize)> = order[1..]
                .iter()
                .map(|&p| {
                    let ms = leader
                        .len()
                        .saturating_sub(1)
                        .min(p.len().saturating_sub(1));
                    (
                        p.len(),
                        StickySlotTable::common_prefix_len(leader, p).min(ms),
                    )
                })
                .collect();
            if let Some((k1, k2)) =
                plan_two_stage_single_flight_1045(leader.len(), &entries, max_b, min_gap, true)
            {
                let mut rows = leader.len();
                for (&p, &(_, lcp)) in order[1..].iter().zip(entries.iter()) {
                    let reuse = if lcp >= k2
                        && p.len() > k2
                        && leader.len() > k2
                        && leader[..k2] == p[..k2]
                    {
                        k2
                    } else {
                        k1
                    };
                    rows += p.len() - reuse;
                }
                rows
            } else {
                let lens: Vec<usize> = entries.iter().map(|&(l, _)| l).collect();
                let min_lcp = entries.iter().map(|&(_, lcp)| lcp).min().unwrap_or(0);
                let k1 = select_single_flight_shared_pos_group_1058(
                    leader.len(),
                    &lens,
                    min_lcp,
                    max_b,
                    true,
                );
                let mut rows = leader.len();
                for &p in &order[1..] {
                    rows += p.len() - k1;
                }
                rows
            }
        };

        let p_long: Vec<u32> = (0..32_768usize)
            .map(|i| 1000 + (i as u32 % 30_000))
            .collect();
        let mk_tail = |len: usize, off: usize| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i + off) as u32 % 30_000))
                .collect()
        };

        // 1. Standard C=8 bimodal (4096+128 vs 7x 32768+128) across all 8! = 40,320 permutations.
        let mut std_prompts: Vec<Vec<u32>> = Vec::with_capacity(8);
        {
            let mut short = p_long[..4_096].to_vec();
            short.extend_from_slice(&mk_tail(128, 888));
            std_prompts.push(short);
            for k in 0..7usize {
                let mut long = p_long.clone();
                long.extend_from_slice(&mk_tail(128, 555 + k * 13));
                std_prompts.push(long);
            }
        }
        let mut perm: Vec<usize> = (0..8).collect();
        let mut total_perms = 0usize;
        let mut swaps = 0usize;
        let mut ref_buf: Vec<&[u32]> = Vec::with_capacity(8);
        loop {
            total_perms += 1;
            ref_buf.clear();
            for &idx in &perm {
                ref_buf.push(std_prompts[idx].as_slice());
            }
            let swapped = should_swap_cold_bimodal_leader_1075(&ref_buf, 8, 18_432, 4_096, true);
            assert_eq!(
                swapped,
                perm[0] == 0,
                "must swap iff short branch is at head"
            );
            if swapped {
                swaps += 1;
                assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 205_824);
                ref_buf.swap(0, 1);
            }
            assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 33_792);
            if !next_perm(&mut perm) {
                break;
            }
        }
        assert_eq!(total_perms, 40_320);
        assert_eq!(swaps, 5_040);

        // 2. Adversarial long-tail shallow branch (4096+30000 = 34,096 tok > 32,896 tok):
        //    length-sort fails, `#1075` swaps all 5,040 shallow-head permutations (235,696 -> 63,664).
        let mut adv_prompts = std_prompts.clone();
        {
            let mut shallow_longest = p_long[..4_096].to_vec();
            shallow_longest.extend_from_slice(&mk_tail(30_000, 888));
            assert_eq!(shallow_longest.len(), 34_096);
            adv_prompts[0] = shallow_longest;
        }
        let mut perm_adv: Vec<usize> = (0..8).collect();
        let mut swaps_adv = 0usize;
        loop {
            ref_buf.clear();
            for &idx in &perm_adv {
                ref_buf.push(adv_prompts[idx].as_slice());
            }
            let swapped = should_swap_cold_bimodal_leader_1075(&ref_buf, 8, 18_432, 4_096, true);
            assert_eq!(swapped, perm_adv[0] == 0);
            if swapped {
                swaps_adv += 1;
                assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 235_696);
                ref_buf.swap(0, 1);
            }
            assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 63_664);
            if !next_perm(&mut perm_adv) {
                break;
            }
        }
        assert_eq!(swaps_adv, 5_040);

        // 3. Narrow gap (4096 vs 6144 -> gap 2048 < 4096) & unaligned max_b=18,431: 0/40,320 swaps.
        let mut narrow_prompts: Vec<Vec<u32>> = Vec::with_capacity(8);
        {
            let mut s = p_long[..4_096].to_vec();
            s.extend_from_slice(&mk_tail(128, 888));
            narrow_prompts.push(s);
            for k in 0..7usize {
                let mut l = p_long[..6_144].to_vec();
                l.extend_from_slice(&mk_tail(128, 555 + k * 13));
                narrow_prompts.push(l);
            }
        }
        let mut perm_neg: Vec<usize> = (0..8).collect();
        loop {
            ref_buf.clear();
            for &idx in &perm_neg {
                ref_buf.push(narrow_prompts[idx].as_slice());
            }
            assert!(!should_swap_cold_bimodal_leader_1075(
                &ref_buf, 8, 18_432, 4_096, true
            ));
            ref_buf.clear();
            for &idx in &perm_neg {
                ref_buf.push(std_prompts[idx].as_slice());
            }
            assert!(!should_swap_cold_bimodal_leader_1075(
                &ref_buf, 8, 18_431, 4_096, true
            ));
            if !next_perm(&mut perm_neg) {
                break;
            }
        }

        // 4. C=3 (all 6 perms), free_slots < C, non-FP32, min_gap=0, and StickySlotTable::free_slot_count.
        let mut perm3: Vec<usize> = (0..3).collect();
        loop {
            let p3 = [
                std_prompts[perm3[0]].as_slice(),
                std_prompts[perm3[1]].as_slice(),
                std_prompts[perm3[2]].as_slice(),
            ];
            assert!(!should_swap_cold_bimodal_leader_1075(
                &p3, 8, 18_432, 4_096, true
            ));
            if !next_perm(&mut perm3) {
                break;
            }
        }
        let short_first_refs: Vec<&[u32]> = std_prompts.iter().map(|v| v.as_slice()).collect();
        assert!(!should_swap_cold_bimodal_leader_1075(
            &short_first_refs,
            7,
            18_432,
            4_096,
            true
        ));
        assert!(!should_swap_cold_bimodal_leader_1075(
            &short_first_refs,
            8,
            18_432,
            4_096,
            false
        ));
        assert!(!should_swap_cold_bimodal_leader_1075(
            &short_first_refs,
            8,
            18_432,
            0,
            true
        ));
        let mut tbl = StickySlotTable::new(4);
        assert_eq!(tbl.free_slot_count(), 4);
        let acq = tbl.acquire(&std_prompts[0]).unwrap();
        assert_eq!(tbl.free_slot_count(), 3);
        tbl.release_cached(acq.slot_id, std_prompts[0].clone());
        assert_eq!(tbl.free_slot_count(), 3);
        assert!(tbl.has_available());
    }

    #[test]
    fn red_green_1094_gdn_save_exact_key_priority_over_same_bucket_both_orders() {
        use super::{prefix_token_hash, GdnCheckpointRole};
        let tokens: Vec<u32> = (1..=17_000u32).collect();
        let pos_a = 16_448usize;
        let pos_b = 16_384usize;
        let hash_a = prefix_token_hash(&tokens[..pos_a]);
        let hash_b = prefix_token_hash(&tokens[..pos_b]);
        assert_ne!(hash_a, hash_b);

        let bucket_32 = pos_a / 512;
        assert_eq!(bucket_32, 32);
        assert_eq!(pos_b / 512, 32);
        let front_bucket_b = bucket_32 | (1usize << (usize::BITS - 1));

        for order in ["A_B_Bprime", "B_A_Bprime"] {
            let mut store = GdnPromptEndStore::new(8);
            let save_a = |st: &mut GdnPromptEndStore| {
                st.save_for_slot_with_role(
                    0,
                    bucket_32,
                    hash_a,
                    pos_a,
                    GdnRestQuantMode::ExactFp32,
                    vec![0xAA; 16],
                    vec![1.0],
                    1,
                    1,
                    Vec::new(),
                    GdnCheckpointRole::TurnEnd,
                );
            };
            let save_b = |st: &mut GdnPromptEndStore| {
                st.save_for_slot_with_role(
                    0,
                    front_bucket_b,
                    hash_b,
                    pos_b,
                    GdnRestQuantMode::ExactFp32,
                    vec![0xBB; 16],
                    vec![2.0],
                    1,
                    1,
                    Vec::new(),
                    GdnCheckpointRole::FrontInteriorAnchor,
                );
            };
            if order == "A_B_Bprime" {
                save_a(&mut store);
                save_b(&mut store);
            } else {
                save_b(&mut store);
                save_a(&mut store);
            }
            // Re-save B' with same (slot=0, pos=16384, hash=hash_b) as TurnEnd in bucket 32:
            store.save_for_slot_with_role(
                0,
                bucket_32,
                hash_b,
                pos_b,
                GdnRestQuantMode::ExactFp32,
                vec![0xCC; 16],
                vec![3.0],
                1,
                1,
                Vec::new(),
                GdnCheckpointRole::TurnEnd,
            );

            assert_eq!(store.len(), 2, "{order}: expected 2 unique checkpoints");
            let mut lens = store.checkpoint_lens_for_slot(0, &tokens);
            lens.sort_unstable();
            assert_eq!(
                lens,
                vec![pos_b, pos_a],
                "{order}: both A (16448) and B (16384) must survive without duplicates"
            );

            let got_b = store
                .get_for_slot_by_hash(0, hash_b, pos_b)
                .expect("B must exist");
            assert_eq!(
                got_b.role(),
                GdnCheckpointRole::FrontInteriorAnchor,
                "{order}: B must retain FrontInteriorAnchor role after TurnEnd exact-key re-save"
            );
            assert_eq!(
                got_b.turn_bucket, front_bucket_b,
                "{order}: B must retain its FrontInteriorAnchor high-bit bucket"
            );
            assert_eq!(
                got_b.ssm_blob,
                vec![0xCC; 16],
                "{order}: B payload must be refreshed in place"
            );

            let got_a = store
                .get_for_slot_by_hash(0, hash_a, pos_a)
                .expect("A must survive untouched");
            assert_eq!(got_a.role(), GdnCheckpointRole::TurnEnd);
            assert_eq!(got_a.ssm_blob, vec![0xAA; 16]);
        }
    }

    #[test]
    fn red_green_1098_ram_pre_take_guard_6048_matrix_and_invariants() {
        use super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool, TokenByteDecoder};
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_take_parked_ram_entry_1098_ir,
        };

        // 1. Exhaustive 6,048-case matrix from Issue #1098:
        //    K in {16384,18432,32768,62464,65536,65600}, max_b in {4096,8192,18432,32768},
        //    first_add in 1..=63, second_add in {64,128,192,256}.
        let mut reject_then_accept = 0usize;
        let mut accept_first = 0usize;
        let mut total = 0usize;
        for &k in &[16_384u64, 18_432, 32_768, 62_464, 65_536, 65_600] {
            for &max_b in &[4_096u64, 8_192, 18_432, 32_768] {
                for first_add in 1u64..=63 {
                    for &second_add in &[64u64, 128, 192, 256] {
                        total += 1;
                        let ok1 = should_take_parked_ram_entry_1098_ir(
                            true,
                            true,
                            true,
                            true,
                            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                k + first_add,
                                k,
                                max_b,
                                true,
                                false,
                            ),
                        );
                        let ok2 = should_take_parked_ram_entry_1098_ir(
                            true,
                            true,
                            true,
                            true,
                            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                k + second_add,
                                k,
                                max_b,
                                true,
                                false,
                            ),
                        );
                        assert!(
                            ok2,
                            "second_add={second_add} must be eligible for k={k}, max_b={max_b}"
                        );
                        if ok1 {
                            accept_first += 1;
                        } else {
                            reject_then_accept += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(total, 6_048);
        assert_eq!(reject_then_accept, 1_932);
        assert_eq!(accept_first, 4_116);

        // 2. Exact rejection state invariance & revisit recovery (exact ID + spare + LRU order).
        let snap = |sz: usize| ParkedPromptSnapshot {
            kv_bytes: vec![0xAA; sz],
            recurrent_bytes: vec![0xBB; 64],
        };
        let mut pool = PromptParkPool::new(8192);
        let p_toks: Vec<u32> = (1..=65_536u32).collect();
        let q_toks: Vec<u32> = (200_000..202_048u32).collect();
        let key_p = PromptParkKey::from_tokens_with_loop("q4", "fp16", &p_toks, "", 1);
        let key_q = PromptParkKey::from_tokens_with_loop("q4", "fp16", &q_toks, "", 1);
        assert!(pool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(1024),
            &[],
            true,
            true,
        ));
        assert!(pool.park_with_checkpoints_and_provenance(
            key_q.clone(),
            q_toks.clone(),
            snap(1024),
            &[],
            true,
            true,
        ));
        pool.recycle_kv_buf(Vec::with_capacity(512));

        let used_before = pool.used_bytes();
        let spare_before = pool.spare_kv_bytes();
        let order_before: Vec<(usize, u64)> = pool
            .entries
            .iter()
            .map(|e| (e.tokens.len(), e.last_used))
            .collect();

        let mut p_plus_16 = p_toks.clone();
        p_plus_16.extend(900_000..900_016u32);
        let max_b = 18_432u64;
        let rej = pool.take_longest_prefix_respelled_matching_if(
            "q4",
            "fp16",
            Some(1),
            &p_plus_16,
            None,
            |e, eff_len| {
                should_take_parked_ram_entry_1098_ir(
                    e.pure_prefill_verified,
                    e.gdn_exact_fp32,
                    true,
                    true,
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        e.tokens.len() as u64,
                        max_b,
                        true,
                        !e.pure_prefill_verified,
                    ),
                )
            },
        );
        assert!(rej.is_none(), "P+16 must be rejected before swap_remove");
        assert_eq!(pool.pre_take_rejects_1098, 1);
        assert_eq!(pool.restores, 0, "restores must stay 0 on pre-take reject");
        assert_eq!(pool.used_bytes(), used_before);
        assert_eq!(pool.spare_kv_bytes(), spare_before);
        let order_after: Vec<(usize, u64)> = pool
            .entries
            .iter()
            .map(|e| (e.tokens.len(), e.last_used))
            .collect();
        assert_eq!(
            order_after, order_before,
            "entries order & LRU must be invariant"
        );

        // Now P+128 must succeed and pop P cleanly!
        let mut p_plus_128 = p_toks.clone();
        p_plus_128.extend(910_000..910_128u32);
        let hit = pool.take_longest_prefix_respelled_matching_if(
            "q4",
            "fp16",
            Some(1),
            &p_plus_128,
            None,
            |e, eff_len| {
                should_take_parked_ram_entry_1098_ir(
                    e.pure_prefill_verified,
                    e.gdn_exact_fp32,
                    true,
                    true,
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        e.tokens.len() as u64,
                        max_b,
                        true,
                        !e.pure_prefill_verified,
                    ),
                )
            },
        );
        let (entry, eff) = hit.expect("P+128 must recover preserved P");
        assert_eq!(entry.tokens.len(), 65_536);
        assert!(eff.is_none());
        assert_eq!(pool.restores, 1);
        assert_eq!(pool.pre_take_rejects_1098, 1);
        assert_eq!(pool.len(), 1);

        // 3. BPE respelling path: computes eff_len = held_len + (prompt.len - prompt_end) BEFORE pop!
        struct TinyDec;
        impl TokenByteDecoder for TinyDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"a",
                    2 => b"b",
                    3 => b"ab",
                    _ => b"x",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }
        let mut rp = PromptParkPool::new(4096);
        let mut held = vec![1u32; 65_534];
        held.push(1);
        held.push(2); // ends with "a","b" (len = 65_536)
        let key_r = PromptParkKey::from_tokens_with_loop("q4", "fp16", &held, "", 1);
        assert!(rp.park_with_checkpoints_and_provenance(
            key_r,
            held.clone(),
            snap(512),
            &[],
            true,
            true,
        ));
        // Respelled prompt merges trailing (1,2) -> (3) ("ab"), plus 16 new tokens -> eff_len = 65536 + 16 -> REJECT!
        let mut resp_short = vec![1u32; 65_534];
        resp_short.push(3);
        resp_short.extend(std::iter::repeat_n(99u32, 16));
        assert!(rp
            .take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &resp_short,
                Some(&TinyDec),
                |e, eff_len| {
                    assert_eq!(eff_len, 65_536 + 16);
                    should_take_parked_ram_entry_1098_ir(
                        e.pure_prefill_verified,
                        e.gdn_exact_fp32,
                        true,
                        true,
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            e.tokens.len() as u64,
                            max_b,
                            true,
                            !e.pure_prefill_verified,
                        ),
                    )
                },
            )
            .is_none());
        assert_eq!(rp.len(), 1);
        assert_eq!(rp.restores, 0);
        assert_eq!(rp.pre_take_rejects_1098, 1);

        // Respelled prompt with 32 new tokens -> eff_len = 65536 + 32 -> ACCEPT!
        let mut resp_ok = vec![1u32; 65_534];
        resp_ok.push(3);
        resp_ok.extend(std::iter::repeat_n(99u32, 32));
        let (re, re_eff) = rp
            .take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &resp_ok,
                Some(&TinyDec),
                |e, eff_len| {
                    assert_eq!(eff_len, 65_536 + 32);
                    should_take_parked_ram_entry_1098_ir(
                        e.pure_prefill_verified,
                        e.gdn_exact_fp32,
                        true,
                        true,
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            e.tokens.len() as u64,
                            max_b,
                            true,
                            !e.pure_prefill_verified,
                        ),
                    )
                },
            )
            .expect("respelled +32 must restore preserved entry");
        assert_eq!(re.tokens.len(), 65_536);
        assert_eq!(re_eff.unwrap().len(), 65_536 + 32);
        assert_eq!(rp.restores, 1);

        // 4. Provenance discipline: legacy `park()` (unknown), decode-mixed, and RestingInt8 rejected.
        for (pure, fp32, label) in [
            (false, true, "decode_mixed"),
            (true, false, "resting_int8"),
            (false, false, "legacy_unknown"),
        ] {
            let mut bad_pool = PromptParkPool::new(4096);
            assert!(bad_pool.park_with_checkpoints_and_provenance(
                key_p.clone(),
                p_toks.clone(),
                snap(512),
                &[],
                pure,
                fp32,
            ));
            let res = bad_pool.take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &p_plus_128,
                None,
                |e, eff_len| {
                    should_take_parked_ram_entry_1098_ir(
                        e.pure_prefill_verified,
                        e.gdn_exact_fp32,
                        true,
                        true,
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            e.tokens.len() as u64,
                            max_b,
                            true,
                            !e.pure_prefill_verified,
                        ),
                    )
                },
            );
            assert!(res.is_none(), "{label} entry must never be salvaged");
            assert_eq!(bad_pool.restores, 0);
        }

        // 5. Tight-budget #728 preservation + normal LRU eviction when preserved entry exceeds budget.
        let mut tight = PromptParkPool::new(1500); // each snap(1024) = 1088 B: 1088 <= 1500 < 2176
        assert!(tight.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(1024),
            &[],
            true,
            true,
        ));
        // Reject P+16 -> P stays; then park Q (1088 B) -> normal LRU evicts P!
        assert!(tight
            .take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                |e, eff_len| can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    e.tokens.len() as u64,
                    max_b,
                    e.gdn_exact_fp32,
                    !e.pure_prefill_verified,
                ),
            )
            .is_none());
        assert!(tight.park_with_checkpoints_and_provenance(
            key_q,
            q_toks,
            snap(1024),
            &[],
            true,
            true,
        ));
        assert_eq!(
            tight.evictions, 1,
            "preserved entry must not block normal LRU eviction"
        );
        assert!(tight.used_bytes() <= tight.budget_bytes());
    }

    #[test]
    fn red_green_1132_ram_exact_fallback_peek_take_ownership_and_controls() {
        use super::{ParkedPromptEntry, ParkedPromptSnapshot, PromptParkKey, PromptParkPool};
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_fallback_shorter_ram_exact_1132_ir,
            should_take_parked_ram_entry_1098_ir,
        };

        let max_b: u64 = 18_432;
        let p_toks: Vec<u32> = (0..65_536usize)
            .map(|i| 1_000 + ((i * 31 + 7) % 50_000) as u32)
            .collect();
        let s_toks: Vec<u32> = p_toks[..45_056].to_vec();
        let s_bad_toks: Vec<u32> = p_toks[..47_104].to_vec();
        let mut p_plus_16 = p_toks.clone();
        p_plus_16.extend((0..16u32).map(|i| 140_000 + i));
        let mut p_plus_31 = p_toks.clone();
        p_plus_31.extend((0..31u32).map(|i| 141_000 + i));
        let mut p_plus_32 = p_toks.clone();
        p_plus_32.extend((0..32u32).map(|i| 142_000 + i));
        let mut p_plus_128 = p_toks.clone();
        p_plus_128.extend((0..128u32).map(|i| 143_000 + i));

        let snap = |bytes: usize| ParkedPromptSnapshot {
            kv_bytes: vec![0xA5u8; bytes],
            recurrent_bytes: vec![0x5Au8; 64],
        };
        let allow_fn = |entry: &ParkedPromptEntry, eff_len: usize| {
            let zero_ulp = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                eff_len as u64,
                entry.tokens.len() as u64,
                max_b,
                true,
                !entry.pure_prefill_verified,
            );
            should_take_parked_ram_entry_1098_ir(
                entry.pure_prefill_verified,
                entry.gdn_exact_fp32,
                true,
                true,
                zero_ulp,
            )
        };
        let fallback_fn = |entry: &ParkedPromptEntry, eff_len: usize| {
            let zero_ulp = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                eff_len as u64,
                entry.tokens.len() as u64,
                max_b,
                true,
                !entry.pure_prefill_verified,
            );
            should_fallback_shorter_ram_exact_1132_ir(
                entry.pure_prefill_verified,
                entry.gdn_exact_fp32,
                true,
                true,
                zero_ulp,
            )
        };

        // 1. Primary 2-entry scenario (P=65536 parked first, then S=45056):
        //    Red baseline (fallback disabled) misses T=P+16; Green (#1132) rescues S=45056,
        //    preserves P (content + LRU tick untouched), and P+128 then pops P directly!
        let mut pool = PromptParkPool::new(16_384);
        let key_p = PromptParkKey::from_tokens("q4", "fp16", &p_toks);
        let key_s = PromptParkKey::from_tokens("q4", "fp16", &s_toks);
        assert!(pool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(pool.park_with_checkpoints_and_provenance(
            key_s.clone(),
            s_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(pool.len(), 2);
        let p_lru_before = pool.entries[0].last_used;
        let used_before = pool.used_bytes();

        // Red baseline (without #1132 fallback) sees None on peek
        assert_eq!(
            pool.peek_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
            ),
            None
        );
        // Green (#1132): peek == 45056, zero mutation
        assert_eq!(
            pool.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            ),
            Some(45_056)
        );
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.used_bytes(), used_before);
        assert_eq!(pool.restores, 0);

        // Take on T=P+16 pops ONLY S (45056); P remains with identical LRU & bytes!
        let (taken_s, eff_s) = pool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("must rescue S=45056");
        assert!(eff_s.is_none());
        assert_eq!(taken_s.tokens.len(), 45_056);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.entries[0].tokens.len(), 65_536);
        assert_eq!(pool.entries[0].last_used, p_lru_before);
        assert_eq!(pool.used_bytes(), 2048 + 64);
        assert_eq!(pool.restores, 1);
        assert_eq!(pool.pre_take_rejects_1098, 0);
        assert_eq!(pool.pre_take_candidate_rejects_1132, 1);
        assert_eq!(pool.pre_take_fallback_rescues_1132, 1);
        assert_eq!(pool.pre_take_multi_exact_on_fallback_1132, 1);

        // Subsequent P+128 pops P directly (no fallback, restores=2)
        let (taken_p, _) = pool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_128,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("P must survive intact for P+128");
        assert_eq!(taken_p.tokens.len(), 65_536);
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.restores, 2);
        assert_eq!(pool.pre_take_fallback_rescues_1132, 1);

        // 2. Boundary tails: P+31 rescues S=45056; P+32 takes P directly (fast path, 0 rejects)
        let mut bpool = PromptParkPool::new(16_384);
        assert!(bpool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(bpool.park_with_checkpoints_and_provenance(
            key_s.clone(),
            s_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(
            bpool.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_32,
                None,
                allow_fn,
                fallback_fn,
            ),
            Some(65_536)
        );
        let (t31, _) = bpool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_31,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("P+31 must rescue S=45056");
        assert_eq!(t31.tokens.len(), 45_056);
        let (t32, _) = bpool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_32,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("P+32 must pop P directly");
        assert_eq!(t32.tokens.len(), 65_536);

        // 3. All-rejected control (P=65536 + S=47104 on T=P+16): pool completely unchanged!
        let mut all_rej = PromptParkPool::new(16_384);
        let key_s_bad = PromptParkKey::from_tokens("q4", "fp16", &s_bad_toks);
        assert!(all_rej.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(all_rej.park_with_checkpoints_and_provenance(
            key_s_bad,
            s_bad_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        let lru0 = all_rej.entries[0].last_used;
        let lru1 = all_rej.entries[1].last_used;
        let used_all = all_rej.used_bytes();
        assert_eq!(
            all_rej.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            ),
            None
        );
        assert!(all_rej
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .is_none());
        assert_eq!(all_rej.len(), 2);
        assert_eq!(all_rej.entries[0].last_used, lru0);
        assert_eq!(all_rej.entries[1].last_used, lru1);
        assert_eq!(all_rej.used_bytes(), used_all);
        assert_eq!(all_rej.restores, 0);
        assert_eq!(all_rej.pre_take_rejects_1098, 1);
        assert_eq!(all_rej.pre_take_candidate_rejects_1132, 2);
        assert_eq!(all_rej.pre_take_fallback_rescues_1132, 0);

        // 4. Non-tail rejection control: decode-mixed P (pure_prefill_verified=false) must NOT
        //    fall back to shorter pure S=45056!
        let mut dec_pool = PromptParkPool::new(16_384);
        assert!(dec_pool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            false, // decode-mixed!
            true,
        ));
        assert!(dec_pool.park_with_checkpoints_and_provenance(
            key_s.clone(),
            s_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(
            dec_pool.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            ),
            None
        );
        assert!(dec_pool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .is_none());
        assert_eq!(dec_pool.pre_take_fallback_rescues_1132, 0);
        assert_eq!(dec_pool.pre_take_rejects_1098, 1);
        assert_eq!(dec_pool.pre_take_candidate_rejects_1132, 1);

        // 5. Tight #728 budget: popping S frees S BEFORE parking Y so P survives with 0 evictions!
        let mut tight728 = PromptParkPool::new(4096);
        assert!(tight728.park_with_checkpoints_and_provenance(
            key_p,
            p_toks,
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(tight728.park_with_checkpoints_and_provenance(
            key_s,
            s_toks,
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(tight728.used_bytes(), (2048 + 64) + (1536 + 64));
        let (popped_s, _) = tight728
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("must pop S before parking Y");
        assert_eq!(popped_s.tokens.len(), 45_056);
        let y_toks: Vec<u32> = (0..512u32).map(|i| 150_000 + i).collect();
        let key_y = PromptParkKey::from_tokens("q4", "fp16", &y_toks);
        assert!(tight728.park_with_checkpoints_and_provenance(
            key_y,
            y_toks,
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(tight728.evictions, 0, "#728 pop-before-park preserved");
        assert_eq!(tight728.len(), 2);
        assert_eq!(tight728.entries[0].tokens.len(), 65_536);
    }
}
