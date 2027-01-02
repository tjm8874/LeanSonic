//! Continuous-batching multi-slot Qwen4 GPU serving backend with conditional 8192-row
//! chunked prefill yielding (Issue #596).
//!
//! - When no other slots are actively decoding (`active.is_empty()`) OR the incoming prompt is
//!   short (`<= 2 * chunk_rows`, default `<= 16,384` tokens), prefill runs monolithically with
//!   `0%` Cold Prefill overhead.
//! - When `>= 1` slots are actively decoding AND a long prompt (`> 16,384` tokens) arrives,
//!   prefill executes one `chunk_rows` (default `8192`) slice via `prefill_slot_chunk`, safely
//!   releases shared `pf_scratch`, and yields GPU control to active decode slots for
//!   `decode_windows_per_yield` decode rounds before resuming the next chunk (`0-ULP` exact).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::generated_low_ir::{
    qwen4_can_clamp_respelled_max_new_1170_ir, qwen4_clamped_respelled_max_new_1170_ir,
    qwen4_should_stop_chat_token_1170_ir, serve_q4_cursor_has_pending_1170_ir,
    serve_q4_emitted_reached_limit_1170_ir, serve_q4_len_non_zero_1170_ir,
    serve_q4_slot_count_exceeds_solo_1170_ir, serve_q4_u64_eq_1170_ir, serve_q4_u64_ge_1170_ir,
    spec_effective_draft_cap_1210_ir, spec_tail_cache_eligible_1210_ir,
};
use leansonic_core::nvme_prefix_cache::{
    StreamingDiskParkStore, StreamingEvictProgress, MAX_EVICT_STAGING_BYTES,
};
use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use leansonic_core::qwen_bpe::{
    PrefixTokenCache, QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END, QWEN_TOK_THINK_CLOSE,
    QWEN_TOK_THINK_OPEN,
};
use leansonic_core::serving::channel_dialects::QwenDialect;
use leansonic_core::serving::{
    can_fold_prefill_delta, can_fold_short_within_budget, eff_rem_at_admission,
    next_prefill_slice_len_eff_rem, select_next_pending_prefill, short_fold_round_budget,
    yielded_reinsert_index, FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage,
    PendingPrefillMeta, PrefillYieldConfig, PrefillYieldStats, ServingBackend, ServingTurnPipeline,
    StreamDelta, DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
};
#[cfg(test)]
use leansonic_core::sticky_slot::prompt_park_exceeds_total_budget;
use leansonic_core::sticky_slot::{
    decide_prompt_park_route_for_device, plan_two_stage_single_flight_1045,
    resolve_prompt_park_budget_bytes, select_single_flight_shared_pos_group_1058,
    should_coalesce_cold_follower, should_swap_cold_bimodal_leader_1075, EditBoundaryTracker,
    EvictedSlot, GdnPromptEndStore, GdnRestQuantMode, PromptParkKey, PromptParkMode,
    PromptParkPool, PromptParkRoute, StickySlotTable, TokenByteDecoder,
    COLD_PREFIX_SHARE_MIN_TOKENS, EDIT_DEFAULT_CHUNK_ALIGN,
};

use crate::multiseq::f32_slice_sha256;
use crate::{is_qwen_thinking_disabled_effort, write_utf8_prefix, QwenChannelDecoder};

enum Q4Event {
    /// Request-scoped finalized prompt & actually skipped cached token count (`#1031`).
    PromptMeta {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Token(u32),
    Done(bool),
    Error(String),
}

struct Q4Job {
    prompt: Vec<u32>,
    max_new: usize,
    starts_in_thinking: bool,
    forbid_thinking: bool,
    static_allow_bitset: Option<leansonic_core::grammar::AllowBitset>,
    script_filter: Option<leansonic_core::serving::TurnScriptFilter>,
    tool_enforcer: Option<leansonic_core::serving::ToolChoiceEnforcer>,
    grammar: Option<leansonic_core::grammar::CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    reasoning_budget_tokens: Option<usize>,
    cancel: Arc<AtomicBool>,
    events: Sender<Q4Event>,
}

/// Issue #714 (`Strata#9245` audit, proved in `ServingAndPrompt.lean::qwen4_serve_hardening_714`):
/// In ChatML serving, `<|im_end|>` (`248_046`) always terminates the turn, whereas
/// `<|endoftext|>` (`248_044`) MUST NOT prematurely terminate the turn while `in_thinking == true`
/// (prevents empty-content `finish_reason: stop` during long `<think>` reasoning blocks).
#[inline]
pub(crate) fn should_stop_qwen4_chat_token(tok: u32, in_thinking: bool) -> bool {
    qwen4_should_stop_chat_token_1170_ir(tok as u64, in_thinking)
}

/// Issue #714 (`basalt#2207` audit, proved in `ServingAndPrompt.lean::qwen4_serve_hardening_714`):
/// When BPE respelling expands the prompt (`eff_len > orig_len`) so `eff_len + max_new > max_ctx`,
/// clamp `max_new` to `max_ctx - eff_len` whenever `eff_len < max_ctx` so the prefix cache hit is
/// preserved instead of falling back to a full cold reset.
#[inline]
pub(crate) fn clamp_respelled_max_new(
    eff_len: usize,
    max_new: usize,
    max_ctx: usize,
) -> Option<usize> {
    if qwen4_can_clamp_respelled_max_new_1170_ir(eff_len as u64, max_ctx as u64) {
        Some(
            qwen4_clamped_respelled_max_new_1170_ir(eff_len as u64, max_new as u64, max_ctx as u64)
                as usize,
        )
    } else {
        None
    }
}

/// Unified Qwen4 serving slot cache manager connecting `StickySlotTable`, `PromptParkPool`,
/// and `GdnPromptEndStore` with `<think>`-strip branch recovery and orphan landmark purging
/// (Issue #668 Tracks 1–3).
pub use leansonic_core::serving::channel_dialects::SingleFlightPosMode;

pub(crate) struct Q4SlotCacheManager {
    pub slots: StickySlotTable,
    pub park_pool: PromptParkPool,
    pub gdn_store: GdnPromptEndStore,
    pub edit_tracker: EditBoundaryTracker,
    pub gdn_mode: GdnRestQuantMode,
    /// Whether `LEANSONIC_GDN_REST_QUANT` was explicitly specified by the user (`#1058`).
    pub gdn_mode_explicit: bool,
    pub model_key: String,
    pub quant_mode: String,
    pub last_loop_passes: u32,
    pub ckpt_restores: u64,
    pub interior_ckpts_saved: u64,
    pub active_prefix_clones: u64,
    pub park_restores: u64,
    pub respell_hits: u64,
    pub park_pre_rejected: u64,
    /// Issue `#1067`: Auto-park skips before D2H/NVMe write when resting GDN mode != `ExactFp32`.
    pub park_skipped_non_fp32_1067: u64,
    /// Issue `#1067`: Auto-park skips before D2H/NVMe write when `held_len >= 64 && held_len % 64 != 0`.
    pub park_skipped_unaligned_1067: u64,
    /// Issue `#1113`: Auto-park skips before D2H/NVMe write when `slot_has_decode_tokens` is true
    /// (proven permanently unrestorable by `#1098` even when `64`-aligned & `ExactFp32`).
    pub park_skipped_decoded_1113: u64,
    pub park_mode: PromptParkMode,
    /// Issue `#1503` (`basalt#4675`): True when running on unified/integrated-memory GPUs
    /// (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`, e.g., `sm_121` DGX Spark GB10), causing
    /// `PromptParkMode::Auto` to bypass same-pool Host-RAM D2H parking.
    pub is_integrated_gpu: bool,
    pub disk_park: Option<StreamingDiskParkStore>,
    pub disk_park_evictions: u64,
    pub disk_park_restores: u64,
    pub disk_park_yields: u64,
    /// Issue `#1150`: Evictions skipped before `#966` `drop_superseded` because exact stream-park
    /// byte length exceeded total NVMe budget `D` (or could not be computed).
    pub disk_park_oversized_skipped_1150: u64,
    pub single_flight_enabled: bool,
    pub single_flight_mode: SingleFlightPosMode,
    /// Minimum token gap (`#1045`, default `4,096`; `0` disables) between shallow `k1` and deep
    /// `k2` cold single-flight boundaries before arming a second `ExactFp32` publication point.
    pub two_stage_single_flight_min_gap: usize,
    /// Issue `#1075`: Pre-slot bimodal cold leader swap (`LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP`,
    /// default `true`; `"0"` disables). Swaps `incoming[0]` and `incoming[1]` before slot acquisition
    /// only when the initial head is the sole shallow branch in a same-round cold bimodal batch.
    pub bimodal_leader_swap_1075_enabled: bool,
    /// Issue `#1075`: Count of pre-slot bimodal leader swaps performed by the scheduler.
    pub bimodal_leader_swaps_1075: u64,
    /// Issue `#1075`: Count of same-round cold candidate batches evaluated for leader swap.
    pub bimodal_leader_swap_evals_1075: u64,
    /// Issue `#1075`: Cumulative CPU nanoseconds spent evaluating pre-slot bimodal leader swaps.
    pub bimodal_leader_swap_eval_ns_1075: u64,
    /// Minimum token advantage `Δ` (`#1046`, default `4,096`; `0` disables) before preferring
    /// another `IdleCached` slot's `ExactFp32` checkpoint over a shorter exact-ID live strict hit.
    pub idle_ckpt_prefer_delta: usize,
    /// Issue `#1084`: Filter multiple `IdleCached` live strict-prefix candidates by `#1032` + GPU
    /// position + decode history BEFORE picking the longest match (default `true`; toggled to
    /// `false` in unit/ABBA tests to compare against legacy unfiltered longest-first selection).
    pub idle_multi_filter_1084_enabled: bool,
    /// Issue `#1085`: Minimum token advantage `Δ` (default `4,096`; `0` disables) before cloning
    /// an already-published `Active` slot's `ExactFp32` checkpoint into a genuine `Free` slot
    /// instead of restoring a shorter `IdleCached` checkpoint when live hit == 0.
    /// Default-active when `VMM=OFF` (`+0 MiB` peak VRAM); opt-in under `VMM=ON` via
    /// `active_vs_idle_allow_vmm_1085` (since populating a 3rd VMM slot adds `+60 MiB > +16 MiB`).
    pub active_vs_idle_ckpt_delta_1085: usize,
    /// Issue `#1085`: Explicit opt-in to enable Active-vs-Idle switching under `VMM=ON`
    /// (default `false` per `#1085` `<= +16 MiB` peak VRAM default-on rule).
    pub active_vs_idle_allow_vmm_1085: bool,
    /// Issue `#1085`: Count of successful `Active`-over-`IdleCached` checkpoint switches.
    pub active_vs_idle_switches_1085: u64,
    /// Issue `#1097`: Enable tight-budget NVMe Pop-Before-Park swap (`max(x, y) <= D < x + y`,
    /// default `true`; tests can set `false` for Arm A vs Arm B ABBA).
    pub disk_pop_before_park_1097_enabled: bool,
    /// Issue `#1097`: Count of tight-budget NVMe Pop-Before-Park hits.
    pub disk_pop_before_park_1097_hits: u64,
    /// Issue `#1097`: Separated phase timings `(read_ms, sha_ms, evict_y_ms, h2d_ms)` of the
    /// most recent tight-budget NVMe Pop-Before-Park restore.
    pub disk_pop_before_park_1097_last_timings: (f64, f64, f64, f64),
    /// Issue `#1112`: Minimum token advantage `Δ` (default `4,096`; `0` disables) before a
    /// concurrent request with a `#1098`+`#1032`-qualified RAM match `R >= K + Δ` bypasses a
    /// shorter cold single-flight wait `K` (requires `existing_reuse == 0` and a genuine `Free` slot).
    pub ram_bypass_single_flight_delta_1112: usize,
    /// Issue `#1112`: Defer the RAM-bypass follower's `H2D` restore by 1 scheduler tick while the
    /// same-round head leader is still at `cursor == 0` so head TTFT never pays `F`'s H2D latency.
    pub ram_bypass_defer_after_leader_1112: bool,
    /// Issue `#1112`: Opt-in flag for `VMM=ON` (`LEANSONIC_RAM_BYPASS_ALLOW_VMM=1`, default
    /// `false`, matching `#1085` `<= +16 MiB` peak VRAM default-on ceiling; `VMM=ON` skips 4K CoW
    /// prefix dedup for `+80.0 MiB` VRAM in exchange for `-90.1%` F TTFT).
    pub ram_bypass_allow_vmm_1112: bool,
    /// Issue `#1112`: Count of cold single-flight waits bypassed in favor of a longer RAM restore.
    pub ram_bypass_single_flight_hits_1112: u64,
    /// Per-slot flag indicating whether the next `save_prompt_end` starts a new turn-anchor chain
    /// (`#1023`: true for cold/checkpoint/park/respelled starts, false for strict live continuations).
    slot_next_prompt_end_is_anchor: Vec<bool>,
    /// Per-slot restored checkpoint context `(restored_pos, restored_bucket, restored_is_anchor)`
    /// (`#1057`): preserves a restored pre-branch turn anchor across same-bucket retries.
    slot_restored_ckpt_anchor: Vec<Option<(usize, usize, bool)>>,
    /// Issue `#1193`: Creation-time `max_b` recorded ONLY for pure single-prefill `IdleCached`
    /// slots starting from `pos == 0` with zero cancellation and zero decode tokens.
    slot_live_split_1193_provenance_max_b: Vec<Option<usize>>,
    /// Issue `#1193`: Active cold-from-zero `max_b` between `acquire` and `release_completed`.
    slot_live_split_1193_cold_max_b: Vec<Option<usize>>,
    /// Issue `#1207`: Opt-in (`LEANSONIC_LIVE_TAIL_ONLY_PREFILL=1`, default OFF) live `1..=2`-token
    /// tail-only prefill reuse through `prefill_slot_chunk_tail_only` (bypassing `forward_token`).
    live_tail_only_prefill_1207: bool,
    /// Issue `#1670` (`basalt#5410`): When `true` (default), offloads NVMe disk-park reads +
    /// SHA-256 verification onto a dedicated background reader thread whenever `active_slots >= 1`.
    pub async_disk_restore_1670_enabled: bool,
    /// Issue `#1670`: Number of requests offloaded to the background NVMe restore worker.
    pub async_disk_restore_dispatches_1670: u64,
    /// Issue `#1670`: Number of offloaded NVMe restores admitted onto a GPU slot (`0-ULP`).
    pub async_disk_restore_hits_1670: u64,
    #[cfg(test)]
    pub enable_spare_kv_reuse: bool,
    #[cfg(test)]
    pub recp01_strategy: leansonic_core::qwen4_gpu::Q4Recp01Fp32Strategy,
    #[cfg(test)]
    pub enable_disk_pre_read_filter_1059: bool,
    #[cfg(test)]
    pub enable_auto_park_filter_1067: bool,
    #[cfg(test)]
    pub enable_ram_pre_take_filter_1098: bool,
    /// Issue `#1132`: When `true` (default), allows exact-ID shorter-history fallback in
    /// `PromptParkPool` when the longest pure `ExactFp32` exact match is rejected solely by
    /// `#1032` tail length.
    #[cfg(test)]
    pub enable_ram_exact_fallback_1132: bool,
    #[cfg(test)]
    pub enable_auto_park_decoded_filter_1113: bool,
    /// Issue `#1150`: When `true` (default), rejects oversized (`y > D` or unknown-size) incoming
    /// NVMe stream-park snapshots BEFORE calling `#966` `drop_superseded` on RAM & disk.
    #[cfg(test)]
    pub enable_disk_oversized_parent_guard_1150: bool,
    #[cfg(test)]
    pub peak_vram_used_bytes: usize,
}

#[path = "serve_qwen4_cache.rs"]
mod cache;

struct Q4WaitingFollower {
    job: Q4Job,
    /// Issue `#1045`: `(leader_gen, target_k2)` while waiting for a bimodal leader's Stage 2 save.
    wait_stage2: Option<(u64, usize)>,
    /// Once released from Stage 2 (or after leader cancel/disarm), never re-wait for Stage 2.
    stage2_done: bool,
    /// Issue `#1112`: Optional 1-tick deferral on `leader_gen` while the head leader is still at
    /// `cursor == 0` so head TTFT does not serialize behind `F`'s RAM H2D restore.
    ram_bypass_defer_leader_gen: Option<u64>,
}

struct Q4PendingPrefill {
    leader_gen: u64,
    slot: usize,
    prompt: Vec<u32>,
    initial_cursor: usize,
    cursor: usize,
    has_yielded: bool,
    tail_only_prefill: bool,
    completed_chunks: usize,
    interior_ckpt_pos: Option<usize>,
    share_ckpt_pos: Option<usize>,
    share_ckpt_pos_stage2: Option<usize>,
    share_ckpt_exact_fp32: bool,
    share_follower_lens: Vec<usize>,
    share_stage2_follower_lens: Vec<usize>,
    wait_rounds: usize,
    max_new: usize,
    starts_in_thinking: bool,
    forbid_thinking: bool,
    static_allow_bitset: Option<leansonic_core::grammar::AllowBitset>,
    tool_enforcer: Option<leansonic_core::serving::ToolChoiceEnforcer>,
    grammar: Option<leansonic_core::grammar::CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    reasoning_budget_tokens: Option<usize>,
    cancel: Arc<AtomicBool>,
    events: Sender<Q4Event>,
}

impl Q4PendingPrefill {
    #[inline]
    fn next_ckpt_pos(&self) -> Option<usize> {
        let mut best = self.interior_ckpt_pos;
        for cand in [self.share_ckpt_pos, self.share_ckpt_pos_stage2]
            .into_iter()
            .flatten()
        {
            best = Some(best.map_or(cand, |cur| cur.min(cand)));
        }
        best
    }
}

/// Explicit continuous-batch speculative execution mode (`#669` Track 1, `kindlingai/tessera#2784`).
/// Every transition where `active.len() >= 2` or a pending prefill/resume joins MUST pass through
/// `demote_to_shared` so no stale `Solo` drafter or async GDN state ever leaks into a shared wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchSpecMode {
    Shared,
    Solo(usize),
}

impl BatchSpecMode {
    fn demote_to_shared(&mut self, gpu: &mut Qwen4GpuEngine) -> Result<(), String> {
        if matches!(self, BatchSpecMode::Solo(_)) {
            gpu.demote_solo_to_shared()?;
            *self = BatchSpecMode::Shared;
        }
        Ok(())
    }
}

struct Q4Active {
    slot: usize,
    cur: u32,
    emitted: usize,
    max_new: usize,
    in_thinking: bool,
    forbid_thinking: bool,
    has_static_allow_bitset: bool,
    grammar: Option<leansonic_core::grammar::CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    turn_pipe: ServingTurnPipeline<QwenDialect>,
    cancel: Arc<AtomicBool>,
    events: Sender<Q4Event>,
    hist: Vec<u32>,
}

/// Opt-in flag for `#1601` continuous-batch (`C=2..=4`) pre-JSON thinking DFlash-2 with
/// verified `</think>` commit cut (strictly default OFF unless `LEANSONIC_Q4_BATCH_THINK_SPEC=1`).
#[inline]
fn q4_batch_think_spec_1601_enabled() -> bool {
    matches!(
        std::env::var("LEANSONIC_Q4_BATCH_THINK_SPEC")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "on" | "ON")
    )
}

fn emit_q4(a: &mut Q4Active) -> bool {
    if a.turn_pipe.is_cancelled() || a.cancel.load(Ordering::Relaxed) {
        return false;
    }
    a.turn_pipe.dialect.in_thinking = a.in_thinking;
    if qwen4_should_stop_chat_token_1170_ir(a.cur as u64, a.in_thinking) {
        let _ = a.events.send(Q4Event::Done(true));
        return false;
    }
    if serve_q4_u64_eq_1170_ir(a.cur as u64, QWEN_TOK_THINK_OPEN as u64) {
        a.in_thinking = true;
        a.turn_pipe.dialect.in_thinking = true;
    } else if serve_q4_u64_eq_1170_ir(a.cur as u64, QWEN_TOK_THINK_CLOSE as u64) {
        a.in_thinking = false;
        a.turn_pipe.dialect.in_thinking = false;
    } else if a.in_thinking {
        // Issue #714 / #1554 (`ServingTurnPipeline` wiring): enforce exact thinking-token budget
        // and inject `</think>` at the exact boundary so visible answer generation begins cleanly.
        let (take, close_now) = a.turn_pipe.accept_thinking_step_with_watch_1755(a.cur, &[]);
        if close_now {
            if serve_q4_u64_eq_1170_ir(take as u64, 1) {
                a.turn_pipe.observe_tool_token(a.cur);
                if a.events.send(Q4Event::Token(a.cur)).is_err() {
                    return false;
                }
                a.emitted += 1;
                a.turn_pipe.generated_tokens = a.emitted;
                if serve_q4_emitted_reached_limit_1170_ir(a.emitted as u64, a.max_new as u64) {
                    let _ = a.events.send(Q4Event::Done(false));
                    return false;
                }
                a.hist.push(a.cur);
            }
            a.cur = QWEN_TOK_THINK_CLOSE;
            a.in_thinking = false;
            a.turn_pipe.dialect.in_thinking = false;
            // Issue #897: lock out `<think>` re-entry on this slot once its budget closes!
            a.forbid_thinking = true;
            a.turn_pipe.forbid_thinking = true;
        }
    }
    a.turn_pipe.observe_tool_token(a.cur);
    if a.events.send(Q4Event::Token(a.cur)).is_err() {
        return false;
    }
    a.emitted += 1;
    a.turn_pipe.generated_tokens = a.emitted;
    if serve_q4_emitted_reached_limit_1170_ir(a.emitted as u64, a.max_new as u64) {
        let _ = a.events.send(Q4Event::Done(false));
        return false;
    }
    true
}

fn q4_spec_draft_cap_1210(a: &Q4Active) -> usize {
    if a.turn_pipe.is_tool_forcing_active() {
        return 0;
    }
    let rem_new = a.max_new.saturating_sub(a.emitted) as u64;
    let rem_budget = a.turn_pipe.budget_guard.remaining_thinking();
    spec_effective_draft_cap_1210_ir(
        7,
        rem_new,
        a.in_thinking,
        rem_budget.is_some(),
        rem_budget.unwrap_or(0) as u64,
    ) as usize
}

/// Consumes a speculative block, halting immediately on `!alive` or `ReasoningBudgetGuard`
/// `close_now` so neither post-stop tokens nor post-`</think>` thinking tokens leak (`#1210`).
/// Returns `(alive, closed_mid_block, stopped_mid_block)`.
fn q4_consume_spec_block_1210(
    a: &mut Q4Active,
    emitted_toks: &[u32],
    was_thinking: bool,
    advance_grammar_on_exit: bool,
) -> (bool, bool, bool) {
    let mut alive = true;
    let mut closed_mid_block = false;
    let mut stopped_mid_block = false;
    let mut ti = 0usize;
    while serve_q4_cursor_has_pending_1170_ir(ti as u64, emitted_toks.len() as u64) {
        let nt = emitted_toks[ti];
        let prev_forbid = a.forbid_thinking;
        a.hist.push(a.cur);
        a.cur = nt;
        if !emit_q4(a) {
            alive = false;
            stopped_mid_block = ti + 1 < emitted_toks.len();
            break;
        }
        if !prev_forbid && a.forbid_thinking {
            if ti + 1 < emitted_toks.len() {
                closed_mid_block = true;
            }
            break;
        }
        if advance_grammar_on_exit
            && was_thinking
            && !a.in_thinking
            && !serve_q4_u64_eq_1170_ir(nt as u64, QWEN_TOK_THINK_CLOSE as u64)
        {
            a.rf_arbiter.observe_committed_token(
                &mut a.grammar,
                nt,
                false,
                &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
            );
        }
        ti += 1;
    }
    (alive, closed_mid_block, stopped_mid_block)
}

fn q4_release_slot_after_spec_1210(
    cache: &mut Q4SlotCacheManager,
    gpu: &Qwen4GpuEngine,
    slot: usize,
    hist: Vec<u32>,
    closed_mid_block: bool,
    stopped_mid_block: bool,
) {
    if spec_tail_cache_eligible_1210_ir(
        gpu.slot_pos(slot) as u64,
        hist.len() as u64,
        closed_mid_block,
        stopped_mid_block,
    ) {
        cache.release_completed(gpu, slot, hist);
    } else {
        cache.clear_live_split_1193_provenance(slot);
        cache.gdn_store.purge_slot(slot);
        cache.slots.release_free(slot);
    }
}

pub struct Qwen4BatchServingBackend {
    jobs: Mutex<Sender<Q4Job>>,
    tok: Arc<QwenBpeTokenizer>,
    grammar_vocab: leansonic_core::grammar::SharedGrammarVocab,
    default_script_filter: leansonic_core::serving::ScriptFilterMode,
    script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
    device_name: String,
    n_slots: usize,
    max_ctx: usize,
    default_effort: String,
    yield_cfg: PrefillYieldConfig,
    yield_stats: Arc<Mutex<PrefillYieldStats>>,
    prefix_cache: Mutex<PrefixTokenCache>,
}

impl Qwen4BatchServingBackend {
    #[allow(dead_code)]
    pub fn start(
        gpu: Qwen4GpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        n_slots: usize,
        yield_cfg: PrefillYieldConfig,
        prompt_park_gib: Option<usize>,
    ) -> Result<Arc<Self>, String> {
        Self::start_with_disk_park(
            gpu,
            tok,
            default_effort,
            n_slots,
            yield_cfg,
            prompt_park_gib,
            PromptParkMode::Auto,
            None,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_with_disk_park(
        gpu: Qwen4GpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        n_slots: usize,
        yield_cfg: PrefillYieldConfig,
        prompt_park_gib: Option<usize>,
        park_mode: PromptParkMode,
        park_disk_dir: Option<&str>,
        park_disk_budget_bytes: usize,
    ) -> Result<Arc<Self>, String> {
        Self::start_with_disk_park_and_script_filter(
            gpu,
            tok,
            default_effort,
            n_slots,
            yield_cfg,
            prompt_park_gib,
            park_mode,
            park_disk_dir,
            park_disk_budget_bytes,
            leansonic_core::serving::ScriptFilterMode::Off,
            Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_with_disk_park_and_script_filter(
        mut gpu: Qwen4GpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        n_slots: usize,
        yield_cfg: PrefillYieldConfig,
        prompt_park_gib: Option<usize>,
        park_mode: PromptParkMode,
        park_disk_dir: Option<&str>,
        park_disk_budget_bytes: usize,
        default_script_filter: leansonic_core::serving::ScriptFilterMode,
        script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
    ) -> Result<Arc<Self>, String> {
        let n_slots = n_slots.clamp(2, 32);
        gpu.init_slots(n_slots)?;
        let device_name = gpu.ctx.device_name.clone();
        let max_ctx = gpu.max_ctx;
        let park_budget_bytes = resolve_prompt_park_budget_bytes(prompt_park_gib);
        // Validate & open StreamingDiskParkStore upfront so tmpfs/ramfs fails closed immediately (`#846`).
        let disk_park = match park_disk_dir {
            Some(dir) => Some(StreamingDiskParkStore::open_checked(
                dir,
                park_disk_budget_bytes,
                MAX_EVICT_STAGING_BYTES,
                100,
                false,
            )?),
            None => None,
        };
        let (tx, rx) = mpsc::channel::<Q4Job>();
        let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let stats_bg = Arc::clone(&yield_stats);
        let tok = Arc::new(tok);
        let tok_bg = Arc::clone(&tok);
        let grammar_vocab =
            leansonic_core::grammar::SharedGrammarVocab::from_vocab_with_special_mask(
                leansonic_core::qwen4_gpu::Q4_VOCAB,
                |id| tok.is_special_token(id),
                |_| false,
                |id| tok.decode_token_bytes(id),
            );
        thread::spawn(move || {
            let _ = qwen4_scheduler(
                gpu,
                tok_bg,
                rx,
                n_slots,
                yield_cfg,
                park_budget_bytes,
                park_mode,
                disk_park,
                stats_bg,
            );
        });
        Ok(Arc::new(Self {
            jobs: Mutex::new(tx),
            tok,
            grammar_vocab,
            default_script_filter,
            script_bitsets,
            device_name,
            n_slots,
            max_ctx,
            default_effort,
            yield_cfg,
            yield_stats,
            prefix_cache: Mutex::new(PrefixTokenCache::new(64, max_ctx.saturating_mul(8))),
        }))
    }

    /// Encode request turns via `PrefixTokenCache`; `req.message_tool_calls` already carries
    /// exact-match `written_params` applied by the single HTTP-layer `WrittenToolCallCache` (`#946`).
    fn encode_request_turns(&self, req: &GenerationRequest, effort: &str) -> Vec<u32> {
        let mut tools_sys = String::new();
        let turns = req.structured_turns_with_tools(&mut tools_sys);
        match self.prefix_cache.lock() {
            Ok(mut cache) => self
                .tok
                .encode_qwen4_chat_turns_structured_cached(&mut cache, &turns, effort),
            Err(_) => self.tok.encode_qwen4_chat_turns_structured(&turns, effort),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn qwen4_scheduler(
    gpu: Qwen4GpuEngine,
    tok: Arc<QwenBpeTokenizer>,
    rx: Receiver<Q4Job>,
    n_slots: usize,
    yield_cfg: PrefillYieldConfig,
    park_budget_bytes: usize,
    park_mode: PromptParkMode,
    disk_park: Option<StreamingDiskParkStore>,
    yield_stats: Arc<Mutex<PrefillYieldStats>>,
) -> (Qwen4GpuEngine, Q4SlotCacheManager) {
    let mut cache = Q4SlotCacheManager::new(
        n_slots,
        park_budget_bytes,
        gpu.kv_is_nvfp4(),
        gpu.kv_mode_label(),
    );
    cache.park_mode = park_mode;
    cache.is_integrated_gpu = gpu
        .ctx
        .device_attr(leansonic_core::cuda_ffi::CU_DEVICE_ATTRIBUTE_INTEGRATED)
        .unwrap_or(0)
        != 0;
    cache.disk_park = disk_park;
    qwen4_scheduler_with_cache(gpu, cache, tok, rx, yield_cfg, yield_stats)
}

#[inline]
fn apply_q4_slot_effective_bitset_1685(
    gpu: &mut Qwen4GpuEngine,
    slot: usize,
    base: Option<&leansonic_core::grammar::AllowBitset>,
    sf: &leansonic_core::serving::TurnScriptFilter,
) {
    match (base, sf.active_bitset()) {
        (Some(b), Some(s)) => {
            let eff = b.intersect_if_nonempty(s);
            let _ = gpu.set_slot_allow_bitset(slot, &eff);
        }
        (Some(b), None) => {
            let _ = gpu.set_slot_allow_bitset(slot, b);
        }
        (None, Some(s)) => {
            let _ = gpu.set_slot_allow_bitset(slot, s);
        }
        (None, None) => {
            gpu.clear_slot_allow_bitset(slot);
        }
    }
}

fn qwen4_scheduler_with_cache(
    mut gpu: Qwen4GpuEngine,
    mut cache: Q4SlotCacheManager,
    tok: Arc<QwenBpeTokenizer>,
    rx: Receiver<Q4Job>,
    yield_cfg: PrefillYieldConfig,
    yield_stats: Arc<Mutex<PrefillYieldStats>>,
) -> (Qwen4GpuEngine, Q4SlotCacheManager) {
    let mut active: Vec<Q4Active> = Vec::new();
    let mut pending: Vec<Q4PendingPrefill> = Vec::new();
    let mut waiting_followers: Vec<Q4WaitingFollower> = Vec::new();
    let mut next_leader_gen: u64 = 1;
    let mut spec_mode = BatchSpecMode::Shared;
    let chunk_size = yield_cfg.chunk_rows.max(1);
    let mut slot_sfs: Vec<leansonic_core::serving::TurnScriptFilter> = (0..32)
        .map(|_| leansonic_core::serving::TurnScriptFilter::disabled())
        .collect();
    let mut slot_static_bs: Vec<Option<leansonic_core::grammar::AllowBitset>> =
        (0..32).map(|_| None).collect();

    // Issue `#1670` (`basalt#5410`): Lazy-spawned background NVMe disk-park restore channel & state.
    // `C = 1` solo (`active.is_empty()`) never spawns the worker thread (`0%` solo overhead).
    struct Q4InFlightDiskRestore1670 {
        restore_id: u64,
        job: Q4Job,
        holdback_bytes: usize,
        ram_peek_len_1466: usize,
        prefer_disk_1466: bool,
    }
    struct Q4CompletedDiskRestore1670 {
        job: Q4Job,
        restored_opt: Option<(
            usize,
            leansonic_core::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        queued_holdback_bytes: usize,
        ram_peek_len_1466: usize,
        prefer_disk_1466: bool,
    }
    let (disk_restore_res_tx, disk_restore_res_rx) = std::sync::mpsc::channel::<(
        u64,
        leansonic_core::nvme_prefix_cache::DiskRestorePayload1670,
    )>();
    let mut disk_restore_req_tx: Option<
        std::sync::mpsc::Sender<(
            u64,
            leansonic_core::nvme_prefix_cache::DiskRestoreTicket1670,
        )>,
    > = None;
    let mut next_disk_restore_id: u64 = 1;
    let mut in_flight_disk_restores: Vec<Q4InFlightDiskRestore1670> = Vec::new();
    let mut completed_disk_restores: Vec<Q4CompletedDiskRestore1670> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn try_offload_wf_disk_restore_1670(
        wf: Q4WaitingFollower,
        active_busy_slots: usize,
        cache: &mut Q4SlotCacheManager,
        gpu: &Qwen4GpuEngine,
        tok: &QwenBpeTokenizer,
        disk_restore_req_tx: &mut Option<
            std::sync::mpsc::Sender<(
                u64,
                leansonic_core::nvme_prefix_cache::DiskRestoreTicket1670,
            )>,
        >,
        disk_restore_res_tx: &std::sync::mpsc::Sender<(
            u64,
            leansonic_core::nvme_prefix_cache::DiskRestorePayload1670,
        )>,
        next_disk_restore_id: &mut u64,
        in_flight_disk_restores: &mut Vec<Q4InFlightDiskRestore1670>,
    ) -> Result<(), Box<Q4WaitingFollower>> {
        if active_busy_slots > 0 {
            if let Some((ticket, ram_peek_len_1466, prefer_disk_1466)) = cache
                .try_prepare_async_disk_restore_1670(
                    gpu,
                    &wf.job.prompt,
                    Some(tok),
                    active_busy_slots,
                )
            {
                let req_tx = disk_restore_req_tx.get_or_insert_with(|| {
                    let (tx, worker_rx) = std::sync::mpsc::channel::<(
                        u64,
                        leansonic_core::nvme_prefix_cache::DiskRestoreTicket1670,
                    )>();
                    let res_tx = disk_restore_res_tx.clone();
                    std::thread::Builder::new()
                        .name("q4-nvme-restore-1670".to_string())
                        .spawn(move || {
                            while let Ok((rid, tkt)) = worker_rx.recv() {
                                let payload = tkt.execute_blocking();
                                if res_tx.send((rid, payload)).is_err() {
                                    break;
                                }
                            }
                        })
                        .expect("spawn q4-nvme-restore-1670 worker");
                    tx
                });
                let rid = *next_disk_restore_id;
                *next_disk_restore_id = next_disk_restore_id.wrapping_add(1).max(1);
                let holdback_bytes = ticket.expected_host_bytes;
                if req_tx.send((rid, ticket)).is_ok() {
                    in_flight_disk_restores.push(Q4InFlightDiskRestore1670 {
                        restore_id: rid,
                        job: wf.job,
                        holdback_bytes,
                        ram_peek_len_1466,
                        prefer_disk_1466,
                    });
                    return Ok(());
                } else {
                    let dummy = leansonic_core::nvme_prefix_cache::DiskRestorePayload1670 {
                        session_id: 0,
                        base_session_id: None,
                        expected_len: 0,
                        eff_prompt: None,
                        retained_disk_bytes: 0,
                        expected_host_bytes: holdback_bytes,
                        outcome: Err("async disk restore worker closed".to_string()),
                    };
                    let _ = cache.finalize_async_disk_restore_payload_1670(dummy, holdback_bytes);
                }
            }
        }
        Err(Box::new(wf))
    }

    loop {
        // Issue #714 + #829: Purge cancelled pending/active slots and disconnected pre-slot
        // followers BEFORE admission so a cancelled leader is immediately replaced on the same tick.
        waiting_followers.retain(|wf| !wf.job.cancel.load(Ordering::Relaxed));

        let mut live_pending = Vec::with_capacity(pending.len());
        for p in pending.drain(..) {
            if p.cancel.load(Ordering::Relaxed) {
                cache.clear_live_split_1193_provenance(p.slot);
                if serve_q4_len_non_zero_1170_ir(p.cursor as u64)
                    && serve_q4_u64_eq_1170_ir(gpu.slot_pos(p.slot) as u64, p.cursor as u64)
                {
                    cache
                        .slots
                        .release_cached(p.slot, p.prompt[..p.cursor].to_vec());
                } else if serve_q4_len_non_zero_1170_ir(p.completed_chunks as u64)
                    && serve_q4_u64_eq_1170_ir(
                        gpu.slot_pos(p.slot) as u64,
                        p.completed_chunks
                            .saturating_mul(chunk_size)
                            .min(p.prompt.len()) as u64,
                    )
                {
                    cache.slots.release_cancelled_prefix_checkpoint(
                        p.slot,
                        &p.prompt,
                        p.completed_chunks,
                        chunk_size,
                    );
                } else {
                    cache.release_error(p.slot);
                }
            } else {
                live_pending.push(p);
            }
        }
        pending = live_pending;

        let mut live_active = Vec::with_capacity(active.len());
        for a in active.drain(..) {
            if a.cancel.load(Ordering::Relaxed) {
                let _ = spec_mode.demote_to_shared(&mut gpu);
                cache.release_completed(&gpu, a.slot, a.hist);
            } else {
                live_active.push(a);
            }
        }
        active = live_active;

        // Issue `#1670` Phase C1: Drain completed background NVMe restores, immediately unpinning
        // `.evict.bin` entries and releasing ticket RAM holdbacks (even if the client disconnected).
        while let Ok((done_id, payload)) = disk_restore_res_rx.try_recv() {
            if let Some(pos) = in_flight_disk_restores
                .iter()
                .position(|r| r.restore_id == done_id)
            {
                let inflight = in_flight_disk_restores.remove(pos);
                let restored_opt = cache
                    .finalize_async_disk_restore_payload_1670(payload, inflight.holdback_bytes);
                if inflight.job.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let queued_holdback_bytes = restored_opt
                    .as_ref()
                    .map_or(0, |(_, snap, _)| snap.resident_bytes());
                if queued_holdback_bytes > 0 {
                    cache
                        .park_pool
                        .reserve_async_restore_holdback_1670(queued_holdback_bytes);
                }
                completed_disk_restores.push(Q4CompletedDiskRestore1670 {
                    job: inflight.job,
                    restored_opt,
                    queued_holdback_bytes,
                    ram_peek_len_1466: inflight.ram_peek_len_1466,
                    prefer_disk_1466: inflight.prefer_disk_1466,
                });
            }
        }

        // Purge any cancelled queued completed restores while releasing their host-RAM holdback.
        let mut live_completed_restores = Vec::with_capacity(completed_disk_restores.len());
        for cr in completed_disk_restores.drain(..) {
            if cr.job.cancel.load(Ordering::Relaxed) {
                if cr.queued_holdback_bytes > 0 {
                    cache
                        .park_pool
                        .release_async_restore_holdback_1670(cr.queued_holdback_bytes);
                }
            } else {
                live_completed_restores.push(cr);
            }
        }
        completed_disk_restores = live_completed_restores;

        // Collect queued incoming requests (block only when completely idle).
        let mut incoming: Vec<Q4Job> = Vec::new();
        if !serve_q4_len_non_zero_1170_ir(active.len() as u64)
            && !serve_q4_len_non_zero_1170_ir(pending.len() as u64)
            && !serve_q4_len_non_zero_1170_ir(waiting_followers.len() as u64)
            && completed_disk_restores.is_empty()
        {
            if in_flight_disk_restores.is_empty() {
                match rx.recv() {
                    Ok(j) => incoming.push(j),
                    Err(_) => return (gpu, cache),
                }
            } else {
                match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                    Ok(j) => incoming.push(j),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        while !in_flight_disk_restores.is_empty() {
                            match disk_restore_res_rx.recv() {
                                Ok((done_id, payload)) => {
                                    if let Some(pos) = in_flight_disk_restores
                                        .iter()
                                        .position(|r| r.restore_id == done_id)
                                    {
                                        let inflight = in_flight_disk_restores.remove(pos);
                                        let _ = cache.finalize_async_disk_restore_payload_1670(
                                            payload,
                                            inflight.holdback_bytes,
                                        );
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        return (gpu, cache);
                    }
                }
            }
        }
        while serve_q4_cursor_has_pending_1170_ir(incoming.len() as u64, 256) {
            match rx.try_recv() {
                Ok(j) => incoming.push(j),
                Err(_) => break,
            }
        }

        // Issue #1075: Pre-slot bimodal cold leader swap (zero added wait, strictly before any
        // slot acquire or PromptMeta event). Fires ONLY for a completely cold idle batch of
        // 4..=16 requests fitting in Free slots with zero cancellations, zero warm 0-ULP cache
        // hits, zero interior edit boundaries, ExactFp32 share, and #1045 two-stage enabled.
        if cache.bimodal_leader_swap_1075_enabled
            && cache.single_flight_enabled
            && cache.single_flight_mode != SingleFlightPosMode::LegacyUnaligned
            && serve_q4_len_non_zero_1170_ir(cache.two_stage_single_flight_min_gap as u64)
            && cache.single_flight_share_gdn_mode() == GdnRestQuantMode::ExactFp32
            && serve_q4_len_non_zero_1170_ir(cache.gdn_store.max_entries() as u64)
            && !serve_q4_len_non_zero_1170_ir(active.len() as u64)
            && !serve_q4_len_non_zero_1170_ir(pending.len() as u64)
            && !serve_q4_len_non_zero_1170_ir(waiting_followers.len() as u64)
            && (4..=16).contains(&incoming.len())
        {
            let free_slots = cache.slots.free_slot_count();
            if serve_q4_u64_ge_1170_ir(free_slots as u64, incoming.len() as u64) {
                let t_eval = Instant::now();
                let cur_max_b = gpu.prefill_max_b();
                let cur_loops = gpu.active_loop_passes();
                let all_clean_cold = incoming.iter().all(|j| {
                    !j.cancel.load(Ordering::Relaxed)
                        && cache.peek_best_zero_ulp_reuse_len(
                            &j.prompt,
                            cur_max_b as u64,
                            Some(tok.as_ref()),
                            |slot_id| gpu.slot_has_decode_tokens(slot_id),
                        ) == 0
                        && (cache.ram_bypass_single_flight_delta_1112 == 0
                            || cache.peek_ram_zero_ulp_reuse_len(
                                &j.prompt,
                                cur_max_b as u64,
                                cur_loops,
                                Some(tok.as_ref()),
                            ) == 0)
                        && cache.recommended_interior_ckpt(&j.prompt, 0).is_none()
                });
                if all_clean_cold {
                    let prompt_refs: Vec<&[u32]> =
                        incoming.iter().map(|j| j.prompt.as_slice()).collect();
                    cache.bimodal_leader_swap_evals_1075 =
                        cache.bimodal_leader_swap_evals_1075.saturating_add(1);
                    if should_swap_cold_bimodal_leader_1075(
                        &prompt_refs,
                        free_slots,
                        cur_max_b,
                        cache.two_stage_single_flight_min_gap,
                        true,
                    ) {
                        incoming.swap(0, 1);
                        cache.bimodal_leader_swaps_1075 =
                            cache.bimodal_leader_swaps_1075.saturating_add(1);
                    }
                }
                cache.bimodal_leader_swap_eval_ns_1075 = cache
                    .bimodal_leader_swap_eval_ns_1075
                    .saturating_add(t_eval.elapsed().as_nanos() as u64);
            }
        }

        // Issue #829 + #1058 + #1045 (Single-Flight Cold-Prefix Coalescing & Pre-Slot Queue):
        // Re-evaluate `waiting_followers` first (for immediate wakeup/promotion), then `incoming`.
        let mut candidates: Vec<Q4WaitingFollower> =
            Vec::with_capacity(waiting_followers.len() + incoming.len());
        candidates.append(&mut waiting_followers);
        candidates.extend(incoming.into_iter().map(|job| Q4WaitingFollower {
            job,
            wait_stage2: None,
            stage2_done: false,
            ram_bypass_defer_leader_gen: None,
        }));

        // Same-round cold followers matching a cold pending leader (resolved after admitting any
        // new leaders in this round so bimodal #1045 detection is order-independent within a batch).
        let mut round_cold_followers: Vec<(Q4WaitingFollower, u64, usize)> = Vec::new();
        let mut round_retry_now: Vec<Q4WaitingFollower> = Vec::new();
        let mut reserved_ram_bypasses_round: usize = 0;

        for mut wf in candidates {
            if wf.job.cancel.load(Ordering::Relaxed) {
                continue;
            }
            // Issue #1112: 1-tick leader-TTFT deferral guard — hold the RAM-bypassing follower
            // strictly while the same-round head leader is still at `cursor == 0` and live, then
            // release immediately to acquire a Free slot and restore from RAM without re-waiting.
            let mut skip_single_flight_now = false;
            if let Some(exp_gen) = wf.ram_bypass_defer_leader_gen {
                let leader_still_cursor_zero = pending
                    .iter()
                    .any(|l| l.leader_gen == exp_gen && l.cursor == 0);
                let leader_cancelled = pending
                    .iter()
                    .any(|l| l.leader_gen == exp_gen && l.cancel.load(Ordering::Relaxed));
                if leansonic_core::generated_low_ir::should_keep_deferring_ram_bypass_1112_ir(
                    leader_still_cursor_zero,
                    leader_cancelled,
                ) {
                    reserved_ram_bypasses_round = reserved_ram_bypasses_round.saturating_add(1);
                    waiting_followers.push(wf);
                    continue;
                }
                wf.ram_bypass_defer_leader_gen = None;
                skip_single_flight_now = true;
            }
            // Issue #1045: Pre-slot Stage 2 wait check — guarded by Lean 4 LowRustIR
            // `should_keep_waiting_stage2_1045_ir` (leader_gen match, armed, exact IDs, no cancel,
            // no re-wait, cursor < k2 < lens). Holds 0 reserved GPU slots while waiting.
            if let Some((exp_gen, target_k2)) = wf.wait_stage2 {
                let keep_waiting = pending.iter().any(|leader| {
                    if !serve_q4_u64_eq_1170_ir(leader.leader_gen, exp_gen) {
                        return false;
                    }
                    let armed = leader.share_ckpt_pos_stage2 == Some(target_k2);
                    let prefix_ok = leader.prompt.len() > target_k2
                        && wf.job.prompt.len() > target_k2
                        && leader.prompt[..target_k2] == wf.job.prompt[..target_k2];
                    leansonic_core::generated_low_ir::should_keep_waiting_stage2_1045_ir(
                        leader.cursor as u64,
                        target_k2 as u64,
                        leader.prompt.len() as u64,
                        wf.job.prompt.len() as u64,
                        leader.leader_gen,
                        exp_gen,
                        armed,
                        prefix_ok,
                        leader.cancel.load(Ordering::Relaxed),
                        wf.stage2_done,
                    )
                });
                if keep_waiting {
                    waiting_followers.push(wf);
                    continue;
                }
                wf.wait_stage2 = None;
                wf.stage2_done = true;
            }

            if !skip_single_flight_now
                && !wf.stage2_done
                && cache.single_flight_enabled
                && serve_q4_u64_ge_1170_ir(
                    wf.job.prompt.len() as u64,
                    COLD_PREFIX_SHARE_MIN_TOKENS as u64,
                )
            {
                if cache.single_flight_mode == SingleFlightPosMode::LegacyUnaligned {
                    let existing_reuse =
                        cache.peek_best_reuse_len(&wf.job.prompt, Some(tok.as_ref()));
                    if serve_q4_u64_eq_1170_ir(existing_reuse as u64, 0) {
                        let mut best_leader: Option<(usize, usize)> = None;
                        let mut idx = 0usize;
                        while serve_q4_cursor_has_pending_1170_ir(idx as u64, pending.len() as u64)
                        {
                            let leader = &pending[idx];
                            let max_strict = leader
                                .prompt
                                .len()
                                .saturating_sub(1)
                                .min(wf.job.prompt.len().saturating_sub(1));
                            let lcp =
                                StickySlotTable::common_prefix_len(&leader.prompt, &wf.job.prompt)
                                    .min(max_strict);
                            if should_coalesce_cold_follower(
                                wf.job.prompt.len(),
                                existing_reuse,
                                lcp,
                                COLD_PREFIX_SHARE_MIN_TOKENS,
                            ) && serve_q4_cursor_has_pending_1170_ir(
                                leader.cursor as u64,
                                lcp as u64,
                            ) && best_leader.is_none_or(|(_, best_l)| lcp > best_l)
                            {
                                best_leader = Some((idx, lcp));
                            }
                            idx += 1;
                        }
                        if let Some((leader_idx, lcp)) = best_leader {
                            let lp = &mut pending[leader_idx];
                            lp.share_ckpt_pos =
                                Some(lp.share_ckpt_pos.map_or(lcp, |old| old.min(lcp)));
                            lp.share_ckpt_exact_fp32 = false;
                            waiting_followers.push(wf);
                            continue;
                        }
                    }
                } else {
                    // Issue #1058 + #1045: Pre-wait 0-ULP-aligned shared prefix boundary selection.
                    // Requires cold leader (cursor == 0, no other edit boundary), positive
                    // checkpoint budget, and ExactFp32 share mode passing #1032.
                    let cur_max_b = gpu.prefill_max_b();
                    let existing_reuse = cache.peek_best_zero_ulp_reuse_len(
                        &wf.job.prompt,
                        cur_max_b as u64,
                        Some(tok.as_ref()),
                        |slot_id| gpu.slot_has_decode_tokens(slot_id),
                    );
                    let share_is_fp32 =
                        cache.single_flight_share_gdn_mode() == GdnRestQuantMode::ExactFp32;
                    if serve_q4_u64_eq_1170_ir(existing_reuse as u64, 0)
                        && share_is_fp32
                        && serve_q4_len_non_zero_1170_ir(cache.gdn_store.max_entries() as u64)
                    {
                        let mut best_leader: Option<(u64, usize, usize)> = None;
                        let mut li = 0usize;
                        while serve_q4_cursor_has_pending_1170_ir(li as u64, pending.len() as u64) {
                            let leader = &pending[li];
                            if !serve_q4_u64_eq_1170_ir(leader.cursor as u64, 0)
                                || leader.interior_ckpt_pos.is_some()
                            {
                                li += 1;
                                continue;
                            }
                            let max_strict = leader
                                .prompt
                                .len()
                                .saturating_sub(1)
                                .min(wf.job.prompt.len().saturating_sub(1));
                            let lcp =
                                StickySlotTable::common_prefix_len(&leader.prompt, &wf.job.prompt)
                                    .min(max_strict);
                            if !serve_q4_u64_ge_1170_ir(
                                lcp as u64,
                                COLD_PREFIX_SHARE_MIN_TOKENS as u64,
                            ) {
                                li += 1;
                                continue;
                            }
                            let pair_k =
                                leansonic_core::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
                                    leader.prompt.len() as u64,
                                    wf.job.prompt.len() as u64,
                                    lcp as u64,
                                    cur_max_b as u64,
                                    true,
                                ) as usize;
                            if serve_q4_u64_ge_1170_ir(
                                pair_k as u64,
                                COLD_PREFIX_SHARE_MIN_TOKENS as u64,
                            ) && serve_q4_cursor_has_pending_1170_ir(
                                leader.cursor as u64,
                                pair_k as u64,
                            ) && best_leader.is_none_or(|(_, best_k, _)| pair_k > best_k)
                            {
                                best_leader = Some((leader.leader_gen, pair_k, lcp));
                            }
                            li += 1;
                        }
                        if let Some((leader_gen, best_k, lcp)) = best_leader {
                            // Issue #1112: Do not route a follower that can restore a strictly
                            // longer `#1098`+`#1032`-qualified snapshot `R >= best_k + Δ` from RAM
                            // into a shorter cold single-flight wait `best_k`.
                            let cur_loops = gpu.active_loop_passes();
                            let free_slots = cache.slots.free_slot_count();
                            let has_free_slot = free_slots > reserved_ram_bypasses_round;
                            let ram_reuse_len = if has_free_slot
                                && serve_q4_len_non_zero_1170_ir(
                                    cache.ram_bypass_single_flight_delta_1112 as u64,
                                )
                                && serve_q4_cursor_has_pending_1170_ir(
                                    reserved_ram_bypasses_round as u64,
                                    cache.park_pool.len() as u64,
                                ) {
                                cache.peek_ram_zero_ulp_reuse_len(
                                    &wf.job.prompt,
                                    cur_max_b as u64,
                                    cur_loops,
                                    Some(tok.as_ref()),
                                )
                            } else {
                                0
                            };
                            let vmm_policy_ok =
                                !gpu.vmm_cow_enabled() || cache.ram_bypass_allow_vmm_1112;
                            if leansonic_core::generated_low_ir::should_bypass_single_flight_for_ram_1112_ir(
                                existing_reuse as u64,
                                has_free_slot,
                                vmm_policy_ok,
                                ram_reuse_len as u64,
                                best_k as u64,
                                cache.ram_bypass_single_flight_delta_1112 as u64,
                            ) {
                                cache.ram_bypass_single_flight_hits_1112 =
                                    cache.ram_bypass_single_flight_hits_1112.saturating_add(1);
                                if cache.ram_bypass_defer_after_leader_1112 {
                                    reserved_ram_bypasses_round =
                                        reserved_ram_bypasses_round.saturating_add(1);
                                    wf.ram_bypass_defer_leader_gen = Some(leader_gen);
                                    waiting_followers.push(wf);
                                    continue;
                                }
                            } else {
                                round_cold_followers.push((wf, leader_gen, lcp));
                                continue;
                            }
                        }
                    }
                }
            }
            let wf = match try_offload_wf_disk_restore_1670(
                wf,
                active.len() + pending.len(),
                &mut cache,
                &gpu,
                tok.as_ref(),
                &mut disk_restore_req_tx,
                &disk_restore_res_tx,
                &mut next_disk_restore_id,
                &mut in_flight_disk_restores,
            ) {
                Ok(()) => continue,
                Err(wf_box) => *wf_box,
            };
            if !cache.slots.has_available() {
                waiting_followers.push(wf);
                continue;
            }
            let job = wf.job;
            match cache.acquire_and_prepare_respelled(&mut gpu, &job.prompt, Some(tok.as_ref())) {
                Ok((slot, mut reuse_len, eff_opt)) => {
                    let mut job_max_new = job.max_new;
                    let is_exact_id = eff_opt.is_none();
                    let eff_prompt = match eff_opt {
                        Some(eff) => {
                            if let Some(clamped) =
                                clamp_respelled_max_new(eff.len(), job_max_new, gpu.max_ctx)
                            {
                                job_max_new = clamped;
                                eff
                            } else {
                                // Fail-closed: respelled prompt itself reaches/exceeds max_ctx -> cold reset.
                                cache.gdn_store.purge_slot(slot);
                                if let Err(e) = gpu.reset_slot(slot) {
                                    let _ = job.events.send(Q4Event::Error(e));
                                    cache.release_error(slot);
                                    continue;
                                }
                                reuse_len = 0;
                                job.prompt
                            }
                        }
                        None => job.prompt,
                    };
                    // Issue #1031: Finalize actually skipped prompt tokens after restore & length
                    // re-validation using pure CPU slot metadata (zero GPU sync). Fail-closed on
                    // any position/length mismatch so `cached_tokens` matches the exact skipped prefix.
                    let cached_tokens = OpenAiUsage::finalize_cached_prompt_tokens(
                        eff_prompt.len(),
                        reuse_len,
                        gpu.slot_pos(slot),
                    );
                    if serve_q4_len_non_zero_1170_ir(reuse_len as u64)
                        && serve_q4_u64_eq_1170_ir(cached_tokens as u64, 0)
                    {
                        cache.gdn_store.purge_slot(slot);
                        if let Err(e) = gpu.reset_slot(slot) {
                            let _ = job.events.send(Q4Event::Error(e));
                            cache.release_error(slot);
                            continue;
                        }
                        reuse_len = 0;
                    }
                    let _ = job.events.send(Q4Event::PromptMeta {
                        prompt_tokens: eff_prompt.len(),
                        cached_tokens,
                    });
                    let interior_ckpt_pos = cache.recommended_interior_ckpt(&eff_prompt, reuse_len);
                    let leader_gen = next_leader_gen;
                    next_leader_gen = next_leader_gen.wrapping_add(1).max(1);
                    let tail_only_prefill = is_exact_id
                        && cache.live_tail_only_prefill_1207
                        && !gpu.loop_active()
                        && !gpu.bounded_kv_active()
                        && !gpu.has_mtp()
                        && reuse_len > 0
                        && eff_prompt.len() > reuse_len
                        && eff_prompt.len() - reuse_len <= 2;
                    if slot < slot_sfs.len() {
                        slot_sfs[slot] = job
                            .script_filter
                            .unwrap_or_else(leansonic_core::serving::TurnScriptFilter::disabled);
                        slot_static_bs[slot] = job.static_allow_bitset.clone();
                    }
                    pending.push(Q4PendingPrefill {
                        leader_gen,
                        slot,
                        prompt: eff_prompt,
                        initial_cursor: reuse_len,
                        cursor: reuse_len,
                        has_yielded: false,
                        tail_only_prefill,
                        completed_chunks: reuse_len / chunk_size,
                        interior_ckpt_pos,
                        share_ckpt_pos: None,
                        share_ckpt_pos_stage2: None,
                        share_ckpt_exact_fp32: false,
                        share_follower_lens: Vec::new(),
                        share_stage2_follower_lens: Vec::new(),
                        wait_rounds: 0,
                        max_new: job_max_new,
                        starts_in_thinking: job.starts_in_thinking,
                        forbid_thinking: job.forbid_thinking,
                        static_allow_bitset: job.static_allow_bitset,
                        tool_enforcer: job.tool_enforcer,
                        grammar: job.grammar,
                        rf_arbiter: job.rf_arbiter,
                        reasoning_budget_tokens: job.reasoning_budget_tokens,
                        cancel: job.cancel,
                        events: job.events,
                    });
                }
                Err(e) => {
                    let _ = job.events.send(Q4Event::Error(e));
                }
            }
        }

        // Resolve same-round cold followers per leader (`#1045` bimodal 2-stage + `#1058` 1-stage).
        if serve_q4_len_non_zero_1170_ir(round_cold_followers.len() as u64) {
            let cur_max_b = gpu.prefill_max_b();
            let mut leader_gens: Vec<u64> = Vec::new();
            let mut rci = 0usize;
            while serve_q4_cursor_has_pending_1170_ir(rci as u64, round_cold_followers.len() as u64)
            {
                let lg = round_cold_followers[rci].1;
                if !leader_gens.contains(&lg) {
                    leader_gens.push(lg);
                }
                rci += 1;
            }
            for lg in leader_gens {
                let mut group: Vec<(Q4WaitingFollower, usize)> = Vec::new();
                let mut rest: Vec<(Q4WaitingFollower, u64, usize)> = Vec::new();
                for (wf, f_lg, lcp) in round_cold_followers.drain(..) {
                    if serve_q4_u64_eq_1170_ir(f_lg, lg) {
                        group.push((wf, lcp));
                    } else {
                        rest.push((wf, f_lg, lcp));
                    }
                }
                round_cold_followers = rest;

                let Some(lp) = pending.iter_mut().find(|p| p.leader_gen == lg) else {
                    for (wf, _) in group {
                        round_retry_now.push(wf);
                    }
                    continue;
                };

                // Issue #1045: Try bimodal 2-stage plan when leader has no scheduled share points yet.
                if serve_q4_len_non_zero_1170_ir(cache.two_stage_single_flight_min_gap as u64)
                    && lp.share_ckpt_pos.is_none()
                    && lp.share_ckpt_pos_stage2.is_none()
                {
                    let entries: Vec<(usize, usize)> = group
                        .iter()
                        .map(|(wf, lcp)| (wf.job.prompt.len(), *lcp))
                        .collect();
                    if let Some((k1, k2)) = plan_two_stage_single_flight_1045(
                        lp.prompt.len(),
                        &entries,
                        cur_max_b,
                        cache.two_stage_single_flight_min_gap,
                        true,
                    ) {
                        lp.share_ckpt_pos = Some(k1);
                        lp.share_ckpt_pos_stage2 = Some(k2);
                        lp.share_ckpt_exact_fp32 = true;
                        lp.share_follower_lens.clear();
                        lp.share_stage2_follower_lens.clear();
                        for (mut wf, lcp) in group {
                            lp.share_follower_lens.push(wf.job.prompt.len());
                            if serve_q4_u64_ge_1170_ir(lcp as u64, k2 as u64)
                                && serve_q4_cursor_has_pending_1170_ir(
                                    k2 as u64,
                                    wf.job.prompt.len() as u64,
                                )
                                && serve_q4_cursor_has_pending_1170_ir(
                                    k2 as u64,
                                    lp.prompt.len() as u64,
                                )
                                && lp.prompt[..k2] == wf.job.prompt[..k2]
                            {
                                lp.share_stage2_follower_lens.push(wf.job.prompt.len());
                                wf.wait_stage2 = Some((lp.leader_gen, k2));
                            } else {
                                wf.wait_stage2 = None;
                            }
                            waiting_followers.push(wf);
                        }
                        continue;
                    }
                }

                // Fallback: exact `#1058` single-stage boundary selection (preserves 100% `#1058` behavior).
                for (wf, lcp) in group {
                    let k = if let Some(old_k) = lp.share_ckpt_pos {
                        let upper_h = old_k.min(lcp);
                        let mut lens = Vec::with_capacity(lp.share_follower_lens.len() + 1);
                        lens.extend_from_slice(&lp.share_follower_lens);
                        lens.push(wf.job.prompt.len());
                        select_single_flight_shared_pos_group_1058(
                            lp.prompt.len(),
                            &lens,
                            upper_h,
                            cur_max_b,
                            true,
                        )
                    } else {
                        leansonic_core::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
                            lp.prompt.len() as u64,
                            wf.job.prompt.len() as u64,
                            lcp as u64,
                            cur_max_b as u64,
                            true,
                        ) as usize
                    };
                    if serve_q4_u64_ge_1170_ir(k as u64, COLD_PREFIX_SHARE_MIN_TOKENS as u64)
                        && serve_q4_cursor_has_pending_1170_ir(lp.cursor as u64, k as u64)
                    {
                        lp.share_ckpt_pos = Some(k);
                        lp.share_ckpt_exact_fp32 = true;
                        lp.share_follower_lens.push(wf.job.prompt.len());
                        waiting_followers.push(wf);
                    } else {
                        round_retry_now.push(wf);
                    }
                }
            }
        }
        // Issue `#1670` Phase C2: Admit completed background NVMe restores onto available GPU slots
        // before admitting newly arriving followers so finished off-thread reads start immediately.
        let mut still_waiting_completed = Vec::new();
        for cr in completed_disk_restores.drain(..) {
            if cr.job.cancel.load(Ordering::Relaxed) {
                if cr.queued_holdback_bytes > 0 {
                    cache
                        .park_pool
                        .release_async_restore_holdback_1670(cr.queued_holdback_bytes);
                }
                continue;
            }
            if !cache.slots.has_available() {
                still_waiting_completed.push(cr);
                continue;
            }
            if cr.queued_holdback_bytes > 0 {
                cache
                    .park_pool
                    .release_async_restore_holdback_1670(cr.queued_holdback_bytes);
            }
            let job = cr.job;
            match cache.admit_completed_async_disk_restore_1670(
                &mut gpu,
                &job.prompt,
                Some(tok.as_ref()),
                cr.restored_opt,
                cr.ram_peek_len_1466,
                cr.prefer_disk_1466,
            ) {
                Ok((slot, mut reuse_len, eff_opt)) => {
                    let mut job_max_new = job.max_new;
                    let is_exact_id = eff_opt.is_none();
                    let eff_prompt = match eff_opt {
                        Some(eff) => {
                            if let Some(clamped) =
                                clamp_respelled_max_new(eff.len(), job_max_new, gpu.max_ctx)
                            {
                                job_max_new = clamped;
                                eff
                            } else {
                                cache.gdn_store.purge_slot(slot);
                                if let Err(e) = gpu.reset_slot(slot) {
                                    let _ = job.events.send(Q4Event::Error(e));
                                    cache.release_error(slot);
                                    continue;
                                }
                                reuse_len = 0;
                                job.prompt
                            }
                        }
                        None => job.prompt,
                    };
                    let cached_tokens = OpenAiUsage::finalize_cached_prompt_tokens(
                        eff_prompt.len(),
                        reuse_len,
                        gpu.slot_pos(slot),
                    );
                    if serve_q4_len_non_zero_1170_ir(reuse_len as u64)
                        && serve_q4_u64_eq_1170_ir(cached_tokens as u64, 0)
                    {
                        cache.gdn_store.purge_slot(slot);
                        if let Err(e) = gpu.reset_slot(slot) {
                            let _ = job.events.send(Q4Event::Error(e));
                            cache.release_error(slot);
                            continue;
                        }
                        reuse_len = 0;
                    }
                    let _ = job.events.send(Q4Event::PromptMeta {
                        prompt_tokens: eff_prompt.len(),
                        cached_tokens,
                    });
                    let interior_ckpt_pos = cache.recommended_interior_ckpt(&eff_prompt, reuse_len);
                    let leader_gen = next_leader_gen;
                    next_leader_gen = next_leader_gen.wrapping_add(1).max(1);
                    let tail_only_prefill = is_exact_id
                        && cache.live_tail_only_prefill_1207
                        && !gpu.loop_active()
                        && !gpu.bounded_kv_active()
                        && !gpu.has_mtp()
                        && reuse_len > 0
                        && eff_prompt.len() > reuse_len
                        && eff_prompt.len() - reuse_len <= 2;
                    if slot < slot_sfs.len() {
                        slot_sfs[slot] = job
                            .script_filter
                            .unwrap_or_else(leansonic_core::serving::TurnScriptFilter::disabled);
                        slot_static_bs[slot] = job.static_allow_bitset.clone();
                    }
                    pending.push(Q4PendingPrefill {
                        leader_gen,
                        slot,
                        prompt: eff_prompt,
                        initial_cursor: reuse_len,
                        cursor: reuse_len,
                        has_yielded: false,
                        tail_only_prefill,
                        completed_chunks: reuse_len / chunk_size,
                        interior_ckpt_pos,
                        share_ckpt_pos: None,
                        share_ckpt_pos_stage2: None,
                        share_ckpt_exact_fp32: false,
                        share_follower_lens: Vec::new(),
                        share_stage2_follower_lens: Vec::new(),
                        wait_rounds: 0,
                        max_new: job_max_new,
                        starts_in_thinking: job.starts_in_thinking,
                        forbid_thinking: job.forbid_thinking,
                        static_allow_bitset: job.static_allow_bitset,
                        tool_enforcer: job.tool_enforcer,
                        grammar: job.grammar,
                        rf_arbiter: job.rf_arbiter,
                        reasoning_budget_tokens: job.reasoning_budget_tokens,
                        cancel: job.cancel,
                        events: job.events,
                    });
                }
                Err(e) => {
                    let _ = job.events.send(Q4Event::Error(e));
                }
            }
        }
        completed_disk_restores = still_waiting_completed;

        // Any follower that could not safely join an existing group falls back immediately.
        for wf in round_retry_now {
            let wf = match try_offload_wf_disk_restore_1670(
                wf,
                active.len() + pending.len(),
                &mut cache,
                &gpu,
                tok.as_ref(),
                &mut disk_restore_req_tx,
                &disk_restore_res_tx,
                &mut next_disk_restore_id,
                &mut in_flight_disk_restores,
            ) {
                Ok(()) => continue,
                Err(wf_box) => *wf_box,
            };
            if !cache.slots.has_available() {
                waiting_followers.push(wf);
                continue;
            }
            let job = wf.job;
            match cache.acquire_and_prepare_respelled(&mut gpu, &job.prompt, Some(tok.as_ref())) {
                Ok((slot, mut reuse_len, eff_opt)) => {
                    let mut job_max_new = job.max_new;
                    let is_exact_id = eff_opt.is_none();
                    let eff_prompt = match eff_opt {
                        Some(eff) => {
                            if let Some(clamped) =
                                clamp_respelled_max_new(eff.len(), job_max_new, gpu.max_ctx)
                            {
                                job_max_new = clamped;
                                eff
                            } else {
                                cache.gdn_store.purge_slot(slot);
                                if let Err(e) = gpu.reset_slot(slot) {
                                    let _ = job.events.send(Q4Event::Error(e));
                                    cache.release_error(slot);
                                    continue;
                                }
                                reuse_len = 0;
                                job.prompt
                            }
                        }
                        None => job.prompt,
                    };
                    let cached_tokens = OpenAiUsage::finalize_cached_prompt_tokens(
                        eff_prompt.len(),
                        reuse_len,
                        gpu.slot_pos(slot),
                    );
                    if serve_q4_len_non_zero_1170_ir(reuse_len as u64)
                        && serve_q4_u64_eq_1170_ir(cached_tokens as u64, 0)
                    {
                        cache.gdn_store.purge_slot(slot);
                        if let Err(e) = gpu.reset_slot(slot) {
                            let _ = job.events.send(Q4Event::Error(e));
                            cache.release_error(slot);
                            continue;
                        }
                        reuse_len = 0;
                    }
                    let _ = job.events.send(Q4Event::PromptMeta {
                        prompt_tokens: eff_prompt.len(),
                        cached_tokens,
                    });
                    let interior_ckpt_pos = cache.recommended_interior_ckpt(&eff_prompt, reuse_len);
                    let leader_gen = next_leader_gen;
                    next_leader_gen = next_leader_gen.wrapping_add(1).max(1);
                    let tail_only_prefill = is_exact_id
                        && cache.live_tail_only_prefill_1207
                        && !gpu.loop_active()
                        && !gpu.bounded_kv_active()
                        && !gpu.has_mtp()
                        && reuse_len > 0
                        && eff_prompt.len() > reuse_len
                        && eff_prompt.len() - reuse_len <= 2;
                    if slot < slot_sfs.len() {
                        slot_sfs[slot] = job
                            .script_filter
                            .unwrap_or_else(leansonic_core::serving::TurnScriptFilter::disabled);
                        slot_static_bs[slot] = job.static_allow_bitset.clone();
                    }
                    pending.push(Q4PendingPrefill {
                        leader_gen,
                        slot,
                        prompt: eff_prompt,
                        initial_cursor: reuse_len,
                        cursor: reuse_len,
                        has_yielded: false,
                        tail_only_prefill,
                        completed_chunks: reuse_len / chunk_size,
                        interior_ckpt_pos,
                        share_ckpt_pos: None,
                        share_ckpt_pos_stage2: None,
                        share_ckpt_exact_fp32: false,
                        share_follower_lens: Vec::new(),
                        share_stage2_follower_lens: Vec::new(),
                        wait_rounds: 0,
                        max_new: job_max_new,
                        starts_in_thinking: job.starts_in_thinking,
                        forbid_thinking: job.forbid_thinking,
                        static_allow_bitset: job.static_allow_bitset,
                        tool_enforcer: job.tool_enforcer,
                        grammar: job.grammar,
                        rf_arbiter: job.rf_arbiter,
                        reasoning_budget_tokens: job.reasoning_budget_tokens,
                        cancel: job.cancel,
                        events: job.events,
                    });
                }
                Err(e) => {
                    let _ = job.events.send(Q4Event::Error(e));
                }
            }
        }

        // Issue #669 Track 1 (`tessera#2784` guard): any incoming/pending prefill or resume while
        // in `Solo(_)` MUST pass through `demote_to_shared` before touching shared GPU scratch.
        if serve_q4_len_non_zero_1170_ir(pending.len() as u64) {
            if let Err(e) = spec_mode.demote_to_shared(&mut gpu) {
                for a in active.drain(..) {
                    let _ = a.events.send(Q4Event::Error(e.clone()));
                    cache.release_error(a.slot);
                }
            }
        }

        // Issue #651 Track 2 + #681 + #773 (Bounded Short-Prompt Folding, Lone 65,536-row
        // Preemption, & Per-Prompt Half-Length Pass Anti-Starvation):
        // - Short-only initial burst (`active.is_empty() && !has_long_pending`): drain all queued
        //   short prompts (`<= 512` tokens) so `C = 16 / 32` waves immediately reach full occupancy.
        // - Mixed workload (`!active.is_empty() || has_long_pending`): cap short-prompt folding to
        //   `DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS` (`2048`) tokens per round to bound decode ITL,
        //   and track per-prompt `wait_rounds` so any non-short prompt hitting
        //   `SHORT_FOLD_MAX_LONG_WAIT_ROUNDS` (`3`) is forced ahead of short/medium arrivals.
        let has_long_pending = pending.iter().any(|p| {
            !can_fold_prefill_delta(p.prompt.len(), p.cursor, p.has_yielded, p.next_ckpt_pos())
        });
        let pre_fold_metas: Vec<PendingPrefillMeta> = pending
            .iter()
            .map(|p| PendingPrefillMeta {
                orig_len: p.prompt.len(),
                eff_rem: eff_rem_at_admission(p.prompt.len(), p.initial_cursor),
                cursor: p.cursor,
                has_yielded: p.has_yielded,
                wait_rounds: p.wait_rounds,
            })
            .collect();
        let force_long =
            select_next_pending_prefill(&pre_fold_metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS)
                .is_some_and(|(_, forced)| forced);
        let fold_budget = short_fold_round_budget(
            active.len(),
            has_long_pending,
            DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS,
        );
        let mut folded_any_short = false;
        let mut folded_tokens = 0usize;
        if !force_long {
            let mut folded_batch = Vec::new();
            while let Some(idx) = pending.iter().position(|p| {
                !p.tail_only_prefill
                    && can_fold_prefill_delta(
                        p.prompt.len(),
                        p.cursor,
                        p.has_yielded,
                        p.next_ckpt_pos(),
                    )
                    && can_fold_short_within_budget(
                        folded_tokens,
                        p.prompt.len().saturating_sub(p.cursor),
                        fold_budget,
                    )
            }) {
                folded_any_short = true;
                let p = pending.remove(idx);
                folded_tokens =
                    folded_tokens.saturating_add(p.prompt.len().saturating_sub(p.cursor));
                folded_batch.push(p);
            }
            // Issue #755: When `>= 2` short prompts fold in the same round, run one ragged
            // multi-slot prefill wave (`1x` weight read across all 40 layers + 1-launch WY GDN).
            let batch_ok = if serve_q4_slot_count_exceeds_solo_1170_ir(folded_batch.len() as u64)
                && !folded_batch
                    .iter()
                    .any(|p| p.grammar.is_some() && !p.starts_in_thinking)
            {
                for p in &folded_batch {
                    gpu.set_slot_forbid_thinking(p.slot, p.forbid_thinking);
                    if p.slot < slot_sfs.len()
                        && (slot_sfs[p.slot].is_enabled() || p.static_allow_bitset.is_some())
                    {
                        apply_q4_slot_effective_bitset_1685(
                            &mut gpu,
                            p.slot,
                            p.static_allow_bitset.as_ref(),
                            &slot_sfs[p.slot],
                        );
                    }
                }
                let reqs: Vec<(usize, &[u32], bool)> = folded_batch
                    .iter()
                    .map(|p| (p.slot, &p.prompt[p.cursor..], true))
                    .collect();
                gpu.prefill_ragged_slots(&reqs).ok()
            } else {
                None
            };
            if let Some(toks) = batch_ok {
                if let Ok(mut st) = yield_stats.lock() {
                    st.chunks_executed += folded_batch.len() as u64;
                    st.unchunked_prefills += folded_batch.len() as u64;
                }
                // Issue #672 + #801: Pass 1 delivers the first SSE token to ALL `C` folded
                // clients BEFORE any synchronous `save_prompt_end` D2H runs, so client `C - 1`'s
                // TTFT never waits behind `(C - 1)` sequential prompt-end checkpoints!
                let active_start = active.len();
                for (p, first_tok) in folded_batch.into_iter().zip(toks) {
                    gpu.set_slot_forbid_thinking(p.slot, p.forbid_thinking);
                    if p.slot < slot_sfs.len() {
                        let _ = slot_sfs[p.slot].observe_emitted_token(
                            first_tok,
                            |id| tok.is_special_token(id),
                            |id| tok.decode_token_bytes(id),
                        );
                        let enf_bs = p
                            .tool_enforcer
                            .as_ref()
                            .and_then(|e| e.step_allow_bitset(leansonic_core::qwen4_gpu::Q4_VOCAB));
                        let base = enf_bs.as_ref().or(p.static_allow_bitset.as_ref());
                        apply_q4_slot_effective_bitset_1685(
                            &mut gpu,
                            p.slot,
                            base,
                            &slot_sfs[p.slot],
                        );
                    }
                    let turn_pipe = ServingTurnPipeline::with_optional_controls(
                        QwenDialect::new(
                            p.starts_in_thinking,
                            QWEN_TOK_THINK_OPEN,
                            QWEN_TOK_THINK_CLOSE,
                        ),
                        p.reasoning_budget_tokens,
                        p.tool_enforcer,
                        p.forbid_thinking,
                        p.max_new,
                        Some(Arc::clone(&p.cancel)),
                    );
                    let mut a = Q4Active {
                        slot: p.slot,
                        cur: first_tok,
                        emitted: 0,
                        max_new: p.max_new,
                        in_thinking: p.starts_in_thinking,
                        forbid_thinking: p.forbid_thinking,
                        has_static_allow_bitset: p.static_allow_bitset.is_some(),
                        grammar: p.grammar,
                        rf_arbiter: p.rf_arbiter,
                        turn_pipe,
                        cancel: p.cancel,
                        events: p.events,
                        hist: p.prompt,
                    };
                    if emit_q4(&mut a) {
                        if a.forbid_thinking {
                            gpu.set_slot_forbid_thinking(a.slot, true);
                        }
                        active.push(a);
                    } else {
                        gpu.clear_slot_masks(p.slot);
                        cache.release_completed(&gpu, p.slot, a.hist);
                    }
                }
                for a in &active[active_start..] {
                    cache.save_prompt_end(&mut gpu, a.slot, &a.hist);
                }
            } else {
                for mut p in folded_batch {
                    gpu.set_slot_forbid_thinking(p.slot, p.forbid_thinking);
                    if p.slot < slot_sfs.len() {
                        let g_bs = p.grammar.as_mut().and_then(|g| {
                            p.rf_arbiter.effective_allow_bitset(
                                g,
                                p.starts_in_thinking,
                                false,
                                &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                            )
                        });
                        let base = g_bs.as_ref().or(p.static_allow_bitset.as_ref());
                        apply_q4_slot_effective_bitset_1685(
                            &mut gpu,
                            p.slot,
                            base,
                            &slot_sfs[p.slot],
                        );
                    }
                    let slice = &p.prompt[p.cursor..];
                    match gpu.prefill_slot_chunk(p.slot, slice, true) {
                        Ok(first_tok) => {
                            if let Ok(mut st) = yield_stats.lock() {
                                st.chunks_executed += 1;
                                st.unchunked_prefills += 1;
                            }
                            if p.slot < slot_sfs.len() {
                                let _ = slot_sfs[p.slot].observe_emitted_token(
                                    first_tok,
                                    |id| tok.is_special_token(id),
                                    |id| tok.decode_token_bytes(id),
                                );
                            }
                            if !p.starts_in_thinking {
                                p.rf_arbiter.observe_committed_token(
                                    &mut p.grammar,
                                    first_tok,
                                    false,
                                    &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                                );
                            }
                            let turn_pipe = ServingTurnPipeline::with_optional_controls(
                                QwenDialect::new(
                                    p.starts_in_thinking,
                                    QWEN_TOK_THINK_OPEN,
                                    QWEN_TOK_THINK_CLOSE,
                                ),
                                p.reasoning_budget_tokens,
                                p.tool_enforcer,
                                p.forbid_thinking,
                                p.max_new,
                                Some(Arc::clone(&p.cancel)),
                            );
                            let mut a = Q4Active {
                                slot: p.slot,
                                cur: first_tok,
                                emitted: 0,
                                max_new: p.max_new,
                                in_thinking: p.starts_in_thinking,
                                forbid_thinking: p.forbid_thinking,
                                has_static_allow_bitset: p.static_allow_bitset.is_some(),
                                grammar: p.grammar,
                                rf_arbiter: p.rf_arbiter,
                                turn_pipe,
                                cancel: p.cancel,
                                events: p.events,
                                hist: p.prompt,
                            };
                            if emit_q4(&mut a) {
                                if a.forbid_thinking {
                                    gpu.set_slot_forbid_thinking(a.slot, true);
                                }
                                cache.save_prompt_end(&mut gpu, a.slot, &a.hist);
                                active.push(a);
                            } else {
                                gpu.clear_slot_masks(p.slot);
                                cache.release_completed(&gpu, p.slot, a.hist);
                            }
                        }
                        Err(e) => {
                            let _ = p.events.send(Q4Event::Error(e));
                            gpu.clear_slot_masks(p.slot);
                            cache.release_error(p.slot);
                        }
                    }
                }
            }
        }

        // Execute one conditional prefill slice (`#596` + `#773`):
        // - `select_next_pending_prefill` enforces the per-prompt starvation ceiling (`wait_rounds >= 3`)
        //   and the Half-Length Pass Rule (`2 * len(R) < len(A)`) for yielded long prompts.
        // - `next_prefill_slice_len` runs `<= 81,920` lone prompts monolithically (`0%` overhead),
        //   splits lone `> 81,920` prompts at `65,536`-row boundaries (`min_tail >= 16,384`) to poll
        //   new arrivals, and uses `8,192`-row interleaved chunks whenever decode slots are active.
        if !folded_any_short && serve_q4_len_non_zero_1170_ir(pending.len() as u64) {
            let metas: Vec<PendingPrefillMeta> = pending
                .iter()
                .map(|p| PendingPrefillMeta {
                    orig_len: p.prompt.len(),
                    eff_rem: eff_rem_at_admission(p.prompt.len(), p.initial_cursor),
                    cursor: p.cursor,
                    has_yielded: p.has_yielded,
                    wait_rounds: p.wait_rounds,
                })
                .collect();
            let pick_idx = select_next_pending_prefill(&metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS)
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let mut p = pending.remove(pick_idx);
            // Increment `wait_rounds` for every remaining non-short prompt that was bypassed
            // (either ahead of `pick_idx` or already yielded) so re-insertion never starves it.
            let mut idx = 0usize;
            while serve_q4_cursor_has_pending_1170_ir(idx as u64, pending.len() as u64) {
                let waiting = &mut pending[idx];
                if !can_fold_prefill_delta(
                    waiting.prompt.len(),
                    waiting.cursor,
                    waiting.has_yielded,
                    waiting.next_ckpt_pos(),
                ) && (serve_q4_cursor_has_pending_1170_ir(idx as u64, pick_idx as u64)
                    || waiting.has_yielded)
                {
                    waiting.wait_rounds = waiting.wait_rounds.saturating_add(1);
                }
                idx += 1;
            }
            p.wait_rounds = 0;
            // Issue #1058 + #1045: Re-validate any scheduled single-flight boundaries (Stage 1 &
            // Stage 2) against current `prefill_max_b` and live (non-cancelled) `waiting_followers`.
            if cache.single_flight_mode != SingleFlightPosMode::LegacyUnaligned {
                let cur_max_b = gpu.prefill_max_b();
                if let Some(cp) = p.share_ckpt_pos {
                    let live_lens: Vec<usize> = waiting_followers
                        .iter()
                        .filter(|wf| {
                            !wf.job.cancel.load(Ordering::Relaxed)
                                && wf.job.prompt.len() > cp
                                && wf.job.prompt[..cp] == p.prompt[..cp]
                                && (p.share_ckpt_pos_stage2.is_none() || wf.wait_stage2.is_none())
                        })
                        .map(|wf| wf.job.prompt.len())
                        .collect();
                    if !serve_q4_len_non_zero_1170_ir(live_lens.len() as u64) {
                        p.share_ckpt_pos = None;
                        p.share_follower_lens.clear();
                        if p.share_ckpt_pos_stage2.is_none() {
                            p.share_ckpt_exact_fp32 = false;
                        }
                    } else {
                        let valid_now =
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                p.prompt.len() as u64,
                                cp as u64,
                                cur_max_b as u64,
                                p.share_ckpt_exact_fp32,
                                false,
                            ) && live_lens.iter().all(|&fl| {
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    fl as u64,
                                    cp as u64,
                                    cur_max_b as u64,
                                    p.share_ckpt_exact_fp32,
                                    false,
                                )
                            });
                        if !valid_now {
                            let new_k = select_single_flight_shared_pos_group_1058(
                                p.prompt.len(),
                                &live_lens,
                                cp,
                                cur_max_b,
                                p.share_ckpt_exact_fp32,
                            );
                            if serve_q4_cursor_has_pending_1170_ir(p.cursor as u64, new_k as u64) {
                                p.share_ckpt_pos = Some(new_k);
                                p.share_follower_lens = live_lens;
                            } else {
                                p.share_ckpt_pos = None;
                                p.share_follower_lens.clear();
                                if p.share_ckpt_pos_stage2.is_none() {
                                    p.share_ckpt_exact_fp32 = false;
                                }
                            }
                        }
                    }
                }
                if let Some(cp2) = p.share_ckpt_pos_stage2 {
                    let s2_lens: Vec<usize> = waiting_followers
                        .iter()
                        .filter(|wf| {
                            !wf.job.cancel.load(Ordering::Relaxed)
                                && wf.wait_stage2 == Some((p.leader_gen, cp2))
                                && wf.job.prompt.len() > cp2
                                && wf.job.prompt[..cp2] == p.prompt[..cp2]
                        })
                        .map(|wf| wf.job.prompt.len())
                        .collect();
                    let s2_valid = !s2_lens.is_empty()
                        && p.cursor < cp2
                        && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            p.prompt.len() as u64,
                            cp2 as u64,
                            cur_max_b as u64,
                            p.share_ckpt_exact_fp32,
                            false,
                        ) && s2_lens.iter().all(|&fl| {
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            fl as u64,
                            cp2 as u64,
                            cur_max_b as u64,
                            p.share_ckpt_exact_fp32,
                            false,
                        )
                    });
                    if !s2_valid {
                        p.share_ckpt_pos_stage2 = None;
                        p.share_stage2_follower_lens.clear();
                        if p.share_ckpt_pos.is_none() {
                            p.share_ckpt_exact_fp32 = false;
                        }
                    }
                }
            }
            let step_len = next_prefill_slice_len_eff_rem(
                active.len(),
                p.prompt.len(),
                p.initial_cursor,
                p.cursor,
                yield_cfg,
            );
            let raw_end = (p.cursor + step_len).min(p.prompt.len());
            let next_ckpt = p.next_ckpt_pos();
            let end = match next_ckpt {
                Some(cp) if p.cursor < cp && cp < p.prompt.len() => raw_end.min(cp),
                _ => raw_end,
            };
            let is_last = end >= p.prompt.len();
            if is_last {
                gpu.set_slot_forbid_thinking(p.slot, p.forbid_thinking);
                if p.slot < slot_sfs.len() {
                    let g_bs = p.grammar.as_mut().and_then(|g| {
                        p.rf_arbiter.effective_allow_bitset(
                            g,
                            p.starts_in_thinking,
                            false,
                            &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                        )
                    });
                    let base = g_bs.as_ref().or(p.static_allow_bitset.as_ref());
                    apply_q4_slot_effective_bitset_1685(&mut gpu, p.slot, base, &slot_sfs[p.slot]);
                }
            }
            let slice = &p.prompt[p.cursor..end];
            let was_monolithic = p.cursor == 0 && is_last;
            let pf_res = if p.tail_only_prefill && p.cursor > 0 && slice.len() <= 2 && is_last {
                gpu.prefill_slot_chunk_tail_only(p.slot, slice, true)
            } else {
                gpu.prefill_slot_chunk(p.slot, slice, is_last)
            };
            match pf_res {
                Ok(first_tok) => {
                    p.cursor = end;
                    p.completed_chunks = p.cursor / chunk_size;
                    let mut paused_for_share = false;
                    if let Some(cp) = next_ckpt {
                        if serve_q4_u64_eq_1170_ir(p.cursor as u64, cp as u64) && !is_last {
                            let is_share_cp1 = p.share_ckpt_pos == Some(cp);
                            let is_share_cp2 = p.share_ckpt_pos_stage2 == Some(cp);
                            if (is_share_cp1 || is_share_cp2) && p.share_ckpt_exact_fp32 {
                                cache.save_interior_checkpoint_with_mode(
                                    &mut gpu,
                                    p.slot,
                                    &p.prompt[..cp],
                                    GdnRestQuantMode::ExactFp32,
                                );
                            } else {
                                cache.save_interior_checkpoint(&mut gpu, p.slot, &p.prompt[..cp]);
                            }
                            if p.interior_ckpt_pos == Some(cp) {
                                p.interior_ckpt_pos = None;
                            }
                            if is_share_cp1 {
                                p.share_ckpt_pos = None;
                                p.share_follower_lens.clear();
                                if p.share_ckpt_pos_stage2.is_none() {
                                    p.share_ckpt_exact_fp32 = false;
                                }
                                paused_for_share = true;
                            }
                            if is_share_cp2 {
                                // Unconditionally disarm Stage 2 even if host checkpoint save failed
                                // so waiting deep followers wake immediately and never re-wait (#1045).
                                p.share_ckpt_pos_stage2 = None;
                                p.share_stage2_follower_lens.clear();
                                if p.share_ckpt_pos.is_none() {
                                    p.share_ckpt_exact_fp32 = false;
                                }
                                paused_for_share = true;
                            }
                        }
                    }
                    if let Ok(mut st) = yield_stats.lock() {
                        st.chunks_executed += 1;
                        if was_monolithic {
                            st.unchunked_prefills += 1;
                        }
                        if !is_last {
                            st.yield_boundaries += 1;
                        }
                    }
                    if is_last {
                        if p.slot < slot_sfs.len() {
                            let _ = slot_sfs[p.slot].observe_emitted_token(
                                first_tok,
                                |id| tok.is_special_token(id),
                                |id| tok.decode_token_bytes(id),
                            );
                        }
                        // Issue #672: Deliver the first SSE token BEFORE `save_prompt_end` D2H.
                        if !p.starts_in_thinking {
                            p.rf_arbiter.observe_committed_token(
                                &mut p.grammar,
                                first_tok,
                                false,
                                &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                            );
                        }
                        let turn_pipe = ServingTurnPipeline::with_optional_controls(
                            QwenDialect::new(
                                p.starts_in_thinking,
                                QWEN_TOK_THINK_OPEN,
                                QWEN_TOK_THINK_CLOSE,
                            ),
                            p.reasoning_budget_tokens,
                            p.tool_enforcer,
                            p.forbid_thinking,
                            p.max_new,
                            Some(Arc::clone(&p.cancel)),
                        );
                        let mut a = Q4Active {
                            slot: p.slot,
                            cur: first_tok,
                            emitted: 0,
                            max_new: p.max_new,
                            in_thinking: p.starts_in_thinking,
                            forbid_thinking: p.forbid_thinking,
                            has_static_allow_bitset: p.static_allow_bitset.is_some(),
                            grammar: p.grammar,
                            rf_arbiter: p.rf_arbiter,
                            turn_pipe,
                            cancel: p.cancel,
                            events: p.events,
                            hist: p.prompt,
                        };
                        if emit_q4(&mut a) {
                            if a.forbid_thinking {
                                gpu.set_slot_forbid_thinking(a.slot, true);
                            }
                            cache.save_prompt_end(&mut gpu, a.slot, &a.hist);
                            active.push(a);
                        } else {
                            gpu.clear_slot_masks(p.slot);
                            cache.release_completed(&gpu, p.slot, a.hist);
                        }
                    } else {
                        // Re-insert yielded prompt ahead of unyielded prompts (shortest yielded
                        // first) while preserving other yielded prompts' accumulated `wait_rounds`.
                        // When paused solely to publish a `#829` single-flight checkpoint while
                        // `active.is_empty()`, keep `has_yielded = false` so leader + followers
                        // fold their short suffixes together into one ragged wave!
                        if !(paused_for_share && active.is_empty()) {
                            p.has_yielded = true;
                            cache.clear_live_split_1193_provenance(p.slot);
                        }
                        let rem_metas: Vec<PendingPrefillMeta> = pending
                            .iter()
                            .map(|w| PendingPrefillMeta {
                                orig_len: w.prompt.len(),
                                eff_rem: eff_rem_at_admission(w.prompt.len(), w.initial_cursor),
                                cursor: w.cursor,
                                has_yielded: w.has_yielded,
                                wait_rounds: w.wait_rounds,
                            })
                            .collect();
                        let ins_idx = yielded_reinsert_index(
                            &rem_metas,
                            eff_rem_at_admission(p.prompt.len(), p.initial_cursor),
                        );
                        pending.insert(ins_idx, p);
                    }
                }
                Err(e) => {
                    let _ = p.events.send(Q4Event::Error(e));
                    if serve_q4_len_non_zero_1170_ir(p.completed_chunks as u64)
                        && serve_q4_u64_eq_1170_ir(
                            gpu.slot_pos(p.slot) as u64,
                            p.completed_chunks
                                .saturating_mul(chunk_size)
                                .min(p.prompt.len()) as u64,
                        )
                    {
                        cache.slots.release_cancelled_prefix_checkpoint(
                            p.slot,
                            &p.prompt,
                            p.completed_chunks,
                            chunk_size,
                        );
                    } else {
                        cache.release_error(p.slot);
                    }
                }
            }
        } else if folded_any_short && has_long_pending {
            let mut wi = 0usize;
            while serve_q4_cursor_has_pending_1170_ir(wi as u64, pending.len() as u64) {
                let waiting = &mut pending[wi];
                if !can_fold_prefill_delta(
                    waiting.prompt.len(),
                    waiting.cursor,
                    waiting.has_yielded,
                    waiting.next_ckpt_pos(),
                ) {
                    waiting.wait_rounds = waiting.wait_rounds.saturating_add(1);
                }
                wi += 1;
            }
        }

        if !serve_q4_len_non_zero_1170_ir(active.len() as u64) {
            let _ = spec_mode.demote_to_shared(&mut gpu);
            continue;
        }

        // Issue #669 Track 1 invariant: `active.len() >= 2 => spec_mode == BatchSpecMode::Shared`.
        if serve_q4_slot_count_exceeds_solo_1170_ir(active.len() as u64) {
            if let Err(e) = spec_mode.demote_to_shared(&mut gpu) {
                for a in active.drain(..) {
                    let _ = a.events.send(Q4Event::Error(e.clone()));
                    cache.release_error(a.slot);
                }
                continue;
            }
        }

        // Execute `decode_windows_per_yield` decode rounds (1 round normally; >= 1 when yielding).
        let windows = if serve_q4_len_non_zero_1170_ir(pending.len() as u64) {
            yield_cfg.decode_windows_per_yield.max(1)
        } else {
            1
        };
        let mut win_i = 0usize;
        while serve_q4_cursor_has_pending_1170_ir(win_i as u64, windows as u64) {
            win_i += 1;
            if !serve_q4_len_non_zero_1170_ir(active.len() as u64) {
                let _ = spec_mode.demote_to_shared(&mut gpu);
                break;
            }
            if serve_q4_u64_eq_1170_ir(active.len() as u64, 1) && gpu.can_solo_spec_decode() {
                let mut a = active.remove(0);
                let auto_decide_vis = a
                    .rf_arbiter
                    .unions_tool_opener(a.in_thinking, a.turn_pipe.is_tool_forcing_active());
                if a.slot < slot_sfs.len()
                    && (slot_sfs[a.slot].is_enabled()
                        || a.turn_pipe.tool_enforcer_ref().is_some()
                        || a.has_static_allow_bitset
                        || auto_decide_vis)
                {
                    let enf_bs = a
                        .turn_pipe
                        .tool_enforcer_ref()
                        .and_then(|e| e.step_allow_bitset(leansonic_core::qwen4_gpu::Q4_VOCAB));
                    let g_bs = if enf_bs.is_none() {
                        a.grammar.as_mut().and_then(|g| {
                            a.rf_arbiter.effective_allow_bitset(
                                g,
                                a.in_thinking,
                                a.turn_pipe.is_tool_forcing_active(),
                                &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                            )
                        })
                    } else {
                        None
                    };
                    let base = enf_bs
                        .as_ref()
                        .or(g_bs.as_ref())
                        .or(slot_static_bs[a.slot].as_ref());
                    apply_q4_slot_effective_bitset_1685(&mut gpu, a.slot, base, &slot_sfs[a.slot]);
                }
                spec_mode = BatchSpecMode::Solo(a.slot);
                let cap = q4_spec_draft_cap_1210(&a);
                let auto_decide_phase = a.rf_arbiter.phase()
                    == leansonic_core::generated_spec::RF_TOOL_PHASE_AUTO_DECIDE_1730_SSOT;
                let solo_res =
                    if cap == 0 || auto_decide_vis || (auto_decide_phase && a.in_thinking) {
                        gpu.forward_batch_decode_slots(&[a.slot], &[a.cur])
                    } else if !a.in_thinking {
                        if let Some(ref mut g) = a.grammar {
                            gpu.spec_decode_slot_solo_guided(a.slot, &a.hist, a.cur, cap, g)
                        } else {
                            gpu.spec_decode_slot_solo(a.slot, &a.hist, a.cur, cap)
                        }
                    } else {
                        gpu.spec_decode_slot_solo(a.slot, &a.hist, a.cur, cap)
                    };
                match solo_res {
                    Ok(emitted_toks) => {
                        if a.slot < slot_sfs.len() && slot_sfs[a.slot].is_enabled() {
                            for &et in &emitted_toks {
                                let _ = slot_sfs[a.slot].observe_emitted_token(
                                    et,
                                    |id| tok.is_special_token(id),
                                    |id| tok.decode_token_bytes(id),
                                );
                            }
                        }
                        let was_thinking = a.in_thinking;
                        let prev_block_forbid = a.forbid_thinking;
                        let (alive, closed_mid_block, stopped_mid_block) =
                            q4_consume_spec_block_1210(&mut a, &emitted_toks, was_thinking, true);
                        if alive
                            && auto_decide_vis
                            && emitted_toks.len() == 1
                            && !was_thinking
                            && !a.in_thinking
                        {
                            a.rf_arbiter.observe_committed_token(
                                &mut a.grammar,
                                emitted_toks[0],
                                false,
                                &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                            );
                            if a.grammar.is_none() && a.slot < slot_sfs.len() {
                                let base = slot_static_bs[a.slot].as_ref();
                                apply_q4_slot_effective_bitset_1685(
                                    &mut gpu,
                                    a.slot,
                                    base,
                                    &slot_sfs[a.slot],
                                );
                            }
                        }
                        if alive {
                            if !prev_block_forbid
                                && a.forbid_thinking
                                && a.hist.len() == gpu.slot_pos(a.slot) + 1
                            {
                                if let Some(&last_think) = a.hist.last() {
                                    let _ =
                                        gpu.forward_batch_decode_slots(&[a.slot], &[last_think]);
                                }
                            }
                            if a.forbid_thinking && !gpu.slot_forbid_thinking(a.slot) {
                                gpu.set_slot_forbid_thinking(a.slot, true);
                            }
                            active.push(a);
                        } else {
                            let _ = spec_mode.demote_to_shared(&mut gpu);
                            gpu.clear_slot_masks(a.slot);
                            q4_release_slot_after_spec_1210(
                                &mut cache,
                                &gpu,
                                a.slot,
                                a.hist,
                                closed_mid_block,
                                stopped_mid_block,
                            );
                        }
                    }
                    Err(e) => {
                        let _ = spec_mode.demote_to_shared(&mut gpu);
                        let _ = a.events.send(Q4Event::Error(e));
                        gpu.clear_slot_masks(a.slot);
                        cache.release_error(a.slot);
                        break;
                    }
                }
                continue;
            }
            if serve_q4_slot_count_exceeds_solo_1170_ir(active.len() as u64) {
                if let Err(e) = spec_mode.demote_to_shared(&mut gpu) {
                    for a in active.drain(..) {
                        let _ = a.events.send(Q4Event::Error(e.clone()));
                        cache.release_error(a.slot);
                    }
                    break;
                }
            }
            let mut ai = 0usize;
            while serve_q4_cursor_has_pending_1170_ir(ai as u64, active.len() as u64) {
                let a = &mut active[ai];
                let sf_en = a.slot < slot_sfs.len() && slot_sfs[a.slot].is_enabled();
                let forcing_now = a.turn_pipe.is_tool_forcing_active();
                if let Some(enf) = a.turn_pipe.tool_enforcer_ref() {
                    let enf_bs = enf.step_allow_bitset(leansonic_core::qwen4_gpu::Q4_VOCAB);
                    let g_bs = if enf_bs.is_none() {
                        a.grammar.as_mut().and_then(|g| {
                            a.rf_arbiter.effective_allow_bitset(
                                g,
                                a.in_thinking,
                                forcing_now,
                                &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                            )
                        })
                    } else {
                        None
                    };
                    let base = enf_bs
                        .as_ref()
                        .or(g_bs.as_ref())
                        .or_else(|| slot_static_bs.get(a.slot).and_then(|o| o.as_ref()));
                    if a.slot < slot_sfs.len() {
                        apply_q4_slot_effective_bitset_1685(
                            &mut gpu,
                            a.slot,
                            base,
                            &slot_sfs[a.slot],
                        );
                    }
                } else if let Some(bs) = a.grammar.as_mut().and_then(|g| {
                    a.rf_arbiter.effective_allow_bitset(
                        g,
                        a.in_thinking,
                        forcing_now,
                        &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                    )
                }) {
                    if a.slot < slot_sfs.len() {
                        apply_q4_slot_effective_bitset_1685(
                            &mut gpu,
                            a.slot,
                            Some(&bs),
                            &slot_sfs[a.slot],
                        );
                    }
                } else if sf_en {
                    let base = slot_static_bs.get(a.slot).and_then(|o| o.as_ref());
                    apply_q4_slot_effective_bitset_1685(&mut gpu, a.slot, base, &slot_sfs[a.slot]);
                }
                ai += 1;
            }
            let slot_ids: Vec<usize> = active.iter().map(|a| a.slot).collect();
            let toks: Vec<u32> = active.iter().map(|a| a.cur).collect();
            let hists: Vec<&[u32]> = active.iter().map(|a| a.hist.as_slice()).collect();
            let any_guided = active.iter().any(|a| a.grammar.is_some());
            let raw_batch_k = active.iter().map(q4_spec_draft_cap_1210).min().unwrap_or(0);
            let batch_k = leansonic_core::generated_low_ir::ms_spilled_cap_k_draft_1753_ir(
                gpu.spilled_layers as u64,
                active.len() as u64,
                raw_batch_k as u64,
            ) as usize;
            let think_spec_1601 =
                leansonic_core::generated_low_ir::q4_batch_think_spec_eligible_1601_ir(
                    q4_batch_think_spec_1601_enabled(),
                    any_guided,
                    active.iter().all(|a| a.in_thinking),
                    gpu.is_greedy(),
                    gpu.has_dflash2(),
                    active
                        .iter()
                        .all(|a| a.turn_pipe.tool_enforcer_ref().is_none()),
                    active.iter().all(|a| !a.has_static_allow_bitset),
                    active.iter().all(|a| {
                        !gpu.slot_forbid_thinking(a.slot) && !gpu.slot_allow_bitset_active(a.slot)
                    }),
                    gpu.has_verify_batch_vram_headroom_1601(),
                    active.len() as u64,
                    batch_k as u64,
                );
            if (!any_guided || think_spec_1601)
                && batch_k > 0
                && gpu.can_verify_batch_slots(&slot_ids, 1 + batch_k)
            {
                match gpu.spec_decode_batch_slots_with_histories_and_think_cut(
                    &slot_ids,
                    &toks,
                    Some(&hists),
                    batch_k,
                    think_spec_1601,
                ) {
                    Ok(batch_res) => {
                        let mut still = Vec::with_capacity(active.len());
                        for (mut a, (emitted_toks, _, _)) in active.drain(..).zip(batch_res) {
                            if a.slot < slot_sfs.len() && slot_sfs[a.slot].is_enabled() {
                                for &et in &emitted_toks {
                                    let _ = slot_sfs[a.slot].observe_emitted_token(
                                        et,
                                        |id| tok.is_special_token(id),
                                        |id| tok.decode_token_bytes(id),
                                    );
                                }
                            }
                            let was_thinking = a.in_thinking;
                            let prev_block_forbid = a.forbid_thinking;
                            let (alive, closed_mid_block, stopped_mid_block) =
                                q4_consume_spec_block_1210(
                                    &mut a,
                                    &emitted_toks,
                                    was_thinking,
                                    false,
                                );
                            if alive {
                                if !prev_block_forbid
                                    && a.forbid_thinking
                                    && a.hist.len() == gpu.slot_pos(a.slot) + 1
                                {
                                    if let Some(&last_think) = a.hist.last() {
                                        let _ = gpu
                                            .forward_batch_decode_slots(&[a.slot], &[last_think]);
                                    }
                                }
                                if a.forbid_thinking && !gpu.slot_forbid_thinking(a.slot) {
                                    gpu.set_slot_forbid_thinking(a.slot, true);
                                }
                                still.push(a);
                            } else {
                                gpu.clear_slot_masks(a.slot);
                                q4_release_slot_after_spec_1210(
                                    &mut cache,
                                    &gpu,
                                    a.slot,
                                    a.hist,
                                    closed_mid_block,
                                    stopped_mid_block,
                                );
                            }
                        }
                        active = still;
                    }
                    Err(e) => {
                        for a in active.drain(..) {
                            let _ = a.events.send(Q4Event::Error(e.clone()));
                            gpu.clear_slot_masks(a.slot);
                            cache.release_error(a.slot);
                        }
                        break;
                    }
                }
            } else {
                match gpu.forward_batch_decode_slots(&slot_ids, &toks) {
                    Ok(next_toks) => {
                        let mut still = Vec::with_capacity(active.len());
                        for (mut a, nt) in active.drain(..).zip(next_toks) {
                            if a.slot < slot_sfs.len() && slot_sfs[a.slot].is_enabled() {
                                let _ = slot_sfs[a.slot].observe_emitted_token(
                                    nt,
                                    |id| tok.is_special_token(id),
                                    |id| tok.decode_token_bytes(id),
                                );
                            }
                            let was_thinking = a.in_thinking;
                            let prev_block_forbid = a.forbid_thinking;
                            a.hist.push(a.cur);
                            a.cur = nt;
                            if emit_q4(&mut a) {
                                if !prev_block_forbid
                                    && a.forbid_thinking
                                    && a.hist.len() == gpu.slot_pos(a.slot) + 1
                                {
                                    if let Some(&last_think) = a.hist.last() {
                                        let _ = gpu
                                            .forward_batch_decode_slots(&[a.slot], &[last_think]);
                                    }
                                }
                                if !was_thinking && !a.in_thinking {
                                    let had_grammar = a.grammar.is_some();
                                    a.rf_arbiter.observe_committed_token(
                                        &mut a.grammar,
                                        nt,
                                        false,
                                        &[leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN],
                                    );
                                    if had_grammar && a.grammar.is_none() && a.slot < slot_sfs.len()
                                    {
                                        let base =
                                            slot_static_bs.get(a.slot).and_then(|o| o.as_ref());
                                        apply_q4_slot_effective_bitset_1685(
                                            &mut gpu,
                                            a.slot,
                                            base,
                                            &slot_sfs[a.slot],
                                        );
                                    }
                                }
                                if a.forbid_thinking && !gpu.slot_forbid_thinking(a.slot) {
                                    gpu.set_slot_forbid_thinking(a.slot, true);
                                }
                                still.push(a);
                            } else {
                                gpu.clear_slot_masks(a.slot);
                                cache.release_completed(&gpu, a.slot, a.hist);
                            }
                        }
                        active = still;
                    }
                    Err(e) => {
                        for a in active.drain(..) {
                            let _ = a.events.send(Q4Event::Error(e.clone()));
                            gpu.clear_slot_masks(a.slot);
                            cache.release_error(a.slot);
                        }
                        break;
                    }
                }
            }
        }
        #[cfg(test)]
        if let Ok((free, total)) = gpu.ctx.mem_info() {
            cache.peak_vram_used_bytes = cache.peak_vram_used_bytes.max(total.saturating_sub(free));
        }
    }
}

impl ServingBackend for Qwen4BatchServingBackend {
    fn backend_label(&self) -> String {
        let yields = self
            .yield_stats
            .lock()
            .map(|s| s.yield_boundaries)
            .unwrap_or(0);
        format!(
            "blackwell-gpu:{} (qwen4-35b-a3b, batch={}, yield_chunk={}, yields={yields})",
            self.device_name, self.n_slots, self.yield_cfg.chunk_rows
        )
    }

    fn model_ids(&self) -> Vec<String> {
        vec!["qwen4-35b-a3b".to_string()]
    }

    fn supports_response_format_grammar(&self) -> bool {
        true
    }

    fn prepare_request(
        &self,
        req: &GenerationRequest,
    ) -> Result<Option<Vec<u32>>, leansonic_core::serving::PreStreamError> {
        let effort = if req.thinking_disabled() {
            "off"
        } else {
            req.reasoning_effort
                .as_deref()
                .unwrap_or(&self.default_effort)
        };
        let prompt_ids = self.encode_request_turns(req, effort);
        let max_new = req.max_tokens.clamp(1, 32768);
        if prompt_ids.len() + max_new > self.max_ctx {
            return Err(
                leansonic_core::serving::PreStreamError::context_length_exceeded(
                    prompt_ids.len(),
                    max_new,
                    self.max_ctx,
                ),
            );
        }
        Ok(Some(prompt_ids))
    }

    fn validate_request(
        &self,
        req: &GenerationRequest,
    ) -> Result<(), leansonic_core::serving::PreStreamError> {
        self.prepare_request(req).map(|_| ())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_cancellable(req, slot_id, Arc::new(AtomicBool::new(false)), on_delta)
    }

    fn generate_cancellable(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        cancel: Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(req, slot_id, cancel, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                on_delta(s);
            }
        })
    }

    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        cancel: Arc<AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        self.generate_prepared_stream_cancellable(req, slot_id, cancel, None, on_event)
    }

    fn generate_prepared_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<AtomicBool>,
        prepared_prompt_ids: Option<Vec<u32>>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let effort = if req.thinking_disabled() {
            "off"
        } else {
            req.reasoning_effort
                .as_deref()
                .unwrap_or(&self.default_effort)
        };
        let thinking_off = is_qwen_thinking_disabled_effort(effort);
        let prompt_ids = match prepared_prompt_ids {
            Some(ids) => ids,
            None => self.encode_request_turns(req, effort),
        };
        let prompt_len = prompt_ids.len();
        let max_new = req.max_tokens.clamp(1, 32768);
        if prompt_len + max_new > self.max_ctx {
            return Err(format!(
                "prompt_tokens ({prompt_len}) + max_tokens ({max_new}) exceeds server max_ctx ({})",
                self.max_ctx
            ));
        }

        let static_allow_bitset = if matches!(
            req.tool_choice,
            Some(leansonic_core::serving::ToolChoice::None)
        ) {
            let mut bs =
                leansonic_core::grammar::AllowBitset::new_all(leansonic_core::qwen4_gpu::Q4_VOCAB);
            bs.disallow(leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN as usize);
            bs.disallow(leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_CLOSE as usize);
            if thinking_off {
                bs.disallow(QWEN_TOK_THINK_OPEN as usize);
            }
            Some(bs)
        } else {
            None
        };

        let (grammar, rf_arbiter) = leansonic_core::serving::compile_request_response_format_1730(
            req,
            &self.grammar_vocab,
            vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
            256,
        );

        let tool_enforcer = if !req.tools.is_empty()
            && matches!(
                req.tool_choice,
                Some(
                    leansonic_core::serving::ToolChoice::Required
                        | leansonic_core::serving::ToolChoice::NamedFunction(_)
                )
            ) {
            let forced_prefix = match req.tool_choice.as_ref() {
                Some(leansonic_core::serving::ToolChoice::NamedFunction(name)) => {
                    let mut p = vec![leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN as usize];
                    p.extend(
                        self.tok
                            .encode(&format!("\n<function={name}>\n"))
                            .into_iter()
                            .map(|t| t as usize),
                    );
                    p
                }
                _ => Vec::new(),
            };
            Some(
                leansonic_core::serving::ToolChoiceEnforcer::new(
                    req.tool_choice.clone(),
                    vec![leansonic_core::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN as usize],
                    !thinking_off,
                    Some(QWEN_TOK_THINK_CLOSE as usize),
                    forced_prefix,
                )
                .with_thinking_guard(thinking_off, vec![QWEN_TOK_THINK_OPEN as usize]),
            )
        } else {
            None
        };

        let script_filter = leansonic_core::serving::TurnScriptFilter::for_request(
            self.default_script_filter,
            req,
            &self.script_bitsets,
            leansonic_core::qwen4_gpu::Q4_VOCAB,
            |id| self.tok.is_special_token(id),
            |id| self.tok.decode_token_bytes(id),
        );
        let (ev_tx, ev_rx) = mpsc::channel::<Q4Event>();
        {
            let tx = self
                .jobs
                .lock()
                .map_err(|_| "Qwen4 batch scheduler channel poisoned".to_string())?;
            tx.send(Q4Job {
                prompt: prompt_ids,
                max_new,
                starts_in_thinking: !thinking_off,
                forbid_thinking: thinking_off,
                static_allow_bitset,
                script_filter: Some(script_filter),
                tool_enforcer,
                grammar,
                rf_arbiter,
                reasoning_budget_tokens: req.reasoning_budget_tokens,
                cancel: Arc::clone(&cancel),
                events: ev_tx,
            })
            .map_err(|_| "Qwen4 batch scheduler terminated".to_string())?;
        }

        let mut dec = QwenChannelDecoder::new(!thinking_off);
        let mut vis_cursor = 0usize;
        let mut think_cursor = 0usize;
        let mut generated = Vec::with_capacity(max_new);
        let mut eff_prompt_len = prompt_len;
        let mut cached_tokens = 0usize;
        let mut hit_stop = false;
        let poll_interval = Duration::from_millis(200);
        let keepalive_interval = Duration::from_secs(10);
        let mut last_keepalive = Instant::now();

        loop {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let ev = match ev_rx.recv_timeout(poll_interval) {
                Ok(ev) => ev,
                Err(RecvTimeoutError::Timeout) => {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    if last_keepalive.elapsed() >= keepalive_interval {
                        last_keepalive = Instant::now();
                        // Issue #747: Emit periodic SSE keepalive during long prefill / thinking stalls
                        // so clients never time out at 0 bytes and disconnects cancel immediately.
                        on_event(StreamDelta::Keepalive);
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            };
            match ev {
                Q4Event::PromptMeta {
                    prompt_tokens: p_len,
                    cached_tokens: c_toks,
                } => {
                    eff_prompt_len = p_len;
                    cached_tokens = c_toks.min(p_len);
                }
                Q4Event::Token(tok_id) => {
                    generated.push(tok_id);
                    let _ch =
                        dec.push_token_with(tok_id, self.tok.is_special_token(tok_id), |id| {
                            self.tok.decode_token_bytes(id)
                        });
                    if serve_q4_cursor_has_pending_1170_ir(
                        think_cursor as u64,
                        dec.reasoning_bytes.len() as u64,
                    ) {
                        let mut chunk_buf = Vec::new();
                        if let Ok(consumed) =
                            write_utf8_prefix(&mut chunk_buf, &dec.reasoning_bytes[think_cursor..])
                        {
                            if serve_q4_len_non_zero_1170_ir(consumed as u64) {
                                think_cursor += consumed;
                                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                                    on_event(StreamDelta::Reasoning(s));
                                    if cancel.load(Ordering::Relaxed) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if serve_q4_cursor_has_pending_1170_ir(
                        vis_cursor as u64,
                        dec.text_bytes.len() as u64,
                    ) {
                        let mut chunk_buf = Vec::new();
                        if let Ok(consumed) =
                            write_utf8_prefix(&mut chunk_buf, &dec.text_bytes[vis_cursor..])
                        {
                            if serve_q4_len_non_zero_1170_ir(consumed as u64) {
                                vis_cursor += consumed;
                                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                                    on_event(StreamDelta::Visible(s));
                                    if cancel.load(Ordering::Relaxed) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Q4Event::Done(stopped) => {
                    hit_stop = stopped;
                    break;
                }
                Q4Event::Error(e) => return Err(e),
            }
        }
        dec.finish(hit_stop);
        if !cancel.load(Ordering::Relaxed) {
            if serve_q4_cursor_has_pending_1170_ir(
                think_cursor as u64,
                dec.reasoning_bytes.len() as u64,
            ) {
                let tail = String::from_utf8_lossy(&dec.reasoning_bytes[think_cursor..]);
                on_event(StreamDelta::Reasoning(&tail));
            }
            if serve_q4_cursor_has_pending_1170_ir(vis_cursor as u64, dec.text_bytes.len() as u64) {
                let tail = String::from_utf8_lossy(&dec.text_bytes[vis_cursor..]);
                on_event(StreamDelta::Visible(&tail));
            }
        }
        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let chunk_div = self.yield_cfg.chunk_rows.max(1);
        let usage = OpenAiUsage::with_cached_tokens(eff_prompt_len, generated.len(), cached_tokens);
        let visible_text = String::from_utf8_lossy(&dec.text_bytes).into_owned();
        Ok(GenerationOutput {
            model: "qwen4-35b-a3b".to_string(),
            text: visible_text,
            reasoning_content: String::from_utf8_lossy(&dec.reasoning_bytes).into_owned(),
            tool_calls_json: Vec::new(),
            token_ids: generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: eff_prompt_len
                .saturating_sub(cached_tokens)
                .div_ceil(chunk_div),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[path = "serve_qwen4_bench.rs"]
mod bench;
pub use bench::{cmd_bench_prefill_yield, cmd_bench_single_flight};

#[cfg(test)]
#[path = "serve_qwen4_tests.rs"]
mod qwen4_668_tests;
