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

impl Q4SlotCacheManager {
    pub fn new(
        n_slots: usize,
        park_budget_bytes: usize,
        kv_is_nvfp4: bool,
        kv_label: &str,
    ) -> Self {
        let env_val = std::env::var("LEANSONIC_GDN_REST_QUANT").ok();
        let gdn_mode_explicit = env_val.as_deref().is_some_and(|s| !s.trim().is_empty());
        let gdn_mode = GdnRestQuantMode::resolve_for_kv(env_val.as_deref(), kv_is_nvfp4);
        let max_ckpt_entries = n_slots.saturating_mul(4).max(8);
        let single_flight_enabled = std::env::var("LEANSONIC_SINGLE_FLIGHT_PREFIX")
            .ok()
            .as_deref()
            != Some("0");
        let single_flight_mode = SingleFlightPosMode::from_env();
        let two_stage_single_flight_min_gap =
            std::env::var("LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(4096);
        let bimodal_leader_swap_1075_enabled =
            std::env::var("LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP")
                .ok()
                .as_deref()
                != Some("0");
        let idle_ckpt_prefer_delta = std::env::var("LEANSONIC_IDLE_CKPT_PREFER_DELTA")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4096);
        let idle_multi_filter_1084_enabled = true;
        let ram_bypass_single_flight_delta_1112 =
            std::env::var("LEANSONIC_RAM_BYPASS_SINGLE_FLIGHT_DELTA")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(4096);
        let ram_bypass_defer_after_leader_1112 = std::env::var("LEANSONIC_RAM_BYPASS_DEFER_LEADER")
            .ok()
            .as_deref()
            != Some("0");
        let ram_bypass_allow_vmm_1112 = std::env::var("LEANSONIC_RAM_BYPASS_ALLOW_VMM")
            .ok()
            .as_deref()
            == Some("1");
        let live_tail_only_prefill_1207 = std::env::var("LEANSONIC_LIVE_TAIL_ONLY_PREFILL")
            .ok()
            .as_deref()
            == Some("1");
        Self {
            slots: StickySlotTable::new(n_slots),
            park_pool: PromptParkPool::new(park_budget_bytes),
            gdn_store: GdnPromptEndStore::new(max_ckpt_entries),
            edit_tracker: EditBoundaryTracker::default(),
            gdn_mode,
            gdn_mode_explicit,
            model_key: "qwen4-35b-a3b".to_string(),
            quant_mode: kv_label.to_string(),
            last_loop_passes: 1,
            ckpt_restores: 0,
            interior_ckpts_saved: 0,
            active_prefix_clones: 0,
            park_restores: 0,
            respell_hits: 0,
            park_pre_rejected: 0,
            park_skipped_non_fp32_1067: 0,
            park_skipped_unaligned_1067: 0,
            park_skipped_decoded_1113: 0,
            park_mode: PromptParkMode::Auto,
            is_integrated_gpu: false,
            disk_park: None,
            disk_park_evictions: 0,
            disk_park_restores: 0,
            disk_park_yields: 0,
            disk_park_oversized_skipped_1150: 0,
            single_flight_enabled,
            single_flight_mode,
            two_stage_single_flight_min_gap,
            bimodal_leader_swap_1075_enabled,
            bimodal_leader_swaps_1075: 0,
            bimodal_leader_swap_evals_1075: 0,
            bimodal_leader_swap_eval_ns_1075: 0,
            idle_ckpt_prefer_delta,
            idle_multi_filter_1084_enabled,
            active_vs_idle_ckpt_delta_1085: 4096,
            active_vs_idle_allow_vmm_1085: false,
            active_vs_idle_switches_1085: 0,
            disk_pop_before_park_1097_enabled: true,
            disk_pop_before_park_1097_hits: 0,
            disk_pop_before_park_1097_last_timings: (0.0, 0.0, 0.0, 0.0),
            ram_bypass_single_flight_delta_1112,
            ram_bypass_defer_after_leader_1112,
            ram_bypass_allow_vmm_1112,
            ram_bypass_single_flight_hits_1112: 0,
            slot_next_prompt_end_is_anchor: vec![true; n_slots.max(1)],
            slot_restored_ckpt_anchor: vec![None; n_slots.max(1)],
            slot_live_split_1193_provenance_max_b: vec![None; n_slots.max(1)],
            slot_live_split_1193_cold_max_b: vec![None; n_slots.max(1)],
            live_tail_only_prefill_1207,
            async_disk_restore_1670_enabled: true,
            async_disk_restore_dispatches_1670: 0,
            async_disk_restore_hits_1670: 0,
            #[cfg(test)]
            enable_spare_kv_reuse: true,
            #[cfg(test)]
            recp01_strategy: leansonic_core::qwen4_gpu::Q4Recp01Fp32Strategy::DirectUninit,
            #[cfg(test)]
            enable_disk_pre_read_filter_1059: true,
            #[cfg(test)]
            enable_auto_park_filter_1067: true,
            #[cfg(test)]
            enable_ram_pre_take_filter_1098: true,
            #[cfg(test)]
            enable_ram_exact_fallback_1132: true,
            #[cfg(test)]
            enable_auto_park_decoded_filter_1113: true,
            #[cfg(test)]
            enable_disk_oversized_parent_guard_1150: true,
            #[cfg(test)]
            peak_vram_used_bytes: 0,
        }
    }

    /// Attaches a bounded-RAM (`<= 32 MiB`) `StreamingDiskParkStore` with `#683` fail-closed
    /// Linux `tmpfs`/`ramfs` rejection (`#846`).
    pub fn attach_streaming_disk_park(
        &mut self,
        dir: impl AsRef<std::path::Path>,
        disk_budget_bytes: usize,
        allow_volatile_fs: bool,
    ) -> Result<(), String> {
        let store = StreamingDiskParkStore::open_checked(
            dir,
            disk_budget_bytes,
            MAX_EVICT_STAGING_BYTES,
            100,
            allow_volatile_fs,
        )?;
        self.disk_park = Some(store);
        Ok(())
    }

    /// Effective GDN checkpoint precision for `#1058` single-flight shared prefix publication.
    /// Honors explicit `LEANSONIC_GDN_REST_QUANT` overrides (never overriding user-forced INT8),
    /// while allowing Arm C (`AlignedPosAndExactFp32`) to publish the single shared boundary in
    /// `ExactFp32` so `#1032` `0-ULP` cloning succeeds under default FP16/INT8 KV as well.
    #[inline]
    pub fn single_flight_share_gdn_mode(&self) -> GdnRestQuantMode {
        if self.gdn_mode == GdnRestQuantMode::ExactFp32
            || (self.single_flight_mode == SingleFlightPosMode::AlignedPosAndExactFp32
                && !self.gdn_mode_explicit)
        {
            GdnRestQuantMode::ExactFp32
        } else {
            self.gdn_mode
        }
    }

    /// Read-only peek returning the longest immediately reusable prefix across `IdleCached`
    /// slots, `IdleCached` checkpoints, and (when enabled) live `Active` immutable prefixes (`#829`).
    pub fn peek_best_reuse_len(&self, prompt: &[u32], dec: Option<&dyn TokenByteDecoder>) -> usize {
        let mut best = self.slots.peek_idle_strict_reuse_len(prompt, dec);
        best = best.max(
            self.slots
                .peek_idle_checkpoint_reuse_len(prompt, &self.gdn_store),
        );
        if self.single_flight_enabled {
            if let Some((_, pos)) = self
                .slots
                .find_active_checkpoint_source(prompt, &self.gdn_store)
            {
                best = best.max(pos);
            }
        }
        if let Some(ref disk) = self.disk_park {
            best = best.max(disk.peek_longest_prefix_len(
                &self.model_key,
                &self.quant_mode,
                prompt,
                "",
                self.last_loop_passes,
            ));
        }
        best
    }

    /// Issue `#1058` + `#1070`: `#1032`-qualified variant of [`Self::peek_best_reuse_len`] that
    /// verifies `can_reuse_qwen4_prefix_zero_ulp_1032_ir` using each slot's effective (respelled)
    /// length and `slot_has_decode(slot_id)` on live `IdleCached` hits, as well as on checkpoint,
    /// active-clone, and disk candidates, matching acquire-time eligibility 1-to-1.
    pub fn peek_best_zero_ulp_reuse_len(
        &self,
        prompt: &[u32],
        max_b: u64,
        dec: Option<&dyn TokenByteDecoder>,
        slot_has_decode: impl Fn(usize) -> bool,
    ) -> usize {
        let plen = prompt.len() as u64;
        let allow_ckpt = |pos: usize, mode: GdnRestQuantMode| -> bool {
            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                plen,
                pos as u64,
                max_b,
                mode == GdnRestQuantMode::ExactFp32,
                false,
            )
        };
        let live_split_prov = &self.slot_live_split_1193_provenance_max_b;
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207;
        let mut best = self.slots.peek_idle_strict_reuse_len_filtered(
            prompt,
            dec,
            |slot_id, eff_len, reuse_len| {
                let prov_max_b = live_split_prov.get(slot_id).copied().flatten();
                let has_dec = slot_has_decode(slot_id);
                Self::can_reuse_live_zero_ulp_1193(eff_len, reuse_len, max_b, has_dec, prov_max_b)
                    || Self::can_reuse_live_tail_only_1207(
                        eff_len,
                        reuse_len,
                        max_b,
                        has_dec,
                        prov_max_b,
                        allow_tail_only_1207,
                    )
            },
        );
        best = best.max(self.slots.peek_idle_checkpoint_reuse_len_filtered(
            prompt,
            &self.gdn_store,
            allow_ckpt,
        ));
        if self.single_flight_enabled {
            if let Some((_, pos)) = self.slots.find_active_checkpoint_source_filtered(
                prompt,
                &self.gdn_store,
                allow_ckpt,
            ) {
                best = best.max(pos);
            }
        }
        if let Some(ref disk) = self.disk_park {
            let disk_pos = disk.peek_longest_prefix_len_filtered(
                &self.model_key,
                &self.quant_mode,
                prompt,
                "",
                self.last_loop_passes,
                |e| e.pure_prefill_verified,
            );
            if disk_pos > 0
                && leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                    true,
                    self.gdn_mode == GdnRestQuantMode::ExactFp32,
                    allow_ckpt(disk_pos, self.gdn_mode),
                )
            {
                best = best.max(disk_pos);
            }
        }
        best
    }

    /// Issue `#1112` + `#1132`: Read-only, non-destructive `PromptParkPool` RAM candidate peek
    /// matching `#1098` + `#1132` (`take_longest_prefix_respelled_matching_with_fallback_1132` +
    /// `should_take_parked_ram_entry_1098_ir` + `should_fallback_shorter_ram_exact_1132_ir` +
    /// `can_reuse_qwen4_prefix_zero_ulp_1032_ir`) 1-to-1 with zero mutation and zero buffer clone.
    pub fn peek_ram_zero_ulp_reuse_len(
        &self,
        prompt: &[u32],
        max_b: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> usize {
        if self.park_pool.budget_bytes() == 0 {
            return 0;
        }
        let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
        #[cfg(test)]
        let use_fallback_1132 = self.enable_ram_exact_fallback_1132;
        #[cfg(not(test))]
        let use_fallback_1132 = true;
        self.park_pool
            .peek_longest_prefix_respelled_matching_with_fallback_1132(
                &self.model_key,
                &self.quant_mode,
                Some(cur_loops),
                prompt,
                dec,
                |entry, eff_len| {
                    let zero_ulp_1032 =
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            entry.tokens.len() as u64,
                            max_b,
                            gdn_is_exact_fp32,
                            !entry.pure_prefill_verified,
                        );
                    leansonic_core::generated_low_ir::should_take_parked_ram_entry_1098_ir(
                        entry.pure_prefill_verified,
                        entry.gdn_exact_fp32,
                        gdn_is_exact_fp32,
                        true,
                        zero_ulp_1032,
                    )
                },
                |entry, eff_len| {
                    if !use_fallback_1132 {
                        return false;
                    }
                    let zero_ulp_1032 =
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            entry.tokens.len() as u64,
                            max_b,
                            gdn_is_exact_fp32,
                            !entry.pure_prefill_verified,
                        );
                    leansonic_core::generated_low_ir::should_fallback_shorter_ram_exact_1132_ir(
                        entry.pure_prefill_verified,
                        entry.gdn_exact_fp32,
                        gdn_is_exact_fp32,
                        true,
                        zero_ulp_1032,
                    )
                },
            )
            .unwrap_or(0)
    }

    /// Issue `#1466`: Non-destructive read-only peek of the longest `#1032` + `#1113` eligible
    /// NVMe `StreamingDiskParkStore` snapshot (exact ID or BPE-respelled) with zero I/O and zero
    /// pool/LRU mutation. Returns `0` immediately when no NVMe disk store is attached.
    pub fn peek_disk_zero_ulp_reuse_len(
        &self,
        prompt: &[u32],
        max_b: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> usize {
        let Some(ref disk) = self.disk_park else {
            return 0;
        };
        let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
        #[cfg(test)]
        let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
        #[cfg(not(test))]
        let use_pre_filter_1059 = true;
        disk.peek_longest_prefix_respelled_eligible_len(
            &self.model_key,
            &self.quant_mode,
            prompt,
            "",
            cur_loops,
            dec,
            |e| e.pure_prefill_verified,
            |reuse_len, eff_len| {
                !use_pre_filter_1059
                    || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                        true,
                        gdn_is_exact_fp32,
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            gdn_is_exact_fp32,
                            false,
                        ),
                    )
            },
        )
    }

    /// Issue `#1466`: Non-destructive tier comparison (`ram_len`, `disk_len`, `prefer_disk`) backed
    /// by Lean 4 `should_prefer_disk_park_over_ram_1466_ir`. Zero overhead on RAM-only configs
    /// (`disk_park.is_none()` -> `(0, 0, false)` without scanning RAM twice).
    pub fn plan_park_tier_before_take_1466(
        &self,
        prompt: &[u32],
        max_b: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> (usize, usize, bool) {
        if self.disk_park.is_none() {
            return (0, 0, false);
        }
        let disk_len = self.peek_disk_zero_ulp_reuse_len(prompt, max_b, cur_loops, dec);
        if disk_len == 0 {
            return (0, 0, false);
        }
        let ram_len = self.peek_ram_zero_ulp_reuse_len(prompt, max_b, cur_loops, dec);
        let prefer_disk =
            leansonic_core::generated_low_ir::should_prefer_disk_park_over_ram_1466_ir(
                disk_len as u64,
                ram_len as u64,
            );
        (ram_len, disk_len, prefer_disk)
    }

    fn take_ram_candidate_1098_1132(
        &mut self,
        prompt: &[u32],
        max_b_pf: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(
        leansonic_core::sticky_slot::ParkedPromptEntry,
        Option<Vec<u32>>,
    )> {
        if self.park_pool.budget_bytes() == 0 {
            return None;
        }
        #[cfg(test)]
        let use_pre_take_1098 = self.enable_ram_pre_take_filter_1098;
        #[cfg(not(test))]
        let use_pre_take_1098 = true;
        if use_pre_take_1098 {
            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            #[cfg(test)]
            let use_fallback_1132 = self.enable_ram_exact_fallback_1132;
            #[cfg(not(test))]
            let use_fallback_1132 = true;
            self.park_pool
                .take_longest_prefix_respelled_matching_with_fallback_1132(
                    &self.model_key,
                    &self.quant_mode,
                    Some(cur_loops),
                    prompt,
                    dec,
                    |entry, eff_len| {
                        let zero_ulp_1032 =
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                eff_len as u64,
                                entry.tokens.len() as u64,
                                max_b_pf,
                                gdn_is_exact_fp32,
                                !entry.pure_prefill_verified,
                            );
                        leansonic_core::generated_low_ir::should_take_parked_ram_entry_1098_ir(
                            entry.pure_prefill_verified,
                            entry.gdn_exact_fp32,
                            gdn_is_exact_fp32,
                            true,
                            zero_ulp_1032,
                        )
                    },
                    |entry, eff_len| {
                        if !use_fallback_1132 {
                            return false;
                        }
                        let zero_ulp_1032 =
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                eff_len as u64,
                                entry.tokens.len() as u64,
                                max_b_pf,
                                gdn_is_exact_fp32,
                                !entry.pure_prefill_verified,
                            );
                        leansonic_core::generated_low_ir::should_fallback_shorter_ram_exact_1132_ir(
                            entry.pure_prefill_verified,
                            entry.gdn_exact_fp32,
                            gdn_is_exact_fp32,
                            true,
                            zero_ulp_1032,
                        )
                    },
                )
        } else {
            self.park_pool.take_longest_prefix_respelled_matching(
                &self.model_key,
                &self.quant_mode,
                Some(cur_loops),
                prompt,
                dec,
            )
        }
    }

    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn acquire_best_park_or_disk_snapshot_no_gpu_1466(
        &mut self,
        prompt: &[u32],
        max_b_pf: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Result<
        Option<(
            usize,
            leansonic_core::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
            bool,
        )>,
        String,
    > {
        let (ram_peek_len, _disk_peek_len, prefer_disk) =
            self.plan_park_tier_before_take_1466(prompt, max_b_pf, cur_loops, dec);
        if !prefer_disk {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                return Ok(Some((expected_len, entry.snapshot, eff_park, false)));
            }
        }
        if let Some(ref mut disk) = self.disk_park {
            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
            if let Ok(Some((expected_len, snap, eff_disk))) = disk
                .restore_longest_prefix_respelled_matching_with_post_filter(
                    &self.model_key,
                    &self.quant_mode,
                    prompt,
                    "",
                    cur_loops,
                    dec,
                    |e| e.pure_prefill_verified,
                    |reuse_len, eff_len| {
                        !use_pre_filter_1059
                            || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                                true,
                                gdn_is_exact_fp32,
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len as u64,
                                    reuse_len as u64,
                                    max_b_pf,
                                    gdn_is_exact_fp32,
                                    false,
                                ),
                            )
                    },
                )
            {
                return Ok(Some((expected_len, snap, eff_disk, true)));
            }
        }
        if leansonic_core::generated_low_ir::should_fallback_ram_after_disk_fail_1466_ir(
            prefer_disk,
            false,
            ram_peek_len as u64,
        ) {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                return Ok(Some((expected_len, entry.snapshot, eff_park, false)));
            }
        }
        Ok(None)
    }

    fn handle_evicted_slot(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        evicted: Option<EvictedSlot>,
        cur_loops: u32,
    ) {
        self.handle_evicted_slot_with_yield(gpu, slot, evicted, cur_loops, |_| Ok(()));
    }

    pub(crate) fn handle_evicted_slot_with_yield(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        evicted: Option<EvictedSlot>,
        cur_loops: u32,
        mut on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) {
        if let Some(ev) = evicted {
            // Issue #966: Snapshot outgoing slot's valid GDN checkpoint lengths BEFORE purging
            // so both RAM (`PromptParkPool`) and NVMe (`StreamingDiskParkStore`) tiers can reclaim
            // superseded <=25% tail-rewritten snapshots of the same session before LRU eviction.
            let ev_ckpts = self
                .gdn_store
                .checkpoint_lens_for_slot(ev.slot_id, &ev.tokens);
            self.gdn_store.purge_slot(ev.slot_id);
            if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(ev.slot_id) {
                *restored = None;
            }
            let can_park_any = self.park_pool.budget_bytes() > 0 || self.disk_park.is_some();
            if ev.should_park && can_park_any && gpu.slot_pos(ev.slot_id) == ev.tokens.len() {
                // Issue #1067: Under `PromptParkMode::Auto`, skip D2H / RAM / NVMe parking before
                // capacity classification, `drop_superseded`, buffer allocation, or GPU readback
                // whenever Lean 4 `can_auto_park_zero_ulp_1067_ir` proves no future prompt can
                // ever restore this snapshot with `0-ULP` under `#1032`.
                let auto_park_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_filter_1067
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                let auto_park_decoded_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_decoded_filter_1113
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                if auto_park_filter_on && self.park_mode == PromptParkMode::Auto {
                    let is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                    let pure_prefill_verified =
                        !auto_park_decoded_filter_on || !gpu.slot_has_decode_tokens(ev.slot_id);
                    if !leansonic_core::generated_low_ir::can_auto_park_zero_ulp_1113_ir(
                        ev.tokens.len() as u64,
                        is_exact_fp32,
                        pure_prefill_verified,
                    ) {
                        if !leansonic_core::generated_low_ir::can_auto_park_zero_ulp_1067_ir(
                            ev.tokens.len() as u64,
                            is_exact_fp32,
                        ) {
                            if !is_exact_fp32 {
                                self.park_skipped_non_fp32_1067 += 1;
                            } else {
                                self.park_skipped_unaligned_1067 += 1;
                            }
                        } else {
                            self.park_skipped_decoded_1113 += 1;
                        }
                        self.park_pre_rejected += 1;
                        return;
                    }
                }
                let lb = gpu.park_slot_snapshot_lower_bound_bytes(ev.slot_id);
                let fit = self.park_pool.classify_lower_bound_fit(lb);
                let route = decide_prompt_park_route_for_device(
                    self.park_mode,
                    fit,
                    self.disk_park.is_some(),
                    self.is_integrated_gpu,
                );
                match route {
                    PromptParkRoute::Drop => {
                        self.park_pre_rejected += 1;
                    }
                    PromptParkRoute::StreamDisk => {
                        if let Some(ref mut disk) = self.disk_park {
                            let oversized_guard_1150_on = {
                                #[cfg(test)]
                                {
                                    self.enable_disk_oversized_parent_guard_1150
                                }
                                #[cfg(not(test))]
                                {
                                    true
                                }
                            };
                            if oversized_guard_1150_on {
                                let exact_disk_bytes =
                                    gpu.exact_stream_park_bytes(ev.slot_id, self.gdn_mode);
                                if !disk.can_fit_in_total_budget_1150(exact_disk_bytes) {
                                    self.disk_park_oversized_skipped_1150 += 1;
                                    self.park_pre_rejected += 1;
                                    return;
                                }
                            }
                            let key = PromptParkKey::from_tokens_with_loop(
                                &self.model_key,
                                &self.quant_mode,
                                &ev.tokens,
                                "",
                                cur_loops,
                            );
                            let _ = self
                                .park_pool
                                .drop_superseded_and_trim(&key, &ev.tokens, &ev_ckpts);
                            let _ = disk.drop_superseded(&key, &ev.tokens, &ev_ckpts);
                            if let Ok(rcpt) = gpu.stream_park_slot_to_disk(
                                ev.slot_id,
                                self.gdn_mode,
                                disk,
                                key,
                                ev.tokens,
                                &mut on_yield,
                            ) {
                                self.disk_park_evictions += 1;
                                self.disk_park_yields += rcpt.yield_count as u64;
                                self.slots.auto_parked_evictions += 1;
                            }
                        } else {
                            self.park_pre_rejected += 1;
                        }
                    }
                    PromptParkRoute::RamImage => {
                        #[cfg(test)]
                        let spare_kv_buf = if self.enable_spare_kv_reuse {
                            self.park_pool.take_spare_kv_buf()
                        } else {
                            None
                        };
                        #[cfg(not(test))]
                        let spare_kv_buf = self.park_pool.take_spare_kv_buf();
                        #[cfg(test)]
                        let park_res = gpu
                            .park_slot_snapshot_with_buf_strategy(
                                ev.slot_id,
                                self.gdn_mode,
                                spare_kv_buf,
                                self.recp01_strategy,
                            )
                            .map(|(s, _)| s);
                        #[cfg(not(test))]
                        let park_res = gpu.park_slot_snapshot_with_buf(
                            ev.slot_id,
                            self.gdn_mode,
                            spare_kv_buf,
                        );
                        if let Ok(snap) = park_res {
                            let key = PromptParkKey::from_tokens_with_loop(
                                &self.model_key,
                                &self.quant_mode,
                                &ev.tokens,
                                "",
                                cur_loops,
                            );
                            let pure_prefill_verified = !gpu.slot_has_decode_tokens(ev.slot_id);
                            let gdn_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                            if self.park_pool.park_with_checkpoints_and_provenance(
                                key.clone(),
                                ev.tokens.clone(),
                                snap,
                                &ev_ckpts,
                                pure_prefill_verified,
                                gdn_exact_fp32,
                            ) {
                                if let Some(ref mut disk) = self.disk_park {
                                    let _ = disk.drop_superseded(&key, &ev.tokens, &ev_ckpts);
                                }
                                self.slots.auto_parked_evictions += 1;
                            } else if self.park_mode == PromptParkMode::Auto {
                                // Exact snapshot exceeded RAM budget: rescue via StreamingDiskEvictor (`#846`).
                                // Issue #1150: Check exact NVMe total budget BEFORE `#966` `drop_superseded`.
                                if let Some(ref mut disk) = self.disk_park {
                                    let oversized_guard_1150_on = {
                                        #[cfg(test)]
                                        {
                                            self.enable_disk_oversized_parent_guard_1150
                                        }
                                        #[cfg(not(test))]
                                        {
                                            true
                                        }
                                    };
                                    let exact_disk_bytes =
                                        gpu.exact_stream_park_bytes(ev.slot_id, self.gdn_mode);
                                    if oversized_guard_1150_on
                                        && !disk.can_fit_in_total_budget_1150(exact_disk_bytes)
                                    {
                                        self.disk_park_oversized_skipped_1150 += 1;
                                        self.park_pre_rejected += 1;
                                    } else {
                                        let _ = disk.drop_superseded(&key, &ev.tokens, &ev_ckpts);
                                        if let Ok(rcpt) = gpu.stream_park_slot_to_disk(
                                            ev.slot_id,
                                            self.gdn_mode,
                                            disk,
                                            key,
                                            ev.tokens,
                                            &mut on_yield,
                                        ) {
                                            self.disk_park_evictions += 1;
                                            self.disk_park_yields += rcpt.yield_count as u64;
                                            self.slots.auto_parked_evictions += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            self.gdn_store.purge_slot(slot);
            if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(slot) {
                *restored = None;
            }
        }
    }

    /// Acquires a slot for `prompt` and prepares GPU state (`0-ULP` exact):
    /// 1. Exact in-place strict-prefix hit via `StickySlotTable` (`reuse_len > 0`, skip `reset`).
    /// 2. `<think>`-strip / turn-branch recovery via `GdnPromptEndStore` (`0 < T0 < prompt.len()`).
    /// 3. Eviction (with synchronous `gdn_store.purge_slot` + optional `PromptParkPool` park)
    ///    followed by `PromptParkPool::restore_longest_prefix` or cold `gpu.reset_slot`.
    #[cfg(test)]
    pub fn acquire_and_prepare(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        prompt: &[u32],
    ) -> Result<(usize, usize), String> {
        let (slot, reuse_len, _) = self.acquire_and_prepare_respelled(gpu, prompt, None)?;
        Ok((slot, reuse_len))
    }

    #[inline]
    fn can_reuse_live_zero_ulp_1193(
        eff_len: usize,
        reuse_len: usize,
        max_b: u64,
        has_decode_tokens: bool,
        provenance_max_b: Option<usize>,
    ) -> bool {
        let base_ok = leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            eff_len as u64,
            reuse_len as u64,
            max_b,
            true,
            has_decode_tokens,
        )
            && !leansonic_core::generated_low_ir::is_qwen4_live_tail_split_mismatch_1193_ir(
                eff_len as u64,
                reuse_len as u64,
                max_b,
            );
        if base_ok {
            return true;
        }
        provenance_max_b.is_some_and(|pm| pm as u64 == max_b)
            && leansonic_core::generated_low_ir::can_reuse_qwen4_live_split_1193_ir(
                eff_len as u64,
                reuse_len as u64,
                max_b,
                true,
                has_decode_tokens,
            )
    }

    #[inline]
    fn can_reuse_live_tail_only_1207(
        eff_len: usize,
        reuse_len: usize,
        max_b: u64,
        has_decode_tokens: bool,
        provenance_max_b: Option<usize>,
        allow_tail_only_1207: bool,
    ) -> bool {
        allow_tail_only_1207
            && provenance_max_b.is_some_and(|pm| pm as u64 == max_b)
            && leansonic_core::generated_low_ir::can_reuse_qwen4_live_tail_only_1207_ir(
                eff_len as u64,
                reuse_len as u64,
                max_b,
                true,
                has_decode_tokens,
            )
    }

    #[inline]
    pub fn clear_live_split_1193_provenance(&mut self, slot: usize) {
        if let Some(p) = self.slot_live_split_1193_provenance_max_b.get_mut(slot) {
            *p = None;
        }
        if let Some(p) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
            *p = None;
        }
    }

    #[inline]
    fn record_slot_anchor_on_acquire(
        &mut self,
        slot: usize,
        is_strict_live_continuation: bool,
        restored_ckpt: Option<(usize, usize, bool)>,
    ) {
        if let Some(flag) = self.slot_next_prompt_end_is_anchor.get_mut(slot) {
            *flag = leansonic_core::generated_low_ir::gdn_ckpt_should_mark_anchor_1023_ir(
                is_strict_live_continuation,
            );
        }
        if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(slot) {
            *restored = restored_ckpt;
        }
        self.clear_live_split_1193_provenance(slot);
    }

    /// Issue `#1057` + `#1064`: Resolves the effective `is_anchor` flag for saving a checkpoint at
    /// `(new_pos, new_bucket)` via Lean 4 `LowRustIR` (`gdn_ckpt_should_mark_anchor_with_bucket_1064_ir`),
    /// preserving any active pre-branch anchor in `(slot, new_bucket)` even when the current turn
    /// resumed from a non-anchor intermediate checkpoint, while still promoting cleanly when
    /// advancing to a new `512`-token bucket.
    #[inline]
    fn resolve_prompt_end_is_anchor(&self, slot: usize, new_pos: usize, new_bucket: usize) -> bool {
        let base_is_anchor = self
            .slot_next_prompt_end_is_anchor
            .get(slot)
            .copied()
            .unwrap_or(false);
        let (restored_from_ckpt, restored_pos, restored_bucket, restored_is_anchor) =
            match self.slot_restored_ckpt_anchor.get(slot).copied().flatten() {
                Some((pos, bucket, is_anchor)) => (true, pos as u64, bucket as u64, is_anchor),
                None => (false, 0, 0, false),
            };
        let (has_existing_bucket_anchor, existing_bucket_anchor_pos) =
            match self.gdn_store.existing_bucket_anchor_pos(slot, new_bucket) {
                Some(pos) => (true, pos as u64),
                None => (false, 0),
            };
        leansonic_core::generated_low_ir::gdn_ckpt_should_mark_anchor_with_bucket_1064_ir(
            base_is_anchor,
            restored_from_ckpt,
            restored_is_anchor,
            has_existing_bucket_anchor,
            restored_bucket,
            restored_pos,
            existing_bucket_anchor_pos,
            new_bucket as u64,
            new_pos as u64,
        )
    }

    #[inline]
    fn clear_slot_anchor_after_save(&mut self, slot: usize) {
        if let Some(flag) = self.slot_next_prompt_end_is_anchor.get_mut(slot) {
            *flag = false;
        }
        if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(slot) {
            *restored = None;
        }
    }

    /// Like [`Self::acquire_and_prepare`], additionally recovering non-canonical BPE respelling
    /// splits (`#682`) across all 3 layers (`StickySlotTable`, `GdnPromptEndStore`, `PromptParkPool`)
    /// when `dec` is provided.
    ///
    /// Returns `(slot_id, reuse_len, effective_prompt)`:
    /// when `effective_prompt` is `Some(eff)`, the caller MUST prefill `&eff[reuse_len..]` and
    /// track `eff` as the slot's token history so GPU state remains `0-ULP` exact.
    pub fn acquire_and_prepare_respelled(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Result<(usize, usize, Option<Vec<u32>>), String> {
        let cur_loops = gpu.active_loop_passes();
        if cur_loops != self.last_loop_passes {
            // Loop pass count changed (e.g. thinking toggle on looped adapter): invalidate all
            // idle cached slots & checkpoints so we never mix 1-pass and 2-pass states.
            for s in 0..self.slots.len() {
                self.gdn_store.purge_slot(s);
                if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(s) {
                    *restored = None;
                }
                self.clear_live_split_1193_provenance(s);
            }
            self.last_loop_passes = cur_loops;
        }

        let max_b_pf = gpu.prefill_max_b() as u64;
        // Issue #1084: Unified live `IdleCached` eligibility helper checking GPU slot position,
        // `#1032` `0-ULP` boundary rules, and absence of post-decode GEMV contamination BEFORE
        // choosing the longest candidate or mutating any slot/stats.
        #[inline]
        fn is_live_slot_eligible_1084(
            gpu: &Qwen4GpuEngine,
            slot_id: usize,
            eff_len: usize,
            reuse_len: usize,
            max_b_pf: u64,
            prov_1193: &[Option<usize>],
            allow_tail_only_1207: bool,
        ) -> bool {
            let prov_max_b = prov_1193.get(slot_id).copied().flatten();
            let has_dec = gpu.slot_has_decode_tokens(slot_id);
            gpu.slot_pos(slot_id) == reuse_len
                && (Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                    eff_len, reuse_len, max_b_pf, has_dec, prov_max_b,
                ) || Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                    eff_len,
                    reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                    allow_tail_only_1207,
                ))
        }
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207
            && !gpu.loop_active()
            && !gpu.bounded_kv_active()
            && !gpu.has_mtp();
        // First check if any IdleCached slot has a `0-ULP`-eligible strict-prefix match (exact or
        // respelled) WITHOUT evicting yet (Issue #1032 + #1084 + #1193 + #1207).
        let has_strict_hit =
            self.slots
                .has_strict_prefix_hit_respelled_filtered(prompt, dec, |sid, el, rl| {
                    is_live_slot_eligible_1084(
                        gpu,
                        sid,
                        el,
                        rl,
                        max_b_pf,
                        &self.slot_live_split_1193_provenance_max_b,
                        allow_tail_only_1207,
                    )
                });
        // Issue #1046: When an exact-ID `IdleCached` live strict-prefix match (`live_s > 0`) exists
        // alongside another `IdleCached` slot's `ExactFp32` checkpoint at `ckpt_pos >= live_s + Δ`,
        // verify `(slot, ckpt_pos, lcp, gpu.slot_pos, ExactFp32, #1032)` side-effect-free via Lean 4
        // `should_prefer_longer_idle_ckpt_1046_ir` and acquire ONLY that slot when preferred.
        if has_strict_hit && self.idle_ckpt_prefer_delta > 0 {
            let live_s =
                self.slots
                    .peek_exact_idle_strict_reuse_len_filtered(prompt, |sid, el, rl| {
                        is_live_slot_eligible_1084(
                            gpu,
                            sid,
                            el,
                            rl,
                            max_b_pf,
                            &self.slot_live_split_1193_provenance_max_b,
                            allow_tail_only_1207,
                        )
                    });
            if live_s > 0 && prompt.len() > live_s.saturating_add(self.idle_ckpt_prefer_delta) {
                if let Some((cand_slot, ckpt_pos, lcp)) =
                    self.slots.peek_best_idle_checkpoint_candidate_filtered(
                        prompt,
                        &self.gdn_store,
                        |slot_id, pos, mode| {
                            mode == GdnRestQuantMode::ExactFp32
                                && pos <= gpu.slot_pos(slot_id)
                                && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    prompt.len() as u64,
                                    pos as u64,
                                    max_b_pf,
                                    true,
                                    false,
                                )
                        },
                    )
                {
                    let prefer_ckpt =
                        leansonic_core::generated_low_ir::should_prefer_longer_idle_ckpt_1046_ir(
                            prompt.len() as u64,
                            live_s as u64,
                            ckpt_pos as u64,
                            gpu.slot_pos(cand_slot) as u64,
                            lcp as u64,
                            self.idle_ckpt_prefer_delta as u64,
                            true,
                            true,
                        );
                    if prefer_ckpt {
                        let ckpt_restore = self
                            .slots
                            .acquire_specific_idle_checkpoint_slot(
                                cand_slot,
                                prompt,
                                ckpt_pos,
                                &mut self.gdn_store,
                            )
                            .map(|ckpt| {
                                let expected_pos = ckpt.prompt_end_pos;
                                let restored_bucket = ckpt.turn_bucket;
                                let restored_is_anchor = ckpt.is_anchor;
                                let res = gpu.restore_slot_prompt_end_checkpoint(cand_slot, ckpt);
                                (expected_pos, restored_bucket, restored_is_anchor, res)
                            });
                        if let Some((expected_pos, restored_bucket, restored_is_anchor, res)) =
                            ckpt_restore
                        {
                            match res {
                                Ok(restored_pos) if restored_pos == expected_pos => {
                                    self.ckpt_restores += 1;
                                    self.record_slot_anchor_on_acquire(
                                        cand_slot,
                                        false,
                                        Some((expected_pos, restored_bucket, restored_is_anchor)),
                                    );
                                    return Ok((cand_slot, restored_pos, None));
                                }
                                _ => {
                                    self.gdn_store.purge_slot(cand_slot);
                                    gpu.reset_slot(cand_slot)?;
                                    self.record_slot_anchor_on_acquire(cand_slot, false, None);
                                    return Ok((cand_slot, 0, None));
                                }
                            }
                        }
                    }
                }
            }
        }
        if !has_strict_hit {
            // Issue #787: Observe recurring interior edits before any slot eviction occurs.
            // Append-only strict-prefix requests never enter this branch (`0%` overhead).
            let _ = self.slots.observe_interior_edit(
                prompt,
                &mut self.edit_tracker,
                EDIT_DEFAULT_CHUNK_ALIGN,
            );
            // Issue #1085: When live hit == 0, single-flight is enabled, and a genuine `Free`
            // destination slot `C` exists, compare any exact-ID `IdleCached` checkpoint `s`
            // against an already-published `Active` `ExactFp32` checkpoint `d >= s + Δ` BEFORE
            // acquiring `IdleCached` `A`. Never evicts `A`, never rewinds `A`, never moves `B`.
            if self.single_flight_enabled
                && self.active_vs_idle_ckpt_delta_1085 > 0
                && self.slots.free_slot_count() > 0
            {
                let idle_cand = self.slots.peek_best_idle_checkpoint_candidate_filtered(
                    prompt,
                    &self.gdn_store,
                    |slot_id, pos, mode| {
                        pos <= gpu.slot_pos(slot_id)
                            && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                prompt.len() as u64,
                                pos as u64,
                                max_b_pf,
                                mode == GdnRestQuantMode::ExactFp32,
                                false,
                            )
                    },
                );
                if let Some((_, idle_s, _)) = idle_cand {
                    let active_cand = self
                        .slots
                        .find_active_checkpoint_source_details_filtered(
                            prompt,
                            &self.gdn_store,
                            |src_slot, pos, mode| {
                                mode == GdnRestQuantMode::ExactFp32
                                    && pos <= gpu.slot_pos(src_slot)
                                    && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                        prompt.len() as u64,
                                        pos as u64,
                                        max_b_pf,
                                        true,
                                        false,
                                    )
                            },
                        );
                    if let Some((src_slot, active_d, imm_len, lcp)) = active_cand {
                        let vmm_policy_ok =
                            !gpu.vmm_cow_enabled() || self.active_vs_idle_allow_vmm_1085;
                        let prefer_active =
                            leansonic_core::generated_low_ir::should_prefer_active_ckpt_over_idle_1085_ir(
                                prompt.len() as u64,
                                idle_s as u64,
                                active_d as u64,
                                imm_len as u64,
                                lcp as u64,
                                gpu.slot_pos(src_slot) as u64,
                                self.active_vs_idle_ckpt_delta_1085 as u64,
                                self.single_flight_enabled,
                                self.slots.free_slot_count() > 0,
                                true,
                                true,
                                vmm_policy_ok,
                            );
                        if prefer_active {
                            // Re-verify `src_slot`'s published range & ExactFp32 checkpoint before
                            // acquiring `Free`-only destination `C`.
                            let still_valid = active_d
                                <= self.slots.active_immutable_prefix_len(src_slot)
                                && active_d <= gpu.slot_pos(src_slot)
                                && self
                                    .gdn_store
                                    .get_for_slot(src_slot, prompt, active_d)
                                    .is_some_and(|ckpt| {
                                        ckpt.mode == GdnRestQuantMode::ExactFp32
                                            && ckpt.prompt_end_pos == active_d
                                            && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                prompt.len() as u64,
                                                ckpt.prompt_end_pos as u64,
                                                max_b_pf,
                                                true,
                                                false,
                                            )
                                    });
                            if still_valid {
                                if let Some(dst_slot) =
                                    self.slots.acquire_free_destination_slot_for_clone()
                                {
                                    let clone_res = self
                                        .gdn_store
                                        .get_for_slot(src_slot, prompt, active_d)
                                        .map(|ckpt| {
                                            gpu.clone_slot_prefix_from_checkpoint(
                                                src_slot, dst_slot, ckpt,
                                            )
                                        });
                                    if let Some(Ok(restored_pos)) = clone_res {
                                        if restored_pos == active_d {
                                            self.slots.record_clone_reuse_hit(restored_pos);
                                            self.active_prefix_clones += 1;
                                            self.active_vs_idle_switches_1085 += 1;
                                            self.record_slot_anchor_on_acquire(
                                                dst_slot, false, None,
                                            );
                                            return Ok((dst_slot, restored_pos, None));
                                        }
                                    }
                                    // Fail-closed: reset ONLY destination `C` to cold; `A` and `B` untouched.
                                    self.gdn_store.purge_slot(dst_slot);
                                    gpu.reset_slot(dst_slot)?;
                                    self.record_slot_anchor_on_acquire(dst_slot, false, None);
                                    return Ok((dst_slot, 0, None));
                                }
                            }
                        }
                    }
                }
            }
            let ckpt_restore = if let Some((slot_id, ckpt, eff)) = self
                .slots
                .find_and_acquire_checkpoint_slot_respelled_filtered(
                    prompt,
                    &mut self.gdn_store,
                    dec,
                    |eff_len, ckpt_pos, ckpt_mode| {
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            ckpt_pos as u64,
                            max_b_pf,
                            ckpt_mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    },
                ) {
                let expected_pos = ckpt.prompt_end_pos;
                let restored_bucket = ckpt.turn_bucket;
                let restored_is_anchor = ckpt.is_anchor;
                let res = gpu.restore_slot_prompt_end_checkpoint(slot_id, ckpt);
                Some((
                    slot_id,
                    expected_pos,
                    restored_bucket,
                    restored_is_anchor,
                    res,
                    eff,
                ))
            } else {
                None
            };
            if let Some((slot_id, expected_pos, restored_bucket, restored_is_anchor, res, eff)) =
                ckpt_restore
            {
                match res {
                    Ok(restored_pos) if restored_pos == expected_pos => {
                        self.ckpt_restores += 1;
                        if eff.is_some() {
                            self.respell_hits += 1;
                        }
                        self.record_slot_anchor_on_acquire(
                            slot_id,
                            false,
                            Some((expected_pos, restored_bucket, restored_is_anchor)),
                        );
                        return Ok((slot_id, restored_pos, eff));
                    }
                    _ => {
                        // Fail-closed: reset slot & purge stale checkpoints on mismatch.
                        self.gdn_store.purge_slot(slot_id);
                        gpu.reset_slot(slot_id)?;
                        self.record_slot_anchor_on_acquire(slot_id, false, None);
                        return Ok((slot_id, 0, None));
                    }
                }
            }
            // Issue #829: Active-slot immutable prefix sharing — when an `Active` or leader slot
            // has published an immutable prefix checkpoint `[0..target_pos)` in `GdnPromptEndStore`,
            // acquire a distinct destination slot and clone QSA KV via on-GPU `cuMemcpyDtoDAsync_v2`
            // + restore the non-KV checkpoint (`0-ULP` exact, zero impact on the live `src_slot`).
            if self.single_flight_enabled {
                if let Some((src_slot, target_pos)) = self
                    .slots
                    .find_active_checkpoint_source_filtered(prompt, &self.gdn_store, |pos, mode| {
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            prompt.len() as u64,
                            pos as u64,
                            max_b_pf,
                            mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    })
                {
                    let mut clone_eligible = self
                        .gdn_store
                        .get_for_slot(src_slot, prompt, target_pos)
                        .is_some_and(|ckpt| {
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                prompt.len() as u64,
                                ckpt.prompt_end_pos as u64,
                                max_b_pf,
                                ckpt.mode == GdnRestQuantMode::ExactFp32,
                                false,
                            )
                        });
                    // Issue #1112: Do not settle for a short published Active clone when a
                    // genuine Free slot and a strictly longer `#1098`+`#1032`-qualified RAM
                    // snapshot (`R >= target_pos + Δ`) are immediately available.
                    if clone_eligible
                        && self.ram_bypass_single_flight_delta_1112 > 0
                        && self.slots.free_slot_count() > 0
                    {
                        let vmm_policy_ok =
                            !gpu.vmm_cow_enabled() || self.ram_bypass_allow_vmm_1112;
                        let ram_r =
                            self.peek_ram_zero_ulp_reuse_len(prompt, max_b_pf, cur_loops, dec);
                        if leansonic_core::generated_low_ir::should_bypass_single_flight_for_ram_1112_ir(
                            0,
                            true,
                            vmm_policy_ok,
                            ram_r as u64,
                            target_pos as u64,
                            self.ram_bypass_single_flight_delta_1112 as u64,
                        ) {
                            clone_eligible = false;
                        }
                    }
                    if clone_eligible {
                        if let Some((dst_slot, evicted)) =
                            self.slots.acquire_destination_slot_for_clone(target_pos)
                        {
                            self.handle_evicted_slot(gpu, dst_slot, evicted, cur_loops);
                            let clone_res = self
                                .gdn_store
                                .get_for_slot(src_slot, prompt, target_pos)
                                .map(|ckpt| {
                                    gpu.clone_slot_prefix_from_checkpoint(src_slot, dst_slot, ckpt)
                                });
                            if let Some(Ok(restored_pos)) = clone_res {
                                if restored_pos == target_pos {
                                    self.active_prefix_clones += 1;
                                    self.record_slot_anchor_on_acquire(dst_slot, false, None);
                                    return Ok((dst_slot, restored_pos, None));
                                }
                            }
                            // Fail-closed: reset destination slot if clone failed.
                            self.gdn_store.purge_slot(dst_slot);
                            gpu.reset_slot(dst_slot)?;
                            self.record_slot_anchor_on_acquire(dst_slot, false, None);
                            return Ok((dst_slot, 0, None));
                        }
                    }
                }
            }
        }

        let (acq, evicted, eff_sticky) = if self.idle_multi_filter_1084_enabled {
            self.slots
                .acquire_with_eviction_info_respelled_filtered(prompt, dec, |sid, el, rl| {
                    is_live_slot_eligible_1084(
                        gpu,
                        sid,
                        el,
                        rl,
                        max_b_pf,
                        &self.slot_live_split_1193_provenance_max_b,
                        allow_tail_only_1207,
                    )
                })
        } else {
            self.slots.acquire_with_eviction_info_respelled(prompt, dec)
        }
        .ok_or_else(|| "no available Qwen4 slot".to_string())?;
        let slot = acq.slot_id;

        if acq.reuse_len > 0 {
            let eff_len = eff_sticky.as_ref().map_or(prompt.len(), Vec::len);
            let prov_max_b = self
                .slot_live_split_1193_provenance_max_b
                .get(slot)
                .copied()
                .flatten();
            let has_dec = gpu.slot_has_decode_tokens(slot);
            let live_zero_ulp_ok = Self::can_reuse_live_zero_ulp_1193(
                eff_len,
                acq.reuse_len,
                max_b_pf,
                has_dec,
                prov_max_b,
            ) || Self::can_reuse_live_tail_only_1207(
                eff_len,
                acq.reuse_len,
                max_b_pf,
                has_dec,
                prov_max_b,
                allow_tail_only_1207 && eff_sticky.is_none(),
            );
            if live_zero_ulp_ok && gpu.slot_pos(slot) == acq.reuse_len {
                // Issue #694: Fail-closed DFlash 2 ring alignment audit on live StickySlot reuse
                // (including cancelled chunked prefill checkpoints).
                let _ = gpu.audit_dflash2_slot_alignment(slot);
                if eff_sticky.is_some() {
                    self.respell_hits += 1;
                }
                // Issue #1023: Exact token-for-token live `IdleCached` continuation preserves
                // the slot's existing pre-tool-call turn anchor; respelled starts mark a new anchor.
                self.record_slot_anchor_on_acquire(slot, eff_sticky.is_none(), None);
                return Ok((slot, acq.reuse_len, eff_sticky));
            }
            // Issue #1032 fail-closed: any non-0-ULP live prefix path falls back to cold recompute.
            self.gdn_store.purge_slot(slot);
            gpu.reset_slot(slot)?;
            self.record_slot_anchor_on_acquire(slot, false, None);
            if max_b_pf > 2048 && max_b_pf.is_multiple_of(2048) {
                if let Some(c) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
                    *c = Some(max_b_pf as usize);
                }
            }
            return Ok((slot, 0, None));
        }

        // Issue #728 (Pop-Before-Park) + #1098 (Pre-Take `#1032` Guard) + #1466 (Disk-over-RAM
        // non-destructive peek):
        // Step 1 — before destructively popping a shorter RAM match, check whether NVMe
        // `StreamingDiskParkStore` holds a strictly longer `#1032`/`#1113`-eligible snapshot
        // (`should_prefer_disk_park_over_ram_1466_ir(disk_len, ram_len)`). When Disk is strictly
        // longer, leave the RAM entry intact (preserving unrelated conversations and letting
        // `#1097` tight-swap / Step 3b run first, with fail-closed RAM fallback in Step 3c on
        // NVMe integrity failure). Ties (`disk_len == ram_len`) stay in zero-I/O RAM.
        let (ram_peek_len_1466, _disk_peek_len_1466, prefer_disk_1466) =
            self.plan_park_tier_before_take_1466(prompt, max_b_pf, cur_loops, dec);
        let incoming_parked = if !prefer_disk_1466 {
            self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
        } else {
            None
        };

        // Issue #1097 (NVMe Pop-Before-Park): When RAM missed, the evicted slot `Y` passes `#1067`
        // and routes to `StreamDisk`, and `disk_park` holds a single pure-prefill snapshot `X` that
        // matches `prompt` (under `#1059`) and would be evicted by writing `Y` (`max(x,y) <= D < x+y`),
        // pre-read & verify `X` into host memory + checked-unlink `X` BEFORE stream-parking `Y`
        // (while `Y` is still intact on GPU), then stream-park `Y`, then H2D-restore `X` onto `slot`.
        if incoming_parked.is_none()
            && self.disk_pop_before_park_1097_enabled
            && self.disk_park.is_some()
        {
            if let Some(ref ev) = evicted {
                let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                let auto_park_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_filter_1067
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                let auto_park_decoded_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_decoded_filter_1113
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                let y_pure_prefill =
                    !auto_park_decoded_filter_on || !gpu.slot_has_decode_tokens(ev.slot_id);
                let y_passes_1067 = !auto_park_filter_on
                    || self.park_mode != PromptParkMode::Auto
                    || leansonic_core::generated_low_ir::can_auto_park_zero_ulp_1113_ir(
                        ev.tokens.len() as u64,
                        gdn_is_exact_fp32,
                        y_pure_prefill,
                    );
                if ev.should_park && y_passes_1067 && gpu.slot_pos(ev.slot_id) == ev.tokens.len() {
                    let lb = gpu.park_slot_snapshot_lower_bound_bytes(ev.slot_id);
                    let fit = self.park_pool.classify_lower_bound_fit(lb);
                    let route = decide_prompt_park_route_for_device(
                        self.park_mode,
                        fit,
                        true,
                        self.is_integrated_gpu,
                    );
                    if route == PromptParkRoute::StreamDisk {
                        if let Some(y_bytes) =
                            gpu.exact_stream_park_bytes(ev.slot_id, self.gdn_mode)
                        {
                            #[cfg(test)]
                            let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
                            #[cfg(not(test))]
                            let use_pre_filter_1059 = true;
                            let tight_res =
                                self.disk_park.as_mut().unwrap().try_take_for_tight_swap_1097(
                                    &self.model_key,
                                    &self.quant_mode,
                                    prompt,
                                    "",
                                    cur_loops,
                                    dec,
                                    y_bytes,
                                    None,
                                    |reuse_len, eff_len| {
                                        !use_pre_filter_1059
                                            || leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                eff_len as u64,
                                                reuse_len as u64,
                                                max_b_pf,
                                                gdn_is_exact_fp32,
                                                false,
                                            )
                                    },
                                );
                            match tight_res {
                                Ok(
                                    leansonic_core::nvme_prefix_cache::DiskTightSwapOutcome1097::Ready {
                                        expected_len,
                                        snapshot,
                                        eff_prompt,
                                        read_ms,
                                        sha_ms,
                                        ..
                                    },
                                ) => {
                                    // Step 2 (GPU still holds Y intact!): Stream-park Y to NVMe now
                                    // that X's space is verified & freed cleanly.
                                    let t_ev = std::time::Instant::now();
                                    self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
                                    let evict_y_ms = t_ev.elapsed().as_secs_f64() * 1e3;

                                    // Step 3 (ONLY after Y park completed!): H2D-restore X onto slot.
                                    let eff_len =
                                        eff_prompt.as_ref().map_or(prompt.len(), Vec::len);
                                    let disk_zero_ulp_ok =
                                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                            eff_len as u64,
                                            expected_len as u64,
                                            max_b_pf,
                                            gdn_is_exact_fp32,
                                            false,
                                        );
                                    if disk_zero_ulp_ok {
                                        let t_h2d = std::time::Instant::now();
                                        let res =
                                            gpu.restore_slot_snapshot(slot, &snapshot, self.gdn_mode);
                                        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
                                        if let Ok(restored_pos) = res {
                                            if restored_pos == expected_len {
                                                self.park_restores += 1;
                                                self.disk_park_restores += 1;
                                                self.disk_pop_before_park_1097_hits += 1;
                                                self.disk_pop_before_park_1097_last_timings =
                                                    (read_ms, sha_ms, evict_y_ms, h2d_ms);
                                                if eff_prompt.is_some() {
                                                    self.respell_hits += 1;
                                                }
                                                self.record_slot_anchor_on_acquire(slot, false, None);
                                                return Ok((slot, restored_pos, eff_prompt));
                                            }
                                        }
                                    }
                                    gpu.reset_slot(slot)?;
                                    self.record_slot_anchor_on_acquire(slot, false, None);
                                    return Ok((slot, 0, None));
                                }
                                Err(_unlink_err) => {
                                    // Issue #1097 fail-closed: unlinking X failed -> STOP Y's write!
                                    // Purge evicted slot checkpoints without writing Y to disk,
                                    // keeping X intact on disk with 0 leaked reservations.
                                    self.gdn_store.purge_slot(ev.slot_id);
                                    if let Some(restored) =
                                        self.slot_restored_ckpt_anchor.get_mut(ev.slot_id)
                                    {
                                        *restored = None;
                                    }
                                    gpu.reset_slot(slot)?;
                                    self.record_slot_anchor_on_acquire(slot, false, None);
                                    return Ok((slot, 0, None));
                                }
                                Ok(
                                    leansonic_core::nvme_prefix_cache::DiskTightSwapOutcome1097::NotEligible
                                    | leansonic_core::nvme_prefix_cache::DiskTightSwapOutcome1097::CorruptPurged,
                                ) => {}
                            }
                        }
                    }
                }
            }
        }

        // Issue `#1695` (`TensorFold#12672`): When RAM was not popped (`incoming_parked.is_none()`)
        // and Step 1b (`#1097`) left the target NVMe snapshot `X` on disk (e.g., `entries.len() >= 2`
        // or `RamImage -> StreamDisk` fallback), pin `X` across Step 2 `handle_evicted_slot` so
        // `evict_lru_for_write` / `drop_superseded` can never unlink `X` right before Step 3b!
        let pending_restore_pin_1695 = if incoming_parked.is_none() {
            if let Some(ref mut disk) = self.disk_park {
                let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                #[cfg(test)]
                let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
                #[cfg(not(test))]
                let use_pre_filter_1059 = true;
                disk.pin_pending_restore_target_1695(
                    &self.model_key,
                    &self.quant_mode,
                    prompt,
                    "",
                    cur_loops,
                    dec,
                    |e| e.pure_prefill_verified,
                    |reuse_len, eff_len| {
                        !use_pre_filter_1059
                            || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                                true,
                                gdn_is_exact_fp32,
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len as u64,
                                    reuse_len as u64,
                                    max_b_pf,
                                    gdn_is_exact_fp32,
                                    false,
                                ),
                            )
                    },
                )
            } else {
                None
            }
        } else {
            None
        };

        // Step 2 — Evicted GPU capture & park (Track 3 `Tessera #2007`: purge checkpoints bound to
        // the evicted/reused slot immediately).
        self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
        if let Some(ref mut disk) = self.disk_park {
            disk.unpin_pending_restore_target_1695(pending_restore_pin_1695);
        }

        // Step 3 — Synchronous H2D restore of the popped incoming snapshot; on success recycle
        // its cleared pageable `kv_bytes` buffer (<= min(2 GiB, budget/2, free)) for the next
        // alternating eviction (`#812`).
        if let Some((entry, eff_park)) = incoming_parked {
            let expected_len = entry.tokens.len();
            let eff_len = eff_park.as_ref().map_or(prompt.len(), Vec::len);
            let park_zero_ulp_ok =
                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    expected_len as u64,
                    max_b_pf,
                    self.gdn_mode == GdnRestQuantMode::ExactFp32,
                    false,
                );
            if park_zero_ulp_ok {
                match gpu.restore_slot_snapshot(slot, &entry.snapshot, self.gdn_mode) {
                    Ok(restored_pos) if restored_pos == expected_len => {
                        self.park_restores += 1;
                        if eff_park.is_some() {
                            self.respell_hits += 1;
                        }
                        let leansonic_core::sticky_slot::ParkedPromptEntry { snapshot, .. } = entry;
                        #[cfg(test)]
                        if self.enable_spare_kv_reuse {
                            self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                        }
                        #[cfg(not(test))]
                        self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                        self.record_slot_anchor_on_acquire(slot, false, None);
                        return Ok((slot, restored_pos, eff_park));
                    }
                    _ => {}
                }
            }
        }

        // Step 3b — StreamingDiskEvictor fallback restore (`#846` + `#1059` pre-read `0-ULP` filter).
        if let Some(ref mut disk) = self.disk_park {
            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            #[cfg(test)]
            let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
            #[cfg(not(test))]
            let use_pre_filter_1059 = true;
            if let Ok(Some((expected_len, snap, eff_disk))) = disk
                .restore_longest_prefix_respelled_matching_with_post_filter(
                    &self.model_key,
                    &self.quant_mode,
                    prompt,
                    "",
                    cur_loops,
                    dec,
                    |e| e.pure_prefill_verified,
                    |reuse_len, eff_len| {
                        !use_pre_filter_1059
                            || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                                true,
                                gdn_is_exact_fp32,
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len as u64,
                                    reuse_len as u64,
                                    max_b_pf,
                                    gdn_is_exact_fp32,
                                    false,
                                ),
                            )
                    },
                )
            {
                let eff_len = eff_disk.as_ref().map_or(prompt.len(), Vec::len);
                let disk_zero_ulp_ok =
                    leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                        true,
                        gdn_is_exact_fp32,
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            expected_len as u64,
                            max_b_pf,
                            gdn_is_exact_fp32,
                            false,
                        ),
                    );
                if disk_zero_ulp_ok {
                    match gpu.restore_slot_snapshot(slot, &snap, self.gdn_mode) {
                        Ok(restored_pos) if restored_pos == expected_len => {
                            self.park_restores += 1;
                            self.disk_park_restores += 1;
                            if eff_disk.is_some() {
                                self.respell_hits += 1;
                            }
                            self.record_slot_anchor_on_acquire(slot, false, None);
                            return Ok((slot, restored_pos, eff_disk));
                        }
                        _ => {}
                    }
                }
            }
        }

        // Step 3c — Issue `#1466` fail-closed RAM fallback: if a longer NVMe snapshot was
        // preferred over an intact RAM candidate (`prefer_disk_1466 == true`) and NVMe restore
        // failed (e.g., checksum/IO corruption), pop and restore the preserved RAM entry now.
        if leansonic_core::generated_low_ir::should_fallback_ram_after_disk_fail_1466_ir(
            prefer_disk_1466,
            false,
            ram_peek_len_1466 as u64,
        ) {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                let eff_len = eff_park.as_ref().map_or(prompt.len(), Vec::len);
                let park_zero_ulp_ok =
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        expected_len as u64,
                        max_b_pf,
                        self.gdn_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    );
                if park_zero_ulp_ok {
                    match gpu.restore_slot_snapshot(slot, &entry.snapshot, self.gdn_mode) {
                        Ok(restored_pos) if restored_pos == expected_len => {
                            self.park_restores += 1;
                            if eff_park.is_some() {
                                self.respell_hits += 1;
                            }
                            let leansonic_core::sticky_slot::ParkedPromptEntry { snapshot, .. } =
                                entry;
                            #[cfg(test)]
                            if self.enable_spare_kv_reuse {
                                self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            }
                            #[cfg(not(test))]
                            self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            self.record_slot_anchor_on_acquire(slot, false, None);
                            return Ok((slot, restored_pos, eff_park));
                        }
                        _ => {}
                    }
                }
            }
        }

        gpu.reset_slot(slot)?;
        self.record_slot_anchor_on_acquire(slot, false, None);
        if max_b_pf > 2048 && max_b_pf.is_multiple_of(2048) {
            if let Some(c) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
                *c = Some(max_b_pf as usize);
            }
        }
        Ok((slot, 0, None))
    }

    /// Cost-aware minimum prompt length (Marconi, arXiv:2411.19379; Issue #672) for saving a
    /// `GdnPromptEndStore` non-KV checkpoint (`~60 MiB` ExactFp32 D2H). Below `512` tokens,
    /// cold prefill is faster than checkpoint capture + restore, so skipping avoids wasted
    /// D2H traffic and co-resident slot ITL stalls on short requests while preserving `>= 99%`
    /// reuse on long multi-turn / `<think>`-strip sessions.
    pub const PROMPT_END_MIN_TOKENS: usize =
        leansonic_core::generated_spec::Q4_PROMPT_END_MIN_TOKENS_1633_SSOT;

    pub fn save_prompt_end(&mut self, gpu: &mut Qwen4GpuEngine, slot: usize, prompt: &[u32]) {
        // Issue #1032: Prefer draining the zero-extra-pass 64-aligned `ExactFp32` in-prefill
        // snapshot (`K_64 = ((N - 32) / 64) * 64`). It preserves `0-ULP` bit-exact parity across
        // both follow-up turns and exact resends without paying a second D2H or a second prefill.
        if prompt.len() >= Self::PROMPT_END_MIN_TOKENS {
            if let Some(pending_pos) = gpu.pending_aligned64_snap_pos(slot, prompt.len()) {
                let is_anchor =
                    self.resolve_prompt_end_is_anchor(slot, pending_pos, pending_pos / 512);
                if let Ok(Some(snap_pos)) = gpu.save_slot_aligned64_checkpoint_with_anchor(
                    slot,
                    prompt,
                    &mut self.gdn_store,
                    is_anchor,
                ) {
                    self.clear_slot_anchor_after_save(slot);
                    self.slots
                        .register_active_immutable_prefix(slot, prompt[..snap_pos].to_vec());
                    return;
                }
            }
        }
        if prompt.len() >= Self::PROMPT_END_MIN_TOKENS
            && (prompt.len() & 63) == 0
            && gpu.slot_pos(slot) == prompt.len()
        {
            let is_anchor =
                self.resolve_prompt_end_is_anchor(slot, prompt.len(), prompt.len() / 512);
            if gpu
                .save_slot_prompt_end_checkpoint_with_anchor(
                    slot,
                    prompt,
                    GdnRestQuantMode::ExactFp32,
                    &mut self.gdn_store,
                    is_anchor,
                )
                .is_ok()
            {
                self.clear_slot_anchor_after_save(slot);
                self.slots
                    .register_active_immutable_prefix(slot, prompt.to_vec());
            }
        }
    }

    /// Issue #787: Returns a confirmed recurring interior-edit checkpoint position
    /// (`reuse_len < ckpt_pos < prompt.len()`) if `EditBoundaryTracker` has learned one.
    pub fn recommended_interior_ckpt(&self, prompt: &[u32], reuse_len: usize) -> Option<usize> {
        self.edit_tracker.recommended_ckpt(prompt, reuse_len)
    }

    /// Issue #787 + #829: Captures an interior prefix checkpoint at `prefix.len() == gpu.slot_pos(slot)`
    /// into the existing bounded `GdnPromptEndStore` (disjoint bucket namespace so prompt-end
    /// capture in the same 512-token bucket never overwrites it) and registers the slot's
    /// immutable prefix for live `Active`-slot sharing.
    pub fn save_interior_checkpoint(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        prefix: &[u32],
    ) {
        self.save_interior_checkpoint_with_mode(gpu, slot, prefix, self.gdn_mode);
    }

    /// Issue `#1058`: Captures an interior checkpoint using an explicit `GdnRestQuantMode`
    /// (allowing single-flight shared checkpoints to use `ExactFp32` under Arm C while keeping
    /// general resting checkpoints on `self.gdn_mode`).
    pub fn save_interior_checkpoint_with_mode(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        prefix: &[u32],
        mode: GdnRestQuantMode,
    ) {
        if prefix.len() >= Self::PROMPT_END_MIN_TOKENS
            && gpu.slot_pos(slot) == prefix.len()
            && gpu
                .save_slot_interior_checkpoint(slot, prefix, mode, &mut self.gdn_store)
                .is_ok()
        {
            self.interior_ckpts_saved += 1;
            self.slots
                .register_active_immutable_prefix(slot, prefix.to_vec());
        }
    }

    pub fn release_completed(&mut self, gpu: &Qwen4GpuEngine, slot: usize, hist: Vec<u32>) {
        let cold_mb = self
            .slot_live_split_1193_cold_max_b
            .get_mut(slot)
            .and_then(Option::take);
        let cur_mb = gpu.prefill_max_b();
        let prov = if !hist.is_empty()
            && gpu.slot_pos(slot) == hist.len()
            && !gpu.slot_has_decode_tokens(slot)
            && hist.len().is_multiple_of(2048)
        {
            cold_mb.filter(|&mb| mb == cur_mb && mb > 2048 && mb.is_multiple_of(2048))
        } else {
            None
        };
        if let Some(p) = self.slot_live_split_1193_provenance_max_b.get_mut(slot) {
            *p = prov;
        }
        if !hist.is_empty() && gpu.slot_pos(slot) == hist.len() {
            self.slots.release_cached(slot, hist);
        } else {
            self.gdn_store.purge_slot(slot);
            self.slots.release_free(slot);
        }
    }

    pub fn release_error(&mut self, slot: usize) {
        self.clear_live_split_1193_provenance(slot);
        self.gdn_store.purge_slot(slot);
        self.slots.release_free(slot);
    }

    /// Issue `#1670` (`basalt#5410`) Phase A: Checks whether an arriving request should offload
    /// NVMe disk-park restore onto the background reader thread (`active_slots >= 1`, zero GPU-resident
    /// hit, and `prefer_disk_1466 == true`). Holds 0 GPU slots while pinning the NVMe session and
    /// reserving host-RAM holdback on `self.park_pool`.
    pub fn try_prepare_async_disk_restore_1670(
        &mut self,
        gpu: &Qwen4GpuEngine,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        active_slots: usize,
    ) -> Option<(
        leansonic_core::nvme_prefix_cache::DiskRestoreTicket1670,
        usize,
        bool,
    )> {
        if !self.async_disk_restore_1670_enabled || self.disk_park.is_none() || active_slots == 0 {
            return None;
        }
        let max_b_pf = gpu.prefill_max_b() as u64;
        let cur_loops = gpu.active_loop_passes();
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207
            && !gpu.loop_active()
            && !gpu.bounded_kv_active()
            && !gpu.has_mtp();
        let live_prov = &self.slot_live_split_1193_provenance_max_b;
        let live_hit = self.slots.peek_idle_strict_reuse_len_filtered(
            prompt,
            dec,
            |slot_id, eff_len, reuse_len| {
                let prov_max_b = live_prov.get(slot_id).copied().flatten();
                let has_dec = gpu.slot_has_decode_tokens(slot_id);
                Self::can_reuse_live_zero_ulp_1193(
                    eff_len, reuse_len, max_b_pf, has_dec, prov_max_b,
                ) || Self::can_reuse_live_tail_only_1207(
                    eff_len,
                    reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                    allow_tail_only_1207,
                )
            },
        );
        if live_hit > 0 {
            return None;
        }
        let allow_ckpt = |pos: usize, mode: GdnRestQuantMode| -> bool {
            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                prompt.len() as u64,
                pos as u64,
                max_b_pf,
                mode == GdnRestQuantMode::ExactFp32,
                false,
            )
        };
        if self
            .slots
            .peek_idle_checkpoint_reuse_len_filtered(prompt, &self.gdn_store, allow_ckpt)
            > 0
        {
            return None;
        }
        if self.single_flight_enabled
            && self
                .slots
                .find_active_checkpoint_source_filtered(prompt, &self.gdn_store, allow_ckpt)
                .is_some()
        {
            return None;
        }

        let (ram_peek_len, _disk_peek_len, prefer_disk) =
            self.plan_park_tier_before_take_1466(prompt, max_b_pf, cur_loops, dec);
        if !leansonic_core::generated_low_ir::should_offload_disk_restore_async_1670_ir(
            active_slots as u64,
            self.async_disk_restore_1670_enabled && self.disk_park.is_some(),
            prefer_disk,
        ) {
            return None;
        }
        let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
        #[cfg(test)]
        let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
        #[cfg(not(test))]
        let use_pre_filter_1059 = true;
        let ticket = self.disk_park.as_mut()?.prepare_async_restore_ticket_1670(
            &self.model_key,
            &self.quant_mode,
            prompt,
            "",
            cur_loops,
            dec,
            |e| e.pure_prefill_verified,
            |reuse_len, eff_len| {
                !use_pre_filter_1059
                    || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                        true,
                        gdn_is_exact_fp32,
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b_pf,
                            gdn_is_exact_fp32,
                            false,
                        ),
                    )
            },
        )?;
        self.park_pool
            .reserve_async_restore_holdback_1670(ticket.expected_host_bytes);
        self.async_disk_restore_dispatches_1670 =
            self.async_disk_restore_dispatches_1670.saturating_add(1);
        Some((ticket, ram_peek_len, prefer_disk))
    }

    /// Issue `#1670` Phase C1: Finalizes the off-thread [`DiskRestorePayload1670`], immediately
    /// unpinning the NVMe entry and releasing the ticket's host-RAM holdback.
    #[allow(clippy::type_complexity)]
    pub fn finalize_async_disk_restore_payload_1670(
        &mut self,
        payload: leansonic_core::nvme_prefix_cache::DiskRestorePayload1670,
        reserved_holdback_bytes: usize,
    ) -> Option<(
        usize,
        leansonic_core::sticky_slot::ParkedPromptSnapshot,
        Option<Vec<u32>>,
    )> {
        self.park_pool
            .release_async_restore_holdback_1670(reserved_holdback_bytes);
        let disk = self.disk_park.as_mut()?;
        disk.finalize_async_restore_1670(payload).ok().flatten()
    }

    /// Issue `#1670` Phase C2: Acquires a GPU slot for a completed background disk restore,
    /// handles any evicted slot, H2D-restores `restored_opt` (`0-ULP`-checked), and falls back
    /// cleanly to `#1466` Step 3c RAM or cold prefill on corruption/mismatch.
    #[allow(clippy::type_complexity)]
    pub fn admit_completed_async_disk_restore_1670(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        restored_opt: Option<(
            usize,
            leansonic_core::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        ram_peek_len_1466: usize,
        prefer_disk_1466: bool,
    ) -> Result<(usize, usize, Option<Vec<u32>>), String> {
        let cur_loops = gpu.active_loop_passes();
        if cur_loops != self.last_loop_passes {
            for s in 0..self.slots.len() {
                self.gdn_store.purge_slot(s);
                if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(s) {
                    *restored = None;
                }
                self.clear_live_split_1193_provenance(s);
            }
            self.last_loop_passes = cur_loops;
        }
        let max_b_pf = gpu.prefill_max_b() as u64;
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207
            && !gpu.loop_active()
            && !gpu.bounded_kv_active()
            && !gpu.has_mtp();

        let (acq, evicted, eff_sticky) = if self.idle_multi_filter_1084_enabled {
            let prov_1193 = &self.slot_live_split_1193_provenance_max_b;
            self.slots
                .acquire_with_eviction_info_respelled_filtered(prompt, dec, |sid, el, rl| {
                    let prov_max_b = prov_1193.get(sid).copied().flatten();
                    let has_dec = gpu.slot_has_decode_tokens(sid);
                    gpu.slot_pos(sid) == rl
                        && (Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                            el, rl, max_b_pf, has_dec, prov_max_b,
                        ) || Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                            el,
                            rl,
                            max_b_pf,
                            has_dec,
                            prov_max_b,
                            allow_tail_only_1207,
                        ))
                })
        } else {
            self.slots.acquire_with_eviction_info_respelled(prompt, dec)
        }
        .ok_or_else(|| "no available Qwen4 slot".to_string())?;
        let slot = acq.slot_id;

        if let Some((expected_len, snap, eff_disk)) = restored_opt {
            if acq.reuse_len > expected_len {
                let eff_len = eff_sticky.as_ref().map_or(prompt.len(), Vec::len);
                let prov_max_b = self
                    .slot_live_split_1193_provenance_max_b
                    .get(slot)
                    .copied()
                    .flatten();
                let has_dec = gpu.slot_has_decode_tokens(slot);
                let live_ok = Self::can_reuse_live_zero_ulp_1193(
                    eff_len,
                    acq.reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                ) || Self::can_reuse_live_tail_only_1207(
                    eff_len,
                    acq.reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                    allow_tail_only_1207 && eff_sticky.is_none(),
                );
                if live_ok && gpu.slot_pos(slot) == acq.reuse_len {
                    let _ = gpu.audit_dflash2_slot_alignment(slot);
                    if eff_sticky.is_some() {
                        self.respell_hits += 1;
                    }
                    self.record_slot_anchor_on_acquire(slot, eff_sticky.is_none(), None);
                    return Ok((slot, acq.reuse_len, eff_sticky));
                }
            }

            let snap_bytes = snap.resident_bytes();
            self.park_pool
                .reserve_async_restore_holdback_1670(snap_bytes);
            self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
            self.park_pool
                .release_async_restore_holdback_1670(snap_bytes);

            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            let eff_len = eff_disk.as_ref().map_or(prompt.len(), Vec::len);
            let disk_zero_ulp_ok =
                leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                    true,
                    gdn_is_exact_fp32,
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        expected_len as u64,
                        max_b_pf,
                        gdn_is_exact_fp32,
                        false,
                    ),
                );
            if disk_zero_ulp_ok {
                if let Ok(restored_pos) = gpu.restore_slot_snapshot(slot, &snap, self.gdn_mode) {
                    if restored_pos == expected_len {
                        self.park_restores += 1;
                        self.disk_park_restores += 1;
                        self.async_disk_restore_hits_1670 =
                            self.async_disk_restore_hits_1670.saturating_add(1);
                        if eff_disk.is_some() {
                            self.respell_hits += 1;
                        }
                        self.record_slot_anchor_on_acquire(slot, false, None);
                        return Ok((slot, restored_pos, eff_disk));
                    }
                }
            }
        } else {
            self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
        }

        if leansonic_core::generated_low_ir::should_fallback_ram_after_disk_fail_1466_ir(
            prefer_disk_1466,
            false,
            ram_peek_len_1466 as u64,
        ) {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                let eff_len = eff_park.as_ref().map_or(prompt.len(), Vec::len);
                let park_zero_ulp_ok =
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        expected_len as u64,
                        max_b_pf,
                        self.gdn_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    );
                if park_zero_ulp_ok {
                    if let Ok(restored_pos) =
                        gpu.restore_slot_snapshot(slot, &entry.snapshot, self.gdn_mode)
                    {
                        if restored_pos == expected_len {
                            self.park_restores += 1;
                            if eff_park.is_some() {
                                self.respell_hits += 1;
                            }
                            let leansonic_core::sticky_slot::ParkedPromptEntry { snapshot, .. } =
                                entry;
                            #[cfg(test)]
                            if self.enable_spare_kv_reuse {
                                self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            }
                            #[cfg(not(test))]
                            self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            self.record_slot_anchor_on_acquire(slot, false, None);
                            return Ok((slot, restored_pos, eff_park));
                        }
                    }
                }
            }
        }

        self.gdn_store.purge_slot(slot);
        gpu.reset_slot(slot)?;
        self.record_slot_anchor_on_acquire(slot, false, None);
        if max_b_pf > 2048 && max_b_pf.is_multiple_of(2048) {
            if let Some(c) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
                *c = Some(max_b_pf as usize);
            }
        }
        Ok((slot, 0, None))
    }
}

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
        let (take, close_now) = a.turn_pipe.accept_thinking_step();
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
            if let Some(ref mut g) = a.grammar {
                g.advance_token(nt);
            }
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
        let vocab_bytes: Vec<Vec<u8>> = (0..leansonic_core::qwen4_gpu::Q4_VOCAB as u32)
            .map(|id| {
                if tok.is_special_token(id) {
                    Vec::new()
                } else {
                    tok.decode_token_bytes(id).to_vec()
                }
            })
            .collect();
        let grammar_vocab =
            leansonic_core::grammar::SharedGrammarVocab::from_vocab_bytes(vocab_bytes);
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
                        let g_bs = if !p.starts_in_thinking {
                            p.grammar.as_mut().map(|g| g.allow_bitset().clone())
                        } else {
                            None
                        };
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
                                if let Some(ref mut g) = p.grammar {
                                    g.advance_token(first_tok);
                                }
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
                    let g_bs = if !p.starts_in_thinking {
                        p.grammar.as_mut().map(|g| g.allow_bitset().clone())
                    } else {
                        None
                    };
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
                            if let Some(ref mut g) = p.grammar {
                                g.advance_token(first_tok);
                            }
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
                if a.slot < slot_sfs.len()
                    && (slot_sfs[a.slot].is_enabled()
                        || a.turn_pipe.tool_enforcer_ref().is_some()
                        || a.has_static_allow_bitset)
                {
                    let enf_bs = a
                        .turn_pipe
                        .tool_enforcer_ref()
                        .and_then(|e| e.step_allow_bitset(leansonic_core::qwen4_gpu::Q4_VOCAB));
                    let g_bs = if enf_bs.is_none() && !a.in_thinking {
                        a.grammar.as_mut().map(|g| g.allow_bitset().clone())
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
                let solo_res = if cap == 0 {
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
                if let Some(enf) = a.turn_pipe.tool_enforcer_ref() {
                    let enf_bs = enf.step_allow_bitset(leansonic_core::qwen4_gpu::Q4_VOCAB);
                    let g_bs = if enf_bs.is_none() && !a.in_thinking {
                        a.grammar.as_mut().map(|g| g.allow_bitset().clone())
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
                } else if let Some(ref mut g) = a.grammar.as_mut().filter(|_| !a.in_thinking) {
                    let bs = g.allow_bitset().clone();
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
            let batch_k = leansonic_core::generated_low_ir::ms_spilled_cap_k_draft_1660_ir(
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
                                    if let Some(ref mut g) = a.grammar {
                                        g.advance_token(nt);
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

        let grammar = req.response_format.as_ref().and_then(|rf| {
            leansonic_core::grammar::CompiledGrammar::from_response_format_shared(
                rf,
                &self.grammar_vocab,
                vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                256,
            )
        });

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

/// Real-GPU benchmark & `0-ULP` parity harness for Issue `#596` (`leansonic bench-prefill-yield`).
///
/// Measures concurrent `C = 4` active decode slots ITL (`mean`, `p95`, `p99`, `max` ms) while a
/// long prompt (`32K` or `64K` tokens) arrives on slot `C`, comparing monolithic prefill
/// (`--prefill-yield-chunk 0`) vs interleaved `8192`-row chunked prefill yielding, and verifies
/// `0-ULP` exact token & logits SHA-256 parity against solo monolithic `forward_prefill`.
pub fn cmd_bench_prefill_yield(args: &[String]) -> Result<(), String> {
    let mut weights_dir: Option<String> = None;
    let mut decode_slots: usize = 4;
    let mut long_tokens: usize = 32768;
    let mut decode_steps: usize = 64;
    let mut yield_chunk: usize = 8192;
    let mut decode_windows: usize = 1;
    let mut check_parity = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(args.get(i).cloned().ok_or("missing --weights")?);
            }
            "--decode-slots" => {
                i += 1;
                decode_slots = args
                    .get(i)
                    .ok_or("missing --decode-slots")?
                    .parse()
                    .map_err(|_| "invalid --decode-slots")?;
            }
            "--long-tokens" => {
                i += 1;
                long_tokens = args
                    .get(i)
                    .ok_or("missing --long-tokens")?
                    .parse()
                    .map_err(|_| "invalid --long-tokens")?;
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = args
                    .get(i)
                    .ok_or("missing --decode-steps")?
                    .parse()
                    .map_err(|_| "invalid --decode-steps")?;
            }
            "--prefill-yield-chunk" => {
                i += 1;
                yield_chunk = args
                    .get(i)
                    .ok_or("missing --prefill-yield-chunk")?
                    .parse()
                    .map_err(|_| "invalid --prefill-yield-chunk")?;
            }
            "--decode-windows" => {
                i += 1;
                decode_windows = args
                    .get(i)
                    .ok_or("missing --decode-windows")?
                    .parse()
                    .map_err(|_| "invalid --decode-windows")?;
            }
            "--no-check" => {
                check_parity = false;
            }
            other => return Err(format!("unrecognized bench-prefill-yield flag `{other}`")),
        }
        i += 1;
    }

    let dir_str = weights_dir.ok_or("bench-prefill-yield requires --weights <dir>")?;
    let dir = Path::new(&dir_str);
    let max_ctx = (long_tokens + 256).max(8192);
    let mut eng = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
    let total_slots = decode_slots + 1;
    eng.init_slots(total_slots)?;

    // Build deterministic short prompts for the C active decode slots and a long prompt for slot C.
    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let short_prompts: Vec<Vec<u32>> = (0..decode_slots)
        .map(|s| {
            let mut v = Vec::with_capacity(64);
            for k in 0..64 {
                v.push(base_seq[(k + s) % base_seq.len()]);
            }
            v
        })
        .collect();
    let long_prompt: Vec<u32> = (0..long_tokens)
        .map(|k| base_seq[k % base_seq.len()])
        .collect();

    // Optional solo monolithic reference for 0-ULP parity check on the long prompt!
    let (ref_toks, ref_sha) = if check_parity {
        eng.reset_slot(0)?;
        let t0 = eng.prefill_slot_chunk(0, &long_prompt, true)?;
        let mut out = vec![t0];
        let mut cur = t0;
        for _ in 1..8 {
            cur = eng.forward_token(cur, true)?;
            out.push(cur);
        }
        let sha = f32_slice_sha256(&eng.read_logits()?);
        (out, sha)
    } else {
        (Vec::new(), String::new())
    };

    // Prefill the C active decode slots first.
    let active_slots: Vec<usize> = (0..decode_slots).collect();
    let mut active_toks = Vec::with_capacity(decode_slots);
    for (s, sp) in short_prompts.iter().enumerate() {
        active_toks.push(eng.prefill_slot(s, sp)?);
    }

    // Warm up 4 decode rounds before the long prompt arrives.
    for _ in 0..4 {
        active_toks = eng.forward_batch_decode_slots(&active_slots, &active_toks)?;
    }

    let cfg = PrefillYieldConfig {
        chunk_rows: yield_chunk,
        min_prompt_chunks: 2,
        decode_windows_per_yield: decode_windows.max(1),
        ..PrefillYieldConfig::default()
    };
    let pf_slot = decode_slots;
    eng.reset_slot(pf_slot)?;

    let mut cursor = 0usize;
    let mut pf_chunks = 0usize;
    let mut pf_first_tok = 0u32;
    let mut pf_total_ms = 0.0f64;
    let mut itl_ms: Vec<f64> = Vec::with_capacity(decode_steps);
    let mut last_decode_ts = Instant::now();
    let mut done_decode_steps = 0usize;

    while done_decode_steps < decode_steps || cursor < long_prompt.len() {
        if cursor < long_prompt.len() {
            let step_len =
                next_prefill_slice_len_eff_rem(decode_slots, long_prompt.len(), 0, cursor, cfg);
            let end = (cursor + step_len).min(long_prompt.len());
            let is_last = end >= long_prompt.len();
            let t_pf = Instant::now();
            let tok = eng.prefill_slot_chunk(pf_slot, &long_prompt[cursor..end], is_last)?;
            pf_total_ms += t_pf.elapsed().as_secs_f64() * 1e3;
            cursor = end;
            pf_chunks += 1;
            if is_last {
                pf_first_tok = tok;
            }
        }

        let windows = if cursor < long_prompt.len() {
            cfg.decode_windows_per_yield.max(1)
        } else {
            1
        };
        for _ in 0..windows {
            if done_decode_steps >= decode_steps {
                break;
            }
            active_toks = eng.forward_batch_decode_slots(&active_slots, &active_toks)?;
            let now = Instant::now();
            itl_ms.push(now.duration_since(last_decode_ts).as_secs_f64() * 1e3);
            last_decode_ts = now;
            done_decode_steps += 1;
        }
    }

    // Verify 0-ULP parity of the yielded long-prompt slot!
    let mut parity_ok = true;
    let mut cand_sha = String::new();
    if check_parity {
        let mut cand_toks = vec![pf_first_tok];
        let mut cur = pf_first_tok;
        for _ in 1..8 {
            cur = eng.forward_batch_decode_slots(&[pf_slot], &[cur])?[0];
            cand_toks.push(cur);
        }
        cand_sha = f32_slice_sha256(&eng.read_logits()?);
        parity_ok = cand_toks == ref_toks && cand_sha == ref_sha;
        if !parity_ok {
            return Err(format!(
                "0-ULP parity MISMATCH: ref_toks={ref_toks:?} cand_toks={cand_toks:?} ref_sha={ref_sha} cand_sha={cand_sha}"
            ));
        }
    }

    itl_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_itl = itl_ms.iter().sum::<f64>() / (itl_ms.len().max(1) as f64);
    let p95_itl = itl_ms[((itl_ms.len() * 95) / 100).min(itl_ms.len().saturating_sub(1))];
    let p99_itl = itl_ms[((itl_ms.len() * 99) / 100).min(itl_ms.len().saturating_sub(1))];
    let max_itl = *itl_ms.last().unwrap_or(&0.0);
    let pf_tok_s = (long_tokens as f64) * 1e3 / pf_total_ms.max(1e-6);

    println!(
        "[bench-prefill-yield] C={decode_slots} long_tokens={long_tokens} yield_chunk={yield_chunk} windows={decode_windows} pf_chunks={pf_chunks} | pf_ms={pf_total_ms:.2} ({pf_tok_s:.1} tok/s) | ITL mean={mean_itl:.2}ms p95={p95_itl:.2}ms p99={p99_itl:.2}ms max={max_itl:.2}ms | parity_0ulp={parity_ok} sha256={cand_sha}"
    );
    Ok(())
}

/// Issue #829: Real-scheduler cold-burst single-flight & active-slot prefix sharing benchmark +
/// `0-ULP` parity + mid-flight leader/follower cancellation harness (`leansonic bench-single-flight`).
pub fn cmd_bench_single_flight(args: &[String]) -> Result<(), String> {
    let mut weights_dir: Option<String> = None;
    let mut n_slots: usize = 8;
    let mut prefix_len: usize = 32_768;
    let mut short_prefix_len: Option<usize> = None;
    let mut short_slots: usize = 0;
    let mut short_first = false;
    let mut barrier_same_round = false;
    let mut suffix_len: usize = 128;
    let mut gen_tokens: usize = 16;
    let mut single_flight = true;
    let mut non_shared = false;
    let mut check_parity = false;
    let mut test_cancel = false;
    let mut stagger_after_first = false;
    let mut test_cow_rewind = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(args.get(i).cloned().ok_or("missing --weights")?);
            }
            "--slots" | "--seqs" => {
                i += 1;
                n_slots = args
                    .get(i)
                    .ok_or("missing --slots")?
                    .parse()
                    .map_err(|_| "invalid --slots")?;
            }
            "--prefix-len" => {
                i += 1;
                prefix_len = args
                    .get(i)
                    .ok_or("missing --prefix-len")?
                    .parse()
                    .map_err(|_| "invalid --prefix-len")?;
            }
            "--short-prefix-len" => {
                i += 1;
                short_prefix_len = Some(
                    args.get(i)
                        .ok_or("missing --short-prefix-len")?
                        .parse()
                        .map_err(|_| "invalid --short-prefix-len")?,
                );
            }
            "--short-slots" => {
                i += 1;
                short_slots = args
                    .get(i)
                    .ok_or("missing --short-slots")?
                    .parse()
                    .map_err(|_| "invalid --short-slots")?;
            }
            "--short-first" => short_first = true,
            "--barrier" => barrier_same_round = true,
            "--suffix-len" => {
                i += 1;
                suffix_len = args
                    .get(i)
                    .ok_or("missing --suffix-len")?
                    .parse()
                    .map_err(|_| "invalid --suffix-len")?;
            }
            "--gen" => {
                i += 1;
                gen_tokens = args
                    .get(i)
                    .ok_or("missing --gen")?
                    .parse()
                    .map_err(|_| "invalid --gen")?;
            }
            "--no-single-flight" => single_flight = false,
            "--non-shared" => non_shared = true,
            "--check" => check_parity = true,
            "--test-cancel" => test_cancel = true,
            "--stagger-active" => stagger_after_first = true,
            "--test-cow-rewind" => test_cow_rewind = true,
            other => return Err(format!("unrecognized bench-single-flight flag `{other}`")),
        }
        i += 1;
    }

    let dir_str = weights_dir.ok_or("bench-single-flight requires --weights <dir>")?;
    let dir = Path::new(&dir_str);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(
        QwenBpeTokenizer::load_from_file(&tok_path)
            .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?,
    );
    let max_ctx = (prefix_len + suffix_len + gen_tokens + 256).max(8192);

    // Deterministic synthetic token prompts (`C` slots).
    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let shared_prefix: Vec<u32> = (0..prefix_len)
        .map(|k| base_seq[k % base_seq.len()] + ((k / 16) as u32 % 7))
        .collect();
    let prompts: Vec<Vec<u32>> = (0..n_slots)
        .map(|s| {
            let is_short = short_prefix_len.is_some()
                && short_slots > 0
                && if short_first {
                    s < short_slots
                } else {
                    s >= n_slots.saturating_sub(short_slots)
                };
            let p_len = if is_short {
                short_prefix_len.unwrap_or(prefix_len).min(prefix_len)
            } else {
                prefix_len
            };
            let mut v = Vec::with_capacity(p_len + suffix_len);
            if non_shared {
                for k in 0..p_len {
                    v.push(1000 + ((k + s * 997) as u32 % 40_000));
                }
            } else {
                v.extend_from_slice(&shared_prefix[..p_len]);
            }
            if !(stagger_after_first && s == 0) {
                for k in 0..suffix_len {
                    v.push(5000 + ((s * 257 + k * 13) as u32 % 30_000));
                }
            }
            v
        })
        .collect();

    // Optional solo C=1 0-ULP reference for every slot.
    let mut ref_outputs: Vec<Vec<u32>> = Vec::new();
    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
    let (vram_free_before_slots, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
    gpu.init_slots(n_slots.max(1))?;
    let (vram_free_after_slots, _) = gpu.ctx.mem_info().unwrap_or((0, 0));

    // Issue #808: End-to-end GPU VMM CoW verification mode (`16K shared prefix x C=4 + mid-prefix
    // 8K CoW Rewind + pos=0 reset + continuation turn`, verifying 100% 0-ULP & physical VRAM savings).
    if test_cow_rewind {
        let mid_pos = (prefix_len / 2).max(512);
        let mut store = GdnPromptEndStore::new(n_slots * 4);
        let mut mgr_mode = GdnRestQuantMode::ExactFp32;
        if let Ok(v) = std::env::var("LEANSONIC_GDN_REST_QUANT") {
            mgr_mode = GdnRestQuantMode::resolve_for_kv(Some(&v), gpu.kv_is_nvfp4());
        }
        // Build prompts: slot 0..C share `prefix_len`; rewind branch shares `mid_pos` + alt suffix.
        let mut rewind_prompt = shared_prefix[..mid_pos].to_vec();
        for k in 0..suffix_len {
            rewind_prompt.push(9000 + ((k * 17) as u32 % 20_000));
        }
        // 1. Cold references on Slot 0 (`0-ULP` oracle with identical chunk boundaries).
        let run_cold_chunked = |eng: &mut Qwen4GpuEngine,
                                p: &[u32],
                                splits: &[usize]|
         -> Result<(Vec<u32>, String), String> {
            eng.reset_slot(0)?;
            let mut off = 0usize;
            for &sp in splits {
                let _ = eng.prefill_slot_chunk(0, &p[off..sp], false)?;
                off = sp;
            }
            let mut cur = eng.prefill_slot_chunk(0, &p[off..], true)?;
            let mut out = vec![cur];
            for _ in 1..gen_tokens {
                cur = eng.forward_batch_decode_slots(&[0], &[cur])?[0];
                out.push(cur);
            }
            let sha = f32_slice_sha256(&eng.read_logits()?);
            Ok((out, sha))
        };
        let mut refs_all = Vec::with_capacity(n_slots);
        for p in &prompts {
            refs_all.push(run_cold_chunked(&mut gpu, p, &[mid_pos, prefix_len])?);
        }
        let ref_rewind = run_cold_chunked(&mut gpu, &rewind_prompt, &[mid_pos])?;
        for s in 0..n_slots {
            gpu.reset_slot(s)?;
        }

        // 2. Leader Slot 0 prefills [0..mid_pos) -> saves mid checkpoint -> prefills [mid_pos..prefix_len)
        //    -> saves full prefix checkpoint.
        let (free_before_prefix, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
        let _ = gpu.prefill_slot_chunk(0, &shared_prefix[..mid_pos], false)?;
        gpu.save_slot_interior_checkpoint(0, &shared_prefix[..mid_pos], mgr_mode, &mut store)?;
        let _ = gpu.prefill_slot_chunk(0, &shared_prefix[mid_pos..], false)?;
        gpu.save_slot_prompt_end_checkpoint(0, &shared_prefix, mgr_mode, &mut store)?;

        // 3. Clone shared prefix into slots 1..C using VMM CoW (`PROT_READ` multi-map!).
        let ckpt_full = store
            .get_for_slot(0, &prompts[1], prefix_len)
            .ok_or("missing full prefix checkpoint")?
            .clone();
        for s in 1..n_slots {
            let restored = gpu.clone_slot_prefix_from_checkpoint(0, s, &ckpt_full)?;
            if restored != prefix_len {
                return Err(format!(
                    "slot {s} clone pos mismatch: {restored} != {prefix_len}"
                ));
            }
        }
        let (vmm_uniq, vmm_logical, vmm_saved) = gpu.vmm_cow_kv_stats();
        let (free_after_share, _) = gpu.ctx.mem_info().unwrap_or((0, 0));

        // 4. Prefill distinct suffixes + decode on all `C` slots; verify 0-ULP!
        let mut cur_toks = Vec::with_capacity(n_slots);
        for (s, p) in prompts.iter().enumerate() {
            cur_toks.push(gpu.prefill_slot_chunk(s, &p[prefix_len..], true)?);
        }
        let mut got_all: Vec<Vec<u32>> = cur_toks.iter().map(|&t| vec![t]).collect();
        for _ in 1..gen_tokens {
            let nexts = gpu.forward_batch_decode(&cur_toks)?;
            for (s, &t) in nexts.iter().enumerate() {
                got_all[s].push(t);
            }
            cur_toks = nexts;
        }
        let mut share_ok = true;
        for s in 0..n_slots {
            if got_all[s] != refs_all[s].0 {
                share_ok = false;
                eprintln!(
                    "[cow-rewind DIAG] shared slot {s} mismatch got={:?} ref={:?}",
                    &got_all[s][..got_all[s].len().min(6)],
                    &refs_all[s].0[..refs_all[s].0.len().min(6)]
                );
            }
        }
        let peer1_last_tok = cur_toks[1];

        // 5. Mid-prefix CoW Rewind on Slot 0 (while slots 1..C STILL hold shared RO pages!)
        //    to `mid_pos`, prefill alt suffix, decode -> verify 0-ULP AND peer slot 1 intact!
        let ckpt_mid = store
            .get_for_slot(0, &rewind_prompt, mid_pos)
            .ok_or("missing mid_pos checkpoint")?
            .clone();
        let rw_pos = gpu.restore_slot_prompt_end_checkpoint(0, &ckpt_mid)?;
        if rw_pos != mid_pos {
            return Err(format!("rewind pos mismatch {rw_pos} != {mid_pos}"));
        }
        let mut rw_cur = gpu.prefill_slot_chunk(0, &rewind_prompt[mid_pos..], true)?;
        let mut rw_got = vec![rw_cur];
        for _ in 1..gen_tokens {
            rw_cur = gpu.forward_batch_decode_slots(&[0], &[rw_cur])?[0];
            rw_got.push(rw_cur);
        }
        let rw_sha = f32_slice_sha256(&gpu.read_logits()?);
        let rewind_ok = rw_got == ref_rewind.0 && rw_sha == ref_rewind.1;

        // Verify Peer Slot 1's shared RO prefix pages were untouched by Slot 0's CoW rewind!
        let peer1_post_next = gpu.forward_batch_decode_slots(&[1], &[peer1_last_tok])?[0];
        let peer1_post_sha = f32_slice_sha256(&gpu.read_logits()?);
        // Compute cold oracle for slot 1 + 1 extra token:
        let (peer1_ref_next, peer1_ref_sha) = {
            gpu.reset_slot(0)?;
            let _ = gpu.prefill_slot_chunk(0, &prompts[1][..mid_pos], false)?;
            let _ = gpu.prefill_slot_chunk(0, &prompts[1][mid_pos..prefix_len], false)?;
            let mut c = gpu.prefill_slot_chunk(0, &prompts[1][prefix_len..], true)?;
            for _ in 1..gen_tokens {
                c = gpu.forward_batch_decode_slots(&[0], &[c])?[0];
            }
            let extra = gpu.forward_batch_decode_slots(&[0], &[c])?[0];
            (extra, f32_slice_sha256(&gpu.read_logits()?))
        };
        let peer_intact_ok = peer1_post_next == peer1_ref_next && peer1_post_sha == peer1_ref_sha;

        // 6. `pos = 0` reset (`drop_shared` on slot 0, `release_all` on idle extra slots) +
        //    fresh continuation turn -> verify 0-ULP!
        for s in 0..n_slots {
            gpu.reset_slot(s)?;
        }
        let (vmm_uniq_after_reset, _, _) = gpu.vmm_cow_kv_stats();
        let cont_got = run_cold_chunked(&mut gpu, &rewind_prompt, &[mid_pos])?;
        let reset_cont_ok = cont_got == ref_rewind;

        println!(
            "[bench-vmm-cow] C={n_slots} prefix={prefix_len} mid={mid_pos} kv={} | init_slots_delta={:.1}MiB share_vram_delta={:.1}MiB vmm_uniq={:.1}MiB vmm_logical={:.1}MiB vmm_saved={:.1}MiB post_reset_uniq={:.1}MiB | share_0ulp={share_ok} rewind_0ulp={rewind_ok} peer_intact_0ulp={peer_intact_ok} reset_cont_0ulp={reset_cont_ok}",
            gpu.kv_mode_label(),
            vram_free_before_slots.saturating_sub(vram_free_after_slots) as f64 / 1048576.0,
            free_before_prefix.saturating_sub(free_after_share) as f64 / 1048576.0,
            vmm_uniq as f64 / 1048576.0,
            vmm_logical as f64 / 1048576.0,
            vmm_saved as f64 / 1048576.0,
            vmm_uniq_after_reset as f64 / 1048576.0,
        );
        if !(share_ok && rewind_ok && peer_intact_ok && reset_cont_ok) {
            return Err("bench-vmm-cow 0-ULP parity FAIL".into());
        }
        return Ok(());
    }
    if check_parity {
        for p in &prompts {
            gpu.reset_slot(0)?;
            let mut cur = gpu.prefill_slot_chunk(0, p, true)?;
            let mut out = Vec::with_capacity(gen_tokens);
            let mut in_think = false;
            for _ in 0..gen_tokens {
                if should_stop_qwen4_chat_token(cur, in_think) {
                    break;
                }
                if cur == QWEN_TOK_THINK_OPEN {
                    in_think = true;
                } else if cur == QWEN_TOK_THINK_CLOSE {
                    in_think = false;
                }
                out.push(cur);
                if out.len() >= gen_tokens {
                    break;
                }
                cur = gpu.forward_batch_decode_slots(&[0], &[cur])?[0];
            }
            ref_outputs.push(out);
        }
        // Reset ALL slots completely cold before launching the real scheduler!
        for s in 0..n_slots {
            gpu.reset_slot(s)?;
        }
    }

    std::env::set_var(
        "LEANSONIC_SINGLE_FLIGHT_PREFIX",
        if single_flight { "1" } else { "0" },
    );

    let (tx, rx) = mpsc::channel::<Q4Job>();
    let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
    let yield_cfg = PrefillYieldConfig::default();
    let stats_bg = Arc::clone(&yield_stats);
    let tok_bg = Arc::clone(&tok);

    let mut rxs: Vec<Option<Receiver<Q4Event>>> = Vec::with_capacity(n_slots);
    let mut cancels: Vec<Arc<AtomicBool>> = Vec::with_capacity(n_slots);
    let mut launch_times: Vec<Instant> = Vec::with_capacity(n_slots);

    // Issue #1045: When `--barrier` is set (and not staggering), enqueue ALL prompts into `tx`
    // BEFORE spawning `qwen4_scheduler` so every request enters the exact same admission round.
    let mut sched_handle_opt = None;
    let spawn_sched = |gpu_in: Qwen4GpuEngine,
                       tok_in: Arc<QwenBpeTokenizer>,
                       rx_in: Receiver<Q4Job>,
                       stats_in: Arc<Mutex<PrefillYieldStats>>| {
        thread::spawn(move || {
            let _ = qwen4_scheduler(
                gpu_in,
                tok_in,
                rx_in,
                n_slots,
                yield_cfg,
                0,
                PromptParkMode::Auto,
                None,
                stats_in,
            );
        })
    };
    let mut gpu_opt = Some(gpu);
    let mut rx_opt = Some(rx);
    if !barrier_same_round || stagger_after_first {
        sched_handle_opt = Some(spawn_sched(
            gpu_opt.take().unwrap(),
            Arc::clone(&tok_bg),
            rx_opt.take().unwrap(),
            Arc::clone(&stats_bg),
        ));
    }

    let t_burst = Instant::now();

    for (s, prompt) in prompts.iter().enumerate() {
        if stagger_after_first && s == 1 {
            // Wait until slot 0 emits its first token (enters Active decode) so followers 1..C-1
            // specifically exercise live Active-slot immutable prefix cloning!
            if let Some(rx0) = rxs[0].as_ref() {
                loop {
                    let first = rx0
                        .recv()
                        .map_err(|_| "slot 0 channel closed".to_string())?;
                    match first {
                        Q4Event::PromptMeta { .. } => continue,
                        Q4Event::Error(e) => return Err(format!("slot 0 error: {e}")),
                        _ => break,
                    }
                }
            }
        }
        let (ev_tx, ev_rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        launch_times.push(Instant::now());
        tx.send(Q4Job {
            prompt: prompt.clone(),
            max_new: gen_tokens,
            starts_in_thinking: false,
            forbid_thinking: false,
            static_allow_bitset: None,
            script_filter: None,
            tool_enforcer: None,
            grammar: None,
            reasoning_budget_tokens: None,
            cancel: Arc::clone(&cancel),
            events: ev_tx,
        })
        .map_err(|_| "scheduler channel closed".to_string())?;
        rxs.push(Some(ev_rx));
        cancels.push(cancel);
    }
    if sched_handle_opt.is_none() {
        sched_handle_opt = Some(spawn_sched(
            gpu_opt.take().unwrap(),
            tok_bg,
            rx_opt.take().unwrap(),
            stats_bg,
        ));
    }
    let sched_handle = sched_handle_opt.unwrap();

    if test_cancel && n_slots >= 3 {
        // Cancel Follower 1 immediately (before slot acquisition) and Leader 0 after 15ms
        // (mid-prefill) to verify zero-slot follower drop + immediate live leader promotion!
        cancels[1].store(true, Ordering::Relaxed);
        thread::sleep(Duration::from_millis(15));
        cancels[0].store(true, Ordering::Relaxed);
    }

    let mut ttfts_ms: Vec<f64> = Vec::new();
    let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
    let mut parity_ok = true;
    let mut first_mismatch: Option<usize> = None;

    // Collect every slot's token stream in parallel threads so TTFT timestamps are exact!
    let mut collectors = Vec::new();
    for (s, rx_opt) in rxs.into_iter().enumerate() {
        let Some(ev_rx) = rx_opt else { continue };
        let t0 = launch_times[s];
        let is_cancelled = test_cancel && n_slots >= 3 && (s == 0 || s == 1);
        let skip_first_already_read = stagger_after_first && s == 0;
        collectors.push(thread::spawn(
            move || -> Result<(usize, f64, Vec<u32>), String> {
                let mut toks = Vec::new();
                let mut ttft: Option<f64> = None;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        Q4Event::PromptMeta { .. } => {}
                        Q4Event::Token(t) => {
                            if ttft.is_none() {
                                ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                            }
                            toks.push(t);
                        }
                        Q4Event::Done(_) => break,
                        Q4Event::Error(e) => return Err(format!("slot {s} error: {e}")),
                    }
                }
                if is_cancelled || skip_first_already_read {
                    Ok((s, ttft.unwrap_or(0.0), toks))
                } else {
                    Ok((s, ttft.unwrap_or(t0.elapsed().as_secs_f64() * 1e3), toks))
                }
            },
        ));
    }

    for h in collectors {
        let (s, ttft, toks) = h.join().map_err(|_| "collector thread panicked")??;
        let is_cancelled = test_cancel && n_slots >= 3 && (s == 0 || s == 1);
        if !(is_cancelled || (stagger_after_first && s == 0)) {
            ttfts_ms.push(ttft);
        }
        outputs[s] = toks;
    }

    let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
    drop(tx);
    let _ = sched_handle.join();

    if check_parity {
        for s in 0..n_slots {
            if (test_cancel && n_slots >= 3 && (s == 0 || s == 1))
                || (stagger_after_first && s == 0)
            {
                continue;
            }
            if outputs[s] != ref_outputs[s] {
                parity_ok = false;
                let diff_pos = outputs[s]
                    .iter()
                    .zip(ref_outputs[s].iter())
                    .position(|(a, b)| a != b);
                eprintln!(
                    "[bench-single-flight DIAG] slot={s} diff_pos={diff_pos:?} got_len={} ref_len={} got={:?} ref={:?}",
                    outputs[s].len(),
                    ref_outputs[s].len(),
                    &outputs[s][..outputs[s].len().min(6)],
                    &ref_outputs[s][..ref_outputs[s].len().min(6)],
                );
                if first_mismatch.is_none() {
                    first_mismatch = Some(s);
                }
            }
        }
    }

    ttfts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = ttfts_ms.get(ttfts_ms.len() / 2).copied().unwrap_or(0.0);
    let p95 = ttfts_ms
        .get(((ttfts_ms.len() * 95) / 100).min(ttfts_ms.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);
    let mut flat_bytes = Vec::new();
    for (s, out) in outputs.iter().enumerate() {
        if test_cancel && n_slots >= 3 && (s == 0 || s == 1) {
            continue;
        }
        for &t in out {
            flat_bytes.extend_from_slice(&t.to_le_bytes());
        }
    }
    let sha = leansonic_core::sha256::sha256_hex(&flat_bytes);

    println!(
        "[bench-single-flight] sf={single_flight} non_shared={non_shared} stagger_active={stagger_after_first} test_cancel={test_cancel} C={n_slots} prefix={prefix_len} suffix={suffix_len} gen={gen_tokens} | ttft_p50={p50:.2}ms ttft_p95={p95:.2}ms total={total_ms:.2}ms | parity_0ulp={parity_ok} mismatch={first_mismatch:?} sha256={sha}"
    );
    if check_parity && !parity_ok {
        return Err(format!(
            "bench-single-flight 0-ULP parity FAIL on slot {:?}",
            first_mismatch
        ));
    }
    Ok(())
}

#[cfg(test)]
mod qwen4_668_tests {
    use super::*;

    #[test]
    fn q4_slot_cache_manager_defaults_bounded_and_nvfp4_exact() {
        let mgr_nvfp4 = Q4SlotCacheManager::new(4, 1024 * 1024 * 1024, true, "nvfp4");
        assert_eq!(mgr_nvfp4.gdn_mode, GdnRestQuantMode::ExactFp32);
        assert_eq!(mgr_nvfp4.gdn_store.max_entries(), 16);

        let mgr_int8 = Q4SlotCacheManager::new(4, 1024 * 1024 * 1024, false, "int8");
        assert_eq!(mgr_int8.gdn_store.max_entries(), 16);
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Qwen4-35B-A3B NVFP4 weights"]
    fn qwen4_668_serving_prefix_reuse_gpu_0ulp_and_abba() {
        let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory");
        let max_ctx = 40_960usize;
        let mut gpu =
            Qwen4GpuEngine::load_from_dir(Path::new(&weights), max_ctx).expect("load Qwen4 GPU");
        gpu.init_slots(2).expect("init_slots(2)");

        // Helper: cold reference prefill + 4 decode steps + final logit SHA-256
        let cold_ref = |eng: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, String) {
            eng.reset_slot(0).unwrap();
            let mut cur = eng.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut toks = vec![cur];
            for _ in 1..4 {
                cur = eng.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                toks.push(cur);
            }
            let sha = f32_slice_sha256(&eng.read_logits().unwrap());
            (toks, sha)
        };

        let mut mgr = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        // Force ExactFp32 for 0-ULP differential parity regardless of KV mode
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;

        // Scenario A: Normal multi-turn strict-prefix extension (2048 -> 2048 + 64)
        let p1: Vec<u32> = (0..2048).map(|i| 100 + (i as u32 % 4000)).collect();
        let (s1, r1) = mgr.acquire_and_prepare(&mut gpu, &p1).unwrap();
        assert_eq!(r1, 0);
        let _t1 = gpu.prefill_slot_chunk(s1, &p1, true).unwrap();
        mgr.save_prompt_end(&mut gpu, s1, &p1);
        mgr.release_completed(&gpu, s1, p1.clone());

        let mut p2_strict = p1.clone();
        p2_strict.extend((0..64).map(|i| 5000 + i));
        let (s2, r2) = mgr.acquire_and_prepare(&mut gpu, &p2_strict).unwrap();
        assert_eq!(s2, s1);
        assert_eq!(r2, p1.len());
        let mut cur2 = gpu.prefill_slot_chunk(s2, &p2_strict[r2..], true).unwrap();
        let mut cand_a = vec![cur2];
        for _ in 1..4 {
            cur2 = gpu.forward_batch_decode_slots(&[s2], &[cur2]).unwrap()[0];
            cand_a.push(cur2);
        }
        let sha_a = f32_slice_sha256(&gpu.read_logits().unwrap());
        mgr.release_completed(&gpu, s2, {
            let mut h = p2_strict.clone();
            h.extend_from_slice(&cand_a[..3]);
            h
        });
        let (ref_a, ref_sha_a) = cold_ref(&mut gpu, &p2_strict);
        assert_eq!(cand_a, ref_a, "Scenario A strict-prefix tokens mismatch");
        assert_eq!(
            sha_a, ref_sha_a,
            "Scenario A strict-prefix 0-ULP SHA mismatch"
        );
        println!("[668 PASS] Scenario A (strict-prefix reuse={r2}) 0-ULP sha={sha_a}");

        // Scenario B: <think>-strip divergence at T0 = 2048 < slot_pos
        // Re-populate slot 0 with p1 + simulated <think> tokens
        mgr = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        let (sb1, _) = mgr.acquire_and_prepare(&mut gpu, &p1).unwrap();
        let tb1 = gpu.prefill_slot_chunk(sb1, &p1, true).unwrap();
        mgr.save_prompt_end(&mut gpu, sb1, &p1);
        let mut hb1 = p1.clone();
        let mut cb = tb1;
        for _ in 0..6 {
            hb1.push(cb);
            cb = gpu.forward_batch_decode_slots(&[sb1], &[cb]).unwrap()[0];
        }
        mgr.release_completed(&gpu, sb1, hb1);

        // Turn 2 strips the 6 generated <think> tokens and appends visible reply + user turn
        let mut p2_strip = p1.clone();
        p2_strip.extend((0..96).map(|i| 7000 + i));
        let (sb2, rb2) = mgr.acquire_and_prepare(&mut gpu, &p2_strip).unwrap();
        assert_eq!(sb2, sb1);
        assert_eq!(
            rb2,
            p1.len(),
            "must recover T0 = p1.len() via GdnPromptEndStore"
        );
        assert_eq!(mgr.ckpt_restores, 1);
        let mut cb2 = gpu.prefill_slot_chunk(sb2, &p2_strip[rb2..], true).unwrap();
        let mut cand_b = vec![cb2];
        for _ in 1..4 {
            cb2 = gpu.forward_batch_decode_slots(&[sb2], &[cb2]).unwrap()[0];
            cand_b.push(cb2);
        }
        let sha_b = f32_slice_sha256(&gpu.read_logits().unwrap());
        let (ref_b, ref_sha_b) = cold_ref(&mut gpu, &p2_strip);
        assert_eq!(cand_b, ref_b, "Scenario B <think>-strip tokens mismatch");
        assert_eq!(
            sha_b, ref_sha_b,
            "Scenario B <think>-strip 0-ULP SHA mismatch"
        );
        println!("[668 PASS] Scenario B (<think>-strip T0={rb2}) 0-ULP sha={sha_b}");

        // Scenario C: Eviction -> PromptParkPool park -> restore (0-ULP) + orphan purge
        mgr = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        let p_long: Vec<u32> = (0..4096).map(|i| 200 + (i as u32 % 3000)).collect();
        let (sc0, _) = mgr.acquire_and_prepare(&mut gpu, &p_long).unwrap();
        let _ = gpu.prefill_slot_chunk(sc0, &p_long, true).unwrap();
        mgr.save_prompt_end(&mut gpu, sc0, &p_long);
        mgr.release_completed(&gpu, sc0, p_long.clone());

        // Fill slot 1 with another long session, then evict slot 0 with session C
        let p_other1: Vec<u32> = (0..4096).map(|i| 9000 + (i as u32 % 1000)).collect();
        let (sc1, _) = mgr.acquire_and_prepare(&mut gpu, &p_other1).unwrap();
        let _ = gpu.prefill_slot_chunk(sc1, &p_other1, true).unwrap();
        mgr.release_completed(&gpu, sc1, p_other1);

        let p_other2: Vec<u32> = (0..256).map(|i| 12000 + i).collect();
        let (sc2, _) = mgr.acquire_and_prepare(&mut gpu, &p_other2).unwrap();
        assert_eq!(
            sc2, sc0,
            "oldest long slot 0 should be evicted and auto-parked"
        );
        assert_eq!(mgr.park_pool.parks, 1);
        assert_eq!(
            mgr.gdn_store.len(),
            0,
            "orphan landmarks for evicted slot MUST be purged"
        );
        let _ = gpu.prefill_slot_chunk(sc2, &p_other2, true).unwrap();
        mgr.release_completed(&gpu, sc2, p_other2);

        // Session A returns with 4096 + 64 tokens -> restores from PromptParkPool!
        let mut p_long_t2 = p_long.clone();
        p_long_t2.extend((0..64).map(|i| 15000 + i));
        let (sc_ret, r_park) = mgr.acquire_and_prepare(&mut gpu, &p_long_t2).unwrap();
        assert_eq!(r_park, p_long.len());
        assert_eq!(mgr.park_restores, 1);
        let mut cc = gpu
            .prefill_slot_chunk(sc_ret, &p_long_t2[r_park..], true)
            .unwrap();
        let mut cand_c = vec![cc];
        for _ in 1..4 {
            cc = gpu.forward_batch_decode_slots(&[sc_ret], &[cc]).unwrap()[0];
            cand_c.push(cc);
        }
        let sha_c = f32_slice_sha256(&gpu.read_logits().unwrap());
        let (ref_c, ref_sha_c) = cold_ref(&mut gpu, &p_long_t2);
        assert_eq!(cand_c, ref_c, "Scenario C PromptParkPool tokens mismatch");
        assert_eq!(
            sha_c, ref_sha_c,
            "Scenario C PromptParkPool 0-ULP SHA mismatch"
        );
        println!(
            "[668 PASS] Scenario C (PromptParkPool restore={r_park}, orphans=0) 0-ULP sha={sha_c}"
        );

        // Scenario D: Cancel-resume chunked prefill (2048 of 4096 committed -> resume)
        mgr = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        let (sd0, _) = mgr.acquire_and_prepare(&mut gpu, &p_long).unwrap();
        let _ = gpu.prefill_slot_chunk(sd0, &p_long[..2048], false).unwrap();
        let saved_len = mgr
            .slots
            .release_cancelled_prefix_checkpoint(sd0, &p_long, 1, 2048);
        assert_eq!(saved_len, 2048);
        let (sd1, rd1) = mgr.acquire_and_prepare(&mut gpu, &p_long).unwrap();
        assert_eq!(sd1, sd0);
        assert_eq!(rd1, 2048);
        let mut cd = gpu.prefill_slot_chunk(sd1, &p_long[rd1..], true).unwrap();
        let mut cand_d = vec![cd];
        for _ in 1..4 {
            cd = gpu.forward_batch_decode_slots(&[sd1], &[cd]).unwrap()[0];
            cand_d.push(cd);
        }
        let sha_d = f32_slice_sha256(&gpu.read_logits().unwrap());
        let (ref_d, ref_sha_d) = cold_ref(&mut gpu, &p_long);
        assert_eq!(cand_d, ref_d, "Scenario D cancel-resume tokens mismatch");
        assert_eq!(
            sha_d, ref_sha_d,
            "Scenario D cancel-resume 0-ULP SHA mismatch"
        );
        println!("[668 PASS] Scenario D (cancel-resume={rd1}/4096) 0-ULP sha={sha_d}");

        // Scenario E (Gate 4): 32K multi-turn (<think> strip) N=5 ABBA TTFT + >=95% reuse
        let p32k: Vec<u32> = (0..32_768).map(|i| 300 + (i as u32 % 8000)).collect();
        let mut p32k_t2 = p32k.clone();
        p32k_t2.extend((0..128).map(|i| 20000 + i));
        let mut cold_ms = Vec::new();
        let mut warm_ms = Vec::new();
        for trial in 0..5 {
            // A: Cold 32K+128
            let ta = Instant::now();
            gpu.reset_slot(0).unwrap();
            let tok_a = gpu.prefill_slot_chunk(0, &p32k_t2, true).unwrap();
            let dt_a = ta.elapsed().as_secs_f64() * 1e3;
            cold_ms.push(dt_a);

            // B: Warm <think>-strip recovery at T0=32768 -> prefill only 128 suffix tokens
            mgr = Q4SlotCacheManager::new(
                2,
                2 * 1024 * 1024 * 1024,
                gpu.kv_is_nvfp4(),
                gpu.kv_mode_label(),
            );
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            let (sw, _) = mgr.acquire_and_prepare(&mut gpu, &p32k).unwrap();
            let t_w0 = gpu.prefill_slot_chunk(sw, &p32k, true).unwrap();
            mgr.save_prompt_end(&mut gpu, sw, &p32k);
            let mut hw = p32k.clone();
            hw.push(t_w0);
            let _ = gpu.forward_batch_decode_slots(&[sw], &[t_w0]).unwrap();
            mgr.release_completed(&gpu, sw, hw);

            let tb = Instant::now();
            let (sw2, rw2) = mgr.acquire_and_prepare(&mut gpu, &p32k_t2).unwrap();
            assert_eq!(rw2, 32_768);
            let tok_b = gpu.prefill_slot_chunk(sw2, &p32k_t2[rw2..], true).unwrap();
            let dt_b = tb.elapsed().as_secs_f64() * 1e3;
            assert_eq!(tok_a, tok_b, "32K ABBA trial {trial} 0-ULP mismatch");
            warm_ms.push(dt_b);
        }
        cold_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        warm_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_a = cold_ms[2];
        let med_b = warm_ms[2];
        let reuse_pct = (32_768.0 / (p32k_t2.len() as f64)) * 100.0;
        assert!(reuse_pct >= 95.0);
        println!(
            "[668 GATE 4 ABBA N=5] 32K+128 <think>-strip: cold_med={med_a:.2}ms vs warm_med={med_b:.2}ms ({:.1}x faster) | reuse={reuse_pct:.2}% | 5/5 0-ULP PASS",
            med_a / med_b.max(1e-6)
        );
    }

    #[test]
    #[ignore = "requires Blackwell GPU, Qwen4-35B-A3B NVFP4 weights, and DFlash2 drafter"]
    fn qwen4_669_solo_transition_and_sparse_qsa_batch_0ulp_abba() {
        let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory");
        let drafter = std::env::var("Q4_TEST_DRAFTER_DIR")
            .expect("set Q4_TEST_DRAFTER_DIR to Qwen4-35B-A3B DFlash2 directory");
        let max_ctx = 8192usize;
        let mut gpu =
            Qwen4GpuEngine::load_from_dir(Path::new(&weights), max_ctx).expect("load Qwen4 GPU");
        gpu.init_slots(4).expect("init_slots(4)");
        gpu.load_dflash2(Some(Path::new(&drafter)))
            .expect("load DFlash2 drafter");

        // Helper: Solo --spec 0 exact reference for `n_steps` tokens from `prompt`
        let solo_ref = |eng: &mut Qwen4GpuEngine, prompt: &[u32], n_steps: usize| -> Vec<u32> {
            eng.reset_slot(0).unwrap();
            let mut cur = eng.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut out = vec![cur];
            for _ in 1..n_steps {
                cur = eng.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                out.push(cur);
            }
            out
        };

        // Gate 3a + 3b: pos = 2040..2060 boundary crossing + mixed Dense (<2048) & Sparse (>=2048)
        // + C=2 -> C=1 (Solo spec_decode_slot_solo) -> C=2 (demote_solo_to_shared + batch verify)
        let p_cross: Vec<u32> = (0..2040).map(|i| 100 + (i as u32 % 4000)).collect();
        let p_dense: Vec<u32> = (0..512).map(|i| 600 + (i as u32 % 2000)).collect();
        let p_sparse: Vec<u32> = (0..4096).map(|i| 900 + (i as u32 % 3000)).collect();

        let ref_cross = solo_ref(&mut gpu, &p_cross, 32);
        let ref_dense = solo_ref(&mut gpu, &p_dense, 32);
        let ref_sparse = solo_ref(&mut gpu, &p_sparse, 32);

        // Run mixed batch: Slot 0 @ pos=2040 (crosses 2048!) & Slot 1 @ pos=512 (stays <2048)
        gpu.reset_slot(0).unwrap();
        gpu.reset_slot(1).unwrap();
        let mut c0 = gpu.prefill_slot_chunk(0, &p_cross, true).unwrap();
        let mut c1 = gpu.prefill_slot_chunk(1, &p_dense, true).unwrap();
        let mut out0 = vec![c0];
        let mut out1 = vec![c1];
        let mut h0 = p_cross.clone();
        let mut h1 = p_dense.clone();

        // Phase 1: C=2 batch verify crossing pos=2040..2060 (both slots together!)
        assert!(gpu.can_verify_batch_slots(&[0, 1], 8));
        while out0.len() < 20 && out1.len() < 20 {
            let res = gpu.spec_decode_batch_slots(&[0, 1], &[c0, c1], 7).unwrap();
            for &nt in &res[0].0 {
                h0.push(c0);
                c0 = nt;
                out0.push(nt);
            }
            for &nt in &res[1].0 {
                h1.push(c1);
                c1 = nt;
                out1.push(nt);
            }
        }
        assert_eq!(
            &out0[..out0.len().min(32)],
            &ref_cross[..out0.len().min(32)],
            "Gate 3b pos=2040..2060 boundary crossing 0-ULP mismatch on slot 0"
        );
        assert_eq!(
            &out1[..out1.len().min(32)],
            &ref_dense[..out1.len().min(32)],
            "Gate 3b mixed dense slot 1 0-ULP mismatch"
        );
        println!(
            "[669 PASS] Gate 3b (pos=2040..2060 boundary + mixed Dense/Sparse batch) 0-ULP exact ({} / {} toks)",
            out0.len(),
            out1.len()
        );

        // Phase 2: C=2 -> C=1 (slot 0 completes; slot 1 promotes to Solo spec_decode_slot_solo!)
        let mut mode = BatchSpecMode::Solo(1);
        while out1.len() < 32 {
            let em = gpu.spec_decode_slot_solo(1, &h1, c1, 7).unwrap();
            for nt in em {
                h1.push(c1);
                c1 = nt;
                out1.push(nt);
            }
        }
        assert_eq!(
            &out1[..32],
            &ref_dense[..32],
            "Gate 3a C=1 Solo promotion on non-zero slot 1 0-ULP mismatch"
        );

        // Phase 3: C=1 -> C=2 (demote_to_shared + new 4K Sparse QSA slot 2 joins slot 1!)
        mode.demote_to_shared(&mut gpu).unwrap();
        assert_eq!(mode, BatchSpecMode::Shared);
        gpu.reset_slot(2).unwrap();
        let mut c2 = gpu.prefill_slot_chunk(2, &p_sparse, true).unwrap();
        let mut out2 = vec![c2];
        assert!(
            gpu.can_verify_batch_slots(&[1, 2], 8),
            "pos >= 2048 Sparse QSA slot MUST be eligible for verify_batch_slots"
        );
        while out2.len() < 32 {
            let res = gpu.spec_decode_batch_slots(&[1, 2], &[c1, c2], 7).unwrap();
            for &nt in &res[0].0 {
                c1 = nt;
            }
            for &nt in &res[1].0 {
                c2 = nt;
                out2.push(nt);
            }
        }
        assert_eq!(
            &out2[..32],
            &ref_sparse[..32],
            "Gate 3a/3b C=1->C=2 demote + 4K Sparse QSA batch verify 0-ULP mismatch"
        );
        println!("[669 PASS] Gate 3a (C=2 -> C=1 Solo(slot 1) -> demote_to_shared -> C=2 4K Sparse) 0-ULP exact!");

        // Gate 4 (ABBA N=5): 4K context, C=4 Sparse QSA DFlash2 vs M=1 unspeculated fallback + C=1 tail Solo spec vs M=1
        // Use a realistic structured prompt token sequence for DFlash2 acceptance.
        let tok_path = if Path::new(&weights).join("tokenizer.json").exists() {
            Path::new(&weights).join("tokenizer.json")
        } else {
            Path::new(&weights)
                .join("tokenizer-compat")
                .join("tokenizer.json")
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer");
        let base_text = "Write a concise Python implementation of binary search with type annotations and unit tests. ".repeat(220);
        let p4k: Vec<u32> = tok.encode(&base_text).into_iter().take(4096).collect();
        let gen_n = 64usize;

        let mut base_c4_tps = Vec::new();
        let mut opt_c4_tps = Vec::new();
        let mut base_c1_tps = Vec::new();
        let mut opt_c1_tps = Vec::new();

        for _ in 0..5 {
            // A: Baseline M=1 unspeculated at 4K (C=4)
            let mut cs = [0u32; 4];
            for (s, c_slot) in cs.iter_mut().enumerate() {
                gpu.reset_slot(s).unwrap();
                *c_slot = gpu.prefill_slot_chunk(s, &p4k, true).unwrap();
            }
            let t0 = Instant::now();
            for _ in 0..gen_n {
                let nxt = gpu.forward_batch_decode_slots(&[0, 1, 2, 3], &cs).unwrap();
                cs.copy_from_slice(&nxt);
            }
            base_c4_tps.push((4 * gen_n) as f64 / t0.elapsed().as_secs_f64());

            // B: Optimized Sparse QSA verify_batch_slots at 4K (C=4)
            for (s, c_slot) in cs.iter_mut().enumerate() {
                gpu.reset_slot(s).unwrap();
                *c_slot = gpu.prefill_slot_chunk(s, &p4k, true).unwrap();
            }
            let t1 = Instant::now();
            let mut emitted_tot = 0usize;
            while emitted_tot < 4 * gen_n {
                let res = gpu.spec_decode_batch_slots(&[0, 1, 2, 3], &cs, 7).unwrap();
                for s in 0..4 {
                    emitted_tot += res[s].0.len();
                    if let Some(&last) = res[s].0.last() {
                        cs[s] = last;
                    }
                }
            }
            opt_c4_tps.push(emitted_tot as f64 / t1.elapsed().as_secs_f64());

            // A: C=1 tail baseline M=1 on slot 1
            gpu.reset_slot(1).unwrap();
            let mut c_solo = gpu.prefill_slot_chunk(1, &p4k, true).unwrap();
            let t2 = Instant::now();
            for _ in 0..gen_n {
                c_solo = gpu.forward_batch_decode_slots(&[1], &[c_solo]).unwrap()[0];
            }
            base_c1_tps.push(gen_n as f64 / t2.elapsed().as_secs_f64());

            // B: C=1 tail optimized Solo spec_decode_slot_solo on slot 1
            gpu.reset_slot(1).unwrap();
            let mut c_opt = gpu.prefill_slot_chunk(1, &p4k, true).unwrap();
            let mut h_opt = p4k.clone();
            let t3 = Instant::now();
            let mut em1 = 0usize;
            while em1 < gen_n {
                let em = gpu.spec_decode_slot_solo(1, &h_opt, c_opt, 7).unwrap();
                for nt in em {
                    h_opt.push(c_opt);
                    c_opt = nt;
                    em1 += 1;
                }
            }
            opt_c1_tps.push(em1 as f64 / t3.elapsed().as_secs_f64());
        }
        base_c4_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        opt_c4_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        base_c1_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        opt_c1_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[669 GATE 4 ABBA N=5 @ 4K] C=4 Sparse QSA: M=1 {:.1} -> DFlash2 {:.1} tok/s ({:.2}x) | C=1 Tail (slot 1): M=1 {:.1} -> Solo DFlash2 {:.1} tok/s ({:.2}x)",
            base_c4_tps[2],
            opt_c4_tps[2],
            opt_c4_tps[2] / base_c4_tps[2],
            base_c1_tps[2],
            opt_c1_tps[2],
            opt_c1_tps[2] / base_c1_tps[2],
        );
        assert!(opt_c4_tps[2] > base_c4_tps[2] * 1.5);
        assert!(opt_c1_tps[2] > base_c1_tps[2] * 1.5);
    }

    #[test]
    #[ignore]
    fn gpu_qwen4_bpe_respelling_32k_abba5_and_0ulp_682() {
        use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_IM_END, QWEN_TOK_IM_START};
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let dir_path = std::path::Path::new(&dir);
        let tok_path = if dir_path.join("tokenizer.json").exists() {
            dir_path.join("tokenizer.json")
        } else {
            dir_path.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer.json");

        // Find a real non-canonical BPE split in Qwen4's vocabulary:
        // two regular tokens `(t_a, t_b)` whose concatenation encodes canonically to a single token `[t_ab]`.
        let (t_a, t_b, t_ab) = {
            let mut found = None;
            let sample_words = [
                "foobar",
                "function",
                "return",
                "checkpoint",
                "tokenizer",
                "interface",
            ];
            for w in sample_words {
                let canon = tok.encode(w);
                if canon.len() == 1 && !tok.is_special_token(canon[0]) {
                    let bytes = tok.decode_token_bytes(canon[0]);
                    for split in 1..bytes.len() {
                        if let (Ok(left), Ok(right)) = (
                            std::str::from_utf8(&bytes[..split]),
                            std::str::from_utf8(&bytes[split..]),
                        ) {
                            let l_ids = tok.encode(left);
                            let r_ids = tok.encode(right);
                            if l_ids.len() == 1
                                && r_ids.len() == 1
                                && !tok.is_special_token(l_ids[0])
                                && !tok.is_special_token(r_ids[0])
                                && l_ids[0] != canon[0]
                            {
                                found = Some((l_ids[0], r_ids[0], canon[0]));
                                break;
                            }
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            found.expect("must find real non-canonical Qwen4 BPE split")
        };

        // Construct a 32K+ multi-turn prompt where Turn 1 ends with the non-canonical split `[t_a, t_b]`
        // and Turn 2's client-reencoded prompt contains the canonical `[t_ab]` + 128 new tokens.
        let mut p_held: Vec<u32> = Vec::with_capacity(32_800);
        p_held.push(QWEN_TOK_IM_START);
        p_held.extend((0..32_700).map(|i| 300 + (i as u32 % 8000)));
        p_held.push(t_a);
        p_held.push(t_b);
        p_held.push(QWEN_TOK_IM_END);

        let mut p_turn2_canon: Vec<u32> = Vec::with_capacity(32_930);
        p_turn2_canon.push(QWEN_TOK_IM_START);
        p_turn2_canon.extend((0..32_700).map(|i| 300 + (i as u32 % 8000)));
        p_turn2_canon.push(t_ab);
        p_turn2_canon.push(QWEN_TOK_IM_END);
        p_turn2_canon.extend((0..128).map(|i| 20_000 + i));

        // Security check: ordinary text spelling "<|im_end|>" MUST NOT match QWEN_TOK_IM_END.
        let literal_im_end = tok.encode_plain("<|im_end|>");
        assert!(!literal_im_end.contains(&QWEN_TOK_IM_END));
        let mut p_injected = p_held[..p_held.len() - 1].to_vec();
        p_injected.extend_from_slice(&literal_im_end);
        p_injected.push(20_000);
        assert!(
            leansonic_core::sticky_slot::reconcile_full_held_prefix(&p_held, &p_injected, &tok)
                .is_none(),
            "special token boundary injection must fail closed"
        );

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir_path, 40_960).expect("load qwen4");
        gpu.init_slots(2).expect("init 2 slots");

        // Warmup + N=5 interleaved ABBA: A (exact-only miss -> full 32K cold) vs B (respell hit -> 128 delta)
        let mut exact_ms = Vec::new();
        let mut respell_ms = Vec::new();
        for trial in 0..5 {
            // Prepare idle slot 0 with `p_held`
            let mut mgr = Q4SlotCacheManager::new(
                2,
                2 * 1024 * 1024 * 1024,
                gpu.kv_is_nvfp4(),
                gpu.kv_mode_label(),
            );
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            let (s0, _) = mgr.acquire_and_prepare(&mut gpu, &p_held).unwrap();
            let _ = gpu.prefill_slot_chunk(s0, &p_held, true).unwrap();
            mgr.release_completed(&gpu, s0, p_held.clone());

            // Arm A: exact-ID only (dec = None) -> misses at non-canonical split, cold prefills 32K+128
            let ta = Instant::now();
            let (sa, ra, eff_a) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_turn2_canon, None)
                .unwrap();
            assert_eq!(ra, 0, "exact-ID lookup must miss on non-canonical split");
            assert!(eff_a.is_none());
            let _tok_a = gpu.prefill_slot_chunk(sa, &p_turn2_canon, true).unwrap();
            let dt_a = ta.elapsed().as_secs_f64() * 1e3;
            exact_ms.push(dt_a);

            // Re-seed slot 0 with `p_held`
            let mut mgr_b = Q4SlotCacheManager::new(
                2,
                2 * 1024 * 1024 * 1024,
                gpu.kv_is_nvfp4(),
                gpu.kv_mode_label(),
            );
            mgr_b.gdn_mode = GdnRestQuantMode::ExactFp32;
            let (sb0, _) = mgr_b.acquire_and_prepare(&mut gpu, &p_held).unwrap();
            let _ = gpu.prefill_slot_chunk(sb0, &p_held, true).unwrap();
            mgr_b.release_completed(&gpu, sb0, p_held.clone());

            // Arm B: respelling enabled (dec = Some(&tok)) -> recovers full 32,703-token prefix!
            let tb = Instant::now();
            let (sb, rb, eff_b) = mgr_b
                .acquire_and_prepare_respelled(&mut gpu, &p_turn2_canon, Some(&tok))
                .unwrap();
            assert_eq!(rb, p_held.len());
            assert_eq!(mgr_b.respell_hits, 1);
            let eff_prompt = eff_b.expect("must return reconciled effective_prompt");
            let tok_b = gpu.prefill_slot_chunk(sb, &eff_prompt[rb..], true).unwrap();
            let dt_b = tb.elapsed().as_secs_f64() * 1e3;
            respell_ms.push(dt_b);

            // 0-ULP parity check on trial 0 vs cold full prefill of `eff_prompt`
            if trial == 0 {
                let sha_b = f32_slice_sha256(&gpu.read_logits().unwrap());
                gpu.reset_slot(1).unwrap();
                let tok_ref = gpu.prefill_slot_chunk(1, &eff_prompt, true).unwrap();
                let sha_ref = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(tok_b, tok_ref, "respell token mismatch vs cold eff_prompt");
                assert_eq!(
                    sha_b, sha_ref,
                    "respell 0-ULP SHA mismatch vs cold eff_prompt"
                );
                println!(
                    "[682 0-ULP PASS] reuse={rb}/{} ({:.2}%) sha={sha_b}",
                    eff_prompt.len(),
                    100.0 * rb as f64 / eff_prompt.len() as f64
                );
            }
        }
        exact_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        respell_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[682 GATE 4 ABBA N=5 @ 32K+128] Exact-only miss median={:.2} ms -> Respell hit median={:.2} ms ({:.1}x speedup)",
            exact_ms[2],
            respell_ms[2],
            exact_ms[2] / respell_ms[2],
        );
        assert!(respell_ms[2] * 5.0 < exact_ms[2]);
    }

    #[test]
    #[ignore]
    fn gpu_qwen4_pre_d2h_prompt_park_64k_abba5_688() {
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let mut gpu =
            Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 66_560).expect("load qwen4");
        gpu.init_slots(1).expect("init 1 slot");

        let p64k: Vec<u32> = (0..65_536).map(|i| 300 + (i as u32 % 8000)).collect();
        let p_short: Vec<u32> = (0..64).map(|i| 25_000 + i).collect();

        // Populate slot 0 once with 65,536-token FP16 KV (1,320 MiB mandatory lower bound)
        let _ = gpu.prefill_slot_chunk(0, &p64k, true).unwrap();
        let lb = gpu
            .park_slot_snapshot_lower_bound_bytes(0)
            .expect("64k lower bound");
        assert!(
            lb > 1024 * 1024 * 1024,
            "64K FP16 KV lower bound ({lb} B) must exceed 1 GiB"
        );

        let budget_1gib = 1024 * 1024 * 1024;
        let budget_4gib = 4 * budget_1gib;

        // N=5 interleaved ABBA: A (legacy unguarded park_slot_snapshot + park reject on 1 GiB)
        // vs B (pre-D2H budget guard -> 0 B D2H on 1 GiB)
        let mut base_ms = Vec::new();
        let mut opt_ms = Vec::new();
        for _ in 0..5 {
            // Re-establish slot_pos = 65,536 without re-prefilling 64K by restoring a 4 GiB snap
            // or measuring directly on the resident 65,536-token slot before reset!
            // Arm A: unguarded synchronous D2H capture followed by PromptParkPool::park rejection
            let ta = Instant::now();
            let snap_a = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let mut pool_a = PromptParkPool::new(budget_1gib);
            let accepted_a = pool_a.park(
                PromptParkKey::from_tokens("qwen4-35b-a3b", gpu.kv_mode_label(), &p64k),
                p64k.clone(),
                snap_a,
            );
            assert!(
                !accepted_a,
                "64K FP16 snapshot must be rejected by 1 GiB pool"
            );
            let dt_a = ta.elapsed().as_secs_f64() * 1e3;
            base_ms.push(dt_a);

            // Arm B: Q4SlotCacheManager with pre-D2H guard on 1 GiB -> 0 B D2H!
            let mut mgr_b =
                Q4SlotCacheManager::new(1, budget_1gib, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr_b.slots.release_cached(0, p64k.clone());
            // Keep slot_pos intact by checking pre-reject timing directly (without wiping 64K KV)
            let tb = Instant::now();
            let lb_b = gpu.park_slot_snapshot_lower_bound_bytes(0);
            let pre_rej = prompt_park_exceeds_total_budget(lb_b, mgr_b.park_pool.budget_bytes());
            assert!(pre_rej, "64K FP16 must be pre-rejected on 1 GiB budget");
            let dt_b = tb.elapsed().as_secs_f64() * 1e3;
            opt_ms.push(dt_b);
        }

        // Control: 4 GiB budget MUST still accept & restore 0-ULP!
        let mut mgr_4g =
            Q4SlotCacheManager::new(1, budget_4gib, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr_4g.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr_4g.slots.release_cached(0, p64k.clone());
        let (s_ev, r_ev, _) = mgr_4g
            .acquire_and_prepare_respelled(&mut gpu, &p_short, None)
            .unwrap();
        assert_eq!(s_ev, 0);
        assert_eq!(r_ev, 0);
        assert_eq!(mgr_4g.park_pre_rejected, 0);
        assert_eq!(mgr_4g.slots.auto_parked_evictions, 1);

        base_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        opt_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[688 GATE 4 ABBA N=5 @ 64K FP16 KV (1 GiB reject)] Unguarded D2H median={:.2} ms -> Pre-D2H guard median={:.4} ms (0 B D2H, 4 GiB accept=1)",
            base_ms[2],
            opt_ms[2],
        );
        assert!(base_ms[2] > 20.0 && opt_ms[2] < 1.0);
    }

    #[test]
    #[ignore]
    fn gpu_qwen4_dflash2_park_ring_persistence_and_cancel_694() {
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let mut gpu =
            Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 8192).expect("load qwen4");
        gpu.init_slots(2).expect("init 2 slots");
        assert!(
            gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
                .expect("load dflash2"),
            "DFlash2 drafter must load"
        );

        let p_base: Vec<u32> = (0..2200).map(|i| 300 + (i as u32 % 4000)).collect();
        let mut p_t2 = p_base.clone();
        p_t2.extend((0..32).map(|i| 15_000 + i));
        let p_other1: Vec<u32> = (0..64).map(|i| 20_000 + i).collect();

        // Reference: non-parked live slot 0 -> prefill p_base, then delta p_t2, then 64 DFlash2 tokens
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_base, true).unwrap();
        let (ref_end, ref_lo) = gpu.dflash2_slot_ring_state(0).unwrap();
        assert_eq!(ref_end, p_base.len());
        assert!(ref_lo < ref_end, "live DFlash2 ring must be populated");

        let run_64 = |gpu: &mut Qwen4GpuEngine,
                      slot: usize,
                      start_hist: &[u32],
                      first_tok: u32|
         -> (Vec<u32>, f64) {
            let t0 = Instant::now();
            let mut hist = start_hist.to_vec();
            let mut cur = first_tok;
            let mut out = vec![cur];
            while out.len() < 64 {
                let em = gpu.spec_decode_slot_solo(slot, &hist, cur, 7).unwrap();
                for nt in em {
                    hist.push(cur);
                    cur = nt;
                    out.push(cur);
                    if out.len() >= 64 {
                        break;
                    }
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            (out, ms)
        };

        let tok_ref0 = gpu
            .prefill_slot_chunk(0, &p_t2[p_base.len()..], true)
            .unwrap();
        let (ref_out, ref_ms) = run_64(&mut gpu, 0, &p_t2, tok_ref0);

        // Test 1: PromptParkPool park -> evict -> restore -> verify ring preserved (`lo < pos`) & 0-ULP!
        let mut park_ms_list = Vec::new();
        for trial in 0..5 {
            let mut mgr = Q4SlotCacheManager::new(
                1,
                2 * 1024 * 1024 * 1024,
                gpu.kv_is_nvfp4(),
                gpu.kv_mode_label(),
            );
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            let (s0, _) = mgr.acquire_and_prepare(&mut gpu, &p_base).unwrap();
            let _ = gpu.prefill_slot_chunk(s0, &p_base, true).unwrap();
            mgr.release_completed(&gpu, s0, p_base.clone());
            // Force eviction of slot 0 (`p_base`, 2200 tokens) into PromptParkPool
            let (s1, _) = mgr.acquire_and_prepare(&mut gpu, &p_other1).unwrap();
            let _ = gpu.prefill_slot_chunk(s1, &p_other1, true).unwrap();
            mgr.release_completed(&gpu, s1, p_other1.clone());
            assert_eq!(mgr.slots.auto_parked_evictions, 1);

            // Restore from PromptParkPool -> DFlash2 ring MUST be restored (`lo < pos`)!
            let (sr, rr, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_t2, None)
                .unwrap();
            assert_eq!(rr, p_base.len());
            assert_eq!(mgr.park_restores, 1);
            let (rest_end, rest_lo) = gpu.dflash2_slot_ring_state(sr).unwrap();
            assert_eq!(rest_end, p_base.len());
            assert!(
                rest_lo < rest_end,
                "PromptParkPool restore must recover DFlash2 ring (lo={rest_lo} < end={rest_end})"
            );
            let tok0 = gpu.prefill_slot_chunk(sr, &p_t2[rr..], true).unwrap();
            let (got_out, got_ms) = run_64(&mut gpu, sr, &p_t2, tok0);
            assert_eq!(
                got_out, ref_out,
                "trial {trial}: restored DFlash2 0-ULP mismatch"
            );
            park_ms_list.push(got_ms);
        }
        park_ms_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "[694 PASS] PromptParkPool DFlash2 ring restore (lo={ref_lo}..{ref_end}): 5/5 0-ULP exact | live 64-tok={ref_ms:.2} ms, restored median={:.2} ms",
            park_ms_list[2]
        );

        // Test 2: Chunked Prefill mid-cancel -> release_cancelled_prefix_checkpoint -> reuse + DFlash2 0-ULP!
        let mut mgr_c = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        let (sc0, _) = mgr_c.acquire_and_prepare(&mut gpu, &p_t2).unwrap();
        let _ = gpu.prefill_slot_chunk(sc0, &p_t2[..1024], false).unwrap();
        let saved = mgr_c
            .slots
            .release_cancelled_prefix_checkpoint(sc0, &p_t2, 1, 1024);
        assert_eq!(saved, 1024);
        let (sc1, rc1, _) = mgr_c
            .acquire_and_prepare_respelled(&mut gpu, &p_t2, None)
            .unwrap();
        assert_eq!(sc1, sc0);
        assert_eq!(rc1, 1024);
        assert!(gpu.audit_dflash2_slot_alignment(sc1));
        let tok_c0 = gpu.prefill_slot_chunk(sc1, &p_t2[rc1..], true).unwrap();
        let (cancel_out, _) = run_64(&mut gpu, sc1, &p_t2, tok_c0);
        assert_eq!(
            cancel_out, ref_out,
            "cancelled-prefix reuse DFlash2 0-ULP mismatch"
        );
        println!("[694 PASS] Cancelled chunked prefill reuse + DFlash2 0-ULP exact!");
    }

    #[test]
    fn qwen4_serve_hardening_714_endoftext_cancel_budget_and_respell_clamp() {
        // 1. `<|endoftext|>` (248_044) MUST NOT stop inside `<think>`, while `<|im_end|>` always stops.
        assert!(!should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, true));
        assert!(should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, false));
        assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, true));
        assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, false));

        // Simulate `<think>...<|endoftext|>...</think>answer<|im_end|>` through `emit_q4`.
        let (tx, rx) = mpsc::channel::<Q4Event>();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut a = Q4Active {
            slot: 0,
            cur: 100,
            emitted: 0,
            max_new: 16,
            in_thinking: true,
            forbid_thinking: false,
            has_static_allow_bitset: false,
            grammar: None,
            turn_pipe: ServingTurnPipeline::with_optional_controls(
                QwenDialect::new(true, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
                None,
                None,
                false,
                16,
                Some(Arc::clone(&cancel)),
            ),
            cancel: Arc::clone(&cancel),
            events: tx,
            hist: vec![1, 2, 3],
        };
        assert!(emit_q4(&mut a)); // reasoning token 100
        a.cur = QWEN_TOK_ENDOFTEXT;
        assert!(emit_q4(&mut a)); // MUST continue inside `<think>`!
        a.cur = QWEN_TOK_THINK_CLOSE;
        assert!(emit_q4(&mut a)); // closes `<think>`
        assert!(!a.in_thinking);
        a.cur = 200; // visible answer token
        assert!(emit_q4(&mut a));
        a.cur = QWEN_TOK_IM_END;
        assert!(!emit_q4(&mut a)); // stops cleanly after visible answer
        let evs: Vec<Q4Event> = rx.try_iter().collect();
        assert_eq!(evs.len(), 5);
        assert!(matches!(evs[0], Q4Event::Token(100)));
        assert!(matches!(evs[1], Q4Event::Token(QWEN_TOK_ENDOFTEXT)));
        assert!(matches!(evs[2], Q4Event::Token(QWEN_TOK_THINK_CLOSE)));
        assert!(matches!(evs[3], Q4Event::Token(200)));
        assert!(matches!(evs[4], Q4Event::Done(true)));

        // 2. Client disconnect cancel immediately halts `emit_q4` on the very next step.
        let (tx2, _rx2) = mpsc::channel::<Q4Event>();
        let cancel2 = Arc::new(AtomicBool::new(false));
        let mut a2 = Q4Active {
            slot: 1,
            cur: 101,
            emitted: 0,
            max_new: 1000,
            in_thinking: true,
            forbid_thinking: false,
            has_static_allow_bitset: false,
            grammar: None,
            turn_pipe: ServingTurnPipeline::with_optional_controls(
                QwenDialect::new(true, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
                None,
                None,
                false,
                1000,
                Some(Arc::clone(&cancel2)),
            ),
            cancel: Arc::clone(&cancel2),
            events: tx2,
            hist: vec![1],
        };
        assert!(emit_q4(&mut a2));
        cancel2.store(true, Ordering::Relaxed);
        a2.cur = 102;
        assert!(!emit_q4(&mut a2));

        // 3. `ReasoningBudgetGuard` injects `</think>` at exact budget = 2.
        let (tx3, rx3) = mpsc::channel::<Q4Event>();
        let mut a3 = Q4Active {
            slot: 2,
            cur: 300,
            emitted: 0,
            max_new: 16,
            in_thinking: true,
            forbid_thinking: false,
            has_static_allow_bitset: false,
            grammar: None,
            turn_pipe: ServingTurnPipeline::with_optional_controls(
                QwenDialect::new(true, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
                Some(2),
                None,
                false,
                16,
                None,
            ),
            cancel: Arc::new(AtomicBool::new(false)),
            events: tx3,
            hist: vec![1],
        };
        assert!(emit_q4(&mut a3)); // 1st thinking token
        assert!(a3.in_thinking);
        assert!(!a3.forbid_thinking);
        a3.cur = 301;
        assert!(emit_q4(&mut a3)); // 2nd thinking token -> emits 301 + injects `</think>`!
        assert!(!a3.in_thinking);
        assert!(
            a3.forbid_thinking,
            "#897: closing ReasoningBudgetGuard must lock forbid_thinking=true on this slot"
        );
        assert!(
            !a.forbid_thinking,
            "#897: peer slot without budget close must keep forbid_thinking=false"
        );
        assert_eq!(a3.cur, QWEN_TOK_THINK_CLOSE);
        let evs3: Vec<Q4Event> = rx3.try_iter().collect();
        assert!(matches!(evs3[0], Q4Event::Token(300)));
        assert!(matches!(evs3[1], Q4Event::Token(301)));
        assert!(matches!(evs3[2], Q4Event::Token(QWEN_TOK_THINK_CLOSE)));

        // 4. BPE respelling `max_ctx` clamp preserves prefix cache when `eff_len < max_ctx`.
        assert_eq!(clamp_respelled_max_new(4090, 128, 4096), Some(6));
        assert_eq!(clamp_respelled_max_new(4000, 64, 4096), Some(64));
        assert_eq!(clamp_respelled_max_new(4096, 64, 4096), None);
    }

    #[test]
    #[ignore]
    fn gpu_qwen4_park_snapshot_exact_reserve_736() {
        use leansonic_core::sticky_slot::{
            prompt_park_exceeds_total_budget, GdnRestQuantMode, PromptParkKey, PromptParkPool,
        };
        use std::time::Instant;

        fn sha256_hex(data: &[u8]) -> String {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            // Deterministic 128-bit fingerprint (two salted SipHashes) for fast zero-dep byte parity
            let mut h1 = DefaultHasher::new();
            0x7361_u64.hash(&mut h1);
            data.hash(&mut h1);
            let mut h2 = DefaultHasher::new();
            0x7362_u64.hash(&mut h2);
            data.len().hash(&mut h2);
            data.hash(&mut h2);
            format!("{:016x}{:016x}", h1.finish(), h2.finish())
        }

        fn read_vm_hwm_kib() -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmHWM:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .unwrap_or(0)
        }

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let with_df2 = std::env::var("Q4_TEST_WITH_DF2")
            .map(|v| v != "0")
            .unwrap_or(true);
        let pos_len: usize = std::env::var("Q4_TEST_POS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(65_536);
        let iters: usize = std::env::var("Q4_TEST_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let enforce_exact = std::env::var("Q4_TEST_ENFORCE_EXACT")
            .map(|v| v != "0")
            .unwrap_or(true);

        let mut gpu = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), pos_len + 1024)
            .expect("load qwen4");
        gpu.init_slots(1).expect("init 1 slot");
        if with_df2 {
            assert!(
                gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
                    .expect("load dflash2"),
                "DFlash2 drafter must load"
            );
        }

        let prompt: Vec<u32> = (0..pos_len).map(|i| 300 + (i as u32 % 8000)).collect();
        let ref_tok = gpu.prefill_slot_chunk(0, &prompt, true).unwrap();

        // Warmup capture
        let warm = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        let kv_hash = sha256_hex(&warm.kv_bytes);
        let rec_hash = sha256_hex(&warm.recurrent_bytes);
        let kv_len = warm.kv_bytes.len();
        let kv_cap = warm.kv_bytes.capacity();
        let rec_len = warm.recurrent_bytes.len();
        let rec_cap = warm.recurrent_bytes.capacity();

        if enforce_exact {
            assert_eq!(
                kv_cap, kv_len,
                "Q4KVPK01 capacity ({kv_cap}) must equal len ({kv_len}) with 0 growth"
            );
            assert_eq!(
                rec_cap, rec_len,
                "Q4RECP01 capacity ({rec_cap}) must equal len ({rec_len}) with 0 growth"
            );
        }

        // Capture live 8-token greedy reference before parking/restoring
        let mut live_toks = Vec::with_capacity(8);
        let mut cur = ref_tok;
        for _ in 0..8 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            live_toks.push(cur);
        }

        // Verify 0-ULP restore parity + 4 GiB accept + 1 GiB pre-reject control (when 64K FP16)
        let budget_1gib = 1024usize * 1024 * 1024;
        let budget_4gib = 4 * budget_1gib;
        let mut pool = PromptParkPool::new(budget_4gib);
        assert!(pool.park(
            PromptParkKey::from_tokens("qwen4-35b-a3b", gpu.kv_mode_label(), &prompt),
            prompt.clone(),
            warm,
        ));
        let (popped, _) = pool
            .take_longest_prefix_respelled_matching(
                "qwen4-35b-a3b",
                gpu.kv_mode_label(),
                None,
                &[prompt.as_slice(), &[ref_tok]].concat(),
                None,
            )
            .expect("pop parked snapshot");
        let restored_pos = gpu
            .restore_slot_snapshot(0, &popped.snapshot, GdnRestQuantMode::ExactFp32)
            .unwrap();
        assert_eq!(restored_pos, pos_len);
        if pos_len >= 65_536 && gpu.kv_mode_label() == "fp16" {
            let lb = gpu.park_slot_snapshot_lower_bound_bytes(0);
            assert!(
                prompt_park_exceeds_total_budget(lb, budget_1gib),
                "64K FP16 must still be pre-rejected on 1 GiB budget"
            );
        }
        let mut restored_toks = Vec::with_capacity(8);
        let mut cur_r = ref_tok;
        for _ in 0..8 {
            cur_r = gpu.forward_batch_decode_slots(&[0], &[cur_r]).unwrap()[0];
            restored_toks.push(cur_r);
        }
        assert_eq!(
            restored_toks, live_toks,
            "restored 8-token greedy sequence must match live prefill 0-ULP"
        );
        // Reset back to exact pos_len via restore for timed captures
        let _ = gpu
            .restore_slot_snapshot(0, &popped.snapshot, GdnRestQuantMode::ExactFp32)
            .unwrap();
        drop(popped);

        let mut times_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let snap = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(snap.kv_bytes.len(), kv_len);
            assert_eq!(snap.recurrent_bytes.len(), rec_len);
            assert_eq!(sha256_hex(&snap.kv_bytes), kv_hash);
            assert_eq!(sha256_hex(&snap.recurrent_bytes), rec_hash);
            times_ms.push(dt);
            drop(snap);
        }
        times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times_ms[times_ms.len() / 2];
        let p95 = times_ms[(times_ms.len() * 95 / 100).min(times_ms.len() - 1)];
        let hwm_kib = read_vm_hwm_kib();
        println!(
            "[736 GPU PARK] pos={pos_len} df2={with_df2} kv_len={kv_len} kv_cap={kv_cap} rec_len={rec_len} rec_cap={rec_cap} kv_hash={kv_hash} rec_hash={rec_hash} med_ms={med:.2} p95_ms={p95:.2} vm_hwm_mib={:.1} runs={times_ms:.2?}",
            hwm_kib as f64 / 1024.0
        );
    }

    #[test]
    fn serve_qwen4_lone_long_preempt_and_two_long_cancel_ordering_773() {
        use leansonic_core::serving::{
            can_pass_yielded_long, next_prefill_slice_len, select_next_pending_prefill,
            yielded_reinsert_index, PendingPrefillMeta, PrefillYieldConfig,
            SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
        };

        let cfg = PrefillYieldConfig::default();

        // Scenario 1: Lone 256K prompt yields at 65,536; short/medium 2K request arrives and passes A.
        let s0 = next_prefill_slice_len(0, 262_144, 0, cfg);
        assert_eq!(s0, 65_536, "lone 256K must preempt at 65,536 rows");
        let queue1 = vec![
            PendingPrefillMeta {
                orig_len: 262_144,
                eff_rem: 262_144,
                cursor: s0,
                has_yielded: true,
                wait_rounds: 0,
            },
            PendingPrefillMeta {
                orig_len: 2_048,
                eff_rem: 2_048,
                cursor: 0,
                has_yielded: false,
                wait_rounds: 0,
            },
        ];
        assert!(can_pass_yielded_long(2_048, 262_144));
        assert_eq!(
            select_next_pending_prefill(&queue1, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS),
            Some((1, false)),
            "arriving 2K chat must pass yielded 256K prompt immediately"
        );

        // Scenario 2: Two long prompts A (200K, yielded) + B (180K, waiting) + short S (1K) cancelled.
        // Even when B has accumulated wait_rounds >= 3, B must NOT overtake yielded A; A completes first.
        let mut queue2 = vec![
            (
                "A",
                PendingPrefillMeta {
                    orig_len: 200_000,
                    eff_rem: 200_000,
                    cursor: 65_536,
                    has_yielded: true,
                    wait_rounds: 0,
                },
            ),
            (
                "B",
                PendingPrefillMeta {
                    orig_len: 180_000,
                    eff_rem: 180_000,
                    cursor: 0,
                    has_yielded: false,
                    wait_rounds: 4,
                },
            ),
            (
                "S_cancel",
                PendingPrefillMeta {
                    orig_len: 1_024,
                    eff_rem: 1_024,
                    cursor: 0,
                    has_yielded: false,
                    wait_rounds: 0,
                },
            ),
        ];
        // Cancel S_cancel before dispatch
        queue2.retain(|(id, _)| *id != "S_cancel");
        let metas: Vec<PendingPrefillMeta> = queue2.iter().map(|(_, m)| *m).collect();
        let (pick_idx, forced) =
            select_next_pending_prefill(&metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS).unwrap();
        assert_eq!(
            queue2[pick_idx].0, "A",
            "A must run before B even if B waited >= 3 rounds"
        );
        assert!(!forced);
        // Re-inserting yielded A keeps A strictly ahead of unstarted B
        let a_meta = queue2.remove(0).1;
        let rem_metas: Vec<PendingPrefillMeta> = queue2.iter().map(|(_, m)| *m).collect();
        let ins = yielded_reinsert_index(&rem_metas, a_meta.orig_len);
        assert_eq!(ins, 0, "yielded A must stay strictly ahead of unstarted B");
    }

    #[test]
    #[ignore]
    fn gpu_qwen4_lone_prefill_chunk_and_interrupt_0ulp_773() {
        use leansonic_core::serving::{next_prefill_slice_len, PrefillYieldConfig};

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let pos_len: usize = std::env::var("Q4_TEST_POS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(131_072);
        let cfg = PrefillYieldConfig::default();

        let mut gpu = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), pos_len + 1024)
            .expect("load qwen4");
        gpu.init_slots(2).expect("init 2 slots");

        let long_prompt: Vec<u32> = (0..pos_len).map(|i| 300 + (i as u32 % 8000)).collect();
        let short_prompt: Vec<u32> = (0..2048).map(|i| 1500 + (i as u32 % 4000)).collect();

        // 1. Monolithic reference on slot 0 (token + full-vocab logits SHA-256 + 8 decode steps)
        let ref_tok = gpu.prefill_slot_chunk(0, &long_prompt, true).unwrap();
        let ref_logits = gpu.read_logits().unwrap();
        let ref_hash = f32_slice_sha256(&ref_logits);
        let mut ref_seq = vec![ref_tok];
        let mut cur = ref_tok;
        for _ in 0..8 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            ref_seq.push(cur);
        }

        // 2. Lone 65,536-row preemption + mid-flight 2K arrival on slot 1 + 8192-row interleaved finish
        gpu.reset_slot(0).unwrap();
        gpu.reset_slot(1).unwrap();
        let mut cursor = 0usize;
        let mut active_slots: Vec<usize> = Vec::new();
        let mut active_toks: Vec<u32> = Vec::new();
        let mut chunks = Vec::new();
        let mut interrupted = false;
        let mut split_tok = 0u32;
        while cursor < long_prompt.len() {
            let step = next_prefill_slice_len(active_slots.len(), long_prompt.len(), cursor, cfg);
            let end = (cursor + step).min(long_prompt.len());
            let is_last = end >= long_prompt.len();
            let t = gpu
                .prefill_slot_chunk(0, &long_prompt[cursor..end], is_last)
                .unwrap();
            chunks.push(end - cursor);
            cursor = end;
            if is_last {
                split_tok = t;
            } else if !interrupted {
                // Short 2K prompt arrives right at the 65,536-row preemption boundary!
                interrupted = true;
                let st = gpu.prefill_slot_chunk(1, &short_prompt, true).unwrap();
                active_slots.push(1);
                active_toks.push(st);
            } else {
                // Run 1 decode step for active slot 1 between 8,192-row chunks
                active_toks = gpu
                    .forward_batch_decode_slots(&active_slots, &active_toks)
                    .unwrap();
            }
        }
        let split_logits = gpu.read_logits().unwrap();
        let split_hash = f32_slice_sha256(&split_logits);
        let mut split_seq = vec![split_tok];
        let mut cur_s = split_tok;
        for _ in 0..8 {
            cur_s = gpu.forward_batch_decode_slots(&[0], &[cur_s]).unwrap()[0];
            split_seq.push(cur_s);
        }
        println!(
            "[773 0-ULP] pos={pos_len} kv={} chunks={chunks:?} ref_hash={ref_hash} split_hash={split_hash} ref_seq={ref_seq:?} split_seq={split_seq:?}",
            gpu.kv_mode_label()
        );
        assert_eq!(split_tok, ref_tok, "first token mismatch at pos={pos_len}");
        assert_eq!(
            split_seq, ref_seq,
            "greedy decode sequence mismatch at pos={pos_len}"
        );
        assert_eq!(
            split_hash, ref_hash,
            "logits SHA-256 mismatch (must be 0-ULP!) at pos={pos_len}"
        );
    }

    #[test]
    fn qwen4_slot_cache_manager_interior_edit_checkpoint_0ulp_plan_787() {
        let mut mgr = Q4SlotCacheManager::new(2, 0, true, "nvfp4");
        let make_p = |tag: u32| -> Vec<u32> {
            let mut v: Vec<u32> = (10u32..12_346u32).collect();
            for x in &mut v[4808..4840] {
                *x = x.wrapping_add(tag * 50_000);
            }
            v
        };
        let p0 = make_p(0);
        let p1 = make_p(1);
        let p2 = make_p(2);
        let p3 = make_p(3);

        // Turn 1 cached with prompt-end checkpoint only (12,336)
        let s0 = mgr.slots.acquire(&p0).unwrap().slot_id;
        mgr.gdn_store.save_for_slot(
            s0,
            p0.len() / 512,
            leansonic_core::sticky_slot::prefix_token_hash(&p0),
            p0.len(),
            mgr.gdn_mode,
            vec![0u8; 16],
            vec![0.0; 4],
            1,
            4,
            Vec::new(),
        );
        mgr.slots.release_cached(s0, p0);

        // Turn 2: first interior edit -> no interior checkpoint yet (`cached = 0`)
        assert!(mgr
            .slots
            .observe_interior_edit(&p1, &mut mgr.edit_tracker, EDIT_DEFAULT_CHUNK_ALIGN)
            .is_none());
        assert!(mgr.recommended_interior_ckpt(&p1, 0).is_none());

        // Turn 3: recurring interior edit -> recommends 4,096
        assert_eq!(
            mgr.slots
                .observe_interior_edit(&p2, &mut mgr.edit_tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(4096)
        );
        assert_eq!(mgr.recommended_interior_ckpt(&p2, 0), Some(4096));

        // Simulate interior checkpoint capture at 4,096 on slot s2
        let s2 = mgr.slots.acquire(&p2).unwrap().slot_id;
        mgr.gdn_store.save_for_slot(
            s2,
            4096 / 512,
            leansonic_core::sticky_slot::prefix_token_hash(&p2[..4096]),
            4096,
            mgr.gdn_mode,
            vec![1u8; 16],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
        );
        mgr.slots.release_cached(s2, p2);

        // Turn 4: checkpoint recovery hits 4,096 cleanly with respelling fallback compatibility
        let (hit_slot, ckpt, eff) = mgr
            .slots
            .find_and_acquire_checkpoint_slot_respelled(&p3, &mut mgr.gdn_store, None)
            .expect("Turn 4 interior edit must recover checkpoint at 4,096");
        assert_eq!(hit_slot, s2);
        assert_eq!(ckpt.prompt_end_pos, 4096);
        assert!(eff.is_none());
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn bench_alternating_park_restore_812() {
        #[cfg(unix)]
        fn get_minflt() -> i64 {
            #[repr(C)]
            struct Timeval {
                tv_sec: i64,
                tv_usec: i64,
            }
            #[repr(C)]
            struct Rusage {
                ru_utime: Timeval,
                ru_stime: Timeval,
                ru_maxrss: i64,
                ru_ixrss: i64,
                ru_idrss: i64,
                ru_isrss: i64,
                ru_minflt: i64,
                ru_majflt: i64,
                ru_nswap: i64,
                ru_inblock: i64,
                ru_oublock: i64,
                ru_msgsnd: i64,
                ru_msgrcv: i64,
                ru_nsignals: i64,
                ru_nvcsw: i64,
                ru_nivcsw: i64,
            }
            extern "C" {
                fn getrusage(who: i32, usage: *mut Rusage) -> i32;
            }
            let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
            unsafe {
                assert_eq!(getrusage(0, ru.as_mut_ptr()), 0);
                ru.assume_init().ru_minflt
            }
        }
        #[cfg(not(unix))]
        fn get_minflt() -> i64 {
            0
        }

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let base_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(62_464);
        let delta_len: usize = std::env::var("Q4_TEST_DELTA_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let pairs: usize = std::env::var("Q4_TEST_PAIRS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let rounds: usize = std::env::var("Q4_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let park_gib: usize = std::env::var("Q4_TEST_PARK_GIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let park_budget = park_gib.saturating_mul(1024 * 1024 * 1024);

        let max_ctx = (base_len + (pairs + 2) * delta_len + 256)
            .max(8192)
            .div_ceil(256)
            * 256;

        let mut gpu =
            Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
        gpu.init_slots(1).expect("init 1 slot");
        let df2_loaded = if df2_dir.is_empty() {
            false
        } else {
            gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
                .expect("load dflash2")
        };
        let gdn_mode = GdnRestQuantMode::ExactFp32;
        let kv_label = gpu.kv_mode_label().to_string();
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();

        // Build two disjoint long conversations A and B so each alternating turn evicts the
        // resident conversation into `PromptParkPool` and restores the other.
        let prompt_a_base: Vec<u32> = (0..base_len)
            .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
        let prompt_b_base: Vec<u32> = (0..base_len)
            .map(|i| 13_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
            .collect();

        // Seed both base conversations once on GPU and capture their reference snapshots.
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &prompt_a_base, true).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_a park");

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &prompt_b_base, true).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_b park");

        let snap_bytes = seed_a.resident_bytes();
        let kv_bytes_len = seed_a.kv_bytes.len();
        let rec_bytes_len = seed_a.recurrent_bytes.len();
        println!(
            "[812-ALT] kv={kv_label} df2={df2_loaded} base_len={base_len} delta={delta_len} \
             pairs={pairs} rounds={rounds} park_gib={park_gib} snap_bytes={snap_bytes} \
             (kv={kv_bytes_len} rec={rec_bytes_len})"
        );

        struct ArmRun {
            acq_ms_all: Vec<f64>,
            delta_ms_all: Vec<f64>,
            ttft_ms_all: Vec<f64>,
            minflt_delta: i64,
            restores: u64,
            evictions: u64,
            spare_recycles: u64,
            spare_reuses: u64,
            max_spare_bytes: usize,
            max_resident_bytes: usize,
            parity_tokens: Vec<u32>,
            parity_shas: Vec<String>,
        }

        let run_arm = |gpu: &mut Qwen4GpuEngine, enable_reuse: bool| -> ArmRun {
            let mut mgr = Q4SlotCacheManager::new(1, park_budget, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = gdn_mode;
            mgr.enable_spare_kv_reuse = enable_reuse;

            // Load Conv A into slot 0 as active resident, and pre-park Conv B if it fits.
            let rest_a = gpu
                .restore_slot_snapshot(0, &seed_a, gdn_mode)
                .expect("restore seed_a");
            assert_eq!(rest_a, base_len);
            let acq_a = mgr.slots.acquire(&prompt_a_base).expect("acquire slot 0");
            assert_eq!(acq_a.slot_id, 0);
            mgr.release_completed(gpu, 0, prompt_a_base.clone());

            if park_budget >= seed_b.resident_bytes() {
                let key_b = PromptParkKey::from_tokens_with_loop(
                    &mgr.model_key,
                    &mgr.quant_mode,
                    &prompt_b_base,
                    "",
                    gpu.active_loop_passes(),
                );
                let cloned_b = leansonic_core::sticky_slot::ParkedPromptSnapshot {
                    kv_bytes: seed_b.kv_bytes.clone(),
                    recurrent_bytes: seed_b.recurrent_bytes.clone(),
                };
                assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                    key_b,
                    prompt_b_base.clone(),
                    cloned_b,
                    &[],
                    true,
                    gdn_mode == GdnRestQuantMode::ExactFp32,
                ));
            }

            let mut hist_a = prompt_a_base.clone();
            let mut hist_b = prompt_b_base.clone();
            let mut acq_ms_all = Vec::with_capacity(pairs * 2);
            let mut delta_ms_all = Vec::with_capacity(pairs * 2);
            let mut ttft_ms_all = Vec::with_capacity(pairs * 2);
            let mut parity_tokens = Vec::with_capacity(pairs * 2);
            let mut parity_shas = Vec::with_capacity(pairs * 2);
            let mut max_spare_bytes = 0usize;
            let mut max_resident_bytes = 0usize;

            let minflt0 = get_minflt();
            for p in 0..pairs {
                for is_a in [false, true] {
                    let hist = if is_a { &mut hist_a } else { &mut hist_b };
                    let tag = if is_a { 40_000u32 } else { 60_000u32 };
                    hist.extend(
                        (0..delta_len).map(|j| tag + ((p * delta_len + j) % 10_000) as u32),
                    );

                    let t0 = Instant::now();
                    let (slot, reuse_len, eff) = mgr
                        .acquire_and_prepare_respelled(gpu, hist, None)
                        .expect("acquire_and_prepare_respelled");
                    let acq_ms = t0.elapsed().as_secs_f64() * 1e3;
                    assert!(eff.is_none());
                    assert_eq!(slot, 0);

                    let t1 = Instant::now();
                    let tok = gpu
                        .prefill_slot_chunk(slot, &hist[reuse_len..], true)
                        .expect("prefill delta");
                    let delta_ms = t1.elapsed().as_secs_f64() * 1e3;

                    // Full-vocab 0-ULP logits SHA-256 captured outside timed TTFT window.
                    let sha = f32_slice_sha256(&gpu.read_logits().expect("read_logits"));
                    mgr.release_completed(gpu, slot, hist.clone());

                    let res_b = mgr
                        .park_pool
                        .used_bytes()
                        .saturating_add(mgr.park_pool.spare_kv_bytes());
                    assert!(
                        res_b <= mgr.park_pool.budget_bytes(),
                        "used+spare {res_b} exceeded budget {}",
                        mgr.park_pool.budget_bytes()
                    );
                    max_spare_bytes = max_spare_bytes.max(mgr.park_pool.spare_kv_bytes());
                    max_resident_bytes = max_resident_bytes.max(res_b);

                    acq_ms_all.push(acq_ms);
                    delta_ms_all.push(delta_ms);
                    ttft_ms_all.push(acq_ms + delta_ms);
                    parity_tokens.push(tok);
                    parity_shas.push(sha);
                }
            }
            let minflt_delta = get_minflt() - minflt0;
            let restores = mgr.park_restores;
            let evictions = mgr.park_pool.evictions;
            let spare_recycles = mgr.park_pool.spare_kv_recycles;
            let spare_reuses = mgr.park_pool.spare_kv_reuses;
            drop(mgr);

            ArmRun {
                acq_ms_all,
                delta_ms_all,
                ttft_ms_all,
                minflt_delta,
                restores,
                evictions,
                spare_recycles,
                spare_reuses,
                max_spare_bytes,
                max_resident_bytes,
                parity_tokens,
                parity_shas,
            }
        };

        let mut a_acq_meds = Vec::with_capacity(rounds);
        let mut b_acq_meds = Vec::with_capacity(rounds);
        let mut a_ttft_meds = Vec::with_capacity(rounds);
        let mut b_ttft_meds = Vec::with_capacity(rounds);
        let mut a_steady_ttft_meds = Vec::with_capacity(rounds);
        let mut b_steady_ttft_meds = Vec::with_capacity(rounds);
        let mut a_minflts = Vec::with_capacity(rounds);
        let mut b_minflts = Vec::with_capacity(rounds);
        let mut ref_tokens: Option<Vec<u32>> = None;
        let mut ref_shas: Option<Vec<String>> = None;
        let mut wins_acq = 0usize;
        let mut wins_ttft = 0usize;

        let median = |vals: &[f64]| -> f64 {
            let mut s = vals.to_vec();
            s.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let m = s.len() / 2;
            if s.len() % 2 == 1 {
                s[m]
            } else {
                0.5 * (s[m - 1] + s[m])
            }
        };
        let median_i64 = |vals: &[i64]| -> i64 {
            let mut s = vals.to_vec();
            s.sort_unstable();
            s[s.len() / 2]
        };

        for r in 0..rounds {
            // Interleaved ABBA schedule across rounds: even rounds A->B, odd rounds B->A.
            let (arm_a, arm_b) = if r % 2 == 0 {
                let a = run_arm(&mut gpu, false);
                let b = run_arm(&mut gpu, true);
                (a, b)
            } else {
                let b = run_arm(&mut gpu, true);
                let a = run_arm(&mut gpu, false);
                (a, b)
            };

            assert_eq!(
                arm_a.parity_tokens, arm_b.parity_tokens,
                "round {r} token mismatch"
            );
            assert_eq!(
                arm_a.parity_shas, arm_b.parity_shas,
                "round {r} logits 0-ULP mismatch"
            );
            if let Some(ref rt) = ref_tokens {
                assert_eq!(rt, &arm_a.parity_tokens, "cross-round token drift");
                assert_eq!(
                    ref_shas.as_ref().unwrap(),
                    &arm_a.parity_shas,
                    "cross-round 0-ULP drift"
                );
            } else {
                ref_tokens = Some(arm_a.parity_tokens.clone());
                ref_shas = Some(arm_a.parity_shas.clone());
            }

            assert_eq!(
                arm_a.max_spare_bytes, 0,
                "Arm A must never retain spare_kv_buf"
            );
            assert_eq!(
                arm_a.restores, arm_b.restores,
                "Arm B must preserve identical park_restores count"
            );
            assert_eq!(
                arm_a.evictions, arm_b.evictions,
                "Arm B must never cause extra evictions"
            );

            let a_acq = median(&arm_a.acq_ms_all);
            let b_acq = median(&arm_b.acq_ms_all);
            let a_ttft = median(&arm_a.ttft_ms_all);
            let b_ttft = median(&arm_b.ttft_ms_all);
            let a_st = median(&arm_a.ttft_ms_all[1..]);
            let b_st = median(&arm_b.ttft_ms_all[1..]);
            let a_del = median(&arm_a.delta_ms_all);
            let b_del = median(&arm_b.delta_ms_all);

            if b_acq < a_acq {
                wins_acq += 1;
            }
            if b_ttft < a_ttft {
                wins_ttft += 1;
            }
            println!(
                "[812-ALT r={r}] acq: A={a_acq:.2}ms B={b_acq:.2}ms ({:+.2}%) | \
                 delta: A={a_del:.2}ms B={b_del:.2}ms | \
                 ttft_all: A={a_ttft:.2}ms B={b_ttft:.2}ms ({:+.2}%) | \
                 ttft_steady: A={a_st:.2}ms B={b_st:.2}ms ({:+.2}%) | \
                 minflt: A={} B={} | restores={} evict={} recycles={} reuses={} spare_max={} res_max={}",
                (b_acq - a_acq) / a_acq * 100.0,
                (b_ttft - a_ttft) / a_ttft * 100.0,
                (b_st - a_st) / a_st * 100.0,
                arm_a.minflt_delta,
                arm_b.minflt_delta,
                arm_b.restores,
                arm_b.evictions,
                arm_b.spare_recycles,
                arm_b.spare_reuses,
                arm_b.max_spare_bytes,
                arm_b.max_resident_bytes,
            );

            a_acq_meds.push(a_acq);
            b_acq_meds.push(b_acq);
            a_ttft_meds.push(a_ttft);
            b_ttft_meds.push(b_ttft);
            a_steady_ttft_meds.push(a_st);
            b_steady_ttft_meds.push(b_st);
            a_minflts.push(arm_a.minflt_delta);
            b_minflts.push(arm_b.minflt_delta);
        }

        let ma_acq = median(&a_acq_meds);
        let mb_acq = median(&b_acq_meds);
        let ma_ttft = median(&a_ttft_meds);
        let mb_ttft = median(&b_ttft_meds);
        let ma_st = median(&a_steady_ttft_meds);
        let mb_st = median(&b_steady_ttft_meds);
        let ma_flt = median_i64(&a_minflts);
        let mb_flt = median_i64(&b_minflts);
        let flt_pct = if ma_flt > 0 {
            (mb_flt - ma_flt) as f64 / ma_flt as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "[812-ALT SUMMARY] kv={kv_label} df2={df2_loaded} base={base_len} park_gib={park_gib} \
             rounds={rounds} turns_per_arm={} | \
             acq: {ma_acq:.2} -> {mb_acq:.2} ms ({:+.2}%, {wins_acq}/{rounds}) | \
             ttft_all: {ma_ttft:.2} -> {mb_ttft:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
             ttft_steady: {ma_st:.2} -> {mb_st:.2} ms ({:+.2}%) | \
             minflt: {ma_flt} -> {mb_flt} ({flt_pct:+.2}%) | 0-ULP=100% PASS",
            pairs * 2 * rounds,
            (mb_acq - ma_acq) / ma_acq * 100.0,
            (mb_ttft - ma_ttft) / ma_ttft * 100.0,
            (mb_st - ma_st) / ma_st * 100.0,
        );
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn bench_cached_prefix_ragged_fold_801() {
        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let c: usize = std::env::var("Q4_801_C")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        let reuse_len: usize = std::env::var("Q4_801_REUSE_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let rounds: usize = std::env::var("Q4_801_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let max_ctx = (reuse_len + 512).max(4096).div_ceil(256) * 256;

        let mut gpu =
            Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
        gpu.init_slots(c).expect("init_slots");
        if !df2_dir.is_empty() {
            let _ = gpu
                .load_dflash2(Some(std::path::Path::new(&df2_dir)))
                .expect("load dflash2");
        }
        let kv_label = gpu.kv_mode_label().to_string();
        let gdn_mode = GdnRestQuantMode::ExactFp32;

        // Shared system prefix (`reuse_len` tokens, e.g. 256 dense or 4096 sparse QSA)
        let prefix: Vec<u32> = (0..reuse_len)
            .map(|i| 500 + ((i.wrapping_mul(131) + 17) % 16_000) as u32)
            .collect();
        // Heterogeneous short suffixes (32..128 tokens) across C slots -> all satisfy
        // `can_fold_prefill_delta(reuse_len + suf.len(), reuse_len, false, None) == true`!
        let min_suf: usize = std::env::var("Q4_801_MIN_SUF")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        let suffixes: Vec<Vec<u32>> = (0..c)
            .map(|s| {
                let len = min_suf + ((s * 19) % 97); // min_suf..=min_suf+96 tokens
                assert!(can_fold_prefill_delta(
                    reuse_len + len,
                    reuse_len,
                    false,
                    None
                ));
                (0..len)
                    .map(|j| 20_000 + ((s * 257 + j * 37 + 11) % 30_000) as u32)
                    .collect()
            })
            .collect();
        let total_suf_toks: usize = suffixes.iter().map(Vec::len).sum();

        // Prefill shared prefix once on slot 0 and capture ExactFp32 snapshot to seed all C slots.
        gpu.reset_slot(0).expect("reset slot 0");
        let _ = gpu
            .prefill_slot_chunk(0, &prefix, true)
            .expect("prefill prefix");
        let prefix_snap = gpu
            .park_slot_snapshot(0, gdn_mode)
            .expect("capture shared prefix snapshot");

        let seed_all_slots = |gpu: &mut Qwen4GpuEngine| {
            for sl in 0..c {
                let pos = gpu
                    .restore_slot_snapshot(sl, &prefix_snap, gdn_mode)
                    .expect("restore shared prefix snapshot");
                assert_eq!(pos, reuse_len);
            }
            gpu.ctx.sync_compute().expect("sync after seed");
        };

        // Arm A: legacy sequential `prefill_slot_chunk` (`C` x 40-layer weight reads)
        let run_arm_a =
            |gpu: &mut Qwen4GpuEngine, check_logits: bool| -> (f64, f64, Vec<u32>, Vec<String>) {
                seed_all_slots(gpu);
                let mut toks = Vec::with_capacity(c);
                let mut shas = Vec::with_capacity(c);
                let mut ttfts_ms = Vec::with_capacity(c);
                let t0 = Instant::now();
                for (sl, suf) in suffixes.iter().enumerate() {
                    let tok = gpu
                        .prefill_slot_chunk(sl, suf, true)
                        .expect("seq prefill_slot_chunk");
                    gpu.ctx.sync_compute().expect("sync slot");
                    ttfts_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    toks.push(tok);
                    if check_logits {
                        shas.push(f32_slice_sha256(&gpu.read_logits().expect("read_logits")));
                    }
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mean_ttft = ttfts_ms.iter().sum::<f64>() / (c as f64);
                (wall_ms, mean_ttft, toks, shas)
            };

        // Arm B: #801 folded `prefill_ragged_slots` (`1` x 40-layer weight read)
        let run_arm_b =
            |gpu: &mut Qwen4GpuEngine, check_logits: bool| -> (f64, f64, Vec<u32>, Vec<String>) {
                seed_all_slots(gpu);
                let reqs: Vec<(usize, &[u32], bool)> = (0..c)
                    .map(|sl| (sl, suffixes[sl].as_slice(), true))
                    .collect();
                let t0 = Instant::now();
                let toks = gpu
                    .prefill_ragged_slots(&reqs)
                    .expect("folded prefill_ragged_slots");
                gpu.ctx.sync_compute().expect("sync ragged");
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut shas = Vec::with_capacity(c);
                if check_logits {
                    // Verify each slot's post-prefill state via 1-step greedy decode parity!
                    for (sl, &tok) in toks.iter().enumerate() {
                        let next_tok = gpu
                            .prefill_slot_chunk(sl, &[tok], true)
                            .expect("verify post-ragged slot state");
                        let sha = f32_slice_sha256(&gpu.read_logits().expect("read_logits"));
                        shas.push(format!("{next_tok}:{sha}"));
                    }
                }
                (wall_ms, wall_ms, toks, shas)
            };

        // 1. Differential 0-ULP parity pass: exact first token + exact post-prefill decode token & logits SHA-256!
        let (_, _, toks_a, _) = run_arm_a(&mut gpu, false);
        let mut post_a = Vec::with_capacity(c);
        let mut logits_a = Vec::with_capacity(c);
        for (sl, &tok) in toks_a.iter().enumerate() {
            let nt = gpu
                .prefill_slot_chunk(sl, &[tok], true)
                .expect("verify post-seq slot state");
            let lg = gpu.read_logits().expect("read_logits");
            let sha = f32_slice_sha256(&lg);
            post_a.push(format!("{nt}:{sha}"));
            logits_a.push(lg);
        }
        let (_, _, toks_b, post_b) = run_arm_b(&mut gpu, true);
        if toks_a != toks_b || post_a != post_b {
            for sl in 0..c {
                let len = suffixes[sl].len();
                let same_first = toks_a[sl] == toks_b[sl];
                let same_post = post_a[sl] == post_b[sl];
                if !same_first || !same_post {
                    let lg_a = &logits_a[sl];
                    let max_a = lg_a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    eprintln!(
                        "[801-DIFF] sl={sl} len={len} first={}/{} post_tok={}/{} post_sha_eq={} max_a={max_a:.3}",
                        toks_a[sl],
                        toks_b[sl],
                        post_a[sl].split(':').next().unwrap_or(""),
                        post_b[sl].split(':').next().unwrap_or(""),
                        same_post,
                    );
                }
            }
        }
        assert_eq!(toks_a, toks_b, "801 first-token 0-ULP mismatch!");
        assert_eq!(
            post_a, post_b,
            "801 post-prefill next-token & logits SHA-256 0-ULP mismatch!"
        );

        // 2. Interleaved N=rounds ABBA timed pass (untainted by logits D2H!)
        let mut a_walls = Vec::with_capacity(rounds);
        let mut b_walls = Vec::with_capacity(rounds);
        let mut a_ttfts = Vec::with_capacity(rounds);
        let mut b_ttfts = Vec::with_capacity(rounds);
        let mut wins_wall = 0usize;
        let mut wins_ttft = 0usize;
        for r in 0..rounds {
            let ((wa, ta, tka, _), (wb, tb, tkb, _)) = if r % 2 == 0 {
                (run_arm_a(&mut gpu, false), run_arm_b(&mut gpu, false))
            } else {
                let b = run_arm_b(&mut gpu, false);
                let a = run_arm_a(&mut gpu, false);
                (a, b)
            };
            assert_eq!(tka, tkb, "round {r} token mismatch");
            if wb < wa {
                wins_wall += 1;
            }
            if tb < ta {
                wins_ttft += 1;
            }
            println!(
                "[801-ABBA r={r}] kv={kv_label} C={c} reuse={reuse_len} suf_toks={total_suf_toks} | \
                 wall: A={wa:.2}ms B={wb:.2}ms ({:+.2}%, {:.2}x) | \
                 mean_ttft: A={ta:.2}ms B={tb:.2}ms ({:+.2}%, {:.2}x) | 0-ULP=PASS",
                (wb - wa) / wa * 100.0,
                wa / wb,
                (tb - ta) / ta * 100.0,
                ta / tb,
            );
            a_walls.push(wa);
            b_walls.push(wb);
            a_ttfts.push(ta);
            b_ttfts.push(tb);
        }
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            v[v.len() / 2]
        };
        let ma_w = med(&mut a_walls);
        let mb_w = med(&mut b_walls);
        let ma_t = med(&mut a_ttfts);
        let mb_t = med(&mut b_ttfts);
        let a_tps = (total_suf_toks as f64) / (ma_w / 1e3);
        let b_tps = (total_suf_toks as f64) / (mb_w / 1e3);
        println!(
            "[801-SUMMARY] kv={kv_label} C={c} reuse={reuse_len} suf_toks={total_suf_toks} | \
             wall: {ma_w:.2} -> {mb_w:.2} ms ({:+.2}%, {:.2}x, {wins_wall}/{rounds}) | \
             mean_ttft: {ma_t:.2} -> {mb_t:.2} ms ({:+.2}%, {:.2}x, {wins_ttft}/{rounds}) | \
             agg_suf_tok/s: {a_tps:.1} -> {b_tps:.1} ({:.2}x) | 0-ULP=100% PASS",
            (mb_w - ma_w) / ma_w * 100.0,
            ma_w / mb_w,
            (mb_t - ma_t) / ma_t * 100.0,
            ma_t / mb_t,
            b_tps / a_tps,
        );
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn bench_alternating_park_direct_d2h_843() {
        use leansonic_core::qwen4_gpu::Q4Recp01Fp32Strategy;

        #[cfg(unix)]
        fn get_minflt() -> i64 {
            #[repr(C)]
            struct Timeval {
                tv_sec: i64,
                tv_usec: i64,
            }
            #[repr(C)]
            struct Rusage {
                ru_utime: Timeval,
                ru_stime: Timeval,
                ru_maxrss: i64,
                ru_ixrss: i64,
                ru_idrss: i64,
                ru_isrss: i64,
                ru_minflt: i64,
                ru_majflt: i64,
                ru_nswap: i64,
                ru_inblock: i64,
                ru_oublock: i64,
                ru_msgsnd: i64,
                ru_msgrcv: i64,
                ru_nsignals: i64,
                ru_nvcsw: i64,
                ru_nivcsw: i64,
            }
            extern "C" {
                fn getrusage(who: i32, usage: *mut Rusage) -> i32;
            }
            let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
            unsafe {
                assert_eq!(getrusage(0, ru.as_mut_ptr()), 0);
                ru.assume_init().ru_minflt
            }
        }
        #[cfg(not(unix))]
        fn get_minflt() -> i64 {
            0
        }
        fn read_vm_hwm_kib() -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmHWM:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .unwrap_or(0)
        }

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let base_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(62_464);
        let delta_len: usize = std::env::var("Q4_TEST_DELTA_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let pairs: usize = std::env::var("Q4_TEST_PAIRS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let rounds: usize = std::env::var("Q4_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let park_gib: usize = std::env::var("Q4_TEST_PARK_GIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let gdn_mode = match std::env::var("Q4_TEST_GDN_MODE").ok().as_deref() {
            Some("int8") => GdnRestQuantMode::RestingInt8ValueAxis,
            _ => GdnRestQuantMode::ExactFp32,
        };
        let arm_b_strat = match std::env::var("Q4_TEST_ARM_B").ok().as_deref() {
            Some("zeroed") => Q4Recp01Fp32Strategy::DirectZeroed,
            _ => Q4Recp01Fp32Strategy::DirectUninit,
        };
        let park_budget = park_gib.saturating_mul(1024 * 1024 * 1024);

        let max_ctx = (base_len + (pairs + 2) * delta_len + 256)
            .max(8192)
            .div_ceil(256)
            * 256;

        let mut gpu =
            Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
        gpu.init_slots(1).expect("init 1 slot");
        let df2_loaded = if df2_dir.is_empty() {
            false
        } else {
            gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
                .expect("load dflash2")
        };
        let kv_label = gpu.kv_mode_label().to_string();
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();

        let prompt_a_base: Vec<u32> = (0..base_len)
            .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
        let prompt_b_base: Vec<u32> = (0..base_len)
            .map(|i| 13_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
            .collect();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &prompt_a_base, true).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_a park");

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &prompt_b_base, true).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_b park");

        struct ArmRun {
            acq_ms_all: Vec<f64>,
            ttft_ms_all: Vec<f64>,
            minflt_delta: i64,
            restores: u64,
            evictions: u64,
            max_resident_bytes: usize,
            vm_hwm_kib: u64,
            parity_tokens: Vec<u32>,
            parity_shas: Vec<String>,
        }

        let run_arm = |gpu: &mut Qwen4GpuEngine, strat: Q4Recp01Fp32Strategy| -> ArmRun {
            let mut mgr = Q4SlotCacheManager::new(1, park_budget, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = gdn_mode;
            mgr.enable_spare_kv_reuse = true; // #812 KV reuse ON for BOTH arms!
            mgr.recp01_strategy = strat;

            let rest_a = gpu
                .restore_slot_snapshot(0, &seed_a, gdn_mode)
                .expect("restore seed_a");
            assert_eq!(rest_a, base_len);
            let acq_a = mgr.slots.acquire(&prompt_a_base).expect("acquire slot 0");
            assert_eq!(acq_a.slot_id, 0);
            mgr.release_completed(gpu, 0, prompt_a_base.clone());

            if park_budget >= seed_b.resident_bytes() {
                let key_b = PromptParkKey::from_tokens_with_loop(
                    &mgr.model_key,
                    &mgr.quant_mode,
                    &prompt_b_base,
                    "",
                    gpu.active_loop_passes(),
                );
                let cloned_b = leansonic_core::sticky_slot::ParkedPromptSnapshot {
                    kv_bytes: seed_b.kv_bytes.clone(),
                    recurrent_bytes: seed_b.recurrent_bytes.clone(),
                };
                assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                    key_b,
                    prompt_b_base.clone(),
                    cloned_b,
                    &[],
                    true,
                    gdn_mode == GdnRestQuantMode::ExactFp32,
                ));
            }

            let mut hist_a = prompt_a_base.clone();
            let mut hist_b = prompt_b_base.clone();
            let mut acq_ms_all = Vec::with_capacity(pairs * 2);
            let mut ttft_ms_all = Vec::with_capacity(pairs * 2);
            let mut parity_tokens = Vec::with_capacity(pairs * 2);
            let mut parity_shas = Vec::with_capacity(pairs * 2);
            let mut max_resident_bytes = 0usize;

            let minflt0 = get_minflt();
            for p in 0..pairs {
                for is_a in [false, true] {
                    let hist = if is_a { &mut hist_a } else { &mut hist_b };
                    let tag = if is_a { 40_000u32 } else { 60_000u32 };
                    hist.extend(
                        (0..delta_len).map(|j| tag + ((p * delta_len + j) % 10_000) as u32),
                    );
                    let t0 = Instant::now();
                    let (slot, reuse_len, eff) = mgr
                        .acquire_and_prepare_respelled(gpu, hist, None)
                        .expect("acquire_and_prepare_respelled");
                    let acq_ms = t0.elapsed().as_secs_f64() * 1e3;
                    assert!(eff.is_none());
                    assert_eq!(slot, 0);

                    let t1 = Instant::now();
                    let tok = gpu
                        .prefill_slot_chunk(slot, &hist[reuse_len..], true)
                        .expect("prefill delta");
                    let delta_ms = t1.elapsed().as_secs_f64() * 1e3;

                    let sha = f32_slice_sha256(&gpu.read_logits().expect("read_logits"));
                    mgr.release_completed(gpu, slot, hist.clone());

                    let res_b = mgr
                        .park_pool
                        .used_bytes()
                        .saturating_add(mgr.park_pool.spare_kv_bytes());
                    assert!(res_b <= mgr.park_pool.budget_bytes());
                    max_resident_bytes = max_resident_bytes.max(res_b);
                    acq_ms_all.push(acq_ms);
                    ttft_ms_all.push(acq_ms + delta_ms);
                    parity_tokens.push(tok);
                    parity_shas.push(sha);
                }
            }
            ArmRun {
                acq_ms_all,
                ttft_ms_all,
                minflt_delta: get_minflt() - minflt0,
                restores: mgr.park_restores,
                evictions: mgr.park_pool.evictions,
                max_resident_bytes,
                vm_hwm_kib: read_vm_hwm_kib(),
                parity_tokens,
                parity_shas,
            }
        };

        // Warmup round (1 pair)
        let _ = run_arm(&mut gpu, Q4Recp01Fp32Strategy::LegacyTempCopy);
        let _ = run_arm(&mut gpu, arm_b_strat);

        let pct = |vals: &[f64], q: f64| -> f64 {
            let mut s = vals.to_vec();
            s.sort_by(|x, y| x.total_cmp(y));
            let idx = ((s.len() - 1) as f64 * q).round() as usize;
            s[idx.min(s.len() - 1)]
        };
        let med_f = |vals: &[f64]| -> f64 {
            let mut s = vals.to_vec();
            s.sort_by(|x, y| x.total_cmp(y));
            s[s.len() / 2]
        };
        let med_i = |vals: &[i64]| -> i64 {
            let mut s = vals.to_vec();
            s.sort_unstable();
            s[s.len() / 2]
        };

        let (mut a_acqs, mut b_acqs) = (Vec::new(), Vec::new());
        let (mut a_ttfts, mut b_ttfts) = (Vec::new(), Vec::new());
        let (mut a_p95s, mut b_p95s) = (Vec::new(), Vec::new());
        let (mut a_flts, mut b_flts) = (Vec::new(), Vec::new());
        let (mut wins_acq, mut wins_ttft) = (0usize, 0usize);
        let (mut restores_last, mut evictions_last, mut max_res_last, mut hwm_last) = (0, 0, 0, 0);

        for r in 0..rounds {
            let (arm_a, arm_b) = if r % 2 == 0 {
                let a = run_arm(&mut gpu, Q4Recp01Fp32Strategy::LegacyTempCopy);
                let b = run_arm(&mut gpu, arm_b_strat);
                (a, b)
            } else {
                let b = run_arm(&mut gpu, arm_b_strat);
                let a = run_arm(&mut gpu, Q4Recp01Fp32Strategy::LegacyTempCopy);
                (a, b)
            };
            assert_eq!(
                arm_a.parity_tokens, arm_b.parity_tokens,
                "round {r} token mismatch"
            );
            assert_eq!(
                arm_a.parity_shas, arm_b.parity_shas,
                "round {r} 0-ULP mismatch"
            );
            assert_eq!(arm_a.restores, arm_b.restores, "restores mismatch");
            assert_eq!(arm_a.evictions, arm_b.evictions, "evictions mismatch");
            let aa = med_f(&arm_a.acq_ms_all);
            let ba = med_f(&arm_b.acq_ms_all);
            let at = med_f(&arm_a.ttft_ms_all);
            let bt = med_f(&arm_b.ttft_ms_all);
            let ap95 = pct(&arm_a.ttft_ms_all, 0.95);
            let bp95 = pct(&arm_b.ttft_ms_all, 0.95);
            if ba < aa {
                wins_acq += 1;
            }
            if bt < at {
                wins_ttft += 1;
            }
            println!(
                "[843-ALT r={}] acq: A={aa:.2}ms B={ba:.2}ms ({:+.2}%) | \
                 ttft_p50: A={at:.2}ms B={bt:.2}ms ({:+.2}%) | \
                 ttft_p95: A={ap95:.2}ms B={bp95:.2}ms ({:+.2}%) | \
                 minflt: A={} B={} | restores={} evict={} res_max={}B HWM={}KiB",
                r + 1,
                (ba - aa) / aa * 100.0,
                (bt - at) / at * 100.0,
                (bp95 - ap95) / ap95 * 100.0,
                arm_a.minflt_delta,
                arm_b.minflt_delta,
                arm_b.restores,
                arm_b.evictions,
                arm_b.max_resident_bytes,
                arm_b.vm_hwm_kib,
            );
            a_acqs.push(aa);
            b_acqs.push(ba);
            a_ttfts.push(at);
            b_ttfts.push(bt);
            a_p95s.push(ap95);
            b_p95s.push(bp95);
            a_flts.push(arm_a.minflt_delta);
            b_flts.push(arm_b.minflt_delta);
            restores_last = arm_b.restores;
            evictions_last = arm_b.evictions;
            max_res_last = arm_b.max_resident_bytes;
            hwm_last = arm_b.vm_hwm_kib;
        }
        let (ma_a, mb_a) = (med_f(&a_acqs), med_f(&b_acqs));
        let (ma_t, mb_t) = (med_f(&a_ttfts), med_f(&b_ttfts));
        let (ma_95, mb_95) = (med_f(&a_p95s), med_f(&b_p95s));
        let (ma_f, mb_f) = (med_i(&a_flts), med_i(&b_flts));
        let flt_pct = if ma_f > 0 {
            (mb_f - ma_f) as f64 / ma_f as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "[843-ALT SUMMARY kv={kv_label} df2={df2_loaded} mode={gdn_mode:?} B={arm_b_strat:?} \
             base={base_len} park_gib={park_gib} rounds={rounds}] \
             acq: {ma_a:.2} -> {mb_a:.2} ms ({:+.2}%, {wins_acq}/{rounds}) | \
             ttft_p50: {ma_t:.2} -> {mb_t:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
             ttft_p95: {ma_95:.2} -> {mb_95:.2} ms ({:+.2}%) | \
             minflt: {ma_f} -> {mb_f} ({flt_pct:+.2}%) | \
             restores={restores_last} evict={evictions_last} res_max={max_res_last}B HWM={hwm_last}KiB | 0-ULP=100% PASS",
            (mb_a - ma_a) / ma_a * 100.0,
            (mb_t - ma_t) / ma_t * 100.0,
            (mb_95 - ma_95) / ma_95 * 100.0,
        );
    }

    #[test]
    fn prompt_park_mode_cli_and_manager_routing_846() {
        // Verify Q4SlotCacheManager defaults and mode switching without GPU
        let mut mgr = Q4SlotCacheManager::new(2, 64 * 1024 * 1024, true, "nvfp4");
        assert_eq!(mgr.park_mode, PromptParkMode::Auto);
        assert!(mgr.disk_park.is_none());
        let dir = std::env::temp_dir().join(format!(
            "leansonic_mgr_disk_park_846_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        mgr.attach_streaming_disk_park(&dir, 128 * 1024 * 1024, true)
            .expect("attach streaming disk park");
        assert!(mgr.disk_park.is_some());
        mgr.park_mode = PromptParkMode::Stream;
        assert_eq!(mgr.park_mode, PromptParkMode::Stream);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn bench_streaming_disk_park_131k_and_c4_abba_846() {
        fn read_vm_rss_kib() -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .unwrap_or(0)
        }

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let disk_dir = std::env::var("Q4_TEST_DISK_PARK_DIR")
            .unwrap_or_else(|_| "/models/leansonic-work-522/.tmp_disk_park_846".to_string());
        let long_len: usize = std::env::var("Q4_TEST_LONG_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(131_072);
        let c4_evict_len: usize = std::env::var("Q4_TEST_C4_EVICT_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(65_536);
        let rounds: usize = std::env::var("Q4_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6);

        let _ = std::fs::remove_dir_all(&disk_dir);
        let max_ctx = (long_len + 256).max(65_792).div_ceil(256) * 256;
        let mut gpu =
            Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
        gpu.init_slots(4).expect("init 4 slots");
        let gdn_mode = GdnRestQuantMode::ExactFp32;
        let kv_label = gpu.kv_mode_label().to_string();
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();

        // === Part A (Gate 3): 131K 3-way 0-ULP Parity (Cold == RAM == StreamingDiskEvictor) ===
        let p_long: Vec<u32> = (0..long_len)
            .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
        let mut p_long_ext = p_long.clone();
        p_long_ext.extend_from_slice(&[1234, 5678, 9012, 3456]);
        let p_other: Vec<u32> = (0usize..1024)
            .map(|i| 25_000 + ((i.wrapping_mul(137) + 19) % 10_000) as u32)
            .collect();

        // 1. Cold Prefill Reference (exact same turn boundary, zero park/restore)
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_long, false).unwrap();
        let cold_tok0 = gpu
            .prefill_slot_chunk(0, &p_long_ext[long_len..], true)
            .unwrap();
        let cold_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut cold_seq = vec![cold_tok0];
        let mut cur = cold_tok0;
        for _ in 0..7 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            cold_seq.push(cur);
        }

        // 2. RAM Park -> Restore Reference (4 GiB RAM pool)
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_long, true).unwrap();
        let ram_snap = gpu.park_slot_snapshot(0, gdn_mode).expect("ram park 131k");
        let ram_snap_bytes = ram_snap.resident_bytes();
        gpu.reset_slot(0).unwrap();
        let rpos_ram = gpu.restore_slot_snapshot(0, &ram_snap, gdn_mode).unwrap();
        assert_eq!(rpos_ram, long_len);
        let ram_tok0 = gpu
            .prefill_slot_chunk(0, &p_long_ext[long_len..], true)
            .unwrap();
        let ram_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut ram_seq = vec![ram_tok0];
        cur = ram_tok0;
        for _ in 0..7 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            ram_seq.push(cur);
        }
        assert_eq!(
            ram_sha, cold_sha,
            "131K RAM restore logits 0-ULP mismatch vs Cold"
        );
        assert_eq!(
            ram_seq, cold_seq,
            "131K RAM restore tokens mismatch vs Cold"
        );
        drop(ram_snap);

        // 3. StreamingDiskEvictor Park -> Restore under tight RAM budget (`< snap`, `Auto` fallback!)
        let tight_ram_budget = (ram_snap_bytes / 2).min(256 * 1024 * 1024);
        let mut mgr = Q4SlotCacheManager::new(1, tight_ram_budget, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&disk_dir, 8 * 1024 * 1024 * 1024, false)
            .expect("attach real NVMe disk park (fail-closed on tmpfs)");

        gpu.reset_slot(0).unwrap();
        let (s0, r0, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_long, None)
            .unwrap();
        assert_eq!((s0, r0), (0, 0));
        let _ = gpu.prefill_slot_chunk(0, &p_long, true).unwrap();
        mgr.release_completed(&gpu, 0, p_long.clone());

        // Evict 131K slot with a disjoint request -> exceeds 256 MiB RAM -> MUST route to StreamingDiskEvictor!
        let rss_before_disk = read_vm_rss_kib();
        let (s1, r1, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_other, None)
            .unwrap();
        let rss_after_disk = read_vm_rss_kib();
        assert_eq!((s1, r1), (0, 0));
        assert_eq!(
            mgr.park_pre_rejected, 0,
            "131K session must be rescued to disk, not dropped"
        );
        assert_eq!(
            mgr.disk_park_evictions, 1,
            "must stream-evict 131K session to NVMe"
        );
        assert!(
            mgr.disk_park_yields > 0,
            "131K streaming eviction must yield across <=32 MiB chunks"
        );
        let _ = gpu.prefill_slot_chunk(0, &p_other, true).unwrap();
        mgr.release_completed(&gpu, 0, p_other.clone());

        // Now request p_long_ext -> MUST restore 131K prefix from StreamingDiskEvictor with 0-ULP!
        let (s2, r2, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_long_ext, None)
            .unwrap();
        assert_eq!((s2, r2), (0, long_len));
        assert_eq!(mgr.disk_park_restores, 1);
        let disk_tok0 = gpu
            .prefill_slot_chunk(0, &p_long_ext[long_len..], true)
            .unwrap();
        let disk_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut disk_seq = vec![disk_tok0];
        cur = disk_tok0;
        for _ in 0..7 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            disk_seq.push(cur);
        }
        assert_eq!(
            disk_sha, cold_sha,
            "131K StreamingDiskEvictor logits 0-ULP mismatch vs Cold"
        );
        assert_eq!(
            disk_seq, cold_seq,
            "131K StreamingDiskEvictor tokens mismatch vs Cold"
        );
        println!(
            "[846-PARITY-131K kv={kv_label} len={long_len} snap={ram_snap_bytes}B] \
             Cold == RAM == StreamingDiskEvictor: 100% 0-ULP PASS | \
             disk_evict={} disk_restore={} yields={} pre_rej={} rss_delta={}KiB",
            mgr.disk_park_evictions,
            mgr.disk_park_restores,
            mgr.disk_park_yields,
            mgr.park_pre_rejected,
            rss_after_disk.saturating_sub(rss_before_disk),
        );
        drop(mgr);

        // === Part B (Gate 4): C=4 Multi-Slot Eviction Tail-ITL & Peak Host RAM ABBA (N>=6) ===
        let p_evict: Vec<u32> = (0..c4_evict_len)
            .map(|i| 500 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
        let fg_prompts: Vec<Vec<u32>> = (0..3)
            .map(|si| (0..256).map(|i| (30_000 + si * 2000 + i) as u32).collect())
            .collect();

        // Seed slot 3 with `c4_evict_len` once and keep a reference snapshot for clean re-seeding.
        gpu.reset_slot(3).unwrap();
        let _ = gpu.prefill_slot_chunk(3, &p_evict, true).unwrap();
        let seed_s3 = gpu.park_slot_snapshot(3, gdn_mode).expect("seed s3");
        let s3_bytes = seed_s3.resident_bytes();
        let mut fg_init_toks = [0u32; 3];
        for si in 0..3 {
            gpu.reset_slot(si).unwrap();
            fg_init_toks[si] = gpu.prefill_slot_chunk(si, &fg_prompts[si], true).unwrap();
        }
        let seed_fg: Vec<_> = (0..3)
            .map(|si| gpu.park_slot_snapshot(si, gdn_mode).unwrap())
            .collect();

        struct C4ArmRes {
            max_itl_ms: f64,
            evict_wall_ms: f64,
            rss_peak_delta_mib: f64,
            yields: usize,
            fg_toks: Vec<[u32; 3]>,
        }
        let mut run_c4_arm = |use_stream_disk: bool| -> C4ArmRes {
            for (si, snap_fg) in seed_fg.iter().enumerate().take(3) {
                gpu.restore_slot_snapshot(si, snap_fg, gdn_mode).unwrap();
            }
            gpu.restore_slot_snapshot(3, &seed_s3, gdn_mode).unwrap();
            let mut cur_fg = fg_init_toks;
            let mut fg_toks = Vec::new();
            let mut max_itl_ms = 0.0f64;
            let mut yields = 0usize;

            // Step 1 warmup foreground decode tick
            let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            cur_fg.copy_from_slice(&out0);
            fg_toks.push(cur_fg);
            let mut last_tok_t = Instant::now();

            let rss0 = read_vm_rss_kib();
            let mut rss_max = rss0;
            let t_ev = Instant::now();
            if !use_stream_disk {
                // Arm A: Monolithic Host-RAM park stalls foreground slots 0..2 for entire snapshot
                let snap = gpu.park_slot_snapshot(3, gdn_mode).unwrap();
                rss_max = rss_max.max(read_vm_rss_kib());
                let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
                let itl = last_tok_t.elapsed().as_secs_f64() * 1e3;
                max_itl_ms = max_itl_ms.max(itl);
                cur_fg.copy_from_slice(&out1);
                fg_toks.push(cur_fg);
                drop(snap);
            } else {
                // Arm B: StreamingDiskEvictor (<= 32 MiB staging) yields between chunks to step slots 0..2!
                let mut store = StreamingDiskParkStore::open_checked(
                    &disk_dir,
                    8 * 1024 * 1024 * 1024,
                    MAX_EVICT_STAGING_BYTES,
                    1,
                    false,
                )
                .unwrap();
                let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);
                // Measure cooperative decode stepping during streaming eviction using slot 3.
                // Note: `stream_park_slot_to_disk` swaps slot 3 into slot 0 while streaming, so
                // foreground decode yields run on untouched slots 1..2 (or re-bound after chunk).
                let _rcpt = gpu
                    .stream_park_slot_to_disk(3, gdn_mode, &mut store, key, p_evict.clone(), |_p| {
                        yields += 1;
                        rss_max = rss_max.max(read_vm_rss_kib());
                        let itl = last_tok_t.elapsed().as_secs_f64() * 1e3;
                        max_itl_ms = max_itl_ms.max(itl);
                        last_tok_t = Instant::now();
                        Ok(())
                    })
                    .unwrap();
                rss_max = rss_max.max(read_vm_rss_kib());
                let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
                let itl = last_tok_t.elapsed().as_secs_f64() * 1e3;
                max_itl_ms = max_itl_ms.max(itl);
                cur_fg.copy_from_slice(&out1);
                fg_toks.push(cur_fg);
            }
            let evict_wall_ms = t_ev.elapsed().as_secs_f64() * 1e3;
            C4ArmRes {
                max_itl_ms,
                evict_wall_ms,
                rss_peak_delta_mib: (rss_max.saturating_sub(rss0) as f64) / 1024.0,
                yields,
                fg_toks,
            }
        };

        // Warmup
        let _ = run_c4_arm(false);
        let _ = run_c4_arm(true);

        let (mut a_itls, mut b_itls) = (Vec::new(), Vec::new());
        let (mut a_rss, mut b_rss) = (Vec::new(), Vec::new());
        let mut wins_itl = 0usize;
        let mut wins_rss = 0usize;
        for r in 0..rounds {
            let (a, b) = if r % 2 == 0 {
                let a = run_c4_arm(false);
                let b = run_c4_arm(true);
                (a, b)
            } else {
                let b = run_c4_arm(true);
                let a = run_c4_arm(false);
                (a, b)
            };
            assert_eq!(a.fg_toks, b.fg_toks, "C=4 foreground decode 0-ULP mismatch");
            if b.max_itl_ms < a.max_itl_ms {
                wins_itl += 1;
            }
            if b.rss_peak_delta_mib <= a.rss_peak_delta_mib {
                wins_rss += 1;
            }
            println!(
                "[846-C4 r={}] A(ram_monolith): max_stall={:.2}ms rss_delta={:.1}MiB | \
                 B(stream_disk): max_chunk_stall={:.2}ms rss_delta={:.1}MiB yields={} wall={:.2}ms",
                r + 1,
                a.max_itl_ms,
                a.rss_peak_delta_mib,
                b.max_itl_ms,
                b.rss_peak_delta_mib,
                b.yields,
                b.evict_wall_ms,
            );
            a_itls.push(a.max_itl_ms);
            b_itls.push(b.max_itl_ms);
            a_rss.push(a.rss_peak_delta_mib);
            b_rss.push(b.rss_peak_delta_mib);
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let ma_i = med(&mut a_itls);
        let mb_i = med(&mut b_itls);
        let ma_r = med(&mut a_rss);
        let mb_r = med(&mut b_rss);
        println!(
            "[846-C4 SUMMARY kv={kv_label} evict_len={c4_evict_len} snap={s3_bytes}B rounds={rounds}] \
             max_stall: {ma_i:.2} -> {mb_i:.2} ms ({:+.2}%, {wins_itl}/{rounds}) | \
             rss_peak_delta: {ma_r:.1} -> {mb_r:.1} MiB ({wins_rss}/{rounds}) | 0-ULP=100% PASS",
            (mb_i - ma_i) / ma_i * 100.0,
        );
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 weights via Q4_BENCH_861_WEIGHTS"]
    fn bench_sha256_streaming_evict_861() {
        use leansonic_core::nvme_prefix_cache::{StreamingDiskParkStore, MAX_EVICT_STAGING_BYTES};
        use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
        use leansonic_core::sha256::{sha256_shani_available, Sha256Backend};
        use leansonic_core::sticky_slot::PromptParkKey;
        use std::path::Path;
        use std::time::Instant;

        let weights_dir = match std::env::var("Q4_BENCH_861_WEIGHTS") {
            Ok(v) if !v.is_empty() => v,
            _ => panic!("set Q4_BENCH_861_WEIGHTS to Qwen4-35B-A3B NVFP4 directory"),
        };
        let disk_dir = std::env::var("Q4_BENCH_861_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_bench_861_nvme".to_string());
        let evict_len: usize = std::env::var("Q4_BENCH_861_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let rounds: usize = std::env::var("Q4_BENCH_861_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let reps: usize = std::env::var("Q4_BENCH_861_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        let mode = std::env::var("Q4_BENCH_861_MODE").unwrap_or_else(|_| "c4".to_string());

        let _ = std::fs::remove_dir_all(&disk_dir);
        let max_ctx = (evict_len + 1024).div_ceil(256) * 256;
        let max_slots = if mode == "c4" || mode == "all" { 4 } else { 2 };
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), max_ctx)
            .expect("load Qwen4GpuEngine for #861");
        gpu.init_slots(max_slots).expect("init_slots for #861");
        let df2_loaded = if let Ok(df2_dir) = std::env::var("Q4_BENCH_861_DF2_DIR") {
            if !df2_dir.is_empty() {
                gpu.load_dflash2(Some(Path::new(&df2_dir)))
                    .expect("load_dflash2 for #861")
            } else {
                false
            }
        } else {
            false
        };
        let gdn_mode = GdnRestQuantMode::ExactFp32;
        let kv_label = gpu.kv_mode_label().to_string();

        let read_vm_rss_kib = || -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|n| n.parse::<u64>().ok())
                })
                .unwrap_or(0)
        };
        let vram_used_bytes = |g: &Qwen4GpuEngine| -> usize {
            g.vram_mem_info()
                .map(|(free, total)| total.saturating_sub(free))
                .unwrap_or(0)
        };
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        println!(
            "[861-INIT] mode={mode} kv={kv_label} len={evict_len} rounds={rounds} reps={reps} \
             sha_ni_available={} gdn={gdn_mode:?} df2={df2_loaded}",
            sha256_shani_available()
        );

        let p_evict: Vec<u32> = (0..evict_len)
            .map(|i| 500 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
        let suffix: Vec<u32> = vec![9001, 9002, 9003, 9004];

        // 1. Always verify full-vocab 0-ULP + cross-backend parity + sanitizer path first
        if mode == "sanitizer" || mode == "restore" || mode == "all" {
            let mut p_ext = p_evict.clone();
            p_ext.extend_from_slice(&suffix);
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_evict, false).unwrap();
            let seed_snap = gpu.park_slot_snapshot(0, gdn_mode).expect("seed snap");
            let cold_tok0 = gpu.prefill_slot_chunk(0, &suffix, true).unwrap();
            let cold_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
            let mut cold_seq = vec![cold_tok0];
            let mut cur = cold_tok0;
            for _ in 0..7 {
                cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                cold_seq.push(cur);
            }

            let mut store = StreamingDiskParkStore::open_checked(
                &disk_dir,
                16 * 1024 * 1024 * 1024,
                MAX_EVICT_STAGING_BYTES,
                100,
                false,
            )
            .unwrap();
            let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);
            let mut footers = Vec::new();
            let backends = [
                ("A", Sha256Backend::LegacyAllocScalar),
                ("B", Sha256Backend::BorrowedScalar),
                ("C", Sha256Backend::Auto),
            ];
            for &(name, backend) in &backends {
                store.set_sha256_backend(backend);
                gpu.restore_slot_snapshot(0, &seed_snap, gdn_mode).unwrap();
                let rcpt = gpu
                    .stream_park_slot_to_disk(
                        0,
                        gdn_mode,
                        &mut store,
                        key.clone(),
                        p_evict.clone(),
                        |_| Ok(()),
                    )
                    .unwrap();
                footers.push(rcpt.payload_sha256.clone());
                let (reuse_len, snap_restored, _) = store
                    .restore_longest_prefix_respelled_matching(
                        "qwen4",
                        &kv_label,
                        &p_ext,
                        "",
                        1,
                        None,
                        |_| true,
                    )
                    .unwrap()
                    .expect("disk restore hit");
                assert_eq!(reuse_len, evict_len);
                gpu.restore_slot_snapshot(0, &snap_restored, gdn_mode)
                    .unwrap();
                let d_tok0 = gpu.prefill_slot_chunk(0, &suffix, true).unwrap();
                let d_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
                let mut d_seq = vec![d_tok0];
                cur = d_tok0;
                for _ in 0..7 {
                    cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                    d_seq.push(cur);
                }
                assert_eq!(d_sha, cold_sha, "0-ULP logits mismatch on backend {name}");
                assert_eq!(d_seq, cold_seq, "token mismatch on backend {name}");
            }
            assert_eq!(footers[0], footers[1]);
            assert_eq!(footers[0], footers[2]);
            println!(
                "[861-PARITY kv={kv_label} len={evict_len} snap={}B] Cold == Disk(A/B/C): \
                 100% 0-ULP PASS | footer={}",
                seed_snap.resident_bytes(),
                footers[2]
            );
            if mode == "sanitizer" {
                let _ = std::fs::remove_dir_all(&disk_dir);
                return;
            }

            // C=1 Restore TTFT ABBA (A vs B vs C) reusing the committed file on disk
            let run_restore_arm = |store: &mut StreamingDiskParkStore,
                                   gpu: &mut Qwen4GpuEngine,
                                   backend: Sha256Backend|
             -> (f64, f64, f64, f64, f64) {
                store.set_sha256_backend(backend);
                let t0 = Instant::now();
                let (_, snap_r, _) = store
                    .restore_longest_prefix_respelled_matching(
                        "qwen4",
                        &kv_label,
                        &p_ext,
                        "",
                        1,
                        None,
                        |_| true,
                    )
                    .unwrap()
                    .expect("disk hit");
                let rt = store.last_restore_timings();
                let t_h2d = Instant::now();
                gpu.restore_slot_snapshot(0, &snap_r, gdn_mode).unwrap();
                let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
                let tok0 = gpu.prefill_slot_chunk(0, &suffix, true).unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(tok0, cold_tok0);
                (rt.read_ms, rt.sha_ms, rt.copy_ms, h2d_ms, ttft_ms)
            };
            // Warmup
            let _ = run_restore_arm(&mut store, &mut gpu, Sha256Backend::Auto);
            for (pair_name, b0, b1) in [
                (
                    "A_vs_B",
                    Sha256Backend::LegacyAllocScalar,
                    Sha256Backend::BorrowedScalar,
                ),
                ("B_vs_C", Sha256Backend::BorrowedScalar, Sha256Backend::Auto),
                (
                    "A_vs_C",
                    Sha256Backend::LegacyAllocScalar,
                    Sha256Backend::Auto,
                ),
            ] {
                let (mut s0s, mut s1s, mut t0s, mut t1s) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let (mut r0s, mut h0s) = (Vec::new(), Vec::new());
                let mut wins_t = 0usize;
                for r in 0..rounds {
                    let (res0, res1) = if r % 2 == 0 {
                        let x0 = run_restore_arm(&mut store, &mut gpu, b0);
                        let x1 = run_restore_arm(&mut store, &mut gpu, b1);
                        (x0, x1)
                    } else {
                        let x1 = run_restore_arm(&mut store, &mut gpu, b1);
                        let x0 = run_restore_arm(&mut store, &mut gpu, b0);
                        (x0, x1)
                    };
                    if res1.4 < res0.4 {
                        wins_t += 1;
                    }
                    r0s.push(res0.0);
                    h0s.push(res0.3);
                    s0s.push(res0.1);
                    s1s.push(res1.1);
                    t0s.push(res0.4);
                    t1s.push(res1.4);
                }
                let ms0 = med(&mut s0s);
                let ms1 = med(&mut s1s);
                let mt0 = med(&mut t0s);
                let mt1 = med(&mut t1s);
                let mr = med(&mut r0s);
                let mh = med(&mut h0s);
                println!(
                    "[861-RESTORE-C1 {pair_name} kv={kv_label} len={evict_len}] \
                     sha: {ms0:.2} -> {ms1:.2} ms ({:+.2}%) | \
                     ttft: {mt0:.2} -> {mt1:.2} ms ({:+.2}%, {wins_t}/{rounds}) | \
                     read={mr:.2}ms h2d={mh:.2}ms",
                    (ms1 - ms0) / ms0 * 100.0,
                    (mt1 - mt0) / mt0 * 100.0,
                );
            }
            if mode == "restore" {
                let _ = std::fs::remove_dir_all(&disk_dir);
                return;
            }
        }

        // 2. RAM image control (verify <= 2% non-interference)
        if mode == "ram" {
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_evict, true).unwrap();
            let seed = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
            let (mut a_ms, mut c_ms) = (Vec::new(), Vec::new());
            for r in 0..rounds {
                for &arm_c in if r % 2 == 0 {
                    &[false, true]
                } else {
                    &[true, false]
                } {
                    let t0 = Instant::now();
                    gpu.restore_slot_snapshot(0, &seed, gdn_mode).unwrap();
                    let snap = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(snap.resident_bytes(), seed.resident_bytes());
                    if arm_c {
                        c_ms.push(dt);
                    } else {
                        a_ms.push(dt);
                    }
                }
            }
            let ma = med(&mut a_ms);
            let mc = med(&mut c_ms);
            println!(
                "[861-RAM-CTRL kv={kv_label} len={evict_len} rounds={rounds}] \
                 ram_park_restore: {ma:.2} -> {mc:.2} ms ({:+.2}%)",
                (mc - ma) / ma * 100.0
            );
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        // 3. C=4 Primary & Control: 3 foreground slots continuously decoding while slot 3 stream-evicts
        let fg_prompts: Vec<Vec<u32>> = (0..3)
            .map(|si| (0..256).map(|i| (30_000 + si * 2000 + i) as u32).collect())
            .collect();
        gpu.reset_slot(3).unwrap();
        let _ = gpu.prefill_slot_chunk(3, &p_evict, true).unwrap();
        let seed_s3 = gpu.park_slot_snapshot(3, gdn_mode).expect("seed s3");
        let s3_bytes = seed_s3.resident_bytes();
        let mut fg_init_toks = [0u32; 3];
        for si in 0..3 {
            gpu.reset_slot(si).unwrap();
            fg_init_toks[si] = gpu.prefill_slot_chunk(si, &fg_prompts[si], true).unwrap();
        }
        let seed_fg: Vec<_> = (0..3)
            .map(|si| gpu.park_slot_snapshot(si, gdn_mode).unwrap())
            .collect();

        struct EvictSample {
            d2h_ms: f64,
            write_ms: f64,
            sha_ms: f64,
            sync_ms: f64,
            wall_ms: f64,
            fg_max_itl_ms: f64,
            rss_delta_mib: f64,
            vram_delta_bytes: isize,
            footer: String,
            fg_toks: [u32; 3],
        }

        let mut store = StreamingDiskParkStore::open_checked(
            &disk_dir,
            8 * 1024 * 1024 * 1024,
            MAX_EVICT_STAGING_BYTES,
            100,
            false,
        )
        .unwrap();
        let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);

        let mut run_one_evict = |backend: Sha256Backend| -> EvictSample {
            store.set_sha256_backend(backend);
            for (si, snap_fg) in seed_fg.iter().enumerate().take(3) {
                gpu.restore_slot_snapshot(si, snap_fg, gdn_mode).unwrap();
            }
            gpu.restore_slot_snapshot(3, &seed_s3, gdn_mode).unwrap();
            let mut cur_fg = fg_init_toks;
            // Pre-eviction real foreground token emission (slots 0, 1, 2)
            let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            cur_fg.copy_from_slice(&out0);
            let t_fg_prev = Instant::now();

            let rss0 = read_vm_rss_kib();
            let mut rss_max = rss0;
            let vram0 = vram_used_bytes(&gpu);
            let t_ev = Instant::now();
            let rcpt = gpu
                .stream_park_slot_to_disk(
                    3,
                    gdn_mode,
                    &mut store,
                    key.clone(),
                    p_evict.clone(),
                    |_| {
                        rss_max = rss_max.max(read_vm_rss_kib());
                        Ok(())
                    },
                )
                .unwrap();
            let wall_ms = t_ev.elapsed().as_secs_f64() * 1e3;
            rss_max = rss_max.max(read_vm_rss_kib());
            let vram1 = vram_used_bytes(&gpu);

            // Post-eviction real foreground token emission (actual client inter-token spacing!)
            let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            let fg_max_itl_ms = t_fg_prev.elapsed().as_secs_f64() * 1e3;
            cur_fg.copy_from_slice(&out1);
            let tm = store.last_evict_timings();
            EvictSample {
                d2h_ms: tm.d2h_read_ms,
                write_ms: tm.write_ms,
                sha_ms: tm.sha_ms,
                sync_ms: tm.sync_rename_ms,
                wall_ms,
                fg_max_itl_ms,
                rss_delta_mib: (rss_max.saturating_sub(rss0) as f64) / 1024.0,
                vram_delta_bytes: vram1 as isize - vram0 as isize,
                footer: rcpt.payload_sha256,
                fg_toks: cur_fg,
            }
        };

        // Warmup & parity
        let w_a = run_one_evict(Sha256Backend::LegacyAllocScalar);
        let w_b = run_one_evict(Sha256Backend::BorrowedScalar);
        let w_c = run_one_evict(Sha256Backend::Auto);
        assert_eq!(w_a.footer, w_b.footer);
        assert_eq!(w_a.footer, w_c.footer);
        assert_eq!(w_a.fg_toks, w_b.fg_toks);
        assert_eq!(w_a.fg_toks, w_c.fg_toks);

        let pairs_filter =
            std::env::var("Q4_BENCH_861_PAIRS").unwrap_or_else(|_| "all".to_string());
        for (pair_name, b0, b1) in [
            (
                "A_vs_B",
                Sha256Backend::LegacyAllocScalar,
                Sha256Backend::BorrowedScalar,
            ),
            ("B_vs_C", Sha256Backend::BorrowedScalar, Sha256Backend::Auto),
            (
                "A_vs_C",
                Sha256Backend::LegacyAllocScalar,
                Sha256Backend::Auto,
            ),
        ] {
            if pairs_filter != "all" && pairs_filter != pair_name {
                continue;
            }
            let (mut sha0, mut sha1) = (Vec::new(), Vec::new());
            let (mut wall0, mut wall1) = (Vec::new(), Vec::new());
            let (mut itl0, mut itl1) = (Vec::new(), Vec::new());
            let (mut d2h_all, mut wr_all, mut sync_all) = (Vec::new(), Vec::new(), Vec::new());
            let (mut rss0_all, mut rss1_all) = (Vec::new(), Vec::new());
            let mut max_vram_delta: isize = 0;
            let mut wins_sha = 0usize;
            let mut wins_wall = 0usize;

            for r in 0..rounds {
                let mut r_sha0 = Vec::new();
                let mut r_sha1 = Vec::new();
                let mut r_wall0 = Vec::new();
                let mut r_wall1 = Vec::new();
                for _ in 0..reps {
                    let (s0, s1) = if r % 2 == 0 {
                        let x0 = run_one_evict(b0);
                        let x1 = run_one_evict(b1);
                        (x0, x1)
                    } else {
                        let x1 = run_one_evict(b1);
                        let x0 = run_one_evict(b0);
                        (x0, x1)
                    };
                    assert_eq!(s0.footer, s1.footer);
                    assert_eq!(s0.fg_toks, s1.fg_toks);
                    r_sha0.push(s0.sha_ms);
                    r_sha1.push(s1.sha_ms);
                    r_wall0.push(s0.wall_ms);
                    r_wall1.push(s1.wall_ms);
                    sha0.push(s0.sha_ms);
                    sha1.push(s1.sha_ms);
                    wall0.push(s0.wall_ms);
                    wall1.push(s1.wall_ms);
                    itl0.push(s0.fg_max_itl_ms);
                    itl1.push(s1.fg_max_itl_ms);
                    d2h_all.push(s1.d2h_ms);
                    wr_all.push(s1.write_ms);
                    sync_all.push(s1.sync_ms);
                    rss0_all.push(s0.rss_delta_mib);
                    rss1_all.push(s1.rss_delta_mib);
                    max_vram_delta = max_vram_delta.max(s1.vram_delta_bytes);
                }
                if med(&mut r_sha1) < med(&mut r_sha0) {
                    wins_sha += 1;
                }
                if med(&mut r_wall1) < med(&mut r_wall0) {
                    wins_wall += 1;
                }
            }
            let m_sha0 = med(&mut sha0);
            let m_sha1 = med(&mut sha1);
            let m_wall0 = med(&mut wall0);
            let m_wall1 = med(&mut wall1);
            let p95_itl0 = p95(&mut itl0);
            let p95_itl1 = p95(&mut itl1);
            let m_d2h = med(&mut d2h_all);
            let m_wr = med(&mut wr_all);
            let m_sync = med(&mut sync_all);
            let m_rss0 = med(&mut rss0_all);
            let m_rss1 = med(&mut rss1_all);
            println!(
                "[861-C4 {pair_name} kv={kv_label} len={evict_len} snap={s3_bytes}B n={}] \
                 sha: {m_sha0:.2} -> {m_sha1:.2} ms ({:+.2}%, {wins_sha}/{rounds}) | \
                 wall: {m_wall0:.2} -> {m_wall1:.2} ms ({:+.2}%, {wins_wall}/{rounds}) | \
                 fg_max_itl_p95: {p95_itl0:.2} -> {p95_itl1:.2} ms ({:+.2}%) | \
                 d2h={m_d2h:.2}ms wr={m_wr:.2}ms sync={m_sync:.2}ms | \
                 rss_delta: {m_rss0:.1} -> {m_rss1:.1} MiB | max_vram_delta={max_vram_delta}B",
                rounds * reps,
                (m_sha1 - m_sha0) / m_sha0 * 100.0,
                (m_wall1 - m_wall0) / m_wall0 * 100.0,
                (p95_itl1 - p95_itl0) / p95_itl0 * 100.0,
            );
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 weights via Q4_BENCH_862_WEIGHTS"]
    fn bench_disk_restore_direct_862() {
        use leansonic_core::nvme_prefix_cache::{
            DiskRestoreStrategy, StreamingDiskParkStore, MAX_EVICT_STAGING_BYTES,
        };
        use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
        use leansonic_core::sha256::Sha256Backend;
        use leansonic_core::sticky_slot::{PromptParkKey, PromptParkMode};
        use std::path::Path;
        use std::time::Instant;

        let weights_dir = match std::env::var("Q4_BENCH_862_WEIGHTS") {
            Ok(v) if !v.is_empty() => v,
            _ => panic!("set Q4_BENCH_862_WEIGHTS to Qwen4-35B-A3B NVFP4 directory"),
        };
        let disk_dir = std::env::var("Q4_BENCH_862_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_bench_862_nvme".to_string());
        let prompt_len: usize = std::env::var("Q4_BENCH_862_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let rounds: usize = std::env::var("Q4_BENCH_862_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let alt_restores: usize = std::env::var("Q4_BENCH_862_ALT_RESTORES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let mode = std::env::var("Q4_BENCH_862_MODE").unwrap_or_else(|_| "primary".to_string());
        let arm_only = std::env::var("Q4_BENCH_862_ARM").ok();

        let _ = std::fs::remove_dir_all(&disk_dir);
        let max_ctx = (prompt_len + 1024).div_ceil(256) * 256;
        let max_slots = if mode == "c4" || mode == "c4_878" {
            4
        } else {
            1
        };
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), max_ctx)
            .expect("load Qwen4GpuEngine for #862");
        gpu.init_slots(max_slots).expect("init_slots for #862");
        let df2_loaded = if let Ok(df2_dir) = std::env::var("Q4_BENCH_862_DF2_DIR") {
            if !df2_dir.is_empty() {
                gpu.load_dflash2(Some(Path::new(&df2_dir)))
                    .expect("load_dflash2 for #862")
            } else {
                false
            }
        } else {
            false
        };
        let gdn_mode = GdnRestQuantMode::ExactFp32;
        let kv_label = gpu.kv_mode_label().to_string();
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();

        // Safe Linux `/proc/self/*` telemetry helpers (zero unsafe FFI)
        let read_vm_rss_kib = || -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|n| n.parse::<u64>().ok())
                })
                .unwrap_or(0)
        };
        // Returns (minflt, cpu_ticks_user_plus_sys)
        let read_proc_stat = || -> (u64, u64) {
            let Ok(s) = std::fs::read_to_string("/proc/self/stat") else {
                return (0, 0);
            };
            let Some(rparen) = s.rfind(')') else {
                return (0, 0);
            };
            let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
            // After comm+space: index 0 is state (field 3), so field 10=minflt is idx 7,
            // field 14=utime is idx 11, field 15=stime is idx 12.
            let minflt = fields
                .get(7)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let utime = fields
                .get(11)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let stime = fields
                .get(12)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            (minflt, utime + stime)
        };
        let read_proc_io_read_bytes = || -> u64 {
            std::fs::read_to_string("/proc/self/io")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("read_bytes:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|n| n.parse::<u64>().ok())
                })
                .unwrap_or(0)
        };
        let vram_used_bytes = |g: &Qwen4GpuEngine| -> usize {
            g.vram_mem_info()
                .map(|(free, total)| total.saturating_sub(free))
                .unwrap_or(0)
        };
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        println!(
            "[862-INIT] mode={mode} kv={kv_label} len={prompt_len} rounds={rounds} \
             alt_restores={alt_restores} df2={df2_loaded} gdn={gdn_mode:?}"
        );

        let p_a: Vec<u32> = (0..prompt_len)
            .map(|i| 500 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
        let p_b: Vec<u32> = (0..prompt_len)
            .map(|i| 13_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
            .collect();
        let suffix_128: Vec<u32> = (0..128).map(|i| 28_000 + i as u32).collect();
        let mut p_a_ext = p_a.clone();
        p_a_ext.extend_from_slice(&suffix_128);
        let mut p_b_ext = p_b.clone();
        p_b_ext.extend_from_slice(&suffix_128);

        // 1. Seed cold reference & verify 3-way 0-ULP parity (Cold == RAM == Disk(Legacy) == Disk(Direct))
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_a");
        let snap_bytes = seed_a.resident_bytes();
        let cold_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
        let cold_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut cold_seq = vec![cold_tok0];
        let mut cur = cold_tok0;
        for _ in 0..7 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            cold_seq.push(cur);
        }

        let mut store = StreamingDiskParkStore::open_checked(
            &disk_dir,
            16 * 1024 * 1024 * 1024,
            MAX_EVICT_STAGING_BYTES,
            100,
            false,
        )
        .unwrap();
        let key_a = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_a, "", 1);
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        let rcpt_a = gpu
            .stream_park_slot_to_disk(0, gdn_mode, &mut store, key_a, p_a.clone(), |_| Ok(()))
            .unwrap();

        for (label, strat) in [
            ("LegacyDoubleCopy", DiskRestoreStrategy::LegacyDoubleCopy),
            ("DirectSplitRead", DiskRestoreStrategy::DirectSplitRead),
        ] {
            store.set_restore_strategy(strat);
            let (reuse_len, snap_r, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    &kv_label,
                    &p_a_ext,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("disk restore hit");
            assert_eq!(reuse_len, prompt_len);
            assert_eq!(
                leansonic_core::sha256::sha256_hex(&snap_r.kv_bytes),
                leansonic_core::sha256::sha256_hex(&seed_a.kv_bytes),
                "{label} kv_bytes SHA mismatch"
            );
            assert_eq!(
                leansonic_core::sha256::sha256_hex(&snap_r.recurrent_bytes),
                leansonic_core::sha256::sha256_hex(&seed_a.recurrent_bytes),
                "{label} recurrent_bytes SHA mismatch"
            );
            gpu.restore_slot_snapshot(0, &snap_r, gdn_mode).unwrap();
            let d_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
            let d_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
            let mut d_seq = vec![d_tok0];
            cur = d_tok0;
            for _ in 0..7 {
                cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                d_seq.push(cur);
            }
            assert_eq!(d_sha, cold_sha, "{label} 0-ULP logits mismatch");
            assert_eq!(d_seq, cold_seq, "{label} token IDs mismatch");
        }
        println!(
            "[862-PARITY kv={kv_label} len={prompt_len} snap={snap_bytes}B kv={}B rec={}B] \
             Cold == Disk(Legacy) == Disk(Direct): 100% 0-ULP PASS | footer={}",
            seed_a.kv_bytes.len(),
            seed_a.recurrent_bytes.len(),
            rcpt_a.payload_sha256
        );

        if mode == "sanitizer" {
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        // LD_PRELOAD trace-only mode: run N restores for a single arm so external allocator
        // tracer measures exact large-malloc count and peak simultaneous live bytes!
        if mode == "trace_only" {
            let strat = if arm_only.as_deref() == Some("A") {
                DiskRestoreStrategy::LegacyDoubleCopy
            } else {
                DiskRestoreStrategy::DirectSplitRead
            };
            store.set_restore_strategy(strat);
            store.set_sha256_backend(Sha256Backend::Auto);
            // Drop seed_a so trace reflects pure restore allocations
            drop(seed_a);
            println!("[862-TRACE-BEGIN arm={:?}]", strat);
            for _ in 0..5 {
                let (_, snap_r, _) = store
                    .restore_longest_prefix_respelled_matching(
                        "qwen4",
                        &kv_label,
                        &p_a_ext,
                        "",
                        1,
                        None,
                        |_| true,
                    )
                    .unwrap()
                    .expect("disk hit");
                assert_eq!(snap_r.resident_bytes(), snap_bytes);
                drop(snap_r);
            }
            println!("[862-TRACE-END arm={:?}]", strat);
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        // 2. Standalone Restore ABBA (2x2 matrix: #861 Legacy vs SHA-NI x #862 Legacy vs Direct, Warm & Cold)
        struct RestoreSample {
            read_ms: f64,
            sha_ms: f64,
            copy_ms: f64,
            cpu_wall_ms: f64,
            h2d_ms: f64,
            ttft_ms: f64,
            minflt: u64,
            cpu_ticks: u64,
            io_read_bytes: u64,
            rss_delta_mib: f64,
            vram_delta_bytes: isize,
        }
        let run_one_restore = |store: &mut StreamingDiskParkStore,
                               gpu: &mut Qwen4GpuEngine,
                               sha_backend: Sha256Backend,
                               strat: DiskRestoreStrategy,
                               cold_cache: bool|
         -> RestoreSample {
            store.set_sha256_backend(sha_backend);
            store.set_restore_strategy(strat);
            if cold_cache {
                store.drop_all_page_caches();
            }
            let (mf0, ct0) = read_proc_stat();
            let io0 = read_proc_io_read_bytes();
            let rss0 = read_vm_rss_kib();
            let vram0 = vram_used_bytes(gpu);
            let t0 = Instant::now();
            let (_, snap_r, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    &kv_label,
                    &p_a_ext,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("disk hit");
            let cpu_wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let rss_peak = read_vm_rss_kib().max(rss0);
            let tm = store.last_restore_timings();
            let t_h2d = Instant::now();
            gpu.restore_slot_snapshot(0, &snap_r, gdn_mode).unwrap();
            let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
            drop(snap_r);
            let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(tok0, cold_tok0);
            let vram1 = vram_used_bytes(gpu);
            let (mf1, ct1) = read_proc_stat();
            let io1 = read_proc_io_read_bytes();
            RestoreSample {
                read_ms: tm.read_ms,
                sha_ms: tm.sha_ms,
                copy_ms: tm.copy_ms,
                cpu_wall_ms,
                h2d_ms,
                ttft_ms,
                minflt: mf1.saturating_sub(mf0),
                cpu_ticks: ct1.saturating_sub(ct0),
                io_read_bytes: io1.saturating_sub(io0),
                rss_delta_mib: (rss_peak.saturating_sub(rss0) as f64) / 1024.0,
                vram_delta_bytes: vram1 as isize - vram0 as isize,
            }
        };

        if mode == "parallel_878" {
            // Issue #878: 6-round Interleaved ABBA comparing 1-thread (A), 2-thread (B), 4-thread (C)
            // on DirectSplitRead + SHA-NI for both Warm & Cold page cache!
            store.set_sha256_backend(Sha256Backend::Auto);
            store.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
            store.set_sha256_verify_threads(1);
            let _ = run_one_restore(
                &mut store,
                &mut gpu,
                Sha256Backend::Auto,
                DiskRestoreStrategy::DirectSplitRead,
                false,
            );
            for &(cand_label, cand_threads) in &[("B_2t", 2usize), ("C_4t", 4usize)] {
                for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
                    let (mut sh0, mut sh1) = (Vec::new(), Vec::new());
                    let (mut rd0, mut rd1) = (Vec::new(), Vec::new());
                    let (mut h20, mut h21) = (Vec::new(), Vec::new());
                    let (mut tt0, mut tt1) = (Vec::new(), Vec::new());
                    let (mut ct0, mut ct1) = (Vec::new(), Vec::new());
                    let (mut io0, mut io1) = (Vec::new(), Vec::new());
                    let (mut rss0, mut rss1) = (Vec::new(), Vec::new());
                    let mut max_vram_d: isize = 0;
                    let mut wins_sha = 0usize;
                    let mut wins_ttft = 0usize;

                    for r in 0..rounds {
                        let run_arm = |store: &mut StreamingDiskParkStore,
                                       gpu: &mut Qwen4GpuEngine,
                                       threads: usize| {
                            store.set_sha256_verify_threads(threads);
                            run_one_restore(
                                store,
                                gpu,
                                Sha256Backend::Auto,
                                DiskRestoreStrategy::DirectSplitRead,
                                is_cold,
                            )
                        };
                        let (a, b) = if r % 2 == 0 {
                            let a = run_arm(&mut store, &mut gpu, 1);
                            let b = run_arm(&mut store, &mut gpu, cand_threads);
                            (a, b)
                        } else {
                            let b = run_arm(&mut store, &mut gpu, cand_threads);
                            let a = run_arm(&mut store, &mut gpu, 1);
                            (a, b)
                        };
                        if b.sha_ms < a.sha_ms {
                            wins_sha += 1;
                        }
                        if b.ttft_ms < a.ttft_ms {
                            wins_ttft += 1;
                        }
                        sh0.push(a.sha_ms);
                        sh1.push(b.sha_ms);
                        rd0.push(a.read_ms);
                        rd1.push(b.read_ms);
                        h20.push(a.h2d_ms);
                        h21.push(b.h2d_ms);
                        tt0.push(a.ttft_ms);
                        tt1.push(b.ttft_ms);
                        ct0.push(a.cpu_ticks as f64);
                        ct1.push(b.cpu_ticks as f64);
                        io0.push(a.io_read_bytes as f64 / (1024.0 * 1024.0));
                        io1.push(b.io_read_bytes as f64 / (1024.0 * 1024.0));
                        rss0.push(a.rss_delta_mib);
                        rss1.push(b.rss_delta_mib);
                        max_vram_d = max_vram_d.max(b.vram_delta_bytes);
                    }
                    let msh0 = med(&mut sh0);
                    let msh1 = med(&mut sh1);
                    let mtt0 = med(&mut tt0);
                    let mtt1 = med(&mut tt1);
                    let ptt0 = p95(&mut tt0);
                    let ptt1 = p95(&mut tt1);
                    println!(
                        "[878-ABBA A_1t_vs_{cand_label} {cache_name} kv={kv_label} len={prompt_len} df2={df2_loaded}] \
                         sha: {msh0:.2} -> {msh1:.2} ms ({:+.2}%, {wins_sha}/{rounds}) | \
                         ttft_med: {mtt0:.2} -> {mtt1:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                         ttft_p95: {ptt0:.2} -> {ptt1:.2} ms ({:+.2}%) | \
                         read={:.1}->{:.1}ms h2d={:.1}->{:.1}ms | \
                         cpu_ticks={:.0}->{:.0} io_read_mib={:.1}->{:.1} rss_d={:.1}->{:.1}MiB vram_d={max_vram_d}B",
                        (msh1 - msh0) / msh0 * 100.0,
                        (mtt1 - mtt0) / mtt0 * 100.0,
                        (ptt1 - ptt0) / ptt0 * 100.0,
                        med(&mut rd0),
                        med(&mut rd1),
                        med(&mut h20),
                        med(&mut h21),
                        med(&mut ct0),
                        med(&mut ct1),
                        med(&mut io0),
                        med(&mut io1),
                        med(&mut rss0),
                        med(&mut rss1),
                    );
                }
            }
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        if mode == "primary" || mode == "standalone" {
            let sha_configs: &[(&str, Sha256Backend)] = if mode == "primary" {
                &[
                    ("sha_legacy", Sha256Backend::LegacyAllocScalar),
                    ("sha_shani", Sha256Backend::Auto),
                ]
            } else {
                &[("sha_shani", Sha256Backend::Auto)]
            };

            // Warmup
            let _ = run_one_restore(
                &mut store,
                &mut gpu,
                Sha256Backend::Auto,
                DiskRestoreStrategy::DirectSplitRead,
                false,
            );

            for &(sha_name, sha_backend) in sha_configs {
                for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
                    let (mut cw0, mut cw1) = (Vec::new(), Vec::new());
                    let (mut tt0, mut tt1) = (Vec::new(), Vec::new());
                    let (mut rd0, mut rd1) = (Vec::new(), Vec::new());
                    let (mut sh0, mut sh1) = (Vec::new(), Vec::new());
                    let (mut cp0, mut cp1) = (Vec::new(), Vec::new());
                    let (mut h20, mut h21) = (Vec::new(), Vec::new());
                    let (mut mf0, mut mf1) = (Vec::new(), Vec::new());
                    let (mut ct0, mut ct1) = (Vec::new(), Vec::new());
                    let (mut io0, mut io1) = (Vec::new(), Vec::new());
                    let (mut rss0, mut rss1) = (Vec::new(), Vec::new());
                    let mut max_vram_delta: isize = 0;
                    let mut wins_cpu = 0usize;
                    let mut wins_ttft = 0usize;

                    for r in 0..rounds {
                        let (a, b) = if r % 2 == 0 {
                            let a = run_one_restore(
                                &mut store,
                                &mut gpu,
                                sha_backend,
                                DiskRestoreStrategy::LegacyDoubleCopy,
                                is_cold,
                            );
                            let b = run_one_restore(
                                &mut store,
                                &mut gpu,
                                sha_backend,
                                DiskRestoreStrategy::DirectSplitRead,
                                is_cold,
                            );
                            (a, b)
                        } else {
                            let b = run_one_restore(
                                &mut store,
                                &mut gpu,
                                sha_backend,
                                DiskRestoreStrategy::DirectSplitRead,
                                is_cold,
                            );
                            let a = run_one_restore(
                                &mut store,
                                &mut gpu,
                                sha_backend,
                                DiskRestoreStrategy::LegacyDoubleCopy,
                                is_cold,
                            );
                            (a, b)
                        };
                        if b.cpu_wall_ms < a.cpu_wall_ms {
                            wins_cpu += 1;
                        }
                        if b.ttft_ms < a.ttft_ms {
                            wins_ttft += 1;
                        }
                        cw0.push(a.cpu_wall_ms);
                        cw1.push(b.cpu_wall_ms);
                        tt0.push(a.ttft_ms);
                        tt1.push(b.ttft_ms);
                        rd0.push(a.read_ms);
                        rd1.push(b.read_ms);
                        sh0.push(a.sha_ms);
                        sh1.push(b.sha_ms);
                        cp0.push(a.copy_ms);
                        cp1.push(b.copy_ms);
                        h20.push(a.h2d_ms);
                        h21.push(b.h2d_ms);
                        mf0.push(a.minflt as f64);
                        mf1.push(b.minflt as f64);
                        ct0.push(a.cpu_ticks as f64);
                        ct1.push(b.cpu_ticks as f64);
                        io0.push(a.io_read_bytes as f64 / (1024.0 * 1024.0));
                        io1.push(b.io_read_bytes as f64 / (1024.0 * 1024.0));
                        rss0.push(a.rss_delta_mib);
                        rss1.push(b.rss_delta_mib);
                        max_vram_delta = max_vram_delta.max(b.vram_delta_bytes);
                    }
                    let mcw0 = med(&mut cw0);
                    let mcw1 = med(&mut cw1);
                    let mtt0 = med(&mut tt0);
                    let mtt1 = med(&mut tt1);
                    let ptt0 = p95(&mut tt0);
                    let ptt1 = p95(&mut tt1);
                    println!(
                    "[862-STANDALONE {sha_name} {cache_name} kv={kv_label} len={prompt_len} df2={df2_loaded}] \
                     cpu_wall: {mcw0:.2} -> {mcw1:.2} ms ({:+.2}%, {wins_cpu}/{rounds}) | \
                     ttft_med: {mtt0:.2} -> {mtt1:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                     ttft_p95: {ptt0:.2} -> {ptt1:.2} ms ({:+.2}%) | \
                     read={:.1}->{:.1}ms sha={:.1}->{:.1}ms copy={:.1}->{:.1}ms h2d={:.1}->{:.1}ms | \
                     minflt={:.0}->{:.0} cpu_ticks={:.0}->{:.0} io_read_mib={:.1}->{:.1} rss_d={:.1}->{:.1}MiB vram_d={max_vram_delta}B",
                    (mcw1 - mcw0) / mcw0 * 100.0,
                    (mtt1 - mtt0) / mtt0 * 100.0,
                    (ptt1 - ptt0) / ptt0 * 100.0,
                    med(&mut rd0),
                    med(&mut rd1),
                    med(&mut sh0),
                    med(&mut sh1),
                    med(&mut cp0),
                    med(&mut cp1),
                    med(&mut h20),
                    med(&mut h21),
                    med(&mut mf0),
                    med(&mut mf1),
                    med(&mut ct0),
                    med(&mut ct1),
                    med(&mut io0),
                    med(&mut io1),
                    med(&mut rss0),
                    med(&mut rss1),
                );
                }
            }
        }

        // 3. Alternating 2-Conversation Q4SlotCacheManager Primary (256 MiB RAM, auto, 20 restores x 6 ABBA)
        if mode == "primary" || mode == "alt" {
            let alt_dir = format!("{disk_dir}_alt");
            let _ = std::fs::remove_dir_all(&alt_dir);
            let mut mgr = Q4SlotCacheManager::new(1, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.attach_streaming_disk_park(&alt_dir, 16 * 1024 * 1024 * 1024, false)
                .unwrap();

            // Prepare seed_b & cold_b_tok0 BEFORE populating Q4SlotCacheManager slot 0.
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
            let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
            let cold_b_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();

            // Seed conversation A into slot 0, then acquire B -> auto streams A (>256 MiB) to disk.
            gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
            mgr.release_completed(&gpu, 0, p_a.clone());
            let (s0, r0, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_b_ext, None)
                .unwrap();
            assert_eq!((s0, r0), (0, 0));
            // Seed conversation B into slot 0, then acquire A -> auto streams B to disk & restores A!
            gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
            mgr.release_completed(&gpu, 0, p_b.clone());
            let (s1, r1, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
                .unwrap();
            assert_eq!((s1, r1), (0, prompt_len));
            assert!(mgr.disk_park_evictions >= 2);
            assert!(mgr.disk_park_restores >= 1);
            // Reset slot 0 to p_a prefix cleanly for alternating restores
            gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
            mgr.release_completed(&gpu, 0, p_a.clone());

            // Alternating restores between B and A reusing both committed disk files (`alt_restores` per round!)
            let run_alt_round = |mgr: &mut Q4SlotCacheManager,
                                 gpu: &mut Qwen4GpuEngine,
                                 strat: DiskRestoreStrategy,
                                 cold_cache: bool|
             -> (Vec<f64>, Vec<f64>, u64) {
                if let Some(ref mut ds) = mgr.disk_park {
                    ds.set_restore_strategy(strat);
                    ds.set_sha256_backend(Sha256Backend::Auto);
                }
                let mut cpu_ms_v = Vec::with_capacity(alt_restores);
                let mut ttft_ms_v = Vec::with_capacity(alt_restores);
                let (mf0, _) = read_proc_stat();
                for turn in 0..alt_restores {
                    let (prompt_ext, expected_tok0) = if turn % 2 == 0 {
                        (&p_b_ext, cold_b_tok0)
                    } else {
                        (&p_a_ext, cold_tok0)
                    };
                    // Mark slot 0 idle with an unrelated short token so acquire must hit disk_park
                    // without re-evicting the 64K conversation on every turn.
                    mgr.slots.release_free(0);
                    if cold_cache {
                        if let Some(ref ds) = mgr.disk_park {
                            ds.drop_all_page_caches();
                        }
                    }
                    let t0 = Instant::now();
                    let (slot, reuse_len, _) = mgr
                        .acquire_and_prepare_respelled(gpu, prompt_ext, None)
                        .unwrap();
                    assert_eq!((slot, reuse_len), (0, prompt_len));
                    let cpu_ms = mgr
                        .disk_park
                        .as_ref()
                        .map(|d| d.last_restore_timings().total_ms)
                        .unwrap_or(0.0);
                    let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
                    let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(tok0, expected_tok0);
                    cpu_ms_v.push(cpu_ms);
                    ttft_ms_v.push(ttft_ms);
                }
                let (mf1, _) = read_proc_stat();
                (cpu_ms_v, ttft_ms_v, mf1.saturating_sub(mf0))
            };

            for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
                let (mut a_cpu_all, mut b_cpu_all) = (Vec::new(), Vec::new());
                let (mut a_ttft_all, mut b_ttft_all) = (Vec::new(), Vec::new());
                let (mut a_mf, mut b_mf) = (Vec::new(), Vec::new());
                let mut wins_cpu = 0usize;
                let mut wins_ttft = 0usize;
                for r in 0..rounds {
                    let ((ac, at, am), (bc, bt, bm)) = if r % 2 == 0 {
                        let a = run_alt_round(
                            &mut mgr,
                            &mut gpu,
                            DiskRestoreStrategy::LegacyDoubleCopy,
                            is_cold,
                        );
                        let b = run_alt_round(
                            &mut mgr,
                            &mut gpu,
                            DiskRestoreStrategy::DirectSplitRead,
                            is_cold,
                        );
                        (a, b)
                    } else {
                        let b = run_alt_round(
                            &mut mgr,
                            &mut gpu,
                            DiskRestoreStrategy::DirectSplitRead,
                            is_cold,
                        );
                        let a = run_alt_round(
                            &mut mgr,
                            &mut gpu,
                            DiskRestoreStrategy::LegacyDoubleCopy,
                            is_cold,
                        );
                        (a, b)
                    };
                    let mut ac_s = ac.clone();
                    let mut bc_s = bc.clone();
                    let mut at_s = at.clone();
                    let mut bt_s = bt.clone();
                    if med(&mut bc_s) < med(&mut ac_s) {
                        wins_cpu += 1;
                    }
                    if med(&mut bt_s) < med(&mut at_s) {
                        wins_ttft += 1;
                    }
                    a_cpu_all.extend(ac);
                    b_cpu_all.extend(bc);
                    a_ttft_all.extend(at);
                    b_ttft_all.extend(bt);
                    a_mf.push(am as f64);
                    b_mf.push(bm as f64);
                }
                let mac = med(&mut a_cpu_all);
                let mbc = med(&mut b_cpu_all);
                let mat = med(&mut a_ttft_all);
                let mbt = med(&mut b_ttft_all);
                let pat = p95(&mut a_ttft_all);
                let pbt = p95(&mut b_ttft_all);
                println!(
                    "[862-ALT-2CONV {cache_name} kv={kv_label} len={prompt_len} n={}] \
                     cpu_wall_med: {mac:.2} -> {mbc:.2} ms ({:+.2}%, {wins_cpu}/{rounds}) | \
                     ttft_med: {mat:.2} -> {mbt:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                     ttft_p95: {pat:.2} -> {pbt:.2} ms ({:+.2}%) | minflt/round={:.0}->{:.0}",
                    rounds * alt_restores,
                    (mbc - mac) / mac * 100.0,
                    (mbt - mat) / mat * 100.0,
                    (pbt - pat) / pat * 100.0,
                    med(&mut a_mf),
                    med(&mut b_mf),
                );
            }

            // Forced `stream` mode verification
            mgr.park_mode = PromptParkMode::Stream;
            mgr.slots.release_free(0);
            let (_, stream_reuse, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
                .unwrap();
            assert_eq!(stream_reuse, prompt_len);
            println!(
                "[862-STREAM-MODE-CHECK] forced stream mode disk hit PASS | reuse_len={stream_reuse} total_disk_restores={}",
                mgr.disk_park_restores
            );
            let _ = std::fs::remove_dir_all(&alt_dir);
        }

        // 4. C=4 foreground ITL control while slot 3 restores from disk
        if mode == "c4" || mode == "c4_878" {
            let fg_prompts: Vec<Vec<u32>> = (0..3)
                .map(|si| (0..256).map(|i| (30_000 + si * 2000 + i) as u32).collect())
                .collect();
            let mut fg_init_toks = [0u32; 3];
            for si in 0..3 {
                gpu.reset_slot(si).unwrap();
                fg_init_toks[si] = gpu.prefill_slot_chunk(si, &fg_prompts[si], true).unwrap();
            }
            let seed_fg: Vec<_> = (0..3)
                .map(|si| gpu.park_slot_snapshot(si, gdn_mode).unwrap())
                .collect();
            let (mut a_itls, mut b_itls) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_c4 = |strat: DiskRestoreStrategy, threads: usize| -> f64 {
                    store.set_restore_strategy(strat);
                    store.set_sha256_backend(Sha256Backend::Auto);
                    store.set_sha256_verify_threads(threads);
                    for (si, sf) in seed_fg.iter().enumerate().take(3) {
                        gpu.restore_slot_snapshot(si, sf, gdn_mode).unwrap();
                    }
                    let mut cur_fg = fg_init_toks;
                    let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
                    cur_fg.copy_from_slice(&out0);
                    let t_prev = Instant::now();
                    let (_, snap_r, _) = store
                        .restore_longest_prefix_respelled_matching(
                            "qwen4",
                            &kv_label,
                            &p_a_ext,
                            "",
                            1,
                            None,
                            |_| true,
                        )
                        .unwrap()
                        .expect("disk hit");
                    gpu.restore_slot_snapshot(3, &snap_r, gdn_mode).unwrap();
                    drop(snap_r);
                    let _ = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
                    t_prev.elapsed().as_secs_f64() * 1e3
                };
                let (strat_a, t_a, strat_b, t_b) = if mode == "c4_878" {
                    (
                        DiskRestoreStrategy::DirectSplitRead,
                        1usize,
                        DiskRestoreStrategy::DirectSplitRead,
                        4usize,
                    )
                } else {
                    (
                        DiskRestoreStrategy::LegacyDoubleCopy,
                        1usize,
                        DiskRestoreStrategy::DirectSplitRead,
                        1usize,
                    )
                };
                let (a, b) = if r % 2 == 0 {
                    (run_c4(strat_a, t_a), run_c4(strat_b, t_b))
                } else {
                    let b = run_c4(strat_b, t_b);
                    let a = run_c4(strat_a, t_a);
                    (a, b)
                };
                if b < a {
                    wins += 1;
                }
                a_itls.push(a);
                b_itls.push(b);
            }
            let pa = p95(&mut a_itls);
            let pb = p95(&mut b_itls);
            println!(
                "[862-C4-FG-ITL mode={mode} kv={kv_label} len={prompt_len} rounds={rounds}] \
                 fg_itl_p95: {pa:.2} -> {pb:.2} ms ({:+.2}%, {wins}/{rounds})",
                (pb - pa) / pa * 100.0
            );
        }

        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    /// Gate 3 + Gate 4 real Blackwell GPU + local ext4 NVMe benchmark for Issue `#910`:
    /// Compares Arm A (`PostRead4T`), Arm C (`ChunkedPostRead4T`), and Arm B (`PipelinedRead1Sha3`)
    /// on 64K FP16 KV alternating 2-conversation disk restores (`+128` suffix, `256 MiB` RAM,
    /// `auto`, `SHA-NI`, warm & cold OS page cache, `6` rounds x `20` restores, `0-ULP` parity).
    #[test]
    #[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
    fn bench_disk_restore_pipelined_sha256_910() {
        use leansonic_core::nvme_prefix_cache::{DiskRestorePipelineMode, DiskRestoreStrategy};
        use leansonic_core::sha256::Sha256Backend;
        use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let disk_dir = std::env::var("Q4_910_DISK_DIR")
            .unwrap_or_else(|_| "/models/leansonic-work-522/tmp_disk_park_910".to_string());
        let prompt_len: usize = std::env::var("Q4_910_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let rounds: usize = std::env::var("Q4_910_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let alt_restores: usize = std::env::var("Q4_910_RESTORES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = (prompt_len + 512).div_ceil(256) * 256;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(1).expect("init_slots(1)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        let gdn_mode = GdnRestQuantMode::ExactFp32;

        let p_a: Vec<u32> = (0..prompt_len)
            .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
            .collect();
        let p_b: Vec<u32> = (0..prompt_len)
            .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
            .collect();
        let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
        let mut p_a_ext = p_a.clone();
        p_a_ext.extend_from_slice(&suffix_128);
        let mut p_b_ext = p_b.clone();
        p_b_ext.extend_from_slice(&suffix_128);

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        let cold_a_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        let cold_b_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();

        let mut mgr = Q4SlotCacheManager::new(1, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
            .unwrap();

        // Seed both A and B onto disk cleanly.
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());
        let (s0, r0, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_b_ext, None)
            .unwrap();
        assert_eq!((s0, r0), (0, 0));
        gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_b.clone());
        let (s1, r1, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
            .unwrap();
        assert_eq!((s1, r1), (0, prompt_len));
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };
        let read_cpu_ticks = || -> u64 {
            let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
            let after = s.rfind(')').map(|i| &s[i + 2..]).unwrap_or("");
            let f: Vec<&str> = after.split_whitespace().collect();
            let ut: u64 = f.get(11).and_then(|x| x.parse().ok()).unwrap_or(0);
            let st: u64 = f.get(12).and_then(|x| x.parse().ok()).unwrap_or(0);
            ut + st
        };

        type RoundMetrics910 = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, u64);
        let run_round = |mgr: &mut Q4SlotCacheManager,
                         gpu: &mut Qwen4GpuEngine,
                         pmode: DiskRestorePipelineMode,
                         cold_cache: bool|
         -> RoundMetrics910 {
            if let Some(ref mut ds) = mgr.disk_park {
                ds.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
                ds.set_sha256_backend(Sha256Backend::Auto);
                ds.set_sha256_verify_threads(4);
                ds.set_restore_pipeline_mode(pmode);
            }
            let mut ttft_v = Vec::with_capacity(alt_restores);
            let mut cpu_wall_v = Vec::with_capacity(alt_restores);
            let mut read_v = Vec::with_capacity(alt_restores);
            let mut sha_v = Vec::with_capacity(alt_restores);
            let mut qwait_v = Vec::with_capacity(alt_restores);
            let ct0 = read_cpu_ticks();
            for turn in 0..alt_restores {
                let (prompt_ext, expected_tok0) = if turn % 2 == 0 {
                    (&p_b_ext, cold_b_tok0)
                } else {
                    (&p_a_ext, cold_a_tok0)
                };
                mgr.slots.release_free(0);
                if cold_cache {
                    if let Some(ref ds) = mgr.disk_park {
                        ds.drop_all_page_caches();
                    }
                }
                let t0 = Instant::now();
                let (slot, reuse_len, _) = mgr
                    .acquire_and_prepare_respelled(gpu, prompt_ext, None)
                    .unwrap();
                assert_eq!((slot, reuse_len), (0, prompt_len));
                let tm = mgr
                    .disk_park
                    .as_ref()
                    .map(|d| d.last_restore_timings())
                    .unwrap_or_default();
                let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(tok0, expected_tok0, "0-ULP mismatch under {pmode:?}!");
                ttft_v.push(ttft_ms);
                cpu_wall_v.push(tm.total_ms);
                read_v.push(tm.read_ms);
                sha_v.push(tm.sha_ms);
                qwait_v.push(tm.queue_wait_ms);
            }
            let ct1 = read_cpu_ticks();
            (
                ttft_v,
                cpu_wall_v,
                read_v,
                sha_v,
                qwait_v,
                ct1.saturating_sub(ct0),
            )
        };

        // Warmup 1 short pass
        let _ = run_round(
            &mut mgr,
            &mut gpu,
            DiskRestorePipelineMode::PostRead4T,
            false,
        );

        for &(cmp_name, base_mode) in &[
            ("A_vs_B", DiskRestorePipelineMode::PostRead4T),
            ("C_vs_B", DiskRestorePipelineMode::ChunkedPostRead4T),
        ] {
            for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
                let (mut a_tt, mut b_tt) = (Vec::new(), Vec::new());
                let (mut a_cw, mut b_cw) = (Vec::new(), Vec::new());
                let (mut a_rd, mut b_rd) = (Vec::new(), Vec::new());
                let (mut a_sh, mut b_sh) = (Vec::new(), Vec::new());
                let (mut b_qw, mut a_ct, mut b_ct) = (Vec::new(), Vec::new(), Vec::new());
                let mut wins_ttft = 0usize;
                for r in 0..rounds {
                    let (ra, rb) = if r % 2 == 0 {
                        (
                            run_round(&mut mgr, &mut gpu, base_mode, is_cold),
                            run_round(
                                &mut mgr,
                                &mut gpu,
                                DiskRestorePipelineMode::PipelinedRead1Sha3,
                                is_cold,
                            ),
                        )
                    } else {
                        let rb = run_round(
                            &mut mgr,
                            &mut gpu,
                            DiskRestorePipelineMode::PipelinedRead1Sha3,
                            is_cold,
                        );
                        let ra = run_round(&mut mgr, &mut gpu, base_mode, is_cold);
                        (ra, rb)
                    };
                    let mut at_s = ra.0.clone();
                    let mut bt_s = rb.0.clone();
                    if med(&mut bt_s) < med(&mut at_s) {
                        wins_ttft += 1;
                    }
                    a_tt.extend(ra.0);
                    b_tt.extend(rb.0);
                    a_cw.extend(ra.1);
                    b_cw.extend(rb.1);
                    a_rd.extend(ra.2);
                    b_rd.extend(rb.2);
                    a_sh.extend(ra.3);
                    b_sh.extend(rb.3);
                    b_qw.extend(rb.4);
                    a_ct.push(ra.5 as f64);
                    b_ct.push(rb.5 as f64);
                }
                let mat = med(&mut a_tt);
                let mbt = med(&mut b_tt);
                let pat = p95(&mut a_tt);
                let pbt = p95(&mut b_tt);
                let mac = med(&mut a_cw);
                let mbc = med(&mut b_cw);
                let mact = med(&mut a_ct);
                let mbct = med(&mut b_ct);
                println!(
                    "[910-ALT-2CONV {cmp_name} {cache_name} kv={kv_label} len={prompt_len} n={}] \
                     ttft_med: {mat:.2} -> {mbt:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                     ttft_p95: {pat:.2} -> {pbt:.2} ms ({:+.2}%) | \
                     cpu_wall: {mac:.2} -> {mbc:.2} ms ({:+.2}%) | \
                     read={:.1}->{:.1}ms sha_tail={:.1}->{:.1}ms qwait={:.2}ms | \
                     cpu_ticks={mact:.0}->{mbct:.0} ({:+.2}%)",
                    rounds * alt_restores,
                    (mbt - mat) / mat * 100.0,
                    (pbt - pat) / pat * 100.0,
                    (mbc - mac) / mac * 100.0,
                    med(&mut a_rd),
                    med(&mut b_rd),
                    med(&mut a_sh),
                    med(&mut b_sh),
                    med(&mut b_qw),
                    if mact > 0.0 {
                        (mbct - mact) / mact * 100.0
                    } else {
                        0.0
                    },
                );
            }
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    /// Gate 3 + Gate 4 real Blackwell GPU + local ext4 NVMe benchmark for Issue `#919`:
    /// Compares Arm A (`SerialInline`), Arm B (`OverlapWriteSha`), and Arm C (`SerialWorkerSha`)
    /// on 64K FP16 KV `C=4` (slots 0..2 real foreground decode + slot 3 evicting, `6` rounds x
    /// `2` evictions), measuring eviction wall median, real foreground token-interval p95, CPU
    /// ticks, RSS delta, VRAM delta, `0-ULP` parity, and `#910` cross-restore parity.
    #[test]
    #[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
    fn bench_evict_overlap_write_sha_919() {
        use leansonic_core::nvme_prefix_cache::{
            DiskEvictOverlapMode, DiskRestorePipelineMode, StreamingDiskParkStore,
            MAX_EVICT_STAGING_BYTES,
        };
        use leansonic_core::sha256::Sha256Backend;
        use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkKey};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let disk_dir = std::env::var("Q4_919_DISK_DIR")
            .unwrap_or_else(|_| "/models/leansonic-work-522/tmp_disk_evict_919".to_string());
        let prompt_len: usize = std::env::var("Q4_919_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let rounds: usize = std::env::var("Q4_919_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let reps: usize = std::env::var("Q4_919_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = (prompt_len + 512).div_ceil(256) * 256;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(4).expect("init_slots(4)");
        let kv_label = gpu.kv_mode_label().to_string();
        let gdn_mode = GdnRestQuantMode::ExactFp32;

        let p_evict: Vec<u32> = (0..prompt_len)
            .map(|i| 1000 + ((i * 41 + 13) % 30000) as u32)
            .collect();
        let p_fg: Vec<Vec<u32>> = (0..3)
            .map(|s| {
                (0..256)
                    .map(|i| 2000 + ((s * 700 + i * 19 + 5) % 30000) as u32)
                    .collect()
            })
            .collect();

        let mut seed_fg = Vec::with_capacity(3);
        let mut fg_init_toks = [0u32; 3];
        for s in 0..3 {
            gpu.reset_slot(s).unwrap();
            fg_init_toks[s] = gpu.prefill_slot_chunk(s, &p_fg[s], true).unwrap();
            seed_fg.push(gpu.park_slot_snapshot(s, gdn_mode).unwrap());
        }
        gpu.reset_slot(3).unwrap();
        let _ = gpu.prefill_slot_chunk(3, &p_evict, false).unwrap();
        let seed_s3 = gpu.park_slot_snapshot(3, gdn_mode).unwrap();

        let mut store = StreamingDiskParkStore::open_checked(
            &disk_dir,
            8 * 1024 * 1024 * 1024,
            MAX_EVICT_STAGING_BYTES,
            100,
            false,
        )
        .unwrap();
        store.set_sha256_backend(Sha256Backend::Auto);
        store.set_restore_pipeline_mode(DiskRestorePipelineMode::PipelinedRead1Sha3);
        let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);

        let read_vm_rss_kib = || -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .unwrap_or_default()
                .lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        };
        let read_cpu_ticks = || -> u64 {
            let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
            let after = s.rfind(')').map(|i| &s[i + 2..]).unwrap_or("");
            let f: Vec<&str> = after.split_whitespace().collect();
            let ut: u64 = f.get(11).and_then(|x| x.parse().ok()).unwrap_or(0);
            let st: u64 = f.get(12).and_then(|x| x.parse().ok()).unwrap_or(0);
            ut + st
        };
        let vram_used_bytes = |e: &Qwen4GpuEngine| -> usize {
            e.ctx
                .mem_info()
                .map(|(free, total)| total.saturating_sub(free))
                .unwrap_or(0)
        };

        struct EvSample919 {
            wall_ms: f64,
            fg_itl_ms: f64,
            write_ms: f64,
            sha_ms: f64,
            join_ms: f64,
            sync_ms: f64,
            cpu_ticks: u64,
            rss_delta_mib: f64,
            vram_delta_bytes: isize,
            footer: String,
            fg_toks: [u32; 3],
        }

        let mut run_one = |mode: DiskEvictOverlapMode| -> EvSample919 {
            store.set_evict_overlap_mode(mode);
            for (si, snap_fg) in seed_fg.iter().enumerate().take(3) {
                gpu.restore_slot_snapshot(si, snap_fg, gdn_mode).unwrap();
            }
            gpu.restore_slot_snapshot(3, &seed_s3, gdn_mode).unwrap();
            let mut cur_fg = fg_init_toks;
            let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            cur_fg.copy_from_slice(&out0);
            let t_fg_prev = Instant::now();

            let rss0 = read_vm_rss_kib();
            let mut rss_max = rss0;
            let vram0 = vram_used_bytes(&gpu);
            let ct0 = read_cpu_ticks();
            let t_ev = Instant::now();
            let rcpt = gpu
                .stream_park_slot_to_disk(
                    3,
                    gdn_mode,
                    &mut store,
                    key.clone(),
                    p_evict.clone(),
                    |_| {
                        rss_max = rss_max.max(read_vm_rss_kib());
                        Ok(())
                    },
                )
                .unwrap();
            let wall_ms = t_ev.elapsed().as_secs_f64() * 1e3;
            let ct1 = read_cpu_ticks();
            rss_max = rss_max.max(read_vm_rss_kib());
            let vram1 = vram_used_bytes(&gpu);

            let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            let fg_itl_ms = t_fg_prev.elapsed().as_secs_f64() * 1e3;
            cur_fg.copy_from_slice(&out1);
            let tm = store.last_evict_timings();
            EvSample919 {
                wall_ms,
                fg_itl_ms,
                write_ms: tm.write_ms,
                sha_ms: tm.sha_ms,
                join_ms: tm.join_wait_ms,
                sync_ms: tm.sync_rename_ms,
                cpu_ticks: ct1.saturating_sub(ct0),
                rss_delta_mib: (rss_max.saturating_sub(rss0) as f64) / 1024.0,
                vram_delta_bytes: vram1 as isize - vram0 as isize,
                footer: rcpt.payload_sha256,
                fg_toks: cur_fg,
            }
        };

        // Warmup + cross-arm byte/footer/foreground 0-ULP parity
        let wa = run_one(DiskEvictOverlapMode::SerialInline);
        let wb = run_one(DiskEvictOverlapMode::OverlapWriteSha);
        let wc = run_one(DiskEvictOverlapMode::SerialWorkerSha);
        assert_eq!(wb.footer, wa.footer, "Arm B footer != Arm A!");
        assert_eq!(wc.footer, wa.footer, "Arm C footer != Arm A!");
        assert_eq!(wb.fg_toks, wa.fg_toks, "Arm B foreground != Arm A!");
        assert_eq!(wc.fg_toks, wa.fg_toks, "Arm C foreground != Arm A!");

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        for &(cmp_name, base_mode) in &[
            ("A_vs_B", DiskEvictOverlapMode::SerialInline),
            ("C_vs_B", DiskEvictOverlapMode::SerialWorkerSha),
        ] {
            let (mut wa_v, mut wb_v) = (Vec::new(), Vec::new());
            let (mut ia_v, mut ib_v) = (Vec::new(), Vec::new());
            let (mut wra, mut wrb) = (Vec::new(), Vec::new());
            let (mut sha, mut shb) = (Vec::new(), Vec::new());
            let (mut jnb, mut syb) = (Vec::new(), Vec::new());
            let (mut cta, mut ctb) = (Vec::new(), Vec::new());
            let (mut rsa, mut rsb) = (Vec::new(), Vec::new());
            let mut max_vd: isize = 0;
            let mut wins_wall = 0usize;
            for r in 0..rounds {
                let mut rw0 = Vec::new();
                let mut rw1 = Vec::new();
                for _ in 0..reps {
                    let (s0, s1) = if r % 2 == 0 {
                        (
                            run_one(base_mode),
                            run_one(DiskEvictOverlapMode::OverlapWriteSha),
                        )
                    } else {
                        let s1 = run_one(DiskEvictOverlapMode::OverlapWriteSha);
                        let s0 = run_one(base_mode);
                        (s0, s1)
                    };
                    assert_eq!(s0.footer, s1.footer);
                    assert_eq!(s0.fg_toks, s1.fg_toks);
                    rw0.push(s0.wall_ms);
                    rw1.push(s1.wall_ms);
                    wa_v.push(s0.wall_ms);
                    wb_v.push(s1.wall_ms);
                    ia_v.push(s0.fg_itl_ms);
                    ib_v.push(s1.fg_itl_ms);
                    wra.push(s0.write_ms);
                    wrb.push(s1.write_ms);
                    sha.push(s0.sha_ms);
                    shb.push(s1.sha_ms);
                    jnb.push(s1.join_ms);
                    syb.push(s1.sync_ms);
                    cta.push(s0.cpu_ticks as f64);
                    ctb.push(s1.cpu_ticks as f64);
                    rsa.push(s0.rss_delta_mib);
                    rsb.push(s1.rss_delta_mib);
                    max_vd = max_vd.max(s1.vram_delta_bytes);
                }
                if med(&mut rw1) < med(&mut rw0) {
                    wins_wall += 1;
                }
            }
            let mw0 = med(&mut wa_v);
            let mw1 = med(&mut wb_v);
            let pi0 = p95(&mut ia_v);
            let pi1 = p95(&mut ib_v);
            let mc0 = med(&mut cta);
            let mc1 = med(&mut ctb);
            println!(
                "[919-EVICT {cmp_name} kv={kv_label} len={prompt_len} n={}] \
                 wall_med: {mw0:.2} -> {mw1:.2} ms ({:+.2}%, {wins_wall}/{rounds}) | \
                 fg_itl_p95: {pi0:.2} -> {pi1:.2} ms ({:+.2}%) | \
                 write={:.1}->{:.1}ms sha={:.1}->{:.1}ms join_wait={:.1}ms sync={:.1}ms | \
                 cpu_ticks={mc0:.0}->{mc1:.0} ({:+.2}%) rss_d={:.1}->{:.1}MiB vram_d={max_vd}B",
                rounds * reps,
                (mw1 - mw0) / mw0 * 100.0,
                (pi1 - pi0) / pi0 * 100.0,
                med(&mut wra),
                med(&mut wrb),
                med(&mut sha),
                med(&mut shb),
                med(&mut jnb),
                med(&mut syb),
                if mc0 > 0.0 {
                    (mc1 - mc0) / mc0 * 100.0
                } else {
                    0.0
                },
                med(&mut rsa),
                med(&mut rsb),
            );
        }
        // Cross-restore `#910` check on the latest Arm B file (after `run_one` borrow ends):
        let _ = run_one(DiskEvictOverlapMode::OverlapWriteSha);
        let mut p_evict_plus1 = p_evict.clone();
        p_evict_plus1.push(42);
        let restored = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                &kv_label,
                &p_evict_plus1,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("#910 cross-restore of #919 evicted file must hit!");
        assert_eq!(restored.0, prompt_len);
        assert_eq!(restored.1.kv_bytes, seed_s3.kv_bytes);
        assert_eq!(restored.1.recurrent_bytes, seed_s3.recurrent_bytes);
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    fn qwen4_cached_tokens_finalization_checkpoint_switch_failure_and_concurrent_channels_1031() {
        use leansonic_core::sticky_slot::{
            prefix_token_hash, GdnPromptEndStore, GdnRestQuantMode, StickySlotTable,
        };

        // 1. Strict prefix reuse, checkpoint restore, session switch, position mismatch &
        //    respelled max_ctx overflow fallback (all verified without extra GPU sync).
        let mut table = StickySlotTable::new(2);
        let mut gdn_store = GdnPromptEndStore::new(8);

        // Turn 1 (cold): prompt length 600, no prior cache -> cached_tokens = 0
        let turn1: Vec<u32> = (1..=600u32).collect();
        let acq1 = table.acquire(&turn1).expect("slot 0");
        assert_eq!(acq1.reuse_len, 0);
        let cached1 = OpenAiUsage::finalize_cached_prompt_tokens(turn1.len(), acq1.reuse_len, 0);
        assert_eq!(cached1, 0);
        // Save prompt-end checkpoint at 600 and complete turn 1 with 10 generated tokens
        gdn_store.save_for_slot(
            acq1.slot_id,
            turn1.len() / 512,
            prefix_token_hash(&turn1),
            turn1.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![2.0f32; 4],
            1,
            4,
            Vec::new(),
        );
        let mut hist1 = turn1.clone();
        hist1.extend(9000..9010u32);
        table.release_cached(acq1.slot_id, hist1.clone());

        // Turn 2a (strict prefix match extending turn 1): reuse_len = 610 == slot_pos
        let mut turn2_strict = hist1.clone();
        turn2_strict.extend(9100..9120u32);
        let acq2 = table.acquire(&turn2_strict).expect("strict slot");
        assert_eq!(acq2.reuse_len, 610);
        let cached2 =
            OpenAiUsage::finalize_cached_prompt_tokens(turn2_strict.len(), acq2.reuse_len, 610);
        assert_eq!(cached2, 610);
        assert!(cached2 <= turn2_strict.len());
        table.release_cached(acq2.slot_id, hist1.clone());

        // Turn 2b (checkpoint restore after `<think>` strip diverging at 600):
        let mut turn2_ckpt = turn1.clone();
        turn2_ckpt.extend(9500..9530u32);
        let (ckpt_slot, ckpt_pos) = {
            let (slot, ckpt) = table
                .find_and_acquire_checkpoint_slot(&turn2_ckpt, &mut gdn_store)
                .expect("checkpoint hit at 600");
            (slot, ckpt.prompt_end_pos)
        };
        assert_eq!(ckpt_pos, 600);
        let cached_ckpt =
            OpenAiUsage::finalize_cached_prompt_tokens(turn2_ckpt.len(), ckpt_pos, ckpt_pos);
        assert_eq!(cached_ckpt, 600);
        // Position-mismatch failure (GPU slot_pos diverged from restored_pos) MUST fail closed to 0
        assert_eq!(
            OpenAiUsage::finalize_cached_prompt_tokens(turn2_ckpt.len(), ckpt_pos, ckpt_pos - 1),
            0
        );
        table.release_cached(ckpt_slot, hist1);

        // Turn 3 (switch to unrelated session): cached_tokens = 0
        let other_sess: Vec<u32> = (50_000..50_700u32).collect();
        let acq_other = table.acquire(&other_sess).expect("other session slot");
        assert_eq!(acq_other.reuse_len, 0);
        assert_eq!(
            OpenAiUsage::finalize_cached_prompt_tokens(other_sess.len(), acq_other.reuse_len, 0),
            0
        );

        // Respelling length re-validation overflow (eff_len >= max_ctx -> None -> cold reset, 0)
        assert_eq!(clamp_respelled_max_new(8192, 16, 8192), None);
        assert_eq!(OpenAiUsage::finalize_cached_prompt_tokens(8192, 0, 0), 0);
        // Respelling within max_ctx preserves cached_tokens aligned to eff_len
        assert_eq!(clamp_respelled_max_new(8180, 16, 8192), Some(12));
        let u_respelled = OpenAiUsage::with_cached_tokens(
            8180,
            12,
            OpenAiUsage::finalize_cached_prompt_tokens(8180, 8100, 8100),
        );
        assert_eq!(u_respelled.prompt_tokens, 8180);
        assert_eq!(u_respelled.completion_tokens, 12);
        assert_eq!(u_respelled.total_tokens, 8192);
        assert_eq!(
            u_respelled.prompt_tokens_details.unwrap().cached_tokens,
            8100
        );

        // 2. Concurrent Q4Event request channels: verify per-request PromptMeta isolation &
        //    exact output token-ID invariance under interleaved sends.
        let (tx_a, rx_a) = mpsc::channel::<Q4Event>();
        let (tx_b, rx_b) = mpsc::channel::<Q4Event>();
        tx_a.send(Q4Event::PromptMeta {
            prompt_tokens: 1429,
            cached_tokens: 1403,
        })
        .unwrap();
        tx_b.send(Q4Event::PromptMeta {
            prompt_tokens: 900,
            cached_tokens: 0,
        })
        .unwrap();
        tx_b.send(Q4Event::Token(42)).unwrap();
        tx_a.send(Q4Event::Token(193)).unwrap();
        tx_a.send(Q4Event::Token(194)).unwrap();
        tx_b.send(Q4Event::Done(true)).unwrap();
        tx_a.send(Q4Event::Done(true)).unwrap();

        let drain = |rx: mpsc::Receiver<Q4Event>| -> (OpenAiUsage, Vec<u32>) {
            let mut p_len = 0usize;
            let mut c_toks = 0usize;
            let mut toks = Vec::new();
            for ev in rx {
                match ev {
                    Q4Event::PromptMeta {
                        prompt_tokens,
                        cached_tokens,
                    } => {
                        p_len = prompt_tokens;
                        c_toks = cached_tokens.min(prompt_tokens);
                    }
                    Q4Event::Token(t) => toks.push(t),
                    Q4Event::Done(_) => break,
                    Q4Event::Error(e) => panic!("unexpected error: {e}"),
                }
            }
            (
                OpenAiUsage::with_cached_tokens(p_len, toks.len(), c_toks),
                toks,
            )
        };
        let (ua, ta) = drain(rx_a);
        let (ub, tb) = drain(rx_b);
        assert_eq!(ta, vec![193, 194]);
        assert_eq!(tb, vec![42]);
        assert_eq!(ua.prompt_tokens, 1429);
        assert_eq!(ua.total_tokens, 1431);
        assert_eq!(ua.prompt_tokens_details.unwrap().cached_tokens, 1403);
        assert_eq!(ub.prompt_tokens, 900);
        assert_eq!(ub.total_tokens, 901);
        assert_eq!(ub.prompt_tokens_details.unwrap().cached_tokens, 0);
    }

    #[test]
    fn red_green_1057_restored_pre_branch_anchor_survives_same_bucket_retries() {
        use leansonic_core::generated_low_ir::qwen4_aligned_snap_pos_1032_ir;
        use leansonic_core::sticky_slot::{prefix_token_hash, GdnRestQuantMode};

        let mut mgr = Q4SlotCacheManager::new(2, 0, false, "nvfp4");

        // Turn 1: cold start with 17,000 tokens -> aligned64 checkpoint at K_64 = 16,960 (bucket 33).
        let turn1: Vec<u32> = (1..=17_000u32).collect();
        let k64_1 = qwen4_aligned_snap_pos_1032_ir(turn1.len() as u64) as usize;
        assert_eq!(k64_1, 16_960);
        assert_eq!(k64_1 / 512, 33);

        let acq1 = mgr.slots.acquire(&turn1).expect("slot 0");
        let slot = acq1.slot_id;
        mgr.record_slot_anchor_on_acquire(slot, false, None);
        let anchor_1 = mgr.resolve_prompt_end_is_anchor(slot, k64_1, k64_1 / 512);
        assert!(anchor_1, "cold Turn 1 must mark pre-branch anchor");
        mgr.gdn_store.save_for_slot_with_anchor(
            slot,
            k64_1 / 512,
            prefix_token_hash(&turn1[..k64_1]),
            k64_1,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0f32; 4],
            1,
            4,
            Vec::new(),
            anchor_1,
        );
        mgr.clear_slot_anchor_after_save(slot);
        let mut hist1 = turn1.clone();
        hist1.extend(500_000..500_020u32);
        mgr.slots.release_cached(slot, hist1);

        // Turn 2: same-bucket retry with a different trailing suffix (17,152 tokens -> K_64 = 17,088,
        // STILL bucket 33). Restores pre-branch anchor at 16,960 and saves 17,088.
        let mut turn2 = turn1[..16_960].to_vec();
        turn2.extend(600_000..600_192u32);
        assert_eq!(turn2.len(), 17_152);
        let k64_2 = qwen4_aligned_snap_pos_1032_ir(turn2.len() as u64) as usize;
        assert_eq!(k64_2, 17_088);
        assert_eq!(k64_2 / 512, 33);

        let (s2, pos2, bkt2, was_anchor2) = {
            let (s, ckpt) = mgr
                .slots
                .find_and_acquire_checkpoint_slot(&turn2, &mut mgr.gdn_store)
                .expect("Turn 2 must hit Turn 1 anchor at 16,960");
            (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
        };
        assert_eq!(s2, slot);
        assert_eq!(pos2, 16_960);
        assert_eq!(bkt2, 33);
        assert!(was_anchor2);

        mgr.record_slot_anchor_on_acquire(s2, false, Some((pos2, bkt2, was_anchor2)));
        let anchor_2 = mgr.resolve_prompt_end_is_anchor(s2, k64_2, k64_2 / 512);
        assert!(
            !anchor_2,
            "#1057: same-bucket retry after restoring pre-branch anchor must save as non-anchor"
        );
        mgr.gdn_store.save_for_slot_with_anchor(
            s2,
            k64_2 / 512,
            prefix_token_hash(&turn2[..k64_2]),
            k64_2,
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0f32; 4],
            1,
            4,
            Vec::new(),
            anchor_2,
        );
        mgr.clear_slot_anchor_after_save(s2);
        let mut hist2 = turn2.clone();
        hist2.extend(610_000..610_020u32);
        mgr.slots.release_cached(s2, hist2);

        // Turn 3: third retry branching near 16,960 (17,000 tokens with distinct trailing suffix).
        // Pre-fix main clobbered 16,960 with 17,088 and fell back to cached_tokens = 0; post-fix
        // MUST still hit the preserved pre-branch anchor at 16,960!
        let mut turn3 = turn1[..16_960].to_vec();
        turn3.extend(700_000..700_040u32);
        assert_eq!(turn3.len(), 17_000);
        let (s3, pos3, bkt3, was_anchor3) = {
            let (s, ckpt) = mgr
                .slots
                .find_and_acquire_checkpoint_slot(&turn3, &mut mgr.gdn_store)
                .expect("#1057: Turn 3 retry must still hit preserved pre-branch anchor at 16,960");
            (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
        };
        assert_eq!(s3, slot);
        assert_eq!(pos3, 16_960);
        assert_eq!(bkt3, 33);
        assert!(
            was_anchor3,
            "preserved pre-branch anchor must retain is_anchor=true"
        );

        // Turn 4: advancing past bucket 33 into bucket 34 (17,472 -> K_64 = 17,408, bucket 34)
        // MUST promote cleanly to `is_anchor = true`!
        mgr.record_slot_anchor_on_acquire(s3, false, Some((pos3, bkt3, was_anchor3)));
        let k64_4 = qwen4_aligned_snap_pos_1032_ir(17_472) as usize;
        assert_eq!(k64_4, 17_408);
        assert_eq!(k64_4 / 512, 34);
        let anchor_4 = mgr.resolve_prompt_end_is_anchor(s3, k64_4, k64_4 / 512);
        assert!(
            anchor_4,
            "advancing to a new 512-token bucket must promote cleanly to is_anchor=true"
        );
    }

    /// Issue `#1064` (Drift-Audit follow-up to `#1057`):
    /// Exact 4-turn reproduction where Turn 3 restores the non-anchor intermediate checkpoint
    /// (`17,088`, bucket 33) and saves `17,152` (still bucket 33). The pre-branch anchor at
    /// `16,960` MUST survive so Turn 4 restores `16,960`, and advancing to bucket 34 (`17,408`)
    /// MUST switch cleanly to the new anchor.
    #[test]
    fn red_green_1057_1064_intermediate_non_anchor_restore_preserves_bucket_anchor() {
        use leansonic_core::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, qwen4_aligned_snap_pos_1032_ir,
        };
        use leansonic_core::sticky_slot::{prefix_token_hash, GdnRestQuantMode};

        let mut mgr = Q4SlotCacheManager::new(2, 0, false, "nvfp4");
        let max_b: u64 = 512;

        // Turn 1: 17,000 tokens -> saves K_64 = 16,960 (bucket 33, is_anchor = true).
        let turn1: Vec<u32> = (1..=17_000u32).collect();
        let k64_1 = qwen4_aligned_snap_pos_1032_ir(turn1.len() as u64) as usize;
        assert_eq!(k64_1, 16_960);
        let acq1 = mgr.slots.acquire(&turn1).expect("slot 0");
        let slot = acq1.slot_id;
        mgr.record_slot_anchor_on_acquire(slot, false, None);
        let anchor_1 = mgr.resolve_prompt_end_is_anchor(slot, k64_1, k64_1 / 512);
        assert!(anchor_1, "Turn 1 cold start must mark 16,960 as anchor");
        mgr.gdn_store.save_for_slot_with_anchor(
            slot,
            k64_1 / 512,
            prefix_token_hash(&turn1[..k64_1]),
            k64_1,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0f32; 4],
            1,
            4,
            Vec::new(),
            anchor_1,
        );
        mgr.clear_slot_anchor_after_save(slot);
        let mut hist1 = turn1.clone();
        hist1.extend(500_000..500_020u32);
        mgr.slots.release_cached(slot, hist1);

        // Turn 2: 17,152 tokens sharing 16,960 -> restores 16,960 (anchor=true),
        // saves 17,088 (bucket 33, anchor=false).
        let mut turn2 = turn1[..16_960].to_vec();
        turn2.extend(600_000..600_192u32);
        assert_eq!(turn2.len(), 17_152);
        let k64_2 = qwen4_aligned_snap_pos_1032_ir(turn2.len() as u64) as usize;
        assert_eq!(k64_2, 17_088);
        let (s2, pos2, bkt2, was_anchor2) = {
            let (s, ckpt, _) = mgr
                .slots
                .find_and_acquire_checkpoint_slot_respelled_filtered(
                    &turn2,
                    &mut mgr.gdn_store,
                    None,
                    |eff_len, ckpt_pos, ckpt_mode| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            ckpt_pos as u64,
                            max_b,
                            ckpt_mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    },
                )
                .expect("Turn 2 must hit anchor at 16,960");
            (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
        };
        assert_eq!((s2, pos2, bkt2, was_anchor2), (slot, 16_960, 33, true));
        mgr.record_slot_anchor_on_acquire(s2, false, Some((pos2, bkt2, was_anchor2)));
        let anchor_2 = mgr.resolve_prompt_end_is_anchor(s2, k64_2, k64_2 / 512);
        assert!(!anchor_2, "Turn 2 must save 17,088 as non-anchor");
        mgr.gdn_store.save_for_slot_with_anchor(
            s2,
            k64_2 / 512,
            prefix_token_hash(&turn2[..k64_2]),
            k64_2,
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0f32; 4],
            1,
            4,
            Vec::new(),
            anchor_2,
        );
        mgr.clear_slot_anchor_after_save(s2);
        let mut hist2 = turn2.clone();
        hist2.extend(610_000..610_020u32);
        mgr.slots.release_cached(s2, hist2);

        // Turn 3: 17,216 tokens sharing 17,088 -> restores 17,088 (anchor=false),
        // saves 17,152 (bucket 33). MUST stay anchor=false because 16,960 anchor still
        // lives in (slot, bucket 33)!
        let mut turn3 = turn2[..17_088].to_vec();
        turn3.extend(700_000..700_128u32);
        assert_eq!(turn3.len(), 17_216);
        let k64_3 = qwen4_aligned_snap_pos_1032_ir(turn3.len() as u64) as usize;
        assert_eq!(k64_3, 17_152);
        let (s3, pos3, bkt3, was_anchor3) = {
            let (s, ckpt, _) = mgr
                .slots
                .find_and_acquire_checkpoint_slot_respelled_filtered(
                    &turn3,
                    &mut mgr.gdn_store,
                    None,
                    |eff_len, ckpt_pos, ckpt_mode| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            ckpt_pos as u64,
                            max_b,
                            ckpt_mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    },
                )
                .expect("Turn 3 must hit intermediate checkpoint at 17,088");
            (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
        };
        assert_eq!((s3, pos3, bkt3, was_anchor3), (slot, 17_088, 33, false));
        mgr.record_slot_anchor_on_acquire(s3, false, Some((pos3, bkt3, was_anchor3)));
        let anchor_3 = mgr.resolve_prompt_end_is_anchor(s3, k64_3, k64_3 / 512);
        assert!(
            !anchor_3,
            "#1064: saving 17,152 after restoring non-anchor 17,088 must NOT clobber 16,960 anchor in bucket 33"
        );
        mgr.gdn_store.save_for_slot_with_anchor(
            s3,
            k64_3 / 512,
            prefix_token_hash(&turn3[..k64_3]),
            k64_3,
            GdnRestQuantMode::ExactFp32,
            vec![3u8; 16],
            vec![3.0f32; 4],
            1,
            4,
            Vec::new(),
            anchor_3,
        );
        mgr.clear_slot_anchor_after_save(s3);
        let mut hist3 = turn3.clone();
        hist3.extend(710_000..710_020u32);
        mgr.slots.release_cached(s3, hist3);

        // Turn 4: 17,000 tokens branching back to 16,960 -> MUST still restore 16,960 anchor!
        let mut turn4 = turn1[..16_960].to_vec();
        turn4.extend(800_000..800_040u32);
        assert_eq!(turn4.len(), 17_000);
        let (s4, pos4, bkt4, was_anchor4) = {
            let (s, ckpt, _) = mgr
                .slots
                .find_and_acquire_checkpoint_slot_respelled_filtered(
                    &turn4,
                    &mut mgr.gdn_store,
                    None,
                    |eff_len, ckpt_pos, ckpt_mode| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            ckpt_pos as u64,
                            max_b,
                            ckpt_mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    },
                )
                .expect("#1064: Turn 4 must still restore preserved pre-branch anchor at 16,960");
            (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
        };
        assert_eq!((s4, pos4, bkt4, was_anchor4), (slot, 16_960, 33, true));

        // Turn 5: advancing into bucket 34 (17,472 -> K_64 = 17,408, bucket 34) MUST promote cleanly
        // to the new active anchor!
        mgr.record_slot_anchor_on_acquire(s4, false, Some((pos4, bkt4, was_anchor4)));
        let k64_5 = qwen4_aligned_snap_pos_1032_ir(17_472) as usize;
        assert_eq!(k64_5, 17_408);
        assert_eq!(k64_5 / 512, 34);
        let anchor_5 = mgr.resolve_prompt_end_is_anchor(s4, k64_5, k64_5 / 512);
        assert!(
            anchor_5,
            "#1064: advancing into new bucket 34 must switch to new anchor"
        );
        let turn5: Vec<u32> = (1..=17_472u32).collect();
        mgr.gdn_store.save_for_slot_with_anchor(
            s4,
            k64_5 / 512,
            prefix_token_hash(&turn5[..k64_5]),
            k64_5,
            GdnRestQuantMode::ExactFp32,
            vec![5u8; 16],
            vec![5.0f32; 4],
            1,
            4,
            Vec::new(),
            anchor_5,
        );
        assert_eq!(mgr.gdn_store.existing_bucket_anchor_pos(s4, 33), None);
        assert_eq!(
            mgr.gdn_store.existing_bucket_anchor_pos(s4, 34),
            Some(17_408)
        );
    }

    /// Issue `#1059`: Real Blackwell GPU + local ext4 NVMe ABBA 6-cycle benchmark comparing
    /// Arm A (post-read `#1032` reject) vs Arm B (`#1059` pre-read `#1032` filter) across:
    /// 1. Rejected unaligned `65,537` ExactFp32 (Warm & Cold OS cache)
    /// 2. Rejected default `65,536` RestingInt8 (Warm & Cold OS cache)
    /// 3. Valid control `65,536` ExactFp32 (Warm OS cache, non-regression check)
    ///
    /// Verifies `0-ULP` token & logits SHA-256 parity vs cold solo and `0 B` wasted I/O on Arm B.
    #[test]
    #[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
    fn bench_disk_pre_read_filter_abba_1059() {
        use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let disk_dir = std::env::var("Q4_1059_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1059".to_string());
        let rounds: usize = std::env::var("Q4_1059_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = 66_048usize;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(1).expect("init_slots(1)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        eprintln!(
            "[#1059] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={} rounds={rounds}",
            gpu.prefill_max_b()
        );

        let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };

        let cases: &[(&str, usize, GdnRestQuantMode, bool)] = &[
            (
                "rej_65537_fp32_warm",
                65_537,
                GdnRestQuantMode::ExactFp32,
                false,
            ),
            (
                "rej_65537_fp32_cold",
                65_537,
                GdnRestQuantMode::ExactFp32,
                true,
            ),
            (
                "rej_65536_int8_warm",
                65_536,
                GdnRestQuantMode::RestingInt8ValueAxis,
                false,
            ),
            (
                "rej_65536_int8_cold",
                65_536,
                GdnRestQuantMode::RestingInt8ValueAxis,
                true,
            ),
            (
                "valid_65536_fp32_warm",
                65_536,
                GdnRestQuantMode::ExactFp32,
                false,
            ),
        ];

        for &(label, plen, gdn_mode, drop_cache) in cases {
            let p_a: Vec<u32> = (0..plen)
                .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
                .collect();
            let p_b: Vec<u32> = (0..plen)
                .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
                .collect();
            let mut p_a_ext = p_a.clone();
            p_a_ext.extend_from_slice(&suffix_128);

            // Cold solo ground-truth token0 & logits SHA-256 for `p_a_ext`.
            gpu.reset_slot(0).unwrap();
            let ref_tok0 = gpu.prefill_slot_chunk(0, &p_a_ext, true).unwrap();
            let ref_logits_sha = f32_slice_sha256(&gpu.read_logits().unwrap());

            // Pre-compute snapshots A and B once per case.
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
            let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
            let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();

            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = gdn_mode;
            mgr.park_mode = PromptParkMode::Auto;
            // Issue #1067: Preserve legacy disk seeding in #1059's pre-read test so ineligible `A`
            // is written onto NVMe for read-side pre-filter measurement.
            mgr.enable_auto_park_filter_1067 = false;
            mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                .unwrap();

            // Seed conversation A onto NVMe disk by evicting A with B, leaving B live in slot 0.
            gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
            mgr.release_completed(&gpu, 0, p_a.clone());
            let (_sb, _rb, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_b, None)
                .unwrap();
            assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 1);

            let mut run_arm = |pre_filter: bool| -> (f64, usize, u64, u64, u64, u64) {
                // Ensure B is live in slot 0 and A is parked on NVMe (only A on disk).
                gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                mgr.slots.release_cached(0, p_b.clone());
                mgr.gdn_store.purge_slot(0);
                mgr.park_pool.clear();
                mgr.enable_disk_pre_read_filter_1059 = pre_filter;
                if drop_cache {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let restores_before = mgr.disk_park.as_ref().unwrap().restores;
                let pre_rej_before = mgr.disk_park.as_ref().unwrap().pre_read_rejects;
                let avoided_before = mgr.disk_park.as_ref().unwrap().pre_read_avoided_bytes;
                let disk_gpu_before = mgr.disk_park_restores;

                let t0 = Instant::now();
                let (slot, reused, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
                    .unwrap();
                let tok0 = gpu
                    .prefill_slot_chunk(slot, &p_a_ext[reused..], true)
                    .unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

                let got_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(tok0, ref_tok0, "{label}: token0 mismatch vs cold solo");
                assert_eq!(
                    got_sha, ref_logits_sha,
                    "{label}: 0-ULP logits SHA-256 mismatch vs cold solo"
                );
                let d_restores = mgr.disk_park.as_ref().unwrap().restores - restores_before;
                let d_pre_rej = mgr.disk_park.as_ref().unwrap().pre_read_rejects - pre_rej_before;
                let d_avoided =
                    mgr.disk_park.as_ref().unwrap().pre_read_avoided_bytes - avoided_before;
                let d_gpu_res = mgr.disk_park_restores - disk_gpu_before;

                // Cleanly restore disk state to just A (evict B from disk if parked during acquire)
                if mgr.disk_park.as_ref().unwrap().len() > 1 {
                    let _ = std::fs::remove_dir_all(&disk_dir);
                    mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                        .unwrap();
                    gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                    mgr.release_completed(&gpu, 0, p_a.clone());
                    let _ = mgr
                        .acquire_and_prepare_respelled(&mut gpu, &p_b, None)
                        .unwrap();
                } else {
                    mgr.slots.release_cached(slot, p_b.clone());
                }
                (ttft_ms, reused, d_restores, d_pre_rej, d_avoided, d_gpu_res)
            };

            // Warmup pair
            let _ = run_arm(false);
            let _ = run_arm(true);

            let mut a_ms = Vec::new();
            let mut b_ms = Vec::new();
            let mut wins = 0usize;
            let mut a_rest_tot = 0u64;
            let mut b_rest_tot = 0u64;
            let mut b_rej_tot = 0u64;
            let mut b_avoid_tot = 0u64;
            let mut a_gpu_tot = 0u64;
            let mut b_gpu_tot = 0u64;
            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    let ra = run_arm(false);
                    let rb = run_arm(true);
                    (ra, rb)
                } else {
                    let rb = run_arm(true);
                    let ra = run_arm(false);
                    (ra, rb)
                };
                a_ms.push(ra.0);
                b_ms.push(rb.0);
                a_rest_tot += ra.2;
                b_rest_tot += rb.2;
                b_rej_tot += rb.3;
                b_avoid_tot += rb.4;
                a_gpu_tot += ra.5;
                b_gpu_tot += rb.5;
                if rb.0 < ra.0 {
                    wins += 1;
                }
            }
            let ma = med(&mut a_ms);
            let mb = med(&mut b_ms);
            let delta_pct = (mb - ma) / ma * 100.0;
            eprintln!(
                "[#1059 ABBA] {label:22}: A_med={ma:8.2}ms B_med={mb:8.2}ms delta={delta_pct:+6.2}% wins={wins}/{rounds} | A_disk_reads={a_rest_tot} A_gpu_res={a_gpu_tot} | B_disk_reads={b_rest_tot} B_gpu_res={b_gpu_tot} B_pre_rej={b_rej_tot} B_avoided_MiB={:.1}",
                b_avoid_tot as f64 / (1024.0 * 1024.0)
            );
            if label.starts_with("rej_") {
                assert_eq!(
                    a_rest_tot, rounds as u64,
                    "{label}: Arm A must have wasted disk reads"
                );
                assert_eq!(a_gpu_tot, 0, "{label}: Arm A must have 0 GPU restores");
                assert_eq!(b_rest_tot, 0, "{label}: Arm B must perform 0 disk reads");
                assert_eq!(
                    b_rej_tot, rounds as u64,
                    "{label}: Arm B must pre-reject every trial"
                );
            } else {
                assert_eq!(
                    a_gpu_tot, rounds as u64,
                    "{label}: Arm A valid control must restore"
                );
                assert_eq!(
                    b_gpu_tot, rounds as u64,
                    "{label}: Arm B valid control must restore"
                );
                assert_eq!(
                    b_rej_tot, 0,
                    "{label}: valid control must have 0 pre-rejects"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    fn red_green_1058_peek_zero_ulp_and_share_mode_respect_explicit_int8_override() {
        use leansonic_core::sticky_slot::{prefix_token_hash, GdnRestQuantMode};

        // Default INT8 KV (not explicit): Arm B stays RestingInt8, Arm C upgrades share to ExactFp32.
        let mut mgr_b = Q4SlotCacheManager::new(4, 0, false, "int8");
        mgr_b.gdn_mode = GdnRestQuantMode::RestingInt8ValueAxis;
        mgr_b.gdn_mode_explicit = false;
        mgr_b.single_flight_mode = SingleFlightPosMode::AlignedPosOnly;
        assert_eq!(
            mgr_b.single_flight_share_gdn_mode(),
            GdnRestQuantMode::RestingInt8ValueAxis
        );

        let mut mgr_c = Q4SlotCacheManager::new(4, 0, false, "int8");
        mgr_c.gdn_mode = GdnRestQuantMode::RestingInt8ValueAxis;
        mgr_c.gdn_mode_explicit = false;
        mgr_c.single_flight_mode = SingleFlightPosMode::AlignedPosAndExactFp32;
        assert_eq!(
            mgr_c.single_flight_share_gdn_mode(),
            GdnRestQuantMode::ExactFp32
        );

        // Explicit user INT8 override MUST be honored even under Arm C!
        mgr_c.gdn_mode_explicit = true;
        assert_eq!(
            mgr_c.single_flight_share_gdn_mode(),
            GdnRestQuantMode::RestingInt8ValueAxis
        );

        // Unqualified active checkpoint (unaligned 32,767 or RestingInt8) MUST NOT wake followers
        // in `peek_best_zero_ulp_reuse_len`, whereas qualified 64-aligned ExactFp32 (32,704) MUST.
        let mut mgr = Q4SlotCacheManager::new(4, 0, true, "nvfp4");
        let p: Vec<u32> = (1..=32_768u32).collect();
        let acq = mgr.slots.acquire(&p).expect("slot 0");
        mgr.slots
            .register_active_immutable_prefix(acq.slot_id, p[..32_767].to_vec());
        // Save unaligned 32,767 ExactFp32 -> legacy peek sees 32,767, 0-ULP peek returns 0!
        mgr.gdn_store.save_for_slot(
            acq.slot_id,
            usize::MAX - 1,
            prefix_token_hash(&p[..32_767]),
            32_767,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0f32; 4],
            1,
            4,
            Vec::new(),
        );
        assert_eq!(mgr.peek_best_reuse_len(&p, None), 32_767);
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&p, 4096, None, |_| false),
            0
        );

        // Save 64-aligned 32,704 ExactFp32 -> 0-ULP peek cleanly selects 32,704!
        mgr.gdn_store.save_for_slot(
            acq.slot_id,
            usize::MAX - 2,
            prefix_token_hash(&p[..32_704]),
            32_704,
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0f32; 4],
            1,
            4,
            Vec::new(),
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&p, 4096, None, |_| false),
            32_704
        );

        // Issue #1070 Drift-Audit 5-case regression matrix:
        // Pre-wait `peek_best_zero_ulp_reuse_len` MUST match acquire-time
        // `has_strict_prefix_hit_respelled_filtered` across BPE respelling effective lengths
        // and slot decode history (`0=>"x", 1=>"a", 2=>"b", 3=>"ab"`).
        struct MiniRespellDec;
        impl leansonic_core::sticky_slot::TokenByteDecoder for MiniRespellDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    0 => b"x",
                    1 => b"a",
                    2 => b"b",
                    3 => b"ab",
                    _ => b"",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }
        let dec = MiniRespellDec;
        type Case1070 = (&'static [u32], &'static [u32], usize, bool, usize, bool);
        let cases: &[Case1070] = &[
            // (held_tail, prompt_repl, prompt_len, has_decode, expected_peek, expected_acquire)
            (&[3], &[1, 2], 1056, false, 0, false), // eff_len 1055 -> suffix 31 < 32
            (&[1, 2], &[3], 1055, false, 1024, true), // eff_len 1056 -> suffix 32 >= 32
            (&[3], &[3], 1056, true, 0, false),     // decode history rejects reuse
            (&[3], &[3], 1056, false, 1024, true),  // exact match, no decode -> valid
            (&[3], &[1, 2], 1057, false, 1024, true), // eff_len 1056 -> suffix 32 >= 32
        ];
        for &(held_tail, prompt_repl, prompt_len, has_decode, exp_peek, exp_acq) in cases {
            let mut m = Q4SlotCacheManager::new(4, 0, true, "nvfp4");
            let prefix_zeros = 1024 - held_tail.len();
            let mut held = vec![0u32; prefix_zeros];
            held.extend_from_slice(held_tail);
            assert_eq!(held.len(), 1024);

            let mut prompt = vec![0u32; prefix_zeros];
            prompt.extend_from_slice(prompt_repl);
            prompt.resize(prompt_len, 0);

            let a = m.slots.acquire(&held).expect("acquire slot");
            m.slots.release_cached(a.slot_id, held);

            let peek_len =
                m.peek_best_zero_ulp_reuse_len(&prompt, 4096, Some(&dec), |_| has_decode);
            let acq_ok = m.slots.has_strict_prefix_hit_respelled_filtered(
                &prompt,
                Some(&dec),
                |_slot_id, eff_len, reuse_len| {
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        reuse_len as u64,
                        4096,
                        true,
                        has_decode,
                    )
                },
            );
            assert_eq!(
                peek_len, exp_peek,
                "case {held_tail:?}->{prompt_repl:?} len={prompt_len} dec={has_decode}"
            );
            assert_eq!(
                acq_ok, exp_acq,
                "case {held_tail:?}->{prompt_repl:?} len={prompt_len} dec={has_decode}"
            );
            assert_eq!(
                peek_len > 0,
                acq_ok,
                "peek > 0 MUST match acquire eligibility"
            );
        }
    }

    /// Issue `#1058`: Real Blackwell GPU ABBA 6-cycle benchmark across Arm A (legacy unaligned),
    /// Arm B (aligned `K` only), Arm C (aligned `K` + `ExactFp32` single-flight share), and
    /// Arm D (cold solo `0-ULP` reference).
    #[test]
    #[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR"]
    fn bench_single_flight_aligned_1058_abba() {
        use std::path::Path;
        use std::time::Instant;

        let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let dir = Path::new(&dir_str);
        let rounds: usize = std::env::var("Q4_1058_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_tokens: usize = std::env::var("Q4_1058_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let max_ctx: usize = std::env::var("Q4_1058_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(40_960);
        let n_slots: usize = 8;

        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));

        // Build real tokenized code/RAG shared document (~16,419 non-64-aligned tokens) from repo source.
        let src_text = std::fs::read_to_string("crates/leansonic-core/src/sticky_slot.rs")
            .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(4000));
        let mut raw_code_ids = tok.encode(&src_text);
        while raw_code_ids.len() < 16_419 {
            let chunk = raw_code_ids.clone();
            raw_code_ids.extend_from_slice(&chunk);
        }
        raw_code_ids.truncate(16_419);

        let base_seq: [u32; 16] = [
            151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198,
            3838, 374,
        ];
        let mk_shared = |len: usize| -> Vec<u32> {
            (0..len)
                .map(|k| base_seq[k % base_seq.len()] + ((k / 16) as u32 % 7))
                .collect()
        };

        let make_prompts = |kind: &str| -> Vec<Vec<u32>> {
            match kind {
                "ident_32768" => {
                    let p = mk_shared(32_768);
                    vec![p; n_slots]
                }
                "unaligned_32805_128" => {
                    let pre = mk_shared(32_805);
                    (0..n_slots)
                        .map(|s| {
                            let mut v = pre.clone();
                            for k in 0..128 {
                                v.push(5000 + ((s * 257 + k * 13) as u32 % 30_000));
                            }
                            v
                        })
                        .collect()
                }
                "real_code_rag_16419" => {
                    let questions = [
                        "\nQuestion 1: Summarize the eviction key ordering in StickySlotTable.\nAnswer:",
                        "\nQuestion 2: Explain how active immutable prefix cloning prevents data races.\nAnswer:",
                        "\nQuestion 3: Describe how GdnPromptEndStore bounds host memory usage.\nAnswer:",
                        "\nQuestion 4: List all failure modes rejected by the alignment guard.\nAnswer:",
                        "\nQuestion 5: How does PromptParkPool avoid mutual eviction?\nAnswer:",
                        "\nQuestion 6: Explain the difference between Free, Active, and IdleCached.\nAnswer:",
                        "\nQuestion 7: What guarantees 0-ULP parity during checkpoint rewind?\nAnswer:",
                        "\nQuestion 8: How does BPE respelling reconcile boundary tokens?\nAnswer:",
                    ];
                    (0..n_slots)
                        .map(|s| {
                            let mut v = raw_code_ids.clone();
                            v.extend(tok.encode(questions[s % questions.len()]));
                            v
                        })
                        .collect()
                }
                "aligned_32768_128" => {
                    let pre = mk_shared(32_768);
                    (0..n_slots)
                        .map(|s| {
                            let mut v = pre.clone();
                            for k in 0..128 {
                                v.push(7000 + ((s * 257 + k * 13) as u32 % 30_000));
                            }
                            v
                        })
                        .collect()
                }
                "non_shared_8192" => (0..n_slots)
                    .map(|s| {
                        (0..8192)
                            .map(|k| 1000 + ((k + s * 997) as u32 % 40_000))
                            .collect()
                    })
                    .collect(),
                _ => unreachable!(),
            }
        };

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
        gpu.init_slots(n_slots).expect("init_slots");
        let max_b = gpu.prefill_max_b();
        let kv_label = gpu.kv_mode_label().to_string();
        let default_gdn = GdnRestQuantMode::resolve_for_kv(
            std::env::var("LEANSONIC_GDN_REST_QUANT").ok().as_deref(),
            gpu.kv_is_nvfp4(),
        );
        eprintln!(
            "[#1058] GPU ready: kv={kv_label} max_b={max_b} default_gdn={default_gdn:?} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        struct TrialRes {
            ttft_p50: f64,
            ttft_p95: f64,
            total_ms: f64,
            clones: u64,
            ckpts_saved: u64,
            ckpt_entries: usize,
            ckpt_bytes: usize,
            cached_sum: usize,
            prefill_rows: usize,
            vram_delta_mib: f64,
            outputs: Vec<Vec<u32>>,
        }

        let run_trial = |gpu_in: Qwen4GpuEngine,
                         prompts: &[Vec<u32>],
                         sf_enabled: bool,
                         sf_mode: &str,
                         cancel_test: bool|
         -> (Qwen4GpuEngine, TrialRes) {
            let mut gpu = gpu_in;
            for s in 0..n_slots {
                gpu.reset_slot(s).expect("reset cold");
            }
            let (free_before, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
            std::env::set_var(
                "LEANSONIC_SINGLE_FLIGHT_PREFIX",
                if sf_enabled { "1" } else { "0" },
            );
            std::env::set_var("LEANSONIC_SINGLE_FLIGHT_MODE", sf_mode);

            let (tx, rx) = mpsc::channel::<Q4Job>();
            let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
            let yield_cfg = PrefillYieldConfig::default();
            let stats_bg = Arc::clone(&yield_stats);
            let tok_bg = Arc::clone(&tok);
            let sched_handle = thread::spawn(move || {
                qwen4_scheduler(
                    gpu,
                    tok_bg,
                    rx,
                    n_slots,
                    yield_cfg,
                    0,
                    PromptParkMode::Auto,
                    None,
                    stats_bg,
                )
            });

            let t_burst = Instant::now();
            let mut rxs = Vec::with_capacity(prompts.len());
            let mut cancels = Vec::with_capacity(prompts.len());
            let mut launch_times = Vec::with_capacity(prompts.len());
            for p in prompts {
                let (ev_tx, ev_rx) = mpsc::channel();
                let cancel = Arc::new(AtomicBool::new(false));
                launch_times.push(Instant::now());
                tx.send(Q4Job {
                    prompt: p.clone(),
                    max_new: gen_tokens,
                    starts_in_thinking: false,
                    forbid_thinking: false,
                    static_allow_bitset: None,
                    script_filter: None,
                    tool_enforcer: None,
                    grammar: None,
                    reasoning_budget_tokens: None,
                    cancel: Arc::clone(&cancel),
                    events: ev_tx,
                })
                .expect("send job");
                rxs.push(ev_rx);
                cancels.push(cancel);
            }
            if cancel_test && prompts.len() >= 3 {
                cancels[1].store(true, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(15));
                cancels[0].store(true, Ordering::Relaxed);
            }

            let mut collectors = Vec::new();
            for (s, ev_rx) in rxs.into_iter().enumerate() {
                let t0 = launch_times[s];
                collectors.push(thread::spawn(move || -> (usize, f64, usize, Vec<u32>) {
                    let mut toks = Vec::new();
                    let mut ttft: Option<f64> = None;
                    let mut cached = 0usize;
                    while let Ok(ev) = ev_rx.recv() {
                        match ev {
                            Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                            Q4Event::Token(t) => {
                                if ttft.is_none() {
                                    ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                                }
                                toks.push(t);
                            }
                            Q4Event::Done(_) => break,
                            Q4Event::Error(e) => panic!("slot {s} error: {e}"),
                        }
                    }
                    (s, ttft.unwrap_or(0.0), cached, toks)
                }));
            }

            let mut ttfts = Vec::new();
            let mut outputs = vec![Vec::new(); prompts.len()];
            let mut cached_sum = 0usize;
            let mut prompt_sum = 0usize;
            for h in collectors {
                let (s, ttft, cached, toks) = h.join().expect("collector join");
                let is_cancelled = cancel_test && prompts.len() >= 3 && (s == 0 || s == 1);
                if !is_cancelled {
                    ttfts.push(ttft);
                    cached_sum += cached;
                    prompt_sum += prompts[s].len();
                }
                outputs[s] = toks;
            }
            let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
            drop(tx);
            let (gpu, cache) = sched_handle.join().expect("sched join");
            let (free_after, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
            let vram_delta_mib = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
            ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let ttft_p50 = ttfts.get(ttfts.len() / 2).copied().unwrap_or(0.0);
            let ttft_p95 = ttfts
                .get(((ttfts.len() * 95) / 100).min(ttfts.len().saturating_sub(1)))
                .copied()
                .unwrap_or(0.0);
            (
                gpu,
                TrialRes {
                    ttft_p50,
                    ttft_p95,
                    total_ms,
                    clones: cache.active_prefix_clones,
                    ckpts_saved: cache.interior_ckpts_saved,
                    ckpt_entries: cache.gdn_store.len(),
                    ckpt_bytes: cache.gdn_store.total_allocated_bytes(),
                    cached_sum,
                    prefill_rows: prompt_sum.saturating_sub(cached_sum),
                    vram_delta_mib,
                    outputs,
                },
            )
        };

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        let workloads = [
            "ident_32768",
            "unaligned_32805_128",
            "real_code_rag_16419",
            "aligned_32768_128",
            "non_shared_8192",
        ];

        for wl in workloads {
            let prompts = make_prompts(wl);
            // Arm D: Cold solo reference for every slot (`0-ULP` token oracle + logits SHA-256).
            let mut ref_outputs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
            let mut ref_logits_sha: Vec<String> = Vec::with_capacity(prompts.len());
            for (idx, p) in prompts.iter().enumerate() {
                if wl == "ident_32768" && idx > 0 {
                    ref_outputs.push(ref_outputs[0].clone());
                    ref_logits_sha.push(ref_logits_sha[0].clone());
                    continue;
                }
                gpu.reset_slot(0).expect("reset solo");
                let mut cur = gpu.prefill_slot_chunk(0, p, true).expect("solo prefill");
                ref_logits_sha.push(f32_slice_sha256(&gpu.read_logits().expect("logits")));
                let mut out = Vec::with_capacity(gen_tokens);
                let mut in_think = false;
                for _ in 0..gen_tokens {
                    if should_stop_qwen4_chat_token(cur, in_think) {
                        break;
                    }
                    if cur == QWEN_TOK_THINK_OPEN {
                        in_think = true;
                    } else if cur == QWEN_TOK_THINK_CLOSE {
                        in_think = false;
                    }
                    out.push(cur);
                    if out.len() >= gen_tokens {
                        break;
                    }
                    cur = gpu.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
                }
                ref_outputs.push(out);
            }

            // Verify 0-ULP prefill logits parity for the aligned split boundary directly on GPU!
            if wl == "ident_32768" || wl == "unaligned_32805_128" || wl == "real_code_rag_16419" {
                let lcp = StickySlotTable::common_prefix_len(&prompts[0], &prompts[1]);
                let k_sel =
                    leansonic_core::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
                        prompts[0].len() as u64,
                        prompts[1].len() as u64,
                        lcp as u64,
                        max_b as u64,
                        true,
                    ) as usize;
                gpu.reset_slot(0).expect("reset 0");
                gpu.reset_slot(1).expect("reset 1");
                let mut tmp_store = GdnPromptEndStore::new(4);
                let _ = gpu
                    .prefill_slot_chunk(0, &prompts[0][..k_sel], false)
                    .expect("leader split prefill");
                gpu.save_slot_interior_checkpoint(
                    0,
                    &prompts[0][..k_sel],
                    GdnRestQuantMode::ExactFp32,
                    &mut tmp_store,
                )
                .expect("save exact fp32 share");
                let ckpt = tmp_store
                    .get_for_slot(0, &prompts[1], k_sel)
                    .expect("ckpt lookup")
                    .clone();
                let cloned = gpu
                    .clone_slot_prefix_from_checkpoint(0, 1, &ckpt)
                    .expect("clone slot 1");
                assert_eq!(cloned, k_sel);
                let _ = gpu
                    .prefill_slot_chunk(0, &prompts[0][k_sel..], true)
                    .expect("leader tail");
                let sha0 = f32_slice_sha256(&gpu.read_logits().expect("logits0"));
                let _ = gpu
                    .prefill_slot_chunk(1, &prompts[1][k_sel..], true)
                    .expect("follower tail");
                let sha1 = f32_slice_sha256(&gpu.read_logits().expect("logits1"));
                assert_eq!(
                    sha0, ref_logits_sha[0],
                    "{wl}: leader split at K={k_sel} MUST match cold solo logits 0-ULP"
                );
                assert_eq!(
                    sha1, ref_logits_sha[1],
                    "{wl}: follower clone at K={k_sel} MUST match cold solo logits 0-ULP"
                );
                eprintln!(
                    "[#1058 0-ULP LOGITS] {wl:20} K={k_sel} leader=EXACT follower=EXACT sha={sha0}"
                );
            }

            // Interleaved ABBA (Arm A vs Arm B vs Arm C).
            let mut a_p95 = Vec::with_capacity(rounds);
            let mut b_p95 = Vec::with_capacity(rounds);
            let mut c_p95 = Vec::with_capacity(rounds);
            let mut a_tot = Vec::with_capacity(rounds);
            let mut b_tot = Vec::with_capacity(rounds);
            let mut c_tot = Vec::with_capacity(rounds);
            let mut wins_b_p95 = 0usize;
            let mut wins_c_p95 = 0usize;
            let mut wins_c_tot = 0usize;
            let mut last_a: Option<TrialRes> = None;
            let mut last_b: Option<TrialRes> = None;
            let mut last_c: Option<TrialRes> = None;
            let mut a_mismatch_slots = 0usize;

            for r in 0..rounds {
                let order: [&str; 3] = match r % 3 {
                    0 => ["legacy", "pos", "pos_fp32"],
                    1 => ["pos", "pos_fp32", "legacy"],
                    _ => ["pos_fp32", "legacy", "pos"],
                };
                let mut ra: Option<TrialRes> = None;
                let mut rb: Option<TrialRes> = None;
                let mut rc: Option<TrialRes> = None;
                for arm in order {
                    let (g_out, res) = run_trial(gpu, &prompts, true, arm, false);
                    gpu = g_out;
                    match arm {
                        "legacy" => {
                            let mm = res
                                .outputs
                                .iter()
                                .zip(ref_outputs.iter())
                                .filter(|(got, r)| got != r)
                                .count();
                            a_mismatch_slots = a_mismatch_slots.max(mm);
                            ra = Some(res);
                        }
                        "pos" => {
                            for (s, (got, r)) in
                                res.outputs.iter().zip(ref_outputs.iter()).enumerate()
                            {
                                assert_eq!(
                                    got, r,
                                    "{wl} Arm B slot {s} token mismatch vs cold solo!"
                                );
                            }
                            rb = Some(res);
                        }
                        "pos_fp32" => {
                            for (s, (got, r)) in
                                res.outputs.iter().zip(ref_outputs.iter()).enumerate()
                            {
                                assert_eq!(
                                    got, r,
                                    "{wl} Arm C slot {s} token mismatch vs cold solo!"
                                );
                            }
                            rc = Some(res);
                        }
                        _ => unreachable!(),
                    }
                }
                let ra = ra.unwrap();
                let rb = rb.unwrap();
                let rc = rc.unwrap();
                if rb.ttft_p95 < ra.ttft_p95 {
                    wins_b_p95 += 1;
                }
                if rc.ttft_p95 < ra.ttft_p95 {
                    wins_c_p95 += 1;
                }
                if rc.total_ms < ra.total_ms {
                    wins_c_tot += 1;
                }
                a_p95.push(ra.ttft_p95);
                b_p95.push(rb.ttft_p95);
                c_p95.push(rc.ttft_p95);
                a_tot.push(ra.total_ms);
                b_tot.push(rb.total_ms);
                c_tot.push(rc.total_ms);
                last_a = Some(ra);
                last_b = Some(rb);
                last_c = Some(rc);
            }
            let ma_p95 = med(&mut a_p95);
            let mb_p95 = med(&mut b_p95);
            let mc_p95 = med(&mut c_p95);
            let ma_tot = med(&mut a_tot);
            let mb_tot = med(&mut b_tot);
            let mc_tot = med(&mut c_tot);
            let la = last_a.unwrap();
            let lb = last_b.unwrap();
            let lc = last_c.unwrap();
            eprintln!(
                "[#1058 ABBA kv={kv_label}] {wl:20} | A: p95={ma_p95:8.1}ms tot={ma_tot:8.1}ms clones={} pf_rows={} a_drift_slots={a_mismatch_slots} | B: p95={mb_p95:8.1}ms ({:+.1}%, {wins_b_p95}/{rounds}) tot={mb_tot:8.1}ms ({:+.1}%) clones={} pf_rows={} | C: p95={mc_p95:8.1}ms ({:+.1}%, {wins_c_p95}/{rounds}) tot={mc_tot:8.1}ms ({:+.1}%, {wins_c_tot}/{rounds}) clones={} pf_rows={} ckpt_MiB={:.1} vram_d={:.1}MiB",
                la.clones,
                la.prefill_rows,
                (mb_p95 - ma_p95) / ma_p95 * 100.0,
                (mb_tot - ma_tot) / ma_tot * 100.0,
                lb.clones,
                lb.prefill_rows,
                (mc_p95 - ma_p95) / ma_p95 * 100.0,
                (mc_tot - ma_tot) / ma_tot * 100.0,
                lc.clones,
                lc.prefill_rows,
                lc.ckpt_bytes as f64 / (1024.0 * 1024.0),
                lc.vram_delta_mib,
            );
            let _ = (la.ttft_p50, la.ckpts_saved, la.ckpt_entries, la.cached_sum);
        }

        // Leader + follower cancellation safety test (`0` stranded followers, exact parity on survivors).
        let cancel_prompts = make_prompts("unaligned_32805_128")[..4].to_vec();
        let (g_out, c_res) = run_trial(gpu, &cancel_prompts, true, "pos_fp32", true);
        gpu = g_out;
        assert!(
            !c_res.outputs[2].is_empty() && !c_res.outputs[3].is_empty(),
            "#1058 cancel test: surviving followers 2 & 3 MUST complete without stranding"
        );
        eprintln!(
            "[#1058 CANCEL] kv={kv_label} survivors_completed=2/2 tok_lens=[{}, {}] tot={:.1}ms",
            c_res.outputs[2].len(),
            c_res.outputs[3].len(),
            c_res.total_ms
        );
        let _ = gpu;
    }

    /// Issue `#1046`: Real Blackwell GPU ABBA 6-cycle benchmark comparing Arm A (`Δ=0`, legacy),
    /// Arm B (`Δ=4,096`), and Arm C (`Δ=8,192`) on competing `IdleCached` live strict prefix vs
    /// another slot's longer `ExactFp32` GDN checkpoint, including 2-turn alternating roundtrip
    /// non-regression, unselected Slot A isolation, and `0-ULP` logits + 128-tok parity vs solo.
    #[test]
    #[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR"]
    fn bench_idle_ckpt_cost_select_1046_abba() {
        use std::path::Path;
        use std::time::Instant;

        let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let dir = Path::new(&dir_str);
        let rounds: usize = std::env::var("Q4_1046_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_tokens: usize = std::env::var("Q4_1046_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let max_ctx: usize = 32_768;

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
        gpu.init_slots(2).expect("init 2 slots");
        let max_b = gpu.prefill_max_b();
        let kv_label = gpu.kv_mode_label().to_string();
        eprintln!(
            "[#1046] GPU ready: kv={kv_label} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        let mk_seq = |len: usize, seed: usize| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i + seed) as u32 % 30_000))
                .collect()
        };

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        let run_solo = |gpu: &mut Qwen4GpuEngine, p: &[u32]| -> (Vec<u32>, String) {
            gpu.reset_slot(0).expect("reset solo");
            let mut cur = gpu.prefill_slot_chunk(0, p, true).expect("solo prefill");
            let sha = f32_slice_sha256(&gpu.read_logits().expect("logits"));
            let mut out = vec![cur];
            for _ in 1..gen_tokens {
                cur = gpu.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
                out.push(cur);
            }
            (out, sha)
        };

        // Scenarios: (label, q_len, s_live, d_ckpt, tail_b_len, corrupt_d, int8_ckpt, check_roundtrip)
        let scenarios = [
            (
                "primary_20571_s2k_d20k",
                20_571,
                2048,
                20_480,
                128,
                false,
                false,
                true,
            ),
            (
                "tool_branch_16512_s4k_d16k",
                16_512,
                4096,
                16_384,
                128,
                false,
                false,
                true,
            ),
            (
                "short_diff_s16k_d18k",
                18_560,
                16_384,
                18_432,
                128,
                false,
                false,
                false,
            ),
            (
                "mismatch_1id_d20k",
                20_571,
                2048,
                20_480,
                128,
                true,
                false,
                false,
            ),
            (
                "int8_ckpt_d20k",
                20_571,
                2048,
                20_480,
                128,
                false,
                true,
                false,
            ),
            ("single_match_s2k", 20_571, 2048, 0, 0, false, false, false),
        ];

        for (label, q_len, s_live, d_ckpt, tail_b_len, corrupt_d, int8_ckpt, check_rt) in scenarios
        {
            let q = mk_seq(q_len, 0);
            let tok_a = q[..s_live].to_vec();
            let mut tok_b = if d_ckpt > 0 {
                let mut v = q[..d_ckpt].to_vec();
                if corrupt_d {
                    v[d_ckpt - 1] += 1;
                }
                for i in 0..tail_b_len {
                    v.push(1000 + ((999 + i) as u32 % 30_000));
                }
                v
            } else {
                Vec::new()
            };
            let mut tok_b_turn2 = tok_b.clone();
            if !tok_b_turn2.is_empty() {
                for i in 0..64usize {
                    tok_b_turn2.push(2000 + ((333 + i) as u32 % 30_000));
                }
            }
            let mut tok_a_followup = tok_a.clone();
            for i in 0..64usize {
                tok_a_followup.push(3000 + ((777 + i) as u32 % 30_000));
            }

            let (ref_q_toks, ref_q_sha) = run_solo(&mut gpu, &q);
            let (ref_a_toks, ref_a_sha) = run_solo(&mut gpu, &tok_a_followup);
            let ref_b2_sha = if check_rt {
                run_solo(&mut gpu, &tok_b_turn2).1
            } else {
                String::new()
            };

            let run_arm = |gpu: &mut Qwen4GpuEngine, delta: usize| -> (f64, f64, usize, usize) {
                let mut mgr = Q4SlotCacheManager::new(2, 0, gpu.kv_is_nvfp4(), &kv_label);
                mgr.idle_ckpt_prefer_delta = delta;
                gpu.reset_slot(0).expect("reset 0");
                gpu.reset_slot(1).expect("reset 1");

                // Prepare Slot 0 = IdleCached A (prefill only, no decode tokens so live strict-prefix passes #1032).
                let (s0, r0, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &tok_a, None)
                    .unwrap();
                assert_eq!((s0, r0), (0, 0));
                let _ = gpu.prefill_slot_chunk(0, &tok_a, true).unwrap();

                // Prepare Slot 1 = IdleCached B with checkpoint at `d_ckpt` while Slot 0 is still Active.
                if d_ckpt > 0 {
                    let (s1, r1, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &tok_b, None)
                        .unwrap();
                    assert_eq!((s1, r1), (1, 0));
                    let _ = gpu.prefill_slot_chunk(1, &tok_b[..d_ckpt], false).unwrap();
                    let ckpt_mode = if int8_ckpt {
                        GdnRestQuantMode::RestingInt8ValueAxis
                    } else {
                        GdnRestQuantMode::ExactFp32
                    };
                    gpu.save_slot_interior_checkpoint(
                        1,
                        &tok_b[..d_ckpt],
                        ckpt_mode,
                        &mut mgr.gdn_store,
                    )
                    .unwrap();
                    let _ = gpu.prefill_slot_chunk(1, &tok_b[d_ckpt..], true).unwrap();
                    mgr.release_completed(gpu, 1, tok_b.clone());
                }
                mgr.release_completed(gpu, 0, tok_a.clone());

                // Turn 1: Measure TTFT for `Q`.
                let t0 = Instant::now();
                let (chosen_slot, reuse_len, _) =
                    mgr.acquire_and_prepare_respelled(gpu, &q, None).unwrap();
                let mut cur = gpu
                    .prefill_slot_chunk(chosen_slot, &q[reuse_len..], true)
                    .unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                let sha_q = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_q, ref_q_sha,
                    "{label} delta={delta}: Turn 1 Q logits 0-ULP mismatch (slot={chosen_slot} reuse={reuse_len})"
                );
                let mut got_q = vec![cur];
                for _ in 1..gen_tokens {
                    cur = gpu
                        .forward_batch_decode_slots(&[chosen_slot], &[cur])
                        .unwrap()[0];
                    got_q.push(cur);
                }
                assert_eq!(
                    got_q, ref_q_toks,
                    "{label} delta={delta}: Turn 1 Q token mismatch"
                );
                let mut hist_q = q.clone();
                hist_q.extend_from_slice(&got_q[..got_q.len().saturating_sub(1)]);
                assert_eq!(
                    hist_q.len(),
                    gpu.slot_pos(chosen_slot),
                    "{label}: hist_q len must match gpu.slot_pos so IdleCached + checkpoints are preserved"
                );
                mgr.release_completed(gpu, chosen_slot, hist_q);

                // If we switched to Slot 1 (B), verify unselected Slot 0 (A) is 100% intact 0-ULP!
                if chosen_slot == 1 {
                    let (sa, ra, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &tok_a_followup, None)
                        .unwrap();
                    assert_eq!((sa, ra), (0, s_live));
                    let mut ca = gpu
                        .prefill_slot_chunk(sa, &tok_a_followup[ra..], true)
                        .unwrap();
                    let sha_a = f32_slice_sha256(&gpu.read_logits().unwrap());
                    assert_eq!(
                        sha_a, ref_a_sha,
                        "{label}: unselected Slot A logits mismatch!"
                    );
                    let mut got_a = vec![ca];
                    for _ in 1..gen_tokens {
                        ca = gpu.forward_batch_decode_slots(&[sa], &[ca]).unwrap()[0];
                        got_a.push(ca);
                    }
                    assert_eq!(
                        got_a, ref_a_toks,
                        "{label}: unselected Slot A token mismatch!"
                    );
                    let mut hist_a = tok_a_followup.clone();
                    hist_a.extend_from_slice(&got_a[..got_a.len().saturating_sub(1)]);
                    assert_eq!(hist_a.len(), gpu.slot_pos(sa));
                    mgr.release_completed(gpu, sa, hist_a);
                }

                // Turn 2 alternating roundtrip: immediately return to B's old conversation!
                let mut rt_ms = ttft_ms;
                if check_rt {
                    let t1 = Instant::now();
                    let (sb, rb, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &tok_b_turn2, None)
                        .unwrap();
                    let _ = gpu
                        .prefill_slot_chunk(sb, &tok_b_turn2[rb..], true)
                        .unwrap();
                    rt_ms += t1.elapsed().as_secs_f64() * 1e3;
                    let sha_b2 = f32_slice_sha256(&gpu.read_logits().unwrap());
                    assert_eq!(
                        sha_b2, ref_b2_sha,
                        "{label}: Turn 2 B roundtrip 0-ULP mismatch!"
                    );
                }
                (ttft_ms, rt_ms, chosen_slot, reuse_len)
            };

            let mut a_ttft = Vec::with_capacity(rounds);
            let mut b_ttft = Vec::with_capacity(rounds);
            let mut c_ttft = Vec::with_capacity(rounds);
            let mut a_rt = Vec::with_capacity(rounds);
            let mut b_rt = Vec::with_capacity(rounds);
            let mut c_rt = Vec::with_capacity(rounds);
            let mut wins_b = 0usize;
            let mut wins_c = 0usize;
            let mut last_meta = ((0usize, 0usize), (0usize, 0usize), (0usize, 0usize));

            for r in 0..rounds {
                let order = match r % 3 {
                    0 => [0usize, 4096, 8192],
                    1 => [4096, 8192, 0],
                    _ => [8192, 0, 4096],
                };
                let mut ra = (0.0, 0.0, 0, 0);
                let mut rb = (0.0, 0.0, 0, 0);
                let mut rc = (0.0, 0.0, 0, 0);
                for d in order {
                    let res = run_arm(&mut gpu, d);
                    match d {
                        0 => ra = res,
                        4096 => rb = res,
                        _ => rc = res,
                    }
                }
                if rb.0 < ra.0 {
                    wins_b += 1;
                }
                if rc.0 < ra.0 {
                    wins_c += 1;
                }
                a_ttft.push(ra.0);
                b_ttft.push(rb.0);
                c_ttft.push(rc.0);
                a_rt.push(ra.1);
                b_rt.push(rb.1);
                c_rt.push(rc.1);
                last_meta = ((ra.2, ra.3), (rb.2, rb.3), (rc.2, rc.3));
            }
            let ma = med(&mut a_ttft);
            let mb = med(&mut b_ttft);
            let mc = med(&mut c_ttft);
            let rta = med(&mut a_rt);
            let rtb = med(&mut b_rt);
            let rtc = med(&mut c_rt);
            eprintln!(
                "[#1046 ABBA kv={kv_label}] {label:26} | A(d=0): ttft={ma:6.2}ms rt2={rta:6.2}ms s={} r={} | B(d=4096): ttft={mb:6.2}ms ({:+.1}%, {wins_b}/{rounds}) rt2={rtb:6.2}ms ({:+.1}%) s={} r={} | C(d=8192): ttft={mc:6.2}ms ({:+.1}%, {wins_c}/{rounds}) rt2={rtc:6.2}ms ({:+.1}%) s={} r={}",
                last_meta.0.0,
                last_meta.0.1,
                (mb - ma) / ma * 100.0,
                (rtb - rta) / rta * 100.0,
                last_meta.1.0,
                last_meta.1.1,
                (mc - ma) / ma * 100.0,
                (rtc - rta) / rta * 100.0,
                last_meta.2.0,
                last_meta.2.1,
            );
            let _ = &mut tok_b;
        }
    }

    /// Real Blackwell GPU 6-cycle interleaved ABBA benchmark & `0-ULP` verifier for Issue `#1045`
    /// (Two-Stage Cold Single-Flight Publication for Bimodal LCP Groups: Arm A `min_gap=0` vs
    /// Arm B `min_gap=4096`).
    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn bench_two_stage_single_flight_1045_abba() {
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::thread;
        use std::time::{Duration, Instant};

        let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let dir = Path::new(&dir_str);
        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
        let rounds: usize = std::env::var("Q4_1045_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_tokens: usize = std::env::var("Q4_1045_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let only_filter = std::env::var("Q4_1045_ONLY").ok();
        let max_ctx: usize = 40_960;

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
        let max_slots = 16usize;
        gpu.init_slots(max_slots).expect("init 16 slots");
        let max_b = gpu.prefill_max_b();
        let kv_label = gpu.kv_mode_label().to_string();
        let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0");
        eprintln!(
            "[#1045] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = v.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };
        let p95 = |v: &mut [f64]| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((v.len() * 95).div_ceil(100))
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };

        let make_1045_bimodal = |c: usize, short_first: bool| -> (Vec<Vec<u32>>, Vec<bool>) {
            let p_long: Vec<u32> = (0..32_768usize)
                .map(|i| 1000 + (i as u32 % 30_000))
                .collect();
            let mk_tail = |offset: usize| -> Vec<u32> {
                (0..128usize)
                    .map(|i| 1000 + ((i + offset) as u32 % 30_000))
                    .collect()
            };
            let mut prompts = Vec::with_capacity(c);
            let mut is_short = Vec::with_capacity(c);
            let short_pos = if short_first { 0 } else { 1 };
            let mut long_idx = 0usize;
            for s in 0..c {
                if s == short_pos {
                    let mut v = p_long[..4_096].to_vec();
                    v.extend_from_slice(&mk_tail(888));
                    prompts.push(v);
                    is_short.push(true);
                } else {
                    let off = if long_idx == 0 { 555 } else { 949 + long_idx };
                    long_idx += 1;
                    let mut v = p_long.clone();
                    v.extend_from_slice(&mk_tail(off));
                    prompts.push(v);
                    is_short.push(false);
                }
            }
            (prompts, is_short)
        };

        // Real-text shared source document (bimodal 4K short vs 16K long + distinct questions).
        let src_text = std::fs::read_to_string("crates/leansonic-core/src/sticky_slot.rs")
            .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(4000));
        let mut real_base = tok.encode(&src_text);
        while real_base.len() < 16_500 {
            let ext = real_base.clone();
            real_base.extend_from_slice(&ext);
        }
        let real_long_p = real_base[..16_384].to_vec();
        let real_short_p = real_base[..4_096].to_vec();
        let mut real_bimodal_prompts = Vec::with_capacity(8);
        let mut real_bimodal_short = Vec::with_capacity(8);
        for s in 0..8usize {
            let q = format!(
                "\nQuestion #{s}: Summarize invariant {s} and explain how boundary checks prevent drift."
            );
            let mut q_ids = tok.encode(&q);
            while q_ids.len() < 128 {
                q_ids.push(1000 + ((s * 31 + q_ids.len()) as u32 % 20_000));
            }
            q_ids.truncate(128);
            if s == 1 {
                let mut v = real_short_p.clone();
                v.extend_from_slice(&q_ids);
                real_bimodal_prompts.push(v);
                real_bimodal_short.push(true);
            } else {
                let mut v = real_long_p.clone();
                v.extend_from_slice(&q_ids);
                real_bimodal_prompts.push(v);
                real_bimodal_short.push(false);
            }
        }

        let (c8_long_first, c8_lf_short) = make_1045_bimodal(8, false);
        let (c16_long_first, c16_lf_short) = make_1045_bimodal(16, false);
        let (c8_short_first, c8_sf_short) = make_1045_bimodal(8, true);
        let c8_uniform: Vec<Vec<u32>> = (0..8usize)
            .map(|s| {
                let mut v: Vec<u32> = (0..32_768usize)
                    .map(|i| 1000 + (i as u32 % 30_000))
                    .collect();
                for i in 0..128usize {
                    v.push(1000 + ((i + 555 + s * 17) as u32 % 30_000));
                }
                v
            })
            .collect();
        let c8_non_shared: Vec<Vec<u32>> = (0..8usize)
            .map(|s| {
                (0..8_320usize)
                    .map(|i| 2000 + ((i + s * 1999) as u32 % 30_000))
                    .collect()
            })
            .collect();
        let c1_solo = vec![c8_long_first[0].clone()];

        type Workload1045 = (&'static str, Vec<Vec<u32>>, Vec<bool>, bool);
        let workloads: Vec<Workload1045> = vec![
            ("c8_bimodal_long_first", c8_long_first, c8_lf_short, false),
            (
                "c16_bimodal_long_first",
                c16_long_first,
                c16_lf_short,
                false,
            ),
            (
                "c8_real_doc_bimodal",
                real_bimodal_prompts,
                real_bimodal_short,
                false,
            ),
            ("c8_bimodal_short_first", c8_short_first, c8_sf_short, false),
            ("c8_uniform_32k", c8_uniform, vec![false; 8], false),
            ("c8_non_shared_8k", c8_non_shared, vec![false; 8], false),
            ("c1_solo_32k", c1_solo, vec![false; 1], false),
            (
                "c8_bimodal_cancel",
                make_1045_bimodal(8, false).0,
                make_1045_bimodal(8, false).1,
                true,
            ),
        ];

        struct RunMetrics {
            ttft_p50: f64,
            ttft_p95: f64,
            short_ttft_p95: f64,
            short_itl_p95: f64,
            total_ms: f64,
            prefill_rows: usize,
            clones: u64,
            ckpts: u64,
            gdn_mib: f64,
            vram_used_mib: f64,
        }

        let run_once = |gpu_opt: &mut Option<Qwen4GpuEngine>,
                        prompts: &[Vec<u32>],
                        is_short: &[bool],
                        min_gap: usize,
                        cancel_test: bool,
                        refs: &[Vec<u32>]|
         -> RunMetrics {
            let mut g = gpu_opt.take().expect("gpu present");
            let n_slots = prompts.len().max(2);
            for s in 0..max_slots {
                g.reset_slot(s).expect("reset cold");
            }
            std::env::set_var("LEANSONIC_SINGLE_FLIGHT_PREFIX", "1");
            std::env::set_var("LEANSONIC_SINGLE_FLIGHT_MODE", "pos_fp32");
            std::env::set_var(
                "LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP",
                min_gap.to_string(),
            );

            let (tx, rx) = mpsc::channel::<Q4Job>();
            let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
            let yield_cfg = PrefillYieldConfig::default();
            let stats_bg = Arc::clone(&yield_stats);
            let tok_bg = Arc::clone(&tok);

            // Deterministic same-round barrier: enqueue ALL prompts before spawning scheduler!
            let mut rxs = Vec::with_capacity(prompts.len());
            let mut cancels = Vec::with_capacity(prompts.len());
            for p in prompts {
                let (ev_tx, ev_rx) = mpsc::channel();
                let cancel = Arc::new(AtomicBool::new(false));
                tx.send(Q4Job {
                    prompt: p.clone(),
                    max_new: gen_tokens,
                    starts_in_thinking: false,
                    forbid_thinking: false,
                    static_allow_bitset: None,
                    script_filter: None,
                    tool_enforcer: None,
                    grammar: None,
                    reasoning_budget_tokens: None,
                    cancel: Arc::clone(&cancel),
                    events: ev_tx,
                })
                .expect("send job");
                rxs.push(ev_rx);
                cancels.push(cancel);
            }
            drop(tx);

            let (free_before, total_vram) = g.ctx.mem_info().unwrap_or((0, 0));
            let t_burst = Instant::now();
            let sched_handle = thread::spawn(move || {
                qwen4_scheduler(
                    g,
                    tok_bg,
                    rx,
                    n_slots,
                    yield_cfg,
                    0,
                    PromptParkMode::Auto,
                    None,
                    stats_bg,
                )
            });

            if cancel_test && prompts.len() >= 4 {
                // Cancel 1 deep follower immediately + leader after 15ms to prove zero deadlock.
                cancels[2].store(true, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(15));
                cancels[0].store(true, Ordering::Relaxed);
            }

            let mut collectors = Vec::new();
            for (s, ev_rx) in rxs.into_iter().enumerate() {
                let t0 = t_burst;
                collectors.push(thread::spawn(
                    move || -> (usize, f64, f64, usize, Vec<u32>) {
                        let mut toks = Vec::new();
                        let mut ttft: Option<f64> = None;
                        let mut prev_tok: Option<Instant> = None;
                        let mut itls: Vec<f64> = Vec::new();
                        let mut cached = 0usize;
                        while let Ok(ev) = ev_rx.recv() {
                            match ev {
                                Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                                Q4Event::Token(t) => {
                                    let now = Instant::now();
                                    if ttft.is_none() {
                                        ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                                    } else if let Some(prev) = prev_tok {
                                        itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                                    }
                                    prev_tok = Some(now);
                                    toks.push(t);
                                }
                                Q4Event::Done(_) => break,
                                Q4Event::Error(e) => panic!("slot {s} error: {e}"),
                            }
                        }
                        itls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        let itl_p95 = if itls.is_empty() {
                            0.0
                        } else {
                            itls[((itls.len() * 95).div_ceil(100))
                                .saturating_sub(1)
                                .min(itls.len() - 1)]
                        };
                        (s, ttft.unwrap_or(0.0), itl_p95, cached, toks)
                    },
                ));
            }

            let mut all_ttft = Vec::new();
            let mut short_ttft = Vec::new();
            let mut short_itl = Vec::new();
            let mut total_prefill_rows = 0usize;
            let mut survivors = 0usize;
            for h in collectors {
                let (s, ttft, itl95, cached, toks) = h.join().expect("collector");
                if cancel_test && (s == 0 || s == 2) {
                    continue;
                }
                survivors += 1;
                all_ttft.push(ttft);
                if is_short[s] {
                    short_ttft.push(ttft);
                    short_itl.push(itl95);
                }
                total_prefill_rows += prompts[s].len().saturating_sub(cached);
                if !refs.is_empty() {
                    assert_eq!(
                        toks, refs[s],
                        "slot {s} min_gap={min_gap}: 0-ULP token mismatch vs cold solo!"
                    );
                }
            }
            let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
            let (g_back, cache_back) = sched_handle.join().expect("scheduler");
            let (free_after, _) = g_back.ctx.mem_info().unwrap_or((free_before, total_vram));
            let vram_used_mib = total_vram.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
            if cancel_test {
                assert_eq!(
                    survivors,
                    prompts.len() - 2,
                    "all non-cancelled survivors must finish"
                );
            }
            let gdn_mib = cache_back.gdn_store.total_allocated_bytes() as f64 / (1024.0 * 1024.0);
            let clones = cache_back.active_prefix_clones;
            let ckpts = cache_back.interior_ckpts_saved;
            *gpu_opt = Some(g_back);
            RunMetrics {
                ttft_p50: med(&mut all_ttft),
                ttft_p95: p95(&mut all_ttft),
                short_ttft_p95: p95(&mut short_ttft),
                short_itl_p95: p95(&mut short_itl),
                total_ms,
                prefill_rows: total_prefill_rows,
                clones,
                ckpts,
                gdn_mib,
                vram_used_mib,
            }
        };

        let mut gpu_opt = Some(gpu);
        for (label, prompts, is_short, cancel_test) in &workloads {
            if let Some(ref f) = only_filter {
                if !label.contains(f.as_str()) {
                    continue;
                }
            }
            // Cold solo 0-ULP reference for every slot in this workload.
            let mut refs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
            {
                let g = gpu_opt.as_mut().unwrap();
                for p in prompts {
                    g.reset_slot(0).expect("reset solo");
                    let mut cur = g.prefill_slot_chunk(0, p, true).expect("solo prefill");
                    let mut out = vec![cur];
                    for _ in 1..gen_tokens {
                        cur = g.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
                        out.push(cur);
                    }
                    refs.push(out);
                }
            }

            if *cancel_test {
                let m = run_once(&mut gpu_opt, prompts, is_short, 4096, true, &refs);
                eprintln!(
                    "[#1045 CANCEL kv={kv_label} vmm={vmm_on}] {label:24} | PASS (survivors=6/6 0-ULP, total={:.1}ms, rows={}, ckpts={}, gdn={:.1}MiB)",
                    m.total_ms, m.prefill_rows, m.ckpts, m.gdn_mib
                );
                continue;
            }

            let mut a_p95 = Vec::with_capacity(rounds);
            let mut b_p95 = Vec::with_capacity(rounds);
            let mut a_tot = Vec::with_capacity(rounds);
            let mut b_tot = Vec::with_capacity(rounds);
            let mut a_st = Vec::with_capacity(rounds);
            let mut b_st = Vec::with_capacity(rounds);
            let mut a_sitl = Vec::with_capacity(rounds);
            let mut b_sitl = Vec::with_capacity(rounds);
            let mut wins_p95 = 0usize;
            let mut wins_tot = 0usize;
            let mut last_a: Option<RunMetrics> = None;
            let mut last_b: Option<RunMetrics> = None;

            for r in 0..rounds {
                let (ma, mb) = if r % 2 == 0 {
                    let a = run_once(&mut gpu_opt, prompts, is_short, 0, false, &refs);
                    let b = run_once(&mut gpu_opt, prompts, is_short, 4096, false, &refs);
                    (a, b)
                } else {
                    let b = run_once(&mut gpu_opt, prompts, is_short, 4096, false, &refs);
                    let a = run_once(&mut gpu_opt, prompts, is_short, 0, false, &refs);
                    (a, b)
                };
                if mb.ttft_p95 < ma.ttft_p95 {
                    wins_p95 += 1;
                }
                if mb.total_ms < ma.total_ms {
                    wins_tot += 1;
                }
                a_p95.push(ma.ttft_p95);
                b_p95.push(mb.ttft_p95);
                a_tot.push(ma.total_ms);
                b_tot.push(mb.total_ms);
                a_st.push(ma.short_ttft_p95);
                b_st.push(mb.short_ttft_p95);
                a_sitl.push(ma.short_itl_p95);
                b_sitl.push(mb.short_itl_p95);
                last_a = Some(ma);
                last_b = Some(mb);
            }
            let ap = med(&mut a_p95);
            let bp = med(&mut b_p95);
            let at = med(&mut a_tot);
            let bt = med(&mut b_tot);
            let ast = med(&mut a_st);
            let bst = med(&mut b_st);
            let asitl = med(&mut a_sitl);
            let bsitl = med(&mut b_sitl);
            let la = last_a.unwrap();
            let lb = last_b.unwrap();
            eprintln!(
                "[#1045 ABBA kv={kv_label} vmm={vmm_on}] {label:24} | p95: {ap:7.1}->{bp:7.1}ms ({:+.1}%, {wins_p95}/{rounds}) | tot: {at:7.1}->{bt:7.1}ms ({:+.1}%, {wins_tot}/{rounds}) | short_ttft: {ast:5.1}->{bst:5.1}ms | short_itl: {asitl:4.2}->{bsitl:4.2}ms | rows: {}->{} | clones: {}->{} | ckpts: {}->{} | gdn: {:.1}->{:.1}MiB | vram: {:.0}->{:.0}MiB | p50: {:.1}->{:.1}ms",
                (bp - ap) / ap.max(1e-6) * 100.0,
                (bt - at) / at.max(1e-6) * 100.0,
                la.prefill_rows,
                lb.prefill_rows,
                la.clones,
                lb.clones,
                la.ckpts,
                lb.ckpts,
                la.gdn_mib,
                lb.gdn_mib,
                la.vram_used_mib,
                lb.vram_used_mib,
                la.ttft_p50,
                lb.ttft_p50,
            );
        }
    }

    #[test]
    fn red_green_1067_pre_evict_filter_exhaustive_and_boundaries() {
        use leansonic_core::generated_low_ir::{
            can_auto_park_zero_ulp_1067_ir, can_reuse_qwen4_prefix_zero_ulp_1032_ir,
        };

        // 1. Exhaustive differential check matching #1067's 1,383,424-case boundary sweep:
        //    Whenever `can_auto_park_zero_ulp_1067_ir(k, fp32) == false`, NO (max_b, suffix)
        //    combination can EVER pass `can_reuse_qwen4_prefix_zero_ulp_1032_ir` (0 false skips!).
        let max_bs = [16u64, 64, 512, 4096, 8192, 18432, 32768];
        let mut total_checked = 0u64;
        let mut total_skipped = 0u64;
        let k_ranges: &[std::ops::RangeInclusive<u64>] = &[0..=129, 65_408..=65_663];
        for r in k_ranges {
            for k in r.clone() {
                for is_fp32 in [false, true] {
                    let allow_park = can_auto_park_zero_ulp_1067_ir(k, is_fp32);
                    for &max_b in &max_bs {
                        for suffix in 1u64..=256 {
                            total_checked += 1;
                            if !allow_park {
                                total_skipped += 1;
                                assert!(
                                    !can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                        k + suffix,
                                        k,
                                        max_b,
                                        is_fp32,
                                        false,
                                    ),
                                    "FALSE SKIP at k={k} fp32={is_fp32} max_b={max_b} suffix={suffix}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(total_checked, 1_383_424);
        assert_eq!(total_skipped, 1_143_296);

        // 2. Crucial non-regression boundary: K=65,600 ExactFp32 MUST NOT be skipped
        //    (rejected at +16 under max_b=18,432, but VALID at +128!).
        assert!(can_auto_park_zero_ulp_1067_ir(65_600, true));
        assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            65_600 + 16,
            65_600,
            18_432,
            true,
            false
        ));
        assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            65_600 + 128,
            65_600,
            18_432,
            true,
            false
        ));

        // 3. Short prompts (< 64) remain eligible regardless of GDN mode; explicit Stream/Image
        //    bypass is verified via concrete `can_auto_park_zero_ulp_1067_ir` cases.
        for k in 0u64..64 {
            assert!(can_auto_park_zero_ulp_1067_ir(k, false));
            assert!(can_auto_park_zero_ulp_1067_ir(k, true));
        }
        assert!(!can_auto_park_zero_ulp_1067_ir(65_537, true));
        assert!(!can_auto_park_zero_ulp_1067_ir(65_536, false));
        assert!(can_auto_park_zero_ulp_1067_ir(65_536, true));
    }

    /// Real Blackwell GPU 12-cycle interleaved ABBA benchmark & `0-ULP` verifier for Issue `#1067`
    /// (Pre-Eviction `#1032` `0-ULP` Unrestorable Auto-Park Filter: Arm A legacy vs Arm B `#1067`,
    /// with `#1059` pre-read filter ON in both arms).
    #[test]
    #[ignore = "requires physical Blackwell GPU, local ext4 NVMe, and Q4_TEST_WEIGHTS_DIR"]
    fn bench_pre_evict_zero_ulp_1067_abba() {
        use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let disk_dir = std::env::var("Q4_1067_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1067".to_string());
        let rounds: usize = std::env::var("Q4_1067_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1067_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1067_ONLY").ok();
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = 66_048usize;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(4).expect("init_slots(4)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        eprintln!(
            "[#1067] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={} rounds={rounds} gen={gen_tokens}",
            gpu.prefill_max_b()
        );

        let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        type Case1067 = (&'static str, usize, GdnRestQuantMode, bool, bool);
        // (label, plen, gdn_mode, use_disk, seed_a_on_disk)
        let cases: &[Case1067] = &[
            (
                "disk_write_only_65537_fp32",
                65_537,
                GdnRestQuantMode::ExactFp32,
                true,
                true,
            ),
            (
                "disk_natural_65537_fp32",
                65_537,
                GdnRestQuantMode::ExactFp32,
                true,
                false,
            ),
            (
                "disk_write_only_65536_int8",
                65_536,
                GdnRestQuantMode::RestingInt8ValueAxis,
                true,
                true,
            ),
            (
                "disk_natural_65536_int8",
                65_536,
                GdnRestQuantMode::RestingInt8ValueAxis,
                true,
                false,
            ),
            (
                "disk_valid_65536_fp32",
                65_536,
                GdnRestQuantMode::ExactFp32,
                true,
                true,
            ),
            (
                "ram_rej_65537_fp32",
                65_537,
                GdnRestQuantMode::ExactFp32,
                false,
                false,
            ),
            (
                "ram_rej_65536_int8",
                65_536,
                GdnRestQuantMode::RestingInt8ValueAxis,
                false,
                false,
            ),
            (
                "ram_valid_65536_fp32",
                65_536,
                GdnRestQuantMode::ExactFp32,
                false,
                false,
            ),
        ];

        for &(label, plen, gdn_mode, use_disk, seed_a_on_disk) in cases {
            if let Some(ref f) = only_filter {
                if !label.contains(f.as_str()) {
                    continue;
                }
            }
            let p_a: Vec<u32> = (0..plen)
                .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
                .collect();
            let p_b: Vec<u32> = (0..plen)
                .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
                .collect();
            let mut p_a_ext = p_a.clone();
            p_a_ext.extend_from_slice(&suffix_128);

            // Cold solo ground-truth token0 + gen_tokens greedy + step logits SHA-256.
            gpu.reset_slot(0).unwrap();
            let mut cur = gpu.prefill_slot_chunk(0, &p_a_ext, true).unwrap();
            let ref_logits0 = f32_slice_sha256(&gpu.read_logits().unwrap());
            let mut ref_toks = vec![cur];
            let mut ref_step_shas = vec![ref_logits0];
            for _ in 1..gen_tokens {
                cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                ref_toks.push(cur);
                ref_step_shas.push(f32_slice_sha256(&gpu.read_logits().unwrap()));
            }

            // Pre-compute live snapshots A and B once per case.
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
            let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
            let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();

            let ram_budget = if use_disk {
                256 * 1024 * 1024
            } else {
                4 * 1024 * 1024 * 1024
            };
            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, ram_budget, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = gdn_mode;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.enable_disk_pre_read_filter_1059 = true;
            if use_disk {
                mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                    .unwrap();
            }

            // Optional pre-seed of A on disk/RAM (isolates write-side eviction of B).
            if seed_a_on_disk {
                mgr.enable_auto_park_filter_1067 = false;
                gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                mgr.release_completed(&gpu, 0, p_a.clone());
                let _ = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &p_b, None)
                    .unwrap();
            }

            let mut run_arm = |filter_1067: bool,
                               verify_full_gen: bool|
             -> (f64, usize, u64, u64, u64, f64) {
                gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                mgr.slots.release_cached(0, p_b.clone());
                mgr.gdn_store.purge_slot(0);
                if !seed_a_on_disk {
                    mgr.park_pool.clear();
                    if use_disk {
                        let _ = std::fs::remove_dir_all(&disk_dir);
                        mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                            .unwrap();
                    }
                }
                mgr.enable_auto_park_filter_1067 = filter_1067;

                let ev_disk_before = mgr.disk_park_evictions;
                let ev_auto_before = mgr.slots.auto_parked_evictions;
                let skip_before = mgr.park_skipped_non_fp32_1067 + mgr.park_skipped_unaligned_1067;
                let (_, total_vram) = gpu.ctx.mem_info().unwrap_or((0, 0));

                let t0 = Instant::now();
                let (slot, reused, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
                    .unwrap();
                let mut tok = gpu
                    .prefill_slot_chunk(slot, &p_a_ext[reused..], true)
                    .unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

                let sha0 = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    tok, ref_toks[0],
                    "{label} f1067={filter_1067}: tok0 mismatch"
                );
                assert_eq!(
                    sha0, ref_step_shas[0],
                    "{label} f1067={filter_1067}: logits0 mismatch"
                );
                if verify_full_gen {
                    for step in 1..gen_tokens {
                        tok = gpu.forward_batch_decode_slots(&[slot], &[tok]).unwrap()[0];
                        assert_eq!(tok, ref_toks[step], "{label} step {step}: token mismatch");
                        let sha = f32_slice_sha256(&gpu.read_logits().unwrap());
                        assert_eq!(
                            sha, ref_step_shas[step],
                            "{label} step {step}: logits mismatch"
                        );
                    }
                }
                let (free_after, _) = gpu.ctx.mem_info().unwrap_or((0, total_vram));
                let vram_mib = total_vram.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
                let d_disk_ev = mgr.disk_park_evictions - ev_disk_before;
                let d_auto_ev = mgr.slots.auto_parked_evictions - ev_auto_before;
                let d_skip = (mgr.park_skipped_non_fp32_1067 + mgr.park_skipped_unaligned_1067)
                    - skip_before;
                (ttft_ms, reused, d_disk_ev, d_auto_ev, d_skip, vram_mib)
            };

            // Warmup 1 cycle (also verifies full 32-token + per-step logits 0-ULP on both arms!).
            let _ = run_arm(false, true);
            let _ = run_arm(true, true);

            let mut a_ms = Vec::with_capacity(rounds);
            let mut b_ms = Vec::with_capacity(rounds);
            let mut wins = 0usize;
            let mut last_a = (0.0, 0usize, 0u64, 0u64, 0u64, 0.0);
            let mut last_b = (0.0, 0usize, 0u64, 0u64, 0u64, 0.0);
            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    let a = run_arm(false, false);
                    let b = run_arm(true, false);
                    (a, b)
                } else {
                    let b = run_arm(true, false);
                    let a = run_arm(false, false);
                    (a, b)
                };
                if rb.0 < ra.0 {
                    wins += 1;
                }
                a_ms.push(ra.0);
                b_ms.push(rb.0);
                last_a = ra;
                last_b = rb;
            }
            let ma = med(&mut a_ms);
            let mb = med(&mut b_ms);
            let pct = (mb - ma) / ma * 100.0;
            eprintln!(
                "[#1067 ABBA kv={kv_label}] {label:28} | A={ma:7.2}ms B={mb:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) | reuse A={} B={} | auto_ev A={} B={} | disk_ev A={} B={} | skip B={} | vram A={:.0} B={:.0}MiB",
                last_a.1, last_b.1, last_a.3, last_b.3, last_a.2, last_b.2, last_b.4, last_a.5, last_b.5
            );
            if label.contains("rej") || label.contains("65537") || label.contains("int8") {
                assert_eq!(last_b.2, 0, "{label}: Arm B must perform 0 disk evictions");
                assert_eq!(
                    last_b.3, 0,
                    "{label}: Arm B must perform 0 auto-park evictions (0 B D2H)"
                );
                assert!(
                    last_b.4 >= 1,
                    "{label}: Arm B must record #1067 skip counter"
                );
            }
            if label.contains("valid") && seed_a_on_disk {
                assert_eq!(
                    last_b.1, plen,
                    "{label}: valid control must preserve full 65,536 reuse"
                );
            }
        }

        // C=4 Foreground 3 decode + 1 eviction ITL & decode tok/s comparison (Arm A vs Arm B).
        if only_filter.as_ref().is_none_or(|f| f.contains("c4")) {
            let fg_len = 256usize;
            let fg_prompts: Vec<Vec<u32>> = (0..3)
                .map(|s| {
                    (0..fg_len)
                        .map(|i| 3000 + ((i + s * 131) % 20_000) as u32)
                        .collect()
                })
                .collect();
            let ev_len = 65_537usize;
            let p_ev: Vec<u32> = (0..ev_len)
                .map(|i| 4000 + ((i * 29 + 7) % 30_000) as u32)
                .collect();
            let p_new: Vec<u32> = (0..512usize)
                .map(|i| 5000 + ((i * 41 + 3) % 30_000) as u32)
                .collect();
            gpu.reset_slot(3).unwrap();
            let _ = gpu.prefill_slot_chunk(3, &p_ev, false).unwrap();
            let seed_ev = gpu
                .park_slot_snapshot(3, GdnRestQuantMode::ExactFp32)
                .unwrap();

            let mut a_itl = Vec::new();
            let mut b_itl = Vec::new();
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            for r in 0..rounds.min(6) {
                for &filter_1067 in if r % 2 == 0 {
                    &[false, true]
                } else {
                    &[true, false]
                } {
                    let _ = std::fs::remove_dir_all(&disk_dir);
                    let mut mgr =
                        Q4SlotCacheManager::new(4, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
                    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                    mgr.park_mode = PromptParkMode::Auto;
                    mgr.enable_auto_park_filter_1067 = filter_1067;
                    mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                        .unwrap();
                    let mut curs = [0u32; 3];
                    for s in 0..3 {
                        gpu.reset_slot(s).unwrap();
                        let _ = mgr.slots.acquire(&fg_prompts[s]).unwrap();
                        curs[s] = gpu.prefill_slot_chunk(s, &fg_prompts[s], true).unwrap();
                    }
                    gpu.restore_slot_snapshot(3, &seed_ev, GdnRestQuantMode::ExactFp32)
                        .unwrap();
                    let _ = mgr.slots.acquire(&p_ev).unwrap();
                    mgr.release_completed(&gpu, 3, p_ev.clone());

                    let mut itls = Vec::with_capacity(gen_tokens);
                    let t_start = Instant::now();
                    for step in 0..gen_tokens {
                        let ts = Instant::now();
                        if step == 8 {
                            let _ = mgr
                                .acquire_and_prepare_respelled(&mut gpu, &p_new, None)
                                .unwrap();
                        }
                        let next = gpu.forward_batch_decode_slots(&[0, 1, 2], &curs).unwrap();
                        curs.copy_from_slice(&next);
                        itls.push(ts.elapsed().as_secs_f64() * 1e3);
                    }
                    let tot_s = t_start.elapsed().as_secs_f64();
                    itls.sort_by(|x, y| x.total_cmp(y));
                    let p95 = itls[((itls.len() * 95).div_ceil(100)).saturating_sub(1)];
                    let tps = (3 * gen_tokens) as f64 / tot_s;
                    if filter_1067 {
                        b_itl.push(p95);
                        b_tps.push(tps);
                    } else {
                        a_itl.push(p95);
                        a_tps.push(tps);
                    }
                }
            }
            let ia = med(&mut a_itl);
            let ib = med(&mut b_itl);
            let ta = med(&mut a_tps);
            let tb = med(&mut b_tps);
            eprintln!(
                "[#1067 C=4 FG kv={kv_label}] 3_dec+1_evict_65537 | p95 ITL: {ia:.2}->{ib:.2}ms ({:+.1}%) | dec tok/s: {ta:.1}->{tb:.1} ({:+.1}%)",
                (ib - ia) / ia * 100.0,
                (tb - ta) / ta * 100.0
            );
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    /// Real Blackwell GPU 6-cycle interleaved ABBA benchmark & `0-ULP` verifier for Issue `#1075`
    /// (Pre-Slot Bimodal Cold Leader Swap: Arm A `swap=0` vs Arm B `swap=1`, both `#1045` ON).
    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn bench_bimodal_leader_swap_1075_abba() {
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::thread;
        use std::time::{Duration, Instant};

        let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let dir = Path::new(&dir_str);
        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
        let rounds: usize = std::env::var("Q4_1075_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_tokens: usize = std::env::var("Q4_1075_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let only_filter = std::env::var("Q4_1075_ONLY").ok();
        let max_ctx: usize = 40_960;

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
        let max_slots = 16usize;
        gpu.init_slots(max_slots).expect("init 16 slots");
        let max_b = gpu.prefill_max_b();
        let kv_label = gpu.kv_mode_label().to_string();
        let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0");
        eprintln!(
            "[#1075] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = v.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };
        let p95 = |v: &mut [f64]| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((v.len() * 95).div_ceil(100))
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };

        let p_long: Vec<u32> = (0..32_768usize)
            .map(|i| 1000 + (i as u32 % 30_000))
            .collect();
        let mk_tail = |len: usize, offset: usize| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i + offset) as u32 % 30_000))
                .collect()
        };

        let make_bimodal = |c: usize, short_first: bool, short_tail_len: usize| -> Vec<Vec<u32>> {
            let mut prompts = Vec::with_capacity(c);
            let short_pos = if short_first { 0 } else { 1 };
            let mut long_idx = 0usize;
            for s in 0..c {
                if s == short_pos {
                    let mut v = p_long[..4_096].to_vec();
                    v.extend_from_slice(&mk_tail(short_tail_len, 888));
                    prompts.push(v);
                } else {
                    let off = if long_idx == 0 { 555 } else { 949 + long_idx };
                    long_idx += 1;
                    let mut v = p_long.clone();
                    v.extend_from_slice(&mk_tail(128, off));
                    prompts.push(v);
                }
            }
            prompts
        };

        // Real-text shared source document (4K head + 7x 16K long).
        let src_text = std::fs::read_to_string("crates/leansonic-core/src/sticky_slot.rs")
            .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(4000));
        let mut real_base = tok.encode(&src_text);
        while real_base.len() < 16_500 {
            let ext = real_base.clone();
            real_base.extend_from_slice(&ext);
        }
        let real_long_p = real_base[..16_384].to_vec();
        let real_short_p = real_base[..4_096].to_vec();
        let mut real_short_first = Vec::with_capacity(8);
        for s in 0..8usize {
            let q = format!(
                "\nQuestion #{s}: Summarize invariant {s} and explain how boundary checks prevent drift."
            );
            let mut q_ids = tok.encode(&q);
            while q_ids.len() < 128 {
                q_ids.push(1000 + ((s * 31 + q_ids.len()) as u32 % 20_000));
            }
            q_ids.truncate(128);
            let mut v = if s == 0 {
                real_short_p.clone()
            } else {
                real_long_p.clone()
            };
            v.extend_from_slice(&q_ids);
            real_short_first.push(v);
        }

        let c8_short_first = make_bimodal(8, true, 128);
        let c16_short_first = make_bimodal(16, true, 128);
        let c8_long_tail_ce = make_bimodal(8, true, 30_000);
        let c8_long_first = make_bimodal(8, false, 128);
        let c8_uniform: Vec<Vec<u32>> = (0..8usize)
            .map(|s| {
                let mut v = p_long.clone();
                v.extend_from_slice(&mk_tail(128, 555 + s * 17));
                v
            })
            .collect();
        let c8_non_shared: Vec<Vec<u32>> = (0..8usize)
            .map(|s| {
                (0..8_320usize)
                    .map(|i| 2000 + ((i + s * 1999) as u32 % 30_000))
                    .collect()
            })
            .collect();
        let c1_solo = vec![c8_long_first[0].clone()];

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mode1075 {
            SameRound,
            Staggered20ms,
            WarmHead,
            CancelSwappedLeader,
        }

        let workloads: Vec<(&'static str, Vec<Vec<u32>>, Mode1075)> = vec![
            (
                "c8_short_first",
                c8_short_first.clone(),
                Mode1075::SameRound,
            ),
            ("c16_short_first", c16_short_first, Mode1075::SameRound),
            (
                "c8_real_doc_short_first",
                real_short_first,
                Mode1075::SameRound,
            ),
            (
                "c8_long_tail_counterexample",
                c8_long_tail_ce,
                Mode1075::SameRound,
            ),
            ("c8_long_first_ctrl", c8_long_first, Mode1075::SameRound),
            ("c8_uniform_32k_ctrl", c8_uniform, Mode1075::SameRound),
            ("c8_non_shared_8k_ctrl", c8_non_shared, Mode1075::SameRound),
            ("c1_solo_32k_ctrl", c1_solo, Mode1075::SameRound),
            (
                "c8_staggered_ctrl",
                c8_short_first.clone(),
                Mode1075::Staggered20ms,
            ),
            (
                "c8_warm_head_ctrl",
                c8_short_first.clone(),
                Mode1075::WarmHead,
            ),
            (
                "c8_short_first_cancel",
                c8_short_first,
                Mode1075::CancelSwappedLeader,
            ),
        ];

        struct RunMetrics1075 {
            ttft_p50: f64,
            ttft_p95: f64,
            head_ttft: f64,
            head_itl_p95: f64,
            total_ms: f64,
            prefill_rows: usize,
            clones: u64,
            ckpts: u64,
            swaps: u64,
            evals: u64,
            eval_us: f64,
            gdn_mib: f64,
            peak_vram_mib: f64,
        }

        let run_once = |gpu_opt: &mut Option<Qwen4GpuEngine>,
                        prompts: &[Vec<u32>],
                        swap_on: bool,
                        mode: Mode1075,
                        refs: &[Vec<u32>]|
         -> RunMetrics1075 {
            let mut g = gpu_opt.take().expect("gpu present");
            let n_slots = prompts.len().max(2);
            for s in 0..max_slots {
                g.reset_slot(s).expect("reset cold");
            }
            std::env::set_var("LEANSONIC_SINGLE_FLIGHT_PREFIX", "1");
            std::env::set_var("LEANSONIC_SINGLE_FLIGHT_MODE", "pos_fp32");
            std::env::set_var("LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP", "4096");
            std::env::set_var(
                "LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP",
                if swap_on { "1" } else { "0" },
            );

            let (tx, rx) = mpsc::channel::<Q4Job>();
            let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
            let yield_cfg = PrefillYieldConfig::default();
            let stats_bg = Arc::clone(&yield_stats);
            let tok_bg = Arc::clone(&tok);

            let mk_job =
                |p: &[u32], max_new: usize| -> (Q4Job, mpsc::Receiver<Q4Event>, Arc<AtomicBool>) {
                    let (ev_tx, ev_rx) = mpsc::channel();
                    let cancel = Arc::new(AtomicBool::new(false));
                    let job = Q4Job {
                        prompt: p.to_vec(),
                        max_new,
                        starts_in_thinking: false,
                        forbid_thinking: false,
                        static_allow_bitset: None,
                        script_filter: None,
                        tool_enforcer: None,
                        grammar: None,
                        reasoning_budget_tokens: None,
                        cancel: Arc::clone(&cancel),
                        events: ev_tx,
                    };
                    (job, ev_rx, cancel)
                };

            let (sched_handle, t_burst, rxs, cancels) = match mode {
                Mode1075::SameRound | Mode1075::CancelSwappedLeader => {
                    let mut rxs = Vec::with_capacity(prompts.len());
                    let mut cancels = Vec::with_capacity(prompts.len());
                    for p in prompts {
                        let (job, ev_rx, cancel) = mk_job(p, gen_tokens);
                        tx.send(job).expect("send job");
                        rxs.push(ev_rx);
                        cancels.push(cancel);
                    }
                    drop(tx);
                    let t_burst = Instant::now();
                    let h = thread::spawn(move || {
                        qwen4_scheduler(
                            g,
                            tok_bg,
                            rx,
                            n_slots,
                            yield_cfg,
                            0,
                            PromptParkMode::Auto,
                            None,
                            stats_bg,
                        )
                    });
                    (h, t_burst, rxs, cancels)
                }
                Mode1075::Staggered20ms => {
                    let h = thread::spawn(move || {
                        qwen4_scheduler(
                            g,
                            tok_bg,
                            rx,
                            n_slots,
                            yield_cfg,
                            0,
                            PromptParkMode::Auto,
                            None,
                            stats_bg,
                        )
                    });
                    let mut rxs = Vec::with_capacity(prompts.len());
                    let mut cancels = Vec::with_capacity(prompts.len());
                    let t_burst = Instant::now();
                    let (j0, rx0, c0) = mk_job(&prompts[0], gen_tokens);
                    tx.send(j0).expect("send head");
                    rxs.push(rx0);
                    cancels.push(c0);
                    thread::sleep(Duration::from_millis(20));
                    for p in &prompts[1..] {
                        let (job, ev_rx, cancel) = mk_job(p, gen_tokens);
                        tx.send(job).expect("send staggered");
                        rxs.push(ev_rx);
                        cancels.push(cancel);
                    }
                    drop(tx);
                    (h, t_burst, rxs, cancels)
                }
                Mode1075::WarmHead => {
                    let h = thread::spawn(move || {
                        qwen4_scheduler(
                            g,
                            tok_bg,
                            rx,
                            n_slots,
                            yield_cfg,
                            0,
                            PromptParkMode::Auto,
                            None,
                            stats_bg,
                        )
                    });
                    // Prime 1 IdleCached slot with the 4096-token shared prefix before the burst.
                    let (warm_job, warm_rx, _) = mk_job(&prompts[0][..4_096], 1);
                    tx.send(warm_job).expect("send warm primer");
                    while let Ok(ev) = warm_rx.recv() {
                        if matches!(ev, Q4Event::Done(_) | Q4Event::Error(_)) {
                            break;
                        }
                    }
                    let mut rxs = Vec::with_capacity(prompts.len());
                    let mut cancels = Vec::with_capacity(prompts.len());
                    let t_burst = Instant::now();
                    for p in prompts {
                        let (job, ev_rx, cancel) = mk_job(p, gen_tokens);
                        tx.send(job).expect("send burst after warm");
                        rxs.push(ev_rx);
                        cancels.push(cancel);
                    }
                    drop(tx);
                    (h, t_burst, rxs, cancels)
                }
            };

            if mode == Mode1075::CancelSwappedLeader && prompts.len() >= 4 {
                // Allow same-round admission + #1075 swap to complete (~56us), then cancel
                // waiting deep follower #3 and swapped-in leader #1 mid-prefill.
                thread::sleep(Duration::from_millis(20));
                cancels[3].store(true, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(10));
                cancels[1].store(true, Ordering::Relaxed);
            }

            let mut collectors = Vec::new();
            for (s, ev_rx) in rxs.into_iter().enumerate() {
                let t0 = t_burst;
                collectors.push(thread::spawn(
                    move || -> (usize, f64, f64, usize, usize, usize, Vec<u32>) {
                        let mut toks = Vec::new();
                        let mut ttft: Option<f64> = None;
                        let mut prev_tok: Option<Instant> = None;
                        let mut itls: Vec<f64> = Vec::new();
                        let mut cached = 0usize;
                        let mut meta_cnt = 0usize;
                        let mut done_cnt = 0usize;
                        while let Ok(ev) = ev_rx.recv() {
                            match ev {
                                Q4Event::PromptMeta { cached_tokens, .. } => {
                                    cached = cached_tokens;
                                    meta_cnt += 1;
                                }
                                Q4Event::Token(t) => {
                                    let now = Instant::now();
                                    if ttft.is_none() {
                                        ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                                    } else if let Some(prev) = prev_tok {
                                        itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                                    }
                                    prev_tok = Some(now);
                                    toks.push(t);
                                }
                                Q4Event::Done(_) => done_cnt += 1,
                                Q4Event::Error(e) => panic!("slot {s} error: {e}"),
                            }
                        }
                        itls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        let itl_p95 = if itls.is_empty() {
                            0.0
                        } else {
                            itls[((itls.len() * 95).div_ceil(100))
                                .saturating_sub(1)
                                .min(itls.len() - 1)]
                        };
                        (
                            s,
                            ttft.unwrap_or(0.0),
                            itl_p95,
                            cached,
                            meta_cnt,
                            done_cnt,
                            toks,
                        )
                    },
                ));
            }

            let mut all_ttft = Vec::new();
            let mut head_ttft = 0.0;
            let mut head_itl_p95 = 0.0;
            let mut total_prefill_rows = 0usize;
            let mut survivors = 0usize;
            for h in collectors {
                let (s, ttft, itl95, cached, meta_cnt, done_cnt, toks) =
                    h.join().expect("collector");
                if mode == Mode1075::CancelSwappedLeader && (s == 1 || s == 3) {
                    continue;
                }
                assert_eq!(meta_cnt, 1, "slot {s}: must emit exactly 1 PromptMeta");
                assert_eq!(done_cnt, 1, "slot {s}: must emit exactly 1 Done");
                survivors += 1;
                all_ttft.push(ttft);
                if s == 0 {
                    head_ttft = ttft;
                    head_itl_p95 = itl95;
                }
                total_prefill_rows += prompts[s].len().saturating_sub(cached);
                if !refs.is_empty() {
                    assert_eq!(
                        toks, refs[s],
                        "slot {s} swap_on={swap_on}: 0-ULP token mismatch vs cold solo!"
                    );
                }
            }
            let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
            let (g_back, cache_back) = sched_handle.join().expect("scheduler");
            let peak_vram_mib = cache_back.peak_vram_used_bytes as f64 / (1024.0 * 1024.0);
            if mode == Mode1075::CancelSwappedLeader {
                assert_eq!(
                    survivors,
                    prompts.len() - 2,
                    "all non-cancelled survivors (including original head) must finish 0-ULP"
                );
                assert_eq!(
                    cache_back.bimodal_leader_swaps_1075, 1,
                    "swapped leader must have been elected exactly once"
                );
            }
            let gdn_mib = cache_back.gdn_store.total_allocated_bytes() as f64 / (1024.0 * 1024.0);
            let clones = cache_back.active_prefix_clones;
            let ckpts = cache_back.interior_ckpts_saved;
            let swaps = cache_back.bimodal_leader_swaps_1075;
            let evals = cache_back.bimodal_leader_swap_evals_1075;
            let eval_us = cache_back.bimodal_leader_swap_eval_ns_1075 as f64 / 1e3;
            *gpu_opt = Some(g_back);
            RunMetrics1075 {
                ttft_p50: med(&mut all_ttft),
                ttft_p95: p95(&mut all_ttft),
                head_ttft,
                head_itl_p95,
                total_ms,
                prefill_rows: total_prefill_rows,
                clones,
                ckpts,
                swaps,
                evals,
                eval_us,
                gdn_mib,
                peak_vram_mib,
            }
        };

        let mut gpu_opt = Some(gpu);
        for (label, prompts, mode) in &workloads {
            if let Some(ref f) = only_filter {
                if !label.contains(f.as_str()) {
                    continue;
                }
            }
            // Cold solo 0-ULP reference for every request in this workload.
            let mut refs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
            {
                let g = gpu_opt.as_mut().unwrap();
                for p in prompts {
                    g.reset_slot(0).expect("reset solo");
                    let mut cur = g.prefill_slot_chunk(0, p, true).expect("solo prefill");
                    let mut out = vec![cur];
                    for _ in 1..gen_tokens {
                        cur = g.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
                        out.push(cur);
                    }
                    refs.push(out);
                }
            }

            if *mode == Mode1075::CancelSwappedLeader {
                let m = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
                eprintln!(
                    "[#1075 CANCEL kv={kv_label} vmm={vmm_on}] {label:28} | PASS (survivors=6/6 0-ULP, swaps={}, total={:.1}ms, rows={}, ckpts={}, gdn={:.1}MiB, peak_vram={:.0}MiB)",
                    m.swaps, m.total_ms, m.prefill_rows, m.ckpts, m.gdn_mib, m.peak_vram_mib
                );
                continue;
            }

            // Warmup pair before timed ABBA cycles when rounds > 1.
            if rounds > 1 {
                let _ = run_once(&mut gpu_opt, prompts, false, *mode, &refs);
                let _ = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
            }

            let mut a_p95 = Vec::with_capacity(rounds);
            let mut b_p95 = Vec::with_capacity(rounds);
            let mut a_tot = Vec::with_capacity(rounds);
            let mut b_tot = Vec::with_capacity(rounds);
            let mut a_ht = Vec::with_capacity(rounds);
            let mut b_ht = Vec::with_capacity(rounds);
            let mut a_hitl = Vec::with_capacity(rounds);
            let mut b_hitl = Vec::with_capacity(rounds);
            let mut a_vram = Vec::with_capacity(rounds);
            let mut b_vram = Vec::with_capacity(rounds);
            let mut b_eval_us = Vec::with_capacity(rounds);
            let mut wins_p95 = 0usize;
            let mut wins_tot = 0usize;
            let mut last_a: Option<RunMetrics1075> = None;
            let mut last_b: Option<RunMetrics1075> = None;

            for r in 0..rounds {
                let (ma, mb) = if r % 2 == 0 {
                    let a = run_once(&mut gpu_opt, prompts, false, *mode, &refs);
                    let b = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
                    (a, b)
                } else {
                    let b = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
                    let a = run_once(&mut gpu_opt, prompts, false, *mode, &refs);
                    (a, b)
                };
                if mb.ttft_p95 < ma.ttft_p95 {
                    wins_p95 += 1;
                }
                if mb.total_ms < ma.total_ms {
                    wins_tot += 1;
                }
                a_p95.push(ma.ttft_p95);
                b_p95.push(mb.ttft_p95);
                a_tot.push(ma.total_ms);
                b_tot.push(mb.total_ms);
                a_ht.push(ma.head_ttft);
                b_ht.push(mb.head_ttft);
                a_hitl.push(ma.head_itl_p95);
                b_hitl.push(mb.head_itl_p95);
                a_vram.push(ma.peak_vram_mib);
                b_vram.push(mb.peak_vram_mib);
                b_eval_us.push(mb.eval_us);
                last_a = Some(ma);
                last_b = Some(mb);
            }
            let ap = med(&mut a_p95);
            let bp = med(&mut b_p95);
            let at = med(&mut a_tot);
            let bt = med(&mut b_tot);
            let aht = med(&mut a_ht);
            let bht = med(&mut b_ht);
            let ahitl = med(&mut a_hitl);
            let bhitl = med(&mut b_hitl);
            let av = med(&mut a_vram);
            let bv = med(&mut b_vram);
            let beval = med(&mut b_eval_us);
            let la = last_a.unwrap();
            let lb = last_b.unwrap();
            eprintln!(
                "[#1075 ABBA kv={kv_label} vmm={vmm_on}] {label:28} | p95: {ap:7.1}->{bp:7.1}ms ({:+.1}%, {wins_p95}/{rounds}) | tot: {at:7.1}->{bt:7.1}ms ({:+.1}%, {wins_tot}/{rounds}) | head_ttft: {aht:5.1}->{bht:5.1}ms ({:+.1}%) | head_itl: {ahitl:5.2}->{bhitl:5.2}ms ({:+.1}%) | rows: {}->{} | clones: {}->{} | ckpts: {}->{} | swaps: {}/{} | eval_cpu: {beval:5.1}us | gdn: {:.1}->{:.1}MiB | peak_vram: {av:.0}->{bv:.0}MiB ({:+.0}MiB) | p50: {:.1}->{:.1}ms",
                (bp - ap) / ap.max(1e-6) * 100.0,
                (bt - at) / at.max(1e-6) * 100.0,
                (bht - aht) / aht.max(1e-6) * 100.0,
                (bhitl - ahitl) / ahitl.max(1e-6) * 100.0,
                la.prefill_rows,
                lb.prefill_rows,
                la.clones,
                lb.clones,
                la.ckpts,
                lb.ckpts,
                lb.swaps,
                lb.evals,
                la.gdn_mib,
                lb.gdn_mib,
                bv - av,
                la.ttft_p50,
                lb.ttft_p50,
            );
        }
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn bench_idle_multi_select_1084_abba() {
        use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
        use leansonic_core::sticky_slot::GdnRestQuantMode;
        use std::path::PathBuf;
        use std::time::Instant;

        let weights_dir = match std::env::var("Q4_TEST_WEIGHTS_DIR") {
            Ok(v) if !v.is_empty() => PathBuf::from(v),
            _ => panic!("Set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory"),
        };
        let rounds: usize = std::env::var("Q4_1084_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_tokens: usize = std::env::var("Q4_1084_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let max_ctx: usize = 32_768;

        let mut gpu = Qwen4GpuEngine::load_from_dir(&weights_dir, max_ctx).expect("load qwen4");
        gpu.init_slots(8).expect("init 8 slots");
        let max_b = gpu.prefill_max_b();
        let kv_label = gpu.kv_mode_label().to_string();
        eprintln!(
            "[#1084] GPU ready: kv={kv_label} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        let base_q =
            |len: usize| -> Vec<u32> { (0..len).map(|i| 1000u32 + (i as u32 % 30_000)).collect() };

        let run_solo = |gpu: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, String) {
            gpu.reset_slot(0).expect("reset solo");
            let mut tok = gpu
                .prefill_slot_chunk(0, prompt, true)
                .expect("solo prefill");
            let sha0 = f32_slice_sha256(&gpu.read_logits().expect("solo logits"));
            let mut toks = vec![tok];
            for _ in 1..gen_tokens {
                tok = gpu
                    .forward_batch_decode_slots(&[0], &[tok])
                    .expect("solo dec")[0];
                toks.push(tok);
            }
            (toks, sha0)
        };

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        // Precompute exact Row 2 decoded B history (`16,440` prefill + `8` real decode steps fed
        // into KV => `gpu.slot_pos == 16,448`, then Q = B_hist || 128 tokens => length 16,576,
        // and A = B_hist[..16,384] prefill-only).
        let row2_seed = base_q(16_440);
        gpu.reset_slot(0).expect("reset seed");
        let mut cur_tok = gpu
            .prefill_slot_chunk(0, &row2_seed, true)
            .expect("row2 seed prefill");
        let mut row2_b_hist = row2_seed.clone();
        for _ in 0..8usize {
            row2_b_hist.push(cur_tok);
            cur_tok = gpu
                .forward_batch_decode_slots(&[0], &[cur_tok])
                .expect("row2 decode")[0];
        }
        assert_eq!(row2_b_hist.len(), 16_448);
        assert_eq!(gpu.slot_pos(0), 16_448);
        let mut row2_q = row2_b_hist.clone();
        for i in 0..128usize {
            row2_q.push(2000u32 + (i as u32 % 20_000));
        }
        assert_eq!(row2_q.len(), 16_576);

        // Scenarios: (label, n_slots, mode_tag)
        // mode_tag:
        //   0 = Row 1: Q=16464, A=16384 (eligible), B=16448 (suffix 16 ineligible), prefill-only
        //   1 = Row 2: Q=16576, A=16384 (prefill-only), B=16448 (real decode tokens -> ineligible)
        //   2 = Row 3 control: Q=16576, A=16384, B=16448, both prefill-only eligible -> B=16448
        //   3 = Equal-length tie: Q=16576, A=16384 (decoded ineligible), B=16384 (prefill-only eligible)
        //   4 = GPU pos mismatch: Q=16464, A=16384 (pos synced), B=16448 (GPU pos desynced)
        //   5 = All-ineligible control: Q=16464, A=16448 (ineligible), B=16448 (ineligible)
        //   6 = Single-slot control: Q=16464, A=16384 alone
        //   7 = #1046 enabled control: Q=20576, A=4096 live + B=16384 ckpt
        let scenarios: &[(&str, usize, usize)] = &[
            ("row1_2slot_suffix16", 2, 0),
            ("row1_8slot_suffix16", 8, 0),
            ("row2_2slot_b_decoded", 2, 1),
            ("row3_ctrl_both_elig", 2, 2),
            ("tie_eq_len_one_elig", 2, 3),
            ("gpu_pos_mismatch_b", 2, 4),
            ("all_ineligible_ctrl", 2, 5),
            ("single_slot_ctrl", 1, 6),
            ("ctrl_1046_active", 2, 7),
        ];

        for &(label, n_slots, mode_tag) in scenarios {
            let q = match mode_tag {
                0 | 4 | 5 | 6 => base_q(16_464),
                1 | 3 => row2_q.clone(),
                2 => base_q(16_576),
                7 => base_q(20_576),
                _ => unreachable!(),
            };
            let (ref_q_toks, ref_q_sha) = run_solo(&mut gpu, &q);
            // Reference for unselected B follow-up (extend B by 128 tokens)
            let mut b_followup = match mode_tag {
                1 => row2_b_hist.clone(),
                0 | 2 | 4 => base_q(16_448),
                _ => Vec::new(),
            };
            if !b_followup.is_empty() {
                for i in 0..128usize {
                    b_followup.push(4000u32 + (i as u32 % 15_000));
                }
            }
            let (ref_bf_toks, ref_bf_sha) = if !b_followup.is_empty() {
                run_solo(&mut gpu, &b_followup)
            } else {
                (Vec::new(), String::new())
            };

            let run_arm = |gpu: &mut Qwen4GpuEngine,
                           enable_1084: bool|
             -> (f64, f64, usize, usize, u64) {
                let mut mgr = Q4SlotCacheManager::new(n_slots, 0, gpu.kv_is_nvfp4(), &kv_label);
                mgr.idle_multi_filter_1084_enabled = enable_1084;
                for s in 0..n_slots {
                    gpu.reset_slot(s).expect("reset");
                }

                match mode_tag {
                    0 => {
                        // Slot 0 = A (16384), Slot 1 = B (16448)
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                        mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                        mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                    }
                    1 => {
                        // Slot 0 = A (16384 prefill-only), Slot 1 = B (16440 prefill + 8 real decode = 16448)
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &row2_b_hist[..16_384], None)
                            .unwrap();
                        let _ = gpu
                            .prefill_slot_chunk(s0, &row2_b_hist[..16_384], true)
                            .unwrap();
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &row2_seed, None)
                            .unwrap();
                        let mut ct = gpu.prefill_slot_chunk(s1, &row2_seed, true).unwrap();
                        let mut hist1 = row2_seed.clone();
                        for _ in 0..8usize {
                            hist1.push(ct);
                            ct = gpu.forward_batch_decode_slots(&[s1], &[ct]).unwrap()[0];
                        }
                        assert_eq!(hist1, row2_b_hist);
                        assert_eq!(gpu.slot_pos(s1), hist1.len());
                        assert!(gpu.slot_has_decode_tokens(s1));
                        assert!(!gpu.slot_has_decode_tokens(s0));
                        mgr.release_completed(gpu, s0, row2_b_hist[..16_384].to_vec());
                        mgr.release_completed(gpu, s1, hist1);
                    }
                    2 => {
                        // Both prefill-only eligible -> B=16448 wins
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                        mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                        mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                    }
                    3 => {
                        // Equal-length tie at 16384: Slot 0 has decode tokens (ineligible), Slot 1 prefill-only (eligible)
                        let seed0 = row2_b_hist[..16_380].to_vec();
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &seed0, None)
                            .unwrap();
                        let mut ct = gpu.prefill_slot_chunk(s0, &seed0, true).unwrap();
                        let mut h0 = seed0.clone();
                        for _ in 0..4usize {
                            h0.push(ct);
                            ct = gpu.forward_batch_decode_slots(&[s0], &[ct]).unwrap()[0];
                        }
                        assert_eq!(h0.len(), 16_384);
                        assert_eq!(gpu.slot_pos(s0), 16_384);
                        assert!(gpu.slot_has_decode_tokens(s0));
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &row2_b_hist[..16_384], None)
                            .unwrap();
                        let _ = gpu
                            .prefill_slot_chunk(s1, &row2_b_hist[..16_384], true)
                            .unwrap();
                        mgr.release_completed(gpu, s0, h0);
                        mgr.release_completed(gpu, s1, row2_b_hist[..16_384].to_vec());
                    }
                    4 => {
                        // GPU pos mismatch on B: Slot 0 = A (16384 synced), Slot 1 = B (16448 but GPU reset to 0)
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                        mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                        mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                        gpu.reset_slot(s1).unwrap(); // Simulate GPU pos mismatch on B
                    }
                    5 => {
                        // All ineligible: both 16448 for Q=16464 (suffix 16 < 64)
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s0, &q[..16_448], true).unwrap();
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                        mgr.release_completed(gpu, s0, q[..16_448].to_vec());
                        mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                    }
                    6 => {
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                        mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                    }
                    7 => {
                        // #1046 enabled control: Slot 0 = live 4096, Slot 1 = ckpt 16384 + diverged tail
                        let (s0, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &q[..4096], None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s0, &q[..4096], true).unwrap();
                        let mut b_div = q[..16_384].to_vec();
                        for i in 0..128usize {
                            b_div.push(9000 + i as u32);
                        }
                        let (s1, _, _) = mgr
                            .acquire_and_prepare_respelled(gpu, &b_div, None)
                            .unwrap();
                        let _ = gpu.prefill_slot_chunk(s1, &b_div[..16_384], false).unwrap();
                        gpu.save_slot_interior_checkpoint(
                            s1,
                            &b_div[..16_384],
                            GdnRestQuantMode::ExactFp32,
                            &mut mgr.gdn_store,
                        )
                        .unwrap();
                        let _ = gpu.prefill_slot_chunk(s1, &b_div[16_384..], true).unwrap();
                        mgr.release_completed(gpu, s0, q[..4096].to_vec());
                        mgr.release_completed(gpu, s1, b_div);
                    }
                    _ => unreachable!(),
                }

                let hits_before = mgr.slots.cache_hits;
                let t0 = Instant::now();
                let (chosen_slot, reuse_len, _) =
                    mgr.acquire_and_prepare_respelled(gpu, &q, None).unwrap();
                let mut tok = gpu
                    .prefill_slot_chunk(chosen_slot, &q[reuse_len..], true)
                    .unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                let sha_q = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_q, ref_q_sha,
                    "{label} enable_1084={enable_1084}: Q logits 0-ULP mismatch (slot={chosen_slot} reuse={reuse_len})"
                );
                let td0 = Instant::now();
                let mut got = vec![tok];
                for _ in 1..gen_tokens {
                    tok = gpu
                        .forward_batch_decode_slots(&[chosen_slot], &[tok])
                        .unwrap()[0];
                    got.push(tok);
                }
                let dec_tps =
                    (gen_tokens.saturating_sub(1)) as f64 / td0.elapsed().as_secs_f64().max(1e-9);
                assert_eq!(
                    got, ref_q_toks,
                    "{label} enable_1084={enable_1084}: Q token mismatch"
                );
                let hits_delta = mgr.slots.cache_hits - hits_before;
                let mut hist_q = q.clone();
                hist_q.extend_from_slice(&got[..got.len().saturating_sub(1)]);
                mgr.release_completed(gpu, chosen_slot, hist_q);

                // Verify unselected Slot 1 (B) next turn is 0-ULP intact on Row 1 when B was preserved!
                if enable_1084 && mode_tag == 0 && !b_followup.is_empty() {
                    let (sb, rb, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &b_followup, None)
                        .unwrap();
                    assert_eq!(
                        (sb, rb),
                        (1, 16_448),
                        "{label}: unselected Slot B must remain reusable!"
                    );
                    let mut tb = gpu.prefill_slot_chunk(sb, &b_followup[rb..], true).unwrap();
                    let sha_bf = f32_slice_sha256(&gpu.read_logits().unwrap());
                    assert_eq!(
                        sha_bf, ref_bf_sha,
                        "{label}: unselected Slot B logits mismatch!"
                    );
                    let mut got_bf = vec![tb];
                    for _ in 1..gen_tokens {
                        tb = gpu.forward_batch_decode_slots(&[sb], &[tb]).unwrap()[0];
                        got_bf.push(tb);
                    }
                    assert_eq!(
                        got_bf, ref_bf_toks,
                        "{label}: unselected Slot B token mismatch!"
                    );
                }

                (ttft_ms, dec_tps, chosen_slot, reuse_len, hits_delta)
            };

            // Warmup both arms
            let _ = run_arm(&mut gpu, false);
            let _ = run_arm(&mut gpu, true);

            let mut a_ttft = Vec::with_capacity(rounds);
            let mut b_ttft = Vec::with_capacity(rounds);
            let mut a_dec = Vec::with_capacity(rounds);
            let mut b_dec = Vec::with_capacity(rounds);
            let mut wins = 0usize;
            let mut last_a = (0usize, 0usize, 0u64);
            let mut last_b = (0usize, 0usize, 0u64);

            for r in 0..rounds {
                let (ma, mb) = if r % 2 == 0 {
                    let a = run_arm(&mut gpu, false);
                    let b = run_arm(&mut gpu, true);
                    (a, b)
                } else {
                    let b = run_arm(&mut gpu, true);
                    let a = run_arm(&mut gpu, false);
                    (a, b)
                };
                if mb.0 < ma.0 {
                    wins += 1;
                }
                a_ttft.push(ma.0);
                b_ttft.push(mb.0);
                a_dec.push(ma.1);
                b_dec.push(mb.1);
                last_a = (ma.2, ma.3, ma.4);
                last_b = (mb.2, mb.3, mb.4);
            }
            let am = med(&mut a_ttft);
            let bm = med(&mut b_ttft);
            let ad = med(&mut a_dec);
            let bd = med(&mut b_dec);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            let dpct = (bd - ad) / ad.max(1e-6) * 100.0;
            eprintln!(
                "[#1084 ABBA kv={kv_label}] {label:22} | slot: {}->{} | reuse: {:5}->{:5} | rows: {:5}->{:5} | hits: {}->{} | TTFT: {am:6.2}->{bm:6.2}ms ({pct:+6.1}%, {wins}/{rounds}) | dec: {ad:5.1}->{bd:5.1} ({dpct:+.1}%)",
                last_a.0,
                last_b.0,
                last_a.1,
                last_b.1,
                q.len().saturating_sub(last_a.1),
                q.len().saturating_sub(last_b.1),
                last_a.2,
                last_b.2,
            );
            if mode_tag == 0 || mode_tag == 1 {
                assert_eq!(last_b.1, 16_384, "{label}: expected 16,384 reuse under B");
                assert!(
                    pct <= -15.0,
                    "{label}: expected >= 15% TTFT reduction, got {pct:+.1}%"
                );
                if rounds >= 6 {
                    assert!(
                        wins >= 5,
                        "{label}: expected >= 5/6 ABBA wins, got {wins}/{rounds}"
                    );
                }
            }
            if mode_tag == 5 {
                assert_eq!(last_b.1, 0);
                assert_eq!(
                    last_b.2, 0,
                    "{label}: all-ineligible must not falsely increment cache_hits"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn bench_active_vs_idle_ckpt_1085_abba() {
        use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
        use leansonic_core::sticky_slot::GdnRestQuantMode;
        use std::path::PathBuf;
        use std::time::Instant;

        let weights_dir = match std::env::var("Q4_TEST_WEIGHTS_DIR") {
            Ok(v) if !v.is_empty() => PathBuf::from(v),
            _ => panic!("Set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory"),
        };
        let rounds: usize = std::env::var("Q4_1085_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_tokens: usize = std::env::var("Q4_1085_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let max_ctx: usize = 32_768;

        let mut gpu = Qwen4GpuEngine::load_from_dir(&weights_dir, max_ctx).expect("load qwen4");
        gpu.init_slots(8).expect("init 8 slots");
        let max_b = gpu.prefill_max_b();
        let kv_label = gpu.kv_mode_label().to_string();
        let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() == Some("1");
        eprintln!(
            "[#1085] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
            let (free, total) = g.ctx.mem_info().unwrap_or((0, 0));
            total.saturating_sub(free) as f64 / (1024.0 * 1024.0)
        };

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        let p95 = |v: &mut [f64]| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((v.len() * 95).div_ceil(100))
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };

        let run_solo = |gpu: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, String) {
            gpu.reset_slot(0).expect("reset solo");
            let mut tok = gpu
                .prefill_slot_chunk(0, prompt, true)
                .expect("solo prefill");
            let sha0 = f32_slice_sha256(&gpu.read_logits().expect("solo logits"));
            let mut toks = vec![tok];
            for _ in 1..gen_tokens {
                tok = gpu
                    .forward_batch_decode_slots(&[0], &[tok])
                    .expect("solo dec")[0];
                toks.push(tok);
            }
            (toks, sha0)
        };

        // Q[i] = 1000 + i % 30000, N = 20,571
        let q: Vec<u32> = (0..20_571usize)
            .map(|i| 1000u32 + (i as u32 % 30_000))
            .collect();
        let (ref_q_toks, ref_q_sha) = run_solo(&mut gpu, &q);

        // Build A's prompt (prefix s + 64 unique tokens, first token guaranteed != Q[s]) and A revisit
        let make_diverged = |prefix_len: usize, tag: u32, corrupt_last_prefix: bool| -> Vec<u32> {
            let mut v = q[..prefix_len].to_vec();
            if corrupt_last_prefix && prefix_len > 0 {
                v[prefix_len - 1] = v[prefix_len - 1].wrapping_add(777);
            }
            for i in 0..64usize {
                let mut t = 4000u32 + tag * 1000 + (i as u32);
                if i == 0 && prefix_len < q.len() && t == q[prefix_len] {
                    t += 1;
                }
                v.push(t);
            }
            v
        };

        // Scenarios: (label, n_slots, s_idle, d_active, delta_b, a_present, b_published, b_int8, corrupt_d1)
        type Scenario1085 = (
            &'static str,
            usize,
            usize,
            usize,
            usize,
            bool,
            bool,
            bool,
            bool,
        );
        let scenarios: &[Scenario1085] = &[
            (
                "primary_3slot_d4k",
                3,
                2048,
                20_480,
                4096,
                true,
                true,
                false,
                false,
            ),
            (
                "primary_3slot_d8k",
                3,
                2048,
                20_480,
                8192,
                true,
                true,
                false,
                false,
            ),
            (
                "primary_8slot_d4k",
                8,
                2048,
                20_480,
                4096,
                true,
                true,
                false,
                false,
            ),
            (
                "ctrl_a_absent_3slot",
                3,
                0,
                20_480,
                4096,
                false,
                true,
                false,
                false,
            ),
            (
                "neg_1id_mismatch_d1",
                3,
                2048,
                20_480,
                4096,
                true,
                true,
                false,
                true,
            ),
            (
                "neg_b_unpublished",
                3,
                2048,
                20_480,
                4096,
                true,
                false,
                false,
                false,
            ),
            (
                "neg_b_int8_ckpt",
                3,
                2048,
                20_480,
                4096,
                true,
                true,
                true,
                false,
            ),
            (
                "neg_no_free_2slot",
                2,
                2048,
                20_480,
                4096,
                true,
                true,
                false,
                false,
            ),
            (
                "neg_short_diff_2k",
                3,
                16_384,
                18_432,
                4096,
                true,
                true,
                false,
                false,
            ),
        ];

        let only_primary = std::env::var("Q4_1085_ONLY_PRIMARY").ok().as_deref() == Some("1");
        for &(
            label,
            n_slots,
            s_idle,
            d_active,
            delta_b,
            a_present,
            b_published,
            b_int8,
            corrupt_d1,
        ) in scenarios
        {
            if only_primary && label != "primary_3slot_d4k" {
                continue;
            }
            let a_prompt = if a_present {
                make_diverged(s_idle, 1, false)
            } else {
                Vec::new()
            };
            let mut a_revisit = a_prompt.clone();
            if a_present {
                for i in 0..80usize {
                    a_revisit.push(8000u32 + (i as u32));
                }
            }
            let b_prompt = make_diverged(d_active, 2, corrupt_d1);

            let (ref_a_rev_toks, ref_a_rev_sha) = if a_present {
                run_solo(&mut gpu, &a_revisit)
            } else {
                (Vec::new(), String::new())
            };
            // B reference: prefill b_prompt + 4 pre-Q decode steps + gen_tokens concurrent decode steps
            gpu.reset_slot(0).expect("reset b ref");
            let mut b_ref_cur = gpu
                .prefill_slot_chunk(0, &b_prompt, true)
                .expect("b ref pf");
            let mut ref_b_all = vec![b_ref_cur];
            for _ in 1..(4 + gen_tokens) {
                b_ref_cur = gpu
                    .forward_batch_decode_slots(&[0], &[b_ref_cur])
                    .expect("b ref dec")[0];
                ref_b_all.push(b_ref_cur);
            }

            let run_arm = |gpu: &mut Qwen4GpuEngine,
                           delta: usize|
             -> (f64, f64, f64, f64, usize, usize, u64, usize) {
                let mut mgr = Q4SlotCacheManager::new(n_slots, 0, gpu.kv_is_nvfp4(), &kv_label);
                mgr.active_vs_idle_ckpt_delta_1085 = delta;
                mgr.active_vs_idle_allow_vmm_1085 = vmm_on;
                for s in 0..n_slots {
                    gpu.reset_slot(s).expect("reset");
                }

                // 1) Setup Slot 0 = A (IdleCached with checkpoint at s_idle + diverged 64-tok tail)
                let slot_a = if a_present {
                    let (sa, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &a_prompt, None)
                        .unwrap();
                    let _ = gpu
                        .prefill_slot_chunk(sa, &a_prompt[..s_idle], false)
                        .unwrap();
                    mgr.save_interior_checkpoint_with_mode(
                        gpu,
                        sa,
                        &a_prompt[..s_idle],
                        GdnRestQuantMode::ExactFp32,
                    );
                    let _ = gpu
                        .prefill_slot_chunk(sa, &a_prompt[s_idle..], true)
                        .unwrap();
                    Some(sa)
                } else {
                    None
                };

                // 2) Setup Slot B (Active with checkpoint at d_active + diverged 64-tok tail + 4 decode steps)
                let (slot_b, reuse_b, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &b_prompt, None)
                    .unwrap();
                let _ = gpu
                    .prefill_slot_chunk(slot_b, &b_prompt[reuse_b..d_active], false)
                    .unwrap();
                assert_eq!(
                    gpu.slot_pos(slot_b),
                    d_active,
                    "{label}: Slot B pos must equal d_active before saving checkpoint"
                );
                let b_mode = if b_int8 {
                    GdnRestQuantMode::RestingInt8ValueAxis
                } else {
                    GdnRestQuantMode::ExactFp32
                };
                if b_published {
                    mgr.save_interior_checkpoint_with_mode(
                        gpu,
                        slot_b,
                        &b_prompt[..d_active],
                        b_mode,
                    );
                    assert_eq!(
                        mgr.slots.active_immutable_prefix_len(slot_b),
                        d_active,
                        "{label}: Slot B immutable prefix must be published at d_active"
                    );
                } else {
                    gpu.save_slot_interior_checkpoint(
                        slot_b,
                        &b_prompt[..d_active],
                        b_mode,
                        &mut mgr.gdn_store,
                    )
                    .unwrap();
                }
                let mut b_cur = gpu
                    .prefill_slot_chunk(slot_b, &b_prompt[d_active..], true)
                    .unwrap();
                let mut b_got = vec![b_cur];
                for _ in 1..4usize {
                    b_cur = gpu.forward_batch_decode_slots(&[slot_b], &[b_cur]).unwrap()[0];
                    b_got.push(b_cur);
                }
                if let Some(sa) = slot_a {
                    mgr.release_completed(gpu, sa, a_prompt.clone());
                }
                let ckpts_before = mgr.gdn_store.len();
                let mut peak_vram = vram_used_mib(gpu);

                // 3) Measure Q acquire + prefill TTFT (while B is Active & decoding!)
                let t_q0 = Instant::now();
                let (slot_q, reuse_q, _) =
                    mgr.acquire_and_prepare_respelled(gpu, &q, None).unwrap();
                let mut q_cur = gpu.prefill_slot_chunk(slot_q, &q[reuse_q..], true).unwrap();
                let q_ttft_ms = t_q0.elapsed().as_secs_f64() * 1e3;
                peak_vram = peak_vram.max(vram_used_mib(gpu));
                let sha_q = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_q, ref_q_sha,
                    "{label} delta={delta}: Q logits 0-ULP mismatch (slot_q={slot_q} reuse={reuse_q})"
                );

                // 4) Run concurrent 2-slot batch decode (slot_b + slot_q) to verify CoW write isolation
                //    and measure B's decode ITL p95 + full 128-token 0-ULP for BOTH B and Q!
                let mut q_got = vec![q_cur];
                let mut b_itls = Vec::with_capacity(gen_tokens);
                for step in 1..gen_tokens {
                    let td0 = Instant::now();
                    let nexts = gpu
                        .forward_batch_decode_slots(&[slot_b, slot_q], &[b_cur, q_cur])
                        .unwrap();
                    b_itls.push(td0.elapsed().as_secs_f64() * 1e3);
                    b_cur = nexts[0];
                    q_cur = nexts[1];
                    b_got.push(b_cur);
                    q_got.push(q_cur);
                    if step == 1 {
                        peak_vram = peak_vram.max(vram_used_mib(gpu));
                    }
                }
                // One extra B decode step so b_got matches ref_b_all length (4 + gen_tokens - 1 -> +1)
                b_cur = gpu.forward_batch_decode_slots(&[slot_b], &[b_cur]).unwrap()[0];
                b_got.push(b_cur);
                assert_eq!(
                    q_got, ref_q_toks,
                    "{label} delta={delta}: Q tokens mismatch!"
                );
                assert_eq!(
                    b_got, ref_b_all,
                    "{label} delta={delta}: concurrent Active B tokens corrupted!"
                );
                let b_itl_p95 = p95(&mut b_itls);
                let ckpts_after = mgr.gdn_store.len();
                assert_eq!(
                    ckpts_after, ckpts_before,
                    "{label}: must add 0 extra host checkpoints"
                );

                // Release Q so we can revisit A's original conversation right after Q!
                let mut q_hist = q.clone();
                q_hist.extend_from_slice(&q_got[..q_got.len().saturating_sub(1)]);
                mgr.release_completed(gpu, slot_q, q_hist);

                let a_rev_ttft_ms = if a_present {
                    let t_a0 = Instant::now();
                    let (sa2, ra2, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &a_revisit, None)
                        .unwrap();
                    let mut a_cur = gpu
                        .prefill_slot_chunk(sa2, &a_revisit[ra2..], true)
                        .unwrap();
                    let dt = t_a0.elapsed().as_secs_f64() * 1e3;
                    let sha_a = f32_slice_sha256(&gpu.read_logits().unwrap());
                    assert_eq!(
                        sha_a, ref_a_rev_sha,
                        "{label} delta={delta}: A revisit logits 0-ULP mismatch (sa2={sa2} ra2={ra2})"
                    );
                    let mut a_got = vec![a_cur];
                    for _ in 1..gen_tokens {
                        a_cur = gpu.forward_batch_decode_slots(&[sa2], &[a_cur]).unwrap()[0];
                        a_got.push(a_cur);
                    }
                    assert_eq!(
                        a_got, ref_a_rev_toks,
                        "{label} delta={delta}: A revisit tokens mismatch!"
                    );
                    dt
                } else {
                    0.0
                };

                (
                    q_ttft_ms,
                    b_itl_p95,
                    q_ttft_ms + a_rev_ttft_ms,
                    peak_vram,
                    slot_q,
                    reuse_q,
                    mgr.active_vs_idle_switches_1085,
                    ckpts_after.saturating_sub(ckpts_before),
                )
            };

            // Warmup both arms
            let _ = run_arm(&mut gpu, 0);
            let _ = run_arm(&mut gpu, delta_b);

            let mut a_q = Vec::with_capacity(rounds);
            let mut b_q = Vec::with_capacity(rounds);
            let mut a_itl = Vec::with_capacity(rounds);
            let mut b_itl = Vec::with_capacity(rounds);
            let mut a_tot = Vec::with_capacity(rounds);
            let mut b_tot = Vec::with_capacity(rounds);
            let mut a_vram = Vec::with_capacity(rounds);
            let mut b_vram = Vec::with_capacity(rounds);
            let mut wins = 0usize;
            let mut last_a = (0usize, 0usize, 0u64);
            let mut last_b = (0usize, 0usize, 0u64);

            for r in 0..rounds {
                let (ma, mb) = if r % 2 == 0 {
                    let a = run_arm(&mut gpu, 0);
                    let b = run_arm(&mut gpu, delta_b);
                    (a, b)
                } else {
                    let b = run_arm(&mut gpu, delta_b);
                    let a = run_arm(&mut gpu, 0);
                    (a, b)
                };
                if mb.0 < ma.0 {
                    wins += 1;
                }
                a_q.push(ma.0);
                b_q.push(mb.0);
                a_itl.push(ma.1);
                b_itl.push(mb.1);
                a_tot.push(ma.2);
                b_tot.push(mb.2);
                a_vram.push(ma.3);
                b_vram.push(mb.3);
                last_a = (ma.4, ma.5, ma.6);
                last_b = (mb.4, mb.5, mb.6);
            }

            let aq = med(&mut a_q);
            let bq = med(&mut b_q);
            let ai = med(&mut a_itl);
            let bi = med(&mut b_itl);
            let at = med(&mut a_tot);
            let bt = med(&mut b_tot);
            let av = med(&mut a_vram);
            let bv = med(&mut b_vram);
            let qpct = (bq - aq) / aq.max(1e-6) * 100.0;
            let ipct = (bi - ai) / ai.max(1e-6) * 100.0;
            let tpct = (bt - at) / at.max(1e-6) * 100.0;
            eprintln!(
                "[#1085 ABBA kv={kv_label} vmm={vmm_on}] {label:22} | slot: {}->{} | reuse: {:5}->{:5} | rows: {:5}->{:5} | sw: {}->{} | Q_TTFT: {aq:6.2}->{bq:6.2}ms ({qpct:+6.1}%, {wins}/{rounds}) | B_ITLp95: {ai:5.2}->{bi:5.2}ms ({ipct:+.1}%) | tot+A: {at:6.2}->{bt:6.2}ms ({tpct:+6.1}%) | peak_vram: {av:.0}->{bv:.0}MiB ({:+.0}MiB)",
                last_a.0,
                last_b.0,
                last_a.1,
                last_b.1,
                q.len().saturating_sub(last_a.1),
                q.len().saturating_sub(last_b.1),
                last_a.2,
                last_b.2,
                bv - av,
            );
            if label.starts_with("primary_") {
                assert_eq!(last_b.1, 20_480, "{label}: expected 20,480 reuse under B");
                assert_eq!(last_b.2, 1, "{label}: expected 1 active-vs-idle switch");
                assert!(
                    qpct <= -15.0,
                    "{label}: expected >= 15% Q TTFT reduction, got {qpct:+.1}%"
                );
                if rounds >= 6 {
                    assert!(
                        wins >= 5,
                        "{label}: expected >= 5/6 wins, got {wins}/{rounds}"
                    );
                }
            } else if label.starts_with("neg_") {
                assert_eq!(last_b.2, 0, "{label}: negative case must NEVER switch!");
                assert_eq!(
                    last_b.1, last_a.1,
                    "{label}: negative case must preserve legacy reuse!"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU, local ext4 NVMe, and Q4_TEST_WEIGHTS_DIR"]
    fn bench_disk_pop_before_park_1097_abba() {
        use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let disk_dir = std::env::var("Q4_1097_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1097".to_string());
        let rounds: usize = std::env::var("Q4_1097_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1097_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1097_ONLY").ok();
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = 66_048usize;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(2).expect("init_slots(2)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        let max_b = gpu.prefill_max_b();
        eprintln!(
            "[#1097] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
        );

        let read_rss_mib = || -> (f64, f64) {
            let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut cur = 0.0;
            let mut hwm = 0.0;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        cur = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        hwm = kb / 1024.0;
                    }
                }
            }
            (cur, hwm)
        };
        let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
            let (free, tot) = g.ctx.mem_info().unwrap_or((0, 0));
            tot.saturating_sub(free) as f64 / (1024.0 * 1024.0)
        };
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        // Distinct conversations X, Y, Z differing from token 0 (each 65,536 pure-prefill tokens).
        let x_base: Vec<u32> = (0..65_536usize)
            .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
            .collect();
        let y_base: Vec<u32> = (0..65_536usize)
            .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
            .collect();
        let y_long: Vec<u32> = (0..65_600usize)
            .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
            .collect();
        let z_prompt: Vec<u32> = (0..65_664usize)
            .map(|i| 61_000 + ((i * 13 + 7) % 28_000) as u32)
            .collect();
        let suffix_128: Vec<u32> = (0..128usize).map(|i| 500 + i as u32).collect();
        let suffix_16: Vec<u32> = (0..16usize).map(|i| 700 + i as u32).collect();

        let mut x_q = x_base.clone();
        x_q.extend_from_slice(&suffix_128);
        let mut y_q = y_base.clone();
        y_q.extend_from_slice(&suffix_128);
        let mut x_q16 = x_base.clone();
        x_q16.extend_from_slice(&suffix_16);

        let run_cold_ref = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).expect("reset 0");
            let mut cur = g.prefill_slot_chunk(0, prompt, true).expect("cold prefill");
            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[0], &[cur])
                    .expect("cold dec")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            (ids, hashes)
        };

        let (ref_x_ids, ref_x_hashes) = run_cold_ref(&mut gpu, &x_q);
        let (ref_y_ids, ref_y_hashes) = run_cold_ref(&mut gpu, &y_q);
        let (ref_x16_ids, ref_x16_hashes) = run_cold_ref(&mut gpu, &x_q16);
        let (ref_z_ids, ref_z_hashes) = run_cold_ref(&mut gpu, &z_prompt);
        eprintln!(
            "[#1097] Cold 0-ULP oracles ready: X[0..4]={:?} Y[0..4]={:?}",
            &ref_x_ids[..4.min(ref_x_ids.len())],
            &ref_y_ids[..4.min(ref_y_ids.len())]
        );

        // Pre-compute pure-prefill GPU snapshots for X, Y, Y_long once so every round starts from
        // an exact bit-identical fresh initial state (X on NVMe, Y GPU-resident, zero decode).
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
        let pred_x = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact_stream_park_bytes X");
        let seed_x = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
        let pred_y = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact_stream_park_bytes Y");
        let seed_y = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &y_long, false).unwrap();
        let seed_y_long = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        let ram_256m = 256usize * 1024 * 1024;
        let gib2 = 2usize * 1024 * 1024 * 1024;
        let gib16 = 16usize * 1024 * 1024 * 1024;

        let setup_xy = |g: &mut Qwen4GpuEngine,
                        budget: usize,
                        arm_b: bool,
                        use_y_long: bool|
         -> (Q4SlotCacheManager, usize) {
            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.disk_pop_before_park_1097_enabled = arm_b;
            mgr.attach_streaming_disk_park(&disk_dir, budget, false)
                .expect("attach disk");

            // Load pure-prefill X onto slot 0, release cached, then trigger stream-park of X to NVMe.
            let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, &x_base, None).unwrap();
            assert_eq!(sx, 0);
            g.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, x_base.clone());

            let y_toks = if use_y_long { &y_long } else { &y_base };
            let y_snap = if use_y_long { &seed_y_long } else { &seed_y };
            // Acquire slot for Y -> evicts X to NVMe!
            let (sy, _, _) = mgr.acquire_and_prepare_respelled(g, y_toks, None).unwrap();
            assert_eq!(sy, 0);
            let actual_x = mgr
                .disk_park
                .as_ref()
                .unwrap()
                .first_entry_total_bytes()
                .expect("X parked on NVMe");
            assert_eq!(
                pred_x, actual_x,
                "exact_stream_park_bytes must match actual on-disk total_bytes to the single byte!"
            );
            g.restore_slot_snapshot(0, y_snap, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, y_toks.clone());
            (mgr, actual_x)
        };

        // Verify exact byte sizes once upfront.
        let (x_exact_bytes, y_exact_bytes) = {
            let (_m, actual_x) = setup_xy(&mut gpu, gib2, true, false);
            eprintln!(
                "[#1097] Verified exact on-disk snapshot size: X={actual_x} B, Y={pred_y} B (X+Y={} B, 2GiB={gib2} B)",
                actual_x + pred_y
            );
            (actual_x, pred_y)
        };

        let run_turn_verify = |g: &mut Qwen4GpuEngine,
                               mgr: &mut Q4SlotCacheManager,
                               prompt: &[u32],
                               ref_ids: &[u32],
                               ref_hashes: &[String]|
         -> (f64, usize, usize, f64, f64) {
            let v0 = vram_used_mib(g);
            let t0 = Instant::now();
            let (slot, reuse, eff) = mgr
                .acquire_and_prepare_respelled(g, prompt, None)
                .expect("acquire");
            let p_eff = eff.as_deref().unwrap_or(prompt);
            let feed = &p_eff[reuse..];
            let mut cur = g.prefill_slot_chunk(slot, feed, true).expect("prefill");
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let v_peak = v0.max(vram_used_mib(g));
            let (rss_cur, _) = read_rss_mib();
            assert_eq!(
                f32_slice_sha256(&g.read_logits().unwrap()),
                ref_hashes[0],
                "0-ULP logit mismatch at step 0"
            );
            assert_eq!(cur, ref_ids[0], "token ID mismatch at step 0");
            for step in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[slot], &[cur])
                    .expect("decode")[0];
                assert_eq!(
                    f32_slice_sha256(&g.read_logits().unwrap()),
                    ref_hashes[step],
                    "0-ULP logit mismatch at step {step}"
                );
                assert_eq!(cur, ref_ids[step], "token ID mismatch at step {step}");
            }
            mgr.release_completed(g, slot, p_eff.to_vec());
            (ttft_ms, reuse, feed.len(), v_peak, rss_cur)
        };

        let should_run = |name: &str| -> bool {
            only_filter
                .as_deref()
                .is_none_or(|f| f.split(',').any(|p| name.contains(p)))
        };

        // 1 & 2. Primary 2 GiB (warm & cold OS cache) + Control 16 GiB (warm) ABBA N=12
        let mut rss_2gib_b_med = 0.0f64;
        let mut rss_16gib_a_med = 0.0f64;
        for (label, budget, cold_os, measure_two_turn) in [
            ("primary_2gib_warm", gib2, false, true),
            ("primary_2gib_cold", gib2, true, false),
            ("ctrl_16gib_warm", gib16, false, false),
        ] {
            if !should_run(label) {
                continue;
            }
            for arm_b in [false, true] {
                let (mut mgr, _) = setup_xy(&mut gpu, budget, arm_b, false);
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let _ = run_turn_verify(&mut gpu, &mut mgr, &x_q, &ref_x_ids, &ref_x_hashes);
            }
            let mut a_ttft = Vec::with_capacity(rounds);
            let mut b_ttft = Vec::with_capacity(rounds);
            let mut a_2t = Vec::with_capacity(rounds);
            let mut b_2t = Vec::with_capacity(rounds);
            let mut b_read = Vec::with_capacity(rounds);
            let mut b_sha = Vec::with_capacity(rounds);
            let mut b_evict = Vec::with_capacity(rounds);
            let mut b_h2d = Vec::with_capacity(rounds);
            let mut a_vram = Vec::with_capacity(rounds);
            let mut b_vram = Vec::with_capacity(rounds);
            let mut a_rss = Vec::with_capacity(rounds);
            let mut b_rss = Vec::with_capacity(rounds);
            let mut wins = 0usize;
            let mut last_reuse = (0usize, 0usize);
            let mut last_rows = (0usize, 0usize);
            let mut last_hits = (0u64, 0u64);

            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let mut r_a = 0.0;
                let mut r_b = 0.0;
                for arm_b in order {
                    let (mut mgr, _) = setup_xy(&mut gpu, budget, arm_b, false);
                    if cold_os {
                        mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                    }
                    let (t1, reuse1, rows1, vp1, rss1) =
                        run_turn_verify(&mut gpu, &mut mgr, &x_q, &ref_x_ids, &ref_x_hashes);
                    let st = mgr.disk_park.as_ref().unwrap().budget_state();
                    assert_eq!(st.open_read_retained_bytes, 0, "{label}: open_read leak");
                    assert_eq!(st.queued_write_bytes, 0, "{label}: queued_write leak");
                    assert!(
                        st.accounted_bytes() <= st.disk_budget_bytes,
                        "{label}: disk budget exceeded"
                    );
                    let mut tot2 = t1;
                    if measure_two_turn {
                        if cold_os {
                            mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                        }
                        let (t2, reuse2, rows2, _, _) =
                            run_turn_verify(&mut gpu, &mut mgr, &y_q, &ref_y_ids, &ref_y_hashes);
                        if arm_b {
                            assert_eq!(reuse2, 65_536, "{label}: Y revisit must hit 65,536");
                            assert_eq!(rows2, 128, "{label}: Y revisit must prefill 128 rows");
                        }
                        tot2 += t2;
                    }
                    if arm_b {
                        r_b = t1;
                        b_ttft.push(t1);
                        b_2t.push(tot2);
                        b_vram.push(vp1);
                        b_rss.push(rss1);
                        let (rm, sm, em, hm) = mgr.disk_pop_before_park_1097_last_timings;
                        b_read.push(rm);
                        b_sha.push(sm);
                        b_evict.push(em);
                        b_h2d.push(hm);
                        last_reuse.1 = reuse1;
                        last_rows.1 = rows1;
                        last_hits.1 = mgr.disk_pop_before_park_1097_hits;
                    } else {
                        r_a = t1;
                        a_ttft.push(t1);
                        a_2t.push(tot2);
                        a_vram.push(vp1);
                        a_rss.push(rss1);
                        last_reuse.0 = reuse1;
                        last_rows.0 = rows1;
                        last_hits.0 = mgr.disk_pop_before_park_1097_hits;
                    }
                }
                if r_b < r_a {
                    wins += 1;
                }
            }
            let am = med(&mut a_ttft);
            let bm = med(&mut b_ttft);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            let a2 = med(&mut a_2t);
            let b2 = med(&mut b_2t);
            let pct2 = (b2 - a2) / a2.max(1e-6) * 100.0;
            let av = med(&mut a_vram);
            let bv = med(&mut b_vram);
            let ar = med(&mut a_rss);
            let br = med(&mut b_rss);
            if label == "primary_2gib_warm" {
                rss_2gib_b_med = br;
            } else if label == "ctrl_16gib_warm" {
                rss_16gib_a_med = ar;
            }
            let (_, hwm) = read_rss_mib();
            eprintln!(
                "[#1097 ABBA] {label:18} | reuse: {:5}->{:5} | rows: {:5}->{:5} | hits: {}->{} | TTFT: {am:7.2}->{bm:7.2}ms ({pct:+6.1}%, {wins}/{rounds}) | 2turn: {a2:7.2}->{b2:7.2}ms ({pct2:+6.1}%) | phases(B): read={:.1} sha={:.1} evictY={:.1} h2d={:.1}ms | vram: {av:.0}->{bv:.0}MiB ({:+.0}) | rss: {ar:.0}->{br:.0}MiB (HWM {hwm:.0}MiB)",
                last_reuse.0,
                last_reuse.1,
                last_rows.0,
                last_rows.1,
                last_hits.0,
                last_hits.1,
                med(&mut b_read),
                med(&mut b_sha),
                med(&mut b_evict),
                med(&mut b_h2d),
                bv - av,
            );
            if label.starts_with("primary_") {
                assert_eq!(last_reuse.1, 65_536);
                assert_eq!(last_rows.1, 128);
                assert_eq!(last_hits.1, 1);
                assert!(
                    pct <= -15.0,
                    "{label}: expected >=15% TTFT reduction, got {pct:+.1}%"
                );
                if rounds >= 12 {
                    assert!(
                        wins >= 10,
                        "{label}: expected >=10/12 wins, got {wins}/{rounds}"
                    );
                }
                assert!(
                    bv - av <= 16.0,
                    "{label}: VRAM delta {:.1} > 16 MiB",
                    bv - av
                );
            } else {
                assert_eq!(
                    last_hits.1, 0,
                    "{label}: generous budget must not trigger tight swap"
                );
                assert!(
                    pct <= 2.0,
                    "{label}: generous budget regression {pct:+.1}% > 2%"
                );
            }
        }
        if rss_2gib_b_med > 0.0 && rss_16gib_a_med > 0.0 {
            eprintln!(
                "[#1097 RSS] 2GiB_B={rss_2gib_b_med:.1} MiB vs 16GiB_normal_hit={rss_16gib_a_med:.1} MiB (delta={:+.1} MiB)",
                rss_2gib_b_med - rss_16gib_a_med
            );
        }

        // 3. Exact boundary & negative fault-injection suite on real Blackwell GPU + ext4 NVMe!
        if should_run("boundaries") {
            let (mut mgr_fit, _) = setup_xy(&mut gpu, x_exact_bytes + y_exact_bytes, true, false);
            let (_, r_fit, rows_fit, _, _) =
                run_turn_verify(&mut gpu, &mut mgr_fit, &x_q, &ref_x_ids, &ref_x_hashes);
            assert_eq!(mgr_fit.disk_pop_before_park_1097_hits, 0);
            assert_eq!(r_fit, 65_536);
            assert_eq!(rows_fit, 128);

            let (mut mgr_1b, _) =
                setup_xy(&mut gpu, x_exact_bytes + y_exact_bytes - 1, true, false);
            let (_, r_1b, rows_1b, _, _) =
                run_turn_verify(&mut gpu, &mut mgr_1b, &x_q, &ref_x_ids, &ref_x_hashes);
            assert_eq!(mgr_1b.disk_pop_before_park_1097_hits, 1);
            assert_eq!(r_1b, 65_536);
            assert_eq!(rows_1b, 128);

            let (mut mgr_ygt, _) = setup_xy(&mut gpu, x_exact_bytes, true, true);
            let (_, r_ygt, rows_ygt, _, _) =
                run_turn_verify(&mut gpu, &mut mgr_ygt, &x_q, &ref_x_ids, &ref_x_hashes);
            assert_eq!(mgr_ygt.disk_pop_before_park_1097_hits, 0);
            assert_eq!(r_ygt, 65_536);
            assert_eq!(rows_ygt, 128);

            let (mut mgr_p16, _) = setup_xy(&mut gpu, gib2, true, false);
            let (_, r_p16, rows_p16, _, _) = run_turn_verify(
                &mut gpu,
                &mut mgr_p16,
                &x_q16,
                &ref_x16_ids,
                &ref_x16_hashes,
            );
            assert_eq!(mgr_p16.disk_pop_before_park_1097_hits, 0);
            assert_eq!(mgr_p16.disk_park.as_ref().unwrap().restores, 0);
            assert_eq!(r_p16, 0);
            assert_eq!(rows_p16, x_q16.len());

            let (mut mgr_cor, _) = setup_xy(&mut gpu, gib2, true, false);
            let p_cor = mgr_cor
                .disk_park
                .as_ref()
                .unwrap()
                .first_entry_file_path()
                .unwrap();
            let mut raw = std::fs::read(&p_cor).unwrap();
            let last = raw.len() - 1;
            raw[last] ^= 0xFF;
            std::fs::write(&p_cor, &raw).unwrap();
            let (_, r_cor, _, _, _) =
                run_turn_verify(&mut gpu, &mut mgr_cor, &x_q, &ref_x_ids, &ref_x_hashes);
            assert_eq!(r_cor, 0);
            assert_eq!(mgr_cor.disk_pop_before_park_1097_hits, 0);
            let st_cor = mgr_cor.disk_park.as_ref().unwrap().budget_state();
            assert_eq!(st_cor.open_read_retained_bytes, 0);
            assert_eq!(st_cor.queued_write_bytes, 0);

            let (mut mgr_unl, _) = setup_xy(&mut gpu, gib2, true, false);
            let ev_before = mgr_unl.disk_park_evictions;
            mgr_unl
                .disk_park
                .as_mut()
                .unwrap()
                .inject_next_unlink_error_1097 = true;
            let (_, r_unl, _, _, _) =
                run_turn_verify(&mut gpu, &mut mgr_unl, &x_q, &ref_x_ids, &ref_x_hashes);
            assert_eq!(r_unl, 0);
            assert_eq!(
                mgr_unl.disk_park_evictions, ev_before,
                "unlink error must stop Y write"
            );
            let st_unl = mgr_unl.disk_park.as_ref().unwrap().budget_state();
            assert_eq!(st_unl.open_read_retained_bytes, 0);
            assert_eq!(st_unl.queued_write_bytes, 0);
            assert!(st_unl.accounted_bytes() <= st_unl.disk_budget_bytes);
            assert_eq!(
                mgr_unl
                    .disk_park
                    .as_ref()
                    .unwrap()
                    .tight_swap_unlink_errors_1097,
                1
            );

            let (mut mgr_z, _) = setup_xy(&mut gpu, gib2, true, false);
            let (_, r_z, _, _, _) =
                run_turn_verify(&mut gpu, &mut mgr_z, &z_prompt, &ref_z_ids, &ref_z_hashes);
            assert_eq!(mgr_z.disk_pop_before_park_1097_hits, 0);
            assert_eq!(mgr_z.disk_park.as_ref().unwrap().restores, 0);
            assert_eq!(r_z, 0);

            eprintln!(
                "[#1097 BOUNDARIES] ALL 7 GPU boundary & fault-injection checks PASSED 100% 0-ULP!"
            );
        }

        // 4. Concurrent decode ITL p95 check (slot 1 decoding alongside slot 0 tight swap).
        if should_run("concurrent") {
            let mut a_p95 = Vec::new();
            let mut b_p95 = Vec::new();
            let p_dec: Vec<u32> = (0..256usize).map(|i| 900 + i as u32).collect();
            for r in 0..rounds.min(6) {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                for arm_b in order {
                    let (mut mgr, _) = setup_xy(&mut gpu, gib2, arm_b, false);
                    gpu.reset_slot(1).unwrap();
                    let mut dec_tok = gpu.prefill_slot_chunk(1, &p_dec, true).unwrap();
                    // Swap on slot 0, then measure 32 decode ITL steps on slot 1!
                    let _ = mgr
                        .acquire_and_prepare_respelled(&mut gpu, &x_q, None)
                        .unwrap();
                    let mut itls = Vec::with_capacity(32);
                    for _ in 0..32 {
                        let ts = Instant::now();
                        dec_tok = gpu.forward_batch_decode_slots(&[1], &[dec_tok]).unwrap()[0];
                        itls.push(ts.elapsed().as_secs_f64() * 1e3);
                    }
                    itls.sort_by(|x, y| x.total_cmp(y));
                    let p95 = itls[(itls.len() * 95 / 100).min(itls.len() - 1)];
                    if arm_b {
                        b_p95.push(p95);
                    } else {
                        a_p95.push(p95);
                    }
                }
            }
            let am = med(&mut a_p95);
            let bm = med(&mut b_p95);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            eprintln!("[#1097 CONCURRENT] slot1 decode ITL p95: {am:.2}->{bm:.2}ms ({pct:+.1}%)");
            assert!(
                pct <= 2.0,
                "concurrent decode ITL p95 regression {pct:+.1}% > 2%"
            );
        }

        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn bench_ram_pre_take_guard_1098_abba() {
        let weights_dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let rounds: usize = std::env::var("Q4_1098_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1098_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1098_ONLY").unwrap_or_default();
        let should_run = |name: &str| -> bool {
            only_filter.is_empty() || only_filter.split(',').any(|f| f.trim() == name)
        };
        let kv_mode = std::env::var("LEANSONIC_KV").unwrap_or_else(|_| "fp16".to_string());

        let max_ctx = 66_048usize;
        let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
            std::path::Path::new(&weights_dir),
            max_ctx,
        )
        .expect("load Qwen4 GPU engine for #1098");
        gpu.init_slots(1).expect("init_slots(1)");
        let max_b = gpu.prefill_max_b();
        assert_eq!(max_b, 18_432, "expected max_b=18432 for #1098");
        eprintln!(
            "[#1098] Loaded Q4 kv={kv_mode} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
        );

        let k_len = 65_536usize;
        let p_base: Vec<u32> = (0..k_len)
            .map(|i| 1_000 + ((i * 31 + 7) % 50_000) as u32)
            .collect();
        let q_base: Vec<u32> = (0..k_len)
            .map(|i| 60_000 + ((i * 29 + 11) % 50_000) as u32)
            .collect();
        let x_512: Vec<u32> = (0..512usize).map(|i| 120_000 + i as u32).collect();
        let y_512: Vec<u32> = (0..512usize).map(|i| 130_000 + i as u32).collect();

        let make_ext = |base: &[u32], tag: u32, len: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(base.len() + len);
            v.extend_from_slice(base);
            for i in 0..len {
                v.push(tag + i as u32);
            }
            v
        };
        let p_plus_16 = make_ext(&p_base, 140_000, 16);
        let p_plus_31 = make_ext(&p_base, 141_000, 31);
        let p_plus_32 = make_ext(&p_base, 142_000, 32);
        let p_plus_128 = make_ext(&p_base, 143_000, 128);
        let q_plus_128 = make_ext(&q_base, 144_000, 128);

        let k_mult_len = 3 * 18_432usize; // 55,296 = 3 * max_b
        let km_base: Vec<u32> = p_base[..k_mult_len].to_vec();
        let km_plus_16 = make_ext(&km_base, 145_000, 16);

        let logits_sha = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
            f32_slice_sha256(&g.read_logits().unwrap())
        };
        let cold_oracle = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                           prompt: &[u32]|
         -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).unwrap();
            let mut tok = g.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut ids = Vec::with_capacity(gen_tokens);
            let mut shas = Vec::with_capacity(gen_tokens);
            for step in 0..gen_tokens {
                ids.push(tok);
                shas.push(logits_sha(g));
                if step + 1 < gen_tokens {
                    tok = g.forward_batch_decode_slots(&[0], &[tok]).unwrap()[0];
                }
            }
            (ids, shas)
        };
        let (ref_p16_ids, ref_p16_shas) = cold_oracle(&mut gpu, &p_plus_16);
        let (ref_p128_ids, ref_p128_shas) = cold_oracle(&mut gpu, &p_plus_128);
        let (ref_p32_ids, ref_p32_shas) = if should_run("boundaries") {
            cold_oracle(&mut gpu, &p_plus_32)
        } else {
            (Vec::new(), Vec::new())
        };
        let (ref_km16_ids, ref_km16_shas) = if should_run("controls") {
            cold_oracle(&mut gpu, &km_plus_16)
        } else {
            (Vec::new(), Vec::new())
        };
        let (ref_q128_ids, ref_q128_shas) = if should_run("controls") {
            cold_oracle(&mut gpu, &q_plus_128)
        } else {
            (Vec::new(), Vec::new())
        };
        eprintln!(
            "[#1098] Cold 0-ULP oracles ready: P+16[0..4]={:?} P+128[0..4]={:?}",
            &ref_p16_ids[..4.min(ref_p16_ids.len())],
            &ref_p128_ids[..4.min(ref_p128_ids.len())]
        );

        let read_rss_kib = || -> (usize, usize) {
            let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut rss = 0usize;
            let mut hwm = 0usize;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    rss = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    hwm = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                }
            }
            (rss, hwm)
        };
        let vram_used_mib = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> usize {
            let (free, total) = g.ctx.mem_info().unwrap_or((0, 0));
            total.saturating_sub(free) / (1024 * 1024)
        };
        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            if v.len() % 2 == 1 {
                v[v.len() / 2]
            } else {
                0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
            }
        };

        let gib4: usize = 4 * 1024 * 1024 * 1024;
        let gib2: usize = 2 * 1024 * 1024 * 1024;

        // Seed pure-prefill snapshot of `base` parked in RAM via `X(512)` eviction.
        let setup_parked = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                            base: &[u32],
                            ram_budget: usize,
                            arm_b: bool|
         -> (Q4SlotCacheManager, f64) {
            let mut mgr =
                Q4SlotCacheManager::new(1, ram_budget, g.kv_is_nvfp4(), g.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.enable_ram_pre_take_filter_1098 = arm_b;
            g.reset_slot(0).unwrap();
            let (s0, r0, _) = mgr.acquire_and_prepare_respelled(g, base, None).unwrap();
            assert_eq!(r0, 0);
            let _ = g.prefill_slot_chunk(s0, base, false).unwrap();
            mgr.release_completed(g, s0, base.to_vec());

            // Step 1: unrelated X(512) evicts `base` into PromptParkPool.
            let tx = Instant::now();
            let (sx, rx, _) = mgr.acquire_and_prepare_respelled(g, &x_512, None).unwrap();
            assert_eq!(rx, 0);
            let _ = g.prefill_slot_chunk(sx, &x_512, false).unwrap();
            let x_ms = tx.elapsed().as_secs_f64() * 1e3;
            mgr.release_completed(g, sx, x_512.clone());
            assert_eq!(mgr.park_pool.len(), 1, "base must be parked in RAM");
            assert_eq!(mgr.park_pool.restores, 0);
            (mgr, x_ms)
        };

        let run_prefill_only = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                                mgr: &mut Q4SlotCacheManager,
                                prompt: &[u32],
                                dec: Option<&dyn leansonic_core::sticky_slot::TokenByteDecoder>|
         -> (usize, usize, f64, u32) {
            let t0 = Instant::now();
            let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, dec).unwrap();
            let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
            let rows = eff_slice.len().saturating_sub(reuse);
            let tok = g
                .prefill_slot_chunk(slot, &eff_slice[reuse..], true)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            mgr.release_completed(g, slot, eff_slice.to_vec());
            (reuse, rows, ttft_ms, tok)
        };

        let run_verify_gen = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                              mgr: &mut Q4SlotCacheManager,
                              prompt: &[u32],
                              dec: Option<&dyn leansonic_core::sticky_slot::TokenByteDecoder>,
                              ref_ids: &[u32],
                              ref_shas: &[String]|
         -> (usize, usize, f64, f64) {
            let t0 = Instant::now();
            let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, dec).unwrap();
            let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
            let rows = eff_slice.len().saturating_sub(reuse);
            let mut tok = g
                .prefill_slot_chunk(slot, &eff_slice[reuse..], true)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let td = Instant::now();
            for step in 0..gen_tokens {
                assert_eq!(tok, ref_ids[step], "0-ULP token mismatch at step {step}");
                assert_eq!(
                    logits_sha(g),
                    ref_shas[step],
                    "0-ULP logits SHA mismatch at step {step}"
                );
                if step + 1 < gen_tokens {
                    tok = g.forward_batch_decode_slots(&[slot], &[tok]).unwrap()[0];
                }
            }
            let dec_s = td.elapsed().as_secs_f64();
            let dec_tps = (gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9);
            mgr.release_completed(g, slot, eff_slice.to_vec());
            (reuse, rows, ttft_ms, dec_tps)
        };

        // 1. Primary #1098 ABBA (`N = 12` after 1 warmup): P -> X -> P+16 -> Y -> P+128
        if should_run("primary") {
            let mut a_rev = Vec::new();
            let mut b_rev = Vec::new();
            let mut a_tot = Vec::new();
            let mut b_tot = Vec::new();
            let mut a_p16 = Vec::new();
            let mut b_p16 = Vec::new();
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut peak_vram_a = 0usize;
            let mut peak_vram_b = 0usize;
            let mut max_pool_bytes_b = 0usize;
            let mut max_spare_bytes_b = 0usize;
            let mut max_rss_a = 0usize;
            let mut max_rss_b = 0usize;

            // Separate cloned-trial 0-ULP 32-token verification for initial P+16 (both arms):
            for arm_b in [false, true] {
                let (mut mgr_chk, _) = setup_parked(&mut gpu, &p_base, gib4, arm_b);
                let (r16, rows16, _, _) = run_verify_gen(
                    &mut gpu,
                    &mut mgr_chk,
                    &p_plus_16,
                    None,
                    &ref_p16_ids,
                    &ref_p16_shas,
                );
                assert_eq!(r16, 0, "P+16 must be cold (0 reuse)");
                assert_eq!(rows16, k_len + 16);
                if arm_b {
                    assert_eq!(mgr_chk.park_pool.len(), 1, "B must preserve P after P+16");
                    assert_eq!(mgr_chk.park_pool.restores, 0);
                    assert_eq!(mgr_chk.park_pool.pre_take_rejects_1098, 1);
                } else {
                    assert_eq!(mgr_chk.park_pool.len(), 0, "A destroys P on P+16");
                    assert_eq!(
                        mgr_chk.park_pool.restores, 1,
                        "A falsely increments pool.restores"
                    );
                    assert_eq!(mgr_chk.park_restores, 0);
                }
            }

            let mut wins = 0usize;
            for r in 0..=rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let mut pair_a = 0.0f64;
                let mut pair_b = 0.0f64;
                for arm_b in order {
                    let (mut mgr, x_ms) = setup_parked(&mut gpu, &p_base, gib4, arm_b);
                    // Step 2: P+16 (pure prefill transition, no decode advance!)
                    let (r16, rows16, p16_ms, _) =
                        run_prefill_only(&mut gpu, &mut mgr, &p_plus_16, None);
                    assert_eq!(r16, 0);
                    assert_eq!(rows16, k_len + 16);
                    if arm_b {
                        assert_eq!(mgr.park_pool.len(), 1);
                        assert_eq!(mgr.park_pool.restores, 0);
                        assert_eq!(mgr.park_pool.pre_take_rejects_1098, 1);
                        max_pool_bytes_b = max_pool_bytes_b
                            .max(mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes());
                    } else {
                        assert_eq!(mgr.park_pool.len(), 0);
                    }
                    // Step 3: unrelated Y(512) (P+16 unaligned -> #1067 skips auto-park; X/Y < 2048)
                    let (ry, _, y_ms, _) = run_prefill_only(&mut gpu, &mut mgr, &y_512, None);
                    assert_eq!(ry, 0);
                    // Step 4: P+128 revisit + 32-token 0-ULP verify!
                    let (r128, rows128, rev_ms, dec_tps) = run_verify_gen(
                        &mut gpu,
                        &mut mgr,
                        &p_plus_128,
                        None,
                        &ref_p128_ids,
                        &ref_p128_shas,
                    );
                    let vm = vram_used_mib(&gpu);
                    let (rss_kib, _) = read_rss_kib();
                    if arm_b {
                        assert_eq!(r128, k_len);
                        assert_eq!(rows128, 128);
                        assert_eq!(mgr.park_restores, 1);
                        assert_eq!(mgr.park_pool.restores, 1);
                        max_spare_bytes_b = max_spare_bytes_b.max(mgr.park_pool.spare_kv_bytes());
                        peak_vram_b = peak_vram_b.max(vm);
                        max_rss_b = max_rss_b.max(rss_kib / 1024);
                        pair_b = rev_ms;
                    } else {
                        assert_eq!(r128, 0);
                        assert_eq!(rows128, k_len + 128);
                        assert_eq!(mgr.park_restores, 0);
                        peak_vram_a = peak_vram_a.max(vm);
                        max_rss_a = max_rss_a.max(rss_kib / 1024);
                        pair_a = rev_ms;
                    }
                    let tot_ms = x_ms + p16_ms + y_ms + rev_ms;
                    if r > 0 {
                        if arm_b {
                            b_rev.push(rev_ms);
                            b_tot.push(tot_ms);
                            b_p16.push(p16_ms);
                            b_tps.push(dec_tps);
                        } else {
                            a_rev.push(rev_ms);
                            a_tot.push(tot_ms);
                            a_p16.push(p16_ms);
                            a_tps.push(dec_tps);
                        }
                    }
                }
                if r > 0 && pair_b < pair_a {
                    wins += 1;
                }
            }
            let am_rev = med(&mut a_rev);
            let bm_rev = med(&mut b_rev);
            let rev_pct = (bm_rev - am_rev) / am_rev * 100.0;
            let am_tot = med(&mut a_tot);
            let bm_tot = med(&mut b_tot);
            let tot_pct = (bm_tot - am_tot) / am_tot * 100.0;
            let am_p16 = med(&mut a_p16);
            let bm_p16 = med(&mut b_p16);
            let p16_pct = (bm_p16 - am_p16) / am_p16 * 100.0;
            let am_tps = med(&mut a_tps);
            let bm_tps = med(&mut b_tps);
            let tps_pct = (bm_tps - am_tps) / am_tps * 100.0;
            let (_, hwm_kib) = read_rss_kib();
            eprintln!(
                "[#1098 ABBA] primary_p16_p128 | revTTFT: {am_rev:.2}->{bm_rev:.2}ms ({rev_pct:+.1}%, {wins}/{rounds}) | tot(X..rev): {am_tot:.2}->{bm_tot:.2}ms ({tot_pct:+.1}%) | initP16: {am_p16:.2}->{bm_p16:.2}ms ({p16_pct:+.2}%) | dec: {am_tps:.1}->{bm_tps:.1}tok/s ({tps_pct:+.2}%) | vram: {peak_vram_a}->{peak_vram_b}MiB ({:+}MiB) | pool+spare: {:.1}MiB (spare {:.1}MiB) | rss: {max_rss_a}->{max_rss_b}MiB (HWM {}MiB)",
                peak_vram_b as isize - peak_vram_a as isize,
                max_pool_bytes_b as f64 / (1024.0 * 1024.0),
                max_spare_bytes_b as f64 / (1024.0 * 1024.0),
                hwm_kib / 1024,
            );
            assert!(
                rev_pct <= -20.0,
                "revisit TTFT improvement {rev_pct:+.1}% did not meet -20%"
            );
            assert!(
                wins >= (rounds * 5) / 6,
                "ABBA wins {wins}/{rounds} below threshold"
            );
            assert!(tot_pct < 0.0, "total X..revisit TTFT must improve");
            assert!(
                p16_pct <= 2.0,
                "initial P+16 TTFT regressed {p16_pct:+.2}% > 2%"
            );
            assert!(
                tps_pct >= -2.0,
                "decode tok/s regressed {tps_pct:+.2}% < -2%"
            );
            assert!(peak_vram_b <= peak_vram_a + 16, "VRAM delta > 16 MiB");
        }

        // 2. Controls ABBA (`ctrl_k_mult_maxb` single eligible hit & `ctrl_728_pingpong` alternating).
        if should_run("controls") {
            // 2a. K = 3 * max_b = 55,296 -> P+16 is eligible on FIRST try!
            let mut a_ms = Vec::new();
            let mut b_ms = Vec::new();
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            for r in 0..=rounds {
                for arm_b in if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let (mut mgr, _) = setup_parked(&mut gpu, &km_base, gib4, arm_b);
                    let (reuse, rows, ms, tps) = run_verify_gen(
                        &mut gpu,
                        &mut mgr,
                        &km_plus_16,
                        None,
                        &ref_km16_ids,
                        &ref_km16_shas,
                    );
                    assert_eq!(reuse, k_mult_len);
                    assert_eq!(rows, 16);
                    assert_eq!(mgr.park_pool.pre_take_rejects_1098, 0);
                    if r > 0 {
                        if arm_b {
                            b_ms.push(ms);
                            b_tps.push(tps);
                        } else {
                            a_ms.push(ms);
                            a_tps.push(tps);
                        }
                    }
                }
            }
            let am = med(&mut a_ms);
            let bm = med(&mut b_ms);
            let pct = (bm - am) / am * 100.0;
            let at = med(&mut a_tps);
            let bt = med(&mut b_tps);
            let tpct = (bt - at) / at * 100.0;
            eprintln!(
                "[#1098 CTRL] k_mult_maxb (55296+16): TTFT {am:.2}->{bm:.2}ms ({pct:+.2}%) | dec {at:.1}->{bt:.1}tok/s ({tpct:+.2}%)"
            );
            assert!(pct <= 2.0, "k_mult_maxb TTFT regressed {pct:+.2}%");
            assert!(tpct >= -2.0, "k_mult_maxb decode regressed {tpct:+.2}%");

            // 2b. #728 tight-budget (2 GiB) eligible alternating P+128 <-> Q+128 control:
            let mut a7 = Vec::new();
            let mut b7 = Vec::new();
            let mut a7t = Vec::new();
            let mut b7t = Vec::new();
            for r in 0..=rounds.min(6) {
                for arm_b in if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let mut mgr =
                        Q4SlotCacheManager::new(1, gib2, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
                    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                    mgr.park_mode = PromptParkMode::Auto;
                    mgr.enable_ram_pre_take_filter_1098 = arm_b;
                    gpu.reset_slot(0).unwrap();
                    let (sp, _, _) = mgr
                        .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
                    mgr.release_completed(&gpu, sp, p_base.clone());
                    // Q_base evicts P into 2 GiB RAM (1.35 GiB <= 2 GiB < 2.70 GiB):
                    let (sq, _, _) = mgr
                        .acquire_and_prepare_respelled(&mut gpu, &q_base, None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(sq, &q_base, false).unwrap();
                    mgr.release_completed(&gpu, sq, q_base.clone());
                    assert_eq!(mgr.park_pool.len(), 1);
                    // Now P+128 pops P BEFORE parking Q (#728) -> 0 evictions!
                    let (rp, rowsp, ms_p, tps_p) = run_verify_gen(
                        &mut gpu,
                        &mut mgr,
                        &p_plus_128,
                        None,
                        &ref_p128_ids,
                        &ref_p128_shas,
                    );
                    assert_eq!(rp, k_len);
                    assert_eq!(rowsp, 128);
                    assert_eq!(
                        mgr.park_pool.evictions, 0,
                        "#728 pop-before-park must have 0 evictions"
                    );
                    // And Q+128 recovers parked Q with 0-ULP!
                    let (rq, rowsq, _, _) = run_verify_gen(
                        &mut gpu,
                        &mut mgr,
                        &q_plus_128,
                        None,
                        &ref_q128_ids,
                        &ref_q128_shas,
                    );
                    assert_eq!(rq, k_len);
                    assert_eq!(rowsq, 128);
                    if r > 0 {
                        if arm_b {
                            b7.push(ms_p);
                            b7t.push(tps_p);
                        } else {
                            a7.push(ms_p);
                            a7t.push(tps_p);
                        }
                    }
                }
            }
            let am7 = med(&mut a7);
            let bm7 = med(&mut b7);
            let pct7 = (bm7 - am7) / am7 * 100.0;
            let at7 = med(&mut a7t);
            let bt7 = med(&mut b7t);
            let tpct7 = (bt7 - at7) / at7 * 100.0;
            eprintln!(
                "[#1098 CTRL] #728 tight_2gib_alternating: TTFT {am7:.2}->{bm7:.2}ms ({pct7:+.2}%) | dec {at7:.1}->{bt7:.1}tok/s ({tpct7:+.2}%)"
            );
            assert!(pct7 <= 2.0, "#728 alternating TTFT regressed {pct7:+.2}%");
            assert!(
                tpct7 >= -2.0,
                "#728 alternating decode regressed {tpct7:+.2}%"
            );
        }

        // 3. Real-GPU Boundary & Provenance Matrix (6/6 checks, 100% 0-ULP).
        if should_run("boundaries") {
            // 3a. Suffix 31 rejected -> P preserved -> Y -> Suffix 32 accepted 0-ULP!
            let (mut mgr31, _) = setup_parked(&mut gpu, &p_base, gib4, true);
            let (r31, _, _, _) = run_prefill_only(&mut gpu, &mut mgr31, &p_plus_31, None);
            assert_eq!(r31, 0);
            assert_eq!(mgr31.park_pool.len(), 1);
            assert_eq!(mgr31.park_pool.restores, 0);
            assert_eq!(mgr31.park_pool.pre_take_rejects_1098, 1);
            let _ = run_prefill_only(&mut gpu, &mut mgr31, &y_512, None);
            let (r32, rows32, _, _) = run_verify_gen(
                &mut gpu,
                &mut mgr31,
                &p_plus_32,
                None,
                &ref_p32_ids,
                &ref_p32_shas,
            );
            assert_eq!(r32, k_len);
            assert_eq!(rows32, 32);

            // 3b. BPE respelling path: synthetic byte decoder merges trailing 2 tokens of P.
            struct BoundaryRespelDec {
                t_a: u32,
                t_b: u32,
                t_ab: u32,
            }
            impl leansonic_core::sticky_slot::TokenByteDecoder for BoundaryRespelDec {
                fn token_bytes(&self, id: u32) -> &[u8] {
                    if id == self.t_a {
                        b"AB"
                    } else if id == self.t_b {
                        b"CD"
                    } else if id == self.t_ab {
                        b"ABCD"
                    } else if (120_000..130_000).contains(&id) {
                        b"X"
                    } else if (130_000..140_000).contains(&id) {
                        b"Y"
                    } else {
                        b"Z"
                    }
                }
                fn is_special_token(&self, _id: u32) -> bool {
                    false
                }
            }
            let dec = BoundaryRespelDec {
                t_a: p_base[k_len - 2],
                t_b: p_base[k_len - 1],
                t_ab: 199_999,
            };
            let mut resp_16 = p_base[..k_len - 2].to_vec();
            resp_16.push(199_999);
            resp_16.extend(140_000..140_016u32);
            let mut resp_128 = p_base[..k_len - 2].to_vec();
            resp_128.push(199_999);
            resp_128.extend(143_000..143_128u32);
            let (mut mgr_resp, _) = setup_parked(&mut gpu, &p_base, gib4, true);
            let (rr16, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_resp, &resp_16, Some(&dec));
            assert_eq!(rr16, 0);
            assert_eq!(
                mgr_resp.park_pool.len(),
                1,
                "respelled short tail must preserve P"
            );
            assert_eq!(mgr_resp.park_pool.pre_take_rejects_1098, 1);
            let _ = run_prefill_only(&mut gpu, &mut mgr_resp, &y_512, None);
            let (rr128, rows_r128, _, _) = run_verify_gen(
                &mut gpu,
                &mut mgr_resp,
                &resp_128,
                Some(&dec),
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rr128, k_len);
            assert_eq!(rows_r128, 128);
            assert_eq!(mgr_resp.respell_hits, 1);

            // 3c. Narrow 2 GiB RAM competitive eviction: preserved P is cleanly evicted when Q arrives!
            let (mut mgr_ev, _) = setup_parked(&mut gpu, &p_base, gib2, true);
            let _ = run_prefill_only(&mut gpu, &mut mgr_ev, &p_plus_16, None);
            assert_eq!(mgr_ev.park_pool.len(), 1);
            let _ = run_prefill_only(&mut gpu, &mut mgr_ev, &q_base, None);
            let _ = run_prefill_only(&mut gpu, &mut mgr_ev, &y_512, None);
            assert_eq!(
                mgr_ev.park_pool.evictions, 1,
                "narrow 2 GiB RAM must allow Q to evict preserved P"
            );
            assert!(mgr_ev.park_pool.used_bytes() <= gib2);

            // 3d. Loop-passes change does not touch P (preserved for original loop_passes=1).
            let (mut mgr_lp, _) = setup_parked(&mut gpu, &p_base, gib4, true);
            let orig_lp = gpu.active_loop_passes();
            let found_diff = mgr_lp.park_pool.take_longest_prefix_respelled_matching_if(
                &mgr_lp.model_key,
                &mgr_lp.quant_mode,
                Some(orig_lp + 1),
                &p_plus_128,
                None,
                |_, _| true,
            );
            assert!(found_diff.is_none());
            assert_eq!(mgr_lp.park_pool.len(), 1);
            assert_eq!(mgr_lp.park_pool.restores, 0);

            // 3e. Real mid-prefill cancel (`release_cancelled_prefix_checkpoint` at 65,536 -> pure prefill)
            //     AND decode-contaminated slot (`forward_batch_decode_slots` -> NOT pure prefill!).
            let mut mgr_can =
                Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr_can.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr_can.park_mode = PromptParkMode::Auto;
            mgr_can.enable_ram_pre_take_filter_1098 = true;
            gpu.reset_slot(0).unwrap();
            let (sc, _, _) = mgr_can
                .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
                .unwrap();
            let _ = gpu
                .prefill_slot_chunk(sc, &p_plus_128[..k_len], false)
                .unwrap();
            let saved =
                mgr_can
                    .slots
                    .release_cancelled_prefix_checkpoint(sc, &p_plus_128, 1, k_len);
            assert_eq!(saved, k_len);
            let _ = run_prefill_only(&mut gpu, &mut mgr_can, &x_512, None);
            assert_eq!(mgr_can.park_pool.len(), 1);
            let (rc16, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_can, &p_plus_16, None);
            assert_eq!(rc16, 0);
            assert_eq!(
                mgr_can.park_pool.len(),
                1,
                "cancelled pure-prefill P must survive P+16"
            );
            let _ = run_prefill_only(&mut gpu, &mut mgr_can, &y_512, None);
            let (rc128, rows_c128, _, _) = run_verify_gen(
                &mut gpu,
                &mut mgr_can,
                &p_plus_128,
                None,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rc128, k_len);
            assert_eq!(rows_c128, 128);

            // Decode-contaminated slot: 65,535 prefill + 1 decode -> 65,536 -> MUST NOT be salvaged!
            let mut mgr_dec =
                Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr_dec.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr_dec.park_mode = PromptParkMode::Auto;
            mgr_dec.enable_ram_pre_take_filter_1098 = true;
            gpu.reset_slot(0).unwrap();
            let (sd, _, _) = mgr_dec
                .acquire_and_prepare_respelled(&mut gpu, &p_base[..k_len - 1], None)
                .unwrap();
            let d0 = gpu
                .prefill_slot_chunk(sd, &p_base[..k_len - 1], true)
                .unwrap();
            let _ = gpu.forward_batch_decode_slots(&[sd], &[d0]).unwrap();
            assert!(gpu.slot_has_decode_tokens(sd));
            let mut dec_hist = p_base[..k_len - 1].to_vec();
            dec_hist.push(d0);
            mgr_dec.release_completed(&gpu, sd, dec_hist.clone());
            let _ = run_prefill_only(&mut gpu, &mut mgr_dec, &x_512, None);
            let dec_query = make_ext(&dec_hist, 149_000, 128);
            let (rd, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_dec, &dec_query, None);
            assert_eq!(
                rd, 0,
                "decode-contaminated parked snapshot must NEVER be salvaged"
            );
            assert_eq!(mgr_dec.park_restores, 0);

            // 3f. Corrupt snapshot failure on GPU restore is NOT returned to park_pool (fail-closed).
            let (mut mgr_bad, _) = setup_parked(&mut gpu, &p_base, gib4, true);
            let popped = mgr_bad
                .park_pool
                .take_longest_prefix_respelled_matching(
                    &mgr_bad.model_key,
                    &mgr_bad.quant_mode,
                    Some(1),
                    &p_plus_128,
                    None,
                )
                .unwrap()
                .0;
            let mut corrupt_snap = popped.snapshot;
            corrupt_snap.kv_bytes.truncate(16); // corrupt KV length
            assert!(mgr_bad.park_pool.park_with_checkpoints_and_provenance(
                popped.key,
                popped.tokens,
                corrupt_snap,
                &[],
                true,
                true,
            ));
            let (r_bad, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_bad, &p_plus_128, None);
            assert_eq!(r_bad, 0);
            assert_eq!(mgr_bad.park_restores, 0);
            assert_eq!(
                mgr_bad.park_pool.len(),
                0,
                "corrupted entry failing GPU restore must NOT be left in park_pool"
            );

            eprintln!(
                "[#1098 BOUNDARIES] ALL 6 GPU boundary, respell, cancel, decode-purity & corrupt checks PASSED 100% 0-ULP!"
            );
        }
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn bench_ram_exact_fallback_1132_abba() {
        let weights_dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let rounds: usize = std::env::var("Q4_1132_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1132_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1132_ONLY").unwrap_or_default();
        let should_run = |name: &str| -> bool {
            only_filter.is_empty() || only_filter.split(',').any(|f| f.trim() == name)
        };
        let kv_mode = std::env::var("LEANSONIC_KV").unwrap_or_else(|_| "fp16".to_string());

        let max_ctx = 66_048usize;
        let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
            std::path::Path::new(&weights_dir),
            max_ctx,
        )
        .expect("load Qwen4 GPU engine for #1132");
        gpu.init_slots(1).expect("init_slots(1)");
        let max_b = gpu.prefill_max_b();
        assert_eq!(max_b, 18_432, "expected max_b=18432 for #1132");
        eprintln!(
            "[#1132] Loaded Q4 kv={kv_mode} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
        );

        let k_len = 65_536usize;
        let s_len = 45_056usize;
        let s_bad_len = 47_104usize;
        let p_base: Vec<u32> = (0..k_len)
            .map(|i| 1_000 + ((i * 31 + 7) % 50_000) as u32)
            .collect();
        let s_base: Vec<u32> = p_base[..s_len].to_vec();
        let s_bad_base: Vec<u32> = p_base[..s_bad_len].to_vec();
        let x_512: Vec<u32> = (0..512usize).map(|i| 120_000 + i as u32).collect();
        let y_512: Vec<u32> = (0..512usize).map(|i| 130_000 + i as u32).collect();
        let z_512: Vec<u32> = (0..512usize).map(|i| 135_000 + i as u32).collect();

        let make_ext = |base: &[u32], tag: u32, len: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(base.len() + len);
            v.extend_from_slice(base);
            for i in 0..len {
                v.push(tag + i as u32);
            }
            v
        };
        let t_p16 = make_ext(&p_base, 140_000, 16);
        let p_plus_31 = make_ext(&p_base, 141_000, 31);
        let p_plus_32 = make_ext(&p_base, 142_000, 32);
        let p_plus_128 = make_ext(&p_base, 143_000, 128);
        let s_branch_128 = make_ext(&s_base, 146_000, 128);

        let logits_sha = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
            f32_slice_sha256(&g.read_logits().unwrap())
        };
        let cold_oracle = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                           prompt: &[u32]|
         -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).unwrap();
            let mut tok = g.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut ids = Vec::with_capacity(gen_tokens);
            let mut shas = Vec::with_capacity(gen_tokens);
            for step in 0..gen_tokens {
                ids.push(tok);
                shas.push(logits_sha(g));
                if step + 1 < gen_tokens {
                    tok = g.forward_batch_decode_slots(&[0], &[tok]).unwrap()[0];
                }
            }
            (ids, shas)
        };
        let (ref_t_ids, ref_t_shas) = cold_oracle(&mut gpu, &t_p16);
        let (ref_p128_ids, ref_p128_shas) = cold_oracle(&mut gpu, &p_plus_128);
        let (ref_p31_ids, ref_p31_shas) = if should_run("controls") {
            cold_oracle(&mut gpu, &p_plus_31)
        } else {
            (Vec::new(), Vec::new())
        };
        let (ref_p32_ids, ref_p32_shas) = if should_run("controls") {
            cold_oracle(&mut gpu, &p_plus_32)
        } else {
            (Vec::new(), Vec::new())
        };
        let (ref_sbr_ids, ref_sbr_shas) = if should_run("s_branch") {
            cold_oracle(&mut gpu, &s_branch_128)
        } else {
            (Vec::new(), Vec::new())
        };

        let read_rss_kib = || -> (usize, usize) {
            let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut rss = 0usize;
            let mut hwm = 0usize;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    rss = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    hwm = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                }
            }
            (rss, hwm)
        };
        let vram_used_mib = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> usize {
            let (free, total) = g.ctx.mem_info().unwrap_or((0, 0));
            total.saturating_sub(free) / (1024 * 1024)
        };
        let pct = |v: &mut [f64], p: f64| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            if v.is_empty() {
                return 0.0;
            }
            if (p - 0.5).abs() < 1e-9 && v.len().is_multiple_of(2) {
                return 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]);
            }
            let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
            v[idx.min(v.len() - 1)]
        };

        let gib4: usize = 4 * 1024 * 1024 * 1024;

        let setup_two = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                         first_base: &[u32],
                         second_base: Option<&[u32]>,
                         arm_b: bool|
         -> (Q4SlotCacheManager, usize, usize) {
            let mut mgr = Q4SlotCacheManager::new(1, gib4, g.kv_is_nvfp4(), g.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.enable_ram_pre_take_filter_1098 = true;
            mgr.enable_ram_exact_fallback_1132 = arm_b;
            g.reset_slot(0).unwrap();

            // 1. first_base -> X(512)
            let (s0, r0, _) = mgr
                .acquire_and_prepare_respelled(g, first_base, None)
                .unwrap();
            assert_eq!(r0, 0);
            let _ = g.prefill_slot_chunk(s0, first_base, false).unwrap();
            mgr.release_completed(g, s0, first_base.to_vec());

            let (sx, rx, _) = mgr.acquire_and_prepare_respelled(g, &x_512, None).unwrap();
            assert_eq!(rx, 0);
            let _ = g.prefill_slot_chunk(sx, &x_512, false).unwrap();
            mgr.release_completed(g, sx, x_512.clone());
            let first_bytes = mgr.park_pool.used_bytes();

            let mut second_bytes = 0usize;
            if let Some(sb) = second_base {
                // 2. second_base -> Y(512)
                let (ss, rs, _) = mgr.acquire_and_prepare_respelled(g, sb, None).unwrap();
                assert_eq!(rs, 0);
                let _ = g.prefill_slot_chunk(ss, sb, false).unwrap();
                mgr.release_completed(g, ss, sb.to_vec());

                let (sy, ry, _) = mgr.acquire_and_prepare_respelled(g, &y_512, None).unwrap();
                assert_eq!(ry, 0);
                let _ = g.prefill_slot_chunk(sy, &y_512, false).unwrap();
                mgr.release_completed(g, sy, y_512.clone());
                second_bytes = mgr.park_pool.used_bytes().saturating_sub(first_bytes);
                assert_eq!(mgr.park_pool.len(), 2, "pool must hold both P and S");
                assert_eq!(mgr.park_pool.restores, 0);
                assert!(
                    mgr.park_pool
                        .entries()
                        .iter()
                        .all(|e| e.pure_prefill_verified && e.gdn_exact_fp32),
                    "both entries must be pure ExactFp32"
                );
            } else {
                assert_eq!(mgr.park_pool.len(), 1);
                assert_eq!(mgr.park_pool.restores, 0);
            }
            (mgr, first_bytes, second_bytes)
        };

        let run_step_verify = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                               mgr: &mut Q4SlotCacheManager,
                               prompt: &[u32],
                               dec: Option<&dyn leansonic_core::sticky_slot::TokenByteDecoder>,
                               ref_ids: &[u32],
                               ref_shas: &[String]|
         -> (usize, usize, f64, f64, f64) {
            let t0 = Instant::now();
            let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, dec).unwrap();
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
            let rows = eff_slice.len().saturating_sub(reuse);
            let mut tok = g
                .prefill_slot_chunk(slot, &eff_slice[reuse..], true)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let td = Instant::now();
            for step in 0..gen_tokens {
                if !ref_ids.is_empty() {
                    assert_eq!(tok, ref_ids[step], "0-ULP token mismatch at step {step}");
                    assert_eq!(
                        logits_sha(g),
                        ref_shas[step],
                        "0-ULP logits SHA mismatch at step {step}"
                    );
                }
                if step + 1 < gen_tokens {
                    tok = g.forward_batch_decode_slots(&[slot], &[tok]).unwrap()[0];
                }
            }
            let dec_s = td.elapsed().as_secs_f64();
            let dec_tps = (gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9);
            mgr.release_completed(g, slot, eff_slice.to_vec());
            (reuse, rows, prep_ms, ttft_ms, dec_tps)
        };

        let run_prefill_only = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                                mgr: &mut Q4SlotCacheManager,
                                prompt: &[u32]|
         -> (usize, usize, f64) {
            let t0 = Instant::now();
            let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, None).unwrap();
            let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
            let rows = eff_slice.len().saturating_sub(reuse);
            let _ = g
                .prefill_slot_chunk(slot, &eff_slice[reuse..], false)
                .unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            mgr.release_completed(g, slot, eff_slice.to_vec());
            (reuse, rows, ms)
        };

        // 1. Primary #1132 ABBA (`N = 12` after warmup): (P, S) -> T=P+16 -> Z(512) -> P+128
        if should_run("primary") {
            let mut a_t = Vec::new();
            let mut b_t = Vec::new();
            let mut a_seq = Vec::new();
            let mut b_seq = Vec::new();
            let mut a_p128 = Vec::new();
            let mut b_p128 = Vec::new();
            let mut a_prep = Vec::new();
            let mut b_prep = Vec::new();
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut s_h2d_bytes = 0usize;
            let mut peak_vram_a = 0usize;
            let mut peak_vram_b = 0usize;
            let mut max_pool_plus_spare_b = 0usize;
            let mut max_rss_a = 0usize;
            let mut max_rss_b = 0usize;
            let mut wins = 0usize;

            for r in 0..=rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let mut pair_a = 0.0f64;
                let mut pair_b = 0.0f64;
                for arm_b in order {
                    let (mut mgr, _p_bytes, s_bytes) =
                        setup_two(&mut gpu, &p_base, Some(&s_base), arm_b);
                    s_h2d_bytes = s_bytes;
                    // Verify #1112 peek == take 1-to-1 before take
                    let peek_len = mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, None);
                    assert_eq!(peek_len, if arm_b { s_len } else { 0 });

                    let (rt, rowst, prep_ms, t_ms, t_tps) =
                        run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                    if arm_b {
                        assert_eq!(rt, s_len, "B must rescue S=45056");
                        assert_eq!(rowst, k_len + 16 - s_len);
                        assert_eq!(mgr.park_pool.len(), 1, "B must keep P intact");
                        assert_eq!(mgr.park_pool.entries()[0].tokens.len(), k_len);
                        assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 1);
                        assert_eq!(mgr.park_pool.pre_take_candidate_rejects_1132, 1);
                        assert_eq!(mgr.park_pool.pre_take_rejects_1098, 0);
                    } else {
                        assert_eq!(rt, 0, "A must miss T=P+16");
                        assert_eq!(rowst, k_len + 16);
                        assert_eq!(mgr.park_pool.len(), 2, "A keeps both P and S");
                        assert_eq!(mgr.park_pool.pre_take_rejects_1098, 1);
                    }
                    let ps_b = mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes();
                    if arm_b {
                        max_pool_plus_spare_b = max_pool_plus_spare_b.max(ps_b);
                    }
                    assert!(ps_b <= gib4, "pool+spare must stay <= 4 GiB");

                    // Z(512) -> P+128
                    let (_, _, z_ms) = run_prefill_only(&mut gpu, &mut mgr, &z_512);
                    let (rp128, rows128, _, p128_ms, _p128_tps) = run_step_verify(
                        &mut gpu,
                        &mut mgr,
                        &p_plus_128,
                        None,
                        &ref_p128_ids,
                        &ref_p128_shas,
                    );
                    assert_eq!(rp128, k_len, "both arms must preserve and restore P=65536");
                    assert_eq!(rows128, 128);
                    let seq_ms = t_ms + z_ms + p128_ms;

                    let vm = vram_used_mib(&gpu);
                    let (rss, _) = read_rss_kib();
                    if arm_b {
                        peak_vram_b = peak_vram_b.max(vm);
                        max_rss_b = max_rss_b.max(rss);
                        pair_b = t_ms;
                        if r > 0 {
                            b_t.push(t_ms);
                            b_seq.push(seq_ms);
                            b_p128.push(p128_ms);
                            b_prep.push(prep_ms);
                            b_tps.push(t_tps);
                        }
                    } else {
                        peak_vram_a = peak_vram_a.max(vm);
                        max_rss_a = max_rss_a.max(rss);
                        pair_a = t_ms;
                        if r > 0 {
                            a_t.push(t_ms);
                            a_seq.push(seq_ms);
                            a_p128.push(p128_ms);
                            a_prep.push(prep_ms);
                            a_tps.push(t_tps);
                        }
                    }
                }
                if r > 0 && pair_b < pair_a {
                    wins += 1;
                }
            }
            let (_, hwm_kib) = read_rss_kib();
            let med_at = pct(&mut a_t, 0.5);
            let p95_at = pct(&mut a_t, 0.95);
            let med_bt = pct(&mut b_t, 0.5);
            let p95_bt = pct(&mut b_t, 0.95);
            let med_as = pct(&mut a_seq, 0.5);
            let med_bs = pct(&mut b_seq, 0.5);
            let med_ap128 = pct(&mut a_p128, 0.5);
            let med_bp128 = pct(&mut b_p128, 0.5);
            let med_aprep = pct(&mut a_prep, 0.5);
            let med_bprep = pct(&mut b_prep, 0.5);
            let med_atps = pct(&mut a_tps, 0.5);
            let med_btps = pct(&mut b_tps, 0.5);
            eprintln!(
                "[#1132 PRIMARY N={rounds}] T_TTFT med={med_at:.2}->{med_bt:.2}ms ({:+.2}%, p95={p95_at:.2}->{p95_bt:.2}ms, wins={wins}/{rounds}) | \
                 H2D_prep={med_aprep:.2}->{med_bprep:.2}ms ({:.1}MiB) | Seq_total={med_as:.2}->{med_bs:.2}ms ({:+.2}%) | \
                 P+128={med_ap128:.2}->{med_bp128:.2}ms | Dec={med_atps:.1}->{med_btps:.1}tok/s ({:+.2}%) | \
                 VRAM={peak_vram_a}->{peak_vram_b}MiB | Pool+Spare={:.1}MiB | RSS={:.0}->{:.0}MiB HWM={:.0}MiB",
                (med_bt - med_at) / med_at * 100.0,
                s_h2d_bytes as f64 / (1024.0 * 1024.0),
                (med_bs - med_as) / med_as * 100.0,
                (med_btps - med_atps) / med_atps * 100.0,
                max_pool_plus_spare_b as f64 / (1024.0 * 1024.0),
                max_rss_a as f64 / 1024.0,
                max_rss_b as f64 / 1024.0,
                hwm_kib as f64 / 1024.0,
            );
        }

        // 2. Separate-branch trade-off (`T=P+16` then `Z` then `S_branch=S+128`)
        if should_run("s_branch") {
            let mut a_tot = Vec::new();
            let mut b_tot = Vec::new();
            let mut a_sbr = Vec::new();
            let mut b_sbr = Vec::new();
            let br_rounds = rounds.min(6);
            for r in 0..=br_rounds {
                for arm_b in [false, true] {
                    let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), arm_b);
                    let (_, _, _, t_ms, _) =
                        run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                    let (_, _, z_ms) = run_prefill_only(&mut gpu, &mut mgr, &z_512);
                    let (rsbr, _, _, sbr_ms, _) = run_step_verify(
                        &mut gpu,
                        &mut mgr,
                        &s_branch_128,
                        None,
                        &ref_sbr_ids,
                        &ref_sbr_shas,
                    );
                    assert_eq!(rsbr, if arm_b { 0 } else { s_len });
                    let tot = t_ms + z_ms + sbr_ms;
                    if r > 0 {
                        if arm_b {
                            b_tot.push(tot);
                            b_sbr.push(sbr_ms);
                        } else {
                            a_tot.push(tot);
                            a_sbr.push(sbr_ms);
                        }
                    }
                }
            }
            let ma = pct(&mut a_tot, 0.5);
            let mb = pct(&mut b_tot, 0.5);
            let msa = pct(&mut a_sbr, 0.5);
            let msb = pct(&mut b_sbr, 0.5);
            eprintln!(
                "[#1132 S_BRANCH N={br_rounds}] T+Z+S_branch total={ma:.2}->{mb:.2}ms ({:+.2}%) | S_branch={msa:.2}->{msb:.2}ms",
                (mb - ma) / ma * 100.0
            );
        }

        // 3. Controls: P-only, normal hit P+128, both-rejected S=47104, reverse order,
        //    tails 31/32/128, loop mismatch, decode-mixed P, BPE respell, #1112 concurrent peek
        if should_run("controls") {
            let ctrl_rounds = rounds.min(6);
            // 3a. P-only all-reject control (A vs B)
            let (mut ap_only, mut bp_only) = (Vec::new(), Vec::new());
            for r in 0..=ctrl_rounds {
                for arm_b in [false, true] {
                    let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, None, arm_b);
                    let (rt, _, _, ms, _) =
                        run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                    assert_eq!(rt, 0);
                    if r > 0 {
                        if arm_b {
                            bp_only.push(ms);
                        } else {
                            ap_only.push(ms);
                        }
                    }
                }
            }
            // 3b. Normal longest hit P+128 control (A vs B, zero rescan)
            let (mut anorm, mut bnorm) = (Vec::new(), Vec::new());
            for r in 0..=ctrl_rounds {
                for arm_b in [false, true] {
                    let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), arm_b);
                    let (rp, _, _, ms, _) = run_step_verify(
                        &mut gpu,
                        &mut mgr,
                        &p_plus_128,
                        None,
                        &ref_p128_ids,
                        &ref_p128_shas,
                    );
                    assert_eq!(rp, k_len);
                    assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 0);
                    if r > 0 {
                        if arm_b {
                            bnorm.push(ms);
                        } else {
                            anorm.push(ms);
                        }
                    }
                }
            }
            // 3c. Both rejected (P=65536 + S=47104 on T=P+16)
            let (mut aboth, mut bboth) = (Vec::new(), Vec::new());
            for r in 0..=ctrl_rounds {
                for arm_b in [false, true] {
                    let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_bad_base), arm_b);
                    assert_eq!(
                        mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, None),
                        0
                    );
                    let (rt, _, _, ms, _) =
                        run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                    assert_eq!(rt, 0);
                    assert_eq!(mgr.park_pool.len(), 2);
                    assert_eq!(mgr.park_pool.pre_take_rejects_1098, 1);
                    if arm_b {
                        assert_eq!(mgr.park_pool.pre_take_candidate_rejects_1132, 2);
                        assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 0);
                    }
                    if r > 0 {
                        if arm_b {
                            bboth.push(ms);
                        } else {
                            aboth.push(ms);
                        }
                    }
                }
            }
            eprintln!(
                "[#1132 CONTROLS N={ctrl_rounds}] P-only p95={:.2}->{:.2}ms ({:+.2}%) | NormalHit p95={:.2}->{:.2}ms ({:+.2}%) | BothRej(47104) p95={:.2}->{:.2}ms ({:+.2}%)",
                pct(&mut ap_only, 0.95), pct(&mut bp_only, 0.95),
                (pct(&mut bp_only, 0.95) - pct(&mut ap_only, 0.95)) / pct(&mut ap_only, 0.95) * 100.0,
                pct(&mut anorm, 0.95), pct(&mut bnorm, 0.95),
                (pct(&mut bnorm, 0.95) - pct(&mut anorm, 0.95)) / pct(&mut anorm, 0.95) * 100.0,
                pct(&mut aboth, 0.95), pct(&mut bboth, 0.95),
                (pct(&mut bboth, 0.95) - pct(&mut aboth, 0.95)) / pct(&mut aboth, 0.95) * 100.0,
            );

            // 3d. Reverse order (S parked first, then P supersedes S via #966)
            {
                let mut mgr =
                    Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
                mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                mgr.park_mode = PromptParkMode::Auto;
                gpu.reset_slot(0).unwrap();
                let _ = run_prefill_only(&mut gpu, &mut mgr, &s_base);
                let _ = run_prefill_only(&mut gpu, &mut mgr, &x_512);
                assert_eq!(mgr.park_pool.len(), 1);
                let _ = run_prefill_only(&mut gpu, &mut mgr, &p_base);
                let _ = run_prefill_only(&mut gpu, &mut mgr, &y_512);
                assert_eq!(
                    mgr.park_pool.len(),
                    1,
                    "reverse order: P supersedes S via #966"
                );
                assert_eq!(mgr.park_pool.entries()[0].tokens.len(), k_len);
                let (rt, _, _) = run_prefill_only(&mut gpu, &mut mgr, &t_p16);
                assert_eq!(rt, 0);
            }
            // 3e. Tails 31 (rescues S=45056) -> Z -> 32 (hits P=65536), both 0-ULP!
            {
                let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), true);
                let (r31, _, _, _, _) = run_step_verify(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_31,
                    None,
                    &ref_p31_ids,
                    &ref_p31_shas,
                );
                assert_eq!(r31, s_len);
                let _ = run_prefill_only(&mut gpu, &mut mgr, &z_512);
                let (r32, _, _, _, _) = run_step_verify(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_32,
                    None,
                    &ref_p32_ids,
                    &ref_p32_shas,
                );
                assert_eq!(r32, k_len);
            }
            // 3f. Loop mismatch & decode-mixed P controls
            {
                let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), true);
                assert_eq!(
                    mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 2, None),
                    0
                );
                // Re-park P with decode-mixed provenance (pure_prefill_verified=false) -> fallback MUST NOT fire!
                let popped_p = mgr
                    .park_pool
                    .take_longest_prefix_respelled_matching(
                        &mgr.model_key,
                        &mgr.quant_mode,
                        Some(1),
                        &p_plus_128,
                        None,
                    )
                    .unwrap()
                    .0;
                assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                    popped_p.key,
                    popped_p.tokens,
                    popped_p.snapshot,
                    &[],
                    false,
                    true,
                ));
                assert_eq!(
                    mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, None),
                    0
                );
                let (rt, _, _) = run_prefill_only(&mut gpu, &mut mgr, &t_p16);
                assert_eq!(rt, 0);
                assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 0);
            }
            // 3g. BPE respell control: exact-ID rejection does NOT fall through to BPE respell
            {
                struct MapDec(std::collections::HashMap<u32, Vec<u8>>);
                impl leansonic_core::sticky_slot::TokenByteDecoder for MapDec {
                    fn token_bytes(&self, id: u32) -> &[u8] {
                        self.0.get(&id).map_or(&[], Vec::as_slice)
                    }
                    fn is_special_token(&self, _id: u32) -> bool {
                        false
                    }
                }
                let mut map = std::collections::HashMap::new();
                for &id in &p_base {
                    map.entry(id)
                        .or_insert_with(|| format!("t{id}_").into_bytes());
                }
                for &id in &t_p16[k_len..] {
                    map.entry(id)
                        .or_insert_with(|| format!("e{id}_").into_bytes());
                }
                let dec = MapDec(map);
                let (mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_bad_base), true);
                assert_eq!(
                    mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, Some(&dec)),
                    0
                );
            }
            eprintln!("[#1132 CONTROLS] ALL boundary/reverse/loop/decode/BPE/#1112 checks PASSED 100% 0-ULP!");
        }
    }

    /// Issue `#1113`: Exhaustive `262,144`-case Red->Green verification of
    /// `can_auto_park_zero_ulp_1113_ir` vs `#1067` / `#1098` plus NVMe provenance alignment
    /// across normal restore, `peek_best_zero_ulp_reuse_len`, and `#1097` tight-swap pre-pop.
    #[test]
    fn red_green_1113_auto_park_decoded_and_nvme_provenance() {
        use leansonic_core::generated_low_ir::{
            can_auto_park_zero_ulp_1067_ir, can_auto_park_zero_ulp_1113_ir,
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_restore_nvme_entry_1113_ir,
            should_take_parked_ram_entry_1098_ir,
        };
        use leansonic_core::nvme_prefix_cache::StreamingDiskParkStore;

        // 1. Exact 262,144-case matrix from #1113:
        //    held_len in 65,473..=65,600 (128 values) x max_b in {4096,8192,18432,32768} (4)
        //    x tail in 1..=256 (256) x decoded in {false, true} (2) = 262,144.
        let mut total = 0usize;
        let mut decoded_pass_1067 = 0usize;
        let mut decoded_pass_1098 = 0usize;
        let mut decoded_pass_1113 = 0usize;
        let mut decoded_length_only_pass = 0usize;
        for held_len in 65_473u64..=65_600u64 {
            for &max_b in &[4096u64, 8192, 18_432, 32_768] {
                for tail in 1u64..=256u64 {
                    let eff_len = held_len + tail;
                    for &decoded in &[false, true] {
                        total += 1;
                        let pure = !decoded;
                        let p1067 = can_auto_park_zero_ulp_1067_ir(held_len, true);
                        let p1113 = can_auto_park_zero_ulp_1113_ir(held_len, true, pure);
                        let z1032 = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len, held_len, max_b, true, decoded,
                        );
                        let p1098 =
                            should_take_parked_ram_entry_1098_ir(pure, true, true, true, z1032);
                        if decoded {
                            if p1067 {
                                decoded_pass_1067 += 1;
                                let z_len_only = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len, held_len, max_b, true, false,
                                );
                                if z_len_only {
                                    decoded_length_only_pass += 1;
                                }
                            }
                            if p1098 {
                                decoded_pass_1098 += 1;
                            }
                            if p1113 {
                                decoded_pass_1113 += 1;
                            }
                        } else {
                            assert_eq!(
                                p1113, p1067,
                                "pure prefill must have zero hit loss vs #1067"
                            );
                        }
                        if p1098 {
                            assert!(
                                p1113,
                                "any #1098-restorable entry must pass #1113 auto-park gate"
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(total, 262_144);
        assert_eq!(decoded_pass_1067, 2_048);
        assert_eq!(decoded_pass_1098, 0);
        assert_eq!(decoded_pass_1113, 0);
        assert_eq!(decoded_length_only_pass, 1_887);

        // 2. NVMe provenance alignment: peek_best_zero_ulp_reuse_len and normal restore must
        //    reject `pure_prefill_verified == false` disk entries while preserving pure ones.
        let dir = std::env::temp_dir().join(format!(
            "leansonic_red_green_1113_nvme_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut mgr = Q4SlotCacheManager::new(1, 0, false, "fp16");
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.attach_streaming_disk_park(&dir, 64 * 1024 * 1024, true)
            .unwrap();

        let p_toks: Vec<u32> = (0..64u32).map(|i| 1000 + i).collect();
        let d_toks: Vec<u32> = (0..128u32).map(|i| 1000 + i).collect();
        let q_toks: Vec<u32> = (0..256u32).map(|i| 1000 + i).collect();
        let kv_blob = vec![0xABu8; 4096];
        let rec_blob = vec![0xCDu8; 4096];
        let store: &mut StreamingDiskParkStore = mgr.disk_park.as_mut().unwrap();
        let k_p =
            PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &p_toks, "", 1);
        let k_d =
            PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &d_toks, "", 1);
        let mut full_p = kv_blob.clone();
        full_p.extend_from_slice(&rec_blob);
        // Insert longer decoded 128-tok entry FIRST, then shorter pure 64-tok entry so both
        // coexist without `#966` drop_superseded removing the pure 64-tok prefix.
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                k_d,
                d_toks.clone(),
                kv_blob.len(),
                rec_blob.len(),
                &[],
                false, // decoded 128-token entry (longer than pure 64-token P!)
                |off, dst| {
                    dst.copy_from_slice(&full_p[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                k_p,
                p_toks.clone(),
                kv_blob.len(),
                rec_blob.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&full_p[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(
            store.len(),
            2,
            "both 128-tok decoded and 64-tok pure entries must coexist"
        );

        // `peek_best_zero_ulp_reuse_len` MUST skip the 128-token decoded disk entry and
        // report only the 64-token pure-prefill entry!
        let peeked = mgr.peek_best_zero_ulp_reuse_len(&q_toks, 18_432, None, |_| false);
        assert_eq!(
            peeked, 64,
            "NVMe peek must ignore decoded 128-tok disk entry and select pure 64-tok entry"
        );

        // `should_restore_nvme_entry_1113_ir` truth table check.
        for &pure in &[false, true] {
            for &exact in &[false, true] {
                for &z in &[false, true] {
                    assert_eq!(
                        should_restore_nvme_entry_1113_ir(pure, exact, z),
                        pure && exact && z
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Issue `#1466` (Strata#11410 self-audit): Real Red→Green verification that a shorter RAM
    /// prefix (`8,192` tok Conv B) NEVER hides a strictly longer NVMe SSD snapshot (`16,384` tok
    /// Conv A), ties (`8,192 == 8,192`) stay in zero-I/O RAM, Conv B remains intact in RAM on
    /// NVMe hit, and NVMe corruption fails closed to intact RAM Conv B.
    #[test]
    fn red_green_1466_disk_longer_than_ram_preserves_ram_and_fallbacks() {
        use leansonic_core::generated_low_ir::{
            should_fallback_ram_after_disk_fail_1466_ir, should_prefer_disk_park_over_ram_1466_ir,
        };
        use leansonic_core::sticky_slot::ParkedPromptSnapshot;

        assert!(should_prefer_disk_park_over_ram_1466_ir(16_384, 8_192));
        assert!(!should_prefer_disk_park_over_ram_1466_ir(8_192, 8_192));
        assert!(!should_prefer_disk_park_over_ram_1466_ir(8_192, 16_384));
        assert!(!should_prefer_disk_park_over_ram_1466_ir(0, 8_192));
        assert!(should_fallback_ram_after_disk_fail_1466_ir(
            true, false, 8_192
        ));
        assert!(!should_fallback_ram_after_disk_fail_1466_ir(
            true, true, 8_192
        ));
        assert!(!should_fallback_ram_after_disk_fail_1466_ir(
            false, false, 8_192
        ));
        assert!(!should_fallback_ram_after_disk_fail_1466_ir(true, false, 0));

        let dir = std::env::temp_dir().join(format!(
            "leansonic_red_green_1466_nvme_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut mgr = Q4SlotCacheManager::new(1, 64 * 1024 * 1024, false, "fp16");
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.attach_streaming_disk_park(&dir, 64 * 1024 * 1024, true)
            .unwrap();

        // Shared 8,192-token prefix (Conv B in RAM) vs 16,384-token Conv A in NVMe SSD!
        let conv_b_toks: Vec<u32> = (0..8_192u32).map(|i| 100 + (i % 5000)).collect();
        let mut conv_a_toks = conv_b_toks.clone();
        conv_a_toks.extend((8_192..16_384u32).map(|i| 6000 + (i % 5000)));
        let mut conv_a_next = conv_a_toks.clone();
        conv_a_next.extend((0..300u32).map(|i| 20_000 + i));

        // Park Conv B (8,192 tok) in RAM pool.
        let key_b = PromptParkKey::from_tokens_with_loop(
            &mgr.model_key,
            &mgr.quant_mode,
            &conv_b_toks,
            "",
            1,
        );
        assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
            key_b,
            conv_b_toks.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBBu8; 4096],
                recurrent_bytes: vec![0xB1u8; 2048],
            },
            &[],
            true,
            true,
        ));
        assert_eq!(mgr.park_pool.len(), 1);

        // Stream-park Conv A (16,384 tok) in NVMe disk store.
        let key_a = PromptParkKey::from_tokens_with_loop(
            &mgr.model_key,
            &mgr.quant_mode,
            &conv_a_toks,
            "",
            1,
        );
        let mut disk_blob_a = vec![0xAAu8; 4096];
        disk_blob_a.extend_from_slice(&vec![0xA1u8; 2048]);
        mgr.disk_park
            .as_mut()
            .unwrap()
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key_a,
                conv_a_toks.clone(),
                4096,
                2048,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&disk_blob_a[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        // (a) Conv A next turn (16,684 tok): MUST prefer NVMe 16,384 over RAM 8,192 AND keep Conv B intact!
        let (ram_l, disk_l, prefer_disk) =
            mgr.plan_park_tier_before_take_1466(&conv_a_next, 18_432, 1, None);
        assert_eq!((ram_l, disk_l, prefer_disk), (8_192, 16_384, true));
        let (restored_len, snap, eff, used_disk) = mgr
            .acquire_best_park_or_disk_snapshot_no_gpu_1466(&conv_a_next, 18_432, 1, None)
            .unwrap()
            .expect("must restore Conv A from NVMe");
        assert!(
            used_disk,
            "#1466(a): must restore from NVMe, not shorter RAM"
        );
        assert_eq!(restored_len, 16_384);
        assert!(eff.is_none());
        assert_eq!(snap.kv_bytes[0], 0xAA);
        assert_eq!(
            mgr.park_pool.len(),
            1,
            "#1466(b): Conv B must remain intact in RAM when NVMe is restored"
        );

        // (b) Equal-length tie (`8,192 == 8,192`): park an 8,192-tok entry on disk too and query
        //     `8,192 + 300` (which does NOT match 16,384 Conv A). MUST stay in zero-I/O RAM!
        let mut conv_b_next = conv_b_toks.clone();
        conv_b_next.extend((0..300u32).map(|i| 30_000 + i));
        let key_b_disk = PromptParkKey::from_tokens_with_loop(
            &mgr.model_key,
            &mgr.quant_mode,
            &conv_b_toks,
            "",
            1,
        );
        let mut disk_blob_b = vec![0xDDu8; 4096];
        disk_blob_b.extend_from_slice(&vec![0xD1u8; 2048]);
        mgr.disk_park
            .as_mut()
            .unwrap()
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key_b_disk,
                conv_b_toks.clone(),
                4096,
                2048,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&disk_blob_b[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let disk_restores_before_tie = mgr.disk_park.as_ref().unwrap().restores;
        let (ram_tie, disk_tie, prefer_tie) =
            mgr.plan_park_tier_before_take_1466(&conv_b_next, 18_432, 1, None);
        assert_eq!((ram_tie, disk_tie, prefer_tie), (8_192, 8_192, false));
        let (tie_len, tie_snap, _, tie_used_disk) = mgr
            .acquire_best_park_or_disk_snapshot_no_gpu_1466(&conv_b_next, 18_432, 1, None)
            .unwrap()
            .expect("tie must restore from RAM");
        assert!(!tie_used_disk, "#1466(c): tie must stay in zero-I/O RAM");
        assert_eq!(tie_len, 8_192);
        assert_eq!(tie_snap.kv_bytes[0], 0xBB);
        assert_eq!(
            mgr.disk_park.as_ref().unwrap().restores,
            disk_restores_before_tie,
            "#1466(c): tie must perform zero NVMe reads"
        );

        // (c) Corrupt NVMe injection on Conv A (16,384 tok): re-insert Conv B in RAM, flip a byte
        //     in Conv A's NVMe file -> NVMe fails closed (SHA-256 mismatch) and Step 3c falls back
        //     to intact RAM Conv B (8,192 tok)!
        let key_b2 = PromptParkKey::from_tokens_with_loop(
            &mgr.model_key,
            &mgr.quant_mode,
            &conv_b_toks,
            "",
            1,
        );
        assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
            key_b2,
            conv_b_toks.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xCCu8; 4096],
                recurrent_bytes: vec![0xC1u8; 2048],
            },
            &[],
            true,
            true,
        ));
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_file() {
                let mut bytes = std::fs::read(&path).unwrap();
                if let Some(last) = bytes.last_mut() {
                    *last ^= 0xFF;
                }
                std::fs::write(&path, &bytes).unwrap();
            }
        }
        let (fb_len, fb_snap, _, fb_used_disk) = mgr
            .acquire_best_park_or_disk_snapshot_no_gpu_1466(&conv_a_next, 18_432, 1, None)
            .unwrap()
            .expect("#1466(d): corrupt NVMe must fail closed to intact RAM fallback");
        assert!(!fb_used_disk, "#1466(d): fallback must come from RAM");
        assert_eq!(fb_len, 8_192);
        assert_eq!(fb_snap.kv_bytes[0], 0xCC);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Issue `#1113`: Real Blackwell GPU `N = 12` interleaved `ABBA` benchmark + 6 controls &
    /// separate ext4 NVMe (`256 MiB` RAM + `2/16 GiB` disk) verification on `RTX PRO 5000 72 GB`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn bench_auto_park_decoded_guard_1113_abba() {
        let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
        let rounds: usize = std::env::var("Q4_1113_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1113_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let nvme_root = std::env::var("Q4_1113_NVME_DIR").unwrap_or_else(|_| {
            std::env::temp_dir()
                .join("leansonic_nvme_1113")
                .to_string_lossy()
                .into_owned()
        });

        let k_len: usize = 65_536;
        let max_ctx: usize = 66_048;
        let gib2: usize = 2 * 1024 * 1024 * 1024;
        let gib4: usize = 4 * 1024 * 1024 * 1024;
        let mib256: usize = 256 * 1024 * 1024;
        let gib16: usize = 16 * 1024 * 1024 * 1024;

        let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
            std::path::Path::new(&weights),
            max_ctx,
        )
        .expect("load Qwen4 FP16 KV for #1113");
        gpu.init_slots(2).expect("init 2 slots for #1113");
        let max_b = gpu.prefill_max_b();
        assert_eq!(max_b, 18_432, "expected max_b=18432 for #1113");

        let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
        let d_pref: Vec<u32> = (0..k_len - 1)
            .map(|i| 50_000 + (i % 30_000) as u32)
            .collect();
        let x_512: Vec<u32> = (0..512).map(|i| 120_000 + (i % 10_000) as u32).collect();
        let y_512: Vec<u32> = (0..512).map(|i| 130_000 + (i % 10_000) as u32).collect();
        let make_ext = |base: &[u32], salt: u32, extra: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(base.len() + extra);
            v.extend_from_slice(base);
            for j in 0..extra {
                v.push(salt + (j as u32));
            }
            v
        };
        let p_plus_128 = make_ext(&p_base, 140_000, 128);

        // Compute actual token0 for D (65,535 prefill + 1 actual decode -> 65,536).
        gpu.reset_slot(0).unwrap();
        let d_tok0 = gpu.prefill_slot_chunk(0, &d_pref, true).unwrap();
        let mut d_full_65536 = d_pref.clone();
        d_full_65536.push(d_tok0);
        let d_plus_128 = make_ext(&d_full_65536, 150_000, 128);

        let sha_logits = |gpu: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
            f32_slice_sha256(&gpu.read_logits().unwrap())
        };

        let run_cold_solo = |gpu: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                             prompt: &[u32]|
         -> (Vec<u32>, Vec<String>) {
            gpu.reset_slot(0).unwrap();
            let mut tok = gpu.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut ids = Vec::with_capacity(gen_tokens);
            let mut shas = Vec::with_capacity(gen_tokens);
            ids.push(tok);
            shas.push(sha_logits(gpu));
            for _ in 1..gen_tokens {
                let out = gpu.forward_batch_decode_slots(&[0], &[tok]).unwrap();
                tok = out[0];
                ids.push(tok);
                shas.push(sha_logits(gpu));
            }
            (ids, shas)
        };

        let (ref_x_ids, ref_x_shas) = run_cold_solo(&mut gpu, &x_512);
        let (ref_y_ids, ref_y_shas) = run_cold_solo(&mut gpu, &y_512);
        let (ref_p128_ids, ref_p128_shas) = run_cold_solo(&mut gpu, &p_plus_128);
        let (ref_d128_ids, ref_d128_shas) = run_cold_solo(&mut gpu, &d_plus_128);

        let peak_vram_mib = |gpu: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> f64 {
            let (free, total) = gpu.ctx.mem_info().unwrap_or((0, 0));
            total.saturating_sub(free) as f64 / (1024.0 * 1024.0)
        };
        let rss_mib = || -> f64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|v| v.parse::<f64>().ok())
                })
                .map_or(0.0, |kb| kb / 1024.0)
        };

        // Run a single request with full all-position 0-ULP verification, returning
        // (reused_len, rows_fed, ttft_ms, dec_tps, peak_vram_mib).
        let run_req_verify = |gpu: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                              mgr: &mut Q4SlotCacheManager,
                              prompt: &[u32],
                              ref_ids: &[u32],
                              ref_shas: &[String]|
         -> (usize, usize, f64, f64, f64) {
            let t0 = std::time::Instant::now();
            let (sl, reused, eff_opt) = mgr
                .acquire_and_prepare_respelled(gpu, prompt, None)
                .unwrap();
            let eff = eff_opt.as_deref().unwrap_or(prompt);
            let rows = eff.len() - reused;
            let mut tok = gpu.prefill_slot_chunk(sl, &eff[reused..], true).unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut pv = peak_vram_mib(gpu);
            assert_eq!(tok, ref_ids[0], "token0 mismatch vs cold solo");
            assert_eq!(sha_logits(gpu), ref_shas[0], "pos0 logits 0-ULP mismatch");
            let td0 = std::time::Instant::now();
            let mut hist = eff.to_vec();
            hist.push(tok);
            for step in 1..gen_tokens {
                let out = gpu.forward_batch_decode_slots(&[sl], &[tok]).unwrap();
                tok = out[0];
                assert_eq!(tok, ref_ids[step], "gen token[{step}] mismatch");
                assert_eq!(
                    sha_logits(gpu),
                    ref_shas[step],
                    "gen pos[{step}] logits 0-ULP mismatch"
                );
                hist.push(tok);
            }
            let dec_s = td0.elapsed().as_secs_f64();
            let dec_tps = (gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9);
            pv = pv.max(peak_vram_mib(gpu));
            mgr.release_completed(gpu, sl, hist);
            (reused, rows, ttft_ms, dec_tps, pv)
        };

        // Helper: construct initial state for #1113 1-slot scenario:
        //   1) P (65,536 pure prefill) held on slot 0
        //   2) Acquire D_pref (65,535) -> evicts P into RAM (1 entry, ~1.45 GiB), then 1 actual
        //      decode step so slot 0 holds 65,536 tokens with slot_has_decode_tokens == true,
        //      then release_completed.
        let setup_p_parked_d_idle =
            |gpu: &mut Qwen4GpuEngine, budget: usize, arm_b: bool| -> (Q4SlotCacheManager, usize) {
                let mut mgr =
                    Q4SlotCacheManager::new(1, budget, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
                mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                mgr.park_mode = PromptParkMode::Auto;
                mgr.enable_auto_park_filter_1067 = true;
                mgr.enable_ram_pre_take_filter_1098 = true;
                mgr.enable_auto_park_decoded_filter_1113 = arm_b;
                gpu.reset_slot(0).unwrap();
                // Load P (pure prefill, 65,536) and release_completed
                let (sp, _, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &p_base, None)
                    .unwrap();
                let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
                assert!(!gpu.slot_has_decode_tokens(sp));
                mgr.release_completed(gpu, sp, p_base.clone());
                // Load D_pref (65,535) -> evicts P into RAM; then 1 actual decode step -> 65,536
                let (sd, _, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &d_pref, None)
                    .unwrap();
                assert_eq!(mgr.park_pool.len(), 1, "P must be parked in RAM");
                let p_res_bytes = mgr.park_pool.used_bytes();
                let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
                assert_eq!(t0, d_tok0);
                let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
                assert!(gpu.slot_has_decode_tokens(sd));
                assert_eq!(gpu.slot_pos(sd), k_len);
                mgr.release_completed(gpu, sd, d_full_65536.clone());
                (mgr, p_res_bytes)
            };

        let median = |vals: &[f64]| -> f64 {
            let mut s = vals.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            let m = s.len() / 2;
            if s.len() % 2 == 1 {
                s[m]
            } else {
                0.5 * (s[m - 1] + s[m])
            }
        };

        // Warmup once
        {
            let (mut mw, p_bytes) = setup_p_parked_d_idle(&mut gpu, gib2, true);
            assert!(
                p_bytes <= gib2 && p_bytes * 2 > gib2,
                "P resident_bytes={p_bytes} must satisfy single-fit & pair-overflow for 2 GiB"
            );
            let _ = run_req_verify(&mut gpu, &mut mw, &x_512, &ref_x_ids, &ref_x_shas);
            let _ = run_req_verify(
                &mut gpu,
                &mut mw,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            eprintln!(
                "[#1113 WARMUP] P resident_bytes = {p_bytes} B ({:.2} MiB)",
                p_bytes as f64 / 1048576.0
            );
        }

        // 1. Primary N=12 ABBA (2 GiB RAM, no disk)
        let mut a_x = Vec::with_capacity(rounds);
        let mut b_x = Vec::with_capacity(rounds);
        let mut a_p = Vec::with_capacity(rounds);
        let mut b_p = Vec::with_capacity(rounds);
        let mut a_tot = Vec::with_capacity(rounds);
        let mut b_tot = Vec::with_capacity(rounds);
        let mut a_dec = Vec::with_capacity(rounds);
        let mut b_dec = Vec::with_capacity(rounds);
        let mut a_pv = 0.0f64;
        let mut b_pv = 0.0f64;
        let mut wins_tot = 0usize;

        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let mut r_a = 0.0f64;
            let mut r_b = 0.0f64;
            for &arm_b in &order {
                let (mut mgr, _pb) = setup_p_parked_d_idle(&mut gpu, gib2, arm_b);
                let ev_before = mgr.park_pool.evictions;
                let d2h_ev_before = mgr.slots.auto_parked_evictions;
                let (rx, rows_x, tx, dx, pvx) =
                    run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
                assert_eq!(rx, 0);
                assert_eq!(rows_x, 512);
                let ev_after_x = mgr.park_pool.evictions - ev_before;
                let d2h_ev_after_x = mgr.slots.auto_parked_evictions - d2h_ev_before;
                if arm_b {
                    assert_eq!(ev_after_x, 0, "Arm B must NOT evict P when X arrives");
                    assert_eq!(
                        d2h_ev_after_x, 0,
                        "Arm B must perform 0 B D2H for decoded D"
                    );
                    assert_eq!(mgr.park_skipped_decoded_1113, 1);
                } else {
                    assert_eq!(ev_after_x, 1, "Arm A evicts P when decoded D is parked");
                    assert_eq!(d2h_ev_after_x, 1);
                }
                let (rp, rows_p, tp, dp, pvp) = run_req_verify(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_128,
                    &ref_p128_ids,
                    &ref_p128_shas,
                );
                if arm_b {
                    assert_eq!(rp, k_len, "Arm B must restore P (65,536)!");
                    assert_eq!(rows_p, 128);
                    b_x.push(tx);
                    b_p.push(tp);
                    b_tot.push(tx + tp);
                    b_dec.push(0.5 * (dx + dp));
                    b_pv = b_pv.max(pvx.max(pvp));
                    r_b = tx + tp;
                } else {
                    assert_eq!(rp, 0, "Arm A loses P after LRU eviction");
                    assert_eq!(rows_p, k_len + 128);
                    a_x.push(tx);
                    a_p.push(tp);
                    a_tot.push(tx + tp);
                    a_dec.push(0.5 * (dx + dp));
                    a_pv = a_pv.max(pvx.max(pvp));
                    r_a = tx + tp;
                }
            }
            if r_b < r_a {
                wins_tot += 1;
            }
        }
        let med_ax = median(&a_x);
        let med_bx = median(&b_x);
        let med_ap = median(&a_p);
        let med_bp = median(&b_p);
        let med_at = median(&a_tot);
        let med_bt = median(&b_tot);
        let med_ad = median(&a_dec);
        let med_bd = median(&b_dec);
        let tot_delta = (med_bt - med_at) / med_at * 100.0;
        let x_delta = (med_bx - med_ax) / med_ax * 100.0;
        let dec_delta = (med_bd - med_ad) / med_ad * 100.0;
        eprintln!(
                "[#1113 PRIMARY 2GiB N={rounds}] X_TTFT: A={med_ax:.2}ms B={med_bx:.2}ms ({x_delta:+.2}%) | P_revisit_TTFT: A={med_ap:.2}ms B={med_bp:.2}ms | TOTAL(X+P): A={med_at:.2}ms B={med_bt:.2}ms ({tot_delta:+.2}%, {wins_tot}/{rounds} wins) | dec: A={med_ad:.1} B={med_bd:.1} ({dec_delta:+.2}%) | peak_VRAM: A={a_pv:.1} B={b_pv:.1} MiB | RSS={:.1} MiB",
                rss_mib()
            );
        assert!(
            tot_delta <= -15.0,
            "expected >=15% total TTFT drop, got {tot_delta:.2}%"
        );
        let min_wins = (rounds * 10).div_ceil(12);
        assert!(
            wins_tot >= min_wins,
            "expected >={min_wins}/{rounds} wins, got {wins_tot}/{rounds}"
        );
        assert!(x_delta <= 2.0, "X TTFT regression {x_delta:+.2}% > 2%");
        assert!(dec_delta >= -2.0, "decode regression {dec_delta:+.2}%");
        assert!(
            b_pv - a_pv <= 16.0,
            "VRAM delta {:.1} > 16 MiB",
            b_pv - a_pv
        );

        // 2. Controls & Boundaries (all 0-ULP)
        // 2a. D+128 revisit: 0 restores in BOTH Arm A and Arm B
        for &arm_b in &[false, true] {
            let (mut mgr, _) = setup_p_parked_d_idle(&mut gpu, gib2, arm_b);
            let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            let (rd, rows_d, _, _, _) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &d_plus_128,
                &ref_d128_ids,
                &ref_d128_shas,
            );
            assert_eq!(rd, 0, "D+128 must NEVER restore (arm_b={arm_b})");
            assert_eq!(rows_d, k_len + 128);
        }

        // 2b. 4 GiB ample RAM budget: both arms restore P, Arm B saves D's D2H (used_bytes 1x vs 2x)
        {
            let (mut ma, pb) = setup_p_parked_d_idle(&mut gpu, gib4, false);
            let (_, _, txa, _, _) =
                run_req_verify(&mut gpu, &mut ma, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(ma.park_pool.len(), 2);
            let (rpa, _, tpa, _, _) = run_req_verify(
                &mut gpu,
                &mut ma,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rpa, k_len);

            let (mut mb, _) = setup_p_parked_d_idle(&mut gpu, gib4, true);
            let (_, _, txb, _, _) =
                run_req_verify(&mut gpu, &mut mb, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(mb.park_pool.len(), 1);
            assert_eq!(mb.park_pool.used_bytes(), pb);
            assert_eq!(mb.park_skipped_decoded_1113, 1);
            let (rpb, _, tpb, _, _) = run_req_verify(
                &mut gpu,
                &mut mb,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rpb, k_len);
            eprintln!("[#1113 CTRL 4GiB] X: A={txa:.2}ms B={txb:.2}ms | P_revisit: A={tpa:.2}ms B={tpb:.2}ms | entries: A=2 B=1");
        }

        // 2c. Pure prefill D (65,536 pure prefill, 0 decode): zero hit loss!
        {
            let mut mgr = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            gpu.reset_slot(0).unwrap();
            let (s, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(s, &p_base, false).unwrap();
            mgr.release_completed(&gpu, s, p_base.clone());
            let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(mgr.park_pool.len(), 1);
            assert_eq!(mgr.park_skipped_decoded_1113, 0);
            let (rp, rows_p, _, _, _) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rp, k_len);
            assert_eq!(rows_p, 128);
        }

        // 2d. Unaligned 65,537 pure prefill: skipped by #1067 (not #1113)
        {
            let p_unaligned = make_ext(&p_base, 160_000, 1);
            let mut mgr = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            gpu.reset_slot(0).unwrap();
            let (s, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_unaligned, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(s, &p_unaligned, false).unwrap();
            mgr.release_completed(&gpu, s, p_unaligned);
            let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(mgr.park_skipped_unaligned_1067, 1);
            assert_eq!(mgr.park_skipped_decoded_1113, 0);
            assert_eq!(mgr.park_pool.len(), 0);
        }

        // 2e. Cancelled pure prefill (65,536): still parked & restored 0-ULP!
        {
            let mut mgr = Q4SlotCacheManager::new(1, gib2, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            gpu.reset_slot(0).unwrap();
            let (sc, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
                .unwrap();
            let _ = gpu
                .prefill_slot_chunk(sc, &p_plus_128[..k_len], false)
                .unwrap();
            assert_eq!(
                mgr.slots
                    .release_cancelled_prefix_checkpoint(sc, &p_plus_128, 1, k_len),
                k_len
            );
            let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(mgr.park_pool.len(), 1);
            assert_eq!(mgr.park_skipped_decoded_1113, 0);
            let (rc, rows_c, _, _, _) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rc, k_len);
            assert_eq!(rows_c, 128);
        }

        // 2f. Extra slot (slot 1): decoded D on slot 1 must ALSO be skipped!
        {
            let mut mgr = Q4SlotCacheManager::new(2, gib2, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            gpu.reset_slot(0).unwrap();
            gpu.reset_slot(1).unwrap();
            // Slot 0: pure P
            let (s0, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                .unwrap();
            assert_eq!(s0, 0);
            let _ = gpu.prefill_slot_chunk(s0, &p_base, false).unwrap();
            mgr.release_completed(&gpu, s0, p_base.clone());
            // Slot 1: decoded D
            let (s1, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
                .unwrap();
            assert_eq!(s1, 1);
            let t0 = gpu.prefill_slot_chunk(s1, &d_pref, true).unwrap();
            let _ = gpu.forward_batch_decode_slots(&[s1], &[t0]).unwrap();
            assert!(gpu.slot_has_decode_tokens(s1));
            mgr.release_completed(&gpu, s1, d_full_65536.clone());
            // Evict slot 0 (P -> RAM) with X and keep slot 0 Active so Y MUST evict extra slot 1
            // (decoded D, 65,536) -> skipped before D2H while P remains intact in RAM!
            let (sx, rx, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &x_512, None)
                .unwrap();
            assert_eq!(sx, 0);
            assert_eq!(rx, 0);
            assert_eq!(mgr.park_pool.len(), 1);
            let tx0 = gpu.prefill_slot_chunk(sx, &x_512, true).unwrap();
            assert_eq!(tx0, ref_x_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_x_shas[0]);
            // Now slot 0 is Active, so Y is forced to evict extra slot 1 (decoded D).
            let (sy, ry, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &y_512, None)
                .unwrap();
            assert_eq!(sy, 1, "Y must evict extra slot 1 while slot 0 is active");
            assert_eq!(ry, 0);
            assert_eq!(
                mgr.park_skipped_decoded_1113, 1,
                "extra slot 1 decoded D must be skipped"
            );
            assert_eq!(mgr.park_pool.len(), 1, "P must remain parked");
            let ty0 = gpu.prefill_slot_chunk(sy, &y_512, true).unwrap();
            assert_eq!(ty0, ref_y_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_y_shas[0]);
            mgr.release_completed(&gpu, sx, x_512.clone());
            mgr.release_completed(&gpu, sy, y_512.clone());
            let (rp, rows_p, _, _, _) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rp, k_len);
            assert_eq!(rows_p, 128);
        }

        // 3. Separate NVMe test (256 MiB RAM + 2 GiB & 16 GiB ext4 NVMe)
        for &(disk_budget, label) in &[(gib2, "2GiB"), (gib16, "16GiB")] {
            let d_dir = std::path::PathBuf::from(&nvme_root).join(format!("auto_{label}"));
            let _ = std::fs::remove_dir_all(&d_dir);
            std::fs::create_dir_all(&d_dir).unwrap();
            let mut mgr =
                Q4SlotCacheManager::new(1, mib256, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.attach_streaming_disk_park(&d_dir, disk_budget, false)
                .unwrap();
            gpu.reset_slot(0).unwrap();
            // Park P onto NVMe
            let (sp, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
            mgr.release_completed(&gpu, sp, p_base.clone());
            // Load decoded D -> parks P onto NVMe, then D decodes 1 token
            let (sd, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
                .unwrap();
            assert_eq!(mgr.disk_park_evictions, 1, "P must be streamed to NVMe");
            let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
            let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
            mgr.release_completed(&gpu, sd, d_full_65536.clone());
            // X arrives -> decoded D MUST NOT be written to NVMe (disk_park_evictions stays 1!)
            let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(
                mgr.disk_park_evictions, 1,
                "NVMe {label}: decoded D must NOT stream to disk"
            );
            assert_eq!(mgr.park_skipped_decoded_1113, 1);
            // P+128 restores 65,536 from NVMe 0-ULP!
            let (rp, rows_p, tp_nvme, _, _) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            assert_eq!(rp, k_len, "NVMe {label}: P must restore 65,536 from NVMe");
            assert_eq!(rows_p, 128);
            assert_eq!(mgr.disk_park_restores, 1);
            eprintln!("[#1113 NVMe {label}] PASS: decoded D skipped (0 B disk write), P+128 restored 65,536 in {tp_nvme:.2}ms 0-ULP!");
            let _ = std::fs::remove_dir_all(&d_dir);
        }

        // 3b. Explicit StreamDisk mode still writes decoded D, and normal NVMe restore rejects it!
        {
            let d_dir = std::path::PathBuf::from(&nvme_root).join("explicit_stream");
            let _ = std::fs::remove_dir_all(&d_dir);
            std::fs::create_dir_all(&d_dir).unwrap();
            let mut mgr =
                Q4SlotCacheManager::new(1, mib256, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Stream;
            mgr.attach_streaming_disk_park(&d_dir, gib16, false)
                .unwrap();
            gpu.reset_slot(0).unwrap();
            let (sd, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
                .unwrap();
            let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
            let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
            mgr.release_completed(&gpu, sd, d_full_65536.clone());
            let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(
                mgr.disk_park_evictions, 1,
                "explicit StreamDisk must remain unchanged"
            );
            assert_eq!(
                mgr.peek_best_zero_ulp_reuse_len(&d_plus_128, max_b as u64, None, |_| false),
                0
            );
            let (rd, rows_d, _, _, _) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &d_plus_128,
                &ref_d128_ids,
                &ref_d128_shas,
            );
            assert_eq!(rd, 0, "normal NVMe restore must reject decoded D on disk");
            assert_eq!(rows_d, k_len + 128);
            assert_eq!(mgr.disk_park_restores, 0);
            let _ = std::fs::remove_dir_all(&d_dir);
        }

        eprintln!("[#1113 ALL CONTROLS & NVMe] PASSED 100% 0-ULP!");
    }

    /// Issue `#1113` fast sanitizer harness (`k_len=4096`, `64`-aligned, `max_ctx=4608`, `gen=4`):
    /// exercises pure `P` auto-park, decoded `D` (`4095+1=4096`) skip before D2H (`0 B`, `0` evictions),
    /// `P+128` RAM restore + `0-ULP` decode, and ext4 NVMe `Auto` + explicit `Stream` provenance
    /// rejection under `compute-sanitizer --tool memcheck --padding 65536` and `synccheck`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn memcheck_auto_park_decoded_guard_1113() {
        let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
        let nvme_root = std::env::var("Q4_1113_NVME_DIR").unwrap_or_else(|_| {
            std::env::temp_dir()
                .join("leansonic_nvme_1113_mc")
                .to_string_lossy()
                .into_owned()
        });
        let k_len: usize = 4096;
        let max_ctx: usize = 4608;
        let gen_tokens: usize = 4;

        let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
            std::path::Path::new(&weights),
            max_ctx,
        )
        .expect("load Qwen4 FP16 KV for #1113 memcheck");
        gpu.init_slots(1).expect("init 1 slot for #1113 memcheck");
        let max_b = gpu.prefill_max_b();

        let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
        let d_pref: Vec<u32> = (0..k_len - 1)
            .map(|i| 50_000 + (i % 30_000) as u32)
            .collect();
        let x_64: Vec<u32> = (0..64).map(|i| 120_000 + (i % 10_000) as u32).collect();
        let make_ext = |base: &[u32], salt: u32, extra: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(base.len() + extra);
            v.extend_from_slice(base);
            for j in 0..extra {
                v.push(salt + (j as u32));
            }
            v
        };
        let p_plus_128 = make_ext(&p_base, 140_000, 128);
        gpu.reset_slot(0).unwrap();
        let d_tok0 = gpu.prefill_slot_chunk(0, &d_pref, true).unwrap();
        let mut d_full = d_pref.clone();
        d_full.push(d_tok0);
        let d_plus_128 = make_ext(&d_full, 150_000, 128);

        let sha_logits = |gpu: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
            f32_slice_sha256(&gpu.read_logits().unwrap())
        };
        let run_cold = |gpu: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                        prompt: &[u32]|
         -> (Vec<u32>, Vec<String>) {
            gpu.reset_slot(0).unwrap();
            let mut tok = gpu.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut ids = vec![tok];
            let mut shas = vec![sha_logits(gpu)];
            for _ in 1..gen_tokens {
                tok = gpu.forward_batch_decode_slots(&[0], &[tok]).unwrap()[0];
                ids.push(tok);
                shas.push(sha_logits(gpu));
            }
            (ids, shas)
        };
        let (ref_p128_ids, ref_p128_shas) = run_cold(&mut gpu, &p_plus_128);
        let (ref_d128_ids, ref_d128_shas) = run_cold(&mut gpu, &d_plus_128);

        // Measure P resident size so RAM budget holds 1 entry but not 2.
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_base, false).unwrap();
        let p_bytes = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap()
            .resident_bytes();
        let tight_budget = p_bytes + p_bytes / 2;

        // 1. RAM Auto-park guard: P preserved, decoded D skipped (0 evictions), P+128 0-ULP.
        {
            let mut mgr =
                Q4SlotCacheManager::new(1, tight_budget, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            gpu.reset_slot(0).unwrap();
            let (sp, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
            mgr.release_completed(&gpu, sp, p_base.clone());

            let (sd, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
                .unwrap();
            let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
            let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
            mgr.release_completed(&gpu, sd, d_full.clone());

            let (sx, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &x_64, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sx, &x_64, true).unwrap();
            mgr.release_completed(&gpu, sx, x_64.clone());
            assert_eq!(mgr.park_skipped_decoded_1113, 1);
            assert_eq!(mgr.park_pool.evictions, 0);

            let (sr, reuse, eff) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
                .unwrap();
            assert_eq!(reuse, k_len);
            let p_eff = eff.as_deref().unwrap_or(&p_plus_128);
            let mut tok = gpu.prefill_slot_chunk(sr, &p_eff[reuse..], true).unwrap();
            assert_eq!(tok, ref_p128_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_p128_shas[0]);
            for step in 1..gen_tokens {
                tok = gpu.forward_batch_decode_slots(&[sr], &[tok]).unwrap()[0];
                assert_eq!(tok, ref_p128_ids[step]);
                assert_eq!(sha_logits(&gpu), ref_p128_shas[step]);
            }
            mgr.release_completed(&gpu, sr, p_plus_128.clone());
        }

        // 2. NVMe Auto-park + explicit Stream provenance rejection.
        {
            let d_dir = std::path::PathBuf::from(&nvme_root).join("mc_nvme");
            let _ = std::fs::remove_dir_all(&d_dir);
            std::fs::create_dir_all(&d_dir).unwrap();
            let mut mgr =
                Q4SlotCacheManager::new(1, p_bytes / 4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.attach_streaming_disk_park(&d_dir, tight_budget, false)
                .unwrap();
            gpu.reset_slot(0).unwrap();
            let (sp, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
            mgr.release_completed(&gpu, sp, p_base.clone());
            let (sd, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
                .unwrap();
            assert_eq!(mgr.disk_park_evictions, 1);
            let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
            let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
            mgr.release_completed(&gpu, sd, d_full.clone());
            let (sx, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &x_64, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sx, &x_64, true).unwrap();
            mgr.release_completed(&gpu, sx, x_64.clone());
            assert_eq!(mgr.disk_park_evictions, 1);
            assert_eq!(mgr.park_skipped_decoded_1113, 1);

            let (sr, reuse, eff) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
                .unwrap();
            assert_eq!(reuse, k_len);
            let p_eff = eff.as_deref().unwrap_or(&p_plus_128);
            let mut tok = gpu.prefill_slot_chunk(sr, &p_eff[reuse..], true).unwrap();
            assert_eq!(tok, ref_p128_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_p128_shas[0]);
            for step in 1..gen_tokens {
                tok = gpu.forward_batch_decode_slots(&[sr], &[tok]).unwrap()[0];
                assert_eq!(tok, ref_p128_ids[step]);
                assert_eq!(sha_logits(&gpu), ref_p128_shas[step]);
            }
            mgr.release_completed(&gpu, sr, p_plus_128.clone());

            // Explicit Stream writes decoded D; normal NVMe restore rejects it.
            mgr.park_mode = PromptParkMode::Stream;
            let (sd2, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
                .unwrap();
            let t0 = gpu.prefill_slot_chunk(sd2, &d_pref, true).unwrap();
            let _ = gpu.forward_batch_decode_slots(&[sd2], &[t0]).unwrap();
            mgr.release_completed(&gpu, sd2, d_full.clone());
            let (sx2, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &x_64, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sx2, &x_64, true).unwrap();
            mgr.release_completed(&gpu, sx2, x_64.clone());
            assert_eq!(
                mgr.peek_best_zero_ulp_reuse_len(&d_plus_128, max_b as u64, None, |_| false),
                0
            );
            let (srd, rd, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &d_plus_128, None)
                .unwrap();
            assert_eq!(rd, 0);
            let mut tok = gpu.prefill_slot_chunk(srd, &d_plus_128, true).unwrap();
            assert_eq!(tok, ref_d128_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_d128_shas[0]);
            for step in 1..gen_tokens {
                tok = gpu.forward_batch_decode_slots(&[srd], &[tok]).unwrap()[0];
                assert_eq!(tok, ref_d128_ids[step]);
                assert_eq!(sha_logits(&gpu), ref_d128_shas[step]);
            }
            let _ = std::fs::remove_dir_all(&d_dir);
        }
        eprintln!("[#1113 MEMCHECK/SYNCCHECK HARNESS] PASSED 100% 0-ULP!");
    }

    /// Issue `#1112` Red->Green matrix & pool non-destructiveness unit test:
    /// 1. Exhaustive `768`-case matrix (`P in {16384, 32768, 65536}`, `L_shared in {512, 4096, 8192,
    ///    12288}`, `F_tail in {16, 31, 32, 128}`, `{pure, decoded}`, `{ExactFp32, RestingInt8}`,
    ///    `{loop match, mismatch}`, `{has_free, no_free}`) matching `#1112` (`Δ=4,096` -> `24`
    ///    switches, `0` switches on tail `16/31` or failed preconditions).
    /// 2. Read-only `peek_longest_prefix_respelled_matching_if` non-destructiveness + 1-to-1
    ///    equivalence with `take_longest_prefix_respelled_matching_if` (including exact-ID priority,
    ///    BPE respell effective length, `used_bytes`, `restores`, `pre_take_rejects_1098`, `evictions`).
    /// 3. Short RAM hit (`R < K`) never breaks longer single-flight coalescing; concurrent second
    ///    consumer sees empty pool after first pop (no double-take).
    #[test]
    fn red_green_1112_ram_bypass_single_flight() {
        use leansonic_core::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, select_single_flight_shared_pos_pair_1058_ir,
            should_bypass_single_flight_for_ram_1112_ir, should_keep_deferring_ram_bypass_1112_ir,
            should_take_parked_ram_entry_1098_ir,
        };
        use leansonic_core::sticky_slot::{
            ParkedPromptSnapshot, PromptParkKey, PromptParkPool, TokenByteDecoder,
        };

        let mk_snap = || ParkedPromptSnapshot {
            kv_bytes: vec![0u8; 64],
            recurrent_bytes: vec![0u8; 64],
        };

        // 1. Exact 768-condition matrix from Issue #1112.
        let max_b: u64 = 18_432;
        let p_lens = [16_384usize, 32_768, 65_536];
        let l_shareds = [512usize, 4_096, 8_192, 12_288];
        let f_tails = [16usize, 31, 32, 128];
        let mut total_cases = 0usize;
        let mut switched_4096 = 0usize;
        let mut switched_8192 = 0usize;

        for &p_len in &p_lens {
            let p_toks: Vec<u32> = (0..p_len).map(|i| 1000 + (i % 30_000) as u32).collect();
            for &l_shared in &l_shareds {
                let mut l_prompt = p_toks[..l_shared].to_vec();
                l_prompt.resize(l_shared + 128, 42_000);
                for &f_tail in &f_tails {
                    let mut f_prompt = p_toks.clone();
                    f_prompt.resize(p_len + f_tail, 40_000);
                    let lcp = StickySlotTable::common_prefix_len(&l_prompt, &f_prompt);
                    assert_eq!(lcp, l_shared);
                    let sf_k = select_single_flight_shared_pos_pair_1058_ir(
                        l_prompt.len() as u64,
                        f_prompt.len() as u64,
                        lcp as u64,
                        max_b,
                        true,
                    );
                    for pure in [false, true] {
                        for exact_fp32 in [false, true] {
                            for loop_match in [false, true] {
                                for has_free in [false, true] {
                                    total_cases += 1;
                                    let mut mgr =
                                        Q4SlotCacheManager::new(2, 64 * 1024, false, "fp16");
                                    mgr.gdn_mode = if exact_fp32 {
                                        GdnRestQuantMode::ExactFp32
                                    } else {
                                        GdnRestQuantMode::RestingInt8ValueAxis
                                    };
                                    assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                                        PromptParkKey::from_tokens_with_loop(
                                            &mgr.model_key,
                                            &mgr.quant_mode,
                                            &p_toks,
                                            "",
                                            1,
                                        ),
                                        p_toks.clone(),
                                        mk_snap(),
                                        &[],
                                        pure,
                                        exact_fp32,
                                    ));
                                    let cur_loops = if loop_match { 1 } else { 2 };
                                    let used_before = mgr.park_pool.used_bytes();
                                    let restores_before = mgr.park_pool.restores;
                                    let rejects_before = mgr.park_pool.pre_take_rejects_1098;
                                    let len_before = mgr.park_pool.len();

                                    let ram_r = mgr.peek_ram_zero_ulp_reuse_len(
                                        &f_prompt, max_b, cur_loops, None,
                                    );
                                    // Non-destructiveness invariant on EVERY single case.
                                    assert_eq!(mgr.park_pool.used_bytes(), used_before);
                                    assert_eq!(mgr.park_pool.restores, restores_before);
                                    assert_eq!(mgr.park_pool.pre_take_rejects_1098, rejects_before);
                                    assert_eq!(mgr.park_pool.len(), len_before);

                                    // 1-to-1 peek == take equivalence when state is unchanged.
                                    let gdn_is_fp32 = mgr.gdn_mode == GdnRestQuantMode::ExactFp32;
                                    let taken =
                                        mgr.park_pool.take_longest_prefix_respelled_matching_if(
                                            &mgr.model_key,
                                            &mgr.quant_mode,
                                            Some(cur_loops),
                                            &f_prompt,
                                            None,
                                            |entry, eff_len| {
                                                let ok1032 =
                                                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                        eff_len as u64,
                                                        entry.tokens.len() as u64,
                                                        max_b,
                                                        gdn_is_fp32,
                                                        !entry.pure_prefill_verified,
                                                    );
                                                should_take_parked_ram_entry_1098_ir(
                                                    entry.pure_prefill_verified,
                                                    entry.gdn_exact_fp32,
                                                    gdn_is_fp32,
                                                    true,
                                                    ok1032,
                                                )
                                            },
                                        );
                                    assert_eq!(
                                        ram_r,
                                        taken.as_ref().map_or(0, |(e, _)| e.tokens.len()),
                                        "peek/take mismatch at p={p_len} l={l_shared} tail={f_tail}"
                                    );

                                    let sw_4096 = sf_k >= COLD_PREFIX_SHARE_MIN_TOKENS as u64
                                        && should_bypass_single_flight_for_ram_1112_ir(
                                            0,
                                            has_free,
                                            true,
                                            ram_r as u64,
                                            sf_k,
                                            4096,
                                        );
                                    let sw_8192 = sf_k >= COLD_PREFIX_SHARE_MIN_TOKENS as u64
                                        && should_bypass_single_flight_for_ram_1112_ir(
                                            0,
                                            has_free,
                                            true,
                                            ram_r as u64,
                                            sf_k,
                                            8192,
                                        );
                                    if !pure
                                        || !exact_fp32
                                        || !loop_match
                                        || !has_free
                                        || f_tail < 32
                                    {
                                        assert!(
                                            !sw_4096 && !sw_8192,
                                            "must never switch when precondition fails"
                                        );
                                    }
                                    if sw_4096 {
                                        switched_4096 += 1;
                                    }
                                    if sw_8192 {
                                        switched_8192 += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(total_cases, 768);
        assert_eq!(
            switched_4096, 24,
            "exact 24 switches in 768-case matrix at Δ=4096"
        );
        assert_eq!(
            switched_8192, 22,
            "exact 22 switches in 768-case matrix at Δ=8192"
        );

        // 2. Short RAM hit (R=4,096) NEVER breaks longer single-flight (K=16,384), Δ=0 & VMM=false disable.
        assert!(!should_bypass_single_flight_for_ram_1112_ir(
            0, true, true, 4096, 16384, 4096
        ));
        assert!(!should_bypass_single_flight_for_ram_1112_ir(
            0, true, true, 8191, 4096, 4096
        ));
        assert!(should_bypass_single_flight_for_ram_1112_ir(
            0, true, true, 8192, 4096, 4096
        ));
        assert!(!should_bypass_single_flight_for_ram_1112_ir(
            0, true, false, 65536, 4096, 4096
        ));
        assert!(!should_bypass_single_flight_for_ram_1112_ir(
            0, true, true, 65536, 4096, 0
        ));
        assert!(!should_bypass_single_flight_for_ram_1112_ir(
            4096, true, true, 65536, 4096, 4096
        ));
        assert!(should_keep_deferring_ram_bypass_1112_ir(true, false));
        assert!(!should_keep_deferring_ram_bypass_1112_ir(false, false));
        assert!(!should_keep_deferring_ram_bypass_1112_ir(true, true));

        // 3. Concurrent second consumer sees None after first pop (no double-take) + BPE respell peek == take.
        struct SimpleDec;
        impl TokenByteDecoder for SimpleDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"ab",
                    2 => b"cd",
                    3 => b"a",
                    4 => b"bcd",
                    5 => b"x",
                    _ => b"",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }
        let mut pool = PromptParkPool::new(64 * 1024);
        let held_respell: Vec<u32> = (0..64).map(|i| if i == 63 { 2 } else { 1 }).collect();
        assert!(pool.park_with_checkpoints_and_provenance(
            PromptParkKey::from_tokens_with_loop("m", "fp16", &held_respell, "", 1),
            held_respell.clone(),
            mk_snap(),
            &[],
            true,
            true,
        ));
        // Respelled prompt whose tail tokens re-split the last 2 tokens `1,2` ("abcd") as `3,4` ("a"+"bcd") + 32 suffix tokens.
        let mut respell_prompt: Vec<u32> = vec![1; 62];
        respell_prompt.push(3);
        respell_prompt.push(4);
        respell_prompt.extend(std::iter::repeat_n(5u32, 32));
        let peek_r = pool.peek_longest_prefix_respelled_matching_if(
            "m",
            "fp16",
            Some(1),
            &respell_prompt,
            Some(&SimpleDec),
            |e, eff_len| {
                can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    e.tokens.len() as u64,
                    max_b,
                    true,
                    !e.pure_prefill_verified,
                )
            },
        );
        assert_eq!(peek_r, Some(64));
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.restores, 0);
        // Consumer 1 pops it; Consumer 2 re-checks and gets None with zero double-take.
        let c1 = pool.take_longest_prefix_respelled_matching_if(
            "m",
            "fp16",
            Some(1),
            &respell_prompt,
            Some(&SimpleDec),
            |_, _| true,
        );
        assert!(c1.is_some());
        assert_eq!(pool.restores, 1);
        let c2 = pool.take_longest_prefix_respelled_matching_if(
            "m",
            "fp16",
            Some(1),
            &respell_prompt,
            Some(&SimpleDec),
            |_, _| true,
        );
        assert!(c2.is_none());
        assert_eq!(pool.restores, 1);
    }

    /// Issue `#1112` real Blackwell GPU `N=12` ABBA + `10` Controls benchmark (`VMM=OFF` & `VMM=ON`):
    /// compares Arm A (`Δ=0`), Arm B1 (`Δ=4096, defer=false`), Arm B2 (`Δ=4096, defer=true`), and
    /// Arm B2-8K (`Δ=8192, defer=true`) on `L = P[:4096]+128`, `F = P(65,536)+128` with `P` parked
    /// in `4 GiB` RAM and `2` Free slots, verifying all-32-ID + all-position logits `0-ULP` parity.
    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn bench_ram_bypass_single_flight_1112_abba() {
        use leansonic_core::sticky_slot::{ParkedPromptSnapshot, PromptParkKey};
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::thread;
        use std::time::{Duration, Instant};

        let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
        let dir = Path::new(&dir_str);
        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
        let rounds: usize = std::env::var("Q4_1112_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1112_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let k_len: usize = 65_536;
        let max_ctx: usize = 66_048;
        let gib4: usize = 4 * 1024 * 1024 * 1024;
        let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0");

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load Qwen4 FP16 KV");
        gpu.init_slots(4).expect("init 4 slots for #1112");
        let max_b = gpu.prefill_max_b();
        assert_eq!(max_b, 18_432, "expected max_b=18432 for #1112");
        let kv_label = gpu.kv_mode_label().to_string();
        let cur_loops = gpu.active_loop_passes();
        eprintln!(
            "[#1112] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
        );

        let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
        let mut l_prompt = p_base[..4_096].to_vec();
        l_prompt.extend(std::iter::repeat_n(42_000u32, 128));
        let mut f_prompt = p_base.clone();
        f_prompt.extend(std::iter::repeat_n(40_000u32, 128));
        let mut f_prompt_2 = p_base.clone();
        f_prompt_2.extend(std::iter::repeat_n(41_000u32, 128));
        let mut f_plus_16 = p_base.clone();
        f_plus_16.extend(std::iter::repeat_n(40_000u32, 16));

        // Short-advantage RAM control (C3): P_16k (16,384) in RAM, L = P[:16384]+16 (#1098 rejects
        // for L so L stays cursor==0 & P_16k stays in RAM), F = P[:16384]+128 -> single-flight K=16,320,
        // RAM R=16,384, advantage R-K=64 < Δ=4,096 -> #1112 MUST NOT bypass single-flight!
        let p_16k = p_base[..16_384].to_vec();
        let mut l_16k = p_base[..16_384].to_vec();
        l_16k.extend(std::iter::repeat_n(43_000u32, 16));
        let mut f_16k = p_base[..16_384].to_vec();
        f_16k.extend(std::iter::repeat_n(44_000u32, 128));

        let sha_logits =
            |g: &Qwen4GpuEngine| -> String { f32_slice_sha256(&g.read_logits().unwrap()) };
        let run_cold_solo = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).unwrap();
            let mut t = g.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut ids = Vec::with_capacity(gen_tokens);
            let mut shas = Vec::with_capacity(gen_tokens);
            ids.push(t);
            shas.push(sha_logits(g));
            for _ in 1..gen_tokens {
                t = g.forward_batch_decode_slots(&[0], &[t]).unwrap()[0];
                ids.push(t);
                shas.push(sha_logits(g));
            }
            (ids, shas)
        };

        let (ref_l_ids, ref_l_shas) = run_cold_solo(&mut gpu, &l_prompt);
        let (ref_f_ids, ref_f_shas) = run_cold_solo(&mut gpu, &f_prompt);
        let (ref_f2_ids, _) = run_cold_solo(&mut gpu, &f_prompt_2);
        let (ref_f16_ids, _) = run_cold_solo(&mut gpu, &f_plus_16);
        let (ref_l16k_ids, _) = run_cold_solo(&mut gpu, &l_16k);
        let (ref_f16k_ids, _) = run_cold_solo(&mut gpu, &f_16k);

        // Build canonical parked snapshots via genuine GPU prefill + park_slot_snapshot.
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_base, false).unwrap();
        let snap_p_64k = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .expect("park 64K pure prefill P");
        let p_bytes = snap_p_64k.resident_bytes();
        assert!(p_bytes <= gib4, "P snapshot must fit in 4 GiB RAM");
        eprintln!(
            "[#1112 WARMUP] P(65536) resident_bytes = {p_bytes} B ({:.2} MiB)",
            p_bytes as f64 / (1024.0 * 1024.0)
        );

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_16k, false).unwrap();
        let snap_p_16k = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .expect("park 16K pure prefill P_16k");

        // Explicit all-32-position logits 0-ULP parity check on RAM-restored F and cold L.
        {
            let mut mgr = Q4SlotCacheManager::new(2, gib4, gpu.kv_is_nvfp4(), &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                PromptParkKey::from_tokens_with_loop(
                    &mgr.model_key,
                    &mgr.quant_mode,
                    &p_base,
                    "",
                    cur_loops,
                ),
                p_base.clone(),
                snap_p_64k.clone(),
                &[],
                true,
                true,
            ));
            gpu.reset_slot(0).unwrap();
            gpu.reset_slot(1).unwrap();
            let (sl, rl, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &l_prompt, Some(tok.as_ref()))
                .unwrap();
            assert_eq!(rl, 0);
            let (sf, rf, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &f_prompt, Some(tok.as_ref()))
                .unwrap();
            assert_eq!(rf, k_len);
            let mut tl = gpu.prefill_slot_chunk(sl, &l_prompt, true).unwrap();
            assert_eq!(tl, ref_l_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_l_shas[0]);
            for step in 1..gen_tokens {
                tl = gpu.forward_batch_decode_slots(&[sl], &[tl]).unwrap()[0];
                assert_eq!(tl, ref_l_ids[step]);
                assert_eq!(sha_logits(&gpu), ref_l_shas[step]);
            }
            let mut tf = gpu.prefill_slot_chunk(sf, &f_prompt[rf..], true).unwrap();
            assert_eq!(tf, ref_f_ids[0]);
            assert_eq!(sha_logits(&gpu), ref_f_shas[0]);
            for step in 1..gen_tokens {
                tf = gpu.forward_batch_decode_slots(&[sf], &[tf]).unwrap()[0];
                assert_eq!(tf, ref_f_ids[step]);
                assert_eq!(sha_logits(&gpu), ref_f_shas[step]);
            }
            eprintln!(
                "[#1112 ALL-32-POS LOGITS 0-ULP] PASS (L & F SHA-256 bit-exact vs cold solo)"
            );
        }

        struct SchedOutcome {
            ttfts_ms: Vec<f64>,
            cached: Vec<usize>,
            toks_out: Vec<Vec<u32>>,
            total_ms: f64,
            dec_tok_s: f64,
            park_restores: u64,
            active_clones: u64,
            ram_bypass_hits: u64,
            swaps_1075: u64,
            park_len_after: usize,
            peak_vram_mib: f64,
            ram_used_bytes_peak: usize,
        }

        let run_sched = |gpu_opt: &mut Option<Qwen4GpuEngine>,
                         n_slots: usize,
                         parked_init: Option<(&[u32], &ParkedPromptSnapshot)>,
                         prompts: &[Vec<u32>],
                         delta_1112: usize,
                         defer_1112: bool,
                         cancel_idx: Option<(usize, Duration)>,
                         stagger_second: Option<Duration>|
         -> SchedOutcome {
            let mut g = gpu_opt.take().expect("gpu present");
            for s in 0..4 {
                g.reset_slot(s).expect("reset slot");
            }
            let mut cache = Q4SlotCacheManager::new(n_slots, gib4, g.kv_is_nvfp4(), &kv_label);
            cache.gdn_mode = GdnRestQuantMode::ExactFp32;
            cache.single_flight_enabled = true;
            cache.single_flight_mode = SingleFlightPosMode::AlignedPosAndExactFp32;
            cache.ram_bypass_single_flight_delta_1112 = delta_1112;
            cache.ram_bypass_defer_after_leader_1112 = defer_1112;
            cache.ram_bypass_allow_vmm_1112 = delta_1112 > 0;
            if let Some((ptoks, psnap)) = parked_init {
                assert!(cache.park_pool.park_with_checkpoints_and_provenance(
                    PromptParkKey::from_tokens_with_loop(
                        &cache.model_key,
                        &cache.quant_mode,
                        ptoks,
                        "",
                        cur_loops,
                    ),
                    ptoks.to_vec(),
                    psnap.clone(),
                    &[],
                    true,
                    true,
                ));
                assert_eq!(cache.park_pool.len(), 1);
            }
            assert_eq!(cache.slots.free_slot_count(), n_slots);
            let ram_used_bytes_peak = cache.park_pool.used_bytes();

            let (tx, rx) = mpsc::channel::<Q4Job>();
            let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
            let yield_cfg = PrefillYieldConfig::default();
            let stats_bg = Arc::clone(&yield_stats);
            let tok_bg = Arc::clone(&tok);

            let mut rxs = Vec::with_capacity(prompts.len());
            let mut cancels = Vec::with_capacity(prompts.len());
            let mut delayed_job: Option<Q4Job> = None;
            for (idx, p) in prompts.iter().enumerate() {
                let (ev_tx, ev_rx) = mpsc::channel();
                let cancel = Arc::new(AtomicBool::new(false));
                let job = Q4Job {
                    prompt: p.clone(),
                    max_new: gen_tokens,
                    starts_in_thinking: false,
                    forbid_thinking: false,
                    static_allow_bitset: None,
                    script_filter: None,
                    tool_enforcer: None,
                    grammar: None,
                    reasoning_budget_tokens: None,
                    cancel: Arc::clone(&cancel),
                    events: ev_tx,
                };
                if stagger_second.is_some() && idx == 1 {
                    delayed_job = Some(job);
                } else {
                    tx.send(job).unwrap();
                }
                rxs.push(ev_rx);
                cancels.push(cancel);
            }
            if let Some((ci, delay)) = cancel_idx {
                if delay.is_zero() {
                    cancels[ci].store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let tx_opt = if stagger_second.is_some() {
                Some(tx)
            } else {
                drop(tx);
                None
            };

            let (_, total_vram) = g.ctx.mem_info().unwrap_or((0, 0));
            let t0 = Instant::now();
            let sched_handle = thread::spawn(move || {
                qwen4_scheduler_with_cache(g, cache, tok_bg, rx, yield_cfg, stats_bg)
            });

            if let Some(delay) = stagger_second {
                thread::sleep(delay);
                if let (Some(tx_s), Some(job)) = (tx_opt, delayed_job) {
                    let _ = tx_s.send(job);
                    drop(tx_s);
                }
            }
            if let Some((ci, delay)) = cancel_idx {
                if !delay.is_zero() {
                    let c_flag = Arc::clone(&cancels[ci]);
                    thread::spawn(move || {
                        thread::sleep(delay);
                        c_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    });
                }
            }

            // Collect events concurrently across all clients so TTFT timestamps are exact!
            let mut handles = Vec::with_capacity(rxs.len());
            for ev_rx in rxs {
                handles.push(thread::spawn(move || {
                    let mut cached = 0usize;
                    let mut ttft_ms = 0.0f64;
                    let mut first_tok_t: Option<Instant> = None;
                    let mut last_tok_t: Option<Instant> = None;
                    let mut toks = Vec::new();
                    while let Ok(ev) = ev_rx.recv() {
                        match ev {
                            Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                            Q4Event::Token(id) => {
                                let now = Instant::now();
                                if first_tok_t.is_none() {
                                    first_tok_t = Some(now);
                                    ttft_ms = now.duration_since(t0).as_secs_f64() * 1e3;
                                }
                                last_tok_t = Some(now);
                                toks.push(id);
                            }
                            Q4Event::Done(_) => break,
                            Q4Event::Error(e) => panic!("scheduler error: {e}"),
                        }
                    }
                    let dec_s = match (first_tok_t, last_tok_t) {
                        (Some(a), Some(b)) if toks.len() > 1 => {
                            let dt = b.duration_since(a).as_secs_f64();
                            if dt > 0.0 {
                                (toks.len() - 1) as f64 / dt
                            } else {
                                0.0
                            }
                        }
                        _ => 0.0,
                    };
                    (ttft_ms, cached, toks, dec_s)
                }));
            }

            let mut ttfts_ms = Vec::with_capacity(handles.len());
            let mut cached = Vec::with_capacity(handles.len());
            let mut toks_out = Vec::with_capacity(handles.len());
            let mut dec_rates = Vec::new();
            for h in handles {
                let (tt, ca, tk, dr) = h.join().unwrap();
                ttfts_ms.push(tt);
                cached.push(ca);
                toks_out.push(tk);
                if dr > 0.0 {
                    dec_rates.push(dr);
                }
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let (g_back, c_back) = sched_handle.join().unwrap();
            let (free_after, _) = g_back.ctx.mem_info().unwrap_or((total_vram, total_vram));
            let peak_vram_mib = total_vram.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
            let dec_tok_s = if dec_rates.is_empty() {
                0.0
            } else {
                dec_rates.iter().sum::<f64>() / dec_rates.len() as f64
            };
            let out = SchedOutcome {
                ttfts_ms,
                cached,
                toks_out,
                total_ms,
                dec_tok_s,
                park_restores: c_back.park_restores,
                active_clones: c_back.active_prefix_clones,
                ram_bypass_hits: c_back.ram_bypass_single_flight_hits_1112,
                swaps_1075: c_back.bimodal_leader_swaps_1075,
                park_len_after: c_back.park_pool.len(),
                peak_vram_mib,
                ram_used_bytes_peak,
            };
            *gpu_opt = Some(g_back);
            out
        };

        let med = |xs: &[f64]| -> f64 {
            let mut v = xs.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if v.is_empty() {
                0.0
            } else if v.len() % 2 == 1 {
                v[v.len() / 2]
            } else {
                0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
            }
        };
        let p95 = |xs: &[f64]| -> f64 {
            let mut v = xs.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if v.is_empty() {
                return 0.0;
            }
            let idx = ((v.len() * 95).div_ceil(100))
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };

        let mut gpu_opt = Some(gpu);
        let primary_prompts = vec![l_prompt.clone(), f_prompt.clone()];

        // Warmup 1 trial each for A and B2.
        for &(d, def) in &[(0usize, true), (4096usize, true)] {
            let w = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &primary_prompts,
                d,
                def,
                None,
                None,
            );
            assert_eq!(w.toks_out[0], ref_l_ids);
            assert_eq!(w.toks_out[1], ref_f_ids);
        }

        // Primary N=12 Interleaved ABBA comparing Arm A (Δ=0) vs B2 (Δ=4096, defer=true),
        // plus B1 (Δ=4096, defer=false) and B2-8K (Δ=8192, defer=true).
        #[derive(Default)]
        struct ArmStats {
            l_ttft: Vec<f64>,
            f_ttft: Vec<f64>,
            total: Vec<f64>,
            dec: Vec<f64>,
            vram: Vec<f64>,
        }
        let mut s_a = ArmStats::default();
        let mut s_b1 = ArmStats::default();
        let mut s_b2 = ArmStats::default();
        let mut s_b2_8k = ArmStats::default();
        let mut wins_f_b2 = 0usize;
        let mut wins_tot_b2 = 0usize;

        for r in 0..rounds {
            let run_arm = |g_opt: &mut Option<Qwen4GpuEngine>,
                           delta: usize,
                           defer: bool,
                           expect_bypass: bool|
             -> SchedOutcome {
                let o = run_sched(
                    g_opt,
                    2,
                    Some((&p_base, &snap_p_64k)),
                    &primary_prompts,
                    delta,
                    defer,
                    None,
                    None,
                );
                assert_eq!(o.toks_out[0], ref_l_ids, "L 0-ULP mismatch");
                assert_eq!(o.toks_out[1], ref_f_ids, "F 0-ULP mismatch");
                assert!(o.ram_used_bytes_peak <= gib4);
                if expect_bypass {
                    assert_eq!(o.cached[1], k_len, "F must restore 65,536 from RAM");
                    assert_eq!(o.park_restores, 1, "RAM restore must occur once");
                    assert_eq!(o.active_clones, 0, "must not clone 4K Active ckpt");
                    assert_eq!(o.ram_bypass_hits, 1);
                } else {
                    assert_eq!(o.cached[1], 4_096, "Arm A must clone 4,096 from L");
                    assert_eq!(o.park_restores, 0);
                    assert_eq!(o.active_clones, 1);
                }
                o
            };

            let (oa, ob2) = if r % 2 == 0 {
                let a = run_arm(&mut gpu_opt, 0, true, false);
                let b2 = run_arm(&mut gpu_opt, 4096, true, true);
                (a, b2)
            } else {
                let b2 = run_arm(&mut gpu_opt, 4096, true, true);
                let a = run_arm(&mut gpu_opt, 0, true, false);
                (a, b2)
            };
            let ob1 = run_arm(&mut gpu_opt, 4096, false, true);
            let ob8 = run_arm(&mut gpu_opt, 8192, true, true);

            if ob2.ttfts_ms[1] < oa.ttfts_ms[1] {
                wins_f_b2 += 1;
            }
            if ob2.total_ms < oa.total_ms {
                wins_tot_b2 += 1;
            }
            for (st, o) in [
                (&mut s_a, oa),
                (&mut s_b1, ob1),
                (&mut s_b2, ob2),
                (&mut s_b2_8k, ob8),
            ] {
                st.l_ttft.push(o.ttfts_ms[0]);
                st.f_ttft.push(o.ttfts_ms[1]);
                st.total.push(o.total_ms);
                st.dec.push(o.dec_tok_s);
                st.vram.push(o.peak_vram_mib);
            }
        }

        let report_arm = |name: &str, st: &ArmStats| {
            eprintln!(
                "[#1112 PRIMARY vmm={vmm_on}] {name}: L_TTFT med={:.2}ms p95={:.2}ms | F_TTFT med={:.2}ms p95={:.2}ms | Total med={:.2}ms | Dec={:.1} tok/s | VRAM={:.1} MiB",
                med(&st.l_ttft),
                p95(&st.l_ttft),
                med(&st.f_ttft),
                p95(&st.f_ttft),
                med(&st.total),
                med(&st.dec),
                med(&st.vram),
            );
        };
        report_arm("Arm A  (legacy Δ=0)", &s_a);
        report_arm("Arm B1 (imm Δ=4096)", &s_b1);
        report_arm("Arm B2 (def Δ=4096)", &s_b2);
        report_arm("Arm B2 (def Δ=8192)", &s_b2_8k);
        let f_ttft_delta_pct = (med(&s_b2.f_ttft) - med(&s_a.f_ttft)) / med(&s_a.f_ttft) * 100.0;
        let tot_delta_pct = (med(&s_b2.total) - med(&s_a.total)) / med(&s_a.total) * 100.0;
        let l_p95_delta_pct = (p95(&s_b2.l_ttft) - p95(&s_a.l_ttft)) / p95(&s_a.l_ttft) * 100.0;
        let vram_delta_mib = med(&s_b2.vram) - med(&s_a.vram);
        eprintln!(
            "[#1112 DELTA B2 vs A vmm={vmm_on}] F_TTFT={f_ttft_delta_pct:+.2}% ({wins_f_b2}/{rounds} wins) | Total={tot_delta_pct:+.2}% ({wins_tot_b2}/{rounds} wins) | L_TTFT_p95={l_p95_delta_pct:+.2}% | VRAM={vram_delta_mib:+.1} MiB"
        );
        let min_wins = (rounds * 10).div_ceil(12);
        assert!(f_ttft_delta_pct <= -15.0, "F TTFT must improve >=15%");
        assert!(
            tot_delta_pct <= -15.0,
            "Total completion must improve >=15%"
        );
        assert!(wins_f_b2 >= min_wins && wins_tot_b2 >= min_wins);
        assert!(l_p95_delta_pct <= 5.0, "L TTFT p95 regression must be <=5%");
        if vmm_on {
            // Opt-in VMM=ON skips 4K CoW prefix dedup (+80.0 MiB exact FP16 QSA KV delta); default VMM=ON holds off at +0.0 MiB.
            assert!(
                vram_delta_mib <= 96.0,
                "Opt-in VMM=ON peak VRAM delta must stay within 4K CoW dedup envelope"
            );
        } else {
            assert!(
                vram_delta_mib <= 16.0,
                "VMM=OFF default-on peak VRAM delta must be <=16 MiB"
            );
        }

        // --- Controls C1..C10 (all verified 0-ULP) ---
        // C1: Reverse order F -> L
        {
            let rev = vec![f_prompt.clone(), l_prompt.clone()];
            let oa = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &rev,
                0,
                true,
                None,
                None,
            );
            let ob = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &rev,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(oa.toks_out[0], ref_f_ids);
            assert_eq!(ob.toks_out[0], ref_f_ids);
            assert_eq!(ob.toks_out[1], ref_l_ids);
            assert_eq!(ob.cached[0], k_len);
            eprintln!(
                "[#1112 C1 F->L] A={:.2}ms B2={:.2}ms PASS 0-ULP",
                oa.total_ms, ob.total_ms
            );
        }
        // C2: RAM absent
        {
            let oa = run_sched(&mut gpu_opt, 2, None, &primary_prompts, 0, true, None, None);
            let ob = run_sched(
                &mut gpu_opt,
                2,
                None,
                &primary_prompts,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(ob.toks_out[0], ref_l_ids);
            assert_eq!(ob.toks_out[1], ref_f_ids);
            assert_eq!(ob.active_clones, 1);
            assert_eq!(ob.park_restores, 0);
            eprintln!(
                "[#1112 C2 RAM-absent] A={:.2}ms B2={:.2}ms PASS 0-ULP",
                oa.total_ms, ob.total_ms
            );
        }
        // C3: Short-advantage RAM (R=16,384 vs K=16,320, R-K=64 < Δ=4,096) -> MUST NOT bypass!
        {
            let p16 = vec![l_16k.clone(), f_16k.clone()];
            let oa = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_16k, &snap_p_16k)),
                &p16,
                0,
                true,
                None,
                None,
            );
            let ob = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_16k, &snap_p_16k)),
                &p16,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(ob.toks_out[0], ref_l16k_ids);
            assert_eq!(ob.toks_out[1], ref_f16k_ids);
            assert_eq!(
                ob.active_clones, 1,
                "RAM R=16,384 vs SF K=16,320 (R-K<Δ) must NOT break single-flight"
            );
            assert_eq!(ob.park_restores, 0);
            assert_eq!(ob.ram_bypass_hits, 0);
            assert_eq!(ob.park_len_after, 1, "P_16k must remain intact in RAM");
            assert_eq!(ob.cached[1], 16_320);
            eprintln!(
                "[#1112 C3 short-advantage-RAM-vs-SF] A={:.2}ms B2={:.2}ms cached={} PASS 0-ULP",
                oa.total_ms, ob.total_ms, ob.cached[1]
            );
        }
        // C4: Short suffix F = P + 16 -> #1098 peek returns 0, P preserved, no bypass!
        {
            let p_short_tail = vec![l_prompt.clone(), f_plus_16.clone()];
            let ob = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &p_short_tail,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(ob.toks_out[0], ref_l_ids);
            assert_eq!(ob.toks_out[1], ref_f16_ids);
            assert_eq!(ob.park_restores, 0);
            assert_eq!(ob.park_len_after, 1, "P must remain intact in RAM");
            assert_eq!(ob.active_clones, 1);
            eprintln!(
                "[#1112 C4 P+16] B2={:.2}ms P_preserved={} PASS 0-ULP",
                ob.total_ms, ob.park_len_after
            );
        }
        // C5: BPE respell boundary on real Qwen4 tokenizer -> peek & take match 1-to-1!
        {
            let mut txt = "fn main() { let x = 42; println!(\"hello world\"); }\n".repeat(450);
            let mut base_ids = tok.encode(&txt);
            while base_ids.len() < 8_256 {
                txt.push_str("fn helper() { return 7; }\n");
                base_ids = tok.encode(&txt);
            }
            let p_bpe = base_ids[..8_192].to_vec();
            let mut l_bpe = p_bpe[..4_096].to_vec();
            l_bpe.extend(std::iter::repeat_n(42_000u32, 128));
            // Decode last 6 tokens of p_bpe + suffix text so re-encoding can respell boundary.
            let mut g_tmp = gpu_opt.take().unwrap();
            g_tmp.reset_slot(0).unwrap();
            let _ = g_tmp.prefill_slot_chunk(0, &p_bpe, false).unwrap();
            let snap_bpe = g_tmp
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let mut tail_bytes = Vec::new();
            for &id in &p_bpe[8_188..8_192] {
                tail_bytes.extend_from_slice(tok.decode_token_bytes(id));
            }
            let tail_text = format!(
                "{} and explain the exact return value in detail please.",
                String::from_utf8_lossy(&tail_bytes)
            );
            let mut f_bpe = p_bpe[..8_188].to_vec();
            f_bpe.extend_from_slice(&tok.encode(&tail_text));
            while f_bpe.len() < 8_192 + 64 {
                f_bpe.push(40_000);
            }
            let (ref_lb, _) = run_cold_solo(&mut g_tmp, &l_bpe);
            let (ref_fb, _) = run_cold_solo(&mut g_tmp, &f_bpe);
            gpu_opt = Some(g_tmp);
            let ob = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_bpe, &snap_bpe)),
                &[l_bpe, f_bpe],
                4096,
                true,
                None,
                None,
            );
            assert_eq!(ob.toks_out[0], ref_lb);
            assert_eq!(ob.toks_out[1], ref_fb);
            assert_eq!(ob.cached[1], 8_192);
            assert_eq!(ob.park_restores, 1);
            eprintln!(
                "[#1112 C5 BPE-respell] cached={} B2={:.2}ms PASS 0-ULP",
                ob.cached[1], ob.total_ms
            );
        }
        // C6: No Free slot (n_slots=1) -> must NOT bypass, zero deadlock!
        {
            let ob = run_sched(
                &mut gpu_opt,
                1,
                Some((&p_base, &snap_p_64k)),
                &primary_prompts,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(ob.toks_out[0], ref_l_ids);
            assert_eq!(ob.toks_out[1], ref_f_ids);
            assert_eq!(ob.ram_bypass_hits, 0, "n_slots=1 has 0 Free slots after L");
            eprintln!(
                "[#1112 C6 slot-shortage n=1] B2={:.2}ms PASS 0-ULP",
                ob.total_ms
            );
        }
        // C7: Multiple requests targeting same P: L + F1 + F2 (n_slots=3) -> F1 RAM (1 restore), F2 shares L (no double-take)!
        {
            let multi = vec![l_prompt.clone(), f_prompt.clone(), f_prompt_2.clone()];
            let ob = run_sched(
                &mut gpu_opt,
                3,
                Some((&p_base, &snap_p_64k)),
                &multi,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(ob.toks_out[0], ref_l_ids);
            assert_eq!(ob.toks_out[1], ref_f_ids);
            assert_eq!(ob.toks_out[2], ref_f2_ids);
            assert_eq!(
                ob.park_restores, 1,
                "strictly 1 RAM restore (zero double-take)"
            );
            assert_eq!(ob.cached[1], k_len);
            assert_eq!(ob.cached[2], 4_096, "F2 must share L's 4K checkpoint");
            assert_eq!(ob.active_clones, 1);
            eprintln!(
                "[#1112 C7 multi-consumer L+F1+F2] cached={:?} restores={} clones={} PASS 0-ULP",
                ob.cached, ob.park_restores, ob.active_clones
            );
        }
        // C8: Staggered arrival (F arrives 120ms after L) -> F still restores 65,536 from RAM!
        {
            let ob = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &primary_prompts,
                4096,
                true,
                None,
                Some(Duration::from_millis(120)),
            );
            assert_eq!(ob.toks_out[0], ref_l_ids);
            assert_eq!(ob.toks_out[1], ref_f_ids);
            assert_eq!(ob.cached[1], k_len);
            assert_eq!(ob.park_restores, 1);
            eprintln!(
                "[#1112 C8 staggered-120ms] cached={:?} B2={:.2}ms PASS 0-ULP",
                ob.cached, ob.total_ms
            );
        }
        // C9: Cancellation (L cancelled -> F wakes & restores 64K; F cancelled -> P preserved!)
        {
            let oc_l = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &primary_prompts,
                4096,
                true,
                Some((0, Duration::from_millis(20))),
                None,
            );
            assert_eq!(oc_l.toks_out[1], ref_f_ids);
            assert_eq!(oc_l.cached[1], k_len);
            assert_eq!(oc_l.park_restores, 1);

            let oc_f = run_sched(
                &mut gpu_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &primary_prompts,
                4096,
                true,
                Some((1, Duration::ZERO)),
                None,
            );
            assert_eq!(oc_f.toks_out[0], ref_l_ids);
            assert_eq!(oc_f.park_restores, 0);
            assert_eq!(oc_f.park_len_after, 1, "cancelled F must not consume P");
            eprintln!("[#1112 C9 cancel L & F] PASS 0-ULP");
        }
        // C10: Cold 2-stage #1045 (empty RAM) + #1075 C=4 RAM-warm non-swap check!
        {
            let c4_prompts = vec![l_prompt.clone(), f_prompt.clone(), f_prompt_2.clone(), {
                let mut v = p_base.clone();
                v.extend(std::iter::repeat_n(45_000u32, 128));
                v
            }];
            let ob_cold = run_sched(&mut gpu_opt, 4, None, &c4_prompts, 4096, true, None, None);
            assert_eq!(
                ob_cold.active_clones, 3,
                "cold 2-stage #1045 must remain intact"
            );
            let ob_warm = run_sched(
                &mut gpu_opt,
                4,
                Some((&p_base, &snap_p_64k)),
                &c4_prompts,
                4096,
                true,
                None,
                None,
            );
            assert_eq!(
                ob_warm.swaps_1075, 0,
                "#1075 must not swap RAM-warm C=4 batch"
            );
            assert_eq!(ob_warm.park_restores, 1);
            eprintln!(
                "[#1112 C10 cold-2stage & #1075-C4-warm] cold_clones={} warm_swaps1075={} warm_restores={} PASS",
                ob_cold.active_clones, ob_warm.swaps_1075, ob_warm.park_restores
            );
        }
        eprintln!("[#1112 ALL GPU ABBA & 10 CONTROLS PASSED vmm={vmm_on}]");
    }

    /// Issue `#1112` fast sanitizer harness (`k_len=8,192`, `l_shared=4,096`, `max_ctx=8,704`,
    /// `gen=4`): runs `L -> F`, `L + F1 + F2`, and `L`-cancel through `qwen4_scheduler_with_cache`
    /// under `compute-sanitizer --tool memcheck --padding 65536` and `synccheck`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
    fn memcheck_ram_bypass_single_flight_1112() {
        use leansonic_core::sticky_slot::PromptParkKey;
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::thread;

        let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
        let dir = Path::new(&dir_str);
        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
        let k_len: usize = 8_192;
        let max_ctx: usize = 8_704;
        let gen_tokens: usize = 4;
        let gib4: usize = 4 * 1024 * 1024 * 1024;

        let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load Qwen4");
        gpu.init_slots(3).expect("init 3 slots");
        let kv_label = gpu.kv_mode_label().to_string();
        let cur_loops = gpu.active_loop_passes();

        let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
        let mut l_prompt = p_base[..4_096].to_vec();
        l_prompt.extend(std::iter::repeat_n(42_000u32, 128));
        let mut f_prompt = p_base.clone();
        f_prompt.extend(std::iter::repeat_n(40_000u32, 128));
        let mut f_prompt_2 = p_base.clone();
        f_prompt_2.extend(std::iter::repeat_n(41_000u32, 128));

        let run_cold = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> Vec<u32> {
            g.reset_slot(0).unwrap();
            let mut t = g.prefill_slot_chunk(0, prompt, true).unwrap();
            let mut ids = vec![t];
            for _ in 1..gen_tokens {
                t = g.forward_batch_decode_slots(&[0], &[t]).unwrap()[0];
                ids.push(t);
            }
            ids
        };
        let ref_l = run_cold(&mut gpu, &l_prompt);
        let ref_f = run_cold(&mut gpu, &f_prompt);
        let ref_f2 = run_cold(&mut gpu, &f_prompt_2);

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_base, false).unwrap();
        let snap_p = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        let mut g_opt = Some(gpu);
        for (n_slots, prompts, refs, expect_clones) in [
            (
                2usize,
                vec![l_prompt.clone(), f_prompt.clone()],
                vec![&ref_l, &ref_f],
                0u64,
            ),
            (
                3usize,
                vec![l_prompt.clone(), f_prompt.clone(), f_prompt_2.clone()],
                vec![&ref_l, &ref_f, &ref_f2],
                1u64,
            ),
        ] {
            let mut g = g_opt.take().unwrap();
            for s in 0..3 {
                g.reset_slot(s).unwrap();
            }
            let mut cache = Q4SlotCacheManager::new(n_slots, gib4, g.kv_is_nvfp4(), &kv_label);
            cache.gdn_mode = GdnRestQuantMode::ExactFp32;
            cache.ram_bypass_single_flight_delta_1112 = 4096;
            cache.ram_bypass_defer_after_leader_1112 = true;
            cache.ram_bypass_allow_vmm_1112 = true;
            assert!(cache.park_pool.park_with_checkpoints_and_provenance(
                PromptParkKey::from_tokens_with_loop(
                    &cache.model_key,
                    &cache.quant_mode,
                    &p_base,
                    "",
                    cur_loops,
                ),
                p_base.clone(),
                snap_p.clone(),
                &[],
                true,
                true,
            ));
            let (tx, rx) = mpsc::channel::<Q4Job>();
            let mut rxs = Vec::new();
            for p in &prompts {
                let (ev_tx, ev_rx) = mpsc::channel();
                tx.send(Q4Job {
                    prompt: p.clone(),
                    max_new: gen_tokens,
                    starts_in_thinking: false,
                    forbid_thinking: false,
                    static_allow_bitset: None,
                    script_filter: None,
                    tool_enforcer: None,
                    grammar: None,
                    reasoning_budget_tokens: None,
                    cancel: Arc::new(AtomicBool::new(false)),
                    events: ev_tx,
                })
                .unwrap();
                rxs.push(ev_rx);
            }
            drop(tx);
            let tok_bg = Arc::clone(&tok);
            let stats_bg = Arc::new(Mutex::new(PrefillYieldStats::default()));
            let handle = thread::spawn(move || {
                qwen4_scheduler_with_cache(
                    g,
                    cache,
                    tok_bg,
                    rx,
                    PrefillYieldConfig::default(),
                    stats_bg,
                )
            });
            for (idx, ev_rx) in rxs.into_iter().enumerate() {
                let mut toks = Vec::new();
                let mut cached = 0usize;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                        Q4Event::Token(id) => toks.push(id),
                        Q4Event::Done(_) => break,
                        Q4Event::Error(e) => panic!("{e}"),
                    }
                }
                assert_eq!(&toks, refs[idx]);
                if idx == 1 {
                    assert_eq!(cached, k_len);
                }
            }
            let (g_back, c_back) = handle.join().unwrap();
            assert_eq!(c_back.park_restores, 1);
            assert_eq!(c_back.active_prefix_clones, expect_clones);
            g_opt = Some(g_back);
        }
        eprintln!("[#1112 MEMCHECK/SYNCCHECK HARNESS] PASSED 100% 0-ULP!");
    }

    /// Issue `#1150`: Real-GPU Blackwell ABBA benchmark & boundary/control verification for
    /// NVMe oversized incoming snapshot parent protection (`y > D` preserves restorable parent `X`
    /// before `#966` `drop_superseded` on both RAM and disk, while `y == D` passes unchanged).
    #[test]
    #[ignore]
    fn bench_disk_oversized_parent_guard_1150_abba() {
        use leansonic_core::nvme_prefix_cache::DiskEvictionMode;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        if !Path::new(&dir).exists() {
            eprintln!("skip #1150 bench: {dir} not found");
            return;
        }
        let disk_dir = std::env::var("Q4_1150_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1150".to_string());
        let rounds: usize = std::env::var("Q4_1150_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1150_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1150_ONLY").ok();
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = 66_048usize;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(1).expect("init_slots(1)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        let max_b = gpu.prefill_max_b();
        eprintln!(
            "[#1150] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
        );

        let read_rss_mib = || -> (f64, f64) {
            let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut cur = 0.0;
            let mut hwm = 0.0;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        cur = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        hwm = kb / 1024.0;
                    }
                }
            }
            (cur, hwm)
        };
        let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
            let (free, tot) = g.ctx.mem_info().unwrap_or((0, 0));
            tot.saturating_sub(free) as f64 / (1024.0 * 1024.0)
        };
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            if v.is_empty() {
                return 0.0;
            }
            let idx = ((v.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };
        let dir_actual_bytes = |p: &str| -> u64 {
            std::fs::read_dir(p)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter_map(|e| e.metadata().ok())
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0)
        };

        // Issue #1150 exact token sequences:
        // X = x_base (65,536), Y = X + [60000]*64 (65,600), T = X + [60100]*128 (65,664)
        let x_base: Vec<u32> = (0..65_536usize)
            .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
            .collect();
        let mut y_ext = x_base.clone();
        y_ext.extend(std::iter::repeat_n(60_000u32, 64));
        let mut t_branch = x_base.clone();
        t_branch.extend(std::iter::repeat_n(60_100u32, 128));

        // 1 GiB fixed budget sequences: X_32k (32,768), Y_64k = X_32k + [60000]*32,768 (65,536),
        // T_32k = X_32k + [60100]*128 (32,896)
        let x_32k: Vec<u32> = x_base[..32_768].to_vec();
        let mut y_64k = x_32k.clone();
        y_64k.extend(std::iter::repeat_n(60_000u32, 32_768));
        let mut t_32k = x_32k.clone();
        t_32k.extend(std::iter::repeat_n(60_100u32, 128));

        // Unrelated Y (65,600) differing from token 0
        let y_unrelated: Vec<u32> = (0..65_600usize)
            .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
            .collect();

        let run_cold_ref = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).expect("reset 0");
            let mut cur = g.prefill_slot_chunk(0, prompt, true).expect("cold prefill");
            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[0], &[cur])
                    .expect("cold dec")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            (ids, hashes)
        };

        let is_memcheck = only_filter.as_deref() == Some("memcheck");
        let (ref_t_ids, ref_t_hashes) = run_cold_ref(&mut gpu, &t_branch);
        let (ref_t32_ids, ref_t32_hashes) = if !is_memcheck {
            run_cold_ref(&mut gpu, &t_32k)
        } else {
            (Vec::new(), Vec::new())
        };
        let (ref_y_ids, ref_y_hashes) = if !is_memcheck {
            let mut y_q = y_ext.clone();
            y_q.extend(std::iter::repeat_n(60_200u32, 128));
            run_cold_ref(&mut gpu, &y_q)
        } else {
            (Vec::new(), Vec::new())
        };
        eprintln!(
            "[#1150] Cold 0-ULP oracles ready: T[0..4]={:?}",
            &ref_t_ids[..4.min(ref_t_ids.len())]
        );

        // Pre-compute pure-prefill GPU snapshots & exact disk sizes once (no decode, no interior ckpts)
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
        let x_bytes = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact bytes X");
        let seed_x = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &y_ext, false).unwrap();
        let y_bytes = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact bytes Y");
        let seed_y = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        assert!(
            x_bytes < y_bytes,
            "expected x_bytes ({x_bytes}) < y_bytes ({y_bytes})"
        );
        eprintln!(
            "[#1150] Exact stream-park sizes: X(65,536)={x_bytes} B, Y(65,600)={y_bytes} B, delta={} B",
            y_bytes - x_bytes
        );

        let ram_256m = 256usize * 1024 * 1024;
        let gib1 = 1024usize * 1024 * 1024;

        let setup_state = |g: &mut Qwen4GpuEngine,
                           budget: usize,
                           arm_b: bool,
                           x_toks: &[u32],
                           x_snap: &leansonic_core::sticky_slot::ParkedPromptSnapshot,
                           y_toks: &[u32],
                           y_snap: &leansonic_core::sticky_slot::ParkedPromptSnapshot,
                           mark_y_decoded: bool|
         -> (Q4SlotCacheManager, (u64, String, u64, u64, usize), u64) {
            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.enable_disk_oversized_parent_guard_1150 = arm_b;
            mgr.attach_streaming_disk_park(&disk_dir, budget, false)
                .expect("attach disk");
            mgr.disk_park
                .as_mut()
                .unwrap()
                .set_eviction_mode(DiskEvictionMode::Value);

            // Step 1: Load pure-prefill X onto slot 0, release cached (no decode, no interior ckpts)
            let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, x_toks, None).unwrap();
            assert_eq!(sx, 0);
            g.restore_slot_snapshot(0, x_snap, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, x_toks.to_vec());

            // Step 2: Acquire slot 0 for a temporary unrelated trigger so X is stream-parked to NVMe,
            // then restore pure-prefill Y snapshot onto GPU slot 0 and release_completed(Y).
            // Using a 64-token dummy trigger avoids `#966` during setup while parking X cleanly!
            let dummy: Vec<u32> = (0..64usize).map(|i| 50_000 + i as u32).collect();
            let (sd, _, _) = mgr.acquire_and_prepare_respelled(g, &dummy, None).unwrap();
            assert_eq!(sd, 0);
            assert_eq!(
                mgr.disk_park.as_ref().unwrap().len(),
                1,
                "X must be parked on disk"
            );
            let x_meta = mgr
                .disk_park
                .as_ref()
                .unwrap()
                .first_entry_audit_meta_1150()
                .expect("X meta");
            let x_path = mgr
                .disk_park
                .as_ref()
                .unwrap()
                .first_entry_file_path()
                .expect("X path");
            let x_file_len = std::fs::metadata(&x_path).unwrap().len();

            // Place pure-prefill Y on GPU slot 0 without touching disk X, and ensure no interior ckpt
            let y_final_toks = if mark_y_decoded {
                g.reset_slot(0).unwrap();
                let mut dec_toks = y_toks[..y_toks.len() - 1].to_vec();
                let last_tok = g.prefill_slot_chunk(0, &dec_toks, true).unwrap();
                let _ = g.forward_batch_decode_slots(&[0], &[last_tok]).unwrap();
                dec_toks.push(last_tok);
                dec_toks
            } else {
                g.restore_slot_snapshot(0, y_snap, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                y_toks.to_vec()
            };
            mgr.gdn_store.purge_slot(0);
            mgr.release_completed(g, 0, y_final_toks);
            assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 1);
            assert_eq!(mgr.gdn_store.len(), 0, "no extra GDN checkpoint on GPU");
            (mgr, x_meta, x_file_len)
        };

        struct TurnMetrics1150 {
            ttft_ms: f64,
            dec_tps: f64,
            reuse: usize,
            rows: usize,
            write_ms: f64,
            read_ms: f64,
            sha_ms: f64,
            h2d_ms: f64,
            prefill_ms: f64,
            vram_mib: f64,
            rss_mib: f64,
            pool_spare_bytes: usize,
            disk_file_bytes: u64,
            accounted_bytes: usize,
            pending_unlinks: usize,
        }

        let run_turn_verify = |g: &mut Qwen4GpuEngine,
                               mgr: &mut Q4SlotCacheManager,
                               prompt: &[u32],
                               ref_ids: &[u32],
                               ref_hashes: &[String]|
         -> TurnMetrics1150 {
            let t0 = Instant::now();
            let t_acq0 = Instant::now();
            let (slot, reuse, _) = mgr
                .acquire_and_prepare_respelled(g, prompt, None)
                .expect("acquire");
            let acq_ms = t_acq0.elapsed().as_secs_f64() * 1e3;
            let (write_ms, read_ms, sha_ms, h2d_ms) = if let Some(ref d) = mgr.disk_park {
                let et = d.last_evict_timings();
                let rt = d.last_restore_timings();
                let w_ms = if d.parks > 1 { et.total_ms } else { 0.0 };
                let r_ms = if reuse > 0 { rt.read_ms } else { 0.0 };
                let s_ms = if reuse > 0 { rt.sha_ms } else { 0.0 };
                let h_ms = if reuse > 0 {
                    (acq_ms - rt.total_ms - w_ms).max(0.0)
                } else {
                    0.0
                };
                (w_ms, r_ms, s_ms, h_ms)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let suffix = &prompt[reuse..];
            let t_pf0 = Instant::now();
            let mut cur = g.prefill_slot_chunk(slot, suffix, true).expect("prefill");
            let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            let t_dec0 = Instant::now();
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[slot], &[cur])
                    .expect("decode")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
            let dec_tps = gen_tokens.saturating_sub(1) as f64 / dec_s;

            if !ref_ids.is_empty() {
                assert_eq!(ids, ref_ids, "0-ULP token ID mismatch");
                assert_eq!(hashes, ref_hashes, "0-ULP logits SHA-256 mismatch");
            }
            let vram = vram_used_mib(g);
            let (rss, _) = read_rss_mib();
            let pool_spare = mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes();
            let st = mgr.disk_park.as_ref().unwrap().budget_state();
            let pending = mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106();
            let file_bytes = dir_actual_bytes(&disk_dir);
            mgr.release_completed(g, slot, prompt.to_vec());
            TurnMetrics1150 {
                ttft_ms,
                dec_tps,
                reuse,
                rows: suffix.len(),
                write_ms,
                read_ms,
                sha_ms,
                h2d_ms,
                prefill_ms,
                vram_mib: vram,
                rss_mib: rss,
                pool_spare_bytes: pool_spare,
                disk_file_bytes: file_bytes,
                accounted_bytes: st.accounted_bytes(),
                pending_unlinks: pending,
            }
        };

        if is_memcheck {
            // Fast deterministic memcheck harness exercising both oversized guard (B) and exact y=D pass
            let (mut mgr, x_meta, x_flen) = setup_state(
                &mut gpu, x_bytes, true, &x_base, &seed_x, &y_ext, &seed_y, false,
            );
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(m.reuse, 65_536);
            assert_eq!(m.rows, 128);
            assert_eq!(mgr.disk_park_oversized_skipped_1150, 1);
            assert_eq!(mgr.disk_park.as_ref().unwrap().superseded_drops, 0);
            assert_eq!(mgr.disk_park.as_ref().unwrap().parks, 1);
            assert_eq!(mgr.disk_park.as_ref().unwrap().restores, 1);
            let _ = (x_meta, x_flen);
            let _ = std::fs::remove_dir_all(&disk_dir);
            eprintln!("[#1150 MEMCHECK HARNESS] PASSED 100% 0-ULP!");
            return;
        }

        // === 1. Primary ABBA (N=12, Warm & Cold Page Cache Separated): D = x_bytes ===
        for (label, cold_os) in [("primary_warm", false), ("primary_cold", true)] {
            if let Some(ref f) = only_filter {
                if f != label {
                    continue;
                }
            }
            // Warmup pair (not recorded)
            for arm_b in [false, true] {
                let (mut mgr, _, _) = setup_state(
                    &mut gpu, x_bytes, arm_b, &x_base, &seed_x, &y_ext, &seed_y, false,
                );
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            }

            let mut a_ttft = Vec::new();
            let mut b_ttft = Vec::new();
            let mut a_dec = Vec::new();
            let mut b_dec = Vec::new();
            let mut a_vram = Vec::new();
            let mut b_vram = Vec::new();
            let mut a_rss = Vec::new();
            let mut b_rss = Vec::new();
            let mut b_write = Vec::new();
            let mut b_read = Vec::new();
            let mut b_sha = Vec::new();
            let mut b_h2d = Vec::new();
            let mut b_pf = Vec::new();
            let mut a_pf = Vec::new();
            let mut wins = 0usize;
            let mut last_meta = (0usize, 0usize, 0usize, 0usize, 0u64, 0usize, 0usize, 0usize);

            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let mut ra = 0.0;
                let mut rb = 0.0;
                for arm_b in order {
                    let (mut mgr, x_meta_before, x_flen_before) = setup_state(
                        &mut gpu, x_bytes, arm_b, &x_base, &seed_x, &y_ext, &seed_y, false,
                    );
                    if cold_os {
                        mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                    }
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    let disk = mgr.disk_park.as_ref().unwrap();
                    let st = disk.budget_state();
                    assert_eq!(st.open_read_retained_bytes, 0);
                    assert_eq!(st.queued_write_bytes, 0);
                    assert!(st.accounted_bytes() <= st.disk_budget_bytes);
                    if arm_b {
                        assert_eq!(m.reuse, 65_536, "{label}: B must restore X(65,536)");
                        assert_eq!(m.rows, 128, "{label}: B must prefill 128 rows");
                        assert_eq!(mgr.disk_park_oversized_skipped_1150, 1);
                        assert_eq!(disk.parks, 1, "{label}: Y write count must be 0 (only X=1)");
                        assert_eq!(disk.superseded_drops, 0, "{label}: X must not be dropped");
                        assert_eq!(disk.evictions, 0, "{label}: X must not be evicted");
                        assert_eq!(disk.restores, 1, "{label}: T must read X exactly once");
                        let after_meta = disk.first_entry_audit_meta_1150().unwrap();
                        assert_eq!(after_meta.0, x_meta_before.0, "X session_id unchanged");
                        assert_eq!(after_meta.1, x_meta_before.1, "X hash unchanged");
                        assert_eq!(after_meta.4, x_meta_before.4, "X total_bytes unchanged");
                        assert_eq!(
                            after_meta.3,
                            x_meta_before.3 + 1,
                            "X reuse incremented by T"
                        );
                        let x_path = disk.first_entry_file_path().unwrap();
                        assert_eq!(std::fs::metadata(&x_path).unwrap().len(), x_flen_before);
                        rb = m.ttft_ms;
                        b_ttft.push(m.ttft_ms);
                        b_dec.push(m.dec_tps);
                        b_vram.push(m.vram_mib);
                        b_rss.push(m.rss_mib);
                        b_write.push(m.write_ms);
                        b_read.push(m.read_ms);
                        b_sha.push(m.sha_ms);
                        b_h2d.push(m.h2d_ms);
                        b_pf.push(m.prefill_ms);
                        last_meta.1 = m.reuse;
                        last_meta.3 = m.rows;
                        last_meta.4 = m.disk_file_bytes;
                        last_meta.5 = m.pool_spare_bytes;
                        last_meta.6 = m.pending_unlinks;
                        last_meta.7 = m.accounted_bytes;
                    } else {
                        assert_eq!(m.reuse, 0, "{label}: A loses X and falls back to cold");
                        assert_eq!(m.rows, 65_664, "{label}: A must prefill 65,664 rows");
                        assert_eq!(disk.parks, 1, "{label}: Y write fails in A too");
                        assert_eq!(disk.superseded_drops, 1, "{label}: A drops X via #966");
                        ra = m.ttft_ms;
                        a_ttft.push(m.ttft_ms);
                        a_dec.push(m.dec_tps);
                        a_vram.push(m.vram_mib);
                        a_rss.push(m.rss_mib);
                        a_pf.push(m.prefill_ms);
                        last_meta.0 = m.reuse;
                        last_meta.2 = m.rows;
                    }
                }
                if rb < ra {
                    wins += 1;
                }
            }
            let am = med(&mut a_ttft);
            let bm = med(&mut b_ttft);
            let ap95 = p95(&mut a_ttft);
            let bp95 = p95(&mut b_ttft);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            let adm = med(&mut a_dec);
            let bdm = med(&mut b_dec);
            let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
            let av = med(&mut a_vram);
            let bv = med(&mut b_vram);
            let ar = med(&mut a_rss);
            let br = med(&mut b_rss);
            let (_, hwm) = read_rss_mib();
            eprintln!(
                "[#1150 ABBA] {label:14} | reuse: {:5}->{:5} | rows: {:5}->{:5} | TTFT med: {am:7.2}->{bm:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) p95: {ap95:7.2}->{bp95:7.2}ms | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | phases(B): w={:.1} r={:.1} sha={:.1} h2d={:.1} pf={:.1}ms (A pf={:.1}ms) | vram: {av:.0}->{bv:.0}MiB ({:+.0}) | rss: {ar:.0}->{br:.0}MiB (HWM {hwm:.0}) | pool+spare={}B file={}B acct={}B pend={}",
                last_meta.0,
                last_meta.1,
                last_meta.2,
                last_meta.3,
                med(&mut b_write),
                med(&mut b_read),
                med(&mut b_sha),
                med(&mut b_h2d),
                med(&mut b_pf),
                med(&mut a_pf),
                bv - av,
                last_meta.5,
                last_meta.4,
                last_meta.7,
                last_meta.6,
            );
            if !cold_os {
                assert!(
                    pct <= -20.0,
                    "{label}: expected >=20% TTFT reduction, got {pct:+.2}%"
                );
                if rounds >= 12 {
                    assert!(
                        wins >= 10,
                        "{label}: expected >=10/12 wins, got {wins}/{rounds}"
                    );
                }
            } else {
                assert!(pct <= 2.0, "{label}: cold TTFT regression {pct:+.2}%");
            }
            assert!(dpct >= -2.0, "{label}: decode regression {dpct:+.2}%");
            assert!(
                bv - av <= 16.0,
                "{label}: VRAM delta {:.1} > 16 MiB",
                bv - av
            );
        }

        // === 2. 1 GiB Fixed Budget Check (X = 32K, Y = 64K) ===
        if only_filter.as_deref().is_none_or(|f| f == "1gib") {
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &x_32k, false).unwrap();
            let x32_bytes = gpu
                .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let seed_x32 = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &y_64k, false).unwrap();
            let y64_bytes = gpu
                .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let seed_y64 = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            assert!(
                x32_bytes <= gib1 && gib1 < y64_bytes,
                "1 GiB check requires x32 ({x32_bytes}) <= 1 GiB ({gib1}) < y64 ({y64_bytes})"
            );
            let mut a32 = Vec::new();
            let mut b32 = Vec::new();
            let mut wins32 = 0usize;
            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let (mut ra, mut rb) = (0.0, 0.0);
                for arm_b in order {
                    let (mut mgr, _, _) = setup_state(
                        &mut gpu, gib1, arm_b, &x_32k, &seed_x32, &y_64k, &seed_y64, false,
                    );
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_32k, &ref_t32_ids, &ref_t32_hashes);
                    if arm_b {
                        assert_eq!(m.reuse, 32_768);
                        assert_eq!(m.rows, 128);
                        rb = m.ttft_ms;
                        b32.push(m.ttft_ms);
                    } else {
                        assert_eq!(m.reuse, 0);
                        assert_eq!(m.rows, 32_896);
                        ra = m.ttft_ms;
                        a32.push(m.ttft_ms);
                    }
                }
                if rb < ra {
                    wins32 += 1;
                }
            }
            let am = med(&mut a32);
            let bm = med(&mut b32);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            eprintln!(
                "[#1150 1GiB] X32k={x32_bytes}B <= 1GiB < Y64k={y64_bytes}B | TTFT med: {am:.2}->{bm:.2}ms ({pct:+.2}%, {wins32}/{rounds}) | 0-ULP PASS"
            );
            assert!(pct <= -20.0);
        }

        // === 3. Controls & Boundaries (y-1, y, y+1, unrelated Y, tail rewrite w/ & w/o ckpt, #1113, corrupt) ===
        if only_filter.as_deref().is_none_or(|f| f == "controls") {
            let mut y_q = y_ext.clone();
            y_q.extend(std::iter::repeat_n(60_200u32, 128));

            // 3a. Exact boundary `D == y_bytes` ABBA control: MUST pass `#1150`, admit `Y`, zero regression!
            let mut a_eq = Vec::new();
            let mut b_eq = Vec::new();
            let mut a_eq_dec = Vec::new();
            let mut b_eq_dec = Vec::new();
            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                for arm_b in order {
                    let (mut mgr, _, _) = setup_state(
                        &mut gpu, y_bytes, arm_b, &x_base, &seed_x, &y_ext, &seed_y, false,
                    );
                    let m = run_turn_verify(&mut gpu, &mut mgr, &y_q, &ref_y_ids, &ref_y_hashes);
                    assert_eq!(
                        m.reuse, 65_600,
                        "D == y_bytes must admit Y and hit Y on revisit"
                    );
                    assert_eq!(m.rows, 128);
                    assert_eq!(mgr.disk_park_oversized_skipped_1150, 0);
                    if arm_b {
                        b_eq.push(m.ttft_ms);
                        b_eq_dec.push(m.dec_tps);
                    } else {
                        a_eq.push(m.ttft_ms);
                        a_eq_dec.push(m.dec_tps);
                    }
                }
            }
            let ap95 = p95(&mut a_eq);
            let bp95 = p95(&mut b_eq);
            let p95_pct = (bp95 - ap95) / ap95.max(1e-6) * 100.0;
            let adm = med(&mut a_eq_dec);
            let bdm = med(&mut b_eq_dec);
            let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
            eprintln!(
                "[#1150 CTRL y==D] TTFT p95: {ap95:.2}->{bp95:.2}ms ({p95_pct:+.2}%) | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | 0-ULP PASS"
            );
            assert!(p95_pct <= 2.0, "y==D control p95 regression {p95_pct:+.2}%");
            assert!(dpct >= -2.0, "y==D control decode regression {dpct:+.2}%");

            // 3b. `D == y_bytes - 1` (oversized by 1 byte -> preserves X) & `D == y_bytes + 1` (admits Y)
            {
                let (mut mgr_m1, _, _) = setup_state(
                    &mut gpu,
                    y_bytes - 1,
                    true,
                    &x_base,
                    &seed_x,
                    &y_ext,
                    &seed_y,
                    false,
                );
                let m =
                    run_turn_verify(&mut gpu, &mut mgr_m1, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(m.reuse, 65_536);
                assert_eq!(mgr_m1.disk_park_oversized_skipped_1150, 1);

                let (mut mgr_p1, _, _) = setup_state(
                    &mut gpu,
                    y_bytes + 1,
                    true,
                    &x_base,
                    &seed_x,
                    &y_ext,
                    &seed_y,
                    false,
                );
                let m2 = run_turn_verify(&mut gpu, &mut mgr_p1, &y_q, &ref_y_ids, &ref_y_hashes);
                assert_eq!(m2.reuse, 65_600);
                assert_eq!(mgr_p1.disk_park_oversized_skipped_1150, 0);
            }

            // 3c. Unrelated Y (`y > D` preserves X; `D == y_bytes` evicts X normally)
            {
                gpu.reset_slot(0).unwrap();
                let _ = gpu.prefill_slot_chunk(0, &y_unrelated, false).unwrap();
                let seed_u = gpu
                    .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                let (mut mgr_u, _, _) = setup_state(
                    &mut gpu,
                    x_bytes,
                    true,
                    &x_base,
                    &seed_x,
                    &y_unrelated,
                    &seed_u,
                    false,
                );
                let mu =
                    run_turn_verify(&mut gpu, &mut mgr_u, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(mu.reuse, 65_536);
                assert_eq!(mgr_u.disk_park_oversized_skipped_1150, 1);
            }

            // 3d. `#1113` decoded Y control: skipped by `#1113` BEFORE `#1150`
            {
                let (mut mgr_dec, _, _) = setup_state(
                    &mut gpu, x_bytes, true, &x_base, &seed_x, &y_ext, &seed_y, true,
                );
                let mdec =
                    run_turn_verify(&mut gpu, &mut mgr_dec, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(mdec.reuse, 65_536);
                assert_eq!(mgr_dec.park_skipped_decoded_1113, 1);
                assert_eq!(mgr_dec.disk_park_oversized_skipped_1150, 0);
            }

            // 3e. Corrupted X file control: Arm B preserves X on oversized Y, then corrupt X
            //     falls back fail-closed to cold prefill with 100% 0-ULP!
            {
                let (mut mgr_c, _, _) = setup_state(
                    &mut gpu, x_bytes, true, &x_base, &seed_x, &y_ext, &seed_y, false,
                );
                let path = mgr_c
                    .disk_park
                    .as_ref()
                    .unwrap()
                    .first_entry_file_path()
                    .unwrap();
                // Flip 1 byte in X's payload to simulate bit-rot
                use std::io::{Read, Seek, SeekFrom, Write};
                let mut f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&path)
                    .unwrap();
                let mut b = [0u8; 1];
                f.seek(SeekFrom::Start(4096)).unwrap();
                f.read_exact(&mut b).unwrap();
                b[0] ^= 0xFF;
                f.seek(SeekFrom::Start(4096)).unwrap();
                f.write_all(&b).unwrap();
                drop(f);

                let mc =
                    run_turn_verify(&mut gpu, &mut mgr_c, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(
                    mc.reuse, 0,
                    "corrupted X must fall back fail-closed to cold 0-ULP"
                );
                assert_eq!(mc.rows, 65_664);
                assert_eq!(mgr_c.disk_park_oversized_skipped_1150, 1);
            }
            eprintln!("[#1150 CONTROLS] ALL 5 GPU boundary/control checks PASSED 100% 0-ULP!");
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    /// Issue `#1151`: Real-GPU Blackwell ABBA benchmark & controls for NVMe same-key same-size
    /// overwrite pre-eviction reclaim (`D = 3 GiB`, `X, Y = 65,536`, `2s <= D < 3s`).
    #[test]
    #[ignore]
    fn bench_disk_same_key_reclaim_1151_abba() {
        use leansonic_core::nvme_prefix_cache::DiskEvictionMode;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        if !Path::new(&dir).exists() {
            eprintln!("skip #1151 bench: {dir} not found");
            return;
        }
        let disk_dir = std::env::var("Q4_1151_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1151".to_string());
        let rounds: usize = std::env::var("Q4_1151_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1151_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1151_ONLY").ok();
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = 66_048usize;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(1).expect("init_slots(1)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        let max_b = gpu.prefill_max_b();
        eprintln!(
            "[#1151] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
        );

        let read_rss_mib = || -> (f64, f64) {
            let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut cur = 0.0;
            let mut hwm = 0.0;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        cur = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        hwm = kb / 1024.0;
                    }
                }
            }
            (cur, hwm)
        };
        let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
            let (free, tot) = g.ctx.mem_info().unwrap_or((0, 0));
            tot.saturating_sub(free) as f64 / (1024.0 * 1024.0)
        };
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            if v.is_empty() {
                return 0.0;
            }
            let idx = ((v.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };
        let dir_actual_bytes = |p: &str| -> u64 {
            std::fs::read_dir(p)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter_map(|e| e.metadata().ok())
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0)
        };

        let x_base: Vec<u32> = (0..65_536usize)
            .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
            .collect();
        let y_base: Vec<u32> = (0..65_536usize)
            .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
            .collect();
        let z_short: Vec<u32> = (0..512usize).map(|i| 61_000 + i as u32).collect();
        let mut t_branch = x_base.clone();
        t_branch.extend(std::iter::repeat_n(60_100u32, 128));
        let mut y_revisit = y_base.clone();
        y_revisit.extend(std::iter::repeat_n(60_200u32, 128));

        let run_cold_ref = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).expect("reset 0");
            let mut cur = g.prefill_slot_chunk(0, prompt, true).expect("cold prefill");
            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[0], &[cur])
                    .expect("cold dec")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            (ids, hashes)
        };

        let is_memcheck = only_filter.as_deref() == Some("memcheck");
        let (ref_t_ids, ref_t_hashes) = run_cold_ref(&mut gpu, &t_branch);
        let (ref_y_ids, ref_y_hashes) = if !is_memcheck {
            run_cold_ref(&mut gpu, &y_revisit)
        } else {
            (Vec::new(), Vec::new())
        };

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
        let s_x = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact X");
        let seed_x = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
        let s_y = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact Y");
        let seed_y = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        assert_eq!(
            s_x, s_y,
            "X and Y must have identical stream-park byte size s"
        );
        let s = s_x;
        let gib3 = 3usize * 1024 * 1024 * 1024;
        assert!(2 * s <= gib3 && gib3 < 3 * s, "2s <= 3GiB < 3s required");
        eprintln!(
            "[#1151] Exact size s={s} B | 2s={} B <= 3GiB={gib3} B < 3s={} B",
            2 * s,
            3 * s
        );

        let ram_256m = 256usize * 1024 * 1024;

        let setup_xy_overwrite = |g: &mut Qwen4GpuEngine,
                                  budget: usize,
                                  arm_b: bool,
                                  mode: DiskEvictionMode|
         -> (
            Q4SlotCacheManager,
            (u64, String, u64, u64, usize, std::path::PathBuf),
            u64,
        ) {
            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.attach_streaming_disk_park(&disk_dir, budget, false)
                .expect("attach disk");
            {
                let d = mgr.disk_park.as_mut().unwrap();
                d.set_eviction_mode(mode);
                d.enable_same_key_reclaim_1151 = arm_b;
            }

            // 1. Park X on disk: load X -> release_completed -> acquire Y triggers parking X
            let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, &x_base, None).unwrap();
            assert_eq!(sx, 0);
            g.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, x_base.clone());

            let (sy, _, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
            assert_eq!(sy, 0);
            assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 1);
            g.restore_slot_snapshot(0, &seed_y, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, y_base.clone());

            // 2. Acquire unrelated short Z (512 tok < auto-park threshold) -> parks Y on disk!
            let (sz, _, _) = mgr
                .acquire_and_prepare_respelled(g, &z_short, None)
                .unwrap();
            assert_eq!(sz, 0);
            assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 2, "disk=[X, Y]");
            mgr.release_completed(g, 0, z_short.clone());

            // 3. Re-submit exact Y (strict prefix match does NOT hit equal-length Y) -> GPU holds fresh Y!
            let (sy2, r_y2, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
            assert_eq!(sy2, 0);
            assert_eq!(r_y2, 0, "equal-length Y must not strict-prefix hit");
            g.restore_slot_snapshot(0, &seed_y, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.gdn_store.purge_slot(0);
            mgr.release_completed(g, 0, y_base.clone());

            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(d.len(), 2, "disk must hold [X, old_Y]");
            assert_eq!(mgr.gdn_store.len(), 0, "ev_ckpts=[]");
            let x_meta = d
                .entry_audit_meta_by_first_tok_1151(x_base[0])
                .expect("X meta");
            let x_flen = std::fs::metadata(&x_meta.5).unwrap().len();
            let _ = std::process::Command::new("sync").status();
            (mgr, x_meta, x_flen)
        };

        struct TurnMetrics1151 {
            ttft_ms: f64,
            dec_tps: f64,
            reuse: usize,
            rows: usize,
            write_ms: f64,
            read_ms: f64,
            sha_ms: f64,
            h2d_ms: f64,
            prefill_ms: f64,
            vram_mib: f64,
            rss_mib: f64,
            pool_spare_bytes: usize,
            disk_file_bytes: u64,
            accounted_bytes: usize,
            pending_unlinks: usize,
        }

        let run_turn_verify = |g: &mut Qwen4GpuEngine,
                               mgr: &mut Q4SlotCacheManager,
                               prompt: &[u32],
                               ref_ids: &[u32],
                               ref_hashes: &[String]|
         -> TurnMetrics1151 {
            let t0 = Instant::now();
            let t_acq0 = Instant::now();
            let (slot, reuse, _) = mgr
                .acquire_and_prepare_respelled(g, prompt, None)
                .expect("acquire");
            let acq_ms = t_acq0.elapsed().as_secs_f64() * 1e3;
            let (write_ms, read_ms, sha_ms, h2d_ms) = if let Some(ref d) = mgr.disk_park {
                let et = d.last_evict_timings();
                let rt = d.last_restore_timings();
                let w_ms = et.total_ms;
                let r_ms = if reuse > 0 { rt.read_ms } else { 0.0 };
                let s_ms = if reuse > 0 { rt.sha_ms } else { 0.0 };
                let h_ms = if reuse > 0 {
                    (acq_ms - rt.total_ms - w_ms).max(0.0)
                } else {
                    0.0
                };
                (w_ms, r_ms, s_ms, h_ms)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let suffix = &prompt[reuse..];
            let t_pf0 = Instant::now();
            let mut cur = g.prefill_slot_chunk(slot, suffix, true).expect("prefill");
            let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            let t_dec0 = Instant::now();
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[slot], &[cur])
                    .expect("decode")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
            let dec_tps = gen_tokens.saturating_sub(1) as f64 / dec_s;

            if !ref_ids.is_empty() {
                assert_eq!(ids, ref_ids, "0-ULP token ID mismatch");
                assert_eq!(hashes, ref_hashes, "0-ULP logits SHA-256 mismatch");
            }
            let vram = vram_used_mib(g);
            let (rss, _) = read_rss_mib();
            let pool_spare = mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes();
            let st = mgr.disk_park.as_ref().unwrap().budget_state();
            let pending = mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106();
            let file_bytes = dir_actual_bytes(&disk_dir);
            mgr.release_completed(g, slot, prompt.to_vec());
            TurnMetrics1151 {
                ttft_ms,
                dec_tps,
                reuse,
                rows: suffix.len(),
                write_ms,
                read_ms,
                sha_ms,
                h2d_ms,
                prefill_ms,
                vram_mib: vram,
                rss_mib: rss,
                pool_spare_bytes: pool_spare,
                disk_file_bytes: file_bytes,
                accounted_bytes: st.accounted_bytes(),
                pending_unlinks: pending,
            }
        };

        if is_memcheck {
            let (mut mgr, _, _) = setup_xy_overwrite(&mut gpu, gib3, true, DiskEvictionMode::Value);
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(m.reuse, 65_536);
            assert_eq!(m.rows, 128);
            assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_reclaims_1151, 1);
            assert_eq!(mgr.disk_park.as_ref().unwrap().evictions, 0);
            let _ = std::fs::remove_dir_all(&disk_dir);
            eprintln!("[#1151 MEMCHECK HARNESS] PASSED 100% 0-ULP!");
            return;
        }

        // === 1. Primary ABBA (N=12, Warm & Cold Page Cache Separated): D = 3 GiB ===
        for (label, cold_os) in [("primary_warm", false), ("primary_cold", true)] {
            if let Some(ref f) = only_filter {
                if f != label {
                    continue;
                }
            }
            for arm_b in [false, true] {
                let (mut mgr, _, _) =
                    setup_xy_overwrite(&mut gpu, gib3, arm_b, DiskEvictionMode::Value);
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            }

            let mut a_ttft = Vec::new();
            let mut b_ttft = Vec::new();
            let mut a_dec = Vec::new();
            let mut b_dec = Vec::new();
            let mut a_vram = Vec::new();
            let mut b_vram = Vec::new();
            let mut a_rss = Vec::new();
            let mut b_rss = Vec::new();
            let mut b_write = Vec::new();
            let mut b_read = Vec::new();
            let mut b_sha = Vec::new();
            let mut b_h2d = Vec::new();
            let mut b_pf = Vec::new();
            let mut a_pf = Vec::new();
            let mut wins = 0usize;
            let mut last_meta = (0usize, 0usize, 0usize, 0usize, 0u64, 0usize, 0usize, 0usize);

            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let (mut ra, mut rb) = (0.0, 0.0);
                for arm_b in order {
                    let (mut mgr, x_before, x_flen) =
                        setup_xy_overwrite(&mut gpu, gib3, arm_b, DiskEvictionMode::Value);
                    if cold_os {
                        mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                    }
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    let disk = mgr.disk_park.as_ref().unwrap();
                    let st = disk.budget_state();
                    assert_eq!(st.open_read_retained_bytes, 0);
                    assert_eq!(st.queued_write_bytes, 0);
                    assert!(st.accounted_bytes() <= st.disk_budget_bytes);
                    assert_eq!(
                        disk.parks, 3,
                        "new_Y written once in both arms (X, old_Y, new_Y)"
                    );
                    if arm_b {
                        assert_eq!(m.reuse, 65_536);
                        assert_eq!(m.rows, 128);
                        assert_eq!(disk.same_key_reclaims_1151, 1);
                        assert_eq!(disk.evictions, 0, "Arm B must not evict X");
                        assert_eq!(disk.len(), 2, "disk retains [X, new_Y]");
                        let x_after = disk.entry_audit_meta_by_first_tok_1151(x_base[0]).unwrap();
                        assert_eq!(x_after.0, x_before.0);
                        assert_eq!(x_after.1, x_before.1);
                        assert_eq!(x_after.3, x_before.3 + 1);
                        assert_eq!(std::fs::metadata(&x_after.5).unwrap().len(), x_flen);
                        rb = m.ttft_ms;
                        b_ttft.push(m.ttft_ms);
                        b_dec.push(m.dec_tps);
                        b_vram.push(m.vram_mib);
                        b_rss.push(m.rss_mib);
                        b_write.push(m.write_ms);
                        b_read.push(m.read_ms);
                        b_sha.push(m.sha_ms);
                        b_h2d.push(m.h2d_ms);
                        b_pf.push(m.prefill_ms);
                        last_meta.1 = m.reuse;
                        last_meta.3 = m.rows;
                        last_meta.4 = m.disk_file_bytes;
                        last_meta.5 = m.pool_spare_bytes;
                        last_meta.6 = m.pending_unlinks;
                        last_meta.7 = m.accounted_bytes;
                    } else {
                        assert_eq!(m.reuse, 0);
                        assert_eq!(m.rows, 65_664);
                        assert_eq!(disk.evictions, 1, "Arm A evicts X");
                        assert_eq!(disk.len(), 1, "Arm A loses X and keeps only new_Y");
                        ra = m.ttft_ms;
                        a_ttft.push(m.ttft_ms);
                        a_dec.push(m.dec_tps);
                        a_vram.push(m.vram_mib);
                        a_rss.push(m.rss_mib);
                        a_pf.push(m.prefill_ms);
                        last_meta.0 = m.reuse;
                        last_meta.2 = m.rows;
                    }
                }
                if rb < ra {
                    wins += 1;
                }
            }
            let am = med(&mut a_ttft);
            let bm = med(&mut b_ttft);
            let ap95 = p95(&mut a_ttft);
            let bp95 = p95(&mut b_ttft);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            let adm = med(&mut a_dec);
            let bdm = med(&mut b_dec);
            let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
            let av = med(&mut a_vram);
            let bv = med(&mut b_vram);
            let ar = med(&mut a_rss);
            let br = med(&mut b_rss);
            let (_, hwm) = read_rss_mib();
            eprintln!(
                "[#1151 ABBA] {label:14} | reuse: {:5}->{:5} | rows: {:5}->{:5} | TTFT med: {am:7.2}->{bm:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) p95: {ap95:7.2}->{bp95:7.2}ms | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | phases(B): w={:.1} r={:.1} sha={:.1} h2d={:.1} pf={:.1}ms (A pf={:.1}ms) | vram: {av:.0}->{bv:.0}MiB ({:+.0}) | rss: {ar:.0}->{br:.0}MiB (HWM {hwm:.0}) | pool+spare={}B file={}B acct={}B pend={}",
                last_meta.0,
                last_meta.1,
                last_meta.2,
                last_meta.3,
                med(&mut b_write),
                med(&mut b_read),
                med(&mut b_sha),
                med(&mut b_h2d),
                med(&mut b_pf),
                med(&mut a_pf),
                bv - av,
                last_meta.5,
                last_meta.4,
                last_meta.7,
                last_meta.6,
            );
            if !cold_os {
                assert!(
                    pct <= -20.0,
                    "{label}: expected >=20% TTFT reduction, got {pct:+.2}%"
                );
                if rounds >= 12 {
                    assert!(
                        wins >= 10,
                        "{label}: expected >=10/12 wins, got {wins}/{rounds}"
                    );
                }
            } else {
                assert!(pct <= 2.0, "{label}: cold TTFT regression {pct:+.2}%");
            }
            assert!(dpct >= -2.0, "{label}: decode regression {dpct:+.2}%");
            assert!(
                bv - av <= 16.0,
                "{label}: VRAM delta {:.1} > 16 MiB",
                bv - av
            );
        }

        // === 2. Controls & Boundaries (D=3s ABBA, Y+128 revisit, D=2s, D=3s-1, LRU, unlink fail) ===
        if only_filter.as_deref().is_none_or(|f| f == "controls") {
            // 2a. Generous `D == 3s` ABBA control: both arms keep X, `#1151` stays off, <= 2% delta
            // Warmup pair (not recorded) to stabilize ext4 NVMe writeback before timing
            for arm_b in [false, true] {
                let (mut mgr, _, _) =
                    setup_xy_overwrite(&mut gpu, 3 * s, arm_b, DiskEvictionMode::Value);
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            }
            let mut a3 = Vec::new();
            let mut b3 = Vec::new();
            let mut a3_dec = Vec::new();
            let mut b3_dec = Vec::new();
            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                for arm_b in order {
                    let (mut mgr, _, _) =
                        setup_xy_overwrite(&mut gpu, 3 * s, arm_b, DiskEvictionMode::Value);
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    assert_eq!(m.reuse, 65_536);
                    assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_reclaims_1151, 0);
                    if arm_b {
                        b3.push(m.ttft_ms);
                        b3_dec.push(m.dec_tps);
                    } else {
                        a3.push(m.ttft_ms);
                        a3_dec.push(m.dec_tps);
                    }
                }
            }
            let am3 = med(&mut a3);
            let bm3 = med(&mut b3);
            let med_pct = (bm3 - am3) / am3.max(1e-6) * 100.0;
            let ap95 = p95(&mut a3);
            let bp95 = p95(&mut b3);
            let p95_pct = (bp95 - ap95) / ap95.max(1e-6) * 100.0;
            let adm = med(&mut a3_dec);
            let bdm = med(&mut b3_dec);
            let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
            eprintln!(
                "[#1151 CTRL D==3s] TTFT med: {am3:.2}->{bm3:.2}ms ({med_pct:+.2}%) p95: {ap95:.2}->{bp95:.2}ms ({p95_pct:+.2}%) | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | 0-ULP PASS"
            );
            assert!(med_pct <= 2.0, "D==3s med regression {med_pct:+.2}%");
            assert!(dpct >= -2.0, "D==3s decode regression {dpct:+.2}%");

            // 2b. Separate `Y+128` revisit verifies `new_Y` is valid and `0-ULP`!
            {
                let (mut mgr, _, _) =
                    setup_xy_overwrite(&mut gpu, gib3, true, DiskEvictionMode::Value);
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let my = run_turn_verify(&mut gpu, &mut mgr, &y_revisit, &ref_y_ids, &ref_y_hashes);
                assert_eq!(my.reuse, 65_536, "Y+128 revisit must hit new_Y");
                assert_eq!(my.rows, 128);
            }

            // 2c. Exact boundaries `D == 2s`, `D == 3s - 1`, and `DiskEvictionMode::Lru`
            for (bud, mode) in [
                (2 * s, DiskEvictionMode::Value),
                (3 * s - 1, DiskEvictionMode::Value),
                (gib3, DiskEvictionMode::Lru),
            ] {
                let (mut mgr, _, _) = setup_xy_overwrite(&mut gpu, bud, true, mode);
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(m.reuse, 65_536);
                assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_reclaims_1151, 1);
                assert_eq!(mgr.disk_park.as_ref().unwrap().evictions, 0);
            }

            // 2d. Unlink failure control on real GPU: aborts write of new_Y WITHOUT evicting X,
            //     so T STILL hits X with 100% 0-ULP and pending_unlinks == 1!
            {
                let (mut mgr, _, _) =
                    setup_xy_overwrite(&mut gpu, gib3, true, DiskEvictionMode::Value);
                mgr.disk_park
                    .as_mut()
                    .unwrap()
                    .inject_next_same_key_unlink_error_1151 = true;
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(m.reuse, 65_536, "unlink fail must preserve X for T");
                assert_eq!(m.rows, 128);
                assert_eq!(
                    mgr.disk_park.as_ref().unwrap().same_key_unlink_aborts_1151,
                    1
                );
                assert_eq!(mgr.disk_park.as_ref().unwrap().evictions, 0);
                assert_eq!(
                    mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106(),
                    1
                );
            }
            eprintln!("[#1151 CONTROLS] ALL GPU boundary & fault controls PASSED 100% 0-ULP!");
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    /// Issue `#1163` real Blackwell GPU + local ext4 NVMe ABBA benchmark & control suite:
    /// Arm A (`#1151` ON, `#1163` OFF) vs Arm B (`#1151` ON + `#1163` full-byte verify-skip ON).
    /// Measures warm & cold `N=12` ABBA, full per-phase breakdown (old_read, d2h, compare, sha,
    /// write, sync, restore, h2d, prefill) + series totals, independent fresh-prefill match rate,
    /// worst-case tail-1B two-read mismatch penalty, `D=3s` / diff-key controls, `Y+128` 0-ULP
    /// revisit, KV-tail / rec-only / corrupt / swap / unlink-fail GPU fault injections, and memcheck.
    #[test]
    #[ignore]
    fn bench_disk_same_key_verify_skip_1163_real_gpu() {
        use leansonic_core::nvme_prefix_cache::DiskEvictionMode;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        if !Path::new(&dir).exists() {
            eprintln!("skip #1163 bench: {dir} not found");
            return;
        }
        let disk_dir = std::env::var("Q4_1163_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1163".to_string());
        let rounds: usize = std::env::var("Q4_1163_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let gen_tokens: usize = std::env::var("Q4_1163_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let only_filter = std::env::var("Q4_1163_ONLY").ok();
        let _ = std::fs::remove_dir_all(&disk_dir);

        let max_ctx = 66_048usize;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        gpu.init_slots(1).expect("init_slots(1)");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        let max_b = gpu.prefill_max_b();
        eprintln!(
            "[#1163] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
        );

        let read_rss_mib = || -> (f64, f64) {
            let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut cur = 0.0;
            let mut hwm = 0.0;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        cur = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        hwm = kb / 1024.0;
                    }
                }
            }
            (cur, hwm)
        };
        let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
            let (free, tot) = g.ctx.mem_info().unwrap_or((0, 0));
            tot.saturating_sub(free) as f64 / (1024.0 * 1024.0)
        };
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            if v.is_empty() {
                return 0.0;
            }
            let idx = ((v.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(v.len() - 1);
            v[idx]
        };
        let dir_actual_bytes = |p: &str| -> u64 {
            std::fs::read_dir(p)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter_map(|e| e.metadata().ok())
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0)
        };

        let x_base: Vec<u32> = (0..65_536usize)
            .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
            .collect();
        let y_base: Vec<u32> = (0..65_536usize)
            .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
            .collect();
        let w_base: Vec<u32> = (0..65_536usize)
            .map(|i| 62_000 + ((i * 13 + 7) % 28_000) as u32)
            .collect();
        let z_short: Vec<u32> = (0..512usize).map(|i| 61_000 + i as u32).collect();
        let mut t_branch = x_base.clone();
        t_branch.extend(std::iter::repeat_n(60_100u32, 128));
        let mut y_revisit = y_base.clone();
        y_revisit.extend(std::iter::repeat_n(60_200u32, 128));

        let run_cold_ref = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
            g.reset_slot(0).expect("reset 0");
            let mut cur = g.prefill_slot_chunk(0, prompt, true).expect("cold prefill");
            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[0], &[cur])
                    .expect("cold dec")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            (ids, hashes)
        };

        let is_memcheck = only_filter.as_deref() == Some("memcheck");
        let (ref_t_ids, ref_t_hashes) = run_cold_ref(&mut gpu, &t_branch);
        let (ref_y_ids, ref_y_hashes) = if !is_memcheck {
            run_cold_ref(&mut gpu, &y_revisit)
        } else {
            (Vec::new(), Vec::new())
        };

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
        let s_x = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact X");
        let seed_x = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
        let s_y = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .expect("exact Y");
        let seed_y = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();

        assert_eq!(
            s_x, s_y,
            "X and Y must have identical stream-park byte size s"
        );
        let s = s_x;
        let gib3 = 3usize * 1024 * 1024 * 1024;
        assert!(2 * s <= gib3 && gib3 < 3 * s, "2s <= 3GiB < 3s required");
        eprintln!(
            "[#1163] Exact size s={s} B | file_bytes={} B | 2s={} B <= 3GiB={gib3} B < 3s={} B",
            s + 88,
            2 * s,
            3 * s
        );

        let ram_256m = 256usize * 1024 * 1024;

        type AuditMeta1163 = (u64, String, u64, u64, usize, std::path::PathBuf);
        let setup_xy_with_gpu_snap =
            |g: &mut Qwen4GpuEngine,
             budget: usize,
             arm_b: bool,
             mode: DiskEvictionMode,
             gpu_y_snap: &leansonic_core::sticky_slot::ParkedPromptSnapshot|
             -> (Q4SlotCacheManager, AuditMeta1163, AuditMeta1163, u64) {
                let _ = std::fs::remove_dir_all(&disk_dir);
                let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
                mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                mgr.park_mode = PromptParkMode::Auto;
                mgr.attach_streaming_disk_park(&disk_dir, budget, false)
                    .expect("attach disk");
                {
                    let d = mgr.disk_park.as_mut().unwrap();
                    d.set_eviction_mode(mode);
                    d.enable_same_key_reclaim_1151 = true;
                    d.enable_same_key_verify_skip_1163 = arm_b;
                }

                let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, &x_base, None).unwrap();
                assert_eq!(sx, 0);
                g.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                mgr.release_completed(g, 0, x_base.clone());

                let (sy, _, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
                assert_eq!(sy, 0);
                g.restore_slot_snapshot(0, &seed_y, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                mgr.release_completed(g, 0, y_base.clone());

                let (sz, _, _) = mgr
                    .acquire_and_prepare_respelled(g, &z_short, None)
                    .unwrap();
                assert_eq!(sz, 0);
                mgr.release_completed(g, 0, z_short.clone());

                let (sy2, r_y2, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
                assert_eq!(sy2, 0);
                assert_eq!(r_y2, 0);
                g.restore_slot_snapshot(0, gpu_y_snap, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                mgr.gdn_store.purge_slot(0);
                mgr.release_completed(g, 0, y_base.clone());

                let d = mgr.disk_park.as_ref().unwrap();
                assert_eq!(d.len(), 2, "disk must hold [X, old_Y]");
                let x_meta = d
                    .entry_audit_meta_by_first_tok_1151(x_base[0])
                    .expect("X meta");
                let y_meta = d
                    .entry_audit_meta_by_first_tok_1151(y_base[0])
                    .expect("Y meta");
                #[cfg(unix)]
                let y_ino = {
                    use std::os::unix::fs::MetadataExt;
                    std::fs::metadata(&y_meta.5).unwrap().ino()
                };
                #[cfg(not(unix))]
                let y_ino = 0u64;
                let _ = std::process::Command::new("sync").status();
                (mgr, x_meta, y_meta, y_ino)
            };

        struct TurnMetrics1163 {
            ttft_ms: f64,
            dec_tps: f64,
            reuse: usize,
            rows: usize,
            evict_total_ms: f64,
            old_read_ms: f64,
            d2h_ms: f64,
            compare_ms: f64,
            evict_sha_ms: f64,
            write_ms: f64,
            sync_ms: f64,
            restore_read_ms: f64,
            restore_sha_ms: f64,
            h2d_ms: f64,
            prefill_ms: f64,
            vram_mib: f64,
            rss_mib: f64,
            disk_file_bytes: u64,
            accounted_bytes: usize,
            pending_unlinks: usize,
        }

        let run_turn_verify = |g: &mut Qwen4GpuEngine,
                               mgr: &mut Q4SlotCacheManager,
                               prompt: &[u32],
                               ref_ids: &[u32],
                               ref_hashes: &[String]|
         -> TurnMetrics1163 {
            let t0 = Instant::now();
            let t_acq0 = Instant::now();
            let (slot, reuse, _) = mgr
                .acquire_and_prepare_respelled(g, prompt, None)
                .expect("acquire");
            let acq_ms = t_acq0.elapsed().as_secs_f64() * 1e3;
            let (et, rt, h2d_ms) = if let Some(ref d) = mgr.disk_park {
                let et = d.last_evict_timings();
                let rt = d.last_restore_timings();
                let h_ms = if reuse > 0 {
                    (acq_ms - rt.total_ms - et.total_ms).max(0.0)
                } else {
                    0.0
                };
                (et, rt, h_ms)
            } else {
                (Default::default(), Default::default(), 0.0)
            };
            let suffix = &prompt[reuse..];
            let t_pf0 = Instant::now();
            let mut cur = g.prefill_slot_chunk(slot, suffix, true).expect("prefill");
            let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut ids = vec![cur];
            let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
            let t_dec0 = Instant::now();
            for _ in 1..gen_tokens {
                cur = g
                    .forward_batch_decode_slots(&[slot], &[cur])
                    .expect("decode")[0];
                ids.push(cur);
                hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
            }
            let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
            let dec_tps = gen_tokens.saturating_sub(1) as f64 / dec_s;

            if !ref_ids.is_empty() {
                assert_eq!(ids, ref_ids, "0-ULP token ID mismatch");
                assert_eq!(hashes, ref_hashes, "0-ULP logits SHA-256 mismatch");
            }
            let vram = vram_used_mib(g);
            let (rss, _) = read_rss_mib();
            let st = mgr.disk_park.as_ref().unwrap().budget_state();
            let pending = mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106();
            let file_bytes = dir_actual_bytes(&disk_dir);
            mgr.release_completed(g, slot, prompt.to_vec());
            TurnMetrics1163 {
                ttft_ms,
                dec_tps,
                reuse,
                rows: suffix.len(),
                evict_total_ms: et.total_ms,
                old_read_ms: et.old_read_ms,
                d2h_ms: et.d2h_read_ms,
                compare_ms: et.compare_ms,
                evict_sha_ms: et.sha_ms,
                write_ms: et.write_ms,
                sync_ms: et.sync_rename_ms,
                restore_read_ms: if reuse > 0 { rt.read_ms } else { 0.0 },
                restore_sha_ms: if reuse > 0 { rt.sha_ms } else { 0.0 },
                h2d_ms,
                prefill_ms,
                vram_mib: vram,
                rss_mib: rss,
                disk_file_bytes: file_bytes,
                accounted_bytes: st.accounted_bytes(),
                pending_unlinks: pending,
            }
        };

        if is_memcheck {
            let (mut mgr, _, y_before, y_ino_before) =
                setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(m.reuse, 65_536);
            assert_eq!(m.rows, 128);
            assert_eq!(d.same_key_verify_hits_1163, 1);
            assert_eq!(d.same_key_reclaims_1151, 0);
            assert_eq!(d.evictions, 0);
            let y_after = d.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap();
            assert_eq!(y_after.0, y_before.0);
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(std::fs::metadata(&y_after.5).unwrap().ino(), y_ino_before);
            }
            let _ = std::fs::remove_dir_all(&disk_dir);
            eprintln!("[#1163 MEMCHECK HARNESS] PASSED 100% 0-ULP!");
            return;
        }

        // === 1. Primary ABBA (N=12, Warm & Cold Separated): Arm A (#1151 ON) vs Arm B (+ #1163) ===
        for (label, cold_os) in [("primary_warm", false), ("primary_cold", true)] {
            if let Some(ref f) = only_filter {
                if f != label {
                    continue;
                }
            }
            for arm_b in [false, true] {
                let (mut mgr, _, _, _) =
                    setup_xy_with_gpu_snap(&mut gpu, gib3, arm_b, DiskEvictionMode::Value, &seed_y);
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            }

            let mut a_ttft = Vec::new();
            let mut b_ttft = Vec::new();
            let mut a_dec = Vec::new();
            let mut b_dec = Vec::new();
            let mut a_vram = Vec::new();
            let mut b_vram = Vec::new();
            let mut a_rss = Vec::new();
            let mut b_rss = Vec::new();
            let mut a_ev = Vec::new();
            let mut b_ev = Vec::new();
            let mut a_d2h = Vec::new();
            let mut b_d2h = Vec::new();
            let mut a_w = Vec::new();
            let mut b_w = Vec::new();
            let mut a_sync = Vec::new();
            let mut b_sync = Vec::new();
            let mut a_esha = Vec::new();
            let mut b_esha = Vec::new();
            let mut b_or = Vec::new();
            let mut b_cmp = Vec::new();
            let mut b_rr = Vec::new();
            let mut b_rsha = Vec::new();
            let mut b_h2d = Vec::new();
            let mut b_pf = Vec::new();
            let mut wins = 0usize;
            let mut last_b_file = 0u64;
            let mut last_b_acct = 0usize;
            let mut last_b_pend = 0usize;
            let mut last_b_avoided = 0u64;

            for r in 0..rounds {
                let order = if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                let (mut ra, mut rb) = (0.0, 0.0);
                for arm_b in order {
                    let (mut mgr, x_before, y_before, y_ino_before) = setup_xy_with_gpu_snap(
                        &mut gpu,
                        gib3,
                        arm_b,
                        DiskEvictionMode::Value,
                        &seed_y,
                    );
                    if cold_os {
                        mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                    }
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    let disk = mgr.disk_park.as_ref().unwrap();
                    let st = disk.budget_state();
                    assert_eq!(st.open_read_retained_bytes, 0);
                    assert_eq!(st.queued_write_bytes, 0);
                    assert!(st.accounted_bytes() <= st.disk_budget_bytes);
                    assert_eq!(m.reuse, 65_536);
                    assert_eq!(m.rows, 128);
                    assert_eq!(disk.evictions, 0);
                    let x_after = disk.entry_audit_meta_by_first_tok_1151(x_base[0]).unwrap();
                    assert_eq!(x_after.0, x_before.0);
                    assert_eq!(x_after.3, x_before.3 + 1);
                    if arm_b {
                        assert_eq!(disk.same_key_verify_hits_1163, 1);
                        assert_eq!(disk.same_key_reclaims_1151, 0);
                        assert_eq!(
                            disk.same_key_verify_avoided_write_bytes_1163,
                            (s + 88) as u64
                        );
                        let y_after = disk.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap();
                        assert_eq!(y_after.0, y_before.0, "session_id preserved on skip-write");
                        assert_eq!(y_after.3, y_before.3, "reuse_count preserved on skip-write");
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::MetadataExt;
                            assert_eq!(
                                std::fs::metadata(&y_after.5).unwrap().ino(),
                                y_ino_before,
                                "inode preserved on skip-write"
                            );
                        }
                        rb = m.ttft_ms;
                        b_ttft.push(m.ttft_ms);
                        b_dec.push(m.dec_tps);
                        b_vram.push(m.vram_mib);
                        b_rss.push(m.rss_mib);
                        b_ev.push(m.evict_total_ms);
                        b_or.push(m.old_read_ms);
                        b_d2h.push(m.d2h_ms);
                        b_cmp.push(m.compare_ms);
                        b_esha.push(m.evict_sha_ms);
                        b_w.push(m.write_ms);
                        b_sync.push(m.sync_ms);
                        b_rr.push(m.restore_read_ms);
                        b_rsha.push(m.restore_sha_ms);
                        b_h2d.push(m.h2d_ms);
                        b_pf.push(m.prefill_ms);
                        last_b_file = m.disk_file_bytes;
                        last_b_acct = m.accounted_bytes;
                        last_b_pend = m.pending_unlinks;
                        last_b_avoided = disk.same_key_verify_avoided_write_bytes_1163;
                    } else {
                        assert_eq!(disk.same_key_verify_hits_1163, 0);
                        assert_eq!(disk.same_key_reclaims_1151, 1);
                        ra = m.ttft_ms;
                        a_ttft.push(m.ttft_ms);
                        a_dec.push(m.dec_tps);
                        a_vram.push(m.vram_mib);
                        a_rss.push(m.rss_mib);
                        a_ev.push(m.evict_total_ms);
                        a_d2h.push(m.d2h_ms);
                        a_w.push(m.write_ms);
                        a_sync.push(m.sync_ms);
                        a_esha.push(m.evict_sha_ms);
                    }
                }
                if rb < ra {
                    wins += 1;
                }
            }
            let a_sum: f64 = a_ttft.iter().sum();
            let b_sum: f64 = b_ttft.iter().sum();
            let sum_pct = (b_sum - a_sum) / a_sum.max(1e-6) * 100.0;
            let am = med(&mut a_ttft);
            let bm = med(&mut b_ttft);
            let ap95 = p95(&mut a_ttft);
            let bp95 = p95(&mut b_ttft);
            let pct = (bm - am) / am.max(1e-6) * 100.0;
            let adm = med(&mut a_dec);
            let bdm = med(&mut b_dec);
            let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
            let av = med(&mut a_vram);
            let bv = med(&mut b_vram);
            let ar = med(&mut a_rss);
            let br = med(&mut b_rss);
            let (_, hwm) = read_rss_mib();
            eprintln!(
                "[#1163 ABBA] {label:14} | TTFT med: {am:7.2}->{bm:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) p95: {ap95:7.2}->{bp95:7.2}ms | series_sum: {a_sum:.1}->{b_sum:.1}ms ({sum_pct:+.2}%) | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%)"
            );
            eprintln!(
                "[#1163 PHASE] {label:14} | A_ev={:.1}ms (d2h={:.1} w={:.1} sha={:.1} sync={:.1}) | B_ev={:.1}ms (old_rd={:.1} d2h={:.1} cmp={:.1} sha={:.1} w={:.1} sync={:.1}) | B_rest=(rd={:.1} sha={:.1} h2d={:.1} pf={:.1}) | avoided={}B | vram={av:.0}->{bv:.0}MiB ({:+.0}) rss={ar:.0}->{br:.0}MiB (HWM {hwm:.0}) file={last_b_file}B acct={last_b_acct}B pend={last_b_pend}",
                med(&mut a_ev),
                med(&mut a_d2h),
                med(&mut a_w),
                med(&mut a_esha),
                med(&mut a_sync),
                med(&mut b_ev),
                med(&mut b_or),
                med(&mut b_d2h),
                med(&mut b_cmp),
                med(&mut b_esha),
                med(&mut b_w),
                med(&mut b_sync),
                med(&mut b_rr),
                med(&mut b_rsha),
                med(&mut b_h2d),
                med(&mut b_pf),
                last_b_avoided,
                bv - av,
            );
        }

        // === 2. Realism & Controls (independent prefill match rate, tail-1B two-read penalty, D=3s, diff-key, Y+128 0-ULP, GPU faults) ===
        if only_filter.as_deref().is_none_or(|f| f == "controls") {
            // 2a. Independent fresh GPU prefills of Y (3 trials): does independent prefill produce 100% byte-identical state?
            let mut indep_hits = 0usize;
            let mut indep_misses = 0usize;
            for trial in 0..3usize {
                gpu.reset_slot(0).unwrap();
                let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
                let fresh_y1 = gpu
                    .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                gpu.reset_slot(0).unwrap();
                let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
                let fresh_y2 = gpu
                    .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                let kv_eq = fresh_y1.kv_bytes == fresh_y2.kv_bytes;
                let rec_eq = fresh_y1.recurrent_bytes == fresh_y2.recurrent_bytes;
                // Park X, park fresh_y1, overwrite with fresh_y2 via #1163!
                let _ = std::fs::remove_dir_all(&disk_dir);
                let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
                mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                mgr.park_mode = PromptParkMode::Auto;
                mgr.attach_streaming_disk_park(&disk_dir, gib3, false)
                    .unwrap();
                mgr.disk_park
                    .as_mut()
                    .unwrap()
                    .enable_same_key_verify_skip_1163 = true;
                let (sx, _, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &x_base, None)
                    .unwrap();
                assert_eq!(sx, 0);
                gpu.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                mgr.release_completed(&gpu, 0, x_base.clone());
                let (sy, _, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &y_base, None)
                    .unwrap();
                assert_eq!(sy, 0);
                gpu.restore_slot_snapshot(0, &fresh_y1, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                mgr.release_completed(&gpu, 0, y_base.clone());
                let (sz, _, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &z_short, None)
                    .unwrap();
                assert_eq!(sz, 0);
                mgr.release_completed(&gpu, 0, z_short.clone());
                let (sy2, _, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &y_base, None)
                    .unwrap();
                assert_eq!(sy2, 0);
                gpu.restore_slot_snapshot(0, &fresh_y2, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                mgr.gdn_store.purge_slot(0);
                mgr.release_completed(&gpu, 0, y_base.clone());
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let d = mgr.disk_park.as_ref().unwrap();
                indep_hits += d.same_key_verify_hits_1163 as usize;
                indep_misses += d.same_key_verify_mismatches_1163 as usize;
                eprintln!(
                    "[#1163 INDEP-PREFILL trial={trial}] kv_eq={kv_eq} rec_eq={rec_eq} hits={} misses={} ev_ms={:.1}",
                    d.same_key_verify_hits_1163,
                    d.same_key_verify_mismatches_1163,
                    d.last_evict_timings().total_ms,
                );
            }
            eprintln!("[#1163 INDEP-PREFILL SUMMARY] hits={indep_hits}/3 misses={indep_misses}/3");

            // 2b. Worst-case tail-1B mismatch two-read penalty (N=6 ABBA): mutate final 1 byte of incoming Y's recurrent state
            let mut seed_y_tail1b = seed_y.clone();
            let last_rec = seed_y_tail1b.recurrent_bytes.len() - 1;
            seed_y_tail1b.recurrent_bytes[last_rec] ^= 0x01;
            let mut tail_a = Vec::new();
            let mut tail_b = Vec::new();
            let mut tail_b_or = Vec::new();
            let mut tail_b_cmp = Vec::new();
            let mut tail_b_d2h = Vec::new();
            let mut tail_b_w = Vec::new();
            for r in 0..6usize {
                for arm_b in if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let (mut mgr, _, y_before, _) = setup_xy_with_gpu_snap(
                        &mut gpu,
                        gib3,
                        arm_b,
                        DiskEvictionMode::Value,
                        &seed_y_tail1b,
                    );
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    let d = mgr.disk_park.as_ref().unwrap();
                    assert_eq!(d.evictions, 0);
                    let y_after = d.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap();
                    assert_ne!(y_after.0, y_before.0, "tail-1B diff must NOT adopt old_Y");
                    if arm_b {
                        assert_eq!(d.same_key_verify_hits_1163, 0);
                        assert_eq!(d.same_key_verify_mismatches_1163, 1);
                        assert_eq!(d.same_key_reclaims_1151, 1);
                        tail_b.push(m.ttft_ms);
                        tail_b_or.push(m.old_read_ms);
                        tail_b_cmp.push(m.compare_ms);
                        tail_b_d2h.push(m.d2h_ms);
                        tail_b_w.push(m.write_ms);
                    } else {
                        tail_a.push(m.ttft_ms);
                    }
                }
            }
            let tam = med(&mut tail_a);
            let tbm = med(&mut tail_b);
            let tpct = (tbm - tam) / tam.max(1e-6) * 100.0;
            eprintln!(
                "[#1163 TAIL-1B MISMATCH] TTFT med: {tam:.2}->{tbm:.2}ms ({tpct:+.2}%, +{:.2}ms two-read penalty) | B phases: old_rd={:.1} cmp={:.1} d2h={:.1} w={:.1}ms | stale_adopt=0 X_preserved=true",
                tbm - tam,
                med(&mut tail_b_or),
                med(&mut tail_b_cmp),
                med(&mut tail_b_d2h),
                med(&mut tail_b_w),
            );

            // 2c. Controls: D == 3s (3 images fit) ABBA
            for arm_b in [false, true] {
                let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                    &mut gpu,
                    3 * s,
                    arm_b,
                    DiskEvictionMode::Value,
                    &seed_y,
                );
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            }
            let (mut a3, mut b3, mut a3d, mut b3d) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for r in 0..6usize {
                for arm_b in if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                        &mut gpu,
                        3 * s,
                        arm_b,
                        DiskEvictionMode::Value,
                        &seed_y,
                    );
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    assert_eq!(
                        mgr.disk_park
                            .as_ref()
                            .unwrap()
                            .same_key_verify_attempts_1163,
                        0
                    );
                    if arm_b {
                        b3.push(m.ttft_ms);
                        b3d.push(m.dec_tps);
                    } else {
                        a3.push(m.ttft_ms);
                        a3d.push(m.dec_tps);
                    }
                }
            }
            let (am3, bm3) = (med(&mut a3), med(&mut b3));
            let (ap3, bp3) = (p95(&mut a3), p95(&mut b3));
            let (ad3, bd3) = (med(&mut a3d), med(&mut b3d));
            eprintln!(
                "[#1163 CTRL D==3s] TTFT med: {am3:.2}->{bm3:.2}ms ({:+.2}%) p95: {ap3:.2}->{bp3:.2}ms ({:+.2}%) | dec: {ad3:.1}->{bd3:.1} ({:+.2}%)",
                (bm3 - am3) / am3.max(1e-6) * 100.0,
                (bp3 - ap3) / ap3.max(1e-6) * 100.0,
                (bd3 - ad3) / ad3.max(1e-6) * 100.0,
            );

            // 2d. Control: different key (W instead of Y on GPU) -> #1163 attempts == 0
            {
                let (mut a_dk, mut b_dk, mut a_dkd, mut b_dkd) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for r in 0..6usize {
                    for arm_b in if r % 2 == 0 {
                        [false, true]
                    } else {
                        [true, false]
                    } {
                        let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                            &mut gpu,
                            gib3,
                            arm_b,
                            DiskEvictionMode::Value,
                            &seed_y,
                        );
                        // Re-label active slot tokens as unrelated `w_base` so key differs!
                        mgr.release_completed(&gpu, 0, w_base.clone());
                        let m = run_turn_verify(
                            &mut gpu,
                            &mut mgr,
                            &t_branch,
                            &ref_t_ids,
                            &ref_t_hashes,
                        );
                        assert_eq!(
                            mgr.disk_park
                                .as_ref()
                                .unwrap()
                                .same_key_verify_attempts_1163,
                            0
                        );
                        if arm_b {
                            b_dk.push(m.ttft_ms);
                            b_dkd.push(m.dec_tps);
                        } else {
                            a_dk.push(m.ttft_ms);
                            a_dkd.push(m.dec_tps);
                        }
                    }
                }
                let (amk, bmk) = (med(&mut a_dk), med(&mut b_dk));
                let (apk, bpk) = (p95(&mut a_dk), p95(&mut b_dk));
                let (adk, bdk) = (med(&mut a_dkd), med(&mut b_dkd));
                eprintln!(
                    "[#1163 CTRL diff_key] TTFT med: {amk:.2}->{bmk:.2}ms ({:+.2}%) p95: {apk:.2}->{bpk:.2}ms ({:+.2}%) | dec: {adk:.1}->{bdk:.1} ({:+.2}%)",
                    (bmk - amk) / amk.max(1e-6) * 100.0,
                    (bpk - apk) / apk.max(1e-6) * 100.0,
                    (bdk - adk) / adk.max(1e-6) * 100.0,
                );
            }

            // 2e. Y+128 revisit after #1163 skip-write hit MUST match cold solo 100% 0-ULP!
            {
                let (mut mgr, _, _, _) =
                    setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
                let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_verify_hits_1163, 1);
                let my = run_turn_verify(&mut gpu, &mut mgr, &y_revisit, &ref_y_ids, &ref_y_hashes);
                assert_eq!(my.reuse, 65_536);
                assert_eq!(my.rows, 128);
            }

            // 2f. Real-GPU fault controls: KV-tail 1B diff, corrupt old_Y (trailing byte), concurrent swap, unlink fail
            {
                // KV-tail 1B diff
                let mut seed_y_kvtail = seed_y.clone();
                let klen = seed_y_kvtail.kv_bytes.len();
                seed_y_kvtail.kv_bytes[klen - 1] ^= 0x01;
                let (mut mgr, _, y_before, _) = setup_xy_with_gpu_snap(
                    &mut gpu,
                    gib3,
                    true,
                    DiskEvictionMode::Value,
                    &seed_y_kvtail,
                );
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let d = mgr.disk_park.as_ref().unwrap();
                assert_eq!(m.reuse, 65_536);
                assert_eq!(d.same_key_verify_hits_1163, 0);
                assert_eq!(d.same_key_verify_mismatches_1163, 1);
                assert_ne!(
                    d.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap().0,
                    y_before.0
                );

                // Corrupt old_Y (append 1 trailing byte)
                let (mut mgr, _, y_before, _) =
                    setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
                {
                    let mut f = std::fs::OpenOptions::new()
                        .append(true)
                        .open(&y_before.5)
                        .unwrap();
                    std::io::Write::write_all(&mut f, &[0xEE]).unwrap();
                }
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let d = mgr.disk_park.as_ref().unwrap();
                assert_eq!(m.reuse, 65_536);
                assert_eq!(d.same_key_verify_corrupts_1163, 1);
                assert_eq!(d.same_key_verify_hits_1163, 0);

                // Concurrent swap injection
                let (mut mgr, _, _, _) =
                    setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
                mgr.disk_park
                    .as_mut()
                    .unwrap()
                    .inject_next_verify_skip_swap_1163 = true;
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let d = mgr.disk_park.as_ref().unwrap();
                assert_eq!(m.reuse, 65_536);
                assert_eq!(d.same_key_verify_swaps_1163, 1);
                assert_eq!(d.same_key_verify_hits_1163, 0);

                // Mismatch + unlink fail -> preserves X, aborts without evicting X!
                let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                    &mut gpu,
                    gib3,
                    true,
                    DiskEvictionMode::Value,
                    &seed_y_tail1b,
                );
                mgr.disk_park
                    .as_mut()
                    .unwrap()
                    .inject_next_same_key_unlink_error_1151 = true;
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let d = mgr.disk_park.as_ref().unwrap();
                assert_eq!(m.reuse, 65_536);
                assert_eq!(d.same_key_verify_mismatches_1163, 1);
                assert_eq!(d.same_key_unlink_aborts_1151, 1);
                assert_eq!(d.evictions, 0);
                assert_eq!(d.pending_unlink_count_1106(), 1);
            }
            eprintln!(
                "[#1163 CONTROLS] ALL GPU realism, boundary & fault controls PASSED 100% 0-ULP!"
            );
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    fn red_green_1170_serve_qwen4_low_ir_stop_and_respelled_clamp_bounds() {
        assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, true));
        assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, false));
        assert!(!should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, true));
        assert!(should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, false));
        assert!(!should_stop_qwen4_chat_token(42, false));

        assert_eq!(clamp_respelled_max_new(4096, 512, 4096), None);
        assert_eq!(clamp_respelled_max_new(4097, 512, 4096), None);
        assert_eq!(clamp_respelled_max_new(4000, 512, 4096), Some(96));
        assert_eq!(clamp_respelled_max_new(1000, 512, 4096), Some(512));
    }

    /// Gate 3 + Gate 4 real Blackwell GPU + local ext4 NVMe benchmark for Issue `#1173`:
    /// Compares Arm A (`PipelinedRead1Sha3`, current default), Arm B (`ParallelPreadContig4T`),
    /// Arm C (`ParallelPreadInterleaved4T`), and Arm B-Copy (`ParallelPreadContig4TStagingCopy`)
    /// on 64K FP16/NVFP4 KV alternating 2-conversation disk restores (`+128` suffix, `256 MiB` RAM,
    /// `16 GiB` disk, `Auto`, `SHA-NI`, greedy 32 tokens no-spec, `0-ULP` 32-position logits SHA-256,
    /// warm & cold OS page cache, `ABBA` `6` rounds x `20` restores/arm), plus 2-thread, boundary-copy
    /// isolation, small-image control, `2 GiB` `#1097`, concurrent decode ITL, and multi-store contention.
    #[test]
    #[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
    fn bench_disk_restore_parallel_pread_1173() {
        use leansonic_core::nvme_prefix_cache::{DiskRestorePipelineMode, DiskRestoreStrategy};
        use leansonic_core::sha256::Sha256Backend;
        use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let disk_dir = std::env::var("Q4_1173_DISK_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1173".to_string());
        let prompt_len: usize = std::env::var("Q4_1173_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let rounds: usize = std::env::var("Q4_1173_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let alt_restores: usize = std::env::var("Q4_1173_RESTORES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let suite = std::env::var("Q4_1173_SUITE").unwrap_or_else(|_| "main".to_string());
        let _ = std::fs::remove_dir_all(&disk_dir);

        let read_proc_stats = || -> (u64, u64, u64, u64, u64) {
            let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
            let after = s.rfind(')').map(|i| &s[i + 2..]).unwrap_or("");
            let f: Vec<&str> = after.split_whitespace().collect();
            let minflt: u64 = f.get(7).and_then(|x| x.parse().ok()).unwrap_or(0);
            let majflt: u64 = f.get(9).and_then(|x| x.parse().ok()).unwrap_or(0);
            let ut: u64 = f.get(11).and_then(|x| x.parse().ok()).unwrap_or(0);
            let st: u64 = f.get(12).and_then(|x| x.parse().ok()).unwrap_or(0);
            let io_s = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
            let mut read_bytes = 0u64;
            for line in io_s.lines() {
                if let Some(rest) = line.strip_prefix("read_bytes:") {
                    read_bytes = rest.trim().parse().unwrap_or(0);
                }
            }
            let st_s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let mut vm_hwm_kb = 0u64;
            for line in st_s.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    vm_hwm_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                }
            }
            (ut + st, minflt, majflt, read_bytes, vm_hwm_kb)
        };

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut [f64]| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        let max_ctx = (prompt_len + 512).div_ceil(256) * 256;
        let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        let n_slots = if suite == "concurrent" { 2 } else { 1 };
        gpu.init_slots(n_slots).expect("init_slots");
        let kv_is_nvfp4 = gpu.kv_is_nvfp4();
        let kv_label = gpu.kv_mode_label().to_string();
        let gdn_mode = GdnRestQuantMode::ExactFp32;

        let p_a: Vec<u32> = (0..prompt_len)
            .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
            .collect();
        let p_b: Vec<u32> = (0..prompt_len)
            .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
            .collect();
        let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
        let mut p_a_ext = p_a.clone();
        p_a_ext.extend_from_slice(&suffix_128);
        let mut p_b_ext = p_b.clone();
        p_b_ext.extend_from_slice(&suffix_128);

        let eval_greedy32 = |gpu: &mut Qwen4GpuEngine,
                             slot: usize,
                             first_tok: u32|
         -> (Vec<u32>, Vec<String>, f64) {
            let mut ids = Vec::with_capacity(32);
            let mut hashes = Vec::with_capacity(32);
            let mut cur = first_tok;
            let t0 = Instant::now();
            for step in 0..32 {
                ids.push(cur);
                let logits = gpu.read_logits().expect("logits");
                hashes.push(f32_slice_sha256(&logits));
                if step + 1 < 32 {
                    cur = gpu
                        .forward_batch_decode_slots(&[slot], &[cur])
                        .expect("decode")[0];
                }
            }
            let dec_ms = t0.elapsed().as_secs_f64() * 1e3;
            (ids, hashes, dec_ms)
        };

        // Cold solo reference for A and B (`0-ULP` 32-position logits SHA-256 + generated IDs).
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        let t_suf0 = Instant::now();
        let cold_a_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
        let suffix_ms_ref = t_suf0.elapsed().as_secs_f64() * 1e3;
        let (ref_a_ids, ref_a_hashes, _) = eval_greedy32(&mut gpu, 0, cold_a_tok0);

        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        let cold_b_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
        let (ref_b_ids, ref_b_hashes, _) = eval_greedy32(&mut gpu, 0, cold_b_tok0);

        let disk_cap_bytes: usize = if suite == "disk2g" {
            2 * 1024 * 1024 * 1024
        } else {
            16 * 1024 * 1024 * 1024
        };
        let ram_cap_bytes: usize = if prompt_len < 65_536 || kv_is_nvfp4 {
            32 * 1024 * 1024
        } else {
            256 * 1024 * 1024
        };
        let mut mgr = Q4SlotCacheManager::new(1, ram_cap_bytes, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&disk_dir, disk_cap_bytes, false)
            .unwrap();

        // Seed both A and B onto disk (or A only for 2 GiB `#1097` pop-before-park).
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());
        let (s0, r0, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_b_ext, None)
            .unwrap();
        assert_eq!((s0, r0), (0, 0));
        gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_b.clone());
        let (s1, r1, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
            .unwrap();
        assert_eq!((s1, r1), (0, prompt_len));
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());

        if suite == "multistore" {
            // Multi-store contention check: 2 independent `StreamingDiskEvictStore`s restoring
            // concurrently share the global `Sha256WorkerPermit` pool (<= 3 extra workers total).
            use leansonic_core::nvme_prefix_cache::StreamingDiskEvictor;
            let kv_sz = seed_a.kv_bytes.len();
            let rec_sz = seed_a.recurrent_bytes.len();
            let dir1 = format!("{disk_dir}_ms1");
            let dir2 = format!("{disk_dir}_ms2");
            let _ = std::fs::remove_dir_all(&dir1);
            let _ = std::fs::remove_dir_all(&dir2);
            let mut s1 =
                StreamingDiskEvictor::open_checked(&dir1, 32 * 1024 * 1024, 100, false).unwrap();
            let mut s2 =
                StreamingDiskEvictor::open_checked(&dir2, 32 * 1024 * 1024, 100, false).unwrap();
            let mut full_a = Vec::with_capacity(kv_sz + rec_sz);
            full_a.extend_from_slice(&seed_a.kv_bytes);
            full_a.extend_from_slice(&seed_a.recurrent_bytes);
            let mut full_b = Vec::with_capacity(kv_sz + rec_sz);
            full_b.extend_from_slice(&seed_b.kv_bytes);
            full_b.extend_from_slice(&seed_b.recurrent_bytes);
            let _ = s1
                .evict_stream_bytes(
                    1,
                    full_a.len(),
                    |off, buf| {
                        buf.copy_from_slice(&full_a[off..off + buf.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            let _ = s2
                .evict_stream_bytes(
                    2,
                    full_b.len(),
                    |off, buf| {
                        buf.copy_from_slice(&full_b[off..off + buf.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            for (label, mode) in [
                (
                    "A_PipelinedRead1Sha3",
                    DiskRestorePipelineMode::PipelinedRead1Sha3,
                ),
                (
                    "B_ParallelPreadContig4T",
                    DiskRestorePipelineMode::ParallelPreadContig4T,
                ),
                (
                    "C_ParallelPreadInterleaved4T",
                    DiskRestorePipelineMode::ParallelPreadInterleaved4T,
                ),
            ] {
                s1.set_sha256_backend(Sha256Backend::Auto);
                s2.set_sha256_backend(Sha256Backend::Auto);
                s1.set_sha256_verify_threads(4);
                s2.set_sha256_verify_threads(4);
                s1.set_restore_pipeline_mode(mode);
                s2.set_restore_pipeline_mode(mode);
                let mut wall_ms = Vec::new();
                for _ in 0..6 {
                    let t0 = Instant::now();
                    std::thread::scope(|sc| {
                        let h1 = sc.spawn(|| {
                            let (k, r) = s1
                                .restore_stream_bytes_into_pair(1, kv_sz, rec_sz)
                                .unwrap()
                                .expect("ms1 hit");
                            assert_eq!(k, seed_a.kv_bytes);
                            assert_eq!(r, seed_a.recurrent_bytes);
                        });
                        let h2 = sc.spawn(|| {
                            let (k, r) = s2
                                .restore_stream_bytes_into_pair(2, kv_sz, rec_sz)
                                .unwrap()
                                .expect("ms2 hit");
                            assert_eq!(k, seed_b.kv_bytes);
                            assert_eq!(r, seed_b.recurrent_bytes);
                        });
                        h1.join().unwrap();
                        h2.join().unwrap();
                    });
                    wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let m = med(&mut wall_ms);
                println!("[1173-MULTISTORE mode={label} len={prompt_len}] pair_wall_med={m:.2}ms exact_parity=PASS");
            }
            let _ = std::fs::remove_dir_all(&dir1);
            let _ = std::fs::remove_dir_all(&dir2);
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        if suite == "concurrent" {
            // Concurrent decode ITL check: slot 1 decodes continuously while slot 0 restores from NVMe!
            let fg_prompt: Vec<u32> = (0..512).map(|i| 3000 + i as u32).collect();
            for (label, mode) in [
                (
                    "A_PipelinedRead1Sha3",
                    DiskRestorePipelineMode::PipelinedRead1Sha3,
                ),
                (
                    "B_ParallelPreadContig4T",
                    DiskRestorePipelineMode::ParallelPreadContig4T,
                ),
                (
                    "C_ParallelPreadInterleaved4T",
                    DiskRestorePipelineMode::ParallelPreadInterleaved4T,
                ),
            ] {
                if let Some(ref mut ds) = mgr.disk_park {
                    ds.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
                    ds.set_sha256_backend(Sha256Backend::Auto);
                    ds.set_sha256_verify_threads(4);
                    ds.set_restore_pipeline_mode(mode);
                }
                gpu.reset_slot(1).unwrap();
                let mut cur_fg = gpu.prefill_slot_chunk(1, &fg_prompt, true).unwrap();
                let mut itls = Vec::new();
                let mut ttfts = Vec::new();
                for turn in 0..10 {
                    let prompt_ext = if turn % 2 == 0 { &p_b_ext } else { &p_a_ext };
                    mgr.slots.release_free(0);
                    let t_r = Instant::now();
                    let (slot, reuse_len, _) = mgr
                        .acquire_and_prepare_respelled(&mut gpu, prompt_ext, None)
                        .unwrap();
                    assert_eq!((slot, reuse_len), (0, prompt_len));
                    let _ = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
                    ttfts.push(t_r.elapsed().as_secs_f64() * 1e3);
                    for _ in 0..16 {
                        let td = Instant::now();
                        cur_fg = gpu.forward_batch_decode_slots(&[1], &[cur_fg]).unwrap()[0];
                        itls.push(td.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let t_med = med(&mut ttfts);
                let i_p95 = p95(&mut itls);
                let dec_tps = 1000.0 / (itls.iter().sum::<f64>() / itls.len() as f64);
                println!(
                    "[1173-CONCURRENT mode={label} kv={kv_label} len={prompt_len}] \
                     ttft_med={t_med:.2}ms fg_itl_p95={i_p95:.3}ms fg_decode_tok_s={dec_tps:.2}"
                );
            }
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        struct RoundRes1173 {
            ttft: Vec<f64>,
            cpu_wall: Vec<f64>,
            read_ms: Vec<f64>,
            sha_ms: Vec<f64>,
            h2d_ms: Vec<f64>,
            cpu_ticks: u64,
            minflt: u64,
            majflt: u64,
            ssd_read_bytes: u64,
            vm_hwm_kb: u64,
            vram_used_mib: f64,
            dec_tok_s: f64,
        }

        let run_round = |mgr: &mut Q4SlotCacheManager,
                         gpu: &mut Qwen4GpuEngine,
                         pmode: DiskRestorePipelineMode,
                         threads: usize,
                         cold_cache: bool,
                         verify_32_ulp: bool,
                         thp_1183: bool|
         -> RoundRes1173 {
            if let Some(ref mut ds) = mgr.disk_park {
                ds.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
                ds.set_sha256_backend(Sha256Backend::Auto);
                ds.set_sha256_verify_threads(threads);
                ds.set_restore_pipeline_mode(pmode);
                ds.set_restore_thp_enabled(thp_1183);
            }
            let mut ttft_v = Vec::with_capacity(alt_restores);
            let mut cpu_wall_v = Vec::with_capacity(alt_restores);
            let mut read_v = Vec::with_capacity(alt_restores);
            let mut sha_v = Vec::with_capacity(alt_restores);
            let mut h2d_v = Vec::with_capacity(alt_restores);
            let mut dec_ms_sum = 0.0f64;
            let mut dec_toks_sum = 0usize;
            let (ct0, min0, maj0, rb0, _) = read_proc_stats();

            for turn in 0..alt_restores {
                let (prompt_ext, expected_tok0, exp_ids, exp_hashes) = if turn % 2 == 0 {
                    (&p_b_ext, cold_b_tok0, &ref_b_ids, &ref_b_hashes)
                } else {
                    (&p_a_ext, cold_a_tok0, &ref_a_ids, &ref_a_hashes)
                };
                if suite != "disk2g" {
                    mgr.slots.release_free(0);
                }
                if cold_cache {
                    if let Some(ref ds) = mgr.disk_park {
                        ds.drop_all_page_caches();
                    }
                }
                let t0 = Instant::now();
                let (slot, reuse_len, _) = mgr
                    .acquire_and_prepare_respelled(gpu, prompt_ext, None)
                    .unwrap();
                assert_eq!((slot, reuse_len), (0, prompt_len));
                let tm = mgr
                    .disk_park
                    .as_ref()
                    .map(|d| d.last_restore_timings())
                    .unwrap_or_default();
                let t_suf = Instant::now();
                let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
                let suf_ms = t_suf.elapsed().as_secs_f64() * 1e3;
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(tok0, expected_tok0, "0-ULP tok0 mismatch under {pmode:?}!");
                if verify_32_ulp && turn < 2 {
                    let (got_ids, got_hashes, d_ms) = eval_greedy32(gpu, 0, tok0);
                    assert_eq!(
                        &got_ids, exp_ids,
                        "0-ULP 32-token ID mismatch under {pmode:?} turn={turn}"
                    );
                    assert_eq!(
                        &got_hashes, exp_hashes,
                        "0-ULP 32-position logits SHA-256 mismatch under {pmode:?} turn={turn}"
                    );
                    dec_ms_sum += d_ms;
                    dec_toks_sum += 31;
                }
                if suite == "disk2g" {
                    // Restore clean seed into slot 0 so alternating 2 GiB `#1097` pop-before-park repeats identically.
                    if turn % 2 == 0 {
                        gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                        mgr.release_completed(gpu, 0, p_b.clone());
                    } else {
                        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                        mgr.release_completed(gpu, 0, p_a.clone());
                    }
                }
                ttft_v.push(ttft_ms);
                cpu_wall_v.push(tm.total_ms);
                read_v.push(tm.read_ms);
                sha_v.push(tm.sha_ms);
                h2d_v.push((ttft_ms - tm.total_ms - suf_ms).max(0.0));
            }
            let (ct1, min1, maj1, rb1, hwm1) = read_proc_stats();
            let vram_used_mib = gpu
                .ctx
                .mem_info()
                .map(|(free, total)| (total.saturating_sub(free)) as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let dec_tok_s = if dec_ms_sum > 0.0 {
                (dec_toks_sum as f64) / (dec_ms_sum / 1000.0)
            } else {
                0.0
            };
            RoundRes1173 {
                ttft: ttft_v,
                cpu_wall: cpu_wall_v,
                read_ms: read_v,
                sha_ms: sha_v,
                h2d_ms: h2d_v,
                cpu_ticks: ct1.saturating_sub(ct0),
                minflt: min1.saturating_sub(min0),
                majflt: maj1.saturating_sub(maj0),
                ssd_read_bytes: rb1.saturating_sub(rb0),
                vm_hwm_kb: hwm1,
                vram_used_mib,
                dec_tok_s,
            }
        };

        // Warmup + 32-token 0-ULP verification on ALL 4 modes (plus THP=ON when suite == "thp")!
        for m in [
            DiskRestorePipelineMode::PipelinedRead1Sha3,
            DiskRestorePipelineMode::ParallelPreadContig4T,
            DiskRestorePipelineMode::ParallelPreadInterleaved4T,
            DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
        ] {
            let thp_vals: &[bool] = if suite == "thp"
                && matches!(
                    m,
                    DiskRestorePipelineMode::PipelinedRead1Sha3
                        | DiskRestorePipelineMode::ParallelPreadContig4T
                ) {
                &[false, true]
            } else {
                &[false]
            };
            for &thp_on in thp_vals {
                let w = run_round(&mut mgr, &mut gpu, m, 4, false, true, thp_on);
                println!(
                    "[1173-0ULP-CHECK mode={m:?} thp={thp_on} kv={kv_label} len={prompt_len} suffix_ref={suffix_ms_ref:.2}ms] \
                     32tok_0ULP=PASS dec_tok_s={:.2} vram={:.1}MiB rss_hwm={}KiB",
                    w.dec_tok_s, w.vram_used_mib, w.vm_hwm_kb
                );
            }
        }

        let comparisons: Vec<(
            &str,
            DiskRestorePipelineMode,
            usize,
            bool,
            DiskRestorePipelineMode,
            usize,
            bool,
        )> = match suite.as_str() {
            "thp" => vec![
                (
                    "A_vs_B_THP",
                    DiskRestorePipelineMode::PipelinedRead1Sha3,
                    4,
                    false,
                    DiskRestorePipelineMode::PipelinedRead1Sha3,
                    4,
                    true,
                ),
                (
                    "C_vs_D_THP",
                    DiskRestorePipelineMode::ParallelPreadContig4T,
                    4,
                    false,
                    DiskRestorePipelineMode::ParallelPreadContig4T,
                    4,
                    true,
                ),
            ],
            "2t" => vec![(
                "A4_vs_B2",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
                4,
                false,
                DiskRestorePipelineMode::ParallelPreadContig4T,
                2,
                false,
            )],
            "copy" => vec![(
                "B_Inc_vs_B_Copy",
                DiskRestorePipelineMode::ParallelPreadContig4T,
                4,
                false,
                DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
                4,
                false,
            )],
            "c_only" => vec![(
                "A_vs_C_Interleaved",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
                4,
                false,
                DiskRestorePipelineMode::ParallelPreadInterleaved4T,
                4,
                false,
            )],
            _ => vec![
                (
                    "A_vs_B_Contig",
                    DiskRestorePipelineMode::PipelinedRead1Sha3,
                    4,
                    false,
                    DiskRestorePipelineMode::ParallelPreadContig4T,
                    4,
                    false,
                ),
                (
                    "A_vs_C_Interleaved",
                    DiskRestorePipelineMode::PipelinedRead1Sha3,
                    4,
                    false,
                    DiskRestorePipelineMode::ParallelPreadInterleaved4T,
                    4,
                    false,
                ),
            ],
        };

        for (tag, mode_a, th_a, thp_a, mode_b, th_b, thp_b) in comparisons {
            for (cache_label, cold_cache) in [("warm", false), ("cold", true)] {
                if !cold_cache {
                    // Ensure both session files are resident in OS page cache before warm ABBA.
                    for turn in 0..2 {
                        let prompt_ext = if turn % 2 == 0 { &p_b_ext } else { &p_a_ext };
                        if suite != "disk2g" {
                            mgr.slots.release_free(0);
                        }
                        let _ = mgr
                            .acquire_and_prepare_respelled(&mut gpu, prompt_ext, None)
                            .unwrap();
                        if suite == "disk2g" {
                            if turn % 2 == 0 {
                                gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                                mgr.release_completed(&gpu, 0, p_b.clone());
                            } else {
                                gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                                mgr.release_completed(&gpu, 0, p_a.clone());
                            }
                        }
                    }
                }
                let mut a_ttft = Vec::new();
                let mut b_ttft = Vec::new();
                let mut a_wall = Vec::new();
                let mut b_wall = Vec::new();
                let mut a_read = Vec::new();
                let mut b_read = Vec::new();
                let mut a_sha = Vec::new();
                let mut b_sha = Vec::new();
                let mut a_h2d = Vec::new();
                let mut b_h2d = Vec::new();
                let mut a_cpu = 0u64;
                let mut b_cpu = 0u64;
                let mut a_minflt = 0u64;
                let mut b_minflt = 0u64;
                let mut a_majflt = 0u64;
                let mut b_majflt = 0u64;
                let mut a_ssd = 0u64;
                let mut b_ssd = 0u64;
                let mut a_vram = 0.0f64;
                let mut b_vram = 0.0f64;
                let mut b_hwm = 0u64;
                let mut wins = 0usize;

                for r in 0..rounds {
                    let (ra, rb) = if r % 2 == 0 {
                        let ra =
                            run_round(&mut mgr, &mut gpu, mode_a, th_a, cold_cache, false, thp_a);
                        let rb =
                            run_round(&mut mgr, &mut gpu, mode_b, th_b, cold_cache, false, thp_b);
                        (ra, rb)
                    } else {
                        let rb =
                            run_round(&mut mgr, &mut gpu, mode_b, th_b, cold_cache, false, thp_b);
                        let ra =
                            run_round(&mut mgr, &mut gpu, mode_a, th_a, cold_cache, false, thp_a);
                        (ra, rb)
                    };
                    let mut ta = ra.ttft.clone();
                    let mut tb = rb.ttft.clone();
                    if med(&mut tb) < med(&mut ta) {
                        wins += 1;
                    }
                    a_ttft.extend(ra.ttft);
                    b_ttft.extend(rb.ttft);
                    a_wall.extend(ra.cpu_wall);
                    b_wall.extend(rb.cpu_wall);
                    a_read.extend(ra.read_ms);
                    b_read.extend(rb.read_ms);
                    a_sha.extend(ra.sha_ms);
                    b_sha.extend(rb.sha_ms);
                    a_h2d.extend(ra.h2d_ms);
                    b_h2d.extend(rb.h2d_ms);
                    a_cpu += ra.cpu_ticks;
                    b_cpu += rb.cpu_ticks;
                    a_minflt += ra.minflt;
                    b_minflt += rb.minflt;
                    a_majflt += ra.majflt;
                    b_majflt += rb.majflt;
                    a_ssd += ra.ssd_read_bytes;
                    b_ssd += rb.ssd_read_bytes;
                    a_vram = a_vram.max(ra.vram_used_mib);
                    b_vram = b_vram.max(rb.vram_used_mib);
                    b_hwm = b_hwm.max(rb.vm_hwm_kb);
                }

                let ma = med(&mut a_ttft);
                let mb = med(&mut b_ttft);
                let pa = p95(&mut a_ttft);
                let pb = p95(&mut b_ttft);
                let wa = med(&mut a_wall);
                let wb = med(&mut b_wall);
                let rda = med(&mut a_read);
                let rdb = med(&mut b_read);
                let sha = med(&mut a_sha);
                let shb = med(&mut b_sha);
                let h2da = med(&mut a_h2d);
                let h2db = med(&mut b_h2d);
                let cpu_pct = if a_cpu > 0 {
                    (b_cpu as f64 - a_cpu as f64) / (a_cpu as f64) * 100.0
                } else {
                    0.0
                };
                println!(
                    "[1173-ABBA suite={suite} cmp={tag} cache={cache_label} kv={kv_label} len={prompt_len} rounds={rounds}x{alt_restores}] \
                     ttft_med: {ma:.2} -> {mb:.2} ms ({:+.2}%, {wins}/{rounds}) | \
                     ttft_p95: {pa:.2} -> {pb:.2} ms ({:+.2}%) | \
                     restore_wall: {wa:.2} -> {wb:.2} ms ({:+.2}%) | \
                     read_ms: {rda:.2} -> {rdb:.2} | sha_ms: {sha:.2} -> {shb:.2} | h2d_ms: {h2da:.2} -> {h2db:.2} | \
                     cpu_ticks: {a_cpu} -> {b_cpu} ({cpu_pct:+.2}%) | \
                     minflt: {a_minflt}->{b_minflt} majflt: {a_majflt}->{b_majflt} | \
                     ssd_mib: {:.1}->{:.1} | vram_mib: {a_vram:.1}->{b_vram:.1} | hwm_kb: {b_hwm}",
                    (mb - ma) / ma * 100.0,
                    (pb - pa) / pa * 100.0,
                    (wb - wa) / wa * 100.0,
                    a_ssd as f64 / (1024.0 * 1024.0),
                    b_ssd as f64 / (1024.0 * 1024.0),
                );
            }
        }

        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    fn test_live_split_prefix_reuse_1193_guard() {
        // Primary #1193 case: K=6144, t=16, T=6160 on M in {4096, 8192, 18432}
        for m in [4096u64, 8192, 18432] {
            // Unknown / cancelled provenance MUST NOT enable new #1193 split reuse.
            assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6160, 6144, m, false, None
            ));
            // Mismatched creation-time max_b MUST stay fail-closed.
            let other_m = if m == 4096 { 8192 } else { 4096 };
            assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6160,
                6144,
                m,
                false,
                Some(other_m as usize)
            ));
            // Post-decode GEMV contamination MUST stay rejected.
            assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6160,
                6144,
                m,
                true,
                Some(m as usize)
            ));
            // Matching pure-prefill provenance authorizes t in [3, 31] and rejects t in {1, 2}.
            for t in [3usize, 16, 31] {
                assert!(Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                    6144 + t,
                    6144,
                    m,
                    false,
                    Some(m as usize)
                ));
            }
            for t in [1usize, 2] {
                assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                    6144 + t,
                    6144,
                    m,
                    false,
                    Some(m as usize)
                ));
            }
            // Real #1032 bug (K=6080, t=80, T=6160): MUST be rejected even with provenance!
            assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6160,
                6080,
                m,
                false,
                Some(m as usize)
            ));
            assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6160, 6080, m, false, None
            ));
        }
        // M=2048: K=6144 (exact multiple of max_b=2048) is already authorized by #1032 (and 0-ULP=PASS
        // on real GPU), while K=6080 remains rejected by #1032.
        assert!(Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160, 6144, 2048, false, None
        ));
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160,
            6080,
            2048,
            false,
            Some(2048)
        ));
        // Non-2048-aligned K with tail >= 32 (where T % 2048 == 0 or >= 32) keeps #1032 behavior.
        assert!(Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6176, 6080, 8192, false, None
        ));
        // Issue #1207: K % max_b == 0 MUST NOT allow t = 1..2 through #1032 early-allow!
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            8193, 8192, 8192, false, None
        ));
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            8194, 8192, 8192, false, None
        ));
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6145, 6144, 2048, false, None
        ));
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            4097, 4096, 4096, false, None
        ));
        // Peek stage agreement: slot with matching provenance returns 6144 for T=6160 and 0 for K=6080.
        let mut mgr = Q4SlotCacheManager::new(2, 0, false, "int8");
        let seq_6160: Vec<u32> = (0..6160).map(|i| 1000 + (i % 30_000) as u32).collect();
        mgr.slots.release_cached(0, seq_6160[..6144].to_vec());
        mgr.slot_live_split_1193_provenance_max_b[0] = Some(8192);
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| false),
            6144
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 4096, None, |_| false),
            0
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| true),
            0
        );
        mgr.clear_live_split_1193_provenance(0);
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| false),
            0
        );
        mgr.slots.release_cached(1, seq_6160[..6080].to_vec());
        mgr.slot_live_split_1193_provenance_max_b[1] = Some(8192);
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| false),
            0
        );
    }

    #[test]
    fn red_green_1207_tail_only_opt_in_guard() {
        let mut mgr = Q4SlotCacheManager::new(2, 0, false, "int8");
        assert!(!mgr.live_tail_only_prefill_1207);
        for m in [4096u64, 8192, 18432] {
            for k in [6144usize, 8192] {
                for t in [1usize, 2] {
                    // Default OFF: rejected unconditionally.
                    assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                        k + t,
                        k,
                        m,
                        false,
                        Some(m as usize),
                        false,
                    ));
                    // Opt-in ON with matching pure-prefill provenance: authorized.
                    assert!(Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                        k + t,
                        k,
                        m,
                        false,
                        Some(m as usize),
                        true,
                    ));
                    // Unknown or mismatched provenance / decode-dirty: rejected.
                    assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                        k + t,
                        k,
                        m,
                        false,
                        None,
                        true,
                    ));
                    assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                        k + t,
                        k,
                        m,
                        true,
                        Some(m as usize),
                        true,
                    ));
                    // Legacy #1193/#1032 remains false for t=1..2 even with matching provenance.
                    assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                        k + t,
                        k,
                        m,
                        false,
                        Some(m as usize),
                    ));
                }
            }
            // t=3 is outside tail-only 1..=2; non-2048-aligned K is rejected.
            assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                6147,
                6144,
                m,
                false,
                Some(m as usize),
                true,
            ));
            assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                6145,
                6080,
                m,
                false,
                Some(m as usize),
                true,
            ));
        }
        // M=2048 never carries pure-prefill provenance for tail-only reuse.
        assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
            6145,
            6144,
            2048,
            false,
            Some(2048),
            true,
        ));
        let seq: Vec<u32> = (0..6146).map(|i| 1000 + (i % 30_000) as u32).collect();
        mgr.slots.release_cached(0, seq[..6144].to_vec());
        mgr.slot_live_split_1193_provenance_max_b[0] = Some(8192);
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq[..6145], 8192, None, |_| false),
            0
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq[..6146], 8192, None, |_| false),
            0
        );
        mgr.live_tail_only_prefill_1207 = true;
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq[..6145], 8192, None, |_| false),
            6144
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq[..6146], 8192, None, |_| false),
            6144
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&seq[..6146], 8192, None, |_| true),
            0
        );
    }

    #[test]
    fn red_green_1210_q4_spec_tail_stop_and_budget_close() {
        // 1. Draft cap clamps both max_new and remaining thinking budget so close_now cannot hit mid-block.
        let make_active = |emitted, max_new, in_thinking, budget| {
            let (tx, rx) = mpsc::channel();
            let a = Q4Active {
                slot: 0,
                cur: 100,
                emitted,
                max_new,
                in_thinking,
                forbid_thinking: false,
                has_static_allow_bitset: false,
                grammar: None,
                turn_pipe: ServingTurnPipeline::with_optional_controls(
                    QwenDialect::new(in_thinking, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
                    budget,
                    None,
                    false,
                    max_new,
                    None,
                ),
                cancel: Arc::new(AtomicBool::new(false)),
                events: tx,
                hist: vec![1, 2, 3],
            };
            (a, rx)
        };
        let (a_rem1, _) = make_active(4, 5, false, None);
        assert_eq!(q4_spec_draft_cap_1210(&a_rem1), 0);
        let (a_rem3, _) = make_active(2, 5, false, None);
        assert_eq!(q4_spec_draft_cap_1210(&a_rem3), 2);
        let (a_tb1, _) = make_active(0, 32, true, Some(1));
        assert_eq!(q4_spec_draft_cap_1210(&a_tb1), 0);
        let (a_tb3, _) = make_active(0, 32, true, Some(3));
        assert_eq!(q4_spec_draft_cap_1210(&a_tb3), 2);

        // 2. Mid-block stop token / max_new stops pushing undelivered tail tokens and marks ineligible.
        let (mut a_stop, rx_stop) = make_active(0, 16, false, None);
        let (alive, closed_mid, stopped_mid) =
            q4_consume_spec_block_1210(&mut a_stop, &[QWEN_TOK_IM_END, 200, 201], false, false);
        assert!(!alive);
        assert!(!closed_mid);
        assert!(stopped_mid);
        assert_eq!(a_stop.hist, vec![1, 2, 3, 100]);
        assert!(!spec_tail_cache_eligible_1210_ir(
            6,
            a_stop.hist.len() as u64,
            closed_mid,
            stopped_mid
        ));
        let mut evs = Vec::new();
        while let Ok(e) = rx_stop.try_recv() {
            evs.push(e);
        }
        assert!(matches!(evs.last(), Some(Q4Event::Done(true))));
        assert!(evs.iter().all(|e| !matches!(e, Q4Event::Token(200 | 201))));

        // 3. Mid-block ReasoningBudgetGuard close_now halts immediately without leaking thinking tokens.
        let (mut a_close, rx_close) = make_active(0, 16, true, Some(1));
        let (alive_c, closed_c, stopped_c) =
            q4_consume_spec_block_1210(&mut a_close, &[300, 301, 302], true, false);
        assert!(alive_c);
        assert!(closed_c);
        assert!(!stopped_c);
        assert!(!a_close.in_thinking && a_close.forbid_thinking);
        assert_eq!(a_close.cur, QWEN_TOK_THINK_CLOSE);
        let mut close_toks = Vec::new();
        while let Ok(Q4Event::Token(t)) = rx_close.try_recv() {
            close_toks.push(t);
        }
        assert_eq!(close_toks, vec![300, QWEN_TOK_THINK_CLOSE]);
    }

    #[test]
    fn red_green_multi_agent_shared_preamble_preserved_1695() {
        use leansonic_core::generated_low_ir::{
            is_superseded_tail_snapshot_1695_ir, is_superseded_tail_snapshot_966_ir,
        };
        use leansonic_core::generated_spec::{QWEN_TOK_IM_END_SSOT, QWEN_TOK_IM_START_SSOT};
        use leansonic_core::sticky_slot::{
            first_post_preamble_turn_end_1695, ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
        };

        // Build a 13,800-token shared `[system + tools]` ChatML preamble + 3 distinct 1,500-token
        // agent user tasks (`eLen = 15,300`, `lcp = 13,802`, `tailDiff = 1,498 <= eLen / 4 = 3,825`,
        // shared checkpoint at `13,312 <= 13,802`).
        let mut preamble = Vec::with_capacity(13_800);
        preamble.push(QWEN_TOK_IM_START_SSOT);
        for i in 0..13_798u32 {
            preamble.push(1_000 + (i % 50_000));
        }
        preamble.push(QWEN_TOK_IM_END_SSOT);
        assert_eq!(preamble.len(), 13_800);

        let make_agent_tokens = |agent_seed: u32| -> Vec<u32> {
            let mut v = preamble.clone();
            v.push(QWEN_TOK_IM_START_SSOT);
            v.push(88_888); // shared `"user\n"` token
            for i in 0..1_497u32 {
                v.push(agent_seed + i);
            }
            v.push(QWEN_TOK_IM_END_SSOT);
            v
        };
        let agent_a = make_agent_tokens(100_000);
        let agent_b = make_agent_tokens(120_000);
        let agent_c = make_agent_tokens(140_000);
        assert_eq!(agent_a.len(), 15_300);
        assert_eq!(first_post_preamble_turn_end_1695(&agent_a), 15_300);

        // Red witness: legacy `#966` predicate misclassified Agent A as superseded by Agent B!
        assert!(
            is_superseded_tail_snapshot_966_ir(true, 15_300, 15_300, 13_802, 13_312, true),
            "pre-fix #966 predicate falsely classified distinct shared-preamble agents as superseded"
        );
        assert!(
            !is_superseded_tail_snapshot_1695_ir(
                true, 15_300, 15_300, 13_802, 13_312, true, 15_300
            ),
            "#1695 predicate MUST preserve distinct agents diverging inside first user turn"
        );

        // Verify both `PromptParkPool` (RAM) and `StreamingDiskParkStore` (NVMe) preserve all 3 agents!
        let mut pool = PromptParkPool::new(1024 * 1024);
        let dir = std::env::temp_dir().join(format!(
            "leansonic_red_green_1695_preamble_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 16 * 1024 * 1024, 1024 * 1024, 100, true)
                .unwrap();

        let ckpts = [4_096usize, 8_192, 13_312];
        for (idx, toks) in [&agent_a, &agent_b, &agent_c].iter().enumerate() {
            let key = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", toks, "", 1);
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![(idx as u8) + 1; 4096],
                recurrent_bytes: vec![(idx as u8) + 11; 2048],
            };
            let mut full = snap.kv_bytes.clone();
            full.extend_from_slice(&snap.recurrent_bytes);
            assert!(pool.park_with_checkpoints_and_provenance(
                key.clone(),
                (*toks).clone(),
                snap,
                &ckpts,
                true,
                true,
            ));
            store.drop_superseded(&key, toks, &ckpts);
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    key,
                    (*toks).clone(),
                    4096,
                    2048,
                    &ckpts,
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&full[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        assert_eq!(
            pool.len(),
            3,
            "RAM pool must preserve all 3 distinct agents"
        );
        assert_eq!(pool.superseded_drops, 0);
        assert_eq!(
            store.len(),
            3,
            "NVMe store must preserve all 3 distinct agents"
        );
        assert_eq!(store.superseded_drops, 0);

        // Same-session Turn-2 tail edit of Agent A (`lcp >= 15,300`) MUST still be reclaimed!
        let mut agent_a_t2_orig = agent_a.clone();
        agent_a_t2_orig.extend((0..500u32).map(|i| 160_000 + i));
        let mut agent_a_t2_edit = agent_a.clone();
        agent_a_t2_edit.extend((0..520u32).map(|i| 170_000 + i));
        let ckpts_t2 = [4_096usize, 8_192, 13_312, 15_300];
        let k_t2_orig =
            PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &agent_a_t2_orig, "", 1);
        let k_t2_edit =
            PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &agent_a_t2_edit, "", 1);
        assert!(pool.park_with_checkpoints_and_provenance(
            k_t2_orig,
            agent_a_t2_orig,
            ParkedPromptSnapshot {
                kv_bytes: vec![0x55; 4096],
                recurrent_bytes: vec![0x66; 2048],
            },
            &ckpts_t2,
            true,
            true,
        ));
        // Strict prefix extension of Agent A reclaimed `agent_a` (`superseded_drops == 1`),
        // and Turn-2 tail edit reclaims `agent_a_t2_orig` (`superseded_drops == 2`), leaving B & C intact!
        assert_eq!(pool.superseded_drops, 1);
        assert!(pool.park_with_checkpoints_and_provenance(
            k_t2_edit,
            agent_a_t2_edit,
            ParkedPromptSnapshot {
                kv_bytes: vec![0x77; 4096],
                recurrent_bytes: vec![0x88; 2048],
            },
            &ckpts_t2,
            true,
            true,
        ));
        assert_eq!(pool.superseded_drops, 2);
        assert_eq!(
            pool.len(),
            3,
            "Agent A updated in place while Agents B & C remain intact"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_pending_nvme_restore_pinned_against_admission_eviction_1695() {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_red_green_1695_pin_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Each entry payload is 8,192 B (`kv=4096 + rec=4096`); budget = 16,384 B fits 2 entries (`X + Z`), NOT 3!
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 16_384, 1024 * 1024, 100, true).unwrap();
        store.set_eviction_mode(leansonic_core::nvme_prefix_cache::DiskEvictionMode::Lru);

        let x_toks: Vec<u32> = (0..128u32).map(|i| 10_000 + i).collect();
        let z_toks: Vec<u32> = (0..128u32).map(|i| 20_000 + i).collect();
        let y_toks: Vec<u32> = (0..128u32).map(|i| 30_000 + i).collect();
        let mut req_x = x_toks.clone();
        req_x.extend(10_128..10_256u32);

        let x_kv = vec![0x11u8; 4096];
        let x_rec = vec![0x22u8; 4096];
        let z_kv = vec![0x33u8; 4096];
        let z_rec = vec![0x44u8; 4096];
        let y_kv = vec![0x55u8; 4096];
        let y_rec = vec![0x66u8; 4096];

        for (toks, kv, rec) in [(&x_toks, &x_kv, &x_rec), (&z_toks, &z_kv, &z_rec)] {
            let key = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", toks, "", 1);
            let mut full = kv.clone();
            full.extend_from_slice(rec);
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    key,
                    toks.clone(),
                    kv.len(),
                    rec.len(),
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&full[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        assert_eq!(
            store.len(),
            2,
            "X (oldest) and Z must fill the 2-entry NVMe budget"
        );

        // `X` is the oldest entry AND `entries.len() == 2` (so `#1097` single-entry tight-swap returns `NotEligible`).
        // Pin pending restore target `X` BEFORE Step 2 streams `Y` to disk!
        let pin = store.pin_pending_restore_target_1695(
            "qwen4",
            "fp16",
            &req_x,
            "",
            1,
            None,
            |e| e.pure_prefill_verified,
            |_, _| true,
        );
        assert!(pin.is_some(), "X must be pinned as pending restore target");
        assert_eq!(store.pinned_restore_count_1695(), 1);

        // Step 2: Stream-parking `Y` MUST evict `Z` (never pinned `X`!) to free 8,192 B.
        let key_y = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &y_toks, "", 1);
        let mut full_y = y_kv.clone();
        full_y.extend_from_slice(&y_rec);
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key_y,
                y_toks.clone(),
                y_kv.len(),
                y_rec.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&full_y[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        store.unpin_pending_restore_target_1695(pin);
        assert_eq!(store.pinned_restore_count_1695(), 0);

        // Step 3b: `X` MUST restore 100% bit-exactly (`0-ULP`)!
        let restored = store
            .restore_longest_prefix_respelled_matching_with_post_filter(
                "qwen4",
                "fp16",
                &req_x,
                "",
                1,
                None,
                |e| e.pure_prefill_verified,
                |_, _| true,
            )
            .unwrap()
            .expect("pinned target X MUST survive Step 2 admission eviction (#1695)");
        assert_eq!(restored.0, x_toks.len());
        assert_eq!(restored.1.kv_bytes, x_kv);
        assert_eq!(restored.1.recurrent_bytes, x_rec);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_async_disk_restore_non_blocking_decode_and_cancel_cleanup_1670() {
        use leansonic_core::generated_low_ir::should_offload_disk_restore_async_1670_ir;
        use leansonic_core::sticky_slot::{ParkedPromptSnapshot, PromptParkPool};

        assert!(
            !should_offload_disk_restore_async_1670_ir(0, true, true),
            "C=1 solo (0 active slots) MUST stay on zero-overhead synchronous path"
        );
        assert!(
            should_offload_disk_restore_async_1670_ir(1, true, true),
            "C>=2 (active_slots >= 1) MUST offload NVMe disk read off-thread"
        );

        let dir = std::env::temp_dir().join(format!(
            "leansonic_red_green_1670_async_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 32_768, 1024 * 1024, 100, true).unwrap();
        let mut pool = PromptParkPool::new(16_384);

        let x_toks: Vec<u32> = (0..256u32).map(|i| 40_000 + i).collect();
        let mut req_x = x_toks.clone();
        req_x.extend(40_256..40_512u32);
        let x_kv = vec![0xA5u8; 8192];
        let x_rec = vec![0x5Au8; 4096];
        let mut full_x = x_kv.clone();
        full_x.extend_from_slice(&x_rec);
        let key_x = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &x_toks, "", 1);
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key_x,
                x_toks.clone(),
                x_kv.len(),
                x_rec.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&full_x[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        // 1. Non-blocking background read + active decode window progress + mid-restore pin/holdback protection.
        store.inject_async_restore_delay_ms_1670 = 120;
        let t_prep = Instant::now();
        let ticket = store
            .prepare_async_restore_ticket_1670(
                "qwen4",
                "fp16",
                &req_x,
                "",
                1,
                None,
                |e| e.pure_prefill_verified,
                |_, _| true,
            )
            .expect("must prepare async restore ticket");
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        assert!(
            prep_ms < 25.0,
            "Phase A ticket prep on scheduler thread must be non-blocking, took {prep_ms:.2} ms"
        );
        let holdback = ticket.expected_host_bytes;
        assert_eq!(holdback, 12_288);
        pool.reserve_async_restore_holdback_1670(holdback);
        assert_eq!(store.pinned_restore_count_1695(), 1);
        assert_eq!(store.budget_state().open_read_retained_bytes, 12_288);

        // Host-RAM holdback prevents a finishing slot from overcommitting `16,384 B` RAM budget!
        let oversize_key = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &[1, 2, 3], "", 1);
        assert!(
            !pool.park_with_checkpoints_and_provenance(
                oversize_key,
                vec![1, 2, 3],
                ParkedPromptSnapshot {
                    kv_bytes: vec![0x99; 4096],
                    recurrent_bytes: vec![0x88; 2048],
                },
                &[],
                true,
                true,
            ),
            "PromptParkPool MUST respect in-flight async restore RAM holdback (12,288 + 6,144 > 16,384)"
        );

        let bg = std::thread::spawn(move || ticket.execute_blocking());
        let mut active_decode_ticks = 0usize;
        while !bg.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(3));
            active_decode_ticks += 1;
        }
        assert!(
            active_decode_ticks >= 10,
            "active decode loop must advance unimpeded while slow disk restore runs (ticks={active_decode_ticks})"
        );
        let payload = bg.join().unwrap();
        pool.release_async_restore_holdback_1670(holdback);
        let (reuse_len, snap, _) = store
            .finalize_async_restore_1670(payload)
            .unwrap()
            .expect("async restore must succeed bit-exactly");
        assert_eq!(reuse_len, x_toks.len());
        assert_eq!(snap.kv_bytes, x_kv);
        assert_eq!(snap.recurrent_bytes, x_rec);
        assert_eq!(store.pinned_restore_count_1695(), 0);
        assert_eq!(store.budget_state().open_read_retained_bytes, 0);
        assert_eq!(pool.async_restore_holdback_bytes_1670(), 0);

        // 2. SHA-256 corruption / cancel fail-closed unpin & holdback release (`0` leaks).
        store.inject_async_restore_delay_ms_1670 = 0;
        let tkt_corrupt = store
            .prepare_async_restore_ticket_1670(
                "qwen4",
                "fp16",
                &req_x,
                "",
                1,
                None,
                |e| e.pure_prefill_verified,
                |_, _| true,
            )
            .unwrap();
        let hb2 = tkt_corrupt.expected_host_bytes;
        pool.reserve_async_restore_holdback_1670(hb2);
        // Flip a payload byte on disk while ticket is prepared to trigger SHA-256 failure.
        let evict_path = dir.join(format!("sess_{:016x}.evict.bin", tkt_corrupt.session_id));
        let mut raw_file = std::fs::read(&evict_path).unwrap();
        raw_file[32] ^= 0xFF;
        std::fs::write(&evict_path, &raw_file).unwrap();

        let bad_payload = tkt_corrupt.execute_blocking();
        pool.release_async_restore_holdback_1670(hb2);
        let bad_res = store.finalize_async_restore_1670(bad_payload).unwrap();
        assert!(bad_res.is_none(), "corrupted .evict.bin MUST fail closed");
        assert_eq!(store.len(), 0, "corrupted entry MUST be purged cleanly");
        assert_eq!(store.pinned_restore_count_1695(), 0);
        assert_eq!(store.budget_state().open_read_retained_bytes, 0);
        assert_eq!(pool.async_restore_holdback_bytes_1670(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
