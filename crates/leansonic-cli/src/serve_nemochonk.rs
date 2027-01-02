//! Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`) OpenAI-compatible HTTP `serve` backend
//! (`#1353`, `C=1`, `TekkenTokenizer`, `DualSlotReplaySSM`, Native MTP, `CompiledGrammar`,
//! `ReasoningBudgetGuard`, OpenAI `tools`, and `~24.6 MiB` host GDP snapshot `0-ULP` Prefix Reuse).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use leansonic_core::generated_low_ir::{
    nc_channel_next_state_1367_ir, nc_cursor_has_more_1387_ir,
    nc_exact_resend_live_gdp_republish_1568_ir, nc_exact_resend_live_gdp_skip_eligible_1568_ir,
    nc_finish_reason_tool_calls_1367_ir, nc_grammar_argmax_block_idx_1368_ir,
    nc_grammar_fast_argmax_ok_1368_ir, nc_prefill_is_last_chunk_1387_ir,
    nc_prefix_copy_is_legacy_1387_ir, nc_prefix_exact_resend_eligible_1390_ir,
    nc_prefix_reuse_mode_1353_ir, nc_serve_budget_check_active_1387_ir,
    nc_serve_grammar_cand_valid_1387_ir, nc_serve_grammar_track_visible_1387_ir,
    nc_serve_max_new_clamped_1353_ir, nc_serve_prefix_pinned_eligible_1387_ir,
    nc_serve_save_prefix_eligible_1387_ir, nc_serve_take_one_1387_ir,
    nc_tekken_is_stop_tok_1285_ir, nc_tekken_text_nonempty_1387_ir,
    nc_tool_force_mode0_eligible_1513_ir, park_on_opening_divergence_1651_ir,
    serving_tool_choice_none_mask_active_1443_ir, serving_tools_allow_call_1443_ir,
};
use leansonic_core::generated_spec::{
    EXPPACK_PARK_MIN_TOKENS_1425_SSOT, NC_ARGMAX_BLOCKS_1368_SSOT, NC_CH_REASONING_1367_SSOT,
    NC_CH_VISIBLE_1367_SSOT, NC_MULTISLOT_LONG_PROMPT_TOK_1680_SSOT,
    NC_PREFIX_EXACT_RESEND_MAX_NON_MACRO_1390_SSOT, NC_TEKKEN_TOK_THINK_SSOT, NC_VOCAB_SSOT,
    PARK_OPENING_DIVERGENCE_CAP_1651_SSOT,
};
use leansonic_core::grammar::{AllowBitset, CompiledGrammar, SharedGrammarVocab};
use leansonic_core::nemochonk_gpu::mtp::NcRollbackMode;
use leansonic_core::nemochonk_gpu::tekken::{
    TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK_END,
};
use leansonic_core::nemochonk_gpu::{
    build_sparse_tile_table_1422, NcPrefixCopyMode, NemoChonkFullSessionSnapshot,
    NemoChonkGpuEngine, NemoChonkPinnedPrefixSlot, NemoChonkPrefixSnapshot,
};
use leansonic_core::serving::channel_dialects::{
    count_nvfp4_masked_pairs_and_empty_ctas, nc_grammar_nvfp4_sparse_tile_mode,
    TekkenChannelDecoder as NcChannelDecoder, TekkenDialect,
};
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, ServingBackend,
    ServingTurnPipeline, StreamDelta, ToolChoice,
};

fn nc_prefix_reuse_enabled() -> bool {
    std::env::var("LEANSONIC_NC_PREFIX_REUSE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Issue `#1513`: Per-request telemetry for NemoChonk tool-choice forcing fast paths
/// (Arm B: `mode 0` unconstrained thinking `1 KiB` block-max check; Arm C: `mode 2/4` 1-tile
/// sparse NVFP4 projection).
#[derive(Debug, Default, Clone, Copy)]
struct NcToolForceStats1513 {
    mode0_fast_hits: usize,
    mode0_fallbacks: usize,
    single_tile_hits: usize,
    full_read_steps: usize,
    d2h_bytes: u64,
    sel_ns: u64,
    named_span_ns: u64,
}

/// Issue `#1513`: Single-step forward + selection while `ToolChoiceEnforcer::is_forcing_active()`.
/// - `arm_mode == 0`: Arm A (baseline `forward_token(_, true)` + `1 MiB` `read_logits()`).
/// - `arm_mode == 1`: Arm B (`mode 0` `!forbid_thinking` `1 KiB` `block_vals` + `#1368` exponent guard).
/// - `arm_mode == 2`: Arm C (Arm B + `mode 2/4` single forced token `1`-tile sparse NVFP4 projection).
///
/// Branch is chosen BEFORE `forward_token` (strictly zero double-forward, `0-ULP` exact).
fn forward_and_select_tool_force_1513(
    gpu: &mut NemoChonkGpuEngine,
    enf: &leansonic_core::serving::ToolChoiceEnforcer,
    cur: u32,
    arm_mode: u8,
    stats: &mut NcToolForceStats1513,
) -> Result<u32, String> {
    let t_step0 = Instant::now();
    let mode = enf.step_mode();
    let forcing = enf.is_forcing_active();
    let single_tok = enf.forced_single_token();
    let conflict = single_tok.is_some_and(|id| enf.conflicts_with_forbid_thinking(id));

    // Arm C (`mode 2/4`, single forced token, no conflict): 1-tile sparse NVFP4 projection!
    if arm_mode >= 2 {
        if let Some((tile_arg, _)) =
            gpu.tool_force_single_tile_1513(true, forcing, mode, single_tok, conflict)
        {
            let _ = gpu.forward_token(cur, false)?;
            let ts0 = Instant::now();
            let (tok, d2h_b, ..) = gpu
                .grammar_sparse_tile_nvfp4_lmhead_argmax_u64(&tile_arg, 1, TOK_EOS, false, false)?;
            stats.sel_ns += ts0.elapsed().as_nanos() as u64;
            stats.named_span_ns += t_step0.elapsed().as_nanos() as u64;
            stats.single_tile_hits += 1;
            stats.d2h_bytes += d2h_b;
            return Ok(tok);
        }
    }

    // Standard forward with full logits (Arm A / Arm B / fallback)
    let next_raw = gpu.forward_token(cur, true)?.unwrap_or(TOK_EOS);
    if !forcing {
        return Ok(next_raw);
    }

    // Arm B (`mode 0`, unconstrained thinking): 1 KiB block-max + `#1368` exponent guard!
    if nc_tool_force_mode0_eligible_1513_ir(
        arm_mode >= 1,
        forcing,
        mode,
        enf.is_thinking_forbidden(),
    ) {
        let ts0 = Instant::now();
        let mut block_vals = [0.0_f32; NC_ARGMAX_BLOCKS_1368_SSOT];
        gpu.read_argmax_block_vals(&mut block_vals)?;
        stats.d2h_bytes += (NC_ARGMAX_BLOCKS_1368_SSOT * 4) as u64;
        let cand_u64 = next_raw as u64;
        let vocab_u64 = NC_VOCAB_SSOT as u64;
        if cand_u64 < vocab_u64 {
            let blk = nc_grammar_argmax_block_idx_1368_ir(cand_u64) as usize;
            let val_bits = block_vals[blk].to_bits() as u64;
            if nc_grammar_fast_argmax_ok_1368_ir(cand_u64, vocab_u64, true, val_bits) {
                stats.sel_ns += ts0.elapsed().as_nanos() as u64;
                stats.mode0_fast_hits += 1;
                return Ok(next_raw);
            }
        }
        stats.sel_ns += ts0.elapsed().as_nanos() as u64;
        stats.mode0_fallbacks += 1;
    }

    let ts0 = Instant::now();
    let mut logits = gpu.read_logits()?;
    let tok = enf.select_token_from_logits(&mut logits, TOK_EOS as usize) as u32;
    stats.sel_ns += ts0.elapsed().as_nanos() as u64;
    if mode == 2 || mode == 4 {
        stats.named_span_ns += t_step0.elapsed().as_nanos() as u64;
    }
    stats.full_read_steps += 1;
    stats.d2h_bytes += (logits.len() * 4) as u64;
    Ok(tok)
}

fn nc_prefix_exact_resend_enabled() -> bool {
    std::env::var("LEANSONIC_NC_PREFIX_EXACT_RESEND")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
        .unwrap_or(true)
}

#[inline]
fn req_is_unconstrained_greedy_1390(req: &GenerationRequest) -> bool {
    leansonic_core::serving::is_unconstrained_greedy_request(req)
}

fn nc_grammar_argmax_fast_enabled() -> bool {
    std::env::var("LEANSONIC_NC_GRAMMAR_ARGMAX_FAST")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

fn nc_grammar_gpu_masked_enabled() -> bool {
    std::env::var("LEANSONIC_NC_GRAMMAR_GPU_MASKED")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

fn nc_grammar_nvfp4_masked_enabled() -> bool {
    std::env::var("LEANSONIC_NC_GRAMMAR_NVFP4_MASKED")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    leansonic_core::serving::common_prefix_len(a, b)
}

/// Masked greedy argmax over FP32 logits `[NC_VOCAB]` using an already-fetched `AllowBitset`.
fn masked_argmax_with_allow(logits: &[f32], allow: &AllowBitset) -> u32 {
    leansonic_core::serving::masked_argmax_with_allow_or(logits, allow, TOK_EOS)
}

/// Issue `#1368` / `#1381` / `#1406` / `#1422`: Per-request telemetry for GPU argmax grammar
/// short-circuit, rejected-step GPU masked argmax, NVFP4 warp-skip (`#1406`), and 128 B sparse-tile
/// fused projection + argmax (`#1422`).
#[derive(Debug, Default, Clone, Copy)]
struct NcGrammarSelectStats {
    steps_n: usize,
    allowed_hits_h: usize,
    short_circuits_s: usize,
    gpu_masked_m: usize,
    nvfp4_masked_k: usize,
    sparse_tile_k: usize,
    sparse_tile_t_sum: u64,
    sparse_tile_table_ns: u64,
    sparse_tile_sel_ns: u64,
    masked_sel_ns: u64,
    gpu_event_ns: u64,
    kernel_launches: u64,
    nvfp4_pairs_sum: u64,
    nvfp4_empty_ctas_sum: u64,
    h2d_bytes: u64,
    d2h_bytes: u64,
    h2d_ns: u64,
    gpu_ns: u64,
    d2h_ns: u64,
    cpu_ns: u64,
}

/// Issue `#1368` / `#1381`: Grammar-constrained greedy selector consuming an ALREADY-fetched
/// `&AllowBitset` (so `cg.allow_bitset()` is computed at most ONCE per decode position).
fn select_token_with_grammar_allow(
    gpu: &NemoChonkGpuEngine,
    allow: &AllowBitset,
    gpu_cand: Option<u32>,
    fast_enabled: bool,
    gpu_masked_enabled: bool,
    stats: &mut NcGrammarSelectStats,
) -> Result<u32, String> {
    stats.steps_n += 1;
    if fast_enabled {
        if let Some(cand) = gpu_cand {
            let cand_u64 = cand as u64;
            let vocab_u64 = NC_VOCAB_SSOT as u64;
            if nc_serve_grammar_cand_valid_1387_ir(
                cand_u64,
                vocab_u64,
                allow.is_allowed(cand as usize),
            ) {
                stats.allowed_hits_h += 1;
                let td0 = Instant::now();
                let mut block_vals = [0.0_f32; NC_ARGMAX_BLOCKS_1368_SSOT];
                gpu.read_argmax_block_vals(&mut block_vals)?;
                stats.d2h_ns += td0.elapsed().as_nanos() as u64;
                stats.d2h_bytes += (NC_ARGMAX_BLOCKS_1368_SSOT * 4) as u64;
                let tc0 = Instant::now();
                let blk = nc_grammar_argmax_block_idx_1368_ir(cand_u64) as usize;
                let val_bits = block_vals[blk].to_bits() as u64;
                if nc_grammar_fast_argmax_ok_1368_ir(cand_u64, vocab_u64, true, val_bits) {
                    stats.cpu_ns += tc0.elapsed().as_nanos() as u64;
                    stats.short_circuits_s += 1;
                    return Ok(cand);
                }
                stats.cpu_ns += tc0.elapsed().as_nanos() as u64;
            }
        }
    }
    if gpu_masked_enabled {
        if let Some((tok, h2d_b, d2h_b, h2d_ns, gpu_ns, d2h_ns, cpu_ns)) =
            gpu.grammar_masked_argmax_u64(allow.as_u32_slice(), TOK_EOS)?
        {
            stats.gpu_masked_m += 1;
            stats.h2d_bytes += h2d_b;
            stats.d2h_bytes += d2h_b;
            stats.h2d_ns += h2d_ns;
            stats.gpu_ns += gpu_ns;
            stats.d2h_ns += d2h_ns;
            stats.cpu_ns += cpu_ns;
            return Ok(tok);
        }
    }
    let td0 = Instant::now();
    let logits = gpu.read_logits()?;
    stats.d2h_ns += td0.elapsed().as_nanos() as u64;
    stats.d2h_bytes += (logits.len() * 4) as u64;
    let tc0 = Instant::now();
    let tok = masked_argmax_with_allow(&logits, allow);
    stats.cpu_ns += tc0.elapsed().as_nanos() as u64;
    Ok(tok)
}

fn select_token_with_grammar(
    gpu: &NemoChonkGpuEngine,
    cg: &mut CompiledGrammar,
    gpu_cand: Option<u32>,
    fast_enabled: bool,
    gpu_masked_enabled: bool,
    stats: &mut NcGrammarSelectStats,
) -> Result<u32, String> {
    let allow = cg.allow_bitset();
    select_token_with_grammar_allow(
        gpu,
        allow,
        gpu_cand,
        fast_enabled,
        gpu_masked_enabled,
        stats,
    )
}

/// Issue `#1406` / `#1422`: Unified visible-step forward + grammar token selection shared between
/// production HTTP serving (`serve_nemochonk.rs`) and empirical `#1406` / `#1422` benchmarks.
///
/// `sparse_tile_mode`: `0` = Arm A (`#1406` 2-kernel), `1` = Arm B (`#1422` 128 B 1-kernel sparse
/// tile for `1 <= T <= 32`, falling back to `#1406` on `T == 0` / `T >= 33` / mismatch from the
/// exact same `x_buf`), `2` = Arm C (`#1406` + sparse-tile table build overhead control).
#[allow(clippy::too_many_arguments)]
fn forward_and_select_visible_grammar_token(
    gpu: &mut NemoChonkGpuEngine,
    cg: &mut CompiledGrammar,
    cur: u32,
    fast_enabled: bool,
    gpu_masked_enabled: bool,
    nvfp4_masked_enabled: bool,
    sparse_tile_mode: u8,
    force_all_warps: bool,
    measure_gpu_event: bool,
    stats: &mut NcGrammarSelectStats,
) -> Result<(u32, usize, usize, bool, bool, usize), String> {
    use leansonic_core::generated_spec::{
        NC_SPARSE_TILE_MAX_TILES_1422_SSOT, NC_SPARSE_TILE_NUM_TILES_1422_SSOT,
    };

    let tc0 = Instant::now();
    let allow = cg.allow_bitset();
    let allow_words = allow.as_u32_slice();
    let (active_pairs, empty_ctas) = if nvfp4_masked_enabled && gpu.is_output_weight_nvfp4() {
        count_nvfp4_masked_pairs_and_empty_ctas(allow_words)
    } else {
        (0, 0)
    };
    let count_ns = tc0.elapsed().as_nanos() as u64;

    if gpu.nvfp4_masked_lmhead_eligible(allow_words.len(), active_pairs, nvfp4_masked_enabled) {
        let _ = gpu.forward_token(cur, false)?;
        let non_empty_tiles = NC_SPARSE_TILE_NUM_TILES_1422_SSOT.saturating_sub(empty_ctas);
        let want_table = (sparse_tile_mode == 1 || sparse_tile_mode == 2)
            && !force_all_warps
            && (1..=NC_SPARSE_TILE_MAX_TILES_1422_SSOT).contains(&non_empty_tiles);

        let mut table_ns = 0u64;
        if want_table {
            let tt0 = Instant::now();
            let built = build_sparse_tile_table_1422(allow_words);
            table_ns = tt0.elapsed().as_nanos() as u64;
            stats.sparse_tile_table_ns += table_ns;

            if sparse_tile_mode == 1 {
                if let Some((tile_arg, built_tiles)) = built {
                    if gpu.nvfp4_sparse_tile_eligible(
                        allow_words.len(),
                        active_pairs,
                        empty_ctas,
                        built_tiles,
                        true,
                        nvfp4_masked_enabled,
                        true,
                        force_all_warps,
                    ) {
                        let (tok, d2h_b, wait_ns, d2h_ns, cpu_ns, gpu_ev_ns) = gpu
                            .grammar_sparse_tile_nvfp4_lmhead_argmax_u64(
                                &tile_arg,
                                built_tiles,
                                TOK_EOS,
                                measure_gpu_event,
                                measure_gpu_event,
                            )?;
                        let sel_ns = table_ns + wait_ns + d2h_ns + cpu_ns;
                        stats.steps_n += 1;
                        stats.nvfp4_masked_k += 1;
                        stats.sparse_tile_k += 1;
                        stats.sparse_tile_t_sum += built_tiles as u64;
                        stats.sparse_tile_sel_ns += sel_ns;
                        stats.gpu_event_ns += gpu_ev_ns;
                        stats.kernel_launches += 1;
                        stats.nvfp4_pairs_sum += active_pairs as u64;
                        stats.nvfp4_empty_ctas_sum += empty_ctas as u64;
                        stats.d2h_bytes += d2h_b;
                        stats.gpu_ns += wait_ns;
                        stats.d2h_ns += d2h_ns;
                        stats.cpu_ns += count_ns + table_ns + cpu_ns;
                        return Ok((tok, active_pairs, empty_ctas, true, true, built_tiles));
                    }
                }
            }
        }

        let (tok, h2d_b, d2h_b, h2d_ns, gpu_ns, d2h_ns, cpu_ns) =
            gpu.grammar_masked_nvfp4_lmhead_argmax_u64(allow_words, TOK_EOS, force_all_warps)?;
        stats.steps_n += 1;
        stats.nvfp4_masked_k += 1;
        stats.masked_sel_ns += table_ns + h2d_ns + gpu_ns + d2h_ns + cpu_ns;
        stats.kernel_launches += 2;
        stats.nvfp4_pairs_sum += active_pairs as u64;
        stats.nvfp4_empty_ctas_sum += empty_ctas as u64;
        stats.h2d_bytes += h2d_b;
        stats.d2h_bytes += d2h_b;
        stats.h2d_ns += h2d_ns;
        stats.gpu_ns += gpu_ns;
        stats.d2h_ns += d2h_ns;
        stats.cpu_ns += count_ns + table_ns + cpu_ns;
        return Ok((tok, active_pairs, empty_ctas, true, false, non_empty_tiles));
    }

    let next_cand = gpu.forward_token(cur, true)?;
    let tok = select_token_with_grammar_allow(
        gpu,
        allow,
        next_cand,
        fast_enabled,
        gpu_masked_enabled,
        stats,
    )?;
    stats.cpu_ns += count_ns;
    Ok((tok, active_pairs, empty_ctas, false, false, 0))
}

fn nc_exppack_enabled() -> bool {
    leansonic_core::prefix_park::exppack_kv_enabled()
}

/// Issue `#1425` / `#1527` Phase 2: Delegated directly to shared `UnifiedPrefixParkPool`.
type NcSessionParkPool =
    leansonic_core::prefix_park::UnifiedPrefixParkPool<NemoChonkFullSessionSnapshot>;

struct NcPrefixCache {
    /// Tokens currently materialized in live GPU KV + GDP buffers (`0..cur_pos`).
    live_tokens: Vec<u32>,
    /// Legacy Arm A pageable snapshot fallback (`31,672,320 B`, used when mode=LegacySync or pin fails).
    prompt_snap: Option<NemoChonkPrefixSnapshot>,
    /// Issue `#1385`: Single reusable pinned-host slot (`31,672,320 B`, `+0 B` VRAM) for Arms B & C.
    pinned_slot: NemoChonkPinnedPrefixSlot,
    /// Issue `#1390`: Monotonic KV generation bumped on every cold prefill / reset / restore error.
    engine_gen: u64,
    /// Issue `#1425`: Bounded LRU multi-session Host-RAM `PromptParkPool` for `A -> B -> A` reuse.
    park_pool: NcSessionParkPool,
}

impl NcPrefixCache {
    fn new() -> Self {
        Self {
            live_tokens: Vec::new(),
            prompt_snap: None,
            pinned_slot: NemoChonkPinnedPrefixSlot::new(),
            engine_gen: 0,
            park_pool: NcSessionParkPool::new(
                leansonic_core::sticky_slot::resolve_prompt_park_budget_bytes(None),
            ),
        }
    }

    fn invalidate_live(&mut self) {
        self.live_tokens.clear();
    }

    /// Issue `#1390`: Check Lean 4 `nc_prefix_exact_resend_eligible_1390_ir` for exact-length
    /// (`delta == 0`) resend reuse from a cold-originated valid `#1385/#1386` pinned slot.
    /// Strictly gated to full-resident (`!is_offloaded`) non-macro (`prompt_len <= 127`) prompts
    /// where independent cold AA/BB/AB is empirically verified `0-ULP` bit-exact.
    #[allow(clippy::too_many_arguments)]
    fn exact_resend_first_tok(
        &self,
        prompt_ids: &[u32],
        lcp_live: usize,
        cur_pos: usize,
        allow_reuse: bool,
        allow_exact_resend: bool,
        is_resident: bool,
        copy_mode: NcPrefixCopyMode,
        use_mtp_for_req: bool,
        req_unconstrained_greedy: bool,
        max_det_len: usize,
    ) -> Option<u32> {
        let slot = &self.pinned_slot;
        let saved_first = slot.first_tok?;
        let prompt_len = prompt_ids.len();
        let mtp_aligned = slot.mtp_enabled == use_mtp_for_req
            && (!use_mtp_for_req || slot.mtp_kv_pos.saturating_add(1) == prompt_len);
        let eligible = nc_prefix_exact_resend_eligible_1390_ir(
            allow_reuse
                && allow_exact_resend
                && is_resident
                && copy_mode != NcPrefixCopyMode::LegacySync,
            slot.valid && slot.from_cold && slot.prev_completed_ok,
            slot.tokens == prompt_ids && slot.engine_gen == self.engine_gen,
            slot.unconstrained_greedy && req_unconstrained_greedy,
            mtp_aligned,
            prompt_len as u64,
            slot.pos as u64,
            lcp_live as u64,
            cur_pos as u64,
            saved_first as u64,
            max_det_len as u64,
        );
        if eligible {
            Some(saved_first)
        } else {
            None
        }
    }

    fn snap_pos_for(&self, prompt_ids: &[u32]) -> usize {
        if nc_serve_prefix_pinned_eligible_1387_ir(self.pinned_slot.valid, false)
            && common_prefix_len(&self.pinned_slot.tokens, prompt_ids) >= self.pinned_slot.pos
        {
            return self.pinned_slot.pos;
        }
        self.prompt_snap
            .as_ref()
            .filter(|s| common_prefix_len(&s.tokens, prompt_ids) >= s.pos)
            .map_or(0, |s| s.pos)
    }

    fn restore_into(
        &mut self,
        gpu: &mut NemoChonkGpuEngine,
        copy_mode: NcPrefixCopyMode,
    ) -> Result<usize, String> {
        if nc_serve_prefix_pinned_eligible_1387_ir(
            self.pinned_slot.valid,
            copy_mode == NcPrefixCopyMode::LegacySync,
        ) {
            let rlen = self.pinned_slot.pos;
            gpu.restore_prefix_from_slot(&self.pinned_slot, copy_mode, false)?;
            self.pinned_slot.bind_live_gpu(
                gpu.gpu_state_gen(),
                gpu.ssm_parity(),
                gpu.gdp_buffer_ptr_digest(),
            );
            return Ok(rlen);
        }
        if let Some(ref snap) = self.prompt_snap {
            let rlen = snap.pos;
            gpu.restore_prefix_snapshot(snap)?;
            return Ok(rlen);
        }
        Err("no valid prefix snapshot available for Mode 2 restore".to_string())
    }

    fn save_from(
        &mut self,
        gpu: &NemoChonkGpuEngine,
        prompt_ids: &[u32],
        copy_mode: NcPrefixCopyMode,
    ) {
        let mode_code = match copy_mode {
            NcPrefixCopyMode::LegacySync => 0u64,
            NcPrefixCopyMode::PinnedAsync => 1u64,
            NcPrefixCopyMode::PinnedBatch => 2u64,
        };
        if nc_prefix_copy_is_legacy_1387_ir(mode_code) {
            self.pinned_slot.invalidate();
            self.prompt_snap = gpu.snapshot_prefix_state(prompt_ids).ok();
            return;
        }
        // Hide legacy snap before updating pinned slot so old generations never leak on failure.
        self.prompt_snap = None;
        if gpu
            .snapshot_prefix_into_slot(&mut self.pinned_slot, prompt_ids, copy_mode, false)
            .is_err()
        {
            // Pin/transfer failed -> fail-closed invalidate pinned slot and fall back cleanly to Arm A!
            self.pinned_slot.invalidate();
            self.prompt_snap = gpu.snapshot_prefix_state(prompt_ids).ok();
        }
    }
}

enum NemoChonkBackendInner1680 {
    Single(Box<Mutex<(NemoChonkGpuEngine, NcPrefixCache)>>),
    Batched(NcBatchSchedulerHandle1680),
}

pub struct NemoChonkServingBackend {
    inner: NemoChonkBackendInner1680,
    tok: TekkenTokenizer,
    grammar_vocab: Arc<SharedGrammarVocab>,
    script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
    default_script_filter: leansonic_core::serving::ScriptFilterMode,
    device_name: String,
    max_ctx: usize,
    max_slots: usize,
    spec_enabled: bool,
    default_effort: String,
}

impl NemoChonkServingBackend {
    pub fn new(
        gpu: NemoChonkGpuEngine,
        tok: TekkenTokenizer,
        default_effort: String,
        spec_enabled: bool,
    ) -> Self {
        let vocab_size = tok.vocab_size().min(NC_VOCAB_SSOT);
        let grammar_vocab = Arc::new(SharedGrammarVocab::from_vocab_with_special_mask(
            vocab_size,
            |id| tok.is_special_token(id),
            |id| id == TOK_EOS,
            |id| tok.decode_token_bytes(id),
        ));
        let device_name = gpu.device_name().to_string();
        let max_ctx = gpu.max_ctx();
        let max_slots = gpu.max_slots();
        let has_mtp = gpu.has_native_mtp();
        let tok_for_sched = tok.clone();
        let inner = if max_slots > 1 {
            NemoChonkBackendInner1680::Batched(spawn_nc_batch_scheduler_1680(gpu, tok_for_sched))
        } else {
            NemoChonkBackendInner1680::Single(Box::new(Mutex::new((gpu, NcPrefixCache::new()))))
        };
        Self {
            inner,
            tok,
            grammar_vocab,
            script_bitsets: Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new()),
            default_script_filter: leansonic_core::serving::ScriptFilterMode::Off,
            device_name,
            max_ctx,
            max_slots,
            spec_enabled: spec_enabled && has_mtp,
            default_effort,
        }
    }

    pub fn with_script_filter(mut self, mode: leansonic_core::serving::ScriptFilterMode) -> Self {
        self.default_script_filter = mode;
        self.script_bitsets.prewarm_for_mode(
            mode,
            NC_VOCAB_SSOT,
            |id| id < 1000,
            |id| self.tok.decode_token_bytes(id),
        );
        self
    }

    fn encode_request_turns(&self, req: &GenerationRequest) -> (Vec<u32>, String) {
        let effort = if req.thinking_disabled() {
            "off".to_string()
        } else {
            req.reasoning_effort
                .clone()
                .unwrap_or_else(|| self.default_effort.clone())
        };
        let structured = req.structured_turns();
        let ids = if !nc_tekken_text_nonempty_1387_ir(structured.len() as u64) {
            self.tok.encode_chat_prompt(&req.prompt, &effort)
        } else {
            self.tok.encode_chat_turns_structured(
                &structured,
                &req.tools,
                req.tool_choice.as_ref(),
                &effort,
            )
        };
        (ids, effort)
    }
}

impl ServingBackend for NemoChonkServingBackend {
    fn backend_label(&self) -> String {
        if self.max_slots > 1 {
            format!(
                "blackwell-gpu:{} (nemochonk-nano-95b-a7b-preview, seqs={}, mtp={})",
                self.device_name, self.max_slots, self.spec_enabled
            )
        } else {
            format!(
                "blackwell-gpu:{} (nemochonk-nano-95b-a7b-preview, mtp={})",
                self.device_name, self.spec_enabled
            )
        }
    }

    fn model_ids(&self) -> Vec<String> {
        vec![
            "nemochonk-nano-95b-a7b-preview".to_string(),
            "mistral-5-nano".to_string(),
        ]
    }

    fn supports_response_format_grammar(&self) -> bool {
        true
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(
            req,
            slot_id,
            Arc::new(AtomicBool::new(false)),
            &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    on_delta(s);
                }
            },
        )
    }

    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let (prompt_ids, _effort) = self.encode_request_turns(req);
        let prompt_len = prompt_ids.len();
        let max_new = nc_serve_max_new_clamped_1353_ir(
            req.max_tokens as u64,
            self.max_ctx as u64,
            prompt_len as u64,
        ) as usize;
        if !nc_cursor_has_more_1387_ir(0, max_new as u64) {
            return Err(format!(
                "prompt_tokens ({prompt_len}) exceeds server max_ctx ({})",
                self.max_ctx
            ));
        }

        let (mut grammar, mut rf_arbiter) =
            leansonic_core::serving::compile_request_response_format_1730(
                req,
                &self.grammar_vocab,
                vec![TOK_EOS],
                256,
            );
        let tool_choice_none = matches!(req.tool_choice, Some(ToolChoice::None));
        let tools_active =
            serving_tools_allow_call_1443_ir(!req.tools.is_empty(), tool_choice_none);
        let suppress_tool_call_tok =
            serving_tool_choice_none_mask_active_1443_ir(!req.tools.is_empty(), tool_choice_none);
        let forced_tool_choice = tools_active
            && matches!(
                req.tool_choice,
                Some(ToolChoice::Required | ToolChoice::NamedFunction(_))
            );
        let tool_enforcer_opt = if forced_tool_choice {
            let forced_prefix = match req.tool_choice.as_ref() {
                Some(ToolChoice::NamedFunction(name)) => {
                    let mut p =
                        vec![leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS as usize];
                    p.extend(
                        self.tok
                            .encode_ordinary(name)
                            .into_iter()
                            .map(|t| t as usize),
                    );
                    p.push(leansonic_core::nemochonk_gpu::tekken::TOK_ARGS as usize);
                    p
                }
                _ => Vec::new(),
            };
            Some(
                leansonic_core::serving::ToolChoiceEnforcer::new(
                    req.tool_choice.clone(),
                    vec![leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS as usize],
                    false,
                    Some(TOK_THINK_END as usize),
                    forced_prefix,
                )
                .with_thinking_guard(
                    req.thinking_disabled(),
                    vec![leansonic_core::nemochonk_gpu::tekken::TOK_THINK as usize],
                ),
            )
        } else {
            None
        };
        let mut turn_pipe = ServingTurnPipeline::with_optional_controls(
            TekkenDialect::new(
                false,
                leansonic_core::nemochonk_gpu::tekken::TOK_THINK,
                TOK_THINK_END,
            ),
            req.reasoning_budget_tokens,
            tool_enforcer_opt,
            req.thinking_disabled(),
            max_new,
            Some(Arc::clone(&cancel)),
        );
        let mut turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
            self.default_script_filter,
            req,
            &self.script_bitsets,
            NC_VOCAB_SSOT,
            |id| id < 1000,
            |id| self.tok.decode_token_bytes(id),
        );
        let sf_enabled = turn_sf.is_enabled();
        let use_step_loop = grammar.is_some()
            || req.reasoning_budget_tokens.is_some()
            || suppress_tool_call_tok
            || turn_pipe.tool_enforcer_ref().is_some();
        let use_mtp_for_req = self.spec_enabled && !use_step_loop;

        let gpu_mtx = match &self.inner {
            NemoChonkBackendInner1680::Batched(ref sched) => {
                return self.generate_stream_batched_1680(
                    sched,
                    req,
                    prompt_ids,
                    max_new,
                    grammar,
                    rf_arbiter,
                    turn_sf,
                    tools_active,
                    suppress_tool_call_tok,
                    turn_pipe,
                    cancel,
                    t0,
                    on_event,
                );
            }
            NemoChonkBackendInner1680::Single(ref mtx) => mtx,
        };

        let mut guard = gpu_mtx
            .lock()
            .map_err(|_| "NemoChonkGpuEngine mutex poisoned".to_string())?;
        let (gpu, cache) = &mut *guard;
        gpu.bind_cuda_ctx()?;

        // Issue #1353 / #1385 / #1390: Check exact-length resend (delta=0) BEFORE Mode 0/1/2.
        let allow_reuse = nc_prefix_reuse_enabled();
        let allow_exact_resend = nc_prefix_exact_resend_enabled();
        let copy_mode = NcPrefixCopyMode::from_env();
        let req_unconstrained_greedy = req_is_unconstrained_greedy_1390(req)
            && !sf_enabled
            && !suppress_tool_call_tok
            && turn_pipe.tool_enforcer_ref().is_none();
        let lcp_live = common_prefix_len(&cache.live_tokens, &prompt_ids);
        let exact_resend_cand = cache.exact_resend_first_tok(
            &prompt_ids,
            lcp_live,
            gpu.current_pos(),
            allow_reuse,
            allow_exact_resend,
            !gpu.is_offloaded(),
            copy_mode,
            use_mtp_for_req,
            req_unconstrained_greedy,
            NC_PREFIX_EXACT_RESEND_MAX_NON_MACRO_1390_SSOT,
        );

        // Issue #1568: Consume and clear the single-use live-GPU reuse latch BEFORE any branch.
        let prev_live_reusable = cache.pinned_slot.take_live_gdp_reusable();

        let (reuse_len, first_tok, exact_resend_hit, from_cold) = if let Some(saved_first) =
            exact_resend_cand
        {
            // Fail-closed: clear prev_completed_ok while executing; re-publish ONLY on clean finish.
            cache.pinned_slot.mark_prev_completed_ok(false);
            let can_skip_h2d = nc_exact_resend_live_gdp_skip_eligible_1568_ir(
                allow_exact_resend && !use_step_loop,
                prev_live_reusable,
                gpu.gpu_state_gen(),
                cache.pinned_slot.live_gpu_gen,
                gpu.current_pos() as u64,
                cache.pinned_slot.pos as u64,
                cache.live_tokens == prompt_ids,
                gpu.mtp_kv_pos() == cache.pinned_slot.mtp_kv_pos,
                gpu.pending_mtp_empty(),
                gpu.ssm_parity() == cache.pinned_slot.live_ssm_parity
                    && gpu.gdp_buffer_ptr_digest() == cache.pinned_slot.live_gdp_ptr_digest,
                gpu.prompt_history_eq(&cache.pinned_slot.prompt_history),
            );
            let restore_res = if can_skip_h2d {
                gpu.reuse_live_prefix_from_slot(&cache.pinned_slot)
                    .or_else(|_| cache.restore_into(gpu, copy_mode))
            } else {
                cache.restore_into(gpu, copy_mode)
            };
            match restore_res {
                Ok(rlen) if nc_prefill_is_last_chunk_1387_ir(rlen as u64, prompt_len as u64) => {
                    (rlen, saved_first, true, false)
                }
                _ => {
                    // Restore failure -> discard partial state, bump generation, fall back to cold prefill.
                    cache.invalidate_live();
                    cache.pinned_slot.invalidate();
                    cache.prompt_snap = None;
                    cache.engine_gen = cache.engine_gen.wrapping_add(1);
                    let tok = if use_mtp_for_req {
                        gpu.prefill_tokens_with_mtp(&prompt_ids)?
                    } else {
                        gpu.prefill_tokens(&prompt_ids)?
                    };
                    (0, tok, false, true)
                }
            }
        } else {
            let snap_pos = cache.snap_pos_for(&prompt_ids);
            let mode = nc_prefix_reuse_mode_1353_ir(
                lcp_live as u64,
                gpu.current_pos() as u64,
                snap_pos as u64,
                prompt_len as u64,
                allow_reuse,
            );
            // Issue `#1651` (`Strata#12277`, `#12260`): Check `park_pool` read-only across ALL
            // non-exact modes so:
            // 1. A longer parked session wins over a short shared opening (`mode == 1/2`),
            // 2. An opening-only side request parks the live long conversation BEFORE GPU mutation,
            // 3. Combined `pool_used + pinned_restore + outgoing_snap <= budget_bytes` is enforced
            //    BEFORE allocating `snapshot_full_session_state`.
            let direct_reuse_len = match mode {
                1 => lcp_live,
                2 => snap_pos,
                _ => 0,
            };
            let popped_for_restore = if allow_reuse {
                let peeked = cache.park_pool.peek_longest_strict_prefix(&prompt_ids);
                let will_pop_parked = peeked.is_some_and(|(plen, _)| plen > direct_reuse_len);
                let live_len = cache.live_tokens.len();
                let leaves_conversation = park_on_opening_divergence_1651_ir(
                    live_len as u64,
                    direct_reuse_len as u64,
                    EXPPACK_PARK_MIN_TOKENS_1425_SSOT as u64,
                    PARK_OPENING_DIVERGENCE_CAP_1651_SSOT as u64,
                );
                let should_park_live = live_len >= EXPPACK_PARK_MIN_TOKENS_1425_SSOT
                    && cache.park_pool.budget_bytes() > 0
                    && gpu.current_pos() == live_len
                    && (will_pop_parked || leaves_conversation);
                if will_pop_parked || should_park_live {
                    let popped = if will_pop_parked {
                        cache.park_pool.pop_longest_strict_prefix(&prompt_ids)
                    } else {
                        None
                    };
                    let pinned_restore_bytes = popped.as_ref().map_or(0, |(_, s)| s.stored_bytes);
                    if should_park_live {
                        let est_snap_bytes = gpu.estimate_full_session_snapshot_bytes();
                        if cache.park_pool.evict_for_pinned_and_incoming(
                            &cache.live_tokens,
                            0,
                            pinned_restore_bytes,
                            est_snap_bytes,
                        ) {
                            if let Ok(full_snap) = gpu.snapshot_full_session_state(
                                &cache.live_tokens,
                                nc_exppack_enabled(),
                            ) {
                                let prev_toks = std::mem::take(&mut cache.live_tokens);
                                let _ = cache.park_pool.park_with_pinned_budget(
                                    prev_toks,
                                    full_snap,
                                    pinned_restore_bytes,
                                );
                            }
                        }
                    }
                    popped
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((pop_toks, pop_snap)) = popped_for_restore {
                cache.invalidate_live();
                cache.engine_gen = cache.engine_gen.wrapping_add(1);
                let restore_ok = gpu.restore_full_session_state(&pop_snap).is_ok();
                drop(pop_snap);
                if restore_ok {
                    let rlen = pop_toks.len();
                    let delta = &prompt_ids[rlen..];
                    let tok = gpu.prefill_delta_tokens(delta, use_mtp_for_req)?;
                    (rlen, tok, false, false)
                } else {
                    let tok = if use_mtp_for_req {
                        gpu.prefill_tokens_with_mtp(&prompt_ids)?
                    } else {
                        gpu.prefill_tokens(&prompt_ids)?
                    };
                    (0, tok, false, true)
                }
            } else {
                match mode {
                    1 => {
                        // Mode 1: Exact in-place continuation (live KV + GDP already at `lcp_live`)
                        let delta = &prompt_ids[lcp_live..];
                        let tok = gpu.prefill_delta_tokens(delta, use_mtp_for_req)?;
                        (lcp_live, tok, false, false)
                    }
                    2 => {
                        // Mode 2: Restore 30.205 MiB host GDP snapshot (Arm A/B/C) + retain 8-layer DSA KV in VRAM!
                        // On restore error, invalidate partial state and safely fall back to cold prefill.
                        match cache.restore_into(gpu, copy_mode) {
                            Ok(rlen) => {
                                let delta = &prompt_ids[rlen..];
                                let tok = gpu.prefill_delta_tokens(delta, use_mtp_for_req)?;
                                (rlen, tok, false, false)
                            }
                            Err(_) => {
                                cache.invalidate_live();
                                cache.pinned_slot.invalidate();
                                cache.prompt_snap = None;
                                cache.engine_gen = cache.engine_gen.wrapping_add(1);
                                let tok = if use_mtp_for_req {
                                    gpu.prefill_tokens_with_mtp(&prompt_ids)?
                                } else {
                                    gpu.prefill_tokens(&prompt_ids)?
                                };
                                (0, tok, false, true)
                            }
                        }
                    }
                    _ => {
                        cache.invalidate_live();
                        cache.engine_gen = cache.engine_gen.wrapping_add(1);
                        let tok = if use_mtp_for_req {
                            gpu.prefill_tokens_with_mtp(&prompt_ids)?
                        } else {
                            gpu.prefill_tokens(&prompt_ids)?
                        };
                        (0, tok, false, true)
                    }
                }
            }
        };

        // Snapshot prompt-end GDP state (`31,672,320 B`, `+0 B` VRAM) for subsequent turns;
        // skipped completely (`0` D2H) on `#1390` exact-resend hits because the slot is already identical!
        if nc_serve_save_prefix_eligible_1387_ir(allow_reuse, exact_resend_hit, false) {
            cache.save_from(gpu, &prompt_ids, copy_mode);
            cache.pinned_slot.publish_exact_resend_meta(
                first_tok,
                from_cold,
                use_mtp_for_req,
                req_unconstrained_greedy,
                cache.engine_gen,
            );
        }

        let tok_tool_calls = self.tok.tok_tool_calls();
        let mut ch_dec = NcChannelDecoder::new_with_tools(
            tools_active,
            tok_tool_calls,
            self.tok.tok_args(),
            &req.tools,
        );
        let mut all_generated: Vec<u32> = Vec::with_capacity(max_new.min(4096));
        let tok_ref = &self.tok;

        let hit_stop = if use_step_loop {
            let grammar_fast = nc_grammar_argmax_fast_enabled();
            let grammar_gpu_masked = nc_grammar_gpu_masked_enabled();
            let grammar_nvfp4_masked = nc_grammar_nvfp4_masked_enabled();
            let grammar_sparse_tile = nc_grammar_nvfp4_sparse_tile_mode(gpu.is_offloaded());
            let mut grammar_stats = NcGrammarSelectStats::default();
            let mut cur = if turn_pipe.is_tool_forcing_active() {
                let mut logits = gpu.read_logits()?;
                turn_pipe
                    .select_forced_token_from_logits(&mut logits, TOK_EOS as usize)
                    .unwrap_or(first_tok)
            } else if let Some(ref mut cg) = grammar {
                if rf_arbiter.unions_tool_opener(false, false) {
                    let logits = gpu.read_logits()?;
                    let base_bs = rf_arbiter
                        .effective_allow_bitset(cg, false, false, &[tok_tool_calls])
                        .unwrap();
                    let eff_bs = match turn_sf.active_bitset() {
                        Some(sf_bs) => base_bs.intersect_if_nonempty(sf_bs),
                        None => base_bs,
                    };
                    let chosen = masked_argmax_with_allow(&logits, &eff_bs);
                    let _ = turn_sf.observe_emitted_token(
                        chosen,
                        |id| id < 1000,
                        |id| tok_ref.decode_token_bytes(id),
                    );
                    chosen
                } else {
                    select_token_with_grammar(
                        gpu,
                        cg,
                        Some(first_tok),
                        grammar_fast,
                        grammar_gpu_masked,
                        &mut grammar_stats,
                    )?
                }
            } else if suppress_tool_call_tok && first_tok == tok_tool_calls {
                let mut logits = gpu.read_logits()?;
                leansonic_core::serving::mask_logits_for_tool_choice_none(
                    &mut logits,
                    Some(&ToolChoice::None),
                    &[tok_tool_calls as usize],
                );
                argmax_nc_f32(&logits)
            } else if sf_enabled {
                turn_sf.filter_and_observe_token(
                    first_tok,
                    TOK_EOS,
                    |id| id < 1000,
                    |id| tok_ref.decode_token_bytes(id),
                    || {
                        if gpu.logits_valid() {
                            gpu.read_logits()
                        } else {
                            gpu.compute_row_logits_from_x_buf(0)
                        }
                    },
                )?
            } else {
                first_tok
            };
            let mut stopped = false;
            while nc_cursor_has_more_1387_ir(all_generated.len() as u64, max_new as u64) {
                if turn_pipe.is_cancelled() {
                    break;
                }
                if nc_tekken_is_stop_tok_1285_ir(cur as u64) {
                    stopped = true;
                    break;
                }
                // Check reasoning budget when inside `[THINK]`
                if nc_serve_budget_check_active_1387_ir(
                    ch_dec.in_reasoning(),
                    cur as u64,
                    req.reasoning_budget_tokens.is_some() || turn_pipe.reasoning_watch.is_enabled(),
                ) {
                    let cur_bytes = tok_ref.decode_token_bytes(cur);
                    let (take, close_now) =
                        turn_pipe.accept_thinking_step_with_watch_1755(cur, cur_bytes);
                    if close_now {
                        if nc_serve_take_one_1387_ir(take as u64) {
                            ch_dec.push_tok(cur, tok_ref, &mut all_generated, on_event);
                            if !nc_cursor_has_more_1387_ir(
                                all_generated.len() as u64,
                                max_new as u64,
                            ) {
                                break;
                            }
                            let _ = gpu.forward_token(cur, false)?;
                        }
                        // Inject `TOK_THINK_END` to force immediate visible answer
                        ch_dec.push_tok(TOK_THINK_END, tok_ref, &mut all_generated, on_event);
                        if !nc_cursor_has_more_1387_ir(all_generated.len() as u64, max_new as u64) {
                            break;
                        }
                        let after_think_cand = gpu.forward_token(TOK_THINK_END, true)?;
                        cur = if turn_pipe.is_tool_forcing_active() {
                            let mut logits = gpu.read_logits()?;
                            turn_pipe
                                .select_forced_token_from_logits(&mut logits, TOK_EOS as usize)
                                .unwrap_or_else(|| after_think_cand.unwrap_or(TOK_EOS))
                        } else if let Some(ref mut cg) = grammar {
                            if rf_arbiter.unions_tool_opener(false, false) {
                                let logits = gpu.read_logits()?;
                                let base_bs = rf_arbiter
                                    .effective_allow_bitset(cg, false, false, &[tok_tool_calls])
                                    .unwrap();
                                let eff_bs = match turn_sf.active_bitset() {
                                    Some(sf_bs) => base_bs.intersect_if_nonempty(sf_bs),
                                    None => base_bs,
                                };
                                let chosen = masked_argmax_with_allow(&logits, &eff_bs);
                                let _ = turn_sf.observe_emitted_token(
                                    chosen,
                                    |id| id < 1000,
                                    |id| tok_ref.decode_token_bytes(id),
                                );
                                chosen
                            } else {
                                select_token_with_grammar(
                                    gpu,
                                    cg,
                                    after_think_cand,
                                    grammar_fast,
                                    grammar_gpu_masked,
                                    &mut grammar_stats,
                                )?
                            }
                        } else {
                            after_think_cand.unwrap_or(TOK_EOS)
                        };
                        continue;
                    }
                }
                let track_vis =
                    nc_serve_grammar_track_visible_1387_ir(ch_dec.in_reasoning(), cur as u64);
                rf_arbiter.observe_committed_token(
                    &mut grammar,
                    cur,
                    !track_vis,
                    &[tok_tool_calls],
                );
                ch_dec.push_tok(cur, tok_ref, &mut all_generated, on_event);
                turn_pipe.dialect.in_thinking = ch_dec.in_reasoning();
                turn_pipe.observe_tool_token(cur);
                if !nc_cursor_has_more_1387_ir(all_generated.len() as u64, max_new as u64) {
                    break;
                }
                let tool_forcing_now = turn_pipe
                    .tool_enforcer_ref()
                    .is_some_and(|enf| enf.is_forcing_active());
                cur = if tool_forcing_now {
                    let enf = turn_pipe.tool_enforcer_ref().unwrap();
                    let arm_mode =
                        if req.reasoning_budget_tokens.is_none() && !suppress_tool_call_tok {
                            2u8
                        } else {
                            0u8
                        };
                    let mut tf_stats = NcToolForceStats1513::default();
                    forward_and_select_tool_force_1513(gpu, enf, cur, arm_mode, &mut tf_stats)?
                } else if let Some(ref mut cg) = grammar {
                    if !ch_dec.in_reasoning() {
                        if rf_arbiter.unions_tool_opener(false, false) {
                            let _ = gpu.forward_token(cur, true)?;
                            let logits = gpu.read_logits()?;
                            let base_bs = rf_arbiter
                                .effective_allow_bitset(cg, false, false, &[tok_tool_calls])
                                .unwrap();
                            let eff_bs = match turn_sf.active_bitset() {
                                Some(sf_bs) => base_bs.intersect_if_nonempty(sf_bs),
                                None => base_bs,
                            };
                            let chosen = masked_argmax_with_allow(&logits, &eff_bs);
                            let _ = turn_sf.observe_emitted_token(
                                chosen,
                                |id| id < 1000,
                                |id| tok_ref.decode_token_bytes(id),
                            );
                            chosen
                        } else {
                            let (tok, ..) = forward_and_select_visible_grammar_token(
                                gpu,
                                cg,
                                cur,
                                grammar_fast,
                                grammar_gpu_masked,
                                grammar_nvfp4_masked,
                                grammar_sparse_tile,
                                false,
                                false,
                                &mut grammar_stats,
                            )?;
                            tok
                        }
                    } else {
                        gpu.forward_token(cur, true)?.unwrap_or(TOK_EOS)
                    }
                } else {
                    let next_raw = gpu.forward_token(cur, true)?.unwrap_or(TOK_EOS);
                    if suppress_tool_call_tok && next_raw == tok_tool_calls {
                        let mut logits = gpu.read_logits()?;
                        leansonic_core::serving::mask_logits_for_tool_choice_none(
                            &mut logits,
                            Some(&ToolChoice::None),
                            &[tok_tool_calls as usize],
                        );
                        if let Some(sf_bs) = turn_sf.active_bitset() {
                            sf_bs.apply_to_logits(&mut logits);
                        }
                        let chosen = argmax_nc_f32(&logits);
                        let _ = turn_sf.observe_emitted_token(
                            chosen,
                            |id| id < 1000,
                            |id| tok_ref.decode_token_bytes(id),
                        );
                        chosen
                    } else if sf_enabled {
                        turn_sf.filter_and_observe_token(
                            next_raw,
                            TOK_EOS,
                            |id| id < 1000,
                            |id| tok_ref.decode_token_bytes(id),
                            || gpu.read_logits(),
                        )?
                    } else {
                        next_raw
                    }
                };
            }
            stopped
        } else if use_mtp_for_req {
            let (mtp_first_tok, mtp_max_new) = if req.thinking_disabled()
                && first_tok == leansonic_core::nemochonk_gpu::tekken::TOK_THINK
                && max_new >= 3
                && gpu.current_pos() + 2 < gpu.max_ctx()
            {
                ch_dec.push_tok(
                    leansonic_core::nemochonk_gpu::tekken::TOK_THINK,
                    tok_ref,
                    &mut all_generated,
                    on_event,
                );
                ch_dec.push_tok(TOK_THINK_END, tok_ref, &mut all_generated, on_event);
                let after_think = gpu.prefill_delta_tokens(
                    &[
                        leansonic_core::nemochonk_gpu::tekken::TOK_THINK,
                        TOK_THINK_END,
                    ],
                    true,
                )?;
                (after_think, max_new - 2)
            } else {
                (first_tok, max_new)
            };
            let mut rf = |eng: &mut NemoChonkGpuEngine,
                          row_opt: Option<usize>,
                          cand: u32|
             -> Result<u32, String> {
                turn_sf.filter_and_observe_token(
                    cand,
                    TOK_EOS,
                    |id| id < 1000,
                    |id| tok_ref.decode_token_bytes(id),
                    || match row_opt {
                        Some(r) => eng.compute_verify_row_logits_1685(r),
                        None => {
                            if eng.logits_valid() {
                                eng.read_logits()
                            } else {
                                eng.compute_row_logits_from_x_buf(0)
                            }
                        }
                    },
                )
            };
            let rf_opt: leansonic_core::serving::RowScriptFilterMut1685<
                '_,
                NemoChonkGpuEngine,
                Option<usize>,
            > = if sf_enabled { Some(&mut rf) } else { None };
            let (_emitted, stopped, _stats) = gpu.decode_mtp_streaming_with_filter_1685(
                mtp_first_tok,
                mtp_max_new,
                &TEKKEN_STOP_TOKENS,
                NcRollbackMode::DualSlotReplay,
                &cancel,
                rf_opt,
                |tok_id| ch_dec.push_tok(tok_id, tok_ref, &mut all_generated, on_event),
            )?;
            stopped
        } else {
            let (solo_first_tok, solo_max_new) = if req.thinking_disabled()
                && first_tok == leansonic_core::nemochonk_gpu::tekken::TOK_THINK
                && max_new >= 3
                && gpu.current_pos() + 2 < gpu.max_ctx()
            {
                ch_dec.push_tok(
                    leansonic_core::nemochonk_gpu::tekken::TOK_THINK,
                    tok_ref,
                    &mut all_generated,
                    on_event,
                );
                ch_dec.push_tok(TOK_THINK_END, tok_ref, &mut all_generated, on_event);
                let after_think = gpu.prefill_delta_tokens(
                    &[
                        leansonic_core::nemochonk_gpu::tekken::TOK_THINK,
                        TOK_THINK_END,
                    ],
                    false,
                )?;
                (after_think, max_new - 2)
            } else {
                (first_tok, max_new)
            };
            let mut rf = |eng: &mut NemoChonkGpuEngine,
                          _row_opt: Option<usize>,
                          cand: u32|
             -> Result<u32, String> {
                turn_sf.filter_and_observe_token(
                    cand,
                    TOK_EOS,
                    |id| id < 1000,
                    |id| tok_ref.decode_token_bytes(id),
                    || {
                        if eng.logits_valid() {
                            eng.read_logits()
                        } else {
                            eng.compute_row_logits_from_x_buf(0)
                        }
                    },
                )
            };
            let rf_opt: leansonic_core::serving::RowScriptFilterMut1685<
                '_,
                NemoChonkGpuEngine,
                Option<usize>,
            > = if sf_enabled { Some(&mut rf) } else { None };
            let (_emitted, stopped) = gpu.decode_streaming_with_filter_1685(
                solo_first_tok,
                solo_max_new,
                &TEKKEN_STOP_TOKENS,
                &cancel,
                rf_opt,
                |tok_id| ch_dec.push_tok(tok_id, tok_ref, &mut all_generated, on_event),
            )?;
            stopped
        };

        ch_dec.finish(on_event);

        // Record live token history for exact continuation reuse on the next turn
        if nc_serve_save_prefix_eligible_1387_ir(allow_reuse, false, cancel.load(Ordering::Relaxed))
        {
            cache.live_tokens.clear();
            cache.live_tokens.extend_from_slice(&prompt_ids);
            // Only the tokens actually fed into `gpu` beyond `prompt_ids` are in live KV
            // (`gpu.current_pos()` equals `prompt_len + fed_count`).
            let fed = gpu.current_pos().saturating_sub(prompt_len);
            let take = fed.min(all_generated.len());
            cache.live_tokens.extend_from_slice(&all_generated[..take]);
            cache.pinned_slot.mark_prev_completed_ok(true);
            let republish_live = nc_exact_resend_live_gdp_republish_1568_ir(
                cache.pinned_slot.valid,
                allow_reuse,
                !cancel.load(Ordering::Relaxed),
                !use_step_loop,
                max_new as u64,
                gpu.gpu_state_gen(),
                cache.pinned_slot.live_gpu_gen,
            );
            cache.pinned_slot.publish_live_gdp_reusable(republish_live);
        } else {
            cache.invalidate_live();
            cache.pinned_slot.mark_prev_completed_ok(false);
            cache.pinned_slot.publish_live_gdp_reusable(false);
        }

        let finish_reason =
            if nc_finish_reason_tool_calls_1367_ir(ch_dec.tool_calls_json.len() as u64) {
                FinishReason::ToolCalls
            } else if hit_stop {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
        let usage = OpenAiUsage::with_cached_tokens(prompt_len, all_generated.len(), reuse_len);
        let prefill_delta = prompt_len.saturating_sub(reuse_len);
        Ok(GenerationOutput {
            model: "nemochonk-nano-95b-a7b-preview".to_string(),
            text: self.tok.decode(&ch_dec.visible_ids),
            reasoning_content: self.tok.decode(&ch_dec.reasoning_ids),
            tool_calls_json: ch_dec.tool_calls_json,
            token_ids: all_generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: prefill_delta.div_ceil(1024),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Deterministic lowest-ID-wins greedy argmax over FP32 logits (excluding NaN and `-inf`; `#1443`).
fn argmax_nc_f32(logits: &[f32]) -> u32 {
    leansonic_core::serving::argmax_f32_det_or(logits, TOK_EOS)
}

enum NcBatchEvent1680 {
    Token(u32),
    Done { hit_stop: bool },
    Error(String),
}

struct NcBatchJob1680 {
    prompt_ids: Vec<u32>,
    wait_rounds: usize,
    max_new: usize,
    thinking_disabled: bool,
    has_budget: bool,
    tools_active: bool,
    suppress_tool_call_tok: bool,
    grammar: Option<CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    script_filter: leansonic_core::serving::TurnScriptFilter,
    turn_pipe: ServingTurnPipeline<TekkenDialect>,
    events: mpsc::Sender<NcBatchEvent1680>,
    cancel: Arc<AtomicBool>,
}

struct NcBatchSchedulerHandle1680 {
    tx: mpsc::Sender<NcBatchJob1680>,
}

struct NcActiveSlot1680 {
    slot: usize,
    cur_tok: u32,
    pending_forced_tok: Option<u32>,
    generated_len: usize,
    max_new: usize,
    ch_state: u64,
    thinking_disabled: bool,
    has_budget: bool,
    tools_active: bool,
    suppress_tool_call_tok: bool,
    grammar: Option<CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    script_filter: leansonic_core::serving::TurnScriptFilter,
    turn_pipe: ServingTurnPipeline<TekkenDialect>,
    events: mpsc::Sender<NcBatchEvent1680>,
    cancel: Arc<AtomicBool>,
}

#[allow(clippy::too_many_arguments)]
fn select_nc_slot_token_1680(
    raw_tok: u32,
    pre_logits: Option<Vec<f32>>,
    engine: &mut NemoChonkGpuEngine,
    tok: &TekkenTokenizer,
    row_idx: usize,
    in_reasoning: bool,
    suppress_tool_call_tok: bool,
    grammar: Option<&mut CompiledGrammar>,
    rf_arbiter: &leansonic_core::serving::ResponseFormatToolArbiter1730,
    script_filter: &mut leansonic_core::serving::TurnScriptFilter,
    turn_pipe: &ServingTurnPipeline<TekkenDialect>,
) -> Result<u32, String> {
    let tok_tool_calls = leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS;
    if let Some(enf) = turn_pipe.tool_enforcer_ref() {
        if enf.is_forcing_active() {
            let mut logits = match pre_logits {
                Some(v) => v,
                None => engine.compute_row_logits_from_x_buf(row_idx)?,
            };
            return Ok(enf.select_token_from_logits(&mut logits, TOK_EOS as usize) as u32);
        }
    }
    if let Some(cg) = grammar {
        if let Some(base_allow) =
            rf_arbiter.effective_allow_bitset(cg, in_reasoning, false, &[tok_tool_calls])
        {
            let eff_allow = if let Some(sf_bs) = script_filter.active_bitset() {
                base_allow.intersect_if_nonempty(sf_bs)
            } else {
                base_allow
            };
            let mut logits = match pre_logits {
                Some(v) => v,
                None => engine.compute_row_logits_from_x_buf(row_idx)?,
            };
            if suppress_tool_call_tok {
                leansonic_core::serving::mask_logits_for_tool_choice_none(
                    &mut logits,
                    Some(&ToolChoice::None),
                    &[tok_tool_calls as usize],
                );
            }
            let chosen = masked_argmax_with_allow(&logits, &eff_allow);
            let _ = script_filter.observe_emitted_token(
                chosen,
                |id| id < 1000,
                |id| tok.decode_token_bytes(id),
            );
            return Ok(chosen);
        }
    }
    if suppress_tool_call_tok && raw_tok == tok_tool_calls {
        let mut logits = match pre_logits {
            Some(v) => v,
            None => engine.compute_row_logits_from_x_buf(row_idx)?,
        };
        leansonic_core::serving::mask_logits_for_tool_choice_none(
            &mut logits,
            Some(&ToolChoice::None),
            &[tok_tool_calls as usize],
        );
        if let Some(sf_bs) = script_filter.active_bitset() {
            sf_bs.apply_to_logits(&mut logits);
        }
        let chosen = argmax_nc_f32(&logits);
        let _ = script_filter.observe_emitted_token(
            chosen,
            |id| id < 1000,
            |id| tok.decode_token_bytes(id),
        );
        return Ok(chosen);
    }
    if script_filter.is_enabled() {
        return script_filter.filter_and_observe_token(
            raw_tok,
            TOK_EOS,
            |id| id < 1000,
            |id| tok.decode_token_bytes(id),
            || match pre_logits {
                Some(v) => Ok(v),
                None => engine.compute_row_logits_from_x_buf(row_idx),
            },
        );
    }
    Ok(raw_tok)
}

/// Commits one selected token to `slot_st` (`nc_multislot_never_defers_when_idle_1680`), updating
/// channel state, grammar DFA, reasoning budget / `thinking_disabled` forced closure, and streaming
/// `NcBatchEvent1680::Token` immediately to the HTTP SSE receiver.
fn commit_nc_active_slot_token_1680(
    slot_st: &mut NcActiveSlot1680,
    mut tok: u32,
    slot_pos_after_prev: usize,
    slot_max_ctx: usize,
) -> (bool, bool) {
    if slot_st.cancel.load(Ordering::Relaxed) || slot_st.turn_pipe.is_cancelled() {
        return (true, false);
    }
    if nc_tekken_is_stop_tok_1285_ir(tok as u64) || TEKKEN_STOP_TOKENS.contains(&tok) {
        return (true, true);
    }

    let in_reasoning = slot_st.ch_state == NC_CH_REASONING_1367_SSOT;
    // Immediate thinking closure on step 0 when `thinking_disabled()` and model opens `[THINK]`.
    if slot_st.generated_len == 0
        && slot_st.thinking_disabled
        && tok == NC_TEKKEN_TOK_THINK_SSOT
        && slot_st.max_new >= 3
        && slot_pos_after_prev + 2 < slot_max_ctx
    {
        slot_st.pending_forced_tok = Some(TOK_THINK_END);
    } else if nc_serve_budget_check_active_1387_ir(
        in_reasoning,
        tok as u64,
        slot_st.has_budget || slot_st.turn_pipe.reasoning_watch.is_enabled(),
    ) {
        let (take, close_now) = slot_st
            .turn_pipe
            .accept_thinking_step_with_watch_1755(tok, &[]);
        if close_now {
            if nc_serve_take_one_1387_ir(take as u64) {
                slot_st.pending_forced_tok = Some(TOK_THINK_END);
            } else {
                tok = TOK_THINK_END;
            }
        }
    }

    let track_vis = nc_serve_grammar_track_visible_1387_ir(in_reasoning, tok as u64);
    slot_st.rf_arbiter.observe_committed_token(
        &mut slot_st.grammar,
        tok,
        !track_vis,
        &[leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS],
    );

    let tok_tool_calls = leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS;
    let tok_args = leansonic_core::nemochonk_gpu::tekken::TOK_ARGS;
    slot_st.ch_state = nc_channel_next_state_1367_ir(
        slot_st.ch_state,
        tok as u64,
        tok_tool_calls as u64,
        tok_args as u64,
        slot_st.tools_active,
    );
    slot_st.turn_pipe.dialect.in_thinking = slot_st.ch_state == NC_CH_REASONING_1367_SSOT;
    slot_st.turn_pipe.observe_tool_token(tok);

    slot_st.cur_tok = tok;
    slot_st.generated_len += 1;
    if slot_st.events.send(NcBatchEvent1680::Token(tok)).is_err() {
        return (true, false);
    }
    let reached_len =
        !nc_cursor_has_more_1387_ir(slot_st.generated_len as u64, slot_st.max_new as u64);
    let reached_ctx = slot_pos_after_prev + 1 >= slot_max_ctx;
    (reached_len || reached_ctx, false)
}

/// Spawns the dedicated `#1680` continuous-batching worker thread for `C = 2..16` slots
/// (`nc_multislot_never_defers_when_idle_1680`).
fn spawn_nc_batch_scheduler_1680(
    mut engine: NemoChonkGpuEngine,
    tok: TekkenTokenizer,
) -> NcBatchSchedulerHandle1680 {
    let (tx, rx) = mpsc::channel::<NcBatchJob1680>();
    std::thread::spawn(move || {
        if let Err(e) = engine.bind_cuda_ctx() {
            while let Ok(job) = rx.recv() {
                let _ = job
                    .events
                    .send(NcBatchEvent1680::Error(format!("bind_cuda_ctx: {e}")));
            }
            return;
        }
        let max_slots = engine.max_slots();
        let slot_max_ctx = engine.max_ctx();
        let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
        let mut pending: VecDeque<NcBatchJob1680> = VecDeque::new();
        let mut active: Vec<NcActiveSlot1680> = Vec::with_capacity(max_slots);

        loop {
            if active.is_empty() && pending.is_empty() {
                match rx.recv() {
                    Ok(job) => pending.push_back(job),
                    Err(_) => break,
                }
            }
            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }

            // Retire any externally cancelled active slots before admitting new jobs.
            let mut idx = 0;
            while idx < active.len() {
                if active[idx].cancel.load(Ordering::Relaxed)
                    || active[idx].turn_pipe.is_cancelled()
                {
                    let done_st = active.swap_remove(idx);
                    let _ = engine.reset_slot(done_st.slot);
                    let _ = done_st
                        .events
                        .send(NcBatchEvent1680::Done { hit_stop: false });
                    free_slots.push(done_st.slot);
                } else {
                    idx += 1;
                }
            }

            // Admit waiting jobs into free slots, deferring a second `> 512`-token prefill when
            // active slots are running, bounded by Lean 4 `multislot_defer_long_bounded_1739_ir` (`#1739`).
            let mut admitted_long = false;
            let mut aged_head_this_round = false;
            while !free_slots.is_empty() {
                let Some(mut job) =
                    leansonic_core::serving::prefill_yield::pop_next_starvation_bounded_multislot_job_1739(
                        &mut pending,
                        admitted_long,
                        false,
                        !active.is_empty(),
                        NC_MULTISLOT_LONG_PROMPT_TOK_1680_SSOT,
                        leansonic_core::generated_spec::SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
                        &mut aged_head_this_round,
                        |j| j.prompt_ids.len(),
                        |j| j.wait_rounds,
                        |j| &mut j.wait_rounds,
                    )
                else {
                    break;
                };
                if job.cancel.load(Ordering::Relaxed) || job.max_new == 0 {
                    let _ = job.events.send(NcBatchEvent1680::Done { hit_stop: false });
                    continue;
                }

                let is_long = job.prompt_ids.len() > NC_MULTISLOT_LONG_PROMPT_TOK_1680_SSOT;
                let slot = free_slots.pop().unwrap();
                let need_logits = job.turn_pipe.is_tool_forcing_active()
                    || job.grammar.is_some()
                    || job.suppress_tool_call_tok
                    || job.script_filter.is_enabled();
                match engine.prefill_slot(slot, &job.prompt_ids, need_logits) {
                    Ok((raw_first, logits_opt)) => {
                        if is_long {
                            admitted_long = true;
                        }
                        let sel_res = select_nc_slot_token_1680(
                            raw_first,
                            logits_opt,
                            &mut engine,
                            &tok,
                            0,
                            false,
                            job.suppress_tool_call_tok,
                            job.grammar.as_mut(),
                            &job.rf_arbiter,
                            &mut job.script_filter,
                            &job.turn_pipe,
                        );
                        match sel_res {
                            Ok(first_tok) => {
                                let pos_after_prefill = engine.slot_pos(slot);
                                let mut slot_st = NcActiveSlot1680 {
                                    slot,
                                    cur_tok: first_tok,
                                    pending_forced_tok: None,
                                    generated_len: 0,
                                    max_new: job.max_new,
                                    ch_state: NC_CH_VISIBLE_1367_SSOT,
                                    thinking_disabled: job.thinking_disabled,
                                    has_budget: job.has_budget,
                                    tools_active: job.tools_active,
                                    suppress_tool_call_tok: job.suppress_tool_call_tok,
                                    grammar: job.grammar,
                                    rf_arbiter: job.rf_arbiter,
                                    script_filter: job.script_filter,
                                    turn_pipe: job.turn_pipe,
                                    events: job.events,
                                    cancel: job.cancel,
                                };
                                let (done, hit_stop) = commit_nc_active_slot_token_1680(
                                    &mut slot_st,
                                    first_tok,
                                    pos_after_prefill,
                                    slot_max_ctx,
                                );
                                if done {
                                    let _ = engine.reset_slot(slot);
                                    let _ =
                                        slot_st.events.send(NcBatchEvent1680::Done { hit_stop });
                                    free_slots.push(slot);
                                } else {
                                    active.push(slot_st);
                                }
                            }
                            Err(e) => {
                                let _ = engine.reset_slot(slot);
                                let _ = job.events.send(NcBatchEvent1680::Error(e));
                                free_slots.push(slot);
                            }
                        }
                    }
                    Err(e) => {
                        let _ = engine.reset_slot(slot);
                        let _ = job.events.send(NcBatchEvent1680::Error(e));
                        free_slots.push(slot);
                    }
                }
            }

            if active.is_empty() {
                continue;
            }

            // Execute ONE batched `0-ULP` decode step across all `b = active.len()` slots!
            let batch_slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
            let batch_toks: Vec<u32> = active.iter().map(|a| a.cur_tok).collect();
            match engine.decode_batch_slots(&batch_slots, &batch_toks) {
                Ok(raw_next) => {
                    let mut finished: Vec<(usize, bool, Option<String>)> = Vec::new();
                    for (row_idx, (slot_st, &raw_tok)) in
                        active.iter_mut().zip(raw_next.iter()).enumerate()
                    {
                        let next_res = if let Some(forced) = slot_st.pending_forced_tok.take() {
                            Ok(forced)
                        } else {
                            let in_reasoning = slot_st.ch_state == NC_CH_REASONING_1367_SSOT;
                            select_nc_slot_token_1680(
                                raw_tok,
                                None,
                                &mut engine,
                                &tok,
                                row_idx,
                                in_reasoning,
                                slot_st.suppress_tool_call_tok,
                                slot_st.grammar.as_mut(),
                                &slot_st.rf_arbiter,
                                &mut slot_st.script_filter,
                                &slot_st.turn_pipe,
                            )
                        };
                        match next_res {
                            Ok(tok) => {
                                let pos_now = engine.slot_pos(slot_st.slot);
                                let (done, hit_stop) = commit_nc_active_slot_token_1680(
                                    slot_st,
                                    tok,
                                    pos_now,
                                    slot_max_ctx,
                                );
                                if done {
                                    finished.push((row_idx, hit_stop, None));
                                }
                            }
                            Err(e) => {
                                finished.push((row_idx, false, Some(e)));
                            }
                        }
                    }
                    for (row_idx, hit_stop, err_opt) in finished.into_iter().rev() {
                        let done_st = active.swap_remove(row_idx);
                        let _ = engine.reset_slot(done_st.slot);
                        if let Some(err) = err_opt {
                            let _ = done_st.events.send(NcBatchEvent1680::Error(err));
                        } else {
                            let _ = done_st.events.send(NcBatchEvent1680::Done { hit_stop });
                        }
                        free_slots.push(done_st.slot);
                    }
                }
                Err(e) => {
                    for done_st in active.drain(..) {
                        let _ = engine.reset_slot(done_st.slot);
                        let _ = done_st.events.send(NcBatchEvent1680::Error(e.clone()));
                        free_slots.push(done_st.slot);
                    }
                }
            }
        }
    });
    NcBatchSchedulerHandle1680 { tx }
}

impl NemoChonkServingBackend {
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn generate_stream_batched_1680(
        &self,
        sched: &NcBatchSchedulerHandle1680,
        req: &GenerationRequest,
        prompt_ids: Vec<u32>,
        max_new: usize,
        grammar: Option<CompiledGrammar>,
        rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
        script_filter: leansonic_core::serving::TurnScriptFilter,
        tools_active: bool,
        suppress_tool_call_tok: bool,
        turn_pipe: ServingTurnPipeline<TekkenDialect>,
        cancel: Arc<AtomicBool>,
        t0: Instant,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let prompt_len = prompt_ids.len();
        let (ev_tx, ev_rx) = mpsc::channel::<NcBatchEvent1680>();
        let job = NcBatchJob1680 {
            prompt_ids,
            wait_rounds: 0,
            max_new,
            thinking_disabled: req.thinking_disabled(),
            has_budget: req.reasoning_budget_tokens.is_some(),
            tools_active,
            suppress_tool_call_tok,
            grammar,
            rf_arbiter,
            script_filter,
            turn_pipe,
            events: ev_tx,
            cancel,
        };
        sched
            .tx
            .send(job)
            .map_err(|_| "NemoChonk multi-slot batch scheduler stopped".to_string())?;

        let tok_tool_calls = leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS;
        let tok_args = leansonic_core::nemochonk_gpu::tekken::TOK_ARGS;
        let mut ch_dec =
            NcChannelDecoder::new_with_tools(tools_active, tok_tool_calls, tok_args, &req.tools);
        let mut all_generated: Vec<u32> = Vec::with_capacity(max_new.min(1024));
        let mut hit_stop = false;

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                NcBatchEvent1680::Token(tok_id) => {
                    ch_dec.push_tok(tok_id, &self.tok, &mut all_generated, on_event);
                }
                NcBatchEvent1680::Done { hit_stop: hs } => {
                    hit_stop = hs;
                    break;
                }
                NcBatchEvent1680::Error(err) => {
                    return Err(err);
                }
            }
        }
        ch_dec.finish(on_event);

        let finish_reason =
            if nc_finish_reason_tool_calls_1367_ir(ch_dec.tool_calls_json.len() as u64) {
                FinishReason::ToolCalls
            } else if hit_stop {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
        let usage = OpenAiUsage::with_cached_tokens(prompt_len, all_generated.len(), 0);
        Ok(GenerationOutput {
            model: "nemochonk-nano-95b-a7b-preview".to_string(),
            text: self.tok.decode(&ch_dec.visible_ids),
            reasoning_content: self.tok.decode(&ch_dec.reasoning_ids),
            tool_calls_json: ch_dec.tool_calls_json,
            token_ids: all_generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: prompt_len.div_ceil(1024),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
#[path = "serve_nemochonk_tests.rs"]
mod serve_nemochonk_tests_host;
