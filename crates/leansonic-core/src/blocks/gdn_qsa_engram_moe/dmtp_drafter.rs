//! Thin `Qwen3.8-Flash-Next` DMTP model adapter delegating block-diffusion host
//! orchestration to [`crate::blocks::spec::dmtp_host`] (`#1554` Wave 2A).

use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

use super::mtp_drafter::{Q4Ref, Qwen38MtpDrafter, SpecStats};
use crate::blocks::gdn_qsa_engram_moe::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};
pub use crate::blocks::spec::dmtp_host::*;
use crate::copy_drafter::suffix_policy::SuffixDrafter;
use crate::cuda_ffi::CudaContextHandle;
use crate::generated_low_ir::{
    q38_dmtp_can_run_budget_1259_ir, q38_dmtp_chain_budget_ok_1259_ir,
    q38_dmtp_has_rollback_1259_ir, q38_dmtp_has_rows_1259_ir, q38_dmtp_multi_accept_1259_ir,
    q38_dmtp_single_accept_1259_ir,
};

pub struct Qwen38DmtpDrafter(pub DmtpHostDrafter);

impl Deref for Qwen38DmtpDrafter {
    type Target = DmtpHostDrafter;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Qwen38DmtpDrafter {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Qwen38DmtpDrafter {
    pub fn is_dmtp_dir(dir: &Path) -> bool {
        DmtpHostDrafter::is_dmtp_dir(dir)
    }

    pub fn load_with_cuda(
        ctx: &Arc<CudaContextHandle>,
        dir: &Path,
        pdl: bool,
        dmtp_cuda_src: &str,
    ) -> Result<Self, String> {
        Ok(Self(DmtpHostDrafter::load_with_src(
            ctx,
            dir,
            pdl,
            dmtp_cuda_src,
        )?))
    }
}

/// Prefills `prompt` on `eng`, warms native MTP KV + initial `(first_tok, first_t1)` AND commits
/// the last `<= 2048` prompt target taps (`[5, 15, 25, 35, 45]` HC-4 mean) into `dmtp`'s K/V ring!
pub fn dmtp_spec_prefill_prompt(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
) -> Result<(u32, u32, f64), String> {
    if prompt.is_empty() {
        return Err("dmtp_spec_prefill_prompt requires at least 1 token".into());
    }
    if !eng.supports_batched_verify() {
        return Err("DMTP speculative decode requires Z24 batched verify engine".into());
    }
    eng.release_verify_rows()?;
    let target_kv = mtp.position() + prompt.len();
    mtp.ensure_kv_capacity(target_kv)?;
    mtp.reserve_warm_scratch();
    let width = eng.mtp_prefill_width(prompt.len())?;
    // `#901`: cap tap buffer to `[16, 2048]` rows (`<= 100 MiB`, saving `700 MiB` at 16K width)
    // and capture only the chunk rows intersecting the final `2048`-token DMTP sliding window.
    let tap_cap = dmtp_tail_tap_cap(width);
    eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), tap_cap)?;
    let num_chunks = prompt.len().div_ceil(width);
    let base_pos = eng.current_pos();
    let total_end = base_pos + prompt.len();

    let t0 = std::time::Instant::now();
    let mut cur = 0u32;
    let mut draft_t1 = 0u32;
    let loop_res: Result<(), String> = (|| {
        for (c, chunk) in prompt.chunks(width).enumerate() {
            let is_last = c + 1 == num_chunks;
            let chunk_start = base_pos + c * width;
            let chunk_end = chunk_start + chunk.len();
            let (first, skip, take) = dmtp_tail_tap_window(chunk_start, chunk_end, total_end);
            eng.set_dmtp_tap_capture_range(skip, Some(take));

            let last_out = eng.prefill_chunk_for_mtp(chunk, is_last)?;
            if is_last {
                cur = last_out.expect("last chunk returns first greedy token");
            }
            if q38_dmtp_has_rows_1259_ir(take as u64) {
                let tap_base = eng
                    .dmtp_tap_buf_ptr()
                    .ok_or("DMTP tap buffer missing after prefill chunk")?;
                dmtp.commit_target_taps(tap_base, take, first)?;
            }
            let row = |eng: &Qwen38GpuEngine, r: usize| {
                eng.mtp_prefill_hc_row_ptr(chunk.len(), r)
                    .ok_or_else(|| "DMTP prefill lost HC rows".to_string())
            };
            let start = c * width;
            let kv_rows = chunk.len() - usize::from(is_last);
            if q38_dmtp_has_rows_1259_ir(kv_rows as u64) {
                let next = &prompt[start + 1..start + 1 + kv_rows];
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, next, embed, lm_head)?;
            }
            if is_last && need_initial_draft {
                draft_t1 = mtp.step(row(eng, chunk.len() - 1)?, cur, embed, lm_head)?;
            }
        }
        Ok(())
    })();
    eng.set_dmtp_tap_capture_range(0, None);
    loop_res?;
    eng.cuda_ctx().sync_compute()?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eng.release_prefill_workspace()?;
    mtp.release_warm_scratch()?;
    // Shrink tap buffer to verify size (`Q38_MAX_VERIFY_BATCH`) so decode keeps minimal VRAM.
    eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), Q38_MAX_VERIFY_BATCH)?;
    Ok((cur, draft_t1, prefill_ms))
}

/// Streaming greedy speculative decode loop combining native MTP (`T1` + `h_MTP`), DMTP
/// block-diffusion (`T2..T8`), and zero-weight `SuffixDrafter` under [`DmtpAdaptivePolicy`].
/// Target verification uses `eng.forward_verify_tokens` -> guaranteed `100% 0-ULP` parity.
#[allow(clippy::too_many_arguments)]
pub fn dmtp_spec_decode_tokens(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    first_tok: u32,
    first_t1: u32,
    max_new_tokens: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    dmtp_spec_decode_tokens_cancellable(
        eng,
        mtp,
        dmtp,
        refs,
        prompt,
        first_tok,
        first_t1,
        max_new_tokens,
        stop_tokens,
        None,
        stats,
        on_token,
    )
}

/// Cancellable variant of [`dmtp_spec_decode_tokens`] for OpenAI HTTP serving (`#845` Gate 5).
#[allow(clippy::too_many_arguments)]
pub fn dmtp_spec_decode_tokens_cancellable(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    first_tok: u32,
    first_t1: u32,
    max_new_tokens: usize,
    stop_tokens: &[u32],
    cancel: Option<&std::sync::atomic::AtomicBool>,
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    dmtp_spec_decode_tokens_cancellable_with_filter_1685(
        eng,
        mtp,
        dmtp,
        refs,
        prompt,
        first_tok,
        first_t1,
        max_new_tokens,
        stop_tokens,
        cancel,
        stats,
        None,
        on_token,
    )
}

/// Issue `#1685`: Cancellable DMTP greedy speculative decode loop with optional lazy row filter.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn dmtp_spec_decode_tokens_cancellable_with_filter_1685(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    dmtp: &mut Qwen38DmtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    first_tok: u32,
    first_t1: u32,
    max_new_tokens: usize,
    stop_tokens: &[u32],
    cancel: Option<&std::sync::atomic::AtomicBool>,
    stats: &mut SpecStats,
    mut row_filter: Option<&mut dyn FnMut(&Qwen38GpuEngine, usize, u32) -> Result<u32, String>>,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    if !eng.supports_batched_verify() {
        return Err("DMTP speculative decode requires Z24 batched verify engine".into());
    }
    if max_new_tokens == 0 || stop_tokens.contains(&first_tok) {
        return Ok(Vec::new());
    }
    eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), Q38_MAX_VERIFY_BATCH)?;
    eng.set_dmtp_tap_capture_enabled(true);

    let row = |eng: &Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "DMTP decode needs batched verify path".to_string())
    };

    let allow_wide_template =
        crate::pattern_extrap::pattern_extrap_env_enabled() && row_filter.is_none();
    let mut wide_sfx_streak: u64 = 0;
    let mut wide_sfx_cooldown: u64 = 0;
    let mut wide_sfx_backoff: u64 = 0;
    let mut suffix = SuffixDrafter::with_history(prompt);
    let mut cur = first_tok;
    let mut pending_t1: Option<u32> = Some(first_t1);
    let mut next_stage_a: Option<(Vec<u32>, usize, Option<usize>, bool)> = None;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_MAX_VERIFY_BATCH);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if out.len() >= max_new_tokens || stop_tokens.contains(&tok) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while out.len() < max_new_tokens {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        if stop_tokens.contains(&cur) {
            break;
        }
        let rem = max_new_tokens - out.len();
        if rem == 1 {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        stats.cycles += 1;
        let t_cycle = std::time::Instant::now();
        let q0 = mtp.position();
        let target_pos0 = eng.current_pos();
        seq.clear();
        seq.push(cur);

        // Issue `#1712`: Wide `B <= 32` (`K <= 31`) Stage-A zero-cost gapped-template / suffix
        // burst BEFORE running neural MTP/DMTP, plus Stage-B tail extension after neural draft!
        let verify_cap_k = eng
            .reserved_verify_rows()
            .clamp(Q38_DMTP_BLOCK, Q38_MAX_VERIFY_BATCH - 1);
        let max_copy_k = verify_cap_k.min(rem - 1);
        let mut dmtp_ms_opt: Option<f64> = None;
        let mut used_suffix = false;
        let mut probed_wide_suffix = false;
        let mut ran_dmtp_block = false;
        let mut chosen_k_df = 0usize;

        let mut stage_a_draft: Option<(Vec<u32>, usize, Option<usize>)> = None;
        if let Some((mut pre_toks, pre_m, pre_anchor, was_wide)) = next_stage_a.take() {
            pre_toks.truncate(max_copy_k.max(1));
            probed_wide_suffix = was_wide;
            stage_a_draft = Some((pre_toks, pre_m, pre_anchor));
        } else if dmtp.policy.fixed_k_df.is_none() && max_copy_k >= 3 {
            if allow_wide_template && wide_sfx_cooldown == 0 {
                let min_direct = if wide_sfx_streak > 0 {
                    crate::generated_spec::NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                } else {
                    crate::generated_spec::NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                };
                if let Some((toks, eff_m)) =
                    crate::pattern_extrap::extrapolate_gapped_or_min_suffix_with_decimal_1709(
                        suffix.history(),
                        &[cur],
                        wide_sfx_streak,
                        min_direct,
                        max_copy_k,
                        crate::blocks::gdn_qsa_engram_moe::Q38_VOCAB,
                        eng.decimal_table_1675.as_deref(),
                    )
                {
                    let grad_cap = crate::generated_low_ir::ink2_stage_a_grad_cap_1709_ir(
                        wide_sfx_streak,
                        max_copy_k as u64,
                    ) as usize;
                    let take = toks.len().min(grad_cap);
                    if crate::generated_low_ir::nc_wide_suffix_pre_admit_1678_ir(
                        false,
                        wide_sfx_streak,
                        eff_m as u64,
                        take as u64,
                    ) {
                        stage_a_draft = Some((toks[..take].to_vec(), eff_m, None));
                        probed_wide_suffix = true;
                    }
                }
            }
            if stage_a_draft.is_none() {
                let suffix_prop = suffix
                    .propose_with_anchor_or_pattern(
                        &[cur],
                        max_copy_k,
                        crate::blocks::gdn_qsa_engram_moe::Q38_VOCAB,
                        true,
                        false,
                        rem,
                    )
                    .filter(|(p, anchor_opt)| {
                        let min_m = if anchor_opt.is_none() { 10 } else { 16 };
                        p.match_len >= min_m && p.tokens.len() >= 3
                    });
                if let Some((sp, anchor_opt)) = suffix_prop {
                    let take = sp.tokens.len().min(max_copy_k);
                    stage_a_draft = Some((sp.tokens[..take].to_vec(), sp.match_len, anchor_opt));
                }
            }
        }

        if let Some((toks, match_len, anchor_opt)) = stage_a_draft {
            seq.extend_from_slice(&toks);
            stats.suffix_cycles += 1;
            stats.suffix_drafted += toks.len();
            dmtp.policy.suffix_cycles += 1;
            if let Some(anchor) = anchor_opt {
                suffix.arm_cursor(anchor, match_len);
            }
            used_suffix = true;
        } else {
            let t1 = pending_t1
                .take()
                .ok_or("DMTP internal invariant: missing pending_t1 on neural cycle")?;
            let mtp_conf = mtp.last_conf();
            let want_dmtp = dmtp.policy.should_run_dmtp(mtp_conf, rem);
            seq.push(t1);
            if want_dmtp {
                let n_req = dmtp
                    .policy
                    .max_k_df
                    .min(rem.saturating_sub(2))
                    .min(Q38_DMTP_MAX_DF_PROPOSALS);
                if q38_dmtp_has_rows_1259_ir(n_req as u64) {
                    let t_df = std::time::Instant::now();
                    let (df_ids, df_confs) =
                        dmtp.draft_block(embed, lm_head, cur, t1, mtp.h_mtp_ptr(), n_req)?;
                    let df_ms = t_df.elapsed().as_secs_f64() * 1e3;
                    dmtp_ms_opt = Some(df_ms);
                    ran_dmtp_block = true;
                    let k_df = dmtp.policy.choose_verify_k_df(mtp_conf, &df_confs, rem);
                    let take = k_df.min(df_ids.len());
                    chosen_k_df = take;
                    seq.extend_from_slice(&df_ids[..take]);
                }
            } else if mtp_conf.is_finite()
                && mtp_conf >= 0.72
                && q38_dmtp_can_run_budget_1259_ir(rem as u64)
            {
                let hc_out = mtp.hc_out();
                let t2 = mtp.step(hc_out, t1, embed, lm_head)?;
                seq.push(t2);
                if mtp.last_conf().is_finite()
                    && mtp.last_conf() >= 0.80
                    && q38_dmtp_chain_budget_ok_1259_ir(rem as u64)
                {
                    let hc_out2 = mtp.hc_out();
                    let t3 = mtp.step(hc_out2, t2, embed, lm_head)?;
                    seq.push(t3);
                }
            }
            // Stage-B (`#1712`): after neural MTP/DMTP drafts `seq[1..]` (e.g. a new record's ID),
            // append zero-cost gapped-template / suffix tokens up to `max_copy_k <= 31`!
            let cur_drafts = seq.len() - 1;
            if allow_wide_template
                && wide_sfx_cooldown == 0
                && dmtp.policy.fixed_k_df.is_none()
                && cur_drafts >= 1
                && cur_drafts < max_copy_k
            {
                let room = max_copy_k - cur_drafts;
                let min_direct = if wide_sfx_streak > 0 {
                    crate::generated_spec::NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                } else {
                    crate::generated_spec::NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                };
                if let Some((toks, eff_m)) =
                    crate::pattern_extrap::extrapolate_gapped_or_min_suffix_with_decimal_1709(
                        suffix.history(),
                        &seq,
                        wide_sfx_streak,
                        min_direct,
                        room,
                        crate::blocks::gdn_qsa_engram_moe::Q38_VOCAB,
                        eng.decimal_table_1675.as_deref(),
                    )
                {
                    let take = toks.len().min(room);
                    if crate::generated_low_ir::nc_wide_suffix_post_admit_1678_ir(
                        false,
                        wide_sfx_streak,
                        eff_m as u64,
                        take as u64,
                    ) {
                        seq.extend_from_slice(&toks[..take]);
                        stats.suffix_drafted += take;
                        probed_wide_suffix = true;
                    }
                }
            }
        }
        let k_drafted = seq.len() - 1;
        stats.drafted += k_drafted;
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;

        let cap_gen0 = eng.verify_graph_capture_gen();
        let mut ver = eng.forward_verify_tokens(&seq)?;
        let verify_captured_graph = eng.verify_graph_capture_gen() != cap_gen0;
        let t_extend = std::time::Instant::now();
        let verify_ms = (t_extend - t_verify).as_secs_f64() * 1e3;
        stats.record_verify(seq.len(), verify_ms);

        let mut a = 0usize;
        loop {
            if let Some(rf) = row_filter.as_deref_mut() {
                ver[a] = rf(eng, a, ver[a])?;
            }
            if a + 1 < seq.len() && ver[a] == seq[a + 1] {
                a += 1;
            } else {
                break;
            }
        }
        stats.accepted += a;
        if used_suffix {
            stats.suffix_accepted += a;
        }
        if stats.accept_hist.len() <= a {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            suffix.push(tok);
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        let next = ver[a];
        if q38_dmtp_has_rollback_1259_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }

        if probed_wide_suffix {
            if a >= 6 || (a == k_drafted && a >= 3) {
                wide_sfx_streak = wide_sfx_streak.saturating_add(1).min(4);
                wide_sfx_backoff = 0;
            } else {
                wide_sfx_streak = 0;
                wide_sfx_backoff = wide_sfx_backoff.saturating_add(1).min(4);
                wide_sfx_cooldown = crate::generated_spec::INK2_STAGE_A_COOLDOWN_1709_SSOT as u64
                    * wide_sfx_backoff;
            }
        } else {
            wide_sfx_cooldown = wide_sfx_cooldown.saturating_sub(1);
        }

        // Commit the `a + 1` accepted target tap rows `[0..=a]` into DMTP's sliding-window ring!
        let tap_ptr = eng
            .dmtp_tap_buf_ptr()
            .ok_or("DMTP tap buffer missing after verify")?;
        let t_commit = std::time::Instant::now();
        dmtp.commit_target_taps(tap_ptr, a + 1, target_pos0)?;
        let commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;
        if let Some(ref mut dm) = dmtp_ms_opt {
            *dm += commit_ms;
        }

        // Pre-plan next cycle's Stage-A wide template / suffix proposal (`#1712`): when a Stage-A
        // burst is ready for `[..=a, next]`, skip the full `mtp.step` (`~0.9 ms`) and batch-write
        // `seq[1..=a]` + `next` into MTP's KV cache in one TC pass!
        let next_rem = max_new_tokens - out.len();
        let next_max_copy = verify_cap_k.min(next_rem.saturating_sub(1));
        next_stage_a = None;
        if dmtp.policy.fixed_k_df.is_none() && next_max_copy >= 3 && next_rem > 1 {
            if allow_wide_template && wide_sfx_cooldown == 0 {
                let min_direct = if wide_sfx_streak > 0 {
                    crate::generated_spec::NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                } else {
                    crate::generated_spec::NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                };
                if let Some((toks, eff_m)) =
                    crate::pattern_extrap::extrapolate_gapped_or_min_suffix_with_decimal_1709(
                        suffix.history(),
                        &[next],
                        wide_sfx_streak,
                        min_direct,
                        next_max_copy,
                        crate::blocks::gdn_qsa_engram_moe::Q38_VOCAB,
                        eng.decimal_table_1675.as_deref(),
                    )
                {
                    let grad_cap = crate::generated_low_ir::ink2_stage_a_grad_cap_1709_ir(
                        wide_sfx_streak,
                        next_max_copy as u64,
                    ) as usize;
                    let take = toks.len().min(grad_cap);
                    if crate::generated_low_ir::nc_wide_suffix_pre_admit_1678_ir(
                        false,
                        wide_sfx_streak,
                        eff_m as u64,
                        take as u64,
                    ) {
                        next_stage_a = Some((toks[..take].to_vec(), eff_m, None, true));
                    }
                }
            }
            if next_stage_a.is_none() {
                let suffix_prop = suffix
                    .propose_with_anchor_or_pattern(
                        &[next],
                        next_max_copy,
                        crate::blocks::gdn_qsa_engram_moe::Q38_VOCAB,
                        true,
                        false,
                        next_rem,
                    )
                    .filter(|(p, anchor_opt)| {
                        let min_m = if anchor_opt.is_none() { 10 } else { 16 };
                        p.match_len >= min_m && p.tokens.len() >= 3
                    });
                if let Some((sp, anchor_opt)) = suffix_prop {
                    let take = sp.tokens.len().min(next_max_copy);
                    next_stage_a =
                        Some((sp.tokens[..take].to_vec(), sp.match_len, anchor_opt, false));
                }
            }
        }

        let t_mtp = std::time::Instant::now();
        if !used_suffix {
            mtp.rewind(q0);
        }
        if next_stage_a.is_some() {
            if a > 0 {
                let mut kv_toks = [0u32; Q38_MAX_VERIFY_BATCH];
                kv_toks[..a].copy_from_slice(&seq[1..=a]);
                kv_toks[a] = next;
                mtp.step_kv_only_rows_with_engine(
                    eng,
                    row(eng, 0)?,
                    &kv_toks[..=a],
                    embed,
                    lm_head,
                )?;
            } else {
                mtp.step_kv_only(row(eng, 0)?, next, embed, lm_head)?;
            }
            pending_t1 = None;
        } else {
            if q38_dmtp_multi_accept_1259_ir(a as u64) {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?;
            } else if q38_dmtp_single_accept_1259_ir(a as u64) {
                mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?;
            }
            pending_t1 = Some(mtp.step(row(eng, a)?, next, embed, lm_head)?);
        }
        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1e3;
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;

        dmtp.policy
            .observe_zero_k_choice_1712(ran_dmtp_block, chosen_k_df);
        if !used_suffix {
            // `#902`: exclude first-time verify CUDA Graph capture latency from steady-state EMA.
            dmtp.policy.observe_with_capture(
                seq.len(),
                k_drafted,
                a,
                verify_ms,
                dmtp_ms_opt,
                mtp_ms,
                verify_captured_graph,
            );
        }
        cur = next;
    }
    Ok(out)
}
