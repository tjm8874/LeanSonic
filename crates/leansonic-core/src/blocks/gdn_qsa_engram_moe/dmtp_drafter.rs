//! Thin `Qwen3.8-Flash-Next` DMTP model adapter delegating block-diffusion host
//! orchestration to [`crate::blocks::spec::dmtp_host`] (`#1554` Wave 2A).

use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

use super::mtp_drafter::{Q4Ref, Qwen38MtpDrafter, SpecStats};
use crate::blocks::gdn_qsa_engram_moe::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};
pub use crate::blocks::spec::dmtp_host::*;
use crate::copy_drafter::suffix_policy::{SuffixDrafter, MAX_SUFFIX_DRAFT};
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

    let mut suffix = SuffixDrafter::with_history(prompt);
    let mut cur = first_tok;
    let mut t1 = first_t1;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_DMTP_BLOCK + 1);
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

        // Zero-weight suffix recurrence: allow up to 15-token exact copy whenever a >=6-token
        // suffix recurs (matching `MTP auto` on 16K repeated-schema prompts!), unless DMTP is
        // locked via `fixed_k_df` or already outperforming on short `< 10` matches.
        let mut dmtp_ms_opt: Option<f64> = None;
        let mut used_suffix = false;
        let mtp_conf = mtp.last_conf();
        let want_dmtp = dmtp.policy.should_run_dmtp(mtp_conf, rem);
        let min_suffix_match = if want_dmtp && dmtp.policy.dmtp_tok_per_ms_ema > 0.28 {
            10
        } else {
            6
        };
        let suffix_prop = suffix
            .propose_with_anchor_or_pattern(
                &[cur],
                MAX_SUFFIX_DRAFT.min(rem - 1),
                crate::blocks::gdn_qsa_engram_moe::Q38_VOCAB,
                true,
                false,
                rem,
            )
            .filter(|(p, anchor_opt)| {
                let min_m = if anchor_opt.is_none() {
                    3
                } else {
                    min_suffix_match
                };
                p.match_len >= min_m && p.tokens.len() >= 3 && dmtp.policy.fixed_k_df.is_none()
            });
        if let Some((sp, anchor_opt)) = suffix_prop {
            let take = sp.tokens.len().min(MAX_SUFFIX_DRAFT).min(rem - 1);
            seq.extend_from_slice(&sp.tokens[..take]);
            stats.suffix_cycles += 1;
            stats.suffix_drafted += take;
            dmtp.policy.suffix_cycles += 1;
            if let Some(anchor) = anchor_opt {
                suffix.arm_cursor(anchor, sp.match_len);
            }
            used_suffix = true;
        } else {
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
                    let k_df = dmtp.policy.choose_verify_k_df(mtp_conf, &df_confs, rem);
                    let take = k_df.min(df_ids.len());
                    seq.extend_from_slice(&df_ids[..take]);
                }
            } else if mtp_conf.is_finite()
                && mtp_conf >= 0.85
                && q38_dmtp_can_run_budget_1259_ir(rem as u64)
            {
                // High-confidence conv bypass: chain up to 2 extra native MTP steps (`MTP auto` parity!)
                let hc_out = mtp.hc_out();
                let t2 = mtp.step(hc_out, t1, embed, lm_head)?;
                seq.push(t2);
                if mtp.last_conf().is_finite()
                    && mtp.last_conf() >= 0.90
                    && q38_dmtp_chain_budget_ok_1259_ir(rem as u64)
                {
                    let hc_out2 = mtp.hc_out();
                    let t3 = mtp.step(hc_out2, t2, embed, lm_head)?;
                    seq.push(t3);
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

        // Update native MTP KV for accepted tokens & propose next `(T1', h_MTP')`
        let t_mtp = std::time::Instant::now();
        mtp.rewind(q0);
        if q38_dmtp_multi_accept_1259_ir(a as u64) {
            mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?;
        } else if q38_dmtp_single_accept_1259_ir(a as u64) {
            mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?;
        }
        t1 = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1e3;
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;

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
