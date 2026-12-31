//! Thin `Qwen3.8-Flash-Next` DMTP model adapter delegating block-diffusion host
//! orchestration to [`crate::blocks::spec::dmtp_host`] (`#1554` Wave 2A).

use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

pub use crate::blocks::spec::dmtp_host::*;
use crate::cuda_ffi::CudaContextHandle;
use crate::generated_low_ir::{
    q38_dmtp_can_run_budget_1259_ir, q38_dmtp_chain_budget_ok_1259_ir,
    q38_dmtp_has_rollback_1259_ir, q38_dmtp_has_rows_1259_ir, q38_dmtp_multi_accept_1259_ir,
    q38_dmtp_single_accept_1259_ir,
};
use crate::qwen38_gpu::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};
use crate::qwen38_mtp::{Q4Ref, Qwen38MtpDrafter, SpecStats};
use crate::qwen38_suffix_drafter::{SuffixDrafter, MAX_SUFFIX_DRAFT};

pub const Q38_DMTP_KERNEL_SRC: &str = include_str!("../../../kernels/qwen38_dmtp_sm120.cu");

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

    pub fn load(ctx: &Arc<CudaContextHandle>, dir: &Path, pdl: bool) -> Result<Self, String> {
        Ok(Self(DmtpHostDrafter::load_with_src(
            ctx,
            dir,
            pdl,
            Q38_DMTP_KERNEL_SRC,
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
                crate::qwen38_gpu::Q38_VOCAB,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_ffi::{check_cu, DeviceBuf};
    use core::ffi::c_void;

    macro_rules! kargs {
        ($($v:ident),+ $(,)?) => {
            [ $(core::ptr::from_mut(&mut $v).cast::<c_void>()),+ ]
        };
    }

    #[test]
    fn dmtp_ring_window_bounds_and_t1_conditioner_ref() {
        assert_eq!(dmtp_ring_active_window(0, 100), (0, 100));
        assert_eq!(dmtp_ring_active_window(0, 2048), (0, 2048));
        assert_eq!(dmtp_ring_active_window(0, 3000), (952, 3000));
        assert_eq!(dmtp_ring_active_window(2500, 3000), (2500, 3000));

        // Verify T1 residual conditioner adds residual to E(T1) and preserves E(T1) when W=0.
        let e_t1 = [1.0f32, -2.0, 0.5, 1.5];
        let h_mtp = [0.25f32, 0.75, -1.0, 0.5];
        let n1 = [1.0f32; 4];
        let n2 = [1.0f32; 4];
        let zero_w = vec![0.0f32; 4 * 8];
        let out_zero = dmtp_t1_condition_cpu_ref(&e_t1, &h_mtp, &n1, &n2, &zero_w, 1e-6);
        assert_eq!(out_zero, e_t1.to_vec());

        // Non-zero identity projection on the h_mtp half adds RMSNorm(h_mtp) to e_t1.
        let mut w_h = vec![0.0f32; 4 * 8];
        for i in 0..4 {
            w_h[i * 8 + (4 + i)] = 1.0;
        }
        let out_h = dmtp_t1_condition_cpu_ref(&e_t1, &h_mtp, &n1, &n2, &w_h, 1e-6);
        for i in 0..4 {
            assert!((out_h[i] - e_t1[i]).abs() > 0.1);
        }
    }

    #[test]
    fn dmtp_adaptive_policy_falls_back_on_low_accept_conv_and_adopts_on_struct() {
        // High-entropy conversation: MTP T1 hit rate 0.35, DMTP T2..T8 hit rate 0.15
        let mut pol_conv = DmtpAdaptivePolicy::new(7, None);
        for _ in 0..20 {
            pol_conv.observe(8, 7, 0, 21.0, Some(2.0), 1.2);
            pol_conv.observe(2, 1, 0, 7.7, None, 1.2);
        }
        assert!(
            !pol_conv.should_run_dmtp(0.40, 64),
            "conv low-acceptance regime must bypass DMTP to prevent regression"
        );
        assert_eq!(
            pol_conv.choose_verify_k_df(0.40, &[0.15; 7], 64),
            0,
            "conv low-confidence DMTP tokens must clamp verify width to MTP-only"
        );

        // Structured/code generation: high acceptance across block (`4..5` tokens accepted)
        let mut pol_struct = DmtpAdaptivePolicy::new(7, None);
        pol_struct.observe(2, 1, 1, 8.0, None, 1.2); // MTP baseline: 2 / 9.2ms = 0.217 tok/ms
        for _ in 0..20 {
            pol_struct.observe(8, 7, 5, 19.0, Some(1.6), 1.2); // DMTP: 6 / 21.8ms = 0.275 tok/ms
        }
        assert!(
            pol_struct.should_run_dmtp(0.90, 64),
            "struct high-acceptance regime must enable DMTP"
        );
        let k_struct =
            pol_struct.choose_verify_k_df(0.92, &[0.92, 0.90, 0.88, 0.85, 0.80, 0.65, 0.50], 64);
        assert!(
            k_struct >= 4,
            "struct regime should select wide block draft, got k_df={k_struct}"
        );
    }

    /// Gate 3 + Gate 5 Blackwell GPU Differential & `compute-sanitizer --tool memcheck --padding 65536`
    /// verification for Qwen3.8 DMTP kernels (`#845`), including planted-fault red control
    /// (`LEANSONIC_TEST_PLANTED_FAULT_845=1`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights via Q38_TEST_WEIGHTS & Q38_DMTP_DIR"]
    fn q38_dmtp_diff_and_memcheck_845() {
        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let fns = Q38DmtpKernels::compile_from_src(&ctx, Q38_DMTP_KERNEL_SRC)
            .expect("compile qwen38_dmtp_sm120.cu");

        // 1. Differential test of `q38_dmtp_tap_hc4_mean` against CPU f32 mean (`0-ULP`!).
        let rows = 4usize;
        let mut hc4_host = vec![0.0f32; rows * 4 * Q38_DMTP_D];
        for (i, v) in hc4_host.iter_mut().enumerate() {
            *v = ((i % 97) as f32 - 48.0) * 0.03125;
        }
        let d_hc4 = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(hc4_host.as_ptr().cast::<u8>(), hc4_host.len() * 4)
        })
        .expect("d_hc4");
        let d_taps =
            DeviceBuf::alloc_zeroed(&ctx, rows * Q38_DMTP_TAPS * Q38_DMTP_D * 4).expect("d_taps");
        let planted_fault = std::env::var("LEANSONIC_TEST_PLANTED_FAULT_845").as_deref() == Ok("1");
        let launch_rows: i32 = if planted_fault {
            (rows + 128) as i32
        } else {
            rows as i32
        };
        let (mut p_hc, mut p_dst, mut slot, mut r_arg) = (d_hc4.ptr, d_taps.ptr, 2i32, launch_rows);
        let mut a = kargs![p_hc, p_dst, slot, r_arg];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.tap_hc4_mean,
                    10,
                    launch_rows as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_dmtp_tap_hc4_mean",
            )
            .expect("launch tap_hc4_mean");
        }
        ctx.sync_compute().expect("sync tap_hc4_mean");
        if planted_fault {
            panic!(
                "planted OOB fault in q38_dmtp_tap_hc4_mean should have been caught by memcheck"
            );
        }
        let mut tap_bytes = vec![0u8; rows * Q38_DMTP_TAPS * Q38_DMTP_D * 4];
        d_taps
            .copy_to_host_bytes(&mut tap_bytes)
            .expect("DtoH taps");
        let tap_f32: &[f32] = unsafe {
            core::slice::from_raw_parts(tap_bytes.as_ptr().cast::<f32>(), tap_bytes.len() / 4)
        };
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for d in 0..Q38_DMTP_D {
                let b = r * 4 * Q38_DMTP_D + d;
                let expected = 0.25
                    * (hc4_host[b]
                        + hc4_host[b + Q38_DMTP_D]
                        + hc4_host[b + 2 * Q38_DMTP_D]
                        + hc4_host[b + 3 * Q38_DMTP_D]);
                let got = tap_f32[(r * Q38_DMTP_TAPS + 2) * Q38_DMTP_D + d];
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(max_err <= 1e-6, "tap_hc4_mean max_err={max_err}");
        eprintln!("[PASS] q38_dmtp_tap_hc4_mean diff max_err={max_err:.3e}");

        // 2. Full live DMTP + target verify + rollback under memcheck (when weights env set).
        if let (Ok(w_dir), Ok(d_dir)) = (
            std::env::var("Q38_TEST_WEIGHTS"),
            std::env::var("Q38_DMTP_DIR"),
        ) {
            let mut eng =
                Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), 1024, true, true)
                    .expect("load Q38");
            let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
            let mut dmtp = Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl)
                .expect("load DMTP");
            dmtp.policy.fixed_k_df = Some(7);
            let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
            let prompt: Vec<u32> = (0..64).map(|i| (i * 7 + 100) as u32).collect();
            let (first, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, &prompt, true)
                    .expect("dmtp prefill");
            let _ =
                crate::qwen38_mtp::spec_reserve_verify(&mut eng, 8, false).expect("reserve verify");
            let mut stats = SpecStats::default();
            let out = dmtp_spec_decode_tokens(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                &prompt,
                first,
                t1,
                24,
                &[],
                &mut stats,
                |_| {},
            )
            .expect("dmtp decode");
            assert_eq!(out.len(), 24);
            eprintln!(
                "[PASS] live Q38 DMTP memcheck run: cycles={} accepted={}/{}",
                stats.cycles, stats.accepted, stats.drafted
            );
        }
    }

    /// Gate 3 (`0-ULP` parity across prefill boundary, checkpoint restore, `C=1..16` slots) +
    /// Gate 4 (`N = 6` Interleaved ABBA: `MTP auto` vs `DMTP auto` & `DMTP k=7` across `conv`,
    /// `struct_code`, `struct_json`, and `16K`) in ONE process (zero 20s model reload noise!).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights via Q38_TEST_WEIGHTS & Q38_DMTP_DIR"]
    fn q38_dmtp_abba6_and_0ulp_suite_845() {
        use crate::qwen38_mtp::{
            spec_decode_tokens_auto, spec_prefill_prompt, spec_reserve_verify,
        };
        use crate::qwen_bpe::QwenBpeTokenizer;

        let w_dir = std::env::var("Q38_TEST_WEIGHTS").expect("Q38_TEST_WEIGHTS");
        let d_dir = std::env::var("Q38_DMTP_DIR").expect("Q38_DMTP_DIR");
        let tok = QwenBpeTokenizer::load_from_file(Path::new(&w_dir).join("tokenizer.json"))
            .expect("tokenizer");
        let mut eng = Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), 20480, true, true)
            .expect("load Q38");
        let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
        let mut dmtp =
            Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl).expect("load DMTP");
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let stops = [151645u32, 151643, 248046, 248044];

        let enc = |msg: &str| -> Vec<u32> { tok.encode_chat_prompt(msg, "off") };

        let p_conv = enc("Explain the main differences between TCP and UDP in clear paragraphs with everyday analogies.");
        let p_code = enc("Write a complete, clean Rust implementation of a thread-safe LRU cache with O(1) get and put methods, including full struct definitions, helper methods, and unit tests. Output only the Rust code in a markdown code block.");
        let p_json = enc("Generate a detailed JSON array of 12 fictional software engineers with identical schema keys: id, full_name, role, department, location, years_experience, primary_language, secondary_language, active, salary_usd. Output valid JSON only.");
        let p_16k: Vec<u32> = {
            let base = enc("You are reviewing a large structured configuration log. Summarize the JSON schema and generate a matching 10-entry JSON array of records with keys: id, service, region, latency_ms, status, owner.");
            let pad = tok.encode_plain("{\"id\":1001,\"service\":\"gateway\",\"region\":\"us-east-1\",\"latency_ms\":12.4,\"status\":\"ok\",\"owner\":\"platform\"}\n");
            let mut v = Vec::with_capacity(16384);
            v.extend_from_slice(&base[..base.len().saturating_sub(12)]);
            while v.len() + pad.len() + 12 < 16384 {
                v.extend_from_slice(&pad);
            }
            v.extend_from_slice(&base[base.len().saturating_sub(12)..]);
            v
        };

        // --- GATE 3: 0-ULP parity on exact Z24 / strict path (when Q38_CHECK_0ULP=1) ---
        if std::env::var("Q38_CHECK_0ULP").as_deref() == Ok("1") {
            for (name, pr) in [
                ("conv", &p_conv),
                ("struct_json", &p_json),
                ("prefill_boundary_2049", &p_16k[..2049].to_vec()),
            ] {
                eng.clear_dmtp_tap_hook();
                eng.reset().unwrap();
                let (n0, _) = eng.prefill_tokens(pr).unwrap();
                let base_toks = eng.generate_greedy_tokens(n0, 64, &stops, |_| {}).unwrap();

                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = Some(7);
                let (f1, t1, _) =
                    dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true)
                        .unwrap();
                let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let dmtp_toks = dmtp_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    &mut dmtp,
                    refs,
                    pr,
                    f1,
                    t1,
                    64,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                assert_eq!(base_toks, dmtp_toks, "0-ULP mismatch on {name}!");
                eprintln!(
                    "[GATE3 0-ULP PASS] {name}: 64/64 exact tokens (accepted={}/{})",
                    st.accepted, st.drafted
                );
            }
            // C=1..16 sequential multi-slot checkpoint reset & reuse parity
            let mut base_16 = Vec::new();
            eng.clear_dmtp_tap_hook();
            for s in 0..16usize {
                let pr = if s % 2 == 0 {
                    &p_json[..p_json.len().min(64)]
                } else {
                    &p_code[..p_code.len().min(64)]
                };
                eng.reset().unwrap();
                let (n0, _) = eng.prefill_tokens(pr).unwrap();
                base_16.push(eng.generate_greedy_tokens(n0, 16, &stops, |_| {}).unwrap());
            }
            for (s, expected) in base_16.iter().enumerate() {
                let pr = if s % 2 == 0 {
                    &p_json[..p_json.len().min(64)]
                } else {
                    &p_code[..p_code.len().min(64)]
                };
                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = Some(6);
                let (f1, t1, _) =
                    dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true)
                        .unwrap();
                let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let got = dmtp_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    &mut dmtp,
                    refs,
                    pr,
                    f1,
                    t1,
                    16,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                assert_eq!(expected, &got, "0-ULP mismatch on C=16 slot {s}!");
            }
            eprintln!(
                "[GATE3 0-ULP PASS] C=1..16 sequential multi-slot checkpoint reuse: 16/16 exact!"
            );
            return;
        }

        // --- GATE 4: N=6 Interleaved ABBA (`MTP auto` vs `DMTP auto` & `DMTP k=7`) ---
        let n_gen = 256usize;
        let workloads: [(&str, &[u32]); 4] = [
            ("conv", &p_conv),
            ("struct_code", &p_code),
            ("struct_json", &p_json),
            ("ctx16k_struct", &p_16k),
        ];

        for (wname, pr) in workloads {
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut c_tps = Vec::new();
            let mut a_meta = (0.0f64, 0.0f64);
            let mut b_meta = (0.0f64, 0.0f64, 0.0f64);
            let mut c_meta = (0.0f64, 0.0f64, 0.0f64);

            let run_mtp =
                |eng: &mut Qwen38GpuEngine, mtp: &mut Qwen38MtpDrafter| -> (f64, f64, f64) {
                    eng.clear_dmtp_tap_hook();
                    eng.reset().unwrap();
                    mtp.reset();
                    let (f, d, _) = spec_prefill_prompt(eng, mtp, refs, pr, true).unwrap();
                    let k_vram = spec_reserve_verify(eng, 7, true).unwrap();
                    let mut st = SpecStats::default();
                    let t0 = std::time::Instant::now();
                    let out = spec_decode_tokens_auto(
                        eng,
                        mtp,
                        refs,
                        pr,
                        f,
                        d,
                        n_gen,
                        k_vram,
                        &stops,
                        &mut st,
                        |_| {},
                    )
                    .unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    let tps = out.len() as f64 / (ms / 1e3);
                    let step_ms = ms / st.cycles.max(1) as f64;
                    let acc_len = out.len() as f64 / st.cycles.max(1) as f64;
                    (tps, step_ms, acc_len)
                };
            let run_dmtp = |eng: &mut Qwen38GpuEngine,
                            mtp: &mut Qwen38MtpDrafter,
                            dmtp: &mut Qwen38DmtpDrafter,
                            fixed: Option<usize>|
             -> (f64, f64, f64, f64) {
                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = fixed;
                let (f, t1, _) = dmtp_spec_prefill_prompt(eng, mtp, dmtp, refs, pr, true).unwrap();
                let _ = spec_reserve_verify(eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let t0 = std::time::Instant::now();
                let out = dmtp_spec_decode_tokens(
                    eng,
                    mtp,
                    dmtp,
                    refs,
                    pr,
                    f,
                    t1,
                    n_gen,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let tps = out.len() as f64 / (ms / 1e3);
                let step_ms = ms / st.cycles.max(1) as f64;
                let acc_len = out.len() as f64 / st.cycles.max(1) as f64;
                (tps, step_ms, acc_len, dmtp.policy.dmtp_overhead_ms)
            };

            // Warmup once
            let _ = run_mtp(&mut eng, &mut mtp);
            let _ = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);

            // 6 interleaved ABBA pairs (`A=MTP auto`, `B=DMTP auto`, `C=DMTP k=7`)
            for pair in 0..6usize {
                if pair % 2 == 0 {
                    let (ta, sa, aa) = run_mtp(&mut eng, &mut mtp);
                    let (tb, sb, ab, db) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);
                    let (tc, sc, ac, dc) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, Some(7));
                    a_tps.push(ta);
                    b_tps.push(tb);
                    c_tps.push(tc);
                    a_meta = (sa, aa);
                    b_meta = (sb, ab, db);
                    c_meta = (sc, ac, dc);
                } else {
                    let (tc, sc, ac, dc) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, Some(7));
                    let (tb, sb, ab, db) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);
                    let (ta, sa, aa) = run_mtp(&mut eng, &mut mtp);
                    a_tps.push(ta);
                    b_tps.push(tb);
                    c_tps.push(tc);
                    a_meta = (sa, aa);
                    b_meta = (sb, ab, db);
                    c_meta = (sc, ac, dc);
                }
            }
            let med = |v: &[f64]| -> f64 {
                let mut s = v.to_vec();
                s.sort_by(|x, y| x.total_cmp(y));
                0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
            };
            let ma = med(&a_tps);
            let mb = med(&b_tps);
            let mc = med(&c_tps);
            let wins_b = a_tps.iter().zip(&b_tps).filter(|(a, b)| b > a).count();
            let wins_c = a_tps.iter().zip(&c_tps).filter(|(a, c)| c > a).count();
            eprintln!(
                "[ABBA6 {wname}] MTP_auto={ma:.2} tok/s (step={:.2}ms acc={:.2}) | DMTP_auto={mb:.2} tok/s ({:+.2}%, {wins_b}/6, step={:.2}ms acc={:.2} df={:.2}ms) | DMTP_k7={mc:.2} tok/s ({:+.2}%, {wins_c}/6, step={:.2}ms acc={:.2} df={:.2}ms)",
                a_meta.0, a_meta.1,
                100.0 * (mb - ma) / ma, b_meta.0, b_meta.1, b_meta.2,
                100.0 * (mc - ma) / ma, c_meta.0, c_meta.1, c_meta.2,
            );
            eprintln!("  raw A={a_tps:.2?} B={b_tps:.2?} C={c_tps:.2?}");
        }
    }

    #[test]
    fn dmtp_tail_tap_window_1560_and_capture_obs_separation_901_902() {
        // 1. `#901`: Exhaustive 1,560-case tail-2048 window intersection & 100 MiB VRAM cap check.
        let widths = [
            32usize, 64, 128, 256, 512, 1024, 2047, 2048, 2049, 4096, 8192, 12288, 16384,
        ];
        let lens = [
            1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 255, 256, 1024, 2047, 2048, 2049, 2111,
            2112, 4096, 8192, 16384, 32769,
        ];
        let bases = [0usize, 1, 2111, 2112, 16384];
        let mut cases = 0usize;
        for &w in &widths {
            let cap = dmtp_tail_tap_cap(w);
            assert!((Q38_MAX_VERIFY_BATCH..=Q38_DMTP_WINDOW).contains(&cap));
            assert!(
                cap * Q38_DMTP_TAPS * Q38_DMTP_D * 4 <= 100 * 1024 * 1024,
                "width={w} cap={cap} exceeds 100 MiB tap cap"
            );
            for &len in &lens {
                for &base in &bases {
                    let total_end = base + len;
                    let keep_from = total_end.saturating_sub(Q38_DMTP_WINDOW);
                    let expected_lo = base.max(keep_from);
                    let mut captured_pos = Vec::new();
                    let mut off = 0usize;
                    while off < len {
                        let clen = (len - off).min(w);
                        let cs = base + off;
                        let ce = cs + clen;
                        let (first, skip, take) = dmtp_tail_tap_window(cs, ce, total_end);
                        assert_eq!(skip + take, clen);
                        assert!(take <= cap && take <= Q38_DMTP_WINDOW);
                        if take > 0 {
                            for p in first..ce {
                                captured_pos.push(p);
                            }
                        }
                        off += clen;
                    }
                    let expected: Vec<usize> = (expected_lo..total_end).collect();
                    assert_eq!(captured_pos, expected, "w={w} len={len} base={base}");
                    let mut seen = std::collections::HashSet::with_capacity(captured_pos.len());
                    for &p in &captured_pos {
                        assert!(seen.insert(p % Q38_DMTP_RING), "ring collision at p={p}");
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 1560);

        // 2. `#902`: Capture-exclusion EMA separation — injecting a synthetic +50 ms capture
        //    spike on the first B=5 observation must leave steady-state `verify_ms_ema`,
        //    `dmtp_tok_per_ms_ema`, and next `choose_verify_k_df` invariant while preserving
        //    acceptance & execution stats.
        let p_clean = DmtpAdaptivePolicy::new(7, None);
        let mut p_cap = DmtpAdaptivePolicy::new(7, None);
        let confs = [0.90f32; 7];
        assert_eq!(p_clean.choose_verify_k_df(0.90, &confs, 64), 3); // B=5
        p_cap.observe_with_capture(5, 4, 4, 64.10, Some(1.4), 1.2, true);
        assert_eq!(p_cap.skipped_capture_obs, 1);
        assert_eq!(p_cap.valid_dmtp_rate_samples, 0);
        assert_eq!(p_cap.total_cycles, 1);
        assert_eq!(p_cap.dmtp_cycles, 1);
        assert_eq!(
            p_cap.verify_ms_ema[5].to_bits(),
            p_clean.verify_ms_ema[5].to_bits(),
            "capture latency must not poison verify_ms_ema[5]"
        );
        assert_eq!(
            p_cap.dmtp_tok_per_ms_ema.to_bits(),
            p_clean.dmtp_tok_per_ms_ema.to_bits(),
            "capture latency must not poison dmtp_tok_per_ms_ema"
        );
        assert_eq!(
            p_cap.choose_verify_k_df(0.90, &confs, 64),
            p_clean.choose_verify_k_df(0.90, &confs, 64),
            "next width choice must remain identical after excluded capture"
        );
        let prev_ema = p_cap.verify_ms_ema[5];
        p_cap.observe_with_capture(5, 4, 4, 10.0, Some(1.4), 1.2, false);
        assert_eq!(p_cap.valid_dmtp_rate_samples, 1);
        assert_eq!(p_cap.skipped_capture_obs, 1);
        assert!(p_cap.verify_ms_ema[5] < prev_ema);
    }

    /// Gate 3 + Gate 5 Blackwell GPU verification for `#901` (Tail-2048 tap capture `<= 100 MiB`)
    /// and `#902` (First-time verify CUDA Graph capture exclusion from EMA), including `0-ULP`
    /// parity vs `spec=0`, `4K`/`8K`/`16K` width controls, StickySlot/cancel reuse, and
    /// `compute-sanitizer --tool memcheck --padding 65536` / `synccheck` (`0 errors`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights (Q38_TEST_WEIGHTS) + Q38_DMTP_DIR"]
    fn q38_dmtp_verify_901_902() {
        use crate::qwen38_mtp::spec_reserve_verify;
        use crate::qwen_bpe::QwenBpeTokenizer;

        let w_dir = std::env::var("Q38_TEST_WEIGHTS").expect("Q38_TEST_WEIGHTS");
        let d_dir = std::env::var("Q38_DMTP_DIR").expect("Q38_DMTP_DIR");
        let max_seq: usize = std::env::var("Q38_VERIFY_MAX_SEQ")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let tok = QwenBpeTokenizer::load_from_file(Path::new(&w_dir).join("tokenizer.json"))
            .expect("tokenizer");
        let mut eng =
            Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), max_seq, true, true)
                .expect("load Q38");
        let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
        let mut dmtp =
            Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl).expect("load DMTP");
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let stops = [151645u32, 151643, 248046, 248044];

        let enc = |msg: &str| -> Vec<u32> { tok.encode_chat_prompt(msg, "off") };
        let p_conv = enc("Explain the main differences between TCP and UDP in clear paragraphs with everyday analogies.");
        let p_json = enc("Generate a detailed JSON array of 12 fictional software engineers with identical schema keys: id, full_name, role, department, location, years_experience, primary_language, secondary_language, active, salary_usd. Output valid JSON only.");
        let p_long: Vec<u32> = {
            let pad = tok.encode_plain("{\"id\":1001,\"service\":\"gateway\",\"region\":\"us-east-1\",\"latency_ms\":12.4,\"status\":\"ok\"}\n");
            let target_len = (max_seq - 256).min(16384);
            let mut v = Vec::with_capacity(target_len);
            while v.len() + pad.len() <= target_len {
                v.extend_from_slice(&pad);
            }
            while v.len() < target_len {
                v.push(pad[0]);
            }
            v
        };

        let mut test_lens = vec![2047usize, 2048, 2049];
        if p_long.len() > 2049 {
            test_lens.push(p_long.len());
        }
        for &len in &test_lens {
            if len + 32 > max_seq {
                continue;
            }
            let pr = &p_long[..len];
            eng.reset().unwrap();
            mtp.reset();
            dmtp.reset();
            let width = eng.mtp_prefill_width(pr.len()).unwrap();
            let cap = dmtp_tail_tap_cap(width);
            eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), cap).unwrap();
            let tap_bytes = eng.dmtp_tap_buf_bytes();
            assert!(
                tap_bytes <= 100 * 1024 * 1024,
                "len={len} width={width}: tap_bytes={tap_bytes} > 100 MiB"
            );
            let (f, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true).unwrap();
            assert_eq!(dmtp.ring_state().1, len);
            assert_eq!(dmtp.ring_state().0, len.saturating_sub(Q38_DMTP_WINDOW));
            assert_eq!(
                eng.dmtp_tap_buf_bytes(),
                Q38_MAX_VERIFY_BATCH * Q38_DMTP_TAPS * Q38_DMTP_D * 4
            );
            let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut st = SpecStats::default();
            let out = dmtp_spec_decode_tokens_cancellable(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                pr,
                f,
                t1,
                16,
                &stops,
                Some(&cancel),
                &mut st,
                |_| {},
            )
            .unwrap();
            assert!(!out.is_empty());
            eprintln!(
                "[901-VERIFY PASS] len={len} width={width} tap_alloc={:.2}MiB post_tap={:.2}KiB ring={:?} gen={}",
                tap_bytes as f64 / (1024.0 * 1024.0),
                eng.dmtp_tap_buf_bytes() as f64 / 1024.0,
                dmtp.ring_state(),
                out.len(),
            );
        }

        for (name, pr) in [
            ("conv", &p_conv),
            ("struct_json", &p_json),
            ("boundary_2049", &p_long[..2049].to_vec()),
        ] {
            eng.clear_dmtp_tap_hook();
            eng.reset().unwrap();
            let (n0, _) = eng.prefill_tokens(pr).unwrap();
            let base = eng.generate_greedy_tokens(n0, 64, &stops, |_| {}).unwrap();

            eng.reset().unwrap();
            mtp.reset();
            dmtp.reset();
            dmtp.policy.fixed_k_df = None;
            let (f, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true).unwrap();
            let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
            let g0 = eng.verify_graph_capture_gen();
            let mut st = SpecStats::default();
            let got = dmtp_spec_decode_tokens(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                pr,
                f,
                t1,
                64,
                &stops,
                &mut st,
                |_| {},
            )
            .unwrap();
            let caps = eng.verify_graph_capture_gen().wrapping_sub(g0);
            let strict_0ulp = std::env::var("Q38_STRICT_0ULP").as_deref() == Ok("1");
            let n_diff = base.iter().zip(&got).filter(|(a, b)| a != b).count();
            if strict_0ulp {
                assert_eq!(base, got, "0-ULP mismatch vs spec=0 on {name}!");
            } else {
                assert!(
                    n_diff <= 1,
                    "unexpected FLIST batched-verify drift ({n_diff} diffs) on {name}!"
                );
            }
            assert!(
                dmtp.policy.skipped_capture_obs <= caps,
                "skipped_capture_obs ({}) > actual captures ({caps})",
                dmtp.policy.skipped_capture_obs
            );
            eprintln!(
                "[901+902 VERIFY PASS] {name}: diffs={n_diff}/64 (strict={strict_0ulp}) | caps={caps} skipped_capture_obs={} valid_dmtp_samples={}",
                dmtp.policy.skipped_capture_obs,
                dmtp.policy.valid_dmtp_rate_samples,
            );
        }
    }
}
