//! Thin `Qwen3.8-Flash-Next` MTP model adapter injecting `qwen38_sm120.cu` and
//! `qwen38_mtp_sm120.cu` into [`crate::blocks::gdn_qsa_engram_moe::mtp_drafter`] (`#1668`).

use std::sync::Arc;

pub use crate::blocks::gdn_qsa_engram_moe::mtp_drafter::*;
#[cfg(test)]
use crate::blocks::spec::mtp_host::{get, load_module};
use crate::cuda_ffi::CudaContextHandle;
#[cfg(test)]
use crate::cuda_ffi::{check_cu, DeviceBuf};
#[cfg(test)]
use crate::qwen38_gpu::{Q38_D, Q38_HC_D, Q38_VOCAB};
use crate::safetensors::ShardedSafeTensors;
#[cfg(test)]
use core::ffi::c_void;

#[cfg(test)]
macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

/// Proposal-only sampled draft gate helper (`#1546`).
#[inline]
pub fn sampled_mtp_should_draw_draft_1546(
    q_dist: Vec<(u32, f64)>,
    draft_step: usize,
    requested_k: usize,
    threshold: f32,
) -> bool {
    let p_max = crate::spec_sampling::proposal_only_max_prob(&q_dist);
    crate::generated_low_ir::spec_sampled_should_draw_draft_1546_ir(
        draft_step < requested_k,
        p_max >= threshold,
    )
}

impl Qwen38MtpDrafter {
    pub fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        max_ctx: usize,
        zero_centered: bool,
        vram_reserve: usize,
    ) -> Result<Self, String> {
        let q38_src = crate::qwen38_gpu::prefill::inline_cuda(include_str!(
            "../../../kernels/qwen38_sm120.cu"
        ));
        let mtp_src = include_str!("../../../kernels/qwen38_mtp_sm120.cu");
        Self::load_with_cuda(
            ctx,
            st,
            max_ctx,
            zero_centered,
            vram_reserve,
            &q38_src,
            mtp_src,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen38_gpu::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};

    /// Exact-size memcheck for the two MTP fusion kernels (`--padding 65536`): inputs and outputs
    /// of exactly `n` floats; `short` drops the last input element (the planted fault).
    fn mtp_kernel_cases(short: usize) -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let m = load_module(
            &ctx,
            "LEANSONIC_QWEN38_MTP_CUBIN_PATH",
            "qwen38_mtp_sm120a.cubin",
            include_str!("../../../kernels/qwen38_mtp_sm120.cu"),
        )?;
        let fl = |n: usize| {
            DeviceBuf::from_host_bytes(
                &ctx,
                &(0..n)
                    .flat_map(|i| ((i % 97) as f32 * 0.01 - 0.4).to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        };
        let only = std::env::var("LEANSONIC_EXACT_ONLY").ok();
        let run = |name: &str, grid: u32, args: &mut [*mut c_void]| -> Result<(), String> {
            if only.as_deref().is_some_and(|k| k != name) {
                return Ok(());
            }
            let f = get(&ctx, m, name)?;
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch",
                )?;
            }
            ctx.sync_compute()
        };
        for n in [Q38_D, Q38_HC_D] {
            let (x, w, out) = (
                fl(n - short)?,
                fl(n)?,
                DeviceBuf::alloc_zeroed(&ctx, n * 4)?,
            );
            let (mut px, mut pw, mut nn, mut po) = (x.ptr, w.ptr, n as i32, out.ptr);
            run("q38_mtp_rmsnorm", 1, &mut kargs![px, pw, nn, po])?;
        }
        let (hc, e) = (fl(Q38_HC_D - short)?, fl(Q38_D)?);
        let (mut ph, mut pe) = (hc.ptr, e.ptr);
        run("q38_mtp_add_bcast4", 40, &mut kargs![ph, pe])?;

        // Batched warm-up kernels (#306), `3` rows, `Grid: (_, 3)`: inputs of exactly the
        // extent they read (`short` drops the last element of the strided / row inputs).
        let rows = 3usize;
        let run_rows = |name: &str, grid: u32, args: &mut [*mut c_void]| -> Result<(), String> {
            if only.as_deref().is_some_and(|k| k != name) {
                return Ok(());
            }
            let f = get(&ctx, m, name)?;
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid,
                        rows as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch rows",
                )?;
            }
            ctx.sync_compute()
        };
        for (n, stride) in [(Q38_D, Q38_HC_D), (Q38_HC_D, Q38_HC_D)] {
            let (x, w, out) = (
                fl((rows - 1) * stride + n - short)?,
                fl(n)?,
                DeviceBuf::alloc_zeroed(&ctx, rows * n * 4)?,
            );
            let (mut px, mut pw, mut nn, mut ps, mut po) =
                (x.ptr, w.ptr, n as i32, stride as i32, out.ptr);
            run_rows("q38_mtp_rmsnorm_rows", 1, &mut kargs![px, pw, nn, ps, po])?;
        }
        let (hc, e) = (fl(rows * Q38_HC_D)?, fl(rows * Q38_D - short)?);
        let (mut ph, mut pe) = (hc.ptr, e.ptr);
        run_rows("q38_mtp_add_bcast4_rows", 40, &mut kargs![ph, pe])?;

        // Compact head (#306 Step 2): a `64`-row toy vocabulary, `n = 40` selected rows.
        if only
            .as_deref()
            .is_none_or(|k| k == "q38_mtp_q4_gemv_rows" || k == "q38_mtp_argmax_conf_rows")
        {
            let (vocab, n) = (64usize, 40usize);
            let bf16 = |v: f32| (v.to_bits() >> 16) as u16;
            let w: Vec<u8> = (0..vocab * 80 * 16)
                .map(|i| ((i * 37 + 11) % 251) as u8)
                .collect();
            let sc: Vec<u16> = (0..vocab * 80)
                .map(|i| bf16(0.01 + (i % 13) as f32 * 0.002))
                .collect();
            let bi: Vec<u16> = (0..vocab * 80)
                .map(|i| bf16(-0.05 + (i % 7) as f32 * 0.01))
                .collect();
            let x: Vec<f32> = (0..Q38_D)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
                .collect();
            let ids: Vec<i32> = (0..n as i32).map(|j| (j * 7 + 3) % vocab as i32).collect();
            let bytes16 = |v: &[u16]| v.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<u8>>();
            let (dw, dsc, dbi) = (
                DeviceBuf::from_host_bytes(&ctx, &w)?,
                DeviceBuf::from_host_bytes(&ctx, &bytes16(&sc))?,
                DeviceBuf::from_host_bytes(&ctx, &bytes16(&bi))?,
            );
            let dx = DeviceBuf::from_host_bytes(
                &ctx,
                &x[..Q38_D - 4 * short]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let dids = DeviceBuf::from_host_bytes(
                &ctx,
                &ids.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let dy = DeviceBuf::alloc_zeroed(&ctx, (n - 4 * short) * 4)?;
            let launch = |name: &str, grid: u32, block: u32, args: &mut [*mut c_void]| {
                let f = get(&ctx, m, name)?;
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            f,
                            grid,
                            1,
                            1,
                            block,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        name,
                    )?;
                }
                ctx.sync_compute()
            };
            if only.as_deref() != Some("q38_mtp_argmax_conf_rows") {
                // The red control shortens `x`; `y` keeps its full size here.
                let dy_full = DeviceBuf::alloc_zeroed(&ctx, n * 4)?;
                let (mut pw, mut ps, mut pb, mut px, mut pi, mut nr) =
                    (dw.ptr, dsc.ptr, dbi.ptr, dx.ptr, dids.ptr, n as i32);
                let mut py = if short == 0 { dy.ptr } else { dy_full.ptr };
                launch(
                    "q38_mtp_q4_gemv_rows",
                    (n as u32).div_ceil(8),
                    256,
                    &mut kargs![pw, ps, pb, px, pi, nr, py],
                )?;
                if short == 0 {
                    let mut got = vec![0.0f32; n];
                    dy.copy_to_host_f32(&mut got)?;
                    let f32_of = |u: u16| f32::from_bits(u32::from(u) << 16);
                    for (j, &r) in ids.iter().enumerate() {
                        let r = r as usize;
                        let mut want = 0.0f64;
                        for g in 0..80 {
                            let (mut dot, mut gs) = (0.0f64, 0.0f64);
                            for k in 0..32 {
                                let byte = w[(r * 80 + g) * 16 + k / 2];
                                let nib = if k % 2 == 0 { byte & 0xF } else { byte >> 4 };
                                let xv = f64::from(x[g * 32 + k]);
                                dot += f64::from(nib) * xv;
                                gs += xv;
                            }
                            want += dot * f64::from(f32_of(sc[r * 80 + g]))
                                + gs * f64::from(f32_of(bi[r * 80 + g]));
                        }
                        if (f64::from(got[j]) - want).abs() > 1e-3 * (1.0 + want.abs()) {
                            return Err(format!(
                                "q38_mtp_q4_gemv_rows row {j}: {} vs {want}",
                                got[j]
                            ));
                        }
                    }
                    eprintln!("q38_mtp_q4_gemv_rows: {n} rows match the host");
                }
            }
            if only.as_deref() != Some("q38_mtp_q4_gemv_rows") {
                let (tok, conf, pos) = (
                    DeviceBuf::alloc_zeroed(&ctx, 4)?,
                    DeviceBuf::alloc_zeroed(&ctx, 4)?,
                    DeviceBuf::alloc_zeroed(&ctx, 4)?,
                );
                // `y` holds `n - 4 short` floats; the kernel reads `n` (the planted fault).
                let (mut py, mut pi, mut nr, mut pt, mut pc, mut pp) =
                    (dy.ptr, dids.ptr, n as i32, tok.ptr, conf.ptr, pos.ptr);
                launch(
                    "q38_mtp_argmax_conf_rows",
                    1,
                    1024,
                    &mut kargs![py, pi, nr, pt, pc, pp],
                )?;
            }
        }

        // `q38_mtp_argmax_conf` (#306, `Block: 1024`): logits of exactly `248,320` floats
        // (`short` drops the last float4: a 16-byte planted fault), checked against the host.
        if only.as_deref().is_some_and(|k| k != "q38_mtp_argmax_conf") {
            return Ok(());
        }
        let logits: Vec<f32> = (0..Q38_VOCAB)
            .map(|i| ((i * 7919) % 1009) as f32 * 0.01 - 5.0 + if i == 123_457 { 4.0 } else { 0.0 })
            .collect();
        let lg = DeviceBuf::from_host_bytes(
            &ctx,
            &logits[..Q38_VOCAB - 4 * short]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let (tok, conf, pos) = (
            DeviceBuf::alloc_zeroed(&ctx, 4)?,
            DeviceBuf::alloc_zeroed(&ctx, 4)?,
            DeviceBuf::alloc_zeroed(&ctx, 4)?,
        );
        let f = get(&ctx, m, "q38_mtp_argmax_conf")?;
        let (mut pl, mut pt, mut pc, mut pp) = (lg.ptr, tok.ptr, conf.ptr, pos.ptr);
        let mut args = kargs![pl, pt, pc, pp];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f,
                    1,
                    1,
                    1,
                    1024,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch q38_mtp_argmax_conf",
            )?;
        }
        ctx.sync_compute()?;
        if short == 0 {
            let mut got = [0.0f32; 3];
            tok.copy_to_host_f32(&mut got[..1])?;
            conf.copy_to_host_f32(&mut got[1..2])?;
            pos.copy_to_host_f32(&mut got[2..3])?;
            let (t, c, p) = (got[0].to_bits() as i32, got[1], got[2].to_bits() as i32);
            let m = logits.iter().cloned().fold(f32::MIN, f32::max);
            let want_t = logits.iter().position(|&v| v == m).unwrap() as i32;
            let want_c = 1.0 / logits.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>();
            if t != want_t || (f64::from(c) - want_c).abs() > 1e-3 * want_c || p != 1 {
                return Err(format!(
                    "q38_mtp_argmax_conf: tok {t} conf {c} pos {p}, want {want_t} {want_c:.6} 1"
                ));
            }
            eprintln!("q38_mtp_argmax_conf: tok {t} conf {c:.6} (host {want_c:.6})");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn exact_size_mtp_kernels() -> Result<(), String> {
        mtp_kernel_cases(0)
    }

    #[test]
    #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
    fn exact_size_mtp_red_control() -> Result<(), String> {
        let _ = mtp_kernel_cases(1);
        Ok(())
    }

    /// Draft acceptance of the MTP head against the target's own greedy continuation
    /// (`LEANSONIC_Q38_MODEL=<dir>`, `LEANSONIC_Q38_MTP_TOKENS=<n>`): after the target emits
    /// `tok_{t+1}` from position `t`, the drafter sees `(hc_t, tok_{t+1})` and predicts `tok_{t+2}`;
    /// the target's next step decides. `LEANSONIC_Q38_MTP_POS=next` places the MTP row at `t + 1`
    /// instead of `t`.
    #[test]
    #[ignore = "requires the Qwen3.8-Flash-Next checkpoint and a CUDA device"]
    fn mtp_greedy_acceptance() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let n: usize = std::env::var("LEANSONIC_Q38_MTP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let prompt: Vec<u32> = std::env::var("LEANSONIC_Q38_MTP_PROMPT")
            .ok()
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_else(|| (0..32).map(|i| ((i * 7 + 100) % 50_000) as u32).collect());
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, prompt.len() + n + 64, true)?;
        let (ctx, hc_ptr, embed, lm_head, st) = eng.mtp_view();
        let probe = st
            .require(
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "BF16",
                &[Q38_HC_D],
            )
            .to_u16_vec();
        let zero_centered = probe
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .sum::<f32>()
            / (Q38_HC_D as f32)
            < 0.5;
        let mut mtp =
            Qwen38MtpDrafter::load(&ctx, st, prompt.len() + n + 64, zero_centered, 512 << 20)?;
        eprintln!(
            "MTP MoE in VRAM: {}, zero_centered {zero_centered}, {:.2} GiB free after load",
            mtp.moe_in_vram,
            ctx.mem_info()?.0 as f64 / (1u64 << 30) as f64
        );
        let next_pos = std::env::var("LEANSONIC_Q38_MTP_POS").as_deref() == Ok("next");
        if next_pos {
            mtp.pos = 1;
        }
        // Feed the prompt one token at a time so `d_hc` is available at every position.
        let mut toks = prompt.clone();
        let mut cur = 0u32;
        let (mut hits, mut tries) = (0usize, 0usize);
        // `drafts[j]`: the MTP draft for the token at target position `j`.
        let total = prompt.len() + n;
        let mut drafts: Vec<Option<u32>> = vec![None; total + 2];
        let (mut target_s, mut mtp_s) = (0.0f64, 0.0f64);
        for i in 0..total {
            let tok = if i < prompt.len() { prompt[i] } else { cur };
            if i >= prompt.len() {
                toks.push(tok);
                if let Some(d) = drafts[i] {
                    tries += 1;
                    hits += usize::from(d == tok);
                }
            }
            let t0 = std::time::Instant::now();
            cur = eng.forward_greedy_token(tok)?;
            let t1 = std::time::Instant::now();
            target_s += (t1 - t0).as_secs_f64();
            // The token after position `i`: the prompt's own while inside it, else the target's.
            let next = if i + 1 < prompt.len() {
                prompt[i + 1]
            } else {
                cur
            };
            let draft = mtp.step(hc_ptr, next, embed, lm_head)?;
            mtp_s += t1.elapsed().as_secs_f64();
            drafts[i + 2] = Some(draft);
        }
        eprintln!(
            "MTP greedy acceptance: {hits}/{tries} = {:.1}% (next_pos={next_pos})",
            100.0 * hits as f64 / tries.max(1) as f64
        );
        eprintln!(
            "per position: target forward {:.2} ms, MTP step {:.2} ms",
            1e3 * target_s / total as f64,
            1e3 * mtp_s / total as f64
        );
        Ok(())
    }

    /// Ranks the vocabulary for the compact draft head (#306 Step 2): greedy-decodes every
    /// prompt of `LEANSONIC_Q38_PROFILE_PROMPTS` (one comma-separated id list per line) for
    /// `LEANSONIC_Q38_MTP_TOKENS` tokens, sums the target's softmax mass per token over all
    /// positions (plus one per prompt or generated occurrence), and writes the ids by mass to
    /// `LEANSONIC_Q38_PROFILE_OUT` (little-endian `u32`).
    #[test]
    #[ignore = "needs a Qwen3.8 model (LEANSONIC_Q38_MODEL) and an SM120 GPU"]
    fn mtp_vocab_profile() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let list = std::env::var("LEANSONIC_Q38_PROFILE_PROMPTS")
            .map_err(|_| "set LEANSONIC_Q38_PROFILE_PROMPTS")?;
        let out = std::env::var("LEANSONIC_Q38_PROFILE_OUT")
            .map_err(|_| "set LEANSONIC_Q38_PROFILE_OUT")?;
        let n: usize = std::env::var("LEANSONIC_Q38_MTP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let prompts: Vec<Vec<u32>> = std::fs::read_to_string(&list)
            .map_err(|e| format!("read {list}: {e}"))?
            .lines()
            .map(|l| {
                l.split(',')
                    .filter_map(|t| t.trim().parse().ok())
                    .collect::<Vec<u32>>()
            })
            .filter(|p| !p.is_empty())
            .collect();
        let max_len = prompts.iter().map(Vec::len).max().unwrap_or(0);
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, max_len + n + 64, true)?;
        let mut mass = vec![0f64; Q38_VOCAB];
        let mut positions = 0usize;
        for (i, prompt) in prompts.iter().enumerate() {
            eng.reset()?;
            for &t in prompt {
                mass[t as usize] += 1.0;
            }
            let (mut cur, _) = eng.prefill_tokens(prompt)?;
            for _ in 0..n {
                let logits = eng.read_last_logits()?;
                let m = logits.iter().cloned().fold(f32::MIN, f32::max);
                let z: f64 = logits.iter().map(|&v| f64::from(v - m).exp()).sum();
                for (j, &v) in logits.iter().enumerate() {
                    let p = f64::from(v - m).exp() / z;
                    if p > 1e-6 {
                        mass[j] += p;
                    }
                }
                mass[cur as usize] += 1.0;
                positions += 1;
                cur = eng.forward_greedy_token(cur)?;
            }
            eprintln!("profiled prompt {}/{}", i + 1, prompts.len());
        }
        let mut ids: Vec<u32> = (0..Q38_VOCAB as u32)
            .filter(|&t| mass[t as usize] > 0.0)
            .collect();
        ids.sort_by(|&a, &b| {
            mass[b as usize]
                .total_cmp(&mass[a as usize])
                .then(a.cmp(&b))
        });
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&out, bytes).map_err(|e| format!("write {out}: {e}"))?;
        eprintln!("{positions} positions, {} ranked ids -> {out}", ids.len());
        Ok(())
    }

    fn env_prompt() -> Vec<u32> {
        std::env::var("LEANSONIC_Q38_MTP_PROMPT")
            .ok()
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_else(|| (0..32).map(|i| ((i * 7 + 100) % 50_000) as u32).collect())
    }

    /// Times `forward_verify_tokens` for `B = 1..8` against `B` serial decode steps.
    #[test]
    #[ignore = "needs a Qwen3.8 model (LEANSONIC_Q38_MODEL) and an SM120 GPU"]
    fn verify_batch_cost() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let prompt = env_prompt();
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, 4096, true)?;
        let (mut cur, _) = eng.prefill_tokens(&prompt)?;
        for _ in 0..8 {
            cur = eng.forward_greedy_token(cur)?;
        }
        let mut snap = eng.alloc_recurrent_snapshot()?;
        let reps = 20;
        for b in 1..=Q38_MAX_VERIFY_BATCH {
            let toks: Vec<u32> = (0..b)
                .map(|i| cur.wrapping_add(i as u32 * 11) % 200_000)
                .collect();
            eng.snapshot_recurrent_state(&mut snap)?;
            let serial: Vec<u32> = toks
                .iter()
                .map(|&t| eng.forward_greedy_token(t))
                .collect::<Result<_, _>>()?;
            eng.restore_recurrent_state(&snap)?;
            let batched = eng.forward_verify_tokens(&toks)?;
            eng.restore_recurrent_state(&snap)?;
            let mut v_ms = 0.0;
            for _ in 0..reps {
                let t0 = std::time::Instant::now();
                eng.forward_verify_tokens(&toks)?;
                v_ms += t0.elapsed().as_secs_f64() * 1e3;
                eng.restore_recurrent_state(&snap)?;
            }
            let mut s_ms = 0.0;
            for _ in 0..reps {
                let t0 = std::time::Instant::now();
                for &t in &toks {
                    eng.forward_greedy_token(t)?;
                }
                s_ms += t0.elapsed().as_secs_f64() * 1e3;
                eng.restore_recurrent_state(&snap)?;
            }
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                eng.snapshot_recurrent_state(&mut snap)?;
                eng.restore_recurrent_state(&snap)?;
            }
            eng.cuda_ctx().sync_compute()?;
            let sr_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!(
                "B={b}: verify {:.2} ms, serial {:.2} ms, snapshot+restore {:.3} ms, ids equal {}",
                v_ms / reps as f64,
                s_ms / reps as f64,
                sr_ms,
                serial == batched
            );
        }
        Ok(())
    }

    /// Greedy `--spec K` with the MTP drafter must emit exactly the greedy ids
    /// (`LEANSONIC_Q38_SPEC_K`, default `1,2,3`).
    #[test]
    #[ignore = "needs a Qwen3.8 model (LEANSONIC_Q38_MODEL) and an SM120 GPU"]
    fn mtp_spec_matches_greedy() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let n: usize = std::env::var("LEANSONIC_Q38_MTP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let ks: Vec<usize> = std::env::var("LEANSONIC_Q38_SPEC_K")
            .unwrap_or_else(|_| "1,2,3".into())
            .split(',')
            .filter_map(|t| t.trim().parse().ok())
            .collect();
        let prompt = env_prompt();
        let max_ctx = std::env::var("LEANSONIC_Q38_MAX_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(prompt.len() + n + 64);
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, max_ctx, true)?;

        let (first, _) = eng.prefill_tokens(&prompt)?;
        let t0 = std::time::Instant::now();
        let reference = eng.generate_greedy_tokens(first, n, &[], |_| {})?;
        let greedy_s = t0.elapsed().as_secs_f64();
        eprintln!("greedy: {:.2} tok/s", n as f64 / greedy_s);

        if std::env::var("LEANSONIC_Q38_DEMOTE").as_deref() == Ok("1") {
            let demoted = eng.demote_one_expert_layer_for_drafter()?;
            let t0 = std::time::Instant::now();
            eng.reset()?;
            let (first, _) = eng.prefill_tokens(&prompt)?;
            let again = eng.generate_greedy_tokens(first, n, &[], |_| {})?;
            eprintln!(
                "demoted one expert layer: {demoted}; greedy {:.2} tok/s, same ids {}",
                n as f64 / t0.elapsed().as_secs_f64(),
                again == reference
            );
        }
        let (ctx, _hc, embed, lm_head, st) = eng.mtp_view();
        let probe = st
            .require(
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "BF16",
                &[Q38_HC_D],
            )
            .to_u16_vec();
        let zero_centered = probe
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .sum::<f32>()
            / (Q38_HC_D as f32)
            < 0.5;
        let mut mtp = Qwen38MtpDrafter::load(&ctx, st, max_ctx, zero_centered, 512 << 20)?;
        let cache_mib: usize = std::env::var("LEANSONIC_Q38_MTP_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_EXPERT_CACHE_MIB);
        mtp.enable_expert_cache(cache_mib << 20)?;
        eprintln!(
            "MTP MoE in VRAM: {}, expert cache {:?}",
            mtp.moe_in_vram,
            mtp.expert_cache_stats()
        );
        mtp.set_compact_vocab_from_env()?;
        eprintln!("MTP head compact rows {:?}", mtp.compact_vocab_rows());
        let mut ok = true;
        for &k in &ks {
            eng.reset()?;
            mtp.reset();
            let mut stats = SpecStats::default();
            let t0 = std::time::Instant::now();
            let got = spec_generate(
                &mut eng,
                &mut mtp,
                (embed, lm_head),
                &prompt,
                n,
                k,
                &mut stats,
            )?;
            let spec_s = t0.elapsed().as_secs_f64() - stats.prompt_s;
            let first_diff = got.iter().zip(&reference).position(|(a, b)| a != b);
            let same = got == reference;
            ok &= same;
            eprintln!(
                "spec {k}: equal {same} (first diff {first_diff:?}), {} cycles, accepted {}/{} drafts ({:.1}%), {:.2} tokens/cycle, rollbacks {}, accepted-count histogram {:?}, decode {:.2} tok/s (prompt {:.0} ms) | verify {} | draft {:.0} ms extend {:.0} ms",
                stats.cycles,
                stats.accepted,
                stats.drafted,
                100.0 * stats.accepted as f64 / stats.drafted.max(1) as f64,
                n as f64 / stats.cycles as f64,
                stats.rollbacks,
                stats.accept_hist,
                n as f64 / spec_s,
                stats.prompt_s * 1e3,
                stats.verify_summary(),
                stats.draft_ms,
                stats.extend_ms
            );
        }
        // `--spec auto` (#297): SuffixDrafter + MTP under DraftPolicy must equal greedy too.
        if std::env::var("LEANSONIC_Q38_SPEC_AUTO").as_deref() != Ok("0") {
            eng.reset()?;
            mtp.reset();
            let mut stats = SpecStats::default();
            let t0 = std::time::Instant::now();
            let (cur, draft, prefill_ms) =
                spec_prefill_prompt(&mut eng, &mut mtp, (embed, lm_head), &prompt, true)?;
            let k_auto = spec_reserve_verify(&mut eng, 7, true)?;
            let got = spec_decode_tokens_auto(
                &mut eng,
                &mut mtp,
                (embed, lm_head),
                &prompt,
                cur,
                draft,
                n,
                k_auto,
                &[],
                &mut stats,
                |_| {},
            )?;
            let spec_s = t0.elapsed().as_secs_f64() - prefill_ms / 1000.0;
            let first_diff = got.iter().zip(&reference).position(|(a, b)| a != b);
            let same = got == reference;
            ok &= same;
            eprintln!(
                "spec auto: equal {same} (first diff {first_diff:?}), {} cycles, accepted {}/{} drafts, {:.2} tokens/cycle, suffix cycles {} accepted {}/{}, decode {:.2} tok/s (prompt {prefill_ms:.0} ms) | verify {} | draft {:.0} ms extend {:.0} ms | hist {:?}",
                stats.cycles,
                stats.accepted,
                stats.drafted,
                n as f64 / stats.cycles.max(1) as f64,
                stats.suffix_cycles,
                stats.suffix_accepted,
                stats.suffix_drafted,
                n as f64 / spec_s,
                stats.verify_summary(),
                stats.draft_ms,
                stats.extend_ms,
                stats.accept_hist,
            );
        }
        eprintln!(
            "expert cache (hits, lookups, slots): {:?}",
            mtp.expert_cache_stats()
        );
        eprintln!(
            "compact head: rows {:?}, full-head fallbacks {}",
            mtp.compact_vocab_rows(),
            mtp.compact_fallbacks
        );
        if !ok {
            return Err("speculative output differs from greedy".into());
        }
        Ok(())
    }
}
