//! Thin `Qwen3.8-Flash-Next` MTP model adapter delegating host orchestration to
//! [`crate::blocks::spec::mtp_host`] & [`crate::blocks::spec::mtp::SpecVerifyRunner`] (`#1554` Wave 2A).

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

pub use crate::blocks::spec::mtp::{
    Group32Ref, Q4Ref, SpecStats, SpecTargetModel, SpecVerifyRunner,
};
#[cfg(test)]
use crate::blocks::spec::mtp_host::{get, load_module};
pub use crate::blocks::spec::mtp_host::{
    MtpHostDrafter, MtpKvFastPath, DEFAULT_EXPERT_CACHE_MIB, MTP,
};
#[cfg(test)]
use crate::cuda_ffi::{check_cu, DeviceBuf};
use crate::cuda_ffi::{CUdeviceptr, CUstream, CudaContextHandle};
use crate::generated_low_ir as low_ir;
#[cfg(test)]
use crate::qwen38_gpu::Q38_HC_D;
use crate::qwen38_gpu::{Q38_D, Q38_VOCAB};
use crate::safetensors::ShardedSafeTensors;
#[cfg(test)]
use core::ffi::c_void;

#[cfg(test)]
macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

impl MtpKvFastPath for crate::qwen38_gpu::Qwen38GpuEngine {
    fn try_project_f32_wide(
        &self,
        stream: CUstream,
        mat: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<bool, String> {
        crate::qwen38_gpu::Qwen38GpuEngine::try_project_f32_wide(
            self, stream, mat, x, y, rows, cols, batch,
        )
    }

    fn try_mtp_hc_wide(
        &self,
        stream: CUstream,
        down: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        up: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        normed: CUdeviceptr,
        low: CUdeviceptr,
        mixed: CUdeviceptr,
        n: usize,
    ) -> Result<bool, String> {
        crate::qwen38_gpu::Qwen38GpuEngine::try_mtp_hc_wide(
            self, stream, down, up, normed, low, mixed, n,
        )
    }
}

impl SpecTargetModel for crate::qwen38_gpu::Qwen38GpuEngine {
    #[inline]
    fn vocab_size(&self) -> usize {
        Q38_VOCAB
    }

    #[inline]
    fn max_verify_batch(&self) -> usize {
        crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT
    }

    fn forward_verify_tokens(&mut self, seq: &[u32]) -> Result<Vec<u32>, String> {
        crate::qwen38_gpu::Qwen38GpuEngine::forward_verify_tokens(self, seq)
    }

    fn copy_verify_logits_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        crate::qwen38_gpu::Qwen38GpuEngine::copy_verify_logits_row(self, row, out)
    }

    fn commit_or_rollback_verify_row(&mut self, commit_row: usize) -> Result<(), String> {
        crate::qwen38_gpu::Qwen38GpuEngine::commit_or_rollback_verify_row(self, commit_row)
    }
}

pub struct Qwen38MtpDrafter(pub MtpHostDrafter);

impl Deref for Qwen38MtpDrafter {
    type Target = MtpHostDrafter;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Qwen38MtpDrafter {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Qwen38MtpDrafter {
    /// Returns `true` when the checkpoint contains the built-in `language_model.mtp.*` head.
    pub fn has_mtp_weights(eng: &crate::qwen38_gpu::Qwen38GpuEngine) -> bool {
        eng.sharded_safetensors()
            .get(&format!("{MTP}.pre_fc_norm_embedding.weight"))
            .is_some()
    }

    /// Borrows `(embed, lm_head)` `Q4Ref` handles from a loaded [`crate::qwen38_gpu::Qwen38GpuEngine`].
    pub fn target_q4_refs(eng: &crate::qwen38_gpu::Qwen38GpuEngine) -> (Q4Ref, Q4Ref) {
        let (ew, esc, ebi) = eng.embed_ptrs();
        let (lw, lsc, lbi, lrows, lcols) = eng.lm_head_ptrs();
        (
            Q4Ref {
                w: ew,
                sc: esc,
                bi: ebi,
                rows: Q38_VOCAB as i32,
                cols: Q38_D as i32,
            },
            Q4Ref {
                w: lw,
                sc: lsc,
                bi: lbi,
                rows: lrows,
                cols: lcols,
            },
        )
    }

    /// Convenience constructor loading `language_model.mtp.*` directly from a loaded [`crate::qwen38_gpu::Qwen38GpuEngine`].
    pub fn load_for_engine(eng: &crate::qwen38_gpu::Qwen38GpuEngine) -> Result<Self, String> {
        let mut mtp = Self::load(
            eng.cuda_ctx(),
            eng.sharded_safetensors(),
            eng.max_ctx,
            eng.zero_centered_norms(),
            128 << 20,
        )?;
        // Hot-expert VRAM cache for a pinned MoE slab (#306): `LEANSONIC_Q38_MTP_CACHE_MIB`.
        // When unset, leave >= 292 MiB free so all 36 GDN speculative verify checkpoints
        // (`~205 MiB` + `16 MiB` VerifyCkptSlab reserve) and `batch_bufs` (`~40 MiB`) stay 100% in VRAM.
        let cache_mib: usize = match std::env::var("LEANSONIC_Q38_MTP_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            Some(explicit) => explicit,
            None => eng
                .cuda_ctx()
                .mem_info()
                .map(|(free, _)| {
                    (free.saturating_sub(292 << 20) >> 20).min(DEFAULT_EXPERT_CACHE_MIB)
                })
                .unwrap_or(DEFAULT_EXPERT_CACHE_MIB),
        };
        mtp.enable_expert_cache(cache_mib << 20)?;
        eprintln!(
            "[Qwen38MtpDrafter] Loaded 1-layer QSA+MoE MTP drafter (z24={}, moe_in_vram={}, expert cache {} slots)",
            mtp.z24_bases.is_some(),
            mtp.moe_in_vram,
            mtp.expert_cache_stats().map_or(0, |c| c.2)
        );
        mtp.set_compact_vocab_from_env()?;
        if let Some(n) = mtp.compact_vocab_rows() {
            eprintln!("[Qwen38MtpDrafter] compact draft vocabulary: {n} rows");
        }
        Ok(mtp)
    }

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
        Ok(Self(MtpHostDrafter::load_with_sources(
            ctx,
            st,
            max_ctx,
            zero_centered,
            vram_reserve,
            &q38_src,
            mtp_src,
            crate::qwen38_gpu::pack_z24_sb_slice,
            crate::qwen38_norm::offset,
        )?))
    }

    pub(crate) fn step_kv_only_rows_with_engine(
        &mut self,
        eng: &crate::qwen38_gpu::Qwen38GpuEngine,
        hc_rows: CUdeviceptr,
        toks: &[u32],
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<(), String> {
        self.0
            .step_kv_only_rows_with_fast_path(eng, hc_rows, toks, embed, lm_head)
    }
}

/// Greedy speculative decode with the built-in MTP drafter: `k` (`1..=7`) chained drafts per
/// cycle, one `forward_verify_tokens(&[cur, d1..dk])`, then the drafter re-runs the accepted
/// positions with the target's own HC rows (draft extend). The emitted ids equal plain greedy
/// decode because the verify path is batch-invariant (`0-ULP`, #256).
///
/// The target must hold `48/48` Z24 layers (the batched verify path). A partial accept rolls the
/// target back to the accepted row with `commit_or_rollback_verify_row` (per-row checkpoints, #264).
pub fn spec_generate(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    n: usize,
    k: usize,
    stats: &mut SpecStats,
) -> Result<Vec<u32>, String> {
    spec_generate_streaming(eng, mtp, refs, prompt, n, k, &[], stats, |_| {})
}

/// Reserves VRAM verify checkpoints for up to `k_max` drafts per cycle after a speculative
/// prompt (#306) and returns the depth they support in VRAM.
///
/// The checkpoints fall back to mapped host memory when VRAM is short, which slows every
/// verify (`B = 2`: `9.9 -> 12.2 ms` on RTX PRO 5000), and they compete for VRAM with the wide
/// prompt workspace (#302): reserved before the prompt they left it `256` rows instead of
/// `1024` (`2048`-token prompt: `1270` vs `1900` tok/s). So [`spec_prefill_prompt`] frees them
/// and its workspace, and this runs between the prompt and decode (freeing the workspace too,
/// if a caller still holds it). With `adaptive` (`--spec auto`) the depth shrinks to `3, 2, 1`
/// until the rows fit in VRAM; fixed-depth callers keep `k_max` even in host memory.
pub fn spec_reserve_verify(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    k_max: usize,
    adaptive: bool,
) -> Result<usize, String> {
    // `VerifyCkptSlab` keeps 16 MiB free per slab; keep >= 32 MiB headroom overall.
    const MARGIN: usize = crate::generated_spec::Q38_MTP_SPEC_RESERVE_MARGIN_SSOT;
    let k_max = low_ir::q38_mtp_spec_clamp_k_1117_ir(k_max as u64) as usize;
    // `LEANSONIC_Q38_SPEC_RESERVE=any`: keep `k_max` even when its rows only fit in host memory.
    let adaptive = adaptive && std::env::var("LEANSONIC_Q38_SPEC_RESERVE").as_deref() != Ok("any");
    if low_ir::q38_mtp_reserve_already_ok_1117_ir(
        eng.reserved_verify_rows() as u64,
        k_max as u64,
        eng.verify_rows_in_vram(),
    ) {
        return Ok(k_max);
    }
    let debug = std::env::var("LEANSONIC_Q38_SPEC_DEBUG").as_deref() == Ok("1");
    let row = eng.verify_row_bytes();
    eng.release_verify_rows()?;
    let free =
        |eng: &crate::qwen38_gpu::Qwen38GpuEngine| eng.cuda_ctx().mem_info().map_or(0, |(f, _)| f);
    let mut depths = Vec::new();
    if low_ir::q38_spec_reserve_adaptive_wide_1366_ir(adaptive, k_max as u64) {
        let suffix_cap = crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH - 1;
        if low_ir::q4_mtp_commit_has_more_1366_ir(k_max as u64, suffix_cap as u64) {
            depths.push(suffix_cap);
        }
    }
    depths.push(k_max);
    if adaptive {
        depths.extend([8, 3, 2, 1].into_iter().filter(|&k| k < k_max));
    }
    for &k in &depths {
        if !low_ir::q38_mtp_reserve_fits_vram_1117_ir(
            free(eng) as u64,
            k as u64,
            row as u64,
            MARGIN as u64,
        ) {
            eng.release_prefill_workspace()?;
        }
        if low_ir::q38_mtp_reserve_fits_vram_1117_ir(
            free(eng) as u64,
            k as u64,
            row as u64,
            MARGIN as u64,
        ) && eng.reserve_verify_rows(k)?
        {
            if debug {
                eprintln!(
                    "[spec] verify checkpoints for K={k} in VRAM ({} MiB free after)",
                    free(eng) >> 20
                );
            }
            return Ok(k);
        }
        eng.release_verify_rows()?;
    }
    // Nothing fits in VRAM: mapped host memory (as before #306), one row for `auto`.
    let k = low_ir::q38_mtp_reserve_fallback_k_1117_ir(adaptive, k_max as u64) as usize;
    eng.reserve_verify_rows(k)?;
    if debug {
        eprintln!("[spec] verify checkpoints for K={k} in host-mapped memory");
    }
    Ok(k)
}

/// Runs the prompt through the target in the same chunks as [`crate::qwen38_gpu::Qwen38GpuEngine::prefill_tokens`]
/// (wide Tensor Core chunks of up to `1024` rows, #302/#306), warming the MTP KV cache from each
/// chunk's post-Layer-47 HC rows, and returns `(first_tok, first_draft, prefill_ms)`.
/// Also populates `eng.read_last_logits()` from the final prompt token.
pub fn spec_prefill_prompt(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
) -> Result<(u32, u32, f64), String> {
    spec_prefill_prompt_with_early_token(eng, mtp, refs, prompt, need_initial_draft, |_| {})
}

/// Issue #442 Track 1: Early Prefill Token #1 Sink Push.
///
/// Identical to [`spec_prefill_prompt`] (`0-ULP`), except `on_early_token(first_tok)` is invoked
/// immediately once the final target prefill chunk yields Token #1 — **before** MTP KV warm-up,
/// initial draft generation, final compute sync, and verify reservation — cutting streaming TTFT.
pub fn spec_prefill_prompt_with_early_token(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
    mut on_early_token: impl FnMut(u32),
) -> Result<(u32, u32, f64), String> {
    if !low_ir::df2_nonzero_len_1153_ir(prompt.len() as u64) {
        return Err("spec_prefill_prompt requires at least 1 token".into());
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    // The prompt workspace takes the VRAM first (wide chunks), the verify checkpoints get it
    // back afterwards (`spec_reserve_verify`): both are freed when not in use.
    eng.release_verify_rows()?;
    let target_kv = mtp.position() + prompt.len();
    mtp.ensure_kv_capacity(target_kv)?;
    mtp.reserve_warm_scratch();
    let width = eng.mtp_prefill_width(prompt.len())?;
    let num_chunks = prompt.len().div_ceil(width);
    if std::env::var("LEANSONIC_Q38_SPEC_DEBUG").as_deref() == Ok("1") {
        eprintln!(
            "[spec] prefill {} tokens in {num_chunks} chunk(s) of {width} rows ({} MiB free)",
            prompt.len(),
            eng.cuda_ctx().mem_info().map_or(0, |(f, _)| f >> 20)
        );
    }
    let serial_warm = std::env::var("LEANSONIC_Q38_MTP_WARM").as_deref() == Ok("serial");
    let t0 = std::time::Instant::now();
    let mut cur = 0u32;
    let mut draft = 0u32;
    for (c, chunk) in prompt.chunks(width).enumerate() {
        let is_last = c + 1 == num_chunks;
        let last_out = eng.prefill_chunk_for_mtp(chunk, is_last)?;
        if is_last {
            cur = last_out.expect("last chunk returns first greedy token");
            // Issue #442 Track 1: Push Token #1 to the streaming sink immediately before
            // MTP KV warm-up and initial draft generation!
            on_early_token(cur);
        }
        let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
            eng.mtp_prefill_hc_row_ptr(chunk.len(), r)
                .ok_or_else(|| "speculative prefill lost its HC rows".to_string())
        };
        // Rows whose next prompt token is known only write the drafter's KV (batched, #306);
        // the prompt's last row also drafts the first token.
        let start = c * width;
        let kv_rows = low_ir::q38_mtp_prefill_kv_rows_1117_ir(chunk.len() as u64, is_last) as usize;
        if low_ir::df2_nonzero_len_1153_ir(kv_rows as u64) {
            let next = &prompt[start + 1..start + 1 + kv_rows];
            if serial_warm {
                for (r, &t) in next.iter().enumerate() {
                    mtp.step_kv_only(row(eng, r)?, t, embed, lm_head)?;
                }
            } else {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, next, embed, lm_head)?;
            }
        }
        if is_last && need_initial_draft {
            draft = mtp.step(row(eng, chunk.len() - 1)?, cur, embed, lm_head)?;
        }
    }
    eng.cuda_ctx().sync_compute()?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // Decode only needs the `B <= 8` verify buffers. Holding the wide prompt workspace while
    // decoding slowed every verify width on RTX PRO 5000 (`--spec auto` on the code prompt:
    // `B = 2` `12.0 -> 9.9 ms`, `150 -> 194 tok/s`, interleaved runs), and re-allocating it for
    // the next prompt did not show in the prefill time (`207 ms` either way).
    eng.release_prefill_workspace()?;
    mtp.release_warm_scratch()?;
    Ok((cur, draft, prefill_ms))
}

/// Streaming greedy speculative decode loop starting from `(first_tok, first_draft)` returned by [`spec_prefill_prompt`].
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    spec_decode_tokens_with_filter_1685(
        eng,
        mtp,
        refs,
        first_tok,
        first_draft,
        max_new_tokens,
        k,
        stop_tokens,
        stats,
        None,
        on_token,
    )
}

/// Issue `#1685`: Greedy MTP speculative decode loop with optional lazy single-row `ScriptGuard`
/// validator (`0 B` D2H when `ver[a]` is allowed; copies row `a` logits only on disallowed hits).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn spec_decode_tokens_with_filter_1685(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    mut row_filter: Option<
        &mut dyn FnMut(&crate::qwen38_gpu::Qwen38GpuEngine, usize, u32) -> Result<u32, String>,
    >,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    use crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH;
    if !low_ir::q38_mtp_spec_k_valid_1117_ir(k as u64) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if !low_ir::q38_spec_can_run_1366_ir(max_new_tokens as u64, 0, stop_tokens.contains(&first_tok))
    {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };

    let mut cur = first_tok;
    let mut draft = first_draft;
    let mut out = Vec::with_capacity(max_new_tokens + k + 1);
    let mut seq = Vec::with_capacity(k + 1);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if !low_ir::q38_spec_can_run_1366_ir(
            max_new_tokens as u64,
            out.len() as u64,
            stop_tokens.contains(&tok),
        ) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while low_ir::q38_spec_can_run_1366_ir(
        max_new_tokens as u64,
        out.len() as u64,
        stop_tokens.contains(&cur),
    ) {
        if low_ir::q38_spec_is_final_tok_1366_ir(out.len() as u64, max_new_tokens as u64) {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        stats.cycles += 1;
        let t_cycle = std::time::Instant::now();
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        seq.push(draft);
        let kk = k.min(max_new_tokens - out.len() - 1).max(1);
        for _ in 1..kk.min(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT) {
            let hc_out = mtp.hc_out();
            let d = mtp.step(hc_out, *seq.last().unwrap(), embed, lm_head)?;
            seq.push(d);
        }
        stats.drafted += seq.len() - 1;
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;
        let mut ver = eng.forward_verify_tokens(&seq)?;
        let t_extend = std::time::Instant::now();
        stats.record_verify(seq.len(), (t_extend - t_verify).as_secs_f64() * 1e3);
        let mut a = 0usize;
        loop {
            if let Some(rf) = row_filter.as_deref_mut() {
                ver[a] = rf(eng, a, ver[a])?;
            }
            if low_ir::q38_spec_accept_continues_1366_ir(
                a as u64,
                seq.len() as u64,
                a + 1 < seq.len() && ver[a] == seq[a + 1],
            ) {
                a += 1;
            } else {
                break;
            }
        }
        stats.accepted += a;
        if low_ir::q38_spec_hist_needs_grow_1366_ir(stats.accept_hist.len() as u64, a as u64) {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a]
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        let next = ver[a];
        if low_ir::q38_spec_commit_has_tail_1366_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        mtp.rewind(q0);
        match low_ir::q38_mtp_extend_mode_1117_ir(a as u64) {
            2 => {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?
            }
            1 => mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?,
            _ => {}
        }
        draft = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;
        cur = next;
    }
    Ok(out)
}

/// `--spec auto`: like [`spec_decode_tokens`], but each cycle's drafts are chosen online by the
/// [`DraftPolicy`](crate::qwen38_suffix_drafter::DraftPolicy) (#297 part C, #306):
///
/// * a pure suffix copy of up to 7 tokens when the context recurs strongly enough;
/// * otherwise MTP drafts added one at a time while the drafter's top-1 probability (its
///   confidence bucket's running hit rate) makes each extra draft pay, up to `k_max` (`<= 7`,
///   `W = 8`), followed by copied tokens that continue the drafted context (lookup chain).
///
/// `history` is the prompt; emitted tokens are appended as they are produced. The output equals
/// plain greedy decode for any choice, because the target's verify decides every token.
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens_auto(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    history: &[u32],
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k_max: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    spec_decode_tokens_auto_with_filter_1685(
        eng,
        mtp,
        refs,
        history,
        first_tok,
        first_draft,
        max_new_tokens,
        k_max,
        stop_tokens,
        stats,
        None,
        on_token,
    )
}

/// Issue `#1685`: `--spec auto` greedy speculative decode loop with optional lazy row filter.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn spec_decode_tokens_auto_with_filter_1685(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    history: &[u32],
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k_max: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    mut row_filter: Option<
        &mut dyn FnMut(&crate::qwen38_gpu::Qwen38GpuEngine, usize, u32) -> Result<u32, String>,
    >,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    use crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH;
    use crate::qwen38_suffix_drafter::{suffix_tier, CycleDrafts, DraftPolicy, SuffixDrafter};
    if !low_ir::q38_mtp_spec_k_valid_1117_ir(k_max as u64) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if !low_ir::q38_spec_can_run_1366_ir(max_new_tokens as u64, 0, stop_tokens.contains(&first_tok))
    {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };
    let mut suffix = SuffixDrafter::with_history(history);
    let mut policy = DraftPolicy::new(k_max);
    // Every verify stays within the checkpoint rows `spec_reserve_verify` placed (growing them
    // later re-allocates all rows, possibly into host memory), so `k_max` caps copied drafts too.
    let window =
        low_ir::q38_mtp_spec_window_1117_ir(k_max as u64, eng.reserved_verify_rows() as u64)
            as usize;
    let mut cur = first_tok;
    // The drafter's first draft for `cur` and its confidence (`None`: the next cycle is a pure
    // suffix copy, so the drafter only wrote its KV row).
    let mut first: Option<(u32, f32)> = Some((first_draft, mtp.last_conf()));
    let mut copy: Vec<u32> = Vec::new();
    let mut copy_tier = 0usize;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_MAX_VERIFY_BATCH);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if !low_ir::q38_spec_can_run_1366_ir(
            max_new_tokens as u64,
            out.len() as u64,
            stop_tokens.contains(&tok),
        ) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };
    // `cur` is known but not yet emitted; the suffix context includes it.
    suffix.push(cur);

    while low_ir::q38_spec_can_run_1366_ir(
        max_new_tokens as u64,
        out.len() as u64,
        stop_tokens.contains(&cur),
    ) {
        if low_ir::q38_spec_is_final_tok_1366_ir(out.len() as u64, max_new_tokens as u64) {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        let t_cycle = std::time::Instant::now();
        stats.cycles += 1;
        let cap = (max_new_tokens - out.len() - 1).min(window);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        let mut drafts = CycleDrafts::default();
        let mtp_led = first.is_some();
        if let Some((d1, c1)) = first {
            // MTP drafts, one at a time while each raises the expected rate.
            let (mut tokens, mut p_all) = (1.0f64, 1.0f64);
            let (mut d, mut c) = (d1, c1);
            loop {
                let k = drafts.mtp_confs.len() + 1;
                let p = policy.mtp_p(k - 1, c);
                if !low_ir::q38_spec_draft_within_cap_1366_ir(
                    drafts.mtp_confs.len() as u64,
                    cap as u64,
                ) || !policy.keep_mtp_draft(k, tokens, p_all * p)
                {
                    break;
                }
                p_all *= p;
                tokens += p_all;
                seq.push(d);
                drafts.mtp_confs.push(c);
                // Only pay for the next drafter step if a draft as confident as this one would
                // still be kept.
                if !low_ir::q38_spec_draft_within_cap_1366_ir(k as u64, cap as u64)
                    || !policy.keep_mtp_draft(k + 1, tokens, p_all * p)
                {
                    break;
                }
                let hc_out = mtp.hc_out();
                d = mtp.step(hc_out, d, embed, lm_head)?;
                c = mtp.last_conf();
            }
            // Lookup chain: copied tokens (or greedy pattern extrapolation `#1297`) that continue `.. cur, d1..dk`.
            let room = cap - drafts.mtp_confs.len();
            if low_ir::df2_nonzero_len_1153_ir(room as u64) {
                if let Some((prop, anchor_opt)) = suffix.propose_with_anchor_or_pattern(
                    &seq[1..],
                    room,
                    crate::qwen38_gpu::Q38_VOCAB,
                    true,
                    false,
                    max_new_tokens.saturating_sub(out.len()),
                ) {
                    let l = policy.chain_len(&prop, drafts.mtp_confs.len(), room, tokens, p_all);
                    if low_ir::df2_nonzero_len_1153_ir(l as u64) {
                        seq.extend_from_slice(&prop.tokens[..l]);
                        drafts.suffix = Some((suffix_tier(prop.match_len), l));
                        stats.suffix_drafted += l;
                        if let Some(anchor) = anchor_opt {
                            suffix.arm_cursor(anchor, prop.match_len);
                        }
                    }
                }
            }
        } else {
            copy.truncate(cap.max(1));
            seq.extend_from_slice(&copy);
            drafts.suffix = Some((copy_tier, copy.len()));
            stats.suffix_cycles += 1;
            stats.suffix_drafted += copy.len();
        }
        stats.drafted += seq.len() - 1;
        let verify_was_cold = !eng.has_verify_graph(seq.len());
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;
        let mut ver = eng.forward_verify_tokens(&seq)?;
        let t_extend = std::time::Instant::now();
        stats.record_verify(seq.len(), (t_extend - t_verify).as_secs_f64() * 1e3);
        let mut a = 0usize;
        loop {
            if let Some(rf) = row_filter.as_deref_mut() {
                ver[a] = rf(eng, a, ver[a])?;
            }
            if low_ir::q38_spec_accept_continues_1366_ir(
                a as u64,
                seq.len() as u64,
                a + 1 < seq.len() && ver[a] == seq[a + 1],
            ) {
                a += 1;
            } else {
                break;
            }
        }
        stats.accepted += a;
        stats.suffix_accepted += a.saturating_sub(drafts.mtp_confs.len());
        if let (Some((d1, c1)), true) = (first, drafts.mtp_confs.is_empty()) {
            policy.observe_first(c1, ver[0] == d1);
        }
        if low_ir::q38_spec_hist_needs_grow_1366_ir(stats.accept_hist.len() as u64, a as u64) {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a]
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        let next = ver[a];
        if low_ir::q38_spec_commit_has_tail_1366_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        // Context for the next cycle: accepted drafts, then `next`.
        suffix.extend(&seq[1..=a]);
        suffix.push(next);
        let remaining = max_new_tokens - out.len();
        let next_cap = remaining.saturating_sub(1).min(window);
        let proposal_with_anchor = suffix.propose_with_anchor_or_pattern(
            &[],
            next_cap,
            crate::qwen38_gpu::Q38_VOCAB,
            true,
            false,
            remaining,
        );
        let proposal = proposal_with_anchor.as_ref().map(|(p, _)| p.clone());
        let copy_len = policy.prefer_suffix(proposal.as_ref(), next_cap.max(1));
        if copy_len.is_some() {
            if let Some((ref p, Some(anchor))) = proposal_with_anchor {
                suffix.arm_cursor(anchor, p.match_len);
            }
        }
        // Draft extend: KV rows for the accepted positions; a full step at `a` only when the next
        // cycle drafts with MTP.
        if mtp_led {
            mtp.rewind(q0);
        }
        match (copy_len, proposal) {
            (Some(l), Some(p)) => {
                if low_ir::df2_nonzero_len_1153_ir(a as u64) {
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
                copy.clear();
                copy.extend_from_slice(&p.tokens[..l]);
                copy_tier = suffix_tier(p.match_len);
                first = None;
            }
            _ => {
                match low_ir::q38_mtp_extend_mode_1117_ir(a as u64) {
                    2 => {
                        mtp.step_kv_only_rows_with_engine(
                            eng,
                            row(eng, 0)?,
                            &seq[1..=a],
                            embed,
                            lm_head,
                        )?;
                    }
                    1 => {
                        if low_ir::mtp_shadow_depth2_eligible_1635_ir(
                            drafts.mtp_confs.len() as u64,
                            a as u64,
                            stopped,
                            drafts.suffix.is_some(),
                            window as u64,
                        ) && policy.depth2_shadow_probe_due()
                        {
                            // `#1635`: Reuse accepted `d1` MTP step to score depth-2 against
                            // already-computed bonus token `next = ver[1]` (`0` extra verify rows,
                            // `0-ULP` target token invariance).
                            let d2_shadow = mtp.step(row(eng, 0)?, seq[1], embed, lm_head)?;
                            policy.observe_depth2_shadow(mtp.last_conf(), d2_shadow == next);
                        } else {
                            mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?;
                        }
                    }
                    _ => {}
                }
                let d = mtp.step(row(eng, a)?, next, embed, lm_head)?;
                first = Some((d, mtp.last_conf()));
            }
        }
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;
        let cycle_ms = if low_ir::df2_nonzero_len_1153_ir(low_ir::q4_vf_select_u64_1366_ir(
            verify_was_cold,
            1,
            0,
        )) {
            f64::NAN
        } else {
            t_cycle.elapsed().as_secs_f64() * 1e3
        };
        policy.observe(&drafts, a, cycle_ms);
        cur = next;
    }
    Ok(out)
}

/// Issue #321 Track 1: Temperature-sampling probabilistic MTP drafting + exact Leviathan
/// rejection verification (`SpecVerify.lean::leviathan_marginal_eq_target`).
///
/// - When `sampling.is_greedy()` (`temperature <= 0.0`), delegates directly to
///   [`spec_decode_tokens_auto`] (`0-ULP` Solo greedy equivalence).
/// - When `temperature > 0.0`, draws each draft `d_t ~ q_t` from the MTP drafter's truncated
///   distribution `q_t` using a timing-independent counter RNG `(seed, step, subkey)`, verifies
///   against the target distribution `p_t` via `u * q_t(d_t) < p_t(d_t)`, and resamples from the
///   exact residual distribution `max(0, p_t - q_t)` on the first rejection.
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens_sampled(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    history: &[u32],
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k_max: usize,
    sampling: crate::spec_sampling::SamplingConfig,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    spec_decode_tokens_sampled_with_par_mode_1596(
        eng,
        mtp,
        refs,
        history,
        first_tok,
        first_draft,
        max_new_tokens,
        k_max,
        sampling,
        stop_tokens,
        crate::blocks::spec::mtp::ParallelRow01Mode1596::AdaptiveGated,
        stats,
        on_token,
    )
}

/// Issue `#1596`: Sampled MTP verification with explicit row 0+1 CPU parallel mode (`A / B / C`).
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens_sampled_with_par_mode_1596(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    history: &[u32],
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k_max: usize,
    sampling: crate::spec_sampling::SamplingConfig,
    stop_tokens: &[u32],
    par_mode: crate::blocks::spec::mtp::ParallelRow01Mode1596,
    stats: &mut SpecStats,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    if sampling.is_greedy() {
        return spec_decode_tokens_auto(
            eng,
            mtp,
            (embed, lm_head),
            history,
            first_tok,
            first_draft,
            max_new_tokens,
            k_max,
            stop_tokens,
            stats,
            on_token,
        );
    }
    use crate::qwen38_gpu::{Q38_MAX_VERIFY_BATCH, Q38_VOCAB};
    use crate::qwen38_suffix_drafter::{CycleDrafts, DraftPolicy};
    use crate::spec_sampling::{
        counter_uniform_f64, proposal_only_max_prob, sample_from_sparse, truncated_distribution,
    };

    if !low_ir::q38_mtp_spec_k_valid_1117_ir(k_max as u64) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if !low_ir::q38_spec_can_run_1366_ir(max_new_tokens as u64, 0, stop_tokens.contains(&first_tok))
    {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };
    let mut policy = DraftPolicy::new(k_max);
    let window =
        low_ir::q38_mtp_spec_window_1117_ir(k_max as u64, eng.reserved_verify_rows() as u64)
            as usize;
    let mut cur = first_tok;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_MAX_VERIFY_BATCH);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut verify_runner = SpecVerifyRunner::new();
    verify_runner.set_parallel_row01_mode_1596(par_mode);
    let mut step_counter: u64 = 0;

    // Issue `#1569`: when `max_new_tokens == 1`, `first_tok` is already known and the first loop
    // iteration exits immediately before reading `cur_q`. Synchronize the stream so no GPU error
    // is hidden, while skipping the unused 970 KiB `read_logits` D2H and distribution build.
    // Issue `#1546` (`basalt#4933`): width gating MUST use proposal-only distribution summary
    // `proposal_only_max_prob(&cur_q)` BEFORE sampling any realized draft token `d_k ~ q_k`,
    // preserving exact `0-TV` Leviathan marginal invariance (`HardeningAudit1545_1546.lean`).
    let mut cur_q = if low_ir::q38_sampled_skip_next_q_1569_ir(0, max_new_tokens as u64) {
        mtp.sync_compute()?;
        Vec::new()
    } else {
        let first_mtp_logits = mtp.read_logits()?;
        truncated_distribution(&first_mtp_logits, sampling)
    };
    let mut push_emit = |out: &mut Vec<u32>, tok: u32| -> bool {
        if !low_ir::q38_spec_can_run_1366_ir(
            max_new_tokens as u64,
            out.len() as u64,
            stop_tokens.contains(&tok),
        ) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while low_ir::q38_spec_can_run_1366_ir(
        max_new_tokens as u64,
        out.len() as u64,
        stop_tokens.contains(&cur),
    ) {
        if low_ir::q38_spec_is_final_tok_1366_ir(out.len() as u64, max_new_tokens as u64) {
            let _ = push_emit(&mut out, cur);
            break;
        }
        let t_cycle = std::time::Instant::now();
        stats.cycles += 1;
        let cap = (max_new_tokens - out.len() - 1).min(window);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        draft_qs.clear();
        let mut drafts = CycleDrafts::default();

        let (mut tokens, mut p_all) = (1.0f64, 1.0f64);
        let mut q_dist = std::mem::take(&mut cur_q);
        let mut c = proposal_only_max_prob(&q_dist);
        loop {
            let k = drafts.mtp_confs.len() + 1;
            let p = policy.mtp_p(k - 1, c);
            let within_cap = low_ir::q38_spec_draft_within_cap_1366_ir(
                drafts.mtp_confs.len() as u64,
                cap as u64,
            );
            let policy_keep = policy.keep_mtp_draft(k, tokens, p_all * p);
            if !low_ir::spec_sampled_should_draw_draft_1546_ir(within_cap, policy_keep) {
                break;
            }
            let u_d = counter_uniform_f64(sampling.seed, step_counter + (k - 1) as u64, 0);
            let (d, _) = sample_from_sparse(&q_dist, u_d);
            p_all *= p;
            tokens += p_all;
            seq.push(d);
            draft_qs.push(q_dist);
            drafts.mtp_confs.push(c);
            if !low_ir::q38_spec_draft_within_cap_1366_ir(k as u64, cap as u64)
                || !policy.keep_mtp_draft(k + 1, tokens, p_all * p)
            {
                break;
            }
            let hc_out = mtp.hc_out();
            let _ = mtp.step(hc_out, d, embed, lm_head)?;
            let logits = mtp.read_logits()?;
            q_dist = truncated_distribution(&logits, sampling);
            c = proposal_only_max_prob(&q_dist);
        }

        stats.drafted += seq.len() - 1;
        let verify_was_cold = !eng.has_verify_graph(seq.len());
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;
        let _ver_greedy = eng.forward_verify_tokens(&seq)?;
        let t_extend = std::time::Instant::now();
        stats.record_verify(seq.len(), (t_extend - t_verify).as_secs_f64() * 1e3);

        // Exact Leviathan rejection verification via shared `SpecVerifyRunner` (`#1554`, `#1560`)
        let (a, next) = verify_runner.verify_sampled_batch(
            eng,
            &seq,
            &draft_qs,
            sampling,
            step_counter,
            &mut row_logits,
        )?;

        stats.accepted += a;
        if low_ir::q38_spec_hist_needs_grow_1366_ir(stats.accept_hist.len() as u64, a as u64) {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a]
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            if push_emit(&mut out, tok) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        if low_ir::q38_spec_commit_has_tail_1366_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        step_counter = step_counter.saturating_add((commit_row + 1) as u64);
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        mtp.rewind(q0);
        match low_ir::q38_mtp_extend_mode_1117_ir(a as u64) {
            2 => {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?
            }
            1 => mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?,
            _ => {}
        }
        let _ = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        // Issue `#1569`: `mtp.step` already synchronized and updated KV/pos/last_conf via
        // `finish_draft`. If `out.len() + 1 >= max_new_tokens`, the next loop iteration emits
        // `next` and exits without touching `cur_q`, so skip the unused 970 KiB D2H + dist build.
        if low_ir::q38_sampled_skip_next_q_1569_ir(out.len() as u64, max_new_tokens as u64) {
            cur_q.clear();
        } else {
            let next_logits = mtp.read_logits()?;
            cur_q = truncated_distribution(&next_logits, sampling);
        }
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;
        let cycle_ms = if low_ir::df2_nonzero_len_1153_ir(low_ir::q4_vf_select_u64_1366_ir(
            verify_was_cold,
            1,
            0,
        )) {
            f64::NAN
        } else {
            t_cycle.elapsed().as_secs_f64() * 1e3
        };
        policy.observe(&drafts, a, cycle_ms);
        cur = next;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn spec_generate_streaming(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    max_new_tokens: usize,
    k: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    if !low_ir::q38_mtp_stream_can_run_1117_ir(prompt.len() as u64, max_new_tokens as u64) {
        return Ok(Vec::new());
    }
    let (cur, draft, prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    spec_reserve_verify(eng, k, false)?;
    stats.prompt_s = prefill_ms / 1000.0;
    spec_decode_tokens(
        eng,
        mtp,
        refs,
        cur,
        draft,
        max_new_tokens,
        k,
        stop_tokens,
        stats,
        on_token,
    )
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
