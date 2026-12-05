#[test]
#[ignore = "requires a mixed-placement CUDA device and LEANSONIC_Q38_MODEL"]
fn mixed_kv_growth_preserves_live_logits() -> Result<(), String> {
    use super::*;
    let model = std::env::var("LEANSONIC_Q38_MODEL").map_err(|e| e.to_string())?;
    let mut target = Qwen38GpuEngine::load_from_dir_with_opts(model, 16_384, true)?;
    assert_eq!(target.resident_expert_layers, 0);
    assert_eq!(target.mixed_expert_layers, Q38_LAYERS);
    let prompt: Vec<_> = (0..33).map(|i| 100 + 7 * i).collect();
    let suffix = [1206, 803, 314, 411, 1654, 30, 271, 198];
    let mut reference = Vec::new();
    for grow in [false, true] {
        target.reset()?;
        target.prefill_tokens(&prompt)?;
        if grow {
            let before = (target.current_pos(), target.ple_tail_state());
            let hot = target.hot_resident_experts;
            let (free, _) = target.ctx.mem_info()?;
            let guard = DeviceBuf::alloc_uninit(&target.ctx, free.saturating_sub(128 << 20))?;
            target.ensure_kv_capacity(16_384)?;
            assert_eq!(before, (target.current_pos(), target.ple_tail_state()));
            assert!(target.hot_resident_experts < hot);
            let after = target.hot_resident_experts;
            target.ensure_kv_capacity(16_384)?;
            assert_eq!(after, target.hot_resident_experts);
            eprintln!("hot experts {hot} -> {after}, live position {}", before.0);
            drop(guard);
        }
        for (step, token) in suffix.iter().enumerate() {
            let top = target.forward_greedy_token(*token)?;
            let values = target.read_last_logits()?;
            assert!(values.iter().all(|v| v.is_finite()));
            let bits: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
            if grow {
                let (old_top, old_bits) = &reference[step];
                assert_eq!(*old_top, top, "top token at step {step}");
                assert!(*old_bits == bits, "full logits at step {step}");
            } else {
                reference.push((top, bits));
            }
        }
    }
    Ok(())
}

/// Exact-size `compute-sanitizer --tool memcheck --padding 65536` harness for every
/// `kernels/qwen38_sm120.cu` kernel (#179, #248, #249): each launch gets buffers of exactly
/// the documented shape, with indices at the last row / expert / position, so any over-read or
/// over-write lands in the sanitizer's padding. `short = true` drops the last row of each
/// case's key buffer (the planted fault); `LEANSONIC_EXACT_ONLY=<kernel>` runs one kernel.
mod exact_size {
    use super::super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    fn only() -> Option<String> {
        std::env::var("LEANSONIC_EXACT_ONLY").ok()
    }

    fn module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
        let image: Vec<u8> = if let Some(cubin_path) = discover_qwen38_cubin() {
            let mut raw = std::fs::read(&cubin_path)
                .map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
            raw.push(0);
            raw
        } else {
            let header_nvrtc = CUDA_HEADER_SRC.replace("#include <stdint.h>", "");
            let inlined = prefill::inline_cuda(CUDA_QWEN38_SRC)
                .replace("#include \"include/leansonic_verified.cuh\"", &header_nvrtc);
            let inlined = crate::certified_head::inline_cuda(&inlined);
            compile_cuda_to_ptx_nvrtc(&inlined, "compute_120a")?
        };
        let mut m: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut m, image.as_ptr().cast()),
                "load qwen38",
            )?
        };
        Ok(m)
    }

    fn run(
        ctx: &Arc<CudaContextHandle>,
        m: CUmodule,
        name: &str,
        grid: (u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        run_smem(ctx, m, name, grid, block, 0, args)
    }

    fn run_smem(
        ctx: &Arc<CudaContextHandle>,
        m: CUmodule,
        name: &str,
        grid: (u32, u32),
        block: u32,
        smem: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if only().is_some_and(|k| k != name) {
            return Ok(());
        }
        let c = CString::new(name).unwrap();
        let mut f: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()), name)?;
            if smem > 0 {
                check_cu(
                    (ctx.api.cuFuncSetAttribute)(f, 8, smem as core::ffi::c_int),
                    name,
                )?;
            }
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    smem,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                name,
            )?;
        }
        ctx.sync_compute().map_err(|e| format!("{name}: {e}"))?;
        if matches!(
            name,
            "q38_moe_up_swiglu11_z24"
                | "q38_moe_down_combine11_z24"
                | "q38_moe_up_grouped_z24"
                | "q38_moe_down_grouped_z24"
                | "q38_moe_up_swiglu11_z24_bn"
                | "q38_moe_down_combine11_z24_bn"
        ) {
            let rec_bytes = SW_Z24_PROJ_BYTES / Q38_EXP;
            let gpu_rec = DeviceBuf::alloc_zeroed(ctx, rec_bytes)?;
            let cpu_rec = PinnedHostBuf::alloc_zeroed(ctx, rec_bytes)?;
            let mut zero_ptr: u64 = 0;
            for addr in [gpu_rec.ptr, cpu_rec.dev_ptr] {
                let tbl = DeviceBuf::from_host_bytes(ctx, &addr.to_ne_bytes().repeat(Q38_EXP))?;
                let mut tbl_ptr = tbl.ptr;
                let mut mixed_args = args.to_vec();
                mixed_args[0] = (&mut tbl_ptr as *mut u64).cast();
                mixed_args[1] = (&mut zero_ptr as *mut u64).cast();
                mixed_args[2] = (&mut zero_ptr as *mut u64).cast();
                if name.starts_with("q38_moe_up_") {
                    mixed_args[3] = (&mut tbl_ptr as *mut u64).cast();
                    mixed_args[4] = (&mut zero_ptr as *mut u64).cast();
                    mixed_args[5] = (&mut zero_ptr as *mut u64).cast();
                }
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            f,
                            grid.0,
                            grid.1,
                            1,
                            block,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            mixed_args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        name,
                    )?;
                }
                ctx.sync_compute()
                    .map_err(|e| format!("{name} (mixed): {e}"))?;
            }
        }
        Ok(())
    }

    fn noise(ctx: &Arc<CudaContextHandle>, rng: &mut Lcg, n: usize) -> Result<DeviceBuf, String> {
        let bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        DeviceBuf::from_host_bytes(ctx, &bytes)
    }

    fn floats(ctx: &Arc<CudaContextHandle>, rng: &mut Lcg, n: usize) -> Result<DeviceBuf, String> {
        let bytes: Vec<u8> = (0..n)
            .flat_map(|_| ((rng.next() % 10_000) as f32 / 10_000.0 - 0.5).to_le_bytes())
            .collect();
        DeviceBuf::from_host_bytes(ctx, &bytes)
    }

    fn ints(ctx: &Arc<CudaContextHandle>, v: &[i32]) -> Result<DeviceBuf, String> {
        DeviceBuf::from_host_bytes(
            ctx,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
    }

    fn zeros(ctx: &Arc<CudaContextHandle>, n: usize) -> Result<DeviceBuf, String> {
        DeviceBuf::alloc_zeroed(ctx, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_case(
        ctx: &Arc<CudaContextHandle>,
        m: CUmodule,
        rng: &mut Lcg,
        rows: usize,
        cols: usize,
        mode: i32,
        short: usize,
    ) -> Result<(), String> {
        let w = noise(ctx, rng, (rows - short) * (cols / 32) * 16)?;
        let sc = noise(ctx, rng, rows * (cols / 64) * 4)?;
        let bi = noise(ctx, rng, rows * (cols / 64) * 4)?;
        let x = floats(ctx, rng, cols)?;
        let y = zeros(ctx, rows * 4)?;
        let (mut pw, mut ps, mut pb, mut px, mut py) = (w.ptr, sc.ptr, bi.ptr, x.ptr, y.ptr);
        let (mut r, mut c, mut md) = (rows as i32, cols as i32, mode);
        let grid = ((rows as u32).div_ceil(8), 1);
        if cols == Q38_HC_D {
            run(
                ctx,
                m,
                "q38_q4_gemv_10k",
                grid,
                256,
                &mut kargs![pw, ps, pb, px, py, r, md],
            )?;
        } else {
            run(
                ctx,
                m,
                "q38_q4_gemv",
                grid,
                256,
                &mut kargs![pw, ps, pb, px, py, r, c, md],
            )?;
            if cols == Q38_D {
                run(
                    ctx,
                    m,
                    "q38_q4_gemv_2560",
                    grid,
                    256,
                    &mut kargs![pw, ps, pb, px, py, r, md],
                )?;
            }
        }
        Ok(())
    }

    include!("../qwen38_prefill_exact.rs");
    include!("../qwen38_qsa_exact.rs");
    include!("../qwen38_gdn_wy_exact.rs");

    fn cases(short: bool) -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let ctx = &ctx;
        let m = module(ctx)?;
        wide_cases(ctx, m, short)?;
        if only().is_some_and(|k| WIDE_KERNELS.contains(&k.as_str())) {
            return Ok(());
        }
        qsa_fast_cases(ctx, m, short)?;
        if only().is_some_and(|k| QSA_FAST_KERNELS.contains(&k.as_str())) {
            return Ok(());
        }
        gdn_wy_cases(ctx, m, short)?;
        if only().is_some_and(|k| GDN_WY_KERNELS.contains(&k.as_str())) {
            return Ok(());
        }
        let mut rng = Lcg(41);
        let rng = &mut rng;
        let s = usize::from(short);
        let (d, hcd) = (Q38_D, Q38_HC_D);

        // Embedding: `[vocab, 80]` u128 codes + `[vocab, 40]` scale / bias words, last token.
        {
            let w = noise(ctx, rng, (Q38_VOCAB - s) * 80 * 16)?;
            let sc = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
            let bi = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
            let tok = ints(ctx, &[Q38_VOCAB as i32 - 1])?;
            let out = zeros(ctx, hcd * 4)?;
            let (mut pw, mut ps, mut pb, mut pt, mut po) =
                (w.ptr, sc.ptr, bi.ptr, tok.ptr, out.ptr);
            run(
                ctx,
                m,
                "q38_embed_init_hc4",
                (10, 1),
                256,
                &mut kargs![pw, ps, pb, pt, po],
            )?;
        }

        // Q4 GEMVs (`q38_q4_gemv`, `q38_q4_gemv_2560`, `q38_q4_gemv_10k`) across all shapes + 17-row tail.
        for (rows, cols, mode) in [
            (320, hcd, 1),
            (4, hcd, 0),
            (hcd, 320, 2),
            (16_480, d, 0),
            (d, 6144, 0),
            (13_952, d, 0),
            (5 * d, d, 0),
            (17, 6144, 1),
            (19, d, 2),
            (Q38_VOCAB, d, 0),
        ] {
            q4_case(ctx, m, rng, rows, cols, mode, s)?;
        }

        // HC pre / post (both original + fused/vectorized) and PLE inject.
        {
            let hc = floats(ctx, rng, 4 * d - s * 4)?;
            let gamma = floats(ctx, rng, 4 * d)?;
            let normed = zeros(ctx, 4 * d * 4)?;
            let (mut ph, mut pg, mut pn) = (hc.ptr, gamma.ptr, normed.ptr);
            run(ctx, m, "q38_hc_norm4", (4, 1), 256, &mut kargs![ph, pg, pn])?;

            // Fused `q38_hc_down_inj_10k` (both `has_inject = 1` and `0`)
            {
                let dw = noise(ctx, rng, (320 - s) * 320 * 16)?;
                let dsc = noise(ctx, rng, 320 * 160 * 4)?;
                let dbi = noise(ctx, rng, 320 * 160 * 4)?;
                let iw = noise(ctx, rng, (4 - s) * 320 * 16)?;
                let isc = noise(ctx, rng, 4 * 160 * 4)?;
                let ibi = noise(ctx, rng, 4 * 160 * 4)?;
                let hc_norm_in = floats(ctx, rng, hcd)?;
                let low_out = zeros(ctx, 320 * 4)?;
                let inj4_out = zeros(ctx, 4 * 4)?;
                let (mut pdw, mut pds, mut pdb) = (dw.ptr, dsc.ptr, dbi.ptr);
                let (mut piw, mut pis, mut pib) = (iw.ptr, isc.ptr, ibi.ptr);
                let (mut pni, mut plo, mut pio4) = (hc_norm_in.ptr, low_out.ptr, inj4_out.ptr);
                let mut hi1 = 1i32;
                run(
                    ctx,
                    m,
                    "q38_hc_down_inj_10k",
                    (81, 1),
                    256,
                    &mut kargs![pdw, pds, pdb, piw, pis, pib, pni, plo, pio4, hi1],
                )?;
                let mut hi0 = 0i32;
                let mut null_p = 0u64;
                run(
                    ctx,
                    m,
                    "q38_hc_down_inj_10k",
                    (80, 1),
                    256,
                    &mut kargs![pdw, pds, pdb, null_p, null_p, null_p, pni, plo, pio4, hi0],
                )?;

                // Fused `q38_hc_up_mix4`
                let uw = noise(ctx, rng, (hcd - s) * 10 * 16)?;
                let usc = noise(ctx, rng, hcd * 5 * 4)?;
                let ubi = noise(ctx, rng, hcd * 5 * 4)?;
                let mixed_f = zeros(ctx, d * 4)?;
                let (mut puw, mut pus, mut pub_, mut pmf) = (uw.ptr, usc.ptr, ubi.ptr, mixed_f.ptr);
                run(
                    ctx,
                    m,
                    "q38_hc_up_mix4",
                    (320, 1),
                    256,
                    &mut kargs![puw, pus, pub_, plo, pni, pmf],
                )?;
            }

            let up = floats(ctx, rng, 4 * d - s)?;
            let mixed = zeros(ctx, d * 4)?;
            let (mut pu, mut pm) = (up.ptr, mixed.ptr);
            run(ctx, m, "q38_hc_mix4", (10, 1), 256, &mut kargs![pn, pu, pm])?;
            let branch = floats(ctx, rng, d - s * 4)?;
            let inj = floats(ctx, rng, 4)?;
            let (mut pbr, mut pi) = (branch.ptr, inj.ptr);
            run(
                ctx,
                m,
                "q38_hc_inject4",
                (40, 1),
                256,
                &mut kargs![ph, pbr, pi],
            )?;
            run(
                ctx,
                m,
                "q38_hc_inject4_vec",
                (3, 1),
                256,
                &mut kargs![ph, pbr, pi],
            )?;

            run(
                ctx,
                m,
                "q38_hc_inject_and_norm4",
                (4, 1),
                256,
                &mut kargs![ph, pbr, pi, pg, pn],
            )?;

            let kv = floats(ctx, rng, 5 * d)?;
            let (nk, nq, nc) = (
                floats(ctx, rng, 4 * d)?,
                floats(ctx, rng, 4 * d)?,
                floats(ctx, rng, 4 * d)?,
            );
            let cw = floats(ctx, rng, 4 * 4 * d)?;
            let hist = floats(ctx, rng, 9 * hcd - s)?;
            let pos = ints(ctx, &[1_000_003])?;
            let (mut pk, mut pv) = (kv.ptr, kv.ptr + (4 * d * 4) as u64);
            let (mut pnk, mut pnq, mut pnc, mut pcw, mut phi, mut pp) =
                (nk.ptr, nq.ptr, nc.ptr, cw.ptr, hist.ptr, pos.ptr);
            run(
                ctx,
                m,
                "q38_ple_inject",
                (4, 1),
                256,
                &mut kargs![ph, pk, pv, pnk, pnq, pnc, pcw, phi, pp],
            )?;
        }

        // GDN: conv over `[10240]` channels, recurrent step over 48 V-heads.
        {
            let raw = floats(ctx, rng, hcd)?;
            let cw = floats(ctx, rng, 4 * hcd)?;
            let hist = floats(ctx, rng, 3 * hcd - s)?;
            let conv = zeros(ctx, hcd * 4)?;
            let (mut pr, mut pc, mut ph, mut po) = (raw.ptr, cw.ptr, hist.ptr, conv.ptr);
            run(
                ctx,
                m,
                "q38_gdn_conv_silu",
                (40, 1),
                256,
                &mut kargs![pr, pc, ph, po],
            )?;
            let zba = floats(ctx, rng, 6240)?;
            let (al, dt, nw) = (
                floats(ctx, rng, 48)?,
                floats(ctx, rng, 48)?,
                floats(ctx, rng, 128)?,
            );
            let state = floats(ctx, rng, 48 * 128 * 128 - s)?;
            let out = zeros(ctx, 6144 * 4)?;
            let (mut pz, mut pa, mut pd, mut pn, mut ps, mut pout) =
                (zba.ptr, al.ptr, dt.ptr, nw.ptr, state.ptr, out.ptr);
            for mut gate in [0i32, 1] {
                run(
                    ctx,
                    m,
                    "q38_gdn_recurrent_step",
                    (48, 1),
                    128,
                    &mut kargs![po, pz, pa, pd, pn, gate, ps, pout],
                )?;
            }
        }

        // QSA at the last cache row: `max_ctx = 4100` (1025 key blocks > 512).
        {
            let max_ctx = 4100usize;
            let n_blocks = max_ctx / 4;
            let proj = floats(ctx, rng, 13_952)?;
            let (qn, kn) = (floats(ctx, rng, 256)?, floats(ctx, rng, 256)?);
            let (iqn, ikn) = (floats(ctx, rng, 128)?, floats(ctx, rng, 128)?);
            let invf = floats(ctx, rng, 32)?;
            let pos = ints(ctx, &[max_ctx as i32 - 1])?;
            let (qrot, qgate) = (zeros(ctx, 24 * 256 * 4)?, zeros(ctx, 24 * 256 * 4)?);
            let kc = noise(ctx, rng, (max_ctx - s) * 512 * 2)?;
            let vc = noise(ctx, rng, max_ctx * 512 * 2)?;
            let iq = zeros(ctx, 4 * 128 * 4)?;
            let irk = zeros(ctx, max_ctx * 128 * 4)?;
            let ibk = floats(ctx, rng, n_blocks * 128)?;
            let (mut pp, mut pqn, mut pkn, mut piq, mut pik, mut pif, mut ppos) = (
                proj.ptr, qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, invf.ptr, pos.ptr,
            );
            let (mut pqr, mut pqg, mut pkc, mut pvc, mut pio, mut pirk, mut pibk) = (
                qrot.ptr, qgate.ptr, kc.ptr, vc.ptr, iq.ptr, irk.ptr, ibk.ptr,
            );
            run(
                ctx,
                m,
                "q38_qsa_prep_and_cache",
                (31, 1),
                256,
                &mut kargs![pp, pqn, pkn, piq, pik, pif, ppos, pqr, pqg, pkc, pvc, pio, pirk, pibk],
            )?;
            let scores = zeros(ctx, (n_blocks - s) * 4)?;
            let mask = zeros(ctx, n_blocks * 4)?;
            let (mut psc, mut pmask, mut nb) = (scores.ptr, mask.ptr, n_blocks as i32);
            run(
                ctx,
                m,
                "q38_qsa_score_blocks",
                ((n_blocks as u32).div_ceil(8), 1),
                256,
                &mut kargs![pio, pibk, nb, psc],
            )?;
            run(
                ctx,
                m,
                "q38_qsa_select_top512",
                (1, 1),
                256,
                &mut kargs![psc, nb, pmask],
            )?;
            let out = zeros(ctx, 24 * 256 * 4)?;
            let mut pout = out.ptr;
            for mut use_mask in [0i32, 1] {
                run(
                    ctx,
                    m,
                    "q38_qsa_attn",
                    (24, 1),
                    256,
                    &mut kargs![pqr, pqg, pkc, pvc, pmask, ppos, use_mask, pout],
                )?;
            }
        }

        // Router + Top-10 + MoE (both raw BF16 and Z24 24-bit lossless): expert 511 selected.
        {
            let rw = noise(ctx, rng, (Q38_EXP - s) * 320 * 16)?;
            let x = floats(ctx, rng, d)?;
            let logits = zeros(ctx, Q38_EXP * 4)?;
            let (mut prw, mut px, mut pl) = (rw.ptr, x.ptr, logits.ptr);
            run(
                ctx,
                m,
                "q38_bf16_router_512",
                (64, 1),
                256,
                &mut kargs![prw, px, pl],
            )?;
            let lg = floats(ctx, rng, Q38_EXP - s)?;
            let ids_out = zeros(ctx, 10 * 4)?;
            let wts = floats(ctx, rng, 11)?;
            let (mut plg, mut pid, mut pwt) = (lg.ptr, ids_out.ptr, wts.ptr);
            run(
                ctx,
                m,
                "q38_softmax_topk10",
                (1, 1),
                256,
                &mut kargs![plg, pid, pwt],
            )?;

            // The winning lists span several warps. Underflowed zeros must
            // still win ties in expert-ID order once the four peaks are gone.
            if !short && only().is_none_or(|k| k == "q38_softmax_topk10") {
                let mut tied = [-200.0f32; Q38_EXP];
                for id in [63, 64, 128, 511] {
                    tied[id] = 0.0;
                }
                let input = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&tied))?;
                let mut ptr = input.ptr;
                run(
                    ctx,
                    m,
                    "q38_softmax_topk10",
                    (1, 1),
                    256,
                    &mut kargs![ptr, pid, pwt],
                )?;
                let mut ids = [0f32; 10];
                ids_out.copy_to_host_f32(&mut ids)?;
                assert_eq!(ids.map(f32::to_bits), [63, 64, 128, 511, 0, 1, 2, 3, 4, 5]);
                let mut weights = [0f32; 11];
                wts.copy_to_host_f32(&mut weights)?;
                assert_eq!(&weights[..4], &[0.25; 4]);
                assert_eq!(&weights[4..10], &[0.0; 6]);
            }

            let sel = ints(ctx, &[511, 0, 7, 300, 511, 64, 2, 499, 128, 510])?;
            let sh_gu = noise(ctx, rng, 1281 * 80 * 16)?;
            let (sh_sc, sh_bi) = (
                noise(ctx, rng, 1281 * 40 * 4)?,
                noise(ctx, rng, 1281 * 40 * 4)?,
            );
            let sh_d = noise(ctx, rng, d * 20 * 16)?;
            let (sh_dsc, sh_dbi) = (noise(ctx, rng, d * 10 * 4)?, noise(ctx, rng, d * 10 * 4)?);
            let act = zeros(ctx, 11 * Q38_MOE_FF * 4)?;
            let out = zeros(ctx, d * 4)?;
            for (experts, compact) in [(Q38_EXP, 0i32), (Q38_TOP_K, 1)] {
                let gw = noise(ctx, rng, (experts * 640 - s) * 80 * 16)?;
                let uw = noise(ctx, rng, experts * 640 * 80 * 16)?;
                let gsc = noise(ctx, rng, experts * 640 * 40 * 4)?;
                let gbi = noise(ctx, rng, experts * 640 * 40 * 4)?;
                let usc = noise(ctx, rng, experts * 640 * 40 * 4)?;
                let ubi = noise(ctx, rng, experts * 640 * 40 * 4)?;
                let (mut pgw, mut pgs, mut pgb, mut puw, mut pus, mut pub_) =
                    (gw.ptr, gsc.ptr, gbi.ptr, uw.ptr, usc.ptr, ubi.ptr);
                let (mut psw, mut pss, mut psb, mut px2, mut psel, mut pw2, mut pa) = (
                    sh_gu.ptr, sh_sc.ptr, sh_bi.ptr, x.ptr, sel.ptr, wts.ptr, act.ptr,
                );
                let mut cmp = compact;
                run(
                    ctx,
                    m,
                    "q38_moe_up_swiglu11",
                    (160, 11),
                    256,
                    &mut kargs![
                        pgw, pgs, pgb, puw, pus, pub_, psw, pss, psb, px2, psel, cmp, pw2, pa
                    ],
                )?;
                if compact == 0 {
                    let glo = noise(ctx, rng, experts * 640 * 40 * 4)?;
                    let ghi = noise(ctx, rng, experts * 640 * 20 * 4)?;
                    let ulo = noise(ctx, rng, experts * 640 * 40 * 4)?;
                    let uhi = noise(ctx, rng, experts * 640 * 20 * 4)?;
                    let (mut pglo, mut pghi, mut pulo, mut puhi) =
                        (glo.ptr, ghi.ptr, ulo.ptr, uhi.ptr);
                    let mut up_bases = 0x76727672u32;
                    run(
                        ctx,
                        m,
                        "q38_moe_up_swiglu11_z24",
                        (80, 11),
                        256,
                        &mut kargs![
                            pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, px2, psel,
                            pw2, pa
                        ],
                    )?;
                }
                drop((gw, uw, gsc, gbi, usc, ubi));
                let dw = noise(ctx, rng, (experts * d - s) * 20 * 16)?;
                let dsc = noise(ctx, rng, experts * d * 10 * 4)?;
                let dbi = noise(ctx, rng, experts * d * 10 * 4)?;
                let (mut pdw, mut pds, mut pdb, mut phw, mut phs, mut phb, mut po) = (
                    dw.ptr, dsc.ptr, dbi.ptr, sh_d.ptr, sh_dsc.ptr, sh_dbi.ptr, out.ptr,
                );
                run(
                    ctx,
                    m,
                    "q38_moe_down_combine11",
                    (320, 1),
                    256,
                    &mut kargs![pdw, pds, pdb, phw, phs, phb, pa, psel, cmp, pw2, po],
                )?;
                if compact == 0 {
                    let dlo = noise(ctx, rng, experts * d * 10 * 4)?;
                    let dhi = noise(ctx, rng, experts * d * 5 * 4)?;
                    let (mut pdlo, mut pdhi) = (dlo.ptr, dhi.ptr);
                    let mut dn_bases = 0x7672u32;
                    run(
                        ctx,
                        m,
                        "q38_moe_down_combine11_z24",
                        (320, 1),
                        128,
                        &mut kargs![pdw, pdlo, pdhi, dn_bases, phw, phs, phb, pa, psel, pw2, po],
                    )?;
                }
            }
        }

        // Greedy head: `[vocab]` logits (`q38_argmax_and_inc_pos` and `q38_argmax_fast`).
        {
            let logits = floats(ctx, rng, Q38_VOCAB - s * 4)?;
            let tok = zeros(ctx, 4)?;
            let pos = ints(ctx, &[7])?;
            let (mut pl, mut pt, mut pp) = (logits.ptr, tok.ptr, pos.ptr);
            run(
                ctx,
                m,
                "q38_argmax_and_inc_pos",
                (1, 1),
                256,
                &mut kargs![pl, pt, pp],
            )?;
            run(
                ctx,
                m,
                "q38_argmax_fast",
                (1, 1),
                1024,
                &mut kargs![pl, pt, pp],
            )?;
            run(ctx, m, "q38_inc_pos", (1, 1), 1, &mut kargs![pp])?;
            let mut pp_add = pos.ptr + (s * 16) as u64;
            let mut delta = 5i32;
            run(ctx, m, "q38_add_pos", (1, 1), 1, &mut kargs![pp_add, delta])?;
        }

        // Batched Prefill & Verify Kernels (`B = 5` ragged non-power-of-two batch!)
        {
            let b_cnt = 5usize;
            let mut bc = b_cnt as i32;
            let toks = ints(ctx, &[0, 7, 42, 1024, Q38_VOCAB as i32 - 1])?;
            let ew = noise(ctx, rng, (Q38_VOCAB - s) * 80 * 16)?;
            let esc = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
            let ebi = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
            let hc_b = zeros(ctx, b_cnt * hcd * 4)?;
            let (mut pew, mut pesc, mut pebi, mut ptoks, mut phcb) =
                (ew.ptr, esc.ptr, ebi.ptr, toks.ptr, hc_b.ptr);
            run(
                ctx,
                m,
                "q38_embed_init_hc4_batch",
                (10, b_cnt as u32),
                256,
                &mut kargs![pew, pesc, pebi, ptoks, phcb],
            )?;
            drop((ew, esc, ebi));

            // `q38_q4_gemm_b8` (`19` rows × `2560` cols × `5` tokens)
            {
                let rows = 19usize;
                let w = noise(ctx, rng, (rows - s) * 80 * 16)?;
                let sc = noise(ctx, rng, rows * 40 * 4)?;
                let bi = noise(ctx, rng, rows * 40 * 4)?;
                let xb = floats(ctx, rng, b_cnt * d)?;
                let yb = zeros(ctx, b_cnt * rows * 4)?;
                let (mut pw, mut psc, mut pbi, mut pxb, mut pyb) =
                    (w.ptr, sc.ptr, bi.ptr, xb.ptr, yb.ptr);
                let (mut r_i, mut c_i, mut md) = (rows as i32, d as i32, 0i32);
                run(
                    ctx,
                    m,
                    "q38_q4_gemm_b8",
                    (1, 1),
                    512,
                    &mut kargs![pw, psc, pbi, pxb, pyb, r_i, c_i, bc, md],
                )?;
            }

            // Batched HC + PLE
            {
                let hcb_in = floats(ctx, rng, b_cnt * hcd - s * 4)?;
                let gam = floats(ctx, rng, hcd)?;
                let norm_b = zeros(ctx, b_cnt * hcd * 4)?;
                let (mut phin, mut pgam, mut pnb) = (hcb_in.ptr, gam.ptr, norm_b.ptr);
                run(
                    ctx,
                    m,
                    "q38_hc_norm4_batch",
                    (4, b_cnt as u32),
                    256,
                    &mut kargs![phin, pgam, pnb],
                )?;

                let dw = noise(ctx, rng, (320 - s) * 320 * 16)?;
                let dsc = noise(ctx, rng, 320 * 160 * 4)?;
                let dbi = noise(ctx, rng, 320 * 160 * 4)?;
                let iw = noise(ctx, rng, (4 - s) * 320 * 16)?;
                let isc = noise(ctx, rng, 4 * 160 * 4)?;
                let ibi = noise(ctx, rng, 4 * 160 * 4)?;
                let low_b = zeros(ctx, b_cnt * 320 * 4)?;
                let inj_b = zeros(ctx, b_cnt * 4 * 4)?;
                let (mut pdw, mut pds, mut pdb) = (dw.ptr, dsc.ptr, dbi.ptr);
                let (mut piw, mut pis, mut pib) = (iw.ptr, isc.ptr, ibi.ptr);
                let (mut plb, mut pinjb) = (low_b.ptr, inj_b.ptr);
                let mut hi1 = 1i32;
                run(
                    ctx,
                    m,
                    "q38_hc_down_inj_10k_b4",
                    (41, 2),
                    256,
                    &mut kargs![pdw, pds, pdb, piw, pis, pib, pnb, plb, pinjb, bc, hi1],
                )?;

                let uw = noise(ctx, rng, (hcd - s) * 10 * 16)?;
                let usc = noise(ctx, rng, hcd * 5 * 4)?;
                let ubi = noise(ctx, rng, hcd * 5 * 4)?;
                let mix_b = zeros(ctx, b_cnt * d * 4)?;
                let (mut puw, mut pus, mut pub_, mut pmxb) = (uw.ptr, usc.ptr, ubi.ptr, mix_b.ptr);
                run(
                    ctx,
                    m,
                    "q38_hc_down_inj_10k_b9",
                    (41, 2),
                    256,
                    &mut kargs![pdw, pds, pdb, piw, pis, pib, pnb, plb, pinjb, bc, hi1],
                )?;
                run(
                    ctx,
                    m,
                    "q38_hc_up_mix4_b8",
                    (320, 1),
                    256,
                    &mut kargs![puw, pus, pub_, plb, pnb, pmxb, bc],
                )?;
                run(
                    ctx,
                    m,
                    "q38_hc_up_mix4_b9",
                    (320, 1),
                    256,
                    &mut kargs![puw, pus, pub_, plb, pnb, pmxb, bc],
                )?;

                let br_b = floats(ctx, rng, b_cnt * d - s * 4)?;
                let mut pbrb = br_b.ptr;
                run(
                    ctx,
                    m,
                    "q38_hc_inject4_vec_batch",
                    (3, b_cnt as u32),
                    256,
                    &mut kargs![phin, pbrb, pinjb],
                )?;

                let kv_b = floats(ctx, rng, b_cnt * 5 * d)?;
                let (nk, nq, nc) = (
                    floats(ctx, rng, hcd)?,
                    floats(ctx, rng, hcd)?,
                    floats(ctx, rng, hcd)?,
                );
                let cw = floats(ctx, rng, 4 * hcd)?;
                let hist = floats(ctx, rng, 9 * hcd - s)?;
                let pos0 = ints(ctx, &[100])?;
                let (mut pkvb, mut pnk, mut pnq, mut pnc, mut pcw, mut phist, mut ppos0) =
                    (kv_b.ptr, nk.ptr, nq.ptr, nc.ptr, cw.ptr, hist.ptr, pos0.ptr);
                run(
                    ctx,
                    m,
                    "q38_ple_inject_seq_b",
                    (4, 1),
                    256,
                    &mut kargs![phcb, pkvb, pnk, pnq, pnc, pcw, phist, ppos0, bc],
                )?;
            }

            // Batched GDN
            {
                let gin_b = floats(ctx, rng, b_cnt * 16_480)?;
                let cw = floats(ctx, rng, 4 * hcd)?;
                let hist3 = floats(ctx, rng, 3 * hcd - s)?;
                let qkv_c = zeros(ctx, b_cnt * hcd * 4)?;
                let (mut pgin, mut pcw, mut ph3, mut pqkvc) =
                    (gin_b.ptr, cw.ptr, hist3.ptr, qkv_c.ptr);
                run(
                    ctx,
                    m,
                    "q38_gdn_conv_silu_seq_b",
                    (40, 1),
                    256,
                    &mut kargs![pgin, pcw, ph3, pqkvc, bc],
                )?;

                let (al, dt, nw) = (
                    floats(ctx, rng, 48)?,
                    floats(ctx, rng, 48)?,
                    floats(ctx, rng, 128)?,
                );
                let st = floats(ctx, rng, 48 * 128 * 128 - s)?;
                let gout = zeros(ctx, b_cnt * 6144 * 4)?;
                let (mut pal, mut pdt, mut pnw, mut pst, mut pgout) =
                    (al.ptr, dt.ptr, nw.ptr, st.ptr, gout.ptr);
                let mut sig = 1i32;
                run(
                    ctx,
                    m,
                    "q38_gdn_recurrent_step_seq_b",
                    (48, 1),
                    128,
                    &mut kargs![pqkvc, pgin, pal, pdt, pnw, sig, bc, pst, pgout],
                )?;
            }

            // Batched QSA at long context (`pos0 = 4095 .. 4099`, crossing 4-token block boundary!)
            {
                let max_ctx = 4100usize;
                let mstride = max_ctx / 4;
                let qp_b = floats(ctx, rng, b_cnt * 13_952)?;
                let (qn, kn, iqn, ikn, invf) = (
                    floats(ctx, rng, 256)?,
                    floats(ctx, rng, 256)?,
                    floats(ctx, rng, 128)?,
                    floats(ctx, rng, 128)?,
                    floats(ctx, rng, 32)?,
                );
                let pos0 = ints(ctx, &[(max_ctx - b_cnt) as i32])?;
                let (qrot, qgate) = (zeros(ctx, b_cnt * 6144 * 4)?, zeros(ctx, b_cnt * 6144 * 4)?);
                let kc = noise(ctx, rng, (max_ctx - s) * 512 * 2)?;
                let vc = noise(ctx, rng, max_ctx * 512 * 2)?;
                let iqb = zeros(ctx, b_cnt * 512 * 4)?;
                let irk = floats(ctx, rng, max_ctx * 128)?;
                let ibk = floats(ctx, rng, (mstride - s) * 128)?;
                let (mut pqp, mut pqn, mut pkn, mut piqn, mut pikn, mut pinvf, mut ppos0) = (
                    qp_b.ptr, qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, invf.ptr, pos0.ptr,
                );
                let (mut pqr, mut pqg, mut pkc, mut pvc, mut piqb, mut pirk, mut pibk) = (
                    qrot.ptr, qgate.ptr, kc.ptr, vc.ptr, iqb.ptr, irk.ptr, ibk.ptr,
                );
                run(
                    ctx,
                    m,
                    "q38_qsa_prep_batch",
                    (31, b_cnt as u32),
                    256,
                    &mut kargs![pqp, pqn, pkn, piqn, pinvf, ppos0, pqr, pqg, pkc, pvc, piqb, pirk],
                )?;
                run(
                    ctx,
                    m,
                    "q38_qsa_build_blocks_batch",
                    (b_cnt as u32, 1),
                    128,
                    &mut kargs![pirk, pikn, pinvf, ppos0, pibk],
                )?;
                let sc_b = zeros(ctx, (b_cnt * mstride - s) * 4)?;
                let msk_b = ints(ctx, &vec![1i32; b_cnt * mstride])?;
                let aout_b = zeros(ctx, b_cnt * 6144 * 4)?;
                let (mut pscb, mut pmskb, mut paoutb, mut mst_i) =
                    (sc_b.ptr, msk_b.ptr, aout_b.ptr, mstride as i32);
                run(
                    ctx,
                    m,
                    "q38_qsa_score_blocks_batch",
                    ((mstride as u32).div_ceil(8), b_cnt as u32),
                    256,
                    &mut kargs![piqb, pibk, ppos0, mst_i, pscb],
                )?;
                run(
                    ctx,
                    m,
                    "q38_qsa_select_top512_batch",
                    (1, b_cnt as u32),
                    256,
                    &mut kargs![pscb, ppos0, mst_i, pmskb],
                )?;
                run(
                    ctx,
                    m,
                    "q38_qsa_attn_batch",
                    (24, b_cnt as u32),
                    256,
                    &mut kargs![pqr, pqg, pkc, pvc, pmskb, ppos0, mst_i, paoutb],
                )?;
            }

            // Batched Router + Grouped Active-Expert Z24 MoE + Batched ArgMax
            {
                let rw = noise(ctx, rng, (Q38_EXP - s) * 320 * 16)?;
                let xb = floats(ctx, rng, b_cnt * d)?;
                let rlog_b = floats(ctx, rng, b_cnt * Q38_EXP - s)?;
                let (mut prw, mut pxb, mut prlb) = (rw.ptr, xb.ptr, rlog_b.ptr);
                run(
                    ctx,
                    m,
                    "q38_bf16_router_512_b4",
                    (64, 2),
                    256,
                    &mut kargs![prw, pxb, prlb, bc],
                )?;
                run(
                    ctx,
                    m,
                    "q38_bf16_router_512_b9",
                    (64, 1),
                    256,
                    &mut kargs![prw, pxb, prlb, bc],
                )?;

                let mut ids_vec = Vec::with_capacity(b_cnt * 10);
                for t in 0..b_cnt {
                    ids_vec.extend_from_slice(&[
                        511,
                        0,
                        (t * 3 + 1) as i32,
                        300,
                        511,
                        64,
                        2,
                        499,
                        128,
                        510,
                    ]);
                }
                let sids_b = ints(ctx, &ids_vec)?;
                let swts_b = floats(ctx, rng, b_cnt * 11)?;
                let (mut psids, mut pswts) = (sids_b.ptr, swts_b.ptr);
                run(
                    ctx,
                    m,
                    "q38_softmax_topk10_batch",
                    (1, b_cnt as u32),
                    256,
                    &mut kargs![prlb, psids, pswts],
                )?;
                // Re-seed `sids_b` so expert 511 is guaranteed active for exact-size boundary check!
                let sids_511 = ints(ctx, &ids_vec)?;
                let mut ps511 = sids_511.ptr;
                let eoff = zeros(ctx, 513 * 4)?;
                let epairs = zeros(ctx, (b_cnt * 10 - s) * 4)?;
                let (mut peoff, mut pepairs) = (eoff.ptr, epairs.ptr);
                run(
                    ctx,
                    m,
                    "q38_moe_build_plan_b64",
                    (1, 1),
                    512,
                    &mut kargs![ps511, bc, peoff, pepairs],
                )?;

                // Deterministic host-built active-expert plan (`expert 511` active!) for grouped MoE kernels
                let mut counts = vec![0i32; 512];
                for &e in &ids_vec {
                    counts[e as usize] += 1;
                }
                let mut offsets_vec = vec![0i32; 513];
                for e in 0..512 {
                    offsets_vec[e + 1] = offsets_vec[e] + counts[e];
                }
                let mut cur = offsets_vec[..512].to_vec();
                let mut pairs_vec = vec![0i32; b_cnt * 10];
                for (idx, &e) in ids_vec.iter().enumerate() {
                    let b_i = (idx / 10) as i32;
                    let k_i = (idx % 10) as i32;
                    let slot = cur[e as usize] as usize;
                    cur[e as usize] += 1;
                    pairs_vec[slot] = (b_i << 8) | k_i;
                }
                let eoff_ok = ints(ctx, &offsets_vec)?;
                let epairs_ok = ints(ctx, &pairs_vec)?;
                let (mut peoff_ok, mut pep_ok) = (eoff_ok.ptr, epairs_ok.ptr);

                let sh_gu = noise(ctx, rng, 1281 * 80 * 16)?;
                let (sh_sc, sh_bi) = (
                    noise(ctx, rng, 1281 * 40 * 4)?,
                    noise(ctx, rng, 1281 * 40 * 4)?,
                );
                let act_b = zeros(ctx, b_cnt * 11 * Q38_MOE_FF * 4)?;
                {
                    let gw = noise(ctx, rng, (Q38_EXP * 640 - s) * 80 * 16)?;
                    let uw = noise(ctx, rng, Q38_EXP * 640 * 80 * 16)?;
                    let glo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                    let ghi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                    let ulo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                    let uhi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                    let (mut pgw, mut pglo, mut pghi, mut puw, mut pulo, mut puhi) =
                        (gw.ptr, glo.ptr, ghi.ptr, uw.ptr, ulo.ptr, uhi.ptr);
                    let (mut psw, mut pss, mut psb, mut pactb) =
                        (sh_gu.ptr, sh_sc.ptr, sh_bi.ptr, act_b.ptr);
                    let mut up_bases = 0x76727672u32;
                    run(
                        ctx,
                        m,
                        "q38_moe_up_grouped_z24",
                        (80, 513),
                        512,
                        &mut kargs![
                            pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, pxb,
                            peoff_ok, pep_ok, bc, pswts, pactb
                        ],
                    )?;
                }
                {
                    let dw = noise(ctx, rng, (Q38_EXP * d - s) * 20 * 16)?;
                    let dlo = noise(ctx, rng, Q38_EXP * d * 10 * 4)?;
                    let dhi = noise(ctx, rng, Q38_EXP * d * 5 * 4)?;
                    let sh_d = noise(ctx, rng, d * 20 * 16)?;
                    let (sh_dsc, sh_dbi) =
                        (noise(ctx, rng, d * 10 * 4)?, noise(ctx, rng, d * 10 * 4)?);
                    let dpart = zeros(ctx, b_cnt * 11 * d * 4)?;
                    let mout_b = zeros(ctx, (b_cnt * d - s) * 4)?;
                    let (mut pdw, mut pdlo, mut pdhi, mut phd, mut phds, mut phdb) =
                        (dw.ptr, dlo.ptr, dhi.ptr, sh_d.ptr, sh_dsc.ptr, sh_dbi.ptr);
                    let (mut pactb, mut pdpart, mut pmout) = (act_b.ptr, dpart.ptr, mout_b.ptr);
                    let mut dn_bases = 0x7672u32;
                    run(
                        ctx,
                        m,
                        "q38_moe_down_grouped_z24",
                        (40, 513),
                        256,
                        &mut kargs![
                            pdw, pdlo, pdhi, dn_bases, phd, phds, phdb, pactb, peoff_ok, pep_ok,
                            pswts, bc, pdpart
                        ],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_moe_combine11_batch",
                        (10, b_cnt as u32),
                        256,
                        &mut kargs![pdpart, pmout],
                    )?;
                }

                let log_b = floats(ctx, rng, b_cnt * Q38_VOCAB - s * 4)?;
                let out_t = zeros(ctx, b_cnt * 4)?;
                let pos_b = ints(ctx, &[12])?;
                let (mut plogb, mut poutt, mut pposb) = (log_b.ptr, out_t.ptr, pos_b.ptr);
                run(
                    ctx,
                    m,
                    "q38_argmax_fast_batch",
                    (b_cnt as u32, 1),
                    1024,
                    &mut kargs![plogb, poutt, pposb, bc],
                )?;

                // Fast Multi-Row Speculative Verify & `O(1)` Per-Row Checkpoint Kernels (`B <= 8`)
                {
                    let rows = 19usize;
                    let w = noise(ctx, rng, (rows - s) * 80 * 16)?;
                    let sc = noise(ctx, rng, rows * 40 * 4)?;
                    let bi = noise(ctx, rng, rows * 40 * 4)?;
                    let xb2 = floats(ctx, rng, 2 * d)?;
                    let yb2 = zeros(ctx, 2 * rows * 4)?;
                    let xb4 = floats(ctx, rng, 4 * d)?;
                    let yb4 = zeros(ctx, 4 * rows * 4)?;
                    let (mut pw, mut psc, mut pbi) = (w.ptr, sc.ptr, bi.ptr);
                    let (mut px2, mut py2, mut px4, mut py4) = (xb2.ptr, yb2.ptr, xb4.ptr, yb4.ptr);
                    let (mut r_i, mut b2_i, mut b4_i, mut md) = (rows as i32, 2i32, 4i32, 0i32);
                    run(
                        ctx,
                        m,
                        "q38_q4_gemv_2560_b2",
                        (1, 1),
                        512,
                        &mut kargs![pw, psc, pbi, px2, py2, r_i, b2_i, md],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_q4_gemv_2560_b4",
                        (1, 1),
                        512,
                        &mut kargs![pw, psc, pbi, px4, py4, r_i, b4_i, md],
                    )?;
                    let cols_6k = 6144usize;
                    let w6 = noise(ctx, rng, (rows - s) * 192 * 16)?;
                    let sc6 = noise(ctx, rng, rows * 96 * 4)?;
                    let bi6 = noise(ctx, rng, rows * 96 * 4)?;
                    let x6_b2 = floats(ctx, rng, 2 * cols_6k)?;
                    let y6_b2 = zeros(ctx, 2 * rows * 4)?;
                    let (mut pw6, mut psc6, mut pbi6, mut px6, mut py6) =
                        (w6.ptr, sc6.ptr, bi6.ptr, x6_b2.ptr, y6_b2.ptr);
                    let mut c6_i = cols_6k as i32;
                    run(
                        ctx,
                        m,
                        "q38_q4_gemv_b2",
                        (3, 1),
                        256,
                        &mut kargs![pw6, psc6, pbi6, px6, py6, r_i, c6_i, md],
                    )?;

                    let dw = noise(ctx, rng, 320 * 320 * 16)?;
                    let dsc = noise(ctx, rng, 320 * 160 * 4)?;
                    let dbi = noise(ctx, rng, 320 * 160 * 4)?;
                    let iw = noise(ctx, rng, (4 - s) * 320 * 16)?;
                    let isc = noise(ctx, rng, 4 * 160 * 4)?;
                    let ibi = noise(ctx, rng, 4 * 160 * 4)?;
                    let n_b2 = floats(ctx, rng, 2 * hcd)?;
                    let low_b2 = zeros(ctx, 2 * 320 * 4)?;
                    let inj_b2 = zeros(ctx, 2 * 4 * 4)?;
                    let (mut pdw, mut pds, mut pdb) = (dw.ptr, dsc.ptr, dbi.ptr);
                    let (mut piw, mut pis, mut pib) = (iw.ptr, isc.ptr, ibi.ptr);
                    let (mut pnb2, mut plb2, mut pib2) = (n_b2.ptr, low_b2.ptr, inj_b2.ptr);
                    let mut hi1 = 1i32;
                    run(
                        ctx,
                        m,
                        "q38_hc_down_inj_10k_b2",
                        (81, 1),
                        256,
                        &mut kargs![pdw, pds, pdb, piw, pis, pib, pnb2, plb2, pib2, hi1],
                    )?;

                    let uw = noise(ctx, rng, (hcd - s) * 10 * 16)?;
                    let usc = noise(ctx, rng, hcd * 5 * 4)?;
                    let ubi = noise(ctx, rng, hcd * 5 * 4)?;
                    let mix_b2 = zeros(ctx, 2 * d * 4)?;
                    let (mut puw, mut pus, mut pub_, mut pmxb2) =
                        (uw.ptr, usc.ptr, ubi.ptr, mix_b2.ptr);
                    run(
                        ctx,
                        m,
                        "q38_hc_up_mix4_b2",
                        (320, 1),
                        256,
                        &mut kargs![puw, pus, pub_, plb2, pnb2, pmxb2],
                    )?;
                }
                {
                    let gw = noise(ctx, rng, (Q38_EXP * 640 - s) * 80 * 16)?;
                    let uw = noise(ctx, rng, Q38_EXP * 640 * 80 * 16)?;
                    let glo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                    let ghi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                    let ulo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                    let uhi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                    let (mut pgw, mut pglo, mut pghi, mut puw, mut pulo, mut puhi) =
                        (gw.ptr, glo.ptr, ghi.ptr, uw.ptr, ulo.ptr, uhi.ptr);
                    let (mut psw, mut pss, mut psb, mut pactb) =
                        (sh_gu.ptr, sh_sc.ptr, sh_bi.ptr, act_b.ptr);
                    let mut up_bases = 0x76727672u32;
                    run(
                        ctx,
                        m,
                        "q38_moe_up_swiglu11_z24_bn",
                        (160, (11 * b_cnt) as u32),
                        256,
                        &mut kargs![
                            pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, pxb, ps511,
                            pswts, pactb
                        ],
                    )?;
                }
                {
                    let dw = noise(ctx, rng, (Q38_EXP * d - s) * 20 * 16)?;
                    let dlo = noise(ctx, rng, Q38_EXP * d * 10 * 4)?;
                    let dhi = noise(ctx, rng, Q38_EXP * d * 5 * 4)?;
                    let sh_d = noise(ctx, rng, d * 20 * 16)?;
                    let (sh_dsc, sh_dbi) =
                        (noise(ctx, rng, d * 10 * 4)?, noise(ctx, rng, d * 10 * 4)?);
                    let mout_b = zeros(ctx, (b_cnt * d - s) * 4)?;
                    let (mut pdw, mut pdlo, mut pdhi, mut phd, mut phds, mut phdb) =
                        (dw.ptr, dlo.ptr, dhi.ptr, sh_d.ptr, sh_dsc.ptr, sh_dbi.ptr);
                    let (mut pactb, mut pmout) = (act_b.ptr, mout_b.ptr);
                    let mut dn_bases = 0x7672u32;
                    run(
                        ctx,
                        m,
                        "q38_moe_down_combine11_z24_bn",
                        (80, b_cnt as u32),
                        256,
                        &mut kargs![
                            pdw, pdlo, pdhi, dn_bases, phd, phds, phdb, pactb, ps511, pswts, pmout
                        ],
                    )?;
                }
                {
                    let hc_ple = floats(ctx, rng, 3 * hcd)?;
                    let kv_ple = floats(ctx, rng, 3 * (hcd + d))?;
                    let (nk, nq, nc) = (
                        floats(ctx, rng, hcd)?,
                        floats(ctx, rng, hcd)?,
                        floats(ctx, rng, hcd)?,
                    );
                    let cw4 = floats(ctx, rng, hcd * 4)?;
                    let h9 = floats(ctx, rng, 9 * hcd)?;
                    let ckpt_ple = zeros(ctx, (2 * 9 * hcd - s) * 4)?;
                    let pos_p = ints(ctx, &[5])?;
                    let mut b3 = 3i32;
                    let (mut phc, mut pkv, mut pnk, mut pnq, mut pnc, mut pcw, mut ph9) = (
                        hc_ple.ptr, kv_ple.ptr, nk.ptr, nq.ptr, nc.ptr, cw4.ptr, h9.ptr,
                    );
                    let (mut pck, mut ppos) = (ckpt_ple.ptr, pos_p.ptr);
                    run(
                        ctx,
                        m,
                        "q38_ple_inject_ckpt_b8",
                        (4, 1),
                        256,
                        &mut kargs![phc, pkv, pnk, pnq, pnc, pcw, ph9, pck, ppos, b3],
                    )?;
                }
                {
                    let gin = floats(ctx, rng, 3 * 16_480)?;
                    let cw4 = floats(ctx, rng, hcd * 4)?;
                    let ch3 = floats(ctx, rng, hcd * 3)?;
                    let c_ckpt = zeros(ctx, (2 * hcd * 3 - s) * 4)?;
                    let qkvc = zeros(ctx, 3 * hcd * 4)?;
                    let (al, dtb, nw) = (
                        floats(ctx, rng, 48)?,
                        floats(ctx, rng, 48)?,
                        floats(ctx, rng, 128)?,
                    );
                    let st = floats(ctx, rng, 48 * 128 * 128)?;
                    let s_ckpt = zeros(ctx, (2 * 48 * 128 * 128 - s) * 4)?;
                    let gout = zeros(ctx, 3 * 6144 * 4)?;
                    let (mut b3, mut sig) = (3i32, 0i32);
                    let (mut pgin, mut pcw, mut pch3, mut pcck, mut pqkvc) =
                        (gin.ptr, cw4.ptr, ch3.ptr, c_ckpt.ptr, qkvc.ptr);
                    let (mut pal, mut pdt, mut pnw, mut pst, mut psck, mut pgout) =
                        (al.ptr, dtb.ptr, nw.ptr, st.ptr, s_ckpt.ptr, gout.ptr);
                    run(
                        ctx,
                        m,
                        "q38_gdn_conv_silu_ckpt_b8",
                        (40, 1),
                        256,
                        &mut kargs![pgin, pcw, pch3, pcck, pqkvc, b3],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_gdn_recurrent_step_ckpt_b8",
                        (48, 1),
                        128,
                        &mut kargs![pqkvc, pgin, pal, pdt, pnw, sig, b3, pst, psck, pgout],
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn exact_size_qwen38_kernels() -> Result<(), String> {
        cases(false)
    }

    #[test]
    #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
    fn exact_size_qwen38_red_control() -> Result<(), String> {
        let _ = cases(true);
        Ok(())
    }
}

#[test]
#[ignore = "requires Qwen3.8 checkpoint (`LEANSONIC_Q38_MODEL`) and CUDA device"]
fn verify_batch_cost_and_ckpt_0ulp() -> Result<(), String> {
    use super::*;
    let dir =
        std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL".to_string())?;
    let prompt: Vec<u32> = (0..32).map(|i| ((i * 7 + 100) % 50_000) as u32).collect();
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, 2048, true)?;

    // 1. Greedy ground truth (24 tokens)
    eng.reset()?;
    let (first, _) = eng.prefill_tokens(&prompt)?;
    let mut ref_ids = vec![first];
    let mut cur = first;
    for _ in 1..24 {
        cur = eng.forward_greedy_token(cur)?;
        ref_ids.push(cur);
    }

    // 2. Simulated speculative verify (`B = 4` with alternating deliberate mismatches at `acc = 0, 1, 2, 3`)
    eng.reset()?;
    let (first2, _) = eng.prefill_tokens(&prompt)?;
    assert_eq!(first2, first);
    let mut sim_ids = vec![first2];
    let mut step = 0usize;
    let mut cur2 = first2;
    while sim_ids.len() < 24 {
        let target_acc = step % 4; // 0, 1, 2, 3 accepted drafts!
        let mut cand = vec![cur2];
        for k in 0..3usize {
            let true_tok = if sim_ids.len() + k < ref_ids.len() {
                ref_ids[sim_ids.len() + k]
            } else {
                1
            };
            cand.push(if k < target_acc {
                true_tok
            } else {
                true_tok ^ 12345
            });
        }
        let v_out = eng.forward_verify_tokens(&cand)?;
        let mut acc = 0usize;
        while acc < 3 && v_out[acc] == cand[acc + 1] {
            acc += 1;
        }
        for &d in &cand[1..=acc] {
            if sim_ids.len() < 24 {
                sim_ids.push(d);
            }
        }
        let bonus = v_out[acc];
        if sim_ids.len() < 24 {
            sim_ids.push(bonus);
        }
        eng.commit_or_rollback_verify_row(acc)?;
        cur2 = bonus;
        step += 1;
    }
    assert_eq!(
        sim_ids, ref_ids,
        "O(1) verify row checkpoint diverged from solo greedy!"
    );
    eprintln!("[PASS] 0-ULP O(1) commit_or_rollback_verify_row matched 24/24 greedy tokens across acc=0,1,2,3!");

    // 3. Measure steady-state `forward_verify_tokens` latency for `B = 1, 2, 3, 4, 8`
    for &b in &[1usize, 2, 3, 4, 8] {
        eng.reset()?;
        let _ = eng.prefill_tokens(&prompt)?;
        let dummy: Vec<u32> = (0..b).map(|i| (1000 + i * 13) as u32).collect();
        for _ in 0..3 {
            let _ = eng.forward_verify_tokens(&dummy)?;
        }
        let iters = 16usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = eng.forward_verify_tokens(&dummy)?;
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!("forward_verify_tokens B={b}: {avg_ms:.2} ms");
    }
    Ok(())
}

#[test]
fn basin_kv_looped_t2_qsa_slots_and_cert_head_verify_pos_contract() {
    use super::Q38_BASIN_SLOTS_CAP;
    assert_eq!(Q38_BASIN_SLOTS_CAP, 64);
    let sched = crate::qwen38_loop_adapter::build_loop_schedule(2);
    assert_eq!(sched.len(), 64);
    let mut seen_qsa_slots = std::collections::HashSet::new();
    for step in &sched {
        let is_qsa = (step.physical_layer + 1).is_multiple_of(4);
        if is_qsa {
            assert!(
                step.state_slot < Q38_BASIN_SLOTS_CAP,
                "QSA state_slot {} out of Q38_BASIN_SLOTS_CAP",
                step.state_slot
            );
            assert!(
                seen_qsa_slots.insert(step.state_slot),
                "duplicate BasinKV QSA state_slot {} between Pass 0 and Pass 1!",
                step.state_slot
            );
        }
    }
    assert_eq!(
        seen_qsa_slots.len(),
        16,
        "expected 12 Pass-0 + 4 Pass-1 disjoint QSA BasinKV slots"
    );

    // Guard against early return in `enqueue_verify_logits_tail` skipping `d_global_pos` update (#498).
    let moe_verify_src = include_str!("moe_verify.rs");
    assert!(
        !moe_verify_src.contains("return ch.enqueue_greedy"),
        "enqueue_verify_logits_tail must not early-return before updating BasinKV d_global_pos"
    );

    // Guard against committing un-emitted tail tokens when `max_new_tokens` or `stop_tokens`
    // terminates inside `seq[..=a]` during speculative decode (#498).
    let mtp_src = include_str!("../qwen38_mtp.rs");
    assert!(
        !mtp_src.contains("eng.commit_or_rollback_verify_row(a)?"),
        "spec_decode_tokens* must commit `commit_row` (not `a`) when stopping inside `seq[..=a]`"
    );
    let decode_src = include_str!("decode.rs");
    assert!(
        decode_src.contains("ckpt.last_b_count < 2"),
        "commit_or_rollback_verify_row must not replay GDN when last_b_count == 1 under replay_ssm"
    );

    // Guard against passing `k_groups64` instead of `(batch + 3) & !3` as `sc_stride` to
    // `quant_prefill_i8_to` in wide MTP warm-up (#498).
    let prefill_src = include_str!("../qwen38_prefill.rs");
    assert!(
        prefill_src.contains("sc_stride < tokens"),
        "quant_prefill_i8_to must reject sc_stride < tokens"
    );
    assert!(
        !prefill_src.contains("k_groups64, dst_base"),
        "quant_prefill_i8_to sc_stride must be token-aligned `(batch + 3) & !3`, not k_groups64"
    );

    // Guard against Use-After-Free in `decode_graph` / `verify_graphs` when wide prefill grows
    // FLIST scratch (#498): `FlistQ38Scratch` must keep `b <= 9` buffers & aux_stream immutable.
    assert!(
        moe_verify_src.contains("sc.ensure_wide(b_count)"),
        "ensure_flist_scratch_ptrs must grow FlistQ38WideScratch without freeing b<=9 graph buffers"
    );
}
