// Exact-size & planted-fault (`short = true` -> `rc = 77`) sanitizer tests +
// `0-ULP` / numerical parity checks for `#304` GDN WY, Wide-64 MoE, Grouped Verify MoE,
// and SM120 Solo Decode kernels.
const GDN_WY_KERNELS: &[&str] = &[
    "q38_gdn_recurrent_step_r32",
    "q38_gdn_recurrent_step_ckpt_b8_r32",
    "q38_gdn_replay_state_r32",
    "q38_gdn_wy_prep_chunk64",
    "q38_gdn_wy_scan_chunk64",
    "q38_gdn_wy_norm_gate",
    "q38_hc_down_inj_10k_fast",
    "q38_bf16_router_512_fast",
    "q38_moe_prefill_tc_z24_up_wide64",
    "q38_moe_prefill_tc_z24_down_wide64",
    "q38_moe_build_tiles_wide",
    "q38_moe_prefill_tc_z24_up_tile64",
    "q38_moe_prefill_tc_z24_down_tile64",
    "q38_moe_sh_swiglu_pack",
    "q38_moe_combine10_sh_batch",
    "q38_moe_build_active_b8",
    "q38_moe_verify_grouped_z24_up81",
    "q38_moe_verify_grouped_z24_down81",
    "q38_prefill_packed_gemm_128",
    "q38_prefill_packed_gemm_64x128",
    "q38_gr_up_mix_tc_wide64",
    "q38_gr_up_mix_packed64",
    "q38_gr_norm_pack_batch",
    "q38_gr_write_norm_pack_batch",
    "q38_prefill_quant_i8",
    "q38_prefill_unpack_w_i8",
    "q38_prefill_i8_gemm_128",
    "q38_prefill_i8_gemm_64x128",
    "q38_moe_prefill_i8_z24_up_tile96",
    "q38_moe_prefill_i8_z24_down_tile96",
    "q38_ple_prep_wide",
    "q38_ple_conv_wide",
    "q38_q4_gemv_2560_r2",
    "q38_moe_build_items_wide",
    "q38_moe_prefill_tc_z24_up_items",
    "q38_moe_prefill_tc_z24_down_items",
    "q38_moe_build_spilled_plan_wide",
    "q38_moe_stage_spilled_experts",
    "q38_moe_prefill_tc_z24_up_spilled",
    "q38_moe_prefill_tc_z24_down_spilled",
];

fn run_unfiltered_smem(
    ctx: &Arc<CudaContextHandle>,
    m: CUmodule,
    name: &str,
    grid: (u32, u32),
    block: u32,
    smem: u32,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    let f = module_function(ctx, m, name)?;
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
                smem,
                ctx.compute_stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            name,
        )?;
    }
    ctx.sync_compute()
}

fn run_unfiltered(
    ctx: &Arc<CudaContextHandle>,
    m: CUmodule,
    name: &str,
    grid: (u32, u32),
    block: u32,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    run_unfiltered_smem(ctx, m, name, grid, block, 0, args)
}

fn gdn_wy_cases(ctx: &Arc<CudaContextHandle>, m: CUmodule, short: bool) -> Result<(), String> {
    let chosen = only();
    let use_case = |name: &str| chosen.as_ref().is_none_or(|s| s == name);
    let s = usize::from(short);
    let mut rng = Lcg(304);
    let rng = &mut rng;

    // 1. `q38_gdn_recurrent_step_r32`
    let name = "q38_gdn_recurrent_step_r32";
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
        let qkv = floats(ctx, rng, Q38_HC_D)?;
        let zba = floats(ctx, rng, 6_240)?;
        let al = floats(ctx, rng, 48)?;
        let dt = floats(ctx, rng, 48)?;
        let nw = floats(ctx, rng, 128)?;
        let st = floats(ctx, rng, 48 * 128 * 128 - s)?;
        let out = zeros(ctx, 6_144 * 4)?;
        let (mut pq, mut pz, mut pa, mut pd, mut pn, mut pst, mut po) =
            (qkv.ptr, zba.ptr, al.ptr, dt.ptr, nw.ptr, st.ptr, out.ptr);
        for mut sig in [0i32, 1] {
            run(
                ctx,
                m,
                name,
                (48, 1),
                512,
                &mut kargs![pq, pz, pa, pd, pn, sig, pst, po],
            )?;
        }
    }

    // 2 & 2b. `q38_gdn_recurrent_step_ckpt_b8_r32` + `q38_gdn_replay_state_r32` (`0-ULP` parity!)
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_recurrent_step_ckpt_b8_r32")) || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_replay_state_r32")) {
        let b = 3usize;
        let qkvc = floats(ctx, rng, b * Q38_HC_D)?;
        let gin = floats(ctx, rng, b * 16_480)?;
        let al = floats(ctx, rng, 48)?;
        let dt = floats(ctx, rng, 48)?;
        let nw = floats(ctx, rng, 128)?;
        let st0_host: Vec<f32> = (0..(48 * 128 * 128))
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let st_batch = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&st0_host))?;
        let s_ck = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_recurrent_step_ckpt_b8_r32")) {
            s
        } else {
            0
        };
        let rep_ckpt = zeros(ctx, ((b - 1) * 8_288 - s_ck) * 4)?;
        let gout = zeros(ctx, b * 6_144 * 4)?;
        let (mut pq, mut pg, mut pa, mut pd, mut pn, mut pst, mut pck, mut po) = (
            qkvc.ptr,
            gin.ptr,
            al.ptr,
            dt.ptr,
            nw.ptr,
            st_batch.ptr,
            rep_ckpt.ptr,
            gout.ptr,
        );
        let (mut sig, mut bc) = (1i32, b as i32);
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_recurrent_step_ckpt_b8_r32")) {
            run(
                ctx,
                m,
                "q38_gdn_recurrent_step_ckpt_b8_r32",
                (48, 1),
                512,
                &mut kargs![pq, pg, pa, pd, pn, sig, bc, pst, pck, po],
            )?;
        } else {
            run_unfiltered(
                ctx,
                m,
                "q38_gdn_recurrent_step_ckpt_b8_r32",
                (48, 1),
                512,
                &mut kargs![pq, pg, pa, pd, pn, sig, bc, pst, pck, po],
            )?;
        }
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_replay_state_r32")) {
            let s_rep = s;
            let st_rep = DeviceBuf::from_host_bytes(
                ctx,
                &f32_slice_bytes(&st0_host)[..(48 * 128 * 128 - s_rep) * 4],
            )?;
            let mut pst_r = st_rep.ptr;
            let mut rsteps = (b - 1) as i32;
            run(
                ctx,
                m,
                "q38_gdn_replay_state_r32",
                (48, 1),
                512,
                &mut kargs![pck, pa, pd, rsteps, pst_r],
            )?;
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let st_solo2 = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&st0_host))?;
                let out_solo2 = zeros(ctx, 6_144 * 4)?;
                for step in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(((b - 1) * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                    let mut pq_s = qkvc.ptr + (step * Q38_HC_D * 4) as u64;
                    let mut pz_s = gin.ptr + ((step * 16_480 + 10_240) * 4) as u64;
                    let mut pst_s = st_solo2.ptr;
                    let mut po_s = out_solo2.ptr;
                    run_unfiltered(
                        ctx,
                        m,
                        "q38_gdn_recurrent_step_r32",
                        (48, 1),
                        512,
                        &mut kargs![pq_s, pz_s, pa, pd, pn, sig, pst_s, po_s],
                    )?;
                }
                let mut got_r = vec![0.0f32; 48 * 128 * 128];
                let mut exp_r = vec![0.0f32; 48 * 128 * 128];
                st_rep.copy_to_host_f32(&mut got_r)?;
                st_solo2.copy_to_host_f32(&mut exp_r)?;
                for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((got_r.len() * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                    assert_eq!(
                        got_r[i].to_bits(),
                        exp_r[i].to_bits(),
                        "0-ULP replay state mismatch at {i}"
                    );
                }
            }
        }
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short && crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_recurrent_step_ckpt_b8_r32"))) {
            let st_solo = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&st0_host))?;
            let out_solo = zeros(ctx, 6_144 * 4)?;
            let mut batch_out_h = vec![0.0f32; b * 6_144];
            gout.copy_to_host_f32(&mut batch_out_h)?;
            for step in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((b * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                let mut pq_s = qkvc.ptr + (step * Q38_HC_D * 4) as u64;
                let mut pz_s = gin.ptr + ((step * 16_480 + 10_240) * 4) as u64;
                let mut pst_s = st_solo.ptr;
                let mut po_s = out_solo.ptr;
                run_unfiltered(
                    ctx,
                    m,
                    "q38_gdn_recurrent_step_r32",
                    (48, 1),
                    512,
                    &mut kargs![pq_s, pz_s, pa, pd, pn, sig, pst_s, po_s],
                )?;
                let mut solo_h = vec![0.0f32; 6_144];
                out_solo.copy_to_host_f32(&mut solo_h)?;
                for d in 0..crate::generated_spec::Q38_GDN_TOTAL_V_DIM_1481_SSOT {
                    assert_eq!(
                        solo_h[d].to_bits(),
                        batch_out_h[step * 6_144 + d].to_bits(),
                        "0-ULP mismatch between step_r32 and step_ckpt_b8_r32 at step={step}, d={d}"
                    );
                }
            }
            let mut st_b_h = vec![0.0f32; 48 * 128 * 128];
            let mut st_s_h = vec![0.0f32; 48 * 128 * 128];
            st_batch.copy_to_host_f32(&mut st_b_h)?;
            st_solo.copy_to_host_f32(&mut st_s_h)?;
            for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((st_b_h.len() * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                assert_eq!(
                    st_b_h[i].to_bits(),
                    st_s_h[i].to_bits(),
                    "0-ULP state mismatch at {i}"
                );
            }
        }
    }

    // 3, 4 & 5. `q38_gdn_wy_prep_chunk64`, `q38_gdn_wy_scan_chunk64`, `q38_gdn_wy_norm_gate`
    // Tested on ragged `B = 150` (`n_chunks = 3`: `64 + 64 + 22`) + numerical parity vs `seq_b`!
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_prep_chunk64"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_scan_chunk64"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_norm_gate"))
    {
        let b = 150usize;
        let nc = b.div_ceil(64); // 3
        let qkvc_h: Vec<f32> = (0..(b * Q38_HC_D))
            .map(|i| (((i * 17 + 3) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let gin_h: Vec<f32> = (0..(b * 16_480))
            .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let al_h: Vec<f32> = (0..48).map(|i| -2.0 - (i as f32) * 0.05).collect();
        let dt_h: Vec<f32> = (0..48).map(|i| -1.5 + (i as f32) * 0.02).collect();
        let nw_h: Vec<f32> = (0..128).map(|i| 0.8 + (i as f32) * 0.003).collect();
        let st0_h: Vec<f32> = (0..(48 * 128 * 128))
            .map(|i| (((i * 7 + 11) % 89) as f32 - 44.0) * 0.005)
            .collect();

        let qkvc = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&qkvc_h))?;
        let gin = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&gin_h))?;
        let al = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&al_h))?;
        let dt = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&dt_h))?;
        let nw = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&nw_h))?;

        let s_prep = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_prep_chunk64")) { s } else { 0 };
        let s_scan = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_scan_chunk64")) { s } else { 0 };
        let s_ng = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_norm_gate")) { s } else { 0 };

        let slot64 = nc * 48 * 4096 * 4;
        let slot32 = nc * 48 * 2048 * 4;
        let wy_u = zeros(ctx, slot64)?;
        let wy_w = zeros(ctx, slot64)?;
        let wy_qd = zeros(ctx, slot64)?;
        let wy_ket = zeros(ctx, slot64)?;
        let wy_m = zeros(ctx, slot32 - s_prep * 4)?;
        let wy_gend = zeros(ctx, nc * 48 * 4)?;

        let mut bc = b as i32;
        let mut nc_i = nc as i32;
        let mut sig = 1i32;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_prep_chunk64")) {
            let (mut pq, mut pg, mut pa, mut pd) = (qkvc.ptr, gin.ptr, al.ptr, dt.ptr);
            let (mut pu, mut pw, mut pqd, mut pke, mut pm, mut pge) =
                (wy_u.ptr, wy_w.ptr, wy_qd.ptr, wy_ket.ptr, wy_m.ptr, wy_gend.ptr);
            run(
                ctx,
                m,
                "q38_gdn_wy_prep_chunk64",
                (48, nc as u32),
                128,
                &mut kargs![pq, pg, pa, pd, bc, pu, pw, pqd, pke, pm, pge],
            )?;
        } else if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let (mut pq, mut pg, mut pa, mut pd) = (qkvc.ptr, gin.ptr, al.ptr, dt.ptr);
            let (mut pu, mut pw, mut pqd, mut pke, mut pm, mut pge) =
                (wy_u.ptr, wy_w.ptr, wy_qd.ptr, wy_ket.ptr, wy_m.ptr, wy_gend.ptr);
            run_unfiltered(
                ctx,
                m,
                "q38_gdn_wy_prep_chunk64",
                (48, nc as u32),
                128,
                &mut kargs![pq, pg, pa, pd, bc, pu, pw, pqd, pke, pm, pge],
            )?;
        }

        let st_wy = DeviceBuf::from_host_bytes(ctx, &f32_slice_bytes(&st0_h)[..(48 * 128 * 128 - s_scan) * 4])?;
        let gout_wy = zeros(ctx, (b * 6_144 - s_ng * 4) * 4)?;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_scan_chunk64")) {
            let (mut pu, mut pw, mut pqd, mut pke, mut pm, mut pge, mut pst, mut po) = (
                wy_u.ptr,
                wy_w.ptr,
                wy_qd.ptr,
                wy_ket.ptr,
                wy_m.ptr,
                wy_gend.ptr,
                st_wy.ptr,
                gout_wy.ptr,
            );
            run(
                ctx,
                m,
                "q38_gdn_wy_scan_chunk64",
                (96, 1),
                128,
                &mut kargs![pu, pw, pqd, pke, pm, pge, bc, nc_i, pst, po],
            )?;
        } else if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short && crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_norm_gate"))) {
            let (mut pu, mut pw, mut pqd, mut pke, mut pm, mut pge, mut pst, mut po) = (
                wy_u.ptr,
                wy_w.ptr,
                wy_qd.ptr,
                wy_ket.ptr,
                wy_m.ptr,
                wy_gend.ptr,
                st_wy.ptr,
                gout_wy.ptr,
            );
            run_unfiltered(
                ctx,
                m,
                "q38_gdn_wy_scan_chunk64",
                (96, 1),
                128,
                &mut kargs![pu, pw, pqd, pke, pm, pge, bc, nc_i, pst, po],
            )?;
        }

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_norm_gate")) {
            let (mut po, mut pg, mut pn) = (gout_wy.ptr, gin.ptr, nw.ptr);
            run(
                ctx,
                m,
                "q38_gdn_wy_norm_gate",
                (48, (b as u32).div_ceil(4)),
                128,
                &mut kargs![po, pg, pn, sig, bc],
            )?;
        }

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short && crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gdn_wy_norm_gate"))) {
            let st_ref = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&st0_h))?;
            let gout_ref = zeros(ctx, b * 6_144 * 4)?;
            let (mut pq, mut pg, mut pa, mut pd, mut pn, mut pst, mut po) = (
                qkvc.ptr,
                gin.ptr,
                al.ptr,
                dt.ptr,
                nw.ptr,
                st_ref.ptr,
                gout_ref.ptr,
            );
            run_unfiltered(
                ctx,
                m,
                "q38_gdn_recurrent_step_seq_b",
                (48, 1),
                128,
                &mut kargs![pq, pg, pa, pd, pn, sig, bc, pst, po],
            )?;

            let mut wy_h = vec![0.0f32; b * 6_144];
            let mut ref_h = vec![0.0f32; b * 6_144];
            gout_wy.copy_to_host_f32(&mut wy_h)?;
            gout_ref.copy_to_host_f32(&mut ref_h)?;
            let mut max_diff = 0.0f32;
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in wy_h.iter().zip(&ref_h) {
                assert!(x.is_finite(), "non-finite WY output");
                max_diff = max_diff.max((x - y).abs());
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            assert!(
                max_diff < 2e-2 && cos > 0.99995,
                "GDN WY parity drift: max_diff={max_diff}, cos={cos}"
            );

            let mut st_wy_h = vec![0.0f32; 48 * 128 * 128];
            let mut st_ref_h = vec![0.0f32; 48 * 128 * 128];
            st_wy.copy_to_host_f32(&mut st_wy_h)?;
            st_ref.copy_to_host_f32(&mut st_ref_h)?;
            let mut st_diff = 0.0f32;
            for (&x, &y) in st_wy_h.iter().zip(&st_ref_h) {
                st_diff = st_diff.max((x - y).abs());
            }
            assert!(st_diff < 2e-2, "GDN WY state drift: max_diff={st_diff}");
        }
    }

    // 6. `q38_hc_down_inj_10k_fast` (`0-ULP` bitwise parity vs `q38_hc_down_inj_10k`!)
    let name = "q38_hc_down_inj_10k_fast";
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
        let dw = noise(ctx, rng, 320 * 320 * 16)?;
        let dsc = noise(ctx, rng, 320 * 160 * 4)?;
        let dbi = noise(ctx, rng, 320 * 160 * 4)?;
        let iw = noise(ctx, rng, 4 * 320 * 16)?;
        let isc = noise(ctx, rng, 4 * 160 * 4)?;
        let ibi = noise(ctx, rng, 4 * 160 * 4)?;
        let x = floats(ctx, rng, Q38_HC_D - s * 4)?;
        let low_fast = zeros(ctx, 320 * 4)?;
        let inj_fast = zeros(ctx, 4 * 4)?;
        let (mut pdw, mut pdsc, mut pdbi, mut piw, mut pisc, mut pibi, mut px, mut plo, mut pinj) = (
            dw.ptr,
            dsc.ptr,
            dbi.ptr,
            iw.ptr,
            isc.ptr,
            ibi.ptr,
            x.ptr,
            low_fast.ptr,
            inj_fast.ptr,
        );
        let mut has_inj = 1i32;
        run(
            ctx,
            m,
            name,
            (162, 1),
            320,
            &mut kargs![pdw, pdsc, pdbi, piw, pisc, pibi, px, plo, pinj, has_inj],
        )?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let low_ref = zeros(ctx, 320 * 4)?;
            let inj_ref = zeros(ctx, 4 * 4)?;
            let (mut plo_r, mut pinj_r) = (low_ref.ptr, inj_ref.ptr);
            run_unfiltered(
                ctx,
                m,
                "q38_hc_down_inj_10k",
                (81, 1),
                256,
                &mut kargs![pdw, pdsc, pdbi, piw, pisc, pibi, px, plo_r, pinj_r, has_inj],
            )?;
            let (mut lf, mut lr) = (vec![0.0f32; 320], vec![0.0f32; 320]);
            let (mut inf, mut inr) = (vec![0.0f32; 4], vec![0.0f32; 4]);
            low_fast.copy_to_host_f32(&mut lf)?;
            low_ref.copy_to_host_f32(&mut lr)?;
            inj_fast.copy_to_host_f32(&mut inf)?;
            inj_ref.copy_to_host_f32(&mut inr)?;
            for i in 0..crate::generated_spec::Q38_HC_LOW_SSOT {
                if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, lr[i].is_finite()) {
                    assert_eq!(lf[i].to_bits(), lr[i].to_bits(), "hc_down_fast 0-ULP mismatch at {i}");
                }
            }
            for i in 0..crate::generated_spec::Q38_HC_SSOT {
                if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, inr[i].is_finite()) {
                    assert_eq!(inf[i].to_bits(), inr[i].to_bits(), "hc_inj_fast 0-ULP mismatch at {i}");
                }
            }
        }
    }

    // 7. `q38_bf16_router_512_fast` (`0-ULP` bitwise parity vs `q38_bf16_router_512`!)
    let name = "q38_bf16_router_512_fast";
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
        let w = DeviceBuf::from_host_bytes(ctx, &0x3c003e00u32.to_le_bytes().repeat(512 * 1280))?;
        let x = floats(ctx, rng, Q38_D - s * 4)?;
        let out_fast = zeros(ctx, 512 * 4)?;
        let (mut pw, mut px, mut po) = (w.ptr, x.ptr, out_fast.ptr);
        run(ctx, m, name, (128, 1), 128, &mut kargs![pw, px, po])?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let out_ref = zeros(ctx, 512 * 4)?;
            let mut pr = out_ref.ptr;
            run_unfiltered(
                ctx,
                m,
                "q38_bf16_router_512",
                (64, 1),
                256,
                &mut kargs![pw, px, pr],
            )?;
            let (mut vf, mut vr) = (vec![0.0f32; 512], vec![0.0f32; 512]);
            out_fast.copy_to_host_f32(&mut vf)?;
            out_ref.copy_to_host_f32(&mut vr)?;
            for i in 0..crate::generated_spec::Q38_EXP_SSOT {
                assert_eq!(vf[i].to_bits(), vr[i].to_bits(), "router_fast 0-ULP mismatch at {i}");
            }
        }
    }

    // 8 & 9. `q38_moe_prefill_tc_z24_up_wide64` & `q38_moe_prefill_tc_z24_down_wide64`
    let t = 70usize; // > 64 exercises multi-64-tile loop + ragged tail!
    for name in [
        "q38_moe_prefill_tc_z24_up_wide64",
        "q38_moe_prefill_tc_z24_down_wide64",
    ] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let down = name.ends_with("down_wide64");
        let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
        let gpu = zeros(ctx, rec)?;
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(i as u64, 1) { 0 } else { t as i32 })
                .collect::<Vec<_>>(),
        )?;
        let pairs = ints(
            ctx,
            &(0..t).map(|i| ((i << 8) | 9) as i32).collect::<Vec<_>>(),
        )?;
        let x = zeros(ctx, t * if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 11 * 640 } else { 2560 } * 2)?;
        let wts = zeros(ctx, t * 11 * 4)?;
        let out = zeros(ctx, (t - s) * 11 * if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 2560 } else { 640 } * 4)?;
        let shared_rows = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 2560 } else { 1281 };
        let cols = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 640 } else { 2560 };
        let sw = zeros(ctx, shared_rows * cols / 2)?;
        let sc = zeros(ctx, shared_rows * cols / 32 * 2)?;
        let bi = zeros(ctx, shared_rows * cols / 32 * 2)?;
        let table = DeviceBuf::from_host_bytes(ctx, &gpu.ptr.to_le_bytes().repeat(512))?;
        let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
            (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
        let (mut psw, mut psc, mut pbi, mut px, mut po, mut pp, mut pw, mut n, mut py) = (
            sw.ptr,
            sc.ptr,
            bi.ptr,
            x.ptr,
            offsets.ptr,
            pairs.ptr,
            wts.ptr,
            t as i32,
            out.ptr,
        );
        let grid = (if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 80 } else { 20 }, 512 + (t as u32).div_ceil(64));
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
            run(
                ctx,
                m,
                name,
                grid,
                128,
                &mut kargs![a, zlo, zhi, bases, psw, psc, pbi, px, po, pp, pw, n, py],
            )?;
        } else {
            run(
                ctx,
                m,
                name,
                grid,
                128,
                &mut kargs![a, zlo, zhi, uw, ulo, uhi, bases, psw, psc, pbi, px, po, pp, n, pw, py],
            )?;
        }
    }

    // 10. `q38_moe_build_active_b8`
    let name = "q38_moe_build_active_b8";
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
        let b = 4usize;
        let sel_h: Vec<i32> = (0..(b * 10)).map(|i| ((i * 7) % 16) as i32).collect();
        let sel = ints(ctx, &sel_h)?;
        let eoff = zeros(ctx, 513 * 4)?;
        let epairs = zeros(ctx, b * 10 * 4)?;
        let eact = zeros(ctx, (b * 10 + 1 - s) * 4)?;
        let (mut ps, mut bc, mut po, mut pp, mut pa) =
            (sel.ptr, b as i32, eoff.ptr, epairs.ptr, eact.ptr);
        run(ctx, m, name, (1, 1), 512, &mut kargs![ps, bc, po, pp, pa])?;
    }

    // 11 & 12. `q38_moe_verify_grouped_z24_up81` & `q38_moe_verify_grouped_z24_down81`
    for name in [
        "q38_moe_verify_grouped_z24_up81",
        "q38_moe_verify_grouped_z24_down81",
    ] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let down = name.ends_with("down81");
        let b = 3usize;
        let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
        let gpu = zeros(ctx, rec)?;
        let table = DeviceBuf::from_host_bytes(ctx, &gpu.ptr.to_le_bytes().repeat(512))?;
        let sel_h: Vec<i32> = (0..(b * 10)).map(|i| (i % 5) as i32).collect();
        let sel = ints(ctx, &sel_h)?;
        let eoff = zeros(ctx, 513 * 4)?;
        let epairs = zeros(ctx, b * 10 * 4)?;
        let eact = zeros(ctx, (b * 10 + 1) * 4)?;
        {
            let (mut ps, mut bc, mut po, mut pp, mut pa) =
                (sel.ptr, b as i32, eoff.ptr, epairs.ptr, eact.ptr);
            run_unfiltered(
                ctx,
                m,
                "q38_moe_build_active_b8",
                (1, 1),
                512,
                &mut kargs![ps, bc, po, pp, pa],
            )?;
        }
        let shared_rows = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 2560 } else { 1281 };
        let cols = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 640 } else { 2560 };
        let sw = zeros(ctx, shared_rows * cols / 2)?;
        let sc = zeros(ctx, shared_rows * cols / 32 * 2)?;
        let bi = zeros(ctx, shared_rows * cols / 32 * 2)?;
        let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
            (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
        let (mut psw, mut psc, mut pbi, mut po, mut pp, mut pa, mut bc) =
            (sw.ptr, sc.ptr, bi.ptr, eoff.ptr, epairs.ptr, eact.ptr, b as i32);
        let grid_y = (b * 10 + 1) as u32;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
            let act11 = floats(ctx, rng, b * 11 * 640)?;
            let wts = floats(ctx, rng, b * 11)?;
            let dpart = zeros(ctx, (b * 11 * 2560 - s * 4) * 4)?;
            let (mut px, mut pw, mut py) = (act11.ptr, wts.ptr, dpart.ptr);
            run_unfiltered_smem(
                ctx,
                m,
                name,
                (40, grid_y),
                256,
                (b.min(8) * 20 * 9 * 16) as u32,
                &mut kargs![a, zlo, zhi, bases, psw, psc, pbi, px, po, pp, pa, pw, bc, py],
            )?;
        } else {
            let x = floats(ctx, rng, b * 2560)?;
            let wts = zeros(ctx, b * 11 * 4)?;
            let act11 = zeros(ctx, (b * 11 * 640 - s * 4) * 4)?;
            let (mut px, mut pw, mut py) = (x.ptr, wts.ptr, act11.ptr);
            run_unfiltered_smem(
                ctx,
                m,
                name,
                (80, grid_y),
                512,
                (b.min(4) * 80 * 9 * 16) as u32,
                &mut kargs![
                    a, zlo, zhi, uw, ulo, uhi, bases, psw, psc, pbi, px, po, pp, pa, bc, pw, py
                ],
            )?;
        }
    }

    // 13, 14 & 15. `q38_moe_build_tiles_wide` & `tile64` (`Block 128`)
    let t_tile = 180usize;
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_build_tiles_wide"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_tc_z24_up_tile64"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_tc_z24_down_tile64"))
    {
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(i as u64, 1) { 0 } else if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(i as u64, 2) { 150 } else { t_tile as i32 })
                .collect::<Vec<_>>(),
        )?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_build_tiles_wide")) {
            let max_tiles = 512 + (10 * t_tile).div_ceil(64);
            let tiles = zeros(ctx, (max_tiles * 4 - s) * 4)?;
            let (mut po, mut tt, mut mt, mut pt) =
                (offsets.ptr, 64i32, max_tiles as i32, tiles.ptr);
            run(
                ctx,
                m,
                "q38_moe_build_tiles_wide",
                (1, 1),
                512,
                &mut kargs![po, tt, mt, pt],
            )?;
        }

        for name in [
            "q38_moe_prefill_tc_z24_up_tile64",
            "q38_moe_prefill_tc_z24_down_tile64",
        ] {
            if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
                continue;
            }
            let max_tiles = 512 + (10 * t_tile).div_ceil(64);
            let tiles = zeros(ctx, max_tiles * 16)?;
            let (mut po, mut tt, mut mt, mut pt) =
                (offsets.ptr, 64i32, max_tiles as i32, tiles.ptr);
            run_unfiltered(
                ctx,
                m,
                "q38_moe_build_tiles_wide",
                (1, 1),
                512,
                &mut kargs![po, tt, mt, pt],
            )?;

            let down = name.contains("_down_");
            let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
            let gpu = zeros(ctx, rec)?;
            let pairs = ints(
                ctx,
                &(0..t_tile).map(|i| ((i << 8) | 9) as i32).collect::<Vec<_>>(),
            )?;
            let x = zeros(ctx, t_tile * if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 10 * 640 } else { 2560 } * 2)?;
            let wts = zeros(ctx, t_tile * 11 * 4)?;
            let out = zeros(ctx, (t_tile - s) * 10 * if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 1280 * 2 } else { 640 * 2 })?;
            let table = DeviceBuf::from_host_bytes(ctx, &gpu.ptr.to_le_bytes().repeat(512))?;
            let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
                (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
            let (mut px, mut pp, mut pw, mut py) = (x.ptr, pairs.ptr, wts.ptr, out.ptr);
            let grid = (if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 40 } else { 20 }, max_tiles as u32);
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
                let mut col_blk_off = 0i32;
                let mut out_stride = 1280i32;
                run(
                    ctx,
                    m,
                    name,
                    grid,
                    128,
                    &mut kargs![
                        a, zlo, zhi, bases, px, pt, pp, pw, col_blk_off, out_stride, py
                    ],
                )?;
            } else {
                run(
                    ctx,
                    m,
                    name,
                    grid,
                    128,
                    &mut kargs![a, zlo, zhi, uw, ulo, uhi, bases, px, pt, pp, py],
                )?;
            }
        }
    }

    // 14b & 14c. `q38_moe_sh_swiglu_pack` & `q38_moe_combine10_sh_batch`
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_sh_swiglu_pack")) {
        let tokens = 19usize;
        let sh_gu = floats(ctx, rng, tokens * 1281)?;
        let sh_act = zeros(ctx, (tokens * 320 - s) * 4)?;
        let wts = zeros(ctx, tokens * 11 * 4)?;
        let (mut pgu, mut nt, mut pact, mut pw) =
            (sh_gu.ptr, tokens as i32, sh_act.ptr, wts.ptr);
        run(
            ctx,
            m,
            "q38_moe_sh_swiglu_pack",
            (((tokens * 320) as u32).div_ceil(256), 1),
            256,
            &mut kargs![pgu, nt, pact, pw],
        )?;
    }
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_combine10_sh_batch")) {
        let tokens = 7usize;
        let dp10 = DeviceBuf::from_host_bytes(
            ctx,
            &0x3400_3200u32.to_le_bytes().repeat(tokens * 10 * 640),
        )?;
        let wts = floats(ctx, rng, tokens * 11)?;
        let out = floats(ctx, rng, tokens * 2560 - s * 4)?;
        let (mut pdp, mut pw, mut po) = (dp10.ptr, wts.ptr, out.ptr);
        let mut col4_off = 320i32;
        let mut part_cols4 = 320i32;
        run(
            ctx,
            m,
            "q38_moe_combine10_sh_batch",
            (2, tokens as u32),
            256,
            &mut kargs![pdp, pw, po, col4_off, part_cols4],
        )?;
    }

    // 15 & 15b. `q38_prefill_packed_gemm_128` & `q38_prefill_packed_gemm_64x128` (`0-ULP` parity vs `q38_prefill_packed_gemm`!)
    for name in [
        "q38_prefill_packed_gemm_128",
        "q38_prefill_packed_gemm_64x128",
    ] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let is_64 = name.ends_with("64x128");
        let tokens = 140usize;
        let rows = 160usize;
        let depth = 96usize;
        let x_f16 = DeviceBuf::from_host_bytes(
            ctx,
            &0x3400_3200u32.to_le_bytes().repeat(tokens * depth / 2),
        )?;
        let w_f16 = DeviceBuf::from_host_bytes(
            ctx,
            &0x3100_3500u32.to_le_bytes().repeat(rows * depth / 2),
        )?;
        let y_out = zeros(ctx, (tokens * rows - s * 4) * 4)?;
        let (mut px, mut pw, mut py, mut pinj) = (x_f16.ptr, w_f16.ptr, y_out.ptr, 0u64);
        let (mut nt, mut nr, mut nc, mut st, mut post) =
            (tokens as i32, rows as i32, depth as i32, rows as i32, 1i32);
        let m_tile = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 64 } else { 128 };
        let blk = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 256 } else { 512 };
        let smem = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 0 } else { 49_152 };
        run_smem(
            ctx,
            m,
            name,
            ((rows as u32).div_ceil(128), (tokens as u32).div_ceil(m_tile)),
            blk,
            smem,
            &mut kargs![px, pw, py, pinj, nt, nr, nc, st, post],
        )?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let y_ref = zeros(ctx, tokens * rows * 4)?;
            let mut pyr = y_ref.ptr;
            run_unfiltered(
                ctx,
                m,
                "q38_prefill_packed_gemm",
                ((rows as u32).div_ceil(64), (tokens as u32).div_ceil(64)),
                128,
                &mut kargs![px, pw, pyr, nt, nr, nc, st, post],
            )?;
            let mut got = vec![0.0f32; tokens * rows];
            let mut exp = vec![0.0f32; tokens * rows];
            y_out.copy_to_host_f32(&mut got)?;
            y_ref.copy_to_host_f32(&mut exp)?;
            for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((got.len() * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "{name} 0-ULP mismatch at {i}"
                );
            }
        }
    }

    // 16b. `q38_gr_up_mix_packed64`
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_gr_up_mix_packed64")) {
        let tokens = 70usize;
        let low_f16 = DeviceBuf::from_host_bytes(
            ctx,
            &0x3400_3200u32.to_le_bytes().repeat(tokens * 160),
        )?;
        let up_f16 = DeviceBuf::from_host_bytes(
            ctx,
            &0x3100_3500u32.to_le_bytes().repeat(10_240 * 160),
        )?;
        let nhc_f16 = DeviceBuf::from_host_bytes(
            ctx,
            &0x3600_3400u32.to_le_bytes().repeat(tokens * 5120),
        )?;
        let mixed_f32 = zeros(ctx, tokens * 2560 * 4)?;
        let packed_mixed = zeros(ctx, (tokens * 1280 - s) * 4)?;
        let (mut pl, mut pu, mut pnh, mut pm, mut ppm, mut nt) = (
            low_f16.ptr,
            up_f16.ptr,
            nhc_f16.ptr,
            mixed_f32.ptr,
            packed_mixed.ptr,
            tokens as i32,
        );
        let (mut pmi8, mut pmsc, mut pmst) = (0u64, 0u64, 0i32);
        run(
            ctx,
            m,
            "q38_gr_up_mix_packed64",
            (20, (tokens as u32).div_ceil(64)),
            256,
            &mut kargs![pl, pu, pnh, pm, ppm, pmi8, pmsc, pmst, nt],
        )?;
    }

    // 16. `q38_gr_up_mix_tc_wide64` (`0-ULP` parity vs `q38_gr_up_mix_tc`!)
    let name = "q38_gr_up_mix_tc_wide64";
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
        let tokens = 70usize;
        let w = noise(ctx, rng, 10_240 * 320 / 2)?;
        let sc = DeviceBuf::from_host_bytes(
            ctx,
            &0x3C00_3C00u32.to_le_bytes().repeat(10_240 * 10 / 2),
        )?;
        let bi = DeviceBuf::from_host_bytes(
            ctx,
            &0xBC00_BC00u32.to_le_bytes().repeat(10_240 * 10 / 2),
        )?;
        let low = floats(ctx, rng, tokens * 320)?;
        let hc = floats(ctx, rng, tokens * 10_240)?;
        let rs = floats(ctx, rng, tokens * 4)?;
        let gam = floats(ctx, rng, 10_240)?;
        let out = zeros(ctx, (tokens * 2560 - s * 4) * 4)?;
        let (mut pw, mut psc, mut pbi, mut pl, mut ph, mut prs, mut pg, mut py, mut nt) = (
            w.ptr,
            sc.ptr,
            bi.ptr,
            low.ptr,
            hc.ptr,
            rs.ptr,
            gam.ptr,
            out.ptr,
            tokens as i32,
        );
        run(
            ctx,
            m,
            name,
            (320, (tokens as u32).div_ceil(64)),
            128,
            &mut kargs![pw, psc, pbi, pl, ph, prs, pg, py, nt],
        )?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let ref_out = zeros(ctx, tokens * 2560 * 4)?;
            let mut pyr = ref_out.ptr;
            run_unfiltered(
                ctx,
                m,
                "q38_gr_up_mix_tc",
                (320, (tokens as u32).div_ceil(16)),
                128,
                &mut kargs![pw, psc, pbi, pl, ph, prs, pg, pyr, nt],
            )?;
            let mut got = vec![0.0f32; tokens * 2560];
            let mut exp = vec![0.0f32; tokens * 2560];
            out.copy_to_host_f32(&mut got)?;
            ref_out.copy_to_host_f32(&mut exp)?;
            for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((got.len() * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "gr_up_mix_tc_wide64 0-ULP mismatch at {i}"
                );
            }
        }
    }

    // 17 & 18. `q38_ple_prep_wide` & `q38_ple_conv_wide` (`0-ULP` parity vs `q38_ple_inject_seq_b`!)
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_ple_prep_wide")) || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_ple_conv_wide")) {
        let b = 12usize;
        let hc_init = floats(ctx, rng, b * 10_240)?;
        let kv_b = floats(ctx, rng, b * 12_800)?;
        let nk = floats(ctx, rng, 10_240)?;
        let nq = floats(ctx, rng, 10_240)?;
        let nc = floats(ctx, rng, 10_240)?;
        let cw = floats(ctx, rng, 4 * 10_240)?;
        let h9_init = floats(ctx, rng, 9 * 10_240)?;
        let pos_p = ints(ctx, &[17])?;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_ple_prep_wide")) {
            let gv = zeros(ctx, b * 10_240 * 4)?;
            let gvn = zeros(ctx, (b * 10_240 - s * 4) * 4)?;
            let (mut ph, mut pkv, mut pnk, mut pnq, mut pnc, mut pgv, mut pgvn) = (
                hc_init.ptr,
                kv_b.ptr,
                nk.ptr,
                nq.ptr,
                nc.ptr,
                gv.ptr,
                gvn.ptr,
            );
            run(
                ctx,
                m,
                "q38_ple_prep_wide",
                (4, b as u32),
                256,
                &mut kargs![ph, pkv, pnk, pnq, pnc, pgv, pgvn],
            )?;
        }

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_ple_conv_wide")) {
            let mut h_hc = vec![0.0f32; b * 10_240];
            hc_init.copy_to_host_f32(&mut h_hc)?;
            let hc_wide = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_hc[..b * 10_240 - s]))?;
            let gv = zeros(ctx, b * 10_240 * 4)?;
            let gvn = zeros(ctx, b * 10_240 * 4)?;
            let next_h9 = zeros(ctx, 9 * 10_240 * 4)?;
            {
                let (mut ph, mut pkv, mut pnk, mut pnq, mut pnc, mut pgv, mut pgvn) = (
                    hc_init.ptr,
                    kv_b.ptr,
                    nk.ptr,
                    nq.ptr,
                    nc.ptr,
                    gv.ptr,
                    gvn.ptr,
                );
                run_unfiltered(
                    ctx,
                    m,
                    "q38_ple_prep_wide",
                    (4, b as u32),
                    256,
                    &mut kargs![ph, pkv, pnk, pnq, pnc, pgv, pgvn],
                )?;
            }
            let (mut phw, mut pgv, mut pgvn, mut pcw, mut ph9, mut pnh9, mut ppos, mut bc) = (
                hc_wide.ptr,
                gv.ptr,
                gvn.ptr,
                cw.ptr,
                h9_init.ptr,
                next_h9.ptr,
                pos_p.ptr,
                b as i32,
            );
            run(
                ctx,
                m,
                "q38_ple_conv_wide",
                (40, (b as u32).div_ceil(8)),
                256,
                &mut kargs![phw, pgv, pgvn, pcw, ph9, pnh9, ppos, bc],
            )?;

            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let hc_ref = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_hc))?;
                let mut h_h9 = vec![0.0f32; 9 * 10_240];
                h9_init.copy_to_host_f32(&mut h_h9)?;
                let h9_ref = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_h9))?;
                let (mut phr, mut pkv, mut pnk, mut pnq, mut pnc, mut pcw2, mut ph9r) = (
                    hc_ref.ptr,
                    kv_b.ptr,
                    nk.ptr,
                    nq.ptr,
                    nc.ptr,
                    cw.ptr,
                    h9_ref.ptr,
                );
                run_unfiltered(
                    ctx,
                    m,
                    "q38_ple_inject_seq_b",
                    (4, 1),
                    256,
                    &mut kargs![phr, pkv, pnk, pnq, pnc, pcw2, ph9r, ppos, bc],
                )?;

                let mut got_hc = vec![0.0f32; b * 10_240];
                let mut exp_hc = vec![0.0f32; b * 10_240];
                hc_wide.copy_to_host_f32(&mut got_hc)?;
                hc_ref.copy_to_host_f32(&mut exp_hc)?;
                for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((got_hc.len() * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                    let diff = (got_hc[i] - exp_hc[i]).abs();
                    assert!(
                        diff < 1e-6,
                        "ple_conv_wide hc mismatch (diff={diff}) at {i}: {} vs {}",
                        got_hc[i],
                        exp_hc[i]
                    );
                }

                let mut got_h9 = vec![0.0f32; 9 * 10_240];
                let mut exp_h9 = vec![0.0f32; 9 * 10_240];
                next_h9.copy_to_host_f32(&mut got_h9)?;
                h9_ref.copy_to_host_f32(&mut exp_h9)?;
                for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((got_h9.len() * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                    assert_eq!(
                        got_h9[i].to_bits(),
                        exp_h9[i].to_bits(),
                        "ple_conv_wide hist9 0-ULP mismatch at {i}"
                    );
                }
            }
        }
    }

    // 19. `q38_q4_gemv_2560_r2` (`0-ULP` parity vs `q38_q4_gemv_2560`!)
    let name = "q38_q4_gemv_2560_r2";
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
        let rows = 53usize; // non-multiple of 16 tests ragged tail guard too!
        let w = noise(ctx, rng, rows * 1280)?;
        let sc = DeviceBuf::from_host_bytes(
            ctx,
            &0x3C00_3A00u32.to_le_bytes().repeat(rows * 40),
        )?;
        let bi = DeviceBuf::from_host_bytes(
            ctx,
            &0xB800_3800u32.to_le_bytes().repeat(rows * 40),
        )?;
        let x = floats(ctx, rng, 2560)?;
        let y = zeros(ctx, (rows - s) * 4)?;
        let (mut pw, mut psc, mut pbi, mut px, mut py, mut nr, mut mode) =
            (w.ptr, sc.ptr, bi.ptr, x.ptr, y.ptr, rows as i32, 1i32);
        run(
            ctx,
            m,
            name,
            ((rows as u32).div_ceil(16), 1),
            256,
            &mut kargs![pw, psc, pbi, px, py, nr, mode],
        )?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let y_ref = zeros(ctx, rows * 4)?;
            let mut pyr = y_ref.ptr;
            run_unfiltered(
                ctx,
                m,
                "q38_q4_gemv_2560",
                ((rows as u32).div_ceil(8), 1),
                256,
                &mut kargs![pw, psc, pbi, px, pyr, nr, mode],
            )?;
            let mut got = vec![0.0f32; rows];
            let mut exp = vec![0.0f32; rows];
            y.copy_to_host_f32(&mut got)?;
            y_ref.copy_to_host_f32(&mut exp)?;
            for i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((rows * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "q4_gemv_2560_r2 0-ULP mismatch at {i}"
                );
            }
        }
    }

    // 20 & 21. `q38_gr_norm_pack_batch` & `q38_gr_write_norm_pack_batch`
    for name in ["q38_gr_norm_pack_batch", "q38_gr_write_norm_pack_batch"] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let is_write = name.contains("_write_");
        let tokens = 3usize;
        let hc = floats(ctx, rng, tokens * 10240)?;
        let br = floats(ctx, rng, tokens * 2560)?;
        let inj = floats(ctx, rng, tokens * 4)?;
        let rs = zeros(ctx, tokens * 4 * 4)?;
        let gam = floats(ctx, rng, 10240)?;
        let pk = zeros(ctx, (tokens * 5120 - s * 4) * 4)?;
        let (mut phc, mut pbr, mut pinj, mut prs, mut pgam, mut ppk) =
            (hc.ptr, br.ptr, inj.ptr, rs.ptr, gam.ptr, pk.ptr);
        let (mut pi8, mut psc, mut pst) = (0u64, 0u64, 0i32);
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_write) {
            run(
                ctx,
                m,
                name,
                (4, tokens as u32),
                320,
                &mut kargs![phc, pbr, pinj, prs, pgam, ppk, pi8, psc, pst],
            )?;
        } else {
            run(
                ctx,
                m,
                name,
                (4, tokens as u32),
                320,
                &mut kargs![phc, prs, pgam, ppk, pi8, psc, pst],
            )?;
        }
    }

    // 22..27. Wave 8..12 Group-64 Symmetric `INT8` Tensor Core Dense & `16-warp_n` `112`-Token Z24 MoE
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_prefill_quant_i8")) {
        let groups64 = 35usize;
        let x_f32 = floats(ctx, rng, groups64 * 64)?;
        let out_i8 = zeros(ctx, groups64 * 64)?;
        let out_sc = zeros(ctx, (groups64 - s) * 4)?;
        let (mut pxf, mut pxh, mut g, mut kg, mut st_sc, mut pi8, mut psc) = (
            x_f32.ptr,
            0u64,
            groups64 as i32,
            1i32,
            groups64 as i32,
            out_i8.ptr,
            out_sc.ptr,
        );
        run(
            ctx,
            m,
            "q38_prefill_quant_i8",
            ((groups64 as u32).div_ceil(16), 1),
            256,
            &mut kargs![pxf, pxh, g, kg, st_sc, pi8, psc],
        )?;
    }
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_prefill_unpack_w_i8")) {
        let groups64 = 34usize;
        let w = zeros(ctx, groups64 * 2 * 16)?;
        let sc = DeviceBuf::from_host_bytes(ctx, &0x3C00_3C00u32.to_le_bytes().repeat(groups64))?;
        let bi = DeviceBuf::from_host_bytes(ctx, &0xBC00_3800u32.to_le_bytes().repeat(groups64))?;
        let wi8 = zeros(ctx, groups64 * 64)?;
        let wsc = zeros(ctx, (groups64 - s) * 4)?;
        let (mut pw, mut psc, mut pbi, mut g, mut kg, mut st_sc, mut pwi8, mut pwsc) = (
            w.ptr,
            sc.ptr,
            bi.ptr,
            groups64 as i32,
            1i32,
            groups64 as i32,
            wi8.ptr,
            wsc.ptr,
        );
        run(
            ctx,
            m,
            "q38_prefill_unpack_w_i8",
            ((groups64 as u32).div_ceil(16), 1),
            256,
            &mut kargs![pw, psc, pbi, g, kg, st_sc, pwi8, pwsc],
        )?;
    }
    for name in ["q38_prefill_i8_gemm_128", "q38_prefill_i8_gemm_64x128"] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let is_64 = name.ends_with("64x128");
        let tokens = 140usize;
        let rows = 160usize;
        let depth = 192usize;
        let g64 = depth / 64;
        let xi8 = DeviceBuf::from_host_bytes(ctx, &0x0201_FEFFu32.to_le_bytes().repeat(tokens * depth / 4))?;
        let xsc = floats(ctx, rng, tokens * g64)?;
        let wi8 = DeviceBuf::from_host_bytes(ctx, &0x0503_0107u32.to_le_bytes().repeat(rows * depth / 4))?;
        let wsc = floats(ctx, rng, rows * g64)?;
        let y_out = zeros(ctx, (tokens * rows - s * 4) * 4)?;
        let (mut pxi8, mut pxsc, mut pwi8, mut pwsc, mut py) =
            (xi8.ptr, xsc.ptr, wi8.ptr, wsc.ptr, y_out.ptr);
        let mut zero_inj = 0u64;
        let (mut nt, mut nr, mut nc, mut st, mut post, mut xst, mut wst) = (
            tokens as i32,
            rows as i32,
            depth as i32,
            rows as i32,
            0i32,
            tokens as i32,
            rows as i32,
        );
        let m_tile = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 64 } else { 128 };
        let blk = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 256 } else { 512 };
        let smem = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 0 } else { 52_224 };
        run_smem(
            ctx,
            m,
            name,
            ((rows as u32).div_ceil(128), (tokens as u32).div_ceil(m_tile)),
            blk,
            smem,
            &mut kargs![pxi8, pxsc, pwi8, pwsc, py, zero_inj, nt, nr, nc, st, post, xst, wst],
        )?;
    }
    for name in [
        "q38_moe_prefill_i8_z24_up_tile96",
        "q38_moe_prefill_i8_z24_down_tile96",
    ] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let t_tile = 180usize;
        let max_tiles = 512 + (10 * t_tile).div_ceil(112);
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(i as u64, 1) { 0 } else if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(i as u64, 2) { 150 } else { t_tile as i32 })
                .collect::<Vec<_>>(),
        )?;
        let tiles = zeros(ctx, max_tiles * 16)?;
        let (mut po, mut tt, mut mt, mut pt) =
            (offsets.ptr, 112i32, max_tiles as i32, tiles.ptr);
        run_unfiltered(
            ctx,
            m,
            "q38_moe_build_tiles_wide",
            (1, 1),
            512,
            &mut kargs![po, tt, mt, pt],
        )?;

        let down = name.contains("_down_");
        let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
        let gpu = zeros(ctx, rec)?;
        let table = DeviceBuf::from_host_bytes(ctx, &gpu.ptr.to_le_bytes().repeat(512))?;
        let pairs = ints(
            ctx,
            &(0..t_tile).map(|i| ((i << 8) | 9) as i32).collect::<Vec<_>>(),
        )?;
        let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
            (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
        let mut pp = pairs.ptr;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
            let xi8 = zeros(ctx, t_tile * 10 * 640)?;
            let xsc = zeros(ctx, t_tile * 10 * 10 * 4)?;
            let wts = floats(ctx, rng, t_tile * 11)?;
            let out = zeros(ctx, (t_tile - s) * 10 * 1280 * 2)?;
            let (mut pxi8, mut pxsc, mut pw, mut py) = (xi8.ptr, xsc.ptr, wts.ptr, out.ptr);
            let mut col_blk128_off = 0i32;
            let mut out_stride = 1280i32;
            run(
                ctx,
                m,
                name,
                (10, max_tiles as u32),
                512,
                &mut kargs![
                    a,
                    zlo,
                    zhi,
                    bases,
                    pxi8,
                    pxsc,
                    pt,
                    pp,
                    pw,
                    col_blk128_off,
                    out_stride,
                    py
                ],
            )?;
        } else {
            let xi8 = zeros(ctx, t_tile * 2560)?;
            let xsc = zeros(ctx, t_tile * 40 * 4)?;
            let yi8 = zeros(ctx, t_tile * 10 * 640)?;
            let ysc = zeros(ctx, ((t_tile - s) * 10 * 10) * 4)?;
            let (mut pxi8, mut pxsc, mut pyi8, mut pysc) = (xi8.ptr, xsc.ptr, yi8.ptr, ysc.ptr);
            let mut x_sc_st = t_tile as i32;
            run_smem(
                ctx,
                m,
                name,
                (5, max_tiles as u32),
                512,
                50_944,
                &mut kargs![
                    a, zlo, zhi, uw, ulo, uhi, bases, pxi8, pxsc, x_sc_st, pt, pp, pyi8, pysc
                ],
            )?;
        }
    }

    // 25–27. Track 1 (#314): `q38_moe_build_items_wide` & `q38_moe_prefill_tc_z24_{up,down}_items`
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_build_items_wide"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_tc_z24_up_items"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_tc_z24_down_items"))
    {
        // Use `rows = 1650` (`rows * 10 >= 512 * 32` -> `R_tc = 32`!) with skewed hot expert `0` (`29` rows -> 2 sub-tiles `16 + 13`!)
        let rows_it = 1650usize;
        let r_tc = 32usize;
        let hot_pairs = 29i32;
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(i as u64, 1) { 0 } else { hot_pairs })
                .collect::<Vec<_>>(),
        )?;
        // Exact active items: `ceil(1650 / 32) = 52` shared items + `1` (`29 <= 32`) routed item = `53` items!
        let exact_items = rows_it.div_ceil(r_tc) + 1;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_build_items_wide")) {
            let items = zeros(ctx, (exact_items - s) * 16)?;
            let item_cnt = zeros(ctx, 4)?;
            let (mut po, mut nr, mut mi, mut pi, mut pc) = (
                offsets.ptr,
                rows_it as i32,
                exact_items as i32,
                items.ptr,
                item_cnt.ptr,
            );
            run(
                ctx,
                m,
                "q38_moe_build_items_wide",
                (1, 1),
                512,
                &mut kargs![po, nr, mi, pi, pc],
            )?;
        }

        for name in [
            "q38_moe_prefill_tc_z24_up_items",
            "q38_moe_prefill_tc_z24_down_items",
        ] {
            if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
                continue;
            }
            let down = name.contains("_down_");
            let max_items = 512 + (10 * rows_it).div_ceil(r_tc) + rows_it.div_ceil(r_tc);
            let items = zeros(ctx, exact_items * 16)?;
            let item_cnt = zeros(ctx, 4)?;
            let (mut po, mut nr, mut mi, mut pi, mut pc) = (
                offsets.ptr,
                rows_it as i32,
                exact_items as i32,
                items.ptr,
                item_cnt.ptr,
            );
            run_unfiltered(
                ctx,
                m,
                "q38_moe_build_items_wide",
                (1, 1),
                512,
                &mut kargs![po, nr, mi, pi, pc],
            )?;

            let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
            let gpu_w = noise(ctx, rng, rec)?;
            let table = DeviceBuf::from_host_bytes(ctx, &gpu_w.ptr.to_le_bytes().repeat(512))?;
            let pairs = ints(
                ctx,
                &(0..hot_pairs as usize)
                    .map(|i| (((rows_it - hot_pairs as usize + i) << 8) | 9) as i32)
                    .collect::<Vec<_>>(),
            )?;
            let sh_rows = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { Q38_D } else { 2 * Q38_MOE_FF + 1 };
            let sh_cols = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { Q38_MOE_FF } else { Q38_D };
            let sh_w = noise(ctx, rng, sh_rows * (sh_cols / 32) * 16)?;
            let sh_sc = DeviceBuf::from_host_bytes(
                ctx,
                &0x3A00_3A00u32
                    .to_le_bytes()
                    .repeat(sh_rows * (sh_cols / 64)),
            )?;
            let sh_bi = DeviceBuf::from_host_bytes(
                ctx,
                &0x3800_B800u32
                    .to_le_bytes()
                    .repeat(sh_rows * (sh_cols / 64)),
            )?;
            let x_fp16 = DeviceBuf::from_host_bytes(
                ctx,
                &0x3800_3600u32
                    .to_le_bytes()
                    .repeat(rows_it * if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 11 * (Q38_MOE_FF / 2) } else { Q38_D / 2 }),
            )?;
            let wts = floats(ctx, rng, rows_it * 11)?;
            let out_cols = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { Q38_D } else { Q38_MOE_FF };
            let out = zeros(ctx, (rows_it * 11 * out_cols - s * out_cols) * 4)?;
            let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
                (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0x7672_7672u32);
            let (mut psw, mut pss, mut psb, mut px, mut pp, mut pw, mut py) = (
                sh_w.ptr,
                sh_sc.ptr,
                sh_bi.ptr,
                x_fp16.ptr,
                pairs.ptr,
                wts.ptr,
                out.ptr,
            );
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
                run(
                    ctx,
                    m,
                    name,
                    (80, max_items as u32),
                    128,
                    &mut kargs![a, zlo, zhi, bases, psw, pss, psb, px, pi, pc, pp, pw, py],
                )?;
            } else {
                run(
                    ctx,
                    m,
                    name,
                    (20, max_items as u32),
                    128,
                    &mut kargs![
                        a, zlo, zhi, uw, ulo, uhi, bases, psw, pss, psb, px, pi, pc, pp, pw, py
                    ],
                )?;
            }
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let mut wts_host = vec![0.0f32; rows_it * 11];
                wts.copy_to_host_f32(&mut wts_host)?;
                let wts_ref = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&wts_host))?;
                let out_ref = zeros(ctx, rows_it * 11 * out_cols * 4)?;
                let (mut pw_r, mut py_r) = (wts_ref.ptr, out_ref.ptr);
                if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
                    run_unfiltered(
                        ctx,
                        m,
                        "q38_moe_prefill_tc_z24_down",
                        (80, 512 + (rows_it as u32).div_ceil(16)),
                        128,
                        &mut kargs![a, zlo, zhi, bases, psw, pss, psb, px, po, pp, pw_r, nr, py_r],
                    )?;
                } else {
                    run_unfiltered(
                        ctx,
                        m,
                        "q38_moe_prefill_tc_z24_up",
                        (20, 512 + (rows_it as u32).div_ceil(16)),
                        128,
                        &mut kargs![
                            a, zlo, zhi, uw, ulo, uhi, bases, psw, pss, psb, px, po, pp, nr, pw_r,
                            py_r
                        ],
                    )?;
                }
                let mut got = vec![0.0f32; rows_it * 11 * out_cols];
                let mut exp = vec![0.0f32; rows_it * 11 * out_cols];
                out.copy_to_host_f32(&mut got)?;
                out_ref.copy_to_host_f32(&mut exp)?;
                for idx in (rows_it - 3) * 11 * out_cols..rows_it * 11 * out_cols {
                    assert_eq!(
                        got[idx].to_bits(),
                        exp[idx].to_bits(),
                        "{name} 0-ULP mismatch at {idx}: {} vs {}",
                        got[idx],
                        exp[idx]
                    );
                }
            }
        }
    }

    // 28–31. Track 2 (#314): `q38_moe_build_spilled_plan_wide`, `q38_moe_stage_spilled_experts`,
    // and `q38_moe_prefill_tc_z24_{up,down}_spilled`
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_build_spilled_plan_wide"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_stage_spilled_experts"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_tc_z24_up_spilled"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_tc_z24_down_spilled"))
    {
        let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
        let hot_buf = noise(ctx, rng, 3 * rec)?;
        let cold_buf = PinnedHostBuf::alloc_zeroed(ctx, 3 * rec)?;
        let mut ptr_bytes = Vec::with_capacity(3 * 512 * 8);
        for p in 0..3usize {
            let h_addr = hot_buf.ptr + (p * rec) as u64;
            let c_addr = cold_buf.dev_ptr + (p * rec) as u64;
            for ex in 0..crate::generated_spec::Q38_EXP_SSOT {
                let addr = if ex == 0 { h_addr } else { c_addr };
                ptr_bytes.extend_from_slice(&addr.to_le_bytes());
            }
        }
        let src_table = DeviceBuf::from_host_bytes(ctx, &ptr_bytes)?;
        // Expert 0 (hot): 20 rows; Expert 1 (cold > 64 -> staged!): 70 rows; Expert 2 & 3 (cold <= 64 -> 2 spilled items!): 45 + 19 rows = 154 total!
        let total_p = 154usize;
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| match i {
                    0 => 0,
                    1 => 20,
                    2 => 90,
                    3 => 135,
                    _ => total_p as i32,
                })
                .collect::<Vec<_>>(),
        )?;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_build_spilled_plan_wide")) {
            let max_res = 6usize;
            let exact_sp = 2usize; // Expert 2 (`45`) + Expert 3 (`19`) = 2 spilled items!
            let res_tiles = zeros(ctx, max_res * 16)?;
            let sp_items = zeros(ctx, (exact_sp - s) * 16)?;
            let ovr = zeros(ctx, 3 * 512 * 8)?;
            let stg_list = zeros(ctx, 4 * 4)?;
            let counts3 = zeros(ctx, 3 * 4)?;
            let (mut po, mut psr, mut hlo, mut hhi) = (
                offsets.ptr,
                src_table.ptr,
                hot_buf.ptr,
                hot_buf.ptr + hot_buf.byte_len as u64,
            );
            let (mut mr, mut msp, mut mstg, mut sbase) =
                (max_res as i32, exact_sp as i32, 1i32, 0x1000_0000u64);
            let (mut povr, mut prt, mut pspi, mut pstg, mut pcnt) = (
                ovr.ptr,
                res_tiles.ptr,
                sp_items.ptr,
                stg_list.ptr,
                counts3.ptr,
            );
            run(
                ctx,
                m,
                "q38_moe_build_spilled_plan_wide",
                (1, 1),
                512,
                &mut kargs![
                    po, psr, hlo, hhi, mr, msp, mstg, sbase, povr, prt, pspi, pstg, pcnt
                ],
            )?;
        }

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_stage_spilled_experts")) {
            let stg_list = ints(ctx, &[1, 2])?;
            let counts3 = ints(ctx, &[0, 0, 2])?;
            let stage_vram = zeros(ctx, 2 * 3 * rec - s * 16)?;
            let (mut psr, mut z0) = (src_table.ptr, 0u64);
            let (mut psl, mut pcnt, mut pdst) = (stg_list.ptr, counts3.ptr, stage_vram.ptr);
            run(
                ctx,
                m,
                "q38_moe_stage_spilled_experts",
                (713, 3),
                256,
                &mut kargs![psr, z0, z0, z0, z0, z0, z0, z0, z0, z0, psl, pcnt, pdst],
            )?;
        }

        for name in [
            "q38_moe_prefill_tc_z24_up_spilled",
            "q38_moe_prefill_tc_z24_down_spilled",
        ] {
            if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
                continue;
            }
            let down = name.contains("_down_");
            let sp_rows = 51usize;
            // Use `hot_buf` values inside `src_table` so weights are non-zero random Z24 records!
            let table_nz = DeviceBuf::from_host_bytes(ctx, &hot_buf.ptr.to_le_bytes().repeat(1536))?;
            let sp_items = ints(ctx, &[2, 0, sp_rows as i32, 1])?;
            let counts3 = ints(ctx, &[0, 1, 0])?;
            let pairs = ints(
                ctx,
                &(0..sp_rows).map(|i| ((i << 8) | 9) as i32).collect::<Vec<_>>(),
            )?;
            let x_fp16 = DeviceBuf::from_host_bytes(
                ctx,
                &0x3900_3500u32
                    .to_le_bytes()
                    .repeat(sp_rows * if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 10 * 320 } else { 1280 }),
            )?;
            let wts = floats(ctx, rng, sp_rows * 11)?;
            let out_cols = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) { 1280usize } else { 640usize };
            let out = zeros(ctx, (sp_rows - s) * 10 * out_cols * 2)?;
            let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) = (
                table_nz.ptr,
                0u64,
                0u64,
                table_nz.ptr,
                0u64,
                0u64,
                0x7672_7672u32,
            );
            let (mut px, mut pspi, mut pcnt, mut pp, mut pw, mut py) = (
                x_fp16.ptr,
                sp_items.ptr,
                counts3.ptr,
                pairs.ptr,
                wts.ptr,
                out.ptr,
            );
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
                let mut col_blk_off = 0i32;
                let mut out_stride = 1280i32;
                run(
                    ctx,
                    m,
                    name,
                    (40, 4),
                    128,
                    &mut kargs![
                        a,
                        zlo,
                        zhi,
                        bases,
                        px,
                        pspi,
                        pcnt,
                        pp,
                        pw,
                        col_blk_off,
                        out_stride,
                        py
                    ],
                )?;
            } else {
                run(
                    ctx,
                    m,
                    name,
                    (20, 4),
                    128,
                    &mut kargs![a, zlo, zhi, uw, ulo, uhi, bases, px, pspi, pcnt, pp, py],
                )?;
            }

            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let tiles_ref = ints(ctx, &[2, 0, sp_rows as i32, 0])?;
                let out_ref = zeros(ctx, sp_rows * 10 * out_cols * 2)?;
                let (mut ptr_r, mut py_r) = (tiles_ref.ptr, out_ref.ptr);
                if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, down) {
                    let mut col_blk_off = 0i32;
                    let mut out_stride = 1280i32;
                    run_unfiltered(
                        ctx,
                        m,
                        "q38_moe_prefill_tc_z24_down_tile64",
                        (40, 1),
                        128,
                        &mut kargs![
                            a,
                            zlo,
                            zhi,
                            bases,
                            px,
                            ptr_r,
                            pp,
                            pw,
                            col_blk_off,
                            out_stride,
                            py_r
                        ],
                    )?;
                } else {
                    run_unfiltered(
                        ctx,
                        m,
                        "q38_moe_prefill_tc_z24_up_tile64",
                        (20, 1),
                        128,
                        &mut kargs![a, zlo, zhi, uw, ulo, uhi, bases, px, ptr_r, pp, py_r],
                    )?;
                }
                let words = sp_rows * 10 * (out_cols / 2);
                let mut got_u32 = vec![0u8; words * 4];
                let mut exp_u32 = vec![0u8; words * 4];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(got_u32.as_mut_ptr().cast(), out.ptr, words * 4),
                        "DtoH(spilled out)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            exp_u32.as_mut_ptr().cast(),
                            out_ref.ptr,
                            words * 4,
                        ),
                        "DtoH(tile64 ref)",
                    )?;
                }
                assert_eq!(got_u32, exp_u32, "{name} 0-ULP mismatch against tile64!");
            }
        }
    }

    // 32. Track 3 (#314): `0-ULP` parity of `q38_moe_{up,down}_grouped_z24` (`R=7` K-sliced & `R=12`)
    // against `B = 1` solo decode (`q38_moe_up_swiglu11_z24` + `q38_moe_down_combine11_z24`) across
    // skewed multi-tile routing (`B = 19`, expert 0 gets `17` rows = `7+7+3`, expert 511 gets `15` rows = `12+3`)!
    if !short && only().is_none() {
        let b_cnt = 19usize;
        let d = Q38_D;
        let gw = noise(ctx, rng, Q38_EXP * 640 * 80 * 16)?;
        let uw = noise(ctx, rng, Q38_EXP * 640 * 80 * 16)?;
        let glo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
        let ghi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
        let ulo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
        let uhi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
        let dw = noise(ctx, rng, Q38_EXP * d * 20 * 16)?;
        let dlo = noise(ctx, rng, Q38_EXP * d * 10 * 4)?;
        let dhi = noise(ctx, rng, Q38_EXP * d * 5 * 4)?;
        let sh_gu = noise(ctx, rng, 1281 * 80 * 16)?;
        let sh_sc = DeviceBuf::from_host_bytes(ctx, &0x3A00_3A00u32.to_le_bytes().repeat(1281 * 40))?;
        let sh_bi = DeviceBuf::from_host_bytes(ctx, &0x3800_B800u32.to_le_bytes().repeat(1281 * 40))?;
        let sh_dw = noise(ctx, rng, d * 20 * 16)?;
        let sh_dsc = DeviceBuf::from_host_bytes(ctx, &0x3A00_3A00u32.to_le_bytes().repeat(d * 10))?;
        let sh_dbi = DeviceBuf::from_host_bytes(ctx, &0x3800_B800u32.to_le_bytes().repeat(d * 10))?;

        let x_b = floats(ctx, rng, b_cnt * d)?;
        let mut sel_ids = Vec::with_capacity(b_cnt * 10);
        for b_i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((b_cnt * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
            for k_i in 0..10usize {
                let ex = if k_i == 0 && b_i < 17 {
                    0
                } else if k_i == 1 && b_i < 15 {
                    511
                } else {
                    ((b_i * 13 + k_i * 37 + 3) % 510 + 1) as i32
                };
                sel_ids.push(ex);
            }
        }
        let sids_dev = ints(ctx, &sel_ids)?;
        let mut wts_init = vec![0.0f32; b_cnt * 11];
        for (i, w) in wts_init.iter_mut().enumerate() {
            *w = 0.05 + ((i % 7) as f32) * 0.02;
        }
        let swts_grp = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&wts_init))?;
        let eoff_dev = zeros(ctx, 513 * 4)?;
        let epairs_dev = zeros(ctx, b_cnt * 10 * 4)?;
        let act11_grp = zeros(ctx, b_cnt * 11 * 640 * 4)?;
        let dpart_grp = zeros(ctx, b_cnt * 11 * d * 4)?;
        let mout_grp = zeros(ctx, b_cnt * d * 4)?;

        let (mut psids, mut bc, mut peoff, mut pep) =
            (sids_dev.ptr, b_cnt as i32, eoff_dev.ptr, epairs_dev.ptr);
        run_unfiltered(
            ctx,
            m,
            "q38_moe_build_plan_b64",
            (1, 1),
            512,
            &mut kargs![psids, bc, peoff, pep],
        )?;

        let (mut pgw, mut pglo, mut pghi, mut puw, mut pulo, mut puhi) =
            (gw.ptr, glo.ptr, ghi.ptr, uw.ptr, ulo.ptr, uhi.ptr);
        let (mut psw, mut pss, mut psb) = (sh_gu.ptr, sh_sc.ptr, sh_bi.ptr);
        let (mut pxb, mut pswts, mut pact) = (x_b.ptr, swts_grp.ptr, act11_grp.ptr);
        let mut up_bases = 0x7672_7672u32;
        run_unfiltered(
            ctx,
            m,
            "q38_moe_up_grouped_z24",
            (80, 513),
            512,
            &mut kargs![
                pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, pxb, peoff, pep, bc,
                pswts, pact
            ],
        )?;

        let (mut pdw, mut pdlo, mut pdhi, mut phd, mut phds, mut phdb) =
            (dw.ptr, dlo.ptr, dhi.ptr, sh_dw.ptr, sh_dsc.ptr, sh_dbi.ptr);
        let (mut pdpart, mut pmout) = (dpart_grp.ptr, mout_grp.ptr);
        let mut dn_bases = 0x7672u32;
        run_unfiltered(
            ctx,
            m,
            "q38_moe_down_grouped_z24",
            (40, 513),
            256,
            &mut kargs![
                pdw, pdlo, pdhi, dn_bases, phd, phds, phdb, pact, peoff, pep, pswts, bc, pdpart
            ],
        )?;
        run_unfiltered(
            ctx,
            m,
            "q38_moe_combine11_batch",
            (10, b_cnt as u32),
            256,
            &mut kargs![pdpart, pmout],
        )?;

        let mut got_wts = vec![0.0f32; b_cnt * 11];
        let mut got_act = vec![0.0f32; b_cnt * 11 * 640];
        let mut got_out = vec![0.0f32; b_cnt * d];
        swts_grp.copy_to_host_f32(&mut got_wts)?;
        act11_grp.copy_to_host_f32(&mut got_act)?;
        mout_grp.copy_to_host_f32(&mut got_out)?;

        for b_i in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((b_cnt * crate::generated_spec::FLIST_BLOCK_SSOT) as u64) as usize {
            // 1) Verify `q38_moe_up_grouped_z24` (`R=7` 3-slice XOR-swizzled) matches `B = 1` solo
            //    `q38_moe_up_swiglu11_z24` at `0-ULP` across all `11 * 640` activations + shared gate!
            let swts_1 = DeviceBuf::from_host_bytes(
                ctx,
                f32_slice_bytes(&wts_init[b_i * 11..(b_i + 1) * 11]),
            )?;
            let act_1 = zeros(ctx, 11 * 640 * 4)?;
            let mut px1 = x_b.ptr + (b_i * d * 4) as u64;
            let mut ps1 = sids_dev.ptr + (b_i * 10 * 4) as u64;
            let (mut pw1, mut pa1) = (swts_1.ptr, act_1.ptr);
            run_unfiltered(
                ctx,
                m,
                "q38_moe_up_swiglu11_z24",
                (80, 11),
                256,
                &mut kargs![
                    pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, px1, ps1, pw1, pa1
                ],
            )?;
            let mut exp_wts = vec![0.0f32; 11];
            let mut exp_act = vec![0.0f32; 11 * 640];
            swts_1.copy_to_host_f32(&mut exp_wts)?;
            act_1.copy_to_host_f32(&mut exp_act)?;
            assert_eq!(
                got_wts[b_i * 11 + 10].to_bits(),
                exp_wts[10].to_bits(),
                "Track 3 shared gate weight 0-ULP mismatch at row={b_i}"
            );
            for idx in 0..(11 * 640) {
                assert_eq!(
                    got_act[b_i * 11 * 640 + idx].to_bits(),
                    exp_act[idx].to_bits(),
                    "Track 3 up_grouped_z24 vs B=1 up_swiglu11_z24 0-ULP mismatch at row={b_i} idx={idx}"
                );
            }

            // 2) Verify `q38_moe_down_grouped_z24` (`R=12` XOR-swizzled) matches `B = 1` `smem_a9`
            //    `q38_moe_verify_grouped_z24_down81` + `q38_moe_combine11_batch` at `0-ULP`!
            let eoff_1 = zeros(ctx, 513 * 4)?;
            let epairs_1 = zeros(ctx, 10 * 4)?;
            let active_1 = zeros(ctx, 11 * 4)?;
            let dpart_1 = zeros(ctx, 11 * d * 4)?;
            let mout_1 = zeros(ctx, d * 4)?;
            let mut b1 = 1i32;
            let (mut peo1, mut pep1, mut pac1, mut pdp1, mut pm1) = (
                eoff_1.ptr,
                epairs_1.ptr,
                active_1.ptr,
                dpart_1.ptr,
                mout_1.ptr,
            );
            run_unfiltered(
                ctx,
                m,
                "q38_moe_build_active_b8",
                (1, 1),
                512,
                &mut kargs![ps1, b1, peo1, pep1, pac1],
            )?;
            run_unfiltered_smem(
                ctx,
                m,
                "q38_moe_verify_grouped_z24_down81",
                (40, 11),
                256,
                (20 * 9 * 16) as u32,
                &mut kargs![
                    pdw, pdlo, pdhi, dn_bases, phd, phds, phdb, pa1, peo1, pep1, pac1, pw1, b1,
                    pdp1
                ],
            )?;
            run_unfiltered(
                ctx,
                m,
                "q38_moe_combine11_batch",
                (10, 1),
                256,
                &mut kargs![pdp1, pm1],
            )?;
            let mut exp_row = vec![0.0f32; d];
            mout_1.copy_to_host_f32(&mut exp_row)?;
            for col in 0..d {
                assert_eq!(
                    got_out[b_i * d + col].to_bits(),
                    exp_row[col].to_bits(),
                    "Track 3 down_grouped_z24 vs B=1 down81 0-ULP mismatch at row={b_i} col={col}: {} vs {}",
                    got_out[b_i * d + col],
                    exp_row[col]
                );
            }
        }
    }

    // Issue #338: 4-Way `0-ULP` (`AVX-512 == AVX2 == Scalar == Blackwell`) Group-32 `S8 x U8 -> S32`
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_x_g32_i8"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_up_tile64"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_down_tile64"))
    {
        use crate::qwen38_cpu_moe::{
            f16_to_f32_0ulp, quantize_row_g32_i8_f32, run_cpu_experts_parallel_0ulp, CpuExpertJob,
            CpuIsaTier, Z24_RECORD_BYTES,
        };
        let b = 20usize;
        let d = Q38_D;
        let ff = Q38_MOE_FF;
        let g_up = d / 32; // 80
        let g_dn = ff / 32; // 20

        // Build deterministic FP16 inputs `[b, d]`
        let x_f16_host: Vec<u16> = (0..(b * d))
            .map(|i| {
                let v = (((i * 17 + 3) % 2001) as f32 - 1000.0) * 0.002;
                crate::qwen38_cpu_moe::f32_to_f16_0ulp(v)
            })
            .collect();
        let x_f16_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(x_f16_host.as_ptr().cast(), x_f16_host.len() * 2)
        };
        let d_x_f16 = DeviceBuf::from_host_bytes(ctx, x_f16_bytes)?;
        let s_q = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_x_g32_i8")) {
            s
        } else {
            0
        };
        let d_x_i8 = zeros(ctx, b * d - s_q)?;
        let d_x_sc = zeros(ctx, b * g_up * 4)?;
        let d_x_sum = zeros(ctx, b * g_up * 4)?;
        let (mut pxf, mut pxi, mut pxsc, mut pxsm) =
            (d_x_f16.ptr, d_x_i8.ptr, d_x_sc.ptr, d_x_sum.ptr);
        run_unfiltered(
            ctx,
            m,
            "q38_quantize_x_g32_i8",
            (10, b as u32),
            256,
            &mut kargs![pxf, pxi, pxsc, pxsm],
        )?;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            // Verify `q38_quantize_x_g32_i8` matches CPU `quantize_row_g32_i8_f32` bit-for-bit!
            let mut gpu_xi8 = vec![0u8; b * d];
            d_x_i8.copy_to_host_bytes(&mut gpu_xi8)?;
            let mut gpu_xsc = vec![0.0f32; b * g_up];
            d_x_sc.copy_to_host_f32(&mut gpu_xsc)?;
            let mut gpu_xsum_b = vec![0u8; b * g_up * 4];
            d_x_sum.copy_to_host_bytes(&mut gpu_xsum_b)?;
            let gpu_xsum: Vec<i32> = gpu_xsum_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_ne_bytes(*c))
                .collect();

            let mut cpu_xi8 = vec![0i8; b * d];
            let mut cpu_xsc = vec![0.0f32; b * g_up];
            let mut cpu_xsum = vec![0i32; b * g_up];
            let mut row_f32 = vec![0.0f32; d];
            for t in 0..b {
                for c in 0..d {
                    row_f32[c] = f16_to_f32_0ulp(x_f16_host[t * d + c]);
                }
                quantize_row_g32_i8_f32(
                    &row_f32,
                    &mut cpu_xi8[t * d..(t + 1) * d],
                    &mut cpu_xsc[t * g_up..(t + 1) * g_up],
                    &mut cpu_xsum[t * g_up..(t + 1) * g_up],
                );
            }
            for i in 0..(b * d) {
                assert_eq!(
                    gpu_xi8[i] as i8, cpu_xi8[i],
                    "quantize_x_g32_i8 0-ULP mismatch at i={i}"
                );
            }
            for i in 0..(b * g_up) {
                assert_eq!(
                    gpu_xsc[i].to_bits(),
                    cpu_xsc[i].to_bits(),
                    "quantize_x_g32_i8 scale mismatch at g={i}"
                );
                assert_eq!(
                    gpu_xsum[i], cpu_xsum[i],
                    "quantize_x_g32_i8 sum mismatch at g={i}"
                );
            }

            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_up_tile64"))
                || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_down_tile64"))
            {
                // Build 2 synthetic Z24 experts (`ex = 0, 1`) in host memory + GPU device memory
                let mk_z24_rec = |seed: u64| -> Vec<u8> {
                    let mut v = vec![0u8; Z24_RECORD_BYTES];
                    let mut st = seed;
                    for byte in v.iter_mut() {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *byte = (st >> 56) as u8;
                    }
                    v
                };
                let g0 = mk_z24_rec(101);
                let u0 = mk_z24_rec(202);
                let d0 = mk_z24_rec(303);
                let g1 = mk_z24_rec(404);
                let u1 = mk_z24_rec(505);
                let d1 = mk_z24_rec(606);

                let d_g0 = DeviceBuf::from_host_bytes(ctx, &g0)?;
                let d_u0 = DeviceBuf::from_host_bytes(ctx, &u0)?;
                let d_d0 = DeviceBuf::from_host_bytes(ctx, &d0)?;
                let d_g1 = DeviceBuf::from_host_bytes(ctx, &g1)?;
                let d_u1 = DeviceBuf::from_host_bytes(ctx, &u1)?;
                let d_d1 = DeviceBuf::from_host_bytes(ctx, &d1)?;

                let mut ptr_tbl = vec![0u64; 3 * Q38_EXP];
                ptr_tbl[0] = d_g0.ptr;
                ptr_tbl[1] = d_g1.ptr;
                ptr_tbl[Q38_EXP] = d_u0.ptr;
                ptr_tbl[Q38_EXP + 1] = d_u1.ptr;
                ptr_tbl[2 * Q38_EXP] = d_d0.ptr;
                ptr_tbl[2 * Q38_EXP + 1] = d_d1.ptr;
                let ptr_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(ptr_tbl.as_ptr().cast(), ptr_tbl.len() * 8)
                };
                let d_ptrs = DeviceBuf::from_host_bytes(ctx, ptr_bytes)?;

                // Route all `b` tokens' slot 0 -> ex 0 (`17` rows) and slot 1 -> ex 1 (`19` rows)
                let mut pairs_h = Vec::new();
                for t in 0..17usize {
                    pairs_h.push((t as i32) << 8);
                }
                for t in 0..19usize {
                    pairs_h.push(((t as i32) << 8) | 1);
                }
                let tiles_h: Vec<[i32; 4]> = vec![[0, 0, 17, 0], [1, 17, 36, 0]];
                let d_pairs = DeviceBuf::from_host_bytes(ctx, unsafe {
                    std::slice::from_raw_parts(pairs_h.as_ptr().cast(), pairs_h.len() * 4)
                })?;
                let d_tiles = DeviceBuf::from_host_bytes(ctx, unsafe {
                    std::slice::from_raw_parts(tiles_h.as_ptr().cast(), tiles_h.len() * 16)
                })?;

                let mut wts11_h = vec![0.0f32; b * 11];
                for t in 0..b {
                    wts11_h[t * 11] = 0.35 + 0.01 * (t as f32);
                    wts11_h[t * 11 + 1] = 0.25 + 0.007 * (t as f32);
                }
                let d_wts11 = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&wts11_h))?;

                let d_act_i8 = zeros(ctx, b * 10 * ff)?;
                let d_act_sc = zeros(ctx, b * 10 * g_dn * 4)?;
                let d_act_sum = zeros(ctx, b * 10 * g_dn * 4)?;
                let d_dpart10 = zeros(ctx, b * 10 * d * 2)?;

                let mut pg = d_ptrs.ptr;
                let mut pu = d_ptrs.ptr + (Q38_EXP * 8) as u64;
                let mut pd = d_ptrs.ptr + (2 * Q38_EXP * 8) as u64;
                let mut z0 = 0u64;
                let mut up_bases: u32 = 115 | (115 << 8) | (115 << 16) | (115 << 24);
                let mut dn_bases: u32 = 115 | (115 << 8);
                let (mut pt, mut pp, mut pai, mut pasc, mut pasm) = (
                    d_tiles.ptr,
                    d_pairs.ptr,
                    d_act_i8.ptr,
                    d_act_sc.ptr,
                    d_act_sum.ptr,
                );
                run_unfiltered(
                    ctx,
                    m,
                    "q38_moe_prefill_i8g32_z24_up_tile64",
                    (20, 2),
                    128,
                    &mut kargs![
                        pg, z0, z0, pu, z0, z0, up_bases, pxi, pxsc, pxsm, pt, pp, pai, pasc, pasm
                    ],
                )?;

                let (mut pw, mut pdp) = (d_wts11.ptr, d_dpart10.ptr);
                let mut col_blk_off = 0i32;
                let mut out_stride = d as i32;
                run_unfiltered(
                    ctx,
                    m,
                    "q38_moe_prefill_i8g32_z24_down_tile64",
                    (80, 2),
                    128,
                    &mut kargs![
                        pd,
                        z0,
                        z0,
                        dn_bases,
                        pai,
                        pasc,
                        pasm,
                        pt,
                        pp,
                        pw,
                        col_blk_off,
                        out_stride,
                        pdp
                    ],
                )?;

                let mut gpu_dpart_b = vec![0u8; b * 10 * d * 2];
                d_dpart10.copy_to_host_bytes(&mut gpu_dpart_b)?;
                let gpu_dpart: Vec<u16> = gpu_dpart_b
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_ne_bytes(*c))
                    .collect();

                let jobs = [
                    CpuExpertJob {
                        gate_ptr: g0.as_ptr(),
                        up_ptr: u0.as_ptr(),
                        down_ptr: d0.as_ptr(),
                        start: 0,
                        end: 17,
                        compact_off: 0,
                    },
                    CpuExpertJob {
                        gate_ptr: g1.as_ptr(),
                        up_ptr: u1.as_ptr(),
                        down_ptr: d1.as_ptr(),
                        start: 17,
                        end: 36,
                        compact_off: 17,
                    },
                ];

                // Test ALL available CPU ISA tiers (`Scalar`, `Avx2Fma`, `Avx512Vnni`) against Blackwell!
                let mut tiers = vec![CpuIsaTier::Scalar];
                let det = CpuIsaTier::detect();
                if det != CpuIsaTier::Scalar {
                    tiers.push(det);
                }
                #[cfg(target_arch = "x86_64")]
                if det == CpuIsaTier::Avx512Vnni {
                    tiers.push(CpuIsaTier::Avx2Fma);
                }

                for tier in tiers {
                    let mut cpu_dpart = vec![0u16; b * 10 * d];
                    run_cpu_experts_parallel_0ulp(
                        tier,
                        &jobs,
                        up_bases,
                        dn_bases,
                        &pairs_h,
                        &cpu_xi8,
                        &cpu_xsc,
                        &cpu_xsum,
                        &wts11_h,
                        cpu_dpart.as_mut_ptr() as usize,
                        0,
                        2,
                    );
                    for i in 0..cpu_dpart.len() {
                        assert_eq!(
                            cpu_dpart[i], gpu_dpart[i],
                            "4-Way 0-ULP mismatch ({tier:?} vs Blackwell) at idx={i}: cpu=0x{:04x} gpu=0x{:04x}",
                            cpu_dpart[i], gpu_dpart[i]
                        );
                    }
                    eprintln!(
                        "[PASS] 4-Way 0-ULP Verified: {tier:?} == Blackwell sm_120a ({} f16 outputs exact!)",
                        cpu_dpart.len()
                    );
                }
            }
        } else if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_up_tile64"))
            || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_down_tile64"))
        {
            // Planted-fault Red Control (`short = true`): shrink output buffer by 1 byte!
            let rec = zeros(ctx, Z24_RECORD_BYTES)?;
            let mut ptr_tbl = vec![0u64; 3 * Q38_EXP];
            ptr_tbl[0] = rec.ptr;
            ptr_tbl[Q38_EXP] = rec.ptr;
            ptr_tbl[2 * Q38_EXP] = rec.ptr;
            let d_ptrs = DeviceBuf::from_host_bytes(ctx, unsafe {
                std::slice::from_raw_parts(ptr_tbl.as_ptr().cast(), ptr_tbl.len() * 8)
            })?;
            let pairs_h: Vec<i32> = (0..b as i32).map(|t| (t << 8) | 9).collect();
            let tiles_h: Vec<[i32; 4]> = vec![[0, 0, b as i32, 0]];
            let d_pairs = DeviceBuf::from_host_bytes(ctx, unsafe {
                std::slice::from_raw_parts(pairs_h.as_ptr().cast(), pairs_h.len() * 4)
            })?;
            let d_tiles = DeviceBuf::from_host_bytes(ctx, unsafe {
                std::slice::from_raw_parts(tiles_h.as_ptr().cast(), tiles_h.len() * 16)
            })?;
            let d_wts11 = zeros(ctx, b * 11 * 4)?;
            let s_up = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_up_tile64")) {
                1
            } else {
                0
            };
            let s_dn = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_down_tile64")) {
                2
            } else {
                0
            };
            let d_act_i8 = zeros(ctx, b * 10 * ff - s_up)?;
            let d_act_sc = zeros(ctx, b * 10 * g_dn * 4)?;
            let d_act_sum = zeros(ctx, b * 10 * g_dn * 4)?;
            let d_dpart10 = zeros(ctx, b * 10 * d * 2 - s_dn)?;
            let mut pg = d_ptrs.ptr;
            let mut pu = d_ptrs.ptr + (Q38_EXP * 8) as u64;
            let mut pd = d_ptrs.ptr + (2 * Q38_EXP * 8) as u64;
            let mut z0 = 0u64;
            let mut up_bases: u32 = 115 | (115 << 8) | (115 << 16) | (115 << 24);
            let mut dn_bases: u32 = 115 | (115 << 8);
            let (mut pt, mut pp, mut pai, mut pasc, mut pasm, mut pw, mut pdp) = (
                d_tiles.ptr,
                d_pairs.ptr,
                d_act_i8.ptr,
                d_act_sc.ptr,
                d_act_sum.ptr,
                d_wts11.ptr,
                d_dpart10.ptr,
            );
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_prefill_i8g32_z24_up_tile64")) {
                run_unfiltered(
                    ctx,
                    m,
                    "q38_moe_prefill_i8g32_z24_up_tile64",
                    (20, 1),
                    128,
                    &mut kargs![
                        pg, z0, z0, pu, z0, z0, up_bases, pxi, pxsc, pxsm, pt, pp, pai, pasc, pasm
                    ],
                )?;
            } else {
                let mut col_blk_off = 0i32;
                let mut out_stride = d as i32;
                run_unfiltered(
                    ctx,
                    m,
                    "q38_moe_prefill_i8g32_z24_down_tile64",
                    (80, 1),
                    128,
                    &mut kargs![
                        pd,
                        z0,
                        z0,
                        dn_bases,
                        pai,
                        pasc,
                        pasm,
                        pt,
                        pp,
                        pw,
                        col_blk_off,
                        out_stride,
                        pdp
                    ],
                )?;
            }
        }
    }

    // 32. `q38_scatter_dpart10_f16` (Issue #338 compact CPU->GPU scatter)
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_scatter_dpart10_f16")) {
        let count = 7usize;
        let max_slot10 = 16usize;
        let src_h: Vec<u16> = (0..count * 2560).map(|i| ((i * 7 + 3) & 0x3FFF) as u16).collect();
        let slots_h: Vec<u32> = vec![0, 3, 5, 7, 9, 12, 15];
        let d_src = DeviceBuf::from_host_bytes(ctx, unsafe {
            std::slice::from_raw_parts(src_h.as_ptr().cast(), src_h.len() * 2)
        })?;
        let d_slots = DeviceBuf::from_host_bytes(ctx, unsafe {
            std::slice::from_raw_parts(slots_h.as_ptr().cast(), slots_h.len() * 4)
        })?;
        let d_dst = zeros(ctx, max_slot10 * 2560 * 2 - s * 16)?;
        let (mut psrc, mut pslots, mut pdst, mut cnt) =
            (d_src.ptr, d_slots.ptr, d_dst.ptr, count as i32);
        run(
            ctx,
            m,
            "q38_scatter_dpart10_f16",
            (count as u32, 1),
            320,
            &mut kargs![psrc, pslots, pdst, cnt],
        )?;
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let mut got = vec![0u16; max_slot10 * 2560];
            d_dst.copy_to_host_bytes(unsafe {
                std::slice::from_raw_parts_mut(got.as_mut_ptr().cast(), got.len() * 2)
            })?;
            for (k, &slot) in slots_h.iter().enumerate() {
                for j in 0..2560 {
                    assert_eq!(
                        got[slot as usize * 2560 + j],
                        src_h[k * 2560 + j],
                        "q38_scatter_dpart10_f16 mismatch at k={k} j={j}"
                    );
                }
            }
        }
    }

    // 33. `q38_qsa_kv_nvfp4_pack_256` & `q38_qsa_kv_nvfp4_unpack_256` (Issue #334 Track 1)
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_qsa_kv_nvfp4_pack_256")) || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_qsa_kv_nvfp4_unpack_256")) {
        use crate::qwen38_nvfp4_kv::{
            pack_hadamard_nvfp4_256, unpack_hadamard_nvfp4_256, NVFP4_DATA_BYTES,
            NVFP4_SCALE_BYTES, QSA_HEAD_DIM,
        };
        let num_heads = 6usize;
        let mut src_h = vec![0.0f32; num_heads * QSA_HEAD_DIM];
        for h in 0..num_heads {
            for j in 0..QSA_HEAD_DIM {
                let mut v = ((h * 31 + j) as f32 * 0.19).sin() * 0.5;
                if j == 13 {
                    v = 14.0 - h as f32;
                }
                src_h[h * QSA_HEAD_DIM + j] = v;
            }
        }
        let d_src = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&src_h))?;
        let s_pack = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_qsa_kv_nvfp4_pack_256")) {
            s * 4
        } else {
            0
        };
        let s_unp = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_qsa_kv_nvfp4_unpack_256")) {
            s * 4
        } else {
            0
        };
        let d_data = zeros(ctx, num_heads * NVFP4_DATA_BYTES - s_pack)?;
        let d_scales = zeros(ctx, num_heads * NVFP4_SCALE_BYTES)?;
        let d_dst = zeros(ctx, num_heads * QSA_HEAD_DIM * 4 - s_unp)?;
        let (mut psrc, mut pdata, mut psc, mut pdst, mut nh) = (
            d_src.ptr,
            d_data.ptr,
            d_scales.ptr,
            d_dst.ptr,
            num_heads as i32,
        );
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_qsa_kv_nvfp4_pack_256")) {
            run(
                ctx,
                m,
                "q38_qsa_kv_nvfp4_pack_256",
                (num_heads as u32, 1),
                256,
                &mut kargs![psrc, pdata, psc, nh],
            )?;
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let mut got_data = vec![0u8; num_heads * NVFP4_DATA_BYTES];
                let mut got_sc = vec![0u8; num_heads * NVFP4_SCALE_BYTES];
                d_data.copy_to_host_bytes(&mut got_data)?;
                d_scales.copy_to_host_bytes(&mut got_sc)?;
                for h in 0..num_heads {
                    let mut arr = [0.0f32; QSA_HEAD_DIM];
                    arr.copy_from_slice(&src_h[h * QSA_HEAD_DIM..(h + 1) * QSA_HEAD_DIM]);
                    let mut ref_d = [0u8; NVFP4_DATA_BYTES];
                    let mut ref_s = [0u8; NVFP4_SCALE_BYTES];
                    pack_hadamard_nvfp4_256(&arr, &mut ref_d, &mut ref_s);
                    assert_eq!(
                        &got_sc[h * NVFP4_SCALE_BYTES..(h + 1) * NVFP4_SCALE_BYTES],
                        &ref_s[..],
                        "q38_qsa_kv_nvfp4_pack_256 E4M3 scale mismatch at head {h}"
                    );
                    assert_eq!(
                        &got_data[h * NVFP4_DATA_BYTES..(h + 1) * NVFP4_DATA_BYTES],
                        &ref_d[..],
                        "q38_qsa_kv_nvfp4_pack_256 E2M1 data mismatch at head {h}"
                    );
                }
            }
        }
        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_qsa_kv_nvfp4_unpack_256")) {
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                // Pack first so unpack has realistic non-zero codes
                run_unfiltered(
                    ctx,
                    m,
                    "q38_qsa_kv_nvfp4_pack_256",
                    (num_heads as u32, 1),
                    256,
                    &mut kargs![psrc, pdata, psc, nh],
                )?;
            }
            run(
                ctx,
                m,
                "q38_qsa_kv_nvfp4_unpack_256",
                (num_heads as u32, 1),
                256,
                &mut kargs![pdata, psc, pdst, nh],
            )?;
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let mut got_data = vec![0u8; num_heads * NVFP4_DATA_BYTES];
                let mut got_sc = vec![0u8; num_heads * NVFP4_SCALE_BYTES];
                let mut got_f32 = vec![0.0f32; num_heads * QSA_HEAD_DIM];
                d_data.copy_to_host_bytes(&mut got_data)?;
                d_scales.copy_to_host_bytes(&mut got_sc)?;
                d_dst.copy_to_host_f32(&mut got_f32)?;
                for h in 0..num_heads {
                    let mut rd = [0u8; NVFP4_DATA_BYTES];
                    let mut rs = [0u8; NVFP4_SCALE_BYTES];
                    rd.copy_from_slice(&got_data[h * NVFP4_DATA_BYTES..(h + 1) * NVFP4_DATA_BYTES]);
                    rs.copy_from_slice(&got_sc[h * NVFP4_SCALE_BYTES..(h + 1) * NVFP4_SCALE_BYTES]);
                    let mut ref_out = [0.0f32; QSA_HEAD_DIM];
                    unpack_hadamard_nvfp4_256(&rd, &rs, &mut ref_out);
                    for j in 0..QSA_HEAD_DIM {
                        let diff = (got_f32[h * QSA_HEAD_DIM + j] - ref_out[j]).abs();
                        assert!(
                            diff < 1e-5,
                            "q38_qsa_kv_nvfp4_unpack_256 mismatch at h={h} j={j}: diff={diff}"
                        );
                    }
                }
            }
        }
    }

    // 34. Issue #344: 5-Way `0-ULP` Hybrid B=1 Decode MoE kernels
    // (`q38_quantize_x_f32_g32_i8`, `q38_moe_decode_i8g32_z24_up`,
    //  `q38_quantize_act10_g32_i8`, `q38_moe_decode_i8g32_z24_down`, `q38_moe_sh_swiglu_f32`)
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_x_f32_g32_i8"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_up"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_act10_g32_i8"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_down"))
        || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_sh_swiglu_f32"))
    {
        use crate::qwen38_cpu_moe::{
            quantize_row_g32_i8_f32, CpuDecodeExpertJob, CpuIsaTier, CpuMoePool, Q38_D, Q38_MOE_FF,
            Z24_RECORD_BYTES,
        };
        let mut x_f32_h = vec![0.0f32; Q38_D];
        for (i, v) in x_f32_h.iter_mut().enumerate() {
            *v = ((i as f32) * 0.23).sin() * 2.1;
        }
        let d_x_f32 = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&x_f32_h))?;
        let s_qx = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_x_f32_g32_i8")) {
            s
        } else {
            0
        };
        let d_x_i8 = zeros(ctx, Q38_D - s_qx)?;
        let d_x_sc = zeros(ctx, (Q38_D / 32) * 4)?;
        let d_x_sum = zeros(ctx, (Q38_D / 32) * 4)?;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_x_f32_g32_i8")) {
            let (mut px, mut pi8, mut psc, mut psum) =
                (d_x_f32.ptr, d_x_i8.ptr, d_x_sc.ptr, d_x_sum.ptr);
            run(
                ctx,
                m,
                "q38_quantize_x_f32_g32_i8",
                (10, 1),
                256,
                &mut kargs![px, pi8, psc, psum],
            )?;
            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                let mut g_i8 = vec![0u8; Q38_D];
                let mut g_sc = vec![0.0f32; Q38_D / 32];
                let mut g_sum = vec![0i32; Q38_D / 32];
                d_x_i8.copy_to_host_bytes(&mut g_i8)?;
                d_x_sc.copy_to_host_f32(&mut g_sc)?;
                let mut g_sum_b = vec![0u8; (Q38_D / 32) * 4];
                d_x_sum.copy_to_host_bytes(&mut g_sum_b)?;
                for (i, c) in g_sum_b.as_chunks::<4>().0.iter().enumerate() {
                    g_sum[i] = i32::from_le_bytes(*c);
                }
                let mut r_i8 = vec![0i8; Q38_D];
                let mut r_sc = vec![0.0f32; Q38_D / 32];
                let mut r_sum = vec![0i32; Q38_D / 32];
                quantize_row_g32_i8_f32(&x_f32_h, &mut r_i8, &mut r_sc, &mut r_sum);
                for i in 0..Q38_D {
                    assert_eq!(g_i8[i] as i8, r_i8[i], "quantize_x_f32 i8 mismatch at {i}");
                }
                for g in 0..(Q38_D / 32) {
                    assert_eq!(g_sc[g].to_bits(), r_sc[g].to_bits(), "quantize_x_f32 sc mismatch at {g}");
                    assert_eq!(g_sum[g], r_sum[g], "quantize_x_f32 sum mismatch at {g}");
                }
            }
        }

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_up"))
            || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_act10_g32_i8"))
            || crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_down"))
        {
            // Quantize x first without short fault
            let d_x_i8_ok = zeros(ctx, Q38_D)?;
            let d_x_sc_ok = zeros(ctx, (Q38_D / 32) * 4)?;
            let d_x_sum_ok = zeros(ctx, (Q38_D / 32) * 4)?;
            {
                let (mut px, mut pi8, mut psc, mut psum) =
                    (d_x_f32.ptr, d_x_i8_ok.ptr, d_x_sc_ok.ptr, d_x_sum_ok.ptr);
                run_unfiltered(
                    ctx,
                    m,
                    "q38_quantize_x_f32_g32_i8",
                    (10, 1),
                    256,
                    &mut kargs![px, pi8, psc, psum],
                )?;
            }

            // Build 2 deterministic Z24 records (expert 0 and expert 3) and 512-entry ptr tables
            let mut rec_g = vec![0u8; Z24_RECORD_BYTES];
            let mut rec_u = vec![0u8; Z24_RECORD_BYTES];
            let mut rec_d = vec![0u8; Z24_RECORD_BYTES];
            for (i, b) in rec_g.iter_mut().enumerate() {
                *b = ((i * 7 + 3) & 0xFF) as u8;
            }
            for (i, b) in rec_u.iter_mut().enumerate() {
                *b = ((i * 11 + 5) & 0xFF) as u8;
            }
            for (i, b) in rec_d.iter_mut().enumerate() {
                *b = ((i * 13 + 7) & 0xFF) as u8;
            }
            let d_rec_g = DeviceBuf::from_host_bytes(ctx, &rec_g)?;
            let d_rec_u = DeviceBuf::from_host_bytes(ctx, &rec_u)?;
            let d_rec_d = DeviceBuf::from_host_bytes(ctx, &rec_d)?;
            let mut tbl_g = vec![0u64; 512];
            let mut tbl_u = vec![0u64; 512];
            let mut tbl_d = vec![0u64; 512];
            tbl_g[0] = d_rec_g.ptr;
            tbl_u[0] = d_rec_u.ptr;
            tbl_d[0] = d_rec_d.ptr;
            tbl_g[3] = d_rec_g.ptr;
            tbl_u[3] = d_rec_u.ptr;
            tbl_d[3] = d_rec_d.ptr;
            let tbl_to_bytes = |t: &[u64]| -> Vec<u8> {
                let mut out = Vec::with_capacity(t.len() * 8);
                for &v in t {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            };
            let d_tbl_g = DeviceBuf::from_host_bytes(ctx, &tbl_to_bytes(&tbl_g))?;
            let d_tbl_u = DeviceBuf::from_host_bytes(ctx, &tbl_to_bytes(&tbl_u))?;
            let d_tbl_d = DeviceBuf::from_host_bytes(ctx, &tbl_to_bytes(&tbl_d))?;

            // Slots 0 and 9 active on GPU (so slot 9 hits the tail of the exact-size output buffer for Red Control!)
            let sel_ids_h = [0i32, -1, -1, 3, -1, -1, -1, -1, -1, 3];
            let d_sids = ints(ctx, &sel_ids_h)?;
            let wts_h = [0.25f32, 0.1, 0.1, 0.35, 0.1, 0.1, 0.1, 0.1, 0.1, 0.40, 0.5];
            let d_wts = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&wts_h))?;

            let s_up = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_up")) {
                s * 4
            } else {
                0
            };
            let s_qa = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_act10_g32_i8")) {
                s
            } else {
                0
            };
            let s_dn = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_down")) {
                s * 2
            } else {
                0
            };
            let d_act_f32 = zeros(ctx, 10 * Q38_MOE_FF * 4 - s_up)?;
            let d_act_i8 = zeros(ctx, 10 * Q38_MOE_FF - s_qa)?;
            let d_act_sc = zeros(ctx, 10 * (Q38_MOE_FF / 32) * 4)?;
            let d_act_sum = zeros(ctx, 10 * (Q38_MOE_FF / 32) * 4)?;
            let d_dpart10 = zeros(ctx, 10 * Q38_D * 2 - s_dn)?;

            let mut zero_u64 = 0u64;
            let mut up_b: u32 = 115 | (115 << 8) | (115 << 16) | (115 << 24);
            let mut dn_b: u32 = 115 | (115 << 8);
            let (mut ptg, mut ptu, mut ptd) = (d_tbl_g.ptr, d_tbl_u.ptr, d_tbl_d.ptr);
            let (mut pxi8, mut pxsc, mut pxsum, mut psids, mut pwts) = (
                d_x_i8_ok.ptr,
                d_x_sc_ok.ptr,
                d_x_sum_ok.ptr,
                d_sids.ptr,
                d_wts.ptr,
            );
            let (mut paf32, mut pai8, mut pasc, mut pasum, mut pdp) = (
                d_act_f32.ptr,
                d_act_i8.ptr,
                d_act_sc.ptr,
                d_act_sum.ptr,
                d_dpart10.ptr,
            );

            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_up")) {
                run(
                    ctx,
                    m,
                    "q38_moe_decode_i8g32_z24_up",
                    (80, 10),
                    256,
                    &mut kargs![
                        ptg, zero_u64, zero_u64, ptu, zero_u64, zero_u64, up_b, pxi8, pxsc,
                        pxsum, psids, paf32
                    ],
                )?;
            } else {
                run_unfiltered(
                    ctx,
                    m,
                    "q38_moe_decode_i8g32_z24_up",
                    (80, 10),
                    256,
                    &mut kargs![
                        ptg, zero_u64, zero_u64, ptu, zero_u64, zero_u64, up_b, pxi8, pxsc,
                        pxsum, psids, paf32
                    ],
                )?;
            }

            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_quantize_act10_g32_i8")) {
                run(
                    ctx,
                    m,
                    "q38_quantize_act10_g32_i8",
                    (10, 1),
                    256,
                    &mut kargs![paf32, psids, pai8, pasc, pasum],
                )?;
            } else if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_down")) {
                run_unfiltered(
                    ctx,
                    m,
                    "q38_quantize_act10_g32_i8",
                    (10, 1),
                    256,
                    &mut kargs![paf32, psids, pai8, pasc, pasum],
                )?;
            }

            if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_decode_i8g32_z24_down")) {
                run(
                    ctx,
                    m,
                    "q38_moe_decode_i8g32_z24_down",
                    (320, 10),
                    256,
                    &mut kargs![
                        ptd, zero_u64, zero_u64, dn_b, pai8, pasc, pasum, psids, pwts, pdp
                    ],
                )?;
                if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
                    // 5-Way `0-ULP` hardware parity check: GPU Blackwell dp4a == CPU CpuMoePool!
                    let mut gpu_b = vec![0u8; 10 * Q38_D * 2];
                    d_dpart10.copy_to_host_bytes(&mut gpu_b)?;
                    let mut gpu_f16 = vec![0u16; 10 * Q38_D];
                    for (i, c) in gpu_b.as_chunks::<2>().0.iter().enumerate() {
                        gpu_f16[i] = u16::from_le_bytes(*c);
                    }
                    let mut r_i8 = vec![0i8; Q38_D];
                    let mut r_sc = vec![0.0f32; Q38_D / 32];
                    let mut r_sum = vec![0i32; Q38_D / 32];
                    quantize_row_g32_i8_f32(&x_f32_h, &mut r_i8, &mut r_sc, &mut r_sum);

                    let jobs = [
                        CpuDecodeExpertJob {
                            gate_ptr: rec_g.as_ptr(),
                            up_ptr: rec_u.as_ptr(),
                            down_ptr: rec_d.as_ptr(),
                            slot10: 0,
                            w_rt: wts_h[0],
                        },
                        CpuDecodeExpertJob {
                            gate_ptr: rec_g.as_ptr(),
                            up_ptr: rec_u.as_ptr(),
                            down_ptr: rec_d.as_ptr(),
                            slot10: 3,
                            w_rt: wts_h[3],
                        },
                        CpuDecodeExpertJob {
                            gate_ptr: rec_g.as_ptr(),
                            up_ptr: rec_u.as_ptr(),
                            down_ptr: rec_d.as_ptr(),
                            slot10: 9,
                            w_rt: wts_h[9],
                        },
                    ];
                    let mut pool = CpuMoePool::new(4);
                    let mut cpu_f16 = vec![0u16; 3 * Q38_D];
                    let mut cpu_slots = vec![0i32; 3];
                    unsafe {
                        pool.run_decode_b1_experts_0ulp(
                            CpuIsaTier::detect(),
                            &jobs,
                            up_b,
                            dn_b,
                            &r_i8,
                            &r_sc,
                            &r_sum,
                            cpu_f16.as_mut_ptr(),
                            cpu_slots.as_mut_ptr(),
                        );
                    }
                    for (ji, &slot) in [0usize, 3, 9].iter().enumerate() {
                        for j in 0..Q38_D {
                            assert_eq!(
                                gpu_f16[slot * Q38_D + j],
                                cpu_f16[ji * Q38_D + j],
                                "5-Way 0-ULP decode mismatch at slot={slot} j={j}"
                            );
                        }
                    }
                }
            }
        }

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_moe_sh_swiglu_f32")) {
            let d_gu = floats(ctx, rng, 1281)?;
            let d_act = zeros(ctx, (640 - s) * 4)?;
            let d_wts = zeros(ctx, 11 * 4)?;
            let (mut pgu, mut pact, mut pwts) = (d_gu.ptr, d_act.ptr, d_wts.ptr);
            run(
                ctx,
                m,
                "q38_moe_sh_swiglu_f32",
                (3, 1),
                256,
                &mut kargs![pgu, pact, pwts],
            )?;
        }
    }

    // 35. Issue #318: GeForce Full-Rate `mxf8f6f4` Unit-Scale `0x7F` Dense Prefill kernels
    // (`q38_prefill_quant_e4m3`, `q38_prefill_unpack_w_e4m3`,
    //  `q38_prefill_mxfp8_gemm_128`, `q38_prefill_mxfp8_gemm_64x128`)
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_prefill_quant_e4m3")) {
        let tokens = 140usize;
        let depth = 192usize;
        let kg = depth / 64;
        let groups64 = tokens * kg;
        let x_f32 = floats(ctx, rng, tokens * depth)?;
        let out_fp8 = zeros(ctx, tokens * depth - s * 4)?;
        let out_sc = zeros(ctx, tokens * kg * 4)?;
        let (mut px, mut zero_u64, mut g, mut kgi, mut st_sc, mut po, mut psc) = (
            x_f32.ptr,
            0u64,
            groups64 as i32,
            kg as i32,
            tokens as i32,
            out_fp8.ptr,
            out_sc.ptr,
        );
        run(
            ctx,
            m,
            "q38_prefill_quant_e4m3",
            ((groups64 as u32).div_ceil(16), 1),
            256,
            &mut kargs![px, zero_u64, g, kgi, st_sc, po, psc],
        )?;
    }
    if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case("q38_prefill_unpack_w_e4m3")) {
        let rows = 160usize;
        let depth = 192usize;
        let kg = depth / 64;
        let groups64 = rows * kg;
        let w = zeros(ctx, rows * depth / 2)?;
        let sc = zeros(ctx, rows * (depth / 32) * 2)?;
        let bi = zeros(ctx, rows * (depth / 32) * 2)?;
        let w_fp8 = zeros(ctx, rows * depth - s * 4)?;
        let w_sc = zeros(ctx, rows * kg * 4)?;
        let (mut pw, mut psc, mut pbi, mut g, mut kgi, mut st_sc, mut pwo, mut pwsc) = (
            w.ptr,
            sc.ptr,
            bi.ptr,
            groups64 as i32,
            kg as i32,
            rows as i32,
            w_fp8.ptr,
            w_sc.ptr,
        );
        run(
            ctx,
            m,
            "q38_prefill_unpack_w_e4m3",
            ((groups64 as u32).div_ceil(16), 1),
            256,
            &mut kargs![pw, psc, pbi, g, kgi, st_sc, pwo, pwsc],
        )?;
    }
    for name in ["q38_prefill_mxfp8_gemm_128", "q38_prefill_mxfp8_gemm_64x128"] {
        if !crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, use_case(name)) {
            continue;
        }
        let is_64 = name.ends_with("64x128");
        let tokens = 140usize;
        let rows = 160usize;
        let depth = 192usize;
        let g64 = depth / 64;
        // E4M3 `0x38` = `1.0`, `0x40` = `2.0`, `0xB8` = `-1.0`, `0x30` = `0.5`
        let x_f32_h: Vec<f32> = (0..tokens * depth)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        let w_f32_h: Vec<f32> = (0..rows * depth)
            .map(|i| ((i as f32) * 0.17).cos() * 1.2)
            .collect();
        let d_x_f32 = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&x_f32_h))?;
        let d_w_f32 = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&w_f32_h))?;
        let xfp8 = zeros(ctx, tokens * depth)?;
        let xsc = zeros(ctx, tokens * g64 * 4)?;
        let wfp8 = zeros(ctx, rows * depth)?;
        let wsc = zeros(ctx, rows * g64 * 4)?;
        {
            let (mut px, mut zero_u64, mut gx, mut kgi, mut xst, mut pox, mut pscx) = (
                d_x_f32.ptr,
                0u64,
                (tokens * g64) as i32,
                g64 as i32,
                tokens as i32,
                xfp8.ptr,
                xsc.ptr,
            );
            run_unfiltered(
                ctx,
                m,
                "q38_prefill_quant_e4m3",
                (((tokens * g64) as u32).div_ceil(16), 1),
                256,
                &mut kargs![px, zero_u64, gx, kgi, xst, pox, pscx],
            )?;
            let (mut pw, mut gw, mut wst, mut pow, mut pscw) = (
                d_w_f32.ptr,
                (rows * g64) as i32,
                rows as i32,
                wfp8.ptr,
                wsc.ptr,
            );
            run_unfiltered(
                ctx,
                m,
                "q38_prefill_quant_e4m3",
                (((rows * g64) as u32).div_ceil(16), 1),
                256,
                &mut kargs![pw, zero_u64, gw, kgi, wst, pow, pscw],
            )?;
        }

        let y_out = zeros(ctx, (tokens * rows - s * 4) * 4)?;
        let (mut pxf8, mut pxsc, mut pwf8, mut pwsc, mut py) =
            (xfp8.ptr, xsc.ptr, wfp8.ptr, wsc.ptr, y_out.ptr);
        let mut zero_inj = 0u64;
        let (mut nt, mut nr, mut nc, mut st, mut post, mut xst, mut wst) = (
            tokens as i32,
            rows as i32,
            depth as i32,
            rows as i32,
            0i32,
            tokens as i32,
            rows as i32,
        );
        let m_tile = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 64 } else { 128 };
        let blk = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 256 } else { 512 };
        let smem = if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, is_64) { 0 } else { 52_224 };
        run_smem(
            ctx,
            m,
            name,
            ((rows as u32).div_ceil(128), (tokens as u32).div_ceil(m_tile)),
            blk,
            smem,
            &mut kargs![pxf8, pxsc, pwf8, pwsc, py, zero_inj, nt, nr, nc, st, post, xst, wst],
        )?;

        if crate::generated_low_ir::q38_gdn_wy_case_active_1481_ir(0, !short) {
            let mut got = vec![0.0f32; tokens * rows];
            y_out.copy_to_host_f32(&mut got)?;
            // Check against exact FP32 reference dot products (E4M3 quantization rel err < 3%)
            let mut max_err = 0.0f32;
            let mut max_ref = 0.0f32;
            for t in (0..tokens).step_by(17) {
                for r in (0..rows).step_by(19) {
                    let mut ref_v = 0.0f32;
                    for k in 0..depth {
                        ref_v += x_f32_h[t * depth + k] * w_f32_h[r * depth + k];
                    }
                    let err = (got[t * rows + r] - ref_v).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    if ref_v.abs() > max_ref {
                        max_ref = ref_v.abs();
                    }
                }
            }
            assert!(
                max_err < 0.05 * max_ref.max(1.0),
                "{name} numerical mismatch: max_err={max_err} vs max_ref={max_ref}"
            );
        }
    }

    Ok(())
}
