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
];

fn run_unfiltered(
    ctx: &Arc<CudaContextHandle>,
    m: CUmodule,
    name: &str,
    grid: (u32, u32),
    block: u32,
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
                0,
                ctx.compute_stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            name,
        )?;
    }
    ctx.sync_compute()
}

fn gdn_wy_cases(ctx: &Arc<CudaContextHandle>, m: CUmodule, short: bool) -> Result<(), String> {
    let chosen = only();
    let use_case = |name: &str| chosen.as_ref().is_none_or(|s| s == name);
    let s = usize::from(short);
    let mut rng = Lcg(304);
    let rng = &mut rng;

    // 1. `q38_gdn_recurrent_step_r32`
    let name = "q38_gdn_recurrent_step_r32";
    if use_case(name) {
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
    if use_case("q38_gdn_recurrent_step_ckpt_b8_r32") || use_case("q38_gdn_replay_state_r32") {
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
        let s_ck = if use_case("q38_gdn_recurrent_step_ckpt_b8_r32") {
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
        if use_case("q38_gdn_recurrent_step_ckpt_b8_r32") {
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
        if use_case("q38_gdn_replay_state_r32") {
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
            if !short {
                let st_solo2 = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&st0_host))?;
                let out_solo2 = zeros(ctx, 6_144 * 4)?;
                for step in 0..(b - 1) {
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
                for i in 0..got_r.len() {
                    assert_eq!(
                        got_r[i].to_bits(),
                        exp_r[i].to_bits(),
                        "0-ULP replay state mismatch at {i}"
                    );
                }
            }
        }
        if !short && use_case("q38_gdn_recurrent_step_ckpt_b8_r32") {
            let st_solo = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&st0_host))?;
            let out_solo = zeros(ctx, 6_144 * 4)?;
            let mut batch_out_h = vec![0.0f32; b * 6_144];
            gout.copy_to_host_f32(&mut batch_out_h)?;
            for step in 0..b {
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
                for d in 0..6_144 {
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
            for i in 0..st_b_h.len() {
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
    if use_case("q38_gdn_wy_prep_chunk64")
        || use_case("q38_gdn_wy_scan_chunk64")
        || use_case("q38_gdn_wy_norm_gate")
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

        let s_prep = if use_case("q38_gdn_wy_prep_chunk64") { s } else { 0 };
        let s_scan = if use_case("q38_gdn_wy_scan_chunk64") { s } else { 0 };
        let s_ng = if use_case("q38_gdn_wy_norm_gate") { s } else { 0 };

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

        if use_case("q38_gdn_wy_prep_chunk64") {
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
        } else if !short {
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

        if use_case("q38_gdn_wy_scan_chunk64") {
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
        } else if !short && use_case("q38_gdn_wy_norm_gate") {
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

        if use_case("q38_gdn_wy_norm_gate") {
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

        if !short && use_case("q38_gdn_wy_norm_gate") {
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
    if use_case(name) {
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
            (324, 1),
            320,
            &mut kargs![pdw, pdsc, pdbi, piw, pisc, pibi, px, plo, pinj, has_inj],
        )?;
        if !short {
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
            for i in 0..320 {
                if lr[i].is_finite() {
                    assert_eq!(lf[i].to_bits(), lr[i].to_bits(), "hc_down_fast 0-ULP mismatch at {i}");
                }
            }
            for i in 0..4 {
                if inr[i].is_finite() {
                    assert_eq!(inf[i].to_bits(), inr[i].to_bits(), "hc_inj_fast 0-ULP mismatch at {i}");
                }
            }
        }
    }

    // 7. `q38_bf16_router_512_fast` (`0-ULP` bitwise parity vs `q38_bf16_router_512`!)
    let name = "q38_bf16_router_512_fast";
    if use_case(name) {
        let w = DeviceBuf::from_host_bytes(ctx, &0x3c003e00u32.to_le_bytes().repeat(512 * 1280))?;
        let x = floats(ctx, rng, Q38_D - s * 4)?;
        let out_fast = zeros(ctx, 512 * 4)?;
        let (mut pw, mut px, mut po) = (w.ptr, x.ptr, out_fast.ptr);
        run(ctx, m, name, (128, 1), 128, &mut kargs![pw, px, po])?;
        if !short {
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
            for i in 0..512 {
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
        if !use_case(name) {
            continue;
        }
        let down = name.ends_with("down_wide64");
        let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
        let gpu = zeros(ctx, rec)?;
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if i == 0 { 0 } else { t as i32 })
                .collect::<Vec<_>>(),
        )?;
        let pairs = ints(
            ctx,
            &(0..t).map(|i| ((i << 8) | 9) as i32).collect::<Vec<_>>(),
        )?;
        let x = zeros(ctx, t * if down { 11 * 640 } else { 2560 } * 2)?;
        let wts = zeros(ctx, t * 11 * 4)?;
        let out = zeros(ctx, (t - s) * 11 * if down { 2560 } else { 640 } * 4)?;
        let shared_rows = if down { 2560 } else { 1281 };
        let cols = if down { 640 } else { 2560 };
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
        let grid = (if down { 80 } else { 20 }, 512 + (t as u32).div_ceil(64));
        if down {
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
    if use_case(name) {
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
        if !use_case(name) {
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
        let shared_rows = if down { 2560 } else { 1281 };
        let cols = if down { 640 } else { 2560 };
        let sw = zeros(ctx, shared_rows * cols / 2)?;
        let sc = zeros(ctx, shared_rows * cols / 32 * 2)?;
        let bi = zeros(ctx, shared_rows * cols / 32 * 2)?;
        let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
            (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
        let (mut psw, mut psc, mut pbi, mut po, mut pp, mut pa, mut bc) =
            (sw.ptr, sc.ptr, bi.ptr, eoff.ptr, epairs.ptr, eact.ptr, b as i32);
        let grid_y = (b * 10 + 1) as u32;
        if down {
            let act11 = floats(ctx, rng, b * 11 * 640)?;
            let wts = floats(ctx, rng, b * 11)?;
            let dpart = zeros(ctx, (b * 11 * 2560 - s * 4) * 4)?;
            let (mut px, mut pw, mut py) = (act11.ptr, wts.ptr, dpart.ptr);
            run(
                ctx,
                m,
                name,
                (40, grid_y),
                256,
                &mut kargs![a, zlo, zhi, bases, psw, psc, pbi, px, po, pp, pa, pw, bc, py],
            )?;
        } else {
            let x = floats(ctx, rng, b * 2560)?;
            let wts = zeros(ctx, b * 11 * 4)?;
            let act11 = zeros(ctx, (b * 11 * 640 - s * 4) * 4)?;
            let (mut px, mut pw, mut py) = (x.ptr, wts.ptr, act11.ptr);
            run(
                ctx,
                m,
                name,
                (80, grid_y),
                512,
                &mut kargs![
                    a, zlo, zhi, uw, ulo, uhi, bases, psw, psc, pbi, px, po, pp, pa, bc, pw, py
                ],
            )?;
        }
    }

    // 13, 14 & 15. `q38_moe_build_tiles_wide` & `tile64` (`Block 128`)
    let t_tile = 180usize;
    if use_case("q38_moe_build_tiles_wide")
        || use_case("q38_moe_prefill_tc_z24_up_tile64")
        || use_case("q38_moe_prefill_tc_z24_down_tile64")
    {
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if i == 0 { 0 } else if i == 1 { 150 } else { t_tile as i32 })
                .collect::<Vec<_>>(),
        )?;
        if use_case("q38_moe_build_tiles_wide") {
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
            if !use_case(name) {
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
            let x = zeros(ctx, t_tile * if down { 10 * 640 } else { 2560 } * 2)?;
            let wts = zeros(ctx, t_tile * 11 * 4)?;
            let out = zeros(ctx, (t_tile - s) * 10 * if down { 1280 * 2 } else { 640 * 2 })?;
            let table = DeviceBuf::from_host_bytes(ctx, &gpu.ptr.to_le_bytes().repeat(512))?;
            let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
                (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
            let (mut px, mut pp, mut pw, mut py) = (x.ptr, pairs.ptr, wts.ptr, out.ptr);
            let grid = (if down { 40 } else { 20 }, max_tiles as u32);
            if down {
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
    if use_case("q38_moe_sh_swiglu_pack") {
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
    if use_case("q38_moe_combine10_sh_batch") {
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
        if !use_case(name) {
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
        let m_tile = if is_64 { 64 } else { 128 };
        let blk = if is_64 { 256 } else { 512 };
        let smem = if is_64 { 0 } else { 49_152 };
        run_smem(
            ctx,
            m,
            name,
            ((rows as u32).div_ceil(128), (tokens as u32).div_ceil(m_tile)),
            blk,
            smem,
            &mut kargs![px, pw, py, pinj, nt, nr, nc, st, post],
        )?;
        if !short {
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
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "{name} 0-ULP mismatch at {i}"
                );
            }
        }
    }

    // 16b. `q38_gr_up_mix_packed64`
    if use_case("q38_gr_up_mix_packed64") {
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
    if use_case(name) {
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
        if !short {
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
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "gr_up_mix_tc_wide64 0-ULP mismatch at {i}"
                );
            }
        }
    }

    // 17 & 18. `q38_ple_prep_wide` & `q38_ple_conv_wide` (`0-ULP` parity vs `q38_ple_inject_seq_b`!)
    if use_case("q38_ple_prep_wide") || use_case("q38_ple_conv_wide") {
        let b = 12usize;
        let hc_init = floats(ctx, rng, b * 10_240)?;
        let kv_b = floats(ctx, rng, b * 12_800)?;
        let nk = floats(ctx, rng, 10_240)?;
        let nq = floats(ctx, rng, 10_240)?;
        let nc = floats(ctx, rng, 10_240)?;
        let cw = floats(ctx, rng, 4 * 10_240)?;
        let h9_init = floats(ctx, rng, 9 * 10_240)?;
        let pos_p = ints(ctx, &[17])?;

        if use_case("q38_ple_prep_wide") {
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

        if use_case("q38_ple_conv_wide") {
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

            if !short {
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
                for i in 0..got_hc.len() {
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
                for i in 0..got_h9.len() {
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
    if use_case(name) {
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
        if !short {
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
            for i in 0..rows {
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
        if !use_case(name) {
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
        if is_write {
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
    if use_case("q38_prefill_quant_i8") {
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
    if use_case("q38_prefill_unpack_w_i8") {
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
        if !use_case(name) {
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
        let m_tile = if is_64 { 64 } else { 128 };
        let blk = if is_64 { 256 } else { 512 };
        let smem = if is_64 { 0 } else { 52_224 };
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
        if !use_case(name) {
            continue;
        }
        let t_tile = 180usize;
        let max_tiles = 512 + (10 * t_tile).div_ceil(112);
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if i == 0 { 0 } else if i == 1 { 150 } else { t_tile as i32 })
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
        if down {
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

    Ok(())
}
