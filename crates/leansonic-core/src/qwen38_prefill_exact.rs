// Test fixtures for the wide prompt kernels inspired by Basalt (jesdga95/basalt,
// MIT) and Strata (Niko1221/Strata, MIT). Included in the exact-size harness.
const WIDE_KERNELS: &[&str] = &[
    "q38_prefill_pack_fp16",
    "q38_prefill_unpack_weights",
    "q38_prefill_packed_gemm",
    "q38_prefill_dense_tc_q4",
    "q38_prefill_dense_tc_q8",
    "q38_prefill_router_tc",
    "q38_moe_build_plan_wide",
    "q38_gdn_conv_silu_wide",
    "q38_gr_norm_rs_batch",
    "q38_gr_write_norm_rs_batch",
    "q38_gr_down_inj_tc",
    "q38_gr_up_mix_tc",
    "q38_moe_prefill_tc_z24_up",
    "q38_moe_prefill_tc_z24_down",
];

fn wide_cases(ctx: &Arc<CudaContextHandle>, m: CUmodule, short: bool) -> Result<(), String> {
    let chosen = only();
    let use_case = |name: &str| chosen.as_ref().is_none_or(|s| s == name);
    let alloc = |bytes: usize| zeros(ctx, bytes);
    let upload = |values: &[f32]| DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(values));
    let s = usize::from(short);
    let name = "q38_prefill_pack_fp16";
    if use_case(name) {
        let n = 259usize;
        let input = upload(&[1.0, -2.0, 0.5, -0.25].repeat(n))?;
        let output = alloc((n - s * 2) * 8)?;
        let (mut x, mut y, mut nv) = (input.ptr, output.ptr, n as i32);
        let mut rs = 0u64;
        let mut gamma = 0u64;
        run(ctx, m, name, (2, 1), 256, &mut kargs![x, y, nv, rs, gamma])?;
        if !short {
            let mut bits = vec![0.0; n * 2];
            output.copy_to_host_f32(&mut bits)?;
            for pair in bits.as_chunks::<2>().0 {
                assert_eq!(
                    [pair[0].to_bits(), pair[1].to_bits()],
                    [0xc0003c00, 0xb4003800]
                );
            }
        }
    }
    // All fixture weights and inputs belong to this exact FP16 alphabet.
    let half =
        |v: i32| -> u16 { [0xc200, 0xc000, 0xbc00, 0, 0x3c00, 0x4000, 0x4200][(v + 3) as usize] };
    let name = "q38_prefill_unpack_weights";
    if use_case(name) {
        let groups = 70usize;
        for bits in [4, 8, 16] {
            let vals: Vec<i32> = (0..groups * 32)
                .map(|i| {
                    if bits == 4 {
                        (i % 4) as i32
                    } else {
                        (i % 7) as i32 - 3
                    }
                })
                .collect();
            let bytes: Vec<u8> = match bits {
                4 => vals
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|z| (z[0] | (z[1] << 4)) as u8)
                    .collect(),
                8 => vals.iter().map(|&z| z as u8).collect(),
                _ => vals
                    .iter()
                    .flat_map(|&v| (((v as f32).to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            };
            let w = DeviceBuf::from_host_bytes(ctx, &bytes)?;
            let scale = DeviceBuf::from_host_bytes(ctx, &0x3f80u16.to_le_bytes().repeat(groups))?;
            let bias = alloc(groups * 2)?;
            let dst = alloc((groups - s) * 32 * 2)?;
            let (mut wp, mut sc, mut bi, mut out, mut count) = (
                w.ptr,
                if bits == 16 { 0 } else { scale.ptr },
                if bits == 4 { bias.ptr } else { 0 },
                dst.ptr,
                groups as i32,
            );
            run(
                ctx,
                m,
                name,
                (2, 1),
                256,
                &mut kargs![wp, sc, bi, out, count],
            )?;
            if !short {
                let mut words = vec![0.; groups * 16];
                dst.copy_to_host_f32(&mut words)?;
                for (i, word) in words.into_iter().enumerate() {
                    assert_eq!(
                        word.to_bits(),
                        u32::from(half(vals[i * 2])) | u32::from(half(vals[i * 2 + 1])) << 16
                    );
                }
            }
        }
    }
    let name = "q38_prefill_packed_gemm";
    if use_case(name) {
        let (t, r, c, stride) = (67usize, 72usize, 96usize, 76usize);
        let values = |n: usize, period: usize| {
            (0..n)
                .map(|i| ((i + i / period) % 7) as i32 - 3)
                .collect::<Vec<_>>()
        };
        let xs = values(t * c, c);
        let ws = values(r * c, c / 2);
        let pack = |v: &[i32]| {
            v.iter()
                .flat_map(|&i| half(i).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let x = DeviceBuf::from_host_bytes(ctx, &pack(&xs))?;
        let w = DeviceBuf::from_host_bytes(ctx, &pack(&ws))?;
        let y = alloc((t - s) * stride * 4)?;
        for post in [0i32, 1] {
            let (mut xp, mut wp, mut yp, mut nt, mut nr, mut nc, mut st, mut act) = (
                x.ptr,
                w.ptr,
                y.ptr,
                t as i32,
                r as i32,
                c as i32,
                stride as i32,
                post,
            );
            run(
                ctx,
                m,
                name,
                (2, 2),
                128,
                &mut kargs![xp, wp, yp, nt, nr, nc, st, act],
            )?;
            if !short {
                let mut out = vec![0.; t * stride];
                y.copy_to_host_f32(&mut out)?;
                for i in 0..t {
                    for j in 0..r {
                        let dot = (0..c).map(|k| xs[i * c + k] * ws[j * c + k]).sum::<i32>() as f32;
                        let z = dot * 0.25;
                        let expected = if post == 0 {
                            dot
                        } else {
                            z / (1. + (-z).exp())
                        };
                        assert!((out[i * stride + j] - expected).abs() < 1e-5);
                    }
                    assert!(out[i * stride + r..(i + 1) * stride]
                        .iter()
                        .all(|&v| v == 0.));
                }
            }
        }
    }
    for (name, bits) in [
        ("q38_prefill_dense_tc_q4", 4),
        ("q38_prefill_dense_tc_q8", 8),
        ("q38_prefill_router_tc", 16),
    ] {
        if !use_case(name) {
            continue;
        }
        let (t, r, c) = if bits == 16 {
            (67, 512, 2560)
        } else {
            (67, 72, 192)
        };
        let wv: Vec<u8> = (0..r * c * bits / 8)
            .map(|i| ((i * 23 + 53) % 256) as u8)
            .collect();
        let bf: Vec<u8> = (0..r * c)
            .flat_map(|i| ((i % 9) as f32 - 4.).to_bits().to_le_bytes()[2..].to_vec())
            .collect();
        let weight = DeviceBuf::from_host_bytes(ctx, if bits == 16 { &bf } else { &wv })?;
        let sc = DeviceBuf::from_host_bytes(ctx, &0x3f80u16.to_le_bytes().repeat(r * c / 32))?;
        let bi = alloc(r * c / 32 * 2)?;
        let xs: Vec<f32> = (0..t * c).map(|i| ((i + i / c) % 7) as f32 - 3.).collect();
        let x = upload(&xs)?;
        let out = alloc((t - s) * r * 4)?;
        let (mut wp, mut sp, mut bp, mut xp, mut yp, mut nr, mut nc, mut nt) = (
            weight.ptr, sc.ptr, bi.ptr, x.ptr, out.ptr, r as i32, c as i32, t as i32,
        );
        let grid = ((r as u32).div_ceil(64), (t as u32).div_ceil(32));
        match bits {
            4 => run(
                ctx,
                m,
                name,
                grid,
                128,
                &mut kargs![wp, sp, bp, xp, yp, nr, nc, nt],
            )?,
            8 => run(
                ctx,
                m,
                name,
                grid,
                128,
                &mut kargs![wp, sp, xp, yp, nr, nc, nt],
            )?,
            _ => run(ctx, m, name, grid, 128, &mut kargs![wp, xp, yp, nt])?,
        }
        if !short {
            let mut out_cpu = vec![0.; t * r];
            out.copy_to_host_f32(&mut out_cpu)?;
            for token in [0, 15, 16, 31, 32, t - 1] {
                for row in 0..r {
                    let expected = (0..c)
                        .map(|k| {
                            let i = row * c + k;
                            let w = match bits {
                                4 => ((wv[i / 2] >> (4 * (i % 2))) & 15) as f32,
                                8 => (wv[i] as i8) as f32,
                                _ => (i % 9) as f32 - 4.,
                            };
                            w * xs[token * c + k]
                        })
                        .sum::<f32>();
                    assert_eq!(out_cpu[token * r + row], expected, "{name} {token}:{row}");
                }
            }
        }
    }
    let name = "q38_moe_build_plan_wide";
    if use_case(name) {
        let n = 2048usize;
        let values: Vec<i32> = (0..n * 10)
            .map(|i| ((i * 41 + i / 10) % 512) as i32)
            .collect();
        let ids = ints(ctx, &values)?;
        let offsets = alloc(513 * 4)?;
        let pairs = alloc((n - s) * 10 * 4)?;
        let (mut x, mut n_arg, mut o, mut p) = (ids.ptr, n as i32, offsets.ptr, pairs.ptr);
        run(ctx, m, name, (1, 1), 512, &mut kargs![x, n_arg, o, p])?;
        if !short {
            let mut off = vec![0.; 513];
            offsets.copy_to_host_f32(&mut off)?;
            let mut pairs_cpu = vec![0.; n * 10];
            pairs.copy_to_host_f32(&mut pairs_cpu)?;
            assert_eq!(off[0].to_bits(), 0);
            assert_eq!(off[512].to_bits() as usize, n * 10);
            let mut seen = vec![false; n * 10];
            for e in 0..512 {
                for &packed in &pairs_cpu[off[e].to_bits() as usize..off[e + 1].to_bits() as usize]
                {
                    let id = packed.to_bits() as usize;
                    let i = (id >> 8) * 10 + (id & 255);
                    assert!((id & 255) < 10 && values[i] == e as i32 && !seen[i]);
                    seen[i] = true;
                }
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }
    let t = 67usize;
    let name = "q38_gdn_conv_silu_wide";
    if use_case(name) {
        // Distinct history and token rows exercise the first tile and the
        // three-token tail, including a final tile shorter than eight rows.
        let sample = |i: usize| (i % 19) as f32 / 16.0 - 0.5;
        let xs: Vec<_> = (0..t * 16480).map(sample).collect();
        let history: Vec<_> = (0..3 * Q38_HC_D).map(|i| -sample(i)).collect();
        let x = upload(&xs)?;
        let weights = upload(&[0.25, -0.5, 0.75, 1.].repeat(Q38_HC_D))?;
        let hist = upload(&history)?;
        let y = alloc((t - s) * Q38_HC_D * 4)?;
        let next = alloc(Q38_HC_D * 3 * 4)?;
        let (mut xp, mut w, mut h, mut yp, mut n, mut rows) =
            (x.ptr, weights.ptr, hist.ptr, y.ptr, next.ptr, t as i32);
        run(
            ctx,
            m,
            name,
            (40, (t as u32).div_ceil(8)),
            256,
            &mut kargs![xp, w, h, yp, n, rows],
        )?;
        if !short {
            let mut output = vec![0.; t * Q38_HC_D];
            y.copy_to_host_f32(&mut output)?;
            let mut tail = vec![0.; 3 * Q38_HC_D];
            next.copy_to_host_f32(&mut tail)?;
            for c in 0..Q38_HC_D {
                let mut prev = [history[c * 3], history[c * 3 + 1], history[c * 3 + 2]];
                for row in 0..t {
                    let value = xs[row * 16480 + c];
                    let sum = 0.25 * prev[0] - 0.5 * prev[1] + 0.75 * prev[2] + value;
                    let expected = sum / (1.0 + (-sum).exp());
                    assert!((output[row * Q38_HC_D + c] - expected).abs() < 1e-6);
                    prev = [prev[1], prev[2], value];
                }
                assert_eq!(&tail[c * 3..c * 3 + 3], &prev);
            }
        }
    }
    for name in [
        "q38_gr_norm_rs_batch",
        "q38_gr_write_norm_rs_batch",
        "q38_gr_down_inj_tc",
        "q38_gr_up_mix_tc",
    ] {
        if !use_case(name) {
            continue;
        }
        let hc = alloc(t * Q38_HC_D * 4)?;
        let gam = alloc(Q38_HC_D * 4)?;
        let rs = alloc((t - s * usize::from(name.contains("norm_rs"))) * 4 * 4)?;
        let low = alloc((t - s * usize::from(name == "q38_gr_down_inj_tc")) * 320 * 4)?;
        let inj = alloc(t * 4 * 4)?;
        let br = alloc((t - s * usize::from(name == "q38_gr_up_mix_tc")) * Q38_D * 4)?;
        let (mut h, mut r, mut g, mut l, mut i, mut b, mut n) =
            (hc.ptr, rs.ptr, gam.ptr, low.ptr, inj.ptr, br.ptr, t as i32);
        match name {
            "q38_gr_norm_rs_batch" => run(ctx, m, name, (4, t as u32), 256, &mut kargs![h, r])?,
            "q38_gr_write_norm_rs_batch" => {
                run(ctx, m, name, (4, t as u32), 256, &mut kargs![h, b, i, r])?
            }
            _ => {
                let down = name == "q38_gr_down_inj_tc";
                let mat = 320 * Q38_HC_D;
                for q8 in [false, true] {
                    let weights = alloc(if q8 { mat } else { mat / 2 })?;
                    let scale = alloc(mat / 32 * 2)?;
                    let bias = alloc(mat / 32 * 2)?;
                    let (mut w, mut sc, mut bi, mut nr) = (
                        weights.ptr,
                        scale.ptr,
                        if q8 { 0 } else { bias.ptr },
                        320i32,
                    );
                    if down {
                        run(
                            ctx,
                            m,
                            name,
                            (5, (t as u32).div_ceil(32)),
                            128,
                            &mut kargs![w, sc, bi, h, r, g, l, nr, n],
                        )?;
                    } else {
                        run(
                            ctx,
                            m,
                            name,
                            (320, (t as u32).div_ceil(16)),
                            128,
                            &mut kargs![w, sc, bi, l, h, r, g, b, n],
                        )?;
                    }
                }
            }
        }
    }
    for name in ["q38_moe_prefill_tc_z24_up", "q38_moe_prefill_tc_z24_down"] {
        if !use_case(name) {
            continue;
        }
        let down = name.ends_with("down");
        let rec = SW_Z24_PROJ_BYTES / Q38_EXP;
        let gpu = alloc(rec)?;
        let host = PinnedHostBuf::alloc_zeroed(ctx, rec)?;
        let offsets = ints(
            ctx,
            &(0..=512)
                .map(|i| if i == 512 { t as i32 } else { 0 })
                .collect::<Vec<_>>(),
        )?;
        let pairs = ints(
            ctx,
            &(0..t).map(|i| ((i << 8) | 9) as i32).collect::<Vec<_>>(),
        )?;
        let x = alloc(t * if down { 11 * 640 } else { 2560 } * 2)?;
        let wts = alloc(t * 11 * 4)?;
        let out = alloc((t - s) * 11 * if down { 2560 } else { 640 } * 4)?;
        let shared_rows = if down { 2560 } else { 1281 };
        let cols = if down { 640 } else { 2560 };
        for q8 in [false, true] {
            let sw = alloc(shared_rows * cols / if q8 { 1 } else { 2 })?;
            let sc = alloc(shared_rows * cols / 32 * 2)?;
            let bi = alloc(shared_rows * cols / 32 * 2)?;
            for addr in [gpu.ptr, host.dev_ptr] {
                let table = DeviceBuf::from_host_bytes(ctx, &addr.to_le_bytes().repeat(512))?;
                let (mut a, mut zlo, mut zhi, mut uw, mut ulo, mut uhi, mut bases) =
                    (table.ptr, 0u64, 0u64, table.ptr, 0u64, 0u64, 0u32);
                let (mut sw, mut sc, mut bi, mut x, mut o, mut p, mut w, mut n, mut y) = (
                    sw.ptr,
                    sc.ptr,
                    if q8 { 0 } else { bi.ptr },
                    x.ptr,
                    offsets.ptr,
                    pairs.ptr,
                    wts.ptr,
                    t as i32,
                    out.ptr,
                );
                let grid = (if down { 80 } else { 20 }, 512 + (t as u32).div_ceil(16));
                if down {
                    run(
                        ctx,
                        m,
                        name,
                        grid,
                        128,
                        &mut kargs![a, zlo, zhi, bases, sw, sc, bi, x, o, p, w, n, y],
                    )?;
                } else {
                    run(
                        ctx,
                        m,
                        name,
                        grid,
                        128,
                        &mut kargs![a, zlo, zhi, uw, ulo, uhi, bases, sw, sc, bi, x, o, p, n, w, y],
                    )?;
                }
            }
        }
    }
    Ok(())
}
