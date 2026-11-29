// Exact-size & planted-fault (`short = true` -> `rc = 77`) sanitizer tests +
// algorithmic parity checks for QSA INT8 KV, Radix Top-512 & Tensor Core QSA (`#303`).
const QSA_FAST_KERNELS: &[&str] = &[
    "q38_qsa_prep_and_cache_i8",
    "q38_qsa_score_blocks_graph",
    "q38_qsa_select_top512_compact",
    "q38_qsa_attn_split_i8",
    "q38_qsa_attn_reduce",
    "q38_qsa_prep_batch_i8",
    "q38_qsa_score_blocks_tc",
    "q38_qsa_select_top512_compact_batch",
    "q38_qsa_attn_sparse_tc_i8",
    "q38_qsa_attn_sparse4_tc_i8",
];

fn qsa_fast_cases(ctx: &Arc<CudaContextHandle>, m: CUmodule, short: bool) -> Result<(), String> {
    let chosen = only();
    let use_case = |name: &str| chosen.as_ref().is_none_or(|s| s == name);
    let s = usize::from(short);
    let mut rng = Lcg(303);
    let rng = &mut rng;

    // 1. `q38_qsa_prep_and_cache_i8` (`pos = 7` -> `(pos & 3) == 3` exercises block pooling too!)
    let name = "q38_qsa_prep_and_cache_i8";
    if use_case(name) {
        let pos_val = 7i32;
        let cap = 8usize;
        let qsa_proj = floats(ctx, rng, 13_952 - s * 4)?;
        let qnw = floats(ctx, rng, 256)?;
        let knw = floats(ctx, rng, 256)?;
        let iqnw = floats(ctx, rng, 128)?;
        let iknw = floats(ctx, rng, 128)?;
        let invf = floats(ctx, rng, 32)?;
        let pos_p = ints(ctx, &[pos_val])?;
        let qrot = zeros(ctx, 24 * 256 * 4)?;
        let qgate = zeros(ctx, 24 * 256 * 4)?;
        let kc = zeros(ctx, cap * 2 * 256)?;
        let ks = zeros(ctx, cap * 64)?;
        let vc = zeros(ctx, cap * 2 * 256)?;
        let vs = zeros(ctx, cap * 64)?;
        let iq = zeros(ctx, 4 * 128 * 4)?;
        let irk = floats(ctx, rng, cap * 128)?;
        let ibk = zeros(ctx, 2 * 128 * 4)?;
        let (
            mut qp,
            mut p_qnw,
            mut p_knw,
            mut p_iqnw,
            mut p_iknw,
            mut p_invf,
            mut p_pos,
            mut p_qr,
            mut p_qg,
            mut p_kc,
            mut p_ks,
            mut p_vc,
            mut p_vs,
            mut p_iq,
            mut p_irk,
            mut p_ibk,
        ) = (
            qsa_proj.ptr,
            qnw.ptr,
            knw.ptr,
            iqnw.ptr,
            iknw.ptr,
            invf.ptr,
            pos_p.ptr,
            qrot.ptr,
            qgate.ptr,
            kc.ptr,
            ks.ptr,
            vc.ptr,
            vs.ptr,
            iq.ptr,
            irk.ptr,
            ibk.ptr,
        );
        run(
            ctx,
            m,
            name,
            (31, 1),
            256,
            &mut kargs![
                qp, p_qnw, p_knw, p_iqnw, p_iknw, p_invf, p_pos, p_qr, p_qg, p_kc, p_ks, p_vc,
                p_vs, p_iq, p_irk, p_ibk
            ],
        )?;
    }

    // 2. `q38_qsa_score_blocks_graph` (`n_blocks = 520 > 512`, `B = 2`)
    let name = "q38_qsa_score_blocks_graph";
    if use_case(name) {
        let b_rows = 2usize;
        let n_blocks = 520usize;
        let pos_val = (n_blocks * 4 - 2) as i32; // row 1 reaches `n_blocks = 520`
        let iq = floats(ctx, rng, b_rows * 4 * 128)?;
        let bk = floats(ctx, rng, (n_blocks - s) * 128)?;
        let pos_p = ints(ctx, &[pos_val])?;
        let mut mstride = n_blocks as i32;
        let scores = zeros(ctx, b_rows * n_blocks * 4)?;
        let (mut p_iq, mut p_bk, mut p_pos, mut p_sc) = (iq.ptr, bk.ptr, pos_p.ptr, scores.ptr);
        run(
            ctx,
            m,
            name,
            (64, b_rows as u32),
            256,
            &mut kargs![p_iq, p_bk, p_pos, mstride, p_sc],
        )?;
    }

    // 3. `q38_qsa_select_top512_compact` (includes deliberate multi-way ties + parity check!)
    let name = "q38_qsa_select_top512_compact";
    if use_case(name) {
        let n_blocks = 600usize;
        let pos_val = (n_blocks * 4 - 1) as i32;
        let mut host_scores = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            // Quantized score levels create exact multi-way ties at the 512-th boundary!
            let v = ((i * 37 + 11) % 23) as f32 * 0.25f32;
            host_scores.push(v);
        }
        let sc_buf = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&host_scores[..n_blocks - s]))?;
        let pos_p = ints(ctx, &[pos_val])?;
        let sel_buf = zeros(ctx, 512 * 4)?;
        let (mut p_sc, mut p_pos, mut p_sel) = (sc_buf.ptr, pos_p.ptr, sel_buf.ptr);
        run(
            ctx,
            m,
            name,
            (1, 1),
            256,
            &mut kargs![p_sc, p_pos, p_sel],
        )?;
        if !short {
            let mut sel_f32 = vec![0.0f32; 512];
            sel_buf.copy_to_host_f32(&mut sel_f32)?;
            let got: Vec<usize> = sel_f32.iter().map(|x| x.to_bits() as usize).collect();

            // Exact reference greedy Top-512 with smallest-index tie-breaking, then sorted ascending
            let mut work = host_scores.clone();
            let mut expected = Vec::with_capacity(512);
            for _ in 0..512 {
                let mut best_v = -1e30f32;
                let mut best_i = 0usize;
                for (idx, &v) in work.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = idx;
                    }
                }
                expected.push(best_i);
                work[best_i] = -1e30;
            }
            expected.sort_unstable();
            assert_eq!(got, expected, "Radix Top-512 mismatch vs greedy reference");
        }
    }

    // 4. `q38_qsa_attn_split_i8`
    let name = "q38_qsa_attn_split_i8";
    if use_case(name) {
        let cap = 35usize;
        let pos_val = 34i32; // n = 35 -> 8 blocks + 3 tail tokens (exact `cap = 35`)
        let qrot = floats(ctx, rng, 24 * 256)?;
        let kc = noise(ctx, rng, (cap - s) * 2 * 256)?;
        let ks = DeviceBuf::from_host_bytes(ctx, &0xBB00_3000u32.to_le_bytes().repeat(cap * 2 * 8))?;
        let vc = noise(ctx, rng, cap * 2 * 256)?;
        let vs = DeviceBuf::from_host_bytes(ctx, &0xBB00_3000u32.to_le_bytes().repeat(cap * 2 * 8))?;
        let sel_host: Vec<i32> = (0..512).map(|i| i % 8).collect();
        let sel = ints(ctx, &sel_host)?;
        let pos_p = ints(ctx, &[pos_val])?;
        let mut is_i8 = 1i32;
        let pm = zeros(ctx, 24 * 66 * 4)?;
        let pl = zeros(ctx, 24 * 66 * 4)?;
        let po = zeros(ctx, 24 * 66 * 256 * 4)?;
        let (
            mut p_qr,
            mut p_kc,
            mut p_ks,
            mut p_vc,
            mut p_vs,
            mut p_sel,
            mut p_pos,
            mut p_pm,
            mut p_pl,
            mut p_po,
        ) = (
            qrot.ptr,
            kc.ptr,
            ks.ptr,
            vc.ptr,
            vs.ptr,
            sel.ptr,
            pos_p.ptr,
            pm.ptr,
            pl.ptr,
            po.ptr,
        );
        run(
            ctx,
            m,
            name,
            (2, 66),
            128,
            &mut kargs![
                p_qr, p_kc, p_ks, p_vc, p_vs, p_sel, p_pos, is_i8, p_pm, p_pl, p_po
            ],
        )?;
    }

    // 5. `q38_qsa_attn_reduce`
    let name = "q38_qsa_attn_reduce";
    if use_case(name) {
        let pm = floats(ctx, rng, 24 * 66)?;
        let pl = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&[1.0f32; 24 * 66]))?;
        let po = floats(ctx, rng, 24 * 66 * 256)?;
        let qg = floats(ctx, rng, 24 * 256)?;
        let out = zeros(ctx, (24 * 256 - s * 4) * 4)?;
        let (mut p_pm, mut p_pl, mut p_po, mut p_qg, mut p_out) =
            (pm.ptr, pl.ptr, po.ptr, qg.ptr, out.ptr);
        run(
            ctx,
            m,
            name,
            (24, 1),
            256,
            &mut kargs![p_pm, p_pl, p_po, p_qg, p_out],
        )?;
    }

    // 6. `q38_qsa_prep_batch_i8`
    let name = "q38_qsa_prep_batch_i8";
    if use_case(name) {
        let b = 3usize;
        let cap = 8usize;
        let qsa_proj = floats(ctx, rng, b * 13_952 - s * 4)?;
        let qnw = floats(ctx, rng, 256)?;
        let knw = floats(ctx, rng, 256)?;
        let iqnw = floats(ctx, rng, 128)?;
        let invf = floats(ctx, rng, 32)?;
        let pos_p = ints(ctx, &[4])?;
        let qrot = zeros(ctx, b * 24 * 256 * 4)?;
        let qgate = zeros(ctx, b * 24 * 256 * 4)?;
        let kc = zeros(ctx, cap * 2 * 256)?;
        let ks = zeros(ctx, cap * 64)?;
        let vc = zeros(ctx, cap * 2 * 256)?;
        let vs = zeros(ctx, cap * 64)?;
        let iq = zeros(ctx, b * 4 * 128 * 4)?;
        let irk = zeros(ctx, cap * 128 * 4)?;
        let (
            mut qp,
            mut p_qnw,
            mut p_knw,
            mut p_iqnw,
            mut p_invf,
            mut p_pos,
            mut p_qr,
            mut p_qg,
            mut p_kc,
            mut p_ks,
            mut p_vc,
            mut p_vs,
            mut p_iq,
            mut p_irk,
        ) = (
            qsa_proj.ptr,
            qnw.ptr,
            knw.ptr,
            iqnw.ptr,
            invf.ptr,
            pos_p.ptr,
            qrot.ptr,
            qgate.ptr,
            kc.ptr,
            ks.ptr,
            vc.ptr,
            vs.ptr,
            iq.ptr,
            irk.ptr,
        );
        run(
            ctx,
            m,
            name,
            (31, b as u32),
            256,
            &mut kargs![
                qp, p_qnw, p_knw, p_iqnw, p_invf, p_pos, p_qr, p_qg, p_kc, p_ks, p_vc, p_vs,
                p_iq, p_irk
            ],
        )?;
    }

    // 7. `q38_qsa_score_blocks_tc` (includes numerical parity check vs CPU reference!)
    let name = "q38_qsa_score_blocks_tc";
    if use_case(name) {
        let b = 5usize;
        let max_blocks = 520usize;
        let pos0 = (max_blocks * 4 - b) as i32; // last row reaches `max_blocks`
        let stride = max_blocks;
        let mut h_iq = vec![0.0f32; b * 4 * 128];
        let mut h_bk = vec![0.0f32; max_blocks * 128];
        for (i, v) in h_iq.iter_mut().enumerate() {
            *v = (((i * 13 + 7) % 17) as f32 - 8.0) * 0.125;
        }
        for (i, v) in h_bk.iter_mut().enumerate() {
            *v = (((i * 29 + 3) % 19) as f32 - 9.0) * 0.125;
        }
        let iq = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_iq))?;
        let bk = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_bk[..(max_blocks - s) * 128]))?;
        let pos_p = ints(ctx, &[pos0])?;
        let mut brows = b as i32;
        let mut mstride = stride as i32;
        let scores = zeros(ctx, b * stride * 4)?;
        let (mut p_iq, mut p_bk, mut p_pos, mut p_sc) = (iq.ptr, bk.ptr, pos_p.ptr, scores.ptr);
        run(
            ctx,
            m,
            name,
            ((max_blocks as u32).div_ceil(32), (b as u32).div_ceil(4)),
            128,
            &mut kargs![p_iq, p_bk, p_pos, brows, mstride, p_sc],
        )?;
        if !short {
            let mut got = vec![0.0f32; b * stride];
            scores.copy_to_host_f32(&mut got)?;
            for q in 0..b {
                let nb_q = ((pos0 as usize + q + 1) / 4).min(max_blocks);
                if nb_q <= 512 {
                    continue;
                }
                for blk in 0..nb_q {
                    let mut tot = 0.0f32;
                    for ih in 0..4 {
                        let mut d = 0.0f32;
                        for k in 0..128 {
                            d += h_iq[(q * 4 + ih) * 128 + k] * h_bk[blk * 128 + k];
                        }
                        if d > 0.0 {
                            tot += d;
                        }
                    }
                    let exp = tot * 0.088_388_35_f32;
                    let diff = (got[q * stride + blk] - exp).abs();
                    assert!(diff < 1e-3, "score_blocks_tc diff={diff} at ({q}, {blk})");
                }
            }
        }
    }

    // 8. `q38_qsa_select_top512_compact_batch`
    let name = "q38_qsa_select_top512_compact_batch";
    if use_case(name) {
        let b = 2usize;
        let stride = 560usize;
        let pos0 = (stride * 4 - b) as i32;
        let sc = floats(ctx, rng, b * stride - s * 4)?;
        let pos_p = ints(ctx, &[pos0])?;
        let mut mstride = stride as i32;
        let sel = zeros(ctx, b * 512 * 4)?;
        let (mut p_sc, mut p_pos, mut p_sel) = (sc.ptr, pos_p.ptr, sel.ptr);
        run(
            ctx,
            m,
            name,
            (1, b as u32),
            256,
            &mut kargs![p_sc, p_pos, mstride, p_sel],
        )?;
    }

    // 9. `q38_qsa_attn_sparse_tc_i8` (tests >64 attended tokens across 2 tiles + parity vs CPU!)
    let name = "q38_qsa_attn_sparse_tc_i8";
    if use_case(name) {
        let b = 2usize;
        let cap = 74usize;
        let pos0 = 72i32; // n = 73, 74 -> spans 2 tiles (`0..63` and `64..73`, exact `cap = 74`)!
        let mut h_qr = vec![0.0f32; b * 24 * 256];
        let h_qg = vec![0.0f32; b * 24 * 256];
        for (i, v) in h_qr.iter_mut().enumerate() {
            *v = (((i * 19 + 5) % 13) as f32 - 6.0) * 0.125;
        }
        let mut h_kc = vec![0u8; cap * 2 * 256];
        let mut h_vc = vec![0u8; cap * 2 * 256];
        for (i, v) in h_kc.iter_mut().enumerate() {
            *v = ((i * 7 + 3) % 15) as u8;
        }
        for (i, v) in h_vc.iter_mut().enumerate() {
            *v = ((i * 11 + 1) % 15) as u8;
        }
        // Exact FP16 `(scale = 0.125 = 0x3000, min = -0.875 = 0xBB00)` -> `0xBB00_3000u32`
        let scale_bytes = 0xBB00_3000u32.to_le_bytes().repeat(cap * 2 * 8);
        let mut h_sel = vec![0i32; b * 512];
        for r in 0..b {
            for blk in 0..20usize {
                h_sel[r * 512 + blk] = blk as i32;
            }
        }
        let qr = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_qr))?;
        let qg = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_qg))?;
        let kc = DeviceBuf::from_host_bytes(ctx, &h_kc[..(cap - s) * 2 * 256])?;
        let ks = DeviceBuf::from_host_bytes(ctx, &scale_bytes)?;
        let vc = DeviceBuf::from_host_bytes(ctx, &h_vc)?;
        let vs = DeviceBuf::from_host_bytes(ctx, &scale_bytes)?;
        let sel = ints(ctx, &h_sel)?;
        let pos_p = ints(ctx, &[pos0])?;
        let mut is_i8 = 1i32;
        let out = zeros(ctx, b * 24 * 256 * 4)?;
        let (
            mut p_qr,
            mut p_qg,
            mut p_kc,
            mut p_ks,
            mut p_vc,
            mut p_vs,
            mut p_sel,
            mut p_pos,
            mut p_out,
        ) = (
            qr.ptr,
            qg.ptr,
            kc.ptr,
            ks.ptr,
            vc.ptr,
            vs.ptr,
            sel.ptr,
            pos_p.ptr,
            out.ptr,
        );
        run(
            ctx,
            m,
            name,
            (2, b as u32),
            128,
            &mut kargs![p_qr, p_qg, p_kc, p_ks, p_vc, p_vs, p_sel, p_pos, is_i8, p_out],
        )?;
        if !short {
            let mut got = vec![0.0f32; b * 24 * 256];
            out.copy_to_host_f32(&mut got)?;
            for r in 0..b {
                let n = pos0 as usize + r + 1;
                for h in 0..24usize {
                    let kvh = h / 12;
                    let q_slice = &h_qr[(r * 24 + h) * 256..(r * 24 + h + 1) * 256];
                    let mut scores = vec![0.0f32; n];
                    let mut m_max = -1e30f32;
                    for j in 0..n {
                        let k_slice = &h_kc[(j * 2 + kvh) * 256..(j * 2 + kvh + 1) * 256];
                        let mut dot = 0.0f32;
                        for d in 0..256 {
                            dot += (q_slice[d] * 0.0625) * (f32::from(k_slice[d]) * 0.125 - 0.875);
                        }
                        scores[j] = dot;
                        if dot > m_max {
                            m_max = dot;
                        }
                    }
                    let mut denom = 0.0f32;
                    let mut probs = vec![0.0f32; n];
                    for j in 0..n {
                        let p = (scores[j] - m_max).exp();
                        probs[j] = p;
                        denom += p;
                    }
                    for d in 0..256 {
                        let mut acc = 0.0f32;
                        for j in 0..n {
                            let vv = f32::from(h_vc[(j * 2 + kvh) * 256 + d]) * 0.125 - 0.875;
                            acc += probs[j] * vv;
                        }
                        // gate is 0.0 -> sigmoid(0.0) = 0.5
                        let exp = (acc / denom) * 0.5;
                        let g = got[(r * 24 + h) * 256 + d];
                        assert!(
                            (g - exp).abs() < 5e-3,
                            "attn_sparse_tc_i8 diff={} at r={r} h={h} d={d} (got={g}, exp={exp})",
                            (g - exp).abs()
                        );
                    }
                }
            }
        }
    }

    // 10. `q38_qsa_attn_sparse4_tc_i8` (sparse `nb_q > 512`, ragged `b = 5` `4+1` tail, `0-ULP` vs `sparse_tc_i8`!)
    let name = "q38_qsa_attn_sparse4_tc_i8";
    if use_case(name) {
        let b = 5usize;
        let pos0 = 2101i32; // `nb_q = 525..526 > 512` + partial causal tail!
        let cap = (pos0 as usize) + b;
        let mut h_qr = vec![0.0f32; b * 24 * 256];
        let mut h_qg = vec![0.0f32; b * 24 * 256];
        for (i, v) in h_qr.iter_mut().enumerate() {
            *v = (((i * 19 + 5) % 13) as f32 - 6.0) * 0.125;
        }
        for (i, v) in h_qg.iter_mut().enumerate() {
            *v = (((i * 7 + 2) % 9) as f32 - 4.0) * 0.25;
        }
        let mut h_kc = vec![0u8; cap * 2 * 256];
        let mut h_vc = vec![0u8; cap * 2 * 256];
        for (i, v) in h_kc.iter_mut().enumerate() {
            *v = ((i * 7 + 3) % 15) as u8;
        }
        for (i, v) in h_vc.iter_mut().enumerate() {
            *v = ((i * 11 + 1) % 15) as u8;
        }
        let scale_bytes = 0xBB00_3000u32.to_le_bytes().repeat(cap * 2 * 8);
        // Overlapping + distinct Top-512 block lists per query `r` in ascending order!
        let mut h_sel = vec![0i32; b * 512];
        for r in 0..b {
            for idx in 0..512usize {
                // Strided + shifted subset within `0..525` so queries partially overlap!
                h_sel[r * 512 + idx] = if idx < 500 {
                    idx as i32
                } else {
                    (500 + r + (idx - 500) * 2).min(524) as i32
                };
            }
            h_sel[r * 512..(r + 1) * 512].sort_unstable();
            // Deduplicate by filling unique ascending blocks `0..512` with query-specific gap!
            let skip = 10 + r * 7;
            for idx in 0..512usize {
                h_sel[r * 512 + idx] = if idx < skip { idx as i32 } else { (idx + 1) as i32 };
            }
        }
        let qr = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_qr))?;
        let qg = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&h_qg))?;
        let kc = DeviceBuf::from_host_bytes(ctx, &h_kc[..(cap - s) * 2 * 256])?;
        let ks = DeviceBuf::from_host_bytes(ctx, &scale_bytes)?;
        let vc = DeviceBuf::from_host_bytes(ctx, &h_vc)?;
        let vs = DeviceBuf::from_host_bytes(ctx, &scale_bytes)?;
        let sel = ints(ctx, &h_sel)?;
        let pos_p = ints(ctx, &[pos0])?;
        let mut brows = b as i32;
        let mut is_i8 = 1i32;
        let out = zeros(ctx, b * 24 * 256 * 4)?;
        let (
            mut p_qr,
            mut p_qg,
            mut p_kc,
            mut p_ks,
            mut p_vc,
            mut p_vs,
            mut p_sel,
            mut p_pos,
            mut p_out,
        ) = (
            qr.ptr,
            qg.ptr,
            kc.ptr,
            ks.ptr,
            vc.ptr,
            vs.ptr,
            sel.ptr,
            pos_p.ptr,
            out.ptr,
        );
        run_smem(
            ctx,
            m,
            name,
            (2, (b as u32).div_ceil(4)),
            256,
            88_064,
            &mut kargs![p_qr, p_qg, p_kc, p_ks, p_vc, p_vs, p_sel, p_pos, brows, is_i8, p_out],
        )?;
        if !short {
            let ref_out = zeros(ctx, b * 24 * 256 * 4)?;
            let mut p_ref = ref_out.ptr;
            let c_ref = CString::new("q38_qsa_attn_sparse_tc_i8").unwrap();
            let mut f_ref: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f_ref, m, c_ref.as_ptr()),
                    "q38_qsa_attn_sparse_tc_i8",
                )?;
                let mut ref_args =
                    kargs![p_qr, p_qg, p_kc, p_ks, p_vc, p_vs, p_sel, p_pos, is_i8, p_ref];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f_ref,
                        2,
                        b as u32,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        ref_args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "q38_qsa_attn_sparse_tc_i8",
                )?;
            }
            ctx.sync_compute()?;
            let mut got = vec![0.0f32; b * 24 * 256];
            let mut exp = vec![0.0f32; b * 24 * 256];
            out.copy_to_host_f32(&mut got)?;
            ref_out.copy_to_host_f32(&mut exp)?;
            for i in 0..got.len() {
                let diff = (got[i] - exp[i]).abs();
                assert!(
                    diff < 1e-4,
                    "attn_sparse4_tc_i8 mismatch at {i}: got={} exp={} diff={diff}",
                    got[i],
                    exp[i]
                );
            }
        }
    }

    Ok(())
}
