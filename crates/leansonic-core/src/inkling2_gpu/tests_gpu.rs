use super::*;
use crate::inkling2_dflash2::load_dflash2_kernels;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn code(&mut self) -> i8 {
        ((self.next() % 255) as i32 - 127) as i8
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 10_000) as f32 / 10_000.0
    }
}

struct Q8 {
    codes: Vec<i8>,
    scales: Vec<f32>,
    cols: usize,
}

impl Q8 {
    fn random(rng: &mut Lcg, rows: usize, cols: usize) -> Self {
        Self {
            codes: (0..rows * cols).map(|_| rng.code()).collect(),
            scales: (0..rows * cols / 64)
                .map(|_| 0.001 + 0.01 * rng.unit())
                .collect(),
            cols,
        }
    }
    fn upload(&self, ctx: &Arc<CudaContextHandle>) -> Result<(DeviceBuf, DeviceBuf), String> {
        let codes: Vec<u8> = self.codes.iter().map(|&c| c as u8).collect();
        let scales: Vec<u8> = self.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        Ok((
            DeviceBuf::from_host_bytes(ctx, &codes)?,
            DeviceBuf::from_host_bytes(ctx, &scales)?,
        ))
    }
    /// `w[r] . x[t]` with per-64-column scales.
    fn dot(&self, r: usize, x: &Q8, t: usize) -> f32 {
        let g = self.cols / 64;
        let mut acc = 0f64;
        for c64 in 0..g {
            let mut d = 0i64;
            for j in 0..64 {
                let c = c64 * 64 + j;
                d += self.codes[r * self.cols + c] as i64 * x.codes[t * x.cols + c] as i64;
            }
            acc += d as f64 * self.scales[r * g + c64] as f64 * x.scales[t * g + c64] as f64;
        }
        acc as f32
    }
}

fn module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
    let image = match std::env::var("LEANSONIC_CUBIN_PATH") {
        Ok(p) => std::fs::read(&p).map_err(|e| format!("read {p}: {e}"))?,
        Err(_) => compile_cuda_to_ptx_nvrtc(
            &crate::certified_head::inline_cuda(CUDA_KERNEL_SRC),
            "compute_120",
        )?,
    };
    let mut m: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut m, image.as_ptr().cast()),
            "load",
        )?
    };
    Ok(m)
}

fn func(ctx: &Arc<CudaContextHandle>, m: CUmodule, name: &str) -> Result<CUfunction, String> {
    let c = CString::new(name).unwrap();
    let mut f: CUfunction = core::ptr::null_mut();
    unsafe { check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()), name)? };
    Ok(f)
}

fn run(
    ctx: &Arc<CudaContextHandle>,
    f: CUfunction,
    grid: (u32, u32),
    block: u32,
    args: &mut [*mut c_void],
) -> Result<(), String> {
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
            "launch",
        )?;
    }
    ctx.sync_compute()
}

fn check(name: &str, got: &[f32], want: &[f32]) -> Result<(), String> {
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if (g - w).abs() > 1e-3 * (1.0 + w.abs()) {
            return Err(format!("{name}: element {i}: got {g}, want {w}"));
        }
    }
    Ok(())
}

macro_rules! args {
    ($($v:ident),* $(,)?) => { [$((&mut $v as *mut _) as *mut c_void),*] };
}

/// One planar GEMV / GEMM launch on exact-size buffers, checked against the CPU.
#[allow(clippy::too_many_arguments)]
fn gemm_case(
    ctx: &Arc<CudaContextHandle>,
    f: CUfunction,
    name: &str,
    rows: usize,
    cols: usize,
    b: usize,
    batched: Option<bool>, // None = GEMV args; Some(softcap_arg) = GEMM args
    grid: (u32, u32),
    block: u32,
    rows_claimed: usize,
) -> Result<(), String> {
    let mut rng = Lcg((rows * 131 + cols * 7 + b) as u64);
    let w = Q8::random(&mut rng, rows, cols);
    let x = Q8::random(&mut rng, b, cols);
    let (wc, ws) = w.upload(ctx)?;
    let (xc, xs) = x.upload(ctx)?;
    let y = DeviceBuf::alloc_zeroed(ctx, b * rows * 4)?;
    let (mut pw, mut pws, mut px, mut pxs, mut py) = (wc.ptr, ws.ptr, xc.ptr, xs.ptr, y.ptr);
    let (mut r, mut c, mut sc) = (rows_claimed as i32, cols as i32, 0.0f32);
    let (mut bb, mut ys) = (b as i32, rows as i32);
    match batched {
        None => run(
            ctx,
            f,
            grid,
            block,
            &mut args![pw, pws, px, pxs, py, r, c, sc],
        )?,
        Some(true) => run(
            ctx,
            f,
            grid,
            block,
            &mut args![pw, pws, px, pxs, py, r, c, bb, ys, sc],
        )?,
        Some(false) => run(
            ctx,
            f,
            grid,
            block,
            &mut args![pw, pws, px, pxs, py, r, c, bb, ys],
        )?,
    }
    let mut got = vec![0f32; b * rows];
    y.copy_to_host_f32(&mut got)?;
    let want: Vec<f32> = (0..b)
        .flat_map(|t| (0..rows).map(move |rr| (t, rr)))
        .map(|(t, rr)| w.dot(rr, &x, t))
        .collect();
    check(
        &format!("{name} rows={rows} cols={cols} B={b}"),
        &got,
        &want,
    )
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_q8_readers_match_cpu() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let m = module(&ctx)?;
    let g16 = |rows: usize| (rows as u32).div_ceil(16);
    for rows in [17usize, 33] {
        // GEMV twins (B = 1).
        for (name, cols, grid, block) in [
            ("ink2_q8_dp4a_gemv", 256, g16(rows), 256),
            ("ink2_q8_dp4a_gemv", 2304, g16(rows), 256),
            ("ink2_q8_dp4a_gemv", 3072, g16(rows), 256),
            ("ink2_q8_dp4a_gemv_c2304", 2304, g16(rows), 256),
            (
                "ink2_q8_dp4a_gemv_c2304_r1",
                2304,
                (rows as u32).div_ceil(8),
                256,
            ),
            ("ink2_q8_dp4a_gemv_c3072", 3072, g16(rows), 256),
            (
                "ink2_q8_dp4a_gemv_c3072_r1",
                3072,
                (rows as u32).div_ceil(8),
                256,
            ),
            ("ink2_q8_dp4a_gemv_4r", 2304, (rows as u32).div_ceil(4), 64),
        ] {
            let f = func(&ctx, m, name)?;
            gemm_case(&ctx, f, name, rows, cols, 1, None, (grid, 1), block, rows)?;
        }
        // Batched GEMMs, odd token counts.
        for b in [1usize, 3, 8] {
            for cols in [256usize, 2304, 3072] {
                let f = func(&ctx, m, "ink2_q8_dp4a_gemm_b8_fast")?;
                gemm_case(
                    &ctx,
                    f,
                    "b8_fast",
                    rows,
                    cols,
                    b,
                    Some(true),
                    (g16(rows), 1),
                    256,
                    rows,
                )?;
            }
            // Cycle 12 Verify R8 GEMMs (`c2304` grid-stride + `c3072` single-wave) on odd rows & B.
            for (kname, cols, gx) in [
                ("ink2_q8_gemm_c2304_r8_b8", 2304usize, 2u32),
                ("ink2_q8_gemm_c2304_r8_b8", 2304, (rows as u32).div_ceil(8)),
                ("ink2_q8_gemm_c3072_r8_b8", 3072, (rows as u32).div_ceil(8)),
            ] {
                let mut rng = Lcg((rows * 173 + cols * 11 + b) as u64);
                let w = Q8::random(&mut rng, rows, cols);
                let x = Q8::random(&mut rng, b, cols);
                let (wc, ws) = w.upload(&ctx)?;
                let (xc, xs) = x.upload(&ctx)?;
                let y = DeviceBuf::alloc_zeroed(&ctx, b * rows * 4)?;
                let (mut pw, mut pws, mut px, mut pxs, mut py) =
                    (wc.ptr, ws.ptr, xc.ptr, xs.ptr, y.ptr);
                let (mut r, mut bb, mut ys, mut sc) = (rows as i32, b as i32, rows as i32, 0.0f32);
                run(
                    &ctx,
                    func(&ctx, m, kname)?,
                    (gx, 1),
                    256,
                    &mut args![pw, pws, px, pxs, py, r, bb, ys, sc],
                )?;
                let mut got = vec![0f32; b * rows];
                y.copy_to_host_f32(&mut got)?;
                let want: Vec<f32> = (0..b)
                    .flat_map(|t| (0..rows).map(move |rr| (t, rr)))
                    .map(|(t, rr)| w.dot(rr, &x, t))
                    .collect();
                check(&format!("{kname} rows={rows} gx={gx} B={b}"), &got, &want)?;
            }
            for cols in [256usize, 2304, 4608, 9216] {
                let f = func(&ctx, m, "ink2_q8_dp4a_gemm_ktiled")?;
                gemm_case(
                    &ctx,
                    f,
                    "ktiled",
                    rows,
                    cols,
                    b,
                    Some(false),
                    (g16(rows), 1),
                    256,
                    rows,
                )?;
            }
        }
        for b in [1usize, 9, 19] {
            let f = func(&ctx, m, "ink2_q8_dp4a_gemm_b")?;
            let grid = (g16(rows), (b as u32).div_ceil(8));
            gemm_case(
                &ctx,
                f,
                "gemm_b",
                rows,
                2304,
                b,
                Some(true),
                grid,
                256,
                rows,
            )?;
        }
    }
    // Q8_64 activation quantizer: B = 3 rows of 2304 exactly.
    let (b, cols) = (3usize, 2304usize);
    let mut rng = Lcg(7);
    let xs: Vec<f32> = (0..b * cols).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let xb = DeviceBuf::from_host_bytes(
        &ctx,
        &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )?;
    let q = DeviceBuf::alloc_zeroed(&ctx, b * cols)?;
    let s = DeviceBuf::alloc_zeroed(&ctx, b * cols / 64 * 4)?;
    let (mut px, mut pq, mut ps, mut c) = (xb.ptr, q.ptr, s.ptr, cols as i32);
    run(
        &ctx,
        func(&ctx, m, "ink2_quant_q8_64_b")?,
        ((cols / 64) as u32, b as u32),
        64,
        &mut args![px, pq, ps, c],
    )?;
    let mut sc = vec![0f32; b * cols / 64];
    s.copy_to_host_f32(&mut sc)?;
    for (g, &got) in sc.iter().enumerate() {
        let amax = xs[g * 64..g * 64 + 64]
            .iter()
            .fold(0f32, |a, v| a.max(v.abs()));
        check("ink2_quant_q8_64_b scale", &[got], &[amax / 127.0])?;
    }
    // `ink2_argmax_par_b` on exact `b = 3 * VOCAB` (`200,058` floats/row, odd row starts):
    let am_b = 3usize;
    let mut logits = vec![-5.0f32; am_b * VOCAB];
    let expected = [0usize, VOCAB / 2 + 17, VOCAB - 1];
    for (r, &idx) in expected.iter().enumerate() {
        logits[r * VOCAB + idx] = 42.0 + r as f32;
    }
    let d_log = DeviceBuf::from_host_bytes(
        &ctx,
        &logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    let d_pval = DeviceBuf::alloc_zeroed(&ctx, am_b * 32 * 4)?;
    let d_pidx = DeviceBuf::alloc_zeroed(&ctx, am_b * 32 * 4)?;
    let d_done = DeviceBuf::alloc_zeroed(&ctx, am_b * 4)?;
    let d_out = DeviceBuf::alloc_zeroed(&ctx, am_b * 4)?;
    let (mut pl, mut pv, mut pi, mut pd, mut po) =
        (d_log.ptr, d_pval.ptr, d_pidx.ptr, d_done.ptr, d_out.ptr);
    run(
        &ctx,
        func(&ctx, m, "ink2_argmax_par_b")?,
        (32, am_b as u32),
        256,
        &mut args![pl, pv, pi, pd, po],
    )?;
    let mut got_i32 = [0i32; 3];
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(got_i32.as_mut_ptr().cast(), d_out.ptr, am_b * 4),
            "DtoH(argmax_par_b)",
        )?;
    }
    for (r, (&got, &want)) in got_i32.iter().zip(&expected).enumerate() {
        if got as usize != want {
            return Err(format!("ink2_argmax_par_b row {r}: got {got}, want {want}"));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_dflash2_kernels_match_cpu() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let k = load_dflash2_kernels(&ctx)?;
    // Split-K GEMM: 8 block rows, every slice count the drafter uses, plus the commit's
    // row-segment mapping ending exactly at the last weight row.
    for (rows, cols, slices, seg) in [
        (32usize, 6912usize, 4usize, None),
        (48, 2304, 2, None),
        (16, 9216, 6, None),
        (160, 2304, 2, Some((32usize, 96usize, 64usize))),
    ] {
        let phys_rows = seg.map_or(rows, |(s, st, _)| (rows / s) * st);
        let mut rng = Lcg((rows + cols) as u64);
        let w = Q8::random(&mut rng, phys_rows, cols);
        let x = Q8::random(&mut rng, 8, cols);
        let (wc, ws) = w.upload(&ctx)?;
        let (xc, xs) = x.upload(&ctx)?;
        let out = DeviceBuf::alloc_zeroed(&ctx, slices * 8 * rows * 4)?;
        let (s, st, so) = seg.unwrap_or((rows, 0, 0));
        let (mut pw, mut pws, mut px, mut pxs, mut po) = (wc.ptr, ws.ptr, xc.ptr, xs.ptr, out.ptr);
        let (mut r, mut c, mut sl) = (rows as i32, cols as i32, (cols / 16 / slices) as i32);
        let (mut sg, mut sst, mut sso) = (s as i32, st as i32, so as i32);
        run(
            &ctx,
            k.gemm_sk,
            ((rows / 16) as u32, slices as u32),
            256,
            &mut args![pw, pws, px, pxs, po, r, c, sl, sg, sst, sso],
        )?;
        let mut part = vec![0f32; slices * 8 * rows];
        out.copy_to_host_f32(&mut part)?;
        let got: Vec<f32> = (0..8 * rows)
            .map(|i| (0..slices).map(|q| part[q * 8 * rows + i]).sum())
            .collect();
        let want: Vec<f32> = (0..8)
            .flat_map(|t| (0..rows).map(move |rr| (t, rr)))
            .map(|(t, rr)| {
                let phys = if st > 0 {
                    (rr / s) * st + so + rr % s
                } else {
                    rr
                };
                w.dot(phys, &x, t)
            })
            .collect();
        check(
            &format!("df2_gemm_sk rows={rows} cols={cols} S={slices}"),
            &got,
            &want,
        )?;
    }
    // Q4 head: requantize 37 rows (allocation padded to 48 like the engine) and score
    // B = 3 rows; the Q4 result must stay within the 4-bit quantization error.
    let (rows, rows16, b) = (37usize, 48usize, 3usize);
    let mut rng = Lcg(99);
    let w = Q8::random(&mut rng, rows, D);
    let x = Q8::random(&mut rng, b, D);
    let (wc, ws) = w.upload(&ctx)?;
    let (xc, xs) = x.upload(&ctx)?;
    let q4c = DeviceBuf::alloc_zeroed(&ctx, rows16 * D / 2)?;
    let q4s = DeviceBuf::alloc_zeroed(&ctx, rows16 * (D / 64) * 4)?;
    let (mut pw, mut pws, mut pc, mut pcs, mut cc) = (wc.ptr, ws.ptr, q4c.ptr, q4s.ptr, D as i32);
    run(
        &ctx,
        k.q8_to_q4,
        (rows as u32, (D / 64) as u32),
        32,
        &mut args![pw, pws, pc, pcs, cc],
    )?;
    let y = DeviceBuf::alloc_zeroed(&ctx, b * rows * 4)?;
    let (mut qc, mut qs, mut px, mut pxs, mut py) = (q4c.ptr, q4s.ptr, xc.ptr, xs.ptr, y.ptr);
    let (mut r, mut bb, mut ys) = (rows as i32, b as i32, rows as i32);
    run(
        &ctx,
        k.q4_head,
        ((rows16 / 16) as u32, 1),
        256,
        &mut args![qc, qs, px, pxs, py, r, bb, ys],
    )?;
    let mut got = vec![0f32; b * rows];
    y.copy_to_host_f32(&mut got)?;
    for t in 0..b {
        for rr in 0..rows {
            let want = w.dot(rr, &x, t);
            // |q4 - q8| per weight <= amax / 14: bound the dot by that times sum |x|.
            let mut bound = 0f64;
            for c64 in 0..D / 64 {
                let amax = (0..64)
                    .map(|j| (w.codes[rr * D + c64 * 64 + j] as i32).abs())
                    .max()
                    .unwrap() as f64;
                let xsum: f64 = (0..64)
                    .map(|j| (x.codes[t * D + c64 * 64 + j] as f64).abs())
                    .sum();
                bound += amax / 14.0
                    * xsum
                    * w.scales[rr * (D / 64) + c64] as f64
                    * x.scales[t * (D / 64) + c64] as f64;
            }
            let g = got[t * rows + rr];
            if ((g - want) as f64).abs() > bound + 1e-3 {
                return Err(format!(
                    "df2_q4_head t={t} row={rr}: got {g}, want {want} +- {bound}"
                ));
            }
        }
    }

    // Split-K `df2_gemm_sk_q4` on exact-size 8-row x_q8 and 32-row Q4 MLP plane (`cols = 6912`, `S = 4`).
    {
        let (m_rows, m_cols, m_slices) = (32usize, 6912usize, 4usize);
        let wm = Q8::random(&mut rng, m_rows, m_cols);
        let xm = Q8::random(&mut rng, 8, m_cols);
        let (wmc, wms) = wm.upload(&ctx)?;
        let (xmc, xms) = xm.upload(&ctx)?;
        let mq4c = DeviceBuf::alloc_zeroed(&ctx, m_rows * m_cols / 2)?;
        let mq4s = DeviceBuf::alloc_zeroed(&ctx, m_rows * (m_cols / 64) * 4)?;
        let (mut pw, mut pws, mut pc, mut pcs, mut cc) =
            (wmc.ptr, wms.ptr, mq4c.ptr, mq4s.ptr, m_cols as i32);
        run(
            &ctx,
            k.q8_to_q4,
            (m_rows as u32, (m_cols / 64) as u32),
            32,
            &mut args![pw, pws, pc, pcs, cc],
        )?;
        let mpart = DeviceBuf::alloc_zeroed(&ctx, m_slices * 8 * m_rows * 4)?;
        let (mut qc, mut qs, mut px, mut pxs, mut pp) =
            (mq4c.ptr, mq4s.ptr, xmc.ptr, xms.ptr, mpart.ptr);
        let (mut r, mut c, mut sl) = (
            m_rows as i32,
            m_cols as i32,
            (m_cols / 32 / m_slices) as i32,
        );
        run(
            &ctx,
            k.gemm_sk_q4,
            ((m_rows / 16) as u32, m_slices as u32),
            256,
            &mut args![qc, qs, px, pxs, pp, r, c, sl],
        )?;
        let mut h_part = vec![0f32; m_slices * 8 * m_rows];
        mpart.copy_to_host_f32(&mut h_part)?;
        for t in 0..8 {
            for rr in 0..m_rows {
                let got: f32 = (0..m_slices)
                    .map(|q| h_part[q * 8 * m_rows + t * m_rows + rr])
                    .sum();
                let want = wm.dot(rr, &xm, t);
                let mut bound = 0f64;
                for c64 in 0..m_cols / 64 {
                    let amax = (0..64)
                        .map(|j| (wm.codes[rr * m_cols + c64 * 64 + j] as i32).abs())
                        .max()
                        .unwrap() as f64;
                    let xsum: f64 = (0..64)
                        .map(|j| (xm.codes[t * m_cols + c64 * 64 + j] as f64).abs())
                        .sum();
                    bound += amax / 14.0
                        * xsum
                        * wm.scales[rr * (m_cols / 64) + c64] as f64
                        * xm.scales[t * (m_cols / 64) + c64] as f64;
                }
                if ((got - want) as f64).abs() > bound + 1e-2 {
                    return Err(format!(
                        "df2_gemm_sk_q4 t={t} rr={rr}: got {got}, want {want} +- {bound}"
                    ));
                }
            }
        }
    }

    // Register Top-16 (`df2_top16_part` + `df2_top16_merge`): exact-size allocations and
    // bit-exact Top-16 candidate ID & logit parity against CPU sort (`df2_before`).
    let top_rows = 3usize;
    let mut h_logits = Vec::with_capacity(top_rows * VOCAB);
    for _ in 0..top_rows * VOCAB {
        h_logits.push(((rng.next() as i32 % 4096) as f32) * 0.015625);
    }
    let d_logits = f32s(&ctx, &h_logits)?;
    let d_part = DeviceBuf::alloc_zeroed(&ctx, top_rows * 40 * 34 * 4)?;
    let d_cand = DeviceBuf::alloc_zeroed(&ctx, top_rows * 32 * 4)?;
    let d_tail = DeviceBuf::alloc_zeroed(&ctx, top_rows * 2 * 4)?;
    {
        let (mut pl, mut vv, mut cap, mut pp) = (d_logits.ptr, VOCAB as i32, 30.0f32, d_part.ptr);
        run(
            &ctx,
            k.top16_part,
            (top_rows as u32, 40),
            256,
            &mut args![pl, vv, cap, pp],
        )?;
        let (mut pp, mut pc, mut pt) = (d_part.ptr, d_cand.ptr, d_tail.ptr);
        run(
            &ctx,
            k.top16_merge,
            (top_rows as u32, 1),
            32,
            &mut args![pp, pc, pt],
        )?;
    }
    let mut h_cand_f = vec![0f32; top_rows * 32];
    d_cand.copy_to_host_f32(&mut h_cand_f)?;
    for r in 0..top_rows {
        let mut pairs: Vec<(f32, usize)> = h_logits[r * VOCAB..(r + 1) * VOCAB]
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for idx in 0..16 {
            let got_id = h_cand_f[r * 32 + idx].to_bits() as usize;
            let got_bits = h_cand_f[r * 32 + 16 + idx].to_bits();
            let (want_v, want_id) = pairs[idx];
            if got_id != want_id || got_bits != want_v.to_bits() {
                return Err(format!(
                    "df2_top16 row={r} k={idx}: got ({got_id}, {got_bits:#x}) != want ({want_id}, {:#x})",
                    want_v.to_bits()
                ));
            }
        }
    }

    // Issue #317 Tracks 1 & 2: exact-size verification of
    // `df2_lm_head_shortlist_reject_q8` + `df2_shortlist_leviathan_verify` (greedy 0-ULP
    // argmax parity & temperature > 0 finite emission with 0 B `[M, V]` logit buffer).
    {
        let sl_m = 2usize;
        let sl_v = 1024usize;
        let sl_chunks = 8usize;
        let sl_ksup = 16usize;
        let w_codes_host: Vec<u8> = (0..sl_v * D).map(|_| (rng.next() & 0x7f) as u8).collect();
        let w_scales_host: Vec<f32> = (0..sl_v * (D / 64))
            .map(|_| ((rng.next() % 16) as f32 + 1.0) * 0.001)
            .collect();
        let x_codes_host: Vec<u8> = (0..sl_m * D).map(|_| (rng.next() & 0x7f) as u8).collect();
        let x_scales_host: Vec<f32> = (0..sl_m * (D / 64))
            .map(|_| ((rng.next() % 16) as f32 + 1.0) * 0.001)
            .collect();
        let mut sup_ids = vec![-1i32; sl_m * 16];
        let mut sup_q = vec![0.0f32; sl_m * 16];
        for r in 0..sl_m {
            for j in 0..sl_ksup {
                sup_ids[r * 16 + j] = (r * 37 + j * 13) as i32;
                sup_q[r * 16 + j] = 1.0 / (sl_ksup as f32);
            }
        }
        let d_wc = DeviceBuf::from_host_bytes(&ctx, &w_codes_host)?;
        let d_ws = f32s(&ctx, &w_scales_host)?;
        let d_xc = DeviceBuf::from_host_bytes(&ctx, &x_codes_host)?;
        let d_xs = f32s(&ctx, &x_scales_host)?;
        let d_sid = i32s(&ctx, &sup_ids)?;
        let d_sq = f32s(&ctx, &sup_q)?;
        let d_didx = i32s(&ctx, &[0i32; 2])?;
        let d_slog = DeviceBuf::alloc_zeroed(&ctx, sl_m * 16 * 4)?;
        let d_ch = DeviceBuf::alloc_zeroed(&ctx, sl_m * sl_chunks * 4 * 4)?;
        let d_uacc = f32s(&ctx, &[0.5f32, 0.5f32])?;
        let d_ures = f32s(&ctx, &[0.5f32, 0.5f32])?;
        let d_oacc = DeviceBuf::alloc_zeroed(&ctx, sl_m * 4)?;
        let d_otok = DeviceBuf::alloc_zeroed(&ctx, sl_m * 4)?;

        // Reference exact CPU logits for greedy parity check
        let mut want_argmax = vec![0u32; sl_m];
        for r in 0..sl_m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for v in 0..sl_v {
                let mut acc = 0.0f32;
                for g in 0..(D / 64) {
                    let mut dot = 0i32;
                    for j in 0..64 {
                        let wq = w_codes_host[v * D + g * 64 + j] as i8 as i32;
                        let xq = x_codes_host[r * D + g * 64 + j] as i8 as i32;
                        dot += wq * xq;
                    }
                    acc += (dot as f32)
                        * (w_scales_host[v * (D / 64) + g] * x_scales_host[r * (D / 64) + g]);
                }
                if acc > best_v {
                    best_v = acc;
                    best_i = v as u32;
                }
            }
            want_argmax[r] = best_i;
        }

        // 1) Greedy (`temperature = 0.0`) must match exact CPU argmax 100%
        {
            let (mut pwc, mut pws, mut pxc, mut pxs, mut psid) =
                (d_wc.ptr, d_ws.ptr, d_xc.ptr, d_xs.ptr, d_sid.ptr);
            let (mut ks, mut vv, mut sc, mut temp, mut seed, mut step) =
                (sl_ksup as i32, sl_v as i32, 0.0f32, 0.0f32, 42u64, 0u64);
            let (mut pslog, mut pch) = (d_slog.ptr, d_ch.ptr);
            run(
                &ctx,
                k.lm_head_shortlist_reject_q8,
                (sl_chunks as u32, sl_m as u32),
                256,
                &mut args![pwc, pws, pxc, pxs, psid, ks, vv, sc, temp, seed, step, pslog, pch],
            )?;
            let (mut pslog, mut psid, mut psq, mut pdidx, mut pch) =
                (d_slog.ptr, d_sid.ptr, d_sq.ptr, d_didx.ptr, d_ch.ptr);
            let (mut ks, mut nc, mut temp) = (sl_ksup as i32, sl_chunks as i32, 0.0f32);
            let (mut pu1, mut pu2, mut poa, mut pot) =
                (d_uacc.ptr, d_ures.ptr, d_oacc.ptr, d_otok.ptr);
            run(
                &ctx,
                k.shortlist_leviathan_verify,
                (sl_m as u32, 1),
                32,
                &mut args![pslog, psid, psq, pdidx, pch, ks, nc, temp, pu1, pu2, poa, pot],
            )?;
            let mut got_tok_f = vec![0f32; sl_m];
            d_otok.copy_to_host_f32(&mut got_tok_f)?;
            for r in 0..sl_m {
                let got = got_tok_f[r].to_bits();
                if got != want_argmax[r] {
                    return Err(format!(
                        "df2_shortlist_leviathan_verify greedy row={r}: got {got} != want {}",
                        want_argmax[r]
                    ));
                }
            }
        }

        // 2) Temperature > 0 (`0.8`) with 64-bit `clzll` Gumbel-Max: valid emission in `0..sl_v`
        {
            let (mut pwc, mut pws, mut pxc, mut pxs, mut psid) =
                (d_wc.ptr, d_ws.ptr, d_xc.ptr, d_xs.ptr, d_sid.ptr);
            let (mut ks, mut vv, mut sc, mut temp, mut seed, mut step) =
                (sl_ksup as i32, sl_v as i32, 30.0f32, 0.8f32, 99u64, 7u64);
            let (mut pslog, mut pch) = (d_slog.ptr, d_ch.ptr);
            run(
                &ctx,
                k.lm_head_shortlist_reject_q8,
                (sl_chunks as u32, sl_m as u32),
                256,
                &mut args![pwc, pws, pxc, pxs, psid, ks, vv, sc, temp, seed, step, pslog, pch],
            )?;
            let (mut pslog, mut psid, mut psq, mut pdidx, mut pch) =
                (d_slog.ptr, d_sid.ptr, d_sq.ptr, d_didx.ptr, d_ch.ptr);
            let (mut ks, mut nc, mut temp) = (sl_ksup as i32, sl_chunks as i32, 0.8f32);
            let (mut pu1, mut pu2, mut poa, mut pot) =
                (d_uacc.ptr, d_ures.ptr, d_oacc.ptr, d_otok.ptr);
            run(
                &ctx,
                k.shortlist_leviathan_verify,
                (sl_m as u32, 1),
                32,
                &mut args![pslog, psid, psq, pdidx, pch, ks, nc, temp, pu1, pu2, poa, pot],
            )?;
            let mut got_tok_f = vec![0f32; sl_m];
            d_otok.copy_to_host_f32(&mut got_tok_f)?;
            for (r, &f_bits) in got_tok_f.iter().enumerate().take(sl_m) {
                let got = f_bits.to_bits();
                if got as usize >= sl_v {
                    return Err(format!(
                        "df2_shortlist_leviathan_verify temp=0.8 row={r}: out-of-range token {got}"
                    ));
                }
            }
        }
    }

    // Issue #322 Track 1a: Exact-size `df2_attn_q8_gqa4x8_{split,merge}` vs `df2_attn_q8`
    // over a 128-token KV window (`lo = 12, hi = 140, cap = 2112`).
    {
        let cap = 2112usize;
        let lo = 12i32;
        let hi = 140i32;
        let h_q: Vec<f32> = (0..8 * 4096)
            .map(|_| ((rng.next() as i32 % 128) as f32) * 0.015625)
            .collect();
        let h_k: Vec<f32> = (0..cap * 1024)
            .map(|_| ((rng.next() as i32 % 128) as f32) * 0.015625)
            .collect();
        let h_v: Vec<f32> = (0..cap * 1024)
            .map(|_| ((rng.next() as i32 % 128) as f32) * 0.015625)
            .collect();
        let d_q = f32s(&ctx, &h_q)?;
        let d_k = f32s(&ctx, &h_k)?;
        let d_v = f32s(&ctx, &h_v)?;
        let d_split = DeviceBuf::alloc_zeroed(&ctx, 8 * 8 * 32 * 130 * 4)?;
        let d_xq_ref = DeviceBuf::alloc_zeroed(&ctx, 8 * 4096)?;
        let d_xs_ref = DeviceBuf::alloc_zeroed(&ctx, 8 * (4096 / 64) * 4)?;
        let d_xq_new = DeviceBuf::alloc_zeroed(&ctx, 8 * 4096)?;
        let d_xs_new = DeviceBuf::alloc_zeroed(&ctx, 8 * (4096 / 64) * 4)?;
        let (mut pq, mut pk, mut pv) = (d_q.ptr, d_k.ptr, d_v.ptr);
        let (mut plo, mut phi, mut pcap, mut kb) = (lo, hi, cap as i32, 0i32);
        let (mut pxq0, mut pxs0) = (d_xq_ref.ptr, d_xs_ref.ptr);
        run(
            &ctx,
            k.attn_q8,
            (32, 8),
            512,
            &mut args![pq, pk, pv, plo, phi, pcap, pxq0, pxs0, kb],
        )?;
        let mut psp = d_split.ptr;
        run(
            &ctx,
            k.attn_q8_gqa4x8_split,
            (8, 8),
            512,
            &mut args![pq, pk, pv, plo, phi, pcap, kb, psp],
        )?;
        let (mut pxq1, mut pxs1) = (d_xq_new.ptr, d_xs_new.ptr);
        run(
            &ctx,
            k.attn_q8_gqa4x8_merge,
            (32, 8),
            128,
            &mut args![psp, pxq1, pxs1],
        )?;
        let mut ref_s = vec![0f32; 8 * 64];
        let mut new_s = vec![0f32; 8 * 64];
        d_xs_ref.copy_to_host_f32(&mut ref_s)?;
        d_xs_new.copy_to_host_f32(&mut new_s)?;
        for (i, (&a, &b)) in ref_s.iter().zip(&new_s).enumerate() {
            if (a - b).abs() > 1e-4 {
                return Err(format!("df2_attn_q8_gqa4x8 scale[{i}]: got {b} vs ref {a}"));
            }
        }
    }

    // Issue #322 Track 1b: Single-barrier `df2_top16_part` + `df2_top16_merge` edge case
    // (`vocab = 9 < 16`, ties, and `-inf` must match CPU sort 0-ULP).
    {
        let v_small = 9usize;
        let h_small = [
            1.5f32,
            f32::NEG_INFINITY,
            2.5,
            2.5,
            -1.0,
            0.0,
            2.5,
            -3.0,
            1.5,
        ];
        let d_l = f32s(&ctx, &h_small)?;
        let d_p = DeviceBuf::alloc_zeroed(&ctx, 40 * 34 * 4)?;
        let d_c = DeviceBuf::alloc_zeroed(&ctx, 32 * 4)?;
        let d_t = DeviceBuf::alloc_zeroed(&ctx, 2 * 4)?;
        let (mut pl, mut vv, mut cap, mut pp) = (d_l.ptr, v_small as i32, 30.0f32, d_p.ptr);
        run(
            &ctx,
            k.top16_part,
            (1, 40),
            256,
            &mut args![pl, vv, cap, pp],
        )?;
        let (mut pp, mut pc, mut pt) = (d_p.ptr, d_c.ptr, d_t.ptr);
        run(&ctx, k.top16_merge, (1, 1), 32, &mut args![pp, pc, pt])?;
        let mut got = vec![0f32; 32];
        d_c.copy_to_host_f32(&mut got)?;
        // Expected order: (2, 2.5), (3, 2.5), (6, 2.5), (0, 1.5), (8, 1.5), (5, 0.0), (4, -1.0), (7, -3.0), (1, -inf), then 0x7fffffff
        let want_ids = [2u32, 3, 6, 0, 8, 5, 4, 7, 1, 0x7fff_ffff];
        for (idx, &wid) in want_ids.iter().enumerate() {
            let gid = got[idx].to_bits();
            if gid != wid {
                return Err(format!(
                    "df2_top16 small-vocab k={idx}: got id {gid:#x} != want {wid:#x}"
                ));
            }
        }
    }
    Ok(())
}

/// Random bytes of exactly `n` bytes on the device.
fn noise(ctx: &Arc<CudaContextHandle>, rng: &mut Lcg, n: usize) -> Result<DeviceBuf, String> {
    let bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
    DeviceBuf::from_host_bytes(ctx, &bytes)
}

fn f32s(ctx: &Arc<CudaContextHandle>, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_host_bytes(
        ctx,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
    )
}

fn i32s(ctx: &Arc<CudaContextHandle>, v: &[i32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_host_bytes(
        ctx,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
    )
}

/// Packed expert-scale plane bytes for `count` scales (`ExpertScalePlane::upload`):
/// `width` bytes per 8 scales plus the final zero word the second aligned load reads.
fn packed_scale_bytes(count: usize, width: usize) -> usize {
    count / 8 * width + 4
}

/// Decode and verify MoE kernels (NVFP4 / MXFP8 down, MXFP8 up) on expert planes holding exactly
/// `E = 9` experts, routed so the last expert is selected twice: an over-read past the
/// last expert row or the last scale word lands outside its allocation. Only the
/// sanitizer verdict matters (random weights); the launches must also succeed.
fn moe_cases(ctx: &Arc<CudaContextHandle>, experts: usize, sel: [i32; 8]) -> Result<(), String> {
    let m = module(ctx)?;
    let mut rng = Lcg(17);
    let (e, d, ff) = (experts, D, 1152usize);
    let ids = i32s(ctx, &sel)?;
    let wts = f32s(ctx, &[0.125; 8])?;
    let out = DeviceBuf::alloc_zeroed(ctx, 8 * 2 * ff * 4)?;
    // NVFP4 down: w2 [E, 2304, 36] uint4, scales [E, 2304, 18] u32 (or packed 6 bytes / 8).
    let w2 = noise(ctx, &mut rng, e * d * 36 * 16)?;
    let a2 = f32s(ctx, &vec![1.0; e])?;
    let aq = noise(ctx, &mut rng, 8 * 72 * 16)?;
    let asc = f32s(ctx, &[0.01; 8 * 72])?;
    for (name, packed, grid) in [
        ("ink2_moe_nvfp4_dp4a_down", false, 288u32),
        ("ink2_moe_nvfp4_dp4a_down_packed_scales", true, 288),
        ("ink2_moe_nvfp4_dp4a_down_xw", false, (D / 2) as u32),
        (
            "ink2_moe_nvfp4_dp4a_down_xw_packed_scales",
            true,
            (D / 2) as u32,
        ),
    ] {
        let s2 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * d * 72, 6))?
        } else {
            noise(ctx, &mut rng, e * d * 18 * 4)?
        };
        let (mut pw, mut ps, mut pa, mut pq, mut pqs, mut pi, mut pt, mut po) = (
            w2.ptr, s2.ptr, a2.ptr, aq.ptr, asc.ptr, ids.ptr, wts.ptr, out.ptr,
        );
        run(
            ctx,
            func(ctx, m, name)?,
            (grid, 1),
            256,
            &mut args![pw, ps, pa, pq, pqs, pi, pt, po],
        )
        .map_err(|e| format!("{name}: {e}"))?;
    }
    // MXFP8 down: w2 [E, 2304, 72] uint4, scales [E, 2304, 9] u32 (or packed 3 bytes / 8).
    let w2 = noise(ctx, &mut rng, e * d * 72 * 16)?;
    let act4 = f32s(ctx, &vec![0.01; 8 * ff])?;
    for (name, packed, grid) in [
        ("ink2_moe_mxfp8_down", false, 288u32),
        ("ink2_moe_mxfp8_down_packed_scales", true, 288),
        ("ink2_moe_mxfp8_down_xw", false, (D / 2) as u32),
        ("ink2_moe_mxfp8_down_xw_packed_scales", true, (D / 2) as u32),
    ] {
        let s2 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * d * 36, 3))?
        } else {
            noise(ctx, &mut rng, e * d * 9 * 4)?
        };
        let (mut pw, mut ps, mut px, mut pi, mut pt, mut po) =
            (w2.ptr, s2.ptr, act4.ptr, ids.ptr, wts.ptr, out.ptr);
        run(
            ctx,
            func(ctx, m, name)?,
            (grid, 1),
            256,
            &mut args![pw, ps, px, pi, pt, po],
        )
        .map_err(|e| format!("{name}: {e}"))?;
    }
    // MXFP8 gate/up: w13 [E, 2304, 144] uint4, scales [E, 2304, 18] u32 (or packed).
    let w13 = noise(ctx, &mut rng, e * 2 * ff * 144 * 16)?;
    let x4 = f32s(ctx, &vec![0.01; d])?;
    for (name, packed) in [
        ("ink2_moe_mxfp8_up_situ", false),
        ("ink2_moe_mxfp8_up_situ_packed_scales", true),
    ] {
        let s13 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 72, 3))?
        } else {
            noise(ctx, &mut rng, e * 2 * ff * 18 * 4)?
        };
        let (mut pw, mut ps, mut px, mut pi, mut po) = (w13.ptr, s13.ptr, x4.ptr, ids.ptr, out.ptr);
        run(
            ctx,
            func(ctx, m, name)?,
            (288, 8),
            256,
            &mut args![pw, ps, px, pi, po],
        )
        .map_err(|e| format!("{name}: {e}"))?;
    }
    // Verify path (B = 3 tokens, 24 (token, slot) pairs): the routing tables have the
    // engine's sizes (`[128]` active list and counts, `[128, 64]` pair / token lists),
    // the expert planes and activations are exact.
    let b = 3usize;
    let pairs = b * 8;
    let mut active = vec![-1i32; 128];
    let mut counts = vec![0i32; 128];
    let mut toks = vec![0i32; 128 * 64];
    let mut plist = vec![0i32; 128 * 64];
    let mut order: Vec<i32> = Vec::new();
    for p in 0..pairs {
        let ex = sel[p % 8] as usize;
        if counts[ex] == 0 {
            order.push(ex as i32);
        }
        plist[ex * 64 + counts[ex] as usize] = p as i32;
        toks[ex * 64 + counts[ex] as usize] = (p / 8) as i32;
        counts[ex] += 1;
    }
    active[..order.len()].copy_from_slice(&order);
    let (act_d, cnt_d, tok_d, pair_d) = (
        i32s(ctx, &active)?,
        i32s(ctx, &counts)?,
        i32s(ctx, &toks)?,
        i32s(ctx, &plist)?,
    );
    let grid = (288u32, pairs as u32);
    let y = DeviceBuf::alloc_zeroed(ctx, pairs * d * 4)?;
    let w2 = noise(ctx, &mut rng, e * d * 36 * 16)?;
    let aq = noise(ctx, &mut rng, pairs * 72 * 16)?;
    let asc = f32s(ctx, &vec![0.01; pairs * 72])?;
    for (name, packed) in [
        ("ink2_moe_nvfp4_dp4a_verify_down", false),
        ("ink2_moe_nvfp4_dp4a_verify_down_packed_scales", true),
    ] {
        let s2 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * d * 72, 6))?
        } else {
            noise(ctx, &mut rng, e * d * 18 * 4)?
        };
        let (mut pw, mut ps, mut pa, mut pq, mut pqs) = (w2.ptr, s2.ptr, a2.ptr, aq.ptr, asc.ptr);
        let (mut pac, mut pc, mut pp, mut py) = (act_d.ptr, cnt_d.ptr, pair_d.ptr, y.ptr);
        run(
            ctx,
            func(ctx, m, name)?,
            grid,
            256,
            &mut args![pw, ps, pa, pq, pqs, pac, pc, pp, py],
        )
        .map_err(|e| format!("{name}: {e}"))?;
    }
    let w2 = noise(ctx, &mut rng, e * d * 72 * 16)?;
    let act4 = f32s(ctx, &vec![0.01; pairs * ff])?;
    let w13 = noise(ctx, &mut rng, e * 2 * ff * 144 * 16)?;
    let x4 = f32s(ctx, &vec![0.01; b * d])?;
    let act_out = DeviceBuf::alloc_zeroed(ctx, pairs * ff * 4)?;
    for packed in [false, true] {
        let sfx = if packed { "_packed_scales" } else { "" };
        let s2 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * d * 36, 3))?
        } else {
            noise(ctx, &mut rng, e * d * 9 * 4)?
        };
        let name = format!("ink2_moe_mxfp8_verify_down{sfx}");
        let (mut pw, mut ps, mut px) = (w2.ptr, s2.ptr, act4.ptr);
        let (mut pac, mut pc, mut pp, mut py) = (act_d.ptr, cnt_d.ptr, pair_d.ptr, y.ptr);
        run(
            ctx,
            func(ctx, m, &name)?,
            grid,
            256,
            &mut args![pw, ps, px, pac, pc, pp, py],
        )
        .map_err(|e| format!("{name}: {e}"))?;
        let s13 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 72, 3))?
        } else {
            noise(ctx, &mut rng, e * 2 * ff * 18 * 4)?
        };
        let name = format!("ink2_moe_mxfp8_verify_up_situ{sfx}");
        let (mut pw, mut ps, mut px) = (w13.ptr, s13.ptr, x4.ptr);
        let (mut pac, mut pc, mut pt, mut pp, mut po) =
            (act_d.ptr, cnt_d.ptr, tok_d.ptr, pair_d.ptr, act_out.ptr);
        run(
            ctx,
            func(ctx, m, &name)?,
            grid,
            256,
            &mut args![pw, ps, px, pac, pc, pt, pp, po],
        )
        .map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}

/// `LEANSONIC_EXACT_ONLY=<kernel>` launches only that kernel, so a planted-fault run
/// shows each kernel's own report (the first fault stops later launches).
fn only() -> Option<String> {
    std::env::var("LEANSONIC_EXACT_ONLY").ok()
}

/// Launches kernel `name` with dynamic shared memory on a 3-D grid.
#[allow(clippy::too_many_arguments)]
fn run_smem(
    ctx: &Arc<CudaContextHandle>,
    m: CUmodule,
    name: &str,
    grid: (u32, u32, u32),
    block: u32,
    smem: u32,
    attr: i32,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    if only().is_some_and(|k| k != name) {
        return Ok(());
    }
    let f = func(ctx, m, name)?;
    unsafe {
        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, as at engine load.
        check_cu((ctx.api.cuFuncSetAttribute)(f, 8, attr), "smem attr")?;
        check_cu(
            (ctx.api.cuLaunchKernel)(
                f,
                grid.0,
                grid.1,
                grid.2,
                block,
                1,
                1,
                smem,
                ctx.compute_stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "launch",
        )?;
    }
    ctx.sync_compute()
}

/// FP16 values in (-2, 2), as raw bits.
fn halves(rng: &mut Lcg, n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|_| ((rng.next() & 0xBBFF) as u16).to_le_bytes())
        .collect()
}

/// The Tensor Core FlashAttention kernels (unsplit, split-KV, 80-query split, and the
/// split combine) on exact-size buffers: `B = 70` queries (one full 64-row tile and a
/// 6-row tail), Q rows ending at the last row's sink logit, and KV caches holding exactly
/// the rows the batch reads — `base + B` for the full-attention layer, a wrapped
/// `EXTENT + EXPERT_PAGE` ring for the sliding-window layer. `short` removes rows from the
/// end of the full-attention caches (the planted fault). The split + combine outputs are
/// also checked against the unsplit kernel.
fn flash_cases(ctx: &Arc<CudaContextHandle>, short: usize) -> Result<(), String> {
    let m = module(ctx)?;
    let mut rng = Lcg(29);
    let b = 70usize;
    let qrgs: Vec<f32> = (0..(b - 1) * SWA_ALL_ROWS + QRGS_ROWS)
        .map(|_| rng.unit() * 0.5 - 0.25)
        .collect();
    let qrgs = f32s(ctx, &qrgs)?;
    let rel: Vec<u8> = (0..16 * 512)
        .flat_map(|_| (rng.next() & 0xBE7F_BE7F).to_le_bytes())
        .collect();
    let rel = DeviceBuf::from_host_bytes(ctx, &rel)?;
    let out_q8 = DeviceBuf::alloc_zeroed(ctx, b * 768 * 4)?;
    let out_sc = DeviceBuf::alloc_zeroed(ctx, b * 48 * 4)?;
    let tiles = (b as u32).div_ceil(64);
    let mut bi = b as i32;
    let mut qstride = SWA_ALL_ROWS as i32;
    let read_out = |n: usize, buf: &DeviceBuf| -> Result<Vec<f32>, String> {
        let mut v = vec![0.0f32; n];
        buf.copy_to_host_f32(&mut v)?;
        Ok(v)
    };
    for (global, base) in [(true, 200usize), (true, 1600), (false, 3000)] {
        let mut reference: Option<(Vec<f32>, Vec<f32>)> = None;
        let mut split0_far_ref: Option<(Vec<u32>, Vec<u32>)> = None;
        let cap = if global {
            base + b
        } else {
            EXTENT + EXPERT_PAGE
        };
        let rows = if global { cap - short } else { cap };
        let pos = i32s(ctx, &[base as i32])?;
        let kc = DeviceBuf::from_host_bytes(ctx, &halves(&mut rng, rows * 1024))?;
        let vc = DeviceBuf::from_host_bytes(ctx, &halves(&mut rng, rows * 1024))?;
        let k8 = noise(ctx, &mut rng, rows * 1024)?;
        let v8 = noise(ctx, &mut rng, rows * 1024)?;
        let ks = f32s(ctx, &vec![0.01; rows * 8])?;
        let vs = f32s(ctx, &vec![0.01; rows * 8])?;
        let (mut pq, mut pr, mut pp, mut po, mut psc) =
            (qrgs.ptr, rel.ptr, pos.ptr, out_q8.ptr, out_sc.ptr);
        let (mut pcap, mut pig) = (cap as i32, i32::from(global));
        let (mut pk, mut pv) = (kc.ptr, vc.ptr);
        run_smem(
            ctx,
            m,
            "ink2_flash_attn_tc_q8_b",
            (8, tiles, 1),
            384,
            64_496,
            64_512,
            &mut args![pq, qstride, pr, pk, pv, pp, pcap, pig, bi, po, psc],
        )
        .map_err(|e| format!("tc_q8_b (global {global}): {e}"))?;
        if global {
            reference = Some((read_out(b * 768, &out_q8)?, read_out(b * 48, &out_sc)?));
        }
        let (mut pk8, mut pv8, mut pks, mut pvs) = (k8.ptr, v8.ptr, ks.ptr, vs.ptr);
        run_smem(
            ctx,
            m,
            "ink2_flash_attn_tc_q8_b_i8",
            (8, tiles, 1),
            384,
            63_984,
            64_512,
            &mut args![pq, qstride, pr, pk8, pv8, pks, pvs, pp, pcap, pig, bi, po, psc],
        )
        .map_err(|e| format!("tc_q8_b_i8 (global {global}): {e}"))?;
        if !global {
            continue;
        }
        // Split-KV paths (full-attention layers only), each followed by the combine.
        let splits = 3usize;
        let part_o = DeviceBuf::alloc_zeroed(ctx, splits * b * N_HEAD * 64 * 4)?;
        let part_ml = DeviceBuf::alloc_zeroed(ctx, splits * b * N_HEAD * 8)?;
        let (mut ppo, mut pml) = (part_o.ptr, part_ml.ptr);
        for name in [
            "ink2_flash_attn_tc_split_b",
            "ink2_flash_attn_tc_split80_b",
            "ink2_flash_attn_tc_split_b_i8",
        ] {
            match name {
                "ink2_flash_attn_tc_split_b" => run_smem(
                    ctx,
                    m,
                    name,
                    (8, tiles, splits as u32),
                    384,
                    64_496,
                    64_512,
                    &mut args![pq, qstride, pr, pk, pv, pp, pcap, pig, bi, ppo, pml],
                ),
                "ink2_flash_attn_tc_split80_b" => run_smem(
                    ctx,
                    m,
                    name,
                    ((b as u32).div_ceil(80), 8, splits as u32),
                    480,
                    99_920,
                    100_352,
                    &mut args![pq, qstride, pr, pk, pv, pp, bi, ppo, pml],
                ),
                _ => run_smem(
                    ctx,
                    m,
                    name,
                    (8, tiles, splits as u32),
                    384,
                    63_984,
                    64_512,
                    &mut args![pq, qstride, pr, pk8, pv8, pks, pvs, pp, pcap, pig, bi, ppo, pml],
                ),
            }
            .map_err(|e| format!("{name}: {e}"))?;
            if base == 1600 && short == 0 && only().is_none() && !name.ends_with("_i8") {
                // Split `0` (`k_first = 0, k_end = 544 <= base - 1024 = 576`) runs 100% inside the
                // 3-stage `K` + `s_lo/s_hi` far loop in both `split_b` and `split80_b` -> must match `0-ULP`!
                let po_bits: Vec<u32> = read_out(b * N_HEAD * 64, &part_o)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let ml_bits: Vec<u32> = read_out(b * N_HEAD * 2, &part_ml)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                if let Some((ref want_po, ref want_ml)) = split0_far_ref {
                    if &po_bits != want_po || &ml_bits != want_ml {
                        return Err(format!("{name}: split0 0-ULP far-loop mismatch"));
                    }
                } else {
                    split0_far_ref = Some((po_bits, ml_bits));
                }
            }
            let mut n_sp = splits as i32;
            run_smem(
                ctx,
                m,
                "ink2_flash_attn_split_combine_q8_b",
                (N_HEAD as u32, b as u32, 1),
                64,
                0,
                0,
                &mut args![ppo, pml, pq, qstride, bi, n_sp, po, psc],
            )
            .map_err(|e| format!("combine after {name}: {e}"))?;
            if name.ends_with("_i8") || short > 0 || only().is_some() {
                continue;
            }
            // Same FP16 cache: the combined split result matches the unsplit kernel
            // up to the partial-sum rounding (scales within 1%, codes within 2).
            let (want_q8, want_sc) = reference.as_ref().unwrap();
            let got_sc = read_out(b * 48, &out_sc)?;
            for (i, (&g, &w)) in got_sc.iter().zip(want_sc).enumerate() {
                if (g - w).abs() > 1e-2 * w.abs() + 1e-6 {
                    return Err(format!("{name}: scale {i}: got {g}, want {w}"));
                }
            }
            let got_q8 = read_out(b * 768, &out_q8)?;
            for (i, (g, w)) in got_q8.iter().zip(want_q8).enumerate() {
                let (g, w) = (g.to_bits().to_le_bytes(), w.to_bits().to_le_bytes());
                for j in 0..4 {
                    let d = (g[j] as i8 as i32 - w[j] as i8 as i32).abs();
                    if d > 2 {
                        return Err(format!("{name}: code {}: diff {d}", i * 4 + j));
                    }
                }
            }
        }
    }
    Ok(())
}

/// The grouped Tensor Core prefill MoE kernels (NVFP4 / ternary with an `exp_begin ..
/// exp_end` expert window, MXFP8 raw / 4-bit indexed, raw / packed scales, 128- and
/// 160-token tiles) on exact-size buffers. The routing puts tails on every tile size:
/// expert 127 (the last) gets 161 pairs (pages 0..2 of the `[page, expert, 64]` map),
/// expert 126 gets 65, and experts 0, 5 and 120 a few each. Activations are exactly the
/// `P = 237` sorted pairs (`B = 40` tokens for the MXFP8 gate/up input), the weight
/// planes exactly the experts the window holds. `short` drops experts from the end of
/// the weight planes (the planted fault). Only the sanitizer verdict matters (zero
/// weights); the launches must succeed.
fn tc_moe_cases(ctx: &Arc<CudaContextHandle>, short: usize) -> Result<(), String> {
    let m = module(ctx)?;
    let mut rng = Lcg(31);
    let (d, ff, e) = (D, FF, N_EXP);
    let counts_h: Vec<(usize, usize)> = vec![(0, 1), (5, 3), (120, 7), (126, 65), (127, 161)];
    let tokens = 40usize;
    let mut counts = vec![0i32; e];
    let pages = 3usize;
    let mut toks = vec![0i32; pages * e * 64];
    let mut pairs_map = vec![0i32; pages * e * 64];
    let mut sorted = 0usize;
    for &(ex, c) in &counts_h {
        counts[ex] = c as i32;
        for occ in 0..c {
            let at = ((occ / 64) * e + ex) * 64 + occ % 64;
            toks[at] = (sorted % tokens) as i32;
            pairs_map[at] = sorted as i32;
            sorted += 1;
        }
    }
    let p = sorted;
    let (cnt, tok, pair) = (
        i32s(ctx, &counts)?,
        i32s(ctx, &toks)?,
        i32s(ctx, &pairs_map)?,
    );
    let zeros = |n: usize| DeviceBuf::alloc_zeroed(ctx, n);
    let a = f32s(ctx, &vec![1.0; e])?;
    let up_out = zeros(p * ff * 4)?;
    let dn_out = zeros(p * d * 2)?;
    // NVFP4 / ternary: sorted 2-term activations, `[P, 144 | 72]` u128 codes,
    // `[P, 36 | 18]` uint2 scales, `[P]` global scales.
    let (xc, xs, xg) = (
        zeros(p * 144 * 16)?,
        zeros(p * 36 * 8)?,
        f32s(ctx, &vec![1.0; p])?,
    );
    let (ac, asc, ag) = (
        zeros(p * 72 * 16)?,
        zeros(p * 18 * 8)?,
        f32s(ctx, &vec![1.0; p])?,
    );
    for (begin, end) in [(0usize, e), (120, e)] {
        let local = end - begin - short;
        for (fam, sfx, ternary) in [
            ("nvfp4", "", false),
            ("nvfp4", "_packed_scales", false),
            ("ternary", "_packed_scales", true),
        ] {
            let packed = !sfx.is_empty();
            let code_bytes = if ternary { 8 } else { 16 };
            let w13 = zeros(local * 2 * ff * 72 * code_bytes)?;
            let w2 = zeros(local * d * 36 * code_bytes)?;
            let s13 = if packed {
                noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 144, 6))?
            } else {
                noise(ctx, &mut rng, e * 2 * ff * 36 * 4)?
            };
            let s2 = if packed {
                noise(ctx, &mut rng, packed_scale_bytes(e * d * 72, 6))?
            } else {
                noise(ctx, &mut rng, e * d * 18 * 4)?
            };
            for (t, gx, block, tile, smem, attr) in [
                ("", 9u32, 512u32, 128usize, 62_480u32, 62_976i32),
                ("_t160", 12, 384, 160, 57_616, 58_112),
            ] {
                let grid = (gx, (p.div_ceil(tile) + e) as u32, 1);
                let (mut eb, mut ee) = (begin as i32, end as i32);
                let name = format!("ink2_moe_{fam}_tc_up_situ{t}{sfx}");
                let (mut pw, mut ps, mut pa) = (w13.ptr, s13.ptr, a.ptr);
                let (mut px, mut pxs, mut pxg) = (xc.ptr, xs.ptr, xg.ptr);
                let (mut pc, mut pt, mut pp, mut po) = (cnt.ptr, tok.ptr, pair.ptr, up_out.ptr);
                run_smem(
                    ctx,
                    m,
                    &name,
                    grid,
                    block,
                    smem,
                    attr,
                    &mut args![pw, ps, pa, px, pxs, pxg, pc, pt, pp, eb, ee, po],
                )
                .map_err(|e| format!("{name} [{begin}, {end}): {e}"))?;
                let name = format!("ink2_moe_{fam}_tc_down{t}{sfx}");
                let (mut pw, mut ps) = (w2.ptr, s2.ptr);
                let (mut px, mut pxs, mut pxg) = (ac.ptr, asc.ptr, ag.ptr);
                let mut po = dn_out.ptr;
                run_smem(
                    ctx,
                    m,
                    &name,
                    grid,
                    block,
                    smem,
                    attr,
                    &mut args![pw, ps, pa, px, pxs, pxg, pc, pp, eb, ee, po],
                )
                .map_err(|e| format!("{name} [{begin}, {end}): {e}"))?;
            }
        }
    }
    // MXFP8: all 128 experts, gate/up input `[B, 144]` u128 + `[B, 18]` u32 scales,
    // down input `[P, 72]` u128 + `[P, 9]` u32 scales.
    let local = e - short;
    let (x8, x8s) = (zeros(tokens * 144 * 16)?, zeros(tokens * 18 * 4)?);
    let (a8, a8s) = (zeros(p * 72 * 16)?, zeros(p * 9 * 4)?);
    for (u4, sfx) in [
        ("", ""),
        ("", "_packed_scales"),
        ("_u4", ""),
        ("_u4", "_packed_scales"),
    ] {
        // Indexed planes: a 16-byte table, then 8 bytes per 16 logical codes.
        let plane = |rows: usize, u128s: usize| {
            if u4.is_empty() {
                zeros(local * rows * u128s * 16)
            } else {
                zeros(16 + local * rows * u128s * 8)
            }
        };
        let (w13, w2) = (plane(2 * ff, 144)?, plane(d, 72)?);
        let packed = !sfx.is_empty();
        let s13 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 72, 3))?
        } else {
            noise(ctx, &mut rng, e * 2 * ff * 18 * 4)?
        };
        let s2 = if packed {
            noise(ctx, &mut rng, packed_scale_bytes(e * d * 36, 3))?
        } else {
            noise(ctx, &mut rng, e * d * 9 * 4)?
        };
        for (t, block, tile, smem, attr) in [
            ("", 512u32, 128usize, 77_840u32, 78_336i32),
            ("_t160", 256, 160, 87_568, 88_064),
        ] {
            let grid = (18u32, (p.div_ceil(tile) + e) as u32, 1);
            let name = format!("ink2_moe_mxfp8_tc_up_situ{t}{u4}{sfx}");
            let (mut pw, mut ps, mut px, mut pxs) = (w13.ptr, s13.ptr, x8.ptr, x8s.ptr);
            let (mut pc, mut pt, mut pp, mut po) = (cnt.ptr, tok.ptr, pair.ptr, up_out.ptr);
            run_smem(
                ctx,
                m,
                &name,
                grid,
                block,
                smem,
                attr,
                &mut args![pw, ps, px, pxs, pc, pt, pp, po],
            )
            .map_err(|e| format!("{name}: {e}"))?;
            let name = format!("ink2_moe_mxfp8_tc_down{t}{u4}{sfx}");
            let (mut pw, mut ps, mut px, mut pxs) = (w2.ptr, s2.ptr, a8.ptr, a8s.ptr);
            let mut po = dn_out.ptr;
            run_smem(
                ctx,
                m,
                &name,
                grid,
                block,
                smem,
                attr,
                &mut args![pw, ps, px, pxs, pc, pp, po],
            )
            .map_err(|e| format!("{name}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_tc_moe_prefill_kernels() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    tc_moe_cases(&ctx, 0)
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
fn exact_size_tc_moe_red_control_overread() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    // Weight planes one expert short of the window: expert 127 reads past the end.
    let _ = tc_moe_cases(&ctx, 1);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_flash_attention_kernels() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    flash_cases(&ctx, 0)
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
fn exact_size_flash_red_control_overread() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    // Full-attention caches one row short of `base + B`.
    let _ = flash_cases(&ctx, 1);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_moe_decode_kernels() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    moe_cases(&ctx, 9, [8, 0, 3, 8, 1, 7, 2, 5])
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
fn exact_size_moe_red_control_overread() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    // Expert planes for 8 experts, routed to a ninth.
    let _ = moe_cases(&ctx, 8, [8, 0, 3, 8, 1, 7, 2, 5]);
    Ok(())
}

fn attn_q8_16_2t_cases(ctx: &Arc<CudaContextHandle>, overread_rows: usize) -> Result<(), String> {
    let m = module(ctx)?;
    let mut rng = Lcg(0xA77E_1627);
    let make_f32 =
        |rng: &mut Lcg, n: usize| -> Vec<f32> { (0..n).map(|_| rng.unit() * 2.0 - 1.0).collect() };
    let upload_f32 = |vals: &[f32]| -> Result<DeviceBuf, String> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        DeviceBuf::from_host_bytes(ctx, &bytes)
    };
    let make_bf16_w = |rng: &mut Lcg, rows: usize, cols: usize| -> (Vec<i8>, Vec<u16>, Vec<f32>) {
        let mut bf16_bytes = vec![0u8; rows * cols * 2];
        for chunk in bf16_bytes.as_chunks_mut::<2>().0 {
            let b = f32_to_bf16_rn((rng.unit() * 2.0 - 1.0) * 0.25);
            *chunk = b.to_le_bytes();
        }
        let mut c = vec![0u8; rows * cols];
        let mut s = vec![0u8; rows * (cols / 16) * 2];
        pack_q8_16_bf16_rows(&bf16_bytes, cols, &mut c, &mut s);
        let codes: Vec<i8> = c.iter().map(|&u| u as i8).collect();
        let sc_u16: Vec<u16> = s
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect();
        let sc_f32: Vec<f32> = sc_u16.iter().map(|&b| bf16_to_f32(b)).collect();
        (codes, sc_u16, sc_f32)
    };
    let upload_w = |codes: &[i8], sc_u16: &[u16]| -> Result<(DeviceBuf, DeviceBuf), String> {
        let cb: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
        let sb: Vec<u8> = sc_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
        Ok((
            DeviceBuf::from_host_bytes(ctx, &cb)?,
            DeviceBuf::from_host_bytes(ctx, &sb)?,
        ))
    };
    let read_i8 = |buf: &DeviceBuf, len: usize| -> Result<Vec<i8>, String> {
        let mut raw = vec![0u8; len];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(raw.as_mut_ptr().cast(), buf.ptr, len),
                "dtoh_i8",
            )?;
        }
        Ok(raw.into_iter().map(|u| u as i8).collect())
    };
    let read_f32 = |buf: &DeviceBuf, len: usize| -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; len];
        buf.copy_to_host_f32(&mut out)?;
        Ok(out)
    };
    let cpu_dot_2t = |w_c: &[i8],
                      w_s: &[f32],
                      x_c: &[i8],
                      x_s: &[f32],
                      cols: usize,
                      r: usize,
                      t: usize|
     -> f32 {
        let cols16 = cols / 16;
        let x_hi_c = &x_c[t * 2 * cols..t * 2 * cols + cols];
        let x_lo_c = &x_c[t * 2 * cols + cols..(t + 1) * 2 * cols];
        let x_hi_s = &x_s[t * 2 * cols16..t * 2 * cols16 + cols16];
        let x_lo_s = &x_s[t * 2 * cols16 + cols16..(t + 1) * 2 * cols16];
        let mut acc = 0.0f64;
        for g in 0..cols16 {
            let mut d_hi = 0i64;
            let mut d_lo = 0i64;
            for j in 0..16 {
                let wv = w_c[r * cols + g * 16 + j] as i64;
                d_hi += wv * x_hi_c[g * 16 + j] as i64;
                d_lo += wv * x_lo_c[g * 16 + j] as i64;
            }
            acc += w_s[r * cols16 + g] as f64
                * (d_hi as f64 * x_hi_s[g] as f64 + d_lo as f64 * x_lo_s[g] as f64);
        }
        acc as f32
    };

    // 1. `ink2_quant_q8_16_2t_b` (`cols = 2304` and `3072`, `B = 5`)
    let f_quant = func(ctx, m, "ink2_quant_q8_16_2t_b")?;
    let b = 5usize;
    let x2304 = make_f32(&mut rng, b * 2304);
    let d_x2304 = upload_f32(&x2304)?;
    let d_xc2304 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 2304)?;
    let d_xs2304 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 144 * 4)?;
    {
        let (mut px, mut pq, mut ps, mut c) = (d_x2304.ptr, d_xc2304.ptr, d_xs2304.ptr, 2304i32);
        run(ctx, f_quant, (36, b as u32), 32, &mut args![px, pq, ps, c])?;
    }
    let xc2304 = read_i8(&d_xc2304, b * 2 * 2304)?;
    let xs2304 = read_f32(&d_xs2304, b * 2 * 144)?;
    for t in 0..b {
        for c in 0..2304 {
            let g = c / 16;
            let rec = xc2304[t * 2 * 2304 + c] as f32 * xs2304[t * 2 * 144 + g]
                + xc2304[t * 2 * 2304 + 2304 + c] as f32 * xs2304[t * 2 * 144 + 144 + g];
            let err = (rec - x2304[t * 2304 + c]).abs();
            if err > 2e-4 {
                return Err(format!("quant_q8_16_2t_b recon err {err} at ({t}, {c})"));
            }
        }
    }

    let x3072 = make_f32(&mut rng, b * 3072);
    let d_x3072 = upload_f32(&x3072)?;
    let d_xc3072 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 3072)?;
    let d_xs3072 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 192 * 4)?;
    {
        let (mut px, mut pq, mut ps, mut c) = (d_x3072.ptr, d_xc3072.ptr, d_xs3072.ptr, 3072i32);
        run(ctx, f_quant, (48, b as u32), 32, &mut args![px, pq, ps, c])?;
    }
    let xc3072 = read_i8(&d_xc3072, b * 2 * 3072)?;
    let xs3072 = read_f32(&d_xs3072, b * 2 * 192)?;

    // 2. `ink2_q8_16_2t_gemm_c2304_r8_b8` (ragged `rows = 19`, `B = 5` & `0-ULP` vs `B = 1`)
    let f_c2304 = func(ctx, m, "ink2_q8_16_2t_gemm_c2304_r8_b8")?;
    let rows = 19usize;
    let (wc, ws_u16, ws_f32) = make_bf16_w(&mut rng, rows, 2304);
    let (d_wc, d_ws) = upload_w(&wc, &ws_u16)?;
    let rows_claimed = rows + overread_rows;
    let d_y = DeviceBuf::alloc_zeroed(ctx, b * rows_claimed * 4)?;
    {
        let (mut pw, mut pws, mut px, mut pxs, mut py) =
            (d_wc.ptr, d_ws.ptr, d_xc2304.ptr, d_xs2304.ptr, d_y.ptr);
        let (mut r, mut bb, mut ys) = (rows_claimed as i32, b as i32, rows_claimed as i32);
        let gx = (rows_claimed as u32).div_ceil(8);
        run(
            ctx,
            f_c2304,
            (gx, 1),
            256,
            &mut args![pw, pws, px, pxs, py, r, bb, ys],
        )?;
    }
    if overread_rows > 0 {
        return Ok(());
    }
    let got_y = read_f32(&d_y, b * rows)?;
    let mut want_y = vec![0.0f32; b * rows];
    for t in 0..b {
        for r in 0..rows {
            want_y[t * rows + r] = cpu_dot_2t(&wc, &ws_f32, &xc2304, &xs2304, 2304, r, t);
        }
    }
    check("ink2_q8_16_2t_gemm_c2304_r8_b8", &got_y, &want_y)?;

    // Verify `0-ULP` bit-identity between `_r1` (`B = 1`), `_r8_b8` (`B = 1`), and `_r8_b8` (`B = 5`)!
    let f_c2304_r1 = func(ctx, m, "ink2_q8_16_2t_gemv_c2304_r1")?;
    let d_y1 = DeviceBuf::alloc_zeroed(ctx, rows * 4)?;
    let d_y1_r1 = DeviceBuf::alloc_zeroed(ctx, rows * 4)?;
    for t in [0usize, 3, 4] {
        let mut pw = d_wc.ptr;
        let mut pws = d_ws.ptr;
        let mut px = d_xc2304.ptr + (t * 2 * 2304) as u64;
        let mut pxs = d_xs2304.ptr + (t * 2 * 144 * 4) as u64;
        let mut py = d_y1.ptr;
        let (mut r, mut bb, mut ys) = (rows as i32, 1i32, rows as i32);
        run(
            ctx,
            f_c2304,
            ((rows as u32).div_ceil(8), 1),
            256,
            &mut args![pw, pws, px, pxs, py, r, bb, ys],
        )?;
        let mut py_r1 = d_y1_r1.ptr;
        run(
            ctx,
            f_c2304_r1,
            ((rows as u32).div_ceil(8), 1),
            256,
            &mut args![pw, pws, px, pxs, py_r1, r],
        )?;
        let y1 = read_f32(&d_y1, rows)?;
        let y1_r1 = read_f32(&d_y1_r1, rows)?;
        for r_idx in 0..rows {
            if y1[r_idx].to_bits() != got_y[t * rows + r_idx].to_bits()
                || y1_r1[r_idx].to_bits() != got_y[t * rows + r_idx].to_bits()
            {
                return Err(format!(
                    "c2304 0-ULP mismatch at t={t}, r={r_idx}: r1 {} / B=1 {} vs B=5 {}",
                    y1_r1[r_idx],
                    y1[r_idx],
                    got_y[t * rows + r_idx]
                ));
            }
        }
    }

    // 3. `ink2_q8_16_2t_gemm_c3072_r8_b8` (ragged `rows = 19`, `B = 5` & `0-ULP` vs `B = 1`)
    let f_c3072 = func(ctx, m, "ink2_q8_16_2t_gemm_c3072_r8_b8")?;
    let (wc3, ws3_u16, ws3_f32) = make_bf16_w(&mut rng, rows, 3072);
    let (d_wc3, d_ws3) = upload_w(&wc3, &ws3_u16)?;
    let d_y3 = DeviceBuf::alloc_zeroed(ctx, b * rows * 4)?;
    {
        let (mut pw, mut pws, mut px, mut pxs, mut py) =
            (d_wc3.ptr, d_ws3.ptr, d_xc3072.ptr, d_xs3072.ptr, d_y3.ptr);
        let (mut r, mut bb, mut ys) = (rows as i32, b as i32, rows as i32);
        run(
            ctx,
            f_c3072,
            ((rows as u32).div_ceil(8), 1),
            256,
            &mut args![pw, pws, px, pxs, py, r, bb, ys],
        )?;
    }
    let got_y3 = read_f32(&d_y3, b * rows)?;
    let mut want_y3 = vec![0.0f32; b * rows];
    for t in 0..b {
        for r in 0..rows {
            want_y3[t * rows + r] = cpu_dot_2t(&wc3, &ws3_f32, &xc3072, &xs3072, 3072, r, t);
        }
    }
    check("ink2_q8_16_2t_gemm_c3072_r8_b8", &got_y3, &want_y3)?;
    let f_c3072_r1 = func(ctx, m, "ink2_q8_16_2t_gemv_c3072_r1")?;
    {
        let (mut pw, mut pws, mut px, mut pxs, mut py, mut r) = (
            d_wc3.ptr,
            d_ws3.ptr,
            d_xc3072.ptr,
            d_xs3072.ptr,
            d_y1_r1.ptr,
            rows as i32,
        );
        run(
            ctx,
            f_c3072_r1,
            ((rows as u32).div_ceil(8), 1),
            256,
            &mut args![pw, pws, px, pxs, py, r],
        )?;
        let y3_r1 = read_f32(&d_y1_r1, rows)?;
        for r_idx in 0..rows {
            if y3_r1[r_idx].to_bits() != got_y3[r_idx].to_bits() {
                return Err(format!("c3072 r1 vs r8_b8 0-ULP mismatch at {r_idx}"));
            }
        }
    }

    // 4. `ink2_rmsnorm_quant_q8_16_2t_b` (`count = 3`, `B = 5`) + `ink2_q8_16_2t_qkv3_r8_b8`
    let f_rms = func(ctx, m, "ink2_rmsnorm_quant_q8_16_2t_b")?;
    let inp3 = make_f32(&mut rng, 3 * b * 2304);
    let d_inp3 = upload_f32(&inp3)?;
    let gamma_bytes: Vec<u8> = (0..3 * 2304)
        .flat_map(|_| f32_to_bf16_rn(0.8 + 0.4 * rng.unit()).to_le_bytes())
        .collect();
    let d_gamma3 = DeviceBuf::from_host_bytes(ctx, &gamma_bytes)?;
    let d_q3 = DeviceBuf::alloc_zeroed(ctx, 3 * b * 2 * 2304)?;
    let d_s3 = DeviceBuf::alloc_zeroed(ctx, 3 * b * 2 * 144 * 4)?;
    {
        let (mut pin, mut pg, mut pq, mut ps, mut bb) =
            (d_inp3.ptr, d_gamma3.ptr, d_q3.ptr, d_s3.ptr, b as i32);
        run(
            ctx,
            f_rms,
            (b as u32, 3),
            256,
            &mut args![pin, pg, pq, ps, bb],
        )?;
    }
    let q3_c = read_i8(&d_q3, 3 * b * 2 * 2304)?;
    let q3_s = read_f32(&d_s3, 3 * b * 2 * 144)?;

    let f_qkv3 = func(ctx, m, "ink2_q8_16_2t_qkv3_r8_b8")?;
    let (rq, rkv) = (19usize, 11usize);
    let (wqc, wqs_u16, wqs_f32) = make_bf16_w(&mut rng, rq, 2304);
    let (wkc, wks_u16, wks_f32) = make_bf16_w(&mut rng, rkv, 2304);
    let (wvc, wvs_u16, wvs_f32) = make_bf16_w(&mut rng, rkv, 2304);
    let (d_wqc, d_wqs) = upload_w(&wqc, &wqs_u16)?;
    let (d_wkc, d_wks) = upload_w(&wkc, &wks_u16)?;
    let (d_wvc, d_wvs) = upload_w(&wvc, &wvs_u16)?;
    let d_yq = DeviceBuf::alloc_zeroed(ctx, b * rq * 4)?;
    let d_yk = DeviceBuf::alloc_zeroed(ctx, b * rkv * 4)?;
    let d_yv = DeviceBuf::alloc_zeroed(ctx, b * rkv * 4)?;
    {
        let (mut pwq, mut pwqs) = (d_wqc.ptr, d_wqs.ptr);
        let (mut pwk, mut pwks) = (d_wkc.ptr, d_wks.ptr);
        let (mut pwv, mut pwvs) = (d_wvc.ptr, d_wvs.ptr);
        let (mut px, mut pxs) = (d_q3.ptr, d_s3.ptr);
        let (mut pyq, mut pyk, mut pyv) = (d_yq.ptr, d_yk.ptr, d_yv.ptr);
        let (mut rqi, mut rkvi, mut yqs, mut bb) = (rq as i32, rkv as i32, rq as i32, b as i32);
        let gx = (rq as u32).div_ceil(8) + 2 * (rkv as u32).div_ceil(8);
        run(
            ctx,
            f_qkv3,
            (gx, 1),
            256,
            &mut args![pwq, pwqs, pwk, pwks, pwv, pwvs, px, pxs, pyq, pyk, pyv, rqi, rkvi, yqs, bb],
        )?;
    }
    let got_yq = read_f32(&d_yq, b * rq)?;
    let got_yk = read_f32(&d_yk, b * rkv)?;
    let got_yv = read_f32(&d_yv, b * rkv)?;
    let mut want_yq = vec![0.0f32; b * rq];
    let mut want_yk = vec![0.0f32; b * rkv];
    let mut want_yv = vec![0.0f32; b * rkv];
    for t in 0..b {
        for r in 0..rq {
            want_yq[t * rq + r] = cpu_dot_2t(&wqc, &wqs_f32, &q3_c, &q3_s, 2304, r, t);
        }
        for r in 0..rkv {
            want_yk[t * rkv + r] = cpu_dot_2t(
                &wkc,
                &wks_f32,
                &q3_c[b * 2 * 2304..],
                &q3_s[b * 2 * 144..],
                2304,
                r,
                t,
            );
            want_yv[t * rkv + r] = cpu_dot_2t(
                &wvc,
                &wvs_f32,
                &q3_c[2 * b * 2 * 2304..],
                &q3_s[2 * b * 2 * 144..],
                2304,
                r,
                t,
            );
        }
    }
    check("ink2_q8_16_2t_qkv3_r8_b8(q)", &got_yq, &want_yq)?;
    check("ink2_q8_16_2t_qkv3_r8_b8(k)", &got_yk, &want_yk)?;
    check("ink2_q8_16_2t_qkv3_r8_b8(v)", &got_yv, &want_yv)?;
    let f_qkv3_r1 = func(ctx, m, "ink2_q8_16_2t_qkv3_gemv_r1")?;
    let d_yq1 = DeviceBuf::alloc_zeroed(ctx, rq * 4)?;
    let d_yk1 = DeviceBuf::alloc_zeroed(ctx, rkv * 4)?;
    let d_yv1 = DeviceBuf::alloc_zeroed(ctx, rkv * 4)?;
    let d_q3_b1 = DeviceBuf::alloc_zeroed(ctx, 3 * 2 * 2304)?;
    let d_s3_b1 = DeviceBuf::alloc_zeroed(ctx, 3 * 2 * 144 * 4)?;
    {
        // Extract `t = 0` from `[3, B, ...]` into `[3, 1, ...]`
        for p in 0..3usize {
            let c_src = &q3_c[p * b * 2 * 2304..p * b * 2 * 2304 + 2 * 2304];
            let cb: Vec<u8> = c_src.iter().map(|&c| c as u8).collect();
            d_q3_b1.copy_from_host_at(p * 2 * 2304, &cb)?;
            let s_src = &q3_s[p * b * 2 * 144..p * b * 2 * 144 + 2 * 144];
            let sb: Vec<u8> = s_src.iter().flat_map(|f| f.to_le_bytes()).collect();
            d_s3_b1.copy_from_host_at(p * 2 * 144 * 4, &sb)?;
        }
        let (mut pwq, mut pwqs) = (d_wqc.ptr, d_wqs.ptr);
        let (mut pwk, mut pwks) = (d_wkc.ptr, d_wks.ptr);
        let (mut pwv, mut pwvs) = (d_wvc.ptr, d_wvs.ptr);
        let (mut px, mut pxs) = (d_q3_b1.ptr, d_s3_b1.ptr);
        let (mut pyq, mut pyk, mut pyv) = (d_yq1.ptr, d_yk1.ptr, d_yv1.ptr);
        let (mut rqi, mut rkvi) = (rq as i32, rkv as i32);
        let gx = (rq as u32).div_ceil(8) + 2 * (rkv as u32).div_ceil(8);
        run(
            ctx,
            f_qkv3_r1,
            (gx, 1),
            256,
            &mut args![pwq, pwqs, pwk, pwks, pwv, pwvs, px, pxs, pyq, pyk, pyv, rqi, rkvi],
        )?;
        let yq1 = read_f32(&d_yq1, rq)?;
        let yk1 = read_f32(&d_yk1, rkv)?;
        let yv1 = read_f32(&d_yv1, rkv)?;
        for i in 0..rq {
            if yq1[i].to_bits() != got_yq[i].to_bits() {
                return Err(format!("qkv3_r1 q 0-ULP mismatch at {i}"));
            }
        }
        for i in 0..rkv {
            if yk1[i].to_bits() != got_yk[i].to_bits() || yv1[i].to_bits() != got_yv[i].to_bits() {
                return Err(format!("qkv3_r1 kv 0-ULP mismatch at {i}"));
            }
        }
    }

    // 5. `ink2_depth_mix_rmsnorm_quant_q8_16_2t_b` (`n_q = 3`, `B_out = 5`)
    let f_dm = func(ctx, m, "ink2_depth_mix_rmsnorm_quant_q8_16_2t_b")?;
    let d_blocks = upload_f32(&make_f32(&mut rng, 2 * b * 2304))?;
    let d_cur = upload_f32(&make_f32(&mut rng, b * 2304))?;
    let d_queries = upload_f32(&make_f32(&mut rng, 3 * 2304))?;
    {
        let (mut pb, mut nb, mut sb, mut bo, mut bout) =
            (d_blocks.ptr, 2i32, b as i32, 0i32, b as i32);
        let (mut pc, mut ac, mut pq, mut pg, mut poq, mut pos) = (
            d_cur.ptr,
            1i32,
            d_queries.ptr,
            d_gamma3.ptr,
            d_q3.ptr,
            d_s3.ptr,
        );
        run(
            ctx,
            f_dm,
            (3, b as u32),
            256,
            &mut args![pb, nb, sb, bo, bout, pc, ac, pq, pg, poq, pos],
        )?;
    }

    // 6. `ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8` (`2304` rows, `B = 5` & `0-ULP` vs unfused)
    let f_wo_sc = func(ctx, m, "ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8")?;
    let (woc, wos_u16, _) = make_bf16_w(&mut rng, 2304, 3072);
    let (d_woc, d_wos) = upload_w(&woc, &wos_u16)?;
    let d_wo_unfused = DeviceBuf::alloc_zeroed(ctx, b * 2304 * 4)?;
    {
        let (mut pw, mut pws, mut px, mut pxs, mut py) = (
            d_woc.ptr,
            d_wos.ptr,
            d_xc3072.ptr,
            d_xs3072.ptr,
            d_wo_unfused.ptr,
        );
        let (mut r, mut bb, mut ys) = (2304i32, b as i32, 2304i32);
        run(
            ctx,
            f_c3072,
            (288, 1),
            256,
            &mut args![pw, pws, px, pxs, py, r, bb, ys],
        )?;
    }
    let wo_unfused = read_f32(&d_wo_unfused, b * 2304)?;
    let w_conv4 = make_f32(&mut rng, 2304 * 4);
    let hist_init = make_f32(&mut rng, 2304 * 3);
    let cur_init = make_f32(&mut rng, b * 2304);
    let d_w_conv4 = upload_f32(&w_conv4)?;
    let d_hist = upload_f32(&hist_init)?;
    let d_cur_io = upload_f32(&cur_init)?;
    let d_save = DeviceBuf::alloc_zeroed(ctx, b * 2304 * 4)?;
    let d_seq = DeviceBuf::alloc_zeroed(ctx, (3 + b) * 2304 * 4)?;
    {
        let (mut pw, mut pws, mut px, mut pxs) = (d_woc.ptr, d_wos.ptr, d_xc3072.ptr, d_xs3072.ptr);
        let (mut pwc, mut phist, mut pcur, mut psave, mut pseq) = (
            d_w_conv4.ptr,
            d_hist.ptr,
            d_cur_io.ptr,
            d_save.ptr,
            d_seq.ptr,
        );
        let (mut bb, mut dr) = (b as i32, 1i32);
        run(
            ctx,
            f_wo_sc,
            (288, 1),
            256,
            &mut args![pw, pws, px, pxs, pwc, phist, pcur, psave, pseq, bb, dr],
        )?;
    }
    let save_got = read_f32(&d_save, b * 2304)?;
    let seq_got = read_f32(&d_seq, (3 + b) * 2304)?;
    let cur_after_b5 = read_f32(&d_cur_io, 2304)?;
    for i in 0..b * 2304 {
        if save_got[i].to_bits() != cur_init[i].to_bits() {
            return Err(format!("wo_conv4_save save_prev mismatch at {i}"));
        }
        if seq_got[3 * 2304 + i].to_bits() != wo_unfused[i].to_bits() {
            return Err(format!("wo_conv4_save 0-ULP x mismatch at {i}"));
        }
    }
    let f_wo_sc_r1 = func(ctx, m, "ink2_wo_conv4_save_q8_16_2t_c3072_r1")?;
    let d_hist_r1 = upload_f32(&hist_init)?;
    let d_cur_r1 = upload_f32(&cur_init[..2304])?;
    let d_save_r1 = DeviceBuf::alloc_zeroed(ctx, 2304 * 4)?;
    let d_xc3072_b1 = DeviceBuf::from_host_bytes(
        ctx,
        &xc3072[..2 * 3072]
            .iter()
            .map(|&c| c as u8)
            .collect::<Vec<_>>(),
    )?;
    let d_xs3072_b1 = upload_f32(&xs3072[..2 * 192])?;
    {
        let (mut pw, mut pws, mut px, mut pxs) =
            (d_woc.ptr, d_wos.ptr, d_xc3072_b1.ptr, d_xs3072_b1.ptr);
        let (mut pwc, mut phist, mut pcur, mut psave, mut dr) = (
            d_w_conv4.ptr,
            d_hist_r1.ptr,
            d_cur_r1.ptr,
            d_save_r1.ptr,
            1i32,
        );
        run(
            ctx,
            f_wo_sc_r1,
            (288, 1),
            256,
            &mut args![pw, pws, px, pxs, pwc, phist, pcur, psave, dr],
        )?;
        let cur_r1 = read_f32(&d_cur_r1, 2304)?;
        for i in 0..2304 {
            if cur_r1[i].to_bits() != cur_after_b5[i].to_bits() {
                return Err(format!("wo_conv4_save_r1 vs r8_b8 0-ULP mismatch at {i}"));
            }
        }
    }

    // 7. `ink2_gqa_attn_g1_q8_16_2t_decode` & `ink2_gqa_attn_split_fused_q8_16_2t_dec`
    let f_g1 = func(ctx, m, "ink2_gqa_attn_g1_q8_16_2t_decode")?;
    let f_sf = func(ctx, m, "ink2_gqa_attn_split_fused_q8_16_2t_dec")?;
    let ba = 3usize;
    let kv_cap = 160usize;
    let qrgs_stride = 6552usize;
    let d_qrgs = upload_f32(&make_f32(&mut rng, ba * qrgs_stride))?;
    let rel_bytes: Vec<u8> = (0..16 * 1024)
        .flat_map(|_| f32_to_bf16_rn((rng.unit() - 0.5) * 0.1).to_le_bytes())
        .collect();
    let d_rel = DeviceBuf::from_host_bytes(ctx, &rel_bytes)?;
    let kv_bytes: Vec<u8> = (0..kv_cap * 1024 * 2).map(|_| rng.next() as u8).collect();
    // Clamp random FP16 exponents away from Inf/NaN (`0x3800..0x3bff`)
    let safe_f16: Vec<u8> = kv_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|&b| {
            let u = (u16::from_le_bytes(b) & 0x03FF) | 0x3800;
            u.to_le_bytes()
        })
        .collect();
    let d_kc = DeviceBuf::from_host_bytes(ctx, &safe_f16)?;
    let d_vc = DeviceBuf::from_host_bytes(ctx, &safe_f16)?;
    let d_pos = DeviceBuf::from_host_bytes(ctx, &130i32.to_le_bytes())?;
    let d_aq = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 3072)?;
    let d_as = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 192 * 4)?;
    {
        let (mut pqrgs, mut qst, mut prp, mut pkc, mut pvc) = (
            d_qrgs.ptr,
            qrgs_stride as i32,
            d_rel.ptr,
            d_kc.ptr,
            d_vc.ptr,
        );
        let (mut pks, mut pvs): (CUdeviceptr, CUdeviceptr) = (0, 0);
        let (mut ppos, mut cap, mut ig, mut pq8, mut psc) =
            (d_pos.ptr, kv_cap as i32, 1i32, d_aq.ptr, d_as.ptr);
        run(
            ctx,
            f_g1,
            (8, ba as u32),
            256,
            &mut args![pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, pq8, psc],
        )?;
    }
    let g1_c = read_i8(&d_aq, ba * 2 * 3072)?;
    let g1_s = read_f32(&d_as, ba * 2 * 192)?;

    let g_split = 4u32;
    let d_part_ml = DeviceBuf::alloc_zeroed(ctx, ba * 24 * (g_split as usize) * 2 * 4)?;
    let d_part_o = DeviceBuf::alloc_zeroed(ctx, ba * 24 * (g_split as usize) * 128 * 4)?;
    let d_done = DeviceBuf::alloc_zeroed(ctx, ba * 8 * 4)?;
    let d_aq2 = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 3072)?;
    let d_as2 = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 192 * 4)?;
    {
        let (mut pqrgs, mut qst, mut prp, mut pkc, mut pvc) = (
            d_qrgs.ptr,
            qrgs_stride as i32,
            d_rel.ptr,
            d_kc.ptr,
            d_vc.ptr,
        );
        let (mut pks, mut pvs): (CUdeviceptr, CUdeviceptr) = (0, 0);
        let (mut ppos, mut cap, mut ig) = (d_pos.ptr, kv_cap as i32, 1i32);
        let (mut pml, mut po, mut pdone, mut pq8, mut psc) = (
            d_part_ml.ptr,
            d_part_o.ptr,
            d_done.ptr,
            d_aq2.ptr,
            d_as2.ptr,
        );
        run(
            ctx,
            f_sf,
            (8 * ba as u32, g_split),
            256,
            &mut args![
                pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, pml, po, pdone, pq8, psc
            ],
        )?;
    }
    let sf_c = read_i8(&d_aq2, ba * 2 * 3072)?;
    let sf_s = read_f32(&d_as2, ba * 2 * 192)?;
    for i in 0..ba * 3072 {
        let t = i / 3072;
        let c = i % 3072;
        let g = c / 16;
        let v1 = g1_c[t * 2 * 3072 + c] as f32 * g1_s[t * 2 * 192 + g]
            + g1_c[t * 2 * 3072 + 3072 + c] as f32 * g1_s[t * 2 * 192 + 192 + g];
        let v2 = sf_c[t * 2 * 3072 + c] as f32 * sf_s[t * 2 * 192 + g]
            + sf_c[t * 2 * 3072 + 3072 + c] as f32 * sf_s[t * 2 * 192 + 192 + g];
        if !v1.is_finite() || !v2.is_finite() || (v1 - v2).abs() > 1e-3 {
            return Err(format!(
                "g1 vs split_fused q8_16_2t mismatch at {i}: {v1} vs {v2}"
            ));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_attn_q8_16_2t_kernels_match_cpu() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    attn_q8_16_2t_cases(&ctx, 0)
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
fn exact_size_attn_q8_16_2t_red_control_overread() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let _ = attn_q8_16_2t_cases(&ctx, 16);
    Ok(())
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
fn exact_size_red_control_overread() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let m = module(&ctx)?;
    let f = func(&ctx, m, "ink2_q8_dp4a_gemv")?;
    // Claims 33 rows over 17-row buffers: the result is garbage on purpose, only the
    // sanitizer report matters.
    let _ = gemm_case(&ctx, f, "red-control", 17, 2304, 1, None, (3, 1), 256, 33);
    Ok(())
}

fn prefill_arena_sanitizer_case(
    ctx: &Arc<CudaContextHandle>,
    red_shrink_bytes: usize,
) -> Result<(), String> {
    let m = module(ctx)?;
    let f_copy = func(ctx, m, "ink2_copy_d")?;
    let f_grp = func(ctx, m, "ink2_build_expert_groups_par_b")?;
    let cap = 64usize;
    // Use `has_flash_tc = false` (`splits = 0`) so Half 2 (`b_exp_pairs` at arena tail)
    // sits flush against the exact arena end, AND also test `has_flash_tc = true` (`splits = 16`)
    // where Half 1 (`d_attn_part_o` at arena tail) sits flush against the exact arena end!
    for &(splits, flash_tc) in &[(0usize, false), (16usize, true)] {
        let pb = PrefillBuffers::new_with_red_shrink(
            ctx,
            cap,
            splits,
            flash_tc,
            true,
            red_shrink_bytes,
        )?;
        let src_f32 = DeviceBuf::from_host_bytes(
            ctx,
            &(0..(cap * D))
                .flat_map(|i| ((i as f32) * 0.001 + 1.0).to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        // 1. Touch `taps[0..4]`, `d_b_prelude_block0` (`== taps[2]`), `d_b_prelude_x` (`== taps[3]`),
        //    `layer_workspace.attn_x_in`, `d_b_msgs_wide`, and `d_b_activations` via `ink2_copy_d`
        for &(dst, n_floats) in &[
            (pb.d_b_prelude_block0.ptr, cap * D),
            (pb.d_b_prelude_x.ptr, cap * D),
            (pb.layer_workspace.attn_x_in, cap * D),
            (pb.d_b_msgs_wide.ptr, cap * D),
            (pb.d_b_activations.ptr, cap * D),
        ] {
            let (mut ps, mut pd, mut n) = (src_f32.ptr, dst, n_floats as i32);
            run(
                ctx,
                f_copy,
                ((n_floats as u32).div_ceil(256), 1),
                256,
                &mut args![ps, pd, n],
            )?;
        }
        if flash_tc {
            // Touch exact last floats of `d_attn_part_o` at Half 1 arena tail:
            let part_o_floats = pb.d_attn_part_o.byte_len / 4;
            let tail_n = part_o_floats.min(cap * D);
            let tail_dst = pb.d_attn_part_o.ptr + ((part_o_floats - tail_n) * 4) as u64;
            let (mut ps, mut pd, mut n) = (src_f32.ptr, tail_dst, tail_n as i32);
            run(
                ctx,
                f_copy,
                ((tail_n as u32).div_ceil(256), 1),
                256,
                &mut args![ps, pd, n],
            )?;
        } else {
            // Touch exact `d_b_exp_toks` + `d_b_exp_pairs` up to Half 2 arena tail:
            let sel_ids: Vec<u8> = (0..(cap * TOP_K))
                .flat_map(|i| (((i * 17) % N_EXP) as i32).to_le_bytes())
                .collect();
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(
                        pb.d_b_sel_ids.ptr,
                        sel_ids.as_ptr().cast(),
                        sel_ids.len(),
                    ),
                    "HtoD(sel_ids)",
                )?;
            }
            let d_cnt = DeviceBuf::alloc_zeroed(ctx, N_EXP * 4)?;
            let (mut pids, mut pcnt, mut ptok, mut ppair, mut bi) = (
                pb.d_b_sel_ids.ptr,
                d_cnt.ptr,
                pb.d_b_exp_toks.ptr,
                pb.d_b_exp_pairs.ptr,
                cap as i32,
            );
            run(
                ctx,
                f_grp,
                (N_EXP as u32, 1),
                256,
                &mut args![pids, pcnt, ptok, ppair, bi],
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_prefill_arena_bounds() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    prefill_arena_sanitizer_case(&ctx, 0)
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds write"]
fn exact_size_prefill_arena_red_control_overrun() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let _ = prefill_arena_sanitizer_case(&ctx, 256);
    Ok(())
}

fn verify_moe_316_case(
    ctx: &Arc<CudaContextHandle>,
    red_shrink_cur_floats: usize,
) -> Result<(), String> {
    let m = module(ctx)?;
    let mut rng = Lcg(0x3160_2026);
    let f_grp_active = func(ctx, m, "ink2_build_expert_groups_active_b")?;
    let f_pack_stage = func(ctx, m, "ink2_pack_nvfp4_gate_stages")?;

    // Use `n_exp_alloc = 16` exact-sized expert planes (`sel_ids` strictly in `0..16`) so
    // the test allocates ~90 MiB total and runs in <0.5s under `memcheck` AND `racecheck`!
    let n_exp_alloc = 16usize;
    let w13_raw = noise(ctx, &mut rng, n_exp_alloc * D * FF)?;
    let w13_stage = DeviceBuf::alloc_zeroed(ctx, n_exp_alloc * D * FF)?;
    {
        let (mut ps, mut pd) = (w13_raw.ptr, w13_stage.ptr);
        run(
            ctx,
            f_pack_stage,
            (((2 * FF / 256) * (D / 64)) as u32, n_exp_alloc as u32),
            512,
            &mut args![ps, pd],
        )?;
    }
    let w13_tern = noise(ctx, &mut rng, n_exp_alloc * D * FF / 2)?;
    let s13_pk = noise(
        ctx,
        &mut rng,
        packed_scale_bytes(n_exp_alloc * 2 * FF * (D / 16), 6),
    )?;
    let a13 = f32s(
        ctx,
        &(0..N_EXP)
            .map(|i| 0.5 + (i as f32) * 0.01)
            .collect::<Vec<_>>(),
    )?;

    let w2_nv = noise(ctx, &mut rng, n_exp_alloc * D * (FF / 2))?;
    let w2_tern = noise(ctx, &mut rng, n_exp_alloc * D * (FF / 4))?;
    let s2_nv_pk = noise(
        ctx,
        &mut rng,
        packed_scale_bytes(n_exp_alloc * D * (FF / 16), 6),
    )?;
    let a2 = f32s(
        ctx,
        &(0..N_EXP)
            .map(|i| 0.4 + (i as f32) * 0.008)
            .collect::<Vec<_>>(),
    )?;

    let w2_mx = noise(ctx, &mut rng, n_exp_alloc * D * FF)?;
    let w2_mx_u4 = noise(ctx, &mut rng, 16 + n_exp_alloc * D * (FF / 2))?;
    let s2_mx_pk = noise(
        ctx,
        &mut rng,
        packed_scale_bytes(n_exp_alloc * D * (FF / 32), 3),
    )?;
    let w_conv4 = f32s(
        ctx,
        &(0..D * 4)
            .map(|_| (rng.unit() - 0.5) * 0.25)
            .collect::<Vec<_>>(),
    )?;

    for b in if red_shrink_cur_floats > 0 {
        vec![3usize]
    } else {
        vec![1usize, 3, 8]
    } {
        let pairs = b * TOP_K;
        let max_active = pairs.min(N_EXP) as u32;
        let mut sel_ids_h = Vec::with_capacity(pairs);
        let mut sel_wts_h = Vec::with_capacity(pairs);
        for bi in 0..b {
            for k in 0..TOP_K {
                // Distinct top-8 experts per token in `0..n_exp_alloc`, with realistic cross-token overlap!
                sel_ids_h.push(((bi * 3 + k * 2 + (k / 4)) % n_exp_alloc) as i32);
                sel_wts_h.push(0.05 + 0.03 * ((bi + k) as f32));
            }
        }
        let d_sel_ids = i32s(ctx, &sel_ids_h)?;
        let d_sel_wts = f32s(ctx, &sel_wts_h)?;
        let d_exp_counts = DeviceBuf::alloc_zeroed(ctx, N_EXP * 4)?;
        let d_exp_toks = DeviceBuf::alloc_zeroed(ctx, N_EXP * 64 * 4)?;
        let d_exp_pairs = DeviceBuf::alloc_zeroed(ctx, N_EXP * 64 * 4)?;
        let d_active_exps = DeviceBuf::alloc_zeroed(ctx, N_EXP * 4)?;
        {
            let (mut pids, mut pcnt, mut ptok, mut ppair, mut pact, mut bi) = (
                d_sel_ids.ptr,
                d_exp_counts.ptr,
                d_exp_toks.ptr,
                d_exp_pairs.ptr,
                d_active_exps.ptr,
                b as i32,
            );
            run(
                ctx,
                f_grp_active,
                (1, 1),
                128,
                &mut args![pids, pcnt, ptok, ppair, pact, bi],
            )?;
        }

        let x_q8 = noise(ctx, &mut rng, b * D)?;
        let x_sc16 = f32s(
            ctx,
            &(0..b * (D / 16))
                .map(|_| 0.005 + rng.unit() * 0.02)
                .collect::<Vec<_>>(),
        )?;

        if red_shrink_cur_floats == 0 {
            // 1. `0-ULP` parity of `StageMajor` `verify_up_stage_q8` & direct `ternary_verify_up` vs `M = 1` Solo:
            for (solo_name, ver_name, pw) in [
                (
                    "ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales",
                    "ink2_moe_nvfp4_dp4a_verify_up_stage_q8_packed_scales",
                    w13_stage.ptr,
                ),
                (
                    "ink2_moe_ternary_dp4a_up_half_q8_packed_scales",
                    "ink2_moe_ternary_dp4a_verify_up_half_q8_packed_scales",
                    w13_tern.ptr,
                ),
            ] {
                let f_solo_up = func(ctx, m, solo_name)?;
                let f_ver_up = func(ctx, m, ver_name)?;
                let solo_q8 = DeviceBuf::alloc_zeroed(ctx, pairs * FF)?;
                let solo_sc = DeviceBuf::alloc_zeroed(ctx, pairs * (FF / 16) * 4)?;
                for bi in 0..b {
                    let mut p_w = pw;
                    let mut p_s = s13_pk.ptr;
                    let mut p_a = a13.ptr;
                    let mut p_xq = x_q8.ptr + (bi * D) as u64;
                    let mut p_xs = x_sc16.ptr + (bi * (D / 16) * 4) as u64;
                    let mut p_id = d_sel_ids.ptr + (bi * TOP_K * 4) as u64;
                    let mut p_oq = solo_q8.ptr + (bi * TOP_K * FF) as u64;
                    let mut p_os = solo_sc.ptr + (bi * TOP_K * (FF / 16) * 4) as u64;
                    run(
                        ctx,
                        f_solo_up,
                        (72, 8),
                        512,
                        &mut args![p_w, p_s, p_a, p_xq, p_xs, p_id, p_oq, p_os],
                    )?;
                }
                let ver_q8 = DeviceBuf::alloc_zeroed(ctx, pairs * FF)?;
                let ver_sc = DeviceBuf::alloc_zeroed(ctx, pairs * (FF / 16) * 4)?;
                {
                    let (mut p_w, mut p_s, mut p_a) = (pw, s13_pk.ptr, a13.ptr);
                    let (mut p_xq, mut p_xs) = (x_q8.ptr, x_sc16.ptr);
                    let (mut p_ae, mut p_cnt, mut p_tok, mut p_pair) = (
                        d_active_exps.ptr,
                        d_exp_counts.ptr,
                        d_exp_toks.ptr,
                        d_exp_pairs.ptr,
                    );
                    let (mut p_oq, mut p_os) = (ver_q8.ptr, ver_sc.ptr);
                    run(
                        ctx,
                        f_ver_up,
                        (72, max_active),
                        512,
                        &mut args![
                            p_w, p_s, p_a, p_xq, p_xs, p_ae, p_cnt, p_tok, p_pair, p_oq, p_os
                        ],
                    )?;
                }
                let mut h_sq8 = vec![0u8; pairs * FF];
                let mut h_vq8 = vec![0u8; pairs * FF];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            h_sq8.as_mut_ptr().cast(),
                            solo_q8.ptr,
                            h_sq8.len(),
                        ),
                        "DtoH(solo_q8)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            h_vq8.as_mut_ptr().cast(),
                            ver_q8.ptr,
                            h_vq8.len(),
                        ),
                        "DtoH(ver_q8)",
                    )?;
                }
                if h_sq8 != h_vq8 {
                    return Err(format!("{ver_name} B={b}: Q8_16 codes diverged from Solo!"));
                }
                let mut h_ssc = vec![0f32; pairs * (FF / 16)];
                let mut h_vsc = vec![0f32; pairs * (FF / 16)];
                solo_sc.copy_to_host_f32(&mut h_ssc)?;
                ver_sc.copy_to_host_f32(&mut h_vsc)?;
                for (idx, (x, y)) in h_ssc.iter().zip(&h_vsc).enumerate() {
                    if x.to_bits() != y.to_bits() {
                        return Err(format!(
                            "{ver_name} B={b}: Q8_16 scale 0-ULP mismatch at {idx}: {x} vs {y}"
                        ));
                    }
                }
            }
        }

        // 2. `0-ULP` parity + exact-size bounds of fused `verify_down_conv` (`NVFP4`, `Ternary`, `MXFP8`, `MXFP8 u4`):
        let act_q8 = noise(ctx, &mut rng, pairs * FF)?;
        let act_sc16 = f32s(
            ctx,
            &(0..pairs * (FF / 16))
                .map(|_| 0.004 + rng.unit() * 0.015)
                .collect::<Vec<_>>(),
        )?;
        let hist_init: Vec<f32> = (0..D * 3).map(|_| (rng.unit() - 0.5) * 0.3).collect();
        let cur_init: Vec<f32> = (0..b * D).map(|_| (rng.unit() - 0.5) * 0.5).collect();

        if red_shrink_cur_floats > 0 {
            // Planted Red Control: shrink `cur_inout` by `red_shrink_cur_floats` so `b = B - 1` overruns!
            let f_ver_dn = func(ctx, m, "ink2_moe_nvfp4_dp4a_verify_down_conv_packed_scales")?;
            let d_hist = f32s(ctx, &hist_init)?;
            let d_cur_short = f32s(ctx, &cur_init[..b * D - red_shrink_cur_floats])?;
            let (mut pw, mut ps, mut pa) = (w2_nv.ptr, s2_nv_pk.ptr, a2.ptr);
            let (mut pq, mut pqs) = (act_q8.ptr, act_sc16.ptr);
            let (mut pae, mut pcnt, mut ppair, mut pwts) = (
                d_active_exps.ptr,
                d_exp_counts.ptr,
                d_exp_pairs.ptr,
                d_sel_wts.ptr,
            );
            let (mut pwc, mut phist, mut pcur, mut pseq, mut bi) =
                (w_conv4.ptr, d_hist.ptr, d_cur_short.ptr, 0u64, b as i32);
            let _ = run(
                ctx,
                f_ver_dn,
                ((D / 2) as u32, 1),
                256,
                &mut args![pw, ps, pa, pq, pqs, pae, pcnt, ppair, pwts, pwc, phist, pcur, pseq, bi],
            );
            return Ok(());
        }

        for (solo_dn_name, ver_dn_name, pw) in [
            (
                "ink2_moe_nvfp4_dp4a_down_xw_conv_packed_scales",
                "ink2_moe_nvfp4_dp4a_verify_down_conv_packed_scales",
                w2_nv.ptr,
            ),
            (
                "ink2_moe_ternary_dp4a_down_xw_conv_packed_scales",
                "ink2_moe_ternary_dp4a_verify_down_conv_packed_scales",
                w2_tern.ptr,
            ),
        ] {
            let f_solo = func(ctx, m, solo_dn_name)?;
            let f_ver = func(ctx, m, ver_dn_name)?;
            let d_hist_s = f32s(ctx, &hist_init)?;
            let d_cur_s = f32s(ctx, &cur_init)?;
            for bi in 0..b {
                let (mut p_w, mut p_s, mut p_a) = (pw, s2_nv_pk.ptr, a2.ptr);
                let mut p_aq = act_q8.ptr + (bi * TOP_K * FF) as u64;
                let mut p_as = act_sc16.ptr + (bi * TOP_K * (FF / 16) * 4) as u64;
                let mut p_id = d_sel_ids.ptr + (bi * TOP_K * 4) as u64;
                let mut p_wt = d_sel_wts.ptr + (bi * TOP_K * 4) as u64;
                let mut p_wc = w_conv4.ptr;
                let mut p_hi = d_hist_s.ptr;
                let mut p_cu = d_cur_s.ptr + (bi * D * 4) as u64;
                run(
                    ctx,
                    f_solo,
                    ((D / 2) as u32, 1),
                    256,
                    &mut args![p_w, p_s, p_a, p_aq, p_as, p_id, p_wt, p_wc, p_hi, p_cu],
                )?;
            }
            let d_hist_v = f32s(ctx, &hist_init)?;
            let d_cur_v = f32s(ctx, &cur_init)?;
            let d_seq_v = DeviceBuf::alloc_zeroed(ctx, (3 + b) * D * 4)?;
            {
                let (mut p_w, mut p_s, mut p_a) = (pw, s2_nv_pk.ptr, a2.ptr);
                let (mut p_aq, mut p_as) = (act_q8.ptr, act_sc16.ptr);
                let (mut p_ae, mut p_cnt, mut p_pair, mut p_wt) = (
                    d_active_exps.ptr,
                    d_exp_counts.ptr,
                    d_exp_pairs.ptr,
                    d_sel_wts.ptr,
                );
                let (mut p_wc, mut p_hi, mut p_cu, mut p_sq, mut bi) = (
                    w_conv4.ptr,
                    d_hist_v.ptr,
                    d_cur_v.ptr,
                    d_seq_v.ptr,
                    b as i32,
                );
                run(
                    ctx,
                    f_ver,
                    ((D / 2) as u32, 1),
                    256,
                    &mut args![
                        p_w, p_s, p_a, p_aq, p_as, p_ae, p_cnt, p_pair, p_wt, p_wc, p_hi, p_cu,
                        p_sq, bi
                    ],
                )?;
            }
            let mut hs_cur = vec![0f32; b * D];
            let mut hv_cur = vec![0f32; b * D];
            d_cur_s.copy_to_host_f32(&mut hs_cur)?;
            d_cur_v.copy_to_host_f32(&mut hv_cur)?;
            for (i, (x, y)) in hs_cur.iter().zip(&hv_cur).enumerate() {
                if x.to_bits() != y.to_bits() {
                    return Err(format!(
                        "{ver_dn_name} B={b}: cur 0-ULP mismatch at {i}: {x} vs {y}"
                    ));
                }
            }
            let mut hs_h = vec![0f32; D * 3];
            let mut hv_h = vec![0f32; D * 3];
            d_hist_s.copy_to_host_f32(&mut hs_h)?;
            d_hist_v.copy_to_host_f32(&mut hv_h)?;
            for (i, (x, y)) in hs_h.iter().zip(&hv_h).enumerate() {
                if x.to_bits() != y.to_bits() {
                    return Err(format!(
                        "{ver_dn_name} B={b}: hist3 0-ULP mismatch at {i}: {x} vs {y}"
                    ));
                }
            }
        }

        // 3. `MXFP8` & `MXFP8 u4` fused `verify_down_conv` vs `M = 1` Solo `mxfp8_down_xw_conv`:
        let act4_f32 = f32s(
            ctx,
            &(0..pairs * FF)
                .map(|_| (rng.unit() - 0.5) * 0.1)
                .collect::<Vec<_>>(),
        )?;
        for (solo_mx_name, ver_mx_name, pw) in [
            (
                "ink2_moe_mxfp8_down_xw_conv_packed_scales",
                "ink2_moe_mxfp8_verify_down_conv_packed_scales",
                w2_mx.ptr,
            ),
            (
                "ink2_moe_mxfp8_down_xw_conv_u4_packed_scales",
                "ink2_moe_mxfp8_verify_down_conv_u4_packed_scales",
                w2_mx_u4.ptr,
            ),
        ] {
            let f_solo = func(ctx, m, solo_mx_name)?;
            let f_ver = func(ctx, m, ver_mx_name)?;
            let d_hist_s = f32s(ctx, &hist_init)?;
            let d_cur_s = f32s(ctx, &cur_init)?;
            for bi in 0..b {
                let (mut p_w, mut p_s) = (pw, s2_mx_pk.ptr);
                let mut p_act = act4_f32.ptr + (bi * TOP_K * FF * 4) as u64;
                let mut p_id = d_sel_ids.ptr + (bi * TOP_K * 4) as u64;
                let mut p_wt = d_sel_wts.ptr + (bi * TOP_K * 4) as u64;
                let mut p_wc = w_conv4.ptr;
                let mut p_hi = d_hist_s.ptr;
                let mut p_cu = d_cur_s.ptr + (bi * D * 4) as u64;
                run(
                    ctx,
                    f_solo,
                    ((D / 2) as u32, 1),
                    256,
                    &mut args![p_w, p_s, p_act, p_id, p_wt, p_wc, p_hi, p_cu],
                )?;
            }
            let d_hist_v = f32s(ctx, &hist_init)?;
            let d_cur_v = f32s(ctx, &cur_init)?;
            let d_seq_v = DeviceBuf::alloc_zeroed(ctx, (3 + b) * D * 4)?;
            {
                let (mut p_w, mut p_s, mut p_act) = (pw, s2_mx_pk.ptr, act4_f32.ptr);
                let (mut p_ae, mut p_cnt, mut p_pair, mut p_wt) = (
                    d_active_exps.ptr,
                    d_exp_counts.ptr,
                    d_exp_pairs.ptr,
                    d_sel_wts.ptr,
                );
                let (mut p_wc, mut p_hi, mut p_cu, mut p_sq, mut bi) = (
                    w_conv4.ptr,
                    d_hist_v.ptr,
                    d_cur_v.ptr,
                    d_seq_v.ptr,
                    b as i32,
                );
                run(
                    ctx,
                    f_ver,
                    ((D / 2) as u32, 1),
                    256,
                    &mut args![
                        p_w, p_s, p_act, p_ae, p_cnt, p_pair, p_wt, p_wc, p_hi, p_cu, p_sq, bi
                    ],
                )?;
            }
            let mut hs_cur = vec![0f32; b * D];
            let mut hv_cur = vec![0f32; b * D];
            d_cur_s.copy_to_host_f32(&mut hs_cur)?;
            d_cur_v.copy_to_host_f32(&mut hv_cur)?;
            for (i, (x, y)) in hs_cur.iter().zip(&hv_cur).enumerate() {
                if x.to_bits() != y.to_bits() {
                    return Err(format!(
                        "{ver_mx_name} B={b}: cur 0-ULP mismatch at {i}: {x} vs {y}"
                    ));
                }
            }
            let mut hs_h = vec![0f32; D * 3];
            let mut hv_h = vec![0f32; D * 3];
            d_hist_s.copy_to_host_f32(&mut hs_h)?;
            d_hist_v.copy_to_host_f32(&mut hv_h)?;
            for (i, (x, y)) in hs_h.iter().zip(&hv_h).enumerate() {
                if x.to_bits() != y.to_bits() {
                    return Err(format!(
                        "{ver_mx_name} B={b}: hist3 0-ULP mismatch at {i}: {x} vs {y}"
                    ));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn verify_moe_316_0ulp_and_exact_size_bounds() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    verify_moe_316_case(&ctx, 0)
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds write"]
fn exact_size_verify_down_conv_red_control_overrun() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let _ = verify_moe_316_case(&ctx, D);
    Ok(())
}

fn verify_gqa_single_sweep_325_case(
    ctx: &Arc<CudaContextHandle>,
    red_shrink_kv_rows: usize,
) -> Result<(), String> {
    let m = module(ctx)?;
    let mut rng = Lcg(0x3250_2026);
    let f_dec_f16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_dec")?;
    let f_ver_f16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_verify")?;
    let f_dec_q16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_16_2t_dec")?;
    let f_ver_q16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_16_2t_verify")?;
    let f_dec_i8 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_dec_i8")?;
    let f_ver_i8 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_verify_i8")?;

    let read_u32_vec = |buf: &DeviceBuf, count: usize| -> Result<Vec<u32>, String> {
        let mut out = vec![0u32; count];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    buf.ptr,
                    count * core::mem::size_of::<u32>(),
                ),
                "DtoH(u32)",
            )?;
        }
        Ok(out)
    };

    let qrgs_stride = SWA_ALL_ROWS;
    let rel_bytes: Vec<u8> = (0..16 * 1024)
        .flat_map(|_| f32_to_bf16_rn((rng.unit() - 0.5) * 0.2).to_le_bytes())
        .collect();
    let d_rel = DeviceBuf::from_host_bytes(ctx, &rel_bytes)?;

    if red_shrink_kv_rows > 0 {
        let base_pos = 63usize;
        let b_len = 8usize;
        let kv_cap = base_pos + b_len;
        let alloc_rows = kv_cap - red_shrink_kv_rows;
        let qrgs_host: Vec<u8> = (0..(b_len * qrgs_stride))
            .flat_map(|_| ((rng.unit() - 0.5) * 0.5).to_le_bytes())
            .collect();
        let d_qrgs = DeviceBuf::from_host_bytes(ctx, &qrgs_host)?;
        let f16_bytes: Vec<u8> = (0..(alloc_rows * 1024))
            .flat_map(|_| (((rng.next() as u16) & 0x03FF) | 0x3800).to_le_bytes())
            .collect();
        let d_kc = DeviceBuf::from_host_bytes(ctx, &f16_bytes)?;
        let d_vc = DeviceBuf::from_host_bytes(ctx, &f16_bytes)?;
        let d_pos = DeviceBuf::from_host_bytes(ctx, &(base_pos as i32).to_le_bytes())?;
        let g_u32 = 2u32;
        let d_pml = DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (g_u32 as usize) * 2 * 4)?;
        let d_po = DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (g_u32 as usize) * 128 * 4)?;
        let d_done = DeviceBuf::alloc_zeroed(ctx, b_len * 8 * 4)?;
        let d_oq = DeviceBuf::alloc_zeroed(ctx, b_len * 768 * 4)?;
        let d_os = DeviceBuf::alloc_zeroed(ctx, b_len * 48 * 4)?;
        let (mut pqrgs, mut qst, mut prp, mut pkc, mut pvc) = (
            d_qrgs.ptr,
            qrgs_stride as i32,
            d_rel.ptr,
            d_kc.ptr,
            d_vc.ptr,
        );
        let (mut pks, mut pvs): (CUdeviceptr, CUdeviceptr) = (0, 0);
        let (mut ppos, mut cap, mut ig, mut bl) = (d_pos.ptr, kv_cap as i32, 1i32, b_len as i32);
        let (mut pml, mut po, mut pdone, mut pq8, mut psc) =
            (d_pml.ptr, d_po.ptr, d_done.ptr, d_oq.ptr, d_os.ptr);
        run(
            ctx,
            f_ver_f16,
            ((8 * b_len.div_ceil(4)) as u32, g_u32),
            256,
            &mut args![
                pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, bl, pml, po, pdone, pq8, psc
            ],
        )?;
        return Ok(());
    }

    let max_cap = 4096 + 8 + 1;
    let f16_all: Vec<u8> = (0..(max_cap * 1024))
        .flat_map(|_| (((rng.next() as u16) & 0x03FF) | 0x3800).to_le_bytes())
        .collect();
    let i8_all: Vec<u8> = (0..(max_cap * 1024))
        .map(|_| ((rng.next() & 0x7F) as i8).wrapping_sub(63) as u8)
        .collect();
    let sc_all: Vec<u8> = (0..(max_cap * 8))
        .flat_map(|_| (0.01f32 + rng.unit() * 0.03).to_le_bytes())
        .collect();

    for &(base_pos, b_len, g_cfg) in &[
        (63usize, 8usize, 32u32),
        (64, 8, 32),
        (65, 5, 32),
        (1023, 8, 32),
        (1024, 2, 16),
        (4096, 8, 32),
    ] {
        let kv_cap = base_pos + b_len;
        let fused_g = g_cfg.min(kv_cap.div_ceil(64).max(1) as u32);
        let qrgs_host: Vec<u8> = (0..(b_len * qrgs_stride))
            .flat_map(|_| ((rng.unit() - 0.5) * 0.6).to_le_bytes())
            .collect();
        let d_qrgs = DeviceBuf::from_host_bytes(ctx, &qrgs_host)?;
        let d_kc_f16 = DeviceBuf::from_host_bytes(ctx, &f16_all[..(kv_cap * 1024 * 2)])?;
        let d_vc_f16 =
            DeviceBuf::from_host_bytes(ctx, &f16_all[1024 * 2..((kv_cap + 1) * 1024 * 2)])?;
        let d_kc_i8 = DeviceBuf::from_host_bytes(ctx, &i8_all[..(kv_cap * 1024)])?;
        let d_vc_i8 = DeviceBuf::from_host_bytes(ctx, &i8_all[1024..((kv_cap + 1) * 1024)])?;
        let d_ks = DeviceBuf::from_host_bytes(ctx, &sc_all[..(kv_cap * 8 * 4)])?;
        let d_vs = DeviceBuf::from_host_bytes(ctx, &sc_all[8 * 4..((kv_cap + 1) * 8 * 4)])?;
        let d_pos_base = DeviceBuf::from_host_bytes(ctx, &(base_pos as i32).to_le_bytes())?;

        for &(mode_name, is_i8, is_q16, f_dec, f_ver) in &[
            ("fp16_q8_64", false, false, f_dec_f16, f_ver_f16),
            ("fp16_q8_16_2t", false, true, f_dec_q16, f_ver_q16),
            ("int8_q8_64", true, false, f_dec_i8, f_ver_i8),
        ] {
            let q8_words_per_row = if is_q16 { 1536usize } else { 768usize };
            let sc_words_per_row = if is_q16 { 384usize } else { 48usize };
            let (pkc_base, pvc_base, pks_base, pvs_base) = if is_i8 {
                (d_kc_i8.ptr, d_vc_i8.ptr, d_ks.ptr, d_vs.ptr)
            } else {
                (d_kc_f16.ptr, d_vc_f16.ptr, 0u64, 0u64)
            };

            // 1. Solo `b_len = 1` reference per row `b = 0..b_len - 1` with full `g_cfg`:
            let d_oq_ref = DeviceBuf::alloc_zeroed(ctx, b_len * q8_words_per_row * 4)?;
            let d_os_ref = DeviceBuf::alloc_zeroed(ctx, b_len * sc_words_per_row * 4)?;
            let d_pml_ref = DeviceBuf::alloc_zeroed(ctx, 24 * (g_cfg as usize) * 2 * 4)?;
            let d_po_ref = DeviceBuf::alloc_zeroed(ctx, 24 * (g_cfg as usize) * 128 * 4)?;
            let d_done_ref = DeviceBuf::alloc_zeroed(ctx, 8 * 4)?;
            for b in 0..b_len {
                let d_pos_b =
                    DeviceBuf::from_host_bytes(ctx, &((base_pos + b) as i32).to_le_bytes())?;
                let mut pqrgs = d_qrgs.ptr + (b * qrgs_stride * 4) as u64;
                let mut qst = qrgs_stride as i32;
                let mut prp = d_rel.ptr;
                let mut pkc = pkc_base;
                let mut pvc = pvc_base;
                let mut pks = pks_base;
                let mut pvs = pvs_base;
                let mut ppos = d_pos_b.ptr;
                let mut cap = kv_cap as i32;
                let mut ig = 1i32;
                let mut pml = d_pml_ref.ptr;
                let mut po = d_po_ref.ptr;
                let mut pdone = d_done_ref.ptr;
                let mut pq8 = d_oq_ref.ptr + (b * q8_words_per_row * 4) as u64;
                let mut psc = d_os_ref.ptr + (b * sc_words_per_row * 4) as u64;
                run(
                    ctx,
                    f_dec,
                    (8, g_cfg),
                    256,
                    &mut args![
                        pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, pml, po, pdone, pq8,
                        psc
                    ],
                )?;
            }

            // 2. Single-KV-Sweep Verify (`Grid: (8, fused_g)`) across all `b_len` rows at once:
            let d_oq_ver = DeviceBuf::alloc_zeroed(ctx, b_len * q8_words_per_row * 4)?;
            let d_os_ver = DeviceBuf::alloc_zeroed(ctx, b_len * sc_words_per_row * 4)?;
            let d_pml_ver = DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (fused_g as usize) * 2 * 4)?;
            let d_po_ver = DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (fused_g as usize) * 128 * 4)?;
            let d_done_ver = DeviceBuf::alloc_zeroed(ctx, b_len * 8 * 4)?;
            {
                let mut pqrgs = d_qrgs.ptr;
                let mut qst = qrgs_stride as i32;
                let mut prp = d_rel.ptr;
                let mut pkc = pkc_base;
                let mut pvc = pvc_base;
                let mut pks = pks_base;
                let mut pvs = pvs_base;
                let mut ppos = d_pos_base.ptr;
                let mut cap = kv_cap as i32;
                let mut ig = 1i32;
                let mut bl = b_len as i32;
                let mut pml = d_pml_ver.ptr;
                let mut po = d_po_ver.ptr;
                let mut pdone = d_done_ver.ptr;
                let mut pq8 = d_oq_ver.ptr;
                let mut psc = d_os_ver.ptr;
                run(
                    ctx,
                    f_ver,
                    ((8 * b_len.div_ceil(4)) as u32, fused_g),
                    256,
                    &mut args![
                        pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, bl, pml, po, pdone,
                        pq8, psc
                    ],
                )?;
            }

            let ref_q8 = read_u32_vec(&d_oq_ref, b_len * q8_words_per_row)?;
            let ver_q8 = read_u32_vec(&d_oq_ver, b_len * q8_words_per_row)?;
            let ref_sc = read_u32_vec(&d_os_ref, b_len * sc_words_per_row)?;
            let ver_sc = read_u32_vec(&d_os_ver, b_len * sc_words_per_row)?;
            for (idx, (&rq, &vq)) in ref_q8.iter().zip(&ver_q8).enumerate() {
                if rq != vq {
                    return Err(format!(
                        "{mode_name} pos={base_pos} B={b_len}: q8 0-ULP mismatch at word {idx}: {rq:#010x} vs {vq:#010x}"
                    ));
                }
            }
            for (idx, (&rs, &vs)) in ref_sc.iter().zip(&ver_sc).enumerate() {
                if rs != vs {
                    return Err(format!(
                        "{mode_name} pos={base_pos} B={b_len}: sc 0-ULP mismatch at word {idx}: {:e} ({rs:#010x}) vs {:e} ({vs:#010x})",
                        f32::from_bits(rs),
                        f32::from_bits(vs),
                    ));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn verify_gqa_single_sweep_325_0ulp_and_exact_size_bounds() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    verify_gqa_single_sweep_325_case(&ctx, 0)
}

#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds KV read"]
fn exact_size_verify_gqa_single_sweep_red_control_overrun() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let _ = verify_gqa_single_sweep_325_case(&ctx, 1);
    Ok(())
}
