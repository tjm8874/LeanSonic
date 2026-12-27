//! Bitwise parity of the batched verify kernels against the scalar decode kernels.
//!
//! `forward_verify_tokens` must give each row exactly what serial decode gives (#271). These
//! tests run every batched Q4 linear and hyper-connection kernel on random inputs for
//! `B = 2..8` and compare each row bit for bit with the scalar kernel on that row alone.

#![cfg(test)]

use core::ffi::c_void;
use std::ffi::CString;
use std::sync::Arc;

use crate::cuda_ffi::{check_cu, CUfunction, CUmodule, CudaContextHandle, DeviceBuf};

macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

struct Gpu {
    ctx: Arc<CudaContextHandle>,
    m: CUmodule,
}

impl Gpu {
    fn new() -> Result<Self, String> {
        let ctx = CudaContextHandle::init(0)?;
        let m = crate::blocks::spec::mtp_host::load_module(
            &ctx,
            "LEANSONIC_QWEN38_CUBIN_PATH",
            "qwen38_sm120a.cubin",
            include_str!("../../../kernels/qwen38_sm120.cu"),
        )?;
        Ok(Self { ctx, m })
    }

    fn f(&self, name: &str) -> Result<CUfunction, String> {
        let c = CString::new(name).unwrap();
        let mut f: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu(
                (self.ctx.api.cuModuleGetFunction)(&mut f, self.m, c.as_ptr()),
                name,
            )?
        };
        Ok(f)
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let f = self.f(name)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    f,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                name,
            )?;
        }
        self.ctx.sync_compute()
    }

    fn upload(&self, bytes: Vec<u8>) -> Result<DeviceBuf, String> {
        let b = DeviceBuf::alloc_zeroed(&self.ctx, bytes.len())?;
        b.copy_from_host_bytes_fenced(&bytes)?;
        Ok(b)
    }

    fn buf_u32(&self, v: &[u32]) -> Result<DeviceBuf, String> {
        self.upload(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    fn buf_f32(&self, v: &[f32]) -> Result<DeviceBuf, String> {
        self.upload(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    fn zeros(&self, n_f32: usize) -> Result<DeviceBuf, String> {
        DeviceBuf::alloc_zeroed(&self.ctx, n_f32 * 4)
    }

    fn read(&self, b: &DeviceBuf, n: usize) -> Result<Vec<u32>, String> {
        let mut v = vec![0.0f32; n];
        b.copy_to_host_f32(&mut v)?;
        Ok(v.into_iter().map(f32::to_bits).collect())
    }
}

/// Random group-32 Q4 weights for `[rows, cols]`: `(w, scales, biases)`.
struct Q4 {
    w: DeviceBuf,
    sc: DeviceBuf,
    bi: DeviceBuf,
}

fn q4(g: &Gpu, rng: &mut Rng, rows: usize, cols: usize) -> Result<Q4, String> {
    let words: Vec<u32> = (0..rows * cols / 8).map(|_| rng.next()).collect();
    let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
    let pack = |rng: &mut Rng, lo: f32, span: f32| -> Vec<u32> {
        (0..rows * cols / 64)
            .map(|_| {
                let a = bf16(lo + span * rng.unit().abs());
                let b = bf16(lo + span * rng.unit().abs());
                u32::from(a) | (u32::from(b) << 16)
            })
            .collect()
    };
    let sc = pack(rng, 0.002, 0.02);
    let bi: Vec<u32> = (0..rows * cols / 64)
        .map(|_| {
            let a = bf16(-0.05 * rng.unit());
            let b = bf16(-0.05 * rng.unit());
            u32::from(a) | (u32::from(b) << 16)
        })
        .collect();
    Ok(Q4 {
        w: g.buf_u32(&words)?,
        sc: g.buf_u32(&sc)?,
        bi: g.buf_u32(&bi)?,
    })
}

fn mismatches(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// The batched kernel the verify path picks for a Q4 linear (`launch_q4_gemm_b8`).
fn q4_batched(
    g: &Gpu,
    l: &Q4,
    x: &DeviceBuf,
    y: &DeviceBuf,
    (rows, cols): (usize, usize),
    b: usize,
    mode: i32,
) -> Result<&'static str, String> {
    let (mut w, mut sc, mut bi, mut xp, mut yp) = (l.w.ptr, l.sc.ptr, l.bi.ptr, x.ptr, y.ptr);
    let (mut r, mut c, mut bc, mut md) = (rows as i32, cols as i32, b as i32, mode);
    let name = if cols == 2560 && b == 2 {
        "q38_q4_gemv_2560_b2"
    } else if cols == 2560 && b <= 4 {
        "q38_q4_gemv_2560_b4"
    } else if b == 2 {
        "q38_q4_gemv_b2"
    } else {
        "q38_q4_gemm_b8"
    };
    match name {
        "q38_q4_gemv_2560_b2" | "q38_q4_gemv_2560_b4" => g.launch(
            name,
            ((rows as u32).div_ceil(32), 1),
            512,
            &mut kargs![w, sc, bi, xp, yp, r, bc, md],
        )?,
        "q38_q4_gemv_b2" => g.launch(
            name,
            ((rows as u32).div_ceil(8), 1),
            256,
            &mut kargs![w, sc, bi, xp, yp, r, c, md],
        )?,
        _ => g.launch(
            name,
            ((rows as u32).div_ceil(32), (b as u32).div_ceil(8)),
            512,
            &mut kargs![w, sc, bi, xp, yp, r, c, bc, md],
        )?,
    }
    Ok(name)
}

/// The scalar kernel decode picks for a Q4 linear (`launch_q4_gemv`).
fn q4_scalar(
    g: &Gpu,
    l: &Q4,
    x: u64,
    y: u64,
    rows: usize,
    cols: usize,
    mode: i32,
) -> Result<(), String> {
    let (mut w, mut sc, mut bi, mut xp, mut yp) = (l.w.ptr, l.sc.ptr, l.bi.ptr, x, y);
    let (mut r, mut c, mut md) = (rows as i32, cols as i32, mode);
    let grid = ((rows as u32).div_ceil(8), 1);
    match cols {
        10240 => g.launch(
            "q38_q4_gemv_10k",
            grid,
            256,
            &mut kargs![w, sc, bi, xp, yp, r, md],
        ),
        2560 => g.launch(
            "q38_q4_gemv_2560",
            grid,
            256,
            &mut kargs![w, sc, bi, xp, yp, r, md],
        ),
        _ => g.launch(
            "q38_q4_gemv",
            grid,
            256,
            &mut kargs![w, sc, bi, xp, yp, r, c, md],
        ),
    }
}

#[test]
#[ignore = "requires an SM120 GPU (LEANSONIC_QWEN38_CUBIN_PATH)"]
fn q4_linear_batched_rows_match_scalar() -> Result<(), String> {
    let g = Gpu::new()?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut bad = Vec::new();
    // `(rows, cols)` of the verify-path linears: in_all / qkv_idx / sh_gu_gate / lm_head use
    // cols 2560, out_proj / o_proj 6144, sh_down 640.
    for &(rows, cols) in &[(1024usize, 2560usize), (2560, 6144), (2560, 640)] {
        let l = q4(&g, &mut rng, rows, cols)?;
        let xs: Vec<f32> = (0..8 * cols).map(|_| rng.unit()).collect();
        let x = g.buf_f32(&xs)?;
        for mode in 0..3 {
            let y1 = g.zeros(rows)?;
            let mut want = Vec::with_capacity(8);
            for r in 0..8 {
                q4_scalar(
                    &g,
                    &l,
                    x.ptr + (r * cols * 4) as u64,
                    y1.ptr,
                    rows,
                    cols,
                    mode,
                )?;
                want.push(g.read(&y1, rows)?);
            }
            for b in 2..=8 {
                let yb = g.zeros(8 * rows)?;
                let name = q4_batched(&g, &l, &x, &yb, (rows, cols), b, mode)?;
                let got = g.read(&yb, b * rows)?;
                for r in 0..b {
                    let n = mismatches(&got[r * rows..(r + 1) * rows], &want[r]);
                    if n > 0 {
                        bad.push(format!("{name} rows={rows} cols={cols} mode={mode} B={b} row {r}: {n}/{rows} differ"));
                    }
                }
            }
        }
    }
    for line in &bad {
        eprintln!("{line}");
    }
    if bad.is_empty() {
        eprintln!("all Q4 linear rows match the scalar kernels");
        Ok(())
    } else {
        Err(format!(
            "{} batched Q4 linear cases differ from scalar",
            bad.len()
        ))
    }
}

#[test]
#[ignore = "requires an SM120 GPU (LEANSONIC_QWEN38_CUBIN_PATH)"]
fn hc_batched_rows_match_scalar() -> Result<(), String> {
    let g = Gpu::new()?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let down = q4(&g, &mut rng, 320, 10240)?;
    let inj = q4(&g, &mut rng, 4, 10240)?;
    let up = q4(&g, &mut rng, 10240, 320)?;
    let normed: Vec<f32> = (0..8 * 10240).map(|_| rng.unit()).collect();
    let d_norm = g.buf_f32(&normed)?;
    let mut bad = Vec::new();
    for has_inj in [0i32, 1] {
        let (iw, isc, ibi) = if has_inj == 1 {
            (inj.w.ptr, inj.sc.ptr, inj.bi.ptr)
        } else {
            (0, 0, 0)
        };
        let grid1 = if has_inj == 1 { 81 } else { 80 };
        // Scalar: one row at a time.
        let (lo1, i41, mx1) = (g.zeros(320)?, g.zeros(4)?, g.zeros(2560)?);
        let mut want = Vec::new();
        for r in 0..8 {
            let (mut dw, mut dsc, mut dbi, mut iw, mut isc, mut ibi) =
                (down.w.ptr, down.sc.ptr, down.bi.ptr, iw, isc, ibi);
            let (mut nx, mut lo, mut i4, mut hi) = (
                d_norm.ptr + (r * 10240 * 4) as u64,
                lo1.ptr,
                i41.ptr,
                has_inj,
            );
            g.launch(
                "q38_hc_down_inj_10k",
                (grid1, 1),
                256,
                &mut kargs![dw, dsc, dbi, iw, isc, ibi, nx, lo, i4, hi],
            )?;
            let (mut uw, mut usc, mut ubi, mut mx) = (up.w.ptr, up.sc.ptr, up.bi.ptr, mx1.ptr);
            g.launch(
                "q38_hc_up_mix4",
                (320, 1),
                256,
                &mut kargs![uw, usc, ubi, lo, nx, mx],
            )?;
            want.push((g.read(&lo1, 320)?, g.read(&i41, 4)?, g.read(&mx1, 2560)?));
        }
        for b in 2..=8usize {
            let (lob, i4b, mxb) = (g.zeros(8 * 320)?, g.zeros(8 * 4)?, g.zeros(8 * 2560)?);
            let (mut dw, mut dsc, mut dbi, mut iwp, mut iscp, mut ibip) =
                (down.w.ptr, down.sc.ptr, down.bi.ptr, iw, isc, ibi);
            let (mut nx, mut lo, mut i4, mut hi, mut bc) =
                (d_norm.ptr, lob.ptr, i4b.ptr, has_inj, b as i32);
            let (mut uw, mut usc, mut ubi, mut mx) = (up.w.ptr, up.sc.ptr, up.bi.ptr, mxb.ptr);
            // `hc_up_mix4*` reads the scalar `hc_low` rows so it is checked on its own.
            let low_ref: Vec<f32> = want[..b]
                .iter()
                .flat_map(|w| w.0.iter().map(|&u| f32::from_bits(u)))
                .collect();
            let d_low_ref = g.buf_f32(&low_ref)?;
            let mut lr = d_low_ref.ptr;
            let (dn, un) = if b == 2 {
                g.launch(
                    "q38_hc_down_inj_10k_b2",
                    (grid1, 1),
                    256,
                    &mut kargs![dw, dsc, dbi, iwp, iscp, ibip, nx, lo, i4, hi],
                )?;
                g.launch(
                    "q38_hc_up_mix4_b2",
                    (320, 1),
                    256,
                    &mut kargs![uw, usc, ubi, lr, nx, mx],
                )?;
                ("q38_hc_down_inj_10k_b2", "q38_hc_up_mix4_b2")
            } else {
                let gd = if has_inj == 1 { 41 } else { 40 };
                g.launch(
                    "q38_hc_down_inj_10k_b4",
                    (gd, (b as u32).div_ceil(4)),
                    256,
                    &mut kargs![dw, dsc, dbi, iwp, iscp, ibip, nx, lo, i4, bc, hi],
                )?;
                g.launch(
                    "q38_hc_up_mix4_b8",
                    (320, (b as u32).div_ceil(8)),
                    256,
                    &mut kargs![uw, usc, ubi, lr, nx, mx, bc],
                )?;
                let (gl4, gi4, gm8) = (
                    g.read(&lob, b * 320)?,
                    g.read(&i4b, b * 4)?,
                    g.read(&mxb, b * 2560)?,
                );
                for r in 0..b {
                    let n_lo = mismatches(&gl4[r * 320..(r + 1) * 320], &want[r].0);
                    let n_i4 = if has_inj == 1 {
                        mismatches(&gi4[r * 4..(r + 1) * 4], &want[r].1)
                    } else {
                        0
                    };
                    let n_mx = mismatches(&gm8[r * 2560..(r + 1) * 2560], &want[r].2);
                    if n_lo + n_i4 > 0 {
                        bad.push(format!(
                            "q38_hc_down_inj_10k_b4 inj={has_inj} B={b} row {r}: hc_low {n_lo}/320, inj4 {n_i4}/4 differ"
                        ));
                    }
                    if n_mx > 0 {
                        bad.push(format!(
                            "q38_hc_up_mix4_b8 inj={has_inj} B={b} row {r}: {n_mx}/2560 differ"
                        ));
                    }
                }
                let gd9 = if has_inj == 1 { 41 } else { 40 };
                g.launch(
                    "q38_hc_down_inj_10k_b9",
                    (gd9, (b as u32).div_ceil(5)),
                    256,
                    &mut kargs![dw, dsc, dbi, iwp, iscp, ibip, nx, lo, i4, bc, hi],
                )?;
                g.launch(
                    "q38_hc_up_mix4_b9",
                    (320, (b as u32).div_ceil(9)),
                    256,
                    &mut kargs![uw, usc, ubi, lr, nx, mx, bc],
                )?;
                ("q38_hc_down_inj_10k_b9", "q38_hc_up_mix4_b9")
            };
            let (gl, gi, gm) = (
                g.read(&lob, b * 320)?,
                g.read(&i4b, b * 4)?,
                g.read(&mxb, b * 2560)?,
            );
            for r in 0..b {
                let n_lo = mismatches(&gl[r * 320..(r + 1) * 320], &want[r].0);
                let n_i4 = if has_inj == 1 {
                    mismatches(&gi[r * 4..(r + 1) * 4], &want[r].1)
                } else {
                    0
                };
                let n_mx = mismatches(&gm[r * 2560..(r + 1) * 2560], &want[r].2);
                if n_lo + n_i4 > 0 {
                    bad.push(format!(
                        "{dn} inj={has_inj} B={b} row {r}: hc_low {n_lo}/320, inj4 {n_i4}/4 differ"
                    ));
                }
                if n_mx > 0 {
                    bad.push(format!(
                        "{un} inj={has_inj} B={b} row {r}: mixed {n_mx}/2560 differ"
                    ));
                }
            }
        }
    }
    for line in &bad {
        eprintln!("{line}");
    }
    if bad.is_empty() {
        eprintln!("all hyper-connection rows match the scalar kernels");
        Ok(())
    } else {
        Err(format!(
            "{} batched hyper-connection cases differ from scalar",
            bad.len()
        ))
    }
}

/// Router, top-10, HC norm and HC inject: every batched row against the scalar kernel.
#[test]
#[ignore = "requires an SM120 GPU (LEANSONIC_QWEN38_CUBIN_PATH)"]
fn router_topk_norm_inject_rows_match_scalar() -> Result<(), String> {
    let g = Gpu::new()?;
    let mut rng = Rng(0x6a09_e667_f3bc_c908);
    let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
    let router: Vec<u32> = (0..512 * 2560 / 2)
        .map(|_| u32::from(bf16(0.05 * rng.unit())) | (u32::from(bf16(0.05 * rng.unit())) << 16))
        .collect();
    let d_router = g.buf_u32(&router)?;
    let x: Vec<f32> = (0..8 * 2560).map(|_| rng.unit()).collect();
    let d_x = g.buf_f32(&x)?;
    let hc: Vec<f32> = (0..8 * 10240).map(|_| 3.0 * rng.unit()).collect();
    let d_hc = g.buf_f32(&hc)?;
    let gamma: Vec<f32> = (0..10240).map(|_| 1.0 + 0.2 * rng.unit()).collect();
    let d_gamma = g.buf_f32(&gamma)?;
    let inj: Vec<f32> = (0..8 * 4).map(|_| rng.unit()).collect();
    let d_inj = g.buf_f32(&inj)?;
    let mut bad = Vec::new();

    // Scalar references, one row at a time.
    let (lg1, ids1, wt1, nm1) = (g.zeros(512)?, g.zeros(10)?, g.zeros(11)?, g.zeros(10240)?);
    let mut want = Vec::new();
    for r in 0..8u64 {
        let (mut w, mut xp, mut lg) = (d_router.ptr, d_x.ptr + r * 2560 * 4, lg1.ptr);
        g.launch("q38_bf16_router_512", (64, 1), 256, &mut kargs![w, xp, lg])?;
        let (mut ids, mut wt) = (ids1.ptr, wt1.ptr);
        g.launch("q38_softmax_topk10", (1, 1), 256, &mut kargs![lg, ids, wt])?;
        let (mut hin, mut gm, mut nm) = (d_hc.ptr + r * 10240 * 4, d_gamma.ptr, nm1.ptr);
        g.launch("q38_hc_norm4", (4, 1), 256, &mut kargs![hin, gm, nm])?;
        // Inject on a private copy of row `r`.
        let io = g.buf_f32(&hc[r as usize * 10240..(r as usize + 1) * 10240])?;
        let (mut iop, mut br, mut ij) = (io.ptr, d_x.ptr + r * 2560 * 4, d_inj.ptr + r * 16);
        g.launch("q38_hc_inject4_vec", (3, 1), 256, &mut kargs![iop, br, ij])?;
        want.push([
            g.read(&lg1, 512)?,
            g.read(&ids1, 10)?,
            g.read(&wt1, 11)?,
            g.read(&nm1, 10240)?,
            g.read(&io, 10240)?,
        ]);
    }
    for b in 2..=8usize {
        let bu = b as u32;
        let (lg, ids, wt, nm) = (
            g.zeros(8 * 512)?,
            g.zeros(8 * 10)?,
            g.zeros(8 * 11)?,
            g.zeros(8 * 10240)?,
        );
        let (mut w, mut xp, mut lgp, mut bc) = (d_router.ptr, d_x.ptr, lg.ptr, b as i32);
        g.launch(
            "q38_bf16_router_512_b4",
            (64, bu.div_ceil(4)),
            256,
            &mut kargs![w, xp, lgp, bc],
        )?;
        let lg_regx = g.zeros(8 * 512)?;
        let mut lgr = lg_regx.ptr;
        g.launch(
            "q38_bf16_router_512_regx",
            (4, bu),
            256,
            &mut kargs![w, xp, lgr, bc],
        )?;
        let regx_got = g.read(&lg_regx, b * 512)?;
        for r in 0..b {
            let m = mismatches(&regx_got[r * 512..(r + 1) * 512], &want[r][0]);
            if m > 0 {
                bad.push(format!(
                    "q38_bf16_router_512_regx B={b} row {r}: {m}/512 differ"
                ));
            }
        }
        let lg_b9 = g.zeros(8 * 512)?;
        let mut lg9 = lg_b9.ptr;
        g.launch(
            "q38_bf16_router_512_b9",
            (64, bu.div_ceil(9)),
            256,
            &mut kargs![w, xp, lg9, bc],
        )?;
        let b9_got = g.read(&lg_b9, b * 512)?;
        for r in 0..b {
            let m = mismatches(&b9_got[r * 512..(r + 1) * 512], &want[r][0]);
            if m > 0 {
                bad.push(format!(
                    "q38_bf16_router_512_b9 B={b} row {r}: {m}/512 differ"
                ));
            }
        }
        // Top-10 from the scalar logits, so it is checked on its own.
        let ref_logits: Vec<f32> = want[..b]
            .iter()
            .flat_map(|w| w[0].iter().map(|&u| f32::from_bits(u)))
            .collect();
        let d_ref = g.buf_f32(&ref_logits)?;
        let (mut rl, mut idp, mut wtp) = (d_ref.ptr, ids.ptr, wt.ptr);
        g.launch(
            "q38_softmax_topk10_batch",
            (1, bu),
            256,
            &mut kargs![rl, idp, wtp],
        )?;
        let (mut hin, mut gm, mut nmp) = (d_hc.ptr, d_gamma.ptr, nm.ptr);
        g.launch(
            "q38_hc_norm4_batch",
            (4, bu),
            256,
            &mut kargs![hin, gm, nmp],
        )?;
        let io = g.buf_f32(&hc[..b * 10240])?;
        let (mut iop, mut br, mut ij) = (io.ptr, d_x.ptr, d_inj.ptr);
        g.launch(
            "q38_hc_inject4_vec_batch",
            (3, bu),
            256,
            &mut kargs![iop, br, ij],
        )?;
        let got = [
            (g.read(&lg, b * 512)?, 512, "q38_bf16_router_512_b4"),
            (g.read(&ids, b * 10)?, 10, "q38_softmax_topk10_batch ids"),
            (g.read(&wt, b * 11)?, 11, "q38_softmax_topk10_batch weights"),
            (g.read(&nm, b * 10240)?, 10240, "q38_hc_norm4_batch"),
            (g.read(&io, b * 10240)?, 10240, "q38_hc_inject4_vec_batch"),
        ];
        for (k, (v, n, name)) in got.iter().enumerate() {
            for r in 0..b {
                let m = mismatches(&v[r * n..(r + 1) * n], &want[r][k]);
                if m > 0 {
                    bad.push(format!("{name} B={b} row {r}: {m}/{n} differ"));
                }
            }
        }
    }
    for line in &bad {
        eprintln!("{line}");
    }
    if bad.is_empty() {
        eprintln!("router, top-10, HC norm and HC inject rows match the scalar kernels");
        Ok(())
    } else {
        Err(format!("{} batched cases differ from scalar", bad.len()))
    }
}
