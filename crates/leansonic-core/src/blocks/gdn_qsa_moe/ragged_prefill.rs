//! Ragged Multi-Slot Batched Prefill (`C = 2..32`, Issue `#755`):
//! Packs `C` variable-length slot slices into a single zero-padding ragged wave so all 40 layers
//! of Hyper-Connections, QKV/Z/A/B, O-proj, Shared Expert, Grouped MoE, and `lm_head` read weights
//! `1x` instead of `Cx`, while GDN executes in 1 ragged launch per stage with `0` cross-slot
//! contamination.

use core::ffi::c_void;

use super::*;

impl Qwen4GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_unpack_bq_scratch(
        &self,
        bq: &dense_quant::BlockQuantGpu,
        dst_i8: CUdeviceptr,
        dst_sc: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let mut wm = bq.main.ptr;
        let mut wa = bq.aux.as_ref().map_or(0, |b| b.ptr);
        let mut ws = bq.scales_f16.ptr;
        let mut wi = dst_i8;
        let mut wo = dst_sc;
        let mut rv = rows as i32;
        let mut cv = cols as i32;
        let mut sv = (cols / 128) as i32;
        let mut fv = bq.fmt.as_kernel_fmt().unwrap_or(0);
        let mut args: [*mut c_void; 9] = [
            (&mut wm as *mut CUdeviceptr).cast(),
            (&mut wa as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut wi as *mut CUdeviceptr).cast(),
            (&mut wo as *mut CUdeviceptr).cast(),
            (&mut rv as *mut i32).cast(),
            (&mut cv as *mut i32).cast(),
            (&mut sv as *mut i32).cast(),
            (&mut fv as *mut i32).cast(),
        ];
        self.launch_pdl(
            if bq.shared_q6 {
                self.fns.share_unpack
            } else {
                self.fns.pf_unpack_bq_to_i8
            },
            if bq.shared_q6 {
                (rows * cols / 1024 / 8) as u32
            } else {
                (cols / 128) as u32
            },
            if bq.shared_q6 {
                1
            } else {
                rows.div_ceil(8) as u32
            },
            256,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_launch_w8a8_streamk(
        &self,
        w_i8: CUdeviceptr,
        w_sc_f16: CUdeviceptr,
        x_q_u32: CUdeviceptr,
        x_sc: CUdeviceptr,
        y0: CUdeviceptr,
        y1: CUdeviceptr,
        y2: CUdeviceptr,
        y3: CUdeviceptr,
        m: i32,
        k: i32,
        n0: i32,
        n1: i32,
        n2: i32,
        n3: i32,
        split_k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let n_tot = n0.saturating_add(n1).saturating_add(n2).saturating_add(n3);
        let is_fp8 = (post_op & 0x100) != 0;
        if m <= 0 || n_tot <= 0 {
            return Err(format!(
                "plan_q4_w8a8_fp8_streamk_packed_ir rejected non-positive dims (m={m}, n_tot={n_tot})"
            ));
        }
        // Honor caller's explicit `split_k` contract (`#773`) via Lean v3.0.0 LowRustIR planner:
        // `eff_split_k = max(split_k, 1)` NEVER silently collapses `split_k = 4 -> 1`.
        let split_k_u64 = split_k.max(0) as u64;
        let packed = crate::generated_low_ir::plan_q4_w8a8_fp8_streamk_packed_ir(
            m as u64,
            n_tot as u64,
            split_k_u64,
            self.sm_count as u64,
            is_fp8,
        );
        if packed == 0 {
            return Err(format!(
                "plan_q4_w8a8_fp8_streamk_packed_ir rejected invalid launch (m={m}, n_tot={n_tot}, split_k={split_k}, sm_count={})",
                self.sm_count
            ));
        }
        let gx = (packed & 0xFFFF) as u32;
        let eff_split_k = ((packed >> 16) & 0xFFFF) as i32;
        let bx = ((packed >> 32) & 0xFFFF) as u32;
        let kernel_id = ((packed >> 48) & 0xFF) as u8;
        debug_assert_eq!(
            (packed >> 56) & 1,
            1,
            "W8A8/FP8 Stream-K requires 67,584 B SMEM opt-in"
        );
        let mut wi = w_i8;
        let mut ws = w_sc_f16;
        let mut xq = x_q_u32;
        let mut xs = x_sc;
        let mut p0 = y0;
        let mut p1 = y1;
        let mut p2 = y2;
        let mut p3 = y3;
        let mut mv = m;
        let mut kv = k;
        let mut d0 = n0;
        let mut d1 = n1;
        let mut d2 = n2;
        let mut d3 = n3;
        let mut sk = eff_split_k;
        let mut po = post_op & 0x6FF;
        let mut args: [*mut c_void; 16] = [
            (&mut wi as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut p0 as *mut CUdeviceptr).cast(),
            (&mut p1 as *mut CUdeviceptr).cast(),
            (&mut p2 as *mut CUdeviceptr).cast(),
            (&mut p3 as *mut CUdeviceptr).cast(),
            (&mut mv as *mut i32).cast(),
            (&mut kv as *mut i32).cast(),
            (&mut d0 as *mut i32).cast(),
            (&mut d1 as *mut i32).cast(),
            (&mut d2 as *mut i32).cast(),
            (&mut d3 as *mut i32).cast(),
            (&mut sk as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        let fn_h = match kernel_id {
            1 => self.fns.pf_fp8_streamk_gemm,
            2 => self.fns.pf_w8a8_streamk_gemm,
            other => {
                return Err(format!(
                    "plan_q4_w8a8_fp8_streamk_packed_ir returned unknown kernel_id={other}"
                ));
            }
        };
        self.launch_pdl_dyn(fn_h, gx, 1, bx, 67_584, true, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_gemm_bf16_from_xb(
        &self,
        w: CUdeviceptr,
        xb: CUdeviceptr,
        y: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut xb = xb;
        let mut y = y;
        let mut yb = y_bf16;
        let mut m_v = m;
        let mut n_v = n;
        let mut k_v = k;
        // Issue #976: `q4_pf_bf16_gemm_tc_128x128` enables 2D M-grouped CTA swizzle (`GROUP_M=4`)
        // by default (`swz_cfg=0`), eliminating L2 capacity thrashing on 32-48 MiB L2 SKUs:
        // - `L2 <= 32 MiB` (`RTX 5060 Ti`): `GROUP_M=8` (`swz_cfg=8`) cuts DRAM read `730.2 -> 160.5 MiB`
        //   (`-78%`), collapses `long_scoreboard` `35.10% -> 0.83%`, and speeds up `4096^3` `+19.1..+26.5%`
        //   (`2,908.9 us`, ~96.3% GeForce 0.5x BF16 TC SOL).
        // - `L2 >= 64 MiB && sm_count < 96` (`RTX PRO 4500`): `swz_cfg=1` (linear) keeps `0.00%` regression.
        // - `RTX 5070 Ti` (`48 MiB L2`) & `RTX PRO 5000` (`96 MiB L2`): default `GROUP_M=4` (`swz_cfg=0`).
        let mut po = if self.l2_cache_bytes <= 32 * 1024 * 1024 {
            (post_op & 0xFF) | (8 << 8)
        } else if self.l2_cache_bytes >= 64 * 1024 * 1024 && self.sm_count < 96 {
            (post_op & 0xFF) | (1 << 8)
        } else {
            post_op & 0xFF
        };
        let mut args: [*mut c_void; 8] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut xb as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut yb as *mut CUdeviceptr).cast(),
            (&mut m_v as *mut i32).cast(),
            (&mut n_v as *mut i32).cast(),
            (&mut k_v as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        if m <= 0 || n <= 0 {
            return Err(format!(
                "plan_q4_bf16_tc_packed_ir rejected non-positive dims (m={m}, n={n})"
            ));
        }
        let packed = crate::generated_low_ir::plan_q4_bf16_tc_packed_ir(m as u64, n as u64, 110);
        if packed == 0 {
            return Err(format!(
                "plan_q4_bf16_tc_packed_ir rejected invalid launch (m={m}, n={n})"
            ));
        }
        let gx = (packed & 0xFFFF) as u32;
        let gy = ((packed >> 16) & 0xFFFF) as u32;
        let bx = ((packed >> 32) & 0xFFFF) as u32;
        let kernel_id = ((packed >> 48) & 0xFF) as u8;
        match kernel_id {
            1 => self.launch(self.fns.pf_bf16_gemm_tc_128x128, gx, gy, bx, &mut args),
            2 => self.launch(self.fns.pf_bf16_gemm_tc_128, gx, gy, bx, &mut args),
            other => Err(format!(
                "plan_q4_bf16_tc_packed_ir returned unknown kernel_id={other} (m={m}, n={n})"
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_gemm_bf16_ext(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        if n <= 32 && (k & 7) == 0 && y_bf16 == 0 {
            // Preserve exact FP32 `x` dot product on `n == 1` (`shared_gate`) for 0-ULP parity!
            let xb_cached = if n == 1 {
                0
            } else {
                self.pf_scratch
                    .as_ref()
                    .filter(|pf| {
                        pf.x_bf16_src.get() == x
                            && (m as usize) * (k as usize) * 2 <= pf.x_bf16.byte_len
                    })
                    .map_or(0, |pf| pf.x_bf16.ptr)
            };
            let mut w = w;
            let mut x = x;
            let mut xb = xb_cached;
            let mut y = y;
            let mut m = m;
            let mut n = n;
            let mut k = k;
            let mut po = post_op;
            let mut args: [*mut c_void; 8] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut x as *mut CUdeviceptr).cast(),
                (&mut xb as *mut CUdeviceptr).cast(),
                (&mut y as *mut CUdeviceptr).cast(),
                (&mut m as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                (&mut k as *mut i32).cast(),
                (&mut po as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.pf_bf16_small_n,
                (n as u32).div_ceil(8),
                (m as u32).div_ceil(8),
                256,
                &mut args,
            );
        }
        if m >= 1 && (y_bf16 != 0 || m >= 32) && n >= 128 && (n & 127) == 0 && (k & 31) == 0 {
            if let Some(pf) = self.pf_scratch.as_ref() {
                if (m as usize) * (k as usize) * 2 <= pf.x_bf16.byte_len {
                    if pf.x_bf16_src.get() != x {
                        let mut src = x;
                        let mut dst = pf.x_bf16.ptr;
                        let mut n_f4 = ((m as usize) * (k as usize) / 4) as i32;
                        let mut a_cv: [*mut c_void; 3] = [
                            (&mut src as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut n_f4 as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_f32_to_bf16_vec,
                            (n_f4 as u32).div_ceil(256),
                            1,
                            256,
                            &mut a_cv,
                        )?;
                        pf.x_bf16_src.set(x);
                    }
                    return self.pf_gemm_bf16_from_xb(
                        w,
                        pf.x_bf16.ptr,
                        y,
                        y_bf16,
                        m,
                        n,
                        k,
                        post_op,
                    );
                }
            }
        }
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut m = m;
        let mut n = n;
        let mut k = k;
        let mut po = post_op;
        let mut args: [*mut c_void; 7] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut m as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut k as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        self.launch(
            self.fns.pf_bf16_gemm_tc,
            (n as u32).div_ceil(64),
            (m as u32).div_ceil(64),
            128,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_gemm_bf16(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        self.pf_gemm_bf16_ext(w, x, y, 0, m, n, k, post_op)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_gemm_dense(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.pf_gemm_bf16(buf.ptr, x, y, m, n, k, post_op),
            DenseWeight::Q8 { data, scales } => {
                if m >= 32 && n >= 128 && (n & 127) == 0 && (k & 127) == 0 {
                    if let Some(pf) = self.pf_scratch.as_ref() {
                        let need_q = (m as usize) * (k as usize);
                        let need_sc = (m as usize) * ((k as usize) / 128) * 4;
                        if need_q <= pf.flist_xq.byte_len && need_sc <= pf.flist_xsc.byte_len {
                            if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != 0 {
                                let mut xi = x;
                                let mut xq = pf.flist_xq.ptr;
                                let mut xs = pf.flist_xsc.ptr;
                                let mut cols = k;
                                let mut qa: [*mut c_void; 4] = [
                                    (&mut xi as *mut CUdeviceptr).cast(),
                                    (&mut xq as *mut CUdeviceptr).cast(),
                                    (&mut xs as *mut CUdeviceptr).cast(),
                                    (&mut cols as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_q8_quant_act,
                                    (k as u32) / 128,
                                    m as u32,
                                    32,
                                    &mut qa,
                                )?;
                                pf.x_q8_src.set(x);
                                pf.x_quant_fmt.set(0);
                            }
                            let mut wd = data.ptr;
                            let mut ws = scales.ptr;
                            let mut xq = pf.flist_xq.ptr;
                            let mut xs = pf.flist_xsc.ptr;
                            let mut y = y;
                            let mut m = m;
                            let mut n = n;
                            let mut k = k;
                            let mut po = post_op;
                            let mut args: [*mut c_void; 9] = [
                                (&mut wd as *mut CUdeviceptr).cast(),
                                (&mut ws as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut y as *mut CUdeviceptr).cast(),
                                (&mut m as *mut i32).cast(),
                                (&mut n as *mut i32).cast(),
                                (&mut k as *mut i32).cast(),
                                (&mut po as *mut i32).cast(),
                            ];
                            return self.launch(
                                self.fns.pf_q8_gemm_tc_128,
                                (n as u32) / 128,
                                (m as u32).div_ceil(64),
                                128,
                                &mut args,
                            );
                        }
                    }
                }
                let mut wd = data.ptr;
                let mut ws = scales.ptr;
                let mut x = x;
                let mut y = y;
                let mut m = m;
                let mut n = n;
                let mut k = k;
                let mut po = post_op;
                let mut args: [*mut c_void; 8] = [
                    (&mut wd as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut m as *mut i32).cast(),
                    (&mut n as *mut i32).cast(),
                    (&mut k as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.pf_q8_gemm_tc,
                    (n as u32).div_ceil(64),
                    (m as u32).div_ceil(64),
                    128,
                    &mut args,
                )
            }
            DenseWeight::BlockQuant(bq) => {
                let pf = self.pf_scratch.as_ref().ok_or("missing pf_scratch")?;
                let k_fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                let act_tag = if k_fmt == 3 { 3 } else { 0 };
                let need_q = (m as usize) * (k as usize);
                let need_sc = (m as usize) * ((k as usize) / 128) * 4;
                if need_q <= pf.flist_xq.byte_len
                    && need_sc <= pf.flist_xsc.byte_len
                    && m >= 32
                    && n >= 64
                    && (n & 63) == 0
                    && (k & 127) == 0
                {
                    let use_pf_x_q8 = x == pf.x.ptr
                        && k == Q4_D as i32
                        && pf.pf_x_q8_fmt.get() == act_tag
                        && need_q <= pf.x_q8.byte_len
                        && need_sc <= pf.x_sc.byte_len;
                    let (xq_ptr, xs_ptr) = if use_pf_x_q8 {
                        (pf.x_q8.ptr, pf.x_sc.ptr)
                    } else {
                        if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != act_tag {
                            let mut xi = x;
                            let mut xq = pf.flist_xq.ptr;
                            let mut xs = pf.flist_xsc.ptr;
                            let mut cols = k;
                            let mut qa: [*mut c_void; 4] = [
                                (&mut xi as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            if act_tag == 3 {
                                self.launch_pdl(
                                    self.fns.pf_fp8_quant_act,
                                    ((k as u32) / 128).div_ceil(8),
                                    m as u32,
                                    256,
                                    &mut qa,
                                )?;
                            } else {
                                self.launch_pdl(
                                    self.fns.bq_i8_quant_act_w8,
                                    ((k as u32) / 128).div_ceil(8),
                                    m as u32,
                                    256,
                                    &mut qa,
                                )?;
                            }
                            pf.x_q8_src.set(x);
                            pf.x_quant_fmt.set(act_tag);
                        }
                        (pf.flist_xq.ptr, pf.flist_xsc.ptr)
                    };
                    if act_tag == 0
                        && n >= 128
                        && (n & 127) == 0
                        && (bq.fmt == dense_quant::Q4DenseFmt::Q8
                            || (n as usize) * (k as usize) <= pf.unpack_w_i8.byte_len)
                    {
                        let (wi_ptr, ws_ptr) = if bq.fmt == dense_quant::Q4DenseFmt::Q8 {
                            (bq.main.ptr, bq.scales_f16.ptr)
                        } else {
                            self.pf_unpack_bq_scratch(
                                bq,
                                pf.unpack_w_i8.ptr,
                                if bq.shared_q6 { pf.unpack_w_sc.ptr } else { 0 },
                                n as usize,
                                k as usize,
                            )?;
                            (
                                pf.unpack_w_i8.ptr,
                                if bq.shared_q6 {
                                    pf.unpack_w_sc.ptr
                                } else {
                                    bq.scales_f16.ptr
                                },
                            )
                        };
                        return self.pf_launch_w8a8_streamk(
                            wi_ptr, ws_ptr, xq_ptr, xs_ptr, y, 0, 0, 0, m, k, n, 0, 0, 0, 1,
                            post_op,
                        );
                    }
                    if bq.shared_q6 {
                        return self.gemv_bq_launch(bq, x, xq_ptr, xs_ptr, y, n, k, m, post_op);
                    }
                    let mut wm = bq.main.ptr;
                    let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut ws = bq.scales_f16.ptr;
                    let mut xq = xq_ptr;
                    let mut xs = xs_ptr;
                    let mut yf = y;
                    let mut yb_null: CUdeviceptr = 0;
                    let mut mv = m;
                    let mut nv = n;
                    let mut kv = k;
                    let mut fv = k_fmt;
                    let mut po = post_op;
                    let mut args: [*mut c_void; 12] = [
                        (&mut wm as *mut CUdeviceptr).cast(),
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                        (&mut yf as *mut CUdeviceptr).cast(),
                        (&mut yb_null as *mut CUdeviceptr).cast(),
                        (&mut mv as *mut i32).cast(),
                        (&mut nv as *mut i32).cast(),
                        (&mut kv as *mut i32).cast(),
                        (&mut fv as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    let gy128 = (m as u32).div_ceil(128);
                    let _ = self.fns.pf_bq_gemm_tc_128x128;
                    self.launch_pdl(
                        self.fns.pf_bq_gemm_tc_64x128,
                        (n as u32) / 64,
                        gy128,
                        256,
                        &mut args,
                    )
                } else if m > 1
                    && act_tag != 3
                    && need_q <= pf.flist_xq.byte_len
                    && need_sc <= pf.flist_xsc.byte_len
                {
                    if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != 0 {
                        let mut xi = x;
                        let mut xq = pf.flist_xq.ptr;
                        let mut xs = pf.flist_xsc.ptr;
                        let mut cols = k;
                        let mut qa: [*mut c_void; 4] = [
                            (&mut xi as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xs as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.bq_i8_quant_act_w8,
                            ((k as u32) / 128).div_ceil(8),
                            m as u32,
                            256,
                            &mut qa,
                        )?;
                        pf.x_q8_src.set(x);
                        pf.x_quant_fmt.set(0);
                    }
                    self.gemv_bq_launch(
                        bq,
                        x,
                        pf.flist_xq.ptr,
                        pf.flist_xsc.ptr,
                        y,
                        n,
                        k,
                        m,
                        post_op,
                    )
                } else {
                    self.gemv_bq_launch(bq, x, 0, 0, y, n, k, m, post_op)
                }
            }
        }
    }
}

impl Q4PrefillScratch {
    pub(crate) fn alloc_with_mode(
        ctx: &Arc<CudaContextHandle>,
        compact_16gb: bool,
    ) -> Result<Self, String> {
        Self::alloc_with_options(ctx, compact_16gb, false, compact_16gb, 0, None)
    }

    /// Issue `#768`: For decode-time speculative verification (`B <= 32..128`) on 16 GB GPUs
    /// (both spilled `Official NVFP4` and `40/40 VRAM` Zero-Spill `FLIST 3.0 bpw`), allocate a
    /// right-sized scratch buffer (`~32–48 MiB`) instead of reserving `405–546 MiB` (`b = 2048`),
    /// preserving full `BevyRunaheadCache` capacity and unlocking `40/40 VRAM` Zero-Spill `DFlash 2`
    /// with `0 OOM`. Zero change on `>= 20 GiB` GPUs (`32 GB` / `72 GB`).
    pub(crate) fn alloc_for_verify(
        ctx: &Arc<CudaContextHandle>,
        spilled_layers: usize,
        min_b: usize,
    ) -> Result<Self, String> {
        let (_, raw_total) = ctx.mem_info().unwrap_or((0, 0));
        let budget_bytes = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let eff_total = budget_bytes.map_or(raw_total, |b| raw_total.min(b));
        if spilled_layers > 0 || (eff_total > 0 && eff_total < (20usize << 30)) {
            Self::alloc_with_options(ctx, false, false, false, 0, Some(min_b.max(32)))
        } else {
            Self::alloc_with_mode(ctx, false)
        }
    }

    pub(crate) fn alloc_with_options(
        ctx: &Arc<CudaContextHandle>,
        compact_16gb: bool,
        nvfp4_compact_16gb: bool,
        use_wy_fp8: bool,
        reserve_extra_bytes: usize,
        req_b_opt: Option<usize>,
    ) -> Result<Self, String> {
        Self::alloc_with_cap_override(
            ctx,
            compact_16gb,
            nvfp4_compact_16gb,
            use_wy_fp8,
            reserve_extra_bytes,
            req_b_opt,
            None,
        )
    }

    pub(crate) fn alloc_with_cap_override(
        ctx: &Arc<CudaContextHandle>,
        compact_16gb: bool,
        nvfp4_compact_16gb: bool,
        use_wy_fp8: bool,
        reserve_extra_bytes: usize,
        req_b_opt: Option<usize>,
        resident_32g_cap_override: Option<usize>,
    ) -> Result<Self, String> {
        let (raw_free, raw_total) = ctx.mem_info().unwrap_or((0, 0));
        let budget_bytes = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let total_vram = budget_bytes.map_or(raw_total, |b| raw_total.min(b));
        let already_used = raw_total.saturating_sub(raw_free);
        let free_vram =
            budget_bytes.map_or(raw_free, |b| raw_free.min(b.saturating_sub(already_used)));
        let gib = 1024usize * 1024 * 1024;
        let mib = 1024usize * 1024;
        let use_compact = compact_16gb && total_vram < 20 * gib;
        let use_nvfp4_compact = !use_compact && nvfp4_compact_16gb && total_vram < 20 * gib;
        let use_compact_hc = use_compact || use_nvfp4_compact;
        let use_compact_wy_fp8 = use_compact || (use_nvfp4_compact && use_wy_fp8);
        // Issue `#716` / `#719` / `#768`: With the 96 KiB/tok phase-disjoint arena:
        // - Standard mode: `~26 MiB + 260 KiB/tok` (`~546 MiB` at `b=2048`)
        // - `compact_16gb` (FLIST + BF16 HC + FP8 moe_down_out): `~26 MiB + 185 KiB/tok`
        //   (`~627 MiB` at `b=3328` -> `16K = 5` balanced chunks with `151 MiB` headroom on 16 GB!)
        // - `nvfp4_compact_16gb` (`#768`): BF16 HC (`16 KiB/tok`) + compact `x_bf16` (`4 KiB/tok`)
        //   + compact `moe_down_out` (`38 KiB/tok` FP16 WY / `23 KiB/tok` FP8 WY) -> `~204 KiB/tok`,
        //   fitting `b = 5504` (`3` chunks for `16K`) alongside the `434 MiB` async PCIe layer stager!
        let max_allowed_b = if total_vram < 20 * gib {
            if use_compact {
                if free_vram >= 920 * mib {
                    4096
                } else if free_vram >= 720 * mib {
                    3328
                } else if free_vram >= 520 * mib {
                    2048
                } else if free_vram >= 300 * mib {
                    1024
                } else {
                    512
                }
            } else if use_nvfp4_compact {
                let eff_free = free_vram.saturating_sub(reserve_extra_bytes);
                let kib_per_tok: usize = if use_wy_fp8 { 196 } else { 212 };
                let usable_kib = eff_free.saturating_sub(144 * mib) / 1024;
                // Under unified 40-layer NVFP4 cache (`#1191`), `eff_free >= 4 GiB` allows 1-chunk 16K prefill.
                let cap_b = if eff_free >= 4 * gib {
                    Q4_PF_MAX_B_72G
                } else {
                    5504
                };
                ((usable_kib / kib_per_tok) & !63).clamp(256, cap_b)
            } else if free_vram >= 640 * mib {
                2048
            } else if free_vram >= 380 * mib {
                1024
            } else if free_vram >= 240 * mib {
                512
            } else {
                256
            }
        } else if free_vram >= 32 * gib {
            Q4_PF_MAX_B_72G
        } else if free_vram >= 28 * gib {
            Q4_PF_MAX_B
        } else if free_vram >= 16 * gib {
            8192
        } else if free_vram >= 10 * gib {
            4096
        } else if free_vram >= 6 * gib {
            resident_32g_cap_override.map_or(2048, |c| c.clamp(2048, 8192))
        } else {
            1024
        };
        let default_b = match req_b_opt {
            Some(req_b) if req_b > 8192 => req_b.next_multiple_of(64).min(max_allowed_b),
            Some(req_b) => req_b
                .max(32)
                .checked_next_power_of_two()
                .unwrap_or(max_allowed_b)
                .min(max_allowed_b),
            None => max_allowed_b,
        };
        let b = std::env::var("LEANSONIC_Q4_MAX_PF_BATCH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map_or(default_b, |v| v.clamp(16, max_allowed_b));
        let phase_arena = DeviceBuf::alloc_zeroed(ctx, b * 96 * 1024)?;
        let arena_base = phase_arena.ptr;
        let off = |kib_per_tok: usize| ArenaSlice {
            ptr: arena_base + (b * kib_per_tok * 1024) as u64,
        };
        let hc_bytes = if use_compact_hc {
            (b * Q4_HC_D * 2).max(256 * Q4_HC_D * 4)
        } else {
            b * Q4_HC_D * 4
        };
        let x_bf16_bytes = if use_compact_hc {
            (b * Q4_D * 2).max(256 * Q4_HC_D * 2)
        } else {
            b * Q4_HC_D * 2
        };
        let sh_out_bytes = b * Q4_D * 4;
        // In `compact_16gb` / `nvfp4_compact_16gb` mode, `moe_down_out` holds FP8 block-32 MoE down
        // (`17 KiB/tok`) AND GDN Chunk-64 WY workspace (`22.06 KiB/tok` FP8 -> `23 KiB/tok`;
        // `36.06 KiB/tok` FP16 -> `38 KiB/tok`).
        let moe_down_bytes = if use_compact_wy_fp8 {
            (b.div_ceil(64) * 64 * 23 * 1024).max(256 * Q4_TOP_K * Q4_D * 4)
        } else if use_nvfp4_compact {
            (b.div_ceil(64) * 64 * 38 * 1024).max(256 * Q4_TOP_K * Q4_D * 4)
        } else {
            (b * Q4_TOP_K * Q4_D * 4).max(64 * Q4_TOP_K * Q4_D * 4)
        };
        let mut p = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let (
            i0,
            i1,
            i2,
            i3,
            i4,
            i5,
            i6,
            i7,
            i8,
            i9,
            i10,
            i11,
            i12,
            i13,
            i14,
            i15,
            i16,
            i17,
            i18,
            i19,
            i20,
            i21,
            i22,
            i23,
            i24,
            i25,
            i26,
        ) = (
            p.reserve(b.max(768) * 4)?,
            p.reserve(hc_bytes)?,
            p.reserve(b.max(64) * (8 * Q4_HC_LOW + 16) * 4)?,
            p.reserve(32 * Q4_HC_D * 4)?,
            p.reserve(b * 4 * 4)?,
            p.reserve(b * 4 * 4)?,
            p.reserve(b * Q4_D * 4)?,
            p.reserve(x_bf16_bytes)?,
            p.reserve(b * Q4_D)?,
            p.reserve(b * (Q4_D / 128) * 4)?,
            p.reserve(12288 * Q4_D)?,
            p.reserve(12288 * 32 * 2)?,
            p.reserve(b * Q4_D * 4)?,
            p.reserve(b * Q4_D * 4)?,
            p.reserve(b * 32 * 4)?,
            p.reserve(b * 32 * 4)?,
            p.reserve(b * 512 * 4)?,
            p.reserve(b * 512 * 4)?,
            p.reserve(b * Q4_EXP * 4)?,
            p.reserve(b * Q4_TOP_K * 4)?,
            p.reserve(b * Q4_TOP_K * 4)?,
            p.reserve(16384 * 4)?,
            p.reserve(b * Q4_TOP_K * 4)?,
            p.reserve(b * Q4_TOP_K * 4)?,
            p.reserve(moe_down_bytes)?,
            p.reserve(b * Q4_HC_D.max(Q4_TOP_K * 128 * 4))?,
            p.reserve(b * (Q4_HC_D / 128).max(Q4_TOP_K * 4) * 4)?,
        );
        let (i27, i28) = (p.reserve(sh_out_bytes)?, p.reserve(b * 4)?);
        let mut a = p.build_zeroed(ctx)?;
        Ok(Self {
            max_b: b,
            is_compact: use_compact,
            is_nvfp4_compact: use_nvfp4_compact,
            compact_wy_fp8: use_compact_wy_fp8,
            _phase_arena: phase_arena,
            tok_ids: a.take(i0),
            hc: a.take(i1),
            hc_norm: off(0),
            hc_low: a.take(i2),
            hc_up: a.take(i3),
            hc_inj: a.take(i4),
            hc_inj_tmp: a.take(i5),
            x: a.take(i6),
            x_bf16: a.take(i7),
            x_q8: a.take(i8),
            x_sc: a.take(i9),
            unpack_w_i8: a.take(i10),
            unpack_w_sc: a.take(i11),
            branch: a.take(i12),
            ple_emb: a.take(i13),
            ple_key: off(32),
            ple_val: off(64),
            qkv: off(0),
            qkv_norm: off(32),
            z: off(64),
            a: a.take(i14),
            b: a.take(i15),
            attn_raw: off(80),
            attn_out: off(0),
            q_rot: off(48),
            q_gate: off(80),
            k_tmp: a.take(i16),
            v_tmp: a.take(i17),
            router_logits: a.take(i18),
            top8_ids: a.take(i19),
            top8_w: a.take(i20),
            exp_offsets: a.take(i21),
            exp_tok_idx: a.take(i22),
            exp_slot_idx: a.take(i23),
            moe_mid: off(64),
            moe_down_out: a.take(i24),
            flist_xq: a.take(i25),
            flist_xsc: a.take(i26),
            sh_g: off(16),
            sh_u: off(18),
            sh_mid: off(20),
            sh_out: a.take(i27),
            sh_gate: a.take(i28),
            h_ple_emb: [
                PinnedHostBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
                PinnedHostBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            ],
            h_tok_ids: [
                PinnedHostBuf::alloc_zeroed(ctx, b.max(768) * 4)?,
                PinnedHostBuf::alloc_zeroed(ctx, b.max(768) * 4)?,
            ],
            h2d_done: {
                let mut ev0: CUevent = core::ptr::null_mut();
                let mut ev1: CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu((ctx.api.cuEventCreate)(&mut ev0, 2), "cuEventCreate(pf0)")?;
                    check_cu((ctx.api.cuEventCreate)(&mut ev1, 2), "cuEventCreate(pf1)")?;
                }
                [ev0, ev1]
            },
            ctx_ref: Arc::clone(ctx),
            x_bf16_src: core::cell::Cell::new(0),
            x_q8_src: core::cell::Cell::new(0),
            x_quant_fmt: core::cell::Cell::new(-1),
            pf_x_q8_fmt: core::cell::Cell::new(-1),
        })
    }
}

pub(crate) const RAGGED_META_MAX_SLOTS: usize =
    crate::generated_spec::Q4_RAGGED_META_MAX_SLOTS_1336_SSOT;
pub(crate) const RAGGED_META_MAX_CHUNKS: usize =
    crate::generated_spec::Q4_RAGGED_META_MAX_CHUNKS_1336_SSOT;
pub(crate) const RAGGED_META_MAX_TILES16: usize =
    crate::generated_spec::Q4_RAGGED_META_MAX_TILES16_1336_SSOT;
pub(crate) const RAGGED_META_OFF_SLOT: usize =
    crate::generated_spec::Q4_RAGGED_META_OFF_SLOT_1336_SSOT;
pub(crate) const RAGGED_META_OFF_SLOT_CHUNKS: usize =
    crate::generated_spec::Q4_RAGGED_META_OFF_SLOT_CHUNKS_1336_SSOT;
pub(crate) const RAGGED_META_OFF_HC_PTRS: usize =
    crate::generated_spec::Q4_RAGGED_META_OFF_HC_PTRS_1336_SSOT;
pub(crate) const RAGGED_META_OFF_CHUNK: usize =
    crate::generated_spec::Q4_RAGGED_META_OFF_CHUNK_1336_SSOT;
pub(crate) const RAGGED_META_OFF_TILE16: usize =
    crate::generated_spec::Q4_RAGGED_META_OFF_TILE16_1336_SSOT;
pub(crate) const RAGGED_META_TOTAL_BYTES: usize =
    crate::generated_spec::Q4_RAGGED_META_TOTAL_BYTES_1336_SSOT;

/// Per-slot descriptor in a ragged multi-slot prefill wave (`Issue #755`), matching CUDA `int4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RaggedSlotMeta {
    pub batch_idx: i32,
    pub row0: i32,
    pub len: i32,
    pub pos0: i32,
}

/// Per-slot Chunk-64 range (`chunk0`, `n_chunks`), matching CUDA `int2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RaggedSlotChunks {
    pub chunk0: i32,
    pub n_chunks: i32,
}

/// Per-64-token WY chunk or per-16-token conv tile descriptor, matching CUDA `int4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RaggedTileMeta {
    pub batch_idx: i32,
    pub global_row0: i32,
    pub tile_len: i32,
    pub local_t0: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RaggedPrefillPlan {
    pub slot_ids: Vec<usize>,
    pub slot_meta: Vec<RaggedSlotMeta>,
    pub slot_chunks: Vec<RaggedSlotChunks>,
    pub chunk_meta: Vec<RaggedTileMeta>,
    pub tile16_meta: Vec<RaggedTileMeta>,
    pub total_tokens: usize,
}

/// Build a zero-padding ragged multi-slot prefill plan where every 64-token WY chunk and every
/// 16-token causal-conv tile belongs strictly to one slot (never crossing slot boundaries).
pub(crate) fn build_ragged_prefill_plan(
    segs: &[(usize, usize, usize)],
) -> Result<RaggedPrefillPlan, String> {
    if !crate::generated_low_ir::q4_ragged_slot_count_valid_1336_ir(segs.len() as u64) {
        return Err(format!(
            "build_ragged_prefill_plan: invalid slot count {} (expected 1..={})",
            segs.len(),
            RAGGED_META_MAX_SLOTS
        ));
    }
    let mut slot_ids = Vec::with_capacity(segs.len());
    let mut slot_meta = Vec::with_capacity(segs.len());
    let mut slot_chunks = Vec::with_capacity(segs.len());
    let mut chunk_meta = Vec::new();
    let mut tile16_meta = Vec::new();
    let mut row_cursor = 0usize;
    for (batch_idx, &(slot_id, len, pos0)) in segs.iter().enumerate() {
        if len == 0 {
            return Err(format!(
                "build_ragged_prefill_plan: empty slice for slot {slot_id}"
            ));
        }
        if slot_ids.contains(&slot_id) {
            return Err(format!(
                "build_ragged_prefill_plan: duplicate slot {slot_id} in ragged wave"
            ));
        }
        slot_ids.push(slot_id);
        slot_meta.push(RaggedSlotMeta {
            batch_idx: batch_idx as i32,
            row0: row_cursor as i32,
            len: len as i32,
            pos0: pos0 as i32,
        });
        let chunk0 = chunk_meta.len();
        let mut local_t0 = 0usize;
        while local_t0 < len {
            let c_len =
                crate::generated_low_ir::q4_ragged_chunk64_len_1336_ir((len - local_t0) as u64)
                    as usize;
            chunk_meta.push(RaggedTileMeta {
                batch_idx: batch_idx as i32,
                global_row0: (row_cursor + local_t0) as i32,
                tile_len: c_len as i32,
                local_t0: local_t0 as i32,
            });
            local_t0 += c_len;
        }
        slot_chunks.push(RaggedSlotChunks {
            chunk0: chunk0 as i32,
            n_chunks: (chunk_meta.len() - chunk0) as i32,
        });
        let mut t16 = 0usize;
        while t16 < len {
            let t_len =
                crate::generated_low_ir::q4_ragged_tile16_len_1336_ir((len - t16) as u64) as usize;
            tile16_meta.push(RaggedTileMeta {
                batch_idx: batch_idx as i32,
                global_row0: (row_cursor + t16) as i32,
                tile_len: t_len as i32,
                local_t0: t16 as i32,
            });
            t16 += t_len;
        }
        row_cursor += len;
    }
    if !crate::generated_low_ir::q4_ragged_plan_counts_valid_1336_ir(
        chunk_meta.len() as u64,
        tile16_meta.len() as u64,
    ) {
        if chunk_meta.len() > RAGGED_META_MAX_CHUNKS {
            return Err(format!(
                "build_ragged_prefill_plan: total chunks {} exceeds {}",
                chunk_meta.len(),
                RAGGED_META_MAX_CHUNKS
            ));
        }
        return Err(format!(
            "build_ragged_prefill_plan: total 16-tiles {} exceeds {}",
            tile16_meta.len(),
            RAGGED_META_MAX_TILES16
        ));
    }
    Ok(RaggedPrefillPlan {
        slot_ids,
        slot_meta,
        slot_chunks,
        chunk_meta,
        tile16_meta,
        total_tokens: row_cursor,
    })
}

pub(crate) struct RaggedWaveRuntime<'a> {
    pub plan: &'a RaggedPrefillPlan,
    pub d_slot_ptrs: CUdeviceptr,
    pub d_slot_meta: CUdeviceptr,
    pub d_slot_chunks: CUdeviceptr,
    pub d_hc_ptrs: CUdeviceptr,
    pub d_chunk_meta: CUdeviceptr,
    pub d_tile16_meta: CUdeviceptr,
    pub layer_attn_idx: Vec<usize>,
    pub ple_conv_ptrs: [CUdeviceptr; RAGGED_META_MAX_SLOTS],
    pub qsa_slot_ptrs: Vec<[[CUdeviceptr; 6]; RAGGED_META_MAX_SLOTS]>,
    pub compute_logits: &'a [bool],
    pub any_logits: bool,
}

impl Qwen4GpuEngine {
    /// Per-slot Layer-1 PLE causal conv + ring commit for a ragged wave (`0-ULP` isolated).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_ragged_ple_conv(
        &self,
        rw: &RaggedWaveRuntime<'_>,
        ple: &PleGpu,
        pf_hc: CUdeviceptr,
        pf_ple_key: CUdeviceptr,
        pf_a: CUdeviceptr,
        pf_hc_bf16_mode: bool,
        pf_hc_flag: i32,
    ) -> Result<(), String> {
        let hc_row_bytes = Q4_HC_D * if pf_hc_bf16_mode { 2 } else { 4 };
        for (s, sm) in rw.plan.slot_meta.iter().enumerate() {
            let row0 = sm.row0 as usize;
            let sb = sm.len as usize;
            let mut hc = pf_hc + (row0 * hc_row_bytes) as u64;
            let mut kg = pf_ple_key + (row0 * Q4_HC_D * 4) as u64;
            let mut ic = pf_a + (row0 * 4 * 4) as u64;
            let mut nc = ple.norm_conv.ptr;
            let mut cw = ple.conv_w.ptr;
            let mut ch = rw.ple_conv_ptrs[s];
            let mut sp = sm.pos0;
            let mut zc = self.zero_centered | pf_hc_flag;
            let mut a2: [*mut c_void; 8] = [
                (&mut hc as *mut CUdeviceptr).cast(),
                (&mut kg as *mut CUdeviceptr).cast(),
                (&mut ic as *mut CUdeviceptr).cast(),
                (&mut nc as *mut CUdeviceptr).cast(),
                (&mut cw as *mut CUdeviceptr).cast(),
                (&mut ch as *mut CUdeviceptr).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch(self.fns.pf_ple_conv_step2, 32, sb as u32, 256, &mut a2)?;
            let mut bb_s = sm.len;
            let mut a3: [*mut c_void; 4] = [
                (&mut kg as *mut CUdeviceptr).cast(),
                (&mut ch as *mut CUdeviceptr).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut bb_s as *mut i32).cast(),
            ];
            self.launch(self.fns.pf_ple_conv_commit, 32, 1, 256, &mut a3)?;
        }
        Ok(())
    }

    /// Post-Final-HC tail gather (`d_hc` + `x_last`), DFlash 2 per-slot tap commit, and single
    /// batched `lm_head` + argmax/sampling across all `C` slots in the ragged wave.
    pub(crate) fn prefill_ragged_tail_and_logits(
        &mut self,
        rw: &RaggedWaveRuntime<'_>,
        pf_hc: CUdeviceptr,
        pf_x: CUdeviceptr,
        pf_qkv: CUdeviceptr,
        pf_hc_bf16_mode: bool,
    ) -> Result<Vec<u32>, String> {
        let c = rw.plan.slot_meta.len();
        if let Some(df2) = &mut self.dflash2 {
            for (s, &sl) in rw.plan.slot_ids.iter().enumerate() {
                df2.select_seq(sl)?;
                df2.commit_tap_range(
                    rw.plan.slot_meta[s].row0 as usize,
                    rw.plan.slot_meta[s].len as usize,
                )?;
            }
            df2.select_seq(0)?;
        }
        let x_last_out: CUdeviceptr = if rw.any_logits { pf_qkv } else { 0 };
        {
            let mut phc = pf_hc;
            let mut px = pf_x;
            let mut dhc = rw.d_hc_ptrs;
            let mut xlo = x_last_out;
            let mut sm = rw.d_slot_meta;
            let mut hb = if pf_hc_bf16_mode { 1i32 } else { 0i32 };
            let mut a_gt: [*mut c_void; 6] = [
                (&mut phc as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut dhc as *mut CUdeviceptr).cast(),
                (&mut xlo as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut hb as *mut i32).cast(),
            ];
            self.launch(self.fns.ms_ragged_gather_tail, c as u32, 1, 256, &mut a_gt)?;
        }
        let mut out_toks = vec![0u32; c];
        if rw.any_logits {
            let logits_c = self
                .d_logits_c4
                .as_ref()
                .ok_or("d_logits_c4 not initialized")?
                .ptr;
            let argmax_c = self
                .d_argmax_c4
                .as_ref()
                .ok_or("d_argmax_c4 not initialized")?
                .ptr;
            self.lm_head_launch(x_last_out, logits_c, c as i32)?;
            self.mask_think_open_if_forbidden(logits_c, c)?;
            self.logits_dirty.set(false);
            self.logits_dirty_forbid.set(false);
            self.logits_dirty_allow_bitset.set(false);
            if self.sampling_temp > 0.0 && !self.allow_bitset_active {
                for off in (0..c).step_by(16) {
                    let sub = (c - off).min(16);
                    let x_sub = x_last_out + (off * Q4_D * 4) as u64;
                    let lg_sub = logits_c + (off * Q4_VOCAB * 4) as u64;
                    self.enqueue_sample_rows(x_sub, lg_sub, 0, sub, true)?;
                    self.ctx.sync_compute()?;
                    for r in 0..sub {
                        let idx = off + r;
                        if rw.compute_logits[idx] {
                            let end_pos =
                                (rw.plan.slot_meta[idx].pos0 + rw.plan.slot_meta[idx].len) as usize;
                            out_toks[idx] =
                                self.sample_row_from_pinned(r, end_pos.saturating_sub(1));
                        }
                    }
                }
            } else {
                let mut lg = logits_c;
                let mut out = argmax_c;
                let mut a_am: [*mut c_void; 2] = [
                    (&mut lg as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.argmax_vocab, 1, c as u32, 256, &mut a_am)?;
                let mut raw_ids = [0i32; RAGGED_META_MAX_SLOTS];
                self.ctx.sync_compute()?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            raw_ids.as_mut_ptr().cast(),
                            argmax_c,
                            c * 4,
                        ),
                        "cuMemcpyDtoH(ragged_argmax)",
                    )?;
                }
                for idx in 0..c {
                    if rw.compute_logits[idx] {
                        out_toks[idx] = raw_ids[idx] as u32;
                    }
                }
            }
        } else {
            self.ctx.sync_compute()?;
        }
        Ok(out_toks)
    }

    /// Ragged Multi-Slot Batched Prefill (`C = 2..=32`, Issue `#755`):
    /// Packs `C` variable-length slot slices into a single contiguous `[B_tot]` ragged wave so
    /// all 40 layers of Hyper-Connections, QKV/Z/A/B, O-proj, Shared Expert, Grouped MoE, and
    /// `lm_head` read weights `1x` instead of `Cx`, while GDN runs in 1 ragged launch per stage
    /// (`q4_ms_gdn_conv_norm_ragged` / `q4_ms_gdn_wy_ragged_prep[_fp8]` /
    /// `q4_ms_gdn_conv_commit_ragged` / `q4_ms_gdn_wy_ragged_rec[_fp8]`) with `0` cross-slot
    /// contamination. Delegates `C = 1` directly to `prefill_slot_chunk` (`0.00%` overhead).
    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], bool)],
    ) -> Result<Vec<u32>, String> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            let (slot, toks, cl) = reqs[0];
            return Ok(vec![self.prefill_slot_chunk(slot, toks, cl)?]);
        }
        self.wait_pending_gdn_commit()?;
        for (i, &(slot, toks, _)) in reqs.iter().enumerate() {
            if slot >= self.num_slots() {
                return Err(format!(
                    "prefill_ragged_slots: slot {slot} out of range (num_slots={})",
                    self.num_slots()
                ));
            }
            if toks.is_empty() {
                return Err(format!(
                    "prefill_ragged_slots: empty token slice for slot {slot}"
                ));
            }
            if reqs[..i].iter().any(|&(prev, _, _)| prev == slot) {
                return Err(format!(
                    "prefill_ragged_slots: duplicate slot {slot} in single batch"
                ));
            }
            let cur_pos = if slot == 0 {
                self.pos
            } else {
                self.extra_slots[slot - 1].pos
            };
            if cur_pos + toks.len() > self.max_ctx {
                return Err(format!(
                    "ContextLimitReached: slot {slot} pos {} + {} > max_ctx {}",
                    cur_pos,
                    toks.len(),
                    self.max_ctx
                ));
            }
        }

        if self.loop_active() || self.mtp.is_some() || self.ms_decode_scratch.is_none() {
            let mut out = Vec::with_capacity(reqs.len());
            for &(slot, toks, cl) in reqs {
                out.push(self.prefill_slot_chunk(slot, toks, cl)?);
            }
            return Ok(out);
        }

        self.ensure_canonical_ssm_parity()?;
        let hc_bf16_env_allowed = self.hot_env.pf_hc_bf16;
        let compact_16gb = compact_16gb_allowed(
            matches!(self.layers[0].moe, MoeWeightsGpu::Flist { .. }),
            self.all_hc_block_quant(),
            self.use_wy_fp8_prefill,
            hc_bf16_env_allowed,
            false,
        );
        if self
            .pf_scratch
            .as_ref()
            .is_some_and(|pf| pf.is_compact && !compact_16gb)
        {
            self.pf_scratch = None;
        }
        if self.pf_scratch.is_none() {
            self.pf_scratch = Some(Q4PrefillScratch::alloc_with_mode(&self.ctx, compact_16gb)?);
        }

        let (wave_max_b, max_wy_chunks) = {
            let pf = self.pf_scratch.as_ref().unwrap();
            let mut b_cap = pf.max_b;
            let has_non_nvfp4_moe = self
                .layers
                .first()
                .is_some_and(|l| !matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }));
            if self.is_flist || has_non_nvfp4_moe {
                b_cap = b_cap.min(4096);
            }
            if self.dflash2.is_some() {
                b_cap = b_cap.min(crate::blocks::spec::dflash2_w8_host::Q4_DF2_WINDOW);
            }
            let bytes_per_chunk = if self.use_wy_fp8_prefill {
                1_441_920usize
            } else {
                2_359_424usize
            };
            let wy_cap = (pf.moe_down_out.byte_len / bytes_per_chunk).min(RAGGED_META_MAX_CHUNKS);
            (b_cap, wy_cap)
        };

        let mut results = vec![0u32; reqs.len()];
        let mut cursor = 0usize;
        while cursor < reqs.len() {
            let (_, first_toks, _) = reqs[cursor];
            let first_chunks = first_toks.len().div_ceil(64);
            let first_t16 = first_toks.len().div_ceil(16);
            if first_toks.len() > wave_max_b
                || first_chunks > max_wy_chunks
                || first_t16 > RAGGED_META_MAX_TILES16
            {
                let (slot, toks, cl) = reqs[cursor];
                results[cursor] = self.prefill_slot_chunk(slot, toks, cl)?;
                cursor += 1;
                continue;
            }
            let mut end = cursor + 1;
            let mut acc_toks = first_toks.len();
            let mut acc_chunks = first_chunks;
            let mut acc_t16 = first_t16;
            while end < reqs.len() && (end - cursor) < RAGGED_META_MAX_SLOTS {
                let n = reqs[end].1.len();
                let nc = n.div_ceil(64);
                let nt16 = n.div_ceil(16);
                if acc_toks + n > wave_max_b
                    || acc_chunks + nc > max_wy_chunks
                    || acc_t16 + nt16 > RAGGED_META_MAX_TILES16
                {
                    break;
                }
                acc_toks += n;
                acc_chunks += nc;
                acc_t16 += nt16;
                end += 1;
            }
            let wave = &reqs[cursor..end];
            if wave.len() == 1 {
                let (slot, toks, cl) = wave[0];
                results[cursor] = self.prefill_slot_chunk(slot, toks, cl)?;
                cursor = end;
                continue;
            }
            let wave_out = self.run_ragged_prefill_wave(wave)?;
            results[cursor..end].copy_from_slice(&wave_out);
            cursor = end;
        }
        Ok(results)
    }

    pub(crate) fn run_ragged_prefill_wave(
        &mut self,
        wave: &[(usize, &[u32], bool)],
    ) -> Result<Vec<u32>, String> {
        let c = wave.len();
        let mut segs = Vec::with_capacity(c);
        let mut compute_logits = Vec::with_capacity(c);
        let mut any_logits = false;
        let mut tokens_concat = Vec::new();
        for &(slot, toks, cl) in wave {
            let pos0 = if slot == 0 {
                self.pos
            } else {
                self.extra_slots[slot - 1].pos
            };
            segs.push((slot, toks.len(), pos0));
            compute_logits.push(cl);
            any_logits |= cl;
            tokens_concat.extend_from_slice(toks);
            self.observe_tok_slice(toks);
        }
        // Issue #808: Ensure VMM CoW QSA KV pages for `[pos0, pos0 + len)` are backed RW per slot.
        for &(slot, len, pos0) in &segs {
            self.ensure_slot_kv_rw(slot, pos0, pos0 + len)?;
        }
        let plan = build_ragged_prefill_plan(&segs)?;

        // 1. Gather per-slot PLE embeddings + concatenated token IDs into `pf_scratch` pinned buffers.
        {
            let (h_ple_ptr, h_tok_ptr) = {
                let pf = self.pf_scratch.as_ref().unwrap();
                (
                    pf.h_ple_emb[0].host_ptr as *mut f32,
                    pf.h_tok_ids[0].host_ptr as *mut i32,
                )
            };
            let ple_l1 = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            let m = ple_l1.multipliers;
            let head_sizes = ple_l1.head_sizes;
            let head_offsets = ple_l1.head_offsets;
            let fp8_lut = ple_l1.fp8_lut;
            let shard_views_opt = if ple_l1.ssd_store.is_none() && ple_l1.quant_table.is_none() {
                let views: Vec<&[u8]> = ple_l1
                    .shard_keys
                    .iter()
                    .map(|k| {
                        self.sharded
                            .get(k)
                            .map(|tv| tv.data)
                            .ok_or_else(|| format!("missing {k}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let is_fp8_ple = self
                    .sharded
                    .get(&ple_l1.shard_keys[0])
                    .is_some_and(|tv| tv.dtype == "F8_E4M3");
                Some((views, is_fp8_ple))
            } else {
                None
            };
            let total_toks = plan.total_tokens;
            let ple_all = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, total_toks * Q4_D) };
            let tok_all = unsafe { core::slice::from_raw_parts_mut(h_tok_ptr, total_toks) };
            for (s, &(slot, toks, _)) in wave.iter().enumerate() {
                let row0 = plan.slot_meta[s].row0 as usize;
                let cb = toks.len();
                let (init_prev1, init_prev2) = if slot == 0 {
                    (self.ple_prev1, self.ple_prev2)
                } else {
                    let es = &self.extra_slots[slot - 1];
                    (es.ple_prev1, es.ple_prev2)
                };
                let ple_host = &mut ple_all[row0 * Q4_D..(row0 + cb) * Q4_D];
                let tok_host = &mut tok_all[row0..row0 + cb];
                if let Some(ssd_store) = ple_l1.ssd_store.as_ref() {
                    let mut reqs_ssd: Vec<(usize, usize)> = Vec::with_capacity(cb * 16);
                    for (ti, &tok) in toks.iter().enumerate() {
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            toks[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            toks[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            reqs_ssd.push((
                                (gid / Q4_PLE_SHARD_ROWS) as usize,
                                (gid % Q4_PLE_SHARD_ROWS) as usize,
                            ));
                        }
                    }
                    ssd_store.prewarm_batch_parallel(&reqs_ssd, 8)?;
                    for (ti, &tok) in toks.iter().enumerate() {
                        tok_host[ti] = tok as i32;
                        let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                        for h in 0..16usize {
                            let (shard_idx, row_idx) = reqs_ssd[ti * 16 + h];
                            ple_l1.read_row_f32(
                                &self.sharded,
                                shard_idx,
                                row_idx,
                                &mut dst[h * 128..(h + 1) * 128],
                            )?;
                        }
                    }
                } else if let Some(qt) = ple_l1.quant_table.as_ref() {
                    for (ti, &tok) in toks.iter().enumerate() {
                        tok_host[ti] = tok as i32;
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            toks[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            toks[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                            let _ = qt.read_row_f32(
                                shard_idx,
                                row_idx,
                                &mut dst[h * 128..(h + 1) * 128],
                            );
                        }
                    }
                } else if let Some((ref shard_views, is_fp8_ple)) = shard_views_opt {
                    for (ti, &tok) in toks.iter().enumerate() {
                        tok_host[ti] = tok as i32;
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            toks[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            toks[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                            let raw = shard_views[shard_idx];
                            if is_fp8_ple {
                                let row_u8 = &raw[row_idx * 128..(row_idx + 1) * 128];
                                for j in 0..128 {
                                    dst[h * 128 + j] = fp8_lut[row_u8[j] as usize];
                                }
                            } else {
                                let row_u16 = unsafe {
                                    core::slice::from_raw_parts(
                                        raw.as_ptr().add(row_idx * 128 * 2).cast::<u16>(),
                                        128,
                                    )
                                };
                                for j in 0..128 {
                                    dst[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                                }
                            }
                        }
                    }
                }
                let (new_p1, new_p2) = if cb >= 2 {
                    (toks[cb - 1] as i64, toks[cb - 2] as i64)
                } else {
                    (toks[0] as i64, init_prev1)
                };
                if slot == 0 {
                    self.ple_prev1 = new_p1;
                    self.ple_prev2 = new_p2;
                } else {
                    let es = &mut self.extra_slots[slot - 1];
                    es.ple_prev1 = new_p1;
                    es.ple_prev2 = new_p2;
                }
            }
        }

        // 2. Populate per-slot GPU pointer table (`d_slot_ptrs`) + ragged metadata (`d_ragged_meta`).
        let mut layer_attn_idx = vec![0usize; self.num_layers];
        let mut ple_conv_ptrs = [0u64; RAGGED_META_MAX_SLOTS];
        let mut qsa_slot_ptrs = Vec::with_capacity(self.num_qsa_layers);
        let slot_ptr_rows = crate::generated_low_ir::gdn_qsa_slot_ptr_rows_ir(
            self.num_gdn_layers as u64,
            self.num_qsa_layers as u64,
        ) as usize;
        let qsa_ptr_base =
            crate::generated_low_ir::gdn_qsa_slot_ptr_qsa_base_ir(self.num_gdn_layers as u64)
                as usize;
        let (d_slot_ptrs, d_ragged_meta) = {
            let ms_scr = self.ms_decode_scratch.as_ref().unwrap();
            let h_ptrs = unsafe {
                core::slice::from_raw_parts_mut(
                    ms_scr.h_slot_ptrs.host_ptr as *mut u64,
                    slot_ptr_rows * 32,
                )
            };
            if let Some(ple) = &self.layers[1].ple {
                for (s, &sl) in plan.slot_ids.iter().enumerate() {
                    let ptr = if sl == 0 {
                        ple.conv_hist4.ptr
                    } else {
                        self.extra_slots[sl - 1].ple_conv_hist4.ptr
                    };
                    h_ptrs[s] = ptr;
                    ple_conv_ptrs[s] = ptr;
                }
            }
            let mut gi_p = 0usize;
            let mut qi_p = 0usize;
            for (l, layer) in self.layers.iter().enumerate() {
                match &layer.attn {
                    AttnLayerGpu::Gdn {
                        conv_state,
                        ssm_state,
                        ..
                    } => {
                        layer_attn_idx[l] = gi_p;
                        let base = (1 + gi_p * 2) * 32;
                        for (s, &sl) in plan.slot_ids.iter().enumerate() {
                            h_ptrs[base + s] = if sl == 0 {
                                conv_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_conv[gi_p].ptr
                            };
                            h_ptrs[base + 32 + s] = if sl == 0 {
                                ssm_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_ssm[gi_p].ptr
                            };
                        }
                        gi_p += 1;
                    }
                    AttnLayerGpu::Qsa {
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        idx_raw_k_ring,
                        idx_block_k,
                        ..
                    } => {
                        layer_attn_idx[l] = qi_p;
                        let base = (qsa_ptr_base + qi_p * 6) * 32;
                        let mut q_arr = [[0u64; 6]; RAGGED_META_MAX_SLOTS];
                        for (s, &sl) in plan.slot_ids.iter().enumerate() {
                            let ptrs6 = if sl == 0 {
                                [
                                    k_cache.ptr,
                                    v_cache.ptr,
                                    k_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                                    v_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                                    idx_raw_k_ring.ptr,
                                    idx_block_k.ptr,
                                ]
                            } else {
                                let es = &self.extra_slots[sl - 1];
                                [
                                    es.qsa_k[qi_p].ptr,
                                    es.qsa_v[qi_p].ptr,
                                    es.qsa_ks[qi_p].as_ref().map(|b| b.ptr).unwrap_or(0),
                                    es.qsa_vs[qi_p].as_ref().map(|b| b.ptr).unwrap_or(0),
                                    es.qsa_idx_ring[qi_p].ptr,
                                    es.qsa_idx_blk[qi_p].ptr,
                                ]
                            };
                            q_arr[s] = ptrs6;
                            h_ptrs[base + s] = ptrs6[0];
                            h_ptrs[base + 32 + s] = ptrs6[1];
                            h_ptrs[base + 64 + s] = ptrs6[2];
                            h_ptrs[base + 96 + s] = ptrs6[3];
                            h_ptrs[base + 128 + s] = ptrs6[4];
                            h_ptrs[base + 160 + s] = ptrs6[5];
                        }
                        qsa_slot_ptrs.push(q_arr);
                        qi_p += 1;
                    }
                }
            }
            unsafe {
                let meta_base = ms_scr.h_ragged_meta.host_ptr;
                core::ptr::copy_nonoverlapping(
                    plan.slot_meta.as_ptr(),
                    meta_base.add(RAGGED_META_OFF_SLOT).cast::<RaggedSlotMeta>(),
                    plan.slot_meta.len(),
                );
                core::ptr::copy_nonoverlapping(
                    plan.slot_chunks.as_ptr(),
                    meta_base
                        .add(RAGGED_META_OFF_SLOT_CHUNKS)
                        .cast::<RaggedSlotChunks>(),
                    plan.slot_chunks.len(),
                );
                let hc_dst = meta_base.add(RAGGED_META_OFF_HC_PTRS).cast::<u64>();
                for (s, &sl) in plan.slot_ids.iter().enumerate() {
                    let hc_ptr = if sl == 0 {
                        self.d_hc.ptr
                    } else {
                        self.extra_slots[sl - 1].d_hc.ptr
                    };
                    *hc_dst.add(s) = hc_ptr;
                }
                core::ptr::copy_nonoverlapping(
                    plan.chunk_meta.as_ptr(),
                    meta_base
                        .add(RAGGED_META_OFF_CHUNK)
                        .cast::<RaggedTileMeta>(),
                    plan.chunk_meta.len(),
                );
                core::ptr::copy_nonoverlapping(
                    plan.tile16_meta.as_ptr(),
                    meta_base
                        .add(RAGGED_META_OFF_TILE16)
                        .cast::<RaggedTileMeta>(),
                    plan.tile16_meta.len(),
                );
                let upload_meta_bytes = RAGGED_META_OFF_TILE16
                    + plan.tile16_meta.len() * core::mem::size_of::<RaggedTileMeta>();
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        ms_scr.d_slot_ptrs.ptr,
                        ms_scr.h_slot_ptrs.host_ptr.cast(),
                        slot_ptr_rows * 32 * 8,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(ragged_slot_ptrs)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        ms_scr.d_ragged_meta.ptr,
                        ms_scr.h_ragged_meta.host_ptr.cast(),
                        upload_meta_bytes,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(ragged_meta)",
                )?;
            }
            (ms_scr.d_slot_ptrs.ptr, ms_scr.d_ragged_meta.ptr)
        };

        // 3. Note tokens per slot in DFlash 2 (when enabled).
        if self.dflash2.is_some() {
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                for &(slot, toks, _) in wave {
                    df2.select_seq(slot)?;
                    df2.note_tokens(toks, head_ref)?;
                }
                df2.select_seq(0)?;
            }
        }

        // 4. Execute single ragged forward pass across all 40 layers + batched LM head!
        let rw = RaggedWaveRuntime {
            plan: &plan,
            d_slot_ptrs,
            d_slot_meta: d_ragged_meta + RAGGED_META_OFF_SLOT as u64,
            d_slot_chunks: d_ragged_meta + RAGGED_META_OFF_SLOT_CHUNKS as u64,
            d_hc_ptrs: d_ragged_meta + RAGGED_META_OFF_HC_PTRS as u64,
            d_chunk_meta: d_ragged_meta + RAGGED_META_OFF_CHUNK as u64,
            d_tile16_meta: d_ragged_meta + RAGGED_META_OFF_TILE16 as u64,
            layer_attn_idx,
            ple_conv_ptrs,
            qsa_slot_ptrs,
            compute_logits: &compute_logits,
            any_logits,
        };
        let next_toks =
            self.forward_prefill_impl(&tokens_concat, rw.any_logits, Some(&rw), false)?;

        // 5. Commit per-slot positions!
        for &(slot, toks, _) in wave {
            if slot == 0 {
                self.pos += toks.len();
            } else {
                self.extra_slots[slot - 1].pos += toks.len();
            }
        }
        Ok(next_toks)
    }

    /// Issue #931: Unified BF16 `o_proj` QSA FlashAttention launcher (normal & variable-length).
    /// Dispatches via Lean 4 `LowRustIR` (`plan_q4_bf16_dense_qsa_931_packed_ir`) to the existing
    /// 15-arg async-K/V reverse-CTA `q4_pf_qsa_flash_attn_2q_pdl` (`out_qfmt = -1`, `out_bf16 = x_bf16`)
    /// whenever `sm_120`, FP16/INT8 KV (`kv_mode != 2`), `sel_ptr == 0` (dense), `b > 0`, and
    /// `start_pos + b <= 2048` (default ON; disable via `LEANSONIC_Q4_BF16_QSA_2Q_PDL=0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_bf16_qsa_flash_attn_931(
        &self,
        mut qo: CUdeviceptr,
        mut qg: CUdeviceptr,
        mut kc: CUdeviceptr,
        mut vc: CUdeviceptr,
        mut ks: CUdeviceptr,
        mut vs: CUdeviceptr,
        mut aob: CUdeviceptr,
        mut start_pos: i32,
        mut b: i32,
        mut ki8_attn: i32,
        mut sel_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        static BF16_QSA_2Q_PDL_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mut ao_null: CUdeviceptr = 0;
        let sm_maj = self
            .ctx
            .compute_capability()
            .map_or(0u64, |(maj, _)| maj as u64);
        let plan_931 = if start_pos >= 0
            && b > 0
            && *BF16_QSA_2Q_PDL_ENV.get_or_init(|| {
                std::env::var("LEANSONIC_Q4_BF16_QSA_2Q_PDL")
                    .map(|v| v != "0")
                    .unwrap_or(true)
            }) {
            crate::generated_low_ir::plan_q4_bf16_dense_qsa_931_packed_ir(
                self.kv_mode as u64,
                sel_ptr,
                start_pos as u64,
                b as u64,
                sm_maj,
            )
        } else {
            0
        };
        if plan_931 != 0 {
            let gy = (plan_931 & 0xFFFF) as u32;
            let bx = ((plan_931 >> 16) & 0xFFFF) as u32;
            let mut oq_null: CUdeviceptr = 0;
            let mut osc_null: CUdeviceptr = 0;
            let mut qf: i32 = -1;
            let mut a15: [*mut c_void; 15] = [
                (&mut qo as *mut CUdeviceptr).cast(),
                (&mut qg as *mut CUdeviceptr).cast(),
                (&mut kc as *mut CUdeviceptr).cast(),
                (&mut vc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut CUdeviceptr).cast(),
                (&mut vs as *mut CUdeviceptr).cast(),
                (&mut ao_null as *mut CUdeviceptr).cast(),
                (&mut aob as *mut CUdeviceptr).cast(),
                (&mut oq_null as *mut CUdeviceptr).cast(),
                (&mut osc_null as *mut CUdeviceptr).cast(),
                (&mut qf as *mut i32).cast(),
                (&mut start_pos as *mut i32).cast(),
                (&mut b as *mut i32).cast(),
                (&mut ki8_attn as *mut i32).cast(),
                (&mut sel_ptr as *mut CUdeviceptr).cast(),
            ];
            return self.launch_pdl(self.fns.pf_qsa_flash_attn_2q_pdl, 2, gy, bx, &mut a15);
        }
        let mut a12: [*mut c_void; 12] = [
            (&mut qo as *mut CUdeviceptr).cast(),
            (&mut qg as *mut CUdeviceptr).cast(),
            (&mut kc as *mut CUdeviceptr).cast(),
            (&mut vc as *mut CUdeviceptr).cast(),
            (&mut ks as *mut CUdeviceptr).cast(),
            (&mut vs as *mut CUdeviceptr).cast(),
            (&mut ao_null as *mut CUdeviceptr).cast(),
            (&mut aob as *mut CUdeviceptr).cast(),
            (&mut start_pos as *mut i32).cast(),
            (&mut b as *mut i32).cast(),
            (&mut ki8_attn as *mut i32).cast(),
            (&mut sel_ptr as *mut CUdeviceptr).cast(),
        ];
        if self.kv_mode == 2 {
            self.launch(self.fns.pf_qsa_flash_attn_nvfp4, 2, b as u32, 256, &mut a12)
        } else if sel_ptr != 0 && start_pos >= 4096 {
            self.launch(
                self.fns.pf_qsa_flash_attn_2q,
                2,
                (b as u32).div_ceil(2),
                128,
                &mut a12,
            )
        } else {
            self.launch(
                self.fns.pf_qsa_flash_attn,
                2,
                (b as u32).div_ceil(4),
                256,
                &mut a12,
            )
        }
    }
}

#[cfg(test)]
pub(crate) mod v3_bf16_tc_launch_planner_tests {
    use crate::generated_low_ir::plan_q4_bf16_tc_packed_ir;

    #[test]
    fn bf16_tc_planner_selects_tile_regime_and_rejects_faults() {
        // Large prefill (4096x4096): selects 128x128 (kernel_id=1, 32x32 grid, 256 threads)
        let p_large = plan_q4_bf16_tc_packed_ir(4096, 4096, 110);
        assert_eq!(p_large & 0xFFFF, 32);
        assert_eq!((p_large >> 16) & 0xFFFF, 32);
        assert_eq!((p_large >> 32) & 0xFFFF, 256);
        assert_eq!((p_large >> 48) & 0xFF, 1);

        // Short prefill (m=64 < 96): selects 64x128 (kernel_id=2, 32x1 grid, 128 threads)
        let p_small = plan_q4_bf16_tc_packed_ir(64, 4096, 110);
        assert_eq!(p_small & 0xFFFF, 32);
        assert_eq!((p_small >> 16) & 0xFFFF, 1);
        assert_eq!((p_small >> 32) & 0xFFFF, 128);
        assert_eq!((p_small >> 48) & 0xFF, 2);

        // Red-Control planted faults: m=0, unaligned n, grid_y overflow (> 65535)
        assert_eq!(plan_q4_bf16_tc_packed_ir(0, 4096, 110), 0);
        assert_eq!(plan_q4_bf16_tc_packed_ir(4096, 100, 110), 0);
        assert_eq!(plan_q4_bf16_tc_packed_ir(65_536 * 128, 4096, 110), 0);
    }

    #[test]
    fn w8a8_fp8_streamk_planner_preserves_splitk_773_and_rejects_faults() {
        use crate::generated_low_ir::plan_q4_w8a8_fp8_streamk_packed_ir;
        // #773 regression guard: split_k=4 MUST be preserved even when ob >= sm_count (b=16384)
        let p4 = plan_q4_w8a8_fp8_streamk_packed_ir(16_384, 4096, 4, 110, true);
        assert_eq!(p4 & 0xFFFF, 110);
        assert_eq!((p4 >> 16) & 0xFFFF, 4);
        assert_eq!((p4 >> 32) & 0xFFFF, 256);
        assert_eq!((p4 >> 48) & 0xFF, 1);
        assert_eq!((p4 >> 56) & 1, 1);

        // W8A8 INT8 on RTX PRO 4500 (82 SMs), split_k=0 clamps to 1
        let p1 = plan_q4_w8a8_fp8_streamk_packed_ir(4096, 4096, 0, 82, false);
        assert_eq!(p1 & 0xFFFF, 82);
        assert_eq!((p1 >> 16) & 0xFFFF, 1);
        assert_eq!((p1 >> 48) & 0xFF, 2);

        // Red-Control planted faults
        assert_eq!(plan_q4_w8a8_fp8_streamk_packed_ir(0, 4096, 1, 110, true), 0);
        assert_eq!(
            plan_q4_w8a8_fp8_streamk_packed_ir(4096, 100, 1, 110, true),
            0
        );
        assert_eq!(
            plan_q4_w8a8_fp8_streamk_packed_ir(4096, 4096, 1, 0, true),
            0
        );
    }

    #[test]
    fn nvfp4_streamk_planner_matches_dual_blackwell_and_rejects_faults() {
        use crate::generated_low_ir::plan_q4_nvfp4_streamk_packed_ir;
        let p5000 = plan_q4_nvfp4_streamk_packed_ir(4096, 4096, 110);
        assert_eq!(p5000 & 0xFFFF, 110);
        assert_eq!((p5000 >> 16) & 0xFFFF, 256);
        assert_eq!((p5000 >> 32) & 0xFFFF, 55_296);
        assert_eq!((p5000 >> 48) & 1, 1);

        let p4500 = plan_q4_nvfp4_streamk_packed_ir(4096, 4096, 82);
        assert_eq!(p4500 & 0xFFFF, 82);
        assert_eq!((p4500 >> 32) & 0xFFFF, 55_296);

        let p_small = plan_q4_nvfp4_streamk_packed_ir(64, 256, 110);
        assert_eq!(p_small & 0xFFFF, 2);

        assert_eq!(plan_q4_nvfp4_streamk_packed_ir(0, 4096, 110), 0);
        assert_eq!(plan_q4_nvfp4_streamk_packed_ir(4096, 100, 110), 0);
        assert_eq!(plan_q4_nvfp4_streamk_packed_ir(4096, 4096, 0), 0);
        assert_eq!(plan_q4_nvfp4_streamk_packed_ir(4096, 4096, 65_536), 0);
    }

    #[test]
    fn bf16_dense_qsa_931_planner_admits_fp16_int8_dense_and_rejects_faults() {
        use crate::generated_low_ir::plan_q4_bf16_dense_qsa_931_packed_ir;
        // FP16 (kv=0) & INT8 (kv=1) dense <= 2048 on sm_120 -> grid_y = ceil(b/4), block = 256, id = 1
        let p2048 = plan_q4_bf16_dense_qsa_931_packed_ir(0, 0, 0, 2048, 12);
        assert_eq!(p2048 & 0xFFFF, 512);
        assert_eq!((p2048 >> 16) & 0xFFFF, 256);
        assert_eq!((p2048 >> 32) & 0xFFFF, 1);

        let p33_i8 = plan_q4_bf16_dense_qsa_931_packed_ir(1, 0, 512, 33, 12);
        assert_eq!(p33_i8 & 0xFFFF, 9);
        assert_eq!((p33_i8 >> 16) & 0xFFFF, 256);

        // Planted faults / fallback boundaries: NVFP4 KV (kv=2), sparse sel_ptr != 0,
        // start+b > 2048, b=0, non-Blackwell sm_maj != 12, and u64::MAX saturating overflow
        assert_eq!(plan_q4_bf16_dense_qsa_931_packed_ir(2, 0, 0, 2048, 12), 0);
        assert_eq!(plan_q4_bf16_dense_qsa_931_packed_ir(0, 1, 0, 2048, 12), 0);
        assert_eq!(plan_q4_bf16_dense_qsa_931_packed_ir(0, 0, 0, 2049, 12), 0);
        assert_eq!(
            plan_q4_bf16_dense_qsa_931_packed_ir(0, 0, 1025, 1024, 12),
            0
        );
        assert_eq!(plan_q4_bf16_dense_qsa_931_packed_ir(0, 0, 0, 0, 12), 0);
        assert_eq!(plan_q4_bf16_dense_qsa_931_packed_ir(0, 0, 0, 2048, 9), 0);
        assert_eq!(
            plan_q4_bf16_dense_qsa_931_packed_ir(0, 0, u64::MAX, 1, 12),
            0
        );
    }

    #[test]
    fn red_green_1336_qwen4_gpu_core_ssot_boundaries() {
        use super::*;
        use crate::blocks::gdn_qsa_moe::dense_quant::{Q4DenseFmt, Q4DenseQuantProfile};
        use crate::generated_low_ir::{
            q4_bcast_mode_clamp_1336_ir, q4_bounded_kv_phys_cap_valid_1336_ir,
            q4_bounded_kv_should_enable_1336_ir, q4_dense_kernel_fmt_by_id_1336_ir,
            q4_dense_mat_bytes_1336_ir, q4_grid_yz_valid_1336_ir, q4_is_qwen4_35b_dims_1336_ir,
            q4_prefill_chunk_cap_1336_ir, q4_prefill_ctx_fits_1336_ir,
            q4_ragged_plan_counts_valid_1336_ir, q4_ragged_slot_count_valid_1336_ir,
            q4_weights_flist_group_end_1336_ir,
        };

        // 1. RaggedMeta layout non-overlap and 32 KiB bounds (compile-time checked)
        const {
            assert!(
                RAGGED_META_OFF_SLOT + RAGGED_META_MAX_SLOTS * 16 <= RAGGED_META_OFF_SLOT_CHUNKS
            );
            assert!(
                RAGGED_META_OFF_SLOT_CHUNKS + RAGGED_META_MAX_SLOTS * 8 <= RAGGED_META_OFF_HC_PTRS
            );
            assert!(RAGGED_META_OFF_HC_PTRS + RAGGED_META_MAX_SLOTS * 8 <= RAGGED_META_OFF_CHUNK);
            assert!(RAGGED_META_OFF_CHUNK + RAGGED_META_MAX_CHUNKS * 16 <= RAGGED_META_OFF_TILE16);
            assert!(
                RAGGED_META_OFF_TILE16 + RAGGED_META_MAX_TILES16 * 16 <= RAGGED_META_TOTAL_BYTES
            );
        }
        assert!(!q4_ragged_slot_count_valid_1336_ir(0));
        assert!(q4_ragged_slot_count_valid_1336_ir(32));
        assert!(!q4_ragged_slot_count_valid_1336_ir(33));
        assert!(q4_ragged_plan_counts_valid_1336_ir(256, 1024));
        assert!(!q4_ragged_plan_counts_valid_1336_ir(257, 1024));
        assert!(!q4_ragged_plan_counts_valid_1336_ir(256, 1025));

        // 2. Red-Green build_ragged_prefill_plan fault rejections: empty, duplicate slot, overflow
        assert!(build_ragged_prefill_plan(&[]).is_err());
        assert!(build_ragged_prefill_plan(&[(0, 0, 0)]).is_err());
        assert!(build_ragged_prefill_plan(&[(3, 16, 0), (3, 16, 0)]).is_err());
        let too_many_slots: Vec<(usize, usize, usize)> = (0..33).map(|i| (i, 1, 0)).collect();
        assert!(build_ragged_prefill_plan(&too_many_slots).is_err());
        // 16385 tokens in 1 slot -> 257 chunks (> 256) and 1025 tile16 (> 1024)
        assert!(build_ragged_prefill_plan(&[(0, 16_385, 0)]).is_err());
        let ok_plan = build_ragged_prefill_plan(&[(0, 65, 0), (1, 17, 10)]).unwrap();
        assert_eq!(ok_plan.chunk_meta.len(), 3);
        assert_eq!(ok_plan.tile16_meta.len(), 7);

        // 3. Q4DenseFmt closed enum injectivity, invalid format rejection, and byte monotonicity
        let fmts = [
            Q4DenseFmt::Bf16,
            Q4DenseFmt::Q8,
            Q4DenseFmt::Q6,
            Q4DenseFmt::Q4,
            Q4DenseFmt::Fp8,
        ];
        for (i, &a) in fmts.iter().enumerate() {
            for (j, &b) in fmts.iter().enumerate() {
                assert_eq!(a.as_kernel_fmt() == b.as_kernel_fmt(), i == j);
            }
        }
        assert_eq!(
            q4_dense_kernel_fmt_by_id_1336_ir(99),
            crate::generated_spec::Q4_DENSE_KERNEL_FMT_NONE_1336_SSOT
        );
        assert!(Q4DenseFmt::parse("invalid_fmt").is_err());
        let b_q4 = q4_dense_mat_bytes_1336_ir(8192, 2048, Q4DenseFmt::Q4.to_ssot_id());
        let b_q6 = q4_dense_mat_bytes_1336_ir(8192, 2048, Q4DenseFmt::Q6.to_ssot_id());
        let b_q8 = q4_dense_mat_bytes_1336_ir(8192, 2048, Q4DenseFmt::Q8.to_ssot_id());
        let b_fp8 = q4_dense_mat_bytes_1336_ir(8192, 2048, Q4DenseFmt::Fp8.to_ssot_id());
        let b_bf16 = q4_dense_mat_bytes_1336_ir(8192, 2048, Q4DenseFmt::Bf16.to_ssot_id());
        assert!(b_q4 < b_q6 && b_q6 < b_q8 && b_q8 == b_fp8 && b_fp8 < b_bf16);
        assert!(
            Q4DenseQuantProfile::preset_c_max().dense_shared_hc_gb_per_tok()
                < Q4DenseQuantProfile::preset_a_q8().dense_shared_hc_gb_per_tok()
        );

        // 4. Blackwell grid.y > 65535 rejection, prefill chunk cap, GDN WY FP8, bcast & bounded_kv
        assert!(!q4_grid_yz_valid_1336_ir(0));
        assert!(q4_grid_yz_valid_1336_ir(65_535));
        assert!(!q4_grid_yz_valid_1336_ir(65_536));
        let capped = q4_prefill_chunk_cap_1336_ir(18_432, false, 4096, true);
        assert_eq!(capped, 4096);
        assert!(q4_grid_yz_valid_1336_ir(capped * Q4_TOP_K as u64));
        assert!(gdn_wy_fp8_allowed(Some((12, 0)), false, true));
        assert!(!gdn_wy_fp8_allowed(Some((9, 0)), false, true));
        assert!(!gdn_wy_fp8_allowed(Some((12, 0)), true, true));
        assert!(!gdn_wy_fp8_allowed(None, false, true));
        assert!(q4_is_qwen4_35b_dims_1336_ir(2048, 40, 256));
        assert!(!q4_is_qwen4_35b_dims_1336_ir(2048, 40, 128));
        assert!(q4_prefill_ctx_fits_1336_ir(100, 50, 150));
        assert!(!q4_prefill_ctx_fits_1336_ir(u64::MAX, 1, u64::MAX));
        assert_eq!(q4_weights_flist_group_end_1336_ir(30, 40), 40);
        assert_eq!(q4_bcast_mode_clamp_1336_ir(9), 2);
        assert!(q4_bounded_kv_phys_cap_valid_1336_ir(
            2064,
            2064,
            i32::MAX as u64
        ));
        assert!(!q4_bounded_kv_phys_cap_valid_1336_ir(
            2063,
            2064,
            i32::MAX as u64
        ));
        assert!(q4_bounded_kv_should_enable_1336_ir(true, 32_768, 2048));
        assert!(!q4_bounded_kv_should_enable_1336_ir(true, 2048, 2048));
    }
}
