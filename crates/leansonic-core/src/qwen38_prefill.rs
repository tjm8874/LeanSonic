//! Wide prompt processing inspired by Basalt (jesdga95/basalt, MIT) and
//! Strata (Niko1221/Strata, MIT), using LeanSonic's device buffers and routing ABI.
use super::*;

/// Amortize one conversion per weight over at least four 64-row token tiles.
pub(super) const WEIGHT_TILE_MIN_ROWS: usize = 256;
pub(super) const MAX_PROMPT_ROWS: usize = 1024;

pub(crate) fn inline_cuda(source: &str) -> String {
    let extra = format!(
        "{}\n{}",
        include_str!("../../../kernels/qwen38_prefill_sm120.cu"),
        include_str!("../../../kernels/qwen38_qsa_sm120.cu"),
    );
    source.replace(
        "#ifndef __CUDACC_RTC__\n#include \"qwen38_prefill_sm120.cu\"\n#include \"qwen38_qsa_sm120.cu\"\n#endif",
        &extra,
    )
}

pub(super) struct PrefillWorkspace {
    pub(super) rs: DeviceBuf,
    pub(super) rows: usize,
    pub(super) batch: Qwen38BatchBuffers,
    pub(super) host_staging: Option<(PinnedHostBuf, PinnedHostBuf)>,
    pub(super) conv_history: DeviceBuf,
}

impl PrefillWorkspace {
    fn alloc(
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
        stride: usize,
        host: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            rs: DeviceBuf::alloc_uninit(ctx, rows * 4 * 4)?,
            rows,
            batch: Qwen38BatchBuffers::alloc(ctx, stride, rows)?,
            host_staging: if host {
                Some((
                    PinnedHostBuf::alloc_uninit(ctx, rows * Q38_D * 4)?,
                    PinnedHostBuf::alloc_uninit(ctx, rows * 4)?,
                ))
            } else {
                None
            },
            conv_history: DeviceBuf::alloc_uninit(ctx, 3 * Q38_HC_D * 4)?,
        })
    }
}

impl Qwen38GpuEngine {
    pub(super) fn prefill_batch_buffers(&self, wide: bool) -> &Qwen38BatchBuffers {
        if wide {
            &self.wide_prefill.as_ref().unwrap().batch
        } else {
            self.batch_bufs.as_ref().expect("batch buffers initialized")
        }
    }

    pub(super) fn prefill_moe_input(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        input: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<CUdeviceptr, String> {
        if rows <= Q38_MAX_BATCH {
            return Ok(input);
        }
        self.pack_prefill_input(stream, bb, input, rows * cols, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_prefill_input(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        mut input: CUdeviceptr,
        elements: usize,
        mut rs: CUdeviceptr,
        mut gamma: CUdeviceptr,
    ) -> Result<CUdeviceptr, String> {
        let mut packed = bb.d_b_hc_normed.ptr;
        let mut vectors = (elements / 4) as i32;
        let mut args = kargs![input, packed, vectors, rs, gamma];
        self.launch_kern(
            stream,
            self.fns.prefill_pack.unwrap(),
            ((vectors as u32).div_ceil(256), 1),
            256,
            &mut args,
            "q38_prefill_pack_fp16",
        )?;
        Ok(packed)
    }

    // Reuse the MoE down-partials slab between expert launches. The largest
    // projection can span several slabs; output rows retain the full stride.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_packed(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        mut input: CUdeviceptr,
        output: CUdeviceptr,
        shape: (usize, usize, usize),
        silu_quarter: bool,
    ) -> Result<(), String> {
        let (rows, cols, batch) = shape;
        let mut packed = bb.d_b_down_part.ptr;
        let slab_rows = (bb.d_b_down_part.byte_len / (2 * cols)) / 64 * 64;
        if slab_rows == 0 {
            return Err("prefill weight tile exceeds MoE scratch capacity".into());
        }
        let (w, sc, bi) = planes;
        let bits = if sc == 0 {
            16
        } else if bi == 0 {
            8
        } else {
            4
        };
        for start in (0..rows).step_by(slab_rows) {
            let count = slab_rows.min(rows - start);
            let offset = (start * cols) as u64;
            let mut wp = w + offset * bits / 8;
            let mut sp = if sc == 0 { 0 } else { sc + offset / 32 * 2 };
            let mut bp = if bi == 0 { 0 } else { bi + offset / 32 * 2 };
            let mut groups = (count * cols / 32) as i32;
            let mut args = kargs![wp, sp, bp, packed, groups];
            self.launch_kern(
                stream,
                self.fns.prefill_unpack.unwrap(),
                ((groups as u32 * 4).div_ceil(256), 1),
                256,
                &mut args,
                "q38_prefill_unpack_weights",
            )?;
            let (mut yp, mut nt, mut nr, mut nc, mut stride, mut post) = (
                output + (start * 4) as u64,
                batch as i32,
                count as i32,
                cols as i32,
                rows as i32,
                i32::from(silu_quarter),
            );
            let mut args = kargs![input, packed, yp, nt, nr, nc, stride, post];
            self.launch_kern(
                stream,
                self.fns.prefill_gemm.unwrap(),
                ((count as u32).div_ceil(64), (batch as u32).div_ceil(64)),
                128,
                &mut args,
                "q38_prefill_packed_gemm",
            )?;
        }
        Ok(())
    }
    pub(super) fn launch_prefill_dense(
        &self,
        stream: CUstream,
        matrix: &DenseProjection,
        mut input: CUdeviceptr,
        mut output: CUdeviceptr,
        batch: usize,
    ) -> Result<bool, String> {
        if batch >= WEIGHT_TILE_MIN_ROWS {
            let bb = &self.wide_prefill.as_ref().unwrap().batch;
            let (nr, nc) = match matrix {
                DenseProjection::Q4(m) => (m.rows, m.cols),
                DenseProjection::Q8 { rows, cols, .. } => (*rows, *cols),
            };
            let xp = self.pack_prefill_input(stream, bb, input, batch * nc as usize, 0, 0)?;
            self.project_packed(
                stream,
                bb,
                matrix.planes(),
                xp,
                output,
                (nr as usize, nc as usize, batch),
                false,
            )?;
            return Ok(true);
        }
        let mut count = batch as i32;
        match matrix {
            DenseProjection::Q4(m) => {
                let Some(kernel) = self.fns.prefill_q4 else {
                    return Ok(false);
                };
                let (mut w, mut sc, mut bi, mut rows, mut cols) =
                    (m.w.ptr, m.sc.ptr, m.bi.ptr, m.rows, m.cols);
                let mut args = kargs![w, sc, bi, input, output, rows, cols, count];
                self.launch_kern(
                    stream,
                    kernel,
                    ((rows as u32).div_ceil(64), (batch as u32).div_ceil(32)),
                    128,
                    &mut args,
                    "q38_prefill_dense_tc_q4",
                )?;
            }
            DenseProjection::Q8 {
                weights,
                scales,
                rows,
                cols,
                ..
            } => {
                let Some(kernel) = self.fns.prefill_q8 else {
                    return Ok(false);
                };
                let (mut w, mut sc, mut rows, mut cols) = (weights.ptr, scales.ptr, *rows, *cols);
                let mut args = kargs![w, sc, input, output, rows, cols, count];
                self.launch_kern(
                    stream,
                    kernel,
                    ((rows as u32).div_ceil(64), (batch as u32).div_ceil(32)),
                    128,
                    &mut args,
                    "q38_prefill_dense_tc_q8",
                )?;
            }
        }
        Ok(true)
    }

    pub(super) fn prefill_width(&mut self, prompt: usize) -> Result<usize, String> {
        if prompt <= Q38_MAX_BATCH
            || self.fns.wide_plan.is_none()
            || self.fns.wide_conv.is_none()
            || self.fns.prefill_gemm.is_none()
            || self.fns.prefill_unpack.is_none()
            || self.fns.prefill_pack.is_none()
            || self.fns.prefill_up.is_none()
            || self.fns.prefill_down.is_none()
        {
            return Ok(Q38_MAX_BATCH);
        }
        let limit = match std::env::var("Q38_PREFILL_CHUNK") {
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .filter(|n| *n == Q38_MAX_BATCH || (512..=MAX_PROMPT_ROWS).contains(n))
                .ok_or("Q38_PREFILL_CHUNK must be 64 or 512..=1024")?,
            Err(_) => MAX_PROMPT_ROWS,
        };
        let mut rows = limit.min(prompt);
        let stride = self.kv_cap / 4 + 16;
        if let Some(w) = self.wide_prefill.as_ref() {
            if w.rows >= rows && w.batch.mask_stride >= stride {
                return Ok(rows);
            }
        }
        self.ctx.sync_compute()?;
        self.wide_prefill = None;
        while rows > Q38_MAX_BATCH {
            match PrefillWorkspace::alloc(&self.ctx, rows, stride, self.engram_gpu.is_none()) {
                Ok(w) => {
                    self.wide_prefill = Some(w);
                    return Ok(rows);
                }
                Err(e) if e.starts_with("CUDA error 2 in") => {
                    // Mixed placement can leave enough room for a partial wide
                    // chunk even when the requested 512 or 1024 rows do not fit.
                    rows /= 2;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(Q38_MAX_BATCH)
    }
}

#[derive(Clone, Copy)]
pub(super) struct GrKernels {
    norm: CUfunction,
    down: CUfunction,
    up: CUfunction,
    pub(super) write: CUfunction,
}

impl GrKernels {
    pub(super) fn load(ctx: &CudaContextHandle, module: CUmodule) -> Result<Option<Self>, String> {
        let get = |name| optional_module_function(ctx, module, name);
        Ok(
            match (
                get("q38_gr_norm_rs_batch")?,
                get("q38_gr_down_inj_tc")?,
                get("q38_gr_up_mix_tc")?,
                get("q38_gr_write_norm_rs_batch")?,
            ) {
                (Some(norm), Some(down), Some(up), Some(write)) => Some(Self {
                    norm,
                    down,
                    up,
                    write,
                }),
                _ => None,
            },
        )
    }
}
impl Qwen38GpuEngine {
    pub(super) fn launch_prefill_gr(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        bb: &Qwen38BatchBuffers,
        batch: usize,
        refresh: bool,
        k: GrKernels,
    ) -> Result<(), String> {
        let (mut input, mut rs, mut gamma, mut low, mut count) = (
            bb.d_b_hc.ptr,
            self.wide_prefill.as_ref().unwrap().rs.ptr,
            hc.hc_norm.ptr,
            bb.d_b_hc_low.ptr,
            batch as i32,
        );
        if refresh {
            let mut args = kargs![input, rs];
            self.launch_kern(
                stream,
                k.norm,
                (4, batch as u32),
                256,
                &mut args,
                "q38_gr_norm_rs_batch",
            )?;
        }
        let packed_input = if batch >= WEIGHT_TILE_MIN_ROWS {
            Some(self.pack_prefill_input(stream, bb, input, batch * Q38_HC_D, rs, gamma)?)
        } else {
            None
        };
        let project = |mut wp: CUdeviceptr,
                       mut scale: CUdeviceptr,
                       mut bias: CUdeviceptr,
                       mut out: CUdeviceptr,
                       mut rows: i32| {
            if let Some(xp) = packed_input {
                return self.project_packed(
                    stream,
                    bb,
                    (wp, scale, bias),
                    xp,
                    out,
                    (rows as usize, Q38_HC_D, batch),
                    rows == 320,
                );
            }
            let (mut input, mut rs, mut gamma, mut count) = (input, rs, gamma, count);
            let mut args = kargs![wp, scale, bias, input, rs, gamma, out, rows, count];
            self.launch_kern(
                stream,
                k.down,
                ((rows as u32).div_ceil(64), (batch as u32).div_ceil(32)),
                128,
                &mut args,
                "q38_gr_down_inj_tc",
            )
        };
        let (mut wp, mut scale, mut bias) = match &hc.projections {
            HyperProjections::Q4 { down, up, inject } => {
                project(down.w.ptr, down.sc.ptr, down.bi.ptr, low, 320)?;
                if let Some(inj) = inject {
                    project(inj.w.ptr, inj.sc.ptr, inj.bi.ptr, bb.d_b_hc_inj4.ptr, 4)?;
                }
                (up.w.ptr, up.sc.ptr, up.bi.ptr)
            }
            HyperProjections::Q8 {
                down_weights,
                down_scales,
                up_weights,
                up_scales,
                rows,
                ..
            } => {
                project(down_weights.ptr, down_scales.ptr, 0, low, 320)?;
                if *rows > 320 {
                    project(
                        down_weights.ptr + (320 * Q38_HC_D) as u64,
                        down_scales.ptr + (320 * Q38_HC_D / 32 * 2) as u64,
                        0,
                        bb.d_b_hc_inj4.ptr,
                        4,
                    )?;
                }
                (up_weights.ptr, up_scales.ptr, 0)
            }
        };
        let mut out = bb.d_b_mixed.ptr;
        let mut args = kargs![wp, scale, bias, low, input, rs, gamma, out, count];
        self.launch_kern(
            stream,
            k.up,
            ((Q38_D as u32) / 8, (batch as u32).div_ceil(16)),
            128,
            &mut args,
            "q38_gr_up_mix_tc",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device and LEANSONIC_Q38_MODEL"]
    fn serial_and_wide_prompt_logits() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|e| e.to_string())?;
        let mut engine = Qwen38GpuEngine::load_from_dir_for_spec(dir, 8192, true, false)?;
        let tokens: Vec<_> = (0..512).map(|i| (i * 7 + 100) % 50000).collect();
        engine.reset()?;
        for token in &tokens[..tokens.len() - 1] {
            engine.forward_token_internal(*token, false)?;
            engine.ctx.sync_compute()?;
        }
        let expected = engine.forward_greedy_token(*tokens.last().unwrap())?;
        let reference = engine.read_last_logits()?;
        engine.reset()?;
        let (actual, _) = engine.prefill_tokens(&tokens)?;
        assert!(
            engine.wide_prefill.is_some(),
            "wide prefill was not exercised"
        );
        let logits = engine.read_last_logits()?;
        assert_eq!(reference.len(), logits.len());
        assert!(logits.iter().chain(&reference).all(|v| v.is_finite()));
        let logsum = |row: &[f32]| {
            let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            max + row
                .iter()
                .map(|&v| (f64::from(v) - max).exp())
                .sum::<f64>()
                .ln()
        };
        let (zref, zwide) = (logsum(&reference), logsum(&logits));
        let kl: f64 = reference
            .iter()
            .zip(&logits)
            .map(|(&a, &b)| {
                let logp = f64::from(a) - zref;
                logp.exp() * (logp - (f64::from(b) - zwide))
            })
            .sum();
        let max_abs = reference
            .iter()
            .zip(&logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!("serial_id={expected} wide_id={actual} max_abs={max_abs} kl_serial_wide={kl:.8}");
        assert_eq!(actual, expected);
        let position = engine.current_pos();
        engine.ensure_kv_capacity(8192)?;
        assert!(engine.wide_prefill.is_none());
        assert_eq!(engine.current_pos(), position);
        assert_eq!(engine.read_last_logits()?, logits);
        Ok(())
    }
}
