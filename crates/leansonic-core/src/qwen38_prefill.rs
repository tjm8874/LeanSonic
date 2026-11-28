//! Wide prompt processing inspired by Basalt (jesdga95/basalt, MIT) and
//! Strata (Niko1221/Strata, MIT), using LeanSonic's device buffers and routing ABI.
use super::*;

pub(crate) fn inline_cuda(source: &str) -> String {
    source.replace(
        "#ifndef __CUDACC_RTC__\n#include \"qwen38_prefill_sm120.cu\"\n#endif",
        include_str!("../../../kernels/qwen38_prefill_sm120.cu"),
    )
}

pub(super) struct PrefillWorkspace {
    pub(super) rs: DeviceBuf,
    pub(super) rows: usize,
    pub(super) batch: Qwen38BatchBuffers,
    pub(super) embeddings: PinnedHostBuf,
    pub(super) tokens: PinnedHostBuf,
    pub(super) conv_history: DeviceBuf,
}

impl PrefillWorkspace {
    fn alloc(ctx: &Arc<CudaContextHandle>, rows: usize, stride: usize) -> Result<Self, String> {
        Ok(Self {
            rs: DeviceBuf::alloc_uninit(ctx, rows * 4 * 4)?,
            rows,
            batch: Qwen38BatchBuffers::alloc(ctx, stride, rows)?,
            embeddings: PinnedHostBuf::alloc_uninit(ctx, rows * Q38_D * 4)?,
            tokens: PinnedHostBuf::alloc_uninit(ctx, rows * 4)?,
            conv_history: DeviceBuf::alloc_uninit(ctx, 3 * Q38_HC_D * 4)?,
        })
    }
}

impl Qwen38GpuEngine {
    pub(super) fn prefill_moe_input(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        mut input: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<CUdeviceptr, String> {
        if rows <= Q38_MAX_BATCH {
            return Ok(input);
        }
        let mut packed = bb.d_b_hc_normed.ptr;
        let mut vectors = (rows * cols / 4) as i32;
        let mut args = kargs![input, packed, vectors];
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

    pub(super) fn launch_prefill_dense(
        &self,
        stream: CUstream,
        matrix: &DenseProjection,
        mut input: CUdeviceptr,
        mut output: CUdeviceptr,
        batch: usize,
    ) -> Result<bool, String> {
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
                .filter(|n| *n == Q38_MAX_BATCH || (512..=1024).contains(n))
                .ok_or("Q38_PREFILL_CHUNK must be 64 or 512..=1024")?,
            Err(_) => 1024,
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
            match PrefillWorkspace::alloc(&self.ctx, rows, stride) {
                Ok(w) => {
                    self.wide_prefill = Some(w);
                    return Ok(rows);
                }
                Err(e) if e.starts_with("CUDA error 2 in") => {
                    if rows <= 512 {
                        break;
                    }
                    rows = 512;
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
        let project = |mut wp: CUdeviceptr,
                       mut scale: CUdeviceptr,
                       mut bias: CUdeviceptr,
                       mut out: CUdeviceptr,
                       mut rows: i32| {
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
