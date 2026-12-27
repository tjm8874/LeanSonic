//! Wide prompt processing inspired by Basalt (jesdga95/basalt, MIT),
//! Strata (Niko1221/Strata, MIT), and TensorFold (ashhart/TensorFold, MIT — PR #5602 by @shantanugoel),
//! using LeanSonic's device buffers and routing ABI.
use super::*;

/// Amortize FP16 weight unpacking across `>= 32`-row wide prompt chunks (`#314`).
pub(super) const WEIGHT_TILE_MIN_ROWS: usize = crate::generated_spec::Q38_WEIGHT_TILE_MIN_ROWS_SSOT;
/// Group-64 symmetric `INT8` dense projections run at `>= 256` rows to preserve exact KLD.
pub(super) const I8_TILE_MIN_ROWS: usize = crate::generated_spec::Q38_I8_TILE_MIN_ROWS_SSOT;
pub(super) const MAX_PROMPT_ROWS: usize = crate::generated_spec::Q38_MAX_PROMPT_ROWS_SSOT;

#[inline]
pub(super) fn wide_min_rows(has_spilled: bool) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        std::env::var("LEANSONIC_Q38_WIDE_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.max(16))
    });
    ov.unwrap_or(if has_spilled { Q38_MAX_BATCH + 1 } else { 32 })
}

pub(crate) fn inline_cuda(source: &str) -> String {
    let hdr = include_str!("../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once", "")
        .replace("#include <stdint.h>", "");
    let extra = format!(
        "{}\n{}\n{}\n{}",
        include_str!("../../../kernels/qwen38_prefill_sm120.cu"),
        include_str!("../../../kernels/qwen38_qsa_sm120.cu"),
        include_str!("../../../kernels/qwen38_gdn_wy_sm120.cu"),
        include_str!("../../../kernels/qwen38_loop_sm120.cu"),
    );
    let with_hdr = if source.contains("namespace leansonic::verified")
        || source.contains("#include \"include/leansonic_verified.cuh\"")
    {
        source.to_string()
    } else {
        source.replace(
            "namespace leansonic::qwen38 {",
            &format!("{hdr}\nnamespace leansonic::qwen38 {{"),
        )
    };
    let combined = with_hdr.replace(
        "#ifndef __CUDACC_RTC__\n#include \"qwen38_prefill_sm120.cu\"\n#include \"qwen38_qsa_sm120.cu\"\n#include \"qwen38_gdn_wy_sm120.cu\"\n#include \"qwen38_loop_sm120.cu\"\n#endif",
        &extra,
    );
    crate::common_cuda::inline_common_cuda(&combined)
}

pub(super) struct PrefillWorkspace {
    pub(super) rs: DeviceBuf,
    pub(super) rows: usize,
    pub(super) batch: Qwen38BatchBuffers,
    pub(super) host_staging: Option<(PinnedHostBuf, PinnedHostBuf)>,
    pub(super) conv_history: DeviceBuf,
    pub(super) ple_history: DeviceBuf,
    pub(super) sub_pos: DeviceBuf,
}

impl PrefillWorkspace {
    fn alloc(
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
        stride: usize,
        host: bool,
        has_spilled: bool,
    ) -> Result<Self, String> {
        let tiers = [
            (4096usize, 2048usize),
            (2048, 2048),
            (2048, 1024),
            (1024, 1024),
            (1024, 512),
            (1024, 256),
            (768, 512),
            (512, 512),
            (512, 256),
            (256, 256),
            (128, 128),
            (64, 64),
            (32, 32),
        ];
        let mut last_err = String::from("CUDA error 2 in alloc_wide");
        let mut batch_opt = None;
        let mut prev = (0usize, 0usize);
        for (g, s) in tiers {
            let pair = (g.min(rows), s.min(rows));
            if pair == prev {
                continue;
            }
            prev = pair;
            match Qwen38BatchBuffers::alloc_wide(
                ctx,
                stride,
                rows,
                pair.0,
                pair.1,
                host,
                has_spilled,
            ) {
                Ok(bb) => {
                    batch_opt = Some(bb);
                    break;
                }
                Err(e) if e.starts_with("CUDA error 2 in") => {
                    last_err = e;
                }
                Err(e) => return Err(e),
            }
        }
        let batch = match batch_opt {
            Some(bb) => bb,
            None => return Err(last_err),
        };
        Ok(Self {
            rs: DeviceBuf::alloc_uninit(ctx, rows * 4 * 4)?,
            rows,
            batch,
            host_staging: if host {
                Some((
                    PinnedHostBuf::alloc_uninit(ctx, rows * Q38_D * 4)?,
                    PinnedHostBuf::alloc_uninit(ctx, rows * 4)?,
                ))
            } else {
                None
            },
            conv_history: DeviceBuf::alloc_uninit(ctx, 3 * Q38_HC_D * 4)?,
            ple_history: DeviceBuf::alloc_uninit(ctx, 9 * Q38_HC_D * 4)?,
            sub_pos: DeviceBuf::alloc_uninit(ctx, 4)?,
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
        if !bb.alias_wide {
            return Ok(input);
        }
        self.pack_prefill_input(stream, bb, input, rows * cols, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_prefill_input_to(
        &self,
        stream: CUstream,
        mut input: CUdeviceptr,
        mut packed: CUdeviceptr,
        elements: usize,
        mut rs: CUdeviceptr,
        mut gamma: CUdeviceptr,
    ) -> Result<CUdeviceptr, String> {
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_prefill_input(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        input: CUdeviceptr,
        elements: usize,
        rs: CUdeviceptr,
        gamma: CUdeviceptr,
    ) -> Result<CUdeviceptr, String> {
        self.pack_prefill_input_to(
            stream,
            input,
            bb.pack_input_dst_ptr(input),
            elements,
            rs,
            gamma,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpack_weight_slice(
        &self,
        stream: CUstream,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        mut packed_dst: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let (mut wp, mut sp, mut bp) = planes;
        let mut groups = (rows * cols / 32) as i32;
        let mut args = kargs![wp, sp, bp, packed_dst, groups];
        self.launch_kern(
            stream,
            self.fns.prefill_unpack.unwrap(),
            ((groups as u32 * 4).div_ceil(256), 1),
            256,
            &mut args,
            "q38_prefill_unpack_weights",
        )
    }

    #[inline]
    pub(super) fn use_mxfp8_dense_prefill() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| !std::env::var("LEANSONIC_MXFP8_PREFILL").is_ok_and(|v| v == "0"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn quant_prefill_i8_to(
        &self,
        stream: CUstream,
        mut x_f32: CUdeviceptr,
        mut x_f16: CUdeviceptr,
        tokens: usize,
        cols: usize,
        sc_stride: usize,
        dst_base: CUdeviceptr,
    ) -> Result<(CUdeviceptr, CUdeviceptr, i32), String> {
        if sc_stride < tokens {
            return Err(format!(
                "quant_prefill_i8_to requires sc_stride ({sc_stride}) >= tokens ({tokens})"
            ));
        }
        let gk = self
            .fns
            .gdn_wy
            .as_ref()
            .ok_or("INT8/MXFP8 prefill requires gdn_wy")?;
        let elements = tokens * cols;
        let k_groups64 = cols / 64;
        let groups64 = tokens * k_groups64;
        let mut g_i32 = groups64 as i32;
        let mut kg_i32 = k_groups64 as i32;
        let mut sc_st_i32 = sc_stride as i32;
        let mut out_i8 = dst_base;
        let mut out_sc = dst_base + ((elements + 255) & !255) as u64;
        let mut args = kargs![x_f32, x_f16, g_i32, kg_i32, sc_st_i32, out_i8, out_sc];
        let use_fp8 = Self::use_mxfp8_dense_prefill();
        self.launch_kern(
            stream,
            if use_fp8 {
                gk.prefill_quant_e4m3
            } else {
                gk.prefill_quant_i8
            },
            ((groups64 as u32).div_ceil(16), 1),
            256,
            &mut args,
            if use_fp8 {
                "q38_prefill_quant_e4m3"
            } else {
                "q38_prefill_quant_i8"
            },
        )?;
        Ok((out_i8, out_sc, sc_st_i32))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_packed_i8_strided(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        (mut x_i8, mut x_sc, mut x_sc_st): (CUdeviceptr, CUdeviceptr, i32),
        output: CUdeviceptr,
        shape: (usize, usize, usize),
        out_row_stride: usize,
    ) -> Result<(), String> {
        let gk = self
            .fns
            .gdn_wy
            .as_ref()
            .ok_or("INT8 prefill requires gdn_wy")?;
        let (rows, cols, batch) = shape;
        let (packed_base, weight_cap_bytes) = bb.weight_tile_region(batch);
        let k_groups64 = cols / 64;
        let bytes_per_row = cols + k_groups64 * 4;
        let max_slab = weight_cap_bytes.saturating_sub(4096) / bytes_per_row;
        let slab_rows = if max_slab >= rows {
            rows
        } else if max_slab >= 128 {
            (max_slab / 128) * 128
        } else {
            (max_slab / 64) * 64
        };
        if slab_rows == 0 {
            return Err("INT8 prefill weight tile exceeds scratch capacity".into());
        }
        let (w, sc, bi) = planes;
        let bits: u64 = if bi == 0 { 8 } else { 4 };
        for start in (0..rows).step_by(slab_rows) {
            let count = slab_rows.min(rows - start);
            let offset = (start * cols) as u64;
            let mut wp = w + offset * bits / 8;
            let mut sp = sc + offset / 32 * 2;
            let mut bp = if bi == 0 { 0 } else { bi + offset / 32 * 2 };
            let groups64 = count * k_groups64;
            let mut grp_i32 = groups64 as i32;
            let mut kg_i32 = k_groups64 as i32;
            let mut w_sc_st = ((count + 3) & !3) as i32;
            let mut w_i8 = packed_base;
            let mut w_sc = packed_base + ((count * cols + 255) & !255) as u64;
            let mut u_args = kargs![wp, sp, bp, grp_i32, kg_i32, w_sc_st, w_i8, w_sc];
            let use_fp8 = Self::use_mxfp8_dense_prefill();
            self.launch_kern(
                stream,
                if use_fp8 {
                    gk.prefill_unpack_w_e4m3
                } else {
                    gk.prefill_unpack_w_i8
                },
                ((groups64 as u32).div_ceil(16), 1),
                256,
                &mut u_args,
                if use_fp8 {
                    "q38_prefill_unpack_w_e4m3"
                } else {
                    "q38_prefill_unpack_w_i8"
                },
            )?;

            let (mut yp, mut zero_inj, mut nt, mut nr, mut nc, mut stride, mut post) = (
                output + (start * 4) as u64,
                0u64,
                batch as i32,
                count as i32,
                cols as i32,
                out_row_stride as i32,
                0i32,
            );
            let tiles128 = (count as u32).div_ceil(128) * (batch as u32).div_ceil(128);
            // Issue #598 Track 2: Qwen3.8 H=2560 (20 N-tiles) suffers SM wave quantization on
            // 110-SM Blackwell under 128x128 (1 CTA/SM) when tiles128 < 96 (e.g. M=96/128/256/512);
            // prefer 2-CTA/SM 64x128 Wide GEMM until tiles128 >= 96!
            let min_tiles128 = if count == 2560 { 96 } else { 64 };
            let mut g_args = kargs![
                x_i8, x_sc, w_i8, w_sc, yp, zero_inj, nt, nr, nc, stride, post, x_sc_st, w_sc_st
            ];
            if batch >= 128 && tiles128 >= min_tiles128 {
                self.launch_kern_smem(
                    stream,
                    if use_fp8 {
                        gk.prefill_mxfp8_gemm128
                    } else {
                        gk.prefill_i8_gemm128
                    },
                    ((count as u32).div_ceil(128), (batch as u32).div_ceil(128)),
                    512,
                    52_224,
                    &mut g_args,
                    if use_fp8 {
                        "q38_prefill_mxfp8_gemm_128"
                    } else {
                        "q38_prefill_i8_gemm_128"
                    },
                )?;
            } else {
                self.launch_kern(
                    stream,
                    if use_fp8 {
                        gk.prefill_mxfp8_gemm64x128
                    } else {
                        gk.prefill_i8_gemm64x128
                    },
                    ((count as u32).div_ceil(128), (batch as u32).div_ceil(64)),
                    256,
                    &mut g_args,
                    if use_fp8 {
                        "q38_prefill_mxfp8_gemm_64x128"
                    } else {
                        "q38_prefill_i8_gemm_64x128"
                    },
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_packed_i8(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        x_i8_triple: (CUdeviceptr, CUdeviceptr, i32),
        output: CUdeviceptr,
        shape: (usize, usize, usize),
    ) -> Result<(), String> {
        self.project_packed_i8_strided(stream, bb, planes, x_i8_triple, output, shape, shape.0)
    }

    /// Runs a dense Q4 projection `[rows, cols] × [batch, cols]^T -> [batch, rows]` using the
    /// wide Tensor Core MXFP8/INT8 prefill path when `wide_prefill` is resident and `batch >= 32`.
    /// Reuses the bottom of `wide_prefill`'s scratch arena (`work_base_ptr()`) for quantized `x`
    /// and the top (`weight_tile_region()`) for unpacked weights — zero extra VRAM allocation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_project_f32_wide(
        &self,
        stream: CUstream,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        x_f32: CUdeviceptr,
        y_f32: CUdeviceptr,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<bool, String> {
        let Some(wp) = self.wide_prefill.as_ref() else {
            return Ok(false);
        };
        if self.fns.gdn_wy.is_none()
            || batch < 32
            || batch > wp.rows
            || !cols.is_multiple_of(64)
            || !rows.is_multiple_of(64)
        {
            return Ok(false);
        }
        let bb = &wp.batch;
        if !bb.alias_wide {
            return Ok(false);
        }
        let k_groups64 = cols / 64;
        let x_sc_stride = (batch + 3) & !3;
        let x_bytes = ((batch * cols + 255) & !255) + x_sc_stride * k_groups64 * 4 + 256;
        let dst_base = bb.work_base_ptr();
        let (wt_ptr, _) = bb.weight_tile_region(batch);
        if dst_base + (x_bytes as u64) > wt_ptr {
            return Ok(false);
        }
        let x_i8_triple =
            self.quant_prefill_i8_to(stream, x_f32, 0, batch, cols, x_sc_stride, dst_base)?;
        self.project_packed_i8(stream, bb, planes, x_i8_triple, y_f32, (rows, cols, batch))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_mtp_hc_wide(
        &self,
        stream: CUstream,
        down_planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        up_planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        normed_f32: CUdeviceptr,
        low_f32: CUdeviceptr,
        mixed_f32: CUdeviceptr,
        batch: usize,
    ) -> Result<bool, String> {
        let Some(wp) = self.wide_prefill.as_ref() else {
            return Ok(false);
        };
        let Some(gk) = self.fns.gdn_wy else {
            return Ok(false);
        };
        let bb = &wp.batch;
        if !bb.alias_wide || !bb.has_packed_mixed() || batch < 32 || batch > wp.rows {
            return Ok(false);
        }
        let k_groups64 = Q38_HC_D / 64;
        let x_sc_stride = (batch + 3) & !3;
        let x_bytes = ((batch * Q38_HC_D + 255) & !255) + x_sc_stride * k_groups64 * 4 + 256;
        let normed_fp16_bytes = (batch * Q38_HC_D * 2 + 255) & !255;
        let dst_base = bb.work_base_ptr();
        let (wt_ptr, wt_cap) = bb.weight_tile_region(batch);
        let w_down_bytes = Q38_HC_LOW * Q38_HC_D + Q38_HC_LOW * k_groups64 * 4 + 256;
        let w_up_bytes = Q38_HC_D * Q38_HC_LOW * 2;
        if dst_base + (x_bytes.max(normed_fp16_bytes) as u64) > wt_ptr
            || wt_cap < w_down_bytes.max(w_up_bytes)
        {
            return Ok(false);
        }
        let use_mxfp8 = Self::use_mxfp8_dense_prefill();
        let (mut x_q, mut x_sc, mut x_sc_st) = self.quant_prefill_i8_to(
            stream,
            normed_f32,
            0,
            batch,
            Q38_HC_D,
            x_sc_stride,
            dst_base,
        )?;
        let mut wi = wt_ptr;
        let mut ws = wt_ptr + ((Q38_HC_LOW * Q38_HC_D + 255) & !255) as u64;
        let (mut dw, mut dsc, mut dbi) = down_planes;
        let mut g64_all = (Q38_HC_LOW * k_groups64) as i32;
        let mut kg_hc = k_groups64 as i32;
        let mut w_sc_st = Q38_HC_LOW as i32;
        let mut u_args = kargs![dw, dsc, dbi, g64_all, kg_hc, w_sc_st, wi, ws];
        self.launch_kern(
            stream,
            if use_mxfp8 {
                gk.prefill_unpack_w_e4m3
            } else {
                gk.prefill_unpack_w_i8
            },
            ((g64_all as u32).div_ceil(16), 1),
            256,
            &mut u_args,
            "q38_mtp_hc_unpack_down",
        )?;
        let (mut low_out, mut inj_out) = (low_f32, 0u64);
        let (mut count, mut nr, mut nc, mut stride, mut post) = (
            batch as i32,
            Q38_HC_LOW as i32,
            Q38_HC_D as i32,
            Q38_HC_LOW as i32,
            1i32,
        );
        let mut g_args = kargs![
            x_q, x_sc, wi, ws, low_out, inj_out, count, nr, nc, stride, post, x_sc_st, w_sc_st
        ];
        self.launch_kern(
            stream,
            if use_mxfp8 {
                gk.prefill_mxfp8_gemm64x128
            } else {
                gk.prefill_i8_gemm64x128
            },
            (3, (batch as u32).div_ceil(64)),
            256,
            &mut g_args,
            "q38_mtp_hc_down_wide",
        )?;

        let mut normed_fp16 = dst_base;
        self.pack_prefill_input_to(stream, normed_f32, normed_fp16, batch * Q38_HC_D, 0, 0)?;
        let mut low_fp16 = bb.gr_low_fp16_ptr(batch);
        self.pack_prefill_input_to(stream, low_f32, low_fp16, batch * Q38_HC_LOW, 0, 0)?;
        let mut up_fp16 = wt_ptr;
        self.unpack_weight_slice(stream, up_planes, up_fp16, Q38_HC_D, Q38_HC_LOW)?;
        let (mut out_f32, mut out_fp16) = (mixed_f32, bb.packed_mixed_ptr(batch));
        let (mut mi8, mut msc, mut msc_st) = (0u64, 0u64, 0i32);
        let mut up_args = kargs![
            low_fp16,
            up_fp16,
            normed_fp16,
            out_f32,
            out_fp16,
            mi8,
            msc,
            msc_st,
            count
        ];
        self.launch_kern(
            stream,
            gk.gr_up_packed64,
            (20, (batch as u32).div_ceil(64)),
            256,
            &mut up_args,
            "q38_mtp_hc_up_wide",
        )?;
        Ok(true)
    }

    // Reuse the top of the wide scratch arena for unpacked FP16 weight tiles;
    // output rows retain the full stride.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_packed(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        input: CUdeviceptr,
        output: CUdeviceptr,
        shape: (usize, usize, usize),
        silu_quarter: bool,
    ) -> Result<(), String> {
        self.project_packed_strided(
            stream,
            bb,
            planes,
            input,
            output,
            shape,
            shape.0,
            silu_quarter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_packed_strided(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        planes: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        mut input: CUdeviceptr,
        output: CUdeviceptr,
        shape: (usize, usize, usize),
        out_row_stride: usize,
        silu_quarter: bool,
    ) -> Result<(), String> {
        let (rows, cols, batch) = shape;
        let (mut packed, weight_cap_bytes) = bb.weight_tile_region(batch);
        let max_slab = weight_cap_bytes / (2 * cols);
        let slab_rows = if max_slab >= 128 {
            max_slab / 128 * 128
        } else {
            max_slab / 64 * 64
        };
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
            let wp = w + offset * bits / 8;
            let sp = if sc == 0 { 0 } else { sc + offset / 32 * 2 };
            let bp = if bi == 0 { 0 } else { bi + offset / 32 * 2 };
            self.unpack_weight_slice(stream, (wp, sp, bp), packed, count, cols)?;

            let (mut yp, mut zero_inj, mut nt, mut nr, mut nc, mut stride, mut post) = (
                output + (start * 4) as u64,
                0u64,
                batch as i32,
                count as i32,
                cols as i32,
                out_row_stride as i32,
                i32::from(silu_quarter),
            );
            if let Some(gk) = self.fns.gdn_wy.as_ref() {
                let tiles128 = (count as u32).div_ceil(128) * (batch as u32).div_ceil(128);
                let mut args = kargs![input, packed, yp, zero_inj, nt, nr, nc, stride, post];
                if batch >= 128 && tiles128 >= 64 {
                    self.launch_kern_smem(
                        stream,
                        gk.prefill_gemm128,
                        ((count as u32).div_ceil(128), (batch as u32).div_ceil(128)),
                        512,
                        49_152,
                        &mut args,
                        "q38_prefill_packed_gemm_128",
                    )?;
                } else {
                    self.launch_kern(
                        stream,
                        gk.prefill_gemm64x128,
                        ((count as u32).div_ceil(128), (batch as u32).div_ceil(64)),
                        256,
                        &mut args,
                        "q38_prefill_packed_gemm_64x128",
                    )?;
                }
            } else {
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
        if crate::generated_low_ir::q38_prefill_gemm_variant_ir(
            batch as u64,
            I8_TILE_MIN_ROWS as u64,
            WEIGHT_TILE_MIN_ROWS as u64,
        ) >= 1
        {
            let bb = &self.wide_prefill.as_ref().unwrap().batch;
            let (nr, nc) = match matrix {
                DenseProjection::Q4(m) => (m.rows, m.cols),
                DenseProjection::Q8 { rows, cols, .. } => (*rows, *cols),
            };
            let xp = if bb.has_packed_mixed() && input == bb.mixed_ptr(batch) {
                bb.packed_mixed_ptr(batch)
            } else {
                self.pack_prefill_input(stream, bb, input, batch * nc as usize, 0, 0)?
            };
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
        let min_wide = wide_min_rows(self.mixed_expert_layers > 0 || self.pinned_expert_layers > 0);
        if prompt < min_wide
            || self.fns.gr_prefill.is_none()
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
        let limit = match self.hot_env.prefill_chunk_raw.as_deref() {
            Some(value) => value
                .parse::<usize>()
                .ok()
                .filter(|n| *n == Q38_MAX_BATCH || (32..=MAX_PROMPT_ROWS).contains(n))
                .ok_or("Q38_PREFILL_CHUNK must be 64 or 32..=16384")?,
            None => {
                if self.flist_fns.is_some() {
                    let (free_now, _) = self.ctx.mem_info()?;
                    let existing_wide = if self.wide_prefill.is_some() {
                        1usize << 30
                    } else {
                        0
                    };
                    let avail = free_now.saturating_add(existing_wide);
                    if avail >= (14usize << 30) {
                        16384
                    } else if avail >= (6usize << 30) {
                        8192
                    } else {
                        4096
                    }
                } else {
                    4096
                }
            }
        };
        // Looped Adapter Pass-1/Coda LoRAs read FP32 `bb.mixed_ptr`, which aliases the
        // `I8_TILE_MIN_ROWS` (`256`) INT8 staging buffer; cap wide chunks to `240` rows when looping.
        let limit = if self.loop_active() {
            limit.min(I8_TILE_MIN_ROWS - 16)
        } else {
            limit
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
        let (free_vram, _) = self.ctx.mem_info()?;
        if free_vram < (520 << 20) && self.prefill_graph.is_some() {
            self.prefill_graph = None;
        }
        let has_spilled = self.mixed_expert_layers > 0 || self.pinned_expert_layers > 0;
        while rows >= min_wide {
            match PrefillWorkspace::alloc(
                &self.ctx,
                rows,
                stride,
                self.engram_gpu.is_none(),
                has_spilled,
            ) {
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
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_prefill_gr(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        bb: &Qwen38BatchBuffers,
        batch: usize,
        refresh: bool,
        prepacked_hc: bool,
        need_f32: bool,
        need_i8: bool,
        k: GrKernels,
    ) -> Result<(), String> {
        let (mut input, mut rs, mut gamma, mut low, mut count) = (
            bb.d_b_hc.ptr,
            self.wide_prefill.as_ref().unwrap().rs.ptr,
            hc.hc_norm.ptr,
            bb.hc_low_ptr(),
            batch as i32,
        );
        let use_hc_i8 =
            bb.has_packed_mixed() && batch >= I8_TILE_MIN_ROWS && !self.hot_env.no_hc_i8;
        let mut hc_i8_ready = false;
        let packed_input = if refresh && batch >= WEIGHT_TILE_MIN_ROWS {
            if let Some(gk) = self.fns.gdn_wy.as_ref() {
                let mut pk = bb.pack_input_dst_ptr(input);
                let (mut pi8, mut psc, mut psc_st) = if use_hc_i8 {
                    hc_i8_ready = true;
                    bb.gr_hc_i8_ptrs()
                } else {
                    (0, 0, 0)
                };
                let mut args = kargs![input, rs, gamma, pk, pi8, psc, psc_st];
                self.launch_kern(
                    stream,
                    gk.gr_norm_pack,
                    (4, batch as u32),
                    320,
                    &mut args,
                    "q38_gr_norm_pack_batch",
                )?;
                Some(pk)
            } else {
                let mut args = kargs![input, rs];
                self.launch_kern(
                    stream,
                    k.norm,
                    (4, batch as u32),
                    256,
                    &mut args,
                    "q38_gr_norm_rs_batch",
                )?;
                Some(self.pack_prefill_input(stream, bb, input, batch * Q38_HC_D, rs, gamma)?)
            }
        } else {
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
            if prepacked_hc && batch >= WEIGHT_TILE_MIN_ROWS {
                hc_i8_ready = use_hc_i8;
                Some(bb.pack_input_dst_ptr(input))
            } else if batch >= WEIGHT_TILE_MIN_ROWS {
                Some(self.pack_prefill_input(stream, bb, input, batch * Q38_HC_D, rs, gamma)?)
            } else {
                None
            }
        };
        if let (Some(mut xp), Some(gk)) = (packed_input, self.fns.gdn_wy.as_ref()) {
            let (mut packed_w, weight_cap_bytes) = bb.gr_weight_tile_region();
            let up_planes = match &hc.projections {
                HyperProjections::Q4 { down, up, inject } => {
                    let total_rows = if inject.is_some() { 324usize } else { 320usize };
                    let w_sc_stride = (total_rows + 3) & !3;
                    let i8_need =
                        ((total_rows * Q38_HC_D + 255) & !255) + w_sc_stride * (Q38_HC_D / 64) * 4;
                    if use_hc_i8 && weight_cap_bytes >= i8_need {
                        let (mut x_i8, mut x_sc, mut x_sc_st) = if hc_i8_ready {
                            bb.gr_hc_i8_ptrs()
                        } else {
                            self.quant_prefill_i8_to(
                                stream,
                                0,
                                xp,
                                batch,
                                Q38_HC_D,
                                (batch + 3) & !3,
                                bb.gr_hc_i8_base_ptr(),
                            )?
                        };
                        let w_i8_base = packed_w;
                        let w_sc_base = packed_w + ((total_rows * Q38_HC_D + 255) & !255) as u64;
                        let mut kg_hc = (Q38_HC_D / 64) as i32;
                        let mut w_sc_st = w_sc_stride as i32;
                        let g64_down = (320 * (Q38_HC_D / 64)) as i32;
                        let (mut dw, mut dsc, mut dbi, mut gd, mut wi0, mut ws0) = (
                            down.w.ptr,
                            down.sc.ptr,
                            down.bi.ptr,
                            g64_down,
                            w_i8_base,
                            w_sc_base,
                        );
                        let mut u0 = kargs![dw, dsc, dbi, gd, kg_hc, w_sc_st, wi0, ws0];
                        self.launch_kern(
                            stream,
                            gk.prefill_unpack_w_i8,
                            ((g64_down as u32).div_ceil(16), 1),
                            256,
                            &mut u0,
                            "q38_prefill_unpack_w_i8",
                        )?;
                        if let Some(inj) = inject {
                            let g64_inj = (4 * (Q38_HC_D / 64)) as i32;
                            let (mut iw, mut isc, mut ibi, mut gi, mut wi1, mut ws1) = (
                                inj.w.ptr,
                                inj.sc.ptr,
                                inj.bi.ptr,
                                g64_inj,
                                w_i8_base + (320 * Q38_HC_D) as u64,
                                w_sc_base + (320 * 4) as u64,
                            );
                            let mut u1 = kargs![iw, isc, ibi, gi, kg_hc, w_sc_st, wi1, ws1];
                            self.launch_kern(
                                stream,
                                gk.prefill_unpack_w_i8,
                                ((g64_inj as u32).div_ceil(16), 1),
                                256,
                                &mut u1,
                                "q38_prefill_unpack_w_i8",
                            )?;
                        }
                        let mut inj_out = if inject.is_some() {
                            bb.d_b_hc_inj4.ptr
                        } else {
                            0u64
                        };
                        let (mut nr, mut nc, mut stride, mut post) =
                            (total_rows as i32, Q38_HC_D as i32, 320i32, 1i32);
                        let (mut wi_all, mut ws_all) = (w_i8_base, w_sc_base);
                        let mut g_args = kargs![
                            x_i8, x_sc, wi_all, ws_all, low, inj_out, count, nr, nc, stride, post,
                            x_sc_st, w_sc_st
                        ];
                        let plan =
                            plan_prefill_i8_gemm_verified(total_rows as u64, batch as u64, 2560)?;
                        match plan.kernel_id {
                            PREFILL_I8_GEMM_KERNEL_128 => self.launch_kern_smem(
                                stream,
                                gk.prefill_i8_gemm128,
                                (plan.grid_x, plan.grid_y),
                                plan.block_x,
                                plan.dynamic_smem_bytes,
                                &mut g_args,
                                "q38_prefill_i8_gemm_128",
                            )?,
                            PREFILL_I8_GEMM_KERNEL_64X128 => self.launch_kern(
                                stream,
                                gk.prefill_i8_gemm64x128,
                                (plan.grid_x, plan.grid_y),
                                plan.block_x,
                                &mut g_args,
                                "q38_prefill_i8_gemm_64x128",
                            )?,
                            other => {
                                return Err(format!(
                                    "Lean LowRustIR returned unknown Prefill INT8 kernel_id={other}"
                                ))
                            }
                        }
                    } else if weight_cap_bytes >= total_rows * Q38_HC_D * 2 {
                        self.unpack_weight_slice(
                            stream,
                            (down.w.ptr, down.sc.ptr, down.bi.ptr),
                            packed_w,
                            320,
                            Q38_HC_D,
                        )?;
                        if let Some(inj) = inject {
                            self.unpack_weight_slice(
                                stream,
                                (inj.w.ptr, inj.sc.ptr, inj.bi.ptr),
                                packed_w + (320 * Q38_HC_D * 2) as u64,
                                4,
                                Q38_HC_D,
                            )?;
                        }
                        let mut inj_out = if inject.is_some() {
                            bb.d_b_hc_inj4.ptr
                        } else {
                            0u64
                        };
                        let (mut nr, mut nc, mut stride, mut post) =
                            (total_rows as i32, Q38_HC_D as i32, 320i32, 1i32);
                        let mut args =
                            kargs![xp, packed_w, low, inj_out, count, nr, nc, stride, post];
                        self.launch_kern(
                            stream,
                            gk.prefill_gemm64x128,
                            (3, (batch as u32).div_ceil(64)),
                            256,
                            &mut args,
                            "q38_prefill_packed_gemm_64x128",
                        )?;
                    } else {
                        self.project_packed(
                            stream,
                            bb,
                            (down.w.ptr, down.sc.ptr, down.bi.ptr),
                            xp,
                            low,
                            (320, Q38_HC_D, batch),
                            true,
                        )?;
                        if let Some(inj) = inject {
                            self.project_packed(
                                stream,
                                bb,
                                (inj.w.ptr, inj.sc.ptr, inj.bi.ptr),
                                xp,
                                bb.d_b_hc_inj4.ptr,
                                (4, Q38_HC_D, batch),
                                false,
                            )?;
                        }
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
                    let total_rows = (*rows as usize).min(324);
                    let w_sc_stride = (total_rows + 3) & !3;
                    let i8_need =
                        ((total_rows * Q38_HC_D + 255) & !255) + w_sc_stride * (Q38_HC_D / 64) * 4;
                    if use_hc_i8 && weight_cap_bytes >= i8_need {
                        let (mut x_i8, mut x_sc, mut x_sc_st) = if hc_i8_ready {
                            bb.gr_hc_i8_ptrs()
                        } else {
                            self.quant_prefill_i8_to(
                                stream,
                                0,
                                xp,
                                batch,
                                Q38_HC_D,
                                (batch + 3) & !3,
                                bb.gr_hc_i8_base_ptr(),
                            )?
                        };
                        let w_i8_base = packed_w;
                        let w_sc_base = packed_w + ((total_rows * Q38_HC_D + 255) & !255) as u64;
                        let mut kg_hc = (Q38_HC_D / 64) as i32;
                        let mut w_sc_st = w_sc_stride as i32;
                        let g64_all = (total_rows * (Q38_HC_D / 64)) as i32;
                        let (mut dw, mut dsc, mut dbi, mut ga, mut wi_all, mut ws_all) = (
                            down_weights.ptr,
                            down_scales.ptr,
                            0u64,
                            g64_all,
                            w_i8_base,
                            w_sc_base,
                        );
                        let mut u0 = kargs![dw, dsc, dbi, ga, kg_hc, w_sc_st, wi_all, ws_all];
                        self.launch_kern(
                            stream,
                            gk.prefill_unpack_w_i8,
                            ((g64_all as u32).div_ceil(16), 1),
                            256,
                            &mut u0,
                            "q38_prefill_unpack_w_i8",
                        )?;
                        let mut inj_out = if total_rows > 320 {
                            bb.d_b_hc_inj4.ptr
                        } else {
                            0u64
                        };
                        let (mut nr, mut nc, mut stride, mut post) =
                            (total_rows as i32, Q38_HC_D as i32, 320i32, 1i32);
                        let mut g_args = kargs![
                            x_i8, x_sc, wi_all, ws_all, low, inj_out, count, nr, nc, stride, post,
                            x_sc_st, w_sc_st
                        ];
                        let plan =
                            plan_prefill_i8_gemm_verified(total_rows as u64, batch as u64, 2560)?;
                        match plan.kernel_id {
                            PREFILL_I8_GEMM_KERNEL_128 => self.launch_kern_smem(
                                stream,
                                gk.prefill_i8_gemm128,
                                (plan.grid_x, plan.grid_y),
                                plan.block_x,
                                plan.dynamic_smem_bytes,
                                &mut g_args,
                                "q38_prefill_i8_gemm_128",
                            )?,
                            PREFILL_I8_GEMM_KERNEL_64X128 => self.launch_kern(
                                stream,
                                gk.prefill_i8_gemm64x128,
                                (plan.grid_x, plan.grid_y),
                                plan.block_x,
                                &mut g_args,
                                "q38_prefill_i8_gemm_64x128",
                            )?,
                            other => {
                                return Err(format!(
                                    "Lean LowRustIR returned unknown Prefill INT8 kernel_id={other}"
                                ))
                            }
                        }
                    } else if weight_cap_bytes >= total_rows * Q38_HC_D * 2 {
                        self.unpack_weight_slice(
                            stream,
                            (down_weights.ptr, down_scales.ptr, 0),
                            packed_w,
                            total_rows,
                            Q38_HC_D,
                        )?;
                        let mut inj_out = if total_rows > 320 {
                            bb.d_b_hc_inj4.ptr
                        } else {
                            0u64
                        };
                        let (mut nr, mut nc, mut stride, mut post) =
                            (total_rows as i32, Q38_HC_D as i32, 320i32, 1i32);
                        let mut args =
                            kargs![xp, packed_w, low, inj_out, count, nr, nc, stride, post];
                        self.launch_kern(
                            stream,
                            gk.prefill_gemm64x128,
                            (3, (batch as u32).div_ceil(64)),
                            256,
                            &mut args,
                            "q38_prefill_packed_gemm_64x128",
                        )?;
                    } else {
                        self.project_packed(
                            stream,
                            bb,
                            (down_weights.ptr, down_scales.ptr, 0),
                            xp,
                            low,
                            (320, Q38_HC_D, batch),
                            true,
                        )?;
                        if total_rows > 320 {
                            self.project_packed(
                                stream,
                                bb,
                                (
                                    down_weights.ptr + (320 * Q38_HC_D) as u64,
                                    down_scales.ptr + (320 * Q38_HC_D / 32 * 2) as u64,
                                    0,
                                ),
                                xp,
                                bb.d_b_hc_inj4.ptr,
                                (4, Q38_HC_D, batch),
                                false,
                            )?;
                        }
                    }
                    (up_weights.ptr, up_scales.ptr, 0)
                }
            };

            if bb.has_packed_mixed() && weight_cap_bytes >= Q38_HC_D * Q38_HC_LOW * 2 {
                let mut low_fp16 = bb.gr_low_fp16_ptr(batch);
                self.pack_prefill_input_to(stream, low, low_fp16, batch * Q38_HC_LOW, 0, 0)?;
                self.unpack_weight_slice(stream, up_planes, packed_w, Q38_HC_D, Q38_HC_LOW)?;
                let mut out_f32 = if batch >= WEIGHT_TILE_MIN_ROWS && !need_f32 {
                    0u64
                } else {
                    bb.mixed_ptr(batch)
                };
                let mut out_fp16 = bb.packed_mixed_ptr(batch);
                let (mut mi8, mut msc, mut msc_st) = if batch >= I8_TILE_MIN_ROWS && need_i8 {
                    bb.mixed_i8_slice_ptrs(0)
                } else {
                    (0, 0, 0)
                };
                let mut args =
                    kargs![low_fp16, packed_w, xp, out_f32, out_fp16, mi8, msc, msc_st, count];
                self.launch_kern(
                    stream,
                    gk.gr_up_packed64,
                    (20, (batch as u32).div_ceil(64)),
                    256,
                    &mut args,
                    "q38_gr_up_mix_packed64",
                )?;
                return Ok(());
            }
        }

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
        let mut out = bb.mixed_ptr(batch);
        let mut args = kargs![wp, scale, bias, low, input, rs, gamma, out, count];
        if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| batch >= 64) {
            self.launch_kern(
                stream,
                gk.gr_up_wide64,
                ((Q38_D as u32) / 8, (batch as u32).div_ceil(64)),
                128,
                &mut args,
                "q38_gr_up_mix_tc_wide64",
            )
        } else {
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
        assert!(kl < 0.06, "serial vs wide KL too large: {kl}");
        assert!(
            (reference[expected as usize] - reference[actual as usize]).abs() < 0.6,
            "wide top-1 logit far from serial top-1: {} vs {}",
            reference[actual as usize],
            reference[expected as usize]
        );
        let position = engine.current_pos();
        engine.ensure_kv_capacity(8192)?;
        assert!(engine.wide_prefill.is_none());
        assert_eq!(engine.current_pos(), position);
        assert_eq!(engine.read_last_logits()?, logits);
        Ok(())
    }
}

/// Lean v3.0.0 Layer 2 (`LowRustIR`) kernel IDs for Prefill INT8 Tensor Core GEMM.
pub const PREFILL_I8_GEMM_KERNEL_128: u8 = crate::generated_spec::Q38_PREFILL_I8_KERNEL_128_SSOT;
pub const PREFILL_I8_GEMM_KERNEL_64X128: u8 =
    crate::generated_spec::Q38_PREFILL_I8_KERNEL_64X128_SSOT;

/// Co-determined 2D launch plan decoded from `crate::generated_low_ir::plan_prefill_i8_gemm_packed_ir`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillI8GemmPlan {
    pub kernel_id: u8,
    pub grid_x: u32,
    pub grid_y: u32,
    pub block_x: u32,
    pub dynamic_smem_bytes: u32,
    pub needs_smem_optin: bool,
}

/// Decode and validate a Prefill INT8 Tensor Core 2D launch plan directly from Lean `LowRustIR`.
#[inline]
pub fn plan_prefill_i8_gemm_verified(
    rows: u64,
    tokens: u64,
    min_tokens_128: u64,
) -> Result<PrefillI8GemmPlan, String> {
    let raw = crate::generated_low_ir::plan_prefill_i8_gemm_packed_ir(rows, tokens, min_tokens_128);
    if raw == 0 {
        return Err(format!(
            "Lean LowRustIR rejected Prefill INT8 GEMM launch for rows={rows}, tokens={tokens}, min_tokens_128={min_tokens_128}"
        ));
    }
    let needs_optin = ((raw >> 56) & 1) != 0;
    Ok(PrefillI8GemmPlan {
        grid_x: (raw & 0xFFFF) as u32,
        grid_y: ((raw >> 16) & 0xFFFF) as u32,
        block_x: ((raw >> 32) & 0xFFFF) as u32,
        kernel_id: ((raw >> 48) & 0xFF) as u8,
        dynamic_smem_bytes: if needs_optin { 52_224 } else { 0 },
        needs_smem_optin: needs_optin,
    })
}

#[cfg(test)]
mod v3_prefill_i8_plan_tests {
    use super::*;

    #[test]
    fn lean_low_ir_plans_prefill_i8_tc_2d_and_enforces_grid_y_guard() {
        let p128 = plan_prefill_i8_gemm_verified(324, 4096, 2560).expect("324x4096 128x128 ok");
        assert_eq!(
            p128,
            PrefillI8GemmPlan {
                kernel_id: PREFILL_I8_GEMM_KERNEL_128,
                grid_x: 3,
                grid_y: 32,
                block_x: 512,
                dynamic_smem_bytes: 52_224,
                needs_smem_optin: true,
            }
        );
        let p64 = plan_prefill_i8_gemm_verified(324, 1024, 2560).expect("324x1024 64x128 ok");
        assert_eq!(
            p64,
            PrefillI8GemmPlan {
                kernel_id: PREFILL_I8_GEMM_KERNEL_64X128,
                grid_x: 3,
                grid_y: 16,
                block_x: 256,
                dynamic_smem_bytes: 0,
                needs_smem_optin: false,
            }
        );
        // Red controls: 0 rows, 0 tokens, grid_y > 65535 overflow all rejected
        assert!(plan_prefill_i8_gemm_verified(0, 4096, 2560).is_err());
        assert!(plan_prefill_i8_gemm_verified(324, 0, 2560).is_err());
        assert!(plan_prefill_i8_gemm_verified(324, 65_535 * 128 + 1, 2560).is_err());
    }
}
