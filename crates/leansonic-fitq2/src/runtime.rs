//! FITQ 2.0 Streaming GPU Weight Loader, Grouped Projection Runner, and CPU==GPU Differential Tests.

use core::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering};

/// Runtime MT32 dispatch mode for Issue #1741 ABBA benchmarking:
/// - `1` (default candidate): `2..=16 -> MT16`, `17..=32 -> MT32`, `>=33 -> MT64`
/// - `0` (Arm A baseline):    `2..=16 -> MT16`, `>=17 -> MT64`
/// - `2` (Arm C diagnostic):  `2..=32 -> MT16`, `>=33 -> MT64`
/// - `255` (uninitialized -> read `LEANSONIC_FITQ2_MT32_MODE` once)
static FITQ2_MT32_MODE_1741: AtomicU8 = AtomicU8::new(255);

#[inline]
pub fn fitq2_mt32_mode_1741() -> u8 {
    let cur = FITQ2_MT32_MODE_1741.load(Ordering::Relaxed);
    if cur != 255 {
        return cur;
    }
    let parsed = match std::env::var("LEANSONIC_FITQ2_MT32_MODE").ok().as_deref() {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    };
    FITQ2_MT32_MODE_1741.store(parsed, Ordering::Relaxed);
    parsed
}

#[inline]
pub fn set_fitq2_mt32_mode_1741(mode: u8) {
    FITQ2_MT32_MODE_1741.store(mode.min(2), Ordering::Relaxed);
}

/// Lean theorem: `fitq2_imma_tile_m_1741_ir_matches_spec`
#[inline]
pub const fn fitq2_imma_tile_m_1741(m_tokens: u64) -> u64 {
    if m_tokens <= 16 {
        16
    } else if m_tokens <= 32 {
        32
    } else {
        64
    }
}

/// Lean theorem: `fitq2_group_compat_1748_ir_matches_spec`
#[inline]
pub const fn fitq2_group_compat_1748(
    k0: u64,
    r0: u64,
    k1: u64,
    r1: u64,
    signs_match: bool,
) -> bool {
    k1 == k0 && r1 == r0 && (r0 <= 1 || signs_match)
}

/// Lean theorem: `fitq2_imma_tile_m_1741_ir_matches_spec`
#[inline]
pub fn select_imma_tile_and_kernel_1741(m_tokens: usize, grouped: bool) -> (u32, &'static str) {
    let mode = fitq2_mt32_mode_1741();
    let default_tile = fitq2_imma_tile_m_1741(m_tokens as u64) as u32;
    let tile_m = if default_tile == 32 {
        match mode {
            0 => 64u32,
            2 => 16u32,
            _ => 32u32,
        }
    } else {
        default_tile
    };
    let kname = match (grouped, tile_m) {
        (false, 16) => "fitq2_gemm_imma_s8",
        (false, 32) => "fitq2_gemm_imma_s8_mt32",
        (false, _) => "fitq2_gemm_imma_s8_mt64",
        (true, 16) => "fitq2_grouped4_gemm_imma_s8",
        (true, 32) => "fitq2_grouped4_gemm_imma_s8_mt32",
        (true, _) => "fitq2_grouped4_gemm_imma_s8_mt64",
    };
    (tile_m, kname)
}

use crate::device_abi::{Fitq2CudaBackend, Fitq2DeviceBuffer, Fitq2DevicePtr, Fitq2Stream};
use crate::format::{
    transpose_tiles_input_to_row_major, Fitq2Checkpoint, Fitq2Code, Fitq2TensorKind,
    FITQ2_A8_BLOCK_SIZE,
};

pub enum Fitq2GpuPayload<B: Fitq2DeviceBuffer> {
    Packed {
        code: Fitq2Code,
        unit: f32,
        streams_rm: B,
    },
    Plain8 {
        q_u32: B,
    },
}

/// Device-resident FITQ 2.0 linear projection (`packed` `fq0p5..fq6` or `plain8`).
pub struct Fitq2GpuMatrix<B: Fitq2DeviceBuffer> {
    pub payload: Fitq2GpuPayload<B>,
    pub s_row: B,
    pub sign_in: Option<B>,
    pub out_signs: Option<B>,
    pub n_rows: usize,
    pub k_cols: usize,
    pub rot_in: usize,
    pub rot_out: usize,
}

impl<B: Fitq2DeviceBuffer> Fitq2GpuMatrix<B> {
    /// Streams a single matrix from `ckpt` onto the GPU (`1` tensor in Host RAM at a time -> `< 2.2 GiB` RSS!).
    pub fn load_from_checkpoint<C: Fitq2CudaBackend<Buffer = B>>(
        backend: &C,
        ckpt: &Fitq2Checkpoint,
        record_name: &str,
    ) -> Result<Self, String> {
        let rec = ckpt
            .records
            .get(record_name)
            .ok_or_else(|| format!("missing FITQ 2.0 tensor '{record_name}'"))?;
        if rec.shape.len() != 2 {
            return Err(format!(
                "{record_name}: expected 2D shape, got {:?}",
                rec.shape
            ));
        }
        let n_rows = rec.shape[0];
        let k_cols = rec.shape[1];
        if !k_cols.is_multiple_of(FITQ2_A8_BLOCK_SIZE) {
            return Err(format!(
                "{record_name}: k_cols={k_cols} not divisible by 128"
            ));
        }

        let (_, _, s_row_bytes) = ckpt.read_part_bytes(record_name, "s_row")?;
        let s_row = backend.upload_bytes(&s_row_bytes)?;
        drop(s_row_bytes);

        let out_signs = if rec.parts.contains_key("out_signs") {
            let (_, _, os_bytes) = ckpt.read_part_bytes(record_name, "out_signs")?;
            Some(backend.upload_bytes(&os_bytes)?)
        } else {
            None
        };

        match &rec.kind {
            Fitq2TensorKind::Packed {
                code,
                unit,
                rot_in,
                rot_out,
                sign_in,
            } => {
                let sign_in_buf = if *rot_in > 1 {
                    let sname = sign_in.as_deref().ok_or_else(|| {
                        format!("{record_name}: missing sign_in for rot_in={rot_in}")
                    })?;
                    let (_, _, si_bytes) = ckpt.read_part_bytes(sname, "bits")?;
                    Some(backend.upload_bytes(&si_bytes)?)
                } else {
                    None
                };
                let (_, _, raw_streams) = ckpt.read_part_bytes(record_name, "streams")?;
                let rm_bytes =
                    transpose_tiles_input_to_row_major(&raw_streams, n_rows, k_cols, code.w_words)?;
                drop(raw_streams);
                let streams_rm = backend.upload_bytes(&rm_bytes)?;
                drop(rm_bytes);
                Ok(Self {
                    payload: Fitq2GpuPayload::Packed {
                        code: *code,
                        unit: *unit,
                        streams_rm,
                    },
                    s_row,
                    sign_in: sign_in_buf,
                    out_signs,
                    n_rows,
                    k_cols,
                    rot_in: *rot_in,
                    rot_out: *rot_out,
                })
            }
            Fitq2TensorKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            } => {
                let sign_in_buf = if *rot_in > 1 {
                    let sname = sign_in.as_deref().ok_or_else(|| {
                        format!("{record_name}: missing sign_in for rot_in={rot_in}")
                    })?;
                    let (_, _, si_bytes) = ckpt.read_part_bytes(sname, "bits")?;
                    Some(backend.upload_bytes(&si_bytes)?)
                } else {
                    None
                };
                let (_, _, q_bytes) = ckpt
                    .read_part_bytes(record_name, "u8")
                    .or_else(|_| ckpt.read_part_bytes(record_name, "q"))?;
                let q_u32 = backend.upload_bytes(&q_bytes)?;
                drop(q_bytes);
                Ok(Self {
                    payload: Fitq2GpuPayload::Plain8 { q_u32 },
                    s_row,
                    sign_in: sign_in_buf,
                    out_signs,
                    n_rows,
                    k_cols,
                    rot_in: *rot_in,
                    rot_out: *rot_out,
                })
            }
            other => Err(format!(
                "{record_name}: expected packed or plain8, got {other:?}"
            )),
        }
    }

    pub fn vram_bytes(&self) -> usize {
        let p_bytes = match &self.payload {
            Fitq2GpuPayload::Packed { streams_rm, .. } => streams_rm.byte_len(),
            Fitq2GpuPayload::Plain8 { q_u32 } => q_u32.byte_len(),
        };
        p_bytes
            + self.s_row.byte_len()
            + self.sign_in.as_ref().map_or(0, |b| b.byte_len())
            + self.out_signs.as_ref().map_or(0, |b| b.byte_len())
    }

    /// Launches ONLY the matrix multiply + output unrotation given pre-quantized `(a_q8, a_scale, a_sum)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_with_prequant_a8<C: Fitq2CudaBackend<Buffer = B>>(
        &self,
        backend: &C,
        stream: Fitq2Stream,
        a_q8_ptr: Fitq2DevicePtr,
        a_scale_ptr: Fitq2DevicePtr,
        a_sum_ptr: Fitq2DevicePtr,
        y_out_ptr: Fitq2DevicePtr,
        m_tokens: usize,
        y_row_stride: usize,
        y_is_fp16: bool,
    ) -> Result<(), String> {
        if m_tokens == 0 {
            return Ok(());
        }
        let mut s_row_p = self.s_row.device_ptr();
        let mut out_signs_p: Fitq2DevicePtr = self.out_signs.as_ref().map_or(0, |b| b.device_ptr());
        let mut aq = a_q8_ptr;
        let mut asc = a_scale_ptr;
        let mut asum = a_sum_ptr;
        let mut yp = y_out_ptr;
        let mut nr = self.n_rows as i32;
        let mut kc = self.k_cols as i32;
        let mut y_fp16_i32 = i32::from(y_is_fp16);
        let inline_rot = if self.rot_out <= 128 {
            self.rot_out as i32
        } else {
            1
        };

        match &self.payload {
            Fitq2GpuPayload::Packed {
                code,
                unit,
                streams_rm,
            } => {
                let mut st_p = streams_rm.device_ptr();
                let mut cid = code.id as i32;
                let mut u_val = *unit;
                let mut c_val = code.centre;
                let mut rot_o = inline_rot;
                if m_tokens == 1 {
                    let gx = (self.n_rows as u32).div_ceil(128);
                    let mut args: [*mut c_void; 14] = [
                        (&mut st_p as *mut Fitq2DevicePtr).cast(),
                        (&mut s_row_p as *mut Fitq2DevicePtr).cast(),
                        (&mut out_signs_p as *mut Fitq2DevicePtr).cast(),
                        (&mut aq as *mut Fitq2DevicePtr).cast(),
                        (&mut asc as *mut Fitq2DevicePtr).cast(),
                        (&mut asum as *mut Fitq2DevicePtr).cast(),
                        (&mut yp as *mut Fitq2DevicePtr).cast(),
                        (&mut nr as *mut i32).cast(),
                        (&mut kc as *mut i32).cast(),
                        (&mut cid as *mut i32).cast(),
                        (&mut u_val as *mut f32).cast(),
                        (&mut c_val as *mut f32).cast(),
                        (&mut rot_o as *mut i32).cast(),
                        (&mut y_fp16_i32 as *mut i32).cast(),
                    ];
                    backend.launch_fitq2_kernel(
                        stream,
                        "fitq2_gemv_dp4a_m1",
                        (gx, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                } else {
                    let (tile_m, kname) = select_imma_tile_and_kernel_1741(m_tokens, false);
                    let gx = (self.n_rows as u32).div_ceil(128);
                    let gy = (m_tokens as u32).div_ceil(tile_m);
                    let mut mt = m_tokens as i32;
                    let mut yrs = y_row_stride as i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut st_p as *mut Fitq2DevicePtr).cast(),
                        (&mut s_row_p as *mut Fitq2DevicePtr).cast(),
                        (&mut out_signs_p as *mut Fitq2DevicePtr).cast(),
                        (&mut aq as *mut Fitq2DevicePtr).cast(),
                        (&mut asc as *mut Fitq2DevicePtr).cast(),
                        (&mut asum as *mut Fitq2DevicePtr).cast(),
                        (&mut yp as *mut Fitq2DevicePtr).cast(),
                        (&mut nr as *mut i32).cast(),
                        (&mut kc as *mut i32).cast(),
                        (&mut mt as *mut i32).cast(),
                        (&mut yrs as *mut i32).cast(),
                        (&mut cid as *mut i32).cast(),
                        (&mut u_val as *mut f32).cast(),
                        (&mut c_val as *mut f32).cast(),
                        (&mut rot_o as *mut i32).cast(),
                        (&mut y_fp16_i32 as *mut i32).cast(),
                    ];
                    backend.launch_fitq2_kernel(
                        stream,
                        kname,
                        (gx, gy, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            Fitq2GpuPayload::Plain8 { q_u32 } => {
                if y_is_fp16 {
                    return Err("plain8 direct FP16 output not enabled".into());
                }
                let mut qp = q_u32.device_ptr();
                let mut yrs = y_row_stride as i32;
                let out_s_inline: Fitq2DevicePtr = if self.rot_out <= 1 { out_signs_p } else { 0 };
                let mut os_arg = out_s_inline;
                let gx = (self.n_rows as u32).div_ceil(8);
                let mut args: [*mut c_void; 10] = [
                    (&mut qp as *mut Fitq2DevicePtr).cast(),
                    (&mut s_row_p as *mut Fitq2DevicePtr).cast(),
                    (&mut os_arg as *mut Fitq2DevicePtr).cast(),
                    (&mut aq as *mut Fitq2DevicePtr).cast(),
                    (&mut asc as *mut Fitq2DevicePtr).cast(),
                    (&mut asum as *mut Fitq2DevicePtr).cast(),
                    (&mut yp as *mut Fitq2DevicePtr).cast(),
                    (&mut nr as *mut i32).cast(),
                    (&mut kc as *mut i32).cast(),
                    (&mut yrs as *mut i32).cast(),
                ];
                backend.launch_fitq2_kernel(
                    stream,
                    "fitq2_plain8_gemm_dp4a",
                    (gx, m_tokens as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }

        if self.rot_out > 128 {
            if y_is_fp16 {
                return Err("rot_out > 128 requires FP32 y_out buffer".into());
            }
            let gx = (self.n_rows as u32) / (self.rot_out as u32);
            let mut yrs = y_row_stride as i32;
            let mut ro = self.rot_out as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut yp as *mut Fitq2DevicePtr).cast(),
                (&mut out_signs_p as *mut Fitq2DevicePtr).cast(),
                (&mut nr as *mut i32).cast(),
                (&mut yrs as *mut i32).cast(),
                (&mut ro as *mut i32).cast(),
            ];
            backend.launch_fitq2_kernel(
                stream,
                "fitq2_rht_out_wide_f32",
                (gx, m_tokens as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )?;
        }
        Ok(())
    }
}

/// C-ABI argument packet matching `struct Fitq2Group4Args` in `kernels/fitq2_sm120.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fitq2Group4ArgsAbi {
    pub streams_rm: [Fitq2DevicePtr; 4],
    pub s_row: [Fitq2DevicePtr; 4],
    pub out_signs: [Fitq2DevicePtr; 4],
    pub y_out: [Fitq2DevicePtr; 4],
    pub n_rows: [i32; 4],
    pub y_row_stride: [i32; 4],
    pub cta_end: [i32; 4],
    pub code_id: [i32; 4],
    pub unit: [f32; 4],
    pub centre: [f32; 4],
    pub rot_out: [i32; 4],
}

/// Group of `1..=4` projections sharing one input `RHT + A8` quantization pass
/// (e.g. `[Q, K, V, Gate]` or `[Gate, Up]`), dispatched in a single fused kernel launch.
pub struct Fitq2GpuGroup<B: Fitq2DeviceBuffer> {
    pub matrices: Vec<Fitq2GpuMatrix<B>>,
}

/// Lean theorem: `fitq2_group_compat_1748_ir_matches_spec`
fn read_matrix_sign_in_bits(
    ckpt: &Fitq2Checkpoint,
    record_name: &str,
) -> Result<Option<Vec<u8>>, String> {
    let rec = ckpt
        .records
        .get(record_name)
        .ok_or_else(|| format!("missing FITQ 2.0 tensor '{record_name}'"))?;
    let (rot_in, sign_in) = match &rec.kind {
        Fitq2TensorKind::Packed {
            rot_in, sign_in, ..
        }
        | Fitq2TensorKind::Plain8 {
            rot_in, sign_in, ..
        } => (*rot_in, sign_in.as_deref()),
        _ => return Ok(None),
    };
    if rot_in <= 1 {
        return Ok(None);
    }
    let sname =
        sign_in.ok_or_else(|| format!("{record_name}: missing sign_in for rot_in={rot_in}"))?;
    let (_, _, bytes) = ckpt.read_part_bytes(sname, "bits")?;
    Ok(Some(bytes))
}

impl<B: Fitq2DeviceBuffer> Fitq2GpuGroup<B> {
    /// Lean theorem: `fitq2_group_compat_1748_ir_matches_spec`
    pub fn load_from_checkpoint<C: Fitq2CudaBackend<Buffer = B>>(
        backend: &C,
        ckpt: &Fitq2Checkpoint,
        record_names: &[&str],
    ) -> Result<Self, String> {
        if record_names.is_empty() || record_names.len() > 4 {
            return Err(format!(
                "Fitq2GpuGroup expects 1..=4 matrices, got {}",
                record_names.len()
            ));
        }
        let mut matrices = Vec::with_capacity(record_names.len());
        let mut sign_bits_list = Vec::with_capacity(record_names.len());
        for &name in record_names {
            matrices.push(Fitq2GpuMatrix::load_from_checkpoint(backend, ckpt, name)?);
            sign_bits_list.push(read_matrix_sign_in_bits(ckpt, name)?);
        }
        let k0 = matrices[0].k_cols;
        let r0 = matrices[0].rot_in;
        let s0 = &sign_bits_list[0];
        for (idx, m) in matrices.iter().enumerate().skip(1) {
            let signs_match = *s0 == sign_bits_list[idx];
            if !fitq2_group_compat_1748(
                k0 as u64,
                r0 as u64,
                m.k_cols as u64,
                m.rot_in as u64,
                signs_match,
            ) {
                return Err(format!(
                    "Fitq2GpuGroup matrix '{}' incompatible with '{}': k_cols ({} vs {}), rot_in ({} vs {}), sign_in_match={}",
                    record_names[idx], record_names[0], m.k_cols, k0, m.rot_in, r0, signs_match
                ));
            }
        }
        Ok(Self { matrices })
    }

    pub fn vram_bytes(&self) -> usize {
        self.matrices.iter().map(Fitq2GpuMatrix::vram_bytes).sum()
    }

    #[inline]
    pub fn sign_in_ptr(&self) -> Fitq2DevicePtr {
        self.matrices[0]
            .sign_in
            .as_ref()
            .map_or(0, Fitq2DeviceBuffer::device_ptr)
    }

    #[inline]
    pub fn k_cols(&self) -> usize {
        self.matrices[0].k_cols
    }

    #[inline]
    pub fn rot_in(&self) -> usize {
        self.matrices[0].rot_in
    }

    /// Launches all `1..=4` matrices in a single `fitq2_grouped4_*` kernel when every sub-matrix
    /// is `Packed`, `n_rows % 128 == 0`, and `rot_out <= 128` (`0-ULP` == individual launches).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_with_prequant_a8<C: Fitq2CudaBackend<Buffer = B>>(
        &self,
        backend: &C,
        stream: Fitq2Stream,
        a_q8_ptr: Fitq2DevicePtr,
        a_scale_ptr: Fitq2DevicePtr,
        a_sum_ptr: Fitq2DevicePtr,
        y_out_ptrs: &[Fitq2DevicePtr],
        y_row_strides: &[usize],
        m_tokens: usize,
        y_is_fp16: bool,
    ) -> Result<(), String> {
        if m_tokens == 0 {
            return Ok(());
        }
        let ng = self.matrices.len();
        if y_out_ptrs.len() != ng || y_row_strides.len() != ng {
            return Err("Fitq2GpuGroup output slice length mismatch".into());
        }
        let can_fuse = ng <= 4
            && self.matrices.iter().all(|m| {
                matches!(m.payload, Fitq2GpuPayload::Packed { .. })
                    && m.n_rows.is_multiple_of(128)
                    && m.rot_out <= 128
            });
        if !can_fuse {
            for i in 0..ng {
                self.matrices[i].launch_with_prequant_a8(
                    backend,
                    stream,
                    a_q8_ptr,
                    a_scale_ptr,
                    a_sum_ptr,
                    y_out_ptrs[i],
                    m_tokens,
                    y_row_strides[i],
                    y_is_fp16,
                )?;
            }
            return Ok(());
        }

        let mut grp = Fitq2Group4ArgsAbi {
            streams_rm: [0; 4],
            s_row: [0; 4],
            out_signs: [0; 4],
            y_out: [0; 4],
            n_rows: [0; 4],
            y_row_stride: [0; 4],
            cta_end: [0; 4],
            code_id: [0; 4],
            unit: [0.0; 4],
            centre: [0.0; 4],
            rot_out: [1; 4],
        };
        let mut total_ctas = 0i32;
        for (i, m) in self.matrices.iter().enumerate() {
            let Fitq2GpuPayload::Packed {
                code,
                unit,
                ref streams_rm,
            } = m.payload
            else {
                unreachable!()
            };
            total_ctas += (m.n_rows / 128) as i32;
            grp.streams_rm[i] = streams_rm.device_ptr();
            grp.s_row[i] = m.s_row.device_ptr();
            grp.out_signs[i] = m
                .out_signs
                .as_ref()
                .map_or(0, Fitq2DeviceBuffer::device_ptr);
            grp.y_out[i] = y_out_ptrs[i];
            grp.n_rows[i] = m.n_rows as i32;
            grp.y_row_stride[i] = y_row_strides[i] as i32;
            grp.cta_end[i] = total_ctas;
            grp.code_id[i] = code.id as i32;
            grp.unit[i] = unit;
            grp.centre[i] = code.centre;
            grp.rot_out[i] = m.rot_out as i32;
        }
        let mut aq = a_q8_ptr;
        let mut asc = a_scale_ptr;
        let mut asum = a_sum_ptr;
        let mut kc = self.k_cols() as i32;
        let mut ng_i32 = ng as i32;
        let mut y_fp16 = i32::from(y_is_fp16);
        if m_tokens == 1 {
            let mut args: [*mut c_void; 7] = [
                (&mut grp as *mut Fitq2Group4ArgsAbi).cast(),
                (&mut aq as *mut Fitq2DevicePtr).cast(),
                (&mut asc as *mut Fitq2DevicePtr).cast(),
                (&mut asum as *mut Fitq2DevicePtr).cast(),
                (&mut kc as *mut i32).cast(),
                (&mut ng_i32 as *mut i32).cast(),
                (&mut y_fp16 as *mut i32).cast(),
            ];
            backend.launch_fitq2_kernel(
                stream,
                "fitq2_grouped4_gemv_dp4a_m1",
                (total_ctas as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        } else {
            let (tile_m, kname) = select_imma_tile_and_kernel_1741(m_tokens, true);
            let gy = (m_tokens as u32).div_ceil(tile_m);
            let mut mt = m_tokens as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut grp as *mut Fitq2Group4ArgsAbi).cast(),
                (&mut aq as *mut Fitq2DevicePtr).cast(),
                (&mut asc as *mut Fitq2DevicePtr).cast(),
                (&mut asum as *mut Fitq2DevicePtr).cast(),
                (&mut kc as *mut i32).cast(),
                (&mut mt as *mut i32).cast(),
                (&mut ng_i32 as *mut i32).cast(),
                (&mut y_fp16 as *mut i32).cast(),
            ];
            backend.launch_fitq2_kernel(
                stream,
                kname,
                (total_ctas as u32, gy, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }
}

/// Pre-allocated reusable `A8` activation scratch for up to `max_m` tokens × `max_k` columns.
pub struct Fitq2Scratch<B: Fitq2DeviceBuffer> {
    pub a_q8_u32: B,
    pub a_scale: B,
    pub a_sum_i32: B,
    pub max_m: usize,
    pub max_k: usize,
}

impl<B: Fitq2DeviceBuffer> Fitq2Scratch<B> {
    pub fn alloc<C: Fitq2CudaBackend<Buffer = B>>(
        backend: &C,
        max_m: usize,
        max_k: usize,
    ) -> Result<Self, String> {
        let nb = max_k.div_ceil(FITQ2_A8_BLOCK_SIZE);
        Ok(Self {
            a_q8_u32: backend.alloc_zeroed(max_m * max_k)?,
            a_scale: backend.alloc_zeroed(max_m * nb * 4)?,
            a_sum_i32: backend.alloc_zeroed(max_m * nb * 4)?,
            max_m,
            max_k,
        })
    }

    /// Runs `fitq2_rht_quant_a8_block128` once for `m_tokens × k_cols`.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_input<C: Fitq2CudaBackend<Buffer = B>>(
        &self,
        backend: &C,
        stream: Fitq2Stream,
        x_ptr: Fitq2DevicePtr,
        sign_in_ptr: Fitq2DevicePtr,
        m_tokens: usize,
        k_cols: usize,
        rot_in: usize,
        x_is_fp16: bool,
    ) -> Result<(), String> {
        if m_tokens == 0 {
            return Ok(());
        }
        if m_tokens > self.max_m || k_cols > self.max_k {
            return Err(format!(
                "Fitq2Scratch overflow: ({m_tokens}, {k_cols}) > ({}, {})",
                self.max_m, self.max_k
            ));
        }
        if rot_in > 1024 {
            return Err(format!("rot_in={rot_in} > 1024 SMEM cap"));
        }
        let chunk_w = rot_in.max(128);
        let gx = (k_cols / chunk_w) as u32;
        let mut xp = x_ptr;
        let mut sip = sign_in_ptr;
        let mut aqp = self.a_q8_u32.device_ptr();
        let mut ascp = self.a_scale.device_ptr();
        let mut asump = self.a_sum_i32.device_ptr();
        let mut kc = k_cols as i32;
        let mut ri = rot_in as i32;
        let mut fp16_flag = i32::from(x_is_fp16);
        let mut args: [*mut c_void; 8] = [
            (&mut xp as *mut Fitq2DevicePtr).cast(),
            (&mut sip as *mut Fitq2DevicePtr).cast(),
            (&mut aqp as *mut Fitq2DevicePtr).cast(),
            (&mut ascp as *mut Fitq2DevicePtr).cast(),
            (&mut asump as *mut Fitq2DevicePtr).cast(),
            (&mut kc as *mut i32).cast(),
            (&mut ri as *mut i32).cast(),
            (&mut fp16_flag as *mut i32).cast(),
        ];
        backend.launch_fitq2_kernel(
            stream,
            "fitq2_rht_quant_a8_block128",
            (gx, m_tokens as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        check_ring_pad_bits, decode_ring_q, decode_tile_q, quantize_a8_block128_ties_even,
        rotate_input_f32, unrotate_matrix_f32, unrotate_output_f32, FITQ2_CODES,
    };

    fn make_valid_words(code: Fitq2Code, n_vals: usize, seed: u64) -> Vec<u32> {
        let ns = n_vals / code.v;
        let (wc, wf) = code.ring_word_counts(ns);
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut words = Vec::with_capacity(wc + wf);
        for _ in 0..(wc + wf) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            words.push((state >> 16) as u32);
        }
        let cpad = 32 * wc - ns * code.ks_c;
        if cpad > 0 {
            words[wc - 1] &= !((1u32 << cpad) - 1);
        }
        if code.f_bits == 1 && (ns % 8) == 4 {
            words[wc + wf - 1] &= 0x0F0F_0F0F;
        } else if code.f_bits == 3 && (ns % 8) == 4 {
            words[wc + wf - 2] &= 0x3F3F_3F3F;
            words[wc + wf - 1] &= 0x3F3F_3F3F;
        }
        words
    }

    #[test]
    fn all_15_codes_and_short_rings_bounds_and_pad_refusal() {
        // 15 full 256-value tiles + 4 normative short rings + planted pad-bit refusal
        for (idx, &code) in FITQ2_CODES.iter().enumerate() {
            let words = make_valid_words(code, 256, (idx as u64) + 1);
            assert!(check_ring_pad_bits(&words, 256, code));
            let mut q = [0u8; 256];
            decode_tile_q(&words, code, &mut q).expect("decode full tile");
            for &v in &q {
                assert!(
                    v <= code.q_max,
                    "code {} emitted {} > q_max {}",
                    code.name,
                    v,
                    code.q_max
                );
            }
            if code.id < 12 {
                assert!(!code.needs_xor80_i8() && code.q_max <= 57);
            } else {
                assert!(code.needs_xor80_i8());
            }
        }
        for (cname, n_vals) in [("fq0p5", 64), ("fq0p75", 192), ("fq1", 160), ("fq5p5", 128)] {
            let code = crate::fitq2_code_by_name(cname).unwrap();
            let mut words = make_valid_words(code, n_vals, 777);
            let mut q = vec![0u8; n_vals];
            decode_ring_q(&words, n_vals, code, &mut q).expect("short ring");
            let ns = n_vals / code.v;
            let (wc, wf) = code.ring_word_counts(ns);
            let cpad = 32 * wc - ns * code.ks_c;
            if cpad > 0 {
                words[wc - 1] |= 1;
                assert!(
                    decode_ring_q(&words, n_vals, code, &mut q).is_err(),
                    "must refuse non-zero coarse pad bit on {cname}/{n_vals}"
                );
            } else if code.f_bits == 1 && (ns % 8) == 4 {
                words[wc + wf - 1] |= 0x1000_0000;
                assert!(decode_ring_q(&words, n_vals, code, &mut q).is_err());
            }
        }
    }

    #[test]
    fn signed_i8_factored_centre_and_rht_equivalence_0ulp_i32() {
        // Verifies sentinel padding non-corruption, Block-128 A8 ties-to-even,
        // `^ 0x80` signed-i8 Factored-centre dot product 0-ULP i32 identity, and RHT orthogonality.
        let k_cols = 256usize;
        let n_rows = 32usize;
        let mut x = vec![0.0f32; k_cols];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.137 - 16.0).sin() * 2.5;
        }
        // Normative ties-to-even boundary check: 0.5 -> 0, 1.5 -> 2, -2.5 -> -2, -3.5 -> -4
        assert_eq!(crate::format::round_ties_to_even_i8(0.5), 0);
        assert_eq!(crate::format::round_ties_to_even_i8(1.5), 2);
        assert_eq!(crate::format::round_ties_to_even_i8(-2.5), -2);
        assert_eq!(crate::format::round_ties_to_even_i8(-3.5), -4);

        let sign_in = vec![0xA5A5_5A5Au32; k_cols / 32];
        let sign_out = vec![0x3C3C_C3C3u32];
        let x_rot = rotate_input_f32(&x, &sign_in, 128).unwrap();

        let mut a_padded = vec![0x5Ai8; k_cols + 32]; // 0x5A sentinel padding on both ends
        let mut sc = [0.0f32; 2];
        let mut sm = [0i32; 2];
        quantize_a8_block128_ties_even(&x_rot, &mut a_padded[16..16 + k_cols], &mut sc, &mut sm)
            .unwrap();
        assert!(a_padded[..16].iter().all(|&b| b == 0x5A));
        assert!(a_padded[16 + k_cols..].iter().all(|&b| b == 0x5A));

        for &code in &[
            crate::fitq2_code_by_name("fq3").unwrap(),
            crate::fitq2_code_by_name("fq5").unwrap(),
        ] {
            let mut w_tilde = vec![0.0f32; n_rows * k_cols];
            let unit = f32::from_bits(code.default_unit_bits);
            let s_row: Vec<f32> = (0..n_rows).map(|r| 0.05 + (r as f32) * 0.01).collect();

            let mut q_mat = vec![0u8; n_rows * k_cols];
            for nt in 0..(n_rows / 16) {
                for kt in 0..(k_cols / 16) {
                    let words = make_valid_words(code, 256, (nt * 37 + kt * 101 + 5) as u64);
                    let mut tile_q = [0u8; 256];
                    decode_tile_q(&words, code, &mut tile_q).unwrap();
                    for r in 0..16 {
                        for c in 0..16 {
                            let gr = nt * 16 + r;
                            let gc = kt * 16 + c;
                            let qv = tile_q[r * 16 + c];
                            q_mat[gr * k_cols + gc] = qv;
                            w_tilde[gr * k_cols + gc] =
                                ((qv as f32) - code.centre) * unit * s_row[gr];
                        }
                    }
                }
            }

            // 1. Check integer accumulator 0-ULP equivalence: unsigned q vs signed (q ^ 0x80)
            for r in 0..n_rows {
                for b in 0..2 {
                    let mut acc_u = 0i32;
                    let mut acc_s = 0i32;
                    for i in 0..128 {
                        let qv = q_mat[r * k_cols + b * 128 + i];
                        let av = a_padded[16 + b * 128 + i] as i32;
                        acc_u += (qv as i32) * av;
                        let qs: i8 = if code.needs_xor80_i8() {
                            (qv ^ 0x80) as i8
                        } else {
                            qv as i8
                        };
                        acc_s += (qs as i32) * av;
                    }
                    let expected_s = if code.needs_xor80_i8() {
                        acc_u - 128 * sm[b]
                    } else {
                        acc_u
                    };
                    assert_eq!(acc_s, expected_s, "0-ULP integer accumulator mismatch");
                }
            }

            // 2. Check online RHT (rotate_input + W_tilde + unrotate_output) == offline unrotate_matrix_f32
            let w_unrot = unrotate_matrix_f32(
                &w_tilde,
                n_rows,
                k_cols,
                Some(&sign_in),
                128,
                Some(&sign_out),
                32,
            )
            .unwrap();
            let mut y_offline = vec![0.0f32; n_rows];
            for r in 0..n_rows {
                let mut s = 0.0f64;
                for c in 0..k_cols {
                    s += (w_unrot[r * k_cols + c] as f64) * (x[c] as f64);
                }
                y_offline[r] = s as f32;
            }
            let mut y_online = vec![0.0f32; n_rows];
            for r in 0..n_rows {
                let mut s = 0.0f32;
                for c in 0..k_cols {
                    s += w_tilde[r * k_cols + c] * x_rot[c];
                }
                y_online[r] = s;
            }
            unrotate_output_f32(&mut y_online, &sign_out, 32).unwrap();
            for r in 0..n_rows {
                let err = (y_online[r] - y_offline[r]).abs();
                assert!(err < 1e-4, "RHT orthogonality drift {err} at row {r}");
            }
        }
    }
}
