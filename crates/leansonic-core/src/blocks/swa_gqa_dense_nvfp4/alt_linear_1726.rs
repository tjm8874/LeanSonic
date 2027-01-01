//! Issue `#1726`: Standalone-Backed `FITQ 2.0` (`3.00–3.24 bpw`) 52-Layer Resident Linear Backend
//! for `Muse-Glimmer-1.5-30B` (`52/52` Full VRAM Residency on `16 GB` GPUs + `5L DFlash-2` + `BasinKV`).
//!
//! Keeps `SwaGqaDenseNvfp4Engine`'s verified 3:1 SWA/Global Attention, Split-KV, `5L DFlash-2`,
//! `BasinKV`, and CUDA Graph pipelines 100% shared (`+0` code duplication, `< 3.2 GiB` streaming Host RSS).

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use leansonic_fitq2::{
    Fitq2Checkpoint, Fitq2CudaBackend, Fitq2DeviceBuffer, Fitq2DevicePtr, Fitq2GpuGroup,
    Fitq2GpuMatrix, Fitq2Scratch, Fitq2Stream, Fitq2TensorKind, FITQ2_CUDA_KERNEL_SOURCE,
};

use crate::cublaslt_nvfp4::swizzle_nvfp4_scales_host;
use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::mg_fitq2_host_mapped_embed_1726_ir;
use crate::generated_spec::{
    FITQ2_A8_BLOCK_1726_SSOT, FITQ2_MAX_INLINE_ROT_OUT_1726_SSOT, FITQ2_TILE_DIM_1726_SSOT,
    MG_FITQ2_CORE_WEIGHTS_1726_SSOT,
};
use crate::safetensors::ShardedSafeTensors;

use super::{
    is_muse_glimmer_dir, GpuOrMappedBuf, Nvfp4WeightGpu, MG_D, MG_EPS_NORM, MG_EPS_POST_NORM,
    MG_INTER, MG_KV_DIM, MG_LAYERS, MG_Q_DIM, MG_VOCAB,
};

/// Lean theorem: `audit35_36_static_registry_contract_1738` (`1 / sqrt(26)`).
pub const MG_OUT_MULT: f32 = 0.196_116_13;
pub const MG_LOGIT_SOFTCAP: f32 = crate::generated_spec::MG_ALT_LOGIT_SOFTCAP_1738_SSOT as f32;

/// True when `dir` is a `Muse-Glimmer-1.5` FITQ 2.0 checkpoint (`fitq_manifest.json`).
#[inline]
pub fn is_fitq2_mg_dir(dir: &Path) -> bool {
    is_muse_glimmer_dir(dir) && dir.join("fitq_manifest.json").exists()
}

/// Lean 4 `LowRustIR` decision helper (`mg_fitq2_host_mapped_embed_1726_ir`) deciding whether
/// `embed_tokens` should reside in host-mapped pinned RAM (`<= 20 GiB` VRAM tier).
#[inline]
pub fn default_fitq2_host_mapped_embed(total_vram_bytes: usize) -> bool {
    total_vram_bytes > 0 && mg_fitq2_host_mapped_embed_1726_ir(total_vram_bytes as u64)
}

/// Locates an optional sibling/canonical `Muse-Glimmer-1.5-30B-NVFP4` directory for shared
/// `NVFP4` `embed_tokens` + `lm_head` (falls back cleanly to streaming conversion if absent).
pub fn resolve_sibling_nvfp4_dir(dir: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("LEANSONIC_MG_NVFP4_BASE") {
        let p = PathBuf::from(env_p);
        if p.join("model.safetensors.index.json").exists() || p.join("model.safetensors").exists() {
            return Some(p);
        }
    }
    let parent = dir.parent()?;
    let candidates = [
        parent.join("muse-glimmer-1.5-30b-nvfp4"),
        parent.join("Muse-Glimmer-1.5-30B-NVFP4"),
        parent.join("canonical").join("muse-glimmer-1.5-30b-nvfp4"),
        parent.join("canonical").join("Muse-Glimmer-1.5-30B-NVFP4"),
    ];
    candidates.into_iter().find(|c| {
        c.join("model.safetensors.index.json").exists() || c.join("model.safetensors").exists()
    })
}

impl Fitq2DeviceBuffer for DeviceBuf {
    #[inline]
    fn device_ptr(&self) -> Fitq2DevicePtr {
        self.ptr
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.byte_len
    }
}

struct MgFitq2CudaAdapter {
    ctx: Arc<CudaContextHandle>,
    _module: CUmodule,
    fns: BTreeMap<String, CUfunction>,
}

impl MgFitq2CudaAdapter {
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let ptx = compile_cuda_to_ptx_nvrtc(FITQ2_CUDA_KERNEL_SOURCE, "compute_120")
            .or_else(|_| compile_cuda_to_ptx_nvrtc(FITQ2_CUDA_KERNEL_SOURCE, "compute_86"))?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(fitq2_sm120)",
            )?;
        }
        let names = [
            "fitq2_rht_quant_a8_block128",
            "fitq2_gemv_dp4a_m1",
            "fitq2_grouped4_gemv_dp4a_m1",
            "fitq2_gemm_imma_s8",
            "fitq2_grouped4_gemm_imma_s8",
            "fitq2_gemm_imma_s8_mt32",
            "fitq2_grouped4_gemm_imma_s8_mt32",
            "fitq2_gemm_imma_s8_mt64",
            "fitq2_grouped4_gemm_imma_s8_mt64",
            "fitq2_plain8_gemm_dp4a",
            "fitq2_rht_out_wide_f32",
            "fitq2_int8row_embed_rmsnorm_f32",
            "fitq2_rmsnorm_rht_quant_a8_f32",
            "fitq2_post_norm_res_add_prenorm_rht_quant_a8",
            "fitq2_swiglu_f32_rht_quant_a8",
            "fitq2_softcap_logits_f32",
        ];
        let mut fns = BTreeMap::new();
        for name in names {
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )?;
            }
            fns.insert(name.to_string(), f);
        }
        debug_assert_eq!(
            crate::generated_low_ir::fitq2_imma_tile_m_1741_ir(32),
            crate::generated_spec::FITQ2_IMMA_MT32_TILE_1741_SSOT as u64
        );
        Ok(Self {
            ctx: Arc::clone(ctx),
            _module: module,
            fns,
        })
    }

    #[inline]
    fn fn_handle(&self, name: &str) -> Result<CUfunction, String> {
        self.fns
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing compiled FITQ 2.0 kernel '{name}'"))
    }
}

impl Fitq2CudaBackend for MgFitq2CudaAdapter {
    type Buffer = DeviceBuf;

    fn alloc_zeroed(&self, byte_len: usize) -> Result<Self::Buffer, String> {
        DeviceBuf::alloc_zeroed(&self.ctx, byte_len)
    }

    fn upload_bytes(&self, host_bytes: &[u8]) -> Result<Self::Buffer, String> {
        DeviceBuf::from_host_bytes(&self.ctx, host_bytes)
    }

    fn download_bytes(&self, src: Fitq2DevicePtr, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), src, dst.len()),
                "cuMemcpyDtoH_v2(fitq2)",
            )
        }
    }

    fn launch_fitq2_kernel(
        &self,
        stream: Fitq2Stream,
        kernel_name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let f = self.fn_handle(kernel_name)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    stream.cast(),
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                kernel_name,
            )
        }
    }
}

// -----------------------------------------------------------------------------
// Streaming ModelOpt NVFP4 (`E2M1` + `UE4M3` group-16 + `F32 scale2`) fallback encoder
// (Used when loading a standalone FITQ 2.0 checkpoint without a sibling NVFP4 directory!)
// -----------------------------------------------------------------------------

#[inline]
fn fp16_bits_to_f32_host(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn ue4m3_to_f32_host(b: u8) -> f32 {
    let v = b & 0x7F;
    if v == 0 {
        return 0.0;
    }
    if v == 0x7F {
        return 448.0;
    }
    let exp = (v >> 3) as i32;
    let man = (v & 7) as f32;
    if exp == 0 {
        man * (1.0 / 512.0)
    } else {
        (1.0 + man * 0.125) * 2.0f32.powi(exp - 7)
    }
}

#[inline]
fn f32_to_ue4m3_host(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    if x >= 448.0 {
        return 0x7E;
    }
    let mut best_b = 0u8;
    let mut best_err = x;
    for b in 1u8..=0x7Eu8 {
        let err = (ue4m3_to_f32_host(b) - x).abs();
        if err < best_err {
            best_err = err;
            best_b = b;
        }
    }
    best_b
}

#[inline]
fn f32_to_e2m1_nibble(v: f32) -> u8 {
    let s = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let m = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    s | m
}

fn encode_f32_row_to_nvfp4_into(row: &[f32], scale2: f32, w_dst: &mut [u8], s_dst: &mut [u8]) {
    let grp = FITQ2_TILE_DIM_1726_SSOT;
    let inv_s2 = if scale2 > 1e-30 { 1.0 / scale2 } else { 0.0 };
    let n_blks = row.len() / grp;
    for (b, s_slot) in s_dst.iter_mut().enumerate().take(n_blks) {
        let blk = &row[b * grp..(b + 1) * grp];
        let mut bmax = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > bmax {
                bmax = av;
            }
        }
        let sb_u8 = f32_to_ue4m3_host((bmax * (1.0 / 6.0)) * inv_s2);
        *s_slot = sb_u8;
        let eff = ue4m3_to_f32_host(sb_u8) * scale2;
        let inv_eff = if eff > 1e-30 { 1.0 / eff } else { 0.0 };
        for j in 0..(grp / 2) {
            let n0 = f32_to_e2m1_nibble(blk[2 * j] * inv_eff);
            let n1 = f32_to_e2m1_nibble(blk[2 * j + 1] * inv_eff);
            w_dst[b * (grp / 2) + j] = n0 | (n1 << 4);
        }
    }
}

fn convert_fitq2_int8row_to_nvfp4(
    ctx: &Arc<CudaContextHandle>,
    ckpt: &Fitq2Checkpoint,
    record_name: &str,
    mapped: bool,
) -> Result<Nvfp4WeightGpu, String> {
    let (_, q_shape, q_bytes) = ckpt.read_part_bytes(record_name, "u8")?;
    let (_, _, sc_bytes) = ckpt.read_part_bytes(record_name, "scale")?;
    if q_shape.len() != 2 || !q_shape[1].is_multiple_of(FITQ2_TILE_DIM_1726_SSOT) {
        return Err(format!(
            "{record_name}: unexpected int8row shape {q_shape:?}"
        ));
    }
    let rows = q_shape[0];
    let cols = q_shape[1];
    let mut global_amax = 0.0f32;
    for r in 0..rows {
        let sc =
            fp16_bits_to_f32_host(u16::from_le_bytes([sc_bytes[2 * r], sc_bytes[2 * r + 1]])).abs();
        let cand = (FITQ2_A8_BLOCK_1726_SSOT as f32) * sc;
        if cand > global_amax {
            global_amax = cand;
        }
    }
    let scale2 = (global_amax / (448.0 * 6.0)).max(1e-12);
    let mut w_out = vec![0u8; rows * (cols / 2)];
    let mut s_out = vec![0u8; rows * (cols / FITQ2_TILE_DIM_1726_SSOT)];
    let mut row_f32 = vec![0.0f32; cols];
    for r in 0..rows {
        let sc = fp16_bits_to_f32_host(u16::from_le_bytes([sc_bytes[2 * r], sc_bytes[2 * r + 1]]));
        let q_row = &q_bytes[r * cols..(r + 1) * cols];
        for (c, slot) in row_f32.iter_mut().enumerate().take(cols) {
            *slot = ((q_row[c] ^ 0x80) as i8 as f32) * sc;
        }
        encode_f32_row_to_nvfp4_into(
            &row_f32,
            scale2,
            &mut w_out[r * (cols / 2)..(r + 1) * (cols / 2)],
            &mut s_out[r * (cols / FITQ2_TILE_DIM_1726_SSOT)
                ..(r + 1) * (cols / FITQ2_TILE_DIM_1726_SSOT)],
        );
    }
    drop(q_bytes);
    drop(sc_bytes);
    Ok(Nvfp4WeightGpu {
        weight: GpuOrMappedBuf::from_host_bytes_auto(ctx, &w_out, mapped)?,
        scale: GpuOrMappedBuf::from_host_bytes_auto(ctx, &s_out, mapped)?,
        scale_swiz: None,
        is_swizzled: false,
        scale2,
    })
}

fn convert_fitq2_packed_to_nvfp4(
    ctx: &Arc<CudaContextHandle>,
    ckpt: &Fitq2Checkpoint,
    record_name: &str,
    make_swiz: bool,
    unified_swiz: bool,
) -> Result<Nvfp4WeightGpu, String> {
    let rec = ckpt
        .records
        .get(record_name)
        .ok_or_else(|| format!("missing FITQ2 record '{record_name}'"))?;
    let Fitq2TensorKind::Packed {
        code,
        unit,
        rot_in,
        rot_out,
        ref sign_in,
    } = rec.kind
    else {
        return Err(format!(
            "{record_name}: expected packed record for NVFP4 conversion"
        ));
    };
    let rows = rec.shape[0];
    let cols = rec.shape[1];
    let (_, _, s_row_b) = ckpt.read_part_bytes(record_name, "s_row")?;
    let s_row: Vec<f32> = s_row_b
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    drop(s_row_b);
    let sign_in_u32 = if rot_in > 1 {
        let sname = sign_in.as_deref().ok_or("missing sign_in")?;
        Some(ckpt.read_u32_part(sname, "bits")?)
    } else {
        None
    };
    let out_signs_u32 = if rec.parts.contains_key("out_signs") {
        Some(ckpt.read_u32_part(record_name, "out_signs")?)
    } else {
        None
    };
    let (_, _, raw_streams) = ckpt.read_part_bytes(record_name, "streams")?;
    let rm_bytes = leansonic_fitq2::format::transpose_tiles_input_to_row_major(
        &raw_streams,
        rows,
        cols,
        code.w_words,
    )?;
    drop(raw_streams);
    let rm_u32: Vec<u32> = rm_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    drop(rm_bytes);

    let max_q_dev = (code.q_max as f32 - code.centre).abs().max(code.centre);
    let max_sr = s_row.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
    let scale2 = ((max_sr * unit * max_q_dev * 2.5) / (448.0 * 6.0)).max(1e-12);

    let tdim = FITQ2_TILE_DIM_1726_SSOT;
    let slab_rows = rot_out.max(tdim) * 64;
    let n_ktiles = cols / tdim;
    let mut w_out = vec![0u8; rows * (cols / 2)];
    let mut s_out = vec![0u8; rows * (cols / tdim)];
    let mut tile_q = [0u8; 256];

    let mut r0 = 0usize;
    while r0 < rows {
        let r_cnt = (rows - r0).min(slab_rows);
        let mut slab = vec![0.0f32; r_cnt * cols];
        for nt in 0..(r_cnt / tdim) {
            let global_nt = (r0 / tdim) + nt;
            for kt in 0..n_ktiles {
                let off = (global_nt * n_ktiles + kt) * code.w_words;
                leansonic_fitq2::format::decode_tile_q(
                    &rm_u32[off..off + code.w_words],
                    code,
                    &mut tile_q,
                )?;
                for tr in 0..tdim {
                    let sr = s_row[r0 + nt * tdim + tr];
                    let dst_r = &mut slab[(nt * tdim + tr) * cols + kt * tdim..];
                    for (tc, dst_slot) in dst_r.iter_mut().enumerate().take(tdim) {
                        *dst_slot = ((tile_q[tr * tdim + tc] as f32) - code.centre) * unit * sr;
                    }
                }
            }
        }
        let slab_os = out_signs_u32
            .as_ref()
            .map(|os| &os[(r0 / 32)..((r0 + r_cnt).div_ceil(32))]);
        let unrot = leansonic_fitq2::format::unrotate_matrix_f32(
            &slab,
            r_cnt,
            cols,
            sign_in_u32.as_deref(),
            rot_in,
            slab_os,
            rot_out,
        )?;
        drop(slab);
        for lr in 0..r_cnt {
            let gr = r0 + lr;
            encode_f32_row_to_nvfp4_into(
                &unrot[lr * cols..(lr + 1) * cols],
                scale2,
                &mut w_out[gr * (cols / 2)..(gr + 1) * (cols / 2)],
                &mut s_out[gr * (cols / tdim)..(gr + 1) * (cols / tdim)],
            );
        }
        r0 += r_cnt;
    }
    drop(rm_u32);

    let (scale, scale_swiz, is_swizzled) = if make_swiz {
        let swiz = swizzle_nvfp4_scales_host(&s_out, rows, cols / tdim);
        if unified_swiz
            && rows.is_multiple_of(FITQ2_MAX_INLINE_ROT_OUT_1726_SSOT)
            && (cols / tdim).is_multiple_of(4)
        {
            (
                GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, &swiz)?),
                None,
                true,
            )
        } else {
            (
                GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, &s_out)?),
                Some(DeviceBuf::from_host_bytes(ctx, &swiz)?),
                false,
            )
        }
    } else {
        (
            GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, &s_out)?),
            None,
            false,
        )
    };
    Ok(Nvfp4WeightGpu {
        weight: GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, &w_out)?),
        scale,
        scale_swiz,
        is_swizzled,
        scale2,
    })
}

struct MgFitq2Layer {
    input_ln: DeviceBuf,
    post_attn_ln: DeviceBuf,
    pre_ff_ln: DeviceBuf,
    post_ff_ln: DeviceBuf,
    qkvg: Fitq2GpuGroup<DeviceBuf>,
    o_proj: Fitq2GpuMatrix<DeviceBuf>,
    mlp_gu: Fitq2GpuGroup<DeviceBuf>,
    mlp_down: Fitq2GpuMatrix<DeviceBuf>,
}

struct MgFitq2NativeHead {
    embed_q_u32: GpuOrMappedBuf,
    embed_scales_f16: GpuOrMappedBuf,
    lm_head: Fitq2GpuMatrix<DeviceBuf>,
}

pub struct MgFitq2Backend {
    adapter: MgFitq2CudaAdapter,
    layers: Vec<MgFitq2Layer>,
    scratch: Fitq2Scratch<DeviceBuf>,
    gu_f32_buf: DeviceBuf,
    native_head: Option<MgFitq2NativeHead>,
    weight_vram_bytes: usize,
}

impl MgFitq2Backend {
    pub(crate) fn load_all(
        ctx: &Arc<CudaContextHandle>,
        dir: &Path,
        chunk_cap: usize,
        use_host_mapped: bool,
        make_swiz: bool,
        unified_swiz: bool,
    ) -> Result<(Self, Nvfp4WeightGpu, DeviceBuf, Nvfp4WeightGpu), String> {
        let t0 = Instant::now();
        let adapter = MgFitq2CudaAdapter::compile(ctx)?;
        let ckpt = Fitq2Checkpoint::open(dir)?;

        let (_, _, fn_bytes) = ckpt.read_part_bytes("model.language_model.norm.weight", "data")?;
        let final_norm = DeviceBuf::from_host_bytes(ctx, &fn_bytes)?;
        drop(fn_bytes);

        let want_native_head = std::env::var("LEANSONIC_MG_FITQ2_NATIVE_HEAD")
            .ok()
            .as_deref()
            == Some("1");

        let (embed_tokens, lm_head) = if let Some(nvfp4_dir) = resolve_sibling_nvfp4_dir(dir) {
            let st = ShardedSafeTensors::open_dir(&nvfp4_dir)
                .map_err(|e| format!("open sibling NVFP4 base {}: {e}", nvfp4_dir.display()))?;
            let emb = if use_host_mapped {
                Nvfp4WeightGpu::load_mapped(ctx, &st, "model.language_model.embed_tokens")?
            } else {
                Nvfp4WeightGpu::load(ctx, &st, "model.language_model.embed_tokens")?
            };
            let lm = Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                &st,
                "lm_head",
                make_swiz,
                unified_swiz,
            )?;
            (emb, lm)
        } else {
            eprintln!(
                "[muse-glimmer-fitq2] converting standalone embed_tokens + lm_head to NVFP4..."
            );
            let emb = convert_fitq2_int8row_to_nvfp4(
                ctx,
                &ckpt,
                "model.language_model.embed_tokens.weight",
                use_host_mapped,
            )?;
            let lm = convert_fitq2_packed_to_nvfp4(
                ctx,
                &ckpt,
                "lm_head.weight",
                make_swiz,
                unified_swiz,
            )?;
            (emb, lm)
        };

        let native_head = if want_native_head {
            let (_, _, eq) =
                ckpt.read_part_bytes("model.language_model.embed_tokens.weight", "u8")?;
            let (_, _, es) =
                ckpt.read_part_bytes("model.language_model.embed_tokens.weight", "scale")?;
            let embed_q_u32 = GpuOrMappedBuf::from_host_bytes_auto(ctx, &eq, use_host_mapped)?;
            drop(eq);
            let embed_scales_f16 = GpuOrMappedBuf::from_host_bytes_auto(ctx, &es, use_host_mapped)?;
            drop(es);
            let lm_native =
                Fitq2GpuMatrix::load_from_checkpoint(&adapter, &ckpt, "lm_head.weight")?;
            Some(MgFitq2NativeHead {
                embed_q_u32,
                embed_scales_f16,
                lm_head: lm_native,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(MG_LAYERS);
        let mut weight_vram_bytes = 0usize;
        for l in 0..MG_LAYERS {
            let p = format!("model.language_model.layers.{l}");
            let load_ln = |suffix: &str| -> Result<DeviceBuf, String> {
                let (_, _, b) = ckpt.read_part_bytes(&format!("{p}.{suffix}.weight"), "data")?;
                DeviceBuf::from_host_bytes(ctx, &b)
            };
            let input_ln = load_ln("input_layernorm")?;
            let post_attn_ln = load_ln("post_attention_layernorm")?;
            let pre_ff_ln = load_ln("pre_feedforward_layernorm")?;
            let post_ff_ln = load_ln("post_feedforward_layernorm")?;

            let q_n = format!("{p}.self_attn.q_proj.weight");
            let k_n = format!("{p}.self_attn.k_proj.weight");
            let v_n = format!("{p}.self_attn.v_proj.weight");
            let g_n = format!("{p}.self_attn.gate_proj.weight");
            let qkvg = Fitq2GpuGroup::load_from_checkpoint(
                &adapter,
                &ckpt,
                &[q_n.as_str(), k_n.as_str(), v_n.as_str(), g_n.as_str()],
            )?;
            let o_proj = Fitq2GpuMatrix::load_from_checkpoint(
                &adapter,
                &ckpt,
                &format!("{p}.self_attn.o_proj.weight"),
            )?;
            let mg_n = format!("{p}.mlp.gate_proj.weight");
            let mu_n = format!("{p}.mlp.up_proj.weight");
            let mlp_gu = Fitq2GpuGroup::load_from_checkpoint(
                &adapter,
                &ckpt,
                &[mg_n.as_str(), mu_n.as_str()],
            )?;
            let mlp_down = Fitq2GpuMatrix::load_from_checkpoint(
                &adapter,
                &ckpt,
                &format!("{p}.mlp.down_proj.weight"),
            )?;

            weight_vram_bytes += input_ln.byte_len
                + post_attn_ln.byte_len
                + pre_ff_ln.byte_len
                + post_ff_ln.byte_len
                + qkvg.vram_bytes()
                + o_proj.vram_bytes()
                + mlp_gu.vram_bytes()
                + mlp_down.vram_bytes();
            layers.push(MgFitq2Layer {
                input_ln,
                post_attn_ln,
                pre_ff_ln,
                post_ff_ln,
                qkvg,
                o_proj,
                mlp_gu,
                mlp_down,
            });
        }
        if let Some(ref nh) = native_head {
            weight_vram_bytes += nh.embed_q_u32.vram_bytes()
                + nh.embed_scales_f16.vram_bytes()
                + nh.lm_head.vram_bytes();
        }
        let scratch = Fitq2Scratch::alloc(&adapter, chunk_cap, MG_INTER)?;
        let gu_f32_buf = DeviceBuf::alloc_zeroed(ctx, chunk_cap * 2 * MG_INTER * 4)?;
        eprintln!(
            "[muse-glimmer-fitq2] streamed 52/52 FITQ 2.0 layers on `{}` in {:.2}s (core_vram={:.3} GiB, avg_bpw={:.4}, host_mapped_embed={}, native_head={})",
            ctx.device_name,
            t0.elapsed().as_secs_f64(),
            weight_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (weight_vram_bytes as f64 * 8.0) / (MG_FITQ2_CORE_WEIGHTS_1726_SSOT as f64),
            use_host_mapped,
            native_head.is_some(),
        );
        Ok((
            Self {
                adapter,
                layers,
                scratch,
                gu_f32_buf,
                native_head,
                weight_vram_bytes,
            },
            embed_tokens,
            final_norm,
            lm_head,
        ))
    }
}

pub(crate) struct MgAltLinearBackend {
    fitq2: MgFitq2Backend,
}

impl MgAltLinearBackend {
    pub(crate) fn load(
        ctx: &Arc<CudaContextHandle>,
        dir: &Path,
        chunk_cap: usize,
        use_host_mapped: bool,
        make_swiz: bool,
        unified_swiz: bool,
    ) -> Result<(Self, Nvfp4WeightGpu, DeviceBuf, Nvfp4WeightGpu), String> {
        if !is_fitq2_mg_dir(dir) {
            return Err(format!(
                "{} is not a FITQ 2.0 Muse-Glimmer directory",
                dir.display()
            ));
        }
        let (fitq2, emb, fn_buf, lm) = MgFitq2Backend::load_all(
            ctx,
            dir,
            chunk_cap,
            use_host_mapped,
            make_swiz,
            unified_swiz,
        )?;
        Ok((Self { fitq2 }, emb, fn_buf, lm))
    }

    #[inline]
    pub(super) fn core_weight_vram_bytes(&self) -> usize {
        self.fitq2.weight_vram_bytes
    }

    #[inline]
    pub(super) fn has_native_head(&self) -> bool {
        self.fitq2.native_head.is_some()
    }

    pub(super) fn record_native_embed_on_stream(
        &self,
        stream: CUstream,
        b: usize,
        step_meta_ptr: CUdeviceptr,
        tok_ids_ptr_opt: CUdeviceptr,
        h_buf_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let fb = &self.fitq2;
        let nh = fb.native_head.as_ref().ok_or("native_head not enabled")?;
        let mut qp = nh.embed_q_u32.ptr;
        let mut sp = nh.embed_scales_f16.ptr;
        let mut smp = step_meta_ptr;
        let mut tp = tok_ids_ptr_opt;
        let mut hp = h_buf_ptr;
        let mut dc = MG_D as i32;
        let mut eps = MG_EPS_NORM;
        let mut args: [*mut c_void; 7] = [
            (&mut qp as *mut CUdeviceptr).cast(),
            (&mut sp as *mut CUdeviceptr).cast(),
            (&mut smp as *mut CUdeviceptr).cast(),
            (&mut tp as *mut CUdeviceptr).cast(),
            (&mut hp as *mut CUdeviceptr).cast(),
            (&mut dc as *mut i32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        fb.adapter.launch_fitq2_kernel(
            stream.cast(),
            "fitq2_int8row_embed_rmsnorm_f32",
            (1, b as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    pub(super) fn record_native_lm_head_last_row_on_stream(
        &self,
        stream: CUstream,
        h_last_row_ptr: CUdeviceptr,
        final_norm_ptr: CUdeviceptr,
        logits_out_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let fb = &self.fitq2;
        let nh = fb.native_head.as_ref().ok_or("native_head not enabled")?;
        let mut xp = h_last_row_ptr;
        let mut wp = final_norm_ptr;
        let mut sip: CUdeviceptr = nh
            .lm_head
            .sign_in
            .as_ref()
            .map_or(0, Fitq2DeviceBuffer::device_ptr);
        let mut aqp = fb.scratch.a_q8_u32.ptr;
        let mut ascp = fb.scratch.a_scale.ptr;
        let mut asump = fb.scratch.a_sum_i32.ptr;
        let mut dc = MG_D as i32;
        let mut ri = nh.lm_head.rot_in as i32;
        let mut eps = MG_EPS_NORM;
        let mut centered: i32 = 0;
        let mut norm_args: [*mut c_void; 10] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut wp as *mut CUdeviceptr).cast(),
            (&mut sip as *mut CUdeviceptr).cast(),
            (&mut aqp as *mut CUdeviceptr).cast(),
            (&mut ascp as *mut CUdeviceptr).cast(),
            (&mut asump as *mut CUdeviceptr).cast(),
            (&mut dc as *mut i32).cast(),
            (&mut ri as *mut i32).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut centered as *mut i32).cast(),
        ];
        fb.adapter.launch_fitq2_kernel(
            stream.cast(),
            "fitq2_rmsnorm_rht_quant_a8_f32",
            (1, 1, 1),
            (256, 1, 1),
            0,
            &mut norm_args,
        )?;
        nh.lm_head.launch_with_prequant_a8(
            &fb.adapter,
            stream.cast(),
            fb.scratch.a_q8_u32.ptr,
            fb.scratch.a_scale.ptr,
            fb.scratch.a_sum_i32.ptr,
            logits_out_ptr,
            1,
            MG_VOCAB,
            false,
        )?;
        let mut lgp = logits_out_ptr;
        let mut tot = MG_VOCAB as i32;
        let mut mds = MG_OUT_MULT / MG_LOGIT_SOFTCAP;
        let mut sc = MG_LOGIT_SOFTCAP;
        let mut sc_args: [*mut c_void; 4] = [
            (&mut lgp as *mut CUdeviceptr).cast(),
            (&mut tot as *mut i32).cast(),
            (&mut mds as *mut f32).cast(),
            (&mut sc as *mut f32).cast(),
        ];
        fb.adapter.launch_fitq2_kernel(
            stream.cast(),
            "fitq2_softcap_logits_f32",
            ((MG_VOCAB as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &mut sc_args,
        )
    }

    /// Step `2a + 2b`: Layer `l` `input_layernorm` (layer 0 only; layers `1..51` fused into `(l-1)`'s `2h`) + `QKVG`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_qkvg_on_stream(
        &self,
        stream: CUstream,
        l: usize,
        b: usize,
        h_buf_ptr: CUdeviceptr,
        q_buf_ptr: CUdeviceptr,
        k_buf_ptr: CUdeviceptr,
        v_buf_ptr: CUdeviceptr,
        gate_buf_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let fb = &self.fitq2;
        let lw = &fb.layers[l];
        if l == 0 {
            let mut xp = h_buf_ptr;
            let mut wp = lw.input_ln.ptr;
            let mut sip = lw.qkvg.sign_in_ptr();
            let mut aqp = fb.scratch.a_q8_u32.ptr;
            let mut ascp = fb.scratch.a_scale.ptr;
            let mut asump = fb.scratch.a_sum_i32.ptr;
            let mut dc = MG_D as i32;
            let mut ri = lw.qkvg.rot_in() as i32;
            let mut eps = MG_EPS_NORM;
            let mut centered: i32 = 1;
            let mut args: [*mut c_void; 10] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut sip as *mut CUdeviceptr).cast(),
                (&mut aqp as *mut CUdeviceptr).cast(),
                (&mut ascp as *mut CUdeviceptr).cast(),
                (&mut asump as *mut CUdeviceptr).cast(),
                (&mut dc as *mut i32).cast(),
                (&mut ri as *mut i32).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut centered as *mut i32).cast(),
            ];
            fb.adapter.launch_fitq2_kernel(
                stream.cast(),
                "fitq2_rmsnorm_rht_quant_a8_f32",
                (1, b as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )?;
        }
        lw.qkvg.launch_with_prequant_a8(
            &fb.adapter,
            stream.cast(),
            fb.scratch.a_q8_u32.ptr,
            fb.scratch.a_scale.ptr,
            fb.scratch.a_sum_i32.ptr,
            &[q_buf_ptr, k_buf_ptr, v_buf_ptr, gate_buf_ptr],
            &[MG_Q_DIM, MG_KV_DIM, MG_KV_DIM, MG_Q_DIM],
            b,
            false,
        )
    }

    /// Step `2e`: `o_proj(attn_buf FP16) -> post_attn_ln + residual_add + pre_ff_ln + input_quant`.
    pub(super) fn record_o_proj_and_post_attn_on_stream(
        &self,
        stream: CUstream,
        l: usize,
        b: usize,
        attn_f16_ptr: CUdeviceptr,
        branch_f32_ptr: CUdeviceptr,
        h_buf_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let fb = &self.fitq2;
        let lw = &fb.layers[l];
        let o_sip = lw
            .o_proj
            .sign_in
            .as_ref()
            .map_or(0, Fitq2DeviceBuffer::device_ptr);
        fb.scratch.quantize_input(
            &fb.adapter,
            stream.cast(),
            attn_f16_ptr,
            o_sip,
            b,
            MG_Q_DIM,
            lw.o_proj.rot_in,
            true,
        )?;
        lw.o_proj.launch_with_prequant_a8(
            &fb.adapter,
            stream.cast(),
            fb.scratch.a_q8_u32.ptr,
            fb.scratch.a_scale.ptr,
            fb.scratch.a_sum_i32.ptr,
            branch_f32_ptr,
            b,
            MG_D,
            false,
        )?;
        let mut br = branch_f32_ptr;
        let mut pw = lw.post_attn_ln.ptr;
        let mut peps = MG_EPS_POST_NORM;
        let mut res = h_buf_ptr;
        let mut prw = lw.pre_ff_ln.ptr;
        let mut preps = MG_EPS_NORM;
        let mut sip = lw.mlp_gu.sign_in_ptr();
        let mut aqp = fb.scratch.a_q8_u32.ptr;
        let mut ascp = fb.scratch.a_scale.ptr;
        let mut asump = fb.scratch.a_sum_i32.ptr;
        let mut dc = MG_D as i32;
        let mut ri = lw.mlp_gu.rot_in() as i32;
        let mut args: [*mut c_void; 12] = [
            (&mut br as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut peps as *mut f32).cast(),
            (&mut res as *mut CUdeviceptr).cast(),
            (&mut prw as *mut CUdeviceptr).cast(),
            (&mut preps as *mut f32).cast(),
            (&mut sip as *mut CUdeviceptr).cast(),
            (&mut aqp as *mut CUdeviceptr).cast(),
            (&mut ascp as *mut CUdeviceptr).cast(),
            (&mut asump as *mut CUdeviceptr).cast(),
            (&mut dc as *mut i32).cast(),
            (&mut ri as *mut i32).cast(),
        ];
        fb.adapter.launch_fitq2_kernel(
            stream.cast(),
            "fitq2_post_norm_res_add_prenorm_rht_quant_a8",
            (1, b as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    /// Step `2f + 2g + 2h`: `mlp_gu -> SwiGLU + input_quant -> mlp_down -> post_ff_ln + res_add (+ next input_ln + quant)`.
    pub(super) fn record_mlp_and_post_ff_on_stream(
        &self,
        stream: CUstream,
        l: usize,
        b: usize,
        branch_f32_ptr: CUdeviceptr,
        h_buf_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let fb = &self.fitq2;
        let lw = &fb.layers[l];
        let gate_ptr = fb.gu_f32_buf.ptr;
        let up_ptr = fb.gu_f32_buf.ptr + (b * MG_INTER * 4) as u64;
        lw.mlp_gu.launch_with_prequant_a8(
            &fb.adapter,
            stream.cast(),
            fb.scratch.a_q8_u32.ptr,
            fb.scratch.a_scale.ptr,
            fb.scratch.a_sum_i32.ptr,
            &[gate_ptr, up_ptr],
            &[MG_INTER, MG_INTER],
            b,
            false,
        )?;
        let down_sip = lw
            .mlp_down
            .sign_in
            .as_ref()
            .map_or(0, Fitq2DeviceBuffer::device_ptr);
        let chunk_w = lw.mlp_down.rot_in.max(FITQ2_A8_BLOCK_1726_SSOT);
        {
            let mut gp = gate_ptr;
            let mut up = up_ptr;
            let mut sip = down_sip;
            let mut aqp = fb.scratch.a_q8_u32.ptr;
            let mut ascp = fb.scratch.a_scale.ptr;
            let mut asump = fb.scratch.a_sum_i32.ptr;
            let mut ic = MG_INTER as i32;
            let mut ri = lw.mlp_down.rot_in as i32;
            let mut sw_args: [*mut c_void; 8] = [
                (&mut gp as *mut CUdeviceptr).cast(),
                (&mut up as *mut CUdeviceptr).cast(),
                (&mut sip as *mut CUdeviceptr).cast(),
                (&mut aqp as *mut CUdeviceptr).cast(),
                (&mut ascp as *mut CUdeviceptr).cast(),
                (&mut asump as *mut CUdeviceptr).cast(),
                (&mut ic as *mut i32).cast(),
                (&mut ri as *mut i32).cast(),
            ];
            fb.adapter.launch_fitq2_kernel(
                stream.cast(),
                "fitq2_swiglu_f32_rht_quant_a8",
                ((MG_INTER / chunk_w) as u32, b as u32, 1),
                (256, 1, 1),
                0,
                &mut sw_args,
            )?;
        }
        lw.mlp_down.launch_with_prequant_a8(
            &fb.adapter,
            stream.cast(),
            fb.scratch.a_q8_u32.ptr,
            fb.scratch.a_scale.ptr,
            fb.scratch.a_sum_i32.ptr,
            branch_f32_ptr,
            b,
            MG_D,
            false,
        )?;
        let (next_ln_ptr, next_sip, next_ri) = if l + 1 < MG_LAYERS {
            let nl = &fb.layers[l + 1];
            (
                nl.input_ln.ptr,
                nl.qkvg.sign_in_ptr(),
                nl.qkvg.rot_in() as i32,
            )
        } else {
            (0, 0, 1)
        };
        let mut br = branch_f32_ptr;
        let mut pw = lw.post_ff_ln.ptr;
        let mut peps = MG_EPS_POST_NORM;
        let mut res = h_buf_ptr;
        let mut prw = next_ln_ptr;
        let mut preps = MG_EPS_NORM;
        let mut sip = next_sip;
        let mut aqp = fb.scratch.a_q8_u32.ptr;
        let mut ascp = fb.scratch.a_scale.ptr;
        let mut asump = fb.scratch.a_sum_i32.ptr;
        let mut dc = MG_D as i32;
        let mut ri = next_ri;
        let mut args: [*mut c_void; 12] = [
            (&mut br as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut peps as *mut f32).cast(),
            (&mut res as *mut CUdeviceptr).cast(),
            (&mut prw as *mut CUdeviceptr).cast(),
            (&mut preps as *mut f32).cast(),
            (&mut sip as *mut CUdeviceptr).cast(),
            (&mut aqp as *mut CUdeviceptr).cast(),
            (&mut ascp as *mut CUdeviceptr).cast(),
            (&mut asump as *mut CUdeviceptr).cast(),
            (&mut dc as *mut i32).cast(),
            (&mut ri as *mut i32).cast(),
        ];
        fb.adapter.launch_fitq2_kernel(
            stream.cast(),
            "fitq2_post_norm_res_add_prenorm_rht_quant_a8",
            (1, b as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }
}
