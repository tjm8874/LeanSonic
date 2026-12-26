//! Clean-room MIT Native Persistent Memory Module (`MemT` GDN-2) for `Inkling-2-Mini`
//! and shared portable `12.58 MB` `memory_state.safetensors` foundation (`#258`, `v2.2.0`).
//!
//! Architecture (Phase A — Inkling-2-Mini Live Sidecar):
//! - Attaches exclusively to the **8 logical Global Attention visits**:
//!   `5_p0, 11_p0, 17_p0, 11_p1, 17_p1, 11_p2, 17_p2, 23_p0`
//!   (engine slot indices `[5, 11, 17, 29, 35, 41, 47, 23]` out of 48 total visits).
//! - Reads from the `xq` AttnRes stream and injects directly before `o_proj.linear`.
//! - Writes from `(xk, xv)` via the exact Gated Delta Rule (`S <- S*decay + u*(val - u^T S)`),
//!   supporting 2-pass Sleep Consolidation (`commit` -> `commit_read`) and Stage-1 Neural Write-Gate
//!   (`probe_wg` -> `(wg_max, wg_mean)`).
//! - Portable `12.58 MB` `memory_state.safetensors` (`8 x [1, H, 128, 128]` FP32, `[dv, dk]` layout)
//!   is binary wire-compatible across restarts and devices.
//! - Zero external crates; strict `0-ULP` bypass when `--memt-sidecar` is not configured.

use core::ffi::c_void;
use std::ffi::CString;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::{
    ink2_memt_slot_for_engine_1274_ir, ink2_memt_smem_within_optin_1274_ir,
    ink2_memt_tensor_bytes_1274_ir,
};
use crate::generated_spec::{
    INK2_MEMT_D_SSOT, INK2_MEMT_HD_SSOT, INK2_MEMT_NUM_SLOTS_SSOT, INK2_MEMT_QH_SSOT,
    INK2_MEMT_QW_SSOT, INK2_MEMT_WRITE_SMEM_BYTES_SSOT, SM120_MAX_SMEM_PER_SM_BYTES,
    SM120_SYS_RESERVED_SMEM_BYTES,
};
use crate::safetensors::MappedSafeTensors;

const MEMT_CUDA_SRC: &str = include_str!("../../../kernels/inkling2_memt_sm120.cu");

/// Returns `inkling2_memt_sm120.cu` with `leansonic_verified.cuh` inlined after NVRTC typedefs (`#1520`).
#[inline]
pub fn ink2_memt_kernel_src_nvrtc() -> String {
    let verified = include_str!("../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    MEMT_CUDA_SRC
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified)
}

/// Number of Global Attention visits in Inkling-2-Mini's 48-visit looped schedule.
pub const MEMT_NUM_SLOTS: usize = INK2_MEMT_NUM_SLOTS_SSOT;
/// Model hidden width (`D = 2304`).
pub const MEMT_D: usize = INK2_MEMT_D_SSOT;
/// Query head count (`QH = 24`).
pub const MEMT_QH: usize = INK2_MEMT_QH_SSOT;
/// Head dimension (`HD = 128`).
pub const MEMT_HD: usize = INK2_MEMT_HD_SSOT;
/// Query projection width (`QH * HD = 3072`).
pub const MEMT_QW: usize = INK2_MEMT_QW_SSOT;
/// Dynamic shared memory bytes required by `ink2_memt_write_update_f32`:
/// `(128 * 129 + 128 * 3 + 4) * 4 = 67,600` bytes (`66.0 KiB < 99 KiB` SM120 limit).
pub const MEMT_WRITE_SMEM_BYTES: u32 = INK2_MEMT_WRITE_SMEM_BYTES_SSOT;

/// Canonical 8 logical Global Attention slot keys (shared with `tak633b/inkling2-mini-memt`).
pub const MEMT_SLOT_NAMES: [&str; MEMT_NUM_SLOTS] = [
    "5_p0", "11_p0", "17_p0", "11_p1", "17_p1", "11_p2", "17_p2", "23_p0",
];

/// Mapping from MemT slot index (`0..8`) to Inkling-2-Mini engine `slot_idx` (`0..48`).
/// Matches `Inkling2GpuEngine`: `s_idx < 24 => (il=s_idx, pass=0)`,
/// `24..36 => (il=6+(s_idx-24), pass=1)`, `36..48 => (il=6+(s_idx-36), pass=2)`.
pub const MEMT_ENGINE_SLOTS: [usize; MEMT_NUM_SLOTS] = [5, 11, 17, 29, 35, 41, 47, 23];

/// Map an Inkling-2-Mini engine `slot_idx` (`0..48`) to its MemT slot index (`0..8`), if global.
#[inline]
pub const fn memt_slot_for_engine_slot(engine_slot: usize) -> Option<usize> {
    let idx = ink2_memt_slot_for_engine_1274_ir(engine_slot as u64) as usize;
    if idx < MEMT_NUM_SLOTS {
        Some(idx)
    } else {
        None
    }
}

/// Active runtime mode of the MemT sidecar during a forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemTMode {
    /// Bypassed (`0-ULP` bit-identical to baseline).
    Off,
    /// Read from persistent state `S` and inject into Global Attention before `o_proj.linear`.
    Read,
    /// Pass 0 of commit: write `(xk, xv)` into `S` without reading.
    Commit,
    /// Pass 1..K-1 of Sleep Consolidation: read `S_{p-1}` while refining `S_{p-1} -> S_p`.
    CommitRead,
    /// Stage-1 Neural Write-Gate probe: compute per-token `sigmoid(mean(w))` from `xv`.
    ProbeWg,
}

/// Pure-Rust zero-dependency portable `memory_state.safetensors` container (`8 x [1, H, 128, 128]` FP32).
#[derive(Clone, Debug)]
pub struct MemTStateFile {
    pub mem_heads: usize,
    /// 8 state tensors, each `[mem_heads * 128 * 128]` FP32 in `[H, dv, dk]` layout.
    pub states: [Vec<f32>; MEMT_NUM_SLOTS],
}

impl MemTStateFile {
    pub fn zeros(mem_heads: usize) -> Self {
        let len = mem_heads * MEMT_HD * MEMT_HD;
        Self {
            mem_heads,
            states: std::array::from_fn(|_| vec![0.0f32; len]),
        }
    }

    /// Save all 8 slot states to a standard `.safetensors` file (`[1, H, 128, 128]`, dtype `F32`).
    /// Wire-compatible with `tak633b/inkling2-mini-memt` (`12.58 MB` for `H = 24`).
    pub fn save_safetensors(&self, path: &Path) -> Result<(), String> {
        let per_slot_elems = self.mem_heads * MEMT_HD * MEMT_HD;
        let per_slot_bytes = ink2_memt_tensor_bytes_1274_ir(self.mem_heads as u64, 4) as usize;
        debug_assert!(ink2_memt_smem_within_optin_1274_ir(
            MEMT_WRITE_SMEM_BYTES as u64,
            (SM120_MAX_SMEM_PER_SM_BYTES - SM120_SYS_RESERVED_SMEM_BYTES) as u64,
        ));

        let mut header = String::from("{");
        header.push_str("\"__metadata__\":{\"arch\":\"inkling2_loop_memt_v1\",\"format\":\"leansonic_memt_state_v1\",\"layout\":\"bhvk\",\"mem_heads\":\"");
        header.push_str(&self.mem_heads.to_string());
        header.push_str("\"}");

        for (i, name) in MEMT_SLOT_NAMES.iter().enumerate() {
            let start = i * per_slot_bytes;
            let end = start + per_slot_bytes;
            header.push_str(&format!(
                ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[1,{},128,128],\"data_offsets\":[{start},{end}]}}",
                self.mem_heads
            ));
        }
        header.push('}');

        let header_bytes = header.as_bytes();
        let header_len = header_bytes.len() as u64;
        let total_bytes = 8 + header_bytes.len() + MEMT_NUM_SLOTS * per_slot_bytes;

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        for slot in &self.states {
            if slot.len() != per_slot_elems {
                return Err(format!(
                    "MemT state slot length mismatch: expected {per_slot_elems}, got {}",
                    slot.len()
                ));
            }
            for &v in slot {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("create parent dir for MemT state {}: {e}", path.display())
                })?;
            }
        }
        let tmp_path = path.with_extension("safetensors.tmp");
        fs::write(&tmp_path, &out)
            .map_err(|e| format!("write MemT state tmp {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, path)
            .map_err(|e| format!("rename MemT state {}: {e}", path.display()))?;
        Ok(())
    }

    /// Load all 8 slot states from a `.safetensors` file (accepts `F32` or `BF16`,
    /// shapes `[1, H, 128, 128]` or `[H, 128, 128]`). Alignment-safe byte decoding.
    pub fn load_safetensors(path: &Path, expected_heads: Option<usize>) -> Result<Self, String> {
        let st = MappedSafeTensors::open(path)
            .map_err(|e| format!("open MemT state {}: {e}", path.display()))?;
        let mut detected_heads: Option<usize> = expected_heads;
        let mut states_vec: Vec<Vec<f32>> = Vec::with_capacity(MEMT_NUM_SLOTS);

        for name in MEMT_SLOT_NAMES {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("MemT state {} missing tensor `{name}`", path.display()))?;
            let h = match tv.shape {
                [1, h, 128, 128] | [h, 128, 128] => *h,
                other => {
                    return Err(format!(
                        "MemT state `{name}` unexpected shape {other:?} (expected [1, H, 128, 128] or [H, 128, 128])"
                    ));
                }
            };
            if let Some(eh) = detected_heads {
                if h != eh {
                    return Err(format!(
                        "MemT state `{name}` mem_heads mismatch: expected {eh}, got {h}"
                    ));
                }
            } else {
                detected_heads = Some(h);
            }
            let elems = h * MEMT_HD * MEMT_HD;
            let vals = match tv.dtype {
                "F32" => decode_f32_le(tv.data, elems, name)?,
                "BF16" => decode_bf16_le(tv.data, elems, name)?,
                other => {
                    return Err(format!(
                        "MemT state `{name}` unsupported dtype `{other}` (expected F32 or BF16)"
                    ));
                }
            };
            states_vec.push(vals);
        }

        let mem_heads = detected_heads.unwrap_or(MEMT_QH);
        let states: [Vec<f32>; MEMT_NUM_SLOTS] = states_vec
            .try_into()
            .map_err(|_| "MemT state slot count mismatch".to_string())?;
        Ok(Self { mem_heads, states })
    }
}

fn decode_f32_le(raw: &[u8], expected_elems: usize, name: &str) -> Result<Vec<f32>, String> {
    if raw.len() != expected_elems * 4 {
        return Err(format!(
            "tensor `{name}` F32 byte length mismatch: expected {}, got {}",
            expected_elems * 4,
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    let (chunks, _) = raw.as_chunks::<4>();
    for c in chunks {
        out.push(f32::from_le_bytes(*c));
    }
    Ok(out)
}

fn decode_bf16_le(raw: &[u8], expected_elems: usize, name: &str) -> Result<Vec<f32>, String> {
    if raw.len() != expected_elems * 2 {
        return Err(format!(
            "tensor `{name}` BF16 byte length mismatch: expected {}, got {}",
            expected_elems * 2,
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    let (chunks, _) = raw.as_chunks::<2>();
    for c in chunks {
        let bits = (u16::from_le_bytes(*c) as u32) << 16;
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}

struct MemTSlotWeightsGpu {
    read_proj: DeviceBuf,       // BF16 [3200, 2304]
    key_proj: DeviceBuf,        // BF16 [2*KW + 128, 2304]
    val_proj: DeviceBuf,        // BF16 [2*KW, 2304]
    f_down: DeviceBuf,          // BF16 [KW, 128]
    g_down: DeviceBuf,          // BF16 [3072, 128]
    decay_bias: DeviceBuf,      // F32  [KW]
    decay_scale_log: DeviceBuf, // F32  [H]
    norm_w: DeviceBuf,          // F32  [128]
}

struct MemTKernelFns {
    _module: CUmodule,
    rmsnorm_f32: CUfunction,
    bf16_gemm_f32: CUfunction,
    read_epilogue_f32: CUfunction,
    add_f32: CUfunction,
    write_update_f32: CUfunction,
    wg_prob_f32: CUfunction,
}

/// Full-GPU Inkling-2-Mini MemT Persistent Memory Sidecar (`294M` BF16 params, `12.58 MB` FP32 state).
pub struct Inkling2MemTSidecarGpu {
    ctx: Arc<CudaContextHandle>,
    fns: MemTKernelFns,
    pub mem_heads: usize,
    pub kw: usize,
    slots: [MemTSlotWeightsGpu; MEMT_NUM_SLOTS],
    /// Persistent memory state per slot: `[H, 128, 128]` FP32 (`[H, dv, dk]` layout).
    states: [DeviceBuf; MEMT_NUM_SLOTS],
    /// Whether any non-zero state has been loaded or committed.
    pub has_state: bool,
    /// Current runtime execution mode.
    pub mode: MemTMode,
    /// Optional commit hyperparameters (defaults: `max_decay = 1.0`, `max_head_norm = 0.0`).
    pub max_decay: f32,
    pub max_head_norm: f32,
    /// Scratch capacity in tokens (grows on demand for wide prefill/commit).
    scratch_cap: usize,
    /// `[3, cap, 2304]` FP32 RMSNorm'd `(xq, xk, xv)` scratch.
    d_x: DeviceBuf,
    /// `[cap, 3200]` FP32 `read_proj(xq)` scratch.
    d_qg: DeviceBuf,
    /// `[cap, 3072]` FP32 `g_down(g)` scratch.
    d_g_proj: DeviceBuf,
    /// `[cap, 3072]` FP32 `mem_out` scratch (injected into `attn_out` before `o_proj`).
    pub d_mem_out: DeviceBuf,
    /// `[cap, 2*KW + 128]` FP32 `key_proj(xk)` scratch.
    d_kbf: DeviceBuf,
    /// `[cap, 2*KW]` FP32 `val_proj(xv)` scratch.
    d_vw: DeviceBuf,
    /// `[cap, KW]` FP32 `f_down(f)` scratch.
    d_fd: DeviceBuf,
    /// `[8][cap]` FP32 per-slot Neural Write-Gate probabilities (`probe_wg`).
    d_wg_probs: [DeviceBuf; MEMT_NUM_SLOTS],
}

impl Inkling2MemTSidecarGpu {
    pub fn load(ctx: &Arc<CudaContextHandle>, sidecar_path: &Path) -> Result<Self, String> {
        let st = MappedSafeTensors::open(sidecar_path)
            .map_err(|e| format!("open MemT sidecar {}: {e}", sidecar_path.display()))?;

        // Infer `mem_heads` from `5_p0.decay_scale_log`.
        let first_scale_name = format!("{}.decay_scale_log", MEMT_SLOT_NAMES[0]);
        let first_scale_tv = st.get(&first_scale_name).ok_or_else(|| {
            format!(
                "MemT sidecar {} missing `{first_scale_name}`",
                sidecar_path.display()
            )
        })?;
        let mem_heads = match first_scale_tv.shape {
            [h] if *h > 0 && MEMT_QH.is_multiple_of(*h) => *h,
            other => {
                return Err(format!(
                    "MemT sidecar `{first_scale_name}` unexpected shape {other:?}"
                ));
            }
        };
        let kw = mem_heads * MEMT_HD;

        // Compile clean-room MIT SM120 CUDA kernels via NVRTC.
        let ptx = compile_cuda_to_ptx_nvrtc(&ink2_memt_kernel_src_nvrtc(), "compute_120")?;
        let mut module: CUmodule = std::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData(inkling2_memt)",
            )?;
        }
        let load_fn = |name: &str| -> Result<CUfunction, String> {
            let cname = CString::new(name).unwrap();
            let mut f: CUfunction = std::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, cname.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        let write_update_f32 = load_fn("ink2_memt_write_update_f32")?;
        // Opt-in 66 KiB dynamic shared memory on Blackwell/Hopper/Ampere (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8`).
        unsafe {
            check_cu(
                (ctx.api.cuFuncSetAttribute)(write_update_f32, 8, MEMT_WRITE_SMEM_BYTES as i32),
                "cuFuncSetAttribute(ink2_memt_write_update_f32, MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
        }
        let fns = MemTKernelFns {
            _module: module,
            rmsnorm_f32: load_fn("ink2_memt_rmsnorm_f32")?,
            bf16_gemm_f32: load_fn("ink2_memt_bf16_gemm_f32")?,
            read_epilogue_f32: load_fn("ink2_memt_read_epilogue_f32")?,
            add_f32: load_fn("ink2_memt_add_f32")?,
            write_update_f32,
            wg_prob_f32: load_fn("ink2_memt_wg_prob_f32")?,
        };

        let load_bf16 = |name: &str, expected_shape: &[usize]| -> Result<DeviceBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("MemT sidecar missing `{name}`"))?;
            if tv.shape != expected_shape {
                return Err(format!(
                    "MemT tensor `{name}` shape {:?} != expected {expected_shape:?}",
                    tv.shape
                ));
            }
            match tv.dtype {
                "BF16" => DeviceBuf::from_host_bytes(ctx, tv.data),
                "F32" => {
                    // Convert F32 -> BF16 on host if an FP32 checkpoint is provided.
                    let elems: usize = expected_shape.iter().product();
                    let vals = decode_f32_le(tv.data, elems, name)?;
                    let mut bf16_bytes = Vec::with_capacity(elems * 2);
                    for v in vals {
                        let u = (v.to_bits() >> 16) as u16;
                        bf16_bytes.extend_from_slice(&u.to_le_bytes());
                    }
                    DeviceBuf::from_host_bytes(ctx, &bf16_bytes)
                }
                other => Err(format!("MemT tensor `{name}` unsupported dtype `{other}`")),
            }
        };

        let load_f32 = |name: &str, expected_len: usize| -> Result<DeviceBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("MemT sidecar missing `{name}`"))?;
            if tv.shape != [expected_len] {
                return Err(format!(
                    "MemT tensor `{name}` shape {:?} != expected [{expected_len}]",
                    tv.shape
                ));
            }
            let vals = match tv.dtype {
                "F32" => decode_f32_le(tv.data, expected_len, name)?,
                "BF16" => decode_bf16_le(tv.data, expected_len, name)?,
                other => {
                    return Err(format!("MemT tensor `{name}` unsupported dtype `{other}`"));
                }
            };
            let mut bytes = Vec::with_capacity(expected_len * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            DeviceBuf::from_host_bytes(ctx, &bytes)
        };

        let mut slots_vec = Vec::with_capacity(MEMT_NUM_SLOTS);
        for slot_name in MEMT_SLOT_NAMES {
            slots_vec.push(MemTSlotWeightsGpu {
                read_proj: load_bf16(
                    &format!("{slot_name}.read_proj.weight"),
                    &[MEMT_QW + MEMT_HD, MEMT_D],
                )?,
                key_proj: load_bf16(
                    &format!("{slot_name}.key_proj.weight"),
                    &[2 * kw + MEMT_HD, MEMT_D],
                )?,
                val_proj: load_bf16(&format!("{slot_name}.val_proj.weight"), &[2 * kw, MEMT_D])?,
                f_down: load_bf16(&format!("{slot_name}.f_down.weight"), &[kw, MEMT_HD])?,
                g_down: load_bf16(&format!("{slot_name}.g_down.weight"), &[MEMT_QW, MEMT_HD])?,
                decay_bias: load_f32(&format!("{slot_name}.decay_bias"), kw)?,
                decay_scale_log: load_f32(&format!("{slot_name}.decay_scale_log"), mem_heads)?,
                norm_w: load_f32(&format!("{slot_name}.norm_w"), MEMT_HD)?,
            });
        }
        let slots: [MemTSlotWeightsGpu; MEMT_NUM_SLOTS] = slots_vec
            .try_into()
            .map_err(|_| "MemT slots array conversion failed".to_string())?;

        let state_bytes = mem_heads * MEMT_HD * MEMT_HD * 4;
        let mut states_vec = Vec::with_capacity(MEMT_NUM_SLOTS);
        for _ in 0..MEMT_NUM_SLOTS {
            states_vec.push(DeviceBuf::alloc_zeroed(ctx, state_bytes)?);
        }
        let states: [DeviceBuf; MEMT_NUM_SLOTS] = states_vec
            .try_into()
            .map_err(|_| "MemT states array conversion failed".to_string())?;

        let init_cap = 256usize;
        let d_x = DeviceBuf::alloc_zeroed(ctx, 3 * init_cap * MEMT_D * 4)?;
        let d_qg = DeviceBuf::alloc_zeroed(ctx, init_cap * (MEMT_QW + MEMT_HD) * 4)?;
        let d_g_proj = DeviceBuf::alloc_zeroed(ctx, init_cap * MEMT_QW * 4)?;
        let d_mem_out = DeviceBuf::alloc_zeroed(ctx, init_cap * MEMT_QW * 4)?;
        let d_kbf = DeviceBuf::alloc_zeroed(ctx, init_cap * (2 * kw + MEMT_HD) * 4)?;
        let d_vw = DeviceBuf::alloc_zeroed(ctx, init_cap * (2 * kw) * 4)?;
        let d_fd = DeviceBuf::alloc_zeroed(ctx, init_cap * kw * 4)?;
        let mut wg_vec = Vec::with_capacity(MEMT_NUM_SLOTS);
        for _ in 0..MEMT_NUM_SLOTS {
            wg_vec.push(DeviceBuf::alloc_zeroed(ctx, init_cap * 4)?);
        }
        let d_wg_probs: [DeviceBuf; MEMT_NUM_SLOTS] = wg_vec
            .try_into()
            .map_err(|_| "MemT wg_probs array conversion failed".to_string())?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            fns,
            mem_heads,
            kw,
            slots,
            states,
            has_state: false,
            mode: MemTMode::Off,
            max_decay: 1.0,
            max_head_norm: 0.0,
            scratch_cap: init_cap,
            d_x,
            d_qg,
            d_g_proj,
            d_mem_out,
            d_kbf,
            d_vw,
            d_fd,
            d_wg_probs,
        })
    }

    pub fn ensure_scratch(&mut self, b_len: usize) -> Result<(), String> {
        if b_len <= self.scratch_cap {
            return Ok(());
        }
        let new_cap = b_len.next_power_of_two().max(256);
        let kw = self.kw;
        self.d_x = DeviceBuf::alloc_zeroed(&self.ctx, 3 * new_cap * MEMT_D * 4)?;
        self.d_qg = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * (MEMT_QW + MEMT_HD) * 4)?;
        self.d_g_proj = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * MEMT_QW * 4)?;
        self.d_mem_out = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * MEMT_QW * 4)?;
        self.d_kbf = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * (2 * kw + MEMT_HD) * 4)?;
        self.d_vw = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * (2 * kw) * 4)?;
        self.d_fd = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * kw * 4)?;
        for buf in &mut self.d_wg_probs {
            *buf = DeviceBuf::alloc_zeroed(&self.ctx, new_cap * 4)?;
        }
        self.scratch_cap = new_cap;
        Ok(())
    }

    /// Zero all 8 persistent memory states (`12.58 MB`) on GPU.
    pub fn reset_state(&mut self) -> Result<(), String> {
        let state_bytes = self.mem_heads * MEMT_HD * MEMT_HD * 4;
        let zeros = vec![0u8; state_bytes];
        for st in &self.states {
            st.copy_from_host_bytes(&zeros)?;
        }
        self.ctx.sync_compute()?;
        self.has_state = false;
        Ok(())
    }

    /// Load a portable `memory_state.safetensors` file onto GPU.
    pub fn load_state_file(&mut self, path: &Path) -> Result<(), String> {
        let state_file = MemTStateFile::load_safetensors(path, Some(self.mem_heads))?;
        for (dst, src) in self.states.iter().zip(state_file.states.iter()) {
            let mut bytes = Vec::with_capacity(src.len() * 4);
            for &v in src {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            dst.copy_from_host_bytes(&bytes)?;
        }
        self.ctx.sync_compute()?;
        self.has_state = true;
        Ok(())
    }

    /// Save the current GPU persistent memory states to `memory_state.safetensors` (`12.58 MB`).
    pub fn save_state_file(&self, path: &Path) -> Result<(), String> {
        self.ctx.sync_compute()?;
        let per_slot_elems = self.mem_heads * MEMT_HD * MEMT_HD;
        let mut states_vec = Vec::with_capacity(MEMT_NUM_SLOTS);
        for st in &self.states {
            let mut host = vec![0.0f32; per_slot_elems];
            st.copy_to_host_f32(&mut host)?;
            states_vec.push(host);
        }
        let states: [Vec<f32>; MEMT_NUM_SLOTS] = states_vec
            .try_into()
            .map_err(|_| "MemT state export count mismatch".to_string())?;
        let sf = MemTStateFile {
            mem_heads: self.mem_heads,
            states,
        };
        sf.save_safetensors(path)
    }

    /// Export current GPU states to host `MemTStateFile` (useful for numeric parity tests).
    pub fn download_states(&self) -> Result<MemTStateFile, String> {
        self.ctx.sync_compute()?;
        let per_slot_elems = self.mem_heads * MEMT_HD * MEMT_HD;
        let mut states_vec = Vec::with_capacity(MEMT_NUM_SLOTS);
        for st in &self.states {
            let mut host = vec![0.0f32; per_slot_elems];
            st.copy_to_host_f32(&mut host)?;
            states_vec.push(host);
        }
        let states: [Vec<f32>; MEMT_NUM_SLOTS] = states_vec
            .try_into()
            .map_err(|_| "MemT state download count mismatch".to_string())?;
        Ok(MemTStateFile {
            mem_heads: self.mem_heads,
            states,
        })
    }

    /// Gate 3 Engine Numeric Parity: verify `ink2_memt_write_update_f32` and
    /// `ink2_memt_read_epilogue_f32` on GPU against exact CPU FP32 reference (`memt_write_head_cpu_ref`
    /// & `memt_read_head_cpu_ref`) using deterministic synthetic inputs. Returns `(max_state_diff, max_read_diff)`.
    pub fn verify_cuda_vs_cpu_parity(&self) -> Result<(f32, f32), String> {
        self.ctx.bind_current()?;
        let l_tok = 8usize;
        let h_cnt = self.mem_heads;
        let kw = self.kw;
        let kbf_stride = 2 * kw + MEMT_HD;
        let vw_stride = 2 * kw;

        let det = |i: usize, salt: usize| -> f32 {
            let x = ((i.wrapping_mul(2654435761) ^ salt.wrapping_mul(2246822519)) & 0xFFFF) as f32;
            (x / 32768.0) - 1.0
        };

        let kbf: Vec<f32> = (0..l_tok * kbf_stride).map(|i| det(i, 1) * 0.5).collect();
        let vw: Vec<f32> = (0..l_tok * vw_stride).map(|i| det(i, 2) * 0.5).collect();
        let fd: Vec<f32> = (0..l_tok * kw).map(|i| det(i, 3) * 0.3).collect();
        let decay_bias: Vec<f32> = (0..kw).map(|i| -2.0 + det(i, 4) * 0.5).collect();
        let decay_scale_log: Vec<f32> = (0..h_cnt).map(|i| det(i, 5) * 0.2).collect();
        let qg: Vec<f32> = (0..(MEMT_QW + MEMT_HD)).map(|i| det(i, 6) * 0.7).collect();
        let g_proj: Vec<f32> = (0..MEMT_QW).map(|i| det(i, 7) * 0.8).collect();
        let norm_w: Vec<f32> = (0..MEMT_HD).map(|i| 1.0 + det(i, 8) * 0.2).collect();

        let to_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };

        let d_kbf = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&kbf))?;
        let d_vw = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&vw))?;
        let d_fd = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&fd))?;
        let d_db = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&decay_bias))?;
        let d_dsl = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&decay_scale_log))?;
        let d_state = DeviceBuf::alloc_zeroed(&self.ctx, h_cnt * MEMT_HD * MEMT_HD * 4)?;
        let d_qg = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&qg))?;
        let d_gp = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&g_proj))?;
        let d_nw = DeviceBuf::from_host_bytes(&self.ctx, &to_bytes(&norm_w))?;
        let d_out = DeviceBuf::alloc_zeroed(&self.ctx, MEMT_QW * 4)?;

        let mut p_kbf = d_kbf.ptr;
        let mut p_vw = d_vw.ptr;
        let mut p_fd = d_fd.ptr;
        let mut p_db = d_db.ptr;
        let mut p_dsl = d_dsl.ptr;
        let mut p_st = d_state.ptr;
        let mut l_i32 = l_tok as i32;
        let mut mh_i32 = h_cnt as i32;
        let mut md = 1.0f32;
        let mut mhn = 64.0f32;
        let mut w_args: [*mut c_void; 10] = [
            (&mut p_kbf as *mut _) as *mut c_void,
            (&mut p_vw as *mut _) as *mut c_void,
            (&mut p_fd as *mut _) as *mut c_void,
            (&mut p_db as *mut _) as *mut c_void,
            (&mut p_dsl as *mut _) as *mut c_void,
            (&mut p_st as *mut _) as *mut c_void,
            (&mut l_i32 as *mut _) as *mut c_void,
            (&mut mh_i32 as *mut _) as *mut c_void,
            (&mut md as *mut _) as *mut c_void,
            (&mut mhn as *mut _) as *mut c_void,
        ];
        self.launch_fn(
            self.ctx.compute_stream,
            self.fns.write_update_f32,
            (h_cnt as u32, 1, 1),
            128,
            MEMT_WRITE_SMEM_BYTES,
            &mut w_args,
        )?;

        let mut p_qg = d_qg.ptr;
        let mut p_gp = d_gp.ptr;
        let mut p_st2 = d_state.ptr;
        let mut p_nw = d_nw.ptr;
        let mut p_mo = d_out.ptr;
        let mut qh_i32 = MEMT_QH as i32;
        let mut mh_i32_2 = h_cnt as i32;
        let mut qg_s = (MEMT_QW + MEMT_HD) as i32;
        let mut r_args: [*mut c_void; 8] = [
            (&mut p_qg as *mut _) as *mut c_void,
            (&mut p_gp as *mut _) as *mut c_void,
            (&mut p_st2 as *mut _) as *mut c_void,
            (&mut p_nw as *mut _) as *mut c_void,
            (&mut p_mo as *mut _) as *mut c_void,
            (&mut qh_i32 as *mut _) as *mut c_void,
            (&mut mh_i32_2 as *mut _) as *mut c_void,
            (&mut qg_s as *mut _) as *mut c_void,
        ];
        self.launch_fn(
            self.ctx.compute_stream,
            self.fns.read_epilogue_f32,
            (MEMT_QH as u32, 1, 1),
            128,
            0,
            &mut r_args,
        )?;
        self.ctx.sync_compute()?;

        let mut gpu_state = vec![0.0f32; h_cnt * MEMT_HD * MEMT_HD];
        d_state.copy_to_host_f32(&mut gpu_state)?;
        let mut gpu_read = vec![0.0f32; MEMT_QW];
        d_out.copy_to_host_f32(&mut gpu_read)?;

        let mut max_state_diff = 0.0f32;
        let mut cpu_states = vec![0.0f32; h_cnt * MEMT_HD * MEMT_HD];
        for h in 0..h_cnt {
            let mut k_seq = vec![0.0f32; l_tok * MEMT_HD];
            let mut b_seq = vec![0.0f32; l_tok * MEMT_HD];
            let mut v_seq = vec![0.0f32; l_tok * MEMT_HD];
            let mut w_seq = vec![0.0f32; l_tok * MEMT_HD];
            let mut fd_seq = vec![0.0f32; l_tok * MEMT_HD];
            for t in 0..l_tok {
                for j in 0..MEMT_HD {
                    k_seq[t * MEMT_HD + j] = kbf[t * kbf_stride + h * MEMT_HD + j];
                    b_seq[t * MEMT_HD + j] = kbf[t * kbf_stride + kw + h * MEMT_HD + j];
                    v_seq[t * MEMT_HD + j] = vw[t * vw_stride + h * MEMT_HD + j];
                    w_seq[t * MEMT_HD + j] = vw[t * vw_stride + kw + h * MEMT_HD + j];
                    fd_seq[t * MEMT_HD + j] = fd[t * kw + h * MEMT_HD + j];
                }
            }
            let st_slice = &mut cpu_states[h * MEMT_HD * MEMT_HD..(h + 1) * MEMT_HD * MEMT_HD];
            memt_write_head_cpu_ref(
                st_slice,
                &k_seq,
                &b_seq,
                &v_seq,
                &w_seq,
                &fd_seq,
                &decay_bias[h * MEMT_HD..(h + 1) * MEMT_HD],
                decay_scale_log[h],
                l_tok,
                1.0,
                64.0,
            );
            let gpu_slice = &gpu_state[h * MEMT_HD * MEMT_HD..(h + 1) * MEMT_HD * MEMT_HD];
            for (&a, &b) in st_slice.iter().zip(gpu_slice.iter()) {
                let d = (a - b).abs();
                if d > max_state_diff {
                    max_state_diff = d;
                }
            }
        }

        let mut max_read_diff = 0.0f32;
        let rep = MEMT_QH / h_cnt;
        for qh in 0..MEMT_QH {
            let st_h = qh / rep;
            let cpu_r = memt_read_head_cpu_ref(
                &qg[qh * MEMT_HD..(qh + 1) * MEMT_HD],
                &g_proj[qh * MEMT_HD..(qh + 1) * MEMT_HD],
                &cpu_states[st_h * MEMT_HD * MEMT_HD..(st_h + 1) * MEMT_HD * MEMT_HD],
                &norm_w,
            );
            for v in 0..MEMT_HD {
                let d = (cpu_r[v] - gpu_read[qh * MEMT_HD + v]).abs();
                if d > max_read_diff {
                    max_read_diff = d;
                }
            }
        }
        Ok((max_state_diff, max_read_diff))
    }

    /// Whether the current mode injects MemT read output into Global Attention `attn_out`.
    #[inline]
    pub fn reads_active(&self) -> bool {
        self.has_state && matches!(self.mode, MemTMode::Read | MemTMode::CommitRead)
    }

    fn launch_fn(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: u32,
        smem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block,
                    1,
                    1,
                    smem_bytes,
                    stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel(memt)",
            )
        }
    }

    /// Execute MemT pre-attention operations on Global Attention `attn_x_in` (`[3, b_len, 2304]`)
    /// BEFORE `attn_x_in` is overwritten by downstream attention scratch:
    /// - `Read`: computes `d_mem_out = block.read(xq, S)`.
    /// - `Commit`: updates `S <- block.write(xk, xv, S)`.
    /// - `CommitRead`: first computes `d_mem_out = block.read(xq, S_{p-1})` (if `has_state`),
    ///   then updates `S <- block.write(xk, xv, S_{p-1})` in-place.
    /// - `ProbeWg`: computes per-token `d_wg_probs[memt_idx] = sigmoid(mean(w(xv)))`.
    pub fn run_pre_attention(
        &self,
        stream: CUstream,
        memt_idx: usize,
        attn_x_in: CUdeviceptr,
        norms_packed: CUdeviceptr,
        b_len: usize,
    ) -> Result<(), String> {
        if self.mode == MemTMode::Off {
            return Ok(());
        }
        if b_len > self.scratch_cap {
            return Err(format!(
                "MemT scratch overflow: b_len={b_len} > scratch_cap={} (call ensure_scratch first)",
                self.scratch_cap
            ));
        }

        let b_u32 = b_len as u32;
        let b_i32 = b_len as i32;
        let slot = &self.slots[memt_idx];
        let state_ptr = self.states[memt_idx].ptr;

        // 1. Read path (`Read` or `CommitRead` when `has_state` is true).
        if self.reads_active() {
            // RMSNorm xq (src_c = 0 -> dst_c = 0 in d_x)
            let mut p_in = attn_x_in;
            let mut p_g = norms_packed;
            let mut p_out = self.d_x.ptr;
            let mut bi = b_i32;
            let mut c_off = 0i32;
            let mut args: [*mut c_void; 5] = [
                (&mut p_in as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut c_off as *mut _) as *mut c_void,
            ];
            self.launch_fn(
                stream,
                self.fns.rmsnorm_f32,
                (b_u32, 1, 1),
                256,
                0,
                &mut args,
            )?;

            // qg = xq @ read_proj.T  ([B, 2304] -> [B, 3200])
            let n_qg = (MEMT_QW + MEMT_HD) as i32;
            self.launch_bf16_gemm(
                stream,
                self.d_x.ptr,
                slot.read_proj.ptr,
                self.d_qg.ptr,
                b_len,
                n_qg,
                MEMT_D as i32,
                MEMT_D as i32,
                0,
                n_qg,
            )?;

            // g_proj = g @ g_down.T  ([B, 128] at col 3072 of d_qg -> [B, 3072])
            self.launch_bf16_gemm(
                stream,
                self.d_qg.ptr,
                slot.g_down.ptr,
                self.d_g_proj.ptr,
                b_len,
                MEMT_QW as i32,
                MEMT_HD as i32,
                n_qg,
                MEMT_QW as i32,
                MEMT_QW as i32,
            )?;

            // read_epilogue -> self.d_mem_out ([B, 3072])
            let mut p_qg = self.d_qg.ptr;
            let mut p_gp = self.d_g_proj.ptr;
            let mut p_st = state_ptr;
            let mut p_nw = slot.norm_w.ptr;
            let mut p_mo = self.d_mem_out.ptr;
            let mut qh_i32 = MEMT_QH as i32;
            let mut mh_i32 = self.mem_heads as i32;
            let mut qg_s = n_qg;
            let mut r_args: [*mut c_void; 8] = [
                (&mut p_qg as *mut _) as *mut c_void,
                (&mut p_gp as *mut _) as *mut c_void,
                (&mut p_st as *mut _) as *mut c_void,
                (&mut p_nw as *mut _) as *mut c_void,
                (&mut p_mo as *mut _) as *mut c_void,
                (&mut qh_i32 as *mut _) as *mut c_void,
                (&mut mh_i32 as *mut _) as *mut c_void,
                (&mut qg_s as *mut _) as *mut c_void,
            ];
            self.launch_fn(
                stream,
                self.fns.read_epilogue_f32,
                (MEMT_QH as u32, b_u32, 1),
                128,
                0,
                &mut r_args,
            )?;
        }

        // 2. Write path (`Commit` or `CommitRead`).
        if matches!(self.mode, MemTMode::Commit | MemTMode::CommitRead) {
            // RMSNorm xk, xv (src_c = 1, 2 -> dst_c = 0, 1 in d_x)
            let mut p_in = attn_x_in;
            let mut p_g = norms_packed;
            let mut p_out = self.d_x.ptr;
            let mut bi = b_i32;
            let mut c_off = 1i32;
            let mut args: [*mut c_void; 5] = [
                (&mut p_in as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut c_off as *mut _) as *mut c_void,
            ];
            self.launch_fn(
                stream,
                self.fns.rmsnorm_f32,
                (b_u32, 2, 1),
                256,
                0,
                &mut args,
            )?;

            let xk_ptr = self.d_x.ptr;
            let xv_ptr = self.d_x.ptr + (b_len * MEMT_D * 4) as u64;
            let n_kbf = (2 * self.kw + MEMT_HD) as i32;
            let n_vw = (2 * self.kw) as i32;
            let kw_i32 = self.kw as i32;

            // kbf = xk @ key_proj.T
            self.launch_bf16_gemm(
                stream,
                xk_ptr,
                slot.key_proj.ptr,
                self.d_kbf.ptr,
                b_len,
                n_kbf,
                MEMT_D as i32,
                MEMT_D as i32,
                0,
                n_kbf,
            )?;
            // vw = xv @ val_proj.T
            self.launch_bf16_gemm(
                stream,
                xv_ptr,
                slot.val_proj.ptr,
                self.d_vw.ptr,
                b_len,
                n_vw,
                MEMT_D as i32,
                MEMT_D as i32,
                0,
                n_vw,
            )?;
            // fd = f @ f_down.T  (f is at col 2*kw of d_kbf)
            self.launch_bf16_gemm(
                stream,
                self.d_kbf.ptr,
                slot.f_down.ptr,
                self.d_fd.ptr,
                b_len,
                kw_i32,
                MEMT_HD as i32,
                n_kbf,
                2 * kw_i32,
                kw_i32,
            )?;

            // Gated Delta Rule state update in conflict-free padded SMEM
            let mut p_kbf = self.d_kbf.ptr;
            let mut p_vw = self.d_vw.ptr;
            let mut p_fd = self.d_fd.ptr;
            let mut p_db = slot.decay_bias.ptr;
            let mut p_dsl = slot.decay_scale_log.ptr;
            let mut p_st = state_ptr;
            let mut l_i32 = b_i32;
            let mut mh_i32 = self.mem_heads as i32;
            let mut md = self.max_decay;
            let mut mhn = self.max_head_norm;
            let mut w_args: [*mut c_void; 10] = [
                (&mut p_kbf as *mut _) as *mut c_void,
                (&mut p_vw as *mut _) as *mut c_void,
                (&mut p_fd as *mut _) as *mut c_void,
                (&mut p_db as *mut _) as *mut c_void,
                (&mut p_dsl as *mut _) as *mut c_void,
                (&mut p_st as *mut _) as *mut c_void,
                (&mut l_i32 as *mut _) as *mut c_void,
                (&mut mh_i32 as *mut _) as *mut c_void,
                (&mut md as *mut _) as *mut c_void,
                (&mut mhn as *mut _) as *mut c_void,
            ];
            self.launch_fn(
                stream,
                self.fns.write_update_f32,
                (self.mem_heads as u32, 1, 1),
                128,
                MEMT_WRITE_SMEM_BYTES,
                &mut w_args,
            )?;
        }

        // 3. Stage-1 Neural Write-Gate probe (`ProbeWg`).
        if self.mode == MemTMode::ProbeWg {
            let mut p_in = attn_x_in;
            let mut p_g = norms_packed;
            let mut p_out = self.d_x.ptr;
            let mut bi = b_i32;
            let mut c_off = 2i32;
            let mut args: [*mut c_void; 5] = [
                (&mut p_in as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut c_off as *mut _) as *mut c_void,
            ];
            self.launch_fn(
                stream,
                self.fns.rmsnorm_f32,
                (b_u32, 1, 1),
                256,
                0,
                &mut args,
            )?;

            let n_vw = (2 * self.kw) as i32;
            self.launch_bf16_gemm(
                stream,
                self.d_x.ptr,
                slot.val_proj.ptr,
                self.d_vw.ptr,
                b_len,
                n_vw,
                MEMT_D as i32,
                MEMT_D as i32,
                0,
                n_vw,
            )?;

            let mut p_vw = self.d_vw.ptr;
            let mut p_wp = self.d_wg_probs[memt_idx].ptr;
            let mut kw_i32 = self.kw as i32;
            let mut wg_args: [*mut c_void; 3] = [
                (&mut p_vw as *mut _) as *mut c_void,
                (&mut p_wp as *mut _) as *mut c_void,
                (&mut kw_i32 as *mut _) as *mut c_void,
            ];
            self.launch_fn(
                stream,
                self.fns.wg_prob_f32,
                (b_u32, 1, 1),
                256,
                0,
                &mut wg_args,
            )?;
        }

        Ok(())
    }

    /// Add `d_mem_out` in-place to FP32 `attn_out_ptr` (`b_len * 3072` floats) right before `o_proj`.
    pub fn add_readout_to_attn_out(
        &self,
        stream: CUstream,
        attn_out_ptr: CUdeviceptr,
        b_len: usize,
    ) -> Result<(), String> {
        let n = (b_len * MEMT_QW) as i32;
        let mut p_dst = attn_out_ptr;
        let mut p_src = self.d_mem_out.ptr;
        let mut n_mut = n;
        let mut args: [*mut c_void; 3] = [
            (&mut p_dst as *mut _) as *mut c_void,
            (&mut p_src as *mut _) as *mut c_void,
            (&mut n_mut as *mut _) as *mut c_void,
        ];
        let grid_x = (n as u32).div_ceil(1024);
        self.launch_fn(stream, self.fns.add_f32, (grid_x, 1, 1), 256, 0, &mut args)
    }

    /// Download Stage-1 Neural Write-Gate probabilities from all 8 slots and compute `(wg_max, wg_mean)`
    /// over the slice `[pre_len .. pre_len + txt_len]` (exact match to `runtime_mlx.py:score_write_gate`).
    pub fn read_wg_scores(
        &self,
        b_len: usize,
        pre_len: usize,
        txt_len: usize,
    ) -> Result<(f32, f32), String> {
        self.ctx.sync_compute()?;
        let mut slot_probs = Vec::with_capacity(MEMT_NUM_SLOTS);
        for buf in &self.d_wg_probs {
            let mut host = vec![0.0f32; b_len];
            buf.copy_to_host_f32(&mut host)?;
            slot_probs.push(host);
        }
        let start = pre_len.min(b_len);
        let end = (pre_len + txt_len).min(b_len);
        let (lo, hi) = if end > start {
            (start, end)
        } else {
            (0, b_len)
        };
        if hi == lo {
            return Ok((0.0, 0.0));
        }
        let mut wg_max = 0.0f32;
        let mut wg_sum = 0.0f32;
        for t in lo..hi {
            let mut tok_sum = 0.0f32;
            for sp in &slot_probs {
                tok_sum += sp[t];
            }
            let tok_mean = tok_sum / (MEMT_NUM_SLOTS as f32);
            if tok_mean > wg_max {
                wg_max = tok_mean;
            }
            wg_sum += tok_mean;
        }
        Ok((wg_max, wg_sum / ((hi - lo) as f32)))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_gemm(
        &self,
        stream: CUstream,
        x_base: CUdeviceptr,
        w_bf16: CUdeviceptr,
        y_base: CUdeviceptr,
        b_len: usize,
        n: i32,
        k: i32,
        x_stride: i32,
        x_col_off: i32,
        y_stride: i32,
    ) -> Result<(), String> {
        let mut px = x_base;
        let mut pw = w_bf16;
        let mut py = y_base;
        let mut n_m = n;
        let mut k_m = k;
        let mut xs = x_stride;
        let mut xco = x_col_off;
        let mut ys = y_stride;
        let mut args: [*mut c_void; 8] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pw as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut n_m as *mut _) as *mut c_void,
            (&mut k_m as *mut _) as *mut c_void,
            (&mut xs as *mut _) as *mut c_void,
            (&mut xco as *mut _) as *mut c_void,
            (&mut ys as *mut _) as *mut c_void,
        ];
        let grid_x = (n as u32).div_ceil(8);
        self.launch_fn(
            stream,
            self.fns.bf16_gemm_f32,
            (grid_x, b_len as u32, 1),
            256,
            0,
            &mut args,
        )
    }
}

/// Pure-CPU FP32 reference of the Gated Delta Rule (`S[v, k]`) for unit testing and parity verification.
#[allow(clippy::too_many_arguments)]
pub fn memt_write_head_cpu_ref(
    state: &mut [f32], // [128 * 128] ([dv, dk])
    k_seq: &[f32],     // [L * 128]
    b_seq: &[f32],     // [L * 128]
    v_seq: &[f32],     // [L * 128]
    w_seq: &[f32],     // [L * 128]
    fd_seq: &[f32],    // [L * 128]
    decay_bias: &[f32],
    decay_scale_log: f32,
    l_tokens: usize,
    max_decay: f32,
    max_head_norm: f32,
) {
    let dscale = decay_scale_log.exp();
    let mut u = [0.0f32; MEMT_HD];
    let mut val = [0.0f32; MEMT_HD];
    let mut dec = [0.0f32; MEMT_HD];

    for t in 0..l_tokens {
        let base = t * MEMT_HD;
        let mut k_sq = 0.0f32;
        for j in 0..MEMT_HD {
            let kv = k_seq[base + j];
            k_sq += kv * kv;
        }
        let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();
        for j in 0..MEMT_HD {
            let bv = b_seq[base + j];
            let logsig_b = if bv >= 0.0 {
                -((-bv).exp().ln_1p())
            } else {
                bv - (bv.exp().ln_1p())
            };
            u[j] = (k_seq[base + j] * k_inv) * (0.5 * logsig_b).exp();
            val[j] = (1.0f32 / (1.0f32 + (-w_seq[base + j]).exp())) * v_seq[base + j];
            let x = fd_seq[base + j] + decay_bias[j];
            let sp = if x > 20.0 {
                x
            } else if x < -20.0 {
                x.exp()
            } else {
                x.exp().ln_1p()
            };
            let mut d = (-dscale * sp).exp();
            if max_decay < 1.0 {
                d = d.min(max_decay);
            }
            dec[j] = d;
        }
        for v in 0..MEMT_HD {
            let row = &mut state[v * MEMT_HD..(v + 1) * MEMT_HD];
            let mut erase = 0.0f32;
            for k in 0..MEMT_HD {
                row[k] *= dec[k];
                erase += u[k] * row[k];
            }
            let delta = val[v] - erase;
            for k in 0..MEMT_HD {
                row[k] += u[k] * delta;
            }
        }
    }

    if max_head_norm > 0.0 {
        let sq: f32 = state.iter().map(|&x| x * x).sum();
        let scale = (max_head_norm / (sq + 1e-6f32).sqrt()).min(1.0);
        for x in state.iter_mut() {
            *x *= scale;
        }
    }
}

/// Pure-CPU FP32 reference of MemT single-head readout for unit testing and parity verification.
pub fn memt_read_head_cpu_ref(
    q: &[f32],      // [128]
    g_proj: &[f32], // [128]
    state: &[f32],  // [128 * 128] ([dv, dk])
    norm_w: &[f32], // [128]
) -> [f32; MEMT_HD] {
    let q_sq: f32 = q.iter().map(|&x| x * x).sum();
    let q_inv = 1.0f32 / (q_sq + 1e-6f32).sqrt();
    let mut qn = [0.0f32; MEMT_HD];
    for k in 0..MEMT_HD {
        qn[k] = q[k] * q_inv;
    }
    let inv_sqrt = 1.0f32 / (MEMT_HD as f32).sqrt();
    let mut r = [0.0f32; MEMT_HD];
    let mut r_sq = 0.0f32;
    for v in 0..MEMT_HD {
        let mut dot = 0.0f32;
        for k in 0..MEMT_HD {
            dot += qn[k] * state[v * MEMT_HD + k];
        }
        r[v] = dot * inv_sqrt;
        r_sq += r[v] * r[v];
    }
    let r_inv = 1.0f32 / (r_sq / (MEMT_HD as f32) + 1e-6f32).sqrt();
    let mut out = [0.0f32; MEMT_HD];
    for v in 0..MEMT_HD {
        let rn = r[v] * r_inv * norm_w[v];
        let gt = g_proj[v];
        let gate = gt / (1.0f32 + (-gt).exp());
        out[v] = rn * 2.0f32 * (gate * 0.5f32).tanh();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memt_slot_mapping_is_bijective_over_global_8() {
        let mut seen = [false; MEMT_NUM_SLOTS];
        let mut count = 0usize;
        for engine_slot in 0..48 {
            if let Some(m) = memt_slot_for_engine_slot(engine_slot) {
                assert!(!seen[m], "duplicate MemT slot {m}");
                seen[m] = true;
                assert_eq!(MEMT_ENGINE_SLOTS[m], engine_slot);
                count += 1;
            }
        }
        assert_eq!(count, MEMT_NUM_SLOTS);
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn memt_state_file_roundtrip_exact_12_58mb() {
        let mut sf = MemTStateFile::zeros(24);
        for (si, slot) in sf.states.iter_mut().enumerate() {
            let last = slot.len() - 1;
            slot[0] = (si as f32) + 0.25;
            slot[last] = -((si as f32) + 0.5);
        }
        let tmp = std::env::temp_dir().join("leansonic_memt_state_roundtrip_test.safetensors");
        sf.save_safetensors(&tmp).expect("save state");
        let meta = fs::metadata(&tmp).expect("metadata");
        // 8 * 24 * 128 * 128 * 4 = 12,582,912 payload bytes + JSON header (~1 KB)
        assert!(meta.len() > 12_582_912 && meta.len() < 12_586_000);

        let loaded = MemTStateFile::load_safetensors(&tmp, Some(24)).expect("load state");
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.mem_heads, 24);
        for si in 0..MEMT_NUM_SLOTS {
            assert_eq!(loaded.states[si][0], sf.states[si][0]);
            assert_eq!(
                loaded.states[si][loaded.states[si].len() - 1],
                sf.states[si][sf.states[si].len() - 1]
            );
        }
    }

    #[test]
    fn memt_cpu_ref_write_read_associative_recall() {
        // Store a clean key-value pair and verify read recovers the value direction.
        let mut state = vec![0.0f32; MEMT_HD * MEMT_HD];
        let mut k = vec![0.0f32; MEMT_HD];
        let mut v = vec![0.0f32; MEMT_HD];
        k[3] = 1.0;
        v[7] = 2.0;
        let b = vec![8.0f32; MEMT_HD]; // sigmoid(8) ~ 1.0 -> strong write
        let w = vec![8.0f32; MEMT_HD];
        let fd = vec![-10.0f32; MEMT_HD];
        let db = vec![-10.0f32; MEMT_HD];
        memt_write_head_cpu_ref(&mut state, &k, &b, &v, &w, &fd, &db, 0.0, 1, 1.0, 0.0);

        let g_proj = vec![4.0f32; MEMT_HD];
        let norm_w = vec![1.0f32; MEMT_HD];
        let out = memt_read_head_cpu_ref(&k, &g_proj, &state, &norm_w);
        assert!(
            out[7] > 1.0,
            "expected strong recall on dim 7, got {}",
            out[7]
        );
        assert!(
            out[0].abs() < 1e-4,
            "expected near-zero noise on dim 0, got {}",
            out[0]
        );
    }
}
