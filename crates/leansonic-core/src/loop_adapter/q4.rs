//! Native `Looped-Qwen4-35B-A3B` Open-Channel Pure-Recurrence Adapter (`v2.11.0`, Issue `#522`).
//!
//! Clean-room support for `sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT`, `mlx_serve_looped_qwen4_exp_v1`
//! `mlx/default_t{2,3}` & `sushi/default_t{2,3}`) across all three `Qwen4-35B-A3B` quantization backends
//! (`Official FP8`, `NVFP4`, and `FLIST 3.0 bpw`):
//! - Loops middle 16 layers (`L12..27` = `4 × [3 GDN + 1 QSA]`) for `T ∈ {1, 2, 3}` passes while
//!   Prelude `L0..11` (incl. Layer-1 PLE) and Coda `L28..39` execute once.
//! - Keeps `HCWorkspaceEntry` (`s_hat_mode = "rms_match"`, `delta_rms_match`) and the 4 QSA-boundary
//!   `HCCrossPassMixers` (`[15, 19, 23, 27]`, `mixer_source = "core_exit"`) in BF16/FP32 (`~23.4 MB`).
//! - Isolates Pass-1 (`slots 40..55`) and Pass-2 (`slots 56..71`) GDN recurrent/conv & QSA KV/indexer
//!   states (`Qwen4LoopedAdapter.lean`: `q4_t3_state_slot_injective`), with strict `0-ULP` bypass at `T = 1`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cuda_ffi::{check_cu, CudaContextHandle, DeviceBuf};
use crate::generated_low_ir::{
    q4_loop_clamp_passes_1259_ir, q4_loop_clear_blocks_active_1259_ir,
    q4_loop_extra_pass_count_1259_ir, q4_loop_hc_dim_valid_1259_ir, q4_loop_is_qsa_layer_1259_ir,
    q4_loop_kv_bytes_1259_ir, q4_loop_kv_scale_active_1259_ir, q4_loop_kv_scale_bytes_1259_ir,
    q4_loop_mixer_slot_1259_ir, q4_loop_pass_idx_1259_ir, q4_loop_physical_layer_1259_ir,
    q4_loop_prefill_cap_needed_1259_ir, q4_loop_resolve_auto_1259_ir, q4_loop_state_slot_1259_ir,
    q4_loop_step_count_1259_ir, q4_loop_supports_t3_1259_ir,
};
use crate::generated_spec::{
    Q4_LOOP_CORE_END_SSOT, Q4_LOOP_CORE_LEN_SSOT, Q4_LOOP_CORE_START_SSOT, Q4_LOOP_D_SSOT,
    Q4_LOOP_HC_COUNT_SSOT, Q4_LOOP_HC_D_SSOT, Q4_LOOP_PF_CHUNK_CAP_SSOT, Q4_LOOP_RANK_SSOT,
    Q4_LOOP_TOTAL_LAYERS_SSOT,
};
use crate::safetensors::MappedSafeTensors;

pub const Q4_LOOP_TOTAL_LAYERS: usize = Q4_LOOP_TOTAL_LAYERS_SSOT;
pub const Q4_LOOP_CORE_START: usize = Q4_LOOP_CORE_START_SSOT;
pub const Q4_LOOP_CORE_END: usize = Q4_LOOP_CORE_END_SSOT;
pub const Q4_LOOP_CORE_LEN: usize = Q4_LOOP_CORE_LEN_SSOT;
pub const Q4_LOOP_HC_COUNT: usize = Q4_LOOP_HC_COUNT_SSOT;
pub const Q4_LOOP_D: usize = Q4_LOOP_D_SSOT;
pub const Q4_LOOP_HC_D: usize = Q4_LOOP_HC_D_SSOT;
pub const Q4_LOOP_RANK: usize = Q4_LOOP_RANK_SSOT;
pub const Q4_LOOP_MIXER_LAYERS: [usize; 4] = [15, 19, 23, 27];
pub const Q4_LOOP_PF_CHUNK_CAP: usize = Q4_LOOP_PF_CHUNK_CAP_SSOT;

/// Runtime pass selection policy (`--loop-passes` / `--loops` / `LEANSONIC_LOOP_PASSES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LoopPassesMode {
    /// Bypass loop (`40` layers, `0-ULP` identical to base model).
    One,
    /// Force `T = 2` passes (`56` effective layer visits).
    Two,
    /// Force `T = 3` passes (`72` effective layer visits).
    Three,
    /// `adapter.num_passes` (`2` or `3`) when thinking is enabled, `1` when thinking is disabled.
    Auto,
    /// Adaptive halting (`#456` extended to `T ∈ {1, 2, 3}`).
    Adaptive,
}

impl Qwen4LoopPassesMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "off" | "bypass" => Ok(Self::One),
            "2" => Ok(Self::Two),
            "3" => Ok(Self::Three),
            "auto" | "" => Ok(Self::Auto),
            "adaptive" => Ok(Self::Adaptive),
            other => Err(format!(
                "invalid loop_passes '{other}': expected one of 1, 2, 3, auto, adaptive"
            )),
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var("LEANSONIC_LOOP_PASSES") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Auto),
        }
    }

    #[inline]
    pub fn resolve(self, thinking_enabled: bool, adapter_num_passes: u32) -> Result<u32, String> {
        let cap = q4_loop_clamp_passes_1259_ir(adapter_num_passes as u64) as u32;
        match self {
            Self::One => Ok(1),
            Self::Two => Ok(2),
            Self::Three => {
                if !q4_loop_supports_t3_1259_ir(adapter_num_passes as u64) {
                    Err(format!(
                        "loop_passes=3 requested, but loaded adapter only has num_passes={adapter_num_passes} (use default_t3)"
                    ))
                } else {
                    Ok(3)
                }
            }
            Self::Auto | Self::Adaptive => {
                Ok(q4_loop_resolve_auto_1259_ir(thinking_enabled, cap as u64) as u32)
            }
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::One => "1",
            Self::Two => "2",
            Self::Three => "3",
            Self::Auto => "auto",
            Self::Adaptive => "adaptive",
        }
    }
}

/// One step in the `40` (`T=1`), `56` (`T=2`), or `72` (`T=3`) layer execution schedule.
/// Mirrors `Qwen4LoopedAdapter.lean` (`q4LoopPhysicalLayer`, `q4LoopStateSlot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4LoopScheduleStep {
    pub step_idx: usize,
    pub physical_layer: usize,
    pub pass_idx: u8,
    pub state_slot: usize,
}

/// Build a single-pass (`T=1`) linear schedule for arbitrary `num_layers` (e.g., `48` for `Agnes-3.1-Flash`).
pub fn build_q4_linear_schedule(num_layers: usize) -> Vec<Q4LoopScheduleStep> {
    (0..num_layers)
        .map(|l| Q4LoopScheduleStep {
            step_idx: l,
            physical_layer: l,
            pass_idx: 0,
            state_slot: l,
        })
        .collect()
}

/// Build the canonical `Qwen4` execution schedule for `passes ∈ {1, 2, 3}`.
/// Directly driven by Lean 4 `LowRustIR` (`ir_q4_loop_matches_proof_1259`).
pub fn build_q4_loop_schedule(passes: u32) -> Vec<Q4LoopScheduleStep> {
    let p = passes as u64;
    let total_steps = q4_loop_step_count_1259_ir(p) as usize;
    let mut steps = Vec::with_capacity(total_steps);
    for step_idx in 0..q4_loop_step_count_1259_ir(p) as usize {
        let s = step_idx as u64;
        steps.push(Q4LoopScheduleStep {
            step_idx,
            physical_layer: q4_loop_physical_layer_1259_ir(p, s) as usize,
            pass_idx: q4_loop_pass_idx_1259_ir(p, s) as u8,
            state_slot: q4_loop_state_slot_1259_ir(p, s) as usize,
        });
    }
    steps
}

#[inline]
pub const fn q4_mixer_slot_index(physical_layer: usize) -> Option<usize> {
    let slot = q4_loop_mixer_slot_1259_ir(physical_layer as u64) as usize;
    if slot < Q4_LOOP_MIXER_LAYERS.len() {
        Some(slot)
    } else {
        None
    }
}

pub(crate) struct Q4LoopEntrySharedGpu {
    pub(crate) norm_s_eff: DeviceBuf, // F32 [8192] (`1 + w` folded)
    pub(crate) norm_a_eff: DeviceBuf, // F32 [8192] (`1 + w` folded)
    pub(crate) entry_a: DeviceBuf,    // BF16 [128, 16384] (transposed from `entry_a_t`)
    pub(crate) entry_b_t: DeviceBuf,  // BF16 [128, 8192] (native coalesced layout)
}

pub(crate) struct Q4LoopMixerSharedGpu {
    pub(crate) norm_w_eff: DeviceBuf, // F32 [8192] (`1 + w` folded)
    pub(crate) mix_a: DeviceBuf,      // BF16 [128, 8192] (transposed from `mix_a_t`)
    pub(crate) mix_b_t: DeviceBuf,    // BF16 [128, 8192] (native coalesced layout)
}

pub(crate) struct Q4LoopPassGatesGpu {
    pub(crate) entry_gs: DeviceBuf,         // F32 [8192]
    pub(crate) entry_gm: DeviceBuf,         // F32 [8192]
    pub(crate) mixer_opd: [DeviceBuf; 4],   // F32 [8192] for `[15, 19, 23, 27]`
    pub(crate) mixer_gamma: [DeviceBuf; 4], // F32 [8192] for `[15, 19, 23, 27]`
}

pub(crate) enum Q4LoopCoreStateGpu {
    Gdn {
        conv_state: DeviceBuf, // F32 [4, 8192]
        ssm_state: DeviceBuf,  // F32 [32, 128, 128]
    },
    Qsa {
        k_cache: DeviceBuf,
        v_cache: DeviceBuf,
        k_scales: Option<DeviceBuf>,
        v_scales: Option<DeviceBuf>,
        idx_raw_k_ring: DeviceBuf,
        idx_block_k: DeviceBuf,
    },
}

pub(crate) struct Q4LoopExtraPassStateGpu {
    pub(crate) core_states: Vec<Q4LoopCoreStateGpu>, // len = 16 (`L12..27`)
}

pub(crate) struct Q4LoopBatchScratchGpu {
    pub(crate) cap_b: usize,
    pub(crate) anchor: DeviceBuf, // F32 [B, 8192]
    pub(crate) m_prev: DeviceBuf, // F32 [B, 8192]
    pub(crate) cat: DeviceBuf,    // F32 [B, 16384]
    pub(crate) s_hat: DeviceBuf,  // F32 [B, 8192]
    pub(crate) rms_a: DeviceBuf,  // F32 [B, 4]
    pub(crate) u: DeviceBuf,      // F32 [B, 8192]
    pub(crate) mid128: DeviceBuf, // F32 [B, 128]
}

impl Q4LoopBatchScratchGpu {
    pub(crate) fn alloc(ctx: &Arc<CudaContextHandle>, b: usize) -> Result<Self, String> {
        Ok(Self {
            cap_b: b,
            anchor: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_HC_D_SSOT * 4)?,
            m_prev: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_HC_D_SSOT * 4)?,
            cat: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_HC_D_SSOT * 2 * 4)?,
            s_hat: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_HC_D_SSOT * 4)?,
            rms_a: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_HC_COUNT_SSOT * 4)?,
            u: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_HC_D_SSOT * 4)?,
            mid128: DeviceBuf::alloc_zeroed(ctx, b * Q4_LOOP_RANK_SSOT * 4)?,
        })
    }
}

pub(crate) struct Qwen4LoopAdapterGpu {
    pub(crate) sha256: String,
    pub(crate) num_passes: u32,
    pub(crate) delta_rms_match: bool,
    pub(crate) mode: Qwen4LoopPassesMode,
    pub(crate) active_passes: u32,
    pub(crate) entry: Q4LoopEntrySharedGpu,
    pub(crate) mixers: [Q4LoopMixerSharedGpu; 4],
    pub(crate) pass_gates: Vec<Q4LoopPassGatesGpu>, // index 0 = Pass 1, index 1 = Pass 2
    pub(crate) extra_passes: Vec<Q4LoopExtraPassStateGpu>, // index 0 = Pass 1, index 1 = Pass 2
    pub(crate) decode_scratch: Q4LoopBatchScratchGpu, // B = 1
    pub(crate) prefill_scratch: Option<Q4LoopBatchScratchGpu>,
}

fn resolve_q4_adapter_files(path: &Path) -> Result<(PathBuf, Option<PathBuf>), String> {
    if path.is_file() {
        let json = path.parent().and_then(|dir| {
            let cand = dir.join("loop_adapter_mlx.json");
            cand.is_file().then_some(cand)
        });
        return Ok((path.to_path_buf(), json));
    }
    if path.is_dir() {
        for name in [
            "loop_adapter_mlx.safetensors",
            "loop_adapter_sushi.safetensors",
            "loop_adapter.safetensors",
        ] {
            let cand = path.join(name);
            if cand.is_file() {
                let json = path.join("loop_adapter_mlx.json");
                return Ok((cand, json.is_file().then_some(json)));
            }
        }
        return Err(format!(
            "no loop_adapter*.safetensors found in {}",
            path.display()
        ));
    }
    Err(format!(
        "Qwen4 loop adapter path does not exist: {}",
        path.display()
    ))
}

fn parse_json_bool(txt: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let idx = txt.find(&pat)?;
    let rest = txt[idx + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_json_u32(txt: &str, key: &str) -> Option<u32> {
    let pat = format!("\"{key}\"");
    let idx = txt.find(&pat)?;
    let rest = txt[idx + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn parse_json_str(txt: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let idx = txt.find(&pat)?;
    let rest = txt[idx + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    use std::io::Read;
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut f = fs::File::open(path)
        .map_err(|e| format!("failed to open {} for SHA-256: {e}", path.display()))?;
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut total_bytes: u64 = 0;
    let mut rem = [0u8; 64];
    let mut rem_len = 0usize;
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read error: {e}"))?;
        if n == 0 {
            break;
        }
        total_bytes += n as u64;
        let mut s = &buf[..n];
        if rem_len > 0 {
            let take = (64 - rem_len).min(s.len());
            rem[rem_len..rem_len + take].copy_from_slice(&s[..take]);
            rem_len += take;
            s = &s[take..];
            if rem_len == 64 {
                compress(&mut h, &rem);
                rem_len = 0;
            }
        }
        while s.len() >= 64 {
            let blk: &[u8; 64] = s[..64].try_into().unwrap();
            compress(&mut h, blk);
            s = &s[64..];
        }
        if !s.is_empty() {
            rem[..s.len()].copy_from_slice(s);
            rem_len = s.len();
        }
    }
    let mut tail = Vec::with_capacity(128);
    tail.extend_from_slice(&rem[..rem_len]);
    tail.push(0x80);
    while (tail.len() + 8) % 64 != 0 {
        tail.push(0);
    }
    tail.extend_from_slice(&(total_bytes * 8).to_be_bytes());
    for blk in tail.as_chunks::<64>().0 {
        compress(&mut h, blk);
    }
    let mut out = String::with_capacity(64);
    for w in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{w:08x}");
    }
    Ok(out)
}

fn read_f32_vec_8192(st: &MappedSafeTensors, name: &str) -> Result<Vec<f32>, String> {
    let tv = st
        .get(name)
        .ok_or_else(|| format!("Qwen4 loop adapter missing tensor '{name}'"))?;
    let n_elem: usize = tv.shape.iter().product();
    if !q4_loop_hc_dim_valid_1259_ir(n_elem as u64) {
        return Err(format!(
            "tensor '{name}' has shape {:?} ({n_elem} elems), expected {Q4_LOOP_HC_D_SSOT}",
            tv.shape
        ));
    }
    match tv.dtype {
        "F32" => Ok(tv
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        "BF16" => Ok(tv
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16))
            .collect()),
        other => Err(format!("unsupported dtype {other} for '{name}'")),
    }
}

fn upload_f32(ctx: &Arc<CudaContextHandle>, vals: &[f32]) -> Result<DeviceBuf, String> {
    let bytes = unsafe {
        core::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), core::mem::size_of_val(vals))
    };
    DeviceBuf::from_host_bytes(ctx, bytes)
}

fn upload_norm_eff(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    name: &str,
) -> Result<DeviceBuf, String> {
    let mut vals = read_f32_vec_8192(st, name)?;
    let mean_abs: f32 = vals.iter().map(|v| v.abs()).sum::<f32>() / (vals.len() as f32);
    // `Qwen4MoeRMSNorm` stores zero-centered `weight` (`effective = 1.0 + weight`).
    if mean_abs < 0.25 {
        for v in &mut vals {
            *v += 1.0f32;
        }
    }
    upload_f32(ctx, &vals)
}

fn upload_bf16_matrix_a_transposed(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    name_t: &str,
    name_plain: &str,
    in_dim: usize,
) -> Result<DeviceBuf, String> {
    if let Some(tv) = st.get(name_t) {
        if tv.dtype != "BF16" || tv.shape != [in_dim, Q4_LOOP_RANK_SSOT] {
            return Err(format!(
                "unexpected '{name_t}' dtype={} shape={:?}",
                tv.dtype, tv.shape
            ));
        }
        let mut dst = vec![0u16; Q4_LOOP_RANK_SSOT * in_dim];
        for i in 0..in_dim {
            let row_off = i * Q4_LOOP_RANK_SSOT * 2;
            for r in 0..Q4_LOOP_RANK_SSOT {
                let u =
                    u16::from_le_bytes([tv.data[row_off + r * 2], tv.data[row_off + r * 2 + 1]]);
                dst[r * in_dim + i] = u;
            }
        }
        let bytes =
            unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), dst.len() * 2) };
        return DeviceBuf::from_host_bytes(ctx, bytes);
    }
    let tv = st
        .get(name_plain)
        .ok_or_else(|| format!("missing '{name_t}' or '{name_plain}'"))?;
    if tv.shape != [Q4_LOOP_RANK_SSOT, in_dim] {
        return Err(format!("unexpected '{name_plain}' shape={:?}", tv.shape));
    }
    match tv.dtype {
        "BF16" => DeviceBuf::from_host_bytes(ctx, tv.data),
        "F32" => {
            let u16s: Vec<u16> = tv
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| {
                    let bits = u32::from_le_bytes(c);
                    let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
                    (bits.wrapping_add(rounding) >> 16) as u16
                })
                .collect();
            let bytes =
                unsafe { core::slice::from_raw_parts(u16s.as_ptr().cast::<u8>(), u16s.len() * 2) };
            DeviceBuf::from_host_bytes(ctx, bytes)
        }
        other => Err(format!("unsupported dtype {other} for '{name_plain}'")),
    }
}

fn upload_bf16_matrix_b_t(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    name_t: &str,
) -> Result<DeviceBuf, String> {
    let tv = st
        .get(name_t)
        .ok_or_else(|| format!("missing '{name_t}'"))?;
    if tv.dtype != "BF16" || tv.shape != [Q4_LOOP_RANK_SSOT, Q4_LOOP_HC_D_SSOT] {
        return Err(format!(
            "unexpected '{name_t}' dtype={} shape={:?}",
            tv.dtype, tv.shape
        ));
    }
    DeviceBuf::from_host_bytes(ctx, tv.data)
}

impl Qwen4LoopAdapterGpu {
    pub(crate) fn load(
        ctx: &Arc<CudaContextHandle>,
        adapter_path: &Path,
        mode: Qwen4LoopPassesMode,
        max_ctx: usize,
        kv_mode: i32,
    ) -> Result<Self, String> {
        let (st_path, json_path) = resolve_q4_adapter_files(adapter_path)?;
        let sha256 = sha256_file_hex(&st_path)?;
        let json_txt = if let Some(jp) = &json_path {
            Some(
                fs::read_to_string(jp)
                    .map_err(|e| format!("failed to read {}: {e}", jp.display()))?,
            )
        } else {
            None
        };
        if let Some(expected_sha) = json_txt
            .as_deref()
            .and_then(|t| parse_json_str(t, "sha256"))
        {
            if !expected_sha.eq_ignore_ascii_case(&sha256) {
                return Err(format!(
                    "Qwen4 loop adapter SHA-256 mismatch: expected {expected_sha}, got {sha256}"
                ));
            }
        }
        let st = MappedSafeTensors::open(&st_path)
            .map_err(|e| format!("failed to mmap {}: {e}", st_path.display()))?;

        let num_passes_raw = json_txt
            .as_deref()
            .and_then(|t| parse_json_u32(t, "num_passes"))
            .unwrap_or_else(|| {
                if st.get("pass.2.workspace_entry.gs_tanh").is_some() {
                    3
                } else {
                    2
                }
            });
        let num_passes = q4_loop_clamp_passes_1259_ir(num_passes_raw as u64) as u32;
        let delta_rms_match = json_txt
            .as_deref()
            .and_then(|t| parse_json_bool(t, "delta_rms_match"))
            .unwrap_or_else(|| st.get("pass.1.workspace_entry.gm_tanh").is_some());
        let sushi_compat = json_txt
            .as_deref()
            .and_then(|t| parse_json_bool(t, "sushi_compat"))
            .unwrap_or(false);

        let active_passes = mode.resolve(true, num_passes)?;

        let entry = Q4LoopEntrySharedGpu {
            norm_s_eff: upload_norm_eff(ctx, &st, "workspace_entry.norm_s.weight")?,
            norm_a_eff: upload_norm_eff(ctx, &st, "workspace_entry.norm_a.weight")?,
            entry_a: upload_bf16_matrix_a_transposed(
                ctx,
                &st,
                "workspace_entry.entry_a_t",
                "workspace_entry.entry_a",
                Q4_LOOP_HC_D * 2,
            )?,
            entry_b_t: upload_bf16_matrix_b_t(ctx, &st, "workspace_entry.entry_b_t")?,
        };

        let mut mixers_vec = Vec::with_capacity(Q4_LOOP_HC_COUNT_SSOT);
        for &lid in Q4_LOOP_MIXER_LAYERS.iter().take(Q4_LOOP_HC_COUNT_SSOT) {
            mixers_vec.push(Q4LoopMixerSharedGpu {
                norm_w_eff: upload_norm_eff(ctx, &st, &format!("mixer.{lid}.norm.weight"))?,
                mix_a: upload_bf16_matrix_a_transposed(
                    ctx,
                    &st,
                    &format!("mixer.{lid}.mix_a_t"),
                    &format!("mixer.{lid}.mix_a"),
                    Q4_LOOP_HC_D_SSOT,
                )?,
                mix_b_t: upload_bf16_matrix_b_t(ctx, &st, &format!("mixer.{lid}.mix_b_t"))?,
            });
        }
        let mixers: [Q4LoopMixerSharedGpu; 4] = mixers_vec
            .try_into()
            .map_err(|_| "expected 4 QSA mixers".to_string())?;

        let extra_cnt = q4_loop_extra_pass_count_1259_ir(num_passes as u64) as usize;
        let mut pass_gates = Vec::with_capacity(extra_cnt);
        let mut extra_passes = Vec::with_capacity(extra_cnt);

        let kv_mode_u64 = u64::try_from(kv_mode).unwrap_or(0);
        let kv_bytes = q4_loop_kv_bytes_1259_ir(kv_mode_u64, max_ctx as u64) as usize;
        let kv_scale_bytes = q4_loop_kv_scale_bytes_1259_ir(kv_mode_u64, max_ctx as u64) as usize;
        let max_idx_blocks = (max_ctx >> 2) + 16;

        for p in 1..=q4_loop_extra_pass_count_1259_ir(num_passes as u64) as usize {
            let entry_gs = if st
                .get(&format!("pass.{p}.workspace_entry.gs_tanh"))
                .is_some()
            {
                upload_f32(
                    ctx,
                    &read_f32_vec_8192(&st, &format!("pass.{p}.workspace_entry.gs_tanh"))?,
                )?
            } else {
                let mut v = read_f32_vec_8192(&st, &format!("pass.{p}.workspace_entry.gs"))?;
                for x in &mut v {
                    *x = x.tanh();
                }
                upload_f32(ctx, &v)?
            };

            let entry_gm = if delta_rms_match
                && st
                    .get(&format!("pass.{p}.workspace_entry.gm_tanh"))
                    .is_some()
            {
                upload_f32(
                    ctx,
                    &read_f32_vec_8192(&st, &format!("pass.{p}.workspace_entry.gm_tanh"))?,
                )?
            } else {
                let mut v = read_f32_vec_8192(&st, &format!("pass.{p}.workspace_entry.gm"))?;
                if delta_rms_match && !sushi_compat {
                    for x in &mut v {
                        *x = x.tanh();
                    }
                }
                upload_f32(ctx, &v)?
            };

            let mut opd_vec = Vec::with_capacity(Q4_LOOP_HC_COUNT_SSOT);
            let mut gam_vec = Vec::with_capacity(Q4_LOOP_HC_COUNT_SSOT);
            for &lid in Q4_LOOP_MIXER_LAYERS.iter().take(Q4_LOOP_HC_COUNT_SSOT) {
                let opd = if delta_rms_match
                    && st
                        .get(&format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"))
                        .is_some()
                {
                    upload_f32(
                        ctx,
                        &read_f32_vec_8192(
                            &st,
                            &format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"),
                        )?,
                    )?
                } else {
                    let mut v =
                        read_f32_vec_8192(&st, &format!("pass.{p}.mixer.{lid}.one_plus_dkappa"))?;
                    if delta_rms_match && !sushi_compat {
                        for x in &mut v {
                            *x = 1.0 + (*x - 1.0).tanh();
                        }
                    }
                    upload_f32(ctx, &v)?
                };

                let gam = if delta_rms_match
                    && st
                        .get(&format!("pass.{p}.mixer.{lid}.gamma_tanh"))
                        .is_some()
                {
                    upload_f32(
                        ctx,
                        &read_f32_vec_8192(&st, &format!("pass.{p}.mixer.{lid}.gamma_tanh"))?,
                    )?
                } else {
                    let mut v = read_f32_vec_8192(&st, &format!("pass.{p}.mixer.{lid}.gamma"))?;
                    if delta_rms_match && !sushi_compat {
                        for x in &mut v {
                            *x = x.tanh();
                        }
                    }
                    upload_f32(ctx, &v)?
                };
                opd_vec.push(opd);
                gam_vec.push(gam);
            }
            pass_gates.push(Q4LoopPassGatesGpu {
                entry_gs,
                entry_gm,
                mixer_opd: opd_vec.try_into().map_err(|_| "opd len")?,
                mixer_gamma: gam_vec.try_into().map_err(|_| "gamma len")?,
            });

            let mut core_states = Vec::with_capacity(Q4_LOOP_CORE_LEN_SSOT);
            for core_i in 0..Q4_LOOP_CORE_LEN_SSOT {
                let l = Q4_LOOP_CORE_START_SSOT + core_i;
                if q4_loop_is_qsa_layer_1259_ir(l as u64) {
                    core_states.push(Q4LoopCoreStateGpu::Qsa {
                        k_cache: DeviceBuf::alloc_zeroed(ctx, kv_bytes)?,
                        v_cache: DeviceBuf::alloc_zeroed(ctx, kv_bytes)?,
                        k_scales: if q4_loop_kv_scale_active_1259_ir(kv_scale_bytes as u64) {
                            Some(DeviceBuf::alloc_zeroed(ctx, kv_scale_bytes)?)
                        } else {
                            None
                        },
                        v_scales: if q4_loop_kv_scale_active_1259_ir(kv_scale_bytes as u64) {
                            Some(DeviceBuf::alloc_zeroed(ctx, kv_scale_bytes)?)
                        } else {
                            None
                        },
                        idx_raw_k_ring: DeviceBuf::alloc_zeroed(ctx, 4 * 128 * 4)?,
                        idx_block_k: DeviceBuf::alloc_zeroed(ctx, max_idx_blocks * 128 * 2)?,
                    });
                } else {
                    core_states.push(Q4LoopCoreStateGpu::Gdn {
                        conv_state: DeviceBuf::alloc_zeroed(ctx, 4 * Q4_LOOP_HC_D_SSOT * 4)?,
                        ssm_state: DeviceBuf::alloc_zeroed(ctx, 32 * 128 * 128 * 4)?,
                    });
                }
            }
            extra_passes.push(Q4LoopExtraPassStateGpu { core_states });
        }

        let decode_scratch = Q4LoopBatchScratchGpu::alloc(ctx, 1)?;

        eprintln!(
            "[Qwen4LoopAdapter] Loaded {} (sha256={}, num_passes={}, active_passes={}, mode={}, delta_rms_match={})",
            st_path.display(),
            &sha256[..12],
            num_passes,
            active_passes,
            mode.as_str(),
            delta_rms_match,
        );

        Ok(Self {
            sha256,
            num_passes,
            delta_rms_match,
            mode,
            active_passes,
            entry,
            mixers,
            pass_gates,
            extra_passes,
            decode_scratch,
            prefill_scratch: None,
        })
    }

    pub(crate) fn ensure_prefill_scratch(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        b: usize,
    ) -> Result<(), String> {
        if self
            .prefill_scratch
            .as_ref()
            .is_none_or(|sc| q4_loop_prefill_cap_needed_1259_ir(sc.cap_b as u64, b as u64))
        {
            self.prefill_scratch = Some(Q4LoopBatchScratchGpu::alloc(ctx, b)?);
        }
        Ok(())
    }

    pub(crate) fn reset(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        prev_pos: usize,
    ) -> Result<(), String> {
        let clear_blks = ((prev_pos >> 2) + 8) * 128 * 2;
        for ep in self
            .extra_passes
            .iter_mut()
            .take(q4_loop_extra_pass_count_1259_ir(self.num_passes as u64) as usize)
        {
            for st in ep.core_states.iter_mut().take(Q4_LOOP_CORE_LEN_SSOT) {
                match st {
                    Q4LoopCoreStateGpu::Gdn {
                        conv_state,
                        ssm_state,
                    } => unsafe {
                        check_cu(
                            (ctx.api.cuMemsetD8Async)(
                                conv_state.ptr,
                                0,
                                conv_state.byte_len,
                                ctx.compute_stream,
                            ),
                            "zero loop gdn conv",
                        )?;
                        check_cu(
                            (ctx.api.cuMemsetD8Async)(
                                ssm_state.ptr,
                                0,
                                ssm_state.byte_len,
                                ctx.compute_stream,
                            ),
                            "zero loop gdn ssm",
                        )?;
                    },
                    Q4LoopCoreStateGpu::Qsa {
                        idx_raw_k_ring,
                        idx_block_k,
                        ..
                    } => unsafe {
                        check_cu(
                            (ctx.api.cuMemsetD8Async)(
                                idx_raw_k_ring.ptr,
                                0,
                                idx_raw_k_ring.byte_len,
                                ctx.compute_stream,
                            ),
                            "zero loop qsa idx_raw_k_ring",
                        )?;
                        let cb = clear_blks.min(idx_block_k.byte_len);
                        if q4_loop_clear_blocks_active_1259_ir(cb as u64) {
                            check_cu(
                                (ctx.api.cuMemsetD8Async)(
                                    idx_block_k.ptr,
                                    0,
                                    cb,
                                    ctx.compute_stream,
                                ),
                                "zero loop qsa idx_block_k",
                            )?;
                        }
                    },
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn q4_loop_schedule_t1_t2_t3_no_clobber_and_bypass() {
        let s1 = build_q4_loop_schedule(1);
        assert_eq!(s1.len(), 40);
        for (i, st) in s1.iter().enumerate() {
            assert_eq!(st.physical_layer, i);
            assert_eq!(st.state_slot, i);
            assert_eq!(st.pass_idx, 0);
        }

        let s2 = build_q4_loop_schedule(2);
        assert_eq!(s2.len(), 56);
        let slots2: BTreeSet<usize> = s2.iter().map(|s| s.state_slot).collect();
        assert_eq!(slots2.len(), 56);
        assert_eq!(*slots2.iter().max().unwrap(), 55);

        let s3 = build_q4_loop_schedule(3);
        assert_eq!(s3.len(), 72);
        let slots3: BTreeSet<usize> = s3.iter().map(|s| s.state_slot).collect();
        assert_eq!(slots3.len(), 72);
        assert_eq!(*slots3.iter().max().unwrap(), 71);
        // Layer 1 PLE runs exactly once in Prelude
        assert_eq!(s3.iter().filter(|s| s.physical_layer == 1).count(), 1);
        // Core layers 12..27 each run 3 times
        for l in 12..28 {
            assert_eq!(s3.iter().filter(|s| s.physical_layer == l).count(), 3);
        }
    }

    #[test]
    fn q4_loop_passes_mode_parse_and_resolve() {
        assert_eq!(
            Qwen4LoopPassesMode::parse("1").unwrap(),
            Qwen4LoopPassesMode::One
        );
        assert_eq!(
            Qwen4LoopPassesMode::parse("2").unwrap(),
            Qwen4LoopPassesMode::Two
        );
        assert_eq!(
            Qwen4LoopPassesMode::parse("3").unwrap(),
            Qwen4LoopPassesMode::Three
        );
        assert_eq!(
            Qwen4LoopPassesMode::parse("auto").unwrap(),
            Qwen4LoopPassesMode::Auto
        );
        assert_eq!(Qwen4LoopPassesMode::Auto.resolve(true, 3).unwrap(), 3);
        assert_eq!(Qwen4LoopPassesMode::Auto.resolve(false, 3).unwrap(), 1);
        assert_eq!(Qwen4LoopPassesMode::Auto.resolve(true, 2).unwrap(), 2);
        assert!(Qwen4LoopPassesMode::Three.resolve(true, 2).is_err());
    }
}
