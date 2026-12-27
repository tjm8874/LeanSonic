//! Qwen3.8-Flash-Next Modular Looped Adapter runtime (`v2.1.0`, Issue `#399`).
//!
//! Clean-room Rust + CUDA implementation of the public 268 MB `gated_workspace`
//! Looped Adapter (`L16..31` x 2 = effective 64 layers) with strict Pass-0 / Pass-1
//! recurrent (GDN + Conv) and QSA KV state separation, zero re-quantization of base
//! FLIST / Z24 packs, and 0-ULP bypass when `loop_passes == 1`.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cuda_ffi::{check_cu, CUfunction, CUmodule, CUstream, CudaContextHandle, DeviceBuf};
use crate::flist_quant::Sha256;
use crate::generated_low_ir::{
    q38_loop_coda_active_1259_ir, q38_loop_copy_blocks_active_1259_ir,
    q38_loop_copy_tokens_active_1259_ir, q38_loop_is_pass2_1259_ir, q38_loop_is_qsa_layer_1259_ir,
    q38_loop_lora_delta_len_valid_1259_ir, q38_loop_mirror_slot_valid_1259_ir,
    q38_loop_mirror_src_slot_1259_ir, q38_loop_physical_layer_1259_ir,
    q38_loop_resolve_auto_1259_ir, q38_loop_scratch_sufficient_1259_ir,
    q38_loop_state_slot_1259_ir, q38_loop_step_count_1259_ir,
};
use crate::generated_spec::{
    Q38_LOOP_CODA_END_SSOT, Q38_LOOP_CODA_LEN_SSOT, Q38_LOOP_CODA_START_SSOT,
    Q38_LOOP_CORE_END_SSOT, Q38_LOOP_CORE_LEN_SSOT, Q38_LOOP_CORE_START_SSOT,
    Q38_LOOP_DEFAULT_SCALE_SSOT, Q38_LOOP_ENTRY_RANK_SSOT, Q38_LOOP_HC_D_SSOT,
    Q38_LOOP_LORA_RANK_SSOT, Q38_LOOP_TOTAL_LAYERS_SSOT,
};
use crate::safetensors::MappedSafeTensors;

pub const Q38_LOOP_CORE_START: usize = Q38_LOOP_CORE_START_SSOT;
pub const Q38_LOOP_CORE_END: usize = Q38_LOOP_CORE_END_SSOT;
pub const Q38_LOOP_CORE_LEN: usize = Q38_LOOP_CORE_LEN_SSOT;
pub const Q38_LOOP_CODA_START: usize = Q38_LOOP_CODA_START_SSOT;
pub const Q38_LOOP_CODA_END: usize = Q38_LOOP_CODA_END_SSOT;
pub const Q38_LOOP_CODA_LEN: usize = Q38_LOOP_CODA_LEN_SSOT;
pub const Q38_LOOP_TOTAL_LAYERS: usize = Q38_LOOP_TOTAL_LAYERS_SSOT;
pub const Q38_LOOP_HC_D: usize = Q38_LOOP_HC_D_SSOT;
pub const Q38_LOOP_ENTRY_RANK: usize = Q38_LOOP_ENTRY_RANK_SSOT;
pub const Q38_LOOP_LORA_RANK: usize = Q38_LOOP_LORA_RANK_SSOT;
pub const Q38_LOOP_DEFAULT_SCALE: f32 = Q38_LOOP_DEFAULT_SCALE_SSOT;

/// User-facing `--loop-passes` / `LEANSONIC_LOOP_PASSES` policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopPassesMode {
    /// Always run 1 pass (48 physical layers, 0-ULP bypass of all adapter ops).
    One,
    /// Always run 2 passes (`L16..31` x 2 = 64 effective layers, plus coda `L32..39`).
    Two,
    /// Automatically run 2 passes when thinking mode is enabled, and 1 pass (0-ULP bypass)
    /// in non-thinking / direct mode.
    Auto,
    /// Token-level / window-level adaptive loop halting (`Issue #456`):
    /// halts early at `T = 1` when Pass-0 uncertainty `< threshold`, runs `T = 2` otherwise.
    Adaptive,
}

impl LoopPassesMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1" | "one" | "off" => Ok(Self::One),
            "2" | "two" | "on" => Ok(Self::Two),
            "auto" => Ok(Self::Auto),
            "adaptive" => Ok(Self::Adaptive),
            other => Err(format!(
                "invalid loop_passes '{other}': expected one of 1, 2, auto, adaptive"
            )),
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var("LEANSONIC_LOOP_PASSES") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v),
            _ => Ok(Self::Auto),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::One => "1",
            Self::Two => "2",
            Self::Auto => "auto",
            Self::Adaptive => "adaptive",
        }
    }

    /// Resolve concrete loop passes (`1` or `2`) for a request given whether thinking is enabled.
    #[inline]
    pub fn resolve(self, thinking_enabled: bool) -> u32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Auto | Self::Adaptive => q38_loop_resolve_auto_1259_ir(thinking_enabled) as u32,
        }
    }
}

/// Pass-0 confidence / uncertainty metric for Token-Level Adaptive Loop Halting (`Issue #456`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveHaltMetric {
    /// Method A (zero extra weights): relative hidden-state residual change `||h_out - h_in|| / (||h_in|| + eps)`.
    RelativeDeltaNorm,
    /// Method B (proxy/lm_head margin): `1 / (1 + max(0, top1 - top2))` in `(0, 1]`.
    LogitMargin,
}

/// Configuration for Token-Level Adaptive Loop Halting (`Issue #456`).
///
/// Mirrors `spec/LeanSonic/Proofs/Qwen38LoopedAdapter.lean`:
/// - `threshold <= 0.0` (`τ = 0`) => always `T = 2` (`0-ULP` identical to `--loop-passes 2`)
/// - `threshold == f32::INFINITY` (`τ = ∞`) => always `T = 1` (`0-ULP` identical to `--loop-passes 1`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveHaltConfig {
    pub metric: AdaptiveHaltMetric,
    pub threshold: f32,
    pub mirror_pass1_state: bool,
}

impl Default for AdaptiveHaltConfig {
    fn default() -> Self {
        Self {
            metric: AdaptiveHaltMetric::RelativeDeltaNorm,
            threshold: 0.15,
            mirror_pass1_state: true,
        }
    }
}

impl AdaptiveHaltConfig {
    /// Decide `T ∈ {1, 2}` for a single token given its Pass-0 uncertainty score `u >= 0`.
    /// Matches `adaptiveDecidePasses` in `Qwen38LoopedAdapter.lean`.
    #[inline]
    pub fn decide_token_passes(&self, uncertainty: f32) -> u32 {
        let need_pass2 = self.threshold <= 0.0
            || (!self.threshold.is_infinite() && uncertainty >= self.threshold);
        q38_loop_resolve_auto_1259_ir(need_pass2) as u32
    }

    /// Option 2 (CUDA-Graph-friendly verify-window decision):
    /// run the whole verify window (`B = 1..8`) at `T = 1` iff every token's uncertainty is `< threshold`.
    #[inline]
    pub fn decide_window_passes(&self, uncertainties: &[f32]) -> u32 {
        if self.threshold <= 0.0 {
            return q38_loop_resolve_auto_1259_ir(true) as u32;
        }
        if self.threshold.is_infinite() {
            return q38_loop_resolve_auto_1259_ir(false) as u32;
        }
        let max_u = uncertainties
            .iter()
            .copied()
            .fold(0.0f32, |acc, v| acc.max(v));
        self.decide_token_passes(max_u)
    }
}

/// Method A (zero extra parameters): compute relative hidden-state change `||h_out - h_in||_2 / (||h_in||_2 + 1e-6)`.
pub fn compute_relative_delta_norm(h_in: &[f32], h_out: &[f32]) -> f32 {
    let n = h_in.len().min(h_out.len());
    let mut diff_sq = 0.0f64;
    let mut base_sq = 0.0f64;
    for i in 0..n {
        let a = h_in[i] as f64;
        let b = h_out[i] as f64;
        let d = b - a;
        diff_sq += d * d;
        base_sq += a * a;
    }
    (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32
}

/// Method B (logit margin uncertainty): `1 / (1 + max(0, z_(1) - z_(2)))` in `(0, 1]`.
pub fn compute_logit_uncertainty(logits: &[f32]) -> f32 {
    if logits.len() < 2 {
        return 0.0;
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &z in logits {
        if z > top1 {
            top2 = top1;
            top1 = z;
        } else if z > top2 {
            top2 = z;
        }
    }
    let margin = (top1 - top2).max(0.0);
    1.0 / (1.0 + margin)
}

/// Option-1 Pass-0 -> Pass-1 state mirroring map (`adaptive_mirror_64_slots_always_initialized`):
/// when a token halts early at `T = 1`, Pass-1 core slots `48..63` mirror Pass-0 slots `16..31`.
#[inline]
pub const fn mirror_slot_for_pass1(slot: usize) -> Option<usize> {
    if q38_loop_mirror_slot_valid_1259_ir(slot as u64) {
        Some(q38_loop_mirror_src_slot_1259_ir(slot as u64) as usize)
    } else {
        None
    }
}

/// Per-request telemetry tracker for Adaptive Loop Halting (`Issue #456`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveLoopTracker {
    pub total_tokens: u64,
    pub pass2_tokens: u64,
    pub early_halted_tokens: u64,
}

impl AdaptiveLoopTracker {
    #[inline]
    pub fn record(&mut self, passes: u32, count: u64) {
        self.total_tokens += count;
        if q38_loop_is_pass2_1259_ir(passes as u64) {
            self.pass2_tokens += count;
        } else {
            self.early_halted_tokens += count;
        }
    }

    /// Fraction of tokens that executed Pass 1 (`T = 2`), in `[0.0, 1.0]`.
    #[inline]
    pub fn pass2_rate(&self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            self.pass2_tokens as f64 / self.total_tokens as f64
        }
    }
}

/// One logical execution step in the 48-step (`T=1`) or 64-step (`T=2`) Qwen3.8 schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopScheduleStep {
    pub step_idx: usize,
    pub physical_layer: usize,
    pub pass_idx: u8,
    /// Disjoint state slot index (`0..47` for Pass 0 / non-looped layers, `48..63` for Pass 1).
    pub state_slot: usize,
    pub is_core_pass1: bool,
    pub coda_idx: Option<usize>,
}

/// Build the canonical execution schedule for `loop_passes ∈ {1, 2}`.
/// Mirrors the Lean 4 formal proof in `spec/LeanSonic/Proofs/Qwen38LoopedAdapter.lean`
/// and `DmtpSuffixLoopSsot1259.lean` (`ir_q38_loop_matches_proof_1259`).
pub fn build_loop_schedule(loop_passes: u32) -> Vec<LoopScheduleStep> {
    let passes = loop_passes as u64;
    let total = q38_loop_step_count_1259_ir(passes) as usize;
    let is_t2 = q38_loop_is_pass2_1259_ir(passes);
    let mut steps = Vec::with_capacity(total);
    for step_idx in 0..q38_loop_step_count_1259_ir(passes) as usize {
        let s = step_idx as u64;
        let physical_layer = q38_loop_physical_layer_1259_ir(passes, s) as usize;
        let state_slot = q38_loop_state_slot_1259_ir(passes, s) as usize;
        let is_core_pass1 = q38_loop_mirror_slot_valid_1259_ir(state_slot as u64);
        let pass_idx = u8::from(is_core_pass1);
        let coda_idx =
            if is_t2 && !is_core_pass1 && q38_loop_coda_active_1259_ir(physical_layer as u64) {
                Some(physical_layer - Q38_LOOP_CODA_START)
            } else {
                None
            };
        steps.push(LoopScheduleStep {
            step_idx,
            physical_layer,
            pass_idx,
            state_slot,
            is_core_pass1,
            coda_idx,
        });
    }
    steps
}

/// Resolve a user-supplied `--loop-adapter <path>` (file or directory) to its `.safetensors` path.
pub fn resolve_adapter_safetensors_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let preferred = path.join("ckpt_final.safetensors");
        if preferred.is_file() {
            return Ok(preferred);
        }
        let mut candidates: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| format!("failed to read loop adapter dir {}: {e}", path.display()))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        candidates.sort();
        if candidates.len() == 1 {
            return Ok(candidates.remove(0));
        }
        return Err(format!(
            "loop adapter dir {} must contain ckpt_final.safetensors or a single .safetensors file (found {})",
            path.display(),
            candidates.len()
        ));
    }
    Err(format!(
        "loop adapter path does not exist: {}",
        path.display()
    ))
}

/// Streaming SHA-256 hex digest of a file (zero external crates, constant memory).
pub fn compute_file_sha256(path: &Path) -> Result<String, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open {} for sha256: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("failed to read {} for sha256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// CUDA kernel handles for `kernels/qwen38_loop_sm120.cu`.
#[derive(Clone, Copy)]
pub(crate) struct Qwen38LoopKernels {
    pub(crate) grouped_rmsnorm_entry: CUfunction,
    pub(crate) grouped_rmsnorm: CUfunction,
    pub(crate) lowrank_a: CUfunction,
    pub(crate) entry_finalize: CUfunction,
    pub(crate) mixer_finalize: CUfunction,
    pub(crate) lora_b_add: CUfunction,
    pub(crate) sh_swiglu: CUfunction,
}

impl Qwen38LoopKernels {
    pub(crate) fn load(ctx: &CudaContextHandle, module: CUmodule) -> Result<Self, String> {
        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let cname = std::ffi::CString::new(name).unwrap();
            let mut f: CUfunction = std::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, cname.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        Ok(Self {
            grouped_rmsnorm_entry: get_fn("q38_loop_grouped_rmsnorm_entry_f32")?,
            grouped_rmsnorm: get_fn("q38_loop_grouped_rmsnorm_f32")?,
            lowrank_a: get_fn("q38_loop_lowrank_a_f32")?,
            entry_finalize: get_fn("q38_loop_entry_finalize_f32")?,
            mixer_finalize: get_fn("q38_loop_mixer_finalize_f32")?,
            lora_b_add: get_fn("q38_loop_lora_b_add_f32")?,
            sh_swiglu: get_fn("q38_loop_sh_swiglu_f32")?,
        })
    }
}

pub(crate) struct LoopLoraGpu {
    pub(crate) lora_a: DeviceBuf,  // [16, in_dim] F32
    pub(crate) lora_b: DeviceBuf,  // [out_dim, 16] F32
    pub(crate) scale_r: DeviceBuf, // [16] F32 = (1 + pass_delta[0] + rem_delta[0]) * scale
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
}

pub(crate) struct LoopLayerLorasGpu {
    // GDN projections (Some when physical_layer % 4 != 3)
    pub(crate) gdn_in_qkv: Option<LoopLoraGpu>,
    pub(crate) gdn_in_z: Option<LoopLoraGpu>,
    pub(crate) gdn_in_b: Option<LoopLoraGpu>,
    pub(crate) gdn_in_a: Option<LoopLoraGpu>,
    pub(crate) gdn_out_proj: Option<LoopLoraGpu>,
    // QSA projections (Some when physical_layer % 4 == 3)
    pub(crate) qsa_q: Option<LoopLoraGpu>,
    pub(crate) qsa_k: Option<LoopLoraGpu>,
    pub(crate) qsa_v: Option<LoopLoraGpu>,
    pub(crate) qsa_o: Option<LoopLoraGpu>,
    // MLP projections (always Some)
    pub(crate) mlp_gate: LoopLoraGpu,
    pub(crate) sh_gate: LoopLoraGpu,
    pub(crate) sh_up: LoopLoraGpu,
    pub(crate) sh_down: LoopLoraGpu,
}

pub(crate) struct LoopWorkspaceEntryGpu {
    pub(crate) norm_s: DeviceBuf,  // [10240] F32
    pub(crate) norm_a: DeviceBuf,  // [10240] F32
    pub(crate) entry_a: DeviceBuf, // [128, 20480] F32
    pub(crate) entry_b: DeviceBuf, // [10240, 128] F32
    pub(crate) gs_eff: DeviceBuf,  // [10240] F32 = tanh(g_state_base + pass[0] + rem[0])
    pub(crate) gm_eff: DeviceBuf,  // [10240] F32 = g_mix_base + pass[0] + rem[0]
}

pub(crate) struct LoopMixerGpu {
    pub(crate) norm_w: DeviceBuf, // [10240] F32
    pub(crate) mix_a: DeviceBuf,  // [128, 10240] F32
    pub(crate) mix_b: DeviceBuf,  // [10240, 128] F32
    pub(crate) dk_eff: DeviceBuf, // [10240] F32 = delta_kappa + dkappa_pass[0] + dkappa_rem[0]
    pub(crate) g_eff: DeviceBuf,  // [10240] F32 = gamma + gamma_pass[0] + gamma_rem[0]
}

/// Disjoint Pass-1 recurrent state for one core GDN layer (`L16..31`, `(l+1)%4 != 0`).
pub(crate) struct Pass1GdnStateGpu {
    pub(crate) conv_hist3: DeviceBuf, // [10240 * 3] F32
    pub(crate) state_f32: DeviceBuf,  // [48 * 128 * 128] F32
}

/// Disjoint Pass-1 KV cache for one core QSA layer (`L19, L23, L27, L31`).
pub(crate) struct Pass1QsaStateGpu {
    pub(crate) k_cache_fp16: DeviceBuf,
    pub(crate) v_cache_fp16: DeviceBuf,
    pub(crate) k_scales_f16: Option<DeviceBuf>,
    pub(crate) v_scales_f16: Option<DeviceBuf>,
    pub(crate) idx_raw_k_cache: DeviceBuf,
    pub(crate) idx_block_k_cache: DeviceBuf,
}

/// Runtime GPU container for the Qwen3.8 Modular Looped Adapter (`gated_workspace`).
pub(crate) struct Qwen38LoopAdapterGpu {
    pub(crate) path: PathBuf,
    pub(crate) sha256: String,
    pub(crate) mode: LoopPassesMode,
    /// Concrete passes currently active (`1` = 0-ULP bypass, `2` = 64-layer looped).
    pub(crate) active_passes: u32,
    pub(crate) entry: LoopWorkspaceEntryGpu,
    pub(crate) mixers: Vec<LoopMixerGpu>,          // 16
    pub(crate) core_loras: Vec<LoopLayerLorasGpu>, // 16 (L16..31 Pass 1)
    pub(crate) coda_loras: Vec<LoopLayerLorasGpu>, // 8 (L32..39 when T >= 2)
    /// Indexed by `core_step = l_idx - 16` (`0..15`), `Some` for the 12 GDN layers.
    pub(crate) pass1_gdn: Vec<Option<Pass1GdnStateGpu>>,
    /// Indexed by `core_step = l_idx - 16` (`0..15`), `Some` for the 4 QSA layers.
    pub(crate) pass1_qsa: Vec<Option<Pass1QsaStateGpu>>,
    // Dynamic scratch buffers for `B` rows (`B=1` decode, `B=2..9` verify, `B=N` prefill).
    pub(crate) scratch_rows: usize,
    pub(crate) d_anchor: DeviceBuf,    // [B, 10240] F32
    pub(crate) d_m_prev: DeviceBuf,    // [B, 10240] F32
    pub(crate) d_cat: DeviceBuf,       // [B, 20480] F32
    pub(crate) d_s_hat: DeviceBuf,     // [B, 10240] F32
    pub(crate) d_u: DeviceBuf,         // [B, 10240] F32
    pub(crate) d_mid128: DeviceBuf,    // [B, 128] F32 (reused for rank=16 too)
    pub(crate) d_sh_gu_z24: DeviceBuf, // [B, 1281] F32 (only needed for Z24 shared expert LoRA)
}

fn require_f32_bytes<'a>(
    st: &'a MappedSafeTensors,
    name: &str,
    expected_shape: &[usize],
) -> Result<&'a [u8], String> {
    let tv = st
        .get(name)
        .ok_or_else(|| format!("loop adapter missing tensor '{name}'"))?;
    if tv.dtype != "F32" {
        return Err(format!(
            "loop adapter tensor '{name}' has dtype {}, expected F32",
            tv.dtype
        ));
    }
    if tv.shape != expected_shape {
        return Err(format!(
            "loop adapter tensor '{name}' has shape {:?}, expected {:?}",
            tv.shape, expected_shape
        ));
    }
    Ok(tv.data)
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn upload_f32_slice(ctx: &Arc<CudaContextHandle>, data: &[f32]) -> Result<DeviceBuf, String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    DeviceBuf::from_host_bytes(ctx, bytes)
}

fn load_lora(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_pass_rem: bool,
    scale: f32,
) -> Result<LoopLoraGpu, String> {
    let a = require_f32_bytes(
        st,
        &format!("{prefix}.lora_a"),
        &[Q38_LOOP_LORA_RANK_SSOT, in_dim],
    )?;
    let b = require_f32_bytes(
        st,
        &format!("{prefix}.lora_b"),
        &[out_dim, Q38_LOOP_LORA_RANK_SSOT],
    )?;
    let mut scale_r = [scale; Q38_LOOP_LORA_RANK_SSOT];
    if has_pass_rem {
        let pd = st
            .get(&format!("{prefix}.pass_delta"))
            .ok_or_else(|| format!("missing {prefix}.pass_delta"))?;
        let rd = st
            .get(&format!("{prefix}.rem_delta"))
            .ok_or_else(|| format!("missing {prefix}.rem_delta"))?;
        let pd_s = bytes_to_f32_vec(pd.data);
        let rd_s = bytes_to_f32_vec(rd.data);
        if !q38_loop_lora_delta_len_valid_1259_ir(pd_s.len() as u64, rd_s.len() as u64) {
            return Err(format!("{prefix} pass_delta/rem_delta too short"));
        }
        // For T = 2: p_idx = 0, rem_idx = 0 -> row 0 of pass_delta and rem_delta.
        for r in 0..Q38_LOOP_LORA_RANK_SSOT {
            scale_r[r] = (1.0 + pd_s[r] + rd_s[r]) * scale;
        }
    }
    Ok(LoopLoraGpu {
        lora_a: DeviceBuf::from_host_bytes(ctx, a)?,
        lora_b: DeviceBuf::from_host_bytes(ctx, b)?,
        scale_r: upload_f32_slice(ctx, &scale_r)?,
        in_dim,
        out_dim,
    })
}

fn load_layer_loras(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    prefix: &str,
    physical_layer: usize,
    has_pass_rem: bool,
    scale: f32,
) -> Result<LoopLayerLorasGpu, String> {
    let (gdn_in_qkv, gdn_in_z, gdn_in_b, gdn_in_a, gdn_out_proj, qsa_q, qsa_k, qsa_v, qsa_o) =
        if !q38_loop_is_qsa_layer_1259_ir(physical_layer as u64) {
            (
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.linear_attn.in_proj_qkv"),
                    2560,
                    10240,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.linear_attn.in_proj_z"),
                    2560,
                    6144,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.linear_attn.in_proj_b"),
                    2560,
                    48,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.linear_attn.in_proj_a"),
                    2560,
                    48,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.linear_attn.out_proj"),
                    6144,
                    2560,
                    has_pass_rem,
                    scale,
                )?),
                None,
                None,
                None,
                None,
            )
        } else {
            (
                None,
                None,
                None,
                None,
                None,
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.self_attn.q_proj"),
                    2560,
                    12288,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.self_attn.k_proj"),
                    2560,
                    512,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.self_attn.v_proj"),
                    2560,
                    512,
                    has_pass_rem,
                    scale,
                )?),
                Some(load_lora(
                    ctx,
                    st,
                    &format!("{prefix}.self_attn.o_proj"),
                    6144,
                    2560,
                    has_pass_rem,
                    scale,
                )?),
            )
        };

    let mlp_gate = load_lora(
        ctx,
        st,
        &format!("{prefix}.mlp.gate"),
        2560,
        512,
        has_pass_rem,
        scale,
    )?;
    let sh_gate = load_lora(
        ctx,
        st,
        &format!("{prefix}.mlp.shared_expert.gate_proj"),
        2560,
        640,
        has_pass_rem,
        scale,
    )?;
    let sh_up = load_lora(
        ctx,
        st,
        &format!("{prefix}.mlp.shared_expert.up_proj"),
        2560,
        640,
        has_pass_rem,
        scale,
    )?;
    let sh_down = load_lora(
        ctx,
        st,
        &format!("{prefix}.mlp.shared_expert.down_proj"),
        640,
        2560,
        has_pass_rem,
        scale,
    )?;

    Ok(LoopLayerLorasGpu {
        gdn_in_qkv,
        gdn_in_z,
        gdn_in_b,
        gdn_in_a,
        gdn_out_proj,
        qsa_q,
        qsa_k,
        qsa_v,
        qsa_o,
        mlp_gate,
        sh_gate,
        sh_up,
        sh_down,
    })
}

impl Qwen38LoopAdapterGpu {
    pub(crate) fn load(
        ctx: &Arc<CudaContextHandle>,
        adapter_path: &Path,
        mode: LoopPassesMode,
        kv_cap: usize,
        qsa_kv_int8: bool,
    ) -> Result<Self, String> {
        let st_path = resolve_adapter_safetensors_path(adapter_path)?;
        let sha256 = compute_file_sha256(&st_path)?;
        let st = MappedSafeTensors::open(&st_path)
            .map_err(|e| format!("failed to mmap loop adapter {}: {e}", st_path.display()))?;

        // 1. Workspace entry (`T = 2` -> `p_idx = 0, rem_idx = 0`)
        let norm_s = require_f32_bytes(&st, "workspace_entry.norm_s.weight", &[Q38_LOOP_HC_D])?;
        let norm_a = require_f32_bytes(&st, "workspace_entry.norm_a.weight", &[Q38_LOOP_HC_D])?;
        let entry_a = require_f32_bytes(
            &st,
            "workspace_entry.entry_a",
            &[Q38_LOOP_ENTRY_RANK, Q38_LOOP_HC_D * 2],
        )?;
        let entry_b = require_f32_bytes(
            &st,
            "workspace_entry.entry_b",
            &[Q38_LOOP_HC_D, Q38_LOOP_ENTRY_RANK],
        )?;
        let g_state_base = bytes_to_f32_vec(require_f32_bytes(
            &st,
            "workspace_entry.g_state_base",
            &[Q38_LOOP_HC_D],
        )?);
        let g_state_pass = bytes_to_f32_vec(
            st.get("workspace_entry.g_state_pass")
                .ok_or("missing workspace_entry.g_state_pass")?
                .data,
        );
        let g_state_rem = bytes_to_f32_vec(
            st.get("workspace_entry.g_state_rem")
                .ok_or("missing workspace_entry.g_state_rem")?
                .data,
        );
        let g_mix_base = bytes_to_f32_vec(require_f32_bytes(
            &st,
            "workspace_entry.g_mix_base",
            &[Q38_LOOP_HC_D],
        )?);
        let g_mix_pass = bytes_to_f32_vec(
            st.get("workspace_entry.g_mix_pass")
                .ok_or("missing workspace_entry.g_mix_pass")?
                .data,
        );
        let g_mix_rem = bytes_to_f32_vec(
            st.get("workspace_entry.g_mix_rem")
                .ok_or("missing workspace_entry.g_mix_rem")?
                .data,
        );

        let mut gs_eff = vec![0.0f32; Q38_LOOP_HC_D_SSOT];
        let mut gm_eff = vec![0.0f32; Q38_LOOP_HC_D_SSOT];
        for j in 0..Q38_LOOP_HC_D_SSOT {
            gs_eff[j] = (g_state_base[j] + g_state_pass[j] + g_state_rem[j]).tanh();
            gm_eff[j] = g_mix_base[j] + g_mix_pass[j] + g_mix_rem[j];
        }
        let entry = LoopWorkspaceEntryGpu {
            norm_s: DeviceBuf::from_host_bytes(ctx, norm_s)?,
            norm_a: DeviceBuf::from_host_bytes(ctx, norm_a)?,
            entry_a: DeviceBuf::from_host_bytes(ctx, entry_a)?,
            entry_b: DeviceBuf::from_host_bytes(ctx, entry_b)?,
            gs_eff: upload_f32_slice(ctx, &gs_eff)?,
            gm_eff: upload_f32_slice(ctx, &gm_eff)?,
        };

        // 2. 16 Core Mixers + 16 Core Pass-1 LoRAs + Disjoint Pass-1 States
        let mut mixers = Vec::with_capacity(Q38_LOOP_CORE_LEN);
        let mut core_loras = Vec::with_capacity(Q38_LOOP_CORE_LEN);
        let mut pass1_gdn = Vec::with_capacity(Q38_LOOP_CORE_LEN);
        let mut pass1_qsa = Vec::with_capacity(Q38_LOOP_CORE_LEN);

        let kv_elem_bytes = if qsa_kv_int8 { 1usize } else { 2usize };
        let init_blocks = kv_cap.div_ceil(4).max(1);

        for i in 0..Q38_LOOP_CORE_LEN {
            let phys = Q38_LOOP_CORE_START + i;
            let mp = format!("core_steps.{i}.mixer");
            let mw = require_f32_bytes(&st, &format!("{mp}.norm.weight"), &[Q38_LOOP_HC_D])?;
            let ma = require_f32_bytes(
                &st,
                &format!("{mp}.mix_a"),
                &[Q38_LOOP_ENTRY_RANK, Q38_LOOP_HC_D],
            )?;
            let mb = require_f32_bytes(
                &st,
                &format!("{mp}.mix_b"),
                &[Q38_LOOP_HC_D, Q38_LOOP_ENTRY_RANK],
            )?;
            let dk = bytes_to_f32_vec(require_f32_bytes(
                &st,
                &format!("{mp}.delta_kappa"),
                &[Q38_LOOP_HC_D],
            )?);
            let dkp = bytes_to_f32_vec(
                st.get(&format!("{mp}.dkappa_pass"))
                    .ok_or_else(|| format!("missing {mp}.dkappa_pass"))?
                    .data,
            );
            let dkr = bytes_to_f32_vec(
                st.get(&format!("{mp}.dkappa_rem"))
                    .ok_or_else(|| format!("missing {mp}.dkappa_rem"))?
                    .data,
            );
            let gam = bytes_to_f32_vec(require_f32_bytes(
                &st,
                &format!("{mp}.gamma"),
                &[Q38_LOOP_HC_D],
            )?);
            let gamp = bytes_to_f32_vec(
                st.get(&format!("{mp}.gamma_pass"))
                    .ok_or_else(|| format!("missing {mp}.gamma_pass"))?
                    .data,
            );
            let gamr = bytes_to_f32_vec(
                st.get(&format!("{mp}.gamma_rem"))
                    .ok_or_else(|| format!("missing {mp}.gamma_rem"))?
                    .data,
            );
            let mut dk_eff = vec![0.0f32; Q38_LOOP_HC_D_SSOT];
            let mut g_eff = vec![0.0f32; Q38_LOOP_HC_D_SSOT];
            for j in 0..Q38_LOOP_HC_D_SSOT {
                dk_eff[j] = dk[j] + dkp[j] + dkr[j];
                g_eff[j] = gam[j] + gamp[j] + gamr[j];
            }
            mixers.push(LoopMixerGpu {
                norm_w: DeviceBuf::from_host_bytes(ctx, mw)?,
                mix_a: DeviceBuf::from_host_bytes(ctx, ma)?,
                mix_b: DeviceBuf::from_host_bytes(ctx, mb)?,
                dk_eff: upload_f32_slice(ctx, &dk_eff)?,
                g_eff: upload_f32_slice(ctx, &g_eff)?,
            });

            core_loras.push(load_layer_loras(
                ctx,
                &st,
                &format!("core_steps.{i}.layer"),
                phys,
                true,
                Q38_LOOP_DEFAULT_SCALE_SSOT,
            )?);

            if !q38_loop_is_qsa_layer_1259_ir(phys as u64) {
                pass1_gdn.push(Some(Pass1GdnStateGpu {
                    conv_hist3: DeviceBuf::alloc_zeroed(ctx, Q38_LOOP_HC_D_SSOT * 3 * 4)?,
                    state_f32: DeviceBuf::alloc_zeroed(ctx, 48 * 128 * 128 * 4)?,
                }));
                pass1_qsa.push(None);
            } else {
                pass1_gdn.push(None);
                pass1_qsa.push(Some(Pass1QsaStateGpu {
                    k_cache_fp16: DeviceBuf::alloc_zeroed(ctx, kv_cap * 512 * kv_elem_bytes)?,
                    v_cache_fp16: DeviceBuf::alloc_zeroed(ctx, kv_cap * 512 * kv_elem_bytes)?,
                    k_scales_f16: if qsa_kv_int8 {
                        Some(DeviceBuf::alloc_zeroed(ctx, kv_cap * 64)?)
                    } else {
                        None
                    },
                    v_scales_f16: if qsa_kv_int8 {
                        Some(DeviceBuf::alloc_zeroed(ctx, kv_cap * 64)?)
                    } else {
                        None
                    },
                    idx_raw_k_cache: DeviceBuf::alloc_zeroed(ctx, kv_cap * 128 * 4)?,
                    idx_block_k_cache: DeviceBuf::alloc_zeroed(ctx, init_blocks * 128 * 4)?,
                }));
            }
        }

        // 3. 8 Coda LoRAs (`L32..39`)
        let mut coda_loras = Vec::with_capacity(Q38_LOOP_CODA_LEN_SSOT);
        for c in 0..Q38_LOOP_CODA_LEN_SSOT {
            coda_loras.push(load_layer_loras(
                ctx,
                &st,
                &format!("coda.{c}"),
                Q38_LOOP_CODA_START_SSOT + c,
                false,
                Q38_LOOP_DEFAULT_SCALE_SSOT,
            )?);
        }

        // Initial scratch sized for B=1..512 (covers decode, verify, and typical prompts with 0 reallocs)
        let init_rows = 512usize;
        let active_passes = match mode {
            LoopPassesMode::One => 1,
            LoopPassesMode::Two | LoopPassesMode::Auto | LoopPassesMode::Adaptive => 2,
        };

        Ok(Self {
            path: st_path,
            sha256,
            mode,
            active_passes,
            entry,
            mixers,
            core_loras,
            coda_loras,
            pass1_gdn,
            pass1_qsa,
            scratch_rows: init_rows,
            d_anchor: DeviceBuf::alloc_zeroed(ctx, init_rows * Q38_LOOP_HC_D * 4)?,
            d_m_prev: DeviceBuf::alloc_zeroed(ctx, init_rows * Q38_LOOP_HC_D * 4)?,
            d_cat: DeviceBuf::alloc_zeroed(ctx, init_rows * Q38_LOOP_HC_D * 2 * 4)?,
            d_s_hat: DeviceBuf::alloc_zeroed(ctx, init_rows * Q38_LOOP_HC_D * 4)?,
            d_u: DeviceBuf::alloc_zeroed(ctx, init_rows * Q38_LOOP_HC_D * 4)?,
            d_mid128: DeviceBuf::alloc_zeroed(ctx, init_rows * Q38_LOOP_ENTRY_RANK * 4)?,
            d_sh_gu_z24: DeviceBuf::alloc_zeroed(ctx, init_rows * 1281 * 4)?,
        })
    }

    pub(crate) fn ensure_scratch(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
    ) -> Result<(), String> {
        if q38_loop_scratch_sufficient_1259_ir(rows as u64, self.scratch_rows as u64) {
            return Ok(());
        }
        self.d_anchor = DeviceBuf::alloc_zeroed(ctx, rows * Q38_LOOP_HC_D_SSOT * 4)?;
        self.d_m_prev = DeviceBuf::alloc_zeroed(ctx, rows * Q38_LOOP_HC_D_SSOT * 4)?;
        self.d_cat = DeviceBuf::alloc_zeroed(ctx, rows * Q38_LOOP_HC_D_SSOT * 2 * 4)?;
        self.d_s_hat = DeviceBuf::alloc_zeroed(ctx, rows * Q38_LOOP_HC_D_SSOT * 4)?;
        self.d_u = DeviceBuf::alloc_zeroed(ctx, rows * Q38_LOOP_HC_D_SSOT * 4)?;
        self.d_mid128 = DeviceBuf::alloc_zeroed(ctx, rows * Q38_LOOP_ENTRY_RANK_SSOT * 4)?;
        self.d_sh_gu_z24 = DeviceBuf::alloc_zeroed(ctx, rows * 1281 * 4)?;
        self.scratch_rows = rows;
        Ok(())
    }

    pub(crate) fn resize_pass1_qsa(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        old_tokens: usize,
        new_cap: usize,
        qsa_kv_int8: bool,
    ) -> Result<(), String> {
        let kv_elem_bytes = if qsa_kv_int8 { 1usize } else { 2usize };
        let new_blocks = new_cap.div_ceil(4).max(1);
        let copy_tokens = old_tokens.min(new_cap);
        let copy_blocks = copy_tokens / 4;

        for q in self.pass1_qsa.iter_mut().flatten() {
            let mut new_k = DeviceBuf::alloc_zeroed(ctx, new_cap * 512 * kv_elem_bytes)?;
            let mut new_v = DeviceBuf::alloc_zeroed(ctx, new_cap * 512 * kv_elem_bytes)?;
            let mut new_ks = if qsa_kv_int8 {
                Some(DeviceBuf::alloc_zeroed(ctx, new_cap * 64)?)
            } else {
                None
            };
            let mut new_vs = if qsa_kv_int8 {
                Some(DeviceBuf::alloc_zeroed(ctx, new_cap * 64)?)
            } else {
                None
            };
            let mut new_irk = DeviceBuf::alloc_zeroed(ctx, new_cap * 128 * 4)?;
            let mut new_ibk = DeviceBuf::alloc_zeroed(ctx, new_blocks * 128 * 4)?;

            if q38_loop_copy_tokens_active_1259_ir(copy_tokens as u64) {
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoDAsync_v2)(
                            new_k.ptr,
                            q.k_cache_fp16.ptr,
                            copy_tokens * 512 * kv_elem_bytes,
                            stream,
                        ),
                        "resize pass1 k_cache",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyDtoDAsync_v2)(
                            new_v.ptr,
                            q.v_cache_fp16.ptr,
                            copy_tokens * 512 * kv_elem_bytes,
                            stream,
                        ),
                        "resize pass1 v_cache",
                    )?;
                    if let (Some(dst), Some(src)) = (&new_ks, &q.k_scales_f16) {
                        check_cu(
                            (ctx.api.cuMemcpyDtoDAsync_v2)(
                                dst.ptr,
                                src.ptr,
                                copy_tokens * 64,
                                stream,
                            ),
                            "resize pass1 k_scales",
                        )?;
                    }
                    if let (Some(dst), Some(src)) = (&new_vs, &q.v_scales_f16) {
                        check_cu(
                            (ctx.api.cuMemcpyDtoDAsync_v2)(
                                dst.ptr,
                                src.ptr,
                                copy_tokens * 64,
                                stream,
                            ),
                            "resize pass1 v_scales",
                        )?;
                    }
                    check_cu(
                        (ctx.api.cuMemcpyDtoDAsync_v2)(
                            new_irk.ptr,
                            q.idx_raw_k_cache.ptr,
                            copy_tokens * 128 * 4,
                            stream,
                        ),
                        "resize pass1 idx_raw_k",
                    )?;
                    if q38_loop_copy_blocks_active_1259_ir(copy_blocks as u64) {
                        check_cu(
                            (ctx.api.cuMemcpyDtoDAsync_v2)(
                                new_ibk.ptr,
                                q.idx_block_k_cache.ptr,
                                copy_blocks * 128 * 4,
                                stream,
                            ),
                            "resize pass1 idx_block_k",
                        )?;
                    }
                }
            }
            std::mem::swap(&mut q.k_cache_fp16, &mut new_k);
            std::mem::swap(&mut q.v_cache_fp16, &mut new_v);
            std::mem::swap(&mut q.k_scales_f16, &mut new_ks);
            std::mem::swap(&mut q.v_scales_f16, &mut new_vs);
            std::mem::swap(&mut q.idx_raw_k_cache, &mut new_irk);
            std::mem::swap(&mut q.idx_block_k_cache, &mut new_ibk);
        }
        Ok(())
    }

    pub(crate) fn reset_states(&self, ctx: &CudaContextHandle) -> Result<(), String> {
        for g in self.pass1_gdn.iter().flatten() {
            unsafe {
                check_cu(
                    (ctx.api.cuMemsetD8Async)(
                        g.conv_hist3.ptr,
                        0,
                        g.conv_hist3.byte_len,
                        ctx.compute_stream,
                    ),
                    "reset pass1 gdn.conv_hist3",
                )?;
                check_cu(
                    (ctx.api.cuMemsetD8Async)(
                        g.state_f32.ptr,
                        0,
                        g.state_f32.byte_len,
                        ctx.compute_stream,
                    ),
                    "reset pass1 gdn.state_f32",
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sticky_slot::PromptParkKey;
    use std::collections::HashSet;

    #[test]
    fn loop_passes_mode_parse_and_resolve() {
        assert_eq!(LoopPassesMode::parse("1").unwrap(), LoopPassesMode::One);
        assert_eq!(LoopPassesMode::parse("2").unwrap(), LoopPassesMode::Two);
        assert_eq!(LoopPassesMode::parse("auto").unwrap(), LoopPassesMode::Auto);
        assert!(LoopPassesMode::parse("3").is_err());

        assert_eq!(LoopPassesMode::One.resolve(true), 1);
        assert_eq!(LoopPassesMode::One.resolve(false), 1);
        assert_eq!(LoopPassesMode::Two.resolve(true), 2);
        assert_eq!(LoopPassesMode::Two.resolve(false), 2);
        assert_eq!(LoopPassesMode::Auto.resolve(true), 2);
        assert_eq!(LoopPassesMode::Auto.resolve(false), 1);
    }

    #[test]
    fn loop_schedule_t1_is_48_layer_identity_bypass() {
        let sched = build_loop_schedule(1);
        assert_eq!(sched.len(), 48);
        for (i, s) in sched.iter().enumerate() {
            assert_eq!(s.step_idx, i);
            assert_eq!(s.physical_layer, i);
            assert_eq!(s.pass_idx, 0);
            assert_eq!(s.state_slot, i);
            assert!(!s.is_core_pass1);
            assert!(s.coda_idx.is_none());
        }
    }

    #[test]
    fn loop_schedule_t2_is_64_layer_with_disjoint_state_slots() {
        let sched = build_loop_schedule(2);
        assert_eq!(sched.len(), 64);

        // Every state_slot across all 64 steps must be strictly unique (injective).
        let mut seen = HashSet::new();
        for s in &sched {
            assert!(
                seen.insert(s.state_slot),
                "duplicate state slot {}",
                s.state_slot
            );
        }
        assert_eq!(seen.len(), 64);

        // Pass 0 core: steps 16..31 -> physical 16..31, state_slot 16..31
        for i in 0..16 {
            let s = sched[16 + i];
            assert_eq!(s.physical_layer, 16 + i);
            assert_eq!(s.pass_idx, 0);
            assert_eq!(s.state_slot, 16 + i);
            assert!(!s.is_core_pass1);
            assert!(s.coda_idx.is_none());
        }
        // Pass 1 core: steps 32..47 -> physical 16..31, state_slot 48..63
        for i in 0..16 {
            let s = sched[32 + i];
            assert_eq!(s.physical_layer, 16 + i);
            assert_eq!(s.pass_idx, 1);
            assert_eq!(s.state_slot, 48 + i);
            assert!(s.is_core_pass1);
            assert!(s.coda_idx.is_none());
        }
        // Coda: steps 48..55 -> physical 32..39, coda_idx 0..7
        for c in 0..8 {
            let s = sched[48 + c];
            assert_eq!(s.physical_layer, 32 + c);
            assert_eq!(s.pass_idx, 0);
            assert_eq!(s.state_slot, 32 + c);
            assert!(!s.is_core_pass1);
            assert_eq!(s.coda_idx, Some(c));
        }
        // Tail: steps 56..63 -> physical 40..47, no coda
        for t in 0..8 {
            let s = sched[56 + t];
            assert_eq!(s.physical_layer, 40 + t);
            assert_eq!(s.state_slot, 40 + t);
            assert!(s.coda_idx.is_none());
        }
    }

    #[test]
    fn prompt_park_key_separates_loop_adapter_and_passes() {
        let tokens = [1u32, 2, 3, 4];
        let k_none = PromptParkKey::from_tokens("model_sha", "flist", &tokens);
        let k_t1 =
            PromptParkKey::from_tokens_with_loop("model_sha", "flist", &tokens, "adapter_a", 1);
        let k_t2 =
            PromptParkKey::from_tokens_with_loop("model_sha", "flist", &tokens, "adapter_a", 2);
        let k_other =
            PromptParkKey::from_tokens_with_loop("model_sha", "flist", &tokens, "adapter_b", 2);

        assert_ne!(k_none, k_t1);
        assert_ne!(k_t1, k_t2);
        assert_ne!(k_t2, k_other);
    }

    #[test]
    fn adaptive_loop_halting_boundaries_monotonicity_and_64slot_mirroring() {
        assert_eq!(
            LoopPassesMode::parse("adaptive").unwrap(),
            LoopPassesMode::Adaptive
        );
        assert_eq!(LoopPassesMode::Adaptive.as_str(), "adaptive");

        // Boundary 1: τ = 0.0 ALWAYS runs T = 2 (0-ULP identical to --loop-passes 2)
        let cfg_zero = AdaptiveHaltConfig {
            threshold: 0.0,
            ..Default::default()
        };
        for u in [0.0f32, 0.01, 0.5, 10.0] {
            assert_eq!(cfg_zero.decide_token_passes(u), 2);
        }
        assert_eq!(cfg_zero.decide_window_passes(&[0.0, 0.0, 0.0]), 2);

        // Boundary 2: τ = +∞ ALWAYS runs T = 1 (0-ULP identical to --loop-passes 1)
        let cfg_inf = AdaptiveHaltConfig {
            threshold: f32::INFINITY,
            ..Default::default()
        };
        for u in [0.0f32, 0.01, 0.5, 1e9] {
            assert_eq!(cfg_inf.decide_token_passes(u), 1);
        }
        assert_eq!(cfg_inf.decide_window_passes(&[100.0, 200.0]), 1);

        // Mixed sequence: 75% easy tokens halt early, 25% hard tokens run Pass 1
        let cfg_mid = AdaptiveHaltConfig {
            threshold: 0.20,
            ..Default::default()
        };
        let mut tracker = AdaptiveLoopTracker::default();
        for u in [0.05f32, 0.08, 0.12, 0.35, 0.04, 0.09, 0.15, 0.42] {
            let p = cfg_mid.decide_token_passes(u);
            tracker.record(p, 1);
        }
        assert_eq!(tracker.total_tokens, 8);
        assert_eq!(tracker.pass2_tokens, 2);
        assert_eq!(tracker.early_halted_tokens, 6);
        assert!((tracker.pass2_rate() - 0.25).abs() < 1e-9);

        // Option 2 verify-window decision: window halts iff max uncertainty < threshold
        assert_eq!(cfg_mid.decide_window_passes(&[0.05, 0.10, 0.19]), 1);
        assert_eq!(cfg_mid.decide_window_passes(&[0.05, 0.25, 0.10]), 2);

        // Method A (relative delta norm) & Method B (logit margin uncertainty)
        let d_small = compute_relative_delta_norm(&[1.0, 2.0, 3.0], &[1.01, 2.0, 3.0]);
        let d_large = compute_relative_delta_norm(&[1.0, 2.0, 3.0], &[3.0, -2.0, 3.0]);
        assert!(d_small < 0.01 && d_large > 1.0);
        let u_conf = compute_logit_uncertainty(&[10.0, 1.0, 0.0]);
        let u_tie = compute_logit_uncertainty(&[5.0, 5.0, 0.0]);
        assert!(u_conf < 0.15 && (u_tie - 1.0).abs() < 1e-6);

        // Option 1 state mirroring covers all 16 Pass-1 slots (48..63 -> 16..31)
        for slot in 0..48 {
            assert_eq!(mirror_slot_for_pass1(slot), None);
        }
        for slot in 48..64 {
            assert_eq!(mirror_slot_for_pass1(slot), Some(slot - 32));
        }
    }
}
