//! REAP Binary Direct-Slice Expert Pruning & Opt-In Dynamic Routing Cutoff (`#1146`).
//!
//! Zero-dependency pure-Rust implementation governed by Lean 4 SSOT
//! (`spec/LeanSonic/Proofs/ServingAndPrompt/ReapExpertPruning1146.lean`):
//!
//! 1. **Offline Binary Direct-Slice Expert Pruning (REAP)**:
//!    Slices packed MoE expert tensors (`[num_experts, ...]`) and router rows (`gate.weight`)
//!    directly at byte granularity without dequantization or re-quantization, and verifies
//!    **100% SHA-256 byte identity** across every retained expert slice and every preserved
//!    non-expert / shared-expert tensor.
//! 2. **Opt-In Dynamic Routing Weight Cutoff (Default OFF = `0 bps`)**:
//!    Strictly disabled by default (`0-ULP` bit-exact identity). When explicitly enabled
//!    (`0 < threshold_bps < 10000`), skips tail low-weight experts once cumulative normalized
//!    routing weight reaches `threshold_bps / 10000` while unconditionally retaining top-1.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

use crate::generated_low_ir::{
    reap_dynamic_keep_expert_1146_ir, reap_dynamic_prune_enabled_1146_ir,
    reap_keep_plan_valid_1146_ir,
};
use crate::generated_spec::{REAP_DYNAMIC_PRUNE_DEFAULT_BPS_SSOT, REAP_ROUTING_BPS_SCALE_SSOT};
use crate::safetensors::MappedSafeTensors;
use crate::sha256::sha256_hex;

/// Validated expert keep-mask and deterministic `old -> new` router/expert index bijection (`#1146`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReapKeepPlan {
    pub num_experts: usize,
    pub top_k: usize,
    /// Strictly increasing sorted list of retained original expert indices in `0..num_experts`.
    pub keep_indices: Vec<usize>,
    /// Bijection table `old_idx -> Some(new_idx)` (or `None` if pruned).
    pub old_to_new: Vec<Option<usize>>,
}

impl ReapKeepPlan {
    /// Builds and validates a `ReapKeepPlan` against Lean 4 `reap_keep_plan_valid_1146_ir`.
    pub fn new(
        num_experts: usize,
        top_k: usize,
        mut keep_indices: Vec<usize>,
    ) -> Result<Self, String> {
        keep_indices.sort_unstable();
        let raw_len = keep_indices.len();
        keep_indices.dedup();
        if keep_indices.len() != raw_len {
            return Err("REAP keep_indices contains duplicate expert indices".to_string());
        }
        if keep_indices.iter().any(|&e| e >= num_experts) {
            return Err(format!(
                "REAP keep_indices contains out-of-range expert index (>= {num_experts})"
            ));
        }
        if !reap_keep_plan_valid_1146_ir(
            num_experts as u64,
            keep_indices.len() as u64,
            top_k as u64,
            1,
        ) {
            return Err(format!(
                "REAP keep plan violates Lean 4 SSOT bounds: need 0 < top_k ({top_k}) <= kept ({}) <= num_experts ({num_experts})",
                keep_indices.len()
            ));
        }
        let mut old_to_new = vec![None; num_experts];
        for (new_idx, &old_idx) in keep_indices.iter().enumerate() {
            old_to_new[old_idx] = Some(new_idx);
        }
        Ok(Self {
            num_experts,
            top_k,
            keep_indices,
            old_to_new,
        })
    }

    #[inline]
    pub fn kept_experts(&self) -> usize {
        self.keep_indices.len()
    }

    #[inline]
    pub fn pruned_experts(&self) -> usize {
        self.num_experts.saturating_sub(self.keep_indices.len())
    }
}

/// Classification of a SafeTensors tensor for REAP binary direct-slicing (`#1146`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReapTensorRole {
    /// Stacked axis-0 routed expert weight/scale or router row (`shape[0] == num_experts`).
    StackedRoutedAxis0,
    /// Per-expert split tensor (`...experts.<old_idx>.<suffix>`).
    PerExpertSplit {
        prefix: String,
        old_idx: usize,
        suffix: String,
    },
    /// Shared expert, vision, attention, norm, embedding, or unrelated tensor (100% preserved).
    PreservedVerbatim,
}

/// Classifies whether a tensor name + shape is a prunable routed MoE tensor or must be
/// preserved 100% verbatim (`reap_non_expert_tensor_preserved_1146`).
pub fn classify_reap_tensor(name: &str, shape: &[usize], num_experts: usize) -> ReapTensorRole {
    // Shared experts, vision towers, embeddings, attention, norms are NEVER pruned.
    if name.contains("shared_expert")
        || name.contains("shared_experts")
        || name.contains("vision")
        || name.contains("self_attn")
        || name.contains("linear_attn")
        || name.contains("embed_tokens")
        || name.contains("lm_head")
    {
        return ReapTensorRole::PreservedVerbatim;
    }

    // Per-expert split naming: `...experts.<idx>.<rest>`
    if let Some(pos) = name.find("experts.") {
        let after = &name[pos + "experts.".len()..];
        if let Some(dot) = after.find('.') {
            if let Ok(old_idx) = after[..dot].parse::<usize>() {
                if old_idx < num_experts {
                    return ReapTensorRole::PerExpertSplit {
                        prefix: name[..pos + "experts.".len()].to_string(),
                        old_idx,
                        suffix: after[dot..].to_string(),
                    };
                }
            }
        }
    }

    // Stacked axis-0 routed expert weights/scales or router gate rows (`shape[0] == num_experts`)
    let is_routed_name = name.contains(".experts.")
        || name.ends_with(".mlp.gate.weight")
        || name.ends_with(".mlp.gate.bias")
        || name.ends_with(".block_sparse_moe.gate.weight")
        || name.ends_with(".router.weight");
    if is_routed_name && shape.first().copied() == Some(num_experts) {
        return ReapTensorRole::StackedRoutedAxis0;
    }

    ReapTensorRole::PreservedVerbatim
}

/// Slices a stacked axis-0 binary tensor `[num_experts, ...]` directly at byte granularity
/// without dequantization or re-quantization (`#1146`).
pub fn slice_stacked_expert_bytes(
    src: &[u8],
    plan: &ReapKeepPlan,
) -> Result<(Vec<u8>, usize), String> {
    if plan.num_experts == 0 || !src.len().is_multiple_of(plan.num_experts) {
        return Err(format!(
            "tensor byte len {} is not divisible by num_experts {}",
            src.len(),
            plan.num_experts
        ));
    }
    let stride_bytes = src.len() / plan.num_experts;
    if !reap_keep_plan_valid_1146_ir(
        plan.num_experts as u64,
        plan.kept_experts() as u64,
        plan.top_k as u64,
        stride_bytes as u64,
    ) {
        return Err(format!(
            "REAP slice rejected by Lean 4 SSOT: stride_bytes={stride_bytes}, kept={}, E={}, K={}",
            plan.kept_experts(),
            plan.num_experts,
            plan.top_k
        ));
    }
    let out_bytes = plan
        .kept_experts()
        .checked_mul(stride_bytes)
        .ok_or_else(|| "REAP compacted byte size overflow".to_string())?;
    let mut dst = Vec::with_capacity(out_bytes);
    for &old_idx in &plan.keep_indices {
        let start = old_idx * stride_bytes;
        dst.extend_from_slice(&src[start..start + stride_bytes]);
    }
    Ok((dst, stride_bytes))
}

/// SHA-256 verification summary emitted after REAP binary direct-slice pruning (`#1146`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReapPruneReport {
    pub num_experts_before: usize,
    pub num_experts_after: usize,
    pub stacked_tensors_sliced: usize,
    pub split_expert_tensors_kept: usize,
    pub split_expert_tensors_pruned: usize,
    pub verbatim_tensors_preserved: usize,
    pub verified_expert_slices_sha256: usize,
    pub verified_verbatim_tensors_sha256: usize,
    pub input_tensor_bytes: u64,
    pub output_tensor_bytes: u64,
}

fn json_escape_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

static REAP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Rejects any `dst_path` that aliases `src_path` (identical path, relative/canonical alias,
/// symlink to `src`, symlinked parent dir, or hardlink sharing the same `(dev, ino)`),
/// before opening or truncating any output file (`#1161`).
fn ensure_distinct_src_dst(src_path: &Path, dst_path: &Path) -> Result<(), String> {
    if src_path == dst_path {
        return Err(format!(
            "REAP #1161: dst `{}` must not be the same file as src `{}`",
            dst_path.display(),
            src_path.display()
        ));
    }

    let src_meta = fs::metadata(src_path)
        .map_err(|e| format!("stat src safetensors {}: {e}", src_path.display()))?;
    let src_canon = fs::canonicalize(src_path)
        .map_err(|e| format!("canonicalize src safetensors {}: {e}", src_path.display()))?;

    // If `dst_path` already exists (following symlinks), check both `(dev, ino)` (catches
    // hardlinks and symlinks to hardlinks) and canonical path equality.
    if let Ok(dst_meta) = fs::metadata(dst_path) {
        #[cfg(unix)]
        if src_meta.dev() == dst_meta.dev() && src_meta.ino() == dst_meta.ino() {
            return Err(format!(
                "REAP #1161: dst `{}` aliases src `{}` (same inode dev={} ino={}); refusing in-place overwrite",
                dst_path.display(),
                src_path.display(),
                src_meta.dev(),
                src_meta.ino()
            ));
        }
        if let Ok(dst_canon) = fs::canonicalize(dst_path) {
            if dst_canon == src_canon {
                return Err(format!(
                    "REAP #1161: dst `{}` resolves to src `{}`; refusing in-place overwrite",
                    dst_path.display(),
                    src_path.display()
                ));
            }
        }
    }

    // Also resolve `dst_path`'s parent directory canonically to catch symlinked parent dirs
    // or non-canonical relative paths pointing to `src_canon`.
    if let Some(file_name) = dst_path.file_name() {
        let parent = match dst_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(parent_canon) = fs::canonicalize(parent) {
            if parent_canon.join(file_name) == src_canon {
                return Err(format!(
                    "REAP #1161: dst `{}` resolves via parent dir to src `{}`; refusing in-place overwrite",
                    dst_path.display(),
                    src_path.display()
                ));
            }
        }
    }

    Ok(())
}

/// Allocates a brand-new sibling temporary file next to `dst_path` via `O_CREAT | O_EXCL` so
/// `dst_path` is never truncated or exposed until SHA-256 verification against `src_path` passes (`#1161`).
fn create_reap_staging_file(dst_path: &Path) -> Result<(PathBuf, File), String> {
    let parent = match dst_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = dst_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("reap_out.safetensors");
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = REAP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{stem}.reap-tmp-{pid}-{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "create staging safetensors {}: {e}",
                    tmp_path.display()
                ));
            }
        }
    }
    Err(format!(
        "failed to allocate unique staging file next to {}",
        dst_path.display()
    ))
}

/// Offline pure-Rust binary direct-slice expert pruning of a SafeTensors shard (`#1146`, `#1161`).
///
/// Rejects any `dst_path` aliasing `src_path` (same path, symlink, or hardlink), writes to a
/// sibling temporary file, verifies **100% SHA-256 byte identity** AND exact plan-matched tensor
/// and slice verification counts against the untouched `src_path`, and only then atomically
/// renames the verified staging file to `dst_path`.
pub fn prune_safetensors_binary_slice(
    src_path: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
    plan: &ReapKeepPlan,
) -> Result<ReapPruneReport, String> {
    let src_path = src_path.as_ref();
    let dst_path = dst_path.as_ref();
    ensure_distinct_src_dst(src_path, dst_path)?;
    let src = MappedSafeTensors::open(src_path)
        .map_err(|e| format!("open src safetensors {}: {e}", src_path.display()))?;

    let mut names: Vec<&str> = src.tensor_names().collect();
    names.sort_unstable();

    let mut out_entries: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut stacked_tensors_sliced = 0usize;
    let mut split_expert_tensors_kept = 0usize;
    let mut split_expert_tensors_pruned = 0usize;
    let mut verbatim_tensors_preserved = 0usize;
    let mut input_tensor_bytes = 0u64;
    let mut output_tensor_bytes = 0u64;

    for name in &names {
        let tv = src
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}`"))?;
        input_tensor_bytes = input_tensor_bytes.saturating_add(tv.data.len() as u64);
        match classify_reap_tensor(name, tv.shape, plan.num_experts) {
            ReapTensorRole::StackedRoutedAxis0 => {
                let (sliced, _stride) = slice_stacked_expert_bytes(tv.data, plan)?;
                let mut new_shape = tv.shape.to_vec();
                new_shape[0] = plan.kept_experts();
                output_tensor_bytes = output_tensor_bytes.saturating_add(sliced.len() as u64);
                out_entries.insert(
                    (*name).to_string(),
                    (tv.dtype.to_string(), new_shape, sliced),
                );
                stacked_tensors_sliced += 1;
            }
            ReapTensorRole::PerExpertSplit {
                prefix,
                old_idx,
                suffix,
            } => {
                if let Some(new_idx) = plan.old_to_new[old_idx] {
                    let new_name = format!("{prefix}{new_idx}{suffix}");
                    output_tensor_bytes = output_tensor_bytes.saturating_add(tv.data.len() as u64);
                    out_entries.insert(
                        new_name,
                        (tv.dtype.to_string(), tv.shape.to_vec(), tv.data.to_vec()),
                    );
                    split_expert_tensors_kept += 1;
                } else {
                    split_expert_tensors_pruned += 1;
                }
            }
            ReapTensorRole::PreservedVerbatim => {
                output_tensor_bytes = output_tensor_bytes.saturating_add(tv.data.len() as u64);
                out_entries.insert(
                    (*name).to_string(),
                    (tv.dtype.to_string(), tv.shape.to_vec(), tv.data.to_vec()),
                );
                verbatim_tensors_preserved += 1;
            }
        }
    }

    // Serialize deterministic SafeTensors header (8-byte LE header len + UTF-8 JSON + data)
    let mut offset = 0usize;
    let mut header = String::from("{");
    let mut first = true;
    for (name, (dtype, shape, bytes)) in &out_entries {
        if !first {
            header.push(',');
        }
        first = false;
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| "REAP output safetensors offset overflow".to_string())?;
        header.push_str(&json_escape_key(name));
        header.push_str(":{\"dtype\":");
        header.push_str(&json_escape_key(dtype));
        header.push_str(",\"shape\":[");
        for (i, dim) in shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&dim.to_string());
        }
        header.push_str(&format!("],\"data_offsets\":[{offset},{end}]}}"));
        offset = end;
    }
    header.push('}');
    // Pad JSON header with trailing spaces so data_base = 8 + header_len is 8-byte aligned
    while !(8 + header.len()).is_multiple_of(8) {
        header.push(' ');
    }

    let expected_expert_slices = stacked_tensors_sliced
        .checked_mul(plan.kept_experts())
        .and_then(|n| n.checked_add(split_expert_tensors_kept))
        .ok_or_else(|| "REAP expected verified slice count overflow".to_string())?;
    let expected_verbatim_tensors = verbatim_tensors_preserved;

    let (tmp_path, mut f) = create_reap_staging_file(dst_path)?;
    let write_res = (|| -> Result<(), String> {
        f.write_all(&(header.len() as u64).to_le_bytes())
            .and_then(|()| f.write_all(header.as_bytes()))
            .map_err(|e| format!("write safetensors header: {e}"))?;
        for (_dtype, _shape, bytes) in out_entries.values() {
            f.write_all(bytes)
                .map_err(|e| format!("write safetensors tensor bytes: {e}"))?;
        }
        f.flush()
            .map_err(|e| format!("flush safetensors output: {e}"))?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    let verify_res = verify_pruned_safetensors_sha256(src_path, &tmp_path, plan);
    let (verified_expert_slices_sha256, verified_verbatim_tensors_sha256) = match verify_res {
        Ok(counts) => counts,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };

    if verified_expert_slices_sha256 != expected_expert_slices
        || verified_verbatim_tensors_sha256 != expected_verbatim_tensors
    {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "REAP #1161: verification count mismatch against prune plan: expected ({expected_expert_slices} slices, {expected_verbatim_tensors} verbatim), got ({verified_expert_slices_sha256} slices, {verified_verbatim_tensors_sha256} verbatim)"
        ));
    }

    // Re-check aliasing right before atomic publish so concurrent symlink/hardlink swaps fail closed.
    if let Err(e) = ensure_distinct_src_dst(src_path, dst_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, dst_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "publish verified safetensors {} -> {}: {e}",
            tmp_path.display(),
            dst_path.display()
        ));
    }

    Ok(ReapPruneReport {
        num_experts_before: plan.num_experts,
        num_experts_after: plan.kept_experts(),
        stacked_tensors_sliced,
        split_expert_tensors_kept,
        split_expert_tensors_pruned,
        verbatim_tensors_preserved,
        verified_expert_slices_sha256,
        verified_verbatim_tensors_sha256,
        input_tensor_bytes,
        output_tensor_bytes,
    })
}

/// Verifies **100% SHA-256 byte identity** between every retained expert slice & preserved
/// non-expert/shared-expert tensor in `dst_path` versus `src_path` (`#1146`, `#1161`).
pub fn verify_pruned_safetensors_sha256(
    src_path: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
    plan: &ReapKeepPlan,
) -> Result<(usize, usize), String> {
    let src_path = src_path.as_ref();
    let dst_path = dst_path.as_ref();
    ensure_distinct_src_dst(src_path, dst_path)?;
    let src = MappedSafeTensors::open(src_path)
        .map_err(|e| format!("open src for sha256 verify: {e}"))?;
    let dst = MappedSafeTensors::open(dst_path)
        .map_err(|e| format!("open dst for sha256 verify: {e}"))?;

    let mut names: Vec<&str> = src.tensor_names().collect();
    names.sort_unstable();

    let mut verified_slices = 0usize;
    let mut verified_verbatim = 0usize;
    let mut expected_dst_tensors = 0usize;

    for name in names {
        let stv = src
            .get(name)
            .ok_or_else(|| format!("missing src tensor `{name}`"))?;
        match classify_reap_tensor(name, stv.shape, plan.num_experts) {
            ReapTensorRole::StackedRoutedAxis0 => {
                let dtv = dst
                    .get(name)
                    .ok_or_else(|| format!("missing dst sliced tensor `{name}`"))?;
                if dtv.shape.first().copied() != Some(plan.kept_experts()) {
                    return Err(format!(
                        "dst tensor `{name}` shape[0] mismatch: expected {}, got {:?}",
                        plan.kept_experts(),
                        dtv.shape
                    ));
                }
                let stride = stv.data.len() / plan.num_experts;
                if dtv.data.len() != plan.kept_experts() * stride {
                    return Err(format!(
                        "dst tensor `{name}` byte length mismatch: expected {}, got {}",
                        plan.kept_experts() * stride,
                        dtv.data.len()
                    ));
                }
                for (new_idx, &old_idx) in plan.keep_indices.iter().enumerate() {
                    let s_slice = &stv.data[old_idx * stride..(old_idx + 1) * stride];
                    let d_slice = &dtv.data[new_idx * stride..(new_idx + 1) * stride];
                    let s_sha = sha256_hex(s_slice);
                    let d_sha = sha256_hex(d_slice);
                    if s_sha != d_sha {
                        return Err(format!(
                            "SHA-256 mismatch on `{name}` expert old={old_idx} -> new={new_idx}: src={s_sha} != dst={d_sha}"
                        ));
                    }
                    verified_slices += 1;
                }
                expected_dst_tensors += 1;
            }
            ReapTensorRole::PerExpertSplit {
                prefix,
                old_idx,
                suffix,
            } => {
                if let Some(new_idx) = plan.old_to_new[old_idx] {
                    let new_name = format!("{prefix}{new_idx}{suffix}");
                    let dtv = dst
                        .get(&new_name)
                        .ok_or_else(|| format!("missing dst re-indexed expert `{new_name}`"))?;
                    let s_sha = sha256_hex(stv.data);
                    let d_sha = sha256_hex(dtv.data);
                    if s_sha != d_sha {
                        return Err(format!(
                            "SHA-256 mismatch on split expert `{name}` -> `{new_name}`: src={s_sha} != dst={d_sha}"
                        ));
                    }
                    verified_slices += 1;
                    expected_dst_tensors += 1;
                }
            }
            ReapTensorRole::PreservedVerbatim => {
                let dtv = dst
                    .get(name)
                    .ok_or_else(|| format!("missing preserved tensor `{name}`"))?;
                if dtv.shape != stv.shape || dtv.dtype != stv.dtype {
                    return Err(format!("preserved tensor `{name}` metadata drift"));
                }
                let s_sha = sha256_hex(stv.data);
                let d_sha = sha256_hex(dtv.data);
                if s_sha != d_sha {
                    return Err(format!(
                        "SHA-256 mismatch on preserved tensor `{name}`: src={s_sha} != dst={d_sha}"
                    ));
                }
                verified_verbatim += 1;
                expected_dst_tensors += 1;
            }
        }
    }

    let actual_dst_tensors = dst.tensor_names().count();
    if actual_dst_tensors != expected_dst_tensors {
        return Err(format!(
            "REAP #1161: dst tensor count mismatch: expected {expected_dst_tensors}, got {actual_dst_tensors}"
        ));
    }

    Ok((verified_slices, verified_verbatim))
}

/// Opt-in runtime dynamic routing weight threshold configuration (`#1146`).
///
/// Default is `0` (`REAP_DYNAMIC_PRUNE_DEFAULT_BPS_SSOT`), strictly disabled for `0-ULP`
/// non-interference on the default execution path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReapDynamicRoutingConfig {
    /// Cumulative routing probability cutoff in basis points (`0` = OFF, `8500` = `85.00%`).
    pub threshold_bps: u64,
    /// When `true` and pruning drops >=1 tail expert, renormalize retained weights to preserve sum.
    pub renormalize_kept: bool,
}

impl Default for ReapDynamicRoutingConfig {
    fn default() -> Self {
        Self {
            threshold_bps: REAP_DYNAMIC_PRUNE_DEFAULT_BPS_SSOT,
            renormalize_kept: true,
        }
    }
}

impl ReapDynamicRoutingConfig {
    #[inline]
    pub fn is_enabled(self) -> bool {
        reap_dynamic_prune_enabled_1146_ir(self.threshold_bps)
    }

    /// Reads optional opt-in cutoff from `LEANSONIC_DYNAMIC_EXPERT_PRUNE_BPS` (default OFF = `0`).
    pub fn from_env() -> Self {
        let bps = std::env::var("LEANSONIC_DYNAMIC_EXPERT_PRUNE_BPS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(REAP_DYNAMIC_PRUNE_DEFAULT_BPS_SSOT);
        Self {
            threshold_bps: bps,
            renormalize_kept: true,
        }
    }
}

/// Applies opt-in cumulative routing weight cutoff to descending weight-sorted `(expert_id, weight)`
/// pairs (`#1146`).
///
/// - When `cfg.is_enabled() == false` (default `threshold_bps = 0`): returns an exact `0-ULP`
///   bit-identical copy of `sorted_routed`.
/// - When enabled (`0 < threshold_bps < 10000`): unconditionally retains rank `0` (top-1) and
///   keeps subsequent experts while cumulative prior normalized mass `< threshold_bps / 10000`
///   under Lean 4 `reap_dynamic_keep_expert_1146_ir`.
pub fn apply_dynamic_routing_cutoff(
    sorted_routed: &[(usize, f32)],
    cfg: ReapDynamicRoutingConfig,
) -> Vec<(usize, f32)> {
    if !cfg.is_enabled() || sorted_routed.is_empty() {
        return sorted_routed.to_vec();
    }
    let total_w: f64 = sorted_routed
        .iter()
        .map(|&(_, w)| (w.max(0.0)) as f64)
        .sum();
    if total_w <= 0.0 {
        return sorted_routed.to_vec();
    }
    let mut kept = Vec::with_capacity(sorted_routed.len());
    let mut cum_before = 0.0f64;
    for (rank, &(eid, w)) in sorted_routed.iter().enumerate() {
        let cum_before_bps =
            ((cum_before / total_w) * (REAP_ROUTING_BPS_SCALE_SSOT as f64)).floor() as u64;
        if reap_dynamic_keep_expert_1146_ir(cfg.threshold_bps, rank as u64, cum_before_bps) {
            kept.push((eid, w));
        }
        cum_before += (w.max(0.0)) as f64;
    }
    if cfg.renormalize_kept && kept.len() < sorted_routed.len() {
        let kept_sum: f64 = kept.iter().map(|&(_, w)| (w.max(0.0)) as f64).sum();
        if kept_sum > 0.0 {
            let scale = (total_w / kept_sum) as f32;
            for (_, w) in &mut kept {
                *w *= scale;
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (i, (name, dtype, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let end = offset + data.len();
            header.push_str(&json_escape_key(name));
            header.push_str(":{\"dtype\":");
            header.push_str(&json_escape_key(dtype));
            header.push_str(",\"shape\":[");
            for (j, d) in shape.iter().enumerate() {
                if j > 0 {
                    header.push(',');
                }
                header.push_str(&d.to_string());
            }
            header.push_str(&format!("],\"data_offsets\":[{offset},{end}]}}"));
            offset = end;
        }
        header.push('}');
        while !(8 + header.len()).is_multiple_of(8) {
            header.push(' ');
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
        f.flush().unwrap();
    }

    #[test]
    fn red_green_1146_reap_plan_validation_binary_slice_sha256_and_tamper_detection() {
        // 1. Lean 4 SSOT plan validation rejects invalid plans
        assert!(ReapKeepPlan::new(384, 8, vec![0, 1, 2]).is_err()); // kept < top_k
        assert!(ReapKeepPlan::new(8, 2, vec![0, 1, 1]).is_err()); // duplicate
        assert!(ReapKeepPlan::new(8, 2, vec![0, 8]).is_err()); // out of range
        assert!(ReapKeepPlan::new(8, 0, vec![0, 1]).is_err()); // top_k == 0

        // 2. Real-scale 384 -> 312 (18.75% pruned) stacked + split + shared + attention SafeTensors roundtrip
        let num_experts = 384usize;
        let top_k = 8usize;
        let keep: Vec<usize> = (0..num_experts).filter(|e| e % 16 < 13).collect(); // 312 kept
        assert_eq!(keep.len(), 312);
        let plan = ReapKeepPlan::new(num_experts, top_k, keep.clone()).unwrap();
        assert_eq!(plan.kept_experts(), 312);
        assert_eq!(plan.pruned_experts(), 72);

        let stride_w = 64usize; // packed FP4/FLIST bytes per expert
        let stride_router = 16usize; // router row bytes per expert
        let mut experts_w = vec![0u8; num_experts * stride_w];
        let mut router_w = vec![0u8; num_experts * stride_router];
        for e in 0..num_experts {
            for b in 0..stride_w {
                experts_w[e * stride_w + b] = ((e * 17 + b * 3) & 0xFF) as u8;
            }
            for b in 0..stride_router {
                router_w[e * stride_router + b] = ((e * 31 + b * 7 + 5) & 0xFF) as u8;
            }
        }
        let shared_w = vec![0xA5u8; 256];
        let attn_w = vec![0x5Au8; 512];

        let dir = std::env::temp_dir().join(format!("leansonic_reap_1146_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("model_orig.safetensors");
        let dst_path = dir.join("model_reap312.safetensors");

        write_test_safetensors(
            &src_path,
            &[
                (
                    "model.layers.0.mlp.experts.gate_up_proj.weight",
                    "U8",
                    &[num_experts, stride_w],
                    &experts_w,
                ),
                (
                    "model.layers.0.mlp.gate.weight",
                    "BF16",
                    &[num_experts, stride_router / 2],
                    &router_w,
                ),
                (
                    "model.layers.0.mlp.shared_expert.gate_proj.weight",
                    "BF16",
                    &[16, 8],
                    &shared_w,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    &[16, 16],
                    &attn_w,
                ),
            ],
        );

        let report = prune_safetensors_binary_slice(&src_path, &dst_path, &plan).unwrap();
        assert_eq!(report.num_experts_before, 384);
        assert_eq!(report.num_experts_after, 312);
        assert_eq!(report.stacked_tensors_sliced, 2);
        assert_eq!(report.verbatim_tensors_preserved, 2);
        assert_eq!(report.verified_expert_slices_sha256, 312 * 2);
        assert_eq!(report.verified_verbatim_tensors_sha256, 2);
        assert!(report.output_tensor_bytes < report.input_tensor_bytes);

        // Verify router row re-indexing bijection matches `keep_indices` byte-for-byte
        let dst_st = MappedSafeTensors::open(&dst_path).unwrap();
        let dst_router = dst_st.get("model.layers.0.mlp.gate.weight").unwrap();
        assert_eq!(dst_router.shape, &[312, stride_router / 2]);
        for (new_idx, &old_idx) in keep.iter().enumerate() {
            assert_eq!(
                &dst_router.data[new_idx * stride_router..(new_idx + 1) * stride_router],
                &router_w[old_idx * stride_router..(old_idx + 1) * stride_router]
            );
        }

        // Red→Green tamper detection: flipping 1 bit in dst MUST fail SHA-256 audit!
        let mut raw = fs::read(&dst_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&dst_path, &raw).unwrap();
        let tamper_err = verify_pruned_safetensors_sha256(&src_path, &dst_path, &plan).unwrap_err();
        assert!(
            tamper_err.contains("SHA-256 mismatch"),
            "expected SHA-256 tamper rejection, got: {tamper_err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1146_opt_in_dynamic_routing_cutoff_zero_ulp_default_and_top1_guarantee() {
        let routed = vec![
            (11usize, 0.50f32),
            (42usize, 0.36f32), // cum before = 0.50 < 0.85 -> KEPT (cum after = 0.86 >= 0.85)
            (7usize, 0.09f32),  // cum before = 0.86 >= 0.85 -> PRUNED
            (99usize, 0.05f32), // cum before = 0.95 >= 0.85 -> PRUNED
        ];

        // 1. Default OFF (`threshold_bps = 0`): 100% 0-ULP bit-exact identity
        let def = ReapDynamicRoutingConfig::default();
        assert!(!def.is_enabled());
        let out_off = apply_dynamic_routing_cutoff(&routed, def);
        assert_eq!(out_off.len(), routed.len());
        for (a, b) in out_off.iter().zip(routed.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits(), "default OFF must be 0-ULP");
        }

        // 2. Opt-in 85% (`8500 bps`): keeps top-2 (50% + 36% = 86%), skips tail 2 experts, preserves weight sum
        let cfg85 = ReapDynamicRoutingConfig {
            threshold_bps: 8500,
            renormalize_kept: true,
        };
        assert!(cfg85.is_enabled());
        let out85 = apply_dynamic_routing_cutoff(&routed, cfg85);
        assert_eq!(out85.len(), 2);
        assert_eq!(out85[0].0, 11);
        assert_eq!(out85[1].0, 42);
        let sum85: f32 = out85.iter().map(|&(_, w)| w).sum();
        assert!((sum85 - 1.0).abs() < 1e-6);

        // 3. Extreme cutoff (`1 bps`): top-1 (`rank == 0`) is UNCONDITIONALLY retained!
        let cfg_min = ReapDynamicRoutingConfig {
            threshold_bps: 1,
            renormalize_kept: true,
        };
        let out_min = apply_dynamic_routing_cutoff(&routed, cfg_min);
        assert_eq!(out_min.len(), 1);
        assert_eq!(out_min[0].0, 11);
    }

    #[test]
    fn red_green_1161_reject_same_path_aliases_and_verify_independent_output_counts() {
        // Exact #1161 reproducer: single F32 router `model.layers.0.mlp.gate.weight` [9, 1],
        // values 0.0..=8.0, pruning expert 0 -> keep 1..=8 (36 B -> 32 B).
        let mut gate_bytes = Vec::with_capacity(9 * 4);
        for v in 0..9u32 {
            gate_bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
        assert_eq!(gate_bytes.len(), 36);
        let plan = ReapKeepPlan::new(9, 8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "leansonic_reap_1161_{}_{}",
            std::process::id(),
            REAP_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("in.safetensors");
        write_test_safetensors(
            &src_path,
            &[(
                "model.layers.0.mlp.gate.weight",
                "F32",
                &[9, 1],
                &gate_bytes,
            )],
        );
        let orig_raw = fs::read(&src_path).unwrap();
        let orig_sha = sha256_hex(&orig_raw);

        // 1. Direct same path MUST be rejected before touching src
        let same_err = prune_safetensors_binary_slice(&src_path, &src_path, &plan).unwrap_err();
        assert!(same_err.contains("1161"), "unexpected error: {same_err}");
        assert_eq!(sha256_hex(&fs::read(&src_path).unwrap()), orig_sha);

        // 2. Non-canonical relative alias (`dir/./in.safetensors`) MUST be rejected
        let dot_alias = dir.join(".").join("in.safetensors");
        assert!(prune_safetensors_binary_slice(&src_path, &dot_alias, &plan).is_err());
        assert_eq!(sha256_hex(&fs::read(&src_path).unwrap()), orig_sha);

        // 3. Direct verify against self MUST also be rejected
        assert!(verify_pruned_safetensors_sha256(&src_path, &src_path, &plan).is_err());

        // 4. Hardlink & symlink aliases (Unix) MUST be rejected with src hash strictly unchanged
        #[cfg(unix)]
        {
            let hard_alias = dir.join("hard_alias.safetensors");
            fs::hard_link(&src_path, &hard_alias).unwrap();
            let hard_err =
                prune_safetensors_binary_slice(&src_path, &hard_alias, &plan).unwrap_err();
            assert!(hard_err.contains("1161"), "unexpected error: {hard_err}");
            assert_eq!(sha256_hex(&fs::read(&src_path).unwrap()), orig_sha);

            let sym_alias = dir.join("sym_alias.safetensors");
            std::os::unix::fs::symlink(&src_path, &sym_alias).unwrap();
            let sym_err = prune_safetensors_binary_slice(&src_path, &sym_alias, &plan).unwrap_err();
            assert!(sym_err.contains("1161"), "unexpected error: {sym_err}");
            assert_eq!(sha256_hex(&fs::read(&src_path).unwrap()), orig_sha);

            let link_dir = dir.join("dir_link");
            std::os::unix::fs::symlink(&dir, &link_dir).unwrap();
            let via_dir_alias = link_dir.join("in.safetensors");
            assert!(prune_safetensors_binary_slice(&src_path, &via_dir_alias, &plan).is_err());
            assert_eq!(sha256_hex(&fs::read(&src_path).unwrap()), orig_sha);
        }

        // 5. Independent output MUST succeed with exact verified slice/verbatim counts and untouched src
        let dst_path = dir.join("out.safetensors");
        let report = prune_safetensors_binary_slice(&src_path, &dst_path, &plan).unwrap();
        assert_eq!(report.stacked_tensors_sliced, 1);
        assert_eq!(report.split_expert_tensors_kept, 0);
        assert_eq!(report.verbatim_tensors_preserved, 0);
        assert_eq!(report.verified_expert_slices_sha256, 8);
        assert_eq!(report.verified_verbatim_tensors_sha256, 0);
        assert_eq!(report.input_tensor_bytes, 36);
        assert_eq!(report.output_tensor_bytes, 32);
        assert_eq!(sha256_hex(&fs::read(&src_path).unwrap()), orig_sha);

        // Ensure no staging temp files were left behind
        for entry in fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".reap-tmp-"),
                "leftover temp file found: {name}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
