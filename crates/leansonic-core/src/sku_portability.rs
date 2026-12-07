//! Runtime Cross-GPU Blackwell Portability Self-Audit (`#479`).
//!
//! Validates the Lean 4 `CrossSkuPortability.lean` invariants against both the
//! generated static tables (`DYNAMIC_SMEM_OPTIN_TABLE`, `BlackwellArch` dispatch,
//! `VramAdmission` across discrete + unified topologies) and, when a CUDA GPU is
//! present, live Blackwell device properties.

use crate::cuda_ffi::{
    resolve_nvrtc_blackwell_targets, CudaContextHandle, CU_DEVICE_ATTRIBUTE_INTEGRATED,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
};
use crate::generated_sku_portability::{
    BlackwellArch, MemoryTopology, BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES,
    BLACKWELL_MAX_OPTIN_SMEM_BYTES, DYNAMIC_SMEM_OPTIN_TABLE, SKU_PORTABILITY_THEOREM_COUNT,
};
use crate::generated_spec::{SM120_MAX_SMEM_PER_SM_BYTES, SM120_REGS_PER_SM};
use crate::vram_admission::{solve_vram_plan, AdmissionResult, KvMode, ModelFootprint};

/// Static + optional live-GPU Blackwell portability self-audit (`leansonic --audit-sku-portability`).
pub fn run_sku_portability_audit() -> Result<String, String> {
    let mut lines = Vec::new();
    lines.push(format!(
        "[LeanSonic SKU Portability Audit (#479)] Lean 4 universal theorems: {SKU_PORTABILITY_THEOREM_COUNT}/6"
    ));

    // 1. Validate Lean-emitted dynamic SMEM opt-in table (Theorem 5).
    let mut seen = std::collections::BTreeSet::new();
    let mut max_optin = 0usize;
    for entry in DYNAMIC_SMEM_OPTIN_TABLE {
        if entry.kernel_name.is_empty() {
            return Err("empty kernel_name in DYNAMIC_SMEM_OPTIN_TABLE".into());
        }
        if !seen.insert(entry.kernel_name) {
            return Err(format!(
                "duplicate kernel_name in DYNAMIC_SMEM_OPTIN_TABLE: {}",
                entry.kernel_name
            ));
        }
        if entry.opt_in_bytes < BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES
            || entry.opt_in_bytes > BLACKWELL_MAX_OPTIN_SMEM_BYTES
        {
            return Err(format!(
                "kernel {} opt_in_bytes={} outside [{}..={}]",
                entry.kernel_name,
                entry.opt_in_bytes,
                BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES,
                BLACKWELL_MAX_OPTIN_SMEM_BYTES
            ));
        }
        max_optin = max_optin.max(entry.opt_in_bytes);
    }
    lines.push(format!(
        "  [PASS] Dynamic SMEM opt-in table: {} kernels verified in [{}..={}] B (peak {} B)",
        DYNAMIC_SMEM_OPTIN_TABLE.len(),
        BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES,
        BLACKWELL_MAX_OPTIN_SMEM_BYTES,
        max_optin
    ));

    // 2. Validate sm_120a / sm_121a arch dispatch (Theorem 6).
    let t120 = resolve_nvrtc_blackwell_targets("compute_120", BlackwellArch::Sm120a)
        .ok_or_else(|| "missing sm_120a dispatch target".to_string())?;
    let t121 = resolve_nvrtc_blackwell_targets("compute_120", BlackwellArch::Sm121a)
        .ok_or_else(|| "missing sm_121a dispatch target".to_string())?;
    if t120.0 == t121.0 || t120.0 != "sm_120a" || t121.0 != "sm_121a" {
        return Err(format!(
            "invalid Blackwell arch dispatch: sm120a={t120:?}, sm121a={t121:?}"
        ));
    }
    lines.push(format!(
        "  [PASS] Arch dispatch: cc 12.0 -> ({}, {}), cc 12.1 -> ({}, {})",
        t120.0, t120.1, t121.0, t121.1
    ));

    // 3. Validate VramAdmission across both DiscreteVram (16 GB + 459 MiB display) and UnifiedMemory (128 GB).
    let mib = 1024 * 1024;
    let gib = 1024 * mib;
    let fp = ModelFootprint {
        fixed_weights_bytes: 2_600 * mib,
        expert_layers: 24,
        bytes_per_expert_layer: 580 * mib,
        unembed_bytes: 467 * mib,
        cert_head_proxy_bytes: 257 * mib,
        kv_bytes_per_token_fp16: 8 * 8 * 128 * 4,
        kv_bytes_per_token_int8: 8 * 8 * 128 * 2,
        kv_bytes_per_token_nvfp4: 0,
        basin_kv_bytes_per_seq: 128 * mib,
        peak_scratch_bytes: 256 * mib,
        reserve_bytes: 128 * mib,
        is_flist: false,
    };
    for (label, topo, free_bytes) in [
        (
            "16GB-Discrete-Display",
            MemoryTopology::DiscreteVram,
            15 * gib + 100 * mib,
        ),
        (
            "128GB-Unified-GB10",
            MemoryTopology::UnifiedMemory,
            112 * gib,
        ),
    ] {
        match solve_vram_plan(free_bytes, &fp, 2048, 1, KvMode::DenseFp16) {
            AdmissionResult::Admitted(plan) => {
                if plan.total_used_bytes > free_bytes
                    || plan.resident_layers + plan.spilled_layers != fp.expert_layers
                {
                    return Err(format!("VramAdmission violated safety bound on {label}"));
                }
                lines.push(format!(
                    "  [PASS] VramAdmission ({label}, {topo:?}): {}/{} resident, {} spilled, {:.2} GiB <= {:.2} GiB",
                    plan.resident_layers,
                    fp.expert_layers,
                    plan.spilled_layers,
                    plan.total_used_bytes as f64 / gib as f64,
                    free_bytes as f64 / gib as f64
                ));
            }
            AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => {
                return Err(format!("unexpected VramAdmission rejection on {label}"));
            }
        }
    }

    // 4. Live CUDA GPU property verification (when running on a CUDA host).
    match CudaContextHandle::init(0) {
        Ok(ctx) => {
            let (major, minor) = ctx.compute_capability().unwrap_or((0, 0));
            let arch = BlackwellArch::from_compute_capability(major, minor).ok_or_else(|| {
                format!(
                    "active GPU '{}' has unsupported compute capability {}.{} (expected 12.0 or 12.1)",
                    ctx.device_name, major, minor
                )
            })?;
            let sm_count = ctx
                .device_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .unwrap_or(0) as usize;
            let max_smem_sm = ctx
                .device_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
                .unwrap_or(0) as usize;
            let max_smem_optin = ctx
                .device_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                .unwrap_or(0) as usize;
            let regs_sm = ctx
                .device_attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
                .unwrap_or(0) as usize;
            let integrated = ctx.device_attr(CU_DEVICE_ATTRIBUTE_INTEGRATED).unwrap_or(0);
            let topo = if integrated != 0 {
                MemoryTopology::UnifiedMemory
            } else {
                MemoryTopology::DiscreteVram
            };
            let (free_vram, total_vram) = ctx.mem_info()?;
            if sm_count == 0
                || max_smem_sm < SM120_MAX_SMEM_PER_SM_BYTES
                || max_smem_optin < max_optin
                || regs_sm < SM120_REGS_PER_SM
            {
                return Err(format!(
                    "GPU '{}' failed Blackwell resource envelope: sm_count={sm_count}, max_smem_sm={max_smem_sm}, max_smem_optin={max_smem_optin} (need >= {max_optin}), regs_sm={regs_sm}",
                    ctx.device_name
                ));
            }
            lines.push(format!(
                "  [PASS] Live GPU: {} | cc {}.{} ({}) | {topo:?} | {sm_count} SMs | SMEM/SM={} KiB | OptIn={} KiB | Regs/SM={} | VRAM {:.2}/{:.2} GiB",
                ctx.device_name,
                major,
                minor,
                arch.cubin_arch(),
                max_smem_sm / 1024,
                max_smem_optin / 1024,
                regs_sm,
                free_vram as f64 / gib as f64,
                total_vram as f64 / gib as f64
            ));
        }
        Err(_) => {
            lines.push(
                "  [INFO] Live GPU: none detected on this host (CPU-only static contract audit passed)"
                    .to_string(),
            );
        }
    }

    Ok(lines.join("\n"))
}
