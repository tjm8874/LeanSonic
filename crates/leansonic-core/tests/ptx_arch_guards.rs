//! Cross-architecture PTX guard regression audit (Issue #366).
//!
//! Ensures every generation-gated inline PTX instruction (`e4m3x2`, `e2m1x2`,
//! `mxf8f6f4`, `mxf4nvf4`, `sub.rn.bf16x2`, `mul.rn.bf16x2`, `griddepcontrol`)
//! in `kernels/*.cu` and `kernels/include/*.cuh` is enclosed in a `#if` arch
//! guard so Ampere (`sm_86`) and Ada (`sm_89`) NVRTC/nvcc builds never regress.

use std::path::PathBuf;

const GATED_PTX_PATTERNS: &[&str] = &[
    "cvt.rn.satfinite.e4m3x2.f32",
    "cvt.rn.satfinite.e2m1x2.f32",
    "kind::mxf8f6f4",
    "kind::mxf4nvf4",
    "sub.rn.bf16x2",
    "mul.rn.bf16x2",
    "griddepcontrol.",
];

fn collect_cuda_sources(dir: &PathBuf, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().and_then(|s| s.to_str()) != Some("tests") {
                    collect_cuda_sources(&p, out);
                }
            } else if matches!(p.extension().and_then(|s| s.to_str()), Some("cu" | "cuh")) {
                out.push(p);
            }
        }
    }
}

#[test]
fn arch_gated_ptx_instructions_have_preprocessor_guards() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kernels_dir = manifest_dir.join("../../kernels");
    let mut files = Vec::new();
    collect_cuda_sources(&kernels_dir, &mut files);
    files.sort();
    assert!(
        !files.is_empty(),
        "expected CUDA kernel sources in kernels/"
    );

    let mut violations = Vec::new();
    for path in files {
        let content = std::fs::read_to_string(&path).expect("read CUDA source");
        let mut arch_guard_stack: Vec<bool> = Vec::new();
        for (idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.starts_with("#if") {
                let is_arch = line.contains("__CUDA_ARCH__")
                    || line.contains("__CUDA_ARCH_FEAT_SM120")
                    || line.contains("__CUDA_ARCH_FEAT_SM121")
                    || line.contains("CERT_HEAD_HAS_SM120_BLOCKSCALE")
                    || line.contains("INK2_HAS_SM120_BLOCKSCALE");
                arch_guard_stack.push(is_arch);
                continue;
            }
            if line.starts_with("#else") {
                if let Some(top) = arch_guard_stack.last_mut() {
                    *top = false;
                }
                continue;
            }
            if line.starts_with("#elif") {
                let is_arch = line.contains("__CUDA_ARCH__")
                    || line.contains("__CUDA_ARCH_FEAT_SM120")
                    || line.contains("__CUDA_ARCH_FEAT_SM121")
                    || line.contains("CERT_HEAD_HAS_SM120_BLOCKSCALE")
                    || line.contains("INK2_HAS_SM120_BLOCKSCALE");
                if let Some(top) = arch_guard_stack.last_mut() {
                    *top = is_arch;
                }
                continue;
            }
            if line.starts_with("#endif") {
                arch_guard_stack.pop();
                continue;
            }
            // Ignore comments
            if line.starts_with("//") || line.starts_with('*') {
                continue;
            }
            let code_part = line.split("//").next().unwrap_or("");
            let guarded = arch_guard_stack.iter().any(|&g| g);
            for pat in GATED_PTX_PATTERNS {
                if code_part.contains(pat) && !guarded {
                    violations.push(format!(
                        "{}:{}: unguarded `{}`",
                        path.display(),
                        idx + 1,
                        pat
                    ));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Found unguarded generation-specific PTX instructions:\n{}",
        violations.join("\n")
    );
}

/// Issue #378: `cp.async.*.L2::cache_hint` must never be emitted on `sm_90+` (`__CUDA_ARCH__ >= 900`),
/// where CUDA 13 `ptxas` can mis-allocate its 64-bit cache descriptor into an odd Uniform Register
/// (`desc[UR1]`, etc.) and crash with `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)`.
#[test]
fn cp_async_l2_cache_hint_guarded_below_sm90() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kernels_dir = manifest_dir.join("../../kernels");
    let mut files = Vec::new();
    collect_cuda_sources(&kernels_dir, &mut files);
    files.sort();

    let mut violations = Vec::new();
    for path in files {
        let content = std::fs::read_to_string(&path).expect("read CUDA source");
        let mut sm8x_only_stack: Vec<bool> = Vec::new();
        for (idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.starts_with("#if") {
                let is_below_sm90 = line.contains("__CUDA_ARCH__") && line.contains("< 900");
                sm8x_only_stack.push(is_below_sm90);
                continue;
            }
            if line.starts_with("#else") {
                if let Some(top) = sm8x_only_stack.last_mut() {
                    *top = false;
                }
                continue;
            }
            if line.starts_with("#elif") {
                let is_below_sm90 = line.contains("__CUDA_ARCH__") && line.contains("< 900");
                if let Some(top) = sm8x_only_stack.last_mut() {
                    *top = is_below_sm90;
                }
                continue;
            }
            if line.starts_with("#endif") {
                sm8x_only_stack.pop();
                continue;
            }
            if line.starts_with("//") || line.starts_with('*') {
                continue;
            }
            let code_part = line.split("//").next().unwrap_or("");
            if code_part.contains("cp.async")
                && code_part.contains("L2::cache_hint")
                && !sm8x_only_stack.iter().any(|&g| g)
            {
                violations.push(format!(
                    "{}:{}: `cp.async.*.L2::cache_hint` must be guarded by `__CUDA_ARCH__ < 900`",
                    path.display(),
                    idx + 1
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Found sm_90+ reachable `cp.async.*.L2::cache_hint` (CUDA 13 odd-UR ptxas hazard, #378):\n{}",
        violations.join("\n")
    );
}
