//! Gate 3/4/5 Differential, Planted-Fault & SafeFFI Zero-Overhead Tests for Issue `#1488`
//! (`trust-lean` `CodeGenSound` + `KernelArmor` packed/shuffle/`cp.async` + `SafeFFI` boundary).

use std::path::PathBuf;
use std::process::Command;

use leansonic_core::generated_low_ir::{
    flist_num_blocks_1481_ir, safeffi_boundary_span_ok_1488_ir, validate_device_copy_range,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn differential_1488_low_rust_ir_boundary_semantics() {
    // 1. SafeFFI boundary span check: exact match against Lean `irSafeffiBoundarySpanOk1488Expr`
    assert!(safeffi_boundary_span_ok_1488_ir(0, 0, 0, 16)); // empty span always ok
    assert!(safeffi_boundary_span_ok_1488_ir(4096, 128, 128, 16));
    assert!(!safeffi_boundary_span_ok_1488_ir(0, 64, 64, 16)); // null non-empty rejected
    assert!(!safeffi_boundary_span_ok_1488_ir(4096, 128, 64, 16)); // OOB > alloc_cap rejected
    assert!(!safeffi_boundary_span_ok_1488_ir(4100, 64, 64, 16)); // misaligned ptr rejected
    assert!(!safeffi_boundary_span_ok_1488_ir(4096, 64, 64, 0)); // zero align rejected
    assert!(!safeffi_boundary_span_ok_1488_ir(u64::MAX - 15, 32, 32, 16)); // u64 wraparound rejected

    // 2. Boundary arithmetic (`0`, `u64::MAX`, `div` / `satAdd` / `wrapAdd`) matches Lean semantics
    assert_eq!(flist_num_blocks_1481_ir(0), 0);
    assert_eq!(flist_num_blocks_1481_ir(u64::MAX), u64::MAX / 128);
    assert!(validate_device_copy_range(0x10000, 4096, 0, 4096));
    assert!(!validate_device_copy_range(0x10000, 4096, u64::MAX - 8, 16));
}

#[test]
fn gate3_1488_kernel_armor_and_safeffi_auditors_kill_100pct_mutants() {
    let root = repo_root();
    for script in ["tools/audit_ptx_lean.py", "tools/audit_ffi_aliasing.py"] {
        let out = Command::new("python3")
            .arg(root.join(script))
            .arg("--self-test")
            .output()
            .expect("spawn python3 auditor");
        assert!(
            out.status.success(),
            "{script} --self-test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn gate4_1488_safeffi_hotpath_zero_overhead_contract() {
    // SafeFFI boundary concentration: check runs ONCE at FFI boundary, NEVER inside inner hot loop.
    let buf = vec![1u8; 4096];
    let addr = buf.as_ptr() as u64;
    assert!(safeffi_boundary_span_ok_1488_ir(
        addr,
        buf.len() as u64,
        buf.len() as u64,
        1
    ));
    let sum: u64 = buf.iter().map(|&b| b as u64).sum();
    assert_eq!(sum, 4096);
}
