//! Gate 1/2 PTX-level synchronization, SMEM & TMA safety audit (`Issue #698`).
//!
//! Runs `tools/audit_ptx_lean.py --self-test` during `cargo test --workspace` so both
//! the mutation-killing self-test suite (missing `mbarrier`/`cp.async.wait_group`,
//! `+16 B` SMEM overflow, stage buffer overlap, unaligned `bar.sync`) and the full
//! `kernels/` audit execute deterministically without modifying Gate 0 (`ci/`).

use std::path::PathBuf;
use std::process::Command;

#[test]
fn ptx_lean_kernel_safety_audit_and_mutation_kill_suite_pass() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let script = repo_root.join("tools/audit_ptx_lean.py");
    assert!(
        script.is_file(),
        "missing PTX Lean safety auditor: {}",
        script.display()
    );

    let out = Command::new("python3")
        .arg(&script)
        .arg("--self-test")
        .arg("--root")
        .arg(&repo_root)
        .output()
        .expect("failed to execute python3 tools/audit_ptx_lean.py");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "tools/audit_ptx_lean.py failed (status={:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    assert!(
        stdout.contains("[PASS] PTX Lean audit self-test"),
        "missing self-test pass line:\n{stdout}"
    );
    assert!(
        stdout.contains("[PASS] Expanded PTX + MAP self-test"),
        "missing expanded PTX + MAP self-test pass line (#951):\n{stdout}"
    );
    assert!(
        stdout.contains("[PASS] PTX Lean kernel safety audit clean"),
        "missing full-scan pass line:\n{stdout}"
    );
}
