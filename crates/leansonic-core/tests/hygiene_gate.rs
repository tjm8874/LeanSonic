//! Public-repository hygiene & agent-prose budget CI gate (`Issue #511`).
//!
//! Runs `tools/check_hygiene.py` (`--self-test` planted-violation negative controls + `--all`
//! full-repository scan) automatically inside `cargo test --workspace`, and enforces the
//! `<= 3.5 KiB` (`3,584 B`) size ceiling on `.agents/skills/leansonic_contribute/SKILL.md`
//! so agent context bloat cannot silently regress.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SKILL_MD_MAX_BYTES: usize = 3584; // 3.5 KiB hard ceiling (#511 Gate 3)

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn hygiene_checker_passes_self_test_and_full_repo_scan() {
    let root = repo_root();
    let script = root.join("tools/check_hygiene.py");
    assert!(script.is_file(), "missing {}", script.display());

    let self_test = Command::new("python3")
        .arg(&script)
        .arg("--self-test")
        .current_dir(&root)
        .output()
        .expect("spawn python3 tools/check_hygiene.py --self-test");
    assert!(
        self_test.status.success(),
        "check_hygiene.py --self-test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&self_test.stdout),
        String::from_utf8_lossy(&self_test.stderr),
    );

    let full_scan = Command::new("python3")
        .arg(&script)
        .arg("--all")
        .current_dir(&root)
        .output()
        .expect("spawn python3 tools/check_hygiene.py --all");
    assert!(
        full_scan.status.success(),
        "check_hygiene.py --all failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&full_scan.stdout),
        String::from_utf8_lossy(&full_scan.stderr),
    );
}

#[test]
fn agent_skill_md_stays_within_context_budget() {
    let root = repo_root();
    let skill_path = root.join(".agents/skills/leansonic_contribute/SKILL.md");
    let raw = fs::read(&skill_path).expect("read .agents/skills/leansonic_contribute/SKILL.md");
    assert!(
        raw.len() <= SKILL_MD_MAX_BYTES,
        "SKILL.md ({} B) exceeds 3.5 KiB ({} B) context budget (#511): convert rules to CI/Lean/tests instead of adding prose",
        raw.len(),
        SKILL_MD_MAX_BYTES,
    );
    let gates_sh = root.join("tools/check_all_gates.sh");
    assert!(gates_sh.is_file(), "missing {}", gates_sh.display());
}
