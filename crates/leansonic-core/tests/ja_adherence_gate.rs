//! Gate 3 Unit & Fixture Verification for `Issue #520` (`Qwen4-35B-A3B` Japanese Adherence Audit).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn ja_adherence_classifier_self_tests_and_fixture_schema_pass() {
    let root = workspace_root();
    let script = root.join("tools").join("audit_ja_adherence.py");
    let out = Command::new("python3")
        .arg(&script)
        .arg("--self-test")
        .current_dir(&root)
        .output()
        .expect("run tools/audit_ja_adherence.py --self-test");
    assert!(
        out.status.success(),
        "audit_ja_adherence.py --self-test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let cjk_gen = root.join("tools").join("gen_cjk_script_tables_1685.py");
    let cjk_out = Command::new("python3")
        .arg(&cjk_gen)
        .arg("--check")
        .current_dir(&root)
        .output()
        .expect("run tools/gen_cjk_script_tables_1685.py --check");
    assert!(
        cjk_out.status.success(),
        "gen_cjk_script_tables_1685.py --check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cjk_out.stdout),
        String::from_utf8_lossy(&cjk_out.stderr),
    );

    let fixture = root
        .join("docs")
        .join("benchmarks")
        .join("fixtures")
        .join("ja_adherence_qwen4.jsonl");
    let raw = fs::read_to_string(&fixture).expect("read ja_adherence_qwen4.jsonl");
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        (50..=100).contains(&lines.len()),
        "expected 50..=100 prompts in ja_adherence_qwen4.jsonl, got {}",
        lines.len()
    );

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for line in &lines {
        for key in ["\"id\":", "\"category\":", "\"prompt\":"] {
            assert!(line.contains(key), "missing {key} in fixture line: {line}");
        }
        for cat in [
            "tech_design",
            "business_keigo",
            "long_narrative",
            "logic_math_ja",
            "strict_ja_only",
        ] {
            if line.contains(&format!("\"category\":\"{cat}\"")) {
                *counts.entry(cat.to_string()).or_insert(0) += 1;
            }
        }
    }
    assert_eq!(counts.len(), 5, "expected all 5 categories, got {counts:?}");
    let first_cnt = *counts.values().next().unwrap();
    assert!(
        counts.values().all(|&c| c == first_cnt),
        "categories must be balanced equally: {counts:?}"
    );
}
