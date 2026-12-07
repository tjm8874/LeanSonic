//! Gate 3 & Gate 4 Self-Test + Schema Verification for `Issue #522` (`Looped-Qwen4-35B-A3B`).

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
fn qwen4_looped_eval_harness_self_tests_and_receipt_schema_pass() {
    let root = workspace_root();
    let script = root.join("tools").join("eval_qwen4_looped.py");
    let out = Command::new("python3")
        .arg(&script)
        .arg("--self-test")
        .current_dir(&root)
        .output()
        .expect("run tools/eval_qwen4_looped.py --self-test");
    assert!(
        out.status.success(),
        "eval_qwen4_looped.py --self-test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let receipt = root
        .join("docs")
        .join("benchmarks")
        .join("qwen4_looped_eval.json");
    if receipt.is_file() {
        let raw = fs::read_to_string(&receipt).expect("read qwen4_looped_eval.json");
        for req in [
            "\"issue\": 522",
            "\"FP8\"",
            "\"NVFP4\"",
            "\"FLIST3\"",
            "\"T1\"",
            "\"T2\"",
            "\"T3\"",
            "\"math500\"",
            "\"gpqa_diamond\"",
            "\"humaneval_plus\"",
            "\"negative_control\"",
            "\"mcnemar_p\"",
            "\"mean_thinking_tokens\"",
            "\"mean_answer_tokens\"",
        ] {
            assert!(
                raw.contains(req),
                "qwen4_looped_eval.json missing required field {req}"
            );
        }
    }
}
