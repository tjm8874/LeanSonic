//! End-to-end binary regression tests for `leansonic reap-prune --top-k` (#1162).
//!
//! Verifies via the compiled `leansonic` executable that:
//! 1. `reap-prune --top-k 9` with only 8 kept experts fails BEFORE creating `--dst`.
//! 2. `reap-prune --top-k 1` with 2->1 experts succeeds and writes the exact kept row.
//! 3. Inference `--top-k` flag parsing on the main binary remains unchanged.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::Command;

use leansonic_core::safetensors::MappedSafeTensors;

fn write_gate_safetensors(path: &Path, num_experts: usize) {
    let mut data = Vec::with_capacity(num_experts * 4);
    for v in 0..num_experts {
        data.extend_from_slice(&(v as f32).to_le_bytes());
    }
    let mut header = format!(
        "{{\"model.layers.0.mlp.gate.weight\":{{\"dtype\":\"F32\",\"shape\":[{num_experts},1],\"data_offsets\":[0,{}]}}}}",
        data.len()
    );
    while !(8 + header.len()).is_multiple_of(8) {
        header.push(' ');
    }
    let mut f = File::create(path).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(&data).unwrap();
    f.flush().unwrap();
}

#[test]
fn red_green_1162_reap_prune_top_k_cli_dispatch_and_inference_compat() {
    let bin = env!("CARGO_BIN_EXE_leansonic");
    let dir = std::env::temp_dir().join(format!("leansonic_reap_cli_1162_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. [9, 1] with `--top-k 9` and 8 kept experts MUST be rejected BEFORE creating dst.
    let nine_src = dir.join("nine.safetensors");
    let eight_dst = dir.join("eight.safetensors");
    write_gate_safetensors(&nine_src, 9);

    for top_k_args in [vec!["--top-k", "9"], vec!["--top-k=9"]] {
        let mut cmd = Command::new(bin);
        cmd.arg("reap-prune")
            .arg("--src")
            .arg(&nine_src)
            .arg("--dst")
            .arg(&eight_dst)
            .arg("--num-experts")
            .arg("9")
            .args(&top_k_args)
            .arg("--keep-indices")
            .arg("1,2,3,4,5,6,7,8");
        let out = cmd.output().unwrap();
        assert!(
            !out.status.success(),
            "expected failure for top-k=9 > kept=8 ({top_k_args:?}), stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("top_k (9) <= kept (8)"),
            "expected Lean SSOT bound message for top_k=9, got stderr: {stderr}"
        );
        assert!(
            !eight_dst.exists(),
            "dst file must not be created when REAP plan is rejected"
        );
    }

    // 2. [2, 1] with `--top-k 1` and 1 kept expert (index 1) MUST succeed and output 1 row.
    let two_src = dir.join("two.safetensors");
    let one_dst = dir.join("one.safetensors");
    write_gate_safetensors(&two_src, 2);

    for (idx, top_k_args) in [vec!["--top-k", "1"], vec!["--top-k=1"]].iter().enumerate() {
        let dst = if idx == 0 {
            one_dst.clone()
        } else {
            dir.join("one_eq.safetensors")
        };
        let mut cmd = Command::new(bin);
        cmd.arg("reap-prune")
            .arg("--src")
            .arg(&two_src)
            .arg("--dst")
            .arg(&dst)
            .arg("--num-experts")
            .arg("2")
            .args(top_k_args)
            .arg("--keep-indices")
            .arg("1");
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "expected success for 2->1 with top-k=1 ({top_k_args:?}), stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let st = MappedSafeTensors::open(&dst).unwrap();
        let tv = st.get("model.layers.0.mlp.gate.weight").unwrap();
        assert_eq!(tv.shape, &[1, 1]);
        assert_eq!(tv.data, &1.0f32.to_le_bytes());
    }

    // 3. Global inference `--top-k` flag still works identically on non-reap-prune commands.
    let bad_inf = Command::new(bin)
        .args(["--top-k", "0", "-p", "hi"])
        .output()
        .unwrap();
    assert!(!bad_inf.status.success());
    let bad_stderr = String::from_utf8_lossy(&bad_inf.stderr);
    assert!(
        bad_stderr.contains("--top-k"),
        "inference --top-k 0 must still fail with --top-k range error, got: {bad_stderr}"
    );

    let ok_inf = Command::new(bin)
        .args([
            "--top-k",
            "16",
            "-w",
            "/nonexistent_weights_dir_1162",
            "-p",
            "hi",
        ])
        .output()
        .unwrap();
    let ok_stderr = String::from_utf8_lossy(&ok_inf.stderr);
    assert!(
        !ok_stderr.contains("unrecognized") && !ok_stderr.contains("--top-k"),
        "inference --top-k 16 must still be accepted cleanly, got stderr: {ok_stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}
