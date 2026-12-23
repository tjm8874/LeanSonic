//! Gate 5 Black-Box Compiled-Binary E2E tests for `leansonic strategy` (`Issue #1374`).

use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use leansonic_core::generated_opt_strategy::{
    LEAN_60_CELL_PARITY_TABLE, MODEL_TRAITS_CATALOG, REFERENCE_4_SKUS_1374,
};

fn leansonic_bin() -> &'static str {
    env!("CARGO_BIN_EXE_leansonic")
}

#[test]
fn e2e_strategy_cli_canonical_models_and_json_parity() {
    // Verify canonical slugs across all 4 reference SKUs × NVFP4 KV against Lean 60-cell table.
    let sku_slugs = ["5070ti", "pro4500", "pro5000", "gb10"];
    for (model_idx, spec) in MODEL_TRAITS_CATALOG.iter().enumerate() {
        for (sku_idx, sku_slug) in sku_slugs.iter().enumerate() {
            let expected_mask = LEAN_60_CELL_PARITY_TABLE
                .iter()
                .find(|&&(m, s, kv, _)| m == model_idx && s == sku_idx && kv == 2)
                .map(|&(_, _, _, mask)| mask)
                .expect("cell must exist in LEAN_60_CELL_PARITY_TABLE");

            let out = Command::new(leansonic_bin())
                .args([
                    "strategy", "--model", spec.slug, "--sku", sku_slug, "--kv", "nvfp4", "--json",
                ])
                .output()
                .expect("execute leansonic strategy");
            assert!(
                out.status.success(),
                "strategy failed for ({}, {}): {}",
                spec.slug,
                sku_slug,
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            let needle = format!("\"synthesized_mask\":{expected_mask},");
            assert!(
                stdout.contains(&needle),
                "CLI JSON missing `{needle}` for ({}, {}): {stdout}",
                spec.slug,
                sku_slug
            );
            assert!(stdout.contains("\"conflict_free\":true"));
            assert!(stdout.contains("\"ratchet_ok\":true"));
        }
    }

    // Verify human-readable output mode succeeds cleanly.
    let human = Command::new(leansonic_bin())
        .args([
            "strategy",
            "--model",
            "mistral-5-nano",
            "--vram-gib",
            "16",
            "--geforce",
            "--kv",
            "nvfp4",
        ])
        .output()
        .expect("execute leansonic strategy human output");
    assert!(human.status.success());
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("LeanSonic ModelOptSynthesis (#1374)"));
    assert!(text.contains("OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE"));
    assert!(text.contains("OPT_PASS_EXACT_FP32_STATE_UNDER_FP4_KV"));
    assert!(text.contains("OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE"));
    assert!(text.contains("Rollout Ratchet: ok=true"));
}

#[test]
fn e2e_strategy_cli_unknown_sixth_model_config_json_and_errors() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("leansonic_strategy_1374_{nonce}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let cfg_path = dir.join("config.json");
    std::fs::write(
        &cfg_path,
        r#"{
            "model_type": "future_model_6",
            "architectures": ["FutureModel6ForCausalLM"],
            "num_hidden_layers": 48,
            "vocab_size": 180000,
            "num_local_experts": 128,
            "num_experts_per_tok": 8,
            "layer_types": ["gated_delta_net", "qsa", "sliding_attention", "full_attention"],
            "hc_streams": 4,
            "has_ple_engram": true,
            "num_nextn_predict_layers": 1,
            "has_dflash2": true,
            "total_weight_bytes": 40000000000
        }"#,
    )
    .expect("write temp config.json");

    // 1. Directory path auto-discovers config.json and synthesizes all 19 passes on 16GB GeForce + NVFP4 KV
    let out = Command::new(leansonic_bin())
        .args([
            "strategy",
            "--model",
            dir.to_str().unwrap(),
            "--vram-gib",
            "16",
            "--geforce",
            "--kv",
            "nvfp4",
            "--json",
        ])
        .output()
        .expect("execute strategy on temp model dir");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let all_19 = (1u64 << 19) - 1;
    assert!(stdout.contains(&format!("\"synthesized_mask\":{all_19},")));
    assert!(stdout.contains("\"enabled_pass_count\":19"));
    assert!(stdout.contains("\"conflict_free\":true"));
    assert!(stdout.contains("\"ratchet\":null"));

    // 2. Non-greedy flag drops CertHead + PatternExtrap cleanly
    let ng = Command::new(leansonic_bin())
        .args([
            "strategy",
            "--model",
            cfg_path.to_str().unwrap(),
            "--vram-gib",
            "16",
            "--geforce",
            "--kv",
            "nvfp4",
            "--non-greedy",
            "--json",
        ])
        .output()
        .expect("execute non-greedy strategy");
    assert!(ng.status.success());
    let ng_out = String::from_utf8_lossy(&ng.stdout);
    assert!(ng_out.contains("\"enabled_pass_count\":17"));
    assert!(ng_out.contains("\"conflict_free\":true"));

    // 3. Fail-closed on invalid --kv mode & missing --model
    let bad_kv = Command::new(leansonic_bin())
        .args(["strategy", "--model", "qwen4", "--kv", "fp32_invalid"])
        .output()
        .expect("execute invalid kv");
    assert!(!bad_kv.status.success());

    let no_model = Command::new(leansonic_bin())
        .args(["strategy", "--json"])
        .output()
        .expect("execute missing model");
    assert!(!no_model.status.success());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = REFERENCE_4_SKUS_1374.len();
}

/// Gate 5 Black-Box E2E regression for Issue #1407:
/// `strategy` CLI must not attach canonical ratchet status by matching `display_name`
/// on unknown models, and must retain canonical ratchet status when a canonical model's
/// `_name_or_path` includes an org prefix or local path.
#[test]
fn e2e_strategy_cli_canonical_identity_not_matched_by_display_name_1407() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("leansonic_strategy_1407_{nonce}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 1. Unknown model with `_name_or_path` matching Qwen4's display_name -> ratchet MUST be null
    let spoof_cfg = dir.join("spoof.json");
    std::fs::write(
        &spoof_cfg,
        r#"{
            "model_type": "future6",
            "_name_or_path": "Qwen4-35B-A3B",
            "num_hidden_layers": 32,
            "vocab_size": 200000,
            "num_local_experts": 64,
            "num_experts_per_tok": 4,
            "layer_types": ["full_attention"],
            "total_weight_bytes": 40000000000
        }"#,
    )
    .expect("write spoof.json");

    let spoof_out = Command::new(leansonic_bin())
        .args([
            "strategy",
            "--model",
            spoof_cfg.to_str().unwrap(),
            "--sku",
            "pro4500",
            "--kv",
            "nvfp4",
            "--json",
        ])
        .output()
        .expect("execute strategy on spoof.json");
    assert!(
        spoof_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&spoof_out.stderr)
    );
    let spoof_stdout = String::from_utf8_lossy(&spoof_out.stdout);
    assert!(
        spoof_stdout.contains("\"synthesized_mask\":55808,"),
        "unexpected mask on future6: {spoof_stdout}"
    );
    assert!(
        spoof_stdout.contains("\"enabled_pass_count\":5,"),
        "unexpected pass count on future6: {spoof_stdout}"
    );
    assert!(
        spoof_stdout.contains("\"ratchet\":null"),
        "unknown future6 with Qwen4 display_name must emit ratchet:null: {spoof_stdout}"
    );
    assert!(
        !spoof_stdout.contains("\"canonical_slug\":\"qwen4\""),
        "unknown future6 must not spoof qwen4 canonical_slug: {spoof_stdout}"
    );

    // 2. Canonical Qwen4 with namespaced `_name_or_path` -> MUST retain canonical_slug & ratchet_ok
    let qwen4_cfg = dir.join("qwen4_namespaced.json");
    std::fs::write(
        &qwen4_cfg,
        r#"{
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForCausalLM"],
            "_name_or_path": "org/Qwen4-35B-A3B",
            "num_hidden_layers": 40,
            "vocab_size": 248320,
            "num_local_experts": 256,
            "num_experts_per_tok": 8,
            "layer_types": ["gated_delta_net", "qsa"],
            "hc_streams": 4,
            "hc_rank": 128,
            "has_ple_engram": true,
            "num_nextn_predict_layers": 1,
            "has_dflash2": true,
            "total_weight_bytes": 21582210662
        }"#,
    )
    .expect("write qwen4_namespaced.json");

    let qwen4_out = Command::new(leansonic_bin())
        .args([
            "strategy",
            "--model",
            qwen4_cfg.to_str().unwrap(),
            "--sku",
            "pro4500",
            "--kv",
            "nvfp4",
            "--json",
        ])
        .output()
        .expect("execute strategy on qwen4_namespaced.json");
    assert!(
        qwen4_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&qwen4_out.stderr)
    );
    let qwen4_stdout = String::from_utf8_lossy(&qwen4_out.stdout);
    assert!(
        qwen4_stdout.contains("\"canonical_slug\":\"qwen4\""),
        "canonical qwen4 with org/ prefix must keep canonical_slug: {qwen4_stdout}"
    );
    assert!(
        qwen4_stdout.contains("\"ratchet_ok\":true"),
        "canonical qwen4 with org/ prefix must keep ratchet_ok:true: {qwen4_stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
