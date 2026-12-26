//! Out-of-process compiled-binary E2E & fault-injection tests for `leansonic hive` (`Issue #1498`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn leansonic_bin() -> &'static str {
    env!("CARGO_BIN_EXE_leansonic")
}

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "leansonic_hive_e2e_1498_{tag}_{}_{nonce}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn e2e_hive_plan_status_dedup_and_unverified_draft_block() {
    let dir = fresh_tmp_dir("plan_status");
    let ledger = dir.join("ledger");
    let drafts = dir.join("drafts");

    // 1. `hive plan --dry-run` prints all 3 Phase 1 Dory2 candidates without writing ledger.
    let dry = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--sku",
            "pro5000",
            "--ledger",
            ledger.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .expect("run hive plan --dry-run");
    assert!(
        dry.status.success(),
        "plan --dry-run failed: {}",
        String::from_utf8_lossy(&dry.stderr)
    );
    let dry_out = String::from_utf8_lossy(&dry.stdout);
    assert!(dry_out.contains("dory2_prefill_chunk_2048_to_4096_pos_ctrl"));
    assert!(dry_out.contains("dory2_gdp_cta_192_noise_ctrl"));
    assert!(dry_out.contains("dory2_prefill_chunk_2048_vs_4096"));
    assert!(
        !ledger.join("ledger.json").exists(),
        "--dry-run must not write ledger.json"
    );

    // 2. Real `hive plan` creates durable sealed ledger (`ledger.json` + `.sha256`).
    let plan1 = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--sku",
            "pro5000",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .expect("run hive plan");
    assert!(
        plan1.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&plan1.stderr)
    );
    assert!(ledger.join("ledger.json").exists());
    assert!(ledger.join("ledger.json.sha256").exists());
    let plan1_out = String::from_utf8_lossy(&plan1.stdout);
    assert!(plan1_out.contains("inserted=3"), "got: {plan1_out}");
    assert!(plan1_out.contains("total=3"), "got: {plan1_out}");

    // 3. Idempotent re-plan adds 0 duplicates.
    let plan2 = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--sku",
            "pro5000",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .expect("run second hive plan");
    assert!(plan2.status.success());
    let plan2_out = String::from_utf8_lossy(&plan2.stdout);
    assert!(plan2_out.contains("inserted=0"), "got: {plan2_out}");
    assert!(plan2_out.contains("total=3"), "got: {plan2_out}");
    assert!(plan2_out.contains("dup_skipped=3"), "got: {plan2_out}");

    // 4. `hive status` reads the sealed ledger and prints all 3 queued tasks.
    let status = Command::new(leansonic_bin())
        .args(["hive", "status", "--ledger", ledger.to_str().unwrap()])
        .output()
        .expect("run hive status");
    assert!(status.status.success());
    let status_out = String::from_utf8_lossy(&status.stdout);
    assert!(status_out.contains("[hive status]"), "got: {status_out}");
    assert!(status_out.contains("queued=3"), "got: {status_out}");
    assert!(status_out.contains("positive_control"), "got: {status_out}");
    assert!(status_out.contains("noise_control"), "got: {status_out}");
    assert!(status_out.contains("novel_candidate"), "got: {status_out}");

    // 5. `hive draft` emits 0 drafts because no task is `validated`.
    let draft = Command::new(leansonic_bin())
        .args([
            "hive",
            "draft",
            "--ledger",
            ledger.to_str().unwrap(),
            "--out-dir",
            drafts.to_str().unwrap(),
        ])
        .output()
        .expect("run hive draft");
    assert!(draft.status.success());
    let draft_out = String::from_utf8_lossy(&draft.stdout);
    assert!(
        draft_out.contains("emitted 0 deduplicated dry-run draft(s)"),
        "got: {draft_out}"
    );
    assert_eq!(fs::read_dir(&drafts).unwrap().count(), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_hive_fail_closed_allowlist_stop_sentinel_and_tamper_seal() {
    let dir = fresh_tmp_dir("faults");
    let ledger = dir.join("ledger");

    let plan = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--sku",
            "pro4500",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .expect("plan pro4500");
    assert!(plan.status.success());

    // 1. Missing `--allow-gpus` fails closed immediately.
    let no_allow = Command::new(leansonic_bin())
        .args(["hive", "run", "--ledger", ledger.to_str().unwrap()])
        .output()
        .expect("run without allow-gpus");
    assert!(!no_allow.status.success());
    let err1 = String::from_utf8_lossy(&no_allow.stderr);
    assert!(
        err1.contains("--allow-gpus"),
        "expected allow-gpus fail-closed error, got: {err1}"
    );

    // 2. `hive stop` creates STOP sentinel and blocks `hive run`.
    let stop = Command::new(leansonic_bin())
        .args(["hive", "stop", "--ledger", ledger.to_str().unwrap()])
        .output()
        .expect("hive stop");
    assert!(stop.status.success());
    assert!(ledger.join("STOP").exists());

    let blocked = Command::new(leansonic_bin())
        .args([
            "hive",
            "run",
            "--ledger",
            ledger.to_str().unwrap(),
            "--allow-gpus",
            "0",
            "--dry-run",
        ])
        .output()
        .expect("run blocked by STOP");
    assert!(!blocked.status.success());
    let err2 = String::from_utf8_lossy(&blocked.stderr);
    assert!(
        err2.contains("STOP sentinel"),
        "expected STOP sentinel error, got: {err2}"
    );

    // 3. Corrupted ledger (1-byte tamper without updating `.sha256` seal) fails closed.
    let ledger_file = ledger.join("ledger.json");
    let mut raw = fs::read_to_string(&ledger_file).unwrap();
    raw.push(' ');
    fs::write(&ledger_file, raw).unwrap();

    let tampered = Command::new(leansonic_bin())
        .args(["hive", "status", "--ledger", ledger.to_str().unwrap()])
        .output()
        .expect("status on tampered ledger");
    assert!(!tampered.status.success());
    let err3 = String::from_utf8_lossy(&tampered.stderr);
    assert!(
        err3.contains("SHA-256 mismatch"),
        "expected SHA-256 mismatch fail-closed error, got: {err3}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_hive_abba_receipt_compatible_with_ci_abba_stat_gate() {
    let dir = fresh_tmp_dir("abba_gate");
    let pos_json = dir.join("pos_receipt.json");
    let noise_json = dir.join("noise_receipt.json");

    // Same schema emitted by `hive draft` (`abba_receipt_<id>.json`).
    fs::write(
        &pos_json,
        r#"{
  "schema": "leansonic.hive.abba_receipt.v1",
  "task_id": "0123456789abcdef",
  "rounds": [
    {"a1_ms": 100.0, "b1_ms": 94.0, "b2_ms": 94.1, "a2_ms": 100.1},
    {"a1_ms": 100.2, "b1_ms": 93.9, "b2_ms": 94.0, "a2_ms": 100.0},
    {"a1_ms": 99.9, "b1_ms": 94.1, "b2_ms": 93.8, "a2_ms": 100.1},
    {"a1_ms": 100.1, "b1_ms": 94.0, "b2_ms": 94.0, "a2_ms": 99.9},
    {"a1_ms": 100.0, "b1_ms": 94.2, "b2_ms": 93.9, "a2_ms": 100.2},
    {"a1_ms": 100.1, "b1_ms": 93.8, "b2_ms": 94.0, "a2_ms": 100.0}
  ]
}"#,
    )
    .unwrap();
    fs::write(
        &noise_json,
        r#"{
  "schema": "leansonic.hive.abba_receipt.v1",
  "task_id": "fedcba9876543210",
  "rounds": [
    {"a1_ms": 100.0, "b1_ms": 100.2, "b2_ms": 99.8, "a2_ms": 100.1},
    {"a1_ms": 100.1, "b1_ms": 99.9, "b2_ms": 100.2, "a2_ms": 100.0},
    {"a1_ms": 99.9, "b1_ms": 100.1, "b2_ms": 99.9, "a2_ms": 100.0},
    {"a1_ms": 100.0, "b1_ms": 100.0, "b2_ms": 100.1, "a2_ms": 99.9},
    {"a1_ms": 100.1, "b1_ms": 99.8, "b2_ms": 100.0, "a2_ms": 100.2},
    {"a1_ms": 100.0, "b1_ms": 100.1, "b2_ms": 100.0, "a2_ms": 99.9}
  ]
}"#,
    )
    .unwrap();

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let gate_script = repo_root.join("ci/abba_stat_gate.py");
    assert!(gate_script.exists(), "missing ci/abba_stat_gate.py");

    let pos_out = Command::new("python3")
        .args([
            gate_script.to_str().unwrap(),
            "--json",
            pos_json.to_str().unwrap(),
            "--min-speedup-pct",
            "1.5",
        ])
        .output()
        .expect("run ci/abba_stat_gate.py on positive receipt");
    assert!(
        pos_out.status.success(),
        "expected PASS on positive receipt, got stdout={} stderr={}",
        String::from_utf8_lossy(&pos_out.stdout),
        String::from_utf8_lossy(&pos_out.stderr)
    );

    let noise_out = Command::new("python3")
        .args([
            gate_script.to_str().unwrap(),
            "--json",
            noise_json.to_str().unwrap(),
            "--min-speedup-pct",
            "1.5",
        ])
        .output()
        .expect("run ci/abba_stat_gate.py on noise receipt");
    assert!(
        !noise_out.status.success(),
        "expected FAIL on noise receipt, got stdout={}",
        String::from_utf8_lossy(&noise_out.stdout)
    );

    let _ = fs::remove_dir_all(&dir);
}
