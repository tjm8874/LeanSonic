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

fn free_loopback_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn raw_http_req(
    port: u16,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: &str,
) -> (u16, String) {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let auth_hdr = match bearer {
        Some(t) => format!("Authorization: Bearer {t}\r\n"),
        None => String::new(),
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    let _ = stream.read_to_string(&mut out);
    let (hdrs, resp_body) = out.split_once("\r\n\r\n").unwrap_or(("", ""));
    let code = hdrs
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (code, resp_body.to_string())
}

#[test]
fn e2e_hive_phase2_coordinator_auth_dedup_claims_reboot_reclaim_and_offline_sync() {
    let dir = fresh_tmp_dir("p2_coord");
    let coord_ledger = dir.join("coord_ledger");
    let worker_ledger = dir.join("worker_ledger");

    // 1. Plan 5 Phase 2 candidates for `pro5000`
    let plan = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--phase2",
            "--sku",
            "pro5000",
            "--ledger",
            coord_ledger.to_str().unwrap(),
        ])
        .output()
        .expect("plan phase2");
    assert!(
        plan.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&plan.stderr)
    );
    let plan_out = String::from_utf8_lossy(&plan.stdout);
    assert!(plan_out.contains("inserted=5"), "got: {plan_out}");

    // Seed a copy for offline worker sync test
    fs::create_dir_all(&worker_ledger).unwrap();
    fs::copy(
        coord_ledger.join("ledger.json"),
        worker_ledger.join("ledger.json"),
    )
    .unwrap();
    fs::copy(
        coord_ledger.join("ledger.json.sha256"),
        worker_ledger.join("ledger.json.sha256"),
    )
    .unwrap();

    // 2. Launch authenticated coordinator on loopback
    let port = free_loopback_port();
    let token = "test-hive-secret-1498";
    let mut coord = Command::new(leansonic_bin())
        .args([
            "hive",
            "serve-coord",
            "--ledger",
            coord_ledger.to_str().unwrap(),
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--token-env",
            "HIVE_TEST_BEARER_TOK",
            "--lease-ttl-secs",
            "300",
        ])
        .env("HIVE_TEST_BEARER_TOK", token)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn serve-coord");

    let mut ready = false;
    for _ in 0..40 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(ready, "coordinator failed to bind on port {port}");

    // 3. Unauthenticated & wrong-token requests MUST fail closed (401)
    let (c_noauth, _) = raw_http_req(port, "GET", "/v1/health", None, "");
    assert_eq!(c_noauth, 401);
    let (c_bad, _) = raw_http_req(port, "POST", "/v1/claim", Some("wrong-token"), "{}");
    assert_eq!(c_bad, 401);

    // 4. Two consecutive claims from same boot get DISJOINT tasks (0 duplicate claims!)
    let claim_body_a = r#"{"sku_key":"rtx_pro_5000_72gb_cc120","boot_hi":100,"boot_lo":200,"trial_budget_secs":60}"#;
    let (c1, b1) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_body_a);
    let (c2, b2) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_body_a);
    assert_eq!(c1, 200);
    assert_eq!(c2, 200);
    assert!(b1.contains("\"claimed\":true"), "b1={b1}");
    assert!(b2.contains("\"claimed\":true"), "b2={b2}");
    let id1 = b1
        .split("\"task_id\":\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .to_string();
    let id2 = b2
        .split("\"task_id\":\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .to_string();
    assert_ne!(id1, id2, "coordinator must never double-lease same task");

    // 5. Claim from a NEW boot_id (simulating reboot!) reclaims task 1 and bumps epoch 1 -> 2
    let claim_body_reboot = r#"{"sku_key":"rtx_pro_5000_72gb_cc120","boot_hi":999,"boot_lo":888,"trial_budget_secs":60}"#;
    let (c3, b3) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_body_reboot);
    assert_eq!(c3, 200);
    assert!(b3.contains("\"claimed\":true"), "b3={b3}");
    assert!(
        b3.contains(&format!("\"task_id\":\"{id1}\"")),
        "expected reboot reclaim of id1={id1}, got b3={b3}"
    );
    assert!(
        b3.contains("\"epoch\":2"),
        "expected epoch=2 after reboot reclaim, got b3={b3}"
    );

    // 6. Heartbeat rejects stale epoch 1 (409) and accepts live epoch 2 (200)
    let (hb_stale, _) = raw_http_req(
        port,
        "POST",
        "/v1/heartbeat",
        Some(token),
        &format!("{{\"task_id\":\"{id1}\",\"epoch\":1}}"),
    );
    assert_eq!(hb_stale, 409);
    let (hb_ok, _) = raw_http_req(
        port,
        "POST",
        "/v1/heartbeat",
        Some(token),
        &format!("{{\"task_id\":\"{id1}\",\"epoch\":2}}"),
    );
    assert_eq!(hb_ok, 200);

    // 7. Offline `hive sync` merges idempotently without duplicating tasks
    let sync1 = Command::new(leansonic_bin())
        .args([
            "hive",
            "sync",
            "--coord",
            &format!("http://127.0.0.1:{port}"),
            "--token-env",
            "HIVE_TEST_BEARER_TOK",
            "--ledger",
            worker_ledger.to_str().unwrap(),
        ])
        .env("HIVE_TEST_BEARER_TOK", token)
        .output()
        .expect("run hive sync");
    assert!(
        sync1.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&sync1.stderr)
    );
    let s1_out = String::from_utf8_lossy(&sync1.stdout);
    assert!(s1_out.contains("total_tasks=5"), "s1={s1_out}");

    let sync2 = Command::new(leansonic_bin())
        .args([
            "hive",
            "sync",
            "--coord",
            &format!("http://127.0.0.1:{port}"),
            "--token-env",
            "HIVE_TEST_BEARER_TOK",
            "--ledger",
            worker_ledger.to_str().unwrap(),
        ])
        .env("HIVE_TEST_BEARER_TOK", token)
        .output()
        .expect("run second hive sync");
    assert!(sync2.status.success());
    let s2_out = String::from_utf8_lossy(&sync2.stdout);
    assert!(s2_out.contains("updated=0, inserted=0"), "s2={s2_out}");

    // 8. Graceful shutdown
    let (c_shut, _) = raw_http_req(port, "POST", "/v1/shutdown", Some(token), "{}");
    assert_eq!(c_shut, 200);
    let status = coord.wait().expect("wait coord");
    assert!(status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_hive_phase2_watchdog_foreground_probe_and_stop_sentinel() {
    use std::io::{Read, Write};
    let dir = fresh_tmp_dir("p2_watch");
    let ledger = dir.join("ledger");

    let plan = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--sku",
            "pro5000",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(plan.status.success());

    // 1. Mock busy foreground server (`"busy":true`) -> watchdog must skip every cycle!
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let fg_port = listener.local_addr().unwrap().port();
    let fg_thread = std::thread::spawn(move || {
        for _ in 0..2 {
            if let Ok((mut s, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let body = "{\"ok\":true,\"busy\":true}";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        }
    });

    let watch_fg = Command::new(leansonic_bin())
        .args([
            "hive",
            "watch",
            "--ledger",
            ledger.to_str().unwrap(),
            "--allow-gpus",
            "0",
            "--fg-probe-url",
            &format!("http://127.0.0.1:{fg_port}/health"),
            "--max-cycles",
            "2",
            "--interval-secs",
            "0",
            "--dry-run",
        ])
        .output()
        .expect("run hive watch fg");
    let _ = fg_thread.join();
    assert!(
        watch_fg.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&watch_fg.stderr)
    );
    let w_out = String::from_utf8_lossy(&watch_fg.stdout);
    assert!(w_out.contains("admitted=0"), "got: {w_out}");
    assert!(w_out.contains("skipped_fg=2"), "got: {w_out}");
    let receipt = fs::read_to_string(ledger.join("watch_receipt.json")).unwrap();
    assert!(
        receipt.contains("\"skipped_foreground\": 2"),
        "receipt={receipt}"
    );

    // 2. Write STOP sentinel -> watchdog exits immediately with `stop_sentinel_detected`
    let stop = Command::new(leansonic_bin())
        .args(["hive", "stop", "--ledger", ledger.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(stop.status.success());

    let watch_stop = Command::new(leansonic_bin())
        .args([
            "hive",
            "watch",
            "--ledger",
            ledger.to_str().unwrap(),
            "--allow-gpus",
            "0",
            "--max-cycles",
            "5",
            "--interval-secs",
            "0",
            "--dry-run",
        ])
        .output()
        .expect("run hive watch stop");
    assert!(watch_stop.status.success());
    let ws_out = String::from_utf8_lossy(&watch_stop.stdout);
    assert!(ws_out.contains("skipped_stop=1"), "got: {ws_out}");
    assert!(
        ws_out.contains("reason=stop_sentinel_detected"),
        "got: {ws_out}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_hive_phase2_isolated_publisher_opt_in_mock_gh_and_dedup() {
    let dir = fresh_tmp_dir("p2_publish");
    let ledger = dir.join("ledger");
    let out_dir = dir.join("published");
    let mock_gh = dir.join("mock_gh");

    let plan = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--sku",
            "pro5000",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(plan.status.success());

    // Promote first task in sealed ledger to `validated` with real verify_receipt (re-sealing SHA-256)
    let raw = fs::read_to_string(ledger.join("ledger.json")).unwrap();
    let tid = raw
        .split("\"task_id\": \"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .to_string();
    let verify_json = format!(
        "{{\"phase\": \"held_out_verify\", \"epoch\": 1, \"target_id\": \"{tid}\", \"exact_0ulp\": true, \"output_sha256_a\": \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\", \"output_sha256_b\": \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\", \"dispatch_proof\": \"dory2_probe:test\", \"foreground_ok\": true, \"foreground_p95_delta_pct\": 0.0000, \"vram_used_mib\": 2, \"gpu_secs\": 60, \"rounds\": [{{\"a1_ms\": 100.0, \"b1_ms\": 96.0, \"b2_ms\": 96.0, \"a2_ms\": 100.0}}, {{\"a1_ms\": 100.0, \"b1_ms\": 96.0, \"b2_ms\": 96.0, \"a2_ms\": 100.0}}, {{\"a1_ms\": 100.0, \"b1_ms\": 96.0, \"b2_ms\": 96.0, \"a2_ms\": 100.0}}, {{\"a1_ms\": 100.0, \"b1_ms\": 96.0, \"b2_ms\": 96.0, \"a2_ms\": 100.0}}, {{\"a1_ms\": 100.0, \"b1_ms\": 96.0, \"b2_ms\": 96.0, \"a2_ms\": 100.0}}, {{\"a1_ms\": 100.0, \"b1_ms\": 96.0, \"b2_ms\": 96.0, \"a2_ms\": 100.0}}], \"mean_speedup_pct\": 4.0000, \"ci95_lo_pct\": 3.8000, \"ci95_hi_pct\": 4.2000, \"wins\": 6, \"gate4_passed\": true, \"recorded_unix\": 1000}}"
    );
    let updated = raw
        .replacen("\"state\": \"queued\"", "\"state\": \"validated\"", 1)
        .replacen("\"epoch\": 0", "\"epoch\": 1", 1)
        .replacen(
            "\"verify_receipt\": null",
            &format!("\"verify_receipt\": {verify_json}"),
            1,
        );
    let seal = leansonic_core::sha256::sha256_hex(updated.as_bytes());
    fs::write(ledger.join("ledger.json"), &updated).unwrap();
    fs::write(ledger.join("ledger.json.sha256"), format!("{seal}\n")).unwrap();

    // 1. Live `--execute` WITHOUT opt-in env or mock-gh-dir MUST fail closed
    let no_optin = Command::new(leansonic_bin())
        .args([
            "hive",
            "publish",
            "--ledger",
            ledger.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--execute",
        ])
        .env_remove("LEANSONIC_HIVE_PUBLISH_OPT_IN")
        .output()
        .unwrap();
    assert!(!no_optin.status.success());
    assert!(String::from_utf8_lossy(&no_optin.stderr).contains("LEANSONIC_HIVE_PUBLISH_OPT_IN=1"));

    // 2. Default dry-run previews without creating any mock issue
    let dry = Command::new(leansonic_bin())
        .args([
            "hive",
            "publish",
            "--ledger",
            ledger.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--mock-gh-dir",
            mock_gh.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        dry.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&dry.stderr)
    );
    let dry_out = String::from_utf8_lossy(&dry.stdout);
    assert!(dry_out.contains("WOULD create Issue"), "dry={dry_out}");
    assert!(dry_out.contains("published=0"), "dry={dry_out}");

    // 3. First opt-in mock execute creates EXACTLY 1 mock Issue JSON
    let pub1 = Command::new(leansonic_bin())
        .args([
            "hive",
            "publish",
            "--ledger",
            ledger.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--mock-gh-dir",
            mock_gh.to_str().unwrap(),
            "--execute",
        ])
        .output()
        .unwrap();
    assert!(
        pub1.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&pub1.stderr)
    );
    let pub1_out = String::from_utf8_lossy(&pub1.stdout);
    assert!(pub1_out.contains("published=1"), "pub1={pub1_out}");
    assert_eq!(fs::read_dir(&mock_gh).unwrap().count(), 1);

    // 4. Retry MUST NOT double-file (skipped_existing=1, published=0)
    let pub2 = Command::new(leansonic_bin())
        .args([
            "hive",
            "publish",
            "--ledger",
            ledger.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--mock-gh-dir",
            mock_gh.to_str().unwrap(),
            "--execute",
        ])
        .output()
        .unwrap();
    assert!(pub2.status.success());
    let pub2_out = String::from_utf8_lossy(&pub2.stdout);
    assert!(pub2_out.contains("published=0"), "pub2={pub2_out}");
    assert!(pub2_out.contains("skipped_existing=1"), "pub2={pub2_out}");
    assert_eq!(fs::read_dir(&mock_gh).unwrap().count(), 1);

    // 5. Simulate crash before ledger save (`promoted=false` restored): existing-Issue digest check STILL prevents double-filing!
    fs::write(ledger.join("ledger.json"), &updated).unwrap();
    fs::write(ledger.join("ledger.json.sha256"), format!("{seal}\n")).unwrap();
    let pub3 = Command::new(leansonic_bin())
        .args([
            "hive",
            "publish",
            "--ledger",
            ledger.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--mock-gh-dir",
            mock_gh.to_str().unwrap(),
            "--execute",
        ])
        .output()
        .unwrap();
    assert!(pub3.status.success());
    let pub3_out = String::from_utf8_lossy(&pub3.stdout);
    assert!(pub3_out.contains("published=0"), "pub3={pub3_out}");
    assert!(pub3_out.contains("skipped_existing=1"), "pub3={pub3_out}");
    assert_eq!(fs::read_dir(&mock_gh).unwrap().count(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_hive_phase2_multihost_distinct_boot_id_never_steals_active_lease() {
    let dir = fresh_tmp_dir("p2_multihost_boot");
    let coord_ledger = dir.join("coord_ledger");

    // 1. Plan tasks for two SKUs across two distinct hosts (`pro5000` on Host A, `5060ti` on Host B)
    for sku in ["pro5000", "5060ti"] {
        let plan = Command::new(leansonic_bin())
            .args([
                "hive",
                "plan",
                "--phase2",
                "--sku",
                sku,
                "--ledger",
                coord_ledger.to_str().unwrap(),
            ])
            .output()
            .expect("plan sku");
        assert!(
            plan.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&plan.stderr)
        );
    }

    // 2. Launch authenticated coordinator on loopback
    let port = free_loopback_port();
    let token = "test-hive-multihost-1498";
    let mut coord = Command::new(leansonic_bin())
        .args([
            "hive",
            "serve-coord",
            "--ledger",
            coord_ledger.to_str().unwrap(),
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--token-env",
            "HIVE_TEST_MH_TOK",
            "--lease-ttl-secs",
            "300",
        ])
        .env("HIVE_TEST_MH_TOK", token)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn serve-coord");

    let mut ready = false;
    for _ in 0..40 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(ready, "coordinator failed to bind on port {port}");

    // 3. Host A (`host=1:1`, `boot=100:200`) claims Task 1 on `pro5000`
    let claim_host_a = r#"{"sku_key":"rtx_pro_5000_72gb_cc120","host_hi":1,"host_lo":1,"boot_hi":100,"boot_lo":200,"trial_budget_secs":60}"#;
    let (c1, b1) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_host_a);
    assert_eq!(c1, 200);
    assert!(b1.contains("\"claimed\":true"), "b1={b1}");
    let id_a = b1
        .split("\"task_id\":\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .to_string();

    // 4. Host B (`host=2:2`, DIFFERENT `boot=999:888`) claims on `5060ti`.
    //    MUST NOT falsely reclaim Host A's active unexpired `pro5000` lease!
    let claim_host_b = r#"{"sku_key":"rtx_5060_ti_16gb_cc120","host_hi":2,"host_lo":2,"boot_hi":999,"boot_lo":888,"trial_budget_secs":60}"#;
    let (c2, b2) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_host_b);
    assert_eq!(c2, 200);
    assert!(b2.contains("\"claimed\":true"), "b2={b2}");

    // 5. Host A's active lease MUST STILL be leased at epoch=1 (heartbeat 200 OK!)
    let (hb_a, hb_body) = raw_http_req(
        port,
        "POST",
        "/v1/heartbeat",
        Some(token),
        &format!("{{\"task_id\":\"{id_a}\",\"epoch\":1}}"),
    );
    assert_eq!(
        hb_a, 200,
        "Host B's distinct boot_id MUST NOT reclaim Host A's active lease (got HTTP {hb_a}: {hb_body})"
    );

    // 6. Another claim from Host A (`host=1:1`) with SAME boot gets a DISJOINT task (never id_a!)
    let (c3, b3) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_host_a);
    assert_eq!(c3, 200);
    assert!(b3.contains("\"claimed\":true"), "b3={b3}");
    assert!(
        !b3.contains(&format!("\"task_id\":\"{id_a}\"")),
        "Host A same-boot must NOT re-claim still-active id_a={id_a}, got b3={b3}"
    );

    // 7. When Host A ITSELF reboots (`host=1:1`, NEW `boot=777:666`), its own lease IS reclaimed at epoch=2!
    let claim_host_a_reboot = r#"{"sku_key":"rtx_pro_5000_72gb_cc120","host_hi":1,"host_lo":1,"boot_hi":777,"boot_lo":666,"trial_budget_secs":60}"#;
    let (c4, b4) = raw_http_req(port, "POST", "/v1/claim", Some(token), claim_host_a_reboot);
    assert_eq!(c4, 200);
    assert!(
        b4.contains(&format!("\"task_id\":\"{id_a}\"")) && b4.contains("\"epoch\":2"),
        "expected same-host reboot reclaim of id_a={id_a} at epoch=2, got b4={b4}"
    );

    let (c_shut, _) = raw_http_req(port, "POST", "/v1/shutdown", Some(token), "{}");
    assert_eq!(c_shut, 200);
    let _ = coord.wait();
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
fn install_mock_df_shim(dir: &std::path::Path) -> (std::path::PathBuf, String) {
    use std::os::unix::fs::PermissionsExt;
    let bin_dir = dir.join("mock_df_bin");
    fs::create_dir_all(&bin_dir).expect("mkdir mock_df_bin");
    let df_path = bin_dir.join("df");
    fs::write(
        &df_path,
        "#!/bin/sh\nprintf 'Filesystem 1048576-blocks Used Available Capacity Mounted-on\\n/dev/mock 100000 95000 %s 95%% /\\n' \"${MOCK_DF_AVAIL_MIB:-4096}\"\n",
    )
    .expect("write mock df");
    let mut perms = fs::metadata(&df_path).expect("meta df").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&df_path, perms).expect("chmod df");
    let orig_path = std::env::var("PATH").unwrap_or_default();
    let patched_path = format!("{}:{orig_path}", bin_dir.display());
    (bin_dir, patched_path)
}

#[test]
fn e2e_hive_phase3_15min_idle_trigger_wave2_and_systemd_unit() {
    let dir = fresh_tmp_dir("p3_idle_15m");
    let ledger = dir.join("ledger");
    #[cfg(unix)]
    let (_mock_bin, mock_path) = install_mock_df_shim(&dir);

    // 1. Plan Wave 2 (8 exact candidates) cleanly
    let plan = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--wave2",
            "--sku",
            "5060ti",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .expect("run hive plan --wave2");
    assert!(
        plan.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&plan.stderr)
    );
    let plan_out = String::from_utf8_lossy(&plan.stdout);
    assert!(plan_out.contains("candidates=8"), "got: {plan_out}");

    // 2a. `#1525` + `#1747` Real Red->Green CLI repro: pin deterministic free disk space (`4096 MiB`)
    //     so host disk pressure never masks the idle-streak assertion.
    let mut cmd_900 = Command::new(leansonic_bin());
    cmd_900.args([
        "hive",
        "watch",
        "--ledger",
        ledger.to_str().unwrap(),
        "--allow-gpus",
        "0",
        "--idle-trigger-secs",
        "900",
        "--interval-secs",
        "900",
        "--max-cycles",
        "1",
        "--dry-run",
    ]);
    #[cfg(unix)]
    cmd_900
        .env("PATH", &mock_path)
        .env("MOCK_DF_AVAIL_MIB", "4096");
    let watch_900 = cmd_900
        .output()
        .expect("run hive watch --idle-trigger-secs 900 --interval-secs 900 --max-cycles 1");
    assert!(
        watch_900.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&watch_900.stderr)
    );
    let w900_out = String::from_utf8_lossy(&watch_900.stdout);
    assert!(
        w900_out.contains("admitted=0"),
        "900s idle trigger must NOT admit at t=0s: {w900_out}"
    );
    assert!(
        w900_out.contains("skipped_idle_streak=1"),
        "expected 1 idle-accumulating cycle at t=0s: {w900_out}"
    );

    // 2b. `#1525` Real wall-clock test: trigger=2s, interval=1s, max_cycles=2 (~1s elapsed) MUST reject
    let mut cmd_short = Command::new(leansonic_bin());
    cmd_short.args([
        "hive",
        "watch",
        "--ledger",
        ledger.to_str().unwrap(),
        "--allow-gpus",
        "0",
        "--idle-trigger-secs",
        "2",
        "--interval-secs",
        "1",
        "--max-cycles",
        "2",
        "--dry-run",
    ]);
    #[cfg(unix)]
    cmd_short
        .env("PATH", &mock_path)
        .env("MOCK_DF_AVAIL_MIB", "4096");
    let watch_short = cmd_short
        .output()
        .expect("run hive watch --idle-trigger-secs 2 --interval-secs 1 --max-cycles 2");
    assert!(
        watch_short.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&watch_short.stderr)
    );
    let ws_out = String::from_utf8_lossy(&watch_short.stdout);
    assert!(
        ws_out.contains("admitted=0"),
        "trigger=2s must NOT admit after only 1s elapsed: {ws_out}"
    );

    // 2c. Real wall-clock trigger: trigger=2s, interval=1s, max_cycles=4 (~3s elapsed):
    //     Cycle 1 (0s: 0/2s), Cycle 2 (1s: 1/2s), Cycle 3 (2s: 2/2s -> RELEASED PROBE + reset),
    //     Cycle 4 (3s: post-reset first sample 0/2s) => admitted=1, skipped_idle_streak=3!
    let mut cmd_watch = Command::new(leansonic_bin());
    cmd_watch.args([
        "hive",
        "watch",
        "--ledger",
        ledger.to_str().unwrap(),
        "--allow-gpus",
        "0",
        "--idle-trigger-secs",
        "2",
        "--interval-secs",
        "1",
        "--max-cycles",
        "4",
        "--dry-run",
    ]);
    #[cfg(unix)]
    cmd_watch
        .env("PATH", &mock_path)
        .env("MOCK_DF_AVAIL_MIB", "4096");
    let watch = cmd_watch
        .output()
        .expect("run hive watch --idle-trigger-secs 2 --interval-secs 1 --max-cycles 4");
    assert!(
        watch.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&watch.stderr)
    );
    let w_out = String::from_utf8_lossy(&watch.stdout);
    assert!(
        w_out.contains("admitted=1"),
        "expected exactly 1 release after 2s real idle time: {w_out}"
    );
    assert!(
        w_out.contains("skipped_idle_streak=3"),
        "expected 3 idle-accumulating cycles (0s, 1s, post-reset 0s): {w_out}"
    );
    let state_json = fs::read_to_string(ledger.join("watch_state.json")).unwrap();
    assert!(
        state_json.contains("\"idle_trigger_secs\": 2"),
        "state={state_json}"
    );

    // 3. Generate 15-minute systemd user service unit (`--idle-trigger-secs 900`)
    let unit_path = dir.join("leansonic-hive-watch.service");
    let gen_unit = Command::new(leansonic_bin())
        .args([
            "hive",
            "systemd-unit",
            "--ledger",
            ledger.to_str().unwrap(),
            "--allow-gpus",
            "0,1",
            "--weights",
            "/models/dory2.gguf",
            "--out",
            unit_path.to_str().unwrap(),
        ])
        .output()
        .expect("run hive systemd-unit");
    assert!(gen_unit.status.success());
    let unit_txt = fs::read_to_string(&unit_path).unwrap();
    assert!(
        unit_txt.contains("--idle-trigger-secs 900"),
        "unit={unit_txt}"
    );
    assert!(unit_txt.contains("--forever"), "unit={unit_txt}");
    assert!(unit_txt.contains("--auto-replan wave2"), "unit={unit_txt}");

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn e2e_hive_phase3_disk_floor_boundary_1747() {
    let dir = fresh_tmp_dir("p3_disk_floor_1747");
    let ledger = dir.join("ledger");
    let (_mock_bin, mock_path) = install_mock_df_shim(&dir);

    let plan = Command::new(leansonic_bin())
        .args([
            "hive",
            "plan",
            "--wave2",
            "--sku",
            "5060ti",
            "--ledger",
            ledger.to_str().unwrap(),
        ])
        .output()
        .expect("run hive plan --wave2");
    assert!(plan.status.success());

    // Below the 2048 MiB Lean floor (`1308` and `2047` MiB): guard rejects before idle streak.
    for low_mib in ["1308", "2047"] {
        let out = Command::new(leansonic_bin())
            .args([
                "hive",
                "watch",
                "--ledger",
                ledger.to_str().unwrap(),
                "--allow-gpus",
                "0",
                "--idle-trigger-secs",
                "900",
                "--interval-secs",
                "900",
                "--max-cycles",
                "1",
                "--dry-run",
            ])
            .env("PATH", &mock_path)
            .env("MOCK_DF_AVAIL_MIB", low_mib)
            .output()
            .expect("run hive watch low disk");
        assert!(out.status.success());
        let txt = String::from_utf8_lossy(&out.stdout);
        assert!(
            txt.contains("skipped_guard=1")
                && txt.contains("skipped_idle_streak=0")
                && txt.contains("admitted=0"),
            "expected disk guard rejection at {low_mib} MiB: {txt}"
        );
    }

    // At and above the exact 2048 MiB Lean floor (`2048` and `4096` MiB): reaches idle-streak check.
    for ok_mib in ["2048", "4096"] {
        let out = Command::new(leansonic_bin())
            .args([
                "hive",
                "watch",
                "--ledger",
                ledger.to_str().unwrap(),
                "--allow-gpus",
                "0",
                "--idle-trigger-secs",
                "900",
                "--interval-secs",
                "900",
                "--max-cycles",
                "1",
                "--dry-run",
            ])
            .env("PATH", &mock_path)
            .env("MOCK_DF_AVAIL_MIB", ok_mib)
            .output()
            .expect("run hive watch sufficient disk");
        assert!(out.status.success());
        let txt = String::from_utf8_lossy(&out.stdout);
        assert!(
            txt.contains("skipped_guard=0")
                && txt.contains("skipped_idle_streak=1")
                && txt.contains("admitted=0"),
            "expected idle-streak evaluation at {ok_mib} MiB: {txt}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
