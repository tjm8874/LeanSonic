//! LeanSonic Private Hive Phase 2 (`#1498`):
//!   - Private authenticated multi-host coordinator (`serve-coord`, Rust `std::net` loopback HTTP/1.1)
//!   - Reboot-safe & expiry-only lease reclamation (`PrivateHivePhase2_1498.lean`)
//!   - Idempotent monotonic ledger merge & offline fallback sync (`worker` / `sync`)
//!   - 24/7 opportunistic watchdog (`watch`) with foreground TTFT/p95 probe & disk-quota guard
//!   - Isolated opt-in Issue publisher (`publish`, dry-run default, existing-Issue dedup, hygiene gate)
//!
//! Zero external crates, zero Gate 0 touches, zero GitHub write tokens on GPU workers.

use crate::bench_matrix::{self, parse_json, Json};
use crate::hive::{
    evaluate_abba_rounds_local, local_hostname_private_only, now_unix_secs, parse_allow_gpus,
    query_live_gpu_snapshots, render_issue_draft_markdown, run_bounded_probe_subprocess,
    HiveLedger, ProbeSubprocessSpec, LEDGER_FILE, STOP_SENTINEL_FILE,
};
use leansonic_core::generated_spec::{
    HIVE_DEFAULT_IDLE_TRIGGER_SECS_1498_SSOT, HIVE_DEFAULT_LEASE_TTL_SECS_1498_SSOT,
    HIVE_DEFAULT_MAX_REGRESSION_BPS_1498_SSOT, HIVE_DEFAULT_MIN_DISK_FREE_MIB_1498_SSOT,
};
use leansonic_core::serving::json_escape;
use leansonic_core::sha256::sha256_hex;
use leansonic_tuner::hive_core::{
    authorize_role, can_publish_issue, constant_time_eq, idle_streak_next, idle_trigger_ready,
    is_lease_reclaimable, merge_should_absorb_published_dedup, merge_should_take_incoming,
    watchdog_admits_cycle, HiveCallerRole, HiveTaskState, HiveVerificationEvidence,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_HTTP_BODY_BYTES: usize =
    leansonic_core::generated_spec::HIVE_MAX_HTTP_BODY_BYTES_1633_SSOT;

// ---------------------------------------------------------------------------
// Boot ID, Disk Quota & Foreground Probe Helpers (portable POSIX, zero unsafe)
// ---------------------------------------------------------------------------

pub fn current_boot_id_pair() -> (u64, u64) {
    let raw = fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            // Portable fallback on non-Linux hosts (macOS CI / local dev)
            env::var("LEANSONIC_HIVE_BOOT_ID").unwrap_or_else(|_| "host-boot-v1".to_string())
        });
    let hex = sha256_hex(raw.as_bytes());
    let hi = u64::from_str_radix(&hex[0..16], 16).unwrap_or(1);
    let lo = u64::from_str_radix(&hex[16..32], 16).unwrap_or(1);
    (hi, lo)
}

/// Private hashed host identifier kept strictly in coordinator RAM for host-scoped reboot
/// reclamation (never persisted to public receipts, drafts, or ledger JSON).
pub fn current_host_id_pair() -> (u64, u64) {
    let raw = env::var("LEANSONIC_HIVE_HOST_ID")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(local_hostname_private_only);
    let hex = sha256_hex(format!("hive-host-v1|{raw}").as_bytes());
    let hi = u64::from_str_radix(&hex[0..16], 16).unwrap_or(1);
    let lo = u64::from_str_radix(&hex[16..32], 16).unwrap_or(1);
    (hi, lo)
}

pub fn probe_disk_free_mib(dir: &Path) -> Option<u64> {
    let check_path = if dir.exists() {
        dir
    } else {
        dir.parent().unwrap_or_else(|| Path::new("."))
    };
    let out = Command::new("df")
        .args(["-Pm", &check_path.display().to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    // POSIX `df -Pm`: Filesystem 1048576-blocks Used Available Capacity Mounted-on
    cols.get(3)?.parse::<u64>().ok()
}

/// Probe an optional foreground HTTP health endpoint (`http://host:port/path`).
/// Returns `(foreground_active_or_degraded, latency_ms)`:
/// - `None` url => `(false, 0.0)` (no configured foreground server).
/// - Connection refused => `(false, 0.0)` (no live foreground server running).
/// - Active server returning non-200 or slow response (`> 250 ms`) or `"busy":true` => `(true, ms)`.
/// - Idle healthy server (`200 OK`, `<= 250 ms`, not busy) => `(false, ms)`.
pub fn probe_foreground_server(url: Option<&str>) -> (bool, f64) {
    let Some(u) = url else {
        return (false, 0.0);
    };
    let Some((host_port, path)) = parse_http_url(u) else {
        return (true, 0.0); // malformed probe URL -> fail-closed
    };
    let t0 = Instant::now();
    let Ok(mut stream) = TcpStream::connect(&host_port) else {
        return (false, 0.0);
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return (true, t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ok_200 = resp
        .lines()
        .next()
        .map(|l| l.contains(" 200 "))
        .unwrap_or(false);
    let busy = resp.contains("\"busy\":true")
        || resp.contains("\"busy\": true")
        || resp.contains("\"active_requests\":1")
        || resp.contains("\"in_flight\":1");
    (!ok_200 || busy || ms > 250.0, ms)
}

// ---------------------------------------------------------------------------
// Idempotent Monotonic Ledger Merge (`hive_merge_take_incoming_1498_ir`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeSummary {
    pub merged_updates: usize,
    pub inserted_tasks: usize,
    pub duplicates_ignored: usize,
}

pub fn merge_ledgers_idempotent(local: &mut HiveLedger, incoming: &HiveLedger) -> MergeSummary {
    let mut summary = MergeSummary::default();
    local.budget.used_secs = local.budget.used_secs.max(incoming.budget.used_secs);
    local.daily_issues_emitted = local
        .daily_issues_emitted
        .max(incoming.daily_issues_emitted);
    local.foreground_regressions = local
        .foreground_regressions
        .max(incoming.foreground_regressions);

    for inc in &incoming.tasks {
        if let Some(pos) = local.tasks.iter().position(|t| t.task_id == inc.task_id) {
            let loc = &local.tasks[pos];
            let same_target = loc.task_id == inc.task_id
                && loc.core.target_digest_hi == inc.core.target_digest_hi
                && loc.core.target_digest_lo == inc.core.target_digest_lo;
            if merge_should_take_incoming(
                same_target,
                loc.core.state,
                loc.core.epoch,
                loc.core.promoted,
                inc.core.state,
                inc.core.epoch,
                inc.core.promoted,
            ) {
                if loc.core.state.is_terminal() {
                    // `#1526`: Same-state, same-epoch terminal promotion absorption preserves
                    // local `core.epoch` and existing `verify_receipt` strictly untouched.
                    let loc_mut = &mut local.tasks[pos];
                    loc_mut.core.promoted = true;
                    loc_mut.published_dedup = true;
                    loc_mut.core.attempts = loc_mut.core.attempts.max(inc.core.attempts);
                    if loc_mut.discovery_receipt.is_none() {
                        loc_mut.discovery_receipt = inc.discovery_receipt.clone();
                    }
                    if loc_mut.verify_receipt.is_none() {
                        loc_mut.verify_receipt = inc.verify_receipt.clone();
                    }
                } else {
                    let mut merged = inc.clone();
                    if merged.discovery_receipt.is_none() {
                        merged.discovery_receipt = loc.discovery_receipt.clone();
                    }
                    if merged.verify_receipt.is_none() {
                        merged.verify_receipt = loc.verify_receipt.clone();
                    }
                    merged.core.attempts = loc.core.attempts.max(inc.core.attempts);
                    merged.core.promoted = loc.core.promoted || inc.core.promoted;
                    merged.published_dedup =
                        loc.published_dedup || inc.published_dedup || merged.core.promoted;
                    local.tasks[pos] = merged;
                }
                summary.merged_updates += 1;
            } else if merge_should_absorb_published_dedup(
                same_target,
                loc.core.state,
                loc.published_dedup,
                inc.core.state,
                inc.core.promoted || inc.published_dedup,
            ) {
                // `#1526`: Cross-epoch (or peer dedup) published info is recorded strictly in
                // `published_dedup` for duplicate prevention WITHOUT mutating `core.epoch`,
                // `core.promoted`, or `verify_receipt`.
                local.tasks[pos].published_dedup = true;
                summary.merged_updates += 1;
            } else {
                summary.duplicates_ignored += 1;
            }
        } else {
            local.tasks.push(inc.clone());
            summary.inserted_tasks += 1;
        }
    }
    local.duplicate_trials_skipped = local
        .duplicate_trials_skipped
        .saturating_add(summary.duplicates_ignored as u64);
    summary
}

// ---------------------------------------------------------------------------
// Minimal Std-Only HTTP/1.1 Server + Client Helpers
// ---------------------------------------------------------------------------

fn parse_http_url(url: &str) -> Option<(String, String)> {
    let stripped = url.strip_prefix("http://")?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    if host_port.is_empty() {
        return None;
    }
    Some((host_port.to_string(), path.to_string()))
}

struct HttpReq {
    method: String,
    path: String,
    auth_bearer: String,
    body: String,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpReq, (u16, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream
            .read(&mut tmp)
            .map_err(|e| (400, format!("read error: {e}")))?;
        if n == 0 {
            return Err((400, "empty request".into()));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 64 * 1024 {
            return Err((431, "headers too large".into()));
        }
    }
    let header_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = header_str.lines();
    let first = lines.next().ok_or((400, "missing request line".into()))?;
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut content_len: usize = 0;
    let mut auth_bearer = String::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "content-length" {
                content_len = vt
                    .parse()
                    .map_err(|_| (400, "invalid Content-Length".into()))?;
            } else if kl == "authorization" {
                if let Some(tok) = vt.strip_prefix("Bearer ") {
                    auth_bearer = tok.trim().to_string();
                }
            }
        }
    }
    if content_len > MAX_HTTP_BODY_BYTES {
        return Err((413, "payload exceeds 4 MiB cap".into()));
    }
    let mut body_bytes = buf[header_end..].to_vec();
    while body_bytes.len() < content_len {
        let need = (content_len - body_bytes.len()).min(tmp.len());
        let n = stream
            .read(&mut tmp[..need])
            .map_err(|e| (400, format!("body read error: {e}")))?;
        if n == 0 {
            return Err((400, "truncated body".into()));
        }
        body_bytes.extend_from_slice(&tmp[..n]);
    }
    body_bytes.truncate(content_len);
    let body = String::from_utf8(body_bytes).map_err(|_| (400, "non-utf8 body".into()))?;
    Ok(HttpReq {
        method,
        path,
        auth_bearer,
        body,
    })
}

fn write_http_json(stream: &mut TcpStream, status: u16, reason: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn http_post_json(
    base_url: &str,
    path: &str,
    bearer: &str,
    body: &str,
) -> Result<(u16, String), String> {
    let (host_port, prefix) =
        parse_http_url(base_url).ok_or_else(|| format!("invalid http url `{base_url}`"))?;
    let full_path = if prefix == "/" {
        path.to_string()
    } else {
        format!("{}{}", prefix.trim_end_matches('/'), path)
    };
    let mut stream = TcpStream::connect(&host_port)
        .map_err(|e| format!("coordinator unreachable at `{host_port}`: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let req = format!(
        "POST {full_path} HTTP/1.1\r\nHost: {host_port}\r\nAuthorization: Bearer {bearer}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("http write error: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("http read error: {e}"))?;
    let text = String::from_utf8(raw).map_err(|_| "non-utf8 http response".to_string())?;
    let Some((hdrs, resp_body)) = text.split_once("\r\n\r\n") else {
        return Err("malformed HTTP response".into());
    };
    let code = hdrs
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or("missing HTTP status code")?;
    Ok((code, resp_body.to_string()))
}

// ---------------------------------------------------------------------------
// Authenticated Private Coordinator (`leansonic hive serve-coord`)
// ---------------------------------------------------------------------------

struct CoordState {
    ledger_dir: PathBuf,
    ledger: HiveLedger,
    lease_ttl_secs: u64,
    /// Per-task active lease holder identity kept strictly in RAM:
    /// `task_id -> (host_hi, host_lo, boot_hi, boot_lo)`.
    lease_holders: BTreeMap<String, (u64, u64, u64, u64)>,
    /// Per-task active verification lease expiry (`task_id -> expiry_unix`).
    verify_leases: BTreeMap<String, u64>,
    claims_served: u64,
    reports_merged: u64,
    syncs_served: u64,
}

fn j_str_opt(v: &Json, key: &str) -> Option<String> {
    match v.get(key) {
        Some(Json::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

fn j_u64_opt(v: &Json, key: &str) -> Option<u64> {
    match v.get(key) {
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 => Some(*n as u64),
        _ => None,
    }
}

fn handle_coord_connection(
    mut stream: TcpStream,
    state: &Arc<Mutex<CoordState>>,
    expected_token: &str,
) -> bool {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err((code, msg)) => {
            write_http_json(
                &mut stream,
                code,
                "Bad Request",
                &format!("{{\"error\":\"{}\"}}", json_escape(&msg)),
            );
            return false;
        }
    };

    // Constant-time bearer auth gated by Lean 4 `hive_auth_role_admit_1498_ir`
    let tok_ok = constant_time_eq(req.auth_bearer.as_bytes(), expected_token.as_bytes());
    if !authorize_role(tok_ok, HiveCallerRole::Worker, HiveCallerRole::Worker) {
        write_http_json(
            &mut stream,
            401,
            "Unauthorized",
            "{\"error\":\"unauthorized: invalid or missing bearer token\"}",
        );
        return false;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/health") => {
            let st = state.lock().unwrap();
            let queued = st
                .ledger
                .tasks
                .iter()
                .filter(|t| {
                    matches!(
                        t.core.state,
                        HiveTaskState::Queued | HiveTaskState::Interrupted
                    )
                })
                .count();
            let leased = st
                .ledger
                .tasks
                .iter()
                .filter(|t| t.core.state == HiveTaskState::Leased)
                .count();
            let validated = st
                .ledger
                .tasks
                .iter()
                .filter(|t| t.core.state == HiveTaskState::Validated)
                .count();
            let body = format!(
                "{{\"ok\":true,\"tasks\":{},\"queued\":{queued},\"leased\":{leased},\"validated\":{validated},\"claims_served\":{},\"reports_merged\":{},\"syncs_served\":{},\"budget_used_secs\":{},\"budget_cap_secs\":{}}}",
                st.ledger.tasks.len(),
                st.claims_served,
                st.reports_merged,
                st.syncs_served,
                st.ledger.budget.used_secs,
                st.ledger.budget.daily_cap_secs
            );
            write_http_json(&mut stream, 200, "OK", &body);
            false
        }
        ("POST", "/v1/claim") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    write_http_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                    );
                    return false;
                }
            };
            let sku_key = j_str_opt(&parsed, "sku_key").unwrap_or_default();
            let host_hi = j_u64_opt(&parsed, "host_hi").unwrap_or(0);
            let host_lo = j_u64_opt(&parsed, "host_lo").unwrap_or(0);
            let boot_hi = j_u64_opt(&parsed, "boot_hi").unwrap_or(1);
            let boot_lo = j_u64_opt(&parsed, "boot_lo").unwrap_or(1);
            let trial_budget_secs = j_u64_opt(&parsed, "trial_budget_secs").unwrap_or(120);
            let now = now_unix_secs();

            let mut st = state.lock().unwrap();
            let ttl = st.lease_ttl_secs;

            // Step 1: Reclaim any expired or same-host rebooted active leases (`hive_lease_reclaimable_1498_ir`)
            let mut reclaimed_ids = Vec::new();
            let CoordState {
                ref mut ledger,
                ref mut lease_holders,
                ..
            } = *st;
            for t in &mut ledger.tasks {
                if t.core.state == HiveTaskState::Leased {
                    let (lh_hi, lh_lo, lb_hi, lb_lo) = lease_holders
                        .get(&t.task_id)
                        .copied()
                        .unwrap_or((host_hi, host_lo, boot_hi, boot_lo));
                    let same_host = lh_hi == host_hi && lh_lo == host_lo;
                    if is_lease_reclaimable(
                        t.core.state,
                        now,
                        t.core.lease_expiry_secs,
                        same_host,
                        lb_hi,
                        lb_lo,
                        boot_hi,
                        boot_lo,
                    ) {
                        t.core.state = HiveTaskState::Interrupted;
                        t.core.lease_expiry_secs = 0;
                        t.last_note = "coordinator reclaimed expired/rebooted lease".into();
                        reclaimed_ids.push(t.task_id.clone());
                    }
                }
            }
            for id in reclaimed_ids {
                st.lease_holders.remove(&id);
            }

            // Step 2: Check budget headroom before claiming
            if !st.ledger.budget.can_admit(trial_budget_secs) {
                write_http_json(
                    &mut stream,
                    200,
                    "OK",
                    "{\"claimed\":false,\"reason\":\"budget_exhausted\"}",
                );
                return false;
            }

            // Step 3: Prefer `VerificationQueued` tasks first (complete pending held-out checks)
            let verify_idx = st.ledger.tasks.iter().position(|t| {
                t.identity.sku_key == sku_key
                    && t.core.state == HiveTaskState::VerificationQueued
                    && st.verify_leases.get(&t.task_id).copied().unwrap_or(0) <= now
            });
            if let Some(idx) = verify_idx {
                if st.ledger.budget.try_charge(trial_budget_secs).is_err() {
                    write_http_json(
                        &mut stream,
                        200,
                        "OK",
                        "{\"claimed\":false,\"reason\":\"budget_exhausted\"}",
                    );
                    return false;
                }
                let t = &st.ledger.tasks[idx];
                let tid = t.task_id.clone();
                let ep = t.core.epoch;
                let lbl = t.label.clone();
                let base = t.identity.baseline_knob.clone();
                let cand = t.identity.candidate_knob.clone();
                st.verify_leases.insert(tid.clone(), now + ttl);
                st.claims_served += 1;
                let _ = st.ledger.save_atomic(&st.ledger_dir);
                let body = format!(
                    "{{\"claimed\":true,\"mode\":\"held_out_verify\",\"task_id\":\"{}\",\"epoch\":{ep},\"label\":\"{}\",\"baseline_knob\":\"{}\",\"candidate_knob\":\"{}\"}}",
                    json_escape(&tid),
                    json_escape(&lbl),
                    json_escape(&base),
                    json_escape(&cand),
                );
                write_http_json(&mut stream, 200, "OK", &body);
                return false;
            }

            // Step 4: Claim next `Queued` or retryable `Interrupted` task for `sku_key`
            let policy = st.ledger.policy;
            let disc_idx = st.ledger.tasks.iter().position(|t| {
                t.identity.sku_key == sku_key
                    && t.identity.family.is_eligible()
                    && (t.core.state == HiveTaskState::Queued
                        || (t.core.state == HiveTaskState::Interrupted
                            && t.core.attempts < policy.max_retries))
            });
            if let Some(idx) = disc_idx {
                if st.ledger.budget.try_charge(trial_budget_secs).is_err() {
                    write_http_json(
                        &mut stream,
                        200,
                        "OK",
                        "{\"claimed\":false,\"reason\":\"budget_exhausted\"}",
                    );
                    return false;
                }
                let t = &mut st.ledger.tasks[idx];
                t.core.state = HiveTaskState::Leased;
                t.core.epoch = t.core.epoch.saturating_add(1);
                t.core.attempts = t.core.attempts.saturating_add(1);
                t.core.lease_expiry_secs = now.saturating_add(ttl);
                let tid = t.task_id.clone();
                let ep = t.core.epoch;
                let lbl = t.label.clone();
                let base = t.identity.baseline_knob.clone();
                let cand = t.identity.candidate_knob.clone();
                st.lease_holders
                    .insert(tid.clone(), (host_hi, host_lo, boot_hi, boot_lo));
                st.claims_served += 1;
                if let Err(e) = st.ledger.save_atomic(&st.ledger_dir) {
                    write_http_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                    );
                    return false;
                }
                let body = format!(
                    "{{\"claimed\":true,\"mode\":\"discovery\",\"task_id\":\"{}\",\"epoch\":{ep},\"label\":\"{}\",\"baseline_knob\":\"{}\",\"candidate_knob\":\"{}\"}}",
                    json_escape(&tid),
                    json_escape(&lbl),
                    json_escape(&base),
                    json_escape(&cand),
                );
                write_http_json(&mut stream, 200, "OK", &body);
                return false;
            }

            write_http_json(
                &mut stream,
                200,
                "OK",
                "{\"claimed\":false,\"reason\":\"no_eligible_tasks\"}",
            );
            false
        }
        ("POST", "/v1/heartbeat") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    write_http_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                    );
                    return false;
                }
            };
            let tid = j_str_opt(&parsed, "task_id").unwrap_or_default();
            let ep = j_u64_opt(&parsed, "epoch").unwrap_or(0);
            let now = now_unix_secs();
            let mut st = state.lock().unwrap();
            let ttl = st.lease_ttl_secs;
            if let Some(t) = st.ledger.tasks.iter_mut().find(|t| t.task_id == tid) {
                if t.core.state == HiveTaskState::Leased && t.core.epoch == ep && ep > 0 {
                    t.core.lease_expiry_secs = now.saturating_add(ttl);
                    let _ = st.ledger.save_atomic(&st.ledger_dir);
                    write_http_json(&mut stream, 200, "OK", "{\"ok\":true}");
                    return false;
                }
            }
            write_http_json(
                &mut stream,
                409,
                "Conflict",
                "{\"error\":\"stale_epoch_or_not_leased\"}",
            );
            false
        }
        ("POST", "/v1/report") | ("POST", "/v1/sync") => {
            let incoming = match HiveLedger::from_json_str(&req.body) {
                Ok(l) => l,
                Err(e) => {
                    write_http_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                    );
                    return false;
                }
            };
            let mut st = state.lock().unwrap();
            let summary = merge_ledgers_idempotent(&mut st.ledger, &incoming);
            // Clear verify/active leases for tasks that moved out of Leased/VerificationQueued
            let CoordState {
                ref ledger,
                ref mut lease_holders,
                ref mut verify_leases,
                ..
            } = *st;
            for t in &ledger.tasks {
                if t.core.state != HiveTaskState::Leased {
                    lease_holders.remove(&t.task_id);
                }
                if t.core.state != HiveTaskState::VerificationQueued {
                    verify_leases.remove(&t.task_id);
                }
            }
            if req.path == "/v1/report" {
                st.reports_merged += 1;
            } else {
                st.syncs_served += 1;
            }
            if let Err(e) = st.ledger.save_atomic(&st.ledger_dir) {
                write_http_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                );
                return false;
            }
            if req.path == "/v1/sync" {
                let body = st.ledger.to_json_string();
                write_http_json(&mut stream, 200, "OK", &body);
            } else {
                let body = format!(
                    "{{\"ok\":true,\"merged_updates\":{},\"inserted_tasks\":{},\"duplicates_ignored\":{}}}",
                    summary.merged_updates, summary.inserted_tasks, summary.duplicates_ignored
                );
                write_http_json(&mut stream, 200, "OK", &body);
            }
            false
        }
        ("POST", "/v1/shutdown") => {
            write_http_json(&mut stream, 200, "OK", "{\"shutdown\":true}");
            true
        }
        _ => {
            write_http_json(
                &mut stream,
                404,
                "Not Found",
                "{\"error\":\"unknown_endpoint\"}",
            );
            false
        }
    }
}

pub fn cmd_serve_coord(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut bind_addr = "127.0.0.1:18498".to_string();
    let mut token_env = "LEANSONIC_HIVE_TOKEN".to_string();
    let mut lease_ttl_secs = HIVE_DEFAULT_LEASE_TTL_SECS_1498_SSOT;
    let mut max_requests: Option<u64> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ledger" => {
                i += 1;
                ledger_dir = PathBuf::from(args.get(i).ok_or("missing --ledger")?);
            }
            "--bind" => {
                i += 1;
                bind_addr = args.get(i).cloned().ok_or("missing --bind")?;
            }
            "--token-env" => {
                i += 1;
                token_env = args.get(i).cloned().ok_or("missing --token-env")?;
            }
            "--lease-ttl-secs" => {
                i += 1;
                lease_ttl_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --lease-ttl-secs")?;
            }
            "--max-requests" => {
                i += 1;
                max_requests = Some(
                    args.get(i)
                        .and_then(|s| s.parse().ok())
                        .ok_or("bad --max-requests")?,
                );
            }
            other => return Err(format!("unknown hive serve-coord arg `{other}`")),
        }
        i += 1;
    }

    let token = env::var(&token_env)
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            format!("fail-closed: bearer token env `{token_env}` must be set and non-empty")
        })?;
    let ledger = HiveLedger::load_verified(&ledger_dir)?;
    let listener = TcpListener::bind(&bind_addr).map_err(|e| format!("bind `{bind_addr}`: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or(bind_addr);

    let state = Arc::new(Mutex::new(CoordState {
        ledger_dir: ledger_dir.clone(),
        ledger,
        lease_ttl_secs,
        lease_holders: BTreeMap::new(),
        verify_leases: BTreeMap::new(),
        claims_served: 0,
        reports_merged: 0,
        syncs_served: 0,
    }));

    println!(
        "[hive serve-coord] listening on http://{local_addr} ledger=`{}` ttl={lease_ttl_secs}s",
        ledger_dir.display()
    );
    let _ = std::io::stdout().flush();

    let mut handled: u64 = 0;
    for stream_res in listener.incoming() {
        let Ok(stream) = stream_res else {
            continue;
        };
        let should_stop = handle_coord_connection(stream, &state, &token);
        handled += 1;
        if should_stop || max_requests.is_some_and(|m| handled >= m) {
            break;
        }
    }
    println!("[hive serve-coord] stopped cleanly after {handled} request(s)");
    Ok(())
}

// ---------------------------------------------------------------------------
// Coordinated GPU Worker (`leansonic hive worker`) & Offline Sync (`sync`)
// ---------------------------------------------------------------------------

pub fn cmd_sync(args: &[String]) -> Result<(), String> {
    let mut coord_url = String::new();
    let mut token_env = "LEANSONIC_HIVE_TOKEN".to_string();
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--coord" => {
                i += 1;
                coord_url = args.get(i).cloned().ok_or("missing --coord")?;
            }
            "--token-env" => {
                i += 1;
                token_env = args.get(i).cloned().ok_or("missing --token-env")?;
            }
            "--ledger" => {
                i += 1;
                ledger_dir = PathBuf::from(args.get(i).ok_or("missing --ledger")?);
            }
            other => return Err(format!("unknown hive sync arg `{other}`")),
        }
        i += 1;
    }
    if coord_url.is_empty() {
        return Err("fail-closed: --coord <http://host:port> is required".into());
    }
    let token = env::var(&token_env)
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("fail-closed: bearer token env `{token_env}` is unset"))?;

    let mut local = HiveLedger::load_verified(&ledger_dir)?;
    let (code, body) = http_post_json(&coord_url, "/v1/sync", &token, &local.to_json_string())?;
    if code != 200 {
        return Err(format!("coordinator sync failed (HTTP {code}): {body}"));
    }
    let remote = HiveLedger::from_json_str(&body)?;
    let summary = merge_ledgers_idempotent(&mut local, &remote);
    local.save_atomic(&ledger_dir)?;
    println!(
        "[hive sync] merged with `{coord_url}` (updated={}, inserted={}, duplicates_ignored={}, total_tasks={})",
        summary.merged_updates,
        summary.inserted_tasks,
        summary.duplicates_ignored,
        local.tasks.len()
    );
    Ok(())
}

pub fn cmd_worker(args: &[String]) -> Result<(), String> {
    let mut coord_url = String::new();
    let mut token_env = "LEANSONIC_HIVE_TOKEN".to_string();
    let mut allow_gpus: Vec<usize> = Vec::new();
    let mut weights = String::new();
    let mut fallback_ledger: Option<PathBuf> = None;
    let mut abba_rounds: usize = 6;
    let mut verify_rounds: usize = 12;
    let mut max_trials: usize = 3;
    let mut trial_timeout_secs: u64 = 300;
    let mut trial_budget_secs: u64 = 120;
    let mut idle_secs_override: Option<u64> = None;
    let mut dry_run = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--coord" => {
                i += 1;
                coord_url = args.get(i).cloned().ok_or("missing --coord")?;
            }
            "--token-env" => {
                i += 1;
                token_env = args.get(i).cloned().ok_or("missing --token-env")?;
            }
            "--allow-gpus" => {
                i += 1;
                allow_gpus = parse_allow_gpus(args.get(i).ok_or("missing --allow-gpus")?)?;
            }
            "--weights" => {
                i += 1;
                weights = args.get(i).cloned().ok_or("missing --weights")?;
            }
            "--fallback-ledger" => {
                i += 1;
                fallback_ledger = Some(PathBuf::from(
                    args.get(i).ok_or("missing --fallback-ledger")?,
                ));
            }
            "--abba-rounds" => {
                i += 1;
                abba_rounds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --abba-rounds")?;
            }
            "--verify-rounds" => {
                i += 1;
                verify_rounds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --verify-rounds")?;
            }
            "--max-trials" => {
                i += 1;
                max_trials = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --max-trials")?;
            }
            "--trial-timeout-secs" => {
                i += 1;
                trial_timeout_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --trial-timeout-secs")?;
            }
            "--trial-budget-secs" => {
                i += 1;
                trial_budget_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --trial-budget-secs")?;
            }
            "--idle-secs" => {
                i += 1;
                idle_secs_override = Some(
                    args.get(i)
                        .and_then(|s| s.parse().ok())
                        .ok_or("bad --idle-secs")?,
                );
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown hive worker arg `{other}`")),
        }
        i += 1;
    }

    if coord_url.is_empty() {
        return Err("fail-closed: --coord <http://host:port> is required".into());
    }
    if allow_gpus.is_empty() {
        return Err("fail-closed: --allow-gpus <idx> is mandatory".into());
    }
    if !dry_run && weights.is_empty() {
        return Err("fail-closed: --weights <path> is required unless --dry-run".into());
    }
    let token = env::var(&token_env)
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("fail-closed: bearer token env `{token_env}` is unset"))?;

    let work_dir = fallback_ledger.clone().unwrap_or_else(|| {
        env::temp_dir().join(format!("leansonic_hive_worker_{}", std::process::id()))
    });
    fs::create_dir_all(&work_dir).map_err(|e| format!("create work_dir: {e}"))?;
    if work_dir.join(STOP_SENTINEL_FILE).exists() {
        return Err("hive STOP sentinel is present in worker directory".into());
    }

    // Pull latest coordinator ledger (or fail-closed / fallback if offline)
    let seed_ledger = if work_dir.join(LEDGER_FILE).exists() {
        HiveLedger::load_verified(&work_dir)?
    } else {
        HiveLedger::new(1800, leansonic_tuner::hive_core::HivePolicy::default())
    };
    let mut ledger = match http_post_json(
        &coord_url,
        "/v1/sync",
        &token,
        &seed_ledger.to_json_string(),
    ) {
        Ok((200, body)) => {
            let mut merged = seed_ledger;
            let remote = HiveLedger::from_json_str(&body)?;
            merge_ledgers_idempotent(&mut merged, &remote);
            merged.save_atomic(&work_dir)?;
            merged
        }
        Ok((code, body)) => {
            return Err(format!("coordinator rejected sync (HTTP {code}): {body}"));
        }
        Err(net_err) => {
            if let Some(fb) = &fallback_ledger {
                println!(
                    "[hive worker] coordinator unreachable ({net_err}); retaining offline fallback ledger `{}`",
                    fb.display()
                );
                return Err(format!("offline_fallback_needed: {net_err}"));
            }
            return Err(net_err);
        }
    };

    let snaps = query_live_gpu_snapshots()?;
    let host = local_hostname_private_only();
    let observed_idle = idle_secs_override.unwrap_or(ledger.policy.min_idle_secs);
    let chosen = snaps
        .iter()
        .find(|g| {
            let allow = allow_gpus.contains(&g.index);
            g.to_idle_telemetry(allow, 6000, observed_idle)
                .admits(ledger.policy)
        })
        .ok_or("fail-closed: no allowlisted GPU passed idle/thermal/VRAM/foreign-process checks")?;
    let sku_key = chosen
        .sku_key()
        .ok_or_else(|| format!("fail-closed: unsupported GPU SKU `{}`", chosen.name))?;

    if dry_run {
        println!(
            "[hive worker dry-run] GPU {} (`{sku_key}`) ready to claim from `{coord_url}`",
            chosen.index
        );
        return Ok(());
    }

    #[cfg(unix)]
    let _gpu_guard =
        bench_matrix::lock::acquire_unified(&host, chosen.index, &chosen.pci_bus_id, true)
            .map_err(|e| format!("fail-closed: GPU {} busy/contended ({e})", chosen.index))?;

    let (host_hi, host_lo) = current_host_id_pair();
    let (boot_hi, boot_lo) = current_boot_id_pair();
    let min_gain_pct = (ledger.policy.min_gain_bps as f64) / 100.0;
    let max_reg_pct = (HIVE_DEFAULT_MAX_REGRESSION_BPS_1498_SSOT as f64) / 100.0;
    let mut completed = 0usize;

    for _ in 0..max_trials {
        if work_dir.join(STOP_SENTINEL_FILE).exists() {
            println!("[hive worker] STOP sentinel detected; exiting cleanly");
            break;
        }
        let claim_req = format!(
            "{{\"sku_key\":\"{}\",\"host_hi\":{host_hi},\"host_lo\":{host_lo},\"boot_hi\":{boot_hi},\"boot_lo\":{boot_lo},\"trial_budget_secs\":{trial_budget_secs}}}",
            json_escape(sku_key)
        );
        let (code, body) = http_post_json(&coord_url, "/v1/claim", &token, &claim_req)?;
        if code != 200 {
            return Err(format!("claim failed (HTTP {code}): {body}"));
        }
        let claim_json = parse_json(&body)?;
        let claimed = matches!(claim_json.get("claimed"), Some(Json::Bool(true)));
        if !claimed {
            let reason = j_str_opt(&claim_json, "reason").unwrap_or_else(|| "none".into());
            println!(
                "[hive worker] GPU {} no task claimed ({reason})",
                chosen.index
            );
            break;
        }
        let mode = j_str_opt(&claim_json, "mode").unwrap_or_else(|| "discovery".into());
        let task_id = j_str_opt(&claim_json, "task_id").ok_or("claim missing task_id")?;
        let epoch = j_u64_opt(&claim_json, "epoch").ok_or("claim missing epoch")?;
        let label = j_str_opt(&claim_json, "label").unwrap_or_else(|| task_id.clone());
        let base_knob = j_str_opt(&claim_json, "baseline_knob").ok_or("claim missing baseline")?;
        let cand_knob =
            j_str_opt(&claim_json, "candidate_knob").ok_or("claim missing candidate")?;
        let rounds = if mode == "held_out_verify" {
            verify_rounds
        } else {
            abba_rounds
        };

        println!(
            "[hive worker] GPU {} claimed `{label}` (mode={mode}, epoch={epoch}, N={rounds})...",
            chosen.index
        );
        let mut rec = run_bounded_probe_subprocess(&ProbeSubprocessSpec {
            gpu_idx: chosen.index,
            ledger_dir: &work_dir,
            weights: &weights,
            base_knob: &base_knob,
            cand_knob: &cand_knob,
            rounds,
            phase: &mode,
            timeout_secs: trial_timeout_secs,
        })?;
        let stats = evaluate_abba_rounds_local(&rec.rounds, max_reg_pct, min_gain_pct)?;
        rec.epoch = epoch;
        rec.target_id = task_id.clone();
        rec.mean_speedup_pct = stats.mean_speedup_pct;
        rec.ci95_lo_pct = stats.ci95_lo_pct;
        rec.ci95_hi_pct = stats.ci95_hi_pct;
        rec.wins = stats.wins;
        rec.gate4_passed = stats.passed;
        rec.vram_used_mib = chosen.used_vram_mib;

        if let Some(t) = ledger.tasks.iter_mut().find(|t| t.task_id == task_id) {
            t.core.epoch = epoch;
            if mode == "held_out_verify" {
                t.core.state = HiveTaskState::VerificationQueued;
                let ev = HiveVerificationEvidence {
                    exact_0ulp: rec.exact_0ulp,
                    held_out: true,
                    foreground_ok: rec.foreground_ok,
                    target_digest_match: rec.target_id == t.task_id,
                    abba_rounds: rec.rounds.len() as u64,
                    abba_mean_gain_bps: (stats.mean_speedup_pct * 100.0).round() as i64,
                    abba_ci_lo_bps: (stats.ci95_lo_pct * 100.0).round() as i64,
                    abba_ci_hi_bps: (stats.ci95_hi_pct * 100.0).round() as i64,
                };
                let new_st = t
                    .core
                    .record_verification(epoch, ev, ledger.policy)
                    .map_err(|e| format!("worker verify transition: {e:?}"))?;
                t.last_note = format!(
                    "worker held-out verify: {:+.2}% CI=[{:+.2}%,{:+.2}%] wins={}/{} 0ulp={} -> {}",
                    stats.mean_speedup_pct,
                    stats.ci95_lo_pct,
                    stats.ci95_hi_pct,
                    stats.wins,
                    stats.rounds,
                    rec.exact_0ulp,
                    new_st.as_str()
                );
                t.verify_receipt = Some(rec);
                println!("  -> {}", t.last_note);
            } else {
                t.core.state = HiveTaskState::Leased;
                let promising = rec.exact_0ulp && stats.passed;
                let new_st = t
                    .core
                    .record_discovery(epoch, promising)
                    .map_err(|e| format!("worker discovery transition: {e:?}"))?;
                if new_st == HiveTaskState::Discovered {
                    t.core
                        .queue_verification(epoch)
                        .map_err(|e| format!("worker queue_verification: {e:?}"))?;
                }
                t.last_note = format!(
                    "worker discovery: {:+.2}% CI=[{:+.2}%,{:+.2}%] wins={}/{} 0ulp={} -> {}",
                    stats.mean_speedup_pct,
                    stats.ci95_lo_pct,
                    stats.ci95_hi_pct,
                    stats.wins,
                    stats.rounds,
                    rec.exact_0ulp,
                    t.core.state.as_str()
                );
                t.discovery_receipt = Some(rec);
                println!("  -> {}", t.last_note);
            }
        }
        ledger.save_atomic(&work_dir)?;
        let (rc, rbody) =
            http_post_json(&coord_url, "/v1/report", &token, &ledger.to_json_string())?;
        if rc != 200 {
            println!(
                "[hive worker] report warning (HTTP {rc}): {rbody}; saved locally for later sync"
            );
        }
        completed += 1;
    }

    println!(
        "[hive worker] GPU {} finished {completed} coordinated trial(s)",
        chosen.index
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 24/7 Opportunistic Watchdog (`leansonic hive watch`)
// ---------------------------------------------------------------------------

pub fn cmd_watch(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut allow_gpus: Vec<usize> = Vec::new();
    let mut weights = String::new();
    let mut coord_url: Option<String> = None;
    let mut token_env = "LEANSONIC_HIVE_TOKEN".to_string();
    let mut interval_secs: u64 = 5;
    let mut cooldown_secs: u64 = 30;
    let mut max_wall_secs: u64 = 60;
    let mut max_cycles: u64 = 3;
    let mut min_disk_mib: u64 = HIVE_DEFAULT_MIN_DISK_FREE_MIB_1498_SSOT;
    let mut trial_budget_secs: u64 = 120;
    let mut abba_rounds: usize = 6;
    let mut idle_trigger_secs: u64 = 0;
    let mut auto_replan: Option<String> = None;
    let mut fg_probe_url: Option<String> = None;
    let mut dry_run = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ledger" => {
                i += 1;
                ledger_dir = PathBuf::from(args.get(i).ok_or("missing --ledger")?);
            }
            "--allow-gpus" => {
                i += 1;
                allow_gpus = parse_allow_gpus(args.get(i).ok_or("missing --allow-gpus")?)?;
            }
            "--weights" => {
                i += 1;
                weights = args.get(i).cloned().ok_or("missing --weights")?;
            }
            "--coord" => {
                i += 1;
                coord_url = Some(args.get(i).cloned().ok_or("missing --coord")?);
            }
            "--token-env" => {
                i += 1;
                token_env = args.get(i).cloned().ok_or("missing --token-env")?;
            }
            "--interval-secs" => {
                i += 1;
                interval_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --interval-secs")?;
            }
            "--cooldown-secs" => {
                i += 1;
                cooldown_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --cooldown-secs")?;
            }
            "--max-wall-secs" => {
                i += 1;
                max_wall_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --max-wall-secs")?;
            }
            "--max-cycles" => {
                i += 1;
                max_cycles = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --max-cycles")?;
            }
            "--forever" => {
                max_cycles = u64::MAX;
                max_wall_secs = u64::MAX;
            }
            "--idle-trigger-secs" => {
                i += 1;
                idle_trigger_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --idle-trigger-secs")?;
            }
            "--auto-15m" => {
                idle_trigger_secs = HIVE_DEFAULT_IDLE_TRIGGER_SECS_1498_SSOT;
            }
            "--auto-replan" => {
                i += 1;
                let w = args.get(i).cloned().ok_or("missing --auto-replan")?;
                if !matches!(w.as_str(), "phase2" | "extended" | "wave2") {
                    return Err(format!(
                        "fail-closed: unsupported --auto-replan `{w}` (expected phase2|extended|wave2)"
                    ));
                }
                auto_replan = Some(w);
            }
            "--min-disk-mib" => {
                i += 1;
                min_disk_mib = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --min-disk-mib")?;
            }
            "--trial-budget-secs" => {
                i += 1;
                trial_budget_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --trial-budget-secs")?;
            }
            "--abba-rounds" => {
                i += 1;
                abba_rounds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --abba-rounds")?;
            }
            "--fg-probe-url" => {
                i += 1;
                fg_probe_url = Some(args.get(i).cloned().ok_or("missing --fg-probe-url")?);
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown hive watch arg `{other}`")),
        }
        i += 1;
    }

    if allow_gpus.is_empty() {
        return Err("fail-closed: --allow-gpus <idx> is mandatory for hive watch".into());
    }

    let t_start = Instant::now();
    let mut cycles: u64 = 0;
    let mut admitted: u64 = 0;
    let mut skipped_stop: u64 = 0;
    let mut skipped_fg: u64 = 0;
    let mut skipped_guard: u64 = 0;
    let mut skipped_idle_streak: u64 = 0;
    let mut auto_replans: u64 = 0;
    let mut idle_tracker = HiveIdleWatchTracker::new(idle_trigger_secs);
    let mut last_trial_done: Option<Instant> = None;
    let mut stop_reason = "max_cycles_or_wall_reached".to_string();

    while cycles < max_cycles && t_start.elapsed().as_secs() < max_wall_secs {
        cycles += 1;
        let now_mono_secs = t_start.elapsed().as_secs();
        let stop_sentinel = ledger_dir.join(STOP_SENTINEL_FILE).exists();
        if stop_sentinel {
            let _ = idle_tracker.observe(now_mono_secs, false, false, true);
            skipped_stop += 1;
            stop_reason = "stop_sentinel_detected".into();
            break;
        }
        let ledger = HiveLedger::load_verified(&ledger_dir)?;
        let (fg_active, fg_ms) = probe_foreground_server(fg_probe_url.as_deref());
        let disk_free_mib = probe_disk_free_mib(&ledger_dir).unwrap_or(0);
        let cooldown_elapsed = last_trial_done
            .map(|t| t.elapsed().as_secs() >= cooldown_secs)
            .unwrap_or(true);
        let gpu_snaps = query_live_gpu_snapshots().ok();
        let telemetry_ok = if dry_run && gpu_snaps.is_none() {
            true
        } else {
            gpu_snaps.as_ref().is_some_and(|snaps| {
                snaps.iter().any(|g| {
                    allow_gpus.contains(&g.index)
                        && g.to_idle_telemetry(true, 6000, ledger.policy.min_idle_secs)
                            .admits(ledger.policy)
                })
            })
        };

        let ok = watchdog_admits_cycle(
            stop_sentinel,
            fg_active,
            telemetry_ok,
            cooldown_elapsed,
            disk_free_mib,
            min_disk_mib,
            trial_budget_secs,
            ledger.budget.remaining_secs(),
        );
        // Lean 4 SSOT continuous idle-streak tracker (`hive_idle_streak_next_1498_ir`, `#1525`):
        // - First observation and first observation after any reset ALWAYS credit 0s.
        // - Subsequent consecutive idle samples advance strictly by monotonic wall-clock delta.
        let (observed_streak_secs, streak_ready) =
            idle_tracker.observe(now_mono_secs, ok, fg_active, stop_sentinel);
        let idle_streak_secs = idle_tracker.streak_secs();
        let state_path = ledger_dir.join("watch_state.json");
        let _ = fs::write(
            &state_path,
            format!(
                "{{\n  \"schema\": \"leansonic.hive.watch_state.v1\",\n  \"idle_streak_secs\": {idle_streak_secs},\n  \"idle_trigger_secs\": {idle_trigger_secs},\n  \"probes_released\": {admitted},\n  \"auto_replans\": {auto_replans},\n  \"last_poll_unix\": {}\n}}\n",
                now_unix_secs()
            ),
        );

        if !ok {
            if fg_active {
                skipped_fg += 1;
                println!(
                    "[hive watch] cycle {cycles}: skipped (foreground active, probe={fg_ms:.1}ms, idle_streak=0/{idle_trigger_secs}s)"
                );
            } else {
                skipped_guard += 1;
                println!(
                    "[hive watch] cycle {cycles}: skipped (telemetry_ok={telemetry_ok}, cooldown={cooldown_elapsed}, disk={disk_free_mib}/{min_disk_mib}MiB, rem_budget={}s, idle_streak=0/{idle_trigger_secs}s)",
                    ledger.budget.remaining_secs()
                );
            }
        } else if !streak_ready {
            skipped_idle_streak += 1;
            println!(
                "[hive watch] cycle {cycles}: idle accumulating ({observed_streak_secs}/{idle_trigger_secs}s, waiting for continuous idle trigger)"
            );
        } else {
            admitted += 1;
            println!(
                "[hive watch] cycle {cycles}: RELEASED PROBE (idle_streak={observed_streak_secs}/{idle_trigger_secs}s, disk={disk_free_mib}MiB, fg_probe={fg_ms:.1}ms, dry_run={dry_run})"
            );
            // Reset idle streak & anchor after releasing a probe so the next probe waits a fresh continuous idle window!
            idle_tracker.reset();
            if !dry_run {
                let allow_csv = allow_gpus
                    .iter()
                    .map(|g| g.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                // Optional auto-replan when local ledger has no remaining queued/verifying tasks
                if let Some(ref wave) = auto_replan {
                    let has_work = ledger.tasks.iter().any(|t| !t.core.state.is_terminal());
                    if !has_work && coord_url.is_none() {
                        let wave_flag = format!("--{wave}");
                        let _ = crate::hive::run(&[
                            "plan".into(),
                            "--ledger".into(),
                            ledger_dir.display().to_string(),
                            "--allow-gpus".into(),
                            allow_csv.clone(),
                            "--weights".into(),
                            weights.clone(),
                            wave_flag,
                        ]);
                        auto_replans += 1;
                    }
                }
                let step_res = if let Some(url) = &coord_url {
                    cmd_worker(&[
                        "--coord".into(),
                        url.clone(),
                        "--token-env".into(),
                        token_env.clone(),
                        "--allow-gpus".into(),
                        allow_csv,
                        "--weights".into(),
                        weights.clone(),
                        "--fallback-ledger".into(),
                        ledger_dir.display().to_string(),
                        "--abba-rounds".into(),
                        abba_rounds.to_string(),
                        "--max-trials".into(),
                        "1".into(),
                        "--trial-budget-secs".into(),
                        trial_budget_secs.to_string(),
                    ])
                } else {
                    crate::hive::run(&[
                        "run".into(),
                        "--ledger".into(),
                        ledger_dir.display().to_string(),
                        "--allow-gpus".into(),
                        allow_csv,
                        "--weights".into(),
                        weights.clone(),
                        "--abba-rounds".into(),
                        abba_rounds.to_string(),
                        "--max-trials".into(),
                        "1".into(),
                        "--trial-budget-secs".into(),
                        trial_budget_secs.to_string(),
                    ])
                };
                if let Err(e) = step_res {
                    println!("[hive watch] cycle {cycles}: bounded trial stopped cleanly ({e})");
                }
                last_trial_done = Some(Instant::now());
            }
        }
        if cycles < max_cycles && t_start.elapsed().as_secs() < max_wall_secs && interval_secs > 0 {
            thread::sleep(Duration::from_secs(interval_secs));
        }
    }

    let idle_streak_secs = idle_tracker.streak_secs();
    let uptime_secs = t_start.elapsed().as_secs();
    let receipt_path = ledger_dir.join("watch_receipt.json");
    let receipt_json = format!(
        "{{\n  \"schema\": \"leansonic.hive.watch_receipt.v1\",\n  \"uptime_secs\": {uptime_secs},\n  \"cycles\": {cycles},\n  \"admitted\": {admitted},\n  \"skipped_stop\": {skipped_stop},\n  \"skipped_foreground\": {skipped_fg},\n  \"skipped_guard\": {skipped_guard},\n  \"skipped_idle_streak\": {skipped_idle_streak},\n  \"idle_trigger_secs\": {idle_trigger_secs},\n  \"idle_streak_secs\": {idle_streak_secs},\n  \"auto_replans\": {auto_replans},\n  \"stop_reason\": \"{}\",\n  \"recorded_unix\": {}\n}}\n",
        json_escape(&stop_reason),
        now_unix_secs()
    );
    fs::write(&receipt_path, receipt_json).map_err(|e| format!("write watch_receipt.json: {e}"))?;
    println!(
        "[hive watch] finished: uptime={uptime_secs}s cycles={cycles} admitted={admitted} skipped_stop={skipped_stop} skipped_fg={skipped_fg} skipped_guard={skipped_guard} skipped_idle_streak={skipped_idle_streak} trigger={idle_trigger_secs}s reason={stop_reason}"
    );
    Ok(())
}

/// Generate a ready-to-enable `systemd --user` service unit for 24/7 15-minute continuous idle
/// auto-probe execution (`leansonic hive systemd-unit`).
pub fn cmd_systemd_unit(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut allow_gpus = String::from("0");
    let mut weights = String::from("/path/to/dory2.0-4b.gguf");
    let mut coord_url: Option<String> = None;
    let mut token_env = "LEANSONIC_HIVE_TOKEN".to_string();
    let mut idle_trigger_secs: u64 = HIVE_DEFAULT_IDLE_TRIGGER_SECS_1498_SSOT;
    let mut interval_secs: u64 = 30;
    let mut cooldown_secs: u64 = 120;
    let mut auto_replan = "wave2".to_string();
    let mut abba_rounds: usize = 8;
    let mut fg_probe_url: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ledger" => {
                i += 1;
                ledger_dir = PathBuf::from(args.get(i).ok_or("missing --ledger")?);
            }
            "--allow-gpus" => {
                i += 1;
                allow_gpus = args.get(i).cloned().ok_or("missing --allow-gpus")?;
            }
            "--weights" => {
                i += 1;
                weights = args.get(i).cloned().ok_or("missing --weights")?;
            }
            "--coord" => {
                i += 1;
                coord_url = Some(args.get(i).cloned().ok_or("missing --coord")?);
            }
            "--token-env" => {
                i += 1;
                token_env = args.get(i).cloned().ok_or("missing --token-env")?;
            }
            "--idle-trigger-secs" => {
                i += 1;
                idle_trigger_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --idle-trigger-secs")?;
            }
            "--interval-secs" => {
                i += 1;
                interval_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --interval-secs")?;
            }
            "--cooldown-secs" => {
                i += 1;
                cooldown_secs = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --cooldown-secs")?;
            }
            "--auto-replan" => {
                i += 1;
                auto_replan = args.get(i).cloned().ok_or("missing --auto-replan")?;
            }
            "--abba-rounds" => {
                i += 1;
                abba_rounds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --abba-rounds")?;
            }
            "--fg-probe-url" => {
                i += 1;
                fg_probe_url = Some(args.get(i).cloned().ok_or("missing --fg-probe-url")?);
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("missing --out")?));
            }
            other => return Err(format!("unknown hive systemd-unit arg `{other}`")),
        }
        i += 1;
    }
    let bin = env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "leansonic".into());
    let mut exec = format!(
        "{bin} hive watch --ledger {} --allow-gpus {allow_gpus} --weights {weights} --idle-trigger-secs {idle_trigger_secs} --interval-secs {interval_secs} --cooldown-secs {cooldown_secs} --abba-rounds {abba_rounds} --auto-replan {auto_replan} --forever",
        ledger_dir.display()
    );
    if let Some(ref u) = coord_url {
        exec.push_str(&format!(" --coord {u} --token-env {token_env}"));
    }
    if let Some(ref fg) = fg_probe_url {
        exec.push_str(&format!(" --fg-probe-url {fg}"));
    }
    let unit = format!(
        "[Unit]\nDescription=LeanSonic Private Hive 15-Minute Idle Auto-Probe Watchdog\nAfter=network-online.target\n\n[Service]\nType=simple\nEnvironment=CUDA_DEVICE_ORDER=PCI_BUS_ID\nExecStart={exec}\nRestart=on-failure\nRestartSec=30\nNice=10\n\n[Install]\nWantedBy=default.target\n"
    );
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir systemd dir: {e}"))?;
        }
        fs::write(&path, &unit).map_err(|e| format!("write systemd unit: {e}"))?;
        println!("[hive systemd-unit] wrote {}", path.display());
    } else {
        print!("{unit}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Isolated Opt-In Issue Publisher (`leansonic hive publish`, dry-run default)
// ---------------------------------------------------------------------------

/// Pre-publish privacy/hygiene check: rejects any GPU UUID, local home path,
/// internal host marker, or bearer secret before touching GitHub or mock files.
pub fn check_draft_hygiene_clean(md: &str) -> Result<(), String> {
    let forbidden = [
        ("GPU-", "GPU UUID"),
        ("/home/", "Linux local home path"),
        ("/Users/", "macOS local home path"),
        ("Authorization: Bearer", "bearer credential"),
        ("ghp_", "GitHub token"),
        ("github_pat_", "GitHub PAT"),
    ];
    for (needle, label) in forbidden {
        if md.contains(needle) {
            return Err(format!(
                "hygiene violation: draft contains {label} (`{needle}`)"
            ));
        }
    }
    Ok(())
}

fn existing_issue_has_digest_mock(mock_dir: &Path, short_id: &str) -> Result<bool, String> {
    if !mock_dir.exists() {
        return Ok(false);
    }
    for entry in fs::read_dir(mock_dir).map_err(|e| format!("read mock_gh_dir: {e}"))? {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            let text = fs::read_to_string(&p).unwrap_or_default();
            if text.contains(short_id) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn existing_issue_has_digest_gh(repo: &str, short_id: &str) -> Result<bool, String> {
    let out = Command::new("gh")
        .args([
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "all",
            "--search",
            short_id,
            "--json",
            "number,title,body",
        ])
        .output()
        .map_err(|e| format!("invoke gh issue list: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "gh issue list failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(text.contains(short_id))
}

pub fn cmd_publish(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut out_dir = PathBuf::from("./hive-published");
    let mut repo = "tjm8874/LeanSonic".to_string();
    let mut execute = false;
    let mut mock_gh_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ledger" => {
                i += 1;
                ledger_dir = PathBuf::from(args.get(i).ok_or("missing --ledger")?);
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("missing --out-dir")?);
            }
            "--repo" => {
                i += 1;
                repo = args.get(i).cloned().ok_or("missing --repo")?;
            }
            "--execute" => execute = true,
            "--mock-gh-dir" => {
                i += 1;
                mock_gh_dir = Some(PathBuf::from(args.get(i).ok_or("missing --mock-gh-dir")?));
            }
            other => return Err(format!("unknown hive publish arg `{other}`")),
        }
        i += 1;
    }

    // Explicit owner opt-in required for real `--execute` (mock fixture allowed with `--execute`)
    let env_opt_in = env::var("LEANSONIC_HIVE_PUBLISH_OPT_IN")
        .map(|v| v == "1")
        .unwrap_or(false);
    let opt_in_enabled = execute && (mock_gh_dir.is_some() || env_opt_in);
    if execute && !opt_in_enabled {
        return Err(
            "fail-closed: live GitHub publishing requires BOTH --execute and LEANSONIC_HIVE_PUBLISH_OPT_IN=1"
                .into(),
        );
    }

    let mut ledger = HiveLedger::load_verified(&ledger_dir)?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("create out-dir: {e}"))?;
    if let Some(mdir) = &mock_gh_dir {
        fs::create_dir_all(mdir).map_err(|e| format!("create mock-gh-dir: {e}"))?;
    }

    let mut published = 0usize;
    let mut skipped_dup = 0usize;

    for idx in 0..ledger.tasks.len() {
        if ledger.tasks[idx].core.state != HiveTaskState::Validated {
            continue;
        }
        let task_id = ledger.tasks[idx].task_id.clone();
        let label = ledger.tasks[idx].label.clone();
        let short_id = task_id[..16.min(task_id.len())].to_string();
        let md = render_issue_draft_markdown(&ledger.tasks[idx])?;
        let hygiene_clean = check_draft_hygiene_clean(&md).is_ok();
        let existing_found = if let Some(mdir) = &mock_gh_dir {
            existing_issue_has_digest_mock(mdir, &short_id)?
        } else if opt_in_enabled {
            existing_issue_has_digest_gh(&repo, &short_id)?
        } else {
            false
        };

        if existing_found {
            skipped_dup += 1;
            println!(
                "[hive publish] skipped `{label}` (digest `{short_id}` already exists in Issues)"
            );
            continue;
        }

        // Lean 4 SSOT isolated publisher gate (`hive_publish_admit_1498_ir`)
        let dry_or_live_opt_in = if execute { opt_in_enabled } else { true };
        let already_published =
            ledger.tasks[idx].core.promoted || ledger.tasks[idx].published_dedup;
        if !can_publish_issue(
            dry_or_live_opt_in,
            HiveCallerRole::Publisher,
            ledger.tasks[idx].core.state,
            already_published,
            existing_found,
            hygiene_clean,
            ledger.daily_issues_emitted,
            ledger.policy.daily_issue_cap,
        ) {
            println!(
                "[hive publish] blocked `{label}` by Lean publisher guard (promoted={}, published_dedup={}, hygiene={hygiene_clean}, daily={}/{})",
                ledger.tasks[idx].core.promoted,
                ledger.tasks[idx].published_dedup,
                ledger.daily_issues_emitted,
                ledger.policy.daily_issue_cap
            );
            continue;
        }

        let title = md
            .lines()
            .next()
            .unwrap_or("[Private Hive] Verified Schedule Candidate")
            .trim_start_matches("# ")
            .to_string();

        if !execute {
            println!(
                "[hive publish dry-run] WOULD create Issue in `{repo}`: `{title}` (digest={short_id})"
            );
            continue;
        }

        // Write verified receipt & draft bundle first
        let md_path = out_dir.join(format!("published_issue_{short_id}.md"));
        fs::write(&md_path, &md).map_err(|e| format!("write published md: {e}"))?;

        let issue_ref = if let Some(mdir) = &mock_gh_dir {
            let next_num = fs::read_dir(mdir).map(|rd| rd.count() + 1).unwrap_or(1);
            let mock_path = mdir.join(format!("issue_{next_num}_{short_id}.json"));
            let payload = format!(
                "{{\n  \"number\": {next_num},\n  \"repo\": \"{}\",\n  \"task_id\": \"{}\",\n  \"title\": \"{}\",\n  \"body\": \"{}\"\n}}\n",
                json_escape(&repo),
                json_escape(&task_id),
                json_escape(&title),
                json_escape(&md)
            );
            fs::write(&mock_path, payload).map_err(|e| format!("write mock issue: {e}"))?;
            format!("mock://{repo}#{next_num}")
        } else {
            let out = Command::new("gh")
                .args([
                    "issue",
                    "create",
                    "--repo",
                    &repo,
                    "--title",
                    &title,
                    "--body-file",
                    &md_path.display().to_string(),
                    "--label",
                    "enhancement",
                ])
                .output()
                .map_err(|e| format!("invoke gh issue create: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "gh issue create failed (no ledger mutation on error): {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };

        ledger.tasks[idx].core.promoted = true;
        ledger.tasks[idx].published_dedup = true;
        ledger.tasks[idx].last_note = format!("published via isolated publisher -> {issue_ref}");
        ledger.daily_issues_emitted += 1;
        ledger.save_atomic(&ledger_dir)?;
        published += 1;
        println!("[hive publish] created Issue `{issue_ref}` (digest={short_id})");
    }

    println!(
        "[hive publish] done (execute={execute}, published={published}, skipped_existing={skipped_dup}, daily={}/{})",
        ledger.daily_issues_emitted, ledger.policy.daily_issue_cap
    );
    Ok(())
}

/// Monotonic-clock continuous idle-streak tracker (`#1525`, backed by `hive_idle_streak_next_1498_ir`).
/// First observation and first observation after any activity/stop/probe-release reset ALWAYS
/// record `0s` elapsed; subsequent consecutive idle samples advance strictly by monotonic elapsed time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiveIdleWatchTracker {
    idle_trigger_secs: u64,
    idle_streak_secs: u64,
    last_idle_sample_secs: Option<u64>,
}

impl HiveIdleWatchTracker {
    pub const fn new(idle_trigger_secs: u64) -> Self {
        Self {
            idle_trigger_secs,
            idle_streak_secs: 0,
            last_idle_sample_secs: None,
        }
    }

    pub const fn streak_secs(&self) -> u64 {
        self.idle_streak_secs
    }

    pub fn reset(&mut self) {
        self.idle_streak_secs = 0;
        self.last_idle_sample_secs = None;
    }

    /// Observe one poll cycle at monotonic timestamp `now_mono_secs`.
    /// Returns `(observed_streak_secs, trigger_ready)`.
    pub fn observe(
        &mut self,
        now_mono_secs: u64,
        gpu_idle_ok: bool,
        fg_active: bool,
        stop_sentinel: bool,
    ) -> (u64, bool) {
        let (has_prev, elapsed_secs) = match self.last_idle_sample_secs {
            Some(prev) => (true, now_mono_secs.saturating_sub(prev)),
            None => (false, 0),
        };
        let next = idle_streak_next(
            self.idle_streak_secs,
            elapsed_secs,
            elapsed_secs,
            has_prev,
            gpu_idle_ok,
            fg_active,
            stop_sentinel,
        );
        self.idle_streak_secs = next;
        if gpu_idle_ok && !fg_active && !stop_sentinel {
            self.last_idle_sample_secs = Some(now_mono_secs);
            let ready = idle_trigger_ready(self.idle_streak_secs, self.idle_trigger_secs);
            (self.idle_streak_secs, ready)
        } else {
            self.last_idle_sample_secs = None;
            (0, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hive::{AbbaRound, HiveTaskRecord, HiveTrialReceipt};
    use leansonic_tuner::hive_core::{
        HivePolicy, HiveScheduleFamily, HiveTargetIdentity, HiveTaskCore, HiveTaskRole,
    };

    fn make_task(
        label: &str,
        sku: &str,
        state: HiveTaskState,
        epoch: u64,
        promoted: bool,
    ) -> HiveTaskRecord {
        let identity = HiveTargetIdentity {
            source_commit: "deadbeef1234".into(),
            contract_rev: "leansonic-hive-v1-1498".into(),
            model_digest: sha256_hex(b"dory2-test"),
            shape_key: "dory2_4b_q8_k4_p8192_prefill".into(),
            family: HiveScheduleFamily::Dory2PrefillChunk,
            baseline_knob: "prefill_chunk=2048,wy_gdp=1,k=4".into(),
            candidate_knob: "prefill_chunk=4096,wy_gdp=1,k=4".into(),
            sku_key: sku.into(),
            driver_key: "595.112.07".into(),
            power_profile: "300.00W".into(),
            fixture_digest: sha256_hex(b"fixture-1498"),
        };
        let task_id = identity.sha256_id();
        let (hi, lo) = identity.digest_u64_pair();
        let mut core = HiveTaskCore::new(identity.family, hi, lo);
        core.state = state;
        core.epoch = epoch;
        core.promoted = promoted;
        let verify_receipt = if state == HiveTaskState::Validated {
            Some(HiveTrialReceipt {
                phase: "held_out_verify".into(),
                epoch,
                target_id: task_id.clone(),
                exact_0ulp: true,
                output_sha256_a: sha256_hex(b"exact"),
                output_sha256_b: sha256_hex(b"exact"),
                dispatch_proof: "dory2_probe:test".into(),
                foreground_ok: true,
                foreground_p95_delta_pct: 0.0,
                vram_used_mib: 2,
                gpu_secs: 60,
                rounds: vec![
                    AbbaRound {
                        a1_ms: 100.0,
                        b1_ms: 96.0,
                        b2_ms: 96.0,
                        a2_ms: 100.0
                    };
                    6
                ],
                mean_speedup_pct: 4.0,
                ci95_lo_pct: 3.8,
                ci95_hi_pct: 4.2,
                wins: 6,
                gate4_passed: true,
                recorded_unix: 1000,
            })
        } else {
            None
        };
        HiveTaskRecord {
            task_id,
            label: label.into(),
            role: HiveTaskRole::PositiveControl,
            identity,
            hypothesis: "unit test".into(),
            tuner_score: 33.4,
            sol_bw_mbps: 1_117_200,
            core,
            published_dedup: promoted,
            discovery_receipt: None,
            verify_receipt,
            last_note: "test".into(),
        }
    }

    #[test]
    fn ledger_merge_is_idempotent_and_preserves_terminal_immutability() {
        let mut loc = HiveLedger::new(1800, HivePolicy::default());
        loc.tasks.push(make_task(
            "t1",
            "rtx_pro_5000_72gb_cc120",
            HiveTaskState::Validated,
            2,
            false,
        ));

        // 1. Incoming stale Queued / Rejected must NEVER overwrite Validated
        let mut stale = HiveLedger::new(1800, HivePolicy::default());
        stale.tasks.push(make_task(
            "t1",
            "rtx_pro_5000_72gb_cc120",
            HiveTaskState::Rejected,
            9,
            false,
        ));
        let s1 = merge_ledgers_idempotent(&mut loc, &stale);
        assert_eq!(s1.merged_updates, 0);
        assert_eq!(s1.duplicates_ignored, 1);
        assert_eq!(loc.tasks[0].core.state, HiveTaskState::Validated);
        assert_eq!(loc.tasks[0].core.epoch, 2);
        assert_eq!(loc.tasks[0].verify_receipt.as_ref().unwrap().epoch, 2);

        // 2. `#1526` Gate 3 — incoming epoch=1 promoted=true must NEVER regress epoch 2->1
        //    or overwrite verify_receipt.epoch=2; records ONLY separate `published_dedup = true`.
        let mut old_ep1 = HiveLedger::new(1800, HivePolicy::default());
        old_ep1.tasks.push(make_task(
            "t1",
            "rtx_pro_5000_72gb_cc120",
            HiveTaskState::Validated,
            1,
            true,
        ));
        let s_ep1 = merge_ledgers_idempotent(&mut loc, &old_ep1);
        assert_eq!(s_ep1.merged_updates, 1);
        assert_eq!(loc.tasks[0].core.epoch, 2);
        assert_eq!(loc.tasks[0].verify_receipt.as_ref().unwrap().epoch, 2);
        assert!(!loc.tasks[0].core.promoted);
        assert!(loc.tasks[0].published_dedup);
        // Publisher guard blocks duplicate publishing using `promoted || published_dedup`
        assert!(!can_publish_issue(
            true,
            HiveCallerRole::Publisher,
            loc.tasks[0].core.state,
            loc.tasks[0].core.promoted || loc.tasks[0].published_dedup,
            false,
            true,
            0,
            2,
        ));
        // Resend of epoch=1 is strictly idempotent (0 updates)
        let s_ep1_dup = merge_ledgers_idempotent(&mut loc, &old_ep1);
        assert_eq!(s_ep1_dup.merged_updates, 0);
        assert_eq!(s_ep1_dup.duplicates_ignored, 1);

        // 3. `#1526` Gate 3 — incoming epoch=3 promoted=true also preserves terminal epoch=2
        //    and verify_receipt.epoch=2 (no overwrite on mismatched terminal epoch).
        let mut ep3 = HiveLedger::new(1800, HivePolicy::default());
        ep3.tasks.push(make_task(
            "t1",
            "rtx_pro_5000_72gb_cc120",
            HiveTaskState::Validated,
            3,
            true,
        ));
        let s_ep3 = merge_ledgers_idempotent(&mut loc, &ep3);
        assert_eq!(s_ep3.merged_updates, 0);
        assert_eq!(s_ep3.duplicates_ignored, 1);
        assert_eq!(loc.tasks[0].core.epoch, 2);
        assert_eq!(loc.tasks[0].verify_receipt.as_ref().unwrap().epoch, 2);
        assert!(!loc.tasks[0].core.promoted);
        assert!(loc.tasks[0].published_dedup);

        // 4. `#1526` Gate 3 — incoming same epoch=2 promoted=true IS absorbed monotonically
        //    while keeping epoch=2 and local verify_receipt.epoch=2 intact.
        let mut prom = HiveLedger::new(1800, HivePolicy::default());
        prom.tasks.push(make_task(
            "t1",
            "rtx_pro_5000_72gb_cc120",
            HiveTaskState::Validated,
            2,
            true,
        ));
        let s2 = merge_ledgers_idempotent(&mut loc, &prom);
        assert_eq!(s2.merged_updates, 1);
        assert_eq!(loc.tasks[0].core.epoch, 2);
        assert_eq!(loc.tasks[0].verify_receipt.as_ref().unwrap().epoch, 2);
        assert!(loc.tasks[0].core.promoted);
        assert!(loc.tasks[0].published_dedup);

        // 5. Resend of epoch=2 (and epoch=1, epoch=3) is strictly idempotent (0 updates)
        let s3 = merge_ledgers_idempotent(&mut loc, &prom);
        assert_eq!(s3.merged_updates, 0);
        assert_eq!(s3.duplicates_ignored, 1);
        let s4 = merge_ledgers_idempotent(&mut loc, &old_ep1);
        assert_eq!(s4.merged_updates, 0);
        assert_eq!(s4.duplicates_ignored, 1);
        let s5 = merge_ledgers_idempotent(&mut loc, &ep3);
        assert_eq!(s5.merged_updates, 0);
        assert_eq!(s5.duplicates_ignored, 1);

        // 6. Independent fresh local epoch=2 merged directly with epoch=3 promoted=true absorbs published_dedup
        let mut loc_fresh = HiveLedger::new(1800, HivePolicy::default());
        loc_fresh.tasks.push(make_task(
            "t1",
            "rtx_pro_5000_72gb_cc120",
            HiveTaskState::Validated,
            2,
            false,
        ));
        let sf = merge_ledgers_idempotent(&mut loc_fresh, &ep3);
        assert_eq!(sf.merged_updates, 1);
        assert_eq!(loc_fresh.tasks[0].core.epoch, 2);
        assert_eq!(loc_fresh.tasks[0].verify_receipt.as_ref().unwrap().epoch, 2);
        assert!(!loc_fresh.tasks[0].core.promoted);
        assert!(loc_fresh.tasks[0].published_dedup);
    }

    #[test]
    fn idle_watch_tracker_enforces_monotonic_clock_and_zero_first_sample_1525() {
        let mut tr = HiveIdleWatchTracker::new(900);
        // t=0s: first observation MUST credit 0s and reject
        assert_eq!(tr.observe(0, true, false, false), (0, false));
        // t=899s: 899s elapsed < 900s -> MUST reject
        assert_eq!(tr.observe(899, true, false, false), (899, false));
        // t=900s: 900s elapsed == 900s -> FIRST admit!
        assert_eq!(tr.observe(900, true, false, false), (900, true));
        tr.reset();
        // Immediately after probe release: first idle sample MUST be 0s (not 1s or interval)
        assert_eq!(tr.observe(901, true, false, false), (0, false));
        // Accumulate 500s of idle
        assert_eq!(tr.observe(1401, true, false, false), (500, false));
        // Foreground activity interrupts idle -> immediate reset to 0s
        assert_eq!(tr.observe(1410, false, true, false), (0, false));
        // First idle observation right after activity MUST be 0s (NOT 10s, NOT 900s)
        assert_eq!(tr.observe(1420, true, false, false), (0, false));
        // 899s after recovery -> still rejected
        assert_eq!(tr.observe(2319, true, false, false), (899, false));
        // 900s after recovery -> admitted
        assert_eq!(tr.observe(2320, true, false, false), (900, true));
    }

    #[test]
    fn hygiene_gate_rejects_uuid_local_paths_and_tokens() {
        assert!(
            check_draft_hygiene_clean("# Clean draft\n- SKU: rtx_pro_5000_72gb_cc120\n").is_ok()
        );
        assert!(check_draft_hygiene_clean("uuid=GPU-1234-5678").is_err());
        assert!(check_draft_hygiene_clean(concat!("path=/ho", "me/user/model.gguf")).is_err());
        assert!(check_draft_hygiene_clean(concat!("path=/Us", "ers/dev/model.gguf")).is_err());
        assert!(check_draft_hygiene_clean(concat!("token=gh", "p_123456")).is_err());
    }
}
