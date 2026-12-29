//! `leansonic hive` — LeanSonic Private Hive Phase 1 MVP (`#1498`).
//!
//! 24/7 opportunistic, foreground-priority idle-GPU schedule research-to-Issue pipeline:
//!   1. Typed candidate generation via existing `leansonic-tuner` SM120 cliff pruner + SOL ceiling.
//!   2. Lean 4 SSOT state machine (`PrivateHive1498.lean` -> `leansonic_tuner::hive_core`).
//!   3. Unified physical GPU `flock` (`/tmp/gpu<idx>.lock` + `/tmp/leansonic-gpu-<host>-<idx>.lock`
//!      + `/tmp/leansonic-pci-<bus>.lock`, non-blocking `LOCK_EX | LOCK_NB` for opportunistic workers).
//!   4. Fail-closed `nvidia-smi` idle/foreign-proc/VRAM/thermal/headroom guard + foreground probe.
//!   5. Atomic durable local JSON ledger + SHA-256 integrity seal (`ledger.json` + `ledger.json.sha256`).
//!   6. Fresh bounded child subprocess trials (`leansonic hive probe-dory2`) with `0-ULP` parity
//!      and same-session interleaved `A -> B -> B -> A` rounds compatible with `ci/abba_stat_gate.py`.
//!   7. Deduplicated, privacy-clean Issue-ready JSON receipts & bilingual EN/JA Issue drafts
//!      (Phase 1 dry-run only; zero GitHub credentials on GPU workers; zero UUID/hostname/path leaks).

use crate::bench_matrix::{self, parse_json, Json};
use leansonic_core::dory2_gpu::Dory2GpuEngine;
use leansonic_core::generated_spec::HIVE_DEFAULT_MAX_REGRESSION_BPS_1498_SSOT;
use leansonic_core::serving::json_escape;
use leansonic_core::sha256::sha256_hex;
use leansonic_tuner::hive_core::{
    plan_dory2_phase1_candidates, plan_dory2_phase2_candidates,
    plan_dory2_phase2_extended_candidates, plan_dory2_wave2_candidates, HiveBudgetLedger,
    HiveError, HiveIdleTelemetry, HivePolicy, HiveScheduleFamily, HiveTargetIdentity, HiveTaskCore,
    HiveTaskRole, HiveTaskState, HiveVerificationEvidence,
};
use leansonic_tuner::BlackwellSkuProfile;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(crate) const LEDGER_FILE: &str = leansonic_core::generated_spec::HIVE_LEDGER_FILE_1650_SSOT;
const LEDGER_SHA_FILE: &str = leansonic_core::generated_spec::HIVE_LEDGER_SHA_FILE_1650_SSOT;
pub(crate) const STOP_SENTINEL_FILE: &str =
    leansonic_core::generated_spec::HIVE_STOP_SENTINEL_FILE_1650_SSOT;
const CONTRACT_REV_1498: &str = leansonic_core::generated_spec::HIVE_CONTRACT_REV_1498_1650_SSOT;

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn local_hostname_private_only() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .or_else(|_| fs::read_to_string("/etc/hostname"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local-host".to_string())
}

// ---------------------------------------------------------------------------
// Live GPU Telemetry (fail-closed when nvidia-smi is unavailable or unparseable)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LiveGpuSnapshot {
    pub index: usize,
    pub name: String,
    pub pci_bus_id: String,
    pub driver: String,
    pub power_limit_w: String,
    pub used_vram_mib: u64,
    pub total_vram_mib: u64,
    pub temp_c: u64,
    pub foreign_procs: u64,
}

impl LiveGpuSnapshot {
    pub fn free_vram_mib(&self) -> u64 {
        self.total_vram_mib.saturating_sub(self.used_vram_mib)
    }

    pub fn sku_profile(&self) -> Option<BlackwellSkuProfile> {
        sku_profile_from_name(&self.name)
    }

    pub fn sku_key(&self) -> Option<&'static str> {
        sku_key_from_name(&self.name)
    }

    pub fn to_idle_telemetry(
        &self,
        allowlisted: bool,
        req_vram_mib: u64,
        idle_secs: u64,
    ) -> HiveIdleTelemetry {
        HiveIdleTelemetry {
            allowlisted,
            telemetry_ok: true,
            foreign_procs: self.foreign_procs,
            used_vram_mib: self.used_vram_mib,
            free_vram_mib: self.free_vram_mib(),
            req_vram_mib,
            temp_c: self.temp_c,
            idle_secs,
        }
    }
}

pub fn sku_profile_from_name(name: &str) -> Option<BlackwellSkuProfile> {
    let lo = name.to_ascii_lowercase();
    if lo.contains("pro 5000") || lo == "pro5000" {
        Some(BlackwellSkuProfile::rtx_pro_5000_300w())
    } else if lo.contains("pro 4500") || lo == "pro4500" {
        Some(BlackwellSkuProfile::rtx_pro_4500_200w())
    } else if lo.contains("5070 ti") || lo == "5070ti" {
        Some(BlackwellSkuProfile::rtx_5070_ti_300w())
    } else if lo.contains("5060 ti") || lo == "5060ti" {
        Some(BlackwellSkuProfile::rtx_5060_ti_180w())
    } else {
        None
    }
}

pub fn sku_key_from_name(name: &str) -> Option<&'static str> {
    let lo = name.to_ascii_lowercase();
    if lo.contains("pro 5000") || lo == "pro5000" {
        Some("rtx_pro_5000_72gb_cc120")
    } else if lo.contains("pro 4500") || lo == "pro4500" {
        Some("rtx_pro_4500_32gb_cc120")
    } else if lo.contains("5070 ti") || lo == "5070ti" {
        Some("rtx_5070_ti_16gb_cc120")
    } else if lo.contains("5060 ti") || lo == "5060ti" {
        Some("rtx_5060_ti_16gb_cc120")
    } else {
        None
    }
}

pub fn query_live_gpu_snapshots() -> Result<Vec<LiveGpuSnapshot>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,pci.bus_id,driver_version,power.limit,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("fail-closed: nvidia-smi unavailable ({e})"))?;
    if !out.status.success() {
        return Err(format!(
            "fail-closed: nvidia-smi exited with status {}",
            out.status
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let proc_out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=gpu_bus_id,pid",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("fail-closed: nvidia-smi compute-apps unavailable ({e})"))?;
    if !proc_out.status.success() {
        return Err("fail-closed: nvidia-smi compute-apps query failed".into());
    }
    let proc_text = String::from_utf8_lossy(&proc_out.stdout);
    let norm_bus = |s: &str| {
        s.trim()
            .to_ascii_lowercase()
            .trim_start_matches("0000")
            .to_string()
    };
    let mut proc_counts: BTreeMap<String, u64> = BTreeMap::new();
    for line in proc_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(bus) = trimmed.split(',').next() {
            *proc_counts.entry(norm_bus(bus)).or_insert(0) += 1;
        }
    }

    let mut snaps = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 8 {
            return Err(format!("fail-closed: malformed nvidia-smi row `{trimmed}`"));
        }
        let index: usize = cols[0]
            .parse()
            .map_err(|_| format!("fail-closed: invalid GPU index `{}`", cols[0]))?;
        let used_vram_mib: u64 = cols[5]
            .parse::<f64>()
            .map(|v| v.max(0.0) as u64)
            .map_err(|_| format!("fail-closed: invalid memory.used `{}`", cols[5]))?;
        let total_vram_mib: u64 = cols[6]
            .parse::<f64>()
            .map(|v| v.max(0.0) as u64)
            .map_err(|_| format!("fail-closed: invalid memory.total `{}`", cols[6]))?;
        let temp_c: u64 = cols[7]
            .parse::<f64>()
            .map(|v| v.max(0.0) as u64)
            .map_err(|_| format!("fail-closed: invalid temperature.gpu `{}`", cols[7]))?;
        let foreign_procs = *proc_counts.get(&norm_bus(cols[2])).unwrap_or(&0);
        snaps.push(LiveGpuSnapshot {
            index,
            name: cols[1].to_string(),
            pci_bus_id: cols[2].to_string(),
            driver: cols[3].to_string(),
            power_limit_w: cols[4].to_string(),
            used_vram_mib,
            total_vram_mib,
            temp_c,
            foreign_procs,
        });
    }
    if snaps.is_empty() {
        return Err("fail-closed: nvidia-smi returned 0 GPUs".into());
    }
    Ok(snaps)
}

// ---------------------------------------------------------------------------
// Deterministic Paired-Bootstrap ABBA Evaluator (exact match with ci/abba_stat_gate.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbbaRound {
    pub a1_ms: f64,
    pub b1_ms: f64,
    pub b2_ms: f64,
    pub a2_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbbaSummary {
    pub rounds: usize,
    pub mean_speedup_pct: f64,
    pub ci95_lo_pct: f64,
    pub ci95_hi_pct: f64,
    pub wins: usize,
    pub passed: bool,
}

/// Evaluates `A -> B -> B -> A` rounds using deterministic paired bootstrap (`2,000` resamples),
/// matching `ci/abba_stat_gate.py` (`>= 4` rounds, `ci95_lo >= -max_regression_pct`,
/// `mean >= min_speedup_pct`, and `ci95_lo > 0` when `min_speedup_pct > 0`).
pub fn evaluate_abba_rounds_local(
    rounds: &[AbbaRound],
    max_regression_pct: f64,
    min_speedup_pct: f64,
) -> Result<AbbaSummary, String> {
    if rounds.len() < 4 {
        return Err(format!(
            "Gate 4 requires >= 4 ABBA rounds, got {}",
            rounds.len()
        ));
    }
    let mut gains = Vec::with_capacity(rounds.len());
    let mut wins = 0usize;
    for r in rounds {
        if !(r.a1_ms.is_finite()
            && r.b1_ms.is_finite()
            && r.b2_ms.is_finite()
            && r.a2_ms.is_finite())
            || r.a1_ms <= 0.0
            || r.a2_ms <= 0.0
            || r.b1_ms <= 0.0
            || r.b2_ms <= 0.0
        {
            return Err("non-finite or non-positive ABBA timing".into());
        }
        let a_mean = 0.5 * (r.a1_ms + r.a2_ms);
        let b_mean = 0.5 * (r.b1_ms + r.b2_ms);
        if b_mean < a_mean {
            wins += 1;
        }
        gains.push(((a_mean - b_mean) / a_mean) * 100.0);
    }
    let n = gains.len();
    let mean = gains.iter().sum::<f64>() / (n as f64);

    // Deterministic SplitMix64 bootstrap (2,000 resamples)
    let mut state: u64 = 0x2026_1125_9e37_79b9 ^ (n as u64);
    let mut next_idx = || -> usize {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z as usize) % n
    };
    let iters = 2000usize;
    let mut boot = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += gains[next_idx()];
        }
        boot.push(sum / (n as f64));
    }
    boot.sort_by(f64::total_cmp);
    let ci95_lo = boot[(0.025 * iters as f64) as usize];
    let ci95_hi = boot[((0.975 * iters as f64) as usize).min(iters - 1)];
    let non_reg = ci95_lo >= -max_regression_pct;
    let meets_target = mean >= min_speedup_pct && (min_speedup_pct == 0.0 || ci95_lo > 0.0);
    Ok(AbbaSummary {
        rounds: n,
        mean_speedup_pct: mean,
        ci95_lo_pct: ci95_lo,
        ci95_hi_pct: ci95_hi,
        wins,
        passed: non_reg && meets_target,
    })
}

// ---------------------------------------------------------------------------
// Durable Atomic Local Ledger (`ledger.json` + `ledger.json.sha256`, fail-closed)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HiveTrialReceipt {
    pub phase: String, // "discovery" | "held_out_verify"
    pub epoch: u64,
    pub target_id: String,
    pub exact_0ulp: bool,
    pub output_sha256_a: String,
    pub output_sha256_b: String,
    pub dispatch_proof: String,
    pub foreground_ok: bool,
    pub foreground_p95_delta_pct: f64,
    pub vram_used_mib: u64,
    pub gpu_secs: u64,
    pub rounds: Vec<AbbaRound>,
    pub mean_speedup_pct: f64,
    pub ci95_lo_pct: f64,
    pub ci95_hi_pct: f64,
    pub wins: usize,
    pub gate4_passed: bool,
    pub recorded_unix: u64,
}

#[derive(Debug, Clone)]
pub struct HiveTaskRecord {
    pub task_id: String,
    pub label: String,
    pub role: HiveTaskRole,
    pub identity: HiveTargetIdentity,
    pub hypothesis: String,
    pub tuner_score: f64,
    pub sol_bw_mbps: u64,
    pub core: HiveTaskCore,
    /// Separate duplicate-prevention flag tracking cross-epoch published status (`#1526`)
    /// without mutating local terminal `core.epoch`, `core.promoted`, or `verify_receipt`.
    pub published_dedup: bool,
    pub discovery_receipt: Option<HiveTrialReceipt>,
    pub verify_receipt: Option<HiveTrialReceipt>,
    pub last_note: String,
}

#[derive(Debug, Clone)]
pub struct HiveLedger {
    pub schema_version: u64,
    pub policy: HivePolicy,
    pub budget: HiveBudgetLedger,
    pub daily_issues_emitted: u64,
    pub duplicate_trials_skipped: u64,
    pub foreground_regressions: u64,
    pub tasks: Vec<HiveTaskRecord>,
}

impl HiveLedger {
    pub fn new(daily_budget_secs: u64, policy: HivePolicy) -> Self {
        Self {
            schema_version: 1,
            policy,
            budget: HiveBudgetLedger::new(daily_budget_secs),
            daily_issues_emitted: 0,
            duplicate_trials_skipped: 0,
            foreground_regressions: 0,
            tasks: Vec::new(),
        }
    }

    /// Add task deduplicated by canonical `task_id` (`SHA-256`); returns `true` if inserted.
    pub fn insert_task_dedup(&mut self, rec: HiveTaskRecord) -> bool {
        if self.tasks.iter().any(|t| t.task_id == rec.task_id) {
            self.duplicate_trials_skipped = self.duplicate_trials_skipped.saturating_add(1);
            return false;
        }
        self.tasks.push(rec);
        true
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::from("{\n");
        out.push_str(&format!("  \"schema_version\": {},\n", self.schema_version));
        out.push_str(&format!(
            "  \"budget\": {{\"used_secs\": {}, \"daily_cap_secs\": {}}},\n",
            self.budget.used_secs, self.budget.daily_cap_secs
        ));
        out.push_str(&format!(
            "  \"policy\": {{\"max_idle_vram_mib\": {}, \"max_temp_c\": {}, \"min_idle_secs\": {}, \"max_retries\": {}, \"min_abba_rounds\": {}, \"min_gain_bps\": {}, \"daily_issue_cap\": {}}},\n",
            self.policy.max_idle_vram_mib,
            self.policy.max_temp_c,
            self.policy.min_idle_secs,
            self.policy.max_retries,
            self.policy.min_abba_rounds,
            self.policy.min_gain_bps,
            self.policy.daily_issue_cap
        ));
        out.push_str(&format!(
            "  \"daily_issues_emitted\": {},\n  \"duplicate_trials_skipped\": {},\n  \"foreground_regressions\": {},\n  \"tasks\": [\n",
            self.daily_issues_emitted, self.duplicate_trials_skipped, self.foreground_regressions
        ));
        for (i, t) in self.tasks.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            out.push_str(&format!(
                "    {{\n      \"task_id\": \"{}\",\n      \"label\": \"{}\",\n      \"role\": \"{}\",\n      \"family\": \"{}\",\n      \"state\": \"{}\",\n      \"epoch\": {},\n      \"attempts\": {},\n      \"lease_expiry_secs\": {},\n      \"promoted\": {},\n      \"published_dedup\": {},\n      \"tuner_score\": {:.6},\n      \"sol_bw_mbps\": {},\n      \"hypothesis\": \"{}\",\n      \"last_note\": \"{}\",\n      \"identity\": {{\"source_commit\": \"{}\", \"contract_rev\": \"{}\", \"model_digest\": \"{}\", \"shape_key\": \"{}\", \"baseline_knob\": \"{}\", \"candidate_knob\": \"{}\", \"sku_key\": \"{}\", \"driver_key\": \"{}\", \"power_profile\": \"{}\", \"fixture_digest\": \"{}\"}},\n      \"discovery_receipt\": {},\n      \"verify_receipt\": {}\n    }}",
                json_escape(&t.task_id),
                json_escape(&t.label),
                t.role.as_str(),
                t.identity.family.as_str(),
                t.core.state.as_str(),
                t.core.epoch,
                t.core.attempts,
                t.core.lease_expiry_secs,
                t.core.promoted,
                t.published_dedup,
                t.tuner_score,
                t.sol_bw_mbps,
                json_escape(&t.hypothesis),
                json_escape(&t.last_note),
                json_escape(&t.identity.source_commit),
                json_escape(&t.identity.contract_rev),
                json_escape(&t.identity.model_digest),
                json_escape(&t.identity.shape_key),
                json_escape(&t.identity.baseline_knob),
                json_escape(&t.identity.candidate_knob),
                json_escape(&t.identity.sku_key),
                json_escape(&t.identity.driver_key),
                json_escape(&t.identity.power_profile),
                json_escape(&t.identity.fixture_digest),
                render_receipt_opt(&t.discovery_receipt),
                render_receipt_opt(&t.verify_receipt),
            ));
        }
        out.push_str("\n  ]\n}\n");
        out
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let schema_version = j_u64(&root, "schema_version")?;
        if schema_version != 1 {
            return Err(format!(
                "unsupported ledger schema_version={schema_version}"
            ));
        }
        let bud_obj = root.get("budget").ok_or("missing budget")?;
        let budget = HiveBudgetLedger {
            used_secs: j_u64(bud_obj, "used_secs")?,
            daily_cap_secs: j_u64(bud_obj, "daily_cap_secs")?,
        };
        let pol_obj = root.get("policy").ok_or("missing policy")?;
        let policy = HivePolicy {
            max_idle_vram_mib: j_u64(pol_obj, "max_idle_vram_mib")?,
            max_temp_c: j_u64(pol_obj, "max_temp_c")?,
            min_idle_secs: j_u64(pol_obj, "min_idle_secs")?,
            max_retries: j_u64(pol_obj, "max_retries")?,
            min_abba_rounds: j_u64(pol_obj, "min_abba_rounds")?,
            min_gain_bps: j_u64(pol_obj, "min_gain_bps")?,
            daily_issue_cap: j_u64(pol_obj, "daily_issue_cap")?,
        };
        let daily_issues_emitted = j_u64(&root, "daily_issues_emitted")?;
        let duplicate_trials_skipped = j_u64(&root, "duplicate_trials_skipped")?;
        let foreground_regressions = j_u64(&root, "foreground_regressions")?;
        let Some(Json::Arr(arr)) = root.get("tasks") else {
            return Err("missing tasks array".into());
        };
        let mut tasks = Vec::with_capacity(arr.len());
        for item in arr {
            let task_id = j_str(item, "task_id")?;
            let label = j_str(item, "label")?;
            let role =
                HiveTaskRole::from_str_strict(&j_str(item, "role")?).ok_or("invalid task role")?;
            let family = HiveScheduleFamily::from_str_strict(&j_str(item, "family")?)
                .ok_or("invalid schedule family")?;
            let state = HiveTaskState::from_str_strict(&j_str(item, "state")?)
                .ok_or("invalid task state")?;
            let id_obj = item.get("identity").ok_or("missing identity")?;
            let identity = HiveTargetIdentity {
                source_commit: j_str(id_obj, "source_commit")?,
                contract_rev: j_str(id_obj, "contract_rev")?,
                model_digest: j_str(id_obj, "model_digest")?,
                shape_key: j_str(id_obj, "shape_key")?,
                family,
                baseline_knob: j_str(id_obj, "baseline_knob")?,
                candidate_knob: j_str(id_obj, "candidate_knob")?,
                sku_key: j_str(id_obj, "sku_key")?,
                driver_key: j_str(id_obj, "driver_key")?,
                power_profile: j_str(id_obj, "power_profile")?,
                fixture_digest: j_str(id_obj, "fixture_digest")?,
            };
            if identity.sha256_id() != task_id {
                return Err(format!(
                    "fail-closed: tampered task_id `{task_id}` != canonical SHA-256 `{}`",
                    identity.sha256_id()
                ));
            }
            let (hi, lo) = identity.digest_u64_pair();
            let core = HiveTaskCore {
                family,
                state,
                epoch: j_u64(item, "epoch")?,
                attempts: j_u64(item, "attempts")?,
                lease_expiry_secs: j_u64(item, "lease_expiry_secs")?,
                promoted: j_bool(item, "promoted")?,
                target_digest_hi: hi,
                target_digest_lo: lo,
            };
            let published_dedup = match item.get("published_dedup") {
                Some(Json::Bool(b)) => *b,
                _ => core.promoted,
            };
            let discovery_receipt = parse_receipt_opt(item.get("discovery_receipt"))?;
            let verify_receipt = parse_receipt_opt(item.get("verify_receipt"))?;
            tasks.push(HiveTaskRecord {
                task_id,
                label,
                role,
                identity,
                hypothesis: j_str(item, "hypothesis")?,
                tuner_score: j_f64(item, "tuner_score")?,
                sol_bw_mbps: j_u64(item, "sol_bw_mbps")?,
                core,
                published_dedup,
                discovery_receipt,
                verify_receipt,
                last_note: j_str(item, "last_note")?,
            });
        }
        Ok(Self {
            schema_version,
            policy,
            budget,
            daily_issues_emitted,
            duplicate_trials_skipped,
            foreground_regressions,
            tasks,
        })
    }

    /// Atomic durable write (`ledger.json.tmp` + `sync_all` + `rename` + `.sha256` sidecar).
    pub fn save_atomic(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("create ledger dir: {e}"))?;
        let body = self.to_json_string();
        let digest = sha256_hex(body.as_bytes());

        let tmp_json = dir.join(format!("{LEDGER_FILE}.tmp.{}", std::process::id()));
        {
            let mut f =
                fs::File::create(&tmp_json).map_err(|e| format!("create temp ledger: {e}"))?;
            f.write_all(body.as_bytes())
                .map_err(|e| format!("write temp ledger: {e}"))?;
            f.sync_all().map_err(|e| format!("sync temp ledger: {e}"))?;
        }
        fs::rename(&tmp_json, dir.join(LEDGER_FILE))
            .map_err(|e| format!("atomic rename ledger: {e}"))?;

        let tmp_sha = dir.join(format!("{LEDGER_SHA_FILE}.tmp.{}", std::process::id()));
        {
            let mut f = fs::File::create(&tmp_sha).map_err(|e| format!("create temp sha: {e}"))?;
            f.write_all(format!("{digest}\n").as_bytes())
                .map_err(|e| format!("write temp sha: {e}"))?;
            f.sync_all().map_err(|e| format!("sync temp sha: {e}"))?;
        }
        fs::rename(&tmp_sha, dir.join(LEDGER_SHA_FILE))
            .map_err(|e| format!("atomic rename sha: {e}"))?;
        Ok(())
    }

    /// Fail-closed load verifying SHA-256 sidecar seal AND canonical per-task SHA-256 digests.
    pub fn load_verified(dir: &Path) -> Result<Self, String> {
        let json_path = dir.join(LEDGER_FILE);
        let sha_path = dir.join(LEDGER_SHA_FILE);
        let body = fs::read_to_string(&json_path).map_err(|e| {
            format!(
                "fail-closed: cannot read ledger `{}`: {e}",
                json_path.display()
            )
        })?;
        let expected_sha = fs::read_to_string(&sha_path)
            .map_err(|e| {
                format!(
                    "fail-closed: missing ledger SHA-256 seal `{}`: {e}",
                    sha_path.display()
                )
            })?
            .trim()
            .to_string();
        let actual_sha = sha256_hex(body.as_bytes());
        if actual_sha != expected_sha {
            return Err(format!(
                "fail-closed: corrupted ledger SHA-256 mismatch (expected {expected_sha}, got {actual_sha})"
            ));
        }
        Self::from_json_str(&body)
    }
}

fn render_receipt_opt(r: &Option<HiveTrialReceipt>) -> String {
    let Some(r) = r else {
        return "null".to_string();
    };
    let rounds_json: Vec<String> = r
        .rounds
        .iter()
        .map(|rd| {
            format!(
                "{{\"a1_ms\": {:.4}, \"b1_ms\": {:.4}, \"b2_ms\": {:.4}, \"a2_ms\": {:.4}}}",
                rd.a1_ms, rd.b1_ms, rd.b2_ms, rd.a2_ms
            )
        })
        .collect();
    format!(
        "{{\"phase\": \"{}\", \"epoch\": {}, \"target_id\": \"{}\", \"exact_0ulp\": {}, \"output_sha256_a\": \"{}\", \"output_sha256_b\": \"{}\", \"dispatch_proof\": \"{}\", \"foreground_ok\": {}, \"foreground_p95_delta_pct\": {:.4}, \"vram_used_mib\": {}, \"gpu_secs\": {}, \"rounds\": [{}], \"mean_speedup_pct\": {:.4}, \"ci95_lo_pct\": {:.4}, \"ci95_hi_pct\": {:.4}, \"wins\": {}, \"gate4_passed\": {}, \"recorded_unix\": {}}}",
        json_escape(&r.phase),
        r.epoch,
        json_escape(&r.target_id),
        r.exact_0ulp,
        json_escape(&r.output_sha256_a),
        json_escape(&r.output_sha256_b),
        json_escape(&r.dispatch_proof),
        r.foreground_ok,
        r.foreground_p95_delta_pct,
        r.vram_used_mib,
        r.gpu_secs,
        rounds_json.join(", "),
        r.mean_speedup_pct,
        r.ci95_lo_pct,
        r.ci95_hi_pct,
        r.wins,
        r.gate4_passed,
        r.recorded_unix,
    )
}

fn parse_receipt_opt(v: Option<&Json>) -> Result<Option<HiveTrialReceipt>, String> {
    match v {
        None | Some(Json::Null) => Ok(None),
        Some(obj) => {
            let Some(Json::Arr(rds)) = obj.get("rounds") else {
                return Err("receipt missing rounds array".into());
            };
            let mut rounds = Vec::with_capacity(rds.len());
            for rd in rds {
                rounds.push(AbbaRound {
                    a1_ms: j_f64(rd, "a1_ms")?,
                    b1_ms: j_f64(rd, "b1_ms")?,
                    b2_ms: j_f64(rd, "b2_ms")?,
                    a2_ms: j_f64(rd, "a2_ms")?,
                });
            }
            Ok(Some(HiveTrialReceipt {
                phase: j_str(obj, "phase")?,
                epoch: j_u64(obj, "epoch")?,
                target_id: j_str(obj, "target_id")?,
                exact_0ulp: j_bool(obj, "exact_0ulp")?,
                output_sha256_a: j_str(obj, "output_sha256_a")?,
                output_sha256_b: j_str(obj, "output_sha256_b")?,
                dispatch_proof: j_str(obj, "dispatch_proof")?,
                foreground_ok: j_bool(obj, "foreground_ok")?,
                foreground_p95_delta_pct: j_f64(obj, "foreground_p95_delta_pct")?,
                vram_used_mib: j_u64(obj, "vram_used_mib")?,
                gpu_secs: j_u64(obj, "gpu_secs")?,
                rounds,
                mean_speedup_pct: j_f64(obj, "mean_speedup_pct")?,
                ci95_lo_pct: j_f64(obj, "ci95_lo_pct")?,
                ci95_hi_pct: j_f64(obj, "ci95_hi_pct")?,
                wins: j_u64(obj, "wins")? as usize,
                gate4_passed: j_bool(obj, "gate4_passed")?,
                recorded_unix: j_u64(obj, "recorded_unix")?,
            }))
        }
    }
}

fn j_str(obj: &Json, k: &str) -> Result<String, String> {
    obj.get(k)
        .and_then(Json::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing string `{k}`"))
}

fn j_u64(obj: &Json, k: &str) -> Result<u64, String> {
    obj.get(k)
        .and_then(Json::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as u64)
        .ok_or_else(|| format!("missing u64 `{k}`"))
}

fn j_f64(obj: &Json, k: &str) -> Result<f64, String> {
    obj.get(k)
        .and_then(Json::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("missing f64 `{k}`"))
}

fn j_bool(obj: &Json, k: &str) -> Result<bool, String> {
    match obj.get(k) {
        Some(Json::Bool(b)) => Ok(*b),
        _ => Err(format!("missing bool `{k}`")),
    }
}

// ---------------------------------------------------------------------------
// Real Bounded Dory2 Probe Subprocess (`leansonic hive probe-dory2`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Dory2ProbeConfig {
    use_gdp_192cta: bool,
    use_gqa3_splitkv: bool,
    use_wy_gdp: bool,
    prefill_chunk: usize,
    use_graph: bool,
    num_loops: usize,
    prompt_len: Option<usize>,
    gen_tokens: Option<usize>,
    is_prefill_only: bool,
}

fn parse_dory2_knob(knob: &str) -> Result<Dory2ProbeConfig, String> {
    let mut cfg = Dory2ProbeConfig {
        use_gdp_192cta: true,
        use_gqa3_splitkv: true,
        use_wy_gdp: true,
        prefill_chunk: 4096,
        use_graph: true,
        num_loops: 4,
        prompt_len: None,
        gen_tokens: None,
        is_prefill_only: false,
    };
    for part in knob.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let Some((k, v)) = part.split_once('=') else {
            return Err(format!("malformed knob segment `{part}`"));
        };
        match k.trim() {
            "gdp_cta" => match v.trim() {
                "96" => cfg.use_gdp_192cta = false,
                "192" => cfg.use_gdp_192cta = true,
                other => return Err(format!("unsupported gdp_cta={other} (must be 96 or 192)")),
            },
            "gqa3_splitkv" => cfg.use_gqa3_splitkv = v.trim() != "0",
            "wy_gdp" => cfg.use_wy_gdp = v.trim() != "0",
            "prefill_chunk" => {
                let c: usize = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("bad prefill_chunk={v}"))?;
                if !(512..=4096).contains(&c) {
                    return Err(format!("out-of-range prefill_chunk={c}"));
                }
                cfg.prefill_chunk = c;
                cfg.is_prefill_only = true;
            }
            "graph" => cfg.use_graph = v.trim() != "0",
            "k" => {
                let loops: usize = v.trim().parse().map_err(|_| format!("bad k={v}"))?;
                if !(1..=4).contains(&loops) {
                    return Err(format!("out-of-range k={loops} (must be 1..=4)"));
                }
                cfg.num_loops = loops;
            }
            "p" => {
                let plen: usize = v.trim().parse().map_err(|_| format!("bad p={v}"))?;
                if !(64..=32768).contains(&plen) {
                    return Err(format!("out-of-range p={plen} (must be 64..=32768)"));
                }
                cfg.prompt_len = Some(plen);
            }
            "gen" => {
                let glen: usize = v.trim().parse().map_err(|_| format!("bad gen={v}"))?;
                if !(1..=1024).contains(&glen) {
                    return Err(format!("out-of-range gen={glen} (must be 1..=1024)"));
                }
                cfg.gen_tokens = Some(glen);
            }
            other => return Err(format!("unknown knob key `{other}`")),
        }
    }
    Ok(cfg)
}

fn run_dory2_arm(
    gpu: &mut Dory2GpuEngine,
    cfg: Dory2ProbeConfig,
    prompt_ids: &[u32],
    gen_tokens: usize,
) -> Result<(f64, String), String> {
    gpu.set_num_loops(cfg.num_loops)?;
    gpu.set_use_cuda_graphs(cfg.use_graph);
    gpu.set_decode_opt_mode(cfg.use_gqa3_splitkv, cfg.use_gdp_192cta);
    gpu.set_prefill_opt_mode(cfg.use_wy_gdp, Some(cfg.prefill_chunk));
    gpu.reset()?;

    let mut out_bytes = Vec::with_capacity((gen_tokens + 4) * 4);
    let elapsed_ms = if cfg.is_prefill_only {
        let t0 = Instant::now();
        let tok = gpu.prefill_tokens(prompt_ids, false)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        out_bytes.extend_from_slice(&tok.to_le_bytes());
        ms
    } else {
        let mut tok = gpu.prefill_tokens(prompt_ids, false)?;
        out_bytes.extend_from_slice(&tok.to_le_bytes());
        // Capture any mode-specific CUDA graph outside the timed decode window so
        // A<->B mode transitions never bias `a1/b1/a2` relative to `b2`.
        for _ in 0..2 {
            tok = gpu.forward_token(tok)?;
            out_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        let t0 = Instant::now();
        for _ in 0..gen_tokens {
            tok = gpu.forward_token(tok)?;
            out_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        t0.elapsed().as_secs_f64() * 1000.0
    };
    Ok((elapsed_ms, sha256_hex(&out_bytes)))
}

fn cmd_probe_dory2(args: &[String]) -> Result<(), String> {
    let mut weights = String::new();
    let mut base_knob = String::new();
    let mut cand_knob = String::new();
    let mut rounds: usize = 6;
    let mut phase = "discovery".to_string();
    let mut prompt_seed: u32 = 1498;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights = args.get(i).cloned().ok_or("missing --weights")?;
            }
            "--base-knob" => {
                i += 1;
                base_knob = args.get(i).cloned().ok_or("missing --base-knob")?;
            }
            "--cand-knob" => {
                i += 1;
                cand_knob = args.get(i).cloned().ok_or("missing --cand-knob")?;
            }
            "--rounds" => {
                i += 1;
                rounds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --rounds")?;
            }
            "--phase" => {
                i += 1;
                phase = args.get(i).cloned().ok_or("missing --phase")?;
            }
            "--seed" => {
                i += 1;
                prompt_seed = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --seed")?;
            }
            other => return Err(format!("unknown probe-dory2 arg `{other}`")),
        }
        i += 1;
    }
    if weights.is_empty() || base_knob.is_empty() || cand_knob.is_empty() {
        return Err("probe-dory2 requires --weights, --base-knob, --cand-knob".into());
    }
    let base_cfg = parse_dory2_knob(&base_knob)?;
    let cand_cfg = parse_dory2_knob(&cand_knob)?;

    let is_prefill = base_cfg.is_prefill_only || cand_cfg.is_prefill_only;
    let prompt_len = base_cfg
        .prompt_len
        .or(cand_cfg.prompt_len)
        .unwrap_or(if is_prefill { 8192 } else { 128 });
    let gen_tokens = base_cfg
        .gen_tokens
        .or(cand_cfg.gen_tokens)
        .unwrap_or(if is_prefill { 1 } else { 256 });
    let max_ctx = (prompt_len + gen_tokens + 256).max(1024);

    let t_start = Instant::now();
    let mut gpu = Dory2GpuEngine::load_from_path(Path::new(&weights), max_ctx)?;

    // Deterministic synthetic fixture (never user prompts/conversations).
    // Held-out verification uses a distinct seed so discovery and verification prompts are disjoint!
    let seed_offset = if phase == "held_out_verify" {
        7919u32
    } else {
        0u32
    };
    let prompt_ids: Vec<u32> = (0..prompt_len)
        .map(|j| 1000 + (((j as u32).wrapping_mul(37) + prompt_seed + seed_offset) % 12000))
        .collect();

    // Warm up both arms once (captures graphs / stabilizes clocks) and verify 0-ULP parity
    let (_, sha_a_warm) = run_dory2_arm(&mut gpu, base_cfg, &prompt_ids, gen_tokens)?;
    let (_, sha_b_warm) = run_dory2_arm(&mut gpu, cand_cfg, &prompt_ids, gen_tokens)?;
    let mut exact_0ulp = sha_a_warm == sha_b_warm;

    let mut abba_rounds = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let (a1_ms, sha_a1) = run_dory2_arm(&mut gpu, base_cfg, &prompt_ids, gen_tokens)?;
        let (b1_ms, sha_b1) = run_dory2_arm(&mut gpu, cand_cfg, &prompt_ids, gen_tokens)?;
        let (b2_ms, sha_b2) = run_dory2_arm(&mut gpu, cand_cfg, &prompt_ids, gen_tokens)?;
        let (a2_ms, sha_a2) = run_dory2_arm(&mut gpu, base_cfg, &prompt_ids, gen_tokens)?;
        if sha_a1 != sha_a_warm
            || sha_b1 != sha_a_warm
            || sha_b2 != sha_a_warm
            || sha_a2 != sha_a_warm
        {
            exact_0ulp = false;
        }
        abba_rounds.push(AbbaRound {
            a1_ms,
            b1_ms,
            b2_ms,
            a2_ms,
        });
    }

    let gpu_secs = t_start.elapsed().as_secs().max(1);
    let dispatch_proof = format!(
        "dory2_probe:base(cta192={},splitkv={},wy={},chunk={},graph={},k={})->cand(cta192={},splitkv={},wy={},chunk={},graph={},k={}),p={},gen={},seed={}",
        base_cfg.use_gdp_192cta,
        base_cfg.use_gqa3_splitkv,
        base_cfg.use_wy_gdp,
        base_cfg.prefill_chunk,
        base_cfg.use_graph,
        base_cfg.num_loops,
        cand_cfg.use_gdp_192cta,
        cand_cfg.use_gqa3_splitkv,
        cand_cfg.use_wy_gdp,
        cand_cfg.prefill_chunk,
        cand_cfg.use_graph,
        cand_cfg.num_loops,
        prompt_len,
        gen_tokens,
        prompt_seed + seed_offset
    );

    let rounds_json: Vec<String> = abba_rounds
        .iter()
        .map(|r| {
            format!(
                "{{\"a1_ms\": {:.4}, \"b1_ms\": {:.4}, \"b2_ms\": {:.4}, \"a2_ms\": {:.4}}}",
                r.a1_ms, r.b1_ms, r.b2_ms, r.a2_ms
            )
        })
        .collect();
    println!(
        "HIVE_PROBE_JSON={{\"exact_0ulp\": {}, \"output_sha256_a\": \"{}\", \"output_sha256_b\": \"{}\", \"dispatch_proof\": \"{}\", \"gpu_secs\": {}, \"rounds\": [{}]}}",
        exact_0ulp,
        sha_a_warm,
        sha_b_warm,
        json_escape(&dispatch_proof),
        gpu_secs,
        rounds_json.join(", ")
    );
    Ok(())
}

pub(crate) struct ProbeSubprocessSpec<'a> {
    pub gpu_idx: usize,
    pub ledger_dir: &'a Path,
    pub weights: &'a str,
    pub base_knob: &'a str,
    pub cand_knob: &'a str,
    pub rounds: usize,
    pub phase: &'a str,
    pub timeout_secs: u64,
}

/// Spawn fresh bounded child subprocess `leansonic hive probe-dory2` pinned to `gpu_idx`,
/// enforcing `timeout_secs` and killing ONLY our own child PID on timeout or STOP sentinel.
pub(crate) fn run_bounded_probe_subprocess(
    spec: &ProbeSubprocessSpec<'_>,
) -> Result<HiveTrialReceipt, String> {
    let exe = env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut child = Command::new(&exe)
        .args([
            "hive",
            "probe-dory2",
            "--weights",
            spec.weights,
            "--base-knob",
            spec.base_knob,
            "--cand-knob",
            spec.cand_knob,
            "--rounds",
            &spec.rounds.to_string(),
            "--phase",
            spec.phase,
        ])
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .env("CUDA_VISIBLE_DEVICES", spec.gpu_idx.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn probe child: {e}"))?;

    let ledger_dir = spec.ledger_dir;
    let timeout_secs = spec.timeout_secs;

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(10));
    loop {
        if ledger_dir.join(STOP_SENTINEL_FILE).exists() {
            let _ = child.kill();
            let _ = child.wait();
            return Err("interrupted: STOP sentinel detected; bounded child terminated".into());
        }
        match child.try_wait().map_err(|e| format!("try_wait: {e}"))? {
            Some(_) => break,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "interrupted: trial exceeded timeout ({timeout_secs}s); bounded child terminated"
                    ));
                }
                thread::sleep(Duration::from_millis(200));
            }
        }
    }

    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait_with_output: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!(
            "probe child failed (status={}): {}",
            out.status,
            stderr.lines().rev().take(5).collect::<Vec<_>>().join(" | ")
        ));
    }
    let payload_line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("HIVE_PROBE_JSON="))
        .ok_or_else(|| "probe child produced no HIVE_PROBE_JSON line".to_string())?;
    let obj = parse_json(payload_line)?;
    let Some(Json::Arr(rds)) = obj.get("rounds") else {
        return Err("probe JSON missing rounds".into());
    };
    let mut abba_rounds = Vec::with_capacity(rds.len());
    for rd in rds {
        abba_rounds.push(AbbaRound {
            a1_ms: j_f64(rd, "a1_ms")?,
            b1_ms: j_f64(rd, "b1_ms")?,
            b2_ms: j_f64(rd, "b2_ms")?,
            a2_ms: j_f64(rd, "a2_ms")?,
        });
    }
    Ok(HiveTrialReceipt {
        phase: spec.phase.to_string(),
        epoch: 0,
        target_id: String::new(),
        exact_0ulp: j_bool(&obj, "exact_0ulp")?,
        output_sha256_a: j_str(&obj, "output_sha256_a")?,
        output_sha256_b: j_str(&obj, "output_sha256_b")?,
        dispatch_proof: j_str(&obj, "dispatch_proof")?,
        foreground_ok: true,
        foreground_p95_delta_pct: 0.0,
        vram_used_mib: 0,
        gpu_secs: j_u64(&obj, "gpu_secs")?,
        rounds: abba_rounds,
        mean_speedup_pct: 0.0,
        ci95_lo_pct: 0.0,
        ci95_hi_pct: 0.0,
        wins: 0,
        gate4_passed: false,
        recorded_unix: now_unix_secs(),
    })
}

// ---------------------------------------------------------------------------
// Privacy-Clean Issue-Ready Receipt & Bilingual EN/JA Issue Draft Generator
// ---------------------------------------------------------------------------

pub fn render_issue_draft_markdown(task: &HiveTaskRecord) -> Result<String, String> {
    let Some(ver) = &task.verify_receipt else {
        return Err("cannot render Issue draft without independent held-out verify_receipt".into());
    };
    let disc = task.discovery_receipt.as_ref();
    let role_badge = match task.role {
        HiveTaskRole::NovelCandidate => "Novel Schedule Candidate",
        HiveTaskRole::PositiveControl => "Historical Positive Control (excluded from novel KPI)",
        HiveTaskRole::NoiseControl => "Noise Control (not promotable)",
    };
    Ok(format!(
        "# [Private Hive][{family}] {label} on `{sku}` (`{gain:+.2}%`, 95% CI `[{lo:+.2}%, {hi:+.2}%]`)\n\n\
        > **Phase 1 Dry-Run Issue Draft (`#1498`)** — Generated locally from verified Private Hive ledger.\n\
        > No GPU UUID, hostname, local home path, model weights, or user prompts are included.\n\n\
        ## Summary / 概要\n\
        - **Role / 種別**: `{role_badge}`\n\
        - **Canonical Target ID (SHA-256)**: `{task_id}`\n\
        - **Compare Commit**: `{commit}` (`contract_rev={contract}`)\n\
        - **Target GPU SKU**: `{sku}` (`driver={driver}`, `power={power}`)\n\
        - **Shape / Workload**: `{shape}`\n\
        - **Baseline Knob (`A`)**: `{base}`\n\
        - **Candidate Knob (`B`)**: `{cand}`\n\
        - **Hypothesis / 仮説**: {hyp}\n\n\
        ## Independent Held-Out Verification Evidence / 独立検証証跡\n\
        - **0-ULP Exact Parity**: `{ulp}` (`sha256_a={sha_a}`, `sha256_b={sha_b}`)\n\
        - **Dispatch Proof**: `{dispatch}`\n\
        - **Gate 4 ABBA (`N = {n}` rounds, held-out fresh session)**: mean **`{gain:+.3}%`**, 95% CI **`[{lo:+.3}%, {hi:+.3}%]`**, wins **`{wins}/{n}`**, Gate 4 **`{g4}`**\n\
        - **Discovery Pre-Screen**: {disc_line}\n\
        - **Foreground Non-Regression**: `foreground_ok={fg}` (`p95 delta={fg_delta:+.3}%`)\n\
        - **Budget / Resource**: `gpu_secs={gsecs}s`, `vram_used_mib={vram} MiB`\n\n\
        ## Limitations & Gate Policy / 制限事項\n\
        - Result is bound strictly to canonical target `{task_id}` (`{sku}`). Other SKUs require independent re-measurement and `0-ULP` validation.\n\
        - Promotion enters standard LeanSonic `Issue -> focused branch -> PR -> Gates 0-5 -> merge` workflow with zero gate bypass.\n",
        family = task.identity.family.as_str(),
        label = task.label,
        sku = task.identity.sku_key,
        gain = ver.mean_speedup_pct,
        lo = ver.ci95_lo_pct,
        hi = ver.ci95_hi_pct,
        role_badge = role_badge,
        task_id = task.task_id,
        commit = task.identity.source_commit,
        contract = task.identity.contract_rev,
        driver = task.identity.driver_key,
        power = task.identity.power_profile,
        shape = task.identity.shape_key,
        base = task.identity.baseline_knob,
        cand = task.identity.candidate_knob,
        hyp = task.hypothesis,
        ulp = ver.exact_0ulp,
        sha_a = &ver.output_sha256_a[..16.min(ver.output_sha256_a.len())],
        sha_b = &ver.output_sha256_b[..16.min(ver.output_sha256_b.len())],
        dispatch = ver.dispatch_proof,
        n = ver.rounds.len(),
        wins = ver.wins,
        g4 = if ver.gate4_passed { "PASS" } else { "FAIL" },
        disc_line = disc
            .map(|d| format!(
                "`{:+.3}%` (`{}/{}` wins, `N={}`)",
                d.mean_speedup_pct,
                d.wins,
                d.rounds.len(),
                d.rounds.len()
            ))
            .unwrap_or_else(|| "none".into()),
        fg = ver.foreground_ok,
        fg_delta = ver.foreground_p95_delta_pct,
        gsecs = ver.gpu_secs,
        vram = ver.vram_used_mib,
    ))
}

// ---------------------------------------------------------------------------
// CLI Subcommand Router: `leansonic hive <plan|status|run|verify|draft|stop|probe-dory2>`
// ---------------------------------------------------------------------------

pub(crate) fn parse_allow_gpus(s: &str) -> Result<Vec<usize>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|p| {
            p.trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid --allow-gpus index `{p}`"))
        })
        .collect()
}

fn current_git_commit_or_unknown() -> String {
    env::var("LEANSONIC_COMMIT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            Command::new("git")
                .args(["rev-parse", "--short=12", "HEAD"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".into())
        })
}

fn model_digest_for_path(weights: &str) -> String {
    let p = Path::new(weights);
    if let Ok(meta) = fs::metadata(p) {
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("model");
        sha256_hex(format!("file={fname}|len={}", meta.len()).as_bytes())
    } else {
        sha256_hex(format!("symbolic={weights}").as_bytes())
    }
}

fn cmd_plan(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut allow_gpus: Vec<usize> = Vec::new();
    let mut sku_override: Option<String> = None;
    let mut weights = "dory2.0-4b-q8_k_xl".to_string();
    let mut daily_budget_min: u64 = 30;
    let mut dry_run = false;
    let mut phase2 = false;
    let mut extended = false;
    let mut wave2 = false;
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
            "--sku" => {
                i += 1;
                sku_override = Some(args.get(i).cloned().ok_or("missing --sku")?);
            }
            "--weights" => {
                i += 1;
                weights = args.get(i).cloned().ok_or("missing --weights")?;
            }
            "--daily-budget-min" => {
                i += 1;
                daily_budget_min = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --daily-budget-min")?;
            }
            "--dry-run" => dry_run = true,
            "--phase2" => phase2 = true,
            "--extended" => extended = true,
            "--wave2" => wave2 = true,
            other => return Err(format!("unknown hive plan arg `{other}`")),
        }
        i += 1;
    }

    let (sku_profile, sku_key, driver_key, power_profile) = if let Some(ov) = sku_override {
        let prof = sku_profile_from_name(&ov)
            .ok_or_else(|| format!("fail-closed: unsupported --sku `{ov}`"))?;
        let key = sku_key_from_name(&ov).unwrap().to_string();
        (
            prof,
            key,
            "dry-run-driver".to_string(),
            "default".to_string(),
        )
    } else {
        let snaps = query_live_gpu_snapshots()?;
        let chosen = snaps.iter().find(|g| allow_gpus.contains(&g.index)).ok_or(
            "fail-closed: no allowlisted GPU found (pass --allow-gpus <idx> or --sku <sku>)",
        )?;
        let prof = chosen
            .sku_profile()
            .ok_or_else(|| format!("fail-closed: unknown GPU SKU `{}`", chosen.name))?;
        let key = chosen.sku_key().unwrap().to_string();
        (
            prof,
            key,
            chosen.driver.clone(),
            format!("{}W", chosen.power_limit_w),
        )
    };

    let planned = if wave2 {
        plan_dory2_wave2_candidates(&sku_profile)?
    } else if extended {
        plan_dory2_phase2_extended_candidates(&sku_profile)?
    } else if phase2 {
        plan_dory2_phase2_candidates(&sku_profile)?
    } else {
        plan_dory2_phase1_candidates(&sku_profile)?
    };
    let commit = current_git_commit_or_unknown();
    let model_digest = model_digest_for_path(&weights);
    let fixture_digest = sha256_hex(b"leansonic_hive_dory2_synth_v1_seed1498");

    let mut ledger = if ledger_dir.join(LEDGER_FILE).exists() {
        HiveLedger::load_verified(&ledger_dir)?
    } else {
        HiveLedger::new(daily_budget_min.saturating_mul(60), HivePolicy::default())
    };

    let mut inserted = 0usize;
    println!(
        "[hive plan] SKU=`{sku_key}` budget={}s dry_run={dry_run} candidates={}",
        ledger.budget.daily_cap_secs,
        planned.len()
    );
    for c in planned {
        let identity = HiveTargetIdentity {
            source_commit: commit.clone(),
            contract_rev: CONTRACT_REV_1498.to_string(),
            model_digest: model_digest.clone(),
            shape_key: c.shape_key.clone(),
            family: c.family,
            baseline_knob: c.baseline_knob.clone(),
            candidate_knob: c.candidate_knob.clone(),
            sku_key: sku_key.clone(),
            driver_key: driver_key.clone(),
            power_profile: power_profile.clone(),
            fixture_digest: fixture_digest.clone(),
        };
        let task_id = identity.sha256_id();
        let (hi, lo) = identity.digest_u64_pair();
        println!(
            "  - {} [role={}, family={}, score={:.3}, id={}]",
            c.label,
            c.role.as_str(),
            c.family.as_str(),
            c.tuner_score,
            &task_id[..16]
        );
        let rec = HiveTaskRecord {
            task_id,
            label: c.label,
            role: c.role,
            identity,
            hypothesis: c.hypothesis,
            tuner_score: c.tuner_score,
            sol_bw_mbps: c.sol_bw_mbps,
            core: HiveTaskCore::new(c.family, hi, lo),
            published_dedup: false,
            discovery_receipt: None,
            verify_receipt: None,
            last_note: "planned via leansonic-tuner SM120 cliff pruner".into(),
        };
        if !dry_run && ledger.insert_task_dedup(rec) {
            inserted += 1;
        }
    }
    if !dry_run {
        ledger.save_atomic(&ledger_dir)?;
        println!(
            "[hive plan] persisted ledger at `{}` (inserted={inserted}, total={}, dup_skipped={})",
            ledger_dir.display(),
            ledger.tasks.len(),
            ledger.duplicate_trials_skipped
        );
    }
    Ok(())
}

fn cmd_status(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut allow_gpus: Vec<usize> = Vec::new();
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
            other => return Err(format!("unknown hive status arg `{other}`")),
        }
        i += 1;
    }

    let ledger = HiveLedger::load_verified(&ledger_dir)?;
    let stop_active = ledger_dir.join(STOP_SENTINEL_FILE).exists();
    let mut novel_validated = 0usize;
    let mut pos_ctrl_validated = 0usize;
    let mut rejected = 0usize;
    let mut queued = 0usize;
    for t in &ledger.tasks {
        match t.core.state {
            HiveTaskState::Validated => match t.role {
                HiveTaskRole::NovelCandidate => novel_validated += 1,
                HiveTaskRole::PositiveControl => pos_ctrl_validated += 1,
                HiveTaskRole::NoiseControl => {}
            },
            HiveTaskState::Rejected => rejected += 1,
            HiveTaskState::Queued | HiveTaskState::Interrupted => queued += 1,
            _ => {}
        }
    }
    let gpu_hours = (ledger.budget.used_secs as f64) / 3600.0;
    let winners_per_gpu_hr = if gpu_hours > 0.0 {
        (novel_validated as f64) / gpu_hours
    } else {
        0.0
    };
    println!(
        "[hive status] ledger=`{}` stop_sentinel={stop_active} budget={}/{}s tasks={} (queued={}, novel_validated={}, pos_ctrl_validated={}, rejected={})",
        ledger_dir.display(),
        ledger.budget.used_secs,
        ledger.budget.daily_cap_secs,
        ledger.tasks.len(),
        queued,
        novel_validated,
        pos_ctrl_validated,
        rejected
    );
    println!(
        "[hive kpi] novel_winners_per_gpu_hr={winners_per_gpu_hr:.3} dup_skipped={} fg_regressions={} daily_drafts={}/{}",
        ledger.duplicate_trials_skipped,
        ledger.foreground_regressions,
        ledger.daily_issues_emitted,
        ledger.policy.daily_issue_cap
    );
    for t in &ledger.tasks {
        println!(
            "  * {} [role={}, state={}, epoch={}, promoted={}, id={}] {}",
            t.label,
            t.role.as_str(),
            t.core.state.as_str(),
            t.core.epoch,
            t.core.promoted,
            &t.task_id[..12],
            t.last_note
        );
    }
    if !allow_gpus.is_empty() {
        match query_live_gpu_snapshots() {
            Ok(snaps) => {
                for g in snaps {
                    let allowed = allow_gpus.contains(&g.index);
                    let tel = g.to_idle_telemetry(allowed, 6000, ledger.policy.min_idle_secs);
                    println!(
                        "  [gpu {}] `{}` allowlisted={allowed} foreign_procs={} vram={}/{} MiB temp={}C idle_admit={}",
                        g.index,
                        g.name,
                        g.foreign_procs,
                        g.used_vram_mib,
                        g.total_vram_mib,
                        g.temp_c,
                        tel.admits(ledger.policy)
                    );
                }
            }
            Err(e) => println!("  [gpu telemetry] {e} (fail-closed)"),
        }
    }
    Ok(())
}

fn cmd_run_or_verify(args: &[String], verify_mode: bool) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut allow_gpus: Vec<usize> = Vec::new();
    let mut weights = String::new();
    let mut max_trials: usize = 3;
    let mut abba_rounds: usize = 6;
    let mut trial_timeout_secs: u64 = 300;
    let mut trial_budget_secs: u64 = 60;
    let mut idle_secs_override: Option<u64> = None;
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
            "--max-trials" => {
                i += 1;
                max_trials = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --max-trials")?;
            }
            "--abba-rounds" => {
                i += 1;
                abba_rounds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad --abba-rounds")?;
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
            other => return Err(format!("unknown hive arg `{other}`")),
        }
        i += 1;
    }

    if ledger_dir.join(STOP_SENTINEL_FILE).exists() {
        return Err("hive STOP sentinel is present; remove it to resume opportunistic runs".into());
    }
    if allow_gpus.is_empty() {
        return Err("fail-closed: --allow-gpus <idx> is mandatory (opt-in GPUs only)".into());
    }
    if !dry_run && weights.is_empty() {
        return Err("fail-closed: --weights <path> is required unless --dry-run is set".into());
    }

    let mut ledger = HiveLedger::load_verified(&ledger_dir)?;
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
        .ok_or_else(|| {
            let diag: Vec<String> = snaps
                .iter()
                .filter(|g| allow_gpus.contains(&g.index))
                .map(|g| {
                    format!(
                        "GPU{}(temp={}C/{}C, vram={}MiB/{}MiB, foreign_procs={})",
                        g.index,
                        g.temp_c,
                        ledger.policy.max_temp_c,
                        g.used_vram_mib,
                        ledger.policy.max_idle_vram_mib,
                        g.foreign_procs
                    )
                })
                .collect();
            format!(
                "fail-closed: no allowlisted GPU passed idle/thermal/VRAM/foreign-process checks [{}]",
                diag.join("; ")
            )
        })?;
    let chosen_sku_key = chosen
        .sku_key()
        .ok_or_else(|| format!("fail-closed: unsupported GPU SKU `{}`", chosen.name))?;
    let idle_tel = chosen.to_idle_telemetry(true, 6000, observed_idle);

    if dry_run {
        println!(
            "[hive {} dry-run] would acquire unified non-blocking flock on GPU {} (`{}` / `{chosen_sku_key}`), budget remaining={}s",
            if verify_mode { "verify" } else { "run" },
            chosen.index,
            chosen.name,
            ledger.budget.remaining_secs()
        );
        return Ok(());
    }

    #[cfg(unix)]
    let _gpu_guard =
        bench_matrix::lock::acquire_unified(&host, chosen.index, &chosen.pci_bus_id, true)
            .map_err(|e| format!("fail-closed: GPU {} busy/contended ({e})", chosen.index))?;

    let min_gain_pct = (ledger.policy.min_gain_bps as f64) / 100.0;
    let max_reg_pct = (HIVE_DEFAULT_MAX_REGRESSION_BPS_1498_SSOT as f64) / 100.0;
    let mut ran = 0usize;

    for idx in 0..ledger.tasks.len() {
        if ran >= max_trials {
            break;
        }
        if ledger.tasks[idx].identity.sku_key != chosen_sku_key {
            continue;
        }
        let target_id = ledger.tasks[idx].task_id.clone();
        let base_knob = ledger.tasks[idx].identity.baseline_knob.clone();
        let cand_knob = ledger.tasks[idx].identity.candidate_knob.clone();
        let label = ledger.tasks[idx].label.clone();

        if !verify_mode {
            if !matches!(
                ledger.tasks[idx].core.state,
                HiveTaskState::Queued | HiveTaskState::Interrupted | HiveTaskState::Leased
            ) {
                continue;
            }
            let now = now_unix_secs();
            let epoch = match ledger.tasks[idx].core.try_lease(
                now,
                trial_timeout_secs + 60,
                trial_budget_secs,
                idle_tel,
                &mut ledger.budget,
                ledger.policy,
            ) {
                Ok(ep) => ep,
                Err(HiveError::ActiveLeaseConflict | HiveError::RetriesExhausted) => continue,
                Err(e) => return Err(format!("lease rejected ({e:?})")),
            };
            ledger.save_atomic(&ledger_dir)?;

            println!(
                "[hive run] GPU {} discovery `{label}` (epoch={epoch}, N={abba_rounds})...",
                chosen.index
            );
            match run_bounded_probe_subprocess(&ProbeSubprocessSpec {
                gpu_idx: chosen.index,
                ledger_dir: &ledger_dir,
                weights: &weights,
                base_knob: &base_knob,
                cand_knob: &cand_knob,
                rounds: abba_rounds,
                phase: "discovery",
                timeout_secs: trial_timeout_secs,
            }) {
                Ok(mut rec) => {
                    let stats = evaluate_abba_rounds_local(&rec.rounds, max_reg_pct, min_gain_pct)?;
                    rec.epoch = epoch;
                    rec.target_id = target_id;
                    rec.mean_speedup_pct = stats.mean_speedup_pct;
                    rec.ci95_lo_pct = stats.ci95_lo_pct;
                    rec.ci95_hi_pct = stats.ci95_hi_pct;
                    rec.wins = stats.wins;
                    rec.gate4_passed = stats.passed;
                    rec.vram_used_mib = chosen.used_vram_mib;
                    let promising = rec.exact_0ulp && stats.passed;
                    let new_st = ledger.tasks[idx]
                        .core
                        .record_discovery(epoch, promising)
                        .map_err(|e| format!("{e:?}"))?;
                    if new_st == HiveTaskState::Discovered {
                        ledger.tasks[idx]
                            .core
                            .queue_verification(epoch)
                            .map_err(|e| format!("{e:?}"))?;
                    }
                    ledger.tasks[idx].last_note = format!(
                        "discovery: {:+.2}% CI=[{:+.2}%,{:+.2}%] wins={}/{} 0ulp={} -> {}",
                        stats.mean_speedup_pct,
                        stats.ci95_lo_pct,
                        stats.ci95_hi_pct,
                        stats.wins,
                        stats.rounds,
                        rec.exact_0ulp,
                        ledger.tasks[idx].core.state.as_str()
                    );
                    ledger.tasks[idx].discovery_receipt = Some(rec);
                    ledger.save_atomic(&ledger_dir)?;
                    println!("  -> {}", ledger.tasks[idx].last_note);
                }
                Err(err_msg) => {
                    let _ = ledger.tasks[idx].core.record_interrupt(epoch);
                    ledger.tasks[idx].last_note = err_msg.clone();
                    ledger.save_atomic(&ledger_dir)?;
                    return Err(err_msg);
                }
            }
            ran += 1;
        } else {
            if ledger.tasks[idx].core.state != HiveTaskState::VerificationQueued {
                continue;
            }
            let epoch = ledger.tasks[idx].core.epoch;
            ledger
                .budget
                .try_charge(trial_budget_secs)
                .map_err(|e| format!("budget rejected ({e:?})"))?;
            ledger.save_atomic(&ledger_dir)?;

            println!("[hive verify] GPU {} independent held-out verify `{label}` (epoch={epoch}, N={abba_rounds})...", chosen.index);
            let mut rec = run_bounded_probe_subprocess(&ProbeSubprocessSpec {
                gpu_idx: chosen.index,
                ledger_dir: &ledger_dir,
                weights: &weights,
                base_knob: &base_knob,
                cand_knob: &cand_knob,
                rounds: abba_rounds,
                phase: "held_out_verify",
                timeout_secs: trial_timeout_secs,
            })?;
            let stats = evaluate_abba_rounds_local(&rec.rounds, max_reg_pct, min_gain_pct)?;
            rec.epoch = epoch;
            rec.target_id = target_id.clone();
            rec.mean_speedup_pct = stats.mean_speedup_pct;
            rec.ci95_lo_pct = stats.ci95_lo_pct;
            rec.ci95_hi_pct = stats.ci95_hi_pct;
            rec.wins = stats.wins;
            rec.gate4_passed = stats.passed;
            rec.vram_used_mib = chosen.used_vram_mib;

            let ev = HiveVerificationEvidence {
                exact_0ulp: rec.exact_0ulp,
                held_out: true,
                foreground_ok: rec.foreground_ok,
                target_digest_match: rec.target_id == ledger.tasks[idx].task_id,
                abba_rounds: rec.rounds.len() as u64,
                abba_mean_gain_bps: (stats.mean_speedup_pct * 100.0).round() as i64,
                abba_ci_lo_bps: (stats.ci95_lo_pct * 100.0).round() as i64,
                abba_ci_hi_bps: (stats.ci95_hi_pct * 100.0).round() as i64,
            };
            let new_st = ledger.tasks[idx]
                .core
                .record_verification(epoch, ev, ledger.policy)
                .map_err(|e| format!("verification transition failed: {e:?}"))?;
            ledger.tasks[idx].last_note = format!(
                "held-out verify: {:+.2}% CI=[{:+.2}%,{:+.2}%] wins={}/{} 0ulp={} -> {}",
                stats.mean_speedup_pct,
                stats.ci95_lo_pct,
                stats.ci95_hi_pct,
                stats.wins,
                stats.rounds,
                rec.exact_0ulp,
                new_st.as_str()
            );
            ledger.tasks[idx].verify_receipt = Some(rec);
            ledger.save_atomic(&ledger_dir)?;
            println!("  -> {}", ledger.tasks[idx].last_note);
            ran += 1;
        }
    }
    println!(
        "[hive {}] completed {ran} bounded trial(s); budget used={}/{}s",
        if verify_mode { "verify" } else { "run" },
        ledger.budget.used_secs,
        ledger.budget.daily_cap_secs
    );
    Ok(())
}

fn cmd_draft(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut out_dir = PathBuf::from("./hive-drafts");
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
            other => return Err(format!("unknown hive draft arg `{other}`")),
        }
        i += 1;
    }

    let mut ledger = HiveLedger::load_verified(&ledger_dir)?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("create out-dir: {e}"))?;
    let mut emitted = 0usize;

    for idx in 0..ledger.tasks.len() {
        if ledger.tasks[idx].core.state != HiveTaskState::Validated
            || ledger.tasks[idx].core.promoted
            || ledger.tasks[idx].published_dedup
        {
            continue;
        }
        let Some(ver) = ledger.tasks[idx].verify_receipt.clone() else {
            continue;
        };
        let (hi, lo) = ledger.tasks[idx].identity.digest_u64_pair();
        let ev = HiveVerificationEvidence {
            exact_0ulp: ver.exact_0ulp,
            held_out: ver.phase == "held_out_verify",
            foreground_ok: ver.foreground_ok,
            target_digest_match: ver.target_id == ledger.tasks[idx].task_id,
            abba_rounds: ver.rounds.len() as u64,
            abba_mean_gain_bps: (ver.mean_speedup_pct * 100.0).round() as i64,
            abba_ci_lo_bps: (ver.ci95_lo_pct * 100.0).round() as i64,
            abba_ci_hi_bps: (ver.ci95_hi_pct * 100.0).round() as i64,
        };
        let epoch = ledger.tasks[idx].core.epoch;
        match ledger.tasks[idx].core.try_promote_once(
            epoch,
            hi,
            lo,
            ev,
            ledger.daily_issues_emitted,
            ledger.policy,
        ) {
            Ok(()) => {
                let md = render_issue_draft_markdown(&ledger.tasks[idx])?;
                let short_id = &ledger.tasks[idx].task_id[..16];
                let md_path = out_dir.join(format!("issue_draft_{short_id}.md"));
                let json_path = out_dir.join(format!("abba_receipt_{short_id}.json"));
                fs::write(&md_path, md).map_err(|e| format!("write draft md: {e}"))?;
                let abba_json = format!(
                    "{{\"target_id\": \"{}\", \"sku_key\": \"{}\", \"rounds\": [{}]}}\n",
                    ledger.tasks[idx].task_id,
                    ledger.tasks[idx].identity.sku_key,
                    ver.rounds
                        .iter()
                        .map(|r| format!(
                            "{{\"a1_ms\": {:.4}, \"b1_ms\": {:.4}, \"b2_ms\": {:.4}, \"a2_ms\": {:.4}}}",
                            r.a1_ms, r.b1_ms, r.b2_ms, r.a2_ms
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                fs::write(&json_path, abba_json).map_err(|e| format!("write receipt json: {e}"))?;
                ledger.daily_issues_emitted += 1;
                emitted += 1;
                println!(
                    "[hive draft] emitted dry-run Issue draft `{}` + Gate 4 receipt `{}`",
                    md_path.display(),
                    json_path.display()
                );
            }
            Err(HiveError::DailyIssueCapReached) => {
                println!(
                    "[hive draft] daily issue cap reached ({}); stopping",
                    ledger.policy.daily_issue_cap
                );
                break;
            }
            Err(e) => {
                println!("[hive draft] skipped `{}` ({e:?})", ledger.tasks[idx].label);
            }
        }
    }
    ledger.save_atomic(&ledger_dir)?;
    println!("[hive draft] emitted {emitted} deduplicated dry-run draft(s)");
    Ok(())
}

fn cmd_stop(args: &[String]) -> Result<(), String> {
    let mut ledger_dir = PathBuf::from("./hive-ledger");
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--ledger" {
            i += 1;
            ledger_dir = PathBuf::from(args.get(i).ok_or("missing --ledger")?);
        }
        i += 1;
    }
    fs::create_dir_all(&ledger_dir).map_err(|e| format!("create ledger dir: {e}"))?;
    fs::write(
        ledger_dir.join(STOP_SENTINEL_FILE),
        format!("stopped_unix={}\n", now_unix_secs()),
    )
    .map_err(|e| format!("write STOP sentinel: {e}"))?;
    println!(
        "[hive stop] wrote STOP sentinel at `{}`",
        ledger_dir.join(STOP_SENTINEL_FILE).display()
    );
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("plan") => cmd_plan(&args[1..]),
        Some("status") => cmd_status(&args[1..]),
        Some("run") => cmd_run_or_verify(&args[1..], false),
        Some("verify") => cmd_run_or_verify(&args[1..], true),
        Some("draft") => cmd_draft(&args[1..]),
        Some("stop") => cmd_stop(&args[1..]),
        Some("probe-dory2") => cmd_probe_dory2(&args[1..]),
        Some("serve-coord") => crate::hive_phase2::cmd_serve_coord(&args[1..]),
        Some("worker") => crate::hive_phase2::cmd_worker(&args[1..]),
        Some("sync") => crate::hive_phase2::cmd_sync(&args[1..]),
        Some("watch") => crate::hive_phase2::cmd_watch(&args[1..]),
        Some("systemd-unit") => crate::hive_phase2::cmd_systemd_unit(&args[1..]),
        Some("publish") => crate::hive_phase2::cmd_publish(&args[1..]),
        _ => {
            println!("Usage: leansonic hive <plan|status|run|verify|draft|stop|serve-coord|worker|sync|watch|systemd-unit|publish> [OPTIONS]");
            println!("  plan         --ledger <dir> [--allow-gpus 0,1 | --sku pro5000] [--weights <path>] [--phase2|--extended|--wave2] [--daily-budget-min N] [--dry-run]");
            println!("  status       --ledger <dir> [--allow-gpus 0,1]");
            println!("  run          --ledger <dir> --allow-gpus <idx> --weights <path> [--abba-rounds 6] [--max-trials 3] [--dry-run]");
            println!("  verify       --ledger <dir> --allow-gpus <idx> --weights <path> [--abba-rounds 6] [--dry-run]");
            println!("  draft        --ledger <dir> [--out-dir <dir>]");
            println!("  stop         --ledger <dir>");
            println!("  serve-coord  --ledger <dir> [--bind 127.0.0.1:18498] [--token-env LEANSONIC_HIVE_TOKEN] [--lease-ttl-secs 360]");
            println!("  worker       --coord <http://host:port> --token-env <VAR> --allow-gpus <idx> --weights <path> [--fallback-ledger <dir>]");
            println!("  sync         --coord <http://host:port> --token-env <VAR> --ledger <dir>");
            println!("  watch        --ledger <dir> --allow-gpus <idx> --weights <path> [--coord <url>] [--idle-trigger-secs 900|--auto-15m] [--auto-replan wave2] [--forever] [--fg-probe-url <url>]");
            println!("  systemd-unit --ledger <dir> --allow-gpus <idx> --weights <path> [--coord <url>] [--idle-trigger-secs 900] [--out <path>]");
            println!("  publish      --ledger <dir> --out-dir <dir> [--repo owner/name] [--execute] [--mock-gh-dir <dir>]");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rounds_win() -> Vec<AbbaRound> {
        vec![
            AbbaRound {
                a1_ms: 100.0,
                b1_ms: 96.0,
                b2_ms: 96.2,
                a2_ms: 100.1,
            },
            AbbaRound {
                a1_ms: 100.2,
                b1_ms: 96.1,
                b2_ms: 96.0,
                a2_ms: 100.0,
            },
            AbbaRound {
                a1_ms: 99.9,
                b1_ms: 95.9,
                b2_ms: 96.1,
                a2_ms: 100.2,
            },
            AbbaRound {
                a1_ms: 100.1,
                b1_ms: 96.2,
                b2_ms: 96.0,
                a2_ms: 99.8,
            },
            AbbaRound {
                a1_ms: 100.0,
                b1_ms: 96.0,
                b2_ms: 95.8,
                a2_ms: 100.1,
            },
            AbbaRound {
                a1_ms: 100.3,
                b1_ms: 96.1,
                b2_ms: 96.2,
                a2_ms: 100.0,
            },
        ]
    }

    fn sample_rounds_noise() -> Vec<AbbaRound> {
        vec![
            AbbaRound {
                a1_ms: 100.0,
                b1_ms: 100.1,
                b2_ms: 99.9,
                a2_ms: 100.0,
            },
            AbbaRound {
                a1_ms: 100.1,
                b1_ms: 100.0,
                b2_ms: 100.2,
                a2_ms: 99.9,
            },
            AbbaRound {
                a1_ms: 99.9,
                b1_ms: 100.2,
                b2_ms: 100.0,
                a2_ms: 100.1,
            },
            AbbaRound {
                a1_ms: 100.2,
                b1_ms: 99.9,
                b2_ms: 100.1,
                a2_ms: 100.0,
            },
            AbbaRound {
                a1_ms: 100.0,
                b1_ms: 100.0,
                b2_ms: 100.1,
                a2_ms: 99.9,
            },
            AbbaRound {
                a1_ms: 100.1,
                b1_ms: 99.8,
                b2_ms: 100.2,
                a2_ms: 100.0,
            },
        ]
    }

    #[test]
    fn abba_evaluator_accepts_winner_and_rejects_noise_and_short_rounds() {
        let win = evaluate_abba_rounds_local(&sample_rounds_win(), 0.5, 1.5).unwrap();
        assert!(win.passed && win.wins == 6 && win.ci95_lo_pct > 3.0);

        let noise = evaluate_abba_rounds_local(&sample_rounds_noise(), 0.5, 1.5).unwrap();
        assert!(!noise.passed, "noise control must fail positive threshold");

        assert!(evaluate_abba_rounds_local(&sample_rounds_win()[..3], 0.5, 1.5).is_err());
    }

    #[test]
    fn unified_gpu_lock_blocks_both_legacy_lock_conventions() {
        #[cfg(unix)]
        {
            let tmp_dir =
                env::temp_dir().join(format!("leansonic_hive_lock_test_{}", std::process::id()));
            let _ = fs::create_dir_all(&tmp_dir);
            let p_legacy_a = tmp_dir.join("gpu99.lock").display().to_string();
            let p_legacy_b = tmp_dir
                .join("leansonic-gpu-test-99.lock")
                .display()
                .to_string();
            let p_pci = tmp_dir
                .join("leansonic-pci-0000_03_00_0.lock")
                .display()
                .to_string();
            let all = vec![p_legacy_a.clone(), p_legacy_b.clone(), p_pci.clone()];

            // Contention on legacy `/tmp/gpu<idx>.lock` blocks unified nonblocking acquire!
            {
                let _held_a =
                    bench_matrix::lock::acquire_paths(std::slice::from_ref(&p_legacy_a), true)
                        .unwrap();
                assert!(bench_matrix::lock::acquire_paths(&all, true).is_err());
            }
            // Contention on legacy `/tmp/leansonic-gpu-<host>-<idx>.lock` also blocks unified acquire!
            {
                let _held_b =
                    bench_matrix::lock::acquire_paths(std::slice::from_ref(&p_legacy_b), true)
                        .unwrap();
                assert!(bench_matrix::lock::acquire_paths(&all, true).is_err());
            }
            // Once both released, unified acquire succeeds!
            {
                let _held_all = bench_matrix::lock::acquire_paths(&all, true).unwrap();
                assert!(bench_matrix::lock::acquire_paths(&[p_legacy_a], true).is_err());
                assert!(bench_matrix::lock::acquire_paths(&[p_legacy_b], true).is_err());
            }
            let _ = fs::remove_dir_all(&tmp_dir);
        }
    }

    #[test]
    fn durable_ledger_rejects_corruption_tampered_task_id_and_deduplicates() {
        let dir =
            env::temp_dir().join(format!("leansonic_hive_ledger_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let sku = BlackwellSkuProfile::rtx_pro_5000_300w();
        let cands = plan_dory2_phase1_candidates(&sku).unwrap();
        let mut ledger = HiveLedger::new(1800, HivePolicy::default());
        let c = &cands[0];
        let id = HiveTargetIdentity {
            source_commit: "deadbeef1234".into(),
            contract_rev: CONTRACT_REV_1498.into(),
            model_digest: sha256_hex(b"dory2_q8"),
            shape_key: c.shape_key.clone(),
            family: c.family,
            baseline_knob: c.baseline_knob.clone(),
            candidate_knob: c.candidate_knob.clone(),
            sku_key: "rtx_pro_5000_72gb_cc120".into(),
            driver_key: "580.00".into(),
            power_profile: "300W".into(),
            fixture_digest: sha256_hex(b"fixture_v1"),
        };
        let (hi, lo) = id.digest_u64_pair();
        let rec = HiveTaskRecord {
            task_id: id.sha256_id(),
            label: c.label.clone(),
            role: c.role,
            identity: id,
            hypothesis: c.hypothesis.clone(),
            tuner_score: c.tuner_score,
            sol_bw_mbps: c.sol_bw_mbps,
            core: HiveTaskCore::new(c.family, hi, lo),
            published_dedup: false,
            discovery_receipt: None,
            verify_receipt: None,
            last_note: "unit".into(),
        };
        assert!(ledger.insert_task_dedup(rec.clone()));
        assert!(!ledger.insert_task_dedup(rec));
        assert_eq!(ledger.duplicate_trials_skipped, 1);

        ledger.save_atomic(&dir).unwrap();
        let loaded = HiveLedger::load_verified(&dir).unwrap();
        assert_eq!(loaded.tasks.len(), 1);
        assert_eq!(loaded.tasks[0].task_id, ledger.tasks[0].task_id);

        // Tamper 1 byte in ledger.json -> SHA-256 seal MUST fail closed!
        let tampered = fs::read_to_string(dir.join(LEDGER_FILE))
            .unwrap()
            .replace("\"unit\"", "\"hack\"");
        fs::write(dir.join(LEDGER_FILE), &tampered).unwrap();
        assert!(HiveLedger::load_verified(&dir).is_err());

        // Even if attacker rewrites SHA-256 sidecar with tampered task_id -> canonical ID check fails closed!
        let bad_id_json = tampered.replace(&ledger.tasks[0].task_id, &"f".repeat(64));
        fs::write(dir.join(LEDGER_FILE), &bad_id_json).unwrap();
        fs::write(
            dir.join(LEDGER_SHA_FILE),
            format!("{}\n", sha256_hex(bad_id_json.as_bytes())),
        )
        .unwrap();
        assert!(HiveLedger::load_verified(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_draft_contains_zero_private_fields_and_blocks_unverified_promotion() {
        let dir = env::temp_dir().join(format!("leansonic_hive_draft_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let out_dir = dir.join("drafts");
        let sku = BlackwellSkuProfile::rtx_pro_5000_300w();
        let cands = plan_dory2_phase1_candidates(&sku).unwrap();
        let mut ledger = HiveLedger::new(1800, HivePolicy::default());
        let id = HiveTargetIdentity {
            source_commit: "11200f8b".into(),
            contract_rev: CONTRACT_REV_1498.into(),
            model_digest: sha256_hex(b"dory2"),
            shape_key: cands[0].shape_key.clone(),
            family: cands[0].family,
            baseline_knob: cands[0].baseline_knob.clone(),
            candidate_knob: cands[0].candidate_knob.clone(),
            sku_key: "rtx_pro_5000_72gb_cc120".into(),
            driver_key: "580.00".into(),
            power_profile: "300W".into(),
            fixture_digest: sha256_hex(b"synth"),
        };
        let (hi, lo) = id.digest_u64_pair();
        let mut rec = HiveTaskRecord {
            task_id: id.sha256_id(),
            label: cands[0].label.clone(),
            role: HiveTaskRole::PositiveControl,
            identity: id,
            hypothesis: cands[0].hypothesis.clone(),
            tuner_score: cands[0].tuner_score,
            sol_bw_mbps: cands[0].sol_bw_mbps,
            core: HiveTaskCore::new(cands[0].family, hi, lo),
            published_dedup: false,
            discovery_receipt: None,
            verify_receipt: None,
            last_note: String::new(),
        };
        // Unverified task cannot generate draft
        assert!(render_issue_draft_markdown(&rec).is_err());

        // Advance cleanly through Lean-verified lifecycle with forged 0-ULP=false -> MUST reject!
        let idle = HiveIdleTelemetry {
            allowlisted: true,
            telemetry_ok: true,
            foreign_procs: 0,
            used_vram_mib: 4,
            free_vram_mib: 70_000,
            req_vram_mib: 6_000,
            temp_c: 38,
            idle_secs: 120,
        };
        let ep = rec
            .core
            .try_lease(1000, 300, 60, idle, &mut ledger.budget, ledger.policy)
            .unwrap();
        rec.core.record_discovery(ep, true).unwrap();
        rec.core.queue_verification(ep).unwrap();

        let win = evaluate_abba_rounds_local(&sample_rounds_win(), 0.5, 1.5).unwrap();
        let ev = HiveVerificationEvidence {
            exact_0ulp: true,
            held_out: true,
            foreground_ok: true,
            target_digest_match: true,
            abba_rounds: win.rounds as u64,
            abba_mean_gain_bps: (win.mean_speedup_pct * 100.0).round() as i64,
            abba_ci_lo_bps: (win.ci95_lo_pct * 100.0).round() as i64,
            abba_ci_hi_bps: (win.ci95_hi_pct * 100.0).round() as i64,
        };
        assert_eq!(
            rec.core.record_verification(ep, ev, ledger.policy).unwrap(),
            HiveTaskState::Validated
        );
        rec.verify_receipt = Some(HiveTrialReceipt {
            phase: "held_out_verify".into(),
            epoch: ep,
            target_id: rec.task_id.clone(),
            exact_0ulp: true,
            output_sha256_a: sha256_hex(b"same"),
            output_sha256_b: sha256_hex(b"same"),
            dispatch_proof: "dory2_probe:cta192=true".into(),
            foreground_ok: true,
            foreground_p95_delta_pct: 0.0,
            vram_used_mib: 4096,
            gpu_secs: 12,
            rounds: sample_rounds_win(),
            mean_speedup_pct: win.mean_speedup_pct,
            ci95_lo_pct: win.ci95_lo_pct,
            ci95_hi_pct: win.ci95_hi_pct,
            wins: win.wins,
            gate4_passed: win.passed,
            recorded_unix: 1020,
        });
        ledger.insert_task_dedup(rec);
        ledger.save_atomic(&dir).unwrap();

        // First draft run promotes ONCE; second draft run is idempotent (0 duplicates!)
        cmd_draft(&[
            "--ledger".into(),
            dir.display().to_string(),
            "--out-dir".into(),
            out_dir.display().to_string(),
        ])
        .unwrap();
        let after1 = HiveLedger::load_verified(&dir).unwrap();
        assert_eq!(after1.daily_issues_emitted, 1);
        assert!(after1.tasks[0].core.promoted);

        cmd_draft(&[
            "--ledger".into(),
            dir.display().to_string(),
            "--out-dir".into(),
            out_dir.display().to_string(),
        ])
        .unwrap();
        let after2 = HiveLedger::load_verified(&dir).unwrap();
        assert_eq!(after2.daily_issues_emitted, 1);

        let md_path = out_dir.join(format!("issue_draft_{}.md", &after2.tasks[0].task_id[..16]));
        let md = fs::read_to_string(&md_path).unwrap();
        assert!(!md.contains("GPU-"));
        assert!(!md.contains("/Users/"));
        assert!(!md.contains("/home/"));
        let _ = fs::remove_dir_all(&dir);
    }
}
