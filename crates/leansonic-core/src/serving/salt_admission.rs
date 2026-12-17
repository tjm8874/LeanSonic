//! SALT: Fail-Fast Session Admission via Online Life Tables (Issue #588).
//!
//! Clean-room implementation inspired by Jie Dai et al., *"SALT: Fail-Fast Session Admission
//! for Prefix-Cached LLM Serving under Overload"* (`arXiv:2612.11196`, 2026-12-07).
//! Zero external code copied.
//!
//! Mirrors the Lean 4 formal invariants in `spec/LeanSonic/Proofs/ServingAndPrompt.lean`:
//! 1. `salt_capacity_non_collapse_invariant`: total reserved budget of admitted sessions never
//!    exceeds `capacity_tokens`, preventing metastable Prefix Cache eviction storms under overload.
//! 2. `salt_admitted_session_continuity`: follow-up turns of an already-admitted session are
//!    NEVER rejected with HTTP 429.
//! 3. `salt_policy_off_is_identity`: `--admission-policy off` is an exact no-op identity.
//! 4. `salt_retry_after_positive`: every HTTP 429 carries `Retry-After >= 1` second.

use crate::generated_low_ir::{
    salt_can_admit_new_ir, salt_clamp_new_budget_ir, salt_ephemeral_next_phase_1093_ir,
    salt_ephemeral_post_release_used_1093_ir, salt_ephemeral_should_observe_life_table_1093_ir,
    salt_ephemeral_should_release_1093_ir, salt_should_use_prior_ir,
};
use crate::generated_spec::{
    SALT_IDLE_TTL_SECS_SSOT, SALT_MAX_RETRY_AFTER_SECS_SSOT, SALT_MIN_LIFE_TABLE_SAMPLES_SSOT,
    SALT_MIN_RETRY_AFTER_SECS_SSOT,
};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Lean 4 SSOT closed enum for `--admission-policy <off|salt>` (`#588`, `#1081`).
pub use crate::generated_spec::AdmissionPolicy;

/// SSOT SALT idle session TTL in seconds (`300`, `#1081`).
pub const SALT_IDLE_TTL_SECS: u64 = SALT_IDLE_TTL_SECS_SSOT;
/// SSOT SALT minimum Retry-After header seconds (`1`, `#1081`).
pub const SALT_MIN_RETRY_AFTER_SECS: u64 = SALT_MIN_RETRY_AFTER_SECS_SSOT;
/// SSOT SALT maximum Retry-After header seconds (`30`, `#1081`).
pub const SALT_MAX_RETRY_AFTER_SECS: u64 = SALT_MAX_RETRY_AFTER_SECS_SSOT;
/// SSOT SALT minimum completed samples before leaving prior (`4`, `#1081`).
pub const SALT_MIN_LIFE_TABLE_SAMPLES: u64 = SALT_MIN_LIFE_TABLE_SAMPLES_SSOT;

/// Tuning-free online Life Table tracking session peak KV token footprints (Welford's algorithm).
#[derive(Debug, Clone)]
pub struct OnlineLifeTable {
    count: u64,
    mean_tokens: f64,
    m2_tokens: f64,
    ewma_duration_secs: f64,
    prior_budget_tokens: usize,
    min_budget_tokens: usize,
    max_budget_tokens: usize,
    z_sigma: f64,
}

impl OnlineLifeTable {
    pub fn new(capacity_tokens: usize) -> Self {
        let cap = capacity_tokens.max(1);
        let prior = (cap / 16).clamp(1, cap);
        let min_b = (cap / 64).max(1).min(cap);
        Self {
            count: 0,
            mean_tokens: prior as f64,
            m2_tokens: 0.0,
            ewma_duration_secs: 4.0,
            prior_budget_tokens: prior,
            min_budget_tokens: min_b,
            max_budget_tokens: cap,
            z_sigma: 1.0,
        }
    }

    /// Record a completed session's peak KV token footprint and active duration.
    pub fn observe_completion(&mut self, peak_kv_tokens: usize, duration_secs: f64) {
        let x = peak_kv_tokens.max(1) as f64;
        self.count += 1;
        if self.count == 1 {
            self.mean_tokens = x;
            self.m2_tokens = 0.0;
        } else {
            let delta = x - self.mean_tokens;
            self.mean_tokens += delta / (self.count as f64);
            let delta2 = x - self.mean_tokens;
            self.m2_tokens += delta * delta2;
        }
        let d = duration_secs.clamp(0.5, 120.0);
        self.ewma_duration_secs = 0.8 * self.ewma_duration_secs + 0.2 * d;
    }

    /// Expected per-session KV budget `ceil(mean + z * sigma)` (tuning-free).
    pub fn session_budget_tokens(&self) -> usize {
        if salt_should_use_prior_ir(self.count) {
            return self.prior_budget_tokens;
        }
        let variance = self.m2_tokens / ((self.count - 1) as f64);
        let sigma = variance.max(0.0).sqrt();
        let est = (self.mean_tokens + self.z_sigma * sigma).ceil() as usize;
        est.clamp(self.min_budget_tokens, self.max_budget_tokens)
    }

    pub fn mean_tokens(&self) -> f64 {
        self.mean_tokens
    }

    pub fn sample_count(&self) -> u64 {
        self.count
    }

    pub fn estimated_retry_after_secs(&self, excess_tokens: usize, budget_tokens: usize) -> u64 {
        let ratio = (excess_tokens as f64 / budget_tokens.max(1) as f64).clamp(0.25, 8.0);
        let secs = (self.ewma_duration_secs * 0.25 * ratio).ceil() as u64;
        secs.clamp(SALT_MIN_RETRY_AFTER_SECS, SALT_MAX_RETRY_AFTER_SECS)
    }
}

#[derive(Debug, Clone)]
struct ActiveSession {
    reserved_budget_tokens: usize,
    peak_kv_tokens: usize,
    turns: usize,
    started_at: Instant,
    last_seen: Instant,
}

/// Decision returned by [`SaltAdmissionController::try_admit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SaltAdmissionOutcome {
    Admitted {
        is_continuation: bool,
        reserved_budget_tokens: usize,
    },
    Rejected429 {
        retry_after_secs: u64,
        active_sessions: usize,
        used_budget_tokens: usize,
        capacity_tokens: usize,
    },
}

/// Runtime telemetry snapshot for `GET /health` and benchmark receipts.
#[derive(Debug, Clone, Default)]
pub struct SaltStats {
    pub policy: AdmissionPolicy,
    pub capacity_tokens: usize,
    pub active_sessions: usize,
    pub used_budget_tokens: usize,
    pub admitted_new: u64,
    pub admitted_continuations: u64,
    pub rejected_429: u64,
    pub completed_sessions: u64,
    pub life_table_mean_tokens: f64,
    pub life_table_budget_tokens: usize,
}

struct SaltInner {
    life_table: OnlineLifeTable,
    sessions: HashMap<String, ActiveSession>,
    used_budget_tokens: usize,
    admitted_new: u64,
    admitted_continuations: u64,
    rejected_429: u64,
    completed_sessions: u64,
}

/// Thread-safe SALT session admission controller for `leansonic serve`.
pub struct SaltAdmissionController {
    policy: AdmissionPolicy,
    capacity_tokens: usize,
    idle_ttl: Duration,
    inner: Mutex<SaltInner>,
}

impl SaltAdmissionController {
    /// Create a controller with the given policy and total KV + Park token capacity.
    pub fn new(policy: AdmissionPolicy, capacity_tokens: usize) -> Self {
        let cap = capacity_tokens.max(1);
        Self {
            policy,
            capacity_tokens: cap,
            idle_ttl: Duration::from_secs(SALT_IDLE_TTL_SECS),
            inner: Mutex::new(SaltInner {
                life_table: OnlineLifeTable::new(cap),
                sessions: HashMap::new(),
                used_budget_tokens: 0,
                admitted_new: 0,
                admitted_continuations: 0,
                rejected_429: 0,
                completed_sessions: 0,
            }),
        }
    }

    pub fn policy(&self) -> AdmissionPolicy {
        self.policy
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    fn reap_expired_locked(&self, st: &mut SaltInner, now: Instant) {
        let ttl = self.idle_ttl;
        let mut expired = Vec::new();
        for (sid, sess) in &st.sessions {
            if now.saturating_duration_since(sess.last_seen) >= ttl {
                expired.push(sid.clone());
            }
        }
        for sid in expired {
            if let Some(sess) = st.sessions.remove(&sid) {
                st.used_budget_tokens = st
                    .used_budget_tokens
                    .saturating_sub(sess.reserved_budget_tokens);
                let dur = now.saturating_duration_since(sess.started_at).as_secs_f64();
                st.life_table.observe_completion(sess.peak_kv_tokens, dur);
                st.completed_sessions += 1;
            }
        }
    }

    /// Evaluate admission for an incoming turn.
    ///
    /// - `AdmissionPolicy::Off`: unconditionally admits (`salt_policy_off_is_identity`).
    /// - `AdmissionPolicy::Salt`:
    ///   - Existing admitted `session_id`: unconditionally admits (`salt_admitted_session_continuity`).
    ///   - New session: admits iff `used_budget + new_budget <= capacity_tokens`
    ///     (`salt_capacity_non_collapse_invariant`), else fails fast with `Rejected429`
    ///     carrying `retry_after_secs >= 1` (`salt_retry_after_positive`).
    pub fn try_admit(
        &self,
        session_id: Option<&str>,
        prompt_tokens: usize,
    ) -> SaltAdmissionOutcome {
        if self.policy == AdmissionPolicy::Off {
            return SaltAdmissionOutcome::Admitted {
                is_continuation: false,
                reserved_budget_tokens: 0,
            };
        }
        let now = Instant::now();
        let mut st = self.inner.lock().unwrap();
        self.reap_expired_locked(&mut st, now);

        if let Some(sid) = session_id.filter(|s| !s.is_empty()) {
            if let Some(sess) = st.sessions.get_mut(sid) {
                sess.turns += 1;
                sess.peak_kv_tokens = sess.peak_kv_tokens.max(prompt_tokens.max(1));
                sess.last_seen = now;
                let reserved = sess.reserved_budget_tokens;
                st.admitted_continuations += 1;
                return SaltAdmissionOutcome::Admitted {
                    is_continuation: true,
                    reserved_budget_tokens: reserved,
                };
            }
        }

        let lt_budget = st.life_table.session_budget_tokens();
        let new_budget = salt_clamp_new_budget_ir(
            lt_budget as u64,
            prompt_tokens as u64,
            self.capacity_tokens as u64,
        ) as usize;

        if salt_can_admit_new_ir(
            st.used_budget_tokens as u64,
            new_budget as u64,
            self.capacity_tokens as u64,
        ) {
            st.used_budget_tokens += new_budget;
            st.admitted_new += 1;
            if let Some(sid) = session_id.filter(|s| !s.is_empty()) {
                st.sessions.insert(
                    sid.to_string(),
                    ActiveSession {
                        reserved_budget_tokens: new_budget,
                        peak_kv_tokens: prompt_tokens.max(1),
                        turns: 1,
                        started_at: now,
                        last_seen: now,
                    },
                );
            }
            SaltAdmissionOutcome::Admitted {
                is_continuation: false,
                reserved_budget_tokens: new_budget,
            }
        } else {
            st.rejected_429 += 1;
            let excess = st
                .used_budget_tokens
                .saturating_add(new_budget)
                .saturating_sub(self.capacity_tokens);
            let retry_after_secs = st
                .life_table
                .estimated_retry_after_secs(excess, new_budget)
                .max(1);
            SaltAdmissionOutcome::Rejected429 {
                retry_after_secs,
                active_sessions: st.sessions.len(),
                used_budget_tokens: st.used_budget_tokens,
                capacity_tokens: self.capacity_tokens,
            }
        }
    }

    /// Release an ephemeral (session-less) request reservation upon turn completion.
    pub fn release_ephemeral(&self, reserved_budget_tokens: usize, peak_kv_tokens: usize) {
        self.release_ephemeral_with_outcome(
            reserved_budget_tokens,
            SaltEphemeralOutcome::Success,
            peak_kv_tokens,
        );
    }

    /// Issue `#1093`: Release an ephemeral (session-less) reservation under a Lean 4 SSOT
    /// terminal outcome (`Success`, `Failure`, or `Cancel`), separating budget release from
    /// Life Table successful-completion observation.
    pub fn release_ephemeral_with_outcome(
        &self,
        reserved_budget_tokens: usize,
        outcome: SaltEphemeralOutcome,
        peak_kv_tokens: usize,
    ) {
        if self.policy == AdmissionPolicy::Off {
            return;
        }
        if !salt_ephemeral_should_release_1093_ir(false, 0, reserved_budget_tokens as u64) {
            return;
        }
        let mut st = self.inner.lock().unwrap();
        st.used_budget_tokens = salt_ephemeral_post_release_used_1093_ir(
            st.used_budget_tokens as u64,
            reserved_budget_tokens as u64,
            true,
        ) as usize;
        if salt_ephemeral_should_observe_life_table_1093_ir(outcome as u64) {
            st.life_table.observe_completion(peak_kv_tokens.max(1), 1.0);
            st.completed_sessions += 1;
        }
    }

    /// Update observed KV tokens for an active session (e.g., after generation completes a turn).
    pub fn record_turn_kv(&self, session_id: &str, total_kv_tokens: usize) {
        if self.policy == AdmissionPolicy::Off || session_id.is_empty() {
            return;
        }
        let mut st = self.inner.lock().unwrap();
        if let Some(sess) = st.sessions.get_mut(session_id) {
            sess.peak_kv_tokens = sess.peak_kv_tokens.max(total_kv_tokens.max(1));
            sess.last_seen = Instant::now();
        }
    }

    /// Explicitly complete a multi-turn session, releasing its KV budget and updating the Life Table.
    pub fn complete_session(&self, session_id: &str, final_kv_tokens: Option<usize>) {
        if self.policy == AdmissionPolicy::Off || session_id.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut st = self.inner.lock().unwrap();
        if let Some(sess) = st.sessions.remove(session_id) {
            st.used_budget_tokens = st
                .used_budget_tokens
                .saturating_sub(sess.reserved_budget_tokens);
            let peak = final_kv_tokens
                .unwrap_or(sess.peak_kv_tokens)
                .max(sess.peak_kv_tokens);
            let dur = now.saturating_duration_since(sess.started_at).as_secs_f64();
            st.life_table.observe_completion(peak, dur);
            st.completed_sessions += 1;
        }
    }

    pub fn stats(&self) -> SaltStats {
        let st = self.inner.lock().unwrap();
        SaltStats {
            policy: self.policy,
            capacity_tokens: self.capacity_tokens,
            active_sessions: st.sessions.len(),
            used_budget_tokens: st.used_budget_tokens,
            admitted_new: st.admitted_new,
            admitted_continuations: st.admitted_continuations,
            rejected_429: st.rejected_429,
            completed_sessions: st.completed_sessions,
            life_table_mean_tokens: st.life_table.mean_tokens(),
            life_table_budget_tokens: st.life_table.session_budget_tokens(),
        }
    }
}

/// Lean 4 SSOT terminal outcome for an ephemeral (session-less) SALT reservation (`#1093`).
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaltEphemeralOutcome {
    /// Request completed normally: release budget and observe completion in the Life Table.
    Success = 1,
    /// Generation or pre-validation failed: release budget without polluting Life Table stats.
    Failure = 2,
    /// Request was cancelled or dropped early: release budget without polluting Life Table stats.
    Cancel = 3,
}

/// RAII scope guard enforcing single-release Lean 4 SSOT conservation for ephemeral SALT
/// reservations across every normal return, error return, disconnect, and unwind (`#1093`).
pub struct SaltEphemeralReservationGuard<'a> {
    salt: &'a SaltAdmissionController,
    is_named: bool,
    reserved_budget_tokens: usize,
    phase: u64,
}

impl<'a> SaltEphemeralReservationGuard<'a> {
    #[inline]
    pub fn new(
        salt: &'a SaltAdmissionController,
        is_named: bool,
        reserved_budget_tokens: usize,
    ) -> Self {
        Self {
            salt,
            is_named,
            reserved_budget_tokens,
            phase: 0,
        }
    }

    /// Release this guard's own ephemeral reservation at most once under Lean 4 SSOT guards.
    /// Returns `true` iff a budget release was executed; repeated calls or named sessions are
    /// guaranteed no-ops (`salt_ephemeral_single_release_conservation_1093`).
    #[inline]
    pub fn release_with_outcome(
        &mut self,
        outcome: SaltEphemeralOutcome,
        peak_kv_tokens: usize,
    ) -> bool {
        if salt_ephemeral_should_release_1093_ir(
            self.is_named,
            self.phase,
            self.reserved_budget_tokens as u64,
        ) {
            self.phase = salt_ephemeral_next_phase_1093_ir(self.phase, outcome as u64);
            self.salt.release_ephemeral_with_outcome(
                self.reserved_budget_tokens,
                outcome,
                peak_kv_tokens,
            );
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn is_released(&self) -> bool {
        !salt_ephemeral_should_release_1093_ir(
            self.is_named,
            self.phase,
            self.reserved_budget_tokens as u64,
        )
    }
}

impl Drop for SaltEphemeralReservationGuard<'_> {
    fn drop(&mut self) {
        let _ = self.release_with_outcome(SaltEphemeralOutcome::Cancel, 0);
    }
}

/// Extract an optional `session_id` or `user` string field from an OpenAI JSON request body.
pub fn extract_json_session_id(body: &str) -> Option<String> {
    for key in ["\"session_id\"", "\"user\""] {
        if let Some(pos) = body.find(key) {
            let rest = body[pos + key.len()..].trim_start();
            if let Some(rest) = rest.strip_prefix(':') {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix('"') {
                    let val: String = rest
                        .chars()
                        .take_while(|&c| c != '"' && c != '\n' && c != '\r')
                        .take(128)
                        .collect();
                    if !val.is_empty() {
                        return Some(val);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn salt_policy_off_is_strict_identity() {
        let ctrl = SaltAdmissionController::new(AdmissionPolicy::Off, 1024);
        for i in 0..100 {
            let sid = format!("s{i}");
            assert_eq!(
                ctrl.try_admit(Some(&sid), 4096),
                SaltAdmissionOutcome::Admitted {
                    is_continuation: false,
                    reserved_budget_tokens: 0,
                }
            );
        }
        assert_eq!(ctrl.stats().rejected_429, 0);
    }

    #[test]
    fn salt_enforces_capacity_invariant_and_continuation_liveness() {
        // Capacity = 16,384 tokens; initial Life Table prior = 16,384 / 16 = 1,024 tokens,
        // each session arrives with 4,096 tokens -> max 4 concurrent sessions fit.
        let ctrl = SaltAdmissionController::new(AdmissionPolicy::Salt, 16_384);

        for i in 0..4 {
            let sid = format!("sess-{i}");
            assert!(matches!(
                ctrl.try_admit(Some(&sid), 4_096),
                SaltAdmissionOutcome::Admitted {
                    is_continuation: false,
                    ..
                }
            ));
        }
        assert_eq!(ctrl.stats().used_budget_tokens, 16_384);

        // 5th new session MUST fail fast with 429 and Retry-After >= 1.
        match ctrl.try_admit(Some("sess-overflow"), 4_096) {
            SaltAdmissionOutcome::Rejected429 {
                retry_after_secs,
                active_sessions,
                used_budget_tokens,
                capacity_tokens,
            } => {
                assert!(retry_after_secs >= 1);
                assert_eq!(active_sessions, 4);
                assert_eq!(used_budget_tokens, 16_384);
                assert_eq!(capacity_tokens, 16_384);
            }
            other => panic!("expected Rejected429, got {other:?}"),
        }

        // Admitted sessions MUST NEVER be rejected on follow-up turns even at 100% capacity!
        for i in 0..4 {
            let sid = format!("sess-{i}");
            assert!(matches!(
                ctrl.try_admit(Some(&sid), 6_144),
                SaltAdmissionOutcome::Admitted {
                    is_continuation: true,
                    ..
                }
            ));
        }

        // Completing one session frees its budget and updates the Life Table.
        ctrl.complete_session("sess-0", Some(6_144));
        assert!(ctrl.stats().used_budget_tokens < 16_384);
        assert!(matches!(
            ctrl.try_admit(Some("sess-new"), 4_096),
            SaltAdmissionOutcome::Admitted {
                is_continuation: false,
                ..
            }
        ));
    }

    #[test]
    fn salt_overload_burst_prevents_prefix_cache_collapse() {
        // Deterministic multi-turn overload simulation:
        // KV pool capacity = 65,536 tokens (16 sessions * 4,096 tok peak each).
        // Burst phase: 48 sessions arrive (3x overload), each running 4 turns (1K -> 2K -> 3K -> 4K).
        // Compare `Off` (LRU eviction when > 65,536 tok active -> prefix cache thrashing)
        // vs `Salt` (admits <= 16 concurrent sessions, rejects excess turn-0 with 429,
        // guarantees 100% prefix-cache hit rate and 0% continuation rejections).
        let cap_tokens = 65_536usize;
        let turns_per_session = 4usize;
        let burst_sessions = 48usize;

        // --- Arm A: AdmissionPolicy::Off (Unbounded + LRU KV eviction) ---
        let mut lru_kv: VecDeque<(usize, usize)> = VecDeque::new();
        let mut lru_used = 0usize;
        let mut off_hits = 0usize;
        let mut off_total_followups = 0usize;
        for turn in 0..turns_per_session {
            let tok = (turn + 1) * 1024;
            for sid in 0..burst_sessions {
                if turn > 0 {
                    off_total_followups += 1;
                    if let Some(pos) = lru_kv.iter().position(|(s, _)| *s == sid) {
                        off_hits += 1;
                        let (_, old_tok) = lru_kv.remove(pos).unwrap();
                        lru_used -= old_tok;
                    }
                }
                while lru_used + tok > cap_tokens {
                    if let Some((_, ev_tok)) = lru_kv.pop_front() {
                        lru_used -= ev_tok;
                    } else {
                        break;
                    }
                }
                lru_kv.push_back((sid, tok));
                lru_used += tok;
            }
        }
        let off_hit_rate = off_hits as f64 / off_total_followups as f64;

        // --- Arm B: AdmissionPolicy::Salt ---
        let ctrl = SaltAdmissionController::new(AdmissionPolicy::Salt, cap_tokens);
        // Prime Life Table with 4 completed 4K-token sessions (steady-state learning).
        for p in 0..4 {
            let sid = format!("prime-{p}");
            let _ = ctrl.try_admit(Some(&sid), 1024);
            ctrl.complete_session(&sid, Some(4096));
        }

        let mut admitted_sids: Vec<String> = Vec::new();
        let mut salt_rejected_turn0 = 0usize;
        let mut salt_rejected_followup = 0usize;
        let mut salt_hits = 0usize;
        let mut salt_total_followups = 0usize;
        let mut salt_kv_cache: HashMap<String, usize> = HashMap::new();
        let mut salt_kv_used = 0usize;

        for sid_idx in 0..burst_sessions {
            let sid = format!("burst-{sid_idx}");
            match ctrl.try_admit(Some(&sid), 1024) {
                SaltAdmissionOutcome::Admitted { .. } => {
                    admitted_sids.push(sid.clone());
                    salt_kv_cache.insert(sid, 1024);
                    salt_kv_used += 1024;
                }
                SaltAdmissionOutcome::Rejected429 {
                    retry_after_secs, ..
                } => {
                    assert!(retry_after_secs >= 1);
                    salt_rejected_turn0 += 1;
                }
            }
        }

        for turn in 1..turns_per_session {
            let tok = (turn + 1) * 1024;
            for sid in &admitted_sids {
                salt_total_followups += 1;
                match ctrl.try_admit(Some(sid), tok) {
                    SaltAdmissionOutcome::Admitted {
                        is_continuation: true,
                        ..
                    } => {
                        if let Some(prev) = salt_kv_cache.get_mut(sid) {
                            salt_hits += 1;
                            salt_kv_used = salt_kv_used - *prev + tok;
                            *prev = tok;
                        }
                        assert!(salt_kv_used <= cap_tokens, "SALT must prevent KV overflow");
                    }
                    _ => salt_rejected_followup += 1,
                }
            }
        }

        let salt_hit_rate = salt_hits as f64 / salt_total_followups as f64;
        assert!(
            off_hit_rate < 0.20,
            "Off scheduler should suffer prefix-cache collapse under 3x overload, got {off_hit_rate:.2}"
        );
        assert_eq!(
            salt_rejected_followup, 0,
            "SALT must never reject follow-up turns"
        );
        assert!(
            salt_rejected_turn0 > 0,
            "SALT must fail-fast excess turn-0 burst"
        );
        assert!(
            (salt_hit_rate - 1.0).abs() < 1e-9,
            "SALT must preserve 100% prefix-cache hit rate for admitted sessions, got {salt_hit_rate:.2}"
        );
    }

    /// Issue `#1081` Red→Green overflow & boundary test for `salt_admission.rs` Lean SSOT.
    #[test]
    fn red_green_1081_salt_admission_overflow_free_u64_max_and_enum_ssot() {
        assert_eq!(AdmissionPolicy::parse("off").unwrap(), AdmissionPolicy::Off);
        assert_eq!(
            AdmissionPolicy::parse("salt").unwrap(),
            AdmissionPolicy::Salt
        );
        assert_eq!(AdmissionPolicy::Off.as_str(), "off");
        assert_eq!(AdmissionPolicy::Salt.as_str(), "salt");
        assert_eq!(SALT_IDLE_TTL_SECS, 300);
        assert_eq!(SALT_MIN_LIFE_TABLE_SAMPLES, 4);

        // u64::MAX / usize::MAX overflow boundary: used + new overflows usize::MAX -> MUST reject
        // instead of passing saturating_add <= usize::MAX and panicking on `+=`!
        assert!(!salt_can_admit_new_ir(u64::MAX, 1, u64::MAX));
        assert!(!salt_can_admit_new_ir(u64::MAX - 5, 6, u64::MAX));
        assert!(salt_can_admit_new_ir(u64::MAX - 5, 5, u64::MAX));
        assert!(salt_can_admit_new_ir(0, u64::MAX, u64::MAX));
        assert_eq!(salt_clamp_new_budget_ir(0, 0, 100), 1);
        assert_eq!(salt_clamp_new_budget_ir(200, 50, 100), 100);

        let ctrl = SaltAdmissionController::new(AdmissionPolicy::Salt, usize::MAX);
        // Admit 1 session consuming entire usize::MAX budget:
        let r1 = ctrl.try_admit(Some("s1"), usize::MAX);
        assert_eq!(
            r1,
            SaltAdmissionOutcome::Admitted {
                is_continuation: false,
                reserved_budget_tokens: usize::MAX,
            }
        );
        // Second new session at cap == used == usize::MAX MUST fail-fast 429 (zero panic!):
        let r2 = ctrl.try_admit(Some("s2"), 1);
        assert!(matches!(
            r2,
            SaltAdmissionOutcome::Rejected429 {
                retry_after_secs: 1..=30,
                used_budget_tokens,
                capacity_tokens,
                ..
            } if used_budget_tokens == usize::MAX && capacity_tokens == usize::MAX
        ));
        assert_eq!(ctrl.stats().used_budget_tokens, usize::MAX);
    }

    /// Issue `#1093`: Differential Lean-oracle parity, delete-release & double-release mutation
    /// kills, named-session non-interference, and concurrent request reservation accounting.
    #[test]
    fn red_green_1093_salt_ephemeral_release_guard_differential_mutations_and_concurrency() {
        // 1. Differential sequence parity against Lean `SaltReleaseGuard1093` mathematical oracle.
        let lean_oracle = |is_named: bool, my_res: usize, seq: &[SaltEphemeralOutcome]| {
            let mut phase = 0u64;
            let mut used = my_res;
            let mut obs = 0u64;
            for &out in seq {
                let should = !is_named && my_res > 0 && phase != 4;
                if should {
                    phase = 4;
                    used = used.saturating_sub(my_res);
                    if out == SaltEphemeralOutcome::Success {
                        obs += 1;
                    }
                }
            }
            (used, obs, phase)
        };

        let sequences: [&[SaltEphemeralOutcome]; 6] = [
            &[SaltEphemeralOutcome::Success],
            &[SaltEphemeralOutcome::Failure],
            &[SaltEphemeralOutcome::Cancel],
            &[SaltEphemeralOutcome::Success, SaltEphemeralOutcome::Success],
            &[SaltEphemeralOutcome::Failure, SaltEphemeralOutcome::Cancel],
            &[SaltEphemeralOutcome::Cancel, SaltEphemeralOutcome::Success],
        ];
        for seq in sequences {
            for is_named in [false, true] {
                let ctrl = SaltAdmissionController::new(AdmissionPolicy::Salt, 16);
                let sid = if is_named { Some("named-s") } else { None };
                let res = match ctrl.try_admit(sid, 8) {
                    SaltAdmissionOutcome::Admitted {
                        reserved_budget_tokens,
                        ..
                    } => reserved_budget_tokens,
                    other => panic!("unexpected admission outcome: {other:?}"),
                };
                assert_eq!(res, 8);
                {
                    let mut guard = SaltEphemeralReservationGuard::new(&ctrl, is_named, res);
                    for &out in seq {
                        let _ = guard.release_with_outcome(out, 8);
                    }
                }
                let (want_used, want_obs, _) = lean_oracle(is_named, res, seq);
                let st = ctrl.stats();
                assert_eq!(st.used_budget_tokens, want_used);
                assert_eq!(st.completed_sessions, want_obs);
                assert_eq!(st.active_sessions, if is_named { 1 } else { 0 });
            }
        }

        // 2. Mutation kill A (deleted release): omitting release leaks 8/8 and causes false 429;
        //    with RAII guard drop on early return, budget returns to 0 and second request admits.
        {
            let leaked = SaltAdmissionController::new(AdmissionPolicy::Salt, 8);
            assert!(matches!(
                leaked.try_admit(None, 8),
                SaltAdmissionOutcome::Admitted { .. }
            ));
            // Mutant deletes release -> next request hits false 429 with 0 active sessions!
            assert!(matches!(
                leaked.try_admit(None, 8),
                SaltAdmissionOutcome::Rejected429 {
                    active_sessions: 0,
                    used_budget_tokens: 8,
                    ..
                }
            ));

            let guarded = SaltAdmissionController::new(AdmissionPolicy::Salt, 8);
            {
                let SaltAdmissionOutcome::Admitted {
                    reserved_budget_tokens,
                    ..
                } = guarded.try_admit(None, 8)
                else {
                    panic!("must admit");
                };
                let _guard =
                    SaltEphemeralReservationGuard::new(&guarded, false, reserved_budget_tokens);
                // Simulated early return without explicit release -> Drop releases!
            }
            assert_eq!(guarded.stats().used_budget_tokens, 0);
            assert_eq!(guarded.stats().completed_sessions, 0);
            assert!(matches!(
                guarded.try_admit(None, 8),
                SaltAdmissionOutcome::Admitted { .. }
            ));
        }

        // 3. Mutation kill B (double release): a second release on the same guard must NOT steal
        //    a concurrent second request's budget!
        {
            let ctrl = SaltAdmissionController::new(AdmissionPolicy::Salt, 16);
            let r1 = match ctrl.try_admit(None, 8) {
                SaltAdmissionOutcome::Admitted {
                    reserved_budget_tokens,
                    ..
                } => reserved_budget_tokens,
                _ => panic!("r1 must admit"),
            };
            let mut g1 = SaltEphemeralReservationGuard::new(&ctrl, false, r1);
            let r2 = match ctrl.try_admit(None, 8) {
                SaltAdmissionOutcome::Admitted {
                    reserved_budget_tokens,
                    ..
                } => reserved_budget_tokens,
                _ => panic!("r2 must admit"),
            };
            let _g2 = SaltEphemeralReservationGuard::new(&ctrl, false, r2);
            assert_eq!(ctrl.stats().used_budget_tokens, 16);

            assert!(g1.release_with_outcome(SaltEphemeralOutcome::Failure, 0));
            assert_eq!(ctrl.stats().used_budget_tokens, 8);
            // Second release on g1 MUST be rejected (no-op) so g2's 8 tokens remain intact!
            assert!(!g1.release_with_outcome(SaltEphemeralOutcome::Failure, 0));
            assert_eq!(ctrl.stats().used_budget_tokens, 8);
            drop(g1);
            assert_eq!(ctrl.stats().used_budget_tokens, 8);
            drop(_g2);
            assert_eq!(ctrl.stats().used_budget_tokens, 0);
        }

        // 4. Multi-threaded concurrent ephemeral (success/failure/cancel) + named session safety.
        {
            use std::sync::Arc;
            let ctrl = Arc::new(SaltAdmissionController::new(AdmissionPolicy::Salt, 128));
            assert!(matches!(
                ctrl.try_admit(Some("persist-named"), 16),
                SaltAdmissionOutcome::Admitted { .. }
            ));
            let mut handles = Vec::new();
            for tid in 0..8usize {
                let c = Arc::clone(&ctrl);
                handles.push(std::thread::spawn(move || {
                    for iter in 0..16usize {
                        if let SaltAdmissionOutcome::Admitted {
                            reserved_budget_tokens,
                            ..
                        } = c.try_admit(None, 8)
                        {
                            let mut g = SaltEphemeralReservationGuard::new(
                                &c,
                                false,
                                reserved_budget_tokens,
                            );
                            match (tid + iter) % 3 {
                                0 => {
                                    g.release_with_outcome(SaltEphemeralOutcome::Success, 8);
                                }
                                1 => {
                                    g.release_with_outcome(SaltEphemeralOutcome::Failure, 0);
                                }
                                _ => {
                                    // Drop -> Cancel release
                                }
                            }
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            let st = ctrl.stats();
            assert_eq!(st.active_sessions, 1);
            assert_eq!(st.used_budget_tokens, 16);
        }
    }
}
