//! 2D Cascaded Speculative Decoding (`2DSD`) & Loop Early-Exit Self-Speculation
//! (`--spec-mode self-loop` / `--spec-mode cascade-2d`, `0-ULP` Greedy, Issue #457).
//!
//! # Formal Correspondence (`spec/LeanSonic/Proofs/SpecVerify.lean`)
//! - `verify_against_target_greedy_exact`: any draft (Self-Loop Pass-0 or 2DSD `r1`-truncated)
//!   verified against full-target (`r2`) greedy argmax emits the exact Solo (`--spec 0`) sequence (`0-ULP`).
//! - `cascade_2d_r1_truncation_sound`: Stage-1 (`r1`) shallow truncation never alters final accepted tokens.
//! - `spec_rollback_restores_committed_pos`: rolling back `draft_len - accepted` transient slots
//!   restores exact `committed_pos + accepted` KV / SWA / GDN state.
//!
//! Design attribution: Clean-room pure-Rust implementation (zero external crates, Gate 0),
//! inspired by `ashhart/TensorFold` (Apache-2.0 License, PR #6174 `2DSD-DFlash`) and LayerSkip.

/// User-facing `--spec-mode` selector (`Issue #457`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    /// Standard single-stage speculative decoding (`DFlash 2` / `MTP` / `Suffix`).
    Standard,
    /// Track A: Zero-extra-VRAM Loop Early-Exit Self-Speculation
    /// (Inkling-2 Pass-0 24 layers → full 48 visits; Looped Qwen3.8 T=1 48 layers → T=2 64 layers).
    SelfLoop,
    /// Track B: 2D Cascaded Speculative Decoding (`DFlash 2`/`MTP` → shallow `r1` filter → full `r2` verify).
    Cascade2D,
}

impl SpecMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standard" | "default" => Ok(Self::Standard),
            "self-loop" | "self_loop" | "selfloop" => Ok(Self::SelfLoop),
            "cascade-2d" | "cascade_2d" | "2dsd" => Ok(Self::Cascade2D),
            other => Err(format!(
                "invalid spec_mode '{other}': expected one of standard, self-loop, cascade-2d"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::SelfLoop => "self-loop",
            Self::Cascade2D => "cascade-2d",
        }
    }
}

/// Architecture profile for zero-extra-VRAM Loop Early-Exit Self-Speculation (`Track A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelfLoopProfile {
    /// Number of shallow draft layers/visits (`24` for Inkling-2 Pass-0, `48` for Looped Qwen3.8 T=1).
    pub draft_depth: usize,
    /// Number of full target layers/visits (`48` for Inkling-2, `64` for Looped Qwen3.8 T=2).
    pub target_depth: usize,
    /// Maximum draft tokens `K` per self-loop verify window (`B = 1 + K`).
    pub max_draft_k: usize,
}

impl SelfLoopProfile {
    pub const fn inkling2_mini(max_draft_k: usize) -> Self {
        Self {
            draft_depth: 24,
            target_depth: 48,
            max_draft_k,
        }
    }

    pub const fn looped_qwen38(max_draft_k: usize) -> Self {
        Self {
            draft_depth: 48,
            target_depth: 64,
            max_draft_k,
        }
    }

    /// Extra VRAM required for external drafter weights: strictly `0` bytes!
    #[inline]
    pub const fn extra_vram_bytes(&self) -> usize {
        0
    }
}

/// Result of verifying a draft sequence against full-target (`r2`) greedy argmax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecVerifyOutcome {
    /// Number of draft tokens accepted (`0..=draft_len`).
    pub accepted_draft_tokens: usize,
    /// Committed output tokens (`accepted_draft_tokens + 1` including the target bonus token).
    pub committed_tokens: Vec<u32>,
    /// Number of uncommitted transient draft slots to roll back (`draft_len - accepted_draft_tokens`).
    pub rollback_slots: usize,
}

/// Exact `0-ULP` greedy target verification (`verify_against_target_greedy_exact` in `SpecVerify.lean`).
/// `target_argmax` must have length `draft_tokens.len() + 1` (positions `pos ..= pos + draft_len`).
pub fn verify_greedy_round(draft_tokens: &[u32], target_argmax: &[u32]) -> SpecVerifyOutcome {
    assert!(
        target_argmax.len() > draft_tokens.len(),
        "target_argmax must cover all draft positions plus 1 bonus position"
    );
    let mut committed = Vec::with_capacity(draft_tokens.len() + 1);
    let mut accepted = 0usize;
    let mut i = 0usize;
    while crate::generated_low_ir::audit29_u64_lt_1615_ir(i as u64, draft_tokens.len() as u64) {
        let d = draft_tokens[i];
        let t = target_argmax[i];
        committed.push(t);
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(d as u64, t as u64) {
            accepted += 1;
        } else {
            return SpecVerifyOutcome {
                accepted_draft_tokens: accepted,
                committed_tokens: committed,
                rollback_slots: draft_tokens.len() - accepted,
            };
        }
        i += 1;
    }
    // All draft tokens accepted -> append bonus token at `draft_tokens.len()`.
    committed.push(target_argmax[draft_tokens.len()]);
    SpecVerifyOutcome {
        accepted_draft_tokens: accepted,
        committed_tokens: committed,
        rollback_slots: 0,
    }
}

/// Compute exact restored KV/SWA/GDN cursor after rolling back uncommitted draft slots
/// (`spec_rollback_restores_committed_pos` in `SpecVerify.lean`).
#[inline]
pub const fn rollback_cursor(committed_pos: usize, draft_len: usize, accepted: usize) -> usize {
    crate::generated_low_ir::cascade_rollback_cursor_1615_ir(
        committed_pos as u64,
        draft_len as u64,
        accepted as u64,
    ) as usize
}

/// Track B: 2D Cascaded Speculative Decoding (`r1` shallow truncation → `r2` full target verify).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cascade2DConfig {
    /// Minimum Stage-1 (`r1`) confidence / probability required to survive into Stage-2 (`r2`).
    pub r1_min_conf: f32,
    /// Maximum tokens forwarded to Stage-2 (`r2`) verify batch (`<= 15` so `B <= 16`).
    pub max_r2_draft: usize,
    /// Minimum EMA speedup ratio (`cascade_tps / baseline_tps`) below which auto-fallback disables 2DSD.
    pub non_regression_floor: f64,
}

impl Default for Cascade2DConfig {
    fn default() -> Self {
        Self {
            r1_min_conf: 0.35,
            max_r2_draft: 12,
            non_regression_floor: 0.98,
        }
    }
}

/// Stage-1 (`r1`) shallow filter truncation (`cascade_2d_r1_truncation_sound` in `SpecVerify.lean`):
/// keeps the longest prefix of `draft_tokens` whose `r1_confs[i] >= cfg.r1_min_conf`, clamped to `cfg.max_r2_draft`.
pub fn cascade_r1_truncate(
    draft_tokens: &[u32],
    r1_confs: &[f32],
    cfg: &Cascade2DConfig,
) -> Vec<u32> {
    let limit = crate::generated_low_ir::cascade_r1_limit_1615_ir(
        draft_tokens.len() as u64,
        r1_confs.len() as u64,
        cfg.max_r2_draft as u64,
    ) as usize;
    let mut out = Vec::with_capacity(limit);
    let mut i = 0usize;
    while crate::generated_low_ir::audit29_u64_lt_1615_ir(i as u64, limit as u64) {
        if r1_confs[i] >= cfg.r1_min_conf {
            out.push(draft_tokens[i]);
        } else {
            break;
        }
        i += 1;
    }
    out
}

/// Stateful non-regression guard for 2D Cascade (`#383` `DraftPolicy`-compatible).
/// Automatically falls back to `SpecMode::Standard` if observed 2DSD `tok/s` drops below baseline.
#[derive(Debug, Clone)]
pub struct Cascade2DPolicy {
    cfg: Cascade2DConfig,
    active_mode: SpecMode,
    ema_cascade_tps: Option<f64>,
    ema_baseline_tps: f64,
    rounds_observed: u64,
}

impl Cascade2DPolicy {
    pub fn new(cfg: Cascade2DConfig, baseline_tps: f64) -> Self {
        Self {
            cfg,
            active_mode: SpecMode::Cascade2D,
            ema_cascade_tps: None,
            ema_baseline_tps: baseline_tps.max(1.0),
            rounds_observed: 0,
        }
    }

    #[inline]
    pub fn active_mode(&self) -> SpecMode {
        self.active_mode
    }

    /// Record one completed 2DSD round (`committed_tokens`, `elapsed_ms`) and update fallback state.
    pub fn record_round(&mut self, committed_tokens: usize, elapsed_ms: f64) -> SpecMode {
        if elapsed_ms <= 0.0 {
            return self.active_mode;
        }
        let tps = (committed_tokens as f64) / (elapsed_ms / 1000.0);
        self.ema_cascade_tps = Some(match self.ema_cascade_tps {
            Some(prev) => 0.7 * prev + 0.3 * tps,
            None => tps,
        });
        self.rounds_observed += 1;
        if self.rounds_observed >= 4 {
            if let Some(ema) = self.ema_cascade_tps {
                if ema < self.ema_baseline_tps * self.cfg.non_regression_floor {
                    self.active_mode = SpecMode::Standard;
                }
            }
        }
        self.active_mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_mode_parsing_and_self_loop_zero_extra_vram() {
        assert_eq!(SpecMode::parse("standard").unwrap(), SpecMode::Standard);
        assert_eq!(SpecMode::parse("self-loop").unwrap(), SpecMode::SelfLoop);
        assert_eq!(SpecMode::parse("cascade-2d").unwrap(), SpecMode::Cascade2D);
        assert_eq!(SpecMode::parse("2dsd").unwrap(), SpecMode::Cascade2D);
        assert!(SpecMode::parse("invalid").is_err());

        let ink = SelfLoopProfile::inkling2_mini(6);
        let q38 = SelfLoopProfile::looped_qwen38(6);
        assert_eq!(ink.extra_vram_bytes(), 0);
        assert_eq!(q38.extra_vram_bytes(), 0);
        assert!(ink.draft_depth < ink.target_depth);
        assert!(q38.draft_depth < q38.target_depth);
    }

    #[test]
    fn self_loop_and_cascade_2d_match_solo_greedy_0ulp_and_rollback_cleanly() {
        // Solo target greedy sequence for positions 100..108
        let target_oracle = [11u32, 22, 33, 44, 55, 66, 77, 88];
        let committed_pos = 100usize;

        // 1. Self-Loop draft matches first 3 tokens, diverges at index 3
        let draft = [11u32, 22, 33, 999, 55];
        let out = verify_greedy_round(&draft, &target_oracle[..6]);
        assert_eq!(out.accepted_draft_tokens, 3);
        assert_eq!(out.committed_tokens, vec![11, 22, 33, 44]); // 100% exact Solo greedy!
        assert_eq!(out.rollback_slots, 2);
        assert_eq!(
            rollback_cursor(committed_pos, draft.len(), out.accepted_draft_tokens),
            committed_pos + 3
        );

        // 2. Full rejection rolls back to exact committed_pos
        let bad_draft = [999u32, 888, 777];
        let out_rej = verify_greedy_round(&bad_draft, &target_oracle[..4]);
        assert_eq!(out_rej.accepted_draft_tokens, 0);
        assert_eq!(out_rej.committed_tokens, vec![11]);
        assert_eq!(out_rej.rollback_slots, 3);
        assert_eq!(
            rollback_cursor(committed_pos, bad_draft.len(), 0),
            committed_pos
        );

        // 3. 2D Cascade Stage-1 truncation drops low-confidence suffix before r2 verify
        let cfg = Cascade2DConfig {
            r1_min_conf: 0.40,
            max_r2_draft: 12,
            non_regression_floor: 0.98,
        };
        let long_draft = [11u32, 22, 33, 44, 999, 888, 777, 666];
        let r1_confs = [0.92f32, 0.88, 0.75, 0.61, 0.12, 0.80, 0.90, 0.95];
        let surviving = cascade_r1_truncate(&long_draft, &r1_confs, &cfg);
        assert_eq!(surviving, vec![11, 22, 33, 44]); // truncated at index 4 (`0.12 < 0.40`)!
        let out_2d = verify_greedy_round(&surviving, &target_oracle[..5]);
        assert_eq!(out_2d.accepted_draft_tokens, 4);
        assert_eq!(out_2d.committed_tokens, vec![11, 22, 33, 44, 55]); // 100% exact Solo greedy!
        assert_eq!(out_2d.rollback_slots, 0);
    }

    #[test]
    fn cascade_2d_non_regression_policy_falls_back_to_standard() {
        let mut pol = Cascade2DPolicy::new(Cascade2DConfig::default(), 200.0);
        assert_eq!(pol.active_mode(), SpecMode::Cascade2D);
        // Simulate 4 slow rounds (~100 tok/s < 0.98 * 200.0) -> auto-fallback to Standard
        for _ in 0..4 {
            pol.record_round(2, 20.0);
        }
        assert_eq!(pol.active_mode(), SpecMode::Standard);
    }
}
