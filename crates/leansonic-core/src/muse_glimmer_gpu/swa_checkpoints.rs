//! Issue `#1522`: Opt-in 2-Slot Host-RAM SWA-Only Ring Checkpoints for `Muse-Glimmer-1.5`
//! Long-Decode Branching / Retry Reuse (clean-room inspiration: `Niko1221/Strata#11759`, MIT).
//!
//! - Captures ONLY the 39 SWA layers' ring window (`<= 2,176` rows = `82.88 MiB` raw, `0 B` Global KV
//!   copied, `+0 B` GPU VRAM) + optional 5-layer DFlash-2 KV ring (`<= 41.25 MiB` raw).
//! - Maintains 2 slots (`ckpt_latest` / `ckpt_shared`) with `O(1)` `Arc<Vec<u8>>` promotion.
//! - Governed fail-closed by Lean 4 SSOT `mg_swa_ckpt_match_plan_ir`.

use std::sync::Arc;

use crate::generated_low_ir::{
    mg_swa_ckpt_exact_match_plan_1536_ir, mg_swa_ckpt_match_plan_ir,
    mg_swa_ckpt_retain_shared_after_save_1535_ir,
};
use crate::generated_spec::{
    MG_SWA_CKPT_MAX_SLACK_1522_SSOT, MG_SWA_CKPT_MAX_SLOTS_1522_SSOT, MG_SWA_WINDOW_SSOT,
};

/// Host-RAM snapshot of ONLY the 39 SWA rings (`win_rows` rows per layer) + optional 5-layer
/// DFlash-2 KV ring (`0 B` Global KV copied, `+0 B` GPU VRAM).
#[derive(Clone)]
pub struct MuseGlimmerSwaCheckpoint {
    pub prompt_ids: Vec<u32>,
    pub snap_pos: usize,
    pub swa_ring_cap: usize,
    pub win_rows: usize,
    pub df2_ctx_len: Option<usize>,
    pub df2_active_rows: usize,
    pub compressed: bool,
    pub raw_bytes: usize,
    pub stored_bytes: usize,
    pub payload: Arc<Vec<u8>>,
    /// Issue `#1536`: Verified first greedy token ID obtained from `step_meta` on a normal,
    /// uncancelled cold prefill (activated ONLY after normal turn completion; `None` for partial
    /// restores, cancelled turns, or non-plain-greedy configurations; zero logits saved).
    pub verified_cold_first_tok: Option<u32>,
}

impl MuseGlimmerSwaCheckpoint {
    /// Computes the exact SWA ring window length (`<= 2048 + min(128, slack)`) saved for `snap_pos`.
    #[inline]
    pub fn compute_win_rows(snap_pos: usize, swa_ring_cap: usize) -> usize {
        let slack = swa_ring_cap.saturating_sub(MG_SWA_WINDOW_SSOT);
        snap_pos.min(MG_SWA_WINDOW_SSOT + slack.min(MG_SWA_CKPT_MAX_SLACK_1522_SSOT))
    }

    /// Returns `(start_slot, first_rows, second_rows)` describing the `<= 2` contiguous physical
    /// spans in `[0..swa_ring_cap)` covering logical rows `[snap_pos - win_rows .. snap_pos)`.
    #[inline]
    pub fn physical_ring_spans(
        snap_pos: usize,
        win_rows: usize,
        swa_ring_cap: usize,
    ) -> (usize, usize, usize) {
        if win_rows == 0 || swa_ring_cap == 0 || win_rows > snap_pos {
            return (0, 0, 0);
        }
        let start_slot = (snap_pos - win_rows) % swa_ring_cap;
        let first_rows = (swa_ring_cap - start_slot).min(win_rows);
        let second_rows = win_rows - first_rows;
        (start_slot, first_rows, second_rows)
    }

    /// Evaluates Lean 4 SSOT `mg_swa_ckpt_match_plan_ir` against `new_prompt` and live GPU state.
    pub fn plan_match(
        &self,
        new_prompt_ids: &[u32],
        global_valid_prefix: usize,
        gpu_full_cap: usize,
        engine_swa_ring_cap: usize,
        df2_enabled: bool,
        basin_enabled: bool,
    ) -> usize {
        let lcp = longest_common_prefix_len(&self.prompt_ids, new_prompt_ids);
        // Reserve at least 1 trailing token for prefill so fresh logits are computed cleanly.
        let capped_lcp = if lcp >= new_prompt_ids.len() {
            new_prompt_ids.len().saturating_sub(1)
        } else {
            lcp
        };
        mg_swa_ckpt_match_plan_ir(
            self.snap_pos as u64,
            new_prompt_ids.len() as u64,
            capped_lcp as u64,
            global_valid_prefix as u64,
            gpu_full_cap as u64,
            self.swa_ring_cap as u64,
            engine_swa_ring_cap as u64,
            self.win_rows as u64,
            self.df2_ctx_len.unwrap_or(0) as u64,
            self.df2_ctx_len.is_some(),
            df2_enabled,
            basin_enabled,
        ) as usize
    }

    /// Issue `#1536`: Evaluates Lean 4 SSOT `mg_swa_ckpt_exact_match_plan_1536_ir` for an exact
    /// full-prompt match (`snap_pos == new_prompt_ids.len() == lcp`) carrying a verified cold first
    /// greedy token ID. Returns `Some((N, first_tok))` iff ALL fail-closed invariants hold.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_exact_match(
        &self,
        new_prompt_ids: &[u32],
        global_valid_prefix: usize,
        gpu_full_cap: usize,
        engine_swa_ring_cap: usize,
        max_new: usize,
        df2_enabled: bool,
        basin_enabled: bool,
        is_plain_greedy_eligible: bool,
    ) -> Option<(usize, u32)> {
        let first_tok = self.verified_cold_first_tok?;
        if self.prompt_ids.len() != new_prompt_ids.len() {
            return None;
        }
        let lcp = longest_common_prefix_len(&self.prompt_ids, new_prompt_ids);
        let plan = mg_swa_ckpt_exact_match_plan_1536_ir(
            self.snap_pos as u64,
            new_prompt_ids.len() as u64,
            lcp as u64,
            global_valid_prefix as u64,
            gpu_full_cap as u64,
            self.swa_ring_cap as u64,
            engine_swa_ring_cap as u64,
            self.win_rows as u64,
            self.df2_ctx_len.unwrap_or(0) as u64,
            self.df2_active_rows as u64,
            max_new as u64,
            self.df2_ctx_len.is_some(),
            df2_enabled,
            basin_enabled,
            true,
            is_plain_greedy_eligible,
        ) as usize;
        if plan == new_prompt_ids.len() && plan > 0 {
            Some((plan, first_tok))
        } else {
            None
        }
    }
}

/// Issue `#1535`: Read-only selection returned by `plan_restore` so promotion into `ckpt_shared`
/// is deferred until AFTER the new `latest` checkpoint has been saved cleanly.
#[derive(Clone)]
pub struct SwaMatchSelection {
    pub lcp: usize,
    pub ckpt: MuseGlimmerSwaCheckpoint,
    pub matched_latest: bool,
    pub shared_was_valid: bool,
    pub old_shared_snap_pos: usize,
    pub old_latest_snap_pos: usize,
}

#[inline]
pub fn longest_common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Opt-in 2-slot (`ckpt_latest` / `ckpt_shared`) Host-RAM SWA-only checkpoint pool (`#1522`).
/// Default `max_slots = 0` disables all snapshot & restore work (`0 B` RAM, `0 B` VRAM).
#[derive(Default)]
pub struct MgSwaCheckpointPool {
    max_slots: usize,
    ckpt_latest: Option<MuseGlimmerSwaCheckpoint>,
    ckpt_shared: Option<MuseGlimmerSwaCheckpoint>,
}

impl MgSwaCheckpointPool {
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.min(MG_SWA_CKPT_MAX_SLOTS_1522_SSOT),
            ckpt_latest: None,
            ckpt_shared: None,
        }
    }

    #[inline]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn clear(&mut self) {
        self.ckpt_latest = None;
        self.ckpt_shared = None;
    }

    /// Selects the highest-`lcp` valid checkpoint across `ckpt_latest` and `ckpt_shared`.
    /// When `ckpt_latest` hits and `max_slots >= 2`, promotes it to `ckpt_shared` via `O(1)`
    /// `Arc::clone` (zero slab copy).
    pub fn match_and_promote(
        &mut self,
        new_prompt_ids: &[u32],
        global_valid_prefix: usize,
        gpu_full_cap: usize,
        engine_swa_ring_cap: usize,
        df2_enabled: bool,
        basin_enabled: bool,
    ) -> Option<(usize, MuseGlimmerSwaCheckpoint)> {
        if self.max_slots == 0 || basin_enabled {
            return None;
        }
        let latest_lcp = self.ckpt_latest.as_ref().map_or(0, |c| {
            c.plan_match(
                new_prompt_ids,
                global_valid_prefix,
                gpu_full_cap,
                engine_swa_ring_cap,
                df2_enabled,
                basin_enabled,
            )
        });
        let shared_lcp = self.ckpt_shared.as_ref().map_or(0, |c| {
            c.plan_match(
                new_prompt_ids,
                global_valid_prefix,
                gpu_full_cap,
                engine_swa_ring_cap,
                df2_enabled,
                basin_enabled,
            )
        });
        if latest_lcp == 0 && shared_lcp == 0 {
            return None;
        }
        if latest_lcp >= shared_lcp {
            let ckpt = self.ckpt_latest.clone()?;
            if self.max_slots >= 2 {
                // O(1) Arc slab promotion to shared root slot!
                self.ckpt_shared = Some(ckpt.clone());
            }
            Some((latest_lcp, ckpt))
        } else {
            let ckpt = self.ckpt_shared.clone()?;
            Some((shared_lcp, ckpt))
        }
    }

    /// Issue `#1535`: Pure read-only lookup separating the restored checkpoint (`RX`) from the
    /// retained `ckpt_shared` (`R`). Does NOT mutate pool slots during lookup so restore/prefill/save
    /// failures never expose partial promotions.
    pub fn plan_restore(
        &self,
        new_prompt_ids: &[u32],
        global_valid_prefix: usize,
        gpu_full_cap: usize,
        engine_swa_ring_cap: usize,
        df2_enabled: bool,
        basin_enabled: bool,
    ) -> Option<SwaMatchSelection> {
        if self.max_slots == 0 || basin_enabled {
            return None;
        }
        let latest_lcp = self.ckpt_latest.as_ref().map_or(0, |c| {
            c.plan_match(
                new_prompt_ids,
                global_valid_prefix,
                gpu_full_cap,
                engine_swa_ring_cap,
                df2_enabled,
                basin_enabled,
            )
        });
        let shared_lcp = self.ckpt_shared.as_ref().map_or(0, |c| {
            c.plan_match(
                new_prompt_ids,
                global_valid_prefix,
                gpu_full_cap,
                engine_swa_ring_cap,
                df2_enabled,
                basin_enabled,
            )
        });
        if latest_lcp == 0 && shared_lcp == 0 {
            return None;
        }
        let old_shared_snap_pos = self.ckpt_shared.as_ref().map_or(0, |c| c.snap_pos);
        let old_latest_snap_pos = self.ckpt_latest.as_ref().map_or(0, |c| c.snap_pos);
        if latest_lcp >= shared_lcp {
            let ckpt = self.ckpt_latest.clone()?;
            Some(SwaMatchSelection {
                lcp: latest_lcp,
                ckpt,
                matched_latest: true,
                shared_was_valid: shared_lcp > 0,
                old_shared_snap_pos,
                old_latest_snap_pos,
            })
        } else {
            let ckpt = self.ckpt_shared.clone()?;
            Some(SwaMatchSelection {
                lcp: shared_lcp,
                ckpt,
                matched_latest: false,
                shared_was_valid: true,
                old_shared_snap_pos,
                old_latest_snap_pos,
            })
        }
    }

    /// Issue `#1535`: Atomically updates `ckpt_shared` and `ckpt_latest` ONLY after `new_ckpt`
    /// has been snapshotted cleanly. When `retain_shared_enabled` is true and Lean 4 SSOT
    /// `mg_swa_ckpt_retain_shared_after_save_1535_ir` approves, keeps existing `ckpt_shared` (`R`)
    /// instead of promoting `old_latest` (`RX`) because `new_ckpt` (`RXY`) already covers rewind
    /// back to `RX`.
    pub fn commit_after_save(
        &mut self,
        new_ckpt: MuseGlimmerSwaCheckpoint,
        restore_sel: Option<&SwaMatchSelection>,
        engine_swa_ring_cap: usize,
        df2_enabled: bool,
        basin_enabled: bool,
        retain_shared_enabled: bool,
    ) {
        if self.max_slots == 0 {
            return;
        }
        if let Some(sel) = restore_sel {
            if sel.matched_latest && self.max_slots >= 2 {
                let retain_shared = retain_shared_enabled
                    && self.ckpt_shared.is_some()
                    && mg_swa_ckpt_retain_shared_after_save_1535_ir(
                        self.max_slots as u64,
                        sel.old_shared_snap_pos as u64,
                        sel.old_latest_snap_pos as u64,
                        sel.lcp as u64,
                        new_ckpt.snap_pos as u64,
                        new_ckpt.swa_ring_cap as u64,
                        engine_swa_ring_cap as u64,
                        new_ckpt.win_rows as u64,
                        new_ckpt.df2_ctx_len.unwrap_or(0) as u64,
                        sel.shared_was_valid,
                        new_ckpt.df2_ctx_len.is_some(),
                        df2_enabled,
                        basin_enabled,
                    );
                if !retain_shared {
                    // Standard `#1522` O(1) Arc slab promotion to shared slot.
                    self.ckpt_shared = Some(sel.ckpt.clone());
                }
            }
        }
        self.ckpt_latest = Some(new_ckpt);
    }

    /// Issue `#1536`: Pure read-only lookup for an exact full-prompt match carrying a verified
    /// cold first greedy token ID (`ckpt_latest` checked first, then `ckpt_shared`).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_exact_match(
        &self,
        new_prompt_ids: &[u32],
        global_valid_prefix: usize,
        gpu_full_cap: usize,
        engine_swa_ring_cap: usize,
        max_new: usize,
        df2_enabled: bool,
        basin_enabled: bool,
        is_plain_greedy_eligible: bool,
    ) -> Option<(usize, u32, MuseGlimmerSwaCheckpoint)> {
        if self.max_slots == 0 || basin_enabled || !is_plain_greedy_eligible {
            return None;
        }
        for ckpt in [&self.ckpt_latest, &self.ckpt_shared].into_iter().flatten() {
            if let Some((n, first_tok)) = ckpt.plan_exact_match(
                new_prompt_ids,
                global_valid_prefix,
                gpu_full_cap,
                engine_swa_ring_cap,
                max_new,
                df2_enabled,
                basin_enabled,
                is_plain_greedy_eligible,
            ) {
                return Some((n, first_tok, ckpt.clone()));
            }
        }
        None
    }

    /// Issue `#1536`: Activates `verified_cold_first_tok` on `ckpt_latest` ONLY after a normal,
    /// uncancelled cold prefill turn completes cleanly (never exposes partial/cancelled state).
    pub fn activate_verified_cold_first_tok(&mut self, prompt_ids: &[u32], first_tok: u32) {
        if let Some(ref mut latest) = self.ckpt_latest {
            if latest.prompt_ids == prompt_ids {
                latest.verified_cold_first_tok = Some(first_tok);
            }
        }
    }

    /// Returns `(shared_snap_pos, latest_snap_pos)` for diagnostics and testing.
    pub fn slot_snap_positions(&self) -> (Option<usize>, Option<usize>) {
        (
            self.ckpt_shared.as_ref().map(|c| c.snap_pos),
            self.ckpt_latest.as_ref().map(|c| c.snap_pos),
        )
    }

    /// Records the post-prefill SWA-only checkpoint into `ckpt_latest`.
    pub fn record_latest(&mut self, ckpt: MuseGlimmerSwaCheckpoint) {
        if self.max_slots == 0 {
            return;
        }
        self.ckpt_latest = Some(ckpt);
    }

    #[cfg(test)]
    pub fn has_shared_arc_eq_latest(&self) -> bool {
        match (&self.ckpt_latest, &self.ckpt_shared) {
            (Some(a), Some(b)) => Arc::ptr_eq(&a.payload, &b.payload),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_spec::{
        MG_SWA_CKPT_DF2_SLACK_1522_SSOT, MG_SWA_CKPT_RAW_BYTES_DEFAULT_1522_SSOT,
        MG_SWA_CKPT_WIN_ROWS_DEFAULT_1522_SSOT,
    };

    fn fake_ckpt(prompt: Vec<u32>, ring_cap: usize, df2: bool) -> MuseGlimmerSwaCheckpoint {
        let snap_pos = prompt.len();
        let win_rows = MuseGlimmerSwaCheckpoint::compute_win_rows(snap_pos, ring_cap);
        MuseGlimmerSwaCheckpoint {
            prompt_ids: prompt,
            snap_pos,
            swa_ring_cap: ring_cap,
            win_rows,
            df2_ctx_len: if df2 { Some(snap_pos) } else { None },
            df2_active_rows: if df2 { snap_pos.min(2112) } else { 0 },
            compressed: false,
            raw_bytes: MG_SWA_CKPT_RAW_BYTES_DEFAULT_1522_SSOT,
            stored_bytes: 16,
            payload: Arc::new(vec![0u8; 16]),
            verified_cold_first_tok: None,
        }
    }

    #[test]
    fn red_green_1522_two_slot_arc_promotion_and_fail_closed_guards() {
        assert_eq!(
            MuseGlimmerSwaCheckpoint::compute_win_rows(16_385, 2560),
            MG_SWA_CKPT_WIN_ROWS_DEFAULT_1522_SSOT
        );
        assert_eq!(MG_SWA_CKPT_RAW_BYTES_DEFAULT_1522_SSOT, 86_900_736);

        // 1. Default max_slots = 0 is strictly disabled (fail-closed)
        let mut off_pool = MgSwaCheckpointPool::new(0);
        let p1: Vec<u32> = (1..=16_385).collect();
        off_pool.record_latest(fake_ckpt(p1.clone(), 2560, false));
        let mut p2 = p1.clone();
        p2.extend(90001..=90200);
        assert!(off_pool
            .match_and_promote(&p2, 16_385, 32_768, 2560, false, false)
            .is_none());

        // 2. 2-slot pool: Turn 1 saves latest -> Turn 2 hits latest & promotes O(1) Arc to shared
        let mut pool = MgSwaCheckpointPool::new(2);
        pool.record_latest(fake_ckpt(p1.clone(), 2560, true));
        let (lcp2, ckpt2) = pool
            .match_and_promote(&p2, 16_385, 32_768, 2560, true, false)
            .expect("Turn 2 must hit ckpt_latest");
        assert_eq!(lcp2, 16_385);
        assert!(
            pool.has_shared_arc_eq_latest(),
            "promotion must share Arc in O(1)"
        );
        assert_eq!(ckpt2.snap_pos, 16_385);

        // Turn 2 finishes prefill and updates latest; Turn 3 branches from Turn 1 -> hits ckpt_shared!
        pool.record_latest(fake_ckpt(p2.clone(), 2560, true));
        let mut p3_branch = p1.clone();
        p3_branch.extend_from_slice(&[88881, 88882, 88883]);
        let (lcp3, ckpt3) = pool
            .match_and_promote(&p3_branch, 16_385, 32_768, 2560, true, false)
            .expect("Turn 3 branch must hit ckpt_shared");
        assert_eq!(lcp3, 16_385);
        assert_eq!(ckpt3.snap_pos, 16_385);

        // 3. Fail-closed negative controls (Gate 5):
        // (a) BasinKV active -> reject
        assert!(pool
            .match_and_promote(&p3_branch, 16_385, 32_768, 2560, true, true)
            .is_none());
        // (b) Global KV overwritten (global_valid_prefix < lcp) -> reject
        assert!(pool
            .match_and_promote(&p3_branch, 16_384, 32_768, 2560, true, false)
            .is_none());
        // (c) gpu_full_cap exceeded -> reject
        assert!(pool
            .match_and_promote(&p3_branch, 16_385, 16_384, 2560, true, false)
            .is_none());
        // (d) swa_ring_cap mismatch -> reject
        assert!(pool
            .match_and_promote(&p3_branch, 16_385, 32_768, 4096, true, false)
            .is_none());
        // (e) DFlash-2 presence mismatch -> reject
        assert!(pool
            .match_and_promote(&p3_branch, 16_385, 32_768, 2560, false, false)
            .is_none());
        // (f) DFlash-2 slack > 64 -> reject (65 > 64), while 64 -> accept!
        let mut p_slack65 = p1[..16_385 - (MG_SWA_CKPT_DF2_SLACK_1522_SSOT + 1)].to_vec();
        p_slack65.push(77777);
        assert!(pool
            .match_and_promote(&p_slack65, 16_385, 32_768, 2560, true, false)
            .is_none());
        let mut p_slack64 = p1[..16_385 - MG_SWA_CKPT_DF2_SLACK_1522_SSOT].to_vec();
        p_slack64.push(77778);
        let (lcp64, _) = pool
            .match_and_promote(&p_slack64, 16_385, 32_768, 2560, true, false)
            .expect("DF2 slack == 64 must be accepted");
        assert_eq!(lcp64, 16_385 - MG_SWA_CKPT_DF2_SLACK_1522_SSOT);
    }

    #[test]
    fn physical_ring_spans_cover_wrapped_window_exactly() {
        let (s, f, sec) = MuseGlimmerSwaCheckpoint::physical_ring_spans(16_385, 2176, 2560);
        assert_eq!(f + sec, 2176);
        assert_eq!(s, (16_385 - 2176) % 2560);
        // Every logical position p in [16385 - 2176 .. 16385) lands in [s..s+f) U [0..sec)
        let mut visited = vec![false; 2560];
        for i in 0..f {
            visited[s + i] = true;
        }
        for slot in visited.iter_mut().take(sec) {
            *slot = true;
        }
        for p in (16_385 - 2176)..16_385 {
            assert!(visited[p % 2560], "missing logical row {p}");
        }
    }

    #[test]
    fn red_green_1535_retain_shared_across_short_append_and_boundaries() {
        let r: Vec<u32> = (1..=16_384).collect();
        let mut rx = r.clone();
        rx.extend(100_001..=100_256); // X = 256
        let mut rxy = rx.clone();
        rxy.extend(200_001..=200_032); // Y = 32
        let mut rz = r.clone();
        rz.extend(300_001..=300_064); // Z = 64 (diverges from X at token 0)

        // Arm A (`retain_shared_enabled = false`): Turn 3 overwrites shared R with RX -> Turn 4 RZ misses!
        let mut pool_a = MgSwaCheckpointPool::new(2);
        pool_a.commit_after_save(
            fake_ckpt(r.clone(), 4096, true),
            None,
            4096,
            true,
            false,
            false,
        );
        let sel2a = pool_a
            .plan_restore(&rx, 16_384, 32_768, 4096, true, false)
            .unwrap();
        assert_eq!(sel2a.lcp, 16_384);
        pool_a.commit_after_save(
            fake_ckpt(rx.clone(), 4096, true),
            Some(&sel2a),
            4096,
            true,
            false,
            false,
        );
        let sel3a = pool_a
            .plan_restore(&rxy, 16_640, 32_768, 4096, true, false)
            .unwrap();
        assert_eq!(sel3a.lcp, 16_640);
        pool_a.commit_after_save(
            fake_ckpt(rxy.clone(), 4096, true),
            Some(&sel3a),
            4096,
            true,
            false,
            false,
        );
        assert_eq!(pool_a.slot_snap_positions(), (Some(16_640), Some(16_672)));
        assert!(pool_a
            .plan_restore(&rz, 16_672, 32_768, 4096, true, false)
            .is_none());

        // Arm B (`retain_shared_enabled = true`): Turn 3 restores RX, retains shared R, saves RXY -> Turn 4 RZ hits R!
        let mut pool_b = MgSwaCheckpointPool::new(2);
        pool_b.commit_after_save(
            fake_ckpt(r.clone(), 4096, true),
            None,
            4096,
            true,
            false,
            true,
        );
        let sel2b = pool_b
            .plan_restore(&rx, 16_384, 32_768, 4096, true, false)
            .unwrap();
        pool_b.commit_after_save(
            fake_ckpt(rx.clone(), 4096, true),
            Some(&sel2b),
            4096,
            true,
            false,
            true,
        );
        assert_eq!(pool_b.slot_snap_positions(), (Some(16_384), Some(16_640)));
        let sel3b = pool_b
            .plan_restore(&rxy, 16_640, 32_768, 4096, true, false)
            .unwrap();
        assert_eq!(sel3b.lcp, 16_640);
        // Save failure simulation: if commit_after_save is NOT called, pool stays completely unmodified!
        assert_eq!(pool_b.slot_snap_positions(), (Some(16_384), Some(16_640)));
        // Save succeeds -> retains R (16_384) in shared, stores RXY (16_672) in latest!
        pool_b.commit_after_save(
            fake_ckpt(rxy.clone(), 4096, true),
            Some(&sel3b),
            4096,
            true,
            false,
            true,
        );
        assert_eq!(pool_b.slot_snap_positions(), (Some(16_384), Some(16_672)));
        // Turn 4 RZ hits R = 16_384 (64-row tail prefill instead of 16,448 cold)!
        let sel4b = pool_b
            .plan_restore(&rz, 16_672, 32_768, 4096, true, false)
            .unwrap();
        assert_eq!(sel4b.lcp, 16_384);
        assert!(!sel4b.matched_latest);
        // Also RX + Z' can still rewind from RXY (32 <= 64)!
        let mut rx_branch = rx.clone();
        rx_branch.push(999_999);
        let sel_rx = pool_b
            .plan_restore(&rx_branch, 16_672, 32_768, 4096, true, false)
            .unwrap();
        assert_eq!(sel_rx.lcp, 16_640);

        // Exact boundaries: DF2 ON 64 (retain) vs 65 (promote); DF2 OFF 128 (retain) vs 129 (promote)
        for &(df2, y_len, expect_retain) in &[
            (true, 64usize, true),
            (true, 65, false),
            (false, 128, true),
            (false, 129, false),
        ] {
            let mut p = MgSwaCheckpointPool::new(2);
            p.commit_after_save(
                fake_ckpt(r.clone(), 4096, df2),
                None,
                4096,
                df2,
                false,
                true,
            );
            let s2 = p
                .plan_restore(&rx, 16_384, 32_768, 4096, df2, false)
                .unwrap();
            p.commit_after_save(
                fake_ckpt(rx.clone(), 4096, df2),
                Some(&s2),
                4096,
                df2,
                false,
                true,
            );
            let mut rxy_b = rx.clone();
            rxy_b.extend((400_000u32..).take(y_len));
            let s3 = p
                .plan_restore(&rxy_b, 16_640, 32_768, 4096, df2, false)
                .unwrap();
            p.commit_after_save(
                fake_ckpt(rxy_b, 4096, df2),
                Some(&s3),
                4096,
                df2,
                false,
                true,
            );
            let expected_shared = if expect_retain {
                Some(16_384)
            } else {
                Some(16_640)
            };
            assert_eq!(
                p.slot_snap_positions().0,
                expected_shared,
                "boundary df2={df2} y={y_len} failed"
            );
        }
    }

    #[test]
    fn red_green_1536_exact_match_reuse_and_negative_controls() {
        for &n in &[2048usize, 2049, 4096, 16_384] {
            let p: Vec<u32> = (10..10 + n as u32).collect();
            let mut pool = MgSwaCheckpointPool::new(1);
            pool.record_latest(fake_ckpt(p.clone(), 4096, true));
            // Before activation (e.g. cancelled/incomplete turn): MUST reject!
            assert!(pool
                .plan_exact_match(&p, n, 32_768, 4096, 16, true, false, true)
                .is_none());
            // Activate after normal cold turn completion:
            pool.activate_verified_cold_first_tok(&p, 4242);
            let (hit_n, tok, _) = pool
                .plan_exact_match(&p, n, 32_768, 4096, 16, true, false, true)
                .expect("exact match must hit after activation");
            assert_eq!(hit_n, n);
            assert_eq!(tok, 4242);

            // Negative controls (all MUST fail closed to None):
            // 1. 1-token tail diff
            let mut p_tail = p.clone();
            *p_tail.last_mut().unwrap() ^= 1;
            assert!(pool
                .plan_exact_match(&p_tail, n, 32_768, 4096, 16, true, false, true)
                .is_none());
            // 2. Global KV 1-row short (N - 1)
            assert!(pool
                .plan_exact_match(&p, n - 1, 32_768, 4096, 16, true, false, true)
                .is_none());
            // 3. max_new == 1
            assert!(pool
                .plan_exact_match(&p, n, 32_768, 4096, 1, true, false, true)
                .is_none());
            // 4. Non-plain-greedy (tools/budget/grammar/logprobs)
            assert!(pool
                .plan_exact_match(&p, n, 32_768, 4096, 16, true, false, false)
                .is_none());
            // 5. DF2 config change
            assert!(pool
                .plan_exact_match(&p, n, 32_768, 4096, 16, false, false, true)
                .is_none());
            // 6. BasinKV enabled
            assert!(pool
                .plan_exact_match(&p, n, 32_768, 4096, 16, true, true, true)
                .is_none());
        }
    }
}
