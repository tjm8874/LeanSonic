//! Issue `#1522`: Opt-in 2-Slot Host-RAM SWA-Only Ring Checkpoints for `Muse-Glimmer-1.5`
//! Long-Decode Branching / Retry Reuse (clean-room inspiration: `Niko1221/Strata#11759`, MIT).
//!
//! - Captures ONLY the 39 SWA layers' ring window (`<= 2,176` rows = `82.88 MiB` raw, `0 B` Global KV
//!   copied, `+0 B` GPU VRAM) + optional 5-layer DFlash-2 KV ring (`<= 41.25 MiB` raw).
//! - Maintains 2 slots (`ckpt_latest` / `ckpt_shared`) with `O(1)` `Arc<Vec<u8>>` promotion.
//! - Governed fail-closed by Lean 4 SSOT `mg_swa_ckpt_match_plan_ir`.

use std::sync::Arc;

use crate::generated_low_ir::mg_swa_ckpt_match_plan_ir;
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
}
