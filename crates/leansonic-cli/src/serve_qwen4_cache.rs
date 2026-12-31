//! `Q4SlotCacheManager` slot residency, NVMe park/restore, and prefix reuse (`serve_qwen4`).

use super::*;

impl Q4SlotCacheManager {
    pub fn new(
        n_slots: usize,
        park_budget_bytes: usize,
        kv_is_nvfp4: bool,
        kv_label: &str,
    ) -> Self {
        let env_val = std::env::var("LEANSONIC_GDN_REST_QUANT").ok();
        let gdn_mode_explicit = env_val.as_deref().is_some_and(|s| !s.trim().is_empty());
        let gdn_mode = GdnRestQuantMode::resolve_for_kv(env_val.as_deref(), kv_is_nvfp4);
        let max_ckpt_entries = n_slots.saturating_mul(4).max(8);
        let single_flight_enabled = std::env::var("LEANSONIC_SINGLE_FLIGHT_PREFIX")
            .ok()
            .as_deref()
            != Some("0");
        let single_flight_mode = SingleFlightPosMode::from_env();
        let two_stage_single_flight_min_gap =
            std::env::var("LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(4096);
        let bimodal_leader_swap_1075_enabled =
            std::env::var("LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP")
                .ok()
                .as_deref()
                != Some("0");
        let idle_ckpt_prefer_delta = std::env::var("LEANSONIC_IDLE_CKPT_PREFER_DELTA")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4096);
        let idle_multi_filter_1084_enabled = true;
        let ram_bypass_single_flight_delta_1112 =
            std::env::var("LEANSONIC_RAM_BYPASS_SINGLE_FLIGHT_DELTA")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(4096);
        let ram_bypass_defer_after_leader_1112 = std::env::var("LEANSONIC_RAM_BYPASS_DEFER_LEADER")
            .ok()
            .as_deref()
            != Some("0");
        let ram_bypass_allow_vmm_1112 = std::env::var("LEANSONIC_RAM_BYPASS_ALLOW_VMM")
            .ok()
            .as_deref()
            == Some("1");
        let live_tail_only_prefill_1207 = std::env::var("LEANSONIC_LIVE_TAIL_ONLY_PREFILL")
            .ok()
            .as_deref()
            == Some("1");
        Self {
            slots: StickySlotTable::new(n_slots),
            park_pool: PromptParkPool::new(park_budget_bytes),
            gdn_store: GdnPromptEndStore::new(max_ckpt_entries),
            edit_tracker: EditBoundaryTracker::default(),
            gdn_mode,
            gdn_mode_explicit,
            model_key: "qwen4-35b-a3b".to_string(),
            quant_mode: kv_label.to_string(),
            last_loop_passes: 1,
            ckpt_restores: 0,
            interior_ckpts_saved: 0,
            active_prefix_clones: 0,
            park_restores: 0,
            respell_hits: 0,
            park_pre_rejected: 0,
            park_skipped_non_fp32_1067: 0,
            park_skipped_unaligned_1067: 0,
            park_skipped_decoded_1113: 0,
            park_mode: PromptParkMode::Auto,
            is_integrated_gpu: false,
            disk_park: None,
            disk_park_evictions: 0,
            disk_park_restores: 0,
            disk_park_yields: 0,
            disk_park_oversized_skipped_1150: 0,
            single_flight_enabled,
            single_flight_mode,
            two_stage_single_flight_min_gap,
            bimodal_leader_swap_1075_enabled,
            bimodal_leader_swaps_1075: 0,
            bimodal_leader_swap_evals_1075: 0,
            bimodal_leader_swap_eval_ns_1075: 0,
            idle_ckpt_prefer_delta,
            idle_multi_filter_1084_enabled,
            active_vs_idle_ckpt_delta_1085: 4096,
            active_vs_idle_allow_vmm_1085: false,
            active_vs_idle_switches_1085: 0,
            disk_pop_before_park_1097_enabled: true,
            disk_pop_before_park_1097_hits: 0,
            disk_pop_before_park_1097_last_timings: (0.0, 0.0, 0.0, 0.0),
            ram_bypass_single_flight_delta_1112,
            ram_bypass_defer_after_leader_1112,
            ram_bypass_allow_vmm_1112,
            ram_bypass_single_flight_hits_1112: 0,
            slot_next_prompt_end_is_anchor: vec![true; n_slots.max(1)],
            slot_restored_ckpt_anchor: vec![None; n_slots.max(1)],
            slot_live_split_1193_provenance_max_b: vec![None; n_slots.max(1)],
            slot_live_split_1193_cold_max_b: vec![None; n_slots.max(1)],
            live_tail_only_prefill_1207,
            async_disk_restore_1670_enabled: true,
            async_disk_restore_dispatches_1670: 0,
            async_disk_restore_hits_1670: 0,
            #[cfg(test)]
            enable_spare_kv_reuse: true,
            #[cfg(test)]
            recp01_strategy: leansonic_core::qwen4_gpu::Q4Recp01Fp32Strategy::DirectUninit,
            #[cfg(test)]
            enable_disk_pre_read_filter_1059: true,
            #[cfg(test)]
            enable_auto_park_filter_1067: true,
            #[cfg(test)]
            enable_ram_pre_take_filter_1098: true,
            #[cfg(test)]
            enable_ram_exact_fallback_1132: true,
            #[cfg(test)]
            enable_auto_park_decoded_filter_1113: true,
            #[cfg(test)]
            enable_disk_oversized_parent_guard_1150: true,
            #[cfg(test)]
            peak_vram_used_bytes: 0,
        }
    }

    /// Attaches a bounded-RAM (`<= 32 MiB`) `StreamingDiskParkStore` with `#683` fail-closed
    /// Linux `tmpfs`/`ramfs` rejection (`#846`).
    pub fn attach_streaming_disk_park(
        &mut self,
        dir: impl AsRef<std::path::Path>,
        disk_budget_bytes: usize,
        allow_volatile_fs: bool,
    ) -> Result<(), String> {
        let store = StreamingDiskParkStore::open_checked(
            dir,
            disk_budget_bytes,
            MAX_EVICT_STAGING_BYTES,
            100,
            allow_volatile_fs,
        )?;
        self.disk_park = Some(store);
        Ok(())
    }

    /// Effective GDN checkpoint precision for `#1058` single-flight shared prefix publication.
    /// Honors explicit `LEANSONIC_GDN_REST_QUANT` overrides (never overriding user-forced INT8),
    /// while allowing Arm C (`AlignedPosAndExactFp32`) to publish the single shared boundary in
    /// `ExactFp32` so `#1032` `0-ULP` cloning succeeds under default FP16/INT8 KV as well.
    #[inline]
    pub fn single_flight_share_gdn_mode(&self) -> GdnRestQuantMode {
        if self.gdn_mode == GdnRestQuantMode::ExactFp32
            || (self.single_flight_mode == SingleFlightPosMode::AlignedPosAndExactFp32
                && !self.gdn_mode_explicit)
        {
            GdnRestQuantMode::ExactFp32
        } else {
            self.gdn_mode
        }
    }

    /// Read-only peek returning the longest immediately reusable prefix across `IdleCached`
    /// slots, `IdleCached` checkpoints, and (when enabled) live `Active` immutable prefixes (`#829`).
    pub fn peek_best_reuse_len(&self, prompt: &[u32], dec: Option<&dyn TokenByteDecoder>) -> usize {
        let mut best = self.slots.peek_idle_strict_reuse_len(prompt, dec);
        best = best.max(
            self.slots
                .peek_idle_checkpoint_reuse_len(prompt, &self.gdn_store),
        );
        if self.single_flight_enabled {
            if let Some((_, pos)) = self
                .slots
                .find_active_checkpoint_source(prompt, &self.gdn_store)
            {
                best = best.max(pos);
            }
        }
        if let Some(ref disk) = self.disk_park {
            best = best.max(disk.peek_longest_prefix_len(
                &self.model_key,
                &self.quant_mode,
                prompt,
                "",
                self.last_loop_passes,
            ));
        }
        best
    }

    /// Issue `#1058` + `#1070`: `#1032`-qualified variant of [`Self::peek_best_reuse_len`] that
    /// verifies `can_reuse_qwen4_prefix_zero_ulp_1032_ir` using each slot's effective (respelled)
    /// length and `slot_has_decode(slot_id)` on live `IdleCached` hits, as well as on checkpoint,
    /// active-clone, and disk candidates, matching acquire-time eligibility 1-to-1.
    pub fn peek_best_zero_ulp_reuse_len(
        &self,
        prompt: &[u32],
        max_b: u64,
        dec: Option<&dyn TokenByteDecoder>,
        slot_has_decode: impl Fn(usize) -> bool,
    ) -> usize {
        let plen = prompt.len() as u64;
        let allow_ckpt = |pos: usize, mode: GdnRestQuantMode| -> bool {
            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                plen,
                pos as u64,
                max_b,
                mode == GdnRestQuantMode::ExactFp32,
                false,
            )
        };
        let live_split_prov = &self.slot_live_split_1193_provenance_max_b;
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207;
        let mut best = self.slots.peek_idle_strict_reuse_len_filtered(
            prompt,
            dec,
            |slot_id, eff_len, reuse_len| {
                let prov_max_b = live_split_prov.get(slot_id).copied().flatten();
                let has_dec = slot_has_decode(slot_id);
                Self::can_reuse_live_zero_ulp_1193(eff_len, reuse_len, max_b, has_dec, prov_max_b)
                    || Self::can_reuse_live_tail_only_1207(
                        eff_len,
                        reuse_len,
                        max_b,
                        has_dec,
                        prov_max_b,
                        allow_tail_only_1207,
                    )
            },
        );
        best = best.max(self.slots.peek_idle_checkpoint_reuse_len_filtered(
            prompt,
            &self.gdn_store,
            allow_ckpt,
        ));
        if self.single_flight_enabled {
            if let Some((_, pos)) = self.slots.find_active_checkpoint_source_filtered(
                prompt,
                &self.gdn_store,
                allow_ckpt,
            ) {
                best = best.max(pos);
            }
        }
        if let Some(ref disk) = self.disk_park {
            let disk_pos = disk.peek_longest_prefix_len_filtered(
                &self.model_key,
                &self.quant_mode,
                prompt,
                "",
                self.last_loop_passes,
                |e| e.pure_prefill_verified,
            );
            if disk_pos > 0
                && leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                    true,
                    self.gdn_mode == GdnRestQuantMode::ExactFp32,
                    allow_ckpt(disk_pos, self.gdn_mode),
                )
            {
                best = best.max(disk_pos);
            }
        }
        best
    }

    /// Issue `#1112` + `#1132`: Read-only, non-destructive `PromptParkPool` RAM candidate peek
    /// matching `#1098` + `#1132` (`take_longest_prefix_respelled_matching_with_fallback_1132` +
    /// `should_take_parked_ram_entry_1098_ir` + `should_fallback_shorter_ram_exact_1132_ir` +
    /// `can_reuse_qwen4_prefix_zero_ulp_1032_ir`) 1-to-1 with zero mutation and zero buffer clone.
    pub fn peek_ram_zero_ulp_reuse_len(
        &self,
        prompt: &[u32],
        max_b: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> usize {
        if self.park_pool.budget_bytes() == 0 {
            return 0;
        }
        let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
        #[cfg(test)]
        let use_fallback_1132 = self.enable_ram_exact_fallback_1132;
        #[cfg(not(test))]
        let use_fallback_1132 = true;
        self.park_pool
            .peek_longest_prefix_respelled_matching_with_fallback_1132(
                &self.model_key,
                &self.quant_mode,
                Some(cur_loops),
                prompt,
                dec,
                |entry, eff_len| {
                    let zero_ulp_1032 =
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            entry.tokens.len() as u64,
                            max_b,
                            gdn_is_exact_fp32,
                            !entry.pure_prefill_verified,
                        );
                    leansonic_core::generated_low_ir::should_take_parked_ram_entry_1098_ir(
                        entry.pure_prefill_verified,
                        entry.gdn_exact_fp32,
                        gdn_is_exact_fp32,
                        true,
                        zero_ulp_1032,
                    )
                },
                |entry, eff_len| {
                    if !use_fallback_1132 {
                        return false;
                    }
                    let zero_ulp_1032 =
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            entry.tokens.len() as u64,
                            max_b,
                            gdn_is_exact_fp32,
                            !entry.pure_prefill_verified,
                        );
                    leansonic_core::generated_low_ir::should_fallback_shorter_ram_exact_1132_ir(
                        entry.pure_prefill_verified,
                        entry.gdn_exact_fp32,
                        gdn_is_exact_fp32,
                        true,
                        zero_ulp_1032,
                    )
                },
            )
            .unwrap_or(0)
    }

    /// Issue `#1466`: Non-destructive read-only peek of the longest `#1032` + `#1113` eligible
    /// NVMe `StreamingDiskParkStore` snapshot (exact ID or BPE-respelled) with zero I/O and zero
    /// pool/LRU mutation. Returns `0` immediately when no NVMe disk store is attached.
    pub fn peek_disk_zero_ulp_reuse_len(
        &self,
        prompt: &[u32],
        max_b: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> usize {
        let Some(ref disk) = self.disk_park else {
            return 0;
        };
        let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
        #[cfg(test)]
        let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
        #[cfg(not(test))]
        let use_pre_filter_1059 = true;
        disk.peek_longest_prefix_respelled_eligible_len(
            &self.model_key,
            &self.quant_mode,
            prompt,
            "",
            cur_loops,
            dec,
            |e| e.pure_prefill_verified,
            |reuse_len, eff_len| {
                !use_pre_filter_1059
                    || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                        true,
                        gdn_is_exact_fp32,
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            gdn_is_exact_fp32,
                            false,
                        ),
                    )
            },
        )
    }

    /// Issue `#1466`: Non-destructive tier comparison (`ram_len`, `disk_len`, `prefer_disk`) backed
    /// by Lean 4 `should_prefer_disk_park_over_ram_1466_ir`. Zero overhead on RAM-only configs
    /// (`disk_park.is_none()` -> `(0, 0, false)` without scanning RAM twice).
    pub fn plan_park_tier_before_take_1466(
        &self,
        prompt: &[u32],
        max_b: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> (usize, usize, bool) {
        if self.disk_park.is_none() {
            return (0, 0, false);
        }
        let disk_len = self.peek_disk_zero_ulp_reuse_len(prompt, max_b, cur_loops, dec);
        if disk_len == 0 {
            return (0, 0, false);
        }
        let ram_len = self.peek_ram_zero_ulp_reuse_len(prompt, max_b, cur_loops, dec);
        let prefer_disk =
            leansonic_core::generated_low_ir::should_prefer_disk_park_over_ram_1466_ir(
                disk_len as u64,
                ram_len as u64,
            );
        (ram_len, disk_len, prefer_disk)
    }

    pub(super) fn take_ram_candidate_1098_1132(
        &mut self,
        prompt: &[u32],
        max_b_pf: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Option<(
        leansonic_core::sticky_slot::ParkedPromptEntry,
        Option<Vec<u32>>,
    )> {
        if self.park_pool.budget_bytes() == 0 {
            return None;
        }
        #[cfg(test)]
        let use_pre_take_1098 = self.enable_ram_pre_take_filter_1098;
        #[cfg(not(test))]
        let use_pre_take_1098 = true;
        if use_pre_take_1098 {
            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            #[cfg(test)]
            let use_fallback_1132 = self.enable_ram_exact_fallback_1132;
            #[cfg(not(test))]
            let use_fallback_1132 = true;
            self.park_pool
                .take_longest_prefix_respelled_matching_with_fallback_1132(
                    &self.model_key,
                    &self.quant_mode,
                    Some(cur_loops),
                    prompt,
                    dec,
                    |entry, eff_len| {
                        let zero_ulp_1032 =
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                eff_len as u64,
                                entry.tokens.len() as u64,
                                max_b_pf,
                                gdn_is_exact_fp32,
                                !entry.pure_prefill_verified,
                            );
                        leansonic_core::generated_low_ir::should_take_parked_ram_entry_1098_ir(
                            entry.pure_prefill_verified,
                            entry.gdn_exact_fp32,
                            gdn_is_exact_fp32,
                            true,
                            zero_ulp_1032,
                        )
                    },
                    |entry, eff_len| {
                        if !use_fallback_1132 {
                            return false;
                        }
                        let zero_ulp_1032 =
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                eff_len as u64,
                                entry.tokens.len() as u64,
                                max_b_pf,
                                gdn_is_exact_fp32,
                                !entry.pure_prefill_verified,
                            );
                        leansonic_core::generated_low_ir::should_fallback_shorter_ram_exact_1132_ir(
                            entry.pure_prefill_verified,
                            entry.gdn_exact_fp32,
                            gdn_is_exact_fp32,
                            true,
                            zero_ulp_1032,
                        )
                    },
                )
        } else {
            self.park_pool.take_longest_prefix_respelled_matching(
                &self.model_key,
                &self.quant_mode,
                Some(cur_loops),
                prompt,
                dec,
            )
        }
    }

    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn acquire_best_park_or_disk_snapshot_no_gpu_1466(
        &mut self,
        prompt: &[u32],
        max_b_pf: u64,
        cur_loops: u32,
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Result<
        Option<(
            usize,
            leansonic_core::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
            bool,
        )>,
        String,
    > {
        let (ram_peek_len, _disk_peek_len, prefer_disk) =
            self.plan_park_tier_before_take_1466(prompt, max_b_pf, cur_loops, dec);
        if !prefer_disk {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                return Ok(Some((expected_len, entry.snapshot, eff_park, false)));
            }
        }
        if let Some(ref mut disk) = self.disk_park {
            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
            if let Ok(Some((expected_len, snap, eff_disk))) = disk
                .restore_longest_prefix_respelled_matching_with_post_filter(
                    &self.model_key,
                    &self.quant_mode,
                    prompt,
                    "",
                    cur_loops,
                    dec,
                    |e| e.pure_prefill_verified,
                    |reuse_len, eff_len| {
                        !use_pre_filter_1059
                            || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                                true,
                                gdn_is_exact_fp32,
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len as u64,
                                    reuse_len as u64,
                                    max_b_pf,
                                    gdn_is_exact_fp32,
                                    false,
                                ),
                            )
                    },
                )
            {
                return Ok(Some((expected_len, snap, eff_disk, true)));
            }
        }
        if leansonic_core::generated_low_ir::should_fallback_ram_after_disk_fail_1466_ir(
            prefer_disk,
            false,
            ram_peek_len as u64,
        ) {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                return Ok(Some((expected_len, entry.snapshot, eff_park, false)));
            }
        }
        Ok(None)
    }

    pub(super) fn handle_evicted_slot(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        evicted: Option<EvictedSlot>,
        cur_loops: u32,
    ) {
        self.handle_evicted_slot_with_yield(gpu, slot, evicted, cur_loops, |_| Ok(()));
    }

    pub(crate) fn handle_evicted_slot_with_yield(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        evicted: Option<EvictedSlot>,
        cur_loops: u32,
        mut on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) {
        if let Some(ev) = evicted {
            // Issue #966: Snapshot outgoing slot's valid GDN checkpoint lengths BEFORE purging
            // so both RAM (`PromptParkPool`) and NVMe (`StreamingDiskParkStore`) tiers can reclaim
            // superseded <=25% tail-rewritten snapshots of the same session before LRU eviction.
            let ev_ckpts = self
                .gdn_store
                .checkpoint_lens_for_slot(ev.slot_id, &ev.tokens);
            self.gdn_store.purge_slot(ev.slot_id);
            if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(ev.slot_id) {
                *restored = None;
            }
            let can_park_any = self.park_pool.budget_bytes() > 0 || self.disk_park.is_some();
            if ev.should_park && can_park_any && gpu.slot_pos(ev.slot_id) == ev.tokens.len() {
                // Issue #1067: Under `PromptParkMode::Auto`, skip D2H / RAM / NVMe parking before
                // capacity classification, `drop_superseded`, buffer allocation, or GPU readback
                // whenever Lean 4 `can_auto_park_zero_ulp_1067_ir` proves no future prompt can
                // ever restore this snapshot with `0-ULP` under `#1032`.
                let auto_park_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_filter_1067
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                let auto_park_decoded_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_decoded_filter_1113
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                if auto_park_filter_on && self.park_mode == PromptParkMode::Auto {
                    let is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                    let pure_prefill_verified =
                        !auto_park_decoded_filter_on || !gpu.slot_has_decode_tokens(ev.slot_id);
                    if !leansonic_core::generated_low_ir::can_auto_park_zero_ulp_1113_ir(
                        ev.tokens.len() as u64,
                        is_exact_fp32,
                        pure_prefill_verified,
                    ) {
                        if !leansonic_core::generated_low_ir::can_auto_park_zero_ulp_1067_ir(
                            ev.tokens.len() as u64,
                            is_exact_fp32,
                        ) {
                            if !is_exact_fp32 {
                                self.park_skipped_non_fp32_1067 += 1;
                            } else {
                                self.park_skipped_unaligned_1067 += 1;
                            }
                        } else {
                            self.park_skipped_decoded_1113 += 1;
                        }
                        self.park_pre_rejected += 1;
                        return;
                    }
                }
                let lb = gpu.park_slot_snapshot_lower_bound_bytes(ev.slot_id);
                let fit = self.park_pool.classify_lower_bound_fit(lb);
                let route = decide_prompt_park_route_for_device(
                    self.park_mode,
                    fit,
                    self.disk_park.is_some(),
                    self.is_integrated_gpu,
                );
                match route {
                    PromptParkRoute::Drop => {
                        self.park_pre_rejected += 1;
                    }
                    PromptParkRoute::StreamDisk => {
                        if let Some(ref mut disk) = self.disk_park {
                            let oversized_guard_1150_on = {
                                #[cfg(test)]
                                {
                                    self.enable_disk_oversized_parent_guard_1150
                                }
                                #[cfg(not(test))]
                                {
                                    true
                                }
                            };
                            if oversized_guard_1150_on {
                                let exact_disk_bytes =
                                    gpu.exact_stream_park_bytes(ev.slot_id, self.gdn_mode);
                                if !disk.can_fit_in_total_budget_1150(exact_disk_bytes) {
                                    self.disk_park_oversized_skipped_1150 += 1;
                                    self.park_pre_rejected += 1;
                                    return;
                                }
                            }
                            let key = PromptParkKey::from_tokens_with_loop(
                                &self.model_key,
                                &self.quant_mode,
                                &ev.tokens,
                                "",
                                cur_loops,
                            );
                            let _ = self
                                .park_pool
                                .drop_superseded_and_trim(&key, &ev.tokens, &ev_ckpts);
                            let _ = disk.drop_superseded(&key, &ev.tokens, &ev_ckpts);
                            if let Ok(rcpt) = gpu.stream_park_slot_to_disk(
                                ev.slot_id,
                                self.gdn_mode,
                                disk,
                                key,
                                ev.tokens,
                                &mut on_yield,
                            ) {
                                self.disk_park_evictions += 1;
                                self.disk_park_yields += rcpt.yield_count as u64;
                                self.slots.auto_parked_evictions += 1;
                            }
                        } else {
                            self.park_pre_rejected += 1;
                        }
                    }
                    PromptParkRoute::RamImage => {
                        #[cfg(test)]
                        let spare_kv_buf = if self.enable_spare_kv_reuse {
                            self.park_pool.take_spare_kv_buf()
                        } else {
                            None
                        };
                        #[cfg(not(test))]
                        let spare_kv_buf = self.park_pool.take_spare_kv_buf();
                        #[cfg(test)]
                        let park_res = gpu
                            .park_slot_snapshot_with_buf_strategy(
                                ev.slot_id,
                                self.gdn_mode,
                                spare_kv_buf,
                                self.recp01_strategy,
                            )
                            .map(|(s, _)| s);
                        #[cfg(not(test))]
                        let park_res = gpu.park_slot_snapshot_with_buf(
                            ev.slot_id,
                            self.gdn_mode,
                            spare_kv_buf,
                        );
                        if let Ok(snap) = park_res {
                            let key = PromptParkKey::from_tokens_with_loop(
                                &self.model_key,
                                &self.quant_mode,
                                &ev.tokens,
                                "",
                                cur_loops,
                            );
                            let pure_prefill_verified = !gpu.slot_has_decode_tokens(ev.slot_id);
                            let gdn_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                            if self.park_pool.park_with_checkpoints_and_provenance(
                                key.clone(),
                                ev.tokens.clone(),
                                snap,
                                &ev_ckpts,
                                pure_prefill_verified,
                                gdn_exact_fp32,
                            ) {
                                if let Some(ref mut disk) = self.disk_park {
                                    let _ = disk.drop_superseded(&key, &ev.tokens, &ev_ckpts);
                                }
                                self.slots.auto_parked_evictions += 1;
                            } else if self.park_mode == PromptParkMode::Auto {
                                // Exact snapshot exceeded RAM budget: rescue via StreamingDiskEvictor (`#846`).
                                // Issue #1150: Check exact NVMe total budget BEFORE `#966` `drop_superseded`.
                                if let Some(ref mut disk) = self.disk_park {
                                    let oversized_guard_1150_on = {
                                        #[cfg(test)]
                                        {
                                            self.enable_disk_oversized_parent_guard_1150
                                        }
                                        #[cfg(not(test))]
                                        {
                                            true
                                        }
                                    };
                                    let exact_disk_bytes =
                                        gpu.exact_stream_park_bytes(ev.slot_id, self.gdn_mode);
                                    if oversized_guard_1150_on
                                        && !disk.can_fit_in_total_budget_1150(exact_disk_bytes)
                                    {
                                        self.disk_park_oversized_skipped_1150 += 1;
                                        self.park_pre_rejected += 1;
                                    } else {
                                        let _ = disk.drop_superseded(&key, &ev.tokens, &ev_ckpts);
                                        if let Ok(rcpt) = gpu.stream_park_slot_to_disk(
                                            ev.slot_id,
                                            self.gdn_mode,
                                            disk,
                                            key,
                                            ev.tokens,
                                            &mut on_yield,
                                        ) {
                                            self.disk_park_evictions += 1;
                                            self.disk_park_yields += rcpt.yield_count as u64;
                                            self.slots.auto_parked_evictions += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            self.gdn_store.purge_slot(slot);
            if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(slot) {
                *restored = None;
            }
        }
    }

    /// Acquires a slot for `prompt` and prepares GPU state (`0-ULP` exact):
    /// 1. Exact in-place strict-prefix hit via `StickySlotTable` (`reuse_len > 0`, skip `reset`).
    /// 2. `<think>`-strip / turn-branch recovery via `GdnPromptEndStore` (`0 < T0 < prompt.len()`).
    /// 3. Eviction (with synchronous `gdn_store.purge_slot` + optional `PromptParkPool` park)
    ///    followed by `PromptParkPool::restore_longest_prefix` or cold `gpu.reset_slot`.
    #[cfg(test)]
    pub fn acquire_and_prepare(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        prompt: &[u32],
    ) -> Result<(usize, usize), String> {
        let (slot, reuse_len, _) = self.acquire_and_prepare_respelled(gpu, prompt, None)?;
        Ok((slot, reuse_len))
    }

    #[inline]
    pub(super) fn can_reuse_live_zero_ulp_1193(
        eff_len: usize,
        reuse_len: usize,
        max_b: u64,
        has_decode_tokens: bool,
        provenance_max_b: Option<usize>,
    ) -> bool {
        let base_ok = leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            eff_len as u64,
            reuse_len as u64,
            max_b,
            true,
            has_decode_tokens,
        )
            && !leansonic_core::generated_low_ir::is_qwen4_live_tail_split_mismatch_1193_ir(
                eff_len as u64,
                reuse_len as u64,
                max_b,
            );
        if base_ok {
            return true;
        }
        provenance_max_b.is_some_and(|pm| pm as u64 == max_b)
            && leansonic_core::generated_low_ir::can_reuse_qwen4_live_split_1193_ir(
                eff_len as u64,
                reuse_len as u64,
                max_b,
                true,
                has_decode_tokens,
            )
    }

    #[inline]
    pub(super) fn can_reuse_live_tail_only_1207(
        eff_len: usize,
        reuse_len: usize,
        max_b: u64,
        has_decode_tokens: bool,
        provenance_max_b: Option<usize>,
        allow_tail_only_1207: bool,
    ) -> bool {
        allow_tail_only_1207
            && provenance_max_b.is_some_and(|pm| pm as u64 == max_b)
            && leansonic_core::generated_low_ir::can_reuse_qwen4_live_tail_only_1207_ir(
                eff_len as u64,
                reuse_len as u64,
                max_b,
                true,
                has_decode_tokens,
            )
    }

    #[inline]
    pub fn clear_live_split_1193_provenance(&mut self, slot: usize) {
        if let Some(p) = self.slot_live_split_1193_provenance_max_b.get_mut(slot) {
            *p = None;
        }
        if let Some(p) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
            *p = None;
        }
    }

    #[inline]
    pub(super) fn record_slot_anchor_on_acquire(
        &mut self,
        slot: usize,
        is_strict_live_continuation: bool,
        restored_ckpt: Option<(usize, usize, bool)>,
    ) {
        if let Some(flag) = self.slot_next_prompt_end_is_anchor.get_mut(slot) {
            *flag = leansonic_core::generated_low_ir::gdn_ckpt_should_mark_anchor_1023_ir(
                is_strict_live_continuation,
            );
        }
        if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(slot) {
            *restored = restored_ckpt;
        }
        self.clear_live_split_1193_provenance(slot);
    }

    /// Issue `#1057` + `#1064`: Resolves the effective `is_anchor` flag for saving a checkpoint at
    /// `(new_pos, new_bucket)` via Lean 4 `LowRustIR` (`gdn_ckpt_should_mark_anchor_with_bucket_1064_ir`),
    /// preserving any active pre-branch anchor in `(slot, new_bucket)` even when the current turn
    /// resumed from a non-anchor intermediate checkpoint, while still promoting cleanly when
    /// advancing to a new `512`-token bucket.
    #[inline]
    pub(super) fn resolve_prompt_end_is_anchor(
        &self,
        slot: usize,
        new_pos: usize,
        new_bucket: usize,
    ) -> bool {
        let base_is_anchor = self
            .slot_next_prompt_end_is_anchor
            .get(slot)
            .copied()
            .unwrap_or(false);
        let (restored_from_ckpt, restored_pos, restored_bucket, restored_is_anchor) =
            match self.slot_restored_ckpt_anchor.get(slot).copied().flatten() {
                Some((pos, bucket, is_anchor)) => (true, pos as u64, bucket as u64, is_anchor),
                None => (false, 0, 0, false),
            };
        let (has_existing_bucket_anchor, existing_bucket_anchor_pos) =
            match self.gdn_store.existing_bucket_anchor_pos(slot, new_bucket) {
                Some(pos) => (true, pos as u64),
                None => (false, 0),
            };
        leansonic_core::generated_low_ir::gdn_ckpt_should_mark_anchor_with_bucket_1064_ir(
            base_is_anchor,
            restored_from_ckpt,
            restored_is_anchor,
            has_existing_bucket_anchor,
            restored_bucket,
            restored_pos,
            existing_bucket_anchor_pos,
            new_bucket as u64,
            new_pos as u64,
        )
    }

    #[inline]
    pub(super) fn clear_slot_anchor_after_save(&mut self, slot: usize) {
        if let Some(flag) = self.slot_next_prompt_end_is_anchor.get_mut(slot) {
            *flag = false;
        }
        if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(slot) {
            *restored = None;
        }
    }

    /// Like [`Self::acquire_and_prepare`], additionally recovering non-canonical BPE respelling
    /// splits (`#682`) across all 3 layers (`StickySlotTable`, `GdnPromptEndStore`, `PromptParkPool`)
    /// when `dec` is provided.
    ///
    /// Returns `(slot_id, reuse_len, effective_prompt)`:
    /// when `effective_prompt` is `Some(eff)`, the caller MUST prefill `&eff[reuse_len..]` and
    /// track `eff` as the slot's token history so GPU state remains `0-ULP` exact.
    pub fn acquire_and_prepare_respelled(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
    ) -> Result<(usize, usize, Option<Vec<u32>>), String> {
        let cur_loops = gpu.active_loop_passes();
        if cur_loops != self.last_loop_passes {
            // Loop pass count changed (e.g. thinking toggle on looped adapter): invalidate all
            // idle cached slots & checkpoints so we never mix 1-pass and 2-pass states.
            for s in 0..self.slots.len() {
                self.gdn_store.purge_slot(s);
                if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(s) {
                    *restored = None;
                }
                self.clear_live_split_1193_provenance(s);
            }
            self.last_loop_passes = cur_loops;
        }

        let max_b_pf = gpu.prefill_max_b() as u64;
        // Issue #1084: Unified live `IdleCached` eligibility helper checking GPU slot position,
        // `#1032` `0-ULP` boundary rules, and absence of post-decode GEMV contamination BEFORE
        // choosing the longest candidate or mutating any slot/stats.
        #[inline]
        fn is_live_slot_eligible_1084(
            gpu: &Qwen4GpuEngine,
            slot_id: usize,
            eff_len: usize,
            reuse_len: usize,
            max_b_pf: u64,
            prov_1193: &[Option<usize>],
            allow_tail_only_1207: bool,
        ) -> bool {
            let prov_max_b = prov_1193.get(slot_id).copied().flatten();
            let has_dec = gpu.slot_has_decode_tokens(slot_id);
            gpu.slot_pos(slot_id) == reuse_len
                && (Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                    eff_len, reuse_len, max_b_pf, has_dec, prov_max_b,
                ) || Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                    eff_len,
                    reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                    allow_tail_only_1207,
                ))
        }
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207
            && !gpu.loop_active()
            && !gpu.bounded_kv_active()
            && !gpu.has_mtp();
        // First check if any IdleCached slot has a `0-ULP`-eligible strict-prefix match (exact or
        // respelled) WITHOUT evicting yet (Issue #1032 + #1084 + #1193 + #1207).
        let has_strict_hit =
            self.slots
                .has_strict_prefix_hit_respelled_filtered(prompt, dec, |sid, el, rl| {
                    is_live_slot_eligible_1084(
                        gpu,
                        sid,
                        el,
                        rl,
                        max_b_pf,
                        &self.slot_live_split_1193_provenance_max_b,
                        allow_tail_only_1207,
                    )
                });
        // Issue #1046: When an exact-ID `IdleCached` live strict-prefix match (`live_s > 0`) exists
        // alongside another `IdleCached` slot's `ExactFp32` checkpoint at `ckpt_pos >= live_s + Δ`,
        // verify `(slot, ckpt_pos, lcp, gpu.slot_pos, ExactFp32, #1032)` side-effect-free via Lean 4
        // `should_prefer_longer_idle_ckpt_1046_ir` and acquire ONLY that slot when preferred.
        if has_strict_hit && self.idle_ckpt_prefer_delta > 0 {
            let live_s =
                self.slots
                    .peek_exact_idle_strict_reuse_len_filtered(prompt, |sid, el, rl| {
                        is_live_slot_eligible_1084(
                            gpu,
                            sid,
                            el,
                            rl,
                            max_b_pf,
                            &self.slot_live_split_1193_provenance_max_b,
                            allow_tail_only_1207,
                        )
                    });
            if live_s > 0 && prompt.len() > live_s.saturating_add(self.idle_ckpt_prefer_delta) {
                if let Some((cand_slot, ckpt_pos, lcp)) =
                    self.slots.peek_best_idle_checkpoint_candidate_filtered(
                        prompt,
                        &self.gdn_store,
                        |slot_id, pos, mode| {
                            mode == GdnRestQuantMode::ExactFp32
                                && pos <= gpu.slot_pos(slot_id)
                                && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    prompt.len() as u64,
                                    pos as u64,
                                    max_b_pf,
                                    true,
                                    false,
                                )
                        },
                    )
                {
                    let prefer_ckpt =
                        leansonic_core::generated_low_ir::should_prefer_longer_idle_ckpt_1046_ir(
                            prompt.len() as u64,
                            live_s as u64,
                            ckpt_pos as u64,
                            gpu.slot_pos(cand_slot) as u64,
                            lcp as u64,
                            self.idle_ckpt_prefer_delta as u64,
                            true,
                            true,
                        );
                    if prefer_ckpt {
                        let ckpt_restore = self
                            .slots
                            .acquire_specific_idle_checkpoint_slot(
                                cand_slot,
                                prompt,
                                ckpt_pos,
                                &mut self.gdn_store,
                            )
                            .map(|ckpt| {
                                let expected_pos = ckpt.prompt_end_pos;
                                let restored_bucket = ckpt.turn_bucket;
                                let restored_is_anchor = ckpt.is_anchor;
                                let res = gpu.restore_slot_prompt_end_checkpoint(cand_slot, ckpt);
                                (expected_pos, restored_bucket, restored_is_anchor, res)
                            });
                        if let Some((expected_pos, restored_bucket, restored_is_anchor, res)) =
                            ckpt_restore
                        {
                            match res {
                                Ok(restored_pos) if restored_pos == expected_pos => {
                                    self.ckpt_restores += 1;
                                    self.record_slot_anchor_on_acquire(
                                        cand_slot,
                                        false,
                                        Some((expected_pos, restored_bucket, restored_is_anchor)),
                                    );
                                    return Ok((cand_slot, restored_pos, None));
                                }
                                _ => {
                                    self.gdn_store.purge_slot(cand_slot);
                                    gpu.reset_slot(cand_slot)?;
                                    self.record_slot_anchor_on_acquire(cand_slot, false, None);
                                    return Ok((cand_slot, 0, None));
                                }
                            }
                        }
                    }
                }
            }
        }
        if !has_strict_hit {
            // Issue #787: Observe recurring interior edits before any slot eviction occurs.
            // Append-only strict-prefix requests never enter this branch (`0%` overhead).
            let _ = self.slots.observe_interior_edit(
                prompt,
                &mut self.edit_tracker,
                EDIT_DEFAULT_CHUNK_ALIGN,
            );
            // Issue #1085: When live hit == 0, single-flight is enabled, and a genuine `Free`
            // destination slot `C` exists, compare any exact-ID `IdleCached` checkpoint `s`
            // against an already-published `Active` `ExactFp32` checkpoint `d >= s + Δ` BEFORE
            // acquiring `IdleCached` `A`. Never evicts `A`, never rewinds `A`, never moves `B`.
            if self.single_flight_enabled
                && self.active_vs_idle_ckpt_delta_1085 > 0
                && self.slots.free_slot_count() > 0
            {
                let idle_cand = self.slots.peek_best_idle_checkpoint_candidate_filtered(
                    prompt,
                    &self.gdn_store,
                    |slot_id, pos, mode| {
                        pos <= gpu.slot_pos(slot_id)
                            && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                prompt.len() as u64,
                                pos as u64,
                                max_b_pf,
                                mode == GdnRestQuantMode::ExactFp32,
                                false,
                            )
                    },
                );
                if let Some((_, idle_s, _)) = idle_cand {
                    let active_cand = self
                        .slots
                        .find_active_checkpoint_source_details_filtered(
                            prompt,
                            &self.gdn_store,
                            |src_slot, pos, mode| {
                                mode == GdnRestQuantMode::ExactFp32
                                    && pos <= gpu.slot_pos(src_slot)
                                    && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                        prompt.len() as u64,
                                        pos as u64,
                                        max_b_pf,
                                        true,
                                        false,
                                    )
                            },
                        );
                    if let Some((src_slot, active_d, imm_len, lcp)) = active_cand {
                        let vmm_policy_ok =
                            !gpu.vmm_cow_enabled() || self.active_vs_idle_allow_vmm_1085;
                        let prefer_active =
                            leansonic_core::generated_low_ir::should_prefer_active_ckpt_over_idle_1085_ir(
                                prompt.len() as u64,
                                idle_s as u64,
                                active_d as u64,
                                imm_len as u64,
                                lcp as u64,
                                gpu.slot_pos(src_slot) as u64,
                                self.active_vs_idle_ckpt_delta_1085 as u64,
                                self.single_flight_enabled,
                                self.slots.free_slot_count() > 0,
                                true,
                                true,
                                vmm_policy_ok,
                            );
                        if prefer_active {
                            // Re-verify `src_slot`'s published range & ExactFp32 checkpoint before
                            // acquiring `Free`-only destination `C`.
                            let still_valid = active_d
                                <= self.slots.active_immutable_prefix_len(src_slot)
                                && active_d <= gpu.slot_pos(src_slot)
                                && self
                                    .gdn_store
                                    .get_for_slot(src_slot, prompt, active_d)
                                    .is_some_and(|ckpt| {
                                        ckpt.mode == GdnRestQuantMode::ExactFp32
                                            && ckpt.prompt_end_pos == active_d
                                            && leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                prompt.len() as u64,
                                                ckpt.prompt_end_pos as u64,
                                                max_b_pf,
                                                true,
                                                false,
                                            )
                                    });
                            if still_valid {
                                if let Some(dst_slot) =
                                    self.slots.acquire_free_destination_slot_for_clone()
                                {
                                    let clone_res = self
                                        .gdn_store
                                        .get_for_slot(src_slot, prompt, active_d)
                                        .map(|ckpt| {
                                            gpu.clone_slot_prefix_from_checkpoint(
                                                src_slot, dst_slot, ckpt,
                                            )
                                        });
                                    if let Some(Ok(restored_pos)) = clone_res {
                                        if restored_pos == active_d {
                                            self.slots.record_clone_reuse_hit(restored_pos);
                                            self.active_prefix_clones += 1;
                                            self.active_vs_idle_switches_1085 += 1;
                                            self.record_slot_anchor_on_acquire(
                                                dst_slot, false, None,
                                            );
                                            return Ok((dst_slot, restored_pos, None));
                                        }
                                    }
                                    // Fail-closed: reset ONLY destination `C` to cold; `A` and `B` untouched.
                                    self.gdn_store.purge_slot(dst_slot);
                                    gpu.reset_slot(dst_slot)?;
                                    self.record_slot_anchor_on_acquire(dst_slot, false, None);
                                    return Ok((dst_slot, 0, None));
                                }
                            }
                        }
                    }
                }
            }
            let ckpt_restore = if let Some((slot_id, ckpt, eff)) = self
                .slots
                .find_and_acquire_checkpoint_slot_respelled_filtered(
                    prompt,
                    &mut self.gdn_store,
                    dec,
                    |eff_len, ckpt_pos, ckpt_mode| {
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            ckpt_pos as u64,
                            max_b_pf,
                            ckpt_mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    },
                ) {
                let expected_pos = ckpt.prompt_end_pos;
                let restored_bucket = ckpt.turn_bucket;
                let restored_is_anchor = ckpt.is_anchor;
                let res = gpu.restore_slot_prompt_end_checkpoint(slot_id, ckpt);
                Some((
                    slot_id,
                    expected_pos,
                    restored_bucket,
                    restored_is_anchor,
                    res,
                    eff,
                ))
            } else {
                None
            };
            if let Some((slot_id, expected_pos, restored_bucket, restored_is_anchor, res, eff)) =
                ckpt_restore
            {
                match res {
                    Ok(restored_pos) if restored_pos == expected_pos => {
                        self.ckpt_restores += 1;
                        if eff.is_some() {
                            self.respell_hits += 1;
                        }
                        self.record_slot_anchor_on_acquire(
                            slot_id,
                            false,
                            Some((expected_pos, restored_bucket, restored_is_anchor)),
                        );
                        return Ok((slot_id, restored_pos, eff));
                    }
                    _ => {
                        // Fail-closed: reset slot & purge stale checkpoints on mismatch.
                        self.gdn_store.purge_slot(slot_id);
                        gpu.reset_slot(slot_id)?;
                        self.record_slot_anchor_on_acquire(slot_id, false, None);
                        return Ok((slot_id, 0, None));
                    }
                }
            }
            // Issue #829: Active-slot immutable prefix sharing — when an `Active` or leader slot
            // has published an immutable prefix checkpoint `[0..target_pos)` in `GdnPromptEndStore`,
            // acquire a distinct destination slot and clone QSA KV via on-GPU `cuMemcpyDtoDAsync_v2`
            // + restore the non-KV checkpoint (`0-ULP` exact, zero impact on the live `src_slot`).
            if self.single_flight_enabled {
                if let Some((src_slot, target_pos)) = self
                    .slots
                    .find_active_checkpoint_source_filtered(prompt, &self.gdn_store, |pos, mode| {
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            prompt.len() as u64,
                            pos as u64,
                            max_b_pf,
                            mode == GdnRestQuantMode::ExactFp32,
                            false,
                        )
                    })
                {
                    let mut clone_eligible = self
                        .gdn_store
                        .get_for_slot(src_slot, prompt, target_pos)
                        .is_some_and(|ckpt| {
                            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                prompt.len() as u64,
                                ckpt.prompt_end_pos as u64,
                                max_b_pf,
                                ckpt.mode == GdnRestQuantMode::ExactFp32,
                                false,
                            )
                        });
                    // Issue #1112: Do not settle for a short published Active clone when a
                    // genuine Free slot and a strictly longer `#1098`+`#1032`-qualified RAM
                    // snapshot (`R >= target_pos + Δ`) are immediately available.
                    if clone_eligible
                        && self.ram_bypass_single_flight_delta_1112 > 0
                        && self.slots.free_slot_count() > 0
                    {
                        let vmm_policy_ok =
                            !gpu.vmm_cow_enabled() || self.ram_bypass_allow_vmm_1112;
                        let ram_r =
                            self.peek_ram_zero_ulp_reuse_len(prompt, max_b_pf, cur_loops, dec);
                        if leansonic_core::generated_low_ir::should_bypass_single_flight_for_ram_1112_ir(
                            0,
                            true,
                            vmm_policy_ok,
                            ram_r as u64,
                            target_pos as u64,
                            self.ram_bypass_single_flight_delta_1112 as u64,
                        ) {
                            clone_eligible = false;
                        }
                    }
                    if clone_eligible {
                        if let Some((dst_slot, evicted)) =
                            self.slots.acquire_destination_slot_for_clone(target_pos)
                        {
                            self.handle_evicted_slot(gpu, dst_slot, evicted, cur_loops);
                            let clone_res = self
                                .gdn_store
                                .get_for_slot(src_slot, prompt, target_pos)
                                .map(|ckpt| {
                                    gpu.clone_slot_prefix_from_checkpoint(src_slot, dst_slot, ckpt)
                                });
                            if let Some(Ok(restored_pos)) = clone_res {
                                if restored_pos == target_pos {
                                    self.active_prefix_clones += 1;
                                    self.record_slot_anchor_on_acquire(dst_slot, false, None);
                                    return Ok((dst_slot, restored_pos, None));
                                }
                            }
                            // Fail-closed: reset destination slot if clone failed.
                            self.gdn_store.purge_slot(dst_slot);
                            gpu.reset_slot(dst_slot)?;
                            self.record_slot_anchor_on_acquire(dst_slot, false, None);
                            return Ok((dst_slot, 0, None));
                        }
                    }
                }
            }
        }

        let (acq, evicted, eff_sticky) = if self.idle_multi_filter_1084_enabled {
            self.slots
                .acquire_with_eviction_info_respelled_filtered(prompt, dec, |sid, el, rl| {
                    is_live_slot_eligible_1084(
                        gpu,
                        sid,
                        el,
                        rl,
                        max_b_pf,
                        &self.slot_live_split_1193_provenance_max_b,
                        allow_tail_only_1207,
                    )
                })
        } else {
            self.slots.acquire_with_eviction_info_respelled(prompt, dec)
        }
        .ok_or_else(|| "no available Qwen4 slot".to_string())?;
        let slot = acq.slot_id;

        if acq.reuse_len > 0 {
            let eff_len = eff_sticky.as_ref().map_or(prompt.len(), Vec::len);
            let prov_max_b = self
                .slot_live_split_1193_provenance_max_b
                .get(slot)
                .copied()
                .flatten();
            let has_dec = gpu.slot_has_decode_tokens(slot);
            let live_zero_ulp_ok = Self::can_reuse_live_zero_ulp_1193(
                eff_len,
                acq.reuse_len,
                max_b_pf,
                has_dec,
                prov_max_b,
            ) || Self::can_reuse_live_tail_only_1207(
                eff_len,
                acq.reuse_len,
                max_b_pf,
                has_dec,
                prov_max_b,
                allow_tail_only_1207 && eff_sticky.is_none(),
            );
            if live_zero_ulp_ok && gpu.slot_pos(slot) == acq.reuse_len {
                // Issue #694: Fail-closed DFlash 2 ring alignment audit on live StickySlot reuse
                // (including cancelled chunked prefill checkpoints).
                let _ = gpu.audit_dflash2_slot_alignment(slot);
                if eff_sticky.is_some() {
                    self.respell_hits += 1;
                }
                // Issue #1023: Exact token-for-token live `IdleCached` continuation preserves
                // the slot's existing pre-tool-call turn anchor; respelled starts mark a new anchor.
                self.record_slot_anchor_on_acquire(slot, eff_sticky.is_none(), None);
                return Ok((slot, acq.reuse_len, eff_sticky));
            }
            // Issue #1032 fail-closed: any non-0-ULP live prefix path falls back to cold recompute.
            self.gdn_store.purge_slot(slot);
            gpu.reset_slot(slot)?;
            self.record_slot_anchor_on_acquire(slot, false, None);
            if max_b_pf > 2048 && max_b_pf.is_multiple_of(2048) {
                if let Some(c) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
                    *c = Some(max_b_pf as usize);
                }
            }
            return Ok((slot, 0, None));
        }

        // Issue #728 (Pop-Before-Park) + #1098 (Pre-Take `#1032` Guard) + #1466 (Disk-over-RAM
        // non-destructive peek):
        // Step 1 — before destructively popping a shorter RAM match, check whether NVMe
        // `StreamingDiskParkStore` holds a strictly longer `#1032`/`#1113`-eligible snapshot
        // (`should_prefer_disk_park_over_ram_1466_ir(disk_len, ram_len)`). When Disk is strictly
        // longer, leave the RAM entry intact (preserving unrelated conversations and letting
        // `#1097` tight-swap / Step 3b run first, with fail-closed RAM fallback in Step 3c on
        // NVMe integrity failure). Ties (`disk_len == ram_len`) stay in zero-I/O RAM.
        let (ram_peek_len_1466, _disk_peek_len_1466, prefer_disk_1466) =
            self.plan_park_tier_before_take_1466(prompt, max_b_pf, cur_loops, dec);
        let incoming_parked = if !prefer_disk_1466 {
            self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
        } else {
            None
        };

        // Issue #1097 (NVMe Pop-Before-Park): When RAM missed, the evicted slot `Y` passes `#1067`
        // and routes to `StreamDisk`, and `disk_park` holds a single pure-prefill snapshot `X` that
        // matches `prompt` (under `#1059`) and would be evicted by writing `Y` (`max(x,y) <= D < x+y`),
        // pre-read & verify `X` into host memory + checked-unlink `X` BEFORE stream-parking `Y`
        // (while `Y` is still intact on GPU), then stream-park `Y`, then H2D-restore `X` onto `slot`.
        if incoming_parked.is_none()
            && self.disk_pop_before_park_1097_enabled
            && self.disk_park.is_some()
        {
            if let Some(ref ev) = evicted {
                let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                let auto_park_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_filter_1067
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                let auto_park_decoded_filter_on = {
                    #[cfg(test)]
                    {
                        self.enable_auto_park_decoded_filter_1113
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                let y_pure_prefill =
                    !auto_park_decoded_filter_on || !gpu.slot_has_decode_tokens(ev.slot_id);
                let y_passes_1067 = !auto_park_filter_on
                    || self.park_mode != PromptParkMode::Auto
                    || leansonic_core::generated_low_ir::can_auto_park_zero_ulp_1113_ir(
                        ev.tokens.len() as u64,
                        gdn_is_exact_fp32,
                        y_pure_prefill,
                    );
                if ev.should_park && y_passes_1067 && gpu.slot_pos(ev.slot_id) == ev.tokens.len() {
                    let lb = gpu.park_slot_snapshot_lower_bound_bytes(ev.slot_id);
                    let fit = self.park_pool.classify_lower_bound_fit(lb);
                    let route = decide_prompt_park_route_for_device(
                        self.park_mode,
                        fit,
                        true,
                        self.is_integrated_gpu,
                    );
                    if route == PromptParkRoute::StreamDisk {
                        if let Some(y_bytes) =
                            gpu.exact_stream_park_bytes(ev.slot_id, self.gdn_mode)
                        {
                            #[cfg(test)]
                            let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
                            #[cfg(not(test))]
                            let use_pre_filter_1059 = true;
                            let tight_res =
                                self.disk_park.as_mut().unwrap().try_take_for_tight_swap_1097(
                                    &self.model_key,
                                    &self.quant_mode,
                                    prompt,
                                    "",
                                    cur_loops,
                                    dec,
                                    y_bytes,
                                    None,
                                    |reuse_len, eff_len| {
                                        !use_pre_filter_1059
                                            || leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                eff_len as u64,
                                                reuse_len as u64,
                                                max_b_pf,
                                                gdn_is_exact_fp32,
                                                false,
                                            )
                                    },
                                );
                            match tight_res {
                                Ok(
                                    leansonic_core::nvme_prefix_cache::DiskTightSwapOutcome1097::Ready {
                                        expected_len,
                                        snapshot,
                                        eff_prompt,
                                        read_ms,
                                        sha_ms,
                                        ..
                                    },
                                ) => {
                                    // Step 2 (GPU still holds Y intact!): Stream-park Y to NVMe now
                                    // that X's space is verified & freed cleanly.
                                    let t_ev = std::time::Instant::now();
                                    self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
                                    let evict_y_ms = t_ev.elapsed().as_secs_f64() * 1e3;

                                    // Step 3 (ONLY after Y park completed!): H2D-restore X onto slot.
                                    let eff_len =
                                        eff_prompt.as_ref().map_or(prompt.len(), Vec::len);
                                    let disk_zero_ulp_ok =
                                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                            eff_len as u64,
                                            expected_len as u64,
                                            max_b_pf,
                                            gdn_is_exact_fp32,
                                            false,
                                        );
                                    if disk_zero_ulp_ok {
                                        let t_h2d = std::time::Instant::now();
                                        let res =
                                            gpu.restore_slot_snapshot(slot, &snapshot, self.gdn_mode);
                                        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
                                        if let Ok(restored_pos) = res {
                                            if restored_pos == expected_len {
                                                self.park_restores += 1;
                                                self.disk_park_restores += 1;
                                                self.disk_pop_before_park_1097_hits += 1;
                                                self.disk_pop_before_park_1097_last_timings =
                                                    (read_ms, sha_ms, evict_y_ms, h2d_ms);
                                                if eff_prompt.is_some() {
                                                    self.respell_hits += 1;
                                                }
                                                self.record_slot_anchor_on_acquire(slot, false, None);
                                                return Ok((slot, restored_pos, eff_prompt));
                                            }
                                        }
                                    }
                                    gpu.reset_slot(slot)?;
                                    self.record_slot_anchor_on_acquire(slot, false, None);
                                    return Ok((slot, 0, None));
                                }
                                Err(_unlink_err) => {
                                    // Issue #1097 fail-closed: unlinking X failed -> STOP Y's write!
                                    // Purge evicted slot checkpoints without writing Y to disk,
                                    // keeping X intact on disk with 0 leaked reservations.
                                    self.gdn_store.purge_slot(ev.slot_id);
                                    if let Some(restored) =
                                        self.slot_restored_ckpt_anchor.get_mut(ev.slot_id)
                                    {
                                        *restored = None;
                                    }
                                    gpu.reset_slot(slot)?;
                                    self.record_slot_anchor_on_acquire(slot, false, None);
                                    return Ok((slot, 0, None));
                                }
                                Ok(
                                    leansonic_core::nvme_prefix_cache::DiskTightSwapOutcome1097::NotEligible
                                    | leansonic_core::nvme_prefix_cache::DiskTightSwapOutcome1097::CorruptPurged,
                                ) => {}
                            }
                        }
                    }
                }
            }
        }

        // Issue `#1695` (`TensorFold#12672`): When RAM was not popped (`incoming_parked.is_none()`)
        // and Step 1b (`#1097`) left the target NVMe snapshot `X` on disk (e.g., `entries.len() >= 2`
        // or `RamImage -> StreamDisk` fallback), pin `X` across Step 2 `handle_evicted_slot` so
        // `evict_lru_for_write` / `drop_superseded` can never unlink `X` right before Step 3b!
        let pending_restore_pin_1695 = if incoming_parked.is_none() {
            if let Some(ref mut disk) = self.disk_park {
                let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
                #[cfg(test)]
                let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
                #[cfg(not(test))]
                let use_pre_filter_1059 = true;
                disk.pin_pending_restore_target_1695(
                    &self.model_key,
                    &self.quant_mode,
                    prompt,
                    "",
                    cur_loops,
                    dec,
                    |e| e.pure_prefill_verified,
                    |reuse_len, eff_len| {
                        !use_pre_filter_1059
                            || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                                true,
                                gdn_is_exact_fp32,
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len as u64,
                                    reuse_len as u64,
                                    max_b_pf,
                                    gdn_is_exact_fp32,
                                    false,
                                ),
                            )
                    },
                )
            } else {
                None
            }
        } else {
            None
        };

        // Step 2 — Evicted GPU capture & park (Track 3 `Tessera #2007`: purge checkpoints bound to
        // the evicted/reused slot immediately).
        self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
        if let Some(ref mut disk) = self.disk_park {
            disk.unpin_pending_restore_target_1695(pending_restore_pin_1695);
        }

        // Step 3 — Synchronous H2D restore of the popped incoming snapshot; on success recycle
        // its cleared pageable `kv_bytes` buffer (<= min(2 GiB, budget/2, free)) for the next
        // alternating eviction (`#812`).
        if let Some((entry, eff_park)) = incoming_parked {
            let expected_len = entry.tokens.len();
            let eff_len = eff_park.as_ref().map_or(prompt.len(), Vec::len);
            let park_zero_ulp_ok =
                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    expected_len as u64,
                    max_b_pf,
                    self.gdn_mode == GdnRestQuantMode::ExactFp32,
                    false,
                );
            if park_zero_ulp_ok {
                match gpu.restore_slot_snapshot(slot, &entry.snapshot, self.gdn_mode) {
                    Ok(restored_pos) if restored_pos == expected_len => {
                        self.park_restores += 1;
                        if eff_park.is_some() {
                            self.respell_hits += 1;
                        }
                        let leansonic_core::sticky_slot::ParkedPromptEntry { snapshot, .. } = entry;
                        #[cfg(test)]
                        if self.enable_spare_kv_reuse {
                            self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                        }
                        #[cfg(not(test))]
                        self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                        self.record_slot_anchor_on_acquire(slot, false, None);
                        return Ok((slot, restored_pos, eff_park));
                    }
                    _ => {}
                }
            }
        }

        // Step 3b — StreamingDiskEvictor fallback restore (`#846` + `#1059` pre-read `0-ULP` filter).
        if let Some(ref mut disk) = self.disk_park {
            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            #[cfg(test)]
            let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
            #[cfg(not(test))]
            let use_pre_filter_1059 = true;
            if let Ok(Some((expected_len, snap, eff_disk))) = disk
                .restore_longest_prefix_respelled_matching_with_post_filter(
                    &self.model_key,
                    &self.quant_mode,
                    prompt,
                    "",
                    cur_loops,
                    dec,
                    |e| e.pure_prefill_verified,
                    |reuse_len, eff_len| {
                        !use_pre_filter_1059
                            || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                                true,
                                gdn_is_exact_fp32,
                                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    eff_len as u64,
                                    reuse_len as u64,
                                    max_b_pf,
                                    gdn_is_exact_fp32,
                                    false,
                                ),
                            )
                    },
                )
            {
                let eff_len = eff_disk.as_ref().map_or(prompt.len(), Vec::len);
                let disk_zero_ulp_ok =
                    leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                        true,
                        gdn_is_exact_fp32,
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            expected_len as u64,
                            max_b_pf,
                            gdn_is_exact_fp32,
                            false,
                        ),
                    );
                if disk_zero_ulp_ok {
                    match gpu.restore_slot_snapshot(slot, &snap, self.gdn_mode) {
                        Ok(restored_pos) if restored_pos == expected_len => {
                            self.park_restores += 1;
                            self.disk_park_restores += 1;
                            if eff_disk.is_some() {
                                self.respell_hits += 1;
                            }
                            self.record_slot_anchor_on_acquire(slot, false, None);
                            return Ok((slot, restored_pos, eff_disk));
                        }
                        _ => {}
                    }
                }
            }
        }

        // Step 3c — Issue `#1466` fail-closed RAM fallback: if a longer NVMe snapshot was
        // preferred over an intact RAM candidate (`prefer_disk_1466 == true`) and NVMe restore
        // failed (e.g., checksum/IO corruption), pop and restore the preserved RAM entry now.
        if leansonic_core::generated_low_ir::should_fallback_ram_after_disk_fail_1466_ir(
            prefer_disk_1466,
            false,
            ram_peek_len_1466 as u64,
        ) {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                let eff_len = eff_park.as_ref().map_or(prompt.len(), Vec::len);
                let park_zero_ulp_ok =
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        expected_len as u64,
                        max_b_pf,
                        self.gdn_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    );
                if park_zero_ulp_ok {
                    match gpu.restore_slot_snapshot(slot, &entry.snapshot, self.gdn_mode) {
                        Ok(restored_pos) if restored_pos == expected_len => {
                            self.park_restores += 1;
                            if eff_park.is_some() {
                                self.respell_hits += 1;
                            }
                            let leansonic_core::sticky_slot::ParkedPromptEntry { snapshot, .. } =
                                entry;
                            #[cfg(test)]
                            if self.enable_spare_kv_reuse {
                                self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            }
                            #[cfg(not(test))]
                            self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            self.record_slot_anchor_on_acquire(slot, false, None);
                            return Ok((slot, restored_pos, eff_park));
                        }
                        _ => {}
                    }
                }
            }
        }

        gpu.reset_slot(slot)?;
        self.record_slot_anchor_on_acquire(slot, false, None);
        if max_b_pf > 2048 && max_b_pf.is_multiple_of(2048) {
            if let Some(c) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
                *c = Some(max_b_pf as usize);
            }
        }
        Ok((slot, 0, None))
    }

    /// Cost-aware minimum prompt length (Marconi, arXiv:2411.19379; Issue #672) for saving a
    /// `GdnPromptEndStore` non-KV checkpoint (`~60 MiB` ExactFp32 D2H). Below `512` tokens,
    /// cold prefill is faster than checkpoint capture + restore, so skipping avoids wasted
    /// D2H traffic and co-resident slot ITL stalls on short requests while preserving `>= 99%`
    /// reuse on long multi-turn / `<think>`-strip sessions.
    pub const PROMPT_END_MIN_TOKENS: usize =
        leansonic_core::generated_spec::Q4_PROMPT_END_MIN_TOKENS_1633_SSOT;

    pub fn save_prompt_end(&mut self, gpu: &mut Qwen4GpuEngine, slot: usize, prompt: &[u32]) {
        // Issue #1032: Prefer draining the zero-extra-pass 64-aligned `ExactFp32` in-prefill
        // snapshot (`K_64 = ((N - 32) / 64) * 64`). It preserves `0-ULP` bit-exact parity across
        // both follow-up turns and exact resends without paying a second D2H or a second prefill.
        if prompt.len() >= Self::PROMPT_END_MIN_TOKENS {
            if let Some(pending_pos) = gpu.pending_aligned64_snap_pos(slot, prompt.len()) {
                let is_anchor =
                    self.resolve_prompt_end_is_anchor(slot, pending_pos, pending_pos / 512);
                if let Ok(Some(snap_pos)) = gpu.save_slot_aligned64_checkpoint_with_anchor(
                    slot,
                    prompt,
                    &mut self.gdn_store,
                    is_anchor,
                ) {
                    self.clear_slot_anchor_after_save(slot);
                    self.slots
                        .register_active_immutable_prefix(slot, prompt[..snap_pos].to_vec());
                    return;
                }
            }
        }
        if prompt.len() >= Self::PROMPT_END_MIN_TOKENS
            && (prompt.len() & 63) == 0
            && gpu.slot_pos(slot) == prompt.len()
        {
            let is_anchor =
                self.resolve_prompt_end_is_anchor(slot, prompt.len(), prompt.len() / 512);
            if gpu
                .save_slot_prompt_end_checkpoint_with_anchor(
                    slot,
                    prompt,
                    GdnRestQuantMode::ExactFp32,
                    &mut self.gdn_store,
                    is_anchor,
                )
                .is_ok()
            {
                self.clear_slot_anchor_after_save(slot);
                self.slots
                    .register_active_immutable_prefix(slot, prompt.to_vec());
            }
        }
    }

    /// Issue #787: Returns a confirmed recurring interior-edit checkpoint position
    /// (`reuse_len < ckpt_pos < prompt.len()`) if `EditBoundaryTracker` has learned one.
    pub fn recommended_interior_ckpt(&self, prompt: &[u32], reuse_len: usize) -> Option<usize> {
        self.edit_tracker.recommended_ckpt(prompt, reuse_len)
    }

    /// Issue #787 + #829: Captures an interior prefix checkpoint at `prefix.len() == gpu.slot_pos(slot)`
    /// into the existing bounded `GdnPromptEndStore` (disjoint bucket namespace so prompt-end
    /// capture in the same 512-token bucket never overwrites it) and registers the slot's
    /// immutable prefix for live `Active`-slot sharing.
    pub fn save_interior_checkpoint(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        prefix: &[u32],
    ) {
        self.save_interior_checkpoint_with_mode(gpu, slot, prefix, self.gdn_mode);
    }

    /// Issue `#1058`: Captures an interior checkpoint using an explicit `GdnRestQuantMode`
    /// (allowing single-flight shared checkpoints to use `ExactFp32` under Arm C while keeping
    /// general resting checkpoints on `self.gdn_mode`).
    pub fn save_interior_checkpoint_with_mode(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        slot: usize,
        prefix: &[u32],
        mode: GdnRestQuantMode,
    ) {
        if prefix.len() >= Self::PROMPT_END_MIN_TOKENS
            && gpu.slot_pos(slot) == prefix.len()
            && gpu
                .save_slot_interior_checkpoint(slot, prefix, mode, &mut self.gdn_store)
                .is_ok()
        {
            self.interior_ckpts_saved += 1;
            self.slots
                .register_active_immutable_prefix(slot, prefix.to_vec());
        }
    }

    pub fn release_completed(&mut self, gpu: &Qwen4GpuEngine, slot: usize, hist: Vec<u32>) {
        let cold_mb = self
            .slot_live_split_1193_cold_max_b
            .get_mut(slot)
            .and_then(Option::take);
        let cur_mb = gpu.prefill_max_b();
        let prov = if !hist.is_empty()
            && gpu.slot_pos(slot) == hist.len()
            && !gpu.slot_has_decode_tokens(slot)
            && hist.len().is_multiple_of(2048)
        {
            cold_mb.filter(|&mb| mb == cur_mb && mb > 2048 && mb.is_multiple_of(2048))
        } else {
            None
        };
        if let Some(p) = self.slot_live_split_1193_provenance_max_b.get_mut(slot) {
            *p = prov;
        }
        if !hist.is_empty() && gpu.slot_pos(slot) == hist.len() {
            self.slots.release_cached(slot, hist);
        } else {
            self.gdn_store.purge_slot(slot);
            self.slots.release_free(slot);
        }
    }

    pub fn release_error(&mut self, slot: usize) {
        self.clear_live_split_1193_provenance(slot);
        self.gdn_store.purge_slot(slot);
        self.slots.release_free(slot);
    }

    /// Issue `#1670` (`basalt#5410`) Phase A: Checks whether an arriving request should offload
    /// NVMe disk-park restore onto the background reader thread (`active_slots >= 1`, zero GPU-resident
    /// hit, and `prefer_disk_1466 == true`). Holds 0 GPU slots while pinning the NVMe session and
    /// reserving host-RAM holdback on `self.park_pool`.
    pub fn try_prepare_async_disk_restore_1670(
        &mut self,
        gpu: &Qwen4GpuEngine,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        active_slots: usize,
    ) -> Option<(
        leansonic_core::nvme_prefix_cache::DiskRestoreTicket1670,
        usize,
        bool,
    )> {
        if !self.async_disk_restore_1670_enabled || self.disk_park.is_none() || active_slots == 0 {
            return None;
        }
        let max_b_pf = gpu.prefill_max_b() as u64;
        let cur_loops = gpu.active_loop_passes();
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207
            && !gpu.loop_active()
            && !gpu.bounded_kv_active()
            && !gpu.has_mtp();
        let live_prov = &self.slot_live_split_1193_provenance_max_b;
        let live_hit = self.slots.peek_idle_strict_reuse_len_filtered(
            prompt,
            dec,
            |slot_id, eff_len, reuse_len| {
                let prov_max_b = live_prov.get(slot_id).copied().flatten();
                let has_dec = gpu.slot_has_decode_tokens(slot_id);
                Self::can_reuse_live_zero_ulp_1193(
                    eff_len, reuse_len, max_b_pf, has_dec, prov_max_b,
                ) || Self::can_reuse_live_tail_only_1207(
                    eff_len,
                    reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                    allow_tail_only_1207,
                )
            },
        );
        if live_hit > 0 {
            return None;
        }
        let allow_ckpt = |pos: usize, mode: GdnRestQuantMode| -> bool {
            leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                prompt.len() as u64,
                pos as u64,
                max_b_pf,
                mode == GdnRestQuantMode::ExactFp32,
                false,
            )
        };
        if self
            .slots
            .peek_idle_checkpoint_reuse_len_filtered(prompt, &self.gdn_store, allow_ckpt)
            > 0
        {
            return None;
        }
        if self.single_flight_enabled
            && self
                .slots
                .find_active_checkpoint_source_filtered(prompt, &self.gdn_store, allow_ckpt)
                .is_some()
        {
            return None;
        }

        let (ram_peek_len, _disk_peek_len, prefer_disk) =
            self.plan_park_tier_before_take_1466(prompt, max_b_pf, cur_loops, dec);
        if !leansonic_core::generated_low_ir::should_offload_disk_restore_async_1670_ir(
            active_slots as u64,
            self.async_disk_restore_1670_enabled && self.disk_park.is_some(),
            prefer_disk,
        ) {
            return None;
        }
        let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
        #[cfg(test)]
        let use_pre_filter_1059 = self.enable_disk_pre_read_filter_1059;
        #[cfg(not(test))]
        let use_pre_filter_1059 = true;
        let ticket = self.disk_park.as_mut()?.prepare_async_restore_ticket_1670(
            &self.model_key,
            &self.quant_mode,
            prompt,
            "",
            cur_loops,
            dec,
            |e| e.pure_prefill_verified,
            |reuse_len, eff_len| {
                !use_pre_filter_1059
                    || leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                        true,
                        gdn_is_exact_fp32,
                        leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b_pf,
                            gdn_is_exact_fp32,
                            false,
                        ),
                    )
            },
        )?;
        self.park_pool
            .reserve_async_restore_holdback_1670(ticket.expected_host_bytes);
        self.async_disk_restore_dispatches_1670 =
            self.async_disk_restore_dispatches_1670.saturating_add(1);
        Some((ticket, ram_peek_len, prefer_disk))
    }

    /// Issue `#1670` Phase C1: Finalizes the off-thread [`DiskRestorePayload1670`], immediately
    /// unpinning the NVMe entry and releasing the ticket's host-RAM holdback.
    #[allow(clippy::type_complexity)]
    pub fn finalize_async_disk_restore_payload_1670(
        &mut self,
        payload: leansonic_core::nvme_prefix_cache::DiskRestorePayload1670,
        reserved_holdback_bytes: usize,
    ) -> Option<(
        usize,
        leansonic_core::sticky_slot::ParkedPromptSnapshot,
        Option<Vec<u32>>,
    )> {
        self.park_pool
            .release_async_restore_holdback_1670(reserved_holdback_bytes);
        let disk = self.disk_park.as_mut()?;
        disk.finalize_async_restore_1670(payload).ok().flatten()
    }

    /// Issue `#1670` Phase C2: Acquires a GPU slot for a completed background disk restore,
    /// handles any evicted slot, H2D-restores `restored_opt` (`0-ULP`-checked), and falls back
    /// cleanly to `#1466` Step 3c RAM or cold prefill on corruption/mismatch.
    #[allow(clippy::type_complexity)]
    pub fn admit_completed_async_disk_restore_1670(
        &mut self,
        gpu: &mut Qwen4GpuEngine,
        prompt: &[u32],
        dec: Option<&dyn TokenByteDecoder>,
        restored_opt: Option<(
            usize,
            leansonic_core::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        ram_peek_len_1466: usize,
        prefer_disk_1466: bool,
    ) -> Result<(usize, usize, Option<Vec<u32>>), String> {
        let cur_loops = gpu.active_loop_passes();
        if cur_loops != self.last_loop_passes {
            for s in 0..self.slots.len() {
                self.gdn_store.purge_slot(s);
                if let Some(restored) = self.slot_restored_ckpt_anchor.get_mut(s) {
                    *restored = None;
                }
                self.clear_live_split_1193_provenance(s);
            }
            self.last_loop_passes = cur_loops;
        }
        let max_b_pf = gpu.prefill_max_b() as u64;
        let allow_tail_only_1207 = self.live_tail_only_prefill_1207
            && !gpu.loop_active()
            && !gpu.bounded_kv_active()
            && !gpu.has_mtp();

        let (acq, evicted, eff_sticky) = if self.idle_multi_filter_1084_enabled {
            let prov_1193 = &self.slot_live_split_1193_provenance_max_b;
            self.slots
                .acquire_with_eviction_info_respelled_filtered(prompt, dec, |sid, el, rl| {
                    let prov_max_b = prov_1193.get(sid).copied().flatten();
                    let has_dec = gpu.slot_has_decode_tokens(sid);
                    gpu.slot_pos(sid) == rl
                        && (Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                            el, rl, max_b_pf, has_dec, prov_max_b,
                        ) || Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                            el,
                            rl,
                            max_b_pf,
                            has_dec,
                            prov_max_b,
                            allow_tail_only_1207,
                        ))
                })
        } else {
            self.slots.acquire_with_eviction_info_respelled(prompt, dec)
        }
        .ok_or_else(|| "no available Qwen4 slot".to_string())?;
        let slot = acq.slot_id;

        if let Some((expected_len, snap, eff_disk)) = restored_opt {
            if acq.reuse_len > expected_len {
                let eff_len = eff_sticky.as_ref().map_or(prompt.len(), Vec::len);
                let prov_max_b = self
                    .slot_live_split_1193_provenance_max_b
                    .get(slot)
                    .copied()
                    .flatten();
                let has_dec = gpu.slot_has_decode_tokens(slot);
                let live_ok = Self::can_reuse_live_zero_ulp_1193(
                    eff_len,
                    acq.reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                ) || Self::can_reuse_live_tail_only_1207(
                    eff_len,
                    acq.reuse_len,
                    max_b_pf,
                    has_dec,
                    prov_max_b,
                    allow_tail_only_1207 && eff_sticky.is_none(),
                );
                if live_ok && gpu.slot_pos(slot) == acq.reuse_len {
                    let _ = gpu.audit_dflash2_slot_alignment(slot);
                    if eff_sticky.is_some() {
                        self.respell_hits += 1;
                    }
                    self.record_slot_anchor_on_acquire(slot, eff_sticky.is_none(), None);
                    return Ok((slot, acq.reuse_len, eff_sticky));
                }
            }

            let snap_bytes = snap.resident_bytes();
            self.park_pool
                .reserve_async_restore_holdback_1670(snap_bytes);
            self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
            self.park_pool
                .release_async_restore_holdback_1670(snap_bytes);

            let gdn_is_exact_fp32 = self.gdn_mode == GdnRestQuantMode::ExactFp32;
            let eff_len = eff_disk.as_ref().map_or(prompt.len(), Vec::len);
            let disk_zero_ulp_ok =
                leansonic_core::generated_low_ir::should_restore_nvme_entry_1113_ir(
                    true,
                    gdn_is_exact_fp32,
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        expected_len as u64,
                        max_b_pf,
                        gdn_is_exact_fp32,
                        false,
                    ),
                );
            if disk_zero_ulp_ok {
                if let Ok(restored_pos) = gpu.restore_slot_snapshot(slot, &snap, self.gdn_mode) {
                    if restored_pos == expected_len {
                        self.park_restores += 1;
                        self.disk_park_restores += 1;
                        self.async_disk_restore_hits_1670 =
                            self.async_disk_restore_hits_1670.saturating_add(1);
                        if eff_disk.is_some() {
                            self.respell_hits += 1;
                        }
                        self.record_slot_anchor_on_acquire(slot, false, None);
                        return Ok((slot, restored_pos, eff_disk));
                    }
                }
            }
        } else {
            self.handle_evicted_slot(gpu, slot, evicted, cur_loops);
        }

        if leansonic_core::generated_low_ir::should_fallback_ram_after_disk_fail_1466_ir(
            prefer_disk_1466,
            false,
            ram_peek_len_1466 as u64,
        ) {
            if let Some((entry, eff_park)) =
                self.take_ram_candidate_1098_1132(prompt, max_b_pf, cur_loops, dec)
            {
                let expected_len = entry.tokens.len();
                let eff_len = eff_park.as_ref().map_or(prompt.len(), Vec::len);
                let park_zero_ulp_ok =
                    leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        expected_len as u64,
                        max_b_pf,
                        self.gdn_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    );
                if park_zero_ulp_ok {
                    if let Ok(restored_pos) =
                        gpu.restore_slot_snapshot(slot, &entry.snapshot, self.gdn_mode)
                    {
                        if restored_pos == expected_len {
                            self.park_restores += 1;
                            if eff_park.is_some() {
                                self.respell_hits += 1;
                            }
                            let leansonic_core::sticky_slot::ParkedPromptEntry { snapshot, .. } =
                                entry;
                            #[cfg(test)]
                            if self.enable_spare_kv_reuse {
                                self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            }
                            #[cfg(not(test))]
                            self.park_pool.recycle_kv_buf(snapshot.kv_bytes);
                            self.record_slot_anchor_on_acquire(slot, false, None);
                            return Ok((slot, restored_pos, eff_park));
                        }
                    }
                }
            }
        }

        self.gdn_store.purge_slot(slot);
        gpu.reset_slot(slot)?;
        self.record_slot_anchor_on_acquire(slot, false, None);
        if max_b_pf > 2048 && max_b_pf.is_multiple_of(2048) {
            if let Some(c) = self.slot_live_split_1193_cold_max_b.get_mut(slot) {
                *c = Some(max_b_pf as usize);
            }
        }
        Ok((slot, 0, None))
    }
}
