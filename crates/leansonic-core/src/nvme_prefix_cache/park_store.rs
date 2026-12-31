use super::*;

/// Issue `#1617`: Metadata describing an incremental delta KV snapshot stored on disk that
/// references an immutable prefix `[0..imm_kv_tokens)` in `base_session_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncrementalDeltaMeta1617 {
    pub base_session_id: u64,
    pub base_tokens: usize,
    pub base_payload_sha256: String,
    pub imm_kv_tokens: usize,
    pub imm_qsa_tokens: usize,
    pub kv_mode: u32,
    pub qsa_layers: usize,
    pub has_scales: bool,
    pub delta_depth: u64,
    pub full_kv_bytes_len: usize,
    pub skipped_d2h_bytes: usize,
}

/// Issue `#1617`: Lean 4-planned incremental re-park decision returned by
/// [`StreamingDiskParkStore::plan_incremental_repark_1617`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncrementalReparkPlan1617 {
    pub eligible: bool,
    pub base_session_id: u64,
    pub base_tokens: usize,
    pub base_payload_sha256: String,
    pub imm_kv_tokens: usize,
    pub imm_qsa_tokens: usize,
    pub next_delta_depth: u64,
    pub retransfer_recurrent: bool,
}

/// Prefix-indexed metadata record for a session stored on NVMe by `StreamingDiskParkStore` (`#846`).
#[derive(Debug, Clone)]
pub struct StreamedDiskParkEntry {
    pub session_id: u64,
    pub key: crate::sticky_slot::PromptParkKey,
    pub tokens: Vec<u32>,
    pub kv_bytes_len: usize,
    pub rec_bytes_len: usize,
    pub total_bytes: usize,
    pub payload_sha256: String,
    pub last_used_tick: u64,
    /// Reuse hit counter incremented on each restore hit and preserved across overwrites (`#1131`).
    pub reuse_count: u64,
    /// Issue `#1097`: Whether this snapshot was verified at save time to contain pure prefill
    /// state with zero decode tokens mixed in (`!gpu.slot_has_decode_tokens(slot)`).
    pub pure_prefill_verified: bool,
    /// Issue `#1617`: Present iff this entry is an incremental delta snapshot referencing a full
    /// on-disk base session (`None` for self-contained full snapshots).
    pub delta_meta_1617: Option<IncrementalDeltaMeta1617>,
}

/// Issue `#1097`: Outcome of attempting a tight-budget NVMe Pop-Before-Park pre-read of `X`
/// before stream-parking `Y` (`max(x, y) <= D < x + y`).
pub enum DiskTightSwapOutcome1097 {
    /// Condition not met (e.g. generous disk budget `x + y <= D`, `y > D`, mismatch, `#1059`
    /// ineligible, insufficient host RAM, or multi-entry/busy I/O) — fall back to legacy path.
    NotEligible,
    /// `X` was corrupted/missing on disk and cleanly purged; do NOT restore corrupted data.
    CorruptPurged,
    /// `X` was verified in host memory (size + SHA-256 + EOF), its file handle was closed, and
    /// its backing `.evict.bin` was unlinked cleanly (freeing `x_bytes` so `Y` can park without
    /// evicting `X`). Caller MUST stream-park `Y` BEFORE restoring `snapshot` onto GPU!
    Ready {
        expected_len: usize,
        snapshot: crate::sticky_slot::ParkedPromptSnapshot,
        eff_prompt: Option<Vec<u32>>,
        read_ms: f64,
        sha_ms: f64,
        total_ms: f64,
    },
}

/// Host-buffer read strategy for `StreamingDiskParkStore` disk restore (`#862`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskRestoreStrategy {
    /// Legacy two-copy path (`fs::read` -> `payload.to_vec()` -> `kv.to_vec()` + `rec.to_vec()`).
    LegacyDoubleCopy,
    /// Direct split read directly into final `kv_bytes` and `recurrent_bytes` `Vec`s (`#862`, default).
    DirectSplitRead,
}

/// Non-restorable unlink-retry tombstone tracked by `StreamingDiskParkStore` (`#1106`).
///
/// Created when a corrupt or unlinked snapshot fails filesystem deletion (`FinalRemains` or
/// `TmpOnlyRemains`). Never re-added to restorable `entries`; retried via Lean 4 SSOT
/// `nvme_unlink_reclaimable_bytes_1106_ir` / `nvme_unlink_needs_retry_1106_ir` so disk capacity is
/// recovered cleanly once the file disappears with zero undercounting and zero double-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingUnlinkTombstone1106 {
    pub session_id: u64,
    pub accounted_bytes: usize,
    pub bytes_reclaimed: bool,
}

/// Serving-layer prefix-indexed NVMe prompt parking store backed by `StreamingDiskEvictor` (`#846`).
///
/// Enforces:
/// - `#683` fail-closed Linux `statfs` `TMPFS_MAGIC` / `RAMFS_MAGIC` rejection.
/// - `#615` bounded `<= 32 MiB` staging RAM + `POSIX_FADV_DONTNEED` + `100 ms` cooperative yield.
/// - `#830` `AsyncDiskBudgetState` (`total_disk_bytes + queued_write_bytes + open_read_retained_bytes <= disk_budget_bytes`).
/// - `0-ULP` chunk-chained SHA-256 verification on restore with fail-closed cold fallback on corruption.
pub struct StreamingDiskParkStore {
    pub(crate) evictor: StreamingDiskEvictor,
    pub(crate) restore_strategy: DiskRestoreStrategy,
    pub(crate) budget: AsyncDiskBudgetState,
    pub(crate) next_session_id: u64,
    pub(crate) tick: u64,
    pub(crate) eviction_mode: DiskEvictionMode,
    pub(crate) max_idle_age: u64,
    pub(crate) entries: Vec<StreamedDiskParkEntry>,
    /// Issue `#1106`: Non-restorable unlink retry tombstones for corrupt/failed deletions.
    pub(crate) pending_unlinks_1106: Vec<PendingUnlinkTombstone1106>,
    pub parks: u64,
    pub restores: u64,
    pub evictions: u64,
    pub aborts: u64,
    pub total_yields: u64,
    /// Number of superseded entries reclaimed before LRU disk eviction (`#966`).
    pub superseded_drops: u64,
    /// Number of selected NVMe restore candidates rejected before file open / SHA-256 (`#1059`).
    pub pre_read_rejects: u64,
    /// Cumulative NVMe payload bytes avoided via pre-read rejection (`#1059`).
    pub pre_read_avoided_bytes: u64,
    /// Issue `#1097`: Number of tight-budget Pop-Before-Park pre-reads completed cleanly.
    pub tight_swap_prereads_1097: u64,
    /// Issue `#1097`: Number of tight-budget swaps aborted because unlinking `X` failed.
    pub tight_swap_unlink_errors_1097: u64,
    /// Test-only fault injector to deterministically verify unlink-failure rollback (`#1097`).
    pub inject_next_unlink_error_1097: bool,
    /// Issue `#1151`: When `true` (default), reclaims an identical-key/tokens/size pure-prefill
    /// entry via `#1119` classified removal BEFORE `evict_lru_for_write` when that alone makes
    /// the incoming overwrite fit without evicting unrelated entries.
    pub enable_same_key_reclaim_1151: bool,
    /// Issue `#1151`: Number of same-key same-size overwrites reclaimed before LRU/Value eviction.
    pub same_key_reclaims_1151: u64,
    /// Issue `#1151`: Number of same-key overwrites aborted fail-closed after physical unlink failure
    /// so unrelated entries were not evicted.
    pub same_key_unlink_aborts_1151: u64,
    /// Test-only fault injector to deterministically verify `#1151` unlink-failure abort.
    pub inject_next_same_key_unlink_error_1151: bool,
    /// Issue `#1163`: When `true` and a seekable offset-based callback overwrites an identical
    /// pure-prefill entry under `#1151` conditions, stream-compare full bytes + chunk SHA-256
    /// + EOF + pinned inode before unlinking `old_Y` and skip the 1.45 GB NVMe rewrite on 100% match.
    pub enable_same_key_verify_skip_1163: bool,
    /// Issue `#1163`: Number of full-byte verify-skip comparisons attempted.
    pub same_key_verify_attempts_1163: u64,
    /// Issue `#1163`: Number of 100% byte-identical verify-skip hits (`0 B` rewritten).
    pub same_key_verify_hits_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts aborted on byte mismatch (fell back to `#1151`).
    pub same_key_verify_mismatches_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts rejected due to corrupt/missing old file.
    pub same_key_verify_corrupts_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts rejected due to concurrent inode swap/unlink.
    pub same_key_verify_swaps_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts aborted due to cancel / D2H callback error.
    pub same_key_verify_cancels_1163: u64,
    /// Issue `#1163`: Cumulative NVMe file bytes (`24 + payload + 64`) avoided via verified skip-write.
    pub same_key_verify_avoided_write_bytes_1163: u64,
    /// Test-only fault injector simulating concurrent unlink/swap of `old_Y` during `#1163` compare.
    pub inject_next_verify_skip_swap_1163: bool,
    /// Test-only fault injector simulating unavailable kernel inode mutation watcher (`#1174`).
    pub inject_next_verify_skip_no_watcher_1174: bool,
    /// Issue `#1617`: Number of incremental delta re-parks committed without copying `[0..imm_kv)`.
    pub incremental_parks_1617: u64,
    /// Issue `#1617`: Cumulative GPU->Host D2H DMA bytes avoided by incremental re-parks.
    pub incremental_d2h_bytes_saved_1617: u64,
    /// Issue `#1617`: Cumulative CPU SHA-256 input bytes avoided by incremental re-parks.
    pub incremental_sha_bytes_saved_1617: u64,
    /// Issues `#1695` & `#1670`: Reference-counted bag of `session_id`s currently pinned for an
    /// admission-time (`#1695`) or background-worker (`#1670`) NVMe restore.
    pub(crate) pinned_restore_sessions_1695: Vec<u64>,
    /// Issue `#1670`: Number of background NVMe disk-restore tickets dispatched while active slots ran.
    pub async_restore_dispatches_1670: u64,
    /// Issue `#1670`: Number of background NVMe disk-restore tickets finalized with a valid snapshot.
    pub async_restore_completions_1670: u64,
    /// Issue `#1670`: Number of background NVMe disk-restore tickets that failed closed (corrupt/IO).
    pub async_restore_failures_1670: u64,
    /// Test-only artificial delay (ms) injected into `DiskRestoreTicket1670::execute_blocking`.
    pub inject_async_restore_delay_ms_1670: u64,
}

/// Pure-CPU background NVMe restore ticket prepared on the scheduler thread (`< 0.1 ms`) and
/// executed on a dedicated reader thread without CUDA calls or store locks (`#1670`).
pub struct DiskRestoreTicket1670 {
    pub session_id: u64,
    pub base_session_id: Option<u64>,
    pub expected_len: usize,
    pub eff_prompt: Option<Vec<u32>>,
    pub kv_bytes_len: usize,
    pub rec_bytes_len: usize,
    pub retained_disk_bytes: usize,
    pub expected_host_bytes: usize,
    pub(crate) delta_meta_1617: Option<IncrementalDeltaMeta1617>,
    pub(crate) base_kv_rec_lens: Option<(usize, usize)>,
    pub(crate) restore_strategy: DiskRestoreStrategy,
    pub(crate) reader: StreamingDiskEvictor,
    pub test_delay_ms_1670: u64,
}

/// Completed result returned by [`DiskRestoreTicket1670::execute_blocking`] (`#1670`).
pub struct DiskRestorePayload1670 {
    pub session_id: u64,
    pub base_session_id: Option<u64>,
    pub expected_len: usize,
    pub eff_prompt: Option<Vec<u32>>,
    pub retained_disk_bytes: usize,
    pub expected_host_bytes: usize,
    pub outcome: Result<
        Option<(
            crate::sticky_slot::ParkedPromptSnapshot,
            StreamingRestoreTimings,
        )>,
        String,
    >,
}

impl DiskRestoreTicket1670 {
    /// Reads `.evict.bin` (plus `#1617` base if delta) and verifies header, chunked SHA-256, and
    /// strict EOF completely off the GPU scheduler thread (`#1670`).
    pub fn execute_blocking(mut self) -> DiskRestorePayload1670 {
        if self.test_delay_ms_1670 > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.test_delay_ms_1670));
        }
        let outcome = (|| -> Result<
            Option<(
                crate::sticky_slot::ParkedPromptSnapshot,
                StreamingRestoreTimings,
            )>,
            String,
        > {
            let pair_opt = match self.restore_strategy {
                DiskRestoreStrategy::DirectSplitRead => self.reader.restore_stream_bytes_into_pair(
                    self.session_id,
                    self.kv_bytes_len,
                    self.rec_bytes_len,
                ),
                DiskRestoreStrategy::LegacyDoubleCopy => {
                    match self.reader.restore_stream_bytes(self.session_id) {
                        Ok(Some(raw))
                            if raw.len() == self.kv_bytes_len.saturating_add(self.rec_bytes_len) =>
                        {
                            let t_split = std::time::Instant::now();
                            let kv_bytes = raw[..self.kv_bytes_len].to_vec();
                            let recurrent_bytes = raw[self.kv_bytes_len..].to_vec();
                            let split_ms = t_split.elapsed().as_secs_f64() * 1e3;
                            let mut tm = self.reader.last_restore_timings();
                            tm.copy_ms += split_ms;
                            tm.total_ms += split_ms;
                            self.reader.last_restore_timings.set(tm);
                            Ok(Some((kv_bytes, recurrent_bytes)))
                        }
                        Ok(_) => Ok(None),
                        Err(e) => Err(e),
                    }
                }
            }?;
            let Some((raw_kv_bytes, recurrent_bytes)) = pair_opt else {
                return Ok(None);
            };
            let mut tm = self.reader.last_restore_timings();
            let kv_bytes = if let Some(ref dm) = self.delta_meta_1617 {
                let Some((base_sid, (base_kv_len, base_rec_len))) =
                    self.base_session_id.zip(self.base_kv_rec_lens)
                else {
                    return Ok(None);
                };
                let Some((base_kv, _)) = self.reader.restore_stream_bytes_into_pair(
                    base_sid,
                    base_kv_len,
                    base_rec_len,
                )?
                else {
                    return Ok(None);
                };
                let base_tm = self.reader.last_restore_timings();
                tm.read_ms += base_tm.read_ms;
                tm.sha_ms += base_tm.sha_ms;
                tm.total_ms += base_tm.total_ms;
                let Some(stitched) = StreamingDiskParkStore::stitch_q4kvpk_from_base_and_delta_1617(
                    &base_kv,
                    &raw_kv_bytes,
                    dm,
                ) else {
                    return Ok(None);
                };
                stitched
            } else {
                raw_kv_bytes
            };
            Ok(Some((
                crate::sticky_slot::ParkedPromptSnapshot {
                    kv_bytes,
                    recurrent_bytes,
                },
                tm,
            )))
        })();

        DiskRestorePayload1670 {
            session_id: self.session_id,
            base_session_id: self.base_session_id,
            expected_len: self.expected_len,
            eff_prompt: self.eff_prompt,
            retained_disk_bytes: self.retained_disk_bytes,
            expected_host_bytes: self.expected_host_bytes,
            outcome,
        }
    }
}

impl StreamingDiskParkStore {
    pub fn open_checked(
        dir: impl AsRef<Path>,
        disk_budget_bytes: usize,
        staging_bytes: usize,
        yield_interval_ms: u64,
        allow_volatile_fs: bool,
    ) -> Result<Self, String> {
        let evictor = StreamingDiskEvictor::open_checked(
            dir,
            staging_bytes,
            yield_interval_ms,
            allow_volatile_fs,
        )?;
        Ok(Self {
            evictor,
            restore_strategy: DiskRestoreStrategy::DirectSplitRead,
            budget: AsyncDiskBudgetState {
                total_disk_bytes: 0,
                queued_write_bytes: 0,
                open_read_retained_bytes: 0,
                disk_budget_bytes,
            },
            next_session_id: 1,
            tick: 0,
            eviction_mode: DiskEvictionMode::Value,
            max_idle_age: crate::generated_spec::DISK_EVICT_DEFAULT_MAX_IDLE_AGE_SSOT,
            entries: Vec::new(),
            pending_unlinks_1106: Vec::new(),
            parks: 0,
            restores: 0,
            evictions: 0,
            aborts: 0,
            total_yields: 0,
            superseded_drops: 0,
            pre_read_rejects: 0,
            pre_read_avoided_bytes: 0,
            tight_swap_prereads_1097: 0,
            tight_swap_unlink_errors_1097: 0,
            inject_next_unlink_error_1097: false,
            enable_same_key_reclaim_1151: true,
            same_key_reclaims_1151: 0,
            same_key_unlink_aborts_1151: 0,
            inject_next_same_key_unlink_error_1151: false,
            enable_same_key_verify_skip_1163: true,
            same_key_verify_attempts_1163: 0,
            same_key_verify_hits_1163: 0,
            same_key_verify_mismatches_1163: 0,
            same_key_verify_corrupts_1163: 0,
            same_key_verify_swaps_1163: 0,
            same_key_verify_cancels_1163: 0,
            same_key_verify_avoided_write_bytes_1163: 0,
            inject_next_verify_skip_swap_1163: false,
            inject_next_verify_skip_no_watcher_1174: false,
            incremental_parks_1617: 0,
            incremental_d2h_bytes_saved_1617: 0,
            incremental_sha_bytes_saved_1617: 0,
            pinned_restore_sessions_1695: Vec::new(),
            async_restore_dispatches_1670: 0,
            async_restore_completions_1670: 0,
            async_restore_failures_1670: 0,
            inject_async_restore_delay_ms_1670: 0,
        })
    }

    /// Returns `true` if `sid` is currently pinned for an admission-time (`#1695`) or
    /// background-worker (`#1670`) NVMe restore.
    #[inline]
    pub fn is_session_pinned_for_restore_1695(&self, sid: u64) -> bool {
        self.pinned_restore_sessions_1695.contains(&sid)
    }

    /// Lean 4 SSOT (`nvme_entry_evictable_1695_ir`) eviction/drop eligibility check protecting
    /// both `#1617` delta bases and `#1695`/`#1670` pinned restore targets.
    #[inline]
    pub fn is_entry_evictable_1695(&self, sid: u64) -> bool {
        crate::generated_low_ir::nvme_entry_evictable_1695_ir(
            self.is_session_pinned_as_delta_base_1617(sid),
            self.is_session_pinned_for_restore_1695(sid),
        )
    }

    /// Increments the restore-pin count on `sid` (`#1695`, `#1670`).
    #[inline]
    pub fn pin_session_for_restore_1695(&mut self, sid: u64) {
        self.pinned_restore_sessions_1695.push(sid);
    }

    /// Decrements one restore-pin instance on `sid` (`#1695`, `#1670`).
    #[inline]
    pub fn unpin_session_for_restore_1695(&mut self, sid: u64) {
        if let Some(pos) = self
            .pinned_restore_sessions_1695
            .iter()
            .position(|&s| s == sid)
        {
            self.pinned_restore_sessions_1695.swap_remove(pos);
        }
    }

    /// Number of active restore pins currently held (`#1695`, `#1670`).
    #[inline]
    pub fn pinned_restore_count_1695(&self) -> usize {
        self.pinned_restore_sessions_1695.len()
    }

    /// Returns `true` if any active incremental delta entry references `sid` as its base (`#1617`).
    #[inline]
    pub fn is_session_pinned_as_delta_base_1617(&self, sid: u64) -> bool {
        self.entries.iter().any(|e| {
            e.delta_meta_1617
                .as_ref()
                .is_some_and(|dm| dm.base_session_id == sid)
        })
    }

    /// Issue `#1617`: Consults Lean 4 `plan_incremental_repark_*_1617_ir` to decide whether a
    /// re-park of `current_tokens` can safely skip D2H DMA & SHA-256 over immutable prefix blocks
    /// already verified on disk in `prov.base_session_id`.
    pub fn plan_incremental_repark_1617(
        &self,
        prov: Option<&crate::sticky_slot::ParkedSnapshotProvenance>,
        incoming_key: &crate::sticky_slot::PromptParkKey,
        current_tokens: usize,
        kv_block_tokens: usize,
        cur_kv_mode: u32,
        slot_clean: bool,
    ) -> IncrementalReparkPlan1617 {
        let fallback = IncrementalReparkPlan1617 {
            eligible: false,
            base_session_id: 0,
            base_tokens: 0,
            base_payload_sha256: String::new(),
            imm_kv_tokens: 0,
            imm_qsa_tokens: 0,
            next_delta_depth: 0,
            retransfer_recurrent:
                crate::generated_low_ir::plan_incremental_repark_rec_retransfer_1617_ir(true),
        };
        let Some(p) = prov else {
            return fallback;
        };
        let base_entry = self.entries.iter().find(|e| {
            e.session_id == p.base_session_id
                && e.delta_meta_1617.is_none()
                && e.payload_sha256 == p.base_payload_sha256
                && e.key.model_sha == incoming_key.model_sha
                && e.key.quant_mode == incoming_key.quant_mode
                && e.key.loop_adapter_sha == incoming_key.loop_adapter_sha
                && e.key.loop_passes == incoming_key.loop_passes
        });
        let has_valid_base = base_entry.is_some_and(|e| {
            self.evictor.final_path(e.session_id).exists() && e.tokens.len() == p.verified_tokens
        });
        let salt_matches = crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
            p.base_key.cache_salt_tag,
            incoming_key.cache_salt_tag,
        );
        let kv_mode_matches = p.kv_mode == cur_kv_mode;
        let max_depth = crate::generated_spec::INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT;
        let qsa_block = crate::generated_spec::INC_REPARK_QSA_BLOCK_TOKENS_1617_SSOT;
        let eligible = crate::generated_low_ir::plan_incremental_repark_eligible_1617_ir(
            p.verified_tokens as u64,
            p.dirty_prefix_tokens as u64,
            current_tokens as u64,
            kv_block_tokens as u64,
            p.delta_depth,
            max_depth,
            has_valid_base,
            salt_matches,
            slot_clean && p.is_clean(),
            kv_mode_matches,
        );
        let imm_kv = crate::generated_low_ir::plan_incremental_repark_imm_kv_1617_ir(
            p.verified_tokens as u64,
            p.dirty_prefix_tokens as u64,
            current_tokens as u64,
            kv_block_tokens as u64,
            p.delta_depth,
            max_depth,
            has_valid_base,
            salt_matches,
            slot_clean && p.is_clean(),
            kv_mode_matches,
        ) as usize;
        let imm_qsa = crate::generated_low_ir::plan_incremental_repark_imm_qsa_1617_ir(
            p.verified_tokens as u64,
            p.dirty_prefix_tokens as u64,
            current_tokens as u64,
            kv_block_tokens as u64,
            qsa_block as u64,
            p.delta_depth,
            max_depth,
            has_valid_base,
            salt_matches,
            slot_clean && p.is_clean(),
            kv_mode_matches,
        ) as usize;
        if !eligible || imm_kv == 0 {
            return fallback;
        }
        IncrementalReparkPlan1617 {
            eligible: true,
            base_session_id: p.base_session_id,
            base_tokens: p.verified_tokens,
            base_payload_sha256: p.base_payload_sha256.clone(),
            imm_kv_tokens: imm_kv,
            imm_qsa_tokens: imm_qsa,
            next_delta_depth: p.delta_depth.saturating_add(1),
            retransfer_recurrent:
                crate::generated_low_ir::plan_incremental_repark_rec_retransfer_1617_ir(true),
        }
    }

    #[inline]
    pub fn budget_state(&self) -> AsyncDiskBudgetState {
        self.budget
    }

    #[inline]
    pub fn disk_budget_bytes(&self) -> usize {
        self.budget.disk_budget_bytes
    }

    /// Issue `#1150`: Lean 4 SSOT pre-`#966` total-budget admission gate.
    /// Returns `true` iff `exact_bytes` is `Some(b)` with `0 < b <= disk_budget_bytes`.
    /// Distinguishes total-budget overflow (`y > D` or uncomputable size) from free-space
    /// shortage (`0 < y <= D` with `used + y > D`).
    #[inline]
    pub fn can_fit_in_total_budget_1150(&self, exact_bytes: Option<usize>) -> bool {
        crate::generated_low_ir::can_proceed_disk_park_superseded_1150_ir(
            exact_bytes.is_some(),
            exact_bytes.unwrap_or(0) as u64,
            self.budget.disk_budget_bytes as u64,
        )
    }

    /// Issue `#1150`: Snapshot of the first entry's immutable audit metadata
    /// `(session_id, payload_sha256, last_used_tick, reuse_count, total_bytes)`.
    pub fn first_entry_audit_meta_1150(&self) -> Option<(u64, String, u64, u64, usize)> {
        self.entries.first().map(|e| {
            (
                e.session_id,
                e.payload_sha256.clone(),
                e.last_used_tick,
                e.reuse_count,
                e.total_bytes,
            )
        })
    }

    /// Issue `#1151`: Snapshot of the entry whose first token matches `first_tok`
    /// `(session_id, payload_sha256, last_used_tick, reuse_count, total_bytes, file_path)`.
    pub fn entry_audit_meta_by_first_tok_1151(
        &self,
        first_tok: u32,
    ) -> Option<(u64, String, u64, u64, usize, PathBuf)> {
        self.entries
            .iter()
            .find(|e| e.tokens.first().copied() == Some(first_tok))
            .map(|e| {
                (
                    e.session_id,
                    e.payload_sha256.clone(),
                    e.last_used_tick,
                    e.reuse_count,
                    e.total_bytes,
                    self.evictor.final_path(e.session_id),
                )
            })
    }

    #[inline]
    pub fn staging_bytes(&self) -> usize {
        self.evictor.staging_bytes()
    }

    #[inline]
    pub fn set_sha256_backend(&mut self, backend: Sha256Backend) {
        self.evictor.set_sha256_backend(backend);
    }

    #[inline]
    pub fn sha256_backend(&self) -> Sha256Backend {
        self.evictor.sha256_backend()
    }

    #[inline]
    pub fn set_sha256_verify_threads(&mut self, threads: usize) {
        self.evictor.set_sha256_verify_threads(threads);
    }

    #[inline]
    pub fn sha256_verify_threads(&self) -> usize {
        self.evictor.sha256_verify_threads()
    }

    #[inline]
    pub fn set_restore_pipeline_mode(&mut self, mode: DiskRestorePipelineMode) {
        self.evictor.set_restore_pipeline_mode(mode);
    }

    #[inline]
    pub fn restore_pipeline_mode(&self) -> DiskRestorePipelineMode {
        self.evictor.restore_pipeline_mode()
    }

    #[inline]
    pub fn set_evict_overlap_mode(&mut self, mode: DiskEvictOverlapMode) {
        self.evictor.set_evict_overlap_mode(mode);
    }

    #[inline]
    pub fn evict_overlap_mode(&self) -> DiskEvictOverlapMode {
        self.evictor.evict_overlap_mode()
    }

    #[inline]
    pub fn set_eviction_mode(&mut self, mode: DiskEvictionMode) {
        self.eviction_mode = mode;
    }

    #[inline]
    pub fn eviction_mode(&self) -> DiskEvictionMode {
        self.eviction_mode
    }

    #[inline]
    pub fn set_max_idle_age(&mut self, max_idle_age: u64) {
        self.max_idle_age = max_idle_age;
    }

    #[inline]
    pub fn max_idle_age(&self) -> u64 {
        self.max_idle_age
    }

    #[inline]
    pub fn last_evict_timings(&self) -> StreamingEvictTimings {
        self.evictor.last_evict_timings()
    }

    #[inline]
    pub fn last_restore_timings(&self) -> StreamingRestoreTimings {
        self.evictor.last_restore_timings()
    }

    #[inline]
    pub fn set_restore_strategy(&mut self, strategy: DiskRestoreStrategy) {
        self.restore_strategy = strategy;
    }

    #[inline]
    pub fn restore_strategy(&self) -> DiskRestoreStrategy {
        self.restore_strategy
    }

    #[inline]
    pub fn set_restore_thp_enabled(&mut self, enabled: bool) {
        self.evictor.set_restore_thp_enabled(enabled);
    }

    #[inline]
    pub fn restore_thp_enabled(&self) -> bool {
        self.evictor.restore_thp_enabled()
    }

    /// Drops Linux OS page-cache pages for all currently parked `.evict.bin` entries (`#862`).
    pub fn drop_all_page_caches(&self) {
        for e in &self.entries {
            self.evictor.drop_session_page_cache(e.session_id);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Issue `#1106`: Number of non-restorable unlink-retry tombstones currently tracked.
    #[inline]
    pub fn pending_unlink_count_1106(&self) -> usize {
        self.pending_unlinks_1106.len()
    }

    /// Issue `#1106`: Retries all pending non-restorable unlink tombstones using Lean 4 SSOT
    /// guards (`nvme_unlink_reclaimable_bytes_1106_ir`, `nvme_unlink_next_reclaimed_1106_ir`,
    /// `nvme_unlink_needs_retry_1106_ir`). Returns total bytes reclaimed in this pass.
    pub fn reclaim_pending_unlinks_1106(&mut self) -> usize {
        let mut reclaimed_total = 0usize;
        let mut remaining = Vec::with_capacity(self.pending_unlinks_1106.len());
        let pending = std::mem::take(&mut self.pending_unlinks_1106);
        for mut tomb in pending {
            let (outcome, _) = self.evictor.remove_session_classified_1106(tomb.session_id);
            let reclaim = crate::generated_low_ir::nvme_unlink_reclaimable_bytes_1106_ir(
                outcome,
                tomb.accounted_bytes as u64,
                tomb.bytes_reclaimed,
            ) as usize;
            self.budget.total_disk_bytes = self.budget.total_disk_bytes.saturating_sub(reclaim);
            reclaimed_total = reclaimed_total.saturating_add(reclaim);
            tomb.bytes_reclaimed = crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(
                outcome,
                tomb.bytes_reclaimed,
            );
            if crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
                remaining.push(tomb);
            }
        }
        self.pending_unlinks_1106 = remaining;
        reclaimed_total
    }

    /// Issue `#1119`: Unified `#1106`-classified removal of an evicted/superseded/overwritten/
    /// corrupted committed NVMe entry. Subtracts `total_bytes` from `budget.total_disk_bytes`
    /// ONLY when Lean 4 `nvme_unlink_reclaimable_bytes_1106_ir` confirms the main `.evict.bin`
    /// payload is gone (`Completed` / `TmpOnlyRemains`), and queues a retry tombstone whenever
    /// `nvme_unlink_needs_retry_1106_ir` holds so failed unlinks never undercount disk usage.
    pub(crate) fn remove_entry_classified_1119(&mut self, session_id: u64, total_bytes: usize) {
        let (outcome, _) = self.evictor.remove_session_classified_1106(session_id);
        let reclaim = crate::generated_low_ir::nvme_unlink_reclaimable_bytes_1106_ir(
            outcome,
            total_bytes as u64,
            false,
        ) as usize;
        self.budget.total_disk_bytes = self.budget.total_disk_bytes.saturating_sub(reclaim);
        let bytes_reclaimed =
            crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(outcome, false);
        if crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
            self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                session_id,
                accounted_bytes: total_bytes,
                bytes_reclaimed,
            });
        }
    }

    /// Evicts oldest committed entries until `budget.can_admit_new_write(needed_bytes)` is satisfied.
    pub(crate) fn evict_lru_for_write(&mut self, needed_bytes: usize) -> bool {
        let _ = self.reclaim_pending_unlinks_1106();
        if !crate::generated_low_ir::nvme_lru_write_possible_1022_ir(
            needed_bytes as u64,
            self.budget.disk_budget_bytes as u64,
        ) {
            return false;
        }
        while !self.budget.can_admit_new_write(needed_bytes) {
            let victim_idx = match self.eviction_mode {
                DiskEvictionMode::Lru => self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| self.is_entry_evictable_1695(e.session_id))
                    .min_by_key(|(_, e)| e.last_used_tick)
                    .map(|(i, _)| i),
                DiskEvictionMode::Value => {
                    let unpinned: Vec<(usize, DiskEvictCandidate1131)> = self
                        .entries
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| self.is_entry_evictable_1695(e.session_id))
                        .map(|(orig_idx, e)| {
                            (
                                orig_idx,
                                DiskEvictCandidate1131 {
                                    reuse_count: e.reuse_count,
                                    token_len: e.tokens.len() as u64,
                                    total_mib: bytes_to_mib_floor1(e.total_bytes),
                                    last_used_tick: e.last_used_tick,
                                    session_id: e.session_id,
                                },
                            )
                        })
                        .collect();
                    let cands: Vec<DiskEvictCandidate1131> =
                        unpinned.iter().map(|(_, c)| *c).collect();
                    select_disk_evict_victim_idx_1131(self.tick, self.max_idle_age, &cands)
                        .map(|rel| unpinned[rel].0)
                }
            };
            let Some(victim_idx) = victim_idx else {
                return false;
            };
            let removed = self.entries.remove(victim_idx);
            self.remove_entry_classified_1119(removed.session_id, removed.total_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }
        self.budget.can_admit_new_write(needed_bytes)
    }

    /// Reclaims existing committed disk snapshots superseded by `(incoming_key, incoming_tokens, incoming_checkpoints)`
    /// via Lean 4 SSOT `is_superseded_tail_snapshot_966_ir` (`#966`), unlinking `.evict.bin` and
    /// updating `budget.total_disk_bytes`. Refuses to delete while `open_read_retained_bytes > 0`
    /// or `queued_write_bytes > 0` (fail-closed active-transfer guard).
    pub fn drop_superseded(
        &mut self,
        incoming_key: &crate::sticky_slot::PromptParkKey,
        incoming_tokens: &[u32],
        incoming_checkpoints: &[usize],
    ) -> usize {
        if !crate::generated_low_ir::nvme_drop_superseded_allowed_1022_ir(
            self.budget.open_read_retained_bytes as u64,
            self.budget.queued_write_bytes as u64,
        ) {
            return 0;
        }
        let mut dropped = 0usize;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let lcp = crate::sticky_slot::lcp_len(&self.entries[idx].tokens, incoming_tokens);
            let shared_ckpt = incoming_checkpoints
                .iter()
                .copied()
                .filter(|&p| p > 0 && p <= lcp)
                .max()
                .unwrap_or(0);
            let superseded = crate::sticky_slot::is_superseded_tail_snapshot_966(
                &self.entries[idx].key,
                &self.entries[idx].tokens,
                incoming_key,
                incoming_tokens,
                shared_ckpt,
                shared_ckpt > 0,
            );
            if superseded && self.is_entry_evictable_1695(self.entries[idx].session_id) {
                let removed = self.entries.remove(idx);
                self.remove_entry_classified_1119(removed.session_id, removed.total_bytes);
                self.superseded_drops = self.superseded_drops.saturating_add(1);
                dropped += 1;
            } else {
                idx += 1;
            }
        }
        dropped
    }

    /// Streams `(kv_bytes || rec_bytes)` directly to NVMe in `<= 32 MiB` bounded chunks under
    /// `#830` budget accounting and `100 ms` cooperative yielding (`#846`), first reclaiming
    /// any superseded snapshots matching `incoming_checkpoints` (`#966`).
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_byte_stream_with_checkpoints(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_with_checkpoints_and_purity(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            incoming_checkpoints,
            false,
            read_chunk,
            on_yield,
        )
    }

    /// Streams `(kv_bytes || rec_bytes)` directly to NVMe in `<= 32 MiB` bounded chunks under
    /// `#830` budget accounting, `#966` superseded reclaim, and `#1097` pure-prefill provenance.
    ///
    /// General `FnMut` callbacks are NEVER assumed rewindable (`seekable_callback = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_byte_stream_with_checkpoints_and_purity(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        pure_prefill_verified: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_impl(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            incoming_checkpoints,
            pure_prefill_verified,
            false,
            read_chunk,
            on_yield,
        )
    }

    /// Issue `#1163`: Seekable / offset-based variant of [`Self::stream_park_byte_stream_with_checkpoints_and_purity`]
    /// for callers whose `read_chunk(offset, dst)` can be safely re-read from offset `0` (such as
    /// Qwen4 GPU `stream_park_slot_to_disk`). Enables Lean 4–verified full-byte skip-write reuse
    /// when `self.enable_same_key_verify_skip_1163` is active and `#1151` conditions hold.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_seekable_byte_stream_with_checkpoints_and_purity(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        pure_prefill_verified: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_impl(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            incoming_checkpoints,
            pure_prefill_verified,
            true,
            read_chunk,
            on_yield,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stream_park_byte_stream_impl(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        pure_prefill_verified: bool,
        seekable_callback: bool,
        mut read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        mut on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        // Never leak stale `last_evict_timings` from a previous eviction call (`#1163`).
        self.evictor.last_evict_timings = StreamingEvictTimings::default();
        let total_bytes = kv_bytes_len
            .checked_add(rec_bytes_len)
            .ok_or_else(|| "streaming disk park total_bytes overflow".to_string())?;
        if total_bytes == 0 {
            return Err("streaming disk park refuses empty snapshot".to_string());
        }
        // Issue #1150: Fail closed BEFORE `#966` `drop_superseded` when `total_bytes > disk_budget_bytes`
        // so restorable parent history `X` is never destroyed for an incoming snapshot `Y` that
        // cannot fit even in an empty NVMe store.
        if !self.can_fit_in_total_budget_1150(Some(total_bytes)) {
            return Err(format!(
                "streaming disk park oversized (#1150): need {total_bytes} B > budget {} B",
                self.budget.disk_budget_bytes,
            ));
        }
        // Issue #966: Reclaim superseded entries before evicting unrelated sessions.
        let _ = self.drop_superseded(&key, &tokens, incoming_checkpoints);

        // Issue #1151 (+ #1163 verified skip-write reuse BEFORE removing `old_Y`):
        let mut inherited_reuse = 0u64;
        let mut verify_prefix_timings: Option<StreamingEvictTimings> = None;
        if self.enable_same_key_reclaim_1151 {
            let _ = self.reclaim_pending_unlinks_1106();
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.key == key && e.tokens == tokens)
            {
                let old_bytes = self.entries[pos].total_bytes;
                let old_kv_bytes = self.entries[pos].kv_bytes_len;
                let old_rec_bytes = self.entries[pos].rec_bytes_len;
                let old_sid = self.entries[pos].session_id;
                let both_pure = self.entries[pos].pure_prefill_verified && pure_prefill_verified;
                let reclaim_1151_ok = self.is_entry_evictable_1695(old_sid)
                    && crate::generated_low_ir::can_reclaim_same_key_overwrite_1151_ir(
                        self.budget.open_read_retained_bytes as u64,
                        self.budget.queued_write_bytes as u64,
                        self.pending_unlinks_1106.len() as u64,
                        true,
                        old_bytes == total_bytes,
                        both_pure,
                        self.budget.total_disk_bytes as u64,
                        old_bytes as u64,
                        total_bytes as u64,
                        self.budget.disk_budget_bytes as u64,
                    );

                // Issue #1163: Right after `#1151` passes and BEFORE unlinking `old_Y`, attempt
                // full-byte streaming comparison + chunk SHA-256 + EOF + pinned inode check when
                // enabled and the callback is seekable.
                if reclaim_1151_ok
                    && self.enable_same_key_verify_skip_1163
                    && crate::generated_low_ir::can_attempt_same_key_verify_skip_1163_ir(
                        reclaim_1151_ok,
                        seekable_callback,
                        self.evictor.can_restore(old_sid),
                        old_kv_bytes as u64,
                        kv_bytes_len as u64,
                        old_rec_bytes as u64,
                        rec_bytes_len as u64,
                        self.evictor.staging_bytes() as u64,
                    )
                {
                    self.same_key_verify_attempts_1163 =
                        self.same_key_verify_attempts_1163.saturating_add(1);
                    let expected_sha = self.entries[pos].payload_sha256.clone();
                    let inject_swap = self.inject_next_verify_skip_swap_1163;
                    self.inject_next_verify_skip_swap_1163 = false;
                    let inject_no_watcher = self.inject_next_verify_skip_no_watcher_1174;
                    self.inject_next_verify_skip_no_watcher_1174 = false;
                    match self.evictor.verify_existing_session_exact_1163(
                        old_sid,
                        total_bytes,
                        &expected_sha,
                        inject_swap,
                        inject_no_watcher,
                        &mut read_chunk,
                        &mut on_yield,
                    ) {
                        VerifySkipOutcome1163::Matched { receipt } => {
                            // 100% full-byte match: preserve old session_id, inode, reuse_count,
                            // and total_disk_bytes (0 B written, 0 unlinks, 0 double-counting).
                            self.tick = self.tick.saturating_add(1);
                            self.entries[pos].last_used_tick = self.tick;
                            self.parks = self.parks.saturating_add(1);
                            self.total_yields =
                                self.total_yields.saturating_add(receipt.yield_count as u64);
                            self.same_key_verify_hits_1163 =
                                self.same_key_verify_hits_1163.saturating_add(1);
                            let avoided_file_bytes = (total_bytes as u64).saturating_add(24 + 64);
                            self.same_key_verify_avoided_write_bytes_1163 = self
                                .same_key_verify_avoided_write_bytes_1163
                                .saturating_add(avoided_file_bytes);
                            return Ok(receipt);
                        }
                        VerifySkipOutcome1163::Mismatch { timings, .. } => {
                            self.same_key_verify_mismatches_1163 =
                                self.same_key_verify_mismatches_1163.saturating_add(1);
                            verify_prefix_timings = Some(timings);
                        }
                        VerifySkipOutcome1163::Corrupt { timings } => {
                            self.same_key_verify_corrupts_1163 =
                                self.same_key_verify_corrupts_1163.saturating_add(1);
                            verify_prefix_timings = Some(timings);
                        }
                        VerifySkipOutcome1163::ConcurrentSwap { timings } => {
                            self.same_key_verify_swaps_1163 =
                                self.same_key_verify_swaps_1163.saturating_add(1);
                            verify_prefix_timings = Some(timings);
                        }
                        VerifySkipOutcome1163::CallbackError { err, timings } => {
                            self.same_key_verify_cancels_1163 =
                                self.same_key_verify_cancels_1163.saturating_add(1);
                            self.evictor.last_evict_timings = timings;
                            self.aborts = self.aborts.saturating_add(1);
                            return Err(err);
                        }
                    }
                }

                if reclaim_1151_ok {
                    let old = self.entries.remove(pos);
                    inherited_reuse = old.reuse_count;
                    if self.inject_next_same_key_unlink_error_1151 {
                        self.inject_next_same_key_unlink_error_1151 = false;
                        self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                            session_id: old.session_id,
                            accounted_bytes: old.total_bytes,
                            bytes_reclaimed: false,
                        });
                    } else {
                        self.remove_entry_classified_1119(old.session_id, old.total_bytes);
                    }
                    // Verify actual `#1022` capacity AFTER physical unlink confirmation:
                    // if unlink failed and space is still insufficient, abort WITHOUT evicting X.
                    if !self.budget.can_admit_new_write(total_bytes) {
                        if let Some(vt) = verify_prefix_timings {
                            self.evictor.last_evict_timings = vt;
                        }
                        self.same_key_unlink_aborts_1151 =
                            self.same_key_unlink_aborts_1151.saturating_add(1);
                        self.aborts = self.aborts.saturating_add(1);
                        return Err(format!(
                            "streaming disk park same-key reclaim unlink failed (#1151): aborting without evicting unrelated entries (need {total_bytes} B, accounted {} / {} B)",
                            self.budget.accounted_bytes(),
                            self.budget.disk_budget_bytes,
                        ));
                    }
                    self.same_key_reclaims_1151 = self.same_key_reclaims_1151.saturating_add(1);
                }
            }
        }

        if !self.evict_lru_for_write(total_bytes) {
            return Err(format!(
                "streaming disk park budget exhausted: need {total_bytes} B, accounted {} / {} B",
                self.budget.accounted_bytes(),
                self.budget.disk_budget_bytes,
            ));
        }

        // Remove any prior identical key+tokens entry before reserving new write
        // (no-op if `#1151` already reclaimed `old_Y` above, ensuring zero double-reclaim).
        if let Some(pos) = self.entries.iter().position(|e| {
            e.key == key && e.tokens == tokens && self.is_entry_evictable_1695(e.session_id)
        }) {
            let old = self.entries.remove(pos);
            inherited_reuse = old.reuse_count;
            self.remove_entry_classified_1119(old.session_id, old.total_bytes);
        }

        let sid = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_add(total_bytes);

        let res = self
            .evictor
            .evict_stream_bytes(sid, total_bytes, read_chunk, on_yield);

        // Always release queued write reservation regardless of success/abort.
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_sub(total_bytes);

        // Fold any `#1163` failed compare overhead into `last_evict_timings` so two-read
        // mismatch cost is always visible and never underreported.
        if let Some(vt) = verify_prefix_timings {
            let cur = &mut self.evictor.last_evict_timings;
            cur.old_read_ms += vt.old_read_ms;
            cur.compare_ms += vt.compare_ms;
            cur.d2h_read_ms += vt.d2h_read_ms;
            cur.sha_ms += vt.sha_ms;
            cur.total_ms += vt.total_ms;
            cur.verify_skip_attempted = true;
            cur.verify_skip_hit = false;
        }

        match res {
            Ok(receipt) => {
                self.tick = self.tick.saturating_add(1);
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(total_bytes);
                self.parks = self.parks.saturating_add(1);
                self.total_yields = self.total_yields.saturating_add(receipt.yield_count as u64);
                self.entries.push(StreamedDiskParkEntry {
                    session_id: sid,
                    key,
                    tokens,
                    kv_bytes_len,
                    rec_bytes_len,
                    total_bytes,
                    payload_sha256: receipt.payload_sha256.clone(),
                    last_used_tick: self.tick,
                    reuse_count: inherited_reuse,
                    pure_prefill_verified,
                    delta_meta_1617: None,
                });
                Ok(receipt)
            }
            Err(e) => {
                self.aborts = self.aborts.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Issue `#1617`: Streams an incremental delta KV payload (`Q4KVDT01` covering only
    /// `[imm_kv..pos)` KV/scales + `[imm_qsa>>2..pos>>2)` pooled idx blocks) plus the FULL
    /// mutable recurrent tail (`Q4RECP01`) to NVMe without D2H-copying or SHA-256-hashing
    /// `[0..imm_kv)` bytes already verified in `delta_meta.base_session_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_incremental_delta_1617(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        delta_kv_bytes_len: usize,
        rec_bytes_len: usize,
        delta_meta: IncrementalDeltaMeta1617,
        pure_prefill_verified: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.evictor.last_evict_timings = StreamingEvictTimings::default();
        let total_bytes = delta_kv_bytes_len
            .checked_add(rec_bytes_len)
            .ok_or_else(|| "incremental disk park total_bytes overflow".to_string())?;
        if total_bytes == 0 {
            return Err("incremental disk park refuses empty snapshot".to_string());
        }
        // Fail closed if the base entry vanished or changed before commit.
        let base_ok = self.entries.iter().any(|e| {
            e.session_id == delta_meta.base_session_id
                && e.delta_meta_1617.is_none()
                && e.payload_sha256 == delta_meta.base_payload_sha256
                && self.evictor.final_path(e.session_id).exists()
        });
        if !base_ok {
            return Err("incremental disk park base session missing or changed".to_string());
        }
        if !self.can_fit_in_total_budget_1150(Some(total_bytes)) {
            return Err(format!(
                "incremental disk park oversized (#1617): need {total_bytes} B > budget {} B",
                self.budget.disk_budget_bytes
            ));
        }
        // Evict only non-base entries if space is needed (never evict `delta_meta.base_session_id`).
        while !self.budget.can_admit_new_write(total_bytes) {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    e.session_id != delta_meta.base_session_id
                        && self.is_entry_evictable_1695(e.session_id)
                })
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(i, _)| i);
            let Some(vi) = victim else {
                return Err(format!(
                    "incremental disk park budget exhausted while preserving base: need {total_bytes} B, accounted {} / {} B",
                    self.budget.accounted_bytes(),
                    self.budget.disk_budget_bytes
                ));
            };
            let removed = self.entries.remove(vi);
            self.remove_entry_classified_1119(removed.session_id, removed.total_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }

        let sid = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_add(total_bytes);
        let res = self
            .evictor
            .evict_stream_bytes(sid, total_bytes, read_chunk, on_yield);
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_sub(total_bytes);

        match res {
            Ok(receipt) => {
                self.tick = self.tick.saturating_add(1);
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(total_bytes);
                self.parks = self.parks.saturating_add(1);
                self.incremental_parks_1617 = self.incremental_parks_1617.saturating_add(1);
                let saved = delta_meta.skipped_d2h_bytes as u64;
                self.incremental_d2h_bytes_saved_1617 =
                    self.incremental_d2h_bytes_saved_1617.saturating_add(saved);
                self.incremental_sha_bytes_saved_1617 =
                    self.incremental_sha_bytes_saved_1617.saturating_add(saved);
                self.total_yields = self.total_yields.saturating_add(receipt.yield_count as u64);
                self.entries.push(StreamedDiskParkEntry {
                    session_id: sid,
                    key,
                    tokens,
                    kv_bytes_len: delta_kv_bytes_len,
                    rec_bytes_len,
                    total_bytes,
                    payload_sha256: receipt.payload_sha256.clone(),
                    last_used_tick: self.tick,
                    reuse_count: 0,
                    pure_prefill_verified,
                    delta_meta_1617: Some(delta_meta),
                });
                Ok(receipt)
            }
            Err(e) => {
                self.aborts = self.aborts.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Issue `#1617`: Reconstructs a `0-ULP` byte-exact `Q4KVPK01` buffer by stitching
    /// immutable prefix slices `[0..imm_kv)` / `[0..imm_qsa>>2)` from the verified full base
    /// `Q4KVPK01` payload with the delta slices `[imm_kv..cur_pos)` / `[imm_qsa>>2..cur_pos>>2)`
    /// from the verified `Q4KVDT01` delta payload. Returns `None` on any header/bounds mismatch.
    pub fn stitch_q4kvpk_from_base_and_delta_1617(
        base_kv: &[u8],
        delta_kv: &[u8],
        dm: &IncrementalDeltaMeta1617,
    ) -> Option<Vec<u8>> {
        let hdr_full = crate::generated_spec::MS_Q4_KVPK_HEADER_BYTES_1403_SSOT;
        let hdr_delta = crate::generated_spec::INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT;
        if base_kv.len() < hdr_full || delta_kv.len() < hdr_delta {
            return None;
        }
        if &base_kv[0..8] != b"Q4KVPK01" || &delta_kv[0..8] != b"Q4KVDT01" {
            return None;
        }
        let base_pos = u64::from_le_bytes(base_kv[8..16].try_into().ok()?) as usize;
        let base_kv_mode = u32::from_le_bytes(base_kv[16..20].try_into().ok()?);
        let base_qsa_layers = u32::from_le_bytes(base_kv[20..24].try_into().ok()?) as usize;

        let d_base_pos = u64::from_le_bytes(delta_kv[8..16].try_into().ok()?) as usize;
        let cur_pos = u64::from_le_bytes(delta_kv[16..24].try_into().ok()?) as usize;
        let imm_kv = u64::from_le_bytes(delta_kv[24..32].try_into().ok()?) as usize;
        let imm_qsa = u64::from_le_bytes(delta_kv[32..40].try_into().ok()?) as usize;
        let d_kv_mode = u32::from_le_bytes(delta_kv[40..44].try_into().ok()?);
        let d_qsa_layers = u32::from_le_bytes(delta_kv[44..48].try_into().ok()?) as usize;

        if base_pos != dm.base_tokens
            || d_base_pos != base_pos
            || base_kv_mode != dm.kv_mode
            || d_kv_mode != dm.kv_mode
            || base_qsa_layers != dm.qsa_layers
            || d_qsa_layers != dm.qsa_layers
            || imm_kv != dm.imm_kv_tokens
            || imm_qsa != dm.imm_qsa_tokens
            || imm_kv > base_pos
            || imm_kv > cur_pos
            || imm_qsa > base_pos
            || imm_qsa > cur_pos
        {
            return None;
        }

        let row_bytes =
            crate::generated_low_ir::ms_kv_row_bytes_1115_ir(dm.kv_mode as u64) as usize;
        let sc_row_bytes = if dm.has_scales {
            crate::generated_low_ir::ms_kv_scale_row_bytes_1115_ir(dm.kv_mode as u64) as usize
        } else {
            0
        };
        let idx_blk_bytes = crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;

        let base_kv_slice = base_pos.checked_mul(row_bytes)?;
        let base_sc_slice = base_pos.checked_mul(sc_row_bytes)?;
        let base_blk_slice = (base_pos >> 2).checked_mul(idx_blk_bytes)?;

        let imm_kv_slice = imm_kv.checked_mul(row_bytes)?;
        let imm_sc_slice = imm_kv.checked_mul(sc_row_bytes)?;
        let imm_blk_slice = (imm_qsa >> 2).checked_mul(idx_blk_bytes)?;

        let tail_kv_slice = cur_pos.checked_sub(imm_kv)?.checked_mul(row_bytes)?;
        let tail_sc_slice = cur_pos.checked_sub(imm_kv)?.checked_mul(sc_row_bytes)?;
        let tail_blk_slice = (cur_pos >> 2)
            .checked_sub(imm_qsa >> 2)?
            .checked_mul(idx_blk_bytes)?;

        let mut out = Vec::with_capacity(dm.full_kv_bytes_len);
        out.extend_from_slice(b"Q4KVPK01");
        out.extend_from_slice(&(cur_pos as u64).to_le_bytes());
        out.extend_from_slice(&(dm.kv_mode).to_le_bytes());
        out.extend_from_slice(&(dm.qsa_layers as u32).to_le_bytes());

        let mut b_off = hdr_full;
        let mut d_off = hdr_delta;
        for _ in 0..dm.qsa_layers {
            // k_cache
            if imm_kv_slice > 0 || tail_kv_slice > 0 {
                let b_end = b_off.checked_add(base_kv_slice)?;
                let d_end = d_off.checked_add(tail_kv_slice)?;
                out.extend_from_slice(base_kv.get(b_off..b_off + imm_kv_slice)?);
                out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                b_off = b_end;
                d_off = d_end;
                // v_cache
                let b_end = b_off.checked_add(base_kv_slice)?;
                let d_end = d_off.checked_add(tail_kv_slice)?;
                out.extend_from_slice(base_kv.get(b_off..b_off + imm_kv_slice)?);
                out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                b_off = b_end;
                d_off = d_end;
            }
            // k_scales, v_scales
            if sc_row_bytes > 0 && (imm_sc_slice > 0 || tail_sc_slice > 0) {
                for _ in 0..2 {
                    let b_end = b_off.checked_add(base_sc_slice)?;
                    let d_end = d_off.checked_add(tail_sc_slice)?;
                    out.extend_from_slice(base_kv.get(b_off..b_off + imm_sc_slice)?);
                    out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                    b_off = b_end;
                    d_off = d_end;
                }
            }
            // idx_block_k
            if imm_blk_slice > 0 || tail_blk_slice > 0 {
                let b_end = b_off.checked_add(base_blk_slice)?;
                let d_end = d_off.checked_add(tail_blk_slice)?;
                out.extend_from_slice(base_kv.get(b_off..b_off + imm_blk_slice)?);
                out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                b_off = b_end;
                d_off = d_end;
            }
        }
        if b_off != base_kv.len() || d_off != delta_kv.len() || out.len() != dm.full_kv_bytes_len {
            return None;
        }
        Some(out)
    }

    /// Issue `#1617`: Like [`Self::restore_longest_prefix_with_salt`], additionally returning
    /// verified [`crate::sticky_slot::ParkedSnapshotProvenance`] so the caller can bind it to
    /// the slot for zero-D2H / zero-SHA-256 incremental re-parking on later eviction.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_with_provenance_1617(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        cache_salt_tag: u64,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
            crate::sticky_slot::ParkedSnapshotProvenance,
        )>,
        String,
    > {
        let Some((reuse_len, snap, eff)) = self.restore_longest_prefix_with_salt(
            model_sha,
            quant_mode,
            cache_salt_tag,
            prompt,
            loop_adapter_sha,
            loop_passes,
            dec,
        )?
        else {
            return Ok(None);
        };
        // Find the restored entry (most recently updated tick matching reuse_len & salt)
        let entry = self
            .entries
            .iter()
            .filter(|e| {
                e.tokens.len() == reuse_len
                    && e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                        e.key.cache_salt_tag,
                        cache_salt_tag,
                    )
            })
            .max_by_key(|e| e.last_used_tick);
        let Some(e) = entry else {
            return Ok(None);
        };
        let hdr_full = crate::generated_spec::MS_Q4_KVPK_HEADER_BYTES_1403_SSOT;
        let (kv_mode, qsa_layers, has_scales) =
            if snap.kv_bytes.len() >= hdr_full && &snap.kv_bytes[0..8] == b"Q4KVPK01" {
                let km = u32::from_le_bytes(snap.kv_bytes[16..20].try_into().unwrap_or([0; 4]));
                let ql =
                    u32::from_le_bytes(snap.kv_bytes[20..24].try_into().unwrap_or([0; 4])) as usize;
                let hs = crate::generated_low_ir::ms_kv_scale_row_bytes_1115_ir(km as u64) > 0;
                (km, ql, hs)
            } else {
                (0, 0, false)
            };
        let prov = match &e.delta_meta_1617 {
            Some(dm) => crate::sticky_slot::ParkedSnapshotProvenance {
                base_session_id: dm.base_session_id,
                base_key: e.key.clone(),
                verified_tokens: dm.base_tokens,
                dirty_prefix_tokens: dm.base_tokens,
                kv_mode: dm.kv_mode,
                qsa_layers: dm.qsa_layers,
                has_scales: dm.has_scales,
                delta_depth: dm.delta_depth,
                base_payload_sha256: dm.base_payload_sha256.clone(),
            },
            None => crate::sticky_slot::ParkedSnapshotProvenance {
                base_session_id: e.session_id,
                base_key: e.key.clone(),
                verified_tokens: e.tokens.len(),
                dirty_prefix_tokens: e.tokens.len(),
                kv_mode,
                qsa_layers,
                has_scales,
                delta_depth: 0,
                base_payload_sha256: e.payload_sha256.clone(),
            },
        };
        Ok(Some((reuse_len, snap, eff, prov)))
    }

    /// Streams `(kv_bytes || rec_bytes)` directly to NVMe in `<= 32 MiB` bounded chunks under
    /// `#830` budget accounting and `100 ms` cooperative yielding (`#846`).
    pub fn stream_park_byte_stream(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_with_checkpoints(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            &[],
            read_chunk,
            on_yield,
        )
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::peek_longest_prefix_len_filtered`]
    /// enforcing exact `cache_salt_tag` equality via `cache_salt_prefix_match_1616_ir`.
    pub fn peek_longest_prefix_len_with_salt(
        &self,
        model_sha: &str,
        quant_mode: &str,
        cache_salt_tag: u64,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
    ) -> usize {
        self.peek_longest_prefix_len_filtered(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            |e| {
                crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                    e.key.cache_salt_tag,
                    cache_salt_tag,
                )
            },
        )
    }

    /// Issue `#1616`: Tenant-isolated streaming disk-park restore enforcing `cache_salt_tag`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_with_salt(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        cache_salt_tag: u64,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        self.restore_longest_prefix_respelled_matching_with_post_filter(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            dec,
            |e| {
                crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                    e.key.cache_salt_tag,
                    cache_salt_tag,
                )
            },
            |_, _| true,
        )
    }

    /// Peeks the longest matching prefix length stored in this streaming NVMe park store (`#846`).
    pub fn peek_longest_prefix_len(
        &self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
    ) -> usize {
        self.peek_longest_prefix_len_filtered(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            |_| true,
        )
    }

    /// Issue `#1113`: Read-only filtered variant of [`Self::peek_longest_prefix_len`] allowing
    /// callers to align pre-wait peek provenance (`e.pure_prefill_verified`) with restore-time
    /// eligibility without mutating LRU/budget state or allocating.
    pub fn peek_longest_prefix_len_filtered(
        &self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
    ) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && e.key.loop_adapter_sha == loop_adapter_sha
                    && e.key.loop_passes == loop_passes
                    && filter(e)
                    && e.tokens.len() < prompt.len()
                    && prompt.starts_with(&e.tokens)
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Issue `#1466`: Non-destructive read-only peek that mirrors
    /// [`Self::restore_longest_prefix_respelled_matching_with_post_filter`] 1-to-1 (exact ID
    /// prefix OR BPE-respelled prefix, provenance `filter`, and `#1032`/`#1113` `allow_selected`)
    /// with ZERO file I/O, ZERO LRU/budget mutation, and ZERO RAM eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn peek_longest_prefix_respelled_eligible_len(
        &self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> usize {
        let mut best: Option<(usize, usize)> = None;
        for e in &self.entries {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.is_none_or(|b| len > b.0) {
                    best = Some((len, prompt.len()));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let reuse_len = e.tokens.len();
                    let eff_len = reuse_len + (prompt.len() - m.prompt_end);
                    if best.is_none_or(|b| reuse_len > b.0) {
                        best = Some((reuse_len, eff_len));
                    }
                }
            }
        }
        let Some((reuse_len, eff_len)) = best else {
            return 0;
        };
        if allow_selected(reuse_len, eff_len) {
            reuse_len
        } else {
            0
        }
    }

    /// Restores the longest matching prefix snapshot from NVMe with full chunk-chained SHA-256
    /// verification (`0-ULP`). Returns `Ok(None)` on miss or any integrity/IO failure (fail-closed).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_respelled_matching(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        self.restore_longest_prefix_respelled_matching_with_post_filter(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            dec,
            filter,
            |_, _| true,
        )
    }

    /// Issue `#1059`: Like [`Self::restore_longest_prefix_respelled_matching`], additionally
    /// evaluating `allow_selected(reuse_len, eff_len)` **after** the longest matching candidate
    /// and its post-BPE-respelling effective prompt length (`eff_len`) are determined, and
    /// **before** `open_read_retained_bytes` reservation, file open, payload allocation, NVMe read,
    /// SHA-256 verification, or LRU promotion.
    ///
    /// When `allow_selected` returns `false`, records telemetry (`pre_read_rejects`,
    /// `pre_read_avoided_bytes`) and returns `Ok(None)` without switching to a shorter candidate,
    /// deleting the entry, or mutating LRU/budget state.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_respelled_matching_with_post_filter(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        let mut best: Option<(usize, usize, Option<Vec<u32>>)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.as_ref().is_none_or(|b| len > b.1) {
                    best = Some((idx, len, None));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let mut eff =
                        Vec::with_capacity(e.tokens.len() + (prompt.len() - m.prompt_end));
                    eff.extend_from_slice(&e.tokens);
                    eff.extend_from_slice(&prompt[m.prompt_end..]);
                    let reuse_len = e.tokens.len();
                    if best.as_ref().is_none_or(|b| reuse_len > b.1) {
                        best = Some((idx, reuse_len, Some(eff)));
                    }
                }
            }
        }
        let Some((idx, reuse_len, eff)) = best else {
            return Ok(None);
        };
        let eff_len = eff.as_ref().map_or(prompt.len(), Vec::len);
        if !allow_selected(reuse_len, eff_len) {
            self.pre_read_rejects = self.pre_read_rejects.saturating_add(1);
            self.pre_read_avoided_bytes = self
                .pre_read_avoided_bytes
                .saturating_add(self.entries[idx].total_bytes as u64);
            return Ok(None);
        }
        let sid = self.entries[idx].session_id;
        let kv_len = self.entries[idx].kv_bytes_len;
        let rec_len = self.entries[idx].rec_bytes_len;
        let tot = self.entries[idx].total_bytes;
        let delta_meta_opt = self.entries[idx].delta_meta_1617.clone();

        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_add(tot);
        let pair_opt = match self.restore_strategy {
            DiskRestoreStrategy::DirectSplitRead => self
                .evictor
                .restore_stream_bytes_into_pair(sid, kv_len, rec_len),
            DiskRestoreStrategy::LegacyDoubleCopy => match self.evictor.restore_stream_bytes(sid) {
                Ok(Some(raw)) if raw.len() == kv_len.saturating_add(rec_len) => {
                    let t_split = std::time::Instant::now();
                    let kv_bytes = raw[..kv_len].to_vec();
                    let recurrent_bytes = raw[kv_len..].to_vec();
                    let split_ms = t_split.elapsed().as_secs_f64() * 1e3;
                    let mut tm = self.evictor.last_restore_timings();
                    tm.copy_ms += split_ms;
                    tm.total_ms += split_ms;
                    self.evictor.last_restore_timings.set(tm);
                    Ok(Some((kv_bytes, recurrent_bytes)))
                }
                Ok(_) => Ok(None),
                Err(e) => Err(e),
            },
        };
        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_sub(tot);

        let Some((raw_kv_bytes, recurrent_bytes)) = pair_opt? else {
            // Fail-closed: purge corrupted/missing entry so future requests fall back cleanly.
            let bad = self.entries.remove(idx);
            self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
            return Ok(None);
        };

        // Issue `#1617`: If this is an incremental delta entry, verify the referenced base file's
        // integrity and stitch a bit-exact (`0-ULP`) `Q4KVPK01` buffer; fail closed on any error.
        let kv_bytes = if let Some(dm) = delta_meta_opt {
            let base_info = self
                .entries
                .iter()
                .find(|e| {
                    e.session_id == dm.base_session_id
                        && e.delta_meta_1617.is_none()
                        && e.payload_sha256 == dm.base_payload_sha256
                })
                .map(|e| (e.session_id, e.kv_bytes_len, e.rec_bytes_len, e.total_bytes));
            let Some((base_sid, base_kv_len, base_rec_len, base_tot)) = base_info else {
                let bad = self.entries.remove(idx);
                self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                return Ok(None);
            };
            self.budget.open_read_retained_bytes = self
                .budget
                .open_read_retained_bytes
                .saturating_add(base_tot);
            let base_pair =
                self.evictor
                    .restore_stream_bytes_into_pair(base_sid, base_kv_len, base_rec_len);
            self.budget.open_read_retained_bytes = self
                .budget
                .open_read_retained_bytes
                .saturating_sub(base_tot);
            let Some((base_kv, _)) = base_pair? else {
                let bad = self.entries.remove(idx);
                self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                return Ok(None);
            };
            let Some(stitched) =
                Self::stitch_q4kvpk_from_base_and_delta_1617(&base_kv, &raw_kv_bytes, &dm)
            else {
                let bad = self.entries.remove(idx);
                self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                return Ok(None);
            };
            stitched
        } else {
            raw_kv_bytes
        };
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used_tick = self.tick;
        self.entries[idx].reuse_count = self.entries[idx].reuse_count.saturating_add(1);
        self.restores = self.restores.saturating_add(1);
        Ok(Some((
            reuse_len,
            crate::sticky_slot::ParkedPromptSnapshot {
                kv_bytes,
                recurrent_bytes,
            },
            eff,
        )))
    }

    /// Issue `#1695` (`TensorFold#12672`): Resolves the longest `#1059`-eligible NVMe restore
    /// candidate matching `prompt` and pins its `session_id` (plus `#1617` base `session_id` if
    /// delta) BEFORE Step 2 `handle_evicted_slot` runs so `evict_lru_for_write` / `drop_superseded`
    /// cannot unlink the pending restore target when `entries.len() >= 2` or `RamImage -> StreamDisk`
    /// fallback executes.
    #[allow(clippy::too_many_arguments)]
    pub fn pin_pending_restore_target_1695(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> Option<(u64, Option<u64>)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.as_ref().is_none_or(|b| len > b.1) {
                    best = Some((idx, len, prompt.len()));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let eff_len = e.tokens.len() + (prompt.len() - m.prompt_end);
                    let reuse_len = e.tokens.len();
                    if best.as_ref().is_none_or(|b| reuse_len > b.1) {
                        best = Some((idx, reuse_len, eff_len));
                    }
                }
            }
        }
        let (idx, reuse_len, eff_len) = best?;
        if !allow_selected(reuse_len, eff_len) {
            return None;
        }
        let sid = self.entries[idx].session_id;
        let base_sid = self.entries[idx]
            .delta_meta_1617
            .as_ref()
            .map(|dm| dm.base_session_id);
        self.pin_session_for_restore_1695(sid);
        if let Some(bsid) = base_sid {
            self.pin_session_for_restore_1695(bsid);
        }
        Some((sid, base_sid))
    }

    /// Releases a `(session_id, base_session_id)` pin pair acquired by [`Self::pin_pending_restore_target_1695`].
    #[inline]
    pub fn unpin_pending_restore_target_1695(&mut self, token: Option<(u64, Option<u64>)>) {
        if let Some((sid, base_sid)) = token {
            self.unpin_session_for_restore_1695(sid);
            if let Some(bsid) = base_sid {
                self.unpin_session_for_restore_1695(bsid);
            }
        }
    }

    /// Issue `#1670` (`basalt#5410`) Phase A: Fast (`< 0.1 ms`) scheduler-thread metadata lookup
    /// selecting the longest `#1059`-eligible NVMe entry, pinning its `session_id` (and `#1617`
    /// base if delta), reserving `open_read_retained_bytes`, and returning a self-contained
    /// [`DiskRestoreTicket1670`] for off-thread execution with zero blocking file I/O.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_async_restore_ticket_1670(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> Option<DiskRestoreTicket1670> {
        let mut best: Option<(usize, usize, Option<Vec<u32>>)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.as_ref().is_none_or(|b| len > b.1) {
                    best = Some((idx, len, None));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let mut eff =
                        Vec::with_capacity(e.tokens.len() + (prompt.len() - m.prompt_end));
                    eff.extend_from_slice(&e.tokens);
                    eff.extend_from_slice(&prompt[m.prompt_end..]);
                    let reuse_len = e.tokens.len();
                    if best.as_ref().is_none_or(|b| reuse_len > b.1) {
                        best = Some((idx, reuse_len, Some(eff)));
                    }
                }
            }
        }
        let (idx, reuse_len, eff) = best?;
        let eff_len = eff.as_ref().map_or(prompt.len(), Vec::len);
        if !allow_selected(reuse_len, eff_len) {
            self.pre_read_rejects = self.pre_read_rejects.saturating_add(1);
            self.pre_read_avoided_bytes = self
                .pre_read_avoided_bytes
                .saturating_add(self.entries[idx].total_bytes as u64);
            return None;
        }
        let sid = self.entries[idx].session_id;
        let kv_len = self.entries[idx].kv_bytes_len;
        let rec_len = self.entries[idx].rec_bytes_len;
        let mut retained = self.entries[idx].total_bytes;
        let delta_meta_opt = self.entries[idx].delta_meta_1617.clone();

        let (base_session_id, base_kv_rec_lens, expected_host_bytes) =
            if let Some(ref dm) = delta_meta_opt {
                let base_info = self
                    .entries
                    .iter()
                    .find(|e| {
                        e.session_id == dm.base_session_id
                            && e.delta_meta_1617.is_none()
                            && e.payload_sha256 == dm.base_payload_sha256
                    })
                    .map(|e| (e.session_id, e.kv_bytes_len, e.rec_bytes_len, e.total_bytes));
                let Some((bsid, b_kv_len, b_rec_len, b_tot)) = base_info else {
                    let bad = self.entries.remove(idx);
                    self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                    self.async_restore_failures_1670 =
                        self.async_restore_failures_1670.saturating_add(1);
                    return None;
                };
                retained = retained.saturating_add(b_tot);
                let stitched_host = b_kv_len.saturating_add(kv_len).saturating_add(rec_len);
                (Some(bsid), Some((b_kv_len, b_rec_len)), stitched_host)
            } else {
                (None, None, kv_len.saturating_add(rec_len))
            };

        self.pin_session_for_restore_1695(sid);
        if let Some(bsid) = base_session_id {
            self.pin_session_for_restore_1695(bsid);
        }
        self.budget.open_read_retained_bytes = self
            .budget
            .open_read_retained_bytes
            .saturating_add(retained);
        self.async_restore_dispatches_1670 = self.async_restore_dispatches_1670.saturating_add(1);

        let reader = match base_session_id {
            Some(bsid) => self.evictor.spawn_reader_handle_1670(&[sid, bsid]),
            None => self.evictor.spawn_reader_handle_1670(&[sid]),
        };

        Some(DiskRestoreTicket1670 {
            session_id: sid,
            base_session_id,
            expected_len: reuse_len,
            eff_prompt: eff,
            kv_bytes_len: kv_len,
            rec_bytes_len: rec_len,
            retained_disk_bytes: retained,
            expected_host_bytes,
            delta_meta_1617: delta_meta_opt,
            base_kv_rec_lens,
            restore_strategy: self.restore_strategy,
            reader,
            test_delay_ms_1670: self.inject_async_restore_delay_ms_1670,
        })
    }

    /// Issue `#1670` Phase C: Unpins `payload.session_id` (and base if delta), releases
    /// `open_read_retained_bytes`, updates LRU/reuse counters on success, and purges corrupt
    /// entries fail-closed on SHA-256 / IO mismatch.
    #[allow(clippy::type_complexity)]
    pub fn finalize_async_restore_1670(
        &mut self,
        payload: DiskRestorePayload1670,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        self.budget.open_read_retained_bytes = self
            .budget
            .open_read_retained_bytes
            .saturating_sub(payload.retained_disk_bytes);
        self.unpin_session_for_restore_1695(payload.session_id);
        if let Some(bsid) = payload.base_session_id {
            self.unpin_session_for_restore_1695(bsid);
        }
        match payload.outcome {
            Ok(Some((snap, tm))) => {
                self.evictor.last_restore_timings.set(tm);
                self.tick = self.tick.saturating_add(1);
                if let Some(entry) = self
                    .entries
                    .iter_mut()
                    .find(|e| e.session_id == payload.session_id)
                {
                    entry.last_used_tick = self.tick;
                    entry.reuse_count = entry.reuse_count.saturating_add(1);
                }
                self.restores = self.restores.saturating_add(1);
                self.async_restore_completions_1670 =
                    self.async_restore_completions_1670.saturating_add(1);
                Ok(Some((payload.expected_len, snap, payload.eff_prompt)))
            }
            Ok(None) => {
                if let Some(pos) = self
                    .entries
                    .iter()
                    .position(|e| e.session_id == payload.session_id)
                {
                    if self.is_entry_evictable_1695(payload.session_id) {
                        let bad = self.entries.remove(pos);
                        self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                    }
                }
                self.async_restore_failures_1670 =
                    self.async_restore_failures_1670.saturating_add(1);
                Ok(None)
            }
            Err(e) => {
                self.async_restore_failures_1670 =
                    self.async_restore_failures_1670.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Issue `#1097`: Tight-budget NVMe Pop-Before-Park pre-read of single resident snapshot `X`
    /// BEFORE writing outgoing `Y` (`max(x, y) <= D < x + y`).
    ///
    /// Preserves `#830`/`#1022` capacity conservation via atomic ownership transfer
    /// (`total_disk_bytes -> open_read_retained_bytes`, counted once, never doubled), verifies
    /// size + SHA-256 + EOF directly into the final destination `(kv_bytes, recurrent_bytes)`
    /// via `DirectSplitRead`, closes the file handle, and runs `remove_session_checked`.
    /// On unlink error, rolls back accounting (`open_read = 0`, `total_disk = x_bytes`) and
    /// returns `Err(...)` so caller MUST stop `Y`'s write.
    #[allow(clippy::too_many_arguments)]
    pub fn try_take_for_tight_swap_1097(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        y_bytes: usize,
        avail_host_bytes_override: Option<usize>,
        allow_selected: impl Fn(usize, usize) -> bool,
    ) -> Result<DiskTightSwapOutcome1097, String> {
        let Some(entry_ref) = self.entries.first() else {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        };
        let x_bytes = entry_ref.total_bytes;
        if !crate::generated_low_ir::should_disk_pop_before_park_1097_ir(
            x_bytes as u64,
            y_bytes as u64,
            self.budget.disk_budget_bytes as u64,
            self.entries.len() as u64,
            self.budget.queued_write_bytes as u64,
            self.budget.open_read_retained_bytes as u64,
            false,
            true,
            entry_ref.pure_prefill_verified,
        ) {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }
        if !crate::generated_low_ir::nvme_tight_swap_scope_matches_1106_ir(
            entry_ref.key.model_sha == model_sha,
            entry_ref.key.quant_mode == quant_mode,
            entry_ref.key.loop_adapter_sha == loop_adapter_sha,
            entry_ref.key.loop_passes == loop_passes,
        ) {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }
        let matched: Option<(usize, Option<Vec<u32>>)> =
            if crate::generated_low_ir::nvme_tight_swap_exact_prefix_1106_ir(
                entry_ref.tokens.len() as u64,
                prompt.len() as u64,
                prompt.starts_with(&entry_ref.tokens),
            ) {
                Some((entry_ref.tokens.len(), None))
            } else {
                dec.and_then(|d| {
                    let m = crate::sticky_slot::reconcile_respelled_prefix(
                        &entry_ref.tokens,
                        prompt,
                        d,
                    );
                    (m.held_end == entry_ref.tokens.len() && m.prompt_end < prompt.len()).then(
                        || {
                            let mut eff = Vec::with_capacity(
                                entry_ref.tokens.len() + (prompt.len() - m.prompt_end),
                            );
                            eff.extend_from_slice(&entry_ref.tokens);
                            eff.extend_from_slice(&prompt[m.prompt_end..]);
                            (entry_ref.tokens.len(), Some(eff))
                        },
                    )
                })
            };
        let Some((reuse_len, eff)) = matched else {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        };
        let eff_len = eff.as_ref().map_or(prompt.len(), Vec::len);
        if !allow_selected(reuse_len, eff_len) {
            self.pre_read_rejects = self.pre_read_rejects.saturating_add(1);
            self.pre_read_avoided_bytes =
                self.pre_read_avoided_bytes.saturating_add(x_bytes as u64);
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }
        // Probe host RAM only after all cheap O(1) tight-budget + prefix + #1032 gates pass
        // so generous-budget (`D >= x + y`) paths perform zero `/proc` syscalls.
        let avail_host_bytes =
            avail_host_bytes_override.unwrap_or_else(crate::host_ram::available_host_ram_bytes);
        const HOST_HEADROOM_1097: u64 = crate::generated_spec::NVME_HOST_HEADROOM_1097_1565_SSOT;
        if !crate::generated_low_ir::host_ram_admits_disk_preread_1097_ir(
            avail_host_bytes as u64,
            x_bytes as u64,
            HOST_HEADROOM_1097,
        ) {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }

        // Step A (Ownership Transfer): move `x_bytes` from `total_disk_bytes` to
        // `open_read_retained_bytes` atomically — counted ONCE, never doubled or prematurely freed.
        let entry_x = self.entries.remove(0);
        let sid = entry_x.session_id;
        let kv_len = entry_x.kv_bytes_len;
        let rec_len = entry_x.rec_bytes_len;
        self.budget.total_disk_bytes = self.budget.total_disk_bytes.saturating_sub(x_bytes);
        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_add(x_bytes);

        // Step B: DirectSplitRead into final `(kv_bytes, recurrent_bytes)` + SHA-256 + EOF + close.
        let read_res = self
            .evictor
            .restore_stream_bytes_into_pair(sid, kv_len, rec_len);
        let tm = self.evictor.last_restore_timings();

        let (outcome, uerr) = if std::mem::replace(&mut self.inject_next_unlink_error_1097, false) {
            (
                crate::generated_low_ir::nvme_unlink_classify_outcome_1106_ir(false, true),
                Some("injected unlink failure (EACCES) for #1097/#1106 test".to_string()),
            )
        } else {
            self.evictor.remove_session_classified_1106(sid)
        };
        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_sub(x_bytes);
        let reclaim = crate::generated_low_ir::nvme_unlink_reclaimable_bytes_1106_ir(
            outcome,
            x_bytes as u64,
            false,
        ) as usize;
        let still_accounted = x_bytes.saturating_sub(reclaim);
        let needs_retry = crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome);
        let bytes_reclaimed =
            crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(outcome, false);

        match read_res {
            Ok(Some((kv_bytes, recurrent_bytes))) => {
                if !crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
                    self.tick = self.tick.saturating_add(1);
                    self.restores = self.restores.saturating_add(1);
                    self.tight_swap_prereads_1097 = self.tight_swap_prereads_1097.saturating_add(1);
                    return Ok(DiskTightSwapOutcome1097::Ready {
                        expected_len: reuse_len,
                        snapshot: crate::sticky_slot::ParkedPromptSnapshot {
                            kv_bytes,
                            recurrent_bytes,
                        },
                        eff_prompt: eff,
                        read_ms: tm.read_ms,
                        sha_ms: tm.sha_ms,
                        total_ms: tm.total_ms,
                    });
                }
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(still_accounted);
                if crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(outcome, false) {
                    self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                        session_id: sid,
                        accounted_bytes: x_bytes,
                        bytes_reclaimed: true,
                    });
                } else {
                    self.entries.push(entry_x);
                }
                self.tight_swap_unlink_errors_1097 =
                    self.tight_swap_unlink_errors_1097.saturating_add(1);
                Err(uerr.unwrap_or_else(|| "NVMe unlink failed".to_string()))
            }
            Ok(None) | Err(_) => {
                // Corrupt or missing X: NEVER restore corrupted bytes (`nvme_corrupt_requeue_restorable_1106_ir == false`).
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(still_accounted);
                if !needs_retry {
                    return Ok(DiskTightSwapOutcome1097::CorruptPurged);
                }
                debug_assert!(
                    !crate::generated_low_ir::nvme_corrupt_requeue_restorable_1106_ir(outcome)
                );
                self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                    session_id: sid,
                    accounted_bytes: x_bytes,
                    bytes_reclaimed,
                });
                self.tight_swap_unlink_errors_1097 =
                    self.tight_swap_unlink_errors_1097.saturating_add(1);
                Err(uerr.unwrap_or_else(|| "NVMe corrupt unlink failed".to_string()))
            }
        }
    }

    /// Returns the filesystem path of the first parked `.tmp` file (for `#1106` tests).
    pub fn first_entry_tmp_path_1106(&self) -> Option<PathBuf> {
        self.entries
            .first()
            .map(|e| self.evictor.tmp_path(e.session_id))
    }

    /// Returns the filesystem path of the first parked `.evict.bin` file (for `#1097` tests).
    pub fn first_entry_file_path(&self) -> Option<PathBuf> {
        self.entries
            .first()
            .map(|e| self.evictor.final_path(e.session_id))
    }

    /// Returns the `total_bytes` of the first parked entry if present (`#1097`).
    #[inline]
    pub fn first_entry_total_bytes(&self) -> Option<usize> {
        self.entries.first().map(|e| e.total_bytes)
    }
}
