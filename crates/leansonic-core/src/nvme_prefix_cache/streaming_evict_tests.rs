use super::*;

#[test]
pub(super) fn streaming_disk_evict_0ulp_roundtrip_yields_and_frees_cells_incrementally() {
    let dir = std::env::temp_dir().join(format!(
        "leansonic_streaming_evict_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let cell_bytes = 4096usize;
    let total_cells = 12usize;
    // 16 KiB staging = 4 cells/chunk -> 3 chunks -> 2 decode yields!
    let mut evictor = StreamingDiskEvictor::open(&dir, 16 * 1024, 100).unwrap();
    let src: Vec<u8> = (0..total_cells * cell_bytes)
        .map(|i| ((i * 31 + 7) & 0xFF) as u8)
        .collect();
    let mut freed = Vec::new();
    let mut yields = Vec::new();
    let receipt = evictor
        .evict_session_streaming(
            42,
            total_cells,
            cell_bytes,
            |ci, dst| {
                dst.copy_from_slice(&src[ci * cell_bytes..(ci + 1) * cell_bytes]);
                Ok(())
            },
            |ci| freed.push(ci),
            |prog| {
                yields.push(prog);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(receipt.chunks_written, 3);
    assert_eq!(receipt.yield_count, 2);
    assert_eq!(freed, (0..total_cells).collect::<Vec<_>>());
    assert_eq!(yields[0].cells_freed, 4);
    assert_eq!(yields[1].cells_freed, 8);
    assert!(evictor.can_restore(42));
    let restored = evictor.restore_session(42, cell_bytes).unwrap().unwrap();
    assert_eq!(
        restored, src,
        "streaming Disk-Tier restore must be 0-ULP exact"
    );
    // Verify non-reentrant guard & fail-closed restore when state == Evicting.
    evictor.states.insert(99, StreamingEvictState::Evicting);
    assert!(!evictor.can_restore(99));
    assert!(evictor.restore_session(99, cell_bytes).unwrap().is_none());
    let err = evictor
        .evict_session_streaming(99, 1, cell_bytes, |_, _| Ok(()), |_| {}, |_| Ok(()))
        .unwrap_err();
    assert!(err.contains("already evicting"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn nvme_prefix_cache_rejects_tmpfs_and_ramfs_683() {
    const EXT4_MAGIC: i64 = crate::generated_spec::NVME_EXT4_MAGIC_1565_SSOT;
    const XFS_MAGIC: i64 = crate::generated_spec::NVME_XFS_MAGIC_1565_SSOT;
    const BTRFS_MAGIC: i64 = crate::generated_spec::NVME_BTRFS_MAGIC_1565_SSOT;

    assert!(is_volatile_ram_fs_type(TMPFS_MAGIC));
    assert!(is_volatile_ram_fs_type(RAMFS_MAGIC));
    assert!(!is_volatile_ram_fs_type(EXT4_MAGIC));
    assert!(!is_volatile_ram_fs_type(XFS_MAGIC));
    assert!(!is_volatile_ram_fs_type(BTRFS_MAGIC));

    let err_tmpfs = validate_backing_fs_type(TMPFS_MAGIC, false).unwrap_err();
    assert!(err_tmpfs.contains("tmpfs"));
    let err_ramfs = validate_backing_fs_type(RAMFS_MAGIC, false).unwrap_err();
    assert!(err_ramfs.contains("ramfs"));

    assert!(validate_backing_fs_type(EXT4_MAGIC, false).is_ok());
    assert!(validate_backing_fs_type(XFS_MAGIC, false).is_ok());
    // Explicit opt-in permits tmpfs/ramfs
    assert!(validate_backing_fs_type(TMPFS_MAGIC, true).is_ok());
    assert!(validate_backing_fs_type(RAMFS_MAGIC, true).is_ok());

    // On Linux hosts where `/dev/shm` is mounted as `tmpfs`, verify fail-closed live rejection
    // without creating any directory on `/dev/shm`.
    #[cfg(target_os = "linux")]
    {
        let shm_probe = Path::new("/dev/shm").join(format!(
            "leansonic_tmpfs_reject_test_{}",
            std::process::id()
        ));
        if probe_linux_statfs_type(Path::new("/dev/shm")) == Some(TMPFS_MAGIC) {
            let err = NvmePrefixCache::open(&shm_probe, 4 * 1024 * 1024, 1024)
                .err()
                .expect("NvmePrefixCache::open must fail-closed on /dev/shm tmpfs");
            assert!(err.contains("tmpfs"));
            assert!(
                !shm_probe.exists(),
                "fail-closed tmpfs rejection must not create directories"
            );
        }
    }
}

#[test]
pub(super) fn async_nvme_budget_and_ram_drain_gate_invariants_830() {
    let state = AsyncDiskBudgetState {
        total_disk_bytes: 600,
        queued_write_bytes: 250,
        open_read_retained_bytes: 100,
        disk_budget_bytes: 1000,
    };
    assert_eq!(state.accounted_bytes(), 950);
    // 50 B fits (`600 + 250 + 100 + 50 = 1000 <= 1000`), whereas 51 B is blocked even though
    // `total_disk_bytes + 51 = 651 <= 1000` (prevents `basalt#2581` overshoot).
    assert!(state.can_admit_new_write(50));
    assert!(!state.can_admit_new_write(51));

    // `Strata#9664` RAM drain gate: immediate `avail = 400 < 500`, but draining `150`
    // pending async-writer release bytes raises available RAM to `550 >= 500` (admitted).
    assert!(!ram_gate_admits_after_writer_drain(400, 0, 500));
    assert!(ram_gate_admits_after_writer_drain(400, 150, 500));
    assert!(!ram_gate_admits_after_writer_drain(400, 99, 500));
}

#[test]
pub(super) fn red_green_1022_disk_budget_overflow_four_boundary_cases() {
    use crate::generated_low_ir::{
        nvme_backing_fs_allowed_1022_ir, nvme_can_admit_new_write_1022_ir,
        nvme_clamp_evict_staging_bytes_1022_ir, nvme_clamp_verify_threads_1022_ir,
        nvme_drop_superseded_allowed_1022_ir, nvme_evict_cell_bytes_valid_1022_ir,
        nvme_evict_state_can_restore_1022_ir, nvme_evict_state_can_start_1022_ir,
        nvme_is_volatile_ram_fs_type_1022_ir, nvme_lru_write_possible_1022_ir,
        nvme_ram_gate_admits_after_writer_drain_1022_ir, nvme_should_use_pipelined_restore_1022_ir,
    };

    let m = usize::MAX;
    let cases: [(usize, usize, usize, usize, bool); 4] = [
        (m - 1, 0, 0, 1, true),
        (m, 0, 0, 1, false),
        (m, 1, 0, 0, false),
        (m - 1, 1, 1, 0, false),
    ];
    for (total, queued, open_read, new_write, want) in cases {
        let s = AsyncDiskBudgetState {
            total_disk_bytes: total,
            queued_write_bytes: queued,
            open_read_retained_bytes: open_read,
            disk_budget_bytes: m,
        };
        let oracle_checked = total
            .checked_add(queued)
            .and_then(|v| v.checked_add(open_read))
            .and_then(|v| v.checked_add(new_write))
            .is_some_and(|sum| sum <= m);
        assert_eq!(oracle_checked, want);
        assert_eq!(
            s.can_admit_new_write(new_write),
            want,
            "case ({total}, {queued}, {open_read}, {new_write}) at budget=usize::MAX"
        );
        assert_eq!(
            nvme_can_admit_new_write_1022_ir(
                total as u64,
                queued as u64,
                open_read as u64,
                new_write as u64,
                m as u64,
            ),
            want
        );
    }

    // Additional differential boundary checks across all #1022 LowRustIR guards & SSOT constants:
    assert_eq!(DEFAULT_BLOCK_TOKENS, 1024);
    assert_eq!(SEGMENT_BYTES, 1024 * 1024);
    assert_eq!(DEFAULT_EVICT_STAGING_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_EVICT_STAGING_BYTES, 32 * 1024 * 1024);
    assert_eq!(DEFAULT_EVICT_YIELD_MS, 100);
    assert_eq!(MAX_PIPELINED_SHA256_IN_FLIGHT, 6);
    assert_eq!(MAX_EXTRA_SHA256_VERIFY_WORKERS, 3);
    assert_eq!(MIN_PARALLEL_SHA256_CHUNKS, 4);

    // Volatile FS fail-closed parity
    assert!(nvme_is_volatile_ram_fs_type_1022_ir(TMPFS_MAGIC as u64));
    assert!(nvme_is_volatile_ram_fs_type_1022_ir(RAMFS_MAGIC as u64));
    assert!(!nvme_backing_fs_allowed_1022_ir(TMPFS_MAGIC as u64, false));
    assert!(!nvme_backing_fs_allowed_1022_ir(RAMFS_MAGIC as u64, false));
    assert!(nvme_backing_fs_allowed_1022_ir(TMPFS_MAGIC as u64, true));
    assert!(nvme_backing_fs_allowed_1022_ir(0xEF53, false));

    // RAM drain gate u64::MAX saturation parity
    assert!(nvme_ram_gate_admits_after_writer_drain_1022_ir(
        u64::MAX,
        1,
        u64::MAX
    ));
    assert!(!nvme_ram_gate_admits_after_writer_drain_1022_ir(
        u64::MAX - 2,
        1,
        u64::MAX
    ));

    // Staging clamp, thread clamp, pipelined restore gate, lifecycle & active-transfer guards
    assert_eq!(nvme_clamp_evict_staging_bytes_1022_ir(0), 4096);
    assert_eq!(
        nvme_clamp_evict_staging_bytes_1022_ir(u64::MAX),
        MAX_EVICT_STAGING_BYTES as u64
    );
    assert_eq!(nvme_clamp_verify_threads_1022_ir(0), 1);
    assert_eq!(nvme_clamp_verify_threads_1022_ir(99), 4);
    assert!(nvme_should_use_pipelined_restore_1022_ir(true, 4, 4, 4));
    assert!(!nvme_should_use_pipelined_restore_1022_ir(false, 4, 4, 4));
    assert!(!nvme_should_use_pipelined_restore_1022_ir(true, 3, 4, 4));
    assert!(!nvme_should_use_pipelined_restore_1022_ir(true, 4, 3, 4));
    assert!(!nvme_should_use_pipelined_restore_1022_ir(true, 4, 4, 3));
    assert!(!nvme_evict_state_can_start_1022_ir(
        StreamingEvictState::Evicting.tag()
    ));
    assert!(nvme_evict_state_can_start_1022_ir(
        StreamingEvictState::Idle.tag()
    ));
    assert!(nvme_evict_state_can_restore_1022_ir(
        StreamingEvictState::Committed.tag()
    ));
    assert!(!nvme_evict_state_can_restore_1022_ir(
        StreamingEvictState::Aborted.tag()
    ));
    assert!(!nvme_evict_cell_bytes_valid_1022_ir(0, 4096));
    assert!(nvme_evict_cell_bytes_valid_1022_ir(4096, 4096));
    assert!(!nvme_evict_cell_bytes_valid_1022_ir(4097, 4096));
    assert!(!nvme_lru_write_possible_1022_ir(1, 0));
    assert!(nvme_lru_write_possible_1022_ir(1024, 1024));
    assert!(!nvme_lru_write_possible_1022_ir(1025, 1024));
    assert!(nvme_drop_superseded_allowed_1022_ir(0, 0));
    assert!(!nvme_drop_superseded_allowed_1022_ir(1, 0));
    assert!(!nvme_drop_superseded_allowed_1022_ir(0, 1));
}

#[test]
pub(super) fn streaming_disk_park_store_routing_budget_abort_corruption_and_tmpfs_846() {
    use crate::sticky_slot::{
        decide_prompt_park_route, PromptParkFit, PromptParkKey, PromptParkMode, PromptParkPool,
        PromptParkRoute,
    };

    // 1. Typed PromptParkFit separation & routing truth table (mirrors Lean 4 #846)
    let mut pool = PromptParkPool::new(1024);
    assert!(pool.holds_total_budget(1024));
    assert!(!pool.holds_total_budget(1025));
    assert_eq!(pool.classify_fit(512), PromptParkFit::FitsNow);
    assert_eq!(pool.classify_fit(1025), PromptParkFit::ExceedsTotalBudget);
    let zero_pool = PromptParkPool::new(0);
    assert_eq!(zero_pool.classify_fit(1), PromptParkFit::ExceedsTotalBudget);

    // Occupy 700 B so 600 B fits total budget (<=1024) but requires LRU eviction (>324 free)
    let k_fill = PromptParkKey::from_tokens("m", "nvfp4", &[1, 2, 3]);
    assert!(pool.park(
        k_fill,
        vec![1, 2, 3],
        crate::sticky_slot::ParkedPromptSnapshot {
            kv_bytes: vec![0u8; 600],
            recurrent_bytes: vec![0u8; 100],
        }
    ));
    assert_eq!(pool.classify_fit(300), PromptParkFit::FitsNow);
    assert_eq!(pool.classify_fit(600), PromptParkFit::FitsAfterEviction);
    assert_eq!(pool.classify_fit(1200), PromptParkFit::ExceedsTotalBudget);

    assert_eq!(
        decide_prompt_park_route(
            PromptParkMode::Auto,
            PromptParkFit::ExceedsTotalBudget,
            true
        ),
        PromptParkRoute::StreamDisk
    );
    assert_eq!(
        decide_prompt_park_route(
            PromptParkMode::Auto,
            PromptParkFit::ExceedsTotalBudget,
            false
        ),
        PromptParkRoute::Drop
    );
    assert_eq!(
        decide_prompt_park_route(PromptParkMode::Auto, PromptParkFit::FitsAfterEviction, true),
        PromptParkRoute::RamImage
    );
    assert_eq!(
        decide_prompt_park_route(PromptParkMode::Stream, PromptParkFit::FitsNow, true),
        PromptParkRoute::StreamDisk
    );
    assert_eq!(
        decide_prompt_park_route(
            PromptParkMode::Image,
            PromptParkFit::ExceedsTotalBudget,
            true
        ),
        PromptParkRoute::Drop
    );
    assert!(PromptParkMode::parse("auto").is_ok());
    assert!(PromptParkMode::parse("stream").is_ok());
    assert!(PromptParkMode::parse("image").is_ok());
    assert!(PromptParkMode::parse("bogus").is_err());

    // 2. StreamingDiskParkStore: bounded staging, 0-ULP roundtrip, LRU budget, abort, corruption
    let dir = std::env::temp_dir().join(format!(
        "leansonic_streaming_disk_park_846_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let mut store = StreamingDiskParkStore::open_checked(&dir, 40 * 1024, 8 * 1024, 1, true)
        .expect("open store");
    assert_eq!(store.staging_bytes(), 8 * 1024);

    let kv1: Vec<u8> = (0..18 * 1024)
        .map(|i| ((i * 17 + 3) & 0xff) as u8)
        .collect();
    let rec1: Vec<u8> = (0..6 * 1024)
        .map(|i| ((i * 29 + 11) & 0xff) as u8)
        .collect();
    let mut combined1 = kv1.clone();
    combined1.extend_from_slice(&rec1);
    let toks1: Vec<u32> = (100..164).collect();
    let k1 = PromptParkKey::from_tokens_with_loop("qwen4", "nvfp4", &toks1, "", 1);
    let mut yield_hits = 0usize;
    let rcpt = store
        .stream_park_byte_stream(
            k1.clone(),
            toks1.clone(),
            kv1.len(),
            rec1.len(),
            |off, dst| {
                dst.copy_from_slice(&combined1[off..off + dst.len()]);
                Ok(())
            },
            |_prog| {
                yield_hits += 1;
                Ok(())
            },
        )
        .expect("stream park 1");
    assert!(
        yield_hits >= 2,
        "must yield across 8 KiB chunks of 24 KiB payload"
    );
    assert_eq!(rcpt.total_bytes, 24 * 1024);
    assert_eq!(store.budget_state().total_disk_bytes, 24 * 1024);
    assert_eq!(store.budget_state().queued_write_bytes, 0);

    // 0-ULP prefix restore
    let mut query1 = toks1.clone();
    query1.push(999);
    let (rlen, snap, eff) = store
        .restore_longest_prefix_respelled_matching("qwen4", "nvfp4", &query1, "", 1, None, |_| true)
        .expect("restore ok")
        .expect("must hit");
    assert_eq!(rlen, toks1.len());
    assert!(eff.is_none());
    assert_eq!(snap.kv_bytes, kv1);
    assert_eq!(snap.recurrent_bytes, rec1);
    assert_eq!(store.budget_state().open_read_retained_bytes, 0);

    // 3. Client disconnect / mid-eviction abort must clean `.tmp`, release budget, leave `len == 1`
    let toks_abort: Vec<u32> = (500..564).collect();
    let k_abort = PromptParkKey::from_tokens_with_loop("qwen4", "nvfp4", &toks_abort, "", 1);
    let err = store
        .stream_park_byte_stream(
            k_abort,
            toks_abort,
            10 * 1024,
            2 * 1024,
            |_off, dst| {
                dst.fill(0xAB);
                Ok(())
            },
            |_prog| Err("client disconnected mid-eviction".to_string()),
        )
        .unwrap_err();
    assert!(err.contains("disconnected"));
    assert_eq!(store.aborts, 1);
    assert_eq!(store.budget_state().queued_write_bytes, 0);
    assert_eq!(store.len(), 1);

    // 4. Disk budget exhaustion fails closed cleanly
    let toks_huge: Vec<u32> = (700..764).collect();
    let k_huge = PromptParkKey::from_tokens_with_loop("qwen4", "nvfp4", &toks_huge, "", 1);
    assert!(store
        .stream_park_byte_stream(
            k_huge,
            toks_huge,
            50 * 1024,
            1024,
            |_, _| Ok(()),
            |_| Ok(()),
        )
        .is_err());

    // 5. Bit-flip corruption on disk must fail closed (Ok(None) + purge)
    let fin_path = dir.join(format!("sess_{:016x}.evict.bin", 1u64));
    let mut corrupt = fs::read(&fin_path).expect("read committed file");
    corrupt[40] ^= 0x01;
    fs::write(&fin_path, &corrupt).expect("write flipped byte");
    let after_corrupt = store
        .restore_longest_prefix_respelled_matching("qwen4", "nvfp4", &query1, "", 1, None, |_| true)
        .expect("corrupt restore fails closed to Ok(None)");
    assert!(after_corrupt.is_none(), "1-bit flip must fail closed");
    assert_eq!(store.len(), 0);
    assert_eq!(store.budget_state().total_disk_bytes, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn streaming_evictor_sha256_backends_cross_read_byte_identical_861() {
    let dir = std::env::temp_dir().join(format!("leansonic_sha_cross_861_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let payload: Vec<u8> = (0..(130 * 1024 + 55))
        .map(|i| ((i * 73 + 19) % 251) as u8)
        .collect();

    let backends = [
        Sha256Backend::LegacyAllocScalar,
        Sha256Backend::BorrowedScalar,
        Sha256Backend::Auto,
    ];
    let mut raw_files: Vec<Vec<u8>> = Vec::new();
    let mut footers: Vec<String> = Vec::new();

    for (idx, &backend) in backends.iter().enumerate() {
        let mut ev = StreamingDiskEvictor::open(&dir, 32 * 1024, 100).unwrap();
        ev.set_sha256_backend(backend);
        let sid = 1000u64;
        let rcpt = ev
            .evict_stream_bytes(
                sid,
                payload.len(),
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        footers.push(rcpt.payload_sha256.clone());
        let file_bytes = fs::read(dir.join(format!("sess_{sid:016x}.evict.bin"))).unwrap();
        raw_files.push(file_bytes);

        // Cross-read the file written by `backend` using EVERY other backend!
        for &reader_backend in &backends {
            ev.set_sha256_backend(reader_backend);
            let restored = ev
                .restore_stream_bytes(sid)
                .unwrap()
                .expect("cross-backend restore must succeed");
            assert_eq!(
                restored, payload,
                "cross-backend payload mismatch writer={backend:?} reader={reader_backend:?} idx={idx}"
            );
        }
    }
    // Files written by A, B, and C must be 100% byte-for-byte identical!
    assert_eq!(footers[0], footers[1]);
    assert_eq!(footers[0], footers[2]);
    assert_eq!(raw_files[0], raw_files[1]);
    assert_eq!(raw_files[0], raw_files[2]);

    // Corruption & truncation fail closed across all backends
    let fin = dir.join(format!("sess_{:016x}.evict.bin", 1000u64));
    let mut bad = raw_files[0].clone();
    bad[24 + 777] ^= 0x01;
    fs::write(&fin, &bad).unwrap();
    let mut ev = StreamingDiskEvictor::open(&dir, 32 * 1024, 100).unwrap();
    ev.states.insert(1000, StreamingEvictState::Committed);
    for &backend in &backends {
        ev.set_sha256_backend(backend);
        assert!(
            ev.restore_stream_bytes(1000).unwrap().is_none(),
            "1-bit corruption must fail closed on {backend:?}"
        );
    }
    // Short-read / truncation
    fs::write(&fin, &raw_files[0][..raw_files[0].len() - 1]).unwrap();
    for &backend in &backends {
        ev.set_sha256_backend(backend);
        assert!(
            ev.restore_stream_bytes(1000).unwrap().is_none(),
            "1-byte truncation must fail closed on {backend:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn direct_split_disk_restore_boundaries_corruption_eof_and_zero_leak_862() {
    let dir =
        std::env::temp_dir().join(format!("leansonic_direct_split_862_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    // Test exact boundary cases around chunk_stride = 32 KiB:
    // - kv_len = 0 (all recurrent), rec_len = 0 (all kv)
    // - kv_len = stride - 1, stride, stride + 1 (exact straddling & non-straddling boundaries)
    // - unaligned odd lengths across multiple chunks
    let stride = 32 * 1024usize;
    let cases: &[(usize, usize)] = &[
        (0, 129),
        (129, 0),
        (stride - 1, 1),
        (stride - 1, 777),
        (stride, 777),
        (stride + 1, 777),
        (2 * stride + 13, 2 * stride + 55),
        (stride - 65, stride + 131),
    ];

    let mut store =
        StreamingDiskParkStore::open_checked(&dir, 64 * 1024 * 1024, stride, 100, true).unwrap();

    for (case_idx, &(kv_len, rec_len)) in cases.iter().enumerate() {
        let kv_ref: Vec<u8> = (0..kv_len)
            .map(|i| ((i * 131 + case_idx * 17 + 3) % 251) as u8)
            .collect();
        let rec_ref: Vec<u8> = (0..rec_len)
            .map(|i| ((i * 73 + case_idx * 29 + 11) % 251) as u8)
            .collect();
        let tokens: Vec<u32> = (0..16).map(|t| (case_idx * 100 + t + 1) as u32).collect();
        let mut prompt = tokens.clone();
        prompt.push(9999);
        let key = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
            "qwen4", "fp16", &tokens, "", 1,
        );
        let mut full = Vec::with_capacity(kv_len + rec_len);
        full.extend_from_slice(&kv_ref);
        full.extend_from_slice(&rec_ref);
        store
            .stream_park_byte_stream(
                key,
                tokens.clone(),
                kv_len,
                rec_len,
                |off, dst| {
                    dst.copy_from_slice(&full[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        // Compare LegacyDoubleCopy vs DirectSplitRead byte-for-byte
        store.set_restore_strategy(DiskRestoreStrategy::LegacyDoubleCopy);
        let (r_leg, snap_leg, _) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                "fp16",
                &prompt,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("legacy restore hit");
        store.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
        let (r_dir, snap_dir, _) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                "fp16",
                &prompt,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("direct restore hit");

        assert_eq!(r_leg, tokens.len());
        assert_eq!(r_dir, tokens.len());
        assert_eq!(snap_dir.kv_bytes, kv_ref, "kv mismatch case={case_idx}");
        assert_eq!(
            snap_dir.recurrent_bytes, rec_ref,
            "rec mismatch case={case_idx}"
        );
        assert_eq!(snap_dir.kv_bytes, snap_leg.kv_bytes);
        assert_eq!(snap_dir.recurrent_bytes, snap_leg.recurrent_bytes);
        assert_eq!(store.budget_state().open_read_retained_bytes, 0);
    }

    // Fail-closed negative cases: 1-bit flip in KV, 1-bit flip in rec, 1-byte truncation,
    // 1-byte trailing garbage, and header total mismatch — all must fail closed with
    // open_read_retained_bytes == 0 and NO restores increment!
    let fail_modes = [
        "flip_kv",
        "flip_rec",
        "truncate",
        "trailing_byte",
        "bad_hdr",
    ];
    for (idx, &fm) in fail_modes.iter().enumerate() {
        let kv_len = stride + 17;
        let rec_len = stride + 29;
        let full: Vec<u8> = (0..(kv_len + rec_len))
            .map(|i| ((i * 53 + idx) % 251) as u8)
            .collect();
        let tokens: Vec<u32> = (0..16).map(|t| (50_000 + idx * 100 + t) as u32).collect();
        let mut prompt = tokens.clone();
        prompt.push(8888);
        let key = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
            "qwen4", "fp16", &tokens, "", 1,
        );
        let rcpt = store
            .stream_park_byte_stream(
                key,
                tokens.clone(),
                kv_len,
                rec_len,
                |off, dst| {
                    dst.copy_from_slice(&full[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let fin = dir.join(format!("sess_{:016x}.evict.bin", rcpt.session_id));
        let mut raw = fs::read(&fin).unwrap();
        match fm {
            "flip_kv" => raw[24 + stride - 1] ^= 0x80,
            "flip_rec" => raw[24 + kv_len + 5] ^= 0x01,
            "truncate" => {
                raw.pop();
            }
            "trailing_byte" => raw.push(0x42),
            "bad_hdr" => {
                let fake_len = (kv_len + rec_len + 1) as u64;
                raw[16..24].copy_from_slice(&fake_len.to_le_bytes());
            }
            _ => unreachable!(),
        }
        fs::write(&fin, &raw).unwrap();

        let restores_before = store.restores;
        let tick_before = store.tick;
        store.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
        let res = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                "fp16",
                &prompt,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap();
        assert!(res.is_none(), "mode={fm} must fail closed to Ok(None)");
        assert_eq!(
            store.restores, restores_before,
            "mode={fm} must not increment restores"
        );
        assert_eq!(
            store.tick, tick_before,
            "mode={fm} must not mutate LRU tick"
        );
        assert_eq!(
            store.budget_state().open_read_retained_bytes,
            0,
            "mode={fm} must release open_read_retained_bytes"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "Pure-restore LD_PRELOAD peak-live-bytes harness for #862"]
pub(super) fn bench_restore_alloc_peak_862() {
    let dir = std::env::var("BENCH_862_ALLOC_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_alloc_peak_862".to_string());
    let arm = std::env::var("BENCH_862_ALLOC_ARM").unwrap_or_else(|_| "B".to_string());
    let kv_len: usize = 1_384_120_344; // exact 64K FP16 Qwen4 KV size
    let rec_len: usize = 67_031_232; // exact 64K FP16 Qwen4 ExactFp32 GDN size
    let _ = fs::remove_dir_all(&dir);

    let mut store = StreamingDiskParkStore::open_checked(
        &dir,
        4 * 1024 * 1024 * 1024,
        MAX_EVICT_STAGING_BYTES,
        100,
        true,
    )
    .unwrap();
    let tokens: Vec<u32> = (0..64).map(|i| i + 1).collect();
    let mut prompt = tokens.clone();
    prompt.push(9999);
    let key =
        crate::sticky_slot::PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &tokens, "", 1);
    // Stream synthetic 64K FP16 payload to disk using ONLY <= 32 MiB staging (zero 1.45 GB alloc!)
    store
        .stream_park_byte_stream(
            key,
            tokens,
            kv_len,
            rec_len,
            |off, dst| {
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = ((off + i) % 251) as u8;
                }
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

    let strat = if arm == "A" {
        DiskRestoreStrategy::LegacyDoubleCopy
    } else {
        DiskRestoreStrategy::DirectSplitRead
    };
    store.set_restore_strategy(strat);
    store.set_sha256_backend(Sha256Backend::Auto);

    for _ in 0..5 {
        let (_, snap, _) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                "fp16",
                &prompt,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("disk hit");
        assert_eq!(snap.kv_bytes.len(), kv_len);
        assert_eq!(snap.recurrent_bytes.len(), rec_len);
        drop(snap);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn parallel_sha256_disk_restore_byte_identical_and_fail_closed_878() {
    // 1. Partition invariants across 1..=64 chunks x 1..=4 workers
    for n in 1usize..=64 {
        for w in 1usize..=4 {
            let parts = partition_sha256_chunk_ranges_878(n, w);
            assert_eq!(parts.len(), w.min(n));
            let mut cur = 0usize;
            for (lo, hi) in parts {
                assert_eq!(lo, cur);
                assert!(hi > lo);
                cur = hi;
            }
            assert_eq!(cur, n);
        }
    }

    // 2. Boundary ±1 B, short tail, empty rec/kv across 1 vs 2 vs 4 threads
    let base_dir =
        std::env::temp_dir().join(format!("leansonic_par_sha_878_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_dir);
    let stride = 4096usize;
    let cases: &[(usize, usize)] = &[
        (stride * 8, stride * 2),
        (stride * 8 - 1, stride * 2 + 1),
        (stride * 8 + 1, stride * 2 - 1),
        (stride * 9 + 17, 33),
        (stride * 11, 0),
        (0, stride * 11),
        (1, stride * 10 + 5),
        (stride * 10 + 5, 1),
    ];
    for (ci, &(kv_len, rec_len)) in cases.iter().enumerate() {
        let dir = base_dir.join(format!("c{ci}"));
        let mut ev = StreamingDiskEvictor::open(&dir, stride, 100).unwrap();
        let kv: Vec<u8> = (0..kv_len).map(|i| ((i * 37 + ci) % 251) as u8).collect();
        let rec: Vec<u8> = (0..rec_len)
            .map(|i| ((i * 53 + ci + 7) % 241) as u8)
            .collect();
        let mut merged = Vec::with_capacity(kv_len + rec_len);
        merged.extend_from_slice(&kv);
        merged.extend_from_slice(&rec);
        ev.evict_stream_bytes(
            1,
            merged.len(),
            |off, dst| {
                dst.copy_from_slice(&merged[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

        for &t in &[1usize, 2, 4] {
            ev.set_sha256_verify_threads(t);
            let (rk, rr) = ev
                .restore_stream_bytes_into_pair(1, kv_len, rec_len)
                .unwrap()
                .expect("valid restore must succeed");
            assert_eq!(rk, kv, "kv mismatch case={ci} threads={t}");
            assert_eq!(rr, rec, "rec mismatch case={ci} threads={t}");
        }

        // 3. 1-bit flip must fail closed across all thread counts
        let path = ev.final_path(1);
        let mut raw = fs::read(&path).unwrap();
        let mid = 24 + (kv_len + rec_len) / 2;
        raw[mid] ^= 0x01;
        fs::write(&path, &raw).unwrap();
        for &t in &[1usize, 2, 4] {
            ev.set_sha256_verify_threads(t);
            assert!(
                ev.restore_stream_bytes_into_pair(1, kv_len, rec_len)
                    .unwrap()
                    .is_none(),
                "1-bit corruption must return None for threads={t}"
            );
        }
    }
    let _ = fs::remove_dir_all(&base_dir);
}

/// Exhaustive CPU correctness test for Issue `#910` (`PipelinedRead1Sha3` & `ChunkedPostRead4T`):
/// Tests boundary `±1 B`, empty KV, empty rec, terminal short chunk, 1-bit flip corruption,
/// short read, trailing extra byte, and zero process-wide worker permit leak.
#[test]
pub(super) fn pipelined_disk_restore_910_boundaries_corruption_short_read_and_zero_permit_leak() {
    let base_dir =
        std::env::temp_dir().join(format!("leansonic_pipelined_910_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_dir);
    let stride = 8192usize;
    static TEST_POOL_910: AtomicUsize = AtomicUsize::new(0);
    let mut ev = StreamingDiskEvictor::open(&base_dir, stride, 50).unwrap();
    ev.permit_pool = &TEST_POOL_910;
    ev.set_sha256_verify_threads(4);
    let cases: &[(usize, usize)] = &[
        (stride * 3 - 1, stride * 2 + 13),
        (stride * 3, stride * 2 + 13),
        (stride * 3 + 1, stride * 2 + 13),
        (0, stride * 5 + 7),
        (stride * 5 + 7, 0),
        (stride * 7 + 3, 1),
    ];
    for (idx, &(kv_len, rec_len)) in cases.iter().enumerate() {
        let sid = (idx + 1) as u64;
        let total = kv_len + rec_len;
        let raw: Vec<u8> = (0..total)
            .map(|i| ((i * 131 + idx * 17) & 0xff) as u8)
            .collect();
        ev.evict_stream_bytes(
            sid,
            total,
            |off, dst| {
                dst.copy_from_slice(&raw[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

        for mode in [
            DiskRestorePipelineMode::PostRead4T,
            DiskRestorePipelineMode::ChunkedPostRead4T,
            DiskRestorePipelineMode::PipelinedRead1Sha3,
        ] {
            ev.set_restore_pipeline_mode(mode);
            let (kv_out, rec_out) = ev
                .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                .unwrap()
                .unwrap_or_else(|| panic!("valid file must restore under mode={mode:?}"));
            assert_eq!(kv_out, &raw[..kv_len]);
            assert_eq!(rec_out, &raw[kv_len..]);
            assert!(
                ACTIVE_SHA256_VERIFY_WORKERS.load(Ordering::Acquire)
                    <= MAX_EXTRA_SHA256_VERIFY_WORKERS
            );
        }
    }

    // Fault injection on case 0: 1-bit flip, trailing extra byte, and short read (truncated).
    // Repeat 4x each (> MAX_EXTRA_SHA256_VERIFY_WORKERS = 3) so any leaked permit would exhaust
    // the process-wide pool!
    let p = ev.final_path(1);
    let orig = fs::read(&p).unwrap();
    let (kv_len, rec_len) = cases[0];
    ev.set_restore_pipeline_mode(DiskRestorePipelineMode::PipelinedRead1Sha3);

    let mut flipped = orig.clone();
    flipped[24 + stride + 5] ^= 0x01;
    fs::write(&p, &flipped).unwrap();
    for _ in 0..4 {
        assert!(ev
            .restore_stream_bytes_into_pair(1, kv_len, rec_len)
            .unwrap()
            .is_none());
    }

    let mut extra = orig.clone();
    extra.push(0xAA);
    fs::write(&p, &extra).unwrap();
    for _ in 0..4 {
        assert!(ev
            .restore_stream_bytes_into_pair(1, kv_len, rec_len)
            .unwrap()
            .is_none());
    }

    fs::write(&p, &orig[..24 + stride * 2 + 10]).unwrap();
    for _ in 0..4 {
        assert!(ev
            .restore_stream_bytes_into_pair(1, kv_len, rec_len)
            .unwrap()
            .is_none());
    }

    // Verify permits were never leaked using this test's isolated pool (zero cross-test contention, `#1220`).
    let guard = Sha256WorkerPermit::try_acquire_in(ev.permit_pool, MAX_EXTRA_SHA256_VERIFY_WORKERS);
    assert_eq!(
        guard.reserved, MAX_EXTRA_SHA256_VERIFY_WORKERS,
        "Sha256WorkerPermit leaked after repeated pipelined fault injections!"
    );
    drop(guard);

    let _ = fs::remove_dir_all(&base_dir);
}

/// Exhaustive CPU correctness test for Issue `#919` (`DiskEvictOverlapMode`):
/// Tests boundary `±1 B`, short terminal chunk, exact byte-for-byte file identity across
/// Arms A/B/C, `#910` cross-restore parity, restore-priority fallback when restore holds
/// permits, `on_yield` cancel cleanup (zero `.tmp` residue), and zero permit leaks.
#[test]
pub(super) fn evict_overlap_write_sha_919_parity_boundaries_restore_priority_and_faults() {
    let base_dir = std::env::temp_dir().join(format!(
        "leansonic_evict_overlap_919_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    let stride = 8192usize;
    static TEST_POOL_919: AtomicUsize = AtomicUsize::new(0);
    let mut ev = StreamingDiskEvictor::open(&base_dir, stride, 50).unwrap();
    ev.permit_pool = &TEST_POOL_919;
    ev.set_sha256_verify_threads(4);

    let lengths = [stride * 3 - 1, stride * 3, stride * 3 + 1, stride * 5 + 7];
    for (idx, &total) in lengths.iter().enumerate() {
        let raw: Vec<u8> = (0..total)
            .map(|i| ((i * 197 + idx * 29 + 5) & 0xff) as u8)
            .collect();
        let mut ref_bytes = Vec::new();
        let mut ref_sha = String::new();
        for (mi, mode) in [
            DiskEvictOverlapMode::SerialInline,
            DiskEvictOverlapMode::OverlapWriteSha,
            DiskEvictOverlapMode::SerialWorkerSha,
        ]
        .iter()
        .enumerate()
        {
            let sid = (idx * 10 + mi + 1) as u64;
            ev.set_evict_overlap_mode(*mode);
            let rcpt = ev
                .evict_stream_bytes(
                    sid,
                    total,
                    |off, dst| {
                        dst.copy_from_slice(&raw[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            let file_bytes = fs::read(ev.final_path(sid)).unwrap();
            if mi == 0 {
                ref_bytes = file_bytes.clone();
                ref_sha = rcpt.payload_sha256.clone();
            } else {
                assert_eq!(rcpt.payload_sha256, ref_sha, "footer mismatch for {mode:?}");
                // Bytes after 16-byte magic+sid header must be 100% identical
                assert_eq!(&file_bytes[16..], &ref_bytes[16..]);
            }
            // Cross-verify with `#910` PipelinedRead1Sha3 restore!
            ev.set_restore_pipeline_mode(DiskRestorePipelineMode::PipelinedRead1Sha3);
            let kv_len = total / 2;
            let rec_len = total - kv_len;
            let (kv_out, rec_out) = ev
                .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                .unwrap()
                .expect("cross-restore with #910 must succeed");
            assert_eq!(kv_out, &raw[..kv_len]);
            assert_eq!(rec_out, &raw[kv_len..]);
        }
    }

    // Restore-priority fallback: holding a restore permit forces eviction to run SerialInline cleanly.
    {
        let _restore_guard = Sha256WorkerPermit::try_acquire_in(ev.permit_pool, 1);
        ev.set_evict_overlap_mode(DiskEvictOverlapMode::OverlapWriteSha);
        let total = stride * 4 + 3;
        let raw: Vec<u8> = (0..total).map(|i| (i & 0xff) as u8).collect();
        let rcpt = ev
            .evict_stream_bytes(
                900,
                total,
                |off, dst| {
                    dst.copy_from_slice(&raw[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(rcpt.total_bytes, total);
    }

    // Mid-eviction cancel via `on_yield`: must remove `.tmp`, mark Aborted, and not leak permit.
    ev.set_evict_overlap_mode(DiskEvictOverlapMode::OverlapWriteSha);
    let total = stride * 4;
    let err = ev
        .evict_stream_bytes(
            901,
            total,
            |_off, dst| {
                dst.fill(0x5A);
                Ok(())
            },
            |p| {
                if p.chunks_written >= 2 {
                    Err("injected cancel".to_string())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
    assert!(err.contains("injected cancel"));
    assert!(
        !ev.tmp_path(901).exists(),
        "aborted .tmp must be cleaned up"
    );
    assert!(
        !ev.final_path(901).exists(),
        "aborted evict must not publish final file"
    );
    assert_eq!(ev.state(901), StreamingEvictState::Aborted);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
pub(super) fn streaming_evictor_tmpfs_guard_regression_846() {
    // 6. On Linux, StreamingDiskParkStore::open_checked(..., false) must reject /dev/shm tmpfs
    #[cfg(target_os = "linux")]
    {
        let shm_probe = Path::new("/dev/shm").join(format!(
            "leansonic_stream_park_tmpfs_846_{}",
            std::process::id()
        ));
        if probe_linux_statfs_type(Path::new("/dev/shm")) == Some(TMPFS_MAGIC) {
            let err = StreamingDiskParkStore::open_checked(
                &shm_probe,
                1024 * 1024 * 1024,
                MAX_EVICT_STAGING_BYTES,
                100,
                false,
            )
            .err()
            .expect("StreamingDiskParkStore must fail-closed on tmpfs");
            assert!(err.contains("tmpfs"));
            assert!(!shm_probe.exists());
        }
    }
}

#[test]
pub(super) fn streaming_disk_park_drop_superseded_preserves_unrelated_and_open_reads_966() {
    let base_dir = std::env::temp_dir().join(format!(
        "leansonic_stream_park_superseded_966_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    let snap_bytes = 4096usize;
    // Disk budget fits strictly 2 snapshots (8192 B).
    let mut store =
        StreamingDiskParkStore::open_checked(&base_dir, 2 * snap_bytes, 4096, 100, true)
            .expect("open StreamingDiskParkStore");

    let sys: Vec<u32> = (1..=20).collect();
    let mut turn1_a = sys.clone();
    turn1_a.extend(100..170);
    turn1_a.extend(900..910);
    let key1_a = crate::sticky_slot::PromptParkKey::from_tokens("q4", "int8", &turn1_a);
    store
        .stream_park_byte_stream(
            key1_a,
            turn1_a.clone(),
            snap_bytes,
            0,
            |_off, dst| {
                dst.fill(0x11);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park turn1_a");

    let mut sess_b = sys.clone();
    sess_b.extend(2000..2080);
    let key_b = crate::sticky_slot::PromptParkKey::from_tokens("q4", "int8", &sess_b);
    store
        .stream_park_byte_stream(
            key_b,
            sess_b.clone(),
            snap_bytes,
            0,
            |_off, dst| {
                dst.fill(0x22);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park sess_b");

    let mut turn2_a = sys.clone();
    turn2_a.extend(100..170);
    turn2_a.extend(950..980);
    let key2_a = crate::sticky_slot::PromptParkKey::from_tokens("q4", "int8", &turn2_a);

    // Guard: while an open read retains budget, drop_superseded MUST refuse deletion.
    store.budget.open_read_retained_bytes = 128;
    assert_eq!(store.drop_superseded(&key2_a, &turn2_a, &[90]), 0);
    assert_eq!(store.len(), 2);
    store.budget.open_read_retained_bytes = 0;

    // Now park Turn 2 with checkpoint at 90: Turn 1 is reclaimed, Session B stays intact (0 LRU evictions).
    store
        .stream_park_byte_stream_with_checkpoints(
            key2_a,
            turn2_a.clone(),
            snap_bytes,
            0,
            &[90],
            |_off, dst| {
                dst.fill(0x33);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park turn2_a reclaiming turn1_a");

    assert_eq!(store.superseded_drops, 1);
    assert_eq!(store.evictions, 0);
    assert_eq!(store.len(), 2);
    assert_eq!(store.budget.total_disk_bytes, 2 * snap_bytes);
    let mut query_b = sess_b.clone();
    query_b.push(9999);
    assert_eq!(
        store.peek_longest_prefix_len("q4", "int8", &query_b, "", 1),
        sess_b.len()
    );

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
pub(super) fn red_green_1041_reused_segments_survive_replace_and_eviction() {
    use crate::generated_low_ir::nvme_segment_can_delete_1041;

    // 1. Differential parity against Lean's exact `(oldRefs, newRefs, releaseCount)` refcount model
    for old_refs in 0u64..=6 {
        for new_refs in 0u64..=4 {
            for rel in 0u64..=6 {
                let lean_rem = old_refs.saturating_sub(rel) + new_refs;
                assert_eq!(
                    nvme_segment_can_delete_1041(old_refs, new_refs, rel),
                    lean_rem == 0,
                    "Lean model mismatch for old={old_refs}, new={new_refs}, rel={rel}"
                );
            }
        }
    }
    assert!(!nvme_segment_can_delete_1041(u64::MAX, 1, u64::MAX));
    assert!(nvme_segment_can_delete_1041(u64::MAX, 0, u64::MAX));

    // 2. Mutation-killing check: releasing old refs BEFORE securing new_refs (`new_refs = 0`)
    //    erroneously marks a reused segment (`old=1, new=1, rel=1`) as deletable!
    assert!(
        nvme_segment_can_delete_1041(1, 0, 1),
        "unpinned release-before-acquire mutation would delete reused segment"
    );
    assert!(
        !nvme_segment_can_delete_1041(1, 1, 1),
        "Lean SSOT guard must preserve reused segment when new_refs > 0"
    );

    // 3. Exact 3 reproduction cases from Issue #1041:
    let scope = PrefixCacheScope::new("m", "q", 1);
    let seg_a = vec![1u8; 4096];
    let seg_b = vec![2u8; 4096];
    let seg_c = vec![3u8; 4096];
    let mut ab = Vec::with_capacity(8192);
    ab.extend_from_slice(&seg_a);
    ab.extend_from_slice(&seg_b);
    let mut ac = Vec::with_capacity(8192);
    ac.extend_from_slice(&seg_a);
    ac.extend_from_slice(&seg_c);

    struct Case1041<'a> {
        tag: &'a str,
        budget: usize,
        tok2: &'a [u32],
        kv2: &'a [u8],
        want_reused: usize,
        want_disk_after: usize,
    }
    let cases = [
        Case1041 {
            tag: "same_key_replace_8k",
            budget: 8192,
            tok2: &[1],
            kv2: &ab,
            want_reused: 8192,
            want_disk_after: 8192,
        },
        Case1041 {
            tag: "evict_reused_seg_8k",
            budget: 8192,
            tok2: &[2],
            kv2: &ac,
            want_reused: 4096,
            want_disk_after: 8192,
        },
        Case1041 {
            tag: "no_evict_reused_seg_12k",
            budget: 12288,
            tok2: &[2],
            kv2: &ac,
            want_reused: 4096,
            want_disk_after: 12288,
        },
    ];

    for Case1041 {
        tag,
        budget,
        tok2,
        kv2,
        want_reused,
        want_disk_after,
    } in cases
    {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_nvme_prefix_1041_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        {
            let mut cache =
                NvmePrefixCache::open_with_segment_size(&dir, budget, 1, 4096).expect("open cache");
            let r1 = cache
                .store_prefix(&scope, &[1], &ab, &[])
                .expect("store 1")
                .expect("receipt 1");
            assert_eq!(r1.bytes_written_new, 8192);
            let got1 = cache
                .restore_longest_prefix(&scope, &[1])
                .expect("restore 1")
                .expect("must restore 1");
            assert_eq!(got1.kv_bytes, ab);

            let r2 = cache
                .store_prefix(&scope, tok2, kv2, &[])
                .expect("store 2")
                .expect("receipt 2");
            assert_eq!(r2.bytes_deduplicated, want_reused, "{tag}: reused bytes");
            assert_eq!(
                cache.total_disk_bytes(),
                want_disk_after,
                "{tag}: total_disk_bytes after store 2"
            );

            let got2 = cache
                .restore_longest_prefix(&scope, tok2)
                .expect("restore 2 immediate")
                .unwrap_or_else(|| {
                    panic!("{tag}: immediate restore_longest_prefix returned None (reused segment deleted!)")
                });
            assert_eq!(got2.kv_bytes, kv2, "{tag}: immediate restore bytes");
            assert!(got2.recurrent_bytes.is_empty());
        }

        // Reopen from disk and verify exact durability
        {
            let mut reopened = NvmePrefixCache::open_with_segment_size(&dir, budget, 1, 4096)
                .expect("reopen cache");
            assert_eq!(
                reopened.total_disk_bytes(),
                want_disk_after,
                "{tag}: reopened total_disk_bytes"
            );
            let got_reopen = reopened
                .restore_longest_prefix(&scope, tok2)
                .expect("restore 2 reopen")
                .unwrap_or_else(|| panic!("{tag}: reopened restore_longest_prefix returned None!"));
            assert_eq!(got_reopen.kv_bytes, kv2, "{tag}: reopened restore bytes");
            assert!(got_reopen.recurrent_bytes.is_empty());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
pub(super) fn red_green_1051_manifest_write_and_rename_abort_rollback_preserves_budget_and_shared_segs(
) {
    use crate::generated_low_ir::{
        nvme_segment_can_delete_on_store_outcome_1051, nvme_segment_post_store_refs_1051,
    };

    // 1. Lean 4 LowRustIR oracle parity & mutation boundary checks (#1051):
    for committed_refs in 0u64..=4 {
        for pending_new in 0u64..=4 {
            for committed in [false, true] {
                let want_post = if committed {
                    committed_refs.saturating_add(pending_new)
                } else {
                    committed_refs
                };
                let want_del = want_post == 0;
                assert_eq!(
                    nvme_segment_post_store_refs_1051(committed_refs, pending_new, committed),
                    want_post
                );
                assert_eq!(
                    nvme_segment_can_delete_on_store_outcome_1051(
                        committed_refs,
                        pending_new,
                        committed
                    ),
                    want_del
                );
            }
        }
    }
    // Mutant witness: unshared abort (0, 1, false) MUST delete; shared abort (1, 1, false) MUST keep!
    assert!(nvme_segment_can_delete_on_store_outcome_1051(0, 1, false));
    assert!(!nvme_segment_can_delete_on_store_outcome_1051(1, 1, false));
    assert!(!nvme_segment_can_delete_on_store_outcome_1051(0, 1, true));

    let scope = PrefixCacheScope::new("m", "q", 1);
    let key1 = compute_block_hash_chain(&scope, &[1], 1)[0].clone();

    // 2. Exact #1051 reproduction Cases A (`.manifest.tmp` write fail) & B (`.manifest` rename fail):
    for (tag, blocker_name) in [
        ("write_tmp_fail", format!("{key1}.manifest.tmp")),
        ("rename_final_fail", format!("{key1}.manifest")),
    ] {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_nvme_prefix_1051_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cache =
            NvmePrefixCache::open_with_segment_size(&dir, 4096, 1, 4096).expect("open cache");
        let blocker = dir.join("manifests").join(&blocker_name);
        fs::create_dir_all(&blocker).expect("create blocker dir");

        let err = cache
            .store_prefix(&scope, &[1], &[1u8; 4096], &[])
            .unwrap_err();
        assert!(
            err.contains("write manifest") || err.contains("rename manifest"),
            "{tag}: unexpected err {err}"
        );
        assert_eq!(
            cache.manifests.len(),
            0,
            "{tag}: failed store must leave 0 manifests"
        );
        assert_eq!(
            cache.live_segments.len(),
            0,
            "{tag}: unshared aborted segment must be unlinked"
        );
        assert_eq!(
            cache.total_disk_bytes(),
            0,
            "{tag}: disk usage must return to 0 after aborted manifest store"
        );
        assert!(
            !dir.join("manifests")
                .join(format!("{key1}.manifest.tmp"))
                .is_file(),
            "{tag}: stale .manifest.tmp file must not remain"
        );

        // Remove injected fault and verify subsequent stores [2] and [3] succeed and restore exact bytes!
        fs::remove_dir(&blocker).expect("remove blocker dir");
        for (tok, val) in [(2u32, 2u8), (3u32, 3u8)] {
            let data = vec![val; 4096];
            let receipt = cache
                .store_prefix(&scope, &[tok], &data, &[])
                .unwrap_or_else(|e| panic!("{tag}: store tok={tok} failed: {e}"))
                .unwrap_or_else(|| {
                    panic!("{tag}: store tok={tok} returned Ok(None) (leaked budget!)")
                });
            assert_eq!(receipt.bytes_written_new, 4096);
            let restored = cache
                .restore_longest_prefix(&scope, &[tok])
                .expect("restore ok")
                .expect("must restore after recovery");
            assert_eq!(restored.kv_bytes, data);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // 3. Shared-segment preservation on abort: manifest 1 commits `seg_a`; manifest 2 shares
    //    `seg_a` + adds `seg_b` and aborts at rename -> `seg_b` reclaimed, `seg_a` strictly intact!
    let dir = std::env::temp_dir().join(format!(
        "leansonic_nvme_prefix_1051_shared_abort_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let mut cache =
        NvmePrefixCache::open_with_segment_size(&dir, 8192, 1, 4096).expect("open shared");
    let seg_a = vec![10u8; 4096];
    let seg_b = vec![20u8; 4096];
    let mut ab = Vec::with_capacity(8192);
    ab.extend_from_slice(&seg_a);
    ab.extend_from_slice(&seg_b);

    cache
        .store_prefix(&scope, &[1], &seg_a, &[])
        .expect("commit 1")
        .expect("receipt 1");
    assert_eq!(cache.total_disk_bytes(), 4096);

    let key2 = compute_block_hash_chain(&scope, &[2], 1)[0].clone();
    let blocker2 = dir.join("manifests").join(format!("{key2}.manifest"));
    fs::create_dir_all(&blocker2).expect("create rename blocker for key2");

    assert!(cache.store_prefix(&scope, &[2], &ab, &[]).is_err());
    assert_eq!(cache.manifests.len(), 1);
    assert_eq!(cache.live_segments.len(), 1);
    assert_eq!(cache.total_disk_bytes(), 4096);

    // Existing committed manifest 1 sharing `seg_a` must still restore bit-exact!
    let got1 = cache
        .restore_longest_prefix(&scope, &[1])
        .expect("restore 1")
        .expect("shared seg_a must never be deleted on aborted store 2");
    assert_eq!(got1.kv_bytes, seg_a);

    // Removing blocker lets key2 commit cleanly using deduplicated `seg_a` + fresh `seg_b`.
    fs::remove_dir(&blocker2).expect("remove blocker2");
    let r2 = cache
        .store_prefix(&scope, &[2], &ab, &[])
        .expect("retry key2")
        .expect("receipt key2");
    assert_eq!(r2.bytes_deduplicated, 4096);
    assert_eq!(r2.bytes_written_new, 4096);
    assert_eq!(cache.total_disk_bytes(), 8192);
    let got2 = cache
        .restore_longest_prefix(&scope, &[2])
        .expect("restore 2")
        .expect("must restore key2");
    assert_eq!(got2.kv_bytes, ab);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn red_green_1059_pre_read_filter_avoids_io_preserves_entry_and_matches_post_filter() {
    use crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir;
    use crate::sticky_slot::{PromptParkKey, TokenByteDecoder};

    struct ToyRespellDecoder;
    impl TokenByteDecoder for ToyRespellDecoder {
        fn token_bytes(&self, tok: u32) -> &[u8] {
            match tok {
                1 => b"a",
                2 => b"b",
                3 => b"ab",
                4 => b"c",
                _ => b"x",
            }
        }
        fn is_special_token(&self, _id: u32) -> bool {
            false
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "leansonic_nvme_pre_read_1059_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);

    let mut store =
        StreamingDiskParkStore::open_checked(&dir, 64 * 1024 * 1024, 1024 * 1024, 100, true)
            .expect("open streaming disk park store");

    let mk_key = |toks: &[u32]| PromptParkKey::from_tokens_with_loop("q4", "fp16", toks, "", 1);
    let payload_kv = vec![0x5Au8; 16_384];
    let payload_rec = vec![0xA5u8; 4_096];
    let payload_total = payload_kv.len() + payload_rec.len();

    let park_entry = |st: &mut StreamingDiskParkStore, toks: Vec<u32>| {
        let mut full = Vec::with_capacity(payload_total);
        full.extend_from_slice(&payload_kv);
        full.extend_from_slice(&payload_rec);
        let k = mk_key(&toks);
        st.stream_park_byte_stream(
            k,
            toks,
            payload_kv.len(),
            payload_rec.len(),
            |off, dst| {
                dst.copy_from_slice(&full[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park entry")
    };

    // 1. Shorter valid 64-aligned entry (32,768) + longer unaligned entry (65,537) sharing prefix
    //    (32,768 < 75% of 65,537 so #966 keeps both), plus a separate valid 65,536 entry.
    let mut p_32768: Vec<u32> = vec![10u32; 32_768];
    p_32768[0] = 1;
    let mut p_65537 = p_32768.clone();
    p_65537.extend(std::iter::repeat_n(11u32, 32_769));
    let mut p_65536: Vec<u32> = vec![20u32; 65_536];
    p_65536[0] = 2;
    park_entry(&mut store, p_65537.clone());
    park_entry(&mut store, p_32768.clone());
    park_entry(&mut store, p_65536.clone());
    assert_eq!(store.len(), 3);

    // Prompt extending 65,537 by +128 tokens: best candidate is 65,537 (unaligned -> rejected by #1032).
    let mut q_unaligned = p_65537.clone();
    q_unaligned.extend(std::iter::repeat_n(4u32, 128));
    let hit_unaligned = store
        .restore_longest_prefix_respelled_matching_with_post_filter(
            "q4",
            "fp16",
            &q_unaligned,
            "",
            1,
            None,
            |_| true,
            |reuse_len, eff_len| {
                can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    reuse_len as u64,
                    4096,
                    true,
                    false,
                )
            },
        )
        .expect("pre-read reject must return Ok(None)");
    assert!(
        hit_unaligned.is_none(),
        "#1059: unaligned 65,537 must be rejected without falling back to shorter 32,768"
    );
    assert_eq!(store.pre_read_rejects, 1);
    assert_eq!(store.pre_read_avoided_bytes, payload_total as u64);
    assert_eq!(store.restores, 0);
    assert_eq!(store.budget_state().open_read_retained_bytes, 0);
    assert_eq!(store.last_restore_timings().total_ms, 0.0);
    assert_eq!(store.len(), 3, "rejected entry must NOT be deleted");

    // 2. INT8 resting GDN mode rejects valid 65,536 entry with 0 I/O and preserves entry for later ExactFp32!
    let mut q_aligned = p_65536.clone();
    q_aligned.extend(std::iter::repeat_n(99u32, 128));
    let hit_int8 = store
        .restore_longest_prefix_respelled_matching_with_post_filter(
            "q4",
            "fp16",
            &q_aligned,
            "",
            1,
            None,
            |_| true,
            |reuse_len, eff_len| {
                can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    reuse_len as u64,
                    4096,
                    false,
                    false,
                )
            },
        )
        .expect("int8 reject");
    assert!(hit_int8.is_none());
    assert_eq!(store.pre_read_rejects, 2);
    assert_eq!(store.pre_read_avoided_bytes, (2 * payload_total) as u64);
    assert_eq!(store.restores, 0);
    assert_eq!(store.last_restore_timings().total_ms, 0.0);

    // Retrying the SAME 65,536 entry with ExactFp32 MUST still succeed bit-exact!
    let hit_fp32 = store
        .restore_longest_prefix_respelled_matching_with_post_filter(
            "q4",
            "fp16",
            &q_aligned,
            "",
            1,
            None,
            |_| true,
            |reuse_len, eff_len| {
                can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    reuse_len as u64,
                    4096,
                    true,
                    false,
                )
            },
        )
        .expect("exact fp32 restore")
        .expect("preserved 65,536 entry must restore when eligible");
    assert_eq!(hit_fp32.0, 65_536);
    assert_eq!(hit_fp32.1.kv_bytes, payload_kv);
    assert_eq!(hit_fp32.1.recurrent_bytes, payload_rec);
    assert_eq!(store.restores, 1);

    // 3. BPE respelling boundary (K = 65,600, raw prompt.len() = 65,632, respelled eff_len = 65,631 -> tail 31 < 32):
    //    Held ends with single token `3` ("ab"); incoming prompt splits it into `1, 2` ("a", "b")
    //    followed by 31 tail tokens (`4`), so raw prompt.len() = 65,632 (+1 token) while eff_len = 65,631!
    let mut p_respell = vec![10u32; 65_599];
    p_respell.push(3); // "ab" at index 65,599 -> len = 65,600
    park_entry(&mut store, p_respell);
    let mut q_respell = vec![10u32; 65_599];
    q_respell.push(1); // "a"
    q_respell.push(2); // "b"
    q_respell.extend(std::iter::repeat_n(4u32, 31));
    assert_eq!(q_respell.len(), 65_632);
    let dec = ToyRespellDecoder;
    let hit_respell = store
        .restore_longest_prefix_respelled_matching_with_post_filter(
            "q4",
            "fp16",
            &q_respell,
            "",
            1,
            Some(&dec),
            |_| true,
            |reuse_len, eff_len| {
                assert_eq!(reuse_len, 65_600);
                assert_eq!(
                    eff_len, 65_631,
                    "must pass post-respell eff_len, not raw len"
                );
                can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    reuse_len as u64,
                    4096,
                    true,
                    false,
                )
            },
        )
        .expect("respell boundary reject");
    assert!(hit_respell.is_none());
    assert_eq!(store.pre_read_rejects, 3);
    assert_eq!(store.restores, 1);

    // 4. Accepted candidate with corrupted on-disk payload MUST still fail closed via SHA-256 and purge!
    let mut q_respell_ok = vec![10u32; 65_599];
    q_respell_ok.push(1);
    q_respell_ok.push(2);
    q_respell_ok.extend(std::iter::repeat_n(4u32, 32)); // eff_len = 65,632 (tail 32 -> eligible)
    let bad_sid = store.entries.last().unwrap().session_id;
    let bad_path = dir.join(format!("sess_{bad_sid:016x}.evict.bin"));
    let mut bytes = fs::read(&bad_path).expect("read evict bin");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&bad_path, &bytes).expect("corrupt evict bin");
    let hit_corrupt = store
        .restore_longest_prefix_respelled_matching_with_post_filter(
            "q4",
            "fp16",
            &q_respell_ok,
            "",
            1,
            Some(&dec),
            |_| true,
            |reuse_len, eff_len| {
                can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    reuse_len as u64,
                    4096,
                    true,
                    false,
                )
            },
        )
        .expect("corrupt accepted entry must fail closed to Ok(None)");
    assert!(hit_corrupt.is_none());
    assert_eq!(store.restores, 1);
    assert_eq!(store.len(), 3, "corrupted accepted entry must be purged");

    let _ = fs::remove_dir_all(&dir);
}

/// Issue `#1097`: Exhaustive 49,664-case `max(x, y) <= D < x + y` oracle check + exact
/// boundary (`D == x + y`, `D == x + y - 1`, `y > D`, decode-mixed, insufficient host RAM),
/// corruption fail-closed purge, and unlink-failure rollback (0 reservation leak, stops Y).
#[test]
pub(super) fn red_green_1097_disk_pop_before_park_49664_matrix_and_fault_injection() {
    use crate::generated_low_ir::should_disk_pop_before_park_1097_ir;
    use crate::sticky_slot::PromptParkKey;

    // 1. Exhaustive 49,664-case grid (`x, y in 1..=32`, `D in x..=64`): exact 11,440 triggers
    //    matching `max(x, y) <= D && D < x + y`!
    let mut total = 0usize;
    let mut triggered = 0usize;
    for x in 1u64..=32 {
        for y in 1u64..=32 {
            for d in x..=64 {
                total += 1;
                let got = should_disk_pop_before_park_1097_ir(x, y, d, 1, 0, 0, false, true, true);
                let want = x.max(y) <= d && d < x + y;
                assert_eq!(got, want, "mismatch at x={x} y={y} d={d}");
                if got {
                    triggered += 1;
                }
            }
        }
    }
    assert_eq!(total, 49_664);
    assert_eq!(triggered, 11_440);

    // 2. End-to-end file-level tight swap, exact fit, 1-byte short, corrupt X, unlink refusal.
    let dir =
        std::env::temp_dir().join(format!("leansonic_tight_swap_1097_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let x_kv: Vec<u8> = (0..1024 * 1024).map(|i| ((i * 31) & 0xFF) as u8).collect();
    let x_rec: Vec<u8> = (0..384 * 1024).map(|i| ((i * 17) & 0xFF) as u8).collect();
    let x_tot = x_kv.len() + x_rec.len(); // 1,441,792 B
    let y_tot = x_tot;
    let x_toks: Vec<u32> = (1..=65_536u32).collect();
    let mut x_q = x_toks.clone();
    x_q.extend(0..128u32);
    let y_toks: Vec<u32> = (100_001..=165_536u32).collect();

    let seed_x = |budget: usize, pure: bool| -> StreamingDiskParkStore {
        let _ = fs::remove_dir_all(&dir);
        let mut st = StreamingDiskParkStore::open_checked(&dir, budget, 256 * 1024, 100, true)
            .expect("open store");
        let key_x = PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
        let mut full = Vec::with_capacity(x_tot);
        full.extend_from_slice(&x_kv);
        full.extend_from_slice(&x_rec);
        st.stream_park_byte_stream_with_checkpoints_and_purity(
            key_x,
            x_toks.clone(),
            x_kv.len(),
            x_rec.len(),
            &[],
            pure,
            |off, dst| {
                dst.copy_from_slice(&full[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park X");
        st
    };

    // 2a. Exact fit `D == x + y` -> NotEligible (legacy keeps X without evicting).
    let mut st_fit = seed_x(x_tot + y_tot, true);
    let out_fit = st_fit
        .try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        )
        .expect("fit");
    assert!(matches!(out_fit, DiskTightSwapOutcome1097::NotEligible));
    assert_eq!(st_fit.budget_state().total_disk_bytes, x_tot);
    assert_eq!(st_fit.budget_state().open_read_retained_bytes, 0);

    // 2b. Decode-mixed X (`pure = false`) -> NotEligible (must not reuse decode-tainted X).
    let mut st_impure = seed_x(x_tot + y_tot - 1, false);
    let out_impure = st_impure
        .try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        )
        .expect("impure");
    assert!(matches!(out_impure, DiskTightSwapOutcome1097::NotEligible));

    // 2b'. Insufficient host RAM headroom -> NotEligible (fail-closed, X untouched).
    let mut st_low_ram = seed_x(x_tot + y_tot - 1, true);
    let out_low_ram = st_low_ram
        .try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(x_tot),
            |_, _| true,
        )
        .expect("low ram");
    assert!(matches!(out_low_ram, DiskTightSwapOutcome1097::NotEligible));
    assert_eq!(st_low_ram.budget_state().total_disk_bytes, x_tot);

    // 2c. 1-byte short `D == x + y - 1` -> Ready, X bit-exact, budget freed to 0, then Y parks!
    let mut st_tight = seed_x(x_tot + y_tot - 1, true);
    let out_tight = st_tight
        .try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        )
        .expect("tight");
    let DiskTightSwapOutcome1097::Ready {
        expected_len,
        snapshot,
        ..
    } = out_tight
    else {
        panic!("expected Ready on 1B-short tight swap");
    };
    assert_eq!(expected_len, 65_536);
    assert_eq!(snapshot.kv_bytes, x_kv);
    assert_eq!(snapshot.recurrent_bytes, x_rec);
    assert_eq!(st_tight.budget_state().total_disk_bytes, 0);
    assert_eq!(st_tight.budget_state().open_read_retained_bytes, 0);
    assert_eq!(st_tight.budget_state().queued_write_bytes, 0);
    // Now Y parks cleanly without evicting anything!
    let key_y = PromptParkKey::from_tokens_with_loop("q4", "fp16", &y_toks, "", 1);
    let y_buf = vec![0x5Au8; y_tot];
    st_tight
        .stream_park_byte_stream_with_checkpoints_and_purity(
            key_y,
            y_toks.clone(),
            x_kv.len(),
            x_rec.len(),
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&y_buf[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park Y after pop X");
    assert_eq!(st_tight.evictions, 0);
    assert_eq!(st_tight.budget_state().total_disk_bytes, y_tot);
    assert_eq!(st_tight.len(), 1);

    // 2d. Corrupted X -> CorruptPurged, NEVER restores corrupted data, 0 leaked reservations.
    let mut st_corrupt = seed_x(x_tot + y_tot - 1, true);
    let p_bad = st_corrupt.first_entry_file_path().unwrap();
    let mut raw = fs::read(&p_bad).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xFF;
    fs::write(&p_bad, &raw).unwrap();
    let out_corrupt = st_corrupt
        .try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        )
        .expect("corrupt handled fail-closed");
    assert!(matches!(
        out_corrupt,
        DiskTightSwapOutcome1097::CorruptPurged
    ));
    assert_eq!(st_corrupt.budget_state().open_read_retained_bytes, 0);
    assert_eq!(st_corrupt.budget_state().total_disk_bytes, 0);
    assert!(st_corrupt.is_empty());

    // 2e. Unlink failure -> returns Err, open_read == 0, total_disk == x_tot, X preserved,
    //     and `can_admit_new_write(y_tot) == false` stops Y write!
    let mut st_unlink_err = seed_x(x_tot + y_tot - 1, true);
    st_unlink_err.inject_next_unlink_error_1097 = true;
    let res_err = st_unlink_err.try_take_for_tight_swap_1097(
        "q4",
        "fp16",
        &x_q,
        "",
        1,
        None,
        y_tot,
        Some(1usize << 32),
        |_, _| true,
    );
    assert!(res_err.is_err(), "unlink failure must propagate Err");
    assert_eq!(st_unlink_err.budget_state().open_read_retained_bytes, 0);
    assert_eq!(st_unlink_err.budget_state().queued_write_bytes, 0);
    assert_eq!(st_unlink_err.budget_state().total_disk_bytes, x_tot);
    assert!(!st_unlink_err.budget_state().can_admit_new_write(y_tot));
    assert_eq!(st_unlink_err.len(), 1);
    assert_eq!(st_unlink_err.tight_swap_unlink_errors_1097, 1);

    // 3. Issue #1106 Gate 3: Corrupt X + unlink failure (FinalRemains & TmpOnlyRemains) ->
    //    non-restorable tombstone retry + Lean == Rust parity + 3 planted-fault mutation kills!
    // 3a. Repro 1 (FinalRemains via injected unlink error): corrupt X -> unlink fails ->
    //     entries=0, open_read=0, total_disk=x_tot (NO undercount!), pending=1;
    //     manual delete of X -> 2 consecutive same-size stores SUCCEED!
    let mut st_1106_final = seed_x(x_tot + y_tot - 1, true);
    let p_final_bad = st_1106_final.first_entry_file_path().unwrap();
    let mut raw_f = fs::read(&p_final_bad).unwrap();
    let last_f = raw_f.len() - 1;
    raw_f[last_f] ^= 0xFF;
    fs::write(&p_final_bad, &raw_f).unwrap();
    st_1106_final.inject_next_unlink_error_1097 = true;
    let err_1106_f = st_1106_final.try_take_for_tight_swap_1097(
        "q4",
        "fp16",
        &x_q,
        "",
        1,
        None,
        y_tot,
        Some(1usize << 32),
        |_, _| true,
    );
    assert!(err_1106_f.is_err());
    assert_eq!(
        st_1106_final.len(),
        0,
        "corrupt entry must NEVER be restorable"
    );
    assert_eq!(st_1106_final.budget_state().open_read_retained_bytes, 0);
    assert_eq!(
        st_1106_final.budget_state().total_disk_bytes,
        x_tot,
        "FinalRemains must NOT undercount while main file still exists"
    );
    assert_eq!(st_1106_final.pending_unlink_count_1106(), 1);
    assert!(!st_1106_final.budget_state().can_admit_new_write(y_tot));
    // Now delete the main file manually and store 2 consecutive same-size snapshots -> BOTH SUCCEED!
    fs::remove_file(&p_final_bad).unwrap();
    for k_idx in 0..2u32 {
        let k_toks: Vec<u32> = (0..65_536u32)
            .map(|i| 400_000 + k_idx * 100_000 + i)
            .collect();
        let k_key = PromptParkKey::from_tokens_with_loop("q4", "fp16", &k_toks, "", 1);
        let buf = vec![(0x30 + k_idx) as u8; y_tot];
        st_1106_final
            .stream_park_byte_stream_with_checkpoints_and_purity(
                k_key,
                k_toks,
                x_kv.len(),
                x_rec.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&buf[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("post-unlink store must succeed after #1106 tombstone reclaim");
        assert_eq!(st_1106_final.pending_unlink_count_1106(), 0);
        assert_eq!(st_1106_final.budget_state().total_disk_bytes, y_tot);
    }

    // 3b. Repro 2 (ZERO fault injection — real empty dir at tmp_path -> TmpOnlyRemains -> Completed):
    let mut st_1106_tmp = seed_x(x_tot + y_tot - 1, true);
    let p_tmp_main = st_1106_tmp.first_entry_file_path().unwrap();
    let p_tmp_dir = st_1106_tmp.first_entry_tmp_path_1106().unwrap();
    let mut raw_t = fs::read(&p_tmp_main).unwrap();
    let last_t = raw_t.len() - 1;
    raw_t[last_t] ^= 0xFF;
    fs::write(&p_tmp_main, &raw_t).unwrap();
    fs::create_dir(&p_tmp_dir).unwrap();
    let err_1106_t = st_1106_tmp.try_take_for_tight_swap_1097(
        "q4",
        "fp16",
        &x_q,
        "",
        1,
        None,
        y_tot,
        Some(1usize << 32),
        |_, _| true,
    );
    assert!(err_1106_t.is_err());
    assert!(
        !p_tmp_main.exists(),
        "main file already deleted on TmpOnlyRemains"
    );
    assert_eq!(st_1106_tmp.len(), 0);
    assert_eq!(st_1106_tmp.budget_state().open_read_retained_bytes, 0);
    assert_eq!(
        st_1106_tmp.budget_state().total_disk_bytes,
        0,
        "TmpOnlyRemains reclaims main-file bytes ONCE"
    );
    assert_eq!(st_1106_tmp.pending_unlink_count_1106(), 1);
    // Remove blocking empty directory; store 2 consecutive snapshots -> NO double-free!
    fs::remove_dir(&p_tmp_dir).unwrap();
    for k_idx in 0..2u32 {
        let k_toks: Vec<u32> = (0..65_536u32)
            .map(|i| 700_000 + k_idx * 100_000 + i)
            .collect();
        let k_key = PromptParkKey::from_tokens_with_loop("q4", "fp16", &k_toks, "", 1);
        let buf = vec![(0x70 + k_idx) as u8; y_tot];
        st_1106_tmp
            .stream_park_byte_stream_with_checkpoints_and_purity(
                k_key,
                k_toks,
                x_kv.len(),
                x_rec.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&buf[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("store after removing tmp dir must succeed");
        assert_eq!(st_1106_tmp.pending_unlink_count_1106(), 0);
        assert_eq!(st_1106_tmp.budget_state().total_disk_bytes, y_tot);
    }

    // 3c. Exhaustive Lean == Rust differential parity + 3 planted-fault mutation kills (#1106):
    use crate::generated_low_ir::{
        nvme_corrupt_requeue_restorable_1106_ir, nvme_unlink_classify_outcome_1106_ir,
        nvme_unlink_needs_retry_1106_ir, nvme_unlink_next_reclaimed_1106_ir,
        nvme_unlink_reclaimable_bytes_1106_ir,
    };
    for final_del in [false, true] {
        for tmp_del in [false, true] {
            let tag = nvme_unlink_classify_outcome_1106_ir(final_del, tmp_del);
            let expected_tag = if !final_del {
                2
            } else if !tmp_del {
                1
            } else {
                0
            };
            assert_eq!(tag, expected_tag);
            assert_eq!(nvme_unlink_needs_retry_1106_ir(tag), expected_tag != 0);
            assert!(!nvme_corrupt_requeue_restorable_1106_ir(tag));
            for already_rec in [false, true] {
                let rec = nvme_unlink_reclaimable_bytes_1106_ir(tag, x_tot as u64, already_rec);
                let expected_rec = if !already_rec && expected_tag <= 1 {
                    x_tot as u64
                } else {
                    0
                };
                assert_eq!(rec, expected_rec);
                assert_eq!(
                    nvme_unlink_next_reclaimed_1106_ir(tag, already_rec),
                    already_rec || expected_tag <= 1
                );
            }
        }
    }
    // Mutant 1 (drop retry target on FinalRemains) -> killed:
    assert!(nvme_unlink_needs_retry_1106_ir(2));
    // Mutant 2 (premature release while FinalRemains) -> killed:
    assert_eq!(
        nvme_unlink_reclaimable_bytes_1106_ir(2, x_tot as u64, false),
        0
    );
    // Mutant 3 (double-free on TmpOnlyRemains -> Completed) -> killed:
    assert_eq!(
        nvme_unlink_reclaimable_bytes_1106_ir(0, x_tot as u64, true),
        0
    );
    assert_eq!(
        nvme_unlink_reclaimable_bytes_1106_ir(1, x_tot as u64, true),
        0
    );

    let _ = fs::remove_dir_all(&dir);
}

#[path = "streaming_evict_tests_p2.rs"]
mod part2;
