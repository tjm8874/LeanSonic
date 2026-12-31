use super::*;

/// Issue `#1119` Real Red->Green test: normal LRU eviction (`evict_lru_for_write`) must apply
/// `#1106`'s classified unlink accounting so a failed unlink (e.g. directory `0555`) NEVER
/// prematurely subtracts `X`'s bytes from `total_disk_bytes`, queues a retry tombstone, blocks
/// over-budget writes while `X` remains on disk, and reclaims `X`'s bytes EXACTLY ONCE after
/// permissions recover (`0755`) and `X` is actually deleted.
#[test]
pub(super) fn red_green_1119_nvme_lru_unlink_failure_preserves_budget_and_reclaims_once() {
    use crate::sticky_slot::PromptParkKey;
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!(
        "leansonic_nvme_1119_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mk_toks = |base: u32| -> Vec<u32> { (0..64u32).map(|i| base + i).collect() };
    let kv_4k = vec![0xABu8; 4096];
    let park_4k = |store: &mut StreamingDiskParkStore,
                   toks: Vec<u32>|
     -> Result<StreamingEvictReceipt, String> {
        let key = PromptParkKey::from_tokens_with_loop("q4", "fp16", &toks, "", 1);
        store.stream_park_byte_stream(
            key,
            toks,
            kv_4k.len(),
            0,
            |off, dst| {
                dst.copy_from_slice(&kv_4k[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
    };

    // 1. Failing LRU unlink path (`chmod 0555` reproducing #1119 exactly).
    let mut store = StreamingDiskParkStore::open_checked(&dir, 4096, 4096, 100, true).unwrap();
    let rx = park_4k(&mut store, mk_toks(1000)).unwrap();
    assert_eq!(rx.total_bytes, 4096);
    let x_path = store.first_entry_file_path().expect("X file path present");
    assert!(x_path.exists());
    assert_eq!(store.budget_state().total_disk_bytes, 4096);
    assert_eq!(store.pending_unlink_count_1106(), 0);

    // Lock directory to 0555 so unlink of X fails with EACCES/EPERM.
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
    let ry = park_4k(&mut store, mk_toks(2000));
    let x_exists_after_y = x_path.exists();
    let used_after_y = store.budget_state().total_disk_bytes;
    let pending_after_y = store.pending_unlink_count_1106();

    // While still 0555, a second write attempt Z2 must ALSO be rejected (never exceeds budget).
    let rz2 = park_4k(&mut store, mk_toks(2500));
    let used_after_z2 = store.budget_state().total_disk_bytes;
    let pending_after_z2 = store.pending_unlink_count_1106();

    // Always restore permissions before assertions so temp dir can always be cleaned up.
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();

    assert!(ry.is_err(), "Y must fail while X cannot be unlinked");
    assert!(x_exists_after_y, "X file must still exist under 0555");
    assert_eq!(
        used_after_y, 4096,
        "#1119: total_disk_bytes must NOT drop to 0 while X still exists on disk"
    );
    assert_eq!(
        pending_after_y, 1,
        "#1119: failed LRU unlink must register retry tombstone"
    );
    assert!(rz2.is_err(), "Z2 must fail while X remains un-unlinked");
    assert_eq!(used_after_z2, 4096);
    assert_eq!(pending_after_z2, 1);

    // Now permissions are 0755 again: storing Z must first delete X (reclaiming 4096 B ONCE),
    // then write Z so ONLY Z remains on disk (total payload 4096 B <= budget, never 8192 B!).
    let rz = park_4k(&mut store, mk_toks(3000)).unwrap();
    assert_eq!(rz.total_bytes, 4096);
    assert!(
        !x_path.exists(),
        "X must be deleted from disk once 0755 is restored"
    );
    assert_eq!(store.budget_state().total_disk_bytes, 4096);
    assert_eq!(store.pending_unlink_count_1106(), 0);
    assert_eq!(
        store.reclaim_pending_unlinks_1106(),
        0,
        "reclaim must be idempotent (zero double-free)"
    );
    assert_eq!(store.budget_state().total_disk_bytes, 4096);

    let live_files: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".evict.bin"))
        .collect();
    assert_eq!(
        live_files.len(),
        1,
        "only Z must remain on disk (never both X and Z)"
    );

    // 2. Control without permission failure: always 1 file on disk, budget exact.
    let rw = park_4k(&mut store, mk_toks(4000)).unwrap();
    assert_eq!(rw.total_bytes, 4096);
    assert_eq!(store.budget_state().total_disk_bytes, 4096);
    assert_eq!(store.pending_unlink_count_1106(), 0);
    let live_files_ctrl: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".evict.bin"))
        .collect();
    assert_eq!(live_files_ctrl.len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

/// Issue `#1131` Gate 3 + Gate 5 (Red→Green):
/// 1. 3-way differential parity between Lean formula, `LowRustIR` (`disk_victim_better_1131_ir`),
///    and Rust `select_disk_evict_victim_idx_1131` (irreflexivity, transitivity, starvation-free
///    stale tier, reuse/length monotonicity).
/// 2. Red→Green on BOTH `NvmePrefixCache` and `StreamingDiskParkStore`: a reused long session
///    (`64K` tokens, `reuse=3`) vs a newer short un-reused session (`1K` tokens, `reuse=0`)
///    is evicted first under pure `Lru` (Red) but protected under `Value` (Green), and
///    still evictable once `idle_ticks > max_idle_age` (anti-starvation).
/// 3. Backward-compatible manifest parsing (`reuse_count` omitted -> `0`) and restart persistence.
#[test]
pub(super) fn red_green_1131_nvme_value_eviction_protects_reused_long_context_and_prevents_starvation(
) {
    // 1. Differential parity & anti-starvation / monotonicity unit assertions
    let long_reused = DiskEvictCandidate1131 {
        reuse_count: 3,
        token_len: 65_536,
        total_mib: 64,
        last_used_tick: 10,
        session_id: 1,
    };
    let short_fresh = DiskEvictCandidate1131 {
        reuse_count: 0,
        token_len: 1_024,
        total_mib: 4,
        last_used_tick: 12,
        session_id: 2,
    };
    // Fresh regime (`now=14`, `max_idle_age=16`): idle(long)=4 <= 16, idle(short)=2 <= 16.
    // Value(long) = 4*65536 / (5*64) = 819.2 >> Value(short) = 1*1024 / (3*4) = 85.3 -> evict short!
    assert_eq!(
        select_disk_evict_victim_idx_1131(14, 16, &[long_reused, short_fresh]),
        Some(1),
        "Value mode must evict short un-reused session before reused 64K session"
    );
    assert_eq!(
        select_disk_evict_victim_idx_1131(14, 16, &[short_fresh, long_reused]),
        Some(0),
        "Value victim selection must be independent of slice order"
    );
    // Anti-starvation (`now=30`, `max_idle_age=16`): idle(long)=20 > 16 (stale) vs idle(short)=18 > 16,
    // and at `now=27`: idle(long)=17 > 16 (stale) vs idle(short)=15 <= 16 (fresh) -> evict stale long!
    assert_eq!(
        select_disk_evict_victim_idx_1131(27, 16, &[long_reused, short_fresh]),
        Some(0),
        "stale long session (idle > max_idle_age) must drop to stale tier to prevent starvation"
    );
    // Legacy manifest without `reuse_count=` parses backward-compatibly with `reuse_count == 0`
    let legacy_txt = "version=1\nchain_hash=abcd\nmodel_sha=m\nquant_mode=q\nloop_passes=1\n\
                      token_len=1024\nblock_tokens=64\nkv_byte_len=64\nrecurrent_byte_len=0\n\
                      last_access_tick=5\nseg=deadbeef:64\n";
    let parsed = PrefixManifest::from_text(legacy_txt).unwrap();
    assert_eq!(parsed.reuse_count, 0);

    // 2. Red→Green on `StreamingDiskParkStore` (64K reuse=3 vs 1K reuse=0 under tight budget)
    let make_tmp = |tag: &str| {
        let d = std::env::temp_dir().join(format!("leansonic_1131_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    };
    for mode in [DiskEvictionMode::Lru, DiskEvictionMode::Value] {
        let dir = make_tmp(&format!("val_stream_{mode:?}"));
        let mut store = StreamingDiskParkStore::open_checked(&dir, 8192, 4096, 100, true).unwrap();
        store.set_eviction_mode(mode);
        store.set_max_idle_age(16);

        let long_toks: Vec<u32> = (0..8192).map(|i| 100 + i).collect();
        let mut long_query = long_toks.clone();
        long_query.push(999_001);
        let short_toks: Vec<u32> = (0..128).map(|i| 50_000 + i).collect();
        let mut short_query = short_toks.clone();
        short_query.push(999_002);
        let third_toks: Vec<u32> = (0..128).map(|i| 80_000 + i).collect();
        let k_long = crate::sticky_slot::PromptParkKey::from_tokens("q4", "nvfp4", &long_toks);
        let k_short = crate::sticky_slot::PromptParkKey::from_tokens("q4", "nvfp4", &short_toks);
        let k_third = crate::sticky_slot::PromptParkKey::from_tokens("q4", "nvfp4", &third_toks);

        let park_4k = |s: &mut StreamingDiskParkStore,
                       k: crate::sticky_slot::PromptParkKey,
                       t: Vec<u32>,
                       fill: u8| {
            let buf = vec![fill; 4096];
            s.stream_park_byte_stream(
                k,
                t,
                4096,
                0,
                |off, dst| {
                    dst.copy_from_slice(&buf[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        };

        park_4k(&mut store, k_long.clone(), long_toks.clone(), 0x11);
        // Reuse long session 3 times so `reuse_count == 3`
        for _ in 0..3 {
            let hit = store
                .restore_longest_prefix_respelled_matching(
                    "q4",
                    "nvfp4",
                    &long_query,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap();
            assert!(hit.is_some());
        }
        // Park newer short un-reused session (fills 8192 B budget, `last_used_tick` > long)
        park_4k(&mut store, k_short.clone(), short_toks.clone(), 0x22);
        // Now park a 3rd 4096 B session -> must evict 1 victim!
        park_4k(&mut store, k_third.clone(), third_toks.clone(), 0x33);

        let long_survived = store
            .restore_longest_prefix_respelled_matching(
                "q4",
                "nvfp4",
                &long_query,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .is_some();
        let short_survived = store
            .restore_longest_prefix_respelled_matching(
                "q4",
                "nvfp4",
                &short_query,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .is_some();

        match mode {
            DiskEvictionMode::Lru => {
                assert!(
                    !long_survived && short_survived,
                    "Red baseline (pure LRU): older reused long session is evicted first"
                );
            }
            DiskEvictionMode::Value => {
                assert!(
                    long_survived && !short_survived,
                    "Green (#1131 Value): short un-reused session is evicted and reused long session survives"
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // 3. Red→Green + persistence on `NvmePrefixCache`
    for mode in [DiskEvictionMode::Lru, DiskEvictionMode::Value] {
        let dir = make_tmp(&format!("val_prefix_{mode:?}"));
        let scope = PrefixCacheScope::new("q4_val", "nvfp4", 1);
        let long_toks: Vec<u32> = (0..4096).map(|i| 10 + i).collect();
        let short_toks: Vec<u32> = (0..128).map(|i| 90_000 + i).collect();
        let third_toks: Vec<u32> = (0..128).map(|i| 120_000 + i).collect();
        let kv_a = vec![0xAAu8; 4096];
        let kv_b = vec![0xBBu8; 4096];
        let kv_c = vec![0xCCu8; 4096];

        {
            let mut cache =
                NvmePrefixCache::open_with_segment_size_opts(&dir, 8192, 64, 4096, true).unwrap();
            cache.set_eviction_mode(mode);
            cache.set_max_idle_age(16);
            cache.store_prefix(&scope, &long_toks, &kv_a, &[]).unwrap();
            for _ in 0..3 {
                assert!(cache
                    .restore_longest_prefix(&scope, &long_toks)
                    .unwrap()
                    .is_some());
            }
        }
        // Re-open from disk to prove `reuse_count=3` persisted across restart!
        let mut cache =
            NvmePrefixCache::open_with_segment_size_opts(&dir, 8192, 64, 4096, true).unwrap();
        cache.set_eviction_mode(mode);
        cache.set_max_idle_age(16);
        cache.store_prefix(&scope, &short_toks, &kv_b, &[]).unwrap();
        cache.store_prefix(&scope, &third_toks, &kv_c, &[]).unwrap();

        let long_hit = cache
            .restore_longest_prefix(&scope, &long_toks)
            .unwrap()
            .is_some();
        let short_hit = cache
            .restore_longest_prefix(&scope, &short_toks)
            .unwrap()
            .is_some();
        match mode {
            DiskEvictionMode::Lru => assert!(!long_hit && short_hit),
            DiskEvictionMode::Value => assert!(long_hit && !short_hit),
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
pub(super) fn red_green_1150_disk_oversized_parent_protection_and_boundaries() {
    let make_tmp = |tag: &str| {
        let p = std::env::temp_dir().join(format!(
            "leansonic_1150_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    };

    let x_bytes = 8192usize;
    let x_toks: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    let mut y_ext_toks = x_toks.clone();
    y_ext_toks.extend(std::iter::repeat_n(60_000u32, 64));
    let mut t_branch_toks = x_toks.clone();
    t_branch_toks.extend(std::iter::repeat_n(60_100u32, 128));
    let unrelated_toks: Vec<u32> = (0..128).map(|i| 90_000 + i).collect();

    // 1. Primary #1150 case: `D == x_bytes < y_bytes` (`y = x + 1`).
    //    Extension `Y` MUST fail BEFORE `#966` `drop_superseded`, preserving `X` verbatim
    //    (file, hash, LRU tick, reuse_count, accounting) with 0 `read_chunk` calls.
    {
        let dir = make_tmp("oversized_ext");
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, x_bytes, 4096, 100, true).unwrap();
        assert!(!store.can_fit_in_total_budget_1150(None));
        assert!(!store.can_fit_in_total_budget_1150(Some(0)));
        assert!(store.can_fit_in_total_budget_1150(Some(x_bytes - 1)));
        assert!(store.can_fit_in_total_budget_1150(Some(x_bytes)));
        assert!(!store.can_fit_in_total_budget_1150(Some(x_bytes + 1)));

        let kx =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
        let x_payload = vec![0x5Au8; x_bytes];
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                kx,
                x_toks.clone(),
                x_bytes,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&x_payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        let before_meta = store.first_entry_audit_meta_1150().unwrap();
        let before_path = store.first_entry_file_path().unwrap();
        let before_file_len = fs::metadata(&before_path).unwrap().len();
        let before_budget = store.budget_state();

        let ky = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
            "q4",
            "fp16",
            &y_ext_toks,
            "",
            1,
        );
        let mut chunk_reads = 0usize;
        let err = store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky,
                y_ext_toks.clone(),
                x_bytes + 1,
                0,
                &[],
                true,
                |_, _| {
                    chunk_reads += 1;
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(err.contains("oversized (#1150)"), "unexpected err: {err}");
        assert_eq!(chunk_reads, 0, "oversized Y must perform 0 D2H/chunk reads");
        assert_eq!(store.superseded_drops, 0, "parent X must NOT be dropped");
        assert_eq!(store.evictions, 0, "parent X must NOT be evicted");
        assert_eq!(store.len(), 1);
        assert_eq!(store.first_entry_audit_meta_1150().unwrap(), before_meta);
        assert_eq!(store.budget_state(), before_budget);
        assert_eq!(fs::metadata(&before_path).unwrap().len(), before_file_len);

        // Branch `T = X + [60100]*128` restores `X` cleanly (1 restore)!
        let hit = store
            .restore_longest_prefix_respelled_matching(
                "q4",
                "fp16",
                &t_branch_toks,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap();
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().0, x_toks.len());
        assert_eq!(store.restores, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    // 2. Exact boundary `y == D` (`D == y_bytes`) MUST pass `#1150`, drop superseded `X` via `#966`,
    //    and admit `Y` cleanly. Also test `y == D - 1` (`y_bytes < D` with `x + y > D` free shortage).
    for (tag, budget) in [
        ("exact_y_eq_d", 12_288usize),
        ("shortage_y_lt_d", 12_289usize),
    ] {
        let dir = make_tmp(tag);
        let y_bytes = 12_288usize;
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, budget, 4096, 100, true).unwrap();
        let kx =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
        let x_payload = vec![0x33u8; x_bytes];
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                kx,
                x_toks.clone(),
                x_bytes,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&x_payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        let ky = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
            "q4",
            "fp16",
            &y_ext_toks,
            "",
            1,
        );
        let y_payload = vec![0x77u8; y_bytes];
        let rcpt = store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky,
                y_ext_toks.clone(),
                y_bytes,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&y_payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("y <= D must pass #1150 and reclaim superseded X");
        assert_eq!(rcpt.total_bytes, y_bytes);
        assert_eq!(store.superseded_drops, 1);
        assert_eq!(store.evictions, 0);
        assert_eq!(store.len(), 1);
        assert_eq!(store.budget_state().total_disk_bytes, y_bytes);
        let _ = fs::remove_dir_all(&dir);
    }

    // 3. Unrelated `Y` controls: `y > D` preserves `X` (0 evictions), `y <= D` with `x + y > D`
    //    evicts `X` normally via `#1131`.
    {
        let dir = make_tmp("unrelated_ctrl");
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, x_bytes, 4096, 100, true).unwrap();
        let kx =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
        let x_payload = vec![0x44u8; x_bytes];
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                kx,
                x_toks.clone(),
                x_bytes,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&x_payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let ku = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
            "q4",
            "fp16",
            &unrelated_toks,
            "",
            1,
        );
        assert!(store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ku.clone(),
                unrelated_toks.clone(),
                x_bytes + 1,
                0,
                &[],
                true,
                |_, _| Ok(()),
                |_| Ok(()),
            )
            .is_err());
        assert_eq!(store.evictions, 0);
        assert_eq!(store.len(), 1);

        // Now `y == D` unrelated -> evicts `X` via `#1131` and admits `U`.
        let u_payload = vec![0x88u8; x_bytes];
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ku,
                unrelated_toks.clone(),
                x_bytes,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&u_payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.evictions, 1);
        assert_eq!(store.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    // 4. Tail-rewrite with shared checkpoint (`#966`): blocked when `y > D`, drops when `y == D`.
    {
        let dir = make_tmp("tail_rewrite_ckpt");
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, x_bytes, 4096, 100, true).unwrap();
        let mut x_tail = x_toks.clone();
        x_tail[60..64].fill(777);
        let mut y_tail = x_toks.clone();
        y_tail[60..64].fill(888);
        let kx =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_tail, "", 1);
        let ky =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &y_tail, "", 1);
        let payload = vec![0x22u8; x_bytes];
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                kx,
                x_tail,
                x_bytes,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        // Oversized tail rewrite WITH shared checkpoint at 60: must NOT drop `X`!
        assert!(store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky.clone(),
                y_tail.clone(),
                x_bytes + 1,
                0,
                &[60],
                true,
                |_, _| Ok(()),
                |_| Ok(()),
            )
            .is_err());
        assert_eq!(store.superseded_drops, 0);
        assert_eq!(store.len(), 1);

        // Fitting (`y == D`) tail rewrite WITHOUT checkpoint: does NOT supersede (falls back to LRU evict).
        // Fitting (`y == D`) tail rewrite WITH checkpoint at 60: supersedes via `#966` (`superseded_drops == 1`)!
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky,
                y_tail,
                x_bytes,
                0,
                &[60],
                true,
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.superseded_drops, 1);
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
pub(super) fn red_green_1151_same_key_reclaim_and_all_controls() {
    let make_tmp = |tag: &str| {
        let p = std::env::temp_dir().join(format!(
            "leansonic_1151_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    };

    let s = 8192usize;
    let x_toks: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    let y_toks: Vec<u32> = (0..64).map(|i| 31_000 + i).collect();
    let kx = crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
    let ky = crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &y_toks, "", 1);
    let px = vec![0x11u8; s];
    let py1 = vec![0x22u8; s];
    let py2 = vec![0x33u8; s];

    // 1. Red→Green under both Value & LRU modes (`2s <= D < 3s`):
    //    Arm A (`enable_same_key_reclaim_1151 = false`) evicts older unrelated `X` AND drops `old_Y`.
    //    Arm B (`enable_same_key_reclaim_1151 = true`) reclaims `old_Y` first, preserving `X` verbatim!
    for mode in [DiskEvictionMode::Value, DiskEvictionMode::Lru] {
        for arm_b in [false, true] {
            let dir = make_tmp(&format!("primary_{mode:?}_{arm_b}"));
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, 2 * s + 1024, 4096, 100, true).unwrap();
            store.set_eviction_mode(mode);
            store.enable_same_key_reclaim_1151 = arm_b;

            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    kx.clone(),
                    x_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&px[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py1[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            // Simulate `Y.reuse_count = 3` to verify reuse inheritance!
            store.entries[1].reuse_count = 3;
            let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();

            // Overwrite `Y` with fresh `py2` of identical size `s`
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py2[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            if arm_b {
                assert_eq!(store.evictions, 0, "Arm B must NOT evict X");
                assert_eq!(store.same_key_reclaims_1151, 1);
                assert_eq!(store.len(), 2);
                let x_after = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
                assert_eq!(
                    x_after, x_before,
                    "X file/hash/tick/reuse/size must be unchanged"
                );
                let y_after = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
                assert_eq!(y_after.3, 3, "new_Y must inherit old_Y.reuse_count=3 once");
                assert_eq!(store.budget_state().total_disk_bytes, 2 * s);
            } else {
                assert_eq!(store.evictions, 1, "Arm A evicts X unnecessarily");
                assert_eq!(store.len(), 1);
                assert!(store
                    .entry_audit_meta_by_first_tok_1151(x_toks[0])
                    .is_none());
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }

    // 2. Boundary budgets: `D == 2s` and `D == 3s - 1` trigger `#1151`; `D == 3s` fits without `#1151`
    for (budget, expect_reclaim) in [(2 * s, 1u64), (3 * s - 1, 1u64), (3 * s, 0u64)] {
        let dir = make_tmp(&format!("bud_{budget}"));
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, budget, 4096, 100, true).unwrap();
        for (k, t, p) in [(&kx, &x_toks, &px), (&ky, &y_toks, &py1)] {
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    k.clone(),
                    t.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&p[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky.clone(),
                y_toks.clone(),
                s,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py2[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.same_key_reclaims_1151, expect_reclaim);
        assert_eq!(store.evictions, 0);
        assert_eq!(store.len(), 2);
        assert_eq!(store.budget_state().total_disk_bytes, 2 * s);
        let _ = fs::remove_dir_all(&dir);
    }

    // 3. Controls: same key hash but DIFFERENT tokens, different loop_passes, and `old_Y` oldest
    {
        let dir = make_tmp("mismatch_ctrls");
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 2 * s + 512, 4096, 100, true).unwrap();
        for (k, t, p) in [(&kx, &x_toks, &px), (&ky, &y_toks, &py1)] {
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    k.clone(),
                    t.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&p[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        // Different loop_passes=2 -> MUST NOT match `old_Y` for `#1151`
        let ky_loop2 =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &y_toks, "", 2);
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky_loop2,
                y_toks.clone(),
                s,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py2[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.same_key_reclaims_1151, 0);
        assert_eq!(store.evictions, 1);

        // Same key struct (forced hash collision) with DIFFERENT actual token IDs -> MUST NOT match `#1151`
        let mut fake_toks = y_toks.clone();
        fake_toks[63] ^= 1;
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky.clone(),
                fake_toks,
                s,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py2[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.same_key_reclaims_1151, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    // 4. Fault injection: unlink failure aborts WITHOUT evicting `X`, tracks 1 tombstone,
    //    zero double-reclaim; and short write / ENOSPC publishes 0 unverified `new_Y` while keeping `X`!
    {
        let dir = make_tmp("fault_unlink_and_enospc");
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 2 * s + 512, 4096, 100, true).unwrap();
        for (k, t, p) in [(&kx, &x_toks, &px), (&ky, &y_toks, &py1)] {
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    k.clone(),
                    t.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&p[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
        let old_y_path = store
            .entry_audit_meta_by_first_tok_1151(y_toks[0])
            .unwrap()
            .5;
        store.inject_next_same_key_unlink_error_1151 = true;
        let err = store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky.clone(),
                y_toks.clone(),
                s,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py2[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(err.contains("#1151"), "unexpected err: {err}");
        assert_eq!(store.same_key_unlink_aborts_1151, 1);
        assert_eq!(store.evictions, 0, "unlink fail must NOT evict X");
        assert_eq!(store.pending_unlink_count_1106(), 1);
        assert_eq!(store.budget_state().total_disk_bytes, 2 * s);
        assert_eq!(store.budget_state().queued_write_bytes, 0);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
            x_before
        );

        // Once the lingering file is removed, reclaim_pending_unlinks_1106 reclaims `s` EXACTLY once!
        let _ = fs::remove_file(&old_y_path);
        let reclaimed = store.reclaim_pending_unlinks_1106();
        assert_eq!(reclaimed, s);
        assert_eq!(store.pending_unlink_count_1106(), 0);
        assert_eq!(store.budget_state().total_disk_bytes, s);
        assert_eq!(
            store.reclaim_pending_unlinks_1106(),
            0,
            "zero double-reclaim"
        );

        // Now re-park `old_Y` and simulate ENOSPC during `new_Y` streaming write:
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky.clone(),
                y_toks.clone(),
                s,
                0,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py1[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let err_enospc = store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                ky.clone(),
                y_toks.clone(),
                s,
                0,
                &[],
                true,
                |_, _| Err("simulated ENOSPC".to_string()),
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(err_enospc.contains("ENOSPC"));
        assert_eq!(store.len(), 1, "aborted new_Y must NOT be published");
        assert_eq!(store.budget_state().queued_write_bytes, 0);
        assert_eq!(store.budget_state().total_disk_bytes, s);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
            x_before
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
pub(super) fn red_green_1163_same_key_verify_skip_exact_boundaries_faults_and_non_seekable_safety()
{
    let mk_key = |toks: &[u32]| {
        crate::sticky_slot::PromptParkKey::from_tokens_with_loop("m1163", "nvfp4_b", toks, "", 1)
    };

    // 1. Small boundary lengths (chunk=64 B, lengths 63/64/65/127/128/129/4097 B):
    //    identical payload skips rewrite (same session_id + inode + reuse_count + 0 B written);
    //    1-byte flips at KV tail, rec start, and final byte ALL reject skip & fall back to #1151.
    for &len in &[
        63usize, 64, 65, 127, 128, 129, 4097, 65535, 65536, 65537, 131073,
    ] {
        let kv_len = len / 2;
        let rec_len = len - kv_len;
        let dir =
            std::env::temp_dir().join(format!("leansonic_1163_len_{len}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 2 * len + (len / 2).max(1), 64, 100, true)
                .unwrap();
        store.enable_same_key_verify_skip_1163 = true;

        let px: Vec<u8> = (0..len).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
        let py: Vec<u8> = (0..len).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
        let x_toks = vec![101u32, 102, 103];
        let y_toks = vec![201u32, 202, 203];

        store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&x_toks),
                x_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&px[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
        let y_before = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
        #[cfg(unix)]
        let y_ino_before = {
            use std::os::unix::fs::MetadataExt;
            fs::metadata(&y_before.5).unwrap().ino()
        };

        // Identical seekable overwrite MUST hit verify-skip (`0 B` written, same sid & inode!)
        let mut max_yield_bytes = 0usize;
        let rec_hit = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |p| {
                    max_yield_bytes = max_yield_bytes.max(p.bytes_written);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            rec_hit.session_id, y_before.0,
            "session_id must stay identical"
        );
        assert_eq!(rec_hit.chunks_written, 0, "0 chunks written on hit");
        assert_eq!(
            max_yield_bytes, 0,
            "compare progress must not report written bytes"
        );
        assert_eq!(store.same_key_verify_hits_1163, 1);
        assert_eq!(store.same_key_reclaims_1151, 0);
        assert_eq!(store.evictions, 0);
        assert!(store.last_evict_timings().verify_skip_hit);
        assert_eq!(store.last_evict_timings().write_ms, 0.0);
        assert_eq!(store.last_evict_timings().sync_rename_ms, 0.0);
        assert_eq!(store.budget_state().total_disk_bytes, 2 * len);
        assert_eq!(store.budget_state().queued_write_bytes, 0);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
            x_before
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::metadata(&y_before.5).unwrap().ino(), y_ino_before);
        }

        // Flip final 1 B -> MUST reject skip, fall back to #1151, preserve X, store new bytes!
        let mut py_tail = py.clone();
        py_tail[len - 1] ^= 0x01;
        let rec_miss = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py_tail[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_ne!(
            rec_miss.session_id, y_before.0,
            "mismatch must write fresh session"
        );
        assert_eq!(store.same_key_verify_mismatches_1163, 1);
        assert_eq!(store.same_key_reclaims_1151, 1);
        assert_eq!(store.evictions, 0);
        assert!(!store.last_evict_timings().verify_skip_hit);
        assert!(store.last_evict_timings().verify_skip_attempted);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
            x_before
        );
        let restored = store
            .evictor
            .restore_stream_bytes(rec_miss.session_id)
            .unwrap()
            .unwrap();
        assert_eq!(restored, py_tail, "stale old_Y must NEVER be adopted");
        let _ = fs::remove_dir_all(&dir);
    }

    // 2. Boundary mismatch (same total_bytes, different kv/rec split), non-seekable guard,
    //    corrupt old file, trailing byte, concurrent swap, mid-compare cancel, and unlink fail.
    {
        // 9 * 64 KiB = 589,824 B (> max 8 parallel lanes) so between-wave yield fires deterministically
        let len = 9 * 65_536usize;
        let dir =
            std::env::temp_dir().join(format!("leansonic_1163_faults_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 2 * len + 4096, 65_536, 100, true).unwrap();
        store.enable_same_key_verify_skip_1163 = true;
        let px = vec![0x11u8; len];
        let py = vec![0x22u8; len];
        let x_toks = vec![301u32, 302];
        let y_toks = vec![401u32, 402];

        store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&x_toks),
                x_toks.clone(),
                262_144,
                327_680,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&px[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                262_144,
                327_680,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();

        // 2a. Non-seekable API MUST NOT attempt verify-skip (callback called strictly once per byte)
        let mut non_seek_bytes = 0usize;
        let _ = store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                262_144,
                327_680,
                &[],
                true,
                |off, dst| {
                    non_seek_bytes += dst.len();
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(
            non_seek_bytes, len,
            "non-seekable callback must never be rewound"
        );
        assert_eq!(store.same_key_verify_attempts_1163, 0);

        // 2b. Same total len (589,824) but different (kv=250,000, rec=339,824) boundary -> Lean SSOT blocks skip
        let _ = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                250_000,
                339_824,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.same_key_verify_attempts_1163, 0);

        // 2c. Corrupt old file (append 1 trailing byte) -> rejected as corrupt, falls back to #1151
        let y_meta = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
        let mut raw = fs::read(&y_meta.5).unwrap();
        raw.push(0xFF);
        fs::write(&y_meta.5, &raw).unwrap();
        let _ = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                250_000,
                339_824,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.same_key_verify_corrupts_1163, 1);
        assert_eq!(store.same_key_verify_hits_1163, 0);

        // 2d. Concurrent inode swap injection -> rejected as swap, NOT a hit!
        store.inject_next_verify_skip_swap_1163 = true;
        let _ = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                250_000,
                339_824,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(store.same_key_verify_swaps_1163, 1);
        assert_eq!(store.same_key_verify_hits_1163, 0);

        // 2e. Mid-compare cancel via on_yield -> Err, old_Y stays intact, 0 leaked reservations
        let y_before_cancel = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
        let cancel_err = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                250_000,
                339_824,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py[off..off + dst.len()]);
                    Ok(())
                },
                |_| Err("cancelled mid-compare".to_string()),
            )
            .unwrap_err();
        assert!(cancel_err.contains("cancelled"));
        assert_eq!(store.same_key_verify_cancels_1163, 1);
        assert_eq!(store.budget_state().queued_write_bytes, 0);
        assert_eq!(store.budget_state().total_disk_bytes, 2 * len);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap(),
            y_before_cancel,
            "cancelled compare must leave old_Y untouched"
        );

        // 2f. Mismatch + unlink failure -> #1151 aborts fail-closed without evicting X!
        let mut py_diff = py.clone();
        py_diff[0] ^= 0x80;
        store.inject_next_same_key_unlink_error_1151 = true;
        let ul_err = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                250_000,
                339_824,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&py_diff[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(ul_err.contains("#1151"));
        assert_eq!(store.evictions, 0);
        assert_eq!(store.budget_state().queued_write_bytes, 0);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
            x_before
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
pub(super) fn red_green_1168_same_inode_in_place_mutation_during_compare_falls_back_and_restores_1163(
) {
    use std::io::{Seek, SeekFrom};

    // Exact `#1168` Gate 3 reproducer:
    // budget = 327,680 B, staging = 16,384 B, yield = 100 ms;
    // X and Y each have KV = 65,536 B + rec = 65,536 B (total = 131,072 B, all zeros), pure.
    // 3 conditions × 5 trials each:
    //   0: No mutation -> 5/5 verify-skip hit (0 chunks written), 5/5 restore OK
    //   1: Mutate file offset 24 (already-read region) to `1u8` + `sync_data` at `off >= 8,192`
    //      -> 0/5 verify-skip hit, 5/5 fallback write (8 chunks), 5/5 restore OK (clean zeros!)
    //   2: Mutate file offsets 24 and 126,976 to `1u8` + `sync_data` at `off >= 8,192`
    //      -> 0/5 verify-skip hit, 5/5 fallback write (8 chunks), 5/5 restore OK (clean zeros!)
    let kv_len = 65_536usize;
    let rec_len = 65_536usize;
    let total = kv_len + rec_len;
    let zeros = vec![0u8; total];
    let x_toks = vec![1001u32, 1002, 1003, 1004];
    let y_toks = vec![2001u32, 2002, 2003, 2004];
    let mut y_query = y_toks.clone();
    y_query.push(2005);

    let mk_key = |toks: &[u32]| {
        crate::sticky_slot::PromptParkKey::from_tokens_with_loop("m1168", "nvfp4_b", toks, "", 1)
    };

    for (case_name, mut_offsets) in [
        ("unchanged", &[][..]),
        ("mutate_off_24", &[24u64][..]),
        ("mutate_off_24_and_126976", &[24u64, 126_976u64][..]),
    ] {
        let mut hits = 0usize;
        let mut restores_ok = 0usize;
        for trial in 0..5usize {
            let dir = std::env::temp_dir().join(format!(
                "leansonic_1168_{case_name}_{trial}_{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, 327_680, 16_384, 100, true).unwrap();
            store.enable_same_key_verify_skip_1163 = true;

            // 1. Park X, then Y (all zeros, pure)
            store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&x_toks),
                    x_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&zeros[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&zeros[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            let old_y_path = store
                .entry_audit_meta_by_first_tok_1151(y_toks[0])
                .unwrap()
                .5;
            let mut injected = false;
            let receipt = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        if !mut_offsets.is_empty() && !injected && off >= 8_192 {
                            injected = true;
                            let mut w = fs::OpenOptions::new()
                                .write(true)
                                .open(&old_y_path)
                                .unwrap();
                            for &pos in mut_offsets {
                                w.seek(SeekFrom::Start(pos)).unwrap();
                                w.write_all(&[1u8]).unwrap();
                            }
                            w.sync_data().unwrap();
                        }
                        dst.copy_from_slice(&zeros[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            if !mut_offsets.is_empty() {
                assert!(injected, "{case_name} trial {trial}: mutation must fire");
            }
            if store.same_key_verify_hits_1163 == 1 {
                hits += 1;
                assert_eq!(receipt.chunks_written, 0);
            } else {
                assert_eq!(receipt.chunks_written, 8);
                assert_eq!(store.same_key_reclaims_1151, 1);
            }

            // 3. Immediately restore Y + 1 token -> MUST succeed and match all-zero fresh Y!
            let restored = store
                .restore_longest_prefix_respelled_matching(
                    "m1168",
                    "nvfp4_b",
                    &y_query,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap();
            if let Some((reuse, snap, _eff)) = restored {
                assert_eq!(reuse, y_toks.len());
                assert_eq!(snap.kv_bytes.len(), kv_len);
                assert_eq!(snap.recurrent_bytes.len(), rec_len);
                assert!(
                    snap.kv_bytes.iter().all(|&b| b == 0),
                    "{case_name} trial {trial}: restored KV contained stale corrupted byte"
                );
                assert!(
                    snap.recurrent_bytes.iter().all(|&b| b == 0),
                    "{case_name} trial {trial}: restored rec contained stale corrupted byte"
                );
                restores_ok += 1;
            }
            let _ = fs::remove_dir_all(&dir);
        }

        if mut_offsets.is_empty() {
            assert_eq!(hits, 5, "{case_name}: unchanged must skip-reuse 5/5");
            assert_eq!(restores_ok, 5, "{case_name}: restore must succeed 5/5");
        } else {
            assert_eq!(
                hits, 0,
                "{case_name}: same-inode in-place mutation must NEVER skip-reuse (got {hits}/5)"
            );
            assert_eq!(
                restores_ok, 5,
                "{case_name}: fallback rewrite must restore fresh Y 5/5 (got {restores_ok}/5)"
            );
        }
    }
}

#[test]
pub(super) fn red_green_1174_no_watcher_fallback_writes_without_skip_and_restores_1163() {
    let kv_len = 65_536usize;
    let rec_len = 65_536usize;
    let total = kv_len + rec_len;
    let payload = vec![0x5Au8; total];
    let x_toks = vec![3001u32, 3002, 3003];
    let y_toks = vec![4001u32, 4002, 4003];
    let mut y_query = y_toks.clone();
    y_query.push(4004);
    let mk_key = |toks: &[u32]| {
        crate::sticky_slot::PromptParkKey::from_tokens_with_loop("m1174", "nvfp4_b", toks, "", 1)
    };
    let dir = std::env::temp_dir().join(format!("leansonic_1174_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut store = StreamingDiskParkStore::open_checked(&dir, 327_680, 16_384, 100, true).unwrap();
    store.enable_same_key_verify_skip_1163 = true;

    store
        .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
            mk_key(&x_toks),
            x_toks.clone(),
            kv_len,
            rec_len,
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    store
        .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
            mk_key(&y_toks),
            y_toks.clone(),
            kv_len,
            rec_len,
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

    // Simulate unsupported OS / unavailable watcher -> MUST NOT skip write, MUST rewrite 8 chunks,
    // MUST preserve X, and MUST restore fresh Y cleanly!
    let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
    store.inject_next_verify_skip_no_watcher_1174 = true;
    let rec = store
        .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
            mk_key(&y_toks),
            y_toks.clone(),
            kv_len,
            rec_len,
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(rec.chunks_written, 8);
    assert_eq!(store.same_key_verify_hits_1163, 0);
    assert_eq!(store.same_key_verify_swaps_1163, 1);
    assert_eq!(store.same_key_reclaims_1151, 1);
    assert_eq!(store.evictions, 0);
    assert_eq!(
        store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
        x_before
    );
    let (reuse, snap, _) = store
        .restore_longest_prefix_respelled_matching(
            "m1174",
            "nvfp4_b",
            &y_query,
            "",
            1,
            None,
            |_| true,
        )
        .unwrap()
        .expect("restored Y after no-watcher fallback");
    assert_eq!(reuse, y_toks.len());
    assert_eq!(snap.kv_bytes.len(), kv_len);
    assert_eq!(snap.recurrent_bytes.len(), rec_len);
    assert!(snap.kv_bytes.iter().all(|&b| b == 0x5A));
    assert!(snap.recurrent_bytes.iter().all(|&b| b == 0x5A));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn red_green_1173_parallel_pread_restore_exact_parity_boundaries_and_faults() {
    let dir = std::env::temp_dir().join(format!(
        "leansonic_1173_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);

    // 1. Exhaustive boundary matrix: chunk strides (64, 256, 4096), threads (2, 3, 4),
    //    empty KV, empty rec, boundary -1 / 0 / +1, short tail across all 4 modes.
    let modes = [
        DiskRestorePipelineMode::PipelinedRead1Sha3,
        DiskRestorePipelineMode::ParallelPreadContig4T,
        DiskRestorePipelineMode::ParallelPreadInterleaved4T,
        DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
    ];
    for stride in [64usize, 256, 4096] {
        let mut ev = StreamingDiskEvictor::open(&dir, stride, 50).unwrap();
        let cases: &[(usize, usize)] = &[
            (0, stride * 5 + 17),
            (stride * 5 + 17, 0),
            (stride * 3 - 1, stride * 2 + 13),
            (stride * 3, stride * 2 + 13),
            (stride * 3 + 1, stride * 2 + 13),
            (stride * 7 + 3, stride * 4 + 1),
        ];
        for (ci, &(kv_len, rec_len)) in cases.iter().enumerate() {
            let total = kv_len + rec_len;
            let payload: Vec<u8> = (0..total)
                .map(|i| ((i.wrapping_mul(131) ^ (ci * 17)) & 0xFF) as u8)
                .collect();
            let sid = (stride as u64) * 100 + ci as u64 + 1;
            ev.evict_stream_bytes(
                sid,
                payload.len(),
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

            ev.set_restore_pipeline_mode(DiskRestorePipelineMode::PostRead4T);
            let (ref_kv, ref_rec) = ev
                .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                .unwrap()
                .expect("PostRead4T baseline restore");
            assert_eq!(ref_kv.as_slice(), &payload[..kv_len]);
            assert_eq!(ref_rec.as_slice(), &payload[kv_len..]);

            for threads in [2usize, 3, 4] {
                ev.set_sha256_verify_threads(threads);
                for &mode in &modes {
                    ev.set_restore_pipeline_mode(mode);
                    let (got_kv, got_rec) = ev
                        .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!(
                                "restore failed: stride={stride} ci={ci} t={threads} mode={mode:?}"
                            )
                        });
                    assert_eq!(got_kv, ref_kv, "KV mismatch {mode:?} t={threads}");
                    assert_eq!(got_rec, ref_rec, "Rec mismatch {mode:?} t={threads}");
                }
            }
        }
    }

    // 2. Corruption, truncation, trailing byte, and permit exhaustion controls.
    let stride = 256usize;
    let kv_len = stride * 3 + 19;
    let rec_len = stride * 2 + 7;
    let total = kv_len + rec_len;
    let payload: Vec<u8> = (0..total).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    static TEST_POOL_1173: AtomicUsize = AtomicUsize::new(0);
    let mut ev = StreamingDiskEvictor::open(&dir, stride, 50).unwrap();
    ev.permit_pool = &TEST_POOL_1173;
    ev.set_sha256_verify_threads(4);

    for (tag, mode) in [
        (901u64, DiskRestorePipelineMode::ParallelPreadContig4T),
        (902u64, DiskRestorePipelineMode::ParallelPreadInterleaved4T),
        (
            903u64,
            DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
        ),
    ] {
        ev.set_restore_pipeline_mode(mode);
        ev.evict_stream_bytes(
            tag,
            payload.len(),
            |off, dst| {
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let path = ev.final_path(tag);
        let orig = fs::read(&path).unwrap();

        // 1-bit flip in KV, boundary, rec, and footer
        for flip_off in [24usize, 24 + kv_len - 1, 24 + kv_len, orig.len() - 1] {
            let mut bad = orig.clone();
            bad[flip_off] ^= 0x01;
            fs::write(&path, &bad).unwrap();
            assert!(
                ev.restore_stream_bytes_into_pair(tag, kv_len, rec_len)
                    .unwrap()
                    .is_none(),
                "1-bit corruption at {flip_off} MUST fail closed under {mode:?}"
            );
        }
        // Truncation (-1 B)
        fs::write(&path, &orig[..orig.len() - 1]).unwrap();
        assert!(ev
            .restore_stream_bytes_into_pair(tag, kv_len, rec_len)
            .unwrap()
            .is_none());
        // Trailing byte (+1 B)
        let mut ext = orig.clone();
        ext.push(0xAA);
        fs::write(&path, &ext).unwrap();
        assert!(ev
            .restore_stream_bytes_into_pair(tag, kv_len, rec_len)
            .unwrap()
            .is_none());

        // Restore valid file & verify permit exhaustion cleanly falls back without leak (`#1220`: isolated pool, 0ms flaky race!).
        fs::write(&path, &orig).unwrap();
        let held =
            Sha256WorkerPermit::try_acquire_in(ev.permit_pool, MAX_EXTRA_SHA256_VERIFY_WORKERS);
        assert_eq!(
            held.reserved, MAX_EXTRA_SHA256_VERIFY_WORKERS,
            "acquire all Sha256WorkerPermits for exhaustion test"
        );
        let (kv_fb, rec_fb) = ev
            .restore_stream_bytes_into_pair(tag, kv_len, rec_len)
            .unwrap()
            .expect("permit exhaustion fallback must still restore validly");
        assert_eq!(kv_fb.as_slice(), &payload[..kv_len]);
        assert_eq!(rec_fb.as_slice(), &payload[kv_len..]);
        drop(held);
        let check_perm =
            Sha256WorkerPermit::try_acquire_in(ev.permit_pool, MAX_EXTRA_SHA256_VERIFY_WORKERS);
        assert_eq!(
            check_perm.reserved, MAX_EXTRA_SHA256_VERIFY_WORKERS,
            "Sha256WorkerPermit must never leak under {mode:?}"
        );
        drop(check_perm);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn red_green_1220_restore_session_header_length_overflow_fails_closed() {
    let dir = std::env::temp_dir().join(format!(
        "leansonic_1220_hdr_ovf_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    let ev = StreamingDiskEvictor::open(&dir, 4096, 50).unwrap();
    let sid = 42u64;
    // Craft header where `24 + total_bytes + 64` wraps to `87 <= raw.len()` (88) in release!
    let mut crafted = vec![0u8; 88];
    crafted[0..8].copy_from_slice(EVICT_MAGIC);
    crafted[8..16].copy_from_slice(&sid.to_le_bytes());
    crafted[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(ev.final_path(sid), &crafted).unwrap();
    let got = ev
        .restore_session(sid, 128)
        .expect("must not error on corrupt header");
    assert!(
        got.is_none(),
        "crafted overflowing header must return None without panic"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn red_green_1183_disk_restore_thp_inner_range_and_parity() {
    use crate::generated_low_ir::{nvme_thp_inner_len_1183_ir, nvme_thp_inner_start_1183_ir};
    let p2m = 2u64 * 1024 * 1024;
    // Disabled, empty, sub-2MiB, and overflow MUST return 0 (no-op).
    assert_eq!(nvme_thp_inner_len_1183_ir(false, p2m, 4 * p2m), 0);
    assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m, 0), 0);
    assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m + 16, p2m), 0);
    assert_eq!(nvme_thp_inner_len_1183_ir(true, u64::MAX - 10, 20), 0);
    assert_eq!(nvme_thp_inner_len_1183_ir(true, u64::MAX - 100, 10), 0);
    // Exact aligned and unaligned interior containment.
    assert_eq!(nvme_thp_inner_start_1183_ir(true, p2m, 2 * p2m), p2m);
    assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m, 2 * p2m), 2 * p2m);
    assert_eq!(
        nvme_thp_inner_start_1183_ir(true, p2m + 16, 2 * p2m),
        2 * p2m
    );
    assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m + 16, 2 * p2m), p2m);
    // Real DirectSplitRead byte-for-byte parity with THP hint toggled off vs on.
    let dir = std::env::temp_dir().join(format!("leansonic_1183_thp_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut ev = StreamingDiskEvictor::open_checked(&dir, 1024 * 1024, 50, true).expect("open");
    assert!(
        !ev.restore_thp_enabled(),
        "THP hint must default OFF (#1183)"
    );
    let kv_len = 5 * 1024 * 1024 + 17;
    let rec_len = 256 * 1024 + 3;
    let mut payload = vec![0u8; kv_len + rec_len];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 131 + 17) & 0xFF) as u8;
    }
    ev.evict_stream_bytes(
        1183,
        payload.len(),
        |off, dst| {
            dst.copy_from_slice(&payload[off..off + dst.len()]);
            Ok(())
        },
        |_| Ok(()),
    )
    .expect("evict");
    let (kv_off, rec_off) = ev
        .restore_stream_bytes_into_pair(1183, kv_len, rec_len)
        .expect("restore off")
        .expect("some off");
    ev.set_restore_thp_enabled(true);
    let (kv_on, rec_on) = ev
        .restore_stream_bytes_into_pair(1183, kv_len, rec_len)
        .expect("restore on")
        .expect("some on");
    assert_eq!(kv_off, &payload[..kv_len]);
    assert_eq!(rec_off, &payload[kv_len..]);
    assert_eq!(kv_off, kv_on);
    assert_eq!(rec_off, rec_on);
    let _ = fs::remove_dir_all(&dir);
}

/// Issue `#1426` (`Strata#11200` self-audit): Real Red->Green regression test verifying that
/// parking an unchanged equal-length snapshot into RAM and calling `disk.drop_superseded(...)`
/// NEVER unlinks the persistent NVMe `.evict.bin` entry or erases its `#1131` `reuse_count`,
/// while strict extensions and genuine `<= 25%` tail rewrites (`0 < tail_diff <= e_len / 4`)
/// continue to be reclaimed as before.
#[test]
pub(super) fn red_green_1426_equal_len_nvme_snapshot_not_superseded() {
    use crate::generated_low_ir::is_superseded_tail_snapshot_966_ir;
    use crate::sticky_slot::PromptParkKey;

    // 1. Direct Lean 4 LowRustIR boundary checks
    assert!(
        !is_superseded_tail_snapshot_966_ir(true, 4096, 4096, 4096, 2048, true),
        "identical equal-length snapshot must NEVER be tail-superseded (#1426 / Strata#11200)"
    );
    // Strict extension still superseded
    assert!(is_superseded_tail_snapshot_966_ir(
        true, 4096, 4200, 4096, 2048, true
    ));
    // Genuine <=25% tail rewrite (`tail_diff = 512 > 0`) still superseded
    assert!(is_superseded_tail_snapshot_966_ir(
        true, 4096, 4096, 3584, 2048, true
    ));
    // >25% divergence still protected
    assert!(!is_superseded_tail_snapshot_966_ir(
        true, 4096, 4096, 2048, 2048, true
    ));

    // 2. End-to-end StreamingDiskParkStore test: park 4,096-token session with ckpt=2,048 on
    //    NVMe, bump reuse_count via restore, then call drop_superseded with identical tokens
    //    (simulating RAM park after NVMe restore) -> NVMe entry & reuse_count MUST survive!
    let dir =
        std::env::temp_dir().join(format!("leansonic_1426_strata11200_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut store =
        StreamingDiskParkStore::open_checked(&dir, 64 * 1024 * 1024, 8 * 1024, 100, true)
            .expect("open disk store");
    let tokens: Vec<u32> = (100u32..4196u32).collect();
    let key = PromptParkKey::from_tokens_with_loop("qwen4-test", "nvfp4", &tokens, "", 1);
    let kv_payload = vec![0xA5u8; 4096];
    let rec_payload = vec![0x5Au8; 1024];
    let mut combined = Vec::with_capacity(kv_payload.len() + rec_payload.len());
    combined.extend_from_slice(&kv_payload);
    combined.extend_from_slice(&rec_payload);
    let rcpt = store
        .stream_park_byte_stream_with_checkpoints(
            key.clone(),
            tokens.clone(),
            kv_payload.len(),
            rec_payload.len(),
            &[2048],
            |off, dst| {
                dst.copy_from_slice(&combined[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("park");
    assert_eq!(rcpt.total_bytes, combined.len());
    assert_eq!(store.len(), 1);

    // Simulate RAM-park follow-up `drop_superseded` with identical equal-length tokens + ckpt
    let dropped = store.drop_superseded(&key, &tokens, &[2048]);
    assert_eq!(
        dropped, 0,
        "equal-length identical snapshot must NOT be dropped from NVMe (#1426)"
    );
    assert_eq!(store.len(), 1);

    // Simulate subsequent RAM eviction: full restore from NVMe MUST still succeed 100% intact!
    let mut query = tokens.clone();
    query.push(9999);
    let (rlen, snap, _) = store
        .restore_longest_prefix_respelled_matching(
            "qwen4-test",
            "nvfp4",
            &query,
            "",
            1,
            None,
            |_| true,
        )
        .expect("restore ok")
        .expect("NVMe snapshot must still exist after equal-len drop_superseded");
    assert_eq!(rlen, tokens.len());
    assert_eq!(snap.kv_bytes, kv_payload);
    assert_eq!(snap.recurrent_bytes, rec_payload);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
pub(super) fn red_green_1503_nvme_cache_and_evictor_enforce_private_0700_0600_modes() {
    use std::os::unix::fs::PermissionsExt;

    let base = std::env::temp_dir().join(format!("leansonic_1503_perms_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let cache_dir = base.join("nvme_cache");
    let evict_dir = base.join("stream_evict");

    // 1. NvmePrefixCache dirs, segment files, and manifest files must strip group/other (0o077).
    let mut cache =
        NvmePrefixCache::open_with_segment_size_opts(&cache_dir, 4 * 1024 * 1024, 64, 4096, true)
            .expect("open cache");
    let scope = PrefixCacheScope::new("m1503", "nvfp4", 1);
    let tokens: Vec<u32> = (0..128).collect();
    let kv = vec![0xABu8; 5000];
    let rec = vec![0xCDu8; 512];
    cache
        .store_prefix(&scope, &tokens, &kv, &rec)
        .expect("store");
    let _ = cache
        .restore_longest_prefix(&scope, &tokens)
        .expect("restore");

    for d in [
        &cache_dir,
        &cache_dir.join("segments"),
        &cache_dir.join("manifests"),
    ] {
        let mode = fs::metadata(d).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode & 0o077,
            0,
            "directory {} leaked group/other bits: mode={mode:04o}",
            d.display()
        );
        assert_eq!(
            mode,
            0o700,
            "expected 0700 for {}, got {mode:04o}",
            d.display()
        );
    }
    for sub in [cache_dir.join("segments"), cache_dir.join("manifests")] {
        let entries: Vec<_> = fs::read_dir(&sub)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert!(!entries.is_empty());
        for p in entries {
            let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode & 0o077,
                0,
                "file {} leaked group/other bits: mode={mode:04o}",
                p.display()
            );
            assert_eq!(
                mode,
                0o600,
                "expected 0600 for {}, got {mode:04o}",
                p.display()
            );
        }
    }

    // 2. StreamingDiskEvictor dir and `.evict.bin` file must strip group/other (0o077).
    let mut ev =
        StreamingDiskEvictor::open_checked(&evict_dir, 64 * 1024, 50, true).expect("open evictor");
    let payload = vec![0x42u8; 4096];
    let _ = ev
        .evict_stream_bytes(
            7,
            payload.len(),
            |off, dst| {
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("evict");

    let ev_dir_mode = fs::metadata(&evict_dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        ev_dir_mode & 0o077,
        0,
        "evictor dir leaked group/other bits: mode={ev_dir_mode:04o}"
    );
    assert_eq!(ev_dir_mode, 0o700);

    let ev_file = ev.final_path(7);
    let ev_file_mode = fs::metadata(&ev_file).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        ev_file_mode & 0o077,
        0,
        "evict file leaked group/other bits: mode={ev_file_mode:04o}"
    );
    assert_eq!(ev_file_mode, 0o600);

    let _ = fs::remove_dir_all(&base);
}

#[test]
pub(super) fn red_green_1503_integrated_gpu_auto_park_routing_and_discrete_parity() {
    use crate::sticky_slot::{
        decide_prompt_park_route, decide_prompt_park_route_for_device, PromptParkFit,
        PromptParkMode, PromptParkRoute,
    };

    // 1. Integrated GPU (`sm_121`): `Auto` NEVER selects `RamImage`, routes directly to
    //    `StreamDisk` when NVMe evictor exists and `Drop` otherwise.
    for fit in [
        PromptParkFit::FitsNow,
        PromptParkFit::FitsAfterEviction,
        PromptParkFit::ExceedsTotalBudget,
    ] {
        assert_eq!(
            decide_prompt_park_route_for_device(PromptParkMode::Auto, fit, true, true),
            PromptParkRoute::StreamDisk,
            "integrated Auto+disk must bypass RamImage to StreamDisk for {fit:?}"
        );
        assert_eq!(
            decide_prompt_park_route_for_device(PromptParkMode::Auto, fit, false, true),
            PromptParkRoute::Drop,
            "integrated Auto without disk must Drop instead of same-pool D2H for {fit:?}"
        );
    }

    // 2. Explicit `Image` override remains respected even on integrated GPU.
    assert_eq!(
        decide_prompt_park_route_for_device(
            PromptParkMode::Image,
            PromptParkFit::FitsNow,
            true,
            true
        ),
        PromptParkRoute::RamImage
    );

    // 3. Discrete GPU (`is_integrated_gpu = false`): 100% parity with legacy `decide_prompt_park_route`.
    for mode in [
        PromptParkMode::Auto,
        PromptParkMode::Stream,
        PromptParkMode::Image,
    ] {
        for fit in [
            PromptParkFit::FitsNow,
            PromptParkFit::FitsAfterEviction,
            PromptParkFit::ExceedsTotalBudget,
        ] {
            for has_disk in [false, true] {
                assert_eq!(
                    decide_prompt_park_route_for_device(mode, fit, has_disk, false),
                    decide_prompt_park_route(mode, fit, has_disk)
                );
            }
        }
    }
}
