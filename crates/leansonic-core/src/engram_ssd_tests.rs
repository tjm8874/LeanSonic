//! Extracted unit tests for `engram_ssd.rs` (`Wave 7C` file-bloat refactoring).

#[cfg(test)]
mod tests {
    use super::super::*;
    use std::io::Write;

    #[test]
    fn align_4k_range_contains_arbitrary_unaligned_row_and_is_4k_multiple() {
        for off in [0u64, 1, 127, 128, 4095, 4096, 4097, 8190, 123_456] {
            for len in [128usize, 256, 512, 4096] {
                let (a_off, a_len, delta) = align_4k_range(off, len);
                assert_eq!(a_off % 4096, 0);
                assert_eq!(a_len % 4096, 0);
                assert!(a_off <= off);
                assert_eq!(a_off + delta as u64, off);
                assert!(off + len as u64 <= a_off + a_len as u64);
            }
        }
    }

    #[test]
    fn engram_ssd_mock_file_0ulp_exact_and_bounded_cache_conservation() {
        let tmp_dir =
            std::env::temp_dir().join(format!("leansonic_engram_ssd_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let fpath = tmp_dir.join("mock_engram_shard.bin");

        // 4 KiB-padded mock shard with an intentionally unaligned tensor header offset (73 bytes)
        let header_off = 73u64;
        let row_bytes = 128usize;
        let n_rows = 2048usize; // 256 KiB table
        let total_len = ((header_off as usize + n_rows * row_bytes).div_ceil(4096)) * 4096;
        let mut raw = vec![0u8; total_len];
        for r in 0..n_rows {
            let base = header_off as usize + r * row_bytes;
            for j in 0..row_bytes {
                raw[base + j] = ((r * 31 + j * 17 + 5) & 0xFF) as u8;
            }
        }
        {
            let mut f = File::create(&fpath).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        }

        let spec = EngramShardSpec {
            path: fpath.clone(),
            tensor_file_offset: header_off,
            tensor_byte_len: (n_rows * row_bytes) as u64,
            row_bytes,
            is_fp8: true,
        };
        // 1 MiB budget (minimum); test parallel prewarm + hit/miss 0-ULP parity
        let store = EngramSsdStore::open(vec![spec], 1).unwrap();
        let reqs: Vec<(usize, usize)> = (0..n_rows).step_by(3).map(|r| (0, r)).collect();
        store.prewarm_batch_parallel(&reqs, 4).unwrap();

        let mut buf = vec![0u8; row_bytes];
        for r in 0..n_rows {
            store.read_row_bytes(0, r, &mut buf).unwrap();
            let base = header_off as usize + r * row_bytes;
            assert_eq!(
                &buf[..],
                &raw[base..base + row_bytes],
                "0-ULP mismatch at row {r}"
            );
        }
        assert!(store.hits.load(Ordering::Relaxed) > 0);
        assert!(
            store.resident_cache_bytes() <= store.cache_budget_bytes(),
            "resident cache {} exceeded budget {}",
            store.resident_cache_bytes(),
            store.cache_budget_bytes()
        );

        let _ = std::fs::remove_file(&fpath);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn verify_window_parallel_gather_0ulp_dups_cross4k_evict_and_fail_closed_800() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "leansonic_engram_ssd_800_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let fpath_fp8 = tmp_dir.join("mock_engram_fp8.bin");
        let fpath_bf16 = tmp_dir.join("mock_engram_bf16.bin");

        // Header offset 4032 guarantees rows straddle 4 KiB O_DIRECT sector boundaries!
        let header_off = 4032u64;
        let n_rows = 2048usize;
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = ((i as f32) - 128.0) * 0.03125;
        }

        // 1. FP8 shard (128 B/row) & BF16 shard (256 B/row)
        let write_mock = |path: &PathBuf, row_bytes: usize, seed: usize| {
            let total_len = ((header_off as usize + n_rows * row_bytes).div_ceil(4096)) * 4096;
            let mut raw = vec![0u8; total_len];
            for r in 0..n_rows {
                let base = header_off as usize + r * row_bytes;
                for j in 0..row_bytes {
                    raw[base + j] = ((r * 37 + j * 13 + seed) & 0xFF) as u8;
                }
            }
            let mut f = File::create(path).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        };
        write_mock(&fpath_fp8, 128, 7);
        write_mock(&fpath_bf16, 256, 19);

        for (fpath, row_bytes, is_fp8) in [(&fpath_fp8, 128usize, true), (&fpath_bf16, 256, false)]
        {
            let spec = EngramShardSpec {
                path: fpath.clone(),
                tensor_file_offset: header_off,
                tensor_byte_len: (n_rows * row_bytes) as u64,
                row_bytes,
                is_fp8,
            };
            let store = EngramSsdStore::open(vec![spec], 1).unwrap();

            // Window with heavy duplicates, cross-4K rows (row 0 straddles 4096!), and > threshold misses
            let mut reqs: Vec<(usize, usize)> = Vec::with_capacity(1024);
            for i in 0..1024usize {
                let r = match i % 5 {
                    0 => 0,             // straddles 4 KiB sector boundary
                    1 => (i * 7) % 512, // repeated misses
                    2 => 31,            // cross-4K boundary for 128B & 256B
                    _ => (i * 19 + 3) % n_rows,
                };
                reqs.push((0, r));
            }

            let mut out_a = vec![f32::NAN; reqs.len() * 128];
            let mut out_b = vec![f32::NAN; reqs.len() * 128];
            let mut out_c = vec![f32::NAN; reqs.len() * 128];

            // Arm A: Serial
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::Serial, 4, 8);
            let st_a = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_a)
                .unwrap();

            // Arm B: PrewarmParallel
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::PrewarmParallel, 4, 8);
            let _ = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_b)
                .unwrap();

            // Arm C: WindowParallel (cold all-miss + duplicates)
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::WindowParallel, 4, 8);
            let st_c = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_c)
                .unwrap();

            assert_eq!(st_a.unique_misses, st_c.unique_misses);
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Arm B 0-ULP mismatch"
            );
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Arm C cold 0-ULP mismatch"
            );

            // Second call on identical reqs: 100% warm hit fast path!
            let mut out_hit = vec![f32::NAN; reqs.len() * 128];
            let st_hit = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_hit)
                .unwrap();
            assert_eq!(st_hit.unique_misses, 0);
            assert_eq!(st_hit.io_ops, 0);
            assert_eq!(st_hit.hits, reqs.len());
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_hit.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Arm C warm-hit 0-ULP mismatch"
            );

            // Fail-closed test: inject one out-of-bounds row in a cold parallel batch -> MUST fail
            // cleanly after draining workers, with 0 cache inserts and untouched sentinel miss slots!
            store.clear_cache();
            let mut bad_reqs: Vec<(usize, usize)> = (0..32).map(|r| (0, r)).collect();
            bad_reqs[17] = (0, n_rows + 5); // out of bounds
            let mut out_bad = vec![-999.0f32; bad_reqs.len() * 128];
            let err = store.gather_verify_window_f32(&bad_reqs, &lut, &mut out_bad);
            assert!(err.is_err(), "OOB row must fail closed");
            assert_eq!(
                store.resident_cache_bytes(),
                0,
                "failed parallel batch must NOT mutate CLOCK cache"
            );
            assert!(
                out_bad
                    .iter()
                    .all(|&v| v.to_bits() == (-999.0f32).to_bits()),
                "failed cold batch must NOT scatter partial miss rows"
            );
        }

        let _ = std::fs::remove_file(&fpath_fp8);
        let _ = std::fs::remove_file(&fpath_bf16);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    /// Issue `#849` Real Red->Green regression tests:
    /// 1. First `io_uring_enter` fails fatally on all 8 queued SQEs (`0` accepted) -> must return
    ///    `Err` immediately without waiting for unsubmitted CQEs, poison the ring, and forbid commit.
    /// 2. Partial submit accepts `3` of `8` SQEs, then fails fatally on the remaining `5` -> must
    ///    drain ONLY the `3` accepted completions (never waiting for the `5` unsubmitted SQEs),
    ///    return `Err`, poison the ring, and forbid cache/history commit.
    #[test]
    fn engram_ssd_iouring_submit_failure_drain_termination_849() {
        use std::cell::Cell;

        // Case 1: All 8 queued SQEs fail on the first `io_uring_enter` (0 accepted, EIO=5).
        let calls_case1 = Cell::new(0usize);
        let ready_case1 = Cell::new(0usize);
        let out1 = simulate_iouring_submit_drain(
            8,
            |to_submit, min_complete| {
                let c = calls_case1.get() + 1;
                calls_case1.set(c);
                assert!(
                    c <= 1,
                    "must NOT re-enter wait loop after 0-accepted fatal failure!"
                );
                assert_eq!(to_submit, 8);
                assert_eq!(min_complete, 1);
                Err(5) // EIO
            },
            || ready_case1.replace(0),
        );
        assert!(out1.err.is_some());
        assert_eq!(out1.accepted_total, 0);
        assert_eq!(out1.reaped_total, 0);
        assert_eq!(out1.unsubmitted_total, 8);
        assert!(out1.ring_poisoned);
        assert!(!out1.commit_allowed);
        assert_eq!(calls_case1.get(), 1);

        // Case 2: First `io_uring_enter` accepts 3 of 8 (1 CQE immediately ready), second fails
        // fatally (ENOMEM=12) on the remaining 5. Drain loop MUST wait ONLY for the remaining 2
        // accepted completions (`to_submit = 0, min_complete = 2`), NEVER 7 or 8!
        let calls_case2 = Cell::new(0usize);
        let ready_case2 = Cell::new(0usize);
        let drain_wants = std::cell::RefCell::new(Vec::<(usize, usize)>::new());
        let out2 = simulate_iouring_submit_drain(
            8,
            |to_submit, min_complete| {
                let c = calls_case2.get() + 1;
                calls_case2.set(c);
                assert!(
                    c <= 4,
                    "bounded termination violated: too many enter calls ({c})"
                );
                match c {
                    1 => {
                        assert_eq!(to_submit, 8);
                        assert_eq!(min_complete, 1);
                        ready_case2.set(1); // 1 of the 3 accepted completes immediately
                        Ok(3)
                    }
                    2 => {
                        assert_eq!(to_submit, 5);
                        assert_eq!(min_complete, 1);
                        Err(12) // ENOMEM on remaining 5
                    }
                    3 => {
                        // Drain-only pass: MUST request ONLY `to_submit=0, min_complete=2`!
                        drain_wants.borrow_mut().push((to_submit, min_complete));
                        assert_eq!(to_submit, 0);
                        assert_eq!(
                            min_complete, 2,
                            "must drain ONLY remaining 2 accepted CQEs, NEVER unsubmitted 5!"
                        );
                        ready_case2.set(2);
                        Ok(0)
                    }
                    _ => panic!("unexpected enter call #{c}"),
                }
            },
            || ready_case2.replace(0),
        );
        assert!(out2.err.is_some());
        assert_eq!(out2.accepted_total, 3);
        assert_eq!(out2.reaped_total, 3);
        assert_eq!(out2.unsubmitted_total, 5);
        assert!(out2.ring_poisoned);
        assert!(!out2.commit_allowed);
        assert_eq!(&*drain_wants.borrow(), &[(0, 2)]);

        // Case 3 (Control): Clean 8/8 submit & reap allows commit with zero poisoning.
        let ready_case3 = Cell::new(0usize);
        let out3 = simulate_iouring_submit_drain(
            8,
            |to_submit, _min_complete| {
                ready_case3.set(to_submit);
                Ok(to_submit)
            },
            || ready_case3.replace(0),
        );
        assert!(out3.err.is_none());
        assert_eq!(out3.accepted_total, 8);
        assert_eq!(out3.reaped_total, 8);
        assert_eq!(out3.unsubmitted_total, 0);
        assert!(!out3.ring_poisoned);
        assert!(out3.commit_allowed);
    }

    /// Issue `#850` Real Red->Green regression test:
    /// Explicitly passing an empty `--engram-ssd-source` / `LEANSONIC_ENGRAM_SSD_SOURCE` MUST
    /// fail closed (NEVER silently drop to `source_dir = None` and load base weights), while
    /// omitted remains `None` and non-empty strings (including `" "` and `"sample"`) match
    /// `ConfigSchema.optPath` (`!s.is_empty()`).
    #[test]
    fn engram_ssd_source_empty_fails_closed_and_matches_schema_850() {
        use crate::config::{validate_domain, ConfigVal};
        use crate::generated_config_schema::ConfigDomain;

        // 1. Omitted env var -> Ok(source_dir = None)
        let omitted = EngramSsdConfig::from_env_values(Some("1"), None, None).unwrap();
        assert!(omitted.enabled);
        assert_eq!(omitted.source_dir, None);

        // 2. Explicit empty string "" -> Err (matches ConfigDomain::OptPath rejecting "")
        assert!(!validate_domain(
            ConfigDomain::OptPath,
            &ConfigVal::Str(String::new())
        ));
        let err_empty = EngramSsdConfig::from_env_values(Some("1"), None, Some(""))
            .expect_err("empty LEANSONIC_ENGRAM_SSD_SOURCE must fail closed");
        assert!(err_empty.contains("empty"));

        // 3. Single whitespace " " -> NOT silently trimmed to None; matches ConfigSchema OptPath!
        assert!(validate_domain(
            ConfigDomain::OptPath,
            &ConfigVal::Str(" ".to_string())
        ));
        let ws = EngramSsdConfig::from_env_values(Some("1"), None, Some(" ")).unwrap();
        assert!(ws.enabled);
        assert_eq!(ws.source_dir, Some(PathBuf::from(" ")));

        // 4. Valid path "sample" -> Ok(Some("sample"))
        let sample = EngramSsdConfig::from_env_values(Some("1"), None, Some("sample")).unwrap();
        assert!(sample.enabled);
        assert_eq!(sample.source_dir, Some(PathBuf::from("sample")));
    }

    #[test]
    fn engram_ssd_bf16_external_source_validation_and_sector_alignment_838() {
        let mk = |is_fp8: bool, rb: usize, len: u64| EngramShardSpec {
            path: PathBuf::from("shard.safetensors"),
            tensor_file_offset: 4096,
            tensor_byte_len: len,
            row_bytes: rb,
            is_fp8,
        };
        // Valid 2-shard BF16 (256 B/row) & FP8 (128 B/row)
        let bf16_ok = vec![mk(false, 256, 100 * 256), mk(false, 256, 100 * 256)];
        assert!(validate_engram_shard_specs(&bf16_ok, 2, 100).is_ok());
        let fp8_ok = vec![mk(true, 128, 100 * 128), mk(true, 128, 100 * 128)];
        assert!(validate_engram_shard_specs(&fp8_ok, 2, 100).is_ok());

        // Fail-closed: wrong shard count, mixed dtype, mismatched row_bytes, truncated len
        assert!(validate_engram_shard_specs(&bf16_ok, 3, 100).is_err());
        let mixed = vec![mk(false, 256, 100 * 256), mk(true, 128, 100 * 128)];
        assert!(validate_engram_shard_specs(&mixed, 2, 100).is_err());
        let bad_rb = vec![mk(false, 128, 100 * 128), mk(false, 128, 100 * 128)];
        assert!(validate_engram_shard_specs(&bad_rb, 2, 100).is_err());
        let truncated = vec![mk(false, 256, 99 * 256), mk(false, 256, 100 * 256)];
        assert!(validate_engram_shard_specs(&truncated, 2, 100).is_err());

        // 256-byte-aligned BF16 row offset always lands inside a single 4 KiB O_DIRECT sector
        for row in 0u64..32 {
            let off = 4096 + row * 256;
            let (aoff, alen, delta) = align_4k_range(off, 256);
            assert_eq!(aoff % 4096, 0);
            assert_eq!(alen, 4096);
            assert!(delta + 256 <= 4096);
        }
    }

    #[test]
    fn engram_ssd_iouring_abi_parity_fallback_and_fail_closed_834() {
        // 1. User-data tag injectivity & roundtrip across all platforms
        for (g, s, m) in [(1u32, 0u16, 0u16), (42, 63, 4095), (u32::MAX, 65535, 65535)] {
            let c = encode_iouring_user_data(g, s, m);
            assert_eq!(decode_iouring_user_data(c), (g, s, m));
        }

        // 2. Exact Linux kernel io_uring ABI struct size & field offset invariants
        #[cfg(target_os = "linux")]
        {
            assert_eq!(core::mem::size_of::<linux_iouring::IoSqringOffsets>(), 40);
            assert_eq!(core::mem::size_of::<linux_iouring::IoCqringOffsets>(), 40);
            assert_eq!(core::mem::size_of::<linux_iouring::IoUringParams>(), 120);
            assert_eq!(core::mem::size_of::<linux_iouring::IoUringSqe>(), 64);
            assert_eq!(core::mem::size_of::<linux_iouring::IoUringCqe>(), 16);
            assert_eq!(
                core::mem::offset_of!(linux_iouring::IoUringParams, sq_off),
                40
            );
            assert_eq!(
                core::mem::offset_of!(linux_iouring::IoUringParams, cq_off),
                80
            );
            assert_eq!(core::mem::offset_of!(linux_iouring::IoUringSqe, opcode), 0);
            assert_eq!(core::mem::offset_of!(linux_iouring::IoUringSqe, fd), 4);
            assert_eq!(core::mem::offset_of!(linux_iouring::IoUringSqe, off), 8);
            assert_eq!(core::mem::offset_of!(linux_iouring::IoUringSqe, addr), 16);
            assert_eq!(core::mem::offset_of!(linux_iouring::IoUringSqe, len), 24);
            assert_eq!(
                core::mem::offset_of!(linux_iouring::IoUringSqe, user_data),
                32
            );
        }

        // 3. End-to-end 0-ULP parity across Serial, WindowParallel(8/16), IoUring(QD 8/16/32/64),
        //    disabled fallback, small-miss sync fast path, and fail-closed OOB/short-read handling!
        let tmp_dir =
            std::env::temp_dir().join(format!("leansonic_engram_834_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let fpath_fp8 = tmp_dir.join("mock_834_fp8.bin");
        let fpath_bf16 = tmp_dir.join("mock_834_bf16.bin");

        let header_off = 3984u64; // intentionally straddles 4 KiB sector boundaries!
        let n_rows = 512usize;
        for (path, rb) in [(&fpath_fp8, 128usize), (&fpath_bf16, 256usize)] {
            let total_len = ((header_off as usize + n_rows * rb).div_ceil(4096)) * 4096;
            let mut raw = vec![0u8; total_len];
            for r in 0..n_rows {
                let base = header_off as usize + r * rb;
                for b in 0..rb {
                    raw[base + b] = ((r * 37 + b * 13 + 7) & 0xff) as u8;
                }
            }
            let mut f = File::create(path).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        }

        let mut lut = [0.0f32; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i as f32) * 0.03125 - 4.0;
        }

        let mut reqs: Vec<(usize, usize)> = Vec::new();
        for k in 0..320usize {
            let row = (k * 43 + 11) % n_rows;
            reqs.push((0, row));
            if k % 5 == 0 {
                reqs.push((0, row)); // duplicate ref
            }
        }

        for (path, rb, is_fp8) in [(&fpath_fp8, 128usize, true), (&fpath_bf16, 256usize, false)] {
            let spec = EngramShardSpec {
                path: path.clone(),
                tensor_file_offset: header_off,
                tensor_byte_len: (n_rows * rb) as u64,
                row_bytes: rb,
                is_fp8,
            };
            let store = EngramSsdStore::open(vec![spec], 4).unwrap();

            let mut out_ref = vec![f32::NAN; reqs.len() * 128];
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::Serial, 1, 8);
            let st_ref = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_ref)
                .unwrap();
            let ref_bits: Vec<u32> = out_ref.iter().map(|v| v.to_bits()).collect();

            // WindowParallel w=8, w=16 and IoUring qd=8,16,32,64
            for (mode, conc) in [
                (SsdVerifyGatherMode::WindowParallel, 8usize),
                (SsdVerifyGatherMode::WindowParallel, 16),
                (SsdVerifyGatherMode::IoUring, 8),
                (SsdVerifyGatherMode::IoUring, 16),
                (SsdVerifyGatherMode::IoUring, 32),
                (SsdVerifyGatherMode::IoUring, 64),
            ] {
                store.clear_cache();
                store.set_verify_gather_config(mode, conc, 8);
                let mut out_cand = vec![f32::NAN; reqs.len() * 128];
                let st = store
                    .gather_verify_window_f32(&reqs, &lut, &mut out_cand)
                    .unwrap();
                assert_eq!(st.unique_misses, st_ref.unique_misses);
                assert_eq!(
                    out_cand.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_bits,
                    "0-ULP mismatch for mode={mode:?} conc={conc}"
                );
            }

            // Small-miss (< threshold=8) stays sync without io_uring
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::IoUring, 32, 8);
            let small_reqs = &reqs[..4];
            let mut out_small = vec![f32::NAN; small_reqs.len() * 128];
            let st_small = store
                .gather_verify_window_f32(small_reqs, &lut, &mut out_small)
                .unwrap();
            assert!(!st_small.used_iouring);

            // Fail-closed OOB error in IoUring mode: drains all in-flight CQEs, 0 CLOCK inserts!
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::IoUring, 32, 8);
            let mut bad_reqs: Vec<(usize, usize)> = (0..64).map(|r| (0, r)).collect();
            bad_reqs[37] = (0, n_rows + 3);
            let mut out_bad = vec![-777.0f32; bad_reqs.len() * 128];
            assert!(store
                .gather_verify_window_f32(&bad_reqs, &lut, &mut out_bad)
                .is_err());
            assert_eq!(store.resident_cache_bytes(), 0);
            assert!(out_bad
                .iter()
                .all(|&v| v.to_bits() == (-777.0f32).to_bits()));

            // Disabled fallback on Linux seamlessly falls back to WindowParallel (0-ULP)
            #[cfg(target_os = "linux")]
            {
                store.clear_cache();
                store.set_verify_gather_config(SsdVerifyGatherMode::IoUring, 32, 8);
                store.set_iouring_disabled_for_test(true);
                let mut out_fb = vec![f32::NAN; reqs.len() * 128];
                let st_fb = store
                    .gather_verify_window_f32(&reqs, &lut, &mut out_fb)
                    .unwrap();
                assert!(!st_fb.used_iouring);
                assert_eq!(
                    out_fb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_bits
                );
                store.set_iouring_disabled_for_test(false);
            }
        }

        let _ = std::fs::remove_file(&fpath_fp8);
        let _ = std::fs::remove_file(&fpath_bf16);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    /// Issue #834 Step 1: Controlled NVMe replay benchmark comparing identical miss streams across
    /// Arm A (`WindowParallel 8`), Arm B (`WindowParallel 16`), and Arm C (`IoUring QD 8/16/32/64`).
    #[test]
    #[ignore = "requires local NVMe Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn engram_ssd_replay_834_arm_a_b_c() {
        let dir = PathBuf::from(
            std::env::var("Q4_TEST_WEIGHTS_DIR")
                .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 directory"),
        );
        let shard_keys: Vec<String> = (0..128usize)
            .map(|s| format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"))
            .collect();
        let locs = crate::safetensors::resolve_tensor_locations_from_dir(&dir, &shard_keys)
            .expect("resolve Engram shard locations");
        let mut specs = Vec::with_capacity(128);
        for loc in locs {
            let is_fp8 = loc.dtype == "F8_E4M3";
            let row_bytes = if is_fp8 { 128 } else { 256 };
            specs.push(EngramShardSpec {
                path: loc.path,
                tensor_file_offset: loc.file_offset,
                tensor_byte_len: loc.byte_len,
                row_bytes,
                is_fp8,
            });
        }
        let rows_per_shard = (specs[0].tensor_byte_len as usize) / specs[0].row_bytes;
        let store = EngramSsdStore::open(specs, 256).expect("open EngramSsdStore");
        assert!(
            store.all_odirect_active(),
            "replay benchmark requires O_DIRECT on local NVMe"
        );

        let n_windows: usize = std::env::var("Q4_834_REPLAY_WINDOWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        let refs_per_win: usize = std::env::var("Q4_834_REPLAY_REFS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2800);

        // Deterministic synthetic miss stream matching C=32 DFlash2 verify (~176K unique misses).
        let mut windows: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n_windows);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..n_windows {
            let mut reqs = Vec::with_capacity(refs_per_win);
            for k in 0..refs_per_win {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let shard = ((state >> 32) as usize) % 128;
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let row = ((state >> 16) as usize) % rows_per_shard;
                reqs.push((shard, row));
                if k % 25 == 0 {
                    reqs.push((shard, row));
                }
            }
            windows.push(reqs);
        }

        let mut lut = [0.0f32; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i as f32) * 0.015625 - 2.0;
        }

        #[cfg(target_os = "linux")]
        let read_cpu_ms = || -> (f64, f64) {
            // Parse utime (field 14) and stime (field 15) from /proc/self/stat (100 Hz ticks -> 10 ms/tick;
            // query sysconf(_SC_CLK_TCK) via /proc or standard 100 Hz, avoiding extern getrusage signature clashes).
            let Ok(s) = std::fs::read_to_string("/proc/self/stat") else {
                return (0.0, 0.0);
            };
            let Some(rp) = s.rfind(')') else {
                return (0.0, 0.0);
            };
            let fields: Vec<&str> = s[rp + 2..].split_whitespace().collect();
            let ut: f64 = fields.get(11).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let st: f64 = fields.get(12).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            (ut * 10.0, st * 10.0)
        };
        #[cfg(not(target_os = "linux"))]
        let read_cpu_ms = || -> (f64, f64) { (0.0, 0.0) };

        let arms: [(&str, SsdVerifyGatherMode, usize); 6] = [
            ("A_pread_w8", SsdVerifyGatherMode::WindowParallel, 8),
            ("B_pread_w16", SsdVerifyGatherMode::WindowParallel, 16),
            ("C_uring_qd8", SsdVerifyGatherMode::IoUring, 8),
            ("C_uring_qd16", SsdVerifyGatherMode::IoUring, 16),
            ("C_uring_qd32", SsdVerifyGatherMode::IoUring, 32),
            ("C_uring_qd64", SsdVerifyGatherMode::IoUring, 64),
        ];

        let max_refs = windows.iter().map(|w| w.len()).max().unwrap_or(0);
        let mut ple_buf = vec![0.0f32; max_refs * 128];
        let mut ref_hash: Option<u64> = None;

        for (label, mode, conc) in arms {
            store.clear_cache();
            store.set_verify_gather_config(mode, conc, 8);
            let mut win_ms = Vec::with_capacity(n_windows);
            let mut total_misses = 0usize;
            let mut total_io_bytes = 0u64;
            let mut max_in_flight = 0usize;
            let mut used_uring = false;
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;

            let (u0, s0) = read_cpu_ms();
            let t0 = std::time::Instant::now();
            for reqs in &windows {
                let st = store
                    .gather_verify_window_f32(reqs, &lut, &mut ple_buf[..reqs.len() * 128])
                    .expect("gather_verify_window_f32");
                win_ms.push(st.gather_ns as f64 / 1e6);
                total_misses += st.unique_misses;
                total_io_bytes += st.io_bytes;
                max_in_flight = max_in_flight.max(st.peak_in_flight);
                used_uring |= st.used_iouring;
                // Sample-hash decoded output across every window for 0-ULP parity
                for &v in ple_buf[..reqs.len() * 128].iter().step_by(31) {
                    hash ^= v.to_bits() as u64;
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let (u1, s1) = read_cpu_ms();
            let cpu_user_ms = u1 - u0;
            let cpu_sys_ms = s1 - s0;
            win_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p50 = win_ms[win_ms.len() / 2];
            let p95 = win_ms[(win_ms.len() * 95 / 100).min(win_ms.len() - 1)];
            let iops = (total_misses as f64) / (wall_ms / 1e3);

            if let Some(rh) = ref_hash {
                assert_eq!(rh, hash, "replay 0-ULP mismatch on {label}");
            } else {
                ref_hash = Some(hash);
            }
            println!(
                "[834-REPLAY {label:<12}] wall={wall_ms:7.1}ms sum={:7.1}ms p50={p50:5.2}ms p95={p95:5.2}ms | \
                 cpu_user={cpu_user_ms:6.1}ms cpu_sys={cpu_sys_ms:6.1}ms cpu_tot={:6.1}ms | \
                 misses={total_misses} iops={iops:8.0} peak_qd={max_in_flight:2} uring={used_uring} io_mib={:.1} | 0-ULP=PASS",
                win_ms.iter().sum::<f64>(),
                cpu_user_ms + cpu_sys_ms,
                total_io_bytes as f64 / 1048576.0,
            );
        }
    }

    #[test]
    fn anchor_prefetch_async_overlap_0ulp_mismatch_and_cancel_898() {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_engram_anchor_898_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let shard_path = dir.join("shard0.bin");
        let row_bytes = 256usize; // 128 BF16 elements
        let n_rows = 256usize;
        let mut blob = vec![0u8; 4096 + n_rows * row_bytes];
        for r in 0..n_rows {
            for c in 0..128 {
                let v = ((r * 131 + c * 17) as f32) * 0.00390625 - 2.0;
                let bf16 = (v.to_bits() >> 16) as u16;
                let off = 4096 + r * row_bytes + c * 2;
                blob[off..off + 2].copy_from_slice(&bf16.to_le_bytes());
            }
        }
        std::fs::write(&shard_path, &blob).unwrap();

        let specs: Vec<EngramShardSpec> = (0..16)
            .map(|_| EngramShardSpec {
                path: shard_path.clone(),
                tensor_file_offset: 4096,
                tensor_byte_len: (n_rows * row_bytes) as u64,
                row_bytes,
                is_fp8: false,
            })
            .collect();
        let store = EngramSsdStore::open(specs, 1).expect("open store");
        let lut = [0.0f32; 256];

        // 1. Matching anchor prefetch + 8-row verify window (128 refs) == serial reference 0-ULP!
        let mut reqs = Vec::with_capacity(128);
        for t in 0..8usize {
            for h in 0..16usize {
                reqs.push((h, (t * 19 + h * 7) % n_rows));
            }
        }
        let mut ref_out = vec![0.0f32; 128 * 128];
        let mut raw = [0u8; 256];
        for (i, &(s, r)) in reqs.iter().enumerate() {
            store.read_row_bytes(s, r, &mut raw).unwrap();
            store.decode_raw_to_f32(s, &raw, &lut, &mut ref_out[i * 128..(i + 1) * 128]);
        }

        store.clear_cache();
        let anchor: [(usize, usize); 16] = core::array::from_fn(|h| reqs[h]);
        let ep1 = store.begin_anchor_prefetch(&anchor).unwrap();
        assert_eq!(ep1, 1);
        let mut got_out = vec![0.0f32; 128 * 128];
        let st = store
            .gather_verify_window_with_anchor_f32(&reqs, &lut, &mut got_out)
            .unwrap();
        assert_eq!(st.logical_refs, 128);
        assert_eq!(
            got_out, ref_out,
            "#898 prefetched anchor + tail must be 0-ULP exact!"
        );

        // 2. Red->Green boundary: anchor prefetched for A, then window switches to different t=0
        //    (e.g. Suffix bypass or context reset) -> MUST drain stale ticket & return exact B!
        store.clear_cache();
        let ep2 = store.begin_anchor_prefetch(&anchor).unwrap();
        assert_eq!(ep2, 2);
        let mut reqs_b = reqs.clone();
        reqs_b[0] = (0, 200);
        reqs_b[15] = (15, 201);
        let mut ref_b = vec![0.0f32; 128 * 128];
        for (i, &(s, r)) in reqs_b.iter().enumerate() {
            store.read_row_bytes(s, r, &mut raw).unwrap();
            store.decode_raw_to_f32(s, &raw, &lut, &mut ref_b[i * 128..(i + 1) * 128]);
        }
        store.clear_cache();
        let _ = store.begin_anchor_prefetch(&anchor).unwrap();
        let mut got_b = vec![0.0f32; 128 * 128];
        let _ = store
            .gather_verify_window_with_anchor_f32(&reqs_b, &lut, &mut got_b)
            .unwrap();
        assert_eq!(
            got_b, ref_b,
            "#898 mismatched anchor must fail closed to exact 0-ULP!"
        );

        // 3. Cancel / Drop drain while in-flight must never hang or leak.
        store.clear_cache();
        let _ = store.begin_anchor_prefetch(&anchor).unwrap();
        store.cancel_anchor_prefetch();
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_ssd_r2_open_rejects_oversized_row_bytes_and_clamps_huge_cache_mib() {
        let dir =
            std::env::temp_dir().join(format!("leansonic_engram_r2_guards_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let shard_path = dir.join("shard0.bin");
        std::fs::write(&shard_path, vec![0u8; 8192]).unwrap();

        // Defect #2b: row_bytes > 256 must fail closed in `open` instead of panicking in AnchorPrefetchBuf.
        let bad_spec = EngramShardSpec {
            path: shard_path.clone(),
            tensor_file_offset: 0,
            tensor_byte_len: 8192,
            row_bytes: 512,
            is_fp8: false,
        };
        assert!(
            EngramSsdStore::open(vec![bad_spec], 16).is_err(),
            "row_bytes > 256 must be rejected fail-closed"
        );

        // Defect #2a: cache_mib = usize::MAX must clamp cleanly via Lean SSOT without overflow panic.
        let ok_spec = EngramShardSpec {
            path: shard_path,
            tensor_file_offset: 0,
            tensor_byte_len: 8192,
            row_bytes: 128,
            is_fp8: true,
        };
        let store = EngramSsdStore::open(vec![ok_spec], usize::MAX).unwrap();
        assert_eq!(
            store.cache_budget_bytes(),
            crate::generated_spec::ENGRAM_SSD_MAX_CACHE_MIB_SSOT
                * crate::generated_spec::BYTES_PER_MIB
        );

        // Defect #2c: deduplicated anchor misses must report exact hit_mask count (`0`), not `16 - unique_misses` (`15`).
        let dup_anchor = [(0usize, 0usize); 16];
        let _ = store.begin_anchor_prefetch(&dup_anchor).unwrap();
        let lut = [1.0f32; 256];
        let mut ple = vec![0.0f32; 16 * 128];
        let _ = store
            .gather_verify_window_with_anchor_f32(&dup_anchor, &lut, &mut ple)
            .unwrap();
        assert_eq!(store.hits.load(Ordering::Relaxed), 0);
        assert_eq!(store.misses.load(Ordering::Relaxed), 1);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_ssd_1061_open_rejects_short_row_bytes_for_format_and_decodes_valid() {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_engram_1061_row_bytes_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let shard_path = dir.join("shard0.bin");
        std::fs::write(&shard_path, vec![0u8; 4096]).unwrap();

        // Short row_bytes for format (`BF16` 128 B, `FP8` 127 B) MUST be rejected by BOTH
        // `validate_engram_shard_specs` AND `EngramSsdStore::open` BEFORE opening any file.
        for (is_fp8, row_bytes) in [(false, 128usize), (true, 127usize)] {
            let spec = EngramShardSpec {
                path: shard_path.clone(),
                tensor_file_offset: 0,
                tensor_byte_len: row_bytes as u64,
                row_bytes,
                is_fp8,
            };
            assert!(
                validate_engram_shard_specs(std::slice::from_ref(&spec), 1, 1).is_err(),
                "validate_engram_shard_specs must reject is_fp8={is_fp8} row_bytes={row_bytes}"
            );
            assert!(
                EngramSsdStore::open(vec![spec], 1).is_err(),
                "EngramSsdStore::open must reject is_fp8={is_fp8} row_bytes={row_bytes}"
            );

            // Also verify validation fires BEFORE attempting to open the path.
            let missing_spec = EngramShardSpec {
                path: dir.join("nonexistent_should_not_open.bin"),
                tensor_file_offset: 0,
                tensor_byte_len: row_bytes as u64,
                row_bytes,
                is_fp8,
            };
            let err = EngramSsdStore::open(vec![missing_spec], 1)
                .err()
                .expect("invalid format/row_bytes must fail before file open");
            assert!(
                err.contains("invalid row_bytes"),
                "expected row_bytes validation error before file open, got: {err}"
            );
        }

        // Valid format-matched specs (`BF16` 256 B, `FP8` 128 B) MUST open and decode cleanly.
        for (is_fp8, row_bytes) in [(false, 256usize), (true, 128usize)] {
            let spec = EngramShardSpec {
                path: shard_path.clone(),
                tensor_file_offset: 0,
                tensor_byte_len: row_bytes as u64,
                row_bytes,
                is_fp8,
            };
            validate_engram_shard_specs(std::slice::from_ref(&spec), 1, 1).unwrap();
            let store = EngramSsdStore::open(vec![spec], 1).unwrap();
            let mut out = [f32::NAN; 128];
            store
                .gather_verify_window_f32(&[(0, 0)], &[0.0; 256], &mut out)
                .unwrap();
            assert!(
                out.iter().all(|&v| v == 0.0),
                "decoded zero row must be 0.0 for is_fp8={is_fp8} row_bytes={row_bytes}"
            );
            drop(store);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1296_engram_ssd_dispatch_and_boundaries() {
        use crate::generated_low_ir::engram_ssd_dispatch_mode_1296_ir;

        // 4 KiB O_DIRECT alignment boundary checks (4095 / 4096 / 4097)
        for off in [0u64, 1, 4095, 4096, 4097, 8191, 8192] {
            for len in [128usize, 256] {
                let (a_off, a_len, delta) = align_4k_range(off, len);
                assert_eq!(a_off % 4096, 0);
                assert_eq!(a_len % 4096, 0);
                assert_eq!(a_off + delta as u64, off);
                assert!(off + len as u64 <= a_off + a_len as u64);
            }
        }
        // io_uring 64-bit user_data round-trip bijection
        for (g, s, m) in [
            (0u32, 0u16, 0u16),
            (1, 63, 4095),
            (u32::MAX, u16::MAX, u16::MAX),
        ] {
            let cookie = encode_iouring_user_data(g, s, m);
            assert_eq!(decode_iouring_user_data(cookie), (g, s, m));
        }
        // Deterministic dispatch mode transitions
        assert_eq!(
            engram_ssd_dispatch_mode_1296_ir(true, 7, 8, 64, true, true),
            0
        );
        assert_eq!(
            engram_ssd_dispatch_mode_1296_ir(true, 8, 8, 1, true, true),
            0
        );
        assert_eq!(
            engram_ssd_dispatch_mode_1296_ir(true, 8, 8, 64, true, true),
            2
        );
        assert_eq!(
            engram_ssd_dispatch_mode_1296_ir(true, 8, 8, 64, false, true),
            1
        );
        assert_eq!(
            engram_ssd_dispatch_mode_1296_ir(true, 8, 8, 64, true, false),
            1
        );
        assert_eq!(
            engram_ssd_dispatch_mode_1296_ir(false, 8, 8, 8, true, true),
            1
        );
    }
}
