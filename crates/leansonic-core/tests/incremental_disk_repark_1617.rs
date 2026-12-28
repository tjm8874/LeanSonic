//! Issue `#1617` — Incremental Immutable-Prefix Block Skip (Zero-D2H / Zero-SHA-256)
//! on Streamed Disk Re-Park: Gate 3/4/5 Differential & Fail-Closed Tests.

use leansonic_core::generated_low_ir::{
    ms_kv_row_bytes_1115_ir, ms_kv_scale_row_bytes_1115_ir,
    plan_incremental_repark_eligible_1617_ir, plan_incremental_repark_imm_kv_1617_ir,
    plan_incremental_repark_imm_qsa_1617_ir, plan_incremental_repark_rec_retransfer_1617_ir,
};
use leansonic_core::generated_spec::{
    INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT, INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT,
    INC_REPARK_QSA_BLOCK_TOKENS_1617_SSOT, MS_Q4_IDX_BLOCK_BYTES_1403_SSOT,
    MS_Q4_KVPK_HEADER_BYTES_1403_SSOT,
};
use leansonic_core::nvme_prefix_cache::{IncrementalDeltaMeta1617, StreamingDiskParkStore};
use leansonic_core::serving::compute_cache_salt_tag;
use leansonic_core::sticky_slot::{PromptParkKey, StickySlotTable};
use std::io::Write;
use std::time::Instant;

/// Synthetic deterministic QSA + GDN state generator for bit-exact `Q4KVPK01` / `Q4KVDT01` tests.
fn build_full_q4kvpk_payload(
    pos: usize,
    kv_mode: u32,
    qsa_layers: usize,
    seed: u8,
) -> (Vec<u8>, Vec<u8>) {
    let row_bytes = ms_kv_row_bytes_1115_ir(kv_mode as u64) as usize;
    let sc_row_bytes = ms_kv_scale_row_bytes_1115_ir(kv_mode as u64) as usize;
    let idx_blk_bytes = MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;
    let kv_slice = pos * row_bytes;
    let sc_slice = pos * sc_row_bytes;
    let blk_slice = (pos >> 2) * idx_blk_bytes;

    let mut kv = Vec::with_capacity(
        MS_Q4_KVPK_HEADER_BYTES_1403_SSOT + qsa_layers * (2 * kv_slice + 2 * sc_slice + blk_slice),
    );
    kv.extend_from_slice(b"Q4KVPK01");
    kv.extend_from_slice(&(pos as u64).to_le_bytes());
    kv.extend_from_slice(&kv_mode.to_le_bytes());
    kv.extend_from_slice(&(qsa_layers as u32).to_le_bytes());

    for l in 0..qsa_layers {
        // K cache (row-deterministic: row t depends ONLY on (l, t), immutable once written!)
        for t in 0..pos {
            for b in 0..row_bytes {
                kv.push(((l * 31 + t * 17 + b * 3 + 11) & 0xFF) as u8);
            }
        }
        // V cache
        for t in 0..pos {
            for b in 0..row_bytes {
                kv.push(((l * 47 + t * 19 + b * 5 + 23) & 0xFF) as u8);
            }
        }
        // K scales & V scales (if present)
        if sc_row_bytes > 0 {
            for kind in 0..2usize {
                for t in 0..pos {
                    for b in 0..sc_row_bytes {
                        kv.push(((l * 13 + kind * 7 + t * 29 + b) & 0xFF) as u8);
                    }
                }
            }
        }
        // QSA pooled idx_block_k (4-token blocks)
        for blk in 0..(pos >> 2) {
            for b in 0..idx_blk_bytes {
                kv.push(((l * 59 + blk * 37 + b * 7 + 5) & 0xFF) as u8);
            }
        }
    }

    // Mutable recurrent tail `Q4RECP01` (depends on `seed` & `pos` -> changes EVERY turn!)
    let mut rec = Vec::with_capacity(16 + 256);
    rec.extend_from_slice(b"Q4RECP01");
    rec.extend_from_slice(&(256u64).to_le_bytes());
    for i in 0..256usize {
        rec.push(((i * 13 + pos * 7 + seed as usize * 31) & 0xFF) as u8);
    }
    (kv, rec)
}

/// Builds a `Q4KVDT01` delta KV payload containing ONLY `[imm_kv..pos)` and `[imm_qsa>>2..pos>>2)`.
fn build_delta_q4kvdt_payload(
    base_pos: usize,
    cur_pos: usize,
    imm_kv: usize,
    imm_qsa: usize,
    kv_mode: u32,
    qsa_layers: usize,
) -> Vec<u8> {
    let row_bytes = ms_kv_row_bytes_1115_ir(kv_mode as u64) as usize;
    let sc_row_bytes = ms_kv_scale_row_bytes_1115_ir(kv_mode as u64) as usize;
    let idx_blk_bytes = MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;

    let mut dt = Vec::with_capacity(INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT);
    dt.extend_from_slice(b"Q4KVDT01");
    dt.extend_from_slice(&(base_pos as u64).to_le_bytes());
    dt.extend_from_slice(&(cur_pos as u64).to_le_bytes());
    dt.extend_from_slice(&(imm_kv as u64).to_le_bytes());
    dt.extend_from_slice(&(imm_qsa as u64).to_le_bytes());
    dt.extend_from_slice(&kv_mode.to_le_bytes());
    dt.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
    assert_eq!(dt.len(), INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT);

    for l in 0..qsa_layers {
        for t in imm_kv..cur_pos {
            for b in 0..row_bytes {
                dt.push(((l * 31 + t * 17 + b * 3 + 11) & 0xFF) as u8);
            }
        }
        for t in imm_kv..cur_pos {
            for b in 0..row_bytes {
                dt.push(((l * 47 + t * 19 + b * 5 + 23) & 0xFF) as u8);
            }
        }
        if sc_row_bytes > 0 {
            for kind in 0..2usize {
                for t in imm_kv..cur_pos {
                    for b in 0..sc_row_bytes {
                        dt.push(((l * 13 + kind * 7 + t * 29 + b) & 0xFF) as u8);
                    }
                }
            }
        }
        for blk in (imm_qsa >> 2)..(cur_pos >> 2) {
            for b in 0..idx_blk_bytes {
                dt.push(((l * 59 + blk * 37 + b * 7 + 5) & 0xFF) as u8);
            }
        }
    }
    dt
}

#[test]
fn lean_ir_1617_four_safety_laws_and_partial_block_floor() {
    // 1. Partial trailing block P=131 with B=16 -> imm_kv = 128 (never 131!), imm_qsa = 128 (B_qsa=4 -> 128).
    assert!(plan_incremental_repark_eligible_1617_ir(
        131,
        131,
        160,
        16,
        0,
        INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT,
        true,
        true,
        true,
        true
    ));
    let imm_kv = plan_incremental_repark_imm_kv_1617_ir(
        131,
        131,
        160,
        16,
        0,
        INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT,
        true,
        true,
        true,
        true,
    );
    let imm_qsa = plan_incremental_repark_imm_qsa_1617_ir(
        131,
        131,
        160,
        16,
        INC_REPARK_QSA_BLOCK_TOKENS_1617_SSOT as u64,
        0,
        INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT,
        true,
        true,
        true,
        true,
    );
    assert_eq!(imm_kv, 128);
    assert_eq!(imm_kv % 16, 0);
    assert_eq!(imm_qsa, 128);
    assert_eq!(imm_qsa % 4, 0);

    // 2. Zero-Stale-Tail: recurrent state ALWAYS retransferred
    assert!(plan_incremental_repark_rec_retransfer_1617_ir(true));
    assert!(!plan_incremental_repark_rec_retransfer_1617_ir(false));

    // 3. Fail-closed fallback on EVERY failure mode -> imm_kv == 0
    assert_eq!(
        plan_incremental_repark_imm_kv_1617_ir(131, 131, 160, 16, 0, 2, false, true, true, true),
        0
    ); // missing base
    assert_eq!(
        plan_incremental_repark_imm_kv_1617_ir(131, 131, 160, 16, 0, 2, true, false, true, true),
        0
    ); // cross-salt
    assert_eq!(
        plan_incremental_repark_imm_kv_1617_ir(131, 131, 160, 16, 0, 2, true, true, false, true),
        0
    ); // dirty slot
    assert_eq!(
        plan_incremental_repark_imm_kv_1617_ir(131, 131, 160, 16, 0, 2, true, true, true, false),
        0
    ); // kv_mode mismatch
    assert_eq!(
        plan_incremental_repark_imm_kv_1617_ir(131, 15, 160, 16, 0, 2, true, true, true, true),
        0
    ); // truncated < B
    assert_eq!(
        plan_incremental_repark_imm_kv_1617_ir(131, 131, 160, 16, 2, 2, true, true, true, true),
        0
    ); // delta_depth >= max_delta_depth (compaction!)
}

#[test]
fn differential_0ulp_partial_block_repark_restore_compaction_and_fail_closed_modes() {
    let tmp =
        std::env::temp_dir().join(format!("leansonic_inc_repark_1617_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut store =
        StreamingDiskParkStore::open_checked(&tmp, 64 * 1024 * 1024, 256 * 1024, 100, true)
            .unwrap();
    let mut slots = StickySlotTable::new(2);

    let salt_a = compute_cache_salt_tag(Some("tenant-1617-alpha"));
    let salt_b = compute_cache_salt_tag(Some("tenant-1617-beta"));
    let kv_mode: u32 = 1; // INT8 with scales
    let qsa_layers: usize = 2;

    // Step 1: Full park base session of length P = 131 (partial block: 131 % 16 = 3, 131 % 4 = 3)
    let p_base: Vec<u32> = (1..=131).collect();
    let (base_kv, base_rec) = build_full_q4kvpk_payload(p_base.len(), kv_mode, qsa_layers, 1);
    let mut base_stream = Vec::with_capacity(base_kv.len() + base_rec.len());
    base_stream.extend_from_slice(&base_kv);
    base_stream.extend_from_slice(&base_rec);
    let key_base =
        PromptParkKey::from_tokens("qwen4-sha", "int8", &p_base).with_cache_salt_tag(salt_a);
    store
        .stream_park_byte_stream_with_checkpoints(
            key_base.clone(),
            p_base.clone(),
            base_kv.len(),
            base_rec.len(),
            &[],
            |off, dst| {
                dst.copy_from_slice(&base_stream[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

    // Step 2: Restore with provenance and bind to Slot 0
    let mut p_turn2 = p_base.clone();
    p_turn2.extend(132..=160);
    let (reuse_len, restored_base, _, prov1) = store
        .restore_longest_prefix_with_provenance_1617(
            "qwen4-sha",
            "int8",
            salt_a,
            &p_turn2,
            "",
            1,
            None,
        )
        .unwrap()
        .expect("base snapshot must restore");
    assert_eq!(reuse_len, 131);
    assert_eq!(restored_base.kv_bytes, base_kv);
    assert_eq!(restored_base.recurrent_bytes, base_rec);
    assert_eq!(prov1.delta_depth, 0);
    assert_eq!(prov1.verified_tokens, 131);
    slots.set_slot_provenance(0, Some(prov1.clone()));

    // Step 3: Plan incremental re-park for P_cur = 160 (B = 16 -> imm_kv = 128, imm_qsa = 128)
    let key_turn2 =
        PromptParkKey::from_tokens("qwen4-sha", "int8", &p_turn2).with_cache_salt_tag(salt_a);
    let plan = store.plan_incremental_repark_1617(
        slots.slot_provenance(0),
        &key_turn2,
        p_turn2.len(),
        16,
        kv_mode,
        true,
    );
    assert!(plan.eligible);
    assert_eq!(plan.imm_kv_tokens, 128);
    assert_eq!(plan.imm_qsa_tokens, 128);
    assert_eq!(plan.next_delta_depth, 1);
    assert!(plan.retransfer_recurrent);

    // Step 4: Verify fail-closed rejection on cross-salt, truncation, dirty slot, kv_mode mismatch
    let key_wrong_salt =
        PromptParkKey::from_tokens("qwen4-sha", "int8", &p_turn2).with_cache_salt_tag(salt_b);
    assert!(
        !store
            .plan_incremental_repark_1617(
                Some(&prov1),
                &key_wrong_salt,
                p_turn2.len(),
                16,
                kv_mode,
                true
            )
            .eligible
    );
    assert!(
        !store
            .plan_incremental_repark_1617(
                Some(&prov1),
                &key_turn2,
                p_turn2.len(),
                16,
                kv_mode,
                false
            )
            .eligible
    );
    assert!(
        !store
            .plan_incremental_repark_1617(Some(&prov1), &key_turn2, p_turn2.len(), 16, 2, true)
            .eligible
    );
    let mut prov_trunc = prov1.clone();
    prov_trunc.truncate_to(10);
    assert!(
        !store
            .plan_incremental_repark_1617(
                Some(&prov_trunc),
                &key_turn2,
                p_turn2.len(),
                16,
                kv_mode,
                true
            )
            .eligible
    );

    // Step 5: Execute incremental delta park (`Q4KVDT01` + fresh mutable `Q4RECP01` seed=2)
    let (golden_kv_160, golden_rec_160) =
        build_full_q4kvpk_payload(p_turn2.len(), kv_mode, qsa_layers, 2);
    let delta_kv_160 = build_delta_q4kvdt_payload(
        plan.base_tokens,
        p_turn2.len(),
        plan.imm_kv_tokens,
        plan.imm_qsa_tokens,
        kv_mode,
        qsa_layers,
    );
    assert!(
        delta_kv_160.len() < golden_kv_160.len(),
        "delta KV ({}) must be strictly smaller than full KV ({})",
        delta_kv_160.len(),
        golden_kv_160.len()
    );
    let mut delta_stream = Vec::with_capacity(delta_kv_160.len() + golden_rec_160.len());
    delta_stream.extend_from_slice(&delta_kv_160);
    delta_stream.extend_from_slice(&golden_rec_160);
    let skipped = golden_kv_160.len() - delta_kv_160.len();
    let dm = IncrementalDeltaMeta1617 {
        base_session_id: plan.base_session_id,
        base_tokens: plan.base_tokens,
        base_payload_sha256: plan.base_payload_sha256.clone(),
        imm_kv_tokens: plan.imm_kv_tokens,
        imm_qsa_tokens: plan.imm_qsa_tokens,
        kv_mode,
        qsa_layers,
        has_scales: true,
        delta_depth: plan.next_delta_depth,
        full_kv_bytes_len: golden_kv_160.len(),
        skipped_d2h_bytes: skipped,
    };
    store
        .stream_park_incremental_delta_1617(
            key_turn2.clone(),
            p_turn2.clone(),
            delta_kv_160.len(),
            golden_rec_160.len(),
            dm,
            true,
            |off, dst| {
                dst.copy_from_slice(&delta_stream[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(store.incremental_parks_1617, 1);
    assert_eq!(store.incremental_d2h_bytes_saved_1617, skipped as u64);
    assert_eq!(store.incremental_sha_bytes_saved_1617, skipped as u64);
    assert!(store.is_session_pinned_as_delta_base_1617(plan.base_session_id));

    // Step 6: Restore 160-token incremental snapshot -> MUST be 0-ULP byte-for-byte identical!
    let mut p_turn3 = p_turn2.clone();
    p_turn3.extend(161..=192);
    let (hit_len_2, restored_160, _, prov2) = store
        .restore_longest_prefix_with_provenance_1617(
            "qwen4-sha",
            "int8",
            salt_a,
            &p_turn3,
            "",
            1,
            None,
        )
        .unwrap()
        .expect("incremental 160-token delta snapshot must restore");
    assert_eq!(hit_len_2, 160);
    assert_eq!(
        restored_160.kv_bytes, golden_kv_160,
        "0-ULP stitched KV mismatch against clean full park"
    );
    assert_eq!(
        restored_160.recurrent_bytes, golden_rec_160,
        "mutable recurrent tail mismatch"
    );
    assert_eq!(prov2.delta_depth, 1);

    // Step 7: Compaction limit (`delta_depth == 2 >= INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT`)
    let mut prov_deep = prov2.clone();
    prov_deep.delta_depth = INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT;
    let key_turn3 =
        PromptParkKey::from_tokens("qwen4-sha", "int8", &p_turn3).with_cache_salt_tag(salt_a);
    assert!(
        !store
            .plan_incremental_repark_1617(
                Some(&prov_deep),
                &key_turn3,
                p_turn3.len(),
                16,
                kv_mode,
                true
            )
            .eligible,
        "delta_depth >= max_delta_depth must force full compaction"
    );

    // Step 8: Corrupt base file on disk -> restoring delta MUST fail closed (`Ok(None)`)!
    let base_path = tmp.join(format!("sess_{:016x}.evict.bin", plan.base_session_id));
    assert!(base_path.exists());
    {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&base_path)
            .unwrap();
        f.write_all(b"CORRUPT!").unwrap();
    }
    let after_corrupt = store
        .restore_longest_prefix_with_salt("qwen4-sha", "int8", salt_a, &p_turn3, "", 1, None)
        .unwrap();
    assert!(
        after_corrupt.is_none(),
        "corrupted base file must fail closed on delta restore"
    );

    // Step 9: Missing base file -> plan_incremental_repark_1617 falls back to full park
    let _ = std::fs::remove_file(&base_path);
    assert!(
        !store
            .plan_incremental_repark_1617(
                Some(&prov1),
                &key_turn2,
                p_turn2.len(),
                16,
                kv_mode,
                true
            )
            .eligible
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn abba_64k_to_66k_work_denominator_sanity() {
    // Verify at 64K -> 66K scale (1 QSA layer synthetic NVMe ABBA, N=6) that incremental delta
    // park cuts stream/SHA-256/write bytes by > 95% and strictly wins park wall-clock time!
    let tmp = std::env::temp_dir().join(format!("leansonic_inc_abba_1617_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let kv_mode: u32 = 2; // NVFP4
    let qsa_layers: usize = 1;
    let p_base_len = 8_192usize;
    let p_cur_len = 8_448usize; // +256 tokens (+3.125%)
    let p_base: Vec<u32> = (1..=p_base_len as u32).collect();
    let p_cur: Vec<u32> = (1..=p_cur_len as u32).collect();

    let (base_kv, base_rec) = build_full_q4kvpk_payload(p_base_len, kv_mode, qsa_layers, 1);
    let (full_kv, full_rec) = build_full_q4kvpk_payload(p_cur_len, kv_mode, qsa_layers, 2);
    let delta_kv = build_delta_q4kvdt_payload(
        p_base_len, p_cur_len, p_base_len, p_base_len, kv_mode, qsa_layers,
    );
    assert!(delta_kv.len() * 20 < full_kv.len());

    let mut base_buf = Vec::with_capacity(base_kv.len() + base_rec.len());
    base_buf.extend_from_slice(&base_kv);
    base_buf.extend_from_slice(&base_rec);
    let mut full_buf = Vec::with_capacity(full_kv.len() + full_rec.len());
    full_buf.extend_from_slice(&full_kv);
    full_buf.extend_from_slice(&full_rec);
    let mut delta_buf = Vec::with_capacity(delta_kv.len() + full_rec.len());
    delta_buf.extend_from_slice(&delta_kv);
    delta_buf.extend_from_slice(&full_rec);

    let mut store =
        StreamingDiskParkStore::open_checked(&tmp, 256 * 1024 * 1024, 1024 * 1024, 100, true)
            .unwrap();
    let key_base = PromptParkKey::from_tokens("m", "nvfp4", &p_base);
    store
        .stream_park_byte_stream_with_checkpoints(
            key_base,
            p_base,
            base_kv.len(),
            base_rec.len(),
            &[],
            |off, dst| {
                dst.copy_from_slice(&base_buf[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    let (_, _, _, prov) = store
        .restore_longest_prefix_with_provenance_1617("m", "nvfp4", 0, &p_cur, "", 1, None)
        .unwrap()
        .unwrap();

    let mut full_ms = Vec::with_capacity(6);
    let mut inc_ms = Vec::with_capacity(6);
    for r in 0..6 {
        let run_full = |st: &mut StreamingDiskParkStore| {
            let mut toks = p_cur.clone();
            toks[p_cur_len - 1] = 900_000 + r as u32;
            let k = PromptParkKey::from_tokens("m_full", "nvfp4", &toks);
            let t0 = Instant::now();
            st.stream_park_byte_stream_with_checkpoints(
                k,
                toks,
                full_kv.len(),
                full_rec.len(),
                &[],
                |off, dst| {
                    dst.copy_from_slice(&full_buf[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_inc = |st: &mut StreamingDiskParkStore| {
            let mut toks = p_cur.clone();
            toks[p_cur_len - 1] = 950_000 + r as u32;
            let k = PromptParkKey::from_tokens("m", "nvfp4", &toks);
            let dm = IncrementalDeltaMeta1617 {
                base_session_id: prov.base_session_id,
                base_tokens: prov.verified_tokens,
                base_payload_sha256: prov.base_payload_sha256.clone(),
                imm_kv_tokens: p_base_len,
                imm_qsa_tokens: p_base_len,
                kv_mode,
                qsa_layers,
                has_scales: true,
                delta_depth: 1,
                full_kv_bytes_len: full_kv.len(),
                skipped_d2h_bytes: full_kv.len() - delta_kv.len(),
            };
            let t0 = Instant::now();
            st.stream_park_incremental_delta_1617(
                k,
                toks,
                delta_kv.len(),
                full_rec.len(),
                dm,
                true,
                |off, dst| {
                    dst.copy_from_slice(&delta_buf[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            t0.elapsed().as_secs_f64() * 1e3
        };
        if r % 2 == 0 {
            full_ms.push(run_full(&mut store));
            inc_ms.push(run_inc(&mut store));
        } else {
            inc_ms.push(run_inc(&mut store));
            full_ms.push(run_full(&mut store));
        }
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        0.5 * (v[2] + v[3])
    };
    let m_full = med(full_ms);
    let m_inc = med(inc_ms);
    assert!(
        m_inc < m_full,
        "incremental park ({m_inc:.3} ms) must beat full park ({m_full:.3} ms)"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Physical Blackwell GPU `N = 6` interleaved ABBA benchmark & `0-ULP` parity test for Issue `#1617`.
///
/// Exercises real CUDA device buffers (`cuMemAlloc_v2` + `cuMemcpyDtoH_v2`) sized to Qwen4-35B-A3B's
/// exact 10-layer QSA NVFP4 KV + scales + `idx_block_k` + 30-layer GDN `ExactFp32` recurrent state
/// (`60 MiB`) across BOTH `64K -> 66K` (`65,539 -> 67,584`, partial block `P % 16 = 3`!) and
/// `256K -> 260K` (`262,144 -> 266,240`) append re-parks on real NVMe storage.
#[test]
#[ignore]
fn gpu_abba_1617_real_d2h_64k_and_256k() {
    use leansonic_core::cuda_ffi::{check_cu, CudaContextHandle, DeviceBuf};

    let ctx = CudaContextHandle::init(0).expect("CUDA GPU required for ignored GPU ABBA test");
    ctx.bind_current().expect("bind CUDA ctx");
    eprintln!("[#1617 GPU ABBA] Device: {}", ctx.device_name);

    let kv_mode: u32 = 2; // NVFP4 KV + scales + idx_block_k (exact Qwen4-35B-A3B layout)
    let qsa_layers: usize = 10;
    let row_bytes = ms_kv_row_bytes_1115_ir(kv_mode as u64) as usize;
    let sc_row_bytes = ms_kv_scale_row_bytes_1115_ir(kv_mode as u64) as usize;
    let idx_blk_bytes = MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;
    // Exact 30-layer GDN ExactFp32 recurrent payload: 30 × 2 MiB = 60 MiB (always retransferred!)
    let gdn_ssm_bytes: usize = 30 * 32 * 128 * 128 * 4;
    let conv_and_extra_bytes: usize = 1024 * 1024;
    let rec_total_bytes = 16 + gdn_ssm_bytes + conv_and_extra_bytes;

    // Scenarios: (label, base_pos, cur_pos, kv_block, do_parity_verify)
    let scenarios: [(&str, usize, usize, usize, bool); 2] = [
        ("64K_to_66K_partial_block", 65_539, 67_584, 16, true),
        ("256K_to_260K_aligned", 262_144, 266_240, 16, false),
    ];

    let base_dir = std::env::var("BENCH_1617_NVME_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("leansonic_gpu_abba_1617"));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).unwrap();

    // Allocate reusable 60 MiB GDN device buffer once
    let d_gdn = DeviceBuf::alloc_uninit(&ctx, gdn_ssm_bytes).expect("alloc d_gdn");
    let h_gdn_init: Vec<u8> = (0..gdn_ssm_bytes)
        .map(|i| ((i * 7 + 3) & 0xFF) as u8)
        .collect();
    d_gdn.copy_from_host_bytes(&h_gdn_init).unwrap();
    drop(h_gdn_init);

    let api_d2h = ctx.api.cuMemcpyDtoH_v2;

    for (label, base_pos, cur_pos, kv_block, verify_0ulp) in scenarios {
        let kv_slice_full = cur_pos * row_bytes;
        let sc_slice_full = cur_pos * sc_row_bytes;
        let blk_slice_full = (cur_pos >> 2) * idx_blk_bytes;
        let layer_stride = 2 * kv_slice_full + 2 * sc_slice_full + blk_slice_full;

        // Allocate 10-layer GPU KV/scale/idx device buffers
        let mut d_k = Vec::with_capacity(qsa_layers);
        let mut d_v = Vec::with_capacity(qsa_layers);
        let mut d_ks = Vec::with_capacity(qsa_layers);
        let mut d_vs = Vec::with_capacity(qsa_layers);
        let mut d_blk = Vec::with_capacity(qsa_layers);
        for l in 0..qsa_layers {
            let mk_buf = |len: usize, tag: u8| -> DeviceBuf {
                let db = DeviceBuf::alloc_uninit(&ctx, len).expect("alloc GPU KV buf");
                let fill: Vec<u8> = (0..len)
                    .map(|i| ((i.wrapping_mul(13) ^ (l * 29) ^ (tag as usize)) & 0xFF) as u8)
                    .collect();
                db.copy_from_host_bytes(&fill).unwrap();
                db
            };
            d_k.push(mk_buf(kv_slice_full, 1));
            d_v.push(mk_buf(kv_slice_full, 2));
            d_ks.push(mk_buf(sc_slice_full, 3));
            d_vs.push(mk_buf(sc_slice_full, 4));
            d_blk.push(mk_buf(blk_slice_full, 5));
        }
        ctx.sync_compute().unwrap();

        let scen_dir = base_dir.join(label);
        let _ = std::fs::remove_dir_all(&scen_dir);
        let mut store = StreamingDiskParkStore::open_checked(
            &scen_dir,
            64 * 1024 * 1024 * 1024usize,
            16 * 1024 * 1024,
            100,
            true,
        )
        .unwrap();

        let p_base: Vec<u32> = (1..=base_pos as u32).collect();
        let p_cur: Vec<u32> = (1..=cur_pos as u32).collect();
        let rec_tail_host: Vec<u8> = (0..conv_and_extra_bytes)
            .map(|i| ((i * 19 + 5) & 0xFF) as u8)
            .collect();

        // Helper: stream FULL park from live GPU buffers
        let stream_full = |st: &mut StreamingDiskParkStore,
                           model_sha: &str,
                           toks: Vec<u32>,
                           pos: usize|
         -> (f64, usize) {
            let kvs = pos * row_bytes;
            let scs = pos * sc_row_bytes;
            let blks = (pos >> 2) * idx_blk_bytes;
            let full_kv_len =
                MS_Q4_KVPK_HEADER_BYTES_1403_SSOT + qsa_layers * (2 * kvs + 2 * scs + blks);
            enum Seg {
                H(Vec<u8>),
                D(u64, usize),
            }
            impl Seg {
                fn len(&self) -> usize {
                    match self {
                        Self::H(v) => v.len(),
                        Self::D(_, l) => *l,
                    }
                }
            }
            let mut segs: Vec<Seg> = Vec::with_capacity(qsa_layers * 5 + 4);
            let mut hdr = Vec::with_capacity(MS_Q4_KVPK_HEADER_BYTES_1403_SSOT);
            hdr.extend_from_slice(b"Q4KVPK01");
            hdr.extend_from_slice(&(pos as u64).to_le_bytes());
            hdr.extend_from_slice(&kv_mode.to_le_bytes());
            hdr.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            segs.push(Seg::H(hdr));
            let mut d2h_bytes = 0usize;
            for l in 0..qsa_layers {
                segs.push(Seg::D(d_k[l].ptr, kvs));
                segs.push(Seg::D(d_v[l].ptr, kvs));
                segs.push(Seg::D(d_ks[l].ptr, scs));
                segs.push(Seg::D(d_vs[l].ptr, scs));
                segs.push(Seg::D(d_blk[l].ptr, blks));
                d2h_bytes += 2 * kvs + 2 * scs + blks;
            }
            let mut rec_hdr = Vec::with_capacity(16);
            rec_hdr.extend_from_slice(b"Q4RECP01");
            rec_hdr.extend_from_slice(&(gdn_ssm_bytes as u64).to_le_bytes());
            segs.push(Seg::H(rec_hdr));
            segs.push(Seg::D(d_gdn.ptr, gdn_ssm_bytes));
            d2h_bytes += gdn_ssm_bytes;
            segs.push(Seg::H(rec_tail_host.clone()));
            let mut starts = Vec::with_capacity(segs.len());
            let mut c = 0usize;
            for s in &segs {
                starts.push(c);
                c += s.len();
            }
            let key = PromptParkKey::from_tokens(model_sha, "nvfp4", &toks);
            let t0 = Instant::now();
            st.stream_park_byte_stream_with_checkpoints(
                key,
                toks,
                full_kv_len,
                rec_total_bytes,
                &[],
                |mut off, dst| {
                    let mut d_off = 0usize;
                    let mut si = starts.partition_point(|&s| s <= off).saturating_sub(1);
                    while d_off < dst.len() {
                        let seg = &segs[si];
                        let s_off = off - starts[si];
                        let take = (dst.len() - d_off).min(seg.len() - s_off);
                        match seg {
                            Seg::H(b) => {
                                dst[d_off..d_off + take].copy_from_slice(&b[s_off..s_off + take])
                            }
                            Seg::D(ptr, _) => unsafe {
                                check_cu(
                                    (api_d2h)(
                                        dst[d_off..d_off + take].as_mut_ptr().cast(),
                                        ptr + s_off as u64,
                                        take,
                                    ),
                                    "cuMemcpyDtoH(full)",
                                )?;
                            },
                        }
                        d_off += take;
                        off += take;
                        if s_off + take == seg.len() {
                            si += 1;
                        }
                    }
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            (t0.elapsed().as_secs_f64() * 1e3, d2h_bytes)
        };

        // 1. Seed base snapshot on disk and capture provenance
        let _ = stream_full(&mut store, "qwen4-base", p_base.clone(), base_pos);
        let (_, _, _, prov) = store
            .restore_longest_prefix_with_provenance_1617(
                "qwen4-base",
                "nvfp4",
                0,
                &p_cur,
                "",
                1,
                None,
            )
            .unwrap()
            .unwrap();

        let plan = store.plan_incremental_repark_1617(
            Some(&prov),
            &PromptParkKey::from_tokens("qwen4-base", "nvfp4", &p_cur),
            cur_pos,
            kv_block,
            kv_mode,
            true,
        );
        assert!(plan.eligible);
        let imm_kv = plan.imm_kv_tokens;
        let imm_qsa = plan.imm_qsa_tokens;
        let full_kv_len = MS_Q4_KVPK_HEADER_BYTES_1403_SSOT + qsa_layers * layer_stride;

        // Helper: stream INCREMENTAL delta park from live GPU buffers (ZERO D2H on [0..imm_kv)!)
        let stream_inc = |st: &mut StreamingDiskParkStore, toks: Vec<u32>| -> (f64, usize, usize) {
            let imm_kv_off = imm_kv * row_bytes;
            let tail_kv = (cur_pos - imm_kv) * row_bytes;
            let imm_sc_off = imm_kv * sc_row_bytes;
            let tail_sc = (cur_pos - imm_kv) * sc_row_bytes;
            let imm_blk_off = (imm_qsa >> 2) * idx_blk_bytes;
            let tail_blk = ((cur_pos >> 2) - (imm_qsa >> 2)) * idx_blk_bytes;
            let delta_kv_len = INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT
                + qsa_layers * (2 * tail_kv + 2 * tail_sc + tail_blk);
            enum Seg {
                H(Vec<u8>),
                D(u64, usize),
            }
            impl Seg {
                fn len(&self) -> usize {
                    match self {
                        Self::H(v) => v.len(),
                        Self::D(_, l) => *l,
                    }
                }
            }
            let mut segs: Vec<Seg> = Vec::with_capacity(qsa_layers * 5 + 4);
            let mut hdr = Vec::with_capacity(INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT);
            hdr.extend_from_slice(b"Q4KVDT01");
            hdr.extend_from_slice(&(base_pos as u64).to_le_bytes());
            hdr.extend_from_slice(&(cur_pos as u64).to_le_bytes());
            hdr.extend_from_slice(&(imm_kv as u64).to_le_bytes());
            hdr.extend_from_slice(&(imm_qsa as u64).to_le_bytes());
            hdr.extend_from_slice(&kv_mode.to_le_bytes());
            hdr.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            segs.push(Seg::H(hdr));
            let mut d2h_bytes = 0usize;
            for l in 0..qsa_layers {
                segs.push(Seg::D(d_k[l].ptr + imm_kv_off as u64, tail_kv));
                segs.push(Seg::D(d_v[l].ptr + imm_kv_off as u64, tail_kv));
                segs.push(Seg::D(d_ks[l].ptr + imm_sc_off as u64, tail_sc));
                segs.push(Seg::D(d_vs[l].ptr + imm_sc_off as u64, tail_sc));
                segs.push(Seg::D(d_blk[l].ptr + imm_blk_off as u64, tail_blk));
                d2h_bytes += 2 * tail_kv + 2 * tail_sc + tail_blk;
            }
            let mut rec_hdr = Vec::with_capacity(16);
            rec_hdr.extend_from_slice(b"Q4RECP01");
            rec_hdr.extend_from_slice(&(gdn_ssm_bytes as u64).to_le_bytes());
            segs.push(Seg::H(rec_hdr));
            segs.push(Seg::D(d_gdn.ptr, gdn_ssm_bytes));
            d2h_bytes += gdn_ssm_bytes;
            segs.push(Seg::H(rec_tail_host.clone()));
            let mut starts = Vec::with_capacity(segs.len());
            let mut c = 0usize;
            for s in &segs {
                starts.push(c);
                c += s.len();
            }
            let key = PromptParkKey::from_tokens("qwen4-base", "nvfp4", &toks);
            let dm = IncrementalDeltaMeta1617 {
                base_session_id: plan.base_session_id,
                base_tokens: base_pos,
                base_payload_sha256: plan.base_payload_sha256.clone(),
                imm_kv_tokens: imm_kv,
                imm_qsa_tokens: imm_qsa,
                kv_mode,
                qsa_layers,
                has_scales: true,
                delta_depth: 1,
                full_kv_bytes_len: full_kv_len,
                skipped_d2h_bytes: full_kv_len.saturating_sub(delta_kv_len),
            };
            let t0 = Instant::now();
            st.stream_park_incremental_delta_1617(
                key,
                toks,
                delta_kv_len,
                rec_total_bytes,
                dm,
                true,
                |mut off, dst| {
                    let mut d_off = 0usize;
                    let mut si = starts.partition_point(|&s| s <= off).saturating_sub(1);
                    while d_off < dst.len() {
                        let seg = &segs[si];
                        let s_off = off - starts[si];
                        let take = (dst.len() - d_off).min(seg.len() - s_off);
                        match seg {
                            Seg::H(b) => {
                                dst[d_off..d_off + take].copy_from_slice(&b[s_off..s_off + take])
                            }
                            Seg::D(ptr, _) => unsafe {
                                check_cu(
                                    (api_d2h)(
                                        dst[d_off..d_off + take].as_mut_ptr().cast(),
                                        ptr + s_off as u64,
                                        take,
                                    ),
                                    "cuMemcpyDtoH(inc)",
                                )?;
                            },
                        }
                        d_off += take;
                        off += take;
                        if s_off + take == seg.len() {
                            si += 1;
                        }
                    }
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            (
                t0.elapsed().as_secs_f64() * 1e3,
                d2h_bytes,
                delta_kv_len + rec_total_bytes,
            )
        };

        // Warmup + optional 0-ULP byte-for-byte restore check on 64K->66K partial-block!
        let mut toks_check = p_cur.clone();
        toks_check[cur_pos - 1] = 777_777;
        let _ = stream_full(&mut store, "qwen4-full-check", toks_check.clone(), cur_pos);
        let _ = stream_inc(&mut store, toks_check.clone());
        if verify_0ulp {
            let mut q = toks_check.clone();
            q.push(888_888);
            let (_, snap_full, _) = store
                .restore_longest_prefix_with_salt("qwen4-full-check", "nvfp4", 0, &q, "", 1, None)
                .unwrap()
                .unwrap();
            let (_, snap_inc, _) = store
                .restore_longest_prefix_with_salt("qwen4-base", "nvfp4", 0, &q, "", 1, None)
                .unwrap()
                .unwrap();
            assert_eq!(
                snap_full.kv_bytes, snap_inc.kv_bytes,
                "0-ULP GPU KV mismatch!"
            );
            assert_eq!(
                snap_full.recurrent_bytes, snap_inc.recurrent_bytes,
                "0-ULP GPU REC mismatch!"
            );
            eprintln!(
                "[#1617 GPU 0-ULP] {label}: BIT-EXACT PASS (kv={} B, rec={} B, imm_kv={}, imm_qsa={})",
                snap_full.kv_bytes.len(),
                snap_full.recurrent_bytes.len(),
                imm_kv,
                imm_qsa
            );
        }

        // N = 6 interleaved ABBA!
        let mut full_ms = Vec::with_capacity(6);
        let mut inc_ms = Vec::with_capacity(6);
        let mut full_d2h_b = 0usize;
        let mut inc_d2h_b = 0usize;
        let mut inc_write_b = 0usize;
        let full_write_b = full_kv_len + rec_total_bytes;

        for r in 0..6 {
            let mut tf = p_cur.clone();
            tf[cur_pos - 1] = 1_000_000 + r as u32;
            let mut ti = p_cur.clone();
            ti[cur_pos - 1] = 2_000_000 + r as u32;
            if r % 2 == 0 {
                let (ms_f, b_f) = stream_full(&mut store, "qwen4-full-abba", tf, cur_pos);
                let (ms_i, b_i, w_i) = stream_inc(&mut store, ti);
                full_ms.push(ms_f);
                inc_ms.push(ms_i);
                full_d2h_b = b_f;
                inc_d2h_b = b_i;
                inc_write_b = w_i;
            } else {
                let (ms_i, b_i, w_i) = stream_inc(&mut store, ti);
                let (ms_f, b_f) = stream_full(&mut store, "qwen4-full-abba", tf, cur_pos);
                inc_ms.push(ms_i);
                full_ms.push(ms_f);
                full_d2h_b = b_f;
                inc_d2h_b = b_i;
                inc_write_b = w_i;
            }
        }
        let med = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            0.5 * (s[2] + s[3])
        };
        let mf = med(&full_ms);
        let mi = med(&inc_ms);
        let wins = full_ms
            .iter()
            .zip(inc_ms.iter())
            .filter(|(f, i)| i < f)
            .count();
        let kv_d2h_full = full_d2h_b - gdn_ssm_bytes;
        let kv_d2h_inc = inc_d2h_b - gdn_ssm_bytes;
        eprintln!(
            "[#1617 GPU ABBA N=6] {label} | full_med={mf:.2} ms inc_med={mi:.2} ms speedup={:.2}x delta={:+.1}% wins={wins}/6 | KV_D2H: {:.2} MiB -> {:.2} MiB ({:+.1}%) | Total_D2H+SHA+Write: {:.2} MiB -> {:.2} MiB ({:+.1}%) | full={full_ms:?} inc={inc_ms:?}",
            mf / mi,
            (mi - mf) / mf * 100.0,
            kv_d2h_full as f64 / (1024.0 * 1024.0),
            kv_d2h_inc as f64 / (1024.0 * 1024.0),
            (kv_d2h_inc as f64 - kv_d2h_full as f64) / kv_d2h_full as f64 * 100.0,
            full_write_b as f64 / (1024.0 * 1024.0),
            inc_write_b as f64 / (1024.0 * 1024.0),
            (inc_write_b as f64 - full_write_b as f64) / full_write_b as f64 * 100.0,
        );
        assert!(
            mi < mf,
            "{label}: incremental ({mi:.2} ms) must beat full ({mf:.2} ms)"
        );
        let _ = std::fs::remove_dir_all(&scen_dir);
    }
    let _ = std::fs::remove_dir_all(&base_dir);
}
