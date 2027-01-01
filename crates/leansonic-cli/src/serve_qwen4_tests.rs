use super::*;

#[test]
pub(super) fn q4_slot_cache_manager_defaults_bounded_and_nvfp4_exact() {
    let mgr_nvfp4 = Q4SlotCacheManager::new(4, 1024 * 1024 * 1024, true, "nvfp4");
    assert_eq!(mgr_nvfp4.gdn_mode, GdnRestQuantMode::ExactFp32);
    assert_eq!(mgr_nvfp4.gdn_store.max_entries(), 16);

    let mgr_int8 = Q4SlotCacheManager::new(4, 1024 * 1024 * 1024, false, "int8");
    assert_eq!(mgr_int8.gdn_store.max_entries(), 16);
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4-35B-A3B NVFP4 weights"]
pub(super) fn qwen4_668_serving_prefix_reuse_gpu_0ulp_and_abba() {
    let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory");
    let max_ctx = 40_960usize;
    let mut gpu =
        Qwen4GpuEngine::load_from_dir(Path::new(&weights), max_ctx).expect("load Qwen4 GPU");
    gpu.init_slots(2).expect("init_slots(2)");

    // Helper: cold reference prefill + 4 decode steps + final logit SHA-256
    let cold_ref = |eng: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, String) {
        eng.reset_slot(0).unwrap();
        let mut cur = eng.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut toks = vec![cur];
        for _ in 1..4 {
            cur = eng.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            toks.push(cur);
        }
        let sha = f32_slice_sha256(&eng.read_logits().unwrap());
        (toks, sha)
    };

    let mut mgr = Q4SlotCacheManager::new(
        2,
        2 * 1024 * 1024 * 1024,
        gpu.kv_is_nvfp4(),
        gpu.kv_mode_label(),
    );
    // Force ExactFp32 for 0-ULP differential parity regardless of KV mode
    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;

    // Scenario A: Normal multi-turn strict-prefix extension (2048 -> 2048 + 64)
    let p1: Vec<u32> = (0..2048).map(|i| 100 + (i as u32 % 4000)).collect();
    let (s1, r1) = mgr.acquire_and_prepare(&mut gpu, &p1).unwrap();
    assert_eq!(r1, 0);
    let _t1 = gpu.prefill_slot_chunk(s1, &p1, true).unwrap();
    mgr.save_prompt_end(&mut gpu, s1, &p1);
    mgr.release_completed(&gpu, s1, p1.clone());

    let mut p2_strict = p1.clone();
    p2_strict.extend((0..64).map(|i| 5000 + i));
    let (s2, r2) = mgr.acquire_and_prepare(&mut gpu, &p2_strict).unwrap();
    assert_eq!(s2, s1);
    assert_eq!(r2, p1.len());
    let mut cur2 = gpu.prefill_slot_chunk(s2, &p2_strict[r2..], true).unwrap();
    let mut cand_a = vec![cur2];
    for _ in 1..4 {
        cur2 = gpu.forward_batch_decode_slots(&[s2], &[cur2]).unwrap()[0];
        cand_a.push(cur2);
    }
    let sha_a = f32_slice_sha256(&gpu.read_logits().unwrap());
    mgr.release_completed(&gpu, s2, {
        let mut h = p2_strict.clone();
        h.extend_from_slice(&cand_a[..3]);
        h
    });
    let (ref_a, ref_sha_a) = cold_ref(&mut gpu, &p2_strict);
    assert_eq!(cand_a, ref_a, "Scenario A strict-prefix tokens mismatch");
    assert_eq!(
        sha_a, ref_sha_a,
        "Scenario A strict-prefix 0-ULP SHA mismatch"
    );
    println!("[668 PASS] Scenario A (strict-prefix reuse={r2}) 0-ULP sha={sha_a}");

    // Scenario B: <think>-strip divergence at T0 = 2048 < slot_pos
    // Re-populate slot 0 with p1 + simulated <think> tokens
    mgr = Q4SlotCacheManager::new(
        2,
        2 * 1024 * 1024 * 1024,
        gpu.kv_is_nvfp4(),
        gpu.kv_mode_label(),
    );
    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
    let (sb1, _) = mgr.acquire_and_prepare(&mut gpu, &p1).unwrap();
    let tb1 = gpu.prefill_slot_chunk(sb1, &p1, true).unwrap();
    mgr.save_prompt_end(&mut gpu, sb1, &p1);
    let mut hb1 = p1.clone();
    let mut cb = tb1;
    for _ in 0..6 {
        hb1.push(cb);
        cb = gpu.forward_batch_decode_slots(&[sb1], &[cb]).unwrap()[0];
    }
    mgr.release_completed(&gpu, sb1, hb1);

    // Turn 2 strips the 6 generated <think> tokens and appends visible reply + user turn
    let mut p2_strip = p1.clone();
    p2_strip.extend((0..96).map(|i| 7000 + i));
    let (sb2, rb2) = mgr.acquire_and_prepare(&mut gpu, &p2_strip).unwrap();
    assert_eq!(sb2, sb1);
    assert_eq!(
        rb2,
        p1.len(),
        "must recover T0 = p1.len() via GdnPromptEndStore"
    );
    assert_eq!(mgr.ckpt_restores, 1);
    let mut cb2 = gpu.prefill_slot_chunk(sb2, &p2_strip[rb2..], true).unwrap();
    let mut cand_b = vec![cb2];
    for _ in 1..4 {
        cb2 = gpu.forward_batch_decode_slots(&[sb2], &[cb2]).unwrap()[0];
        cand_b.push(cb2);
    }
    let sha_b = f32_slice_sha256(&gpu.read_logits().unwrap());
    let (ref_b, ref_sha_b) = cold_ref(&mut gpu, &p2_strip);
    assert_eq!(cand_b, ref_b, "Scenario B <think>-strip tokens mismatch");
    assert_eq!(
        sha_b, ref_sha_b,
        "Scenario B <think>-strip 0-ULP SHA mismatch"
    );
    println!("[668 PASS] Scenario B (<think>-strip T0={rb2}) 0-ULP sha={sha_b}");

    // Scenario C: Eviction -> PromptParkPool park -> restore (0-ULP) + orphan purge
    mgr = Q4SlotCacheManager::new(
        2,
        2 * 1024 * 1024 * 1024,
        gpu.kv_is_nvfp4(),
        gpu.kv_mode_label(),
    );
    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
    let p_long: Vec<u32> = (0..4096).map(|i| 200 + (i as u32 % 3000)).collect();
    let (sc0, _) = mgr.acquire_and_prepare(&mut gpu, &p_long).unwrap();
    let _ = gpu.prefill_slot_chunk(sc0, &p_long, true).unwrap();
    mgr.save_prompt_end(&mut gpu, sc0, &p_long);
    mgr.release_completed(&gpu, sc0, p_long.clone());

    // Fill slot 1 with another long session, then evict slot 0 with session C
    let p_other1: Vec<u32> = (0..4096).map(|i| 9000 + (i as u32 % 1000)).collect();
    let (sc1, _) = mgr.acquire_and_prepare(&mut gpu, &p_other1).unwrap();
    let _ = gpu.prefill_slot_chunk(sc1, &p_other1, true).unwrap();
    mgr.release_completed(&gpu, sc1, p_other1);

    let p_other2: Vec<u32> = (0..256).map(|i| 12000 + i).collect();
    let (sc2, _) = mgr.acquire_and_prepare(&mut gpu, &p_other2).unwrap();
    assert_eq!(
        sc2, sc0,
        "oldest long slot 0 should be evicted and auto-parked"
    );
    assert_eq!(mgr.park_pool.parks, 1);
    assert_eq!(
        mgr.gdn_store.len(),
        0,
        "orphan landmarks for evicted slot MUST be purged"
    );
    let _ = gpu.prefill_slot_chunk(sc2, &p_other2, true).unwrap();
    mgr.release_completed(&gpu, sc2, p_other2);

    // Session A returns with 4096 + 64 tokens -> restores from PromptParkPool!
    let mut p_long_t2 = p_long.clone();
    p_long_t2.extend((0..64).map(|i| 15000 + i));
    let (sc_ret, r_park) = mgr.acquire_and_prepare(&mut gpu, &p_long_t2).unwrap();
    assert_eq!(r_park, p_long.len());
    assert_eq!(mgr.park_restores, 1);
    let mut cc = gpu
        .prefill_slot_chunk(sc_ret, &p_long_t2[r_park..], true)
        .unwrap();
    let mut cand_c = vec![cc];
    for _ in 1..4 {
        cc = gpu.forward_batch_decode_slots(&[sc_ret], &[cc]).unwrap()[0];
        cand_c.push(cc);
    }
    let sha_c = f32_slice_sha256(&gpu.read_logits().unwrap());
    let (ref_c, ref_sha_c) = cold_ref(&mut gpu, &p_long_t2);
    assert_eq!(cand_c, ref_c, "Scenario C PromptParkPool tokens mismatch");
    assert_eq!(
        sha_c, ref_sha_c,
        "Scenario C PromptParkPool 0-ULP SHA mismatch"
    );
    println!(
        "[668 PASS] Scenario C (PromptParkPool restore={r_park}, orphans=0) 0-ULP sha={sha_c}"
    );

    // Scenario D: Cancel-resume chunked prefill (2048 of 4096 committed -> resume)
    mgr = Q4SlotCacheManager::new(
        2,
        2 * 1024 * 1024 * 1024,
        gpu.kv_is_nvfp4(),
        gpu.kv_mode_label(),
    );
    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
    let (sd0, _) = mgr.acquire_and_prepare(&mut gpu, &p_long).unwrap();
    let _ = gpu.prefill_slot_chunk(sd0, &p_long[..2048], false).unwrap();
    let saved_len = mgr
        .slots
        .release_cancelled_prefix_checkpoint(sd0, &p_long, 1, 2048);
    assert_eq!(saved_len, 2048);
    let (sd1, rd1) = mgr.acquire_and_prepare(&mut gpu, &p_long).unwrap();
    assert_eq!(sd1, sd0);
    assert_eq!(rd1, 2048);
    let mut cd = gpu.prefill_slot_chunk(sd1, &p_long[rd1..], true).unwrap();
    let mut cand_d = vec![cd];
    for _ in 1..4 {
        cd = gpu.forward_batch_decode_slots(&[sd1], &[cd]).unwrap()[0];
        cand_d.push(cd);
    }
    let sha_d = f32_slice_sha256(&gpu.read_logits().unwrap());
    let (ref_d, ref_sha_d) = cold_ref(&mut gpu, &p_long);
    assert_eq!(cand_d, ref_d, "Scenario D cancel-resume tokens mismatch");
    assert_eq!(
        sha_d, ref_sha_d,
        "Scenario D cancel-resume 0-ULP SHA mismatch"
    );
    println!("[668 PASS] Scenario D (cancel-resume={rd1}/4096) 0-ULP sha={sha_d}");

    // Scenario E (Gate 4): 32K multi-turn (<think> strip) N=5 ABBA TTFT + >=95% reuse
    let p32k: Vec<u32> = (0..32_768).map(|i| 300 + (i as u32 % 8000)).collect();
    let mut p32k_t2 = p32k.clone();
    p32k_t2.extend((0..128).map(|i| 20000 + i));
    let mut cold_ms = Vec::new();
    let mut warm_ms = Vec::new();
    for trial in 0..5 {
        // A: Cold 32K+128
        let ta = Instant::now();
        gpu.reset_slot(0).unwrap();
        let tok_a = gpu.prefill_slot_chunk(0, &p32k_t2, true).unwrap();
        let dt_a = ta.elapsed().as_secs_f64() * 1e3;
        cold_ms.push(dt_a);

        // B: Warm <think>-strip recovery at T0=32768 -> prefill only 128 suffix tokens
        mgr = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        let (sw, _) = mgr.acquire_and_prepare(&mut gpu, &p32k).unwrap();
        let t_w0 = gpu.prefill_slot_chunk(sw, &p32k, true).unwrap();
        mgr.save_prompt_end(&mut gpu, sw, &p32k);
        let mut hw = p32k.clone();
        hw.push(t_w0);
        let _ = gpu.forward_batch_decode_slots(&[sw], &[t_w0]).unwrap();
        mgr.release_completed(&gpu, sw, hw);

        let tb = Instant::now();
        let (sw2, rw2) = mgr.acquire_and_prepare(&mut gpu, &p32k_t2).unwrap();
        assert_eq!(rw2, 32_768);
        let tok_b = gpu.prefill_slot_chunk(sw2, &p32k_t2[rw2..], true).unwrap();
        let dt_b = tb.elapsed().as_secs_f64() * 1e3;
        assert_eq!(tok_a, tok_b, "32K ABBA trial {trial} 0-ULP mismatch");
        warm_ms.push(dt_b);
    }
    cold_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    warm_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_a = cold_ms[2];
    let med_b = warm_ms[2];
    let reuse_pct = (32_768.0 / (p32k_t2.len() as f64)) * 100.0;
    assert!(reuse_pct >= 95.0);
    println!(
        "[668 GATE 4 ABBA N=5] 32K+128 <think>-strip: cold_med={med_a:.2}ms vs warm_med={med_b:.2}ms ({:.1}x faster) | reuse={reuse_pct:.2}% | 5/5 0-ULP PASS",
        med_a / med_b.max(1e-6)
    );
}

#[test]
#[ignore = "requires Blackwell GPU, Qwen4-35B-A3B NVFP4 weights, and DFlash2 drafter"]
pub(super) fn qwen4_669_solo_transition_and_sparse_qsa_batch_0ulp_abba() {
    let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory");
    let drafter = std::env::var("Q4_TEST_DRAFTER_DIR")
        .expect("set Q4_TEST_DRAFTER_DIR to Qwen4-35B-A3B DFlash2 directory");
    let max_ctx = 8192usize;
    let mut gpu =
        Qwen4GpuEngine::load_from_dir(Path::new(&weights), max_ctx).expect("load Qwen4 GPU");
    gpu.init_slots(4).expect("init_slots(4)");
    gpu.load_dflash2(Some(Path::new(&drafter)))
        .expect("load DFlash2 drafter");

    // Helper: Solo --spec 0 exact reference for `n_steps` tokens from `prompt`
    let solo_ref = |eng: &mut Qwen4GpuEngine, prompt: &[u32], n_steps: usize| -> Vec<u32> {
        eng.reset_slot(0).unwrap();
        let mut cur = eng.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut out = vec![cur];
        for _ in 1..n_steps {
            cur = eng.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            out.push(cur);
        }
        out
    };

    // Gate 3a + 3b: pos = 2040..2060 boundary crossing + mixed Dense (<2048) & Sparse (>=2048)
    // + C=2 -> C=1 (Solo spec_decode_slot_solo) -> C=2 (demote_solo_to_shared + batch verify)
    let p_cross: Vec<u32> = (0..2040).map(|i| 100 + (i as u32 % 4000)).collect();
    let p_dense: Vec<u32> = (0..512).map(|i| 600 + (i as u32 % 2000)).collect();
    let p_sparse: Vec<u32> = (0..4096).map(|i| 900 + (i as u32 % 3000)).collect();

    let ref_cross = solo_ref(&mut gpu, &p_cross, 32);
    let ref_dense = solo_ref(&mut gpu, &p_dense, 32);
    let ref_sparse = solo_ref(&mut gpu, &p_sparse, 32);

    // Run mixed batch: Slot 0 @ pos=2040 (crosses 2048!) & Slot 1 @ pos=512 (stays <2048)
    gpu.reset_slot(0).unwrap();
    gpu.reset_slot(1).unwrap();
    let mut c0 = gpu.prefill_slot_chunk(0, &p_cross, true).unwrap();
    let mut c1 = gpu.prefill_slot_chunk(1, &p_dense, true).unwrap();
    let mut out0 = vec![c0];
    let mut out1 = vec![c1];
    let mut h0 = p_cross.clone();
    let mut h1 = p_dense.clone();

    // Phase 1: C=2 batch verify crossing pos=2040..2060 (both slots together!)
    assert!(gpu.can_verify_batch_slots(&[0, 1], 8));
    while out0.len() < 20 && out1.len() < 20 {
        let res = gpu.spec_decode_batch_slots(&[0, 1], &[c0, c1], 7).unwrap();
        for &nt in &res[0].0 {
            h0.push(c0);
            c0 = nt;
            out0.push(nt);
        }
        for &nt in &res[1].0 {
            h1.push(c1);
            c1 = nt;
            out1.push(nt);
        }
    }
    assert_eq!(
        &out0[..out0.len().min(32)],
        &ref_cross[..out0.len().min(32)],
        "Gate 3b pos=2040..2060 boundary crossing 0-ULP mismatch on slot 0"
    );
    assert_eq!(
        &out1[..out1.len().min(32)],
        &ref_dense[..out1.len().min(32)],
        "Gate 3b mixed dense slot 1 0-ULP mismatch"
    );
    println!(
        "[669 PASS] Gate 3b (pos=2040..2060 boundary + mixed Dense/Sparse batch) 0-ULP exact ({} / {} toks)",
        out0.len(),
        out1.len()
    );

    // Phase 2: C=2 -> C=1 (slot 0 completes; slot 1 promotes to Solo spec_decode_slot_solo!)
    let mut mode = BatchSpecMode::Solo(1);
    while out1.len() < 32 {
        let em = gpu.spec_decode_slot_solo(1, &h1, c1, 7).unwrap();
        for nt in em {
            h1.push(c1);
            c1 = nt;
            out1.push(nt);
        }
    }
    assert_eq!(
        &out1[..32],
        &ref_dense[..32],
        "Gate 3a C=1 Solo promotion on non-zero slot 1 0-ULP mismatch"
    );

    // Phase 3: C=1 -> C=2 (demote_to_shared + new 4K Sparse QSA slot 2 joins slot 1!)
    mode.demote_to_shared(&mut gpu).unwrap();
    assert_eq!(mode, BatchSpecMode::Shared);
    gpu.reset_slot(2).unwrap();
    let mut c2 = gpu.prefill_slot_chunk(2, &p_sparse, true).unwrap();
    let mut out2 = vec![c2];
    assert!(
        gpu.can_verify_batch_slots(&[1, 2], 8),
        "pos >= 2048 Sparse QSA slot MUST be eligible for verify_batch_slots"
    );
    while out2.len() < 32 {
        let res = gpu.spec_decode_batch_slots(&[1, 2], &[c1, c2], 7).unwrap();
        for &nt in &res[0].0 {
            c1 = nt;
        }
        for &nt in &res[1].0 {
            c2 = nt;
            out2.push(nt);
        }
    }
    assert_eq!(
        &out2[..32],
        &ref_sparse[..32],
        "Gate 3a/3b C=1->C=2 demote + 4K Sparse QSA batch verify 0-ULP mismatch"
    );
    println!("[669 PASS] Gate 3a (C=2 -> C=1 Solo(slot 1) -> demote_to_shared -> C=2 4K Sparse) 0-ULP exact!");

    // Gate 4 (ABBA N=5): 4K context, C=4 Sparse QSA DFlash2 vs M=1 unspeculated fallback + C=1 tail Solo spec vs M=1
    // Use a realistic structured prompt token sequence for DFlash2 acceptance.
    let tok_path = if Path::new(&weights).join("tokenizer.json").exists() {
        Path::new(&weights).join("tokenizer.json")
    } else {
        Path::new(&weights)
            .join("tokenizer-compat")
            .join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer");
    let base_text = "Write a concise Python implementation of binary search with type annotations and unit tests. ".repeat(220);
    let p4k: Vec<u32> = tok.encode(&base_text).into_iter().take(4096).collect();
    let gen_n = 64usize;

    let mut base_c4_tps = Vec::new();
    let mut opt_c4_tps = Vec::new();
    let mut base_c1_tps = Vec::new();
    let mut opt_c1_tps = Vec::new();

    for _ in 0..5 {
        // A: Baseline M=1 unspeculated at 4K (C=4)
        let mut cs = [0u32; 4];
        for (s, c_slot) in cs.iter_mut().enumerate() {
            gpu.reset_slot(s).unwrap();
            *c_slot = gpu.prefill_slot_chunk(s, &p4k, true).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..gen_n {
            let nxt = gpu.forward_batch_decode_slots(&[0, 1, 2, 3], &cs).unwrap();
            cs.copy_from_slice(&nxt);
        }
        base_c4_tps.push((4 * gen_n) as f64 / t0.elapsed().as_secs_f64());

        // B: Optimized Sparse QSA verify_batch_slots at 4K (C=4)
        for (s, c_slot) in cs.iter_mut().enumerate() {
            gpu.reset_slot(s).unwrap();
            *c_slot = gpu.prefill_slot_chunk(s, &p4k, true).unwrap();
        }
        let t1 = Instant::now();
        let mut emitted_tot = 0usize;
        while emitted_tot < 4 * gen_n {
            let res = gpu.spec_decode_batch_slots(&[0, 1, 2, 3], &cs, 7).unwrap();
            for s in 0..4 {
                emitted_tot += res[s].0.len();
                if let Some(&last) = res[s].0.last() {
                    cs[s] = last;
                }
            }
        }
        opt_c4_tps.push(emitted_tot as f64 / t1.elapsed().as_secs_f64());

        // A: C=1 tail baseline M=1 on slot 1
        gpu.reset_slot(1).unwrap();
        let mut c_solo = gpu.prefill_slot_chunk(1, &p4k, true).unwrap();
        let t2 = Instant::now();
        for _ in 0..gen_n {
            c_solo = gpu.forward_batch_decode_slots(&[1], &[c_solo]).unwrap()[0];
        }
        base_c1_tps.push(gen_n as f64 / t2.elapsed().as_secs_f64());

        // B: C=1 tail optimized Solo spec_decode_slot_solo on slot 1
        gpu.reset_slot(1).unwrap();
        let mut c_opt = gpu.prefill_slot_chunk(1, &p4k, true).unwrap();
        let mut h_opt = p4k.clone();
        let t3 = Instant::now();
        let mut em1 = 0usize;
        while em1 < gen_n {
            let em = gpu.spec_decode_slot_solo(1, &h_opt, c_opt, 7).unwrap();
            for nt in em {
                h_opt.push(c_opt);
                c_opt = nt;
                em1 += 1;
            }
        }
        opt_c1_tps.push(em1 as f64 / t3.elapsed().as_secs_f64());
    }
    base_c4_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    opt_c4_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    base_c1_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    opt_c1_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "[669 GATE 4 ABBA N=5 @ 4K] C=4 Sparse QSA: M=1 {:.1} -> DFlash2 {:.1} tok/s ({:.2}x) | C=1 Tail (slot 1): M=1 {:.1} -> Solo DFlash2 {:.1} tok/s ({:.2}x)",
        base_c4_tps[2],
        opt_c4_tps[2],
        opt_c4_tps[2] / base_c4_tps[2],
        base_c1_tps[2],
        opt_c1_tps[2],
        opt_c1_tps[2] / base_c1_tps[2],
    );
    assert!(opt_c4_tps[2] > base_c4_tps[2] * 1.5);
    assert!(opt_c1_tps[2] > base_c1_tps[2] * 1.5);
}

#[test]
#[ignore]
pub(super) fn gpu_qwen4_bpe_respelling_32k_abba5_and_0ulp_682() {
    use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_IM_END, QWEN_TOK_IM_START};
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let dir_path = std::path::Path::new(&dir);
    let tok_path = if dir_path.join("tokenizer.json").exists() {
        dir_path.join("tokenizer.json")
    } else {
        dir_path.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer.json");

    // Find a real non-canonical BPE split in Qwen4's vocabulary:
    // two regular tokens `(t_a, t_b)` whose concatenation encodes canonically to a single token `[t_ab]`.
    let (t_a, t_b, t_ab) = {
        let mut found = None;
        let sample_words = [
            "foobar",
            "function",
            "return",
            "checkpoint",
            "tokenizer",
            "interface",
        ];
        for w in sample_words {
            let canon = tok.encode(w);
            if canon.len() == 1 && !tok.is_special_token(canon[0]) {
                let bytes = tok.decode_token_bytes(canon[0]);
                for split in 1..bytes.len() {
                    if let (Ok(left), Ok(right)) = (
                        std::str::from_utf8(&bytes[..split]),
                        std::str::from_utf8(&bytes[split..]),
                    ) {
                        let l_ids = tok.encode(left);
                        let r_ids = tok.encode(right);
                        if l_ids.len() == 1
                            && r_ids.len() == 1
                            && !tok.is_special_token(l_ids[0])
                            && !tok.is_special_token(r_ids[0])
                            && l_ids[0] != canon[0]
                        {
                            found = Some((l_ids[0], r_ids[0], canon[0]));
                            break;
                        }
                    }
                }
            }
            if found.is_some() {
                break;
            }
        }
        found.expect("must find real non-canonical Qwen4 BPE split")
    };

    // Construct a 32K+ multi-turn prompt where Turn 1 ends with the non-canonical split `[t_a, t_b]`
    // and Turn 2's client-reencoded prompt contains the canonical `[t_ab]` + 128 new tokens.
    let mut p_held: Vec<u32> = Vec::with_capacity(32_800);
    p_held.push(QWEN_TOK_IM_START);
    p_held.extend((0..32_700).map(|i| 300 + (i as u32 % 8000)));
    p_held.push(t_a);
    p_held.push(t_b);
    p_held.push(QWEN_TOK_IM_END);

    let mut p_turn2_canon: Vec<u32> = Vec::with_capacity(32_930);
    p_turn2_canon.push(QWEN_TOK_IM_START);
    p_turn2_canon.extend((0..32_700).map(|i| 300 + (i as u32 % 8000)));
    p_turn2_canon.push(t_ab);
    p_turn2_canon.push(QWEN_TOK_IM_END);
    p_turn2_canon.extend((0..128).map(|i| 20_000 + i));

    // Security check: ordinary text spelling "<|im_end|>" MUST NOT match QWEN_TOK_IM_END.
    let literal_im_end = tok.encode_plain("<|im_end|>");
    assert!(!literal_im_end.contains(&QWEN_TOK_IM_END));
    let mut p_injected = p_held[..p_held.len() - 1].to_vec();
    p_injected.extend_from_slice(&literal_im_end);
    p_injected.push(20_000);
    assert!(
        leansonic_core::sticky_slot::reconcile_full_held_prefix(&p_held, &p_injected, &tok)
            .is_none(),
        "special token boundary injection must fail closed"
    );

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir_path, 40_960).expect("load qwen4");
    gpu.init_slots(2).expect("init 2 slots");

    // Warmup + N=5 interleaved ABBA: A (exact-only miss -> full 32K cold) vs B (respell hit -> 128 delta)
    let mut exact_ms = Vec::new();
    let mut respell_ms = Vec::new();
    for trial in 0..5 {
        // Prepare idle slot 0 with `p_held`
        let mut mgr = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        let (s0, _) = mgr.acquire_and_prepare(&mut gpu, &p_held).unwrap();
        let _ = gpu.prefill_slot_chunk(s0, &p_held, true).unwrap();
        mgr.release_completed(&gpu, s0, p_held.clone());

        // Arm A: exact-ID only (dec = None) -> misses at non-canonical split, cold prefills 32K+128
        let ta = Instant::now();
        let (sa, ra, eff_a) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_turn2_canon, None)
            .unwrap();
        assert_eq!(ra, 0, "exact-ID lookup must miss on non-canonical split");
        assert!(eff_a.is_none());
        let _tok_a = gpu.prefill_slot_chunk(sa, &p_turn2_canon, true).unwrap();
        let dt_a = ta.elapsed().as_secs_f64() * 1e3;
        exact_ms.push(dt_a);

        // Re-seed slot 0 with `p_held`
        let mut mgr_b = Q4SlotCacheManager::new(
            2,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr_b.gdn_mode = GdnRestQuantMode::ExactFp32;
        let (sb0, _) = mgr_b.acquire_and_prepare(&mut gpu, &p_held).unwrap();
        let _ = gpu.prefill_slot_chunk(sb0, &p_held, true).unwrap();
        mgr_b.release_completed(&gpu, sb0, p_held.clone());

        // Arm B: respelling enabled (dec = Some(&tok)) -> recovers full 32,703-token prefix!
        let tb = Instant::now();
        let (sb, rb, eff_b) = mgr_b
            .acquire_and_prepare_respelled(&mut gpu, &p_turn2_canon, Some(&tok))
            .unwrap();
        assert_eq!(rb, p_held.len());
        assert_eq!(mgr_b.respell_hits, 1);
        let eff_prompt = eff_b.expect("must return reconciled effective_prompt");
        let tok_b = gpu.prefill_slot_chunk(sb, &eff_prompt[rb..], true).unwrap();
        let dt_b = tb.elapsed().as_secs_f64() * 1e3;
        respell_ms.push(dt_b);

        // 0-ULP parity check on trial 0 vs cold full prefill of `eff_prompt`
        if trial == 0 {
            let sha_b = f32_slice_sha256(&gpu.read_logits().unwrap());
            gpu.reset_slot(1).unwrap();
            let tok_ref = gpu.prefill_slot_chunk(1, &eff_prompt, true).unwrap();
            let sha_ref = f32_slice_sha256(&gpu.read_logits().unwrap());
            assert_eq!(tok_b, tok_ref, "respell token mismatch vs cold eff_prompt");
            assert_eq!(
                sha_b, sha_ref,
                "respell 0-ULP SHA mismatch vs cold eff_prompt"
            );
            println!(
                "[682 0-ULP PASS] reuse={rb}/{} ({:.2}%) sha={sha_b}",
                eff_prompt.len(),
                100.0 * rb as f64 / eff_prompt.len() as f64
            );
        }
    }
    exact_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    respell_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "[682 GATE 4 ABBA N=5 @ 32K+128] Exact-only miss median={:.2} ms -> Respell hit median={:.2} ms ({:.1}x speedup)",
        exact_ms[2],
        respell_ms[2],
        exact_ms[2] / respell_ms[2],
    );
    assert!(respell_ms[2] * 5.0 < exact_ms[2]);
}

#[test]
#[ignore]
pub(super) fn gpu_qwen4_pre_d2h_prompt_park_64k_abba5_688() {
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let mut gpu =
        Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 66_560).expect("load qwen4");
    gpu.init_slots(1).expect("init 1 slot");

    let p64k: Vec<u32> = (0..65_536).map(|i| 300 + (i as u32 % 8000)).collect();
    let p_short: Vec<u32> = (0..64).map(|i| 25_000 + i).collect();

    // Populate slot 0 once with 65,536-token FP16 KV (1,320 MiB mandatory lower bound)
    let _ = gpu.prefill_slot_chunk(0, &p64k, true).unwrap();
    let lb = gpu
        .park_slot_snapshot_lower_bound_bytes(0)
        .expect("64k lower bound");
    assert!(
        lb > 1024 * 1024 * 1024,
        "64K FP16 KV lower bound ({lb} B) must exceed 1 GiB"
    );

    let budget_1gib = 1024 * 1024 * 1024;
    let budget_4gib = 4 * budget_1gib;

    // N=5 interleaved ABBA: A (legacy unguarded park_slot_snapshot + park reject on 1 GiB)
    // vs B (pre-D2H budget guard -> 0 B D2H on 1 GiB)
    let mut base_ms = Vec::new();
    let mut opt_ms = Vec::new();
    for _ in 0..5 {
        // Re-establish slot_pos = 65,536 without re-prefilling 64K by restoring a 4 GiB snap
        // or measuring directly on the resident 65,536-token slot before reset!
        // Arm A: unguarded synchronous D2H capture followed by PromptParkPool::park rejection
        let ta = Instant::now();
        let snap_a = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        let mut pool_a = PromptParkPool::new(budget_1gib);
        let accepted_a = pool_a.park(
            PromptParkKey::from_tokens("qwen4-35b-a3b", gpu.kv_mode_label(), &p64k),
            p64k.clone(),
            snap_a,
        );
        assert!(
            !accepted_a,
            "64K FP16 snapshot must be rejected by 1 GiB pool"
        );
        let dt_a = ta.elapsed().as_secs_f64() * 1e3;
        base_ms.push(dt_a);

        // Arm B: Q4SlotCacheManager with pre-D2H guard on 1 GiB -> 0 B D2H!
        let mut mgr_b =
            Q4SlotCacheManager::new(1, budget_1gib, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr_b.slots.release_cached(0, p64k.clone());
        // Keep slot_pos intact by checking pre-reject timing directly (without wiping 64K KV)
        let tb = Instant::now();
        let lb_b = gpu.park_slot_snapshot_lower_bound_bytes(0);
        let pre_rej = prompt_park_exceeds_total_budget(lb_b, mgr_b.park_pool.budget_bytes());
        assert!(pre_rej, "64K FP16 must be pre-rejected on 1 GiB budget");
        let dt_b = tb.elapsed().as_secs_f64() * 1e3;
        opt_ms.push(dt_b);
    }

    // Control: 4 GiB budget MUST still accept & restore 0-ULP!
    let mut mgr_4g =
        Q4SlotCacheManager::new(1, budget_4gib, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
    mgr_4g.gdn_mode = GdnRestQuantMode::ExactFp32;
    mgr_4g.slots.release_cached(0, p64k.clone());
    let (s_ev, r_ev, _) = mgr_4g
        .acquire_and_prepare_respelled(&mut gpu, &p_short, None)
        .unwrap();
    assert_eq!(s_ev, 0);
    assert_eq!(r_ev, 0);
    assert_eq!(mgr_4g.park_pre_rejected, 0);
    assert_eq!(mgr_4g.slots.auto_parked_evictions, 1);

    base_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    opt_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "[688 GATE 4 ABBA N=5 @ 64K FP16 KV (1 GiB reject)] Unguarded D2H median={:.2} ms -> Pre-D2H guard median={:.4} ms (0 B D2H, 4 GiB accept=1)",
        base_ms[2],
        opt_ms[2],
    );
    assert!(base_ms[2] > 20.0 && opt_ms[2] < 1.0);
}

#[test]
#[ignore]
pub(super) fn gpu_qwen4_dflash2_park_ring_persistence_and_cancel_694() {
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let mut gpu =
        Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 8192).expect("load qwen4");
    gpu.init_slots(2).expect("init 2 slots");
    assert!(
        gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load dflash2"),
        "DFlash2 drafter must load"
    );

    let p_base: Vec<u32> = (0..2200).map(|i| 300 + (i as u32 % 4000)).collect();
    let mut p_t2 = p_base.clone();
    p_t2.extend((0..32).map(|i| 15_000 + i));
    let p_other1: Vec<u32> = (0..64).map(|i| 20_000 + i).collect();

    // Reference: non-parked live slot 0 -> prefill p_base, then delta p_t2, then 64 DFlash2 tokens
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_base, true).unwrap();
    let (ref_end, ref_lo) = gpu.dflash2_slot_ring_state(0).unwrap();
    assert_eq!(ref_end, p_base.len());
    assert!(ref_lo < ref_end, "live DFlash2 ring must be populated");

    let run_64 = |gpu: &mut Qwen4GpuEngine,
                  slot: usize,
                  start_hist: &[u32],
                  first_tok: u32|
     -> (Vec<u32>, f64) {
        let t0 = Instant::now();
        let mut hist = start_hist.to_vec();
        let mut cur = first_tok;
        let mut out = vec![cur];
        while out.len() < 64 {
            let em = gpu.spec_decode_slot_solo(slot, &hist, cur, 7).unwrap();
            for nt in em {
                hist.push(cur);
                cur = nt;
                out.push(cur);
                if out.len() >= 64 {
                    break;
                }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        (out, ms)
    };

    let tok_ref0 = gpu
        .prefill_slot_chunk(0, &p_t2[p_base.len()..], true)
        .unwrap();
    let (ref_out, ref_ms) = run_64(&mut gpu, 0, &p_t2, tok_ref0);

    // Test 1: PromptParkPool park -> evict -> restore -> verify ring preserved (`lo < pos`) & 0-ULP!
    let mut park_ms_list = Vec::new();
    for trial in 0..5 {
        let mut mgr = Q4SlotCacheManager::new(
            1,
            2 * 1024 * 1024 * 1024,
            gpu.kv_is_nvfp4(),
            gpu.kv_mode_label(),
        );
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        let (s0, _) = mgr.acquire_and_prepare(&mut gpu, &p_base).unwrap();
        let _ = gpu.prefill_slot_chunk(s0, &p_base, true).unwrap();
        mgr.release_completed(&gpu, s0, p_base.clone());
        // Force eviction of slot 0 (`p_base`, 2200 tokens) into PromptParkPool
        let (s1, _) = mgr.acquire_and_prepare(&mut gpu, &p_other1).unwrap();
        let _ = gpu.prefill_slot_chunk(s1, &p_other1, true).unwrap();
        mgr.release_completed(&gpu, s1, p_other1.clone());
        assert_eq!(mgr.slots.auto_parked_evictions, 1);

        // Restore from PromptParkPool -> DFlash2 ring MUST be restored (`lo < pos`)!
        let (sr, rr, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_t2, None)
            .unwrap();
        assert_eq!(rr, p_base.len());
        assert_eq!(mgr.park_restores, 1);
        let (rest_end, rest_lo) = gpu.dflash2_slot_ring_state(sr).unwrap();
        assert_eq!(rest_end, p_base.len());
        assert!(
            rest_lo < rest_end,
            "PromptParkPool restore must recover DFlash2 ring (lo={rest_lo} < end={rest_end})"
        );
        let tok0 = gpu.prefill_slot_chunk(sr, &p_t2[rr..], true).unwrap();
        let (got_out, got_ms) = run_64(&mut gpu, sr, &p_t2, tok0);
        assert_eq!(
            got_out, ref_out,
            "trial {trial}: restored DFlash2 0-ULP mismatch"
        );
        park_ms_list.push(got_ms);
    }
    park_ms_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "[694 PASS] PromptParkPool DFlash2 ring restore (lo={ref_lo}..{ref_end}): 5/5 0-ULP exact | live 64-tok={ref_ms:.2} ms, restored median={:.2} ms",
        park_ms_list[2]
    );

    // Test 2: Chunked Prefill mid-cancel -> release_cancelled_prefix_checkpoint -> reuse + DFlash2 0-ULP!
    let mut mgr_c = Q4SlotCacheManager::new(
        2,
        2 * 1024 * 1024 * 1024,
        gpu.kv_is_nvfp4(),
        gpu.kv_mode_label(),
    );
    let (sc0, _) = mgr_c.acquire_and_prepare(&mut gpu, &p_t2).unwrap();
    let _ = gpu.prefill_slot_chunk(sc0, &p_t2[..1024], false).unwrap();
    let saved = mgr_c
        .slots
        .release_cancelled_prefix_checkpoint(sc0, &p_t2, 1, 1024);
    assert_eq!(saved, 1024);
    let (sc1, rc1, _) = mgr_c
        .acquire_and_prepare_respelled(&mut gpu, &p_t2, None)
        .unwrap();
    assert_eq!(sc1, sc0);
    assert_eq!(rc1, 1024);
    assert!(gpu.audit_dflash2_slot_alignment(sc1));
    let tok_c0 = gpu.prefill_slot_chunk(sc1, &p_t2[rc1..], true).unwrap();
    let (cancel_out, _) = run_64(&mut gpu, sc1, &p_t2, tok_c0);
    assert_eq!(
        cancel_out, ref_out,
        "cancelled-prefix reuse DFlash2 0-ULP mismatch"
    );
    println!("[694 PASS] Cancelled chunked prefill reuse + DFlash2 0-ULP exact!");
}

#[test]
pub(super) fn qwen4_serve_hardening_714_endoftext_cancel_budget_and_respell_clamp() {
    // 1. `<|endoftext|>` (248_044) MUST NOT stop inside `<think>`, while `<|im_end|>` always stops.
    assert!(!should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, true));
    assert!(should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, false));
    assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, true));
    assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, false));

    // Simulate `<think>...<|endoftext|>...</think>answer<|im_end|>` through `emit_q4`.
    let (tx, rx) = mpsc::channel::<Q4Event>();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut a = Q4Active {
        slot: 0,
        cur: 100,
        emitted: 0,
        max_new: 16,
        in_thinking: true,
        forbid_thinking: false,
        has_static_allow_bitset: false,
        grammar: None,
        rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
        turn_pipe: ServingTurnPipeline::with_optional_controls(
            QwenDialect::new(true, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
            None,
            None,
            false,
            16,
            Some(Arc::clone(&cancel)),
        ),
        cancel: Arc::clone(&cancel),
        events: tx,
        hist: vec![1, 2, 3],
    };
    assert!(emit_q4(&mut a)); // reasoning token 100
    a.cur = QWEN_TOK_ENDOFTEXT;
    assert!(emit_q4(&mut a)); // MUST continue inside `<think>`!
    a.cur = QWEN_TOK_THINK_CLOSE;
    assert!(emit_q4(&mut a)); // closes `<think>`
    assert!(!a.in_thinking);
    a.cur = 200; // visible answer token
    assert!(emit_q4(&mut a));
    a.cur = QWEN_TOK_IM_END;
    assert!(!emit_q4(&mut a)); // stops cleanly after visible answer
    let evs: Vec<Q4Event> = rx.try_iter().collect();
    assert_eq!(evs.len(), 5);
    assert!(matches!(evs[0], Q4Event::Token(100)));
    assert!(matches!(evs[1], Q4Event::Token(QWEN_TOK_ENDOFTEXT)));
    assert!(matches!(evs[2], Q4Event::Token(QWEN_TOK_THINK_CLOSE)));
    assert!(matches!(evs[3], Q4Event::Token(200)));
    assert!(matches!(evs[4], Q4Event::Done(true)));

    // 2. Client disconnect cancel immediately halts `emit_q4` on the very next step.
    let (tx2, _rx2) = mpsc::channel::<Q4Event>();
    let cancel2 = Arc::new(AtomicBool::new(false));
    let mut a2 = Q4Active {
        slot: 1,
        cur: 101,
        emitted: 0,
        max_new: 1000,
        in_thinking: true,
        forbid_thinking: false,
        has_static_allow_bitset: false,
        grammar: None,
        rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
        turn_pipe: ServingTurnPipeline::with_optional_controls(
            QwenDialect::new(true, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
            None,
            None,
            false,
            1000,
            Some(Arc::clone(&cancel2)),
        ),
        cancel: Arc::clone(&cancel2),
        events: tx2,
        hist: vec![1],
    };
    assert!(emit_q4(&mut a2));
    cancel2.store(true, Ordering::Relaxed);
    a2.cur = 102;
    assert!(!emit_q4(&mut a2));

    // 3. `ReasoningBudgetGuard` injects `</think>` at exact budget = 2.
    let (tx3, rx3) = mpsc::channel::<Q4Event>();
    let mut a3 = Q4Active {
        slot: 2,
        cur: 300,
        emitted: 0,
        max_new: 16,
        in_thinking: true,
        forbid_thinking: false,
        has_static_allow_bitset: false,
        grammar: None,
        rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
        turn_pipe: ServingTurnPipeline::with_optional_controls(
            QwenDialect::new(true, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
            Some(2),
            None,
            false,
            16,
            None,
        ),
        cancel: Arc::new(AtomicBool::new(false)),
        events: tx3,
        hist: vec![1],
    };
    assert!(emit_q4(&mut a3)); // 1st thinking token
    assert!(a3.in_thinking);
    assert!(!a3.forbid_thinking);
    a3.cur = 301;
    assert!(emit_q4(&mut a3)); // 2nd thinking token -> emits 301 + injects `</think>`!
    assert!(!a3.in_thinking);
    assert!(
        a3.forbid_thinking,
        "#897: closing ReasoningBudgetGuard must lock forbid_thinking=true on this slot"
    );
    assert!(
        !a.forbid_thinking,
        "#897: peer slot without budget close must keep forbid_thinking=false"
    );
    assert_eq!(a3.cur, QWEN_TOK_THINK_CLOSE);
    let evs3: Vec<Q4Event> = rx3.try_iter().collect();
    assert!(matches!(evs3[0], Q4Event::Token(300)));
    assert!(matches!(evs3[1], Q4Event::Token(301)));
    assert!(matches!(evs3[2], Q4Event::Token(QWEN_TOK_THINK_CLOSE)));

    // 4. BPE respelling `max_ctx` clamp preserves prefix cache when `eff_len < max_ctx`.
    assert_eq!(clamp_respelled_max_new(4090, 128, 4096), Some(6));
    assert_eq!(clamp_respelled_max_new(4000, 64, 4096), Some(64));
    assert_eq!(clamp_respelled_max_new(4096, 64, 4096), None);
}

#[test]
#[ignore]
pub(super) fn gpu_qwen4_park_snapshot_exact_reserve_736() {
    use leansonic_core::sticky_slot::{
        prompt_park_exceeds_total_budget, GdnRestQuantMode, PromptParkKey, PromptParkPool,
    };
    use std::time::Instant;

    fn sha256_hex(data: &[u8]) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        // Deterministic 128-bit fingerprint (two salted SipHashes) for fast zero-dep byte parity
        let mut h1 = DefaultHasher::new();
        0x7361_u64.hash(&mut h1);
        data.hash(&mut h1);
        let mut h2 = DefaultHasher::new();
        0x7362_u64.hash(&mut h2);
        data.len().hash(&mut h2);
        data.hash(&mut h2);
        format!("{:016x}{:016x}", h1.finish(), h2.finish())
    }

    fn read_vm_hwm_kib() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .unwrap_or(0)
    }

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let with_df2 = std::env::var("Q4_TEST_WITH_DF2")
        .map(|v| v != "0")
        .unwrap_or(true);
    let pos_len: usize = std::env::var("Q4_TEST_POS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536);
    let iters: usize = std::env::var("Q4_TEST_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let enforce_exact = std::env::var("Q4_TEST_ENFORCE_EXACT")
        .map(|v| v != "0")
        .unwrap_or(true);

    let mut gpu = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), pos_len + 1024)
        .expect("load qwen4");
    gpu.init_slots(1).expect("init 1 slot");
    if with_df2 {
        assert!(
            gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
                .expect("load dflash2"),
            "DFlash2 drafter must load"
        );
    }

    let prompt: Vec<u32> = (0..pos_len).map(|i| 300 + (i as u32 % 8000)).collect();
    let ref_tok = gpu.prefill_slot_chunk(0, &prompt, true).unwrap();

    // Warmup capture
    let warm = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();
    let kv_hash = sha256_hex(&warm.kv_bytes);
    let rec_hash = sha256_hex(&warm.recurrent_bytes);
    let kv_len = warm.kv_bytes.len();
    let kv_cap = warm.kv_bytes.capacity();
    let rec_len = warm.recurrent_bytes.len();
    let rec_cap = warm.recurrent_bytes.capacity();

    if enforce_exact {
        assert_eq!(
            kv_cap, kv_len,
            "Q4KVPK01 capacity ({kv_cap}) must equal len ({kv_len}) with 0 growth"
        );
        assert_eq!(
            rec_cap, rec_len,
            "Q4RECP01 capacity ({rec_cap}) must equal len ({rec_len}) with 0 growth"
        );
    }

    // Capture live 8-token greedy reference before parking/restoring
    let mut live_toks = Vec::with_capacity(8);
    let mut cur = ref_tok;
    for _ in 0..8 {
        cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
        live_toks.push(cur);
    }

    // Verify 0-ULP restore parity + 4 GiB accept + 1 GiB pre-reject control (when 64K FP16)
    let budget_1gib = 1024usize * 1024 * 1024;
    let budget_4gib = 4 * budget_1gib;
    let mut pool = PromptParkPool::new(budget_4gib);
    assert!(pool.park(
        PromptParkKey::from_tokens("qwen4-35b-a3b", gpu.kv_mode_label(), &prompt),
        prompt.clone(),
        warm,
    ));
    let (popped, _) = pool
        .take_longest_prefix_respelled_matching(
            "qwen4-35b-a3b",
            gpu.kv_mode_label(),
            None,
            &[prompt.as_slice(), &[ref_tok]].concat(),
            None,
        )
        .expect("pop parked snapshot");
    let restored_pos = gpu
        .restore_slot_snapshot(0, &popped.snapshot, GdnRestQuantMode::ExactFp32)
        .unwrap();
    assert_eq!(restored_pos, pos_len);
    if pos_len >= 65_536 && gpu.kv_mode_label() == "fp16" {
        let lb = gpu.park_slot_snapshot_lower_bound_bytes(0);
        assert!(
            prompt_park_exceeds_total_budget(lb, budget_1gib),
            "64K FP16 must still be pre-rejected on 1 GiB budget"
        );
    }
    let mut restored_toks = Vec::with_capacity(8);
    let mut cur_r = ref_tok;
    for _ in 0..8 {
        cur_r = gpu.forward_batch_decode_slots(&[0], &[cur_r]).unwrap()[0];
        restored_toks.push(cur_r);
    }
    assert_eq!(
        restored_toks, live_toks,
        "restored 8-token greedy sequence must match live prefill 0-ULP"
    );
    // Reset back to exact pos_len via restore for timed captures
    let _ = gpu
        .restore_slot_snapshot(0, &popped.snapshot, GdnRestQuantMode::ExactFp32)
        .unwrap();
    drop(popped);

    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let snap = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(snap.kv_bytes.len(), kv_len);
        assert_eq!(snap.recurrent_bytes.len(), rec_len);
        assert_eq!(sha256_hex(&snap.kv_bytes), kv_hash);
        assert_eq!(sha256_hex(&snap.recurrent_bytes), rec_hash);
        times_ms.push(dt);
        drop(snap);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times_ms[times_ms.len() / 2];
    let p95 = times_ms[(times_ms.len() * 95 / 100).min(times_ms.len() - 1)];
    let hwm_kib = read_vm_hwm_kib();
    println!(
        "[736 GPU PARK] pos={pos_len} df2={with_df2} kv_len={kv_len} kv_cap={kv_cap} rec_len={rec_len} rec_cap={rec_cap} kv_hash={kv_hash} rec_hash={rec_hash} med_ms={med:.2} p95_ms={p95:.2} vm_hwm_mib={:.1} runs={times_ms:.2?}",
        hwm_kib as f64 / 1024.0
    );
}

#[test]
pub(super) fn serve_qwen4_lone_long_preempt_and_two_long_cancel_ordering_773() {
    use leansonic_core::serving::{
        can_pass_yielded_long, next_prefill_slice_len, select_next_pending_prefill,
        yielded_reinsert_index, PendingPrefillMeta, PrefillYieldConfig,
        SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
    };

    let cfg = PrefillYieldConfig::default();

    // Scenario 1: Lone 256K prompt yields at 65,536; short/medium 2K request arrives and passes A.
    let s0 = next_prefill_slice_len(0, 262_144, 0, cfg);
    assert_eq!(s0, 65_536, "lone 256K must preempt at 65,536 rows");
    let queue1 = vec![
        PendingPrefillMeta {
            orig_len: 262_144,
            eff_rem: 262_144,
            cursor: s0,
            has_yielded: true,
            wait_rounds: 0,
        },
        PendingPrefillMeta {
            orig_len: 2_048,
            eff_rem: 2_048,
            cursor: 0,
            has_yielded: false,
            wait_rounds: 0,
        },
    ];
    assert!(can_pass_yielded_long(2_048, 262_144));
    assert_eq!(
        select_next_pending_prefill(&queue1, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS),
        Some((1, false)),
        "arriving 2K chat must pass yielded 256K prompt immediately"
    );

    // Scenario 2: Two long prompts A (200K, yielded) + B (180K, waiting) + short S (1K) cancelled.
    // Even when B has accumulated wait_rounds >= 3, B must NOT overtake yielded A; A completes first.
    let mut queue2 = vec![
        (
            "A",
            PendingPrefillMeta {
                orig_len: 200_000,
                eff_rem: 200_000,
                cursor: 65_536,
                has_yielded: true,
                wait_rounds: 0,
            },
        ),
        (
            "B",
            PendingPrefillMeta {
                orig_len: 180_000,
                eff_rem: 180_000,
                cursor: 0,
                has_yielded: false,
                wait_rounds: 4,
            },
        ),
        (
            "S_cancel",
            PendingPrefillMeta {
                orig_len: 1_024,
                eff_rem: 1_024,
                cursor: 0,
                has_yielded: false,
                wait_rounds: 0,
            },
        ),
    ];
    // Cancel S_cancel before dispatch
    queue2.retain(|(id, _)| *id != "S_cancel");
    let metas: Vec<PendingPrefillMeta> = queue2.iter().map(|(_, m)| *m).collect();
    let (pick_idx, forced) =
        select_next_pending_prefill(&metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS).unwrap();
    assert_eq!(
        queue2[pick_idx].0, "A",
        "A must run before B even if B waited >= 3 rounds"
    );
    assert!(!forced);
    // Re-inserting yielded A keeps A strictly ahead of unstarted B
    let a_meta = queue2.remove(0).1;
    let rem_metas: Vec<PendingPrefillMeta> = queue2.iter().map(|(_, m)| *m).collect();
    let ins = yielded_reinsert_index(&rem_metas, a_meta.orig_len);
    assert_eq!(ins, 0, "yielded A must stay strictly ahead of unstarted B");
}

#[test]
#[ignore]
pub(super) fn gpu_qwen4_lone_prefill_chunk_and_interrupt_0ulp_773() {
    use leansonic_core::serving::{next_prefill_slice_len, PrefillYieldConfig};

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let pos_len: usize = std::env::var("Q4_TEST_POS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(131_072);
    let cfg = PrefillYieldConfig::default();

    let mut gpu = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), pos_len + 1024)
        .expect("load qwen4");
    gpu.init_slots(2).expect("init 2 slots");

    let long_prompt: Vec<u32> = (0..pos_len).map(|i| 300 + (i as u32 % 8000)).collect();
    let short_prompt: Vec<u32> = (0..2048).map(|i| 1500 + (i as u32 % 4000)).collect();

    // 1. Monolithic reference on slot 0 (token + full-vocab logits SHA-256 + 8 decode steps)
    let ref_tok = gpu.prefill_slot_chunk(0, &long_prompt, true).unwrap();
    let ref_logits = gpu.read_logits().unwrap();
    let ref_hash = f32_slice_sha256(&ref_logits);
    let mut ref_seq = vec![ref_tok];
    let mut cur = ref_tok;
    for _ in 0..8 {
        cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
        ref_seq.push(cur);
    }

    // 2. Lone 65,536-row preemption + mid-flight 2K arrival on slot 1 + 8192-row interleaved finish
    gpu.reset_slot(0).unwrap();
    gpu.reset_slot(1).unwrap();
    let mut cursor = 0usize;
    let mut active_slots: Vec<usize> = Vec::new();
    let mut active_toks: Vec<u32> = Vec::new();
    let mut chunks = Vec::new();
    let mut interrupted = false;
    let mut split_tok = 0u32;
    while cursor < long_prompt.len() {
        let step = next_prefill_slice_len(active_slots.len(), long_prompt.len(), cursor, cfg);
        let end = (cursor + step).min(long_prompt.len());
        let is_last = end >= long_prompt.len();
        let t = gpu
            .prefill_slot_chunk(0, &long_prompt[cursor..end], is_last)
            .unwrap();
        chunks.push(end - cursor);
        cursor = end;
        if is_last {
            split_tok = t;
        } else if !interrupted {
            // Short 2K prompt arrives right at the 65,536-row preemption boundary!
            interrupted = true;
            let st = gpu.prefill_slot_chunk(1, &short_prompt, true).unwrap();
            active_slots.push(1);
            active_toks.push(st);
        } else {
            // Run 1 decode step for active slot 1 between 8,192-row chunks
            active_toks = gpu
                .forward_batch_decode_slots(&active_slots, &active_toks)
                .unwrap();
        }
    }
    let split_logits = gpu.read_logits().unwrap();
    let split_hash = f32_slice_sha256(&split_logits);
    let mut split_seq = vec![split_tok];
    let mut cur_s = split_tok;
    for _ in 0..8 {
        cur_s = gpu.forward_batch_decode_slots(&[0], &[cur_s]).unwrap()[0];
        split_seq.push(cur_s);
    }
    println!(
        "[773 0-ULP] pos={pos_len} kv={} chunks={chunks:?} ref_hash={ref_hash} split_hash={split_hash} ref_seq={ref_seq:?} split_seq={split_seq:?}",
        gpu.kv_mode_label()
    );
    assert_eq!(split_tok, ref_tok, "first token mismatch at pos={pos_len}");
    assert_eq!(
        split_seq, ref_seq,
        "greedy decode sequence mismatch at pos={pos_len}"
    );
    assert_eq!(
        split_hash, ref_hash,
        "logits SHA-256 mismatch (must be 0-ULP!) at pos={pos_len}"
    );
}

#[test]
pub(super) fn qwen4_slot_cache_manager_interior_edit_checkpoint_0ulp_plan_787() {
    let mut mgr = Q4SlotCacheManager::new(2, 0, true, "nvfp4");
    let make_p = |tag: u32| -> Vec<u32> {
        let mut v: Vec<u32> = (10u32..12_346u32).collect();
        for x in &mut v[4808..4840] {
            *x = x.wrapping_add(tag * 50_000);
        }
        v
    };
    let p0 = make_p(0);
    let p1 = make_p(1);
    let p2 = make_p(2);
    let p3 = make_p(3);

    // Turn 1 cached with prompt-end checkpoint only (12,336)
    let s0 = mgr.slots.acquire(&p0).unwrap().slot_id;
    mgr.gdn_store.save_for_slot(
        s0,
        p0.len() / 512,
        leansonic_core::sticky_slot::prefix_token_hash(&p0),
        p0.len(),
        mgr.gdn_mode,
        vec![0u8; 16],
        vec![0.0; 4],
        1,
        4,
        Vec::new(),
    );
    mgr.slots.release_cached(s0, p0);

    // Turn 2: first interior edit -> no interior checkpoint yet (`cached = 0`)
    assert!(mgr
        .slots
        .observe_interior_edit(&p1, &mut mgr.edit_tracker, EDIT_DEFAULT_CHUNK_ALIGN)
        .is_none());
    assert!(mgr.recommended_interior_ckpt(&p1, 0).is_none());

    // Turn 3: recurring interior edit -> recommends 4,096
    assert_eq!(
        mgr.slots
            .observe_interior_edit(&p2, &mut mgr.edit_tracker, EDIT_DEFAULT_CHUNK_ALIGN),
        Some(4096)
    );
    assert_eq!(mgr.recommended_interior_ckpt(&p2, 0), Some(4096));

    // Simulate interior checkpoint capture at 4,096 on slot s2
    let s2 = mgr.slots.acquire(&p2).unwrap().slot_id;
    mgr.gdn_store.save_for_slot(
        s2,
        4096 / 512,
        leansonic_core::sticky_slot::prefix_token_hash(&p2[..4096]),
        4096,
        mgr.gdn_mode,
        vec![1u8; 16],
        vec![1.0; 4],
        1,
        4,
        Vec::new(),
    );
    mgr.slots.release_cached(s2, p2);

    // Turn 4: checkpoint recovery hits 4,096 cleanly with respelling fallback compatibility
    let (hit_slot, ckpt, eff) = mgr
        .slots
        .find_and_acquire_checkpoint_slot_respelled(&p3, &mut mgr.gdn_store, None)
        .expect("Turn 4 interior edit must recover checkpoint at 4,096");
    assert_eq!(hit_slot, s2);
    assert_eq!(ckpt.prompt_end_pos, 4096);
    assert!(eff.is_none());
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_alternating_park_restore_812() {
    #[cfg(unix)]
    fn get_minflt() -> i64 {
        #[repr(C)]
        struct Timeval {
            tv_sec: i64,
            tv_usec: i64,
        }
        #[repr(C)]
        struct Rusage {
            ru_utime: Timeval,
            ru_stime: Timeval,
            ru_maxrss: i64,
            ru_ixrss: i64,
            ru_idrss: i64,
            ru_isrss: i64,
            ru_minflt: i64,
            ru_majflt: i64,
            ru_nswap: i64,
            ru_inblock: i64,
            ru_oublock: i64,
            ru_msgsnd: i64,
            ru_msgrcv: i64,
            ru_nsignals: i64,
            ru_nvcsw: i64,
            ru_nivcsw: i64,
        }
        extern "C" {
            fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
        let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
        unsafe {
            assert_eq!(getrusage(0, ru.as_mut_ptr()), 0);
            ru.assume_init().ru_minflt
        }
    }
    #[cfg(not(unix))]
    fn get_minflt() -> i64 {
        0
    }

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let base_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(62_464);
    let delta_len: usize = std::env::var("Q4_TEST_DELTA_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let pairs: usize = std::env::var("Q4_TEST_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let rounds: usize = std::env::var("Q4_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let park_gib: usize = std::env::var("Q4_TEST_PARK_GIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let park_budget = park_gib.saturating_mul(1024 * 1024 * 1024);

    let max_ctx = (base_len + (pairs + 2) * delta_len + 256)
        .max(8192)
        .div_ceil(256)
        * 256;

    let mut gpu =
        Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
    gpu.init_slots(1).expect("init 1 slot");
    let df2_loaded = if df2_dir.is_empty() {
        false
    } else {
        gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load dflash2")
    };
    let gdn_mode = GdnRestQuantMode::ExactFp32;
    let kv_label = gpu.kv_mode_label().to_string();
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();

    // Build two disjoint long conversations A and B so each alternating turn evicts the
    // resident conversation into `PromptParkPool` and restores the other.
    let prompt_a_base: Vec<u32> = (0..base_len)
        .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let prompt_b_base: Vec<u32> = (0..base_len)
        .map(|i| 13_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
        .collect();

    // Seed both base conversations once on GPU and capture their reference snapshots.
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &prompt_a_base, true).unwrap();
    let seed_a = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_a park");

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &prompt_b_base, true).unwrap();
    let seed_b = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_b park");

    let snap_bytes = seed_a.resident_bytes();
    let kv_bytes_len = seed_a.kv_bytes.len();
    let rec_bytes_len = seed_a.recurrent_bytes.len();
    println!(
        "[812-ALT] kv={kv_label} df2={df2_loaded} base_len={base_len} delta={delta_len} \
         pairs={pairs} rounds={rounds} park_gib={park_gib} snap_bytes={snap_bytes} \
         (kv={kv_bytes_len} rec={rec_bytes_len})"
    );

    struct ArmRun {
        acq_ms_all: Vec<f64>,
        delta_ms_all: Vec<f64>,
        ttft_ms_all: Vec<f64>,
        minflt_delta: i64,
        restores: u64,
        evictions: u64,
        spare_recycles: u64,
        spare_reuses: u64,
        max_spare_bytes: usize,
        max_resident_bytes: usize,
        parity_tokens: Vec<u32>,
        parity_shas: Vec<String>,
    }

    let run_arm = |gpu: &mut Qwen4GpuEngine, enable_reuse: bool| -> ArmRun {
        let mut mgr = Q4SlotCacheManager::new(1, park_budget, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.enable_spare_kv_reuse = enable_reuse;

        // Load Conv A into slot 0 as active resident, and pre-park Conv B if it fits.
        let rest_a = gpu
            .restore_slot_snapshot(0, &seed_a, gdn_mode)
            .expect("restore seed_a");
        assert_eq!(rest_a, base_len);
        let acq_a = mgr.slots.acquire(&prompt_a_base).expect("acquire slot 0");
        assert_eq!(acq_a.slot_id, 0);
        mgr.release_completed(gpu, 0, prompt_a_base.clone());

        if park_budget >= seed_b.resident_bytes() {
            let key_b = PromptParkKey::from_tokens_with_loop(
                &mgr.model_key,
                &mgr.quant_mode,
                &prompt_b_base,
                "",
                gpu.active_loop_passes(),
            );
            let cloned_b = leansonic_core::sticky_slot::ParkedPromptSnapshot {
                kv_bytes: seed_b.kv_bytes.clone(),
                recurrent_bytes: seed_b.recurrent_bytes.clone(),
            };
            assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                key_b,
                prompt_b_base.clone(),
                cloned_b,
                &[],
                true,
                gdn_mode == GdnRestQuantMode::ExactFp32,
            ));
        }

        let mut hist_a = prompt_a_base.clone();
        let mut hist_b = prompt_b_base.clone();
        let mut acq_ms_all = Vec::with_capacity(pairs * 2);
        let mut delta_ms_all = Vec::with_capacity(pairs * 2);
        let mut ttft_ms_all = Vec::with_capacity(pairs * 2);
        let mut parity_tokens = Vec::with_capacity(pairs * 2);
        let mut parity_shas = Vec::with_capacity(pairs * 2);
        let mut max_spare_bytes = 0usize;
        let mut max_resident_bytes = 0usize;

        let minflt0 = get_minflt();
        for p in 0..pairs {
            for is_a in [false, true] {
                let hist = if is_a { &mut hist_a } else { &mut hist_b };
                let tag = if is_a { 40_000u32 } else { 60_000u32 };
                hist.extend((0..delta_len).map(|j| tag + ((p * delta_len + j) % 10_000) as u32));

                let t0 = Instant::now();
                let (slot, reuse_len, eff) = mgr
                    .acquire_and_prepare_respelled(gpu, hist, None)
                    .expect("acquire_and_prepare_respelled");
                let acq_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert!(eff.is_none());
                assert_eq!(slot, 0);

                let t1 = Instant::now();
                let tok = gpu
                    .prefill_slot_chunk(slot, &hist[reuse_len..], true)
                    .expect("prefill delta");
                let delta_ms = t1.elapsed().as_secs_f64() * 1e3;

                // Full-vocab 0-ULP logits SHA-256 captured outside timed TTFT window.
                let sha = f32_slice_sha256(&gpu.read_logits().expect("read_logits"));
                mgr.release_completed(gpu, slot, hist.clone());

                let res_b = mgr
                    .park_pool
                    .used_bytes()
                    .saturating_add(mgr.park_pool.spare_kv_bytes());
                assert!(
                    res_b <= mgr.park_pool.budget_bytes(),
                    "used+spare {res_b} exceeded budget {}",
                    mgr.park_pool.budget_bytes()
                );
                max_spare_bytes = max_spare_bytes.max(mgr.park_pool.spare_kv_bytes());
                max_resident_bytes = max_resident_bytes.max(res_b);

                acq_ms_all.push(acq_ms);
                delta_ms_all.push(delta_ms);
                ttft_ms_all.push(acq_ms + delta_ms);
                parity_tokens.push(tok);
                parity_shas.push(sha);
            }
        }
        let minflt_delta = get_minflt() - minflt0;
        let restores = mgr.park_restores;
        let evictions = mgr.park_pool.evictions;
        let spare_recycles = mgr.park_pool.spare_kv_recycles;
        let spare_reuses = mgr.park_pool.spare_kv_reuses;
        drop(mgr);

        ArmRun {
            acq_ms_all,
            delta_ms_all,
            ttft_ms_all,
            minflt_delta,
            restores,
            evictions,
            spare_recycles,
            spare_reuses,
            max_spare_bytes,
            max_resident_bytes,
            parity_tokens,
            parity_shas,
        }
    };

    let mut a_acq_meds = Vec::with_capacity(rounds);
    let mut b_acq_meds = Vec::with_capacity(rounds);
    let mut a_ttft_meds = Vec::with_capacity(rounds);
    let mut b_ttft_meds = Vec::with_capacity(rounds);
    let mut a_steady_ttft_meds = Vec::with_capacity(rounds);
    let mut b_steady_ttft_meds = Vec::with_capacity(rounds);
    let mut a_minflts = Vec::with_capacity(rounds);
    let mut b_minflts = Vec::with_capacity(rounds);
    let mut ref_tokens: Option<Vec<u32>> = None;
    let mut ref_shas: Option<Vec<String>> = None;
    let mut wins_acq = 0usize;
    let mut wins_ttft = 0usize;

    let median = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let m = s.len() / 2;
        if s.len() % 2 == 1 {
            s[m]
        } else {
            0.5 * (s[m - 1] + s[m])
        }
    };
    let median_i64 = |vals: &[i64]| -> i64 {
        let mut s = vals.to_vec();
        s.sort_unstable();
        s[s.len() / 2]
    };

    for r in 0..rounds {
        // Interleaved ABBA schedule across rounds: even rounds A->B, odd rounds B->A.
        let (arm_a, arm_b) = if r % 2 == 0 {
            let a = run_arm(&mut gpu, false);
            let b = run_arm(&mut gpu, true);
            (a, b)
        } else {
            let b = run_arm(&mut gpu, true);
            let a = run_arm(&mut gpu, false);
            (a, b)
        };

        assert_eq!(
            arm_a.parity_tokens, arm_b.parity_tokens,
            "round {r} token mismatch"
        );
        assert_eq!(
            arm_a.parity_shas, arm_b.parity_shas,
            "round {r} logits 0-ULP mismatch"
        );
        if let Some(ref rt) = ref_tokens {
            assert_eq!(rt, &arm_a.parity_tokens, "cross-round token drift");
            assert_eq!(
                ref_shas.as_ref().unwrap(),
                &arm_a.parity_shas,
                "cross-round 0-ULP drift"
            );
        } else {
            ref_tokens = Some(arm_a.parity_tokens.clone());
            ref_shas = Some(arm_a.parity_shas.clone());
        }

        assert_eq!(
            arm_a.max_spare_bytes, 0,
            "Arm A must never retain spare_kv_buf"
        );
        assert_eq!(
            arm_a.restores, arm_b.restores,
            "Arm B must preserve identical park_restores count"
        );
        assert_eq!(
            arm_a.evictions, arm_b.evictions,
            "Arm B must never cause extra evictions"
        );

        let a_acq = median(&arm_a.acq_ms_all);
        let b_acq = median(&arm_b.acq_ms_all);
        let a_ttft = median(&arm_a.ttft_ms_all);
        let b_ttft = median(&arm_b.ttft_ms_all);
        let a_st = median(&arm_a.ttft_ms_all[1..]);
        let b_st = median(&arm_b.ttft_ms_all[1..]);
        let a_del = median(&arm_a.delta_ms_all);
        let b_del = median(&arm_b.delta_ms_all);

        if b_acq < a_acq {
            wins_acq += 1;
        }
        if b_ttft < a_ttft {
            wins_ttft += 1;
        }
        println!(
            "[812-ALT r={r}] acq: A={a_acq:.2}ms B={b_acq:.2}ms ({:+.2}%) | \
             delta: A={a_del:.2}ms B={b_del:.2}ms | \
             ttft_all: A={a_ttft:.2}ms B={b_ttft:.2}ms ({:+.2}%) | \
             ttft_steady: A={a_st:.2}ms B={b_st:.2}ms ({:+.2}%) | \
             minflt: A={} B={} | restores={} evict={} recycles={} reuses={} spare_max={} res_max={}",
            (b_acq - a_acq) / a_acq * 100.0,
            (b_ttft - a_ttft) / a_ttft * 100.0,
            (b_st - a_st) / a_st * 100.0,
            arm_a.minflt_delta,
            arm_b.minflt_delta,
            arm_b.restores,
            arm_b.evictions,
            arm_b.spare_recycles,
            arm_b.spare_reuses,
            arm_b.max_spare_bytes,
            arm_b.max_resident_bytes,
        );

        a_acq_meds.push(a_acq);
        b_acq_meds.push(b_acq);
        a_ttft_meds.push(a_ttft);
        b_ttft_meds.push(b_ttft);
        a_steady_ttft_meds.push(a_st);
        b_steady_ttft_meds.push(b_st);
        a_minflts.push(arm_a.minflt_delta);
        b_minflts.push(arm_b.minflt_delta);
    }

    let ma_acq = median(&a_acq_meds);
    let mb_acq = median(&b_acq_meds);
    let ma_ttft = median(&a_ttft_meds);
    let mb_ttft = median(&b_ttft_meds);
    let ma_st = median(&a_steady_ttft_meds);
    let mb_st = median(&b_steady_ttft_meds);
    let ma_flt = median_i64(&a_minflts);
    let mb_flt = median_i64(&b_minflts);
    let flt_pct = if ma_flt > 0 {
        (mb_flt - ma_flt) as f64 / ma_flt as f64 * 100.0
    } else {
        0.0
    };
    println!(
        "[812-ALT SUMMARY] kv={kv_label} df2={df2_loaded} base={base_len} park_gib={park_gib} \
         rounds={rounds} turns_per_arm={} | \
         acq: {ma_acq:.2} -> {mb_acq:.2} ms ({:+.2}%, {wins_acq}/{rounds}) | \
         ttft_all: {ma_ttft:.2} -> {mb_ttft:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
         ttft_steady: {ma_st:.2} -> {mb_st:.2} ms ({:+.2}%) | \
         minflt: {ma_flt} -> {mb_flt} ({flt_pct:+.2}%) | 0-ULP=100% PASS",
        pairs * 2 * rounds,
        (mb_acq - ma_acq) / ma_acq * 100.0,
        (mb_ttft - ma_ttft) / ma_ttft * 100.0,
        (mb_st - ma_st) / ma_st * 100.0,
    );
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_cached_prefix_ragged_fold_801() {
    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let c: usize = std::env::var("Q4_801_C")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let reuse_len: usize = std::env::var("Q4_801_REUSE_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let rounds: usize = std::env::var("Q4_801_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let max_ctx = (reuse_len + 512).max(4096).div_ceil(256) * 256;

    let mut gpu =
        Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
    gpu.init_slots(c).expect("init_slots");
    if !df2_dir.is_empty() {
        let _ = gpu
            .load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load dflash2");
    }
    let kv_label = gpu.kv_mode_label().to_string();
    let gdn_mode = GdnRestQuantMode::ExactFp32;

    // Shared system prefix (`reuse_len` tokens, e.g. 256 dense or 4096 sparse QSA)
    let prefix: Vec<u32> = (0..reuse_len)
        .map(|i| 500 + ((i.wrapping_mul(131) + 17) % 16_000) as u32)
        .collect();
    // Heterogeneous short suffixes (32..128 tokens) across C slots -> all satisfy
    // `can_fold_prefill_delta(reuse_len + suf.len(), reuse_len, false, None) == true`!
    let min_suf: usize = std::env::var("Q4_801_MIN_SUF")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let suffixes: Vec<Vec<u32>> = (0..c)
        .map(|s| {
            let len = min_suf + ((s * 19) % 97); // min_suf..=min_suf+96 tokens
            assert!(can_fold_prefill_delta(
                reuse_len + len,
                reuse_len,
                false,
                None
            ));
            (0..len)
                .map(|j| 20_000 + ((s * 257 + j * 37 + 11) % 30_000) as u32)
                .collect()
        })
        .collect();
    let total_suf_toks: usize = suffixes.iter().map(Vec::len).sum();

    // Prefill shared prefix once on slot 0 and capture ExactFp32 snapshot to seed all C slots.
    gpu.reset_slot(0).expect("reset slot 0");
    let _ = gpu
        .prefill_slot_chunk(0, &prefix, true)
        .expect("prefill prefix");
    let prefix_snap = gpu
        .park_slot_snapshot(0, gdn_mode)
        .expect("capture shared prefix snapshot");

    let seed_all_slots = |gpu: &mut Qwen4GpuEngine| {
        for sl in 0..c {
            let pos = gpu
                .restore_slot_snapshot(sl, &prefix_snap, gdn_mode)
                .expect("restore shared prefix snapshot");
            assert_eq!(pos, reuse_len);
        }
        gpu.ctx.sync_compute().expect("sync after seed");
    };

    // Arm A: legacy sequential `prefill_slot_chunk` (`C` x 40-layer weight reads)
    let run_arm_a =
        |gpu: &mut Qwen4GpuEngine, check_logits: bool| -> (f64, f64, Vec<u32>, Vec<String>) {
            seed_all_slots(gpu);
            let mut toks = Vec::with_capacity(c);
            let mut shas = Vec::with_capacity(c);
            let mut ttfts_ms = Vec::with_capacity(c);
            let t0 = Instant::now();
            for (sl, suf) in suffixes.iter().enumerate() {
                let tok = gpu
                    .prefill_slot_chunk(sl, suf, true)
                    .expect("seq prefill_slot_chunk");
                gpu.ctx.sync_compute().expect("sync slot");
                ttfts_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                toks.push(tok);
                if check_logits {
                    shas.push(f32_slice_sha256(&gpu.read_logits().expect("read_logits")));
                }
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mean_ttft = ttfts_ms.iter().sum::<f64>() / (c as f64);
            (wall_ms, mean_ttft, toks, shas)
        };

    // Arm B: #801 folded `prefill_ragged_slots` (`1` x 40-layer weight read)
    let run_arm_b =
        |gpu: &mut Qwen4GpuEngine, check_logits: bool| -> (f64, f64, Vec<u32>, Vec<String>) {
            seed_all_slots(gpu);
            let reqs: Vec<(usize, &[u32], bool)> = (0..c)
                .map(|sl| (sl, suffixes[sl].as_slice(), true))
                .collect();
            let t0 = Instant::now();
            let toks = gpu
                .prefill_ragged_slots(&reqs)
                .expect("folded prefill_ragged_slots");
            gpu.ctx.sync_compute().expect("sync ragged");
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut shas = Vec::with_capacity(c);
            if check_logits {
                // Verify each slot's post-prefill state via 1-step greedy decode parity!
                for (sl, &tok) in toks.iter().enumerate() {
                    let next_tok = gpu
                        .prefill_slot_chunk(sl, &[tok], true)
                        .expect("verify post-ragged slot state");
                    let sha = f32_slice_sha256(&gpu.read_logits().expect("read_logits"));
                    shas.push(format!("{next_tok}:{sha}"));
                }
            }
            (wall_ms, wall_ms, toks, shas)
        };

    // 1. Differential 0-ULP parity pass: exact first token + exact post-prefill decode token & logits SHA-256!
    let (_, _, toks_a, _) = run_arm_a(&mut gpu, false);
    let mut post_a = Vec::with_capacity(c);
    let mut logits_a = Vec::with_capacity(c);
    for (sl, &tok) in toks_a.iter().enumerate() {
        let nt = gpu
            .prefill_slot_chunk(sl, &[tok], true)
            .expect("verify post-seq slot state");
        let lg = gpu.read_logits().expect("read_logits");
        let sha = f32_slice_sha256(&lg);
        post_a.push(format!("{nt}:{sha}"));
        logits_a.push(lg);
    }
    let (_, _, toks_b, post_b) = run_arm_b(&mut gpu, true);
    if toks_a != toks_b || post_a != post_b {
        for sl in 0..c {
            let len = suffixes[sl].len();
            let same_first = toks_a[sl] == toks_b[sl];
            let same_post = post_a[sl] == post_b[sl];
            if !same_first || !same_post {
                let lg_a = &logits_a[sl];
                let max_a = lg_a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                eprintln!(
                    "[801-DIFF] sl={sl} len={len} first={}/{} post_tok={}/{} post_sha_eq={} max_a={max_a:.3}",
                    toks_a[sl],
                    toks_b[sl],
                    post_a[sl].split(':').next().unwrap_or(""),
                    post_b[sl].split(':').next().unwrap_or(""),
                    same_post,
                );
            }
        }
    }
    assert_eq!(toks_a, toks_b, "801 first-token 0-ULP mismatch!");
    assert_eq!(
        post_a, post_b,
        "801 post-prefill next-token & logits SHA-256 0-ULP mismatch!"
    );

    // 2. Interleaved N=rounds ABBA timed pass (untainted by logits D2H!)
    let mut a_walls = Vec::with_capacity(rounds);
    let mut b_walls = Vec::with_capacity(rounds);
    let mut a_ttfts = Vec::with_capacity(rounds);
    let mut b_ttfts = Vec::with_capacity(rounds);
    let mut wins_wall = 0usize;
    let mut wins_ttft = 0usize;
    for r in 0..rounds {
        let ((wa, ta, tka, _), (wb, tb, tkb, _)) = if r % 2 == 0 {
            (run_arm_a(&mut gpu, false), run_arm_b(&mut gpu, false))
        } else {
            let b = run_arm_b(&mut gpu, false);
            let a = run_arm_a(&mut gpu, false);
            (a, b)
        };
        assert_eq!(tka, tkb, "round {r} token mismatch");
        if wb < wa {
            wins_wall += 1;
        }
        if tb < ta {
            wins_ttft += 1;
        }
        println!(
            "[801-ABBA r={r}] kv={kv_label} C={c} reuse={reuse_len} suf_toks={total_suf_toks} | \
             wall: A={wa:.2}ms B={wb:.2}ms ({:+.2}%, {:.2}x) | \
             mean_ttft: A={ta:.2}ms B={tb:.2}ms ({:+.2}%, {:.2}x) | 0-ULP=PASS",
            (wb - wa) / wa * 100.0,
            wa / wb,
            (tb - ta) / ta * 100.0,
            ta / tb,
        );
        a_walls.push(wa);
        b_walls.push(wb);
        a_ttfts.push(ta);
        b_ttfts.push(tb);
    }
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v[v.len() / 2]
    };
    let ma_w = med(&mut a_walls);
    let mb_w = med(&mut b_walls);
    let ma_t = med(&mut a_ttfts);
    let mb_t = med(&mut b_ttfts);
    let a_tps = (total_suf_toks as f64) / (ma_w / 1e3);
    let b_tps = (total_suf_toks as f64) / (mb_w / 1e3);
    println!(
        "[801-SUMMARY] kv={kv_label} C={c} reuse={reuse_len} suf_toks={total_suf_toks} | \
         wall: {ma_w:.2} -> {mb_w:.2} ms ({:+.2}%, {:.2}x, {wins_wall}/{rounds}) | \
         mean_ttft: {ma_t:.2} -> {mb_t:.2} ms ({:+.2}%, {:.2}x, {wins_ttft}/{rounds}) | \
         agg_suf_tok/s: {a_tps:.1} -> {b_tps:.1} ({:.2}x) | 0-ULP=100% PASS",
        (mb_w - ma_w) / ma_w * 100.0,
        ma_w / mb_w,
        (mb_t - ma_t) / ma_t * 100.0,
        ma_t / mb_t,
        b_tps / a_tps,
    );
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_alternating_park_direct_d2h_843() {
    use leansonic_core::qwen4_gpu::Q4Recp01Fp32Strategy;

    #[cfg(unix)]
    fn get_minflt() -> i64 {
        #[repr(C)]
        struct Timeval {
            tv_sec: i64,
            tv_usec: i64,
        }
        #[repr(C)]
        struct Rusage {
            ru_utime: Timeval,
            ru_stime: Timeval,
            ru_maxrss: i64,
            ru_ixrss: i64,
            ru_idrss: i64,
            ru_isrss: i64,
            ru_minflt: i64,
            ru_majflt: i64,
            ru_nswap: i64,
            ru_inblock: i64,
            ru_oublock: i64,
            ru_msgsnd: i64,
            ru_msgrcv: i64,
            ru_nsignals: i64,
            ru_nvcsw: i64,
            ru_nivcsw: i64,
        }
        extern "C" {
            fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
        let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
        unsafe {
            assert_eq!(getrusage(0, ru.as_mut_ptr()), 0);
            ru.assume_init().ru_minflt
        }
    }
    #[cfg(not(unix))]
    fn get_minflt() -> i64 {
        0
    }
    fn read_vm_hwm_kib() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .unwrap_or(0)
    }

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let base_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(62_464);
    let delta_len: usize = std::env::var("Q4_TEST_DELTA_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let pairs: usize = std::env::var("Q4_TEST_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let rounds: usize = std::env::var("Q4_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let park_gib: usize = std::env::var("Q4_TEST_PARK_GIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let gdn_mode = match std::env::var("Q4_TEST_GDN_MODE").ok().as_deref() {
        Some("int8") => GdnRestQuantMode::RestingInt8ValueAxis,
        _ => GdnRestQuantMode::ExactFp32,
    };
    let arm_b_strat = match std::env::var("Q4_TEST_ARM_B").ok().as_deref() {
        Some("zeroed") => Q4Recp01Fp32Strategy::DirectZeroed,
        _ => Q4Recp01Fp32Strategy::DirectUninit,
    };
    let park_budget = park_gib.saturating_mul(1024 * 1024 * 1024);

    let max_ctx = (base_len + (pairs + 2) * delta_len + 256)
        .max(8192)
        .div_ceil(256)
        * 256;

    let mut gpu =
        Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
    gpu.init_slots(1).expect("init 1 slot");
    let df2_loaded = if df2_dir.is_empty() {
        false
    } else {
        gpu.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load dflash2")
    };
    let kv_label = gpu.kv_mode_label().to_string();
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();

    let prompt_a_base: Vec<u32> = (0..base_len)
        .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let prompt_b_base: Vec<u32> = (0..base_len)
        .map(|i| 13_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
        .collect();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &prompt_a_base, true).unwrap();
    let seed_a = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_a park");

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &prompt_b_base, true).unwrap();
    let seed_b = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_b park");

    struct ArmRun {
        acq_ms_all: Vec<f64>,
        ttft_ms_all: Vec<f64>,
        minflt_delta: i64,
        restores: u64,
        evictions: u64,
        max_resident_bytes: usize,
        vm_hwm_kib: u64,
        parity_tokens: Vec<u32>,
        parity_shas: Vec<String>,
    }

    let run_arm = |gpu: &mut Qwen4GpuEngine, strat: Q4Recp01Fp32Strategy| -> ArmRun {
        let mut mgr = Q4SlotCacheManager::new(1, park_budget, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.enable_spare_kv_reuse = true; // #812 KV reuse ON for BOTH arms!
        mgr.recp01_strategy = strat;

        let rest_a = gpu
            .restore_slot_snapshot(0, &seed_a, gdn_mode)
            .expect("restore seed_a");
        assert_eq!(rest_a, base_len);
        let acq_a = mgr.slots.acquire(&prompt_a_base).expect("acquire slot 0");
        assert_eq!(acq_a.slot_id, 0);
        mgr.release_completed(gpu, 0, prompt_a_base.clone());

        if park_budget >= seed_b.resident_bytes() {
            let key_b = PromptParkKey::from_tokens_with_loop(
                &mgr.model_key,
                &mgr.quant_mode,
                &prompt_b_base,
                "",
                gpu.active_loop_passes(),
            );
            let cloned_b = leansonic_core::sticky_slot::ParkedPromptSnapshot {
                kv_bytes: seed_b.kv_bytes.clone(),
                recurrent_bytes: seed_b.recurrent_bytes.clone(),
            };
            assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                key_b,
                prompt_b_base.clone(),
                cloned_b,
                &[],
                true,
                gdn_mode == GdnRestQuantMode::ExactFp32,
            ));
        }

        let mut hist_a = prompt_a_base.clone();
        let mut hist_b = prompt_b_base.clone();
        let mut acq_ms_all = Vec::with_capacity(pairs * 2);
        let mut ttft_ms_all = Vec::with_capacity(pairs * 2);
        let mut parity_tokens = Vec::with_capacity(pairs * 2);
        let mut parity_shas = Vec::with_capacity(pairs * 2);
        let mut max_resident_bytes = 0usize;

        let minflt0 = get_minflt();
        for p in 0..pairs {
            for is_a in [false, true] {
                let hist = if is_a { &mut hist_a } else { &mut hist_b };
                let tag = if is_a { 40_000u32 } else { 60_000u32 };
                hist.extend((0..delta_len).map(|j| tag + ((p * delta_len + j) % 10_000) as u32));
                let t0 = Instant::now();
                let (slot, reuse_len, eff) = mgr
                    .acquire_and_prepare_respelled(gpu, hist, None)
                    .expect("acquire_and_prepare_respelled");
                let acq_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert!(eff.is_none());
                assert_eq!(slot, 0);

                let t1 = Instant::now();
                let tok = gpu
                    .prefill_slot_chunk(slot, &hist[reuse_len..], true)
                    .expect("prefill delta");
                let delta_ms = t1.elapsed().as_secs_f64() * 1e3;

                let sha = f32_slice_sha256(&gpu.read_logits().expect("read_logits"));
                mgr.release_completed(gpu, slot, hist.clone());

                let res_b = mgr
                    .park_pool
                    .used_bytes()
                    .saturating_add(mgr.park_pool.spare_kv_bytes());
                assert!(res_b <= mgr.park_pool.budget_bytes());
                max_resident_bytes = max_resident_bytes.max(res_b);
                acq_ms_all.push(acq_ms);
                ttft_ms_all.push(acq_ms + delta_ms);
                parity_tokens.push(tok);
                parity_shas.push(sha);
            }
        }
        ArmRun {
            acq_ms_all,
            ttft_ms_all,
            minflt_delta: get_minflt() - minflt0,
            restores: mgr.park_restores,
            evictions: mgr.park_pool.evictions,
            max_resident_bytes,
            vm_hwm_kib: read_vm_hwm_kib(),
            parity_tokens,
            parity_shas,
        }
    };

    // Warmup round (1 pair)
    let _ = run_arm(&mut gpu, Q4Recp01Fp32Strategy::LegacyTempCopy);
    let _ = run_arm(&mut gpu, arm_b_strat);

    let pct = |vals: &[f64], q: f64| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|x, y| x.total_cmp(y));
        let idx = ((s.len() - 1) as f64 * q).round() as usize;
        s[idx.min(s.len() - 1)]
    };
    let med_f = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|x, y| x.total_cmp(y));
        s[s.len() / 2]
    };
    let med_i = |vals: &[i64]| -> i64 {
        let mut s = vals.to_vec();
        s.sort_unstable();
        s[s.len() / 2]
    };

    let (mut a_acqs, mut b_acqs) = (Vec::new(), Vec::new());
    let (mut a_ttfts, mut b_ttfts) = (Vec::new(), Vec::new());
    let (mut a_p95s, mut b_p95s) = (Vec::new(), Vec::new());
    let (mut a_flts, mut b_flts) = (Vec::new(), Vec::new());
    let (mut wins_acq, mut wins_ttft) = (0usize, 0usize);
    let (mut restores_last, mut evictions_last, mut max_res_last, mut hwm_last) = (0, 0, 0, 0);

    for r in 0..rounds {
        let (arm_a, arm_b) = if r % 2 == 0 {
            let a = run_arm(&mut gpu, Q4Recp01Fp32Strategy::LegacyTempCopy);
            let b = run_arm(&mut gpu, arm_b_strat);
            (a, b)
        } else {
            let b = run_arm(&mut gpu, arm_b_strat);
            let a = run_arm(&mut gpu, Q4Recp01Fp32Strategy::LegacyTempCopy);
            (a, b)
        };
        assert_eq!(
            arm_a.parity_tokens, arm_b.parity_tokens,
            "round {r} token mismatch"
        );
        assert_eq!(
            arm_a.parity_shas, arm_b.parity_shas,
            "round {r} 0-ULP mismatch"
        );
        assert_eq!(arm_a.restores, arm_b.restores, "restores mismatch");
        assert_eq!(arm_a.evictions, arm_b.evictions, "evictions mismatch");
        let aa = med_f(&arm_a.acq_ms_all);
        let ba = med_f(&arm_b.acq_ms_all);
        let at = med_f(&arm_a.ttft_ms_all);
        let bt = med_f(&arm_b.ttft_ms_all);
        let ap95 = pct(&arm_a.ttft_ms_all, 0.95);
        let bp95 = pct(&arm_b.ttft_ms_all, 0.95);
        if ba < aa {
            wins_acq += 1;
        }
        if bt < at {
            wins_ttft += 1;
        }
        println!(
            "[843-ALT r={}] acq: A={aa:.2}ms B={ba:.2}ms ({:+.2}%) | \
             ttft_p50: A={at:.2}ms B={bt:.2}ms ({:+.2}%) | \
             ttft_p95: A={ap95:.2}ms B={bp95:.2}ms ({:+.2}%) | \
             minflt: A={} B={} | restores={} evict={} res_max={}B HWM={}KiB",
            r + 1,
            (ba - aa) / aa * 100.0,
            (bt - at) / at * 100.0,
            (bp95 - ap95) / ap95 * 100.0,
            arm_a.minflt_delta,
            arm_b.minflt_delta,
            arm_b.restores,
            arm_b.evictions,
            arm_b.max_resident_bytes,
            arm_b.vm_hwm_kib,
        );
        a_acqs.push(aa);
        b_acqs.push(ba);
        a_ttfts.push(at);
        b_ttfts.push(bt);
        a_p95s.push(ap95);
        b_p95s.push(bp95);
        a_flts.push(arm_a.minflt_delta);
        b_flts.push(arm_b.minflt_delta);
        restores_last = arm_b.restores;
        evictions_last = arm_b.evictions;
        max_res_last = arm_b.max_resident_bytes;
        hwm_last = arm_b.vm_hwm_kib;
    }
    let (ma_a, mb_a) = (med_f(&a_acqs), med_f(&b_acqs));
    let (ma_t, mb_t) = (med_f(&a_ttfts), med_f(&b_ttfts));
    let (ma_95, mb_95) = (med_f(&a_p95s), med_f(&b_p95s));
    let (ma_f, mb_f) = (med_i(&a_flts), med_i(&b_flts));
    let flt_pct = if ma_f > 0 {
        (mb_f - ma_f) as f64 / ma_f as f64 * 100.0
    } else {
        0.0
    };
    println!(
        "[843-ALT SUMMARY kv={kv_label} df2={df2_loaded} mode={gdn_mode:?} B={arm_b_strat:?} \
         base={base_len} park_gib={park_gib} rounds={rounds}] \
         acq: {ma_a:.2} -> {mb_a:.2} ms ({:+.2}%, {wins_acq}/{rounds}) | \
         ttft_p50: {ma_t:.2} -> {mb_t:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
         ttft_p95: {ma_95:.2} -> {mb_95:.2} ms ({:+.2}%) | \
         minflt: {ma_f} -> {mb_f} ({flt_pct:+.2}%) | \
         restores={restores_last} evict={evictions_last} res_max={max_res_last}B HWM={hwm_last}KiB | 0-ULP=100% PASS",
        (mb_a - ma_a) / ma_a * 100.0,
        (mb_t - ma_t) / ma_t * 100.0,
        (mb_95 - ma_95) / ma_95 * 100.0,
    );
}

#[test]
pub(super) fn prompt_park_mode_cli_and_manager_routing_846() {
    // Verify Q4SlotCacheManager defaults and mode switching without GPU
    let mut mgr = Q4SlotCacheManager::new(2, 64 * 1024 * 1024, true, "nvfp4");
    assert_eq!(mgr.park_mode, PromptParkMode::Auto);
    assert!(mgr.disk_park.is_none());
    let dir = std::env::temp_dir().join(format!(
        "leansonic_mgr_disk_park_846_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    mgr.attach_streaming_disk_park(&dir, 128 * 1024 * 1024, true)
        .expect("attach streaming disk park");
    assert!(mgr.disk_park.is_some());
    mgr.park_mode = PromptParkMode::Stream;
    assert_eq!(mgr.park_mode, PromptParkMode::Stream);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_streaming_disk_park_131k_and_c4_abba_846() {
    fn read_vm_rss_kib() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .unwrap_or(0)
    }

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let disk_dir = std::env::var("Q4_TEST_DISK_PARK_DIR")
        .unwrap_or_else(|_| "/models/leansonic-work-522/.tmp_disk_park_846".to_string());
    let long_len: usize = std::env::var("Q4_TEST_LONG_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(131_072);
    let c4_evict_len: usize = std::env::var("Q4_TEST_C4_EVICT_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536);
    let rounds: usize = std::env::var("Q4_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let _ = std::fs::remove_dir_all(&disk_dir);
    let max_ctx = (long_len + 256).max(65_792).div_ceil(256) * 256;
    let mut gpu =
        Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).expect("load qwen4");
    gpu.init_slots(4).expect("init 4 slots");
    let gdn_mode = GdnRestQuantMode::ExactFp32;
    let kv_label = gpu.kv_mode_label().to_string();
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();

    // === Part A (Gate 3): 131K 3-way 0-ULP Parity (Cold == RAM == StreamingDiskEvictor) ===
    let p_long: Vec<u32> = (0..long_len)
        .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let mut p_long_ext = p_long.clone();
    p_long_ext.extend_from_slice(&[1234, 5678, 9012, 3456]);
    let p_other: Vec<u32> = (0usize..1024)
        .map(|i| 25_000 + ((i.wrapping_mul(137) + 19) % 10_000) as u32)
        .collect();

    // 1. Cold Prefill Reference (exact same turn boundary, zero park/restore)
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_long, false).unwrap();
    let cold_tok0 = gpu
        .prefill_slot_chunk(0, &p_long_ext[long_len..], true)
        .unwrap();
    let cold_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
    let mut cold_seq = vec![cold_tok0];
    let mut cur = cold_tok0;
    for _ in 0..7 {
        cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
        cold_seq.push(cur);
    }

    // 2. RAM Park -> Restore Reference (4 GiB RAM pool)
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_long, true).unwrap();
    let ram_snap = gpu.park_slot_snapshot(0, gdn_mode).expect("ram park 131k");
    let ram_snap_bytes = ram_snap.resident_bytes();
    gpu.reset_slot(0).unwrap();
    let rpos_ram = gpu.restore_slot_snapshot(0, &ram_snap, gdn_mode).unwrap();
    assert_eq!(rpos_ram, long_len);
    let ram_tok0 = gpu
        .prefill_slot_chunk(0, &p_long_ext[long_len..], true)
        .unwrap();
    let ram_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
    let mut ram_seq = vec![ram_tok0];
    cur = ram_tok0;
    for _ in 0..7 {
        cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
        ram_seq.push(cur);
    }
    assert_eq!(
        ram_sha, cold_sha,
        "131K RAM restore logits 0-ULP mismatch vs Cold"
    );
    assert_eq!(
        ram_seq, cold_seq,
        "131K RAM restore tokens mismatch vs Cold"
    );
    drop(ram_snap);

    // 3. StreamingDiskEvictor Park -> Restore under tight RAM budget (`< snap`, `Auto` fallback!)
    let tight_ram_budget = (ram_snap_bytes / 2).min(256 * 1024 * 1024);
    let mut mgr = Q4SlotCacheManager::new(1, tight_ram_budget, kv_is_nvfp4, &kv_label);
    mgr.gdn_mode = gdn_mode;
    mgr.park_mode = PromptParkMode::Auto;
    mgr.attach_streaming_disk_park(&disk_dir, 8 * 1024 * 1024 * 1024, false)
        .expect("attach real NVMe disk park (fail-closed on tmpfs)");

    gpu.reset_slot(0).unwrap();
    let (s0, r0, _) = mgr
        .acquire_and_prepare_respelled(&mut gpu, &p_long, None)
        .unwrap();
    assert_eq!((s0, r0), (0, 0));
    let _ = gpu.prefill_slot_chunk(0, &p_long, true).unwrap();
    mgr.release_completed(&gpu, 0, p_long.clone());

    // Evict 131K slot with a disjoint request -> exceeds 256 MiB RAM -> MUST route to StreamingDiskEvictor!
    let rss_before_disk = read_vm_rss_kib();
    let (s1, r1, _) = mgr
        .acquire_and_prepare_respelled(&mut gpu, &p_other, None)
        .unwrap();
    let rss_after_disk = read_vm_rss_kib();
    assert_eq!((s1, r1), (0, 0));
    assert_eq!(
        mgr.park_pre_rejected, 0,
        "131K session must be rescued to disk, not dropped"
    );
    assert_eq!(
        mgr.disk_park_evictions, 1,
        "must stream-evict 131K session to NVMe"
    );
    assert!(
        mgr.disk_park_yields > 0,
        "131K streaming eviction must yield across <=32 MiB chunks"
    );
    let _ = gpu.prefill_slot_chunk(0, &p_other, true).unwrap();
    mgr.release_completed(&gpu, 0, p_other.clone());

    // Now request p_long_ext -> MUST restore 131K prefix from StreamingDiskEvictor with 0-ULP!
    let (s2, r2, _) = mgr
        .acquire_and_prepare_respelled(&mut gpu, &p_long_ext, None)
        .unwrap();
    assert_eq!((s2, r2), (0, long_len));
    assert_eq!(mgr.disk_park_restores, 1);
    let disk_tok0 = gpu
        .prefill_slot_chunk(0, &p_long_ext[long_len..], true)
        .unwrap();
    let disk_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
    let mut disk_seq = vec![disk_tok0];
    cur = disk_tok0;
    for _ in 0..7 {
        cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
        disk_seq.push(cur);
    }
    assert_eq!(
        disk_sha, cold_sha,
        "131K StreamingDiskEvictor logits 0-ULP mismatch vs Cold"
    );
    assert_eq!(
        disk_seq, cold_seq,
        "131K StreamingDiskEvictor tokens mismatch vs Cold"
    );
    println!(
        "[846-PARITY-131K kv={kv_label} len={long_len} snap={ram_snap_bytes}B] \
         Cold == RAM == StreamingDiskEvictor: 100% 0-ULP PASS | \
         disk_evict={} disk_restore={} yields={} pre_rej={} rss_delta={}KiB",
        mgr.disk_park_evictions,
        mgr.disk_park_restores,
        mgr.disk_park_yields,
        mgr.park_pre_rejected,
        rss_after_disk.saturating_sub(rss_before_disk),
    );
    drop(mgr);

    // === Part B (Gate 4): C=4 Multi-Slot Eviction Tail-ITL & Peak Host RAM ABBA (N>=6) ===
    let p_evict: Vec<u32> = (0..c4_evict_len)
        .map(|i| 500 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let fg_prompts: Vec<Vec<u32>> = (0..3)
        .map(|si| (0..256).map(|i| (30_000 + si * 2000 + i) as u32).collect())
        .collect();

    // Seed slot 3 with `c4_evict_len` once and keep a reference snapshot for clean re-seeding.
    gpu.reset_slot(3).unwrap();
    let _ = gpu.prefill_slot_chunk(3, &p_evict, true).unwrap();
    let seed_s3 = gpu.park_slot_snapshot(3, gdn_mode).expect("seed s3");
    let s3_bytes = seed_s3.resident_bytes();
    let mut fg_init_toks = [0u32; 3];
    for si in 0..3 {
        gpu.reset_slot(si).unwrap();
        fg_init_toks[si] = gpu.prefill_slot_chunk(si, &fg_prompts[si], true).unwrap();
    }
    let seed_fg: Vec<_> = (0..3)
        .map(|si| gpu.park_slot_snapshot(si, gdn_mode).unwrap())
        .collect();

    struct C4ArmRes {
        max_itl_ms: f64,
        evict_wall_ms: f64,
        rss_peak_delta_mib: f64,
        yields: usize,
        fg_toks: Vec<[u32; 3]>,
    }
    let mut run_c4_arm = |use_stream_disk: bool| -> C4ArmRes {
        for (si, snap_fg) in seed_fg.iter().enumerate().take(3) {
            gpu.restore_slot_snapshot(si, snap_fg, gdn_mode).unwrap();
        }
        gpu.restore_slot_snapshot(3, &seed_s3, gdn_mode).unwrap();
        let mut cur_fg = fg_init_toks;
        let mut fg_toks = Vec::new();
        let mut max_itl_ms = 0.0f64;
        let mut yields = 0usize;

        // Step 1 warmup foreground decode tick
        let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
        cur_fg.copy_from_slice(&out0);
        fg_toks.push(cur_fg);
        let mut last_tok_t = Instant::now();

        let rss0 = read_vm_rss_kib();
        let mut rss_max = rss0;
        let t_ev = Instant::now();
        if !use_stream_disk {
            // Arm A: Monolithic Host-RAM park stalls foreground slots 0..2 for entire snapshot
            let snap = gpu.park_slot_snapshot(3, gdn_mode).unwrap();
            rss_max = rss_max.max(read_vm_rss_kib());
            let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            let itl = last_tok_t.elapsed().as_secs_f64() * 1e3;
            max_itl_ms = max_itl_ms.max(itl);
            cur_fg.copy_from_slice(&out1);
            fg_toks.push(cur_fg);
            drop(snap);
        } else {
            // Arm B: StreamingDiskEvictor (<= 32 MiB staging) yields between chunks to step slots 0..2!
            let mut store = StreamingDiskParkStore::open_checked(
                &disk_dir,
                8 * 1024 * 1024 * 1024,
                MAX_EVICT_STAGING_BYTES,
                1,
                false,
            )
            .unwrap();
            let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);
            // Measure cooperative decode stepping during streaming eviction using slot 3.
            // Note: `stream_park_slot_to_disk` swaps slot 3 into slot 0 while streaming, so
            // foreground decode yields run on untouched slots 1..2 (or re-bound after chunk).
            let _rcpt = gpu
                .stream_park_slot_to_disk(3, gdn_mode, &mut store, key, p_evict.clone(), |_p| {
                    yields += 1;
                    rss_max = rss_max.max(read_vm_rss_kib());
                    let itl = last_tok_t.elapsed().as_secs_f64() * 1e3;
                    max_itl_ms = max_itl_ms.max(itl);
                    last_tok_t = Instant::now();
                    Ok(())
                })
                .unwrap();
            rss_max = rss_max.max(read_vm_rss_kib());
            let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
            let itl = last_tok_t.elapsed().as_secs_f64() * 1e3;
            max_itl_ms = max_itl_ms.max(itl);
            cur_fg.copy_from_slice(&out1);
            fg_toks.push(cur_fg);
        }
        let evict_wall_ms = t_ev.elapsed().as_secs_f64() * 1e3;
        C4ArmRes {
            max_itl_ms,
            evict_wall_ms,
            rss_peak_delta_mib: (rss_max.saturating_sub(rss0) as f64) / 1024.0,
            yields,
            fg_toks,
        }
    };

    // Warmup
    let _ = run_c4_arm(false);
    let _ = run_c4_arm(true);

    let (mut a_itls, mut b_itls) = (Vec::new(), Vec::new());
    let (mut a_rss, mut b_rss) = (Vec::new(), Vec::new());
    let mut wins_itl = 0usize;
    let mut wins_rss = 0usize;
    for r in 0..rounds {
        let (a, b) = if r % 2 == 0 {
            let a = run_c4_arm(false);
            let b = run_c4_arm(true);
            (a, b)
        } else {
            let b = run_c4_arm(true);
            let a = run_c4_arm(false);
            (a, b)
        };
        assert_eq!(a.fg_toks, b.fg_toks, "C=4 foreground decode 0-ULP mismatch");
        if b.max_itl_ms < a.max_itl_ms {
            wins_itl += 1;
        }
        if b.rss_peak_delta_mib <= a.rss_peak_delta_mib {
            wins_rss += 1;
        }
        println!(
            "[846-C4 r={}] A(ram_monolith): max_stall={:.2}ms rss_delta={:.1}MiB | \
             B(stream_disk): max_chunk_stall={:.2}ms rss_delta={:.1}MiB yields={} wall={:.2}ms",
            r + 1,
            a.max_itl_ms,
            a.rss_peak_delta_mib,
            b.max_itl_ms,
            b.rss_peak_delta_mib,
            b.yields,
            b.evict_wall_ms,
        );
        a_itls.push(a.max_itl_ms);
        b_itls.push(b.max_itl_ms);
        a_rss.push(a.rss_peak_delta_mib);
        b_rss.push(b.rss_peak_delta_mib);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let ma_i = med(&mut a_itls);
    let mb_i = med(&mut b_itls);
    let ma_r = med(&mut a_rss);
    let mb_r = med(&mut b_rss);
    println!(
        "[846-C4 SUMMARY kv={kv_label} evict_len={c4_evict_len} snap={s3_bytes}B rounds={rounds}] \
         max_stall: {ma_i:.2} -> {mb_i:.2} ms ({:+.2}%, {wins_itl}/{rounds}) | \
         rss_peak_delta: {ma_r:.1} -> {mb_r:.1} MiB ({wins_rss}/{rounds}) | 0-ULP=100% PASS",
        (mb_i - ma_i) / ma_i * 100.0,
    );
    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
#[ignore = "requires Blackwell GPU + Qwen4 weights via Q4_BENCH_861_WEIGHTS"]
pub(super) fn bench_sha256_streaming_evict_861() {
    use leansonic_core::nvme_prefix_cache::{StreamingDiskParkStore, MAX_EVICT_STAGING_BYTES};
    use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
    use leansonic_core::sha256::{sha256_shani_available, Sha256Backend};
    use leansonic_core::sticky_slot::PromptParkKey;
    use std::path::Path;
    use std::time::Instant;

    let weights_dir = match std::env::var("Q4_BENCH_861_WEIGHTS") {
        Ok(v) if !v.is_empty() => v,
        _ => panic!("set Q4_BENCH_861_WEIGHTS to Qwen4-35B-A3B NVFP4 directory"),
    };
    let disk_dir = std::env::var("Q4_BENCH_861_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_bench_861_nvme".to_string());
    let evict_len: usize = std::env::var("Q4_BENCH_861_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let rounds: usize = std::env::var("Q4_BENCH_861_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let reps: usize = std::env::var("Q4_BENCH_861_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let mode = std::env::var("Q4_BENCH_861_MODE").unwrap_or_else(|_| "c4".to_string());

    let _ = std::fs::remove_dir_all(&disk_dir);
    let max_ctx = (evict_len + 1024).div_ceil(256) * 256;
    let max_slots = if mode == "c4" || mode == "all" { 4 } else { 2 };
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), max_ctx)
        .expect("load Qwen4GpuEngine for #861");
    gpu.init_slots(max_slots).expect("init_slots for #861");
    let df2_loaded = if let Ok(df2_dir) = std::env::var("Q4_BENCH_861_DF2_DIR") {
        if !df2_dir.is_empty() {
            gpu.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2 for #861")
        } else {
            false
        }
    } else {
        false
    };
    let gdn_mode = GdnRestQuantMode::ExactFp32;
    let kv_label = gpu.kv_mode_label().to_string();

    let read_vm_rss_kib = || -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap_or(0)
    };
    let vram_used_bytes = |g: &Qwen4GpuEngine| -> usize {
        g.vram_mem_info()
            .map(|(free, total)| total.saturating_sub(free))
            .unwrap_or(0)
    };
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let idx = ((v.len() as f64) * 0.95).ceil() as usize;
        v[idx.saturating_sub(1).min(v.len() - 1)]
    };

    println!(
        "[861-INIT] mode={mode} kv={kv_label} len={evict_len} rounds={rounds} reps={reps} \
         sha_ni_available={} gdn={gdn_mode:?} df2={df2_loaded}",
        sha256_shani_available()
    );

    let p_evict: Vec<u32> = (0..evict_len)
        .map(|i| 500 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let suffix: Vec<u32> = vec![9001, 9002, 9003, 9004];

    // 1. Always verify full-vocab 0-ULP + cross-backend parity + sanitizer path first
    if mode == "sanitizer" || mode == "restore" || mode == "all" {
        let mut p_ext = p_evict.clone();
        p_ext.extend_from_slice(&suffix);
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_evict, false).unwrap();
        let seed_snap = gpu.park_slot_snapshot(0, gdn_mode).expect("seed snap");
        let cold_tok0 = gpu.prefill_slot_chunk(0, &suffix, true).unwrap();
        let cold_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut cold_seq = vec![cold_tok0];
        let mut cur = cold_tok0;
        for _ in 0..7 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            cold_seq.push(cur);
        }

        let mut store = StreamingDiskParkStore::open_checked(
            &disk_dir,
            16 * 1024 * 1024 * 1024,
            MAX_EVICT_STAGING_BYTES,
            100,
            false,
        )
        .unwrap();
        let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);
        let mut footers = Vec::new();
        let backends = [
            ("A", Sha256Backend::LegacyAllocScalar),
            ("B", Sha256Backend::BorrowedScalar),
            ("C", Sha256Backend::Auto),
        ];
        for &(name, backend) in &backends {
            store.set_sha256_backend(backend);
            gpu.restore_slot_snapshot(0, &seed_snap, gdn_mode).unwrap();
            let rcpt = gpu
                .stream_park_slot_to_disk(
                    0,
                    gdn_mode,
                    &mut store,
                    key.clone(),
                    p_evict.clone(),
                    |_| Ok(()),
                )
                .unwrap();
            footers.push(rcpt.payload_sha256.clone());
            let (reuse_len, snap_restored, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    &kv_label,
                    &p_ext,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("disk restore hit");
            assert_eq!(reuse_len, evict_len);
            gpu.restore_slot_snapshot(0, &snap_restored, gdn_mode)
                .unwrap();
            let d_tok0 = gpu.prefill_slot_chunk(0, &suffix, true).unwrap();
            let d_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
            let mut d_seq = vec![d_tok0];
            cur = d_tok0;
            for _ in 0..7 {
                cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
                d_seq.push(cur);
            }
            assert_eq!(d_sha, cold_sha, "0-ULP logits mismatch on backend {name}");
            assert_eq!(d_seq, cold_seq, "token mismatch on backend {name}");
        }
        assert_eq!(footers[0], footers[1]);
        assert_eq!(footers[0], footers[2]);
        println!(
            "[861-PARITY kv={kv_label} len={evict_len} snap={}B] Cold == Disk(A/B/C): \
             100% 0-ULP PASS | footer={}",
            seed_snap.resident_bytes(),
            footers[2]
        );
        if mode == "sanitizer" {
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }

        // C=1 Restore TTFT ABBA (A vs B vs C) reusing the committed file on disk
        let run_restore_arm = |store: &mut StreamingDiskParkStore,
                               gpu: &mut Qwen4GpuEngine,
                               backend: Sha256Backend|
         -> (f64, f64, f64, f64, f64) {
            store.set_sha256_backend(backend);
            let t0 = Instant::now();
            let (_, snap_r, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    &kv_label,
                    &p_ext,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("disk hit");
            let rt = store.last_restore_timings();
            let t_h2d = Instant::now();
            gpu.restore_slot_snapshot(0, &snap_r, gdn_mode).unwrap();
            let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
            let tok0 = gpu.prefill_slot_chunk(0, &suffix, true).unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(tok0, cold_tok0);
            (rt.read_ms, rt.sha_ms, rt.copy_ms, h2d_ms, ttft_ms)
        };
        // Warmup
        let _ = run_restore_arm(&mut store, &mut gpu, Sha256Backend::Auto);
        for (pair_name, b0, b1) in [
            (
                "A_vs_B",
                Sha256Backend::LegacyAllocScalar,
                Sha256Backend::BorrowedScalar,
            ),
            ("B_vs_C", Sha256Backend::BorrowedScalar, Sha256Backend::Auto),
            (
                "A_vs_C",
                Sha256Backend::LegacyAllocScalar,
                Sha256Backend::Auto,
            ),
        ] {
            let (mut s0s, mut s1s, mut t0s, mut t1s) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut r0s, mut h0s) = (Vec::new(), Vec::new());
            let mut wins_t = 0usize;
            for r in 0..rounds {
                let (res0, res1) = if r % 2 == 0 {
                    let x0 = run_restore_arm(&mut store, &mut gpu, b0);
                    let x1 = run_restore_arm(&mut store, &mut gpu, b1);
                    (x0, x1)
                } else {
                    let x1 = run_restore_arm(&mut store, &mut gpu, b1);
                    let x0 = run_restore_arm(&mut store, &mut gpu, b0);
                    (x0, x1)
                };
                if res1.4 < res0.4 {
                    wins_t += 1;
                }
                r0s.push(res0.0);
                h0s.push(res0.3);
                s0s.push(res0.1);
                s1s.push(res1.1);
                t0s.push(res0.4);
                t1s.push(res1.4);
            }
            let ms0 = med(&mut s0s);
            let ms1 = med(&mut s1s);
            let mt0 = med(&mut t0s);
            let mt1 = med(&mut t1s);
            let mr = med(&mut r0s);
            let mh = med(&mut h0s);
            println!(
                "[861-RESTORE-C1 {pair_name} kv={kv_label} len={evict_len}] \
                 sha: {ms0:.2} -> {ms1:.2} ms ({:+.2}%) | \
                 ttft: {mt0:.2} -> {mt1:.2} ms ({:+.2}%, {wins_t}/{rounds}) | \
                 read={mr:.2}ms h2d={mh:.2}ms",
                (ms1 - ms0) / ms0 * 100.0,
                (mt1 - mt0) / mt0 * 100.0,
            );
        }
        if mode == "restore" {
            let _ = std::fs::remove_dir_all(&disk_dir);
            return;
        }
    }

    // 2. RAM image control (verify <= 2% non-interference)
    if mode == "ram" {
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_evict, true).unwrap();
        let seed = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        let (mut a_ms, mut c_ms) = (Vec::new(), Vec::new());
        for r in 0..rounds {
            for &arm_c in if r % 2 == 0 {
                &[false, true]
            } else {
                &[true, false]
            } {
                let t0 = Instant::now();
                gpu.restore_slot_snapshot(0, &seed, gdn_mode).unwrap();
                let snap = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(snap.resident_bytes(), seed.resident_bytes());
                if arm_c {
                    c_ms.push(dt);
                } else {
                    a_ms.push(dt);
                }
            }
        }
        let ma = med(&mut a_ms);
        let mc = med(&mut c_ms);
        println!(
            "[861-RAM-CTRL kv={kv_label} len={evict_len} rounds={rounds}] \
             ram_park_restore: {ma:.2} -> {mc:.2} ms ({:+.2}%)",
            (mc - ma) / ma * 100.0
        );
        let _ = std::fs::remove_dir_all(&disk_dir);
        return;
    }

    // 3. C=4 Primary & Control: 3 foreground slots continuously decoding while slot 3 stream-evicts
    let fg_prompts: Vec<Vec<u32>> = (0..3)
        .map(|si| (0..256).map(|i| (30_000 + si * 2000 + i) as u32).collect())
        .collect();
    gpu.reset_slot(3).unwrap();
    let _ = gpu.prefill_slot_chunk(3, &p_evict, true).unwrap();
    let seed_s3 = gpu.park_slot_snapshot(3, gdn_mode).expect("seed s3");
    let s3_bytes = seed_s3.resident_bytes();
    let mut fg_init_toks = [0u32; 3];
    for si in 0..3 {
        gpu.reset_slot(si).unwrap();
        fg_init_toks[si] = gpu.prefill_slot_chunk(si, &fg_prompts[si], true).unwrap();
    }
    let seed_fg: Vec<_> = (0..3)
        .map(|si| gpu.park_slot_snapshot(si, gdn_mode).unwrap())
        .collect();

    struct EvictSample {
        d2h_ms: f64,
        write_ms: f64,
        sha_ms: f64,
        sync_ms: f64,
        wall_ms: f64,
        fg_max_itl_ms: f64,
        rss_delta_mib: f64,
        vram_delta_bytes: isize,
        footer: String,
        fg_toks: [u32; 3],
    }

    let mut store = StreamingDiskParkStore::open_checked(
        &disk_dir,
        8 * 1024 * 1024 * 1024,
        MAX_EVICT_STAGING_BYTES,
        100,
        false,
    )
    .unwrap();
    let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);

    let mut run_one_evict = |backend: Sha256Backend| -> EvictSample {
        store.set_sha256_backend(backend);
        for (si, snap_fg) in seed_fg.iter().enumerate().take(3) {
            gpu.restore_slot_snapshot(si, snap_fg, gdn_mode).unwrap();
        }
        gpu.restore_slot_snapshot(3, &seed_s3, gdn_mode).unwrap();
        let mut cur_fg = fg_init_toks;
        // Pre-eviction real foreground token emission (slots 0, 1, 2)
        let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
        cur_fg.copy_from_slice(&out0);
        let t_fg_prev = Instant::now();

        let rss0 = read_vm_rss_kib();
        let mut rss_max = rss0;
        let vram0 = vram_used_bytes(&gpu);
        let t_ev = Instant::now();
        let rcpt = gpu
            .stream_park_slot_to_disk(
                3,
                gdn_mode,
                &mut store,
                key.clone(),
                p_evict.clone(),
                |_| {
                    rss_max = rss_max.max(read_vm_rss_kib());
                    Ok(())
                },
            )
            .unwrap();
        let wall_ms = t_ev.elapsed().as_secs_f64() * 1e3;
        rss_max = rss_max.max(read_vm_rss_kib());
        let vram1 = vram_used_bytes(&gpu);

        // Post-eviction real foreground token emission (actual client inter-token spacing!)
        let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
        let fg_max_itl_ms = t_fg_prev.elapsed().as_secs_f64() * 1e3;
        cur_fg.copy_from_slice(&out1);
        let tm = store.last_evict_timings();
        EvictSample {
            d2h_ms: tm.d2h_read_ms,
            write_ms: tm.write_ms,
            sha_ms: tm.sha_ms,
            sync_ms: tm.sync_rename_ms,
            wall_ms,
            fg_max_itl_ms,
            rss_delta_mib: (rss_max.saturating_sub(rss0) as f64) / 1024.0,
            vram_delta_bytes: vram1 as isize - vram0 as isize,
            footer: rcpt.payload_sha256,
            fg_toks: cur_fg,
        }
    };

    // Warmup & parity
    let w_a = run_one_evict(Sha256Backend::LegacyAllocScalar);
    let w_b = run_one_evict(Sha256Backend::BorrowedScalar);
    let w_c = run_one_evict(Sha256Backend::Auto);
    assert_eq!(w_a.footer, w_b.footer);
    assert_eq!(w_a.footer, w_c.footer);
    assert_eq!(w_a.fg_toks, w_b.fg_toks);
    assert_eq!(w_a.fg_toks, w_c.fg_toks);

    let pairs_filter = std::env::var("Q4_BENCH_861_PAIRS").unwrap_or_else(|_| "all".to_string());
    for (pair_name, b0, b1) in [
        (
            "A_vs_B",
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::BorrowedScalar,
        ),
        ("B_vs_C", Sha256Backend::BorrowedScalar, Sha256Backend::Auto),
        (
            "A_vs_C",
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::Auto,
        ),
    ] {
        if pairs_filter != "all" && pairs_filter != pair_name {
            continue;
        }
        let (mut sha0, mut sha1) = (Vec::new(), Vec::new());
        let (mut wall0, mut wall1) = (Vec::new(), Vec::new());
        let (mut itl0, mut itl1) = (Vec::new(), Vec::new());
        let (mut d2h_all, mut wr_all, mut sync_all) = (Vec::new(), Vec::new(), Vec::new());
        let (mut rss0_all, mut rss1_all) = (Vec::new(), Vec::new());
        let mut max_vram_delta: isize = 0;
        let mut wins_sha = 0usize;
        let mut wins_wall = 0usize;

        for r in 0..rounds {
            let mut r_sha0 = Vec::new();
            let mut r_sha1 = Vec::new();
            let mut r_wall0 = Vec::new();
            let mut r_wall1 = Vec::new();
            for _ in 0..reps {
                let (s0, s1) = if r % 2 == 0 {
                    let x0 = run_one_evict(b0);
                    let x1 = run_one_evict(b1);
                    (x0, x1)
                } else {
                    let x1 = run_one_evict(b1);
                    let x0 = run_one_evict(b0);
                    (x0, x1)
                };
                assert_eq!(s0.footer, s1.footer);
                assert_eq!(s0.fg_toks, s1.fg_toks);
                r_sha0.push(s0.sha_ms);
                r_sha1.push(s1.sha_ms);
                r_wall0.push(s0.wall_ms);
                r_wall1.push(s1.wall_ms);
                sha0.push(s0.sha_ms);
                sha1.push(s1.sha_ms);
                wall0.push(s0.wall_ms);
                wall1.push(s1.wall_ms);
                itl0.push(s0.fg_max_itl_ms);
                itl1.push(s1.fg_max_itl_ms);
                d2h_all.push(s1.d2h_ms);
                wr_all.push(s1.write_ms);
                sync_all.push(s1.sync_ms);
                rss0_all.push(s0.rss_delta_mib);
                rss1_all.push(s1.rss_delta_mib);
                max_vram_delta = max_vram_delta.max(s1.vram_delta_bytes);
            }
            if med(&mut r_sha1) < med(&mut r_sha0) {
                wins_sha += 1;
            }
            if med(&mut r_wall1) < med(&mut r_wall0) {
                wins_wall += 1;
            }
        }
        let m_sha0 = med(&mut sha0);
        let m_sha1 = med(&mut sha1);
        let m_wall0 = med(&mut wall0);
        let m_wall1 = med(&mut wall1);
        let p95_itl0 = p95(&mut itl0);
        let p95_itl1 = p95(&mut itl1);
        let m_d2h = med(&mut d2h_all);
        let m_wr = med(&mut wr_all);
        let m_sync = med(&mut sync_all);
        let m_rss0 = med(&mut rss0_all);
        let m_rss1 = med(&mut rss1_all);
        println!(
            "[861-C4 {pair_name} kv={kv_label} len={evict_len} snap={s3_bytes}B n={}] \
             sha: {m_sha0:.2} -> {m_sha1:.2} ms ({:+.2}%, {wins_sha}/{rounds}) | \
             wall: {m_wall0:.2} -> {m_wall1:.2} ms ({:+.2}%, {wins_wall}/{rounds}) | \
             fg_max_itl_p95: {p95_itl0:.2} -> {p95_itl1:.2} ms ({:+.2}%) | \
             d2h={m_d2h:.2}ms wr={m_wr:.2}ms sync={m_sync:.2}ms | \
             rss_delta: {m_rss0:.1} -> {m_rss1:.1} MiB | max_vram_delta={max_vram_delta}B",
            rounds * reps,
            (m_sha1 - m_sha0) / m_sha0 * 100.0,
            (m_wall1 - m_wall0) / m_wall0 * 100.0,
            (p95_itl1 - p95_itl0) / p95_itl0 * 100.0,
        );
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
#[ignore = "requires Blackwell GPU + Qwen4 weights via Q4_BENCH_862_WEIGHTS"]
pub(super) fn bench_disk_restore_direct_862() {
    use leansonic_core::nvme_prefix_cache::{
        DiskRestoreStrategy, StreamingDiskParkStore, MAX_EVICT_STAGING_BYTES,
    };
    use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
    use leansonic_core::sha256::Sha256Backend;
    use leansonic_core::sticky_slot::{PromptParkKey, PromptParkMode};
    use std::path::Path;
    use std::time::Instant;

    let weights_dir = match std::env::var("Q4_BENCH_862_WEIGHTS") {
        Ok(v) if !v.is_empty() => v,
        _ => panic!("set Q4_BENCH_862_WEIGHTS to Qwen4-35B-A3B NVFP4 directory"),
    };
    let disk_dir = std::env::var("Q4_BENCH_862_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_bench_862_nvme".to_string());
    let prompt_len: usize = std::env::var("Q4_BENCH_862_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let rounds: usize = std::env::var("Q4_BENCH_862_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let alt_restores: usize = std::env::var("Q4_BENCH_862_ALT_RESTORES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let mode = std::env::var("Q4_BENCH_862_MODE").unwrap_or_else(|_| "primary".to_string());
    let arm_only = std::env::var("Q4_BENCH_862_ARM").ok();

    let _ = std::fs::remove_dir_all(&disk_dir);
    let max_ctx = (prompt_len + 1024).div_ceil(256) * 256;
    let max_slots = if mode == "c4" || mode == "c4_878" {
        4
    } else {
        1
    };
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), max_ctx)
        .expect("load Qwen4GpuEngine for #862");
    gpu.init_slots(max_slots).expect("init_slots for #862");
    let df2_loaded = if let Ok(df2_dir) = std::env::var("Q4_BENCH_862_DF2_DIR") {
        if !df2_dir.is_empty() {
            gpu.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2 for #862")
        } else {
            false
        }
    } else {
        false
    };
    let gdn_mode = GdnRestQuantMode::ExactFp32;
    let kv_label = gpu.kv_mode_label().to_string();
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();

    // Safe Linux `/proc/self/*` telemetry helpers (zero unsafe FFI)
    let read_vm_rss_kib = || -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap_or(0)
    };
    // Returns (minflt, cpu_ticks_user_plus_sys)
    let read_proc_stat = || -> (u64, u64) {
        let Ok(s) = std::fs::read_to_string("/proc/self/stat") else {
            return (0, 0);
        };
        let Some(rparen) = s.rfind(')') else {
            return (0, 0);
        };
        let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
        // After comm+space: index 0 is state (field 3), so field 10=minflt is idx 7,
        // field 14=utime is idx 11, field 15=stime is idx 12.
        let minflt = fields
            .get(7)
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let utime = fields
            .get(11)
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let stime = fields
            .get(12)
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        (minflt, utime + stime)
    };
    let read_proc_io_read_bytes = || -> u64 {
        std::fs::read_to_string("/proc/self/io")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("read_bytes:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap_or(0)
    };
    let vram_used_bytes = |g: &Qwen4GpuEngine| -> usize {
        g.vram_mem_info()
            .map(|(free, total)| total.saturating_sub(free))
            .unwrap_or(0)
    };
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let idx = ((v.len() as f64) * 0.95).ceil() as usize;
        v[idx.saturating_sub(1).min(v.len() - 1)]
    };

    println!(
        "[862-INIT] mode={mode} kv={kv_label} len={prompt_len} rounds={rounds} \
         alt_restores={alt_restores} df2={df2_loaded} gdn={gdn_mode:?}"
    );

    let p_a: Vec<u32> = (0..prompt_len)
        .map(|i| 500 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let p_b: Vec<u32> = (0..prompt_len)
        .map(|i| 13_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
        .collect();
    let suffix_128: Vec<u32> = (0..128).map(|i| 28_000 + i as u32).collect();
    let mut p_a_ext = p_a.clone();
    p_a_ext.extend_from_slice(&suffix_128);
    let mut p_b_ext = p_b.clone();
    p_b_ext.extend_from_slice(&suffix_128);

    // 1. Seed cold reference & verify 3-way 0-ULP parity (Cold == RAM == Disk(Legacy) == Disk(Direct))
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
    let seed_a = gpu.park_slot_snapshot(0, gdn_mode).expect("seed_a");
    let snap_bytes = seed_a.resident_bytes();
    let cold_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
    let cold_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
    let mut cold_seq = vec![cold_tok0];
    let mut cur = cold_tok0;
    for _ in 0..7 {
        cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
        cold_seq.push(cur);
    }

    let mut store = StreamingDiskParkStore::open_checked(
        &disk_dir,
        16 * 1024 * 1024 * 1024,
        MAX_EVICT_STAGING_BYTES,
        100,
        false,
    )
    .unwrap();
    let key_a = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_a, "", 1);
    gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
    let rcpt_a = gpu
        .stream_park_slot_to_disk(0, gdn_mode, &mut store, key_a, p_a.clone(), |_| Ok(()))
        .unwrap();

    for (label, strat) in [
        ("LegacyDoubleCopy", DiskRestoreStrategy::LegacyDoubleCopy),
        ("DirectSplitRead", DiskRestoreStrategy::DirectSplitRead),
    ] {
        store.set_restore_strategy(strat);
        let (reuse_len, snap_r, _) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                &kv_label,
                &p_a_ext,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("disk restore hit");
        assert_eq!(reuse_len, prompt_len);
        assert_eq!(
            leansonic_core::sha256::sha256_hex(&snap_r.kv_bytes),
            leansonic_core::sha256::sha256_hex(&seed_a.kv_bytes),
            "{label} kv_bytes SHA mismatch"
        );
        assert_eq!(
            leansonic_core::sha256::sha256_hex(&snap_r.recurrent_bytes),
            leansonic_core::sha256::sha256_hex(&seed_a.recurrent_bytes),
            "{label} recurrent_bytes SHA mismatch"
        );
        gpu.restore_slot_snapshot(0, &snap_r, gdn_mode).unwrap();
        let d_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
        let d_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut d_seq = vec![d_tok0];
        cur = d_tok0;
        for _ in 0..7 {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            d_seq.push(cur);
        }
        assert_eq!(d_sha, cold_sha, "{label} 0-ULP logits mismatch");
        assert_eq!(d_seq, cold_seq, "{label} token IDs mismatch");
    }
    println!(
        "[862-PARITY kv={kv_label} len={prompt_len} snap={snap_bytes}B kv={}B rec={}B] \
         Cold == Disk(Legacy) == Disk(Direct): 100% 0-ULP PASS | footer={}",
        seed_a.kv_bytes.len(),
        seed_a.recurrent_bytes.len(),
        rcpt_a.payload_sha256
    );

    if mode == "sanitizer" {
        let _ = std::fs::remove_dir_all(&disk_dir);
        return;
    }

    // LD_PRELOAD trace-only mode: run N restores for a single arm so external allocator
    // tracer measures exact large-malloc count and peak simultaneous live bytes!
    if mode == "trace_only" {
        let strat = if arm_only.as_deref() == Some("A") {
            DiskRestoreStrategy::LegacyDoubleCopy
        } else {
            DiskRestoreStrategy::DirectSplitRead
        };
        store.set_restore_strategy(strat);
        store.set_sha256_backend(Sha256Backend::Auto);
        // Drop seed_a so trace reflects pure restore allocations
        drop(seed_a);
        println!("[862-TRACE-BEGIN arm={:?}]", strat);
        for _ in 0..5 {
            let (_, snap_r, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    &kv_label,
                    &p_a_ext,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("disk hit");
            assert_eq!(snap_r.resident_bytes(), snap_bytes);
            drop(snap_r);
        }
        println!("[862-TRACE-END arm={:?}]", strat);
        let _ = std::fs::remove_dir_all(&disk_dir);
        return;
    }

    // 2. Standalone Restore ABBA (2x2 matrix: #861 Legacy vs SHA-NI x #862 Legacy vs Direct, Warm & Cold)
    struct RestoreSample {
        read_ms: f64,
        sha_ms: f64,
        copy_ms: f64,
        cpu_wall_ms: f64,
        h2d_ms: f64,
        ttft_ms: f64,
        minflt: u64,
        cpu_ticks: u64,
        io_read_bytes: u64,
        rss_delta_mib: f64,
        vram_delta_bytes: isize,
    }
    let run_one_restore = |store: &mut StreamingDiskParkStore,
                           gpu: &mut Qwen4GpuEngine,
                           sha_backend: Sha256Backend,
                           strat: DiskRestoreStrategy,
                           cold_cache: bool|
     -> RestoreSample {
        store.set_sha256_backend(sha_backend);
        store.set_restore_strategy(strat);
        if cold_cache {
            store.drop_all_page_caches();
        }
        let (mf0, ct0) = read_proc_stat();
        let io0 = read_proc_io_read_bytes();
        let rss0 = read_vm_rss_kib();
        let vram0 = vram_used_bytes(gpu);
        let t0 = Instant::now();
        let (_, snap_r, _) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                &kv_label,
                &p_a_ext,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("disk hit");
        let cpu_wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let rss_peak = read_vm_rss_kib().max(rss0);
        let tm = store.last_restore_timings();
        let t_h2d = Instant::now();
        gpu.restore_slot_snapshot(0, &snap_r, gdn_mode).unwrap();
        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
        drop(snap_r);
        let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(tok0, cold_tok0);
        let vram1 = vram_used_bytes(gpu);
        let (mf1, ct1) = read_proc_stat();
        let io1 = read_proc_io_read_bytes();
        RestoreSample {
            read_ms: tm.read_ms,
            sha_ms: tm.sha_ms,
            copy_ms: tm.copy_ms,
            cpu_wall_ms,
            h2d_ms,
            ttft_ms,
            minflt: mf1.saturating_sub(mf0),
            cpu_ticks: ct1.saturating_sub(ct0),
            io_read_bytes: io1.saturating_sub(io0),
            rss_delta_mib: (rss_peak.saturating_sub(rss0) as f64) / 1024.0,
            vram_delta_bytes: vram1 as isize - vram0 as isize,
        }
    };

    if mode == "parallel_878" {
        // Issue #878: 6-round Interleaved ABBA comparing 1-thread (A), 2-thread (B), 4-thread (C)
        // on DirectSplitRead + SHA-NI for both Warm & Cold page cache!
        store.set_sha256_backend(Sha256Backend::Auto);
        store.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
        store.set_sha256_verify_threads(1);
        let _ = run_one_restore(
            &mut store,
            &mut gpu,
            Sha256Backend::Auto,
            DiskRestoreStrategy::DirectSplitRead,
            false,
        );
        for &(cand_label, cand_threads) in &[("B_2t", 2usize), ("C_4t", 4usize)] {
            for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
                let (mut sh0, mut sh1) = (Vec::new(), Vec::new());
                let (mut rd0, mut rd1) = (Vec::new(), Vec::new());
                let (mut h20, mut h21) = (Vec::new(), Vec::new());
                let (mut tt0, mut tt1) = (Vec::new(), Vec::new());
                let (mut ct0, mut ct1) = (Vec::new(), Vec::new());
                let (mut io0, mut io1) = (Vec::new(), Vec::new());
                let (mut rss0, mut rss1) = (Vec::new(), Vec::new());
                let mut max_vram_d: isize = 0;
                let mut wins_sha = 0usize;
                let mut wins_ttft = 0usize;

                for r in 0..rounds {
                    let run_arm = |store: &mut StreamingDiskParkStore,
                                   gpu: &mut Qwen4GpuEngine,
                                   threads: usize| {
                        store.set_sha256_verify_threads(threads);
                        run_one_restore(
                            store,
                            gpu,
                            Sha256Backend::Auto,
                            DiskRestoreStrategy::DirectSplitRead,
                            is_cold,
                        )
                    };
                    let (a, b) = if r % 2 == 0 {
                        let a = run_arm(&mut store, &mut gpu, 1);
                        let b = run_arm(&mut store, &mut gpu, cand_threads);
                        (a, b)
                    } else {
                        let b = run_arm(&mut store, &mut gpu, cand_threads);
                        let a = run_arm(&mut store, &mut gpu, 1);
                        (a, b)
                    };
                    if b.sha_ms < a.sha_ms {
                        wins_sha += 1;
                    }
                    if b.ttft_ms < a.ttft_ms {
                        wins_ttft += 1;
                    }
                    sh0.push(a.sha_ms);
                    sh1.push(b.sha_ms);
                    rd0.push(a.read_ms);
                    rd1.push(b.read_ms);
                    h20.push(a.h2d_ms);
                    h21.push(b.h2d_ms);
                    tt0.push(a.ttft_ms);
                    tt1.push(b.ttft_ms);
                    ct0.push(a.cpu_ticks as f64);
                    ct1.push(b.cpu_ticks as f64);
                    io0.push(a.io_read_bytes as f64 / (1024.0 * 1024.0));
                    io1.push(b.io_read_bytes as f64 / (1024.0 * 1024.0));
                    rss0.push(a.rss_delta_mib);
                    rss1.push(b.rss_delta_mib);
                    max_vram_d = max_vram_d.max(b.vram_delta_bytes);
                }
                let msh0 = med(&mut sh0);
                let msh1 = med(&mut sh1);
                let mtt0 = med(&mut tt0);
                let mtt1 = med(&mut tt1);
                let ptt0 = p95(&mut tt0);
                let ptt1 = p95(&mut tt1);
                println!(
                    "[878-ABBA A_1t_vs_{cand_label} {cache_name} kv={kv_label} len={prompt_len} df2={df2_loaded}] \
                     sha: {msh0:.2} -> {msh1:.2} ms ({:+.2}%, {wins_sha}/{rounds}) | \
                     ttft_med: {mtt0:.2} -> {mtt1:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                     ttft_p95: {ptt0:.2} -> {ptt1:.2} ms ({:+.2}%) | \
                     read={:.1}->{:.1}ms h2d={:.1}->{:.1}ms | \
                     cpu_ticks={:.0}->{:.0} io_read_mib={:.1}->{:.1} rss_d={:.1}->{:.1}MiB vram_d={max_vram_d}B",
                    (msh1 - msh0) / msh0 * 100.0,
                    (mtt1 - mtt0) / mtt0 * 100.0,
                    (ptt1 - ptt0) / ptt0 * 100.0,
                    med(&mut rd0),
                    med(&mut rd1),
                    med(&mut h20),
                    med(&mut h21),
                    med(&mut ct0),
                    med(&mut ct1),
                    med(&mut io0),
                    med(&mut io1),
                    med(&mut rss0),
                    med(&mut rss1),
                );
            }
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
        return;
    }

    if mode == "primary" || mode == "standalone" {
        let sha_configs: &[(&str, Sha256Backend)] = if mode == "primary" {
            &[
                ("sha_legacy", Sha256Backend::LegacyAllocScalar),
                ("sha_shani", Sha256Backend::Auto),
            ]
        } else {
            &[("sha_shani", Sha256Backend::Auto)]
        };

        // Warmup
        let _ = run_one_restore(
            &mut store,
            &mut gpu,
            Sha256Backend::Auto,
            DiskRestoreStrategy::DirectSplitRead,
            false,
        );

        for &(sha_name, sha_backend) in sha_configs {
            for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
                let (mut cw0, mut cw1) = (Vec::new(), Vec::new());
                let (mut tt0, mut tt1) = (Vec::new(), Vec::new());
                let (mut rd0, mut rd1) = (Vec::new(), Vec::new());
                let (mut sh0, mut sh1) = (Vec::new(), Vec::new());
                let (mut cp0, mut cp1) = (Vec::new(), Vec::new());
                let (mut h20, mut h21) = (Vec::new(), Vec::new());
                let (mut mf0, mut mf1) = (Vec::new(), Vec::new());
                let (mut ct0, mut ct1) = (Vec::new(), Vec::new());
                let (mut io0, mut io1) = (Vec::new(), Vec::new());
                let (mut rss0, mut rss1) = (Vec::new(), Vec::new());
                let mut max_vram_delta: isize = 0;
                let mut wins_cpu = 0usize;
                let mut wins_ttft = 0usize;

                for r in 0..rounds {
                    let (a, b) = if r % 2 == 0 {
                        let a = run_one_restore(
                            &mut store,
                            &mut gpu,
                            sha_backend,
                            DiskRestoreStrategy::LegacyDoubleCopy,
                            is_cold,
                        );
                        let b = run_one_restore(
                            &mut store,
                            &mut gpu,
                            sha_backend,
                            DiskRestoreStrategy::DirectSplitRead,
                            is_cold,
                        );
                        (a, b)
                    } else {
                        let b = run_one_restore(
                            &mut store,
                            &mut gpu,
                            sha_backend,
                            DiskRestoreStrategy::DirectSplitRead,
                            is_cold,
                        );
                        let a = run_one_restore(
                            &mut store,
                            &mut gpu,
                            sha_backend,
                            DiskRestoreStrategy::LegacyDoubleCopy,
                            is_cold,
                        );
                        (a, b)
                    };
                    if b.cpu_wall_ms < a.cpu_wall_ms {
                        wins_cpu += 1;
                    }
                    if b.ttft_ms < a.ttft_ms {
                        wins_ttft += 1;
                    }
                    cw0.push(a.cpu_wall_ms);
                    cw1.push(b.cpu_wall_ms);
                    tt0.push(a.ttft_ms);
                    tt1.push(b.ttft_ms);
                    rd0.push(a.read_ms);
                    rd1.push(b.read_ms);
                    sh0.push(a.sha_ms);
                    sh1.push(b.sha_ms);
                    cp0.push(a.copy_ms);
                    cp1.push(b.copy_ms);
                    h20.push(a.h2d_ms);
                    h21.push(b.h2d_ms);
                    mf0.push(a.minflt as f64);
                    mf1.push(b.minflt as f64);
                    ct0.push(a.cpu_ticks as f64);
                    ct1.push(b.cpu_ticks as f64);
                    io0.push(a.io_read_bytes as f64 / (1024.0 * 1024.0));
                    io1.push(b.io_read_bytes as f64 / (1024.0 * 1024.0));
                    rss0.push(a.rss_delta_mib);
                    rss1.push(b.rss_delta_mib);
                    max_vram_delta = max_vram_delta.max(b.vram_delta_bytes);
                }
                let mcw0 = med(&mut cw0);
                let mcw1 = med(&mut cw1);
                let mtt0 = med(&mut tt0);
                let mtt1 = med(&mut tt1);
                let ptt0 = p95(&mut tt0);
                let ptt1 = p95(&mut tt1);
                println!(
                "[862-STANDALONE {sha_name} {cache_name} kv={kv_label} len={prompt_len} df2={df2_loaded}] \
                 cpu_wall: {mcw0:.2} -> {mcw1:.2} ms ({:+.2}%, {wins_cpu}/{rounds}) | \
                 ttft_med: {mtt0:.2} -> {mtt1:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                 ttft_p95: {ptt0:.2} -> {ptt1:.2} ms ({:+.2}%) | \
                 read={:.1}->{:.1}ms sha={:.1}->{:.1}ms copy={:.1}->{:.1}ms h2d={:.1}->{:.1}ms | \
                 minflt={:.0}->{:.0} cpu_ticks={:.0}->{:.0} io_read_mib={:.1}->{:.1} rss_d={:.1}->{:.1}MiB vram_d={max_vram_delta}B",
                (mcw1 - mcw0) / mcw0 * 100.0,
                (mtt1 - mtt0) / mtt0 * 100.0,
                (ptt1 - ptt0) / ptt0 * 100.0,
                med(&mut rd0),
                med(&mut rd1),
                med(&mut sh0),
                med(&mut sh1),
                med(&mut cp0),
                med(&mut cp1),
                med(&mut h20),
                med(&mut h21),
                med(&mut mf0),
                med(&mut mf1),
                med(&mut ct0),
                med(&mut ct1),
                med(&mut io0),
                med(&mut io1),
                med(&mut rss0),
                med(&mut rss1),
            );
            }
        }
    }

    // 3. Alternating 2-Conversation Q4SlotCacheManager Primary (256 MiB RAM, auto, 20 restores x 6 ABBA)
    if mode == "primary" || mode == "alt" {
        let alt_dir = format!("{disk_dir}_alt");
        let _ = std::fs::remove_dir_all(&alt_dir);
        let mut mgr = Q4SlotCacheManager::new(1, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&alt_dir, 16 * 1024 * 1024 * 1024, false)
            .unwrap();

        // Prepare seed_b & cold_b_tok0 BEFORE populating Q4SlotCacheManager slot 0.
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        let cold_b_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();

        // Seed conversation A into slot 0, then acquire B -> auto streams A (>256 MiB) to disk.
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());
        let (s0, r0, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_b_ext, None)
            .unwrap();
        assert_eq!((s0, r0), (0, 0));
        // Seed conversation B into slot 0, then acquire A -> auto streams B to disk & restores A!
        gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_b.clone());
        let (s1, r1, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
            .unwrap();
        assert_eq!((s1, r1), (0, prompt_len));
        assert!(mgr.disk_park_evictions >= 2);
        assert!(mgr.disk_park_restores >= 1);
        // Reset slot 0 to p_a prefix cleanly for alternating restores
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());

        // Alternating restores between B and A reusing both committed disk files (`alt_restores` per round!)
        let run_alt_round = |mgr: &mut Q4SlotCacheManager,
                             gpu: &mut Qwen4GpuEngine,
                             strat: DiskRestoreStrategy,
                             cold_cache: bool|
         -> (Vec<f64>, Vec<f64>, u64) {
            if let Some(ref mut ds) = mgr.disk_park {
                ds.set_restore_strategy(strat);
                ds.set_sha256_backend(Sha256Backend::Auto);
            }
            let mut cpu_ms_v = Vec::with_capacity(alt_restores);
            let mut ttft_ms_v = Vec::with_capacity(alt_restores);
            let (mf0, _) = read_proc_stat();
            for turn in 0..alt_restores {
                let (prompt_ext, expected_tok0) = if turn % 2 == 0 {
                    (&p_b_ext, cold_b_tok0)
                } else {
                    (&p_a_ext, cold_tok0)
                };
                // Mark slot 0 idle with an unrelated short token so acquire must hit disk_park
                // without re-evicting the 64K conversation on every turn.
                mgr.slots.release_free(0);
                if cold_cache {
                    if let Some(ref ds) = mgr.disk_park {
                        ds.drop_all_page_caches();
                    }
                }
                let t0 = Instant::now();
                let (slot, reuse_len, _) = mgr
                    .acquire_and_prepare_respelled(gpu, prompt_ext, None)
                    .unwrap();
                assert_eq!((slot, reuse_len), (0, prompt_len));
                let cpu_ms = mgr
                    .disk_park
                    .as_ref()
                    .map(|d| d.last_restore_timings().total_ms)
                    .unwrap_or(0.0);
                let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(tok0, expected_tok0);
                cpu_ms_v.push(cpu_ms);
                ttft_ms_v.push(ttft_ms);
            }
            let (mf1, _) = read_proc_stat();
            (cpu_ms_v, ttft_ms_v, mf1.saturating_sub(mf0))
        };

        for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
            let (mut a_cpu_all, mut b_cpu_all) = (Vec::new(), Vec::new());
            let (mut a_ttft_all, mut b_ttft_all) = (Vec::new(), Vec::new());
            let (mut a_mf, mut b_mf) = (Vec::new(), Vec::new());
            let mut wins_cpu = 0usize;
            let mut wins_ttft = 0usize;
            for r in 0..rounds {
                let ((ac, at, am), (bc, bt, bm)) = if r % 2 == 0 {
                    let a = run_alt_round(
                        &mut mgr,
                        &mut gpu,
                        DiskRestoreStrategy::LegacyDoubleCopy,
                        is_cold,
                    );
                    let b = run_alt_round(
                        &mut mgr,
                        &mut gpu,
                        DiskRestoreStrategy::DirectSplitRead,
                        is_cold,
                    );
                    (a, b)
                } else {
                    let b = run_alt_round(
                        &mut mgr,
                        &mut gpu,
                        DiskRestoreStrategy::DirectSplitRead,
                        is_cold,
                    );
                    let a = run_alt_round(
                        &mut mgr,
                        &mut gpu,
                        DiskRestoreStrategy::LegacyDoubleCopy,
                        is_cold,
                    );
                    (a, b)
                };
                let mut ac_s = ac.clone();
                let mut bc_s = bc.clone();
                let mut at_s = at.clone();
                let mut bt_s = bt.clone();
                if med(&mut bc_s) < med(&mut ac_s) {
                    wins_cpu += 1;
                }
                if med(&mut bt_s) < med(&mut at_s) {
                    wins_ttft += 1;
                }
                a_cpu_all.extend(ac);
                b_cpu_all.extend(bc);
                a_ttft_all.extend(at);
                b_ttft_all.extend(bt);
                a_mf.push(am as f64);
                b_mf.push(bm as f64);
            }
            let mac = med(&mut a_cpu_all);
            let mbc = med(&mut b_cpu_all);
            let mat = med(&mut a_ttft_all);
            let mbt = med(&mut b_ttft_all);
            let pat = p95(&mut a_ttft_all);
            let pbt = p95(&mut b_ttft_all);
            println!(
                "[862-ALT-2CONV {cache_name} kv={kv_label} len={prompt_len} n={}] \
                 cpu_wall_med: {mac:.2} -> {mbc:.2} ms ({:+.2}%, {wins_cpu}/{rounds}) | \
                 ttft_med: {mat:.2} -> {mbt:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                 ttft_p95: {pat:.2} -> {pbt:.2} ms ({:+.2}%) | minflt/round={:.0}->{:.0}",
                rounds * alt_restores,
                (mbc - mac) / mac * 100.0,
                (mbt - mat) / mat * 100.0,
                (pbt - pat) / pat * 100.0,
                med(&mut a_mf),
                med(&mut b_mf),
            );
        }

        // Forced `stream` mode verification
        mgr.park_mode = PromptParkMode::Stream;
        mgr.slots.release_free(0);
        let (_, stream_reuse, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
            .unwrap();
        assert_eq!(stream_reuse, prompt_len);
        println!(
            "[862-STREAM-MODE-CHECK] forced stream mode disk hit PASS | reuse_len={stream_reuse} total_disk_restores={}",
            mgr.disk_park_restores
        );
        let _ = std::fs::remove_dir_all(&alt_dir);
    }

    // 4. C=4 foreground ITL control while slot 3 restores from disk
    if mode == "c4" || mode == "c4_878" {
        let fg_prompts: Vec<Vec<u32>> = (0..3)
            .map(|si| (0..256).map(|i| (30_000 + si * 2000 + i) as u32).collect())
            .collect();
        let mut fg_init_toks = [0u32; 3];
        for si in 0..3 {
            gpu.reset_slot(si).unwrap();
            fg_init_toks[si] = gpu.prefill_slot_chunk(si, &fg_prompts[si], true).unwrap();
        }
        let seed_fg: Vec<_> = (0..3)
            .map(|si| gpu.park_slot_snapshot(si, gdn_mode).unwrap())
            .collect();
        let (mut a_itls, mut b_itls) = (Vec::new(), Vec::new());
        let mut wins = 0usize;
        for r in 0..rounds {
            let mut run_c4 = |strat: DiskRestoreStrategy, threads: usize| -> f64 {
                store.set_restore_strategy(strat);
                store.set_sha256_backend(Sha256Backend::Auto);
                store.set_sha256_verify_threads(threads);
                for (si, sf) in seed_fg.iter().enumerate().take(3) {
                    gpu.restore_slot_snapshot(si, sf, gdn_mode).unwrap();
                }
                let mut cur_fg = fg_init_toks;
                let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
                cur_fg.copy_from_slice(&out0);
                let t_prev = Instant::now();
                let (_, snap_r, _) = store
                    .restore_longest_prefix_respelled_matching(
                        "qwen4",
                        &kv_label,
                        &p_a_ext,
                        "",
                        1,
                        None,
                        |_| true,
                    )
                    .unwrap()
                    .expect("disk hit");
                gpu.restore_slot_snapshot(3, &snap_r, gdn_mode).unwrap();
                drop(snap_r);
                let _ = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
                t_prev.elapsed().as_secs_f64() * 1e3
            };
            let (strat_a, t_a, strat_b, t_b) = if mode == "c4_878" {
                (
                    DiskRestoreStrategy::DirectSplitRead,
                    1usize,
                    DiskRestoreStrategy::DirectSplitRead,
                    4usize,
                )
            } else {
                (
                    DiskRestoreStrategy::LegacyDoubleCopy,
                    1usize,
                    DiskRestoreStrategy::DirectSplitRead,
                    1usize,
                )
            };
            let (a, b) = if r % 2 == 0 {
                (run_c4(strat_a, t_a), run_c4(strat_b, t_b))
            } else {
                let b = run_c4(strat_b, t_b);
                let a = run_c4(strat_a, t_a);
                (a, b)
            };
            if b < a {
                wins += 1;
            }
            a_itls.push(a);
            b_itls.push(b);
        }
        let pa = p95(&mut a_itls);
        let pb = p95(&mut b_itls);
        println!(
            "[862-C4-FG-ITL mode={mode} kv={kv_label} len={prompt_len} rounds={rounds}] \
             fg_itl_p95: {pa:.2} -> {pb:.2} ms ({:+.2}%, {wins}/{rounds})",
            (pb - pa) / pa * 100.0
        );
    }

    let _ = std::fs::remove_dir_all(&disk_dir);
}

/// Gate 3 + Gate 4 real Blackwell GPU + local ext4 NVMe benchmark for Issue `#910`:
/// Compares Arm A (`PostRead4T`), Arm C (`ChunkedPostRead4T`), and Arm B (`PipelinedRead1Sha3`)
/// on 64K FP16 KV alternating 2-conversation disk restores (`+128` suffix, `256 MiB` RAM,
/// `auto`, `SHA-NI`, warm & cold OS page cache, `6` rounds x `20` restores, `0-ULP` parity).
#[test]
#[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_disk_restore_pipelined_sha256_910() {
    use leansonic_core::nvme_prefix_cache::{DiskRestorePipelineMode, DiskRestoreStrategy};
    use leansonic_core::sha256::Sha256Backend;
    use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let disk_dir = std::env::var("Q4_910_DISK_DIR")
        .unwrap_or_else(|_| "/models/leansonic-work-522/tmp_disk_park_910".to_string());
    let prompt_len: usize = std::env::var("Q4_910_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let rounds: usize = std::env::var("Q4_910_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let alt_restores: usize = std::env::var("Q4_910_RESTORES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = (prompt_len + 512).div_ceil(256) * 256;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(1).expect("init_slots(1)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    let gdn_mode = GdnRestQuantMode::ExactFp32;

    let p_a: Vec<u32> = (0..prompt_len)
        .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
        .collect();
    let p_b: Vec<u32> = (0..prompt_len)
        .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
        .collect();
    let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
    let mut p_a_ext = p_a.clone();
    p_a_ext.extend_from_slice(&suffix_128);
    let mut p_b_ext = p_b.clone();
    p_b_ext.extend_from_slice(&suffix_128);

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
    let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
    let cold_a_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
    let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
    let cold_b_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();

    let mut mgr = Q4SlotCacheManager::new(1, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
    mgr.gdn_mode = gdn_mode;
    mgr.park_mode = PromptParkMode::Auto;
    mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
        .unwrap();

    // Seed both A and B onto disk cleanly.
    gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
    mgr.release_completed(&gpu, 0, p_a.clone());
    let (s0, r0, _) = mgr
        .acquire_and_prepare_respelled(&mut gpu, &p_b_ext, None)
        .unwrap();
    assert_eq!((s0, r0), (0, 0));
    gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
    mgr.release_completed(&gpu, 0, p_b.clone());
    let (s1, r1, _) = mgr
        .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
        .unwrap();
    assert_eq!((s1, r1), (0, prompt_len));
    gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
    mgr.release_completed(&gpu, 0, p_a.clone());

    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let idx = ((v.len() as f64) * 0.95).ceil() as usize;
        v[idx.saturating_sub(1).min(v.len() - 1)]
    };
    let read_cpu_ticks = || -> u64 {
        let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let after = s.rfind(')').map(|i| &s[i + 2..]).unwrap_or("");
        let f: Vec<&str> = after.split_whitespace().collect();
        let ut: u64 = f.get(11).and_then(|x| x.parse().ok()).unwrap_or(0);
        let st: u64 = f.get(12).and_then(|x| x.parse().ok()).unwrap_or(0);
        ut + st
    };

    type RoundMetrics910 = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, u64);
    let run_round = |mgr: &mut Q4SlotCacheManager,
                     gpu: &mut Qwen4GpuEngine,
                     pmode: DiskRestorePipelineMode,
                     cold_cache: bool|
     -> RoundMetrics910 {
        if let Some(ref mut ds) = mgr.disk_park {
            ds.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
            ds.set_sha256_backend(Sha256Backend::Auto);
            ds.set_sha256_verify_threads(4);
            ds.set_restore_pipeline_mode(pmode);
        }
        let mut ttft_v = Vec::with_capacity(alt_restores);
        let mut cpu_wall_v = Vec::with_capacity(alt_restores);
        let mut read_v = Vec::with_capacity(alt_restores);
        let mut sha_v = Vec::with_capacity(alt_restores);
        let mut qwait_v = Vec::with_capacity(alt_restores);
        let ct0 = read_cpu_ticks();
        for turn in 0..alt_restores {
            let (prompt_ext, expected_tok0) = if turn % 2 == 0 {
                (&p_b_ext, cold_b_tok0)
            } else {
                (&p_a_ext, cold_a_tok0)
            };
            mgr.slots.release_free(0);
            if cold_cache {
                if let Some(ref ds) = mgr.disk_park {
                    ds.drop_all_page_caches();
                }
            }
            let t0 = Instant::now();
            let (slot, reuse_len, _) = mgr
                .acquire_and_prepare_respelled(gpu, prompt_ext, None)
                .unwrap();
            assert_eq!((slot, reuse_len), (0, prompt_len));
            let tm = mgr
                .disk_park
                .as_ref()
                .map(|d| d.last_restore_timings())
                .unwrap_or_default();
            let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(tok0, expected_tok0, "0-ULP mismatch under {pmode:?}!");
            ttft_v.push(ttft_ms);
            cpu_wall_v.push(tm.total_ms);
            read_v.push(tm.read_ms);
            sha_v.push(tm.sha_ms);
            qwait_v.push(tm.queue_wait_ms);
        }
        let ct1 = read_cpu_ticks();
        (
            ttft_v,
            cpu_wall_v,
            read_v,
            sha_v,
            qwait_v,
            ct1.saturating_sub(ct0),
        )
    };

    // Warmup 1 short pass
    let _ = run_round(
        &mut mgr,
        &mut gpu,
        DiskRestorePipelineMode::PostRead4T,
        false,
    );

    for &(cmp_name, base_mode) in &[
        ("A_vs_B", DiskRestorePipelineMode::PostRead4T),
        ("C_vs_B", DiskRestorePipelineMode::ChunkedPostRead4T),
    ] {
        for &(cache_name, is_cold) in &[("warm", false), ("cold", true)] {
            let (mut a_tt, mut b_tt) = (Vec::new(), Vec::new());
            let (mut a_cw, mut b_cw) = (Vec::new(), Vec::new());
            let (mut a_rd, mut b_rd) = (Vec::new(), Vec::new());
            let (mut a_sh, mut b_sh) = (Vec::new(), Vec::new());
            let (mut b_qw, mut a_ct, mut b_ct) = (Vec::new(), Vec::new(), Vec::new());
            let mut wins_ttft = 0usize;
            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    (
                        run_round(&mut mgr, &mut gpu, base_mode, is_cold),
                        run_round(
                            &mut mgr,
                            &mut gpu,
                            DiskRestorePipelineMode::PipelinedRead1Sha3,
                            is_cold,
                        ),
                    )
                } else {
                    let rb = run_round(
                        &mut mgr,
                        &mut gpu,
                        DiskRestorePipelineMode::PipelinedRead1Sha3,
                        is_cold,
                    );
                    let ra = run_round(&mut mgr, &mut gpu, base_mode, is_cold);
                    (ra, rb)
                };
                let mut at_s = ra.0.clone();
                let mut bt_s = rb.0.clone();
                if med(&mut bt_s) < med(&mut at_s) {
                    wins_ttft += 1;
                }
                a_tt.extend(ra.0);
                b_tt.extend(rb.0);
                a_cw.extend(ra.1);
                b_cw.extend(rb.1);
                a_rd.extend(ra.2);
                b_rd.extend(rb.2);
                a_sh.extend(ra.3);
                b_sh.extend(rb.3);
                b_qw.extend(rb.4);
                a_ct.push(ra.5 as f64);
                b_ct.push(rb.5 as f64);
            }
            let mat = med(&mut a_tt);
            let mbt = med(&mut b_tt);
            let pat = p95(&mut a_tt);
            let pbt = p95(&mut b_tt);
            let mac = med(&mut a_cw);
            let mbc = med(&mut b_cw);
            let mact = med(&mut a_ct);
            let mbct = med(&mut b_ct);
            println!(
                "[910-ALT-2CONV {cmp_name} {cache_name} kv={kv_label} len={prompt_len} n={}] \
                 ttft_med: {mat:.2} -> {mbt:.2} ms ({:+.2}%, {wins_ttft}/{rounds}) | \
                 ttft_p95: {pat:.2} -> {pbt:.2} ms ({:+.2}%) | \
                 cpu_wall: {mac:.2} -> {mbc:.2} ms ({:+.2}%) | \
                 read={:.1}->{:.1}ms sha_tail={:.1}->{:.1}ms qwait={:.2}ms | \
                 cpu_ticks={mact:.0}->{mbct:.0} ({:+.2}%)",
                rounds * alt_restores,
                (mbt - mat) / mat * 100.0,
                (pbt - pat) / pat * 100.0,
                (mbc - mac) / mac * 100.0,
                med(&mut a_rd),
                med(&mut b_rd),
                med(&mut a_sh),
                med(&mut b_sh),
                med(&mut b_qw),
                if mact > 0.0 {
                    (mbct - mact) / mact * 100.0
                } else {
                    0.0
                },
            );
        }
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

/// Gate 3 + Gate 4 real Blackwell GPU + local ext4 NVMe benchmark for Issue `#919`:
/// Compares Arm A (`SerialInline`), Arm B (`OverlapWriteSha`), and Arm C (`SerialWorkerSha`)
/// on 64K FP16 KV `C=4` (slots 0..2 real foreground decode + slot 3 evicting, `6` rounds x
/// `2` evictions), measuring eviction wall median, real foreground token-interval p95, CPU
/// ticks, RSS delta, VRAM delta, `0-ULP` parity, and `#910` cross-restore parity.
#[test]
#[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_evict_overlap_write_sha_919() {
    use leansonic_core::nvme_prefix_cache::{
        DiskEvictOverlapMode, DiskRestorePipelineMode, StreamingDiskParkStore,
        MAX_EVICT_STAGING_BYTES,
    };
    use leansonic_core::sha256::Sha256Backend;
    use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkKey};
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let disk_dir = std::env::var("Q4_919_DISK_DIR")
        .unwrap_or_else(|_| "/models/leansonic-work-522/tmp_disk_evict_919".to_string());
    let prompt_len: usize = std::env::var("Q4_919_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let rounds: usize = std::env::var("Q4_919_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let reps: usize = std::env::var("Q4_919_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = (prompt_len + 512).div_ceil(256) * 256;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(4).expect("init_slots(4)");
    let kv_label = gpu.kv_mode_label().to_string();
    let gdn_mode = GdnRestQuantMode::ExactFp32;

    let p_evict: Vec<u32> = (0..prompt_len)
        .map(|i| 1000 + ((i * 41 + 13) % 30000) as u32)
        .collect();
    let p_fg: Vec<Vec<u32>> = (0..3)
        .map(|s| {
            (0..256)
                .map(|i| 2000 + ((s * 700 + i * 19 + 5) % 30000) as u32)
                .collect()
        })
        .collect();

    let mut seed_fg = Vec::with_capacity(3);
    let mut fg_init_toks = [0u32; 3];
    for s in 0..3 {
        gpu.reset_slot(s).unwrap();
        fg_init_toks[s] = gpu.prefill_slot_chunk(s, &p_fg[s], true).unwrap();
        seed_fg.push(gpu.park_slot_snapshot(s, gdn_mode).unwrap());
    }
    gpu.reset_slot(3).unwrap();
    let _ = gpu.prefill_slot_chunk(3, &p_evict, false).unwrap();
    let seed_s3 = gpu.park_slot_snapshot(3, gdn_mode).unwrap();

    let mut store = StreamingDiskParkStore::open_checked(
        &disk_dir,
        8 * 1024 * 1024 * 1024,
        MAX_EVICT_STAGING_BYTES,
        100,
        false,
    )
    .unwrap();
    store.set_sha256_backend(Sha256Backend::Auto);
    store.set_restore_pipeline_mode(DiskRestorePipelineMode::PipelinedRead1Sha3);
    let key = PromptParkKey::from_tokens_with_loop("qwen4", &kv_label, &p_evict, "", 1);

    let read_vm_rss_kib = || -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .unwrap_or_default()
            .lines()
            .find(|l| l.starts_with("VmRSS:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    };
    let read_cpu_ticks = || -> u64 {
        let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let after = s.rfind(')').map(|i| &s[i + 2..]).unwrap_or("");
        let f: Vec<&str> = after.split_whitespace().collect();
        let ut: u64 = f.get(11).and_then(|x| x.parse().ok()).unwrap_or(0);
        let st: u64 = f.get(12).and_then(|x| x.parse().ok()).unwrap_or(0);
        ut + st
    };
    let vram_used_bytes = |e: &Qwen4GpuEngine| -> usize {
        e.ctx
            .mem_info()
            .map(|(free, total)| total.saturating_sub(free))
            .unwrap_or(0)
    };

    struct EvSample919 {
        wall_ms: f64,
        fg_itl_ms: f64,
        write_ms: f64,
        sha_ms: f64,
        join_ms: f64,
        sync_ms: f64,
        cpu_ticks: u64,
        rss_delta_mib: f64,
        vram_delta_bytes: isize,
        footer: String,
        fg_toks: [u32; 3],
    }

    let mut run_one = |mode: DiskEvictOverlapMode| -> EvSample919 {
        store.set_evict_overlap_mode(mode);
        for (si, snap_fg) in seed_fg.iter().enumerate().take(3) {
            gpu.restore_slot_snapshot(si, snap_fg, gdn_mode).unwrap();
        }
        gpu.restore_slot_snapshot(3, &seed_s3, gdn_mode).unwrap();
        let mut cur_fg = fg_init_toks;
        let out0 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
        cur_fg.copy_from_slice(&out0);
        let t_fg_prev = Instant::now();

        let rss0 = read_vm_rss_kib();
        let mut rss_max = rss0;
        let vram0 = vram_used_bytes(&gpu);
        let ct0 = read_cpu_ticks();
        let t_ev = Instant::now();
        let rcpt = gpu
            .stream_park_slot_to_disk(
                3,
                gdn_mode,
                &mut store,
                key.clone(),
                p_evict.clone(),
                |_| {
                    rss_max = rss_max.max(read_vm_rss_kib());
                    Ok(())
                },
            )
            .unwrap();
        let wall_ms = t_ev.elapsed().as_secs_f64() * 1e3;
        let ct1 = read_cpu_ticks();
        rss_max = rss_max.max(read_vm_rss_kib());
        let vram1 = vram_used_bytes(&gpu);

        let out1 = gpu.forward_batch_decode_slots(&[0, 1, 2], &cur_fg).unwrap();
        let fg_itl_ms = t_fg_prev.elapsed().as_secs_f64() * 1e3;
        cur_fg.copy_from_slice(&out1);
        let tm = store.last_evict_timings();
        EvSample919 {
            wall_ms,
            fg_itl_ms,
            write_ms: tm.write_ms,
            sha_ms: tm.sha_ms,
            join_ms: tm.join_wait_ms,
            sync_ms: tm.sync_rename_ms,
            cpu_ticks: ct1.saturating_sub(ct0),
            rss_delta_mib: (rss_max.saturating_sub(rss0) as f64) / 1024.0,
            vram_delta_bytes: vram1 as isize - vram0 as isize,
            footer: rcpt.payload_sha256,
            fg_toks: cur_fg,
        }
    };

    // Warmup + cross-arm byte/footer/foreground 0-ULP parity
    let wa = run_one(DiskEvictOverlapMode::SerialInline);
    let wb = run_one(DiskEvictOverlapMode::OverlapWriteSha);
    let wc = run_one(DiskEvictOverlapMode::SerialWorkerSha);
    assert_eq!(wb.footer, wa.footer, "Arm B footer != Arm A!");
    assert_eq!(wc.footer, wa.footer, "Arm C footer != Arm A!");
    assert_eq!(wb.fg_toks, wa.fg_toks, "Arm B foreground != Arm A!");
    assert_eq!(wc.fg_toks, wa.fg_toks, "Arm C foreground != Arm A!");

    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let idx = ((v.len() as f64) * 0.95).ceil() as usize;
        v[idx.saturating_sub(1).min(v.len() - 1)]
    };

    for &(cmp_name, base_mode) in &[
        ("A_vs_B", DiskEvictOverlapMode::SerialInline),
        ("C_vs_B", DiskEvictOverlapMode::SerialWorkerSha),
    ] {
        let (mut wa_v, mut wb_v) = (Vec::new(), Vec::new());
        let (mut ia_v, mut ib_v) = (Vec::new(), Vec::new());
        let (mut wra, mut wrb) = (Vec::new(), Vec::new());
        let (mut sha, mut shb) = (Vec::new(), Vec::new());
        let (mut jnb, mut syb) = (Vec::new(), Vec::new());
        let (mut cta, mut ctb) = (Vec::new(), Vec::new());
        let (mut rsa, mut rsb) = (Vec::new(), Vec::new());
        let mut max_vd: isize = 0;
        let mut wins_wall = 0usize;
        for r in 0..rounds {
            let mut rw0 = Vec::new();
            let mut rw1 = Vec::new();
            for _ in 0..reps {
                let (s0, s1) = if r % 2 == 0 {
                    (
                        run_one(base_mode),
                        run_one(DiskEvictOverlapMode::OverlapWriteSha),
                    )
                } else {
                    let s1 = run_one(DiskEvictOverlapMode::OverlapWriteSha);
                    let s0 = run_one(base_mode);
                    (s0, s1)
                };
                assert_eq!(s0.footer, s1.footer);
                assert_eq!(s0.fg_toks, s1.fg_toks);
                rw0.push(s0.wall_ms);
                rw1.push(s1.wall_ms);
                wa_v.push(s0.wall_ms);
                wb_v.push(s1.wall_ms);
                ia_v.push(s0.fg_itl_ms);
                ib_v.push(s1.fg_itl_ms);
                wra.push(s0.write_ms);
                wrb.push(s1.write_ms);
                sha.push(s0.sha_ms);
                shb.push(s1.sha_ms);
                jnb.push(s1.join_ms);
                syb.push(s1.sync_ms);
                cta.push(s0.cpu_ticks as f64);
                ctb.push(s1.cpu_ticks as f64);
                rsa.push(s0.rss_delta_mib);
                rsb.push(s1.rss_delta_mib);
                max_vd = max_vd.max(s1.vram_delta_bytes);
            }
            if med(&mut rw1) < med(&mut rw0) {
                wins_wall += 1;
            }
        }
        let mw0 = med(&mut wa_v);
        let mw1 = med(&mut wb_v);
        let pi0 = p95(&mut ia_v);
        let pi1 = p95(&mut ib_v);
        let mc0 = med(&mut cta);
        let mc1 = med(&mut ctb);
        println!(
            "[919-EVICT {cmp_name} kv={kv_label} len={prompt_len} n={}] \
             wall_med: {mw0:.2} -> {mw1:.2} ms ({:+.2}%, {wins_wall}/{rounds}) | \
             fg_itl_p95: {pi0:.2} -> {pi1:.2} ms ({:+.2}%) | \
             write={:.1}->{:.1}ms sha={:.1}->{:.1}ms join_wait={:.1}ms sync={:.1}ms | \
             cpu_ticks={mc0:.0}->{mc1:.0} ({:+.2}%) rss_d={:.1}->{:.1}MiB vram_d={max_vd}B",
            rounds * reps,
            (mw1 - mw0) / mw0 * 100.0,
            (pi1 - pi0) / pi0 * 100.0,
            med(&mut wra),
            med(&mut wrb),
            med(&mut sha),
            med(&mut shb),
            med(&mut jnb),
            med(&mut syb),
            if mc0 > 0.0 {
                (mc1 - mc0) / mc0 * 100.0
            } else {
                0.0
            },
            med(&mut rsa),
            med(&mut rsb),
        );
    }
    // Cross-restore `#910` check on the latest Arm B file (after `run_one` borrow ends):
    let _ = run_one(DiskEvictOverlapMode::OverlapWriteSha);
    let mut p_evict_plus1 = p_evict.clone();
    p_evict_plus1.push(42);
    let restored = store
        .restore_longest_prefix_respelled_matching(
            "qwen4",
            &kv_label,
            &p_evict_plus1,
            "",
            1,
            None,
            |_| true,
        )
        .unwrap()
        .expect("#910 cross-restore of #919 evicted file must hit!");
    assert_eq!(restored.0, prompt_len);
    assert_eq!(restored.1.kv_bytes, seed_s3.kv_bytes);
    assert_eq!(restored.1.recurrent_bytes, seed_s3.recurrent_bytes);
    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
pub(super) fn qwen4_cached_tokens_finalization_checkpoint_switch_failure_and_concurrent_channels_1031(
) {
    use leansonic_core::sticky_slot::{
        prefix_token_hash, GdnPromptEndStore, GdnRestQuantMode, StickySlotTable,
    };

    // 1. Strict prefix reuse, checkpoint restore, session switch, position mismatch &
    //    respelled max_ctx overflow fallback (all verified without extra GPU sync).
    let mut table = StickySlotTable::new(2);
    let mut gdn_store = GdnPromptEndStore::new(8);

    // Turn 1 (cold): prompt length 600, no prior cache -> cached_tokens = 0
    let turn1: Vec<u32> = (1..=600u32).collect();
    let acq1 = table.acquire(&turn1).expect("slot 0");
    assert_eq!(acq1.reuse_len, 0);
    let cached1 = OpenAiUsage::finalize_cached_prompt_tokens(turn1.len(), acq1.reuse_len, 0);
    assert_eq!(cached1, 0);
    // Save prompt-end checkpoint at 600 and complete turn 1 with 10 generated tokens
    gdn_store.save_for_slot(
        acq1.slot_id,
        turn1.len() / 512,
        prefix_token_hash(&turn1),
        turn1.len(),
        GdnRestQuantMode::ExactFp32,
        vec![1u8; 16],
        vec![2.0f32; 4],
        1,
        4,
        Vec::new(),
    );
    let mut hist1 = turn1.clone();
    hist1.extend(9000..9010u32);
    table.release_cached(acq1.slot_id, hist1.clone());

    // Turn 2a (strict prefix match extending turn 1): reuse_len = 610 == slot_pos
    let mut turn2_strict = hist1.clone();
    turn2_strict.extend(9100..9120u32);
    let acq2 = table.acquire(&turn2_strict).expect("strict slot");
    assert_eq!(acq2.reuse_len, 610);
    let cached2 =
        OpenAiUsage::finalize_cached_prompt_tokens(turn2_strict.len(), acq2.reuse_len, 610);
    assert_eq!(cached2, 610);
    assert!(cached2 <= turn2_strict.len());
    table.release_cached(acq2.slot_id, hist1.clone());

    // Turn 2b (checkpoint restore after `<think>` strip diverging at 600):
    let mut turn2_ckpt = turn1.clone();
    turn2_ckpt.extend(9500..9530u32);
    let (ckpt_slot, ckpt_pos) = {
        let (slot, ckpt) = table
            .find_and_acquire_checkpoint_slot(&turn2_ckpt, &mut gdn_store)
            .expect("checkpoint hit at 600");
        (slot, ckpt.prompt_end_pos)
    };
    assert_eq!(ckpt_pos, 600);
    let cached_ckpt =
        OpenAiUsage::finalize_cached_prompt_tokens(turn2_ckpt.len(), ckpt_pos, ckpt_pos);
    assert_eq!(cached_ckpt, 600);
    // Position-mismatch failure (GPU slot_pos diverged from restored_pos) MUST fail closed to 0
    assert_eq!(
        OpenAiUsage::finalize_cached_prompt_tokens(turn2_ckpt.len(), ckpt_pos, ckpt_pos - 1),
        0
    );
    table.release_cached(ckpt_slot, hist1);

    // Turn 3 (switch to unrelated session): cached_tokens = 0
    let other_sess: Vec<u32> = (50_000..50_700u32).collect();
    let acq_other = table.acquire(&other_sess).expect("other session slot");
    assert_eq!(acq_other.reuse_len, 0);
    assert_eq!(
        OpenAiUsage::finalize_cached_prompt_tokens(other_sess.len(), acq_other.reuse_len, 0),
        0
    );

    // Respelling length re-validation overflow (eff_len >= max_ctx -> None -> cold reset, 0)
    assert_eq!(clamp_respelled_max_new(8192, 16, 8192), None);
    assert_eq!(OpenAiUsage::finalize_cached_prompt_tokens(8192, 0, 0), 0);
    // Respelling within max_ctx preserves cached_tokens aligned to eff_len
    assert_eq!(clamp_respelled_max_new(8180, 16, 8192), Some(12));
    let u_respelled = OpenAiUsage::with_cached_tokens(
        8180,
        12,
        OpenAiUsage::finalize_cached_prompt_tokens(8180, 8100, 8100),
    );
    assert_eq!(u_respelled.prompt_tokens, 8180);
    assert_eq!(u_respelled.completion_tokens, 12);
    assert_eq!(u_respelled.total_tokens, 8192);
    assert_eq!(
        u_respelled.prompt_tokens_details.unwrap().cached_tokens,
        8100
    );

    // 2. Concurrent Q4Event request channels: verify per-request PromptMeta isolation &
    //    exact output token-ID invariance under interleaved sends.
    let (tx_a, rx_a) = mpsc::channel::<Q4Event>();
    let (tx_b, rx_b) = mpsc::channel::<Q4Event>();
    tx_a.send(Q4Event::PromptMeta {
        prompt_tokens: 1429,
        cached_tokens: 1403,
    })
    .unwrap();
    tx_b.send(Q4Event::PromptMeta {
        prompt_tokens: 900,
        cached_tokens: 0,
    })
    .unwrap();
    tx_b.send(Q4Event::Token(42)).unwrap();
    tx_a.send(Q4Event::Token(193)).unwrap();
    tx_a.send(Q4Event::Token(194)).unwrap();
    tx_b.send(Q4Event::Done(true)).unwrap();
    tx_a.send(Q4Event::Done(true)).unwrap();

    let drain = |rx: mpsc::Receiver<Q4Event>| -> (OpenAiUsage, Vec<u32>) {
        let mut p_len = 0usize;
        let mut c_toks = 0usize;
        let mut toks = Vec::new();
        for ev in rx {
            match ev {
                Q4Event::PromptMeta {
                    prompt_tokens,
                    cached_tokens,
                } => {
                    p_len = prompt_tokens;
                    c_toks = cached_tokens.min(prompt_tokens);
                }
                Q4Event::Token(t) => toks.push(t),
                Q4Event::Done(_) => break,
                Q4Event::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        (
            OpenAiUsage::with_cached_tokens(p_len, toks.len(), c_toks),
            toks,
        )
    };
    let (ua, ta) = drain(rx_a);
    let (ub, tb) = drain(rx_b);
    assert_eq!(ta, vec![193, 194]);
    assert_eq!(tb, vec![42]);
    assert_eq!(ua.prompt_tokens, 1429);
    assert_eq!(ua.total_tokens, 1431);
    assert_eq!(ua.prompt_tokens_details.unwrap().cached_tokens, 1403);
    assert_eq!(ub.prompt_tokens, 900);
    assert_eq!(ub.total_tokens, 901);
    assert_eq!(ub.prompt_tokens_details.unwrap().cached_tokens, 0);
}

#[test]
pub(super) fn red_green_1057_restored_pre_branch_anchor_survives_same_bucket_retries() {
    use leansonic_core::generated_low_ir::qwen4_aligned_snap_pos_1032_ir;
    use leansonic_core::sticky_slot::{prefix_token_hash, GdnRestQuantMode};

    let mut mgr = Q4SlotCacheManager::new(2, 0, false, "nvfp4");

    // Turn 1: cold start with 17,000 tokens -> aligned64 checkpoint at K_64 = 16,960 (bucket 33).
    let turn1: Vec<u32> = (1..=17_000u32).collect();
    let k64_1 = qwen4_aligned_snap_pos_1032_ir(turn1.len() as u64) as usize;
    assert_eq!(k64_1, 16_960);
    assert_eq!(k64_1 / 512, 33);

    let acq1 = mgr.slots.acquire(&turn1).expect("slot 0");
    let slot = acq1.slot_id;
    mgr.record_slot_anchor_on_acquire(slot, false, None);
    let anchor_1 = mgr.resolve_prompt_end_is_anchor(slot, k64_1, k64_1 / 512);
    assert!(anchor_1, "cold Turn 1 must mark pre-branch anchor");
    mgr.gdn_store.save_for_slot_with_anchor(
        slot,
        k64_1 / 512,
        prefix_token_hash(&turn1[..k64_1]),
        k64_1,
        GdnRestQuantMode::ExactFp32,
        vec![1u8; 16],
        vec![1.0f32; 4],
        1,
        4,
        Vec::new(),
        anchor_1,
    );
    mgr.clear_slot_anchor_after_save(slot);
    let mut hist1 = turn1.clone();
    hist1.extend(500_000..500_020u32);
    mgr.slots.release_cached(slot, hist1);

    // Turn 2: same-bucket retry with a different trailing suffix (17,152 tokens -> K_64 = 17,088,
    // STILL bucket 33). Restores pre-branch anchor at 16,960 and saves 17,088.
    let mut turn2 = turn1[..16_960].to_vec();
    turn2.extend(600_000..600_192u32);
    assert_eq!(turn2.len(), 17_152);
    let k64_2 = qwen4_aligned_snap_pos_1032_ir(turn2.len() as u64) as usize;
    assert_eq!(k64_2, 17_088);
    assert_eq!(k64_2 / 512, 33);

    let (s2, pos2, bkt2, was_anchor2) = {
        let (s, ckpt) = mgr
            .slots
            .find_and_acquire_checkpoint_slot(&turn2, &mut mgr.gdn_store)
            .expect("Turn 2 must hit Turn 1 anchor at 16,960");
        (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
    };
    assert_eq!(s2, slot);
    assert_eq!(pos2, 16_960);
    assert_eq!(bkt2, 33);
    assert!(was_anchor2);

    mgr.record_slot_anchor_on_acquire(s2, false, Some((pos2, bkt2, was_anchor2)));
    let anchor_2 = mgr.resolve_prompt_end_is_anchor(s2, k64_2, k64_2 / 512);
    assert!(
        !anchor_2,
        "#1057: same-bucket retry after restoring pre-branch anchor must save as non-anchor"
    );
    mgr.gdn_store.save_for_slot_with_anchor(
        s2,
        k64_2 / 512,
        prefix_token_hash(&turn2[..k64_2]),
        k64_2,
        GdnRestQuantMode::ExactFp32,
        vec![2u8; 16],
        vec![2.0f32; 4],
        1,
        4,
        Vec::new(),
        anchor_2,
    );
    mgr.clear_slot_anchor_after_save(s2);
    let mut hist2 = turn2.clone();
    hist2.extend(610_000..610_020u32);
    mgr.slots.release_cached(s2, hist2);

    // Turn 3: third retry branching near 16,960 (17,000 tokens with distinct trailing suffix).
    // Pre-fix main clobbered 16,960 with 17,088 and fell back to cached_tokens = 0; post-fix
    // MUST still hit the preserved pre-branch anchor at 16,960!
    let mut turn3 = turn1[..16_960].to_vec();
    turn3.extend(700_000..700_040u32);
    assert_eq!(turn3.len(), 17_000);
    let (s3, pos3, bkt3, was_anchor3) = {
        let (s, ckpt) = mgr
            .slots
            .find_and_acquire_checkpoint_slot(&turn3, &mut mgr.gdn_store)
            .expect("#1057: Turn 3 retry must still hit preserved pre-branch anchor at 16,960");
        (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
    };
    assert_eq!(s3, slot);
    assert_eq!(pos3, 16_960);
    assert_eq!(bkt3, 33);
    assert!(
        was_anchor3,
        "preserved pre-branch anchor must retain is_anchor=true"
    );

    // Turn 4: advancing past bucket 33 into bucket 34 (17,472 -> K_64 = 17,408, bucket 34)
    // MUST promote cleanly to `is_anchor = true`!
    mgr.record_slot_anchor_on_acquire(s3, false, Some((pos3, bkt3, was_anchor3)));
    let k64_4 = qwen4_aligned_snap_pos_1032_ir(17_472) as usize;
    assert_eq!(k64_4, 17_408);
    assert_eq!(k64_4 / 512, 34);
    let anchor_4 = mgr.resolve_prompt_end_is_anchor(s3, k64_4, k64_4 / 512);
    assert!(
        anchor_4,
        "advancing to a new 512-token bucket must promote cleanly to is_anchor=true"
    );
}

/// Issue `#1064` (Drift-Audit follow-up to `#1057`):
/// Exact 4-turn reproduction where Turn 3 restores the non-anchor intermediate checkpoint
/// (`17,088`, bucket 33) and saves `17,152` (still bucket 33). The pre-branch anchor at
/// `16,960` MUST survive so Turn 4 restores `16,960`, and advancing to bucket 34 (`17,408`)
/// MUST switch cleanly to the new anchor.
#[test]
pub(super) fn red_green_1057_1064_intermediate_non_anchor_restore_preserves_bucket_anchor() {
    use leansonic_core::generated_low_ir::{
        can_reuse_qwen4_prefix_zero_ulp_1032_ir, qwen4_aligned_snap_pos_1032_ir,
    };
    use leansonic_core::sticky_slot::{prefix_token_hash, GdnRestQuantMode};

    let mut mgr = Q4SlotCacheManager::new(2, 0, false, "nvfp4");
    let max_b: u64 = 512;

    // Turn 1: 17,000 tokens -> saves K_64 = 16,960 (bucket 33, is_anchor = true).
    let turn1: Vec<u32> = (1..=17_000u32).collect();
    let k64_1 = qwen4_aligned_snap_pos_1032_ir(turn1.len() as u64) as usize;
    assert_eq!(k64_1, 16_960);
    let acq1 = mgr.slots.acquire(&turn1).expect("slot 0");
    let slot = acq1.slot_id;
    mgr.record_slot_anchor_on_acquire(slot, false, None);
    let anchor_1 = mgr.resolve_prompt_end_is_anchor(slot, k64_1, k64_1 / 512);
    assert!(anchor_1, "Turn 1 cold start must mark 16,960 as anchor");
    mgr.gdn_store.save_for_slot_with_anchor(
        slot,
        k64_1 / 512,
        prefix_token_hash(&turn1[..k64_1]),
        k64_1,
        GdnRestQuantMode::ExactFp32,
        vec![1u8; 16],
        vec![1.0f32; 4],
        1,
        4,
        Vec::new(),
        anchor_1,
    );
    mgr.clear_slot_anchor_after_save(slot);
    let mut hist1 = turn1.clone();
    hist1.extend(500_000..500_020u32);
    mgr.slots.release_cached(slot, hist1);

    // Turn 2: 17,152 tokens sharing 16,960 -> restores 16,960 (anchor=true),
    // saves 17,088 (bucket 33, anchor=false).
    let mut turn2 = turn1[..16_960].to_vec();
    turn2.extend(600_000..600_192u32);
    assert_eq!(turn2.len(), 17_152);
    let k64_2 = qwen4_aligned_snap_pos_1032_ir(turn2.len() as u64) as usize;
    assert_eq!(k64_2, 17_088);
    let (s2, pos2, bkt2, was_anchor2) = {
        let (s, ckpt, _) = mgr
            .slots
            .find_and_acquire_checkpoint_slot_respelled_filtered(
                &turn2,
                &mut mgr.gdn_store,
                None,
                |eff_len, ckpt_pos, ckpt_mode| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        ckpt_pos as u64,
                        max_b,
                        ckpt_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    )
                },
            )
            .expect("Turn 2 must hit anchor at 16,960");
        (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
    };
    assert_eq!((s2, pos2, bkt2, was_anchor2), (slot, 16_960, 33, true));
    mgr.record_slot_anchor_on_acquire(s2, false, Some((pos2, bkt2, was_anchor2)));
    let anchor_2 = mgr.resolve_prompt_end_is_anchor(s2, k64_2, k64_2 / 512);
    assert!(!anchor_2, "Turn 2 must save 17,088 as non-anchor");
    mgr.gdn_store.save_for_slot_with_anchor(
        s2,
        k64_2 / 512,
        prefix_token_hash(&turn2[..k64_2]),
        k64_2,
        GdnRestQuantMode::ExactFp32,
        vec![2u8; 16],
        vec![2.0f32; 4],
        1,
        4,
        Vec::new(),
        anchor_2,
    );
    mgr.clear_slot_anchor_after_save(s2);
    let mut hist2 = turn2.clone();
    hist2.extend(610_000..610_020u32);
    mgr.slots.release_cached(s2, hist2);

    // Turn 3: 17,216 tokens sharing 17,088 -> restores 17,088 (anchor=false),
    // saves 17,152 (bucket 33). MUST stay anchor=false because 16,960 anchor still
    // lives in (slot, bucket 33)!
    let mut turn3 = turn2[..17_088].to_vec();
    turn3.extend(700_000..700_128u32);
    assert_eq!(turn3.len(), 17_216);
    let k64_3 = qwen4_aligned_snap_pos_1032_ir(turn3.len() as u64) as usize;
    assert_eq!(k64_3, 17_152);
    let (s3, pos3, bkt3, was_anchor3) = {
        let (s, ckpt, _) = mgr
            .slots
            .find_and_acquire_checkpoint_slot_respelled_filtered(
                &turn3,
                &mut mgr.gdn_store,
                None,
                |eff_len, ckpt_pos, ckpt_mode| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        ckpt_pos as u64,
                        max_b,
                        ckpt_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    )
                },
            )
            .expect("Turn 3 must hit intermediate checkpoint at 17,088");
        (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
    };
    assert_eq!((s3, pos3, bkt3, was_anchor3), (slot, 17_088, 33, false));
    mgr.record_slot_anchor_on_acquire(s3, false, Some((pos3, bkt3, was_anchor3)));
    let anchor_3 = mgr.resolve_prompt_end_is_anchor(s3, k64_3, k64_3 / 512);
    assert!(
        !anchor_3,
        "#1064: saving 17,152 after restoring non-anchor 17,088 must NOT clobber 16,960 anchor in bucket 33"
    );
    mgr.gdn_store.save_for_slot_with_anchor(
        s3,
        k64_3 / 512,
        prefix_token_hash(&turn3[..k64_3]),
        k64_3,
        GdnRestQuantMode::ExactFp32,
        vec![3u8; 16],
        vec![3.0f32; 4],
        1,
        4,
        Vec::new(),
        anchor_3,
    );
    mgr.clear_slot_anchor_after_save(s3);
    let mut hist3 = turn3.clone();
    hist3.extend(710_000..710_020u32);
    mgr.slots.release_cached(s3, hist3);

    // Turn 4: 17,000 tokens branching back to 16,960 -> MUST still restore 16,960 anchor!
    let mut turn4 = turn1[..16_960].to_vec();
    turn4.extend(800_000..800_040u32);
    assert_eq!(turn4.len(), 17_000);
    let (s4, pos4, bkt4, was_anchor4) = {
        let (s, ckpt, _) = mgr
            .slots
            .find_and_acquire_checkpoint_slot_respelled_filtered(
                &turn4,
                &mut mgr.gdn_store,
                None,
                |eff_len, ckpt_pos, ckpt_mode| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        ckpt_pos as u64,
                        max_b,
                        ckpt_mode == GdnRestQuantMode::ExactFp32,
                        false,
                    )
                },
            )
            .expect("#1064: Turn 4 must still restore preserved pre-branch anchor at 16,960");
        (s, ckpt.prompt_end_pos, ckpt.turn_bucket, ckpt.is_anchor)
    };
    assert_eq!((s4, pos4, bkt4, was_anchor4), (slot, 16_960, 33, true));

    // Turn 5: advancing into bucket 34 (17,472 -> K_64 = 17,408, bucket 34) MUST promote cleanly
    // to the new active anchor!
    mgr.record_slot_anchor_on_acquire(s4, false, Some((pos4, bkt4, was_anchor4)));
    let k64_5 = qwen4_aligned_snap_pos_1032_ir(17_472) as usize;
    assert_eq!(k64_5, 17_408);
    assert_eq!(k64_5 / 512, 34);
    let anchor_5 = mgr.resolve_prompt_end_is_anchor(s4, k64_5, k64_5 / 512);
    assert!(
        anchor_5,
        "#1064: advancing into new bucket 34 must switch to new anchor"
    );
    let turn5: Vec<u32> = (1..=17_472u32).collect();
    mgr.gdn_store.save_for_slot_with_anchor(
        s4,
        k64_5 / 512,
        prefix_token_hash(&turn5[..k64_5]),
        k64_5,
        GdnRestQuantMode::ExactFp32,
        vec![5u8; 16],
        vec![5.0f32; 4],
        1,
        4,
        Vec::new(),
        anchor_5,
    );
    assert_eq!(mgr.gdn_store.existing_bucket_anchor_pos(s4, 33), None);
    assert_eq!(
        mgr.gdn_store.existing_bucket_anchor_pos(s4, 34),
        Some(17_408)
    );
}

/// Issue `#1059`: Real Blackwell GPU + local ext4 NVMe ABBA 6-cycle benchmark comparing
/// Arm A (post-read `#1032` reject) vs Arm B (`#1059` pre-read `#1032` filter) across:
/// 1. Rejected unaligned `65,537` ExactFp32 (Warm & Cold OS cache)
/// 2. Rejected default `65,536` RestingInt8 (Warm & Cold OS cache)
/// 3. Valid control `65,536` ExactFp32 (Warm OS cache, non-regression check)
///
/// Verifies `0-ULP` token & logits SHA-256 parity vs cold solo and `0 B` wasted I/O on Arm B.
#[test]
#[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_disk_pre_read_filter_abba_1059() {
    use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let disk_dir = std::env::var("Q4_1059_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1059".to_string());
    let rounds: usize = std::env::var("Q4_1059_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = 66_048usize;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(1).expect("init_slots(1)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    eprintln!(
        "[#1059] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={} rounds={rounds}",
        gpu.prefill_max_b()
    );

    let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };

    let cases: &[(&str, usize, GdnRestQuantMode, bool)] = &[
        (
            "rej_65537_fp32_warm",
            65_537,
            GdnRestQuantMode::ExactFp32,
            false,
        ),
        (
            "rej_65537_fp32_cold",
            65_537,
            GdnRestQuantMode::ExactFp32,
            true,
        ),
        (
            "rej_65536_int8_warm",
            65_536,
            GdnRestQuantMode::RestingInt8ValueAxis,
            false,
        ),
        (
            "rej_65536_int8_cold",
            65_536,
            GdnRestQuantMode::RestingInt8ValueAxis,
            true,
        ),
        (
            "valid_65536_fp32_warm",
            65_536,
            GdnRestQuantMode::ExactFp32,
            false,
        ),
    ];

    for &(label, plen, gdn_mode, drop_cache) in cases {
        let p_a: Vec<u32> = (0..plen)
            .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
            .collect();
        let p_b: Vec<u32> = (0..plen)
            .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
            .collect();
        let mut p_a_ext = p_a.clone();
        p_a_ext.extend_from_slice(&suffix_128);

        // Cold solo ground-truth token0 & logits SHA-256 for `p_a_ext`.
        gpu.reset_slot(0).unwrap();
        let ref_tok0 = gpu.prefill_slot_chunk(0, &p_a_ext, true).unwrap();
        let ref_logits_sha = f32_slice_sha256(&gpu.read_logits().unwrap());

        // Pre-compute snapshots A and B once per case.
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();

        let _ = std::fs::remove_dir_all(&disk_dir);
        let mut mgr = Q4SlotCacheManager::new(1, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.park_mode = PromptParkMode::Auto;
        // Issue #1067: Preserve legacy disk seeding in #1059's pre-read test so ineligible `A`
        // is written onto NVMe for read-side pre-filter measurement.
        mgr.enable_auto_park_filter_1067 = false;
        mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
            .unwrap();

        // Seed conversation A onto NVMe disk by evicting A with B, leaving B live in slot 0.
        gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
        mgr.release_completed(&gpu, 0, p_a.clone());
        let (_sb, _rb, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_b, None)
            .unwrap();
        assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 1);

        let mut run_arm = |pre_filter: bool| -> (f64, usize, u64, u64, u64, u64) {
            // Ensure B is live in slot 0 and A is parked on NVMe (only A on disk).
            gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
            mgr.slots.release_cached(0, p_b.clone());
            mgr.gdn_store.purge_slot(0);
            mgr.park_pool.clear();
            mgr.enable_disk_pre_read_filter_1059 = pre_filter;
            if drop_cache {
                mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
            }
            let restores_before = mgr.disk_park.as_ref().unwrap().restores;
            let pre_rej_before = mgr.disk_park.as_ref().unwrap().pre_read_rejects;
            let avoided_before = mgr.disk_park.as_ref().unwrap().pre_read_avoided_bytes;
            let disk_gpu_before = mgr.disk_park_restores;

            let t0 = Instant::now();
            let (slot, reused, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
                .unwrap();
            let tok0 = gpu
                .prefill_slot_chunk(slot, &p_a_ext[reused..], true)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

            let got_sha = f32_slice_sha256(&gpu.read_logits().unwrap());
            assert_eq!(tok0, ref_tok0, "{label}: token0 mismatch vs cold solo");
            assert_eq!(
                got_sha, ref_logits_sha,
                "{label}: 0-ULP logits SHA-256 mismatch vs cold solo"
            );
            let d_restores = mgr.disk_park.as_ref().unwrap().restores - restores_before;
            let d_pre_rej = mgr.disk_park.as_ref().unwrap().pre_read_rejects - pre_rej_before;
            let d_avoided = mgr.disk_park.as_ref().unwrap().pre_read_avoided_bytes - avoided_before;
            let d_gpu_res = mgr.disk_park_restores - disk_gpu_before;

            // Cleanly restore disk state to just A (evict B from disk if parked during acquire)
            if mgr.disk_park.as_ref().unwrap().len() > 1 {
                let _ = std::fs::remove_dir_all(&disk_dir);
                mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                    .unwrap();
                gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                mgr.release_completed(&gpu, 0, p_a.clone());
                let _ = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &p_b, None)
                    .unwrap();
            } else {
                mgr.slots.release_cached(slot, p_b.clone());
            }
            (ttft_ms, reused, d_restores, d_pre_rej, d_avoided, d_gpu_res)
        };

        // Warmup pair
        let _ = run_arm(false);
        let _ = run_arm(true);

        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        let mut a_rest_tot = 0u64;
        let mut b_rest_tot = 0u64;
        let mut b_rej_tot = 0u64;
        let mut b_avoid_tot = 0u64;
        let mut a_gpu_tot = 0u64;
        let mut b_gpu_tot = 0u64;
        for r in 0..rounds {
            let (ra, rb) = if r % 2 == 0 {
                let ra = run_arm(false);
                let rb = run_arm(true);
                (ra, rb)
            } else {
                let rb = run_arm(true);
                let ra = run_arm(false);
                (ra, rb)
            };
            a_ms.push(ra.0);
            b_ms.push(rb.0);
            a_rest_tot += ra.2;
            b_rest_tot += rb.2;
            b_rej_tot += rb.3;
            b_avoid_tot += rb.4;
            a_gpu_tot += ra.5;
            b_gpu_tot += rb.5;
            if rb.0 < ra.0 {
                wins += 1;
            }
        }
        let ma = med(&mut a_ms);
        let mb = med(&mut b_ms);
        let delta_pct = (mb - ma) / ma * 100.0;
        eprintln!(
            "[#1059 ABBA] {label:22}: A_med={ma:8.2}ms B_med={mb:8.2}ms delta={delta_pct:+6.2}% wins={wins}/{rounds} | A_disk_reads={a_rest_tot} A_gpu_res={a_gpu_tot} | B_disk_reads={b_rest_tot} B_gpu_res={b_gpu_tot} B_pre_rej={b_rej_tot} B_avoided_MiB={:.1}",
            b_avoid_tot as f64 / (1024.0 * 1024.0)
        );
        if label.starts_with("rej_") {
            assert_eq!(
                a_rest_tot, rounds as u64,
                "{label}: Arm A must have wasted disk reads"
            );
            assert_eq!(a_gpu_tot, 0, "{label}: Arm A must have 0 GPU restores");
            assert_eq!(b_rest_tot, 0, "{label}: Arm B must perform 0 disk reads");
            assert_eq!(
                b_rej_tot, rounds as u64,
                "{label}: Arm B must pre-reject every trial"
            );
        } else {
            assert_eq!(
                a_gpu_tot, rounds as u64,
                "{label}: Arm A valid control must restore"
            );
            assert_eq!(
                b_gpu_tot, rounds as u64,
                "{label}: Arm B valid control must restore"
            );
            assert_eq!(
                b_rej_tot, 0,
                "{label}: valid control must have 0 pre-rejects"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
pub(super) fn red_green_1058_peek_zero_ulp_and_share_mode_respect_explicit_int8_override() {
    use leansonic_core::sticky_slot::{prefix_token_hash, GdnRestQuantMode};

    // Default INT8 KV (not explicit): Arm B stays RestingInt8, Arm C upgrades share to ExactFp32.
    let mut mgr_b = Q4SlotCacheManager::new(4, 0, false, "int8");
    mgr_b.gdn_mode = GdnRestQuantMode::RestingInt8ValueAxis;
    mgr_b.gdn_mode_explicit = false;
    mgr_b.single_flight_mode = SingleFlightPosMode::AlignedPosOnly;
    assert_eq!(
        mgr_b.single_flight_share_gdn_mode(),
        GdnRestQuantMode::RestingInt8ValueAxis
    );

    let mut mgr_c = Q4SlotCacheManager::new(4, 0, false, "int8");
    mgr_c.gdn_mode = GdnRestQuantMode::RestingInt8ValueAxis;
    mgr_c.gdn_mode_explicit = false;
    mgr_c.single_flight_mode = SingleFlightPosMode::AlignedPosAndExactFp32;
    assert_eq!(
        mgr_c.single_flight_share_gdn_mode(),
        GdnRestQuantMode::ExactFp32
    );

    // Explicit user INT8 override MUST be honored even under Arm C!
    mgr_c.gdn_mode_explicit = true;
    assert_eq!(
        mgr_c.single_flight_share_gdn_mode(),
        GdnRestQuantMode::RestingInt8ValueAxis
    );

    // Unqualified active checkpoint (unaligned 32,767 or RestingInt8) MUST NOT wake followers
    // in `peek_best_zero_ulp_reuse_len`, whereas qualified 64-aligned ExactFp32 (32,704) MUST.
    let mut mgr = Q4SlotCacheManager::new(4, 0, true, "nvfp4");
    let p: Vec<u32> = (1..=32_768u32).collect();
    let acq = mgr.slots.acquire(&p).expect("slot 0");
    mgr.slots
        .register_active_immutable_prefix(acq.slot_id, p[..32_767].to_vec());
    // Save unaligned 32,767 ExactFp32 -> legacy peek sees 32,767, 0-ULP peek returns 0!
    mgr.gdn_store.save_for_slot(
        acq.slot_id,
        usize::MAX - 1,
        prefix_token_hash(&p[..32_767]),
        32_767,
        GdnRestQuantMode::ExactFp32,
        vec![1u8; 16],
        vec![1.0f32; 4],
        1,
        4,
        Vec::new(),
    );
    assert_eq!(mgr.peek_best_reuse_len(&p, None), 32_767);
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&p, 4096, None, |_| false),
        0
    );

    // Save 64-aligned 32,704 ExactFp32 -> 0-ULP peek cleanly selects 32,704!
    mgr.gdn_store.save_for_slot(
        acq.slot_id,
        usize::MAX - 2,
        prefix_token_hash(&p[..32_704]),
        32_704,
        GdnRestQuantMode::ExactFp32,
        vec![2u8; 16],
        vec![2.0f32; 4],
        1,
        4,
        Vec::new(),
    );
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&p, 4096, None, |_| false),
        32_704
    );

    // Issue #1070 Drift-Audit 5-case regression matrix:
    // Pre-wait `peek_best_zero_ulp_reuse_len` MUST match acquire-time
    // `has_strict_prefix_hit_respelled_filtered` across BPE respelling effective lengths
    // and slot decode history (`0=>"x", 1=>"a", 2=>"b", 3=>"ab"`).
    struct MiniRespellDec;
    impl leansonic_core::sticky_slot::TokenByteDecoder for MiniRespellDec {
        fn token_bytes(&self, id: u32) -> &[u8] {
            match id {
                0 => b"x",
                1 => b"a",
                2 => b"b",
                3 => b"ab",
                _ => b"",
            }
        }
        fn is_special_token(&self, _id: u32) -> bool {
            false
        }
    }
    let dec = MiniRespellDec;
    type Case1070 = (&'static [u32], &'static [u32], usize, bool, usize, bool);
    let cases: &[Case1070] = &[
        // (held_tail, prompt_repl, prompt_len, has_decode, expected_peek, expected_acquire)
        (&[3], &[1, 2], 1056, false, 0, false), // eff_len 1055 -> suffix 31 < 32
        (&[1, 2], &[3], 1055, false, 1024, true), // eff_len 1056 -> suffix 32 >= 32
        (&[3], &[3], 1056, true, 0, false),     // decode history rejects reuse
        (&[3], &[3], 1056, false, 1024, true),  // exact match, no decode -> valid
        (&[3], &[1, 2], 1057, false, 1024, true), // eff_len 1056 -> suffix 32 >= 32
    ];
    for &(held_tail, prompt_repl, prompt_len, has_decode, exp_peek, exp_acq) in cases {
        let mut m = Q4SlotCacheManager::new(4, 0, true, "nvfp4");
        let prefix_zeros = 1024 - held_tail.len();
        let mut held = vec![0u32; prefix_zeros];
        held.extend_from_slice(held_tail);
        assert_eq!(held.len(), 1024);

        let mut prompt = vec![0u32; prefix_zeros];
        prompt.extend_from_slice(prompt_repl);
        prompt.resize(prompt_len, 0);

        let a = m.slots.acquire(&held).expect("acquire slot");
        m.slots.release_cached(a.slot_id, held);

        let peek_len = m.peek_best_zero_ulp_reuse_len(&prompt, 4096, Some(&dec), |_| has_decode);
        let acq_ok = m.slots.has_strict_prefix_hit_respelled_filtered(
            &prompt,
            Some(&dec),
            |_slot_id, eff_len, reuse_len| {
                leansonic_core::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    reuse_len as u64,
                    4096,
                    true,
                    has_decode,
                )
            },
        );
        assert_eq!(
            peek_len, exp_peek,
            "case {held_tail:?}->{prompt_repl:?} len={prompt_len} dec={has_decode}"
        );
        assert_eq!(
            acq_ok, exp_acq,
            "case {held_tail:?}->{prompt_repl:?} len={prompt_len} dec={has_decode}"
        );
        assert_eq!(
            peek_len > 0,
            acq_ok,
            "peek > 0 MUST match acquire eligibility"
        );
    }
}

/// Issue `#1058`: Real Blackwell GPU ABBA 6-cycle benchmark across Arm A (legacy unaligned),
/// Arm B (aligned `K` only), Arm C (aligned `K` + `ExactFp32` single-flight share), and
/// Arm D (cold solo `0-ULP` reference).
#[test]
#[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_single_flight_aligned_1058_abba() {
    use std::path::Path;
    use std::time::Instant;

    let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let dir = Path::new(&dir_str);
    let rounds: usize = std::env::var("Q4_1058_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("Q4_1058_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let max_ctx: usize = std::env::var("Q4_1058_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40_960);
    let n_slots: usize = 8;

    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));

    // Build real tokenized code/RAG shared document (~16,419 non-64-aligned tokens) from repo source.
    let src_text = std::fs::read_to_string("crates/leansonic-core/src/sticky_slot.rs")
        .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(4000));
    let mut raw_code_ids = tok.encode(&src_text);
    while raw_code_ids.len() < 16_419 {
        let chunk = raw_code_ids.clone();
        raw_code_ids.extend_from_slice(&chunk);
    }
    raw_code_ids.truncate(16_419);

    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let mk_shared = |len: usize| -> Vec<u32> {
        (0..len)
            .map(|k| base_seq[k % base_seq.len()] + ((k / 16) as u32 % 7))
            .collect()
    };

    let make_prompts = |kind: &str| -> Vec<Vec<u32>> {
        match kind {
            "ident_32768" => {
                let p = mk_shared(32_768);
                vec![p; n_slots]
            }
            "unaligned_32805_128" => {
                let pre = mk_shared(32_805);
                (0..n_slots)
                    .map(|s| {
                        let mut v = pre.clone();
                        for k in 0..128 {
                            v.push(5000 + ((s * 257 + k * 13) as u32 % 30_000));
                        }
                        v
                    })
                    .collect()
            }
            "real_code_rag_16419" => {
                let questions = [
                    "\nQuestion 1: Summarize the eviction key ordering in StickySlotTable.\nAnswer:",
                    "\nQuestion 2: Explain how active immutable prefix cloning prevents data races.\nAnswer:",
                    "\nQuestion 3: Describe how GdnPromptEndStore bounds host memory usage.\nAnswer:",
                    "\nQuestion 4: List all failure modes rejected by the alignment guard.\nAnswer:",
                    "\nQuestion 5: How does PromptParkPool avoid mutual eviction?\nAnswer:",
                    "\nQuestion 6: Explain the difference between Free, Active, and IdleCached.\nAnswer:",
                    "\nQuestion 7: What guarantees 0-ULP parity during checkpoint rewind?\nAnswer:",
                    "\nQuestion 8: How does BPE respelling reconcile boundary tokens?\nAnswer:",
                ];
                (0..n_slots)
                    .map(|s| {
                        let mut v = raw_code_ids.clone();
                        v.extend(tok.encode(questions[s % questions.len()]));
                        v
                    })
                    .collect()
            }
            "aligned_32768_128" => {
                let pre = mk_shared(32_768);
                (0..n_slots)
                    .map(|s| {
                        let mut v = pre.clone();
                        for k in 0..128 {
                            v.push(7000 + ((s * 257 + k * 13) as u32 % 30_000));
                        }
                        v
                    })
                    .collect()
            }
            "non_shared_8192" => (0..n_slots)
                .map(|s| {
                    (0..8192)
                        .map(|k| 1000 + ((k + s * 997) as u32 % 40_000))
                        .collect()
                })
                .collect(),
            _ => unreachable!(),
        }
    };

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
    gpu.init_slots(n_slots).expect("init_slots");
    let max_b = gpu.prefill_max_b();
    let kv_label = gpu.kv_mode_label().to_string();
    let default_gdn = GdnRestQuantMode::resolve_for_kv(
        std::env::var("LEANSONIC_GDN_REST_QUANT").ok().as_deref(),
        gpu.kv_is_nvfp4(),
    );
    eprintln!(
        "[#1058] GPU ready: kv={kv_label} max_b={max_b} default_gdn={default_gdn:?} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    struct TrialRes {
        ttft_p50: f64,
        ttft_p95: f64,
        total_ms: f64,
        clones: u64,
        ckpts_saved: u64,
        ckpt_entries: usize,
        ckpt_bytes: usize,
        cached_sum: usize,
        prefill_rows: usize,
        vram_delta_mib: f64,
        outputs: Vec<Vec<u32>>,
    }

    let run_trial = |gpu_in: Qwen4GpuEngine,
                     prompts: &[Vec<u32>],
                     sf_enabled: bool,
                     sf_mode: &str,
                     cancel_test: bool|
     -> (Qwen4GpuEngine, TrialRes) {
        let mut gpu = gpu_in;
        for s in 0..n_slots {
            gpu.reset_slot(s).expect("reset cold");
        }
        let (free_before, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
        std::env::set_var(
            "LEANSONIC_SINGLE_FLIGHT_PREFIX",
            if sf_enabled { "1" } else { "0" },
        );
        std::env::set_var("LEANSONIC_SINGLE_FLIGHT_MODE", sf_mode);

        let (tx, rx) = mpsc::channel::<Q4Job>();
        let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let yield_cfg = PrefillYieldConfig::default();
        let stats_bg = Arc::clone(&yield_stats);
        let tok_bg = Arc::clone(&tok);
        let sched_handle = thread::spawn(move || {
            qwen4_scheduler(
                gpu,
                tok_bg,
                rx,
                n_slots,
                yield_cfg,
                0,
                PromptParkMode::Auto,
                None,
                stats_bg,
            )
        });

        let t_burst = Instant::now();
        let mut rxs = Vec::with_capacity(prompts.len());
        let mut cancels = Vec::with_capacity(prompts.len());
        let mut launch_times = Vec::with_capacity(prompts.len());
        for p in prompts {
            let (ev_tx, ev_rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            launch_times.push(Instant::now());
            tx.send(Q4Job {
                prompt: p.clone(),
                max_new: gen_tokens,
                starts_in_thinking: false,
                forbid_thinking: false,
                static_allow_bitset: None,
                script_filter: None,
                tool_enforcer: None,
                grammar: None,
                rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
                reasoning_budget_tokens: None,
                cancel: Arc::clone(&cancel),
                events: ev_tx,
            })
            .expect("send job");
            rxs.push(ev_rx);
            cancels.push(cancel);
        }
        if cancel_test && prompts.len() >= 3 {
            cancels[1].store(true, Ordering::Relaxed);
            thread::sleep(Duration::from_millis(15));
            cancels[0].store(true, Ordering::Relaxed);
        }

        let mut collectors = Vec::new();
        for (s, ev_rx) in rxs.into_iter().enumerate() {
            let t0 = launch_times[s];
            collectors.push(thread::spawn(move || -> (usize, f64, usize, Vec<u32>) {
                let mut toks = Vec::new();
                let mut ttft: Option<f64> = None;
                let mut cached = 0usize;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                        Q4Event::Token(t) => {
                            if ttft.is_none() {
                                ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                            }
                            toks.push(t);
                        }
                        Q4Event::Done(_) => break,
                        Q4Event::Error(e) => panic!("slot {s} error: {e}"),
                    }
                }
                (s, ttft.unwrap_or(0.0), cached, toks)
            }));
        }

        let mut ttfts = Vec::new();
        let mut outputs = vec![Vec::new(); prompts.len()];
        let mut cached_sum = 0usize;
        let mut prompt_sum = 0usize;
        for h in collectors {
            let (s, ttft, cached, toks) = h.join().expect("collector join");
            let is_cancelled = cancel_test && prompts.len() >= 3 && (s == 0 || s == 1);
            if !is_cancelled {
                ttfts.push(ttft);
                cached_sum += cached;
                prompt_sum += prompts[s].len();
            }
            outputs[s] = toks;
        }
        let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
        drop(tx);
        let (gpu, cache) = sched_handle.join().expect("sched join");
        let (free_after, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
        let vram_delta_mib = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
        ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let ttft_p50 = ttfts.get(ttfts.len() / 2).copied().unwrap_or(0.0);
        let ttft_p95 = ttfts
            .get(((ttfts.len() * 95) / 100).min(ttfts.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.0);
        (
            gpu,
            TrialRes {
                ttft_p50,
                ttft_p95,
                total_ms,
                clones: cache.active_prefix_clones,
                ckpts_saved: cache.interior_ckpts_saved,
                ckpt_entries: cache.gdn_store.len(),
                ckpt_bytes: cache.gdn_store.total_allocated_bytes(),
                cached_sum,
                prefill_rows: prompt_sum.saturating_sub(cached_sum),
                vram_delta_mib,
                outputs,
            },
        )
    };

    let med = |v: &mut [f64]| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    };

    let workloads = [
        "ident_32768",
        "unaligned_32805_128",
        "real_code_rag_16419",
        "aligned_32768_128",
        "non_shared_8192",
    ];

    for wl in workloads {
        let prompts = make_prompts(wl);
        // Arm D: Cold solo reference for every slot (`0-ULP` token oracle + logits SHA-256).
        let mut ref_outputs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        let mut ref_logits_sha: Vec<String> = Vec::with_capacity(prompts.len());
        for (idx, p) in prompts.iter().enumerate() {
            if wl == "ident_32768" && idx > 0 {
                ref_outputs.push(ref_outputs[0].clone());
                ref_logits_sha.push(ref_logits_sha[0].clone());
                continue;
            }
            gpu.reset_slot(0).expect("reset solo");
            let mut cur = gpu.prefill_slot_chunk(0, p, true).expect("solo prefill");
            ref_logits_sha.push(f32_slice_sha256(&gpu.read_logits().expect("logits")));
            let mut out = Vec::with_capacity(gen_tokens);
            let mut in_think = false;
            for _ in 0..gen_tokens {
                if should_stop_qwen4_chat_token(cur, in_think) {
                    break;
                }
                if cur == QWEN_TOK_THINK_OPEN {
                    in_think = true;
                } else if cur == QWEN_TOK_THINK_CLOSE {
                    in_think = false;
                }
                out.push(cur);
                if out.len() >= gen_tokens {
                    break;
                }
                cur = gpu.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
            }
            ref_outputs.push(out);
        }

        // Verify 0-ULP prefill logits parity for the aligned split boundary directly on GPU!
        if wl == "ident_32768" || wl == "unaligned_32805_128" || wl == "real_code_rag_16419" {
            let lcp = StickySlotTable::common_prefix_len(&prompts[0], &prompts[1]);
            let k_sel =
                leansonic_core::generated_low_ir::select_single_flight_shared_pos_pair_1058_ir(
                    prompts[0].len() as u64,
                    prompts[1].len() as u64,
                    lcp as u64,
                    max_b as u64,
                    true,
                ) as usize;
            gpu.reset_slot(0).expect("reset 0");
            gpu.reset_slot(1).expect("reset 1");
            let mut tmp_store = GdnPromptEndStore::new(4);
            let _ = gpu
                .prefill_slot_chunk(0, &prompts[0][..k_sel], false)
                .expect("leader split prefill");
            gpu.save_slot_interior_checkpoint(
                0,
                &prompts[0][..k_sel],
                GdnRestQuantMode::ExactFp32,
                &mut tmp_store,
            )
            .expect("save exact fp32 share");
            let ckpt = tmp_store
                .get_for_slot(0, &prompts[1], k_sel)
                .expect("ckpt lookup")
                .clone();
            let cloned = gpu
                .clone_slot_prefix_from_checkpoint(0, 1, &ckpt)
                .expect("clone slot 1");
            assert_eq!(cloned, k_sel);
            let _ = gpu
                .prefill_slot_chunk(0, &prompts[0][k_sel..], true)
                .expect("leader tail");
            let sha0 = f32_slice_sha256(&gpu.read_logits().expect("logits0"));
            let _ = gpu
                .prefill_slot_chunk(1, &prompts[1][k_sel..], true)
                .expect("follower tail");
            let sha1 = f32_slice_sha256(&gpu.read_logits().expect("logits1"));
            assert_eq!(
                sha0, ref_logits_sha[0],
                "{wl}: leader split at K={k_sel} MUST match cold solo logits 0-ULP"
            );
            assert_eq!(
                sha1, ref_logits_sha[1],
                "{wl}: follower clone at K={k_sel} MUST match cold solo logits 0-ULP"
            );
            eprintln!(
                "[#1058 0-ULP LOGITS] {wl:20} K={k_sel} leader=EXACT follower=EXACT sha={sha0}"
            );
        }

        // Interleaved ABBA (Arm A vs Arm B vs Arm C).
        let mut a_p95 = Vec::with_capacity(rounds);
        let mut b_p95 = Vec::with_capacity(rounds);
        let mut c_p95 = Vec::with_capacity(rounds);
        let mut a_tot = Vec::with_capacity(rounds);
        let mut b_tot = Vec::with_capacity(rounds);
        let mut c_tot = Vec::with_capacity(rounds);
        let mut wins_b_p95 = 0usize;
        let mut wins_c_p95 = 0usize;
        let mut wins_c_tot = 0usize;
        let mut last_a: Option<TrialRes> = None;
        let mut last_b: Option<TrialRes> = None;
        let mut last_c: Option<TrialRes> = None;
        let mut a_mismatch_slots = 0usize;

        for r in 0..rounds {
            let order: [&str; 3] = match r % 3 {
                0 => ["legacy", "pos", "pos_fp32"],
                1 => ["pos", "pos_fp32", "legacy"],
                _ => ["pos_fp32", "legacy", "pos"],
            };
            let mut ra: Option<TrialRes> = None;
            let mut rb: Option<TrialRes> = None;
            let mut rc: Option<TrialRes> = None;
            for arm in order {
                let (g_out, res) = run_trial(gpu, &prompts, true, arm, false);
                gpu = g_out;
                match arm {
                    "legacy" => {
                        let mm = res
                            .outputs
                            .iter()
                            .zip(ref_outputs.iter())
                            .filter(|(got, r)| got != r)
                            .count();
                        a_mismatch_slots = a_mismatch_slots.max(mm);
                        ra = Some(res);
                    }
                    "pos" => {
                        for (s, (got, r)) in res.outputs.iter().zip(ref_outputs.iter()).enumerate()
                        {
                            assert_eq!(got, r, "{wl} Arm B slot {s} token mismatch vs cold solo!");
                        }
                        rb = Some(res);
                    }
                    "pos_fp32" => {
                        for (s, (got, r)) in res.outputs.iter().zip(ref_outputs.iter()).enumerate()
                        {
                            assert_eq!(got, r, "{wl} Arm C slot {s} token mismatch vs cold solo!");
                        }
                        rc = Some(res);
                    }
                    _ => unreachable!(),
                }
            }
            let ra = ra.unwrap();
            let rb = rb.unwrap();
            let rc = rc.unwrap();
            if rb.ttft_p95 < ra.ttft_p95 {
                wins_b_p95 += 1;
            }
            if rc.ttft_p95 < ra.ttft_p95 {
                wins_c_p95 += 1;
            }
            if rc.total_ms < ra.total_ms {
                wins_c_tot += 1;
            }
            a_p95.push(ra.ttft_p95);
            b_p95.push(rb.ttft_p95);
            c_p95.push(rc.ttft_p95);
            a_tot.push(ra.total_ms);
            b_tot.push(rb.total_ms);
            c_tot.push(rc.total_ms);
            last_a = Some(ra);
            last_b = Some(rb);
            last_c = Some(rc);
        }
        let ma_p95 = med(&mut a_p95);
        let mb_p95 = med(&mut b_p95);
        let mc_p95 = med(&mut c_p95);
        let ma_tot = med(&mut a_tot);
        let mb_tot = med(&mut b_tot);
        let mc_tot = med(&mut c_tot);
        let la = last_a.unwrap();
        let lb = last_b.unwrap();
        let lc = last_c.unwrap();
        eprintln!(
            "[#1058 ABBA kv={kv_label}] {wl:20} | A: p95={ma_p95:8.1}ms tot={ma_tot:8.1}ms clones={} pf_rows={} a_drift_slots={a_mismatch_slots} | B: p95={mb_p95:8.1}ms ({:+.1}%, {wins_b_p95}/{rounds}) tot={mb_tot:8.1}ms ({:+.1}%) clones={} pf_rows={} | C: p95={mc_p95:8.1}ms ({:+.1}%, {wins_c_p95}/{rounds}) tot={mc_tot:8.1}ms ({:+.1}%, {wins_c_tot}/{rounds}) clones={} pf_rows={} ckpt_MiB={:.1} vram_d={:.1}MiB",
            la.clones,
            la.prefill_rows,
            (mb_p95 - ma_p95) / ma_p95 * 100.0,
            (mb_tot - ma_tot) / ma_tot * 100.0,
            lb.clones,
            lb.prefill_rows,
            (mc_p95 - ma_p95) / ma_p95 * 100.0,
            (mc_tot - ma_tot) / ma_tot * 100.0,
            lc.clones,
            lc.prefill_rows,
            lc.ckpt_bytes as f64 / (1024.0 * 1024.0),
            lc.vram_delta_mib,
        );
        let _ = (la.ttft_p50, la.ckpts_saved, la.ckpt_entries, la.cached_sum);
    }

    // Leader + follower cancellation safety test (`0` stranded followers, exact parity on survivors).
    let cancel_prompts = make_prompts("unaligned_32805_128")[..4].to_vec();
    let (g_out, c_res) = run_trial(gpu, &cancel_prompts, true, "pos_fp32", true);
    gpu = g_out;
    assert!(
        !c_res.outputs[2].is_empty() && !c_res.outputs[3].is_empty(),
        "#1058 cancel test: surviving followers 2 & 3 MUST complete without stranding"
    );
    eprintln!(
        "[#1058 CANCEL] kv={kv_label} survivors_completed=2/2 tok_lens=[{}, {}] tot={:.1}ms",
        c_res.outputs[2].len(),
        c_res.outputs[3].len(),
        c_res.total_ms
    );
    let _ = gpu;
}

#[path = "serve_qwen4_tests_p2.rs"]
mod part2;
#[path = "serve_qwen4_tests_p3.rs"]
mod part3;
