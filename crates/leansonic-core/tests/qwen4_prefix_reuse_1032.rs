//! Issue #1032: Qwen4 thinking-off empty `<think></think>` history, HTTP worker thread
//! CUDA context binding (`cuCtxSetCurrent`), and `0-ULP` monolithic vs split vs strict prefix
//! reuse vs 64-aligned `ExactFp32` in-prefill snapshot verification & 6-cycle ABBA suite.

#[test]
fn cpu_1032_lean_low_ir_zero_ulp_reuse_guard() {
    use leansonic_core::generated_low_ir::{
        can_reuse_qwen4_prefix_zero_ulp_1032_ir, qwen4_aligned_snap_pos_1032_ir,
    };

    // 1. K_64(N) bounds
    assert_eq!(qwen4_aligned_snap_pos_1032_ir(0), 0);
    assert_eq!(qwen4_aligned_snap_pos_1032_ir(511), 0);
    for n in [512u64, 513, 1024, 1166, 1400, 1408, 2048, 4096, 4527, 16384] {
        let k = qwen4_aligned_snap_pos_1032_ir(n);
        assert_eq!(k % 64, 0, "K_64({n})={k} not 64-aligned");
        assert!(
            k >= 64 && k + 32 <= n && n <= k + 95,
            "K_64({n})={k} out of range"
        );
    }

    let max_b = 2048u64;
    // 2. Rejects RestingInt8, post-decode GEMV, non-64-aligned splits, short tails, non-strict prefix
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1429, 1344, max_b, false, false
    )); // INT8
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1429, 1344, max_b, true, true
    )); // decode GEMV
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1429, 1403, max_b, true, false
    )); // unaligned + tail<32
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1200, 1166, max_b, true, false
    )); // unaligned
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1200, 1184, max_b, true, false
    )); // unaligned + tail=16
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1400, 1400, max_b, true, false
    )); // non-strict
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1400, 0, max_b, true, false
    )); // zero reuse
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        2060, 1344, max_b, true, false
    )); // full tail=12<32 vs suf tail=716>=32

    // 3. Accepts exact 64-aligned ExactFp32 snapshots on resend & follow-up (1K & 4K+)
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1400, 1344, max_b, true, false
    )); // 1K resend
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        1429, 1344, max_b, true, false
    )); // 1K follow-up
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        4527, 4480, max_b, true, false
    )); // 4K resend
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        4561, 4480, max_b, true, false
    )); // 4K follow-up
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        2060, 2048, max_b, true, false
    )); // exact max_b boundary!

    // 4. Short prompt (< 32): allows pure prefill splits with both sides >= 3
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        24, 12, max_b, true, false
    ));
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        24, 13, max_b, true, false
    ));
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        24, 2, max_b, true, false
    ));
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        24, 22, max_b, true, false
    ));
}

#[test]
#[ignore = "Requires Blackwell GPU (RTX PRO 4500 32GB) + Qwen4-35B-A3B NVFP4 weights (Issue #1032)"]
fn gpu_qwen4_1032_e2e_zero_ulp_worker_thread_and_abba() {
    use leansonic_core::generated_low_ir::{
        can_reuse_qwen4_prefix_zero_ulp_1032_ir, qwen4_aligned_snap_pos_1032_ir,
    };
    use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
    use leansonic_core::qwen_bpe::{
        PrefixTokenCache, QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END,
    };
    use leansonic_core::sticky_slot::{GdnPromptEndStore, GdnRestQuantMode};
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    let weights_dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory");
    let tok_path = std::env::var("Q4_TEST_TOKENIZER_PATH")
        .unwrap_or_else(|_| format!("{weights_dir}/tokenizer.json"));
    let tok = QwenBpeTokenizer::load_from_file(Path::new(&tok_path)).expect("load tokenizer");

    let build_table = |tag: &str, rows: usize, target_bin: usize| -> String {
        let mut s = format!("{tag}. Read these records.\n");
        for j in 0..rows {
            s.push_str(&format!("Bin {:03} holds {} red boxes.\n", j, j + 120));
        }
        s.push_str(&format!(
            "What is in bin {:03}? Answer only the number.",
            target_bin
        ));
        s
    };
    let turn2_user =
        "Now change topics. Explain cycle detection in detail and give examples in 300 words.";

    // 1K (~1.4K) and 4K+ (~4.5K) conversations encoded with the REAL #1032 encoder (cached == uncached)
    let mut bpe_cache = PrefixTokenCache::new(16, 65536);
    let table_1k = build_table("Report 0", 96, 42);
    let t1_1k = tok.encode_qwen4_chat_turns_cached(&mut bpe_cache, &[("user", &table_1k)], "off");
    assert_eq!(
        t1_1k,
        tok.encode_qwen4_chat_turns(&[("user", &table_1k)], "off")
    );
    let t2_1k = tok.encode_qwen4_chat_turns_cached(
        &mut bpe_cache,
        &[
            ("user", &table_1k),
            ("assistant", "162"),
            ("user", turn2_user),
        ],
        "off",
    );
    assert_eq!(
        t2_1k,
        tok.encode_qwen4_chat_turns(
            &[
                ("user", &table_1k),
                ("assistant", "162"),
                ("user", turn2_user),
            ],
            "off"
        )
    );
    assert!(
        t2_1k.starts_with(&t1_1k),
        "1K Turn 1 ({}) MUST be exact prefix of Turn 2 ({})",
        t1_1k.len(),
        t2_1k.len()
    );

    let table_4k = build_table("Report 4K", 320, 142);
    let t1_4k = tok.encode_qwen4_chat_turns_cached(&mut bpe_cache, &[("user", &table_4k)], "off");
    let t2_4k = tok.encode_qwen4_chat_turns_cached(
        &mut bpe_cache,
        &[
            ("user", &table_4k),
            ("assistant", "262"),
            ("user", turn2_user),
        ],
        "off",
    );
    assert!(
        t2_4k.starts_with(&t1_4k),
        "4K Turn 1 ({}) MUST be exact prefix of Turn 2 ({})",
        t1_4k.len(),
        t2_4k.len()
    );

    println!(
        "[#1032 E2E] 1K: t1={} t2={} K64={} | 4K: t1={} t2={} K64={}",
        t1_1k.len(),
        t2_1k.len(),
        qwen4_aligned_snap_pos_1032_ir(t1_1k.len() as u64),
        t1_4k.len(),
        t2_4k.len(),
        qwen4_aligned_snap_pos_1032_ir(t1_4k.len() as u64),
    );

    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 8192).expect("load gpu");
    gpu.init_slots(2).expect("init slots");
    gpu.set_forbid_thinking(true);

    let decode_n = |g: &mut Qwen4GpuEngine, first_tok: u32, n: usize| -> Vec<u32> {
        let mut out = vec![first_tok];
        let mut cur = first_tok;
        while out.len() < n && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            cur = g.forward_token(cur, true).expect("forward_token");
            out.push(cur);
        }
        out
    };

    let assert_0ulp = |name: &str, a: &[f32], b: &[f32], ta: &[u32], tb: &[u32]| {
        assert_eq!(a.len(), b.len());
        let mut max_ulp = 0u32;
        let mut diff_cnt = 0usize;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let u = x.to_bits().abs_diff(y.to_bits());
            if u > max_ulp {
                max_ulp = u;
            }
            if u > 0 {
                diff_cnt += 1;
            }
        }
        assert_eq!(
            max_ulp, 0,
            "[{name}] FAILED 0-ULP logits: max_ulp={max_ulp}, diff_elems={diff_cnt}"
        );
        assert_eq!(ta, tb, "[{name}] FAILED generated token parity");
        println!(
            "  [PASS 0-ULP] {name:<34} max_ulp=0 diff_elems=0 tokens={}/{}",
            ta.len(),
            tb.len()
        );
    };

    // Part A: Monolithic baselines vs In-Prefill K_64 Snapshot + Fresh HTTP Worker Thread Reuse (1K & 4K+)
    let gpu_arc = Arc::new(Mutex::new(gpu));
    for (tag, t1, t2) in [("1K", &t1_1k, &t2_1k), ("4K", &t1_4k, &t2_4k)] {
        let (lg_t1_mono, toks_t1_mono, lg_t2_mono, toks_t2_mono, max_b) = {
            let mut g = gpu_arc.lock().unwrap();
            g.reset_slot(0).unwrap();
            let ft1 = g.prefill_slot(0, t1).unwrap();
            let lg1 = g.read_logits().unwrap();
            let tk1 = decode_n(&mut g, ft1, 16);

            g.reset_slot(0).unwrap();
            let ft2 = g.prefill_slot(0, t2).unwrap();
            let lg2 = g.read_logits().unwrap();
            let tk2 = decode_n(&mut g, ft2, 96);
            let mb = g.prefill_max_b() as u64;
            (lg1, tk1, lg2, tk2, mb)
        };

        // Run Turn 1 -> decode answer (sets slot_has_decode_tokens=true!) -> drain K_64 ExactFp32 snapshot
        let mut store = GdnPromptEndStore::new(4);
        let k64 = {
            let mut g = gpu_arc.lock().unwrap();
            g.reset_slot(0).unwrap();
            let ft1 = g.prefill_slot(0, t1).unwrap();
            let snap_pos = g
                .save_slot_aligned64_checkpoint_with_anchor(0, t1, &mut store, true)
                .expect("save align64")
                .expect("expected align64 snap");
            assert_eq!(
                snap_pos,
                qwen4_aligned_snap_pos_1032_ir(t1.len() as u64) as usize
            );
            // Simulate Turn 1 answer decode ("162" / "262")
            let mut cur = ft1;
            for _ in 0..3 {
                cur = g.forward_token(cur, true).unwrap();
            }
            assert!(g.slot_has_decode_tokens(0), "slot must be marked decoded");
            // Live post-decode strict reuse MUST be rejected by Lean 4 SSOT predicate!
            assert!(
                !can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    t2.len() as u64,
                    g.slot_pos(0) as u64,
                    max_b,
                    true,
                    g.slot_has_decode_tokens(0),
                ),
                "post-decode live slot MUST be rejected"
            );
            snap_pos
        };

        // Fresh HTTP worker thread (NO CUDA context bound!) performs Follow-up Turn 2 via K_64 restore!
        let ckpt_t2 = store.get_for_slot(0, t2, k64).expect("ckpt t2").clone();
        let gpu_w1 = Arc::clone(&gpu_arc);
        let t2_owned = t2.clone();
        let (lg_t2_reuse, toks_t2_reuse, pos_after_t2) = std::thread::spawn(move || {
            let mut g = gpu_w1.lock().unwrap();
            assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                t2_owned.len() as u64,
                ckpt_t2.prompt_end_pos as u64,
                g.prefill_max_b() as u64,
                ckpt_t2.mode == GdnRestQuantMode::ExactFp32,
                false,
            ));
            let restored = g
                .restore_slot_prompt_end_checkpoint(0, &ckpt_t2)
                .expect("fresh thread restore_slot_prompt_end_checkpoint");
            assert_eq!(restored, k64);
            assert!(!g.slot_has_decode_tokens(0));
            assert_eq!(g.slot_pos(0), k64);
            let ft = g
                .prefill_slot_chunk(0, &t2_owned[k64..], true)
                .expect("fresh thread prefill_slot_chunk");
            let lg = g.read_logits().expect("fresh thread read_logits");
            let toks = decode_n(&mut g, ft, 96);
            (lg, toks, g.slot_pos(0))
        })
        .join()
        .expect("worker thread 1 panicked");
        assert_eq!(pos_after_t2, t2.len() + toks_t2_reuse.len() - 1);
        assert_0ulp(
            &format!("{tag}_WorkerThread_FollowUp_K64"),
            &lg_t2_mono,
            &lg_t2_reuse,
            &toks_t2_mono,
            &toks_t2_reuse,
        );

        // Fresh HTTP worker thread performs Resend of Turn 1 via K_64 restore!
        let ckpt_t1 = store.get_for_slot(0, t1, k64).expect("ckpt t1").clone();
        let gpu_w2 = Arc::clone(&gpu_arc);
        let t1_owned = t1.clone();
        let (lg_t1_resend, toks_t1_resend) = std::thread::spawn(move || {
            let mut g = gpu_w2.lock().unwrap();
            let restored = g
                .restore_slot_prompt_end_checkpoint(0, &ckpt_t1)
                .expect("fresh thread resend restore");
            assert_eq!(restored, k64);
            let ft = g
                .prefill_slot_chunk(0, &t1_owned[k64..], true)
                .expect("fresh thread resend prefill");
            let lg = g.read_logits().expect("fresh thread resend logits");
            let toks = decode_n(&mut g, ft, 16);
            (lg, toks)
        })
        .join()
        .expect("worker thread 2 panicked");
        assert_0ulp(
            &format!("{tag}_WorkerThread_Resend_K64"),
            &lg_t1_mono,
            &lg_t1_resend,
            &toks_t1_mono,
            &toks_t1_resend,
        );

        // Fresh HTTP worker thread live strict-prefix continuation (0 decode tokens, 64-aligned)
        let gpu_w3 = Arc::clone(&gpu_arc);
        let t2_live = t2.clone();
        let (lg_live, toks_live) = std::thread::spawn(move || {
            let mut g = gpu_w3.lock().unwrap();
            g.reset_slot(0).unwrap();
            let _ = g.prefill_slot_chunk(0, &t2_live[..k64], false).unwrap();
            assert!(!g.slot_has_decode_tokens(0));
            drop(g);
            // Spawn ANOTHER brand-new thread that does NOT call reset_slot!
            let gpu_w4 = Arc::clone(&gpu_w3);
            let suf = t2_live[k64..].to_vec();
            std::thread::spawn(move || {
                let mut g2 = gpu_w4.lock().unwrap();
                assert_eq!(g2.slot_pos(0), k64);
                let ft = g2
                    .prefill_slot_chunk(0, &suf, true)
                    .expect("strict live reuse on fresh worker thread must not fail with CUDA 201");
                let lg = g2
                    .read_logits()
                    .expect("read_logits on fresh worker thread");
                let toks = decode_n(&mut g2, ft, 96);
                (lg, toks)
            })
            .join()
            .expect("worker thread 4 panicked")
        })
        .join()
        .expect("worker thread 3 panicked");
        assert_0ulp(
            &format!("{tag}_FreshThread_LiveStrict_NoReset"),
            &lg_t2_mono,
            &lg_live,
            &toks_t2_mono,
            &toks_live,
        );
    }

    // Part B: 6-Cycle Interleaved ABBA (First Turn, Follow-up, Resend) on 1K and 4K+
    let mut g = gpu_arc.lock().unwrap();
    let median = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        if n % 2 == 1 {
            s[n / 2]
        } else {
            0.5 * (s[n / 2 - 1] + s[n / 2])
        }
    };

    let n_cycles: usize = std::env::var("Q4_1032_ABBA_CYCLES")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(6);
    if n_cycles == 0 {
        println!("[#1032 E2E] Q4_1032_ABBA_CYCLES=0 -> skipping ABBA loop (memcheck mode)");
        return;
    }
    for (tag, t1, t2) in [("1K", &t1_1k, &t2_1k), ("4K", &t1_4k, &t2_4k)] {
        let k64 = qwen4_aligned_snap_pos_1032_ir(t1.len() as u64) as usize;
        // Warmup
        g.reset_slot(0).unwrap();
        let _ = g.prefill_slot(0, t1).unwrap();
        let mut store = GdnPromptEndStore::new(4);
        let _ = g
            .save_slot_aligned64_checkpoint_with_anchor(0, t1, &mut store, true)
            .unwrap();
        let ckpt_t1 = store.get_for_slot(0, t1, k64).unwrap().clone();
        let ckpt_t2 = store.get_for_slot(0, t2, k64).unwrap().clone();

        // 1. First Turn ABBA: Arm A (cold prefill + legacy RestingInt8 prompt_end save) vs Arm B (cold prefill with K_64 in-prefill snap + ExactFp32 K_64 drain)
        // Also measure pure TTFT (prefill_slot to Token 0, before post-token-0 D2H save)
        let mut ft_ttft_a = Vec::new();
        let mut ft_ttft_b = Vec::new();
        let mut ft_tot_a = Vec::new();
        let mut ft_tot_b = Vec::new();
        for cyc in 0..n_cycles {
            let order = if cyc % 2 == 0 {
                [false, true, true, false]
            } else {
                [true, false, false, true]
            };
            for is_b in order {
                g.reset_slot(0).unwrap();
                let mut tmp_store = GdnPromptEndStore::new(4);
                let t0 = Instant::now();
                let tok0 = g.prefill_slot(0, t1).unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if is_b {
                    let _ = g
                        .save_slot_aligned64_checkpoint_with_anchor(0, t1, &mut tmp_store, true)
                        .unwrap();
                    let tot_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    ft_ttft_b.push(ttft_ms);
                    ft_tot_b.push(tot_ms);
                } else {
                    g.save_slot_prompt_end_checkpoint(
                        0,
                        t1,
                        GdnRestQuantMode::RestingInt8ValueAxis,
                        &mut tmp_store,
                    )
                    .unwrap();
                    let tot_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    ft_ttft_a.push(ttft_ms);
                    ft_tot_a.push(tot_ms);
                }
                let _ = tok0;
            }
        }
        let med_ttft_a = median(&ft_ttft_a);
        let med_ttft_b = median(&ft_ttft_b);
        let med_tot_a = median(&ft_tot_a);
        let med_tot_b = median(&ft_tot_b);
        println!(
            "[ABBA {tag} FirstTurn ({} tok)] TTFT A={med_ttft_a:.2}ms B={med_ttft_b:.2}ms ({:+.2}%) | Total(+save) A={med_tot_a:.2}ms B={med_tot_b:.2}ms ({:+.2}%)",
            t1.len(),
            (med_ttft_b - med_ttft_a) / med_ttft_a * 100.0,
            (med_tot_b - med_tot_a) / med_tot_a * 100.0,
        );

        // 2. Follow-up Turn ABBA: Arm A (cold recompute t2) vs Arm B (restore K_64 ExactFp32 + prefill t2[k64..])
        let mut fu_a = Vec::new();
        let mut fu_b = Vec::new();
        let mut fu_wins = 0usize;
        for cyc in 0..n_cycles {
            let mut cyc_a = Vec::new();
            let mut cyc_b = Vec::new();
            let order = if cyc % 2 == 0 {
                [false, true, true, false]
            } else {
                [true, false, false, true]
            };
            for is_b in order {
                if !is_b {
                    g.reset_slot(0).unwrap();
                    let t0 = Instant::now();
                    let _ = g.prefill_slot(0, t2).unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    cyc_a.push(ms);
                    fu_a.push(ms);
                } else {
                    // Ensure KV [0..k64) is live on slot 0 (as after Turn 1)
                    g.reset_slot(0).unwrap();
                    let _ = g.prefill_slot(0, t1).unwrap();
                    let t0 = Instant::now();
                    let r = g.restore_slot_prompt_end_checkpoint(0, &ckpt_t2).unwrap();
                    assert_eq!(r, k64);
                    let _ = g.prefill_slot_chunk(0, &t2[k64..], true).unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    cyc_b.push(ms);
                    fu_b.push(ms);
                }
            }
            if median(&cyc_b) < median(&cyc_a) {
                fu_wins += 1;
            }
        }
        let ma = median(&fu_a);
        let mb = median(&fu_b);
        println!(
            "[ABBA {tag} FollowUp  ({}/{} reused)] Cold A={ma:.2}ms Reuse B={mb:.2}ms ({:.2}x, {:+.2}%, wins={fu_wins}/{n_cycles})",
            k64,
            t2.len(),
            ma / mb,
            (mb - ma) / ma * 100.0,
        );

        // 3. Resend Turn ABBA: Arm A (cold recompute t1) vs Arm B (restore K_64 ExactFp32 + prefill t1[k64..])
        let mut rs_a = Vec::new();
        let mut rs_b = Vec::new();
        let mut rs_wins = 0usize;
        for cyc in 0..n_cycles {
            let mut cyc_a = Vec::new();
            let mut cyc_b = Vec::new();
            let order = if cyc % 2 == 0 {
                [false, true, true, false]
            } else {
                [true, false, false, true]
            };
            for is_b in order {
                if !is_b {
                    g.reset_slot(0).unwrap();
                    let t0 = Instant::now();
                    let _ = g.prefill_slot(0, t1).unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    cyc_a.push(ms);
                    rs_a.push(ms);
                } else {
                    g.reset_slot(0).unwrap();
                    let _ = g.prefill_slot(0, t1).unwrap();
                    let t0 = Instant::now();
                    let r = g.restore_slot_prompt_end_checkpoint(0, &ckpt_t1).unwrap();
                    assert_eq!(r, k64);
                    let _ = g.prefill_slot_chunk(0, &t1[k64..], true).unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    cyc_b.push(ms);
                    rs_b.push(ms);
                }
            }
            if median(&cyc_b) < median(&cyc_a) {
                rs_wins += 1;
            }
        }
        let ma = median(&rs_a);
        let mb = median(&rs_b);
        println!(
            "[ABBA {tag} Resend    ({}/{} reused)] Cold A={ma:.2}ms Reuse B={mb:.2}ms ({:.2}x, {:+.2}%, wins={rs_wins}/{n_cycles})",
            k64,
            t1.len(),
            ma / mb,
            (mb - ma) / ma * 100.0,
        );
    }
}
