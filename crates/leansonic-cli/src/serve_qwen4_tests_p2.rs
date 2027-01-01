use super::*;

/// Issue `#1046`: Real Blackwell GPU ABBA 6-cycle benchmark comparing Arm A (`Δ=0`, legacy),
/// Arm B (`Δ=4,096`), and Arm C (`Δ=8,192`) on competing `IdleCached` live strict prefix vs
/// another slot's longer `ExactFp32` GDN checkpoint, including 2-turn alternating roundtrip
/// non-regression, unselected Slot A isolation, and `0-ULP` logits + 128-tok parity vs solo.
#[test]
#[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_idle_ckpt_cost_select_1046_abba() {
    use std::path::Path;
    use std::time::Instant;

    let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let dir = Path::new(&dir_str);
    let rounds: usize = std::env::var("Q4_1046_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("Q4_1046_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let max_ctx: usize = 32_768;

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
    gpu.init_slots(2).expect("init 2 slots");
    let max_b = gpu.prefill_max_b();
    let kv_label = gpu.kv_mode_label().to_string();
    eprintln!(
        "[#1046] GPU ready: kv={kv_label} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    let mk_seq = |len: usize, seed: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 1000 + ((i + seed) as u32 % 30_000))
            .collect()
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

    let run_solo = |gpu: &mut Qwen4GpuEngine, p: &[u32]| -> (Vec<u32>, String) {
        gpu.reset_slot(0).expect("reset solo");
        let mut cur = gpu.prefill_slot_chunk(0, p, true).expect("solo prefill");
        let sha = f32_slice_sha256(&gpu.read_logits().expect("logits"));
        let mut out = vec![cur];
        for _ in 1..gen_tokens {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
            out.push(cur);
        }
        (out, sha)
    };

    // Scenarios: (label, q_len, s_live, d_ckpt, tail_b_len, corrupt_d, int8_ckpt, check_roundtrip)
    let scenarios = [
        (
            "primary_20571_s2k_d20k",
            20_571,
            2048,
            20_480,
            128,
            false,
            false,
            true,
        ),
        (
            "tool_branch_16512_s4k_d16k",
            16_512,
            4096,
            16_384,
            128,
            false,
            false,
            true,
        ),
        (
            "short_diff_s16k_d18k",
            18_560,
            16_384,
            18_432,
            128,
            false,
            false,
            false,
        ),
        (
            "mismatch_1id_d20k",
            20_571,
            2048,
            20_480,
            128,
            true,
            false,
            false,
        ),
        (
            "int8_ckpt_d20k",
            20_571,
            2048,
            20_480,
            128,
            false,
            true,
            false,
        ),
        ("single_match_s2k", 20_571, 2048, 0, 0, false, false, false),
    ];

    for (label, q_len, s_live, d_ckpt, tail_b_len, corrupt_d, int8_ckpt, check_rt) in scenarios {
        let q = mk_seq(q_len, 0);
        let tok_a = q[..s_live].to_vec();
        let mut tok_b = if d_ckpt > 0 {
            let mut v = q[..d_ckpt].to_vec();
            if corrupt_d {
                v[d_ckpt - 1] += 1;
            }
            for i in 0..tail_b_len {
                v.push(1000 + ((999 + i) as u32 % 30_000));
            }
            v
        } else {
            Vec::new()
        };
        let mut tok_b_turn2 = tok_b.clone();
        if !tok_b_turn2.is_empty() {
            for i in 0..64usize {
                tok_b_turn2.push(2000 + ((333 + i) as u32 % 30_000));
            }
        }
        let mut tok_a_followup = tok_a.clone();
        for i in 0..64usize {
            tok_a_followup.push(3000 + ((777 + i) as u32 % 30_000));
        }

        let (ref_q_toks, ref_q_sha) = run_solo(&mut gpu, &q);
        let (ref_a_toks, ref_a_sha) = run_solo(&mut gpu, &tok_a_followup);
        let ref_b2_sha = if check_rt {
            run_solo(&mut gpu, &tok_b_turn2).1
        } else {
            String::new()
        };

        let run_arm = |gpu: &mut Qwen4GpuEngine, delta: usize| -> (f64, f64, usize, usize) {
            let mut mgr = Q4SlotCacheManager::new(2, 0, gpu.kv_is_nvfp4(), &kv_label);
            mgr.idle_ckpt_prefer_delta = delta;
            gpu.reset_slot(0).expect("reset 0");
            gpu.reset_slot(1).expect("reset 1");

            // Prepare Slot 0 = IdleCached A (prefill only, no decode tokens so live strict-prefix passes #1032).
            let (s0, r0, _) = mgr
                .acquire_and_prepare_respelled(gpu, &tok_a, None)
                .unwrap();
            assert_eq!((s0, r0), (0, 0));
            let _ = gpu.prefill_slot_chunk(0, &tok_a, true).unwrap();

            // Prepare Slot 1 = IdleCached B with checkpoint at `d_ckpt` while Slot 0 is still Active.
            if d_ckpt > 0 {
                let (s1, r1, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &tok_b, None)
                    .unwrap();
                assert_eq!((s1, r1), (1, 0));
                let _ = gpu.prefill_slot_chunk(1, &tok_b[..d_ckpt], false).unwrap();
                let ckpt_mode = if int8_ckpt {
                    GdnRestQuantMode::RestingInt8ValueAxis
                } else {
                    GdnRestQuantMode::ExactFp32
                };
                gpu.save_slot_interior_checkpoint(
                    1,
                    &tok_b[..d_ckpt],
                    ckpt_mode,
                    &mut mgr.gdn_store,
                )
                .unwrap();
                let _ = gpu.prefill_slot_chunk(1, &tok_b[d_ckpt..], true).unwrap();
                mgr.release_completed(gpu, 1, tok_b.clone());
            }
            mgr.release_completed(gpu, 0, tok_a.clone());

            // Turn 1: Measure TTFT for `Q`.
            let t0 = Instant::now();
            let (chosen_slot, reuse_len, _) =
                mgr.acquire_and_prepare_respelled(gpu, &q, None).unwrap();
            let mut cur = gpu
                .prefill_slot_chunk(chosen_slot, &q[reuse_len..], true)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let sha_q = f32_slice_sha256(&gpu.read_logits().unwrap());
            assert_eq!(
                sha_q, ref_q_sha,
                "{label} delta={delta}: Turn 1 Q logits 0-ULP mismatch (slot={chosen_slot} reuse={reuse_len})"
            );
            let mut got_q = vec![cur];
            for _ in 1..gen_tokens {
                cur = gpu
                    .forward_batch_decode_slots(&[chosen_slot], &[cur])
                    .unwrap()[0];
                got_q.push(cur);
            }
            assert_eq!(
                got_q, ref_q_toks,
                "{label} delta={delta}: Turn 1 Q token mismatch"
            );
            let mut hist_q = q.clone();
            hist_q.extend_from_slice(&got_q[..got_q.len().saturating_sub(1)]);
            assert_eq!(
                hist_q.len(),
                gpu.slot_pos(chosen_slot),
                "{label}: hist_q len must match gpu.slot_pos so IdleCached + checkpoints are preserved"
            );
            mgr.release_completed(gpu, chosen_slot, hist_q);

            // If we switched to Slot 1 (B), verify unselected Slot 0 (A) is 100% intact 0-ULP!
            if chosen_slot == 1 {
                let (sa, ra, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &tok_a_followup, None)
                    .unwrap();
                assert_eq!((sa, ra), (0, s_live));
                let mut ca = gpu
                    .prefill_slot_chunk(sa, &tok_a_followup[ra..], true)
                    .unwrap();
                let sha_a = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_a, ref_a_sha,
                    "{label}: unselected Slot A logits mismatch!"
                );
                let mut got_a = vec![ca];
                for _ in 1..gen_tokens {
                    ca = gpu.forward_batch_decode_slots(&[sa], &[ca]).unwrap()[0];
                    got_a.push(ca);
                }
                assert_eq!(
                    got_a, ref_a_toks,
                    "{label}: unselected Slot A token mismatch!"
                );
                let mut hist_a = tok_a_followup.clone();
                hist_a.extend_from_slice(&got_a[..got_a.len().saturating_sub(1)]);
                assert_eq!(hist_a.len(), gpu.slot_pos(sa));
                mgr.release_completed(gpu, sa, hist_a);
            }

            // Turn 2 alternating roundtrip: immediately return to B's old conversation!
            let mut rt_ms = ttft_ms;
            if check_rt {
                let t1 = Instant::now();
                let (sb, rb, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &tok_b_turn2, None)
                    .unwrap();
                let _ = gpu
                    .prefill_slot_chunk(sb, &tok_b_turn2[rb..], true)
                    .unwrap();
                rt_ms += t1.elapsed().as_secs_f64() * 1e3;
                let sha_b2 = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_b2, ref_b2_sha,
                    "{label}: Turn 2 B roundtrip 0-ULP mismatch!"
                );
            }
            (ttft_ms, rt_ms, chosen_slot, reuse_len)
        };

        let mut a_ttft = Vec::with_capacity(rounds);
        let mut b_ttft = Vec::with_capacity(rounds);
        let mut c_ttft = Vec::with_capacity(rounds);
        let mut a_rt = Vec::with_capacity(rounds);
        let mut b_rt = Vec::with_capacity(rounds);
        let mut c_rt = Vec::with_capacity(rounds);
        let mut wins_b = 0usize;
        let mut wins_c = 0usize;
        let mut last_meta = ((0usize, 0usize), (0usize, 0usize), (0usize, 0usize));

        for r in 0..rounds {
            let order = match r % 3 {
                0 => [0usize, 4096, 8192],
                1 => [4096, 8192, 0],
                _ => [8192, 0, 4096],
            };
            let mut ra = (0.0, 0.0, 0, 0);
            let mut rb = (0.0, 0.0, 0, 0);
            let mut rc = (0.0, 0.0, 0, 0);
            for d in order {
                let res = run_arm(&mut gpu, d);
                match d {
                    0 => ra = res,
                    4096 => rb = res,
                    _ => rc = res,
                }
            }
            if rb.0 < ra.0 {
                wins_b += 1;
            }
            if rc.0 < ra.0 {
                wins_c += 1;
            }
            a_ttft.push(ra.0);
            b_ttft.push(rb.0);
            c_ttft.push(rc.0);
            a_rt.push(ra.1);
            b_rt.push(rb.1);
            c_rt.push(rc.1);
            last_meta = ((ra.2, ra.3), (rb.2, rb.3), (rc.2, rc.3));
        }
        let ma = med(&mut a_ttft);
        let mb = med(&mut b_ttft);
        let mc = med(&mut c_ttft);
        let rta = med(&mut a_rt);
        let rtb = med(&mut b_rt);
        let rtc = med(&mut c_rt);
        eprintln!(
            "[#1046 ABBA kv={kv_label}] {label:26} | A(d=0): ttft={ma:6.2}ms rt2={rta:6.2}ms s={} r={} | B(d=4096): ttft={mb:6.2}ms ({:+.1}%, {wins_b}/{rounds}) rt2={rtb:6.2}ms ({:+.1}%) s={} r={} | C(d=8192): ttft={mc:6.2}ms ({:+.1}%, {wins_c}/{rounds}) rt2={rtc:6.2}ms ({:+.1}%) s={} r={}",
            last_meta.0.0,
            last_meta.0.1,
            (mb - ma) / ma * 100.0,
            (rtb - rta) / rta * 100.0,
            last_meta.1.0,
            last_meta.1.1,
            (mc - ma) / ma * 100.0,
            (rtc - rta) / rta * 100.0,
            last_meta.2.0,
            last_meta.2.1,
        );
        let _ = &mut tok_b;
    }
}

/// Real Blackwell GPU 6-cycle interleaved ABBA benchmark & `0-ULP` verifier for Issue `#1045`
/// (Two-Stage Cold Single-Flight Publication for Bimodal LCP Groups: Arm A `min_gap=0` vs
/// Arm B `min_gap=4096`).
#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_two_stage_single_flight_1045_abba() {
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let dir = Path::new(&dir_str);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
    let rounds: usize = std::env::var("Q4_1045_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("Q4_1045_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let only_filter = std::env::var("Q4_1045_ONLY").ok();
    let max_ctx: usize = 40_960;

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
    let max_slots = 16usize;
    gpu.init_slots(max_slots).expect("init 16 slots");
    let max_b = gpu.prefill_max_b();
    let kv_label = gpu.kv_mode_label().to_string();
    let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0");
    eprintln!(
        "[#1045] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    let med = |v: &mut [f64]| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        if n == 0 {
            0.0
        } else if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    };
    let p95 = |v: &mut [f64]| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((v.len() * 95).div_ceil(100))
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };

    let make_1045_bimodal = |c: usize, short_first: bool| -> (Vec<Vec<u32>>, Vec<bool>) {
        let p_long: Vec<u32> = (0..32_768usize)
            .map(|i| 1000 + (i as u32 % 30_000))
            .collect();
        let mk_tail = |offset: usize| -> Vec<u32> {
            (0..128usize)
                .map(|i| 1000 + ((i + offset) as u32 % 30_000))
                .collect()
        };
        let mut prompts = Vec::with_capacity(c);
        let mut is_short = Vec::with_capacity(c);
        let short_pos = if short_first { 0 } else { 1 };
        let mut long_idx = 0usize;
        for s in 0..c {
            if s == short_pos {
                let mut v = p_long[..4_096].to_vec();
                v.extend_from_slice(&mk_tail(888));
                prompts.push(v);
                is_short.push(true);
            } else {
                let off = if long_idx == 0 { 555 } else { 949 + long_idx };
                long_idx += 1;
                let mut v = p_long.clone();
                v.extend_from_slice(&mk_tail(off));
                prompts.push(v);
                is_short.push(false);
            }
        }
        (prompts, is_short)
    };

    // Real-text shared source document (bimodal 4K short vs 16K long + distinct questions).
    let src_text = std::fs::read_to_string("crates/leansonic-core/src/sticky_slot.rs")
        .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(4000));
    let mut real_base = tok.encode(&src_text);
    while real_base.len() < 16_500 {
        let ext = real_base.clone();
        real_base.extend_from_slice(&ext);
    }
    let real_long_p = real_base[..16_384].to_vec();
    let real_short_p = real_base[..4_096].to_vec();
    let mut real_bimodal_prompts = Vec::with_capacity(8);
    let mut real_bimodal_short = Vec::with_capacity(8);
    for s in 0..8usize {
        let q = format!(
            "\nQuestion #{s}: Summarize invariant {s} and explain how boundary checks prevent drift."
        );
        let mut q_ids = tok.encode(&q);
        while q_ids.len() < 128 {
            q_ids.push(1000 + ((s * 31 + q_ids.len()) as u32 % 20_000));
        }
        q_ids.truncate(128);
        if s == 1 {
            let mut v = real_short_p.clone();
            v.extend_from_slice(&q_ids);
            real_bimodal_prompts.push(v);
            real_bimodal_short.push(true);
        } else {
            let mut v = real_long_p.clone();
            v.extend_from_slice(&q_ids);
            real_bimodal_prompts.push(v);
            real_bimodal_short.push(false);
        }
    }

    let (c8_long_first, c8_lf_short) = make_1045_bimodal(8, false);
    let (c16_long_first, c16_lf_short) = make_1045_bimodal(16, false);
    let (c8_short_first, c8_sf_short) = make_1045_bimodal(8, true);
    let c8_uniform: Vec<Vec<u32>> = (0..8usize)
        .map(|s| {
            let mut v: Vec<u32> = (0..32_768usize)
                .map(|i| 1000 + (i as u32 % 30_000))
                .collect();
            for i in 0..128usize {
                v.push(1000 + ((i + 555 + s * 17) as u32 % 30_000));
            }
            v
        })
        .collect();
    let c8_non_shared: Vec<Vec<u32>> = (0..8usize)
        .map(|s| {
            (0..8_320usize)
                .map(|i| 2000 + ((i + s * 1999) as u32 % 30_000))
                .collect()
        })
        .collect();
    let c1_solo = vec![c8_long_first[0].clone()];

    type Workload1045 = (&'static str, Vec<Vec<u32>>, Vec<bool>, bool);
    let workloads: Vec<Workload1045> = vec![
        ("c8_bimodal_long_first", c8_long_first, c8_lf_short, false),
        (
            "c16_bimodal_long_first",
            c16_long_first,
            c16_lf_short,
            false,
        ),
        (
            "c8_real_doc_bimodal",
            real_bimodal_prompts,
            real_bimodal_short,
            false,
        ),
        ("c8_bimodal_short_first", c8_short_first, c8_sf_short, false),
        ("c8_uniform_32k", c8_uniform, vec![false; 8], false),
        ("c8_non_shared_8k", c8_non_shared, vec![false; 8], false),
        ("c1_solo_32k", c1_solo, vec![false; 1], false),
        (
            "c8_bimodal_cancel",
            make_1045_bimodal(8, false).0,
            make_1045_bimodal(8, false).1,
            true,
        ),
    ];

    struct RunMetrics {
        ttft_p50: f64,
        ttft_p95: f64,
        short_ttft_p95: f64,
        short_itl_p95: f64,
        total_ms: f64,
        prefill_rows: usize,
        clones: u64,
        ckpts: u64,
        gdn_mib: f64,
        vram_used_mib: f64,
    }

    let run_once = |gpu_opt: &mut Option<Qwen4GpuEngine>,
                    prompts: &[Vec<u32>],
                    is_short: &[bool],
                    min_gap: usize,
                    cancel_test: bool,
                    refs: &[Vec<u32>]|
     -> RunMetrics {
        let mut g = gpu_opt.take().expect("gpu present");
        let n_slots = prompts.len().max(2);
        for s in 0..max_slots {
            g.reset_slot(s).expect("reset cold");
        }
        std::env::set_var("LEANSONIC_SINGLE_FLIGHT_PREFIX", "1");
        std::env::set_var("LEANSONIC_SINGLE_FLIGHT_MODE", "pos_fp32");
        std::env::set_var(
            "LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP",
            min_gap.to_string(),
        );

        let (tx, rx) = mpsc::channel::<Q4Job>();
        let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let yield_cfg = PrefillYieldConfig::default();
        let stats_bg = Arc::clone(&yield_stats);
        let tok_bg = Arc::clone(&tok);

        // Deterministic same-round barrier: enqueue ALL prompts before spawning scheduler!
        let mut rxs = Vec::with_capacity(prompts.len());
        let mut cancels = Vec::with_capacity(prompts.len());
        for p in prompts {
            let (ev_tx, ev_rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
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
        drop(tx);

        let (free_before, total_vram) = g.ctx.mem_info().unwrap_or((0, 0));
        let t_burst = Instant::now();
        let sched_handle = thread::spawn(move || {
            qwen4_scheduler(
                g,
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

        if cancel_test && prompts.len() >= 4 {
            // Cancel 1 deep follower immediately + leader after 15ms to prove zero deadlock.
            cancels[2].store(true, Ordering::Relaxed);
            thread::sleep(Duration::from_millis(15));
            cancels[0].store(true, Ordering::Relaxed);
        }

        let mut collectors = Vec::new();
        for (s, ev_rx) in rxs.into_iter().enumerate() {
            let t0 = t_burst;
            collectors.push(thread::spawn(
                move || -> (usize, f64, f64, usize, Vec<u32>) {
                    let mut toks = Vec::new();
                    let mut ttft: Option<f64> = None;
                    let mut prev_tok: Option<Instant> = None;
                    let mut itls: Vec<f64> = Vec::new();
                    let mut cached = 0usize;
                    while let Ok(ev) = ev_rx.recv() {
                        match ev {
                            Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                            Q4Event::Token(t) => {
                                let now = Instant::now();
                                if ttft.is_none() {
                                    ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                                } else if let Some(prev) = prev_tok {
                                    itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                                }
                                prev_tok = Some(now);
                                toks.push(t);
                            }
                            Q4Event::Done(_) => break,
                            Q4Event::Error(e) => panic!("slot {s} error: {e}"),
                        }
                    }
                    itls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let itl_p95 = if itls.is_empty() {
                        0.0
                    } else {
                        itls[((itls.len() * 95).div_ceil(100))
                            .saturating_sub(1)
                            .min(itls.len() - 1)]
                    };
                    (s, ttft.unwrap_or(0.0), itl_p95, cached, toks)
                },
            ));
        }

        let mut all_ttft = Vec::new();
        let mut short_ttft = Vec::new();
        let mut short_itl = Vec::new();
        let mut total_prefill_rows = 0usize;
        let mut survivors = 0usize;
        for h in collectors {
            let (s, ttft, itl95, cached, toks) = h.join().expect("collector");
            if cancel_test && (s == 0 || s == 2) {
                continue;
            }
            survivors += 1;
            all_ttft.push(ttft);
            if is_short[s] {
                short_ttft.push(ttft);
                short_itl.push(itl95);
            }
            total_prefill_rows += prompts[s].len().saturating_sub(cached);
            if !refs.is_empty() {
                assert_eq!(
                    toks, refs[s],
                    "slot {s} min_gap={min_gap}: 0-ULP token mismatch vs cold solo!"
                );
            }
        }
        let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
        let (g_back, cache_back) = sched_handle.join().expect("scheduler");
        let (free_after, _) = g_back.ctx.mem_info().unwrap_or((free_before, total_vram));
        let vram_used_mib = total_vram.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
        if cancel_test {
            assert_eq!(
                survivors,
                prompts.len() - 2,
                "all non-cancelled survivors must finish"
            );
        }
        let gdn_mib = cache_back.gdn_store.total_allocated_bytes() as f64 / (1024.0 * 1024.0);
        let clones = cache_back.active_prefix_clones;
        let ckpts = cache_back.interior_ckpts_saved;
        *gpu_opt = Some(g_back);
        RunMetrics {
            ttft_p50: med(&mut all_ttft),
            ttft_p95: p95(&mut all_ttft),
            short_ttft_p95: p95(&mut short_ttft),
            short_itl_p95: p95(&mut short_itl),
            total_ms,
            prefill_rows: total_prefill_rows,
            clones,
            ckpts,
            gdn_mib,
            vram_used_mib,
        }
    };

    let mut gpu_opt = Some(gpu);
    for (label, prompts, is_short, cancel_test) in &workloads {
        if let Some(ref f) = only_filter {
            if !label.contains(f.as_str()) {
                continue;
            }
        }
        // Cold solo 0-ULP reference for every slot in this workload.
        let mut refs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        {
            let g = gpu_opt.as_mut().unwrap();
            for p in prompts {
                g.reset_slot(0).expect("reset solo");
                let mut cur = g.prefill_slot_chunk(0, p, true).expect("solo prefill");
                let mut out = vec![cur];
                for _ in 1..gen_tokens {
                    cur = g.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
                    out.push(cur);
                }
                refs.push(out);
            }
        }

        if *cancel_test {
            let m = run_once(&mut gpu_opt, prompts, is_short, 4096, true, &refs);
            eprintln!(
                "[#1045 CANCEL kv={kv_label} vmm={vmm_on}] {label:24} | PASS (survivors=6/6 0-ULP, total={:.1}ms, rows={}, ckpts={}, gdn={:.1}MiB)",
                m.total_ms, m.prefill_rows, m.ckpts, m.gdn_mib
            );
            continue;
        }

        let mut a_p95 = Vec::with_capacity(rounds);
        let mut b_p95 = Vec::with_capacity(rounds);
        let mut a_tot = Vec::with_capacity(rounds);
        let mut b_tot = Vec::with_capacity(rounds);
        let mut a_st = Vec::with_capacity(rounds);
        let mut b_st = Vec::with_capacity(rounds);
        let mut a_sitl = Vec::with_capacity(rounds);
        let mut b_sitl = Vec::with_capacity(rounds);
        let mut wins_p95 = 0usize;
        let mut wins_tot = 0usize;
        let mut last_a: Option<RunMetrics> = None;
        let mut last_b: Option<RunMetrics> = None;

        for r in 0..rounds {
            let (ma, mb) = if r % 2 == 0 {
                let a = run_once(&mut gpu_opt, prompts, is_short, 0, false, &refs);
                let b = run_once(&mut gpu_opt, prompts, is_short, 4096, false, &refs);
                (a, b)
            } else {
                let b = run_once(&mut gpu_opt, prompts, is_short, 4096, false, &refs);
                let a = run_once(&mut gpu_opt, prompts, is_short, 0, false, &refs);
                (a, b)
            };
            if mb.ttft_p95 < ma.ttft_p95 {
                wins_p95 += 1;
            }
            if mb.total_ms < ma.total_ms {
                wins_tot += 1;
            }
            a_p95.push(ma.ttft_p95);
            b_p95.push(mb.ttft_p95);
            a_tot.push(ma.total_ms);
            b_tot.push(mb.total_ms);
            a_st.push(ma.short_ttft_p95);
            b_st.push(mb.short_ttft_p95);
            a_sitl.push(ma.short_itl_p95);
            b_sitl.push(mb.short_itl_p95);
            last_a = Some(ma);
            last_b = Some(mb);
        }
        let ap = med(&mut a_p95);
        let bp = med(&mut b_p95);
        let at = med(&mut a_tot);
        let bt = med(&mut b_tot);
        let ast = med(&mut a_st);
        let bst = med(&mut b_st);
        let asitl = med(&mut a_sitl);
        let bsitl = med(&mut b_sitl);
        let la = last_a.unwrap();
        let lb = last_b.unwrap();
        eprintln!(
            "[#1045 ABBA kv={kv_label} vmm={vmm_on}] {label:24} | p95: {ap:7.1}->{bp:7.1}ms ({:+.1}%, {wins_p95}/{rounds}) | tot: {at:7.1}->{bt:7.1}ms ({:+.1}%, {wins_tot}/{rounds}) | short_ttft: {ast:5.1}->{bst:5.1}ms | short_itl: {asitl:4.2}->{bsitl:4.2}ms | rows: {}->{} | clones: {}->{} | ckpts: {}->{} | gdn: {:.1}->{:.1}MiB | vram: {:.0}->{:.0}MiB | p50: {:.1}->{:.1}ms",
            (bp - ap) / ap.max(1e-6) * 100.0,
            (bt - at) / at.max(1e-6) * 100.0,
            la.prefill_rows,
            lb.prefill_rows,
            la.clones,
            lb.clones,
            la.ckpts,
            lb.ckpts,
            la.gdn_mib,
            lb.gdn_mib,
            la.vram_used_mib,
            lb.vram_used_mib,
            la.ttft_p50,
            lb.ttft_p50,
        );
    }
}

#[test]
pub(super) fn red_green_1067_pre_evict_filter_exhaustive_and_boundaries() {
    use leansonic_core::generated_low_ir::{
        can_auto_park_zero_ulp_1067_ir, can_reuse_qwen4_prefix_zero_ulp_1032_ir,
    };

    // 1. Exhaustive differential check matching #1067's 1,383,424-case boundary sweep:
    //    Whenever `can_auto_park_zero_ulp_1067_ir(k, fp32) == false`, NO (max_b, suffix)
    //    combination can EVER pass `can_reuse_qwen4_prefix_zero_ulp_1032_ir` (0 false skips!).
    let max_bs = [16u64, 64, 512, 4096, 8192, 18432, 32768];
    let mut total_checked = 0u64;
    let mut total_skipped = 0u64;
    let k_ranges: &[std::ops::RangeInclusive<u64>] = &[0..=129, 65_408..=65_663];
    for r in k_ranges {
        for k in r.clone() {
            for is_fp32 in [false, true] {
                let allow_park = can_auto_park_zero_ulp_1067_ir(k, is_fp32);
                for &max_b in &max_bs {
                    for suffix in 1u64..=256 {
                        total_checked += 1;
                        if !allow_park {
                            total_skipped += 1;
                            assert!(
                                !can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    k + suffix,
                                    k,
                                    max_b,
                                    is_fp32,
                                    false,
                                ),
                                "FALSE SKIP at k={k} fp32={is_fp32} max_b={max_b} suffix={suffix}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(total_checked, 1_383_424);
    assert_eq!(total_skipped, 1_143_296);

    // 2. Crucial non-regression boundary: K=65,600 ExactFp32 MUST NOT be skipped
    //    (rejected at +16 under max_b=18,432, but VALID at +128!).
    assert!(can_auto_park_zero_ulp_1067_ir(65_600, true));
    assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        65_600 + 16,
        65_600,
        18_432,
        true,
        false
    ));
    assert!(can_reuse_qwen4_prefix_zero_ulp_1032_ir(
        65_600 + 128,
        65_600,
        18_432,
        true,
        false
    ));

    // 3. Short prompts (< 64) remain eligible regardless of GDN mode; explicit Stream/Image
    //    bypass is verified via concrete `can_auto_park_zero_ulp_1067_ir` cases.
    for k in 0u64..64 {
        assert!(can_auto_park_zero_ulp_1067_ir(k, false));
        assert!(can_auto_park_zero_ulp_1067_ir(k, true));
    }
    assert!(!can_auto_park_zero_ulp_1067_ir(65_537, true));
    assert!(!can_auto_park_zero_ulp_1067_ir(65_536, false));
    assert!(can_auto_park_zero_ulp_1067_ir(65_536, true));
}

/// Real Blackwell GPU 12-cycle interleaved ABBA benchmark & `0-ULP` verifier for Issue `#1067`
/// (Pre-Eviction `#1032` `0-ULP` Unrestorable Auto-Park Filter: Arm A legacy vs Arm B `#1067`,
/// with `#1059` pre-read filter ON in both arms).
#[test]
#[ignore = "requires physical Blackwell GPU, local ext4 NVMe, and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_pre_evict_zero_ulp_1067_abba() {
    use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let disk_dir = std::env::var("Q4_1067_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1067".to_string());
    let rounds: usize = std::env::var("Q4_1067_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1067_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1067_ONLY").ok();
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = 66_048usize;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(4).expect("init_slots(4)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    eprintln!(
        "[#1067] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={} rounds={rounds} gen={gen_tokens}",
        gpu.prefill_max_b()
    );

    let suffix_128: Vec<u32> = (0..128).map(|i| 500 + i as u32).collect();
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    };

    type Case1067 = (&'static str, usize, GdnRestQuantMode, bool, bool);
    // (label, plen, gdn_mode, use_disk, seed_a_on_disk)
    let cases: &[Case1067] = &[
        (
            "disk_write_only_65537_fp32",
            65_537,
            GdnRestQuantMode::ExactFp32,
            true,
            true,
        ),
        (
            "disk_natural_65537_fp32",
            65_537,
            GdnRestQuantMode::ExactFp32,
            true,
            false,
        ),
        (
            "disk_write_only_65536_int8",
            65_536,
            GdnRestQuantMode::RestingInt8ValueAxis,
            true,
            true,
        ),
        (
            "disk_natural_65536_int8",
            65_536,
            GdnRestQuantMode::RestingInt8ValueAxis,
            true,
            false,
        ),
        (
            "disk_valid_65536_fp32",
            65_536,
            GdnRestQuantMode::ExactFp32,
            true,
            true,
        ),
        (
            "ram_rej_65537_fp32",
            65_537,
            GdnRestQuantMode::ExactFp32,
            false,
            false,
        ),
        (
            "ram_rej_65536_int8",
            65_536,
            GdnRestQuantMode::RestingInt8ValueAxis,
            false,
            false,
        ),
        (
            "ram_valid_65536_fp32",
            65_536,
            GdnRestQuantMode::ExactFp32,
            false,
            false,
        ),
    ];

    for &(label, plen, gdn_mode, use_disk, seed_a_on_disk) in cases {
        if let Some(ref f) = only_filter {
            if !label.contains(f.as_str()) {
                continue;
            }
        }
        let p_a: Vec<u32> = (0..plen)
            .map(|i| 1000 + ((i * 37 + 11) % 30000) as u32)
            .collect();
        let p_b: Vec<u32> = (0..plen)
            .map(|i| 2000 + ((i * 53 + 29) % 30000) as u32)
            .collect();
        let mut p_a_ext = p_a.clone();
        p_a_ext.extend_from_slice(&suffix_128);

        // Cold solo ground-truth token0 + gen_tokens greedy + step logits SHA-256.
        gpu.reset_slot(0).unwrap();
        let mut cur = gpu.prefill_slot_chunk(0, &p_a_ext, true).unwrap();
        let ref_logits0 = f32_slice_sha256(&gpu.read_logits().unwrap());
        let mut ref_toks = vec![cur];
        let mut ref_step_shas = vec![ref_logits0];
        for _ in 1..gen_tokens {
            cur = gpu.forward_batch_decode_slots(&[0], &[cur]).unwrap()[0];
            ref_toks.push(cur);
            ref_step_shas.push(f32_slice_sha256(&gpu.read_logits().unwrap()));
        }

        // Pre-compute live snapshots A and B once per case.
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
        let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
        let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();

        let ram_budget = if use_disk {
            256 * 1024 * 1024
        } else {
            4 * 1024 * 1024 * 1024
        };
        let _ = std::fs::remove_dir_all(&disk_dir);
        let mut mgr = Q4SlotCacheManager::new(1, ram_budget, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = gdn_mode;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.enable_disk_pre_read_filter_1059 = true;
        if use_disk {
            mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                .unwrap();
        }

        // Optional pre-seed of A on disk/RAM (isolates write-side eviction of B).
        if seed_a_on_disk {
            mgr.enable_auto_park_filter_1067 = false;
            gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
            mgr.release_completed(&gpu, 0, p_a.clone());
            let _ = mgr
                .acquire_and_prepare_respelled(&mut gpu, &p_b, None)
                .unwrap();
        }

        let mut run_arm =
            |filter_1067: bool, verify_full_gen: bool| -> (f64, usize, u64, u64, u64, f64) {
                gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                mgr.slots.release_cached(0, p_b.clone());
                mgr.gdn_store.purge_slot(0);
                if !seed_a_on_disk {
                    mgr.park_pool.clear();
                    if use_disk {
                        let _ = std::fs::remove_dir_all(&disk_dir);
                        mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                            .unwrap();
                    }
                }
                mgr.enable_auto_park_filter_1067 = filter_1067;

                let ev_disk_before = mgr.disk_park_evictions;
                let ev_auto_before = mgr.slots.auto_parked_evictions;
                let skip_before = mgr.park_skipped_non_fp32_1067 + mgr.park_skipped_unaligned_1067;
                let (_, total_vram) = gpu.ctx.mem_info().unwrap_or((0, 0));

                let t0 = Instant::now();
                let (slot, reused, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &p_a_ext, None)
                    .unwrap();
                let mut tok = gpu
                    .prefill_slot_chunk(slot, &p_a_ext[reused..], true)
                    .unwrap();
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

                let sha0 = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    tok, ref_toks[0],
                    "{label} f1067={filter_1067}: tok0 mismatch"
                );
                assert_eq!(
                    sha0, ref_step_shas[0],
                    "{label} f1067={filter_1067}: logits0 mismatch"
                );
                if verify_full_gen {
                    for step in 1..gen_tokens {
                        tok = gpu.forward_batch_decode_slots(&[slot], &[tok]).unwrap()[0];
                        assert_eq!(tok, ref_toks[step], "{label} step {step}: token mismatch");
                        let sha = f32_slice_sha256(&gpu.read_logits().unwrap());
                        assert_eq!(
                            sha, ref_step_shas[step],
                            "{label} step {step}: logits mismatch"
                        );
                    }
                }
                let (free_after, _) = gpu.ctx.mem_info().unwrap_or((0, total_vram));
                let vram_mib = total_vram.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
                let d_disk_ev = mgr.disk_park_evictions - ev_disk_before;
                let d_auto_ev = mgr.slots.auto_parked_evictions - ev_auto_before;
                let d_skip = (mgr.park_skipped_non_fp32_1067 + mgr.park_skipped_unaligned_1067)
                    - skip_before;
                (ttft_ms, reused, d_disk_ev, d_auto_ev, d_skip, vram_mib)
            };

        // Warmup 1 cycle (also verifies full 32-token + per-step logits 0-ULP on both arms!).
        let _ = run_arm(false, true);
        let _ = run_arm(true, true);

        let mut a_ms = Vec::with_capacity(rounds);
        let mut b_ms = Vec::with_capacity(rounds);
        let mut wins = 0usize;
        let mut last_a = (0.0, 0usize, 0u64, 0u64, 0u64, 0.0);
        let mut last_b = (0.0, 0usize, 0u64, 0u64, 0u64, 0.0);
        for r in 0..rounds {
            let (ra, rb) = if r % 2 == 0 {
                let a = run_arm(false, false);
                let b = run_arm(true, false);
                (a, b)
            } else {
                let b = run_arm(true, false);
                let a = run_arm(false, false);
                (a, b)
            };
            if rb.0 < ra.0 {
                wins += 1;
            }
            a_ms.push(ra.0);
            b_ms.push(rb.0);
            last_a = ra;
            last_b = rb;
        }
        let ma = med(&mut a_ms);
        let mb = med(&mut b_ms);
        let pct = (mb - ma) / ma * 100.0;
        eprintln!(
            "[#1067 ABBA kv={kv_label}] {label:28} | A={ma:7.2}ms B={mb:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) | reuse A={} B={} | auto_ev A={} B={} | disk_ev A={} B={} | skip B={} | vram A={:.0} B={:.0}MiB",
            last_a.1, last_b.1, last_a.3, last_b.3, last_a.2, last_b.2, last_b.4, last_a.5, last_b.5
        );
        if label.contains("rej") || label.contains("65537") || label.contains("int8") {
            assert_eq!(last_b.2, 0, "{label}: Arm B must perform 0 disk evictions");
            assert_eq!(
                last_b.3, 0,
                "{label}: Arm B must perform 0 auto-park evictions (0 B D2H)"
            );
            assert!(
                last_b.4 >= 1,
                "{label}: Arm B must record #1067 skip counter"
            );
        }
        if label.contains("valid") && seed_a_on_disk {
            assert_eq!(
                last_b.1, plen,
                "{label}: valid control must preserve full 65,536 reuse"
            );
        }
    }

    // C=4 Foreground 3 decode + 1 eviction ITL & decode tok/s comparison (Arm A vs Arm B).
    if only_filter.as_ref().is_none_or(|f| f.contains("c4")) {
        let fg_len = 256usize;
        let fg_prompts: Vec<Vec<u32>> = (0..3)
            .map(|s| {
                (0..fg_len)
                    .map(|i| 3000 + ((i + s * 131) % 20_000) as u32)
                    .collect()
            })
            .collect();
        let ev_len = 65_537usize;
        let p_ev: Vec<u32> = (0..ev_len)
            .map(|i| 4000 + ((i * 29 + 7) % 30_000) as u32)
            .collect();
        let p_new: Vec<u32> = (0..512usize)
            .map(|i| 5000 + ((i * 41 + 3) % 30_000) as u32)
            .collect();
        gpu.reset_slot(3).unwrap();
        let _ = gpu.prefill_slot_chunk(3, &p_ev, false).unwrap();
        let seed_ev = gpu
            .park_slot_snapshot(3, GdnRestQuantMode::ExactFp32)
            .unwrap();

        let mut a_itl = Vec::new();
        let mut b_itl = Vec::new();
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        for r in 0..rounds.min(6) {
            for &filter_1067 in if r % 2 == 0 {
                &[false, true]
            } else {
                &[true, false]
            } {
                let _ = std::fs::remove_dir_all(&disk_dir);
                let mut mgr = Q4SlotCacheManager::new(4, 256 * 1024 * 1024, kv_is_nvfp4, &kv_label);
                mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                mgr.park_mode = PromptParkMode::Auto;
                mgr.enable_auto_park_filter_1067 = filter_1067;
                mgr.attach_streaming_disk_park(&disk_dir, 16 * 1024 * 1024 * 1024, false)
                    .unwrap();
                let mut curs = [0u32; 3];
                for s in 0..3 {
                    gpu.reset_slot(s).unwrap();
                    let _ = mgr.slots.acquire(&fg_prompts[s]).unwrap();
                    curs[s] = gpu.prefill_slot_chunk(s, &fg_prompts[s], true).unwrap();
                }
                gpu.restore_slot_snapshot(3, &seed_ev, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                let _ = mgr.slots.acquire(&p_ev).unwrap();
                mgr.release_completed(&gpu, 3, p_ev.clone());

                let mut itls = Vec::with_capacity(gen_tokens);
                let t_start = Instant::now();
                for step in 0..gen_tokens {
                    let ts = Instant::now();
                    if step == 8 {
                        let _ = mgr
                            .acquire_and_prepare_respelled(&mut gpu, &p_new, None)
                            .unwrap();
                    }
                    let next = gpu.forward_batch_decode_slots(&[0, 1, 2], &curs).unwrap();
                    curs.copy_from_slice(&next);
                    itls.push(ts.elapsed().as_secs_f64() * 1e3);
                }
                let tot_s = t_start.elapsed().as_secs_f64();
                itls.sort_by(|x, y| x.total_cmp(y));
                let p95 = itls[((itls.len() * 95).div_ceil(100)).saturating_sub(1)];
                let tps = (3 * gen_tokens) as f64 / tot_s;
                if filter_1067 {
                    b_itl.push(p95);
                    b_tps.push(tps);
                } else {
                    a_itl.push(p95);
                    a_tps.push(tps);
                }
            }
        }
        let ia = med(&mut a_itl);
        let ib = med(&mut b_itl);
        let ta = med(&mut a_tps);
        let tb = med(&mut b_tps);
        eprintln!(
            "[#1067 C=4 FG kv={kv_label}] 3_dec+1_evict_65537 | p95 ITL: {ia:.2}->{ib:.2}ms ({:+.1}%) | dec tok/s: {ta:.1}->{tb:.1} ({:+.1}%)",
            (ib - ia) / ia * 100.0,
            (tb - ta) / ta * 100.0
        );
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

/// Real Blackwell GPU 6-cycle interleaved ABBA benchmark & `0-ULP` verifier for Issue `#1075`
/// (Pre-Slot Bimodal Cold Leader Swap: Arm A `swap=0` vs Arm B `swap=1`, both `#1045` ON).
#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_bimodal_leader_swap_1075_abba() {
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let dir = Path::new(&dir_str);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
    let rounds: usize = std::env::var("Q4_1075_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("Q4_1075_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let only_filter = std::env::var("Q4_1075_ONLY").ok();
    let max_ctx: usize = 40_960;

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load qwen4");
    let max_slots = 16usize;
    gpu.init_slots(max_slots).expect("init 16 slots");
    let max_b = gpu.prefill_max_b();
    let kv_label = gpu.kv_mode_label().to_string();
    let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0");
    eprintln!(
        "[#1075] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    let med = |v: &mut [f64]| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        if n == 0 {
            0.0
        } else if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    };
    let p95 = |v: &mut [f64]| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((v.len() * 95).div_ceil(100))
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };

    let p_long: Vec<u32> = (0..32_768usize)
        .map(|i| 1000 + (i as u32 % 30_000))
        .collect();
    let mk_tail = |len: usize, offset: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 1000 + ((i + offset) as u32 % 30_000))
            .collect()
    };

    let make_bimodal = |c: usize, short_first: bool, short_tail_len: usize| -> Vec<Vec<u32>> {
        let mut prompts = Vec::with_capacity(c);
        let short_pos = if short_first { 0 } else { 1 };
        let mut long_idx = 0usize;
        for s in 0..c {
            if s == short_pos {
                let mut v = p_long[..4_096].to_vec();
                v.extend_from_slice(&mk_tail(short_tail_len, 888));
                prompts.push(v);
            } else {
                let off = if long_idx == 0 { 555 } else { 949 + long_idx };
                long_idx += 1;
                let mut v = p_long.clone();
                v.extend_from_slice(&mk_tail(128, off));
                prompts.push(v);
            }
        }
        prompts
    };

    // Real-text shared source document (4K head + 7x 16K long).
    let src_text = std::fs::read_to_string("crates/leansonic-core/src/sticky_slot.rs")
        .unwrap_or_else(|_| "fn main() { println!(\"hello\"); }\n".repeat(4000));
    let mut real_base = tok.encode(&src_text);
    while real_base.len() < 16_500 {
        let ext = real_base.clone();
        real_base.extend_from_slice(&ext);
    }
    let real_long_p = real_base[..16_384].to_vec();
    let real_short_p = real_base[..4_096].to_vec();
    let mut real_short_first = Vec::with_capacity(8);
    for s in 0..8usize {
        let q = format!(
            "\nQuestion #{s}: Summarize invariant {s} and explain how boundary checks prevent drift."
        );
        let mut q_ids = tok.encode(&q);
        while q_ids.len() < 128 {
            q_ids.push(1000 + ((s * 31 + q_ids.len()) as u32 % 20_000));
        }
        q_ids.truncate(128);
        let mut v = if s == 0 {
            real_short_p.clone()
        } else {
            real_long_p.clone()
        };
        v.extend_from_slice(&q_ids);
        real_short_first.push(v);
    }

    let c8_short_first = make_bimodal(8, true, 128);
    let c16_short_first = make_bimodal(16, true, 128);
    let c8_long_tail_ce = make_bimodal(8, true, 30_000);
    let c8_long_first = make_bimodal(8, false, 128);
    let c8_uniform: Vec<Vec<u32>> = (0..8usize)
        .map(|s| {
            let mut v = p_long.clone();
            v.extend_from_slice(&mk_tail(128, 555 + s * 17));
            v
        })
        .collect();
    let c8_non_shared: Vec<Vec<u32>> = (0..8usize)
        .map(|s| {
            (0..8_320usize)
                .map(|i| 2000 + ((i + s * 1999) as u32 % 30_000))
                .collect()
        })
        .collect();
    let c1_solo = vec![c8_long_first[0].clone()];

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode1075 {
        SameRound,
        Staggered20ms,
        WarmHead,
        CancelSwappedLeader,
    }

    let workloads: Vec<(&'static str, Vec<Vec<u32>>, Mode1075)> = vec![
        (
            "c8_short_first",
            c8_short_first.clone(),
            Mode1075::SameRound,
        ),
        ("c16_short_first", c16_short_first, Mode1075::SameRound),
        (
            "c8_real_doc_short_first",
            real_short_first,
            Mode1075::SameRound,
        ),
        (
            "c8_long_tail_counterexample",
            c8_long_tail_ce,
            Mode1075::SameRound,
        ),
        ("c8_long_first_ctrl", c8_long_first, Mode1075::SameRound),
        ("c8_uniform_32k_ctrl", c8_uniform, Mode1075::SameRound),
        ("c8_non_shared_8k_ctrl", c8_non_shared, Mode1075::SameRound),
        ("c1_solo_32k_ctrl", c1_solo, Mode1075::SameRound),
        (
            "c8_staggered_ctrl",
            c8_short_first.clone(),
            Mode1075::Staggered20ms,
        ),
        (
            "c8_warm_head_ctrl",
            c8_short_first.clone(),
            Mode1075::WarmHead,
        ),
        (
            "c8_short_first_cancel",
            c8_short_first,
            Mode1075::CancelSwappedLeader,
        ),
    ];

    struct RunMetrics1075 {
        ttft_p50: f64,
        ttft_p95: f64,
        head_ttft: f64,
        head_itl_p95: f64,
        total_ms: f64,
        prefill_rows: usize,
        clones: u64,
        ckpts: u64,
        swaps: u64,
        evals: u64,
        eval_us: f64,
        gdn_mib: f64,
        peak_vram_mib: f64,
    }

    let run_once = |gpu_opt: &mut Option<Qwen4GpuEngine>,
                    prompts: &[Vec<u32>],
                    swap_on: bool,
                    mode: Mode1075,
                    refs: &[Vec<u32>]|
     -> RunMetrics1075 {
        let mut g = gpu_opt.take().expect("gpu present");
        let n_slots = prompts.len().max(2);
        for s in 0..max_slots {
            g.reset_slot(s).expect("reset cold");
        }
        std::env::set_var("LEANSONIC_SINGLE_FLIGHT_PREFIX", "1");
        std::env::set_var("LEANSONIC_SINGLE_FLIGHT_MODE", "pos_fp32");
        std::env::set_var("LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP", "4096");
        std::env::set_var(
            "LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP",
            if swap_on { "1" } else { "0" },
        );

        let (tx, rx) = mpsc::channel::<Q4Job>();
        let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let yield_cfg = PrefillYieldConfig::default();
        let stats_bg = Arc::clone(&yield_stats);
        let tok_bg = Arc::clone(&tok);

        let mk_job =
            |p: &[u32], max_new: usize| -> (Q4Job, mpsc::Receiver<Q4Event>, Arc<AtomicBool>) {
                let (ev_tx, ev_rx) = mpsc::channel();
                let cancel = Arc::new(AtomicBool::new(false));
                let job = Q4Job {
                    prompt: p.to_vec(),
                    max_new,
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
                };
                (job, ev_rx, cancel)
            };

        let (sched_handle, t_burst, rxs, cancels) = match mode {
            Mode1075::SameRound | Mode1075::CancelSwappedLeader => {
                let mut rxs = Vec::with_capacity(prompts.len());
                let mut cancels = Vec::with_capacity(prompts.len());
                for p in prompts {
                    let (job, ev_rx, cancel) = mk_job(p, gen_tokens);
                    tx.send(job).expect("send job");
                    rxs.push(ev_rx);
                    cancels.push(cancel);
                }
                drop(tx);
                let t_burst = Instant::now();
                let h = thread::spawn(move || {
                    qwen4_scheduler(
                        g,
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
                (h, t_burst, rxs, cancels)
            }
            Mode1075::Staggered20ms => {
                let h = thread::spawn(move || {
                    qwen4_scheduler(
                        g,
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
                let mut rxs = Vec::with_capacity(prompts.len());
                let mut cancels = Vec::with_capacity(prompts.len());
                let t_burst = Instant::now();
                let (j0, rx0, c0) = mk_job(&prompts[0], gen_tokens);
                tx.send(j0).expect("send head");
                rxs.push(rx0);
                cancels.push(c0);
                thread::sleep(Duration::from_millis(20));
                for p in &prompts[1..] {
                    let (job, ev_rx, cancel) = mk_job(p, gen_tokens);
                    tx.send(job).expect("send staggered");
                    rxs.push(ev_rx);
                    cancels.push(cancel);
                }
                drop(tx);
                (h, t_burst, rxs, cancels)
            }
            Mode1075::WarmHead => {
                let h = thread::spawn(move || {
                    qwen4_scheduler(
                        g,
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
                // Prime 1 IdleCached slot with the 4096-token shared prefix before the burst.
                let (warm_job, warm_rx, _) = mk_job(&prompts[0][..4_096], 1);
                tx.send(warm_job).expect("send warm primer");
                while let Ok(ev) = warm_rx.recv() {
                    if matches!(ev, Q4Event::Done(_) | Q4Event::Error(_)) {
                        break;
                    }
                }
                let mut rxs = Vec::with_capacity(prompts.len());
                let mut cancels = Vec::with_capacity(prompts.len());
                let t_burst = Instant::now();
                for p in prompts {
                    let (job, ev_rx, cancel) = mk_job(p, gen_tokens);
                    tx.send(job).expect("send burst after warm");
                    rxs.push(ev_rx);
                    cancels.push(cancel);
                }
                drop(tx);
                (h, t_burst, rxs, cancels)
            }
        };

        if mode == Mode1075::CancelSwappedLeader && prompts.len() >= 4 {
            // Allow same-round admission + #1075 swap to complete (~56us), then cancel
            // waiting deep follower #3 and swapped-in leader #1 mid-prefill.
            thread::sleep(Duration::from_millis(20));
            cancels[3].store(true, Ordering::Relaxed);
            thread::sleep(Duration::from_millis(10));
            cancels[1].store(true, Ordering::Relaxed);
        }

        let mut collectors = Vec::new();
        for (s, ev_rx) in rxs.into_iter().enumerate() {
            let t0 = t_burst;
            collectors.push(thread::spawn(
                move || -> (usize, f64, f64, usize, usize, usize, Vec<u32>) {
                    let mut toks = Vec::new();
                    let mut ttft: Option<f64> = None;
                    let mut prev_tok: Option<Instant> = None;
                    let mut itls: Vec<f64> = Vec::new();
                    let mut cached = 0usize;
                    let mut meta_cnt = 0usize;
                    let mut done_cnt = 0usize;
                    while let Ok(ev) = ev_rx.recv() {
                        match ev {
                            Q4Event::PromptMeta { cached_tokens, .. } => {
                                cached = cached_tokens;
                                meta_cnt += 1;
                            }
                            Q4Event::Token(t) => {
                                let now = Instant::now();
                                if ttft.is_none() {
                                    ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                                } else if let Some(prev) = prev_tok {
                                    itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                                }
                                prev_tok = Some(now);
                                toks.push(t);
                            }
                            Q4Event::Done(_) => done_cnt += 1,
                            Q4Event::Error(e) => panic!("slot {s} error: {e}"),
                        }
                    }
                    itls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let itl_p95 = if itls.is_empty() {
                        0.0
                    } else {
                        itls[((itls.len() * 95).div_ceil(100))
                            .saturating_sub(1)
                            .min(itls.len() - 1)]
                    };
                    (
                        s,
                        ttft.unwrap_or(0.0),
                        itl_p95,
                        cached,
                        meta_cnt,
                        done_cnt,
                        toks,
                    )
                },
            ));
        }

        let mut all_ttft = Vec::new();
        let mut head_ttft = 0.0;
        let mut head_itl_p95 = 0.0;
        let mut total_prefill_rows = 0usize;
        let mut survivors = 0usize;
        for h in collectors {
            let (s, ttft, itl95, cached, meta_cnt, done_cnt, toks) = h.join().expect("collector");
            if mode == Mode1075::CancelSwappedLeader && (s == 1 || s == 3) {
                continue;
            }
            assert_eq!(meta_cnt, 1, "slot {s}: must emit exactly 1 PromptMeta");
            assert_eq!(done_cnt, 1, "slot {s}: must emit exactly 1 Done");
            survivors += 1;
            all_ttft.push(ttft);
            if s == 0 {
                head_ttft = ttft;
                head_itl_p95 = itl95;
            }
            total_prefill_rows += prompts[s].len().saturating_sub(cached);
            if !refs.is_empty() {
                assert_eq!(
                    toks, refs[s],
                    "slot {s} swap_on={swap_on}: 0-ULP token mismatch vs cold solo!"
                );
            }
        }
        let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
        let (g_back, cache_back) = sched_handle.join().expect("scheduler");
        let peak_vram_mib = cache_back.peak_vram_used_bytes as f64 / (1024.0 * 1024.0);
        if mode == Mode1075::CancelSwappedLeader {
            assert_eq!(
                survivors,
                prompts.len() - 2,
                "all non-cancelled survivors (including original head) must finish 0-ULP"
            );
            assert_eq!(
                cache_back.bimodal_leader_swaps_1075, 1,
                "swapped leader must have been elected exactly once"
            );
        }
        let gdn_mib = cache_back.gdn_store.total_allocated_bytes() as f64 / (1024.0 * 1024.0);
        let clones = cache_back.active_prefix_clones;
        let ckpts = cache_back.interior_ckpts_saved;
        let swaps = cache_back.bimodal_leader_swaps_1075;
        let evals = cache_back.bimodal_leader_swap_evals_1075;
        let eval_us = cache_back.bimodal_leader_swap_eval_ns_1075 as f64 / 1e3;
        *gpu_opt = Some(g_back);
        RunMetrics1075 {
            ttft_p50: med(&mut all_ttft),
            ttft_p95: p95(&mut all_ttft),
            head_ttft,
            head_itl_p95,
            total_ms,
            prefill_rows: total_prefill_rows,
            clones,
            ckpts,
            swaps,
            evals,
            eval_us,
            gdn_mib,
            peak_vram_mib,
        }
    };

    let mut gpu_opt = Some(gpu);
    for (label, prompts, mode) in &workloads {
        if let Some(ref f) = only_filter {
            if !label.contains(f.as_str()) {
                continue;
            }
        }
        // Cold solo 0-ULP reference for every request in this workload.
        let mut refs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        {
            let g = gpu_opt.as_mut().unwrap();
            for p in prompts {
                g.reset_slot(0).expect("reset solo");
                let mut cur = g.prefill_slot_chunk(0, p, true).expect("solo prefill");
                let mut out = vec![cur];
                for _ in 1..gen_tokens {
                    cur = g.forward_batch_decode_slots(&[0], &[cur]).expect("dec")[0];
                    out.push(cur);
                }
                refs.push(out);
            }
        }

        if *mode == Mode1075::CancelSwappedLeader {
            let m = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
            eprintln!(
                "[#1075 CANCEL kv={kv_label} vmm={vmm_on}] {label:28} | PASS (survivors=6/6 0-ULP, swaps={}, total={:.1}ms, rows={}, ckpts={}, gdn={:.1}MiB, peak_vram={:.0}MiB)",
                m.swaps, m.total_ms, m.prefill_rows, m.ckpts, m.gdn_mib, m.peak_vram_mib
            );
            continue;
        }

        // Warmup pair before timed ABBA cycles when rounds > 1.
        if rounds > 1 {
            let _ = run_once(&mut gpu_opt, prompts, false, *mode, &refs);
            let _ = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
        }

        let mut a_p95 = Vec::with_capacity(rounds);
        let mut b_p95 = Vec::with_capacity(rounds);
        let mut a_tot = Vec::with_capacity(rounds);
        let mut b_tot = Vec::with_capacity(rounds);
        let mut a_ht = Vec::with_capacity(rounds);
        let mut b_ht = Vec::with_capacity(rounds);
        let mut a_hitl = Vec::with_capacity(rounds);
        let mut b_hitl = Vec::with_capacity(rounds);
        let mut a_vram = Vec::with_capacity(rounds);
        let mut b_vram = Vec::with_capacity(rounds);
        let mut b_eval_us = Vec::with_capacity(rounds);
        let mut wins_p95 = 0usize;
        let mut wins_tot = 0usize;
        let mut last_a: Option<RunMetrics1075> = None;
        let mut last_b: Option<RunMetrics1075> = None;

        for r in 0..rounds {
            let (ma, mb) = if r % 2 == 0 {
                let a = run_once(&mut gpu_opt, prompts, false, *mode, &refs);
                let b = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
                (a, b)
            } else {
                let b = run_once(&mut gpu_opt, prompts, true, *mode, &refs);
                let a = run_once(&mut gpu_opt, prompts, false, *mode, &refs);
                (a, b)
            };
            if mb.ttft_p95 < ma.ttft_p95 {
                wins_p95 += 1;
            }
            if mb.total_ms < ma.total_ms {
                wins_tot += 1;
            }
            a_p95.push(ma.ttft_p95);
            b_p95.push(mb.ttft_p95);
            a_tot.push(ma.total_ms);
            b_tot.push(mb.total_ms);
            a_ht.push(ma.head_ttft);
            b_ht.push(mb.head_ttft);
            a_hitl.push(ma.head_itl_p95);
            b_hitl.push(mb.head_itl_p95);
            a_vram.push(ma.peak_vram_mib);
            b_vram.push(mb.peak_vram_mib);
            b_eval_us.push(mb.eval_us);
            last_a = Some(ma);
            last_b = Some(mb);
        }
        let ap = med(&mut a_p95);
        let bp = med(&mut b_p95);
        let at = med(&mut a_tot);
        let bt = med(&mut b_tot);
        let aht = med(&mut a_ht);
        let bht = med(&mut b_ht);
        let ahitl = med(&mut a_hitl);
        let bhitl = med(&mut b_hitl);
        let av = med(&mut a_vram);
        let bv = med(&mut b_vram);
        let beval = med(&mut b_eval_us);
        let la = last_a.unwrap();
        let lb = last_b.unwrap();
        eprintln!(
            "[#1075 ABBA kv={kv_label} vmm={vmm_on}] {label:28} | p95: {ap:7.1}->{bp:7.1}ms ({:+.1}%, {wins_p95}/{rounds}) | tot: {at:7.1}->{bt:7.1}ms ({:+.1}%, {wins_tot}/{rounds}) | head_ttft: {aht:5.1}->{bht:5.1}ms ({:+.1}%) | head_itl: {ahitl:5.2}->{bhitl:5.2}ms ({:+.1}%) | rows: {}->{} | clones: {}->{} | ckpts: {}->{} | swaps: {}/{} | eval_cpu: {beval:5.1}us | gdn: {:.1}->{:.1}MiB | peak_vram: {av:.0}->{bv:.0}MiB ({:+.0}MiB) | p50: {:.1}->{:.1}ms",
            (bp - ap) / ap.max(1e-6) * 100.0,
            (bt - at) / at.max(1e-6) * 100.0,
            (bht - aht) / aht.max(1e-6) * 100.0,
            (bhitl - ahitl) / ahitl.max(1e-6) * 100.0,
            la.prefill_rows,
            lb.prefill_rows,
            la.clones,
            lb.clones,
            la.ckpts,
            lb.ckpts,
            lb.swaps,
            lb.evals,
            la.gdn_mib,
            lb.gdn_mib,
            bv - av,
            la.ttft_p50,
            lb.ttft_p50,
        );
    }
}

#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_idle_multi_select_1084_abba() {
    use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
    use leansonic_core::sticky_slot::GdnRestQuantMode;
    use std::path::PathBuf;
    use std::time::Instant;

    let weights_dir = match std::env::var("Q4_TEST_WEIGHTS_DIR") {
        Ok(v) if !v.is_empty() => PathBuf::from(v),
        _ => panic!("Set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory"),
    };
    let rounds: usize = std::env::var("Q4_1084_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("Q4_1084_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let max_ctx: usize = 32_768;

    let mut gpu = Qwen4GpuEngine::load_from_dir(&weights_dir, max_ctx).expect("load qwen4");
    gpu.init_slots(8).expect("init 8 slots");
    let max_b = gpu.prefill_max_b();
    let kv_label = gpu.kv_mode_label().to_string();
    eprintln!(
        "[#1084] GPU ready: kv={kv_label} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    let base_q =
        |len: usize| -> Vec<u32> { (0..len).map(|i| 1000u32 + (i as u32 % 30_000)).collect() };

    let run_solo = |gpu: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, String) {
        gpu.reset_slot(0).expect("reset solo");
        let mut tok = gpu
            .prefill_slot_chunk(0, prompt, true)
            .expect("solo prefill");
        let sha0 = f32_slice_sha256(&gpu.read_logits().expect("solo logits"));
        let mut toks = vec![tok];
        for _ in 1..gen_tokens {
            tok = gpu
                .forward_batch_decode_slots(&[0], &[tok])
                .expect("solo dec")[0];
            toks.push(tok);
        }
        (toks, sha0)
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

    // Precompute exact Row 2 decoded B history (`16,440` prefill + `8` real decode steps fed
    // into KV => `gpu.slot_pos == 16,448`, then Q = B_hist || 128 tokens => length 16,576,
    // and A = B_hist[..16,384] prefill-only).
    let row2_seed = base_q(16_440);
    gpu.reset_slot(0).expect("reset seed");
    let mut cur_tok = gpu
        .prefill_slot_chunk(0, &row2_seed, true)
        .expect("row2 seed prefill");
    let mut row2_b_hist = row2_seed.clone();
    for _ in 0..8usize {
        row2_b_hist.push(cur_tok);
        cur_tok = gpu
            .forward_batch_decode_slots(&[0], &[cur_tok])
            .expect("row2 decode")[0];
    }
    assert_eq!(row2_b_hist.len(), 16_448);
    assert_eq!(gpu.slot_pos(0), 16_448);
    let mut row2_q = row2_b_hist.clone();
    for i in 0..128usize {
        row2_q.push(2000u32 + (i as u32 % 20_000));
    }
    assert_eq!(row2_q.len(), 16_576);

    // Scenarios: (label, n_slots, mode_tag)
    // mode_tag:
    //   0 = Row 1: Q=16464, A=16384 (eligible), B=16448 (suffix 16 ineligible), prefill-only
    //   1 = Row 2: Q=16576, A=16384 (prefill-only), B=16448 (real decode tokens -> ineligible)
    //   2 = Row 3 control: Q=16576, A=16384, B=16448, both prefill-only eligible -> B=16448
    //   3 = Equal-length tie: Q=16576, A=16384 (decoded ineligible), B=16384 (prefill-only eligible)
    //   4 = GPU pos mismatch: Q=16464, A=16384 (pos synced), B=16448 (GPU pos desynced)
    //   5 = All-ineligible control: Q=16464, A=16448 (ineligible), B=16448 (ineligible)
    //   6 = Single-slot control: Q=16464, A=16384 alone
    //   7 = #1046 enabled control: Q=20576, A=4096 live + B=16384 ckpt
    let scenarios: &[(&str, usize, usize)] = &[
        ("row1_2slot_suffix16", 2, 0),
        ("row1_8slot_suffix16", 8, 0),
        ("row2_2slot_b_decoded", 2, 1),
        ("row3_ctrl_both_elig", 2, 2),
        ("tie_eq_len_one_elig", 2, 3),
        ("gpu_pos_mismatch_b", 2, 4),
        ("all_ineligible_ctrl", 2, 5),
        ("single_slot_ctrl", 1, 6),
        ("ctrl_1046_active", 2, 7),
    ];

    for &(label, n_slots, mode_tag) in scenarios {
        let q = match mode_tag {
            0 | 4 | 5 | 6 => base_q(16_464),
            1 | 3 => row2_q.clone(),
            2 => base_q(16_576),
            7 => base_q(20_576),
            _ => unreachable!(),
        };
        let (ref_q_toks, ref_q_sha) = run_solo(&mut gpu, &q);
        // Reference for unselected B follow-up (extend B by 128 tokens)
        let mut b_followup = match mode_tag {
            1 => row2_b_hist.clone(),
            0 | 2 | 4 => base_q(16_448),
            _ => Vec::new(),
        };
        if !b_followup.is_empty() {
            for i in 0..128usize {
                b_followup.push(4000u32 + (i as u32 % 15_000));
            }
        }
        let (ref_bf_toks, ref_bf_sha) = if !b_followup.is_empty() {
            run_solo(&mut gpu, &b_followup)
        } else {
            (Vec::new(), String::new())
        };

        let run_arm = |gpu: &mut Qwen4GpuEngine,
                       enable_1084: bool|
         -> (f64, f64, usize, usize, u64) {
            let mut mgr = Q4SlotCacheManager::new(n_slots, 0, gpu.kv_is_nvfp4(), &kv_label);
            mgr.idle_multi_filter_1084_enabled = enable_1084;
            for s in 0..n_slots {
                gpu.reset_slot(s).expect("reset");
            }

            match mode_tag {
                0 => {
                    // Slot 0 = A (16384), Slot 1 = B (16448)
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                    mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                    mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                }
                1 => {
                    // Slot 0 = A (16384 prefill-only), Slot 1 = B (16440 prefill + 8 real decode = 16448)
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &row2_b_hist[..16_384], None)
                        .unwrap();
                    let _ = gpu
                        .prefill_slot_chunk(s0, &row2_b_hist[..16_384], true)
                        .unwrap();
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &row2_seed, None)
                        .unwrap();
                    let mut ct = gpu.prefill_slot_chunk(s1, &row2_seed, true).unwrap();
                    let mut hist1 = row2_seed.clone();
                    for _ in 0..8usize {
                        hist1.push(ct);
                        ct = gpu.forward_batch_decode_slots(&[s1], &[ct]).unwrap()[0];
                    }
                    assert_eq!(hist1, row2_b_hist);
                    assert_eq!(gpu.slot_pos(s1), hist1.len());
                    assert!(gpu.slot_has_decode_tokens(s1));
                    assert!(!gpu.slot_has_decode_tokens(s0));
                    mgr.release_completed(gpu, s0, row2_b_hist[..16_384].to_vec());
                    mgr.release_completed(gpu, s1, hist1);
                }
                2 => {
                    // Both prefill-only eligible -> B=16448 wins
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                    mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                    mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                }
                3 => {
                    // Equal-length tie at 16384: Slot 0 has decode tokens (ineligible), Slot 1 prefill-only (eligible)
                    let seed0 = row2_b_hist[..16_380].to_vec();
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &seed0, None)
                        .unwrap();
                    let mut ct = gpu.prefill_slot_chunk(s0, &seed0, true).unwrap();
                    let mut h0 = seed0.clone();
                    for _ in 0..4usize {
                        h0.push(ct);
                        ct = gpu.forward_batch_decode_slots(&[s0], &[ct]).unwrap()[0];
                    }
                    assert_eq!(h0.len(), 16_384);
                    assert_eq!(gpu.slot_pos(s0), 16_384);
                    assert!(gpu.slot_has_decode_tokens(s0));
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &row2_b_hist[..16_384], None)
                        .unwrap();
                    let _ = gpu
                        .prefill_slot_chunk(s1, &row2_b_hist[..16_384], true)
                        .unwrap();
                    mgr.release_completed(gpu, s0, h0);
                    mgr.release_completed(gpu, s1, row2_b_hist[..16_384].to_vec());
                }
                4 => {
                    // GPU pos mismatch on B: Slot 0 = A (16384 synced), Slot 1 = B (16448 but GPU reset to 0)
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                    mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                    mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                    gpu.reset_slot(s1).unwrap(); // Simulate GPU pos mismatch on B
                }
                5 => {
                    // All ineligible: both 16448 for Q=16464 (suffix 16 < 64)
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s0, &q[..16_448], true).unwrap();
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_448], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s1, &q[..16_448], true).unwrap();
                    mgr.release_completed(gpu, s0, q[..16_448].to_vec());
                    mgr.release_completed(gpu, s1, q[..16_448].to_vec());
                }
                6 => {
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..16_384], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s0, &q[..16_384], true).unwrap();
                    mgr.release_completed(gpu, s0, q[..16_384].to_vec());
                }
                7 => {
                    // #1046 enabled control: Slot 0 = live 4096, Slot 1 = ckpt 16384 + diverged tail
                    let (s0, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &q[..4096], None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s0, &q[..4096], true).unwrap();
                    let mut b_div = q[..16_384].to_vec();
                    for i in 0..128usize {
                        b_div.push(9000 + i as u32);
                    }
                    let (s1, _, _) = mgr
                        .acquire_and_prepare_respelled(gpu, &b_div, None)
                        .unwrap();
                    let _ = gpu.prefill_slot_chunk(s1, &b_div[..16_384], false).unwrap();
                    gpu.save_slot_interior_checkpoint(
                        s1,
                        &b_div[..16_384],
                        GdnRestQuantMode::ExactFp32,
                        &mut mgr.gdn_store,
                    )
                    .unwrap();
                    let _ = gpu.prefill_slot_chunk(s1, &b_div[16_384..], true).unwrap();
                    mgr.release_completed(gpu, s0, q[..4096].to_vec());
                    mgr.release_completed(gpu, s1, b_div);
                }
                _ => unreachable!(),
            }

            let hits_before = mgr.slots.cache_hits;
            let t0 = Instant::now();
            let (chosen_slot, reuse_len, _) =
                mgr.acquire_and_prepare_respelled(gpu, &q, None).unwrap();
            let mut tok = gpu
                .prefill_slot_chunk(chosen_slot, &q[reuse_len..], true)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let sha_q = f32_slice_sha256(&gpu.read_logits().unwrap());
            assert_eq!(
                sha_q, ref_q_sha,
                "{label} enable_1084={enable_1084}: Q logits 0-ULP mismatch (slot={chosen_slot} reuse={reuse_len})"
            );
            let td0 = Instant::now();
            let mut got = vec![tok];
            for _ in 1..gen_tokens {
                tok = gpu
                    .forward_batch_decode_slots(&[chosen_slot], &[tok])
                    .unwrap()[0];
                got.push(tok);
            }
            let dec_tps =
                (gen_tokens.saturating_sub(1)) as f64 / td0.elapsed().as_secs_f64().max(1e-9);
            assert_eq!(
                got, ref_q_toks,
                "{label} enable_1084={enable_1084}: Q token mismatch"
            );
            let hits_delta = mgr.slots.cache_hits - hits_before;
            let mut hist_q = q.clone();
            hist_q.extend_from_slice(&got[..got.len().saturating_sub(1)]);
            mgr.release_completed(gpu, chosen_slot, hist_q);

            // Verify unselected Slot 1 (B) next turn is 0-ULP intact on Row 1 when B was preserved!
            if enable_1084 && mode_tag == 0 && !b_followup.is_empty() {
                let (sb, rb, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &b_followup, None)
                    .unwrap();
                assert_eq!(
                    (sb, rb),
                    (1, 16_448),
                    "{label}: unselected Slot B must remain reusable!"
                );
                let mut tb = gpu.prefill_slot_chunk(sb, &b_followup[rb..], true).unwrap();
                let sha_bf = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_bf, ref_bf_sha,
                    "{label}: unselected Slot B logits mismatch!"
                );
                let mut got_bf = vec![tb];
                for _ in 1..gen_tokens {
                    tb = gpu.forward_batch_decode_slots(&[sb], &[tb]).unwrap()[0];
                    got_bf.push(tb);
                }
                assert_eq!(
                    got_bf, ref_bf_toks,
                    "{label}: unselected Slot B token mismatch!"
                );
            }

            (ttft_ms, dec_tps, chosen_slot, reuse_len, hits_delta)
        };

        // Warmup both arms
        let _ = run_arm(&mut gpu, false);
        let _ = run_arm(&mut gpu, true);

        let mut a_ttft = Vec::with_capacity(rounds);
        let mut b_ttft = Vec::with_capacity(rounds);
        let mut a_dec = Vec::with_capacity(rounds);
        let mut b_dec = Vec::with_capacity(rounds);
        let mut wins = 0usize;
        let mut last_a = (0usize, 0usize, 0u64);
        let mut last_b = (0usize, 0usize, 0u64);

        for r in 0..rounds {
            let (ma, mb) = if r % 2 == 0 {
                let a = run_arm(&mut gpu, false);
                let b = run_arm(&mut gpu, true);
                (a, b)
            } else {
                let b = run_arm(&mut gpu, true);
                let a = run_arm(&mut gpu, false);
                (a, b)
            };
            if mb.0 < ma.0 {
                wins += 1;
            }
            a_ttft.push(ma.0);
            b_ttft.push(mb.0);
            a_dec.push(ma.1);
            b_dec.push(mb.1);
            last_a = (ma.2, ma.3, ma.4);
            last_b = (mb.2, mb.3, mb.4);
        }
        let am = med(&mut a_ttft);
        let bm = med(&mut b_ttft);
        let ad = med(&mut a_dec);
        let bd = med(&mut b_dec);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        let dpct = (bd - ad) / ad.max(1e-6) * 100.0;
        eprintln!(
            "[#1084 ABBA kv={kv_label}] {label:22} | slot: {}->{} | reuse: {:5}->{:5} | rows: {:5}->{:5} | hits: {}->{} | TTFT: {am:6.2}->{bm:6.2}ms ({pct:+6.1}%, {wins}/{rounds}) | dec: {ad:5.1}->{bd:5.1} ({dpct:+.1}%)",
            last_a.0,
            last_b.0,
            last_a.1,
            last_b.1,
            q.len().saturating_sub(last_a.1),
            q.len().saturating_sub(last_b.1),
            last_a.2,
            last_b.2,
        );
        if mode_tag == 0 || mode_tag == 1 {
            assert_eq!(last_b.1, 16_384, "{label}: expected 16,384 reuse under B");
            assert!(
                pct <= -15.0,
                "{label}: expected >= 15% TTFT reduction, got {pct:+.1}%"
            );
            if rounds >= 6 {
                assert!(
                    wins >= 5,
                    "{label}: expected >= 5/6 ABBA wins, got {wins}/{rounds}"
                );
            }
        }
        if mode_tag == 5 {
            assert_eq!(last_b.1, 0);
            assert_eq!(
                last_b.2, 0,
                "{label}: all-ineligible must not falsely increment cache_hits"
            );
        }
    }
}

#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_active_vs_idle_ckpt_1085_abba() {
    use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
    use leansonic_core::sticky_slot::GdnRestQuantMode;
    use std::path::PathBuf;
    use std::time::Instant;

    let weights_dir = match std::env::var("Q4_TEST_WEIGHTS_DIR") {
        Ok(v) if !v.is_empty() => PathBuf::from(v),
        _ => panic!("Set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory"),
    };
    let rounds: usize = std::env::var("Q4_1085_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("Q4_1085_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let max_ctx: usize = 32_768;

    let mut gpu = Qwen4GpuEngine::load_from_dir(&weights_dir, max_ctx).expect("load qwen4");
    gpu.init_slots(8).expect("init 8 slots");
    let max_b = gpu.prefill_max_b();
    let kv_label = gpu.kv_mode_label().to_string();
    let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() == Some("1");
    eprintln!(
        "[#1085] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
        let (free, total) = g.ctx.mem_info().unwrap_or((0, 0));
        total.saturating_sub(free) as f64 / (1024.0 * 1024.0)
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

    let p95 = |v: &mut [f64]| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((v.len() * 95).div_ceil(100))
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };

    let run_solo = |gpu: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, String) {
        gpu.reset_slot(0).expect("reset solo");
        let mut tok = gpu
            .prefill_slot_chunk(0, prompt, true)
            .expect("solo prefill");
        let sha0 = f32_slice_sha256(&gpu.read_logits().expect("solo logits"));
        let mut toks = vec![tok];
        for _ in 1..gen_tokens {
            tok = gpu
                .forward_batch_decode_slots(&[0], &[tok])
                .expect("solo dec")[0];
            toks.push(tok);
        }
        (toks, sha0)
    };

    // Q[i] = 1000 + i % 30000, N = 20,571
    let q: Vec<u32> = (0..20_571usize)
        .map(|i| 1000u32 + (i as u32 % 30_000))
        .collect();
    let (ref_q_toks, ref_q_sha) = run_solo(&mut gpu, &q);

    // Build A's prompt (prefix s + 64 unique tokens, first token guaranteed != Q[s]) and A revisit
    let make_diverged = |prefix_len: usize, tag: u32, corrupt_last_prefix: bool| -> Vec<u32> {
        let mut v = q[..prefix_len].to_vec();
        if corrupt_last_prefix && prefix_len > 0 {
            v[prefix_len - 1] = v[prefix_len - 1].wrapping_add(777);
        }
        for i in 0..64usize {
            let mut t = 4000u32 + tag * 1000 + (i as u32);
            if i == 0 && prefix_len < q.len() && t == q[prefix_len] {
                t += 1;
            }
            v.push(t);
        }
        v
    };

    // Scenarios: (label, n_slots, s_idle, d_active, delta_b, a_present, b_published, b_int8, corrupt_d1)
    type Scenario1085 = (
        &'static str,
        usize,
        usize,
        usize,
        usize,
        bool,
        bool,
        bool,
        bool,
    );
    let scenarios: &[Scenario1085] = &[
        (
            "primary_3slot_d4k",
            3,
            2048,
            20_480,
            4096,
            true,
            true,
            false,
            false,
        ),
        (
            "primary_3slot_d8k",
            3,
            2048,
            20_480,
            8192,
            true,
            true,
            false,
            false,
        ),
        (
            "primary_8slot_d4k",
            8,
            2048,
            20_480,
            4096,
            true,
            true,
            false,
            false,
        ),
        (
            "ctrl_a_absent_3slot",
            3,
            0,
            20_480,
            4096,
            false,
            true,
            false,
            false,
        ),
        (
            "neg_1id_mismatch_d1",
            3,
            2048,
            20_480,
            4096,
            true,
            true,
            false,
            true,
        ),
        (
            "neg_b_unpublished",
            3,
            2048,
            20_480,
            4096,
            true,
            false,
            false,
            false,
        ),
        (
            "neg_b_int8_ckpt",
            3,
            2048,
            20_480,
            4096,
            true,
            true,
            true,
            false,
        ),
        (
            "neg_no_free_2slot",
            2,
            2048,
            20_480,
            4096,
            true,
            true,
            false,
            false,
        ),
        (
            "neg_short_diff_2k",
            3,
            16_384,
            18_432,
            4096,
            true,
            true,
            false,
            false,
        ),
    ];

    let only_primary = std::env::var("Q4_1085_ONLY_PRIMARY").ok().as_deref() == Some("1");
    for &(label, n_slots, s_idle, d_active, delta_b, a_present, b_published, b_int8, corrupt_d1) in
        scenarios
    {
        if only_primary && label != "primary_3slot_d4k" {
            continue;
        }
        let a_prompt = if a_present {
            make_diverged(s_idle, 1, false)
        } else {
            Vec::new()
        };
        let mut a_revisit = a_prompt.clone();
        if a_present {
            for i in 0..80usize {
                a_revisit.push(8000u32 + (i as u32));
            }
        }
        let b_prompt = make_diverged(d_active, 2, corrupt_d1);

        let (ref_a_rev_toks, ref_a_rev_sha) = if a_present {
            run_solo(&mut gpu, &a_revisit)
        } else {
            (Vec::new(), String::new())
        };
        // B reference: prefill b_prompt + 4 pre-Q decode steps + gen_tokens concurrent decode steps
        gpu.reset_slot(0).expect("reset b ref");
        let mut b_ref_cur = gpu
            .prefill_slot_chunk(0, &b_prompt, true)
            .expect("b ref pf");
        let mut ref_b_all = vec![b_ref_cur];
        for _ in 1..(4 + gen_tokens) {
            b_ref_cur = gpu
                .forward_batch_decode_slots(&[0], &[b_ref_cur])
                .expect("b ref dec")[0];
            ref_b_all.push(b_ref_cur);
        }

        let run_arm = |gpu: &mut Qwen4GpuEngine,
                       delta: usize|
         -> (f64, f64, f64, f64, usize, usize, u64, usize) {
            let mut mgr = Q4SlotCacheManager::new(n_slots, 0, gpu.kv_is_nvfp4(), &kv_label);
            mgr.active_vs_idle_ckpt_delta_1085 = delta;
            mgr.active_vs_idle_allow_vmm_1085 = vmm_on;
            for s in 0..n_slots {
                gpu.reset_slot(s).expect("reset");
            }

            // 1) Setup Slot 0 = A (IdleCached with checkpoint at s_idle + diverged 64-tok tail)
            let slot_a = if a_present {
                let (sa, _, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &a_prompt, None)
                    .unwrap();
                let _ = gpu
                    .prefill_slot_chunk(sa, &a_prompt[..s_idle], false)
                    .unwrap();
                mgr.save_interior_checkpoint_with_mode(
                    gpu,
                    sa,
                    &a_prompt[..s_idle],
                    GdnRestQuantMode::ExactFp32,
                );
                let _ = gpu
                    .prefill_slot_chunk(sa, &a_prompt[s_idle..], true)
                    .unwrap();
                Some(sa)
            } else {
                None
            };

            // 2) Setup Slot B (Active with checkpoint at d_active + diverged 64-tok tail + 4 decode steps)
            let (slot_b, reuse_b, _) = mgr
                .acquire_and_prepare_respelled(gpu, &b_prompt, None)
                .unwrap();
            let _ = gpu
                .prefill_slot_chunk(slot_b, &b_prompt[reuse_b..d_active], false)
                .unwrap();
            assert_eq!(
                gpu.slot_pos(slot_b),
                d_active,
                "{label}: Slot B pos must equal d_active before saving checkpoint"
            );
            let b_mode = if b_int8 {
                GdnRestQuantMode::RestingInt8ValueAxis
            } else {
                GdnRestQuantMode::ExactFp32
            };
            if b_published {
                mgr.save_interior_checkpoint_with_mode(gpu, slot_b, &b_prompt[..d_active], b_mode);
                assert_eq!(
                    mgr.slots.active_immutable_prefix_len(slot_b),
                    d_active,
                    "{label}: Slot B immutable prefix must be published at d_active"
                );
            } else {
                gpu.save_slot_interior_checkpoint(
                    slot_b,
                    &b_prompt[..d_active],
                    b_mode,
                    &mut mgr.gdn_store,
                )
                .unwrap();
            }
            let mut b_cur = gpu
                .prefill_slot_chunk(slot_b, &b_prompt[d_active..], true)
                .unwrap();
            let mut b_got = vec![b_cur];
            for _ in 1..4usize {
                b_cur = gpu.forward_batch_decode_slots(&[slot_b], &[b_cur]).unwrap()[0];
                b_got.push(b_cur);
            }
            if let Some(sa) = slot_a {
                mgr.release_completed(gpu, sa, a_prompt.clone());
            }
            let ckpts_before = mgr.gdn_store.len();
            let mut peak_vram = vram_used_mib(gpu);

            // 3) Measure Q acquire + prefill TTFT (while B is Active & decoding!)
            let t_q0 = Instant::now();
            let (slot_q, reuse_q, _) = mgr.acquire_and_prepare_respelled(gpu, &q, None).unwrap();
            let mut q_cur = gpu.prefill_slot_chunk(slot_q, &q[reuse_q..], true).unwrap();
            let q_ttft_ms = t_q0.elapsed().as_secs_f64() * 1e3;
            peak_vram = peak_vram.max(vram_used_mib(gpu));
            let sha_q = f32_slice_sha256(&gpu.read_logits().unwrap());
            assert_eq!(
                sha_q, ref_q_sha,
                "{label} delta={delta}: Q logits 0-ULP mismatch (slot_q={slot_q} reuse={reuse_q})"
            );

            // 4) Run concurrent 2-slot batch decode (slot_b + slot_q) to verify CoW write isolation
            //    and measure B's decode ITL p95 + full 128-token 0-ULP for BOTH B and Q!
            let mut q_got = vec![q_cur];
            let mut b_itls = Vec::with_capacity(gen_tokens);
            for step in 1..gen_tokens {
                let td0 = Instant::now();
                let nexts = gpu
                    .forward_batch_decode_slots(&[slot_b, slot_q], &[b_cur, q_cur])
                    .unwrap();
                b_itls.push(td0.elapsed().as_secs_f64() * 1e3);
                b_cur = nexts[0];
                q_cur = nexts[1];
                b_got.push(b_cur);
                q_got.push(q_cur);
                if step == 1 {
                    peak_vram = peak_vram.max(vram_used_mib(gpu));
                }
            }
            // One extra B decode step so b_got matches ref_b_all length (4 + gen_tokens - 1 -> +1)
            b_cur = gpu.forward_batch_decode_slots(&[slot_b], &[b_cur]).unwrap()[0];
            b_got.push(b_cur);
            assert_eq!(
                q_got, ref_q_toks,
                "{label} delta={delta}: Q tokens mismatch!"
            );
            assert_eq!(
                b_got, ref_b_all,
                "{label} delta={delta}: concurrent Active B tokens corrupted!"
            );
            let b_itl_p95 = p95(&mut b_itls);
            let ckpts_after = mgr.gdn_store.len();
            assert_eq!(
                ckpts_after, ckpts_before,
                "{label}: must add 0 extra host checkpoints"
            );

            // Release Q so we can revisit A's original conversation right after Q!
            let mut q_hist = q.clone();
            q_hist.extend_from_slice(&q_got[..q_got.len().saturating_sub(1)]);
            mgr.release_completed(gpu, slot_q, q_hist);

            let a_rev_ttft_ms = if a_present {
                let t_a0 = Instant::now();
                let (sa2, ra2, _) = mgr
                    .acquire_and_prepare_respelled(gpu, &a_revisit, None)
                    .unwrap();
                let mut a_cur = gpu
                    .prefill_slot_chunk(sa2, &a_revisit[ra2..], true)
                    .unwrap();
                let dt = t_a0.elapsed().as_secs_f64() * 1e3;
                let sha_a = f32_slice_sha256(&gpu.read_logits().unwrap());
                assert_eq!(
                    sha_a, ref_a_rev_sha,
                    "{label} delta={delta}: A revisit logits 0-ULP mismatch (sa2={sa2} ra2={ra2})"
                );
                let mut a_got = vec![a_cur];
                for _ in 1..gen_tokens {
                    a_cur = gpu.forward_batch_decode_slots(&[sa2], &[a_cur]).unwrap()[0];
                    a_got.push(a_cur);
                }
                assert_eq!(
                    a_got, ref_a_rev_toks,
                    "{label} delta={delta}: A revisit tokens mismatch!"
                );
                dt
            } else {
                0.0
            };

            (
                q_ttft_ms,
                b_itl_p95,
                q_ttft_ms + a_rev_ttft_ms,
                peak_vram,
                slot_q,
                reuse_q,
                mgr.active_vs_idle_switches_1085,
                ckpts_after.saturating_sub(ckpts_before),
            )
        };

        // Warmup both arms
        let _ = run_arm(&mut gpu, 0);
        let _ = run_arm(&mut gpu, delta_b);

        let mut a_q = Vec::with_capacity(rounds);
        let mut b_q = Vec::with_capacity(rounds);
        let mut a_itl = Vec::with_capacity(rounds);
        let mut b_itl = Vec::with_capacity(rounds);
        let mut a_tot = Vec::with_capacity(rounds);
        let mut b_tot = Vec::with_capacity(rounds);
        let mut a_vram = Vec::with_capacity(rounds);
        let mut b_vram = Vec::with_capacity(rounds);
        let mut wins = 0usize;
        let mut last_a = (0usize, 0usize, 0u64);
        let mut last_b = (0usize, 0usize, 0u64);

        for r in 0..rounds {
            let (ma, mb) = if r % 2 == 0 {
                let a = run_arm(&mut gpu, 0);
                let b = run_arm(&mut gpu, delta_b);
                (a, b)
            } else {
                let b = run_arm(&mut gpu, delta_b);
                let a = run_arm(&mut gpu, 0);
                (a, b)
            };
            if mb.0 < ma.0 {
                wins += 1;
            }
            a_q.push(ma.0);
            b_q.push(mb.0);
            a_itl.push(ma.1);
            b_itl.push(mb.1);
            a_tot.push(ma.2);
            b_tot.push(mb.2);
            a_vram.push(ma.3);
            b_vram.push(mb.3);
            last_a = (ma.4, ma.5, ma.6);
            last_b = (mb.4, mb.5, mb.6);
        }

        let aq = med(&mut a_q);
        let bq = med(&mut b_q);
        let ai = med(&mut a_itl);
        let bi = med(&mut b_itl);
        let at = med(&mut a_tot);
        let bt = med(&mut b_tot);
        let av = med(&mut a_vram);
        let bv = med(&mut b_vram);
        let qpct = (bq - aq) / aq.max(1e-6) * 100.0;
        let ipct = (bi - ai) / ai.max(1e-6) * 100.0;
        let tpct = (bt - at) / at.max(1e-6) * 100.0;
        eprintln!(
            "[#1085 ABBA kv={kv_label} vmm={vmm_on}] {label:22} | slot: {}->{} | reuse: {:5}->{:5} | rows: {:5}->{:5} | sw: {}->{} | Q_TTFT: {aq:6.2}->{bq:6.2}ms ({qpct:+6.1}%, {wins}/{rounds}) | B_ITLp95: {ai:5.2}->{bi:5.2}ms ({ipct:+.1}%) | tot+A: {at:6.2}->{bt:6.2}ms ({tpct:+6.1}%) | peak_vram: {av:.0}->{bv:.0}MiB ({:+.0}MiB)",
            last_a.0,
            last_b.0,
            last_a.1,
            last_b.1,
            q.len().saturating_sub(last_a.1),
            q.len().saturating_sub(last_b.1),
            last_a.2,
            last_b.2,
            bv - av,
        );
        if label.starts_with("primary_") {
            assert_eq!(last_b.1, 20_480, "{label}: expected 20,480 reuse under B");
            assert_eq!(last_b.2, 1, "{label}: expected 1 active-vs-idle switch");
            assert!(
                qpct <= -15.0,
                "{label}: expected >= 15% Q TTFT reduction, got {qpct:+.1}%"
            );
            if rounds >= 6 {
                assert!(
                    wins >= 5,
                    "{label}: expected >= 5/6 wins, got {wins}/{rounds}"
                );
            }
        } else if label.starts_with("neg_") {
            assert_eq!(last_b.2, 0, "{label}: negative case must NEVER switch!");
            assert_eq!(
                last_b.1, last_a.1,
                "{label}: negative case must preserve legacy reuse!"
            );
        }
    }
}

#[test]
#[ignore = "requires physical Blackwell GPU, local ext4 NVMe, and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_disk_pop_before_park_1097_abba() {
    use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let disk_dir = std::env::var("Q4_1097_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1097".to_string());
    let rounds: usize = std::env::var("Q4_1097_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1097_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1097_ONLY").ok();
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = 66_048usize;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(2).expect("init_slots(2)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    let max_b = gpu.prefill_max_b();
    eprintln!(
        "[#1097] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
    );

    let read_rss_mib = || -> (f64, f64) {
        let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let mut cur = 0.0;
        let mut hwm = 0.0;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    cur = kb / 1024.0;
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    hwm = kb / 1024.0;
                }
            }
        }
        (cur, hwm)
    };
    let vram_used_mib = |g: &Qwen4GpuEngine| -> f64 {
        let (free, tot) = g.ctx.mem_info().unwrap_or((0, 0));
        tot.saturating_sub(free) as f64 / (1024.0 * 1024.0)
    };
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let n = v.len();
        if n == 0 {
            0.0
        } else if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    };

    // Distinct conversations X, Y, Z differing from token 0 (each 65,536 pure-prefill tokens).
    let x_base: Vec<u32> = (0..65_536usize)
        .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
        .collect();
    let y_base: Vec<u32> = (0..65_536usize)
        .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
        .collect();
    let y_long: Vec<u32> = (0..65_600usize)
        .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
        .collect();
    let z_prompt: Vec<u32> = (0..65_664usize)
        .map(|i| 61_000 + ((i * 13 + 7) % 28_000) as u32)
        .collect();
    let suffix_128: Vec<u32> = (0..128usize).map(|i| 500 + i as u32).collect();
    let suffix_16: Vec<u32> = (0..16usize).map(|i| 700 + i as u32).collect();

    let mut x_q = x_base.clone();
    x_q.extend_from_slice(&suffix_128);
    let mut y_q = y_base.clone();
    y_q.extend_from_slice(&suffix_128);
    let mut x_q16 = x_base.clone();
    x_q16.extend_from_slice(&suffix_16);

    let run_cold_ref = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
        g.reset_slot(0).expect("reset 0");
        let mut cur = g.prefill_slot_chunk(0, prompt, true).expect("cold prefill");
        let mut ids = vec![cur];
        let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
        for _ in 1..gen_tokens {
            cur = g
                .forward_batch_decode_slots(&[0], &[cur])
                .expect("cold dec")[0];
            ids.push(cur);
            hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
        }
        (ids, hashes)
    };

    let (ref_x_ids, ref_x_hashes) = run_cold_ref(&mut gpu, &x_q);
    let (ref_y_ids, ref_y_hashes) = run_cold_ref(&mut gpu, &y_q);
    let (ref_x16_ids, ref_x16_hashes) = run_cold_ref(&mut gpu, &x_q16);
    let (ref_z_ids, ref_z_hashes) = run_cold_ref(&mut gpu, &z_prompt);
    eprintln!(
        "[#1097] Cold 0-ULP oracles ready: X[0..4]={:?} Y[0..4]={:?}",
        &ref_x_ids[..4.min(ref_x_ids.len())],
        &ref_y_ids[..4.min(ref_y_ids.len())]
    );

    // Pre-compute pure-prefill GPU snapshots for X, Y, Y_long once so every round starts from
    // an exact bit-identical fresh initial state (X on NVMe, Y GPU-resident, zero decode).
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
    let pred_x = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact_stream_park_bytes X");
    let seed_x = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
    let pred_y = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact_stream_park_bytes Y");
    let seed_y = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &y_long, false).unwrap();
    let seed_y_long = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    let ram_256m = 256usize * 1024 * 1024;
    let gib2 = 2usize * 1024 * 1024 * 1024;
    let gib16 = 16usize * 1024 * 1024 * 1024;

    let setup_xy = |g: &mut Qwen4GpuEngine,
                    budget: usize,
                    arm_b: bool,
                    use_y_long: bool|
     -> (Q4SlotCacheManager, usize) {
        let _ = std::fs::remove_dir_all(&disk_dir);
        let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.disk_pop_before_park_1097_enabled = arm_b;
        mgr.attach_streaming_disk_park(&disk_dir, budget, false)
            .expect("attach disk");

        // Load pure-prefill X onto slot 0, release cached, then trigger stream-park of X to NVMe.
        let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, &x_base, None).unwrap();
        assert_eq!(sx, 0);
        g.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
            .unwrap();
        mgr.release_completed(g, 0, x_base.clone());

        let y_toks = if use_y_long { &y_long } else { &y_base };
        let y_snap = if use_y_long { &seed_y_long } else { &seed_y };
        // Acquire slot for Y -> evicts X to NVMe!
        let (sy, _, _) = mgr.acquire_and_prepare_respelled(g, y_toks, None).unwrap();
        assert_eq!(sy, 0);
        let actual_x = mgr
            .disk_park
            .as_ref()
            .unwrap()
            .first_entry_total_bytes()
            .expect("X parked on NVMe");
        assert_eq!(
            pred_x, actual_x,
            "exact_stream_park_bytes must match actual on-disk total_bytes to the single byte!"
        );
        g.restore_slot_snapshot(0, y_snap, GdnRestQuantMode::ExactFp32)
            .unwrap();
        mgr.release_completed(g, 0, y_toks.clone());
        (mgr, actual_x)
    };

    // Verify exact byte sizes once upfront.
    let (x_exact_bytes, y_exact_bytes) = {
        let (_m, actual_x) = setup_xy(&mut gpu, gib2, true, false);
        eprintln!(
            "[#1097] Verified exact on-disk snapshot size: X={actual_x} B, Y={pred_y} B (X+Y={} B, 2GiB={gib2} B)",
            actual_x + pred_y
        );
        (actual_x, pred_y)
    };

    let run_turn_verify = |g: &mut Qwen4GpuEngine,
                           mgr: &mut Q4SlotCacheManager,
                           prompt: &[u32],
                           ref_ids: &[u32],
                           ref_hashes: &[String]|
     -> (f64, usize, usize, f64, f64) {
        let v0 = vram_used_mib(g);
        let t0 = Instant::now();
        let (slot, reuse, eff) = mgr
            .acquire_and_prepare_respelled(g, prompt, None)
            .expect("acquire");
        let p_eff = eff.as_deref().unwrap_or(prompt);
        let feed = &p_eff[reuse..];
        let mut cur = g.prefill_slot_chunk(slot, feed, true).expect("prefill");
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let v_peak = v0.max(vram_used_mib(g));
        let (rss_cur, _) = read_rss_mib();
        assert_eq!(
            f32_slice_sha256(&g.read_logits().unwrap()),
            ref_hashes[0],
            "0-ULP logit mismatch at step 0"
        );
        assert_eq!(cur, ref_ids[0], "token ID mismatch at step 0");
        for step in 1..gen_tokens {
            cur = g
                .forward_batch_decode_slots(&[slot], &[cur])
                .expect("decode")[0];
            assert_eq!(
                f32_slice_sha256(&g.read_logits().unwrap()),
                ref_hashes[step],
                "0-ULP logit mismatch at step {step}"
            );
            assert_eq!(cur, ref_ids[step], "token ID mismatch at step {step}");
        }
        mgr.release_completed(g, slot, p_eff.to_vec());
        (ttft_ms, reuse, feed.len(), v_peak, rss_cur)
    };

    let should_run = |name: &str| -> bool {
        only_filter
            .as_deref()
            .is_none_or(|f| f.split(',').any(|p| name.contains(p)))
    };

    // 1 & 2. Primary 2 GiB (warm & cold OS cache) + Control 16 GiB (warm) ABBA N=12
    let mut rss_2gib_b_med = 0.0f64;
    let mut rss_16gib_a_med = 0.0f64;
    for (label, budget, cold_os, measure_two_turn) in [
        ("primary_2gib_warm", gib2, false, true),
        ("primary_2gib_cold", gib2, true, false),
        ("ctrl_16gib_warm", gib16, false, false),
    ] {
        if !should_run(label) {
            continue;
        }
        for arm_b in [false, true] {
            let (mut mgr, _) = setup_xy(&mut gpu, budget, arm_b, false);
            if cold_os {
                mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
            }
            let _ = run_turn_verify(&mut gpu, &mut mgr, &x_q, &ref_x_ids, &ref_x_hashes);
        }
        let mut a_ttft = Vec::with_capacity(rounds);
        let mut b_ttft = Vec::with_capacity(rounds);
        let mut a_2t = Vec::with_capacity(rounds);
        let mut b_2t = Vec::with_capacity(rounds);
        let mut b_read = Vec::with_capacity(rounds);
        let mut b_sha = Vec::with_capacity(rounds);
        let mut b_evict = Vec::with_capacity(rounds);
        let mut b_h2d = Vec::with_capacity(rounds);
        let mut a_vram = Vec::with_capacity(rounds);
        let mut b_vram = Vec::with_capacity(rounds);
        let mut a_rss = Vec::with_capacity(rounds);
        let mut b_rss = Vec::with_capacity(rounds);
        let mut wins = 0usize;
        let mut last_reuse = (0usize, 0usize);
        let mut last_rows = (0usize, 0usize);
        let mut last_hits = (0u64, 0u64);

        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let mut r_a = 0.0;
            let mut r_b = 0.0;
            for arm_b in order {
                let (mut mgr, _) = setup_xy(&mut gpu, budget, arm_b, false);
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let (t1, reuse1, rows1, vp1, rss1) =
                    run_turn_verify(&mut gpu, &mut mgr, &x_q, &ref_x_ids, &ref_x_hashes);
                let st = mgr.disk_park.as_ref().unwrap().budget_state();
                assert_eq!(st.open_read_retained_bytes, 0, "{label}: open_read leak");
                assert_eq!(st.queued_write_bytes, 0, "{label}: queued_write leak");
                assert!(
                    st.accounted_bytes() <= st.disk_budget_bytes,
                    "{label}: disk budget exceeded"
                );
                let mut tot2 = t1;
                if measure_two_turn {
                    if cold_os {
                        mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                    }
                    let (t2, reuse2, rows2, _, _) =
                        run_turn_verify(&mut gpu, &mut mgr, &y_q, &ref_y_ids, &ref_y_hashes);
                    if arm_b {
                        assert_eq!(reuse2, 65_536, "{label}: Y revisit must hit 65,536");
                        assert_eq!(rows2, 128, "{label}: Y revisit must prefill 128 rows");
                    }
                    tot2 += t2;
                }
                if arm_b {
                    r_b = t1;
                    b_ttft.push(t1);
                    b_2t.push(tot2);
                    b_vram.push(vp1);
                    b_rss.push(rss1);
                    let (rm, sm, em, hm) = mgr.disk_pop_before_park_1097_last_timings;
                    b_read.push(rm);
                    b_sha.push(sm);
                    b_evict.push(em);
                    b_h2d.push(hm);
                    last_reuse.1 = reuse1;
                    last_rows.1 = rows1;
                    last_hits.1 = mgr.disk_pop_before_park_1097_hits;
                } else {
                    r_a = t1;
                    a_ttft.push(t1);
                    a_2t.push(tot2);
                    a_vram.push(vp1);
                    a_rss.push(rss1);
                    last_reuse.0 = reuse1;
                    last_rows.0 = rows1;
                    last_hits.0 = mgr.disk_pop_before_park_1097_hits;
                }
            }
            if r_b < r_a {
                wins += 1;
            }
        }
        let am = med(&mut a_ttft);
        let bm = med(&mut b_ttft);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        let a2 = med(&mut a_2t);
        let b2 = med(&mut b_2t);
        let pct2 = (b2 - a2) / a2.max(1e-6) * 100.0;
        let av = med(&mut a_vram);
        let bv = med(&mut b_vram);
        let ar = med(&mut a_rss);
        let br = med(&mut b_rss);
        if label == "primary_2gib_warm" {
            rss_2gib_b_med = br;
        } else if label == "ctrl_16gib_warm" {
            rss_16gib_a_med = ar;
        }
        let (_, hwm) = read_rss_mib();
        eprintln!(
            "[#1097 ABBA] {label:18} | reuse: {:5}->{:5} | rows: {:5}->{:5} | hits: {}->{} | TTFT: {am:7.2}->{bm:7.2}ms ({pct:+6.1}%, {wins}/{rounds}) | 2turn: {a2:7.2}->{b2:7.2}ms ({pct2:+6.1}%) | phases(B): read={:.1} sha={:.1} evictY={:.1} h2d={:.1}ms | vram: {av:.0}->{bv:.0}MiB ({:+.0}) | rss: {ar:.0}->{br:.0}MiB (HWM {hwm:.0}MiB)",
            last_reuse.0,
            last_reuse.1,
            last_rows.0,
            last_rows.1,
            last_hits.0,
            last_hits.1,
            med(&mut b_read),
            med(&mut b_sha),
            med(&mut b_evict),
            med(&mut b_h2d),
            bv - av,
        );
        if label.starts_with("primary_") {
            assert_eq!(last_reuse.1, 65_536);
            assert_eq!(last_rows.1, 128);
            assert_eq!(last_hits.1, 1);
            assert!(
                pct <= -15.0,
                "{label}: expected >=15% TTFT reduction, got {pct:+.1}%"
            );
            if rounds >= 12 {
                assert!(
                    wins >= 10,
                    "{label}: expected >=10/12 wins, got {wins}/{rounds}"
                );
            }
            assert!(
                bv - av <= 16.0,
                "{label}: VRAM delta {:.1} > 16 MiB",
                bv - av
            );
        } else {
            assert_eq!(
                last_hits.1, 0,
                "{label}: generous budget must not trigger tight swap"
            );
            assert!(
                pct <= 2.0,
                "{label}: generous budget regression {pct:+.1}% > 2%"
            );
        }
    }
    if rss_2gib_b_med > 0.0 && rss_16gib_a_med > 0.0 {
        eprintln!(
            "[#1097 RSS] 2GiB_B={rss_2gib_b_med:.1} MiB vs 16GiB_normal_hit={rss_16gib_a_med:.1} MiB (delta={:+.1} MiB)",
            rss_2gib_b_med - rss_16gib_a_med
        );
    }

    // 3. Exact boundary & negative fault-injection suite on real Blackwell GPU + ext4 NVMe!
    if should_run("boundaries") {
        let (mut mgr_fit, _) = setup_xy(&mut gpu, x_exact_bytes + y_exact_bytes, true, false);
        let (_, r_fit, rows_fit, _, _) =
            run_turn_verify(&mut gpu, &mut mgr_fit, &x_q, &ref_x_ids, &ref_x_hashes);
        assert_eq!(mgr_fit.disk_pop_before_park_1097_hits, 0);
        assert_eq!(r_fit, 65_536);
        assert_eq!(rows_fit, 128);

        let (mut mgr_1b, _) = setup_xy(&mut gpu, x_exact_bytes + y_exact_bytes - 1, true, false);
        let (_, r_1b, rows_1b, _, _) =
            run_turn_verify(&mut gpu, &mut mgr_1b, &x_q, &ref_x_ids, &ref_x_hashes);
        assert_eq!(mgr_1b.disk_pop_before_park_1097_hits, 1);
        assert_eq!(r_1b, 65_536);
        assert_eq!(rows_1b, 128);

        let (mut mgr_ygt, _) = setup_xy(&mut gpu, x_exact_bytes, true, true);
        let (_, r_ygt, rows_ygt, _, _) =
            run_turn_verify(&mut gpu, &mut mgr_ygt, &x_q, &ref_x_ids, &ref_x_hashes);
        assert_eq!(mgr_ygt.disk_pop_before_park_1097_hits, 0);
        assert_eq!(r_ygt, 65_536);
        assert_eq!(rows_ygt, 128);

        let (mut mgr_p16, _) = setup_xy(&mut gpu, gib2, true, false);
        let (_, r_p16, rows_p16, _, _) = run_turn_verify(
            &mut gpu,
            &mut mgr_p16,
            &x_q16,
            &ref_x16_ids,
            &ref_x16_hashes,
        );
        assert_eq!(mgr_p16.disk_pop_before_park_1097_hits, 0);
        assert_eq!(mgr_p16.disk_park.as_ref().unwrap().restores, 0);
        assert_eq!(r_p16, 0);
        assert_eq!(rows_p16, x_q16.len());

        let (mut mgr_cor, _) = setup_xy(&mut gpu, gib2, true, false);
        let p_cor = mgr_cor
            .disk_park
            .as_ref()
            .unwrap()
            .first_entry_file_path()
            .unwrap();
        let mut raw = std::fs::read(&p_cor).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&p_cor, &raw).unwrap();
        let (_, r_cor, _, _, _) =
            run_turn_verify(&mut gpu, &mut mgr_cor, &x_q, &ref_x_ids, &ref_x_hashes);
        assert_eq!(r_cor, 0);
        assert_eq!(mgr_cor.disk_pop_before_park_1097_hits, 0);
        let st_cor = mgr_cor.disk_park.as_ref().unwrap().budget_state();
        assert_eq!(st_cor.open_read_retained_bytes, 0);
        assert_eq!(st_cor.queued_write_bytes, 0);

        let (mut mgr_unl, _) = setup_xy(&mut gpu, gib2, true, false);
        let ev_before = mgr_unl.disk_park_evictions;
        mgr_unl
            .disk_park
            .as_mut()
            .unwrap()
            .inject_next_unlink_error_1097 = true;
        let (_, r_unl, _, _, _) =
            run_turn_verify(&mut gpu, &mut mgr_unl, &x_q, &ref_x_ids, &ref_x_hashes);
        assert_eq!(r_unl, 0);
        assert_eq!(
            mgr_unl.disk_park_evictions, ev_before,
            "unlink error must stop Y write"
        );
        let st_unl = mgr_unl.disk_park.as_ref().unwrap().budget_state();
        assert_eq!(st_unl.open_read_retained_bytes, 0);
        assert_eq!(st_unl.queued_write_bytes, 0);
        assert!(st_unl.accounted_bytes() <= st_unl.disk_budget_bytes);
        assert_eq!(
            mgr_unl
                .disk_park
                .as_ref()
                .unwrap()
                .tight_swap_unlink_errors_1097,
            1
        );

        let (mut mgr_z, _) = setup_xy(&mut gpu, gib2, true, false);
        let (_, r_z, _, _, _) =
            run_turn_verify(&mut gpu, &mut mgr_z, &z_prompt, &ref_z_ids, &ref_z_hashes);
        assert_eq!(mgr_z.disk_pop_before_park_1097_hits, 0);
        assert_eq!(mgr_z.disk_park.as_ref().unwrap().restores, 0);
        assert_eq!(r_z, 0);

        eprintln!(
            "[#1097 BOUNDARIES] ALL 7 GPU boundary & fault-injection checks PASSED 100% 0-ULP!"
        );
    }

    // 4. Concurrent decode ITL p95 check (slot 1 decoding alongside slot 0 tight swap).
    if should_run("concurrent") {
        let mut a_p95 = Vec::new();
        let mut b_p95 = Vec::new();
        let p_dec: Vec<u32> = (0..256usize).map(|i| 900 + i as u32).collect();
        for r in 0..rounds.min(6) {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for arm_b in order {
                let (mut mgr, _) = setup_xy(&mut gpu, gib2, arm_b, false);
                gpu.reset_slot(1).unwrap();
                let mut dec_tok = gpu.prefill_slot_chunk(1, &p_dec, true).unwrap();
                // Swap on slot 0, then measure 32 decode ITL steps on slot 1!
                let _ = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &x_q, None)
                    .unwrap();
                let mut itls = Vec::with_capacity(32);
                for _ in 0..32 {
                    let ts = Instant::now();
                    dec_tok = gpu.forward_batch_decode_slots(&[1], &[dec_tok]).unwrap()[0];
                    itls.push(ts.elapsed().as_secs_f64() * 1e3);
                }
                itls.sort_by(|x, y| x.total_cmp(y));
                let p95 = itls[(itls.len() * 95 / 100).min(itls.len() - 1)];
                if arm_b {
                    b_p95.push(p95);
                } else {
                    a_p95.push(p95);
                }
            }
        }
        let am = med(&mut a_p95);
        let bm = med(&mut b_p95);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        eprintln!("[#1097 CONCURRENT] slot1 decode ITL p95: {am:.2}->{bm:.2}ms ({pct:+.1}%)");
        assert!(
            pct <= 2.0,
            "concurrent decode ITL p95 regression {pct:+.1}% > 2%"
        );
    }

    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
#[ignore = "requires physical Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_ram_pre_take_guard_1098_abba() {
    let weights_dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let rounds: usize = std::env::var("Q4_1098_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1098_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1098_ONLY").unwrap_or_default();
    let should_run = |name: &str| -> bool {
        only_filter.is_empty() || only_filter.split(',').any(|f| f.trim() == name)
    };
    let kv_mode = std::env::var("LEANSONIC_KV").unwrap_or_else(|_| "fp16".to_string());

    let max_ctx = 66_048usize;
    let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
        std::path::Path::new(&weights_dir),
        max_ctx,
    )
    .expect("load Qwen4 GPU engine for #1098");
    gpu.init_slots(1).expect("init_slots(1)");
    let max_b = gpu.prefill_max_b();
    assert_eq!(max_b, 18_432, "expected max_b=18432 for #1098");
    eprintln!(
        "[#1098] Loaded Q4 kv={kv_mode} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
    );

    let k_len = 65_536usize;
    let p_base: Vec<u32> = (0..k_len)
        .map(|i| 1_000 + ((i * 31 + 7) % 50_000) as u32)
        .collect();
    let q_base: Vec<u32> = (0..k_len)
        .map(|i| 60_000 + ((i * 29 + 11) % 50_000) as u32)
        .collect();
    let x_512: Vec<u32> = (0..512usize).map(|i| 120_000 + i as u32).collect();
    let y_512: Vec<u32> = (0..512usize).map(|i| 130_000 + i as u32).collect();

    let make_ext = |base: &[u32], tag: u32, len: usize| -> Vec<u32> {
        let mut v = Vec::with_capacity(base.len() + len);
        v.extend_from_slice(base);
        for i in 0..len {
            v.push(tag + i as u32);
        }
        v
    };
    let p_plus_16 = make_ext(&p_base, 140_000, 16);
    let p_plus_31 = make_ext(&p_base, 141_000, 31);
    let p_plus_32 = make_ext(&p_base, 142_000, 32);
    let p_plus_128 = make_ext(&p_base, 143_000, 128);
    let q_plus_128 = make_ext(&q_base, 144_000, 128);

    let k_mult_len = 3 * 18_432usize; // 55,296 = 3 * max_b
    let km_base: Vec<u32> = p_base[..k_mult_len].to_vec();
    let km_plus_16 = make_ext(&km_base, 145_000, 16);

    let logits_sha = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
        f32_slice_sha256(&g.read_logits().unwrap())
    };
    let cold_oracle = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                       prompt: &[u32]|
     -> (Vec<u32>, Vec<String>) {
        g.reset_slot(0).unwrap();
        let mut tok = g.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut ids = Vec::with_capacity(gen_tokens);
        let mut shas = Vec::with_capacity(gen_tokens);
        for step in 0..gen_tokens {
            ids.push(tok);
            shas.push(logits_sha(g));
            if step + 1 < gen_tokens {
                tok = g.forward_batch_decode_slots(&[0], &[tok]).unwrap()[0];
            }
        }
        (ids, shas)
    };
    let (ref_p16_ids, ref_p16_shas) = cold_oracle(&mut gpu, &p_plus_16);
    let (ref_p128_ids, ref_p128_shas) = cold_oracle(&mut gpu, &p_plus_128);
    let (ref_p32_ids, ref_p32_shas) = if should_run("boundaries") {
        cold_oracle(&mut gpu, &p_plus_32)
    } else {
        (Vec::new(), Vec::new())
    };
    let (ref_km16_ids, ref_km16_shas) = if should_run("controls") {
        cold_oracle(&mut gpu, &km_plus_16)
    } else {
        (Vec::new(), Vec::new())
    };
    let (ref_q128_ids, ref_q128_shas) = if should_run("controls") {
        cold_oracle(&mut gpu, &q_plus_128)
    } else {
        (Vec::new(), Vec::new())
    };
    eprintln!(
        "[#1098] Cold 0-ULP oracles ready: P+16[0..4]={:?} P+128[0..4]={:?}",
        &ref_p16_ids[..4.min(ref_p16_ids.len())],
        &ref_p128_ids[..4.min(ref_p128_ids.len())]
    );

    let read_rss_kib = || -> (usize, usize) {
        let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let mut rss = 0usize;
        let mut hwm = 0usize;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                rss = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                hwm = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
        }
        (rss, hwm)
    };
    let vram_used_mib = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> usize {
        let (free, total) = g.ctx.mem_info().unwrap_or((0, 0));
        total.saturating_sub(free) / (1024 * 1024)
    };
    let med = |v: &mut [f64]| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        if v.len() % 2 == 1 {
            v[v.len() / 2]
        } else {
            0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
        }
    };

    let gib4: usize = 4 * 1024 * 1024 * 1024;
    let gib2: usize = 2 * 1024 * 1024 * 1024;

    // Seed pure-prefill snapshot of `base` parked in RAM via `X(512)` eviction.
    let setup_parked = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                        base: &[u32],
                        ram_budget: usize,
                        arm_b: bool|
     -> (Q4SlotCacheManager, f64) {
        let mut mgr = Q4SlotCacheManager::new(1, ram_budget, g.kv_is_nvfp4(), g.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.enable_ram_pre_take_filter_1098 = arm_b;
        g.reset_slot(0).unwrap();
        let (s0, r0, _) = mgr.acquire_and_prepare_respelled(g, base, None).unwrap();
        assert_eq!(r0, 0);
        let _ = g.prefill_slot_chunk(s0, base, false).unwrap();
        mgr.release_completed(g, s0, base.to_vec());

        // Step 1: unrelated X(512) evicts `base` into PromptParkPool.
        let tx = Instant::now();
        let (sx, rx, _) = mgr.acquire_and_prepare_respelled(g, &x_512, None).unwrap();
        assert_eq!(rx, 0);
        let _ = g.prefill_slot_chunk(sx, &x_512, false).unwrap();
        let x_ms = tx.elapsed().as_secs_f64() * 1e3;
        mgr.release_completed(g, sx, x_512.clone());
        assert_eq!(mgr.park_pool.len(), 1, "base must be parked in RAM");
        assert_eq!(mgr.park_pool.restores, 0);
        (mgr, x_ms)
    };

    let run_prefill_only = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                            mgr: &mut Q4SlotCacheManager,
                            prompt: &[u32],
                            dec: Option<&dyn leansonic_core::sticky_slot::TokenByteDecoder>|
     -> (usize, usize, f64, u32) {
        let t0 = Instant::now();
        let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, dec).unwrap();
        let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
        let rows = eff_slice.len().saturating_sub(reuse);
        let tok = g
            .prefill_slot_chunk(slot, &eff_slice[reuse..], true)
            .unwrap();
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        mgr.release_completed(g, slot, eff_slice.to_vec());
        (reuse, rows, ttft_ms, tok)
    };

    let run_verify_gen = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                          mgr: &mut Q4SlotCacheManager,
                          prompt: &[u32],
                          dec: Option<&dyn leansonic_core::sticky_slot::TokenByteDecoder>,
                          ref_ids: &[u32],
                          ref_shas: &[String]|
     -> (usize, usize, f64, f64) {
        let t0 = Instant::now();
        let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, dec).unwrap();
        let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
        let rows = eff_slice.len().saturating_sub(reuse);
        let mut tok = g
            .prefill_slot_chunk(slot, &eff_slice[reuse..], true)
            .unwrap();
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let td = Instant::now();
        for step in 0..gen_tokens {
            assert_eq!(tok, ref_ids[step], "0-ULP token mismatch at step {step}");
            assert_eq!(
                logits_sha(g),
                ref_shas[step],
                "0-ULP logits SHA mismatch at step {step}"
            );
            if step + 1 < gen_tokens {
                tok = g.forward_batch_decode_slots(&[slot], &[tok]).unwrap()[0];
            }
        }
        let dec_s = td.elapsed().as_secs_f64();
        let dec_tps = (gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9);
        mgr.release_completed(g, slot, eff_slice.to_vec());
        (reuse, rows, ttft_ms, dec_tps)
    };

    // 1. Primary #1098 ABBA (`N = 12` after 1 warmup): P -> X -> P+16 -> Y -> P+128
    if should_run("primary") {
        let mut a_rev = Vec::new();
        let mut b_rev = Vec::new();
        let mut a_tot = Vec::new();
        let mut b_tot = Vec::new();
        let mut a_p16 = Vec::new();
        let mut b_p16 = Vec::new();
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        let mut peak_vram_a = 0usize;
        let mut peak_vram_b = 0usize;
        let mut max_pool_bytes_b = 0usize;
        let mut max_spare_bytes_b = 0usize;
        let mut max_rss_a = 0usize;
        let mut max_rss_b = 0usize;

        // Separate cloned-trial 0-ULP 32-token verification for initial P+16 (both arms):
        for arm_b in [false, true] {
            let (mut mgr_chk, _) = setup_parked(&mut gpu, &p_base, gib4, arm_b);
            let (r16, rows16, _, _) = run_verify_gen(
                &mut gpu,
                &mut mgr_chk,
                &p_plus_16,
                None,
                &ref_p16_ids,
                &ref_p16_shas,
            );
            assert_eq!(r16, 0, "P+16 must be cold (0 reuse)");
            assert_eq!(rows16, k_len + 16);
            if arm_b {
                assert_eq!(mgr_chk.park_pool.len(), 1, "B must preserve P after P+16");
                assert_eq!(mgr_chk.park_pool.restores, 0);
                assert_eq!(mgr_chk.park_pool.pre_take_rejects_1098, 1);
            } else {
                assert_eq!(mgr_chk.park_pool.len(), 0, "A destroys P on P+16");
                assert_eq!(
                    mgr_chk.park_pool.restores, 1,
                    "A falsely increments pool.restores"
                );
                assert_eq!(mgr_chk.park_restores, 0);
            }
        }

        let mut wins = 0usize;
        for r in 0..=rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let mut pair_a = 0.0f64;
            let mut pair_b = 0.0f64;
            for arm_b in order {
                let (mut mgr, x_ms) = setup_parked(&mut gpu, &p_base, gib4, arm_b);
                // Step 2: P+16 (pure prefill transition, no decode advance!)
                let (r16, rows16, p16_ms, _) =
                    run_prefill_only(&mut gpu, &mut mgr, &p_plus_16, None);
                assert_eq!(r16, 0);
                assert_eq!(rows16, k_len + 16);
                if arm_b {
                    assert_eq!(mgr.park_pool.len(), 1);
                    assert_eq!(mgr.park_pool.restores, 0);
                    assert_eq!(mgr.park_pool.pre_take_rejects_1098, 1);
                    max_pool_bytes_b = max_pool_bytes_b
                        .max(mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes());
                } else {
                    assert_eq!(mgr.park_pool.len(), 0);
                }
                // Step 3: unrelated Y(512) (P+16 unaligned -> #1067 skips auto-park; X/Y < 2048)
                let (ry, _, y_ms, _) = run_prefill_only(&mut gpu, &mut mgr, &y_512, None);
                assert_eq!(ry, 0);
                // Step 4: P+128 revisit + 32-token 0-ULP verify!
                let (r128, rows128, rev_ms, dec_tps) = run_verify_gen(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_128,
                    None,
                    &ref_p128_ids,
                    &ref_p128_shas,
                );
                let vm = vram_used_mib(&gpu);
                let (rss_kib, _) = read_rss_kib();
                if arm_b {
                    assert_eq!(r128, k_len);
                    assert_eq!(rows128, 128);
                    assert_eq!(mgr.park_restores, 1);
                    assert_eq!(mgr.park_pool.restores, 1);
                    max_spare_bytes_b = max_spare_bytes_b.max(mgr.park_pool.spare_kv_bytes());
                    peak_vram_b = peak_vram_b.max(vm);
                    max_rss_b = max_rss_b.max(rss_kib / 1024);
                    pair_b = rev_ms;
                } else {
                    assert_eq!(r128, 0);
                    assert_eq!(rows128, k_len + 128);
                    assert_eq!(mgr.park_restores, 0);
                    peak_vram_a = peak_vram_a.max(vm);
                    max_rss_a = max_rss_a.max(rss_kib / 1024);
                    pair_a = rev_ms;
                }
                let tot_ms = x_ms + p16_ms + y_ms + rev_ms;
                if r > 0 {
                    if arm_b {
                        b_rev.push(rev_ms);
                        b_tot.push(tot_ms);
                        b_p16.push(p16_ms);
                        b_tps.push(dec_tps);
                    } else {
                        a_rev.push(rev_ms);
                        a_tot.push(tot_ms);
                        a_p16.push(p16_ms);
                        a_tps.push(dec_tps);
                    }
                }
            }
            if r > 0 && pair_b < pair_a {
                wins += 1;
            }
        }
        let am_rev = med(&mut a_rev);
        let bm_rev = med(&mut b_rev);
        let rev_pct = (bm_rev - am_rev) / am_rev * 100.0;
        let am_tot = med(&mut a_tot);
        let bm_tot = med(&mut b_tot);
        let tot_pct = (bm_tot - am_tot) / am_tot * 100.0;
        let am_p16 = med(&mut a_p16);
        let bm_p16 = med(&mut b_p16);
        let p16_pct = (bm_p16 - am_p16) / am_p16 * 100.0;
        let am_tps = med(&mut a_tps);
        let bm_tps = med(&mut b_tps);
        let tps_pct = (bm_tps - am_tps) / am_tps * 100.0;
        let (_, hwm_kib) = read_rss_kib();
        eprintln!(
            "[#1098 ABBA] primary_p16_p128 | revTTFT: {am_rev:.2}->{bm_rev:.2}ms ({rev_pct:+.1}%, {wins}/{rounds}) | tot(X..rev): {am_tot:.2}->{bm_tot:.2}ms ({tot_pct:+.1}%) | initP16: {am_p16:.2}->{bm_p16:.2}ms ({p16_pct:+.2}%) | dec: {am_tps:.1}->{bm_tps:.1}tok/s ({tps_pct:+.2}%) | vram: {peak_vram_a}->{peak_vram_b}MiB ({:+}MiB) | pool+spare: {:.1}MiB (spare {:.1}MiB) | rss: {max_rss_a}->{max_rss_b}MiB (HWM {}MiB)",
            peak_vram_b as isize - peak_vram_a as isize,
            max_pool_bytes_b as f64 / (1024.0 * 1024.0),
            max_spare_bytes_b as f64 / (1024.0 * 1024.0),
            hwm_kib / 1024,
        );
        assert!(
            rev_pct <= -20.0,
            "revisit TTFT improvement {rev_pct:+.1}% did not meet -20%"
        );
        assert!(
            wins >= (rounds * 5) / 6,
            "ABBA wins {wins}/{rounds} below threshold"
        );
        assert!(tot_pct < 0.0, "total X..revisit TTFT must improve");
        assert!(
            p16_pct <= 2.0,
            "initial P+16 TTFT regressed {p16_pct:+.2}% > 2%"
        );
        assert!(
            tps_pct >= -2.0,
            "decode tok/s regressed {tps_pct:+.2}% < -2%"
        );
        assert!(peak_vram_b <= peak_vram_a + 16, "VRAM delta > 16 MiB");
    }

    // 2. Controls ABBA (`ctrl_k_mult_maxb` single eligible hit & `ctrl_728_pingpong` alternating).
    if should_run("controls") {
        // 2a. K = 3 * max_b = 55,296 -> P+16 is eligible on FIRST try!
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        for r in 0..=rounds {
            for arm_b in if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let (mut mgr, _) = setup_parked(&mut gpu, &km_base, gib4, arm_b);
                let (reuse, rows, ms, tps) = run_verify_gen(
                    &mut gpu,
                    &mut mgr,
                    &km_plus_16,
                    None,
                    &ref_km16_ids,
                    &ref_km16_shas,
                );
                assert_eq!(reuse, k_mult_len);
                assert_eq!(rows, 16);
                assert_eq!(mgr.park_pool.pre_take_rejects_1098, 0);
                if r > 0 {
                    if arm_b {
                        b_ms.push(ms);
                        b_tps.push(tps);
                    } else {
                        a_ms.push(ms);
                        a_tps.push(tps);
                    }
                }
            }
        }
        let am = med(&mut a_ms);
        let bm = med(&mut b_ms);
        let pct = (bm - am) / am * 100.0;
        let at = med(&mut a_tps);
        let bt = med(&mut b_tps);
        let tpct = (bt - at) / at * 100.0;
        eprintln!(
            "[#1098 CTRL] k_mult_maxb (55296+16): TTFT {am:.2}->{bm:.2}ms ({pct:+.2}%) | dec {at:.1}->{bt:.1}tok/s ({tpct:+.2}%)"
        );
        assert!(pct <= 2.0, "k_mult_maxb TTFT regressed {pct:+.2}%");
        assert!(tpct >= -2.0, "k_mult_maxb decode regressed {tpct:+.2}%");

        // 2b. #728 tight-budget (2 GiB) eligible alternating P+128 <-> Q+128 control:
        let mut a7 = Vec::new();
        let mut b7 = Vec::new();
        let mut a7t = Vec::new();
        let mut b7t = Vec::new();
        for r in 0..=rounds.min(6) {
            for arm_b in if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let mut mgr =
                    Q4SlotCacheManager::new(1, gib2, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
                mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
                mgr.park_mode = PromptParkMode::Auto;
                mgr.enable_ram_pre_take_filter_1098 = arm_b;
                gpu.reset_slot(0).unwrap();
                let (sp, _, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
                    .unwrap();
                let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
                mgr.release_completed(&gpu, sp, p_base.clone());
                // Q_base evicts P into 2 GiB RAM (1.35 GiB <= 2 GiB < 2.70 GiB):
                let (sq, _, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, &q_base, None)
                    .unwrap();
                let _ = gpu.prefill_slot_chunk(sq, &q_base, false).unwrap();
                mgr.release_completed(&gpu, sq, q_base.clone());
                assert_eq!(mgr.park_pool.len(), 1);
                // Now P+128 pops P BEFORE parking Q (#728) -> 0 evictions!
                let (rp, rowsp, ms_p, tps_p) = run_verify_gen(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_128,
                    None,
                    &ref_p128_ids,
                    &ref_p128_shas,
                );
                assert_eq!(rp, k_len);
                assert_eq!(rowsp, 128);
                assert_eq!(
                    mgr.park_pool.evictions, 0,
                    "#728 pop-before-park must have 0 evictions"
                );
                // And Q+128 recovers parked Q with 0-ULP!
                let (rq, rowsq, _, _) = run_verify_gen(
                    &mut gpu,
                    &mut mgr,
                    &q_plus_128,
                    None,
                    &ref_q128_ids,
                    &ref_q128_shas,
                );
                assert_eq!(rq, k_len);
                assert_eq!(rowsq, 128);
                if r > 0 {
                    if arm_b {
                        b7.push(ms_p);
                        b7t.push(tps_p);
                    } else {
                        a7.push(ms_p);
                        a7t.push(tps_p);
                    }
                }
            }
        }
        let am7 = med(&mut a7);
        let bm7 = med(&mut b7);
        let pct7 = (bm7 - am7) / am7 * 100.0;
        let at7 = med(&mut a7t);
        let bt7 = med(&mut b7t);
        let tpct7 = (bt7 - at7) / at7 * 100.0;
        eprintln!(
            "[#1098 CTRL] #728 tight_2gib_alternating: TTFT {am7:.2}->{bm7:.2}ms ({pct7:+.2}%) | dec {at7:.1}->{bt7:.1}tok/s ({tpct7:+.2}%)"
        );
        assert!(pct7 <= 2.0, "#728 alternating TTFT regressed {pct7:+.2}%");
        assert!(
            tpct7 >= -2.0,
            "#728 alternating decode regressed {tpct7:+.2}%"
        );
    }

    // 3. Real-GPU Boundary & Provenance Matrix (6/6 checks, 100% 0-ULP).
    if should_run("boundaries") {
        // 3a. Suffix 31 rejected -> P preserved -> Y -> Suffix 32 accepted 0-ULP!
        let (mut mgr31, _) = setup_parked(&mut gpu, &p_base, gib4, true);
        let (r31, _, _, _) = run_prefill_only(&mut gpu, &mut mgr31, &p_plus_31, None);
        assert_eq!(r31, 0);
        assert_eq!(mgr31.park_pool.len(), 1);
        assert_eq!(mgr31.park_pool.restores, 0);
        assert_eq!(mgr31.park_pool.pre_take_rejects_1098, 1);
        let _ = run_prefill_only(&mut gpu, &mut mgr31, &y_512, None);
        let (r32, rows32, _, _) = run_verify_gen(
            &mut gpu,
            &mut mgr31,
            &p_plus_32,
            None,
            &ref_p32_ids,
            &ref_p32_shas,
        );
        assert_eq!(r32, k_len);
        assert_eq!(rows32, 32);

        // 3b. BPE respelling path: synthetic byte decoder merges trailing 2 tokens of P.
        struct BoundaryRespelDec {
            t_a: u32,
            t_b: u32,
            t_ab: u32,
        }
        impl leansonic_core::sticky_slot::TokenByteDecoder for BoundaryRespelDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                if id == self.t_a {
                    b"AB"
                } else if id == self.t_b {
                    b"CD"
                } else if id == self.t_ab {
                    b"ABCD"
                } else if (120_000..130_000).contains(&id) {
                    b"X"
                } else if (130_000..140_000).contains(&id) {
                    b"Y"
                } else {
                    b"Z"
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }
        let dec = BoundaryRespelDec {
            t_a: p_base[k_len - 2],
            t_b: p_base[k_len - 1],
            t_ab: 199_999,
        };
        let mut resp_16 = p_base[..k_len - 2].to_vec();
        resp_16.push(199_999);
        resp_16.extend(140_000..140_016u32);
        let mut resp_128 = p_base[..k_len - 2].to_vec();
        resp_128.push(199_999);
        resp_128.extend(143_000..143_128u32);
        let (mut mgr_resp, _) = setup_parked(&mut gpu, &p_base, gib4, true);
        let (rr16, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_resp, &resp_16, Some(&dec));
        assert_eq!(rr16, 0);
        assert_eq!(
            mgr_resp.park_pool.len(),
            1,
            "respelled short tail must preserve P"
        );
        assert_eq!(mgr_resp.park_pool.pre_take_rejects_1098, 1);
        let _ = run_prefill_only(&mut gpu, &mut mgr_resp, &y_512, None);
        let (rr128, rows_r128, _, _) = run_verify_gen(
            &mut gpu,
            &mut mgr_resp,
            &resp_128,
            Some(&dec),
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rr128, k_len);
        assert_eq!(rows_r128, 128);
        assert_eq!(mgr_resp.respell_hits, 1);

        // 3c. Narrow 2 GiB RAM competitive eviction: preserved P is cleanly evicted when Q arrives!
        let (mut mgr_ev, _) = setup_parked(&mut gpu, &p_base, gib2, true);
        let _ = run_prefill_only(&mut gpu, &mut mgr_ev, &p_plus_16, None);
        assert_eq!(mgr_ev.park_pool.len(), 1);
        let _ = run_prefill_only(&mut gpu, &mut mgr_ev, &q_base, None);
        let _ = run_prefill_only(&mut gpu, &mut mgr_ev, &y_512, None);
        assert_eq!(
            mgr_ev.park_pool.evictions, 1,
            "narrow 2 GiB RAM must allow Q to evict preserved P"
        );
        assert!(mgr_ev.park_pool.used_bytes() <= gib2);

        // 3d. Loop-passes change does not touch P (preserved for original loop_passes=1).
        let (mut mgr_lp, _) = setup_parked(&mut gpu, &p_base, gib4, true);
        let orig_lp = gpu.active_loop_passes();
        let found_diff = mgr_lp.park_pool.take_longest_prefix_respelled_matching_if(
            &mgr_lp.model_key,
            &mgr_lp.quant_mode,
            Some(orig_lp + 1),
            &p_plus_128,
            None,
            |_, _| true,
        );
        assert!(found_diff.is_none());
        assert_eq!(mgr_lp.park_pool.len(), 1);
        assert_eq!(mgr_lp.park_pool.restores, 0);

        // 3e. Real mid-prefill cancel (`release_cancelled_prefix_checkpoint` at 65,536 -> pure prefill)
        //     AND decode-contaminated slot (`forward_batch_decode_slots` -> NOT pure prefill!).
        let mut mgr_can = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr_can.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr_can.park_mode = PromptParkMode::Auto;
        mgr_can.enable_ram_pre_take_filter_1098 = true;
        gpu.reset_slot(0).unwrap();
        let (sc, _, _) = mgr_can
            .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
            .unwrap();
        let _ = gpu
            .prefill_slot_chunk(sc, &p_plus_128[..k_len], false)
            .unwrap();
        let saved = mgr_can
            .slots
            .release_cancelled_prefix_checkpoint(sc, &p_plus_128, 1, k_len);
        assert_eq!(saved, k_len);
        let _ = run_prefill_only(&mut gpu, &mut mgr_can, &x_512, None);
        assert_eq!(mgr_can.park_pool.len(), 1);
        let (rc16, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_can, &p_plus_16, None);
        assert_eq!(rc16, 0);
        assert_eq!(
            mgr_can.park_pool.len(),
            1,
            "cancelled pure-prefill P must survive P+16"
        );
        let _ = run_prefill_only(&mut gpu, &mut mgr_can, &y_512, None);
        let (rc128, rows_c128, _, _) = run_verify_gen(
            &mut gpu,
            &mut mgr_can,
            &p_plus_128,
            None,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rc128, k_len);
        assert_eq!(rows_c128, 128);

        // Decode-contaminated slot: 65,535 prefill + 1 decode -> 65,536 -> MUST NOT be salvaged!
        let mut mgr_dec = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr_dec.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr_dec.park_mode = PromptParkMode::Auto;
        mgr_dec.enable_ram_pre_take_filter_1098 = true;
        gpu.reset_slot(0).unwrap();
        let (sd, _, _) = mgr_dec
            .acquire_and_prepare_respelled(&mut gpu, &p_base[..k_len - 1], None)
            .unwrap();
        let d0 = gpu
            .prefill_slot_chunk(sd, &p_base[..k_len - 1], true)
            .unwrap();
        let _ = gpu.forward_batch_decode_slots(&[sd], &[d0]).unwrap();
        assert!(gpu.slot_has_decode_tokens(sd));
        let mut dec_hist = p_base[..k_len - 1].to_vec();
        dec_hist.push(d0);
        mgr_dec.release_completed(&gpu, sd, dec_hist.clone());
        let _ = run_prefill_only(&mut gpu, &mut mgr_dec, &x_512, None);
        let dec_query = make_ext(&dec_hist, 149_000, 128);
        let (rd, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_dec, &dec_query, None);
        assert_eq!(
            rd, 0,
            "decode-contaminated parked snapshot must NEVER be salvaged"
        );
        assert_eq!(mgr_dec.park_restores, 0);

        // 3f. Corrupt snapshot failure on GPU restore is NOT returned to park_pool (fail-closed).
        let (mut mgr_bad, _) = setup_parked(&mut gpu, &p_base, gib4, true);
        let popped = mgr_bad
            .park_pool
            .take_longest_prefix_respelled_matching(
                &mgr_bad.model_key,
                &mgr_bad.quant_mode,
                Some(1),
                &p_plus_128,
                None,
            )
            .unwrap()
            .0;
        let mut corrupt_snap = popped.snapshot;
        corrupt_snap.kv_bytes.truncate(16); // corrupt KV length
        assert!(mgr_bad.park_pool.park_with_checkpoints_and_provenance(
            popped.key,
            popped.tokens,
            corrupt_snap,
            &[],
            true,
            true,
        ));
        let (r_bad, _, _, _) = run_prefill_only(&mut gpu, &mut mgr_bad, &p_plus_128, None);
        assert_eq!(r_bad, 0);
        assert_eq!(mgr_bad.park_restores, 0);
        assert_eq!(
            mgr_bad.park_pool.len(),
            0,
            "corrupted entry failing GPU restore must NOT be left in park_pool"
        );

        eprintln!(
            "[#1098 BOUNDARIES] ALL 6 GPU boundary, respell, cancel, decode-purity & corrupt checks PASSED 100% 0-ULP!"
        );
    }
}

#[test]
#[ignore = "requires physical Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_ram_exact_fallback_1132_abba() {
    let weights_dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let rounds: usize = std::env::var("Q4_1132_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1132_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1132_ONLY").unwrap_or_default();
    let should_run = |name: &str| -> bool {
        only_filter.is_empty() || only_filter.split(',').any(|f| f.trim() == name)
    };
    let kv_mode = std::env::var("LEANSONIC_KV").unwrap_or_else(|_| "fp16".to_string());

    let max_ctx = 66_048usize;
    let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
        std::path::Path::new(&weights_dir),
        max_ctx,
    )
    .expect("load Qwen4 GPU engine for #1132");
    gpu.init_slots(1).expect("init_slots(1)");
    let max_b = gpu.prefill_max_b();
    assert_eq!(max_b, 18_432, "expected max_b=18432 for #1132");
    eprintln!(
        "[#1132] Loaded Q4 kv={kv_mode} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
    );

    let k_len = 65_536usize;
    let s_len = 45_056usize;
    let s_bad_len = 47_104usize;
    let p_base: Vec<u32> = (0..k_len)
        .map(|i| 1_000 + ((i * 31 + 7) % 50_000) as u32)
        .collect();
    let s_base: Vec<u32> = p_base[..s_len].to_vec();
    let s_bad_base: Vec<u32> = p_base[..s_bad_len].to_vec();
    let x_512: Vec<u32> = (0..512usize).map(|i| 120_000 + i as u32).collect();
    let y_512: Vec<u32> = (0..512usize).map(|i| 130_000 + i as u32).collect();
    let z_512: Vec<u32> = (0..512usize).map(|i| 135_000 + i as u32).collect();

    let make_ext = |base: &[u32], tag: u32, len: usize| -> Vec<u32> {
        let mut v = Vec::with_capacity(base.len() + len);
        v.extend_from_slice(base);
        for i in 0..len {
            v.push(tag + i as u32);
        }
        v
    };
    let t_p16 = make_ext(&p_base, 140_000, 16);
    let p_plus_31 = make_ext(&p_base, 141_000, 31);
    let p_plus_32 = make_ext(&p_base, 142_000, 32);
    let p_plus_128 = make_ext(&p_base, 143_000, 128);
    let s_branch_128 = make_ext(&s_base, 146_000, 128);

    let logits_sha = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
        f32_slice_sha256(&g.read_logits().unwrap())
    };
    let cold_oracle = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                       prompt: &[u32]|
     -> (Vec<u32>, Vec<String>) {
        g.reset_slot(0).unwrap();
        let mut tok = g.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut ids = Vec::with_capacity(gen_tokens);
        let mut shas = Vec::with_capacity(gen_tokens);
        for step in 0..gen_tokens {
            ids.push(tok);
            shas.push(logits_sha(g));
            if step + 1 < gen_tokens {
                tok = g.forward_batch_decode_slots(&[0], &[tok]).unwrap()[0];
            }
        }
        (ids, shas)
    };
    let (ref_t_ids, ref_t_shas) = cold_oracle(&mut gpu, &t_p16);
    let (ref_p128_ids, ref_p128_shas) = cold_oracle(&mut gpu, &p_plus_128);
    let (ref_p31_ids, ref_p31_shas) = if should_run("controls") {
        cold_oracle(&mut gpu, &p_plus_31)
    } else {
        (Vec::new(), Vec::new())
    };
    let (ref_p32_ids, ref_p32_shas) = if should_run("controls") {
        cold_oracle(&mut gpu, &p_plus_32)
    } else {
        (Vec::new(), Vec::new())
    };
    let (ref_sbr_ids, ref_sbr_shas) = if should_run("s_branch") {
        cold_oracle(&mut gpu, &s_branch_128)
    } else {
        (Vec::new(), Vec::new())
    };

    let read_rss_kib = || -> (usize, usize) {
        let txt = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let mut rss = 0usize;
        let mut hwm = 0usize;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                rss = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                hwm = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
        }
        (rss, hwm)
    };
    let vram_used_mib = |g: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> usize {
        let (free, total) = g.ctx.mem_info().unwrap_or((0, 0));
        total.saturating_sub(free) / (1024 * 1024)
    };
    let pct = |v: &mut [f64], p: f64| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        if v.is_empty() {
            return 0.0;
        }
        if (p - 0.5).abs() < 1e-9 && v.len().is_multiple_of(2) {
            return 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]);
        }
        let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
        v[idx.min(v.len() - 1)]
    };

    let gib4: usize = 4 * 1024 * 1024 * 1024;

    let setup_two = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                     first_base: &[u32],
                     second_base: Option<&[u32]>,
                     arm_b: bool|
     -> (Q4SlotCacheManager, usize, usize) {
        let mut mgr = Q4SlotCacheManager::new(1, gib4, g.kv_is_nvfp4(), g.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.enable_ram_pre_take_filter_1098 = true;
        mgr.enable_ram_exact_fallback_1132 = arm_b;
        g.reset_slot(0).unwrap();

        // 1. first_base -> X(512)
        let (s0, r0, _) = mgr
            .acquire_and_prepare_respelled(g, first_base, None)
            .unwrap();
        assert_eq!(r0, 0);
        let _ = g.prefill_slot_chunk(s0, first_base, false).unwrap();
        mgr.release_completed(g, s0, first_base.to_vec());

        let (sx, rx, _) = mgr.acquire_and_prepare_respelled(g, &x_512, None).unwrap();
        assert_eq!(rx, 0);
        let _ = g.prefill_slot_chunk(sx, &x_512, false).unwrap();
        mgr.release_completed(g, sx, x_512.clone());
        let first_bytes = mgr.park_pool.used_bytes();

        let mut second_bytes = 0usize;
        if let Some(sb) = second_base {
            // 2. second_base -> Y(512)
            let (ss, rs, _) = mgr.acquire_and_prepare_respelled(g, sb, None).unwrap();
            assert_eq!(rs, 0);
            let _ = g.prefill_slot_chunk(ss, sb, false).unwrap();
            mgr.release_completed(g, ss, sb.to_vec());

            let (sy, ry, _) = mgr.acquire_and_prepare_respelled(g, &y_512, None).unwrap();
            assert_eq!(ry, 0);
            let _ = g.prefill_slot_chunk(sy, &y_512, false).unwrap();
            mgr.release_completed(g, sy, y_512.clone());
            second_bytes = mgr.park_pool.used_bytes().saturating_sub(first_bytes);
            assert_eq!(mgr.park_pool.len(), 2, "pool must hold both P and S");
            assert_eq!(mgr.park_pool.restores, 0);
            assert!(
                mgr.park_pool
                    .entries()
                    .iter()
                    .all(|e| e.pure_prefill_verified && e.gdn_exact_fp32),
                "both entries must be pure ExactFp32"
            );
        } else {
            assert_eq!(mgr.park_pool.len(), 1);
            assert_eq!(mgr.park_pool.restores, 0);
        }
        (mgr, first_bytes, second_bytes)
    };

    let run_step_verify = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                           mgr: &mut Q4SlotCacheManager,
                           prompt: &[u32],
                           dec: Option<&dyn leansonic_core::sticky_slot::TokenByteDecoder>,
                           ref_ids: &[u32],
                           ref_shas: &[String]|
     -> (usize, usize, f64, f64, f64) {
        let t0 = Instant::now();
        let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, dec).unwrap();
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
        let rows = eff_slice.len().saturating_sub(reuse);
        let mut tok = g
            .prefill_slot_chunk(slot, &eff_slice[reuse..], true)
            .unwrap();
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let td = Instant::now();
        for step in 0..gen_tokens {
            if !ref_ids.is_empty() {
                assert_eq!(tok, ref_ids[step], "0-ULP token mismatch at step {step}");
                assert_eq!(
                    logits_sha(g),
                    ref_shas[step],
                    "0-ULP logits SHA mismatch at step {step}"
                );
            }
            if step + 1 < gen_tokens {
                tok = g.forward_batch_decode_slots(&[slot], &[tok]).unwrap()[0];
            }
        }
        let dec_s = td.elapsed().as_secs_f64();
        let dec_tps = (gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9);
        mgr.release_completed(g, slot, eff_slice.to_vec());
        (reuse, rows, prep_ms, ttft_ms, dec_tps)
    };

    let run_prefill_only = |g: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                            mgr: &mut Q4SlotCacheManager,
                            prompt: &[u32]|
     -> (usize, usize, f64) {
        let t0 = Instant::now();
        let (slot, reuse, eff) = mgr.acquire_and_prepare_respelled(g, prompt, None).unwrap();
        let eff_slice: &[u32] = eff.as_deref().unwrap_or(prompt);
        let rows = eff_slice.len().saturating_sub(reuse);
        let _ = g
            .prefill_slot_chunk(slot, &eff_slice[reuse..], false)
            .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        mgr.release_completed(g, slot, eff_slice.to_vec());
        (reuse, rows, ms)
    };

    // 1. Primary #1132 ABBA (`N = 12` after warmup): (P, S) -> T=P+16 -> Z(512) -> P+128
    if should_run("primary") {
        let mut a_t = Vec::new();
        let mut b_t = Vec::new();
        let mut a_seq = Vec::new();
        let mut b_seq = Vec::new();
        let mut a_p128 = Vec::new();
        let mut b_p128 = Vec::new();
        let mut a_prep = Vec::new();
        let mut b_prep = Vec::new();
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        let mut s_h2d_bytes = 0usize;
        let mut peak_vram_a = 0usize;
        let mut peak_vram_b = 0usize;
        let mut max_pool_plus_spare_b = 0usize;
        let mut max_rss_a = 0usize;
        let mut max_rss_b = 0usize;
        let mut wins = 0usize;

        for r in 0..=rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let mut pair_a = 0.0f64;
            let mut pair_b = 0.0f64;
            for arm_b in order {
                let (mut mgr, _p_bytes, s_bytes) =
                    setup_two(&mut gpu, &p_base, Some(&s_base), arm_b);
                s_h2d_bytes = s_bytes;
                // Verify #1112 peek == take 1-to-1 before take
                let peek_len = mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, None);
                assert_eq!(peek_len, if arm_b { s_len } else { 0 });

                let (rt, rowst, prep_ms, t_ms, t_tps) =
                    run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                if arm_b {
                    assert_eq!(rt, s_len, "B must rescue S=45056");
                    assert_eq!(rowst, k_len + 16 - s_len);
                    assert_eq!(mgr.park_pool.len(), 1, "B must keep P intact");
                    assert_eq!(mgr.park_pool.entries()[0].tokens.len(), k_len);
                    assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 1);
                    assert_eq!(mgr.park_pool.pre_take_candidate_rejects_1132, 1);
                    assert_eq!(mgr.park_pool.pre_take_rejects_1098, 0);
                } else {
                    assert_eq!(rt, 0, "A must miss T=P+16");
                    assert_eq!(rowst, k_len + 16);
                    assert_eq!(mgr.park_pool.len(), 2, "A keeps both P and S");
                    assert_eq!(mgr.park_pool.pre_take_rejects_1098, 1);
                }
                let ps_b = mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes();
                if arm_b {
                    max_pool_plus_spare_b = max_pool_plus_spare_b.max(ps_b);
                }
                assert!(ps_b <= gib4, "pool+spare must stay <= 4 GiB");

                // Z(512) -> P+128
                let (_, _, z_ms) = run_prefill_only(&mut gpu, &mut mgr, &z_512);
                let (rp128, rows128, _, p128_ms, _p128_tps) = run_step_verify(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_128,
                    None,
                    &ref_p128_ids,
                    &ref_p128_shas,
                );
                assert_eq!(rp128, k_len, "both arms must preserve and restore P=65536");
                assert_eq!(rows128, 128);
                let seq_ms = t_ms + z_ms + p128_ms;

                let vm = vram_used_mib(&gpu);
                let (rss, _) = read_rss_kib();
                if arm_b {
                    peak_vram_b = peak_vram_b.max(vm);
                    max_rss_b = max_rss_b.max(rss);
                    pair_b = t_ms;
                    if r > 0 {
                        b_t.push(t_ms);
                        b_seq.push(seq_ms);
                        b_p128.push(p128_ms);
                        b_prep.push(prep_ms);
                        b_tps.push(t_tps);
                    }
                } else {
                    peak_vram_a = peak_vram_a.max(vm);
                    max_rss_a = max_rss_a.max(rss);
                    pair_a = t_ms;
                    if r > 0 {
                        a_t.push(t_ms);
                        a_seq.push(seq_ms);
                        a_p128.push(p128_ms);
                        a_prep.push(prep_ms);
                        a_tps.push(t_tps);
                    }
                }
            }
            if r > 0 && pair_b < pair_a {
                wins += 1;
            }
        }
        let (_, hwm_kib) = read_rss_kib();
        let med_at = pct(&mut a_t, 0.5);
        let p95_at = pct(&mut a_t, 0.95);
        let med_bt = pct(&mut b_t, 0.5);
        let p95_bt = pct(&mut b_t, 0.95);
        let med_as = pct(&mut a_seq, 0.5);
        let med_bs = pct(&mut b_seq, 0.5);
        let med_ap128 = pct(&mut a_p128, 0.5);
        let med_bp128 = pct(&mut b_p128, 0.5);
        let med_aprep = pct(&mut a_prep, 0.5);
        let med_bprep = pct(&mut b_prep, 0.5);
        let med_atps = pct(&mut a_tps, 0.5);
        let med_btps = pct(&mut b_tps, 0.5);
        eprintln!(
            "[#1132 PRIMARY N={rounds}] T_TTFT med={med_at:.2}->{med_bt:.2}ms ({:+.2}%, p95={p95_at:.2}->{p95_bt:.2}ms, wins={wins}/{rounds}) | \
             H2D_prep={med_aprep:.2}->{med_bprep:.2}ms ({:.1}MiB) | Seq_total={med_as:.2}->{med_bs:.2}ms ({:+.2}%) | \
             P+128={med_ap128:.2}->{med_bp128:.2}ms | Dec={med_atps:.1}->{med_btps:.1}tok/s ({:+.2}%) | \
             VRAM={peak_vram_a}->{peak_vram_b}MiB | Pool+Spare={:.1}MiB | RSS={:.0}->{:.0}MiB HWM={:.0}MiB",
            (med_bt - med_at) / med_at * 100.0,
            s_h2d_bytes as f64 / (1024.0 * 1024.0),
            (med_bs - med_as) / med_as * 100.0,
            (med_btps - med_atps) / med_atps * 100.0,
            max_pool_plus_spare_b as f64 / (1024.0 * 1024.0),
            max_rss_a as f64 / 1024.0,
            max_rss_b as f64 / 1024.0,
            hwm_kib as f64 / 1024.0,
        );
    }

    // 2. Separate-branch trade-off (`T=P+16` then `Z` then `S_branch=S+128`)
    if should_run("s_branch") {
        let mut a_tot = Vec::new();
        let mut b_tot = Vec::new();
        let mut a_sbr = Vec::new();
        let mut b_sbr = Vec::new();
        let br_rounds = rounds.min(6);
        for r in 0..=br_rounds {
            for arm_b in [false, true] {
                let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), arm_b);
                let (_, _, _, t_ms, _) =
                    run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                let (_, _, z_ms) = run_prefill_only(&mut gpu, &mut mgr, &z_512);
                let (rsbr, _, _, sbr_ms, _) = run_step_verify(
                    &mut gpu,
                    &mut mgr,
                    &s_branch_128,
                    None,
                    &ref_sbr_ids,
                    &ref_sbr_shas,
                );
                assert_eq!(rsbr, if arm_b { 0 } else { s_len });
                let tot = t_ms + z_ms + sbr_ms;
                if r > 0 {
                    if arm_b {
                        b_tot.push(tot);
                        b_sbr.push(sbr_ms);
                    } else {
                        a_tot.push(tot);
                        a_sbr.push(sbr_ms);
                    }
                }
            }
        }
        let ma = pct(&mut a_tot, 0.5);
        let mb = pct(&mut b_tot, 0.5);
        let msa = pct(&mut a_sbr, 0.5);
        let msb = pct(&mut b_sbr, 0.5);
        eprintln!(
            "[#1132 S_BRANCH N={br_rounds}] T+Z+S_branch total={ma:.2}->{mb:.2}ms ({:+.2}%) | S_branch={msa:.2}->{msb:.2}ms",
            (mb - ma) / ma * 100.0
        );
    }

    // 3. Controls: P-only, normal hit P+128, both-rejected S=47104, reverse order,
    //    tails 31/32/128, loop mismatch, decode-mixed P, BPE respell, #1112 concurrent peek
    if should_run("controls") {
        let ctrl_rounds = rounds.min(6);
        // 3a. P-only all-reject control (A vs B)
        let (mut ap_only, mut bp_only) = (Vec::new(), Vec::new());
        for r in 0..=ctrl_rounds {
            for arm_b in [false, true] {
                let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, None, arm_b);
                let (rt, _, _, ms, _) =
                    run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                assert_eq!(rt, 0);
                if r > 0 {
                    if arm_b {
                        bp_only.push(ms);
                    } else {
                        ap_only.push(ms);
                    }
                }
            }
        }
        // 3b. Normal longest hit P+128 control (A vs B, zero rescan)
        let (mut anorm, mut bnorm) = (Vec::new(), Vec::new());
        for r in 0..=ctrl_rounds {
            for arm_b in [false, true] {
                let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), arm_b);
                let (rp, _, _, ms, _) = run_step_verify(
                    &mut gpu,
                    &mut mgr,
                    &p_plus_128,
                    None,
                    &ref_p128_ids,
                    &ref_p128_shas,
                );
                assert_eq!(rp, k_len);
                assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 0);
                if r > 0 {
                    if arm_b {
                        bnorm.push(ms);
                    } else {
                        anorm.push(ms);
                    }
                }
            }
        }
        // 3c. Both rejected (P=65536 + S=47104 on T=P+16)
        let (mut aboth, mut bboth) = (Vec::new(), Vec::new());
        for r in 0..=ctrl_rounds {
            for arm_b in [false, true] {
                let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_bad_base), arm_b);
                assert_eq!(
                    mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, None),
                    0
                );
                let (rt, _, _, ms, _) =
                    run_step_verify(&mut gpu, &mut mgr, &t_p16, None, &ref_t_ids, &ref_t_shas);
                assert_eq!(rt, 0);
                assert_eq!(mgr.park_pool.len(), 2);
                assert_eq!(mgr.park_pool.pre_take_rejects_1098, 1);
                if arm_b {
                    assert_eq!(mgr.park_pool.pre_take_candidate_rejects_1132, 2);
                    assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 0);
                }
                if r > 0 {
                    if arm_b {
                        bboth.push(ms);
                    } else {
                        aboth.push(ms);
                    }
                }
            }
        }
        eprintln!(
            "[#1132 CONTROLS N={ctrl_rounds}] P-only p95={:.2}->{:.2}ms ({:+.2}%) | NormalHit p95={:.2}->{:.2}ms ({:+.2}%) | BothRej(47104) p95={:.2}->{:.2}ms ({:+.2}%)",
            pct(&mut ap_only, 0.95), pct(&mut bp_only, 0.95),
            (pct(&mut bp_only, 0.95) - pct(&mut ap_only, 0.95)) / pct(&mut ap_only, 0.95) * 100.0,
            pct(&mut anorm, 0.95), pct(&mut bnorm, 0.95),
            (pct(&mut bnorm, 0.95) - pct(&mut anorm, 0.95)) / pct(&mut anorm, 0.95) * 100.0,
            pct(&mut aboth, 0.95), pct(&mut bboth, 0.95),
            (pct(&mut bboth, 0.95) - pct(&mut aboth, 0.95)) / pct(&mut aboth, 0.95) * 100.0,
        );

        // 3d. Reverse order (S parked first, then P supersedes S via #966)
        {
            let mut mgr = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            gpu.reset_slot(0).unwrap();
            let _ = run_prefill_only(&mut gpu, &mut mgr, &s_base);
            let _ = run_prefill_only(&mut gpu, &mut mgr, &x_512);
            assert_eq!(mgr.park_pool.len(), 1);
            let _ = run_prefill_only(&mut gpu, &mut mgr, &p_base);
            let _ = run_prefill_only(&mut gpu, &mut mgr, &y_512);
            assert_eq!(
                mgr.park_pool.len(),
                1,
                "reverse order: P supersedes S via #966"
            );
            assert_eq!(mgr.park_pool.entries()[0].tokens.len(), k_len);
            let (rt, _, _) = run_prefill_only(&mut gpu, &mut mgr, &t_p16);
            assert_eq!(rt, 0);
        }
        // 3e. Tails 31 (rescues S=45056) -> Z -> 32 (hits P=65536), both 0-ULP!
        {
            let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), true);
            let (r31, _, _, _, _) = run_step_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_31,
                None,
                &ref_p31_ids,
                &ref_p31_shas,
            );
            assert_eq!(r31, s_len);
            let _ = run_prefill_only(&mut gpu, &mut mgr, &z_512);
            let (r32, _, _, _, _) = run_step_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_32,
                None,
                &ref_p32_ids,
                &ref_p32_shas,
            );
            assert_eq!(r32, k_len);
        }
        // 3f. Loop mismatch & decode-mixed P controls
        {
            let (mut mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_base), true);
            assert_eq!(
                mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 2, None),
                0
            );
            // Re-park P with decode-mixed provenance (pure_prefill_verified=false) -> fallback MUST NOT fire!
            let popped_p = mgr
                .park_pool
                .take_longest_prefix_respelled_matching(
                    &mgr.model_key,
                    &mgr.quant_mode,
                    Some(1),
                    &p_plus_128,
                    None,
                )
                .unwrap()
                .0;
            assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                popped_p.key,
                popped_p.tokens,
                popped_p.snapshot,
                &[],
                false,
                true,
            ));
            assert_eq!(
                mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, None),
                0
            );
            let (rt, _, _) = run_prefill_only(&mut gpu, &mut mgr, &t_p16);
            assert_eq!(rt, 0);
            assert_eq!(mgr.park_pool.pre_take_fallback_rescues_1132, 0);
        }
        // 3g. BPE respell control: exact-ID rejection does NOT fall through to BPE respell
        {
            struct MapDec(std::collections::HashMap<u32, Vec<u8>>);
            impl leansonic_core::sticky_slot::TokenByteDecoder for MapDec {
                fn token_bytes(&self, id: u32) -> &[u8] {
                    self.0.get(&id).map_or(&[], Vec::as_slice)
                }
                fn is_special_token(&self, _id: u32) -> bool {
                    false
                }
            }
            let mut map = std::collections::HashMap::new();
            for &id in &p_base {
                map.entry(id)
                    .or_insert_with(|| format!("t{id}_").into_bytes());
            }
            for &id in &t_p16[k_len..] {
                map.entry(id)
                    .or_insert_with(|| format!("e{id}_").into_bytes());
            }
            let dec = MapDec(map);
            let (mgr, _, _) = setup_two(&mut gpu, &p_base, Some(&s_bad_base), true);
            assert_eq!(
                mgr.peek_ram_zero_ulp_reuse_len(&t_p16, max_b as u64, 1, Some(&dec)),
                0
            );
        }
        eprintln!(
            "[#1132 CONTROLS] ALL boundary/reverse/loop/decode/BPE/#1112 checks PASSED 100% 0-ULP!"
        );
    }
}

/// Issue `#1113`: Exhaustive `262,144`-case Red->Green verification of
/// `can_auto_park_zero_ulp_1113_ir` vs `#1067` / `#1098` plus NVMe provenance alignment
/// across normal restore, `peek_best_zero_ulp_reuse_len`, and `#1097` tight-swap pre-pop.
#[test]
pub(super) fn red_green_1113_auto_park_decoded_and_nvme_provenance() {
    use leansonic_core::generated_low_ir::{
        can_auto_park_zero_ulp_1067_ir, can_auto_park_zero_ulp_1113_ir,
        can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_restore_nvme_entry_1113_ir,
        should_take_parked_ram_entry_1098_ir,
    };
    use leansonic_core::nvme_prefix_cache::StreamingDiskParkStore;

    // 1. Exact 262,144-case matrix from #1113:
    //    held_len in 65,473..=65,600 (128 values) x max_b in {4096,8192,18432,32768} (4)
    //    x tail in 1..=256 (256) x decoded in {false, true} (2) = 262,144.
    let mut total = 0usize;
    let mut decoded_pass_1067 = 0usize;
    let mut decoded_pass_1098 = 0usize;
    let mut decoded_pass_1113 = 0usize;
    let mut decoded_length_only_pass = 0usize;
    for held_len in 65_473u64..=65_600u64 {
        for &max_b in &[4096u64, 8192, 18_432, 32_768] {
            for tail in 1u64..=256u64 {
                let eff_len = held_len + tail;
                for &decoded in &[false, true] {
                    total += 1;
                    let pure = !decoded;
                    let p1067 = can_auto_park_zero_ulp_1067_ir(held_len, true);
                    let p1113 = can_auto_park_zero_ulp_1113_ir(held_len, true, pure);
                    let z1032 = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len, held_len, max_b, true, decoded,
                    );
                    let p1098 = should_take_parked_ram_entry_1098_ir(pure, true, true, true, z1032);
                    if decoded {
                        if p1067 {
                            decoded_pass_1067 += 1;
                            let z_len_only = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                eff_len, held_len, max_b, true, false,
                            );
                            if z_len_only {
                                decoded_length_only_pass += 1;
                            }
                        }
                        if p1098 {
                            decoded_pass_1098 += 1;
                        }
                        if p1113 {
                            decoded_pass_1113 += 1;
                        }
                    } else {
                        assert_eq!(
                            p1113, p1067,
                            "pure prefill must have zero hit loss vs #1067"
                        );
                    }
                    if p1098 {
                        assert!(
                            p1113,
                            "any #1098-restorable entry must pass #1113 auto-park gate"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(total, 262_144);
    assert_eq!(decoded_pass_1067, 2_048);
    assert_eq!(decoded_pass_1098, 0);
    assert_eq!(decoded_pass_1113, 0);
    assert_eq!(decoded_length_only_pass, 1_887);

    // 2. NVMe provenance alignment: peek_best_zero_ulp_reuse_len and normal restore must
    //    reject `pure_prefill_verified == false` disk entries while preserving pure ones.
    let dir = std::env::temp_dir().join(format!(
        "leansonic_red_green_1113_nvme_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut mgr = Q4SlotCacheManager::new(1, 0, false, "fp16");
    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
    mgr.attach_streaming_disk_park(&dir, 64 * 1024 * 1024, true)
        .unwrap();

    let p_toks: Vec<u32> = (0..64u32).map(|i| 1000 + i).collect();
    let d_toks: Vec<u32> = (0..128u32).map(|i| 1000 + i).collect();
    let q_toks: Vec<u32> = (0..256u32).map(|i| 1000 + i).collect();
    let kv_blob = vec![0xABu8; 4096];
    let rec_blob = vec![0xCDu8; 4096];
    let store: &mut StreamingDiskParkStore = mgr.disk_park.as_mut().unwrap();
    let k_p = PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &p_toks, "", 1);
    let k_d = PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &d_toks, "", 1);
    let mut full_p = kv_blob.clone();
    full_p.extend_from_slice(&rec_blob);
    // Insert longer decoded 128-tok entry FIRST, then shorter pure 64-tok entry so both
    // coexist without `#966` drop_superseded removing the pure 64-tok prefix.
    store
        .stream_park_byte_stream_with_checkpoints_and_purity(
            k_d,
            d_toks.clone(),
            kv_blob.len(),
            rec_blob.len(),
            &[],
            false, // decoded 128-token entry (longer than pure 64-token P!)
            |off, dst| {
                dst.copy_from_slice(&full_p[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    store
        .stream_park_byte_stream_with_checkpoints_and_purity(
            k_p,
            p_toks.clone(),
            kv_blob.len(),
            rec_blob.len(),
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&full_p[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(
        store.len(),
        2,
        "both 128-tok decoded and 64-tok pure entries must coexist"
    );

    // `peek_best_zero_ulp_reuse_len` MUST skip the 128-token decoded disk entry and
    // report only the 64-token pure-prefill entry!
    let peeked = mgr.peek_best_zero_ulp_reuse_len(&q_toks, 18_432, None, |_| false);
    assert_eq!(
        peeked, 64,
        "NVMe peek must ignore decoded 128-tok disk entry and select pure 64-tok entry"
    );

    // `should_restore_nvme_entry_1113_ir` truth table check.
    for &pure in &[false, true] {
        for &exact in &[false, true] {
            for &z in &[false, true] {
                assert_eq!(
                    should_restore_nvme_entry_1113_ir(pure, exact, z),
                    pure && exact && z
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Issue `#1466` (Strata#11410 self-audit): Real Red→Green verification that a shorter RAM
/// prefix (`8,192` tok Conv B) NEVER hides a strictly longer NVMe SSD snapshot (`16,384` tok
/// Conv A), ties (`8,192 == 8,192`) stay in zero-I/O RAM, Conv B remains intact in RAM on
/// NVMe hit, and NVMe corruption fails closed to intact RAM Conv B.
#[test]
pub(super) fn red_green_1466_disk_longer_than_ram_preserves_ram_and_fallbacks() {
    use leansonic_core::generated_low_ir::{
        should_fallback_ram_after_disk_fail_1466_ir, should_prefer_disk_park_over_ram_1466_ir,
    };
    use leansonic_core::sticky_slot::ParkedPromptSnapshot;

    assert!(should_prefer_disk_park_over_ram_1466_ir(16_384, 8_192));
    assert!(!should_prefer_disk_park_over_ram_1466_ir(8_192, 8_192));
    assert!(!should_prefer_disk_park_over_ram_1466_ir(8_192, 16_384));
    assert!(!should_prefer_disk_park_over_ram_1466_ir(0, 8_192));
    assert!(should_fallback_ram_after_disk_fail_1466_ir(
        true, false, 8_192
    ));
    assert!(!should_fallback_ram_after_disk_fail_1466_ir(
        true, true, 8_192
    ));
    assert!(!should_fallback_ram_after_disk_fail_1466_ir(
        false, false, 8_192
    ));
    assert!(!should_fallback_ram_after_disk_fail_1466_ir(true, false, 0));

    let dir = std::env::temp_dir().join(format!(
        "leansonic_red_green_1466_nvme_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut mgr = Q4SlotCacheManager::new(1, 64 * 1024 * 1024, false, "fp16");
    mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
    mgr.attach_streaming_disk_park(&dir, 64 * 1024 * 1024, true)
        .unwrap();

    // Shared 8,192-token prefix (Conv B in RAM) vs 16,384-token Conv A in NVMe SSD!
    let conv_b_toks: Vec<u32> = (0..8_192u32).map(|i| 100 + (i % 5000)).collect();
    let mut conv_a_toks = conv_b_toks.clone();
    conv_a_toks.extend((8_192..16_384u32).map(|i| 6000 + (i % 5000)));
    let mut conv_a_next = conv_a_toks.clone();
    conv_a_next.extend((0..300u32).map(|i| 20_000 + i));

    // Park Conv B (8,192 tok) in RAM pool.
    let key_b =
        PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &conv_b_toks, "", 1);
    assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
        key_b,
        conv_b_toks.clone(),
        ParkedPromptSnapshot {
            kv_bytes: vec![0xBBu8; 4096],
            recurrent_bytes: vec![0xB1u8; 2048],
        },
        &[],
        true,
        true,
    ));
    assert_eq!(mgr.park_pool.len(), 1);

    // Stream-park Conv A (16,384 tok) in NVMe disk store.
    let key_a =
        PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &conv_a_toks, "", 1);
    let mut disk_blob_a = vec![0xAAu8; 4096];
    disk_blob_a.extend_from_slice(&vec![0xA1u8; 2048]);
    mgr.disk_park
        .as_mut()
        .unwrap()
        .stream_park_byte_stream_with_checkpoints_and_purity(
            key_a,
            conv_a_toks.clone(),
            4096,
            2048,
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&disk_blob_a[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

    // (a) Conv A next turn (16,684 tok): MUST prefer NVMe 16,384 over RAM 8,192 AND keep Conv B intact!
    let (ram_l, disk_l, prefer_disk) =
        mgr.plan_park_tier_before_take_1466(&conv_a_next, 18_432, 1, None);
    assert_eq!((ram_l, disk_l, prefer_disk), (8_192, 16_384, true));
    let (restored_len, snap, eff, used_disk) = mgr
        .acquire_best_park_or_disk_snapshot_no_gpu_1466(&conv_a_next, 18_432, 1, None)
        .unwrap()
        .expect("must restore Conv A from NVMe");
    assert!(
        used_disk,
        "#1466(a): must restore from NVMe, not shorter RAM"
    );
    assert_eq!(restored_len, 16_384);
    assert!(eff.is_none());
    assert_eq!(snap.kv_bytes[0], 0xAA);
    assert_eq!(
        mgr.park_pool.len(),
        1,
        "#1466(b): Conv B must remain intact in RAM when NVMe is restored"
    );

    // (b) Equal-length tie (`8,192 == 8,192`): park an 8,192-tok entry on disk too and query
    //     `8,192 + 300` (which does NOT match 16,384 Conv A). MUST stay in zero-I/O RAM!
    let mut conv_b_next = conv_b_toks.clone();
    conv_b_next.extend((0..300u32).map(|i| 30_000 + i));
    let key_b_disk =
        PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &conv_b_toks, "", 1);
    let mut disk_blob_b = vec![0xDDu8; 4096];
    disk_blob_b.extend_from_slice(&vec![0xD1u8; 2048]);
    mgr.disk_park
        .as_mut()
        .unwrap()
        .stream_park_byte_stream_with_checkpoints_and_purity(
            key_b_disk,
            conv_b_toks.clone(),
            4096,
            2048,
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&disk_blob_b[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    let disk_restores_before_tie = mgr.disk_park.as_ref().unwrap().restores;
    let (ram_tie, disk_tie, prefer_tie) =
        mgr.plan_park_tier_before_take_1466(&conv_b_next, 18_432, 1, None);
    assert_eq!((ram_tie, disk_tie, prefer_tie), (8_192, 8_192, false));
    let (tie_len, tie_snap, _, tie_used_disk) = mgr
        .acquire_best_park_or_disk_snapshot_no_gpu_1466(&conv_b_next, 18_432, 1, None)
        .unwrap()
        .expect("tie must restore from RAM");
    assert!(!tie_used_disk, "#1466(c): tie must stay in zero-I/O RAM");
    assert_eq!(tie_len, 8_192);
    assert_eq!(tie_snap.kv_bytes[0], 0xBB);
    assert_eq!(
        mgr.disk_park.as_ref().unwrap().restores,
        disk_restores_before_tie,
        "#1466(c): tie must perform zero NVMe reads"
    );

    // (c) Corrupt NVMe injection on Conv A (16,384 tok): re-insert Conv B in RAM, flip a byte
    //     in Conv A's NVMe file -> NVMe fails closed (SHA-256 mismatch) and Step 3c falls back
    //     to intact RAM Conv B (8,192 tok)!
    let key_b2 =
        PromptParkKey::from_tokens_with_loop(&mgr.model_key, &mgr.quant_mode, &conv_b_toks, "", 1);
    assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
        key_b2,
        conv_b_toks.clone(),
        ParkedPromptSnapshot {
            kv_bytes: vec![0xCCu8; 4096],
            recurrent_bytes: vec![0xC1u8; 2048],
        },
        &[],
        true,
        true,
    ));
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            let mut bytes = std::fs::read(&path).unwrap();
            if let Some(last) = bytes.last_mut() {
                *last ^= 0xFF;
            }
            std::fs::write(&path, &bytes).unwrap();
        }
    }
    let (fb_len, fb_snap, _, fb_used_disk) = mgr
        .acquire_best_park_or_disk_snapshot_no_gpu_1466(&conv_a_next, 18_432, 1, None)
        .unwrap()
        .expect("#1466(d): corrupt NVMe must fail closed to intact RAM fallback");
    assert!(!fb_used_disk, "#1466(d): fallback must come from RAM");
    assert_eq!(fb_len, 8_192);
    assert_eq!(fb_snap.kv_bytes[0], 0xCC);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Issue `#1113`: Real Blackwell GPU `N = 12` interleaved `ABBA` benchmark + 6 controls &
/// separate ext4 NVMe (`256 MiB` RAM + `2/16 GiB` disk) verification on `RTX PRO 5000 72 GB`.
#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_auto_park_decoded_guard_1113_abba() {
    let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
    let rounds: usize = std::env::var("Q4_1113_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1113_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let nvme_root = std::env::var("Q4_1113_NVME_DIR").unwrap_or_else(|_| {
        std::env::temp_dir()
            .join("leansonic_nvme_1113")
            .to_string_lossy()
            .into_owned()
    });

    let k_len: usize = 65_536;
    let max_ctx: usize = 66_048;
    let gib2: usize = 2 * 1024 * 1024 * 1024;
    let gib4: usize = 4 * 1024 * 1024 * 1024;
    let mib256: usize = 256 * 1024 * 1024;
    let gib16: usize = 16 * 1024 * 1024 * 1024;

    let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
        std::path::Path::new(&weights),
        max_ctx,
    )
    .expect("load Qwen4 FP16 KV for #1113");
    gpu.init_slots(2).expect("init 2 slots for #1113");
    let max_b = gpu.prefill_max_b();
    assert_eq!(max_b, 18_432, "expected max_b=18432 for #1113");

    let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
    let d_pref: Vec<u32> = (0..k_len - 1)
        .map(|i| 50_000 + (i % 30_000) as u32)
        .collect();
    let x_512: Vec<u32> = (0..512).map(|i| 120_000 + (i % 10_000) as u32).collect();
    let y_512: Vec<u32> = (0..512).map(|i| 130_000 + (i % 10_000) as u32).collect();
    let make_ext = |base: &[u32], salt: u32, extra: usize| -> Vec<u32> {
        let mut v = Vec::with_capacity(base.len() + extra);
        v.extend_from_slice(base);
        for j in 0..extra {
            v.push(salt + (j as u32));
        }
        v
    };
    let p_plus_128 = make_ext(&p_base, 140_000, 128);

    // Compute actual token0 for D (65,535 prefill + 1 actual decode -> 65,536).
    gpu.reset_slot(0).unwrap();
    let d_tok0 = gpu.prefill_slot_chunk(0, &d_pref, true).unwrap();
    let mut d_full_65536 = d_pref.clone();
    d_full_65536.push(d_tok0);
    let d_plus_128 = make_ext(&d_full_65536, 150_000, 128);

    let sha_logits = |gpu: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
        f32_slice_sha256(&gpu.read_logits().unwrap())
    };

    let run_cold_solo = |gpu: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                         prompt: &[u32]|
     -> (Vec<u32>, Vec<String>) {
        gpu.reset_slot(0).unwrap();
        let mut tok = gpu.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut ids = Vec::with_capacity(gen_tokens);
        let mut shas = Vec::with_capacity(gen_tokens);
        ids.push(tok);
        shas.push(sha_logits(gpu));
        for _ in 1..gen_tokens {
            let out = gpu.forward_batch_decode_slots(&[0], &[tok]).unwrap();
            tok = out[0];
            ids.push(tok);
            shas.push(sha_logits(gpu));
        }
        (ids, shas)
    };

    let (ref_x_ids, ref_x_shas) = run_cold_solo(&mut gpu, &x_512);
    let (ref_y_ids, ref_y_shas) = run_cold_solo(&mut gpu, &y_512);
    let (ref_p128_ids, ref_p128_shas) = run_cold_solo(&mut gpu, &p_plus_128);
    let (ref_d128_ids, ref_d128_shas) = run_cold_solo(&mut gpu, &d_plus_128);

    let peak_vram_mib = |gpu: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> f64 {
        let (free, total) = gpu.ctx.mem_info().unwrap_or((0, 0));
        total.saturating_sub(free) as f64 / (1024.0 * 1024.0)
    };
    let rss_mib = || -> f64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<f64>().ok())
            })
            .map_or(0.0, |kb| kb / 1024.0)
    };

    // Run a single request with full all-position 0-ULP verification, returning
    // (reused_len, rows_fed, ttft_ms, dec_tps, peak_vram_mib).
    let run_req_verify = |gpu: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                          mgr: &mut Q4SlotCacheManager,
                          prompt: &[u32],
                          ref_ids: &[u32],
                          ref_shas: &[String]|
     -> (usize, usize, f64, f64, f64) {
        let t0 = std::time::Instant::now();
        let (sl, reused, eff_opt) = mgr
            .acquire_and_prepare_respelled(gpu, prompt, None)
            .unwrap();
        let eff = eff_opt.as_deref().unwrap_or(prompt);
        let rows = eff.len() - reused;
        let mut tok = gpu.prefill_slot_chunk(sl, &eff[reused..], true).unwrap();
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut pv = peak_vram_mib(gpu);
        assert_eq!(tok, ref_ids[0], "token0 mismatch vs cold solo");
        assert_eq!(sha_logits(gpu), ref_shas[0], "pos0 logits 0-ULP mismatch");
        let td0 = std::time::Instant::now();
        let mut hist = eff.to_vec();
        hist.push(tok);
        for step in 1..gen_tokens {
            let out = gpu.forward_batch_decode_slots(&[sl], &[tok]).unwrap();
            tok = out[0];
            assert_eq!(tok, ref_ids[step], "gen token[{step}] mismatch");
            assert_eq!(
                sha_logits(gpu),
                ref_shas[step],
                "gen pos[{step}] logits 0-ULP mismatch"
            );
            hist.push(tok);
        }
        let dec_s = td0.elapsed().as_secs_f64();
        let dec_tps = (gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9);
        pv = pv.max(peak_vram_mib(gpu));
        mgr.release_completed(gpu, sl, hist);
        (reused, rows, ttft_ms, dec_tps, pv)
    };

    // Helper: construct initial state for #1113 1-slot scenario:
    //   1) P (65,536 pure prefill) held on slot 0
    //   2) Acquire D_pref (65,535) -> evicts P into RAM (1 entry, ~1.45 GiB), then 1 actual
    //      decode step so slot 0 holds 65,536 tokens with slot_has_decode_tokens == true,
    //      then release_completed.
    let setup_p_parked_d_idle =
        |gpu: &mut Qwen4GpuEngine, budget: usize, arm_b: bool| -> (Q4SlotCacheManager, usize) {
            let mut mgr =
                Q4SlotCacheManager::new(1, budget, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.enable_auto_park_filter_1067 = true;
            mgr.enable_ram_pre_take_filter_1098 = true;
            mgr.enable_auto_park_decoded_filter_1113 = arm_b;
            gpu.reset_slot(0).unwrap();
            // Load P (pure prefill, 65,536) and release_completed
            let (sp, _, _) = mgr
                .acquire_and_prepare_respelled(gpu, &p_base, None)
                .unwrap();
            let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
            assert!(!gpu.slot_has_decode_tokens(sp));
            mgr.release_completed(gpu, sp, p_base.clone());
            // Load D_pref (65,535) -> evicts P into RAM; then 1 actual decode step -> 65,536
            let (sd, _, _) = mgr
                .acquire_and_prepare_respelled(gpu, &d_pref, None)
                .unwrap();
            assert_eq!(mgr.park_pool.len(), 1, "P must be parked in RAM");
            let p_res_bytes = mgr.park_pool.used_bytes();
            let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
            assert_eq!(t0, d_tok0);
            let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
            assert!(gpu.slot_has_decode_tokens(sd));
            assert_eq!(gpu.slot_pos(sd), k_len);
            mgr.release_completed(gpu, sd, d_full_65536.clone());
            (mgr, p_res_bytes)
        };

    let median = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let m = s.len() / 2;
        if s.len() % 2 == 1 {
            s[m]
        } else {
            0.5 * (s[m - 1] + s[m])
        }
    };

    // Warmup once
    {
        let (mut mw, p_bytes) = setup_p_parked_d_idle(&mut gpu, gib2, true);
        assert!(
            p_bytes <= gib2 && p_bytes * 2 > gib2,
            "P resident_bytes={p_bytes} must satisfy single-fit & pair-overflow for 2 GiB"
        );
        let _ = run_req_verify(&mut gpu, &mut mw, &x_512, &ref_x_ids, &ref_x_shas);
        let _ = run_req_verify(
            &mut gpu,
            &mut mw,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        eprintln!(
            "[#1113 WARMUP] P resident_bytes = {p_bytes} B ({:.2} MiB)",
            p_bytes as f64 / 1048576.0
        );
    }

    // 1. Primary N=12 ABBA (2 GiB RAM, no disk)
    let mut a_x = Vec::with_capacity(rounds);
    let mut b_x = Vec::with_capacity(rounds);
    let mut a_p = Vec::with_capacity(rounds);
    let mut b_p = Vec::with_capacity(rounds);
    let mut a_tot = Vec::with_capacity(rounds);
    let mut b_tot = Vec::with_capacity(rounds);
    let mut a_dec = Vec::with_capacity(rounds);
    let mut b_dec = Vec::with_capacity(rounds);
    let mut a_pv = 0.0f64;
    let mut b_pv = 0.0f64;
    let mut wins_tot = 0usize;

    for r in 0..rounds {
        let order = if r % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        let mut r_a = 0.0f64;
        let mut r_b = 0.0f64;
        for &arm_b in &order {
            let (mut mgr, _pb) = setup_p_parked_d_idle(&mut gpu, gib2, arm_b);
            let ev_before = mgr.park_pool.evictions;
            let d2h_ev_before = mgr.slots.auto_parked_evictions;
            let (rx, rows_x, tx, dx, pvx) =
                run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
            assert_eq!(rx, 0);
            assert_eq!(rows_x, 512);
            let ev_after_x = mgr.park_pool.evictions - ev_before;
            let d2h_ev_after_x = mgr.slots.auto_parked_evictions - d2h_ev_before;
            if arm_b {
                assert_eq!(ev_after_x, 0, "Arm B must NOT evict P when X arrives");
                assert_eq!(
                    d2h_ev_after_x, 0,
                    "Arm B must perform 0 B D2H for decoded D"
                );
                assert_eq!(mgr.park_skipped_decoded_1113, 1);
            } else {
                assert_eq!(ev_after_x, 1, "Arm A evicts P when decoded D is parked");
                assert_eq!(d2h_ev_after_x, 1);
            }
            let (rp, rows_p, tp, dp, pvp) = run_req_verify(
                &mut gpu,
                &mut mgr,
                &p_plus_128,
                &ref_p128_ids,
                &ref_p128_shas,
            );
            if arm_b {
                assert_eq!(rp, k_len, "Arm B must restore P (65,536)!");
                assert_eq!(rows_p, 128);
                b_x.push(tx);
                b_p.push(tp);
                b_tot.push(tx + tp);
                b_dec.push(0.5 * (dx + dp));
                b_pv = b_pv.max(pvx.max(pvp));
                r_b = tx + tp;
            } else {
                assert_eq!(rp, 0, "Arm A loses P after LRU eviction");
                assert_eq!(rows_p, k_len + 128);
                a_x.push(tx);
                a_p.push(tp);
                a_tot.push(tx + tp);
                a_dec.push(0.5 * (dx + dp));
                a_pv = a_pv.max(pvx.max(pvp));
                r_a = tx + tp;
            }
        }
        if r_b < r_a {
            wins_tot += 1;
        }
    }
    let med_ax = median(&a_x);
    let med_bx = median(&b_x);
    let med_ap = median(&a_p);
    let med_bp = median(&b_p);
    let med_at = median(&a_tot);
    let med_bt = median(&b_tot);
    let med_ad = median(&a_dec);
    let med_bd = median(&b_dec);
    let tot_delta = (med_bt - med_at) / med_at * 100.0;
    let x_delta = (med_bx - med_ax) / med_ax * 100.0;
    let dec_delta = (med_bd - med_ad) / med_ad * 100.0;
    eprintln!(
            "[#1113 PRIMARY 2GiB N={rounds}] X_TTFT: A={med_ax:.2}ms B={med_bx:.2}ms ({x_delta:+.2}%) | P_revisit_TTFT: A={med_ap:.2}ms B={med_bp:.2}ms | TOTAL(X+P): A={med_at:.2}ms B={med_bt:.2}ms ({tot_delta:+.2}%, {wins_tot}/{rounds} wins) | dec: A={med_ad:.1} B={med_bd:.1} ({dec_delta:+.2}%) | peak_VRAM: A={a_pv:.1} B={b_pv:.1} MiB | RSS={:.1} MiB",
            rss_mib()
        );
    assert!(
        tot_delta <= -15.0,
        "expected >=15% total TTFT drop, got {tot_delta:.2}%"
    );
    let min_wins = (rounds * 10).div_ceil(12);
    assert!(
        wins_tot >= min_wins,
        "expected >={min_wins}/{rounds} wins, got {wins_tot}/{rounds}"
    );
    assert!(x_delta <= 2.0, "X TTFT regression {x_delta:+.2}% > 2%");
    assert!(dec_delta >= -2.0, "decode regression {dec_delta:+.2}%");
    assert!(
        b_pv - a_pv <= 16.0,
        "VRAM delta {:.1} > 16 MiB",
        b_pv - a_pv
    );

    // 2. Controls & Boundaries (all 0-ULP)
    // 2a. D+128 revisit: 0 restores in BOTH Arm A and Arm B
    for &arm_b in &[false, true] {
        let (mut mgr, _) = setup_p_parked_d_idle(&mut gpu, gib2, arm_b);
        let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
        let (rd, rows_d, _, _, _) = run_req_verify(
            &mut gpu,
            &mut mgr,
            &d_plus_128,
            &ref_d128_ids,
            &ref_d128_shas,
        );
        assert_eq!(rd, 0, "D+128 must NEVER restore (arm_b={arm_b})");
        assert_eq!(rows_d, k_len + 128);
    }

    // 2b. 4 GiB ample RAM budget: both arms restore P, Arm B saves D's D2H (used_bytes 1x vs 2x)
    {
        let (mut ma, pb) = setup_p_parked_d_idle(&mut gpu, gib4, false);
        let (_, _, txa, _, _) = run_req_verify(&mut gpu, &mut ma, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(ma.park_pool.len(), 2);
        let (rpa, _, tpa, _, _) = run_req_verify(
            &mut gpu,
            &mut ma,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rpa, k_len);

        let (mut mb, _) = setup_p_parked_d_idle(&mut gpu, gib4, true);
        let (_, _, txb, _, _) = run_req_verify(&mut gpu, &mut mb, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(mb.park_pool.len(), 1);
        assert_eq!(mb.park_pool.used_bytes(), pb);
        assert_eq!(mb.park_skipped_decoded_1113, 1);
        let (rpb, _, tpb, _, _) = run_req_verify(
            &mut gpu,
            &mut mb,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rpb, k_len);
        eprintln!("[#1113 CTRL 4GiB] X: A={txa:.2}ms B={txb:.2}ms | P_revisit: A={tpa:.2}ms B={tpb:.2}ms | entries: A=2 B=1");
    }

    // 2c. Pure prefill D (65,536 pure prefill, 0 decode): zero hit loss!
    {
        let mut mgr = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        gpu.reset_slot(0).unwrap();
        let (s, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(s, &p_base, false).unwrap();
        mgr.release_completed(&gpu, s, p_base.clone());
        let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(mgr.park_pool.len(), 1);
        assert_eq!(mgr.park_skipped_decoded_1113, 0);
        let (rp, rows_p, _, _, _) = run_req_verify(
            &mut gpu,
            &mut mgr,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rp, k_len);
        assert_eq!(rows_p, 128);
    }

    // 2d. Unaligned 65,537 pure prefill: skipped by #1067 (not #1113)
    {
        let p_unaligned = make_ext(&p_base, 160_000, 1);
        let mut mgr = Q4SlotCacheManager::new(1, gib4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        gpu.reset_slot(0).unwrap();
        let (s, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_unaligned, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(s, &p_unaligned, false).unwrap();
        mgr.release_completed(&gpu, s, p_unaligned);
        let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(mgr.park_skipped_unaligned_1067, 1);
        assert_eq!(mgr.park_skipped_decoded_1113, 0);
        assert_eq!(mgr.park_pool.len(), 0);
    }

    // 2e. Cancelled pure prefill (65,536): still parked & restored 0-ULP!
    {
        let mut mgr = Q4SlotCacheManager::new(1, gib2, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        gpu.reset_slot(0).unwrap();
        let (sc, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
            .unwrap();
        let _ = gpu
            .prefill_slot_chunk(sc, &p_plus_128[..k_len], false)
            .unwrap();
        assert_eq!(
            mgr.slots
                .release_cancelled_prefix_checkpoint(sc, &p_plus_128, 1, k_len),
            k_len
        );
        let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(mgr.park_pool.len(), 1);
        assert_eq!(mgr.park_skipped_decoded_1113, 0);
        let (rc, rows_c, _, _, _) = run_req_verify(
            &mut gpu,
            &mut mgr,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rc, k_len);
        assert_eq!(rows_c, 128);
    }

    // 2f. Extra slot (slot 1): decoded D on slot 1 must ALSO be skipped!
    {
        let mut mgr = Q4SlotCacheManager::new(2, gib2, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        gpu.reset_slot(0).unwrap();
        gpu.reset_slot(1).unwrap();
        // Slot 0: pure P
        let (s0, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
            .unwrap();
        assert_eq!(s0, 0);
        let _ = gpu.prefill_slot_chunk(s0, &p_base, false).unwrap();
        mgr.release_completed(&gpu, s0, p_base.clone());
        // Slot 1: decoded D
        let (s1, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
            .unwrap();
        assert_eq!(s1, 1);
        let t0 = gpu.prefill_slot_chunk(s1, &d_pref, true).unwrap();
        let _ = gpu.forward_batch_decode_slots(&[s1], &[t0]).unwrap();
        assert!(gpu.slot_has_decode_tokens(s1));
        mgr.release_completed(&gpu, s1, d_full_65536.clone());
        // Evict slot 0 (P -> RAM) with X and keep slot 0 Active so Y MUST evict extra slot 1
        // (decoded D, 65,536) -> skipped before D2H while P remains intact in RAM!
        let (sx, rx, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &x_512, None)
            .unwrap();
        assert_eq!(sx, 0);
        assert_eq!(rx, 0);
        assert_eq!(mgr.park_pool.len(), 1);
        let tx0 = gpu.prefill_slot_chunk(sx, &x_512, true).unwrap();
        assert_eq!(tx0, ref_x_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_x_shas[0]);
        // Now slot 0 is Active, so Y is forced to evict extra slot 1 (decoded D).
        let (sy, ry, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &y_512, None)
            .unwrap();
        assert_eq!(sy, 1, "Y must evict extra slot 1 while slot 0 is active");
        assert_eq!(ry, 0);
        assert_eq!(
            mgr.park_skipped_decoded_1113, 1,
            "extra slot 1 decoded D must be skipped"
        );
        assert_eq!(mgr.park_pool.len(), 1, "P must remain parked");
        let ty0 = gpu.prefill_slot_chunk(sy, &y_512, true).unwrap();
        assert_eq!(ty0, ref_y_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_y_shas[0]);
        mgr.release_completed(&gpu, sx, x_512.clone());
        mgr.release_completed(&gpu, sy, y_512.clone());
        let (rp, rows_p, _, _, _) = run_req_verify(
            &mut gpu,
            &mut mgr,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rp, k_len);
        assert_eq!(rows_p, 128);
    }

    // 3. Separate NVMe test (256 MiB RAM + 2 GiB & 16 GiB ext4 NVMe)
    for &(disk_budget, label) in &[(gib2, "2GiB"), (gib16, "16GiB")] {
        let d_dir = std::path::PathBuf::from(&nvme_root).join(format!("auto_{label}"));
        let _ = std::fs::remove_dir_all(&d_dir);
        std::fs::create_dir_all(&d_dir).unwrap();
        let mut mgr = Q4SlotCacheManager::new(1, mib256, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&d_dir, disk_budget, false)
            .unwrap();
        gpu.reset_slot(0).unwrap();
        // Park P onto NVMe
        let (sp, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
        mgr.release_completed(&gpu, sp, p_base.clone());
        // Load decoded D -> parks P onto NVMe, then D decodes 1 token
        let (sd, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
            .unwrap();
        assert_eq!(mgr.disk_park_evictions, 1, "P must be streamed to NVMe");
        let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
        let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
        mgr.release_completed(&gpu, sd, d_full_65536.clone());
        // X arrives -> decoded D MUST NOT be written to NVMe (disk_park_evictions stays 1!)
        let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(
            mgr.disk_park_evictions, 1,
            "NVMe {label}: decoded D must NOT stream to disk"
        );
        assert_eq!(mgr.park_skipped_decoded_1113, 1);
        // P+128 restores 65,536 from NVMe 0-ULP!
        let (rp, rows_p, tp_nvme, _, _) = run_req_verify(
            &mut gpu,
            &mut mgr,
            &p_plus_128,
            &ref_p128_ids,
            &ref_p128_shas,
        );
        assert_eq!(rp, k_len, "NVMe {label}: P must restore 65,536 from NVMe");
        assert_eq!(rows_p, 128);
        assert_eq!(mgr.disk_park_restores, 1);
        eprintln!("[#1113 NVMe {label}] PASS: decoded D skipped (0 B disk write), P+128 restored 65,536 in {tp_nvme:.2}ms 0-ULP!");
        let _ = std::fs::remove_dir_all(&d_dir);
    }

    // 3b. Explicit StreamDisk mode still writes decoded D, and normal NVMe restore rejects it!
    {
        let d_dir = std::path::PathBuf::from(&nvme_root).join("explicit_stream");
        let _ = std::fs::remove_dir_all(&d_dir);
        std::fs::create_dir_all(&d_dir).unwrap();
        let mut mgr = Q4SlotCacheManager::new(1, mib256, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Stream;
        mgr.attach_streaming_disk_park(&d_dir, gib16, false)
            .unwrap();
        gpu.reset_slot(0).unwrap();
        let (sd, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
            .unwrap();
        let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
        let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
        mgr.release_completed(&gpu, sd, d_full_65536.clone());
        let _ = run_req_verify(&mut gpu, &mut mgr, &x_512, &ref_x_ids, &ref_x_shas);
        assert_eq!(
            mgr.disk_park_evictions, 1,
            "explicit StreamDisk must remain unchanged"
        );
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&d_plus_128, max_b as u64, None, |_| false),
            0
        );
        let (rd, rows_d, _, _, _) = run_req_verify(
            &mut gpu,
            &mut mgr,
            &d_plus_128,
            &ref_d128_ids,
            &ref_d128_shas,
        );
        assert_eq!(rd, 0, "normal NVMe restore must reject decoded D on disk");
        assert_eq!(rows_d, k_len + 128);
        assert_eq!(mgr.disk_park_restores, 0);
        let _ = std::fs::remove_dir_all(&d_dir);
    }

    eprintln!("[#1113 ALL CONTROLS & NVMe] PASSED 100% 0-ULP!");
}
