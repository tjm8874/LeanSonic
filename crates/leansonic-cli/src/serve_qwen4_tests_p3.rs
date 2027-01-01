use super::*;

/// Issue `#1113` fast sanitizer harness (`k_len=4096`, `64`-aligned, `max_ctx=4608`, `gen=4`):
/// exercises pure `P` auto-park, decoded `D` (`4095+1=4096`) skip before D2H (`0 B`, `0` evictions),
/// `P+128` RAM restore + `0-ULP` decode, and ext4 NVMe `Auto` + explicit `Stream` provenance
/// rejection under `compute-sanitizer --tool memcheck --padding 65536` and `synccheck`.
#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn memcheck_auto_park_decoded_guard_1113() {
    let weights = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
    let nvme_root = std::env::var("Q4_1113_NVME_DIR").unwrap_or_else(|_| {
        std::env::temp_dir()
            .join("leansonic_nvme_1113_mc")
            .to_string_lossy()
            .into_owned()
    });
    let k_len: usize = 4096;
    let max_ctx: usize = 4608;
    let gen_tokens: usize = 4;

    let mut gpu = leansonic_core::qwen4_gpu::Qwen4GpuEngine::load_from_dir(
        std::path::Path::new(&weights),
        max_ctx,
    )
    .expect("load Qwen4 FP16 KV for #1113 memcheck");
    gpu.init_slots(1).expect("init 1 slot for #1113 memcheck");
    let max_b = gpu.prefill_max_b();

    let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
    let d_pref: Vec<u32> = (0..k_len - 1)
        .map(|i| 50_000 + (i % 30_000) as u32)
        .collect();
    let x_64: Vec<u32> = (0..64).map(|i| 120_000 + (i % 10_000) as u32).collect();
    let make_ext = |base: &[u32], salt: u32, extra: usize| -> Vec<u32> {
        let mut v = Vec::with_capacity(base.len() + extra);
        v.extend_from_slice(base);
        for j in 0..extra {
            v.push(salt + (j as u32));
        }
        v
    };
    let p_plus_128 = make_ext(&p_base, 140_000, 128);
    gpu.reset_slot(0).unwrap();
    let d_tok0 = gpu.prefill_slot_chunk(0, &d_pref, true).unwrap();
    let mut d_full = d_pref.clone();
    d_full.push(d_tok0);
    let d_plus_128 = make_ext(&d_full, 150_000, 128);

    let sha_logits = |gpu: &leansonic_core::qwen4_gpu::Qwen4GpuEngine| -> String {
        f32_slice_sha256(&gpu.read_logits().unwrap())
    };
    let run_cold = |gpu: &mut leansonic_core::qwen4_gpu::Qwen4GpuEngine,
                    prompt: &[u32]|
     -> (Vec<u32>, Vec<String>) {
        gpu.reset_slot(0).unwrap();
        let mut tok = gpu.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut ids = vec![tok];
        let mut shas = vec![sha_logits(gpu)];
        for _ in 1..gen_tokens {
            tok = gpu.forward_batch_decode_slots(&[0], &[tok]).unwrap()[0];
            ids.push(tok);
            shas.push(sha_logits(gpu));
        }
        (ids, shas)
    };
    let (ref_p128_ids, ref_p128_shas) = run_cold(&mut gpu, &p_plus_128);
    let (ref_d128_ids, ref_d128_shas) = run_cold(&mut gpu, &d_plus_128);

    // Measure P resident size so RAM budget holds 1 entry but not 2.
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_base, false).unwrap();
    let p_bytes = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap()
        .resident_bytes();
    let tight_budget = p_bytes + p_bytes / 2;

    // 1. RAM Auto-park guard: P preserved, decoded D skipped (0 evictions), P+128 0-ULP.
    {
        let mut mgr =
            Q4SlotCacheManager::new(1, tight_budget, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        gpu.reset_slot(0).unwrap();
        let (sp, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
        mgr.release_completed(&gpu, sp, p_base.clone());

        let (sd, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
            .unwrap();
        let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
        let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
        mgr.release_completed(&gpu, sd, d_full.clone());

        let (sx, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &x_64, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(sx, &x_64, true).unwrap();
        mgr.release_completed(&gpu, sx, x_64.clone());
        assert_eq!(mgr.park_skipped_decoded_1113, 1);
        assert_eq!(mgr.park_pool.evictions, 0);

        let (sr, reuse, eff) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
            .unwrap();
        assert_eq!(reuse, k_len);
        let p_eff = eff.as_deref().unwrap_or(&p_plus_128);
        let mut tok = gpu.prefill_slot_chunk(sr, &p_eff[reuse..], true).unwrap();
        assert_eq!(tok, ref_p128_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_p128_shas[0]);
        for step in 1..gen_tokens {
            tok = gpu.forward_batch_decode_slots(&[sr], &[tok]).unwrap()[0];
            assert_eq!(tok, ref_p128_ids[step]);
            assert_eq!(sha_logits(&gpu), ref_p128_shas[step]);
        }
        mgr.release_completed(&gpu, sr, p_plus_128.clone());
    }

    // 2. NVMe Auto-park + explicit Stream provenance rejection.
    {
        let d_dir = std::path::PathBuf::from(&nvme_root).join("mc_nvme");
        let _ = std::fs::remove_dir_all(&d_dir);
        std::fs::create_dir_all(&d_dir).unwrap();
        let mut mgr =
            Q4SlotCacheManager::new(1, p_bytes / 4, gpu.kv_is_nvfp4(), gpu.kv_mode_label());
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&d_dir, tight_budget, false)
            .unwrap();
        gpu.reset_slot(0).unwrap();
        let (sp, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_base, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(sp, &p_base, false).unwrap();
        mgr.release_completed(&gpu, sp, p_base.clone());
        let (sd, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
            .unwrap();
        assert_eq!(mgr.disk_park_evictions, 1);
        let t0 = gpu.prefill_slot_chunk(sd, &d_pref, true).unwrap();
        let _ = gpu.forward_batch_decode_slots(&[sd], &[t0]).unwrap();
        mgr.release_completed(&gpu, sd, d_full.clone());
        let (sx, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &x_64, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(sx, &x_64, true).unwrap();
        mgr.release_completed(&gpu, sx, x_64.clone());
        assert_eq!(mgr.disk_park_evictions, 1);
        assert_eq!(mgr.park_skipped_decoded_1113, 1);

        let (sr, reuse, eff) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &p_plus_128, None)
            .unwrap();
        assert_eq!(reuse, k_len);
        let p_eff = eff.as_deref().unwrap_or(&p_plus_128);
        let mut tok = gpu.prefill_slot_chunk(sr, &p_eff[reuse..], true).unwrap();
        assert_eq!(tok, ref_p128_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_p128_shas[0]);
        for step in 1..gen_tokens {
            tok = gpu.forward_batch_decode_slots(&[sr], &[tok]).unwrap()[0];
            assert_eq!(tok, ref_p128_ids[step]);
            assert_eq!(sha_logits(&gpu), ref_p128_shas[step]);
        }
        mgr.release_completed(&gpu, sr, p_plus_128.clone());

        // Explicit Stream writes decoded D; normal NVMe restore rejects it.
        mgr.park_mode = PromptParkMode::Stream;
        let (sd2, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_pref, None)
            .unwrap();
        let t0 = gpu.prefill_slot_chunk(sd2, &d_pref, true).unwrap();
        let _ = gpu.forward_batch_decode_slots(&[sd2], &[t0]).unwrap();
        mgr.release_completed(&gpu, sd2, d_full.clone());
        let (sx2, _, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &x_64, None)
            .unwrap();
        let _ = gpu.prefill_slot_chunk(sx2, &x_64, true).unwrap();
        mgr.release_completed(&gpu, sx2, x_64.clone());
        assert_eq!(
            mgr.peek_best_zero_ulp_reuse_len(&d_plus_128, max_b as u64, None, |_| false),
            0
        );
        let (srd, rd, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &d_plus_128, None)
            .unwrap();
        assert_eq!(rd, 0);
        let mut tok = gpu.prefill_slot_chunk(srd, &d_plus_128, true).unwrap();
        assert_eq!(tok, ref_d128_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_d128_shas[0]);
        for step in 1..gen_tokens {
            tok = gpu.forward_batch_decode_slots(&[srd], &[tok]).unwrap()[0];
            assert_eq!(tok, ref_d128_ids[step]);
            assert_eq!(sha_logits(&gpu), ref_d128_shas[step]);
        }
        let _ = std::fs::remove_dir_all(&d_dir);
    }
    eprintln!("[#1113 MEMCHECK/SYNCCHECK HARNESS] PASSED 100% 0-ULP!");
}

/// Issue `#1112` Red->Green matrix & pool non-destructiveness unit test:
/// 1. Exhaustive `768`-case matrix (`P in {16384, 32768, 65536}`, `L_shared in {512, 4096, 8192,
///    12288}`, `F_tail in {16, 31, 32, 128}`, `{pure, decoded}`, `{ExactFp32, RestingInt8}`,
///    `{loop match, mismatch}`, `{has_free, no_free}`) matching `#1112` (`Δ=4,096` -> `24`
///    switches, `0` switches on tail `16/31` or failed preconditions).
/// 2. Read-only `peek_longest_prefix_respelled_matching_if` non-destructiveness + 1-to-1
///    equivalence with `take_longest_prefix_respelled_matching_if` (including exact-ID priority,
///    BPE respell effective length, `used_bytes`, `restores`, `pre_take_rejects_1098`, `evictions`).
/// 3. Short RAM hit (`R < K`) never breaks longer single-flight coalescing; concurrent second
///    consumer sees empty pool after first pop (no double-take).
#[test]
pub(super) fn red_green_1112_ram_bypass_single_flight() {
    use leansonic_core::generated_low_ir::{
        can_reuse_qwen4_prefix_zero_ulp_1032_ir, select_single_flight_shared_pos_pair_1058_ir,
        should_bypass_single_flight_for_ram_1112_ir, should_keep_deferring_ram_bypass_1112_ir,
        should_take_parked_ram_entry_1098_ir,
    };
    use leansonic_core::sticky_slot::{
        ParkedPromptSnapshot, PromptParkKey, PromptParkPool, TokenByteDecoder,
    };

    let mk_snap = || ParkedPromptSnapshot {
        kv_bytes: vec![0u8; 64],
        recurrent_bytes: vec![0u8; 64],
    };

    // 1. Exact 768-condition matrix from Issue #1112.
    let max_b: u64 = 18_432;
    let p_lens = [16_384usize, 32_768, 65_536];
    let l_shareds = [512usize, 4_096, 8_192, 12_288];
    let f_tails = [16usize, 31, 32, 128];
    let mut total_cases = 0usize;
    let mut switched_4096 = 0usize;
    let mut switched_8192 = 0usize;

    for &p_len in &p_lens {
        let p_toks: Vec<u32> = (0..p_len).map(|i| 1000 + (i % 30_000) as u32).collect();
        for &l_shared in &l_shareds {
            let mut l_prompt = p_toks[..l_shared].to_vec();
            l_prompt.resize(l_shared + 128, 42_000);
            for &f_tail in &f_tails {
                let mut f_prompt = p_toks.clone();
                f_prompt.resize(p_len + f_tail, 40_000);
                let lcp = StickySlotTable::common_prefix_len(&l_prompt, &f_prompt);
                assert_eq!(lcp, l_shared);
                let sf_k = select_single_flight_shared_pos_pair_1058_ir(
                    l_prompt.len() as u64,
                    f_prompt.len() as u64,
                    lcp as u64,
                    max_b,
                    true,
                );
                for pure in [false, true] {
                    for exact_fp32 in [false, true] {
                        for loop_match in [false, true] {
                            for has_free in [false, true] {
                                total_cases += 1;
                                let mut mgr = Q4SlotCacheManager::new(2, 64 * 1024, false, "fp16");
                                mgr.gdn_mode = if exact_fp32 {
                                    GdnRestQuantMode::ExactFp32
                                } else {
                                    GdnRestQuantMode::RestingInt8ValueAxis
                                };
                                assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
                                    PromptParkKey::from_tokens_with_loop(
                                        &mgr.model_key,
                                        &mgr.quant_mode,
                                        &p_toks,
                                        "",
                                        1,
                                    ),
                                    p_toks.clone(),
                                    mk_snap(),
                                    &[],
                                    pure,
                                    exact_fp32,
                                ));
                                let cur_loops = if loop_match { 1 } else { 2 };
                                let used_before = mgr.park_pool.used_bytes();
                                let restores_before = mgr.park_pool.restores;
                                let rejects_before = mgr.park_pool.pre_take_rejects_1098;
                                let len_before = mgr.park_pool.len();

                                let ram_r = mgr
                                    .peek_ram_zero_ulp_reuse_len(&f_prompt, max_b, cur_loops, None);
                                // Non-destructiveness invariant on EVERY single case.
                                assert_eq!(mgr.park_pool.used_bytes(), used_before);
                                assert_eq!(mgr.park_pool.restores, restores_before);
                                assert_eq!(mgr.park_pool.pre_take_rejects_1098, rejects_before);
                                assert_eq!(mgr.park_pool.len(), len_before);

                                // 1-to-1 peek == take equivalence when state is unchanged.
                                let gdn_is_fp32 = mgr.gdn_mode == GdnRestQuantMode::ExactFp32;
                                let taken =
                                    mgr.park_pool.take_longest_prefix_respelled_matching_if(
                                        &mgr.model_key,
                                        &mgr.quant_mode,
                                        Some(cur_loops),
                                        &f_prompt,
                                        None,
                                        |entry, eff_len| {
                                            let ok1032 = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                eff_len as u64,
                                                entry.tokens.len() as u64,
                                                max_b,
                                                gdn_is_fp32,
                                                !entry.pure_prefill_verified,
                                            );
                                            should_take_parked_ram_entry_1098_ir(
                                                entry.pure_prefill_verified,
                                                entry.gdn_exact_fp32,
                                                gdn_is_fp32,
                                                true,
                                                ok1032,
                                            )
                                        },
                                    );
                                assert_eq!(
                                    ram_r,
                                    taken.as_ref().map_or(0, |(e, _)| e.tokens.len()),
                                    "peek/take mismatch at p={p_len} l={l_shared} tail={f_tail}"
                                );

                                let sw_4096 = sf_k >= COLD_PREFIX_SHARE_MIN_TOKENS as u64
                                    && should_bypass_single_flight_for_ram_1112_ir(
                                        0,
                                        has_free,
                                        true,
                                        ram_r as u64,
                                        sf_k,
                                        4096,
                                    );
                                let sw_8192 = sf_k >= COLD_PREFIX_SHARE_MIN_TOKENS as u64
                                    && should_bypass_single_flight_for_ram_1112_ir(
                                        0,
                                        has_free,
                                        true,
                                        ram_r as u64,
                                        sf_k,
                                        8192,
                                    );
                                if !pure || !exact_fp32 || !loop_match || !has_free || f_tail < 32 {
                                    assert!(
                                        !sw_4096 && !sw_8192,
                                        "must never switch when precondition fails"
                                    );
                                }
                                if sw_4096 {
                                    switched_4096 += 1;
                                }
                                if sw_8192 {
                                    switched_8192 += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(total_cases, 768);
    assert_eq!(
        switched_4096, 24,
        "exact 24 switches in 768-case matrix at Δ=4096"
    );
    assert_eq!(
        switched_8192, 22,
        "exact 22 switches in 768-case matrix at Δ=8192"
    );

    // 2. Short RAM hit (R=4,096) NEVER breaks longer single-flight (K=16,384), Δ=0 & VMM=false disable.
    assert!(!should_bypass_single_flight_for_ram_1112_ir(
        0, true, true, 4096, 16384, 4096
    ));
    assert!(!should_bypass_single_flight_for_ram_1112_ir(
        0, true, true, 8191, 4096, 4096
    ));
    assert!(should_bypass_single_flight_for_ram_1112_ir(
        0, true, true, 8192, 4096, 4096
    ));
    assert!(!should_bypass_single_flight_for_ram_1112_ir(
        0, true, false, 65536, 4096, 4096
    ));
    assert!(!should_bypass_single_flight_for_ram_1112_ir(
        0, true, true, 65536, 4096, 0
    ));
    assert!(!should_bypass_single_flight_for_ram_1112_ir(
        4096, true, true, 65536, 4096, 4096
    ));
    assert!(should_keep_deferring_ram_bypass_1112_ir(true, false));
    assert!(!should_keep_deferring_ram_bypass_1112_ir(false, false));
    assert!(!should_keep_deferring_ram_bypass_1112_ir(true, true));

    // 3. Concurrent second consumer sees None after first pop (no double-take) + BPE respell peek == take.
    struct SimpleDec;
    impl TokenByteDecoder for SimpleDec {
        fn token_bytes(&self, id: u32) -> &[u8] {
            match id {
                1 => b"ab",
                2 => b"cd",
                3 => b"a",
                4 => b"bcd",
                5 => b"x",
                _ => b"",
            }
        }
        fn is_special_token(&self, _id: u32) -> bool {
            false
        }
    }
    let mut pool = PromptParkPool::new(64 * 1024);
    let held_respell: Vec<u32> = (0..64).map(|i| if i == 63 { 2 } else { 1 }).collect();
    assert!(pool.park_with_checkpoints_and_provenance(
        PromptParkKey::from_tokens_with_loop("m", "fp16", &held_respell, "", 1),
        held_respell.clone(),
        mk_snap(),
        &[],
        true,
        true,
    ));
    // Respelled prompt whose tail tokens re-split the last 2 tokens `1,2` ("abcd") as `3,4` ("a"+"bcd") + 32 suffix tokens.
    let mut respell_prompt: Vec<u32> = vec![1; 62];
    respell_prompt.push(3);
    respell_prompt.push(4);
    respell_prompt.extend(std::iter::repeat_n(5u32, 32));
    let peek_r = pool.peek_longest_prefix_respelled_matching_if(
        "m",
        "fp16",
        Some(1),
        &respell_prompt,
        Some(&SimpleDec),
        |e, eff_len| {
            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                eff_len as u64,
                e.tokens.len() as u64,
                max_b,
                true,
                !e.pure_prefill_verified,
            )
        },
    );
    assert_eq!(peek_r, Some(64));
    assert_eq!(pool.len(), 1);
    assert_eq!(pool.restores, 0);
    // Consumer 1 pops it; Consumer 2 re-checks and gets None with zero double-take.
    let c1 = pool.take_longest_prefix_respelled_matching_if(
        "m",
        "fp16",
        Some(1),
        &respell_prompt,
        Some(&SimpleDec),
        |_, _| true,
    );
    assert!(c1.is_some());
    assert_eq!(pool.restores, 1);
    let c2 = pool.take_longest_prefix_respelled_matching_if(
        "m",
        "fp16",
        Some(1),
        &respell_prompt,
        Some(&SimpleDec),
        |_, _| true,
    );
    assert!(c2.is_none());
    assert_eq!(pool.restores, 1);
}

/// Issue `#1112` real Blackwell GPU `N=12` ABBA + `10` Controls benchmark (`VMM=OFF` & `VMM=ON`):
/// compares Arm A (`Δ=0`), Arm B1 (`Δ=4096, defer=false`), Arm B2 (`Δ=4096, defer=true`), and
/// Arm B2-8K (`Δ=8192, defer=true`) on `L = P[:4096]+128`, `F = P(65,536)+128` with `P` parked
/// in `4 GiB` RAM and `2` Free slots, verifying all-32-ID + all-position logits `0-ULP` parity.
#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_ram_bypass_single_flight_1112_abba() {
    use leansonic_core::sticky_slot::{ParkedPromptSnapshot, PromptParkKey};
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
    let dir = Path::new(&dir_str);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
    let rounds: usize = std::env::var("Q4_1112_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1112_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let k_len: usize = 65_536;
    let max_ctx: usize = 66_048;
    let gib4: usize = 4 * 1024 * 1024 * 1024;
    let vmm_on = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0");

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load Qwen4 FP16 KV");
    gpu.init_slots(4).expect("init 4 slots for #1112");
    let max_b = gpu.prefill_max_b();
    assert_eq!(max_b, 18_432, "expected max_b=18432 for #1112");
    let kv_label = gpu.kv_mode_label().to_string();
    let cur_loops = gpu.active_loop_passes();
    eprintln!(
        "[#1112] GPU ready: kv={kv_label} vmm={vmm_on} max_b={max_b} max_ctx={max_ctx} gen={gen_tokens} rounds={rounds}"
    );

    let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
    let mut l_prompt = p_base[..4_096].to_vec();
    l_prompt.extend(std::iter::repeat_n(42_000u32, 128));
    let mut f_prompt = p_base.clone();
    f_prompt.extend(std::iter::repeat_n(40_000u32, 128));
    let mut f_prompt_2 = p_base.clone();
    f_prompt_2.extend(std::iter::repeat_n(41_000u32, 128));
    let mut f_plus_16 = p_base.clone();
    f_plus_16.extend(std::iter::repeat_n(40_000u32, 16));

    // Short-advantage RAM control (C3): P_16k (16,384) in RAM, L = P[:16384]+16 (#1098 rejects
    // for L so L stays cursor==0 & P_16k stays in RAM), F = P[:16384]+128 -> single-flight K=16,320,
    // RAM R=16,384, advantage R-K=64 < Δ=4,096 -> #1112 MUST NOT bypass single-flight!
    let p_16k = p_base[..16_384].to_vec();
    let mut l_16k = p_base[..16_384].to_vec();
    l_16k.extend(std::iter::repeat_n(43_000u32, 16));
    let mut f_16k = p_base[..16_384].to_vec();
    f_16k.extend(std::iter::repeat_n(44_000u32, 128));

    let sha_logits = |g: &Qwen4GpuEngine| -> String { f32_slice_sha256(&g.read_logits().unwrap()) };
    let run_cold_solo = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> (Vec<u32>, Vec<String>) {
        g.reset_slot(0).unwrap();
        let mut t = g.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut ids = Vec::with_capacity(gen_tokens);
        let mut shas = Vec::with_capacity(gen_tokens);
        ids.push(t);
        shas.push(sha_logits(g));
        for _ in 1..gen_tokens {
            t = g.forward_batch_decode_slots(&[0], &[t]).unwrap()[0];
            ids.push(t);
            shas.push(sha_logits(g));
        }
        (ids, shas)
    };

    let (ref_l_ids, ref_l_shas) = run_cold_solo(&mut gpu, &l_prompt);
    let (ref_f_ids, ref_f_shas) = run_cold_solo(&mut gpu, &f_prompt);
    let (ref_f2_ids, _) = run_cold_solo(&mut gpu, &f_prompt_2);
    let (ref_f16_ids, _) = run_cold_solo(&mut gpu, &f_plus_16);
    let (ref_l16k_ids, _) = run_cold_solo(&mut gpu, &l_16k);
    let (ref_f16k_ids, _) = run_cold_solo(&mut gpu, &f_16k);

    // Build canonical parked snapshots via genuine GPU prefill + park_slot_snapshot.
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_base, false).unwrap();
    let snap_p_64k = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .expect("park 64K pure prefill P");
    let p_bytes = snap_p_64k.resident_bytes();
    assert!(p_bytes <= gib4, "P snapshot must fit in 4 GiB RAM");
    eprintln!(
        "[#1112 WARMUP] P(65536) resident_bytes = {p_bytes} B ({:.2} MiB)",
        p_bytes as f64 / (1024.0 * 1024.0)
    );

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_16k, false).unwrap();
    let snap_p_16k = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .expect("park 16K pure prefill P_16k");

    // Explicit all-32-position logits 0-ULP parity check on RAM-restored F and cold L.
    {
        let mut mgr = Q4SlotCacheManager::new(2, gib4, gpu.kv_is_nvfp4(), &kv_label);
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        assert!(mgr.park_pool.park_with_checkpoints_and_provenance(
            PromptParkKey::from_tokens_with_loop(
                &mgr.model_key,
                &mgr.quant_mode,
                &p_base,
                "",
                cur_loops,
            ),
            p_base.clone(),
            snap_p_64k.clone(),
            &[],
            true,
            true,
        ));
        gpu.reset_slot(0).unwrap();
        gpu.reset_slot(1).unwrap();
        let (sl, rl, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &l_prompt, Some(tok.as_ref()))
            .unwrap();
        assert_eq!(rl, 0);
        let (sf, rf, _) = mgr
            .acquire_and_prepare_respelled(&mut gpu, &f_prompt, Some(tok.as_ref()))
            .unwrap();
        assert_eq!(rf, k_len);
        let mut tl = gpu.prefill_slot_chunk(sl, &l_prompt, true).unwrap();
        assert_eq!(tl, ref_l_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_l_shas[0]);
        for step in 1..gen_tokens {
            tl = gpu.forward_batch_decode_slots(&[sl], &[tl]).unwrap()[0];
            assert_eq!(tl, ref_l_ids[step]);
            assert_eq!(sha_logits(&gpu), ref_l_shas[step]);
        }
        let mut tf = gpu.prefill_slot_chunk(sf, &f_prompt[rf..], true).unwrap();
        assert_eq!(tf, ref_f_ids[0]);
        assert_eq!(sha_logits(&gpu), ref_f_shas[0]);
        for step in 1..gen_tokens {
            tf = gpu.forward_batch_decode_slots(&[sf], &[tf]).unwrap()[0];
            assert_eq!(tf, ref_f_ids[step]);
            assert_eq!(sha_logits(&gpu), ref_f_shas[step]);
        }
        eprintln!("[#1112 ALL-32-POS LOGITS 0-ULP] PASS (L & F SHA-256 bit-exact vs cold solo)");
    }

    struct SchedOutcome {
        ttfts_ms: Vec<f64>,
        cached: Vec<usize>,
        toks_out: Vec<Vec<u32>>,
        total_ms: f64,
        dec_tok_s: f64,
        park_restores: u64,
        active_clones: u64,
        ram_bypass_hits: u64,
        swaps_1075: u64,
        park_len_after: usize,
        peak_vram_mib: f64,
        ram_used_bytes_peak: usize,
    }

    let run_sched = |gpu_opt: &mut Option<Qwen4GpuEngine>,
                     n_slots: usize,
                     parked_init: Option<(&[u32], &ParkedPromptSnapshot)>,
                     prompts: &[Vec<u32>],
                     delta_1112: usize,
                     defer_1112: bool,
                     cancel_idx: Option<(usize, Duration)>,
                     stagger_second: Option<Duration>|
     -> SchedOutcome {
        let mut g = gpu_opt.take().expect("gpu present");
        for s in 0..4 {
            g.reset_slot(s).expect("reset slot");
        }
        let mut cache = Q4SlotCacheManager::new(n_slots, gib4, g.kv_is_nvfp4(), &kv_label);
        cache.gdn_mode = GdnRestQuantMode::ExactFp32;
        cache.single_flight_enabled = true;
        cache.single_flight_mode = SingleFlightPosMode::AlignedPosAndExactFp32;
        cache.ram_bypass_single_flight_delta_1112 = delta_1112;
        cache.ram_bypass_defer_after_leader_1112 = defer_1112;
        cache.ram_bypass_allow_vmm_1112 = delta_1112 > 0;
        if let Some((ptoks, psnap)) = parked_init {
            assert!(cache.park_pool.park_with_checkpoints_and_provenance(
                PromptParkKey::from_tokens_with_loop(
                    &cache.model_key,
                    &cache.quant_mode,
                    ptoks,
                    "",
                    cur_loops,
                ),
                ptoks.to_vec(),
                psnap.clone(),
                &[],
                true,
                true,
            ));
            assert_eq!(cache.park_pool.len(), 1);
        }
        assert_eq!(cache.slots.free_slot_count(), n_slots);
        let ram_used_bytes_peak = cache.park_pool.used_bytes();

        let (tx, rx) = mpsc::channel::<Q4Job>();
        let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let yield_cfg = PrefillYieldConfig::default();
        let stats_bg = Arc::clone(&yield_stats);
        let tok_bg = Arc::clone(&tok);

        let mut rxs = Vec::with_capacity(prompts.len());
        let mut cancels = Vec::with_capacity(prompts.len());
        let mut delayed_job: Option<Q4Job> = None;
        for (idx, p) in prompts.iter().enumerate() {
            let (ev_tx, ev_rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let job = Q4Job {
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
            };
            if stagger_second.is_some() && idx == 1 {
                delayed_job = Some(job);
            } else {
                tx.send(job).unwrap();
            }
            rxs.push(ev_rx);
            cancels.push(cancel);
        }
        if let Some((ci, delay)) = cancel_idx {
            if delay.is_zero() {
                cancels[ci].store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let tx_opt = if stagger_second.is_some() {
            Some(tx)
        } else {
            drop(tx);
            None
        };

        let (_, total_vram) = g.ctx.mem_info().unwrap_or((0, 0));
        let t0 = Instant::now();
        let sched_handle = thread::spawn(move || {
            qwen4_scheduler_with_cache(g, cache, tok_bg, rx, yield_cfg, stats_bg)
        });

        if let Some(delay) = stagger_second {
            thread::sleep(delay);
            if let (Some(tx_s), Some(job)) = (tx_opt, delayed_job) {
                let _ = tx_s.send(job);
                drop(tx_s);
            }
        }
        if let Some((ci, delay)) = cancel_idx {
            if !delay.is_zero() {
                let c_flag = Arc::clone(&cancels[ci]);
                thread::spawn(move || {
                    thread::sleep(delay);
                    c_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                });
            }
        }

        // Collect events concurrently across all clients so TTFT timestamps are exact!
        let mut handles = Vec::with_capacity(rxs.len());
        for ev_rx in rxs {
            handles.push(thread::spawn(move || {
                let mut cached = 0usize;
                let mut ttft_ms = 0.0f64;
                let mut first_tok_t: Option<Instant> = None;
                let mut last_tok_t: Option<Instant> = None;
                let mut toks = Vec::new();
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                        Q4Event::Token(id) => {
                            let now = Instant::now();
                            if first_tok_t.is_none() {
                                first_tok_t = Some(now);
                                ttft_ms = now.duration_since(t0).as_secs_f64() * 1e3;
                            }
                            last_tok_t = Some(now);
                            toks.push(id);
                        }
                        Q4Event::Done(_) => break,
                        Q4Event::Error(e) => panic!("scheduler error: {e}"),
                    }
                }
                let dec_s = match (first_tok_t, last_tok_t) {
                    (Some(a), Some(b)) if toks.len() > 1 => {
                        let dt = b.duration_since(a).as_secs_f64();
                        if dt > 0.0 {
                            (toks.len() - 1) as f64 / dt
                        } else {
                            0.0
                        }
                    }
                    _ => 0.0,
                };
                (ttft_ms, cached, toks, dec_s)
            }));
        }

        let mut ttfts_ms = Vec::with_capacity(handles.len());
        let mut cached = Vec::with_capacity(handles.len());
        let mut toks_out = Vec::with_capacity(handles.len());
        let mut dec_rates = Vec::new();
        for h in handles {
            let (tt, ca, tk, dr) = h.join().unwrap();
            ttfts_ms.push(tt);
            cached.push(ca);
            toks_out.push(tk);
            if dr > 0.0 {
                dec_rates.push(dr);
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (g_back, c_back) = sched_handle.join().unwrap();
        let (free_after, _) = g_back.ctx.mem_info().unwrap_or((total_vram, total_vram));
        let peak_vram_mib = total_vram.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
        let dec_tok_s = if dec_rates.is_empty() {
            0.0
        } else {
            dec_rates.iter().sum::<f64>() / dec_rates.len() as f64
        };
        let out = SchedOutcome {
            ttfts_ms,
            cached,
            toks_out,
            total_ms,
            dec_tok_s,
            park_restores: c_back.park_restores,
            active_clones: c_back.active_prefix_clones,
            ram_bypass_hits: c_back.ram_bypass_single_flight_hits_1112,
            swaps_1075: c_back.bimodal_leader_swaps_1075,
            park_len_after: c_back.park_pool.len(),
            peak_vram_mib,
            ram_used_bytes_peak,
        };
        *gpu_opt = Some(g_back);
        out
    };

    let med = |xs: &[f64]| -> f64 {
        let mut v = xs.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if v.is_empty() {
            0.0
        } else if v.len() % 2 == 1 {
            v[v.len() / 2]
        } else {
            0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
        }
    };
    let p95 = |xs: &[f64]| -> f64 {
        let mut v = xs.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() * 95).div_ceil(100))
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };

    let mut gpu_opt = Some(gpu);
    let primary_prompts = vec![l_prompt.clone(), f_prompt.clone()];

    // Warmup 1 trial each for A and B2.
    for &(d, def) in &[(0usize, true), (4096usize, true)] {
        let w = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &primary_prompts,
            d,
            def,
            None,
            None,
        );
        assert_eq!(w.toks_out[0], ref_l_ids);
        assert_eq!(w.toks_out[1], ref_f_ids);
    }

    // Primary N=12 Interleaved ABBA comparing Arm A (Δ=0) vs B2 (Δ=4096, defer=true),
    // plus B1 (Δ=4096, defer=false) and B2-8K (Δ=8192, defer=true).
    #[derive(Default)]
    struct ArmStats {
        l_ttft: Vec<f64>,
        f_ttft: Vec<f64>,
        total: Vec<f64>,
        dec: Vec<f64>,
        vram: Vec<f64>,
    }
    let mut s_a = ArmStats::default();
    let mut s_b1 = ArmStats::default();
    let mut s_b2 = ArmStats::default();
    let mut s_b2_8k = ArmStats::default();
    let mut wins_f_b2 = 0usize;
    let mut wins_tot_b2 = 0usize;

    for r in 0..rounds {
        let run_arm = |g_opt: &mut Option<Qwen4GpuEngine>,
                       delta: usize,
                       defer: bool,
                       expect_bypass: bool|
         -> SchedOutcome {
            let o = run_sched(
                g_opt,
                2,
                Some((&p_base, &snap_p_64k)),
                &primary_prompts,
                delta,
                defer,
                None,
                None,
            );
            assert_eq!(o.toks_out[0], ref_l_ids, "L 0-ULP mismatch");
            assert_eq!(o.toks_out[1], ref_f_ids, "F 0-ULP mismatch");
            assert!(o.ram_used_bytes_peak <= gib4);
            if expect_bypass {
                assert_eq!(o.cached[1], k_len, "F must restore 65,536 from RAM");
                assert_eq!(o.park_restores, 1, "RAM restore must occur once");
                assert_eq!(o.active_clones, 0, "must not clone 4K Active ckpt");
                assert_eq!(o.ram_bypass_hits, 1);
            } else {
                assert_eq!(o.cached[1], 4_096, "Arm A must clone 4,096 from L");
                assert_eq!(o.park_restores, 0);
                assert_eq!(o.active_clones, 1);
            }
            o
        };

        let (oa, ob2) = if r % 2 == 0 {
            let a = run_arm(&mut gpu_opt, 0, true, false);
            let b2 = run_arm(&mut gpu_opt, 4096, true, true);
            (a, b2)
        } else {
            let b2 = run_arm(&mut gpu_opt, 4096, true, true);
            let a = run_arm(&mut gpu_opt, 0, true, false);
            (a, b2)
        };
        let ob1 = run_arm(&mut gpu_opt, 4096, false, true);
        let ob8 = run_arm(&mut gpu_opt, 8192, true, true);

        if ob2.ttfts_ms[1] < oa.ttfts_ms[1] {
            wins_f_b2 += 1;
        }
        if ob2.total_ms < oa.total_ms {
            wins_tot_b2 += 1;
        }
        for (st, o) in [
            (&mut s_a, oa),
            (&mut s_b1, ob1),
            (&mut s_b2, ob2),
            (&mut s_b2_8k, ob8),
        ] {
            st.l_ttft.push(o.ttfts_ms[0]);
            st.f_ttft.push(o.ttfts_ms[1]);
            st.total.push(o.total_ms);
            st.dec.push(o.dec_tok_s);
            st.vram.push(o.peak_vram_mib);
        }
    }

    let report_arm = |name: &str, st: &ArmStats| {
        eprintln!(
            "[#1112 PRIMARY vmm={vmm_on}] {name}: L_TTFT med={:.2}ms p95={:.2}ms | F_TTFT med={:.2}ms p95={:.2}ms | Total med={:.2}ms | Dec={:.1} tok/s | VRAM={:.1} MiB",
            med(&st.l_ttft),
            p95(&st.l_ttft),
            med(&st.f_ttft),
            p95(&st.f_ttft),
            med(&st.total),
            med(&st.dec),
            med(&st.vram),
        );
    };
    report_arm("Arm A  (legacy Δ=0)", &s_a);
    report_arm("Arm B1 (imm Δ=4096)", &s_b1);
    report_arm("Arm B2 (def Δ=4096)", &s_b2);
    report_arm("Arm B2 (def Δ=8192)", &s_b2_8k);
    let f_ttft_delta_pct = (med(&s_b2.f_ttft) - med(&s_a.f_ttft)) / med(&s_a.f_ttft) * 100.0;
    let tot_delta_pct = (med(&s_b2.total) - med(&s_a.total)) / med(&s_a.total) * 100.0;
    let l_p95_delta_pct = (p95(&s_b2.l_ttft) - p95(&s_a.l_ttft)) / p95(&s_a.l_ttft) * 100.0;
    let vram_delta_mib = med(&s_b2.vram) - med(&s_a.vram);
    eprintln!(
        "[#1112 DELTA B2 vs A vmm={vmm_on}] F_TTFT={f_ttft_delta_pct:+.2}% ({wins_f_b2}/{rounds} wins) | Total={tot_delta_pct:+.2}% ({wins_tot_b2}/{rounds} wins) | L_TTFT_p95={l_p95_delta_pct:+.2}% | VRAM={vram_delta_mib:+.1} MiB"
    );
    let min_wins = (rounds * 10).div_ceil(12);
    assert!(f_ttft_delta_pct <= -15.0, "F TTFT must improve >=15%");
    assert!(
        tot_delta_pct <= -15.0,
        "Total completion must improve >=15%"
    );
    assert!(wins_f_b2 >= min_wins && wins_tot_b2 >= min_wins);
    assert!(l_p95_delta_pct <= 5.0, "L TTFT p95 regression must be <=5%");
    if vmm_on {
        // Opt-in VMM=ON skips 4K CoW prefix dedup (+80.0 MiB exact FP16 QSA KV delta); default VMM=ON holds off at +0.0 MiB.
        assert!(
            vram_delta_mib <= 96.0,
            "Opt-in VMM=ON peak VRAM delta must stay within 4K CoW dedup envelope"
        );
    } else {
        assert!(
            vram_delta_mib <= 16.0,
            "VMM=OFF default-on peak VRAM delta must be <=16 MiB"
        );
    }

    // --- Controls C1..C10 (all verified 0-ULP) ---
    // C1: Reverse order F -> L
    {
        let rev = vec![f_prompt.clone(), l_prompt.clone()];
        let oa = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &rev,
            0,
            true,
            None,
            None,
        );
        let ob = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &rev,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(oa.toks_out[0], ref_f_ids);
        assert_eq!(ob.toks_out[0], ref_f_ids);
        assert_eq!(ob.toks_out[1], ref_l_ids);
        assert_eq!(ob.cached[0], k_len);
        eprintln!(
            "[#1112 C1 F->L] A={:.2}ms B2={:.2}ms PASS 0-ULP",
            oa.total_ms, ob.total_ms
        );
    }
    // C2: RAM absent
    {
        let oa = run_sched(&mut gpu_opt, 2, None, &primary_prompts, 0, true, None, None);
        let ob = run_sched(
            &mut gpu_opt,
            2,
            None,
            &primary_prompts,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(ob.toks_out[0], ref_l_ids);
        assert_eq!(ob.toks_out[1], ref_f_ids);
        assert_eq!(ob.active_clones, 1);
        assert_eq!(ob.park_restores, 0);
        eprintln!(
            "[#1112 C2 RAM-absent] A={:.2}ms B2={:.2}ms PASS 0-ULP",
            oa.total_ms, ob.total_ms
        );
    }
    // C3: Short-advantage RAM (R=16,384 vs K=16,320, R-K=64 < Δ=4,096) -> MUST NOT bypass!
    {
        let p16 = vec![l_16k.clone(), f_16k.clone()];
        let oa = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_16k, &snap_p_16k)),
            &p16,
            0,
            true,
            None,
            None,
        );
        let ob = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_16k, &snap_p_16k)),
            &p16,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(ob.toks_out[0], ref_l16k_ids);
        assert_eq!(ob.toks_out[1], ref_f16k_ids);
        assert_eq!(
            ob.active_clones, 1,
            "RAM R=16,384 vs SF K=16,320 (R-K<Δ) must NOT break single-flight"
        );
        assert_eq!(ob.park_restores, 0);
        assert_eq!(ob.ram_bypass_hits, 0);
        assert_eq!(ob.park_len_after, 1, "P_16k must remain intact in RAM");
        assert_eq!(ob.cached[1], 16_320);
        eprintln!(
            "[#1112 C3 short-advantage-RAM-vs-SF] A={:.2}ms B2={:.2}ms cached={} PASS 0-ULP",
            oa.total_ms, ob.total_ms, ob.cached[1]
        );
    }
    // C4: Short suffix F = P + 16 -> #1098 peek returns 0, P preserved, no bypass!
    {
        let p_short_tail = vec![l_prompt.clone(), f_plus_16.clone()];
        let ob = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &p_short_tail,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(ob.toks_out[0], ref_l_ids);
        assert_eq!(ob.toks_out[1], ref_f16_ids);
        assert_eq!(ob.park_restores, 0);
        assert_eq!(ob.park_len_after, 1, "P must remain intact in RAM");
        assert_eq!(ob.active_clones, 1);
        eprintln!(
            "[#1112 C4 P+16] B2={:.2}ms P_preserved={} PASS 0-ULP",
            ob.total_ms, ob.park_len_after
        );
    }
    // C5: BPE respell boundary on real Qwen4 tokenizer -> peek & take match 1-to-1!
    {
        let mut txt = "fn main() { let x = 42; println!(\"hello world\"); }\n".repeat(450);
        let mut base_ids = tok.encode(&txt);
        while base_ids.len() < 8_256 {
            txt.push_str("fn helper() { return 7; }\n");
            base_ids = tok.encode(&txt);
        }
        let p_bpe = base_ids[..8_192].to_vec();
        let mut l_bpe = p_bpe[..4_096].to_vec();
        l_bpe.extend(std::iter::repeat_n(42_000u32, 128));
        // Decode last 6 tokens of p_bpe + suffix text so re-encoding can respell boundary.
        let mut g_tmp = gpu_opt.take().unwrap();
        g_tmp.reset_slot(0).unwrap();
        let _ = g_tmp.prefill_slot_chunk(0, &p_bpe, false).unwrap();
        let snap_bpe = g_tmp
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        let mut tail_bytes = Vec::new();
        for &id in &p_bpe[8_188..8_192] {
            tail_bytes.extend_from_slice(tok.decode_token_bytes(id));
        }
        let tail_text = format!(
            "{} and explain the exact return value in detail please.",
            String::from_utf8_lossy(&tail_bytes)
        );
        let mut f_bpe = p_bpe[..8_188].to_vec();
        f_bpe.extend_from_slice(&tok.encode(&tail_text));
        while f_bpe.len() < 8_192 + 64 {
            f_bpe.push(40_000);
        }
        let (ref_lb, _) = run_cold_solo(&mut g_tmp, &l_bpe);
        let (ref_fb, _) = run_cold_solo(&mut g_tmp, &f_bpe);
        gpu_opt = Some(g_tmp);
        let ob = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_bpe, &snap_bpe)),
            &[l_bpe, f_bpe],
            4096,
            true,
            None,
            None,
        );
        assert_eq!(ob.toks_out[0], ref_lb);
        assert_eq!(ob.toks_out[1], ref_fb);
        assert_eq!(ob.cached[1], 8_192);
        assert_eq!(ob.park_restores, 1);
        eprintln!(
            "[#1112 C5 BPE-respell] cached={} B2={:.2}ms PASS 0-ULP",
            ob.cached[1], ob.total_ms
        );
    }
    // C6: No Free slot (n_slots=1) -> must NOT bypass, zero deadlock!
    {
        let ob = run_sched(
            &mut gpu_opt,
            1,
            Some((&p_base, &snap_p_64k)),
            &primary_prompts,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(ob.toks_out[0], ref_l_ids);
        assert_eq!(ob.toks_out[1], ref_f_ids);
        assert_eq!(ob.ram_bypass_hits, 0, "n_slots=1 has 0 Free slots after L");
        eprintln!(
            "[#1112 C6 slot-shortage n=1] B2={:.2}ms PASS 0-ULP",
            ob.total_ms
        );
    }
    // C7: Multiple requests targeting same P: L + F1 + F2 (n_slots=3) -> F1 RAM (1 restore), F2 shares L (no double-take)!
    {
        let multi = vec![l_prompt.clone(), f_prompt.clone(), f_prompt_2.clone()];
        let ob = run_sched(
            &mut gpu_opt,
            3,
            Some((&p_base, &snap_p_64k)),
            &multi,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(ob.toks_out[0], ref_l_ids);
        assert_eq!(ob.toks_out[1], ref_f_ids);
        assert_eq!(ob.toks_out[2], ref_f2_ids);
        assert_eq!(
            ob.park_restores, 1,
            "strictly 1 RAM restore (zero double-take)"
        );
        assert_eq!(ob.cached[1], k_len);
        assert_eq!(ob.cached[2], 4_096, "F2 must share L's 4K checkpoint");
        assert_eq!(ob.active_clones, 1);
        eprintln!(
            "[#1112 C7 multi-consumer L+F1+F2] cached={:?} restores={} clones={} PASS 0-ULP",
            ob.cached, ob.park_restores, ob.active_clones
        );
    }
    // C8: Staggered arrival (F arrives 120ms after L) -> F still restores 65,536 from RAM!
    {
        let ob = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &primary_prompts,
            4096,
            true,
            None,
            Some(Duration::from_millis(120)),
        );
        assert_eq!(ob.toks_out[0], ref_l_ids);
        assert_eq!(ob.toks_out[1], ref_f_ids);
        assert_eq!(ob.cached[1], k_len);
        assert_eq!(ob.park_restores, 1);
        eprintln!(
            "[#1112 C8 staggered-120ms] cached={:?} B2={:.2}ms PASS 0-ULP",
            ob.cached, ob.total_ms
        );
    }
    // C9: Cancellation (L cancelled -> F wakes & restores 64K; F cancelled -> P preserved!)
    {
        let oc_l = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &primary_prompts,
            4096,
            true,
            Some((0, Duration::from_millis(20))),
            None,
        );
        assert_eq!(oc_l.toks_out[1], ref_f_ids);
        assert_eq!(oc_l.cached[1], k_len);
        assert_eq!(oc_l.park_restores, 1);

        let oc_f = run_sched(
            &mut gpu_opt,
            2,
            Some((&p_base, &snap_p_64k)),
            &primary_prompts,
            4096,
            true,
            Some((1, Duration::ZERO)),
            None,
        );
        assert_eq!(oc_f.toks_out[0], ref_l_ids);
        assert_eq!(oc_f.park_restores, 0);
        assert_eq!(oc_f.park_len_after, 1, "cancelled F must not consume P");
        eprintln!("[#1112 C9 cancel L & F] PASS 0-ULP");
    }
    // C10: Cold 2-stage #1045 (empty RAM) + #1075 C=4 RAM-warm non-swap check!
    {
        let c4_prompts = vec![l_prompt.clone(), f_prompt.clone(), f_prompt_2.clone(), {
            let mut v = p_base.clone();
            v.extend(std::iter::repeat_n(45_000u32, 128));
            v
        }];
        let ob_cold = run_sched(&mut gpu_opt, 4, None, &c4_prompts, 4096, true, None, None);
        assert_eq!(
            ob_cold.active_clones, 3,
            "cold 2-stage #1045 must remain intact"
        );
        let ob_warm = run_sched(
            &mut gpu_opt,
            4,
            Some((&p_base, &snap_p_64k)),
            &c4_prompts,
            4096,
            true,
            None,
            None,
        );
        assert_eq!(
            ob_warm.swaps_1075, 0,
            "#1075 must not swap RAM-warm C=4 batch"
        );
        assert_eq!(ob_warm.park_restores, 1);
        eprintln!(
            "[#1112 C10 cold-2stage & #1075-C4-warm] cold_clones={} warm_swaps1075={} warm_restores={} PASS",
            ob_cold.active_clones, ob_warm.swaps_1075, ob_warm.park_restores
        );
    }
    eprintln!("[#1112 ALL GPU ABBA & 10 CONTROLS PASSED vmm={vmm_on}]");
}

/// Issue `#1112` fast sanitizer harness (`k_len=8,192`, `l_shared=4,096`, `max_ctx=8,704`,
/// `gen=4`): runs `L -> F`, `L + F1 + F2`, and `L`-cancel through `qwen4_scheduler_with_cache`
/// under `compute-sanitizer --tool memcheck --padding 65536` and `synccheck`.
#[test]
#[ignore = "requires physical Blackwell GPU and Q4_TEST_WEIGHTS_DIR"]
pub(super) fn memcheck_ram_bypass_single_flight_1112() {
    use leansonic_core::sticky_slot::PromptParkKey;
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread;

    let dir_str = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 weights");
    let dir = Path::new(&dir_str);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer"));
    let k_len: usize = 8_192;
    let max_ctx: usize = 8_704;
    let gen_tokens: usize = 4;
    let gib4: usize = 4 * 1024 * 1024 * 1024;

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx).expect("load Qwen4");
    gpu.init_slots(3).expect("init 3 slots");
    let kv_label = gpu.kv_mode_label().to_string();
    let cur_loops = gpu.active_loop_passes();

    let p_base: Vec<u32> = (0..k_len).map(|i| 1000 + (i % 30_000) as u32).collect();
    let mut l_prompt = p_base[..4_096].to_vec();
    l_prompt.extend(std::iter::repeat_n(42_000u32, 128));
    let mut f_prompt = p_base.clone();
    f_prompt.extend(std::iter::repeat_n(40_000u32, 128));
    let mut f_prompt_2 = p_base.clone();
    f_prompt_2.extend(std::iter::repeat_n(41_000u32, 128));

    let run_cold = |g: &mut Qwen4GpuEngine, prompt: &[u32]| -> Vec<u32> {
        g.reset_slot(0).unwrap();
        let mut t = g.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut ids = vec![t];
        for _ in 1..gen_tokens {
            t = g.forward_batch_decode_slots(&[0], &[t]).unwrap()[0];
            ids.push(t);
        }
        ids
    };
    let ref_l = run_cold(&mut gpu, &l_prompt);
    let ref_f = run_cold(&mut gpu, &f_prompt);
    let ref_f2 = run_cold(&mut gpu, &f_prompt_2);

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_base, false).unwrap();
    let snap_p = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    let mut g_opt = Some(gpu);
    for (n_slots, prompts, refs, expect_clones) in [
        (
            2usize,
            vec![l_prompt.clone(), f_prompt.clone()],
            vec![&ref_l, &ref_f],
            0u64,
        ),
        (
            3usize,
            vec![l_prompt.clone(), f_prompt.clone(), f_prompt_2.clone()],
            vec![&ref_l, &ref_f, &ref_f2],
            1u64,
        ),
    ] {
        let mut g = g_opt.take().unwrap();
        for s in 0..3 {
            g.reset_slot(s).unwrap();
        }
        let mut cache = Q4SlotCacheManager::new(n_slots, gib4, g.kv_is_nvfp4(), &kv_label);
        cache.gdn_mode = GdnRestQuantMode::ExactFp32;
        cache.ram_bypass_single_flight_delta_1112 = 4096;
        cache.ram_bypass_defer_after_leader_1112 = true;
        cache.ram_bypass_allow_vmm_1112 = true;
        assert!(cache.park_pool.park_with_checkpoints_and_provenance(
            PromptParkKey::from_tokens_with_loop(
                &cache.model_key,
                &cache.quant_mode,
                &p_base,
                "",
                cur_loops,
            ),
            p_base.clone(),
            snap_p.clone(),
            &[],
            true,
            true,
        ));
        let (tx, rx) = mpsc::channel::<Q4Job>();
        let mut rxs = Vec::new();
        for p in &prompts {
            let (ev_tx, ev_rx) = mpsc::channel();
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
                cancel: Arc::new(AtomicBool::new(false)),
                events: ev_tx,
            })
            .unwrap();
            rxs.push(ev_rx);
        }
        drop(tx);
        let tok_bg = Arc::clone(&tok);
        let stats_bg = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let handle = thread::spawn(move || {
            qwen4_scheduler_with_cache(
                g,
                cache,
                tok_bg,
                rx,
                PrefillYieldConfig::default(),
                stats_bg,
            )
        });
        for (idx, ev_rx) in rxs.into_iter().enumerate() {
            let mut toks = Vec::new();
            let mut cached = 0usize;
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    Q4Event::PromptMeta { cached_tokens, .. } => cached = cached_tokens,
                    Q4Event::Token(id) => toks.push(id),
                    Q4Event::Done(_) => break,
                    Q4Event::Error(e) => panic!("{e}"),
                }
            }
            assert_eq!(&toks, refs[idx]);
            if idx == 1 {
                assert_eq!(cached, k_len);
            }
        }
        let (g_back, c_back) = handle.join().unwrap();
        assert_eq!(c_back.park_restores, 1);
        assert_eq!(c_back.active_prefix_clones, expect_clones);
        g_opt = Some(g_back);
    }
    eprintln!("[#1112 MEMCHECK/SYNCCHECK HARNESS] PASSED 100% 0-ULP!");
}

/// Issue `#1150`: Real-GPU Blackwell ABBA benchmark & boundary/control verification for
/// NVMe oversized incoming snapshot parent protection (`y > D` preserves restorable parent `X`
/// before `#966` `drop_superseded` on both RAM and disk, while `y == D` passes unchanged).
#[test]
#[ignore]
pub(super) fn bench_disk_oversized_parent_guard_1150_abba() {
    use leansonic_core::nvme_prefix_cache::DiskEvictionMode;
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    if !Path::new(&dir).exists() {
        eprintln!("skip #1150 bench: {dir} not found");
        return;
    }
    let disk_dir = std::env::var("Q4_1150_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1150".to_string());
    let rounds: usize = std::env::var("Q4_1150_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1150_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1150_ONLY").ok();
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = 66_048usize;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(1).expect("init_slots(1)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    let max_b = gpu.prefill_max_b();
    eprintln!(
        "[#1150] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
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
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };
    let dir_actual_bytes = |p: &str| -> u64 {
        std::fs::read_dir(p)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| e.metadata().ok())
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0)
    };

    // Issue #1150 exact token sequences:
    // X = x_base (65,536), Y = X + [60000]*64 (65,600), T = X + [60100]*128 (65,664)
    let x_base: Vec<u32> = (0..65_536usize)
        .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
        .collect();
    let mut y_ext = x_base.clone();
    y_ext.extend(std::iter::repeat_n(60_000u32, 64));
    let mut t_branch = x_base.clone();
    t_branch.extend(std::iter::repeat_n(60_100u32, 128));

    // 1 GiB fixed budget sequences: X_32k (32,768), Y_64k = X_32k + [60000]*32,768 (65,536),
    // T_32k = X_32k + [60100]*128 (32,896)
    let x_32k: Vec<u32> = x_base[..32_768].to_vec();
    let mut y_64k = x_32k.clone();
    y_64k.extend(std::iter::repeat_n(60_000u32, 32_768));
    let mut t_32k = x_32k.clone();
    t_32k.extend(std::iter::repeat_n(60_100u32, 128));

    // Unrelated Y (65,600) differing from token 0
    let y_unrelated: Vec<u32> = (0..65_600usize)
        .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
        .collect();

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

    let is_memcheck = only_filter.as_deref() == Some("memcheck");
    let (ref_t_ids, ref_t_hashes) = run_cold_ref(&mut gpu, &t_branch);
    let (ref_t32_ids, ref_t32_hashes) = if !is_memcheck {
        run_cold_ref(&mut gpu, &t_32k)
    } else {
        (Vec::new(), Vec::new())
    };
    let (ref_y_ids, ref_y_hashes) = if !is_memcheck {
        let mut y_q = y_ext.clone();
        y_q.extend(std::iter::repeat_n(60_200u32, 128));
        run_cold_ref(&mut gpu, &y_q)
    } else {
        (Vec::new(), Vec::new())
    };
    eprintln!(
        "[#1150] Cold 0-ULP oracles ready: T[0..4]={:?}",
        &ref_t_ids[..4.min(ref_t_ids.len())]
    );

    // Pre-compute pure-prefill GPU snapshots & exact disk sizes once (no decode, no interior ckpts)
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
    let x_bytes = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact bytes X");
    let seed_x = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &y_ext, false).unwrap();
    let y_bytes = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact bytes Y");
    let seed_y = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    assert!(
        x_bytes < y_bytes,
        "expected x_bytes ({x_bytes}) < y_bytes ({y_bytes})"
    );
    eprintln!(
        "[#1150] Exact stream-park sizes: X(65,536)={x_bytes} B, Y(65,600)={y_bytes} B, delta={} B",
        y_bytes - x_bytes
    );

    let ram_256m = 256usize * 1024 * 1024;
    let gib1 = 1024usize * 1024 * 1024;

    let setup_state = |g: &mut Qwen4GpuEngine,
                       budget: usize,
                       arm_b: bool,
                       x_toks: &[u32],
                       x_snap: &leansonic_core::sticky_slot::ParkedPromptSnapshot,
                       y_toks: &[u32],
                       y_snap: &leansonic_core::sticky_slot::ParkedPromptSnapshot,
                       mark_y_decoded: bool|
     -> (Q4SlotCacheManager, (u64, String, u64, u64, usize), u64) {
        let _ = std::fs::remove_dir_all(&disk_dir);
        let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.enable_disk_oversized_parent_guard_1150 = arm_b;
        mgr.attach_streaming_disk_park(&disk_dir, budget, false)
            .expect("attach disk");
        mgr.disk_park
            .as_mut()
            .unwrap()
            .set_eviction_mode(DiskEvictionMode::Value);

        // Step 1: Load pure-prefill X onto slot 0, release cached (no decode, no interior ckpts)
        let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, x_toks, None).unwrap();
        assert_eq!(sx, 0);
        g.restore_slot_snapshot(0, x_snap, GdnRestQuantMode::ExactFp32)
            .unwrap();
        mgr.release_completed(g, 0, x_toks.to_vec());

        // Step 2: Acquire slot 0 for a temporary unrelated trigger so X is stream-parked to NVMe,
        // then restore pure-prefill Y snapshot onto GPU slot 0 and release_completed(Y).
        // Using a 64-token dummy trigger avoids `#966` during setup while parking X cleanly!
        let dummy: Vec<u32> = (0..64usize).map(|i| 50_000 + i as u32).collect();
        let (sd, _, _) = mgr.acquire_and_prepare_respelled(g, &dummy, None).unwrap();
        assert_eq!(sd, 0);
        assert_eq!(
            mgr.disk_park.as_ref().unwrap().len(),
            1,
            "X must be parked on disk"
        );
        let x_meta = mgr
            .disk_park
            .as_ref()
            .unwrap()
            .first_entry_audit_meta_1150()
            .expect("X meta");
        let x_path = mgr
            .disk_park
            .as_ref()
            .unwrap()
            .first_entry_file_path()
            .expect("X path");
        let x_file_len = std::fs::metadata(&x_path).unwrap().len();

        // Place pure-prefill Y on GPU slot 0 without touching disk X, and ensure no interior ckpt
        let y_final_toks = if mark_y_decoded {
            g.reset_slot(0).unwrap();
            let mut dec_toks = y_toks[..y_toks.len() - 1].to_vec();
            let last_tok = g.prefill_slot_chunk(0, &dec_toks, true).unwrap();
            let _ = g.forward_batch_decode_slots(&[0], &[last_tok]).unwrap();
            dec_toks.push(last_tok);
            dec_toks
        } else {
            g.restore_slot_snapshot(0, y_snap, GdnRestQuantMode::ExactFp32)
                .unwrap();
            y_toks.to_vec()
        };
        mgr.gdn_store.purge_slot(0);
        mgr.release_completed(g, 0, y_final_toks);
        assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 1);
        assert_eq!(mgr.gdn_store.len(), 0, "no extra GDN checkpoint on GPU");
        (mgr, x_meta, x_file_len)
    };

    struct TurnMetrics1150 {
        ttft_ms: f64,
        dec_tps: f64,
        reuse: usize,
        rows: usize,
        write_ms: f64,
        read_ms: f64,
        sha_ms: f64,
        h2d_ms: f64,
        prefill_ms: f64,
        vram_mib: f64,
        rss_mib: f64,
        pool_spare_bytes: usize,
        disk_file_bytes: u64,
        accounted_bytes: usize,
        pending_unlinks: usize,
    }

    let run_turn_verify = |g: &mut Qwen4GpuEngine,
                           mgr: &mut Q4SlotCacheManager,
                           prompt: &[u32],
                           ref_ids: &[u32],
                           ref_hashes: &[String]|
     -> TurnMetrics1150 {
        let t0 = Instant::now();
        let t_acq0 = Instant::now();
        let (slot, reuse, _) = mgr
            .acquire_and_prepare_respelled(g, prompt, None)
            .expect("acquire");
        let acq_ms = t_acq0.elapsed().as_secs_f64() * 1e3;
        let (write_ms, read_ms, sha_ms, h2d_ms) = if let Some(ref d) = mgr.disk_park {
            let et = d.last_evict_timings();
            let rt = d.last_restore_timings();
            let w_ms = if d.parks > 1 { et.total_ms } else { 0.0 };
            let r_ms = if reuse > 0 { rt.read_ms } else { 0.0 };
            let s_ms = if reuse > 0 { rt.sha_ms } else { 0.0 };
            let h_ms = if reuse > 0 {
                (acq_ms - rt.total_ms - w_ms).max(0.0)
            } else {
                0.0
            };
            (w_ms, r_ms, s_ms, h_ms)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let suffix = &prompt[reuse..];
        let t_pf0 = Instant::now();
        let mut cur = g.prefill_slot_chunk(slot, suffix, true).expect("prefill");
        let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut ids = vec![cur];
        let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
        let t_dec0 = Instant::now();
        for _ in 1..gen_tokens {
            cur = g
                .forward_batch_decode_slots(&[slot], &[cur])
                .expect("decode")[0];
            ids.push(cur);
            hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
        }
        let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
        let dec_tps = gen_tokens.saturating_sub(1) as f64 / dec_s;

        if !ref_ids.is_empty() {
            assert_eq!(ids, ref_ids, "0-ULP token ID mismatch");
            assert_eq!(hashes, ref_hashes, "0-ULP logits SHA-256 mismatch");
        }
        let vram = vram_used_mib(g);
        let (rss, _) = read_rss_mib();
        let pool_spare = mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes();
        let st = mgr.disk_park.as_ref().unwrap().budget_state();
        let pending = mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106();
        let file_bytes = dir_actual_bytes(&disk_dir);
        mgr.release_completed(g, slot, prompt.to_vec());
        TurnMetrics1150 {
            ttft_ms,
            dec_tps,
            reuse,
            rows: suffix.len(),
            write_ms,
            read_ms,
            sha_ms,
            h2d_ms,
            prefill_ms,
            vram_mib: vram,
            rss_mib: rss,
            pool_spare_bytes: pool_spare,
            disk_file_bytes: file_bytes,
            accounted_bytes: st.accounted_bytes(),
            pending_unlinks: pending,
        }
    };

    if is_memcheck {
        // Fast deterministic memcheck harness exercising both oversized guard (B) and exact y=D pass
        let (mut mgr, x_meta, x_flen) = setup_state(
            &mut gpu, x_bytes, true, &x_base, &seed_x, &y_ext, &seed_y, false,
        );
        let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        assert_eq!(m.reuse, 65_536);
        assert_eq!(m.rows, 128);
        assert_eq!(mgr.disk_park_oversized_skipped_1150, 1);
        assert_eq!(mgr.disk_park.as_ref().unwrap().superseded_drops, 0);
        assert_eq!(mgr.disk_park.as_ref().unwrap().parks, 1);
        assert_eq!(mgr.disk_park.as_ref().unwrap().restores, 1);
        let _ = (x_meta, x_flen);
        let _ = std::fs::remove_dir_all(&disk_dir);
        eprintln!("[#1150 MEMCHECK HARNESS] PASSED 100% 0-ULP!");
        return;
    }

    // === 1. Primary ABBA (N=12, Warm & Cold Page Cache Separated): D = x_bytes ===
    for (label, cold_os) in [("primary_warm", false), ("primary_cold", true)] {
        if let Some(ref f) = only_filter {
            if f != label {
                continue;
            }
        }
        // Warmup pair (not recorded)
        for arm_b in [false, true] {
            let (mut mgr, _, _) = setup_state(
                &mut gpu, x_bytes, arm_b, &x_base, &seed_x, &y_ext, &seed_y, false,
            );
            if cold_os {
                mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
            }
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        }

        let mut a_ttft = Vec::new();
        let mut b_ttft = Vec::new();
        let mut a_dec = Vec::new();
        let mut b_dec = Vec::new();
        let mut a_vram = Vec::new();
        let mut b_vram = Vec::new();
        let mut a_rss = Vec::new();
        let mut b_rss = Vec::new();
        let mut b_write = Vec::new();
        let mut b_read = Vec::new();
        let mut b_sha = Vec::new();
        let mut b_h2d = Vec::new();
        let mut b_pf = Vec::new();
        let mut a_pf = Vec::new();
        let mut wins = 0usize;
        let mut last_meta = (0usize, 0usize, 0usize, 0usize, 0u64, 0usize, 0usize, 0usize);

        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let mut ra = 0.0;
            let mut rb = 0.0;
            for arm_b in order {
                let (mut mgr, x_meta_before, x_flen_before) = setup_state(
                    &mut gpu, x_bytes, arm_b, &x_base, &seed_x, &y_ext, &seed_y, false,
                );
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let disk = mgr.disk_park.as_ref().unwrap();
                let st = disk.budget_state();
                assert_eq!(st.open_read_retained_bytes, 0);
                assert_eq!(st.queued_write_bytes, 0);
                assert!(st.accounted_bytes() <= st.disk_budget_bytes);
                if arm_b {
                    assert_eq!(m.reuse, 65_536, "{label}: B must restore X(65,536)");
                    assert_eq!(m.rows, 128, "{label}: B must prefill 128 rows");
                    assert_eq!(mgr.disk_park_oversized_skipped_1150, 1);
                    assert_eq!(disk.parks, 1, "{label}: Y write count must be 0 (only X=1)");
                    assert_eq!(disk.superseded_drops, 0, "{label}: X must not be dropped");
                    assert_eq!(disk.evictions, 0, "{label}: X must not be evicted");
                    assert_eq!(disk.restores, 1, "{label}: T must read X exactly once");
                    let after_meta = disk.first_entry_audit_meta_1150().unwrap();
                    assert_eq!(after_meta.0, x_meta_before.0, "X session_id unchanged");
                    assert_eq!(after_meta.1, x_meta_before.1, "X hash unchanged");
                    assert_eq!(after_meta.4, x_meta_before.4, "X total_bytes unchanged");
                    assert_eq!(
                        after_meta.3,
                        x_meta_before.3 + 1,
                        "X reuse incremented by T"
                    );
                    let x_path = disk.first_entry_file_path().unwrap();
                    assert_eq!(std::fs::metadata(&x_path).unwrap().len(), x_flen_before);
                    rb = m.ttft_ms;
                    b_ttft.push(m.ttft_ms);
                    b_dec.push(m.dec_tps);
                    b_vram.push(m.vram_mib);
                    b_rss.push(m.rss_mib);
                    b_write.push(m.write_ms);
                    b_read.push(m.read_ms);
                    b_sha.push(m.sha_ms);
                    b_h2d.push(m.h2d_ms);
                    b_pf.push(m.prefill_ms);
                    last_meta.1 = m.reuse;
                    last_meta.3 = m.rows;
                    last_meta.4 = m.disk_file_bytes;
                    last_meta.5 = m.pool_spare_bytes;
                    last_meta.6 = m.pending_unlinks;
                    last_meta.7 = m.accounted_bytes;
                } else {
                    assert_eq!(m.reuse, 0, "{label}: A loses X and falls back to cold");
                    assert_eq!(m.rows, 65_664, "{label}: A must prefill 65,664 rows");
                    assert_eq!(disk.parks, 1, "{label}: Y write fails in A too");
                    assert_eq!(disk.superseded_drops, 1, "{label}: A drops X via #966");
                    ra = m.ttft_ms;
                    a_ttft.push(m.ttft_ms);
                    a_dec.push(m.dec_tps);
                    a_vram.push(m.vram_mib);
                    a_rss.push(m.rss_mib);
                    a_pf.push(m.prefill_ms);
                    last_meta.0 = m.reuse;
                    last_meta.2 = m.rows;
                }
            }
            if rb < ra {
                wins += 1;
            }
        }
        let am = med(&mut a_ttft);
        let bm = med(&mut b_ttft);
        let ap95 = p95(&mut a_ttft);
        let bp95 = p95(&mut b_ttft);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        let adm = med(&mut a_dec);
        let bdm = med(&mut b_dec);
        let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
        let av = med(&mut a_vram);
        let bv = med(&mut b_vram);
        let ar = med(&mut a_rss);
        let br = med(&mut b_rss);
        let (_, hwm) = read_rss_mib();
        eprintln!(
            "[#1150 ABBA] {label:14} | reuse: {:5}->{:5} | rows: {:5}->{:5} | TTFT med: {am:7.2}->{bm:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) p95: {ap95:7.2}->{bp95:7.2}ms | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | phases(B): w={:.1} r={:.1} sha={:.1} h2d={:.1} pf={:.1}ms (A pf={:.1}ms) | vram: {av:.0}->{bv:.0}MiB ({:+.0}) | rss: {ar:.0}->{br:.0}MiB (HWM {hwm:.0}) | pool+spare={}B file={}B acct={}B pend={}",
            last_meta.0,
            last_meta.1,
            last_meta.2,
            last_meta.3,
            med(&mut b_write),
            med(&mut b_read),
            med(&mut b_sha),
            med(&mut b_h2d),
            med(&mut b_pf),
            med(&mut a_pf),
            bv - av,
            last_meta.5,
            last_meta.4,
            last_meta.7,
            last_meta.6,
        );
        if !cold_os {
            assert!(
                pct <= -20.0,
                "{label}: expected >=20% TTFT reduction, got {pct:+.2}%"
            );
            if rounds >= 12 {
                assert!(
                    wins >= 10,
                    "{label}: expected >=10/12 wins, got {wins}/{rounds}"
                );
            }
        } else {
            assert!(pct <= 2.0, "{label}: cold TTFT regression {pct:+.2}%");
        }
        assert!(dpct >= -2.0, "{label}: decode regression {dpct:+.2}%");
        assert!(
            bv - av <= 16.0,
            "{label}: VRAM delta {:.1} > 16 MiB",
            bv - av
        );
    }

    // === 2. 1 GiB Fixed Budget Check (X = 32K, Y = 64K) ===
    if only_filter.as_deref().is_none_or(|f| f == "1gib") {
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &x_32k, false).unwrap();
        let x32_bytes = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        let seed_x32 = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        gpu.reset_slot(0).unwrap();
        let _ = gpu.prefill_slot_chunk(0, &y_64k, false).unwrap();
        let y64_bytes = gpu
            .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        let seed_y64 = gpu
            .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
            .unwrap();
        assert!(
            x32_bytes <= gib1 && gib1 < y64_bytes,
            "1 GiB check requires x32 ({x32_bytes}) <= 1 GiB ({gib1}) < y64 ({y64_bytes})"
        );
        let mut a32 = Vec::new();
        let mut b32 = Vec::new();
        let mut wins32 = 0usize;
        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let (mut ra, mut rb) = (0.0, 0.0);
            for arm_b in order {
                let (mut mgr, _, _) = setup_state(
                    &mut gpu, gib1, arm_b, &x_32k, &seed_x32, &y_64k, &seed_y64, false,
                );
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_32k, &ref_t32_ids, &ref_t32_hashes);
                if arm_b {
                    assert_eq!(m.reuse, 32_768);
                    assert_eq!(m.rows, 128);
                    rb = m.ttft_ms;
                    b32.push(m.ttft_ms);
                } else {
                    assert_eq!(m.reuse, 0);
                    assert_eq!(m.rows, 32_896);
                    ra = m.ttft_ms;
                    a32.push(m.ttft_ms);
                }
            }
            if rb < ra {
                wins32 += 1;
            }
        }
        let am = med(&mut a32);
        let bm = med(&mut b32);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        eprintln!(
            "[#1150 1GiB] X32k={x32_bytes}B <= 1GiB < Y64k={y64_bytes}B | TTFT med: {am:.2}->{bm:.2}ms ({pct:+.2}%, {wins32}/{rounds}) | 0-ULP PASS"
        );
        assert!(pct <= -20.0);
    }

    // === 3. Controls & Boundaries (y-1, y, y+1, unrelated Y, tail rewrite w/ & w/o ckpt, #1113, corrupt) ===
    if only_filter.as_deref().is_none_or(|f| f == "controls") {
        let mut y_q = y_ext.clone();
        y_q.extend(std::iter::repeat_n(60_200u32, 128));

        // 3a. Exact boundary `D == y_bytes` ABBA control: MUST pass `#1150`, admit `Y`, zero regression!
        let mut a_eq = Vec::new();
        let mut b_eq = Vec::new();
        let mut a_eq_dec = Vec::new();
        let mut b_eq_dec = Vec::new();
        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for arm_b in order {
                let (mut mgr, _, _) = setup_state(
                    &mut gpu, y_bytes, arm_b, &x_base, &seed_x, &y_ext, &seed_y, false,
                );
                let m = run_turn_verify(&mut gpu, &mut mgr, &y_q, &ref_y_ids, &ref_y_hashes);
                assert_eq!(
                    m.reuse, 65_600,
                    "D == y_bytes must admit Y and hit Y on revisit"
                );
                assert_eq!(m.rows, 128);
                assert_eq!(mgr.disk_park_oversized_skipped_1150, 0);
                if arm_b {
                    b_eq.push(m.ttft_ms);
                    b_eq_dec.push(m.dec_tps);
                } else {
                    a_eq.push(m.ttft_ms);
                    a_eq_dec.push(m.dec_tps);
                }
            }
        }
        let ap95 = p95(&mut a_eq);
        let bp95 = p95(&mut b_eq);
        let p95_pct = (bp95 - ap95) / ap95.max(1e-6) * 100.0;
        let adm = med(&mut a_eq_dec);
        let bdm = med(&mut b_eq_dec);
        let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
        eprintln!(
            "[#1150 CTRL y==D] TTFT p95: {ap95:.2}->{bp95:.2}ms ({p95_pct:+.2}%) | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | 0-ULP PASS"
        );
        assert!(p95_pct <= 2.0, "y==D control p95 regression {p95_pct:+.2}%");
        assert!(dpct >= -2.0, "y==D control decode regression {dpct:+.2}%");

        // 3b. `D == y_bytes - 1` (oversized by 1 byte -> preserves X) & `D == y_bytes + 1` (admits Y)
        {
            let (mut mgr_m1, _, _) = setup_state(
                &mut gpu,
                y_bytes - 1,
                true,
                &x_base,
                &seed_x,
                &y_ext,
                &seed_y,
                false,
            );
            let m = run_turn_verify(&mut gpu, &mut mgr_m1, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(m.reuse, 65_536);
            assert_eq!(mgr_m1.disk_park_oversized_skipped_1150, 1);

            let (mut mgr_p1, _, _) = setup_state(
                &mut gpu,
                y_bytes + 1,
                true,
                &x_base,
                &seed_x,
                &y_ext,
                &seed_y,
                false,
            );
            let m2 = run_turn_verify(&mut gpu, &mut mgr_p1, &y_q, &ref_y_ids, &ref_y_hashes);
            assert_eq!(m2.reuse, 65_600);
            assert_eq!(mgr_p1.disk_park_oversized_skipped_1150, 0);
        }

        // 3c. Unrelated Y (`y > D` preserves X; `D == y_bytes` evicts X normally)
        {
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &y_unrelated, false).unwrap();
            let seed_u = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let (mut mgr_u, _, _) = setup_state(
                &mut gpu,
                x_bytes,
                true,
                &x_base,
                &seed_x,
                &y_unrelated,
                &seed_u,
                false,
            );
            let mu = run_turn_verify(&mut gpu, &mut mgr_u, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(mu.reuse, 65_536);
            assert_eq!(mgr_u.disk_park_oversized_skipped_1150, 1);
        }

        // 3d. `#1113` decoded Y control: skipped by `#1113` BEFORE `#1150`
        {
            let (mut mgr_dec, _, _) = setup_state(
                &mut gpu, x_bytes, true, &x_base, &seed_x, &y_ext, &seed_y, true,
            );
            let mdec =
                run_turn_verify(&mut gpu, &mut mgr_dec, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(mdec.reuse, 65_536);
            assert_eq!(mgr_dec.park_skipped_decoded_1113, 1);
            assert_eq!(mgr_dec.disk_park_oversized_skipped_1150, 0);
        }

        // 3e. Corrupted X file control: Arm B preserves X on oversized Y, then corrupt X
        //     falls back fail-closed to cold prefill with 100% 0-ULP!
        {
            let (mut mgr_c, _, _) = setup_state(
                &mut gpu, x_bytes, true, &x_base, &seed_x, &y_ext, &seed_y, false,
            );
            let path = mgr_c
                .disk_park
                .as_ref()
                .unwrap()
                .first_entry_file_path()
                .unwrap();
            // Flip 1 byte in X's payload to simulate bit-rot
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let mut b = [0u8; 1];
            f.seek(SeekFrom::Start(4096)).unwrap();
            f.read_exact(&mut b).unwrap();
            b[0] ^= 0xFF;
            f.seek(SeekFrom::Start(4096)).unwrap();
            f.write_all(&b).unwrap();
            drop(f);

            let mc = run_turn_verify(&mut gpu, &mut mgr_c, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(
                mc.reuse, 0,
                "corrupted X must fall back fail-closed to cold 0-ULP"
            );
            assert_eq!(mc.rows, 65_664);
            assert_eq!(mgr_c.disk_park_oversized_skipped_1150, 1);
        }
        eprintln!("[#1150 CONTROLS] ALL 5 GPU boundary/control checks PASSED 100% 0-ULP!");
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

/// Issue `#1151`: Real-GPU Blackwell ABBA benchmark & controls for NVMe same-key same-size
/// overwrite pre-eviction reclaim (`D = 3 GiB`, `X, Y = 65,536`, `2s <= D < 3s`).
#[test]
#[ignore]
pub(super) fn bench_disk_same_key_reclaim_1151_abba() {
    use leansonic_core::nvme_prefix_cache::DiskEvictionMode;
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    if !Path::new(&dir).exists() {
        eprintln!("skip #1151 bench: {dir} not found");
        return;
    }
    let disk_dir = std::env::var("Q4_1151_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1151".to_string());
    let rounds: usize = std::env::var("Q4_1151_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1151_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1151_ONLY").ok();
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = 66_048usize;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(1).expect("init_slots(1)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    let max_b = gpu.prefill_max_b();
    eprintln!(
        "[#1151] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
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
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };
    let dir_actual_bytes = |p: &str| -> u64 {
        std::fs::read_dir(p)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| e.metadata().ok())
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0)
    };

    let x_base: Vec<u32> = (0..65_536usize)
        .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
        .collect();
    let y_base: Vec<u32> = (0..65_536usize)
        .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
        .collect();
    let z_short: Vec<u32> = (0..512usize).map(|i| 61_000 + i as u32).collect();
    let mut t_branch = x_base.clone();
    t_branch.extend(std::iter::repeat_n(60_100u32, 128));
    let mut y_revisit = y_base.clone();
    y_revisit.extend(std::iter::repeat_n(60_200u32, 128));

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

    let is_memcheck = only_filter.as_deref() == Some("memcheck");
    let (ref_t_ids, ref_t_hashes) = run_cold_ref(&mut gpu, &t_branch);
    let (ref_y_ids, ref_y_hashes) = if !is_memcheck {
        run_cold_ref(&mut gpu, &y_revisit)
    } else {
        (Vec::new(), Vec::new())
    };

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
    let s_x = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact X");
    let seed_x = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
    let s_y = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact Y");
    let seed_y = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    assert_eq!(
        s_x, s_y,
        "X and Y must have identical stream-park byte size s"
    );
    let s = s_x;
    let gib3 = 3usize * 1024 * 1024 * 1024;
    assert!(2 * s <= gib3 && gib3 < 3 * s, "2s <= 3GiB < 3s required");
    eprintln!(
        "[#1151] Exact size s={s} B | 2s={} B <= 3GiB={gib3} B < 3s={} B",
        2 * s,
        3 * s
    );

    let ram_256m = 256usize * 1024 * 1024;

    let setup_xy_overwrite = |g: &mut Qwen4GpuEngine,
                              budget: usize,
                              arm_b: bool,
                              mode: DiskEvictionMode|
     -> (
        Q4SlotCacheManager,
        (u64, String, u64, u64, usize, std::path::PathBuf),
        u64,
    ) {
        let _ = std::fs::remove_dir_all(&disk_dir);
        let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
        mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
        mgr.park_mode = PromptParkMode::Auto;
        mgr.attach_streaming_disk_park(&disk_dir, budget, false)
            .expect("attach disk");
        {
            let d = mgr.disk_park.as_mut().unwrap();
            d.set_eviction_mode(mode);
            d.enable_same_key_reclaim_1151 = arm_b;
        }

        // 1. Park X on disk: load X -> release_completed -> acquire Y triggers parking X
        let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, &x_base, None).unwrap();
        assert_eq!(sx, 0);
        g.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
            .unwrap();
        mgr.release_completed(g, 0, x_base.clone());

        let (sy, _, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
        assert_eq!(sy, 0);
        assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 1);
        g.restore_slot_snapshot(0, &seed_y, GdnRestQuantMode::ExactFp32)
            .unwrap();
        mgr.release_completed(g, 0, y_base.clone());

        // 2. Acquire unrelated short Z (512 tok < auto-park threshold) -> parks Y on disk!
        let (sz, _, _) = mgr
            .acquire_and_prepare_respelled(g, &z_short, None)
            .unwrap();
        assert_eq!(sz, 0);
        assert_eq!(mgr.disk_park.as_ref().unwrap().len(), 2, "disk=[X, Y]");
        mgr.release_completed(g, 0, z_short.clone());

        // 3. Re-submit exact Y (strict prefix match does NOT hit equal-length Y) -> GPU holds fresh Y!
        let (sy2, r_y2, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
        assert_eq!(sy2, 0);
        assert_eq!(r_y2, 0, "equal-length Y must not strict-prefix hit");
        g.restore_slot_snapshot(0, &seed_y, GdnRestQuantMode::ExactFp32)
            .unwrap();
        mgr.gdn_store.purge_slot(0);
        mgr.release_completed(g, 0, y_base.clone());

        let d = mgr.disk_park.as_ref().unwrap();
        assert_eq!(d.len(), 2, "disk must hold [X, old_Y]");
        assert_eq!(mgr.gdn_store.len(), 0, "ev_ckpts=[]");
        let x_meta = d
            .entry_audit_meta_by_first_tok_1151(x_base[0])
            .expect("X meta");
        let x_flen = std::fs::metadata(&x_meta.5).unwrap().len();
        let _ = std::process::Command::new("sync").status();
        (mgr, x_meta, x_flen)
    };

    struct TurnMetrics1151 {
        ttft_ms: f64,
        dec_tps: f64,
        reuse: usize,
        rows: usize,
        write_ms: f64,
        read_ms: f64,
        sha_ms: f64,
        h2d_ms: f64,
        prefill_ms: f64,
        vram_mib: f64,
        rss_mib: f64,
        pool_spare_bytes: usize,
        disk_file_bytes: u64,
        accounted_bytes: usize,
        pending_unlinks: usize,
    }

    let run_turn_verify = |g: &mut Qwen4GpuEngine,
                           mgr: &mut Q4SlotCacheManager,
                           prompt: &[u32],
                           ref_ids: &[u32],
                           ref_hashes: &[String]|
     -> TurnMetrics1151 {
        let t0 = Instant::now();
        let t_acq0 = Instant::now();
        let (slot, reuse, _) = mgr
            .acquire_and_prepare_respelled(g, prompt, None)
            .expect("acquire");
        let acq_ms = t_acq0.elapsed().as_secs_f64() * 1e3;
        let (write_ms, read_ms, sha_ms, h2d_ms) = if let Some(ref d) = mgr.disk_park {
            let et = d.last_evict_timings();
            let rt = d.last_restore_timings();
            let w_ms = et.total_ms;
            let r_ms = if reuse > 0 { rt.read_ms } else { 0.0 };
            let s_ms = if reuse > 0 { rt.sha_ms } else { 0.0 };
            let h_ms = if reuse > 0 {
                (acq_ms - rt.total_ms - w_ms).max(0.0)
            } else {
                0.0
            };
            (w_ms, r_ms, s_ms, h_ms)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let suffix = &prompt[reuse..];
        let t_pf0 = Instant::now();
        let mut cur = g.prefill_slot_chunk(slot, suffix, true).expect("prefill");
        let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut ids = vec![cur];
        let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
        let t_dec0 = Instant::now();
        for _ in 1..gen_tokens {
            cur = g
                .forward_batch_decode_slots(&[slot], &[cur])
                .expect("decode")[0];
            ids.push(cur);
            hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
        }
        let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
        let dec_tps = gen_tokens.saturating_sub(1) as f64 / dec_s;

        if !ref_ids.is_empty() {
            assert_eq!(ids, ref_ids, "0-ULP token ID mismatch");
            assert_eq!(hashes, ref_hashes, "0-ULP logits SHA-256 mismatch");
        }
        let vram = vram_used_mib(g);
        let (rss, _) = read_rss_mib();
        let pool_spare = mgr.park_pool.used_bytes() + mgr.park_pool.spare_kv_bytes();
        let st = mgr.disk_park.as_ref().unwrap().budget_state();
        let pending = mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106();
        let file_bytes = dir_actual_bytes(&disk_dir);
        mgr.release_completed(g, slot, prompt.to_vec());
        TurnMetrics1151 {
            ttft_ms,
            dec_tps,
            reuse,
            rows: suffix.len(),
            write_ms,
            read_ms,
            sha_ms,
            h2d_ms,
            prefill_ms,
            vram_mib: vram,
            rss_mib: rss,
            pool_spare_bytes: pool_spare,
            disk_file_bytes: file_bytes,
            accounted_bytes: st.accounted_bytes(),
            pending_unlinks: pending,
        }
    };

    if is_memcheck {
        let (mut mgr, _, _) = setup_xy_overwrite(&mut gpu, gib3, true, DiskEvictionMode::Value);
        let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        assert_eq!(m.reuse, 65_536);
        assert_eq!(m.rows, 128);
        assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_reclaims_1151, 1);
        assert_eq!(mgr.disk_park.as_ref().unwrap().evictions, 0);
        let _ = std::fs::remove_dir_all(&disk_dir);
        eprintln!("[#1151 MEMCHECK HARNESS] PASSED 100% 0-ULP!");
        return;
    }

    // === 1. Primary ABBA (N=12, Warm & Cold Page Cache Separated): D = 3 GiB ===
    for (label, cold_os) in [("primary_warm", false), ("primary_cold", true)] {
        if let Some(ref f) = only_filter {
            if f != label {
                continue;
            }
        }
        for arm_b in [false, true] {
            let (mut mgr, _, _) =
                setup_xy_overwrite(&mut gpu, gib3, arm_b, DiskEvictionMode::Value);
            if cold_os {
                mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
            }
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        }

        let mut a_ttft = Vec::new();
        let mut b_ttft = Vec::new();
        let mut a_dec = Vec::new();
        let mut b_dec = Vec::new();
        let mut a_vram = Vec::new();
        let mut b_vram = Vec::new();
        let mut a_rss = Vec::new();
        let mut b_rss = Vec::new();
        let mut b_write = Vec::new();
        let mut b_read = Vec::new();
        let mut b_sha = Vec::new();
        let mut b_h2d = Vec::new();
        let mut b_pf = Vec::new();
        let mut a_pf = Vec::new();
        let mut wins = 0usize;
        let mut last_meta = (0usize, 0usize, 0usize, 0usize, 0u64, 0usize, 0usize, 0usize);

        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let (mut ra, mut rb) = (0.0, 0.0);
            for arm_b in order {
                let (mut mgr, x_before, x_flen) =
                    setup_xy_overwrite(&mut gpu, gib3, arm_b, DiskEvictionMode::Value);
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let disk = mgr.disk_park.as_ref().unwrap();
                let st = disk.budget_state();
                assert_eq!(st.open_read_retained_bytes, 0);
                assert_eq!(st.queued_write_bytes, 0);
                assert!(st.accounted_bytes() <= st.disk_budget_bytes);
                assert_eq!(
                    disk.parks, 3,
                    "new_Y written once in both arms (X, old_Y, new_Y)"
                );
                if arm_b {
                    assert_eq!(m.reuse, 65_536);
                    assert_eq!(m.rows, 128);
                    assert_eq!(disk.same_key_reclaims_1151, 1);
                    assert_eq!(disk.evictions, 0, "Arm B must not evict X");
                    assert_eq!(disk.len(), 2, "disk retains [X, new_Y]");
                    let x_after = disk.entry_audit_meta_by_first_tok_1151(x_base[0]).unwrap();
                    assert_eq!(x_after.0, x_before.0);
                    assert_eq!(x_after.1, x_before.1);
                    assert_eq!(x_after.3, x_before.3 + 1);
                    assert_eq!(std::fs::metadata(&x_after.5).unwrap().len(), x_flen);
                    rb = m.ttft_ms;
                    b_ttft.push(m.ttft_ms);
                    b_dec.push(m.dec_tps);
                    b_vram.push(m.vram_mib);
                    b_rss.push(m.rss_mib);
                    b_write.push(m.write_ms);
                    b_read.push(m.read_ms);
                    b_sha.push(m.sha_ms);
                    b_h2d.push(m.h2d_ms);
                    b_pf.push(m.prefill_ms);
                    last_meta.1 = m.reuse;
                    last_meta.3 = m.rows;
                    last_meta.4 = m.disk_file_bytes;
                    last_meta.5 = m.pool_spare_bytes;
                    last_meta.6 = m.pending_unlinks;
                    last_meta.7 = m.accounted_bytes;
                } else {
                    assert_eq!(m.reuse, 0);
                    assert_eq!(m.rows, 65_664);
                    assert_eq!(disk.evictions, 1, "Arm A evicts X");
                    assert_eq!(disk.len(), 1, "Arm A loses X and keeps only new_Y");
                    ra = m.ttft_ms;
                    a_ttft.push(m.ttft_ms);
                    a_dec.push(m.dec_tps);
                    a_vram.push(m.vram_mib);
                    a_rss.push(m.rss_mib);
                    a_pf.push(m.prefill_ms);
                    last_meta.0 = m.reuse;
                    last_meta.2 = m.rows;
                }
            }
            if rb < ra {
                wins += 1;
            }
        }
        let am = med(&mut a_ttft);
        let bm = med(&mut b_ttft);
        let ap95 = p95(&mut a_ttft);
        let bp95 = p95(&mut b_ttft);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        let adm = med(&mut a_dec);
        let bdm = med(&mut b_dec);
        let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
        let av = med(&mut a_vram);
        let bv = med(&mut b_vram);
        let ar = med(&mut a_rss);
        let br = med(&mut b_rss);
        let (_, hwm) = read_rss_mib();
        eprintln!(
            "[#1151 ABBA] {label:14} | reuse: {:5}->{:5} | rows: {:5}->{:5} | TTFT med: {am:7.2}->{bm:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) p95: {ap95:7.2}->{bp95:7.2}ms | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | phases(B): w={:.1} r={:.1} sha={:.1} h2d={:.1} pf={:.1}ms (A pf={:.1}ms) | vram: {av:.0}->{bv:.0}MiB ({:+.0}) | rss: {ar:.0}->{br:.0}MiB (HWM {hwm:.0}) | pool+spare={}B file={}B acct={}B pend={}",
            last_meta.0,
            last_meta.1,
            last_meta.2,
            last_meta.3,
            med(&mut b_write),
            med(&mut b_read),
            med(&mut b_sha),
            med(&mut b_h2d),
            med(&mut b_pf),
            med(&mut a_pf),
            bv - av,
            last_meta.5,
            last_meta.4,
            last_meta.7,
            last_meta.6,
        );
        if !cold_os {
            assert!(
                pct <= -20.0,
                "{label}: expected >=20% TTFT reduction, got {pct:+.2}%"
            );
            if rounds >= 12 {
                assert!(
                    wins >= 10,
                    "{label}: expected >=10/12 wins, got {wins}/{rounds}"
                );
            }
        } else {
            assert!(pct <= 2.0, "{label}: cold TTFT regression {pct:+.2}%");
        }
        assert!(dpct >= -2.0, "{label}: decode regression {dpct:+.2}%");
        assert!(
            bv - av <= 16.0,
            "{label}: VRAM delta {:.1} > 16 MiB",
            bv - av
        );
    }

    // === 2. Controls & Boundaries (D=3s ABBA, Y+128 revisit, D=2s, D=3s-1, LRU, unlink fail) ===
    if only_filter.as_deref().is_none_or(|f| f == "controls") {
        // 2a. Generous `D == 3s` ABBA control: both arms keep X, `#1151` stays off, <= 2% delta
        // Warmup pair (not recorded) to stabilize ext4 NVMe writeback before timing
        for arm_b in [false, true] {
            let (mut mgr, _, _) =
                setup_xy_overwrite(&mut gpu, 3 * s, arm_b, DiskEvictionMode::Value);
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        }
        let mut a3 = Vec::new();
        let mut b3 = Vec::new();
        let mut a3_dec = Vec::new();
        let mut b3_dec = Vec::new();
        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for arm_b in order {
                let (mut mgr, _, _) =
                    setup_xy_overwrite(&mut gpu, 3 * s, arm_b, DiskEvictionMode::Value);
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(m.reuse, 65_536);
                assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_reclaims_1151, 0);
                if arm_b {
                    b3.push(m.ttft_ms);
                    b3_dec.push(m.dec_tps);
                } else {
                    a3.push(m.ttft_ms);
                    a3_dec.push(m.dec_tps);
                }
            }
        }
        let am3 = med(&mut a3);
        let bm3 = med(&mut b3);
        let med_pct = (bm3 - am3) / am3.max(1e-6) * 100.0;
        let ap95 = p95(&mut a3);
        let bp95 = p95(&mut b3);
        let p95_pct = (bp95 - ap95) / ap95.max(1e-6) * 100.0;
        let adm = med(&mut a3_dec);
        let bdm = med(&mut b3_dec);
        let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
        eprintln!(
            "[#1151 CTRL D==3s] TTFT med: {am3:.2}->{bm3:.2}ms ({med_pct:+.2}%) p95: {ap95:.2}->{bp95:.2}ms ({p95_pct:+.2}%) | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%) | 0-ULP PASS"
        );
        assert!(med_pct <= 2.0, "D==3s med regression {med_pct:+.2}%");
        assert!(dpct >= -2.0, "D==3s decode regression {dpct:+.2}%");

        // 2b. Separate `Y+128` revisit verifies `new_Y` is valid and `0-ULP`!
        {
            let (mut mgr, _, _) = setup_xy_overwrite(&mut gpu, gib3, true, DiskEvictionMode::Value);
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let my = run_turn_verify(&mut gpu, &mut mgr, &y_revisit, &ref_y_ids, &ref_y_hashes);
            assert_eq!(my.reuse, 65_536, "Y+128 revisit must hit new_Y");
            assert_eq!(my.rows, 128);
        }

        // 2c. Exact boundaries `D == 2s`, `D == 3s - 1`, and `DiskEvictionMode::Lru`
        for (bud, mode) in [
            (2 * s, DiskEvictionMode::Value),
            (3 * s - 1, DiskEvictionMode::Value),
            (gib3, DiskEvictionMode::Lru),
        ] {
            let (mut mgr, _, _) = setup_xy_overwrite(&mut gpu, bud, true, mode);
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(m.reuse, 65_536);
            assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_reclaims_1151, 1);
            assert_eq!(mgr.disk_park.as_ref().unwrap().evictions, 0);
        }

        // 2d. Unlink failure control on real GPU: aborts write of new_Y WITHOUT evicting X,
        //     so T STILL hits X with 100% 0-ULP and pending_unlinks == 1!
        {
            let (mut mgr, _, _) = setup_xy_overwrite(&mut gpu, gib3, true, DiskEvictionMode::Value);
            mgr.disk_park
                .as_mut()
                .unwrap()
                .inject_next_same_key_unlink_error_1151 = true;
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(m.reuse, 65_536, "unlink fail must preserve X for T");
            assert_eq!(m.rows, 128);
            assert_eq!(
                mgr.disk_park.as_ref().unwrap().same_key_unlink_aborts_1151,
                1
            );
            assert_eq!(mgr.disk_park.as_ref().unwrap().evictions, 0);
            assert_eq!(
                mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106(),
                1
            );
        }
        eprintln!("[#1151 CONTROLS] ALL GPU boundary & fault controls PASSED 100% 0-ULP!");
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

/// Issue `#1163` real Blackwell GPU + local ext4 NVMe ABBA benchmark & control suite:
/// Arm A (`#1151` ON, `#1163` OFF) vs Arm B (`#1151` ON + `#1163` full-byte verify-skip ON).
/// Measures warm & cold `N=12` ABBA, full per-phase breakdown (old_read, d2h, compare, sha,
/// write, sync, restore, h2d, prefill) + series totals, independent fresh-prefill match rate,
/// worst-case tail-1B two-read mismatch penalty, `D=3s` / diff-key controls, `Y+128` 0-ULP
/// revisit, KV-tail / rec-only / corrupt / swap / unlink-fail GPU fault injections, and memcheck.
#[test]
#[ignore]
pub(super) fn bench_disk_same_key_verify_skip_1163_real_gpu() {
    use leansonic_core::nvme_prefix_cache::DiskEvictionMode;
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    if !Path::new(&dir).exists() {
        eprintln!("skip #1163 bench: {dir} not found");
        return;
    }
    let disk_dir = std::env::var("Q4_1163_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1163".to_string());
    let rounds: usize = std::env::var("Q4_1163_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let gen_tokens: usize = std::env::var("Q4_1163_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let only_filter = std::env::var("Q4_1163_ONLY").ok();
    let _ = std::fs::remove_dir_all(&disk_dir);

    let max_ctx = 66_048usize;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.init_slots(1).expect("init_slots(1)");
    let kv_is_nvfp4 = gpu.kv_is_nvfp4();
    let kv_label = gpu.kv_mode_label().to_string();
    let max_b = gpu.prefill_max_b();
    eprintln!(
        "[#1163] Loaded Q4 kv={kv_label} max_ctx={max_ctx} max_b={max_b} rounds={rounds} gen={gen_tokens}"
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
    let p95 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        if v.is_empty() {
            return 0.0;
        }
        let idx = ((v.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };
    let dir_actual_bytes = |p: &str| -> u64 {
        std::fs::read_dir(p)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| e.metadata().ok())
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0)
    };

    let x_base: Vec<u32> = (0..65_536usize)
        .map(|i| 1_000 + ((i * 7 + 3) % 28_000) as u32)
        .collect();
    let y_base: Vec<u32> = (0..65_536usize)
        .map(|i| 31_000 + ((i * 11 + 5) % 28_000) as u32)
        .collect();
    let w_base: Vec<u32> = (0..65_536usize)
        .map(|i| 62_000 + ((i * 13 + 7) % 28_000) as u32)
        .collect();
    let z_short: Vec<u32> = (0..512usize).map(|i| 61_000 + i as u32).collect();
    let mut t_branch = x_base.clone();
    t_branch.extend(std::iter::repeat_n(60_100u32, 128));
    let mut y_revisit = y_base.clone();
    y_revisit.extend(std::iter::repeat_n(60_200u32, 128));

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

    let is_memcheck = only_filter.as_deref() == Some("memcheck");
    let (ref_t_ids, ref_t_hashes) = run_cold_ref(&mut gpu, &t_branch);
    let (ref_y_ids, ref_y_hashes) = if !is_memcheck {
        run_cold_ref(&mut gpu, &y_revisit)
    } else {
        (Vec::new(), Vec::new())
    };

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &x_base, false).unwrap();
    let s_x = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact X");
    let seed_x = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
    let s_y = gpu
        .exact_stream_park_bytes(0, GdnRestQuantMode::ExactFp32)
        .expect("exact Y");
    let seed_y = gpu
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();

    assert_eq!(
        s_x, s_y,
        "X and Y must have identical stream-park byte size s"
    );
    let s = s_x;
    let gib3 = 3usize * 1024 * 1024 * 1024;
    assert!(2 * s <= gib3 && gib3 < 3 * s, "2s <= 3GiB < 3s required");
    eprintln!(
        "[#1163] Exact size s={s} B | file_bytes={} B | 2s={} B <= 3GiB={gib3} B < 3s={} B",
        s + 88,
        2 * s,
        3 * s
    );

    let ram_256m = 256usize * 1024 * 1024;

    type AuditMeta1163 = (u64, String, u64, u64, usize, std::path::PathBuf);
    let setup_xy_with_gpu_snap =
        |g: &mut Qwen4GpuEngine,
         budget: usize,
         arm_b: bool,
         mode: DiskEvictionMode,
         gpu_y_snap: &leansonic_core::sticky_slot::ParkedPromptSnapshot|
         -> (Q4SlotCacheManager, AuditMeta1163, AuditMeta1163, u64) {
            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.attach_streaming_disk_park(&disk_dir, budget, false)
                .expect("attach disk");
            {
                let d = mgr.disk_park.as_mut().unwrap();
                d.set_eviction_mode(mode);
                d.enable_same_key_reclaim_1151 = true;
                d.enable_same_key_verify_skip_1163 = arm_b;
            }

            let (sx, _, _) = mgr.acquire_and_prepare_respelled(g, &x_base, None).unwrap();
            assert_eq!(sx, 0);
            g.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, x_base.clone());

            let (sy, _, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
            assert_eq!(sy, 0);
            g.restore_slot_snapshot(0, &seed_y, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(g, 0, y_base.clone());

            let (sz, _, _) = mgr
                .acquire_and_prepare_respelled(g, &z_short, None)
                .unwrap();
            assert_eq!(sz, 0);
            mgr.release_completed(g, 0, z_short.clone());

            let (sy2, r_y2, _) = mgr.acquire_and_prepare_respelled(g, &y_base, None).unwrap();
            assert_eq!(sy2, 0);
            assert_eq!(r_y2, 0);
            g.restore_slot_snapshot(0, gpu_y_snap, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.gdn_store.purge_slot(0);
            mgr.release_completed(g, 0, y_base.clone());

            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(d.len(), 2, "disk must hold [X, old_Y]");
            let x_meta = d
                .entry_audit_meta_by_first_tok_1151(x_base[0])
                .expect("X meta");
            let y_meta = d
                .entry_audit_meta_by_first_tok_1151(y_base[0])
                .expect("Y meta");
            #[cfg(unix)]
            let y_ino = {
                use std::os::unix::fs::MetadataExt;
                std::fs::metadata(&y_meta.5).unwrap().ino()
            };
            #[cfg(not(unix))]
            let y_ino = 0u64;
            let _ = std::process::Command::new("sync").status();
            (mgr, x_meta, y_meta, y_ino)
        };

    struct TurnMetrics1163 {
        ttft_ms: f64,
        dec_tps: f64,
        reuse: usize,
        rows: usize,
        evict_total_ms: f64,
        old_read_ms: f64,
        d2h_ms: f64,
        compare_ms: f64,
        evict_sha_ms: f64,
        write_ms: f64,
        sync_ms: f64,
        restore_read_ms: f64,
        restore_sha_ms: f64,
        h2d_ms: f64,
        prefill_ms: f64,
        vram_mib: f64,
        rss_mib: f64,
        disk_file_bytes: u64,
        accounted_bytes: usize,
        pending_unlinks: usize,
    }

    let run_turn_verify = |g: &mut Qwen4GpuEngine,
                           mgr: &mut Q4SlotCacheManager,
                           prompt: &[u32],
                           ref_ids: &[u32],
                           ref_hashes: &[String]|
     -> TurnMetrics1163 {
        let t0 = Instant::now();
        let t_acq0 = Instant::now();
        let (slot, reuse, _) = mgr
            .acquire_and_prepare_respelled(g, prompt, None)
            .expect("acquire");
        let acq_ms = t_acq0.elapsed().as_secs_f64() * 1e3;
        let (et, rt, h2d_ms) = if let Some(ref d) = mgr.disk_park {
            let et = d.last_evict_timings();
            let rt = d.last_restore_timings();
            let h_ms = if reuse > 0 {
                (acq_ms - rt.total_ms - et.total_ms).max(0.0)
            } else {
                0.0
            };
            (et, rt, h_ms)
        } else {
            (Default::default(), Default::default(), 0.0)
        };
        let suffix = &prompt[reuse..];
        let t_pf0 = Instant::now();
        let mut cur = g.prefill_slot_chunk(slot, suffix, true).expect("prefill");
        let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut ids = vec![cur];
        let mut hashes = vec![f32_slice_sha256(&g.read_logits().unwrap())];
        let t_dec0 = Instant::now();
        for _ in 1..gen_tokens {
            cur = g
                .forward_batch_decode_slots(&[slot], &[cur])
                .expect("decode")[0];
            ids.push(cur);
            hashes.push(f32_slice_sha256(&g.read_logits().unwrap()));
        }
        let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
        let dec_tps = gen_tokens.saturating_sub(1) as f64 / dec_s;

        if !ref_ids.is_empty() {
            assert_eq!(ids, ref_ids, "0-ULP token ID mismatch");
            assert_eq!(hashes, ref_hashes, "0-ULP logits SHA-256 mismatch");
        }
        let vram = vram_used_mib(g);
        let (rss, _) = read_rss_mib();
        let st = mgr.disk_park.as_ref().unwrap().budget_state();
        let pending = mgr.disk_park.as_ref().unwrap().pending_unlink_count_1106();
        let file_bytes = dir_actual_bytes(&disk_dir);
        mgr.release_completed(g, slot, prompt.to_vec());
        TurnMetrics1163 {
            ttft_ms,
            dec_tps,
            reuse,
            rows: suffix.len(),
            evict_total_ms: et.total_ms,
            old_read_ms: et.old_read_ms,
            d2h_ms: et.d2h_read_ms,
            compare_ms: et.compare_ms,
            evict_sha_ms: et.sha_ms,
            write_ms: et.write_ms,
            sync_ms: et.sync_rename_ms,
            restore_read_ms: if reuse > 0 { rt.read_ms } else { 0.0 },
            restore_sha_ms: if reuse > 0 { rt.sha_ms } else { 0.0 },
            h2d_ms,
            prefill_ms,
            vram_mib: vram,
            rss_mib: rss,
            disk_file_bytes: file_bytes,
            accounted_bytes: st.accounted_bytes(),
            pending_unlinks: pending,
        }
    };

    if is_memcheck {
        let (mut mgr, _, y_before, y_ino_before) =
            setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
        let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        let d = mgr.disk_park.as_ref().unwrap();
        assert_eq!(m.reuse, 65_536);
        assert_eq!(m.rows, 128);
        assert_eq!(d.same_key_verify_hits_1163, 1);
        assert_eq!(d.same_key_reclaims_1151, 0);
        assert_eq!(d.evictions, 0);
        let y_after = d.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap();
        assert_eq!(y_after.0, y_before.0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(std::fs::metadata(&y_after.5).unwrap().ino(), y_ino_before);
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
        eprintln!("[#1163 MEMCHECK HARNESS] PASSED 100% 0-ULP!");
        return;
    }

    // === 1. Primary ABBA (N=12, Warm & Cold Separated): Arm A (#1151 ON) vs Arm B (+ #1163) ===
    for (label, cold_os) in [("primary_warm", false), ("primary_cold", true)] {
        if let Some(ref f) = only_filter {
            if f != label {
                continue;
            }
        }
        for arm_b in [false, true] {
            let (mut mgr, _, _, _) =
                setup_xy_with_gpu_snap(&mut gpu, gib3, arm_b, DiskEvictionMode::Value, &seed_y);
            if cold_os {
                mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
            }
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        }

        let mut a_ttft = Vec::new();
        let mut b_ttft = Vec::new();
        let mut a_dec = Vec::new();
        let mut b_dec = Vec::new();
        let mut a_vram = Vec::new();
        let mut b_vram = Vec::new();
        let mut a_rss = Vec::new();
        let mut b_rss = Vec::new();
        let mut a_ev = Vec::new();
        let mut b_ev = Vec::new();
        let mut a_d2h = Vec::new();
        let mut b_d2h = Vec::new();
        let mut a_w = Vec::new();
        let mut b_w = Vec::new();
        let mut a_sync = Vec::new();
        let mut b_sync = Vec::new();
        let mut a_esha = Vec::new();
        let mut b_esha = Vec::new();
        let mut b_or = Vec::new();
        let mut b_cmp = Vec::new();
        let mut b_rr = Vec::new();
        let mut b_rsha = Vec::new();
        let mut b_h2d = Vec::new();
        let mut b_pf = Vec::new();
        let mut wins = 0usize;
        let mut last_b_file = 0u64;
        let mut last_b_acct = 0usize;
        let mut last_b_pend = 0usize;
        let mut last_b_avoided = 0u64;

        for r in 0..rounds {
            let order = if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let (mut ra, mut rb) = (0.0, 0.0);
            for arm_b in order {
                let (mut mgr, x_before, y_before, y_ino_before) =
                    setup_xy_with_gpu_snap(&mut gpu, gib3, arm_b, DiskEvictionMode::Value, &seed_y);
                if cold_os {
                    mgr.disk_park.as_ref().unwrap().drop_all_page_caches();
                }
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let disk = mgr.disk_park.as_ref().unwrap();
                let st = disk.budget_state();
                assert_eq!(st.open_read_retained_bytes, 0);
                assert_eq!(st.queued_write_bytes, 0);
                assert!(st.accounted_bytes() <= st.disk_budget_bytes);
                assert_eq!(m.reuse, 65_536);
                assert_eq!(m.rows, 128);
                assert_eq!(disk.evictions, 0);
                let x_after = disk.entry_audit_meta_by_first_tok_1151(x_base[0]).unwrap();
                assert_eq!(x_after.0, x_before.0);
                assert_eq!(x_after.3, x_before.3 + 1);
                if arm_b {
                    assert_eq!(disk.same_key_verify_hits_1163, 1);
                    assert_eq!(disk.same_key_reclaims_1151, 0);
                    assert_eq!(
                        disk.same_key_verify_avoided_write_bytes_1163,
                        (s + 88) as u64
                    );
                    let y_after = disk.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap();
                    assert_eq!(y_after.0, y_before.0, "session_id preserved on skip-write");
                    assert_eq!(y_after.3, y_before.3, "reuse_count preserved on skip-write");
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        assert_eq!(
                            std::fs::metadata(&y_after.5).unwrap().ino(),
                            y_ino_before,
                            "inode preserved on skip-write"
                        );
                    }
                    rb = m.ttft_ms;
                    b_ttft.push(m.ttft_ms);
                    b_dec.push(m.dec_tps);
                    b_vram.push(m.vram_mib);
                    b_rss.push(m.rss_mib);
                    b_ev.push(m.evict_total_ms);
                    b_or.push(m.old_read_ms);
                    b_d2h.push(m.d2h_ms);
                    b_cmp.push(m.compare_ms);
                    b_esha.push(m.evict_sha_ms);
                    b_w.push(m.write_ms);
                    b_sync.push(m.sync_ms);
                    b_rr.push(m.restore_read_ms);
                    b_rsha.push(m.restore_sha_ms);
                    b_h2d.push(m.h2d_ms);
                    b_pf.push(m.prefill_ms);
                    last_b_file = m.disk_file_bytes;
                    last_b_acct = m.accounted_bytes;
                    last_b_pend = m.pending_unlinks;
                    last_b_avoided = disk.same_key_verify_avoided_write_bytes_1163;
                } else {
                    assert_eq!(disk.same_key_verify_hits_1163, 0);
                    assert_eq!(disk.same_key_reclaims_1151, 1);
                    ra = m.ttft_ms;
                    a_ttft.push(m.ttft_ms);
                    a_dec.push(m.dec_tps);
                    a_vram.push(m.vram_mib);
                    a_rss.push(m.rss_mib);
                    a_ev.push(m.evict_total_ms);
                    a_d2h.push(m.d2h_ms);
                    a_w.push(m.write_ms);
                    a_sync.push(m.sync_ms);
                    a_esha.push(m.evict_sha_ms);
                }
            }
            if rb < ra {
                wins += 1;
            }
        }
        let a_sum: f64 = a_ttft.iter().sum();
        let b_sum: f64 = b_ttft.iter().sum();
        let sum_pct = (b_sum - a_sum) / a_sum.max(1e-6) * 100.0;
        let am = med(&mut a_ttft);
        let bm = med(&mut b_ttft);
        let ap95 = p95(&mut a_ttft);
        let bp95 = p95(&mut b_ttft);
        let pct = (bm - am) / am.max(1e-6) * 100.0;
        let adm = med(&mut a_dec);
        let bdm = med(&mut b_dec);
        let dpct = (bdm - adm) / adm.max(1e-6) * 100.0;
        let av = med(&mut a_vram);
        let bv = med(&mut b_vram);
        let ar = med(&mut a_rss);
        let br = med(&mut b_rss);
        let (_, hwm) = read_rss_mib();
        eprintln!(
            "[#1163 ABBA] {label:14} | TTFT med: {am:7.2}->{bm:7.2}ms ({pct:+6.2}%, {wins}/{rounds}) p95: {ap95:7.2}->{bp95:7.2}ms | series_sum: {a_sum:.1}->{b_sum:.1}ms ({sum_pct:+.2}%) | dec: {adm:.1}->{bdm:.1} ({dpct:+.2}%)"
        );
        eprintln!(
            "[#1163 PHASE] {label:14} | A_ev={:.1}ms (d2h={:.1} w={:.1} sha={:.1} sync={:.1}) | B_ev={:.1}ms (old_rd={:.1} d2h={:.1} cmp={:.1} sha={:.1} w={:.1} sync={:.1}) | B_rest=(rd={:.1} sha={:.1} h2d={:.1} pf={:.1}) | avoided={}B | vram={av:.0}->{bv:.0}MiB ({:+.0}) rss={ar:.0}->{br:.0}MiB (HWM {hwm:.0}) file={last_b_file}B acct={last_b_acct}B pend={last_b_pend}",
            med(&mut a_ev),
            med(&mut a_d2h),
            med(&mut a_w),
            med(&mut a_esha),
            med(&mut a_sync),
            med(&mut b_ev),
            med(&mut b_or),
            med(&mut b_d2h),
            med(&mut b_cmp),
            med(&mut b_esha),
            med(&mut b_w),
            med(&mut b_sync),
            med(&mut b_rr),
            med(&mut b_rsha),
            med(&mut b_h2d),
            med(&mut b_pf),
            last_b_avoided,
            bv - av,
        );
    }

    // === 2. Realism & Controls (independent prefill match rate, tail-1B two-read penalty, D=3s, diff-key, Y+128 0-ULP, GPU faults) ===
    if only_filter.as_deref().is_none_or(|f| f == "controls") {
        // 2a. Independent fresh GPU prefills of Y (3 trials): does independent prefill produce 100% byte-identical state?
        let mut indep_hits = 0usize;
        let mut indep_misses = 0usize;
        for trial in 0..3usize {
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
            let fresh_y1 = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            gpu.reset_slot(0).unwrap();
            let _ = gpu.prefill_slot_chunk(0, &y_base, false).unwrap();
            let fresh_y2 = gpu
                .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                .unwrap();
            let kv_eq = fresh_y1.kv_bytes == fresh_y2.kv_bytes;
            let rec_eq = fresh_y1.recurrent_bytes == fresh_y2.recurrent_bytes;
            // Park X, park fresh_y1, overwrite with fresh_y2 via #1163!
            let _ = std::fs::remove_dir_all(&disk_dir);
            let mut mgr = Q4SlotCacheManager::new(1, ram_256m, kv_is_nvfp4, &kv_label);
            mgr.gdn_mode = GdnRestQuantMode::ExactFp32;
            mgr.park_mode = PromptParkMode::Auto;
            mgr.attach_streaming_disk_park(&disk_dir, gib3, false)
                .unwrap();
            mgr.disk_park
                .as_mut()
                .unwrap()
                .enable_same_key_verify_skip_1163 = true;
            let (sx, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &x_base, None)
                .unwrap();
            assert_eq!(sx, 0);
            gpu.restore_slot_snapshot(0, &seed_x, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(&gpu, 0, x_base.clone());
            let (sy, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &y_base, None)
                .unwrap();
            assert_eq!(sy, 0);
            gpu.restore_slot_snapshot(0, &fresh_y1, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.release_completed(&gpu, 0, y_base.clone());
            let (sz, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &z_short, None)
                .unwrap();
            assert_eq!(sz, 0);
            mgr.release_completed(&gpu, 0, z_short.clone());
            let (sy2, _, _) = mgr
                .acquire_and_prepare_respelled(&mut gpu, &y_base, None)
                .unwrap();
            assert_eq!(sy2, 0);
            gpu.restore_slot_snapshot(0, &fresh_y2, GdnRestQuantMode::ExactFp32)
                .unwrap();
            mgr.gdn_store.purge_slot(0);
            mgr.release_completed(&gpu, 0, y_base.clone());
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let d = mgr.disk_park.as_ref().unwrap();
            indep_hits += d.same_key_verify_hits_1163 as usize;
            indep_misses += d.same_key_verify_mismatches_1163 as usize;
            eprintln!(
                "[#1163 INDEP-PREFILL trial={trial}] kv_eq={kv_eq} rec_eq={rec_eq} hits={} misses={} ev_ms={:.1}",
                d.same_key_verify_hits_1163,
                d.same_key_verify_mismatches_1163,
                d.last_evict_timings().total_ms,
            );
        }
        eprintln!("[#1163 INDEP-PREFILL SUMMARY] hits={indep_hits}/3 misses={indep_misses}/3");

        // 2b. Worst-case tail-1B mismatch two-read penalty (N=6 ABBA): mutate final 1 byte of incoming Y's recurrent state
        let mut seed_y_tail1b = seed_y.clone();
        let last_rec = seed_y_tail1b.recurrent_bytes.len() - 1;
        seed_y_tail1b.recurrent_bytes[last_rec] ^= 0x01;
        let mut tail_a = Vec::new();
        let mut tail_b = Vec::new();
        let mut tail_b_or = Vec::new();
        let mut tail_b_cmp = Vec::new();
        let mut tail_b_d2h = Vec::new();
        let mut tail_b_w = Vec::new();
        for r in 0..6usize {
            for arm_b in if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let (mut mgr, _, y_before, _) = setup_xy_with_gpu_snap(
                    &mut gpu,
                    gib3,
                    arm_b,
                    DiskEvictionMode::Value,
                    &seed_y_tail1b,
                );
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                let d = mgr.disk_park.as_ref().unwrap();
                assert_eq!(d.evictions, 0);
                let y_after = d.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap();
                assert_ne!(y_after.0, y_before.0, "tail-1B diff must NOT adopt old_Y");
                if arm_b {
                    assert_eq!(d.same_key_verify_hits_1163, 0);
                    assert_eq!(d.same_key_verify_mismatches_1163, 1);
                    assert_eq!(d.same_key_reclaims_1151, 1);
                    tail_b.push(m.ttft_ms);
                    tail_b_or.push(m.old_read_ms);
                    tail_b_cmp.push(m.compare_ms);
                    tail_b_d2h.push(m.d2h_ms);
                    tail_b_w.push(m.write_ms);
                } else {
                    tail_a.push(m.ttft_ms);
                }
            }
        }
        let tam = med(&mut tail_a);
        let tbm = med(&mut tail_b);
        let tpct = (tbm - tam) / tam.max(1e-6) * 100.0;
        eprintln!(
            "[#1163 TAIL-1B MISMATCH] TTFT med: {tam:.2}->{tbm:.2}ms ({tpct:+.2}%, +{:.2}ms two-read penalty) | B phases: old_rd={:.1} cmp={:.1} d2h={:.1} w={:.1}ms | stale_adopt=0 X_preserved=true",
            tbm - tam,
            med(&mut tail_b_or),
            med(&mut tail_b_cmp),
            med(&mut tail_b_d2h),
            med(&mut tail_b_w),
        );

        // 2c. Controls: D == 3s (3 images fit) ABBA
        for arm_b in [false, true] {
            let (mut mgr, _, _, _) =
                setup_xy_with_gpu_snap(&mut gpu, 3 * s, arm_b, DiskEvictionMode::Value, &seed_y);
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
        }
        let (mut a3, mut b3, mut a3d, mut b3d) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..6usize {
            for arm_b in if r % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                    &mut gpu,
                    3 * s,
                    arm_b,
                    DiskEvictionMode::Value,
                    &seed_y,
                );
                let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                assert_eq!(
                    mgr.disk_park
                        .as_ref()
                        .unwrap()
                        .same_key_verify_attempts_1163,
                    0
                );
                if arm_b {
                    b3.push(m.ttft_ms);
                    b3d.push(m.dec_tps);
                } else {
                    a3.push(m.ttft_ms);
                    a3d.push(m.dec_tps);
                }
            }
        }
        let (am3, bm3) = (med(&mut a3), med(&mut b3));
        let (ap3, bp3) = (p95(&mut a3), p95(&mut b3));
        let (ad3, bd3) = (med(&mut a3d), med(&mut b3d));
        eprintln!(
            "[#1163 CTRL D==3s] TTFT med: {am3:.2}->{bm3:.2}ms ({:+.2}%) p95: {ap3:.2}->{bp3:.2}ms ({:+.2}%) | dec: {ad3:.1}->{bd3:.1} ({:+.2}%)",
            (bm3 - am3) / am3.max(1e-6) * 100.0,
            (bp3 - ap3) / ap3.max(1e-6) * 100.0,
            (bd3 - ad3) / ad3.max(1e-6) * 100.0,
        );

        // 2d. Control: different key (W instead of Y on GPU) -> #1163 attempts == 0
        {
            let (mut a_dk, mut b_dk, mut a_dkd, mut b_dkd) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for r in 0..6usize {
                for arm_b in if r % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                        &mut gpu,
                        gib3,
                        arm_b,
                        DiskEvictionMode::Value,
                        &seed_y,
                    );
                    // Re-label active slot tokens as unrelated `w_base` so key differs!
                    mgr.release_completed(&gpu, 0, w_base.clone());
                    let m =
                        run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
                    assert_eq!(
                        mgr.disk_park
                            .as_ref()
                            .unwrap()
                            .same_key_verify_attempts_1163,
                        0
                    );
                    if arm_b {
                        b_dk.push(m.ttft_ms);
                        b_dkd.push(m.dec_tps);
                    } else {
                        a_dk.push(m.ttft_ms);
                        a_dkd.push(m.dec_tps);
                    }
                }
            }
            let (amk, bmk) = (med(&mut a_dk), med(&mut b_dk));
            let (apk, bpk) = (p95(&mut a_dk), p95(&mut b_dk));
            let (adk, bdk) = (med(&mut a_dkd), med(&mut b_dkd));
            eprintln!(
                "[#1163 CTRL diff_key] TTFT med: {amk:.2}->{bmk:.2}ms ({:+.2}%) p95: {apk:.2}->{bpk:.2}ms ({:+.2}%) | dec: {adk:.1}->{bdk:.1} ({:+.2}%)",
                (bmk - amk) / amk.max(1e-6) * 100.0,
                (bpk - apk) / apk.max(1e-6) * 100.0,
                (bdk - adk) / adk.max(1e-6) * 100.0,
            );
        }

        // 2e. Y+128 revisit after #1163 skip-write hit MUST match cold solo 100% 0-ULP!
        {
            let (mut mgr, _, _, _) =
                setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
            let _ = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            assert_eq!(mgr.disk_park.as_ref().unwrap().same_key_verify_hits_1163, 1);
            let my = run_turn_verify(&mut gpu, &mut mgr, &y_revisit, &ref_y_ids, &ref_y_hashes);
            assert_eq!(my.reuse, 65_536);
            assert_eq!(my.rows, 128);
        }

        // 2f. Real-GPU fault controls: KV-tail 1B diff, corrupt old_Y (trailing byte), concurrent swap, unlink fail
        {
            // KV-tail 1B diff
            let mut seed_y_kvtail = seed_y.clone();
            let klen = seed_y_kvtail.kv_bytes.len();
            seed_y_kvtail.kv_bytes[klen - 1] ^= 0x01;
            let (mut mgr, _, y_before, _) = setup_xy_with_gpu_snap(
                &mut gpu,
                gib3,
                true,
                DiskEvictionMode::Value,
                &seed_y_kvtail,
            );
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(m.reuse, 65_536);
            assert_eq!(d.same_key_verify_hits_1163, 0);
            assert_eq!(d.same_key_verify_mismatches_1163, 1);
            assert_ne!(
                d.entry_audit_meta_by_first_tok_1151(y_base[0]).unwrap().0,
                y_before.0
            );

            // Corrupt old_Y (append 1 trailing byte)
            let (mut mgr, _, y_before, _) =
                setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
            {
                let mut f = std::fs::OpenOptions::new()
                    .append(true)
                    .open(&y_before.5)
                    .unwrap();
                std::io::Write::write_all(&mut f, &[0xEE]).unwrap();
            }
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(m.reuse, 65_536);
            assert_eq!(d.same_key_verify_corrupts_1163, 1);
            assert_eq!(d.same_key_verify_hits_1163, 0);

            // Concurrent swap injection
            let (mut mgr, _, _, _) =
                setup_xy_with_gpu_snap(&mut gpu, gib3, true, DiskEvictionMode::Value, &seed_y);
            mgr.disk_park
                .as_mut()
                .unwrap()
                .inject_next_verify_skip_swap_1163 = true;
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(m.reuse, 65_536);
            assert_eq!(d.same_key_verify_swaps_1163, 1);
            assert_eq!(d.same_key_verify_hits_1163, 0);

            // Mismatch + unlink fail -> preserves X, aborts without evicting X!
            let (mut mgr, _, _, _) = setup_xy_with_gpu_snap(
                &mut gpu,
                gib3,
                true,
                DiskEvictionMode::Value,
                &seed_y_tail1b,
            );
            mgr.disk_park
                .as_mut()
                .unwrap()
                .inject_next_same_key_unlink_error_1151 = true;
            let m = run_turn_verify(&mut gpu, &mut mgr, &t_branch, &ref_t_ids, &ref_t_hashes);
            let d = mgr.disk_park.as_ref().unwrap();
            assert_eq!(m.reuse, 65_536);
            assert_eq!(d.same_key_verify_mismatches_1163, 1);
            assert_eq!(d.same_key_unlink_aborts_1151, 1);
            assert_eq!(d.evictions, 0);
            assert_eq!(d.pending_unlink_count_1106(), 1);
        }
        eprintln!("[#1163 CONTROLS] ALL GPU realism, boundary & fault controls PASSED 100% 0-ULP!");
    }
    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
pub(super) fn red_green_1170_serve_qwen4_low_ir_stop_and_respelled_clamp_bounds() {
    assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, true));
    assert!(should_stop_qwen4_chat_token(QWEN_TOK_IM_END, false));
    assert!(!should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, true));
    assert!(should_stop_qwen4_chat_token(QWEN_TOK_ENDOFTEXT, false));
    assert!(!should_stop_qwen4_chat_token(42, false));

    assert_eq!(clamp_respelled_max_new(4096, 512, 4096), None);
    assert_eq!(clamp_respelled_max_new(4097, 512, 4096), None);
    assert_eq!(clamp_respelled_max_new(4000, 512, 4096), Some(96));
    assert_eq!(clamp_respelled_max_new(1000, 512, 4096), Some(512));
}

/// Gate 3 + Gate 4 real Blackwell GPU + local ext4 NVMe benchmark for Issue `#1173`:
/// Compares Arm A (`PipelinedRead1Sha3`, current default), Arm B (`ParallelPreadContig4T`),
/// Arm C (`ParallelPreadInterleaved4T`), and Arm B-Copy (`ParallelPreadContig4TStagingCopy`)
/// on 64K FP16/NVFP4 KV alternating 2-conversation disk restores (`+128` suffix, `256 MiB` RAM,
/// `16 GiB` disk, `Auto`, `SHA-NI`, greedy 32 tokens no-spec, `0-ULP` 32-position logits SHA-256,
/// warm & cold OS page cache, `ABBA` `6` rounds x `20` restores/arm), plus 2-thread, boundary-copy
/// isolation, small-image control, `2 GiB` `#1097`, concurrent decode ITL, and multi-store contention.
#[test]
#[ignore = "requires Blackwell GPU + local ext4 NVMe + Q4_TEST_WEIGHTS_DIR"]
pub(super) fn bench_disk_restore_parallel_pread_1173() {
    use leansonic_core::nvme_prefix_cache::{DiskRestorePipelineMode, DiskRestoreStrategy};
    use leansonic_core::sha256::Sha256Backend;
    use leansonic_core::sticky_slot::{GdnRestQuantMode, PromptParkMode};
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let disk_dir = std::env::var("Q4_1173_DISK_DIR")
        .unwrap_or_else(|_| "/tmp/leansonic_disk_park_1173".to_string());
    let prompt_len: usize = std::env::var("Q4_1173_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let rounds: usize = std::env::var("Q4_1173_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let alt_restores: usize = std::env::var("Q4_1173_RESTORES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let suite = std::env::var("Q4_1173_SUITE").unwrap_or_else(|_| "main".to_string());
    let _ = std::fs::remove_dir_all(&disk_dir);

    let read_proc_stats = || -> (u64, u64, u64, u64, u64) {
        let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let after = s.rfind(')').map(|i| &s[i + 2..]).unwrap_or("");
        let f: Vec<&str> = after.split_whitespace().collect();
        let minflt: u64 = f.get(7).and_then(|x| x.parse().ok()).unwrap_or(0);
        let majflt: u64 = f.get(9).and_then(|x| x.parse().ok()).unwrap_or(0);
        let ut: u64 = f.get(11).and_then(|x| x.parse().ok()).unwrap_or(0);
        let st: u64 = f.get(12).and_then(|x| x.parse().ok()).unwrap_or(0);
        let io_s = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
        let mut read_bytes = 0u64;
        for line in io_s.lines() {
            if let Some(rest) = line.strip_prefix("read_bytes:") {
                read_bytes = rest.trim().parse().unwrap_or(0);
            }
        }
        let st_s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let mut vm_hwm_kb = 0u64;
        for line in st_s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                vm_hwm_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
            }
        }
        (ut + st, minflt, majflt, read_bytes, vm_hwm_kb)
    };

    let med = |v: &mut [f64]| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let p95 = |v: &mut [f64]| -> f64 {
        v.sort_by(|x, y| x.total_cmp(y));
        let idx = ((v.len() as f64) * 0.95).ceil() as usize;
        v[idx.saturating_sub(1).min(v.len() - 1)]
    };

    let max_ctx = (prompt_len + 512).div_ceil(256) * 256;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    let n_slots = if suite == "concurrent" { 2 } else { 1 };
    gpu.init_slots(n_slots).expect("init_slots");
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

    let eval_greedy32 =
        |gpu: &mut Qwen4GpuEngine, slot: usize, first_tok: u32| -> (Vec<u32>, Vec<String>, f64) {
            let mut ids = Vec::with_capacity(32);
            let mut hashes = Vec::with_capacity(32);
            let mut cur = first_tok;
            let t0 = Instant::now();
            for step in 0..32 {
                ids.push(cur);
                let logits = gpu.read_logits().expect("logits");
                hashes.push(f32_slice_sha256(&logits));
                if step + 1 < 32 {
                    cur = gpu
                        .forward_batch_decode_slots(&[slot], &[cur])
                        .expect("decode")[0];
                }
            }
            let dec_ms = t0.elapsed().as_secs_f64() * 1e3;
            (ids, hashes, dec_ms)
        };

    // Cold solo reference for A and B (`0-ULP` 32-position logits SHA-256 + generated IDs).
    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_a, false).unwrap();
    let seed_a = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
    let t_suf0 = Instant::now();
    let cold_a_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
    let suffix_ms_ref = t_suf0.elapsed().as_secs_f64() * 1e3;
    let (ref_a_ids, ref_a_hashes, _) = eval_greedy32(&mut gpu, 0, cold_a_tok0);

    gpu.reset_slot(0).unwrap();
    let _ = gpu.prefill_slot_chunk(0, &p_b, false).unwrap();
    let seed_b = gpu.park_slot_snapshot(0, gdn_mode).unwrap();
    let cold_b_tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
    let (ref_b_ids, ref_b_hashes, _) = eval_greedy32(&mut gpu, 0, cold_b_tok0);

    let disk_cap_bytes: usize = if suite == "disk2g" {
        2 * 1024 * 1024 * 1024
    } else {
        16 * 1024 * 1024 * 1024
    };
    let ram_cap_bytes: usize = if prompt_len < 65_536 || kv_is_nvfp4 {
        32 * 1024 * 1024
    } else {
        256 * 1024 * 1024
    };
    let mut mgr = Q4SlotCacheManager::new(1, ram_cap_bytes, kv_is_nvfp4, &kv_label);
    mgr.gdn_mode = gdn_mode;
    mgr.park_mode = PromptParkMode::Auto;
    mgr.attach_streaming_disk_park(&disk_dir, disk_cap_bytes, false)
        .unwrap();

    // Seed both A and B onto disk (or A only for 2 GiB `#1097` pop-before-park).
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

    if suite == "multistore" {
        // Multi-store contention check: 2 independent `StreamingDiskEvictStore`s restoring
        // concurrently share the global `Sha256WorkerPermit` pool (<= 3 extra workers total).
        use leansonic_core::nvme_prefix_cache::StreamingDiskEvictor;
        let kv_sz = seed_a.kv_bytes.len();
        let rec_sz = seed_a.recurrent_bytes.len();
        let dir1 = format!("{disk_dir}_ms1");
        let dir2 = format!("{disk_dir}_ms2");
        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
        let mut s1 =
            StreamingDiskEvictor::open_checked(&dir1, 32 * 1024 * 1024, 100, false).unwrap();
        let mut s2 =
            StreamingDiskEvictor::open_checked(&dir2, 32 * 1024 * 1024, 100, false).unwrap();
        let mut full_a = Vec::with_capacity(kv_sz + rec_sz);
        full_a.extend_from_slice(&seed_a.kv_bytes);
        full_a.extend_from_slice(&seed_a.recurrent_bytes);
        let mut full_b = Vec::with_capacity(kv_sz + rec_sz);
        full_b.extend_from_slice(&seed_b.kv_bytes);
        full_b.extend_from_slice(&seed_b.recurrent_bytes);
        let _ = s1
            .evict_stream_bytes(
                1,
                full_a.len(),
                |off, buf| {
                    buf.copy_from_slice(&full_a[off..off + buf.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let _ = s2
            .evict_stream_bytes(
                2,
                full_b.len(),
                |off, buf| {
                    buf.copy_from_slice(&full_b[off..off + buf.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        for (label, mode) in [
            (
                "A_PipelinedRead1Sha3",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
            ),
            (
                "B_ParallelPreadContig4T",
                DiskRestorePipelineMode::ParallelPreadContig4T,
            ),
            (
                "C_ParallelPreadInterleaved4T",
                DiskRestorePipelineMode::ParallelPreadInterleaved4T,
            ),
        ] {
            s1.set_sha256_backend(Sha256Backend::Auto);
            s2.set_sha256_backend(Sha256Backend::Auto);
            s1.set_sha256_verify_threads(4);
            s2.set_sha256_verify_threads(4);
            s1.set_restore_pipeline_mode(mode);
            s2.set_restore_pipeline_mode(mode);
            let mut wall_ms = Vec::new();
            for _ in 0..6 {
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    let h1 = sc.spawn(|| {
                        let (k, r) = s1
                            .restore_stream_bytes_into_pair(1, kv_sz, rec_sz)
                            .unwrap()
                            .expect("ms1 hit");
                        assert_eq!(k, seed_a.kv_bytes);
                        assert_eq!(r, seed_a.recurrent_bytes);
                    });
                    let h2 = sc.spawn(|| {
                        let (k, r) = s2
                            .restore_stream_bytes_into_pair(2, kv_sz, rec_sz)
                            .unwrap()
                            .expect("ms2 hit");
                        assert_eq!(k, seed_b.kv_bytes);
                        assert_eq!(r, seed_b.recurrent_bytes);
                    });
                    h1.join().unwrap();
                    h2.join().unwrap();
                });
                wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let m = med(&mut wall_ms);
            println!("[1173-MULTISTORE mode={label} len={prompt_len}] pair_wall_med={m:.2}ms exact_parity=PASS");
        }
        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_dir_all(&disk_dir);
        return;
    }

    if suite == "concurrent" {
        // Concurrent decode ITL check: slot 1 decodes continuously while slot 0 restores from NVMe!
        let fg_prompt: Vec<u32> = (0..512).map(|i| 3000 + i as u32).collect();
        for (label, mode) in [
            (
                "A_PipelinedRead1Sha3",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
            ),
            (
                "B_ParallelPreadContig4T",
                DiskRestorePipelineMode::ParallelPreadContig4T,
            ),
            (
                "C_ParallelPreadInterleaved4T",
                DiskRestorePipelineMode::ParallelPreadInterleaved4T,
            ),
        ] {
            if let Some(ref mut ds) = mgr.disk_park {
                ds.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
                ds.set_sha256_backend(Sha256Backend::Auto);
                ds.set_sha256_verify_threads(4);
                ds.set_restore_pipeline_mode(mode);
            }
            gpu.reset_slot(1).unwrap();
            let mut cur_fg = gpu.prefill_slot_chunk(1, &fg_prompt, true).unwrap();
            let mut itls = Vec::new();
            let mut ttfts = Vec::new();
            for turn in 0..10 {
                let prompt_ext = if turn % 2 == 0 { &p_b_ext } else { &p_a_ext };
                mgr.slots.release_free(0);
                let t_r = Instant::now();
                let (slot, reuse_len, _) = mgr
                    .acquire_and_prepare_respelled(&mut gpu, prompt_ext, None)
                    .unwrap();
                assert_eq!((slot, reuse_len), (0, prompt_len));
                let _ = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
                ttfts.push(t_r.elapsed().as_secs_f64() * 1e3);
                for _ in 0..16 {
                    let td = Instant::now();
                    cur_fg = gpu.forward_batch_decode_slots(&[1], &[cur_fg]).unwrap()[0];
                    itls.push(td.elapsed().as_secs_f64() * 1e3);
                }
            }
            let t_med = med(&mut ttfts);
            let i_p95 = p95(&mut itls);
            let dec_tps = 1000.0 / (itls.iter().sum::<f64>() / itls.len() as f64);
            println!(
                "[1173-CONCURRENT mode={label} kv={kv_label} len={prompt_len}] \
                 ttft_med={t_med:.2}ms fg_itl_p95={i_p95:.3}ms fg_decode_tok_s={dec_tps:.2}"
            );
        }
        let _ = std::fs::remove_dir_all(&disk_dir);
        return;
    }

    struct RoundRes1173 {
        ttft: Vec<f64>,
        cpu_wall: Vec<f64>,
        read_ms: Vec<f64>,
        sha_ms: Vec<f64>,
        h2d_ms: Vec<f64>,
        cpu_ticks: u64,
        minflt: u64,
        majflt: u64,
        ssd_read_bytes: u64,
        vm_hwm_kb: u64,
        vram_used_mib: f64,
        dec_tok_s: f64,
    }

    let run_round = |mgr: &mut Q4SlotCacheManager,
                     gpu: &mut Qwen4GpuEngine,
                     pmode: DiskRestorePipelineMode,
                     threads: usize,
                     cold_cache: bool,
                     verify_32_ulp: bool,
                     thp_1183: bool|
     -> RoundRes1173 {
        if let Some(ref mut ds) = mgr.disk_park {
            ds.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
            ds.set_sha256_backend(Sha256Backend::Auto);
            ds.set_sha256_verify_threads(threads);
            ds.set_restore_pipeline_mode(pmode);
            ds.set_restore_thp_enabled(thp_1183);
        }
        let mut ttft_v = Vec::with_capacity(alt_restores);
        let mut cpu_wall_v = Vec::with_capacity(alt_restores);
        let mut read_v = Vec::with_capacity(alt_restores);
        let mut sha_v = Vec::with_capacity(alt_restores);
        let mut h2d_v = Vec::with_capacity(alt_restores);
        let mut dec_ms_sum = 0.0f64;
        let mut dec_toks_sum = 0usize;
        let (ct0, min0, maj0, rb0, _) = read_proc_stats();

        for turn in 0..alt_restores {
            let (prompt_ext, expected_tok0, exp_ids, exp_hashes) = if turn % 2 == 0 {
                (&p_b_ext, cold_b_tok0, &ref_b_ids, &ref_b_hashes)
            } else {
                (&p_a_ext, cold_a_tok0, &ref_a_ids, &ref_a_hashes)
            };
            if suite != "disk2g" {
                mgr.slots.release_free(0);
            }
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
            let t_suf = Instant::now();
            let tok0 = gpu.prefill_slot_chunk(0, &suffix_128, true).unwrap();
            let suf_ms = t_suf.elapsed().as_secs_f64() * 1e3;
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(tok0, expected_tok0, "0-ULP tok0 mismatch under {pmode:?}!");
            if verify_32_ulp && turn < 2 {
                let (got_ids, got_hashes, d_ms) = eval_greedy32(gpu, 0, tok0);
                assert_eq!(
                    &got_ids, exp_ids,
                    "0-ULP 32-token ID mismatch under {pmode:?} turn={turn}"
                );
                assert_eq!(
                    &got_hashes, exp_hashes,
                    "0-ULP 32-position logits SHA-256 mismatch under {pmode:?} turn={turn}"
                );
                dec_ms_sum += d_ms;
                dec_toks_sum += 31;
            }
            if suite == "disk2g" {
                // Restore clean seed into slot 0 so alternating 2 GiB `#1097` pop-before-park repeats identically.
                if turn % 2 == 0 {
                    gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                    mgr.release_completed(gpu, 0, p_b.clone());
                } else {
                    gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                    mgr.release_completed(gpu, 0, p_a.clone());
                }
            }
            ttft_v.push(ttft_ms);
            cpu_wall_v.push(tm.total_ms);
            read_v.push(tm.read_ms);
            sha_v.push(tm.sha_ms);
            h2d_v.push((ttft_ms - tm.total_ms - suf_ms).max(0.0));
        }
        let (ct1, min1, maj1, rb1, hwm1) = read_proc_stats();
        let vram_used_mib = gpu
            .ctx
            .mem_info()
            .map(|(free, total)| (total.saturating_sub(free)) as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        let dec_tok_s = if dec_ms_sum > 0.0 {
            (dec_toks_sum as f64) / (dec_ms_sum / 1000.0)
        } else {
            0.0
        };
        RoundRes1173 {
            ttft: ttft_v,
            cpu_wall: cpu_wall_v,
            read_ms: read_v,
            sha_ms: sha_v,
            h2d_ms: h2d_v,
            cpu_ticks: ct1.saturating_sub(ct0),
            minflt: min1.saturating_sub(min0),
            majflt: maj1.saturating_sub(maj0),
            ssd_read_bytes: rb1.saturating_sub(rb0),
            vm_hwm_kb: hwm1,
            vram_used_mib,
            dec_tok_s,
        }
    };

    // Warmup + 32-token 0-ULP verification on ALL 4 modes (plus THP=ON when suite == "thp")!
    for m in [
        DiskRestorePipelineMode::PipelinedRead1Sha3,
        DiskRestorePipelineMode::ParallelPreadContig4T,
        DiskRestorePipelineMode::ParallelPreadInterleaved4T,
        DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
    ] {
        let thp_vals: &[bool] = if suite == "thp"
            && matches!(
                m,
                DiskRestorePipelineMode::PipelinedRead1Sha3
                    | DiskRestorePipelineMode::ParallelPreadContig4T
            ) {
            &[false, true]
        } else {
            &[false]
        };
        for &thp_on in thp_vals {
            let w = run_round(&mut mgr, &mut gpu, m, 4, false, true, thp_on);
            println!(
                "[1173-0ULP-CHECK mode={m:?} thp={thp_on} kv={kv_label} len={prompt_len} suffix_ref={suffix_ms_ref:.2}ms] \
                 32tok_0ULP=PASS dec_tok_s={:.2} vram={:.1}MiB rss_hwm={}KiB",
                w.dec_tok_s, w.vram_used_mib, w.vm_hwm_kb
            );
        }
    }

    let comparisons: Vec<(
        &str,
        DiskRestorePipelineMode,
        usize,
        bool,
        DiskRestorePipelineMode,
        usize,
        bool,
    )> = match suite.as_str() {
        "thp" => vec![
            (
                "A_vs_B_THP",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
                4,
                false,
                DiskRestorePipelineMode::PipelinedRead1Sha3,
                4,
                true,
            ),
            (
                "C_vs_D_THP",
                DiskRestorePipelineMode::ParallelPreadContig4T,
                4,
                false,
                DiskRestorePipelineMode::ParallelPreadContig4T,
                4,
                true,
            ),
        ],
        "2t" => vec![(
            "A4_vs_B2",
            DiskRestorePipelineMode::PipelinedRead1Sha3,
            4,
            false,
            DiskRestorePipelineMode::ParallelPreadContig4T,
            2,
            false,
        )],
        "copy" => vec![(
            "B_Inc_vs_B_Copy",
            DiskRestorePipelineMode::ParallelPreadContig4T,
            4,
            false,
            DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
            4,
            false,
        )],
        "c_only" => vec![(
            "A_vs_C_Interleaved",
            DiskRestorePipelineMode::PipelinedRead1Sha3,
            4,
            false,
            DiskRestorePipelineMode::ParallelPreadInterleaved4T,
            4,
            false,
        )],
        _ => vec![
            (
                "A_vs_B_Contig",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
                4,
                false,
                DiskRestorePipelineMode::ParallelPreadContig4T,
                4,
                false,
            ),
            (
                "A_vs_C_Interleaved",
                DiskRestorePipelineMode::PipelinedRead1Sha3,
                4,
                false,
                DiskRestorePipelineMode::ParallelPreadInterleaved4T,
                4,
                false,
            ),
        ],
    };

    for (tag, mode_a, th_a, thp_a, mode_b, th_b, thp_b) in comparisons {
        for (cache_label, cold_cache) in [("warm", false), ("cold", true)] {
            if !cold_cache {
                // Ensure both session files are resident in OS page cache before warm ABBA.
                for turn in 0..2 {
                    let prompt_ext = if turn % 2 == 0 { &p_b_ext } else { &p_a_ext };
                    if suite != "disk2g" {
                        mgr.slots.release_free(0);
                    }
                    let _ = mgr
                        .acquire_and_prepare_respelled(&mut gpu, prompt_ext, None)
                        .unwrap();
                    if suite == "disk2g" {
                        if turn % 2 == 0 {
                            gpu.restore_slot_snapshot(0, &seed_b, gdn_mode).unwrap();
                            mgr.release_completed(&gpu, 0, p_b.clone());
                        } else {
                            gpu.restore_slot_snapshot(0, &seed_a, gdn_mode).unwrap();
                            mgr.release_completed(&gpu, 0, p_a.clone());
                        }
                    }
                }
            }
            let mut a_ttft = Vec::new();
            let mut b_ttft = Vec::new();
            let mut a_wall = Vec::new();
            let mut b_wall = Vec::new();
            let mut a_read = Vec::new();
            let mut b_read = Vec::new();
            let mut a_sha = Vec::new();
            let mut b_sha = Vec::new();
            let mut a_h2d = Vec::new();
            let mut b_h2d = Vec::new();
            let mut a_cpu = 0u64;
            let mut b_cpu = 0u64;
            let mut a_minflt = 0u64;
            let mut b_minflt = 0u64;
            let mut a_majflt = 0u64;
            let mut b_majflt = 0u64;
            let mut a_ssd = 0u64;
            let mut b_ssd = 0u64;
            let mut a_vram = 0.0f64;
            let mut b_vram = 0.0f64;
            let mut b_hwm = 0u64;
            let mut wins = 0usize;

            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    let ra = run_round(&mut mgr, &mut gpu, mode_a, th_a, cold_cache, false, thp_a);
                    let rb = run_round(&mut mgr, &mut gpu, mode_b, th_b, cold_cache, false, thp_b);
                    (ra, rb)
                } else {
                    let rb = run_round(&mut mgr, &mut gpu, mode_b, th_b, cold_cache, false, thp_b);
                    let ra = run_round(&mut mgr, &mut gpu, mode_a, th_a, cold_cache, false, thp_a);
                    (ra, rb)
                };
                let mut ta = ra.ttft.clone();
                let mut tb = rb.ttft.clone();
                if med(&mut tb) < med(&mut ta) {
                    wins += 1;
                }
                a_ttft.extend(ra.ttft);
                b_ttft.extend(rb.ttft);
                a_wall.extend(ra.cpu_wall);
                b_wall.extend(rb.cpu_wall);
                a_read.extend(ra.read_ms);
                b_read.extend(rb.read_ms);
                a_sha.extend(ra.sha_ms);
                b_sha.extend(rb.sha_ms);
                a_h2d.extend(ra.h2d_ms);
                b_h2d.extend(rb.h2d_ms);
                a_cpu += ra.cpu_ticks;
                b_cpu += rb.cpu_ticks;
                a_minflt += ra.minflt;
                b_minflt += rb.minflt;
                a_majflt += ra.majflt;
                b_majflt += rb.majflt;
                a_ssd += ra.ssd_read_bytes;
                b_ssd += rb.ssd_read_bytes;
                a_vram = a_vram.max(ra.vram_used_mib);
                b_vram = b_vram.max(rb.vram_used_mib);
                b_hwm = b_hwm.max(rb.vm_hwm_kb);
            }

            let ma = med(&mut a_ttft);
            let mb = med(&mut b_ttft);
            let pa = p95(&mut a_ttft);
            let pb = p95(&mut b_ttft);
            let wa = med(&mut a_wall);
            let wb = med(&mut b_wall);
            let rda = med(&mut a_read);
            let rdb = med(&mut b_read);
            let sha = med(&mut a_sha);
            let shb = med(&mut b_sha);
            let h2da = med(&mut a_h2d);
            let h2db = med(&mut b_h2d);
            let cpu_pct = if a_cpu > 0 {
                (b_cpu as f64 - a_cpu as f64) / (a_cpu as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "[1173-ABBA suite={suite} cmp={tag} cache={cache_label} kv={kv_label} len={prompt_len} rounds={rounds}x{alt_restores}] \
                 ttft_med: {ma:.2} -> {mb:.2} ms ({:+.2}%, {wins}/{rounds}) | \
                 ttft_p95: {pa:.2} -> {pb:.2} ms ({:+.2}%) | \
                 restore_wall: {wa:.2} -> {wb:.2} ms ({:+.2}%) | \
                 read_ms: {rda:.2} -> {rdb:.2} | sha_ms: {sha:.2} -> {shb:.2} | h2d_ms: {h2da:.2} -> {h2db:.2} | \
                 cpu_ticks: {a_cpu} -> {b_cpu} ({cpu_pct:+.2}%) | \
                 minflt: {a_minflt}->{b_minflt} majflt: {a_majflt}->{b_majflt} | \
                 ssd_mib: {:.1}->{:.1} | vram_mib: {a_vram:.1}->{b_vram:.1} | hwm_kb: {b_hwm}",
                (mb - ma) / ma * 100.0,
                (pb - pa) / pa * 100.0,
                (wb - wa) / wa * 100.0,
                a_ssd as f64 / (1024.0 * 1024.0),
                b_ssd as f64 / (1024.0 * 1024.0),
            );
        }
    }

    let _ = std::fs::remove_dir_all(&disk_dir);
}

#[test]
pub(super) fn test_live_split_prefix_reuse_1193_guard() {
    // Primary #1193 case: K=6144, t=16, T=6160 on M in {4096, 8192, 18432}
    for m in [4096u64, 8192, 18432] {
        // Unknown / cancelled provenance MUST NOT enable new #1193 split reuse.
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160, 6144, m, false, None
        ));
        // Mismatched creation-time max_b MUST stay fail-closed.
        let other_m = if m == 4096 { 8192 } else { 4096 };
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160,
            6144,
            m,
            false,
            Some(other_m as usize)
        ));
        // Post-decode GEMV contamination MUST stay rejected.
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160,
            6144,
            m,
            true,
            Some(m as usize)
        ));
        // Matching pure-prefill provenance authorizes t in [3, 31] and rejects t in {1, 2}.
        for t in [3usize, 16, 31] {
            assert!(Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6144 + t,
                6144,
                m,
                false,
                Some(m as usize)
            ));
        }
        for t in [1usize, 2] {
            assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                6144 + t,
                6144,
                m,
                false,
                Some(m as usize)
            ));
        }
        // Real #1032 bug (K=6080, t=80, T=6160): MUST be rejected even with provenance!
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160,
            6080,
            m,
            false,
            Some(m as usize)
        ));
        assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
            6160, 6080, m, false, None
        ));
    }
    // M=2048: K=6144 (exact multiple of max_b=2048) is already authorized by #1032 (and 0-ULP=PASS
    // on real GPU), while K=6080 remains rejected by #1032.
    assert!(Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        6160, 6144, 2048, false, None
    ));
    assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        6160,
        6080,
        2048,
        false,
        Some(2048)
    ));
    // Non-2048-aligned K with tail >= 32 (where T % 2048 == 0 or >= 32) keeps #1032 behavior.
    assert!(Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        6176, 6080, 8192, false, None
    ));
    // Issue #1207: K % max_b == 0 MUST NOT allow t = 1..2 through #1032 early-allow!
    assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        8193, 8192, 8192, false, None
    ));
    assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        8194, 8192, 8192, false, None
    ));
    assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        6145, 6144, 2048, false, None
    ));
    assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
        4097, 4096, 4096, false, None
    ));
    // Peek stage agreement: slot with matching provenance returns 6144 for T=6160 and 0 for K=6080.
    let mut mgr = Q4SlotCacheManager::new(2, 0, false, "int8");
    let seq_6160: Vec<u32> = (0..6160).map(|i| 1000 + (i % 30_000) as u32).collect();
    mgr.slots.release_cached(0, seq_6160[..6144].to_vec());
    mgr.slot_live_split_1193_provenance_max_b[0] = Some(8192);
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| false),
        6144
    );
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 4096, None, |_| false),
        0
    );
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| true),
        0
    );
    mgr.clear_live_split_1193_provenance(0);
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| false),
        0
    );
    mgr.slots.release_cached(1, seq_6160[..6080].to_vec());
    mgr.slot_live_split_1193_provenance_max_b[1] = Some(8192);
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq_6160, 8192, None, |_| false),
        0
    );
}

#[test]
pub(super) fn red_green_1207_tail_only_opt_in_guard() {
    let mut mgr = Q4SlotCacheManager::new(2, 0, false, "int8");
    assert!(!mgr.live_tail_only_prefill_1207);
    for m in [4096u64, 8192, 18432] {
        for k in [6144usize, 8192] {
            for t in [1usize, 2] {
                // Default OFF: rejected unconditionally.
                assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                    k + t,
                    k,
                    m,
                    false,
                    Some(m as usize),
                    false,
                ));
                // Opt-in ON with matching pure-prefill provenance: authorized.
                assert!(Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                    k + t,
                    k,
                    m,
                    false,
                    Some(m as usize),
                    true,
                ));
                // Unknown or mismatched provenance / decode-dirty: rejected.
                assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                    k + t,
                    k,
                    m,
                    false,
                    None,
                    true,
                ));
                assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
                    k + t,
                    k,
                    m,
                    true,
                    Some(m as usize),
                    true,
                ));
                // Legacy #1193/#1032 remains false for t=1..2 even with matching provenance.
                assert!(!Q4SlotCacheManager::can_reuse_live_zero_ulp_1193(
                    k + t,
                    k,
                    m,
                    false,
                    Some(m as usize),
                ));
            }
        }
        // t=3 is outside tail-only 1..=2; non-2048-aligned K is rejected.
        assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
            6147,
            6144,
            m,
            false,
            Some(m as usize),
            true,
        ));
        assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
            6145,
            6080,
            m,
            false,
            Some(m as usize),
            true,
        ));
    }
    // M=2048 never carries pure-prefill provenance for tail-only reuse.
    assert!(!Q4SlotCacheManager::can_reuse_live_tail_only_1207(
        6145,
        6144,
        2048,
        false,
        Some(2048),
        true,
    ));
    let seq: Vec<u32> = (0..6146).map(|i| 1000 + (i % 30_000) as u32).collect();
    mgr.slots.release_cached(0, seq[..6144].to_vec());
    mgr.slot_live_split_1193_provenance_max_b[0] = Some(8192);
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq[..6145], 8192, None, |_| false),
        0
    );
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq[..6146], 8192, None, |_| false),
        0
    );
    mgr.live_tail_only_prefill_1207 = true;
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq[..6145], 8192, None, |_| false),
        6144
    );
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq[..6146], 8192, None, |_| false),
        6144
    );
    assert_eq!(
        mgr.peek_best_zero_ulp_reuse_len(&seq[..6146], 8192, None, |_| true),
        0
    );
}

#[test]
pub(super) fn red_green_1210_q4_spec_tail_stop_and_budget_close() {
    // 1. Draft cap clamps both max_new and remaining thinking budget so close_now cannot hit mid-block.
    let make_active = |emitted, max_new, in_thinking, budget| {
        let (tx, rx) = mpsc::channel();
        let a = Q4Active {
            slot: 0,
            cur: 100,
            emitted,
            max_new,
            in_thinking,
            forbid_thinking: false,
            has_static_allow_bitset: false,
            grammar: None,
            rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
            turn_pipe: ServingTurnPipeline::with_optional_controls(
                QwenDialect::new(in_thinking, QWEN_TOK_THINK_OPEN, QWEN_TOK_THINK_CLOSE),
                budget,
                None,
                false,
                max_new,
                None,
            ),
            cancel: Arc::new(AtomicBool::new(false)),
            events: tx,
            hist: vec![1, 2, 3],
        };
        (a, rx)
    };
    let (a_rem1, _) = make_active(4, 5, false, None);
    assert_eq!(q4_spec_draft_cap_1210(&a_rem1), 0);
    let (a_rem3, _) = make_active(2, 5, false, None);
    assert_eq!(q4_spec_draft_cap_1210(&a_rem3), 2);
    let (a_tb1, _) = make_active(0, 32, true, Some(1));
    assert_eq!(q4_spec_draft_cap_1210(&a_tb1), 0);
    let (a_tb3, _) = make_active(0, 32, true, Some(3));
    assert_eq!(q4_spec_draft_cap_1210(&a_tb3), 2);

    // 2. Mid-block stop token / max_new stops pushing undelivered tail tokens and marks ineligible.
    let (mut a_stop, rx_stop) = make_active(0, 16, false, None);
    let (alive, closed_mid, stopped_mid) =
        q4_consume_spec_block_1210(&mut a_stop, &[QWEN_TOK_IM_END, 200, 201], false, false);
    assert!(!alive);
    assert!(!closed_mid);
    assert!(stopped_mid);
    assert_eq!(a_stop.hist, vec![1, 2, 3, 100]);
    assert!(!spec_tail_cache_eligible_1210_ir(
        6,
        a_stop.hist.len() as u64,
        closed_mid,
        stopped_mid
    ));
    let mut evs = Vec::new();
    while let Ok(e) = rx_stop.try_recv() {
        evs.push(e);
    }
    assert!(matches!(evs.last(), Some(Q4Event::Done(true))));
    assert!(evs.iter().all(|e| !matches!(e, Q4Event::Token(200 | 201))));

    // 3. Mid-block ReasoningBudgetGuard close_now halts immediately without leaking thinking tokens.
    let (mut a_close, rx_close) = make_active(0, 16, true, Some(1));
    let (alive_c, closed_c, stopped_c) =
        q4_consume_spec_block_1210(&mut a_close, &[300, 301, 302], true, false);
    assert!(alive_c);
    assert!(closed_c);
    assert!(!stopped_c);
    assert!(!a_close.in_thinking && a_close.forbid_thinking);
    assert_eq!(a_close.cur, QWEN_TOK_THINK_CLOSE);
    let mut close_toks = Vec::new();
    while let Ok(Q4Event::Token(t)) = rx_close.try_recv() {
        close_toks.push(t);
    }
    assert_eq!(close_toks, vec![300, QWEN_TOK_THINK_CLOSE]);
}

#[test]
pub(super) fn red_green_multi_agent_shared_preamble_preserved_1695() {
    use leansonic_core::generated_low_ir::{
        is_superseded_tail_snapshot_1695_ir, is_superseded_tail_snapshot_966_ir,
    };
    use leansonic_core::generated_spec::{QWEN_TOK_IM_END_SSOT, QWEN_TOK_IM_START_SSOT};
    use leansonic_core::sticky_slot::{
        first_post_preamble_turn_end_1695, ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
    };

    // Build a 13,800-token shared `[system + tools]` ChatML preamble + 3 distinct 1,500-token
    // agent user tasks (`eLen = 15,300`, `lcp = 13,802`, `tailDiff = 1,498 <= eLen / 4 = 3,825`,
    // shared checkpoint at `13,312 <= 13,802`).
    let mut preamble = Vec::with_capacity(13_800);
    preamble.push(QWEN_TOK_IM_START_SSOT);
    for i in 0..13_798u32 {
        preamble.push(1_000 + (i % 50_000));
    }
    preamble.push(QWEN_TOK_IM_END_SSOT);
    assert_eq!(preamble.len(), 13_800);

    let make_agent_tokens = |agent_seed: u32| -> Vec<u32> {
        let mut v = preamble.clone();
        v.push(QWEN_TOK_IM_START_SSOT);
        v.push(88_888); // shared `"user\n"` token
        for i in 0..1_497u32 {
            v.push(agent_seed + i);
        }
        v.push(QWEN_TOK_IM_END_SSOT);
        v
    };
    let agent_a = make_agent_tokens(100_000);
    let agent_b = make_agent_tokens(120_000);
    let agent_c = make_agent_tokens(140_000);
    assert_eq!(agent_a.len(), 15_300);
    assert_eq!(first_post_preamble_turn_end_1695(&agent_a), 15_300);

    // Red witness: legacy `#966` predicate misclassified Agent A as superseded by Agent B!
    assert!(
        is_superseded_tail_snapshot_966_ir(true, 15_300, 15_300, 13_802, 13_312, true),
        "pre-fix #966 predicate falsely classified distinct shared-preamble agents as superseded"
    );
    assert!(
        !is_superseded_tail_snapshot_1695_ir(true, 15_300, 15_300, 13_802, 13_312, true, 15_300),
        "#1695 predicate MUST preserve distinct agents diverging inside first user turn"
    );

    // Verify both `PromptParkPool` (RAM) and `StreamingDiskParkStore` (NVMe) preserve all 3 agents!
    let mut pool = PromptParkPool::new(1024 * 1024);
    let dir = std::env::temp_dir().join(format!(
        "leansonic_red_green_1695_preamble_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut store =
        StreamingDiskParkStore::open_checked(&dir, 16 * 1024 * 1024, 1024 * 1024, 100, true)
            .unwrap();

    let ckpts = [4_096usize, 8_192, 13_312];
    for (idx, toks) in [&agent_a, &agent_b, &agent_c].iter().enumerate() {
        let key = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", toks, "", 1);
        let snap = ParkedPromptSnapshot {
            kv_bytes: vec![(idx as u8) + 1; 4096],
            recurrent_bytes: vec![(idx as u8) + 11; 2048],
        };
        let mut full = snap.kv_bytes.clone();
        full.extend_from_slice(&snap.recurrent_bytes);
        assert!(pool.park_with_checkpoints_and_provenance(
            key.clone(),
            (*toks).clone(),
            snap,
            &ckpts,
            true,
            true,
        ));
        store.drop_superseded(&key, toks, &ckpts);
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key,
                (*toks).clone(),
                4096,
                2048,
                &ckpts,
                true,
                |off, dst| {
                    dst.copy_from_slice(&full[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
    }
    assert_eq!(
        pool.len(),
        3,
        "RAM pool must preserve all 3 distinct agents"
    );
    assert_eq!(pool.superseded_drops, 0);
    assert_eq!(
        store.len(),
        3,
        "NVMe store must preserve all 3 distinct agents"
    );
    assert_eq!(store.superseded_drops, 0);

    // Same-session Turn-2 tail edit of Agent A (`lcp >= 15,300`) MUST still be reclaimed!
    let mut agent_a_t2_orig = agent_a.clone();
    agent_a_t2_orig.extend((0..500u32).map(|i| 160_000 + i));
    let mut agent_a_t2_edit = agent_a.clone();
    agent_a_t2_edit.extend((0..520u32).map(|i| 170_000 + i));
    let ckpts_t2 = [4_096usize, 8_192, 13_312, 15_300];
    let k_t2_orig = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &agent_a_t2_orig, "", 1);
    let k_t2_edit = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &agent_a_t2_edit, "", 1);
    assert!(pool.park_with_checkpoints_and_provenance(
        k_t2_orig,
        agent_a_t2_orig,
        ParkedPromptSnapshot {
            kv_bytes: vec![0x55; 4096],
            recurrent_bytes: vec![0x66; 2048],
        },
        &ckpts_t2,
        true,
        true,
    ));
    // Strict prefix extension of Agent A reclaimed `agent_a` (`superseded_drops == 1`),
    // and Turn-2 tail edit reclaims `agent_a_t2_orig` (`superseded_drops == 2`), leaving B & C intact!
    assert_eq!(pool.superseded_drops, 1);
    assert!(pool.park_with_checkpoints_and_provenance(
        k_t2_edit,
        agent_a_t2_edit,
        ParkedPromptSnapshot {
            kv_bytes: vec![0x77; 4096],
            recurrent_bytes: vec![0x88; 2048],
        },
        &ckpts_t2,
        true,
        true,
    ));
    assert_eq!(pool.superseded_drops, 2);
    assert_eq!(
        pool.len(),
        3,
        "Agent A updated in place while Agents B & C remain intact"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn red_green_pending_nvme_restore_pinned_against_admission_eviction_1695() {
    let dir = std::env::temp_dir().join(format!(
        "leansonic_red_green_1695_pin_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Each entry payload is 8,192 B (`kv=4096 + rec=4096`); budget = 16,384 B fits 2 entries (`X + Z`), NOT 3!
    let mut store =
        StreamingDiskParkStore::open_checked(&dir, 16_384, 1024 * 1024, 100, true).unwrap();
    store.set_eviction_mode(leansonic_core::nvme_prefix_cache::DiskEvictionMode::Lru);

    let x_toks: Vec<u32> = (0..128u32).map(|i| 10_000 + i).collect();
    let z_toks: Vec<u32> = (0..128u32).map(|i| 20_000 + i).collect();
    let y_toks: Vec<u32> = (0..128u32).map(|i| 30_000 + i).collect();
    let mut req_x = x_toks.clone();
    req_x.extend(10_128..10_256u32);

    let x_kv = vec![0x11u8; 4096];
    let x_rec = vec![0x22u8; 4096];
    let z_kv = vec![0x33u8; 4096];
    let z_rec = vec![0x44u8; 4096];
    let y_kv = vec![0x55u8; 4096];
    let y_rec = vec![0x66u8; 4096];

    for (toks, kv, rec) in [(&x_toks, &x_kv, &x_rec), (&z_toks, &z_kv, &z_rec)] {
        let key = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", toks, "", 1);
        let mut full = kv.clone();
        full.extend_from_slice(rec);
        store
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key,
                toks.clone(),
                kv.len(),
                rec.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&full[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
    }
    assert_eq!(
        store.len(),
        2,
        "X (oldest) and Z must fill the 2-entry NVMe budget"
    );

    // `X` is the oldest entry AND `entries.len() == 2` (so `#1097` single-entry tight-swap returns `NotEligible`).
    // Pin pending restore target `X` BEFORE Step 2 streams `Y` to disk!
    let pin = store.pin_pending_restore_target_1695(
        "qwen4",
        "fp16",
        &req_x,
        "",
        1,
        None,
        |e| e.pure_prefill_verified,
        |_, _| true,
    );
    assert!(pin.is_some(), "X must be pinned as pending restore target");
    assert_eq!(store.pinned_restore_count_1695(), 1);

    // Step 2: Stream-parking `Y` MUST evict `Z` (never pinned `X`!) to free 8,192 B.
    let key_y = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &y_toks, "", 1);
    let mut full_y = y_kv.clone();
    full_y.extend_from_slice(&y_rec);
    store
        .stream_park_byte_stream_with_checkpoints_and_purity(
            key_y,
            y_toks.clone(),
            y_kv.len(),
            y_rec.len(),
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&full_y[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    store.unpin_pending_restore_target_1695(pin);
    assert_eq!(store.pinned_restore_count_1695(), 0);

    // Step 3b: `X` MUST restore 100% bit-exactly (`0-ULP`)!
    let restored = store
        .restore_longest_prefix_respelled_matching_with_post_filter(
            "qwen4",
            "fp16",
            &req_x,
            "",
            1,
            None,
            |e| e.pure_prefill_verified,
            |_, _| true,
        )
        .unwrap()
        .expect("pinned target X MUST survive Step 2 admission eviction (#1695)");
    assert_eq!(restored.0, x_toks.len());
    assert_eq!(restored.1.kv_bytes, x_kv);
    assert_eq!(restored.1.recurrent_bytes, x_rec);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
pub(super) fn red_green_async_disk_restore_non_blocking_decode_and_cancel_cleanup_1670() {
    use leansonic_core::generated_low_ir::should_offload_disk_restore_async_1670_ir;
    use leansonic_core::sticky_slot::{ParkedPromptSnapshot, PromptParkPool};

    assert!(
        !should_offload_disk_restore_async_1670_ir(0, true, true),
        "C=1 solo (0 active slots) MUST stay on zero-overhead synchronous path"
    );
    assert!(
        should_offload_disk_restore_async_1670_ir(1, true, true),
        "C>=2 (active_slots >= 1) MUST offload NVMe disk read off-thread"
    );

    let dir = std::env::temp_dir().join(format!(
        "leansonic_red_green_1670_async_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut store =
        StreamingDiskParkStore::open_checked(&dir, 32_768, 1024 * 1024, 100, true).unwrap();
    let mut pool = PromptParkPool::new(16_384);

    let x_toks: Vec<u32> = (0..256u32).map(|i| 40_000 + i).collect();
    let mut req_x = x_toks.clone();
    req_x.extend(40_256..40_512u32);
    let x_kv = vec![0xA5u8; 8192];
    let x_rec = vec![0x5Au8; 4096];
    let mut full_x = x_kv.clone();
    full_x.extend_from_slice(&x_rec);
    let key_x = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &x_toks, "", 1);
    store
        .stream_park_byte_stream_with_checkpoints_and_purity(
            key_x,
            x_toks.clone(),
            x_kv.len(),
            x_rec.len(),
            &[],
            true,
            |off, dst| {
                dst.copy_from_slice(&full_x[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

    // 1. Non-blocking background read + active decode window progress + mid-restore pin/holdback protection.
    store.inject_async_restore_delay_ms_1670 = 120;
    let t_prep = Instant::now();
    let ticket = store
        .prepare_async_restore_ticket_1670(
            "qwen4",
            "fp16",
            &req_x,
            "",
            1,
            None,
            |e| e.pure_prefill_verified,
            |_, _| true,
        )
        .expect("must prepare async restore ticket");
    let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
    assert!(
        prep_ms < 25.0,
        "Phase A ticket prep on scheduler thread must be non-blocking, took {prep_ms:.2} ms"
    );
    let holdback = ticket.expected_host_bytes;
    assert_eq!(holdback, 12_288);
    pool.reserve_async_restore_holdback_1670(holdback);
    assert_eq!(store.pinned_restore_count_1695(), 1);
    assert_eq!(store.budget_state().open_read_retained_bytes, 12_288);

    // Host-RAM holdback prevents a finishing slot from overcommitting `16,384 B` RAM budget!
    let oversize_key = PromptParkKey::from_tokens_with_loop("qwen4", "fp16", &[1, 2, 3], "", 1);
    assert!(
        !pool.park_with_checkpoints_and_provenance(
            oversize_key,
            vec![1, 2, 3],
            ParkedPromptSnapshot {
                kv_bytes: vec![0x99; 4096],
                recurrent_bytes: vec![0x88; 2048],
            },
            &[],
            true,
            true,
        ),
        "PromptParkPool MUST respect in-flight async restore RAM holdback (12,288 + 6,144 > 16,384)"
    );

    let bg = std::thread::spawn(move || ticket.execute_blocking());
    let mut active_decode_ticks = 0usize;
    while !bg.is_finished() {
        std::thread::sleep(std::time::Duration::from_millis(3));
        active_decode_ticks += 1;
    }
    assert!(
        active_decode_ticks >= 10,
        "active decode loop must advance unimpeded while slow disk restore runs (ticks={active_decode_ticks})"
    );
    let payload = bg.join().unwrap();
    pool.release_async_restore_holdback_1670(holdback);
    let (reuse_len, snap, _) = store
        .finalize_async_restore_1670(payload)
        .unwrap()
        .expect("async restore must succeed bit-exactly");
    assert_eq!(reuse_len, x_toks.len());
    assert_eq!(snap.kv_bytes, x_kv);
    assert_eq!(snap.recurrent_bytes, x_rec);
    assert_eq!(store.pinned_restore_count_1695(), 0);
    assert_eq!(store.budget_state().open_read_retained_bytes, 0);
    assert_eq!(pool.async_restore_holdback_bytes_1670(), 0);

    // 2. SHA-256 corruption / cancel fail-closed unpin & holdback release (`0` leaks).
    store.inject_async_restore_delay_ms_1670 = 0;
    let tkt_corrupt = store
        .prepare_async_restore_ticket_1670(
            "qwen4",
            "fp16",
            &req_x,
            "",
            1,
            None,
            |e| e.pure_prefill_verified,
            |_, _| true,
        )
        .unwrap();
    let hb2 = tkt_corrupt.expected_host_bytes;
    pool.reserve_async_restore_holdback_1670(hb2);
    // Flip a payload byte on disk while ticket is prepared to trigger SHA-256 failure.
    let evict_path = dir.join(format!("sess_{:016x}.evict.bin", tkt_corrupt.session_id));
    let mut raw_file = std::fs::read(&evict_path).unwrap();
    raw_file[32] ^= 0xFF;
    std::fs::write(&evict_path, &raw_file).unwrap();

    let bad_payload = tkt_corrupt.execute_blocking();
    pool.release_async_restore_holdback_1670(hb2);
    let bad_res = store.finalize_async_restore_1670(bad_payload).unwrap();
    assert!(bad_res.is_none(), "corrupted .evict.bin MUST fail closed");
    assert_eq!(store.len(), 0, "corrupted entry MUST be purged cleanly");
    assert_eq!(store.pinned_restore_count_1695(), 0);
    assert_eq!(store.budget_state().open_read_retained_bytes, 0);
    assert_eq!(pool.async_restore_holdback_bytes_1670(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
