use super::*;

#[test]
fn ple_fold_reads_the_format_emitted_by_down() {
    let down = 4096;
    // MXF4 writes BF16, Flist writes FP32 when no FP8 scales are requested.
    for fallback in [0x100, 0] {
        for (b, loop_on, fused) in [(31, false, true), (32, true, true), (32, false, false)] {
            assert_eq!(
                pf_down_storage(down, b, loop_on, fused, fallback),
                (0, fallback)
            );
        }
        assert_eq!(
            pf_down_storage(down, 32, false, true, fallback),
            (down + 32 * 8 * 2048, 0x800)
        );
    }
}

/// Issue `#768` Real Red->Green regression test for the `BlockQuant` HC `md_flags` bug:
/// on 16 GB `Official NVFP4` (where `pf_layer_w8` is `None`), `pf_moe_nvfp4_down_w4a4_bm64`
/// emits FP8 block-32 (`0x800`) whenever `!loop_on`. Passing `0x100` (BF16) corrupted
/// `struct`/`conv`/`16K` prefill outputs and collapsed `DFlash 2` acceptance.
#[test]
fn pf_hc_bq_md_flags_matches_fp8_down_output_768() {
    assert_eq!(pf_hc_bq_md_flags(true, false, false), 0x800);
    assert_eq!(pf_hc_bq_md_flags(true, false, true), 0x100);
    assert_eq!(pf_hc_bq_md_flags(false, true, false), 0x800);
    assert_eq!(pf_hc_bq_md_flags(false, true, true), 0x800);
    assert_eq!(pf_hc_bq_md_flags(false, false, false), 0);
}

/// Issue `#768`: Verify `Q4SpilledPrefillStager` exact byte sizes stay strictly below
/// the `460 MiB` admission guard (`432.003 MiB` raw / `434 MiB` 2 MiB-granule rounded).
#[test]
fn q4_spilled_stager_bytes_within_admission_guard_768() {
    use super::spilled::*;
    let total = Q4_NVFP4_LAYER_GU_BYTES
        + Q4_NVFP4_LAYER_GUSC_BYTES
        + Q4_NVFP4_LAYER_GUSC2_BYTES
        + Q4_NVFP4_LAYER_DN_BYTES
        + Q4_NVFP4_LAYER_DNSC_BYTES
        + Q4_NVFP4_LAYER_DNSC2_BYTES;
    assert_eq!(total, 452_987_904);
    let granule_2m = 2 * 1024 * 1024;
    let rounded = total.div_ceil(granule_2m) * granule_2m;
    assert_eq!(rounded, 434 * 1024 * 1024);
    assert!(rounded <= Q4_PF_STAGE_MIN_FREE_BYTES);
}

#[test]
fn prefill_chunk_plan_1179_boundaries_and_vram_guards() {
    use crate::generated_low_ir::{
        q4_pf_first_chunk_len_1179_ir, q4_pf_resident_32g_tier_b_1179_ir,
        q4_pf_std_scratch_mib_1179_ir,
    };

    // 1. Scratch MiB upper bounds strictly cover actual standard `Q4PrefillScratch` bytes.
    for b in [2048usize, 4096, 8192] {
        let actual_bytes = b * 96 * 1024
            + b * 4
            + b * Q4_HC_D * 4
            + b * (8 * Q4_HC_LOW + 16) * 4
            + 32 * Q4_HC_D * 4
            + b * 4 * 4 * 2
            + b * Q4_D * 4
            + b * Q4_HC_D * 2
            + b * Q4_D
            + b * (Q4_D / 128) * 4
            + 12288 * Q4_D
            + 12288 * 32 * 2
            + b * Q4_D * 4 * 2
            + b * 32 * 4 * 2
            + b * 512 * 4 * 2
            + b * Q4_EXP * 4
            + b * Q4_TOP_K * 4 * 4
            + 16384 * 4
            + b * Q4_TOP_K * Q4_D * 4
            + b * Q4_HC_D
            + b * (Q4_HC_D / 128) * 4
            + b * Q4_D * 4
            + b * 4;
        let bound_mib = q4_pf_std_scratch_mib_1179_ir(b as u64) as usize;
        let actual_mib = actual_bytes.div_ceil(1024 * 1024);
        assert!(
            bound_mib >= actual_mib,
            "b={b}: bound {bound_mib} MiB < actual {actual_mib} MiB"
        );
    }

    // 2. 16 GiB tier and outside-[6 GiB, 10 GiB) free band MUST return 0 (no change).
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(16_303, 7_500, 564), 0);
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(20_479, 8_000, 564), 0);
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(32_623, 6_143, 564), 0);
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(32_623, 10_240, 564), 0);
    // 32 GiB resident band with plenty of headroom selects 8192; tight headroom steps down.
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(32_623, 6_500, 564), 8192);
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(32_623, 6_144, 564), 8192);
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(32_623, 6_144, 0), 8192);
    assert_eq!(q4_pf_resident_32g_tier_b_1179_ir(32_623, 5_000, 564), 0);

    // 3. Chunk plan coverage, VRAM cap, and tail 1..31 isolation across multiples of 2048.
    let plan = |n: usize, max_b: usize, keep_tail: bool| -> Vec<usize> {
        let mut out = Vec::new();
        let mut rem = n;
        while rem > 0 {
            let take = q4_pf_first_chunk_len_1179_ir(rem as u64, max_b as u64, keep_tail) as usize;
            assert!(take > 0 && take <= rem && take <= max_b);
            out.push(take);
            rem -= take;
        }
        assert_eq!(out.iter().sum::<usize>(), n);
        out
    };
    assert_eq!(plan(2047, 8192, true), vec![2047]);
    assert_eq!(plan(2048, 8192, true), vec![2048]);
    assert_eq!(plan(2049, 8192, true), vec![2048, 1]);
    assert_eq!(plan(2050, 8192, true), vec![2048, 2]);
    assert_eq!(plan(2079, 8192, true), vec![2048, 31]);
    assert_eq!(plan(2080, 8192, true), vec![2080]);
    assert_eq!(plan(2111, 8192, true), vec![2111]);
    assert_eq!(plan(2112, 8192, true), vec![2112]);
    assert_eq!(plan(4095, 8192, true), vec![4095]);
    assert_eq!(plan(4096, 8192, true), vec![4096]);
    assert_eq!(plan(4097, 8192, true), vec![4096, 1]);
    assert_eq!(plan(4127, 8192, true), vec![4096, 31]);
    assert_eq!(plan(4128, 8192, true), vec![4128]);
    assert_eq!(plan(8192, 8192, true), vec![8192]);
    assert_eq!(plan(8193, 8192, true), vec![8192, 1]);
    assert_eq!(plan(10_241, 8192, true), vec![8192, 2048, 1]);
    assert_eq!(plan(4097, 4096, true), vec![4096, 1]);
    assert_eq!(plan(6145, 4096, true), vec![4096, 2048, 1]);
    // Base `max_b = 2048` MUST remain identical to `chunks(2048)`.
    for n in [1usize, 31, 32, 63, 64, 2047, 2048, 2049, 4097, 8193] {
        let expected: Vec<usize> = (0..n)
            .collect::<Vec<_>>()
            .chunks(2048)
            .map(|c| c.len())
            .collect();
        assert_eq!(plan(n, 2048, true), expected);
    }
}

#[test]
#[ignore = "requires RTX PRO 4500 32GB + Q4_TEST_WEIGHTS_DIR"]
fn bench_prefill_chunk_32g_1179() {
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let max_ctx: usize = 10_752;
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    let auto_before = gpu.prefill_max_b();
    let logits_sha = |g: &Qwen4GpuEngine| -> String {
        let v = g.read_logits().expect("read_logits");
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        crate::sha256::sha256_hex(&b)
    };
    let make_synth = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|i| 1000 + ((i * 37 + 11) % 30_000) as u32)
            .collect()
    };
    // Verify automatic 32 GiB expansion triggers cleanly on > 2048 tokens before pinning `max_b` for ABBA.
    let p_auto = make_synth(4096);
    gpu.reset().unwrap();
    let _ = gpu.forward_prefill(&p_auto, true).expect("auto pf");
    let auto_after = gpu.prefill_max_b();
    let (afree, atot) = gpu.ctx.mem_info().unwrap();
    println!(
        "[1179-AUTO-EXPAND] prefill_max_b: {auto_before} -> {auto_after} | used_mib={:.1} free_mib={:.1} total_mib={:.1}",
        (atot - afree) as f64 / (1024.0 * 1024.0),
        afree as f64 / (1024.0 * 1024.0),
        atot as f64 / (1024.0 * 1024.0),
    );
    // Disable auto-expand during fixed-scratch A/B comparisons.
    unsafe { std::env::set_var("LEANSONIC_Q4_PF_CHUNK_32G", "0") };
    gpu.pf_scratch = None;
    gpu.pf_scratch = Some(
        Q4PrefillScratch::alloc_with_cap_override(
            &gpu.ctx,
            false,
            false,
            false,
            0,
            Some(8192),
            Some(8192),
        )
        .expect("alloc shared 8192 scratch"),
    );
    let run_one = |g: &mut Qwen4GpuEngine,
                   prefix: &[u32],
                   prompt: &[u32],
                   gen: usize,
                   max_b: usize|
     -> (String, Vec<u32>, String, f64) {
        g.pf_scratch.as_mut().unwrap().max_b = max_b;
        g.reset().unwrap();
        if !prefix.is_empty() {
            let _ = g.forward_prefill(prefix, false).expect("prefix pf");
        }
        let t0 = Instant::now();
        let tok0 = g.forward_prefill(prompt, true).expect("main pf");
        let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
        let s0 = logits_sha(g);
        let mut toks = Vec::with_capacity(gen);
        let mut cur = tok0;
        for step in 0..gen {
            toks.push(cur);
            if step + 1 < gen {
                cur = g.forward_token(cur, true).expect("decode");
            }
        }
        let s_end = logits_sha(g);
        (s0, toks, s_end, pf_ms)
    };

    // 1. Exhaustive 0-ULP boundary matrix: pos0=0 across 23 lengths + pos0>0 non-zero starts + multi-turn!
    let lens = [
        2047usize, 2048, 2049, 2050, 2079, 2080, 2081, 2112, 2176, 2304, 3072, 4095, 4096, 4097,
        4127, 4128, 6144, 8176, 8192, 8193, 8223, 8224, 10_241,
    ];
    let mut mismatch_cnt = 0usize;
    for &n in &lens {
        let p = make_synth(n);
        let (a0, at, ae, _) = run_one(&mut gpu, &[], &p, 16, 2048);
        for &cand in &[4096usize, 8192] {
            let (b0, bt, be, _) = run_one(&mut gpu, &[], &p, 16, cand);
            let ok = a0 == b0 && at == bt && ae == be;
            if !ok {
                mismatch_cnt += 1;
            }
            println!("[1179-BOUNDARY pos0=0 len={n} max_b={cand}] 0ULP={} (s0_eq={} tok_eq={} end_eq={})",
                if ok { "PASS" } else { "FAIL" }, a0 == b0, at == bt, ae == be);
        }
    }
    // Non-zero start positions (cache-restored continuation!) & multi-turn (`gen=64`)
    // Re-enable auto policy so `pos0 % 16 != 0` exercises the 2048 fallback guard!
    unsafe { std::env::set_var("LEANSONIC_Q4_PF_CHUNK_32G", "1") };
    for &p0 in &[1usize, 2, 4, 8, 15, 16, 17, 31, 32, 64, 128, 2048] {
        let pre = make_synth(p0);
        for &n in &[2049usize, 2080, 4097, 6144] {
            let (a0, at, ae, _) = run_one(&mut gpu, &pre, &make_synth(n), 64, 2048);
            let (b0, bt, be, _) = run_one(&mut gpu, &pre, &make_synth(n), 64, 8192);
            let ok = a0 == b0 && at == bt && ae == be;
            if !ok {
                mismatch_cnt += 1;
            }
            println!("[1179-NONZERO-POS pos0={p0} len={n} gen=64] 0ULP={} (s0_eq={} tok_eq={} end_eq={})",
                if ok { "PASS" } else { "FAIL" }, a0 == b0, at == bt, ae == be);
        }
    }
    unsafe { std::env::set_var("LEANSONIC_Q4_PF_CHUNK_32G", "0") };
    // Print natural runtime VRAM delta for 2048 -> 4096 -> 8192
    gpu.pf_scratch.as_mut().unwrap().max_b = 8192;
    for &b in &[2048usize, 4096, 8192] {
        gpu.pf_scratch = None;
        gpu.pf_scratch = Some(
            Q4PrefillScratch::alloc_with_cap_override(
                &gpu.ctx,
                false,
                false,
                false,
                0,
                Some(b),
                Some(b),
            )
            .expect("alloc"),
        );
        let (free, total) = gpu.ctx.mem_info().unwrap();
        println!(
            "[1179-VRAM max_b={b}] used_mib={:.1} free_mib={:.1} total_mib={:.1}",
            (total - free) as f64 / (1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0)
        );
    }
    // 2. Interleaved ABBA (5 pairs x 2 = 10/arm) on synth 512 (control), 2304, 4096, 6144, 8176
    // using identical 8192 scratch so allocation overhead is strictly outside timing.
    for &n in &[512usize, 2304, 4096, 6144, 8176] {
        let p = make_synth(n);
        for (tag, cand_b) in [("A2048_vs_B8192", 8192usize), ("A2048_vs_C4096", 4096)] {
            let time_with_cap = |g: &mut Qwen4GpuEngine, cap: usize| -> f64 {
                g.pf_scratch.as_mut().unwrap().max_b = cap;
                g.reset().unwrap();
                let t0 = Instant::now();
                let _ = g.forward_prefill(&p, true).expect("pf");
                t0.elapsed().as_secs_f64() * 1e3
            };
            // Warmup both
            let _ = time_with_cap(&mut gpu, 2048);
            let _ = time_with_cap(&mut gpu, cand_b);
            let mut a_v = Vec::new();
            let mut b_v = Vec::new();
            let mut wins = 0usize;
            for r in 0..5 {
                let (ta, tb) = if r % 2 == 0 {
                    let a1 = time_with_cap(&mut gpu, 2048);
                    let b1 = time_with_cap(&mut gpu, cand_b);
                    let b2 = time_with_cap(&mut gpu, cand_b);
                    let a2 = time_with_cap(&mut gpu, 2048);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                } else {
                    let b1 = time_with_cap(&mut gpu, cand_b);
                    let a1 = time_with_cap(&mut gpu, 2048);
                    let a2 = time_with_cap(&mut gpu, 2048);
                    let b2 = time_with_cap(&mut gpu, cand_b);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                };
                if tb < ta {
                    wins += 1;
                }
                a_v.push(ta);
                b_v.push(tb);
            }
            let am = a_v.iter().sum::<f64>() / a_v.len() as f64;
            let bm = b_v.iter().sum::<f64>() / b_v.len() as f64;
            println!("[1179-ABBA len={n} {tag}] base={am:.2}ms cand={bm:.2}ms speedup={:+.2}% ({wins}/5)",
                (am / bm - 1.0) * 100.0);
        }
    }
    gpu.pf_scratch.as_mut().unwrap().max_b = 8192;
    assert_eq!(
        mismatch_cnt, 0,
        "found {mismatch_cnt} 0-ULP boundary mismatches!"
    );
}

#[test]
#[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR (+ optional LEANSONIC_DFLASH2_DIR)"]
fn probe_live_split_prefix_reuse_1193() {
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let max_ctx: usize = std::env::var("Q4_1193_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_752);
    let max_m: usize = std::env::var("Q4_1193_MAX_M")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.pf_scratch = None;
    gpu.pf_scratch = Some(
        Q4PrefillScratch::alloc_with_cap_override(
            &gpu.ctx,
            false,
            false,
            false,
            0,
            Some(max_m),
            Some(max_m),
        )
        .expect("alloc scratch"),
    );
    let logits_sha = |g: &Qwen4GpuEngine| -> String {
        let v = g.read_logits().expect("read_logits");
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        crate::sha256::sha256_hex(&b)
    };
    let make_seq = |n: usize| -> Vec<u32> { (0..n).map(|i| 1000 + (i % 30_000) as u32).collect() };
    let run_case = |g: &mut Qwen4GpuEngine,
                    m: usize,
                    k: usize,
                    t: usize,
                    gen: usize|
     -> (String, Vec<u32>, String, f64, bool) {
        let full = make_seq(k + t);
        g.pf_scratch.as_mut().unwrap().max_b = m;
        // Cold reference: [0 .. k+t]
        g.reset_slot(0).unwrap();
        let mut cur = g.prefill_slot_chunk(0, &full, true).expect("cold pf");
        let cold_s0 = logits_sha(g);
        let mut cold_toks = Vec::with_capacity(gen);
        for step in 0..gen {
            cold_toks.push(cur);
            if step + 1 < gen {
                cur = g.forward_token(cur, true).expect("cold dec");
            }
        }
        let cold_se = logits_sha(g);

        // Split reuse: prefill [..k], release (no decode), resume [k..]
        g.reset_slot(0).unwrap();
        let _ = g.prefill_slot_chunk(0, &full[..k], false).expect("pfx pf");
        assert_eq!(g.slot_pos(0), k);
        assert!(!g.slot_has_decode_tokens(0));
        let t0 = Instant::now();
        let mut scur = g.prefill_slot_chunk(0, &full[k..], true).expect("sfx pf");
        let _ = g.ctx.sync_compute();
        let sfx_ms = t0.elapsed().as_secs_f64() * 1e3;
        let sp_s0 = logits_sha(g);
        let mut sp_toks = Vec::with_capacity(gen);
        for step in 0..gen {
            sp_toks.push(scur);
            if step + 1 < gen {
                scur = g.forward_token(scur, true).expect("sp dec");
            }
        }
        let sp_se = logits_sha(g);
        let ok = cold_s0 == sp_s0 && cold_toks == sp_toks && cold_se == sp_se;
        println!(
            "[1193] M={m} K={k} t={t} T={} | 0ULP={} (s0={} tok={} se={}) sfx_ms={sfx_ms:.2}",
            k + t,
            if ok { "PASS" } else { "FAIL" },
            cold_s0 == sp_s0,
            cold_toks == sp_toks,
            cold_se == sp_se
        );
        (sp_s0, sp_toks, sp_se, sfx_ms, ok)
    };

    let ms: Vec<usize> = std::env::var("Q4_1193_MS")
        .unwrap_or_else(|_| format!("{max_m}"))
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let mut bad = 0usize;
    for m in ms {
        // Main case + #1032 boundary-cross case K=6080, t=80
        for (k, t) in [(6144usize, 16usize), (6080, 80)] {
            if k + t <= max_ctx && !run_case(&mut gpu, m, k, t, 32).4 {
                bad += 1;
            }
        }
        // Tail sweep on K=6144
        for t in [1usize, 2, 3, 16, 31, 32, 33, 64] {
            if 6144 + t <= max_ctx && !run_case(&mut gpu, m, 6144, t, 32).4 {
                bad += 1;
            }
        }
        // K sweep at t=16 (2048 multiples and +/-64)
        for k in [
            1984usize, 2048, 2112, 4032, 4096, 4160, 6080, 6144, 6208, 8128, 8192, 8256, 10176,
            10240,
        ] {
            if k + 16 <= max_ctx && !run_case(&mut gpu, m, k, 16, 32).4 {
                bad += 1;
            }
        }
        // ABBA 12 pairs for primary case (M=8192 or max_m, K=6144, t=16)
        if m == 8192 || m == max_m {
            let full = make_seq(6144 + 16);
            gpu.pf_scratch.as_mut().unwrap().max_b = m;
            let time_cold = |g: &mut Qwen4GpuEngine| -> f64 {
                g.reset_slot(0).unwrap();
                let t0 = Instant::now();
                let _ = g.prefill_slot_chunk(0, &full, true).expect("cold");
                let _ = g.read_logits().expect("rl");
                t0.elapsed().as_secs_f64() * 1e3
            };
            let time_reuse = |g: &mut Qwen4GpuEngine| -> f64 {
                g.reset_slot(0).unwrap();
                let _ = g.prefill_slot_chunk(0, &full[..6144], false).expect("pfx");
                let _ = g.ctx.sync_compute();
                let t0 = Instant::now();
                let _ = g.prefill_slot_chunk(0, &full[6144..], true).expect("sfx");
                let _ = g.read_logits().expect("rl");
                t0.elapsed().as_secs_f64() * 1e3
            };
            let _ = time_cold(&mut gpu);
            let _ = time_reuse(&mut gpu);
            let (mut ca, mut rb, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for r in 0..12 {
                let (a, b) = if r % 2 == 0 {
                    let a1 = time_cold(&mut gpu);
                    let b1 = time_reuse(&mut gpu);
                    let b2 = time_reuse(&mut gpu);
                    let a2 = time_cold(&mut gpu);
                    (0.5 * (a1 + a2), 0.5 * (b1 + b2))
                } else {
                    let b1 = time_reuse(&mut gpu);
                    let a1 = time_cold(&mut gpu);
                    let a2 = time_cold(&mut gpu);
                    let b2 = time_reuse(&mut gpu);
                    (0.5 * (a1 + a2), 0.5 * (b1 + b2))
                };
                if b < a {
                    wins += 1;
                }
                ca.push(a);
                rb.push(b);
            }
            ca.sort_by(|x, y| x.total_cmp(y));
            rb.sort_by(|x, y| x.total_cmp(y));
            let am = ca[ca.len() / 2];
            let bm = rb[rb.len() / 2];
            println!(
                "[1193-ABBA] M={m} K=6144 t=16 | cold_med={am:.2}ms reuse_med={bm:.2}ms delta={:+.2}% wins={wins}/12",
                (bm / am - 1.0) * 100.0
            );
        }
    }
    println!("[1193-SUMMARY] bad={bad}");
}

#[test]
#[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR (+ optional LEANSONIC_Q4_ADAPTIVE_Q6)"]
fn probe_tail_only_prefill_1207() {
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let max_ctx: usize = std::env::var("Q4_1207_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_752);
    let max_m: usize = std::env::var("Q4_1207_MAX_M")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let q6 = std::env::var("LEANSONIC_Q4_ADAPTIVE_Q6").unwrap_or_else(|_| "0".into());
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
    gpu.pf_scratch = None;
    gpu.pf_scratch = Some(
        Q4PrefillScratch::alloc_with_cap_override(
            &gpu.ctx,
            false,
            false,
            false,
            0,
            Some(max_m),
            Some(max_m),
        )
        .expect("alloc scratch"),
    );
    let logits_sha = |g: &Qwen4GpuEngine| -> String {
        let v = g.read_logits().expect("read_logits");
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        crate::sha256::sha256_hex(&b)
    };
    let make_seq = |n: usize| -> Vec<u32> { (0..n).map(|i| 1000 + (i % 30_000) as u32).collect() };
    let gen_greedy = |g: &mut Qwen4GpuEngine, mut cur: u32, gen: usize| -> (Vec<u32>, String) {
        let mut toks = Vec::with_capacity(gen);
        for step in 0..gen {
            toks.push(cur);
            if step + 1 < gen {
                cur = g.forward_token(cur, true).expect("dec");
            }
        }
        (toks, logits_sha(g))
    };
    let ms: Vec<usize> = std::env::var("Q4_1207_MS")
        .unwrap_or_else(|_| format!("{max_m}"))
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    for m in ms {
        gpu.pf_scratch.as_mut().unwrap().max_b = m;
        for k in [2048usize, 4096, 6144, 8192] {
            for t in [1usize, 2] {
                if k + t > max_ctx {
                    continue;
                }
                let full = make_seq(k + t);
                // R: cold monolithic
                gpu.reset_slot(0).unwrap();
                let rc = gpu.prefill_slot_chunk(0, &full, true).expect("cold");
                let r0 = logits_sha(&gpu);
                let (rtoks, re) = gen_greedy(&mut gpu, rc, 32);

                // A: existing forward_token path
                gpu.reset_slot(0).unwrap();
                let _ = gpu.prefill_slot_chunk(0, &full[..k], false).expect("pfx");
                let ac = gpu.prefill_slot_chunk(0, &full[k..], true).expect("a sfx");
                let a0 = logits_sha(&gpu);
                let (atoks, ae) = gen_greedy(&mut gpu, ac, 32);
                let a_ok = r0 == a0 && rtoks == atoks && re == ae;

                // B: tail-only prefill path (bypasses forward_token)
                gpu.reset_slot(0).unwrap();
                let _ = gpu.prefill_slot_chunk(0, &full[..k], false).expect("pfx");
                let bc = gpu
                    .prefill_slot_chunk_tail_only(0, &full[k..], true)
                    .expect("b sfx");
                let b0 = logits_sha(&gpu);
                let b_has_dec = gpu.slot_has_decode_tokens(0);
                let (btoks, be) = gen_greedy(&mut gpu, bc, 32);
                let b_ok = r0 == b0 && rtoks == btoks && re == be && !b_has_dec;
                println!(
                    "[1207-PARITY] q6={q6} M={m} K={k} t={t} | A(fwd_tok)={} (s0={} tok={} se={}) | B(tail_pf)={} (s0={} tok={} se={} has_dec={b_has_dec})",
                    if a_ok { "PASS" } else { "FAIL" },
                    r0 == a0,
                    rtoks == atoks,
                    re == ae,
                    if b_ok { "PASS" } else { "FAIL" },
                    r0 == b0,
                    rtoks == btoks,
                    re == be
                );

                // ABBA 12 pairs R vs B on primary targets (K=6144/8192)
                if b_ok && (k == 6144 || k == 8192) {
                    let time_r = |g: &mut Qwen4GpuEngine| -> f64 {
                        g.reset_slot(0).unwrap();
                        let t0 = Instant::now();
                        let _ = g.prefill_slot_chunk(0, &full, true).expect("cold");
                        let _ = g.read_logits().expect("rl");
                        t0.elapsed().as_secs_f64() * 1e3
                    };
                    let time_b = |g: &mut Qwen4GpuEngine| -> f64 {
                        g.reset_slot(0).unwrap();
                        let _ = g.prefill_slot_chunk(0, &full[..k], false).expect("pfx");
                        let _ = g.ctx.sync_compute();
                        let t0 = Instant::now();
                        let _ = g
                            .prefill_slot_chunk_tail_only(0, &full[k..], true)
                            .expect("sfx");
                        let _ = g.read_logits().expect("rl");
                        t0.elapsed().as_secs_f64() * 1e3
                    };
                    let _ = time_r(&mut gpu);
                    let _ = time_b(&mut gpu);
                    let (mut ra, mut bb, mut wins) = (Vec::new(), Vec::new(), 0usize);
                    for r in 0..12 {
                        let (a, b) = if r % 2 == 0 {
                            let a1 = time_r(&mut gpu);
                            let b1 = time_b(&mut gpu);
                            let b2 = time_b(&mut gpu);
                            let a2 = time_r(&mut gpu);
                            (0.5 * (a1 + a2), 0.5 * (b1 + b2))
                        } else {
                            let b1 = time_b(&mut gpu);
                            let a1 = time_r(&mut gpu);
                            let a2 = time_r(&mut gpu);
                            let b2 = time_b(&mut gpu);
                            (0.5 * (a1 + a2), 0.5 * (b1 + b2))
                        };
                        if b < a {
                            wins += 1;
                        }
                        ra.push(a);
                        bb.push(b);
                    }
                    ra.sort_by(|x, y| x.total_cmp(y));
                    bb.sort_by(|x, y| x.total_cmp(y));
                    let rm = ra[ra.len() / 2];
                    let bm = bb[bb.len() / 2];
                    println!(
                        "[1207-ABBA] q6={q6} M={m} K={k} t={t} | cold_med={rm:.2}ms tail_pf_med={bm:.2}ms delta={:+.2}% wins={wins}/12",
                        (bm / rm - 1.0) * 100.0
                    );
                }
            }
        }
    }
}

/// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1348`
/// (`#1262` non-final prefill early-stop on Qwen4 L39).
#[test]
#[ignore = "requires physical Blackwell GPU and canonical Qwen4 weights"]
fn gpu_1348_qwen4_prefill_early_stop_0ulp_abba() {
    let rounds: usize = std::env::var("BENCH_1348_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let median_f64 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let dir = std::env::var("Q4_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 32768)
        .expect("load Qwen4GpuEngine");
    let prompt: Vec<u32> = (0usize..16384)
        .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
        .collect();
    let run = |eng: &mut Qwen4GpuEngine, on: bool| -> (f64, Vec<u32>) {
        eng.hot_env.prefill_early_stop = on;
        eng.reset_slot(0).unwrap();
        let t0 = std::time::Instant::now();
        let first = eng.prefill_slot_chunk(0, &prompt, true).unwrap();
        let tps = (prompt.len() as f64) / t0.elapsed().as_secs_f64();
        let mut out = vec![first];
        let mut cur = first;
        for _ in 0..8 {
            cur = eng.forward_token(cur, true).unwrap();
            out.push(cur);
        }
        (tps, out)
    };
    let (_, seq_a) = run(&mut eng, false);
    let (_, seq_b) = run(&mut eng, true);
    assert_eq!(seq_a, seq_b, "Qwen4 #1348 0-ULP mismatch!");
    let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
    for _ in 0..rounds {
        let (a1, s1) = run(&mut eng, false);
        let (b1, s2) = run(&mut eng, true);
        let (b2, s3) = run(&mut eng, true);
        let (a2, s4) = run(&mut eng, false);
        assert_eq!(s1, seq_a);
        assert_eq!(s2, seq_a);
        assert_eq!(s3, seq_a);
        assert_eq!(s4, seq_a);
        if (b1 + b2) > (a1 + a2) {
            wins += 1;
        }
        ta.extend_from_slice(&[a1, a2]);
        tb.extend_from_slice(&[b1, b2]);
    }
    let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
    println!(
        "[1348-ABBA] Qwen4 16K prefill   : A={ma:8.1} -> B={mb:8.1} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
        (mb - ma) / ma * 100.0
    );
}

/// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1347`:
/// Qwen4 QSA 4-step KV prefetch unrolling (`kQ4KvFlagPrefetchU4 = 0x200`) at long context.
#[test]
#[ignore = "requires physical Blackwell GPU and canonical Qwen4 weights"]
fn gpu_1347_qwen4_qsa_prefetch_u4_0ulp_abba() {
    let rounds: usize = std::env::var("BENCH_1347_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let ctx_len: usize = std::env::var("BENCH_1347_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);
    let gen_steps: usize = std::env::var("BENCH_1347_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let median_f64 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let dir = std::env::var("Q4_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), ctx_len + 4096)
        .expect("load Qwen4GpuEngine");
    let prompt: Vec<u32> = (0usize..ctx_len)
        .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
        .collect();
    let set_u4 = |eng: &mut Qwen4GpuEngine, on: bool| {
        if eng.hot_env.qsa_prefetch_u4 != on {
            eng.hot_env.qsa_prefetch_u4 = on;
            eng.decode_graph_logits = [None, None];
            eng.decode_graph_nologits = [None, None];
        }
    };
    // 1. Exact 0-ULP verification on identical KV state (logits + 16 greedy tokens).
    let parity_run = |eng: &mut Qwen4GpuEngine, on: bool| -> (Vec<u32>, Vec<u32>) {
        set_u4(eng, on);
        eng.reset_slot(0).unwrap();
        let first = eng.prefill_slot_chunk(0, &prompt, true).unwrap();
        let mut out = vec![first];
        let mut cur = first;
        let mut logits_bits = Vec::new();
        for s in 0..16 {
            cur = eng.forward_token(cur, s == 0).unwrap();
            if s == 0 {
                let lg = eng.read_logits().unwrap();
                logits_bits = lg.iter().map(|v| v.to_bits()).collect();
            }
            out.push(cur);
        }
        (out, logits_bits)
    };
    let (seq_a, lg_a) = parity_run(&mut eng, false);
    let (seq_b, lg_b) = parity_run(&mut eng, true);
    assert_eq!(lg_a, lg_b, "Qwen4 #1347 0-ULP FP32 logits mismatch!");
    assert_eq!(seq_a, seq_b, "Qwen4 #1347 0-ULP token sequence mismatch!");

    // 2. Symmetric N=6 ABBA decode timing on warm long-context KV cache.
    let mut cur_tok = *seq_b.last().unwrap();
    let mut measure_arm = |eng: &mut Qwen4GpuEngine, on: bool| -> f64 {
        set_u4(eng, on);
        // Warmup 2 steps (captures CUDA graph for this mode)
        for _ in 0..2 {
            cur_tok = eng.forward_token(cur_tok, false).unwrap();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..gen_steps {
            cur_tok = eng.forward_token(cur_tok, false).unwrap();
        }
        (gen_steps as f64) / t0.elapsed().as_secs_f64()
    };
    let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
    for _ in 0..rounds {
        let a1 = measure_arm(&mut eng, false);
        let b1 = measure_arm(&mut eng, true);
        let b2 = measure_arm(&mut eng, true);
        let a2 = measure_arm(&mut eng, false);
        if (b1 + b2) > (a1 + a2) {
            wins += 1;
        }
        ta.extend_from_slice(&[a1, a2]);
        tb.extend_from_slice(&[b1, b2]);
    }
    let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
    println!(
        "[1347-ABBA] Qwen4 ctx={ctx_len} kv_mode={} decode: A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
        eng.kv_mode,
        (mb - ma) / ma * 100.0
    );
}

/// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1351` Part A1:
/// Qwen4 unified NVFP4 offload Resident-First MoE wave split (`#1319` rollout).
/// Run with `LEANSONIC_MAX_RESIDENT_LAYERS=12` (or `LEANSONIC_VRAM_BUDGET_MIB=16384`) to exercise
/// mixed VRAM-hit + PCIe-miss unified cache waves.
#[test]
#[ignore = "requires physical Blackwell GPU and canonical Qwen4 weights"]
fn gpu_1351_qwen4_resident_first_moe_0ulp_abba() {
    let rounds: usize = std::env::var("BENCH_1351_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_steps: usize = std::env::var("BENCH_1351_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let median_f64 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let dir = std::env::var("Q4_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 4096)
        .expect("load Qwen4GpuEngine");
    let prompt: Vec<u32> = (0usize..256)
        .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
        .collect();
    let run_arm =
        |eng: &mut Qwen4GpuEngine, rf: bool, n_toks: usize| -> (f64, Vec<u32>, Vec<u32>) {
            eng.hot_env.moe_resident_first = rf;
            eng.reset_slot(0).unwrap();
            let first = eng.prefill_slot_chunk(0, &prompt, true).unwrap();
            let mut out = vec![first];
            let mut cur = first;
            let mut logits_bits = Vec::new();
            let t0 = std::time::Instant::now();
            for s in 0..n_toks {
                cur = eng.forward_token(cur, s == 0).unwrap();
                if s == 0 {
                    let lg = eng.read_logits().unwrap();
                    logits_bits = lg.iter().map(|v| v.to_bits()).collect();
                }
                out.push(cur);
            }
            let tps = (n_toks as f64) / t0.elapsed().as_secs_f64();
            (tps, out, logits_bits)
        };
    // Warmup + exact 0-ULP parity (FP32 logits + 16 greedy tokens)
    let (_, seq_a, lg_a) = run_arm(&mut eng, false, 16);
    let (_, seq_b, lg_b) = run_arm(&mut eng, true, 16);
    assert_eq!(
        lg_a, lg_b,
        "Qwen4 #1351 Resident-First 0-ULP logits mismatch!"
    );
    assert_eq!(
        seq_a, seq_b,
        "Qwen4 #1351 Resident-First 0-ULP token mismatch!"
    );

    // N=6 interleaved ABBA
    let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
    for _ in 0..rounds {
        let (a1, s1, _) = run_arm(&mut eng, false, gen_steps);
        let (b1, s2, _) = run_arm(&mut eng, true, gen_steps);
        let (b2, s3, _) = run_arm(&mut eng, true, gen_steps);
        let (a2, s4, _) = run_arm(&mut eng, false, gen_steps);
        assert_eq!(s1, s2, "Qwen4 #1351 ABBA 0-ULP mismatch");
        assert_eq!(s2, s3, "Qwen4 #1351 ABBA 0-ULP mismatch");
        assert_eq!(s3, s4, "Qwen4 #1351 ABBA 0-ULP mismatch");
        if (b1 + b2) > (a1 + a2) {
            wins += 1;
        }
        ta.extend_from_slice(&[a1, a2]);
        tb.extend_from_slice(&[b1, b2]);
    }
    let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
    println!(
        "[1351-Q4-RF-ABBA] Qwen4 offload decode ({gen_steps} tok): A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
        (mb - ma) / ma * 100.0
    );
}
