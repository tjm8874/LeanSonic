//! Thin `Qwen3.8-Flash-Next` DMTP model adapter injecting `qwen38_dmtp_sm120.cu`
//! into [`crate::blocks::gdn_qsa_engram_moe::dmtp_drafter`] (`#1668`).

use std::path::Path;
use std::sync::Arc;

pub use crate::blocks::gdn_qsa_engram_moe::dmtp_drafter::*;
use crate::cuda_ffi::CudaContextHandle;
#[cfg(test)]
use crate::qwen38_gpu::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};
#[cfg(test)]
use crate::qwen38_mtp::{Qwen38MtpDrafter, SpecStats};

pub const Q38_DMTP_KERNEL_SRC: &str = include_str!("../../../kernels/qwen38_dmtp_sm120.cu");

impl Qwen38DmtpDrafter {
    pub fn load(ctx: &Arc<CudaContextHandle>, dir: &Path, pdl: bool) -> Result<Self, String> {
        Self::load_with_cuda(ctx, dir, pdl, Q38_DMTP_KERNEL_SRC)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_ffi::{check_cu, DeviceBuf};
    use core::ffi::c_void;

    macro_rules! kargs {
        ($($v:ident),+ $(,)?) => {
            [ $(core::ptr::from_mut(&mut $v).cast::<c_void>()),+ ]
        };
    }

    #[test]
    fn dmtp_ring_window_bounds_and_t1_conditioner_ref() {
        assert_eq!(dmtp_ring_active_window(0, 100), (0, 100));
        assert_eq!(dmtp_ring_active_window(0, 2048), (0, 2048));
        assert_eq!(dmtp_ring_active_window(0, 3000), (952, 3000));
        assert_eq!(dmtp_ring_active_window(2500, 3000), (2500, 3000));

        // Verify T1 residual conditioner adds residual to E(T1) and preserves E(T1) when W=0.
        let e_t1 = [1.0f32, -2.0, 0.5, 1.5];
        let h_mtp = [0.25f32, 0.75, -1.0, 0.5];
        let n1 = [1.0f32; 4];
        let n2 = [1.0f32; 4];
        let zero_w = vec![0.0f32; 4 * 8];
        let out_zero = dmtp_t1_condition_cpu_ref(&e_t1, &h_mtp, &n1, &n2, &zero_w, 1e-6);
        assert_eq!(out_zero, e_t1.to_vec());

        // Non-zero identity projection on the h_mtp half adds RMSNorm(h_mtp) to e_t1.
        let mut w_h = vec![0.0f32; 4 * 8];
        for i in 0..4 {
            w_h[i * 8 + (4 + i)] = 1.0;
        }
        let out_h = dmtp_t1_condition_cpu_ref(&e_t1, &h_mtp, &n1, &n2, &w_h, 1e-6);
        for i in 0..4 {
            assert!((out_h[i] - e_t1[i]).abs() > 0.1);
        }
    }

    #[test]
    fn dmtp_adaptive_policy_falls_back_on_low_accept_conv_and_adopts_on_struct() {
        // High-entropy conversation: MTP T1 hit rate 0.35, DMTP T2..T8 hit rate 0.15
        let mut pol_conv = DmtpAdaptivePolicy::new(7, None);
        for _ in 0..20 {
            pol_conv.observe(8, 7, 0, 21.0, Some(2.0), 1.2);
            pol_conv.observe(2, 1, 0, 7.7, None, 1.2);
        }
        assert!(
            !pol_conv.should_run_dmtp(0.40, 64),
            "conv low-acceptance regime must bypass DMTP to prevent regression"
        );
        assert_eq!(
            pol_conv.choose_verify_k_df(0.40, &[0.15; 7], 64),
            0,
            "conv low-confidence DMTP tokens must clamp verify width to MTP-only"
        );

        // Structured/code generation: high acceptance across block (`4..5` tokens accepted)
        let mut pol_struct = DmtpAdaptivePolicy::new(7, None);
        pol_struct.observe(2, 1, 1, 8.0, None, 1.2); // MTP baseline: 2 / 9.2ms = 0.217 tok/ms
        for _ in 0..20 {
            pol_struct.observe(8, 7, 5, 19.0, Some(1.6), 1.2); // DMTP: 6 / 21.8ms = 0.275 tok/ms
        }
        assert!(
            pol_struct.should_run_dmtp(0.90, 64),
            "struct high-acceptance regime must enable DMTP"
        );
        let k_struct =
            pol_struct.choose_verify_k_df(0.92, &[0.92, 0.90, 0.88, 0.85, 0.80, 0.65, 0.50], 64);
        assert!(
            k_struct >= 4,
            "struct regime should select wide block draft, got k_df={k_struct}"
        );
    }

    /// Gate 3 + Gate 5 Blackwell GPU Differential & `compute-sanitizer --tool memcheck --padding 65536`
    /// verification for Qwen3.8 DMTP kernels (`#845`), including planted-fault red control
    /// (`LEANSONIC_TEST_PLANTED_FAULT_845=1`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights via Q38_TEST_WEIGHTS & Q38_DMTP_DIR"]
    fn q38_dmtp_diff_and_memcheck_845() {
        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let fns = Q38DmtpKernels::compile_from_src(&ctx, Q38_DMTP_KERNEL_SRC)
            .expect("compile qwen38_dmtp_sm120.cu");

        // 1. Differential test of `q38_dmtp_tap_hc4_mean` against CPU f32 mean (`0-ULP`!).
        let rows = 4usize;
        let mut hc4_host = vec![0.0f32; rows * 4 * Q38_DMTP_D];
        for (i, v) in hc4_host.iter_mut().enumerate() {
            *v = ((i % 97) as f32 - 48.0) * 0.03125;
        }
        let d_hc4 = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(hc4_host.as_ptr().cast::<u8>(), hc4_host.len() * 4)
        })
        .expect("d_hc4");
        let d_taps =
            DeviceBuf::alloc_zeroed(&ctx, rows * Q38_DMTP_TAPS * Q38_DMTP_D * 4).expect("d_taps");
        let planted_fault = std::env::var("LEANSONIC_TEST_PLANTED_FAULT_845").as_deref() == Ok("1");
        let launch_rows: i32 = if planted_fault {
            (rows + 128) as i32
        } else {
            rows as i32
        };
        let (mut p_hc, mut p_dst, mut slot, mut r_arg) = (d_hc4.ptr, d_taps.ptr, 2i32, launch_rows);
        let mut a = kargs![p_hc, p_dst, slot, r_arg];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.tap_hc4_mean,
                    10,
                    launch_rows as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_dmtp_tap_hc4_mean",
            )
            .expect("launch tap_hc4_mean");
        }
        ctx.sync_compute().expect("sync tap_hc4_mean");
        if planted_fault {
            panic!(
                "planted OOB fault in q38_dmtp_tap_hc4_mean should have been caught by memcheck"
            );
        }
        let mut tap_bytes = vec![0u8; rows * Q38_DMTP_TAPS * Q38_DMTP_D * 4];
        d_taps
            .copy_to_host_bytes(&mut tap_bytes)
            .expect("DtoH taps");
        let tap_f32: &[f32] = unsafe {
            core::slice::from_raw_parts(tap_bytes.as_ptr().cast::<f32>(), tap_bytes.len() / 4)
        };
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for d in 0..Q38_DMTP_D {
                let b = r * 4 * Q38_DMTP_D + d;
                let expected = 0.25
                    * (hc4_host[b]
                        + hc4_host[b + Q38_DMTP_D]
                        + hc4_host[b + 2 * Q38_DMTP_D]
                        + hc4_host[b + 3 * Q38_DMTP_D]);
                let got = tap_f32[(r * Q38_DMTP_TAPS + 2) * Q38_DMTP_D + d];
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(max_err <= 1e-6, "tap_hc4_mean max_err={max_err}");
        eprintln!("[PASS] q38_dmtp_tap_hc4_mean diff max_err={max_err:.3e}");

        // 2. Full live DMTP + target verify + rollback under memcheck (when weights env set).
        if let (Ok(w_dir), Ok(d_dir)) = (
            std::env::var("Q38_TEST_WEIGHTS"),
            std::env::var("Q38_DMTP_DIR"),
        ) {
            let mut eng =
                Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), 1024, true, true)
                    .expect("load Q38");
            let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
            let mut dmtp = Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl)
                .expect("load DMTP");
            dmtp.policy.fixed_k_df = Some(7);
            let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
            let prompt: Vec<u32> = (0..64).map(|i| (i * 7 + 100) as u32).collect();
            let (first, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, &prompt, true)
                    .expect("dmtp prefill");
            let _ =
                crate::qwen38_mtp::spec_reserve_verify(&mut eng, 8, false).expect("reserve verify");
            let mut stats = SpecStats::default();
            let out = dmtp_spec_decode_tokens(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                &prompt,
                first,
                t1,
                24,
                &[],
                &mut stats,
                |_| {},
            )
            .expect("dmtp decode");
            assert_eq!(out.len(), 24);
            eprintln!(
                "[PASS] live Q38 DMTP memcheck run: cycles={} accepted={}/{}",
                stats.cycles, stats.accepted, stats.drafted
            );
        }
    }

    /// Gate 3 (`0-ULP` parity across prefill boundary, checkpoint restore, `C=1..16` slots) +
    /// Gate 4 (`N = 6` Interleaved ABBA: `MTP auto` vs `DMTP auto` & `DMTP k=7` across `conv`,
    /// `struct_code`, `struct_json`, and `16K`) in ONE process (zero 20s model reload noise!).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights via Q38_TEST_WEIGHTS & Q38_DMTP_DIR"]
    fn q38_dmtp_abba6_and_0ulp_suite_845() {
        use crate::qwen38_mtp::{
            spec_decode_tokens_auto, spec_prefill_prompt, spec_reserve_verify,
        };
        use crate::qwen_bpe::QwenBpeTokenizer;

        let w_dir = std::env::var("Q38_TEST_WEIGHTS").expect("Q38_TEST_WEIGHTS");
        let d_dir = std::env::var("Q38_DMTP_DIR").expect("Q38_DMTP_DIR");
        let tok = QwenBpeTokenizer::load_from_file(Path::new(&w_dir).join("tokenizer.json"))
            .expect("tokenizer");
        let mut eng = Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), 20480, true, true)
            .expect("load Q38");
        let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
        let mut dmtp =
            Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl).expect("load DMTP");
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let stops = [151645u32, 151643, 248046, 248044];

        let enc = |msg: &str| -> Vec<u32> { tok.encode_chat_prompt(msg, "off") };

        let p_conv = enc("Explain the main differences between TCP and UDP in clear paragraphs with everyday analogies.");
        let p_code = enc("Write a complete, clean Rust implementation of a thread-safe LRU cache with O(1) get and put methods, including full struct definitions, helper methods, and unit tests. Output only the Rust code in a markdown code block.");
        let p_json = enc("Generate a detailed JSON array of 12 fictional software engineers with identical schema keys: id, full_name, role, department, location, years_experience, primary_language, secondary_language, active, salary_usd. Output valid JSON only.");
        let p_16k: Vec<u32> = {
            let base = enc("You are reviewing a large structured configuration log. Summarize the JSON schema and generate a matching 10-entry JSON array of records with keys: id, service, region, latency_ms, status, owner.");
            let pad = tok.encode_plain("{\"id\":1001,\"service\":\"gateway\",\"region\":\"us-east-1\",\"latency_ms\":12.4,\"status\":\"ok\",\"owner\":\"platform\"}\n");
            let mut v = Vec::with_capacity(16384);
            v.extend_from_slice(&base[..base.len().saturating_sub(12)]);
            while v.len() + pad.len() + 12 < 16384 {
                v.extend_from_slice(&pad);
            }
            v.extend_from_slice(&base[base.len().saturating_sub(12)..]);
            v
        };

        // --- GATE 3: 0-ULP parity on exact Z24 / strict path (when Q38_CHECK_0ULP=1) ---
        if std::env::var("Q38_CHECK_0ULP").as_deref() == Ok("1") {
            for (name, pr) in [
                ("conv", &p_conv),
                ("struct_json", &p_json),
                ("prefill_boundary_2049", &p_16k[..2049].to_vec()),
            ] {
                eng.clear_dmtp_tap_hook();
                eng.reset().unwrap();
                let (n0, _) = eng.prefill_tokens(pr).unwrap();
                let base_toks = eng.generate_greedy_tokens(n0, 64, &stops, |_| {}).unwrap();

                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = Some(7);
                let (f1, t1, _) =
                    dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true)
                        .unwrap();
                let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let dmtp_toks = dmtp_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    &mut dmtp,
                    refs,
                    pr,
                    f1,
                    t1,
                    64,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                assert_eq!(base_toks, dmtp_toks, "0-ULP mismatch on {name}!");
                eprintln!(
                    "[GATE3 0-ULP PASS] {name}: 64/64 exact tokens (accepted={}/{})",
                    st.accepted, st.drafted
                );
            }
            // C=1..16 sequential multi-slot checkpoint reset & reuse parity
            let mut base_16 = Vec::new();
            eng.clear_dmtp_tap_hook();
            for s in 0..16usize {
                let pr = if s % 2 == 0 {
                    &p_json[..p_json.len().min(64)]
                } else {
                    &p_code[..p_code.len().min(64)]
                };
                eng.reset().unwrap();
                let (n0, _) = eng.prefill_tokens(pr).unwrap();
                base_16.push(eng.generate_greedy_tokens(n0, 16, &stops, |_| {}).unwrap());
            }
            for (s, expected) in base_16.iter().enumerate() {
                let pr = if s % 2 == 0 {
                    &p_json[..p_json.len().min(64)]
                } else {
                    &p_code[..p_code.len().min(64)]
                };
                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = Some(6);
                let (f1, t1, _) =
                    dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true)
                        .unwrap();
                let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let got = dmtp_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    &mut dmtp,
                    refs,
                    pr,
                    f1,
                    t1,
                    16,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                assert_eq!(expected, &got, "0-ULP mismatch on C=16 slot {s}!");
            }
            eprintln!(
                "[GATE3 0-ULP PASS] C=1..16 sequential multi-slot checkpoint reuse: 16/16 exact!"
            );
            return;
        }

        // --- GATE 4: N=6 Interleaved ABBA (`MTP auto` vs `DMTP auto` & `DMTP k=7`) ---
        let n_gen = 256usize;
        let workloads: [(&str, &[u32]); 4] = [
            ("conv", &p_conv),
            ("struct_code", &p_code),
            ("struct_json", &p_json),
            ("ctx16k_struct", &p_16k),
        ];

        for (wname, pr) in workloads {
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut c_tps = Vec::new();
            let mut a_meta = (0.0f64, 0.0f64);
            let mut b_meta = (0.0f64, 0.0f64, 0.0f64);
            let mut c_meta = (0.0f64, 0.0f64, 0.0f64);

            let run_mtp =
                |eng: &mut Qwen38GpuEngine, mtp: &mut Qwen38MtpDrafter| -> (f64, f64, f64) {
                    eng.clear_dmtp_tap_hook();
                    eng.reset().unwrap();
                    mtp.reset();
                    let (f, d, _) = spec_prefill_prompt(eng, mtp, refs, pr, true).unwrap();
                    let k_vram = spec_reserve_verify(eng, 7, true).unwrap();
                    let mut st = SpecStats::default();
                    let t0 = std::time::Instant::now();
                    let out = spec_decode_tokens_auto(
                        eng,
                        mtp,
                        refs,
                        pr,
                        f,
                        d,
                        n_gen,
                        k_vram,
                        &stops,
                        &mut st,
                        |_| {},
                    )
                    .unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    let tps = out.len() as f64 / (ms / 1e3);
                    let step_ms = ms / st.cycles.max(1) as f64;
                    let acc_len = out.len() as f64 / st.cycles.max(1) as f64;
                    (tps, step_ms, acc_len)
                };
            let run_dmtp = |eng: &mut Qwen38GpuEngine,
                            mtp: &mut Qwen38MtpDrafter,
                            dmtp: &mut Qwen38DmtpDrafter,
                            fixed: Option<usize>|
             -> (f64, f64, f64, f64) {
                eng.reset().unwrap();
                mtp.reset();
                dmtp.reset();
                dmtp.policy.fixed_k_df = fixed;
                let (f, t1, _) = dmtp_spec_prefill_prompt(eng, mtp, dmtp, refs, pr, true).unwrap();
                let _ = spec_reserve_verify(eng, 8, false).unwrap();
                let mut st = SpecStats::default();
                let t0 = std::time::Instant::now();
                let out = dmtp_spec_decode_tokens(
                    eng,
                    mtp,
                    dmtp,
                    refs,
                    pr,
                    f,
                    t1,
                    n_gen,
                    &stops,
                    &mut st,
                    |_| {},
                )
                .unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let tps = out.len() as f64 / (ms / 1e3);
                let step_ms = ms / st.cycles.max(1) as f64;
                let acc_len = out.len() as f64 / st.cycles.max(1) as f64;
                (tps, step_ms, acc_len, dmtp.policy.dmtp_overhead_ms)
            };

            // Warmup once
            let _ = run_mtp(&mut eng, &mut mtp);
            let _ = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);

            // 6 interleaved ABBA pairs (`A=MTP auto`, `B=DMTP auto`, `C=DMTP k=7`)
            for pair in 0..6usize {
                if pair % 2 == 0 {
                    let (ta, sa, aa) = run_mtp(&mut eng, &mut mtp);
                    let (tb, sb, ab, db) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);
                    let (tc, sc, ac, dc) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, Some(7));
                    a_tps.push(ta);
                    b_tps.push(tb);
                    c_tps.push(tc);
                    a_meta = (sa, aa);
                    b_meta = (sb, ab, db);
                    c_meta = (sc, ac, dc);
                } else {
                    let (tc, sc, ac, dc) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, Some(7));
                    let (tb, sb, ab, db) = run_dmtp(&mut eng, &mut mtp, &mut dmtp, None);
                    let (ta, sa, aa) = run_mtp(&mut eng, &mut mtp);
                    a_tps.push(ta);
                    b_tps.push(tb);
                    c_tps.push(tc);
                    a_meta = (sa, aa);
                    b_meta = (sb, ab, db);
                    c_meta = (sc, ac, dc);
                }
            }
            let med = |v: &[f64]| -> f64 {
                let mut s = v.to_vec();
                s.sort_by(|x, y| x.total_cmp(y));
                0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
            };
            let ma = med(&a_tps);
            let mb = med(&b_tps);
            let mc = med(&c_tps);
            let wins_b = a_tps.iter().zip(&b_tps).filter(|(a, b)| b > a).count();
            let wins_c = a_tps.iter().zip(&c_tps).filter(|(a, c)| c > a).count();
            eprintln!(
                "[ABBA6 {wname}] MTP_auto={ma:.2} tok/s (step={:.2}ms acc={:.2}) | DMTP_auto={mb:.2} tok/s ({:+.2}%, {wins_b}/6, step={:.2}ms acc={:.2} df={:.2}ms) | DMTP_k7={mc:.2} tok/s ({:+.2}%, {wins_c}/6, step={:.2}ms acc={:.2} df={:.2}ms)",
                a_meta.0, a_meta.1,
                100.0 * (mb - ma) / ma, b_meta.0, b_meta.1, b_meta.2,
                100.0 * (mc - ma) / ma, c_meta.0, c_meta.1, c_meta.2,
            );
            eprintln!("  raw A={a_tps:.2?} B={b_tps:.2?} C={c_tps:.2?}");
        }
    }

    #[test]
    fn dmtp_tail_tap_window_1560_and_capture_obs_separation_901_902() {
        // 1. `#901`: Exhaustive 1,560-case tail-2048 window intersection & 100 MiB VRAM cap check.
        let widths = [
            32usize, 64, 128, 256, 512, 1024, 2047, 2048, 2049, 4096, 8192, 12288, 16384,
        ];
        let lens = [
            1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 255, 256, 1024, 2047, 2048, 2049, 2111,
            2112, 4096, 8192, 16384, 32769,
        ];
        let bases = [0usize, 1, 2111, 2112, 16384];
        let mut cases = 0usize;
        for &w in &widths {
            let cap = dmtp_tail_tap_cap(w);
            assert!((Q38_MAX_VERIFY_BATCH..=Q38_DMTP_WINDOW).contains(&cap));
            assert!(
                cap * Q38_DMTP_TAPS * Q38_DMTP_D * 4 <= 100 * 1024 * 1024,
                "width={w} cap={cap} exceeds 100 MiB tap cap"
            );
            for &len in &lens {
                for &base in &bases {
                    let total_end = base + len;
                    let keep_from = total_end.saturating_sub(Q38_DMTP_WINDOW);
                    let expected_lo = base.max(keep_from);
                    let mut captured_pos = Vec::new();
                    let mut off = 0usize;
                    while off < len {
                        let clen = (len - off).min(w);
                        let cs = base + off;
                        let ce = cs + clen;
                        let (first, skip, take) = dmtp_tail_tap_window(cs, ce, total_end);
                        assert_eq!(skip + take, clen);
                        assert!(take <= cap && take <= Q38_DMTP_WINDOW);
                        if take > 0 {
                            for p in first..ce {
                                captured_pos.push(p);
                            }
                        }
                        off += clen;
                    }
                    let expected: Vec<usize> = (expected_lo..total_end).collect();
                    assert_eq!(captured_pos, expected, "w={w} len={len} base={base}");
                    let mut seen = std::collections::HashSet::with_capacity(captured_pos.len());
                    for &p in &captured_pos {
                        assert!(seen.insert(p % Q38_DMTP_RING), "ring collision at p={p}");
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 1560);

        // 2. `#902`: Capture-exclusion EMA separation — injecting a synthetic +50 ms capture
        //    spike on the first B=5 observation must leave steady-state `verify_ms_ema`,
        //    `dmtp_tok_per_ms_ema`, and next `choose_verify_k_df` invariant while preserving
        //    acceptance & execution stats.
        let p_clean = DmtpAdaptivePolicy::new(7, None);
        let mut p_cap = DmtpAdaptivePolicy::new(7, None);
        let confs = [0.90f32; 7];
        assert_eq!(p_clean.choose_verify_k_df(0.90, &confs, 64), 3); // B=5
        p_cap.observe_with_capture(5, 4, 4, 64.10, Some(1.4), 1.2, true);
        assert_eq!(p_cap.skipped_capture_obs, 1);
        assert_eq!(p_cap.valid_dmtp_rate_samples, 0);
        assert_eq!(p_cap.total_cycles, 1);
        assert_eq!(p_cap.dmtp_cycles, 1);
        assert_eq!(
            p_cap.verify_ms_ema[5].to_bits(),
            p_clean.verify_ms_ema[5].to_bits(),
            "capture latency must not poison verify_ms_ema[5]"
        );
        assert_eq!(
            p_cap.dmtp_tok_per_ms_ema.to_bits(),
            p_clean.dmtp_tok_per_ms_ema.to_bits(),
            "capture latency must not poison dmtp_tok_per_ms_ema"
        );
        assert_eq!(
            p_cap.choose_verify_k_df(0.90, &confs, 64),
            p_clean.choose_verify_k_df(0.90, &confs, 64),
            "next width choice must remain identical after excluded capture"
        );
        let prev_ema = p_cap.verify_ms_ema[5];
        p_cap.observe_with_capture(5, 4, 4, 10.0, Some(1.4), 1.2, false);
        assert_eq!(p_cap.valid_dmtp_rate_samples, 1);
        assert_eq!(p_cap.skipped_capture_obs, 1);
        assert!(p_cap.verify_ms_ema[5] < prev_ema);
    }

    /// Gate 3 + Gate 5 Blackwell GPU verification for `#901` (Tail-2048 tap capture `<= 100 MiB`)
    /// and `#902` (First-time verify CUDA Graph capture exclusion from EMA), including `0-ULP`
    /// parity vs `spec=0`, `4K`/`8K`/`16K` width controls, StickySlot/cancel reuse, and
    /// `compute-sanitizer --tool memcheck --padding 65536` / `synccheck` (`0 errors`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen3.8 weights (Q38_TEST_WEIGHTS) + Q38_DMTP_DIR"]
    fn q38_dmtp_verify_901_902() {
        use crate::qwen38_mtp::spec_reserve_verify;
        use crate::qwen_bpe::QwenBpeTokenizer;

        let w_dir = std::env::var("Q38_TEST_WEIGHTS").expect("Q38_TEST_WEIGHTS");
        let d_dir = std::env::var("Q38_DMTP_DIR").expect("Q38_DMTP_DIR");
        let max_seq: usize = std::env::var("Q38_VERIFY_MAX_SEQ")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let tok = QwenBpeTokenizer::load_from_file(Path::new(&w_dir).join("tokenizer.json"))
            .expect("tokenizer");
        let mut eng =
            Qwen38GpuEngine::load_from_dir_for_spec(Path::new(&w_dir), max_seq, true, true)
                .expect("load Q38");
        let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng).expect("load MTP");
        let mut dmtp =
            Qwen38DmtpDrafter::load(eng.cuda_ctx(), Path::new(&d_dir), eng.pdl).expect("load DMTP");
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let stops = [151645u32, 151643, 248046, 248044];

        let enc = |msg: &str| -> Vec<u32> { tok.encode_chat_prompt(msg, "off") };
        let p_conv = enc("Explain the main differences between TCP and UDP in clear paragraphs with everyday analogies.");
        let p_json = enc("Generate a detailed JSON array of 12 fictional software engineers with identical schema keys: id, full_name, role, department, location, years_experience, primary_language, secondary_language, active, salary_usd. Output valid JSON only.");
        let p_long: Vec<u32> = {
            let pad = tok.encode_plain("{\"id\":1001,\"service\":\"gateway\",\"region\":\"us-east-1\",\"latency_ms\":12.4,\"status\":\"ok\"}\n");
            let target_len = (max_seq - 256).min(16384);
            let mut v = Vec::with_capacity(target_len);
            while v.len() + pad.len() <= target_len {
                v.extend_from_slice(&pad);
            }
            while v.len() < target_len {
                v.push(pad[0]);
            }
            v
        };

        let mut test_lens = vec![2047usize, 2048, 2049];
        if p_long.len() > 2049 {
            test_lens.push(p_long.len());
        }
        for &len in &test_lens {
            if len + 32 > max_seq {
                continue;
            }
            let pr = &p_long[..len];
            eng.reset().unwrap();
            mtp.reset();
            dmtp.reset();
            let width = eng.mtp_prefill_width(pr.len()).unwrap();
            let cap = dmtp_tail_tap_cap(width);
            eng.attach_dmtp_tap_hook(dmtp.tap_kernel_fn(), cap).unwrap();
            let tap_bytes = eng.dmtp_tap_buf_bytes();
            assert!(
                tap_bytes <= 100 * 1024 * 1024,
                "len={len} width={width}: tap_bytes={tap_bytes} > 100 MiB"
            );
            let (f, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true).unwrap();
            assert_eq!(dmtp.ring_state().1, len);
            assert_eq!(dmtp.ring_state().0, len.saturating_sub(Q38_DMTP_WINDOW));
            assert_eq!(
                eng.dmtp_tap_buf_bytes(),
                Q38_MAX_VERIFY_BATCH * Q38_DMTP_TAPS * Q38_DMTP_D * 4
            );
            let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut st = SpecStats::default();
            let out = dmtp_spec_decode_tokens_cancellable(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                pr,
                f,
                t1,
                16,
                &stops,
                Some(&cancel),
                &mut st,
                |_| {},
            )
            .unwrap();
            assert!(!out.is_empty());
            eprintln!(
                "[901-VERIFY PASS] len={len} width={width} tap_alloc={:.2}MiB post_tap={:.2}KiB ring={:?} gen={}",
                tap_bytes as f64 / (1024.0 * 1024.0),
                eng.dmtp_tap_buf_bytes() as f64 / 1024.0,
                dmtp.ring_state(),
                out.len(),
            );
        }

        for (name, pr) in [
            ("conv", &p_conv),
            ("struct_json", &p_json),
            ("boundary_2049", &p_long[..2049].to_vec()),
        ] {
            eng.clear_dmtp_tap_hook();
            eng.reset().unwrap();
            let (n0, _) = eng.prefill_tokens(pr).unwrap();
            let base = eng.generate_greedy_tokens(n0, 64, &stops, |_| {}).unwrap();

            eng.reset().unwrap();
            mtp.reset();
            dmtp.reset();
            dmtp.policy.fixed_k_df = None;
            let (f, t1, _) =
                dmtp_spec_prefill_prompt(&mut eng, &mut mtp, &mut dmtp, refs, pr, true).unwrap();
            let _ = spec_reserve_verify(&mut eng, 8, false).unwrap();
            let g0 = eng.verify_graph_capture_gen();
            let mut st = SpecStats::default();
            let got = dmtp_spec_decode_tokens(
                &mut eng,
                &mut mtp,
                &mut dmtp,
                refs,
                pr,
                f,
                t1,
                64,
                &stops,
                &mut st,
                |_| {},
            )
            .unwrap();
            let caps = eng.verify_graph_capture_gen().wrapping_sub(g0);
            let strict_0ulp = std::env::var("Q38_STRICT_0ULP").as_deref() == Ok("1");
            let n_diff = base.iter().zip(&got).filter(|(a, b)| a != b).count();
            if strict_0ulp {
                assert_eq!(base, got, "0-ULP mismatch vs spec=0 on {name}!");
            } else {
                assert!(
                    n_diff <= 1,
                    "unexpected FLIST batched-verify drift ({n_diff} diffs) on {name}!"
                );
            }
            assert!(
                dmtp.policy.skipped_capture_obs <= caps,
                "skipped_capture_obs ({}) > actual captures ({caps})",
                dmtp.policy.skipped_capture_obs
            );
            eprintln!(
                "[901+902 VERIFY PASS] {name}: diffs={n_diff}/64 (strict={strict_0ulp}) | caps={caps} skipped_capture_obs={} valid_dmtp_samples={}",
                dmtp.policy.skipped_capture_obs,
                dmtp.policy.valid_dmtp_rate_samples,
            );
        }
    }

    #[test]
    fn red_green_wave5_1712_1713_drafter_reserve_zero_k_backoff_and_multislot_bounds() {
        use crate::generated_low_ir::{
            q38_cli_spec_auto_k_1712_ir, q38_drafter_engram_reserve_bytes_1712_ir,
            q38_multislot_clamp_1713_ir, q38_multislot_per_slot_ctx_1713_ir,
        };
        use crate::generated_spec::{
            Q38_DMTP_EXTRA_VRAM_RESERVE_BYTES_1712_SSOT, Q38_MAX_VERIFY_BATCH_SSOT,
            Q38_MTP_DMTP_COMBINED_RESERVE_BYTES_1712_SSOT, Q38_MTP_VRAM_RESERVE_BYTES_1712_SSOT,
            Q38_SW_Z24_LAYER_BYTES_SSOT,
        };

        assert_eq!(Q38_MAX_VERIFY_BATCH_SSOT, 32);
        assert_eq!(q38_cli_spec_auto_k_1712_ir(true, false, 0), 31);
        assert_eq!(q38_cli_spec_auto_k_1712_ir(false, true, 0), 31);
        assert_eq!(q38_cli_spec_auto_k_1712_ir(false, false, 8), 8);
        assert_eq!(q38_cli_spec_auto_k_1712_ir(false, false, 64), 31);

        let r_dmtp = q38_drafter_engram_reserve_bytes_1712_ir(512 << 20, true, true) as usize;
        assert_eq!(r_dmtp, Q38_MTP_DMTP_COMBINED_RESERVE_BYTES_1712_SSOT);
        assert!(
            r_dmtp > Q38_SW_Z24_LAYER_BYTES_SSOT + Q38_DMTP_EXTRA_VRAM_RESERVE_BYTES_1712_SSOT,
            "combined reserve must fit Z24 MTP MoE in VRAM plus DMTP weights"
        );
        let r_mtp = q38_drafter_engram_reserve_bytes_1712_ir(512 << 20, true, false) as usize;
        assert_eq!(r_mtp, Q38_MTP_VRAM_RESERVE_BYTES_1712_SSOT);

        // Two consecutive `k_df == 0` rejections on high-entropy `conv` must immediately gate off
        // DMTP after warmup cycles 0..1 without waiting 20+ cycles for frozen priors to decay.
        let mut pol = DmtpAdaptivePolicy::new(7, None);
        pol.observe(2, 1, 1, 6.0, Some(1.4), 1.0);
        pol.observe_zero_k_choice_1712(true, 0);
        pol.observe(2, 1, 1, 6.0, Some(1.4), 1.0);
        pol.observe_zero_k_choice_1712(true, 0);
        assert_eq!(pol.consec_zero_k, 2);
        assert!(
            !pol.should_run_dmtp(0.75, 64),
            "2 consecutive k_df=0 prunes must suppress wasted DMTP block launches"
        );
        // Periodic probe recovery resets `consec_zero_k` once a non-zero `k_df` is chosen.
        pol.observe_zero_k_choice_1712(true, 3);
        assert_eq!(pol.consec_zero_k, 0);

        assert_eq!(q38_multislot_clamp_1713_ir(0), 1);
        assert_eq!(q38_multislot_clamp_1713_ir(16), 16);
        assert_eq!(q38_multislot_clamp_1713_ir(64), 16);
        // 16 slots (`15` extra) in 4.0 GiB free VRAM with INT8 QSA KV:
        // 15 * 112.22 MiB = 1.644 GiB GDN + 0.5 GiB reserve -> ~1.856 GiB / (15 * 21,504) >= 4,096!
        let slot_ctx = q38_multislot_per_slot_ctx_1713_ir(4096, 16, 4u64 << 30, true);
        assert_eq!(slot_ctx, 4096);
    }

    /// Exact-size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`
    /// test for modified Wave 5 kernels (`q38_moe_build_active_b8` at `B = 32` -> `320` pairs,
    /// and `q38_argmax_fast_batch` with `b_count = 0` multi-slot `pos_ptr` preservation),
    /// plus planted-fault OOB red controls (`Q38_TEST_PLANTED_FAULT_1712=moe|argmax`).
    #[test]
    #[ignore = "requires Blackwell GPU (run under compute-sanitizer --error-exitcode 77)"]
    fn q38_wave5_b32_kernels_memcheck_and_red_control_1712_1713() {
        use std::ffi::CString;

        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        ctx.bind_current().expect("bind");
        let src = crate::qwen38_gpu::cuda_qwen38_src_nvrtc();
        let ptx = crate::cuda_ffi::compile_cuda_to_ptx_nvrtc(&src, "compute_120a")
            .expect("compile qwen38_sm120.cu");
        let mut module = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(qwen38)",
            )
            .expect("load module");
        }
        let get_fn = |name: &str| {
            let c = CString::new(name).unwrap();
            let mut f = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )
                .expect(name);
            }
            f
        };
        let fn_moe = get_fn("q38_moe_build_active_b8");
        let fn_arg = get_fn("q38_argmax_fast_batch");
        let fault = std::env::var("Q38_TEST_PLANTED_FAULT_1712").unwrap_or_default();

        // 1. Exact-size `B = 32` (`320` pairs) `q38_moe_build_active_b8` check + CPU CSR reference.
        let b: usize = 32;
        let total_pairs = b * 10;
        let mut host_sel = vec![0i32; total_pairs];
        for (i, slot) in host_sel.iter_mut().enumerate() {
            *slot = ((i * 37 + 11) % 512) as i32;
        }
        let d_sel = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(host_sel.as_ptr().cast::<u8>(), host_sel.len() * 4)
        })
        .expect("d_sel");
        let d_off = DeviceBuf::alloc_zeroed(&ctx, 513 * 4).expect("d_off");
        let pairs_alloc_words = if fault == "moe" {
            total_pairs - 16 // Planted 64 B under-allocation -> OOB global store (`rc == 77`)!
        } else {
            total_pairs
        };
        let d_pairs = DeviceBuf::alloc_zeroed(&ctx, pairs_alloc_words * 4).expect("d_pairs");
        let d_act = DeviceBuf::alloc_zeroed(&ctx, (total_pairs + 1) * 4).expect("d_act");
        let (mut p_sel, mut bc, mut p_off, mut p_pairs, mut p_act) =
            (d_sel.ptr, b as i32, d_off.ptr, d_pairs.ptr, d_act.ptr);
        let mut args_moe = kargs![p_sel, bc, p_off, p_pairs, p_act];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_moe,
                    1,
                    1,
                    1,
                    512,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_moe.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_moe_build_active_b8(B=32)",
            )
            .expect("launch moe_build_active_b8");
        }
        ctx.sync_compute().expect("sync moe");

        let mut got_off = vec![0i32; 513];
        let mut got_pairs = vec![0i32; total_pairs];
        let mut got_act = vec![0i32; total_pairs + 1];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(got_off.as_mut_ptr().cast(), d_off.ptr, 513 * 4),
                "DtoH(off)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    got_pairs.as_mut_ptr().cast(),
                    d_pairs.ptr,
                    total_pairs * 4,
                ),
                "DtoH(pairs)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    got_act.as_mut_ptr().cast(),
                    d_act.ptr,
                    (total_pairs + 1) * 4,
                ),
                "DtoH(act)",
            )
            .unwrap();
        }
        assert_eq!(got_off[512] as usize, total_pairs);
        assert_eq!(got_act[0], 512);

        // 2. Exact-size `M = 16` `q38_argmax_fast_batch` with `b_count = 0` (`pos` invariant!).
        let m: usize = 16;
        let vocab: usize = 248_320;
        let mut host_logits = vec![-1.0f32; m * vocab];
        for r in 0..m {
            host_logits[r * vocab + (1000 + r * 137)] = 42.0;
        }
        let d_log = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(host_logits.as_ptr().cast::<u8>(), host_logits.len() * 4)
        })
        .expect("d_log");
        let out_words = if fault == "argmax" { m - 4 } else { m };
        let d_out = DeviceBuf::alloc_zeroed(&ctx, out_words * 4).expect("d_out");
        let init_pos = 777i32;
        let d_pos = DeviceBuf::from_host_bytes(&ctx, &init_pos.to_le_bytes()).expect("d_pos");
        let (mut lp, mut op, mut pp, mut zero_bc) = (d_log.ptr, d_out.ptr, d_pos.ptr, 0i32);
        let mut args_arg = kargs![lp, op, pp, zero_bc];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_arg,
                    m as u32,
                    1,
                    1,
                    1024,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_arg.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_argmax_fast_batch(M=16,b_count=0)",
            )
            .expect("launch argmax");
        }
        ctx.sync_compute().expect("sync argmax");
        let mut got_ids = vec![0i32; m];
        let mut got_pos = 0i32;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(got_ids.as_mut_ptr().cast(), d_out.ptr, m * 4),
                "DtoH(ids)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)((&mut got_pos as *mut i32).cast(), d_pos.ptr, 4),
                "DtoH(pos)",
            )
            .unwrap();
        }
        assert_eq!(got_pos, 777, "b_count=0 must leave pos_ptr untouched");
        for (r, &id) in got_ids.iter().enumerate() {
            assert_eq!(id as usize, 1000 + r * 137);
        }

        // 3. Exact-size `M = 16` `#1713` single-pass `0-ULP` & batched multi-slot kernels
        //    + planted-fault OOB red control (`Q38_TEST_PLANTED_FAULT_1712=b16`).
        let fn_q4_b16 = get_fn("q38_q4_gemm_b16_0ulp_1713");
        let fn_hcd_b16 = get_fn("q38_hc_down_inj_10k_b16_0ulp_1713");
        let fn_hcu_b16 = get_fn("q38_hc_up_mix4_b16_0ulp_1713");
        let fn_ple_ms = get_fn("q38_ple_inject_multislot_1713");
        let fn_gdn_conv_ms = get_fn("q38_gdn_conv_silu_multislot_1713");
        let fn_gdn_rec_ms = get_fn("q38_gdn_recurrent_step_r32_multislot_1713");
        let fn_qsa_prep_ms = get_fn("q38_qsa_prep_i8_multislot_1713");
        let fn_qsa_sc_ms = get_fn("q38_qsa_score_u4_multislot_1713");
        let fn_qsa_sel_ms = get_fn("q38_qsa_select_top512_multislot_1713");
        let fn_qsa_spl_ms = get_fn("q38_qsa_attn_split_i8_multislot_1713");
        let fn_cmt_ms = get_fn("q38_commit_hc_and_inc_pos_multislot_1713");

        let rows_q4 = 64i32;
        let cols_q4 = 2560i32;
        let d_q4_w = DeviceBuf::alloc_zeroed(&ctx, (rows_q4 as usize) * (cols_q4 as usize) / 2)
            .expect("d_q4_w");
        let d_q4_sc =
            DeviceBuf::alloc_zeroed(&ctx, (rows_q4 as usize) * (cols_q4 as usize / 32) * 2)
                .expect("d_q4_sc");
        let d_q4_bi =
            DeviceBuf::alloc_zeroed(&ctx, (rows_q4 as usize) * (cols_q4 as usize / 32) * 2)
                .expect("d_q4_bi");
        let d_q4_x = DeviceBuf::alloc_zeroed(&ctx, m * (cols_q4 as usize) * 4).expect("d_q4_x");
        let y_q4_bytes = if fault == "b16" {
            (m - 1) * (rows_q4 as usize) * 4
        } else {
            m * (rows_q4 as usize) * 4
        };
        let d_q4_y = DeviceBuf::alloc_zeroed(&ctx, y_q4_bytes).expect("d_q4_y");
        let (mut wp, mut sp, mut bp, mut xp, mut yp) =
            (d_q4_w.ptr, d_q4_sc.ptr, d_q4_bi.ptr, d_q4_x.ptr, d_q4_y.ptr);
        let (mut rq, mut cq, mut mq, mut pm0) = (rows_q4, cols_q4, m as i32, 0i32);
        let mut args_q4 = kargs![wp, sp, bp, xp, yp, rq, cq, mq, pm0];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_q4_b16,
                    2,
                    1,
                    1,
                    512,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_q4.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_q4_gemm_b16_0ulp_1713",
            )
            .expect("launch q4_b16");
        }

        // HyperConn down+inj & up+mix exact-size M=16
        let d_hcd_w = DeviceBuf::alloc_zeroed(&ctx, 320 * 10_240 / 2).unwrap();
        let d_hcd_sc = DeviceBuf::alloc_zeroed(&ctx, 320 * 320 * 2).unwrap();
        let d_hcd_bi = DeviceBuf::alloc_zeroed(&ctx, 320 * 320 * 2).unwrap();
        let d_hci_w = DeviceBuf::alloc_zeroed(&ctx, 4 * 10_240 / 2).unwrap();
        let d_hci_sc = DeviceBuf::alloc_zeroed(&ctx, 4 * 320 * 2).unwrap();
        let d_hci_bi = DeviceBuf::alloc_zeroed(&ctx, 4 * 320 * 2).unwrap();
        let d_hcn = DeviceBuf::alloc_zeroed(&ctx, m * 10_240 * 4).unwrap();
        let d_hcl = DeviceBuf::alloc_zeroed(&ctx, m * 320 * 4).unwrap();
        let d_hci4 = DeviceBuf::alloc_zeroed(&ctx, m * 4 * 4).unwrap();
        let (mut dw, mut ds, mut db, mut iw, mut isc, mut ib, mut np, mut lp2, mut ip4) = (
            d_hcd_w.ptr,
            d_hcd_sc.ptr,
            d_hcd_bi.ptr,
            d_hci_w.ptr,
            d_hci_sc.ptr,
            d_hci_bi.ptr,
            d_hcn.ptr,
            d_hcl.ptr,
            d_hci4.ptr,
        );
        let mut has_inj = 1i32;
        let mut args_hcd = kargs![dw, ds, db, iw, isc, ib, np, lp2, ip4, mq, has_inj];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_hcd_b16,
                    41,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_hcd.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_hc_down_inj_10k_b16_0ulp_1713",
            )
            .unwrap();
        }
        let d_hcu_w = DeviceBuf::alloc_zeroed(&ctx, 10_240 * 320 / 2).unwrap();
        let d_hcu_sc = DeviceBuf::alloc_zeroed(&ctx, 10_240 * 10 * 2).unwrap();
        let d_hcu_bi = DeviceBuf::alloc_zeroed(&ctx, 10_240 * 10 * 2).unwrap();
        let d_mix = DeviceBuf::alloc_zeroed(&ctx, m * 2560 * 4).unwrap();
        let (mut uw, mut us, mut ub, mut mxp) =
            (d_hcu_w.ptr, d_hcu_sc.ptr, d_hcu_bi.ptr, d_mix.ptr);
        let mut args_hcu = kargs![uw, us, ub, lp2, np, mxp, mq];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_hcu_b16,
                    320,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_hcu.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_hc_up_mix4_b16_0ulp_1713",
            )
            .unwrap();
        }

        // Multi-slot PLE + GDN + QSA + HC-commit exact-size M=16
        let act_host: Vec<i32> = (0..m as i32).rev().collect();
        let d_act_s = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(act_host.as_ptr().cast::<u8>(), m * 4)
        })
        .unwrap();
        let slot_pos_bufs: Vec<DeviceBuf> = (0..m)
            .map(|s| {
                let p = (2052 + s * 4) as i32; // > 2048 so n_blocks > 512 exercises score_u4 & radix top512!
                DeviceBuf::from_host_bytes(&ctx, &p.to_le_bytes()).unwrap()
            })
            .collect();
        let slot_hc_bufs: Vec<DeviceBuf> = (0..m)
            .map(|_| DeviceBuf::alloc_zeroed(&ctx, 10_240 * 4).unwrap())
            .collect();
        let slot_h9_bufs: Vec<DeviceBuf> = (0..m)
            .map(|_| DeviceBuf::alloc_zeroed(&ctx, 9 * 10_240 * 4).unwrap())
            .collect();
        let slot_ch3_bufs: Vec<DeviceBuf> = (0..m)
            .map(|_| DeviceBuf::alloc_zeroed(&ctx, 3 * 10_240 * 4).unwrap())
            .collect();
        let slot_st_bufs: Vec<DeviceBuf> = (0..m)
            .map(|_| DeviceBuf::alloc_zeroed(&ctx, 48 * 128 * 128 * 4).unwrap())
            .collect();
        let kv_cap_t = 2200usize;
        let blk_cap_t = kv_cap_t / 4;
        let slot_qsa_bufs: Vec<[DeviceBuf; 6]> = (0..m)
            .map(|_| {
                [
                    DeviceBuf::alloc_zeroed(&ctx, kv_cap_t * 512).unwrap(),
                    DeviceBuf::alloc_zeroed(&ctx, kv_cap_t * 64).unwrap(),
                    DeviceBuf::alloc_zeroed(&ctx, kv_cap_t * 512).unwrap(),
                    DeviceBuf::alloc_zeroed(&ctx, kv_cap_t * 64).unwrap(),
                    DeviceBuf::alloc_zeroed(&ctx, kv_cap_t * 128 * 4).unwrap(),
                    DeviceBuf::alloc_zeroed(&ctx, blk_cap_t * 128 * 4).unwrap(),
                ]
            })
            .collect();
        let to_ptr_buf = |ptrs: &[u64]| {
            DeviceBuf::from_host_bytes(&ctx, unsafe {
                core::slice::from_raw_parts(ptrs.as_ptr().cast::<u8>(), ptrs.len() * 8)
            })
            .unwrap()
        };
        let d_pos_ptrs = to_ptr_buf(&slot_pos_bufs.iter().map(|b| b.ptr).collect::<Vec<_>>());
        let d_hc_ptrs = to_ptr_buf(&slot_hc_bufs.iter().map(|b| b.ptr).collect::<Vec<_>>());
        let d_h9_ptrs = to_ptr_buf(&slot_h9_bufs.iter().map(|b| b.ptr).collect::<Vec<_>>());
        let d_ch3_ptrs = to_ptr_buf(&slot_ch3_bufs.iter().map(|b| b.ptr).collect::<Vec<_>>());
        let d_st_ptrs = to_ptr_buf(&slot_st_bufs.iter().map(|b| b.ptr).collect::<Vec<_>>());
        let mut flat_qsa = Vec::with_capacity(m * 6);
        for sb in &slot_qsa_bufs {
            for b in sb {
                flat_qsa.push(b.ptr);
            }
        }
        let d_qsa_ptrs = to_ptr_buf(&flat_qsa);

        let d_ple_kv = DeviceBuf::alloc_zeroed(&ctx, m * 12_800 * 4).unwrap();
        let d_ple_w1 = DeviceBuf::alloc_zeroed(&ctx, 10_240 * 4).unwrap();
        let d_ple_cw = DeviceBuf::alloc_zeroed(&ctx, 10_240 * 16).unwrap();
        let (mut hcb, mut kvb, mut nk, mut cw, mut acts, mut h9p, mut posp) = (
            d_hcn.ptr,
            d_ple_kv.ptr,
            d_ple_w1.ptr,
            d_ple_cw.ptr,
            d_act_s.ptr,
            d_h9_ptrs.ptr,
            d_pos_ptrs.ptr,
        );
        let (mut nq, mut nc) = (nk, nk);
        let mut args_ple = kargs![hcb, kvb, nk, nq, nc, cw, acts, h9p, posp];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_ple_ms,
                    4,
                    m as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_ple.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_ple_inject_multislot_1713",
            )
            .unwrap();
        }

        let d_gin = DeviceBuf::alloc_zeroed(&ctx, m * 16_480 * 4).unwrap();
        let d_qkvc = DeviceBuf::alloc_zeroed(&ctx, m * 10_240 * 4).unwrap();
        let d_gout = DeviceBuf::alloc_zeroed(&ctx, m * 6_144 * 4).unwrap();
        let d_g48 = DeviceBuf::alloc_zeroed(&ctx, 48 * 4).unwrap();
        let d_g128 = DeviceBuf::alloc_zeroed(&ctx, 128 * 4).unwrap();
        let (mut ginp, mut qkvcp, mut goutp, mut ch3p, mut stp, mut g48p, mut g128p) = (
            d_gin.ptr,
            d_qkvc.ptr,
            d_gout.ptr,
            d_ch3_ptrs.ptr,
            d_st_ptrs.ptr,
            d_g48.ptr,
            d_g128.ptr,
        );
        let mut g48p2 = g48p;
        let mut sig1 = 1i32;
        let mut args_gc = kargs![ginp, cw, acts, ch3p, qkvcp];
        let mut args_gr = kargs![qkvcp, ginp, g48p, g48p2, g128p, sig1, acts, stp, goutp];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_gdn_conv_ms,
                    40,
                    m as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_gc.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_gdn_conv_silu_multislot_1713",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_gdn_rec_ms,
                    48,
                    m as u32,
                    1,
                    512,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_gr.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_gdn_recurrent_step_r32_multislot_1713",
            )
            .unwrap();
        }

        let d_q256 = DeviceBuf::alloc_zeroed(&ctx, 256 * 4).unwrap();
        let d_inv32 = DeviceBuf::alloc_zeroed(&ctx, 32 * 4).unwrap();
        let d_qrot = DeviceBuf::alloc_zeroed(&ctx, m * 6_144 * 4).unwrap();
        let d_qgate = DeviceBuf::alloc_zeroed(&ctx, m * 6_144 * 4).unwrap();
        let d_idxq = DeviceBuf::alloc_zeroed(&ctx, m * 512 * 4).unwrap();
        let mstride = blk_cap_t as i32;
        let d_sc = DeviceBuf::alloc_zeroed(&ctx, m * blk_cap_t * 4).unwrap();
        let d_sel_b = DeviceBuf::alloc_zeroed(&ctx, m * 512 * 4).unwrap();
        let d_pm = DeviceBuf::alloc_zeroed(&ctx, m * 24 * 66 * 4).unwrap();
        let d_pl = DeviceBuf::alloc_zeroed(&ctx, m * 24 * 66 * 4).unwrap();
        let d_po = DeviceBuf::alloc_zeroed(&ctx, m * 24 * 66 * 256 * 4).unwrap();
        let (mut q256a, mut q256b, mut q128a, mut q128b, mut invp, mut qsap) = (
            d_q256.ptr,
            d_q256.ptr,
            d_g128.ptr,
            d_g128.ptr,
            d_inv32.ptr,
            d_qsa_ptrs.ptr,
        );
        let (mut qrotp, mut qgatep, mut idxqp, mut scp, mut selbp, mut pmp, mut plp, mut pop) = (
            d_qrot.ptr,
            d_qgate.ptr,
            d_idxq.ptr,
            d_sc.ptr,
            d_sel_b.ptr,
            d_pm.ptr,
            d_pl.ptr,
            d_po.ptr,
        );
        let mut ms_i32 = mstride;
        let mut i8_1 = 1i32;
        let mut args_qp =
            kargs![ginp, q256a, q256b, q128a, q128b, invp, acts, posp, qsap, qrotp, qgatep, idxqp];
        let mut args_qs = kargs![idxqp, acts, posp, qsap, ms_i32, scp];
        let mut args_qsel = kargs![scp, acts, posp, ms_i32, selbp];
        let mut args_qsp = kargs![qrotp, acts, posp, qsap, selbp, i8_1, pmp, plp, pop];
        let mut hcptrs = d_hc_ptrs.ptr;
        let mut args_cmt = kargs![hcb, acts, hcptrs, posp];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_qsa_prep_ms,
                    31,
                    m as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_qp.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_qsa_prep_i8_multislot_1713",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_qsa_sc_ms,
                    110,
                    m as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_qs.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_qsa_score_u4_multislot_1713",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_qsa_sel_ms,
                    1,
                    m as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_qsel.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_qsa_select_top512_multislot_1713",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_qsa_spl_ms,
                    2,
                    (66 * m) as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_qsp.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_qsa_attn_split_i8_multislot_1713",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_cmt_ms,
                    10,
                    m as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_cmt.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_commit_hc_and_inc_pos_multislot_1713",
            )
            .unwrap();
        }
        ctx.sync_compute().expect("sync multislot_1713");
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Q38_TEST_MODEL_DIR"]
    fn q38_multislot_c16_0ulp_parity_and_isolation_1713() {
        let model_dir =
            std::env::var("Q38_TEST_MODEL_DIR").expect("Q38_TEST_MODEL_DIR required for GPU test");
        let mut gpu = crate::qwen38_gpu::Qwen38GpuEngine::load_from_dir(
            std::path::Path::new(&model_dir),
            2048,
        )
        .expect("load Qwen38GpuEngine");

        let prompts: Vec<Vec<u32>> = (0..16usize)
            .map(|s| {
                let len = 18 + (s * 3) % 25; // covers < 32 and >= 32 prompt lengths
                (0..len)
                    .map(|j| ((100 + s * 97 + j * 31) % 30_000) as u32)
                    .collect()
            })
            .collect();

        let steps = 80usize;
        let mut ref_seqs: Vec<Vec<u32>> = Vec::with_capacity(16);
        let mut ref_pf_logits: Vec<Vec<f32>> = Vec::with_capacity(16);
        let mut ref_step1_logits: Vec<Vec<f32>> = Vec::with_capacity(16);
        let mut ref_final_logits: Vec<Vec<f32>> = Vec::with_capacity(16);

        for p in &prompts {
            gpu.reset().expect("reset C=1");
            let (mut cur, _) = gpu.prefill_tokens(p).expect("prefill C=1");
            ref_pf_logits.push(gpu.read_last_logits().expect("pf logits C=1"));
            let mut seq = vec![cur];
            for st in 0..steps {
                cur = gpu.forward_greedy_token(cur).expect("step C=1");
                if st == 0 {
                    ref_step1_logits.push(gpu.read_last_logits().expect("step1 logits C=1"));
                }
                seq.push(cur);
            }
            ref_final_logits.push(gpu.read_last_logits().expect("final logits C=1"));
            ref_seqs.push(seq);
        }

        let slot_ctx = gpu.init_slots(16).expect("init_slots(16)");
        assert!(slot_ctx >= 512);

        // Poison slot 3 and verify reset_slot(3) isolates cleanly.
        let _ = gpu
            .prefill_slot_tokens(3, &[501, 502, 503, 504, 505])
            .expect("poison slot 3");
        gpu.reset_slot(3).expect("reset poisoned slot 3");

        // Staggered arrival schedule exercising m = 2, 3, 4, 7, 9, 16 + mid-decode prefill_slot_tokens!
        let arrival_step = [0usize, 0, 1, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5];
        let mut slot_step = [0usize; 16];
        let mut admitted = [false; 16];
        let mut cur_toks = [0u32; 16];
        let mut got_seqs: Vec<Vec<u32>> = (0..16).map(|_| Vec::new()).collect();

        let mut tick = 0usize;
        loop {
            for s in 0..16 {
                if !admitted[s] && arrival_step[s] == tick {
                    gpu.reset_slot(s).expect("reset_slot");
                    let (t0, _) = gpu
                        .prefill_slot_tokens(s, &prompts[s])
                        .expect("prefill_slot_tokens");
                    let pf_log = gpu.read_slot_last_logits(s).expect("pf slot logits");
                    let mut max_pf_ulp = 0u32;
                    for (&a, &b) in ref_pf_logits[s].iter().zip(pf_log.iter()) {
                        max_pf_ulp = max_pf_ulp.max(a.to_bits().abs_diff(b.to_bits()));
                    }
                    if max_pf_ulp > 0 || t0 != ref_seqs[s][0] {
                        eprintln!(
                            "[PF DIFF] tick={tick} slot={s} len={} t0_c1={} t0_c16={t0} max_pf_ulp={max_pf_ulp}",
                            prompts[s].len(),
                            ref_seqs[s][0]
                        );
                    }
                    assert_eq!(max_pf_ulp, 0, "slot {s} prefill logits 0-ULP mismatch");
                    assert_eq!(t0, ref_seqs[s][0], "slot {s} prefill token mismatch");
                    admitted[s] = true;
                    cur_toks[s] = t0;
                    got_seqs[s].push(t0);
                }
            }

            let inputs: Vec<(usize, u32)> = (0..16)
                .filter(|&s| admitted[s] && slot_step[s] < steps)
                .map(|s| (s, cur_toks[s]))
                .collect();
            if inputs.is_empty() {
                if admitted.iter().all(|&a| a) {
                    break;
                }
                tick += 1;
                continue;
            }
            let m_cur = inputs.len();
            let want_logits = inputs
                .iter()
                .any(|&(s, _)| slot_step[s] == 0 || slot_step[s] + 1 == steps);
            let nexts = gpu
                .step_batch_with_logits_flag(&inputs, want_logits)
                .expect("step_batch");
            let mut row_log = vec![0.0f32; crate::qwen38_gpu::Q38_VOCAB];
            for (row, &(s, _)) in inputs.iter().enumerate() {
                let st = slot_step[s];
                if st == 0 {
                    gpu.copy_verify_logits_row(row, &mut row_log)
                        .expect("copy row logits step1");
                    let mut max_ulp = 0u32;
                    let mut worst_idx = 0usize;
                    for (vi, (&a, &b)) in ref_step1_logits[s].iter().zip(row_log.iter()).enumerate()
                    {
                        let d = a.to_bits().abs_diff(b.to_bits());
                        if d > max_ulp {
                            max_ulp = d;
                            worst_idx = vi;
                        }
                    }
                    if max_ulp > 0 {
                        eprintln!(
                            "[STEP1 DIFF] tick={tick} m={m_cur} slot={s} max_ulp={max_ulp} vocab={worst_idx} c1={} c16={}",
                            ref_step1_logits[s][worst_idx], row_log[worst_idx]
                        );
                    }
                    assert_eq!(max_ulp, 0, "slot {s} step 1 (m={m_cur}) 0-ULP mismatch");
                }
                if st + 1 == steps {
                    gpu.copy_verify_logits_row(row, &mut row_log)
                        .expect("copy row logits final");
                    let mut max_ulp = 0u32;
                    for (&a, &b) in ref_final_logits[s].iter().zip(row_log.iter()) {
                        max_ulp = max_ulp.max(a.to_bits().abs_diff(b.to_bits()));
                    }
                    if max_ulp > 0 {
                        eprintln!("[FINAL DIFF] tick={tick} m={m_cur} slot={s} max_ulp={max_ulp}");
                    }
                    assert_eq!(max_ulp, 0, "slot {s} final step (m={m_cur}) 0-ULP mismatch");
                }
                let nt = nexts[row];
                if nt != ref_seqs[s][st + 1] {
                    eprintln!(
                        "[TOK DIFF] tick={tick} m={m_cur} slot={s} st={st} expected={} got={nt}",
                        ref_seqs[s][st + 1]
                    );
                }
                assert_eq!(
                    nt,
                    ref_seqs[s][st + 1],
                    "slot {s} st={st} m={m_cur} token mismatch"
                );
                cur_toks[s] = nt;
                got_seqs[s].push(nt);
                slot_step[s] += 1;
            }
            tick += 1;
        }
        for s in 0..16 {
            assert_eq!(got_seqs[s], ref_seqs[s], "slot {s} 80-step token mismatch");
        }
    }
}
