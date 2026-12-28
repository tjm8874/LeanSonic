//! Dual-Blackwell GPU Verification, Planted Red Controls & `N=6` ABBA for `#1602`:
//! Unified 4-bit/5-bit `GS=64` BF16 Tensor Core (`m16n8k16`) Certified LM Head (`blocks/head`).
//!
//! Run on `RTX PRO 5000 72 GB` (`CUDA_VISIBLE_DEVICES=1`) and `RTX PRO 4500 32 GB` (`=0`):
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
//!   cargo test --release -p leansonic-core --test gpu_1602_cert_head_bf16tc -- --ignored --nocapture
//! ```

use std::time::Instant;

use leansonic_core::blocks::head::nc_cert_head::NcCertHeadGpu;
use leansonic_core::blocks::head::{Bf16TcCertHeadGpu, CertHeadProxyMode};
use leansonic_core::cuda_ffi::{CudaContextHandle, DeviceBuf};
use leansonic_core::dense_quant_nvfp4::NcLinearPtr;

fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return 0x7FC0;
    }
    let round = 0x7FFF + ((u >> 16) & 1);
    ((u.wrapping_add(round)) >> 16) as u16
}

fn u16_slice_bytes(xs: &[u16]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), core::mem::size_of_val(xs)) }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Generates realistic LLM-like BF16 LM head weights `[V, K]` + spiky/high-entropy activations `[M, K]`.
fn gen_bf16_weights_and_acts(v: usize, k: usize, m: usize, seed: u64) -> (Vec<u16>, Vec<u16>) {
    let mut rng = seed;
    let mut w = Vec::with_capacity(v * k);
    let scale = 1.0f32 / (k as f32).sqrt();
    for _ in 0..(v * k) {
        let u1 = ((xorshift64(&mut rng) >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
        let u2 = ((xorshift64(&mut rng) >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
        let u3 = ((xorshift64(&mut rng) >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
        // Approximate Gaussian(0, 1/sqrt(K))
        w.push(f32_to_bf16((u1 + u2 + u3) * 2.0 * scale));
    }
    let mut x = Vec::with_capacity(m * k);
    for mi in 0..m {
        // Realistic multi-mode LLM hidden state: primary peak + tight runner-ups within
        // ln(1/0.05) ~= 3.0 logit gap so min_p=0.05/0.005 & top_k=20 exercise real multi-token
        // survival sets AND near-boundary quantization error certification.
        let fav0 = (mi * 137 + 19) % v;
        let fav1 = (mi * 251 + 73) % v;
        let fav2 = (mi * 389 + 149) % v;
        let boost0 = if mi % 2 == 0 { 9.0f32 } else { 6.5f32 };
        let boost1 = boost0 - 1.2f32;
        let boost2 = boost0 - 2.3f32;
        for ki in 0..k {
            let wf0 = f32::from_bits((w[fav0 * k + ki] as u32) << 16);
            let wf1 = f32::from_bits((w[fav1 * k + ki] as u32) << 16);
            let wf2 = f32::from_bits((w[fav2 * k + ki] as u32) << 16);
            let n1 = ((xorshift64(&mut rng) >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
            let val = wf0 * boost0 + wf1 * boost1 + wf2 * boost2 + n1 * 1.4;
            x.push(f32_to_bf16(val));
        }
    }
    (w, x)
}

fn exact_greedy_id(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_sc = f32::NEG_INFINITY;
    for (id, &sc) in logits.iter().enumerate() {
        let sc_eff = if sc.is_nan() { f32::NEG_INFINITY } else { sc };
        if sc_eff > best_sc || (sc_eff == best_sc && (id as u32) < best_id) {
            best_sc = sc_eff;
            best_id = id as u32;
        }
    }
    best_id
}

fn exact_min_p_set(logits: &[f32], temp: f32, min_p: f32) -> Vec<(u32, f32)> {
    let mut max_z = f32::NEG_INFINITY;
    for &z in logits {
        if z > max_z {
            max_z = z;
        }
    }
    let cutoff = (max_z as f64) + (temp as f64) * (min_p as f64).ln();
    let mut out: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &z)| ((z as f64) >= cutoff).then_some((i as u32, z)))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn exact_topk_set(logits: &[f32], top_k: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &z)| (i as u32, z))
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all.truncate(top_k);
    all
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

#[test]
#[ignore = "Requires CUDA GPU (RTX PRO 5000 / RTX PRO 4500 Blackwell)"]
fn gpu_1602_cert_head_bf16tc_parity_controls_and_abba() -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let arch = std::env::var("CH_1602_ARCH").unwrap_or_else(|_| "compute_120a".to_string());
    let skip_bench = std::env::var("CH_1602_SANITIZER_ONLY").ok().as_deref() == Some("1");
    let pairs: usize = std::env::var("CH_1602_PAIRS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);

    // =========================================================================
    // PART 1: Non-32-aligned V=4,090 K=3,072 — 0-ULP Parity + Subnormal/NaN/Inf + Planted Red Controls
    // =========================================================================
    {
        let (v, k) = (4_090usize, 3_072usize);
        let (w_host, x_host) = gen_bf16_weights_and_acts(v, k, 16, 160201);
        let d_w = DeviceBuf::from_host_bytes(&ctx, u16_slice_bytes(&w_host))?;
        let d_x = DeviceBuf::from_host_bytes(&ctx, u16_slice_bytes(&x_host))?;

        let mut ch4 = Bf16TcCertHeadGpu::try_new(
            &ctx,
            d_w.ptr,
            v,
            k,
            CertHeadProxyMode::Bf16TcQ4Gs64,
            &arch,
            0,
        )?;
        let ch5 = Bf16TcCertHeadGpu::try_new(
            &ctx,
            d_w.ptr,
            v,
            k,
            CertHeadProxyMode::Bf16TcQ5Gs64,
            &arch,
            0,
        )?;

        let ref_logits = ch4.full_exact_ref_batch(d_x.ptr, 16)?;
        for m in [1usize, 4, 8, 16] {
            for (tag, ch) in [("q4", &ch4), ("q5", &ch5)] {
                // Greedy 0-ULP
                let (toks, _) = ch.greedy_argmax_batch(d_x.ptr, m, 0)?;
                for (mi, &tok) in toks.iter().enumerate() {
                    assert_eq!(
                        tok,
                        exact_greedy_id(&ref_logits[mi]),
                        "V=4090 greedy mismatch {tag} M={m} row={mi}"
                    );
                }
                // min_p = 0.005 & 0.05 -> 0 misses, 0-ULP score bits
                for min_p in [0.005f32, 0.05f32] {
                    let sls = ch.shortlist_batch(d_x.ptr, m, Some((1.0, min_p)), 0, 0)?;
                    for (mi, (_cnt, pairs_out, ovf)) in sls.iter().enumerate() {
                        assert!(!ovf, "unexpected overflow on V=4090 {tag} min_p={min_p}");
                        let gold = exact_min_p_set(&ref_logits[mi], 1.0, min_p);
                        for (gid, gsc) in &gold {
                            let found = pairs_out.iter().find(|(id, _)| id == gid);
                            assert!(
                                found.is_some(),
                                "min_p={min_p} MISS on V=4090 {tag} M={m} row={mi} token={gid}"
                            );
                            assert_eq!(
                                found.unwrap().1.to_bits(),
                                gsc.to_bits(),
                                "0-ULP score diff on V=4090 {tag}"
                            );
                        }
                    }
                }
                // top_k = 20 -> 0 misses, 0-ULP score bits
                let sls_tk = ch.shortlist_batch(d_x.ptr, m, None, 20, 0)?;
                for (mi, (_cnt, pairs_out, ovf)) in sls_tk.iter().enumerate() {
                    assert!(!ovf);
                    let gold = exact_topk_set(&ref_logits[mi], 20);
                    assert_eq!(
                        &pairs_out[..20]
                            .iter()
                            .map(|(i, s)| (*i, s.to_bits()))
                            .collect::<Vec<_>>(),
                        &gold
                            .iter()
                            .map(|(i, s)| (*i, s.to_bits()))
                            .collect::<Vec<_>>(),
                        "top_k=20 0-ULP mismatch on V=4090 {tag} M={m} row={mi}"
                    );
                }
            }
        }

        // Edge-case activations: deep subnormal (2^-133 -> bf16 0x0001), NaN, +Inf, all-zero
        let mut x_edge = vec![0u16; 4 * k];
        // Row 0: deep subnormal |x_i| = 2^-133 (bf16 bit 0x0001 = 2^-133!)
        for (j, slot) in x_edge.iter_mut().enumerate().take(k) {
            *slot = if j % 2 == 0 { 0x0001u16 } else { 0x8001u16 };
        }
        // Row 1: NaN in one lane
        x_edge[k] = 0x7FC0u16;
        // Row 2: +Inf in one lane
        x_edge[2 * k] = 0x7F80u16;
        // Row 3: all zeros
        let d_x_edge = DeviceBuf::from_host_bytes(&ctx, u16_slice_bytes(&x_edge))?;
        let edge_ref = ch4.full_exact_ref_batch(d_x_edge.ptr, 4)?;
        for (tag, ch) in [("q4", &ch4), ("q5", &ch5)] {
            let (toks, cnts) = ch.greedy_argmax_batch(d_x_edge.ptr, 4, 0)?;
            // Rows 0 (subnormal), 1 (NaN), 2 (+Inf) MUST fail-closed (suspect count = V - 9 or V)
            assert!(
                cnts[0] >= v - 16,
                "deep subnormal did not fail-closed on {tag}: cnt={}",
                cnts[0]
            );
            assert!(
                cnts[1] >= v - 16,
                "NaN did not fail-closed on {tag}: cnt={}",
                cnts[1]
            );
            assert!(
                cnts[2] >= v - 16,
                "+Inf did not fail-closed on {tag}: cnt={}",
                cnts[2]
            );
            // Subnormal & zero rows must match exact greedy token
            assert_eq!(
                toks[0],
                exact_greedy_id(&edge_ref[0]),
                "subnormal mismatch {tag}"
            );
            assert_eq!(
                toks[3],
                exact_greedy_id(&edge_ref[3]),
                "zero-act mismatch {tag}"
            );
        }

        // Planted Red Control #1: err_norm = 0 -> MUST cause top_k / min_p misses (false prunes)!
        let ch_red_err0 = Bf16TcCertHeadGpu::try_new(
            &ctx,
            d_w.ptr,
            v,
            k,
            CertHeadProxyMode::Bf16TcQ4Gs64,
            &arch,
            1, // fault_mode = 1 -> zero err_norm!
        )?;
        let red_sls = ch_red_err0.shortlist_batch(d_x.ptr, 16, None, 20, 0)?;
        let mut red1_misses = 0usize;
        for (mi, (_cnt, pairs_out, _)) in red_sls.iter().enumerate() {
            for (gid, _) in exact_topk_set(&ref_logits[mi], 20) {
                if !pairs_out.iter().any(|(id, _)| *id == gid) {
                    red1_misses += 1;
                }
            }
        }
        assert!(
            red1_misses > 0,
            "Planted Red Control #1 (err_norm=0) must fail with misses!"
        );

        // Planted Red Control #2: skip exact rescore (fault_mode = 2) -> MUST cause 0-ULP score diffs!
        let red2_sls = ch4.shortlist_batch(d_x.ptr, 16, Some((1.0, 0.05)), 0, 2)?;
        let mut red2_score_diffs = 0usize;
        for (mi, (_cnt, pairs_out, _)) in red2_sls.iter().enumerate() {
            for (gid, gsc) in exact_min_p_set(&ref_logits[mi], 1.0, 0.05) {
                if let Some((_, sc)) = pairs_out.iter().find(|(id, _)| *id == gid) {
                    if sc.to_bits() != gsc.to_bits() {
                        red2_score_diffs += 1;
                    }
                }
            }
        }
        assert!(
            red2_score_diffs > 0,
            "Planted Red Control #2 (skip exact rescore) must fail 0-ULP!"
        );

        eprintln!(
            "[#1602 PART 1 V=4090 K=3072] 0-ULP=PASS (M=1,4,8,16 x Greedy/min_p=0.005,0.05/top_k=20 + subnormal/NaN/Inf) | RedCtrl1(err=0) misses={red1_misses} | RedCtrl2(skip_rescore) diffs={red2_score_diffs}"
        );
    }

    if skip_bench {
        return Ok(());
    }

    // =========================================================================
    // PART 2: Production Shapes — V=64,640 K=5,120 & V=262,144 K=3,072 (NemoChonk)
    //         0-ULP Parity + Survivor Reduction (4b vs 5b) + N=6 Interleaved ABBA
    // =========================================================================
    for (shape_name, v, k, compare_nvfp4) in [
        ("V64640_K5120", 64_640usize, 5_120usize, false),
        ("V262144_K3072_NC", 262_144usize, 3_072usize, true),
    ] {
        eprintln!("\n=== [#1602 PART 2] {shape_name} (V={v}, K={k}) N={pairs} ABBA ===");
        let (w_host, x_host) = gen_bf16_weights_and_acts(v, k, 16, 160299);
        let d_w = DeviceBuf::from_host_bytes(&ctx, u16_slice_bytes(&w_host))?;
        let d_x = DeviceBuf::from_host_bytes(&ctx, u16_slice_bytes(&x_host))?;

        let mut ch4 = Bf16TcCertHeadGpu::try_new(
            &ctx,
            d_w.ptr,
            v,
            k,
            CertHeadProxyMode::Bf16TcQ4Gs64,
            &arch,
            0,
        )?;
        let ch5 = Bf16TcCertHeadGpu::try_new(
            &ctx,
            d_w.ptr,
            v,
            k,
            CertHeadProxyMode::Bf16TcQ5Gs64,
            &arch,
            0,
        )?;
        let nc_nvfp4 = if compare_nvfp4 {
            let src = leansonic_core::common_cuda::inline_common_cuda(
                "#ifdef __CUDACC_RTC__\ntypedef signed char int8_t;\ntypedef unsigned char uint8_t;\ntypedef short int16_t;\ntypedef unsigned short uint16_t;\ntypedef int int32_t;\ntypedef unsigned int uint32_t;\ntypedef long long int64_t;\ntypedef unsigned long long uint64_t;\n#endif\n#define LS_CERT_HEAD_ENABLE_NEMOCHONK 1\n#include \"include/common/cert_head_common.cuh\"\n",
            );
            NcCertHeadGpu::try_new_with_cuda(&ctx, NcLinearPtr::Bf16(d_w.ptr), None, false, &src)?
        } else {
            None
        };

        let ref_logits = ch4.full_exact_ref_batch(d_x.ptr, 16)?;
        let _ = ch4.greedy_argmax_batch(d_x.ptr, 16, 0)?;
        let _ = ch5.greedy_argmax_batch(d_x.ptr, 16, 0)?;

        for m in [1usize, 4, 8, 16] {
            // 1. Greedy ABBA: Full Exact BF16 vs Bf16TcQ4 vs Bf16TcQ5 (and NVFP4 on NC)
            let mut t_ref = Vec::new();
            let mut t_q4 = Vec::new();
            let mut t_q5 = Vec::new();
            let mut t_nv = Vec::new();
            let mut sus_q4 = 0usize;
            let mut sus_q5 = 0usize;
            for r in 0..pairs {
                let run_ref = |ch: &mut Bf16TcCertHeadGpu| -> Result<f64, String> {
                    let t0 = Instant::now();
                    let _ = ch.full_exact_ref_batch(d_x.ptr, m)?;
                    Ok(t0.elapsed().as_secs_f64() * 1e6)
                };
                let run_q = |ch: &Bf16TcCertHeadGpu| -> Result<(f64, usize), String> {
                    let t0 = Instant::now();
                    let (toks, cnts) = ch.greedy_argmax_batch(d_x.ptr, m, 0)?;
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    for (mi, &tok) in toks.iter().enumerate() {
                        assert_eq!(
                            tok,
                            exact_greedy_id(&ref_logits[mi]),
                            "greedy diff {shape_name}"
                        );
                    }
                    Ok((us, cnts.iter().sum()))
                };
                let (mr, (m4, s4), (m5, s5)) = if r % 2 == 0 {
                    let a = run_ref(&mut ch4)?;
                    let b = run_q(&ch4)?;
                    let c = run_q(&ch5)?;
                    (a, b, c)
                } else {
                    let c = run_q(&ch5)?;
                    let b = run_q(&ch4)?;
                    let a = run_ref(&mut ch4)?;
                    (a, b, c)
                };
                t_ref.push(mr);
                t_q4.push(m4);
                t_q5.push(m5);
                sus_q4 = s4;
                sus_q5 = s5;
                if let Some(ref nv) = nc_nvfp4 {
                    let out_buf = DeviceBuf::alloc_zeroed(&ctx, m * 4)?;
                    let t0 = Instant::now();
                    nv.enqueue_greedy(d_x.ptr, out_buf.ptr, 0, m, 0, ctx.compute_stream)?;
                    ctx.sync_compute()?;
                    t_nv.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
            let r_med = median(t_ref);
            let q4_med = median(t_q4);
            let q5_med = median(t_q5);
            let nv_str = if !t_nv.is_empty() {
                let nm = median(t_nv);
                format!(" | NVFP4={nm:>7.1}us ({:.2}x)", r_med / nm)
            } else {
                String::new()
            };
            eprintln!(
                "[{shape_name} GREEDY M={m:>2}] Ref={r_med:>7.1}us | Q4={q4_med:>7.1}us ({:.2}x, sus={sus_q4:>5}) | Q5={q5_med:>7.1}us ({:.2}x, sus={sus_q5:>5}){nv_str}",
                r_med / q4_med,
                r_med / q5_med,
            );

            // 2. min_p = 0.05 ABBA: Q4 vs Q5 survivor reduction & speed + 0-ULP parity
            let mut t_mp4 = Vec::new();
            let mut t_mp5 = Vec::new();
            let mut sus_mp4 = 0usize;
            let mut sus_mp5 = 0usize;
            let mut ovf4 = 0usize;
            let mut ovf5 = 0usize;
            for r in 0..pairs {
                let run_mp = |ch: &Bf16TcCertHeadGpu| -> Result<(f64, usize, usize), String> {
                    let t0 = Instant::now();
                    let sls = ch.shortlist_batch(d_x.ptr, m, Some((1.0, 0.05)), 0, 0)?;
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    let mut tot_sus = 0usize;
                    let mut ovfs = 0usize;
                    for (mi, (cnt, pairs_out, ovf)) in sls.iter().enumerate() {
                        tot_sus += *cnt;
                        if *ovf {
                            ovfs += 1;
                        } else {
                            for (gid, gsc) in exact_min_p_set(&ref_logits[mi], 1.0, 0.05) {
                                let found = pairs_out.iter().find(|(id, _)| *id == gid);
                                assert!(
                                    found.is_some(),
                                    "min_p=0.05 MISS on {shape_name} M={m} row={mi}"
                                );
                                assert_eq!(found.unwrap().1.to_bits(), gsc.to_bits());
                            }
                        }
                    }
                    Ok((us, tot_sus, ovfs))
                };
                let ((m4, s4, o4), (m5, s5, o5)) = if r % 2 == 0 {
                    (run_mp(&ch4)?, run_mp(&ch5)?)
                } else {
                    let b = run_mp(&ch5)?;
                    let a = run_mp(&ch4)?;
                    (a, b)
                };
                t_mp4.push(m4);
                t_mp5.push(m5);
                sus_mp4 = s4;
                sus_mp5 = s5;
                ovf4 = o4;
                ovf5 = o5;
            }
            let mp4_med = median(t_mp4);
            let mp5_med = median(t_mp5);
            let sus_ratio = if sus_mp5 > 0 {
                sus_mp4 as f64 / sus_mp5 as f64
            } else {
                sus_mp4 as f64
            };
            eprintln!(
                "[{shape_name} MINP05 M={m:>2}] Ref={r_med:>7.1}us | Q4={mp4_med:>7.1}us ({:.2}x, sus={sus_mp4:>6}, ovf={ovf4}) | Q5={mp5_med:>7.1}us ({:.2}x, sus={sus_mp5:>6}, ovf={ovf5}) | sus_reduction={sus_ratio:.1}x",
                r_med / mp4_med,
                r_med / mp5_med,
            );
        }
    }

    Ok(())
}
