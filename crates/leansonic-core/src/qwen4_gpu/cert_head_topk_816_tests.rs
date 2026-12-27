//! Issue `#816`: Lossless `0-ULP` Top-K (`1 <= K <= 64`) Cauchy-Schwarz Certified Proxy LM Head
//! unit, differential (`M in {1,2,4,8,16}`, `K in {1,20,40,64}`, 48-way exact ties, flat overflow
//! fallback, dynamic CUDA Graph capture/replay, sanitizer red-control), and `N = 5` ABBA tests.

use super::*;
#[allow(unused_imports)]
use crate::cuda_ffi::*;
#[allow(unused_imports)]
use crate::generated_low_ir::*;
#[allow(unused_imports)]
use crate::generated_spec::*;
#[allow(unused_imports)]
use core::ffi::c_void;
#[allow(unused_imports)]
use std::path::Path;
#[allow(unused_imports)]
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
#[allow(unused_imports)]
use std::time::Instant;

use crate::cuda_ffi::{check_cu, CUgraph, CUgraphExec};

#[test]
fn cert_head_topk_inline_kernels_and_budget_816() {
    let inlined = inline_qwen4_cuda(CUDA_QWEN4_SRC);
    assert!(inlined.contains("q4_cert_head_topk_seed_cutoff"));
    assert!(inlined.contains("q4_cert_head_prune_ballot_topk"));
    assert!(inlined.contains("q4_cert_head_exact_verify_topk"));

    // Verify exact scratch VRAM delta matches Lean 4 theorem `topk_cert_head_scratch_budget_816`:
    // `M=16`: 128 KiB (131,072 B); `M=64`: 512 KiB (524,288 B); `0 B` extra weight VRAM.
    let v_tiles16 = Q4_VOCAB / 16;
    let n64 = Q4_D / 64;
    let nb16 = Q4_D / 16;
    let base_for_m = |max_m: usize| {
        let proxy_w_bytes = v_tiles16 * n64 * 32 * 16;
        let proxy_sc_bytes = v_tiles16 * n64 * 16 * 4;
        let row_meta_bytes = Q4_VOCAB * 4 + Q4_VOCAB * 8 + Q4_D * 8;
        let scratch_bytes =
            max_m * (2 * nb16 * 8 + n64 * 8 + 4 + 8 + Q4_VOCAB * 4 + 32) + max_m * 16_384 * 4;
        proxy_w_bytes + proxy_sc_bytes + row_meta_bytes + scratch_bytes
    };
    assert_eq!(
        cert_head::Q4CertHeadGpu::required_vram_bytes_for_m(16) - base_for_m(16),
        131_072
    );
    assert_eq!(
        cert_head::Q4CertHeadGpu::required_vram_bytes_for_m(64) - base_for_m(64),
        524_288
    );
}

#[cfg(test)]
fn cpu_exact_topk(logits: &[f32], k: usize, forbid_id: i32) -> Vec<(i32, u32)> {
    let mut best: Vec<(f32, i32)> = Vec::with_capacity(k + 1);
    for (idx, &v) in logits.iter().enumerate() {
        let id = idx as i32;
        if id == forbid_id || !v.is_finite() {
            continue;
        }
        let val = if v == 0.0 { 0.0f32 } else { v };
        if best.len() < k || val > best[k - 1].0 || (val == best[k - 1].0 && id < best[k - 1].1) {
            best.push((val, id));
            best.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            if best.len() > k {
                best.truncate(k);
            }
        }
    }
    best.into_iter().map(|(v, id)| (id, v.to_bits())).collect()
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
fn q4_cert_head_topk_0ulp_exact_ties_fallback_and_graph_816() {
    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let fault_mode: i32 = std::env::var("Q4_816_FAULT_MODE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 4096)
        .expect("load Qwen4GpuEngine");
    let ch = eng.cert_head.as_ref().expect("Q4CertHeadGpu must load");
    let w_ptr = match &eng.lm_head {
        DenseWeight::Bf16(b) => b.ptr,
        _ => panic!("expected Bf16 lm_head for CertHead Top-K test"),
    };

    // 0. Sanitizer Red-Control Fault Injection (`fault_mode in {7, 8, 9}` -> `rc == 77`)
    if fault_mode != 0 {
        let d_x = DeviceBuf::alloc_zeroed(&eng.ctx, Q4_D * 4).unwrap();
        let d_ids = DeviceBuf::alloc_zeroed(&eng.ctx, 65 * 4).unwrap();
        let d_lgs = DeviceBuf::alloc_zeroed(&eng.ctx, 65 * 4).unwrap();
        ch.enqueue_topk_with_fault(
            &eng.ctx,
            eng.ctx.compute_stream,
            true,
            w_ptr,
            d_x.ptr,
            1,
            20,
            0,
            d_ids.ptr,
            d_lgs.ptr,
            65,
            -1,
            fault_mode,
        )
        .unwrap();
        eng.ctx.sync_compute().unwrap();
        return;
    }

    // Generate 16 realistic hidden-state rows by running real prefill + decode steps on Qwen4!
    let seed_prompt: Vec<u32> = (0..64).map(|i| 500 + (i as u32 * 37) % 12_000).collect();
    let mut cur_tok = eng.prefill_slot_chunk(0, &seed_prompt, true).unwrap();
    let mut real_x = vec![0.0f32; 16 * Q4_D];
    for r in 0..16 {
        cur_tok = eng.forward_token(cur_tok, true).unwrap();
        eng.ctx.sync_compute().unwrap();
        unsafe {
            check_cu(
                (eng.ctx.api.cuMemcpyDtoH_v2)(
                    real_x[r * Q4_D..(r + 1) * Q4_D].as_mut_ptr().cast(),
                    eng.d_x.ptr,
                    Q4_D * 4,
                ),
                "DtoH(real_x)",
            )
            .unwrap();
        }
    }

    let d_x16 = DeviceBuf::from_host_bytes(&eng.ctx, unsafe {
        core::slice::from_raw_parts(real_x.as_ptr().cast::<u8>(), real_x.len() * 4)
    })
    .unwrap();
    let d_logits16 = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * Q4_VOCAB * 4).unwrap();
    let d_out_ids = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * 65 * 4).unwrap();
    let d_out_lgs = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * 65 * 4).unwrap();
    let extra_ids_host: Vec<i32> = (0..16).map(|r| 1000 + r * 97).collect();
    let d_extra = DeviceBuf::from_host_bytes(&eng.ctx, unsafe {
        core::slice::from_raw_parts(extra_ids_host.as_ptr().cast::<u8>(), 16 * 4)
    })
    .unwrap();

    // Compute full-vocab exact BF16 reference logits once for all 16 real hidden states.
    eng.lm_head_launch(d_x16.ptr, d_logits16.ptr, 16).unwrap();
    eng.ctx.sync_compute().unwrap();
    let mut ref_logits = vec![0.0f32; 16 * Q4_VOCAB];
    unsafe {
        check_cu(
            (eng.ctx.api.cuMemcpyDtoH_v2)(
                ref_logits.as_mut_ptr().cast(),
                d_logits16.ptr,
                ref_logits.len() * 4,
            ),
            "DtoH(ref_logits)",
        )
        .unwrap();
    }

    let ch = eng.cert_head.as_ref().unwrap();
    let read_out = |m_rows: usize| -> (Vec<i32>, Vec<f32>) {
        eng.ctx.sync_compute().unwrap();
        let mut ids = vec![0i32; m_rows * 65];
        let mut lgs = vec![0.0f32; m_rows * 65];
        unsafe {
            check_cu(
                (eng.ctx.api.cuMemcpyDtoH_v2)(
                    ids.as_mut_ptr().cast(),
                    d_out_ids.ptr,
                    m_rows * 65 * 4,
                ),
                "DtoH(out_ids)",
            )
            .unwrap();
            check_cu(
                (eng.ctx.api.cuMemcpyDtoH_v2)(
                    lgs.as_mut_ptr().cast(),
                    d_out_lgs.ptr,
                    m_rows * 65 * 4,
                ),
                "DtoH(out_lgs)",
            )
            .unwrap();
        }
        (ids, lgs)
    };

    // 1. Differential 0-ULP Matrix: M in {1, 2, 4, 8, 16} x K in {1, 20, 40, 64} + forbid_id!
    for &forbid_id in &[-1i32, crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32] {
        for &m_rows in &[1usize, 2, 4, 8, 16] {
            for &top_k in &[1usize, 20, 40, 64] {
                ch.enqueue_topk(
                    &eng.ctx,
                    eng.ctx.compute_stream,
                    w_ptr,
                    d_x16.ptr,
                    m_rows,
                    top_k,
                    d_extra.ptr,
                    d_out_ids.ptr,
                    d_out_lgs.ptr,
                    65,
                    forbid_id,
                )
                .unwrap();
                let (got_ids, got_lgs) = read_out(m_rows);
                for r in 0..m_rows {
                    let row_ref = &ref_logits[r * Q4_VOCAB..(r + 1) * Q4_VOCAB];
                    let expected = cpu_exact_topk(row_ref, top_k, forbid_id);
                    let got: Vec<(i32, u32)> = (0..top_k)
                        .map(|j| {
                            let v = got_lgs[r * 65 + j];
                            (
                                got_ids[r * 65 + j],
                                if v == 0.0 { 0.0f32 } else { v }.to_bits(),
                            )
                        })
                        .collect();
                    assert_eq!(
                        got, expected,
                        "0-ULP Top-K mismatch: M={m_rows} K={top_k} forbid={forbid_id} row={r}"
                    );
                    for j in top_k..64 {
                        assert_eq!(got_ids[r * 65 + j], -1, "pad slot {j} must be -1");
                    }
                    // Verify extra_id slot 64 matches exact BF16 logit bit-for-bit!
                    let ex_id = extra_ids_host[r];
                    assert_eq!(got_ids[r * 65 + 64], ex_id);
                    assert_eq!(
                        got_lgs[r * 65 + 64].to_bits(),
                        row_ref[ex_id as usize].to_bits(),
                        "extra_id slot 64 0-ULP mismatch"
                    );
                }
            }
        }
    }
    let sus_c = ch.read_last_suspect_counts(&eng.ctx, 16).unwrap();
    let mean_sus = sus_c.iter().map(|&c| c as f64).sum::<f64>() / 16.0;
    eprintln!(
        "[816 PASS] Matrix M in {{1,2,4,8,16}} x K in {{1,20,40,64}} x forbid={{-1,think}}: 100% 0-ULP exact (mean suspects at K=64: {mean_sus:.1} / {Q4_VOCAB} = {:.4}%)",
        mean_sus / Q4_VOCAB as f64 * 100.0
    );

    // 2. Flat-Distribution Overflow Fallback (`x = 0` -> ALL 248,320 rows tie at 0.0 -> `cnt = 248,320 > 16,384`!)
    {
        let d_x_zero = DeviceBuf::alloc_zeroed(&eng.ctx, 2 * Q4_D * 4).unwrap();
        for &top_k in &[1usize, 20, 40, 64] {
            ch.enqueue_topk(
                &eng.ctx,
                eng.ctx.compute_stream,
                w_ptr,
                d_x_zero.ptr,
                2,
                top_k,
                0,
                d_out_ids.ptr,
                d_out_lgs.ptr,
                65,
                2, // forbid token 2 -> exact lowest-ID tie-break MUST yield 0, 1, 3, 4, ...
            )
            .unwrap();
            let (got_ids, got_lgs) = read_out(2);
            let cnts = ch.read_last_suspect_counts(&eng.ctx, 2).unwrap();
            assert!(
                cnts[0] > 16_384 && cnts[1] > 16_384,
                "flat x=0 must trigger overflow fallback (got cnts={cnts:?})"
            );
            let expected_ids: Vec<i32> = (0i32..).filter(|&v| v != 2).take(top_k).collect();
            for r in 0..2 {
                let ids_r = &got_ids[r * 65..r * 65 + top_k];
                assert_eq!(
                    ids_r,
                    expected_ids.as_slice(),
                    "overflow tie-break mismatch K={top_k}"
                );
                for j in 0..top_k {
                    assert_eq!(got_lgs[r * 65 + j].to_bits(), 0.0f32.to_bits());
                }
            }
        }
        eprintln!("[816 PASS] Flat-distribution overflow fallback (cnt=248319 > 16384): 100% 0-ULP exact!");
    }

    // 3. 48-Way Exact Tie-Break Boundary Test on Dedicated Synthetic BF16 Weight Matrix!
    {
        let mut w_tie_bf16 = vec![0u16; Q4_VOCAB * Q4_D];
        let bf16_of = |f: f32| -> u16 { (f.to_bits() >> 16) as u16 };
        // Rows 100..148 (48 rows!) all get exact dot = 8.0f; rows 500..520 get 9.0f (top 20);
        // rows 200..260 get 4.0f (lower background). With K=40: rows 500..519 (20 rows, score 9.0)
        // + lowest 20 of the 48-way tie (rows 100..119, score 8.0) MUST be selected bit-exactly!
        for v in 500..520 {
            w_tie_bf16[v * Q4_D] = bf16_of(9.0);
        }
        for v in 100..148 {
            w_tie_bf16[v * Q4_D] = bf16_of(8.0);
        }
        for v in 200..260 {
            w_tie_bf16[v * Q4_D] = bf16_of(4.0);
        }
        let d_w_tie = DeviceBuf::from_host_bytes(&eng.ctx, unsafe {
            core::slice::from_raw_parts(w_tie_bf16.as_ptr().cast::<u8>(), w_tie_bf16.len() * 2)
        })
        .unwrap();
        let d_norm_one = DeviceBuf::from_host_bytes(&eng.ctx, unsafe {
            let v = vec![bf16_of(1.0); 4 * Q4_D];
            core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2)
                .to_vec()
                .as_slice()
        })
        .unwrap();
        let ch_tie = cert_head::Q4CertHeadGpu::try_new(
            &eng.ctx,
            eng.fns._module,
            d_w_tie.ptr,
            d_norm_one.ptr,
            0,
            0,
        )
        .unwrap()
        .expect("build synthetic tie CertHead");
        let mut x_one = vec![0.0f32; Q4_D];
        x_one[0] = 1.0f32;
        let d_x_one = DeviceBuf::from_host_bytes(&eng.ctx, unsafe {
            core::slice::from_raw_parts(x_one.as_ptr().cast::<u8>(), x_one.len() * 4)
        })
        .unwrap();
        for &top_k in &[1usize, 20, 40, 64] {
            ch_tie
                .enqueue_topk(
                    &eng.ctx,
                    eng.ctx.compute_stream,
                    d_w_tie.ptr,
                    d_x_one.ptr,
                    1,
                    top_k,
                    0,
                    d_out_ids.ptr,
                    d_out_lgs.ptr,
                    65,
                    -1,
                )
                .unwrap();
            let (got_ids, got_lgs) = read_out(1);
            let mut expected: Vec<(i32, u32)> = Vec::new();
            for v in 500..520 {
                expected.push((v, 9.0f32.to_bits()));
            }
            for v in 100..148 {
                expected.push((v, 8.0f32.to_bits()));
            }
            expected.truncate(top_k);
            let got: Vec<(i32, u32)> = (0..top_k)
                .map(|j| (got_ids[j], got_lgs[j].to_bits()))
                .collect();
            assert_eq!(
                got, expected,
                "48-way exact tie-break mismatch at K={top_k}"
            );
        }
        eprintln!(
            "[816 PASS] 48-way exact tie-break boundary (K in {{1,20,40,64}}): 100% 0-ULP exact!"
        );
    }

    // 4. Gate 5 E2E: CUDA Graph Capture & Replay under Dynamic `(M, K)` Switching + Peaked<->Overflow!
    {
        let d_dyn_x = DeviceBuf::alloc_zeroed(&eng.ctx, 8 * Q4_D * 4).unwrap();
        let capture_graph = |m_rows: usize, top_k: usize| -> CUgraphExec {
            let mut g: CUgraph = core::ptr::null_mut();
            let mut ge: CUgraphExec = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (eng.ctx.api.cuStreamBeginCapture_v2)(eng.ctx.compute_stream, 2),
                    "BeginCapture",
                )
                .unwrap();
            }
            ch.enqueue_topk(
                &eng.ctx,
                eng.ctx.compute_stream,
                w_ptr,
                d_dyn_x.ptr,
                m_rows,
                top_k,
                0,
                d_out_ids.ptr,
                d_out_lgs.ptr,
                65,
                -1,
            )
            .unwrap();
            unsafe {
                check_cu(
                    (eng.ctx.api.cuStreamEndCapture)(eng.ctx.compute_stream, &mut g),
                    "EndCapture",
                )
                .unwrap();
                check_cu(
                    (eng.ctx.api.cuGraphInstantiateWithFlags)(&mut ge, g, 0),
                    "GraphInstantiate",
                )
                .unwrap();
                let _ = (eng.ctx.api.cuGraphDestroy)(g);
            }
            ge
        };

        let g_m1_k20 = capture_graph(1, 20);
        let g_m1_k64 = capture_graph(1, 64);
        let g_m8_k20 = capture_graph(8, 20);
        let g_m8_k64 = capture_graph(8, 64);

        // Replay across all 4 (M, K) graphs with dynamic input swaps (rows 0..8, rows 8..16, AND zero overflow!)
        let replay_check =
            |ge: CUgraphExec, m_rows: usize, top_k: usize, row_off: usize, zero_mode: bool| {
                if zero_mode {
                    let zeros = vec![0.0f32; m_rows * Q4_D];
                    unsafe {
                        check_cu(
                            (eng.ctx.api.cuMemcpyHtoDAsync_v2)(
                                d_dyn_x.ptr,
                                zeros.as_ptr().cast(),
                                zeros.len() * 4,
                                eng.ctx.compute_stream,
                            ),
                            "HtoD(zeros)",
                        )
                        .unwrap();
                    }
                } else {
                    unsafe {
                        check_cu(
                            (eng.ctx.api.cuMemcpyHtoDAsync_v2)(
                                d_dyn_x.ptr,
                                real_x[row_off * Q4_D..(row_off + m_rows) * Q4_D]
                                    .as_ptr()
                                    .cast(),
                                m_rows * Q4_D * 4,
                                eng.ctx.compute_stream,
                            ),
                            "HtoD(real)",
                        )
                        .unwrap();
                    }
                }
                unsafe {
                    check_cu(
                        (eng.ctx.api.cuGraphLaunch)(ge, eng.ctx.compute_stream),
                        "GraphLaunch",
                    )
                    .unwrap();
                }
                let (got_ids, got_lgs) = read_out(m_rows);
                for r in 0..m_rows {
                    let got: Vec<(i32, u32)> = (0..top_k)
                        .map(|j| {
                            let v = got_lgs[r * 65 + j];
                            (
                                got_ids[r * 65 + j],
                                if v == 0.0 { 0.0f32 } else { v }.to_bits(),
                            )
                        })
                        .collect();
                    if zero_mode {
                        let exp: Vec<(i32, u32)> =
                            (0..top_k as i32).map(|v| (v, 0.0f32.to_bits())).collect();
                        assert_eq!(
                            got, exp,
                            "Graph overflow replay mismatch M={m_rows} K={top_k}"
                        );
                    } else {
                        let row_ref =
                            &ref_logits[(row_off + r) * Q4_VOCAB..(row_off + r + 1) * Q4_VOCAB];
                        let exp = cpu_exact_topk(row_ref, top_k, -1);
                        assert_eq!(
                            got, exp,
                            "Graph replay mismatch M={m_rows} K={top_k} off={row_off} r={r}"
                        );
                    }
                }
            };

        replay_check(g_m1_k20, 1, 20, 0, false);
        replay_check(g_m8_k64, 8, 64, 0, false);
        replay_check(g_m1_k64, 1, 64, 5, false);
        replay_check(g_m8_k20, 8, 20, 8, false);
        replay_check(g_m1_k20, 1, 20, 0, true); // Peaked -> Overflow on SAME captured Graph!
        replay_check(g_m1_k20, 1, 20, 9, false); // Overflow -> Peaked on SAME captured Graph!

        unsafe {
            let _ = (eng.ctx.api.cuGraphExecDestroy)(g_m1_k20);
            let _ = (eng.ctx.api.cuGraphExecDestroy)(g_m1_k64);
            let _ = (eng.ctx.api.cuGraphExecDestroy)(g_m8_k20);
            let _ = (eng.ctx.api.cuGraphExecDestroy)(g_m8_k64);
        }
        eprintln!("[816 PASS] Dynamic (M, K) CUDA Graph capture/replay + Peaked<->Overflow: 100% 0-ULP exact!");
    }
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
fn bench_cert_head_topk_abba_816() {
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let rounds: usize = std::env::var("Q4_816_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let gen_toks: usize = std::env::var("Q4_816_GEN_TOKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);

    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), 4096)
        .expect("load Qwen4GpuEngine");
    let has_df2 = if !df2_dir.is_empty() && std::path::Path::new(&df2_dir).exists() {
        eng.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load dflash2")
    } else {
        false
    };
    let w_ptr = match &eng.lm_head {
        DenseWeight::Bf16(b) => b.ptr,
        _ => panic!("expected Bf16 lm_head"),
    };

    // 1. Standalone LM Head Top-K across REAL tokenized prompts (Python code & English technical Q&A)
    //    Arm A = Dense BF16 `lm_head_launch` + `sample_top64_part` + `sample_top64_exact`
    //    Arm B = Lossless 0-ULP `Q4CertHeadGpu::enqueue_topk`
    let tok_path = std::path::Path::new(&dir).join("tokenizer-compat/tokenizer.json");
    let tok =
        crate::qwen_bpe::QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer.json");
    let code_prompt = tok.encode(
        "<|im_start|>user\nWrite an optimized in-place quicksort function in Python with Lomuto and Hoare partitioning and explain its worst-case complexity.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n```python\ndef quicksort(arr, lo, hi):\n",
    );
    let prose_prompt = tok.encode(
        "<|im_start|>user\nExplain how the Cauchy-Schwarz inequality guarantees lossless top-k candidate pruning in large language model output heads.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nThe Cauchy-Schwarz inequality states that ",
    );
    let jp_prompt = tok.encode(
        "<|im_start|>user\nブラックウェルGPUの共有メモリとテンソルコアを使った高速推論の仕組みを簡潔に説明してください。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nNVIDIA Blackwell アーキテクチャでは、",
    );

    let mut real_x = vec![0.0f32; 16 * Q4_D];
    let prompts: [(&str, &[u32]); 3] = [
        ("code", &code_prompt),
        ("prose", &prose_prompt),
        ("ja", &jp_prompt),
    ];
    // First diagnose suspect counts across all 3 real prompt domains and K in {1, 5, 10, 20, 40, 64}!
    let d_x16 = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * Q4_D * 4).unwrap();
    let d_logits16 = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * Q4_VOCAB * 4).unwrap();
    let d_out_ids = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * 65 * 4).unwrap();
    let d_out_lgs = DeviceBuf::alloc_zeroed(&eng.ctx, 16 * 65 * 4).unwrap();

    for &(pname, ptoks) in &prompts {
        eng.reset_slot(0).unwrap();
        let mut cur_tok = eng.prefill_slot_chunk(0, ptoks, true).unwrap();
        for r in 0..16 {
            cur_tok = eng.forward_token(cur_tok, true).unwrap();
            eng.ctx.sync_compute().unwrap();
            unsafe {
                check_cu(
                    (eng.ctx.api.cuMemcpyDtoH_v2)(
                        real_x[r * Q4_D..(r + 1) * Q4_D].as_mut_ptr().cast(),
                        eng.d_x.ptr,
                        Q4_D * 4,
                    ),
                    "DtoH(real_x)",
                )
                .unwrap();
            }
        }
        unsafe {
            check_cu(
                (eng.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_x16.ptr,
                    real_x.as_ptr().cast(),
                    real_x.len() * 4,
                    eng.ctx.compute_stream,
                ),
                "HtoD(real_x)",
            )
            .unwrap();
        }
        eng.ctx.sync_compute().unwrap();
        let ch = eng.cert_head.as_ref().expect("CertHead must load");
        for &k in &[1usize, 5, 10, 20, 40, 64] {
            ch.enqueue_topk(
                &eng.ctx,
                eng.ctx.compute_stream,
                w_ptr,
                d_x16.ptr,
                16,
                k,
                0,
                d_out_ids.ptr,
                d_out_lgs.ptr,
                65,
                -1,
            )
            .unwrap();
            let sus = ch.read_last_suspect_counts(&eng.ctx, 16).unwrap();
            let mut s_sorted = sus.clone();
            s_sorted.sort_unstable();
            let mean = sus.iter().map(|&c| c as f64).sum::<f64>() / 16.0;
            let ovf = sus.iter().filter(|&&c| c > 16_384).count();
            let mut h_tau = [0.0f32; 16];
            let mut h_nd = [[0.0f32; 2]; 16];
            let mut h_out_lgs = vec![0.0f32; 16 * 65];
            unsafe {
                check_cu(
                    (eng.ctx.api.cuMemcpyDtoH_v2)(
                        h_tau.as_mut_ptr().cast(),
                        ch.d_tau_ptr(),
                        16 * 4,
                    ),
                    "DtoH(tau)",
                )
                .unwrap();
                check_cu(
                    (eng.ctx.api.cuMemcpyDtoH_v2)(
                        h_nd.as_mut_ptr().cast(),
                        ch.d_nu_delta_ptr(),
                        16 * 8,
                    ),
                    "DtoH(nd)",
                )
                .unwrap();
                check_cu(
                    (eng.ctx.api.cuMemcpyDtoH_v2)(
                        h_out_lgs.as_mut_ptr().cast(),
                        d_out_lgs.ptr,
                        16 * 65 * 4,
                    ),
                    "DtoH(out_lgs)",
                )
                .unwrap();
            }
            println!(
                "[816-DIAG] prompt={pname:5} K={k:2} | sus min={:6} med={:6} mean={:8.1} max={:6} ({:.3}%, ovf={ovf}/16) | row0: top1={:.2} kth={:.2} tau={:.2} nu={:.2} dl={:.3}",
                s_sorted[0],
                s_sorted[8],
                mean,
                s_sorted[15],
                mean / Q4_VOCAB as f64 * 100.0,
                h_out_lgs[0],
                h_out_lgs[k - 1],
                h_tau[0],
                h_nd[0][0],
                h_nd[0][1],
            );
        }
    }

    // Use real `code_prompt` hidden states for the M in {1, 4, 8, 16} micro ABBA!
    let seed_prompt = code_prompt.clone();
    eng.reset_slot(0).unwrap();
    let mut cur_tok = eng.prefill_slot_chunk(0, &seed_prompt, true).unwrap();
    for r in 0..16 {
        cur_tok = eng.forward_token(cur_tok, true).unwrap();
        eng.ctx.sync_compute().unwrap();
        unsafe {
            check_cu(
                (eng.ctx.api.cuMemcpyDtoH_v2)(
                    real_x[r * Q4_D..(r + 1) * Q4_D].as_mut_ptr().cast(),
                    eng.d_x.ptr,
                    Q4_D * 4,
                ),
                "DtoH(real_x)",
            )
            .unwrap();
        }
    }
    unsafe {
        check_cu(
            (eng.ctx.api.cuMemcpyHtoDAsync_v2)(
                d_x16.ptr,
                real_x.as_ptr().cast(),
                real_x.len() * 4,
                eng.ctx.compute_stream,
            ),
            "HtoD(real_x)",
        )
        .unwrap();
    }
    eng.ctx.sync_compute().unwrap();

    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };

    let ch = eng.cert_head.as_ref().expect("CertHead must load");
    let iters = 40usize;
    for &m_rows in &[1usize, 4, 8, 16] {
        let mut a_us = Vec::with_capacity(rounds);
        let mut b_us = Vec::with_capacity(rounds);
        let mut wins = 0usize;
        let run_a = || -> f64 {
            eng.ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                eng.lm_head_launch(d_x16.ptr, d_logits16.ptr, m_rows as i32)
                    .unwrap();
                eng.enqueue_sample_rows(d_x16.ptr, d_logits16.ptr, 0, m_rows, true)
                    .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };
        let run_b = || -> f64 {
            eng.ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                ch.enqueue_topk(
                    &eng.ctx,
                    eng.ctx.compute_stream,
                    w_ptr,
                    d_x16.ptr,
                    m_rows,
                    20,
                    0,
                    d_out_ids.ptr,
                    d_out_lgs.ptr,
                    65,
                    -1,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };
        let _ = run_a();
        let _ = run_b();
        let sus = ch.read_last_suspect_counts(&eng.ctx, m_rows).unwrap();
        let avg_sus = sus.iter().map(|&c| c as f64).sum::<f64>() / m_rows as f64;
        for r in 0..rounds {
            let (ta, tb) = if r % 2 == 0 {
                (run_a(), run_b())
            } else {
                let b = run_b();
                let a = run_a();
                (a, b)
            };
            if tb < ta {
                wins += 1;
            }
            a_us.push(ta);
            b_us.push(tb);
        }
        let ma = med(&mut a_us);
        let mb = med(&mut b_us);
        println!(
            "[816-MICRO] M={m_rows:2} K=20 | dense_bf16={ma:7.1}us -> cert_topk={mb:7.1}us ({:+.2}%, {:.2}x, {wins}/{rounds}) | avg_sus={avg_sus:.1}/{Q4_VOCAB} ({:.4}%)",
            (mb - ma) / ma * 100.0,
            ma / mb,
            avg_sus / Q4_VOCAB as f64 * 100.0,
        );
    }

    // 2. E2E Sampling Decode (`temp=1.0, top_p=0.95, top_k=20`, Solo C=1 + DFlash2 K=7):
    //    First verify 100% 0-ULP sampled token stream equivalence vs TRUE exact full-vocab dense
    //    BF16 Top-K (eliminating `q4_sample_top64_part`'s 2-per-3880-chunk cap), then run N=5
    //    interleaved ABBA speed comparison vs GPU dense BF16 `lm_head_launch` baseline!
    let run_e2e = |eng: &mut Qwen4GpuEngine,
                   prompt: &[u32],
                   use_cert_topk: bool,
                   exact_ref: bool,
                   use_df2: bool|
     -> (f64, Vec<u32>) {
        eng.set_sampling(1.0, 0.95, 2026_0816);
        eng.set_sampling_top_k(20);
        eng.set_cert_head_topk(use_cert_topk);
        eng.force_dense_sample = !use_cert_topk;
        eng.exact_cpu_topk_ref = exact_ref;
        eng.decode_graph_logits = [None, None];
        if let Some(snap) = &mut eng.verify_snap {
            snap.clear_graphs();
        }
        eng.reset_slot(0).unwrap();
        let first = eng.prefill_slot_chunk(0, prompt, true).unwrap();
        let mut hist = prompt.to_vec();
        let mut cur = first;
        let mut out = vec![cur];
        let t0 = Instant::now();
        while out.len() < gen_toks {
            if use_df2 {
                let em = eng.spec_decode_slot_solo(0, &hist, cur, 7).unwrap();
                for nt in em {
                    hist.push(cur);
                    cur = nt;
                    out.push(cur);
                    if out.len() >= gen_toks {
                        break;
                    }
                }
            } else {
                hist.push(cur);
                cur = eng.forward_token(cur, true).unwrap();
                out.push(cur);
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        eng.force_dense_sample = false;
        eng.exact_cpu_topk_ref = false;
        ((out.len() - 1) as f64 / secs, out)
    };

    for &(label, prompt, use_df2) in &[
        ("Solo_C1_code", code_prompt.as_slice(), false),
        ("DFlash2_K7_C1_code", code_prompt.as_slice(), true),
        ("Solo_C1_prose", prose_prompt.as_slice(), false),
        ("DFlash2_K7_C1_prose", prose_prompt.as_slice(), true),
    ] {
        if use_df2 && !has_df2 {
            continue;
        }
        // Strict 0-ULP parity check: TRUE exact full-vocab dense BF16 Top-K vs CertHead Top-K!
        let (_, exact_ref_toks) = run_e2e(&mut eng, prompt, false, true, use_df2);
        let (_, cert_toks) = run_e2e(&mut eng, prompt, true, false, use_df2);
        assert_eq!(
            exact_ref_toks, cert_toks,
            "816 E2E {label} sampled token stream 0-ULP mismatch (exact dense BF16 Top-K vs CertHead Top-K)!"
        );
        // Warmup Arm A GPU dense baseline
        let _ = run_e2e(&mut eng, prompt, false, false, use_df2);
        let mut a_tps = Vec::with_capacity(rounds);
        let mut b_tps = Vec::with_capacity(rounds);
        let mut wins = 0usize;
        for r in 0..rounds {
            let ((ta, _), (tb, ob)) = if r % 2 == 0 {
                (
                    run_e2e(&mut eng, prompt, false, false, use_df2),
                    run_e2e(&mut eng, prompt, true, false, use_df2),
                )
            } else {
                let b = run_e2e(&mut eng, prompt, true, false, use_df2);
                let a = run_e2e(&mut eng, prompt, false, false, use_df2);
                (a, b)
            };
            assert_eq!(
                ob, exact_ref_toks,
                "816 E2E {label} round {r} 0-ULP token mismatch"
            );
            if tb > ta {
                wins += 1;
            }
            a_tps.push(ta);
            b_tps.push(tb);
        }
        let ma = med(&mut a_tps);
        let mb = med(&mut b_tps);
        println!(
            "[816-E2E] {label:19} (temp=1.0, top_p=0.95, top_k=20, gen={gen_toks}) | dense_bf16={ma:.1} -> cert_topk={mb:.1} tok/s ({:+.2}%, {:.2}x, {wins}/{rounds}) | 0-ULP=100% PASS",
            (mb - ma) / ma * 100.0,
            mb / ma,
        );
    }
}
