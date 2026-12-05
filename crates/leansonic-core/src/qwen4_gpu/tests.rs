use super::*;

#[test]
fn fp8_e4m3_decode_exact() {
    assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
    assert_eq!(fp8_e4m3_to_f32(0x80), -0.0);
    assert_eq!(fp8_e4m3_to_f32(0x38), 1.0); // exp=7, mant=0 -> 1.0
    assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
    assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0); // max normal E4M3fn
    assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
    assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0); // min subnormal
    assert_eq!(fp8_e4m3_to_f32(0x7F), 0.0); // NaN -> 0.0
    assert_eq!(fp8_e4m3_to_f32(0xFF), 0.0);
}

#[test]
fn adaptive_prose_gate_hysteresis_and_probe_recovery() {
    let mut gate = crate::qwen4_dflash2::AdaptiveProseGate::new();
    assert_eq!(gate.recommend_k(7), 7);
    // Sustained 0-accept prose span shrinks k: 7 -> 4 -> 2 -> 0 (12-step CUDA-Graph cooldown)
    for _ in 0..12 {
        let k = gate.recommend_k(7);
        if k == 0 {
            break;
        }
        gate.observe(k, 0);
    }
    assert!(gate.ema_acc < 0.65);
    assert_eq!(gate.recommend_k(7), 0);
    // Drain cooldown until periodic 3-token probe fires, then simulate transition to code (`3/3` accept)
    let mut probed = 0usize;
    for _ in 0..16 {
        let k = gate.recommend_k(7);
        if k > 0 {
            probed = k;
            break;
        }
    }
    assert_eq!(probed, 3);
    gate.observe(3, 3);
    gate.observe(3, 3);
    assert_eq!(gate.recommend_k(7), 7);
}

#[test]
fn q4_qsa_select_top512_radix_cuda_graph_0ulp_ties() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");
    let n_blocks = 4096usize; // 16,384 tokens / 4 = 4,096 blocks (> 512 sparse regime)
    let pos = (n_blocks * 4 - 1) as i32;
    let mut scores_a = vec![0.0f32; n_blocks];
    for (i, s) in scores_a.iter_mut().enumerate() {
        // Deliberate multi-way float ties across threshold boundary (+0.0, -0.0, 1.5, -2.25)
        *s = match i % 16 {
            0 => 1.5, // 256 blocks strictly above threshold
            1 => {
                if i < 1024 {
                    0.75
                } else {
                    0.25
                }
            }
            2 | 3 => 0.5, // 512 blocks tied right across the k=512 cutoff!
            4 => 0.0,
            5 => -0.0,
            _ => -2.25 - ((i % 7) as f32) * 0.125,
        };
    }
    let scores_b: Vec<f32> = (0..n_blocks).map(|i| ((i * 37) % 997) as f32).collect();

    let scores_bytes =
        unsafe { core::slice::from_raw_parts(scores_a.as_ptr().cast::<u8>(), n_blocks * 4) };
    let scores_b_bytes =
        unsafe { core::slice::from_raw_parts(scores_b.as_ptr().cast::<u8>(), n_blocks * 4) };
    let d_scores = DeviceBuf::from_host_bytes(&ctx, scores_bytes).expect("d_scores");
    let meta = [0i32, pos];
    let meta_bytes = unsafe { core::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), 8) };
    let d_meta = DeviceBuf::from_host_bytes(&ctx, meta_bytes).expect("d_meta");
    let d_sel = DeviceBuf::alloc_zeroed(&ctx, 512 * 4).expect("d_sel");

    let graph = CapturedGraphExec::capture(&ctx, |stream| {
        let mut sc = d_scores.ptr;
        let mut sm = d_meta.ptr;
        let mut sp = 0i32;
        let mut ms = n_blocks as i32;
        let mut out = d_sel.ptr;
        let mut args: [*mut c_void; 5] = [
            (&mut sc as *mut CUdeviceptr).cast(),
            (&mut sm as *mut CUdeviceptr).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut ms as *mut i32).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.qsa_select_top512_radix,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "qsa_select_top512_radix(graph)",
            )
        }
    })
    .expect("capture qsa_select_top512_radix graph");

    // Exact CPU reference: `q4_float_to_ord_u32` descending, smallest block index wins ties,
    // emitted in ascending block-index scan order (`0..n_blocks`).
    let float_to_ord = |x: f32| -> u32 {
        let u = x.to_bits();
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u ^ 0x8000_0000
        }
    };
    let mut ranked: Vec<(u32, usize)> = (0..n_blocks)
        .map(|i| (float_to_ord(scores_a[i]), i))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut expected: Vec<i32> = ranked[..512].iter().map(|&(_, i)| i as i32).collect();
    expected.sort_unstable();

    for iter in 0..16 {
        if iter % 2 == 1 {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(
                        d_scores.ptr,
                        scores_b_bytes.as_ptr().cast(),
                        n_blocks * 4,
                    ),
                    "HtoD(scores_b)",
                )
                .unwrap();
            }
            graph.replay().unwrap();
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(
                        d_scores.ptr,
                        scores_bytes.as_ptr().cast(),
                        n_blocks * 4,
                    ),
                    "HtoD(scores_a)",
                )
                .unwrap();
            }
        }
        graph.replay().unwrap();
        ctx.sync_compute().unwrap();
        let mut got = vec![0i32; 512];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_sel.ptr, 512 * 4),
                "DtoH(sel)",
            )
            .unwrap();
        }
        assert_eq!(
            got, expected,
            "CUDA Graph replay {iter} diverged from 0-ULP smallest-index Top-512 reference"
        );
    }
}

#[test]
#[ignore = "requires CUDA GPU and Qwen4 3.0bpw model path via Q4_3BPW_DIR"]
fn verify_16gb_q8_dense_zero_spill() {
    let dir = std::env::var("Q4_3BPW_DIR").expect("set Q4_3BPW_DIR");
    let mut eng = Qwen4GpuEngine::load_from_dir_with_options(&dir, 65536, Some(true))
        .expect("load 3.0bpw with Q8 dense");
    let (free, total) = eng.ctx.mem_info().expect("mem_info");
    let used_gib = (total - free) as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!("[Q8-Dense 16GB Verify] VRAM used @ 64K KV: {used_gib:.2} GiB");
    assert!(
        used_gib < 15.5,
        "3.0bpw + Q8 dense @ 64K INT8 KV must fit inside 16GB VRAM (got {used_gib:.2} GiB)"
    );
    // Run 4 forward steps and verify finite logits (also exercises q4_q8_gemv under memcheck)
    let mut tok = 785u32; // "The"
    for _ in 0..4 {
        tok = eng.forward_token(tok, true).expect("forward_token");
    }
    let logits = eng.read_logits().expect("read_logits");
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    eprintln!("[Q8-Dense 16GB Verify] PASS (next_tok={tok}, all 248320 logits finite)");
}

#[test]
fn q4_pf_embed_hc4_65537_rows_0ulp_parity() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let Ok(fns) = Q4Kernels::compile(&ctx) else {
        return;
    };
    const ROWS: usize = 65_537; // Strictly > CUDA_MAX_GRID_YZ (65,535), Issue #497 / basalt#1316
    const VOCAB_SYNTH: usize = 256;
    assert!(ROWS > crate::generated_spec::CUDA_MAX_GRID_YZ as usize);

    // Deterministic BF16 embedding table [256, 2048]
    let mut h_emb_u16 = vec![0u16; VOCAB_SYNTH * Q4_D];
    for (idx, dst) in h_emb_u16.iter_mut().enumerate() {
        let val = ((idx as f32 * 0.0137).sin() * 1.75) + ((idx as f32 * 0.0071).cos() * 0.5);
        *dst = (val.to_bits() >> 16) as u16;
    }
    let h_emb_bytes = unsafe {
        core::slice::from_raw_parts(h_emb_u16.as_ptr().cast::<u8>(), h_emb_u16.len() * 2)
    };
    let d_emb = DeviceBuf::from_host_bytes(&ctx, h_emb_bytes).expect("alloc d_emb");

    let h_toks: Vec<i32> = (0..ROWS)
        .map(|r| ((r * 73 + 19) % VOCAB_SYNTH) as i32)
        .collect();
    let h_toks_bytes =
        unsafe { core::slice::from_raw_parts(h_toks.as_ptr().cast::<u8>(), ROWS * 4) };
    let d_toks = DeviceBuf::from_host_bytes(&ctx, h_toks_bytes).expect("alloc d_toks");

    let d_out_big =
        DeviceBuf::alloc_zeroed(&ctx, ROWS * Q4_HC_D * 4).expect("alloc d_out_big (2.0 GiB)");
    let d_out_ref =
        DeviceBuf::alloc_zeroed(&ctx, 1024 * Q4_HC_D * 4).expect("alloc d_out_ref (32 MiB)");

    // 1. Chunked `<= 65,535` launch across `65,537` rows (`65,535` + `2`)
    let max_gy = crate::generated_spec::CUDA_MAX_GRID_YZ as usize;
    let mut off = 0usize;
    while off < ROWS {
        let step = (ROWS - off).min(max_gy);
        let mut emb = d_emb.ptr;
        let mut tids = d_toks.ptr + (off * 4) as u64;
        let mut out = d_out_big.ptr + (off * Q4_HC_D * 4) as u64;
        let mut bb = step as i32;
        let mut a: [*mut c_void; 4] = [
            (&mut emb as *mut CUdeviceptr).cast(),
            (&mut tids as *mut CUdeviceptr).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
            (&mut bb as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.pf_embed_hc4,
                    (Q4_D / 256) as u32,
                    step as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "pf_embed_hc4(chunk65535)",
            )
            .expect("chunk65535 launch");
        }
        off += step;
    }
    ctx.sync_compute().expect("sync big");

    // 2. Compare all 65,537 rows (`0-ULP` bit-for-bit) against 1,024-row reference chunks!
    let mut h_big = vec![0u32; 1024 * Q4_HC_D];
    let mut h_ref = vec![0u32; 1024 * Q4_HC_D];
    let mut cursor = 0usize;
    while cursor < ROWS {
        let step = (ROWS - cursor).min(1024);
        let mut emb = d_emb.ptr;
        let mut tids = d_toks.ptr + (cursor * 4) as u64;
        let mut out = d_out_ref.ptr;
        let mut bb = step as i32;
        let mut a: [*mut c_void; 4] = [
            (&mut emb as *mut CUdeviceptr).cast(),
            (&mut tids as *mut CUdeviceptr).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
            (&mut bb as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.pf_embed_hc4,
                    (Q4_D / 256) as u32,
                    step as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "pf_embed_hc4(ref1024)",
            )
            .expect("ref1024 launch");
        }
        ctx.sync_compute().expect("sync ref");
        let byte_cnt = step * Q4_HC_D * 4;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_big.as_mut_ptr().cast(),
                    d_out_big.ptr + (cursor * Q4_HC_D * 4) as u64,
                    byte_cnt,
                ),
                "DtoH(big)",
            )
            .expect("DtoH big");
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_ref.as_mut_ptr().cast(), d_out_ref.ptr, byte_cnt),
                "DtoH(ref)",
            )
            .expect("DtoH ref");
        }
        let n_words = step * Q4_HC_D;
        assert_eq!(
            &h_big[..n_words],
            &h_ref[..n_words],
            "0-ULP mismatch in q4_pf_embed_hc4 at row window {}..{}",
            cursor,
            cursor + step
        );
        cursor += step;
    }
    eprintln!(
            "[PASS] q4_pf_embed_hc4_65537_rows_0ulp_parity: 65,537 rows (> 65,535 grid.y limit) 0-ULP bit-identical"
        );
}

#[test]
fn q4_mask_logits_allow_bitset_c4_0ulp_parity() {
    let mut bitset = crate::grammar::AllowBitset::new_all(Q4_VOCAB);
    for tid in (0..Q4_VOCAB).step_by(7) {
        bitset.disallow(tid);
    }
    bitset.disallow(crate::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN as usize);
    bitset.disallow(crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize);
    assert_eq!(bitset.byte_len(), (Q4_VOCAB / 32) * 4);

    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile qwen4 kernels");
    const ROWS: usize = 4;
    let mut h_logits: Vec<f32> = (0..(ROWS * Q4_VOCAB))
        .map(|i| ((i % 997) as f32) * 0.0125 - 4.0)
        .collect();
    let mut h_ref = h_logits.clone();
    for r in 0..ROWS {
        bitset.apply_to_logits(&mut h_ref[r * Q4_VOCAB..(r + 1) * Q4_VOCAB]);
    }

    let d_logits = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_logits.as_ptr().cast(), h_logits.len() * 4)
    })
    .expect("alloc d_logits");
    let d_allow = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(bitset.as_u32_slice().as_ptr().cast(), bitset.byte_len())
    })
    .expect("alloc d_allow");

    let mut lg = d_logits.ptr;
    let mut aw = d_allow.ptr;
    let mut args: [*mut c_void; 2] = [
        (&mut lg as *mut CUdeviceptr).cast(),
        (&mut aw as *mut CUdeviceptr).cast(),
    ];
    unsafe {
        check_cu(
            (ctx.api.cuLaunchKernel)(
                fns.mask_logits_allow_bitset,
                (Q4_VOCAB / 256) as u32,
                ROWS as u32,
                1,
                256,
                1,
                1,
                0,
                ctx.compute_stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "mask_logits_allow_bitset",
        )
        .expect("launch mask_logits_allow_bitset");
    }
    ctx.sync_compute().expect("sync mask");
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(
                h_logits.as_mut_ptr().cast(),
                d_logits.ptr,
                h_logits.len() * 4,
            ),
            "DtoH(masked_logits)",
        )
        .expect("DtoH masked_logits");
    }
    for (idx, (&g, &r)) in h_logits.iter().zip(&h_ref).enumerate() {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "0-ULP mismatch in q4_mask_logits_allow_bitset at flat index {idx}"
        );
    }
    eprintln!(
            "[PASS] q4_mask_logits_allow_bitset_c4_0ulp_parity: 4 x {Q4_VOCAB} logits 0-ULP bit-identical"
        );
}

#[test]
fn inline_qwen4_cuda_expands_all_headers_cleanly() {
    let inlined = inline_qwen4_cuda(CUDA_QWEN4_SRC);
    assert!(
        !inlined.contains("#include \"include/"),
        "all local #include \"include/...\" directives must be expanded for NVRTC"
    );
    assert!(inlined.contains("q4_qsa_attn_decode"));
    assert!(inlined.contains("q4_pf_qsa_flash_attn"));
    assert!(inlined.contains("q4_vf_qsa_score_blocks"));
    assert!(inlined.contains("q4_mask_logits_allow_bitset"));
    assert!(inlined.contains("q4_cert_head_proxy_scan_mxf4"));
}

#[test]
#[ignore = "requires an SM120 GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
fn q4_cert_head_exact_0ulp_forbid_and_sanitizer() {
    let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA init"));
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");
    let fault_mode: i32 = std::env::var("LEANSONIC_CERT_HEAD_FAULT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    // Build deterministic `[248320, 2048]` BF16 weight matrix including exact duplicate tie rows
    // and planted `QWEN_TOK_THINK_OPEN = 248068` dominant row for `forbid_thinking` verification.
    let mut rng = 0x5060_CAFE_BABE_1234u64;
    let mut h_w = vec![0u16; Q4_VOCAB * Q4_D];
    for r in 0..Q4_VOCAB {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let base_s = (((rng >> 32) as i32) % 64) as f32 * 0.004;
        for c in (0..Q4_D).step_by(8) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            for k in 0..8 {
                let v = ((((rng >> (k * 8)) & 0xFF) as i32 - 128) as f32) * 0.002 + base_s * 0.05;
                h_w[r * Q4_D + c + k] = crate::cuda_ffi::f32_to_bf16_rn_scalar(v);
            }
        }
    }
    // Exact tie pair: copy row `12345` into `67890` -> lex tie-break MUST select `12345` (`0-ULP`).
    let (left, right) = h_w.split_at_mut(67890 * Q4_D);
    right[..Q4_D].copy_from_slice(&left[12345 * Q4_D..12346 * Q4_D]);

    let d_w = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_w.as_ptr().cast(), h_w.len() * 2)
    })
    .expect("upload d_w");
    let h_gamma = vec![crate::cuda_ffi::f32_to_bf16_rn_scalar(1.0); 4 * Q4_D];
    let d_gamma = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_gamma.as_ptr().cast(), h_gamma.len() * 2)
    })
    .expect("upload d_gamma");

    if fault_mode == 1 {
        let ch_fns = super::cert_head::Q4CertHeadFns::load(&ctx, fns._module).unwrap();
        let d_cs = DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4).unwrap();
        let d_pw = DeviceBuf::alloc_zeroed(&ctx, (Q4_VOCAB / 16) * (Q4_D / 64) * 32 * 16).unwrap();
        let d_psc = DeviceBuf::alloc_zeroed(&ctx, (Q4_VOCAB / 16) * (Q4_D / 64) * 16 * 4).unwrap();
        let d_rs = DeviceBuf::alloc_zeroed(&ctx, Q4_VOCAB * 4).unwrap();
        let d_bd = DeviceBuf::alloc_zeroed(&ctx, Q4_VOCAB * 8).unwrap();
        let mut wp = d_w.ptr;
        let mut csp = d_cs.ptr;
        let mut pwp = d_pw.ptr;
        let mut pscp = d_psc.ptr;
        let mut rsp = d_rs.ptr;
        let mut bdp = d_bd.ptr;
        let mut fm = 1i32;
        let mut a: [*mut c_void; 7] = [
            (&mut wp as *mut CUdeviceptr).cast(),
            (&mut csp as *mut CUdeviceptr).cast(),
            (&mut pwp as *mut CUdeviceptr).cast(),
            (&mut pscp as *mut CUdeviceptr).cast(),
            (&mut rsp as *mut CUdeviceptr).cast(),
            (&mut bdp as *mut CUdeviceptr).cast(),
            (&mut fm as *mut i32).cast(),
        ];
        unsafe {
            let _ = (ctx.api.cuLaunchKernel)(
                ch_fns.calibrate,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                ctx.compute_stream,
                a.as_mut_ptr(),
                core::ptr::null_mut(),
            );
        }
        let _ = ctx.sync_compute();
        return;
    }

    let ch =
        super::cert_head::Q4CertHeadGpu::try_new(&ctx, fns._module, d_w.ptr, d_gamma.ptr, 0, 0)
            .expect("calibrate Q4CertHeadGpu")
            .expect("Q4CertHeadGpu active");

    let m = 10usize;
    let mut h_x = vec![0.0f32; m * Q4_D];
    let think_id = crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize;
    for b in 0..m {
        let target_r = match b {
            0 => 12345,    // exact tie (`12345` vs `67890`)
            1 => think_id, // `<think>` winner when allowed, runner-up when forbidden!
            _ => (b * 24113 + 777) % Q4_VOCAB,
        };
        for c in 0..Q4_D {
            let w_val = f32::from_bits((h_w[target_r * Q4_D + c] as u32) << 16);
            h_x[b * Q4_D + c] = w_val * 8.0;
        }
    }
    let d_x = DeviceBuf::from_host_bytes(&ctx, crate::certified_head::f32_slice_bytes(&h_x))
        .expect("upload d_x");
    let d_out_ch = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("alloc d_out_ch");

    if fault_mode >= 2 {
        let _ = ch.enqueue_greedy_with_fault(
            &ctx,
            ctx.compute_stream,
            false,
            d_w.ptr,
            d_x.ptr,
            m,
            d_out_ch.ptr,
            -1,
            fault_mode,
        );
        let _ = ctx.sync_compute();
        return;
    }

    let d_logits = DeviceBuf::alloc_zeroed(&ctx, m * Q4_VOCAB * 4).expect("alloc d_logits");
    let d_out_ref = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("alloc d_out_ref");

    for &forbid in &[-1i32, think_id as i32] {
        // Reference `q4_bf16_gemv_b8` + optional `-inf` mask + `q4_argmax_vocab`:
        {
            let mut wp = d_w.ptr;
            let mut xp = d_x.ptr;
            let mut yp = d_logits.ptr;
            let mut rows = Q4_VOCAB as i32;
            let mut cols = Q4_D as i32;
            let mut bb = m as i32;
            let mut po = 0i32;
            let mut a: [*mut c_void; 7] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut rows as *mut i32).cast(),
                (&mut cols as *mut i32).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut po as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.bf16_gemv_b8,
                        (Q4_VOCAB as u32).div_ceil(16),
                        (m as u32).div_ceil(8),
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "ref gemv_b8",
                )
                .unwrap();
            }
            if forbid >= 0 {
                ctx.sync_compute().unwrap();
                let neg_inf = f32::NEG_INFINITY.to_bits();
                for r in 0..m {
                    let dst = d_logits.ptr + ((r * Q4_VOCAB + forbid as usize) * 4) as u64;
                    unsafe {
                        check_cu(
                            (ctx.api.cuMemcpyHtoD_v2)(dst, (&neg_inf as *const u32).cast(), 4),
                            "mask forbid",
                        )
                        .unwrap();
                    }
                }
            }
            let mut lg = d_logits.ptr;
            let mut out = d_out_ref.ptr;
            let mut aa: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.argmax_vocab,
                        1,
                        m as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        aa.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "ref argmax",
                )
                .unwrap();
            }
        }

        ch.enqueue_greedy(
            &ctx,
            ctx.compute_stream,
            d_w.ptr,
            d_x.ptr,
            m,
            d_out_ch.ptr,
            forbid,
        )
        .expect("cert_head enqueue");
        ctx.sync_compute().unwrap();

        let mut h_ref = vec![0i32; m];
        let mut h_got = vec![0i32; m];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_ref.as_mut_ptr().cast(), d_out_ref.ptr, m * 4),
                "DtoH ref",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_got.as_mut_ptr().cast(), d_out_ch.ptr, m * 4),
                "DtoH got",
            )
            .unwrap();
        }
        assert_eq!(h_got, h_ref, "0-ULP mismatch for forbid={forbid}");
        assert_eq!(
            h_got[0], 12345,
            "tie-break must pick smaller vocab ID 12345"
        );
        if forbid < 0 {
            assert_eq!(h_got[1], think_id as i32);
        } else {
            assert_ne!(h_got[1], think_id as i32);
        }
    }
    eprintln!("[PASS] q4_cert_head_exact_0ulp_forbid_and_sanitizer: M=10, tie-break & forbid_id 0-ULP exact");
}
