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
                    fns.qsa_select_top512_radix.func,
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
                    fns.pf_embed_hc4.func,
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
                    fns.pf_embed_hc4.func,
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
                fns.mask_logits_allow_bitset.func,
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
    assert!(inlined.contains("q4_cert_head_proxy_scan_mxf4_masked"));
    assert!(inlined.contains("q4_cert_head_seed_cutoff_masked"));
    assert!(inlined.contains("q4_cert_head_prune_ballot_masked"));
    assert!(inlined.contains("q4_cert_head_exact_verify_masked"));
    assert!(inlined.contains("q4_pf_bq_gemm_tc_128x128"));
}

#[test]
fn q4_dense_quant_profile_and_cache_sha256_integrity() {
    use super::dense_quant::{
        deserialize_quant_cache, quantize_bf16_matrix, serialize_quant_cache, Q4DenseFmt,
        Q4DenseQuantProfile,
    };
    use std::collections::BTreeMap;

    assert_eq!(
        Q4DenseQuantProfile::parse_spec("bf16").unwrap(),
        Q4DenseQuantProfile::bf16()
    );
    assert_eq!(
        Q4DenseQuantProfile::parse_spec("preset-a").unwrap(),
        Q4DenseQuantProfile::preset_a_q8()
    );
    assert_eq!(
        Q4DenseQuantProfile::parse_spec("preset-a-fp8").unwrap(),
        Q4DenseQuantProfile::preset_a_fp8()
    );
    assert_eq!(
        Q4DenseQuantProfile::parse_spec("preset-b").unwrap(),
        Q4DenseQuantProfile::preset_b()
    );
    assert_eq!(
        Q4DenseQuantProfile::parse_spec("preset-c").unwrap(),
        Q4DenseQuantProfile::preset_c()
    );
    let custom = Q4DenseQuantProfile::parse_spec("gdn_in=q6,gdn_out=q8,qsa=q4,shared=fp8,hc=q8")
        .expect("parse custom profile");
    assert_eq!(custom.gdn_in, Q4DenseFmt::Q6);
    assert_eq!(custom.gdn_out, Q4DenseFmt::Q8);
    assert_eq!(custom.qsa, Q4DenseFmt::Q4);
    assert_eq!(custom.shared, Q4DenseFmt::Fp8);
    assert_eq!(custom.hc, Q4DenseFmt::Q8);

    // Monotone GB/tok reduction across BF16 > Preset A > Preset B > Preset C
    let gb_bf16 = Q4DenseQuantProfile::bf16().dense_shared_hc_gb_per_tok();
    let gb_a = Q4DenseQuantProfile::preset_a_q8().dense_shared_hc_gb_per_tok();
    let gb_b = Q4DenseQuantProfile::preset_b().dense_shared_hc_gb_per_tok();
    let gb_c = Q4DenseQuantProfile::preset_c().dense_shared_hc_gb_per_tok();
    assert!((gb_bf16 - 3.617).abs() < 0.01, "gb_bf16={gb_bf16}");
    assert!(gb_a < gb_bf16 && gb_b < gb_a && gb_c < gb_b);

    // Cache round-trip + planted 1-bit SHA-256 tamper rejection
    let rows = 128usize;
    let cols = 256usize;
    let bf16: Vec<u16> = (0..(rows * cols))
        .map(|i| crate::cuda_ffi::f32_to_bf16_rn_scalar(((i as f32) * 0.03125).sin() * 1.5))
        .collect();
    let mut map = BTreeMap::new();
    for (idx, fmt) in [
        Q4DenseFmt::Q8,
        Q4DenseFmt::Q6,
        Q4DenseFmt::Q4,
        Q4DenseFmt::Fp8,
    ]
    .into_iter()
    .enumerate()
    {
        map.insert(
            format!("layer.{idx}.w"),
            quantize_bf16_matrix(&bf16, rows, cols, fmt).unwrap(),
        );
    }
    let mut blob = serialize_quant_cache(&map);
    let restored = deserialize_quant_cache(&blob).expect("deserialize valid cache");
    assert_eq!(restored.len(), 4);
    for (k, orig) in &map {
        let got = &restored[k];
        assert_eq!(got.fmt, orig.fmt);
        assert_eq!(got.main, orig.main);
        assert_eq!(got.aux, orig.aux);
        assert_eq!(got.scales_f16, orig.scales_f16);
    }
    let last = blob.len() - 1;
    blob[last] ^= 0x01;
    assert!(
        deserialize_quant_cache(&blob).is_err(),
        "tampered LSQ4DQC1 cache payload must fail SHA-256 verification"
    );
}

#[test]
fn q4_bq_kernels_0ulp_solo_verify_and_prefill_tc() {
    use super::dense_quant::{quantize_bf16_matrix, BlockQuantGpu, Q4DenseFmt};

    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    // 1. Test both `bq_gemv_b8` (rows=768, cols=2048) & `bq_gemv_small_b8` (rows=512, cols=2048)
    //    AND `pf_bq_gemm_tc_64x128` (`M=10`) & `pf_bq_gemm_tc_128x128` (`M=131`).
    let m = 131usize;
    let cols = 2048usize;
    let h_x: Vec<f32> = (0..(m * cols))
        .map(|i| (((i * 17 + 5) % 251) as f32 - 125.0) * 0.015)
        .collect();
    let d_x = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_x.as_ptr().cast(), h_x.len() * 4)
    })
    .unwrap();
    let d_xq = DeviceBuf::alloc_zeroed(&ctx, m * cols).unwrap();
    let d_xsc = DeviceBuf::alloc_zeroed(&ctx, m * (cols / 128) * 4).unwrap();

    for &rows in &[512usize, 768usize] {
        let h_w: Vec<u16> = (0..(rows * cols))
            .map(|i| {
                let v = (((i * 31 + 11) % 199) as f32 - 99.0) * 0.012;
                crate::cuda_ffi::f32_to_bf16_rn_scalar(v)
            })
            .collect();
        let d_y_solo = DeviceBuf::alloc_zeroed(&ctx, 10 * rows * 4).unwrap();
        let d_y_b10 = DeviceBuf::alloc_zeroed(&ctx, 10 * rows * 4).unwrap();
        let d_y_tc64 = DeviceBuf::alloc_zeroed(&ctx, m * rows * 4).unwrap();
        let d_y_tc128 = DeviceBuf::alloc_zeroed(&ctx, m * rows * 4).unwrap();

        for fmt in [
            Q4DenseFmt::Q8,
            Q4DenseFmt::Q6,
            Q4DenseFmt::Q4,
            Q4DenseFmt::Fp8,
        ] {
            let host_q = quantize_bf16_matrix(&h_w, rows, cols, fmt).unwrap();
            let bq = BlockQuantGpu::from_host(&ctx, &host_q).unwrap();
            let kfmt = fmt.as_kernel_fmt().unwrap();

            // Pre-quantize `m` rows of `d_x`
            {
                let mut xi = d_x.ptr;
                let mut xq = d_xq.ptr;
                let mut xs = d_xsc.ptr;
                let mut c = cols as i32;
                let mut qa: [*mut c_void; 4] = [
                    (&mut xi as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut c as *mut i32).cast(),
                ];
                let (qfn, q_gx, q_bx) = if fmt == Q4DenseFmt::Fp8 {
                    (
                        fns.pf_fp8_quant_act.func,
                        ((cols / 128) as u32).div_ceil(8),
                        256u32,
                    )
                } else {
                    (
                        fns.bq_i8_quant_act_w8.func,
                        ((cols / 128) as u32).div_ceil(8),
                        256u32,
                    )
                };
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            qfn,
                            q_gx,
                            m as u32,
                            1,
                            q_bx,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            qa.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "quant_act",
                    )
                    .unwrap();
                }
            }

            let gemv_fn = if rows <= 640 {
                fns.bq_gemv_small_b8.func
            } else {
                fns.bq_gemv_b8.func
            };
            let gx_gemv = if rows <= 640 {
                (rows as u32).div_ceil(2)
            } else {
                (rows as u32).div_ceil(16)
            };

            // Solo (`B = 1` x 10 steps, `xq_pre = nullptr`)
            for t in 0..10usize {
                let mut wm = bq.main.ptr;
                let mut wa = bq.aux.as_ref().map_or(0, |b| b.ptr);
                let mut ws = bq.scales_f16.ptr;
                let mut xf = d_x.ptr + (t * cols * 4) as u64;
                let mut xq_null: CUdeviceptr = 0;
                let mut xs_null: CUdeviceptr = 0;
                let mut yo = d_y_solo.ptr + (t * rows * 4) as u64;
                let mut r = rows as i32;
                let mut c = cols as i32;
                let mut bb = 1i32;
                let mut fv = kfmt;
                let mut po = 0i32;
                let mut a: [*mut c_void; 12] = [
                    (&mut wm as *mut CUdeviceptr).cast(),
                    (&mut wa as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xf as *mut CUdeviceptr).cast(),
                    (&mut xq_null as *mut CUdeviceptr).cast(),
                    (&mut xs_null as *mut CUdeviceptr).cast(),
                    (&mut yo as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut fv as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            gemv_fn,
                            gx_gemv,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "solo gemv",
                    )
                    .unwrap();
                }
            }

            // Batched Verify (`B = 10`, pre-quantized for INT8 formats)
            {
                let mut wm = bq.main.ptr;
                let mut wa = bq.aux.as_ref().map_or(0, |b| b.ptr);
                let mut ws = bq.scales_f16.ptr;
                let mut xf = d_x.ptr;
                let mut xq = if fmt == Q4DenseFmt::Fp8 { 0 } else { d_xq.ptr };
                let mut xs = if fmt == Q4DenseFmt::Fp8 { 0 } else { d_xsc.ptr };
                let mut yo = d_y_b10.ptr;
                let mut r = rows as i32;
                let mut c = cols as i32;
                let mut bb = 10i32;
                let mut fv = kfmt;
                let mut po = 0i32;
                let mut a: [*mut c_void; 12] = [
                    (&mut wm as *mut CUdeviceptr).cast(),
                    (&mut wa as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xf as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut yo as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut fv as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            gemv_fn,
                            gx_gemv,
                            2,
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "b10 gemv",
                    )
                    .unwrap();
                }
            }

            // Verify Tensor Core `16x16` (`B = 10`, `Q8/Q6/Q4` -> `100% 0-ULP` == Solo!)
            if fmt != Q4DenseFmt::Fp8 && (rows & 15) == 0 {
                let d_y_vftc = DeviceBuf::alloc_zeroed(&ctx, 10 * rows * 4).unwrap();
                let mut wm = bq.main.ptr;
                let mut wa = bq.aux.as_ref().map_or(0, |b| b.ptr);
                let mut ws = bq.scales_f16.ptr;
                let mut xf_null: CUdeviceptr = 0;
                let mut xq = d_xq.ptr;
                let mut xs = d_xsc.ptr;
                let mut yf = d_y_vftc.ptr;
                let mut rv = rows as i32;
                let mut cv = cols as i32;
                let mut bv = 10i32;
                let mut fv = kfmt;
                let mut po = 0i32;
                let mut a: [*mut c_void; 12] = [
                    (&mut wm as *mut CUdeviceptr).cast(),
                    (&mut wa as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xf_null as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut yf as *mut CUdeviceptr).cast(),
                    (&mut rv as *mut i32).cast(),
                    (&mut cv as *mut i32).cast(),
                    (&mut bv as *mut i32).cast(),
                    (&mut fv as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.vf_bq_gemm_tc_m16.func,
                            (rows / 8) as u32,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "vf_bq_gemm_tc_m16",
                    )
                    .unwrap();
                }
                ctx.sync_compute().unwrap();
                let mut h_vftc = vec![0.0f32; 10 * rows];
                let mut h_solo_chk = vec![0.0f32; 10 * rows];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            h_vftc.as_mut_ptr().cast(),
                            d_y_vftc.ptr,
                            10 * rows * 4,
                        ),
                        "DtoH vftc",
                    )
                    .unwrap();
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            h_solo_chk.as_mut_ptr().cast(),
                            d_y_solo.ptr,
                            10 * rows * 4,
                        ),
                        "DtoH solo_chk",
                    )
                    .unwrap();
                }
                for i in 0..(10 * rows) {
                    assert_eq!(
                        h_solo_chk[i].to_bits(),
                        h_vftc[i].to_bits(),
                        "0-ULP mismatch Solo vs vf_bq_gemm_tc_m16 on {fmt:?} rows={rows} idx={i}"
                    );
                }
            }

            // Prefill Tensor Core `128x64` (`M = 131`) & `128x128` (`M = 131`)
            for &(tc_fn, bn_tile, bm_tile, bx, dst_ptr) in &[
                (
                    fns.pf_bq_gemm_tc_64x128.func,
                    64usize,
                    128u32,
                    256u32,
                    d_y_tc64.ptr,
                ),
                (
                    fns.pf_bq_gemm_tc_128x128.func,
                    128usize,
                    128u32,
                    256u32,
                    d_y_tc128.ptr,
                ),
            ] {
                let mut wm = bq.main.ptr;
                let mut wa = bq.aux.as_ref().map_or(0, |b| b.ptr);
                let mut ws = bq.scales_f16.ptr;
                let mut xq = d_xq.ptr;
                let mut xs = d_xsc.ptr;
                let mut yf = dst_ptr;
                let mut yb_null: CUdeviceptr = 0;
                let mut mv = m as i32;
                let mut nv = rows as i32;
                let mut kv = cols as i32;
                let mut fv = kfmt;
                let mut po = 0i32;
                let mut a: [*mut c_void; 12] = [
                    (&mut wm as *mut CUdeviceptr).cast(),
                    (&mut wa as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut yf as *mut CUdeviceptr).cast(),
                    (&mut yb_null as *mut CUdeviceptr).cast(),
                    (&mut mv as *mut i32).cast(),
                    (&mut nv as *mut i32).cast(),
                    (&mut kv as *mut i32).cast(),
                    (&mut fv as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            tc_fn,
                            (rows / bn_tile) as u32,
                            (m as u32).div_ceil(bm_tile),
                            1,
                            bx,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pf_bq_gemm_tc",
                    )
                    .unwrap();
                }
            }
            ctx.sync_compute().unwrap();

            let mut h_solo = vec![0.0f32; 10 * rows];
            let mut h_b10 = vec![0.0f32; 10 * rows];
            let mut h_tc64 = vec![0.0f32; m * rows];
            let mut h_tc128 = vec![0.0f32; m * rows];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_solo.as_mut_ptr().cast(),
                        d_y_solo.ptr,
                        10 * rows * 4,
                    ),
                    "DtoH solo",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_b10.as_mut_ptr().cast(),
                        d_y_b10.ptr,
                        10 * rows * 4,
                    ),
                    "DtoH b10",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_tc64.as_mut_ptr().cast(),
                        d_y_tc64.ptr,
                        m * rows * 4,
                    ),
                    "DtoH tc64",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_tc128.as_mut_ptr().cast(),
                        d_y_tc128.ptr,
                        m * rows * 4,
                    ),
                    "DtoH tc128",
                )
                .unwrap();
            }

            // 0-ULP Solo (B=1) == Verify (B=10) on ALL formats (Q8, Q6, Q4, FP8)!
            for i in 0..(10 * rows) {
                assert_eq!(
                    h_solo[i].to_bits(),
                    h_b10[i].to_bits(),
                    "0-ULP mismatch Solo vs Verify(B=10) on fmt={:?} rows={rows} idx={i}: {} vs {}",
                    fmt,
                    h_solo[i],
                    h_b10[i]
                );
            }
            // 0-ULP tc64 == tc128 across all `m = 131` rows on ALL formats!
            for i in 0..(m * rows) {
                assert_eq!(
                    h_tc64[i].to_bits(),
                    h_tc128[i].to_bits(),
                    "0-ULP mismatch tc64 vs tc128 on fmt={:?} rows={rows} idx={i}",
                    fmt
                );
            }
            // 0-ULP Solo == Prefill Tensor Core (`64x128`, `128x128`) & Verify Tensor Core (`16x32`) on Q8, Q6, Q4!
            if fmt != Q4DenseFmt::Fp8 {
                for i in 0..(10 * rows) {
                    assert_eq!(
                        h_solo[i].to_bits(),
                        h_tc128[i].to_bits(),
                        "0-ULP mismatch Solo vs Prefill TC on fmt={:?} rows={rows} idx={i}: {} vs {}",
                        fmt,
                        h_solo[i],
                        h_tc128[i]
                    );
                }
            } else {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for i in 0..(10 * rows) {
                    let a = h_solo[i] as f64;
                    let b = h_tc128[i] as f64;
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                assert!(cos > 0.998, "FP8 Solo vs TC cosine too low: {cos}");
            }
        }
    }

    // 2. Test `bq_shared_gate_up_swiglu_b8` (`B=1` vs `B=6`), `bq_hc_down_inj_b8` + `bq_hc_up_mix4_b8`
    //    (`B=1` vs `B=6`), and `pf_hc_up_mix4_bq_tc` (`M=67`) across Q8/Q6/Q4/FP8!
    let b_hc = 67usize;
    let h_hn: Vec<f32> = (0..(b_hc * Q4_HC_D))
        .map(|i| (((i * 13 + 7) % 197) as f32 - 98.0) * 0.01)
        .collect();
    let d_hn = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_hn.as_ptr().cast(), h_hn.len() * 4)
    })
    .unwrap();
    let h_inj_w: Vec<u16> = (0..(4 * Q4_HC_D))
        .map(|i| crate::cuda_ffi::f32_to_bf16_rn_scalar(((i as f32) * 0.01).cos() * 0.25))
        .collect();
    let d_inj_w = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_inj_w.as_ptr().cast(), h_inj_w.len() * 2)
    })
    .unwrap();
    let h_wd: Vec<u16> = (0..(Q4_HC_LOW * Q4_HC_D))
        .map(|i| crate::cuda_ffi::f32_to_bf16_rn_scalar((((i * 29) % 181) as f32 - 90.0) * 0.008))
        .collect();
    let h_wu: Vec<u16> = (0..(Q4_HC_D * Q4_HC_LOW))
        .map(|i| crate::cuda_ffi::f32_to_bf16_rn_scalar((((i * 41) % 173) as f32 - 86.0) * 0.015))
        .collect();
    let d_hn_xq = DeviceBuf::alloc_zeroed(&ctx, b_hc * Q4_HC_D).unwrap();
    let d_hn_xsc = DeviceBuf::alloc_zeroed(&ctx, b_hc * (Q4_HC_D / 128) * 4).unwrap();
    let d_hl_solo = DeviceBuf::alloc_zeroed(&ctx, 6 * Q4_HC_LOW * 4).unwrap();
    let d_hl_b6 = DeviceBuf::alloc_zeroed(&ctx, b_hc * Q4_HC_LOW * 4).unwrap();
    let d_inj_solo = DeviceBuf::alloc_zeroed(&ctx, 6 * 4 * 4).unwrap();
    let d_inj_b6 = DeviceBuf::alloc_zeroed(&ctx, b_hc * 4 * 4).unwrap();
    let d_ox_solo = DeviceBuf::alloc_zeroed(&ctx, 6 * Q4_D * 4).unwrap();
    let d_ox_b6 = DeviceBuf::alloc_zeroed(&ctx, 6 * Q4_D * 4).unwrap();
    let d_ox_tc = DeviceBuf::alloc_zeroed(&ctx, b_hc * Q4_D * 4).unwrap();
    let d_ox_bf16 = DeviceBuf::alloc_zeroed(&ctx, b_hc * Q4_D * 2).unwrap();
    let d_inj_tc = DeviceBuf::alloc_zeroed(&ctx, b_hc * 4 * 4).unwrap();

    for fmt in [
        Q4DenseFmt::Q8,
        Q4DenseFmt::Q6,
        Q4DenseFmt::Q4,
        Q4DenseFmt::Fp8,
    ] {
        let q_wd = BlockQuantGpu::from_host(
            &ctx,
            &quantize_bf16_matrix(&h_wd, Q4_HC_LOW, Q4_HC_D, fmt).unwrap(),
        )
        .unwrap();
        let q_wu = BlockQuantGpu::from_host(
            &ctx,
            &quantize_bf16_matrix(&h_wu, Q4_HC_D, Q4_HC_LOW, fmt).unwrap(),
        )
        .unwrap();
        let kfmt = fmt.as_kernel_fmt().unwrap();

        if fmt != Q4DenseFmt::Fp8 {
            let mut xi = d_hn.ptr;
            let mut xq = d_hn_xq.ptr;
            let mut xs = d_hn_xsc.ptr;
            let mut c = Q4_HC_D as i32;
            let mut qa: [*mut c_void; 4] = [
                (&mut xi as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut c as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.pf_q8_quant_act.func,
                        (Q4_HC_D / 128) as u32,
                        b_hc as u32,
                        1,
                        32,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        qa.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "quant hc_norm",
                )
                .unwrap();
            }
        }

        // Solo HC (`B = 1` x 6)
        for t in 0..6usize {
            let mut wdm = q_wd.main.ptr;
            let mut wda = q_wd.aux.as_ref().map_or(0, |b| b.ptr);
            let mut wds = q_wd.scales_f16.ptr;
            let mut inj = d_inj_w.ptr;
            let mut hn = d_hn.ptr + (t * Q4_HC_D * 4) as u64;
            let mut xq_null: CUdeviceptr = 0;
            let mut xs_null: CUdeviceptr = 0;
            let mut hl = d_hl_solo.ptr + (t * Q4_HC_LOW * 4) as u64;
            let mut hi = d_inj_solo.ptr + (t * 4 * 4) as u64;
            let mut bb = 1i32;
            let mut fv = kfmt;
            let mut a1: [*mut c_void; 11] = [
                (&mut wdm as *mut CUdeviceptr).cast(),
                (&mut wda as *mut CUdeviceptr).cast(),
                (&mut wds as *mut CUdeviceptr).cast(),
                (&mut inj as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut xq_null as *mut CUdeviceptr).cast(),
                (&mut xs_null as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hi as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.bq_hc_down_inj_b8.func,
                        258,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "solo hc_down",
                )
                .unwrap();
            }
            let mut wum = q_wu.main.ptr;
            let mut wua = q_wu.aux.as_ref().map_or(0, |b| b.ptr);
            let mut wus = q_wu.scales_f16.ptr;
            let mut ox = d_ox_solo.ptr + (t * Q4_D * 4) as u64;
            let mut a2: [*mut c_void; 8] = [
                (&mut wum as *mut CUdeviceptr).cast(),
                (&mut wua as *mut CUdeviceptr).cast(),
                (&mut wus as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut ox as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.bq_hc_up_mix4_b8.func,
                        512,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "solo hc_up",
                )
                .unwrap();
            }
        }

        // Verify HC (`B = 67` for down, `B = 6` for SIMT up, `M = 67` for TC up!)
        {
            let mut wdm = q_wd.main.ptr;
            let mut wda = q_wd.aux.as_ref().map_or(0, |b| b.ptr);
            let mut wds = q_wd.scales_f16.ptr;
            let mut inj = d_inj_w.ptr;
            let mut hn = d_hn.ptr;
            let mut xq = if fmt == Q4DenseFmt::Fp8 {
                0
            } else {
                d_hn_xq.ptr
            };
            let mut xs = if fmt == Q4DenseFmt::Fp8 {
                0
            } else {
                d_hn_xsc.ptr
            };
            let mut hl = d_hl_b6.ptr;
            let mut hi = d_inj_b6.ptr;
            let mut bb = b_hc as i32;
            let mut fv = kfmt;
            let mut a1: [*mut c_void; 11] = [
                (&mut wdm as *mut CUdeviceptr).cast(),
                (&mut wda as *mut CUdeviceptr).cast(),
                (&mut wds as *mut CUdeviceptr).cast(),
                (&mut inj as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hi as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.bq_hc_down_inj_b8.func,
                        258,
                        (b_hc as u32).div_ceil(8),
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "b67 hc_down",
                )
                .unwrap();
            }
            let mut wum = q_wu.main.ptr;
            let mut wua = q_wu.aux.as_ref().map_or(0, |b| b.ptr);
            let mut wus = q_wu.scales_f16.ptr;
            let mut ox = d_ox_b6.ptr;
            let mut bb6 = 6i32;
            let mut a2: [*mut c_void; 8] = [
                (&mut wum as *mut CUdeviceptr).cast(),
                (&mut wua as *mut CUdeviceptr).cast(),
                (&mut wus as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut ox as *mut CUdeviceptr).cast(),
                (&mut bb6 as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.bq_hc_up_mix4_b8.func,
                        512,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "b6 hc_up",
                )
                .unwrap();
            }
            let mut ox_tc = d_ox_tc.ptr;
            let mut ox_bf16 = d_ox_bf16.ptr;
            let mut io_tc = d_inj_tc.ptr;
            let mut a3: [*mut c_void; 11] = [
                (&mut wum as *mut CUdeviceptr).cast(),
                (&mut wua as *mut CUdeviceptr).cast(),
                (&mut wus as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut hi as *mut CUdeviceptr).cast(),
                (&mut ox_tc as *mut CUdeviceptr).cast(),
                (&mut ox_bf16 as *mut CUdeviceptr).cast(),
                (&mut io_tc as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.pf_hc_up_mix4_bq_tc.func,
                        32,
                        (b_hc as u32).div_ceil(64),
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a3.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "pf_hc_up_mix4_bq_tc",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();

        let mut h_ox_solo = vec![0.0f32; 6 * Q4_D];
        let mut h_ox_b6 = vec![0.0f32; 6 * Q4_D];
        let mut h_ox_tc = vec![0.0f32; 6 * Q4_D];
        let mut h_inj_solo = vec![0.0f32; 24];
        let mut h_inj_tc = vec![0.0f32; 24];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_ox_solo.as_mut_ptr().cast(),
                    d_ox_solo.ptr,
                    6 * Q4_D * 4,
                ),
                "DtoH ox_solo",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_ox_b6.as_mut_ptr().cast(), d_ox_b6.ptr, 6 * Q4_D * 4),
                "DtoH ox_b6",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_ox_tc.as_mut_ptr().cast(), d_ox_tc.ptr, 6 * Q4_D * 4),
                "DtoH ox_tc",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_inj_solo.as_mut_ptr().cast(), d_inj_solo.ptr, 24 * 4),
                "DtoH inj_solo",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_inj_tc.as_mut_ptr().cast(), d_inj_tc.ptr, 24 * 4),
                "DtoH inj_tc",
            )
            .unwrap();
        }
        for i in 0..24 {
            assert_eq!(
                h_inj_solo[i].to_bits(),
                h_inj_tc[i].to_bits(),
                "0-ULP inj mismatch on {fmt:?}"
            );
        }
        for i in 0..(6 * Q4_D) {
            assert_eq!(
                h_ox_solo[i].to_bits(),
                h_ox_b6[i].to_bits(),
                "0-ULP HC Solo vs Verify mismatch on {fmt:?} idx={i}"
            );
            if fmt != Q4DenseFmt::Fp8 {
                assert_eq!(
                    h_ox_solo[i].to_bits(),
                    h_ox_tc[i].to_bits(),
                    "0-ULP HC Solo vs Prefill TC mismatch on {fmt:?} idx={i}"
                );
            }
        }
    }
    eprintln!("[PASS] q4_bq_kernels_0ulp_solo_verify_and_prefill_tc: Q8/Q6/Q4/FP8 0-ULP exact!");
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
                ch_fns.calibrate.func,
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
                        fns.bf16_gemv_b8.func,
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
                        fns.argmax_vocab.func,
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

#[test]
#[ignore = "requires physical Blackwell GPU (sm_120/sm_121) for masked CertHead #806 verification"]
fn q4_cert_head_masked_0ulp_edge_cases_806() {
    use crate::grammar::AllowBitset;

    let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA init"));
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    let mut rng = 0x8060_CAFE_BABE_1234u64;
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
    // Plant huge positive weights in rows `0` and `1` so any buggy fixed fallback seed `0`/`1`
    // would immediately beat legitimate rows when `0` and `1` are disallowed!
    for r in [0usize, 1usize] {
        for c in 0..Q4_D {
            h_w[r * Q4_D + c] = crate::cuda_ffi::f32_to_bf16_rn_scalar(0.75);
        }
    }
    // Exact tie pair: copy row `12345` into `67890`.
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

    let ch =
        super::cert_head::Q4CertHeadGpu::try_new(&ctx, fns._module, d_w.ptr, d_gamma.ptr, 0, 0)
            .expect("calibrate Q4CertHeadGpu")
            .expect("Q4CertHeadGpu active");

    let think_id = crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize;
    let make_x_for_row = |target_r: usize, scale: f32| -> Vec<f32> {
        let mut x = vec![0.0f32; Q4_D];
        for c in 0..Q4_D {
            let w_val = f32::from_bits((h_w[target_r * Q4_D + c] as u32) << 16);
            x[c] = w_val * scale;
        }
        x
    };

    let d_logits = DeviceBuf::alloc_zeroed(&ctx, 8 * Q4_VOCAB * 4).expect("alloc d_logits");
    let d_out_ref = DeviceBuf::alloc_zeroed(&ctx, 8 * 4).expect("alloc d_out_ref");
    let d_out_ch = DeviceBuf::alloc_zeroed(&ctx, 8 * 4).expect("alloc d_out_ch");

    let run_batch = |label: &str,
                     m_rows: usize,
                     h_x_flat: &[f32],
                     bitset: &AllowBitset,
                     forbid: i32|
     -> (Vec<i32>, Vec<i32>) {
        let d_x =
            DeviceBuf::from_host_bytes(&ctx, crate::certified_head::f32_slice_bytes(h_x_flat))
                .expect("upload d_x");
        let d_bs = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(bitset.as_u32_slice().as_ptr().cast(), bitset.byte_len())
        })
        .expect("upload bitset");

        // Reference: dense BF16 GEMV + `q4_mask_logits_allow_bitset` + optional `forbid` + `q4_argmax_vocab`
        let mut wp = d_w.ptr;
        let mut xp = d_x.ptr;
        let mut yp = d_logits.ptr;
        let mut rows = Q4_VOCAB as i32;
        let mut cols = Q4_D as i32;
        let mut bb = m_rows as i32;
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
                    fns.bf16_gemv_b8.func,
                    (Q4_VOCAB as u32).div_ceil(16),
                    1,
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
        for j in 0..m_rows {
            let mut lg = d_logits.ptr + (j * Q4_VOCAB * 4) as u64;
            let mut aw = d_bs.ptr;
            let mut am: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut aw as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.mask_logits_allow_bitset.func,
                        (Q4_VOCAB / 256) as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        am.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "ref mask_allow_bitset",
                )
                .unwrap();
            }
            if forbid >= 0 {
                ctx.sync_compute().unwrap();
                let neg_inf = f32::NEG_INFINITY.to_bits();
                let dst = lg + (forbid as usize * 4) as u64;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(dst, (&neg_inf as *const u32).cast(), 4),
                        "ref mask forbid",
                    )
                    .unwrap();
                }
            }
            let mut out = d_out_ref.ptr + (j * 4) as u64;
            let mut aa: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.argmax_vocab.func,
                        1,
                        1,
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

        // Masked CertHead (`#806` M=1 and `#1019` M=2..=8)
        ch.enqueue_greedy_masked(
            &ctx,
            ctx.compute_stream,
            d_w.ptr,
            d_x.ptr,
            m_rows,
            d_out_ch.ptr,
            d_bs.ptr,
            forbid,
        )
        .expect("masked cert_head enqueue");
        ctx.sync_compute().unwrap();

        let mut ref_ids = vec![-1i32; m_rows];
        let mut got_ids = vec![-1i32; m_rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(ref_ids.as_mut_ptr().cast(), d_out_ref.ptr, m_rows * 4),
                "DtoH ref",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(got_ids.as_mut_ptr().cast(), d_out_ch.ptr, m_rows * 4),
                "DtoH got",
            )
            .unwrap();
        }
        let sus_cnts = ch.read_last_suspect_counts(&ctx, m_rows).unwrap();
        assert_eq!(
            got_ids, ref_ids,
            "[{label}] m={m_rows} 0-ULP mismatch: masked={got_ids:?} vs dense={ref_ids:?} (suspects={sus_cnts:?})"
        );
        (got_ids, sus_cnts)
    };
    let run_case = |label: &str, h_x: &[f32], bitset: &AllowBitset, forbid: i32| -> (i32, i32) {
        let (ids, sus) = run_batch(label, 1, h_x, bitset, forbid);
        (ids[0], sus[0])
    };

    // Case 1: Global max (row 0 & row 1 & row 1000) disallowed -> must pick best eligible row
    {
        let mut bs = AllowBitset::new_empty(Q4_VOCAB);
        for v in 2..Q4_VOCAB {
            if v != 1000 {
                bs.allow(v);
            }
        }
        let x_pos = vec![1.0f32; Q4_D]; // strongly favors planted rows 0 and 1!
        let (got, _) = run_case("id_0_1_disallowed_huge_weights", &x_pos, &bs, -1);
        assert!(got >= 2 && got != 1000, "picked disallowed token {got}");

        let x_1000 = make_x_for_row(1000, 10.0);
        let (got2, _) = run_case("global_max_1000_disallowed", &x_1000, &bs, -1);
        assert!(got2 >= 2 && got2 != 1000, "picked disallowed max {got2}");
    }

    // Case 2: Exact ties (`12345` vs `67890`): both allowed -> `12345`; `12345` disallowed -> `67890`
    {
        let x_tie = make_x_for_row(12345, 8.0);
        let mut bs_both = AllowBitset::new_empty(Q4_VOCAB);
        for v in 2..Q4_VOCAB {
            bs_both.allow(v);
        }
        let (g1, _) = run_case("tie_both_allowed", &x_tie, &bs_both, -1);
        assert_eq!(g1, 12345);

        let mut bs_only_hi = AllowBitset::new_empty(Q4_VOCAB);
        for v in 2..Q4_VOCAB {
            if v != 12345 {
                bs_only_hi.allow(v);
            }
        }
        let (g2, _) = run_case("tie_lower_disallowed", &x_tie, &bs_only_hi, -1);
        assert_eq!(g2, 67890);
    }

    // Case 3: Exactly 1 eligible token (far from 0/1)
    {
        let mut bs = AllowBitset::new_empty(Q4_VOCAB);
        bs.allow(123457);
        let x = make_x_for_row(5000, 8.0);
        let (g, _) = run_case("single_eligible_123457", &x, &bs, -1);
        assert_eq!(g, 123457);
    }

    // Case 4: Empty eligible set (all-zero bitset AND single bit equal to `forbid_id`)
    {
        let bs_empty = AllowBitset::new_empty(Q4_VOCAB);
        let x = make_x_for_row(5000, 8.0);
        let (g0, _) = run_case("empty_allow_bitset", &x, &bs_empty, -1);
        assert_eq!(g0, 0);

        let mut bs_only_forbid = AllowBitset::new_empty(Q4_VOCAB);
        bs_only_forbid.allow(think_id);
        let (g1, _) = run_case(
            "only_forbid_id_allowed",
            &x,
            &bs_only_forbid,
            think_id as i32,
        );
        assert_eq!(g1, 0);
    }

    // Case 5: `forbid_id` allowed in bitset but excluded by `forbid_id`
    {
        let mut bs = AllowBitset::new_empty(Q4_VOCAB);
        for v in 2..Q4_VOCAB {
            bs.allow(v);
        }
        let x_think = make_x_for_row(think_id, 12.0);
        let (g_allow, _) = run_case("think_allowed", &x_think, &bs, -1);
        assert_eq!(g_allow, think_id as i32);
        let (g_forbid, _) = run_case("think_forbidden", &x_think, &bs, think_id as i32);
        assert_ne!(g_forbid, think_id as i32);
        assert!(g_forbid >= 2);
    }

    // Case 6: Suspect-buffer overflow (`cnt > 16384`): `x = 0` forces ALL eligible rows to tie at `0.0`!
    // Disallow `0..=500` so Stage 4 overflow fallback MUST exclude `0..=500` and return `501`!
    {
        let mut bs = AllowBitset::new_empty(Q4_VOCAB);
        for v in 501..Q4_VOCAB {
            bs.allow(v);
        }
        let x_zero = vec![0.0f32; Q4_D];
        let (g_ovf, sus_cnt) = run_case("suspect_overflow_full_fallback", &x_zero, &bs, -1);
        assert!(
            sus_cnt > 16_384,
            "expected suspect overflow > 16384, got {sus_cnt}"
        );
        assert_eq!(
            g_ovf, 501,
            "overflow fallback must pick smallest eligible ID 501"
        );
    }

    // Case 7 (`#1019`): Multi-row `m = 2..=8` with distinct per-row inputs (normal, tie, forbid,
    // `+0`/`-0` overflow, `NaN`, 1-bit flip, empty/all-`-inf`) matching dense reference bit-exact!
    {
        let mut bs_wide = AllowBitset::new_empty(Q4_VOCAB);
        for v in 2..Q4_VOCAB {
            bs_wide.allow(v);
        }
        let row_bank: [Vec<f32>; 8] = [
            make_x_for_row(5000, 10.0),
            make_x_for_row(12345, 8.0),
            make_x_for_row(think_id, 12.0),
            vec![0.0f32; Q4_D],
            vec![-0.0f32; Q4_D],
            vec![f32::NAN; Q4_D],
            make_x_for_row(99999, 9.0),
            make_x_for_row(200123, 11.0),
        ];
        for m in 2..=8usize {
            let flat: Vec<f32> = row_bank[..m].iter().flatten().copied().collect();
            let (got, sus) = run_batch("multirow_edges_1019", m, &flat, &bs_wide, think_id as i32);
            assert_eq!(got[1], 12345);
            if m >= 3 {
                assert_ne!(got[2], think_id as i32);
            }
            if m >= 4 {
                assert_eq!(got[3], 2);
                assert!(sus[3] > 16_384);
            }
            if m >= 5 {
                assert_eq!(got[4], 2);
            }
            if m >= 6 {
                assert_eq!(got[5], 0);
            }
        }
        let mut bs_flip = bs_wide.clone();
        bs_flip.disallow(12345);
        let flat4: Vec<f32> = row_bank[..4].iter().flatten().copied().collect();
        assert_eq!(
            run_batch(
                "multirow_1bit_flip_1019",
                4,
                &flat4,
                &bs_flip,
                think_id as i32
            )
            .0[1],
            67890
        );
        let flat8: Vec<f32> = row_bank.iter().flatten().copied().collect();
        assert_eq!(
            run_batch(
                "multirow_empty_1019",
                8,
                &flat8,
                &AllowBitset::new_empty(Q4_VOCAB),
                -1
            )
            .0,
            vec![0i32; 8]
        );
    }

    eprintln!("[PASS] q4_cert_head_masked_0ulp_edge_cases_806: M=1..=8 masked CertHead edge cases 0-ULP exact");
}

#[test]
#[ignore = "requires physical Blackwell GPU + Q4_TEST_WEIGHTS_DIR for lazy read_logits & Graph replay #806"]
fn q4_cert_head_masked_lazy_read_logits_and_graph_806() {
    use crate::grammar::AllowBitset;
    use crate::qwen_bpe::QwenBpeTokenizer;
    use crate::serving::pipeline::build_japanese_script_allow_bitset;

    let model_dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("set Q4_TEST_WEIGHTS_DIR");
    let path = std::path::Path::new(&model_dir);
    let tok_path = if path.join("tokenizer.json").exists() {
        path.join("tokenizer.json")
    } else {
        path.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer");
    let (ja_bs, dis_cnt) = build_japanese_script_allow_bitset(
        Q4_VOCAB,
        |id| tok.is_special_token(id),
        |id| tok.decode_token_bytes(id),
    );
    assert!(
        dis_cnt > 50_000,
        "expected >50k disallowed JA tokens, got {dis_cnt}"
    );

    let mut alt_bs = AllowBitset::new_empty(Q4_VOCAB);
    for v in (0..Q4_VOCAB).step_by(3) {
        alt_bs.allow(v);
    }

    let prompt = "日本の量子コンピュータ研究と半導体技術の最新動向について簡潔に説明してください。";
    let prompt_ids = tok.encode(prompt);

    // Load two engines: `eng_masked` (CertHead ON) vs `eng_ref` (CertHead OFF, dense BF16 lm_head).
    // Note: run sequentially so VRAM fits comfortably even on 32 GB cards.
    let run_sequence = |disable_cert_head: bool| -> (Vec<u32>, Vec<Vec<f32>>, Vec<u32>, Vec<f32>) {
        if disable_cert_head {
            std::env::set_var("LEANSONIC_CERT_HEAD", "0");
        } else {
            std::env::remove_var("LEANSONIC_CERT_HEAD");
        }
        let mut eng = Qwen4GpuEngine::load_from_dir(path, 2048).expect("load engine");
        eng.forbid_thinking = true;
        eng.set_allow_bitset(&ja_bs).expect("set ja_bs");

        // Request 1: prefill -> 4 masked Graph-replayed steps, verifying lazy `read_logits()`
        // after subsequent `set_allow_bitset(&alt_bs)` and `clear_allow_bitset()`, plus toggle off/on!
        let mut cur = eng.prefill_slot(0, &prompt_ids).expect("prefill");
        let mut seq1 = vec![cur];
        let mut snaps: Vec<Vec<f32>> = Vec::new();

        // Step 0 (captures masked Graph) -> overwrite mask to `alt_bs` -> lazy `read_logits()` MUST reflect `ja_bs`!
        cur = eng.forward_token(cur, true).expect("step 0");
        seq1.push(cur);
        eng.set_allow_bitset(&alt_bs).expect("overwrite alt_bs");
        snaps.push(eng.read_logits().expect("lazy read_logits after overwrite"));

        // Step 1 (replays masked Graph with `alt_bs`!) -> `clear_allow_bitset()` -> lazy `read_logits()` MUST reflect `alt_bs`!
        cur = eng.forward_token(cur, true).expect("step 1");
        seq1.push(cur);
        eng.clear_allow_bitset();
        snaps.push(eng.read_logits().expect("lazy read_logits after clear"));

        // Step 2 (code-fence unlocked / unmasked Graph!) -> re-enable `ja_bs` -> lazy `read_logits()` MUST reflect UNMASKED!
        cur = eng.forward_token(cur, true).expect("step 2");
        seq1.push(cur);
        eng.set_allow_bitset(&ja_bs).expect("re-enable ja_bs");
        snaps.push(eng.read_logits().expect("lazy read_logits after re-enable"));

        // Steps 3..12 (re-entered `ja_bs` masked Graph replay for 10 steps)
        for s in 3..13 {
            cur = eng
                .forward_token(cur, true)
                .unwrap_or_else(|e| panic!("step {s}: {e}"));
            seq1.push(cur);
        }
        snaps.push(
            eng.read_logits()
                .expect("lazy read_logits after 10 ja steps"),
        );

        // Request 2 (sequential request after `reset()`): verify clean state & mask replay!
        eng.reset().expect("reset");
        eng.set_allow_bitset(&ja_bs).expect("set ja_bs req2");
        let mut cur2 = eng.prefill_slot(0, &prompt_ids).expect("prefill req2");
        let mut seq2 = vec![cur2];
        for s in 0..8 {
            cur2 = eng
                .forward_token(cur2, true)
                .unwrap_or_else(|e| panic!("req2 step {s}: {e}"));
            seq2.push(cur2);
        }
        let snap2 = eng.read_logits().expect("req2 read_logits");
        (seq1, snaps, seq2, snap2)
    };

    let (got_seq1, got_snaps, got_seq2, got_snap2) = run_sequence(false);
    let (ref_seq1, ref_snaps, ref_seq2, ref_snap2) = run_sequence(true);
    std::env::remove_var("LEANSONIC_CERT_HEAD");

    assert_eq!(got_seq1, ref_seq1, "Request 1 generated token IDs diverged");
    assert_eq!(got_seq2, ref_seq2, "Request 2 generated token IDs diverged");
    for (i, (g, r)) in got_snaps.iter().zip(ref_snaps.iter()).enumerate() {
        assert_eq!(g.len(), r.len());
        let mismatches = g
            .iter()
            .zip(r.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "Lazy read_logits snapshot #{i} had {mismatches} ULP mismatches!"
        );
    }
    let m2 = got_snap2
        .iter()
        .zip(ref_snap2.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(m2, 0, "Request 2 lazy read_logits had {m2} ULP mismatches!");
    eprintln!(
        "[PASS] q4_cert_head_masked_lazy_read_logits_and_graph_806: 100% 0-ULP across mask overwrite, clear, toggle, Graph replay, and sequential reset"
    );
}

#[test]
fn q4_gemv_bq_prequant_invariant_guards_short_prefill_tails() {
    // B=1 allows on-the-fly SMEM quantization (`xq_pre == 0, xsc_pre == 0`).
    for fmt in 0..=3 {
        assert!(check_gemv_bq_prequant_invariant(1, fmt, 0, 0).is_ok());
    }
    // FP8 (`fmt == 3`) streams `x_f32` directly even for `b > 1`.
    for &b in &[2, 19, 29, 31] {
        assert!(check_gemv_bq_prequant_invariant(b, 3, 0, 0).is_ok());
    }
    // Q8/Q6/Q4 (`fmt in 0..=2`) with `b in 2..=31` MUST fail closed if `xq_pre == 0` or `xsc_pre == 0`!
    for &b in &[2, 19, 29, 31] {
        for fmt in 0..=2 {
            assert!(check_gemv_bq_prequant_invariant(b, fmt, 0, 0).is_err());
            assert!(check_gemv_bq_prequant_invariant(b, fmt, 0x1000, 0).is_err());
            assert!(check_gemv_bq_prequant_invariant(b, fmt, 0, 0x2000).is_err());
            assert!(check_gemv_bq_prequant_invariant(b, fmt, 0x1000, 0x2000).is_ok());
        }
    }
}

#[test]
fn q4_mtp_proxy_top1_prob_forbid_and_tiebreak_exact() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let Ok(fns) = Q4Kernels::compile(&ctx) else {
        return;
    };
    let mut h_logits = vec![-12.0f32; Q4_VOCAB];
    for (i, v) in h_logits.iter_mut().enumerate() {
        *v = -8.0 - ((i % 31) as f32) * 0.25;
    }
    let think_id = crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize;
    h_logits[think_id] = 14.5;
    h_logits[17_777] = 11.25;
    h_logits[188_888] = 11.25; // exact tie -> must choose 17,777!
    h_logits[42_000] = 10.25;

    let lg_bytes =
        unsafe { core::slice::from_raw_parts(h_logits.as_ptr().cast::<u8>(), Q4_VOCAB * 4) };
    let d_lg = DeviceBuf::from_host_bytes(&ctx, lg_bytes).expect("d_lg");
    let h_out = PinnedHostBuf::alloc_zeroed(&ctx, 16).expect("h_out");

    for &(forbid, exp_id) in &[(-1i32, think_id as i32), (think_id as i32, 17_777i32)] {
        let mut lg = d_lg.ptr;
        let mut fb = forbid;
        let mut oid = h_out.dev_ptr;
        let mut op = h_out.dev_ptr + 4;
        let mut args: [*mut c_void; 4] = [
            (&mut lg as *mut CUdeviceptr).cast(),
            (&mut fb as *mut i32).cast(),
            (&mut oid as *mut CUdeviceptr).cast(),
            (&mut op as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.mtp_proxy_top1_prob.func,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mtp_proxy_top1_prob",
            )
            .unwrap();
        }
        ctx.sync_compute().unwrap();
        let (got_id, got_p) = unsafe {
            (
                core::ptr::read_volatile(h_out.host_ptr as *const i32),
                core::ptr::read_volatile(h_out.host_ptr.add(4) as *const f32),
            )
        };
        let max_v = h_logits[exp_id as usize] as f64;
        let sum_exp: f64 = h_logits
            .iter()
            .enumerate()
            .filter(|&(idx, _)| forbid < 0 || idx != forbid as usize)
            .map(|(_, &x)| ((x as f64) - max_v).exp())
            .sum();
        let exp_p = (1.0 / sum_exp) as f32;
        assert_eq!(got_id, exp_id, "top1 mismatch for forbid={forbid}");
        assert!(
            (got_p - exp_p).abs() < 2e-3,
            "prob mismatch for forbid={forbid}: got {got_p}, expected {exp_p}"
        );
    }
}

#[test]
fn q4_vf_fp8_hc_16cta_split_inj_0ulp_batch_invariance() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let Ok(fns) = Q4Kernels::compile(&ctx) else {
        return;
    };
    let mk_bf16 = |len: usize, seed: usize| -> Vec<u16> {
        (0..len)
            .map(|i| {
                let v =
                    (((i.wrapping_mul(37).wrapping_add(seed)) % 251) as f32 - 125.0) * 0.0078125;
                (v.to_bits() >> 16) as u16
            })
            .collect()
    };
    let md_q = dense_quant::quantize_bf16_matrix(
        &mk_bf16(Q4_HC_LOW * Q4_HC_D, 11),
        Q4_HC_LOW,
        Q4_HC_D,
        dense_quant::Q4DenseFmt::Fp8,
    )
    .unwrap();
    let mu_q = dense_quant::quantize_bf16_matrix(
        &mk_bf16(Q4_HC_D * Q4_HC_LOW, 29),
        Q4_HC_D,
        Q4_HC_LOW,
        dense_quant::Q4DenseFmt::Fp8,
    )
    .unwrap();
    let md_gpu = dense_quant::BlockQuantGpu::from_host(&ctx, &md_q).unwrap();
    let mu_gpu = dense_quant::BlockQuantGpu::from_host(&ctx, &mu_q).unwrap();
    let inj_u16 = mk_bf16(4 * Q4_HC_D, 53);
    let inj_bytes =
        unsafe { core::slice::from_raw_parts(inj_u16.as_ptr().cast::<u8>(), 4 * Q4_HC_D * 2) };
    let d_inj_w = DeviceBuf::from_host_bytes(&ctx, inj_bytes).unwrap();

    const B_MAX: usize = 16;
    let h_hn: Vec<f32> = (0..(B_MAX * Q4_HC_D))
        .map(|i| (((i * 19 + 7) % 199) as f32 - 99.0) * 0.015625)
        .collect();
    let hn_bytes =
        unsafe { core::slice::from_raw_parts(h_hn.as_ptr().cast::<u8>(), h_hn.len() * 4) };
    let d_hn = DeviceBuf::from_host_bytes(&ctx, hn_bytes).unwrap();
    let d_xq = DeviceBuf::alloc_zeroed(&ctx, B_MAX * Q4_HC_D).unwrap();
    let d_xs = DeviceBuf::alloc_zeroed(&ctx, B_MAX * 64 * 4).unwrap();
    let d_hl = DeviceBuf::alloc_zeroed(&ctx, 64 * (8 * Q4_HC_LOW + 16) * 4).unwrap();
    let d_hi_16 = DeviceBuf::alloc_zeroed(&ctx, B_MAX * 4 * 4).unwrap();
    let d_ox_16 = DeviceBuf::alloc_zeroed(&ctx, B_MAX * Q4_D * 4).unwrap();
    let d_hi_1 = DeviceBuf::alloc_zeroed(&ctx, 16).unwrap();
    let d_ox_1 = DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4).unwrap();

    let run_pair = |hn_p: CUdeviceptr, hi_p: CUdeviceptr, ox_p: CUdeviceptr, b: i32| {
        let mut xi = hn_p;
        let mut xq = d_xq.ptr;
        let mut xs = d_xs.ptr;
        let mut cols = Q4_HC_D as i32;
        let mut qa: [*mut c_void; 4] = [
            (&mut xi as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut cols as *mut i32).cast(),
        ];
        let mut wdm = md_gpu.main.ptr;
        let mut wds = md_gpu.scales_f16.ptr;
        let mut iw = d_inj_w.ptr;
        let mut hl = d_hl.ptr;
        let mut hi = hi_p;
        let mut bb = b;
        let mut ad: [*mut c_void; 9] = [
            (&mut wdm as *mut CUdeviceptr).cast(),
            (&mut wds as *mut CUdeviceptr).cast(),
            (&mut iw as *mut CUdeviceptr).cast(),
            (&mut xi as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut hl as *mut CUdeviceptr).cast(),
            (&mut hi as *mut CUdeviceptr).cast(),
            (&mut bb as *mut i32).cast(),
        ];
        let mut wum = mu_gpu.main.ptr;
        let mut wus = mu_gpu.scales_f16.ptr;
        let mut ox = ox_p;
        let mut au: [*mut c_void; 7] = [
            (&mut wum as *mut CUdeviceptr).cast(),
            (&mut wus as *mut CUdeviceptr).cast(),
            (&mut hl as *mut CUdeviceptr).cast(),
            (&mut xi as *mut CUdeviceptr).cast(),
            (&mut ox as *mut CUdeviceptr).cast(),
            (&mut hi as *mut CUdeviceptr).cast(),
            (&mut bb as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.pf_fp8_quant_act.func,
                    8,
                    b as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    qa.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "quant",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.vf_fp8_hc_down_inj_b8.func,
                    272,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    ad.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "down_inj",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.vf_fp8_hc_up_mix4_b8.func,
                    (Q4_D / 8) as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    au.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "up_mix4",
            )
            .unwrap();
        }
    };

    run_pair(d_hn.ptr, d_hi_16.ptr, d_ox_16.ptr, B_MAX as i32);
    ctx.sync_compute().unwrap();
    let mut hi_b16 = vec![0u32; B_MAX * 4];
    let mut ox_b16 = vec![0u32; B_MAX * Q4_D];
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(hi_b16.as_mut_ptr().cast(), d_hi_16.ptr, B_MAX * 16),
            "DtoH hi16",
        )
        .unwrap();
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(ox_b16.as_mut_ptr().cast(), d_ox_16.ptr, B_MAX * Q4_D * 4),
            "DtoH ox16",
        )
        .unwrap();
    }

    for row in [0usize, 7, 15] {
        run_pair(
            d_hn.ptr + (row * Q4_HC_D * 4) as u64,
            d_hi_1.ptr,
            d_ox_1.ptr,
            1,
        );
        ctx.sync_compute().unwrap();
        let mut hi_1 = [0u32; 4];
        let mut ox_1 = vec![0u32; Q4_D];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(hi_1.as_mut_ptr().cast(), d_hi_1.ptr, 16),
                "DtoH hi1",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(ox_1.as_mut_ptr().cast(), d_ox_1.ptr, Q4_D * 4),
                "DtoH ox1",
            )
            .unwrap();
        }
        assert_eq!(
            &hi_b16[row * 4..(row + 1) * 4],
            &hi_1,
            "0-ULP inj mismatch at row {row}"
        );
        assert_eq!(
            &ox_b16[row * Q4_D..(row + 1) * Q4_D],
            &ox_1[..],
            "0-ULP out_x mismatch at row {row}"
        );
    }
}

#[test]
fn gdn_wy_fp8_guard_blocks_non_blackwell_and_exact_cross_sku_parity() {
    // Issue #645: Blackwell sm_120/sm_121 with opt-in enabled & cross-SKU parity off -> allowed.
    assert!(gdn_wy_fp8_allowed(Some((12, 0)), false, true));
    assert!(gdn_wy_fp8_allowed(Some((12, 1)), false, true));

    // Non-Blackwell GPUs (sm_80 / sm_89 / sm_90 / unknown) MUST fail closed to FP16 WY.
    assert!(!gdn_wy_fp8_allowed(Some((8, 0)), false, true));
    assert!(!gdn_wy_fp8_allowed(Some((8, 9)), false, true));
    assert!(!gdn_wy_fp8_allowed(Some((9, 0)), false, true));
    assert!(!gdn_wy_fp8_allowed(None, false, true));

    // LEANSONIC_EXACT_CROSS_SKU_PARITY=1 MUST disable FP8 WY even on Blackwell.
    assert!(!gdn_wy_fp8_allowed(Some((12, 0)), true, true));
    assert!(!gdn_wy_fp8_allowed(Some((12, 1)), true, true));

    // Default `off` mode MUST disable FP8 WY.
    assert!(!gdn_wy_fp8_allowed(Some((12, 0)), false, false));
}

#[test]
fn q4_pf_qsa_select_top512_fast_device_meta_0ulp_ties_742() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");
    let n_blocks = 16_384usize; // 65,536 tokens / 4 = 16,384 blocks (64K sparse regime)
    let pos = (n_blocks * 4 - 1) as i32;
    let mut scores = vec![0.0f32; n_blocks];
    for (i, s) in scores.iter_mut().enumerate() {
        *s = match i % 16 {
            0 => 1.5,
            1 => {
                if i < 2048 {
                    0.75
                } else {
                    0.25
                }
            }
            2 | 3 => 0.5, // Multi-way ties right across k=512 cutoff
            4 => 0.0,
            5 => -0.0,
            _ => -2.25 - ((i % 7) as f32) * 0.125,
        };
    }
    let scores_bytes =
        unsafe { core::slice::from_raw_parts(scores.as_ptr().cast::<u8>(), n_blocks * 4) };
    let d_scores = DeviceBuf::from_host_bytes(&ctx, scores_bytes).expect("d_scores");
    let meta = [0i32, pos];
    let meta_bytes = unsafe { core::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), 8) };
    let d_meta = DeviceBuf::from_host_bytes(&ctx, meta_bytes).expect("d_meta");
    let d_sel = DeviceBuf::alloc_zeroed(&ctx, 512 * 4).expect("d_sel");

    let mut sc = d_scores.ptr;
    let mut sp = 0i32;
    let mut ms = n_blocks as i32;
    let mut out = d_sel.ptr;
    let mut sm = d_meta.ptr;
    let mut args: [*mut c_void; 5] = [
        (&mut sc as *mut CUdeviceptr).cast(),
        (&mut sp as *mut i32).cast(),
        (&mut ms as *mut i32).cast(),
        (&mut out as *mut CUdeviceptr).cast(),
        (&mut sm as *mut CUdeviceptr).cast(),
    ];
    unsafe {
        check_cu(
            (ctx.api.cuLaunchKernel)(
                fns.pf_qsa_select_top512_fast.func,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                ctx.compute_stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "pf_qsa_select_top512_fast(device_meta)",
        )
        .unwrap();
    }
    ctx.sync_compute().unwrap();
    let mut got = vec![0i32; 512];
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_sel.ptr, 512 * 4),
            "DtoH(sel)",
        )
        .unwrap();
    }

    let float_to_ord = |x: f32| -> u32 {
        let u = x.to_bits();
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u ^ 0x8000_0000
        }
    };
    let mut ranked: Vec<(u32, usize)> = (0..n_blocks)
        .map(|i| (float_to_ord(scores[i]), i))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut expected: Vec<i32> = ranked[..512].iter().map(|&(_, i)| i as i32).collect();
    expected.sort_unstable();
    assert_eq!(
        got, expected,
        "q4_pf_qsa_select_top512_fast (64K device-meta mode) must be 0-ULP bit-exact"
    );
}

#[test]
fn q4_gdn_decode_step_sm121_0ulp_parity_742() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    let qkv: Vec<f32> = (0..8192)
        .map(|i| ((i as f32 * 0.013).sin()) * 0.5)
        .collect();
    let z: Vec<f32> = (0..4096)
        .map(|i| ((i as f32 * 0.019).cos()) * 0.7)
        .collect();
    let a: Vec<f32> = (0..32).map(|i| -0.4 + (i as f32) * 0.02).collect();
    let b: Vec<f32> = (0..32).map(|i| 0.3 - (i as f32) * 0.015).collect();
    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let conv_w: Vec<u16> = (0..8192 * 4)
        .map(|i| f32_to_bf16(((i as f32 * 0.011).sin()) * 0.25))
        .collect();
    let a_log: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16(-1.5 + (i as f32) * 0.03))
        .collect();
    let dt_bias: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16(0.1 + (i as f32) * 0.01))
        .collect();
    let norm_w: Vec<u16> = (0..128)
        .map(|i| f32_to_bf16(0.8 + (i as f32) * 0.004))
        .collect();
    let conv_init: Vec<f32> = (0..4 * 8192)
        .map(|i| ((i as f32 * 0.007).cos()) * 0.3)
        .collect();
    let ssm_init: Vec<f32> = (0..32 * 128 * 128)
        .map(|i| ((i as f32 * 0.0031).sin()) * 0.1)
        .collect();
    let meta = [0i32, 37i32];

    let as_bytes_f32 =
        |v: &[f32]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    let as_bytes_u16 =
        |v: &[u16]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2) };
    let as_bytes_i32 =
        |v: &[i32]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };

    let d_qkv = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&qkv)).unwrap();
    let d_z = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&z)).unwrap();
    let d_a = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&a)).unwrap();
    let d_b = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&b)).unwrap();
    let d_cw = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&conv_w)).unwrap();
    let d_al = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&a_log)).unwrap();
    let d_db = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&dt_bias)).unwrap();
    let d_nw = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&norm_w)).unwrap();
    let d_meta = DeviceBuf::from_host_bytes(&ctx, as_bytes_i32(&meta)).unwrap();

    let d_cs_ref = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&conv_init)).unwrap();
    let d_ss_ref = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&ssm_init)).unwrap();
    let d_out_ref = DeviceBuf::alloc_zeroed(&ctx, 4096 * 4).unwrap();
    let d_xq_ref = DeviceBuf::alloc_zeroed(&ctx, 1024 * 4).unwrap();
    let d_xsc_ref = DeviceBuf::alloc_zeroed(&ctx, 32 * 4).unwrap();

    let d_cs_121 = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&conv_init)).unwrap();
    let d_ss_121 = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&ssm_init)).unwrap();
    let d_out_121 = DeviceBuf::alloc_zeroed(&ctx, 4096 * 4).unwrap();
    let d_xq_121 = DeviceBuf::alloc_zeroed(&ctx, 1024 * 4).unwrap();
    let d_xsc_121 = DeviceBuf::alloc_zeroed(&ctx, 32 * 4).unwrap();

    let launch_one = |kern: CUfunction,
                      block_x: u32,
                      cs: CUdeviceptr,
                      ss: CUdeviceptr,
                      out: CUdeviceptr,
                      xq: CUdeviceptr,
                      xsc: CUdeviceptr| {
        let mut p_qkv = d_qkv.ptr;
        let mut p_z = d_z.ptr;
        let mut p_a = d_a.ptr;
        let mut p_b = d_b.ptr;
        let mut p_cw = d_cw.ptr;
        let mut p_al = d_al.ptr;
        let mut p_db = d_db.ptr;
        let mut p_nw = d_nw.ptr;
        let mut p_cs = cs;
        let mut p_ss = ss;
        let mut p_out = out;
        let mut p_sm = d_meta.ptr;
        let mut p_xq = xq;
        let mut p_xsc = xsc;
        let mut args: [*mut c_void; 14] = [
            (&mut p_qkv as *mut CUdeviceptr).cast(),
            (&mut p_z as *mut CUdeviceptr).cast(),
            (&mut p_a as *mut CUdeviceptr).cast(),
            (&mut p_b as *mut CUdeviceptr).cast(),
            (&mut p_cw as *mut CUdeviceptr).cast(),
            (&mut p_al as *mut CUdeviceptr).cast(),
            (&mut p_db as *mut CUdeviceptr).cast(),
            (&mut p_nw as *mut CUdeviceptr).cast(),
            (&mut p_cs as *mut CUdeviceptr).cast(),
            (&mut p_ss as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut p_sm as *mut CUdeviceptr).cast(),
            (&mut p_xq as *mut CUdeviceptr).cast(),
            (&mut p_xsc as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    kern,
                    32,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "gdn_decode_step_parity",
            )
            .unwrap();
        }
    };

    launch_one(
        fns.gdn_decode_step.func,
        1024,
        d_cs_ref.ptr,
        d_ss_ref.ptr,
        d_out_ref.ptr,
        d_xq_ref.ptr,
        d_xsc_ref.ptr,
    );
    launch_one(
        fns.gdn_decode_step_sm121.func,
        64,
        d_cs_121.ptr,
        d_ss_121.ptr,
        d_out_121.ptr,
        d_xq_121.ptr,
        d_xsc_121.ptr,
    );
    ctx.sync_compute().unwrap();

    let read_u32 = |buf: &DeviceBuf, n: usize| -> Vec<u32> {
        let mut v = vec![0u32; n];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(v.as_mut_ptr().cast(), buf.ptr, n * 4),
                "DtoH",
            )
            .unwrap();
        }
        v
    };
    assert_eq!(
        read_u32(&d_out_ref, 4096),
        read_u32(&d_out_121, 4096),
        "out_4096 0-ULP"
    );
    assert_eq!(
        read_u32(&d_xq_ref, 1024),
        read_u32(&d_xq_121, 1024),
        "out_xq 0-ULP"
    );
    assert_eq!(
        read_u32(&d_xsc_ref, 32),
        read_u32(&d_xsc_121, 32),
        "out_xsc 0-ULP"
    );
    assert_eq!(
        read_u32(&d_cs_ref, 4 * 8192),
        read_u32(&d_cs_121, 4 * 8192),
        "conv_state 0-ULP"
    );
    assert_eq!(
        read_u32(&d_ss_ref, 32 * 128 * 128),
        read_u32(&d_ss_121, 32 * 128 * 128),
        "ssm_state 0-ULP"
    );
}

#[test]
fn q4_ms_gdn_verify_8col_m32_0ulp_parity_742() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    const M_TOT: usize = 32;
    let qkv_norm: Vec<f32> = (0..M_TOT * 8192)
        .map(|i| ((i as f32 * 0.017).sin()) * 0.2)
        .collect();
    let a_raw: Vec<f32> = (0..M_TOT * 32)
        .map(|i| -0.3 + ((i % 19) as f32) * 0.03)
        .collect();
    let b_raw: Vec<f32> = (0..M_TOT * 32)
        .map(|i| 0.2 - ((i % 13) as f32) * 0.025)
        .collect();
    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let a_log: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16(-1.4 + (i as f32) * 0.02))
        .collect();
    let dt_bias: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16(0.05 + (i as f32) * 0.01))
        .collect();
    let ssm_init: Vec<f32> = (0..32 * 128 * 128)
        .map(|i| ((i as f32 * 0.0029).cos()) * 0.08)
        .collect();

    let as_bytes_f32 =
        |v: &[f32]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    let as_bytes_u16 =
        |v: &[u16]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2) };
    let d_qkv = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&qkv_norm)).unwrap();
    let d_a = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&a_raw)).unwrap();
    let d_b = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&b_raw)).unwrap();
    let d_al = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&a_log)).unwrap();
    let d_db = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&dt_bias)).unwrap();
    let d_ss = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&ssm_init)).unwrap();
    let ss_ptrs = [d_ss.ptr];
    let d_ss_ptrs = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(ss_ptrs.as_ptr().cast::<u8>(), 8)
    })
    .unwrap();
    let d_out_m32 = DeviceBuf::alloc_zeroed(&ctx, M_TOT * 4096 * 4).unwrap();
    let d_out_m8 = DeviceBuf::alloc_zeroed(&ctx, 8 * 4096 * 4).unwrap();

    // Launch extended 32-row path (`M = 32`) vs legacy fast path (`M = 8`) on the first 8 rows (`0-ULP`!)
    let run_ms = |m: i32, out_ptr: CUdeviceptr| {
        let mut qn = d_qkv.ptr;
        let mut ar = d_a.ptr;
        let mut br = d_b.ptr;
        let mut al = d_al.ptr;
        let mut db = d_db.ptr;
        let mut sp = d_ss_ptrs.ptr;
        let mut ro = out_ptr;
        let mut mm = m;
        let mut args: [*mut c_void; 8] = [
            (&mut qn as *mut CUdeviceptr).cast(),
            (&mut ar as *mut CUdeviceptr).cast(),
            (&mut br as *mut CUdeviceptr).cast(),
            (&mut al as *mut CUdeviceptr).cast(),
            (&mut db as *mut CUdeviceptr).cast(),
            (&mut sp as *mut CUdeviceptr).cast(),
            (&mut ro as *mut CUdeviceptr).cast(),
            (&mut mm as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.ms_gdn_verify_8col.func,
                    64,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "ms_gdn_verify_8col",
            )
            .unwrap();
        }
    };
    run_ms(M_TOT as i32, d_out_m32.ptr);
    run_ms(8, d_out_m8.ptr);
    ctx.sync_compute().unwrap();

    let mut out32 = vec![0u32; M_TOT * 4096];
    let mut out8 = vec![0u32; 8 * 4096];
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(out32.as_mut_ptr().cast(), d_out_m32.ptr, M_TOT * 4096 * 4),
            "DtoH(out32)",
        )
        .unwrap();
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(out8.as_mut_ptr().cast(), d_out_m8.ptr, 8 * 4096 * 4),
            "DtoH(out8)",
        )
        .unwrap();
    }
    assert_eq!(
        &out32[..8 * 4096],
        &out8[..],
        "M=32 warp-ballot path must be 0-ULP identical to M=8 fast path on rows 0..8"
    );
    assert!(
        out32[8 * 4096..]
            .iter()
            .all(|&b| f32::from_bits(b).is_finite())
            && out32[31 * 4096..].iter().any(|&b| b != 0),
        "M=32 rows 8..31 must be finite and populated"
    );
}

#[test]
fn q4_pf_qsa_select_top512_fast_bitonic_2pass_0ulp_748() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    fn float_to_ord_u32(f: f32) -> u32 {
        let clean = if f == 0.0 { 0.0f32 } else { f };
        let u = clean.to_bits();
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u | 0x8000_0000
        }
    }

    fn cpu_top512(scores: &[f32]) -> Vec<i32> {
        let n = scores.len();
        if n <= 512 {
            return (0..n as i32).collect();
        }
        let mut pairs: Vec<(u32, i32)> = scores
            .iter()
            .enumerate()
            .map(|(i, &v)| (float_to_ord_u32(v), i as i32))
            .collect();
        pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut sel: Vec<i32> = pairs[..512].iter().map(|&(_, idx)| idx).collect();
        sel.sort_unstable();
        sel
    }

    // Cover every path in `q4_pf_qsa_select_top512_fast`:
    // 1. <=512 passthrough
    // 2. 513, 1024, 1026 (4K verify), 1536, 1537, 2048 (8K) — bitonic half-cleaner (random, monotonic, multi-way ties, neg/zero)
    // 3. 2049, 4096 (16K), 16384 (64K) — 2-pass zero-3rd-read (distinct, exact-tie <=512, >512 tie, >1280 fallback)
    // 4. Unaligned `scores` pointer (`mask_stride = n + 1`, odd float offset -> exercises `aligned4 == false` fix!)
    let cases: &[(usize, usize, u8)] = &[
        (512, 512, 0),
        (513, 516, 0),
        (1024, 1024, 1),   // monotonic ascending (max survivors)
        (1026, 1027, 2),   // unaligned + multi-way ties at boundary
        (1536, 1536, 3),   // negative & -0.0 / +0.0 ties
        (1537, 1539, 1),   // 2-iter bitonic + unaligned
        (2048, 2048, 2),   // max bitonic + ties
        (2049, 2051, 0),   // min 2-pass + unaligned (tests Pass-1 aligned4 fix!)
        (4096, 4096, 2),   // 16K 2-pass with <=512 exact ties at threshold
        (4096, 4097, 4), // 16K 2-pass with >512 exact ties (eq_cnt > 512 fallthrough) + unaligned!
        (4096, 4097, 5), // 16K fallback >1280 ties in winning 12-bit bin + unaligned!
        (16384, 16384, 0), // 64K 2-pass
    ];

    let max_stride = 16384usize + 4;
    let d_scores = DeviceBuf::alloc_zeroed(&ctx, max_stride * 4 * 2).unwrap();
    let d_sel = DeviceBuf::alloc_zeroed(&ctx, 512 * 4 * 2).unwrap();
    let d_meta = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).unwrap();

    for &(n_blocks, stride, pattern) in cases {
        let mut h_scores = vec![0.0f32; stride * 2];
        for b in 0..2 {
            let row = &mut h_scores[b * stride..b * stride + n_blocks];
            for (i, slot) in row.iter_mut().enumerate() {
                let h = ((i as u32).wrapping_mul(0x9E37_79B9) ^ ((b as u32) * 0x517C_C1B7))
                    .rotate_left(7);
                *slot = match pattern {
                    0 => ((h & 0xFFFF) as f32) * 0.001 - 12.0 + (i as f32) * 1e-5,
                    1 => (i as f32) * 0.01 - 5.0,
                    2 => {
                        if i % 7 == 0 {
                            3.5f32
                        } else if i % 11 == 0 {
                            10.0f32
                        } else {
                            ((h & 0xFF) as f32) * 0.02
                        }
                    }
                    3 => {
                        if i % 3 == 0 {
                            -0.0f32
                        } else if i % 5 == 0 {
                            0.0f32
                        } else {
                            -((h & 0x3FF) as f32) * 0.01
                        }
                    }
                    4 => {
                        if i < 200 {
                            50.0f32
                        } else if i < 900 {
                            10.0f32 // 700-way exact tie straddling 512!
                        } else {
                            ((h & 0xFF) as f32) * 0.01
                        }
                    }
                    _ => {
                        if i < 100 {
                            50.0f32
                        } else if i < 2000 {
                            10.0f32 + ((i & 3) as f32) * 1e-4 // 1900 in same 12-bit bin -> >1280 fallback!
                        } else {
                            -1.0f32
                        }
                    }
                };
            }
        }

        let pos = (n_blocks * 4 - 1) as i32;
        let h_meta = [0i32, pos, 0i32, pos];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(
                    d_scores.ptr,
                    h_scores.as_ptr().cast(),
                    h_scores.len() * 4,
                ),
                "HtoD(scores_748)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_meta.ptr, h_meta.as_ptr().cast(), h_meta.len() * 4),
                "HtoD(meta_748)",
            )
            .unwrap();
            let mut p_sc = d_scores.ptr;
            let mut sp_i32 = 0i32;
            let mut ms_i32 = stride as i32;
            let mut p_sel = d_sel.ptr;
            let mut p_meta = d_meta.ptr;
            let mut args: [*mut c_void; 5] = [
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut sp_i32 as *mut i32).cast(),
                (&mut ms_i32 as *mut i32).cast(),
                (&mut p_sel as *mut CUdeviceptr).cast(),
                (&mut p_meta as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.pf_qsa_select_top512_fast.func,
                    1,
                    2,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "launch(pf_qsa_select_top512_fast_748)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuStreamSynchronize)(std::ptr::null_mut()),
                "sync(748)",
            )
            .unwrap();
        }

        let mut got = vec![0i32; 512 * 2];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_sel.ptr, got.len() * 4),
                "DtoH(sel_748)",
            )
            .unwrap();
        }
        let k = n_blocks.min(512);
        for b in 0..2 {
            let expected = cpu_top512(&h_scores[b * stride..b * stride + n_blocks]);
            assert_eq!(
                &got[b * 512..b * 512 + k],
                &expected[..k],
                "q4_pf_qsa_select_top512_fast 0-ULP mismatch (n_blocks={n_blocks}, stride={stride}, pattern={pattern}, row={b})"
            );
        }
    }
}

#[test]
fn red_green_1209_select_qsa_cluster_width_ir() {
    use crate::generated_low_ir::select_qsa_cluster_width_1209_ir as sel;
    // Domain invariant & exact 1-wave boundaries (PRO 5000-like caps: 25, 55, 110).
    for nq in 0u64..=160 {
        for mb in [0u64, 512, 8192, 16383, 16384, 32768, 110000] {
            for cap in [false, true] {
                let w = sel(nq, mb, 25, 55, 110, cap);
                assert!(matches!(w, 1 | 2 | 4 | 8), "invalid width {w}");
                if cap || mb < 16384 || nq == 0 {
                    assert_eq!(w, 1);
                } else {
                    match w {
                        8 => assert!(nq <= 25),
                        4 => assert!(nq <= 55 && nq > 25),
                        2 => assert!(nq <= 110 && nq > 55),
                        1 => assert!(nq > 110),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
    assert_eq!(sel(16, 110_000, 25, 55, 110, false), 8);
    assert_eq!(sel(25, 110_000, 25, 55, 110, false), 8);
    assert_eq!(sel(26, 110_000, 25, 55, 110, false), 4);
    assert_eq!(sel(55, 110_000, 25, 55, 110, false), 4);
    assert_eq!(sel(56, 110_000, 25, 55, 110, false), 2);
    assert_eq!(sel(110, 110_000, 25, 55, 110, false), 2);
    assert_eq!(sel(111, 110_000, 25, 55, 110, false), 1);
    assert_eq!(sel(16, 8192, 25, 55, 110, false), 1);
    assert_eq!(sel(16, 16383, 25, 55, 110, false), 1);
    assert_eq!(sel(16, 16384, 25, 55, 110, false), 8);
    assert_eq!(sel(16, 110_000, 25, 55, 110, true), 1);
}

#[test]
#[ignore]
fn probe_qsa_cluster_top512_1209() {
    use crate::cuda_ffi::{launch_pdl_3d, launch_pdl_cluster_3d};
    use crate::generated_low_ir::select_qsa_cluster_width_1209_ir as sel_w;
    let ctx = CudaContextHandle::init(0).expect("CUDA init");
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");
    assert!(
        ctx.cluster_launch_supported,
        "Blackwell must support clusters"
    );
    let f8 = fns
        .pf_qsa_select_top512_cluster_8
        .expect("cluster_8 kernel loaded");
    let f4 = fns
        .pf_qsa_select_top512_cluster_4
        .expect("cluster_4 kernel loaded");
    let f2 = fns
        .pf_qsa_select_top512_cluster_2
        .expect("cluster_2 kernel loaded");
    let (cap8, cap4, cap2) = fns.qsa_cluster_caps;
    println!(
        "[1209-CAPS] dev={} cluster_supported={} caps=({}, {}, {})",
        ctx.device_name, ctx.cluster_launch_supported, cap8, cap4, cap2
    );

    let fill_pattern = |row: &mut [f32], pattern: usize, b: usize| {
        let n = row.len();
        for (i, slot) in row.iter_mut().enumerate() {
            let h =
                ((i as u32).wrapping_mul(0x9E37_79B9) ^ ((b as u32) * 0x517C_C1B7)).rotate_left(7);
            *slot = match pattern {
                0 => ((h & 0xFFFF) as f32) * 0.001 - 12.0 + (i as f32) * 1e-5,
                1 => (i as f32) * 0.01 - 5.0,
                2 => {
                    if i % 7 == 0 {
                        3.5
                    } else if i % 3 == 0 {
                        2.0
                    } else {
                        ((h & 0xFF) as f32) * 0.005
                    }
                }
                3 => {
                    if i % 5 == 0 {
                        -0.0
                    } else if i % 5 == 1 {
                        0.0
                    } else {
                        -((h & 0x3FF) as f32) * 0.01
                    }
                }
                4 => {
                    if i < 200 {
                        10.0
                    } else if i < 200 + 900 {
                        5.0
                    } else {
                        1.0
                    }
                }
                _ => {
                    if i % 2 == 0 {
                        5.0001
                    } else {
                        5.0 + ((i % 300) as f32) * 1e-7
                    }
                }
            };
            let _ = n;
        }
    };

    let max_stride = 131072usize + 4;
    let d_scores = DeviceBuf::alloc_zeroed(&ctx, max_stride * 4 * 2).unwrap();
    let d_ref = DeviceBuf::alloc_zeroed(&ctx, 512 * 4 * 2).unwrap();
    let d_got = DeviceBuf::alloc_zeroed(&ctx, 512 * 4 * 2).unwrap();
    let d_meta = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).unwrap();

    let cases: &[(usize, usize, usize)] = &[
        (512, 512, 0),
        (513, 515, 2),
        (1024, 1024, 1),
        (1537, 1539, 3),
        (2048, 2048, 2),
        (2049, 2051, 0),
        (4096, 4097, 4),
        (4096, 4097, 5),
        (32768, 32768, 0),
        (32768, 32769, 2),
        (110000, 110001, 0),
        (110000, 110000, 4),
        (131072, 131072, 0),
    ];
    for &(n_blocks, stride, pattern) in cases {
        let mut h_scores = vec![0.0f32; stride * 2];
        for b in 0..2 {
            fill_pattern(&mut h_scores[b * stride..b * stride + n_blocks], pattern, b);
        }
        let pos = (n_blocks * 4 - 1) as i32;
        let h_meta = [0i32, pos, 0i32, pos];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(
                    d_scores.ptr,
                    h_scores.as_ptr().cast(),
                    h_scores.len() * 4,
                ),
                "HtoD(scores)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_meta.ptr, h_meta.as_ptr().cast(), 16),
                "HtoD(meta)",
            )
            .unwrap();
        }
        let mut sp_zero = 0i32;
        let mut ms_i32 = stride as i32;
        let mut p_sc = d_scores.ptr;
        let mut p_ref = d_ref.ptr;
        let mut p_meta = d_meta.ptr;
        let mut a_ref: [*mut c_void; 5] = [
            (&mut p_sc as *mut CUdeviceptr).cast(),
            (&mut sp_zero as *mut i32).cast(),
            (&mut ms_i32 as *mut i32).cast(),
            (&mut p_ref as *mut CUdeviceptr).cast(),
            (&mut p_meta as *mut CUdeviceptr).cast(),
        ];
        launch_pdl_3d(
            &ctx,
            ctx.compute_stream,
            fns.pf_qsa_select_top512_fast.func,
            (1, 2, 1),
            256,
            0,
            &mut a_ref,
        )
        .unwrap();
        let mut h_ref = vec![0i32; 512 * 2];
        unsafe {
            check_cu((ctx.api.cuStreamSynchronize)(ctx.compute_stream), "sync").unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_ref.as_mut_ptr().cast(), d_ref.ptr, h_ref.len() * 4),
                "DtoH(ref)",
            )
            .unwrap();
        }
        let k = n_blocks.min(512);
        for (cl_n, f) in [(2u32, f2), (4u32, f4), (8u32, f8)] {
            check_cu(
                unsafe { (ctx.api.cuMemsetD8_v2)(d_got.ptr, 0xFF, 512 * 4 * 2) },
                "memset",
            )
            .unwrap();
            let mut p_got = d_got.ptr;
            let mut a_cl: [*mut c_void; 5] = [
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut sp_zero as *mut i32).cast(),
                (&mut ms_i32 as *mut i32).cast(),
                (&mut p_got as *mut CUdeviceptr).cast(),
                (&mut p_meta as *mut CUdeviceptr).cast(),
            ];
            launch_pdl_cluster_3d(
                &ctx,
                ctx.compute_stream,
                f.func,
                (cl_n, 2, 1),
                cl_n,
                256,
                0,
                &mut a_cl,
            )
            .unwrap();
            let mut h_got = vec![0i32; 512 * 2];
            unsafe {
                check_cu((ctx.api.cuStreamSynchronize)(ctx.compute_stream), "sync").unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_got.as_mut_ptr().cast(),
                        d_got.ptr,
                        h_got.len() * 4,
                    ),
                    "DtoH(got)",
                )
                .unwrap();
            }
            for b in 0..2 {
                assert_eq!(
                    &h_got[b * 512..b * 512 + k],
                    &h_ref[b * 512..b * 512 + k],
                    "0-ULP mismatch CL_N={cl_n} n_blocks={n_blocks} stride={stride} pattern={pattern} row={b}"
                );
            }
        }
    }
    println!("[1209-PARITY] All 13x3=39 matrix cases 0-ULP PASS");

    // Mixed dense (200 blocks) + sparse (110,000 blocks) + CUDA Graph capture & replay test!
    let stride_mix = 110_000usize;
    let mut h_mix = vec![0.0f32; stride_mix * 2];
    fill_pattern(&mut h_mix[0..200], 0, 0);
    fill_pattern(&mut h_mix[stride_mix..stride_mix + 110_000], 2, 1);
    let h_meta_mix = [0i32, 200 * 4 - 1, 0i32, 110_000 * 4 - 1];
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyHtoD_v2)(d_scores.ptr, h_mix.as_ptr().cast(), h_mix.len() * 4),
            "HtoD(mix)",
        )
        .unwrap();
        check_cu(
            (ctx.api.cuMemcpyHtoD_v2)(d_meta.ptr, h_meta_mix.as_ptr().cast(), 16),
            "HtoD(meta_mix)",
        )
        .unwrap();
    }
    let mut sp_zero = 0i32;
    let mut ms_i32 = stride_mix as i32;
    let mut p_sc = d_scores.ptr;
    let mut p_ref = d_ref.ptr;
    let mut p_meta = d_meta.ptr;
    let mut a_ref: [*mut c_void; 5] = [
        (&mut p_sc as *mut CUdeviceptr).cast(),
        (&mut sp_zero as *mut i32).cast(),
        (&mut ms_i32 as *mut i32).cast(),
        (&mut p_ref as *mut CUdeviceptr).cast(),
        (&mut p_meta as *mut CUdeviceptr).cast(),
    ];
    launch_pdl_3d(
        &ctx,
        ctx.compute_stream,
        fns.pf_qsa_select_top512_fast.func,
        (1, 2, 1),
        256,
        0,
        &mut a_ref,
    )
    .unwrap();
    let mut h_ref_mix = vec![0i32; 512 * 2];
    unsafe {
        check_cu((ctx.api.cuStreamSynchronize)(ctx.compute_stream), "sync").unwrap();
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(h_ref_mix.as_mut_ptr().cast(), d_ref.ptr, 512 * 8),
            "DtoH(ref_mix)",
        )
        .unwrap();
    }
    for (cl_n, f) in [(2u32, f2), (4u32, f4), (8u32, f8)] {
        let mut graph: crate::cuda_ffi::CUgraph = std::ptr::null_mut();
        let mut gexec: crate::cuda_ffi::CUgraphExec = std::ptr::null_mut();
        check_cu(
            unsafe { (ctx.api.cuStreamBeginCapture_v2)(ctx.compute_stream, 0) },
            "begin_cap",
        )
        .unwrap();
        let mut p_got = d_got.ptr;
        let mut a_cl: [*mut c_void; 5] = [
            (&mut p_sc as *mut CUdeviceptr).cast(),
            (&mut sp_zero as *mut i32).cast(),
            (&mut ms_i32 as *mut i32).cast(),
            (&mut p_got as *mut CUdeviceptr).cast(),
            (&mut p_meta as *mut CUdeviceptr).cast(),
        ];
        launch_pdl_cluster_3d(
            &ctx,
            ctx.compute_stream,
            f.func,
            (cl_n, 2, 1),
            cl_n,
            256,
            0,
            &mut a_cl,
        )
        .unwrap();
        check_cu(
            unsafe { (ctx.api.cuStreamEndCapture)(ctx.compute_stream, &mut graph) },
            "end_cap",
        )
        .unwrap();
        check_cu(
            unsafe { (ctx.api.cuGraphInstantiateWithFlags)(&mut gexec, graph, 0) },
            "inst",
        )
        .unwrap();
        check_cu(
            unsafe { (ctx.api.cuMemsetD8_v2)(d_got.ptr, 0xFF, 512 * 8) },
            "memset",
        )
        .unwrap();
        check_cu(
            unsafe { (ctx.api.cuGraphLaunch)(gexec, ctx.compute_stream) },
            "graph_launch",
        )
        .unwrap();
        let mut h_got_mix = vec![0i32; 512 * 2];
        unsafe {
            check_cu((ctx.api.cuStreamSynchronize)(ctx.compute_stream), "sync").unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_got_mix.as_mut_ptr().cast(), d_got.ptr, 512 * 8),
                "DtoH(got_mix)",
            )
            .unwrap();
            let _ = (ctx.api.cuGraphExecDestroy)(gexec);
            let _ = (ctx.api.cuGraphDestroy)(graph);
        }
        assert_eq!(
            &h_got_mix[..200],
            &h_ref_mix[..200],
            "mixed dense CL_N={cl_n}"
        );
        assert_eq!(
            &h_got_mix[512..1024],
            &h_ref_mix[512..1024],
            "mixed sparse CL_N={cl_n}"
        );
    }
    println!("[1209-GRAPH] Mixed dense/sparse CUDA Graph capture+replay 0-ULP PASS (CL_N=2,4,8)");

    if std::env::var_os("QSA_1209_SKIP_ABBA").is_some() {
        return;
    }

    // Interleaved ABBA kernel benchmarks across realistic DFlash 2 verify shapes!
    let elapsed_fn = ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime");
    let mut ev0: crate::cuda_ffi::CUevent = std::ptr::null_mut();
    let mut ev1: crate::cuda_ffi::CUevent = std::ptr::null_mut();
    unsafe {
        check_cu((ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
        check_cu((ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
    }
    let shapes: &[(usize, usize)] = &[
        (1, 30_000),
        (4, 30_000),
        (16, 8_192),
        (16, 16_384),
        (16, 110_000),
        (24, 110_000),
        (32, 110_000),
        (40, 32_768),
        (64, 4_096),
        (64, 8_192),
        (64, 16_384),
    ];
    for &(nq, nb) in shapes {
        let d_sb = DeviceBuf::alloc_zeroed(&ctx, nq * nb * 4).unwrap();
        let d_ob = DeviceBuf::alloc_zeroed(&ctx, nq * 512 * 4).unwrap();
        let d_mb = DeviceBuf::alloc_zeroed(&ctx, nq * 8).unwrap();
        let mut h_sb = vec![0.0f32; nb];
        fill_pattern(&mut h_sb, 0, 0);
        for q in 0..nq {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(
                        d_sb.ptr + (q * nb * 4) as u64,
                        h_sb.as_ptr().cast(),
                        nb * 4,
                    ),
                    "HtoD(sb)",
                )
                .unwrap();
            }
        }
        let h_mb: Vec<i32> = (0..nq).flat_map(|_| [0i32, (nb * 4 - 1) as i32]).collect();
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_mb.ptr, h_mb.as_ptr().cast(), h_mb.len() * 4),
                "HtoD(mb)",
            )
            .unwrap();
        }
        let auto_w = sel_w(
            nq as u64,
            nb as u64,
            cap8 as u64,
            cap4 as u64,
            cap2 as u64,
            false,
        ) as u32;
        let run_one = |cl_n: u32, iters: usize| -> f32 {
            let mut sp0 = 0i32;
            let mut ms = nb as i32;
            let mut p_sb = d_sb.ptr;
            let mut p_ob = d_ob.ptr;
            let mut p_mb = d_mb.ptr;
            let mut args: [*mut c_void; 5] = [
                (&mut p_sb as *mut CUdeviceptr).cast(),
                (&mut sp0 as *mut i32).cast(),
                (&mut ms as *mut i32).cast(),
                (&mut p_ob as *mut CUdeviceptr).cast(),
                (&mut p_mb as *mut CUdeviceptr).cast(),
            ];
            let f = match cl_n {
                8 => f8,
                4 => f4,
                2 => f2,
                _ => fns.pf_qsa_select_top512_fast,
            };
            unsafe {
                check_cu((ctx.api.cuEventRecord)(ev0, ctx.compute_stream), "ev0").unwrap();
                for _ in 0..iters {
                    if cl_n >= 2 {
                        launch_pdl_cluster_3d(
                            &ctx,
                            ctx.compute_stream,
                            f.func,
                            (cl_n, nq as u32, 1),
                            cl_n,
                            256,
                            0,
                            &mut args,
                        )
                        .unwrap();
                    } else {
                        launch_pdl_3d(
                            &ctx,
                            ctx.compute_stream,
                            f.func,
                            (1, nq as u32, 1),
                            256,
                            0,
                            &mut args,
                        )
                        .unwrap();
                    }
                }
                check_cu((ctx.api.cuEventRecord)(ev1, ctx.compute_stream), "ev1").unwrap();
                check_cu((ctx.api.cuEventSynchronize)(ev1), "sync_ev1").unwrap();
                let mut ms_out = 0.0f32;
                check_cu(elapsed_fn(&mut ms_out, ev0, ev1), "elapsed").unwrap();
                ms_out * 1000.0 / (iters as f32)
            }
        };
        for cl in [1u32, 2, 4, 8] {
            let _ = run_one(cl, 4);
        }
        let mut us_1 = Vec::new();
        let mut us_a = Vec::new();
        let mut us_8 = Vec::new();
        for r in 0..10 {
            if r % 2 == 0 {
                us_1.push(run_one(1, 20));
                us_a.push(run_one(auto_w, 20));
                us_8.push(run_one(8, 20));
            } else {
                us_8.push(run_one(8, 20));
                us_a.push(run_one(auto_w, 20));
                us_1.push(run_one(1, 20));
            }
        }
        let med = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let m1 = med(&mut us_1);
        let ma = med(&mut us_a);
        let m8 = med(&mut us_8);
        let wins = us_1.iter().zip(us_a.iter()).filter(|(a, b)| b < a).count();
        println!(
            "[1209-ABBA] nq={nq:2} nb={nb:6} auto_cl={auto_w} | cl1={m1:7.2}us auto={ma:7.2}us ({:+.1}%, {wins}/10) | cl8={m8:7.2}us ({:.2}x)",
            (ma - m1) / m1 * 100.0,
            m1 / ma
        );
    }
    unsafe {
        let _ = (ctx.api.cuEventDestroy_v2)(ev0);
        let _ = (ctx.api.cuEventDestroy_v2)(ev1);
    }
}

#[test]
fn q4_pf_qsa_score_blocks_tc_bm32_0ulp_748() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    fn f32_to_f16_bits(v: f32) -> u16 {
        crate::qwen4_gpu::dense_quant::f32_to_f16_bits(v)
    }
    fn f16_bits_to_f32(h: u16) -> f32 {
        crate::qwen4_gpu::dense_quant::f16_bits_to_f32(h)
    }

    // Exercise partial `B` (37 -> 2 BM=32 CTAs with tail of 5), persistent multi-tile K loop (`gx = 4`
    // across `max_n_blocks = 605` -> 19 tiles of 32 with partial last tile of 29!), and causal `nb_q` boundary.
    let b = 37usize;
    let start_pos = 2384i32; // nb_q ranges from 596..605 (>512)
    let max_n_blocks = ((start_pos as usize + b) >> 2).max(1);
    let mstride = max_n_blocks.next_multiple_of(32);

    let mut h_q_f16 = vec![0u16; b * 4 * 128];
    for (i, slot) in h_q_f16.iter_mut().enumerate() {
        let v = (((i as u32).wrapping_mul(0x9E37_79B9) >> 24) as i32 - 128) as f32 * 0.015;
        *slot = f32_to_f16_bits(v);
    }
    let mut h_k_f16 = vec![0u16; max_n_blocks * 128];
    for (i, slot) in h_k_f16.iter_mut().enumerate() {
        let v = (((i as u32).wrapping_mul(0x7F4A_7C15) >> 24) as i32 - 128) as f32 * 0.015;
        *slot = f32_to_f16_bits(v);
    }

    let d_q = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_q_f16.as_ptr().cast::<u8>(), h_q_f16.len() * 2)
    })
    .unwrap();
    let d_k = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(h_k_f16.as_ptr().cast::<u8>(), h_k_f16.len() * 2)
    })
    .unwrap();
    let d_out_gx1 = DeviceBuf::alloc_zeroed(&ctx, b * mstride * 4).unwrap();
    let d_out_gx4 = DeviceBuf::alloc_zeroed(&ctx, b * mstride * 4).unwrap();

    for &(gx, d_out) in &[(1u32, d_out_gx1.ptr), (4u32, d_out_gx4.ptr)] {
        let mut pq = d_q.ptr;
        let mut pk = d_k.ptr;
        let mut sp = start_pos;
        let mut bi = b as i32;
        let mut ms = mstride as i32;
        let mut po = d_out;
        let mut args: [*mut c_void; 6] = [
            (&mut pq as *mut CUdeviceptr).cast(),
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut bi as *mut i32).cast(),
            (&mut ms as *mut i32).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.pf_qsa_score_blocks_tc.func,
                    gx,
                    b.div_ceil(32) as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "launch(pf_qsa_score_blocks_tc_748)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuStreamSynchronize)(std::ptr::null_mut()),
                "sync(score_748)",
            )
            .unwrap();
        }
    }

    let mut out_gx1 = vec![0.0f32; b * mstride];
    let mut out_gx4 = vec![0.0f32; b * mstride];
    unsafe {
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(
                out_gx1.as_mut_ptr().cast(),
                d_out_gx1.ptr,
                out_gx1.len() * 4,
            ),
            "DtoH(gx1)",
        )
        .unwrap();
        check_cu(
            (ctx.api.cuMemcpyDtoH_v2)(
                out_gx4.as_mut_ptr().cast(),
                d_out_gx4.ptr,
                out_gx4.len() * 4,
            ),
            "DtoH(gx4)",
        )
        .unwrap();
    }
    // 1. Persistent `gx=1` vs `gx=4` must be 100% 0-ULP bit-exact!
    for i in 0..out_gx1.len() {
        assert_eq!(
            out_gx1[i].to_bits(),
            out_gx4[i].to_bits(),
            "q4_pf_qsa_score_blocks_tc persistent gx=1 vs gx=4 0-ULP mismatch at {i}"
        );
    }
    // 2. Match CPU FP16-dequant reference within FP16 MMA accumulation tolerance (<1e-4) + exact 0 outside nb_q!
    let mut max_err = 0.0f32;
    for qt in 0..b {
        let nb_q = ((start_pos as usize + qt + 1) >> 2).min(max_n_blocks);
        for blk in 0..mstride {
            let got = out_gx4[qt * mstride + blk];
            if blk >= nb_q {
                assert_eq!(
                    got.to_bits(),
                    0u32,
                    "causal tail leak at qt={qt}, blk={blk}"
                );
                continue;
            }
            let mut sum = 0.0f32;
            for ih in 0..4 {
                let mut dot = 0.0f32;
                for d in 0..128 {
                    let qv = f16_bits_to_f32(h_q_f16[(qt * 4 + ih) * 128 + d]);
                    let kv = f16_bits_to_f32(h_k_f16[blk * 128 + d]);
                    dot += qv * kv;
                }
                sum += dot.max(0.0);
            }
            let expected = sum * 0.088_388_346_f32;
            max_err = max_err.max((got - expected).abs());
        }
    }
    assert!(
        max_err < 1e-4,
        "q4_pf_qsa_score_blocks_tc BM=32 max_err={max_err} exceeds 1e-4"
    );
}

#[test]
fn ragged_prefill_plan_disjoint_and_conservation_755() {
    let segs = [
        (3usize, 17usize, 0usize),
        (0, 64, 5),
        (7, 129, 13),
        (2, 200, 64),
    ];
    let plan = build_ragged_prefill_plan(&segs).expect("valid ragged plan");
    assert_eq!(plan.total_tokens, 17 + 64 + 129 + 200);
    assert_eq!(plan.slot_ids, vec![3, 0, 7, 2]);
    assert_eq!(plan.slot_meta.len(), 4);
    assert_eq!(plan.slot_chunks.len(), 4);
    // Chunk counts: ceil(17/64)=1, ceil(64/64)=1, ceil(129/64)=3, ceil(200/64)=4 -> 9 total.
    assert_eq!(plan.chunk_meta.len(), 9);
    // Every chunk strictly within its owning slot, 1..=64 rows, pairwise disjoint, sums to total_tokens.
    let mut covered = vec![false; plan.total_tokens];
    let mut sum_c = 0usize;
    for (s, sc) in plan.slot_chunks.iter().enumerate() {
        let sm = plan.slot_meta[s];
        let mut slot_sum = 0usize;
        for ci in 0..sc.n_chunks as usize {
            let cm = plan.chunk_meta[sc.chunk0 as usize + ci];
            assert_eq!(cm.batch_idx, s as i32);
            assert!((1..=64).contains(&cm.tile_len));
            assert!(cm.global_row0 >= sm.row0);
            assert!(cm.global_row0 + cm.tile_len <= sm.row0 + sm.len);
            assert_eq!(cm.global_row0 - sm.row0, cm.local_t0);
            for (r, slot) in covered
                .iter_mut()
                .enumerate()
                .take((cm.global_row0 + cm.tile_len) as usize)
                .skip(cm.global_row0 as usize)
            {
                assert!(!*slot, "overlapping chunk row {r}");
                *slot = true;
            }
            slot_sum += cm.tile_len as usize;
        }
        assert_eq!(slot_sum, sm.len as usize);
        sum_c += slot_sum;
    }
    assert_eq!(sum_c, plan.total_tokens);
    assert!(covered.iter().all(|&c| c));

    // Same disjointness & sum conservation for 16-token conv tiles.
    let mut covered16 = vec![false; plan.total_tokens];
    for tm in &plan.tile16_meta {
        let sm = plan.slot_meta[tm.batch_idx as usize];
        assert!((1..=16).contains(&tm.tile_len));
        assert!(tm.global_row0 >= sm.row0);
        assert!(tm.global_row0 + tm.tile_len <= sm.row0 + sm.len);
        for (r, slot) in covered16
            .iter_mut()
            .enumerate()
            .take((tm.global_row0 + tm.tile_len) as usize)
            .skip(tm.global_row0 as usize)
        {
            assert!(!*slot, "overlapping tile16 row {r}");
            *slot = true;
        }
    }
    assert!(covered16.iter().all(|&c| c));

    // Fail-closed validation: empty, duplicate slot, zero-len slice, >32 slots.
    assert!(build_ragged_prefill_plan(&[]).is_err());
    assert!(build_ragged_prefill_plan(&[(1, 0, 0)]).is_err());
    assert!(build_ragged_prefill_plan(&[(2, 16, 0), (2, 32, 0)]).is_err());
    let too_many: Vec<(usize, usize, usize)> = (0..33).map(|i| (i, 16, 0)).collect();
    assert!(build_ragged_prefill_plan(&too_many).is_err());
}

#[test]
fn q4_ms_gdn_wy_ragged_0ulp_755() {
    let Ok(ctx) = CudaContextHandle::init(0) else {
        return;
    };
    let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

    let segs = [
        (0usize, 17usize, 0usize),
        (1, 64, 5),
        (2, 129, 13),
        (3, 200, 64),
    ];
    let plan = build_ragged_prefill_plan(&segs).unwrap();
    let b_tot = plan.total_tokens;
    let c = segs.len();
    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let as_bytes_f32 =
        |v: &[f32]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    let as_bytes_u16 =
        |v: &[u16]| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2) };

    let qkv_f32: Vec<f32> = (0..b_tot * 8192)
        .map(|i| {
            let h = (i as u32).wrapping_mul(0x9E37_79B9).rotate_left(11);
            (((h & 0xFF) as i32 - 128) as f32) * 0.004
        })
        .collect();
    let qkv_bf16: Vec<u16> = qkv_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let a_raw: Vec<f32> = (0..b_tot * 32)
        .map(|i| -0.35 + ((i % 23) as f32) * 0.025)
        .collect();
    let b_raw: Vec<f32> = (0..b_tot * 32)
        .map(|i| 0.25 - ((i % 19) as f32) * 0.02)
        .collect();
    let conv_w: Vec<u16> = (0..8192 * 4)
        .map(|i| f32_to_bf16((((i as f32) * 0.017).sin()) * 0.2))
        .collect();
    let a_log: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16(-1.5 + (i as f32) * 0.03))
        .collect();
    let dt_bias: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16(0.08 + (i as f32) * 0.012))
        .collect();

    let d_qkv_f32 = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&qkv_f32)).unwrap();
    let d_qkv_bf16 = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&qkv_bf16)).unwrap();
    let d_a = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&a_raw)).unwrap();
    let d_b = DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&b_raw)).unwrap();
    let d_cw = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&conv_w)).unwrap();
    let d_al = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&a_log)).unwrap();
    let d_db = DeviceBuf::from_host_bytes(&ctx, as_bytes_u16(&dt_bias)).unwrap();
    let d_qkv_norm = DeviceBuf::alloc_zeroed(&ctx, b_tot * 8192 * 4).unwrap();
    let d_wy_scratch = DeviceBuf::alloc_zeroed(&ctx, plan.chunk_meta.len() * 2_400_000).unwrap();

    let d_slot_meta = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(
            plan.slot_meta.as_ptr().cast::<u8>(),
            core::mem::size_of_val(plan.slot_meta.as_slice()),
        )
    })
    .unwrap();
    let d_slot_chunks = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(
            plan.slot_chunks.as_ptr().cast::<u8>(),
            core::mem::size_of_val(plan.slot_chunks.as_slice()),
        )
    })
    .unwrap();
    let d_chunk_meta = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(
            plan.chunk_meta.as_ptr().cast::<u8>(),
            core::mem::size_of_val(plan.chunk_meta.as_slice()),
        )
    })
    .unwrap();
    let d_tile16_meta = DeviceBuf::from_host_bytes(&ctx, unsafe {
        core::slice::from_raw_parts(
            plan.tile16_meta.as_ptr().cast::<u8>(),
            core::mem::size_of_val(plan.tile16_meta.as_slice()),
        )
    })
    .unwrap();

    let read_u32 = |ptr: CUdeviceptr, n: usize| -> Vec<u32> {
        let mut v = vec![0u32; n];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(v.as_mut_ptr().cast(), ptr, n * 4),
                "DtoH(755)",
            )
            .unwrap();
        }
        v
    };

    for &(use_fp8, bf16_io) in &[(false, false), (false, true), (true, false), (true, true)] {
        let qkv_src_ptr = if bf16_io {
            d_qkv_bf16.ptr
        } else {
            d_qkv_f32.ptr
        };
        let qkv_row_bytes = if bf16_io { 8192 * 2 } else { 8192 * 4 };
        let out_row_bytes = if bf16_io { 4096 * 2 } else { 4096 * 4 };
        let flag_bit = if bf16_io { 0x4000_0000i32 } else { 0i32 };

        // Allocate distinct per-slot initial conv/ssm states for BOTH ragged and sequential runs.
        let mut rag_cs = Vec::with_capacity(c);
        let mut rag_ss = Vec::with_capacity(c);
        let mut seq_cs = Vec::with_capacity(c);
        let mut seq_ss = Vec::with_capacity(c);
        for s in 0..c {
            let cs_init: Vec<f32> = (0..4 * 8192)
                .map(|i| (((i + s * 997) as f32) * 0.007).cos() * 0.15)
                .collect();
            let ss_init: Vec<f32> = (0..32 * 128 * 128)
                .map(|i| (((i + s * 431) as f32) * 0.0021).sin() * 0.05)
                .collect();
            rag_cs.push(DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&cs_init)).unwrap());
            rag_ss.push(DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&ss_init)).unwrap());
            seq_cs.push(DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&cs_init)).unwrap());
            seq_ss.push(DeviceBuf::from_host_bytes(&ctx, as_bytes_f32(&ss_init)).unwrap());
        }
        let rag_cs_ptrs: Vec<u64> = rag_cs.iter().map(|b| b.ptr).collect();
        let rag_ss_ptrs: Vec<u64> = rag_ss.iter().map(|b| b.ptr).collect();
        let d_cs_ptrs = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(rag_cs_ptrs.as_ptr().cast::<u8>(), c * 8)
        })
        .unwrap();
        let d_ss_ptrs = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(rag_ss_ptrs.as_ptr().cast::<u8>(), c * 8)
        })
        .unwrap();
        let d_out_rag = DeviceBuf::alloc_zeroed(&ctx, b_tot * 4096 * 4).unwrap();
        let d_out_seq = DeviceBuf::alloc_zeroed(&ctx, b_tot * 4096 * 4).unwrap();

        // 1. Run 4-launch Ragged WY across all C=4 slots at once!
        let n_chunks = plan.chunk_meta.len();
        let slot_u_bytes = (n_chunks * 32 * 4096 * 4) as u64;
        let slot_f8_bytes = if use_fp8 {
            (n_chunks * 32 * 2048 * 4) as u64
        } else {
            slot_u_bytes
        };
        let slot_m_bytes = if use_fp8 {
            (n_chunks * 32 * 1024 * 4) as u64
        } else {
            (n_chunks * 32 * 2048 * 4) as u64
        };
        let mut wy_u = d_wy_scratch.ptr;
        let mut wy_w = wy_u + slot_u_bytes;
        let mut wy_qd = wy_w + slot_f8_bytes;
        let mut wy_ket = wy_qd + slot_f8_bytes;
        let mut wy_m = wy_ket + slot_f8_bytes;
        let mut wy_gend = wy_m + slot_m_bytes;

        unsafe {
            let mut qi = qkv_src_ptr;
            let mut cw = d_cw.ptr;
            let mut cp = d_cs_ptrs.ptr;
            let mut qo = d_qkv_norm.ptr;
            let mut sm = d_slot_meta.ptr;
            let mut tm = d_tile16_meta.ptr;
            let mut fl = flag_bit;
            let mut a1: [*mut c_void; 7] = [
                (&mut qi as *mut CUdeviceptr).cast(),
                (&mut cw as *mut CUdeviceptr).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
                (&mut qo as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut tm as *mut CUdeviceptr).cast(),
                (&mut fl as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.ms_gdn_conv_norm_ragged.func,
                    32,
                    plan.tile16_meta.len() as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a1.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "conv_norm_ragged",
            )
            .unwrap();

            let mut qn = d_qkv_norm.ptr;
            let mut qr = qkv_src_ptr;
            let mut cm = d_chunk_meta.ptr;
            let mut ap = d_a.ptr;
            let mut bp = d_b.ptr;
            let mut al = d_al.ptr;
            let mut db = d_db.ptr;
            let mut a2: [*mut c_void; 17] = [
                (&mut qn as *mut CUdeviceptr).cast(),
                (&mut qr as *mut CUdeviceptr).cast(),
                (&mut cw as *mut CUdeviceptr).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut cm as *mut CUdeviceptr).cast(),
                (&mut ap as *mut CUdeviceptr).cast(),
                (&mut bp as *mut CUdeviceptr).cast(),
                (&mut al as *mut CUdeviceptr).cast(),
                (&mut db as *mut CUdeviceptr).cast(),
                (&mut fl as *mut i32).cast(),
                (&mut wy_u as *mut CUdeviceptr).cast(),
                (&mut wy_w as *mut CUdeviceptr).cast(),
                (&mut wy_qd as *mut CUdeviceptr).cast(),
                (&mut wy_ket as *mut CUdeviceptr).cast(),
                (&mut wy_m as *mut CUdeviceptr).cast(),
                (&mut wy_gend as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    if use_fp8 {
                        fns.ms_gdn_wy_ragged_prep_fp8.func
                    } else {
                        fns.ms_gdn_wy_ragged_prep.func
                    },
                    32,
                    n_chunks as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a2.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "wy_ragged_prep",
            )
            .unwrap();

            let mut a3: [*mut c_void; 4] = [
                (&mut qi as *mut CUdeviceptr).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut fl as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.ms_gdn_conv_commit_ragged.func,
                    32,
                    c as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a3.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "conv_commit_ragged",
            )
            .unwrap();

            let mut sp_ptrs = d_ss_ptrs.ptr;
            let mut sc = d_slot_chunks.ptr;
            let mut ro = d_out_rag.ptr;
            let mut a4: [*mut c_void; 12] = [
                (&mut wy_u as *mut CUdeviceptr).cast(),
                (&mut wy_w as *mut CUdeviceptr).cast(),
                (&mut wy_qd as *mut CUdeviceptr).cast(),
                (&mut wy_ket as *mut CUdeviceptr).cast(),
                (&mut wy_m as *mut CUdeviceptr).cast(),
                (&mut wy_gend as *mut CUdeviceptr).cast(),
                (&mut fl as *mut i32).cast(),
                (&mut sp_ptrs as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut cm as *mut CUdeviceptr).cast(),
                (&mut ro as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    if use_fp8 {
                        fns.ms_gdn_wy_ragged_rec_fp8.func
                    } else {
                        fns.ms_gdn_wy_ragged_rec.func
                    },
                    96,
                    c as u32,
                    1,
                    192,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a4.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "wy_ragged_rec",
            )
            .unwrap();
        }

        // 2. Run sequential single-slot Chunk-64 WY on each slot independently as ground truth!
        for (s, sm) in plan.slot_meta.iter().enumerate() {
            let row0 = sm.row0 as usize;
            let sb = sm.len as usize;
            let nc_s = sb.div_ceil(64);
            let su = (nc_s * 32 * 4096 * 4) as u64;
            let sf = if use_fp8 {
                (nc_s * 32 * 2048 * 4) as u64
            } else {
                su
            };
            let sm_b = if use_fp8 {
                (nc_s * 32 * 1024 * 4) as u64
            } else {
                (nc_s * 32 * 2048 * 4) as u64
            };
            let mut wy_u = d_wy_scratch.ptr;
            let mut wy_w = wy_u + su;
            let mut wy_qd = wy_w + sf;
            let mut wy_ket = wy_qd + sf;
            let mut wy_m = wy_ket + sf;
            let mut wy_gend = wy_m + sm_b;

            let mut qi = qkv_src_ptr + (row0 * qkv_row_bytes) as u64;
            let mut cw = d_cw.ptr;
            let mut cs = seq_cs[s].ptr;
            let mut qo = d_qkv_norm.ptr;
            let mut sp = sm.pos0;
            let mut bb = sm.len | flag_bit;
            let mut null0: CUdeviceptr = 0;
            let mut null1: CUdeviceptr = 0;
            unsafe {
                let mut a1: [*mut c_void; 8] = [
                    (&mut qi as *mut CUdeviceptr).cast(),
                    (&mut cw as *mut CUdeviceptr).cast(),
                    (&mut cs as *mut CUdeviceptr).cast(),
                    (&mut qo as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut null0 as *mut CUdeviceptr).cast(),
                    (&mut null1 as *mut CUdeviceptr).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.pf_gdn_conv_norm.func,
                        32,
                        (sb as u32).div_ceil(16),
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "seq_conv_norm",
                )
                .unwrap();

                let mut ap = d_a.ptr + (row0 * 32 * 4) as u64;
                let mut bp = d_b.ptr + (row0 * 32 * 4) as u64;
                let mut al = d_al.ptr;
                let mut db = d_db.ptr;
                let mut a2: [*mut c_void; 16] = [
                    (&mut qo as *mut CUdeviceptr).cast(),
                    (&mut qi as *mut CUdeviceptr).cast(),
                    (&mut cw as *mut CUdeviceptr).cast(),
                    (&mut cs as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut ap as *mut CUdeviceptr).cast(),
                    (&mut bp as *mut CUdeviceptr).cast(),
                    (&mut al as *mut CUdeviceptr).cast(),
                    (&mut db as *mut CUdeviceptr).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut wy_u as *mut CUdeviceptr).cast(),
                    (&mut wy_w as *mut CUdeviceptr).cast(),
                    (&mut wy_qd as *mut CUdeviceptr).cast(),
                    (&mut wy_ket as *mut CUdeviceptr).cast(),
                    (&mut wy_m as *mut CUdeviceptr).cast(),
                    (&mut wy_gend as *mut CUdeviceptr).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        if use_fp8 {
                            fns.pf_gdn_wy_prep_vconv_chunk64_fp8.func
                        } else {
                            fns.pf_gdn_wy_prep_vconv_chunk64.func
                        },
                        32,
                        nc_s as u32,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "seq_wy_prep",
                )
                .unwrap();

                let mut a3: [*mut c_void; 6] = [
                    (&mut qi as *mut CUdeviceptr).cast(),
                    (&mut cs as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut null0 as *mut CUdeviceptr).cast(),
                    (&mut null1 as *mut CUdeviceptr).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.pf_gdn_conv_commit.func,
                        32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a3.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "seq_conv_commit",
                )
                .unwrap();

                let mut nc_i32 = nc_s as i32;
                let mut ss = seq_ss[s].ptr;
                let mut ro = d_out_seq.ptr + (row0 * out_row_bytes) as u64;
                let mut a4: [*mut c_void; 10] = [
                    (&mut wy_u as *mut CUdeviceptr).cast(),
                    (&mut wy_w as *mut CUdeviceptr).cast(),
                    (&mut wy_qd as *mut CUdeviceptr).cast(),
                    (&mut wy_ket as *mut CUdeviceptr).cast(),
                    (&mut wy_m as *mut CUdeviceptr).cast(),
                    (&mut wy_gend as *mut CUdeviceptr).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut nc_i32 as *mut i32).cast(),
                    (&mut ss as *mut CUdeviceptr).cast(),
                    (&mut ro as *mut CUdeviceptr).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        if use_fp8 {
                            fns.pf_gdn_wy_scan_128cta_chunk64_fp8.func
                        } else {
                            fns.pf_gdn_wy_scan_128cta_chunk64.func
                        },
                        96,
                        1,
                        1,
                        192,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a4.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "seq_wy_rec",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();

        let out_u32_cnt = (b_tot * out_row_bytes) / 4;
        assert_eq!(
            read_u32(d_out_rag.ptr, out_u32_cnt),
            read_u32(d_out_seq.ptr, out_u32_cnt),
            "ragged o_raw 0-ULP mismatch (use_fp8={use_fp8}, bf16_io={bf16_io})"
        );
        for s in 0..c {
            assert_eq!(
                read_u32(rag_cs[s].ptr, 4 * 8192),
                read_u32(seq_cs[s].ptr, 4 * 8192),
                "ragged conv_state 0-ULP mismatch at slot {s} (use_fp8={use_fp8}, bf16_io={bf16_io})"
            );
            assert_eq!(
                read_u32(rag_ss[s].ptr, 32 * 128 * 128),
                read_u32(seq_ss[s].ptr, 32 * 128 * 128),
                "ragged ssm_state 0-ULP mismatch at slot {s} (use_fp8={use_fp8}, bf16_io={bf16_io})"
            );
        }
    }
}

#[test]
fn q4_prefill_ragged_slots_full_model_parity_755() {
    let Ok(model_dir) = std::env::var("Q4_TEST_WEIGHTS_DIR") else {
        return;
    };
    let mut eng = Qwen4GpuEngine::load_from_dir(&model_dir, 4096).expect("load Qwen4GpuEngine");
    eng.init_slots(16).expect("init_slots(16)");
    if let Ok(df2_dir) = std::env::var("Q4_TEST_DFLASH2_DIR") {
        eng.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load_dflash2");
    }

    // Part 1: All `>= 64` ragged lengths `{64, 128, 129, 256}` must match sequential
    // `prefill_slot_chunk` bit-for-bit across first token + 4 decode steps!
    let prompts_ge64: Vec<Vec<u32>> = [64usize, 128, 129, 256]
        .iter()
        .enumerate()
        .map(|(s, &len)| {
            (0..len)
                .map(|i| 1500 + ((i * 7 + s * 131) as u32 % 4000))
                .collect()
        })
        .collect();
    let mut seq_first = Vec::new();
    for (s, p) in prompts_ge64.iter().enumerate() {
        eng.reset_slot(s).unwrap();
        seq_first.push(eng.prefill_slot_chunk(s, p, true).unwrap());
    }
    let mut seq_gen = vec![seq_first.clone()];
    let mut cur = seq_first.clone();
    for _ in 0..4 {
        cur = eng.forward_batch_decode_slots(&[0, 1, 2, 3], &cur).unwrap();
        seq_gen.push(cur.clone());
    }

    for s in 0..4 {
        eng.reset_slot(s).unwrap();
    }
    let reqs_ge64: Vec<(usize, &[u32], bool)> = prompts_ge64
        .iter()
        .enumerate()
        .map(|(s, p)| (s, p.as_slice(), true))
        .collect();
    let rag_first = eng.prefill_ragged_slots(&reqs_ge64).unwrap();
    assert_eq!(
        rag_first, seq_first,
        "prefill_ragged_slots (`>= 64`) first-token mismatch vs sequential"
    );
    let mut rag_gen = vec![rag_first.clone()];
    let mut rcur = rag_first;
    for _ in 0..4 {
        rcur = eng
            .forward_batch_decode_slots(&[0, 1, 2, 3], &rcur)
            .unwrap();
        rag_gen.push(rcur.clone());
    }
    assert_eq!(
        rag_gen, seq_gen,
        "prefill_ragged_slots (`>= 64`) 5-step trajectory mismatch vs sequential"
    );

    // Part 2: Sub-64 ragged slot (`len = 17`) zero cross-slot contamination check!
    // Packing slot 0 (`len = 17`) beside completely different tokens in slots 1..3 (with identical
    // total wave size so GEMM tile shapes match) must produce bit-identical tokens on slot 0.
    let p17: Vec<u32> = (0..17).map(|i| 1500 + ((i * 7) as u32 % 4000)).collect();
    let run_with_neighbors = |eng: &mut Qwen4GpuEngine, seed: usize| -> Vec<u32> {
        let mut ps = vec![p17.clone()];
        for (s, &len) in [64usize, 129, 256].iter().enumerate() {
            ps.push(
                (0..len)
                    .map(|i| 2000 + ((i * 11 + (s + seed) * 257) as u32 % 5000))
                    .collect(),
            );
        }
        for s in 0..4 {
            eng.reset_slot(s).unwrap();
        }
        let reqs: Vec<(usize, &[u32], bool)> = ps
            .iter()
            .enumerate()
            .map(|(s, p)| (s, p.as_slice(), true))
            .collect();
        let mut cur = eng.prefill_ragged_slots(&reqs).unwrap();
        let mut slot0_traj = vec![cur[0]];
        for _ in 0..4 {
            cur = eng.forward_batch_decode_slots(&[0, 1, 2, 3], &cur).unwrap();
            slot0_traj.push(cur[0]);
        }
        slot0_traj
    };
    let traj_a = run_with_neighbors(&mut eng, 1);
    let traj_b = run_with_neighbors(&mut eng, 99);
    assert_eq!(
        traj_a, traj_b,
        "slot 0 (len=17) cross-slot contamination detected across neighbor prompt sets!"
    );
}

#[test]
#[ignore]
fn bench_ragged_prefill_abba_755() {
    let model_dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("set Q4_TEST_WEIGHTS_DIR");
    let mut eng = Qwen4GpuEngine::load_from_dir(&model_dir, 4096).expect("load Qwen4GpuEngine");
    eng.init_slots(16).expect("init_slots(16)");
    let n_trials: usize = std::env::var("Q4_TEST_ABBA_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    for &prompt_len in &[64usize, 128, 256, 512] {
        let prompts: Vec<Vec<u32>> = (0..16)
            .map(|s| {
                (0..prompt_len)
                    .map(|k| base_seq[(k + s) % base_seq.len()])
                    .collect()
            })
            .collect();
        let reqs: Vec<(usize, &[u32], bool)> = prompts
            .iter()
            .enumerate()
            .map(|(s, p)| (s, p.as_slice(), true))
            .collect();
        let total_toks = 16 * prompt_len;

        // Warmup both arms and assert 100% next-token parity.
        let mut warm_seq = Vec::with_capacity(16);
        for (s, p) in prompts.iter().enumerate() {
            eng.reset_slot(s).unwrap();
            warm_seq.push(eng.prefill_slot_chunk(s, p, true).unwrap());
        }
        for s in 0..16 {
            eng.reset_slot(s).unwrap();
        }
        let warm_rag = eng.prefill_ragged_slots(&reqs).unwrap();
        assert_eq!(
            warm_rag, warm_seq,
            "C=16 x {prompt_len} ragged vs sequential parity mismatch!"
        );

        let mut seq_ms = Vec::with_capacity(n_trials);
        let mut rag_ms = Vec::with_capacity(n_trials);
        for t in 0..n_trials {
            let run_seq = |eng: &mut Qwen4GpuEngine| -> f64 {
                for s in 0..16 {
                    eng.reset_slot(s).unwrap();
                }
                let t0 = std::time::Instant::now();
                let mut out = Vec::with_capacity(16);
                for (s, p) in prompts.iter().enumerate() {
                    out.push(eng.prefill_slot_chunk(s, p, true).unwrap());
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(out, warm_seq);
                ms
            };
            let run_rag = |eng: &mut Qwen4GpuEngine| -> f64 {
                for s in 0..16 {
                    eng.reset_slot(s).unwrap();
                }
                let t0 = std::time::Instant::now();
                let out = eng.prefill_ragged_slots(&reqs).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(out, warm_seq);
                ms
            };
            if t % 2 == 0 {
                let a = run_seq(&mut eng);
                let b = run_rag(&mut eng);
                seq_ms.push(a);
                rag_ms.push(b);
            } else {
                let b = run_rag(&mut eng);
                let a = run_seq(&mut eng);
                rag_ms.push(b);
                seq_ms.push(a);
            }
        }
        let mut s_sorted = seq_ms.clone();
        let mut r_sorted = rag_ms.clone();
        s_sorted.sort_by(|a, b| a.total_cmp(b));
        r_sorted.sort_by(|a, b| a.total_cmp(b));
        let med_seq = s_sorted[n_trials / 2];
        let med_rag = r_sorted[n_trials / 2];
        let tps_seq = (total_toks as f64) / (med_seq / 1000.0);
        let tps_rag = (total_toks as f64) / (med_rag / 1000.0);
        let speedup = med_seq / med_rag;
        let wins = seq_ms
            .iter()
            .zip(rag_ms.iter())
            .filter(|(a, b)| b < a)
            .count();
        println!(
            "ABBA_755 C=16x{prompt_len} ({total_toks} tok): seq_med={med_seq:.2}ms ({tps_seq:.1} tok/s) -> rag_med={med_rag:.2}ms ({tps_rag:.1} tok/s) | speedup={speedup:.2}x | wins={wins}/{n_trials} | seq={seq_ms:?} | rag={rag_ms:?}"
        );
    }
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_WEIGHTS_DIR"]
fn bench_park_kv_reuse_812() {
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

    let model_dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("set Q4_TEST_WEIGHTS_DIR");
    let ctx_len: usize = std::env::var("Q4_TEST_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536);
    let mut eng = Qwen4GpuEngine::load_from_dir(&model_dir, ctx_len).expect("load Qwen4GpuEngine");
    if let Ok(df2_dir) = std::env::var("Q4_TEST_DFLASH2_DIR") {
        let _ = eng.load_dflash2(Some(std::path::Path::new(&df2_dir)));
    }
    let prompt_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536.min(ctx_len));
    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let toks: Vec<u32> = (0..prompt_len)
        .map(|k| base_seq[k % base_seq.len()])
        .collect();
    // Prefill in 8192-token chunks so pos reaches `prompt_len` cleanly
    eng.reset_slot(0).unwrap();
    for chunk in toks.chunks(8192) {
        let _ = eng.prefill_slot_chunk(0, chunk, false).unwrap();
    }
    assert_eq!(eng.slot_pos(0), prompt_len);

    // Reference capture (Arm A: fresh Vec) vs Reused capture (Arm B: recycled Vec) bit-exact check
    let ref_snap = eng
        .park_slot_snapshot_with_buf(0, crate::sticky_slot::GdnRestQuantMode::ExactFp32, None)
        .expect("ref capture");
    let reused_snap = eng
        .park_slot_snapshot_with_buf(
            0,
            crate::sticky_slot::GdnRestQuantMode::ExactFp32,
            Some(ref_snap.kv_bytes.clone()),
        )
        .expect("reused capture");
    assert_eq!(
        reused_snap.kv_bytes, ref_snap.kv_bytes,
        "kv_bytes bit mismatch between fresh and reused capture"
    );
    assert_eq!(
        reused_snap.recurrent_bytes, ref_snap.recurrent_bytes,
        "recurrent_bytes bit mismatch"
    );
    let kv_len = ref_snap.kv_bytes.len();
    drop(reused_snap);

    // N=5 interleaved ABBA, 10 captures per arm per round (50 captures/arm)
    // Test BOTH fixed-size reuse AND +128-tok growth reuse!
    let mut spare = Some(ref_snap.kv_bytes);
    let mut run_arm = |reuse: bool, n_caps: usize| -> (f64, i64) {
        let mut times = Vec::with_capacity(n_caps);
        let mut flts = Vec::with_capacity(n_caps);
        for _ in 0..n_caps {
            let f0 = get_minflt();
            let t0 = std::time::Instant::now();
            let buf = if reuse { spare.take() } else { None };
            let snap = eng
                .park_slot_snapshot_with_buf(
                    0,
                    crate::sticky_slot::GdnRestQuantMode::ExactFp32,
                    buf,
                )
                .expect("capture");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let df = get_minflt() - f0;
            assert_eq!(snap.kv_bytes.len(), kv_len);
            if reuse {
                spare = Some(snap.kv_bytes);
            }
            times.push(ms);
            flts.push(df);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        flts.sort();
        (times[times.len() / 2], flts[flts.len() / 2])
    };

    // Warmup
    let _ = run_arm(false, 2);
    let _ = run_arm(true, 2);

    let mut ta = Vec::new();
    let mut tb = Vec::new();
    let mut fa = Vec::new();
    let mut fb = Vec::new();
    let mut wins = 0usize;
    for r in 0..5 {
        let ((ma, mfa), (mb, mfb)) = if r % 2 == 0 {
            let a = run_arm(false, 10);
            let b = run_arm(true, 10);
            (a, b)
        } else {
            let b = run_arm(true, 10);
            let a = run_arm(false, 10);
            (a, b)
        };
        if mb < ma {
            wins += 1;
        }
        ta.push(ma);
        tb.push(mb);
        fa.push(mfa);
        fb.push(mfb);
        println!(
            "[812 R{}] A={ma:.2}ms ({mfa} flts) | B={mb:.2}ms ({mfb} flts)",
            r + 1
        );
    }
    ta.sort_by(|a, b| a.total_cmp(b));
    tb.sort_by(|a, b| a.total_cmp(b));
    fa.sort();
    fb.sort();
    let med_a = ta[2];
    let med_b = tb[2];
    let flt_a = fa[2];
    let flt_b = fb[2];
    let t_pct = (med_b - med_a) / med_a * 100.0;
    let f_pct = if flt_a > 0 {
        (flt_b as f64 - flt_a as f64) / flt_a as f64 * 100.0
    } else {
        0.0
    };
    println!(
        "[812-ABBA pos={prompt_len} kv={kv_len}B] capture A={med_a:.2}ms -> B={med_b:.2}ms ({t_pct:+.2}%, wins={wins}/5) | minflt A={flt_a} -> B={flt_b} ({f_pct:+.2}%)"
    );
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights"]
fn q4_device_arena_vram_and_0ulp_parity_772() {
    let dir = std::env::var("Q4_TEST_MODEL_DIR").expect("set Q4_TEST_MODEL_DIR");
    let max_ctx: usize = std::env::var("Q4_TEST_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);
    let arena_on = crate::cuda_ffi::vram_arena_enabled();
    let mut eng = Qwen4GpuEngine::load_from_dir(&dir, max_ctx).unwrap();
    let (free_base, total_vram) = eng.ctx.mem_info().unwrap();
    let used_base = total_vram.saturating_sub(free_base);
    let (mut free_df2, mut used_df2) = (free_base, 0usize);
    if let Ok(df2) = std::env::var("Q4_TEST_DF2_DIR") {
        if !df2.trim().is_empty() {
            eng.load_dflash2(Some(std::path::Path::new(&df2))).unwrap();
            let (f2, _) = eng.ctx.mem_info().unwrap();
            free_df2 = f2;
            used_df2 = free_base.saturating_sub(f2);
        }
    }
    let prompt: Vec<u32> = (0..128)
        .map(|i| 1000 + ((i * 73 + 19) % 4096) as u32)
        .collect();
    let mut tok = eng.forward_prefill(&prompt, true).unwrap();
    let mut logits = vec![0.0f32; Q4_VOCAB];
    eng.d_logits.copy_to_host_f32(&mut logits).unwrap();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in &logits {
        h ^= v.to_bits() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let mut gen = vec![tok];
    for _ in 0..15 {
        tok = eng.forward_token(tok, true).unwrap();
        gen.push(tok);
    }
    println!(
        "ARENA_772 arena={} resident={}/40 total_mib={:.2} free_base_mib={:.2} used_base_mib={:.2} free_df2_mib={:.2} used_df2_mib={:.2} logits_fnv={:#018x} gen={:?}",
        arena_on as u8,
        eng.resident_layers,
        total_vram as f64 / 1048576.0,
        free_base as f64 / 1048576.0,
        used_base as f64 / 1048576.0,
        free_df2 as f64 / 1048576.0,
        used_df2 as f64 / 1048576.0,
        h,
        gen
    );
}
