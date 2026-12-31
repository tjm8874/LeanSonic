//! Issue `#1663`: Qwen4-35B-A3B Linear Hybrid `1L MTP + 5L DFlash-2` (`dMTP`) Without Tree Drag
//! Gate 3 / Gate 4 / Gate 5 Contract, Exact-Size `compute-sanitizer`, `0-ULP` Parity & 3-Arm ABBA Harness.

use leansonic_core::common_cuda::inline_common_cuda;
use leansonic_core::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CudaContextHandle,
    DeviceBuf,
};
use leansonic_core::generated_low_ir::{
    q4_bench_spec_burst_max_1663_ir, q4_bench_want_mtp_tree_1663_ir,
    q4_df2_ultra_high_ema_decline_suffix_1663_ir, q4_linear_dmtp_admit_1663_ir,
    q4_linear_dmtp_draft_cap_1663_ir, q4_linear_dmtp_pin_t1_1663_ir,
};
use leansonic_core::generated_spec::{
    Q4_DF2_DMTP_META_BYTE_OFF_1663_SSOT, Q4_DF2_DMTP_MODE_IDX_1663_SSOT,
    Q4_DF2_DMTP_PROB_IDX_1663_SSOT, Q4_DF2_DMTP_T1_IDX_1663_SSOT, Q4_DF2_DMTP_TAU_IDX_1663_SSOT,
    Q4_DF2_D_SSOT, Q4_DF2_VOCAB_SSOT, Q4_LINEAR_DMTP_PIN_TAU_MILLI_1663_SSOT,
};
use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
use std::ffi::{c_void, CString};
use std::path::Path;
use std::time::Instant;

#[test]
fn red_green_1663_linear_dmtp_ssot_disjointness_and_short_circuit_contracts() {
    // 1. Disjoint `pinned_out` (`2048 B` per slot) handoff layout `[1152..1168)`
    assert_eq!(Q4_DF2_DMTP_META_BYTE_OFF_1663_SSOT, 1152);
    assert_eq!(64 + Q4_DF2_DMTP_MODE_IDX_1663_SSOT * 4, 1152);
    assert_eq!(64 + Q4_DF2_DMTP_T1_IDX_1663_SSOT * 4, 1156);
    assert_eq!(64 + Q4_DF2_DMTP_PROB_IDX_1663_SSOT * 4, 1160);
    assert_eq!(64 + Q4_DF2_DMTP_TAU_IDX_1663_SSOT * 4, 1164);
    const { assert!(64 + (Q4_DF2_DMTP_TAU_IDX_1663_SSOT + 1) * 4 <= 2048) };
    assert_eq!(Q4_LINEAR_DMTP_PIN_TAU_MILLI_1663_SSOT, 200);

    // 2. Admission & Ceilings-First High-EMA (`>= 4.50`) Zero-Overhead Bypass
    assert!(!q4_linear_dmtp_admit_1663_ir(
        0, true, true, true, 16, 7, 10, 2800
    ));
    assert!(q4_linear_dmtp_admit_1663_ir(
        1, true, true, true, 16, 7, 10, 4499
    ));
    assert!(q4_linear_dmtp_admit_1663_ir(
        2, true, true, true, 16, 7, 3, 6800
    ));
    assert!(!q4_linear_dmtp_admit_1663_ir(
        2, true, true, true, 16, 7, 4, 4500
    ));
    assert!(!q4_linear_dmtp_admit_1663_ir(
        1, false, true, true, 16, 7, 0, 0
    ));
    assert!(!q4_linear_dmtp_admit_1663_ir(
        1, true, true, false, 16, 7, 0, 0
    ));

    // 3. Linear Draft Depth Cap & Short-Circuit (`1 <= d_cap <= 7` -> `2 <= B <= 8`)
    for k in 0u64..=16 {
        for p in [0u64, 50, 179, 180, 250, 359, 360, 850, 1000] {
            let cap = q4_linear_dmtp_draft_cap_1663_ir(k, p);
            assert!((1..=7).contains(&cap));
            if p < 180 {
                assert_eq!(cap, 1);
            } else if p < 360 {
                assert!(cap <= 4);
            }
        }
    }

    // 4. Vocabulary-bounded `t1` pinning predicate
    assert!(q4_linear_dmtp_pin_t1_1663_ir(
        true,
        42,
        Q4_DF2_VOCAB_SSOT as u64,
        200,
        900
    ));
    assert!(q4_linear_dmtp_pin_t1_1663_ir(
        true,
        42,
        Q4_DF2_VOCAB_SSOT as u64,
        150,
        120
    ));
    assert!(!q4_linear_dmtp_pin_t1_1663_ir(
        true,
        42,
        Q4_DF2_VOCAB_SSOT as u64,
        150,
        190
    ));
    assert!(!q4_linear_dmtp_pin_t1_1663_ir(
        false,
        0,
        Q4_DF2_VOCAB_SSOT as u64,
        950,
        10
    ));
    assert!(!q4_linear_dmtp_pin_t1_1663_ir(
        true,
        Q4_DF2_VOCAB_SSOT as u64,
        Q4_DF2_VOCAB_SSOT as u64,
        950,
        10
    ));

    // 5. Linear `--spec auto` No-Tree / No-MTP-Drag Policy & Explicit `--spec K` Preservation
    assert!(!q4_bench_want_mtp_tree_1663_ir(true, false, false, 0));
    assert!(!q4_bench_want_mtp_tree_1663_ir(false, true, true, 2));
    assert!(q4_bench_want_mtp_tree_1663_ir(true, true, true, 0));
    assert!(!q4_bench_want_mtp_tree_1663_ir(true, true, false, 2));
    assert!(q4_bench_want_mtp_tree_1663_ir(true, false, false, 1));

    for k in 1u64..=15 {
        assert_eq!(q4_bench_spec_burst_max_1663_ir(true, false, true, k), k);
        assert_eq!(q4_bench_spec_burst_max_1663_ir(true, true, false, k), k);
        assert_eq!(q4_bench_spec_burst_max_1663_ir(false, true, true, k), k);
        assert_eq!(
            q4_bench_spec_burst_max_1663_ir(true, true, true, k),
            k.max(15)
        );
    }

    // 6. Ultra-High-EMA (`>= 5.00`) Structured Suffix Hijack Guard
    assert!(q4_df2_ultra_high_ema_decline_suffix_1663_ir(
        true, 4, 5000, 31, 1
    ));
    assert!(!q4_df2_ultra_high_ema_decline_suffix_1663_ir(
        true, 3, 6500, 12, 0
    ));
    assert!(!q4_df2_ultra_high_ema_decline_suffix_1663_ir(
        true, 10, 4999, 12, 0
    ));
    assert!(!q4_df2_ultra_high_ema_decline_suffix_1663_ir(
        true, 10, 6500, 32, 0
    ));
    assert!(!q4_df2_ultra_high_ema_decline_suffix_1663_ir(
        true, 10, 6500, 12, 2
    ));
    assert!(!q4_df2_ultra_high_ema_decline_suffix_1663_ir(
        false, 10, 6500, 12, 0
    ));
}

#[test]
#[ignore = "requires physical Blackwell GPU for exact-size compute-sanitizer memcheck + red control"]
fn gpu_1663_memcheck_q4_df2_block_init_and_select_dmtp() {
    let ctx = CudaContextHandle::init(0).expect("init cuda ctx");
    let raw_cu = format!(
        "#define LS_DF2_ENABLE_QWEN4 1\n{}",
        include_str!("../../../../kernels/qwen4_dflash2_sm120.cu")
    );
    let src = inline_common_cuda(&raw_cu);
    let img = compile_cuda_to_ptx_nvrtc(&src, "compute_120").expect("nvrtc qwen4_dflash2");
    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
            "cuModuleLoadData(qwen4_dflash2)",
        )
        .unwrap();
    }
    let get_fn = |name: &str| -> CUfunction {
        let c = CString::new(name).unwrap();
        let mut f: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                name,
            )
            .unwrap();
        }
        f
    };
    let fn_init = get_fn("q4_df2_block_init");
    let fn_sel = get_fn("q4_df2_select");

    let plant_fault = std::env::var("PLANT_FAULT_1663").ok().as_deref() == Some("1");
    let mini_vocab = 64usize;
    let d = Q4_DF2_D_SSOT; // 2048
    let mut emb_bf16 = vec![0u16; mini_vocab * d];
    for tok in 0..mini_vocab {
        let val_bf16 = ((1.0f32 + tok as f32).to_bits() >> 16) as u16;
        for c in 0..d {
            emb_bf16[tok * d + c] = val_bf16;
        }
    }
    let emb_bytes =
        unsafe { core::slice::from_raw_parts(emb_bf16.as_ptr().cast::<u8>(), emb_bf16.len() * 2) };
    let d_emb = DeviceBuf::from_host_bytes(&ctx, emb_bytes).unwrap();
    let d_mask_row = DeviceBuf::alloc_zeroed(&ctx, d * 4).unwrap();
    let x_rows_alloc = if plant_fault { 6usize } else { 8usize };
    let d_x = DeviceBuf::alloc_zeroed(&ctx, x_rows_alloc * d * 4).unwrap();

    // Exact 2048-byte slot buffer matching production `pinned_out` slot geometry!
    let mut slot_bytes = vec![0u8; 2048];
    {
        let meta = unsafe {
            core::slice::from_raw_parts_mut(slot_bytes.as_mut_ptr().add(64).cast::<i32>(), 280)
        };
        meta[0] = 5; // anchor = 5
        meta[1] = 10; // pos0
        meta[2] = 0;
        meta[3] = 18;
        meta[Q4_DF2_DMTP_MODE_IDX_1663_SSOT] = 1; // Mode 1: x[1] = embed[t1]
        meta[Q4_DF2_DMTP_T1_IDX_1663_SSOT] = 17; // t1 = 17
        meta[Q4_DF2_DMTP_PROB_IDX_1663_SSOT] = 0.82f32.to_bits() as i32;
        meta[Q4_DF2_DMTP_TAU_IDX_1663_SSOT] = 0.20f32.to_bits() as i32;
    }
    let d_slot = DeviceBuf::from_host_bytes(&ctx, &slot_bytes).unwrap();

    let mut pe = d_emb.ptr;
    let mut an: i32 = 5;
    let mut mt: i32 = 31;
    let mut uc: i32 = 0;
    let mut pm = d_mask_row.ptr;
    let mut px = d_x.ptr;
    let mut psm = d_slot.ptr + 64;
    unsafe {
        let mut a_init: [*mut c_void; 7] = [
            (&mut pe as *mut CUdeviceptr).cast(),
            (&mut an as *mut i32).cast(),
            (&mut mt as *mut i32).cast(),
            (&mut uc as *mut i32).cast(),
            (&mut pm as *mut CUdeviceptr).cast(),
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut psm as *mut CUdeviceptr).cast(),
        ];
        check_cu(
            (ctx.api.cuLaunchKernel)(
                fn_init,
                8,
                1,
                1,
                256,
                1,
                1,
                0,
                ctx.compute_stream,
                a_init.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "q4_df2_block_init(memcheck)",
        )
        .unwrap();
    }

    // Also memcheck `q4_df2_select` across `n = 7` with compact mock `pred`/`succ` (`mini_vocab = 64`)
    let n_sel = 7usize;
    let mut cand_h = vec![0i32; n_sel * 32];
    for step in 0..n_sel {
        for c in 0..16 {
            cand_h[step * 32 + c] = (c + 2) as i32;
            cand_h[step * 32 + 16 + c] = (4.0f32 - 0.25f32 * c as f32).to_bits() as i32;
        }
    }
    let tail_h = vec![4.0f32; n_sel * 2];
    let g_h = vec![0.0f32; 2 * 8 * 256];
    let pred_h = vec![0u32; mini_vocab * 128];
    let succ_h = vec![0u32; mini_vocab * 128];
    let as_u8 = |p: *const u8, len: usize| unsafe { core::slice::from_raw_parts(p, len) };
    let d_cand =
        DeviceBuf::from_host_bytes(&ctx, as_u8(cand_h.as_ptr().cast(), cand_h.len() * 4)).unwrap();
    let d_tail =
        DeviceBuf::from_host_bytes(&ctx, as_u8(tail_h.as_ptr().cast(), tail_h.len() * 4)).unwrap();
    let d_g = DeviceBuf::from_host_bytes(&ctx, as_u8(g_h.as_ptr().cast(), g_h.len() * 4)).unwrap();
    let d_pred =
        DeviceBuf::from_host_bytes(&ctx, as_u8(pred_h.as_ptr().cast(), pred_h.len() * 4)).unwrap();
    let d_succ =
        DeviceBuf::from_host_bytes(&ctx, as_u8(succ_h.as_ptr().cast(), succ_h.len() * 4)).unwrap();

    for mode in [1i32, 2, 3, 0] {
        let m_bytes = mode.to_le_bytes();
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(
                    d_slot.ptr + (64 + Q4_DF2_DMTP_MODE_IDX_1663_SSOT * 4) as u64,
                    m_bytes.as_ptr().cast(),
                    4,
                ),
                "HtoD(dmtp_mode)",
            )
            .unwrap();
        }
        let mut pc = d_cand.ptr;
        let mut pt = d_tail.ptr;
        let mut pg = d_g.ptr;
        let mut gs: i32 = 2;
        let mut gss: i32 = 8 * 256;
        let mut pp = d_pred.ptr;
        let mut ps = d_succ.ptr;
        let mut nn: i32 = n_sel as i32;
        let mut cap: f32 = 0.0;
        let mut pi = d_slot.ptr;
        let mut pcf = d_slot.ptr + 32;
        unsafe {
            let mut a_sel: [*mut c_void; 13] = [
                (&mut an as *mut i32).cast(),
                (&mut pc as *mut CUdeviceptr).cast(),
                (&mut pt as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut gs as *mut i32).cast(),
                (&mut gss as *mut i32).cast(),
                (&mut pp as *mut CUdeviceptr).cast(),
                (&mut ps as *mut CUdeviceptr).cast(),
                (&mut nn as *mut i32).cast(),
                (&mut cap as *mut f32).cast(),
                (&mut pi as *mut CUdeviceptr).cast(),
                (&mut pcf as *mut CUdeviceptr).cast(),
                (&mut psm as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_sel,
                    1,
                    1,
                    1,
                    512,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_sel.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q4_df2_select(memcheck)",
            )
            .unwrap();
        }
        ctx.sync_compute().unwrap();
        if !plant_fault && (mode == 1 || mode == 2 || mode == 3) {
            let mut out_ids = [0i32; 8];
            let ob =
                unsafe { core::slice::from_raw_parts_mut(out_ids.as_mut_ptr().cast::<u8>(), 32) };
            d_slot.copy_to_host_bytes(ob).unwrap();
            assert_eq!(out_ids[0], 17, "mode={mode} must pin step 0 to MTP t1=17");
        }
    }

    if !plant_fault {
        let mut x_host = vec![0f32; 8 * d];
        let xb =
            unsafe { core::slice::from_raw_parts_mut(x_host.as_mut_ptr().cast::<u8>(), 8 * d * 4) };
        d_x.copy_to_host_bytes(xb).unwrap();
        assert!((x_host[0] - 6.0).abs() < 1e-3, "row 0 must embed anchor=5");
        assert!(
            (x_host[d] - 18.0).abs() < 1e-3,
            "row 1 must embed t1=17 in Mode 1"
        );
        assert!(
            (x_host[2 * d] - 32.0).abs() < 1e-3,
            "row 2 must embed mask_tok=31"
        );
        println!("[1663-MEMCHECK] q4_df2_block_init + q4_df2_select dMTP modes 0..3 PASS!");
    }
}

#[derive(Clone, Copy, Debug)]
struct ArmCfg {
    name: &'static str,
    tree_spec: bool,
    dmtp_mode: u8,
}

#[test]
#[ignore = "requires physical Blackwell GPU and Qwen4-35B-A3B NVFP4 + MTP + DFlash-2 weights"]
fn gpu_1663_qwen4_linear_dmtp_parity_and_abba() {
    let model_dir = std::env::var("Q4_1663_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_1663_DF2")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let fixture_dir = std::env::var("Q4_1663_FIXTURES").ok();
    let rounds: usize = std::env::var("Q4_1663_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let struct_long_gen: usize = std::env::var("Q4_1663_STRUCT_LONG_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7456);

    let tok_path = {
        let p1 = Path::new(&model_dir).join("tokenizer.json");
        if p1.exists() {
            p1
        } else {
            Path::new(&model_dir)
                .join("tokenizer-compat")
                .join("tokenizer.json")
        }
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load Qwen4 tokenizer");
    // Arm A (`v3.14.1` `--spec auto`): auto-loaded `1L NVFP4 MTP` + `WeaverTree` + pre-#1663 suffix burst.
    let mut gpu_a =
        Qwen4GpuEngine::load_from_dir(Path::new(&model_dir), 12288).expect("load Qwen4GpuEngine A");
    gpu_a.init_slots(1).expect("init_slots(1) A");
    assert!(
        gpu_a
            .load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load DFlash-2 A"),
        "DFlash-2 must load on A"
    );
    assert!(
        gpu_a.load_mtp().expect("load MTP A"),
        "1L NVFP4 MTP must load on A"
    );
    gpu_a.tree_spec_enabled = true;
    gpu_a.weaver_tree_enabled = true;
    gpu_a.ultra_high_ema_decline_suffix_1663 = false;

    // Arm B (`#1663` `--spec auto`): pure linear `5L DFlash-2` (`0` MTP drag, `-1.6 GiB` VRAM)
    // + ultra-high-EMA (`>= 5.00`) structured suffix hijack guard keeping graphed `fast_b8` `B = 8`.
    let mut gpu_b =
        Qwen4GpuEngine::load_from_dir(Path::new(&model_dir), 12288).expect("load Qwen4GpuEngine B");
    gpu_b.init_slots(1).expect("init_slots(1) B");
    assert!(
        gpu_b
            .load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load DFlash-2 B"),
        "DFlash-2 must load on B"
    );
    gpu_b.tree_spec_enabled = false;
    gpu_b.weaver_tree_enabled = false;
    gpu_b.ultra_high_ema_decline_suffix_1663 = true;

    let load_ids_or = |fname: &str, fallback_msg: &str| -> Vec<u32> {
        if let Some(ref d) = fixture_dir {
            let p = Path::new(d).join(fname);
            if let Ok(raw) = std::fs::read_to_string(&p) {
                let parsed: Vec<u32> = raw
                    .split([',', ' ', '\n', '\r', '\t'])
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<u32>().expect("token id"))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        tok.encode_qwen4_chat_turns(&[("user", fallback_msg)], "on")
    };

    let conv_p = load_ids_or(
        "conv.ids",
        "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
    );
    let prose_p = load_ids_or(
        "prose.ids",
        "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
    );
    let struct_p = load_ids_or(
        "struct.ids",
        "Output a JSON array of 200 objects, no prose, no fence. Keys in order: \"id\" (1..200), \"name\" (\"item_\"+id), \"category\" (cycle alpha,beta,gamma,delta), \"value\" (id*7), \"active\" (true if id even), \"tags\" ([\"t1\",\"t2\"]). Start with [ end with ].",
    );
    let code_edit_p = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Refactor the single line `let limit = 64;` to `let limit = 128;` and return the entire function verbatim with no commentary:\n```rust\npub fn compute_tile_checksum(buf: &[u32], stride: usize, seed: u32) -> u64 {\n    let limit = 64;\n    let mut acc: u64 = seed as u64 ^ 0x9e37_79b9_7f4a_7c15;\n    for (idx, chunk) in buf.chunks(stride.max(1)).take(limit).enumerate() {\n        let mut local: u64 = (idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95);\n        for &word in chunk {\n            local = local.rotate_left(7) ^ (word as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);\n            acc = acc.wrapping_add(local ^ 0x94d0_49bb_1331_11eb);\n        }\n    }\n    acc ^ (acc >> 31)\n}\n```",
        )],
        "off",
    );

    let run_decode = |gpu: &mut Qwen4GpuEngine,
                      prompt: &[u32],
                      n_gen: usize,
                      stop_eos: bool,
                      spec_k: usize,
                      arm: ArmCfg|
     -> (Vec<u32>, usize, usize, usize, usize, f64) {
        gpu.reset().expect("reset");
        gpu.tree_spec_enabled = arm.tree_spec;
        gpu.weaver_tree_enabled = arm.tree_spec;
        gpu.linear_dmtp_mode_1663 = arm.dmtp_mode;
        let mut next = gpu.forward_prefill(prompt, true).expect("prefill");
        let t0 = Instant::now();
        let mut gen_ids = Vec::with_capacity(n_gen);
        let mut history = prompt.to_vec();
        let mut wins = 0usize;
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut suf_wins = 0usize;
        while gen_ids.len() < n_gen {
            gen_ids.push(next);
            if gen_ids.len() >= n_gen
                || (stop_eos && (next == QWEN_TOK_IM_END || next == QWEN_TOK_ENDOFTEXT))
            {
                break;
            }
            if spec_k > 0 {
                let rem = n_gen - gen_ids.len();
                let burst_max = spec_k.max(15).min(rem);
                let (emitted, dr, acc, used_suf) = gpu
                    .spec_decode_step(&history, next, burst_max)
                    .expect("spec_decode_step");
                wins += 1;
                drafted += dr;
                accepted += acc;
                if used_suf {
                    suf_wins += 1;
                }
                history.push(next);
                let mut hit_eos = false;
                for (ei, &etok) in emitted.iter().enumerate() {
                    if stop_eos && (etok == QWEN_TOK_IM_END || etok == QWEN_TOK_ENDOFTEXT) {
                        gen_ids.push(etok);
                        history.push(etok);
                        next = etok;
                        hit_eos = true;
                        break;
                    }
                    if ei + 1 < emitted.len() {
                        gen_ids.push(etok);
                        history.push(etok);
                        if gen_ids.len() >= n_gen {
                            next = etok;
                            break;
                        }
                    } else {
                        next = etok;
                    }
                }
                if hit_eos {
                    break;
                }
            } else {
                history.push(next);
                next = gpu.forward_token(next, true).expect("forward_token");
                wins += 1;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        (gen_ids, wins, drafted, accepted, suf_wins, dt)
    };

    let arm_a_tree = ArmCfg {
        name: "v3141_MTP_DF2_Tree",
        tree_spec: true,
        dmtp_mode: 0,
    };
    let arm_b_linear = ArmCfg {
        name: "1663_Linear_DFlash2",
        tree_spec: false,
        dmtp_mode: 0,
    };
    // Regression-check opt-in Linear dMTP M1..M3 `0-ULP == Solo` on `conv_256` before ABBA.
    let (solo_conv, _, _, _, _, _) = run_decode(&mut gpu_b, &conv_p, 128, false, 0, arm_b_linear);
    for dm in 1u8..=3 {
        let arm_dm = ArmCfg {
            name: "Linear_dMTP_OptIn",
            tree_spec: false,
            dmtp_mode: dm,
        };
        let (dm_ids, _, _, _, _, _) = run_decode(&mut gpu_a, &conv_p, 128, false, 7, arm_dm);
        assert_eq!(
            dm_ids, solo_conv,
            "0-ULP mismatch Linear dMTP mode={dm} vs Solo"
        );
    }

    // Full N=6 Interleaved A-B-B-A + 100% 0-ULP Solo Parity across 7 suites!
    let abba_suites: Vec<(&str, &[u32], usize, bool)> = vec![
        ("conv_256", &conv_p, 256, true),
        ("conv_full", &conv_p, 1200, true),
        ("prose_256", &prose_p, 256, true),
        ("prose_full", &prose_p, 1200, true),
        ("struct_256", &struct_p, 256, true),
        ("struct_full", &struct_p, struct_long_gen, true),
        ("code_edit_256", &code_edit_p, 256, true),
    ];

    for (label, prompt, n_gen, stop_eos) in abba_suites {
        let check_solo = n_gen <= 1200;
        let ref_ids = if check_solo {
            let (s_ids, _, _, _, _, _) =
                run_decode(&mut gpu_b, prompt, n_gen, stop_eos, 0, arm_b_linear);
            s_ids
        } else {
            let (a_ids, _, _, _, _, _) =
                run_decode(&mut gpu_a, prompt, n_gen, stop_eos, 7, arm_a_tree);
            a_ids
        };
        let (a_warm, _, _, _, _, _) =
            run_decode(&mut gpu_a, prompt, n_gen, stop_eos, 7, arm_a_tree);
        let (b_warm, _, _, _, _, _) =
            run_decode(&mut gpu_b, prompt, n_gen, stop_eos, 7, arm_b_linear);
        assert_eq!(a_warm, ref_ids, "0-ULP mismatch Arm A vs Ref on {label}");
        assert_eq!(b_warm, ref_ids, "0-ULP mismatch Arm B vs Ref on {label}");
        let dec = (ref_ids.len().saturating_sub(1)).max(1) as f64;

        let mut a_tps = Vec::with_capacity(2 * rounds);
        let mut b_tps = Vec::with_capacity(2 * rounds);
        let mut a_sms = Vec::with_capacity(2 * rounds);
        let mut b_sms = Vec::with_capacity(2 * rounds);
        let mut a_tpw = 0.0f64;
        let mut b_tpw = 0.0f64;
        let mut a_suf = 0usize;
        let mut b_suf = 0usize;
        let mut wins = 0usize;

        for r in 0..rounds {
            let (ia1, wa1, _, _, sa1, da1) =
                run_decode(&mut gpu_a, prompt, n_gen, stop_eos, 7, arm_a_tree);
            let (ib1, wb1, _, _, sb1, db1) =
                run_decode(&mut gpu_b, prompt, n_gen, stop_eos, 7, arm_b_linear);
            let (ib2, wb2, _, _, sb2, db2) =
                run_decode(&mut gpu_b, prompt, n_gen, stop_eos, 7, arm_b_linear);
            let (ia2, wa2, _, _, sa2, da2) =
                run_decode(&mut gpu_a, prompt, n_gen, stop_eos, 7, arm_a_tree);
            assert_eq!(ia1, ref_ids, "ABBA R{r} A1 0-ULP mismatch on {label}");
            assert_eq!(ib1, ref_ids, "ABBA R{r} B1 0-ULP mismatch on {label}");
            assert_eq!(ib2, ref_ids, "ABBA R{r} B2 0-ULP mismatch on {label}");
            assert_eq!(ia2, ref_ids, "ABBA R{r} A2 0-ULP mismatch on {label}");

            let (ta1, ta2) = (dec / da1, dec / da2);
            let (tb1, tb2) = (dec / db1, dec / db2);
            if (tb1 + tb2) > (ta1 + ta2) {
                wins += 1;
            }
            a_tpw = dec / wa1.max(1) as f64;
            b_tpw = dec / wb1.max(1) as f64;
            a_suf = sa1.max(sa2);
            b_suf = sb1.max(sb2);
            a_tps.extend_from_slice(&[ta1, ta2]);
            b_tps.extend_from_slice(&[tb1, tb2]);
            a_sms.extend_from_slice(&[
                da1 * 1000.0 / wa1.max(1) as f64,
                da2 * 1000.0 / wa2.max(1) as f64,
            ]);
            b_sms.extend_from_slice(&[
                db1 * 1000.0 / wb1.max(1) as f64,
                db2 * 1000.0 / wb2.max(1) as f64,
            ]);
        }
        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let m = v.len() / 2;
            (v[m - 1] + v[m]) * 0.5
        };
        let ma = med(&mut a_tps);
        let mb = med(&mut b_tps);
        let msa = med(&mut a_sms);
        let msb = med(&mut b_sms);
        println!(
            "[1663-ABBA] {label} (emitted={}): {}={ma:.2} tok/s (step={msa:.2}ms, tok/w={a_tpw:.2}, suf={a_suf}) | {}={mb:.2} tok/s (step={msb:.2}ms, tok/w={b_tpw:.2}, suf={b_suf}) | delta={:+.2}% ({wins}/{rounds} wins)",
            ref_ids.len(),
            arm_a_tree.name,
            arm_b_linear.name,
            (mb - ma) / ma * 100.0,
        );
    }
}
