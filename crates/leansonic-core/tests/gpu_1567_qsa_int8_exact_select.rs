//! Physical Blackwell GPU Verification (`0-ULP` Parity, Adversarial Edge Cases,
//! Red->Green `delta=0` Counterexample, 3-Tool Sanitizer, and `N=6` ABBA) for Issue `#1567`:
//! Exact `0-ULP` Two-Pass `INT8-g16` Decode QSA Block Selector (`256 -> 160 B/block`, `-37.5%` VRAM).
//!
//! Run on RTX PRO 5000 72 GB (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! Q4_1567_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
//!   cargo test --release -p leansonic-core --test gpu_1567_qsa_int8_exact_select -- --ignored --nocapture
//! ```

use leansonic_core::cuda_ffi::{check_cu, DeviceBuf};
use leansonic_core::generated_spec::{
    QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT, QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT,
    QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT, QSA_DEC_Q8_TOP_K_1567_SSOT,
};
use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use std::path::Path;
use std::time::Instant;

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e16 = exp - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    if e16 <= 0 {
        return sign;
    }
    sign | ((e16 as u16) << 10) | ((frac >> 13) as u16)
}

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    u * 2.0 - 1.0
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn download_i32(gpu: &Qwen4GpuEngine, buf: &DeviceBuf, len: usize) -> Result<Vec<i32>, String> {
    let mut out = vec![0i32; len];
    unsafe {
        check_cu(
            (gpu.ctx.api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), buf.ptr, len * 4),
            "cuMemcpyDtoH(sel)",
        )?;
    }
    Ok(out)
}

fn download_u32(gpu: &Qwen4GpuEngine, buf: &DeviceBuf, len: usize) -> Result<Vec<u32>, String> {
    let mut out = vec![0u32; len];
    unsafe {
        check_cu(
            (gpu.ctx.api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), buf.ptr, len * 4),
            "cuMemcpyDtoH(meta)",
        )?;
    }
    Ok(out)
}

fn upload_bytes(gpu: &Qwen4GpuEngine, buf: &DeviceBuf, bytes: &[u8]) -> Result<(), String> {
    unsafe {
        check_cu(
            (gpu.ctx.api.cuMemcpyHtoD_v2)(buf.ptr, bytes.as_ptr().cast(), bytes.len()),
            "cuMemcpyHtoD",
        )
    }
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + Qwen4-35B-A3B-NVFP4"]
fn gpu_1567_qsa_int8_exact_select_pro5000() -> Result<(), String> {
    let weights_dir = std::env::var("Q4_1567_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let san_only = std::env::var("Q4_1567_SAN_ONLY").ok().as_deref() == Some("1");
    let pairs: usize = std::env::var("Q4_1567_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    // Load engine at 4096 for fast kernel-module init (and verify <64K allocates 0 B idx_q8!)
    let gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 4096)?;
    let (fp16_vram_4k, q8_vram_4k) = gpu.qsa_indexer_vram_bytes_1567();
    assert!(
        fp16_vram_4k > 0 && q8_vram_4k == 0,
        "<64K must keep 0 B idx_q8"
    );

    // =========================================================================
    // PART 1: Gate 3 & 5 Exhaustive 0-ULP Parity + Adversarial Cases + Red->Green
    // =========================================================================
    let test_sizes: &[usize] = if san_only {
        &[16_384]
    } else {
        &[16_384, 32_768, 65_536, 131_072]
    };

    for &n_blocks in test_sizes {
        let n_chunks = n_blocks.div_ceil(QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT);
        let ibk_bytes = n_blocks * 128 * 2;
        let iq8_bytes = n_chunks * QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT;
        // Exact -37.5% GPU VRAM verification (`iq8_bytes / ibk_bytes == 5 / 8`)
        assert_eq!(iq8_bytes * 8, ibk_bytes * 5, "exact -37.5% VRAM ratio");

        // Arm A: TRUE GPU GDDR7 VRAM FP16 keys (`256 B/block`)
        let d_ibk_vram = DeviceBuf::alloc_zeroed(&gpu.ctx, ibk_bytes)?;
        // Arm B: `160 B/block` GPU GDDR7 VRAM `idx_q8` + Zero-Copy DEVICEMAP FP16 (`0 B` GPU VRAM!)
        let d_ibk_host = DeviceBuf::alloc_host_mapped_zeroed(&gpu.ctx, ibk_bytes)?;
        let d_iq8 = DeviceBuf::alloc_zeroed(&gpu.ctx, iq8_bytes)?;
        let d_q = DeviceBuf::alloc_zeroed(&gpu.ctx, 4 * 128 * 4)?;
        let d_step_meta = DeviceBuf::alloc_zeroed(&gpu.ctx, 2 * 4)?;
        let d_scores = DeviceBuf::alloc_zeroed(&gpu.ctx, n_blocks * 4)?;
        let d_meta = DeviceBuf::alloc_zeroed(&gpu.ctx, 1056 * 4)?;
        let d_surv_blk = DeviceBuf::alloc_zeroed(&gpu.ctx, QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT * 4)?;
        let d_surv_lo = DeviceBuf::alloc_zeroed(&gpu.ctx, QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT * 4)?;
        let d_surv_hi = DeviceBuf::alloc_zeroed(&gpu.ctx, QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT * 4)?;
        let d_sel_exact = DeviceBuf::alloc_zeroed(&gpu.ctx, QSA_DEC_Q8_TOP_K_1567_SSOT * 4)?;
        let d_sel_q8 = DeviceBuf::alloc_zeroed(&gpu.ctx, QSA_DEC_Q8_TOP_K_1567_SSOT * 4)?;

        let pos = (n_blocks * 4 - 1) as i32;
        let sm_host = [0i32, pos];
        upload_bytes(&gpu, &d_step_meta, unsafe {
            core::slice::from_raw_parts(sm_host.as_ptr().cast(), 8)
        })?;

        let mut rng = 0x1567_CAFE_BABEu64 ^ (n_blocks as u64);
        let mut h_q = vec![0.0f32; 512];
        for v in &mut h_q {
            *v = lcg(&mut rng) * 1.25;
        }
        upload_bytes(&gpu, &d_q, unsafe {
            core::slice::from_raw_parts(h_q.as_ptr().cast(), h_q.len() * 4)
        })?;

        // Realistic heavy-tailed LLM key distribution: sinks + recency + Zipf power-law needles
        // (matching real Qwen4-35B-A3B QSA score sparsity across 64K..512K context)
        let mut h_ibk = vec![0u16; n_blocks * 128];
        for b in 0..n_blocks {
            let is_sink = b < 64;
            let is_recent = b + 512 >= n_blocks;
            let is_needle = (b % 257) == 19;
            let boost = if is_sink {
                2.8f32
            } else if is_recent {
                2.4f32
            } else if is_needle {
                3.2f32
            } else {
                0.45f32
            };
            for d in 0..128 {
                let aligned = if is_sink || is_recent || is_needle {
                    0.55 * h_q[d] + 0.45 * lcg(&mut rng)
                } else {
                    lcg(&mut rng)
                };
                h_ibk[b * 128 + d] = f32_to_f16_bits(aligned * boost);
            }
        }
        let h_ibk_bytes =
            unsafe { core::slice::from_raw_parts(h_ibk.as_ptr().cast(), h_ibk.len() * 2) };
        upload_bytes(&gpu, &d_ibk_vram, h_ibk_bytes)?;
        upload_bytes(&gpu, &d_ibk_host, h_ibk_bytes)?;

        // Run both Exact (VRAM FP16) & Q8 (VRAM INT8-g16 + DEVICEMAP FP16 rescore)
        gpu.bench_qsa_q8_kernels_1567(
            d_q.ptr,
            d_ibk_vram.ptr,
            d_ibk_host.ptr,
            d_iq8.ptr,
            d_step_meta.ptr,
            d_scores.ptr,
            d_meta.ptr,
            d_surv_blk.ptr,
            d_surv_lo.ptr,
            d_surv_hi.ptr,
            d_sel_exact.ptr,
            d_sel_q8.ptr,
            n_blocks,
            1,
            1.0,
            true,
            true,
            true,
        )?;
        gpu.ctx.sync_compute()?;
        let sel_ex = download_i32(&gpu, &d_sel_exact, QSA_DEC_Q8_TOP_K_1567_SSOT)?;
        let sel_q8 = download_i32(&gpu, &d_sel_q8, QSA_DEC_Q8_TOP_K_1567_SSOT)?;
        let meta = download_u32(&gpu, &d_meta, 4)?;
        assert_eq!(
            sel_ex, sel_q8,
            "n_blocks={n_blocks}: 0-ULP Top-512 mismatch!"
        );
        assert_eq!(
            meta[2], 0,
            "n_blocks={n_blocks}: realistic LLM prompt must stay on fast path"
        );
        let surv_cnt = meta[1];
        let n_def = meta[3] >> 16;
        let n_unc = meta[3] & 0xFFFF;
        let prune_pct = (1.0 - (surv_cnt as f64) / (n_blocks as f64)) * 100.0;

        if !san_only {
            // Honest N=6 Cold-DRAM 10-Layer Rotating ABBA (matching real 10-QSA-layer Qwen4 decode
            // where 10 x 16 MiB = 160 MiB at 256K and 10 x 32 MiB = 320 MiB at 512K exceed the 96 MiB L2!):
            //   Arm A  = 100% GPU GDDR7 VRAM FP16 (`256 B/block`)
            //   Arm B1 = GPU GDDR7 VRAM `idx_q8` (`160 B/block`, `-37.5%` VRAM) + DEVICEMAP FP16 rescore
            //   Arm B2 = GPU GDDR7 VRAM `idx_q8` (`160 B/block`) + VRAM FP16 rescore
            let n_layers = 10usize;
            let mut extra_vram = Vec::with_capacity(n_layers - 1);
            let mut extra_q8 = Vec::with_capacity(n_layers - 1);
            for _ in 1..n_layers {
                let lb = DeviceBuf::alloc_uninit(&gpu.ctx, ibk_bytes)?;
                let lq = DeviceBuf::alloc_uninit(&gpu.ctx, iq8_bytes)?;
                unsafe {
                    check_cu(
                        (gpu.ctx.api.cuMemcpyDtoDAsync_v2)(
                            lb.ptr,
                            d_ibk_vram.ptr,
                            ibk_bytes,
                            gpu.ctx.compute_stream,
                        ),
                        "dup_vram_layer",
                    )?;
                    check_cu(
                        (gpu.ctx.api.cuMemcpyDtoDAsync_v2)(
                            lq.ptr,
                            d_iq8.ptr,
                            iq8_bytes,
                            gpu.ctx.compute_stream,
                        ),
                        "dup_q8_layer",
                    )?;
                }
                extra_vram.push(lb);
                extra_q8.push(lq);
            }
            gpu.ctx.sync_compute()?;
            let iters = 3usize; // 3 x 10 layers = 30 cold-DRAM layer sweeps per measurement
            let mut a_us = Vec::new();
            let mut b1_us = Vec::new();
            let mut b2_us = Vec::new();
            let mut wins_b1 = 0usize;
            let mut wins_b2 = 0usize;
            for _ in 0..pairs {
                let mut pair_a = 0.0;
                let mut pair_b1 = 0.0;
                let mut pair_b2 = 0.0;
                for &arm in &[0u8, 1, 2, 2, 1, 0] {
                    gpu.ctx.sync_compute()?;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        for l in 0..n_layers {
                            let vp = if l == 0 {
                                d_ibk_vram.ptr
                            } else {
                                extra_vram[l - 1].ptr
                            };
                            let qp = if l == 0 {
                                d_iq8.ptr
                            } else {
                                extra_q8[l - 1].ptr
                            };
                            gpu.bench_qsa_q8_kernels_1567(
                                d_q.ptr,
                                vp,
                                if arm == 1 { d_ibk_host.ptr } else { vp },
                                qp,
                                d_step_meta.ptr,
                                d_scores.ptr,
                                d_meta.ptr,
                                d_surv_blk.ptr,
                                d_surv_lo.ptr,
                                d_surv_hi.ptr,
                                d_sel_exact.ptr,
                                d_sel_q8.ptr,
                                n_blocks,
                                1,
                                1.0,
                                false,
                                arm == 0,
                                arm != 0,
                            )?;
                        }
                    }
                    gpu.ctx.sync_compute()?;
                    let us = t0.elapsed().as_secs_f64() * 1e6 / ((iters * n_layers) as f64);
                    match arm {
                        0 => {
                            a_us.push(us);
                            pair_a += us;
                        }
                        1 => {
                            b1_us.push(us);
                            pair_b1 += us;
                        }
                        _ => {
                            b2_us.push(us);
                            pair_b2 += us;
                        }
                    }
                }
                if pair_b1 < pair_a {
                    wins_b1 += 1;
                }
                if pair_b2 < pair_a {
                    wins_b2 += 1;
                }
            }
            drop(extra_vram);
            drop(extra_q8);
            let ma = median(a_us);
            let mb1 = median(b1_us);
            let mb2 = median(b2_us);
            eprintln!(
                "[#1567 10L-COLD {:>3}K ({:>6} blks) surv={:>4} def={:>3} unc={:>3} ({:>5.2}% pruned) VRAM {:.1}->{:.1}MiB (-37.5%)] A(FP16)={:>5.1}us | B1(DEVICEMAP)={:>5.1}us ({:+.1}%, {:.2}x, {}/{pairs}) | B2(VRAM)={:>5.1}us ({:+.1}%, {:.2}x, {}/{pairs}) | 10L={:.2}->{:.2}ms",
                (n_blocks * 4) / 1024,
                n_blocks,
                surv_cnt,
                n_def,
                n_unc,
                prune_pct,
                (ibk_bytes * 10) as f64 / 1048576.0,
                (iq8_bytes * 10) as f64 / 1048576.0,
                ma,
                mb1,
                (mb1 - ma) / ma * 100.0,
                ma / mb1,
                wins_b1,
                mb2,
                (mb2 - ma) / ma * 100.0,
                ma / mb2,
                wins_b2,
                ma * 10.0 / 1000.0,
                mb1 * 10.0 / 1000.0,
            );
        }

        // Adversarial Edge Cases at 64K (`n_blocks == 16384`):
        if n_blocks == 16_384 {
            // 1. Dense tie-breaking at cutoff (600 blocks share exact same vector -> smallest 512 indices must win!)
            let mut h_ties = h_ibk.clone();
            for b in 1000..1600 {
                for d in 0..128 {
                    h_ties[b * 128 + d] = f32_to_f16_bits(h_q[d] * 4.0);
                }
            }
            let tb =
                unsafe { core::slice::from_raw_parts(h_ties.as_ptr().cast(), h_ties.len() * 2) };
            upload_bytes(&gpu, &d_ibk_vram, tb)?;
            upload_bytes(&gpu, &d_ibk_host, tb)?;
            gpu.bench_qsa_q8_kernels_1567(
                d_q.ptr,
                d_ibk_vram.ptr,
                d_ibk_host.ptr,
                d_iq8.ptr,
                d_step_meta.ptr,
                d_scores.ptr,
                d_meta.ptr,
                d_surv_blk.ptr,
                d_surv_lo.ptr,
                d_surv_hi.ptr,
                d_sel_exact.ptr,
                d_sel_q8.ptr,
                n_blocks,
                1,
                1.0,
                true,
                true,
                true,
            )?;
            gpu.ctx.sync_compute()?;
            assert_eq!(
                download_i32(&gpu, &d_sel_exact, 512)?,
                download_i32(&gpu, &d_sel_q8, 512)?,
                "dense ties 0-ULP mismatch"
            );

            // 2. All-equal degenerate keys (must fail-closed to exact fallback -> 0-ULP [0..512))
            let h_eq = vec![f32_to_f16_bits(0.5f32); n_blocks * 128];
            let eb = unsafe { core::slice::from_raw_parts(h_eq.as_ptr().cast(), h_eq.len() * 2) };
            upload_bytes(&gpu, &d_ibk_vram, eb)?;
            upload_bytes(&gpu, &d_ibk_host, eb)?;
            gpu.bench_qsa_q8_kernels_1567(
                d_q.ptr,
                d_ibk_vram.ptr,
                d_ibk_host.ptr,
                d_iq8.ptr,
                d_step_meta.ptr,
                d_scores.ptr,
                d_meta.ptr,
                d_surv_blk.ptr,
                d_surv_lo.ptr,
                d_surv_hi.ptr,
                d_sel_exact.ptr,
                d_sel_q8.ptr,
                n_blocks,
                1,
                1.0,
                true,
                true,
                true,
            )?;
            gpu.ctx.sync_compute()?;
            assert_eq!(
                download_i32(&gpu, &d_sel_exact, 512)?,
                download_i32(&gpu, &d_sel_q8, 512)?,
                "all-equal 0-ULP mismatch"
            );
            assert_eq!(
                download_u32(&gpu, &d_meta, 4)?[2],
                1,
                "all-equal must fail-closed"
            );

            // 3. All-zeros (0-ULP [0..512))
            let h_zero = vec![0u16; n_blocks * 128];
            let zb =
                unsafe { core::slice::from_raw_parts(h_zero.as_ptr().cast(), h_zero.len() * 2) };
            upload_bytes(&gpu, &d_ibk_vram, zb)?;
            upload_bytes(&gpu, &d_ibk_host, zb)?;
            gpu.bench_qsa_q8_kernels_1567(
                d_q.ptr,
                d_ibk_vram.ptr,
                d_ibk_host.ptr,
                d_iq8.ptr,
                d_step_meta.ptr,
                d_scores.ptr,
                d_meta.ptr,
                d_surv_blk.ptr,
                d_surv_lo.ptr,
                d_surv_hi.ptr,
                d_sel_exact.ptr,
                d_sel_q8.ptr,
                n_blocks,
                1,
                1.0,
                true,
                true,
                true,
            )?;
            gpu.ctx.sync_compute()?;
            assert_eq!(
                download_i32(&gpu, &d_sel_exact, 512)?,
                download_i32(&gpu, &d_sel_q8, 512)?,
                "all-zero 0-ULP mismatch"
            );

            // 4. NaN / +Inf injected in key (fail-closed exact fallback -> 0-ULP!)
            let mut h_nan = h_ibk.clone();
            h_nan[5000 * 128] = 0x7E00; // FP16 NaN
            h_nan[9000 * 128 + 3] = 0x7C00; // FP16 +Inf
            let nb = unsafe { core::slice::from_raw_parts(h_nan.as_ptr().cast(), h_nan.len() * 2) };
            upload_bytes(&gpu, &d_ibk_vram, nb)?;
            upload_bytes(&gpu, &d_ibk_host, nb)?;
            gpu.bench_qsa_q8_kernels_1567(
                d_q.ptr,
                d_ibk_vram.ptr,
                d_ibk_host.ptr,
                d_iq8.ptr,
                d_step_meta.ptr,
                d_scores.ptr,
                d_meta.ptr,
                d_surv_blk.ptr,
                d_surv_lo.ptr,
                d_surv_hi.ptr,
                d_sel_exact.ptr,
                d_sel_q8.ptr,
                n_blocks,
                1,
                1.0,
                true,
                true,
                true,
            )?;
            gpu.ctx.sync_compute()?;
            assert_eq!(
                download_i32(&gpu, &d_sel_exact, 512)?,
                download_i32(&gpu, &d_sel_q8, 512)?,
                "NaN/Inf 0-ULP mismatch"
            );
            assert_eq!(
                download_u32(&gpu, &d_meta, 4)?[2],
                1,
                "NaN/Inf must fail-closed"
            );

            // 5. Gate 5 Real Red->Green: Plant delta_scale = 0.0f on quantization-sensitive cutoff!
            // Construct 512 blocks with near-exact score ~10.0, plus 1 block whose FP16 true score
            // is slightly HIGHER than the 512th block, but whose INT8 quantization rounds DOWN!
            let mut h_rg = h_ibk.clone();
            // Zero out non-needle scores, then set 511 top blocks to exact representable values
            // and 2 competing blocks near the 512th boundary where INT8 quantization flips order.
            for b in 0..n_blocks {
                for d in 0..128 {
                    h_rg[b * 128 + d] = 0u16;
                }
            }
            // Query head 0 = [1.0, 1.0, ..., 1.0] (128 ones), heads 1..3 = 0
            let mut h_q_rg = vec![0.0f32; 512];
            h_q_rg[..128].fill(1.0);
            upload_bytes(&gpu, &d_q, unsafe {
                core::slice::from_raw_parts(h_q_rg.as_ptr().cast(), h_q_rg.len() * 4)
            })?;
            // First 511 blocks (`0..511`): score = 200.0
            for b in 0..511 {
                for d in 0..128 {
                    h_rg[b * 128 + d] = f32_to_f16_bits(2.0);
                }
            }
            // Block 511 (512th in sample `[0..256) U [n-512..n)` -> put 512th at `n_blocks - 1`!):
            // Put exact 1.0 in dim 0..15 -> s_f16 = 1/127, q = 127 -> exact!
            let b_ref = n_blocks - 1;
            for d in 0..16 {
                h_rg[b_ref * 128 + d] = f32_to_f16_bits(1.0);
            }
            // Block 8000 (not in sample): dim 0 = 127.0 (sets huge group scale s=1.0!),
            // dims 1..15 = 0.49 each -> in INT8 with s=1.0, 0.49 rounds DOWN to 0!!
            // Wait: set dim 0 = -127.0? Better: dim 0 = 127.0 in group 0 (scale=1.0),
            // and put dims 1..15 = 0.48 -> true sum = 127 + 15*0.48 = 134.2, INT8 sum = 127.0!
            // Set b_ref to true sum = 130.0 (all dims = 130/16 = 8.125 -> exact in INT8)!
            for d in 0..16 {
                h_rg[b_ref * 128 + d] = f32_to_f16_bits(8.125); // true=130.0, INT8=130.0
            }
            h_rg[8000 * 128] = f32_to_f16_bits(127.0); // scale=1.0
            for d in 1..16 {
                h_rg[8000 * 128 + d] = f32_to_f16_bits(0.45); // rounds to 0 -> INT8=127.0 < 130.0, TRUE=133.75 > 130.0!
            }
            let rgb = unsafe { core::slice::from_raw_parts(h_rg.as_ptr().cast(), h_rg.len() * 2) };
            upload_bytes(&gpu, &d_ibk_vram, rgb)?;
            upload_bytes(&gpu, &d_ibk_host, rgb)?;

            // RED: delta_scale = 0.0 -> block 8000 is falsely pruned (`127 < 130`)!
            gpu.bench_qsa_q8_kernels_1567(
                d_q.ptr,
                d_ibk_vram.ptr,
                d_ibk_host.ptr,
                d_iq8.ptr,
                d_step_meta.ptr,
                d_scores.ptr,
                d_meta.ptr,
                d_surv_blk.ptr,
                d_surv_lo.ptr,
                d_surv_hi.ptr,
                d_sel_exact.ptr,
                d_sel_q8.ptr,
                n_blocks,
                1,
                0.0,
                true,
                true,
                true,
            )?;
            gpu.ctx.sync_compute()?;
            let ex_rg = download_i32(&gpu, &d_sel_exact, 512)?;
            let q8_red = download_i32(&gpu, &d_sel_q8, 512)?;
            assert_ne!(
                ex_rg, q8_red,
                "Gate 5 Red->Green: planted delta=0 MUST diverge from exact Top-512!"
            );

            // GREEN: restore delta_scale = 1.0 -> block 8000 survives & rescored -> 0-ULP EXACT!
            gpu.bench_qsa_q8_kernels_1567(
                d_q.ptr,
                d_ibk_vram.ptr,
                d_ibk_host.ptr,
                d_iq8.ptr,
                d_step_meta.ptr,
                d_scores.ptr,
                d_meta.ptr,
                d_surv_blk.ptr,
                d_surv_lo.ptr,
                d_surv_hi.ptr,
                d_sel_exact.ptr,
                d_sel_q8.ptr,
                n_blocks,
                1,
                1.0,
                false,
                false,
                true,
            )?;
            gpu.ctx.sync_compute()?;
            let q8_green = download_i32(&gpu, &d_sel_q8, 512)?;
            assert_eq!(
                ex_rg, q8_green,
                "Gate 5 Red->Green: delta=1.0 must restore 0-ULP exact!"
            );
            eprintln!("[#1567 ADVERSARIAL 64K] ties=0-ULP, all-equal=0-ULP(fallback), zeros=0-ULP, NaN/Inf=0-ULP(fallback), Red->Green(delta=0->1)=PASS!");
        }
    }

    // =========================================================================
    // PART 2: Live Qwen4-35B-A3B Engine Verification @ max_ctx=73728 (>64K)
    // =========================================================================
    if !san_only {
        drop(gpu);
        let mut gpu_long = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 73_728)?;
        gpu_long.init_slots(1)?;
        let (fp16_vram, q8_vram) = gpu_long.qsa_indexer_vram_bytes_1567();
        eprintln!(
            "[#1567 ENGINE max_ctx=73728] QSA Indexer GPU VRAM: fp16={fp16_vram} B, idx_q8={:.2} MiB (exact -37.5% vs FP16!)",
            q8_vram as f64 / 1048576.0
        );
        assert_eq!(
            fp16_vram, 0,
            "idx_block_k must be DEVICEMAP host-mapped at >=64K"
        );
        assert!(q8_vram > 0, "idx_q8 must be allocated in GPU VRAM at >=64K");

        // Build a non-periodic 66,048-token prompt (`16,512` blocks >= `16,384` threshold!) using
        // deterministic pseudo-random vocabulary tokens (avoiding degenerate 4,128x repetition)
        // and verify 100% 0-ULP live decode parity (`set_qsa_q8_enabled_1567(true)` vs `false`).
        let mut prompt = Vec::with_capacity(66_048);
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..66_048 {
            prng = prng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Common English/code BPE token IDs (`256..30000`, no special tokens)
            prompt.push(256 + ((prng >> 33) as u32 % 29_744));
        }

        // Prefill once (quantizes idx_q8 inline!), then decode 32 tokens with Q8=ON and Q8=OFF
        gpu_long.reset()?;
        gpu_long.set_qsa_q8_enabled_1567(true);
        let first_on = gpu_long.prefill_slot(0, &prompt)?;
        let mut toks_on = vec![first_on];
        let mut cur = first_on;
        let t_on0 = Instant::now();
        for _ in 0..31 {
            cur = gpu_long.forward_token(cur, false)?;
            toks_on.push(cur);
        }
        let dec_on_ms = t_on0.elapsed().as_secs_f64() * 1e3;
        let logits_on = gpu_long.read_logits()?;

        gpu_long.reset()?;
        gpu_long.set_qsa_q8_enabled_1567(false);
        let first_off = gpu_long.prefill_slot(0, &prompt)?;
        let mut toks_off = vec![first_off];
        cur = first_off;
        let t_off0 = Instant::now();
        for _ in 0..31 {
            cur = gpu_long.forward_token(cur, false)?;
            toks_off.push(cur);
        }
        let dec_off_ms = t_off0.elapsed().as_secs_f64() * 1e3;
        let logits_off = gpu_long.read_logits()?;

        assert_eq!(
            toks_on, toks_off,
            "Live 66K Qwen4-35B-A3B decode tokens A!=B!"
        );
        for i in 0..logits_on.len() {
            assert_eq!(
                logits_on[i].to_bits(),
                logits_off[i].to_bits(),
                "Live 66K Qwen4-35B-A3B final logits drift @{i}"
            );
        }
        eprintln!(
            "[#1567 LIVE QWEN4 66K E2E 32-tok] 100% 0-ULP tokens & all 248,320 logits EXACT! (decode Q8-ON={dec_on_ms:.2}ms vs Q8-OFF={dec_off_ms:.2}ms)"
        );
    }

    Ok(())
}
