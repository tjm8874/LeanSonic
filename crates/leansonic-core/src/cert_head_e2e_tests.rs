//! Cross-model Certified Head E2E benchmark & 0-ULP integration tests (`topDispatch`, `#499`).
use core::ffi::c_void;
use std::ffi::CString;
use std::sync::Arc;

use crate::certified_head::*;
use crate::cuda_ffi::{
    check_cu, f32_to_bf16_rn_scalar as f32_to_bf16_bits, CUfunction, CUmodule, CudaContextHandle,
    DeviceBuf,
};

/// Standalone `ABBA x 5` CUDA-Graph microbenchmark on real `Inkling-2` (`200,058 x 2,304`)
/// and `Qwen3.8` (`248,320 x 2,560`) LM Head shapes (`M = 1, 2, 5, 8, 9, 16`).
#[test]
#[ignore = "standalone GPU ABBAx5 LM head microbenchmark"]
fn bench_cert_head_standalone_abba5() {
    let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA init"));
    let mut rng = 0x3150_AABB_CCDD_EEFFu64;

    // Compile full `inkling2` and `qwen38` modules so we benchmark against the EXACT production kernels!
    let ink2_src = crate::inkling2_gpu::inline_inkling2_cuda(include_str!(
        "../../../kernels/inkling2_sm120.cu"
    ));
    let ink2_img = crate::cuda_ffi::compile_cuda_to_ptx_nvrtc(&ink2_src, "compute_120a")
        .expect("compile ink2");
    let mut m_ink2: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut m_ink2, ink2_img.as_ptr().cast()),
            "load ink2",
        )
        .unwrap();
    }
    let get_fn = |m: CUmodule, name: &str| -> CUfunction {
        let cs = CString::new(name).unwrap();
        let mut f: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, cs.as_ptr()), name).unwrap();
        }
        f
    };

    let run_abba5 = |name: &str,
                     g_base: &crate::cuda_ffi::CapturedGraphExec,
                     g_cert: &crate::cuda_ffi::CapturedGraphExec| {
        let iters = 40usize;
        for _ in 0..10 {
            g_base.replay().unwrap();
            g_cert.replay().unwrap();
        }
        ctx.sync_compute().unwrap();
        let time_graph = |g: &crate::cuda_ffi::CapturedGraphExec| -> f64 {
            ctx.sync_compute().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                g.replay().unwrap();
            }
            ctx.sync_compute().unwrap();
            (t0.elapsed().as_secs_f64() * 1e3) / (iters as f64)
        };
        let mut a_ms = Vec::with_capacity(10);
        let mut b_ms = Vec::with_capacity(10);
        for _ in 0..5 {
            let a1 = time_graph(g_base);
            let b1 = time_graph(g_cert);
            let b2 = time_graph(g_cert);
            let a2 = time_graph(g_base);
            a_ms.push(a1);
            a_ms.push(a2);
            b_ms.push(b1);
            b_ms.push(b2);
        }
        a_ms.sort_by(|x, y| x.total_cmp(y));
        b_ms.sort_by(|x, y| x.total_cmp(y));
        let med_a = 0.5 * (a_ms[4] + a_ms[5]);
        let med_b = 0.5 * (b_ms[4] + b_ms[5]);
        eprintln!(
            "[ABBAx5 Standalone] {name}: exact={med_a:.3} ms | cert_head={med_b:.3} ms | speedup={:.2}x",
            med_a / med_b
        );
    };

    // --- A. Inkling-2-Mini (`200,058 x 2,304`, Planar Q8_64 + softcap = 30.0) ---
    {
        let vocab = 200_058usize;
        let cols = 2304usize;
        let n64 = cols / 64;
        let max_m = 16usize;
        let mut w_codes = vec![0u8; vocab * cols];
        for (i, b) in w_codes.iter_mut().enumerate() {
            if i % 64 == 0 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
            *b = (((rng >> ((i & 7) * 8)) as i8).clamp(-80, 80)) as u8;
        }
        let w_sc = vec![0.0018f32; vocab * n64];
        let mut x_codes = vec![0u8; max_m * cols];
        let x_sc = vec![0.015f32; max_m * n64];
        for m in 0..max_m {
            let win = 1000 + m * 7777;
            for c in 0..cols {
                let wv = w_codes[win * cols + c] as i8;
                x_codes[m * cols + c] = wv.saturating_mul(1) as u8;
            }
        }
        let d_w = DeviceBuf::from_host_bytes(&ctx, &w_codes).unwrap();
        let d_wsc = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&w_sc)).unwrap();
        let d_x = DeviceBuf::from_host_bytes(&ctx, &x_codes).unwrap();
        let d_xsc = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_sc)).unwrap();
        let d_logits = DeviceBuf::alloc_zeroed(&ctx, max_m * vocab * 4).unwrap();
        let d_sync = DeviceBuf::alloc_zeroed(&ctx, 65536).unwrap();
        let d_out_a = DeviceBuf::alloc_zeroed(&ctx, max_m * 4).unwrap();
        let d_out_b = DeviceBuf::alloc_zeroed(&ctx, max_m * 4).unwrap();
        let d_pos = DeviceBuf::alloc_zeroed(&ctx, 16).unwrap();

        let f_gemv = get_fn(m_ink2, "ink2_q8_dp4a_gemv_c2304");
        let f_gemm_b8 = get_fn(m_ink2, "ink2_q8_gemm_c2304_r8_b8");
        let f_am1 = get_fn(m_ink2, "ink2_argmax_par_and_inc_pos");
        let f_amb = get_fn(m_ink2, "ink2_argmax_par_b");

        let mut ch = CertifiedHeadGpu::try_new(
            &ctx,
            m_ink2,
            CertHeadMode::Ink2PlanarQ8,
            d_w.ptr,
            d_wsc.ptr,
            0,
            None,
            vocab,
            cols,
            max_m,
            30.0,
            0,
            0,
        )
        .unwrap()
        .unwrap();
        ch.policy = CertHeadPolicy::ForceAllM;

        for &m in &[1usize, 5, 9] {
            let g_base = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                if m == 1 {
                    let (mut pw, mut pws, mut px, mut pxs, mut py) =
                        (d_w.ptr, d_wsc.ptr, d_x.ptr, d_xsc.ptr, d_logits.ptr);
                    let (mut r, mut c, mut sc) = (vocab as i32, cols as i32, 30.0f32);
                    let mut a: [*mut c_void; 8] = [
                        (&mut pw as *mut _) as _,
                        (&mut pws as *mut _) as _,
                        (&mut px as *mut _) as _,
                        (&mut pxs as *mut _) as _,
                        (&mut py as *mut _) as _,
                        (&mut r as *mut _) as _,
                        (&mut c as *mut _) as _,
                        (&mut sc as *mut _) as _,
                    ];
                    CertifiedHeadGpu::launch_raw(
                        &ctx,
                        s,
                        true,
                        f_gemv,
                        ((vocab as u32).div_ceil(16), 1),
                        256,
                        &mut a,
                        "ink2_gemv",
                    )?;
                    let (mut pl, mut pv, mut pi, mut pd, mut pt, mut pp) = (
                        d_logits.ptr,
                        d_sync.ptr + 2304,
                        d_sync.ptr + 2560,
                        d_sync.ptr + 2048,
                        d_out_a.ptr,
                        d_pos.ptr,
                    );
                    let mut am: [*mut c_void; 6] = [
                        (&mut pl as *mut _) as _,
                        (&mut pv as *mut _) as _,
                        (&mut pi as *mut _) as _,
                        (&mut pd as *mut _) as _,
                        (&mut pt as *mut _) as _,
                        (&mut pp as *mut _) as _,
                    ];
                    CertifiedHeadGpu::launch_raw(&ctx, s, true, f_am1, (32, 1), 256, &mut am, "am1")
                } else {
                    for off in (0..m).step_by(8) {
                        let sub = (m - off).min(8);
                        let (mut pw, mut pws, mut px, mut pxs, mut py) = (
                            d_w.ptr,
                            d_wsc.ptr,
                            d_x.ptr + (off * cols) as u64,
                            d_xsc.ptr + (off * n64 * 4) as u64,
                            d_logits.ptr + (off * vocab * 4) as u64,
                        );
                        let (mut r, mut bi, mut ys, mut sc) =
                            (vocab as i32, sub as i32, vocab as i32, 30.0f32);
                        let mut a: [*mut c_void; 9] = [
                            (&mut pw as *mut _) as _,
                            (&mut pws as *mut _) as _,
                            (&mut px as *mut _) as _,
                            (&mut pxs as *mut _) as _,
                            (&mut py as *mut _) as _,
                            (&mut r as *mut _) as _,
                            (&mut bi as *mut _) as _,
                            (&mut ys as *mut _) as _,
                            (&mut sc as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_gemm_b8,
                            (1320, 1),
                            256,
                            &mut a,
                            "ink2_gemm_b8",
                        )?;
                    }
                    let (mut pl, mut pv, mut pi, mut pd, mut pt) = (
                        d_logits.ptr,
                        d_sync.ptr + 4352,
                        d_sync.ptr + 12544,
                        d_sync.ptr + 4096,
                        d_out_a.ptr,
                    );
                    let mut am: [*mut c_void; 5] = [
                        (&mut pl as *mut _) as _,
                        (&mut pv as *mut _) as _,
                        (&mut pi as *mut _) as _,
                        (&mut pd as *mut _) as _,
                        (&mut pt as *mut _) as _,
                    ];
                    CertifiedHeadGpu::launch_raw(
                        &ctx,
                        s,
                        true,
                        f_amb,
                        (32, m as u32),
                        256,
                        &mut am,
                        "amb",
                    )
                }
            })
            .unwrap();

            let g_cert = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                ch.enqueue_greedy(
                    &ctx,
                    s,
                    true,
                    d_w.ptr,
                    d_wsc.ptr,
                    0,
                    d_x.ptr,
                    d_xsc.ptr,
                    m,
                    d_out_b.ptr,
                    if m == 1 { d_pos.ptr } else { 0 },
                    if m == 1 { 1 } else { 0 },
                )
            })
            .unwrap();

            run_abba5(
                &format!("Inkling2-Q8(V=200058,D=2304,M={m})"),
                &g_base,
                &g_cert,
            );
            let cnts = ch.read_last_suspect_counts(&ctx, m).unwrap();
            let (mut ha, mut hb) = (vec![0i32; m], vec![0i32; m]);
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(ha.as_mut_ptr().cast(), d_out_a.ptr, m * 4),
                    "ha",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(hb.as_mut_ptr().cast(), d_out_b.ptr, m * 4),
                    "hb",
                )
                .unwrap();
            }
            eprintln!("  -> suspects={cnts:?}, 0-ULP match={}", ha == hb);
            assert_eq!(ha, hb, "Ink2 benchmark 0-ULP mismatch at M={m}");
        }
    }

    // --- B. Qwen3.8-Flash-Next (`248,320 x 2,560`, Q8_32 & Q4_32) ---
    {
        let hdr = include_str!("../../../kernels/include/leansonic_verified.cuh")
            .replace("#include <stdint.h>", "");
        let q38_raw = include_str!("../../../kernels/qwen38_sm120.cu")
            .replace("#include \"include/leansonic_verified.cuh\"", &hdr);
        let q38_in1 = format!(
            "{}\n{}\n{}",
            include_str!("../../../kernels/qwen38_prefill_sm120.cu"),
            include_str!("../../../kernels/qwen38_qsa_sm120.cu"),
            include_str!("../../../kernels/qwen38_gdn_wy_sm120.cu"),
        );
        let q38_src = crate::common_cuda::inline_common_cuda(&inline_cuda(&q38_raw.replace(
            "#ifndef __CUDACC_RTC__\n#include \"qwen38_prefill_sm120.cu\"\n#include \"qwen38_qsa_sm120.cu\"\n#include \"qwen38_gdn_wy_sm120.cu\"\n#endif",
            &q38_in1,
        )));
        let q38_img = crate::cuda_ffi::compile_cuda_to_ptx_nvrtc(&q38_src, "compute_120a")
            .expect("compile q38");
        let mut m_q38: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut m_q38, q38_img.as_ptr().cast()),
                "load q38",
            )
            .unwrap();
        }

        let vocab = 248_320usize;
        let cols = 2560usize;
        let n_groups = cols / 32;
        let max_m = 16usize;

        // B1: Qwen3.8 Dense Q8 (`248,320 x 2,560`)
        {
            let mut w_codes = vec![0u8; vocab * cols];
            for (i, b) in w_codes.iter_mut().enumerate() {
                if i % 64 == 0 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                }
                *b = (((rng >> ((i & 7) * 8)) as i8).clamp(-80, 80)) as u8;
            }
            let sc_u16 = vec![f32_to_bf16_bits(0.0016); vocab * n_groups];
            let sc_bytes: Vec<u8> = sc_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let mut x_f32 = vec![0.0f32; max_m * cols];
            for m in 0..max_m {
                let win = 500 + m * 9999;
                for c in 0..cols {
                    x_f32[m * cols + c] = (w_codes[win * cols + c] as i8 as f32) * 0.012;
                }
            }
            let d_w = DeviceBuf::from_host_bytes(&ctx, &w_codes).unwrap();
            let d_sc = DeviceBuf::from_host_bytes(&ctx, &sc_bytes).unwrap();
            let d_x = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_f32)).unwrap();
            let d_logits = DeviceBuf::alloc_zeroed(&ctx, max_m * vocab * 4).unwrap();
            let d_out_a = DeviceBuf::alloc_zeroed(&ctx, max_m * 4).unwrap();
            let d_out_b = DeviceBuf::alloc_zeroed(&ctx, max_m * 4).unwrap();
            let d_pos = DeviceBuf::alloc_zeroed(&ctx, 16).unwrap();

            let f_q8_1 = get_fn(m_q38, "q38_dense_q8_gemv");
            let f_q8_b4 = get_fn(m_q38, "q38_dense_q8_gemm_b4");
            let f_am1 = get_fn(m_q38, "q38_argmax_fast");
            let f_amb = get_fn(m_q38, "q38_argmax_fast_batch");

            let mut ch = CertifiedHeadGpu::try_new(
                &ctx,
                m_q38,
                CertHeadMode::Qwen38Q8,
                d_w.ptr,
                d_sc.ptr,
                0,
                None,
                vocab,
                cols,
                max_m,
                0.0,
                0,
                0,
            )
            .unwrap()
            .unwrap();
            ch.policy = CertHeadPolicy::ForceAllM;

            for &m in &[1usize, 4, 8, 16] {
                let g_base = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                    let (mut pw, mut psc, mut px, mut py) =
                        (d_w.ptr, d_sc.ptr, d_x.ptr, d_logits.ptr);
                    let (mut r, mut c, mut bc) = (vocab as i32, cols as i32, m as i32);
                    if m == 1 {
                        let mut a: [*mut c_void; 6] = [
                            (&mut pw as *mut _) as _,
                            (&mut psc as *mut _) as _,
                            (&mut px as *mut _) as _,
                            (&mut py as *mut _) as _,
                            (&mut r as *mut _) as _,
                            (&mut c as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_q8_1,
                            ((vocab as u32).div_ceil(8), 1),
                            256,
                            &mut a,
                            "q8_1",
                        )?;
                        let (mut pl, mut po, mut pp) = (d_logits.ptr, d_out_a.ptr, d_pos.ptr);
                        let mut am: [*mut c_void; 3] = [
                            (&mut pl as *mut _) as _,
                            (&mut po as *mut _) as _,
                            (&mut pp as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_am1,
                            (1, 1),
                            1024,
                            &mut am,
                            "am1",
                        )
                    } else {
                        let mut a: [*mut c_void; 7] = [
                            (&mut pw as *mut _) as _,
                            (&mut psc as *mut _) as _,
                            (&mut px as *mut _) as _,
                            (&mut py as *mut _) as _,
                            (&mut r as *mut _) as _,
                            (&mut c as *mut _) as _,
                            (&mut bc as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_q8_b4,
                            ((vocab as u32).div_ceil(8), (m as u32).div_ceil(4)),
                            256,
                            &mut a,
                            "q8_b4",
                        )?;
                        let (mut pl, mut po, mut pp) = (d_logits.ptr, d_out_a.ptr, d_pos.ptr);
                        let mut am: [*mut c_void; 4] = [
                            (&mut pl as *mut _) as _,
                            (&mut po as *mut _) as _,
                            (&mut pp as *mut _) as _,
                            (&mut bc as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_amb,
                            (m as u32, 1),
                            1024,
                            &mut am,
                            "amb",
                        )
                    }
                })
                .unwrap();

                let g_cert = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                    ch.enqueue_greedy(
                        &ctx,
                        s,
                        true,
                        d_w.ptr,
                        d_sc.ptr,
                        0,
                        d_x.ptr,
                        0,
                        m,
                        d_out_b.ptr,
                        d_pos.ptr,
                        m as i32,
                    )
                })
                .unwrap();

                run_abba5(
                    &format!("Qwen38-DenseQ8(V=248320,D=2560,M={m})"),
                    &g_base,
                    &g_cert,
                );
                let cnts = ch.read_last_suspect_counts(&ctx, m).unwrap();
                let (mut ha, mut hb) = (vec![0i32; m], vec![0i32; m]);
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(ha.as_mut_ptr().cast(), d_out_a.ptr, m * 4),
                        "ha",
                    )
                    .unwrap();
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(hb.as_mut_ptr().cast(), d_out_b.ptr, m * 4),
                        "hb",
                    )
                    .unwrap();
                }
                eprintln!("  -> suspects={cnts:?}, 0-ULP match={}", ha == hb);
                assert_eq!(ha, hb, "Qwen38 Q8 benchmark 0-ULP mismatch at M={m}");
            }
        }

        // B2: Qwen3.8 Q4 (`248,320 x 2,560`, M = 2, 4, 8, 16 Speculative Verify)
        {
            let mut w_bytes = vec![0u8; vocab * n_groups * 16];
            for (i, b) in w_bytes.iter_mut().enumerate() {
                if i % 64 == 0 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                }
                *b = ((rng >> ((i & 7) * 8)) & 0xFF) as u8;
            }
            let sc_u16 = vec![f32_to_bf16_bits(0.015); vocab * n_groups];
            let bi_u16 = vec![f32_to_bf16_bits(-7.5 * 0.015); vocab * n_groups];
            let sc_bytes: Vec<u8> = sc_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let bi_bytes: Vec<u8> = bi_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let mut x_f32 = vec![0.0f32; max_m * cols];
            for m in 0..max_m {
                let win = 300 + m * 12345;
                for g in 0..n_groups {
                    let base = (win * n_groups + g) * 16;
                    for k in 0..8 {
                        let lo = w_bytes[base + k];
                        let hi = w_bytes[base + 8 + k];
                        let n0 = ((lo & 0xF) as f32) - 7.5;
                        let n1 = ((lo >> 4) as f32) - 7.5;
                        let n2 = ((hi & 0xF) as f32) - 7.5;
                        let n3 = ((hi >> 4) as f32) - 7.5;
                        x_f32[m * cols + g * 32 + 2 * k] = n0 * 0.14;
                        x_f32[m * cols + g * 32 + 2 * k + 1] = n1 * 0.14;
                        x_f32[m * cols + g * 32 + 16 + 2 * k] = n2 * 0.14;
                        x_f32[m * cols + g * 32 + 16 + 2 * k + 1] = n3 * 0.14;
                    }
                }
            }
            let d_w = DeviceBuf::from_host_bytes(&ctx, &w_bytes).unwrap();
            let d_sc = DeviceBuf::from_host_bytes(&ctx, &sc_bytes).unwrap();
            let d_bi = DeviceBuf::from_host_bytes(&ctx, &bi_bytes).unwrap();
            let d_x = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_f32)).unwrap();
            let d_logits = DeviceBuf::alloc_zeroed(&ctx, max_m * vocab * 4).unwrap();
            let d_out_a = DeviceBuf::alloc_zeroed(&ctx, max_m * 4).unwrap();
            let d_out_b = DeviceBuf::alloc_zeroed(&ctx, max_m * 4).unwrap();
            let d_pos = DeviceBuf::alloc_zeroed(&ctx, 16).unwrap();

            let f_b2 = get_fn(m_q38, "q38_q4_gemv_2560_b2");
            let f_b4 = get_fn(m_q38, "q38_q4_gemv_2560_b4");
            let f_b8 = get_fn(m_q38, "q38_q4_gemm_b8");
            let f_amb = get_fn(m_q38, "q38_argmax_fast_batch");

            let mut ch = CertifiedHeadGpu::try_new(
                &ctx,
                m_q38,
                CertHeadMode::Qwen38Q4,
                d_w.ptr,
                d_sc.ptr,
                d_bi.ptr,
                None,
                vocab,
                cols,
                max_m,
                0.0,
                0,
                0,
            )
            .unwrap()
            .unwrap();
            ch.policy = CertHeadPolicy::ForceAllM;

            for &m in &[2usize, 4, 8, 16] {
                let g_base = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                    let (mut pw, mut psc, mut pbi, mut px, mut py) =
                        (d_w.ptr, d_sc.ptr, d_bi.ptr, d_x.ptr, d_logits.ptr);
                    let (mut r, mut c, mut bc, mut mode0) =
                        (vocab as i32, cols as i32, m as i32, 0i32);
                    if m == 2 {
                        let mut a: [*mut c_void; 8] = [
                            (&mut pw as *mut _) as _,
                            (&mut psc as *mut _) as _,
                            (&mut pbi as *mut _) as _,
                            (&mut px as *mut _) as _,
                            (&mut py as *mut _) as _,
                            (&mut r as *mut _) as _,
                            (&mut bc as *mut _) as _,
                            (&mut mode0 as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_b2,
                            ((vocab as u32).div_ceil(32), 1),
                            512,
                            &mut a,
                            "q4_b2",
                        )?;
                    } else if m <= 4 {
                        let mut a: [*mut c_void; 8] = [
                            (&mut pw as *mut _) as _,
                            (&mut psc as *mut _) as _,
                            (&mut pbi as *mut _) as _,
                            (&mut px as *mut _) as _,
                            (&mut py as *mut _) as _,
                            (&mut r as *mut _) as _,
                            (&mut bc as *mut _) as _,
                            (&mut mode0 as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_b4,
                            ((vocab as u32).div_ceil(32), 1),
                            512,
                            &mut a,
                            "q4_b4",
                        )?;
                    } else {
                        let mut a: [*mut c_void; 9] = [
                            (&mut pw as *mut _) as _,
                            (&mut psc as *mut _) as _,
                            (&mut pbi as *mut _) as _,
                            (&mut px as *mut _) as _,
                            (&mut py as *mut _) as _,
                            (&mut r as *mut _) as _,
                            (&mut c as *mut _) as _,
                            (&mut bc as *mut _) as _,
                            (&mut mode0 as *mut _) as _,
                        ];
                        CertifiedHeadGpu::launch_raw(
                            &ctx,
                            s,
                            true,
                            f_b8,
                            ((vocab as u32).div_ceil(32), (m as u32).div_ceil(8)),
                            512,
                            &mut a,
                            "q4_b8",
                        )?;
                    }
                    let (mut pl, mut po, mut pp) = (d_logits.ptr, d_out_a.ptr, d_pos.ptr);
                    let mut am: [*mut c_void; 4] = [
                        (&mut pl as *mut _) as _,
                        (&mut po as *mut _) as _,
                        (&mut pp as *mut _) as _,
                        (&mut bc as *mut _) as _,
                    ];
                    CertifiedHeadGpu::launch_raw(
                        &ctx,
                        s,
                        true,
                        f_amb,
                        (m as u32, 1),
                        1024,
                        &mut am,
                        "amb",
                    )
                })
                .unwrap();

                let g_cert = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                    ch.enqueue_greedy(
                        &ctx,
                        s,
                        true,
                        d_w.ptr,
                        d_sc.ptr,
                        d_bi.ptr,
                        d_x.ptr,
                        0,
                        m,
                        d_out_b.ptr,
                        d_pos.ptr,
                        m as i32,
                    )
                })
                .unwrap();

                run_abba5(
                    &format!("Qwen38-Q4(V=248320,D=2560,M={m})"),
                    &g_base,
                    &g_cert,
                );
                let cnts = ch.read_last_suspect_counts(&ctx, m).unwrap();
                let (mut ha, mut hb) = (vec![0i32; m], vec![0i32; m]);
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(ha.as_mut_ptr().cast(), d_out_a.ptr, m * 4),
                        "ha",
                    )
                    .unwrap();
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(hb.as_mut_ptr().cast(), d_out_b.ptr, m * 4),
                        "hb",
                    )
                    .unwrap();
                }
                eprintln!("  -> suspects={cnts:?}, 0-ULP match={}", ha == hb);
                assert_eq!(ha, hb, "Qwen38 Q4 benchmark 0-ULP mismatch at M={m}");
            }
        }
    }
}

/// Same-session interleaved `ABBA x 5` E2E Decode & Speculative Verify benchmark + `0-ULP`
/// greedy token-ID parity gate on real `Inkling-2-Mini` and `Qwen3.8-Flash-Next` weights.
#[test]
#[ignore = "real-model E2E ABBAx5 + 0-ULP parity gate (set LEANSONIC_BENCH_INK2_DIR / LEANSONIC_BENCH_Q38_DIR)"]
fn e2e_real_models_cert_head_abba5_and_0ulp() {
    let gen_tokens = 192usize;

    if let Ok(ink_dir) = std::env::var("LEANSONIC_BENCH_INK2_DIR") {
        let dir = std::path::Path::new(&ink_dir);
        let tok = crate::tiktoken::TiktokenBpe::from_model_dir(dir).expect("load tiktoken");
        let prompt = tok.format_inkling2_chat(
            "Implement a clean iterative merge sort in Rust with unit tests and explain its worst-case time and space complexity.",
            "none",
        );

        for &(label, spec_k) in &[
            ("Inkling2-Solo(spec=0)", 0usize),
            ("Inkling2-DFlash2(spec=7)", 7usize),
        ] {
            let mut eng = crate::inkling2_gpu::Inkling2GpuEngine::load_for_prompt(
                dir,
                4096,
                true,
                spec_k,
                prompt.len(),
            )
            .expect("load Inkling2GpuEngine");
            assert!(
                eng.cert_head_active(),
                "Expected CertifiedHeadGpu active on resident Inkling-2-Mini"
            );
            let cand_pol = if eng.unembed_is_vram() {
                CertHeadPolicy::Auto
            } else {
                CertHeadPolicy::Tiered
            };

            let mut run_once = |pol: CertHeadPolicy| -> (Vec<u32>, f64) {
                eng.set_cert_head_policy(pol).unwrap();
                if pol == CertHeadPolicy::Off {
                    assert!(
                        eng.unembed_is_vram(),
                        "{label}: Baseline Off arm must hold unembed_q8 in GDDR7 VRAM"
                    );
                }
                eng.reset().unwrap();
                let (first, _) = eng.prefill_tokens(&prompt).unwrap();
                let t0 = std::time::Instant::now();
                let (gen, _) = eng
                    .generate_greedy_tokens(first, gen_tokens, None, &prompt, |_| {})
                    .unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let tok_s = (gen.len() as f64) / dt;
                (gen, tok_s)
            };

            // Warmup + `0-ULP` exact token sequence verification:
            let (ids_a0, _) = run_once(CertHeadPolicy::Off);
            let (ids_b0, _) = run_once(cand_pol);
            assert_eq!(ids_a0, ids_b0, "{label}: 0-ULP greedy token mismatch!");

            let mut cycles = Vec::with_capacity(5);
            let mut a_all = Vec::with_capacity(10);
            let mut b_all = Vec::with_capacity(10);
            for c in 0..5 {
                let (ga1, a1) = run_once(CertHeadPolicy::Off);
                let (gb1, b1) = run_once(cand_pol);
                let (gb2, b2) = run_once(cand_pol);
                let (ga2, a2) = run_once(CertHeadPolicy::Off);
                assert_eq!(ga1, ids_a0, "{label} cycle {c} A1 mismatch");
                assert_eq!(gb1, ids_a0, "{label} cycle {c} B1 mismatch");
                assert_eq!(gb2, ids_a0, "{label} cycle {c} B2 mismatch");
                assert_eq!(ga2, ids_a0, "{label} cycle {c} A2 mismatch");
                cycles.push(format!("{a1:.2},{b1:.2},{b2:.2},{a2:.2}"));
                a_all.extend([a1, a2]);
                b_all.extend([b1, b2]);
            }
            a_all.sort_by(|x, y| x.total_cmp(y));
            b_all.sort_by(|x, y| x.total_cmp(y));
            let med_a = 0.5 * (a_all[4] + a_all[5]);
            let med_b = 0.5 * (b_all[4] + b_all[5]);
            eprintln!(
                "[E2E ABBAx5] {label}: exact={med_a:.2} tok/s | cert_head={med_b:.2} tok/s | gain={:+.2}% | 0-ULP=PASS ({} toks) | cycles={}",
                (med_b / med_a - 1.0) * 100.0,
                ids_a0.len(),
                cycles.join(";")
            );
        }
    }

    if let Ok(q38_dir) = std::env::var("LEANSONIC_BENCH_Q38_DIR") {
        let dir = std::path::Path::new(&q38_dir);
        let tok = crate::qwen_bpe::QwenBpeTokenizer::load_from_file(dir.join("tokenizer.json"))
            .expect("load qwen bpe");
        let prompt = tok.encode_chat_prompt(
            "Implement a clean iterative merge sort in Rust with unit tests and explain its worst-case time and space complexity.",
            "none",
        );

        let mut eng = crate::qwen38_gpu::Qwen38GpuEngine::load_from_dir_with_opts(dir, 4096, true)
            .expect("load Qwen38GpuEngine");
        assert!(
            eng.cert_head_active(),
            "Expected CertifiedHeadGpu active on resident Qwen3.8-Flash-Next (pass LEANSONIC_CERT_HEAD=1 on 72 GB GPUs)"
        );
        let mut mtp = crate::qwen38_mtp::Qwen38MtpDrafter::load_for_engine(&eng)
            .expect("load Qwen38MtpDrafter");

        for &(label, use_auto) in &[("Qwen38-SpecK5(M=6)", false), ("Qwen38-SpecAuto", true)] {
            let mut run_once = |pol: CertHeadPolicy| -> (Vec<u32>, f64, f64, f64) {
                eng.set_cert_head_policy(pol).unwrap();
                eng.reset().unwrap();
                mtp.reset();
                let refs = crate::qwen38_mtp::Qwen38MtpDrafter::target_q4_refs(&eng);
                let (first, draft, _) =
                    crate::qwen38_mtp::spec_prefill_prompt(&mut eng, &mut mtp, refs, &prompt, true)
                        .unwrap();
                crate::qwen38_mtp::spec_reserve_verify(
                    &mut eng,
                    if use_auto { 7 } else { 5 },
                    use_auto,
                )
                .unwrap();
                assert!(
                    eng.verify_rows_in_vram(),
                    "All 36 GDN verify checkpoints must stay 100% in VRAM!"
                );
                let mut stats = crate::qwen38_mtp::SpecStats::default();
                let t0 = std::time::Instant::now();
                let gen = if use_auto {
                    crate::qwen38_mtp::spec_decode_tokens_auto(
                        &mut eng,
                        &mut mtp,
                        refs,
                        &prompt,
                        first,
                        draft,
                        gen_tokens,
                        7,
                        &[],
                        &mut stats,
                        |_| {},
                    )
                    .unwrap()
                } else {
                    crate::qwen38_mtp::spec_decode_tokens(
                        &mut eng,
                        &mut mtp,
                        refs,
                        first,
                        draft,
                        gen_tokens,
                        5,
                        &[],
                        &mut stats,
                        |_| {},
                    )
                    .unwrap()
                };
                let dt = t0.elapsed().as_secs_f64();
                let tok_s = (gen.len() as f64) / dt;
                let ms_win = if stats.cycles > 0 {
                    (dt * 1e3) / (stats.cycles as f64)
                } else {
                    0.0
                };
                let acc_win = if stats.cycles > 0 {
                    ((stats.accepted + stats.cycles) as f64) / (stats.cycles as f64)
                } else {
                    1.0
                };
                (gen, tok_s, ms_win, acc_win)
            };

            let (ids_a0, _, _, _) = run_once(CertHeadPolicy::Off);
            let (ids_b0, _, _, _) = run_once(CertHeadPolicy::Auto);
            assert_eq!(ids_a0, ids_b0, "{label}: 0-ULP greedy token mismatch!");

            let mut cycles = Vec::with_capacity(5);
            let mut a_all = Vec::with_capacity(10);
            let mut b_all = Vec::with_capacity(10);
            let (mut msw_a, mut msw_b, mut aw_a, mut aw_b) = (0.0, 0.0, 0.0, 0.0);
            for c in 0..5 {
                let (ga1, a1, ma1, aa1) = run_once(CertHeadPolicy::Off);
                let (gb1, b1, mb1, ab1) = run_once(CertHeadPolicy::Auto);
                let (gb2, b2, mb2, ab2) = run_once(CertHeadPolicy::Auto);
                let (ga2, a2, ma2, aa2) = run_once(CertHeadPolicy::Off);
                assert_eq!(ga1, ids_a0, "{label} cycle {c} A1 mismatch");
                assert_eq!(gb1, ids_a0, "{label} cycle {c} B1 mismatch");
                assert_eq!(gb2, ids_a0, "{label} cycle {c} B2 mismatch");
                assert_eq!(ga2, ids_a0, "{label} cycle {c} A2 mismatch");
                cycles.push(format!("{a1:.2},{b1:.2},{b2:.2},{a2:.2}"));
                a_all.extend([a1, a2]);
                b_all.extend([b1, b2]);
                msw_a += 0.5 * (ma1 + ma2);
                msw_b += 0.5 * (mb1 + mb2);
                aw_a += 0.5 * (aa1 + aa2);
                aw_b += 0.5 * (ab1 + ab2);
            }
            a_all.sort_by(|x, y| x.total_cmp(y));
            b_all.sort_by(|x, y| x.total_cmp(y));
            let med_a = 0.5 * (a_all[4] + a_all[5]);
            let med_b = 0.5 * (b_all[4] + b_all[5]);
            eprintln!(
                "[E2E ABBAx5] {label}: exact={med_a:.2} tok/s ({:.2} ms/win, {:.3} tok/win) | cert_head={med_b:.2} tok/s ({:.2} ms/win, {:.3} tok/win) | gain={:+.2}% | 0-ULP=PASS ({} toks) | cycles={}",
                msw_a / 5.0,
                aw_a / 5.0,
                msw_b / 5.0,
                aw_b / 5.0,
                (med_b / med_a - 1.0) * 100.0,
                ids_a0.len(),
                cycles.join(";")
            );
        }
    }
}
