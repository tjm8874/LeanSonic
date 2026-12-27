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
                unsafe {
                    (ctx.api.cuMemsetD8Async)(d_got.ptr, 0xFF, 512 * 4 * 2, ctx.compute_stream)
                },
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
            unsafe { (ctx.api.cuMemsetD8Async)(d_got.ptr, 0xFF, 512 * 8, ctx.compute_stream) },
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
