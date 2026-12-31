use super::*;

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::bounded_kv_merge::{attention_with_slot_bias_f64_ref, BoundedMergeCpuRef};
    use crate::cuda_ffi::{compile_cuda_to_ptx_nvrtc, CUmodule};
    use crate::inkling2_gpu::{inline_inkling2_cuda, CUDA_KERNEL_SRC};

    fn load_ink2_module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
        let src = inline_inkling2_cuda(CUDA_KERNEL_SRC);
        let arch = match ctx.compute_capability() {
            Some((12, 1)) => "sm_121a",
            _ => "sm_120a",
        };
        let ptx = compile_cuda_to_ptx_nvrtc(&src, arch)?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(ink2_bkv_test)",
            )?;
        }
        Ok(module)
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x7F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        let round = (frac + 0x1000) >> 13;
        if round >= 0x400 {
            sign | (((new_exp + 1) as u16) << 10)
        } else {
            sign | ((new_exp as u16) << 10) | (round as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let frac = (h & 0x03FF) as u32;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let val = (frac as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
        }
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (frac << 13))
    }

    /// Gate 3 + Gate 5 Blackwell GPU Differential Parity & Pure-NoPE Invariance for Inkling-2-Mini (`#871`).
    #[test]
    #[ignore]
    fn ink2_bounded_kv_slot_bias_diff_and_memcheck_871() {
        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let module = load_ink2_module(&ctx).expect("load ink2 module");
        let fns = Ink2BoundedKvFns::try_load(&ctx, module).expect("load ink2_bkv_* fns");

        let frame = BoundedMergeFrame {
            sinks: 8,
            summary_slots: 32,
            recent_window: 16,
            headroom: 16,
        };
        let cap = frame.capacity();
        let mut cpu = BoundedMergeCpuRef::new(frame, 8, 128, 0);
        let mut k_f16 = vec![0u16; cap * 8 * 128];
        let mut v_f16 = vec![0u16; cap * 8 * 128];
        for t in 0..cap {
            let mut k_row = vec![0.0f32; 8 * 128];
            let mut v_row = vec![0.0f32; 8 * 128];
            for h in 0..8 {
                for d in 0..128 {
                    let kv = (((t * 11 + h * 23 + d * 5) % 89) as f32 - 44.0) * 0.02;
                    let vv = (((t * 17 + h * 13 + d * 9) % 79) as f32 - 39.0) * 0.02;
                    let kh = f32_to_f16_bits(kv);
                    let vh = f32_to_f16_bits(vv);
                    k_f16[(t * 8 + h) * 128 + d] = kh;
                    v_f16[(t * 8 + h) * 128 + d] = vh;
                    k_row[h * 128 + d] = f16_bits_to_f32(kh);
                    v_row[h * 128 + d] = f16_bits_to_f32(vh);
                }
            }
            cpu.append_token(&k_row, &v_row, &[]);
        }

        let d_k = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2)
        })
        .unwrap();
        let d_v = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2)
        })
        .unwrap();
        let ones = vec![1.0f32; cap * 8];
        let d_sw = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 4)
        })
        .unwrap();
        let d_sb = DeviceBuf::alloc_zeroed(&ctx, cap * 8 * 4).unwrap();
        let d_sum_u = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.summary_slots * 128 * 4).unwrap();
        let d_best_j = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.headroom * 4).unwrap();
        let d_stg_k = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.recent_window * 128 * 4).unwrap();
        let d_stg_v = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.recent_window * 128 * 4).unwrap();

        let launch = |f: CUfunction, gx: u32, gy: u32, bx: u32, args: &mut [*mut c_void]| unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f,
                    gx,
                    gy,
                    1,
                    bx,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch ink2 bkv test",
            )
            .unwrap();
        };

        let mut kc = d_k.ptr;
        let mut vc = d_v.ptr;
        let mut ks = 0u64;
        let mut vs = 0u64;
        let mut sw = d_sw.ptr;
        let mut sb = d_sb.ptr;
        let mut sum_u = d_sum_u.ptr;
        let mut bj = d_best_j.ptr;
        let mut sk = d_stg_k.ptr;
        let mut sv = d_stg_v.ptr;
        let mut s_i = frame.sinks as i32;
        let mut m_i = frame.summary_slots as i32;
        let mut w_i = frame.recent_window as i32;
        let mut h_i = frame.headroom as i32;

        let mut a1: [*mut c_void; 5] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut sum_u as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
        ];
        launch(
            fns.prep_summary_fp32,
            8,
            frame.summary_slots as u32,
            128,
            &mut a1,
        );

        let mut a2: [*mut c_void; 7] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut sum_u as *mut _) as *mut c_void,
            (&mut bj as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
        ];
        launch(
            fns.assign_cosine,
            8,
            (frame.headroom as u32).div_ceil(8),
            256,
            &mut a2,
        );

        let mut a3: [*mut c_void; 10] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sw as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut bj as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
        ];
        launch(fns.apply_merge, 8, frame.summary_slots as u32, 128, &mut a3);

        let mut a4: [*mut c_void; 10] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sk as *mut _) as *mut c_void,
            (&mut sv as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut w_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
        ];
        launch(fns.shift_stage, 8, frame.recent_window as u32, 128, &mut a4);

        let mut a5: [*mut c_void; 11] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sw as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut sk as *mut _) as *mut c_void,
            (&mut sv as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut w_i as *mut _) as *mut c_void,
        ];
        launch(
            fns.shift_commit,
            8,
            frame.recent_window as u32,
            128,
            &mut a5,
        );
        ctx.sync_compute().unwrap();

        assert_eq!(cpu.compactions, 1);
        assert_eq!(cpu.eff_pos, frame.post_compact_occ());
        let mut gpu_sw = vec![0.0f32; cap * 8];
        let mut gpu_sb = vec![0.0f32; cap * 8];
        d_sw.copy_to_host_f32(&mut gpu_sw).unwrap();
        d_sb.copy_to_host_f32(&mut gpu_sb).unwrap();

        let expected_sum = (frame.summary_slots + frame.headroom) as f64;
        for hkv in 0..8 {
            let sum_w: f64 = (0..frame.summary_slots)
                .map(|j| gpu_sw[(frame.sinks + j) * 8 + hkv] as f64)
                .sum();
            assert!((sum_w - expected_sum).abs() < 1e-5);
        }

        // Verify ALL 128 dims (100% pure NoPE!) are bit-exact preserved on window shift!
        let mut gpu_k_after = vec![0u16; cap * 8 * 128];
        let mut gpu_v_after = vec![0u16; cap * 8 * 128];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    gpu_k_after.as_mut_ptr().cast(),
                    d_k.ptr,
                    gpu_k_after.len() * 2,
                ),
                "DtoH(ink2_k_after)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    gpu_v_after.as_mut_ptr().cast(),
                    d_v.ptr,
                    gpu_v_after.len() * 2,
                ),
                "DtoH(ink2_v_after)",
            )
            .unwrap();
        }
        for i in 0..frame.recent_window {
            let src = frame.sinks + frame.summary_slots + frame.headroom + i;
            let dst = frame.sinks + frame.summary_slots + i;
            for hkv in 0..8 {
                for d in 0..128 {
                    assert_eq!(
                        gpu_k_after[(dst * 8 + hkv) * 128 + d],
                        k_f16[(src * 8 + hkv) * 128 + d],
                        "Inkling-2 pure NoPE dim {d} modified!"
                    );
                }
            }
        }

        // Gate 3: Differential parity of `ink2_gqa_rel_sink_attn_bias_b` (with zero rel_proj & -1e20 sink) vs f64 oracle!
        let eff_len = frame.post_compact_occ();
        let stride = 24 * 128 + 24 * 16 + 24 * 128 + 24;
        let mut qrgs = vec![0.0f32; stride];
        let mut q_only = vec![0.0f32; 24 * 128];
        for i in 0..24 * 128 {
            let v = (((i * 19 + 3) % 71) as f32 - 35.0) * 0.025;
            qrgs[i] = v;
            q_only[i] = v;
        }
        // Gate = 0.0 -> sigmoid(0.0) = 0.5; Sinks = -1e20 -> zero sink mass
        for h in 0..24 {
            qrgs[24 * 128 + 24 * 16 + 24 * 128 + h] = -1e20f32;
        }
        let d_qrgs = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(qrgs.as_ptr().cast::<u8>(), qrgs.len() * 4)
        })
        .unwrap();
        let d_rel = DeviceBuf::alloc_zeroed(&ctx, 16 * 512 * 4).unwrap();
        let pos_v = (eff_len - 1) as i32;
        let d_pos = DeviceBuf::from_host_bytes(&ctx, &pos_v.to_le_bytes()).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 24 * 128 * 4).unwrap();

        let mut pqrgs = d_qrgs.ptr;
        let mut qstride = stride as i32;
        let mut prp = d_rel.ptr;
        let mut ppos = d_pos.ptr;
        let mut bi = 1i32;
        let mut pout = d_out.ptr;
        let mut a_attn: [*mut c_void; 11] = [
            (&mut pqrgs as *mut _) as *mut c_void,
            (&mut qstride as *mut _) as *mut c_void,
            (&mut prp as *mut _) as *mut c_void,
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut ppos as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
            (&mut pout as *mut _) as *mut c_void,
        ];
        launch(fns.gqa_rel_sink_attn_bias_b, 24, 1, 256, &mut a_attn);
        ctx.sync_compute().unwrap();

        let mut gpu_out = vec![0.0f32; 24 * 128];
        d_out.copy_to_host_f32(&mut gpu_out).unwrap();
        let k_f32: Vec<f32> = gpu_k_after.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let v_f32: Vec<f32> = gpu_v_after.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let ref_out = attention_with_slot_bias_f64_ref(
            &q_only,
            &k_f32,
            &v_f32,
            Some(&gpu_sb),
            eff_len,
            24,
            8,
            128,
            0.088_388_35,
        );
        // Remember gate=0 -> sigmoid(0)=0.5
        let max_err = gpu_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - 0.5 * b).abs())
            .fold(0.0f32, f32::max);
        println!("[#871 Gate 3 Inkling-2] eff_len={eff_len} attn_bias_max_err={max_err:.3e}");
        assert!(max_err < 1e-4, "ink2 attn_bias diff too large: {max_err}");
    }
}
