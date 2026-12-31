//! Issue `#1664` (Phase A) Red->Green, Exact-Size `compute-sanitizer`, and Physical `RTX 5070 Ti 16 GB`
//! `N = 6` Interleaved `ABBA` + `100% 0-ULP` Verification Suite:
//! - Default 16 GB NVFP4 Unified Hot-Expert Pool Admission & 72/32 GB Non-Interference
//! - Order-Invariant Lazy-Verify VRAM Headroom (`[448, 1392]` MiB)
//! - Two-Phase Non-Aliasing Async DMA Slot State Machine (`SlotBijection1664`, `DMA-Compute Disjointness`)
//! - Accepted-Only Speculative Prefix Update (Rejected Draft Isolation)
//! - Exact-Size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on
//!   `q4_moe_nvfp4_up_dual_1664` & `q4_moe_nvfp4_down_dual_1664` (+ `PLANT_FAULT_1664A=1` Red Control)

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::time::Instant;

use leansonic_core::bevy_cache::{
    UnifiedSlotTable, Q4_NUM_EXPERTS, Q4_NVFP4_DNSC_STRIDE, Q4_NVFP4_DN_STRIDE,
    Q4_NVFP4_GUSC_STRIDE, Q4_NVFP4_GU_STRIDE,
};
use leansonic_core::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CudaContextHandle,
    DeviceBuf, PinnedHostBuf,
};
use leansonic_core::generated_low_ir::{
    q4_16gb_unified_pool_admit_1664_ir, q4_accepted_verify_rows_1664_ir,
    q4_dual_lut_graph_allowed_1664_ir, q4_dual_lut_step_eligible_1664_ir,
    q4_eff_spilled_layers_for_spec_1664_ir, q4_promo_beats_victim_1664_ir,
    q4_promo_decay_freq_1664_ir, q4_promo_hit_freq_1664_ir, q4_unified_pool_headroom_mib_1664_ir,
};
use leansonic_core::generated_spec::{
    Q4_DUAL_LUT_LAYER_STRIDE_BYTES_1664_SSOT, Q4_DUAL_LUT_MAX_B_1664_SSOT,
    Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT, Q4_LAYERS_1336_SSOT,
    Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT, Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT,
    Q4_SLOT_FREE_OWNER_1664_SSOT, Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT, Q4_TOP_K_SSOT,
};
use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use leansonic_core::qwen_bpe::{QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};

const Q4_LAYERS: usize = Q4_LAYERS_1336_SSOT;
const Q4_TOP_K: usize = Q4_TOP_K_SSOT;

fn assert_slot_table_bijection_1664(tbl: &UnifiedSlotTable, lut_all: &[i32]) {
    assert_eq!(lut_all.len(), Q4_LAYERS * Q4_NUM_EXPERTS);
    let mut seen_resident_slots = vec![false; tbl.cap_slots];
    for (su, &(ol, oe)) in tbl.owner_of.iter().enumerate() {
        if ol == Q4_SLOT_FREE_OWNER_1664_SSOT || ol == Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT {
            // Theorem 10: Neither Free nor InFlightDMA slots may appear anywhere in `slot_of` / `lut_all`!
            for li in 0..Q4_LAYERS {
                for eu in 0..Q4_NUM_EXPERTS {
                    assert_ne!(
                        tbl.slot_of[li][eu], su as i32,
                        "non-resident slot {su} (owner={ol}) aliased by slot_of[{li}][{eu}]"
                    );
                    assert_ne!(
                        lut_all[li * Q4_NUM_EXPERTS + eu],
                        su as i32,
                        "non-resident slot {su} (owner={ol}) aliased by lut_all[{li}][{eu}]"
                    );
                }
            }
        } else {
            let (li, eu) = (ol as usize, oe as usize);
            assert!(li < Q4_LAYERS && eu < Q4_NUM_EXPERTS);
            assert!(!seen_resident_slots[su], "duplicate resident slot {su}");
            seen_resident_slots[su] = true;
            assert_eq!(tbl.slot_of[li][eu], su as i32);
            assert_eq!(lut_all[li * Q4_NUM_EXPERTS + eu], su as i32);
        }
    }
    for li in 0..Q4_LAYERS {
        for eu in 0..Q4_NUM_EXPERTS {
            let sl = tbl.slot_of[li][eu];
            assert_eq!(lut_all[li * Q4_NUM_EXPERTS + eu], sl);
            if sl >= 0 {
                let su = sl as usize;
                assert!(su < tbl.cap_slots);
                assert_eq!(tbl.owner_of[su], (li as u8, eu as u8));
            }
        }
    }
}

#[test]
fn ssot_1664a_admission_headroom_and_graph_guards() {
    const {
        assert!(Q4_DUAL_LUT_LAYER_STRIDE_BYTES_1664_SSOT == 512);
        assert!(Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT == 20_480);
    };

    // 1. Admission: 72 GB / 32 GB full-resident (`target_resident == 40`), FLIST, multiseq, and opt-out never admit.
    assert!(!q4_16gb_unified_pool_admit_1664_ir(
        true, 40, 1, 1, 13_000, 64_000
    ));
    assert!(!q4_16gb_unified_pool_admit_1664_ir(
        false, 27, 1, 1, 13_000, 64_000
    ));
    assert!(!q4_16gb_unified_pool_admit_1664_ir(
        true, 27, 0, 1, 13_000, 64_000
    ));
    assert!(!q4_16gb_unified_pool_admit_1664_ir(
        true, 27, 1, 16, 10_000, 64_000
    ));
    assert!(!q4_16gb_unified_pool_admit_1664_ir(
        true, 27, 1, 1, 13_000, 16_000
    ));
    // 16 GB NVFP4 C=1 with >= 4 GiB free VRAM and >= 22 GiB host RAM admits automatically!
    assert!(q4_16gb_unified_pool_admit_1664_ir(
        true, 27, 1, 1, 13_000, 64_000
    ));
    // Explicit `LEANSONIC_NVFP4_UNIFIED_CACHE=1` (`env_mode = 2`) overrides slot/host-RAM floor on spilled NVFP4:
    assert!(q4_16gb_unified_pool_admit_1664_ir(
        true, 27, 2, 16, 2_000, 16_000
    ));

    // 2. Order-invariant headroom across all 16 boolean combinations:
    for d in [false, true] {
        for s in [false, true] {
            for l in [false, true] {
                for p in [false, true] {
                    let h = q4_unified_pool_headroom_mib_1664_ir(d, s, l, p);
                    assert!((448..=1392).contains(&h));
                    if !d || (s && l && p) {
                        assert_eq!(h, 448);
                    }
                    if d && !s && !l && !p {
                        assert_eq!(h, 1392);
                    }
                }
            }
        }
    }

    // 3. Step & CUDA Graph eligibility + `k_rec` uncap:
    assert!(q4_dual_lut_step_eligible_1664_ir(true, false, 0, false, 1));
    assert!(q4_dual_lut_step_eligible_1664_ir(true, false, 0, false, 8));
    assert!(q4_dual_lut_step_eligible_1664_ir(true, false, 0, false, 16));
    assert!(!q4_dual_lut_step_eligible_1664_ir(
        true, false, 0, false, 17
    ));
    assert!(!q4_dual_lut_step_eligible_1664_ir(true, true, 0, false, 8));
    assert!(!q4_dual_lut_step_eligible_1664_ir(true, false, 1, false, 8));

    assert!(!q4_dual_lut_graph_allowed_1664_ir(0, 13, false, false, 8));
    assert!(q4_dual_lut_graph_allowed_1664_ir(0, 40, true, false, 8));
    assert!(q4_dual_lut_graph_allowed_1664_ir(0, 40, true, false, 16));
    assert!(!q4_dual_lut_graph_allowed_1664_ir(0, 40, true, false, 32));
    assert!(q4_dual_lut_graph_allowed_1664_ir(0, 0, false, false, 32));

    assert_eq!(q4_eff_spilled_layers_for_spec_1664_ir(40, true), 0);
    assert_eq!(q4_eff_spilled_layers_for_spec_1664_ir(13, false), 13);

    // 4. Accepted-prefix bound & hysteresis asymmetry:
    assert_eq!(q4_accepted_verify_rows_1664_ir(false, 0, 8), 1);
    assert_eq!(q4_accepted_verify_rows_1664_ir(false, 3, 8), 4);
    assert_eq!(q4_accepted_verify_rows_1664_ir(false, 7, 8), 8);
    assert_eq!(q4_accepted_verify_rows_1664_ir(true, 5, 12), 1);

    for f in [0u64, 1, 64, 256, 4096, 65_535] {
        let d = q4_promo_decay_freq_1664_ir(f);
        assert!(d <= 65_535);
        if f > 0 {
            assert!(d < f);
        } else {
            assert_eq!(d, 0);
        }
        assert!(!q4_promo_beats_victim_1664_ir(f, f));
    }
    let one_hit = q4_promo_hit_freq_1664_ir(0, 1);
    assert_eq!(one_hit, 256);
    assert!(q4_promo_beats_victim_1664_ir(
        one_hit,
        Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT as u64
    ));
    assert!(!q4_promo_beats_victim_1664_ir(
        Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT as u64,
        one_hit
    ));
}

#[test]
fn red_green_1664a_two_phase_dma_disjoint_and_accepted_only_isolation() {
    // Minimal 320-slot pool (`8` prewarmed experts `0..8` per layer at `freq = 64`).
    let mut tbl = UnifiedSlotTable::new(Q4_LAYERS * Q4_TOP_K);
    let mut lut_all = vec![-1i32; Q4_LAYERS * Q4_NUM_EXPERTS];
    for li in 0..Q4_LAYERS {
        for eu in 0..Q4_TOP_K {
            let su = tbl.free_slots.pop().expect("free slot") as usize;
            tbl.owner_of[su] = (li as u8, eu as u8);
            tbl.slot_of[li][eu] = su as i32;
            tbl.freq[li][eu] = Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT;
            lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
        }
    }
    tbl.layer_lut_dirty = [false; Q4_LAYERS];
    assert_slot_table_bijection_1664(&tbl, &lut_all);

    // Construct a `[40, 16, 8]` window where:
    // - Accepted rows `0..3` (`acc = 2`, `n_accepted = 3`) route hot missing experts `100..108` on layers `0..3`,
    //   and resident experts `0..8` on layers `3..40`.
    // - Rejected draft rows `3..8` route bogus cold experts `200..208` across ALL 40 layers!
    let b_stride = Q4_DUAL_LUT_MAX_B_1664_SSOT;
    let mut win_ids = vec![0i32; Q4_LAYERS * b_stride * Q4_TOP_K];
    for li in 0..Q4_LAYERS {
        for row in 0..8usize {
            for k in 0..Q4_TOP_K {
                let idx = (li * b_stride + row) * Q4_TOP_K + k;
                win_ids[idx] = if row < 3 {
                    if li < 3 {
                        (100 + k) as i32
                    } else {
                        k as i32
                    }
                } else {
                    (200 + k) as i32
                };
            }
        }
    }

    let n_acc = q4_accepted_verify_rows_1664_ir(false, 2, 8) as usize;
    assert_eq!(n_acc, 3);
    let mut batch = Vec::new();
    let (_hits, misses) = tbl.record_accepted_window_and_plan_promotions_1664(
        &win_ids,
        b_stride,
        n_acc,
        true,
        &mut lut_all,
        &mut batch,
    );
    assert_eq!(misses, 3 * Q4_TOP_K as u64);
    assert_eq!(batch.len(), Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT);

    // 1. Rejected draft rows `3..8` (`200..208`) MUST have `freq == 0` and ZERO promotions!
    for li in 0..Q4_LAYERS {
        for eu in 200..208 {
            assert_eq!(
                tbl.freq[li][eu], 0,
                "rejected draft expert ({li}, {eu}) polluted LFU frequency"
            );
        }
    }
    assert!(
        batch
            .iter()
            .all(|&(nl, ne, _)| nl < 3 && (100..108).contains(&ne)),
        "unexpected promoted candidate in {batch:?}"
    );

    // 2. Phase 1 In-Flight DMA Disjointness (Theorem 10):
    // Every promoted slot `su` is unmapped from `lut_all` & `slot_of` while `h2d_stream` writes it!
    assert_slot_table_bijection_1664(&tbl, &lut_all);
    for &(nl, ne, su) in &batch {
        assert_eq!(
            tbl.owner_of[su as usize].0,
            Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT
        );
        assert_eq!(tbl.slot_of[nl as usize][ne as usize], -1);
    }

    // 3. While `h2d_stream` is still busy (`allow_new_batch = false`), subsequent window updates
    // frequencies without launching overlapping evictions or breaking bijection!
    let mut batch_busy = Vec::new();
    tbl.record_accepted_window_and_plan_promotions_1664(
        &win_ids,
        b_stride,
        n_acc,
        false,
        &mut lut_all,
        &mut batch_busy,
    );
    assert!(batch_busy.is_empty());
    assert_slot_table_bijection_1664(&tbl, &lut_all);

    // 4. Phase 2 Retire (Theorem 11): once `ev_promo_done` signals, slots transition to Resident!
    let retired = tbl.retire_inflight_promotions_1664(&mut lut_all);
    assert_eq!(retired, batch.len());
    assert!(tbl.in_flight_promos.is_empty());
    assert_slot_table_bijection_1664(&tbl, &lut_all);
    for &(nl, ne, su) in &batch {
        assert_eq!(tbl.slot_of[nl as usize][ne as usize], su as i32);
        assert_eq!(
            lut_all[nl as usize * Q4_NUM_EXPERTS + ne as usize],
            su as i32
        );
    }

    // 5. Rollback safety: simulate a new batch whose DMA submission fails.
    let mut batch2 = Vec::new();
    tbl.record_accepted_window_and_plan_promotions_1664(
        &win_ids,
        b_stride,
        n_acc,
        true,
        &mut lut_all,
        &mut batch2,
    );
    assert!(!batch2.is_empty());
    tbl.rollback_inflight_promotions_1664();
    assert_eq!(tbl.free_slots.len(), batch2.len());
    assert_slot_table_bijection_1664(&tbl, &lut_all);
}

#[test]
#[ignore = "requires physical Blackwell GPU (sm_120a/sm_121a); run under compute-sanitizer --padding 65536 --error-exitcode 77"]
fn gpu_1664a_dual_lut_exact_memcheck_and_0ulp_vs_single_tier() {
    let ctx = CudaContextHandle::init(0).expect("CUDA context");
    let src = leansonic_core::qwen4_gpu::inline_qwen4_cuda(include_str!(
        "../../../../kernels/qwen4_sm120.cu"
    ));
    let img = compile_cuda_to_ptx_nvrtc(&src, "compute_120").expect("compile qwen4_sm120.cu");
    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
            "cuModuleLoadData(qwen4_sm120_1664a)",
        )
        .expect("load module");
    }
    let get_fn = |name: &str| -> CUfunction {
        let c = CString::new(name).unwrap();
        let mut f: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                name,
            )
            .expect(name);
        }
        f
    };
    let f_up_ref = get_fn("q4_moe_nvfp4_up_swiglu");
    let f_dn_ref = get_fn("q4_moe_nvfp4_down_reduce");
    let f_up_dual = get_fn("q4_moe_nvfp4_up_dual_1664");
    let f_dn_dual = get_fn("q4_moe_nvfp4_down_dual_1664");

    // Exact-size allocations:
    // - Consolidated reference / HostPinned table has `N_HOST = 12` experts (`0..12`, exact byte sizes!).
    // - VRAM pool has `CAP_VRAM = 4` slots (`0..4`, exact byte sizes!) holding experts `[2, 5, 8, 11]`.
    // Any OOB expert or slot access immediately trips `compute-sanitizer --padding 65536`!
    const N_HOST: usize = 12;
    const CAP_VRAM: usize = 4;
    const Q4_D: usize = 2048;
    const Q4_FF: usize = 512;

    let make_bytes = |len: usize, salt: u64| -> Vec<u8> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ salt;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Avoid E4M3 NaN (`0x7F` / `0xFF`) in scale bytes by masking exponent bits safely.
                ((s >> 24) as u8) & 0x77
            })
            .collect()
    };
    let gu_host_bytes = make_bytes(N_HOST * Q4_NVFP4_GU_STRIDE, 1);
    let gusc_host_bytes = make_bytes(N_HOST * Q4_NVFP4_GUSC_STRIDE, 2);
    let dn_host_bytes = make_bytes(N_HOST * Q4_NVFP4_DN_STRIDE, 3);
    let dnsc_host_bytes = make_bytes(N_HOST * Q4_NVFP4_DNSC_STRIDE, 4);
    let gusc2_host_f32: Vec<f32> = (0..N_HOST * 2)
        .map(|i| 0.02 + 0.003 * ((i % 7) as f32))
        .collect();
    let dnsc2_host_f32: Vec<f32> = (0..N_HOST)
        .map(|i| 0.03 + 0.002 * ((i % 5) as f32))
        .collect();

    let alloc_pinned = |bytes: &[u8]| -> PinnedHostBuf {
        let pb = PinnedHostBuf::alloc_zeroed(&ctx, bytes.len()).expect("pinned");
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), pb.host_ptr, bytes.len());
        }
        pb
    };
    let f32_bytes = |v: &[f32]| -> &[u8] {
        unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
    };

    let h_gu = alloc_pinned(&gu_host_bytes);
    let h_gusc = alloc_pinned(&gusc_host_bytes);
    let h_gusc2 = alloc_pinned(f32_bytes(&gusc2_host_f32));
    let h_dn = alloc_pinned(&dn_host_bytes);
    let h_dnsc = alloc_pinned(&dnsc_host_bytes);
    let h_dnsc2 = alloc_pinned(f32_bytes(&dnsc2_host_f32));

    let d_ref_gu = DeviceBuf::from_host_bytes(&ctx, &gu_host_bytes).expect("ref_gu");
    let d_ref_gusc = DeviceBuf::from_host_bytes(&ctx, &gusc_host_bytes).expect("ref_gusc");
    let d_ref_gusc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&gusc2_host_f32)).expect("gusc2");
    let d_ref_dn = DeviceBuf::from_host_bytes(&ctx, &dn_host_bytes).expect("ref_dn");
    let d_ref_dnsc = DeviceBuf::from_host_bytes(&ctx, &dnsc_host_bytes).expect("ref_dnsc");
    let d_ref_dnsc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&dnsc2_host_f32)).expect("dnsc2");

    // Populate 4-slot VRAM pool with experts `[2, 5, 8, 11]`.
    let resident_experts = [2usize, 5, 8, 11];
    let mut v_gu_b = vec![0u8; CAP_VRAM * Q4_NVFP4_GU_STRIDE];
    let mut v_gusc_b = vec![0u8; CAP_VRAM * Q4_NVFP4_GUSC_STRIDE];
    let mut v_gusc2_f = vec![0.0f32; CAP_VRAM * 2];
    let mut v_dn_b = vec![0u8; CAP_VRAM * Q4_NVFP4_DN_STRIDE];
    let mut v_dnsc_b = vec![0u8; CAP_VRAM * Q4_NVFP4_DNSC_STRIDE];
    let mut v_dnsc2_f = vec![0.0f32; CAP_VRAM];
    let mut lut_host = [-1i32; Q4_NUM_EXPERTS];
    for (sl, &eu) in resident_experts.iter().enumerate() {
        v_gu_b[sl * Q4_NVFP4_GU_STRIDE..(sl + 1) * Q4_NVFP4_GU_STRIDE].copy_from_slice(
            &gu_host_bytes[eu * Q4_NVFP4_GU_STRIDE..(eu + 1) * Q4_NVFP4_GU_STRIDE],
        );
        v_gusc_b[sl * Q4_NVFP4_GUSC_STRIDE..(sl + 1) * Q4_NVFP4_GUSC_STRIDE].copy_from_slice(
            &gusc_host_bytes[eu * Q4_NVFP4_GUSC_STRIDE..(eu + 1) * Q4_NVFP4_GUSC_STRIDE],
        );
        v_gusc2_f[sl * 2..sl * 2 + 2].copy_from_slice(&gusc2_host_f32[eu * 2..eu * 2 + 2]);
        v_dn_b[sl * Q4_NVFP4_DN_STRIDE..(sl + 1) * Q4_NVFP4_DN_STRIDE].copy_from_slice(
            &dn_host_bytes[eu * Q4_NVFP4_DN_STRIDE..(eu + 1) * Q4_NVFP4_DN_STRIDE],
        );
        v_dnsc_b[sl * Q4_NVFP4_DNSC_STRIDE..(sl + 1) * Q4_NVFP4_DNSC_STRIDE].copy_from_slice(
            &dnsc_host_bytes[eu * Q4_NVFP4_DNSC_STRIDE..(eu + 1) * Q4_NVFP4_DNSC_STRIDE],
        );
        v_dnsc2_f[sl] = dnsc2_host_f32[eu];
        lut_host[eu] = sl as i32;
    }
    let plant_fault = std::env::var("PLANT_FAULT_1664A").ok().as_deref() == Some("1");
    if plant_fault {
        // Deliberately map expert 2 one slot past exact-size `CAP_VRAM = 4` VRAM pool!
        lut_host[2] = CAP_VRAM as i32;
    }

    let d_vgu = DeviceBuf::from_host_bytes(&ctx, &v_gu_b).expect("vgu");
    let d_vgusc = DeviceBuf::from_host_bytes(&ctx, &v_gusc_b).expect("vgusc");
    let d_vgusc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&v_gusc2_f)).expect("vgusc2");
    let d_vdn = DeviceBuf::from_host_bytes(&ctx, &v_dn_b).expect("vdn");
    let d_vdnsc = DeviceBuf::from_host_bytes(&ctx, &v_dnsc_b).expect("vdnsc");
    let d_vdnsc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&v_dnsc2_f)).expect("vdnsc2");
    let lut_bytes: &[u8] =
        unsafe { core::slice::from_raw_parts(lut_host.as_ptr().cast::<u8>(), lut_host.len() * 4) };
    let d_lut = DeviceBuf::from_host_bytes(&ctx, lut_bytes).expect("d_lut");

    for b in [1usize, 8] {
        let x_host: Vec<f32> = (0..b * Q4_D)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.5)
            .collect();
        let sh_out_host: Vec<f32> = (0..b * Q4_D)
            .map(|i| ((i as f32 * 0.011).cos()) * 0.25)
            .collect();
        let sh_gate_host: Vec<f32> = (0..b).map(|i| -0.3 + 0.1 * (i as f32)).collect();
        // Interleave VRAM hits (`2, 5, 8, 11`) and HostPinned zero-copy misses (`0, 1, 3, 4, 6, 7, 9, 10`)!
        let ids_host: Vec<i32> = (0..b * Q4_TOP_K)
            .map(|p| ((p * 3 + (p >> 3)) % N_HOST) as i32)
            .collect();
        let w_host: Vec<f32> = (0..b * Q4_TOP_K)
            .map(|p| 0.08 + 0.01 * ((p % Q4_TOP_K) as f32))
            .collect();

        let d_x = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&x_host)).expect("d_x");
        let d_so = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&sh_out_host)).expect("d_so");
        let d_sg = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&sh_gate_host)).expect("d_sg");
        let ids_b: &[u8] = unsafe {
            core::slice::from_raw_parts(ids_host.as_ptr().cast::<u8>(), ids_host.len() * 4)
        };
        let d_ids = DeviceBuf::from_host_bytes(&ctx, ids_b).expect("d_ids");
        let d_w = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&w_host)).expect("d_w");
        let d_mid_ref = DeviceBuf::alloc_zeroed(&ctx, b * Q4_TOP_K * Q4_FF * 4).expect("mid_ref");
        let d_mid_dual = DeviceBuf::alloc_zeroed(&ctx, b * Q4_TOP_K * Q4_FF * 4).expect("mid_dual");
        let d_out_ref = DeviceBuf::alloc_zeroed(&ctx, b * Q4_D * 4).expect("out_ref");
        let d_out_dual = DeviceBuf::alloc_zeroed(&ctx, b * Q4_D * 4).expect("out_dual");

        unsafe {
            // 1. Reference single-tier VRAM kernels:
            let (mut gu, mut gusc, mut gusc2, mut xp, mut idp, mut mp) = (
                d_ref_gu.ptr,
                d_ref_gusc.ptr,
                d_ref_gusc2.ptr,
                d_x.ptr,
                d_ids.ptr,
                d_mid_ref.ptr,
            );
            let mut a_up_ref: [*mut c_void; 6] = [
                (&mut gu as *mut CUdeviceptr).cast(),
                (&mut gusc as *mut CUdeviceptr).cast(),
                (&mut gusc2 as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut idp as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_up_ref,
                    (Q4_FF / 16) as u32,
                    (b * Q4_TOP_K) as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_up_ref.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch(q4_moe_nvfp4_up_swiglu)",
            )
            .expect("up_ref");

            let (mut dn, mut dnsc, mut dnsc2, mut mp2, mut idp2, mut wp, mut so, mut sg, mut bo) = (
                d_ref_dn.ptr,
                d_ref_dnsc.ptr,
                d_ref_dnsc2.ptr,
                d_mid_ref.ptr,
                d_ids.ptr,
                d_w.ptr,
                d_so.ptr,
                d_sg.ptr,
                d_out_ref.ptr,
            );
            let mut a_dn_ref: [*mut c_void; 9] = [
                (&mut dn as *mut CUdeviceptr).cast(),
                (&mut dnsc as *mut CUdeviceptr).cast(),
                (&mut dnsc2 as *mut CUdeviceptr).cast(),
                (&mut mp2 as *mut CUdeviceptr).cast(),
                (&mut idp2 as *mut CUdeviceptr).cast(),
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sg as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_dn_ref,
                    (Q4_D / 16) as u32,
                    b as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_dn_ref.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch(q4_moe_nvfp4_down_reduce)",
            )
            .expect("dn_ref");

            // 2. Dual-tier device-LUT (`VRAM + HostPinned DEVICEMAP`) kernels (`#1664A`):
            let (
                mut vgu,
                mut vgusc,
                mut vgusc2,
                mut hgu,
                mut hgusc,
                mut hgusc2,
                mut lut,
                mut x2,
                mut id2,
                mut md2,
            ) = (
                d_vgu.ptr,
                d_vgusc.ptr,
                d_vgusc2.ptr,
                h_gu.dev_ptr,
                h_gusc.dev_ptr,
                h_gusc2.dev_ptr,
                d_lut.ptr,
                d_x.ptr,
                d_ids.ptr,
                d_mid_dual.ptr,
            );
            let mut a_up_dual: [*mut c_void; 10] = [
                (&mut vgu as *mut CUdeviceptr).cast(),
                (&mut vgusc as *mut CUdeviceptr).cast(),
                (&mut vgusc2 as *mut CUdeviceptr).cast(),
                (&mut hgu as *mut CUdeviceptr).cast(),
                (&mut hgusc as *mut CUdeviceptr).cast(),
                (&mut hgusc2 as *mut CUdeviceptr).cast(),
                (&mut lut as *mut CUdeviceptr).cast(),
                (&mut x2 as *mut CUdeviceptr).cast(),
                (&mut id2 as *mut CUdeviceptr).cast(),
                (&mut md2 as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_up_dual,
                    (Q4_FF / 16) as u32,
                    (b * Q4_TOP_K) as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_up_dual.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch(q4_moe_nvfp4_up_dual_1664)",
            )
            .expect("up_dual");

            let (
                mut vdn,
                mut vdnsc,
                mut vdnsc2,
                mut hdn,
                mut hdnsc,
                mut hdnsc2,
                mut lut2,
                mut md3,
                mut id3,
                mut w3,
                mut so3,
                mut sg3,
                mut bo3,
            ) = (
                d_vdn.ptr,
                d_vdnsc.ptr,
                d_vdnsc2.ptr,
                h_dn.dev_ptr,
                h_dnsc.dev_ptr,
                h_dnsc2.dev_ptr,
                d_lut.ptr,
                d_mid_dual.ptr,
                d_ids.ptr,
                d_w.ptr,
                d_so.ptr,
                d_sg.ptr,
                d_out_dual.ptr,
            );
            let mut a_dn_dual: [*mut c_void; 13] = [
                (&mut vdn as *mut CUdeviceptr).cast(),
                (&mut vdnsc as *mut CUdeviceptr).cast(),
                (&mut vdnsc2 as *mut CUdeviceptr).cast(),
                (&mut hdn as *mut CUdeviceptr).cast(),
                (&mut hdnsc as *mut CUdeviceptr).cast(),
                (&mut hdnsc2 as *mut CUdeviceptr).cast(),
                (&mut lut2 as *mut CUdeviceptr).cast(),
                (&mut md3 as *mut CUdeviceptr).cast(),
                (&mut id3 as *mut CUdeviceptr).cast(),
                (&mut w3 as *mut CUdeviceptr).cast(),
                (&mut so3 as *mut CUdeviceptr).cast(),
                (&mut sg3 as *mut CUdeviceptr).cast(),
                (&mut bo3 as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_dn_dual,
                    (Q4_D / 16) as u32,
                    b as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_dn_dual.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch(q4_moe_nvfp4_down_dual_1664)",
            )
            .expect("dn_dual");
        }
        ctx.sync_compute().expect("sync dual_lut");
        if !plant_fault {
            let mut out_ref = vec![0.0f32; b * Q4_D];
            let mut out_dual = vec![0.0f32; b * Q4_D];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        out_ref.as_mut_ptr().cast(),
                        d_out_ref.ptr,
                        out_ref.len() * 4,
                    ),
                    "DtoH(out_ref)",
                )
                .expect("dtoh ref");
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        out_dual.as_mut_ptr().cast(),
                        d_out_dual.ptr,
                        out_dual.len() * 4,
                    ),
                    "DtoH(out_dual)",
                )
                .expect("dtoh dual");
            }
            for (idx, (&r, &d)) in out_ref.iter().zip(out_dual.iter()).enumerate() {
                assert_eq!(
                    r.to_bits(),
                    d.to_bits(),
                    "0-ULP mismatch at b={b} idx={idx}: ref={r} dual={d}"
                );
            }
            println!(
                "[1664A-MEMCHECK] b={b}: 100% 0-ULP exact match across {} floats",
                out_ref.len()
            );
        }
    }
}

fn load_fixture_ids(p: &Path) -> Vec<u32> {
    std::fs::read_to_string(p)
        .expect("read fixture ids")
        .split([',', ' ', '\n', '\r', '\t'])
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().expect("token u32"))
        .collect()
}

fn run_qwen4_gen_1664(
    gpu: &mut Qwen4GpuEngine,
    prompt: &[u32],
    n_gen: usize,
    spec_auto: bool,
) -> (Vec<u32>, usize, usize, usize, f64) {
    gpu.reset().expect("reset");
    let mut next = gpu.forward_prefill(prompt, true).expect("prefill");
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(n_gen);
    let mut hist = prompt.to_vec();
    let mut wins = 0usize;
    let mut dr = 0usize;
    let mut ac = 0usize;
    while out.len() < n_gen {
        out.push(next);
        if out.len() >= n_gen || next == QWEN_TOK_IM_END || next == QWEN_TOK_ENDOFTEXT {
            break;
        }
        if spec_auto {
            let rem = n_gen - out.len();
            let (em, d, a, _) = gpu
                .spec_decode_step(&hist, next, 15.min(rem))
                .expect("spec_decode_step");
            wins += 1;
            dr += d;
            ac += a;
            hist.push(next);
            let mut eos = false;
            for (i, &tok) in em.iter().enumerate() {
                if tok == QWEN_TOK_IM_END || tok == QWEN_TOK_ENDOFTEXT {
                    out.push(tok);
                    hist.push(tok);
                    next = tok;
                    eos = true;
                    break;
                }
                if i + 1 < em.len() {
                    out.push(tok);
                    hist.push(tok);
                    if out.len() >= n_gen {
                        next = tok;
                        break;
                    }
                } else {
                    next = tok;
                }
            }
            if eos {
                break;
            }
        } else {
            hist.push(next);
            next = gpu.forward_token(next, true).expect("forward_token");
            wins += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    (out, wins, dr, ac, dt)
}

#[derive(Clone, Default)]
struct SuiteSample1664 {
    tok_s: f64,
    step_ms: f64,
    tok_per_win: f64,
    hit_pct: f64,
    promos: u64,
    retired: u64,
    h2d_mib_win: f64,
    ids: Vec<u32>,
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[test]
#[ignore = "requires physical 16 GB Blackwell GPU + Qwen4-35B-A3B NVFP4 & DFlash-2 weights"]
fn gpu_1664a_rtx5070ti_abba_and_0ulp() {
    let mod_dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("Q4_TEST_DF2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let fix_dir = std::env::var("Q4_TEST_FIXTURE_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-fixtures".to_string());

    let pf16k = load_fixture_ids(&Path::new(&fix_dir).join("pf16384.ids"));
    let conv_p = load_fixture_ids(&Path::new(&fix_dir).join("conv.ids"));
    let struct_p = load_fixture_ids(&Path::new(&fix_dir).join("struct.ids"));
    let prose_p = load_fixture_ids(&Path::new(&fix_dir).join("prose.ids"));
    std::env::set_var("LEANSONIC_KV", "nvfp4");

    // 7-workload battery measured per ABBA slot:
    // 0: pf16k, 1: solo_conv, 2: solo_struct, 3: solo_prose,
    // 4: spec_conv_256, 5: spec_struct_256, 6: spec_prose_256, 7: spec_struct_1024
    let labels = [
        "pf16k",
        "solo_conv_128",
        "solo_struct_128",
        "solo_prose_128",
        "spec_conv_256",
        "spec_struct_256",
        "spec_prose_256",
        "spec_struct_1024",
    ];
    let mut samples_a: Vec<Vec<SuiteSample1664>> = (0..labels.len()).map(|_| Vec::new()).collect();
    let mut samples_b: Vec<Vec<SuiteSample1664>> = (0..labels.len()).map(|_| Vec::new()).collect();

    // True N=6 Interleaved Schedule: A - B - B - A - A - B - B - A - A - B - B - A
    // Reuses the live engine across adjacent identical arms (`B-B` and `A-A`) so only 7 loads occur!
    let schedule = [
        false, true, true, false, false, true, true, false, false, true, true, false,
    ];
    let mut cur_arm: Option<bool> = None;
    let mut cur_gpu: Option<Qwen4GpuEngine> = None;

    for (slot_idx, &is_arm_b) in schedule.iter().enumerate() {
        if cur_arm != Some(is_arm_b) {
            drop(cur_gpu.take());
            if is_arm_b {
                // Default auto admission (`LEANSONIC_NVFP4_UNIFIED_CACHE` unset)!
                std::env::remove_var("LEANSONIC_NVFP4_UNIFIED_CACHE");
            } else {
                std::env::set_var("LEANSONIC_NVFP4_UNIFIED_CACHE", "0");
            }
            let gpu = Qwen4GpuEngine::load_from_dir(Path::new(&mod_dir), 16512)
                .expect("load Qwen4GpuEngine");
            if is_arm_b {
                assert_eq!(
                    gpu.spilled_layers, Q4_LAYERS,
                    "Arm B must auto-admit 40-layer unified pool on 16 GB NVFP4 C=1"
                );
            } else {
                assert!(
                    gpu.spilled_layers > 0 && gpu.spilled_layers < Q4_LAYERS,
                    "Arm A must use static 27/40 residency"
                );
            }
            cur_gpu = Some(gpu);
            cur_arm = Some(is_arm_b);
        }
        let arm_tag = if is_arm_b {
            "B_1664A_DUAL_LUT"
        } else {
            "A_STATIC_27_40"
        };
        let dst = if is_arm_b {
            &mut samples_b
        } else {
            &mut samples_a
        };
        let gpu = cur_gpu.as_mut().unwrap();

        // 0. 16K Prefill (1 warmup + 1 timed; drop bevy_cache before 16K prefill starts automatically)
        gpu.reset().expect("reset pf16k warmup");
        let _ = gpu.forward_prefill(&pf16k, true).expect("pf16k warmup");
        gpu.reset().expect("reset pf16k timed");
        let t_pf = Instant::now();
        let pf_tok0 = gpu.forward_prefill(&pf16k, true).expect("pf16k timed");
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        dst[0].push(SuiteSample1664 {
            tok_s: 16384.0 * 1000.0 / pf_ms,
            step_ms: pf_ms,
            tok_per_win: 16384.0,
            ids: vec![pf_tok0],
            ..Default::default()
        });

        // Ensure DFlash-2 is loaded with linear `--spec auto` (`tree_spec = false`, `#1663`):
        if !gpu.has_dflash2() {
            assert!(gpu
                .load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load df2"));
        }
        gpu.tree_spec_enabled = false;
        gpu.weaver_tree_enabled = false;
        gpu.set_dflash2_curvek(true, false);

        let solo_cases = [
            (1usize, &conv_p[..], 128usize),
            (2, &struct_p[..], 128),
            (3, &prose_p[..], 128),
        ];
        for (wi, p, n_gen) in solo_cases {
            let _ = run_qwen4_gen_1664(gpu, p, 24, false);
            let s0 = gpu.bevy_stats().unwrap_or_default();
            let (ids, wins, _, _, dt) = run_qwen4_gen_1664(gpu, p, n_gen, false);
            let s1 = gpu.bevy_stats().unwrap_or_default();
            let hits = s1.cache_hits.saturating_sub(s0.cache_hits);
            let misses = s1.cache_misses.saturating_sub(s0.cache_misses);
            let dec = (ids.len().saturating_sub(1)) as f64;
            dst[wi].push(SuiteSample1664 {
                tok_s: dec / dt,
                step_ms: dt * 1000.0 / wins.max(1) as f64,
                tok_per_win: 1.0,
                hit_pct: 100.0 * hits as f64 / (hits + misses).max(1) as f64,
                promos: s1.async_promotions.saturating_sub(s0.async_promotions),
                retired: s1.async_retired.saturating_sub(s0.async_retired),
                h2d_mib_win: (s1.h2d_bytes.saturating_sub(s0.h2d_bytes) as f64 / (1024.0 * 1024.0))
                    / wins.max(1) as f64,
                ids,
            });
        }

        let spec_cases = [
            (4usize, &conv_p[..], 256usize),
            (5, &struct_p[..], 256),
            (6, &prose_p[..], 256),
            (7, &struct_p[..], 1024),
        ];
        for (wi, p, n_gen) in spec_cases {
            let _ = run_qwen4_gen_1664(gpu, p, 48, true);
            let s0 = gpu.bevy_stats().unwrap_or_default();
            let (ids, wins, _dr, _ac, dt) = run_qwen4_gen_1664(gpu, p, n_gen, true);
            let s1 = gpu.bevy_stats().unwrap_or_default();
            let hits = s1.cache_hits.saturating_sub(s0.cache_hits);
            let misses = s1.cache_misses.saturating_sub(s0.cache_misses);
            let dec = (ids.len().saturating_sub(1)) as f64;
            dst[wi].push(SuiteSample1664 {
                tok_s: dec / dt,
                step_ms: dt * 1000.0 / wins.max(1) as f64,
                tok_per_win: dec / wins.max(1) as f64,
                hit_pct: 100.0 * hits as f64 / (hits + misses).max(1) as f64,
                promos: s1.async_promotions.saturating_sub(s0.async_promotions),
                retired: s1.async_retired.saturating_sub(s0.async_retired),
                h2d_mib_win: (s1.h2d_bytes.saturating_sub(s0.h2d_bytes) as f64 / (1024.0 * 1024.0))
                    / wins.max(1) as f64,
                ids,
            });
        }
        let k_idx = dst[5].len() - 1;
        println!(
            "[1664A-SLOT {:02} {arm_tag}] pf16k={:.1} | solo(c/s/p)={:.1}/{:.1}/{:.1} | spec256(c/s/p)={:.1}/{:.1}/{:.1} | spec_struct1024={:.1} (step={:.2}ms tok/w={:.2} hit={:.1}% promo={}/{})",
            slot_idx,
            dst[0][k_idx].tok_s,
            dst[1][k_idx].tok_s,
            dst[2][k_idx].tok_s,
            dst[3][k_idx].tok_s,
            dst[4][k_idx].tok_s,
            dst[5][k_idx].tok_s,
            dst[6][k_idx].tok_s,
            dst[7][k_idx].tok_s,
            dst[7][k_idx].step_ms,
            dst[7][k_idx].tok_per_win,
            dst[7][k_idx].hit_pct,
            dst[7][k_idx].retired,
            dst[7][k_idx].promos,
        );
    }

    drop(cur_gpu.take());

    println!("\n==================== #1664A N=6 INTERLEAVED ABBA SUMMARY ====================");
    for (wi, &label) in labels.iter().enumerate() {
        assert_eq!(samples_a[wi].len(), 6);
        assert_eq!(samples_b[wi].len(), 6);
        let ref_ids = &samples_a[wi][0].ids;
        for s in &samples_a[wi] {
            assert_eq!(&s.ids, ref_ids, "Arm A determinism drift on {label}");
        }
        for s in &samples_b[wi] {
            assert_eq!(&s.ids, ref_ids, "0-ULP mismatch Arm B vs Arm A on {label}");
        }
        // Also check Spec 256 prefix matches Solo 128 (`0-ULP` Spec == Solo)!
        if matches!(wi, 4..=6) {
            let solo_ref = &samples_b[wi - 3][0].ids;
            assert_eq!(
                &ref_ids[..solo_ref.len()],
                solo_ref.as_slice(),
                "0-ULP mismatch Spec vs Solo on {label}"
            );
        }
        let med_a = median_f64(samples_a[wi].iter().map(|s| s.tok_s).collect());
        let med_b = median_f64(samples_b[wi].iter().map(|s| s.tok_s).collect());
        let step_a = median_f64(samples_a[wi].iter().map(|s| s.step_ms).collect());
        let step_b = median_f64(samples_b[wi].iter().map(|s| s.step_ms).collect());
        let tpw_a = median_f64(samples_a[wi].iter().map(|s| s.tok_per_win).collect());
        let tpw_b = median_f64(samples_b[wi].iter().map(|s| s.tok_per_win).collect());
        let hit_a = median_f64(samples_a[wi].iter().map(|s| s.hit_pct).collect());
        let hit_b = median_f64(samples_b[wi].iter().map(|s| s.hit_pct).collect());
        let h2d_a = median_f64(samples_a[wi].iter().map(|s| s.h2d_mib_win).collect());
        let h2d_b = median_f64(samples_b[wi].iter().map(|s| s.h2d_mib_win).collect());
        let wins_b = samples_b[wi]
            .iter()
            .zip(samples_a[wi].iter())
            .filter(|(b, a)| b.tok_s > a.tok_s)
            .count();
        let pct = (med_b / med_a - 1.0) * 100.0;
        println!(
            "[1664A-ABBA] {label:<16} | A={med_a:8.2} -> B={med_b:8.2} tok/s ({pct:+6.2}%, {wins_b}/6 wins) | step: {step_a:6.2} -> {step_b:6.2} ms | tok/w: {tpw_a:5.2} -> {tpw_b:5.2} | hit: {hit_a:5.1}% -> {hit_b:5.1}% | h2d/w: {h2d_a:6.2} -> {h2d_b:6.2} MiB"
        );
    }
}
