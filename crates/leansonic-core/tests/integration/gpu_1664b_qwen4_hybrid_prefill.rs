//! Issue `#1664` (Phase B) Red->Green, Exact-Size `compute-sanitizer`, and Physical `RTX 5070 Ti 16 GB`
//! `N = 6` Interleaved `ABBA` + `100% 0-ULP` Verification Suite:
//! - Exact `32`-Slot Blackwell `2 MiB` VMM Granule Alignment (`0 B` VMM rounding waste)
//! - Two-Band Uniform Prewarm & VMM Tail-Trim / Re-Grow Invariants (`0` dangling LUT indices)
//! - Dual-Tier Prefill Partition (`pool_experts ∪ staged_experts = [0, 256)`, `∩ = ∅`, signed `i32` encoding)
//! - Dual-Bus Host-SIMD vs PCIe+W4A4-TC Roofline Share Solver (`K_cpu = 0` at `16K` prefill)
//! - Exact-Size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on
//!   `q4_pf_moe_nvfp4_up_w4a4_bm64_dual_1664b` & `q4_pf_moe_nvfp4_down_w4a4_bm64_dual_1664b`
//!   (`+ PLANT_FAULT_1664B=1` Red Control)

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::time::Instant;

use leansonic_core::bevy_cache::{
    build_dual_pf_plan_1664b, ColdDmaRun1664B, UnifiedSlotTable, Q4_NUM_EXPERTS,
    Q4_NVFP4_DNSC_STRIDE, Q4_NVFP4_DN_STRIDE, Q4_NVFP4_GUSC_STRIDE, Q4_NVFP4_GU_STRIDE,
};
use leansonic_core::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CudaContextHandle,
    DeviceBuf,
};
use leansonic_core::generated_low_ir::{
    q4_pf_cpu_expert_share_1664b_ir, q4_pf_pool_coop_eligible_1664b_ir,
    q4_pf_target_retain_bytes_1664b_ir, q4_two_band_base_per_layer_1664b_ir,
    q4_vmm_align32_slots_1664b_ir,
};
use leansonic_core::generated_spec::{
    Q4_LAYERS_1336_SSOT, Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT,
    Q4_PF_DEFAULT_STAGE_RESERVE_BYTES_1664B_SSOT, Q4_PF_DUAL_LUT_BYTES_1664B_SSOT,
    Q4_SLOT_FREE_OWNER_1664_SSOT, Q4_TOP_K_SSOT, Q4_VMM_SLOT_ALIGN_1664B_SSOT,
};
use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use leansonic_core::qwen_bpe::{QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};

const Q4_LAYERS: usize = Q4_LAYERS_1336_SSOT;
const Q4_TOP_K: usize = Q4_TOP_K_SSOT;

#[test]
fn ssot_1664b_vmm_align_two_band_retain_and_roofline_cpu_share() {
    const {
        assert!(Q4_VMM_SLOT_ALIGN_1664B_SSOT == 32);
        assert!(Q4_PF_DUAL_LUT_BYTES_1664B_SSOT == 40_960);
        // Theorem 1: 32 slots across all 4 heavy NVFP4 planes are exact multiples of 2 MiB VMM granule.
        assert!((32 * Q4_NVFP4_GU_STRIDE).is_multiple_of(2 * 1024 * 1024));
        assert!((32 * Q4_NVFP4_GUSC_STRIDE).is_multiple_of(2 * 1024 * 1024));
        assert!((32 * Q4_NVFP4_DN_STRIDE).is_multiple_of(2 * 1024 * 1024));
        assert!((32 * Q4_NVFP4_DNSC_STRIDE).is_multiple_of(2 * 1024 * 1024));
    };

    // Theorem 2: 32-slot alignment & 10,240 upper bound.
    for raw in [0u64, 31, 32, 320, 4880, 6726, 7143, 10_240, 20_000] {
        let aligned = q4_vmm_align32_slots_1664b_ir(raw);
        assert!(aligned <= raw);
        assert!(aligned <= 10_240);
        assert_eq!(aligned % 32, 0);
    }
    assert_eq!(
        q4_vmm_align32_slots_1664b_ir(Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT as u64),
        4864
    );
    assert_eq!(
        q4_two_band_base_per_layer_1664b_ir(6720, Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT as u64),
        122
    );

    // Theorem 7: Eligibility & 72/32 GB / multiseq / ragged / loop / opt-out non-interference.
    assert!(q4_pf_pool_coop_eligible_1664b_ir(
        40, true, true, 16_384, false, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        0, true, true, 16_384, false, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        13, true, true, 16_384, false, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        40, false, true, 16_384, false, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        40, true, false, 16_384, false, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        40, true, true, 32, false, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        40, true, true, 16_384, true, false, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        40, true, true, 16_384, false, true, true
    ));
    assert!(!q4_pf_pool_coop_eligible_1664b_ir(
        40, true, true, 16_384, false, false, false
    ));

    // Theorem 8: Short-prompt zero-trim & 16K 1-chunk retain bound.
    let mib = 1024u64 * 1024;
    let stage_res = Q4_PF_DEFAULT_STAGE_RESERVE_BYTES_1664B_SSOT as u64;
    assert_eq!(
        q4_pf_target_retain_bytes_1664b_ir(11_340 * mib, 448 * mib, 256, stage_res),
        11_340 * mib
    );
    assert_eq!(
        q4_pf_target_retain_bytes_1664b_ir(11_340 * mib, 1_402 * mib, 16_384, stage_res),
        8_262 * mib
    );

    // Theorem 9: Dual-Bus Roofline proof at 16K prefill across all desktop/workstation CPUs.
    for cpu_gflops in [0u64, 150, 300, 600, 1200, 2000] {
        for pcie_gbps in [8u64, 16, 26, 52, 64, 128] {
            assert_eq!(
                q4_pf_cpu_expert_share_1664b_ir(16_384, cpu_gflops, pcie_gbps),
                0,
                "16K prefill must assign 0 CPU experts at cpu={cpu_gflops} GFLOP/s, pcie={pcie_gbps} GB/s"
            );
        }
    }
    // Conversely, at B=1 on a high-SIMD CPU over narrow eGPU PCIe (e.g. 1200 GFLOP/s vs 4 GB/s), CPU share > 0:
    assert!(q4_pf_cpu_expert_share_1664b_ir(1, 1200, 4) > 0);
}

#[test]
fn red_green_1664b_dual_pf_partition_completeness_disjointness_and_vmm_shrink_grow() {
    // Build a Two-Band 6,720-slot table (`120` Band-0 experts/layer + `48` Band-1 experts/layer).
    let full_cap = 6720usize;
    let base_per_l = 120usize;
    let ext_per_l = 48usize;
    let mut tbl = UnifiedSlotTable::new(full_cap);
    let mut lut_all = vec![-1i32; Q4_LAYERS * Q4_NUM_EXPERTS];
    for (e_start, e_cnt) in [(0usize, base_per_l), (base_per_l, ext_per_l)] {
        for li in 0..Q4_LAYERS {
            for off in 0..e_cnt {
                let eu = e_start + off;
                let su = tbl.free_slots.pop().expect("free slot") as usize;
                tbl.owner_of[su] = (li as u8, eu as u8);
                tbl.slot_of[li][eu] = su as i32;
                lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
            }
        }
    }

    // 1. Shrink VMM table from 6,720 -> 4,800 slots (`40 * 120` Band-0 boundary!).
    let unmapped = tbl.shrink_to_cap_1664b(4800, &mut lut_all);
    assert_eq!(unmapped, 1920);
    assert_eq!(tbl.cap_slots, 4800);
    // Theorem 5 & 6: Zero dangling slots >= 4,800, AND every layer 0..39 retains all 120 Band-0 experts!
    for li in 0..Q4_LAYERS {
        let mut res_cnt = 0usize;
        for eu in 0..Q4_NUM_EXPERTS {
            let sl = tbl.slot_of[li][eu];
            assert_eq!(lut_all[li * Q4_NUM_EXPERTS + eu], sl);
            if eu < base_per_l {
                assert!(
                    sl >= 0 && (sl as usize) < 4800,
                    "Band-0 expert ({li}, {eu}) lost on shrink: sl={sl}"
                );
                res_cnt += 1;
            } else {
                assert_eq!(sl, -1, "Band-1 expert ({li}, {eu}) left dangling: sl={sl}");
            }
        }
        assert_eq!(res_cnt, base_per_l);
    }

    // 2. Dual-Tier Prefill Plan on 4,800-slot Band-0 table:
    let all_layers: Vec<usize> = (0..Q4_LAYERS).collect();
    let plan = build_dual_pf_plan_1664b(&tbl.slot_of, &all_layers);
    assert_eq!(plan.max_cold_per_layer, 136);
    assert_eq!(plan.total_resident_experts, 40 * 120);
    assert_eq!(plan.total_cold_experts, 40 * 136);
    for li in 0..Q4_LAYERS {
        assert_eq!(
            plan.cold_runs[li],
            vec![ColdDmaRun1664B {
                host_start: 120,
                stage_start: 0,
                count: 136,
            }],
            "Band-0 prewarm must coalesce cold experts [120..256) into a single bulk DMA run"
        );
        // Theorem 3 & 4: Completeness, Disjointness & Bijective Signed Encoding!
        let mut seen_stage = vec![false; 136];
        for eu in 0..Q4_NUM_EXPERTS {
            let enc = plan.lut_all[li * Q4_NUM_EXPERTS + eu];
            if eu < 120 {
                assert!(enc >= 0 && (enc as usize) < 4800);
                assert_eq!(enc, tbl.slot_of[li][eu]);
            } else {
                assert!(enc < 0);
                let st_idx = (-enc - 1) as usize;
                assert!(st_idx < 136 && !seen_stage[st_idx]);
                seen_stage[st_idx] = true;
            }
        }
        assert!(seen_stage.into_iter().all(|x| x));
    }

    // 3. Re-grow 4,800 -> 6,720 slots and verify free_slots + metadata integrity + hot-freq Band-1 restore:
    tbl.freq[0][241] = 25;
    tbl.freq[0][203] = 19;
    let chosen_l0 = tbl.select_band1_restore_experts_1664b(0, 48);
    assert_eq!(chosen_l0.len(), 48);
    assert!(
        chosen_l0.contains(&203) && chosen_l0.contains(&241),
        "learned hot experts must be restored into Band 1 ahead of cold freq=0 experts"
    );
    assert!(
        chosen_l0.windows(2).all(|w| w[0] < w[1]),
        "restored Band-1 experts must be sorted ascending for H2D coalescing"
    );
    let chosen_cold_l1 = tbl.select_band1_restore_experts_1664b(1, 48);
    assert_eq!(chosen_cold_l1, (120..168).collect::<Vec<usize>>());

    let grown = tbl.grow_to_cap_1664b(6720);
    assert_eq!(grown, 1920);
    assert_eq!(tbl.cap_slots, 6720);
    assert_eq!(tbl.free_slots.len(), 1920);
    for su in 4800..6720 {
        assert_eq!(tbl.owner_of[su].0, Q4_SLOT_FREE_OWNER_1664_SSOT);
    }

    // 4. Adversarial fragmented LFU pattern (`0`-cold layer 0, `256`-cold layer 1, alternating odd/even layer 2):
    let mut frag_slots = [[-1i32; Q4_NUM_EXPERTS]; Q4_LAYERS];
    for (eu, slot_cell) in frag_slots[0].iter_mut().enumerate().take(Q4_NUM_EXPERTS) {
        *slot_cell = eu as i32; // 0 cold experts
    }
    // layer 1: all -1 -> 256 cold experts
    for eu in (0..Q4_NUM_EXPERTS).step_by(2) {
        frag_slots[2][eu] = (256 + eu) as i32; // 128 scattered cold experts
    }
    let frag_plan = build_dual_pf_plan_1664b(&frag_slots, &[0, 1, 2]);
    assert_eq!(frag_plan.cold_counts[0], 0);
    assert!(frag_plan.cold_runs[0].is_empty());
    assert_eq!(frag_plan.cold_counts[1], 256);
    assert_eq!(frag_plan.cold_runs[1].len(), 1);
    assert_eq!(frag_plan.cold_counts[2], 128);
    assert_eq!(frag_plan.cold_runs[2].len(), 128);
    assert_eq!(frag_plan.max_cold_per_layer, 256);
}

#[test]
#[ignore = "requires physical Blackwell GPU (sm_120a/sm_121a); run under compute-sanitizer --padding 65536 --error-exitcode 77"]
fn gpu_1664b_dual_w4a4_bm64_exact_memcheck_and_0ulp() {
    let ctx = CudaContextHandle::init(0).expect("CUDA context");
    let src = leansonic_core::qwen4_gpu::inline_qwen4_cuda(include_str!(
        "../../../../kernels/qwen4_sm120.cu"
    ));
    let img = compile_cuda_to_ptx_nvrtc(&src, "compute_120").expect("compile qwen4_sm120.cu");
    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
            "cuModuleLoadData(qwen4_sm120_1664b)",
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
    let f_sort = get_fn("q4_pf_moe_group_sort");
    let f_q1 = get_fn("q4_pf_quant_nvfp4_1term");
    let f_q2 = get_fn("q4_pf_quant_nvfp4_2term");
    let f_up_ref = get_fn("q4_pf_moe_nvfp4_up_w4a4_bm64");
    let f_dn_ref = get_fn("q4_pf_moe_nvfp4_down_w4a4_bm64");
    let f_up_dual = get_fn("q4_pf_moe_nvfp4_up_w4a4_bm64_dual_1664b");
    let f_dn_dual = get_fn("q4_pf_moe_nvfp4_down_w4a4_bm64_dual_1664b");
    unsafe {
        check_cu(
            (ctx.api.cuFuncSetAttribute)(f_up_ref, 8, 55_296),
            "optin(f_up_ref)",
        )
        .unwrap();
        check_cu(
            (ctx.api.cuFuncSetAttribute)(f_up_dual, 8, 55_296),
            "optin(f_up_dual)",
        )
        .unwrap();
    }

    // Exact-size allocations:
    // - Consolidated reference has `N_EXP = 16` experts (`0..16`).
    // - Exact-size VRAM pool has `CAP_POOL = 7` slots (`[0, 2, 5, 7, 10, 13, 15]`, includes slot `0`!).
    // - Exact-size Cold Stager has `CAP_STAGE = 9` slots (`[1, 3, 4, 6, 8, 9, 11, 12, 14]`, includes stage `0` -> `-1`!).
    const N_EXP: usize = 16;
    const CAP_POOL: usize = 7;
    const CAP_STAGE: usize = 9;
    const Q4_D: usize = 2048;
    const Q4_FF: usize = 512;
    const B: usize = 96;

    let make_bytes = |len: usize, salt: u64| -> Vec<u8> {
        let mut s = 0xD1B5_4A32_D192_ED03u64 ^ salt;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 24) as u8) & 0x77
            })
            .collect()
    };
    let f32_bytes = |v: &[f32]| -> &[u8] {
        unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
    };

    let gu_all = make_bytes(N_EXP * Q4_NVFP4_GU_STRIDE, 11);
    let gusc_all = make_bytes(N_EXP * Q4_NVFP4_GUSC_STRIDE, 12);
    let dn_all = make_bytes(N_EXP * Q4_NVFP4_DN_STRIDE, 13);
    let dnsc_all = make_bytes(N_EXP * Q4_NVFP4_DNSC_STRIDE, 14);
    let gusc2_all: Vec<f32> = (0..N_EXP * 2)
        .map(|i| 0.015 + 0.002 * ((i % 9) as f32))
        .collect();
    let dnsc2_all: Vec<f32> = (0..N_EXP)
        .map(|i| 0.025 + 0.003 * ((i % 7) as f32))
        .collect();

    let d_ref_gu = DeviceBuf::from_host_bytes(&ctx, &gu_all).unwrap();
    let d_ref_gusc = DeviceBuf::from_host_bytes(&ctx, &gusc_all).unwrap();
    let d_ref_gusc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&gusc2_all)).unwrap();
    let d_ref_dn = DeviceBuf::from_host_bytes(&ctx, &dn_all).unwrap();
    let d_ref_dnsc = DeviceBuf::from_host_bytes(&ctx, &dnsc_all).unwrap();
    let d_ref_dnsc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&dnsc2_all)).unwrap();

    let pool_exps = [0usize, 2, 5, 7, 10, 13, 15];
    let stage_exps = [1usize, 3, 4, 6, 8, 9, 11, 12, 14];
    let mut p_gu = vec![0u8; CAP_POOL * Q4_NVFP4_GU_STRIDE];
    let mut p_gusc = vec![0u8; CAP_POOL * Q4_NVFP4_GUSC_STRIDE];
    let mut p_gusc2 = vec![0.0f32; CAP_POOL * 2];
    let mut p_dn = vec![0u8; CAP_POOL * Q4_NVFP4_DN_STRIDE];
    let mut p_dnsc = vec![0u8; CAP_POOL * Q4_NVFP4_DNSC_STRIDE];
    let mut p_dnsc2 = vec![0.0f32; CAP_POOL];

    let mut s_gu = vec![0u8; CAP_STAGE * Q4_NVFP4_GU_STRIDE];
    let mut s_gusc = vec![0u8; CAP_STAGE * Q4_NVFP4_GUSC_STRIDE];
    let mut s_gusc2 = vec![0.0f32; CAP_STAGE * 2];
    let mut s_dn = vec![0u8; CAP_STAGE * Q4_NVFP4_DN_STRIDE];
    let mut s_dnsc = vec![0u8; CAP_STAGE * Q4_NVFP4_DNSC_STRIDE];
    let mut s_dnsc2 = vec![0.0f32; CAP_STAGE];

    let mut lut_host = [0i32; Q4_NUM_EXPERTS];
    for (sl, &eu) in pool_exps.iter().enumerate() {
        p_gu[sl * Q4_NVFP4_GU_STRIDE..(sl + 1) * Q4_NVFP4_GU_STRIDE]
            .copy_from_slice(&gu_all[eu * Q4_NVFP4_GU_STRIDE..(eu + 1) * Q4_NVFP4_GU_STRIDE]);
        p_gusc[sl * Q4_NVFP4_GUSC_STRIDE..(sl + 1) * Q4_NVFP4_GUSC_STRIDE]
            .copy_from_slice(&gusc_all[eu * Q4_NVFP4_GUSC_STRIDE..(eu + 1) * Q4_NVFP4_GUSC_STRIDE]);
        p_gusc2[sl * 2..sl * 2 + 2].copy_from_slice(&gusc2_all[eu * 2..eu * 2 + 2]);
        p_dn[sl * Q4_NVFP4_DN_STRIDE..(sl + 1) * Q4_NVFP4_DN_STRIDE]
            .copy_from_slice(&dn_all[eu * Q4_NVFP4_DN_STRIDE..(eu + 1) * Q4_NVFP4_DN_STRIDE]);
        p_dnsc[sl * Q4_NVFP4_DNSC_STRIDE..(sl + 1) * Q4_NVFP4_DNSC_STRIDE]
            .copy_from_slice(&dnsc_all[eu * Q4_NVFP4_DNSC_STRIDE..(eu + 1) * Q4_NVFP4_DNSC_STRIDE]);
        p_dnsc2[sl] = dnsc2_all[eu];
        lut_host[eu] = sl as i32;
    }
    for (st, &eu) in stage_exps.iter().enumerate() {
        s_gu[st * Q4_NVFP4_GU_STRIDE..(st + 1) * Q4_NVFP4_GU_STRIDE]
            .copy_from_slice(&gu_all[eu * Q4_NVFP4_GU_STRIDE..(eu + 1) * Q4_NVFP4_GU_STRIDE]);
        s_gusc[st * Q4_NVFP4_GUSC_STRIDE..(st + 1) * Q4_NVFP4_GUSC_STRIDE]
            .copy_from_slice(&gusc_all[eu * Q4_NVFP4_GUSC_STRIDE..(eu + 1) * Q4_NVFP4_GUSC_STRIDE]);
        s_gusc2[st * 2..st * 2 + 2].copy_from_slice(&gusc2_all[eu * 2..eu * 2 + 2]);
        s_dn[st * Q4_NVFP4_DN_STRIDE..(st + 1) * Q4_NVFP4_DN_STRIDE]
            .copy_from_slice(&dn_all[eu * Q4_NVFP4_DN_STRIDE..(eu + 1) * Q4_NVFP4_DN_STRIDE]);
        s_dnsc[st * Q4_NVFP4_DNSC_STRIDE..(st + 1) * Q4_NVFP4_DNSC_STRIDE]
            .copy_from_slice(&dnsc_all[eu * Q4_NVFP4_DNSC_STRIDE..(eu + 1) * Q4_NVFP4_DNSC_STRIDE]);
        s_dnsc2[st] = dnsc2_all[eu];
        lut_host[eu] = -(st as i32) - 1;
    }

    let plant_fault = std::env::var("PLANT_FAULT_1664B").ok().as_deref() == Some("1");
    if plant_fault {
        // Deliberately point staged cold expert `1` one slot past exact-size `CAP_STAGE = 9` stager!
        lut_host[1] = -(CAP_STAGE as i32) - 1;
    }

    let d_pgu = DeviceBuf::from_host_bytes(&ctx, &p_gu).unwrap();
    let d_pgusc = DeviceBuf::from_host_bytes(&ctx, &p_gusc).unwrap();
    let d_pgusc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&p_gusc2)).unwrap();
    let d_pdn = DeviceBuf::from_host_bytes(&ctx, &p_dn).unwrap();
    let d_pdnsc = DeviceBuf::from_host_bytes(&ctx, &p_dnsc).unwrap();
    let d_pdnsc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&p_dnsc2)).unwrap();

    let d_sgu = DeviceBuf::from_host_bytes(&ctx, &s_gu).unwrap();
    let d_sgusc = DeviceBuf::from_host_bytes(&ctx, &s_gusc).unwrap();
    let d_sgusc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&s_gusc2)).unwrap();
    let d_sdn = DeviceBuf::from_host_bytes(&ctx, &s_dn).unwrap();
    let d_sdnsc = DeviceBuf::from_host_bytes(&ctx, &s_dnsc).unwrap();
    let d_sdnsc2 = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&s_dnsc2)).unwrap();

    let lut_b: &[u8] =
        unsafe { core::slice::from_raw_parts(lut_host.as_ptr().cast::<u8>(), lut_host.len() * 4) };
    let d_lut = DeviceBuf::from_host_bytes(&ctx, lut_b).unwrap();

    let x_host: Vec<f32> = (0..B * Q4_D)
        .map(|i| ((i as f32 * 0.013).sin()) * 0.6)
        .collect();
    let mut ids_host = vec![0i32; B * Q4_TOP_K];
    for r in 0..B {
        for k in 0..Q4_TOP_K {
            ids_host[r * Q4_TOP_K + k] = ((r * 3 + k * 2) % N_EXP) as i32;
        }
    }
    let w_host: Vec<f32> = (0..B * Q4_TOP_K)
        .map(|i| 0.06 + 0.015 * ((i % Q4_TOP_K) as f32))
        .collect();

    let d_x = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&x_host)).unwrap();
    let ids_b: &[u8] =
        unsafe { core::slice::from_raw_parts(ids_host.as_ptr().cast::<u8>(), ids_host.len() * 4) };
    let d_ids = DeviceBuf::from_host_bytes(&ctx, ids_b).unwrap();
    let d_w = DeviceBuf::from_host_bytes(&ctx, f32_bytes(&w_host)).unwrap();
    let d_eo = DeviceBuf::alloc_zeroed(&ctx, 16384 * 4).unwrap();
    let d_et = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 4).unwrap();
    let d_es = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 4).unwrap();

    unsafe {
        let (mut idp, mut eo, mut et, mut es, mut pairs) = (
            d_ids.ptr,
            d_eo.ptr,
            d_et.ptr,
            d_es.ptr,
            (B * Q4_TOP_K) as i32,
        );
        let mut a_sort: [*mut c_void; 5] = [
            (&mut idp as *mut CUdeviceptr).cast(),
            (&mut eo as *mut CUdeviceptr).cast(),
            (&mut et as *mut CUdeviceptr).cast(),
            (&mut es as *mut CUdeviceptr).cast(),
            (&mut pairs as *mut i32).cast(),
        ];
        check_cu(
            (ctx.api.cuLaunchKernel)(
                f_sort,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                ctx.compute_stream,
                a_sort.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "launch(q4_pf_moe_group_sort)",
        )
        .unwrap();
    }

    for &(is_2t, emit_fp8) in &[(0i32, true), (1i32, false)] {
        let f_quant = if is_2t != 0 { f_q2 } else { f_q1 };
        let d_xc = DeviceBuf::alloc_zeroed(&ctx, B * 2048).unwrap();
        let d_xsc = DeviceBuf::alloc_zeroed(&ctx, B * 256).unwrap();
        let d_xgs = DeviceBuf::alloc_zeroed(&ctx, B * 4).unwrap();
        let d_mc_ref = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 512).unwrap();
        let d_msc_ref = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 64).unwrap();
        let d_mgs_ref = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 4).unwrap();
        let d_mc_dual = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 512).unwrap();
        let d_msc_dual = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 64).unwrap();
        let d_mgs_dual = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * 4).unwrap();

        let d_mid_ref = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * Q4_FF * 2).unwrap();
        let d_mid_dual = DeviceBuf::alloc_zeroed(&ctx, B * Q4_TOP_K * Q4_FF * 2).unwrap();
        let out_bytes = B * Q4_TOP_K * Q4_D * 2;
        let sc_bytes = B * Q4_TOP_K * 64 * 2;
        let d_out_ref = DeviceBuf::alloc_zeroed(&ctx, out_bytes).unwrap();
        let d_out_dual = DeviceBuf::alloc_zeroed(&ctx, out_bytes).unwrap();
        let d_bsc_ref = DeviceBuf::alloc_zeroed(&ctx, sc_bytes).unwrap();
        let d_bsc_dual = DeviceBuf::alloc_zeroed(&ctx, sc_bytes).unwrap();

        unsafe {
            // Quantize X:
            let (mut sp, mut oc, mut os, mut og, mut nr, mut cl, mut bf) = (
                d_x.ptr,
                d_xc.ptr,
                d_xsc.ptr,
                d_xgs.ptr,
                B as i32,
                Q4_D as i32,
                0i32,
            );
            let mut aq_x: [*mut c_void; 7] = [
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut oc as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
                (&mut og as *mut CUdeviceptr).cast(),
                (&mut nr as *mut i32).cast(),
                (&mut cl as *mut i32).cast(),
                (&mut bf as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_quant,
                    B as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    aq_x.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "quant_x",
            )
            .unwrap();

            // 1. Reference Up + QuantMid + Down:
            let (
                mut gu,
                mut gusc,
                mut gusc2,
                mut xc,
                mut xs,
                mut xg,
                mut eo,
                mut et,
                mut es,
                mut mb,
                mut t2,
                mut null_lut,
            ) = (
                d_ref_gu.ptr,
                d_ref_gusc.ptr,
                d_ref_gusc2.ptr,
                d_xc.ptr,
                d_xsc.ptr,
                d_xgs.ptr,
                d_eo.ptr,
                d_et.ptr,
                d_es.ptr,
                d_mid_ref.ptr,
                is_2t,
                0u64,
            );
            let mut a_up_ref: [*mut c_void; 12] = [
                (&mut gu as *mut CUdeviceptr).cast(),
                (&mut gusc as *mut CUdeviceptr).cast(),
                (&mut gusc2 as *mut CUdeviceptr).cast(),
                (&mut xc as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut xg as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut mb as *mut CUdeviceptr).cast(),
                (&mut t2 as *mut i32).cast(),
                (&mut null_lut as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_up_ref,
                    32,
                    1,
                    1,
                    512,
                    1,
                    1,
                    55_296,
                    ctx.compute_stream,
                    a_up_ref.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "up_ref",
            )
            .unwrap();

            let n_pairs = (B * Q4_TOP_K) as i32;
            let (mut spm, mut ocm, mut osm, mut ogm, mut nrm, mut clm, mut bfm) = (
                d_mid_ref.ptr,
                d_mc_ref.ptr,
                d_msc_ref.ptr,
                d_mgs_ref.ptr,
                n_pairs,
                Q4_FF as i32,
                1i32,
            );
            let mut aq_mr: [*mut c_void; 7] = [
                (&mut spm as *mut CUdeviceptr).cast(),
                (&mut ocm as *mut CUdeviceptr).cast(),
                (&mut osm as *mut CUdeviceptr).cast(),
                (&mut ogm as *mut CUdeviceptr).cast(),
                (&mut nrm as *mut i32).cast(),
                (&mut clm as *mut i32).cast(),
                (&mut bfm as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_quant,
                    (n_pairs as u32).div_ceil(4),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    aq_mr.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "quant_mid_ref",
            )
            .unwrap();

            let (
                mut dn,
                mut dnsc,
                mut dnsc2,
                mut mc,
                mut ms,
                mut mg,
                mut tw,
                mut eo2,
                mut et2,
                mut es2,
                mut bo,
                mut t2d,
                mut bsc,
                mut null_lut2,
            ) = (
                d_ref_dn.ptr,
                d_ref_dnsc.ptr,
                d_ref_dnsc2.ptr,
                d_mc_ref.ptr,
                d_msc_ref.ptr,
                d_mgs_ref.ptr,
                d_w.ptr,
                d_eo.ptr,
                d_et.ptr,
                d_es.ptr,
                d_out_ref.ptr,
                is_2t,
                if emit_fp8 { d_bsc_ref.ptr } else { 0 },
                0u64,
            );
            let mut a_dn_ref: [*mut c_void; 14] = [
                (&mut dn as *mut CUdeviceptr).cast(),
                (&mut dnsc as *mut CUdeviceptr).cast(),
                (&mut dnsc2 as *mut CUdeviceptr).cast(),
                (&mut mc as *mut CUdeviceptr).cast(),
                (&mut ms as *mut CUdeviceptr).cast(),
                (&mut mg as *mut CUdeviceptr).cast(),
                (&mut tw as *mut CUdeviceptr).cast(),
                (&mut eo2 as *mut CUdeviceptr).cast(),
                (&mut et2 as *mut CUdeviceptr).cast(),
                (&mut es2 as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
                (&mut t2d as *mut i32).cast(),
                (&mut bsc as *mut CUdeviceptr).cast(),
                (&mut null_lut2 as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_dn_ref,
                    64,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_dn_ref.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "dn_ref",
            )
            .unwrap();

            // 2. Dual-Tier (`UnifiedPool + ColdStager`) Up + QuantMid + Down (`#1664B`):
            let (
                mut pgu,
                mut pgusc,
                mut pgusc2,
                mut xc2,
                mut xs2,
                mut xg2,
                mut eo3,
                mut et3,
                mut es3,
                mut mb2,
                mut t2u,
                mut lutp,
                mut sgu,
                mut sgusc,
                mut sgusc2,
            ) = (
                d_pgu.ptr,
                d_pgusc.ptr,
                d_pgusc2.ptr,
                d_xc.ptr,
                d_xsc.ptr,
                d_xgs.ptr,
                d_eo.ptr,
                d_et.ptr,
                d_es.ptr,
                d_mid_dual.ptr,
                is_2t,
                d_lut.ptr,
                d_sgu.ptr,
                d_sgusc.ptr,
                d_sgusc2.ptr,
            );
            let mut a_up_dual: [*mut c_void; 15] = [
                (&mut pgu as *mut CUdeviceptr).cast(),
                (&mut pgusc as *mut CUdeviceptr).cast(),
                (&mut pgusc2 as *mut CUdeviceptr).cast(),
                (&mut xc2 as *mut CUdeviceptr).cast(),
                (&mut xs2 as *mut CUdeviceptr).cast(),
                (&mut xg2 as *mut CUdeviceptr).cast(),
                (&mut eo3 as *mut CUdeviceptr).cast(),
                (&mut et3 as *mut CUdeviceptr).cast(),
                (&mut es3 as *mut CUdeviceptr).cast(),
                (&mut mb2 as *mut CUdeviceptr).cast(),
                (&mut t2u as *mut i32).cast(),
                (&mut lutp as *mut CUdeviceptr).cast(),
                (&mut sgu as *mut CUdeviceptr).cast(),
                (&mut sgusc as *mut CUdeviceptr).cast(),
                (&mut sgusc2 as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_up_dual,
                    32,
                    1,
                    1,
                    512,
                    1,
                    1,
                    55_296,
                    ctx.compute_stream,
                    a_up_dual.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "up_dual_1664b",
            )
            .unwrap();

            let (mut spm2, mut ocm2, mut osm2, mut ogm2, mut nrm2, mut clm2, mut bfm2) = (
                d_mid_dual.ptr,
                d_mc_dual.ptr,
                d_msc_dual.ptr,
                d_mgs_dual.ptr,
                n_pairs,
                Q4_FF as i32,
                1i32,
            );
            let mut aq_md: [*mut c_void; 7] = [
                (&mut spm2 as *mut CUdeviceptr).cast(),
                (&mut ocm2 as *mut CUdeviceptr).cast(),
                (&mut osm2 as *mut CUdeviceptr).cast(),
                (&mut ogm2 as *mut CUdeviceptr).cast(),
                (&mut nrm2 as *mut i32).cast(),
                (&mut clm2 as *mut i32).cast(),
                (&mut bfm2 as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_quant,
                    (n_pairs as u32).div_ceil(4),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    aq_md.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "quant_mid_dual",
            )
            .unwrap();

            let (
                mut pdn,
                mut pdnsc,
                mut pdnsc2,
                mut mc2,
                mut ms2,
                mut mg2,
                mut tw2,
                mut eo4,
                mut et4,
                mut es4,
                mut bo2,
                mut t2dd,
                mut bsc2,
                mut lutp2,
                mut sdn,
                mut sdnsc,
                mut sdnsc2,
            ) = (
                d_pdn.ptr,
                d_pdnsc.ptr,
                d_pdnsc2.ptr,
                d_mc_dual.ptr,
                d_msc_dual.ptr,
                d_mgs_dual.ptr,
                d_w.ptr,
                d_eo.ptr,
                d_et.ptr,
                d_es.ptr,
                d_out_dual.ptr,
                is_2t,
                if emit_fp8 { d_bsc_dual.ptr } else { 0 },
                d_lut.ptr,
                d_sdn.ptr,
                d_sdnsc.ptr,
                d_sdnsc2.ptr,
            );
            let mut a_dn_dual: [*mut c_void; 17] = [
                (&mut pdn as *mut CUdeviceptr).cast(),
                (&mut pdnsc as *mut CUdeviceptr).cast(),
                (&mut pdnsc2 as *mut CUdeviceptr).cast(),
                (&mut mc2 as *mut CUdeviceptr).cast(),
                (&mut ms2 as *mut CUdeviceptr).cast(),
                (&mut mg2 as *mut CUdeviceptr).cast(),
                (&mut tw2 as *mut CUdeviceptr).cast(),
                (&mut eo4 as *mut CUdeviceptr).cast(),
                (&mut et4 as *mut CUdeviceptr).cast(),
                (&mut es4 as *mut CUdeviceptr).cast(),
                (&mut bo2 as *mut CUdeviceptr).cast(),
                (&mut t2dd as *mut i32).cast(),
                (&mut bsc2 as *mut CUdeviceptr).cast(),
                (&mut lutp2 as *mut CUdeviceptr).cast(),
                (&mut sdn as *mut CUdeviceptr).cast(),
                (&mut sdnsc as *mut CUdeviceptr).cast(),
                (&mut sdnsc2 as *mut CUdeviceptr).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_dn_dual,
                    64,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_dn_dual.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "dn_dual_1664b",
            )
            .unwrap();
        }
        ctx.sync_compute().expect("sync 1664b");
        if !plant_fault {
            let mut mid_r = vec![0u8; B * Q4_TOP_K * Q4_FF * 2];
            let mut mid_d = vec![0u8; B * Q4_TOP_K * Q4_FF * 2];
            let mut out_r = vec![0u8; out_bytes];
            let mut out_d = vec![0u8; out_bytes];
            let mut sc_r = vec![0u8; sc_bytes];
            let mut sc_d = vec![0u8; sc_bytes];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        mid_r.as_mut_ptr().cast(),
                        d_mid_ref.ptr,
                        mid_r.len(),
                    ),
                    "dtoh mid_r",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        mid_d.as_mut_ptr().cast(),
                        d_mid_dual.ptr,
                        mid_d.len(),
                    ),
                    "dtoh mid_d",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(out_r.as_mut_ptr().cast(), d_out_ref.ptr, out_bytes),
                    "dtoh out_r",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(out_d.as_mut_ptr().cast(), d_out_dual.ptr, out_bytes),
                    "dtoh out_d",
                )
                .unwrap();
                if emit_fp8 {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            sc_r.as_mut_ptr().cast(),
                            d_bsc_ref.ptr,
                            sc_bytes,
                        ),
                        "dtoh sc_r",
                    )
                    .unwrap();
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            sc_d.as_mut_ptr().cast(),
                            d_bsc_dual.ptr,
                            sc_bytes,
                        ),
                        "dtoh sc_d",
                    )
                    .unwrap();
                }
            }
            assert_eq!(mid_r, mid_d, "0-ULP mid mismatch at is_2t={is_2t}");
            assert_eq!(out_r, out_d, "0-ULP down out mismatch at is_2t={is_2t}");
            if emit_fp8 {
                assert_eq!(sc_r, sc_d, "0-ULP FP8 scale mismatch at is_2t={is_2t}");
            }
            println!(
                "[1664B-MEMCHECK] b={B} is_2t={is_2t} emit_fp8={emit_fp8}: 100% 0-ULP exact match"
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

fn run_qwen4_gen_1664b(
    gpu: &mut Qwen4GpuEngine,
    prompt: &[u32],
    n_gen: usize,
    spec_auto: bool,
) -> (Vec<u32>, usize, f64) {
    gpu.reset().expect("reset");
    let mut next = gpu.forward_prefill(prompt, true).expect("prefill");
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(n_gen);
    let mut hist = prompt.to_vec();
    let mut wins = 0usize;
    while out.len() < n_gen {
        out.push(next);
        if out.len() >= n_gen || next == QWEN_TOK_IM_END || next == QWEN_TOK_ENDOFTEXT {
            break;
        }
        if spec_auto {
            let rem = n_gen - out.len();
            let (em, _, _, _) = gpu
                .spec_decode_step(&hist, next, 15.min(rem))
                .expect("spec_decode_step");
            wins += 1;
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
    (out, wins, t0.elapsed().as_secs_f64())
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

#[derive(Clone, Default)]
struct Sample1664B {
    tok_s: f64,
    step_ms: f64,
    tok_per_win: f64,
    hit_pct: f64,
    ids: Vec<u32>,
}

#[test]
#[ignore = "requires physical 16 GB Blackwell GPU + Qwen4-35B-A3B NVFP4 & DFlash-2 weights"]
fn gpu_1664b_rtx5070ti_abba_16k_prefill_and_decode_nonregression() {
    let mod_dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("Q4_TEST_DF2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let fix_dir = std::env::var("Q4_TEST_FIXTURE_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-fixtures".to_string());

    let pf16k = load_fixture_ids(&Path::new(&fix_dir).join("pf16384.ids"));
    let struct_p = load_fixture_ids(&Path::new(&fix_dir).join("struct.ids"));
    std::env::set_var("LEANSONIC_KV", "nvfp4");
    std::env::remove_var("LEANSONIC_NVFP4_UNIFIED_CACHE");
    std::env::remove_var("LEANSONIC_Q4_PF_POOL_COOP");

    // 1. Load once with default `#1664B` (`pf_pool_coop = true`) + `load_dflash2` and verify
    //    that `load_dflash2` retains the 4,864-slot VMM Band-0 pool (`0` double-prewarm) so
    //    cold-boot first `16K` prefill runs immediately at full Dual-Tier speed!
    let mut gpu =
        Qwen4GpuEngine::load_from_dir(Path::new(&mod_dir), 16512).expect("load Qwen4GpuEngine");
    assert_eq!(gpu.spilled_layers, Q4_LAYERS);
    assert_eq!(
        gpu.bevy_unified_cap_slots_1664b(),
        Some(4864),
        "Band-0 VMM pool must be pre-allocated at load_from_dir"
    );
    assert!(gpu
        .load_dflash2(Some(Path::new(&df2_dir)))
        .expect("load df2"));
    assert_eq!(
        gpu.bevy_unified_cap_slots_1664b(),
        Some(4864),
        "load_dflash2 must retain VMM Band-0 pool instead of releasing 8.21 GiB"
    );
    gpu.tree_spec_enabled = false;
    gpu.weaver_tree_enabled = false;
    gpu.set_dflash2_curvek(true, false);

    gpu.reset().expect("reset cold_boot");
    let t_cold = Instant::now();
    let tok_cold = gpu.forward_prefill(&pf16k, true).expect("pf16k cold_boot");
    let ms_cold = t_cold.elapsed().as_secs_f64() * 1000.0;
    let tps_cold = 16384.0 * 1000.0 / ms_cold;
    println!(
        "[1664B-COLD-BOOT] cap_slots=4864 | pf16k_cold_boot={tps_cold:.2} tok/s ({ms_cold:.2} ms) | first_tok={tok_cold}"
    );
    assert!(
        ms_cold < 1050.0,
        "Cold-boot 16K prefill regressed ({ms_cold:.2} ms >= 1050 ms)"
    );

    // Pre-warm lazy `verify_snap` + `d_logits_c4` once so all 12 ABBA slots run at identical
    // steady-state decode VRAM geometry (`7,136` slots = `12,042 MiB`).
    let _ = run_qwen4_gen_1664b(&mut gpu, &struct_p, 24, false);
    let _ = run_qwen4_gen_1664b(&mut gpu, &struct_p, 48, true);

    // Workloads (all 12 slots start from full 7,136-slot decode residency):
    // 0: pf16k_post_decode (7,136-slot decode -> 16K prefill transition: full drop vs VMM tail shrink!)
    // 1: pf16k_warm        (steady-state back-to-back 16K prefill)
    // 2: solo_struct_128   (exercises VMM grow 4,800 -> 7,136 + Solo decode non-regression!)
    // 3: spec_struct_256   (exercises full 7,136-slot DFlash-2 speculative verify non-regression!)
    let labels = [
        "pf16k_post_decode",
        "pf16k_warm",
        "solo_struct_128",
        "spec_struct_256",
    ];
    let mut samples_a: Vec<Vec<Sample1664B>> = (0..labels.len()).map(|_| Vec::new()).collect();
    let mut samples_b: Vec<Vec<Sample1664B>> = (0..labels.len()).map(|_| Vec::new()).collect();

    let schedule = [
        false, true, true, false, false, true, true, false, false, true, true, false,
    ];

    for (slot_idx, &is_arm_b) in schedule.iter().enumerate() {
        gpu.set_pf_pool_coop_1664b(is_arm_b);
        let pre_slots = gpu
            .ensure_full_decode_pool_1664b()
            .expect("ensure full decode pool")
            .expect("unified pool present");
        assert!(
            pre_slots >= 6720,
            "expected full decode pool before slot {slot_idx}, got {pre_slots}"
        );
        let arm_tag = if is_arm_b {
            "B_1664B_VMM_DUAL_PF"
        } else {
            "A_1664A_FULL_STAGE"
        };
        let dst = if is_arm_b {
            &mut samples_b
        } else {
            &mut samples_a
        };

        // 0. Post-decode 16K prefill (from full 7,136-slot decode residency!)
        gpu.reset().expect("reset pf16k 0");
        let t0 = Instant::now();
        let tok0 = gpu.forward_prefill(&pf16k, true).expect("pf16k 0");
        let ms0 = t0.elapsed().as_secs_f64() * 1000.0;
        dst[0].push(Sample1664B {
            tok_s: 16384.0 * 1000.0 / ms0,
            step_ms: ms0,
            tok_per_win: 16384.0,
            ids: vec![tok0],
            ..Default::default()
        });
        assert_eq!(tok0, tok_cold, "0-ULP mismatch cold_boot vs post_decode");

        // 1. Warm 16K prefill
        gpu.reset().expect("reset pf16k 1");
        let t1 = Instant::now();
        let tok1 = gpu.forward_prefill(&pf16k, true).expect("pf16k 1");
        let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
        dst[1].push(Sample1664B {
            tok_s: 16384.0 * 1000.0 / ms1,
            step_ms: ms1,
            tok_per_win: 16384.0,
            ids: vec![tok1],
            ..Default::default()
        });

        // 2. Solo 1 struct_128 (triggers VMM re-grow 4,800 -> 7,136 on Arm B, or full realloc on Arm A!)
        let _ = run_qwen4_gen_1664b(&mut gpu, &struct_p, 24, false);
        let s0 = gpu.bevy_stats().unwrap_or_default();
        let (ids_solo, wins_solo, dt_solo) = run_qwen4_gen_1664b(&mut gpu, &struct_p, 128, false);
        let s1 = gpu.bevy_stats().unwrap_or_default();
        let h_solo = s1.cache_hits.saturating_sub(s0.cache_hits);
        let m_solo = s1.cache_misses.saturating_sub(s0.cache_misses);
        let dec_solo = (ids_solo.len().saturating_sub(1)) as f64;
        dst[2].push(Sample1664B {
            tok_s: dec_solo / dt_solo,
            step_ms: dt_solo * 1000.0 / wins_solo.max(1) as f64,
            tok_per_win: 1.0,
            hit_pct: 100.0 * h_solo as f64 / (h_solo + m_solo).max(1) as f64,
            ids: ids_solo,
        });

        // 3. Spec 1 --spec auto struct_256
        let _ = run_qwen4_gen_1664b(&mut gpu, &struct_p, 48, true);
        let s2 = gpu.bevy_stats().unwrap_or_default();
        let (ids_spec, wins_spec, dt_spec) = run_qwen4_gen_1664b(&mut gpu, &struct_p, 256, true);
        let s3 = gpu.bevy_stats().unwrap_or_default();
        let h_spec = s3.cache_hits.saturating_sub(s2.cache_hits);
        let m_spec = s3.cache_misses.saturating_sub(s2.cache_misses);
        let dec_spec = (ids_spec.len().saturating_sub(1)) as f64;
        dst[3].push(Sample1664B {
            tok_s: dec_spec / dt_spec,
            step_ms: dt_spec * 1000.0 / wins_spec.max(1) as f64,
            tok_per_win: dec_spec / wins_spec.max(1) as f64,
            hit_pct: 100.0 * h_spec as f64 / (h_spec + m_spec).max(1) as f64,
            ids: ids_spec,
        });

        let k = dst[1].len() - 1;
        println!(
            "[1664B-SLOT {:02} {arm_tag}] pre_slots={pre_slots} | pf16k_post_dec={:.1} ({:.1}ms) | pf16k_warm={:.1} ({:.1}ms) | solo_struct={:.1} (hit={:.1}%) | spec_struct256={:.1} (step={:.2}ms tok/w={:.2} hit={:.1}%)",
            slot_idx,
            dst[0][k].tok_s,
            dst[0][k].step_ms,
            dst[1][k].tok_s,
            dst[1][k].step_ms,
            dst[2][k].tok_s,
            dst[2][k].hit_pct,
            dst[3][k].tok_s,
            dst[3][k].step_ms,
            dst[3][k].tok_per_win,
            dst[3][k].hit_pct,
        );
    }

    drop(gpu);

    println!("\n==================== #1664B N=6 INTERLEAVED ABBA SUMMARY ====================");
    for (wi, &label) in labels.iter().enumerate() {
        assert_eq!(samples_a[wi].len(), 6);
        assert_eq!(samples_b[wi].len(), 6);
        let ref_ids = &samples_a[wi][0].ids;
        for s in &samples_a[wi] {
            assert_eq!(&s.ids, ref_ids, "Arm A drift on {label}");
        }
        for s in &samples_b[wi] {
            assert_eq!(&s.ids, ref_ids, "0-ULP mismatch Arm B vs Arm A on {label}");
        }
        let med_a = median_f64(samples_a[wi].iter().map(|s| s.tok_s).collect());
        let med_b = median_f64(samples_b[wi].iter().map(|s| s.tok_s).collect());
        let step_a = median_f64(samples_a[wi].iter().map(|s| s.step_ms).collect());
        let step_b = median_f64(samples_b[wi].iter().map(|s| s.step_ms).collect());
        let tpw_a = median_f64(samples_a[wi].iter().map(|s| s.tok_per_win).collect());
        let tpw_b = median_f64(samples_b[wi].iter().map(|s| s.tok_per_win).collect());
        let hit_a = median_f64(samples_a[wi].iter().map(|s| s.hit_pct).collect());
        let hit_b = median_f64(samples_b[wi].iter().map(|s| s.hit_pct).collect());
        let wins_b = samples_b[wi]
            .iter()
            .zip(samples_a[wi].iter())
            .filter(|(b, a)| b.tok_s > a.tok_s)
            .count();
        let pct = (med_b / med_a - 1.0) * 100.0;
        println!(
            "[1664B-ABBA] {label:<24} | A={med_a:8.2} -> B={med_b:8.2} tok/s ({pct:+6.2}%, {wins_b}/6 wins) | step: {step_a:6.2} -> {step_b:6.2} ms | tok/w: {tpw_a:7.2} -> {tpw_b:7.2} | hit: {hit_a:5.1}% -> {hit_b:5.1}%"
        );
    }
}
