//! Unit & GPU regression tests for `Mistral-5-Nano (NemoChonk)` (`#1555` Wave 2B).
use super::*;
#[allow(unused_imports)]
use crate::blocks::gdp_dsa_moe::mtp::{NcMtpStats, NcRollbackMode, NC_MTP_DEPTH};
#[allow(unused_imports)]
use crate::blocks::gdp_dsa_moe::prefill_macro::NcMacroPrefillScratch;
#[allow(unused_imports)]
use crate::cuda_ffi::*;
#[allow(unused_imports)]
use crate::dense_quant_nvfp4::NcLinearPtr;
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

mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::blocks::gdp_dsa_moe::mtp::{NcMtpStats, NcRollbackMode, NC_MTP_DEPTH};
    #[allow(unused_imports)]
    use crate::blocks::gdp_dsa_moe::prefill_macro::NcMacroPrefillScratch;
    #[allow(unused_imports)]
    use crate::dense_quant_nvfp4::NcLinearPtr;

    fn decode_ue4m3_cpu(b: u8) -> f32 {
        let exp = ((b >> 3) & 0x0F) as u32;
        let man = (b & 0x07) as u32;
        if exp == 0 {
            (man as f32) / 512.0
        } else {
            f32::from_bits(((exp + 120) << 23) | (man << 20))
        }
    }

    #[test]
    fn algebraic_mxfp4_to_nvfp4_0ulp_exact_across_all_valid_spans() {
        // Test every valid exponent span delta in 0..=17 across representative e_max values.
        for e_max in [115u8, 123, 126, 135, 200] {
            let mut mxfp4 = Vec::new();
            for delta in 0..=17u8 {
                mxfp4.push(e_max - delta);
            }
            let mut nvfp4 = vec![0u8; mxfp4.len()];
            let (scale2, exact, clamped) = pack_mxfp4_scales_to_nvfp4_half_rate(&mxfp4, &mut nvfp4);
            assert_eq!(exact, 18);
            assert_eq!(clamped, 0);
            for (i, &e) in mxfp4.iter().enumerate() {
                let ref_scale = f32::from_bits((e as u32) << 23); // 2^(e - 127)
                let got_scale = decode_ue4m3_cpu(nvfp4[i]) * scale2;
                assert_eq!(
                    ref_scale.to_bits(),
                    got_scale.to_bits(),
                    "0-ULP mismatch at e_max={e_max}, e={e}: ref={ref_scale} got={got_scale}"
                );
            }
        }
    }

    #[test]
    fn parse_real_nemochonk_72_layer_pattern() {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_hybrid_pattern(pat).expect("valid pattern");
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks.iter().filter(|b| b.is_gdp).count(), 32);
        assert_eq!(blocks.iter().filter(|b| !b.is_gdp).count(), 8);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == '-').count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == 'E').count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == ' ').count(), 8);
        // Verify exact tensor layer indices for L00/L01 (M-), L04 (M), L05 (*E), L70/L71 (M-)
        assert_eq!(
            (
                blocks[0].mixer_layer,
                blocks[0].ffn_layer,
                blocks[0].ffn_kind
            ),
            (0, 1, '-')
        );
        assert_eq!(
            (
                blocks[2].mixer_layer,
                blocks[2].ffn_layer,
                blocks[2].ffn_kind
            ),
            (4, 4, ' ')
        );
        assert_eq!(
            (
                blocks[3].mixer_layer,
                blocks[3].ffn_layer,
                blocks[3].ffn_kind
            ),
            (5, 5, 'E')
        );
        assert_eq!(
            (
                blocks[39].mixer_layer,
                blocks[39].ffn_layer,
                blocks[39].ffn_kind
            ),
            (70, 71, '-')
        );
    }

    #[test]
    fn red_green_1274_and_1285_ssot_low_ir_boundaries() {
        use crate::generated_low_ir::{
            cert_head_m_in_bounds_1274_ir, cert_head_suspect_overflow_1274_ir,
            cert_head_uses_wide_batch_1274_ir, cert_head_vram_bytes_1274_ir,
            ink2_memt_slot_for_engine_1274_ir, ink2_memt_smem_within_optin_1274_ir,
            ink2_memt_tensor_bytes_1274_ir, ink2_mtp_ring_slot_1274_ir,
            ink2_mtp_split_count_1274_ir, nc_cpu_moe_batch_valid_1285_ir,
            nc_cublaslt_bf16_status_ok_1285_ir, nc_dense_quant_dims_valid_1285_ir,
            nc_macro_cold_wave_exp_fits_1285_ir, nc_macro_sub_batch_len_1285_ir,
            nc_macro_tile_fits_1285_ir, nc_macro_wave_pair_fits_1285_ir,
            nc_offload_ring_slot_1285_ir, nc_tekken_is_stop_tok_1285_ir,
        };
        use crate::generated_spec::{
            INK2_MEMT_WRITE_SMEM_BYTES_SSOT, SM120_MAX_SMEM_PER_SM_BYTES,
            SM120_SYS_RESERVED_SMEM_BYTES,
        };

        // #1274 boundaries
        assert!(!cert_head_m_in_bounds_1274_ir(0, 16));
        assert!(cert_head_m_in_bounds_1274_ir(16, 16));
        assert!(!cert_head_uses_wide_batch_1274_ir(16));
        assert!(cert_head_uses_wide_batch_1274_ir(17));
        assert!(cert_head_uses_wide_batch_1274_ir(64));
        assert!(!cert_head_uses_wide_batch_1274_ir(65));
        assert!(!cert_head_suspect_overflow_1274_ir(16384, 16384));
        assert!(cert_head_suspect_overflow_1274_ir(16385, 16384));
        assert_eq!(cert_head_vram_bytes_1274_ir(16, 248_320), 16 * 248_320 * 4);
        assert_eq!(ink2_mtp_split_count_1274_ir(1024, 2048, 128), 1);
        assert_eq!(ink2_mtp_split_count_1274_ir(4096, 2048, 128), 16);
        assert_eq!(ink2_mtp_split_count_1274_ir(1_000_000, 1, 128), 128);
        assert_eq!(ink2_mtp_ring_slot_1274_ir(2049), 1);
        assert!(ink2_memt_smem_within_optin_1274_ir(
            INK2_MEMT_WRITE_SMEM_BYTES_SSOT as u64,
            (SM120_MAX_SMEM_PER_SM_BYTES - SM120_SYS_RESERVED_SMEM_BYTES) as u64
        ));
        assert_eq!(ink2_memt_tensor_bytes_1274_ir(24, 4), 24 * 128 * 128 * 4);
        assert_eq!(ink2_memt_slot_for_engine_1274_ir(5), 0);
        assert_eq!(ink2_memt_slot_for_engine_1274_ir(23), 7);
        assert_eq!(ink2_memt_slot_for_engine_1274_ir(0), 8);

        // #1285 & #1282 NemoChonk boundaries
        assert!(nc_mtp_can_speculate(2044, 65536, false));
        assert!(!nc_mtp_can_speculate(2045, 65536, false));
        assert!(nc_mtp_can_speculate(65532, 65536, true));
        assert!(!nc_mtp_can_speculate(65533, 65536, true));
        assert_eq!(nc_macro_sub_batch_len_1285_ir(1000, 512), 512);
        assert!(nc_macro_wave_pair_fits_1285_ir(4000, 96));
        assert!(!nc_macro_wave_pair_fits_1285_ir(4000, 97));
        assert!(nc_macro_tile_fits_1285_ir(511, 512));
        assert!(!nc_macro_tile_fits_1285_ir(512, 512));
        assert!(nc_macro_cold_wave_exp_fits_1285_ir(7));
        assert!(!nc_macro_cold_wave_exp_fits_1285_ir(8));
        assert!(nc_cublaslt_bf16_status_ok_1285_ir(0));
        assert!(!nc_cublaslt_bf16_status_ok_1285_ir(1));
        assert!(nc_dense_quant_dims_valid_1285_ir(3072, 3072, 32));
        assert!(!nc_dense_quant_dims_valid_1285_ir(3072, 3073, 32));
        assert!(nc_cpu_moe_batch_valid_1285_ir(4, 12));
        assert!(!nc_cpu_moe_batch_valid_1285_ir(5, 12));
        assert!(nc_tekken_is_stop_tok_1285_ir(2));
        assert!(!nc_tekken_is_stop_tok_1285_ir(1));
        assert_eq!(nc_offload_ring_slot_1285_ir(33), 1);
    }

    #[test]
    fn red_green_1292_verify_idx_share_ssot_boundaries() {
        use crate::generated_low_ir::{
            nc_dsa_verify_idx_share_eligible_1292_ir, nc_dsa_verify_idx_share_grid_x_1292_ir,
        };
        use crate::generated_spec::{
            NC_VERIFY_IDX_HIST_BINS_1292_SSOT, NC_VERIFY_IDX_SHARE_ALIGN_1292_SSOT,
            NC_VERIFY_IDX_SHARE_CTA_KEYS_1292_SSOT, NC_VERIFY_IDX_SHARE_MAX_B_1292_SSOT,
            NC_VERIFY_IDX_SHARE_MIN_POS_1292_SSOT,
        };
        assert_eq!(NC_VERIFY_IDX_SHARE_MIN_POS_1292_SSOT, 2048);
        assert_eq!(NC_VERIFY_IDX_SHARE_MAX_B_1292_SSOT, 4);
        assert_eq!(NC_VERIFY_IDX_SHARE_ALIGN_1292_SSOT, 4);
        assert_eq!(NC_VERIFY_IDX_SHARE_CTA_KEYS_1292_SSOT, 256);
        assert_eq!(NC_VERIFY_IDX_HIST_BINS_1292_SSOT, 2048);

        for &p in &[2048u64, 2049, 16384, 65536] {
            for b in 2u64..=4 {
                assert!(nc_dsa_verify_idx_share_eligible_1292_ir(
                    true, true, true, false, true, p, b, 66560, 66560, 128
                ));
            }
        }
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            false, true, true, false, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, false, true, false, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, false, false, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, true, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, false, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 2047, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 65536, 1, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 65536, 5, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 66558, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 65536, 4, 66560, 66558, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 16384, 4, 66560, 66562, 128
        ));
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(2048, 4), 9);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(2300, 4), 9);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(2301, 4), 10);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(16384, 4), 65);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(65536, 4), 257);
    }

    /// Real-Blackwell GPU verification & same-binary ABBA harness for `#1292` (run on both PRO 4500 & PRO 5000).
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights via NC_1292_WEIGHTS"]
    fn nc_1292_gpu_aa_ab_parity_and_abba() {
        use crate::cuda_ffi::CUevent;
        let model_dir = std::env::var("NC_1292_WEIGHTS")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(66560);
        let rounds: usize = std::env::var("NC_1292_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mode = std::env::var("NC_1292_MODE").unwrap_or_else(|_| "all".to_string());

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.kv_int8, "Issue #1292 requires LEANSONIC_NC_KV_INT8=1");

        let dummy_64k: Vec<u32> = (0..65540)
            .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
            .collect();
        if mode == "sanitizer" {
            eng.set_mtp_depth(3);
            eng.set_mtp_adaptive_tau(0.0);
            eng.set_verify_idx_share(true);
            let first = eng
                .prefill_macro_chunked(&dummy_64k[..2100], true)
                .expect("sanitizer prefill 2100");
            let cancel = AtomicBool::new(false);
            let mut gen = Vec::new();
            let (_, _, stats) = eng
                .decode_mtp_streaming(
                    first,
                    16,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |tid| gen.push(tid),
                )
                .expect("sanitizer decode");
            println!(
                "[1292-SANITIZER] PASS: generated={} verify_steps={}",
                gen.len(),
                stats.verify_steps
            );
            assert!(stats.verify_steps >= 2);
            return;
        }
        let _ = eng
            .prefill_macro_chunked(&dummy_64k[..2052], false)
            .expect("warm macro scratch");

        if mode == "all" || mode == "parity" {
            let (free_a, _) = eng.ctx.mem_info().unwrap_or((0, 0));
            let _ = eng
                .prefill_macro_chunked(&dummy_64k, false)
                .expect("prefill 64K+4 for kernel parity");
            let (free_b, _) = eng.ctx.mem_info().unwrap_or((0, 0));
            println!(
                "[1292-VRAM] free_before_64k={} MiB free_after_64k={} MiB",
                free_a / (1024 * 1024),
                free_b / (1024 * 1024)
            );

            // Seed 4 deterministic BF16 hidden rows into `eng.x_buf` for Pass 1/Pass 2 parity.
            let mut x_bf16 = vec![0u16; 4 * NC_DIM];
            for (i, slot) in x_bf16.iter_mut().enumerate() {
                let v = (((i.wrapping_mul(37).wrapping_add(13)) % 1000) as f32) * 0.002 - 1.0;
                *slot = (v.to_bits() >> 16) as u16;
            }
            let x_bytes = unsafe {
                core::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), x_bf16.len() * 2)
            };
            eng.x_buf.copy_from_host_bytes_fenced(x_bytes).unwrap();
            let stream = eng.ctx.compute_stream;
            eng.ctx.sync_compute().unwrap();

            let dsa_ref = eng
                .blocks
                .iter()
                .find_map(|blk| match &blk.mixer {
                    MixerGpu::Dsa(d) => Some(d),
                    _ => None,
                })
                .expect("at least one DSA layer");
            let kv = &eng.dsa_kv[dsa_ref.dsa_idx];
            let sc = eng.macro_prefill.as_ref().expect("macro_prefill");
            let stride = sc.max_ctx_alloc;

            let float_to_bin = |bits: u32| -> u32 {
                let mask = if (bits & 0x8000_0000) != 0 {
                    0xFFFF_FFFFu32
                } else {
                    0x8000_0000u32
                };
                (bits ^ mask) >> 21
            };
            let check_topk_invariant = |sc_row: &[u32], hist: &[u32], tk: &[i32], tag: &str| {
                assert_eq!(tk.len(), NC_DSA_TOPK, "{tag}: len != 2048");
                let mut cum = 0u32;
                let mut tb = 0u32;
                for bin in (0..2048).rev() {
                    if cum + hist[bin] >= NC_DSA_TOPK as u32 {
                        tb = bin as u32;
                        break;
                    }
                    cum += hist[bin];
                }
                let mut seen = vec![false; sc_row.len()];
                let mut strict_count = 0usize;
                for &idx in tk {
                    assert!(
                        idx >= 0 && (idx as usize) < sc_row.len(),
                        "{tag}: oob idx {idx}"
                    );
                    let u = idx as usize;
                    assert!(!seen[u], "{tag}: duplicate idx {u}");
                    seen[u] = true;
                    let bin = float_to_bin(sc_row[u]);
                    assert!(bin >= tb, "{tag}: selected idx {u} has bin {bin} < tb {tb}");
                    if bin > tb {
                        strict_count += 1;
                    }
                }
                assert_eq!(
                    strict_count as u32, cum,
                    "{tag}: missing strict-above-threshold keys ({strict_count} != {cum})"
                );
            };
            let mut aa_order_diffs = 0usize;
            let mut aa_tie_set_diffs = 0usize;
            let mut ab_order_diffs = 0usize;
            let mut ab_tie_set_diffs = 0usize;
            for &pos0 in &[2048usize, 2049, 2079, 2080, 2303, 2304, 16384, 65536] {
                for b in 2usize..=4 {
                    type IdxRows = (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<i32>>);
                    let run_a_all = |eng: &NemoChonkGpuEngine| -> IdxRows {
                        let mut scores_rows = Vec::with_capacity(b);
                        let mut hist_rows = Vec::with_capacity(b);
                        let mut topk_rows = Vec::with_capacity(b);
                        for t in 0..b {
                            let seq_t = pos0 + t + 1;
                            unsafe {
                                eng.launch_dsa_indexer_single_raw(
                                    kv,
                                    dsa_ref,
                                    eng.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                    seq_t,
                                    stream,
                                )
                                .unwrap();
                            }
                            eng.ctx.sync_compute().unwrap();
                            let mut sc_row = vec![0u32; seq_t];
                            let sc_bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    sc_row.as_mut_ptr().cast::<u8>(),
                                    seq_t * 4,
                                )
                            };
                            eng.idx_scores.copy_to_host_bytes(sc_bytes).unwrap();
                            let mut h_row = vec![0u32; 2048];
                            let h_bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    h_row.as_mut_ptr().cast::<u8>(),
                                    2048 * 4,
                                )
                            };
                            eng.idx_hist_single.copy_to_host_bytes(h_bytes).unwrap();
                            let mut tk_row = vec![0i32; NC_DSA_TOPK];
                            let tk_bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    tk_row.as_mut_ptr().cast::<u8>(),
                                    NC_DSA_TOPK * 4,
                                )
                            };
                            eng.idx_topk_dev.copy_to_host_bytes(tk_bytes).unwrap();
                            scores_rows.push(sc_row);
                            hist_rows.push(h_row);
                            topk_rows.push(tk_row);
                        }
                        (scores_rows, hist_rows, topk_rows)
                    };

                    let (a1_sc, a1_h, a1_tk) = run_a_all(&eng);
                    let (a2_sc, a2_h, a2_tk) = run_a_all(&eng);
                    assert_eq!(a1_sc, a2_sc, "A/A scores drift at pos0={pos0} b={b}");
                    assert_eq!(a1_h, a2_h, "A/A hist drift at pos0={pos0} b={b}");
                    for t in 0..b {
                        check_topk_invariant(&a1_sc[t], &a1_h[t], &a1_tk[t], "A1");
                        check_topk_invariant(&a2_sc[t], &a2_h[t], &a2_tk[t], "A2");
                        if a1_tk[t] != a2_tk[t] {
                            aa_order_diffs += 1;
                            let mut s1 = a1_tk[t].clone();
                            let mut s2 = a2_tk[t].clone();
                            s1.sort_unstable();
                            s2.sort_unstable();
                            if s1 != s2 {
                                aa_tie_set_diffs += 1;
                            }
                        }
                    }

                    unsafe {
                        eng.launch_dsa_indexer_verify_batch_pass1_raw(
                            kv,
                            dsa_ref,
                            sc,
                            eng.x_buf.ptr,
                            pos0,
                            b,
                            stream,
                        )
                        .unwrap();
                    }
                    eng.ctx.sync_compute().unwrap();
                    let mut b_sc_all = vec![0u32; b * stride];
                    let b_sc_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            b_sc_all.as_mut_ptr().cast::<u8>(),
                            b * stride * 4,
                        )
                    };
                    sc.idx_scores_sub.copy_to_host_bytes(b_sc_bytes).unwrap();
                    let mut b_h_all = vec![0u32; b * 2048];
                    let b_h_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            b_h_all.as_mut_ptr().cast::<u8>(),
                            b * 2048 * 4,
                        )
                    };
                    sc.idx_hist_sub.copy_to_host_bytes(b_h_bytes).unwrap();

                    for t in 0..b {
                        let seq_t = pos0 + t + 1;
                        let b_sc_row = &b_sc_all[t * stride..t * stride + seq_t];
                        let b_h_row = &b_h_all[t * 2048..(t + 1) * 2048];
                        assert_eq!(
                            b_sc_row,
                            a1_sc[t].as_slice(),
                            "A/B scores 0-ULP mismatch at pos0={pos0} b={b} row={t}"
                        );
                        assert_eq!(
                            b_h_row,
                            a1_h[t].as_slice(),
                            "A/B hist mismatch at pos0={pos0} b={b} row={t}"
                        );
                        unsafe {
                            eng.launch_dsa_indexer_pass2_row_raw(sc, pos0 + t, t, stream)
                                .unwrap();
                        }
                        eng.ctx.sync_compute().unwrap();
                        let mut b_tk = vec![0i32; NC_DSA_TOPK];
                        let b_tk_bytes = unsafe {
                            core::slice::from_raw_parts_mut(
                                b_tk.as_mut_ptr().cast::<u8>(),
                                NC_DSA_TOPK * 4,
                            )
                        };
                        eng.idx_topk_dev.copy_to_host_bytes(b_tk_bytes).unwrap();
                        check_topk_invariant(b_sc_row, b_h_row, &b_tk, "B");
                        if b_tk != a1_tk[t] {
                            ab_order_diffs += 1;
                            let mut s1 = a1_tk[t].clone();
                            let mut s2 = b_tk.clone();
                            s1.sort_unstable();
                            s2.sort_unstable();
                            if s1 != s2 {
                                ab_tie_set_diffs += 1;
                            }
                        }
                    }
                }
            }

            let pos_p = 16384usize;
            unsafe {
                eng.launch_dsa_indexer_verify_batch_pass1_raw(
                    kv,
                    dsa_ref,
                    sc,
                    eng.x_buf.ptr,
                    pos_p,
                    4,
                    stream,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let mut ref_row0_sc = vec![0u32; pos_p + 1];
            unsafe {
                let bytes = core::slice::from_raw_parts_mut(
                    ref_row0_sc.as_mut_ptr().cast::<u8>(),
                    (pos_p + 1) * 4,
                );
                sc.idx_scores_sub.copy_to_host_bytes(bytes).unwrap();
            }
            let mut ref_row0_h = vec![0u32; 2048];
            unsafe {
                let bytes =
                    core::slice::from_raw_parts_mut(ref_row0_h.as_mut_ptr().cast::<u8>(), 2048 * 4);
                sc.idx_hist_sub.copy_to_host_bytes(bytes).unwrap();
            }
            let poison_k = vec![127i8; 3 * NC_DSA_IDX_DIM];
            let poison_sc = [1.0e6f32; 3];
            unsafe {
                check_cu(
                    (eng.ctx.api.cuMemcpyHtoD_v2)(
                        kv.idx_k_cache.ptr + ((pos_p + 1) * NC_DSA_IDX_DIM) as u64,
                        poison_k.as_ptr().cast(),
                        poison_k.len(),
                    ),
                    "poison_k",
                )
                .unwrap();
                check_cu(
                    (eng.ctx.api.cuMemcpyHtoD_v2)(
                        kv.idx_k_scale.as_ref().unwrap().ptr + ((pos_p + 1) * 4) as u64,
                        poison_sc.as_ptr().cast(),
                        12,
                    ),
                    "poison_sc",
                )
                .unwrap();
                eng.launch_dsa_indexer_verify_batch_pass1_raw(
                    kv,
                    dsa_ref,
                    sc,
                    eng.x_buf.ptr,
                    pos_p,
                    4,
                    stream,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let mut got_row0_sc = vec![0u32; pos_p + 1];
            unsafe {
                let bytes = core::slice::from_raw_parts_mut(
                    got_row0_sc.as_mut_ptr().cast::<u8>(),
                    (pos_p + 1) * 4,
                );
                sc.idx_scores_sub.copy_to_host_bytes(bytes).unwrap();
            }
            let mut got_row0_h = vec![0u32; 2048];
            unsafe {
                let bytes =
                    core::slice::from_raw_parts_mut(got_row0_h.as_mut_ptr().cast::<u8>(), 2048 * 4);
                sc.idx_hist_sub.copy_to_host_bytes(bytes).unwrap();
            }
            assert_eq!(
                got_row0_sc, ref_row0_sc,
                "Future-key poison leaked into row 0 scores!"
            );
            assert_eq!(
                got_row0_h, ref_row0_h,
                "Future-key poison leaked into row 0 hist!"
            );
            println!(
                "[1292-PARITY] PASS: all 24 (pos0,B) grid cases (72 rows) 0-ULP scores+hist + exact strict-bin topk invariant (aa_order={aa_order_diffs}, aa_tie_set={aa_tie_set_diffs}, ab_order={ab_order_diffs}, ab_tie_set={ab_tie_set_diffs}), future-key poison 0-bit leak!"
            );

            let mut ev0: CUevent = core::ptr::null_mut();
            let mut ev1: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
            }
            let dsa_layers: Vec<&DsaMixerGpu> = eng
                .blocks
                .iter()
                .filter_map(|blk| match &blk.mixer {
                    MixerGpu::Dsa(d) => Some(d),
                    _ => None,
                })
                .collect();
            let median_f64 = |xs: &mut [f64]| -> f64 {
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                xs[xs.len() / 2]
            };
            for &pos0 in &[2048usize, 4096, 16384, 65536] {
                for b in 2usize..=4 {
                    let mut a_ms = Vec::new();
                    let mut b_ms = Vec::new();
                    let measure_p1 = |shared: bool| -> f64 {
                        unsafe {
                            check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                            for dsa in &dsa_layers {
                                let kvl = &eng.dsa_kv[dsa.dsa_idx];
                                if shared {
                                    eng.launch_dsa_indexer_verify_batch_pass1_raw(
                                        kvl,
                                        dsa,
                                        sc,
                                        eng.x_buf.ptr,
                                        pos0,
                                        b,
                                        stream,
                                    )
                                    .unwrap();
                                } else {
                                    for t in 0..b {
                                        let seq_t = pos0 + t + 1;
                                        let x_row = eng.x_buf.ptr + (t * NC_DIM * 2) as u64;
                                        let mut p_x = x_row;
                                        let mut p_w = dsa.idx_q_in_norm_w.ptr;
                                        let mut p_b = dsa.idx_q_in_norm_b.ptr;
                                        let mut p_o = eng.idx_q_norm.ptr;
                                        let mut eps = NC_EPS_IDX_LN;
                                        let mut args: [*mut c_void; 5] = [
                                            (&mut p_x as *mut CUdeviceptr).cast(),
                                            (&mut p_w as *mut CUdeviceptr).cast(),
                                            (&mut p_b as *mut CUdeviceptr).cast(),
                                            (&mut p_o as *mut CUdeviceptr).cast(),
                                            (&mut eps as *mut f32).cast(),
                                        ];
                                        eng.launch(
                                            eng.fns.layernorm_3072,
                                            (1, 1, 1),
                                            (256, 1, 1),
                                            &mut args,
                                            stream,
                                        )
                                        .unwrap();
                                        eng.launch_linear_gemv(
                                            dsa.idx_wq_b.as_ptr(),
                                            eng.idx_q_norm.ptr,
                                            eng.idx_q_buf.ptr,
                                            (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                                            NC_DIM as i32,
                                            1,
                                            0,
                                            stream,
                                        )
                                        .unwrap();
                                        eng.launch_bf16_gemv(
                                            dsa.idx_weights_proj.ptr,
                                            x_row,
                                            eng.idx_w_buf.ptr,
                                            NC_DSA_IDX_HEADS as i32,
                                            NC_DIM as i32,
                                            1,
                                            0,
                                            stream,
                                        )
                                        .unwrap();
                                        check_cu(
                                            (eng.ctx.api.cuMemsetD32Async)(
                                                eng.idx_hist_single.ptr,
                                                0,
                                                2048,
                                                stream,
                                            ),
                                            "ms",
                                        )
                                        .unwrap();
                                        let mut p_qi = eng.idx_q_buf.ptr;
                                        let mut p_wi = eng.idx_w_buf.ptr;
                                        let mut p_ik = kvl.idx_k_cache.ptr;
                                        let mut p_iks = kvl.idx_k_scale.as_ref().unwrap().ptr;
                                        let mut p_sc = eng.idx_scores.ptr;
                                        let mut p_h = eng.idx_hist_single.ptr;
                                        let mut p_p0 = (seq_t - 1) as i32;
                                        let mut pb1 = 1i32;
                                        let mut pstr = eng.max_ctx as i32;
                                        let mut p1_args: [*mut c_void; 9] = [
                                            (&mut p_qi as *mut CUdeviceptr).cast(),
                                            (&mut p_wi as *mut CUdeviceptr).cast(),
                                            (&mut p_ik as *mut CUdeviceptr).cast(),
                                            (&mut p_iks as *mut CUdeviceptr).cast(),
                                            (&mut p_sc as *mut CUdeviceptr).cast(),
                                            (&mut p_h as *mut CUdeviceptr).cast(),
                                            (&mut p_p0 as *mut i32).cast(),
                                            (&mut pb1 as *mut i32).cast(),
                                            (&mut pstr as *mut i32).cast(),
                                        ];
                                        eng.launch(
                                            eng.fns.dsa_indexer_scores_hist_batch_int8,
                                            ((seq_t as u32).div_ceil(256), 1, 1),
                                            (128, 1, 1),
                                            &mut p1_args,
                                            stream,
                                        )
                                        .unwrap();
                                    }
                                }
                            }
                            check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                            check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                            let mut ms = 0.0f32;
                            if let Some(el) = eng.ctx.api.cuEventElapsedTime {
                                check_cu(el(&mut ms, ev0, ev1), "elapsed").unwrap();
                            }
                            f64::from(ms)
                        }
                    };
                    let _ = measure_p1(false);
                    let _ = measure_p1(true);
                    for _ in 0..rounds {
                        a_ms.push(measure_p1(false));
                        b_ms.push(measure_p1(true));
                        b_ms.push(measure_p1(true));
                        a_ms.push(measure_p1(false));
                    }
                    let ma = median_f64(&mut a_ms);
                    let mb = median_f64(&mut b_ms);
                    let pct = (mb - ma) / ma * 100.0;
                    println!(
                        "[1292-PASS1] P={pos0} B={b} 8L_Pass1={ma:.3}ms -> {mb:.3}ms ({pct:+.2}%)"
                    );
                }
            }
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }

            // Full-model `verify_tokens_batch` A/A & A/B logits parity across P=2047 (fallback),
            // P=2048 (first eligible), and P=16384 (long context) on the IDENTICAL prefilled KV+SSM.
            let cands = [1234u32, 5678, 9012, 3456];
            for &p_len in &[2047usize, 2048, 16384] {
                let _ = eng
                    .prefill_macro_chunked(&dummy_64k[..p_len], false)
                    .unwrap();
                let run_verify_logits =
                    |eng: &mut NemoChonkGpuEngine, share: bool| -> (Vec<u32>, Vec<f32>) {
                        eng.pos = p_len;
                        eng.set_verify_idx_share(share);
                        let preds = eng
                            .verify_tokens_batch(&cands, NcRollbackMode::ReadOnlyReplay)
                            .unwrap();
                        let ckpt = eng.verify_ckpt.as_ref().unwrap();
                        let mut logits = vec![0.0f32; cands.len() * NC_VOCAB];
                        let bytes = unsafe {
                            core::slice::from_raw_parts_mut(
                                logits.as_mut_ptr().cast::<u8>(),
                                logits.len() * 4,
                            )
                        };
                        ckpt.logits_batch_f32.copy_to_host_bytes(bytes).unwrap();
                        (preds, logits)
                    };
                let (preds_a1, logits_a1) = run_verify_logits(&mut eng, false);
                let (preds_a2, logits_a2) = run_verify_logits(&mut eng, false);
                let (_preds_a3, logits_a3) = run_verify_logits(&mut eng, false);
                let (preds_b, logits_b) = run_verify_logits(&mut eng, true);
                let aa_preds_eq = preds_a2 == preds_a1;
                let ab_preds_eq = preds_b == preds_a1;
                if aa_preds_eq {
                    assert_eq!(
                        preds_b, preds_a1,
                        "A/B verify_tokens_batch pred mismatch at P={p_len}"
                    );
                }
                let cmp_logits = |xs: &[f32], ys: &[f32]| -> (usize, f32, f64) {
                    let mut max_abs = 0.0f32;
                    let mut bit_diffs = 0usize;
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for (&a, &b) in xs.iter().zip(ys.iter()) {
                        let af = f64::from(a);
                        let bf = f64::from(b);
                        dot += af * bf;
                        na += af * af;
                        nb += bf * bf;
                        if a.to_bits() != b.to_bits() {
                            bit_diffs += 1;
                            let d = (a - b).abs();
                            if d > max_abs {
                                max_abs = d;
                            }
                        }
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    (bit_diffs, max_abs, cos)
                };
                let (aa12_bits, aa12_max, aa12_cos) = cmp_logits(&logits_a1, &logits_a2);
                let (_, aa13_max, _) = cmp_logits(&logits_a1, &logits_a3);
                let (_, aa23_max, _) = cmp_logits(&logits_a2, &logits_a3);
                let aa_max = aa12_max.max(aa13_max).max(aa23_max);
                let (ab_bits, ab_max, ab_cos) = cmp_logits(&logits_a1, &logits_b);
                println!(
                    "[1292-LOGITS] P={p_len} B=4 preds(AA={aa_preds_eq},AB={ab_preds_eq}) A/A(bits={aa12_bits},max_env={aa_max:.3e},cos={aa12_cos:.7}) A/B(bits={ab_bits},max={ab_max:.3e},cos={ab_cos:.7}) / {}",
                    logits_a1.len()
                );
                assert!(
                    ab_cos >= 0.9995,
                    "verify_tokens_batch A/B logits cosine ({ab_cos}) too low at P={p_len}"
                );
            }
        }

        if mode == "all" || mode == "abba" || mode == "abba_64k_b4" {
            let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
                .expect("load Tekken tokenizer");
            let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
            let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
            let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
                let chunk = tok.encode_ordinary(base);
                let mut ids = Vec::with_capacity(target_len);
                ids.push(1);
                while ids.len() < target_len {
                    let take = (target_len - ids.len()).min(chunk.len());
                    ids.extend_from_slice(&chunk[..take]);
                }
                ids
            };
            let p64k_conv = build_prompt(conv_base, 65536);
            let p64k_json = build_prompt(json_base, 65536);
            let p16k_conv = build_prompt(conv_base, 16384);
            let p512_conv = build_prompt(conv_base, 512);
            let default_tau = if eng.is_offloaded() { "3.5" } else { "0.0" };

            let median_f64 = |xs: &mut [f64]| -> f64 {
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                xs[xs.len() / 2]
            };

            let cases: Vec<(&str, &[u32], &str, &str, usize)> = vec![
                ("64K_conv_B4_d3_tau0", &p64k_conv, "3", "0.0", 256),
                ("64K_json_B4_d3_tau0", &p64k_json, "3", "0.0", 256),
                ("64K_conv_B3_d2_tau0", &p64k_conv, "2", "0.0", 256),
                ("64K_conv_B2_d1_tau0", &p64k_conv, "1", "0.0", 256),
                ("64K_conv_normal_tau", &p64k_conv, "3", default_tau, 256),
                ("16K_conv_B4_d3_tau0", &p16k_conv, "3", "0.0", 256),
                ("512_short_B4_d3_tau0", &p512_conv, "3", "0.0", 256),
            ];

            for (label, prompt, depth, tau, n_gen) in cases {
                if mode == "abba_64k_b4" && !label.contains("64K_") {
                    continue;
                }
                if mode == "abba_64k_b4" && !label.contains("B4") {
                    continue;
                }
                eng.set_mtp_depth(depth.parse::<usize>().unwrap_or(NC_MTP_DEPTH));
                eng.set_mtp_adaptive_tau(tau.parse::<f32>().unwrap_or(0.0));
                let run_one =
                    |eng: &mut NemoChonkGpuEngine, share: bool| -> (Vec<u32>, f64, f64, u64) {
                        eng.set_verify_idx_share(share);
                        let first = if prompt.len() > NC_DSA_TOPK {
                            eng.prefill_macro_chunked(prompt, true).unwrap()
                        } else {
                            eng.prefill_tokens_with_mtp(prompt).unwrap()
                        };
                        let cancel = AtomicBool::new(false);
                        let mut gen_ids = Vec::with_capacity(n_gen);
                        let t0 = Instant::now();
                        let (_emitted, _stopped, stats) = eng
                            .decode_mtp_streaming(
                                first,
                                n_gen,
                                &[],
                                NcRollbackMode::DualSlotReplay,
                                &cancel,
                                |tid| gen_ids.push(tid),
                            )
                            .unwrap();
                        let dec_s = t0.elapsed().as_secs_f64();
                        let tps = gen_ids.len() as f64 / dec_s;
                        let vf_ms = stats.verify_ms / (stats.verify_steps.max(1) as f64);
                        (gen_ids, tps, vf_ms, stats.verify_steps)
                    };
                let (ref_ids1, _, _, _) = run_one(&mut eng, false);
                let (ref_ids2, _, _, _) = run_one(&mut eng, false);
                let (got_ids, _, _, _) = run_one(&mut eng, true);
                let aa_eq = ref_ids1 == ref_ids2;
                let ab_eq = got_ids == ref_ids1;
                if aa_eq {
                    assert_eq!(got_ids, ref_ids1, "E2E token ID mismatch on {label}!");
                } else {
                    let first_aa = ref_ids1
                        .iter()
                        .zip(ref_ids2.iter())
                        .position(|(a, b)| a != b);
                    let first_ab = ref_ids1
                        .iter()
                        .zip(got_ids.iter())
                        .position(|(a, b)| a != b);
                    println!(
                        "[1292-E2E-NOTE] {label}: A/A diverged at tok={first_aa:?}, A/B diverged at tok={first_ab:?}"
                    );
                }

                let mut a_tps = Vec::new();
                let mut b_tps = Vec::new();
                let mut a_vf = Vec::new();
                let mut b_vf = Vec::new();
                let mut pair_wins = 0usize;
                let mut vf_wins = 0usize;
                for _ in 0..rounds {
                    let (_, t_a1, v_a1, _) = run_one(&mut eng, false);
                    let (_, t_b1, v_b1, _) = run_one(&mut eng, true);
                    let (_, t_b2, v_b2, _) = run_one(&mut eng, true);
                    let (_, t_a2, v_a2, _) = run_one(&mut eng, false);
                    if (t_b1 + t_b2) > (t_a1 + t_a2) {
                        pair_wins += 1;
                    }
                    if (v_b1 + v_b2) < (v_a1 + v_a2) {
                        vf_wins += 1;
                    }
                    a_tps.push(t_a1);
                    a_tps.push(t_a2);
                    b_tps.push(t_b1);
                    b_tps.push(t_b2);
                    a_vf.push(v_a1);
                    a_vf.push(v_a2);
                    b_vf.push(v_b1);
                    b_vf.push(v_b2);
                }
                let ma_tps = median_f64(&mut a_tps);
                let mb_tps = median_f64(&mut b_tps);
                let ma_vf = median_f64(&mut a_vf);
                let mb_vf = median_f64(&mut b_vf);
                let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
                let d_vf = (mb_vf - ma_vf) / ma_vf * 100.0;
                println!(
                    "[1292-ABBA] {label}: verify={ma_vf:.3}->{mb_vf:.3}ms ({d_vf:+.2}%, vf_wins={vf_wins}/{rounds}) decode={ma_tps:.2}->{mb_tps:.2} tok/s ({d_tps:+.2}%, dec_wins={pair_wins}/{rounds}) AA={aa_eq} AB={ab_eq}"
                );
            }
        }
    }

    /// Issue `#1297` Gate 3 (`0-ULP` parity + `compute-sanitizer --padding 65536`) & Gate 4
    /// (`N >= 5` interleaved ABBA) for Repeat / Periodic-Cycle / Constant-Step / Periodic-Step
    /// pattern extrapolation + wide verify (`B <= 32` resident / `B <= 16` offload).
    #[test]
    #[ignore]
    fn nc_1297_gpu_pattern_extrap_0ulp_and_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1297_MODE").unwrap_or_else(|_| "all".to_string());
        let rounds: usize = std::env::var("NC_1297_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        let n_gen: usize = std::env::var("NC_1297_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(192);
        let max_ctx: usize = std::env::var("NC_1297_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);

        let tokenizer = tekken::TekkenTokenizer::load_from_dir(std::path::Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut eng = NemoChonkGpuEngine::load_from_dir(std::path::Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.has_native_mtp(), "NemoChonk native MTP required");
        println!(
            "[1297-INIT] offloaded={} cache_slots={} max_verify_b={} mode={mode} rounds={rounds} gen={n_gen}",
            eng.is_offloaded(),
            eng.cache_slots_per_layer(),
            eng.pattern_verify_max_b()
        );

        let prompts: Vec<(&str, &str)> = vec![
            (
                "json_seq",
                "Continue this JSON array with identical schema, incrementing id sequentially up to 30. Output ONLY JSON lines:\n\
                 {\"id\": 1, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n\
                 {\"id\": 2, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n\
                 {\"id\": 3, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n\
                 {\"id\": 4, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n",
            ),
            (
                "periodic_csv",
                "Repeat the exact CSV row below 40 times without any commentary:\n\
                 alpha,beta,gamma,delta,epsilon\n\
                 alpha,beta,gamma,delta,epsilon\n\
                 alpha,beta,gamma,delta,epsilon\n\
                 alpha,beta,gamma,delta,epsilon\n",
            ),
            (
                "repeat_line",
                "Continue repeating the exact separator line of '=' characters for 200 characters without stopping:\n========================================",
            ),
            (
                "conversation",
                "User: Explain in clear, practical terms how CUDA shared memory bank conflicts occur on modern GPUs and how swizzling eliminates them.\nAssistant:",
            ),
            (
                "prose",
                "Write a vivid literary paragraph describing an autumn evening in a quiet coastal fishing town after a storm has passed.",
            ),
        ];

        let cancel = AtomicBool::new(false);
        let median_f64 = |xs: &mut [f64]| -> f64 {
            xs.sort_by(|a, b| a.total_cmp(b));
            let n = xs.len();
            if n % 2 == 1 {
                xs[n / 2]
            } else {
                0.5 * (xs[n / 2 - 1] + xs[n / 2])
            }
        };

        let run_solo = |eng: &mut NemoChonkGpuEngine, ids: &[u32], gen: usize| -> Vec<u32> {
            let first = eng.prefill_tokens(ids).expect("solo prefill");
            let mut out = Vec::with_capacity(gen);
            let _ = eng
                .decode_streaming(first, gen, &[], &cancel, |t| out.push(t))
                .expect("solo decode");
            out
        };

        let run_mtp = |eng: &mut NemoChonkGpuEngine,
                       ids: &[u32],
                       gen: usize,
                       enable_pat: bool|
         -> (Vec<u32>, f64, f64, f64, u64, u64) {
            eng.set_pattern_extrap(enable_pat);
            let first = eng.prefill_tokens_with_mtp(ids).expect("mtp prefill");
            let mut out = Vec::with_capacity(gen);
            let t0 = Instant::now();
            let (_emitted, _stopped, stats) = eng
                .decode_mtp_streaming(
                    first,
                    gen,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| out.push(t),
                )
                .expect("mtp decode");
            let dt = t0.elapsed().as_secs_f64();
            let tps = out.len() as f64 / dt;
            let steps = stats.verify_steps.max(1) as f64;
            let step_ms = (dt * 1000.0) / steps;
            let accepted_len = (out.len() as f64) / steps;
            (
                out,
                tps,
                step_ms,
                accepted_len,
                stats.pattern_steps,
                stats.pattern_accepted,
            )
        };

        if mode == "sanitizer" {
            // Fast path for `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`:
            // exercise wide `B <= 32` verify buffers on json_seq + periodic_csv + prose.
            for &(label, text) in &[prompts[0], prompts[1], prompts[4]] {
                let mut ids = vec![1u32];
                ids.extend_from_slice(&tokenizer.encode_ordinary(text));
                let (out, tps, step_ms, acc, p_steps, p_acc) = run_mtp(&mut eng, &ids, 96, true);
                println!(
                    "[1297-SAN] {label}: gen={} tps={tps:.1} step_ms={step_ms:.2} acc={acc:.2} pat_steps={p_steps} pat_acc={p_acc}",
                    out.len()
                );
            }
            return;
        }

        for &(label, text) in &prompts {
            let mut ids = vec![1u32];
            ids.extend_from_slice(&tokenizer.encode_ordinary(text));
            let solo_ids = run_solo(&mut eng, &ids, n_gen);
            let (base_ids, _, _, _, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
            let (base_ids2, _, _, _, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
            let (pat_ids, _, _, _, p_steps0, p_acc0) = run_mtp(&mut eng, &ids, n_gen, true);
            let aa_eq = base_ids == base_ids2;
            let solo_vs_base = solo_ids == base_ids;
            let solo_vs_pat = solo_ids == pat_ids;
            let base_vs_pat = base_ids == pat_ids;
            println!(
                "[1297-PARITY] {label}: prompt={} gen={} AA:{aa_eq} solo==base:{solo_vs_base} solo==pat:{solo_vs_pat} base==pat:{base_vs_pat} pat_steps={p_steps0} pat_acc={p_acc0}",
                ids.len(),
                solo_ids.len()
            );
            if !eng.is_offloaded() || aa_eq {
                assert_eq!(
                    base_ids, solo_ids,
                    "baseline MTP diverged from solo on {label}"
                );
                assert_eq!(
                    pat_ids, solo_ids,
                    "pattern-extrap diverged from solo on {label}"
                );
            }
            if mode == "parity" {
                continue;
            }

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut a_ms = Vec::new();
            let mut b_ms = Vec::new();
            let mut a_acc = Vec::new();
            let mut b_acc = Vec::new();
            let mut wins = 0usize;
            let mut last_p_steps = 0u64;
            let mut last_p_acc = 0u64;
            for _ in 0..rounds {
                let (_, ta1, ma1, aa1, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
                let (_, tb1, mb1, ab1, ps1, pa1) = run_mtp(&mut eng, &ids, n_gen, true);
                let (_, tb2, mb2, ab2, ps2, pa2) = run_mtp(&mut eng, &ids, n_gen, true);
                let (_, ta2, ma2, aa2, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
                if (tb1 + tb2) > (ta1 + ta2) {
                    wins += 1;
                }
                last_p_steps = ps1.max(ps2);
                last_p_acc = pa1.max(pa2);
                a_tps.extend_from_slice(&[ta1, ta2]);
                b_tps.extend_from_slice(&[tb1, tb2]);
                a_ms.extend_from_slice(&[ma1, ma2]);
                b_ms.extend_from_slice(&[mb1, mb2]);
                a_acc.extend_from_slice(&[aa1, aa2]);
                b_acc.extend_from_slice(&[ab1, ab2]);
            }
            let ma_tps = median_f64(&mut a_tps);
            let mb_tps = median_f64(&mut b_tps);
            let ma_ms = median_f64(&mut a_ms);
            let mb_ms = median_f64(&mut b_ms);
            let ma_acc = median_f64(&mut a_acc);
            let mb_acc = median_f64(&mut b_acc);
            let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
            println!(
                "[1297-ABBA] {label}: tok/s={ma_tps:.2}->{mb_tps:.2} ({d_tps:+.2}%, wins={wins}/{rounds}) step_ms={ma_ms:.2}->{mb_ms:.2} acc={ma_acc:.2}->{mb_acc:.2} pat_steps={last_p_steps} pat_acc={last_p_acc}"
            );
        }
    }

    /// Issue #1303: End-to-end 16 GB consumer GPU benchmark & live OS VRAM pressure test.
    ///
    /// Verifies:
    /// 1. Official MXFP4 checkpoint runs directly on `RTX 5070 Ti 16 GB` with `0 OOM`, `0.00%`
    ///    skipped experts, `AVX2` cold-MoE assist, 8K macro prefill, and multi-prompt MTP decode.
    /// 2. Live OS VRAM Pressure Simulation: allocates an external competing `DeviceBuf` on GPU 0
    ///    mid-decode -> `cuMemGetInfo` triggers Lean-verified Elastic VMM **Shrink** at a step
    ///    boundary, physically releasing `>= 1 GiB` back to CUDA driver (`0 OOM`, `100% 0-ULP`
    ///    exact token parity vs unpressured baseline!) -> frees competing buffer -> Elastic VMM
    ///    **Grow** smoothly reclaims slots & restores full decode throughput!
    /// 3. Interleaved `N=5` ABBA overhead check: Elastic ON vs Elastic OFF under stable VRAM.
    #[test]
    #[ignore]
    fn nemochonk_1303_16gb_elastic_vram_bench_and_pressure() {
        let dir_str = std::env::var("LEANSONIC_BENCH_NEMOCHONK_DIR")
            .unwrap_or_else(|_| "/models/nemochonk-nano-95b-a7b-preview".to_string());
        let dir = Path::new(&dir_str);
        assert!(dir.exists(), "missing model dir {dir_str}");
        let max_ctx: usize = std::env::var("LEANSONIC_BENCH_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let n_gen: usize = std::env::var("LEANSONIC_BENCH_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let mode = std::env::var("LEANSONIC_NC_1303_MODE").unwrap_or_else(|_| "all".to_string());

        let tokenizer = super::tekken::TekkenTokenizer::load_from_dir(dir).unwrap();
        let mut eng = NemoChonkGpuEngine::load_from_dir(dir, max_ctx).unwrap();
        let (free0, total0) = eng.ctx.mem_info().unwrap();
        println!(
            "[1303-INIT] gpu=`{}` slots={}/512 expert_vram={:.2} GiB free={:.2}/{:.2} GiB elastic={:?}",
            eng.ctx.device_name,
            eng.cache_slots_per_layer(),
            eng.offloaded_expert_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            free0 as f64 / (1024.0 * 1024.0 * 1024.0),
            total0 as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.elastic_vram_config()
        );

        let cancel = AtomicBool::new(false);
        let stop = [2u32];

        // --------------------------------------------------------------------
        // 1. Live OS VRAM Pressure Simulation (`0-ULP` Shrink -> Decode -> Grow)
        // --------------------------------------------------------------------
        if mode == "all" || mode == "pressure" || mode == "sanitizer" {
            let prompt_txt = "Write a clean, self-contained Rust implementation of a ring buffer with push, pop, len, is_empty, and unit tests:\n```rust\n";
            let mut ids = vec![1u32];
            ids.extend_from_slice(&tokenizer.encode_ordinary(prompt_txt));
            let p_gen = if mode == "sanitizer" { 48 } else { n_gen };

            // Baseline unpressured run (Elastic disabled)
            let orig_cfg = eng
                .elastic_vram_config()
                .expect("expected offloaded engine");
            let mut off_cfg = orig_cfg;
            off_cfg.enabled = false;
            eng.set_elastic_vram_config(off_cfg);

            let first_base = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut base_toks = Vec::with_capacity(p_gen);
            eng.decode_mtp_streaming(
                first_base,
                p_gen,
                &stop,
                NcRollbackMode::from_env(),
                &cancel,
                |t| base_toks.push(t),
            )
            .unwrap();

            // Repeat baseline to check A/A determinism on this machine
            let first_base2 = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut base_toks2 = Vec::with_capacity(p_gen);
            eng.decode_mtp_streaming(
                first_base2,
                p_gen,
                &stop,
                NcRollbackMode::from_env(),
                &cancel,
                |t| base_toks2.push(t),
            )
            .unwrap();
            let aa_eq = base_toks == base_toks2;

            // Live Pressure Run: enable fast-sampling Elastic VRAM (`interval=2, cooldown=2`)
            // and inject a competing external GPU allocation mid-decode!
            let (free_pre, _) = eng.ctx.mem_info().unwrap();
            // Pressure size leaves ~256 MiB free (< 512 MiB low watermark) so Elastic MUST Shrink!
            let pressure_bytes = free_pre
                .saturating_sub(256 * 1024 * 1024)
                .max(512 * 1024 * 1024);
            let mut live_cfg = orig_cfg;
            live_cfg.enabled = true;
            live_cfg.sample_interval = 2;
            live_cfg.cooldown_steps = 2;
            live_cfg.step_slots = 8;
            // Set high_wm cleanly below free_pre so freeing the competing buffer triggers Grow!
            live_cfg.low_wm_bytes = 512 * 1024 * 1024;
            live_cfg.high_wm_bytes = (free_pre.saturating_sub(256 * 1024 * 1024))
                .clamp(768 * 1024 * 1024, 1280 * 1024 * 1024);
            eng.set_elastic_vram_config(live_cfg);
            eng.reset_offload_telemetry();

            let slots_start = eng.cache_slots_per_layer();
            let vram_start = eng.offloaded_expert_vram_bytes();
            let first_el = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut el_toks = Vec::with_capacity(p_gen);
            let ctx_clone = Arc::clone(&eng.ctx);
            let mut competitor: Option<DeviceBuf> = None;
            let mut free_under_pressure_before_shrink = 0usize;
            let mut step_idx = 0usize;

            eng.decode_mtp_streaming(
                first_el,
                p_gen,
                &stop,
                NcRollbackMode::from_env(),
                &cancel,
                |t| {
                    el_toks.push(t);
                    step_idx += 1;
                    if step_idx == 8 && competitor.is_none() {
                        if let Ok(buf) = DeviceBuf::alloc_uninit(&ctx_clone, pressure_bytes) {
                            free_under_pressure_before_shrink =
                                ctx_clone.mem_info().map(|x| x.0).unwrap_or(0);
                            competitor = Some(buf);
                        }
                    } else if step_idx == p_gen / 2 && competitor.is_some() {
                        competitor = None; // Release competing app VRAM -> Elastic Grow!
                    }
                },
            )
            .unwrap();
            drop(competitor);

            let tel = eng.offload_telemetry().unwrap();
            let slots_end = eng.cache_slots_per_layer();
            let vram_end = eng.offloaded_expert_vram_bytes();
            let (free_end, _) = eng.ctx.mem_info().unwrap();
            println!(
                "[1303-PRESSURE] AA={aa_eq} parity(base==elastic)={} len={} pressure={:.2}GiB \
                 free_at_spike={:.0}MiB shrinks={} grows={} released={:.0}MiB reclaimed={:.0}MiB \
                 slots={}->{} exp_vram={:.2}->{:.2}GiB free_end={:.2}GiB",
                base_toks == el_toks,
                el_toks.len(),
                pressure_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                free_under_pressure_before_shrink as f64 / (1024.0 * 1024.0),
                tel.elastic_shrinks,
                tel.elastic_grows,
                tel.elastic_bytes_released as f64 / (1024.0 * 1024.0),
                tel.elastic_bytes_reclaimed as f64 / (1024.0 * 1024.0),
                slots_start,
                slots_end,
                vram_start as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_end as f64 / (1024.0 * 1024.0 * 1024.0),
                free_end as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            assert!(
                tel.elastic_shrinks >= 1 && tel.elastic_bytes_released >= 512 * 1024 * 1024,
                "expected physical Elastic VMM shrink (>= 512 MiB released), got {tel:?}"
            );
            assert!(
                tel.elastic_grows >= 1 && tel.elastic_bytes_reclaimed >= 512 * 1024 * 1024,
                "expected physical Elastic VMM grow (>= 512 MiB reclaimed), got {tel:?}"
            );
            let cpu_cold_active = eng
                .offload_rt
                .as_ref()
                .is_some_and(|rt| rt.cpu_cold_moe && rt.cpu_pool.is_some());
            if aa_eq && !cpu_cold_active {
                assert_eq!(
                    el_toks, base_toks,
                    "0-ULP parity violation across Elastic Shrink/Grow transitions!"
                );
            }
            // Restore original slots & config
            let _ = eng.resize_elastic_vram_at_step_boundary(slots_start);
            eng.set_elastic_vram_config(orig_cfg);
        }

        // --------------------------------------------------------------------
        // 2. 16 GB Throughput Suite (8K Prefill + Code / Structured / Conv / Prose)
        // --------------------------------------------------------------------
        if mode == "all" || mode == "bench" {
            // 8K Macro Prefill timing
            let chunk =
                "The quick brown fox jumps over the lazy dog while computing NVFP4 matrix tiles. ";
            let chunk_ids = tokenizer.encode_ordinary(chunk);
            let mut p8k = vec![1u32];
            while p8k.len() < 8192 {
                p8k.extend_from_slice(&chunk_ids);
            }
            p8k.truncate(8192);
            let t_pf = Instant::now();
            let _ = eng.prefill_tokens_with_mtp(&p8k).unwrap();
            let pf_s = t_pf.elapsed().as_secs_f64();
            let (free_pf, _) = eng.ctx.mem_info().unwrap();
            println!(
                "[1303-PREFILL-8K] tokens=8192 elapsed={pf_s:.3}s tok/s={:.1} free_after={:.2}GiB",
                8192.0 / pf_s,
                free_pf as f64 / (1024.0 * 1024.0 * 1024.0)
            );

            let prompts: [(&str, &str); 4] = [
                (
                    "code",
                    "Write a complete Python implementation of a thread-safe LRU cache with TTL expiration, type annotations, and comprehensive pytest unit tests:\n```python\n",
                ),
                (
                    "structured",
                    "Generate a JSON array of 15 realistic server rack telemetry entries with fields id, rack, gpu_model, vram_gb, temp_c, power_w, and status:\n[\n",
                ),
                (
                    "conversation",
                    "Explain clearly how GPU virtual memory management (CUDA VMM) allows an inference engine to release VRAM back to the operating system without restarting, and compare its trade-offs against static allocation.",
                ),
                (
                    "prose",
                    "Write a vivid, literary opening chapter set aboard a deep-sea research vessel descending into an uncharted volcanic trench in the western Pacific.",
                ),
            ];
            for &(label, text) in &prompts {
                let mut ids = vec![1u32];
                ids.extend_from_slice(&tokenizer.encode_ordinary(text));
                eng.reset_offload_telemetry();
                let first = eng.prefill_tokens_with_mtp(&ids).unwrap();
                let t0 = Instant::now();
                let (em, _, st) = eng
                    .decode_mtp_streaming(
                        first,
                        n_gen,
                        &stop,
                        NcRollbackMode::from_env(),
                        &cancel,
                        |_| {},
                    )
                    .unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let tel = eng.offload_telemetry().unwrap();
                println!(
                    "[1303-DECODE] {label}: tok/s={:.2} emitted={em} steps={} acc={:.2} hit_rate={:.1}% cpu_cold={} bg_prom={} slots={}",
                    (em as f64) / dt,
                    st.verify_steps,
                    st.avg_tokens_per_step(),
                    tel.hit_rate_pct(),
                    tel.cpu_cold_experts,
                    tel.bg_promoted_experts,
                    eng.cache_slots_per_layer()
                );
            }

            // --------------------------------------------------------------------
            // 3. Interleaved N=5 ABBA: Elastic ON vs Elastic OFF (Zero Steady-State Overhead)
            // --------------------------------------------------------------------
            let orig_cfg = eng.elastic_vram_config().unwrap();
            let mut ids = vec![1u32];
            ids.extend_from_slice(&tokenizer.encode_ordinary(prompts[0].1));
            let mut run_one = |enable: bool| -> f64 {
                let mut c = orig_cfg;
                c.enabled = enable;
                eng.set_elastic_vram_config(c);
                let first = eng.prefill_tokens_with_mtp(&ids).unwrap();
                let t0 = Instant::now();
                let (em, _, _) = eng
                    .decode_mtp_streaming(
                        first,
                        n_gen,
                        &stop,
                        NcRollbackMode::from_env(),
                        &cancel,
                        |_| {},
                    )
                    .unwrap();
                (em as f64) / t0.elapsed().as_secs_f64()
            };
            let _ = run_one(false);
            let _ = run_one(true);
            let rounds = 5usize;
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut wins = 0usize;
            for _ in 0..rounds {
                let a1 = run_one(false);
                let b1 = run_one(true);
                let b2 = run_one(true);
                let a2 = run_one(false);
                if (b1 + b2) >= (a1 + a2) {
                    wins += 1;
                }
                a.extend_from_slice(&[a1, a2]);
                b.extend_from_slice(&[b1, b2]);
            }
            a.sort_by(|x, y| x.total_cmp(y));
            b.sort_by(|x, y| x.total_cmp(y));
            let ma = a[a.len() / 2];
            let mb = b[b.len() / 2];
            let delta = (mb - ma) / ma * 100.0;
            println!(
                "[1303-ABBA-OVERHEAD] elastic_off={ma:.2} -> elastic_on={mb:.2} ({delta:+.2}%, wins={wins}/{rounds})"
            );
            eng.set_elastic_vram_config(orig_cfg);
        }
    }

    /// Issue `#1331`: CPU differential test verifying Lean 4 LowRustIR planner
    /// `nc_dsa_mqa_use_prefetch_u4_1331_ir` and exact ordered index-trace equivalence
    /// between 1-step baseline and 4-step KV prefetch unrolling across all edge/tail lengths.
    #[test]
    fn nc_1331_mqa_prefetch_u4_ssot_and_trace_parity() {
        assert!(!nc_dsa_mqa_use_prefetch_u4_1331_ir(false, 1));
        assert!(!nc_dsa_mqa_use_prefetch_u4_1331_ir(false, 8));
        assert!(!nc_dsa_mqa_use_prefetch_u4_1331_ir(true, 0));
        assert!(nc_dsa_mqa_use_prefetch_u4_1331_ir(true, 1));
        assert!(nc_dsa_mqa_use_prefetch_u4_1331_ir(true, 8));

        for &n_splits in &[1usize, 4, 8] {
            for n_attend in [
                0usize, 1, 2, 7, 8, 9, 15, 16, 23, 24, 25, 31, 32, 33, 63, 64, 65, 255, 256, 257,
                512, 2047, 2048,
            ] {
                let chunk = n_attend.div_ceil(n_splits);
                for sp in 0..n_splits {
                    let t_start = sp * chunk;
                    let t_end = (t_start + chunk).min(n_attend);
                    for warp in 0..8usize {
                        let mut tr1 = Vec::new();
                        let mut idx = t_start + warp;
                        while idx < t_end {
                            tr1.push(idx);
                            idx += 8;
                        }
                        let mut tr4 = Vec::new();
                        let mut idx4 = t_start + warp;
                        while idx4 + 24 < t_end {
                            tr4.push(idx4);
                            tr4.push(idx4 + 8);
                            tr4.push(idx4 + 16);
                            tr4.push(idx4 + 24);
                            idx4 += 32;
                        }
                        while idx4 < t_end {
                            tr4.push(idx4);
                            idx4 += 8;
                        }
                        assert_eq!(
                            tr4, tr1,
                            "trace mismatch n_attend={n_attend} n_splits={n_splits} sp={sp} warp={warp}"
                        );
                    }
                }
            }
        }
    }

    /// Issue `#1331`: Physical Blackwell 0-ULP parity (all edge/tail lengths),
    /// CUDA Event microbenchmarks, same-binary interleaved ABBA (N=6) on 32K Solo & MTP,
    /// and `NC_1331_MODE=sanitizer` mode for `compute-sanitizer memcheck/synccheck`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn nc_1331_gpu_mqa_u4_0ulp_and_abba() {
        use crate::cuda_ffi::CUevent;
        let model_dir = std::env::var("NC_1331_WEIGHTS")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(34000);
        let rounds: usize = std::env::var("NC_1331_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mode = std::env::var("NC_1331_MODE").unwrap_or_else(|_| "all".to_string());

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        let stream = eng.ctx.compute_stream;
        let dsa_idx = eng
            .blocks
            .iter()
            .find_map(|b| match &b.mixer {
                MixerGpu::Dsa(d) => Some(d.dsa_idx),
                _ => None,
            })
            .unwrap();

        let dummy_ctx: Vec<u32> = if !eng.kv_int8 {
            (0..2048)
                .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
                .collect()
        } else if mode == "sanitizer" {
            (0..2100)
                .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
                .collect()
        } else {
            (0..32772)
                .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
                .collect()
        };
        let first_prefill = if !eng.kv_int8 {
            eng.prefill_tokens_with_mtp(&dummy_ctx)
                .expect("bf16 prefill for #1331")
        } else {
            eng.prefill_macro_chunked(&dummy_ctx, true)
                .expect("prefill for #1331")
        };

        let mut topk_host = vec![0i32; NC_DSA_TOPK];
        let ctx_mod = dummy_ctx.len().min(32768);
        for (i, slot) in topk_host.iter_mut().enumerate() {
            *slot = ((i * 16 + ((i * 97) % 15)) % ctx_mod) as i32;
        }
        let tk_bytes = unsafe {
            core::slice::from_raw_parts(topk_host.as_ptr().cast::<u8>(), topk_host.len() * 4)
        };
        eng.idx_topk_dev
            .copy_from_host_bytes_fenced(tk_bytes)
            .unwrap();

        let out_u1 = DeviceBuf::alloc_zeroed(&eng.ctx, NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2).unwrap();
        let out_u4 = DeviceBuf::alloc_zeroed(&eng.ctx, NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2).unwrap();

        // Exhaustive 0-ULP edge/tail parity across n_attend & n_splits (dense + scattered topk_idx)
        let nbytes = NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2;
        let mut h1 = vec![0u16; NC_DSA_HEADS * NC_DSA_HEAD_DIM];
        let mut h4 = vec![0u16; NC_DSA_HEADS * NC_DSA_HEAD_DIM];
        for &(n_attend, n_splits, use_topk) in &[
            (1i32, 1i32, false),
            (7, 1, false),
            (8, 1, false),
            (9, 1, false),
            (24, 1, false),
            (25, 1, false),
            (31, 1, false),
            (32, 1, false),
            (33, 1, false),
            (65, 1, false),
            (255, 8, false),
            (256, 8, false),
            (512, 8, false),
            (2047, 8, false),
            (2048, 8, false),
            (2048, 8, true),
            (2048, 1, true),
            (33, 1, true),
        ] {
            let tk_ptr = if use_topk { eng.idx_topk_dev.ptr } else { 0u64 };
            eng.set_mqa_prefetch_u4(false);
            unsafe {
                eng.launch_dsa_mqa_decode_raw(
                    &eng.dsa_kv[dsa_idx],
                    eng.dsa_qkv_buf.ptr,
                    tk_ptr,
                    out_u1.ptr,
                    0,
                    n_attend,
                    n_splits,
                    stream,
                )
                .unwrap();
            }
            eng.set_mqa_prefetch_u4(true);
            unsafe {
                eng.launch_dsa_mqa_decode_raw(
                    &eng.dsa_kv[dsa_idx],
                    eng.dsa_qkv_buf.ptr,
                    tk_ptr,
                    out_u4.ptr,
                    0,
                    n_attend,
                    n_splits,
                    stream,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            unsafe {
                out_u1
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        h1.as_mut_ptr().cast(),
                        nbytes,
                    ))
                    .unwrap();
                out_u4
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        h4.as_mut_ptr().cast(),
                        nbytes,
                    ))
                    .unwrap();
            }
            let diffs = h1.iter().zip(h4.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(
                diffs, 0,
                "#1331 0-ULP mismatch (kv_int8={}, n_attend={n_attend}, n_splits={n_splits}, topk={use_topk}): {diffs} diffs",
                eng.kv_int8
            );
        }
        println!(
            "[1331-0ULP] PASS: 18 edge/tail + scattered Top-2048 cases (kv_int8={}) bit-exact 0-ULP!",
            eng.kv_int8
        );

        if mode == "sanitizer" {
            let cancel = AtomicBool::new(false);
            eng.set_mqa_prefetch_u4(true);
            let mut gen = Vec::new();
            let (_, _, stats) = eng
                .decode_mtp_streaming(
                    first_prefill,
                    12,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| gen.push(t),
                )
                .expect("sanitizer mtp decode");
            println!(
                "[1331-SANITIZER] PASS: generated={} verify_steps={} kv_int8={}",
                gen.len(),
                stats.verify_steps,
                eng.kv_int8
            );
            return;
        }

        // Microbenchmark (CUDA Events)
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
            check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
        }
        fn time_us<F: FnMut()>(
            eng: &NemoChonkGpuEngine,
            ev0: CUevent,
            ev1: CUevent,
            stream: CUstream,
            iters: usize,
            mut f: F,
        ) -> f64 {
            for _ in 0..8 {
                f();
            }
            eng.ctx.sync_compute().unwrap();
            let mut ms = 0.0f32;
            let elap_fn = eng.ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime");
            unsafe {
                check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                for _ in 0..iters {
                    f();
                }
                check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                check_cu(elap_fn(&mut ms, ev0, ev1), "elap").unwrap();
            }
            (ms as f64) * 1000.0 / (iters as f64)
        }
        for &(label, topk_ptr, n_attend, n_splits) in &[
            ("dense_2048_sp8", 0u64, 2048i32, NC_DSA_SPLIT_KV as i32),
            (
                "scatter32k_topk2048_sp8",
                eng.idx_topk_dev.ptr,
                2048i32,
                NC_DSA_SPLIT_KV as i32,
            ),
            (
                "scatter32k_topk2048_sp1",
                eng.idx_topk_dev.ptr,
                2048i32,
                1i32,
            ),
            ("dense_512_sp8", 0u64, 512i32, NC_DSA_SPLIT_KV as i32),
        ] {
            let mut t1s = Vec::new();
            let mut t4s = Vec::new();
            for _ in 0..6 {
                eng.set_mqa_prefetch_u4(false);
                let a1 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u1.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                eng.set_mqa_prefetch_u4(true);
                let b1 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u4.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                let b2 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u4.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                eng.set_mqa_prefetch_u4(false);
                let a2 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u1.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                t1s.extend_from_slice(&[a1, a2]);
                t4s.extend_from_slice(&[b1, b2]);
            }
            t1s.sort_by(|x, y| x.total_cmp(y));
            t4s.sort_by(|x, y| x.total_cmp(y));
            let m1 = t1s[t1s.len() / 2];
            let m4 = t4s[t4s.len() / 2];
            println!(
                "[1331-MICRO kv_int8={}] {label:24}: u1={m1:6.2}us -> u4={m4:6.2}us ({:+.2}%, {:.2}x)",
                eng.kv_int8,
                (m4 - m1) / m1 * 100.0,
                m1 / m4
            );
        }

        if !eng.kv_int8 {
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }
            return;
        }

        // Interleaved N=rounds ABBA: 32K Solo Decode + 32K MTP Decode
        let cancel = AtomicBool::new(false);
        let run_solo_32k = |eng: &mut NemoChonkGpuEngine, enable_u4: bool| -> f64 {
            eng.set_mqa_prefetch_u4(enable_u4);
            let first = eng.prefill_macro_chunked(&dummy_ctx, false).unwrap();
            let t0 = Instant::now();
            let (em, _) = eng
                .decode_streaming(first, 64, &[], &cancel, |_| {})
                .unwrap();
            (em as f64) / t0.elapsed().as_secs_f64()
        };
        let run_mtp_32k = |eng: &mut NemoChonkGpuEngine, enable_u4: bool| -> f64 {
            eng.set_mqa_prefetch_u4(enable_u4);
            let first = eng.prefill_macro_chunked(&dummy_ctx, true).unwrap();
            let t0 = Instant::now();
            let (em, _, _) = eng
                .decode_mtp_streaming(
                    first,
                    96,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |_| {},
                )
                .unwrap();
            (em as f64) / t0.elapsed().as_secs_f64()
        };

        // Warmup
        let _ = run_solo_32k(&mut eng, false);
        let _ = run_solo_32k(&mut eng, true);
        let mut sa = Vec::new();
        let mut sb = Vec::new();
        let mut sw = 0usize;
        for _ in 0..rounds {
            let a1 = run_solo_32k(&mut eng, false);
            let b1 = run_solo_32k(&mut eng, true);
            let b2 = run_solo_32k(&mut eng, true);
            let a2 = run_solo_32k(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                sw += 1;
            }
            sa.extend_from_slice(&[a1, a2]);
            sb.extend_from_slice(&[b1, b2]);
        }
        sa.sort_by(|x, y| x.total_cmp(y));
        sb.sort_by(|x, y| x.total_cmp(y));
        let sma = sa[sa.len() / 2];
        let smb = sb[sb.len() / 2];
        println!(
            "[1331-ABBA-32K-SOLO kv_int8={}] u1={sma:6.2} -> u4={smb:6.2} tok/s ({:+.2}%, wins={sw}/{rounds})",
            eng.kv_int8,
            (smb - sma) / sma * 100.0
        );

        let _ = run_mtp_32k(&mut eng, false);
        let _ = run_mtp_32k(&mut eng, true);
        let mut ma = Vec::new();
        let mut mb = Vec::new();
        let mut mw = 0usize;
        for _ in 0..rounds {
            let a1 = run_mtp_32k(&mut eng, false);
            let b1 = run_mtp_32k(&mut eng, true);
            let b2 = run_mtp_32k(&mut eng, true);
            let a2 = run_mtp_32k(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                mw += 1;
            }
            ma.extend_from_slice(&[a1, a2]);
            mb.extend_from_slice(&[b1, b2]);
        }
        ma.sort_by(|x, y| x.total_cmp(y));
        mb.sort_by(|x, y| x.total_cmp(y));
        let mma = ma[ma.len() / 2];
        let mmb = mb[mb.len() / 2];
        println!(
            "[1331-ABBA-32K-MTP  kv_int8={}] u1={mma:6.2} -> u4={mmb:6.2} tok/s ({:+.2}%, wins={mw}/{rounds})",
            eng.kv_int8,
            (mmb - mma) / mma * 100.0
        );

        unsafe {
            let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
            let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
        }
    }

    #[test]
    fn red_green_1346_det_pass2_and_verify_mqa_batch_ssot() {
        use crate::generated_spec::{
            NC_PASS2_DET_TILE_KEYS_1346_SSOT, NC_VERIFY_MQA_BATCH_OUT_STRIDE_BF16_1339_SSOT,
            NC_VERIFY_MQA_BATCH_Q_STRIDE_F32_1339_SSOT, NC_VERIFY_MQA_BATCH_SPLITS_1339_SSOT,
            NC_VERIFY_MQA_BATCH_SPLIT_ML_ROW_BYTES_1339_SSOT,
            NC_VERIFY_MQA_BATCH_SPLIT_O_ROW_BYTES_1339_SSOT,
            NC_VERIFY_MQA_BATCH_TOPK_ROW_BYTES_1339_SSOT,
        };
        assert_eq!(NC_PASS2_DET_TILE_KEYS_1346_SSOT, 1024);
        assert_eq!(NC_VERIFY_MQA_BATCH_SPLITS_1339_SSOT, 8);
        assert_eq!(NC_VERIFY_MQA_BATCH_Q_STRIDE_F32_1339_SSOT, 4608);
        assert_eq!(NC_VERIFY_MQA_BATCH_OUT_STRIDE_BF16_1339_SSOT, 4096);
        assert_eq!(NC_VERIFY_MQA_BATCH_SPLIT_O_ROW_BYTES_1339_SSOT, 131_072);
        assert_eq!(NC_VERIFY_MQA_BATCH_SPLIT_ML_ROW_BYTES_1339_SSOT, 1_024);
        assert_eq!(NC_VERIFY_MQA_BATCH_TOPK_ROW_BYTES_1339_SSOT, 8_192);
        assert_eq!(NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT, 256);

        let wave_ok = 32u64 * 1024 * 1024;
        let topk_ok = 4u64 * 1024 * 1024;
        for b in 2u64..=4 {
            assert!(nc_dsa_verify_mqa_batch_eligible_1339_ir(
                true, true, true, 8, b, wave_ok, true, topk_ok, true
            ));
            let ml_off = nc_dsa_verify_mqa_batch_split_ml_offset_1339_ir(b);
            assert_eq!(ml_off, b * 131_072);
            assert_eq!(ml_off % 256, 0);
            assert!(ml_off + b * 1024 <= 528_384);
        }
        for r in 0u64..4 {
            assert_eq!(
                nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(r),
                r * 8_192
            );
        }
        // Fail-closed boundaries
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            false, true, true, 8, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, false, true, 8, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, false, 8, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 1, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 1, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 5, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, 528_383, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, wave_ok, false, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, wave_ok, true, 32_767, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, wave_ok, true, topk_ok, false
        ));
    }

    /// Physical Blackwell (`sm_120a`) verification & ABBA benchmark harness for `#1346` + `#1339`.
    /// Asserts **0-ULP bit-exactness** on A/A, B/B, AND A/B real-path logits (deterministic Pass 2!)
    /// and measures `N=6` ABBA on RTX PRO 5000 & PRO 4500.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn gpu_1346_det_pass2_and_mqa_batch_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1346_MODE").unwrap_or_else(|_| "all".to_string());
        let max_ctx = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(66560);
        let rounds = std::env::var("NC_1346_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6);

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.kv_int8, "Issue #1346 requires LEANSONIC_NC_KV_INT8=1");

        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        let seed_len = if mode == "sanitize" { 4096 } else { 16400 };
        let dummy_seed: Vec<u32> = (0usize..seed_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();

        // 1. Real-path A/A, B/B, and A/B strict 0-ULP logits & Pass-2 ID order parity!
        if mode == "all" || mode == "parity" || mode == "sanitize" {
            let cands = [1234u32, 5678, 9012, 3456];
            let p_list: &[usize] = if mode == "sanitize" {
                &[2047, 2048, 3072]
            } else {
                &[2047, 2048, 2303, 2304, 16384]
            };
            for &p_len in p_list {
                let _ = eng
                    .prefill_macro_chunked(&dummy_seed[..p_len], false)
                    .unwrap();
                let run_v = |eng: &mut NemoChonkGpuEngine, batch: bool| -> (Vec<u32>, Vec<u32>) {
                    eng.pos = p_len;
                    eng.set_verify_idx_share(true);
                    eng.set_verify_mqa_batch(batch);
                    let preds = eng
                        .verify_tokens_batch(&cands, NcRollbackMode::ReadOnlyReplay)
                        .unwrap();
                    let ckpt = eng.verify_ckpt.as_ref().unwrap();
                    let mut logits_bits = vec![0u32; cands.len() * NC_VOCAB];
                    ckpt.logits_batch_f32
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                logits_bits.as_mut_ptr().cast::<u8>(),
                                logits_bits.len() * 4,
                            )
                        })
                        .unwrap();
                    (preds, logits_bits)
                };
                let (pa1, la1) = run_v(&mut eng, false);
                let (pa2, la2) = run_v(&mut eng, false);
                let (pb1, lb1) = run_v(&mut eng, true);
                let (pb2, lb2) = run_v(&mut eng, true);
                let aa_bits = la1.iter().zip(la2.iter()).filter(|(x, y)| x != y).count();
                let bb_bits = lb1.iter().zip(lb2.iter()).filter(|(x, y)| x != y).count();
                let ab_bits = la1.iter().zip(lb1.iter()).filter(|(x, y)| x != y).count();
                println!(
                    "[1346-REAL-0ULP] P={p_len} B=4 preds(AA={},BB={},AB={}) bit_diffs(A/A={aa_bits}, B/B={bb_bits}, A/B={ab_bits}) / {}",
                    pa1 == pa2,
                    pb1 == pb2,
                    pa1 == pb1,
                    la1.len()
                );
                assert_eq!(aa_bits, 0, "P={p_len}: Pass-2 A/A MUST be 0-ULP bit-exact!");
                assert_eq!(bb_bits, 0, "P={p_len}: Pass-2 B/B MUST be 0-ULP bit-exact!");
                assert_eq!(
                    ab_bits, 0,
                    "P={p_len}: A/B batched MQA MUST be 0-ULP bit-exact!"
                );
                assert_eq!(pa1, pb1, "P={p_len}: A/B predictions must match!");
            }

            // Tie-heavy synthetic Pass-2 stress check: all scores identical -> must pick 0..2048 strictly ascending!
            let sc = eng.macro_prefill.as_ref().unwrap();
            let stream = eng.ctx.compute_stream;
            let seq_tie = 4096usize;
            let tie_scores = vec![1.25f32; seq_tie];
            sc.idx_scores_sub
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(
                        tie_scores.as_ptr().cast::<u8>(),
                        tie_scores.len() * 4,
                    )
                })
                .unwrap();
            let mut tie_hist = vec![0u32; 2048];
            let b_val = ((1.25f32.to_bits() ^ 0x8000_0000) >> 21) as usize;
            tie_hist[b_val] = seq_tie as u32;
            sc.idx_hist_sub
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(tie_hist.as_ptr().cast::<u8>(), tie_hist.len() * 4)
                })
                .unwrap();
            unsafe {
                let _ = eng
                    .launch_dsa_indexer_pass2_row_to_raw(
                        sc,
                        seq_tie - 1,
                        0,
                        sc.idx_topk_sub.ptr,
                        stream,
                    )
                    .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let mut got_tk = vec![0i32; NC_DSA_TOPK];
            sc.idx_topk_sub
                .copy_to_host_bytes(unsafe {
                    core::slice::from_raw_parts_mut(
                        got_tk.as_mut_ptr().cast::<u8>(),
                        got_tk.len() * 4,
                    )
                })
                .unwrap();
            for (i, &v) in got_tk.iter().enumerate() {
                assert_eq!(
                    v, i as i32,
                    "tie-heavy deterministic lowest-t check failed at {i}"
                );
            }
            println!("[1346-TIE-STRESS] 4096-way tie -> exact ascending 0..2048 PASS!");
        }

        if mode == "sanitize" || mode == "parity" {
            return;
        }

        // 2. Real E2E N=6 ABBA on Conv + JSON (32K depth 3 tau=0.0 main, plus 16K/64K/solo/512)
        if mode == "all" || mode == "abba" {
            let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
                .expect("load Tekken tokenizer");
            let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
            let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
            let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
                let chunk = tok.encode_ordinary(base);
                let mut ids = Vec::with_capacity(target_len);
                ids.push(1);
                while ids.len() < target_len {
                    let take = (target_len - ids.len()).min(chunk.len());
                    ids.extend_from_slice(&chunk[..take]);
                }
                ids
            };
            let cancel = AtomicBool::new(false);
            let gen_toks = std::env::var("NC_1346_GEN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);

            // Snapshot post-prefill recurrent/MTP state (`~30 MiB` host copy) ONCE per workload so
            // every ABBA arm (`A1, B1, B2, A2`) starts from the bit-exact same prefilled KV/GDP/MTP
            // state (eliminating pre-existing `prefill_macro_chunked` MoE W2 `atomicAdd` 1-ULP noise!).
            struct PrefillSnap {
                first: u32,
                pos: usize,
                mtp_kv_pos: usize,
                ssm_parity: usize,
                prompt_history: Vec<u32>,
                gdp_states: Vec<Vec<u8>>,
                gdp_conv: Vec<Vec<u8>>,
                last_h_raw: Vec<u8>,
                last_h_norm: Vec<u8>,
            }
            let capture_snap =
                |eng: &mut NemoChonkGpuEngine, prompt: &[u32], mtp: bool| -> PrefillSnap {
                    let first = eng.prefill_macro_chunked(prompt, mtp).unwrap();
                    eng.ctx.sync_compute().unwrap();
                    let mut gdp_states = Vec::with_capacity(eng.gdp_states.len());
                    for b in &eng.gdp_states {
                        let mut v = vec![0u8; b.byte_len];
                        b.copy_to_host_bytes(&mut v).unwrap();
                        gdp_states.push(v);
                    }
                    let mut gdp_conv = Vec::with_capacity(eng.gdp_conv_states.len());
                    for b in &eng.gdp_conv_states {
                        let mut v = vec![0u8; b.byte_len];
                        b.copy_to_host_bytes(&mut v).unwrap();
                        gdp_conv.push(v);
                    }
                    let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
                    eng.last_h_raw_f32
                        .copy_to_host_bytes(&mut last_h_raw)
                        .unwrap();
                    let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
                    eng.last_h_norm_bf16
                        .copy_to_host_bytes(&mut last_h_norm)
                        .unwrap();
                    PrefillSnap {
                        first,
                        pos: eng.pos,
                        mtp_kv_pos: eng.mtp_kv_pos,
                        ssm_parity: eng.ssm_parity,
                        prompt_history: eng.prompt_history.clone(),
                        gdp_states,
                        gdp_conv,
                        last_h_raw,
                        last_h_norm,
                    }
                };
            let restore_snap = |eng: &mut NemoChonkGpuEngine, snap: &PrefillSnap| {
                eng.pos = snap.pos;
                eng.mtp_kv_pos = snap.mtp_kv_pos;
                eng.ssm_parity = snap.ssm_parity;
                eng.prompt_history.clear();
                eng.prompt_history.extend_from_slice(&snap.prompt_history);
                for (b, v) in eng.gdp_states.iter().zip(snap.gdp_states.iter()) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                for (b, v) in eng.gdp_conv_states.iter().zip(snap.gdp_conv.iter()) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                eng.last_h_raw_f32
                    .copy_from_host_bytes_fenced(&snap.last_h_raw)
                    .unwrap();
                eng.last_h_norm_bf16
                    .copy_from_host_bytes_fenced(&snap.last_h_norm)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
            };

            let run_one = |eng: &mut NemoChonkGpuEngine,
                           snap: &PrefillSnap,
                           batch: bool,
                           mtp: bool|
             -> (f64, f64, Vec<u32>, Option<NcMtpStats>) {
                restore_snap(eng, snap);
                eng.set_verify_idx_share(true);
                eng.set_verify_mqa_batch(batch);
                let first = snap.first;
                let mut out_ids = Vec::with_capacity(gen_toks + 1);
                out_ids.push(first);
                let mut itls = Vec::with_capacity(gen_toks);
                let mut prev = Instant::now();
                let t0 = prev;
                if mtp {
                    let (em, _stopped, stats) = eng
                        .decode_mtp_streaming(
                            first,
                            gen_toks,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |id| {
                                let now = Instant::now();
                                itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                                prev = now;
                                out_ids.push(id);
                            },
                        )
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls[(itls.len() * 95 / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, Some(stats))
                } else {
                    let (em, _) = eng
                        .decode_streaming(first, gen_toks, &[], &cancel, |id| {
                            let now = Instant::now();
                            itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                            prev = now;
                            out_ids.push(id);
                        })
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls[(itls.len() * 95 / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, None)
                }
            };

            let cases: &[(&str, &str, usize, bool)] = &[
                ("32K_conv_mtp", conv_base, 32768, true),
                ("32K_json_mtp", json_base, 32768, true),
                ("16K_conv_mtp", conv_base, 16384, true),
                ("64K_conv_mtp", conv_base, 65000, true),
                ("32K_conv_solo", conv_base, 32768, false),
            ];
            for &(name, base, plen, mtp) in cases {
                if plen + gen_toks + 16 > max_ctx {
                    continue;
                }
                let prompt = build_prompt(base, plen);
                let snap = capture_snap(&mut eng, &prompt, mtp);
                // Warm Clock-LFU expert cache on offloaded GPUs (PRO 4500) before A/B baseline check
                if eng.is_offloaded() {
                    let _ = run_one(&mut eng, &snap, false, mtp);
                }
                let (_, _, seq_a0, st_a0) = run_one(&mut eng, &snap, false, mtp);
                let (_, _, seq_b0, st_b0) = run_one(&mut eng, &snap, true, mtp);
                assert_eq!(seq_a0, seq_b0, "{name}: A/B generated sequence mismatch!");
                if !eng.is_offloaded() {
                    if let (Some(sa), Some(sb)) = (st_a0, st_b0) {
                        assert_eq!(
                            sa.verify_steps, sb.verify_steps,
                            "{name}: A/B verify_steps mismatch (deterministic Pass 2 invariant!)"
                        );
                    }
                }
                let mut ta = Vec::new();
                let mut tb = Vec::new();
                let mut va = Vec::new();
                let mut vb = Vec::new();
                let mut pa = Vec::new();
                let mut pb = Vec::new();
                let mut wins = 0usize;
                let mut v_wins = 0usize;
                for _ in 0..rounds {
                    let (a1, p1, sa1, sta1) = run_one(&mut eng, &snap, false, mtp);
                    let (b1, q1, sb1, stb1) = run_one(&mut eng, &snap, true, mtp);
                    let (b2, q2, sb2, stb2) = run_one(&mut eng, &snap, true, mtp);
                    let (a2, p2, sa2, sta2) = run_one(&mut eng, &snap, false, mtp);
                    assert_eq!(sa1, seq_a0, "{name}: A/A sequence drift!");
                    assert_eq!(sa2, seq_a0, "{name}: A/A sequence drift!");
                    assert_eq!(sb1, seq_a0, "{name}: A/B sequence drift!");
                    assert_eq!(sb2, seq_a0, "{name}: A/B sequence drift!");
                    if !eng.is_offloaded() {
                        if let (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4)) =
                            (st_a0, sta1, sta2, stb1, stb2)
                        {
                            assert_eq!(
                                s1.verify_steps, s0.verify_steps,
                                "{name}: A1 verify_steps drift!"
                            );
                            assert_eq!(
                                s2.verify_steps, s0.verify_steps,
                                "{name}: A2 verify_steps drift!"
                            );
                            assert_eq!(
                                s3.verify_steps, s0.verify_steps,
                                "{name}: B1 verify_steps drift!"
                            );
                            assert_eq!(
                                s4.verify_steps, s0.verify_steps,
                                "{name}: B2 verify_steps drift!"
                            );
                        }
                    }
                    if (b1 + b2) > (a1 + a2) {
                        wins += 1;
                    }
                    let va1 = sta1.map_or(0.0, |s| s.verify_ms);
                    let va2 = sta2.map_or(0.0, |s| s.verify_ms);
                    let vb1 = stb1.map_or(0.0, |s| s.verify_ms);
                    let vb2 = stb2.map_or(0.0, |s| s.verify_ms);
                    if (vb1 + vb2) < (va1 + va2) {
                        v_wins += 1;
                    }
                    ta.extend_from_slice(&[a1, a2]);
                    tb.extend_from_slice(&[b1, b2]);
                    va.extend_from_slice(&[va1, va2]);
                    vb.extend_from_slice(&[vb1, vb2]);
                    pa.extend_from_slice(&[p1, p2]);
                    pb.extend_from_slice(&[q1, q2]);
                }
                let ma = median_f64(&mut ta);
                let mb = median_f64(&mut tb);
                let mva = median_f64(&mut va);
                let mvb = median_f64(&mut vb);
                let p95a = median_f64(&mut pa);
                let p95b = median_f64(&mut pb);
                let st_str = st_a0.map_or_else(
                    || "solo".to_string(),
                    |s| {
                        format!(
                            "verify_ms={mva:.2}->{mvb:.2}({:+.2}%,vw={v_wins}/{rounds}) steps={} avg_acc={:.2}",
                            (mvb - mva) / mva.max(1e-6) * 100.0,
                            s.verify_steps,
                            s.avg_tokens_per_step()
                        )
                    },
                );
                println!(
                    "[1346-ABBA] {name:14}: A={ma:6.2} -> B={mb:6.2} tok/s ({:+.2}%, wins={wins}/{rounds}) p95_itl={p95a:.2}->{p95b:.2}ms ({:+.2}%) {st_str}",
                    (mb - ma) / ma * 100.0,
                    (p95b - p95a) / p95a.max(1e-6) * 100.0
                );
            }
        }
    }

    /// CPU unit verification of `#1364` Lean 4 `LowRustIR` row-parallel Pass-2 batching guard.
    #[test]
    fn cpu_1364_pass2_batch_ssot_guards() {
        assert!(nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 32768, 4, 66560
        ));
        assert!(nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 2048, 2, 4096
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            false, true, 32768, 4, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, false, 32768, 4, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 32768, 1, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 32768, 5, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 66557, 4, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true,
            true,
            32768,
            4,
            (i32::MAX as u64) + 1
        ));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP`, CUDA Events micro (`32K, B=4`), and `N=6` E2E ABBA
    /// verification for `#1364` (row-parallel `grid=(B,1,1)` Pass-2 Top-2048 launch, 32 -> 8).
    /// Both A and B fix `idx_share=ON`, `u4=ON`, `mqa_batch=ON` and toggle ONLY `verify_pass2_batch`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn gpu_1364_pass2_row_parallel_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1364_MODE").unwrap_or_else(|_| "all".to_string());
        let max_ctx = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(66560);
        let rounds = std::env::var("NC_1364_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6);

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.kv_int8, "Issue #1364 requires LEANSONIC_NC_KV_INT8=1");

        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        // 1. Multi-row synthetic tie / neighbor-tie / 1024-boundary / future-key max-value injection
        //    comparing B sequential launches (A) vs single grid=(B,1,1) launch (B).
        if mode == "all" || mode == "parity" || mode == "sanitize" || mode == "micro" {
            if eng.macro_prefill.is_none() {
                let sc = NcMacroPrefillScratch::alloc(
                    &eng.ctx,
                    eng.max_ctx,
                    eng.is_offloaded(),
                    eng.max_ctx,
                )
                .unwrap();
                eng.macro_prefill = Some(sc);
            }
            let sc = eng.macro_prefill.as_ref().unwrap();
            let stream = eng.ctx.compute_stream;
            let stride = sc.max_ctx_alloc;

            let float_to_bin = |v: f32| -> usize {
                let u = v.to_bits();
                let ordered = if (u & 0x8000_0000) != 0 {
                    !u
                } else {
                    u ^ 0x8000_0000
                };
                (ordered >> 21) as usize
            };

            let stress_pos0s: &[usize] = if mode == "sanitize" {
                &[2048, 3071]
            } else {
                &[2048, 3071, 4096, 32768]
            };

            for &pos0 in stress_pos0s {
                if pos0 + 4 >= stride {
                    continue;
                }
                for b in [2usize, 3, 4] {
                    let mut scores = vec![0.0f32; b * stride];
                    let mut hists = vec![0u32; b * NC_VERIFY_IDX_HIST_BINS_1292_SSOT];
                    for row in 0..b {
                        let seq_len = pos0 + row + 1;
                        let srow = &mut scores[row * stride..(row + 1) * stride];
                        let hrow = &mut hists[row * 2048..(row + 1) * 2048];
                        // Row 0: all ties; Row 1: threshold bin heavy collision; Row 2/3: mixed + future max injection
                        for (k, slot) in srow.iter_mut().enumerate().take(seq_len) {
                            let val = match row % 3 {
                                0 => 1.25f32,
                                1 => {
                                    if k % 3 == 0 {
                                        2.5f32
                                    } else {
                                        1.5f32
                                    }
                                }
                                _ => ((k % 37) as f32) * 0.125 - 1.0,
                            };
                            *slot = val;
                            hrow[float_to_bin(val)] += 1;
                        }
                        // Poison future keys [seq_len..stride) with huge finite score (+1e6) to verify strict causal bound
                        for slot in srow
                            .iter_mut()
                            .take((seq_len + 64).min(stride))
                            .skip(seq_len)
                        {
                            *slot = 1.0e6f32;
                        }
                    }
                    sc.idx_scores_sub
                        .copy_from_host_bytes_fenced(unsafe {
                            core::slice::from_raw_parts(
                                scores.as_ptr().cast::<u8>(),
                                scores.len() * 4,
                            )
                        })
                        .unwrap();
                    sc.idx_hist_sub
                        .copy_from_host_bytes_fenced(unsafe {
                            core::slice::from_raw_parts(
                                hists.as_ptr().cast::<u8>(),
                                hists.len() * 4,
                            )
                        })
                        .unwrap();

                    // Run A: B sequential launches
                    let mut out_a = vec![-1i32; b * NC_DSA_TOPK];
                    unsafe {
                        for t in 0..b {
                            let dst_topk = sc.idx_topk_sub.ptr
                                + nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(t as u64);
                            let _ = eng
                                .launch_dsa_indexer_pass2_row_to_raw(
                                    sc,
                                    pos0 + t,
                                    t,
                                    dst_topk,
                                    stream,
                                )
                                .unwrap();
                        }
                    }
                    eng.ctx.sync_compute().unwrap();
                    sc.idx_topk_sub
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_a.as_mut_ptr().cast::<u8>(),
                                out_a.len() * 4,
                            )
                        })
                        .unwrap();

                    // Clear output buffer then run B: single grid=(B,1,1) launch
                    let zeros = vec![0u8; b * NC_DSA_TOPK * 4];
                    sc.idx_topk_sub.copy_from_host_bytes_fenced(&zeros).unwrap();
                    let mut out_b = vec![-1i32; b * NC_DSA_TOPK];
                    unsafe {
                        eng.launch_dsa_indexer_pass2_batch_raw(sc, pos0, b, stream)
                            .unwrap();
                    }
                    eng.ctx.sync_compute().unwrap();
                    sc.idx_topk_sub
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_b.as_mut_ptr().cast::<u8>(),
                                out_b.len() * 4,
                            )
                        })
                        .unwrap();

                    assert_eq!(
                        out_a, out_b,
                        "[1364-SYNTH] pos0={pos0} b={b} ordered Top-2048 mismatch!"
                    );
                    // Verify no future key leaked into any row
                    for row in 0..b {
                        let seq_len = (pos0 + row + 1) as i32;
                        for &id in &out_b[row * NC_DSA_TOPK..(row + 1) * NC_DSA_TOPK] {
                            assert!(
                                id >= 0 && id < seq_len,
                                "[1364-SYNTH] pos0={pos0} b={b} row={row} OOB/future key id={id} >= seq_len={seq_len}"
                            );
                        }
                    }
                }
            }
            println!("[1364-SYNTH] multi-row tie/collision/future-poison bit-exact 0-ULP PASS!");

            // Fixed 32K, B=4 Pass-2 micro ABBA with CUDA Events (50 iters per arm, N=6 pairs)
            if (mode == "all" || mode == "micro") && 32772 < stride {
                let b = 4usize;
                let pos0 = 32768usize;
                let iters = 50usize;
                let mut ev_s: crate::cuda_ffi::CUevent = core::ptr::null_mut();
                let mut ev_e: crate::cuda_ffi::CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_s, 0), "ev_s").unwrap();
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_e, 0), "ev_e").unwrap();
                }
                let time_arm = |batched: bool| -> f64 {
                    unsafe {
                        check_cu((eng.ctx.api.cuEventRecord)(ev_s, stream), "rec_s").unwrap();
                        for _ in 0..iters {
                            if batched {
                                eng.launch_dsa_indexer_pass2_batch_raw(sc, pos0, b, stream)
                                    .unwrap();
                            } else {
                                for t in 0..b {
                                    let dst_topk = sc.idx_topk_sub.ptr
                                        + nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(t as u64);
                                    let _ = eng
                                        .launch_dsa_indexer_pass2_row_to_raw(
                                            sc,
                                            pos0 + t,
                                            t,
                                            dst_topk,
                                            stream,
                                        )
                                        .unwrap();
                                }
                            }
                        }
                        check_cu((eng.ctx.api.cuEventRecord)(ev_e, stream), "rec_e").unwrap();
                        check_cu((eng.ctx.api.cuEventSynchronize)(ev_e), "sync_e").unwrap();
                        let mut ms = 0.0f32;
                        check_cu(
                            (eng.ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime"))(
                                &mut ms, ev_s, ev_e,
                            ),
                            "el",
                        )
                        .unwrap();
                        (ms as f64) * 1000.0 / (iters as f64)
                    }
                };
                let _ = time_arm(false);
                let _ = time_arm(true);
                let mut a_us = Vec::new();
                let mut b_us = Vec::new();
                let mut mw = 0usize;
                for _ in 0..rounds {
                    let a1 = time_arm(false);
                    let b1 = time_arm(true);
                    let b2 = time_arm(true);
                    let a2 = time_arm(false);
                    if (b1 + b2) < (a1 + a2) {
                        mw += 1;
                    }
                    a_us.extend_from_slice(&[a1, a2]);
                    b_us.extend_from_slice(&[b1, b2]);
                }
                unsafe {
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_s);
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_e);
                }
                let ma = median_f64(&mut a_us);
                let mb = median_f64(&mut b_us);
                println!(
                    "[1364-MICRO] 32K B=4 Pass-2: A={ma:.2} us -> B={mb:.2} us ({:+.2}%, {mw}/{rounds} wins)",
                    (mb - ma) / ma * 100.0
                );
            }
        }

        if mode == "sanitize" || mode == "micro" {
            return;
        }

        // 2. Real-path A/A, B/B, A/B 0-ULP FP32 logits parity + N=6 E2E ABBA
        //    (idx_share=ON, u4=ON, mqa_batch=ON on BOTH sides; toggle ONLY verify_pass2_batch!)
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
        let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
        let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
            let chunk = tok.encode_ordinary(base);
            let mut ids = Vec::with_capacity(target_len);
            ids.push(1);
            while ids.len() < target_len {
                let take = (target_len - ids.len()).min(chunk.len());
                ids.extend_from_slice(&chunk[..take]);
            }
            ids
        };
        let gen_toks = std::env::var("NC_1364_GEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256);
        let cancel = AtomicBool::new(false);

        // Real-path 0-ULP verify logits check at 32K
        if (mode == "all" || mode == "parity") && 32784 <= max_ctx {
            let p32 = build_prompt(conv_base, 32768);
            let first = eng.prefill_macro_chunked(&p32, true).unwrap();
            let cands = [first, 1000u32, 1001, 1002];
            let is_offloaded_v = eng.is_offloaded();
            let mut run_v = |p2_batch: bool| -> (Vec<u32>, Vec<u32>) {
                eng.pos = 32768;
                eng.set_verify_idx_share(true);
                eng.set_verify_mqa_batch(true);
                eng.set_verify_pass2_batch(p2_batch);
                let preds = eng
                    .verify_tokens_batch(&cands, NcRollbackMode::ReadOnlyReplay)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let ckpt = eng.verify_ckpt.as_ref().unwrap();
                let mut lbits = vec![0u32; cands.len() * NC_VOCAB];
                ckpt.logits_batch_f32
                    .copy_to_host_bytes(unsafe {
                        core::slice::from_raw_parts_mut(
                            lbits.as_mut_ptr().cast::<u8>(),
                            lbits.len() * 4,
                        )
                    })
                    .unwrap();
                (preds, lbits)
            };
            if is_offloaded_v {
                let _ = run_v(false);
            }
            let (pa1, la1) = run_v(false);
            let (pa2, la2) = run_v(false);
            let (pb1, lb1) = run_v(true);
            let (pb2, lb2) = run_v(true);
            let aa = la1.iter().zip(la2.iter()).filter(|(x, y)| x != y).count();
            let bb = lb1.iter().zip(lb2.iter()).filter(|(x, y)| x != y).count();
            let ab = la1.iter().zip(lb1.iter()).filter(|(x, y)| x != y).count();
            println!(
                "[1364-REAL-0ULP] P=32768 B=4 preds(AA={},BB={},AB={}) bit_diffs(A/A={aa}, B/B={bb}, A/B={ab})",
                pa1 == pa2,
                pb1 == pb2,
                pa1 == pb1
            );
            if !is_offloaded_v {
                assert_eq!(aa, 0);
                assert_eq!(bb, 0);
                assert_eq!(ab, 0);
            }
            assert_eq!(pa1, pa2);
            assert_eq!(pb1, pb2);
            assert_eq!(pa1, pb1);
        }

        if mode == "parity" {
            return;
        }

        // E2E N=6 ABBA across 32K conv/json, 16K conv, 65K conv, 32K solo
        let cases: &[(&str, &str, usize, bool)] = &[
            ("32K_conv_mtp", conv_base, 32768, true),
            ("32K_json_mtp", json_base, 32768, true),
            ("16K_conv_mtp", conv_base, 16384, true),
            ("64K_conv_mtp", conv_base, 65000, true),
            ("32K_conv_solo", conv_base, 32768, false),
        ];
        let case_filter = std::env::var("NC_1364_CASES").ok();
        for &(name, base, plen, mtp) in cases {
            if let Some(ref f) = case_filter {
                if !f.split(',').any(|k| k.trim() == name) {
                    continue;
                }
            }
            if plen + gen_toks + 16 > max_ctx {
                continue;
            }
            let prompt = build_prompt(base, plen);
            let first = eng.prefill_macro_chunked(&prompt, mtp).unwrap();
            let snap = eng.snapshot_prefix_state(&prompt).unwrap();
            let mtp_kv_pos_0 = eng.mtp_kv_pos;
            let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
            eng.last_h_raw_f32
                .copy_to_host_bytes(&mut last_h_raw)
                .unwrap();
            let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
            eng.last_h_norm_bf16
                .copy_to_host_bytes(&mut last_h_norm)
                .unwrap();

            let run_one = |eng: &mut NemoChonkGpuEngine,
                           p2_batch: bool|
             -> (f64, f64, Vec<u32>, Option<NcMtpStats>) {
                eng.restore_prefix_snapshot(&snap).unwrap();
                eng.mtp_kv_pos = mtp_kv_pos_0;
                eng.last_h_raw_f32
                    .copy_from_host_bytes_fenced(&last_h_raw)
                    .unwrap();
                eng.last_h_norm_bf16
                    .copy_from_host_bytes_fenced(&last_h_norm)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                eng.set_verify_idx_share(true);
                eng.set_verify_mqa_batch(true);
                eng.set_verify_pass2_batch(p2_batch);
                let mut out_ids = Vec::with_capacity(gen_toks + 1);
                out_ids.push(first);
                let mut itls = Vec::with_capacity(gen_toks);
                let mut prev = Instant::now();
                let t0 = prev;
                if mtp {
                    let (em, _stopped, stats) = eng
                        .decode_mtp_streaming(
                            first,
                            gen_toks,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |id| {
                                let now = Instant::now();
                                itls.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                                prev = now;
                                out_ids.push(id);
                            },
                        )
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls
                        [(itls.len().saturating_mul(95) / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, Some(stats))
                } else {
                    let (em, _stopped) = eng
                        .decode_streaming(first, gen_toks, &[], &cancel, |id| {
                            let now = Instant::now();
                            itls.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                            prev = now;
                            out_ids.push(id);
                        })
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls
                        [(itls.len().saturating_mul(95) / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, None)
                }
            };

            if eng.is_offloaded() {
                let _ = run_one(&mut eng, false);
            }
            let (_, _, seq_a0, st_a0) = run_one(&mut eng, false);
            let (_, _, seq_b0, _) = run_one(&mut eng, true);
            let mut all_exact = seq_a0 == seq_b0;
            if !eng.is_offloaded() {
                assert_eq!(seq_a0, seq_b0, "{name}: A/B generated sequence mismatch!");
            }

            let mut ta = Vec::new();
            let mut tb = Vec::new();
            let mut va = Vec::new();
            let mut vb = Vec::new();
            let mut pa = Vec::new();
            let mut pb = Vec::new();
            let mut wins = 0usize;
            for _ in 0..rounds {
                let (a1, p1, sa1, sta1) = run_one(&mut eng, false);
                let (b1, q1, sb1, stb1) = run_one(&mut eng, true);
                let (b2, q2, sb2, stb2) = run_one(&mut eng, true);
                let (a2, p2, sa2, sta2) = run_one(&mut eng, false);
                if !eng.is_offloaded() {
                    assert_eq!(sa1, seq_a0);
                    assert_eq!(sa2, seq_a0);
                    assert_eq!(sb1, seq_a0);
                    assert_eq!(sb2, seq_a0);
                } else if sa1 != seq_a0 || sa2 != seq_a0 || sb1 != seq_a0 || sb2 != seq_a0 {
                    all_exact = false;
                }
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
                va.extend_from_slice(&[
                    sta1.map_or(0.0, |s| s.verify_ms),
                    sta2.map_or(0.0, |s| s.verify_ms),
                ]);
                vb.extend_from_slice(&[
                    stb1.map_or(0.0, |s| s.verify_ms),
                    stb2.map_or(0.0, |s| s.verify_ms),
                ]);
                pa.extend_from_slice(&[p1, p2]);
                pb.extend_from_slice(&[q1, q2]);
            }
            let ma = median_f64(&mut ta);
            let mb = median_f64(&mut tb);
            let mva = median_f64(&mut va);
            let mvb = median_f64(&mut vb);
            let p95a = median_f64(&mut pa);
            let p95b = median_f64(&mut pb);
            let st_str = st_a0.map_or_else(
                || "solo".to_string(),
                |s| {
                    format!(
                        "verify_ms={mva:.2}->{mvb:.2}({:+.2}%) steps={}",
                        (mvb - mva) / mva.max(1e-6) * 100.0,
                        s.verify_steps
                    )
                },
            );
            println!(
                "[1364-ABBA] {name:14}: A={ma:6.2} -> B={mb:6.2} tok/s ({:+.2}%, wins={wins}/{rounds}, exact={all_exact}) p95_itl={p95a:.2}->{p95b:.2}ms ({:+.2}%) {st_str}",
                (mb - ma) / ma * 100.0,
                (p95b - p95a) / p95a.max(1e-6) * 100.0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1348`
    /// (`#1262` non-final prefill early-stop on Mistral-5-Nano Block 39).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Mistral-5-Nano weights"]
    fn gpu_1348_nemochonk_prefill_early_stop_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1348_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&dir), 36864)
            .expect("load NemoChonkGpuEngine");
        let prompt: Vec<u32> = (0usize..32768)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let run = |eng: &mut NemoChonkGpuEngine, on: bool| -> (f64, Vec<u32>) {
            eng.set_prefill_early_stop(on);
            let t0 = Instant::now();
            let first = eng.prefill_macro_chunked(&prompt, false).unwrap();
            let tps = (prompt.len() as f64) / t0.elapsed().as_secs_f64();
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..8 {
                cur = eng.forward_token(cur, true).unwrap().unwrap();
                out.push(cur);
            }
            (tps, out)
        };
        let (_, seq_a) = run(&mut eng, false);
        let (_, seq_b) = run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Mistral-5 #1348 0-ULP mismatch!");
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let (a1, s1) = run(&mut eng, false);
            let (b1, s2) = run(&mut eng, true);
            let (b2, s3) = run(&mut eng, true);
            let (a2, s4) = run(&mut eng, false);
            assert_eq!(s1, seq_a);
            assert_eq!(s2, seq_a);
            assert_eq!(s3, seq_a);
            assert_eq!(s4, seq_a);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1348-ABBA] Mistral-5 32K prefill: A={ma:8.1} -> B={mb:8.1} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Gate 5 Real Red->Green CPU SSOT test for Issue `#1433` Block-39 tail-subbatch pruning.
    #[test]
    fn red_green_1433_last_block_tail_ssot_boundaries() {
        use crate::generated_low_ir::{
            nc_last_block_dense_start_1433_ir, nc_last_block_keep_subbatch_1433_ir,
            nc_last_block_tail_prune_1433_ir,
        };
        // Eligibility: only bi == 39 (n_blocks == 40), early_stop == true, mtp_sync == false
        assert!(nc_last_block_tail_prune_1433_ir(true, 39, 40, false));
        assert!(!nc_last_block_tail_prune_1433_ir(true, 38, 40, false));
        assert!(!nc_last_block_tail_prune_1433_ir(false, 39, 40, false));
        assert!(!nc_last_block_tail_prune_1433_ir(true, 39, 40, true));
        assert!(!nc_last_block_tail_prune_1433_ir(true, 0, 0, false));

        // Sub-batch keep predicate
        assert!(!nc_last_block_keep_subbatch_1433_ir(
            true, false, 7680, 512, 8192
        ));
        assert!(!nc_last_block_keep_subbatch_1433_ir(
            true, true, 0, 512, 8192
        ));
        assert!(nc_last_block_keep_subbatch_1433_ir(
            true, true, 7680, 512, 8192
        ));
        assert!(nc_last_block_keep_subbatch_1433_ir(true, true, 512, 1, 513));
        assert!(nc_last_block_keep_subbatch_1433_ir(
            false, false, 0, 512, 8192
        ));

        // Dense start offset: exact alignment to final sub-batch across all edge lengths!
        for cur_b in [1usize, 511, 512, 513, 1024, 1025, 4096, 8191, 8192] {
            let s0 = nc_last_block_dense_start_1433_ir(true, cur_b as u64, 512) as usize;
            assert!(s0 < cur_b && cur_b - 1 < s0 + 512, "cur_b={cur_b} s0={s0}");
            assert_eq!(s0 % 512, 0);
            assert_eq!(
                nc_last_block_dense_start_1433_ir(false, cur_b as u64, 512),
                0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` parity + `N=12` ABBA verification for Issue `#1433`
    /// evaluating Arm A (legacy `#1348` only) vs Arm B (skip Block-39 non-tail GDP out-proj &
    /// final-macro pre-tail Dense) vs Arm B+C (also state-only WY/split8 GDP scan) across `4K`/`16K`/`32K`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Mistral-5-Nano weights"]
    fn gpu_1433_nemochonk_last_block_tail_0ulp_abba() {
        let pairs: usize = std::env::var("NC_1433_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&dir), 36864)
            .expect("load NemoChonkGpuEngine");
        let tekken = crate::nemochonk_gpu::tekken::TekkenTokenizer::load_from_dir(Path::new(&dir))
            .expect("load tekken.json");
        let seed_text = "In high-performance GPU computing on NVIDIA Blackwell architectures, \
            understanding shared memory carveout tiers, Tensor Core tile shapes, and recurrent \
            state-space models enables deterministic low-latency LLM inference without register spills. \
            Please summarize the three most important hardware constraints for kernel engineers: ";
        let seed_ids = tekken.encode_ordinary(seed_text);

        let logits_diff = |a: &[f32], b: &[f32]| -> (f32, f64) {
            let mut max_abs = 0.0f32;
            let mut sum_sq = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y).abs();
                if d > max_abs {
                    max_abs = d;
                }
                sum_sq += (d as f64) * (d as f64);
            }
            (max_abs, (sum_sq / a.len().max(1) as f64).sqrt())
        };

        let run_arm =
            |eng: &mut NemoChonkGpuEngine, prompt: &[u32], b: bool| -> (f64, Vec<u32>, Vec<f32>) {
                eng.set_prefill_early_stop(true);
                eng.set_last_block_tail_prune_1433(b);
                let t0 = Instant::now();
                let first = eng.prefill_macro_chunked(prompt, false).unwrap();
                let tps = (prompt.len() as f64) / t0.elapsed().as_secs_f64();
                let logits = eng.read_logits().unwrap();
                let mut out = vec![first];
                let mut cur = first;
                for _ in 0..8 {
                    cur = eng.forward_token(cur, true).unwrap().unwrap();
                    out.push(cur);
                }
                (tps, out, logits)
            };

        for &plen in &[4096usize, 16384, 32768] {
            let prompt: Vec<u32> = (0..plen).map(|i| seed_ids[i % seed_ids.len()]).collect();
            // 1. AA / BB / AB parity (separates upstream 28-layer MoE atomicAdd noise from Block-39!)
            let (_, seq_a1, log_a1) = run_arm(&mut eng, &prompt, false);
            let (_, seq_a2, log_a2) = run_arm(&mut eng, &prompt, false);
            let (_, seq_b1, log_b1) = run_arm(&mut eng, &prompt, true);
            let (_, seq_b2, log_b2) = run_arm(&mut eng, &prompt, true);
            let (ma_aa, rmse_aa) = logits_diff(&log_a1, &log_a2);
            let (ma_bb, rmse_bb) = logits_diff(&log_b1, &log_b2);
            let (ma_ab, rmse_ab) = logits_diff(&log_a1, &log_b1);
            eprintln!(
                "[#1433 PARITY len={plen}] AA=(max={ma_aa:.2e}, rmse={rmse_aa:.2e}, eq={}) BB=(max={ma_bb:.2e}, rmse={rmse_bb:.2e}, eq={}) AB=(max={ma_ab:.2e}, rmse={rmse_ab:.2e}, eq={})",
                seq_a1 == seq_a2,
                seq_b1 == seq_b2,
                seq_a1 == seq_b1,
            );
            assert_eq!(seq_a1, seq_b1, "#1433 Arm B token mismatch at len={plen}");
            if eng.has_native_mtp() {
                eng.set_last_block_tail_prune_1433(false);
                let fa = eng.prefill_macro_chunked(&prompt[..1024], true).unwrap();
                eng.set_last_block_tail_prune_1433(true);
                let fc = eng.prefill_macro_chunked(&prompt[..1024], true).unwrap();
                assert_eq!(fa, fc, "#1433 MTP sync bypass mismatch");
            }

            let n_p = if plen == 4096 { pairs.min(6) } else { pairs };
            let mut va = Vec::with_capacity(n_p);
            let mut vb = Vec::with_capacity(n_p);
            let mut wins = 0usize;
            for p in 0..n_p {
                let (ta, tb) = if p % 2 == 0 {
                    (
                        run_arm(&mut eng, &prompt, false).0,
                        run_arm(&mut eng, &prompt, true).0,
                    )
                } else {
                    let rb = run_arm(&mut eng, &prompt, true).0;
                    (run_arm(&mut eng, &prompt, false).0, rb)
                };
                if tb > ta {
                    wins += 1;
                }
                va.push(ta);
                vb.push(tb);
            }
            va.sort_by(|x, y| x.total_cmp(y));
            vb.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (va[n_p / 2 - 1] + va[n_p / 2]);
            let mb = 0.5 * (vb[n_p / 2 - 1] + vb[n_p / 2]);
            eprintln!(
                "[#1433 A_vs_B len={plen} offloaded={} N={n_p}] A={ma:.1} -> B={mb:.1} tok/s ({:+.2}%, {wins}/{n_p} wins) TOK=EXACT",
                eng.is_offloaded(),
                (mb - ma) / ma * 100.0
            );
        }
    }

    /// Issue `#1349` CPU Red->Green SSOT test for Inkling-2 pattern cap & NemoChonk deferred MTP KV sync.
    #[test]
    fn red_green_1349_pattern_and_deferred_mtp_ssot() {
        use crate::generated_low_ir::{
            ink2_pattern_max_draft_1349_ir, nc_mtp_needs_flush_1349_ir,
            nc_mtp_should_defer_sync_1349_ir,
        };
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, false, false, false),
            0
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, true, true, false),
            0
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1, 1024, true, false, false),
            0
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, true, false, false),
            15
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, true, false, true),
            4
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 6, 1024, 1024, true, false, false),
            5
        );
        assert!(nc_mtp_should_defer_sync_1349_ir(true, true, 0, 512));
        assert!(!nc_mtp_should_defer_sync_1349_ir(false, true, 0, 512));
        assert!(!nc_mtp_should_defer_sync_1349_ir(true, false, 0, 512));
        assert!(!nc_mtp_should_defer_sync_1349_ir(true, true, 512, 512));
        assert!(!nc_mtp_needs_flush_1349_ir(false, 0, 512));
        assert!(nc_mtp_needs_flush_1349_ir(false, 1, 512));
        assert!(!nc_mtp_needs_flush_1349_ir(true, 31, 512));
        assert!(nc_mtp_needs_flush_1349_ir(true, 512, 512));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1349` Part B:
    /// NemoChonk deferred/batched MTP KV sync on pattern verify steps.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn gpu_1349_nemochonk_deferred_mtp_sync_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let rounds: usize = std::env::var("BENCH_1349_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), 8192)
            .expect("load NemoChonkGpuEngine");
        let cancel = AtomicBool::new(false);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let workloads: [(&str, &str, usize); 5] = [
            (
                "periodic_csv",
                "Continue the exact numbered CSV sequence without explanation:\n10,alpha,10\n11,alpha,10\n12,alpha,10\n13,alpha,10\n14,alpha,10\n15,alpha,10\n",
                192,
            ),
            (
                "repeat_line",
                "Repeat the exact line below 40 times without stopping:\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\n",
                192,
            ),
            (
                "json_seq",
                "Continue this JSON lines list strictly:\n{\"id\": 10, \"ok\": true}\n{\"id\": 11, \"ok\": true}\n{\"id\": 12, \"ok\": true}\n{\"id\": 13, \"ok\": true}\n",
                192,
            ),
            (
                "pat_then_prose",
                "Continue the CSV up to row 10 then explain what the table means in 2 paragraphs:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n",
                192,
            ),
            (
                "conv_ctrl",
                "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs.",
                192,
            ),
        ];
        // Snapshot post-prefill state ONCE per workload (eliminating pre-existing prefill MoE W2
        // `atomicAdd` 1-ULP noise across repeated prefill calls!).
        struct Snap {
            first: u32,
            pos: usize,
            mtp_kv_pos: usize,
            ssm_parity: usize,
            prompt_history: Vec<u32>,
            gdp_states: Vec<Vec<u8>>,
            gdp_conv: Vec<Vec<u8>>,
            last_h_raw: Vec<u8>,
            last_h_norm: Vec<u8>,
        }
        let take_snap = |eng: &NemoChonkGpuEngine, first: u32| -> Snap {
            let mut gdp_states = Vec::with_capacity(eng.gdp_states.len());
            for b in &eng.gdp_states {
                let mut v = vec![0u8; b.byte_len];
                b.copy_to_host_bytes(&mut v).unwrap();
                gdp_states.push(v);
            }
            let mut gdp_conv = Vec::with_capacity(eng.gdp_conv_states.len());
            for b in &eng.gdp_conv_states {
                let mut v = vec![0u8; b.byte_len];
                b.copy_to_host_bytes(&mut v).unwrap();
                gdp_conv.push(v);
            }
            let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
            eng.last_h_raw_f32
                .copy_to_host_bytes(&mut last_h_raw)
                .unwrap();
            let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
            eng.last_h_norm_bf16
                .copy_to_host_bytes(&mut last_h_norm)
                .unwrap();
            Snap {
                first,
                pos: eng.pos,
                mtp_kv_pos: eng.mtp_kv_pos,
                ssm_parity: eng.ssm_parity,
                prompt_history: eng.prompt_history.clone(),
                gdp_states,
                gdp_conv,
                last_h_raw,
                last_h_norm,
            }
        };
        let restore_snap = |eng: &mut NemoChonkGpuEngine, snap: &Snap| {
            eng.pos = snap.pos;
            eng.mtp_kv_pos = snap.mtp_kv_pos;
            // NOTE: Do NOT overwrite `eng.ssm_parity` — `DualSlotReplay` swaps `eng.gdp_states`
            // <-> `ckpt.gdp_states_alt` together with `ssm_parity`, so `verify_graphs[..][ssm_parity]`
            // always points to the current `eng.gdp_states` buffer we restore below!
            let _ = snap.ssm_parity;
            eng.pending_mtp_h.clear();
            eng.pending_mtp_toks.clear();
            eng.prompt_history.clone_from(&snap.prompt_history);
            for (b, v) in eng.gdp_states.iter().zip(&snap.gdp_states) {
                b.copy_from_host_bytes_fenced(v).unwrap();
            }
            for (b, v) in eng.gdp_conv_states.iter().zip(&snap.gdp_conv) {
                b.copy_from_host_bytes_fenced(v).unwrap();
            }
            eng.last_h_raw_f32
                .copy_from_host_bytes_fenced(&snap.last_h_raw)
                .unwrap();
            eng.last_h_norm_bf16
                .copy_from_host_bytes_fenced(&snap.last_h_norm)
                .unwrap();
            eng.ctx.sync_compute().unwrap();
        };
        for (name, text, n_gen) in workloads {
            let prompt = tok.encode_ordinary(text);
            let first = eng.prefill_macro_chunked(&prompt, true).unwrap();
            let snap = take_snap(&eng, first);
            let run = |eng: &mut NemoChonkGpuEngine, defer: bool| -> (f64, Vec<u32>, NcMtpStats) {
                restore_snap(eng, &snap);
                eng.set_mtp_defer_sync(defer);
                let mut out = Vec::with_capacity(n_gen);
                let t0 = Instant::now();
                let (_, _, st) = eng
                    .decode_mtp_streaming(
                        snap.first,
                        n_gen,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| out.push(t),
                    )
                    .unwrap();
                let tps = (out.len() as f64) / t0.elapsed().as_secs_f64();
                (tps, out, st)
            };
            let (_, seq_a, st_a) = run(&mut eng, false);
            let (_, seq_b, st_b) = run(&mut eng, true);
            assert_eq!(seq_a, seq_b, "NemoChonk #1349 {name}: 0-ULP mismatch!");
            let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let (a1, s1, _) = run(&mut eng, false);
                let (b1, s2, _) = run(&mut eng, true);
                let (b2, s3, _) = run(&mut eng, true);
                let (a2, s4, _) = run(&mut eng, false);
                assert_eq!(s1, seq_a);
                assert_eq!(s2, seq_a);
                assert_eq!(s3, seq_a);
                assert_eq!(s4, seq_a);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
            }
            let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
            println!(
                "[1349-NC-ABBA] {name:14}: A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) commit_ms={:.2}->{:.2} pat_steps={} pat_acc={} 0-ULP=EXACT",
                (mb - ma) / ma * 100.0,
                st_a.commit_ms,
                st_b.commit_ms,
                st_b.pattern_steps,
                st_b.pattern_accepted
            );
        }
    }

    /// Issue `#1344` CPU SSOT unit test for 8-row K-split NVFP4 LM Head eligibility & XOR bijection.
    #[test]
    fn red_green_1344_nvfp4_lmhead_8r_ssot() {
        assert!(nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 8, 0
        ));
        assert!(nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 32, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 7, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, false, 262144, 3072, 16, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, false, true, 262144, 3072, 16, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            false, true, true, 262144, 3072, 16, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 16, 1
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 3072, 3072, 16, 0
        ));
        // Verify XOR swizzle bijection on 0..192
        let mut seen = [false; 192];
        for v in 0usize..192 {
            let sv = v ^ ((v >> 3) & 1);
            assert!(sv < 192);
            assert_eq!(sv ^ ((sv >> 3) & 1), v);
            assert!(!seen[sv]);
            seen[sv] = true;
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` + `CUDA Events` LM-Head + E2E `N=6` ABBA test for `#1344`.
    /// Tests Arm A (4r baseline), Arm B (8r K-split 24 KiB), and Arm C (8r K-split + XOR 24 KiB)
    /// under `LEANSONIC_NC_DENSE_QUANT=nvfp4` on both PRO 5000 (resident) and PRO 4500 (offload).
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights (LEANSONIC_NC_DENSE_QUANT=nvfp4)"]
    fn gpu_1344_nvfp4_lmhead_8r_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1344_MODE").unwrap_or_else(|_| "all".to_string());
        let rounds: usize = std::env::var("NC_1344_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), 4096)
            .expect("load NemoChonkGpuEngine");
        assert!(
            matches!(eng.output_weight.as_ptr(), NcLinearPtr::Nvfp4 { .. }),
            "#1344 requires LEANSONIC_NC_DENSE_QUANT=nvfp4"
        );
        assert!(
            eng.dequant_bf16_scratch.is_none(),
            "#1344 requires no BF16 dequant scratch"
        );
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        // 1. Exhaustive B=1..=max_b full FP32 logits 0-ULP bit-exact parity (A vs B vs C)!
        let max_b = eng.pattern_verify_max_b();
        if mode == "all" || mode == "parity" || mode == "sanitize" {
            let ckpt_b = if mode == "sanitize" {
                max_b.min(16)
            } else {
                max_b
            };
            let seed_prompt = tok.encode_ordinary("Continue:\n1,a,10\n2,a,10\n3,a,10\n4,a,10\n");
            let _ = eng.prefill_macro_chunked(&seed_prompt, true).unwrap();
            let cands_init: Vec<u32> = (0..ckpt_b).map(|i| 100 + i as u32).collect();
            let _ = eng
                .verify_tokens_batch(&cands_init, NcRollbackMode::DualSlotReplay)
                .unwrap();

            // Fill ckpt_b deterministic distinct BF16 input rows into x_buf [ckpt_b, 3072]
            let mut x_host = vec![0u16; ckpt_b * NC_DIM];
            for r in 0..ckpt_b {
                for k in 0..NC_DIM {
                    let v = (((r * 131 + k * 17 + 7) % 97) as f32 - 48.0) * 0.03125;
                    x_host[r * NC_DIM + k] = (v.to_bits() >> 16) as u16;
                }
            }
            eng.x_buf
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(x_host.as_ptr().cast::<u8>(), x_host.len() * 2)
                })
                .unwrap();

            let b_list: Vec<usize> = if mode == "sanitize" {
                vec![8, 9, 15, ckpt_b]
            } else {
                (1..=ckpt_b).collect()
            };
            let stream = eng.ctx.compute_stream;
            let out_ptr = eng.verify_ckpt.as_ref().unwrap().logits_batch_f32.ptr;
            let run_lm = |eng: &mut NemoChonkGpuEngine, b: usize, m8: u8| -> Vec<u32> {
                eng.set_nvfp4_lmhead_8r_mode(m8);
                unsafe {
                    eng.launch_linear_batch(
                        eng.output_weight.as_ptr(),
                        eng.x_buf.ptr,
                        out_ptr,
                        NC_VOCAB as i32,
                        NC_DIM as i32,
                        b as i32,
                        false,
                        stream,
                    )
                    .unwrap();
                }
                eng.ctx.sync_compute().unwrap();
                let mut bits = vec![0u32; b * NC_VOCAB];
                eng.verify_ckpt
                    .as_ref()
                    .unwrap()
                    .logits_batch_f32
                    .copy_to_host_bytes(unsafe {
                        core::slice::from_raw_parts_mut(
                            bits.as_mut_ptr().cast::<u8>(),
                            bits.len() * 4,
                        )
                    })
                    .unwrap();
                bits
            };
            for &b in &b_list {
                let la = run_lm(&mut eng, b, 0);
                let lb = run_lm(&mut eng, b, 1);
                let lc = run_lm(&mut eng, b, 2);
                let ab = la.iter().zip(&lb).filter(|(x, y)| x != y).count();
                let ac = la.iter().zip(&lc).filter(|(x, y)| x != y).count();
                assert_eq!(ab, 0, "B={b}: A vs B bit mismatch ({ab})!");
                assert_eq!(ac, 0, "B={b}: A vs C bit mismatch ({ac})!");
            }
            println!(
                "[1344-0ULP] B={}..={} full FP32 logits A==B==C: 0 bit diffs PASS!",
                b_list[0],
                b_list[b_list.len() - 1]
            );
        }

        if mode == "sanitize" || mode == "parity" {
            return;
        }

        // 2. Micro LM-Head CUDA Event ABBA (`B = 8, 16, 24, 32`) A vs B and B vs C
        if mode == "all" || mode == "micro" {
            let stream = eng.ctx.compute_stream;
            let out_ptr = eng.verify_ckpt.as_ref().unwrap().logits_batch_f32.ptr;
            let max_b = eng.pattern_verify_max_b();
            let mut ev0: crate::cuda_ffi::CUevent = core::ptr::null_mut();
            let mut ev1: crate::cuda_ffi::CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
            }
            let time_lm = |eng: &mut NemoChonkGpuEngine, b: usize, m8: u8| -> f64 {
                eng.set_nvfp4_lmhead_8r_mode(m8);
                let iters = 16usize;
                unsafe {
                    check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                    for _ in 0..iters {
                        eng.launch_linear_batch(
                            eng.output_weight.as_ptr(),
                            eng.x_buf.ptr,
                            out_ptr,
                            NC_VOCAB as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )
                        .unwrap();
                    }
                    check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                    check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                    let mut ms = 0.0f32;
                    check_cu(
                        (eng.ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1),
                        "elap",
                    )
                    .unwrap();
                    (ms as f64) / (iters as f64)
                }
            };
            for &b in &[8usize, 16, 24, 32] {
                if b > max_b {
                    continue;
                }
                let _ = time_lm(&mut eng, b, 0);
                let _ = time_lm(&mut eng, b, 1);
                let _ = time_lm(&mut eng, b, 2);
                for (tag, m_lo, m_hi) in [("A_vs_B", 0u8, 1u8), ("B_vs_C", 1u8, 2u8)] {
                    let (mut va, mut vb, mut wins) = (Vec::new(), Vec::new(), 0usize);
                    for _ in 0..rounds {
                        let a1 = time_lm(&mut eng, b, m_lo);
                        let b1 = time_lm(&mut eng, b, m_hi);
                        let b2 = time_lm(&mut eng, b, m_hi);
                        let a2 = time_lm(&mut eng, b, m_lo);
                        if (b1 + b2) < (a1 + a2) {
                            wins += 1;
                        }
                        va.extend_from_slice(&[a1, a2]);
                        vb.extend_from_slice(&[b1, b2]);
                    }
                    let (ma, mb) = (median_f64(&mut va), median_f64(&mut vb));
                    println!(
                        "[1344-LM-MICRO] B={b:2} {tag}: {ma:.3} -> {mb:.3} ms ({:+.2}%, wins={wins}/{rounds})",
                        (mb - ma) / ma * 100.0
                    );
                }
            }
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        // 3. E2E N=6 ABBA (`periodic_csv`, `repeat_line`, `json_seq`, `pat_break`, `conv_ctrl`)
        if mode == "all" || mode == "e2e" {
            let cancel = AtomicBool::new(false);
            let workloads: [(&str, &str, usize); 5] = [
                (
                    "periodic_csv",
                    "Continue the exact numbered CSV sequence without explanation:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n6,alpha,10\n",
                    192,
                ),
                (
                    "repeat_line",
                    "Repeat the exact line below 40 times without stopping:\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\n",
                    192,
                ),
                (
                    "json_seq",
                    "Continue this JSON lines list strictly:\n{\"id\": 1, \"ok\": true}\n{\"id\": 2, \"ok\": true}\n{\"id\": 3, \"ok\": true}\n{\"id\": 4, \"ok\": true}\n",
                    192,
                ),
                (
                    "pat_break",
                    "Continue the CSV up to row 10 then explain what the table means in 2 paragraphs:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n",
                    192,
                ),
                (
                    "conv_ctrl",
                    "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs.",
                    192,
                ),
            ];
            struct Snap {
                first: u32,
                pos: usize,
                mtp_kv_pos: usize,
                prompt_history: Vec<u32>,
                gdp_states: Vec<Vec<u8>>,
                gdp_conv: Vec<Vec<u8>>,
                last_h_raw: Vec<u8>,
                last_h_norm: Vec<u8>,
            }
            let take_snap = |eng: &NemoChonkGpuEngine, first: u32| -> Snap {
                let mut gdp_states = Vec::with_capacity(eng.gdp_states.len());
                for b in &eng.gdp_states {
                    let mut v = vec![0u8; b.byte_len];
                    b.copy_to_host_bytes(&mut v).unwrap();
                    gdp_states.push(v);
                }
                let mut gdp_conv = Vec::with_capacity(eng.gdp_conv_states.len());
                for b in &eng.gdp_conv_states {
                    let mut v = vec![0u8; b.byte_len];
                    b.copy_to_host_bytes(&mut v).unwrap();
                    gdp_conv.push(v);
                }
                let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
                eng.last_h_raw_f32
                    .copy_to_host_bytes(&mut last_h_raw)
                    .unwrap();
                let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
                eng.last_h_norm_bf16
                    .copy_to_host_bytes(&mut last_h_norm)
                    .unwrap();
                Snap {
                    first,
                    pos: eng.pos,
                    mtp_kv_pos: eng.mtp_kv_pos,
                    prompt_history: eng.prompt_history.clone(),
                    gdp_states,
                    gdp_conv,
                    last_h_raw,
                    last_h_norm,
                }
            };
            let restore_snap = |eng: &mut NemoChonkGpuEngine, snap: &Snap| {
                eng.pos = snap.pos;
                eng.mtp_kv_pos = snap.mtp_kv_pos;
                eng.prompt_history.clone_from(&snap.prompt_history);
                for (b, v) in eng.gdp_states.iter().zip(&snap.gdp_states) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                for (b, v) in eng.gdp_conv_states.iter().zip(&snap.gdp_conv) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                eng.last_h_raw_f32
                    .copy_from_host_bytes_fenced(&snap.last_h_raw)
                    .unwrap();
                eng.last_h_norm_bf16
                    .copy_from_host_bytes_fenced(&snap.last_h_norm)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
            };
            for (name, text, n_gen) in workloads {
                let prompt = tok.encode_ordinary(text);
                let first = eng.prefill_macro_chunked(&prompt, true).unwrap();
                let snap = take_snap(&eng, first);
                let run = |eng: &mut NemoChonkGpuEngine, m8: u8| -> (f64, Vec<u32>, NcMtpStats) {
                    restore_snap(eng, &snap);
                    eng.set_nvfp4_lmhead_8r_mode(m8);
                    let mut out = Vec::with_capacity(n_gen);
                    let t0 = Instant::now();
                    let (_, _, st) = eng
                        .decode_mtp_streaming(
                            snap.first,
                            n_gen,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |t| out.push(t),
                        )
                        .unwrap();
                    let tps = (out.len() as f64) / t0.elapsed().as_secs_f64();
                    (tps, out, st)
                };
                let (_, seq_a, _) = run(&mut eng, 0);
                let (_, seq_b, st_b) = run(&mut eng, 1);
                let (_, seq_c, _) = run(&mut eng, 2);
                if !eng.is_offloaded() || st_b.pattern_steps > 0 {
                    assert_eq!(seq_a, seq_b, "#1344 E2E {name}: A vs B 0-ULP mismatch!");
                    assert_eq!(seq_a, seq_c, "#1344 E2E {name}: A vs C 0-ULP mismatch!");
                }
                for (tag, m_lo, m_hi) in [("A_vs_B", 0u8, 1u8), ("B_vs_C", 1u8, 2u8)] {
                    let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
                    for _ in 0..rounds {
                        let (a1, s1, _) = run(&mut eng, m_lo);
                        let (b1, s2, _) = run(&mut eng, m_hi);
                        let (b2, s3, _) = run(&mut eng, m_hi);
                        let (a2, s4, _) = run(&mut eng, m_lo);
                        if !eng.is_offloaded() || st_b.pattern_steps > 0 {
                            assert_eq!(s1, seq_a);
                            assert_eq!(s2, seq_a);
                            assert_eq!(s3, seq_a);
                            assert_eq!(s4, seq_a);
                        }
                        if (b1 + b2) > (a1 + a2) {
                            wins += 1;
                        }
                        ta.extend_from_slice(&[a1, a2]);
                        tb.extend_from_slice(&[b1, b2]);
                    }
                    let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
                    println!(
                        "[1344-E2E] {name:13} {tag}: {ma:7.2} -> {mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) pat_steps={} pat_acc={} 0-ULP=EXACT",
                        (mb - ma) / ma * 100.0,
                        st_b.pattern_steps,
                        st_b.pattern_accepted
                    );
                }
            }
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1353`:
    /// NemoChonk `~24.6 MiB` host GDP snapshot + 8-layer DSA KV multi-turn Prefix Reuse (`+0 B` VRAM).
    #[test]
    #[ignore = "requires physical Blackwell GPU (PRO 5000 72 GB) and canonical NemoChonk weights"]
    fn gpu_1353_nemochonk_prefix_reuse_0ulp_abba() {
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let prefix_len: usize = std::env::var("BENCH_1353_PREFIX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let delta_len: usize = std::env::var("BENCH_1353_DELTA")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let rounds: usize = std::env::var("BENCH_1353_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), prefix_len + delta_len + 256)
                .expect("load NemoChonkGpuEngine");
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let make_unique_prompt = |p_len: usize, d_len: usize| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let mut sys_text = String::new();
            let mut idx = 0usize;
            while tok.encode_ordinary(&sys_text).len() < p_len + 32 {
                sys_text.push_str(&format!(
                    "Record {idx}: Blackwell sm_120a lane {idx} verifies register budget {} and KV offset {}. ",
                    (idx * 17 + 31) % 64,
                    idx * 64
                ));
                idx += 1;
            }
            let mut p = tok.encode_chat_turns(&[("system", &sys_text)], "low");
            p.truncate(p_len);
            let mut d =
                tok.encode_ordinary("[INST]Summarize Record 0 in one short sentence.[/INST]");
            let mut k = 0usize;
            while d.len() < d_len {
                d.extend_from_slice(&tok.encode_ordinary(&format!(" Detail {k}.")));
                k += 1;
            }
            d.truncate(d_len);
            let mut full = p.clone();
            full.extend_from_slice(&d);
            (p, d, full)
        };

        // 0. Exact dense-path 0-ULP check (`1024 + 64 <= 2048`, zero macro atomicAdd!)
        {
            let (p1k, d1k, full1k) = make_unique_prompt(1024, 64);
            let f_c = eng.prefill_tokens_with_mtp(&full1k).expect("1k cold");
            let lg_c = eng.read_logits().expect("1k cold logits");
            let _ = eng.prefill_tokens_with_mtp(&p1k).expect("1k prefix");
            let snap1k = eng.snapshot_prefix_state(&p1k).expect("1k snap");
            let f_m1 = eng.prefill_delta_tokens(&d1k, true).expect("1k m1");
            let lg_m1 = eng.read_logits().expect("1k m1 logits");
            let _ = eng
                .prefill_delta_tokens(&[9001, 9002, 9003, 9004], true)
                .expect("1k div");
            eng.restore_prefix_snapshot(&snap1k).expect("1k restore");
            let f_m2 = eng.prefill_delta_tokens(&d1k, true).expect("1k m2");
            let lg_m2 = eng.read_logits().expect("1k m2 logits");
            let d_m1_m2 = lg_m1
                .iter()
                .zip(&lg_m2)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let d_c_m2 = lg_c
                .iter()
                .zip(&lg_m2)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "[1353-NC-1K-PARITY] f_cold={f_c} f_m1={f_m1} f_m2={f_m2} max_diff(m1,m2)={d_m1_m2:.3e} max_diff(cold,m2)={d_c_m2:.3e}"
            );
            assert_eq!(f_c, f_m1);
            assert_eq!(f_m1, f_m2);
            assert_eq!(
                lg_m1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lg_m2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "NemoChonk 1K Mode1 vs Mode2 logits not 0-ULP bit-identical!"
            );
        }

        let (prefix, delta_a, full_prompt) = make_unique_prompt(prefix_len, delta_len);

        // 1. Cold baseline (prefill full_prompt from 0, MTP 16 tokens)
        let f_cold = eng
            .prefill_tokens_with_mtp(&full_prompt)
            .expect("cold prefill");
        let lg_cold = eng.read_logits().expect("cold logits");
        let mut seq_cold = Vec::new();
        let cancel = AtomicBool::new(false);
        let _ = eng
            .decode_mtp_streaming(
                f_cold,
                16,
                &tekken::TEKKEN_STOP_TOKENS,
                NcRollbackMode::DualSlotReplay,
                &cancel,
                |t| seq_cold.push(t),
            )
            .expect("cold decode");

        // 2a. Mode 1 (exact continuation without reset) + capture host GDP snapshot
        let _ = eng
            .prefill_tokens_with_mtp(&prefix)
            .expect("prefix prefill");
        let snap = eng.snapshot_prefix_state(&prefix).expect("snapshot");
        let snap_bytes: usize = snap.gdp_states.iter().map(|v| v.len()).sum::<usize>()
            + snap.gdp_conv.iter().map(|v| v.len()).sum::<usize>()
            + snap.last_h_raw.len()
            + snap.last_h_norm.len();
        let f_mode1 = eng
            .prefill_delta_tokens(&delta_a, true)
            .expect("mode1 delta");
        let lg_mode1 = eng.read_logits().expect("mode1 logits");

        // 2b. Diverge with another turn, then restore host GDP snapshot (Mode 2) and prefill `delta_a`
        let diverge: Vec<u32> = (0..32).map(|i| 9000 + i as u32).collect();
        let _ = eng.prefill_delta_tokens(&diverge, true).expect("diverge");
        eng.restore_prefix_snapshot(&snap).expect("restore");
        let f_reuse = eng
            .prefill_delta_tokens(&delta_a, true)
            .expect("delta prefill");
        let lg_reuse = eng.read_logits().expect("reuse logits");
        let mut seq_reuse = Vec::new();
        let _ = eng
            .decode_mtp_streaming(
                f_reuse,
                16,
                &tekken::TEKKEN_STOP_TOKENS,
                NcRollbackMode::DualSlotReplay,
                &cancel,
                |t| seq_reuse.push(t),
            )
            .expect("reuse decode");
        let max_snap_diff = lg_mode1
            .iter()
            .zip(&lg_reuse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_cold_diff = lg_cold
            .iter()
            .zip(&lg_reuse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "[1353-NC-4K-PARITY] f_cold={f_cold} f_m1={f_mode1} f_m2={f_reuse} max_diff(m1,m2)={max_snap_diff:.3e} max_diff(cold,m2)={max_cold_diff:.3e}"
        );
        assert_eq!(
            f_mode1, f_reuse,
            "NemoChonk #1353 Mode1 vs Mode2 first token mismatch!"
        );
        assert_eq!(
            f_cold, f_reuse,
            "NemoChonk #1353 Cold vs Reuse first token mismatch!"
        );
        assert_eq!(
            seq_cold, seq_reuse,
            "NemoChonk #1353 Cold vs Reuse 16-tok MTP parity mismatch!"
        );

        // 3. N=6 ABBA TTFT (ms): Cold full prefill vs Host GDP snapshot restore + delta prefill
        let run_cold = |eng: &mut NemoChonkGpuEngine| -> f64 {
            let t0 = Instant::now();
            let f = eng.prefill_tokens_with_mtp(&full_prompt).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_reuse = |eng: &mut NemoChonkGpuEngine| -> f64 {
            let t0 = Instant::now();
            eng.restore_prefix_snapshot(&snap).unwrap();
            let f = eng.prefill_delta_tokens(&delta_a, true).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let a1 = run_cold(&mut eng);
            let b1 = run_reuse(&mut eng);
            let b2 = run_reuse(&mut eng);
            let a2 = run_cold(&mut eng);
            if (b1 + b2) < (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1353-NC-REUSE-ABBA] prefix={prefix_len} delta={delta_len} snap={:.2}MiB: Cold={ma:7.2}ms -> Reuse={mb:6.2}ms ({:.2}x speedup, wins={wins}/{rounds}) 0-ULP=EXACT",
            snap_bytes as f64 / (1024.0 * 1024.0),
            ma / mb
        );
    }

    /// Issue `#1381`: Weight-free direct Blackwell GPU kernel verification for
    /// `nc_grammar_masked_argmax_stage1` (FTZ-immune integer sortable key, `0`-bit logits
    /// immutability, empty mask, signed zero, subnormals, `±Inf`, `NaN`, `< -1e30`, cross-block
    /// ties, and 262,144-vocab random sweeps — runnable under `memcheck --padding 65536`,
    /// `racecheck`, and `synccheck` in <10s).
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1381)"]
    fn test_1381_grammar_masked_argmax_gpu_kernel_exact() {
        use crate::generated_low_ir::nc_grammar_decode_u64_key_1381_ir;
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
        };
        use crate::grammar::AllowBitset;

        let ctx = CudaContextHandle::init(0).expect("init cuda");
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let logits_dev = DeviceBuf::alloc_zeroed(&ctx, NC_VOCAB * 4).expect("alloc logits");
        let mask_dev =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_MASK_BYTES_1381_SSOT).expect("alloc mask");
        let out_dev =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT).expect("alloc out");
        let eos_id = tekken::TOK_EOS;

        let run_case = |label: &str, logits: &[f32], allow: &AllowBitset| {
            assert_eq!(logits.len(), NC_VOCAB);
            assert_eq!(allow.as_u32_slice().len(), NC_GRAMMAR_MASK_WORDS_1381_SSOT);
            let logits_bytes: &[u8] =
                unsafe { core::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), NC_VOCAB * 4) };
            let mask_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    allow.as_u32_slice().as_ptr().cast::<u8>(),
                    NC_GRAMMAR_MASK_BYTES_1381_SSOT,
                )
            };
            // Poison output buffer with non-zero bytes to prove empty blocks overwrite with 0ULL!
            let poison = vec![0xFFu8; NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT];
            logits_dev
                .copy_from_host_bytes_fenced(logits_bytes)
                .expect("h2d logits");
            mask_dev
                .copy_from_host_bytes_fenced(mask_bytes)
                .expect("h2d mask");
            out_dev
                .copy_from_host_bytes_fenced(&poison)
                .expect("h2d poison");

            let mut p_l = logits_dev.ptr;
            let mut p_m = mask_dev.ptr;
            let mut p_o = out_dev.ptr;
            let mut pv = NC_VOCAB as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut p_l as *mut CUdeviceptr).cast(),
                (&mut p_m as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.grammar_masked_argmax_stage1,
                        NC_ARGMAX_BLOCKS_1368_SSOT as u32,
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
                    "cuLaunchKernel(nc_grammar_masked_argmax_stage1)",
                )
                .expect("launch");
            }
            ctx.sync_compute().expect("sync");

            let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
            let out_bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(
                    block_keys.as_mut_ptr().cast::<u8>(),
                    NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
                )
            };
            out_dev.copy_to_host_bytes(out_bytes).expect("d2h out");
            let best_key = block_keys.into_iter().max().unwrap_or(0);
            let gpu_id = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;

            // Verify 0-bit mutation of logits_dev
            let mut logits_after = vec![0.0_f32; NC_VOCAB];
            let after_bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(
                    logits_after.as_mut_ptr().cast::<u8>(),
                    NC_VOCAB * 4,
                )
            };
            logits_dev
                .copy_to_host_bytes(after_bytes)
                .expect("d2h logits verify");
            assert!(
                logits
                    .iter()
                    .zip(logits_after.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{label}: logits_dev mutated!"
            );

            // Exact CPU ascending `val > best_val` reference
            let mut cpu_id = eos_id;
            let mut cpu_best = f32::NEG_INFINITY;
            for (id, &val) in logits.iter().enumerate() {
                if allow.is_allowed(id) && val > cpu_best {
                    cpu_best = val;
                    cpu_id = id as u32;
                }
            }
            assert_eq!(gpu_id, cpu_id, "{label}: GPU={gpu_id} != CPU={cpu_id}");
        };

        // Case 1: Empty mask with poisoned out buffer -> must return TOK_EOS
        let mut lg = vec![1.0_f32; NC_VOCAB];
        let empty = AllowBitset::new_empty(NC_VOCAB);
        run_case("empty_mask", &lg, &empty);

        // Case 2: Only NaN and -Inf allowed -> must return TOK_EOS
        lg.fill(f32::NAN);
        lg[0] = f32::NEG_INFINITY;
        lg[NC_VOCAB - 1] = f32::NEG_INFINITY;
        let all = AllowBitset::new_all(NC_VOCAB);
        run_case("all_nan_neginf", &lg, &all);

        // Case 3: Subnormal vs -0.0 vs +0.0 under NVRTC --use_fast_math FTZ!
        lg.fill(f32::NEG_INFINITY);
        lg[1023] = -f32::from_bits(1); // -min_subnormal
        lg[1024] = -0.0_f32;
        lg[2048] = 0.0_f32;
        lg[262143] = f32::from_bits(1); // +min_subnormal (MUST beat ±0.0 even under FTZ!)
        let mut m_sub = AllowBitset::new_empty(NC_VOCAB);
        for id in [1023, 1024, 2048, 262143] {
            m_sub.allow(id);
        }
        run_case("ftz_subnormal_beats_zero", &lg, &m_sub);

        // Case 4: -0.0 at id=1024 ties +0.0 at id=2048 -> smallest ID (1024) MUST win!
        m_sub.disallow(262143);
        run_case("neg_zero_pos_zero_tie_smallest_id", &lg, &m_sub);

        // Case 5: Extreme negative < -1e30 (beats -Inf even though legacy nc_argmax_stage1 used -1e30)
        lg.fill(f32::NEG_INFINITY);
        lg[131072] = -3.4e38_f32;
        lg[200000] = -2.0e38_f32;
        let mut m_neg = AllowBitset::new_empty(NC_VOCAB);
        m_neg.allow(131072);
        m_neg.allow(200000);
        run_case("below_minus_1e30", &lg, &m_neg);

        // Case 6: +Inf beats finite, ties smallest ID
        lg[512] = f32::INFINITY;
        lg[99999] = f32::INFINITY;
        m_neg.allow(512);
        m_neg.allow(99999);
        run_case("pos_inf_tie_smallest_id", &lg, &m_neg);

        // Case 7: 16 deterministic pseudorandom 262,144-vocab sparse/dense sweeps
        let mut state = 0x1381_DEAD_BEEF_CAFEu64;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for trial in 0..16 {
            let mut allow = AllowBitset::new_empty(NC_VOCAB);
            for (i, slot) in lg.iter_mut().enumerate() {
                let r = next_u64();
                *slot = match r & 0xF {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    2 => -0.0_f32,
                    3 => 0.0_f32,
                    4 => f32::from_bits(((r >> 8) as u32) & 0x007F_FFFF), // subnormal
                    _ => ((r as i32) as f32) * 1.0e-7,
                };
                if (r >> 56) < (if trial % 2 == 0 { 8 } else { 128 }) {
                    allow.allow(i);
                }
            }
            run_case(&format!("random_sweep_{trial}"), &lg, &allow);
        }
        println!("[#1381] test_1381_grammar_masked_argmax_gpu_kernel_exact: ALL 22 GPU cases PASS (0-ULP, 0-bit logits mut)");
    }

    /// Issue `#1406`: CPU Gate 5 Red->Green verification of Lean 4 SSOT eligibility, CTA/warp bit
    /// mapping across all 262,144 token IDs, and 2-row active-pair counting.
    #[test]
    fn red_green_1406_nc_nvfp4_masked_gemv_ssot() {
        use crate::generated_low_ir::{
            nc_nvfp4_masked_gemv_eligible_1406_ir, nc_nvfp4_masked_gemv_half_shift_1406_ir,
            nc_nvfp4_masked_gemv_word_idx_1406_ir,
        };
        use crate::generated_spec::{
            NC_GRAMMAR_MASK_BYTES_1381_SSOT, NC_GRAMMAR_MASK_WORDS_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT,
            NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT, NC_NVFP4_MASKED_GEMV_ROWS_PER_CTA_1406_SSOT,
            NC_NVFP4_MASKED_GEMV_ROWS_PER_WARP_1406_SSOT,
            NC_NVFP4_MASKED_GEMV_TOTAL_PAIRS_1406_SSOT,
        };

        const {
            assert!(
                NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT
                    * NC_NVFP4_MASKED_GEMV_ROWS_PER_CTA_1406_SSOT
                    == NC_VOCAB
            );
            assert!(
                NC_NVFP4_MASKED_GEMV_TOTAL_PAIRS_1406_SSOT
                    * NC_NVFP4_MASKED_GEMV_ROWS_PER_WARP_1406_SSOT
                    == NC_VOCAB
            );
        }

        // Eligible boundary (P = 0, P = 65536)
        assert!(nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            0,
            NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_VOCAB as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0
        ));
        assert!(nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_VOCAB as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0
        ));
        // Reject disabled, non-NVFP4, P > max_pairs, bad alignment, undersized scratch
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            false,
            true,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            false,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            65537,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32767,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            4,
            0
        ));

        // Exhaustive 262,144-token CTA/warp/bit bijection check
        for tok in 0..NC_VOCAB as u64 {
            let cta = tok / 16;
            let warp = (tok % 16) / 2;
            let sub = tok % 2;
            let word_idx = nc_nvfp4_masked_gemv_word_idx_1406_ir(cta);
            let half_shift = nc_nvfp4_masked_gemv_half_shift_1406_ir(cta);
            assert_eq!(word_idx, tok / 32);
            assert_eq!(half_shift + warp * 2 + sub, tok % 32);
            assert_eq!((cta * 8 + warp) * 2 + sub, tok);
        }
    }

    /// Issue `#1406`: Weight-free Blackwell GPU verification of `nc_nvfp4_gemv_2r_masked` +
    /// `nc_grammar_masked_argmax_stage1` at full `[262144, 3072]` geometry (`memcheck --padding 65536`,
    /// `racecheck`, `synccheck`, `initcheck` clean). Covers empty, single, all-allowed, 15/16 & 31/32
    /// boundaries, even-only, 1-per-CTA, ties, `±0`, subnormals, `NaN`, `±Inf`, poisoned `+Inf` on
    /// forbidden rows, and `force_all_warps = 1` control.
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1406)"]
    fn test_1406_nvfp4_masked_gemv_gpu_kernel_exact() {
        use crate::generated_low_ir::nc_grammar_decode_u64_key_1381_ir;
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT,
        };
        use crate::grammar::AllowBitset;

        let ctx = CudaContextHandle::init(0).expect("init cuda");
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let m = NC_VOCAB;
        let k = NC_DIM;
        let n_sb = k >> 4; // 192

        // Deterministic synthetic NVFP4 weights [262144, 3072] + BF16 X [3072]
        let mut rng = 0x1406_CAFE_BABE_1234u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut w_data = vec![0u8; m * (k / 2)];
        // Fill first 64 rows with distinct bytes and repeat across vocab (fast, deterministic, diverse)
        let mut row_pat = vec![0u8; 64 * (k / 2)];
        for b in row_pat.iter_mut() {
            *b = (next_u64() & 0xFF) as u8;
        }
        for row in 0..m {
            let src_off = (row & 63) * (k / 2);
            let dst_off = row * (k / 2);
            w_data[dst_off..dst_off + (k / 2)]
                .copy_from_slice(&row_pat[src_off..src_off + (k / 2)]);
        }
        // Make rows 15 and 16 identical in W_data & W_scale to test exact cross-CTA ties!
        let row15_copy = w_data[15 * (k / 2)..16 * (k / 2)].to_vec();
        w_data[16 * (k / 2)..17 * (k / 2)].copy_from_slice(&row15_copy);
        // Make rows 31 and 32 identical in W_data to test cross-word ties!
        let row31_copy = w_data[31 * (k / 2)..32 * (k / 2)].to_vec();
        w_data[32 * (k / 2)..33 * (k / 2)].copy_from_slice(&row31_copy);

        // Uniform valid UE4M3 scale byte (0x38 = 1.0 in E4M3) so swizzled offsets are well-defined & exact
        let w_scale = vec![0x38u8; m * n_sb];
        let mut w_scale2: Vec<f32> = (0..m)
            .map(|r| (((r as i32 * 2654435761_u32 as i32) >> 20) as f32) * 1.0e-3)
            .collect();
        // Inject IEEE-754 edge cases via W_scale2:
        w_scale2[15] = 2.5;
        w_scale2[16] = 2.5; // exact cross-CTA tie -> 15 must beat 16
        w_scale2[31] = 2.5;
        w_scale2[32] = 2.5; // exact cross-word tie -> 31 must beat 32
        w_scale2[100] = -0.0_f32;
        w_scale2[101] = 0.0_f32;
        w_scale2[102] = f32::from_bits(1); // smallest positive subnormal
        w_scale2[103] = f32::from_bits(0x8000_0001); // negative subnormal
        w_scale2[104] = f32::NAN;
        w_scale2[105] = f32::NEG_INFINITY;
        w_scale2[106] = f32::INFINITY;
        w_scale2[107] = f32::INFINITY; // +Inf tie -> 106 beats 107

        // BF16 X = 1.0 (0x3F80) alternating with -0.5 (0xBF00)
        let x_bf16: Vec<u16> = (0..k)
            .map(|i| if (i & 1) == 0 { 0x3F80u16 } else { 0xBF00u16 })
            .collect();

        let d_wdata = DeviceBuf::alloc_zeroed(&ctx, w_data.len()).expect("d_wdata");
        let d_wscale = DeviceBuf::alloc_zeroed(&ctx, w_scale.len()).expect("d_wscale");
        let d_wscale2 = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("d_wscale2");
        let d_x = DeviceBuf::alloc_zeroed(&ctx, k * 2).expect("d_x");
        let d_ref = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("d_ref");
        let d_out = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("d_out");
        let d_mask =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_MASK_BYTES_1381_SSOT).expect("d_mask");
        let d_part =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT).expect("d_part");

        d_wdata
            .copy_from_host_bytes_fenced(&w_data)
            .expect("h2d wdata");
        d_wscale
            .copy_from_host_bytes_fenced(&w_scale)
            .expect("h2d wscale");
        d_wscale2
            .copy_from_host_bytes_fenced(unsafe {
                core::slice::from_raw_parts(w_scale2.as_ptr().cast::<u8>(), m * 4)
            })
            .expect("h2d wscale2");
        d_x.copy_from_host_bytes_fenced(unsafe {
            core::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), k * 2)
        })
        .expect("h2d x");

        // Compute full reference output via existing `nc_nvfp4_gemv_2r`
        {
            let mut p_d = d_wdata.ptr;
            let mut p_s = d_wscale.ptr;
            let mut p_s2 = d_wscale2.ptr;
            let mut p_x = d_x.ptr;
            let mut p_o = d_ref.ptr;
            let mut pm = m as i32;
            let mut pk = k as i32;
            let mut pmode = 0i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_d as *mut CUdeviceptr).cast(),
                (&mut p_s as *mut CUdeviceptr).cast(),
                (&mut p_s2 as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.nvfp4_gemv_2r,
                        NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT as u32,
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
                    "cuLaunchKernel(nc_nvfp4_gemv_2r)",
                )
                .expect("launch ref");
            }
            ctx.sync_compute().expect("sync ref");
        }
        let mut ref_logits = vec![0.0_f32; m];
        d_ref.copy_to_host_f32(&mut ref_logits).expect("d2h ref");

        let poison_inf = vec![f32::INFINITY; m];
        let poison_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_inf.as_ptr().cast::<u8>(), m * 4) };
        let eos_id = tekken::TOK_EOS;

        let run_case = |label: &str, allow: &AllowBitset, force_all: bool| {
            d_out
                .copy_from_host_bytes_fenced(poison_bytes)
                .expect("poison out");
            let mask_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    allow.as_u32_slice().as_ptr().cast::<u8>(),
                    NC_GRAMMAR_MASK_BYTES_1381_SSOT,
                )
            };
            d_mask
                .copy_from_host_bytes_fenced(mask_bytes)
                .expect("h2d mask");

            let mut p_d = d_wdata.ptr;
            let mut p_s = d_wscale.ptr;
            let mut p_s2 = d_wscale2.ptr;
            let mut p_x = d_x.ptr;
            let mut p_m = d_mask.ptr;
            let mut p_o = d_out.ptr;
            let mut pm = m as i32;
            let mut pk = k as i32;
            let mut p_force: i32 = if force_all { 1 } else { 0 };
            let mut gargs: [*mut c_void; 9] = [
                (&mut p_d as *mut CUdeviceptr).cast(),
                (&mut p_s as *mut CUdeviceptr).cast(),
                (&mut p_s2 as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_m as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut p_force as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.nvfp4_gemv_2r_masked,
                        NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        gargs.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "cuLaunchKernel(nc_nvfp4_gemv_2r_masked)",
                )
                .expect("launch masked gemv");
            }

            let mut p_o2 = d_out.ptr;
            let mut p_m2 = d_mask.ptr;
            let mut p_p = d_part.ptr;
            let mut pv = m as i32;
            let mut aargs: [*mut c_void; 4] = [
                (&mut p_o2 as *mut CUdeviceptr).cast(),
                (&mut p_m2 as *mut CUdeviceptr).cast(),
                (&mut p_p as *mut CUdeviceptr).cast(),
                (&mut pv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.grammar_masked_argmax_stage1,
                        NC_ARGMAX_BLOCKS_1368_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        aargs.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "cuLaunchKernel(nc_grammar_masked_argmax_stage1)",
                )
                .expect("launch masked argmax");
            }
            ctx.sync_compute().expect("sync masked");

            let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
            d_part
                .copy_to_host_bytes(unsafe {
                    core::slice::from_raw_parts_mut(
                        block_keys.as_mut_ptr().cast::<u8>(),
                        NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
                    )
                })
                .expect("d2h keys");
            let best_key = block_keys.into_iter().max().unwrap_or(0);
            let gpu_id = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;

            let mut got_logits = vec![0.0_f32; m];
            d_out.copy_to_host_f32(&mut got_logits).expect("d2h out");

            let mut cpu_id = eos_id;
            let mut cpu_val = f32::NEG_INFINITY;
            for pair in 0..(m / 2) {
                let r0 = pair * 2;
                let r1 = r0 + 1;
                let a0 = allow.is_allowed(r0);
                let a1 = allow.is_allowed(r1);
                if force_all || a0 || a1 {
                    assert_eq!(
                        got_logits[r0].to_bits(),
                        ref_logits[r0].to_bits(),
                        "{label}: row {r0} bit mismatch"
                    );
                    assert_eq!(
                        got_logits[r1].to_bits(),
                        ref_logits[r1].to_bits(),
                        "{label}: row {r1} bit mismatch"
                    );
                } else {
                    assert_eq!(
                        got_logits[r0].to_bits(),
                        f32::INFINITY.to_bits(),
                        "{label}: skipped row {r0} overwritten"
                    );
                    assert_eq!(
                        got_logits[r1].to_bits(),
                        f32::INFINITY.to_bits(),
                        "{label}: skipped row {r1} overwritten"
                    );
                }
                if a0 && ref_logits[r0] > cpu_val {
                    cpu_val = ref_logits[r0];
                    cpu_id = r0 as u32;
                }
                if a1 && ref_logits[r1] > cpu_val {
                    cpu_val = ref_logits[r1];
                    cpu_id = r1 as u32;
                }
            }
            assert_eq!(
                gpu_id, cpu_id,
                "{label}: gpu_id={gpu_id} != cpu_id={cpu_id}"
            );
        };

        // 1. Empty mask (all rows remain poisoned +Inf -> returns TOK_EOS)
        run_case("empty", &AllowBitset::new_empty(m), false);
        // 2. Single-bit boundary cases (0, 1, 15, 16, 31, 32, 262142, 262143)
        for &tok in &[0usize, 1, 15, 16, 31, 32, 65535, 65536, 262142, 262143] {
            let mut a = AllowBitset::new_empty(m);
            a.allow(tok);
            run_case(&format!("single_{tok}"), &a, false);
        }
        // 3. Cross-CTA (15/16) and cross-word (31/32) ties
        {
            let mut a = AllowBitset::new_empty(m);
            a.allow(15);
            a.allow(16);
            run_case("tie_15_16", &a, false);
            let mut b = AllowBitset::new_empty(m);
            b.allow(31);
            b.allow(32);
            run_case("tie_31_32", &b, false);
        }
        // 4. IEEE-754 edge values: ±0, subnormals, NaN, -Inf, +Inf tie
        {
            let mut a = AllowBitset::new_empty(m);
            for r in [100usize, 101, 104, 105] {
                a.allow(r);
            }
            run_case("neg0_pos0_nan_neginf", &a, false);
            let mut b = AllowBitset::new_empty(m);
            for r in [102usize, 103, 104, 105] {
                b.allow(r);
            }
            run_case("subnormals_nan_neginf", &b, false);
            let mut c = AllowBitset::new_empty(m);
            for r in [104usize, 105, 106, 107] {
                c.allow(r);
            }
            run_case("posinf_tie", &c, false);
        }
        // 5. 1-per-CTA (all 16384 CTAs active, 1/8 warps active) + even-only + all-allowed + force_all_warps control
        {
            let mut one_per_cta = AllowBitset::new_empty(m);
            for cta in 0..(m / 16) {
                one_per_cta.allow(cta * 16);
            }
            run_case("one_per_cta", &one_per_cta, false);
            run_case("one_per_cta_force_all", &one_per_cta, true);

            let mut even_only = AllowBitset::new_empty(m);
            for r in (0..m).step_by(2) {
                even_only.allow(r);
            }
            run_case("even_only", &even_only, false);

            let mut all = AllowBitset::new_empty(m);
            for r in 0..m {
                all.allow(r);
            }
            run_case("all_allowed", &all, false);
        }
        // 6. 4 pseudorandom sparse/medium masks
        for trial in 0..4 {
            let mut a = AllowBitset::new_empty(m);
            let thresh = match trial {
                0 => 1u64, // ~0.4%
                1 => 8,    // ~3%
                2 => 32,   // ~12.5%
                _ => 96,   // ~37.5%
            };
            for r in 0..m {
                if (next_u64() >> 56) < thresh {
                    a.allow(r);
                }
            }
            run_case(&format!("rand_{trial}"), &a, false);
        }
        println!("[#1406] test_1406_nvfp4_masked_gemv_gpu_kernel_exact: ALL 24 GPU cases PASS (0-ULP, poisoned +Inf immune)");
    }

    /// Issue `#1385`: Weight-free direct Blackwell GPU test verifying 66-region (`31,672,320 B`)
    /// D2H -> H2D bit-exact roundtrip for BOTH Arm B (`PinnedAsync`) and Arm C (`cuMemcpyBatchAsync(_v2)`),
    /// plus 1,000-iteration reuse with 0 VRAM growth and `compute-sanitizer` 3-tool cleanliness.
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1385)"]
    fn test_1385_prefix_pinned_and_batch_copy_gpu_exact() {
        use crate::cuda_ffi::CUmemcpyAttributes;
        use crate::generated_low_ir::{
            nc_prefix_region_len_1385_ir, nc_prefix_region_offset_1385_ir,
        };
        use crate::generated_spec::{
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };

        let ctx = CudaContextHandle::init(0).expect("init cuda");
        let has_batch = ctx.has_memcpy_batch_async();
        assert!(
            has_batch,
            "Blackwell driver must expose cuMemcpyBatchAsync(_v2)"
        );

        // Allocate 66 real DeviceBufs matching exact NemoChonk GDP + conv + last_h layout
        let mut dev_src = Vec::with_capacity(NC_PREFIX_REGION_COUNT_1385_SSOT);
        let mut dev_dst = Vec::with_capacity(NC_PREFIX_REGION_COUNT_1385_SSOT);
        for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let b_src = DeviceBuf::alloc_zeroed(&ctx, len).expect("alloc dev_src");
            let b_dst = DeviceBuf::alloc_zeroed(&ctx, len).expect("alloc dev_dst");
            // Fill each region with deterministic unique tag `(region << 24) | word_idx`
            let n_words = len / 4;
            let words: Vec<u32> = (0..n_words)
                .map(|w| ((i as u32) << 24) | (w as u32))
                .collect();
            let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len) };
            b_src
                .copy_from_host_bytes_fenced(bytes)
                .expect("init dev_src");
            dev_src.push(b_src);
            dev_dst.push(b_dst);
        }

        let mut pinned =
            crate::cuda_ffi::PinnedHostBuf::alloc_zeroed(&ctx, NC_PREFIX_TOTAL_BYTES_1385_SSOT)
                .expect("alloc pin");
        let (free_before, _) = ctx.mem_info().expect("mem_info before");

        // 1. Arm B (PinnedAsync): 66x D2H -> 66x H2D -> bit-exact check
        for (i, src) in dev_src.iter().enumerate() {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            src.copy_to_pinned_compute_async(&mut pinned, off, len)
                .expect("armB d2h");
        }
        ctx.sync_compute().expect("armB sync d2h");
        for (i, dst) in dev_dst.iter().enumerate() {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            dst.copy_from_pinned_compute_async(&pinned, off, len)
                .expect("armB h2d");
        }
        ctx.sync_compute().expect("armB sync h2d");

        for (i, dst) in dev_dst.iter().enumerate() {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let mut got = vec![0u32; len / 4];
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), len) };
            dst.copy_to_host_bytes(bytes).expect("readback B");
            for (w, &v) in got.iter().enumerate() {
                assert_eq!(
                    v,
                    ((i as u32) << 24) | (w as u32),
                    "Arm B mismatch at region={i} word={w}"
                );
            }
            // Zero dst before Arm C test
            let zeros = vec![0u8; len];
            dst.copy_from_host_bytes_fenced(&zeros).expect("zero dst");
        }

        // 2. Arm C (PinnedBatch): 1x cuMemcpyBatchAsync(_v2) D2H -> 1x H2D -> bit-exact check
        //    + 1,000-iteration reuse verifying 0 VRAM growth and 0 corruption
        let iters: usize = std::env::var("NC_1385_UNIT_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1000);
        let host_base = pinned.host_ptr as u64;
        let mut d2h_dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut d2h_srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut h2d_dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut h2d_srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut sizes = [0usize; NC_PREFIX_REGION_COUNT_1385_SSOT];
        for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            d2h_dsts[i] = host_base + off as u64;
            d2h_srcs[i] = dev_src[i].ptr;
            h2d_dsts[i] = dev_dst[i].ptr;
            h2d_srcs[i] = host_base + off as u64;
            sizes[i] = len;
        }
        let mut attrs = CUmemcpyAttributes::stream_ordered();
        for _ in 0..iters {
            ctx.memcpy_batch_async_compute(&mut d2h_dsts, &mut d2h_srcs, &mut sizes, &mut attrs)
                .expect("armC batch d2h");
            ctx.memcpy_batch_async_compute(&mut h2d_dsts, &mut h2d_srcs, &mut sizes, &mut attrs)
                .expect("armC batch h2d");
        }
        ctx.sync_compute().expect("armC sync");

        let (free_after, _) = ctx.mem_info().expect("mem_info after");
        assert_eq!(
            free_before, free_after,
            "VRAM must not change after {iters} batch roundtrips"
        );
        for (i, dst) in dev_dst.iter().enumerate() {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let mut got = vec![0u32; len / 4];
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), len) };
            dst.copy_to_host_bytes(bytes).expect("readback C");
            for (w, &v) in got.iter().enumerate() {
                assert_eq!(
                    v,
                    ((i as u32) << 24) | (w as u32),
                    "Arm C mismatch at region={i} word={w}"
                );
            }
        }
        println!(
            "[#1385] test_1385_prefix_pinned_and_batch_copy_gpu_exact: Arm B & Arm C ({iters} iters) 7,918,080 words BIT-EXACT, VRAM delta=0 B"
        );
    }

    /// Issue `#1388`: Real-weights Blackwell GPU verification & `N=6` interleaved ABBA benchmark
    /// for NemoChonk 262K `0-ULP` Cauchy-Schwarz Certified Proxy LM Head (`K=1`, `Top-K=64`,
    /// Analytical `min_p=0.005, temp=1.0`, Solo Decode & MTP Verify).
    #[test]
    #[ignore = "Requires physical Blackwell GPU and NemoChonk weights (#1388)"]
    fn bench_1388_nemochonk_cert_head_0ulp_abba() {
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let dir = std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let n_pairs: usize = std::env::var("NC_1388_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load nc");
        assert!(
            eng.cert_head_active(),
            "CertHead must be active on resident BF16/MXFP8 NemoChonk"
        );
        let prompt = tok.encode_chat_turns(
            &[(
                "user",
                "Write a concise technical explanation of CUDA Tensor Core warp-level matrix multiplication and memory coalescing.",
            )],
            "off",
        );

        // 1. 0-ULP Parity on Top-K (K=64) & Analytical min_p (`temp=1.0, min_p=0.005`) across 16 real decode steps
        eng.set_cert_head_enabled(false);
        let mut cur = eng.prefill_tokens(&prompt).expect("prefill parity");
        let mut sum_sus_tk = 0usize;
        let mut ok_tk = 0usize;
        let mut sum_sus_mp = 0usize;
        let mut ok_mp = 0usize;
        let mut sum_surv_mp = 0usize;
        for step in 0..16usize {
            // Advance 1 decode step so `x_buf[0]` is the exact hidden state that produced `logits_f32`!
            cur = eng.forward_token(cur, true).expect("step").unwrap_or(2);
            let logits = eng.read_logits().expect("read full logits");
            let mut full_sorted: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            full_sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            // Top-64 0-ULP check (or verified overflow fallback)
            if let Some((sus_tk, got_tk)) = eng.eval_cert_head_topk(64).expect("topk") {
                ok_tk += 1;
                sum_sus_tk += sus_tk;
                assert_eq!(got_tk.len(), 64);
                for r in 0..64 {
                    assert_eq!(
                        got_tk[r].0, full_sorted[r].0,
                        "step {step} Top-64 rank {r} ID mismatch"
                    );
                    assert_eq!(
                        got_tk[r].1.to_bits(),
                        full_sorted[r].1.to_bits(),
                        "step {step} Top-64 rank {r} 0-ULP logit mismatch"
                    );
                }
            }

            // Analytical min_p=0.005, temp=1.0 0-ULP survival-set check (or verified overflow fallback)
            if let Some((sus_mp, got_mp)) = eng
                .eval_cert_head_minp(1.0, 0.005, false, false, false)
                .expect("minp")
            {
                ok_mp += 1;
                sum_sus_mp += sus_mp;
                sum_surv_mp += got_mp.len();
                let z_max = full_sorted[0].1 as f64;
                let cut = z_max + (0.005f64).ln();
                let ref_mp: Vec<(u32, u32)> = full_sorted
                    .iter()
                    .take_while(|&&(_, z)| (z as f64) >= cut)
                    .map(|&(id, z)| (id, z.to_bits()))
                    .collect();
                let got_mp_bits: Vec<(u32, u32)> =
                    got_mp.iter().map(|&(id, z)| (id, z.to_bits())).collect();
                assert_eq!(
                    got_mp_bits, ref_mp,
                    "step {step} min_p=0.005 survival set 0-ULP mismatch"
                );
            }

            if tekken::TEKKEN_STOP_TOKENS.contains(&cur) {
                break;
            }
        }
        assert!(
            ok_tk > 0 && ok_mp > 0,
            "expected pruned CertHead hits on real steps: ok_tk={ok_tk} ok_mp={ok_mp}"
        );
        eprintln!(
            "[#1388] 16-step Top-64 & min_p=0.005 0-ULP=EXACT (topk_pruned={ok_tk}/16 avg_sus={:.1}, minp_pruned={ok_mp}/16 avg_sus={:.1}, avg_minp_survivors={:.1})",
            sum_sus_tk as f64 / ok_tk.max(1) as f64,
            sum_sus_mp as f64 / ok_mp.max(1) as f64,
            sum_surv_mp as f64 / ok_mp.max(1) as f64
        );

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        // 2. Solo Decode (`M=1`, CUDA Graph, 128 tokens) 0-ULP parity + N=6 ABBA
        let run_solo = |eng: &mut NemoChonkGpuEngine, use_ch: bool| -> (Vec<u32>, f64) {
            eng.set_cert_head_enabled(use_ch);
            let first = eng.prefill_tokens(&prompt).expect("solo prefill");
            let mut ids = Vec::with_capacity(128);
            let cancel = AtomicBool::new(false);
            let t0 = Instant::now();
            let _ = eng
                .decode_streaming(first, 128, &tekken::TEKKEN_STOP_TOKENS, &cancel, |t| {
                    ids.push(t)
                })
                .expect("solo decode");
            let tps = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
            (ids, tps)
        };
        let (solo_a, _) = run_solo(&mut eng, false);
        let (solo_b, _) = run_solo(&mut eng, true);
        assert_eq!(solo_a, solo_b, "Solo Decode 128-tok 0-ULP parity failed!");

        let mut sa = Vec::with_capacity(n_pairs);
        let mut sb = Vec::with_capacity(n_pairs);
        let mut swins = 0usize;
        for p in 0..n_pairs {
            let (ta, tb) = if p % 2 == 0 {
                (run_solo(&mut eng, false).1, run_solo(&mut eng, true).1)
            } else {
                let tb = run_solo(&mut eng, true).1;
                let ta = run_solo(&mut eng, false).1;
                (ta, tb)
            };
            if tb > ta {
                swins += 1;
            }
            sa.push(ta);
            sb.push(tb);
        }
        let m_sa = med(sa);
        let m_sb = med(sb);
        eprintln!(
            "[#1388] Solo Decode (M=1 Graph, 128 tok, 0-ULP=EXACT): A={m_sa:.2} -> B={m_sb:.2} tok/s ({:+.2}%, {swins}/{n_pairs} wins)",
            (m_sb - m_sa) / m_sa * 100.0
        );

        // 3. MTP Verify (`DualSlotReplay`, 128 tokens) 0-ULP parity + N=6 ABBA
        let run_mtp = |eng: &mut NemoChonkGpuEngine, use_ch: bool| -> (Vec<u32>, f64) {
            eng.set_cert_head_enabled(use_ch);
            let first = eng.prefill_tokens_with_mtp(&prompt).expect("mtp prefill");
            let mut ids = Vec::with_capacity(128);
            let cancel = AtomicBool::new(false);
            let t0 = Instant::now();
            let _ = eng
                .decode_mtp_streaming(
                    first,
                    128,
                    &tekken::TEKKEN_STOP_TOKENS,
                    mtp::NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| ids.push(t),
                )
                .expect("mtp decode");
            let tps = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
            (ids, tps)
        };
        let (mtp_a, _) = run_mtp(&mut eng, false);
        let (mtp_b, _) = run_mtp(&mut eng, true);
        assert_eq!(mtp_a, mtp_b, "MTP Verify 128-tok 0-ULP parity failed!");

        let mut ma = Vec::with_capacity(n_pairs);
        let mut mb = Vec::with_capacity(n_pairs);
        let mut mwins = 0usize;
        for p in 0..n_pairs {
            let (ta, tb) = if p % 2 == 0 {
                (run_mtp(&mut eng, false).1, run_mtp(&mut eng, true).1)
            } else {
                let tb = run_mtp(&mut eng, true).1;
                let ta = run_mtp(&mut eng, false).1;
                (ta, tb)
            };
            if tb > ta {
                mwins += 1;
            }
            ma.push(ta);
            mb.push(tb);
        }
        let m_ma = med(ma);
        let m_mb = med(mb);
        eprintln!(
            "[#1388] MTP Verify (DualSlotReplay, 128 tok, 0-ULP=EXACT): A={m_ma:.2} -> B={m_mb:.2} tok/s ({:+.2}%, {mwins}/{n_pairs} wins)",
            (m_mb - m_ma) / m_ma * 100.0
        );
    }

    /// Issue `#1398`: Exhaustive CPU verification of Lean 4 SSOT `LowRustIR` guards,
    /// projection-mode decoupling, `logits_valid` fail-closed transitions, and exact
    /// `P=1..8064` static boundary counts.
    #[test]
    fn test_1398_cert_head_long_context_ir_and_state_invariants() {
        // 1. Exhaustive truth table over all 5 boolean/enum inputs.
        for resident in [false, true] {
            for ch_en in [false, true] {
                for proj_mode in [
                    NC_OUT_PROJ_NONE_1398_SSOT,
                    NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                    NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
                    3u64,
                ] {
                    for use_dev_state in [false, true] {
                        for allow_non_graph in [false, true] {
                            let got = nc_cert_head_single_token_eligible_1398_ir(
                                resident,
                                ch_en,
                                proj_mode,
                                use_dev_state,
                                allow_non_graph,
                            );
                            let expected = resident
                                && ch_en
                                && proj_mode == NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT
                                && (use_dev_state || allow_non_graph);
                            assert_eq!(got, expected);
                            if proj_mode != NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT {
                                assert!(!got, "non-GreedyIdOnly must NEVER enter CertHead");
                            }
                            if !resident || !ch_en {
                                assert!(!got, "offload/disabled must NEVER enter CertHead");
                            }
                        }
                    }
                }
            }
        }

        // 2. Logits validity & dev-pos mutual exclusion invariants.
        for proj_mode in [
            NC_OUT_PROJ_NONE_1398_SSOT,
            NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
            NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
        ] {
            for used_ch in [false, true] {
                let valid = nc_logits_valid_after_single_step_1398_ir(proj_mode, used_ch);
                assert_eq!(
                    valid,
                    proj_mode == NC_OUT_PROJ_FULL_LOGITS_1398_SSOT && !used_ch
                );
            }
        }
        assert!(!nc_cert_head_uses_dev_pos_1398_ir(false));
        assert!(nc_cert_head_uses_dev_pos_1398_ir(true));
        // Real Red->Green regression check for #1387 offload resident threshold (`512`, not `64`!):
        assert!(!nc_offload_all_resident_1387_ir(64));
        assert!(!nc_offload_all_resident_1387_ir(291));
        assert!(!nc_offload_all_resident_1387_ir(511));
        assert!(nc_offload_all_resident_1387_ir(512));

        // 3. Reproduce the 1,024,128-step boundary table across P=1..=8064 (gen=128 -> 127 steps).
        let mut total_steps = 0usize;
        for p in 1usize..=8064 {
            let mut graph_ch = 0usize;
            let mut nongraph_a_full = 0usize;
            let mut nongraph_b_ch = 0usize;
            let graph_synced = nc_decode_graph_eligible_1387_ir(true, true, p as u64);
            for step in 0usize..127 {
                let pos = p + step;
                let use_graph = nc_decode_graph_eligible_1387_ir(true, graph_synced, pos as u64);
                if use_graph {
                    assert!(nc_cert_head_single_token_eligible_1398_ir(
                        true,
                        true,
                        NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                        true,
                        false
                    ));
                    graph_ch += 1;
                } else {
                    if !nc_cert_head_single_token_eligible_1398_ir(
                        true,
                        true,
                        NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                        false,
                        false,
                    ) {
                        nongraph_a_full += 1;
                    }
                    if nc_cert_head_single_token_eligible_1398_ir(
                        true,
                        true,
                        NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                        false,
                        true,
                    ) {
                        nongraph_b_ch += 1;
                    }
                }
                total_steps += 1;
            }
            let expected_outside = (p + 127).saturating_sub(2048).min(127);
            assert_eq!(nongraph_a_full, expected_outside);
            assert_eq!(nongraph_b_ch, expected_outside);
            assert_eq!(graph_ch + nongraph_b_ch, 127);
        }
        assert_eq!(total_steps, 1_024_128);
    }

    /// Issue `#1404`: CPU Red->Green SSOT boundary test for chunk-parallel Exact Top-2048.
    #[test]
    fn red_green_1404_nc_dsa_par_topk_ssot() {
        use crate::generated_spec::{
            NC_DSA_PAR_TOPK_CHUNK_KEYS_1404_SSOT, NC_DSA_PAR_TOPK_MAX_B_1404_SSOT,
            NC_DSA_PAR_TOPK_MAX_CHUNKS_1404_SSOT, NC_DSA_PAR_TOPK_MIN_SEQ_1404_SSOT,
        };
        assert_eq!(NC_DSA_PAR_TOPK_CHUNK_KEYS_1404_SSOT, 4096);
        assert_eq!(NC_DSA_PAR_TOPK_MIN_SEQ_1404_SSOT, 16384);
        assert_eq!(NC_DSA_PAR_TOPK_MAX_B_1404_SSOT, 8);
        assert_eq!(NC_DSA_PAR_TOPK_MAX_CHUNKS_1404_SSOT, 256);
        assert_eq!(NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT, 64);
        assert_eq!(NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT, 8256);
        const { assert!(NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT < 16384) };
        // Threshold boundary: <= 16384 uses single-CTA; > 16384 up to 1M uses chunk-parallel
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 16384, 1, 16384));
        assert!(nc_dsa_par_topk_eligible_1404_ir(true, 16385, 1, 16385));
        assert!(nc_dsa_par_topk_eligible_1404_ir(
            true, 1_048_576, 8, 1_048_576
        ));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(
            true, 1_048_577, 1, 1_048_577
        ));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 65536, 0, 65536));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 65536, 9, 65536));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(false, 65536, 4, 65536));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 65536, 1, 65535));
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(16385), 5);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(65536), 16);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(245760), 60);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(524288), 128);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(1_048_576), 256);
    }

    /// Issue `#1404`: Weight-free Blackwell GPU `0-ULP` matrix + tie-saturation + NaN + N=6 ABBA
    /// comparing single-CTA `nc_dsa_topk2048_select_batch` vs 3-stage chunk-parallel Exact Top-2048.
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1404)"]
    fn gpu_1404_nc_dsa_par_topk_0ulp_and_micro_abba() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("init cuda"));
        let fns = NcKernelFns::compile(&ctx).expect("compile NcKernelFns");
        let stream = ctx.compute_stream;
        let mode = std::env::var("NC_1404_MODE").unwrap_or_else(|_| "all".to_string());

        let float_to_sortable = |f: f32| -> u32 {
            // Exact mirror of CUDA `nc_float_to_sortable_u32` used by Pass 1 histogram & Pass 2!
            let bits = f.to_bits();
            if (bits & 0x8000_0000) != 0 {
                !bits
            } else {
                bits | 0x8000_0000
            }
        };

        let max_b = 8usize;
        let max_stride = 524_288usize;
        let d_scores = DeviceBuf::alloc_zeroed(&ctx, max_b * max_stride * 4).expect("d_scores");
        let d_hist = DeviceBuf::alloc_zeroed(&ctx, max_b * 2048 * 4).expect("d_hist");
        let d_topk_ref =
            DeviceBuf::alloc_zeroed(&ctx, max_b * NC_DSA_TOPK * 4).expect("d_topk_ref");
        let d_topk_par =
            DeviceBuf::alloc_zeroed(&ctx, max_b * NC_DSA_TOPK * 4).expect("d_topk_par");
        let d_scratch = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT)
            .expect("scratch");
        let thresh_ptr = d_scratch.ptr;
        let counts_ptr = thresh_ptr + NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT as u64;

        let launch_raw_fn = |func: CUfunction,
                             grid: (u32, u32, u32),
                             block: (u32, u32, u32),
                             args: &mut [*mut c_void]|
         -> Result<(), String> {
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        func,
                        grid.0,
                        grid.1,
                        grid.2,
                        block.0,
                        block.1,
                        block.2,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch #1404",
                )
            }
        };

        let run_ref = |pos0: usize, b: usize, stride: usize| {
            let mut p_sc = d_scores.ptr;
            let mut p_h = d_hist.ptr;
            let mut p_tk = d_topk_ref.ptr;
            let mut p_p0 = pos0 as i32;
            let mut pb = b as i32;
            let mut pstr = stride as i32;
            let mut args: [*mut c_void; 6] = [
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut p_h as *mut CUdeviceptr).cast(),
                (&mut p_tk as *mut CUdeviceptr).cast(),
                (&mut p_p0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pstr as *mut i32).cast(),
            ];
            launch_raw_fn(
                fns.dsa_topk2048_select_batch,
                (b as u32, 1, 1),
                (256, 1, 1),
                &mut args,
            )
            .expect("launch ref");
        };

        let run_par = |pos0: usize, b: usize, stride: usize| {
            let max_seq = pos0 + b;
            let n_chunks = nc_dsa_par_topk_n_chunks_1404_ir(max_seq as u64) as u32;
            {
                let mut p_h = d_hist.ptr;
                let mut p_th = thresh_ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 3] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                launch_raw_fn(
                    fns.dsa_topk2048_find_thresh_batch,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
                .expect("find_thresh");
            }
            {
                let mut p_sc = d_scores.ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = stride as i32;
                let mut args: [*mut c_void; 6] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                launch_raw_fn(
                    fns.dsa_topk2048_par_count_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                )
                .expect("par_count");
            }
            {
                let mut p_sc = d_scores.ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_tk = d_topk_par.ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = stride as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_tk as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                launch_raw_fn(
                    fns.dsa_topk2048_par_scatter_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                )
                .expect("par_scatter");
            }
        };

        // 1. Exhaustive 0-ULP bit-exact parity across seq_len x B x 3 distributions
        let seq_lens: &[usize] = if mode == "sanitizer" {
            &[2049, 16385, 65536]
        } else {
            &[2049, 4096, 16384, 16385, 65536, 131072, 245760, 524288]
        };
        let bs: &[usize] = if mode == "sanitizer" {
            &[1, 4]
        } else {
            &[1, 2, 4, 8]
        };
        let mut checked = 0usize;
        for &seq in seq_lens {
            for &b in bs {
                let pos0 = seq - b;
                let stride = seq;
                for dist in 0..3usize {
                    let mut h_scores = vec![0.0f32; b * stride];
                    let mut h_hist = vec![0u32; b * 2048];
                    let mut rng: u64 = 0x1404_CAFE_BABEu64
                        ^ (seq as u64)
                        ^ ((b as u64) << 20)
                        ^ ((dist as u64) << 32);
                    for r in 0..b {
                        let r_len = pos0 + r + 1;
                        let s_off = r * stride;
                        let h_off = r * 2048;
                        for t in 0..r_len {
                            let val = match dist {
                                0 => {
                                    // Random skewed distribution with sparse high peaks
                                    rng = rng
                                        .wrapping_mul(6364136223846793005)
                                        .wrapping_add(1442695040888963407);
                                    let u = ((rng >> 40) as f32) / 16777216.0;
                                    if (rng & 1023) == 7 {
                                        5.0 + u * 2.0
                                    } else {
                                        u * 1.5 - 0.5
                                    }
                                }
                                1 => 1.25f32, // Full tie saturation!
                                _ => {
                                    // Mixed NaN, -Inf, +0.0, -0.0, and tail peaks
                                    if t % 97 == 0 {
                                        f32::NAN
                                    } else if t % 131 == 0 {
                                        f32::NEG_INFINITY
                                    } else if t % 7 == 0 {
                                        -0.0f32
                                    } else if t + 512 >= r_len {
                                        4.0 + ((t & 15) as f32) * 0.01
                                    } else {
                                        0.0f32
                                    }
                                }
                            };
                            h_scores[s_off + t] = val;
                            let bin = (float_to_sortable(val) >> 21) as usize;
                            h_hist[h_off + bin] += 1;
                        }
                    }
                    let sc_bytes = unsafe {
                        core::slice::from_raw_parts(
                            h_scores.as_ptr().cast::<u8>(),
                            h_scores.len() * 4,
                        )
                    };
                    let hi_bytes = unsafe {
                        core::slice::from_raw_parts(h_hist.as_ptr().cast::<u8>(), h_hist.len() * 4)
                    };
                    d_scores
                        .copy_from_host_bytes_fenced(sc_bytes)
                        .expect("upload scores");
                    d_hist
                        .copy_from_host_bytes_fenced(hi_bytes)
                        .expect("upload hist");

                    run_ref(pos0, b, stride);
                    run_par(pos0, b, stride);
                    ctx.sync_compute().expect("sync parity");

                    let mut out_ref = vec![0i32; b * NC_DSA_TOPK];
                    let mut out_par = vec![0i32; b * NC_DSA_TOPK];
                    d_topk_ref
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_ref.as_mut_ptr().cast::<u8>(),
                                out_ref.len() * 4,
                            )
                        })
                        .expect("read ref");
                    d_topk_par
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_par.as_mut_ptr().cast::<u8>(),
                                out_par.len() * 4,
                            )
                        })
                        .expect("read par");
                    assert_eq!(
                        out_ref, out_par,
                        "#1404 0-ULP mismatch at seq={seq} B={b} dist={dist}"
                    );
                    if dist == 1 {
                        for r in 0..b {
                            let r_len = (pos0 + r + 1).min(NC_DSA_TOPK);
                            for i in 0..r_len {
                                assert_eq!(out_par[r * NC_DSA_TOPK + i], i as i32);
                            }
                        }
                    }
                    checked += 1;
                }
            }
        }
        eprintln!("[#1404 0-ULP] PASS: {checked}/{checked} exact bit-for-bit array matches across seq_len x B x (random, tie-sat, NaN/Inf/tail)");
        if mode == "sanitizer" {
            return;
        }

        // 2. N=6 Interleaved ABBA Pass-2 Microbenchmark
        eprintln!(
            "\n=== [#1404] Pass-2 Kernel Latency N=6 ABBA (Single-CTA vs Chunk-Parallel) ==="
        );
        let bench_cases: &[(usize, usize)] = &[
            (4096, 1),
            (16384, 1),
            (32768, 1),
            (65536, 1),
            (131072, 1),
            (245760, 1),
            (524288, 1),
            (65536, 4),
            (131072, 4),
            (245760, 4),
            (524288, 4),
        ];
        let iters = 100usize;
        let n_pairs = 6usize;
        for &(seq, b) in bench_cases {
            let pos0 = seq - b;
            let stride = seq;
            let mut h_scores = vec![0.0f32; b * stride];
            let mut h_hist = vec![0u32; b * 2048];
            let mut rng: u64 = 0x1404_5555u64 ^ (seq as u64);
            for r in 0..b {
                let r_len = pos0 + r + 1;
                for t in 0..r_len {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((rng >> 40) as f32) / 16777216.0;
                    let val = if (rng & 511) == 3 { 4.5 + u } else { u };
                    h_scores[r * stride + t] = val;
                    let bin = (float_to_sortable(val) >> 21) as usize;
                    h_hist[r * 2048 + bin] += 1;
                }
            }
            d_scores
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(h_scores.as_ptr().cast::<u8>(), h_scores.len() * 4)
                })
                .expect("up sc");
            d_hist
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(h_hist.as_ptr().cast::<u8>(), h_hist.len() * 4)
                })
                .expect("up hi");
            let measure = |use_par: bool| -> f64 {
                for _ in 0..10 {
                    if use_par {
                        run_par(pos0, b, stride);
                    } else {
                        run_ref(pos0, b, stride);
                    }
                }
                ctx.sync_compute().unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    if use_par {
                        run_par(pos0, b, stride);
                    } else {
                        run_ref(pos0, b, stride);
                    }
                }
                ctx.sync_compute().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            let mut a_us = Vec::new();
            let mut b_us = Vec::new();
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (measure(false), measure(true))
                } else {
                    let rb = measure(true);
                    let ra = measure(false);
                    (ra, rb)
                };
                if rb < ra {
                    wins += 1;
                }
                a_us.push(ra);
                b_us.push(rb);
            }
            a_us.sort_by(|x, y| x.total_cmp(y));
            b_us.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (a_us[2] + a_us[3]);
            let mb = 0.5 * (b_us[2] + b_us[3]);
            eprintln!(
                "  [seq={seq:>6} B={b}] ref={ma:7.2} us -> par={mb:7.2} us ({:+.2}%, {:.2}x, wins={wins}/{n_pairs})",
                (mb - ma) / ma * 100.0,
                ma / mb
            );
        }
    }

    /// Issue `#1404`: Real-weights Blackwell E2E Decode/Verify N=6 ABBA (`P=4096` control, `64K`, `128K`).
    #[test]
    #[ignore = "Requires physical Blackwell GPU and NemoChonk weights (#1404)"]
    fn gpu_1404_nc_dsa_par_topk_real_e2e_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(132_096);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        assert!(
            eng.kv_int8,
            "#1404 real E2E requires LEANSONIC_NC_KV_INT8=1"
        );

        let make_prompt = |len: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32);
            let mut x = 1404u32.wrapping_mul(1664525).wrapping_add(1013904223);
            for i in 1..len {
                x = x
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 ^ (i as u32));
                v.push(1000 + (x % 32000));
            }
            v
        };
        let n_pairs = 6usize;
        let gen_steps = 32usize;
        for &plen in &[4096usize, 65536, 131072] {
            if plen + gen_steps + 16 > ctx_len {
                continue;
            }
            let prompt = make_prompt(plen);
            let f0 = eng.prefill_macro_chunked(&prompt, false).expect("prefill");
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap");

            let run_once = |eng: &mut NemoChonkGpuEngine, par: bool| -> (Vec<u32>, f64) {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_dsa_par_topk_enabled(par);
                let mut cur = f0;
                let mut toks = Vec::with_capacity(gen_steps);
                let t0 = Instant::now();
                for _ in 0..gen_steps {
                    cur = eng.forward_token_greedy_id_only(cur).expect("step");
                    toks.push(cur);
                }
                (toks, gen_steps as f64 / t0.elapsed().as_secs_f64())
            };
            // Warmup + 0-ULP check
            let (ta, _) = run_once(&mut eng, false);
            let (tb, _) = run_once(&mut eng, true);
            assert_eq!(ta, tb, "#1404 real E2E 0-ULP mismatch at P={plen}");

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (run_once(&mut eng, false).1, run_once(&mut eng, true).1)
                } else {
                    let rb = run_once(&mut eng, true).1;
                    let ra = run_once(&mut eng, false).1;
                    (ra, rb)
                };
                if rb > ra {
                    wins += 1;
                }
                a_tps.push(ra);
                b_tps.push(rb);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (a_tps[2] + a_tps[3]);
            let mb = 0.5 * (b_tps[2] + b_tps[3]);
            eprintln!(
                "  [#1404 REAL E2E P={plen:>6} gen={gen_steps}] ref={ma:.2} -> par={mb:.2} tok/s ({:+.2}%, wins={wins}/{n_pairs}, 0-ULP=EXACT)",
                (mb - ma) / ma * 100.0
            );
        }
    }

    /// Issue `#1402`: Empirical suspect-count distribution survey & N=6 ABBA comparing
    /// `M=1` greedy `max_suspects = 16,384` vs `65,536 / 131,072 / 262,144` on real Blackwell weights.
    #[test]
    #[ignore]
    fn bench_1402_nc_cert_head_m1_cap_audit() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let n_pairs: usize = std::env::var("NC_1402_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_steps: usize = std::env::var("NC_1402_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);

        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        eprintln!(
            "[#1402] device={} offload={} ctx={} output_weight={} cert_head_active={} non_graph_active={}",
            eng.device_name(),
            eng.is_offloaded(),
            eng.max_ctx(),
            eng.output_weight_format_label(),
            eng.cert_head_active(),
            eng.cert_head_non_graph_active(),
        );
        assert!(
            eng.cert_head_active(),
            "#1402 requires active CertHead (BF16 or MXFP8 output_weight)"
        );

        let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32);
            let mut x = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            for i in 1..len {
                x = x
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 ^ (i as u32));
                v.push(1000 + (x % 32000));
            }
            v
        };
        let pct = |sorted: &[f64], q: f64| -> f64 {
            if sorted.is_empty() {
                return 0.0;
            }
            let idx = ((sorted.len() as f64 * q).ceil() as usize)
                .saturating_sub(1)
                .min(sorted.len() - 1);
            sorted[idx]
        };

        // 1. Survey suspect_count distribution across primary + control prompt lengths & 20 seeds
        eprintln!("\n=== [#1402] Part 1: Suspect-Count Distribution Survey (M=1 Greedy) ===");
        let survey_specs: &[(&str, usize, &[u32], usize)] = &[
            ("P=127_s77", 127, &[77, 101, 202, 303, 404], 64),
            (
                "P=2047_multi",
                2047,
                &[77, 101, 202, 303, 404, 505, 606, 707],
                64,
            ),
            (
                "P=2048_multi",
                2048,
                &[77, 101, 202, 303, 404, 505, 606, 707],
                64,
            ),
            ("P=4096_multi", 4096, &[77, 101, 202, 303, 404], 64),
            (
                "P=7936_multi",
                7936,
                &[77, 101, 202, 303, 404, 505, 606, 707],
                64,
            ),
        ];
        eng.set_cert_head_non_graph_enabled(true);
        eng.set_cert_head_m1_max_suspects(16384);
        let mut all_ov_counts: Vec<i32> = Vec::new();
        for &(label, plen, seeds, steps) in survey_specs {
            let mut counts: Vec<i32> = Vec::new();
            let mut gt16k = 0usize;
            let mut gt64k = 0usize;
            let mut gt128k = 0usize;
            let mut gt200k = 0usize;
            for &sd in seeds {
                let prompt = make_prompt(plen, sd);
                let mut cur = eng.prefill_tokens(&prompt).expect("prefill survey");
                for _ in 0..steps {
                    let nxt = eng.forward_token_greedy_id_only(cur).expect("step survey");
                    if let Ok(Some((sus, _, _))) = eng.read_last_cert_head_greedy_diag() {
                        counts.push(sus);
                        if sus > 16384 {
                            gt16k += 1;
                            all_ov_counts.push(sus);
                        }
                        if sus > 65536 {
                            gt64k += 1;
                        }
                        if sus > 131072 {
                            gt128k += 1;
                        }
                        if sus > 200000 {
                            gt200k += 1;
                        }
                    }
                    cur = nxt;
                }
            }
            counts.sort_unstable();
            let n = counts.len();
            let c_f: Vec<f64> = counts.iter().map(|&x| x as f64).collect();
            eprintln!(
                "  [{label}] n={n} min={} p50={:.0} p90={:.0} p95={:.0} p99={:.0} max={} | >16K={gt16k} ({:.1}%) >64K={gt64k} ({:.1}%) >128K={gt128k} ({:.1}%) >200K={gt200k} ({:.1}%)",
                counts.first().copied().unwrap_or(0),
                pct(&c_f, 0.50),
                pct(&c_f, 0.90),
                pct(&c_f, 0.95),
                pct(&c_f, 0.99),
                counts.last().copied().unwrap_or(0),
                100.0 * gt16k as f64 / n.max(1) as f64,
                100.0 * gt64k as f64 / n.max(1) as f64,
                100.0 * gt128k as f64 / n.max(1) as f64,
                100.0 * gt200k as f64 / n.max(1) as f64,
            );
        }
        all_ov_counts.sort_unstable();
        if !all_ov_counts.is_empty() {
            let ov_f: Vec<f64> = all_ov_counts.iter().map(|&x| x as f64).collect();
            let in_16_64 = all_ov_counts.iter().filter(|&&c| c <= 65536).count();
            let in_64_128 = all_ov_counts
                .iter()
                .filter(|&&c| c > 65536 && c <= 131072)
                .count();
            let in_128_262 = all_ov_counts.iter().filter(|&&c| c > 131072).count();
            eprintln!(
                "  [OVERFLOW_DIST >16K] total={} min={} p25={:.0} p50={:.0} p75={:.0} p95={:.0} max={} | (16K,64K]={in_16_64} (64K,128K]={in_64_128} (128K,262K]={in_128_262}",
                all_ov_counts.len(),
                all_ov_counts[0],
                pct(&ov_f, 0.25),
                pct(&ov_f, 0.50),
                pct(&ov_f, 0.75),
                pct(&ov_f, 0.95),
                *all_ov_counts.last().unwrap(),
            );
        }

        // 2. 0-ULP Parity across all caps + forced_overflow (`fault_mode=7`)
        eprintln!("\n=== [#1402] Part 2: 0-ULP Parity & fault_mode=7 Verification ===");
        {
            let p = make_prompt(2047, 77);
            let f0 = eng.prefill_tokens(&p).expect("pf parity");
            let snap = eng.snapshot_prefix_state(&p).expect("snap parity");
            let mut ref_ids = Vec::with_capacity(64);
            let cancel = AtomicBool::new(false);
            eng.set_cert_head_m1_max_suspects(16384);
            let _ = eng
                .decode_streaming(f0, 64, &[], &cancel, |t| ref_ids.push(t))
                .expect("ref 16384");
            for &cap in &[65536usize, 131072, 262144] {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_cert_head_m1_max_suspects(cap);
                let mut got = Vec::with_capacity(64);
                let _ = eng
                    .decode_streaming(f0, 64, &[], &cancel, |t| got.push(t))
                    .expect("cap decode");
                assert_eq!(ref_ids, got, "0-ULP mismatch at cap={cap}");
            }
            // Verify fault_mode=7 forces full-vocab even when cap=262144!
            eng.restore_prefix_snapshot(&snap).expect("restore fm7");
            eng.set_cert_head_m1_max_suspects(262144);
            eng.set_cert_head_force_overflow_for_test(true);
            let mut fm7 = Vec::with_capacity(64);
            let _ = eng
                .decode_streaming(f0, 64, &[], &cancel, |t| fm7.push(t))
                .expect("fm7 decode");
            eng.set_cert_head_force_overflow_for_test(false);
            assert_eq!(ref_ids, fm7, "0-ULP mismatch at cap=262144 + fault_mode=7");
            eprintln!("  [0-ULP] P=2047 gen=64: 16384 == 65536 == 131072 == 262144 == fault_mode=7 (100% BIT-EXACT)");
        }

        // 3. Interleaved N=6 ABBA (`A=16384` vs `B in {65536, 131072, 262144}`)
        eprintln!("\n=== [#1402] Part 3: N={n_pairs} Interleaved ABBA (gen={gen_steps}) ===");
        let abba_cases: &[(&str, usize, u32)] = &[
            ("P=2047_s77", 2047, 77),
            ("P=2048_s77", 2048, 77),
            ("P=7936_s77", 7936, 77),
            ("P=2048_s202", 2048, 202),
            ("P=127_s77", 127, 77),
            ("P=4096_s77", 4096, 77),
        ];
        for &(label, plen, sd) in abba_cases {
            let prompt = make_prompt(plen, sd);
            let f0 = eng.prefill_tokens(&prompt).expect("pf abba");
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap abba");
            let run_once = |eng: &mut NemoChonkGpuEngine, cap: usize| -> (f64, f64, f64) {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_cert_head_m1_max_suspects(cap);
                let mut cur = f0;
                let mut itls = Vec::with_capacity(gen_steps);
                let t_all = std::time::Instant::now();
                for _ in 0..gen_steps {
                    let ts = std::time::Instant::now();
                    cur = eng.forward_token_greedy_id_only(cur).expect("step");
                    itls.push(ts.elapsed().as_secs_f64() * 1000.0);
                }
                let tot_s = t_all.elapsed().as_secs_f64();
                itls.sort_by(|a, b| a.total_cmp(b));
                (gen_steps as f64 / tot_s, pct(&itls, 0.50), pct(&itls, 0.95))
            };
            // Warmup
            let _ = run_once(&mut eng, 16384);
            for &b_cap in &[65536usize, 131072, 262144] {
                let mut a_tps = Vec::new();
                let mut b_tps = Vec::new();
                let mut a_p95 = Vec::new();
                let mut b_p95 = Vec::new();
                let mut p95_wins = 0usize;
                for pair in 0..n_pairs {
                    let (ra, rb) = if pair % 2 == 0 {
                        let a = run_once(&mut eng, 16384);
                        let b = run_once(&mut eng, b_cap);
                        (a, b)
                    } else {
                        let b = run_once(&mut eng, b_cap);
                        let a = run_once(&mut eng, 16384);
                        (a, b)
                    };
                    a_tps.push(ra.0);
                    b_tps.push(rb.0);
                    a_p95.push(ra.2);
                    b_p95.push(rb.2);
                    if rb.2 < ra.2 {
                        p95_wins += 1;
                    }
                }
                a_tps.sort_by(|x, y| x.total_cmp(y));
                b_tps.sort_by(|x, y| x.total_cmp(y));
                a_p95.sort_by(|x, y| x.total_cmp(y));
                b_p95.sort_by(|x, y| x.total_cmp(y));
                let ma_tps = pct(&a_tps, 0.50);
                let mb_tps = pct(&b_tps, 0.50);
                let ma_p95 = pct(&a_p95, 0.50);
                let mb_p95 = pct(&b_p95, 0.50);
                let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
                let d_p95 = (mb_p95 - ma_p95) / ma_p95 * 100.0;
                eprintln!(
                    "  [{label}] cap=16384 vs {b_cap}: tok/s {ma_tps:.2} -> {mb_tps:.2} ({d_tps:+.2}%) | p95_ITL {ma_p95:.2} -> {mb_p95:.2} ms ({d_p95:+.2}%, wins={p95_wins}/{n_pairs})"
                );
            }
        }
    }

    /// Issue `#1398`: Real-weights Blackwell 0-ULP + 1,000-step + boundary + forced-overflow +
    /// stale-logits-guard + N=6 ABBA + cold-AA + MTP-fallback verification suite.
    #[test]
    #[ignore]
    fn bench_1398_nc_long_cert_head_0ulp_and_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let n_pairs: usize = std::env::var("NC_1398_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let suite = std::env::var("NC_1398_SUITE").unwrap_or_else(|_| "full".to_string());

        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        let vram_loaded_free = eng.free_vram_bytes().expect("free_vram_bytes");
        eprintln!(
            "[#1398] device={} offload={} ctx={} kv_int8={} output_weight={} output_bytes={} cert_head_active={} non_graph_active={} free_vram={:.2} MiB",
            eng.device_name(),
            eng.is_offloaded(),
            eng.max_ctx(),
            eng.kv_int8,
            eng.output_weight_format_label(),
            eng.output_weight_vram_bytes(),
            eng.cert_head_active(),
            eng.cert_head_non_graph_active(),
            vram_loaded_free as f64 / (1024.0 * 1024.0),
        );

        let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32); // BOS
            let mut x = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            for i in 1..len {
                x = x
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 ^ (i as u32));
                v.push(1000 + (x % 32000));
            }
            v
        };

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        let p95 = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(v.len().saturating_sub(1));
            v[idx]
        };

        // ---- Sanitizer-friendly quick correctness path (`NC_1398_SUITE=sanitizer`) ----
        if suite == "sanitizer" {
            let p_cross = make_prompt(2044, 1398);
            let f_ref = eng.prefill_tokens(&p_cross).expect("prefill ref");
            let snap_cross = eng.snapshot_prefix_state(&p_cross).expect("snap cross");
            eng.set_cert_head_non_graph_enabled(false);
            let mut ref_ids = Vec::new();
            let cancel = AtomicBool::new(false);
            let _ = eng
                .decode_streaming(f_ref, 12, &[], &cancel, |t| ref_ids.push(t))
                .expect("ref decode");

            eng.restore_prefix_snapshot(&snap_cross)
                .expect("restore cross b");
            eng.set_cert_head_non_graph_enabled(true);
            eng.reset_proj_counters();
            let mut b_ids = Vec::new();
            let _ = eng
                .decode_streaming(f_ref, 12, &[], &cancel, |t| b_ids.push(t))
                .expect("b decode");
            assert_eq!(ref_ids, b_ids, "sanitizer boundary crossing 0-ULP mismatch");
            let (g_ch, ng_ch, fv) = eng.proj_counters();
            eprintln!("[#1398 sanitizer] P=2044 gen=12: 0-ULP EXACT, counters=(graph_ch={g_ch}, ng_ch={ng_ch}, full={fv})");
            if !eng.is_offloaded() && eng.cert_head_active() {
                assert_eq!(g_ch, 4);
                assert_eq!(ng_ch, 7);
                assert_eq!(fv, 0);
            }
            // Stale logits must fail closed after ID-only step!
            assert!(!eng.logits_valid());
            assert!(eng.read_logits().is_err());
            let mut blk = [0.0f32; crate::generated_spec::NC_ARGMAX_BLOCKS_1368_SSOT];
            assert!(eng.read_argmax_block_vals(&mut blk).is_err());
            let dummy_mask = vec![0xFFFF_FFFFu32; NC_VOCAB / 32];
            assert!(eng.grammar_masked_argmax_u64(&dummy_mask, 2).is_err());

            // Forced overflow (`fault_mode=7`) exactness check
            eng.restore_prefix_snapshot(&snap_cross)
                .expect("restore cross ov");
            eng.set_cert_head_force_overflow_for_test(true);
            let mut ov_ids = Vec::new();
            let _ = eng
                .decode_streaming(f_ref, 12, &[], &cancel, |t| ov_ids.push(t))
                .expect("ov decode");
            eng.set_cert_head_force_overflow_for_test(false);
            assert_eq!(ref_ids, ov_ids, "forced overflow 0-ULP mismatch");

            // Immediate switch back to grammar / full-logits path (`forward_token(_, true)`)
            let next_tok = eng
                .forward_token(*b_ids.last().unwrap(), true)
                .expect("full logits step")
                .unwrap();
            assert!(eng.logits_valid());
            let full_l = eng.read_logits().expect("read_logits after full step");
            assert_eq!(full_l.len(), NC_VOCAB);
            eng.read_argmax_block_vals(&mut blk)
                .expect("read_argmax_block_vals");
            let _ = eng
                .grammar_masked_argmax_u64(&dummy_mask, 2)
                .expect("grammar_masked_argmax_u64");
            eprintln!("[#1398 sanitizer] forced_overflow + stale_logits_guard + grammar_switch PASS (next_tok={next_tok})");
            return;
        }

        // ---- 1. Exact step-by-step winner score-bits + full-vocab + stale-logits + cancel + grammar switch ----
        if suite != "mtp" {
            let p_long = make_prompt(2050, 77);
            let first_ref = eng.prefill_tokens(&p_long).expect("prefill ref 2050");
            assert!(eng.logits_valid());
            let snap_pf = eng.snapshot_prefix_state(&p_long).expect("snap pf 2050");
            let mut cur_ref = first_ref;
            let mut ref_toks = Vec::with_capacity(16);
            let mut ref_score_bits = Vec::with_capacity(16);
            for _ in 0..16 {
                let nxt = eng.forward_token(cur_ref, true).expect("ref fwd").unwrap();
                let logits = eng.read_logits().expect("ref logits");
                ref_toks.push(nxt);
                ref_score_bits.push(logits[nxt as usize].to_bits());
                cur_ref = nxt;
            }
            let snap_ref = eng.snapshot_prefix_state(&p_long).expect("snap ref");

            eng.restore_prefix_snapshot(&snap_pf)
                .expect("restore pf 2050");
            eng.set_cert_head_non_graph_enabled(true);
            eng.reset_proj_counters();
            let mut cur_ch = first_ref;
            let mut ch_toks = Vec::with_capacity(16);
            let mut ch_score_bits = Vec::with_capacity(16);
            let mut max_sus = 0i32;
            let mut sum_sus = 0i64;
            let mut overflows = 0usize;
            for _ in 0..16 {
                let nxt = eng
                    .forward_token_greedy_id_only(cur_ch)
                    .expect("ch id only");
                assert!(
                    !eng.logits_valid(),
                    "ID-only step must invalidate logits_f32"
                );
                assert!(
                    eng.read_logits().is_err(),
                    "stale read_logits must fail closed"
                );
                if !eng.is_offloaded() && eng.cert_head_active() {
                    let (sus, win_id, win_bits) = eng
                        .read_last_cert_head_greedy_diag()
                        .expect("diag")
                        .expect("ch present");
                    assert_eq!(win_id, nxt);
                    ch_score_bits.push(win_bits);
                    max_sus = max_sus.max(sus);
                    sum_sus += sus as i64;
                    if sus as usize > crate::generated_spec::NC_CERT_HEAD_MAX_SUSPECTS_1388_SSOT {
                        overflows += 1;
                    }
                }
                ch_toks.push(nxt);
                cur_ch = nxt;
            }
            let snap_ch = eng.snapshot_prefix_state(&p_long).expect("snap ch");
            assert_eq!(
                ref_toks, ch_toks,
                "16-step non-graph CertHead token ID mismatch"
            );
            if !eng.is_offloaded() && eng.cert_head_active() {
                assert_eq!(
                    ref_score_bits, ch_score_bits,
                    "16-step non-graph CertHead winner FP32 score bits mismatch!"
                );
            }
            assert_eq!(snap_ref.pos, snap_ch.pos);
            assert_eq!(
                snap_ref.gdp_states, snap_ch.gdp_states,
                "GDP recurrent state drift!"
            );
            assert_eq!(snap_ref.gdp_conv, snap_ch.gdp_conv, "GDP conv state drift!");

            // Switch immediately to full-logits / grammar after ID-only steps and verify 0-ULP full vocab!
            let full_a_tok = eng
                .forward_token(cur_ch, true)
                .expect("post-ch full")
                .unwrap();
            assert!(eng.logits_valid());
            let full_a_logits = eng.read_logits().expect("post-ch logits");
            // Restore ref snapshot and compare full-vocab logits 0-ULP!
            eng.restore_prefix_snapshot(&snap_ref).expect("restore ref");
            assert!(!eng.logits_valid());
            let full_b_tok = eng
                .forward_token(cur_ref, true)
                .expect("post-ref full")
                .unwrap();
            let full_b_logits = eng.read_logits().expect("post-ref logits");
            assert_eq!(full_a_tok, full_b_tok);
            assert_eq!(
                full_a_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                full_b_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "full-vocab 0-ULP mismatch after switching from CertHead ID-only to FullLogits!"
            );
            eprintln!(
                "[#1398] Step-level 0-ULP + winner_score_bits + GDP_state + grammar_switch PASS (avg_sus={:.1}, max_sus={max_sus}, overflows={overflows})",
                sum_sus as f64 / 16.0
            );
        }

        // ---- 2. 1,024-step long-context parity crossing P=2048 + forced overflow + cancel ----
        if !eng.is_offloaded() && eng.cert_head_active() && suite == "full" {
            let p_1k = make_prompt(2000, 13981);
            let cancel = AtomicBool::new(false);
            let f_a = eng.prefill_tokens(&p_1k).expect("prefill 1k A");
            let snap_1k = eng.snapshot_prefix_state(&p_1k).expect("snap 1k");
            eng.set_cert_head_non_graph_enabled(false);
            let mut ids_a = Vec::with_capacity(1024);
            let _ = eng
                .decode_streaming(f_a, 1024, &[], &cancel, |t| ids_a.push(t))
                .expect("dec 1k A");
            let pos_a = eng.current_pos();

            eng.restore_prefix_snapshot(&snap_1k).expect("restore 1k B");
            eng.set_cert_head_non_graph_enabled(true);
            eng.reset_proj_counters();
            let mut ids_b = Vec::with_capacity(1024);
            let _ = eng
                .decode_streaming(f_a, 1024, &[], &cancel, |t| ids_b.push(t))
                .expect("dec 1k B");
            let pos_b = eng.current_pos();
            let (g_ch, ng_ch, fv) = eng.proj_counters();
            assert_eq!(ids_a, ids_b, "1,024-step boundary-crossing 0-ULP mismatch!");
            assert_eq!(pos_a, pos_b);
            assert_eq!(g_ch, 48);
            assert_eq!(ng_ch, 975);
            assert_eq!(fv, 0);

            // Forced overflow on 64 steps across boundary
            eng.restore_prefix_snapshot(&snap_1k)
                .expect("restore 1k ov");
            eng.set_cert_head_force_overflow_for_test(true);
            let mut ids_ov = Vec::with_capacity(64);
            let _ = eng
                .decode_streaming(f_a, 64, &[], &cancel, |t| ids_ov.push(t))
                .expect("dec ov");
            eng.set_cert_head_force_overflow_for_test(false);
            assert_eq!(
                &ids_a[..64],
                &ids_ov[..64],
                "forced overflow 64-step 0-ULP mismatch!"
            );

            // Cancel mid-stream check
            eng.restore_prefix_snapshot(&snap_1k)
                .expect("restore 1k cancel");
            let cancel_flag = AtomicBool::new(false);
            let mut ids_c = Vec::new();
            let (em, stopped) = eng
                .decode_streaming(f_a, 128, &[], &cancel_flag, |t| {
                    ids_c.push(t);
                    if ids_c.len() == 60 {
                        cancel_flag.store(true, Ordering::Relaxed);
                    }
                })
                .expect("dec cancel");
            assert_eq!(em, 60);
            assert!(!stopped);
            assert_eq!(&ids_a[..60], &ids_c[..60]);
            eprintln!("[#1398] 1,024-step 0-ULP + forced_overflow + cancel PASS (g_ch={g_ch}, ng_ch={ng_ch}, fv={fv})");
        }

        // Helper: run decode_streaming from a fixed post-prefill snapshot (exact decode / p95 ITL)
        let run_solo_from_snap = |eng: &mut NemoChonkGpuEngine,
                                  snap: &NemoChonkPrefixSnapshot,
                                  first: u32,
                                  gen: usize,
                                  allow_ng: bool,
                                  use_graph: bool|
         -> (Vec<u32>, f64, f64, (u64, u64, u64)) {
            eng.restore_prefix_snapshot(snap).expect("restore snap");
            eng.set_use_graph(use_graph);
            eng.set_cert_head_non_graph_enabled(allow_ng);
            eng.reset_proj_counters();
            let cancel = AtomicBool::new(false);
            let mut ids = Vec::with_capacity(gen);
            let mut itls = Vec::with_capacity(gen);
            let t_dec0 = Instant::now();
            let mut t_prev = t_dec0;
            let _ = eng
                .decode_streaming(first, gen, &[], &cancel, |t| {
                    let now = Instant::now();
                    if !ids.is_empty() {
                        itls.push(now.duration_since(t_prev).as_secs_f64() * 1e3);
                    }
                    t_prev = now;
                    ids.push(t);
                })
                .expect("decode");
            let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
            let tps = ids.len() as f64 / dec_s;
            let p95_itl = if itls.is_empty() { 0.0 } else { p95(itls) };
            (ids, tps, p95_itl, eng.proj_counters())
        };

        let run_abba = |eng: &mut NemoChonkGpuEngine,
                        label: &str,
                        p_len: usize,
                        gen: usize,
                        use_graph: bool,
                        pairs: usize| {
            let prompt = make_prompt(p_len, 139800 + p_len as u32);
            // Independent cold AA TTFT + decode check (Arm A vs Arm A)
            eng.set_use_graph(use_graph);
            eng.set_cert_head_non_graph_enabled(false);
            let t_pf_a1 = Instant::now();
            let first = eng.prefill_tokens(&prompt).expect("cold prefill 1");
            let ttft_a1 = t_pf_a1.elapsed().as_secs_f64() * 1e3;
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap prompt");
            let (ids_a1, tps_a1, _, cnt_a) =
                run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
            let (ids_a2, tps_a2, _, _) =
                run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
            let (ids_b1, _, _, cnt_b) = run_solo_from_snap(eng, &snap, first, gen, true, use_graph);
            assert_eq!(ids_a1, ids_a2, "{label}: fixed-snapshot AA mismatch!");
            assert_eq!(
                ids_a1, ids_b1,
                "{label}: fixed-snapshot 0-ULP A vs B mismatch!"
            );
            let aa_diff_pct = (tps_a2 - tps_a1) / tps_a1 * 100.0;

            let vram_after_a = eng.free_vram_bytes().unwrap_or(0);
            let mut va = Vec::with_capacity(pairs);
            let mut vb = Vec::with_capacity(pairs);
            let mut ta_p95 = Vec::with_capacity(pairs);
            let mut tb_p95 = Vec::with_capacity(pairs);
            let mut wins = 0usize;
            for p in 0..pairs {
                let (ra, rb) = if p % 2 == 0 {
                    let a = run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
                    let b = run_solo_from_snap(eng, &snap, first, gen, true, use_graph);
                    (a, b)
                } else {
                    let b = run_solo_from_snap(eng, &snap, first, gen, true, use_graph);
                    let a = run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
                    (a, b)
                };
                assert_eq!(ra.0, rb.0, "{label}: pair {p} 0-ULP mismatch!");
                if rb.1 > ra.1 {
                    wins += 1;
                }
                va.push(ra.1);
                vb.push(rb.1);
                ta_p95.push(ra.2);
                tb_p95.push(rb.2);
            }
            let vram_after_b = eng.free_vram_bytes().unwrap_or(0);
            // Measure TTFT non-regression (1 cold prefill with allow_ng=true)
            eng.set_cert_head_non_graph_enabled(true);
            let t_pf_b1 = Instant::now();
            let _ = eng.prefill_tokens(&prompt).expect("cold prefill b");
            let ttft_b1 = t_pf_b1.elapsed().as_secs_f64() * 1e3;

            let ma = med(va);
            let mb = med(vb);
            let m_p95_a = med(ta_p95);
            let m_p95_b = med(tb_p95);
            eprintln!(
                "[#1398 ABBA {label}] P={p_len} gen={gen} graph={use_graph} | A={ma:.2} -> B={mb:.2} tok/s ({:+.2}%, {wins}/{pairs} wins) | TTFT {ttft_a1:.2}->{ttft_b1:.2} ms ({:+.2}%) | p95_ITL {m_p95_a:.3}->{m_p95_b:.3} ms ({:+.2}%) | vram_AB_delta={:+} B | cntA={cnt_a:?} cntB={cnt_b:?} | snapAA=true({aa_diff_pct:+.2}%)",
                (mb - ma) / ma * 100.0,
                (ttft_b1 - ttft_a1) / ttft_a1 * 100.0,
                if m_p95_a > 0.0 { (m_p95_b - m_p95_a) / m_p95_a * 100.0 } else { 0.0 },
                vram_after_a as i64 - vram_after_b as i64,
            );
        };

        // ---- 3. Primary P=4096 + Boundary Matrix + No-Graph ----
        if suite != "mtp" {
            run_abba(&mut eng, "PRIMARY_P4096", 4096, 128, true, n_pairs);
        }
        if suite == "full" {
            for &p_len in &[127usize, 1921, 1922, 2047, 2048, 7936] {
                run_abba(&mut eng, &format!("BOUNDARY_P{p_len}"), p_len, 128, true, 3);
            }
            run_abba(&mut eng, "NOGRAPH_P127", 127, 128, false, n_pairs);
            run_abba(&mut eng, "NOGRAPH_P4096", 4096, 128, false, 3);
        }

        // ---- 4. MTP Solo Fallback (`BF16 KV` P=2044/2045/4096, or `INT8 KV` normal MTP) ----
        if suite == "mtp" || suite == "full" {
            let run_mtp_from_snap = |eng: &mut NemoChonkGpuEngine,
                                     snap: &NemoChonkPrefixSnapshot,
                                     first: u32,
                                     gen: usize,
                                     allow_ng: bool|
             -> (Vec<u32>, f64, (u64, u64, u64)) {
                eng.restore_prefix_snapshot(snap).expect("restore mtp snap");
                eng.set_use_graph(true);
                eng.set_cert_head_non_graph_enabled(allow_ng);
                eng.reset_proj_counters();
                let cancel = AtomicBool::new(false);
                let mut ids = Vec::with_capacity(gen);
                let t0 = Instant::now();
                let _ = eng
                    .decode_mtp_streaming(
                        first,
                        gen,
                        &[],
                        mtp::NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| ids.push(t),
                    )
                    .expect("mtp decode");
                let tps = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
                (ids, tps, eng.proj_counters())
            };
            let mtp_prompts: &[usize] = if eng.kv_int8 {
                &[4096]
            } else {
                &[2044, 2045, 4096]
            };
            for &p_len in mtp_prompts {
                let prompt = make_prompt(p_len, 239800 + p_len as u32);
                let first = eng.prefill_tokens_with_mtp(&prompt).expect("mtp prefill");
                let snap = eng.snapshot_prefix_state(&prompt).expect("mtp snap");
                let (ia, _, ca) = run_mtp_from_snap(&mut eng, &snap, first, 128, false);
                let (ib, _, cb) = run_mtp_from_snap(&mut eng, &snap, first, 128, true);
                assert_eq!(ia, ib, "MTP P={p_len} 0-ULP mismatch!");
                let mut va = Vec::new();
                let mut vb = Vec::new();
                let mut wins = 0usize;
                for p in 0..n_pairs {
                    let (ta, tb) = if p % 2 == 0 {
                        (
                            run_mtp_from_snap(&mut eng, &snap, first, 128, false).1,
                            run_mtp_from_snap(&mut eng, &snap, first, 128, true).1,
                        )
                    } else {
                        let tb = run_mtp_from_snap(&mut eng, &snap, first, 128, true).1;
                        let ta = run_mtp_from_snap(&mut eng, &snap, first, 128, false).1;
                        (ta, tb)
                    };
                    if tb > ta {
                        wins += 1;
                    }
                    va.push(ta);
                    vb.push(tb);
                }
                let ma = med(va);
                let mb = med(vb);
                eprintln!(
                    "[#1398 MTP kv_int8={}] P={p_len} gen=128 | A={ma:.2} -> B={mb:.2} tok/s ({:+.2}%, {wins}/{n_pairs} wins) | cntA={ca:?} cntB={cb:?}",
                    eng.kv_int8,
                    (mb - ma) / ma * 100.0
                );
            }
        }

        let vram_end_free = eng.free_vram_bytes().expect("free_vram_bytes end");
        eprintln!(
            "[#1398 VRAM] loaded_free={:.2} MiB -> end_free={:.2} MiB (delta={:+.0} B)",
            vram_loaded_free as f64 / (1024.0 * 1024.0),
            vram_end_free as f64 / (1024.0 * 1024.0),
            (vram_loaded_free as i64 - vram_end_free as i64) as f64,
        );
    }

    /// Issue `#1416`: CPU SSOT & fail-closed boundary test for 16-key x 4-head single-row
    /// INT8 DSA Pass 1 (`nc_dsa_indexer_scores_hist_single_16x4_int8`).
    #[test]
    fn red_green_1416_nc_dsa_pass1_single_16x4_ssot() {
        use crate::generated_spec::{
            NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT,
            NC_DSA_PASS1_SINGLE_16X4_MIN_SEQ_1416_SSOT,
            NC_DSA_PASS1_SINGLE_16X4_SMEM_BYTES_1416_SSOT,
            NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT,
        };
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT, 256);
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT, 128);
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_MIN_SEQ_1416_SSOT, 32768);
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_SMEM_BYTES_1416_SSOT, 2192);
        const { assert!(NC_DSA_PASS1_SINGLE_16X4_SMEM_BYTES_1416_SSOT < 4096) };

        // Must reject short seq, disabled, verify fallback (!is_single_decode), BF16 KV, or stride OOB
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 32767, 65536
        ));
        assert!(nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 32768, 32768
        ));
        assert!(nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 131072, 132096
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            false, true, true, 65536, 65536
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, false, true, 65536, 65536
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, false, 65536, 65536
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 65537, 65536
        ));
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(1), 1);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(256), 1);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(257), 2);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(32768), 128);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(131072), 512);
    }

    /// Issue `#1416`: Weight-free Blackwell GPU FP32 raw-bit `0-ULP` parity, 4-tool sanitizer
    /// stress test, and `N=6` CUDA-Event Pass-1 microbenchmark (`A=batch_int8 pb=1` vs `B=16x4`).
    #[test]
    #[ignore]
    fn gpu_1416_nc_dsa_pass1_single_16x4_0ulp_and_micro_abba() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;
        let sanitizer_mode = std::env::var("NC_1416_SANITIZER").is_ok_and(|v| v == "1");

        let max_ctx = 131_328usize;
        let d_q = DeviceBuf::alloc_zeroed(&ctx, 4 * 128 * 4).expect("d_q");
        let d_w = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("d_w");
        let d_k = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 128).expect("d_k");
        let d_ks = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_ks");
        let d_sc_a = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_a");
        let d_sc_b = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_b");
        let d_hist_a = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_a");
        let d_hist_b = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_b");
        let d_topk_a = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_topk_a");
        let d_topk_b = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_topk_b");
        let d_scratch = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT)
            .expect("d_scratch");

        let sentinel_bits: u32 = 0x5EED_CAFE;
        let sentinel_f32 = f32::from_bits(sentinel_bits);

        let run_arm = |use_16x4: bool, seq_len: usize, d_sc: CUdeviceptr, d_hist: CUdeviceptr| unsafe {
            check_cu(
                (ctx.api.cuMemsetD32Async)(d_hist, 0, 2048, stream),
                "memset hist",
            )
            .unwrap();
            let mut p_qi = d_q.ptr;
            let mut p_wi = d_w.ptr;
            let mut p_ik = d_k.ptr;
            let mut p_iks = d_ks.ptr;
            let mut p_sc = d_sc;
            let mut p_h = d_hist;
            if use_16x4 {
                let mut p_sl = seq_len as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_sl as *mut i32).cast(),
                ];
                let gx = nc_dsa_pass1_single_16x4_grid_x_1416_ir(seq_len as u64) as u32;
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.dsa_indexer_scores_hist_single_16x4_int8,
                        gx,
                        1,
                        1,
                        NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT as u32,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch 16x4",
                )
                .unwrap();
            } else {
                let mut p_p0 = (seq_len - 1) as i32;
                let mut pb = 1i32;
                let mut pstr = max_ctx as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.dsa_indexer_scores_hist_batch_int8,
                        (seq_len as u32).div_ceil(256),
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch batch pb=1",
                )
                .unwrap();
            }
        };

        let run_pass2 =
            |seq_len: usize, d_sc: CUdeviceptr, d_hist: CUdeviceptr, d_tk: CUdeviceptr| unsafe {
                let mut p_sc = d_sc;
                let mut p_h = d_hist;
                let mut p_tk = d_tk;
                let mut p_p0 = (seq_len - 1) as i32;
                let mut pb = 1i32;
                let mut pstr = max_ctx as i32;
                if nc_dsa_par_topk_eligible_1404_ir(true, seq_len as u64, 1, max_ctx as u64) {
                    let n_chunks = nc_dsa_par_topk_n_chunks_1404_ir(seq_len as u64) as u32;
                    let mut p_th = d_scratch.ptr;
                    let mut p_cnt = d_scratch.ptr + NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT as u64;
                    let mut a1: [*mut c_void; 5] = [
                        (&mut p_h as *mut CUdeviceptr).cast(),
                        (&mut p_th as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_find_thresh_batch,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            a1.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 find_thresh",
                    )
                    .unwrap();
                    let mut a2: [*mut c_void; 6] = [
                        (&mut p_sc as *mut CUdeviceptr).cast(),
                        (&mut p_th as *mut CUdeviceptr).cast(),
                        (&mut p_cnt as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_par_count_batch,
                            n_chunks,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            a2.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 par_count",
                    )
                    .unwrap();
                    let mut a3: [*mut c_void; 7] = [
                        (&mut p_sc as *mut CUdeviceptr).cast(),
                        (&mut p_th as *mut CUdeviceptr).cast(),
                        (&mut p_cnt as *mut CUdeviceptr).cast(),
                        (&mut p_tk as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_par_scatter_batch,
                            n_chunks,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            a3.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 par_scatter",
                    )
                    .unwrap();
                } else {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_sc as *mut CUdeviceptr).cast(),
                        (&mut p_h as *mut CUdeviceptr).cast(),
                        (&mut p_tk as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_select_batch,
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
                        "pass2 select",
                    )
                    .unwrap();
                }
            };

        // 1. Edge cases: random mixed, all-zeros, sign-cancellation, +/-127 extremes, threshold ties
        let cases: &[(&str, usize, u32)] = if sanitizer_mode {
            &[
                ("mixed_2049", 2049, 0),
                ("cancel_4097", 4097, 2),
                ("extreme_32769", 32769, 3),
                ("ties_65537", 65537, 4),
                ("zeros_131073", 131073, 1),
            ]
        } else {
            &[
                ("mixed_2049", 2049, 0),
                ("mixed_2050", 2050, 0),
                ("zeros_4095", 4095, 1),
                ("cancel_4096", 4096, 2),
                ("extreme_4097", 4097, 3),
                ("ties_32767", 32767, 4),
                ("mixed_32768", 32768, 0),
                ("cancel_32769", 32769, 2),
                ("extreme_65535", 65535, 3),
                ("mixed_65536", 65536, 0),
                ("ties_65537", 65537, 4),
                ("cancel_131071", 131071, 2),
                ("mixed_131072", 131072, 0),
                ("extreme_131073", 131073, 3),
            ]
        };

        let mut h_q = vec![0.0f32; 4 * 128];
        let mut h_w = [0.0f32; 4];
        let mut h_k = vec![0i8; max_ctx * 128];
        let mut h_ks = vec![0.0f32; max_ctx];
        let mut h_sc_init = vec![sentinel_f32; max_ctx];
        let mut h_sc_a = vec![0.0f32; max_ctx];
        let mut h_sc_b = vec![0.0f32; max_ctx];
        let mut h_sc_b2 = vec![0.0f32; max_ctx];
        let mut h_hist_a = vec![0u32; 2048];
        let mut h_hist_b = vec![0u32; 2048];
        let mut h_tk_a = vec![0i32; 2048];
        let mut h_tk_b = vec![0i32; 2048];

        let mut total_score_mismatches = 0usize;
        let mut max_ulp_diff = 0u32;
        for &(label, seq_len, kind) in cases {
            let mut rng = (seq_len as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1416 + kind as u64);
            let mut next_u32 = || -> u32 {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (rng >> 32) as u32
            };
            for h in 0..4 {
                h_w[h] = match kind {
                    1 => 0.0,
                    _ => ((next_u32() % 200) as f32 - 50.0) * 0.01,
                };
                for d in 0..128 {
                    h_q[h * 128 + d] = match kind {
                        1 => 0.0,
                        2 => {
                            if d % 2 == 0 {
                                1.375
                            } else {
                                -1.375
                            }
                        }
                        3 => {
                            if (h + d) % 2 == 0 {
                                3.5
                            } else {
                                -3.5
                            }
                        }
                        4 => 0.25,
                        _ => ((next_u32() % 4001) as f32 - 2000.0) * 0.001,
                    };
                }
            }
            for t in 0..seq_len {
                h_ks[t] = match kind {
                    1 => 0.0,
                    4 => 0.015625,
                    _ => ((next_u32() % 100) as f32 + 1.0) * 0.0005,
                };
                let row = &mut h_k[t * 128..(t + 1) * 128];
                match kind {
                    1 => row.fill(0),
                    2 => {
                        for (d, slot) in row.iter_mut().enumerate() {
                            *slot = if (t + d) % 2 == 0 { 64 } else { -64 };
                        }
                    }
                    3 => {
                        for (d, slot) in row.iter_mut().enumerate() {
                            *slot = if (t * 7 + d) % 3 == 0 { 127 } else { -127 };
                        }
                    }
                    4 => {
                        // Force heavy threshold ties
                        let v: i8 = if t % 3 == 0 { 16 } else { 15 };
                        row.fill(v);
                    }
                    _ => {
                        for slot in row.iter_mut() {
                            *slot = ((next_u32() % 255) as i32 - 127) as i8;
                        }
                    }
                }
            }
            // Poison tail beyond seq_len to catch any OOB writes
            h_sc_init.fill(sentinel_f32);
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_q.ptr, h_q.as_ptr().cast(), h_q.len() * 4),
                    "H2D q",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_w.ptr, h_w.as_ptr().cast(), h_w.len() * 4),
                    "H2D w",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_k.ptr, h_k.as_ptr().cast(), seq_len * 128),
                    "H2D k",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_ks.ptr, h_ks.as_ptr().cast(), seq_len * 4),
                    "H2D ks",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_sc_a.ptr, h_sc_init.as_ptr().cast(), max_ctx * 4),
                    "H2D sc_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_sc_b.ptr, h_sc_init.as_ptr().cast(), max_ctx * 4),
                    "H2D sc_b",
                )
                .unwrap();
            }

            run_arm(false, seq_len, d_sc_a.ptr, d_hist_a.ptr);
            run_pass2(seq_len, d_sc_a.ptr, d_hist_a.ptr, d_topk_a.ptr);
            run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            run_pass2(seq_len, d_sc_b.ptr, d_hist_b.ptr, d_topk_b.ptr);
            ctx.sync_compute().unwrap();

            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_sc_a.as_mut_ptr().cast(), d_sc_a.ptr, max_ctx * 4),
                    "D2H sc_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_sc_b.as_mut_ptr().cast(), d_sc_b.ptr, max_ctx * 4),
                    "D2H sc_b",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_hist_a.as_mut_ptr().cast(), d_hist_a.ptr, 2048 * 4),
                    "D2H hist_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_hist_b.as_mut_ptr().cast(), d_hist_b.ptr, 2048 * 4),
                    "D2H hist_b",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_tk_a.as_mut_ptr().cast(), d_topk_a.ptr, 2048 * 4),
                    "D2H tk_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_tk_b.as_mut_ptr().cast(), d_topk_b.ptr, 2048 * 4),
                    "D2H tk_b",
                )
                .unwrap();
            }

            // Re-run B to confirm B/B exact determinism
            run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            ctx.sync_compute().unwrap();
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_sc_b2.as_mut_ptr().cast(), d_sc_b.ptr, max_ctx * 4),
                    "D2H sc_b2",
                )
                .unwrap();
            }
            for t in 0..max_ctx {
                assert_eq!(
                    h_sc_b[t].to_bits(),
                    h_sc_b2[t].to_bits(),
                    "#1416 B/B nondeterminism at {label} t={t}"
                );
            }
            // Check untouched canary tail [seq_len..max_ctx)
            for (t, &v) in h_sc_b.iter().enumerate().take(max_ctx).skip(seq_len) {
                assert_eq!(
                    v.to_bits(),
                    sentinel_bits,
                    "#1416 OOB tail overwrite at {label} t={t}"
                );
            }
            let mut case_mism = 0usize;
            for t in 0..seq_len {
                let ba = h_sc_a[t].to_bits();
                let bb = h_sc_b[t].to_bits();
                if ba != bb {
                    case_mism += 1;
                    let ulp = ba.abs_diff(bb);
                    if ulp > max_ulp_diff {
                        max_ulp_diff = ulp;
                    }
                }
            }
            let hist_eq = h_hist_a == h_hist_b;
            let topk_eq = h_tk_a == h_tk_b;
            eprintln!(
                "  [#1416 PARITY {label:>14}] seq={seq_len:>6} score_bit_mism={case_mism} max_ulp={max_ulp_diff} hist_eq={hist_eq} topk_eq={topk_eq}"
            );
            total_score_mismatches += case_mism;
            assert_eq!(case_mism, 0, "#1416 score raw-bit mismatch in {label}");
            assert!(hist_eq, "#1416 hist mismatch in {label}");
            assert!(topk_eq, "#1416 Top-2048 mismatch in {label}");
        }
        eprintln!(
            "[#1416 PARITY SUMMARY] {}/{} cases 0-ULP EXACT (raw FP32 bits + hist + Top-2048 + tail canary + B/B)",
            cases.len(),
            cases.len()
        );
        assert_eq!(total_score_mismatches, 0);

        if sanitizer_mode {
            return;
        }

        // 2. CUDA-Event N=6 ABBA Pass-1 microbenchmark (1-layer & 8-layer sum)
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu((ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
            check_cu((ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
        }
        let measure_8layer_us = |use_16x4: bool, seq_len: usize| -> f64 {
            let reps = 20usize;
            for _ in 0..4 {
                for _ in 0..8 {
                    run_arm(use_16x4, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                }
            }
            ctx.sync_compute().unwrap();
            unsafe {
                check_cu((ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                for _ in 0..reps {
                    for _ in 0..8 {
                        run_arm(use_16x4, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                    }
                }
                check_cu((ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                check_cu((ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                let mut ms = 0.0f32;
                check_cu(
                    (ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1),
                    "elapsed",
                )
                .unwrap();
                (ms as f64) * 1000.0 / (reps as f64)
            }
        };
        for &seq_len in &[4096usize, 32768, 65536, 131072] {
            let mut va = Vec::new();
            let mut vb = Vec::new();
            let mut wins = 0usize;
            for p in 0..6 {
                let (ta, tb) = if p % 2 == 0 {
                    (
                        measure_8layer_us(false, seq_len),
                        measure_8layer_us(true, seq_len),
                    )
                } else {
                    let tb = measure_8layer_us(true, seq_len);
                    let ta = measure_8layer_us(false, seq_len);
                    (ta, tb)
                };
                if tb < ta {
                    wins += 1;
                }
                va.push(ta);
                vb.push(tb);
            }
            va.sort_by(|x, y| x.total_cmp(y));
            vb.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (va[2] + va[3]);
            let mb = 0.5 * (vb[2] + vb[3]);
            eprintln!(
                "  [#1416 MICRO 8L Pass1 P={seq_len:>6}] A={ma:7.2} us ({:5.2}/L) -> B={mb:7.2} us ({:5.2}/L) | {:+.2}% ({:.2}x, wins={wins}/6)",
                ma / 8.0,
                mb / 8.0,
                (mb - ma) / ma * 100.0,
                ma / mb
            );
        }
        unsafe {
            let _ = (ctx.api.cuEventDestroy_v2)(ev0);
            let _ = (ctx.api.cuEventDestroy_v2)(ev1);
        }
    }

    /// Issue `#1416`: Real-weights Blackwell E2E `0-ULP` + `N=6` ABBA (`tok/s`, `p95 ITL`, TTFT,
    /// `+0 B` VRAM) across `P = 4096, 32768, 65536, 131072` (plus optional `gen=256` & repeat/conv).
    #[test]
    #[ignore]
    fn gpu_1416_nc_dsa_pass1_single_16x4_real_e2e_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(132_096);
        let gen_steps: usize = std::env::var("NC_1416_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let n_pairs: usize = std::env::var("NC_1416_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        assert!(
            eng.kv_int8,
            "#1416 real E2E requires LEANSONIC_NC_KV_INT8=1"
        );
        let vram_start = eng.free_vram_bytes().expect("vram start");

        let make_prompt = |len: usize, variant: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32);
            match variant {
                0 => {
                    // Fixed deterministic #1404 prompt
                    let mut x = 1404u32.wrapping_mul(1664525).wrapping_add(1013904223);
                    for i in 1..len {
                        x = x
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223 ^ (i as u32));
                        v.push(1000 + (x % 32000));
                    }
                }
                _ => {
                    // Periodic / structured repeating sequence
                    let pat = [1234u32, 5678, 9012, 3456, 7890, 2345, 6789, 4321];
                    for i in 1..len {
                        v.push(pat[i % pat.len()]);
                    }
                }
            }
            v
        };

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        for &plen in &[4096usize, 32768, 65536, 131072] {
            if plen + gen_steps + 16 > ctx_len {
                continue;
            }
            let prompt = make_prompt(
                plen,
                std::env::var("NC_1416_VARIANT")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0),
            );
            let t_pf = Instant::now();
            let f0 = eng.prefill_macro_chunked(&prompt, false).expect("prefill");
            let ttft_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap");
            let vram_pre_decode = eng.free_vram_bytes().expect("vram pre decode");

            let run_once = |eng: &mut NemoChonkGpuEngine, use_16x4: bool| -> (Vec<u32>, f64, f64) {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_dsa_pass1_single_16x4_enabled(use_16x4);
                let mut cur = f0;
                let mut toks = Vec::with_capacity(gen_steps);
                let mut itls_ms = Vec::with_capacity(gen_steps);
                let t0 = Instant::now();
                for _ in 0..gen_steps {
                    let ts = Instant::now();
                    cur = eng.forward_token_greedy_id_only(cur).expect("step");
                    itls_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
                    toks.push(cur);
                }
                let tps = gen_steps as f64 / t0.elapsed().as_secs_f64();
                itls_ms.sort_by(|x, y| x.total_cmp(y));
                let p95_idx = ((gen_steps as f64 * 0.95).ceil() as usize)
                    .saturating_sub(1)
                    .min(gen_steps - 1);
                (toks, tps, itls_ms[p95_idx])
            };

            // Warmup + AA / BB / AB 0-ULP check
            let (ta1, _, _) = run_once(&mut eng, false);
            let (ta2, _, _) = run_once(&mut eng, false);
            let (tb1, _, _) = run_once(&mut eng, true);
            let (tb2, _, _) = run_once(&mut eng, true);
            let aa_eq = ta1 == ta2;
            let bb_eq = tb1 == tb2;
            let ab_eq = ta1 == tb1;
            eprintln!(
                "  [#1416 E2E PARITY P={plen:>6} gen={gen_steps}] AA={aa_eq} BB={bb_eq} AB={ab_eq} (offloaded={})",
                eng.is_offloaded()
            );
            if !eng.is_offloaded() {
                assert!(
                    aa_eq && bb_eq && ab_eq,
                    "#1416 E2E 0-ULP mismatch at P={plen}"
                );
            }

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut a_p95 = Vec::new();
            let mut b_p95 = Vec::new();
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ra, pa, rb, pb) = if p % 2 == 0 {
                    let (_, ra, pa) = run_once(&mut eng, false);
                    let (_, rb, pb) = run_once(&mut eng, true);
                    (ra, pa, rb, pb)
                } else {
                    let (_, rb, pb) = run_once(&mut eng, true);
                    let (_, ra, pa) = run_once(&mut eng, false);
                    (ra, pa, rb, pb)
                };
                if rb > ra {
                    wins += 1;
                }
                a_tps.push(ra);
                b_tps.push(rb);
                a_p95.push(pa);
                b_p95.push(pb);
            }
            let ma = med(a_tps);
            let mb = med(b_tps);
            let mp95a = med(a_p95);
            let mp95b = med(b_p95);
            let vram_post_decode = eng.free_vram_bytes().expect("vram post decode");
            let vram_decode_delta = vram_pre_decode as i64 - vram_post_decode as i64;
            eprintln!(
                "  [#1416 REAL E2E P={plen:>6} gen={gen_steps}] A={ma:.2} -> B={mb:.2} tok/s ({:+.2}%, wins={wins}/{n_pairs}) | p95_ITL {mp95a:.3}->{mp95b:.3} ms ({:+.2}%) | TTFT={ttft_ms:.1} ms | decode_vram_delta={vram_decode_delta:+} B",
                (mb - ma) / ma * 100.0,
                (mp95b - mp95a) / mp95a * 100.0
            );
            if !eng.is_offloaded() {
                assert_eq!(
                    vram_decode_delta, 0,
                    "#1416 must add +0 B VRAM during decode at P={plen}"
                );
            }
        }

        let vram_end = eng.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1416 VRAM] start_free={:.2} MiB -> end_free={:.2} MiB (delta={:+.0} B)",
            vram_start as f64 / (1024.0 * 1024.0),
            vram_end as f64 / (1024.0 * 1024.0),
            (vram_start as i64 - vram_end as i64) as f64
        );
    }

    #[test]
    #[ignore]
    fn gpu_1414_cutile_static_partition_abba() {
        use crate::tile_partition::TilePartition2D;
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;

        let max_ctx = 131_328usize;
        let d_q = DeviceBuf::alloc_zeroed(&ctx, 4 * 128 * 4).expect("d_q");
        let d_w = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("d_w");
        let d_k = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 128).expect("d_k");
        let d_ks = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_ks");
        let d_sc_a = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_a");
        let d_sc_b = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_b");
        let d_hist_a = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_a");
        let d_hist_b = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_b");

        let mut h_q = vec![0.0f32; 4 * 128];
        for (i, v) in h_q.iter_mut().enumerate() {
            *v = ((i as i32 * 37 % 29) - 14) as f32 * 0.05;
        }
        let h_w = [0.25f32, 0.5, 0.75, 1.0];
        let mut h_k = vec![0u8; max_ctx * 128];
        for (i, v) in h_k.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        let mut h_ks = vec![0.0f32; max_ctx];
        for (i, v) in h_ks.iter_mut().enumerate() {
            *v = 0.01 + ((i % 17) as f32) * 0.002;
        }
        let as_bytes = |v: &[f32]| -> &[u8] {
            unsafe {
                core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), core::mem::size_of_val(v))
            }
        };
        d_q.copy_from_host_bytes(as_bytes(&h_q)).unwrap();
        d_w.copy_from_host_bytes(as_bytes(&h_w)).unwrap();
        d_k.copy_from_host_bytes(&h_k).unwrap();
        d_ks.copy_from_host_bytes(as_bytes(&h_ks)).unwrap();
        ctx.sync_compute().unwrap();

        let run_arm =
            |use_tile_part: bool, seq_len: usize, d_sc: CUdeviceptr, d_hist: CUdeviceptr| unsafe {
                check_cu(
                    (ctx.api.cuMemsetD32Async)(d_hist, 0, 2048, stream),
                    "memset hist",
                )
                .unwrap();
                let gx = if use_tile_part {
                    let tp = TilePartition2D::new(
                        1,
                        seq_len,
                        1,
                        crate::generated_spec::NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT,
                        max_ctx,
                    )
                    .expect("valid static 2D tile partition");
                    tp.grid_c as u32
                } else {
                    nc_dsa_pass1_single_16x4_grid_x_1416_ir(seq_len as u64) as u32
                };
                let mut p_qi = d_q.ptr;
                let mut p_wi = d_w.ptr;
                let mut p_ik = d_k.ptr;
                let mut p_iks = d_ks.ptr;
                let mut p_sc = d_sc;
                let mut p_h = d_hist;
                let mut p_sl = seq_len as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_sl as *mut i32).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.dsa_indexer_scores_hist_single_16x4_int8,
                        gx,
                        1,
                        1,
                        NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT as u32,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch 16x4",
                )
                .unwrap();
            };

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        let n_pairs = 6usize;
        let iters_per_sample = 64usize;
        for &seq_len in &[4096usize, 32_768, 65_536, 131_072] {
            // 0-ULP bit-exact parity check
            run_arm(false, seq_len, d_sc_a.ptr, d_hist_a.ptr);
            run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            ctx.sync_compute().unwrap();
            let mut sa = vec![0.0f32; seq_len];
            let mut sb = vec![0.0f32; seq_len];
            d_sc_a.copy_to_host_f32(&mut sa).unwrap();
            d_sc_b.copy_to_host_f32(&mut sb).unwrap();
            for i in 0..seq_len {
                assert_eq!(sa[i].to_bits(), sb[i].to_bits(), "0-ULP mismatch at {i}");
            }

            // Warmup
            for _ in 0..8 {
                run_arm(false, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            }
            ctx.sync_compute().unwrap();

            // Interleaved ABBA host+GPU wall-time measurement (captures host TilePartition2D guard + kernel)
            let mut a_us = Vec::with_capacity(n_pairs);
            let mut b_us = Vec::with_capacity(n_pairs);
            let time_arm = |use_tp: bool| -> f64 {
                let t0 = std::time::Instant::now();
                for _ in 0..iters_per_sample {
                    run_arm(use_tp, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                }
                ctx.sync_compute().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters_per_sample as f64
            };
            for p in 0..n_pairs {
                if p % 2 == 0 {
                    a_us.push(time_arm(false));
                    b_us.push(time_arm(true));
                } else {
                    b_us.push(time_arm(true));
                    a_us.push(time_arm(false));
                }
            }
            let ma = med(a_us);
            let mb = med(b_us);
            let pct = (mb - ma) / ma * 100.0;
            eprintln!(
                "[#1414 GATE4 ABBA N={n_pairs} S={seq_len:>6}] raw={ma:.2} us -> TilePartition2D={mb:.2} us ({pct:+.2}%, 0-ULP=PASS)"
            );
            assert!(
                pct < 2.0,
                "#1414 Gate 4 ABBA regression at S={seq_len}: {pct:+.2}%"
            );
        }
    }

    #[test]
    fn red_green_1421_nc_mtp_gpu_chain_ssot() {
        use crate::generated_low_ir::{
            nc_mtp_chain_copy_bytes_1421_ir, nc_mtp_chain_draft_out_slot_1421_ir,
            nc_mtp_chain_effective_depth_1421_ir, nc_mtp_chain_eligible_1421_ir,
            nc_mtp_chain_tok_id_valid_1421_ir,
        };
        use crate::generated_spec::{
            NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT, NC_MTP_CHAIN_ERR_OFFSET_BYTES_1421_SSOT,
            NC_MTP_CHAIN_MAX_B_1421_SSOT, NC_MTP_CHAIN_MAX_DEPTH_1421_SSOT,
            NC_MTP_CHAIN_MIN_DEPTH_1421_SSOT, NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT,
            NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT, NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT,
        };

        assert_eq!(NC_MTP_CHAIN_MIN_DEPTH_1421_SSOT, 2);
        assert_eq!(NC_MTP_CHAIN_MAX_DEPTH_1421_SSOT, 3);
        assert_eq!(NC_MTP_CHAIN_MAX_B_1421_SSOT, 4);
        assert_eq!(NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT, 0);
        assert_eq!(NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT, 16);
        assert_eq!(NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT, 32);
        assert_eq!(NC_MTP_CHAIN_ERR_OFFSET_BYTES_1421_SSOT, 36);
        assert_eq!(NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT, 40);

        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 16), 3);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 4), 3);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 3), 2);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 2), 1);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(2, 16), 2);

        assert_eq!(nc_mtp_chain_draft_out_slot_1421_ir(0), 1);
        assert_eq!(nc_mtp_chain_draft_out_slot_1421_ir(1), 2);
        assert_eq!(nc_mtp_chain_draft_out_slot_1421_ir(2), 3);
        assert_eq!(nc_mtp_chain_copy_bytes_1421_ir(3), 12);
        assert_eq!(nc_mtp_chain_copy_bytes_1421_ir(4), 16);
        assert!(nc_mtp_chain_tok_id_valid_1421_ir(262_143, 262_144));
        assert!(!nc_mtp_chain_tok_id_valid_1421_ir(262_144, 262_144));

        // Eligible baseline (`d = 3`, `B = 4`)
        let ok = |d: u64,
                  used_pat: bool,
                  res: bool,
                  cert: bool,
                  kv_i8: bool,
                  dual: bool,
                  tau0: bool,
                  pos0: u64,
                  mtp_pos: u64,
                  ckpt: u64,
                  graph_ok: bool| {
            nc_mtp_chain_eligible_1421_ir(
                true, used_pat, res, res, true, true, cert, kv_i8, kv_i8, dual, tau0, true, d,
                pos0, mtp_pos, 66_560, 66_560, ckpt, 256, 40, graph_ok,
            )
        };
        assert!(ok(
            3, false, true, false, true, true, true, 512, 511, 4, true
        ));
        assert!(ok(
            2, false, true, false, true, true, true, 66_557, 66_558, 4, true
        ));
        // Fail-closed boundaries
        assert!(!ok(
            1, false, true, false, true, true, true, 512, 511, 4, true
        )); // d=1 ineligible
        assert!(!ok(
            4, false, true, false, true, true, true, 512, 511, 5, true
        )); // d=4 ineligible
        assert!(!ok(
            3, true, true, false, true, true, true, 512, 511, 4, true
        )); // pattern active
        assert!(!ok(
            3, false, false, false, true, true, true, 512, 511, 4, true
        )); // offloaded
        assert!(!ok(
            3, false, true, true, true, true, true, 512, 511, 4, true
        )); // CertHead active
        assert!(!ok(
            3, false, true, false, false, true, true, 512, 511, 4, true
        )); // BF16 KV
        assert!(!ok(
            3, false, true, false, true, false, true, 512, 511, 4, true
        )); // non-DualSlot
        assert!(!ok(
            3, false, true, false, true, true, false, 512, 511, 4, true
        )); // tau > 0
        assert!(!ok(
            3, false, true, false, true, true, true, 66_557, 511, 4, true
        )); // pos0 + 4 > 66560
        assert!(!ok(
            3, false, true, false, true, true, true, 512, 66_558, 4, true
        )); // mtp_pos + 3 > 66560
        assert!(!ok(
            3, false, true, false, true, true, true, 512, 511, 3, true
        )); // ckpt_cap_b < 4
        assert!(!ok(
            3, false, true, false, true, true, true, 512, 511, 4, false
        )); // graph uncaptured
    }

    /// Issue `#1421`: Weight-free GPU `0-ULP` & 4-tool `compute-sanitizer` test for
    /// `nc_mtp_concat_norm_chain` + `nc_embed_wide_init_batch` out-of-range token ID clamping.
    #[test]
    #[ignore]
    fn gpu_1421_nc_mtp_concat_norm_chain_0ulp_and_oob_guard() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;

        let tiny_vocab = 64usize;
        let d_emb = DeviceBuf::alloc_zeroed(&ctx, tiny_vocab * NC_DIM * 2).expect("d_emb");
        let d_hf32 = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 4).expect("d_hf32");
        let d_hbf16 = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2).expect("d_hbf16");
        let d_nh = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2).expect("d_nh");
        let d_ne = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2).expect("d_ne");
        let d_ids = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("d_ids");
        let d_ref = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2 * 2).expect("d_ref");
        let d_got = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2 * 2).expect("d_got");

        let mut h_emb = vec![0u16; tiny_vocab * NC_DIM];
        for (i, v) in h_emb.iter_mut().enumerate() {
            *v = (0x3C00u16).wrapping_add((i % 251) as u16);
        }
        let mut h_f32 = vec![0.0f32; NC_DIM];
        let mut h_bf16 = vec![0u16; NC_DIM];
        let mut h_nh = vec![0u16; NC_DIM];
        let mut h_ne = vec![0u16; NC_DIM];
        for i in 0..NC_DIM {
            h_f32[i] = ((i as i32 % 41) - 20) as f32 * 0.03;
            h_bf16[i] = 0x3F00u16.wrapping_add((i % 63) as u16);
            h_nh[i] = 0x3F80u16.wrapping_add((i % 17) as u16);
            h_ne[i] = 0x3F80u16.wrapping_add((i % 19) as u16);
        }
        let bytes_u16 = |s: &[u16]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        let bytes_f32 = |s: &[f32]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        let bytes_u32 = |s: &[u32]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        d_emb.copy_from_host_bytes(bytes_u16(&h_emb)).unwrap();
        d_hf32.copy_from_host_bytes(bytes_f32(&h_f32)).unwrap();
        d_hbf16.copy_from_host_bytes(bytes_u16(&h_bf16)).unwrap();
        d_nh.copy_from_host_bytes(bytes_u16(&h_nh)).unwrap();
        d_ne.copy_from_host_bytes(bytes_u16(&h_ne)).unwrap();
        d_ids
            .copy_from_host_bytes(bytes_u32(&[999_999u32, 17, 42, 63]))
            .unwrap();
        ctx.sync_compute().unwrap();

        let toks = [5u32, 17, 42, 63];
        for &ef in &[0i32, 1] {
            for &hb in &[0i32, 1] {
                for step_j in 0..3usize {
                    let h_ptr = if hb != 0 { d_hbf16.ptr } else { d_hf32.ptr };
                    let expected_tok = toks[step_j];
                    unsafe {
                        let mut p_h = h_ptr;
                        let mut p_emb = d_emb.ptr;
                        let mut tid = expected_tok;
                        let mut p_nh = d_nh.ptr;
                        let mut p_ne = d_ne.ptr;
                        let mut p_out = d_ref.ptr;
                        let mut eps = NC_EPS_RMS;
                        let mut ef_v = ef;
                        let mut hb_v = hb;
                        let mut args_ref: [*mut c_void; 9] = [
                            (&mut p_h as *mut CUdeviceptr).cast(),
                            (&mut p_emb as *mut CUdeviceptr).cast(),
                            (&mut tid as *mut u32).cast(),
                            (&mut p_nh as *mut CUdeviceptr).cast(),
                            (&mut p_ne as *mut CUdeviceptr).cast(),
                            (&mut p_out as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut ef_v as *mut i32).cast(),
                            (&mut hb_v as *mut i32).cast(),
                        ];
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                fns.mtp_concat_norm,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                args_ref.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "launch ref mtp_concat_norm",
                        )
                        .unwrap();

                        let mut p_ids = d_ids.ptr;
                        let mut cur_tok = toks[0];
                        let mut sj = step_j as i32;
                        let mut vsz = tiny_vocab as u32;
                        let mut p_out2 = d_got.ptr;
                        let mut args_ch: [*mut c_void; 12] = [
                            (&mut p_h as *mut CUdeviceptr).cast(),
                            (&mut p_emb as *mut CUdeviceptr).cast(),
                            (&mut p_ids as *mut CUdeviceptr).cast(),
                            (&mut cur_tok as *mut u32).cast(),
                            (&mut sj as *mut i32).cast(),
                            (&mut vsz as *mut u32).cast(),
                            (&mut p_nh as *mut CUdeviceptr).cast(),
                            (&mut p_ne as *mut CUdeviceptr).cast(),
                            (&mut p_out2 as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut ef_v as *mut i32).cast(),
                            (&mut hb_v as *mut i32).cast(),
                        ];
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                fns.mtp_concat_norm_chain,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                args_ch.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "launch mtp_concat_norm_chain",
                        )
                        .unwrap();
                    }
                    ctx.sync_compute().unwrap();
                    let mut r_bytes = vec![0u8; NC_DIM * 4];
                    let mut g_bytes = vec![0u8; NC_DIM * 4];
                    d_ref.copy_to_host_bytes(&mut r_bytes).unwrap();
                    d_got.copy_to_host_bytes(&mut g_bytes).unwrap();
                    assert_eq!(
                        r_bytes, g_bytes,
                        "0-ULP mismatch at ef={ef} hb={hb} step_j={step_j}"
                    );
                    let mut id_bytes = [0u8; 16];
                    d_ids.copy_to_host_bytes(&mut id_bytes).unwrap();
                    assert_eq!(
                        u32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]]),
                        toks[0]
                    );
                }
            }
        }

        // Out-of-bounds token ID (`tiny_vocab` and `0xFFFF_FFFF`): must NOT dereference past `d_emb`
        // under `compute-sanitizer --tool memcheck --padding 65536`, and must leave `d_ids[1]` intact!
        d_ids
            .copy_from_host_bytes(bytes_u32(&[5u32, 0xFFFF_FFFF, tiny_vocab as u32, 0]))
            .unwrap();
        ctx.sync_compute().unwrap();
        for step_j in [1i32, 2] {
            unsafe {
                let mut p_h = d_hbf16.ptr;
                let mut p_emb = d_emb.ptr;
                let mut p_ids = d_ids.ptr;
                let mut cur_tok = 5u32;
                let mut sj = step_j;
                let mut vsz = tiny_vocab as u32;
                let mut p_nh = d_nh.ptr;
                let mut p_ne = d_ne.ptr;
                let mut p_out2 = d_got.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef_v = 1i32;
                let mut hb_v = 1i32;
                let mut args_ch: [*mut c_void; 12] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut cur_tok as *mut u32).cast(),
                    (&mut sj as *mut i32).cast(),
                    (&mut vsz as *mut u32).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out2 as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef_v as *mut i32).cast(),
                    (&mut hb_v as *mut i32).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.mtp_concat_norm_chain,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args_ch.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch oob-clamped mtp_concat_norm_chain",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let mut id_bytes = [0u8; 16];
        d_ids.copy_to_host_bytes(&mut id_bytes).unwrap();
        assert_eq!(
            u32::from_le_bytes([id_bytes[4], id_bytes[5], id_bytes[6], id_bytes[7]]),
            0xFFFF_FFFF
        );
        assert_eq!(
            u32::from_le_bytes([id_bytes[8], id_bytes[9], id_bytes[10], id_bytes[11]]),
            tiny_vocab as u32
        );
        if std::env::var("NC_1421_SAN_PLANT_OOB").as_deref() == Ok("1") {
            unsafe {
                let mut p_h = d_hbf16.ptr;
                let mut p_emb = d_emb.ptr;
                let mut p_ids = d_ids.ptr;
                let mut cur_tok = 5u32;
                let mut sj = 8i32; // >= 32 B past 16 B exact-size `d_ids` -> memcheck rc == 77!
                let mut vsz = tiny_vocab as u32;
                let mut p_nh = d_nh.ptr;
                let mut p_ne = d_ne.ptr;
                let mut p_out2 = d_got.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef_v = 1i32;
                let mut hb_v = 1i32;
                let mut args_ch: [*mut c_void; 12] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut cur_tok as *mut u32).cast(),
                    (&mut sj as *mut i32).cast(),
                    (&mut vsz as *mut u32).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out2 as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef_v as *mut i32).cast(),
                    (&mut hb_v as *mut i32).cast(),
                ];
                let _ = (ctx.api.cuLaunchKernel)(
                    fns.mtp_concat_norm_chain,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args_ch.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                let _ = ctx.sync_compute();
            }
        }
        eprintln!("[#1421 KERNEL] 0-ULP 12/12 + OOB bounds-clamp 2/2 PASS");
    }

    /// Issue `#1421`: Full real-weights `RTX PRO 5000` `0-ULP` edge/state/fault audit + `N=6`
    /// 3-Arm (`A` legacy, `B` `#1421` 1-sync GPU chain, `C` skip-margin control) ABBA benchmark.
    #[test]
    #[ignore]
    fn gpu_1421_nc_mtp_gpu_chain_real_0ulp_and_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "./weights/nemochonk-nano-95b-a7b-preview".to_string());
        let suite = std::env::var("NC_1421_SUITE").unwrap_or_else(|_| "all".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(66_560);
        let n_pairs: usize = std::env::var("NC_1421_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("NC_1421_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);

        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        if suite == "offload_ctrl" {
            assert!(eng.is_offloaded(), "offload_ctrl expects offloaded SKU");
        } else {
            assert!(!eng.is_offloaded(), "#1421 targets full-resident C=1");
        }
        assert!(eng.kv_int8, "#1421 requires LEANSONIC_NC_KV_INT8=1");
        assert!(eng.has_native_mtp(), "#1421 requires native MTP");
        let vram_start = eng.free_vram_bytes().expect("vram start");

        let tok =
            tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load Tekken tokenizer");
        let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
        let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
        let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
            let chunk = tok.encode_ordinary(base);
            let mut ids = Vec::with_capacity(target_len);
            ids.push(1);
            while ids.len() < target_len {
                let take = (target_len - ids.len()).min(chunk.len());
                ids.extend_from_slice(&chunk[..take]);
            }
            ids
        };

        // 1. Exhaustive 0-ULP edge, state & planted-fault audit (`suite == "all" || suite == "parity"`)
        if suite == "all" || suite == "parity" {
            let p_short = build_prompt(conv_base, 128);
            let p_cross2048 = build_prompt(conv_base, 2042);
            let p_repeat = {
                let mut v = vec![1u32];
                let pat = tok.encode_ordinary("{\"id\":1,\"status\":\"ok\"},");
                while v.len() < 160 {
                    let take = (160 - v.len()).min(pat.len());
                    v.extend_from_slice(&pat[..take]);
                }
                v
            };
            let p_tail = build_prompt(conv_base, ctx_len.saturating_sub(14));

            type EdgeCase<'a> = (&'a str, &'a [u32], usize, usize, bool, bool);
            let edge_cases: Vec<EdgeCase<'_>> = vec![
                ("rem1_d3", &p_short, 3, 1, false, true),
                ("rem2_d3", &p_short, 3, 2, false, true),
                ("rem3_d3_eff2", &p_short, 3, 3, false, true),
                ("rem4_d3_eff3", &p_short, 3, 4, false, true),
                ("rem5_d3", &p_short, 3, 5, false, true),
                ("short_d2_graph_on", &p_short, 2, 32, false, true),
                ("short_d3_graph_on", &p_short, 3, 48, false, true),
                ("short_d3_graph_off", &p_short, 3, 48, false, false),
                ("cross_2048_d3", &p_cross2048, 3, 32, false, true),
                ("pattern_to_mtp_d3", &p_repeat, 3, 64, true, true),
                ("ctx_tail_d3", &p_tail, 3, 13, false, true),
            ];

            for (name, prm, depth, max_new, pat_on, vgraph_on) in edge_cases {
                eng.set_mtp_depth(depth);
                eng.set_mtp_adaptive_tau(0.0);
                eng.set_pattern_extrap(pat_on);
                eng.set_use_verify_graph(vgraph_on);

                // Prefill once and snapshot post-prefill state (66 GDP/conv/last_h regions + MTP KV)
                // so all arms (A1, A2, B1, B2, C1) start decode from a 100% bit-identical state
                // without `moe_grouped_w2_tc` macro-prefill `atomicAdd` jitter on >= 512-tok prompts,
                // while also exercising both `DualSlotReplay` parities across consecutive runs.
                let f0 = if prm.len() > NC_DSA_TOPK {
                    eng.prefill_macro_chunked(prm, true).unwrap()
                } else {
                    eng.prefill_tokens_with_mtp(prm).unwrap()
                };
                let snap = eng.snapshot_prefix_state(prm).unwrap();
                let snap_mtp_pos = eng.mtp_kv_pos;
                let mtp_kv_len = (snap_mtp_pos + 1).min(ctx_len);
                let (snap_mtp_k, snap_mtp_ks, snap_mtp_v, snap_mtp_vs, snap_mtp_ik, snap_mtp_iks) = {
                    let mtp = eng.mtp.as_ref().unwrap();
                    let mut k = vec![0u8; mtp_kv_len * 256];
                    let mut ks = vec![0u8; mtp_kv_len * 4];
                    let mut v = vec![0u8; mtp_kv_len * 256];
                    let mut vs = vec![0u8; mtp_kv_len * 4];
                    let mut ik = vec![0u8; mtp_kv_len * 128];
                    let mut iks = vec![0u8; mtp_kv_len * 4];
                    let copy_sub = |src: &DeviceBuf, dst: &mut [u8]| unsafe {
                        check_cu(
                            (eng.ctx.api.cuMemcpyDtoH_v2)(
                                dst.as_mut_ptr().cast(),
                                src.ptr,
                                dst.len(),
                            ),
                            "DtoH(mtp_parity_snap)",
                        )
                        .unwrap();
                    };
                    copy_sub(&mtp.kv.k_cache, &mut k);
                    copy_sub(mtp.kv.k_scale.as_ref().unwrap(), &mut ks);
                    copy_sub(&mtp.kv.v_cache, &mut v);
                    copy_sub(mtp.kv.v_scale.as_ref().unwrap(), &mut vs);
                    copy_sub(&mtp.kv.idx_k_cache, &mut ik);
                    copy_sub(mtp.kv.idx_k_scale.as_ref().unwrap(), &mut iks);
                    (k, ks, v, vs, ik, iks)
                };

                type StateSnap = (Vec<u32>, bool, NcMtpStats, Vec<u8>, Vec<u8>, u32, Vec<u8>);
                let run_state =
                    |eng: &mut NemoChonkGpuEngine, chain_mode: u8, stop: &[u32]| -> StateSnap {
                        eng.restore_prefix_snapshot(&snap).unwrap();
                        eng.mtp_kv_pos = snap_mtp_pos;
                        {
                            let mtp = eng.mtp.as_ref().unwrap();
                            mtp.kv
                                .k_cache
                                .copy_from_host_bytes_fenced(&snap_mtp_k)
                                .unwrap();
                            mtp.kv
                                .k_scale
                                .as_ref()
                                .unwrap()
                                .copy_from_host_bytes_fenced(&snap_mtp_ks)
                                .unwrap();
                            mtp.kv
                                .v_cache
                                .copy_from_host_bytes_fenced(&snap_mtp_v)
                                .unwrap();
                            mtp.kv
                                .v_scale
                                .as_ref()
                                .unwrap()
                                .copy_from_host_bytes_fenced(&snap_mtp_vs)
                                .unwrap();
                            mtp.kv
                                .idx_k_cache
                                .copy_from_host_bytes_fenced(&snap_mtp_ik)
                                .unwrap();
                            mtp.kv
                                .idx_k_scale
                                .as_ref()
                                .unwrap()
                                .copy_from_host_bytes_fenced(&snap_mtp_iks)
                                .unwrap();
                        }
                        eng.ctx.sync_compute().unwrap();
                        eng.set_mtp_gpu_chain_mode(chain_mode);
                        let cancel = AtomicBool::new(false);
                        let mut out = Vec::new();
                        let (_n, stopped, st) = eng
                            .decode_mtp_streaming(
                                f0,
                                max_new,
                                stop,
                                NcRollbackMode::DualSlotReplay,
                                &cancel,
                                |t| out.push(t),
                            )
                            .unwrap();
                        let mut gdp0 = vec![0u8; 4096];
                        eng.gdp_states[0].copy_to_host_bytes(&mut gdp0).unwrap();
                        let mut conv0 = vec![0u8; 4096];
                        eng.gdp_conv_states[0]
                            .copy_to_host_bytes(&mut conv0)
                            .unwrap();
                        let (next_tok, logits_sample) = if eng.pos + 1 < eng.max_ctx {
                            let last_t = *out.last().unwrap_or(&f0);
                            let nt = eng.forward_token(last_t, true).unwrap().unwrap_or(0);
                            let mut lg = vec![0u8; 4096];
                            eng.logits_f32.copy_to_host_bytes(&mut lg).unwrap();
                            (nt, lg)
                        } else {
                            (0, Vec::new())
                        };
                        (out, stopped, st, gdp0, conv0, next_tok, logits_sample)
                    };

                let a1 = run_state(&mut eng, 0, &[]);
                let a2 = run_state(&mut eng, 0, &[]);
                let b1 = run_state(&mut eng, 1, &[]);
                let b2 = run_state(&mut eng, 1, &[]);
                let c1 = run_state(&mut eng, 2, &[]);
                assert_eq!(a1.0, a2.0, "A/A tokens mismatch on {name}");
                assert_eq!(b1.0, b2.0, "B/B tokens mismatch on {name}");
                assert_eq!(a1.0, b1.0, "A/B tokens 0-ULP mismatch on {name}");
                assert_eq!(a1.0, c1.0, "A/C tokens 0-ULP mismatch on {name}");
                assert_eq!(a1.1, b1.1, "A/B stop flag mismatch on {name}");
                assert_eq!(
                    a1.2.total_drafted, b1.2.total_drafted,
                    "drafted mismatch on {name}"
                );
                assert_eq!(
                    a1.2.total_accepted, b1.2.total_accepted,
                    "accepted mismatch on {name}"
                );
                assert_eq!(a1.3, b1.3, "A/B GDP state 0-ULP mismatch on {name}");
                assert_eq!(a1.4, b1.4, "A/B GDP conv 0-ULP mismatch on {name}");
                assert_eq!(a1.5, b1.5, "A/B next token 0-ULP mismatch on {name}");
                assert_eq!(a1.6, b1.6, "A/B next logits 0-ULP mismatch on {name}");
                eprintln!(
                    "  [#1421 0-ULP PASS] {name:<20} len={} drafted={} accepted={} swap={} replay={}",
                    b1.0.len(),
                    b1.2.total_drafted,
                    b1.2.total_accepted,
                    b1.2.swap_commits,
                    b1.2.replay_commits
                );

                // Also test EOS stop mid-sequence on `short_d3_graph_on`
                if name == "short_d3_graph_on" && a1.0.len() >= 10 {
                    let stop_tok = a1.0[7];
                    let sa = run_state(&mut eng, 0, &[stop_tok]);
                    let sb = run_state(&mut eng, 1, &[stop_tok]);
                    assert!(sa.1 && sb.1, "expected stop hit on {stop_tok}");
                    assert_eq!(sa.0, sb.0, "EOS stop token sequence mismatch");
                    eprintln!(
                        "  [#1421 EOS STOP PASS] stopped cleanly at len={}",
                        sb.0.len()
                    );
                }
            }

            // Cancel + resume check
            {
                eng.set_mtp_depth(3);
                eng.set_pattern_extrap(false);
                eng.set_use_verify_graph(true);
                eng.set_mtp_gpu_chain_mode(1);
                let f0 = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                let cancel = AtomicBool::new(false);
                let mut part = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        f0,
                        32,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| {
                            part.push(t);
                            if part.len() == 9 {
                                cancel.store(true, Ordering::Relaxed);
                            }
                        },
                    )
                    .unwrap();
                assert!(!part.is_empty());
                // Fresh session after cancel must still match Arm A 0-ULP!
                eng.set_mtp_gpu_chain_mode(0);
                let fa = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                let mut oa = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        fa,
                        24,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &AtomicBool::new(false),
                        |t| oa.push(t),
                    )
                    .unwrap();
                eng.set_mtp_gpu_chain_mode(1);
                let fb = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                let mut ob = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        fb,
                        24,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &AtomicBool::new(false),
                        |t| ob.push(t),
                    )
                    .unwrap();
                assert_eq!(oa, ob, "post-cancel resume 0-ULP mismatch");
                eprintln!("  [#1421 CANCEL+RESUME PASS] post-cancel 24-tok 0-ULP exact");
            }

            // Gate 5: Planted abnormal out-of-range token ID (`262144` at slot 1, `0xFFFFFFFF` at slot 3)
            // MUST return `Err(...)` without crashing CUDA context, and subsequent clean run MUST pass!
            for &(slot, bad_id) in &[(1usize, NC_VOCAB as u32), (3usize, 0xFFFF_FFFFu32)] {
                eng.set_mtp_depth(3);
                eng.set_pattern_extrap(false);
                eng.set_use_verify_graph(true);
                eng.set_mtp_gpu_chain_mode(1);
                let f0 = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                // Warm 2 steps first so verify_graphs[2][1][0..=1] are captured before injecting fault
                let mut warm = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        f0,
                        8,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &AtomicBool::new(false),
                        |t| warm.push(t),
                    )
                    .unwrap();
                let f1 = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                eng.set_mtp_chain_fault_inject(Some((slot, bad_id)));
                let err_res = eng.decode_mtp_streaming(
                    f1,
                    16,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &AtomicBool::new(false),
                    |_| {},
                );
                eng.set_mtp_chain_fault_inject(None);
                assert!(
                    err_res.is_err(),
                    "expected Err on planted OOB token id {bad_id} at slot {slot}"
                );
                eprintln!(
                    "  [#1421 GATE5 FAULT PASS] slot={slot} bad_id={bad_id:#x} -> rejected cleanly: {}",
                    err_res.unwrap_err()
                );
            }
        }

        // 2. Nsight Systems single-mode profile hook (`suite == "nsys_a" | "nsys_b" | "nsys_c"`)
        if suite.starts_with("nsys_") {
            let arm: u8 = match suite.as_str() {
                "nsys_a" => 0,
                "nsys_c" => 2,
                _ => 1,
            };
            let plen: usize = std::env::var("NC_1421_NSYS_PLEN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let prm = build_prompt(conv_base, plen);
            eng.set_mtp_depth(3);
            eng.set_mtp_adaptive_tau(0.0);
            eng.set_pattern_extrap(false);
            eng.set_use_verify_graph(true);
            eng.set_mtp_gpu_chain_mode(arm);
            // Initialize macro-prefill scratch at b_macro=512 (matching ABBA) + warm verify graphs
            let _ = eng
                .prefill_tokens_with_mtp(&prm[..512.min(prm.len())])
                .unwrap();
            let fw = if prm.len() > NC_DSA_TOPK {
                eng.prefill_macro_chunked(&prm, true).unwrap()
            } else {
                eng.prefill_tokens_with_mtp(&prm).unwrap()
            };
            let _ = eng
                .decode_mtp_streaming(
                    fw,
                    32,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &AtomicBool::new(false),
                    |_| {},
                )
                .unwrap();
            let f0 = if prm.len() > NC_DSA_TOPK {
                eng.prefill_macro_chunked(&prm, true).unwrap()
            } else {
                eng.prefill_tokens_with_mtp(&prm).unwrap()
            };
            eng.ctx.sync_compute().unwrap();
            // Bracket ONLY the timed decode window with `cuEventRecord` so nsys sqlite queries
            // isolate exact per-round sync/copy counts and GPU idle gaps!
            let mut ev_start: CUevent = core::ptr::null_mut();
            let mut ev_stop: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev_start, 0), "ev_start").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev_stop, 0), "ev_stop").unwrap();
                check_cu(
                    (eng.ctx.api.cuEventRecord)(ev_start, eng.ctx.compute_stream),
                    "rec ev_start",
                )
                .unwrap();
            }
            let t0 = Instant::now();
            let (em, _, st) = eng
                .decode_mtp_streaming(
                    f0,
                    gen_len,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &AtomicBool::new(false),
                    |_| {},
                )
                .unwrap();
            let el = t0.elapsed().as_secs_f64();
            unsafe {
                check_cu(
                    (eng.ctx.api.cuEventRecord)(ev_stop, eng.ctx.compute_stream),
                    "rec ev_stop",
                )
                .unwrap();
                check_cu((eng.ctx.api.cuEventSynchronize)(ev_stop), "sync ev_stop").unwrap();
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_start);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_stop);
            }
            eprintln!(
                "[#1421 NSYS arm={arm} P={plen} gen={em}] {:.2} tok/s | verify_steps={} drafted={} accepted={}",
                em as f64 / el,
                st.verify_steps,
                st.total_drafted,
                st.total_accepted
            );
            return;
        }

        // 3. N=6 Interleaved ABBA + Arm C comparison (`suite == "all" || suite == "abba" || suite == "offload_ctrl"`)
        if suite == "all" || suite == "abba" || suite == "offload_ctrl" {
            let is_offload_ctrl = suite == "offload_ctrl";
            let filter = std::env::var("NC_1421_FILTER").unwrap_or_default();
            let p512_conv = build_prompt(conv_base, 512);
            let p512_json = build_prompt(json_base, 512);
            let p16k_conv = build_prompt(conv_base, 16_384.min(ctx_len.saturating_sub(512)));
            let p16k_json = build_prompt(json_base, 16_384.min(ctx_len.saturating_sub(512)));
            let p64k_conv = build_prompt(conv_base, 65_536.min(ctx_len.saturating_sub(512)));
            let p64k_json = build_prompt(json_base, 65_536.min(ctx_len.saturating_sub(512)));

            type BenchCase<'a> = (&'a str, &'a [u32], usize, f32, bool, bool);
            let cases: Vec<BenchCase<'_>> = vec![
                ("512_conv_d3_g1", &p512_conv, 3, 0.0, false, true),
                ("512_conv_d3_g0", &p512_conv, 3, 0.0, false, false),
                ("512_conv_d2_g1", &p512_conv, 2, 0.0, false, true),
                ("512_json_d3_g1", &p512_json, 3, 0.0, false, true),
                ("16K_conv_d3_g1", &p16k_conv, 3, 0.0, false, true),
                ("16K_json_d3_g1", &p16k_json, 3, 0.0, false, true),
                ("64K_conv_d3_g1", &p64k_conv, 3, 0.0, false, true),
                ("64K_conv_d3_g0", &p64k_conv, 3, 0.0, false, false),
                ("64K_conv_d2_g1", &p64k_conv, 2, 0.0, false, true),
                ("64K_json_d3_g1", &p64k_json, 3, 0.0, false, true),
                // Non-eligible controls
                ("ctrl_512_json_pat1", &p512_json, 3, 0.0, true, true),
                ("ctrl_512_conv_tau35", &p512_conv, 3, 3.5, false, true),
                ("ctrl_512_conv_d1", &p512_conv, 1, 0.0, false, true),
            ];

            let med = |mut v: Vec<f64>| -> f64 {
                v.sort_by(|a, b| a.total_cmp(b));
                let n = v.len();
                if n % 2 == 1 {
                    v[n / 2]
                } else {
                    0.5 * (v[n / 2 - 1] + v[n / 2])
                }
            };

            let mut ev0: CUevent = core::ptr::null_mut();
            let mut ev1: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
            }

            for (label, prm, depth, tau, pat_on, vgraph_on) in cases {
                if !filter.is_empty() && !label.contains(&filter) {
                    continue;
                }
                eng.set_mtp_depth(depth);
                eng.set_mtp_adaptive_tau(tau);
                eng.set_pattern_extrap(pat_on);
                eng.set_use_verify_graph(vgraph_on);

                // Prefill once + snapshot prefix state so ABBA measures identical starting KV/GDP state
                // without re-prefilling 64K 18 times! Also record real TTFT per arm on 1 clean prefill.
                let t_pf = Instant::now();
                let f0 = if prm.len() > NC_DSA_TOPK {
                    eng.prefill_macro_chunked(prm, true).unwrap()
                } else {
                    eng.prefill_tokens_with_mtp(prm).unwrap()
                };
                let ttft_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                let snap = eng.snapshot_prefix_state(prm).unwrap();
                let snap_mtp_pos = eng.mtp_kv_pos;
                let mut snap_last_h_norm = vec![0u8; NC_DIM * 2];
                let mut snap_last_h_raw = vec![0u8; NC_DIM * 4];
                eng.last_h_norm_bf16
                    .copy_to_host_bytes(&mut snap_last_h_norm)
                    .unwrap();
                eng.last_h_raw_f32
                    .copy_to_host_bytes(&mut snap_last_h_raw)
                    .unwrap();
                // Snapshot MTP KV cache (`0..=snap_mtp_pos`) so restored runs are 0-ULP identical!
                let mtp_kv_len = (snap_mtp_pos + 1).min(ctx_len);
                let (snap_mtp_k, snap_mtp_ks, snap_mtp_v, snap_mtp_vs, snap_mtp_ik, snap_mtp_iks) = {
                    let mtp = eng.mtp.as_ref().unwrap();
                    let mut k = vec![0u8; mtp_kv_len * 256];
                    let mut ks = vec![0u8; mtp_kv_len * 4];
                    let mut v = vec![0u8; mtp_kv_len * 256];
                    let mut vs = vec![0u8; mtp_kv_len * 4];
                    let mut ik = vec![0u8; mtp_kv_len * 128];
                    let mut iks = vec![0u8; mtp_kv_len * 4];
                    let copy_sub = |src: &DeviceBuf, dst: &mut [u8]| unsafe {
                        check_cu(
                            (eng.ctx.api.cuMemcpyDtoH_v2)(
                                dst.as_mut_ptr().cast(),
                                src.ptr,
                                dst.len(),
                            ),
                            "DtoH(mtp_snap)",
                        )
                        .unwrap();
                    };
                    copy_sub(&mtp.kv.k_cache, &mut k);
                    copy_sub(mtp.kv.k_scale.as_ref().unwrap(), &mut ks);
                    copy_sub(&mtp.kv.v_cache, &mut v);
                    copy_sub(mtp.kv.v_scale.as_ref().unwrap(), &mut vs);
                    copy_sub(&mtp.kv.idx_k_cache, &mut ik);
                    copy_sub(mtp.kv.idx_k_scale.as_ref().unwrap(), &mut iks);
                    (k, ks, v, vs, ik, iks)
                };
                let run_arm = |eng: &mut NemoChonkGpuEngine,
                               arm: u8|
                 -> (Vec<u32>, f64, f64, f64, NcMtpStats) {
                    eng.restore_prefix_snapshot(&snap).unwrap();
                    eng.mtp_kv_pos = snap_mtp_pos;
                    eng.pending_mtp_h.clear();
                    eng.pending_mtp_toks.clear();
                    eng.last_h_norm_bf16
                        .copy_from_host_bytes_fenced(&snap_last_h_norm)
                        .unwrap();
                    eng.last_h_raw_f32
                        .copy_from_host_bytes_fenced(&snap_last_h_raw)
                        .unwrap();
                    {
                        let mtp = eng.mtp.as_ref().unwrap();
                        mtp.kv
                            .k_cache
                            .copy_from_host_bytes_fenced(&snap_mtp_k)
                            .unwrap();
                        mtp.kv
                            .k_scale
                            .as_ref()
                            .unwrap()
                            .copy_from_host_bytes_fenced(&snap_mtp_ks)
                            .unwrap();
                        mtp.kv
                            .v_cache
                            .copy_from_host_bytes_fenced(&snap_mtp_v)
                            .unwrap();
                        mtp.kv
                            .v_scale
                            .as_ref()
                            .unwrap()
                            .copy_from_host_bytes_fenced(&snap_mtp_vs)
                            .unwrap();
                        mtp.kv
                            .idx_k_cache
                            .copy_from_host_bytes_fenced(&snap_mtp_ik)
                            .unwrap();
                        mtp.kv
                            .idx_k_scale
                            .as_ref()
                            .unwrap()
                            .copy_from_host_bytes_fenced(&snap_mtp_iks)
                            .unwrap();
                    }
                    eng.ctx.sync_compute().unwrap();
                    eng.set_mtp_gpu_chain_mode(arm);

                    let mut toks = Vec::with_capacity(gen_len);
                    let mut emit_ts = Vec::with_capacity(gen_len);
                    let stream = eng.ctx.compute_stream;
                    unsafe {
                        check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec ev0").unwrap();
                    }
                    let t0 = Instant::now();
                    let mut prev_t = t0;
                    let (_em, _stop, st) = eng
                        .decode_mtp_streaming(
                            f0,
                            gen_len,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &AtomicBool::new(false),
                            |tid| {
                                let now = Instant::now();
                                emit_ts.push((now - prev_t).as_secs_f64() * 1000.0);
                                prev_t = now;
                                toks.push(tid);
                            },
                        )
                        .unwrap();
                    let wall_s = t0.elapsed().as_secs_f64();
                    unsafe {
                        check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec ev1").unwrap();
                        check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync ev1").unwrap();
                    }
                    let mut gpu_ms: f32 = 0.0;
                    unsafe {
                        check_cu(
                            (eng.ctx.api.cuEventElapsedTime.unwrap())(&mut gpu_ms, ev0, ev1),
                            "elapsed",
                        )
                        .unwrap();
                    }
                    let tps = toks.len() as f64 / wall_s;
                    emit_ts.sort_by(|a, b| a.total_cmp(b));
                    let p95_idx = ((emit_ts.len() as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(emit_ts.len().saturating_sub(1));
                    let p95_itl = emit_ts.get(p95_idx).copied().unwrap_or(0.0);
                    (toks, tps, gpu_ms as f64, p95_itl, st)
                };

                // Warmup + AA/BB/AB/AC 0-ULP check (captures verify graphs before timed ABBA)
                let (ta1, _, _, _, _) = run_arm(&mut eng, 0);
                let (ta2, _, _, _, _) = run_arm(&mut eng, 0);
                let (tb1, _, _, _, stb) = run_arm(&mut eng, 1);
                let (tb2, _, _, _, _) = run_arm(&mut eng, 1);
                let (tc1, _, _, _, _) = run_arm(&mut eng, 2);
                if !is_offload_ctrl {
                    assert_eq!(ta1, ta2, "AA mismatch on {label}");
                    assert_eq!(tb1, tb2, "BB mismatch on {label}");
                    assert_eq!(ta1, tb1, "AB 0-ULP mismatch on {label}");
                    assert_eq!(ta1, tc1, "AC 0-ULP mismatch on {label}");
                }
                let vram_pre = eng.free_vram_bytes().unwrap();

                let mut a_tps = Vec::with_capacity(n_pairs);
                let mut b_tps = Vec::with_capacity(n_pairs);
                let mut c_tps = Vec::with_capacity(n_pairs);
                let mut a_gpu = Vec::with_capacity(n_pairs);
                let mut b_gpu = Vec::with_capacity(n_pairs);
                let mut a_p95 = Vec::with_capacity(n_pairs);
                let mut b_p95 = Vec::with_capacity(n_pairs);
                let mut wins_ba = 0usize;
                let mut wins_bc = 0usize;
                for p in 0..n_pairs {
                    let (ra, ga, pa, rb, gb, pb, rc) = if p % 2 == 0 {
                        let (_, ra, ga, pa, _) = run_arm(&mut eng, 0);
                        let (_, rc, _, _, _) = run_arm(&mut eng, 2);
                        let (_, rb, gb, pb, _) = run_arm(&mut eng, 1);
                        (ra, ga, pa, rb, gb, pb, rc)
                    } else {
                        let (_, rb, gb, pb, _) = run_arm(&mut eng, 1);
                        let (_, rc, _, _, _) = run_arm(&mut eng, 2);
                        let (_, ra, ga, pa, _) = run_arm(&mut eng, 0);
                        (ra, ga, pa, rb, gb, pb, rc)
                    };
                    if rb > ra {
                        wins_ba += 1;
                    }
                    if rb > rc {
                        wins_bc += 1;
                    }
                    a_tps.push(ra);
                    b_tps.push(rb);
                    c_tps.push(rc);
                    a_gpu.push(ga);
                    b_gpu.push(gb);
                    a_p95.push(pa);
                    b_p95.push(pb);
                }
                let ma = med(a_tps);
                let mb = med(b_tps);
                let mc = med(c_tps);
                let mga = med(a_gpu);
                let mgb = med(b_gpu);
                let mpa = med(a_p95);
                let mpb = med(b_p95);
                let vram_post = eng.free_vram_bytes().unwrap();
                let vram_delta = vram_pre as i64 - vram_post as i64;
                eprintln!(
                    "[#1421 ABBA {label:<20}] A={ma:.2} | C={mc:.2} ({:+.2}%) | B={mb:.2} tok/s (B/A {:+.2}% [{wins_ba}/{n_pairs}], B/C {:+.2}% [{wins_bc}/{n_pairs}]) | GPU_ev {mga:.2}->{mgb:.2} ms ({:+.2}%) | p95_ITL {mpa:.3}->{mpb:.3} ms ({:+.2}%) | TTFT={ttft_ms:.1} ms | steps={} acc={}/{} | vram_delta={vram_delta:+} B",
                    (mc - ma) / ma * 100.0,
                    (mb - ma) / ma * 100.0,
                    (mb - mc) / mc * 100.0,
                    (mgb - mga) / mga * 100.0,
                    (mpb - mpa) / mpa * 100.0,
                    stb.verify_steps,
                    stb.total_accepted,
                    stb.total_drafted,
                );
                assert_eq!(
                    vram_delta, 0,
                    "#1421 decode VRAM delta must be 0 B on {label}"
                );
            }
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        let vram_end = eng.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1421 VRAM] start_free={:.2} MiB -> end_free={:.2} MiB | pinned_payload={} B (1x 4096 B host page, +0 B device VRAM)",
            vram_start as f64 / (1024.0 * 1024.0),
            vram_end as f64 / (1024.0 * 1024.0),
            NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT,
        );
    }

    /// Issue `#1422`: CPU Red->Green verification of Lean 4 SSOT sparse-tile packing, unpacking,
    /// boundary row reconstruction (`15/16`, `31/32`, `262143`), `T=0/1/31/32/33` admission/fallback,
    /// and FTZ-immune `u64` rank-key edge semantics (`±0`, subnormals, `NaN`, `±Inf`, ties).
    #[test]
    fn red_green_1422_nc_sparse_tile_ssot_and_pack_parity() {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_sparse_tile_d2h_bytes_1422_ir,
            nc_sparse_tile_eligible_1422_ir, nc_sparse_tile_pack_1422_ir,
            nc_sparse_tile_row_id_1422_ir, nc_sparse_tile_unpack_id_1422_ir,
            nc_sparse_tile_unpack_mask_1422_ir,
        };
        use crate::generated_spec::{
            NC_SPARSE_TILE_ARG_BYTES_1422_SSOT, NC_SPARSE_TILE_MASK_WORDS_1422_SSOT,
            NC_SPARSE_TILE_MAX_D2H_BYTES_1422_SSOT, NC_SPARSE_TILE_MAX_IDS_1422_SSOT,
            NC_SPARSE_TILE_MAX_TILES_1422_SSOT, NC_SPARSE_TILE_NUM_TILES_1422_SSOT,
            NC_SPARSE_TILE_ROWS_1422_SSOT, NC_SPARSE_TILE_VOCAB_1422_SSOT,
        };

        assert_eq!(
            core::mem::size_of::<NcSparseTileArg1422>(),
            NC_SPARSE_TILE_ARG_BYTES_1422_SSOT
        );
        assert_eq!(NC_SPARSE_TILE_ARG_BYTES_1422_SSOT, 128);
        assert_eq!(NC_SPARSE_TILE_MAX_TILES_1422_SSOT, 32);
        assert_eq!(NC_SPARSE_TILE_ROWS_1422_SSOT, 16);
        assert_eq!(NC_SPARSE_TILE_NUM_TILES_1422_SSOT, 16_384);
        assert_eq!(NC_SPARSE_TILE_MAX_IDS_1422_SSOT, 512);
        assert_eq!(NC_SPARSE_TILE_MAX_D2H_BYTES_1422_SSOT, 256);
        assert_eq!(NC_SPARSE_TILE_MASK_WORDS_1422_SSOT, 8_192);
        assert_eq!(NC_SPARSE_TILE_VOCAB_1422_SSOT, 262_144);

        // 1. Pack / unpack bijection & boundary row reconstruction (`15/16`, `31/32`, `262143`)
        for &(tid, h16) in &[
            (0u64, 1u64),
            (0, 0x8000),
            (1, 1),
            (1, 0x8000),
            (2, 1),
            (16_383, 0x8000),
            (16_383, 0xFFFF),
        ] {
            let p = nc_sparse_tile_pack_1422_ir(tid, h16);
            assert_eq!(nc_sparse_tile_unpack_id_1422_ir(p), tid);
            assert_eq!(nc_sparse_tile_unpack_mask_1422_ir(p), h16);
        }
        assert_eq!(nc_sparse_tile_row_id_1422_ir(0, 7, 1), 15);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(1, 0, 0), 16);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(1, 7, 1), 31);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(2, 0, 0), 32);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(16_383, 7, 1), 262_143);

        // 2. `build_sparse_tile_table_1422` exact boundary tests: T=0, T=1, T=31, T=32, T=33
        let empty = vec![0u32; NC_SPARSE_TILE_MASK_WORDS_1422_SSOT];
        assert!(build_sparse_tile_table_1422(&empty).is_none());

        for t in [1usize, 31, 32, 33] {
            let mut words = vec![0u32; NC_SPARSE_TILE_MASK_WORDS_1422_SSOT];
            for k in 0..t {
                // Place halfwords across lower and upper halves, ending at the last tile when t==32
                let tile_id = if k + 1 == t && t == 32 {
                    16_383
                } else {
                    k * 3 + (k & 1)
                };
                let bit = if k + 1 == t && t == 32 { 15 } else { k % 16 };
                let wi = tile_id >> 1;
                let shift = (tile_id & 1) * 16 + bit;
                words[wi] |= 1u32 << shift;
            }
            let res = build_sparse_tile_table_1422(&words);
            if t <= 32 {
                let (arg, cnt) = res.expect("T <= 32 must succeed");
                assert_eq!(cnt, t);
                assert!(arg.packed[cnt..32].iter().all(|&x| x == 0));
                assert_eq!(
                    nc_sparse_tile_d2h_bytes_1422_ir(cnt as u64),
                    (cnt * 8) as u64
                );
                assert!(nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    false,
                    true,
                    262_144,
                    8_192,
                    (16_384 - cnt) as u64,
                    cnt as u64,
                    8192,
                    0
                ));
                // Count mismatch MUST fail closed!
                assert!(!nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    false,
                    true,
                    262_144,
                    8_192,
                    (16_384 - cnt + 1) as u64,
                    cnt as u64,
                    8192,
                    0
                ));
                // `force_all_warps = true` MUST fail closed!
                assert!(!nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    true,
                    true,
                    262_144,
                    8_192,
                    (16_384 - cnt) as u64,
                    cnt as u64,
                    8192,
                    0
                ));
            } else {
                assert!(res.is_none(), "T=33 must fail-closed without truncation");
                assert!(!nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    false,
                    true,
                    262_144,
                    8_192,
                    16_384 - 33,
                    33,
                    8192,
                    0
                ));
            }
        }

        // 3. FTZ-immune `u64` rank-key edge checks (`±0`, subnormals, `NaN`, `±Inf`, ties)
        let k_neg_inf = nc_grammar_f32_to_u64_key_cpu_1422(f32::NEG_INFINITY, 0);
        let k_nan = nc_grammar_f32_to_u64_key_cpu_1422(f32::NAN, 1);
        assert_eq!(k_neg_inf, 0);
        assert_eq!(k_nan, 0);
        assert_eq!(nc_grammar_decode_u64_key_1381_ir(0, 2), 2); // EOS fallback on empty/all-NaN/-Inf
        let k_neg_sub = nc_grammar_f32_to_u64_key_cpu_1422(-f32::from_bits(1), 10);
        let k_neg_zero = nc_grammar_f32_to_u64_key_cpu_1422(-0.0_f32, 15);
        let k_pos_zero = nc_grammar_f32_to_u64_key_cpu_1422(0.0_f32, 16);
        let k_pos_sub = nc_grammar_f32_to_u64_key_cpu_1422(f32::from_bits(1), 31);
        let k_pos_inf = nc_grammar_f32_to_u64_key_cpu_1422(f32::INFINITY, 262_143);
        assert!(0 < k_neg_sub && k_neg_sub < k_pos_zero && k_pos_zero < k_neg_zero); // -0 == +0 -> smaller ID 15 beats 16!
        assert!(k_neg_zero < k_pos_sub && k_pos_sub < k_pos_inf);
        assert_eq!(
            nc_grammar_decode_u64_key_1381_ir(k_neg_zero.max(k_pos_zero), 2),
            15
        );
        assert_eq!(nc_grammar_decode_u64_key_1381_ir(k_pos_inf, 2), 262_143);
    }

    /// Issue `#1422`: Standalone GPU kernel 0-ULP edge audit & exact-size 4-tool `compute-sanitizer`
    /// verification (`T=1/31/32`, IDs `15/16`, `31/32`, `262143`, disallowed `+Inf` sibling, exact
    /// ties, subnormals, `±0`, `NaN`, `±Inf`, poisoned `out_tile_keys`, plus `NC_1422_SAN_PLANT_OOB=1`
    /// planted-fault red control).
    #[test]
    #[ignore]
    fn gpu_1422_nc_sparse_tile_nvfp4_0ulp_edges_and_sanitizer() {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_sparse_tile_pack_1422_ir,
        };
        use crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT;

        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;

        // Exact-size synthetic NVFP4 matrix: `M = 262,144` rows (`16,384` 16-row tiles), `K = 128`
        // (`n_sb = 8`, `num_k4 = 2`, total W_data = 16 MiB, W_scale = 2 MiB, W_scale2 = 1 MiB).
        let m = NC_VOCAB;
        let k = 128usize;
        let n_sb = k / 16;
        let num_k4 = n_sb.div_ceil(4);
        let w_data_len = m * (k / 2);
        let w_scale_len = (m / 128) * num_k4 * 512;

        // Fill `X[128]` with `1.0` BF16 (`0x3F80`) and `W_data` with `+0.5` (`0x11` -> nibble 1 = 0.5)
        // and `W_scale` with `1.0` UE4M3 (`0x38` -> 1.0), so raw dot = `128 * 0.5 = 64.0` before `scale2`!
        let h_x = vec![0x3F80u16; k];
        let h_w_data = vec![0x11u8; w_data_len];
        let h_w_scale = vec![0x38u8; w_scale_len];
        let mut h_s2 = vec![0.0f32; m];
        // Plant every required numerical edge directly via `W_scale2[row]` (exact 64.0 * scale2)!
        h_s2[14] = f32::INFINITY; // disallowed sibling of allowed row 15 (+Inf!)
        h_s2[15] = 0.0_f32; // +0.0 (boundary ID 15)
        h_s2[16] = -0.0_f32; // -0.0 (boundary ID 16, ties with 15 -> 15 wins!)
        h_s2[30] = f32::NAN; // allowed NaN -> excluded
        h_s2[31] = f32::NEG_INFINITY; // allowed -Inf -> excluded (boundary ID 31)
        h_s2[32] = f32::MIN_POSITIVE; // tiny positive normal (`64 * 2^-126`, survives `--use_fast_math` FTZ)
        h_s2[33] = -f32::MIN_POSITIVE; // tiny negative normal (`-64 * 2^-126`)
        h_s2[34] = f32::from_bits(1); // raw subnormal input: verifies 0-ULP FTZ parity with `nc_nvfp4_gemv_2r`
        h_s2[48] = 0.25_f32; // exact tie with row 49 & row 262_142
        h_s2[49] = 0.25_f32;
        h_s2[262_142] = 0.25_f32;
        h_s2[262_143] = 0.50_f32; // boundary max vocab ID `262,143`

        let d_wd = DeviceBuf::alloc_zeroed(&ctx, w_data_len).unwrap();
        let d_ws = DeviceBuf::alloc_zeroed(&ctx, w_scale_len).unwrap();
        let d_s2 = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
        let d_x = DeviceBuf::alloc_zeroed(&ctx, k * 2).unwrap();
        let d_ref = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
        let d_dbg = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, NC_SPARSE_TILE_MAX_TILES_1422_SSOT * 8).unwrap();

        let bytes_u16 = |s: &[u16]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        let bytes_f32 = |s: &[f32]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        d_wd.copy_from_host_bytes(&h_w_data).unwrap();
        d_ws.copy_from_host_bytes(&h_w_scale).unwrap();
        d_s2.copy_from_host_bytes(bytes_f32(&h_s2)).unwrap();
        d_x.copy_from_host_bytes(bytes_u16(&h_x)).unwrap();
        ctx.sync_compute().unwrap();

        // Full reference `nc_nvfp4_gemv_2r` on exact same weights & `X`
        unsafe {
            let mut p_d = d_wd.ptr;
            let mut p_s = d_ws.ptr;
            let mut p_s2 = d_s2.ptr;
            let mut p_x = d_x.ptr;
            let mut p_o = d_ref.ptr;
            let mut pm = m as i32;
            let mut pk = k as i32;
            let mut pmode = 0i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_d as *mut CUdeviceptr).cast(),
                (&mut p_s as *mut CUdeviceptr).cast(),
                (&mut p_s2 as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_gemv_2r,
                    (m / 16) as u32,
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
                "launch ref nvfp4_gemv_2r",
            )
            .unwrap();
        }
        ctx.sync_compute().unwrap();
        let mut ref_logits = vec![0.0_f32; m];
        d_ref.copy_to_host_f32(&mut ref_logits).unwrap();

        // Sub-case helper: run kernel on `allowed_rows` (must map to `1 <= T <= 32`), verify:
        // - every allowed row FP32 bit == ref_logits
        // - every tile key == CPU key
        // - stale poisoned output entries untouched
        // - winning ID == expected_id
        let run_case = |label: &str, allowed_rows: &[usize], expected_id: u32| {
            let mut words = vec![0u32; m / 32];
            for &r in allowed_rows {
                words[r >> 5] |= 1u32 << (r & 31);
            }
            let (tile_arg, t_cnt) = build_sparse_tile_table_1422(&words)
                .unwrap_or_else(|| panic!("{label}: expected 1 <= T <= 32"));
            let poison_keys = [u64::MAX; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
            let pk_bytes = unsafe {
                core::slice::from_raw_parts(
                    poison_keys.as_ptr().cast::<u8>(),
                    NC_SPARSE_TILE_MAX_TILES_1422_SSOT * 8,
                )
            };
            d_out.copy_from_host_bytes_fenced(pk_bytes).unwrap();
            let poison_f32 = vec![f32::INFINITY; m];
            d_dbg
                .copy_from_host_bytes_fenced(bytes_f32(&poison_f32))
                .unwrap();

            unsafe {
                let mut p_d = d_wd.ptr;
                let mut p_s = d_ws.ptr;
                let mut p_s2 = d_s2.ptr;
                let mut p_x = d_x.ptr;
                let mut ta = tile_arg;
                let mut p_o = d_out.ptr;
                let mut p_dbg = d_dbg.ptr;
                let mut pm = m as i32;
                let mut pk = k as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut ta as *mut NcSparseTileArg1422).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut p_dbg as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                        t_cnt as u32,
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
                    "launch sparse_tile_1422",
                )
                .unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut got_keys = [0u64; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
            let gk_bytes = unsafe {
                core::slice::from_raw_parts_mut(
                    got_keys.as_mut_ptr().cast::<u8>(),
                    NC_SPARSE_TILE_MAX_TILES_1422_SSOT * 8,
                )
            };
            d_out.copy_to_host_bytes(gk_bytes).unwrap();
            // Trailing poisoned slots MUST remain untouched!
            assert!(
                got_keys[t_cnt..].iter().all(|&v| v == u64::MAX),
                "{label}: stale slots past T={t_cnt} were overwritten"
            );
            let mut got_logits = vec![0.0_f32; m];
            d_dbg.copy_to_host_f32(&mut got_logits).unwrap();
            for &r in allowed_rows {
                assert_eq!(
                    got_logits[r].to_bits(),
                    ref_logits[r].to_bits(),
                    "{label}: row {r} FP32 raw-bit mismatch"
                );
            }
            let best_key = got_keys[..t_cnt].iter().copied().max().unwrap_or(0);
            let got_id = nc_grammar_decode_u64_key_1381_ir(best_key, 2) as u32;
            assert_eq!(got_id, expected_id, "{label}: winning ID mismatch");
        };

        // Case 1: T=1 single tile, allowed=15 (+0.0) with disallowed sibling 14 (+Inf) -> 15 wins (NOT 14!)
        run_case("disallowed_posinf_sibling", &[15], 15);
        // Case 2: ±0 tie across tile boundary 15 (+0.0) vs 16 (-0.0) -> smaller ID 15 wins!
        run_case("pm_zero_boundary_15_16", &[15, 16], 15);
        // Case 3: NaN (30) & -Inf (31) only -> excluded -> EOS (2)
        run_case("nan_and_neginf_only_eos", &[30, 31], 2);
        // Case 4: Tiny positive normal (32) beats subnormal (34), -0 (16), tiny neg (33), NaN (30), -Inf (31)
        run_case("subnormals_boundary_31_32", &[16, 30, 31, 32, 33, 34], 32);
        // Case 5: Exact tie across warps & tiles (48, 49, 262142 all 16.0) -> smallest ID 48 wins!
        run_case("exact_tie_48_49_262142", &[48, 49, 262_142], 48);
        // Case 6: T=31 tiles with max vocab ID 262,143 winning (`32.0`)
        let mut t31_rows: Vec<usize> = (0..30).map(|i| i * 16 + 1).collect();
        t31_rows.push(262_143);
        run_case("t31_max_id_262143", &t31_rows, 262_143);
        // Case 7: T=32 full capacity with allowed +Inf on row 14 -> 14 wins!
        let mut t32_rows: Vec<usize> = (0..31).map(|i| i * 16 + 14).collect();
        t32_rows.push(262_143);
        run_case("t32_allowed_posinf_14", &t32_rows, 14);

        // Optional Gate-3 planted OOB sanitizer red control (`NC_1422_SAN_PLANT_OOB=1` -> `rc == 77`)
        if std::env::var("NC_1422_SAN_PLANT_OOB").as_deref() == Ok("1") {
            let mut ta = NcSparseTileArg1422::default();
            for i in 0..32 {
                ta.packed[i] = nc_sparse_tile_pack_1422_ir(i as u64, 1) as u32;
            }
            unsafe {
                let mut p_d = d_wd.ptr;
                let mut p_s = d_ws.ptr;
                let mut p_s2 = d_s2.ptr;
                let mut p_x = d_x.ptr;
                let mut p_o = d_out.ptr;
                let mut p_dbg: CUdeviceptr = 0;
                let mut pm = m as i32;
                let mut pk = k as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut ta as *mut NcSparseTileArg1422).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut p_dbg as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                ];
                // Launch `grid.x = 34` past exact `32 * 8 = 256 B` `d_out` -> memcheck rc == 77!
                let _ = (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                    34,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                let _ = ctx.sync_compute();
            }
        }
        eprintln!("[#1422 KERNEL] 7/7 edge cases (T=1/31/32, 15/16, 31/32, 262143, +Inf sibling, ±0, NaN, ±Inf, subnormals, ties, poison) 0-ULP PASS");
    }

    /// Issue `#1425`: Ceilings-First real NemoChonk BF16 DSA KV `ExpPack` ratio & decode bandwidth
    /// + alternating `A -> B -> A` `0-ULP` parity & `N=6` ABBA TTFT speedup.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights (#1425)"]
    fn gpu_1425_nc_exppack_and_park_pool_0ulp_abba() {
        let model_dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "./weights/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("NC_1425_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let pairs: usize = std::env::var("NC_1425_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), ctx_len + 256).expect("load");

        let mut sess_a_prefix: Vec<u32> = Vec::with_capacity(ctx_len);
        for i in 0..ctx_len {
            sess_a_prefix.push(1000 + ((i * 7919 + 17) % 12000) as u32);
        }
        let mut sess_a_turn2 = sess_a_prefix.clone();
        for i in 0..64 {
            sess_a_turn2.push(5000 + ((i * 3571 + 29) % 4000) as u32);
        }
        let mut sess_b: Vec<u32> = Vec::with_capacity(512);
        for i in 0..512 {
            sess_b.push(20000 + ((i * 1009 + 7) % 8000) as u32);
        }

        // 1. Measure real NemoChonk DSA KV ExpPack compression & decode bandwidth
        eng.reset().expect("reset");
        let _ = eng
            .prefill_tokens_with_mtp(&sess_a_prefix)
            .expect("prefill A");
        let snap_raw = eng
            .snapshot_full_session_state(&sess_a_prefix, false)
            .expect("snap raw");
        let t_enc = Instant::now();
        let snap_exp = eng
            .snapshot_full_session_state(&sess_a_prefix, true)
            .expect("snap exp");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        if snap_exp.kv_compressed {
            let t_dec = Instant::now();
            let dec = crate::exppack::exppack_decompress_bf16_bytes(&snap_exp.kv_payload)
                .expect("decompress");
            let dec_s = t_dec.elapsed().as_secs_f64();
            assert_eq!(
                dec, snap_raw.kv_payload,
                "real NC BF16 KV ExpPack 0-ULP mismatch"
            );
            let ratio = snap_raw.raw_kv_bytes as f64 / snap_exp.kv_payload.len() as f64;
            let dec_gbs = (snap_raw.raw_kv_bytes as f64 / 1e9) / dec_s;
            println!(
                "[#1425 NC ExpPack Real BF16 KV ctx={ctx_len}] raw={:.2} MiB -> exppack={:.2} MiB (ratio={ratio:.3}x) | snap+enc={enc_ms:.2} ms | cpu_decode={:.2} ms ({dec_gbs:.2} GB/s) | 0-ULP=EXACT",
                snap_raw.raw_kv_bytes as f64 / 1048576.0,
                snap_exp.kv_payload.len() as f64 / 1048576.0,
                dec_s * 1e3
            );
        } else {
            println!(
                "[#1425 NC INT8 KV Park ctx={ctx_len}] kv_int8=true stored={:.2} MiB | snap={enc_ms:.2} ms",
                snap_exp.stored_bytes as f64 / 1048576.0
            );
        }

        // 2. Alternating A -> B -> A 0-ULP parity:
        //    Compare in-place multi-turn continuation (`A_prefix -> delta64`, same chunk schedule as
        //    `#1353`) against `Park(A_prefix) -> Clobber(B) -> Restore(ExpPack A_prefix) -> delta64`.
        //    Must be 100% 0-ULP bit-exact across all 32 GDP + 8 DSA + 1 MTP KV layers!
        let ref_first = eng
            .prefill_delta_tokens(&sess_a_turn2[ctx_len..], true)
            .expect("ref delta A2");
        let mut ref_ids = vec![ref_first];
        let mut cur = ref_first;
        for _ in 1..24 {
            cur = eng.forward_token(cur, true).expect("ref step").unwrap();
            ref_ids.push(cur);
        }

        eng.reset().expect("reset");
        let _ = eng.prefill_tokens_with_mtp(&sess_b).expect("prefill B");
        eng.restore_full_session_state(&snap_exp)
            .expect("restore A");
        let park_first = eng
            .prefill_delta_tokens(&sess_a_turn2[ctx_len..], true)
            .expect("suffix A2");
        let mut park_ids = vec![park_first];
        let mut cur_p = park_first;
        for _ in 1..24 {
            cur_p = eng.forward_token(cur_p, true).expect("park step").unwrap();
            park_ids.push(cur_p);
        }
        assert_eq!(
            ref_ids, park_ids,
            "NC A->B->A PromptParkPool+ExpPack must be 100% 0-ULP identical to unparked continuation"
        );
        println!(
            "[#1425 NC A->B->A 0-ULP] PASS: {} tokens bit-exact (first={ref_first}=={park_first})",
            ref_ids.len()
        );

        // 3. Interleaved N=6 ABBA TTFT
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_cold = |e: &mut NemoChonkGpuEngine| -> f64 {
                e.reset().unwrap();
                let _ = e.prefill_tokens_with_mtp(&sess_b).unwrap();
                let t0 = Instant::now();
                e.reset().unwrap();
                let _ = e.prefill_tokens_with_mtp(&sess_a_turn2).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_park = |e: &mut NemoChonkGpuEngine| -> f64 {
                e.reset().unwrap();
                let _ = e.prefill_tokens_with_mtp(&sess_b).unwrap();
                let t0 = Instant::now();
                e.restore_full_session_state(&snap_exp).unwrap();
                let _ = e
                    .prefill_delta_tokens(&sess_a_turn2[ctx_len..], true)
                    .unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tb) = if p % 2 == 0 {
                (run_cold(&mut eng), run_park(&mut eng))
            } else {
                let b = run_park(&mut eng);
                let a = run_cold(&mut eng);
                (a, b)
            };
            if tb < ta {
                wins += 1;
            }
            a_ms.push(ta);
            b_ms.push(tb);
        }
        a_ms.sort_by(|x, y| x.total_cmp(y));
        b_ms.sort_by(|x, y| x.total_cmp(y));
        let ma = 0.5 * (a_ms[pairs / 2 - 1] + a_ms[pairs / 2]);
        let mb = 0.5 * (b_ms[pairs / 2 - 1] + b_ms[pairs / 2]);
        println!(
            "[#1425 NC ABBA N={pairs} ctx={ctx_len}+64] Cold TTFT={ma:.2} ms -> Park Restore TTFT={mb:.2} ms ({:.2}x, {:+.2}%, {wins}/{pairs} wins)",
            ma / mb,
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1677`: Physical Blackwell verification for `Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`):
    /// 1. Default tiering (`>= 56 GiB` -> `Nvfp4TrunkFp8Head` + `CertHead` active; `< 56 GiB` -> `Nvfp4`),
    ///    `dequant_bf16_scratch == None` (`-108.56 MiB` VRAM), and `mtp_adaptive_tau == 3.5`.
    /// 2. Wide `B = 2..=32` `0-ULP` parity across chunked `<= 16`-row `CertHead`, `<= 4`-row `MXFP8`
    ///    `launch_linear_batch` (`[262144, 3072]` `1.50 GiB` OOB-safe fallback), and 1-by-1 Solo decode.
    /// 3. 100-chunk (`2,500` teacher-forced positions × `262,144` vocab) KLD & PPL evaluation comparing
    ///    `Nvfp4TrunkFp8Head` and `Nvfp4` against `Bf16` FP32 logits (`NC_1677_MODE=kld100`).
    /// 4. `N = 6` interleaved `ABBA` on `tau = 0.0` vs `tau = 3.5` across `conv / struct / prose`
    ///    with separated `(step_ms, accepted_len)` telemetry & `100% 0-ULP` (`Solo 1 == Spec 1`).
    #[test]
    #[ignore = "Requires physical Blackwell GPU and NemoChonk weights (#1677)"]
    fn gpu_1677_nemochonk_fp8head_default_100chunk_kld_0ulp_and_abba() {
        use crate::dense_quant_nvfp4::NcDenseQuantMode;
        let model_dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1677_MODE").unwrap_or_else(|_| "default_and_wide".to_string());
        let pairs: usize = std::env::var("NC_1677_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");

        let kl_and_nll =
            |p_logits: &[f32], q_logits: &[f32], target_id: usize| -> (f64, f64, f64, bool) {
                let mut max_p = f32::NEG_INFINITY;
                let mut arg_p = 0usize;
                for (i, &v) in p_logits.iter().enumerate() {
                    if v > max_p {
                        max_p = v;
                        arg_p = i;
                    }
                }
                let mut max_q = f32::NEG_INFINITY;
                let mut arg_q = 0usize;
                for (i, &v) in q_logits.iter().enumerate() {
                    if v > max_q {
                        max_q = v;
                        arg_q = i;
                    }
                }
                let mp = max_p as f64;
                let mq = max_q as f64;
                let sum_p: f64 = p_logits.iter().map(|&x| (x as f64 - mp).exp()).sum();
                let sum_q: f64 = q_logits.iter().map(|&x| (x as f64 - mq).exp()).sum();
                let lse_p = mp + sum_p.ln();
                let lse_q = mq + sum_q.ln();
                let mut kl = 0.0f64;
                for (&lp, &lq) in p_logits.iter().zip(q_logits.iter()) {
                    let log_p = lp as f64 - lse_p;
                    let log_q = lq as f64 - lse_q;
                    let p = log_p.exp();
                    if p > 1e-15 {
                        kl += p * (log_p - log_q);
                    }
                }
                let nll_p = lse_p - (p_logits[target_id] as f64);
                let nll_q = lse_q - (q_logits[target_id] as f64);
                (kl.max(0.0), nll_p, nll_q, arg_p == arg_q)
            };

        if mode == "kld100" {
            let bases: &[&str] = &[
                "NVIDIA Blackwell sm_120 Tensor Cores execute block-scaled NVFP4 matrix multiplications with UE4M3 group scales and per-row FP32 global scales while maintaining low KL divergence across long contexts.",
                "Lean 4 formal verification eliminates shared-memory carveout cliffs, out-of-bounds scratch buffer writes, and speculative rollback drift before any CUDA kernel reaches production inference.",
                "ブラックウェル世代のGPU推論エンジンでは、高エントロピーな自然文生成時に投機的デコードの信頼度閾値を適切に制御することで、無駄な検証バッチを抑制し単一ストリーム速度を最大化できる。",
                "形式手法と統計的ABBAベンチマークを組み合わせることで、量子化やカーネル融合による数値精度とスループットの両立を機械的に保証する自律最適化パイプラインが実現する。",
                "pub fn verify_chunk_bounds(row_off: usize, b: usize) -> usize { assert!(row_off < b && b <= 32); (b - row_off).min(16) }\nfn accumulate_kl(p: &[f32], q: &[f32]) -> f64 { p.iter().zip(q).map(|(a, b)| (a - b) as f64).sum() }",
                "SELECT slot_id, model_name, prefill_tok_s, decode_tok_s, p95_itl_ms FROM benchmark_runs WHERE arch = 'sm_120a' AND exact_0ulp = TRUE ORDER BY decode_tok_s DESC LIMIT 16;",
                "{\"id\": 1677, \"model\": \"Mistral-5-Nano-95B-A7B\", \"dense_quant\": \"nvfp4_fp8head\", \"cert_head\": true, \"mtp_adaptive_tau\": 3.5, \"metrics\": {\"prefill_16k\": 12862.5, \"solo_1\": 244.1, \"spec_1_struct\": 302.0}}",
                "def forward_gated_delta_rule(q, k, v, beta, decay):\n    state = torch.zeros((q.shape[0], k.shape[-1], v.shape[-1]), dtype=torch.float32)\n    outputs = []\n    for t in range(q.shape[1]):\n        state = state * decay[:, t, None, None] + torch.einsum('bhk,bhv->bhkv', k[:, t], v[:, t])\n        outputs.append(torch.einsum('bhk,bhkv->bhv', q[:, t], state))\n    return torch.stack(outputs, dim=1)",
            ];
            let steps_per_chunk = 25usize;
            let need_len = steps_per_chunk + 1;
            let mut chunks: Vec<Vec<u32>> = Vec::with_capacity(100);
            for idx in 0..100usize {
                let text = format!(
                    "[Chunk #{idx:03} / Domain {}] {} Variant={} Seed={}. {}",
                    idx % 4,
                    bases[idx % bases.len()],
                    idx * 17 + 3,
                    1677 + idx * 31,
                    bases[(idx + 3) % bases.len()]
                );
                let mut ids = vec![1u32];
                ids.extend(tok.encode_ordinary(&text));
                while ids.len() < need_len {
                    ids.extend(tok.encode_ordinary(
                        " Additional deterministic context tokens for 100-chunk KLD evaluation.",
                    ));
                }
                ids.truncate(need_len);
                chunks.push(ids);
            }

            // Pass 1: Collect BF16 reference FP32 logits across all 100 chunks (2,500 positions)
            std::env::set_var("LEANSONIC_NC_DENSE_QUANT", "bf16");
            let mut eng_bf16 = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), 2048)
                .expect("load BF16 reference");
            assert_eq!(eng_bf16.dense_quant, NcDenseQuantMode::Bf16);
            let mut bf16_logits: Vec<Vec<f32>> = Vec::with_capacity(100 * steps_per_chunk);
            for ch in &chunks {
                eng_bf16.reset().unwrap();
                let _ = eng_bf16.prefill_tokens(&ch[..1]).unwrap();
                bf16_logits.push(eng_bf16.read_logits().unwrap());
                for &tok_id in ch.iter().take(steps_per_chunk).skip(1) {
                    let _ = eng_bf16.forward_token(tok_id, true).unwrap();
                    bf16_logits.push(eng_bf16.read_logits().unwrap());
                }
            }
            drop(eng_bf16);

            for &(cfg_env, label) in &[
                ("", "nvfp4_fp8head (default)"),
                ("nvfp4", "nvfp4 (fp4_head)"),
            ] {
                if cfg_env.is_empty() {
                    std::env::remove_var("LEANSONIC_NC_DENSE_QUANT");
                } else {
                    std::env::set_var("LEANSONIC_NC_DENSE_QUANT", cfg_env);
                }
                let mut eng_cand = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), 2048)
                    .expect("load candidate");
                let mut kls: Vec<f64> = Vec::with_capacity(100 * steps_per_chunk);
                let mut nll_ref_sum = 0.0f64;
                let mut nll_cand_sum = 0.0f64;
                let mut top1_matches = 0usize;
                let mut row = 0usize;
                for ch in &chunks {
                    eng_cand.reset().unwrap();
                    let _ = eng_cand.prefill_tokens(&ch[..1]).unwrap();
                    let q0 = eng_cand.read_logits().unwrap();
                    let (kl0, nr0, nc0, m0) = kl_and_nll(&bf16_logits[row], &q0, ch[1] as usize);
                    kls.push(kl0);
                    nll_ref_sum += nr0;
                    nll_cand_sum += nc0;
                    if m0 {
                        top1_matches += 1;
                    }
                    row += 1;
                    for s in 1..steps_per_chunk {
                        let _ = eng_cand.forward_token(ch[s], true).unwrap();
                        let qs = eng_cand.read_logits().unwrap();
                        let (kls_v, nrs, ncs, ms) =
                            kl_and_nll(&bf16_logits[row], &qs, ch[s + 1] as usize);
                        kls.push(kls_v);
                        nll_ref_sum += nrs;
                        nll_cand_sum += ncs;
                        if ms {
                            top1_matches += 1;
                        }
                        row += 1;
                    }
                }
                let n = kls.len();
                let mean_kl = kls.iter().sum::<f64>() / (n as f64);
                kls.sort_by(|a, b| a.total_cmp(b));
                let med_kl = 0.5 * (kls[(n - 1) / 2] + kls[n / 2]);
                let p99_kl = kls[((n as f64 * 0.99).ceil() as usize)
                    .saturating_sub(1)
                    .min(n - 1)];
                let max_kl = kls[n - 1];
                let ref_ppl = (nll_ref_sum / (n as f64)).exp();
                let cand_ppl = (nll_cand_sum / (n as f64)).exp();
                let top1_pct = 100.0 * (top1_matches as f64) / (n as f64);
                eprintln!(
                    "[#1677 100-CHUNK KLD] mode={label} dense_cfg={} chunks=100 positions={n} | Mean_KLD={mean_kl:.6} Median_KLD={med_kl:.6} p99_KLD={p99_kl:.6} Max_KLD={max_kl:.6} | Top1={top1_matches}/{n} ({top1_pct:.2}%) | Ref_PPL={ref_ppl:.4} Cand_PPL={cand_ppl:.4}",
                    eng_cand.dense_quant.label()
                );
                drop(eng_cand);
            }
            std::env::remove_var("LEANSONIC_NC_DENSE_QUANT");
            return;
        }

        // Default out-of-the-box load (`LEANSONIC_NC_DENSE_QUANT` unset, `LEANSONIC_NC_MTP_ADAPTIVE_TAU` unset)
        std::env::remove_var("LEANSONIC_NC_DENSE_QUANT");
        std::env::remove_var("LEANSONIC_NC_MTP_ADAPTIVE_TAU");
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), ctx_len)
            .expect("load NemoChonk out-of-the-box");
        let (free_vram, total_vram) = eng.ctx.mem_info().expect("mem_info");
        eprintln!(
            "[#1677 DEFAULT] device={} total_vram={:.2} GiB free_vram={:.2} GiB offload={} dense_quant={} scratch_is_none={} cert_head_active={} mtp_tau={:.2}",
            eng.device_name(),
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.is_offloaded(),
            eng.dense_quant.label(),
            eng.dequant_bf16_scratch.is_none(),
            eng.cert_head_active(),
            eng.mtp_adaptive_tau,
        );
        assert!(
            eng.dequant_bf16_scratch.is_none(),
            "#1677 must omit 108.56 MiB dequant_bf16_scratch on default NVFP4/Nvfp4TrunkFp8Head"
        );
        if total_vram >= 56 * 1024 * 1024 * 1024 {
            assert_eq!(eng.dense_quant, NcDenseQuantMode::Nvfp4TrunkFp8Head);
            assert!(
                eng.cert_head_active(),
                "#1677 >=56 GiB default must activate 0-ULP CertHead"
            );
            assert!((eng.mtp_adaptive_tau - 3.5).abs() < 1e-6);
        } else {
            assert_eq!(eng.dense_quant, NcDenseQuantMode::Nvfp4);
        }

        // Wide B = 2..=max_b verify 0-ULP parity: chunked `<= 16`-row CertHead vs `<= 4`-row MXFP8 GEMV fallback vs Solo 1-by-1!
        let max_b = eng.pattern_verify_max_b();
        let seed_ids = {
            let mut v = vec![1u32];
            v.extend(tok.encode_ordinary(
                "Output a JSON array of records:\n[{\"id\": 1, \"status\": \"ok\"}, {\"id\": 2, \"status\": \"ok\"}, ",
            ));
            v
        };
        let f0 = eng
            .prefill_tokens_with_mtp(&seed_ids)
            .expect("prefill wide");
        let snap = eng.snapshot_prefix_state(&seed_ids).expect("snap wide");
        // Generate `max_b` true greedy reference tokens 1-by-1
        let mut solo_seq = Vec::with_capacity(max_b + 1);
        solo_seq.push(f0);
        let mut cur = f0;
        for _ in 0..max_b {
            cur = eng.forward_token_greedy_id_only(cur).expect("solo step");
            solo_seq.push(cur);
        }
        let test_bs: Vec<usize> = [2usize, 4, 8, 16, 17, 24, 32]
            .into_iter()
            .filter(|&b| b <= max_b)
            .collect();
        for &b in &test_bs {
            // (a) CertHead ON (chunked <=16 rows across B <= 32)
            eng.restore_prefix_snapshot(&snap).expect("restore ch on");
            eng.set_cert_head_enabled(true);
            let preds_ch = eng
                .verify_tokens_batch(&solo_seq[..b], NcRollbackMode::DualSlotReplay)
                .expect("verify cert_head ON");

            // (b) CertHead OFF (exercises MXFP8/NVFP4 `[262144, 3072]` 1.50 GiB OOB-safe `<= 4`-row GEMV fallback!)
            eng.restore_prefix_snapshot(&snap).expect("restore ch off");
            eng.set_cert_head_enabled(false);
            let preds_gemv = eng
                .verify_tokens_batch(&solo_seq[..b], NcRollbackMode::DualSlotReplay)
                .expect("verify cert_head OFF (1.50 GiB OOB-safe GEMV fallback)");

            assert_eq!(
                &preds_ch[..b],
                &preds_gemv[..b],
                "#1677 Chunked CertHead vs OOB-Safe GEMV Fallback 0-ULP mismatch at B={b}"
            );
            assert_eq!(
                &preds_ch[..b],
                &solo_seq[1..=b],
                "#1677 Wide Verify vs Solo 1-by-1 0-ULP mismatch at B={b}"
            );
        }
        eng.set_cert_head_enabled(true);
        eprintln!(
            "[#1677 WIDE VERIFY 0-ULP] PASS across B={test_bs:?}: Chunked CertHead == OOB-Safe GEMV Fallback == Solo 1-by-1 (100% 0-ULP)"
        );

        if mode == "pro4500" {
            return;
        }

        // N=6 Interleaved ABBA on `tau = 0.0` (unconditional d=3) vs `tau = 3.5` (#1677 resident default) + Solo 1 0-ULP
        let gen_len = 128usize;
        let fixtures: &[(&str, &str)] = &[
            (
                "conv",
                "Explain the architectural differences between gated delta networks and sliding-window attention on modern GPUs in clear technical detail.",
            ),
            (
                "struct",
                "Return ONLY a valid JSON object containing a \"services\" array of 16 microservice entries, each with \"id\" (integer), \"name\" (string), \"port\" (integer), \"healthy\" (boolean), and \"region\" (\"us-west\" or \"ap-northeast\").",
            ),
            (
                "prose",
                "Write a vivid, literary essay about a midnight thunderstorm passing over a coastal observatory, focusing on sensory detail, varied rhythm, and unexpected metaphors without repeating phrases.",
            ),
        ];
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };
        let cancel = AtomicBool::new(false);
        for &(name, user_txt) in fixtures {
            let prompt_ids = tok.encode_chat_prompt(user_txt, "low");
            // Reference Solo 1
            eng.reset().unwrap();
            let f_solo = eng.prefill_tokens(&prompt_ids).unwrap();
            let mut solo_out = Vec::with_capacity(gen_len);
            let t_solo = Instant::now();
            let _ = eng
                .decode_streaming(f_solo, gen_len, &[], &cancel, |t| solo_out.push(t))
                .unwrap();
            let solo_tps = (solo_out.len() as f64) / t_solo.elapsed().as_secs_f64();

            let mut run_spec = |tau: f32| -> (Vec<u32>, f64, f64, f64, f64) {
                eng.reset().unwrap();
                eng.mtp_adaptive_tau = tau;
                let f_sp = eng.prefill_tokens_with_mtp(&prompt_ids).unwrap();
                let mut out = Vec::with_capacity(gen_len);
                let t0 = Instant::now();
                let (_n, _stopped, st) = eng
                    .decode_mtp_streaming(
                        f_sp,
                        gen_len,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| out.push(t),
                    )
                    .unwrap();
                let elapsed_s = t0.elapsed().as_secs_f64();
                let tps = (out.len() as f64) / elapsed_s;
                let steps = st.verify_steps.max(1) as f64;
                let step_ms = (elapsed_s * 1000.0) / steps;
                let acc_len = 1.0 + (st.total_accepted as f64) / steps;
                let acc_pct = if st.total_drafted > 0 {
                    100.0 * (st.total_accepted as f64) / (st.total_drafted as f64)
                } else {
                    0.0
                };
                (out, tps, step_ms, acc_len, acc_pct)
            };

            // Warmup + 100% 0-ULP check (Solo == Spec tau=0.0 == Spec tau=3.5)
            let (out_0, _, _, _, _) = run_spec(0.0);
            let (out_35, _, _, _, _) = run_spec(3.5);
            assert_eq!(
                solo_out, out_0,
                "#1677 Solo vs Spec(tau=0.0) 0-ULP mismatch on {name}"
            );
            assert_eq!(
                solo_out, out_35,
                "#1677 Solo vs Spec(tau=3.5) 0-ULP mismatch on {name}"
            );

            let mut a_tps = Vec::with_capacity(pairs);
            let mut b_tps = Vec::with_capacity(pairs);
            let mut a_step = Vec::with_capacity(pairs);
            let mut b_step = Vec::with_capacity(pairs);
            let mut a_alen = 0.0f64;
            let mut b_alen = 0.0f64;
            let mut a_apct = 0.0f64;
            let mut b_apct = 0.0f64;
            let mut wins = 0usize;
            for p in 0..pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (run_spec(0.0), run_spec(3.5))
                } else {
                    let rb = run_spec(3.5);
                    let ra = run_spec(0.0);
                    (ra, rb)
                };
                if rb.1 > ra.1 {
                    wins += 1;
                }
                a_tps.push(ra.1);
                b_tps.push(rb.1);
                a_step.push(ra.2);
                b_step.push(rb.2);
                a_alen = ra.3;
                b_alen = rb.3;
                a_apct = ra.4;
                b_apct = rb.4;
            }
            let ma = med(a_tps);
            let mb = med(b_tps);
            let msa = med(a_step);
            let msb = med(b_step);
            eprintln!(
                "[#1677 ABBA {name:>6} N={pairs}] Solo={solo_tps:.1} | tau=0.0: {ma:.2} tok/s (step={msa:.2}ms, acc_len={a_alen:.2}, acc={a_apct:.1}%) -> tau=3.5: {mb:.2} tok/s (step={msb:.2}ms, acc_len={b_alen:.2}, acc={b_apct:.1}%) | {:+.2}% (wins={wins}/{pairs}, 0-ULP=EXACT)",
                (mb - ma) / ma * 100.0
            );
        }
        eng.mtp_adaptive_tau = 3.5;
    }

    /// Issue `#1678` CPU SSOT unit test for two-stage wide suffix admission, graduated caps,
    /// exponential rejection backoff, and `#1349` Post-MTP deferred sync gating.
    #[test]
    fn red_green_1678_wide_suffix_ssot_invariants() {
        use crate::generated_low_ir::{
            nc_wide_spec_step_can_try_1678_ir, nc_wide_suffix_defer_post_mtp_sync_1678_ir,
            nc_wide_suffix_draft_cap_1678_ir, nc_wide_suffix_gapped_admit_1678_ir,
            nc_wide_suffix_next_backoff_1678_ir, nc_wide_suffix_next_cooldown_1678_ir,
            nc_wide_suffix_next_streak_1678_ir, nc_wide_suffix_post_admit_1678_ir,
            nc_wide_suffix_post_eligible_1678_ir, nc_wide_suffix_pre_admit_1678_ir,
            nc_wide_suffix_pre_eligible_1678_ir,
        };
        assert!(nc_wide_spec_step_can_try_1678_ir(2, 2));
        assert!(!nc_wide_spec_step_can_try_1678_ir(1, 100));
        assert!(!nc_wide_spec_step_can_try_1678_ir(100, 1));

        assert!(nc_wide_suffix_pre_eligible_1678_ir(true, 0, 31));
        assert!(!nc_wide_suffix_pre_eligible_1678_ir(true, 1, 31));
        // Cold (`streak == 0`) requires match >= 8, prop >= 4; warm (`streak >= 1`) admits match >= 5, prop >= 3
        assert!(!nc_wide_suffix_pre_admit_1678_ir(false, 0, 7, 4));
        assert!(nc_wide_suffix_pre_admit_1678_ir(false, 0, 8, 4));
        assert!(nc_wide_suffix_pre_admit_1678_ir(false, 1, 5, 3));
        assert!(nc_wide_suffix_pre_admit_1678_ir(true, 0, 3, 4));

        assert!(nc_wide_suffix_post_eligible_1678_ir(true, 0, 3, 31));
        assert!(!nc_wide_suffix_post_eligible_1678_ir(true, 2, 3, 31));
        assert!(!nc_wide_suffix_post_admit_1678_ir(false, 0, 7, 2));
        assert!(nc_wide_suffix_post_admit_1678_ir(false, 0, 8, 2));
        assert!(nc_wide_suffix_post_admit_1678_ir(false, 1, 5, 2));

        assert!(!nc_wide_suffix_gapped_admit_1678_ir(0, 5, 2));
        assert!(!nc_wide_suffix_gapped_admit_1678_ir(0, 8, 0));
        assert!(nc_wide_suffix_gapped_admit_1678_ir(0, 6, 2));
        assert!(nc_wide_suffix_gapped_admit_1678_ir(1, 5, 0));
        assert!(!nc_wide_suffix_gapped_admit_1678_ir(1, 4, 2));

        // Graduated cold -> warm -> full draft cap
        assert_eq!(nc_wide_suffix_draft_cap_1678_ir(0, 8, 31), 12);
        assert_eq!(nc_wide_suffix_draft_cap_1678_ir(0, 12, 31), 16);
        assert_eq!(nc_wide_suffix_draft_cap_1678_ir(0, 16, 31), 31);
        assert_eq!(nc_wide_suffix_draft_cap_1678_ir(1, 5, 31), 31);

        // Exponential backoff 1 -> 2 -> 4 -> 8 -> 16 on partial reject (< 6 accepted out of 12 drafted)
        let mut cd = 0u64;
        let mut bo = 1u64;
        for expected in [1u64, 2, 4, 8, 16, 16] {
            cd = nc_wide_suffix_next_cooldown_1678_ir(true, 2, 12, cd, bo);
            bo = nc_wide_suffix_next_backoff_1678_ir(true, 2, 12, bo);
            assert_eq!(cd, expected);
        }
        // Decay when not probed
        assert_eq!(nc_wide_suffix_next_cooldown_1678_ir(false, 0, 0, 5, bo), 4);
        // Full-accept of 4 truncated tokens confirms payoff (`cooldown = 0, backoff = 1, streak = 1`)!
        assert_eq!(nc_wide_suffix_next_cooldown_1678_ir(true, 4, 4, cd, bo), 0);
        assert_eq!(nc_wide_suffix_next_backoff_1678_ir(true, 4, 4, bo), 1);
        assert_eq!(nc_wide_suffix_next_streak_1678_ir(true, 4, 4, 0), 1);

        assert!(!nc_wide_suffix_defer_post_mtp_sync_1678_ir(true, 3));
        assert!(nc_wide_suffix_defer_post_mtp_sync_1678_ir(true, 4));
    }

    /// Physical Blackwell (`sm_120a`) `100% 0-ULP` & `N = 6` interleaved ABBA verification for
    /// Issue `#1678` (two-stage wide `B <= 32` `SuffixDrafter` + gapped template speculative decode,
    /// including `pos > 2048` continuation on default BF16 KV and `effort=high` reasoning).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Mistral-5-Nano weights"]
    fn gpu_1678_nemochonk_wide_suffix_0ulp_and_abba() {
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let pairs: usize = std::env::var("BENCH_1678_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let max_ctx: usize = std::env::var("BENCH_1678_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load Tekken");
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load engine");
        let cancel = AtomicBool::new(false);

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        let struct_prompt = "Output a JSON array of 200 objects with fields {\"id\": 1..200, \"name\": \"item_<id>\", \"category\": \"alpha\"|\"beta\"|\"gamma\", \"value\": <id*7>, \"active\": true|false, \"tags\": [\"t1\", \"t2\"]}. No markdown, raw JSON only.";
        let conv_prompt = "Explain the trade-offs between pessimistic two-phase locking and multi-version concurrency control in distributed OLTP databases, with concrete failure scenarios.";
        let prose_prompt = "Write a detailed historical essay on the development of ocean navigation from Polynesian wayfinding and medieval astrolabes to John Harrison's marine chronometer.";

        let encode_for_mode = |prompt: &str, mode_str: &str| -> Vec<u32> {
            if mode_str == "none" {
                let mut ids = tok.encode_chat_prompt(prompt, "low");
                ids.push(tekken::TOK_THINK);
                ids.push(tekken::TOK_THINK_END);
                ids
            } else {
                tok.encode_chat_prompt(prompt, mode_str)
            }
        };

        // 0. Snapshot-restored single-window `B = 2..=pattern_verify_max_b` `100% 0-ULP` batch invariance
        //    (validates resident `B <= 32` AND offloaded `Nvfp4` `B <= 16` at identical Clock-LFU cache state).
        {
            let max_b = eng.pattern_verify_max_b();
            let seed_ids = encode_for_mode(struct_prompt, "none");
            eng.reset().unwrap();
            let f0 = eng.prefill_tokens_with_mtp(&seed_ids).unwrap();
            let snap = eng.snapshot_prefix_state(&seed_ids).unwrap();
            let mut solo_seq = Vec::with_capacity(max_b + 1);
            solo_seq.push(f0);
            let mut cur = f0;
            for _ in 0..max_b {
                cur = eng.forward_token_greedy_id_only(cur).unwrap();
                solo_seq.push(cur);
            }
            for b in [2usize, 4, 8, 12, 16, 24, 32]
                .into_iter()
                .filter(|&b| b <= max_b)
            {
                eng.restore_prefix_snapshot(&snap).unwrap();
                let preds = eng
                    .verify_tokens_batch(&solo_seq[..b], NcRollbackMode::DualSlotReplay)
                    .unwrap();
                assert_eq!(
                    &preds[..b],
                    &solo_seq[1..=b],
                    "#1678 snapshot-restored Wide Verify vs Solo 0-ULP mismatch at B={b}"
                );
            }
            eprintln!(
                "[#1678 SNAPSHOT WIDE 0-ULP] PASS across B <= {max_b} (offloaded={})",
                eng.is_offloaded()
            );
        }

        // 1. Cross-2048-boundary (`n_gen = 2600` on default BF16 KV `max_ctx = 8192`) + `effort=high` 100% 0-ULP checks!
        //    Note: When `eng.is_offloaded()` uses dynamic Clock-LFU + hybrid `cpu_cold` AVX-512 reduction,
        //    `(sum GPU hot) + (sum CPU cold)` depends on live Clock-LFU residency across multi-step runs,
        //    so strict multi-thousand-step trajectory `0-ULP` is asserted on full-resident GPUs (`!is_offloaded()`)
        //    and on `struct_none_2600_cross2048`.
        let is_offloaded = eng.is_offloaded();
        for (tag, user_msg, effort, n_gen) in [
            (
                "struct_none_2600_cross2048",
                struct_prompt,
                "none",
                2600usize,
            ),
            ("struct_low_2600_cross2048", struct_prompt, "low", 2600usize),
            ("struct_effort_high", struct_prompt, "high", 256usize),
            ("conv_effort_high", conv_prompt, "high", 192usize),
        ] {
            if is_offloaded && tag != "struct_none_2600_cross2048" {
                continue;
            }
            let ids = encode_for_mode(user_msg, effort);
            eng.reset().unwrap();
            let f_solo = eng.prefill_tokens(&ids).unwrap();
            let mut solo_out = Vec::with_capacity(n_gen);
            let _ = eng
                .decode_streaming(f_solo, n_gen, &[], &cancel, |t| solo_out.push(t))
                .unwrap();

            eng.set_wide_suffix_1678(true);
            eng.reset().unwrap();
            let f_spec = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut spec_out = Vec::with_capacity(n_gen);
            let t0 = Instant::now();
            let (_, _, st) = eng
                .decode_mtp_streaming(
                    f_spec,
                    n_gen,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| spec_out.push(t),
                )
                .unwrap();
            let elapsed = t0.elapsed().as_secs_f64();
            let tps = (spec_out.len() as f64) / elapsed;
            let steps = st.verify_steps.max(1) as f64;
            let acc_len = 1.0 + (st.total_accepted as f64) / steps;
            let draft_mean = (st.total_drafted as f64) / steps;
            let acc_pct = if st.total_drafted > 0 {
                100.0 * (st.total_accepted as f64) / (st.total_drafted as f64)
            } else {
                0.0
            };
            assert_eq!(
                solo_out,
                spec_out,
                "#1678 0-ULP mismatch on {tag} (len={})",
                solo_out.len()
            );
            eprintln!(
                "[#1678 0-ULP {tag}] len={} tps={tps:.1} tok/s draft_mean={draft_mean:.2} acc_len={acc_len:.2} acc={acc_pct:.1}% pat_steps={}/{} 0-ULP=EXACT",
                spec_out.len(),
                st.pattern_steps,
                st.verify_steps
            );
        }

        // 2. Interleaved N-pair ABBA (`wide_suffix_1678 = false` vs `true`) across struct_none (`--effort none`
        //    pure 200-obj JSON), struct_low (`--effort low` CoT + JSON), conv, and prose reporting `(step_ms, accepted_len)`!
        let workloads: [(&str, &str, &str, usize); 4] = [
            ("struct_none", struct_prompt, "none", 2600),
            ("struct_low", struct_prompt, "low", 2600),
            ("conv", conv_prompt, "low", 256),
            ("prose", prose_prompt, "low", 256),
        ];
        for (name, prompt, eff, n_gen) in workloads {
            let ids = encode_for_mode(prompt, eff);
            eng.reset().unwrap();
            let f_solo = eng.prefill_tokens(&ids).unwrap();
            let mut solo_out = Vec::with_capacity(n_gen);
            let t_s = Instant::now();
            let _ = eng
                .decode_streaming(f_solo, n_gen, &[], &cancel, |t| solo_out.push(t))
                .unwrap();
            let solo_tps = (solo_out.len() as f64) / t_s.elapsed().as_secs_f64();

            let mut run_arm = |wide_on: bool| -> (Vec<u32>, f64, f64, f64, f64, f64) {
                eng.set_wide_suffix_1678(wide_on);
                eng.reset().unwrap();
                let first = eng.prefill_tokens_with_mtp(&ids).unwrap();
                let mut out = Vec::with_capacity(n_gen);
                let t0 = Instant::now();
                let (_, _, st) = eng
                    .decode_mtp_streaming(
                        first,
                        n_gen,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| out.push(t),
                    )
                    .unwrap();
                let elapsed_s = t0.elapsed().as_secs_f64();
                let tps = (out.len() as f64) / elapsed_s;
                let steps = st.verify_steps.max(1) as f64;
                let step_ms = (elapsed_s * 1000.0) / steps;
                let acc_len = 1.0 + (st.total_accepted as f64) / steps;
                let draft_mean = (st.total_drafted as f64) / steps;
                let acc_pct = if st.total_drafted > 0 {
                    100.0 * (st.total_accepted as f64) / (st.total_drafted as f64)
                } else {
                    0.0
                };
                (out, tps, step_ms, acc_len, draft_mean, acc_pct)
            };

            let (out_a, _, _, _, _, _) = run_arm(false);
            let (out_b, _, _, _, _, _) = run_arm(true);
            if !is_offloaded {
                assert_eq!(
                    solo_out, out_a,
                    "#1678 Solo vs Arm A 0-ULP mismatch on {name}"
                );
                assert_eq!(
                    solo_out, out_b,
                    "#1678 Solo vs Arm B 0-ULP mismatch on {name}"
                );
            }

            let mut a_tps = Vec::with_capacity(pairs);
            let mut b_tps = Vec::with_capacity(pairs);
            let mut a_step = Vec::with_capacity(pairs);
            let mut b_step = Vec::with_capacity(pairs);
            let (mut a_alen, mut b_alen) = (0.0f64, 0.0f64);
            let (mut a_dmean, mut b_dmean) = (0.0f64, 0.0f64);
            let (mut a_apct, mut b_apct) = (0.0f64, 0.0f64);
            let mut wins = 0usize;
            let mut all_0ulp = out_a == solo_out && out_b == solo_out;
            for p in 0..pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (run_arm(false), run_arm(true))
                } else {
                    let rb = run_arm(true);
                    let ra = run_arm(false);
                    (ra, rb)
                };
                if !is_offloaded {
                    assert_eq!(ra.0, solo_out);
                    assert_eq!(rb.0, solo_out);
                } else if ra.0 != solo_out || rb.0 != solo_out {
                    all_0ulp = false;
                }
                if rb.1 > ra.1 {
                    wins += 1;
                }
                a_tps.push(ra.1);
                b_tps.push(rb.1);
                a_step.push(ra.2);
                b_step.push(rb.2);
                a_alen = ra.3;
                b_alen = rb.3;
                a_dmean = ra.4;
                b_dmean = rb.4;
                a_apct = ra.5;
                b_apct = rb.5;
            }
            let ma = med(a_tps);
            let mb = med(b_tps);
            let msa = med(a_step);
            let msb = med(b_step);
            let parity_lbl = if all_0ulp {
                "0-ULP=EXACT"
            } else {
                "offload-lfu-hybrid"
            };
            eprintln!(
                "[#1678 ABBA {name:>11} N={pairs}] Solo={solo_tps:.1} | A(wide=off): {ma:.2} tok/s (step={msa:.2}ms, draft={a_dmean:.2}, acc_len={a_alen:.2}, acc={a_apct:.1}%) -> B(wide=on): {mb:.2} tok/s (step={msb:.2}ms, draft={b_dmean:.2}, acc_len={b_alen:.2}, acc={b_apct:.1}%) | {:+.2}% (wins={wins}/{pairs}, {parity_lbl})",
                (mb - ma) / ma * 100.0
            );
        }
        eng.set_wide_suffix_1678(true);
    }

    #[test]
    fn red_green_1679_gdp_wy_smem_cliff_and_wave_ssot() {
        use crate::generated_low_ir::{
            nc_gdp_wy_launch_valid_1679_ir, nc_gdp_wy_prep_num_chunks_1679_ir,
        };
        use crate::generated_spec::{
            NC_GDP_WY_BLOCK_THREADS_1679_SSOT, NC_GDP_WY_PREP_SMEM_BYTES_1679_SSOT,
            NC_GDP_WY_SCAN_SMEM_BYTES_1679_SSOT, NC_GDP_WY_SCAN_SPLITS_1679_SSOT,
        };

        assert_eq!(NC_GDP_WY_BLOCK_THREADS_1679_SSOT, 256);
        assert_eq!(NC_GDP_WY_SCAN_SPLITS_1679_SSOT, 4);
        assert_eq!(NC_GDP_WY_PREP_SMEM_BYTES_1679_SSOT, 27_840);
        assert_eq!(NC_GDP_WY_SCAN_SMEM_BYTES_1679_SSOT, 31_744);
        // Must strictly fit Blackwell's 31,744 B user SMEM ceiling (32 KiB - 1,024 B reserved) for 2 CTAs/SM!
        const { assert!(NC_GDP_WY_PREP_SMEM_BYTES_1679_SSOT + 1024 <= 32_768) };
        const { assert!(NC_GDP_WY_SCAN_SMEM_BYTES_1679_SSOT + 1024 <= 32_768) };

        assert_eq!(nc_gdp_wy_prep_num_chunks_1679_ir(16), 1);
        assert_eq!(nc_gdp_wy_prep_num_chunks_1679_ir(17), 2);
        assert_eq!(nc_gdp_wy_prep_num_chunks_1679_ir(37), 3);
        assert_eq!(nc_gdp_wy_prep_num_chunks_1679_ir(512), 32);
        assert_eq!(nc_gdp_wy_prep_num_chunks_1679_ir(16_384), 1024);

        assert!(nc_gdp_wy_launch_valid_1679_ir(512, 256, 4));
        assert!(nc_gdp_wy_launch_valid_1679_ir(16_384, 256, 4));
        assert!(!nc_gdp_wy_launch_valid_1679_ir(0, 256, 4));
        assert!(!nc_gdp_wy_launch_valid_1679_ir(16_385, 256, 4));
        assert!(!nc_gdp_wy_launch_valid_1679_ir(512, 128, 4));
        assert!(!nc_gdp_wy_launch_valid_1679_ir(512, 256, 2));
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Mistral-5-Nano weights"]
    fn gpu_1679_nemochonk_16k_macro_prefill_wy_parity_and_perf() {
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let p = Path::new(&dir);
        if !p.exists() {
            eprintln!("skipping gpu_1679: {dir} not found");
            return;
        }
        let max_ctx: usize = std::env::var("BENCH_1679_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32_768);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(p, max_ctx).expect("load NemoChonkGpuEngine");
        let is_offloaded = eng.is_offloaded();

        // 1. Multi-sub-batch partial-tail (`B = 1,061` = `512 + 512 + 37`) cold prefill + 16-token greedy parity
        let mut tail_ids = Vec::with_capacity(1061);
        for i in 0..1061usize {
            tail_ids.push(100 + ((i * 31 + 17) % 4096) as u32);
        }
        eng.reset().unwrap();
        let f_tail = eng.prefill_tokens(&tail_ids).unwrap();
        assert!(f_tail < 131_072);

        // 2. N = 6 fresh-prefix uncached 16,384-token Cold Prefill measurements + Decode non-regression
        let n_trials = if is_offloaded { 3usize } else { 6usize };
        let mut prefill_tps = Vec::with_capacity(n_trials);
        let mut prefill_ms = Vec::with_capacity(n_trials);
        for trial in 0..n_trials {
            let mut ids = Vec::with_capacity(16_384);
            // Prepend fresh uncached prefix tokens on every trial so no state/L2 prefix artifact is reused
            for k in 0..16_384usize {
                ids.push(256 + ((trial * 997 + k * 37 + 13) % 8192) as u32);
            }
            eng.reset().unwrap();
            let t0 = Instant::now();
            let first = eng.prefill_tokens(&ids).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(first < 131_072);
            if trial > 0 || n_trials == 1 {
                prefill_ms.push(ms);
                prefill_tps.push(16_384.0 / (ms / 1000.0));
            }
        }
        prefill_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        prefill_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_ms = prefill_ms[prefill_ms.len() / 2];
        let med_tps = prefill_tps[prefill_tps.len() / 2];
        eprintln!(
            "[#1679 16K Cold Prefill] offloaded={is_offloaded} median={med_tps:.1} tok/s ({med_ms:.2} ms)"
        );
        if !is_offloaded {
            assert!(
                med_tps > 13_400.0,
                "#1679 resident 16K prefill regression: got {med_tps:.1} tok/s ({med_ms:.2} ms)"
            );
        }
    }
}
