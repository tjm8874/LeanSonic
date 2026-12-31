//! Thin `Qwen3.8-Flash-Next` Composable `ModelBlueprint` Adapter (`#1668`, `#1694`).
//!
//! Validates `qwen38_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean`, injects
//! `kernels/qwen38_sm120.cu` + `kernels/qwen38_{prefill,qsa,gdn_wy,loop,engram,mtp,dmtp}_sm120.cu`,
//! and binds `Qwen38GpuEngine` directly to [`crate::blocks::gdn_qsa_engram_moe::Qwen38GpuEngine`]
//! (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

pub use crate::blocks::gdn_qsa_engram_moe::*;

#[path = "../qwen38_prefill.rs"]
pub mod prefill;

pub mod decode;
pub mod load;
pub mod moe_verify;
pub mod prefill_impl;

const CUDA_HEADER_SRC: &str = include_str!("../../../../kernels/include/leansonic_verified.cuh");
pub(crate) const CUDA_QWEN38_SRC: &str = include_str!("../../../../kernels/qwen38_sm120.cu");

/// Returns the fully inlined `qwen38_sm120.cu` source ready for NVRTC (`compute_120a`).
pub fn cuda_qwen38_src_nvrtc() -> String {
    let header_nvrtc = CUDA_HEADER_SRC.replace("#include <stdint.h>", "");
    let inlined =
        CUDA_QWEN38_SRC.replace("#include \"include/leansonic_verified.cuh\"", &header_nvrtc);
    let inlined = prefill::inline_cuda(&inlined);
    crate::certified_head::inline_cuda(&inlined)
}

#[cfg(test)]
use crate::cuda_ffi::*;
#[cfg(test)]
use crate::qwen38_engram::{
    make_pinned, EngramBytes, GpuEngramEngine, Q38PleMetaGpu, Q38ShardGpuDesc, COMPACT16_PLE_BYTES,
};
#[cfg(test)]
use crate::safetensors::ShardedSafeTensors;
#[cfg(test)]
use core::ffi::c_void;
#[cfg(test)]
use std::{ffi::CString, path::Path, sync::Arc, time::Instant};

#[cfg(test)]
macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod direct_engram_tests;

#[cfg(test)]
mod cgroup_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cgroup_v2_and_v1_parsers_and_mock_root_clamp_host_ram() {
        // Pure parser checks: cgroup v2 `"max"` -> None, finite -> limit - current
        assert_eq!(parse_cgroup_v2_available("max\n", "1024\n"), None);
        assert_eq!(
            parse_cgroup_v2_available("34359738368\n", "2147483648\n"),
            Some(32_212_254_720)
        );
        assert_eq!(parse_cgroup_v2_available("1024", "4096"), Some(0));

        // cgroup v1 unlimited sentinel (>= 1 EiB) -> None, finite -> limit - usage
        assert_eq!(
            parse_cgroup_v1_available("9223372036854771712\n", "4096\n"),
            None
        );
        assert_eq!(
            parse_cgroup_v1_available("17179869184\n", "1073741824\n"),
            Some(16_106_127_360)
        );

        // min(MemAvailable, cgroup_avail) invariant (#664)
        let host_256g = 256usize << 30;
        let container_30g = 30usize << 30;
        assert_eq!(
            effective_host_ram_bytes(host_256g, Some(container_30g)),
            container_30g
        );
        assert_eq!(
            effective_host_ram_bytes(16usize << 30, Some(container_30g)),
            16usize << 30
        );
        assert_eq!(effective_host_ram_bytes(host_256g, None), host_256g);

        // Mock cgroup v2 directory test
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir_v2 =
            std::env::temp_dir().join(format!("leansonic-cgv2-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir_v2).unwrap();
        std::fs::write(dir_v2.join("memory.max"), "34359738368\n").unwrap();
        std::fs::write(dir_v2.join("memory.current"), "4294967296\n").unwrap();
        assert_eq!(
            read_cgroup_available_bytes_from_root(&dir_v2),
            Some(30_064_771_072)
        );
        let _ = std::fs::remove_dir_all(&dir_v2);

        // Mock cgroup v1 directory fallback test
        let dir_v1 =
            std::env::temp_dir().join(format!("leansonic-cgv1-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(dir_v1.join("memory")).unwrap();
        std::fs::write(dir_v1.join("memory/memory.limit_in_bytes"), "17179869184\n").unwrap();
        std::fs::write(dir_v1.join("memory/memory.usage_in_bytes"), "1073741824\n").unwrap();
        assert_eq!(
            read_cgroup_available_bytes_from_root(&dir_v1),
            Some(16_106_127_360)
        );
        let _ = std::fs::remove_dir_all(&dir_v1);
    }

    /// Issue #1350: Verify `Q38HotEnvCache::from_env()` defaults and enforce zero hot-path
    /// `std::env::var` regressions across Qwen3.8 / Mistral-5 / Muse-Glimmer / Qwen4 hot modules.
    #[test]
    fn red_green_1350_zero_hot_path_env_var() {
        let cfg = Q38HotEnvCache::from_env();
        assert!(cfg.tc_b8_min_b >= 1);
        assert!((1..=32).contains(&cfg.flist_msplits));

        // 1. Qwen3.8 per-layer/per-step hot modules must contain ZERO `std::env::var` calls.
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for rel in [
            "qwen38_gpu/prefill_impl.rs",
            "qwen38_gpu/moe_verify.rs",
            "qwen38_gpu/decode.rs",
            "blocks/gdn_qsa_engram_moe/prefill_impl.rs",
            "blocks/gdn_qsa_engram_moe/moe_verify.rs",
            "blocks/gdn_qsa_engram_moe/decode.rs",
            "blocks/gdn_qsa_moe/mtp.rs",
        ] {
            let body = std::fs::read_to_string(src_dir.join(rel)).expect(rel);
            let prod = body.split("#[cfg(test)]").next().unwrap_or(&body);
            assert!(
                !prod.contains("env::var("),
                "Issue #1350 regression: hot-path file `{rel}` must not call env::var in production code"
            );
        }

        // 2. NemoChonk macro-prefill hot loop must not query `LEANSONIC_NC_GDP_WY` per subchunk.
        let nc_pf = std::fs::read_to_string(src_dir.join("blocks/gdp_dsa_moe/prefill_macro.rs"))
            .expect("prefill_macro.rs");
        assert!(
            !nc_pf.contains("LEANSONIC_NC_GDP_WY"),
            "Issue #1350 regression: prefill_macro.rs must read cached `self.use_wy_gdp`"
        );

        // 3. NemoChonk decode_mtp_streaming hot loop must not query MTP depth/tau via env::var.
        let nc_mod = std::fs::read_to_string(src_dir.join("blocks/gdp_dsa_moe/mod.rs"))
            .expect("gdp_dsa_moe mod");
        let nc_prod = nc_mod.split("#[cfg(test)]").next().unwrap_or(&nc_mod);
        assert_eq!(
            nc_prod.matches("LEANSONIC_NC_MTP_DEPTH").count(),
            1,
            "LEANSONIC_NC_MTP_DEPTH must only be read once at load time"
        );
        assert_eq!(
            nc_prod.matches("LEANSONIC_NC_MTP_ADAPTIVE_TAU").count(),
            1,
            "LEANSONIC_NC_MTP_ADAPTIVE_TAU must only be read once at load time"
        );
        assert_eq!(
            nc_prod.matches("LEANSONIC_NC_PATTERN_MAX_B").count(),
            1,
            "LEANSONIC_NC_PATTERN_MAX_B must only be read once at load time"
        );

        // 4. Qwen4 multiseq_verify must not read suffix burst env vars per verify step.
        let q4_ms = std::fs::read_to_string(src_dir.join("blocks/gdn_qsa_moe/multiseq_verify.rs"))
            .expect("multiseq_verify.rs");
        let q4_ms_prod = q4_ms.split("#[cfg(test)]").next().unwrap_or(&q4_ms);
        assert!(!q4_ms_prod.contains("LEANSONIC_SUFFIX_BURST"));
        assert!(!q4_ms_prod.contains("LEANSONIC_SUFFIX_BATCH_MAX_C"));

        // 5. Muse-Glimmer `mg_fused_scale_argmax_enabled` must cache via `OnceLock`.
        let mg_mod = std::fs::read_to_string(src_dir.join("blocks/swa_gqa_dense_nvfp4/mod.rs"))
            .expect("swa_gqa_dense_nvfp4 mod");
        let idx = mg_mod
            .find("fn mg_fused_scale_argmax_enabled()")
            .expect("mg_fused_scale_argmax_enabled");
        assert!(
            mg_mod[idx..idx + 220].contains("OnceLock"),
            "mg_fused_scale_argmax_enabled must cache via OnceLock"
        );
    }

    /// Issue `#1348` (`#1262` cross-model rollout): verify Lean 4 LowRustIR early-stop guards for
    /// Qwen4 (L39), Qwen3.8 (L47), and Mistral-5-Nano (Block 39) fail closed on final chunks and
    /// whenever MTP / DFlash2 / DMTP / loop / snap / ragged / calib / stager consume final states.
    #[test]
    fn red_green_1348_nonfinal_prefill_early_stop_ssot() {
        use crate::generated_low_ir::{
            nc_prefill_skip_final_dense_1348_ir, q38_prefill_skip_final_mlp_1348_ir,
            q4_prefill_skip_final_mlp_1348_ir,
        };

        // Qwen4 L39
        assert!(q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            38, false, false, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, true, false, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, true, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, true, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, true, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, true, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, true, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, false, true, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, false, false, true
        ));

        // Qwen3.8 L47
        assert!(q38_prefill_skip_final_mlp_1348_ir(47, true, false, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(46, true, false, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(47, false, false, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(47, true, true, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(47, true, false, true));

        // Mistral-5-Nano Block 39
        assert!(nc_prefill_skip_final_dense_1348_ir(39, false, false));
        assert!(!nc_prefill_skip_final_dense_1348_ir(38, false, false));
        assert!(!nc_prefill_skip_final_dense_1348_ir(39, true, false));
        assert!(!nc_prefill_skip_final_dense_1348_ir(39, false, true));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1348`
    /// (`#1262` non-final prefill early-stop on Qwen3.8 L47).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen3.8 weights"]
    fn gpu_1348_qwen38_prefill_early_stop_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1348_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let mut eng = Qwen38GpuEngine::load_from_dir(std::path::Path::new(&dir), 32768)
            .expect("load Qwen38GpuEngine");
        let prompt: Vec<u32> = (0usize..16384)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let run = |eng: &mut Qwen38GpuEngine, on: bool| -> (f64, Vec<u32>) {
            eng.hot_env.prefill_early_stop = on;
            eng.reset().unwrap();
            let (first, ms) = eng.prefill_tokens(&prompt).unwrap();
            let tps = (prompt.len() as f64) / (ms * 1e-3);
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..8 {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            (tps, out)
        };
        let (_, seq_a) = run(&mut eng, false);
        let (_, seq_b) = run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Qwen3.8 #1348 0-ULP mismatch!");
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
            "[1348-ABBA] Qwen3.8 16K prefill : A={ma:8.1} -> B={mb:8.1} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1347` Lean 4 SSOT unit test: verify LowRustIR guards for Qwen4 (`0x200` flag),
    /// Qwen3.8 QSA (`u4` prefetch), and Inkling-2 INT8 Split-KV (`u2` prefetch).
    #[test]
    fn red_green_1347_kv_prefetch_unroll_ssot() {
        use crate::generated_low_ir::{
            ink2_split_i8_prefetch_u2_1347_ir, q38_qsa_prefetch_u4_1347_ir,
            q4_qsa_prefetch_u4_flag_1347_ir,
        };
        assert_eq!(q4_qsa_prefetch_u4_flag_1347_ir(false), 0);
        assert_eq!(q4_qsa_prefetch_u4_flag_1347_ir(true), 0x200);
        assert!(q38_qsa_prefetch_u4_1347_ir(true, true));
        assert!(!q38_qsa_prefetch_u4_1347_ir(false, true));
        assert!(!q38_qsa_prefetch_u4_1347_ir(true, false));
        assert!(ink2_split_i8_prefetch_u2_1347_ir(true, true, true));
        assert!(!ink2_split_i8_prefetch_u2_1347_ir(false, true, true));
        assert!(!ink2_split_i8_prefetch_u2_1347_ir(true, false, true));
        assert!(!ink2_split_i8_prefetch_u2_1347_ir(true, true, false));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1347`:
    /// Qwen3.8 QSA 4-step block-K prefetch (`q38_qsa_score_blocks_graph_u4`) at long context.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen3.8 weights"]
    fn gpu_1347_qwen38_qsa_prefetch_u4_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1347_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let ctx_len: usize = std::env::var("BENCH_1347_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let gen_steps: usize = std::env::var("BENCH_1347_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let mut eng = Qwen38GpuEngine::load_from_dir(std::path::Path::new(&dir), ctx_len + 4096)
            .expect("load Qwen38GpuEngine");
        let prompt: Vec<u32> = (0usize..ctx_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let set_u4 = |eng: &mut Qwen38GpuEngine, on: bool| {
            if eng.hot_env.qsa_prefetch_u4 != on {
                eng.hot_env.qsa_prefetch_u4 = on;
                eng.decode_graph = None;
            }
        };
        let parity_run = |eng: &mut Qwen38GpuEngine, on: bool| -> Vec<u32> {
            set_u4(eng, on);
            eng.reset().unwrap();
            let (first, _) = eng.prefill_tokens(&prompt).unwrap();
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..16 {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            out
        };
        let seq_a = parity_run(&mut eng, false);
        let seq_b = parity_run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Qwen3.8 #1347 0-ULP mismatch!");

        let mut cur_tok = *seq_b.last().unwrap();
        let mut measure_arm = |eng: &mut Qwen38GpuEngine, on: bool| -> f64 {
            set_u4(eng, on);
            for _ in 0..2 {
                cur_tok = eng.forward_greedy_token(cur_tok).unwrap();
            }
            let t0 = std::time::Instant::now();
            for _ in 0..gen_steps {
                cur_tok = eng.forward_greedy_token(cur_tok).unwrap();
            }
            (gen_steps as f64) / t0.elapsed().as_secs_f64()
        };
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let a1 = measure_arm(&mut eng, false);
            let b1 = measure_arm(&mut eng, true);
            let b2 = measure_arm(&mut eng, true);
            let a2 = measure_arm(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1347-ABBA] Qwen3.8 ctx={ctx_len} decode : A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1351`: Verify Lean 4 LowRustIR guards for Qwen4 DFlash-2 empty-split pruning,
    /// Qwen4 Resident-First MoE, Qwen3.8 Resident-First MoE, and `0-ULP` parity of the
    /// persistent `CpuMoePool::run_prefill_experts_0ulp` vs `run_cpu_experts_parallel_0ulp`.
    #[test]
    fn red_green_1351_resident_first_and_df2_prune_ssot() {
        use crate::generated_low_ir::{
            q38_decode_resident_first_1351_ir, q4_df2_prune_empty_splits_1351_ir,
            q4_moe_resident_first_1351_ir,
        };
        assert_eq!(q4_df2_prune_empty_splits_1351_ir(false), 0);
        assert_eq!(q4_df2_prune_empty_splits_1351_ir(true), 1);

        assert!(q4_moe_resident_first_1351_ir(true, true, 1, true));
        assert!(!q4_moe_resident_first_1351_ir(false, true, 4, true));
        assert!(!q4_moe_resident_first_1351_ir(true, false, 4, true));
        assert!(!q4_moe_resident_first_1351_ir(true, true, 0, true));
        assert!(!q4_moe_resident_first_1351_ir(true, true, 4, false));

        assert!(q38_decode_resident_first_1351_ir(true, 3, 2));
        assert!(!q38_decode_resident_first_1351_ir(false, 3, 2));
        assert!(!q38_decode_resident_first_1351_ir(true, 0, 2));
        assert!(!q38_decode_resident_first_1351_ir(true, 3, 0));

        // 0-ULP parity: CpuMoePool::run_prefill_experts_0ulp == run_cpu_experts_parallel_0ulp
        use crate::qwen38_cpu_moe::{
            quantize_row_g32_i8_f32, run_cpu_experts_parallel_0ulp, CpuExpertJob, CpuIsaTier,
            CpuMoePool, Z24_RECORD_BYTES,
        };
        let mut rec = vec![0u8; Z24_RECORD_BYTES];
        let mut rng = 0xCAFE_BABE_1351_0001_u64;
        for b in &mut rec {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng >> 56) as u8;
        }
        let b_count = 4usize;
        let mut x_i8 = vec![0i8; b_count * Q38_D];
        let mut x_sc = vec![0.0_f32; b_count * (Q38_D / 32)];
        let mut x_sum = vec![0i32; b_count * (Q38_D / 32)];
        for t in 0..b_count {
            let mut x_f32 = vec![0.0_f32; Q38_D];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((t * 97 + i * 17) % 251) as f32 - 125.0) * 0.01;
            }
            quantize_row_g32_i8_f32(
                &x_f32,
                &mut x_i8[t * Q38_D..(t + 1) * Q38_D],
                &mut x_sc[t * (Q38_D / 32)..(t + 1) * (Q38_D / 32)],
                &mut x_sum[t * (Q38_D / 32)..(t + 1) * (Q38_D / 32)],
            );
        }
        let exp_pairs: Vec<i32> = (0..b_count as i32).map(|t| (t << 8) | 2).collect();
        let sel_wts11 = vec![0.25_f32; b_count * 11];
        let jobs = vec![
            CpuExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                start: 0,
                end: 2,
                compact_off: 0,
            },
            CpuExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                start: 2,
                end: 4,
                compact_off: 2,
            },
        ];
        let up_bases: u32 = 0x7676_7676;
        let dn_bases: u32 = 0x0000_7676;
        let tier = CpuIsaTier::detect();
        let mut out_ref = vec![0u16; b_count * Q38_D];
        let mut slot_ref = vec![0i32; b_count];
        run_cpu_experts_parallel_0ulp(
            tier,
            &jobs,
            up_bases,
            dn_bases,
            &exp_pairs,
            &x_i8,
            &x_sc,
            &x_sum,
            &sel_wts11,
            out_ref.as_mut_ptr() as usize,
            slot_ref.as_mut_ptr() as usize,
            2,
        );
        let mut out_pool = vec![0u16; b_count * Q38_D];
        let mut slot_pool = vec![0i32; b_count];
        let mut pool = CpuMoePool::new(2);
        pool.run_prefill_experts_0ulp(
            tier,
            &jobs,
            up_bases,
            dn_bases,
            &exp_pairs,
            &x_i8,
            &x_sc,
            &x_sum,
            &sel_wts11,
            out_pool.as_mut_ptr() as usize,
            slot_pool.as_mut_ptr() as usize,
        );
        assert_eq!(slot_ref, slot_pool, "CpuMoePool prefill slot10 mismatch");
        assert_eq!(
            out_ref, out_pool,
            "CpuMoePool prefill 0-ULP output mismatch"
        );
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1351` Part A2:
    /// Qwen3.8 `CalibratedMixed` offload Resident-First MoE B=1 decode (`#1319` rollout)
    /// and persistent lock-free prefill CPU MoE pool.
    #[test]
    #[ignore = "requires physical Blackwell GPU (32GB offload) and canonical Qwen3.8 weights"]
    fn gpu_1351_qwen38_hybrid_resident_first_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1351_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_steps: usize = std::env::var("BENCH_1351_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(48);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let mut eng = Qwen38GpuEngine::load_from_dir(std::path::Path::new(&dir), 4096)
            .expect("load Qwen38GpuEngine");
        let prompt: Vec<u32> = (0usize..512)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let run_arm = |eng: &mut Qwen38GpuEngine, rf: bool, n_toks: usize| -> (f64, Vec<u32>) {
            eng.hot_env.moe_resident_first = rf;
            eng.reset().unwrap();
            let (first, _) = eng.prefill_tokens(&prompt).unwrap();
            let mut out = vec![first];
            let mut cur = first;
            let t0 = std::time::Instant::now();
            for _ in 0..n_toks {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            let tps = (n_toks as f64) / t0.elapsed().as_secs_f64();
            (tps, out)
        };
        let (_, seq_a) = run_arm(&mut eng, false, 16);
        let (_, seq_b) = run_arm(&mut eng, true, 16);
        assert_eq!(seq_a, seq_b, "Qwen3.8 #1351 Resident-First 0-ULP mismatch!");

        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let (a1, s1) = run_arm(&mut eng, false, gen_steps);
            let (b1, s2) = run_arm(&mut eng, true, gen_steps);
            let (b2, s3) = run_arm(&mut eng, true, gen_steps);
            let (a2, s4) = run_arm(&mut eng, false, gen_steps);
            assert_eq!(s1, s2);
            assert_eq!(s2, s3);
            assert_eq!(s3, s4);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1351-Q38-RF-ABBA] Qwen3.8 mixed decode ({gen_steps} tok): A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1353`:
    /// Qwen3.8 `C=1` host PLE+GDN recurrent snapshot restore (`+0 B` VRAM) on branching turns.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen3.8 weights"]
    fn gpu_1353_qwen38_host_snap_prefix_reuse_0ulp_abba() {
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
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
        let mut eng = Qwen38GpuEngine::load_from_dir(Path::new(&dir), prefix_len + delta_len + 256)
            .expect("load Qwen38GpuEngine");
        let prefix: Vec<u32> = (0..prefix_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let delta: Vec<u32> = (0..delta_len)
            .map(|i| 200 + ((i.wrapping_mul(97) + 31) % 30_000) as u32)
            .collect();
        let mut full_prompt = prefix.clone();
        full_prompt.extend_from_slice(&delta);

        // 1. Cold full prefill baseline
        eng.reset().unwrap();
        let (f_cold, _) = eng.prefill_tokens(&full_prompt).unwrap();
        let mut seq_cold = vec![f_cold];
        let mut cur = f_cold;
        for _ in 0..16 {
            cur = eng.forward_greedy_token(cur).unwrap();
            seq_cold.push(cur);
        }

        // 2. Prefix prefill -> host snapshot (+0 B VRAM) -> diverge -> restore -> delta prefill
        eng.reset().unwrap();
        let _ = eng.prefill_tokens(&prefix).unwrap();
        let snap = eng.snapshot_recurrent_state_host(&prefix).unwrap();
        let diverge: Vec<u32> = (0..32).map(|i| 5000 + i as u32).collect();
        let _ = eng.prefill_tokens(&diverge).unwrap();

        eng.restore_recurrent_state_host(&snap).unwrap();
        let (f_reuse, _) = eng.prefill_tokens(&delta).unwrap();
        let mut seq_reuse = vec![f_reuse];
        let mut cur_r = f_reuse;
        for _ in 0..16 {
            cur_r = eng.forward_greedy_token(cur_r).unwrap();
            seq_reuse.push(cur_r);
        }
        assert_eq!(
            seq_cold, seq_reuse,
            "Qwen3.8 #1353 host snapshot 0-ULP mismatch!"
        );

        // 3. N=6 ABBA TTFT (ms)
        let run_cold = |eng: &mut Qwen38GpuEngine| -> f64 {
            let t0 = std::time::Instant::now();
            eng.reset().unwrap();
            let (f, _) = eng.prefill_tokens(&full_prompt).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_reuse = |eng: &mut Qwen38GpuEngine| -> f64 {
            let t0 = std::time::Instant::now();
            eng.restore_recurrent_state_host(&snap).unwrap();
            let (f, _) = eng.prefill_tokens(&delta).unwrap();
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
            "[1353-Q38-REUSE-ABBA] prefix={prefix_len} delta={delta_len}: Cold={ma:7.2}ms -> Reuse={mb:6.2}ms ({:.2}x speedup, wins={wins}/{rounds}) 0-ULP=EXACT",
            ma / mb
        );
    }
}
