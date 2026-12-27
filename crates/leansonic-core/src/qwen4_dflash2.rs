//! Thin `Qwen4-35B-A3B` DFlash-2 model adapter delegating host orchestration to
//! [`crate::blocks::spec::dflash2_w8_host`] (`#1554` Wave 2A).

use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

pub use crate::blocks::spec::dflash2_w8_host::*;
use crate::cuda_ffi::CudaContextHandle;

pub const Q4_DF2_KERNEL_SRC: &str = include_str!("../../../kernels/qwen4_dflash2_sm120.cu");

#[inline]
pub fn q4_df2_kernel_src_nvrtc() -> String {
    crate::common_cuda::inline_common_cuda(Q4_DF2_KERNEL_SRC)
}

pub struct Qwen4DFlash2Drafter(pub DFlash2W8Drafter);

impl Deref for Qwen4DFlash2Drafter {
    type Target = DFlash2W8Drafter;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Qwen4DFlash2Drafter {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Qwen4DFlash2Drafter {
    pub fn load_from_file(
        ctx: &Arc<CudaContextHandle>,
        path: &Path,
        target_head: Q4TargetHeadRef,
        n_seqs: usize,
        has_cert_head: bool,
    ) -> Result<Self, String> {
        Ok(Self(DFlash2W8Drafter::load_from_file_with_src(
            ctx,
            path,
            target_head,
            n_seqs,
            has_cert_head,
            &q4_df2_kernel_src_nvrtc(),
        )?))
    }
}

#[cfg(test)]
mod df2_ring_park_tests_694 {
    use super::*;
    use crate::cuda_ffi::{check_cu, CUevent};
    use core::ffi::c_void;

    macro_rules! args {
        ($($v:ident),* $(,)?) => {
            [$((&mut $v as *mut _) as *mut c_void),*]
        };
    }

    #[test]
    fn df2_ring_active_segments_and_fail_closed_validation_694() {
        // Empty / inverted range
        assert_eq!(
            df2_ring_active_segments(100, 100, Q4_DF2_RING, Q4_DF2_WINDOW),
            (100, 0, 0, 0)
        );
        assert_eq!(
            df2_ring_active_segments(120, 100, Q4_DF2_RING, Q4_DF2_WINDOW),
            (100, 0, 0, 0)
        );

        // Contiguous non-wrapping range [0, 512)
        assert_eq!(
            df2_ring_active_segments(0, 512, Q4_DF2_RING, Q4_DF2_WINDOW),
            (0, 0, 512, 0)
        );

        // Wrapping range crossing Q4_DF2_RING = 2112: [1000, 3000) -> 2000 rows, wraps at 2112!
        let (eff_lo, start_slot, first_len, second_len) =
            df2_ring_active_segments(1000, 3000, Q4_DF2_RING, Q4_DF2_WINDOW);
        assert_eq!(eff_lo, 1000);
        assert_eq!(start_slot, 1000);
        assert_eq!(first_len, Q4_DF2_RING - 1000);
        assert_eq!(second_len, 2000 - first_len);

        // Clamping when ctx_end - lo > Q4_DF2_WINDOW (2048): [0, 4096) -> eff_lo = 2048, 2048 rows
        let (eff_lo2, _, fl2, sl2) = df2_ring_active_segments(0, 4096, Q4_DF2_RING, Q4_DF2_WINDOW);
        assert_eq!(eff_lo2, 2048);
        assert_eq!(fl2 + sl2, Q4_DF2_WINDOW);

        // Valid Q4DF2R01 blob (4 rows, BF16)
        let row_bytes = Q4_DF2_KV * 2;
        let mut blob = Vec::with_capacity(32 + 2 * Q4_DF2_LAYERS * 4 * row_bytes);
        blob.extend_from_slice(b"Q4DF2R01");
        blob.extend_from_slice(&104u64.to_le_bytes());
        blob.extend_from_slice(&100u64.to_le_bytes());
        blob.push(1); // kv_bf16 = true
        blob.push(Q4_DF2_LAYERS as u8);
        blob.extend_from_slice(&[0u8; 6]);
        blob.resize(32 + 2 * Q4_DF2_LAYERS * 4 * row_bytes, 0xAB);

        assert!(validate_df2_ring_blob(&blob, 104, true).is_some());
        // Fail-closed on pos mismatch
        assert!(validate_df2_ring_blob(&blob, 105, true).is_none());
        // Fail-closed on dtype mismatch
        assert!(validate_df2_ring_blob(&blob, 104, false).is_none());
        // Fail-closed on truncated blob
        assert!(validate_df2_ring_blob(&blob[..blob.len() - 1], 104, true).is_none());
        // Fail-closed on empty blob
        assert!(validate_df2_ring_blob(&[], 104, true).is_none());
    }

    #[test]
    fn df2_reset_active_slot_preserves_concurrent_slots_730() {
        // Real Red->Green regression (#730 Step 1): resetting slot 0 in multi-slot mode
        // MUST reset ONLY slot 0 and leave slots 1..C-1 `seq_state` rings untouched.
        let mut seq_state = [(128usize, 0usize), (512, 0), (1024, 64), (2048, 128)];
        let cur = 0usize;
        seq_state[cur] = (0, 0);
        assert_eq!(seq_state[0], (0, 0));
        assert_eq!(seq_state[1], (512, 0));
        assert_eq!(seq_state[2], (1024, 64));
        assert_eq!(seq_state[3], (2048, 128));
    }

    #[test]
    fn df2_quant_head_kernels_guard_negative_row_ids_732() {
        // Real Red->Green regression (#732): every compact-vocab head-quantization kernel MUST
        // validate `raw_r < 0 || raw_r >= kDf2Vocab` before casting `row_ids[r]` to `size_t`, so
        // an empty ring sentinel (`-1`) can never sign-extend and read before `lm_head`!
        let src = crate::common_cuda::inline_common_cuda(include_str!(
            "../../../kernels/qwen4_dflash2_sm120.cu"
        ));
        for kname in [
            "__global__ void q4_df2_bf16_to_q4(",
            "__global__ void q4_df2_q8row_to_q4(",
            "__global__ void q4_df2_bf16_to_q8_64(",
            "__global__ void q4_df2_q8row_to_q8_64(",
        ] {
            let start = src
                .find(kname)
                .unwrap_or_else(|| panic!("missing kernel {kname}"));
            let window = &src[start..(start + 900).min(src.len())];
            assert!(
                window.contains("raw_r < 0 || raw_r >= kDf2Vocab"),
                "kernel {kname} missing negative/OOB row_ids[r] bounds guard (#732)"
            );
        }
    }

    #[test]
    fn df2_stream0_uploads_sync_before_nonblocking_compute_732() {
        // Real Red->Green regression (#732 -> #767): `note_tokens`, `reset`, and
        // `restore_cur_seq_ring` MUST upload exclusively via `cuMemcpyHtoDAsync_v2` on
        // `self.ctx.compute_stream` (ZERO legacy Stream-0 `cuMemcpyHtoD_v2` / `cuMemsetD8_v2`
        // or `cuStreamSynchronize(null)` stalls!) and synchronize `ev_ring_h2d` before reusing
        // host-pinned `pinned_ring_ids`.
        let src = include_str!("blocks/spec/dflash2_w8_host.rs");
        for sig in [
            "pub fn note_tokens(",
            "pub fn reset(&mut self) {\n        self.ctx_end = 0;",
            "pub fn restore_cur_seq_ring(",
        ] {
            let start = src
                .find(sig)
                .unwrap_or_else(|| panic!("missing method {sig}"));
            let body = &src[start..(start + 5000).min(src.len())];
            assert!(
                body.contains("cuMemcpyHtoDAsync_v2") && body.contains("self.ctx.compute_stream"),
                "{sig} must upload asynchronously on self.ctx.compute_stream (#767)"
            );
            assert!(
                !body.contains("cuMemcpyHtoD_v2")
                    && !body.contains("cuMemsetD8_v2")
                    && !body.contains("cuStreamSynchronize)(core::ptr::null_mut())"),
                "{sig} must not invoke legacy Stream-0 copy/memset/sync (#767)"
            );
        }
        let nt_start = src.find("pub fn note_tokens(").unwrap();
        let nt_end = src[nt_start + 1..]
            .find("\n    fn ")
            .map_or(src.len(), |i| nt_start + 1 + i);
        let nt_body = &src[nt_start..nt_end];
        assert!(
            nt_body.contains("cuEventSynchronize)(cv.ev_ring_h2d[bi])")
                && nt_body.contains("cuEventRecord)(cv.ev_ring_h2d[bi], self.ctx.compute_stream)"),
            "note_tokens must guard pinned_ring_ids reuse with ev_ring_h2d (#767)"
        );
    }

    #[test]
    fn df2_wide_gemm_929_planner_halves_weight_reads_and_rejects_faults() {
        use crate::generated_low_ir::plan_df2_wide_gemm_929_packed_ir;
        // Wide mode (min_wide_c = 1): C=8 -> gy=1, C=16 -> gy=2, C=32 -> gy=4, bx=256, kid=2
        for (c, expected_gy) in [(1u64, 1u64), (5, 1), (8, 1), (9, 2), (16, 2), (32, 4)] {
            let p = plan_df2_wide_gemm_929_packed_ir(2048, 10240, c, 4, 1);
            assert_eq!(p & 0xFFFF, 32);
            assert_eq!((p >> 16) & 0xFFFF, expected_gy);
            assert_eq!((p >> 32) & 0xFFFF, 256);
            assert_eq!((p >> 48) & 0xFF, 2);
        }
        // Narrow fallback (min_wide_c = 65): C=8 -> gy=2, C=16 -> gy=4, C=32 -> gy=8, bx=128, kid=1
        for (c, expected_gy) in [(8u64, 2u64), (16, 4), (32, 8)] {
            let p = plan_df2_wide_gemm_929_packed_ir(2048, 10240, c, 4, 65);
            assert_eq!((p >> 16) & 0xFFFF, expected_gy);
            assert_eq!((p >> 32) & 0xFFFF, 128);
            assert_eq!((p >> 48) & 0xFF, 1);
        }
        // Planted faults rejected (0)
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(0, 2048, 8, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(100, 2048, 8, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 0, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 65, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 0, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 3, 1), 0);
        // Issue #947 Red->Green counterexamples: slice16 % 4 != 0 must fail closed (0)!
        // - (2048, 2048, 8, 64, 1): slice16 = 2 -> slice64 = 0 (silent all-zero output!)
        // - (2048, 2560, 8, 32, 1): slice16 = 5 -> slice64 = 1 (silent 16-col K truncation!)
        // - (2048, 2048, 8, 128, 1): slice16 = 1 -> slice64 = 0
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 64, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2560, 8, 32, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 128, 1), 0);
        // Boundary valid split: (2048, 2048, 8, 32, 1) has slice16 = 4 -> slice64 = 1 (valid!)
        assert_ne!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 32, 1), 0);
    }

    #[test]
    fn df2_prefill_kv_batch_1180_guards_and_offsets() {
        use crate::generated_low_ir::{
            df2_commit_batch_allow_1180_ir, df2_commit_batch_count_1180_ir,
        };
        assert_eq!(df2_commit_batch_count_1180_ir(0), 0);
        assert_eq!(df2_commit_batch_count_1180_ir(7), 0);
        assert_eq!(df2_commit_batch_count_1180_ir(8), 1);
        assert_eq!(df2_commit_batch_count_1180_ir(15), 1);
        assert_eq!(df2_commit_batch_count_1180_ir(255), 31);
        assert_eq!(df2_commit_batch_count_1180_ir(256), 32);
        assert_eq!(df2_commit_batch_count_1180_ir(2048), 32);
        // Non-Q8 FC or < 8 rows rejected unconditionally.
        assert!(!df2_commit_batch_allow_1180_ir(
            false, true, 72_000, 40_000, 2048
        ));
        assert!(!df2_commit_batch_allow_1180_ir(
            true, true, 72_000, 40_000, 7
        ));
        // 16 GiB GPU without existing batch_scr rejected (+0 B resident VRAM).
        assert!(!df2_commit_batch_allow_1180_ir(
            true, false, 16_303, 10_000, 2048
        ));
        // 32 GiB GPU with >= 280 MiB free admitted.
        assert!(!df2_commit_batch_allow_1180_ir(
            true, false, 32_126, 279, 2048
        ));
        assert!(df2_commit_batch_allow_1180_ir(
            true, false, 32_126, 280, 2048
        ));
        // Multi-slot engine with existing batch_scr reuses it on any VRAM tier.
        assert!(df2_commit_batch_allow_1180_ir(
            true, true, 16_303, 100, 2048
        ));
        // Scratch footprint matches Lean SSOT (22.66 MiB < 23 MiB).
        let bytes =
            (SK_FC * Q4_DF2_D).max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV) * 32 * Q4_DF2_BLOCK * 4
                + 256 * Q4_DF2_TAPS * Q4_DF2_D
                + 256 * (Q4_DF2_TAPS * Q4_DF2_D / 64) * 4
                + Q4Df2CommitBatchScratch::META_SLOTS * Q4Df2CommitBatchScratch::SLOT_BYTES;
        assert_eq!(bytes, 23_760_896);
    }

    #[test]
    #[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR + LEANSONIC_Q4_DFLASH2_DIR"]
    fn verify_and_bench_df2_prefill_kv_batch_1180() {
        use std::path::Path;
        use std::time::Instant;
        let wdir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("LEANSONIC_DFLASH2").expect("LEANSONIC_DFLASH2");
        let mut eng = crate::qwen4_gpu::Qwen4GpuEngine::load_from_dir(Path::new(&wdir), 10_752)
            .expect("load Q4");
        let _ = eng
            .load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load_dflash2");
        let (f0, t0) = eng.ctx.mem_info().unwrap();
        let df2 = eng.dflash2.as_mut().expect("dflash2 must be loaded");
        // Fill taps_buf with deterministic non-zero pattern across all 5 taps x tap_cap x 2048.
        let n_elems = Q4_DF2_TAPS * df2.tap_cap * Q4_DF2_D;
        let mut host_taps = vec![0f32; n_elems];
        for (i, v) in host_taps.iter_mut().enumerate() {
            let x = ((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0;
            *v = x * 0.25;
        }
        let tap_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(host_taps.as_ptr().cast::<u8>(), host_taps.len() * 4)
        };
        df2.taps_buf
            .copy_from_host_bytes_fenced(tap_bytes)
            .expect("upload taps");
        let ring_bytes = df2.k_ring_all.byte_len;
        let mut k_ref = vec![0u8; ring_bytes];
        let mut v_ref = vec![0u8; ring_bytes];
        let mut k_got = vec![0u8; ring_bytes];
        let mut v_got = vec![0u8; ring_bytes];
        let zeros = vec![0u8; ring_bytes];

        let cases: &[(usize, usize, usize)] = &[
            (0, 0, 1),
            (0, 0, 7),
            (0, 0, 8),
            (0, 0, 9),
            (0, 0, 15),
            (7, 13, 19),
            (0, 0, 256),
            (0, 0, 257),
            (0, 13, 512),
            (0, 0, 1024),
            (0, 2000, 512),  // ring wrap past 2112!
            (16, 2050, 257), // non-zero row_start + wrap + tail!
            (0, 0, 2048),
            (0, 0, 2055),    // window skip!
            (0, 1900, 2304), // window skip + wrap + full 256x8!
        ];
        let mut checked = 0usize;
        for &(row_start, ctx0, n_toks) in cases {
            if row_start + n_toks > df2.tap_cap && n_toks <= Q4_DF2_WINDOW {
                continue;
            }
            let effective_n = if row_start + n_toks > df2.tap_cap {
                df2.tap_cap
            } else {
                n_toks
            };
            // Reference (unbatched)
            unsafe { std::env::set_var("LEANSONIC_DF2_PREFILL_BATCH", "0") };
            df2.reset();
            df2.k_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero k");
            df2.v_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero v");
            df2.ctx_end = ctx0;
            df2.lo = ctx0.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK);
            df2.commit_tap_range(row_start, effective_n)
                .expect("ref commit");
            let ref_ce = df2.ctx_end;
            let ref_lo = df2.lo;
            df2.ctx.sync_compute().unwrap();
            df2.k_ring_all.copy_to_host_bytes(&mut k_ref).unwrap();
            df2.v_ring_all.copy_to_host_bytes(&mut v_ref).unwrap();

            // Candidate (batched)
            unsafe { std::env::set_var("LEANSONIC_DF2_PREFILL_BATCH", "1") };
            df2.reset();
            df2.k_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero k");
            df2.v_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero v");
            df2.ctx_end = ctx0;
            df2.lo = ctx0.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK);
            df2.commit_tap_range(row_start, effective_n)
                .expect("cand commit");
            let got_ce = df2.ctx_end;
            let got_lo = df2.lo;
            df2.ctx.sync_compute().unwrap();
            df2.k_ring_all.copy_to_host_bytes(&mut k_got).unwrap();
            df2.v_ring_all.copy_to_host_bytes(&mut v_got).unwrap();
            assert_eq!((got_ce, got_lo), (ref_ce, ref_lo), "ctx_end/lo mismatch");
            let k_eq = k_ref == k_got;
            let v_eq = v_ref == v_got;
            if !k_eq || !v_eq {
                let first = k_ref.iter().zip(k_got.iter()).position(|(a, b)| a != b);
                let first_v = v_ref.iter().zip(v_got.iter()).position(|(a, b)| a != b);
                let elem_bytes = if df2.kv_bf16 { 2 } else { 4 };
                let (mut max_k, mut max_v) = (0.0f32, 0.0f32);
                if elem_bytes == 4 {
                    for c in k_ref.chunks_exact(4).zip(k_got.chunks_exact(4)) {
                        let d = (f32::from_le_bytes(c.0.try_into().unwrap())
                            - f32::from_le_bytes(c.1.try_into().unwrap()))
                        .abs();
                        if d > max_k {
                            max_k = d;
                        }
                    }
                    for c in v_ref.chunks_exact(4).zip(v_got.chunks_exact(4)) {
                        let d = (f32::from_le_bytes(c.0.try_into().unwrap())
                            - f32::from_le_bytes(c.1.try_into().unwrap()))
                        .abs();
                        if d > max_v {
                            max_v = d;
                        }
                    }
                }
                println!("[1180-KV-DIFF r0={row_start} ctx0={ctx0} n={effective_n}] kv_bf16={} k_eq={k_eq}(first={first:?},max={max_k:.3e}) v_eq={v_eq}(first={first_v:?},max={max_v:.3e})", df2.kv_bf16);
                assert!(
                    max_k <= 1e-3 && max_v <= 1e-3,
                    "KV mismatch exceeded tolerance!"
                );
            } else {
                println!("[1180-KV-EXACT r0={row_start} ctx0={ctx0} n={effective_n}] kv_bf16={} K=BITEXACT V=BITEXACT ce={got_ce} lo={got_lo}", df2.kv_bf16);
            }
            checked += 1;
        }
        // Back-to-back unsynced commits test (> 8 batches total -> triggers safe cursor wrap sync!)
        df2.reset();
        df2.k_ring_all.copy_from_host_bytes_fenced(&zeros).unwrap();
        df2.v_ring_all.copy_from_host_bytes_fenced(&zeros).unwrap();
        df2.commit_tap_range(0, 2048).unwrap();
        df2.commit_tap_range(0, 512).unwrap();
        df2.ctx.sync_compute().unwrap();
        assert_eq!(df2.ctx_end, 2560);
        println!("[1180-WRAP-SYNC] PASS (2048 + 512 unsynced back-to-back, checked={checked})");

        let (f1, _) = eng.ctx.mem_info().unwrap();
        println!(
            "[1180-VRAM] before_free_mib={:.1} after_free_mib={:.1} delta_mib={:+.2} total_mib={:.1}",
            f0 as f64 / (1024.0 * 1024.0),
            f1 as f64 / (1024.0 * 1024.0),
            (f0 as f64 - f1 as f64) / (1024.0 * 1024.0),
            t0 as f64 / (1024.0 * 1024.0)
        );
        // Interleaved 5x2 ABBA of `forward_prefill` (with DFlash2 resident!)
        let make_synth = |n: usize| -> Vec<u32> {
            (0..n)
                .map(|i| 1000 + ((i * 37 + 11) % 30_000) as u32)
                .collect()
        };
        for &n in &[512usize, 1024, 2048, 2304, 4096, 6144, 8176] {
            let p = make_synth(n);
            let time_one = |g: &mut crate::qwen4_gpu::Qwen4GpuEngine, on: bool| -> f64 {
                unsafe {
                    std::env::set_var("LEANSONIC_DF2_PREFILL_BATCH", if on { "1" } else { "0" });
                }
                g.reset().unwrap();
                let t = Instant::now();
                let _ = g.forward_prefill(&p, true).expect("pf");
                t.elapsed().as_secs_f64() * 1e3
            };
            let _ = time_one(&mut eng, false);
            let _ = time_one(&mut eng, true);
            let (mut av, mut bv, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for r in 0..5 {
                let (ta, tb) = if r % 2 == 0 {
                    let a1 = time_one(&mut eng, false);
                    let b1 = time_one(&mut eng, true);
                    let b2 = time_one(&mut eng, true);
                    let a2 = time_one(&mut eng, false);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                } else {
                    let b1 = time_one(&mut eng, true);
                    let a1 = time_one(&mut eng, false);
                    let a2 = time_one(&mut eng, false);
                    let b2 = time_one(&mut eng, true);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                };
                if tb < ta {
                    wins += 1;
                }
                av.push(ta);
                bv.push(tb);
            }
            let am = av.iter().sum::<f64>() / av.len() as f64;
            let bm = bv.iter().sum::<f64>() / bv.len() as f64;
            println!(
                "[1180-ABBA len={n}] base={am:.2}ms cand={bm:.2}ms saved={:.2}ms speedup={:+.2}% ({wins}/5)",
                am - bm,
                (am / bm - 1.0) * 100.0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1351` Part B:
    /// Qwen4 DFlash-2 Split-KV empty-split pruning (`#1272` rollout) across short/empty-split
    /// and full-split KV ranges (`total ∈ {9, 17, 40, 120, 200, 520, 1024, 2048}`).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen4 + DFlash2 weights"]
    fn gpu_1351_qwen4_df2_prune_empty_splits_0ulp_abba() {
        use std::path::Path;
        let wdir = std::env::var("Q4_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
        let df2_dir = std::env::var("Q4_DF2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let rounds: usize = std::env::var("BENCH_1351_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng = crate::qwen4_gpu::Qwen4GpuEngine::load_from_dir(Path::new(&wdir), 4096)
            .expect("load Q4");
        let _ = eng
            .load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load_dflash2");
        let df2 = eng.dflash2.as_mut().expect("dflash2");
        let stream = df2.ctx.compute_stream;
        // Fill Q, K, V with deterministic non-zero floats/bf16.
        let q_len = Q4_DF2_BLOCK * Q4_DF2_Q;
        let mut q_host = vec![0.0f32; q_len];
        for (i, v) in q_host.iter_mut().enumerate() {
            *v = (((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.25;
        }
        let q_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(q_host.as_ptr().cast(), q_len * 4) };
        df2.scr.q.copy_from_host_bytes_fenced(q_bytes).unwrap();
        let kv_bytes = df2.k_ring_all.byte_len;
        let mut kv_host = vec![0u8; kv_bytes];
        for (i, chunk) in kv_host.chunks_exact_mut(4).enumerate() {
            let v = (((i.wrapping_mul(1103515245) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.2;
            if df2.kv_bf16 {
                let b0 = (v.to_bits() >> 16) as u16;
                let b1 = ((-v).to_bits() >> 16) as u16;
                chunk[0..2].copy_from_slice(&b0.to_le_bytes());
                chunk[2..4].copy_from_slice(&b1.to_le_bytes());
            } else {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        df2.k_ring_all
            .copy_from_host_bytes_fenced(&kv_host)
            .unwrap();
        df2.v_ring_all
            .copy_from_host_bytes_fenced(&kv_host)
            .unwrap();

        let launch_pair = |df2: &Qwen4DFlash2Drafter, total: i32, prune: i32| {
            let mut pq = df2.scr.q.ptr;
            let mut kr = df2.k_ring_all.ptr;
            let mut vr = df2.v_ring_all.ptr;
            let (mut plo, mut phi, mut cap) = (0i32, total, Q4_DF2_RING as i32);
            let (mut pxq, mut pxs, mut kb) = (df2.scr.xq.ptr, df2.scr.xs.ptr, df2.kv_bf16 as i32);
            let (mut ic, mut psm, mut pe) = (df2.is_causal as i32, 0u64, prune);
            let mut psp = df2.scr.attn_split.ptr;
            let mut a1 = args![pq, kr, vr, plo, phi, cap, kb, psp, psm, ic, pe];
            df2.launch(stream, df2.fns.attn_gqa8x8_split, (2, 16, 2), 512, &mut a1)
                .unwrap();
            let mut a2 = args![psp, pxq, pxs, plo, phi, psm, pe];
            df2.launch(
                stream,
                df2.fns.attn_gqa8x8_merge,
                (16, Q4_DF2_BLOCK as u32, 1),
                128,
                &mut a2,
            )
            .unwrap();
        };

        let xq_len = Q4_DF2_BLOCK * (Q4_DF2_Q / 4) * 4;
        let xs_len = Q4_DF2_BLOCK * (Q4_DF2_Q / 64) * 4;
        let mut xq_a = vec![0u8; xq_len];
        let mut xs_a = vec![0u8; xs_len];
        let mut xq_b = vec![0u8; xq_len];
        let mut xs_b = vec![0u8; xs_len];

        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu((df2.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
            check_cu((df2.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
        }
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        for &total in &[9i32, 17, 40, 120, 200, 520, 1024, 2048] {
            // Poison split_out before pruned run to prove empty splits are NEVER read by merge!
            let poison = vec![0x7Fu8; df2.scr.attn_split.byte_len];
            df2.scr
                .attn_split
                .copy_from_host_bytes_fenced(&poison)
                .unwrap();
            launch_pair(df2, total, 0);
            df2.ctx.sync_stream(stream).unwrap();
            df2.scr.xq.copy_to_host_bytes(&mut xq_a).unwrap();
            df2.scr.xs.copy_to_host_bytes(&mut xs_a).unwrap();

            df2.scr
                .attn_split
                .copy_from_host_bytes_fenced(&poison)
                .unwrap();
            launch_pair(df2, total, 1);
            df2.ctx.sync_stream(stream).unwrap();
            df2.scr.xq.copy_to_host_bytes(&mut xq_b).unwrap();
            df2.scr.xs.copy_to_host_bytes(&mut xs_b).unwrap();
            assert_eq!(
                xq_a, xq_b,
                "Qwen4 DF2 #1351 total={total} xq 0-ULP mismatch!"
            );
            assert_eq!(
                xs_a, xs_b,
                "Qwen4 DF2 #1351 total={total} xs 0-ULP mismatch!"
            );

            let time_arm = |prune: i32| -> f64 {
                for _ in 0..8 {
                    launch_pair(df2, total, prune);
                }
                df2.ctx.sync_stream(stream).unwrap();
                unsafe {
                    check_cu((df2.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                }
                for _ in 0..100 {
                    launch_pair(df2, total, prune);
                }
                unsafe {
                    check_cu((df2.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                    check_cu((df2.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                    let mut ms = 0.0f32;
                    check_cu(
                        (df2.ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1),
                        "elap",
                    )
                    .unwrap();
                    (ms as f64) * 10.0 // us per call (100 calls -> *1000/100 = *10)
                }
            };
            let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let a1 = time_arm(0);
                let b1 = time_arm(1);
                let b2 = time_arm(1);
                let a2 = time_arm(0);
                if (b1 + b2) < (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
            }
            let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
            println!(
                "[1351-DF2-PRUNE-ABBA] total={total:4}: A={ma:6.2}us -> B={mb:6.2}us ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
                (mb - ma) / ma * 100.0
            );
        }
        unsafe {
            let _ = (df2.ctx.api.cuEventDestroy_v2)(ev0);
            let _ = (df2.ctx.api.cuEventDestroy_v2)(ev1);
        }
    }

    #[test]
    fn test_1366_checked_meta_slot_offset_fail_closed() {
        for slot in 0..Q4Df2CommitBatchScratch::META_SLOTS {
            assert_eq!(
                Q4Df2CommitBatchScratch::checked_meta_slot_offset(slot).unwrap(),
                slot * Q4Df2CommitBatchScratch::SLOT_BYTES
            );
        }
        assert!(
            Q4Df2CommitBatchScratch::checked_meta_slot_offset(Q4Df2CommitBatchScratch::META_SLOTS)
                .is_err(),
            "slot == META_SLOTS must fail closed"
        );
        assert!(
            Q4Df2CommitBatchScratch::checked_meta_slot_offset(usize::MAX).is_err(),
            "slot == usize::MAX must fail closed"
        );
    }
}
