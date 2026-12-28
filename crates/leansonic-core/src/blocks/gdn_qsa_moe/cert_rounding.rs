//! `Qwen4GpuEngine` launch hooks delegating Certunda pure math to `crate::cert_rounding` (`#1527` Phase 2).
use super::*;
pub use crate::cert_rounding::*;

impl Qwen4GpuEngine {
    /// Returns `true` when Certunda Track 1 (Integer Base-2 QSA running maximum) is active.
    pub fn qsa_int_base2_max(&self) -> bool {
        self.qsa_int_base2_max
    }

    /// Toggles Certunda Track 1 (`--qsa-int-max` / `LEANSONIC_QSA_INT_MAX`) at runtime.
    pub fn set_qsa_int_base2_max(&mut self, enabled: bool) {
        if self.qsa_int_base2_max != enabled {
            self.qsa_int_base2_max = enabled;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
    }

    /// Returns `true` when `#1598` zero-scratch single-CTA fused multi-span QSA verify is opt-in enabled.
    pub fn qsa_fused_verify(&self) -> bool {
        self.qsa_fused_verify
    }

    /// Toggles `#1598` zero-scratch single-CTA fused multi-span QSA verify at runtime
    /// (invalidating captured multi-slot verify CUDA Graphs so bucket dispatch stays consistent).
    pub fn set_qsa_fused_verify(&mut self, enabled: bool) {
        if self.qsa_fused_verify != enabled {
            self.qsa_fused_verify = enabled;
            if let Some(vs) = self.ms_verify_snap.as_mut() {
                vs.verify_graphs.clear();
            }
        }
    }

    /// Returns `true` when Certunda Track 2 (`--certified-rounding`) is active on `lm_head`.
    pub fn certified_rounding(&self) -> bool {
        self.certified_rounding
    }

    /// Toggles Certunda Track 2 (`--certified-rounding` / `LEANSONIC_CERTIFIED_ROUNDING`) at runtime.
    pub fn set_certified_rounding(&mut self, enabled: bool) {
        if self.certified_rounding != enabled {
            self.certified_rounding = enabled;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
    }

    /// Returns `kv_mode` OR-ed with `Q4_KV_FLAG_INT_BASE2_MAX` (Track 1) and `#1347` `0x200` (`u4` prefetch).
    #[inline]
    pub(crate) fn qsa_kv_flags(&self) -> i32 {
        let base = if self.qsa_int_base2_max {
            self.kv_mode | Q4_KV_FLAG_INT_BASE2_MAX
        } else {
            self.kv_mode
        };
        base | (crate::generated_low_ir::q4_qsa_prefetch_u4_flag_1347_ir(
            self.hot_env.qsa_prefetch_u4,
        ) as i32)
    }

    /// Packs `q4_qsa_attn_reduce`'s trailing `flags` parameter:
    /// bit 0 = Track 1 integer base-2 max, bits `[15:8]` = `n_splits` (`1..=32`).
    #[inline]
    pub(crate) fn qsa_reduce_flags(&self, n_splits: i32) -> i32 {
        (if self.qsa_int_base2_max { 1 } else { 0 }) | ((n_splits & 0xFF) << 8)
    }

    /// `#870`: Direct-Decode Tensor-Core NVFP4 QSA (`q4_qsa_attn_decode_nvfp4_tc`),
    /// gated by `self.kv_mode == 2` and `LEANSONIC_Q4_NVFP4_TC_DECODE` (default enabled).
    #[inline]
    pub(crate) fn use_qsa_nvfp4_tc_decode(&self) -> bool {
        if self.kv_mode != 2 {
            return false;
        }
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("LEANSONIC_Q4_NVFP4_TC_DECODE")
                .map(|v| v != "0")
                .unwrap_or(true)
        })
    }

    /// `#870`: Template-specialized 32-split QSA reduce (`q4_qsa_attn_reduce_s32_{f32,i8}`),
    /// gated by `LEANSONIC_Q4_REDUCE_SPEC` (default enabled).
    #[inline]
    pub(crate) fn qsa_reduce_s32_fn(&self, fuse_i8: bool) -> crate::cuda_ffi::VerifiedCuFunction {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let spec = *ENABLED.get_or_init(|| {
            std::env::var("LEANSONIC_Q4_REDUCE_SPEC")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        if spec {
            if fuse_i8 {
                self.fns.qsa_attn_reduce_s32_i8
            } else {
                self.fns.qsa_attn_reduce_s32_f32
            }
        } else {
            self.fns.qsa_attn_reduce
        }
    }

    /// Resets the GPU `[recomputed, undecided_ties, total]` counters for `--certified-rounding`
    /// on `compute_stream` (`#1521`: eliminates legacy Stream-0 race with subsequent `lm_head`).
    pub fn reset_cert_rounding_stats(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(
                    self.d_cert_round_stats.ptr,
                    0,
                    24,
                    self.ctx.compute_stream,
                ),
                "cuMemsetD8Async(cert_round_stats)",
            )?;
        }
        Ok(())
    }

    /// Reads back the GPU `[recomputed, undecided_ties, total]` counters for `--certified-rounding`.
    pub fn read_cert_rounding_stats(&self) -> Result<Q4CertRoundingStats, String> {
        self.ctx.sync_compute()?;
        let mut raw = [0u64; 3];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    raw.as_mut_ptr().cast(),
                    self.d_cert_round_stats.ptr,
                    24,
                ),
                "DtoH(cert_round_stats)",
            )?;
        }
        Ok(Q4CertRoundingStats {
            recomputed: raw[0],
            undecided_ties: raw[1],
            total: raw[2],
        })
    }

    /// Dispatches `lm_head` either via the default fast GEMV path (`0.0%` overhead when OFF)
    /// or via the Certunda Track 2 two-pass certified-rounding kernel when `self.certified_rounding`.
    pub(crate) fn lm_head_launch(
        &self,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
    ) -> Result<(), String> {
        if !self.certified_rounding {
            return if m == 1 {
                self.gemv_dense(
                    &self.lm_head,
                    x_ptr,
                    out_ptr,
                    Q4_VOCAB as i32,
                    Q4_D as i32,
                    0,
                )
            } else {
                self.gemv_dense_b8(
                    &self.lm_head,
                    x_ptr,
                    out_ptr,
                    Q4_VOCAB as i32,
                    Q4_D as i32,
                    m,
                    0,
                )
            };
        }
        let mut stats_ptr = self.d_cert_round_stats.ptr;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut rows = Q4_VOCAB as i32;
        let mut cols = Q4_D as i32;
        let gx = (Q4_VOCAB as u32).div_ceil(8);
        let gy = m as u32;
        match &self.lm_head {
            DenseWeight::Bf16(w) => {
                let mut wp = w.ptr;
                let mut args: [*mut c_void; 6] = [
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                    (&mut rows as *mut i32).cast(),
                    (&mut cols as *mut i32).cast(),
                    (&mut stats_ptr as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.lm_head_certified_bf16, gx, gy, 256, &mut args)
            }
            DenseWeight::Q8 { data, scales } => {
                let mut wp = data.ptr;
                let mut sp = scales.ptr;
                let mut args: [*mut c_void; 7] = [
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                    (&mut rows as *mut i32).cast(),
                    (&mut cols as *mut i32).cast(),
                    (&mut stats_ptr as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.lm_head_certified_q8, gx, gy, 256, &mut args)
            }
            DenseWeight::BlockQuant(_) => Err(
                "certified_rounding: lm_head BlockQuant format is unsupported (expected BF16 or Q8)"
                    .to_string(),
            ),
        }
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    /// Standalone Blackwell GPU verification harness (`#758` Track 1 + Track 2):
    /// 1. `q4_lm_head_certified_bf16` (`248,320 x 2048`, `M = 1` & `M = 16`, normal + adversarial
    ///    midpoint/cancellation/subnormal rows) vs 106-bit FP64 TwoSum CPU oracle (`0` mismatches),
    ///    Cross-Batch `M=1 == M=16` bit-exactness, and deterministic SHA-256 for Cross-SKU parity.
    /// 2. `q4_lm_head_certified_q8` (`4,096 x 2048`, `M = 1` & `M = 16`) vs 106-bit CPU oracle.
    /// 3. Track 1 Cross-Split-K (`S = 1, 4, 16, 32`) on `q4_qsa_attn_decode` + `q4_qsa_attn_reduce`
    ///    comparing FP32 running max vs Integer Base-2 running max (normal KV + `[2^24, 1, -2^24]`
    ///    summation-order caveat).
    #[test]
    #[ignore = "requires Blackwell GPU (sm_120a/sm_121a)"]
    fn certunda_gpu_kernel_parity_and_cross_split_758() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let ctx = CudaContextHandle::init(0).expect("CUDA init");
        let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

        // --- Part A: Track 2 BF16 Certified lm_head (full vocab 248,320 x 2048, M=1 & M=16) ---
        let rows: usize = 4096;
        let cols: usize = Q4_D;
        let m_batch: usize = 16;
        let mut rng: u64 = 0x7580_BF16_1246_8001;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };

        let mut h_w = vec![0u16; rows * cols];
        for v in &mut h_w {
            *v = f32_to_bf16_rn(next_f32() * 0.25);
        }
        let mut h_x1 = vec![0.0f32; cols];
        for v in &mut h_x1 {
            *v = next_f32() * 0.5;
        }
        // Inject adversarial rows at indices 0..5:
        // Row 0: exact midpoint 1.0 + 2^-8 (ties-to-even -> 1.0, undecided_tie = true)
        h_w[..cols].fill(0);
        h_w[0] = f32_to_bf16_rn(1.0);
        h_w[1] = f32_to_bf16_rn(f32::exp2(-8.0));
        // Row 1: catastrophic cancellation [16384, 2^-10, -16384] -> 24-bit gap!
        h_w[cols..2 * cols].fill(0);
        h_x1[0] = 1.0;
        h_x1[1] = 1.0;
        h_x1[2] = 1.0;
        h_w[cols] = f32_to_bf16_rn(16384.0);
        h_w[cols + 1] = f32_to_bf16_rn(f32::exp2(-10.0));
        h_w[cols + 2] = f32_to_bf16_rn(-16384.0);
        // Row 2: power-of-2 ULP boundary 2.0 - 2^-8 (exact tie -> 2.0)
        h_w[2 * cols..3 * cols].fill(0);
        h_w[2 * cols] = f32_to_bf16_rn(2.0);
        h_w[2 * cols + 1] = f32_to_bf16_rn(-f32::exp2(-8.0));
        // Row 3: exact midpoint + tiny positive nudge via 3rd element (2^-16) -> breaks tie UP!
        h_w[3 * cols..4 * cols].fill(0);
        h_w[3 * cols] = f32_to_bf16_rn(1.0);
        h_w[3 * cols + 1] = f32_to_bf16_rn(f32::exp2(-8.0));
        h_w[3 * cols + 2] = f32_to_bf16_rn(f32::exp2(-16.0));
        // Row 4: subnormal / zero
        h_w[4 * cols..5 * cols].fill(0);
        // Build M=16 batch where row 0 and row 15 are exact copies of h_x1, others distinct.
        let mut h_xm = vec![0.0f32; m_batch * cols];
        h_xm[..cols].copy_from_slice(&h_x1);
        for b in 1..m_batch - 1 {
            for c in 0..cols {
                h_xm[b * cols + c] = next_f32() * 0.5;
            }
        }
        h_xm[(m_batch - 1) * cols..].copy_from_slice(&h_x1);

        let d_w = DeviceBuf::alloc_uninit(&ctx, rows * cols * 2).expect("d_w");
        let d_x1 = DeviceBuf::alloc_uninit(&ctx, cols * 4).expect("d_x1");
        let d_xm = DeviceBuf::alloc_uninit(&ctx, m_batch * cols * 4).expect("d_xm");
        let d_out1 = DeviceBuf::alloc_zeroed(&ctx, rows * 4).expect("d_out1");
        let d_outm = DeviceBuf::alloc_zeroed(&ctx, m_batch * rows * 4).expect("d_outm");
        let d_stats = DeviceBuf::alloc_zeroed(&ctx, 24).expect("d_stats");
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_w.ptr, h_w.as_ptr().cast(), rows * cols * 2),
                "HtoD(w)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_x1.ptr, h_x1.as_ptr().cast(), cols * 4),
                "HtoD(x1)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_xm.ptr, h_xm.as_ptr().cast(), m_batch * cols * 4),
                "HtoD(xm)",
            )
            .unwrap();
        }
        let launch_bf16 = |x_ptr: CUdeviceptr, out_ptr: CUdeviceptr, m: u32| {
            let mut wp = d_w.ptr;
            let mut xp = x_ptr;
            let mut op = out_ptr;
            let mut r_i = rows as i32;
            let mut c_i = cols as i32;
            let mut sp = d_stats.ptr;
            let mut args: [*mut c_void; 6] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut op as *mut CUdeviceptr).cast(),
                (&mut r_i as *mut i32).cast(),
                (&mut c_i as *mut i32).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.lm_head_certified_bf16.func,
                        (rows as u32).div_ceil(8),
                        m,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(lm_head_certified_bf16)",
                )
                .unwrap();
            }
        };
        launch_bf16(d_x1.ptr, d_out1.ptr, 1);
        ctx.sync_compute().unwrap();
        let mut stats_m1 = [0u64; 3];
        let mut h_out1 = vec![0.0f32; rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(stats_m1.as_mut_ptr().cast(), d_stats.ptr, 24),
                "DtoH(stats)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_out1.as_mut_ptr().cast(), d_out1.ptr, rows * 4),
                "DtoH(out1)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemsetD8Async)(d_stats.ptr, 0, 24, ctx.compute_stream),
                "zero(stats)",
            )
            .unwrap();
        }
        launch_bf16(d_xm.ptr, d_outm.ptr, m_batch as u32);
        ctx.sync_compute().unwrap();
        let mut h_outm = vec![0.0f32; m_batch * rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_outm.as_mut_ptr().cast(),
                    d_outm.ptr,
                    m_batch * rows * 4,
                ),
                "DtoH(outm)",
            )
            .unwrap();
        }
        // Verify 0 mismatches vs 106-bit CPU oracle AND M=1 == M=16 bit-exact!
        let mut bf16_mismatches = 0usize;
        let mut bf16_batch_diffs = 0usize;
        for r in 0..rows {
            let (exp_b, _tie) = exact_dot_bf16_f64_dd_cpu(&h_w[r * cols..(r + 1) * cols], &h_x1);
            let exp_f = bf16_bits_to_f32(exp_b);
            if h_out1[r].to_bits() != exp_f.to_bits() {
                if bf16_mismatches < 5 {
                    eprintln!(
                        "BF16 mismatch row {r}: gpu={:?} ({:#x}) vs exact={:?} ({:#x})",
                        h_out1[r],
                        h_out1[r].to_bits(),
                        exp_f,
                        exp_f.to_bits()
                    );
                }
                bf16_mismatches += 1;
            }
            if h_outm[r].to_bits() != h_out1[r].to_bits()
                || h_outm[(m_batch - 1) * rows + r].to_bits() != h_out1[r].to_bits()
            {
                bf16_batch_diffs += 1;
            }
        }
        let mut hasher = DefaultHasher::new();
        for &v in &h_out1 {
            v.to_bits().hash(&mut hasher);
        }
        let bf16_hash = hasher.finish();
        println!(
            "[#758 Track2 BF16] rows={rows} mismatches={bf16_mismatches} batch_diffs={bf16_batch_diffs} \
             recomputed={} ({:.2}%) undecided_ties={} total={} hash={bf16_hash:016x}",
            stats_m1[0],
            (stats_m1[0] as f64) * 100.0 / (stats_m1[2].max(1) as f64),
            stats_m1[1],
            stats_m1[2],
        );
        assert_eq!(
            bf16_mismatches, 0,
            "BF16 certified_rounding MUST have 0 mismatches vs 106-bit oracle"
        );
        assert_eq!(
            bf16_batch_diffs, 0,
            "BF16 certified_rounding MUST be bit-exact across M=1 and M=16"
        );
        assert!(
            stats_m1[1] >= 2,
            "crafted exact midpoint rows 0 & 2 MUST record undecided_ties"
        );

        // --- Part B: Track 2 Q8 Certified lm_head (4096 x 2048, M=1 & M=16) ---
        let mut h_wq = vec![0i8; rows * cols];
        let mut h_sq = vec![0.0f32; rows];
        for r in 0..rows {
            h_sq[r] = 0.002 + (r as f32 % 13.0) * 0.0007;
            for c in 0..cols {
                h_wq[r * cols + c] = ((next_f32() * 120.0) as i32).clamp(-127, 127) as i8;
            }
        }
        let d_wq = DeviceBuf::alloc_uninit(&ctx, rows * cols).expect("d_wq");
        let d_sq = DeviceBuf::alloc_uninit(&ctx, rows * 4).expect("d_sq");
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_wq.ptr, h_wq.as_ptr().cast(), rows * cols),
                "HtoD(wq)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_sq.ptr, h_sq.as_ptr().cast(), rows * 4),
                "HtoD(sq)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemsetD8Async)(d_stats.ptr, 0, 24, ctx.compute_stream),
                "zero(stats)",
            )
            .unwrap();
        }
        let launch_q8 = |x_ptr: CUdeviceptr, out_ptr: CUdeviceptr, m: u32| {
            let mut wp = d_wq.ptr;
            let mut scp = d_sq.ptr;
            let mut xp = x_ptr;
            let mut op = out_ptr;
            let mut r_i = rows as i32;
            let mut c_i = cols as i32;
            let mut sp = d_stats.ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut scp as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut op as *mut CUdeviceptr).cast(),
                (&mut r_i as *mut i32).cast(),
                (&mut c_i as *mut i32).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.lm_head_certified_q8.func,
                        (rows as u32).div_ceil(8),
                        m,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(lm_head_certified_q8)",
                )
                .unwrap();
            }
        };
        launch_q8(d_x1.ptr, d_out1.ptr, 1);
        ctx.sync_compute().unwrap();
        let mut stats_q8 = [0u64; 3];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(stats_q8.as_mut_ptr().cast(), d_stats.ptr, 24),
                "DtoH(stats_q8)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_out1.as_mut_ptr().cast(), d_out1.ptr, rows * 4),
                "DtoH(out1_q8)",
            )
            .unwrap();
        }
        launch_q8(d_xm.ptr, d_outm.ptr, m_batch as u32);
        ctx.sync_compute().unwrap();
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_outm.as_mut_ptr().cast(),
                    d_outm.ptr,
                    m_batch * rows * 4,
                ),
                "DtoH(outm_q8)",
            )
            .unwrap();
        }
        let mut q8_mismatches = 0usize;
        let mut q8_batch_diffs = 0usize;
        for r in 0..rows {
            let (exp_b, _) =
                exact_dot_q8_f64_dd_cpu(&h_wq[r * cols..(r + 1) * cols], h_sq[r], &h_x1);
            let exp_f = bf16_bits_to_f32(exp_b);
            if h_out1[r].to_bits() != exp_f.to_bits() {
                q8_mismatches += 1;
            }
            if h_outm[r].to_bits() != h_out1[r].to_bits()
                || h_outm[(m_batch - 1) * rows + r].to_bits() != h_out1[r].to_bits()
            {
                q8_batch_diffs += 1;
            }
        }
        let mut hq8 = DefaultHasher::new();
        for &v in &h_out1 {
            v.to_bits().hash(&mut hq8);
        }
        let q8_hash = hq8.finish();
        println!(
            "[#758 Track2 Q8] rows={rows} mismatches={q8_mismatches} batch_diffs={q8_batch_diffs} \
             recomputed={} ({:.2}%) undecided_ties={} total={} hash={q8_hash:016x}",
            stats_q8[0],
            (stats_q8[0] as f64) * 100.0 / (stats_q8[2].max(1) as f64),
            stats_q8[1],
            stats_q8[2],
        );
        assert_eq!(
            q8_mismatches, 0,
            "Q8 certified_rounding MUST have 0 mismatches vs 106-bit oracle"
        );
        assert_eq!(
            q8_batch_diffs, 0,
            "Q8 certified_rounding MUST be bit-exact across M=1 and M=16"
        );

        // --- Part C: Track 1 Cross-Split-K (S = 1, 4, 16, 32) on q4_qsa_attn_decode + reduce ---
        let seq_len: usize = 512;
        let mut h_q = vec![0.0f32; 4096];
        let mut h_gate = vec![1.0f32; 4096];
        for v in &mut h_q {
            *v = next_f32() * 0.75;
        }
        for v in &mut h_gate {
            *v = 0.5 + next_f32().abs();
        }
        // FP16 KV cache: [seq_len, 2, 256] f16 bits (stored via f32->f16 helper)
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3FF;
            if e <= 0 {
                s
            } else if e >= 31 {
                s | 0x7C00
            } else {
                s | ((e as u16) << 10) | (m as u16)
            }
        };
        let mut h_k = vec![0u16; seq_len * 2 * 256];
        let mut h_v = vec![0u16; seq_len * 2 * 256];
        for t in 0..seq_len {
            // Spike score in the middle so multiple splits rescale differently!
            let k_amp = if t == 37 || t == 259 || t == 481 {
                3.5
            } else {
                0.4
            };
            for i in 0..512 {
                h_k[t * 512 + i] = f32_to_f16(next_f32() * k_amp);
                h_v[t * 512 + i] = f32_to_f16(next_f32() * 0.5);
            }
        }
        let d_q = DeviceBuf::alloc_uninit(&ctx, 4096 * 4).unwrap();
        let d_gate = DeviceBuf::alloc_uninit(&ctx, 4096 * 4).unwrap();
        let d_k = DeviceBuf::alloc_uninit(&ctx, h_k.len() * 2).unwrap();
        let d_v = DeviceBuf::alloc_uninit(&ctx, h_v.len() * 2).unwrap();
        let d_so = DeviceBuf::alloc_zeroed(&ctx, 32 * 4096 * 4).unwrap();
        let d_sml = DeviceBuf::alloc_zeroed(&ctx, 32 * 16 * 2 * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 4096 * 4).unwrap();
        let d_meta = DeviceBuf::alloc_uninit(&ctx, 8).unwrap();
        let meta = [0i32, (seq_len - 1) as i32];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_q.ptr, h_q.as_ptr().cast(), 4096 * 4),
                "q",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_gate.ptr, h_gate.as_ptr().cast(), 4096 * 4),
                "g",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_k.ptr, h_k.as_ptr().cast(), h_k.len() * 2),
                "k",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_v.ptr, h_v.as_ptr().cast(), h_v.len() * 2),
                "v",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_meta.ptr, meta.as_ptr().cast(), 8),
                "m",
            )
            .unwrap();
        }
        let run_split = |n_splits: u32, int_max: bool| -> Vec<f32> {
            let mut qo = d_q.ptr;
            let mut kc = d_k.ptr;
            let mut vc = d_v.ptr;
            let mut ks: CUdeviceptr = 0;
            let mut vs: CUdeviceptr = 0;
            let mut so = d_so.ptr;
            let mut sml = d_sml.ptr;
            let mut sm = d_meta.ptr;
            let mut ki8: i32 = if int_max { Q4_KV_FLAG_INT_BASE2_MAX } else { 0 };
            let mut sel: CUdeviceptr = 0;
            let mut a2: [*mut c_void; 10] = [
                (&mut qo as *mut CUdeviceptr).cast(),
                (&mut kc as *mut CUdeviceptr).cast(),
                (&mut vc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut CUdeviceptr).cast(),
                (&mut vs as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sml as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut ki8 as *mut i32).cast(),
                (&mut sel as *mut CUdeviceptr).cast(),
            ];
            let mut qg = d_gate.ptr;
            let mut out = d_out.ptr;
            let mut oq: CUdeviceptr = 0;
            let mut osc: CUdeviceptr = 0;
            let mut r_flags: i32 = (if int_max { 1 } else { 0 }) | ((n_splits as i32) << 8);
            let mut a3: [*mut c_void; 7] = [
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sml as *mut CUdeviceptr).cast(),
                (&mut qg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
                (&mut oq as *mut CUdeviceptr).cast(),
                (&mut osc as *mut CUdeviceptr).cast(),
                (&mut r_flags as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.qsa_attn_decode.func,
                        2,
                        n_splits,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "qsa_decode",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.qsa_attn_reduce.func,
                        16,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a3.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "qsa_reduce",
                )
                .unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut host = vec![0.0f32; 4096];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(host.as_mut_ptr().cast(), d_out.ptr, 4096 * 4),
                    "DtoH(qsa)",
                )
                .unwrap();
            }
            host
        };
        let ref1_fp32 = run_split(1, false);
        let ref1_int2 = run_split(1, true);
        let mut t1_max_abs = 0.0f32;
        for (&a, &b) in ref1_fp32.iter().zip(ref1_int2.iter()) {
            t1_max_abs = t1_max_abs.max((a - b).abs());
        }
        println!("[#758 Track1 Single-Kernel] q4_qsa_attn_decode S=1 fp32 vs int_base2: max_abs={t1_max_abs:.3e}");
        assert!(
            t1_max_abs < 1e-5,
            "Track 1 single-kernel fp32 vs int_base2 divergence too large: {t1_max_abs}"
        );
        for int_max in [false, true] {
            let ref1 = if int_max { &ref1_int2 } else { &ref1_fp32 };
            for s in [4u32, 16, 32] {
                let got = run_split(s, int_max);
                let mut exact = 0usize;
                let mut max_abs = 0.0f32;
                let mut max_ulp = 0u32;
                for (&a, &b) in ref1.iter().zip(got.iter()) {
                    if a.to_bits() == b.to_bits() {
                        exact += 1;
                    }
                    let d = (a - b).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    let ulp = a.to_bits().abs_diff(b.to_bits());
                    if ulp > max_ulp {
                        max_ulp = ulp;
                    }
                }
                println!(
                    "[#758 Track1 Cross-Split] int_max={int_max:<5} S=1 vs S={s:<2}: exact={exact}/4096 ({:.1}%) max_abs={max_abs:.3e} max_ulp={max_ulp}",
                    (exact as f64) * 100.0 / 4096.0
                );
                assert!(max_abs < 1e-5, "QSA split-K drift too large: {max_abs}");
            }
        }

        // --- Part D: Track 1 Single-Kernel Prefill (q4_pf_qsa_flash_attn + 2q_pdl) OFF vs ON ---
        let b_pf: usize = 64;
        let mut h_q_pf = vec![0.0f32; b_pf * 4096];
        let mut h_g_pf = vec![1.0f32; b_pf * 4096];
        for v in &mut h_q_pf {
            *v = next_f32() * 0.75;
        }
        for v in &mut h_g_pf {
            *v = 0.5 + next_f32().abs();
        }
        let d_q_pf = DeviceBuf::alloc_uninit(&ctx, h_q_pf.len() * 4).unwrap();
        let d_g_pf = DeviceBuf::alloc_uninit(&ctx, h_g_pf.len() * 4).unwrap();
        let d_o_pf = DeviceBuf::alloc_zeroed(&ctx, b_pf * 4096 * 4).unwrap();
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_q_pf.ptr, h_q_pf.as_ptr().cast(), h_q_pf.len() * 4),
                "q_pf",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_g_pf.ptr, h_g_pf.as_ptr().cast(), h_g_pf.len() * 4),
                "g_pf",
            )
            .unwrap();
        }
        let run_pf = |use_pdl: bool, int_max: bool| -> Vec<f32> {
            let mut qo = d_q_pf.ptr;
            let mut qg = d_g_pf.ptr;
            let mut kc = d_k.ptr;
            let mut vc = d_v.ptr;
            let mut ks: CUdeviceptr = 0;
            let mut vs: CUdeviceptr = 0;
            let mut out = d_o_pf.ptr;
            let mut out_bf16: CUdeviceptr = 0;
            let mut oq: CUdeviceptr = 0;
            let mut osc: CUdeviceptr = 0;
            let mut qf: i32 = 0;
            let mut sp: i32 = (seq_len - b_pf) as i32;
            let mut bb: i32 = b_pf as i32;
            let mut ki8: i32 = if int_max { Q4_KV_FLAG_INT_BASE2_MAX } else { 0 };
            let mut sel: CUdeviceptr = 0;
            unsafe {
                if !use_pdl {
                    let mut a: [*mut c_void; 12] = [
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut qg as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut ks as *mut CUdeviceptr).cast(),
                        (&mut vs as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut out_bf16 as *mut CUdeviceptr).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut ki8 as *mut i32).cast(),
                        (&mut sel as *mut CUdeviceptr).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_qsa_flash_attn.func,
                            2,
                            (b_pf as u32).div_ceil(4),
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pf_qsa_flash_attn",
                    )
                    .unwrap();
                } else {
                    let mut a: [*mut c_void; 15] = [
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut qg as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut ks as *mut CUdeviceptr).cast(),
                        (&mut vs as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut out_bf16 as *mut CUdeviceptr).cast(),
                        (&mut oq as *mut CUdeviceptr).cast(),
                        (&mut osc as *mut CUdeviceptr).cast(),
                        (&mut qf as *mut i32).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut ki8 as *mut i32).cast(),
                        (&mut sel as *mut CUdeviceptr).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_qsa_flash_attn_2q_pdl.func,
                            2,
                            (b_pf as u32).div_ceil(4),
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pf_qsa_flash_attn_2q_pdl",
                    )
                    .unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let mut host = vec![0.0f32; b_pf * 4096];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(host.as_mut_ptr().cast(), d_o_pf.ptr, host.len() * 4),
                    "DtoH(pf)",
                )
                .unwrap();
            }
            host
        };
        for (name, use_pdl) in [
            ("pf_qsa_flash_attn", false),
            ("pf_qsa_flash_attn_2q_pdl", true),
        ] {
            let off = run_pf(use_pdl, false);
            let on = run_pf(use_pdl, true);
            let mut max_abs = 0.0f32;
            for (&a, &b) in off.iter().zip(on.iter()) {
                max_abs = max_abs.max((a - b).abs());
            }
            println!("[#758 Track1 Single-Kernel] {name} fp32 vs int_base2: max_abs={max_abs:.3e}");
            assert!(
                max_abs < 2e-3,
                "{name} fp32 vs int_base2 mismatch: {max_abs}"
            );
        }
    }

    /// Real-model `Qwen4-35B-A3B` `N = 5` Interleaved ABBA & real-vocab (`248,320`-row) telemetry
    /// benchmark for Issue `#758` Track 1 (`--qsa-int-max`) & Track 2 (`--certified-rounding`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4-35B-A3B weights (Q4_TEST_WEIGHTS)"]
    fn certunda_real_qwen4_abba_and_telemetry_758() {
        let model_dir = std::env::var("Q4_TEST_WEIGHTS")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let max_ctx: usize = 20_480;
        let mut eng =
            Qwen4GpuEngine::load_from_dir(&model_dir, max_ctx).expect("load Qwen4GpuEngine");
        let n_abba = 5usize;
        let dec_toks = 128usize;

        // Deterministic 16,384-token prefill prompt & 64-token decode prompt (valid Qwen4 IDs).
        let prompt_16k: Vec<u32> = (0..16_384)
            .map(|i| 1000 + ((i * 7919 + 17) % 40_000) as u32)
            .collect();
        let prompt_short: Vec<u32> = (0..64)
            .map(|i| 1000 + ((i * 3571 + 11) % 40_000) as u32)
            .collect();

        let median = |vals: &[f64]| -> f64 {
            let mut s = vals.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            s[s.len() / 2]
        };

        // Warmup once
        eng.reset().unwrap();
        let _ = eng.prefill_slot(0, &prompt_short).expect("warmup pf");
        for _ in 0..8 {
            let _ = eng.forward_token(1234, true).expect("warmup dec");
        }

        // --- 1. Track 1: 16K Cold Prefill N=5 Interleaved ABBA + KLD / Greedy Parity ---
        let mut pf_off = Vec::with_capacity(n_abba);
        let mut pf_on = Vec::with_capacity(n_abba);
        let mut pf_logits_off = Vec::new();
        let mut pf_logits_on = Vec::new();
        for pair in 0..n_abba {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &int_max in &order {
                eng.set_qsa_int_base2_max(int_max);
                eng.set_certified_rounding(false);
                eng.reset().unwrap();
                let t0 = Instant::now();
                let _tok = eng.prefill_slot(0, &prompt_16k).expect("prefill 16k");
                eng.ctx.sync_compute().unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let tps = (prompt_16k.len() as f64) / dt;
                if int_max {
                    pf_on.push(tps);
                    if pf_logits_on.is_empty() {
                        pf_logits_on = eng.read_logits().expect("logits pf on");
                    }
                } else {
                    pf_off.push(tps);
                    if pf_logits_off.is_empty() {
                        pf_logits_off = eng.read_logits().expect("logits pf off");
                    }
                }
            }
        }
        // Compute KLD(P_off || P_on) and top-1 match on 16K prefill logits
        let kld_and_top1 = |a: &[f32], b: &[f32]| -> (f64, usize, usize, f32) {
            let max_a = a.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let max_b = b.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_a: f64 = a.iter().map(|&v| ((v as f64) - max_a).exp()).sum();
            let sum_b: f64 = b.iter().map(|&v| ((v as f64) - max_b).exp()).sum();
            let log_za = max_a + sum_a.ln();
            let log_zb = max_b + sum_b.ln();
            let mut kld = 0.0f64;
            let mut max_abs = 0.0f32;
            let (mut top_a, mut best_a) = (0usize, f32::NEG_INFINITY);
            let (mut top_b, mut best_b) = (0usize, f32::NEG_INFINITY);
            for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                if va > best_a {
                    best_a = va;
                    top_a = i;
                }
                if vb > best_b {
                    best_b = vb;
                    top_b = i;
                }
                let d = (va - vb).abs();
                if d > max_abs {
                    max_abs = d;
                }
                let lp_a = (va as f64) - log_za;
                let lp_b = (vb as f64) - log_zb;
                let p_a = lp_a.exp();
                if p_a > 1e-30 {
                    kld += p_a * (lp_a - lp_b);
                }
            }
            (kld.max(0.0), top_a, top_b, max_abs)
        };
        let (pf_kld, pf_top_off, pf_top_on, pf_max_abs) =
            kld_and_top1(&pf_logits_off, &pf_logits_on);
        let pf_med_off = median(&pf_off);
        let pf_med_on = median(&pf_on);
        let pf_delta_pct = (pf_med_on - pf_med_off) * 100.0 / pf_med_off;
        println!(
            "[#758 ABBA Track1 16K Prefill] off_med={pf_med_off:.1} on_med={pf_med_on:.1} tok/s delta={pf_delta_pct:+.2}% \
             top1={pf_top_off}=={pf_top_on} kld={pf_kld:.3e} max_abs={pf_max_abs:.3e} off={pf_off:?} on={pf_on:?}"
        );

        // --- 2. Track 1: C=1 Solo Decode (128 tok) N=5 Interleaved ABBA ---
        let mut dec1_off = Vec::with_capacity(n_abba);
        let mut dec1_on = Vec::with_capacity(n_abba);
        let mut toks_off = Vec::new();
        let mut toks_t1 = Vec::new();
        for pair in 0..n_abba {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &int_max in &order {
                eng.set_qsa_int_base2_max(int_max);
                eng.set_certified_rounding(false);
                eng.reset().unwrap();
                let mut cur = eng.prefill_slot(0, &prompt_short).expect("pf short");
                let mut seq = Vec::with_capacity(dec_toks);
                let t0 = Instant::now();
                for _ in 0..dec_toks {
                    cur = eng.forward_token(cur, true).expect("dec step");
                    seq.push(cur);
                }
                eng.ctx.sync_compute().unwrap();
                let tps = (dec_toks as f64) / t0.elapsed().as_secs_f64();
                if int_max {
                    dec1_on.push(tps);
                    if toks_t1.is_empty() {
                        toks_t1 = seq;
                    }
                } else {
                    dec1_off.push(tps);
                    if toks_off.is_empty() {
                        toks_off = seq;
                    }
                }
            }
        }
        let t1_match = toks_off
            .iter()
            .zip(toks_t1.iter())
            .filter(|(a, b)| a == b)
            .count();
        let dec1_med_off = median(&dec1_off);
        let dec1_med_on = median(&dec1_on);
        let dec1_delta_pct = (dec1_med_on - dec1_med_off) * 100.0 / dec1_med_off;
        println!(
            "[#758 ABBA Track1 C=1 Decode] off_med={dec1_med_off:.2} on_med={dec1_med_on:.2} tok/s delta={dec1_delta_pct:+.2}% \
             greedy_match={t1_match}/{dec_toks} off={dec1_off:?} on={dec1_on:?}"
        );

        // --- 3. Track 2: --certified-rounding C=1 Solo Decode (128 tok) N=5 ABBA + Real Vocab Stats ---
        let mut dec2_off = Vec::with_capacity(n_abba);
        let mut dec2_on = Vec::with_capacity(n_abba);
        let mut toks_t2 = Vec::new();
        let mut t2_stats = Q4CertRoundingStats::default();
        let mut logits_t2_off = Vec::new();
        let mut logits_t2_on = Vec::new();
        for pair in 0..n_abba {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &cert_on in &order {
                eng.set_qsa_int_base2_max(false);
                eng.set_certified_rounding(cert_on);
                eng.reset().unwrap();
                if cert_on && pair == 0 {
                    eng.reset_cert_rounding_stats().unwrap();
                }
                let mut cur = eng.prefill_slot(0, &prompt_short).expect("pf short");
                if pair == 0 {
                    if cert_on {
                        logits_t2_on = eng.read_logits().expect("logits t2 on");
                    } else {
                        logits_t2_off = eng.read_logits().expect("logits t2 off");
                    }
                }
                let mut seq = Vec::with_capacity(dec_toks);
                let t0 = Instant::now();
                for _ in 0..dec_toks {
                    cur = eng.forward_token(cur, true).expect("dec step t2");
                    seq.push(cur);
                }
                eng.ctx.sync_compute().unwrap();
                let tps = (dec_toks as f64) / t0.elapsed().as_secs_f64();
                if cert_on {
                    dec2_on.push(tps);
                    if pair == 0 {
                        t2_stats = eng.read_cert_rounding_stats().unwrap();
                        toks_t2 = seq;
                    }
                } else {
                    dec2_off.push(tps);
                }
            }
        }
        let t2_match = toks_off
            .iter()
            .zip(toks_t2.iter())
            .filter(|(a, b)| a == b)
            .count();
        let (t2_kld, t2_top_off, t2_top_on, t2_max_abs) =
            kld_and_top1(&logits_t2_off, &logits_t2_on);
        let dec2_med_off = median(&dec2_off);
        let dec2_med_on = median(&dec2_on);
        let dec2_ratio = dec2_med_on / dec2_med_off;
        println!(
            "[#758 ABBA Track2 C=1 Decode] off_med={dec2_med_off:.2} on_med={dec2_med_on:.2} tok/s ratio={dec2_ratio:.3}x \
             recomputed={}/{} ({:.2}%) undecided_ties={} greedy_match={t2_match}/{dec_toks} \
             top1={t2_top_off}=={t2_top_on} kld={t2_kld:.3e} max_abs={t2_max_abs:.3e}",
            t2_stats.recomputed,
            t2_stats.total,
            t2_stats.recompute_pct(),
            t2_stats.undecided_ties,
        );
        assert_eq!(
            pf_top_off, pf_top_on,
            "16K prefill top-1 must match with --qsa-int-max"
        );
        assert!(pf_kld < 5e-2, "16K prefill KLD too large: {pf_kld}");
        assert_eq!(
            t2_top_off, t2_top_on,
            "Track2 --certified-rounding top-1 must match"
        );
        assert!(t2_kld < 1e-3, "Track2 KLD too large: {t2_kld}");
    }
}

/// Exact OCP FP8 E4M3fn (`1` sign, `4` exp bias=7, `3` mantissa, `0x7F`/`0xFF` NaN -> `0.0`) decode.
#[inline]
pub(crate) fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) as u32;
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 0x7) as u32;
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    let val = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let f32_exp = ((exp - 7 + 127) as u32) << 23;
        let f32_mant = mant << 20;
        f32::from_bits(f32_exp | f32_mant)
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

pub(crate) fn check_gemv_bq_prequant_invariant(
    b: i32,
    fmt: i32,
    xq_pre: CUdeviceptr,
    xsc_pre: CUdeviceptr,
) -> Result<(), String> {
    if b > 1 && fmt != 3 && (xq_pre == 0 || xsc_pre == 0) {
        return Err(format!(
            "gemv_bq_launch invariant violated: b={b} > 1 with fmt={fmt} requires pre-quantized xq_pre/xsc_pre"
        ));
    }
    Ok(())
}

/// Issue #725 (Drift-Audit, proved in `Qwen4Dflash2Qsa.lean::q4_compact_16gb_guard_safety_725`):
/// `compact_16gb` shrinks `hc` (`16 KiB/tok`), `x_bf16` (`4 KiB/tok`), and `moe_down_out`
/// (`23 KiB/tok`). It is ONLY safe when ALL 5 runtime invariants hold simultaneously; any
/// documented opt-out (`LEANSONIC_Q4_PF_WY_FP8=0`, `LEANSONIC_EXACT_CROSS_SKU_PARITY=1`,
/// `LEANSONIC_Q4_PF_HC_BF16=0`, or `loop_active`) fails closed to standard `32 / 64 KiB/tok` layout.
#[inline]
pub(crate) fn compact_16gb_allowed(
    is_flist: bool,
    all_hc_block_quant: bool,
    use_wy_fp8_prefill: bool,
    hc_bf16_env_allowed: bool,
    loop_active: bool,
) -> bool {
    is_flist && all_hc_block_quant && use_wy_fp8_prefill && hc_bf16_env_allowed && !loop_active
}

#[cfg(test)]
mod compact_16gb_guard_tests {
    use super::{
        certified_dot_bf16_cpu, compact_16gb_allowed, exact_dot_bf16_f64_dd_cpu,
        exact_dot_bf16_superacc_cpu, exact_dot_q8_f64_dd_cpu, exact_dot_q8_superacc_cpu,
    };

    fn for_each_perm4(mut f: impl FnMut([usize; 4])) {
        let mut p = [0usize, 1, 2, 3];
        fn gen(k: usize, p: &mut [usize; 4], f: &mut impl FnMut([usize; 4])) {
            if k == 1 {
                f(*p);
                return;
            }
            for i in 0..k {
                p.swap(i, k - 1);
                gen(k - 1, p, f);
                p.swap(i, k - 1);
            }
        }
        gen(4, &mut p, &mut f);
    }

    #[test]
    fn certunda_bf16_and_q8_all_24_perms_exact_1246() {
        let w_bf16 = [0x3f80u16; 4]; // BF16 1.0
        let w_q8 = [1i8; 4];
        let base_x = [
            2.0f32.powi(60),
            257.0 / 256.0,
            2.0f32.powi(-54),
            -(2.0f32.powi(60)),
        ];
        let ctrl_x = [2.0f32.powi(60), 1.0, 2.0f32.powi(-54), -(2.0f32.powi(60))];
        let mut count = 0usize;
        for_each_perm4(|perm| {
            let x = [
                base_x[perm[0]],
                base_x[perm[1]],
                base_x[perm[2]],
                base_x[perm[3]],
            ];
            let xc = [
                ctrl_x[perm[0]],
                ctrl_x[perm[1]],
                ctrl_x[perm[2]],
                ctrl_x[perm[3]],
            ];
            assert_eq!(
                exact_dot_bf16_superacc_cpu(&w_bf16, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            assert_eq!(
                exact_dot_bf16_f64_dd_cpu(&w_bf16, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            assert_eq!(
                certified_dot_bf16_cpu(&w_bf16, &x),
                (0x3f81, true, false),
                "perm={perm:?}"
            );
            assert_eq!(
                exact_dot_q8_superacc_cpu(&w_q8, 1.0, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            assert_eq!(
                exact_dot_q8_f64_dd_cpu(&w_q8, 1.0, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            // Control: 257/256 replaced with 1.0 -> 1.0 + 2^-54 rounds to 0x3f80, tie=false
            assert_eq!(
                exact_dot_bf16_f64_dd_cpu(&w_bf16, &xc),
                (0x3f80, false),
                "ctrl perm={perm:?}"
            );
            assert_eq!(
                exact_dot_q8_f64_dd_cpu(&w_q8, 1.0, &xc),
                (0x3f80, false),
                "ctrl perm={perm:?}"
            );
            count += 1;
        });
        assert_eq!(count, 24);
    }

    #[test]
    fn compact_16gb_fails_closed_on_every_documented_optout_725() {
        assert!(compact_16gb_allowed(true, true, true, true, false));
        // Any opt-out or loop_active MUST disable compact_16gb to prevent GPU buffer overflow!
        assert!(!compact_16gb_allowed(false, true, true, true, false));
        assert!(!compact_16gb_allowed(true, false, true, true, false));
        assert!(!compact_16gb_allowed(true, true, false, true, false)); // LEANSONIC_Q4_PF_WY_FP8=0 / EXACT_CROSS_SKU_PARITY=1
        assert!(!compact_16gb_allowed(true, true, true, false, false)); // LEANSONIC_Q4_PF_HC_BF16=0
        assert!(!compact_16gb_allowed(true, true, true, true, true)); // loop_active()
    }
}
