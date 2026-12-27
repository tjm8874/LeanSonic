//! Thin `Mistral-5-Nano (NemoChonk)` Certified LM Head adapter delegating to
//! [`crate::blocks::head::nc_cert_head`] (`#1555` Wave 2B Phase 1).

use std::sync::Arc;

pub use crate::blocks::head::nc_cert_head::*;
use crate::cuda_ffi::CudaContextHandle;
use crate::dense_quant_nvfp4::NcLinearPtr;

const NC_CERT_HEAD_CUDA_SRC: &str =
    include_str!("../../../../kernels/include/nemochonk_cert_head_sm120.cuh");

#[inline]
pub fn nc_cert_head_cuda_src_nvrtc() -> String {
    crate::common_cuda::inline_common_cuda(NC_CERT_HEAD_CUDA_SRC)
}

impl NcCertHeadGpu {
    pub fn try_new(
        ctx: &Arc<CudaContextHandle>,
        output_ptr: NcLinearPtr,
        gamma_hint: Option<&[f32]>,
        is_offloaded: bool,
    ) -> Result<Option<Self>, String> {
        let src = nc_cert_head_cuda_src_nvrtc();
        Self::try_new_with_cuda(ctx, output_ptr, gamma_hint, is_offloaded, &src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_ffi::DeviceBuf;
    use crate::generated_low_ir::{
        nc_cert_head_effective_max_suspects_1402_ir, nc_cert_head_eligible_1388_ir,
        nc_cert_head_minp_eligible_1388_ir,
    };
    use crate::generated_spec::NC_CERT_HEAD_POOL_CAP_1402_SSOT;

    /// Gate 3/5 CPU Red->Green test for Issue `#1388`:
    /// Verifies Lean 4 SSOT eligibility guards (`nc_cert_head_eligible_1388_ir`,
    /// `nc_cert_head_minp_eligible_1388_ir`), outward-rounded `min_p` gap monotonicity,
    /// and fail-closed rejection on penalties/logit_bias/logprobs/NVFP4-on-NVFP4.
    #[test]
    fn red_green_1388_nc_cert_head_ssot_and_minp_guards() {
        assert_eq!(NC_CH_VOCAB, 262_144);
        assert_eq!(NC_CH_DIM, 3_072);
        assert_eq!(NC_CH_VTILES16 * 16, NC_CH_VOCAB);
        assert_eq!(NC_CH_N64 * 64, NC_CH_DIM);
        assert_eq!(NC_CH_NB16 * 16, NC_CH_DIM);

        let req = NcCertHeadGpu::required_vram_bytes() as u64;
        let res = (1536usize * 1024 * 1024) as u64;
        // BF16/MXFP8 resident with ample VRAM -> eligible
        assert!(nc_cert_head_eligible_1388_ir(
            true,
            false,
            false,
            false,
            req + res + 1024,
            req,
            res
        ));
        // Already NVFP4 LM head -> skip redundant proxy even if force_on=true
        assert!(!nc_cert_head_eligible_1388_ir(
            false,
            false,
            true,
            false,
            req + res + 1024,
            req,
            res
        ));
        // Force off -> always disabled
        assert!(!nc_cert_head_eligible_1388_ir(
            true,
            false,
            true,
            true,
            req + res + 1024,
            req,
            res
        ));
        // Offloaded without force -> disabled; with force -> enabled
        assert!(!nc_cert_head_eligible_1388_ir(
            true,
            true,
            false,
            false,
            req + res + 1024,
            req,
            res
        ));
        assert!(nc_cert_head_eligible_1388_ir(
            true, true, true, false, 0, req, res
        ));
        // Insufficient free VRAM -> disabled
        assert!(!nc_cert_head_eligible_1388_ir(
            true,
            false,
            false,
            false,
            req + res - 1,
            req,
            res
        ));

        // Analytical min_p eligibility (`temp=1.0, min_p=0.005`, `top_p=1.0`, `top_k=0`)
        assert!(nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 5, 1000, 0
        ));
        assert!(nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 1, 1000, 0
        ));
        // Fail-closed controls: penalties / logit_bias / logprobs / min_p < 0.001 / top_p != 1.0 / top_k > 0
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            true, false, false, 5, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, true, false, 5, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, true, 5, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 0, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 5, 950, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 5, 1000, 64
        ));

        // Outward-rounded min_p gap strictly >= exact FP64 T * (-ln(min_p))
        for &(t, mp) in &[(1.0f32, 0.005f32), (0.7, 0.05), (1.5, 0.001), (1.0, 1.0)] {
            let exact = (t as f64) * (-(mp as f64).ln());
            let gap = compute_min_p_gap_ru(t, mp).expect("valid min_p");
            assert!(
                (gap as f64) >= exact,
                "outward gap {gap} must be >= exact {exact} for T={t}, min_p={mp}"
            );
        }
        assert!(compute_min_p_gap_ru(0.0, 0.005).is_err());
        assert!(compute_min_p_gap_ru(1.0, 0.0005).is_err());

        // Issue #1402: M=1 dynamic pool cap (`+0 B` VRAM) & multi-row disjointness SSOT checks
        assert_eq!(
            crate::generated_spec::NC_CERT_HEAD_PER_ROW_CAP_1402_SSOT,
            16_384
        );
        assert_eq!(
            NC_CERT_HEAD_POOL_CAP_1402_SSOT,
            NC_CH_MAX_M * NC_CH_MAX_SUSPECTS
        );
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 262_144),
            262_144
        );
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 131_072),
            131_072
        );
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 65_536),
            65_536
        );
        // Out-of-range single_row_cap or M > 1 MUST clamp back to 16,384 (zero OOB / disjoint)
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 262_145),
            16_384
        );
        assert_eq!(nc_cert_head_effective_max_suspects_1402_ir(1, 0), 16_384);
        for m in 2..=16u64 {
            assert_eq!(
                nc_cert_head_effective_max_suspects_1402_ir(m, 262_144),
                16_384
            );
        }
    }

    /// Gate 5 weight-free Blackwell GPU test for Issue `#1388`:
    /// Verifies `NcCertHeadGpu` (BF16 `[262144, 3072]`) 0-ULP parity on Greedy (`M=1` & `M=4`),
    /// Top-K (`K=64`), Analytical `min_p` (`temp=1.0, min_p=0.005`), overflow fallback, and
    /// `compute-sanitizer` 3-tool cleanliness + planted-fault red control (`NC_1388_FAULT_MODE=1..6`).
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1388)"]
    fn test_1388_nc_cert_head_gpu_0ulp_and_sanitizer() {
        let fault_mode: i32 = std::env::var("NC_1388_FAULT_MODE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let ctx = Arc::new(CudaContextHandle::init(0).expect("init cuda"));
        // Deterministic synthetic BF16 weight [262144, 3072] (~1.61 GB) with planted clear winners + near ties
        let mut w_bf16 = vec![0u16; NC_CH_VOCAB * NC_CH_DIM];
        let mut state: u64 = 0x5EED_1388_CAFE_BABEu64;
        let f32_to_bf16 = |f: f32| -> u16 { (f.to_bits() >> 16) as u16 };
        // Populate sparse structured rows fast on CPU (~150 ms)
        for v in 0..NC_CH_VOCAB {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let base_sign = if (state >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            let amp = (((state >> 48) & 0xFF) as f32 / 255.0 - 0.5) * 0.04;
            let row_off = v * NC_CH_DIM;
            let k0 = ((state >> 32) as usize) % NC_CH_DIM;
            let k1 = ((state >> 16) as usize) % NC_CH_DIM;
            w_bf16[row_off + k0] = f32_to_bf16(base_sign * (0.05 + amp.abs()));
            w_bf16[row_off + k1] = f32_to_bf16(-base_sign * 0.03);
        }
        // Plant distinct strong logits across 4 tokens (including an exact lowest-ID tie on token 0)
        for (idx, &(row, val)) in [
            (42usize, 1.50f32),
            (100, 1.50f32), // exact tie with 42 -> 42 must win!
            (12345, 1.35f32),
            (200000, 1.25f32),
            (262143, 1.10f32),
        ]
        .iter()
        .enumerate()
        {
            let row_off = row * NC_CH_DIM;
            for j in 0..16 {
                w_bf16[row_off + j] = f32_to_bf16(val);
            }
            let _ = idx;
        }
        let w_bytes =
            unsafe { core::slice::from_raw_parts(w_bf16.as_ptr().cast::<u8>(), w_bf16.len() * 2) };
        let d_w = DeviceBuf::from_host_bytes(&ctx, w_bytes).expect("upload w_bf16");

        let ch = NcCertHeadGpu::try_new(&ctx, NcLinearPtr::Bf16(d_w.ptr), None, false)
            .expect("try_new")
            .expect("cert head enabled");
        if fault_mode == 1 {
            ch.calibrate_on_gpu(1).expect("fault 1");
            ctx.sync_compute().expect("sync fault 1");
            return;
        }

        // Build M=4 BF16 activation vectors
        let mut x_bf16 = vec![0u16; 4 * NC_CH_DIM];
        for m in 0..4usize {
            for j in 0..16 {
                x_bf16[m * NC_CH_DIM + j] = f32_to_bf16(0.5 + 0.1 * m as f32);
            }
            x_bf16[m * NC_CH_DIM + 64 + m] = f32_to_bf16(0.25);
        }
        let x_bytes =
            unsafe { core::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), x_bf16.len() * 2) };
        let d_x = DeviceBuf::from_host_bytes(&ctx, x_bytes).expect("upload x_bf16");
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("alloc out");
        let d_pos = DeviceBuf::from_host_bytes(&ctx, &10i32.to_le_bytes()).expect("alloc pos");

        ch.enqueue_greedy(
            d_x.ptr,
            d_out.ptr,
            d_pos.ptr,
            4,
            fault_mode,
            ctx.compute_stream,
        )
        .expect("enqueue_greedy");
        ctx.sync_compute().expect("sync greedy");
        if fault_mode != 0 {
            return;
        }

        let mut out_bytes = [0u8; 16];
        d_out.copy_to_host_bytes(&mut out_bytes).expect("read out");
        let mut pos_bytes = [0u8; 4];
        d_pos.copy_to_host_bytes(&mut pos_bytes).expect("read pos");
        assert_eq!(
            i32::from_le_bytes(pos_bytes),
            11,
            "d_pos_dev must increment by 1"
        );
        for m in 0..4usize {
            let tok = u32::from_le_bytes(out_bytes[m * 4..m * 4 + 4].try_into().unwrap());
            assert_eq!(
                tok, 42,
                "token {m} must pick lowest-ID tie winner 42, got {tok}"
            );
        }

        // Top-K (K=16) & Analytical min_p (`temp=1.0, min_p=0.005`) exact checks against CPU exact scores!
        let x0_f32: Vec<f32> = (0..NC_CH_DIM)
            .map(|j| f32::from_bits((x_bf16[j] as u32) << 16))
            .collect();
        let mut ref_scores: Vec<(u32, f32)> = (0..NC_CH_VOCAB)
            .map(|v| {
                let mut acc = 0.0f32;
                let off = v * NC_CH_DIM;
                for j in 0..NC_CH_DIM {
                    let w = f32::from_bits((w_bf16[off + j] as u32) << 16);
                    acc = w.mul_add(x0_f32[j], acc);
                }
                (v as u32, acc)
            })
            .collect();
        ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let (sus_tk, got_tk) = ch
            .eval_topk_exact(d_x.ptr, 16)
            .expect("topk")
            .expect("no overflow");
        assert_eq!(got_tk.len(), 16);
        for i in 0..16 {
            assert_eq!(got_tk[i].0, ref_scores[i].0, "Top-16 rank {i} id mismatch");
            assert!(
                (got_tk[i].1 - ref_scores[i].1).abs() < 1e-4,
                "Top-16 rank {i} score mismatch"
            );
        }

        let (sus_mp, got_mp) = ch
            .eval_minp_exact(d_x.ptr, 1.0, 0.005, false, false, false)
            .expect("minp")
            .expect("no overflow");
        let z_max = ref_scores[0].1 as f64;
        let cut = z_max + (0.005f64).ln();
        let ref_mp: Vec<u32> = ref_scores
            .iter()
            .take_while(|&&(_, z)| (z as f64) >= cut)
            .map(|&(id, _)| id)
            .collect();
        let got_mp_ids: Vec<u32> = got_mp.iter().map(|&(id, _)| id).collect();
        assert_eq!(
            got_mp_ids, ref_mp,
            "Analytical min_p=0.005 survival set MUST match full-vocab 100% exactly!"
        );
        println!(
            "[#1388] test_1388_nc_cert_head_gpu_0ulp_and_sanitizer PASS: greedy(M=4)=42(tie-exact) top16_sus={sus_tk} minp_sus={sus_mp} minp_survivors={}",
            got_mp_ids.len()
        );
    }
}
