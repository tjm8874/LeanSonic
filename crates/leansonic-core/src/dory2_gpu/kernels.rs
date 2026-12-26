//! NVRTC kernel handle table for `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`sm_120a`/`sm_121a`).

use std::ffi::CString;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUfunction, CUmodule, CudaContextHandle,
};

/// Returns `kernels/dory2_sm120.cu` with `kernels/include/leansonic_verified.cuh` inlined
/// after NVRTC integer typedefs so both `nvcc` and `libnvrtc` consume the Lean 4 SSOT header (`#1465`).
pub fn inline_dory2_cuda() -> String {
    let verified = include_str!("../../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    include_str!("../../../../kernels/dory2_sm120.cu")
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified)
}

pub(super) struct Dory2KernelFns {
    _module: CUmodule,
    pub(super) embed_q8_f32: CUfunction,
    pub(super) embed_bf16_f32: CUfunction,
    pub(super) quant_x_q8_32: CUfunction,
    pub(super) q8_dp4a_gemv_f32: CUfunction,
    pub(super) q8_dp4a_gemv_evict_f32: CUfunction,
    pub(super) ad_up_res_q8_f32: CUfunction,
    pub(super) q8_dp4a_gemm_b8_f32: CUfunction,
    pub(super) q8_dp4a_masked_batch_lmhead_argmax_stage1_1508: CUfunction,
    pub(super) argmax_masked_batch_stage2_1024_1508: CUfunction,
    pub(super) q8_dp4a_named_single_batch_1514: CUfunction,
    pub(super) q8_dp4a_gdp6_b1_f32: CUfunction,
    pub(super) q8_dp4a_gdp6_b8_f32: CUfunction,
    pub(super) q8_dp4a_gqa3_b1_f32: CUfunction,
    pub(super) q8_dp4a_gqa3_b8_f32: CUfunction,
    pub(super) w8a8_tc_gemm_bm64_bn128_bk64_f32: CUfunction,
    pub(super) w8a8_tc_gemm_f32: CUfunction,
    pub(super) dequant_q8_to_bf16: CUfunction,
    pub(super) dequant_q8_to_fp8: CUfunction,
    pub(super) f32_amax_f32: CUfunction,
    pub(super) f32_to_fp8_vec: CUfunction,
    pub(super) f32_to_bf16_vec: CUfunction,
    pub(super) relu2_to_bf16_vec: CUfunction,
    pub(super) gated_accum_f32: CUfunction,
    pub(super) bf16_linear_f32: CUfunction,
    pub(super) bf16_state_update_exit_f32: CUfunction,
    pub(super) bf16_tc_gemm_f32: CUfunction,
    pub(super) rmsnorm_adaln_q8_f32: CUfunction,
    pub(super) relu2_f32: CUfunction,
    pub(super) relu2_quant_q8_f32: CUfunction,
    pub(super) seam_init_k0_f32: CUfunction,
    pub(super) seam_entry_f32: CUfunction,
    pub(super) state_update_exit_f32: CUfunction,
    pub(super) conv1d_silu_batch_f32: CUfunction,
    pub(super) conv1d_silu_prefill_f32: CUfunction,
    pub(super) conv1d_commit_state_f32: CUfunction,
    pub(super) gdp_rect_3h_f32: CUfunction,
    pub(super) gdp_rect_3h_192cta_f32: CUfunction,
    pub(super) gdp_wy_norm_qk_f16: CUfunction,
    pub(super) gdp_wy_prep_f16_c16: CUfunction,
    pub(super) gdp_wy_scan_f16_c16: CUfunction,
    pub(super) gated_group_rms_norm_q8_f32: CUfunction,
    pub(super) kv_write_bf16: CUfunction,
    pub(super) nope_gqa_attn_4w_f32: CUfunction,
    pub(super) nope_gqa_splitkv_4w_f32: CUfunction,
    pub(super) nope_gqa_splitkv_4w_evict_f32: CUfunction,
    pub(super) nope_gqa3_splitkv_u4_f32: CUfunction,
    pub(super) nope_gqa_splitkv_merge_f32: CUfunction,
    pub(super) nope_gqa_prefill_tc_bq64_f32: CUfunction,
    pub(super) argmax_stage1_f32: CUfunction,
    pub(super) argmax_stage2_f32: CUfunction,
    pub(super) argmax_masked_stage1_f32: CUfunction,
    pub(super) argmax_masked_stage2_f32: CUfunction,
    pub(super) q8_dp4a_masked_lmhead_argmax_stage1_1484: CUfunction,
    pub(super) argmax_masked_stage2_1024_1484: CUfunction,
    pub(super) argmax_masked_batch_stage1_1480: CUfunction,
    pub(super) argmax_masked_batch_stage2_1480: CUfunction,
}

impl Dory2KernelFns {
    pub(super) fn compile(ctx: &CudaContextHandle) -> Result<Self, String> {
        let src = inline_dory2_cuda();
        let ptx = compile_cuda_to_ptx_nvrtc(&src, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(dory2)",
            )?;
        }
        let get = |name: &str| -> Result<CUfunction, String> {
            let cs = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, cs.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        Ok(Self {
            _module: module,
            embed_q8_f32: get("dory2_embed_q8_f32")?,
            embed_bf16_f32: get("dory2_embed_bf16_f32")?,
            quant_x_q8_32: get("dory2_quant_x_q8_32")?,
            q8_dp4a_gemv_f32: get("dory2_q8_dp4a_gemv_f32")?,
            q8_dp4a_gemv_evict_f32: get("dory2_q8_dp4a_gemv_evict_f32")?,
            ad_up_res_q8_f32: get("dory2_ad_up_res_q8_f32")?,
            q8_dp4a_gemm_b8_f32: get("dory2_q8_dp4a_gemm_b8_f32")?,
            q8_dp4a_masked_batch_lmhead_argmax_stage1_1508: get(
                "dory2_q8_dp4a_masked_batch_lmhead_argmax_stage1_1508",
            )?,
            argmax_masked_batch_stage2_1024_1508: get(
                "dory2_argmax_masked_batch_stage2_1024_1508",
            )?,
            q8_dp4a_named_single_batch_1514: get("dory2_q8_dp4a_named_single_batch_1514")?,
            q8_dp4a_gdp6_b1_f32: get("dory2_q8_dp4a_gdp6_b1_f32")?,
            q8_dp4a_gdp6_b8_f32: get("dory2_q8_dp4a_gdp6_b8_f32")?,
            q8_dp4a_gqa3_b1_f32: get("dory2_q8_dp4a_gqa3_b1_f32")?,
            q8_dp4a_gqa3_b8_f32: get("dory2_q8_dp4a_gqa3_b8_f32")?,
            w8a8_tc_gemm_bm64_bn128_bk64_f32: get("dory2_w8a8_tc_gemm_bm64_bn128_bk64_f32")?,
            w8a8_tc_gemm_f32: get("dory2_w8a8_tc_gemm_f32")?,
            dequant_q8_to_bf16: get("dory2_dequant_q8_to_bf16")?,
            dequant_q8_to_fp8: get("dory2_dequant_q8_to_fp8")?,
            f32_amax_f32: get("dory2_f32_amax_f32")?,
            f32_to_fp8_vec: get("dory2_f32_to_fp8_vec")?,
            f32_to_bf16_vec: get("dory2_f32_to_bf16_vec")?,
            relu2_to_bf16_vec: get("dory2_relu2_to_bf16_vec")?,
            gated_accum_f32: get("dory2_gated_accum_f32")?,
            bf16_linear_f32: get("dory2_bf16_linear_f32")?,
            bf16_state_update_exit_f32: get("dory2_bf16_state_update_exit_f32")?,
            bf16_tc_gemm_f32: get("dory2_bf16_tc_gemm_f32")?,
            rmsnorm_adaln_q8_f32: get("dory2_rmsnorm_adaln_q8_f32")?,
            relu2_f32: get("dory2_relu2_f32")?,
            relu2_quant_q8_f32: get("dory2_relu2_quant_q8_f32")?,
            seam_init_k0_f32: get("dory2_seam_init_k0_f32")?,
            seam_entry_f32: get("dory2_seam_entry_f32")?,
            state_update_exit_f32: get("dory2_state_update_exit_f32")?,
            conv1d_silu_batch_f32: get("dory2_conv1d_silu_batch_f32")?,
            conv1d_silu_prefill_f32: get("dory2_conv1d_silu_prefill_f32")?,
            conv1d_commit_state_f32: get("dory2_conv1d_commit_state_f32")?,
            gdp_rect_3h_f32: get("dory2_gdp_rect_3h_f32")?,
            gdp_rect_3h_192cta_f32: get("dory2_gdp_rect_3h_192cta_f32")?,
            gdp_wy_norm_qk_f16: get("dory2_gdp_wy_norm_qk_f16")?,
            gdp_wy_prep_f16_c16: get("dory2_gdp_wy_prep_f16_c16")?,
            gdp_wy_scan_f16_c16: get("dory2_gdp_wy_scan_f16_c16")?,
            gated_group_rms_norm_q8_f32: get("dory2_gated_group_rms_norm_q8_f32")?,
            kv_write_bf16: get("dory2_kv_write_bf16")?,
            nope_gqa_attn_4w_f32: get("dory2_nope_gqa_attn_4w_f32")?,
            nope_gqa_splitkv_4w_f32: get("dory2_nope_gqa_splitkv_4w_f32")?,
            nope_gqa_splitkv_4w_evict_f32: get("dory2_nope_gqa_splitkv_4w_evict_f32")?,
            nope_gqa3_splitkv_u4_f32: get("dory2_nope_gqa3_splitkv_u4_f32")?,
            nope_gqa_splitkv_merge_f32: get("dory2_nope_gqa_splitkv_merge_f32")?,
            nope_gqa_prefill_tc_bq64_f32: get("dory2_nope_gqa_prefill_tc_bq64_f32")?,
            argmax_stage1_f32: get("dory2_argmax_stage1_f32")?,
            argmax_stage2_f32: get("dory2_argmax_stage2_f32")?,
            argmax_masked_stage1_f32: get("dory2_argmax_masked_stage1_f32")?,
            argmax_masked_stage2_f32: get("dory2_argmax_masked_stage2_f32")?,
            q8_dp4a_masked_lmhead_argmax_stage1_1484: get(
                "dory2_q8_dp4a_masked_lmhead_argmax_stage1_1484",
            )?,
            argmax_masked_stage2_1024_1484: get("dory2_argmax_masked_stage2_1024_1484")?,
            argmax_masked_batch_stage1_1480: get("dory2_argmax_masked_batch_stage1_1480")?,
            argmax_masked_batch_stage2_1480: get("dory2_argmax_masked_batch_stage2_1480")?,
        })
    }
}
