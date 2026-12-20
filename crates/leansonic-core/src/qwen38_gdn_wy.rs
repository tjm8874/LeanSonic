//! Qwen3.8 Single-Read Register-Cached GDN (`B=1` & `T=2..8` 0-ULP),
//! Chunkwise-64 WY Tensor Core GDN Prefill, Wide-64 / Spilled MoE Prefill, Grouped Verify MoE,
//! and SM120 Occupancy-Tuned Solo Decode (`Issue #304`, `Issue #314`).
//! Algorithmic inspiration: Basalt (`jesdga95/basalt`, MIT), Strata (`Niko1221/Strata`, MIT),
//! and TensorFold (`ashhart/TensorFold`, MIT — PR #5602 by `@shantanugoel`).

use super::*;

#[derive(Clone, Copy)]
pub(super) struct GdnWyKernels {
    pub(super) step_r32: CUfunction,
    pub(super) step_ckpt_r32: CUfunction,
    pub(super) step_replay_ssm_r32: CUfunction,
    pub(super) step_dualslot_r32: Option<CUfunction>,
    pub(super) replay_state_r32: CUfunction,
    pub(super) wy_prep: CUfunction,
    pub(super) wy_scan: CUfunction,
    pub(super) wy_norm_gate: CUfunction,
    pub(super) hc_down_fast: CUfunction,
    pub(super) router_fast: CUfunction,
    pub(super) moe_build_tiles_wide: CUfunction,
    pub(super) moe_prefill_up_tile64: CUfunction,
    pub(super) moe_prefill_down_tile64: CUfunction,
    pub(super) moe_build_spilled_plan_wide: CUfunction,
    pub(super) moe_stage_spilled_experts: CUfunction,
    pub(super) moe_prefill_up_spilled: CUfunction,
    pub(super) moe_prefill_down_spilled: CUfunction,
    pub(super) moe_sh_swiglu_pack: CUfunction,
    pub(super) moe_combine10_sh: CUfunction,
    pub(super) moe_build_active_b8: CUfunction,
    pub(super) moe_verify_up81: CUfunction,
    pub(super) moe_verify_down81: CUfunction,
    pub(super) prefill_gemm128: CUfunction,
    pub(super) prefill_gemm64x128: CUfunction,
    pub(super) gr_up_wide64: CUfunction,
    pub(super) gr_up_packed64: CUfunction,
    pub(super) gr_norm_pack: CUfunction,
    pub(super) gr_write_norm_pack: CUfunction,
    pub(super) prefill_quant_i8: CUfunction,
    pub(super) prefill_unpack_w_i8: CUfunction,
    pub(super) prefill_i8_gemm128: CUfunction,
    pub(super) prefill_i8_gemm64x128: CUfunction,
    pub(super) moe_prefill_i8_up_tile96: CUfunction,
    pub(super) moe_prefill_i8_down_tile96: CUfunction,
    pub(super) ple_prep_wide: CUfunction,
    pub(super) ple_conv_wide: CUfunction,
    pub(super) q4_gemv_2560_r2: CUfunction,
    pub(super) quantize_x_g32_i8: CUfunction,
    pub(super) moe_prefill_i8g32_up_tile64: CUfunction,
    pub(super) moe_prefill_i8g32_down_tile64: CUfunction,
    pub(super) scatter_dpart10_f16: CUfunction,
    pub(super) quantize_x_f32_g32_i8: CUfunction,
    pub(super) moe_decode_i8g32_up: CUfunction,
    pub(super) quantize_act10_g32_i8: CUfunction,
    pub(super) moe_decode_i8g32_down: CUfunction,
    pub(super) moe_sh_swiglu_f32: CUfunction,
    pub(super) prefill_quant_e4m3: CUfunction,
    pub(super) prefill_unpack_w_e4m3: CUfunction,
    pub(super) prefill_mxfp8_gemm128: CUfunction,
    pub(super) prefill_mxfp8_gemm64x128: CUfunction,
}

impl GdnWyKernels {
    pub(super) fn load(ctx: &CudaContextHandle, module: CUmodule) -> Result<Option<Self>, String> {
        let get = |name| optional_module_function(ctx, module, name);
        let Some(step_r32) = get("q38_gdn_recurrent_step_r32")? else {
            return Ok(None);
        };
        let Some(step_ckpt_r32) = get("q38_gdn_recurrent_step_ckpt_b8_r32")? else {
            return Ok(None);
        };
        let Some(step_replay_ssm_r32) = get("q38_gdn_recurrent_step_replay_ssm_b8_r32")? else {
            return Ok(None);
        };
        let step_dualslot_r32 = get("q38_gdn_recurrent_step_dualslot_b8_r32")?;
        let Some(replay_state_r32) = get("q38_gdn_replay_state_r32")? else {
            return Ok(None);
        };
        let Some(wy_prep) = get("q38_gdn_wy_prep_chunk64")? else {
            return Ok(None);
        };
        let Some(wy_scan) = get("q38_gdn_wy_scan_chunk64")? else {
            return Ok(None);
        };
        let Some(wy_norm_gate) = get("q38_gdn_wy_norm_gate")? else {
            return Ok(None);
        };
        let Some(hc_down_fast) = get("q38_hc_down_inj_10k_fast")? else {
            return Ok(None);
        };
        let Some(router_fast) = get("q38_bf16_router_512_fast")? else {
            return Ok(None);
        };
        let Some(moe_build_tiles_wide) = get("q38_moe_build_tiles_wide")? else {
            return Ok(None);
        };
        let Some(moe_prefill_up_tile64) = get("q38_moe_prefill_tc_z24_up_tile64")? else {
            return Ok(None);
        };
        let Some(moe_prefill_down_tile64) = get("q38_moe_prefill_tc_z24_down_tile64")? else {
            return Ok(None);
        };
        let Some(moe_build_spilled_plan_wide) = get("q38_moe_build_spilled_plan_wide")? else {
            return Ok(None);
        };
        let Some(moe_stage_spilled_experts) = get("q38_moe_stage_spilled_experts")? else {
            return Ok(None);
        };
        let Some(moe_prefill_up_spilled) = get("q38_moe_prefill_tc_z24_up_spilled")? else {
            return Ok(None);
        };
        let Some(moe_prefill_down_spilled) = get("q38_moe_prefill_tc_z24_down_spilled")? else {
            return Ok(None);
        };
        let Some(moe_sh_swiglu_pack) = get("q38_moe_sh_swiglu_pack")? else {
            return Ok(None);
        };
        let Some(moe_combine10_sh) = get("q38_moe_combine10_sh_batch")? else {
            return Ok(None);
        };
        let Some(moe_build_active_b8) = get("q38_moe_build_active_b8")? else {
            return Ok(None);
        };
        let Some(moe_verify_up81) = get("q38_moe_verify_grouped_z24_up81")? else {
            return Ok(None);
        };
        let Some(moe_verify_down81) = get("q38_moe_verify_grouped_z24_down81")? else {
            return Ok(None);
        };
        let Some(prefill_gemm128) = get("q38_prefill_packed_gemm_128")? else {
            return Ok(None);
        };
        unsafe {
            // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8 (`3 * 16,384 = 49,152 B` 3-stage pipeline)
            check_cu(
                (ctx.api.cuFuncSetAttribute)(prefill_gemm128, 8, 49_152),
                "cuFuncSetAttribute(q38_prefill_packed_gemm_128, 49152)",
            )?;
        }
        let Some(prefill_gemm64x128) = get("q38_prefill_packed_gemm_64x128")? else {
            return Ok(None);
        };
        let Some(gr_up_wide64) = get("q38_gr_up_mix_tc_wide64")? else {
            return Ok(None);
        };
        let Some(gr_up_packed64) = get("q38_gr_up_mix_packed64")? else {
            return Ok(None);
        };
        let Some(gr_norm_pack) = get("q38_gr_norm_pack_batch")? else {
            return Ok(None);
        };
        let Some(gr_write_norm_pack) = get("q38_gr_write_norm_pack_batch")? else {
            return Ok(None);
        };
        let Some(prefill_quant_i8) = get("q38_prefill_quant_i8")? else {
            return Ok(None);
        };
        let Some(prefill_unpack_w_i8) = get("q38_prefill_unpack_w_i8")? else {
            return Ok(None);
        };
        let Some(prefill_i8_gemm128) = get("q38_prefill_i8_gemm_128")? else {
            return Ok(None);
        };
        unsafe {
            // `3 * 17,408 = 52,224 B` (`51 KiB` + `1 KiB` reserved <= `64 KiB` carveout, `64 KiB` L1!)
            check_cu(
                (ctx.api.cuFuncSetAttribute)(prefill_i8_gemm128, 8, 52_224),
                "cuFuncSetAttribute(q38_prefill_i8_gemm_128, 52224)",
            )?;
        }
        let Some(prefill_i8_gemm64x128) = get("q38_prefill_i8_gemm_64x128")? else {
            return Ok(None);
        };
        let Some(moe_prefill_i8_up_tile96) = get("q38_moe_prefill_i8_z24_up_tile96")? else {
            return Ok(None);
        };
        unsafe {
            check_cu(
                (ctx.api.cuFuncSetAttribute)(moe_prefill_i8_up_tile96, 8, 50_944),
                "cuFuncSetAttribute(q38_moe_prefill_i8_z24_up_tile96, 50944)",
            )?;
        }
        let Some(moe_prefill_i8_down_tile96) = get("q38_moe_prefill_i8_z24_down_tile96")? else {
            return Ok(None);
        };
        let Some(ple_prep_wide) = get("q38_ple_prep_wide")? else {
            return Ok(None);
        };
        let Some(ple_conv_wide) = get("q38_ple_conv_wide")? else {
            return Ok(None);
        };
        let Some(q4_gemv_2560_r2) = get("q38_q4_gemv_2560_r2")? else {
            return Ok(None);
        };
        let Some(quantize_x_g32_i8) = get("q38_quantize_x_g32_i8")? else {
            return Ok(None);
        };
        let Some(moe_prefill_i8g32_up_tile64) = get("q38_moe_prefill_i8g32_z24_up_tile64")? else {
            return Ok(None);
        };
        let Some(moe_prefill_i8g32_down_tile64) = get("q38_moe_prefill_i8g32_z24_down_tile64")?
        else {
            return Ok(None);
        };
        let Some(scatter_dpart10_f16) = get("q38_scatter_dpart10_f16")? else {
            return Ok(None);
        };
        let Some(quantize_x_f32_g32_i8) = get("q38_quantize_x_f32_g32_i8")? else {
            return Ok(None);
        };
        let Some(moe_decode_i8g32_up) = get("q38_moe_decode_i8g32_z24_up")? else {
            return Ok(None);
        };
        let Some(quantize_act10_g32_i8) = get("q38_quantize_act10_g32_i8")? else {
            return Ok(None);
        };
        let Some(moe_decode_i8g32_down) = get("q38_moe_decode_i8g32_z24_down")? else {
            return Ok(None);
        };
        let Some(moe_sh_swiglu_f32) = get("q38_moe_sh_swiglu_f32")? else {
            return Ok(None);
        };
        let Some(prefill_quant_e4m3) = get("q38_prefill_quant_e4m3")? else {
            return Ok(None);
        };
        let Some(prefill_unpack_w_e4m3) = get("q38_prefill_unpack_w_e4m3")? else {
            return Ok(None);
        };
        let Some(prefill_mxfp8_gemm128) = get("q38_prefill_mxfp8_gemm_128")? else {
            return Ok(None);
        };
        unsafe {
            // `3 * 17,408 = 52,224 B` (`51 KiB` + `1 KiB` reserved <= `64 KiB` carveout, `64 KiB` L1!)
            check_cu(
                (ctx.api.cuFuncSetAttribute)(prefill_mxfp8_gemm128, 8, 52_224),
                "cuFuncSetAttribute(q38_prefill_mxfp8_gemm_128, 52224)",
            )?;
        }
        let Some(prefill_mxfp8_gemm64x128) = get("q38_prefill_mxfp8_gemm_64x128")? else {
            return Ok(None);
        };
        Ok(Some(Self {
            step_r32,
            step_ckpt_r32,
            step_replay_ssm_r32,
            step_dualslot_r32,
            replay_state_r32,
            wy_prep,
            wy_scan,
            wy_norm_gate,
            hc_down_fast,
            router_fast,
            moe_build_tiles_wide,
            moe_prefill_up_tile64,
            moe_prefill_down_tile64,
            moe_build_spilled_plan_wide,
            moe_stage_spilled_experts,
            moe_prefill_up_spilled,
            moe_prefill_down_spilled,
            moe_sh_swiglu_pack,
            moe_combine10_sh,
            moe_build_active_b8,
            moe_verify_up81,
            moe_verify_down81,
            prefill_gemm128,
            prefill_gemm64x128,
            gr_up_wide64,
            gr_up_packed64,
            gr_norm_pack,
            gr_write_norm_pack,
            prefill_quant_i8,
            prefill_unpack_w_i8,
            prefill_i8_gemm128,
            prefill_i8_gemm64x128,
            moe_prefill_i8_up_tile96,
            moe_prefill_i8_down_tile96,
            ple_prep_wide,
            ple_conv_wide,
            q4_gemv_2560_r2,
            quantize_x_g32_i8,
            moe_prefill_i8g32_up_tile64,
            moe_prefill_i8g32_down_tile64,
            scatter_dpart10_f16,
            quantize_x_f32_g32_i8,
            moe_decode_i8g32_up,
            quantize_act10_g32_i8,
            moe_decode_i8g32_down,
            moe_sh_swiglu_f32,
            prefill_quant_e4m3,
            prefill_unpack_w_e4m3,
            prefill_mxfp8_gemm128,
            prefill_mxfp8_gemm64x128,
        }))
    }
}

impl Qwen38GpuEngine {
    /// Launches 3-stage Chunkwise-64 WY Tensor Core GDN over `b_count` prompt tokens,
    /// slicing transient `[n_chunks, 48, ...]` FP16 WY matrices out of inactive `bb.d_b_down_part`
    /// (`0` extra VRAM allocation!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gdn_wy_prefill(
        &self,
        stream: CUstream,
        gk: &GdnWyKernels,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
        gin_base: CUdeviceptr,
        qkv_c: CUdeviceptr,
        a_log: &DeviceBuf,
        dt_bias: &DeviceBuf,
        norm_w: &DeviceBuf,
        state_f32: &DeviceBuf,
    ) -> Result<bool, String> {
        let cap_bytes = bb.wy_cap_bytes(b_count);
        let one_chunk_bytes = 48 * (4 * 4096 + 2048) * 4 + 256;
        let max_chunks = (cap_bytes / one_chunk_bytes).min(b_count.div_ceil(64));
        if max_chunks == 0 {
            return Ok(false);
        }
        let win_rows = max_chunks * 64;
        let base = bb.wy_base_ptr(b_count);
        let gout_base = bb.gdn_out_ptr(b_count, true);
        let (mut al, mut dtb, mut nw, mut st_p) =
            (a_log.ptr, dt_bias.ptr, norm_w.ptr, state_f32.ptr);
        let mut sig_gate = self.use_gdn_sigmoid_gate;

        for w_off in (0..b_count).step_by(win_rows) {
            let w_len = (b_count - w_off).min(win_rows);
            let n_chunks = w_len.div_ceil(64);
            let slot64_bytes = n_chunks * 48 * 4096 * 4;
            let slot32_bytes = n_chunks * 48 * 2048 * 4;

            let mut wy_u = base;
            let mut wy_w = wy_u + slot64_bytes as u64;
            let mut wy_qd = wy_w + slot64_bytes as u64;
            let mut wy_ket = wy_qd + slot64_bytes as u64;
            let mut wy_m = wy_ket + slot64_bytes as u64;
            let mut wy_gend = wy_m + slot32_bytes as u64;

            let mut qkv_ptr = qkv_c + (w_off * Q38_HC_D * 4) as u64;
            let mut gin = gin_base + (w_off * 16_480 * 4) as u64;
            let mut gout = gout_base + (w_off * 6_144 * 4) as u64;
            let mut bc = w_len as i32;
            let mut nc = n_chunks as i32;

            let mut p_prep =
                kargs![qkv_ptr, gin, al, dtb, bc, wy_u, wy_w, wy_qd, wy_ket, wy_m, wy_gend];
            self.launch_kern(
                stream,
                gk.wy_prep,
                (48, n_chunks as u32),
                128,
                &mut p_prep,
                "q38_gdn_wy_prep_chunk64",
            )?;

            let mut p_scan = kargs![wy_u, wy_w, wy_qd, wy_ket, wy_m, wy_gend, bc, nc, st_p, gout];
            self.launch_kern(
                stream,
                gk.wy_scan,
                (96, 1),
                128,
                &mut p_scan,
                "q38_gdn_wy_scan_chunk64",
            )?;

            let mut p_ng = kargs![gout, gin, nw, sig_gate, bc];
            self.launch_kern(
                stream,
                gk.wy_norm_gate,
                (48, (w_len as u32).div_ceil(4)),
                128,
                &mut p_ng,
                "q38_gdn_wy_norm_gate",
            )?;
        }
        Ok(true)
    }
}
