//! Inkling-2 GPU prefill arena sizing, batched prefill, and attention launch helpers.

use super::*;

impl Inkling2GpuEngine {
    pub(crate) fn prefill_resize_bytes(&self, capacity: usize) -> usize {
        let kv_int8 = self.slots.iter().any(|st| st.k_scale.is_some());
        let has_flash_tc = self.tc_attn
            && self.fns.flash_attn_tc_q8_b.is_some()
            && (!kv_int8 || self.fns.flash_attn_tc_q8_b_i8.is_some());
        let multi_seq = self.n_seqs > 1;
        let new_arena = PrefillBuffers::plan_layout(
            capacity,
            self.attn_split_g,
            has_flash_tc,
            self.has_neural_drafter(),
            multi_seq,
            self.prefill.aliased_arena,
        )
        .total_bytes;
        let arena_delta = new_arena.saturating_sub(self.prefill.allocated_bytes);
        let cap = crate::generated_low_ir::ink2_swa_ring_cap_1208_ir(
            self.max_ctx as u64,
            capacity as u64,
        ) as usize;
        let mut ring_delta = 0usize;
        let mut single_slot_peak = 0usize;
        for slot in &self.slots {
            if crate::generated_low_ir::ink2_slot_kv_matches_1208_ir(
                slot.is_global,
                slot.kv_cap as u64,
                cap as u64,
            ) {
                continue;
            }
            let int8 = slot.k_scale.is_some();
            let bpt_kv = N_KV * HD * crate::generated_low_ir::ink2_kv_bpt_1208_ir(int8) as usize;
            let bpt_sc = if int8 { N_KV * 4 } else { 0 };
            let bpt_total = self.n_seqs * 2 * (bpt_kv + bpt_sc);
            let old_bytes = slot.kv_cap * bpt_total;
            let new_bytes = cap * bpt_total;
            ring_delta += new_bytes.saturating_sub(old_bytes);
            single_slot_peak = single_slot_peak.max(new_bytes);
        }
        // Peak 1: `new_arena` allocated while `old_arena` is still alive (`extra = new_arena`).
        // Peak 2: `old_arena` dropped (`extra = arena_delta`), then SWA slots resized 1-by-1
        // (`extra <= arena_delta + ring_delta + single_slot_peak`).
        new_arena.max(arena_delta + ring_delta + single_slot_peak)
    }

    pub(crate) fn resize_prefill(&mut self, capacity: usize) -> Result<(), String> {
        let kv_int8 = self.slots.iter().any(|st| st.k_scale.is_some());
        let has_flash_tc = self.tc_attn
            && self.fns.flash_attn_tc_q8_b.is_some()
            && (!kv_int8 || self.fns.flash_attn_tc_q8_b_i8.is_some());
        let old_prefill_cap = self.prefill.capacity;
        let buffers = PrefillBuffers::new(
            &self.ctx,
            capacity,
            self.attn_split_g,
            has_flash_tc,
            self.has_neural_drafter(),
        )?;
        // Drop old `self.prefill` immediately before resizing SWA rings one-by-one so the two
        // arenas and all 36 SWA rings never double-stack in GDDR7! If any SWA slot fails to
        // allocate, restore `old_prefill_cap` and all previously widened SWA slots cleanly.
        self.ms_graphs.clear();
        self.ms_round_hits.clear();
        self.ms_verify_graphs.clear();
        self.ms_verify_hits.clear();
        self.prefill = buffers;

        type SlotAlloc = (DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>);
        let cap = self.max_ctx.min(EXTENT + capacity);
        let mut updated_slots: Vec<(usize, usize)> = Vec::new();
        let alloc_slot = |slot_cap: usize, int8: bool| -> Result<SlotAlloc, String> {
            let bytes = slot_cap * N_KV * HD * if int8 { 1 } else { 2 };
            let k = DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * bytes)?;
            let v = DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * bytes)?;
            let scales = if int8 {
                Some((
                    DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * slot_cap * N_KV * 4)?,
                    DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * slot_cap * N_KV * 4)?,
                ))
            } else {
                None
            };
            Ok((k, v, scales))
        };

        for index in 0..self.slots.len() {
            if crate::generated_low_ir::ink2_slot_kv_matches_1208_ir(
                self.slots[index].is_global,
                self.slots[index].kv_cap as u64,
                cap as u64,
            ) {
                continue;
            }
            let old_kv_cap = self.slots[index].kv_cap;
            let int8 = self.slots[index].k_scale.is_some();
            match alloc_slot(cap, int8) {
                Ok((k, v, scales)) => {
                    self.slots[index].kv_cap = cap;
                    self.slots[index].seq_kv_bytes = (cap
                        * N_KV
                        * HD
                        * crate::generated_low_ir::ink2_kv_bpt_1208_ir(int8) as usize)
                        as u64;
                    self.slots[index].seq_scale_bytes = (cap * N_KV * 4) as u64;
                    self.slots[index].k_cache = k;
                    self.slots[index].v_cache = v;
                    if let Some((ks, vs)) = scales {
                        self.slots[index].k_scale = Some(ks);
                        self.slots[index].v_scale = Some(vs);
                    }
                    updated_slots.push((index, old_kv_cap));
                }
                Err(err) => {
                    // Roll back `self.prefill` first (frees `(capacity - old_prefill_cap)` bytes!)
                    // and then restore every widened SWA slot back to `old_kv_cap`.
                    self.prefill = PrefillBuffers::new(
                        &self.ctx,
                        old_prefill_cap,
                        self.attn_split_g,
                        has_flash_tc,
                        self.has_neural_drafter(),
                    )?;
                    for (prev_i, prev_cap) in updated_slots.into_iter().rev() {
                        let p_int8 = self.slots[prev_i].k_scale.is_some();
                        let (rk, rv, rsc) = alloc_slot(prev_cap, p_int8)?;
                        self.slots[prev_i].kv_cap = prev_cap;
                        self.slots[prev_i].seq_kv_bytes =
                            (prev_cap * N_KV * HD * if p_int8 { 1 } else { 2 }) as u64;
                        self.slots[prev_i].seq_scale_bytes = (prev_cap * N_KV * 4) as u64;
                        self.slots[prev_i].k_cache = rk;
                        self.slots[prev_i].v_cache = rv;
                        if let Some((ks, vs)) = rsc {
                            self.slots[prev_i].k_scale = Some(ks);
                            self.slots[prev_i].v_scale = Some(vs);
                        }
                    }
                    return Err(err);
                }
            }
        }
        let need_own_cold = self.prefill.layer_workspace.pair_output.byte_len
            < Ink2HotExpertPoolGpu::COLD_STAGE_BYTES;
        if need_own_cold {
            let mut drop_pool = false;
            if let Some(ref pool_cell) = self.hot_expert_pool {
                let mut pool = pool_cell.borrow_mut();
                if pool.d_own_cold_stage.is_none() {
                    match DeviceBuf::alloc_zeroed(&self.ctx, Ink2HotExpertPoolGpu::COLD_STAGE_BYTES)
                    {
                        Ok(buf) => pool.d_own_cold_stage = Some(buf),
                        Err(_) => drop_pool = true,
                    }
                }
            }
            if drop_pool {
                self.hot_expert_pool = None;
            }
        }
        Ok(())
    }

    pub(crate) fn load_module_functions(
        ctx: &Arc<CudaContextHandle>,
        image: &[u8],
        pack_gpu_scales: bool,
        direct_device_tc: bool,
        direct_all: bool,
    ) -> Result<KernelFns, String> {
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, image.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
        }
        crate::cuda_ffi::register_module_symbols(module, image);
        let get_fn = |name: &str| -> Result<CUfunction, String> {
            if crate::cuda_ffi::registered_module_has_symbol(module, name) == Some(false) {
                return Err(format!("CUDA symbol `{name}` not present in module image"));
            }
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        let set_dyn_smem =
            |opt_f: Option<CUfunction>, bytes: i32| -> Result<Option<CUfunction>, String> {
                if let Some(f) = opt_f {
                    unsafe {
                        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
                        check_cu(
                            (ctx.api.cuFuncSetAttribute)(f, 8, bytes),
                            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                        )?;
                    }
                }
                Ok(opt_f)
            };
        let expert_kernels = |suffix: &str| -> Result<ExpertKernels, String> {
            let load = |name| get_fn(&format!("ink2_moe_{name}{suffix}"));
            let scalar_variant = if direct_all { "_u4" } else { "" };
            let load_scalar =
                |name| get_fn(&format!("ink2_moe_mxfp8_{name}{scalar_variant}{suffix}"));
            let tc_variant = if direct_device_tc { "_u4" } else { "" };
            let load_mxfp8_tc = |name, bytes| {
                let kernel = get_fn(&format!("ink2_moe_mxfp8_tc_{name}{tc_variant}{suffix}"));
                set_dyn_smem(kernel.ok(), bytes)
            };
            Ok(ExpertKernels {
                nvfp4_up_situ: Some(load("nvfp4_up_situ")?),
                nvfp4_down: load("nvfp4_down")?,
                nvfp4_dp4a_up_situ: Some(load("nvfp4_dp4a_up_situ")?),
                nvfp4_dp4a_up_half: load("nvfp4_dp4a_up_half").ok(),
                nvfp4_dp4a_up_half_q8: load("nvfp4_dp4a_up_half_q8").ok(),
                nvfp4_dp4a_up_lut_q8: load("nvfp4_dp4a_up_lut_q8").ok(),
                nvfp4_staged_up: get_fn("ink2_gather_nvfp4_up_192")
                    .ok()
                    .zip(load("nvfp4_dp4a_up_half_staged").ok()),
                nvfp4_dp4a_down: load("nvfp4_dp4a_down")?,
                nvfp4_dp4a_down_xw: load("nvfp4_dp4a_down_xw").ok(),
                ternary_up: load("ternary_dp4a_up_half_q8").ok(),
                ternary_down: load("ternary_dp4a_down_xw").ok(),
                ternary_down_conv: load("ternary_dp4a_down_xw_conv").ok(),
                ternary_tc_up: set_dyn_smem(load("ternary_tc_up_situ").ok(), 62_976)?,
                ternary_tc_up_t160: set_dyn_smem(load("ternary_tc_up_situ_t160").ok(), 58_112)?,
                ternary_tc_down: set_dyn_smem(load("ternary_tc_down").ok(), 62_976)?,
                ternary_tc_down_t160: set_dyn_smem(load("ternary_tc_down_t160").ok(), 58_112)?,
                nvfp4_dp4a_down_xw_conv: load("nvfp4_dp4a_down_xw_conv").ok(),
                mxfp8_up_situ: load("mxfp8_up_situ")?,
                mxfp8_up_situ_u4: load("mxfp8_up_situ_u4").ok(),
                mxfp8_down: load_scalar("down")?,
                mxfp8_down_xw: load_scalar("down_xw").ok(),
                mxfp8_down_xw_conv: load_scalar("down_xw_conv").ok(),
                nvfp4_dp4a_grouped_up_situ: load("nvfp4_dp4a_grouped_up_situ")?,
                nvfp4_dp4a_grouped_down: load("nvfp4_dp4a_grouped_down")?,
                mxfp8_grouped_up_situ: load_scalar("grouped_up_situ")?,
                mxfp8_grouped_down: load_scalar("grouped_down")?,
                nvfp4_dp4a_verify_up_half_q8: load("nvfp4_dp4a_verify_up_half_q8").ok(),
                nvfp4_dp4a_verify_up_lut_q8: load("nvfp4_dp4a_verify_up_lut_q8").ok(),
                nvfp4_dp4a_verify_down: load("nvfp4_dp4a_verify_down").ok(),
                nvfp4_dp4a_verify_down_conv: load("nvfp4_dp4a_verify_down_conv").ok(),
                ternary_verify_up: load("ternary_dp4a_verify_up_half_q8").ok(),
                ternary_verify_down: load("ternary_dp4a_verify_down").ok(),
                ternary_verify_down_conv: load("ternary_dp4a_verify_down_conv").ok(),
                mxfp8_verify_up_situ: load_scalar("verify_up_situ").ok(),
                mxfp8_verify_down: load_scalar("verify_down").ok(),
                mxfp8_verify_down_conv: load_scalar("verify_down_conv").ok(),
                nvfp4_tc_up_stage: set_dyn_smem(load("nvfp4_tc_up_stage").ok(), 62_976)?,
                nvfp4_tc_up_situ: set_dyn_smem(load("nvfp4_tc_up_situ").ok(), 62_976)?,
                nvfp4_tc_down: set_dyn_smem(load("nvfp4_tc_down").ok(), 62_976)?,
                nvfp4_tc_up_situ_t160: set_dyn_smem(load("nvfp4_tc_up_situ_t160").ok(), 58_112)?,
                nvfp4_tc_down_t160: set_dyn_smem(load("nvfp4_tc_down_t160").ok(), 58_112)?,
                mxfp8_tc_up_situ: load_mxfp8_tc("up_situ", 78_336)?,
                mxfp8_tc_down: load_mxfp8_tc("down", 78_336)?,
                mxfp8_tc_up_situ_t160: load_mxfp8_tc("up_situ_t160", 88_064)?,
                mxfp8_tc_down_t160: load_mxfp8_tc("down_t160", 88_064)?,
            })
        };
        let packed_experts = if pack_gpu_scales {
            expert_kernels("_packed_scales").ok()
        } else {
            None
        };
        let q8_tc_gemm_b = set_dyn_smem(get_fn("ink2_q8_tc_gemm_b").ok(), 64_512)?;
        let q8_tc_qkv3_gemm_b = set_dyn_smem(get_fn("ink2_q8_tc_qkv3_gemm_b").ok(), 64_512)?;
        let nvfp4_tc_up_stage_1term_k128 =
            set_dyn_smem(get_fn("ink2_moe_nvfp4_tc_up_stage_1term_k128").ok(), 62_976)?;
        let nvfp4_tc_up_situ_1term_k128 =
            set_dyn_smem(get_fn("ink2_moe_nvfp4_tc_up_situ_1term_k128").ok(), 62_976)?;
        let nvfp4_tc_down_1term_k128 =
            set_dyn_smem(get_fn("ink2_moe_nvfp4_tc_down_1term_k128").ok(), 62_976)?;
        let flash_attn_tc_q8_b = set_dyn_smem(get_fn("ink2_flash_attn_tc_q8_b").ok(), 64_512)?;
        let flash_attn_tc_q8_b_i8 =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_q8_b_i8").ok(), 64_512)?;
        let flash_attn_tc_split_b =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_split_b").ok(), 64_512)?;
        let flash_attn_tc_split_b_i8 =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_split_b_i8").ok(), 64_512)?;
        let flash_attn_tc_split80_b =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_split80_b").ok(), 100_352)?;
        let wide = set_dyn_smem(
            get_fn("ink2_moe_nvfp4_tc_up_stage_t160_packed_scales").ok(),
            58_112,
        )?;
        let single_gate = (|| {
            Some(SingleGateKernels {
                decode: get_fn("ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales").ok()?,
                verify: get_fn("ink2_moe_nvfp4_dp4a_verify_up_stage_q8_packed_scales").ok()?,
                grouped: get_fn("ink2_moe_nvfp4_dp4a_grouped_up_stage_packed_scales").ok()?,
                wide: wide?,
            })
        })();
        Ok(KernelFns {
            single_gate,
            pack_nvfp4_gate_stages: get_fn("ink2_pack_nvfp4_gate_stages").ok(),
            _module: module,
            experts: expert_kernels("")?,
            packed_experts,
            embed_rmsnorm: get_fn("ink2_embed_rmsnorm")?,
            rmsnorm_d: get_fn("ink2_rmsnorm_d")?,
            rmsnorm_quant_q8_64: get_fn("ink2_rmsnorm_quant_q8_64")?,
            depth_mix: get_fn("ink2_depth_mix")?,
            ctrl_down: get_fn("ink2_ctrl_down")?,
            ctrl_apply: get_fn("ink2_ctrl_apply")?,
            bf16_gemv: get_fn("ink2_bf16_gemv")?,
            quant_q8_64: get_fn("ink2_quant_q8_64")?,
            // The original v0.3 external cubin launches one warp per 16 columns.
            quant_q8_16: match get_fn("ink2_quant_q8_16_packed") {
                Ok(function) => Q8GroupKernel {
                    function,
                    columns_per_block: 128,
                    threads: 128,
                },
                Err(_) => Q8GroupKernel {
                    function: get_fn("ink2_quant_q8_16")?,
                    columns_per_block: 16,
                    threads: 32,
                },
            },
            q8_dp4a_gemv: get_fn("ink2_q8_dp4a_gemv")?,
            q8_dp4a_gemv_c3072: get_fn("ink2_q8_dp4a_gemv_c3072").ok(),
            q8_dp4a_gemv_c3072_r1: get_fn("ink2_q8_dp4a_gemv_c3072_r1").ok(),
            q8_dp4a_gemv_c2304: get_fn("ink2_q8_dp4a_gemv_c2304").ok(),
            q8_dp4a_gemv_c2304_r1: get_fn("ink2_q8_dp4a_gemv_c2304_r1").ok(),
            short_conv4: get_fn("ink2_short_conv4")?,
            prep_qkv_and_cache: get_fn("ink2_prep_qkv_and_cache")?,
            gqa_rel_sink_attn: get_fn("ink2_gqa_rel_sink_attn")?,
            gqa_attn_split: get_fn("ink2_gqa_attn_split").ok(),
            gqa_attn_split_i8: get_fn("ink2_gqa_attn_split_i8").ok(),
            gqa_attn_split_i8_u2: get_fn("ink2_gqa_attn_split_i8_u2").ok(),
            gqa_attn_split_dec: get_fn("ink2_gqa_attn_split_dec").ok(),
            gqa_attn_combine: get_fn("ink2_gqa_attn_combine").ok(),
            router_topk8: get_fn("ink2_router_topk8")?,
            router_gemv_topk8: get_fn("ink2_router_gemv_topk8").ok(),
            copy_d: get_fn("ink2_copy_d")?,
            argmax_and_inc_pos: get_fn("ink2_argmax_and_inc_pos")?,
            inc_pos: get_fn("ink2_inc_pos")?,
            embed_rmsnorm_b: get_fn("ink2_embed_rmsnorm_b")?,
            rmsnorm_d_b: get_fn("ink2_rmsnorm_d_b")?,
            rmsnorm_quant_q8_64_b: get_fn("ink2_rmsnorm_quant_q8_64_b")?,
            quant_q8_64_b: get_fn("ink2_quant_q8_64_b")?,
            depth_mix_b: get_fn("ink2_depth_mix_b")?,
            ctrl_down_b: get_fn("ink2_ctrl_down_b")?,
            ctrl_down_r4_b: get_fn("ink2_ctrl_down_r4_b").ok(),
            ctrl_down_r8_t2_b: get_fn("ink2_ctrl_down_r8_t2_b").ok(),
            ctrl_down_r8_b: get_fn("ink2_ctrl_down_r8_b").ok(),
            ctrl_apply_b: get_fn("ink2_ctrl_apply_b")?,
            ctrl_apply_t8_b: get_fn("ink2_ctrl_apply_t8_b").ok(),
            q8_dp4a_gemm_b: get_fn("ink2_q8_dp4a_gemm_b")?,
            short_conv4_b: get_fn("ink2_short_conv4_b")?,
            short_conv4_pair_b: get_fn("ink2_short_conv4_pair_b").ok(),
            prep_qkv_and_cache_b: get_fn("ink2_prep_qkv_and_cache_b")?,
            gqa_rel_sink_attn_b: get_fn("ink2_gqa_rel_sink_attn_b")?,
            bf16_gemm_router_b: get_fn("ink2_bf16_gemm_router_b")?,
            bf16_router_regx_b: get_fn("ink2_bf16_router_regx_b").ok(),
            bf16_gemv_router_b: get_fn("ink2_bf16_gemv_router_b").ok(),
            router_topk8_b: get_fn("ink2_router_topk8_b")?,
            build_expert_groups_b: get_fn("ink2_build_expert_groups_b")?,
            build_expert_groups_wide_b: get_fn("ink2_build_expert_groups_wide_b").ok(),
            build_expert_groups_par_b: get_fn("ink2_build_expert_groups_par_b").ok(),
            moe_combine_top8_b: get_fn("ink2_moe_combine_top8_b")?,
            inc_pos_by: get_fn("ink2_inc_pos_by")?,
            prep_qkv_and_cache_ms: get_fn("ink2_prep_qkv_and_cache_ms").ok(),
            gqa_attn_split_dec_ms: get_fn("ink2_gqa_attn_split_dec_ms").ok(),
            gqa_attn_split_i8_ms: get_fn("ink2_gqa_attn_split_i8_ms").ok(),
            gqa_attn_split_i8_u2_ms: get_fn("ink2_gqa_attn_split_i8_u2_ms").ok(),
            gqa_attn_combine_q8_dyn_ms: get_fn("ink2_gqa_attn_combine_q8_dyn_ms").ok(),
            short_conv4_ms: get_fn("ink2_short_conv4_ms").ok(),
            short_conv4_save_ms: get_fn("ink2_short_conv4_save_ms").ok(),
            short_conv4_vms: get_fn("ink2_short_conv4_vms").ok(),
            short_conv4_save_vms: get_fn("ink2_short_conv4_save_vms").ok(),
            conv_commit_ms: get_fn("ink2_conv_commit_ms").ok(),
            argmax_b: get_fn("ink2_argmax_b")?,
            conv_rewind: get_fn("ink2_conv_rewind")?,
            q8_dp4a_gemm_ktiled: get_fn("ink2_q8_dp4a_gemm_ktiled")?,
            mtp_tapmix: get_fn("mtp_tapmix")?,
            mtp_copy_anchor: get_fn("mtp_copy_anchor")?,
            mtp_ctx_store: get_fn("mtp_ctx_store")?,
            mtp_init_draft: get_fn("mtp_init_draft")?,
            mtp_qk_norm_rope: get_fn("mtp_qk_norm_rope")?,
            mtp_attn: get_fn("mtp_attn")?,
            mtp_attn_split: get_fn("mtp_attn_split").ok(),
            mtp_attn_merge: get_fn("mtp_attn_merge").ok(),
            mtp_add_inplace: get_fn("mtp_add_inplace")?,
            mtp_silu_mul: get_fn("mtp_silu_mul")?,
            mtp_concat_frnn: get_fn("mtp_concat_frnn")?,
            mtp_add_bias_rows: get_fn("mtp_add_bias_rows")?,
            mtp_markov_raw: get_fn("mtp_markov_raw")?,
            mtp_markov_step_q8: get_fn("mtp_markov_step_q8")?,
            mtp_fold_mv_q8: get_fn("mtp_fold_mv_q8")?,
            mtp_fold_fin: get_fn("mtp_fold_fin")?,
            depth_mix_rmsnorm_quant_q8_64_b: get_fn("ink2_depth_mix_rmsnorm_quant_q8_64_b").ok(),
            depth_mix_rmsnorm_d_quant_q8_16_b: get_fn("ink2_depth_mix_rmsnorm_d_quant_q8_16_b")
                .ok(),
            rmsnorm_d_quant_q8_16_b: get_fn("ink2_rmsnorm_d_quant_q8_16_b").ok(),
            ctrl_apply_coalesced_b: get_fn("ink2_ctrl_apply_coalesced_b").ok(),
            gqa_rel_sink_attn_q8_b: get_fn("ink2_gqa_rel_sink_attn_q8_b").ok(),
            gqa_rel_sink_attn_q8_b_i8: get_fn("ink2_gqa_rel_sink_attn_q8_b_i8").ok(),
            gqa_rel_sink_attn_q8_decode: get_fn("ink2_gqa_rel_sink_attn_q8_decode").ok(),
            gqa_rel_sink_attn_q8_decode_i8: get_fn("ink2_gqa_rel_sink_attn_q8_decode_i8").ok(),
            gqa_attn_combine_q8: get_fn("ink2_gqa_attn_combine_q8").ok(),
            gqa_attn_combine_q8_dyn: get_fn("ink2_gqa_attn_combine_q8_dyn").ok(),
            short_conv4_save: get_fn("ink2_short_conv4_save").ok(),
            short_conv4_save_b: get_fn("ink2_short_conv4_save_b").ok(),
            short_conv4_tiled: get_fn("ink2_short_conv4_tiled_b")
                .ok()
                .zip(get_fn("ink2_short_conv4_tiled_save_b").ok()),
            loop_pass_setup_b: get_fn("ink2_loop_pass_setup_b").ok(),
            q8_dp4a_qkv3_gemv: get_fn("ink2_q8_dp4a_qkv3_gemv").ok(),
            q8_dp4a_qkv3_gemv_r1: get_fn("ink2_q8_dp4a_qkv3_gemv_r1").ok(),
            short_conv4_kv2: get_fn("ink2_short_conv4_kv2").ok(),
            short_conv4_save_par_b: get_fn("ink2_short_conv4_save_par_b").ok(),
            short_conv4_save_par_vec4_b: get_fn("ink2_short_conv4_save_par_vec4_b").ok(),
            short_conv4_commit_hist_b: get_fn("ink2_short_conv4_commit_hist_b").ok(),
            q8_tc_gemm_b,
            q8_tc_qkv3_gemm_b,
            nvfp4_tc_up_stage_1term_k128,
            nvfp4_tc_up_situ_1term_k128,
            nvfp4_tc_down_1term_k128,
            quant_nvfp4_2term_b: get_fn("ink2_quant_nvfp4_2term_b").ok(),
            gather_nvfp4_sorted_b: get_fn("ink2_gather_nvfp4_sorted_b").ok(),
            expand_ternary_nibbles: get_fn("ink2_expand_ternary_pair_selectors").ok(),
            expand_mxfp8_indices: get_fn("ink2_expand_mxfp8_indices").ok(),
            quant_mxfp8_b: get_fn("ink2_quant_mxfp8_b").ok(),
            flash_attn_tc_q8_b,
            flash_attn_tc_q8_b_i8,
            f32_to_bf16_b: get_fn("ink2_f32_to_bf16_b").ok(),
            ctrl_norm_bf16_b: get_fn("ink2_ctrl_norm_bf16_b").ok(),
            bf16_tc_gemm_b: get_fn("ink2_bf16_tc_gemm_b").ok(),
            ctrl_apply_tc_b: get_fn("ink2_ctrl_apply_tc_b").ok(),
            moe_combine_top8_vec4_b: get_fn("ink2_moe_combine_top8_vec4_b").ok(),
            moe_combine_conv4_b: get_fn("ink2_moe_combine_conv4_b").ok(),
            moe_combine_top8_f16_b: get_fn("ink2_moe_combine_top8_f16_b").ok(),
            depth_mix_multi_b: get_fn("ink2_depth_mix_multi_b").ok(),
            quant_nvfp4_2term_1p_b: get_fn("ink2_quant_nvfp4_2term_1p_b").ok(),
            flash_attn_tc_split_b,
            flash_attn_tc_split_b_i8,
            flash_attn_tc_split80_b,
            flash_attn_split_combine_q8_b: get_fn("ink2_flash_attn_split_combine_q8_b").ok(),
            depth_mix_multi_ctrl_norm_bf16_b: get_fn("ink2_depth_mix_multi_ctrl_norm_bf16_b").ok(),
            depth_mix_inv: get_fn("ink2_depth_mix_inv").ok(),
            pdl_all_marker: get_fn("ink2_pdl_all_marker").ok(),
            ctrl_down_r4_fast: get_fn("ink2_ctrl_down_r4_fast").ok(),
            q8_dp4a_gemm_b8_fast: get_fn("ink2_q8_dp4a_gemm_b8_fast").ok(),
            q8_gemm_c2304_r8_b8: get_fn("ink2_q8_gemm_c2304_r8_b8").ok(),
            q8_gemm_c3072_r8_b8: get_fn("ink2_q8_gemm_c3072_r8_b8").ok(),
            q8_qkv3_r8_b8: get_fn("ink2_q8_qkv3_r8_b8").ok(),
            wo_conv4_save_c3072_r8_b8: get_fn("ink2_wo_conv4_save_c3072_r8_b8").ok(),
            bf16_gemv_router_b8: get_fn("ink2_bf16_gemv_router_b8").ok(),
            router_topk8_groups_par_b: get_fn("ink2_router_topk8_groups_par_b").ok(),
            q8_dp4a_gemm_b_ms4: get_fn("ink2_q8_dp4a_gemm_b_ms4").ok(),
            q8_dp4a_gemm_b_ms8: get_fn("ink2_q8_dp4a_gemm_b_ms8").ok(),
            kv_conv4_prep_cache: get_fn("ink2_kv_conv4_prep_cache").ok(),
            wo_conv4_save_c3072: get_fn("ink2_wo_conv4_save_c3072").ok(),
            build_expert_groups_active_b: get_fn("ink2_build_expert_groups_active_b").ok(),
            stage_cold_nvfp4_w13_b: get_fn("ink2_stage_cold_nvfp4_w13_b").ok(),
            router_topk8_groups_b: get_fn("ink2_router_topk8_groups_b").ok(),
            router_topk8_par: get_fn("ink2_router_topk8_par").ok(),
            router_topk8_par_b: get_fn("ink2_router_topk8_par_b").ok(),
            gqa_attn_g1_q8_decode: get_fn("ink2_gqa_attn_g1_q8_decode").ok(),
            gqa_attn_g1_q8_decode_i8: get_fn("ink2_gqa_attn_g1_q8_decode_i8").ok(),
            ctrl_down_r1_256_fast: get_fn("ink2_ctrl_down_r1_256_fast").ok(),
            sc_save_depth_mix_rmsnorm_d_quant_q8_16: get_fn(
                "ink2_sc_save_depth_mix_rmsnorm_d_quant_q8_16",
            )
            .ok(),
            sc_save_depth_mix_inv: get_fn("ink2_sc_save_depth_mix_inv").ok(),
            gqa_attn_split_fused_q8_dec: get_fn("ink2_gqa_attn_split_fused_q8_dec").ok(),
            gqa_attn_split_fused_q8_dec_i8: get_fn("ink2_gqa_attn_split_fused_q8_dec_i8").ok(),
            gqa_attn_split_fused_q8_verify: get_fn("ink2_gqa_attn_split_fused_q8_verify").ok(),
            gqa_attn_split_fused_q8_verify_i8: get_fn("ink2_gqa_attn_split_fused_q8_verify_i8")
                .ok(),
            gqa_attn_split_fused_q8_verify_tc16: get_fn("ink2_gqa_attn_split_fused_q8_verify_tc16")
                .ok(),
            argmax_par_and_inc_pos: get_fn("ink2_argmax_par_and_inc_pos").ok(),
            apply_bitset_mask_f32: get_fn("ink2_apply_bitset_mask_f32").ok(),
            argmax_par_b: get_fn("ink2_argmax_par_b").ok(),
            depth_mix_rmsnorm_f32_quant_q8_64_b: get_fn("ink2_depth_mix_rmsnorm_f32_quant_q8_64_b")
                .ok(),
            rmsnorm_quant_q8_16_2t_b: get_fn("ink2_rmsnorm_quant_q8_16_2t_b").ok(),
            quant_q8_16_2t_b: get_fn("ink2_quant_q8_16_2t_b").ok(),
            depth_mix_rmsnorm_quant_q8_16_2t_b: get_fn("ink2_depth_mix_rmsnorm_quant_q8_16_2t_b")
                .ok(),
            q8_16_2t_gemv_c2304_r1: get_fn("ink2_q8_16_2t_gemv_c2304_r1").ok(),
            q8_16_2t_gemv_c3072_r1: get_fn("ink2_q8_16_2t_gemv_c3072_r1").ok(),
            q8_16_2t_qkv3_gemv_r1: get_fn("ink2_q8_16_2t_qkv3_gemv_r1").ok(),
            wo_conv4_save_q8_16_2t_c3072_r1: get_fn("ink2_wo_conv4_save_q8_16_2t_c3072_r1").ok(),
            q8_16_2t_gemm_c2304_r8_b8: get_fn("ink2_q8_16_2t_gemm_c2304_r8_b8").ok(),
            q8_16_2t_gemm_c3072_r8_b8: get_fn("ink2_q8_16_2t_gemm_c3072_r8_b8").ok(),
            q8_16_2t_qkv3_r8_b8: get_fn("ink2_q8_16_2t_qkv3_r8_b8").ok(),
            wo_conv4_save_q8_16_2t_c3072_r8_b8: get_fn("ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8")
                .ok(),
            gqa_attn_g1_q8_16_2t_decode: get_fn("ink2_gqa_attn_g1_q8_16_2t_decode").ok(),
            gqa_attn_split_fused_q8_16_2t_dec: get_fn("ink2_gqa_attn_split_fused_q8_16_2t_dec")
                .ok(),
            gqa_attn_split_fused_q8_16_2t_verify: get_fn(
                "ink2_gqa_attn_split_fused_q8_16_2t_verify",
            )
            .ok(),
            gqa_attn_split_fused_q8_16_2t_verify_tc16: get_fn(
                "ink2_gqa_attn_split_fused_q8_16_2t_verify_tc16",
            )
            .ok(),
        })
    }

    /// Attach a Native MIT MemT Persistent Memory Sidecar (`inkling2-memt-*.safetensors`)
    /// and optionally load a portable `12.58 MB` `memory_state.safetensors` (`#258`, `v2.2.0`).
    pub fn attach_memt_with_cuda(
        &mut self,
        sidecar_path: &Path,
        state_path: Option<&Path>,
        memt_cuda_src: &str,
    ) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        let mut sidecar =
            Inkling2MemTSidecarGpu::load_with_cuda(&self.ctx, sidecar_path, memt_cuda_src)?;
        if let Some(sp) = state_path {
            if sp.exists() {
                sidecar.load_state_file(sp)?;
                sidecar.mode = MemTMode::Read;
            }
        }
        self.memt = Some(sidecar);
        // Invalidate any captured decode CUDA graphs so they recapture with MemT active.
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        Ok(())
    }

    /// Zero all 8 persistent MemT states (`12.58 MB`) and disable readout until next commit/load.
    pub fn memt_reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        if let Some(memt) = self.memt.as_mut() {
            memt.reset_state()?;
            memt.mode = MemTMode::Off;
            self.decode_graph = None;
            self.decode_graph_short = None;
            self.prefill_graph = None;
        }
        Ok(())
    }

    /// Load a portable `memory_state.safetensors` into the attached MemT sidecar and enable Read mode.
    pub fn memt_load_state(&mut self, path: &Path) -> Result<(), String> {
        self.ctx.bind_current()?;
        let memt = self
            .memt
            .as_mut()
            .ok_or_else(|| "MemT sidecar is not attached".to_string())?;
        memt.load_state_file(path)?;
        memt.mode = MemTMode::Read;
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        Ok(())
    }

    /// Save the current MemT persistent memory state to `memory_state.safetensors` (`12.58 MB`).
    pub fn memt_save_state(&self, path: &Path) -> Result<(), String> {
        self.ctx.bind_current()?;
        let memt = self
            .memt
            .as_ref()
            .ok_or_else(|| "MemT sidecar is not attached".to_string())?;
        memt.save_state_file(path)
    }

    /// Enable or disable MemT readout (`Read` vs `Off`) without losing stored state.
    pub fn memt_set_read_enabled(&mut self, enabled: bool) {
        if let Some(memt) = self.memt.as_mut() {
            let next_mode = if enabled && memt.has_state {
                MemTMode::Read
            } else {
                MemTMode::Off
            };
            if memt.mode != next_mode {
                memt.mode = next_mode;
                self.decode_graph = None;
                self.decode_graph_short = None;
                self.prefill_graph = None;
            }
        }
    }

    /// Commit `tokens` into all 8 MemT persistent memory states using `sleep_passes` (>= 1;
    /// `2` = 2-pass Sleep Consolidation: Pass 0 `Commit`, Pass 1..K-1 `CommitRead`), then
    /// clear KV cache (`reset()`) and switch to `MemTMode::Read` for pure Zero-History recall.
    pub fn memt_commit_tokens(
        &mut self,
        tokens: &[u32],
        sleep_passes: usize,
        reset_first: bool,
        max_decay: f32,
        max_head_norm: f32,
    ) -> Result<(), String> {
        if !crate::generated_low_ir::ink2_df2_has_rows_1208_ir(tokens.len() as u64) {
            return Ok(());
        }
        self.ctx.bind_current()?;
        {
            let memt = self
                .memt
                .as_mut()
                .ok_or_else(|| "MemT sidecar is not attached".to_string())?;
            if reset_first {
                memt.reset_state()?;
            }
            memt.max_decay = max_decay;
            memt.max_head_norm = max_head_norm;
        }
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;

        let passes = sleep_passes.max(1);
        for p in 0..passes {
            if let Some(memt) = self.memt.as_mut() {
                if p == 0 {
                    memt.mode = MemTMode::Commit;
                } else {
                    memt.has_state = true;
                    memt.mode = MemTMode::CommitRead;
                }
            }
            self.reset()?;
            let _ = self.prefill_tokens(tokens)?;
            self.ctx.sync_compute()?;
        }

        if let Some(memt) = self.memt.as_mut() {
            memt.has_state = true;
            memt.mode = MemTMode::Read;
            memt.max_decay = 1.0;
            memt.max_head_norm = 0.0;
        }
        self.reset()?;
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        Ok(())
    }

    /// Stage-1 Neural Write-Gate probe (`wg_max, wg_mean`) over `tokens[pre_len..pre_len+txt_len]`
    /// with zero delta-rule state mutation. Clears KV cache afterward.
    pub fn memt_probe_write_gate(
        &mut self,
        tokens: &[u32],
        pre_len: usize,
        txt_len: usize,
    ) -> Result<(f32, f32), String> {
        if !crate::generated_low_ir::ink2_df2_has_rows_1208_ir(tokens.len() as u64) {
            return Ok((0.0, 0.0));
        }
        self.ctx.bind_current()?;
        let prev_mode = self
            .memt
            .as_ref()
            .ok_or_else(|| "MemT sidecar is not attached".to_string())?
            .mode;
        if let Some(memt) = self.memt.as_mut() {
            memt.mode = MemTMode::ProbeWg;
            memt.ensure_scratch(tokens.len())?;
        }
        self.reset()?;
        let _ = self.prefill_tokens(tokens)?;
        let scores = self
            .memt
            .as_ref()
            .unwrap()
            .read_wg_scores(tokens.len(), pre_len, txt_len)?;
        if let Some(memt) = self.memt.as_mut() {
            memt.mode = prev_mode;
        }
        self.reset()?;
        Ok(scores)
    }

    /// Apply a packed `uint32_t` grammar allow-bitset (`~25 KB`, 32x smaller than `f32[VOCAB]`)
    /// directly onto `d_logits` on GPU (`0-ULP` for allowed tokens, `-inf` for disallowed, `#454`).
    pub fn apply_grammar_bitset(&self, bitset: &crate::grammar::AllowBitset) -> Result<(), String> {
        let Some(f_mask) = self.fns.apply_bitset_mask_f32 else {
            return Err("ink2_apply_bitset_mask_f32 kernel not present in CUDA module".into());
        };
        let words = bitset.as_u32_slice();
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let d_bits = DeviceBuf::from_host_bytes(&self.ctx, bytes)?;
        let mut p_logits = self.d_logits.ptr;
        let mut p_bits = d_bits.ptr;
        let mut v_sz = bitset.n_vocab().min(VOCAB) as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_logits as *mut _) as *mut c_void,
            (&mut p_bits as *mut _) as *mut c_void,
            (&mut v_sz as *mut _) as *mut c_void,
        ];
        let gx = (v_sz as u32).div_ceil(256);
        self.launch(self.ctx.compute_stream, f_mask, (gx, 1), 256, &mut args)?;
        self.ctx.sync_compute()
    }

    /// Attach chat-role [`crate::basin_kv::RoleSpan`]s for `AuthorityKV` (`#697`).
    /// Strict `0-ULP` no-op when `BasinKV` (`--sparse-kv`) is disabled.
    pub fn set_basin_kv_authority_spans(&mut self, spans: &[crate::basin_kv::RoleSpan]) {
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().set_authority_spans(self.cur_seq, spans);
        }
    }

    pub fn current_pos(&self) -> usize {
        self.host_pos
    }

    pub fn basin_kv_enabled(&self) -> bool {
        self.basin_kv.is_some()
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.host_pos = 0;
        self.logits_dirty.set(false);
        self.spec_drafted_total = 0;
        self.spec_accepted_total = 0;
        self.spec_copy_rounds = 0;
        self.spec_pattern_rounds = 0;
        self.spec_pattern_accepted = 0;
        self.spec_verify_steps = 0;
        if let Some(ref mut d) = self.drafter {
            d.reset();
        }
        if let Some(ref mut d) = self.dflash2 {
            d.reset();
        }
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().reset_seq(self.cur_seq);
        }
        if let Some(ref bkv) = self.bounded_kv {
            bkv.borrow_mut().reset(&self.ctx)?;
        }
        self.draft_sel[self.cur_seq] = DraftSel::default();
        if let Some(slot) = self.seq_forbid_thinking.get_mut(self.cur_seq) {
            *slot = false;
        }
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(self.d_pos.ptr, 0, 4, stream),
                "zero pos",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(self.d_global_pos.ptr, 0, 4, stream),
                "zero global_pos",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(
                    self.d_sync_counters.ptr,
                    0,
                    self.d_sync_counters.byte_len,
                    stream,
                ),
                "zero sync counters",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(
                    self.conv_history.ptr
                        + (self.cur_seq * self.conv_history.byte_len / self.n_seqs) as u64,
                    0,
                    self.conv_history.byte_len / self.n_seqs,
                    stream,
                ),
                "zero convolution histories",
            )?;
        }
        self.ctx.sync_compute()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_smem(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_smem_3d(
            stream,
            func,
            (grid.0, grid.1, 1),
            block,
            shared_mem_bytes,
            params,
        )
    }

    pub(crate) fn launch_smem_3d(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: u32,
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.pdl_all {
            let opt_in_max_smem = shared_mem_bytes > 49_152;
            let contract = crate::cuda_ffi::CudaLaunchContract::new(
                grid,
                block,
                0,
                shared_mem_bytes,
                opt_in_max_smem,
                0,
            );
            return crate::cuda_ffi::launch_pdl_3d_with_contract(
                &self.ctx, stream, func, contract, params,
            );
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block,
                    1,
                    1,
                    shared_mem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                &format!("cuLaunchKernel(grid={grid:?}, block={block}, smem={shared_mem_bytes})"),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_smem(stream, func, grid, block, 0, params)
    }

    // Uses the ordinary stream ordering at both scratch reuse boundaries. The next
    // projection can overwrite the buffer after its preceding consumer completes.
    pub(crate) fn mxfp8_weight_ptr(
        &self,
        stream: CUstream,
        weight: &TierBuf,
        expert_bytes: usize,
        selected: bool,
    ) -> Result<CUdeviceptr, String> {
        let Some(scratch) = &self.device_codebook_scratch else {
            return Ok(weight.ptr());
        };
        let mut src = weight.ptr();
        let mut dst = scratch.ptr;
        let mut ids = if selected { self.d_sel_ids.ptr } else { 0 };
        let mut words = (expert_bytes / 8) as u32;
        let mut args = [
            (&mut src as *mut _) as *mut c_void,
            (&mut dst as *mut _) as *mut c_void,
            (&mut ids as *mut _) as *mut c_void,
            (&mut words as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns
                .expand_mxfp8_indices
                .ok_or("missing device codebook kernel")?,
            (64, if selected { TOP_K } else { N_EXP } as u32),
            256,
            &mut args,
        )?;
        Ok(dst)
    }

    pub(crate) fn raw_nvfp4_down(
        &self,
        il: usize,
        stream: CUstream,
        weight: &TierBuf,
    ) -> Result<CUdeviceptr, String> {
        self.expand_nvfp4(
            stream,
            weight,
            self.ternary_down_scratch
                .as_ref()
                .filter(|_| self.ternary_down_layers[il]),
            N_EXP * D * FF / 16,
        )
    }

    pub(crate) fn raw_nvfp4_up(
        &self,
        stream: CUstream,
        weight: &TierBuf,
    ) -> Result<CUdeviceptr, String> {
        let scratch = self
            .ternary_up_scratch
            .as_ref()
            .filter(|_| matches!(weight, TierBuf::Vram(_)));
        self.expand_nvfp4(stream, weight, scratch, N_EXP * D * FF / 8)
    }

    pub(crate) fn expand_nvfp4(
        &self,
        stream: CUstream,
        weight: &TierBuf,
        scratch: Option<&DeviceBuf>,
        groups: usize,
    ) -> Result<CUdeviceptr, String> {
        let Some(scratch) = scratch else {
            return Ok(weight.ptr());
        };
        let mut src = weight.ptr();
        let mut dst = scratch.ptr;
        let mut count = groups as u32;
        let mut args = [
            (&mut src as *mut _) as *mut c_void,
            (&mut dst as *mut _) as *mut c_void,
            (&mut count as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns
                .expand_ternary_nibbles
                .ok_or("missing ternary expansion kernel")?,
            (4096, 1),
            256,
            &mut args,
        )?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_pdl(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0,
                    gridDimY: grid.1,
                    gridDimZ: 1,
                    blockDimX: block,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: 0,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        &format!("cuLaunchKernelEx(grid={grid:?}, block={block})"),
                    )
                };
            }
        }
        self.launch_smem(stream, func, grid, block, 0, params)
    }

    pub(crate) fn enqueue_copy_d(
        &self,
        stream: CUstream,
        src: CUdeviceptr,
        dst: CUdeviceptr,
    ) -> Result<(), String> {
        let mut p_src = src;
        let mut p_dst = dst;
        let mut n = D as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_src as *mut _) as *mut c_void,
            (&mut p_dst as *mut _) as *mut c_void,
            (&mut n as *mut _) as *mut c_void,
        ];
        self.launch_pdl(stream, self.fns.copy_d, (9, 1), 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_ctrl_n(
        &self,
        stream: CUstream,
        cur_ptr: CUdeviceptr,
        msg_ptr: CUdeviceptr,
        inv_cur_ptr: CUdeviceptr,
        inv_msg_ptr: CUdeviceptr,
        ctrl: &CtrlGpu,
        n_ctrls: u32,
    ) -> Result<(), String> {
        let mut p_cur = cur_ptr;
        let mut p_msg = msg_ptr;
        let mut p_down = ctrl.down.ptr;
        let mut p_g = self.d_ctrl_g.ptr;
        if let (true, Some(f_r1)) = (
            self.ctrl_r1 && inv_cur_ptr != 0 && inv_msg_ptr != 0,
            self.fns.ctrl_down_r1_256_fast,
        ) {
            let mut p_ic = inv_cur_ptr;
            let mut p_im = inv_msg_ptr;
            let mut args_r1: [*mut c_void; 6] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_ic as *mut _) as *mut c_void,
                (&mut p_im as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_r1, (64, n_ctrls), 256, &mut args_r1)?;
        } else if let (true, Some(f_r4)) = (
            inv_cur_ptr != 0 && inv_msg_ptr != 0,
            self.fns.ctrl_down_r4_fast,
        ) {
            let mut p_ic = inv_cur_ptr;
            let mut p_im = inv_msg_ptr;
            let mut args_r4: [*mut c_void; 6] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_ic as *mut _) as *mut c_void,
                (&mut p_im as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_r4, (16, n_ctrls), 256, &mut args_r4)?;
        } else {
            let mut args1: [*mut c_void; 4] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.ctrl_down, (64, n_ctrls), 256, &mut args1)?;
        }

        let mut p_gain = ctrl.gain.ptr;
        let mut p_forget = ctrl.forget.ptr;
        if let Some(f_coal) = self.fns.ctrl_apply_coalesced_b {
            let mut b_one = 1i32;
            let mut args2: [*mut c_void; 6] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_gain as *mut _) as *mut c_void,
                (&mut p_forget as *mut _) as *mut c_void,
                (&mut b_one as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_coal, (36, n_ctrls), 64, &mut args2)
        } else {
            let mut args2: [*mut c_void; 5] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_gain as *mut _) as *mut c_void,
                (&mut p_forget as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.ctrl_apply, (9, n_ctrls), 256, &mut args2)
        }
    }

    pub(crate) fn enqueue_rmsnorm_quant_q8_64(
        &self,
        stream: CUstream,
        inp_ptr: CUdeviceptr,
        gamma_ptr: CUdeviceptr,
        count: u32,
    ) -> Result<(), String> {
        let mut pin = inp_ptr;
        let mut pg = gamma_ptr;
        let mut pq = self.d_act_q8_64.ptr;
        let mut ps = self.d_act_sc_64.ptr;
        let mut args: [*mut c_void; 4] = [
            (&mut pin as *mut _) as *mut c_void,
            (&mut pg as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
        ];
        self.launch_pdl(
            stream,
            self.fns.rmsnorm_quant_q8_64,
            (count, 1),
            256,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_bf16_gemv(
        &self,
        stream: CUstream,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        rows: i32,
        cols: i32,
        softcap: f32,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut r = rows;
        let mut c = cols;
        let mut sc = softcap;
        let mut args: [*mut c_void; 6] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
            (&mut sc as *mut _) as *mut c_void,
        ];
        // One warp per row either way (bit-identical). Small outputs such as the 128-row router
        // use one warp per CTA so the rows land on different SMs.
        let (grid_x, block) = if crate::generated_low_ir::ink2_rows_small_quant_1208_ir(rows as u64)
        {
            (rows as u32, 32)
        } else {
            ((rows as u32).div_ceil(8), 256)
        };
        self.launch_pdl(stream, self.fns.bf16_gemv, (grid_x, 1), block, &mut args)
    }

    pub(crate) fn enqueue_quant_q8_64(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        cols: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let mut pq = self.d_act_q8_64.ptr;
        let mut ps = self.d_act_sc_64.ptr;
        let mut args: [*mut c_void; 3] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns.quant_q8_64,
            ((cols / 64) as u32, 1),
            64,
            &mut args,
        )
    }

    pub(crate) fn enqueue_quant_q8_16(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        n_vecs: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.enqueue_quant_q8_groups(
            stream,
            x_ptr,
            self.d_act_q8_16.ptr,
            self.d_act_sc_16.ptr,
            n_vecs,
            cols,
        )
    }

    pub(crate) fn enqueue_quant_q8_groups(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        mut codes: CUdeviceptr,
        mut scales: CUdeviceptr,
        n_vecs: usize,
        cols: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let kernel = &self.fns.quant_q8_16;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut codes as *mut _) as *mut c_void,
            (&mut scales as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
        ];
        let grid = (
            cols.div_ceil(kernel.columns_per_block) as u32,
            n_vecs as u32,
        );
        if crate::generated_low_ir::ink2_quant_cols128_1208_ir(kernel.columns_per_block as u64) {
            self.launch_pdl(stream, kernel.function, grid, kernel.threads, &mut args)
        } else {
            self.launch(stream, kernel.function, grid, kernel.threads, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_q8_gemv_slice_at(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        y_ptr: CUdeviceptr,
        softcap: f32,
    ) -> Result<(), String> {
        self.enqueue_q8_gemv_ptrs(
            stream,
            w.codes.ptr,
            w.scales64.ptr,
            w.cols,
            row_offset,
            rows,
            act_slot,
            y_ptr,
            softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_q8_gemv_ptrs(
        &self,
        stream: CUstream,
        w_codes_ptr: CUdeviceptr,
        w_scales_ptr: CUdeviceptr,
        w_cols: i32,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        y_ptr: CUdeviceptr,
        softcap: f32,
    ) -> Result<(), String> {
        let cols = w_cols as usize;
        assert!(
            cols > 0 && cols.is_multiple_of(64) && cols <= 3072,
            "ink2_q8_dp4a_gemv requires cols in 64..=3072 (multiple of 64), got {cols}"
        );
        let mut pw = w_codes_ptr + (row_offset * cols) as u64;
        let mut pws = w_scales_ptr + (row_offset * (cols / 64) * 4) as u64;
        let mut px = self.d_act_q8_64.ptr + (act_slot * cols) as u64;
        let mut pxs = self.d_act_sc_64.ptr + (act_slot * (cols / 64) * 4) as u64;
        let mut py = y_ptr;
        let mut r = rows;
        let mut c = w_cols;
        let mut sc = softcap;
        let mut args: [*mut c_void; 8] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut pws as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
            (&mut sc as *mut _) as *mut c_void,
        ];
        let grid_x_16 = (rows as u32).div_ceil(16);
        let grid_x_8 = (rows as u32).div_ceil(8);
        // `wo` (cols 3072) and `wq_all`/`unembed` (cols 2304) have load-hoisted + PDL twins with the same arithmetic.
        let r1_fn_3072 = if self.c3072_r1 {
            self.fns.q8_dp4a_gemv_c3072_r1
        } else {
            None
        };
        let r1_fn_2304 =
            if crate::generated_low_ir::ink2_c3072_r1_fits_1208_ir(self.c3072_r1, rows as u64) {
                self.fns.q8_dp4a_gemv_c2304_r1
            } else {
                None
            };
        let (f, grid_x, use_pdl) = match (
            cols,
            r1_fn_3072,
            self.fns.q8_dp4a_gemv_c3072,
            r1_fn_2304,
            self.fns.q8_dp4a_gemv_c2304,
        ) {
            (3072, Some(f), _, _, _) => (f, grid_x_8, true),
            (3072, None, Some(f), _, _) => (f, grid_x_16, true),
            (2304, _, _, Some(f), _) => (f, grid_x_8, true),
            (2304, _, _, None, Some(f)) => (f, grid_x_16, true),
            _ => (self.fns.q8_dp4a_gemv, grid_x_16, false),
        };
        if use_pdl {
            self.launch_pdl(stream, f, (grid_x, 1), 256, &mut args)
        } else {
            self.launch(stream, f, (grid_x, 1), 256, &mut args)
        }
    }

    /// Fused G=0 attention + Q8_64 epilogue for this slot's KV format (FP16 or opt-in INT8).
    /// `None` falls back to the unfused attention + separate quantization path.
    /// `staged`: the latency-staged variant for single-token decode and small verify batches
    /// (falls back to the plain kernel when the cubin lacks it).
    pub(crate) fn attn_q8_fn(&self, st: &SlotStateGpu, staged: bool) -> Option<CUfunction> {
        match (st.k_scale.is_some(), staged) {
            (false, false) => self.fns.gqa_rel_sink_attn_q8_b,
            (false, true) => self
                .fns
                .gqa_rel_sink_attn_q8_decode
                .or(self.fns.gqa_rel_sink_attn_q8_b),
            (true, false) => self.fns.gqa_rel_sink_attn_q8_b_i8,
            (true, true) => self
                .fns
                .gqa_rel_sink_attn_q8_decode_i8
                .or(self.fns.gqa_rel_sink_attn_q8_b_i8),
        }
    }

    pub(crate) fn attn_g1_q8_fn(&self, st: &SlotStateGpu) -> Option<CUfunction> {
        if !self.g1_attn {
            return None;
        }
        if st.k_scale.is_some() {
            self.fns.gqa_attn_g1_q8_decode_i8
        } else {
            self.fns.gqa_attn_g1_q8_decode
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_rmsnorm_quant_q8_16_2t_b(
        &self,
        stream: CUstream,
        inp_ptr: CUdeviceptr,
        gamma_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        out_sc_ptr: CUdeviceptr,
        count: u32,
        b_len: usize,
        use_pdl: bool,
    ) -> Result<(), String> {
        let f = self
            .fns
            .rmsnorm_quant_q8_16_2t_b
            .ok_or("missing ink2_rmsnorm_quant_q8_16_2t_b")?;
        let mut pin = inp_ptr;
        let mut pg = gamma_ptr;
        let mut pq = out_q8_ptr;
        let mut ps = out_sc_ptr;
        let mut b_i32 = b_len as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut pin as *mut _) as *mut c_void,
            (&mut pg as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
        ];
        if use_pdl {
            self.launch_pdl(stream, f, (b_len as u32, count), 256, &mut args)
        } else {
            self.launch(stream, f, (b_len as u32, count), 256, &mut args)
        }
    }

    pub(crate) fn enqueue_quant_q8_16_2t_b(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        out_sc_ptr: CUdeviceptr,
        cols: usize,
        b_len: usize,
    ) -> Result<(), String> {
        let f = self
            .fns
            .quant_q8_16_2t_b
            .ok_or("missing ink2_quant_q8_16_2t_b")?;
        let mut px = x_ptr;
        let mut pq = out_q8_ptr;
        let mut ps = out_sc_ptr;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
        ];
        self.launch(stream, f, ((cols / 64) as u32, b_len as u32), 32, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_q8_16_2t_gemm_slice_at(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        b_len: usize,
        act_codes_ptr: CUdeviceptr,
        act_scales_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        y_stride: i32,
        use_pdl: bool,
    ) -> Result<(), String> {
        let cols = w.cols as usize;
        let (ref codes16, ref scales16) = *w
            .q16
            .as_ref()
            .ok_or("PlanarQ8Gpu missing q16 plane for attn_q8_16")?;
        let f = match cols {
            2304 => self
                .fns
                .q8_16_2t_gemm_c2304_r8_b8
                .ok_or("missing ink2_q8_16_2t_gemm_c2304_r8_b8")?,
            3072 => self
                .fns
                .q8_16_2t_gemm_c3072_r8_b8
                .ok_or("missing ink2_q8_16_2t_gemm_c3072_r8_b8")?,
            _ => return Err(format!("unsupported q8_16_2t cols {cols}")),
        };
        let mut pw = codes16.ptr + (row_offset * cols) as u64;
        let mut pws = scales16.ptr + (row_offset * (cols / 16) * 2) as u64;
        let mut px = act_codes_ptr + (act_slot * b_len * 2 * cols) as u64;
        let mut pxs = act_scales_ptr + (act_slot * b_len * 2 * (cols / 16) * 4) as u64;
        let mut py = y_ptr;
        let mut r = rows;
        let gx = (rows as u32).div_ceil(8);
        if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
            let r1_opt = match cols {
                2304 => self.fns.q8_16_2t_gemv_c2304_r1,
                3072 => self.fns.q8_16_2t_gemv_c3072_r1,
                _ => None,
            };
            if let Some(f_r1) = r1_opt {
                let mut args_r1: [*mut c_void; 6] = [
                    (&mut pw as *mut _) as *mut c_void,
                    (&mut pws as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut py as *mut _) as *mut c_void,
                    (&mut r as *mut _) as *mut c_void,
                ];
                return if use_pdl {
                    self.launch_pdl(stream, f_r1, (gx, 1), 256, &mut args_r1)
                } else {
                    self.launch(stream, f_r1, (gx, 1), 256, &mut args_r1)
                };
            }
        }
        let mut b_i32 = b_len as i32;
        let mut ys = y_stride;
        let mut args: [*mut c_void; 8] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut pws as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
            (&mut ys as *mut _) as *mut c_void,
        ];
        if use_pdl {
            self.launch_pdl(stream, f, (gx, 1), 256, &mut args)
        } else {
            self.launch(stream, f, (gx, 1), 256, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_q8_16_2t_qkv3(
        &self,
        stream: CUstream,
        l: &LayerGpu,
        act_codes_ptr: CUdeviceptr,
        act_scales_ptr: CUdeviceptr,
        y_q_ptr: CUdeviceptr,
        y_k_ptr: CUdeviceptr,
        y_v_ptr: CUdeviceptr,
        b_len: usize,
        use_pdl: bool,
    ) -> Result<(), String> {
        let f = self
            .fns
            .q8_16_2t_qkv3_r8_b8
            .ok_or("missing ink2_q8_16_2t_qkv3_r8_b8")?;
        let (ref wq_c16, ref wq_s16) = *l.wq_all_q8.q16.as_ref().unwrap();
        let (mut pwk, mut pwks, mut pwv, mut pwvs, kv_rows) = if l.global {
            let (ref kc, ref ks) = *l.wk_glob_q8.as_ref().unwrap().q16.as_ref().unwrap();
            let (ref vc, ref vs) = *l.wv_glob_q8.as_ref().unwrap().q16.as_ref().unwrap();
            (
                kc.ptr,
                ks.ptr,
                vc.ptr,
                vs.ptr,
                crate::generated_low_ir::ink2_kv_rows_1208_ir(true) as i32,
            )
        } else {
            (
                wq_c16.ptr + (SWA_K_OFFSET * D) as u64,
                wq_s16.ptr + (SWA_K_OFFSET * (D / 16) * 2) as u64,
                wq_c16.ptr + (SWA_V_OFFSET * D) as u64,
                wq_s16.ptr + (SWA_V_OFFSET * (D / 16) * 2) as u64,
                crate::generated_low_ir::ink2_kv_rows_1208_ir(false) as i32,
            )
        };
        let mut pwq = wq_c16.ptr;
        let mut pwqs = wq_s16.ptr;
        let mut px = act_codes_ptr;
        let mut pxs = act_scales_ptr;
        let mut pyq = y_q_ptr;
        let mut pyk = y_k_ptr;
        let mut pyv = y_v_ptr;
        let mut rq = QRGS_ROWS as i32;
        let mut rkv = kv_rows;
        let nb_q = (QRGS_ROWS as u32).div_ceil(8);
        let nb_kv = (kv_rows as u32).div_ceil(8);
        let gx = nb_q + 2 * nb_kv;
        if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
            if let Some(f_r1) = self.fns.q8_16_2t_qkv3_gemv_r1 {
                let mut args_r1: [*mut c_void; 13] = [
                    (&mut pwq as *mut _) as *mut c_void,
                    (&mut pwqs as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pwks as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pwvs as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pyq as *mut _) as *mut c_void,
                    (&mut pyk as *mut _) as *mut c_void,
                    (&mut pyv as *mut _) as *mut c_void,
                    (&mut rq as *mut _) as *mut c_void,
                    (&mut rkv as *mut _) as *mut c_void,
                ];
                return if use_pdl {
                    self.launch_pdl(stream, f_r1, (gx, 1), 256, &mut args_r1)
                } else {
                    self.launch(stream, f_r1, (gx, 1), 256, &mut args_r1)
                };
            }
        }
        let mut yqs = SWA_ALL_ROWS as i32;
        let mut bi = b_len as i32;
        let mut args: [*mut c_void; 15] = [
            (&mut pwq as *mut _) as *mut c_void,
            (&mut pwqs as *mut _) as *mut c_void,
            (&mut pwk as *mut _) as *mut c_void,
            (&mut pwks as *mut _) as *mut c_void,
            (&mut pwv as *mut _) as *mut c_void,
            (&mut pwvs as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut pyq as *mut _) as *mut c_void,
            (&mut pyk as *mut _) as *mut c_void,
            (&mut pyv as *mut _) as *mut c_void,
            (&mut rq as *mut _) as *mut c_void,
            (&mut rkv as *mut _) as *mut c_void,
            (&mut yqs as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
        ];
        if use_pdl {
            self.launch_pdl(stream, f, (gx, 1), 256, &mut args)
        } else {
            self.launch(stream, f, (gx, 1), 256, &mut args)
        }
    }

    /// A GPU drafter (DSpark or DFlash 2) consumes the target taps, so the paths that capture
    /// them (tap buffers, unfused final norm) must stay on.
    pub fn has_neural_drafter(&self) -> bool {
        self.drafter.is_some() || self.dflash2.is_some()
    }

    pub(crate) fn has_short_decode_regime(&self) -> bool {
        self.short_unsplit_attn
            && self.ms_rows.get() == 0
            && ((self.attn_split_g_decode == 0 && self.attn_split_g_decode_global == 0)
                || !self.enable_cuda_graph
                || self.decode_graph_short.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_gqa_attn_split_impl(
        &self,
        stream: CUstream,
        qrgs_ptr: CUdeviceptr,
        qrgs_stride: i32,
        rel_proj_ptr: CUdeviceptr,
        k_cache_ptr: CUdeviceptr,
        v_cache_ptr: CUdeviceptr,
        kv_scale_ptrs: (CUdeviceptr, CUdeviceptr),
        kv_cap: i32,
        is_global: i32,
        attn_out_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        out_sc64_ptr: CUdeviceptr,
        b_len: usize,
        ms_seq: Option<(u64, u64)>,
        use_q8_16_2t: bool,
        memt_read_active: bool,
    ) -> Result<(), String> {
        let mut pqrgs = qrgs_ptr;
        let mut qstride = qrgs_stride;
        let mut prp = rel_proj_ptr;
        let mut pkc = k_cache_ptr;
        let mut pvc = v_cache_ptr;
        let (mut pks, mut pvs) = kv_scale_ptrs;
        let mut ppos = self.pos_ptr_for_slot(is_global != 0);
        let mut cap = kv_cap;
        let mut ig = is_global;
        // Decode / verify rows may use their own split count (see `attn_split_g_decode` and
        // `attn_split_g_decode_global`); decode and verify always agree, so spec 0 == spec K.
        let g_dec = crate::generated_low_ir::ink2_global_attn_split_g_1208_ir(
            crate::generated_low_ir::ink2_flag_set_1208_ir(is_global as u64),
            self.attn_split_g_decode_global as u64,
            self.attn_split_g_decode as u64,
        ) as usize;
        let decode_rows = self.small_rows(b_len) && g_dec > 0 && g_dec != self.attn_split_g;
        let g_split = if decode_rows {
            g_dec
        } else {
            self.attn_split_g
        };
        let (mut pml, mut po) = if decode_rows {
            (self.d_dec_part_ml.ptr, self.d_dec_part_o.ptr)
        } else {
            (
                self.prefill.d_attn_part_ml.ptr,
                self.prefill.d_attn_part_o.ptr,
            )
        };
        let mut split_args: [*mut c_void; 12] = [
            (&mut pqrgs as *mut _) as *mut c_void,
            (&mut qstride as *mut _) as *mut c_void,
            (&mut prp as *mut _) as *mut c_void,
            (&mut pkc as *mut _) as *mut c_void,
            (&mut pvc as *mut _) as *mut c_void,
            (&mut pks as *mut _) as *mut c_void,
            (&mut pvs as *mut _) as *mut c_void,
            (&mut ppos as *mut _) as *mut c_void,
            (&mut cap as *mut _) as *mut c_void,
            (&mut ig as *mut _) as *mut c_void,
            (&mut pml as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
        ];
        let g_u32 = g_split as u32;
        let is_i8_kv = crate::generated_low_ir::ink2_is_int8_kv_1208_ir(pks);
        let split_fn = if crate::generated_low_ir::ink2_split_i8_prefetch_u2_1347_ir(
            self.hot_env.split_i8_u2,
            is_i8_kv,
            self.fns.gqa_attn_split_i8_u2.is_some(),
        ) {
            self.fns.gqa_attn_split_i8_u2.unwrap()
        } else if is_i8_kv {
            self.fns
                .gqa_attn_split_i8
                .ok_or("LEANSONIC_KV=int8 requires a cubin with ink2_gqa_attn_split_i8")?
        } else if crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64) {
            // Decode / verify rows: pipelined FP16 loop (same arithmetic as the prefill kernel).
            self.fns
                .gqa_attn_split_dec
                .unwrap_or(self.fns.gqa_attn_split.unwrap())
        } else {
            self.fns.gqa_attn_split.unwrap()
        };
        if let Some((seq_kv_bytes, seq_scale_bytes)) = ms_seq {
            // Multi-sequence round (#107): per-row `{pos, seq}` table, caches of sequence 0.
            ppos = if crate::generated_low_ir::ink2_global_basin_active_1208_ir(
                crate::generated_low_ir::ink2_flag_set_1208_ir(is_global as u64),
                self.basin_kv.is_some(),
            ) {
                self.d_ms_global_rows.ptr
            } else {
                self.ms_rows.get()
            };
            let mut skb = seq_kv_bytes as i64;
            let mut ssf = (seq_scale_bytes / 4) as i32;
            let mut ms_args: [*mut c_void; 14] = [
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut prp as *mut _) as *mut c_void,
                (&mut pkc as *mut _) as *mut c_void,
                (&mut pvc as *mut _) as *mut c_void,
                (&mut pks as *mut _) as *mut c_void,
                (&mut pvs as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut cap as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut skb as *mut _) as *mut c_void,
                (&mut ssf as *mut _) as *mut c_void,
            ];
            let f = if crate::generated_low_ir::ink2_split_i8_prefetch_u2_1347_ir(
                self.hot_env.split_i8_u2,
                is_i8_kv,
                self.fns.gqa_attn_split_i8_u2_ms.is_some(),
            ) {
                self.fns.gqa_attn_split_i8_u2_ms
            } else if is_i8_kv {
                self.fns.gqa_attn_split_i8_ms
            } else {
                self.fns.gqa_attn_split_dec_ms
            }
            .ok_or("cubin lacks the multi-sequence split attention kernels")?;
            self.launch(stream, f, ((8 * b_len) as u32, g_u32), 256, &mut ms_args)?;
            let f_comb = self
                .fns
                .gqa_attn_combine_q8_dyn_ms
                .ok_or("cubin lacks ink2_gqa_attn_combine_q8_dyn_ms")?;
            let mut gi = g_split as i32;
            let mut pq8 = out_q8_ptr;
            let mut psc = out_sc64_ptr;
            let mut comb_args: [*mut c_void; 9] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            return self.launch(stream, f_comb, (24, b_len as u32), 128, &mut comb_args);
        }
        if crate::generated_low_ir::ink2_attn_q816_spec_ok_1208_ir(
            self.split_fused_attn,
            b_len as u64,
        ) {
            let eff_pos_for_g = if crate::generated_low_ir::ink2_flag_set_1208_ir(is_global as u64)
            {
                if let Some(ref bkv) = self.basin_kv {
                    bkv.borrow().global_eff_pos[self.cur_seq]
                } else {
                    self.host_pos
                }
            } else {
                self.host_pos
            };
            let fused_g = if crate::generated_low_ir::ink2_is_multi_row_1208_ir(b_len as u64) {
                let max_n = eff_pos_for_g + b_len;
                let max_total = if crate::generated_low_ir::ink2_flag_set_1208_ir(is_global as u64)
                {
                    max_n
                } else {
                    max_n.min(EXTENT)
                };
                g_u32.min(max_total.div_ceil(64).max(1) as u32)
            } else {
                g_u32
            };
            let max_n_verify = eff_pos_for_g + b_len;
            let kv_elem_bytes = crate::generated_low_ir::ink2_kv_bpt_1208_ir(pks != 0) as usize;
            let global_kv_bytes = max_n_verify * N_KV * (2 * HD) * kv_elem_bytes;
            let l2_thresh = crate::generated_low_ir::ink2_l2_thresh_bytes_1208_ir(
                self.ctx.l2_cache_bytes as u64,
                b_len as u64,
            ) as usize;
            let l2_over_threshold = match self.hot_env.single_sweep_min_ctx {
                Some(min_ctx) => max_n_verify > min_ctx,
                None => global_kv_bytes > l2_thresh,
            };
            if crate::generated_low_ir::ink2_is_multi_row_1208_ir(b_len as u64)
                && is_global != 0
                && self.single_sweep_verify_gqa
                && l2_over_threshold
            {
                if crate::generated_low_ir::ink2_use_verify_tc16_1208_ir(b_len as u64, pks == 0)
                    && !self.hot_env.no_verify_tc16
                {
                    let tc16_fn = if use_q8_16_2t {
                        self.fns.gqa_attn_split_fused_q8_16_2t_verify_tc16
                    } else {
                        self.fns.gqa_attn_split_fused_q8_verify_tc16
                    };
                    if let Some(f_tc16) = tc16_fn {
                        let mut blen_i32 = b_len as i32;
                        let mut pdone = self.d_sync_counters.ptr;
                        let mut pq8 = out_q8_ptr;
                        let mut psc = out_sc64_ptr;
                        let mut tc16_args: [*mut c_void; 13] = [
                            (&mut pqrgs as *mut _) as *mut c_void,
                            (&mut qstride as *mut _) as *mut c_void,
                            (&mut prp as *mut _) as *mut c_void,
                            (&mut pkc as *mut _) as *mut c_void,
                            (&mut pvc as *mut _) as *mut c_void,
                            (&mut ppos as *mut _) as *mut c_void,
                            (&mut cap as *mut _) as *mut c_void,
                            (&mut blen_i32 as *mut _) as *mut c_void,
                            (&mut pml as *mut _) as *mut c_void,
                            (&mut po as *mut _) as *mut c_void,
                            (&mut pdone as *mut _) as *mut c_void,
                            (&mut pq8 as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                        ];
                        return self.launch_pdl(stream, f_tc16, (8, fused_g), 192, &mut tc16_args);
                    }
                }
                let verify_fn = if use_q8_16_2t {
                    self.fns.gqa_attn_split_fused_q8_16_2t_verify
                } else if crate::generated_low_ir::ink2_is_int8_kv_1208_ir(pks) {
                    self.fns.gqa_attn_split_fused_q8_verify_i8
                } else {
                    self.fns.gqa_attn_split_fused_q8_verify
                };
                if let Some(f_verify) = verify_fn {
                    let mut blen_i32 = b_len as i32;
                    let mut pdone = self.d_sync_counters.ptr;
                    let mut pq8 = out_q8_ptr;
                    let mut psc = out_sc64_ptr;
                    let mut verify_args: [*mut c_void; 16] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut pks as *mut _) as *mut c_void,
                        (&mut pvs as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut blen_i32 as *mut _) as *mut c_void,
                        (&mut pml as *mut _) as *mut c_void,
                        (&mut po as *mut _) as *mut c_void,
                        (&mut pdone as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    let b_groups = b_len.div_ceil(4) as u32;
                    return self.launch_pdl(
                        stream,
                        f_verify,
                        (8 * b_groups, fused_g),
                        256,
                        &mut verify_args,
                    );
                }
            }
            let fused_fn = if use_q8_16_2t {
                self.fns.gqa_attn_split_fused_q8_16_2t_dec
            } else if crate::generated_low_ir::ink2_is_int8_kv_1208_ir(pks) {
                self.fns.gqa_attn_split_fused_q8_dec_i8
            } else {
                self.fns.gqa_attn_split_fused_q8_dec
            };
            if let Some(f_fused) = fused_fn {
                let mut pdone = self.d_sync_counters.ptr;
                let mut pq8 = out_q8_ptr;
                let mut psc = out_sc64_ptr;
                let mut fused_args: [*mut c_void; 15] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pml as *mut _) as *mut c_void,
                    (&mut po as *mut _) as *mut c_void,
                    (&mut pdone as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                return self.launch_pdl(
                    stream,
                    f_fused,
                    ((8 * b_len) as u32, fused_g),
                    256,
                    &mut fused_args,
                );
            }
        }
        if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
            self.launch_pdl(stream, split_fn, (8, g_u32), 256, &mut split_args)?;
        } else {
            self.launch(
                stream,
                split_fn,
                ((8 * b_len) as u32, g_u32),
                256,
                &mut split_args,
            )?;
        }
        let mut gi = g_split as i32;
        if use_q8_16_2t || memt_read_active {
            let mut pout = attn_out_ptr;
            let mut comb_args: [*mut c_void; 6] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
            ];
            self.launch(
                stream,
                self.fns.gqa_attn_combine.unwrap(),
                (24, b_len as u32),
                128,
                &mut comb_args,
            )?;
            if memt_read_active {
                self.memt
                    .as_ref()
                    .unwrap()
                    .add_readout_to_attn_out(stream, attn_out_ptr, b_len)?;
            }
            if use_q8_16_2t {
                return self.enqueue_quant_q8_16_2t_b(
                    stream,
                    attn_out_ptr,
                    out_q8_ptr,
                    out_sc64_ptr,
                    3072,
                    b_len,
                );
            } else if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
                return self.enqueue_quant_q8_64(stream, attn_out_ptr, 3072);
            } else {
                return self.enqueue_quant_q8_64_b(stream, attn_out_ptr, 3072, b_len);
            }
        }
        if let Some(f_comb_dyn) = self.fns.gqa_attn_combine_q8_dyn {
            let mut pq8 = out_q8_ptr;
            let mut psc = out_sc64_ptr;
            let mut comb_args: [*mut c_void; 9] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
                self.launch_pdl(stream, f_comb_dyn, (24, 1), 128, &mut comb_args)
            } else {
                self.launch(stream, f_comb_dyn, (24, b_len as u32), 128, &mut comb_args)
            }
        } else if let Some(f_comb_q8) = self.fns.gqa_attn_combine_q8 {
            let mut pq8 = out_q8_ptr;
            let mut psc = out_sc64_ptr;
            let mut comb_args: [*mut c_void; 7] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
                self.launch_pdl(stream, f_comb_q8, (24, 1), 128, &mut comb_args)
            } else {
                self.launch(stream, f_comb_q8, (24, b_len as u32), 128, &mut comb_args)
            }
        } else {
            let mut pout = attn_out_ptr;
            let mut comb_args: [*mut c_void; 6] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
            ];
            self.launch(
                stream,
                self.fns.gqa_attn_combine.unwrap(),
                (24, b_len as u32),
                128,
                &mut comb_args,
            )?;
            if crate::generated_low_ir::ink2_is_single_row_1208_ir(b_len as u64) {
                self.enqueue_quant_q8_64(stream, attn_out_ptr, 3072)
            } else {
                self.enqueue_quant_q8_64_b(stream, attn_out_ptr, 3072, b_len)
            }
        }
    }

    pub(crate) fn enqueue_nvfp4_up(
        &self,
        stream: CUstream,
        il: Option<usize>,
        w13: &TierBuf,
        s13: &ExpertScalePlane,
        a13: &DeviceBuf,
        use_staging: bool,
    ) -> Result<bool, String> {
        let ternary = self.ternary_up_scratch.is_some() && matches!(w13, TierBuf::Vram(_));
        let fused = if ternary {
            s13.kernels.ternary_up
        } else {
            s13.kernels.nvfp4_dp4a_up_half_q8
        };
        let mut pw13 = if ternary && fused.is_none() {
            self.raw_nvfp4_up(stream, w13)?
        } else {
            w13.ptr()
        };
        let mut ps13 = s13.buffer.ptr;
        let mut pa13 = a13.ptr;
        let mut pxq = self.d_act_q8_16.ptr;
        let mut pxs = self.d_act_sc_16.ptr;
        let mut pids = self.d_sel_ids.ptr;
        if let (TierBuf::Vram(_), Some(f_q8)) = (w13, fused) {
            let mut poq = self.d_moe_q8_16.ptr;
            let mut pos = self.d_moe_sc_16.ptr;
            let mut q8_args: [*mut c_void; 8] = [
                (&mut pw13 as *mut _) as *mut c_void,
                (&mut ps13 as *mut _) as *mut c_void,
                (&mut pa13 as *mut _) as *mut c_void,
                (&mut pxq as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut poq as *mut _) as *mut c_void,
                (&mut pos as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_q8, (72, 8), 512, &mut q8_args)?;
            return Ok(true);
        }
        if let (TierBuf::HostPinned(_), Some(layer_idx), Some(ref pool_cell)) =
            (w13, il, &self.hot_expert_pool)
        {
            let pool = pool_cell.borrow();
            if let (Some(si), Some(f_stage), Some(f_lut)) = (
                pool.layer_to_spilled[layer_idx],
                self.fns.stage_cold_nvfp4_w13_b,
                s13.kernels.nvfp4_dp4a_up_lut_q8,
            ) {
                let mut phost = w13.ptr();
                let mut plut = pool.slot_lut_ptr(si);
                let mut pcold = pool.cold_stage_ptr(
                    &self.prefill.layer_workspace.pair_output,
                    self.prefill.capacity,
                )?;
                let mut phits = pool.hit_counts_ptr(si);
                let mut stage_args: [*mut c_void; 5] = [
                    (&mut phost as *mut _) as *mut c_void,
                    (&mut pids as *mut _) as *mut c_void,
                    (&mut plut as *mut _) as *mut c_void,
                    (&mut pcold as *mut _) as *mut c_void,
                    (&mut phits as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_stage, (64, TOP_K as u32), 256, &mut stage_args)?;
                let mut ppool = pool.d_pool.ptr;
                let mut poq = self.d_moe_q8_16.ptr;
                let mut pos = self.d_moe_sc_16.ptr;
                let mut lut_args: [*mut c_void; 10] = [
                    (&mut ppool as *mut _) as *mut c_void,
                    (&mut pcold as *mut _) as *mut c_void,
                    (&mut plut as *mut _) as *mut c_void,
                    (&mut ps13 as *mut _) as *mut c_void,
                    (&mut pa13 as *mut _) as *mut c_void,
                    (&mut pxq as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pids as *mut _) as *mut c_void,
                    (&mut poq as *mut _) as *mut c_void,
                    (&mut pos as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_lut, (72, TOP_K as u32), 512, &mut lut_args)?;
                return Ok(true);
            }
        }
        let mut pact = self.d_moe_act.ptr;
        let mut up_args: [*mut c_void; 7] = [
            (&mut pw13 as *mut _) as *mut c_void,
            (&mut ps13 as *mut _) as *mut c_void,
            (&mut pa13 as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut pids as *mut _) as *mut c_void,
            (&mut pact as *mut _) as *mut c_void,
        ];
        const TILE: usize = crate::generated_spec::INK2_PREFILL_FF_TILE_SSOT;
        const { assert!(FF.is_multiple_of(TILE)) };
        let scratch = &self.prefill.layer_workspace.pair_output;
        let staged_up = s13
            .kernels
            .nvfp4_staged_up
            .filter(|_| use_staging && scratch.byte_len >= TOP_K * TILE * D);
        if let (TierBuf::HostPinned(_), Some((gather, up))) = (w13, staged_up) {
            // The singleton visit uses dedicated activation buffers. Its prefill
            // workspace is free, and both kernels run on the same compute stream.
            let mut staged = scratch.ptr;
            for channel in (0..crate::generated_spec::INK2_FF_SSOT)
                .step_by(crate::generated_spec::INK2_PREFILL_FF_TILE_SSOT)
            {
                let mut start = channel as i32;
                let mut copy_args = [
                    (&mut pw13 as *mut _) as *mut c_void,
                    (&mut pids as *mut _) as *mut c_void,
                    (&mut staged as *mut _) as *mut c_void,
                    (&mut start as *mut _) as *mut c_void,
                ];
                self.launch(stream, gather, (32, TOP_K as u32), 256, &mut copy_args)?;
                let mut tile_args = [
                    (&mut staged as *mut _) as *mut c_void,
                    up_args[1],
                    up_args[2],
                    up_args[3],
                    up_args[4],
                    up_args[5],
                    up_args[6],
                    (&mut start as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    up,
                    ((TILE / 4) as u32, TOP_K as u32),
                    128,
                    &mut tile_args,
                )?;
            }
        } else if let (TierBuf::Vram(_), Some(f_half)) = (w13, s13.kernels.nvfp4_dp4a_up_half) {
            // Reading mapped host weights with half warps regresses PCIe decode.
            self.launch_pdl(stream, f_half, (288, 8), 128, &mut up_args)?;
        } else {
            self.launch(
                stream,
                s13.kernels
                    .nvfp4_dp4a_up_situ
                    .ok_or("row-major NVFP4 gate reader unavailable for these weights")?,
                (288, 8),
                256,
                &mut up_args,
            )?;
        }
        Ok(false)
    }
}
