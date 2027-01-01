//! Qwen3.8 QSA Group-64 INT8 KV Cache, Fixed-Grid CUDA-Graph-Safe Radix Top-512,
//! 96-CTA Split-KV Decode & Tensor Core `12:1` GQA Sparse FlashAttention (`Issue #303` / `#295 Track B`).
//! Algorithmic inspiration: Basalt (`jesdga95/basalt`, MIT) and Strata (`Niko1221/Strata`, MIT).

use super::*;

pub(crate) fn kv_int8_requested() -> bool {
    match std::env::var("LEANSONIC_Q38_KV") {
        Ok(v) => !matches!(
            v.to_ascii_lowercase().as_str(),
            "fp16" | "bf16" | "f16" | "0"
        ),
        Err(_) => true,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct QsaFastKernels {
    pub(crate) prep_i8: CUfunction,
    pub(crate) score_graph: CUfunction,
    pub(crate) score_graph_u4: Option<CUfunction>,
    pub(crate) select_compact: CUfunction,
    pub(crate) attn_split_i8: CUfunction,
    pub(crate) attn_reduce: CUfunction,
    pub(crate) prep_batch_i8: CUfunction,
    pub(crate) score_tc: CUfunction,
    pub(crate) select_compact_batch: CUfunction,
    pub(crate) attn_sparse_tc_i8: CUfunction,
    pub(crate) attn_sparse4_tc_i8: CUfunction,
}

impl QsaFastKernels {
    pub(crate) fn load(ctx: &CudaContextHandle, module: CUmodule) -> Result<Option<Self>, String> {
        let get = |name| optional_module_function(ctx, module, name);
        Ok(
            match (
                get("q38_qsa_prep_and_cache_i8")?,
                get("q38_qsa_score_blocks_graph")?,
                get("q38_qsa_select_top512_compact")?,
                get("q38_qsa_attn_split_i8")?,
                get("q38_qsa_attn_reduce")?,
                get("q38_qsa_prep_batch_i8")?,
                get("q38_qsa_score_blocks_tc")?,
                get("q38_qsa_select_top512_compact_batch")?,
                get("q38_qsa_attn_sparse_tc_i8")?,
                get("q38_qsa_attn_sparse4_tc_i8")?,
            ) {
                (
                    Some(prep_i8),
                    Some(score_graph),
                    Some(select_compact),
                    Some(attn_split_i8),
                    Some(attn_reduce),
                    Some(prep_batch_i8),
                    Some(score_tc),
                    Some(select_compact_batch),
                    Some(attn_sparse_tc_i8),
                    Some(attn_sparse4_tc_i8),
                ) => {
                    unsafe {
                        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8 (`88 KiB` for `QsaSparse4Smem`)
                        check_cu(
                            (ctx.api.cuFuncSetAttribute)(attn_sparse4_tc_i8, 8, 90_112),
                            "cuFuncSetAttribute(q38_qsa_attn_sparse4_tc_i8, 90112)",
                        )?;
                    }
                    Some(Self {
                        prep_i8,
                        score_graph,
                        score_graph_u4: get("q38_qsa_score_blocks_graph_u4")?,
                        select_compact,
                        attn_split_i8,
                        attn_reduce,
                        prep_batch_i8,
                        score_tc,
                        select_compact_batch,
                        attn_sparse_tc_i8,
                        attn_sparse4_tc_i8,
                    })
                }
                _ => None,
            },
        )
    }
}

pub(crate) const QSA_ATTN_SPLITS: usize = crate::generated_spec::Q38_QSA_ATTN_SPLITS_1633_SSOT;

pub(crate) struct QsaDecodeScratch {
    pub(crate) sel_blocks: DeviceBuf, // [Q38_MAX_VERIFY_BATCH, 512] i32
    pub(crate) part_m: DeviceBuf,     // [Q38_MAX_VERIFY_BATCH, 24 * 66] f32
    pub(crate) part_l: DeviceBuf,     // [Q38_MAX_VERIFY_BATCH, 24 * 66] f32
    pub(crate) part_o: DeviceBuf,     // [Q38_MAX_VERIFY_BATCH, 24 * 66 * 256] f32
}

impl QsaDecodeScratch {
    pub(crate) fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        Ok(Self {
            sel_blocks: DeviceBuf::alloc_zeroed(ctx, Q38_MAX_VERIFY_BATCH * 512 * 4)?,
            part_m: DeviceBuf::alloc_zeroed(ctx, Q38_MAX_VERIFY_BATCH * 24 * QSA_ATTN_SPLITS * 4)?,
            part_l: DeviceBuf::alloc_zeroed(ctx, Q38_MAX_VERIFY_BATCH * 24 * QSA_ATTN_SPLITS * 4)?,
            part_o: DeviceBuf::alloc_zeroed(
                ctx,
                Q38_MAX_VERIFY_BATCH * 24 * QSA_ATTN_SPLITS * 256 * 4,
            )?,
        })
    }
}

impl Qwen38GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_decode_fast(
        &self,
        stream: CUstream,
        qk: &QsaFastKernels,
        q_norm_w: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        idx_q_norm_w: &DeviceBuf,
        idx_k_norm_w: &DeviceBuf,
        k_cache: &DeviceBuf,
        v_cache: &DeviceBuf,
        k_scales: Option<&DeviceBuf>,
        v_scales: Option<&DeviceBuf>,
        idx_raw_k_cache: &DeviceBuf,
        idx_block_k_cache: &DeviceBuf,
    ) -> Result<(), String> {
        let scratch = &self.qsa_scratch;
        let (mut qp, mut qnw, mut knw, mut iqnw, mut iknw, mut invf, mut pos_p) = (
            self.d_qsa_proj.ptr,
            q_norm_w.ptr,
            k_norm_w.ptr,
            idx_q_norm_w.ptr,
            idx_k_norm_w.ptr,
            self.inv_freq32.ptr,
            self.qsa_pos_ptr(),
        );
        let (mut qrot, mut qgate, mut kc, mut vc, mut iq, mut irk, mut ibk) = (
            self.d_q_rot.ptr,
            self.d_q_gate.ptr,
            k_cache.ptr,
            v_cache.ptr,
            self.d_idx_q.ptr,
            idx_raw_k_cache.ptr,
            idx_block_k_cache.ptr,
        );
        let mut ks_p = k_scales.map_or(0u64, |b| b.ptr);
        let mut vs_p = v_scales.map_or(0u64, |b| b.ptr);
        let mut is_i8: i32 = i32::from(k_scales.is_some());

        if is_i8 == 1 {
            let mut p_prep = kargs![
                qp, qnw, knw, iqnw, iknw, invf, pos_p, qrot, qgate, kc, ks_p, vc, vs_p, iq, irk,
                ibk
            ];
            self.launch_kern(
                stream,
                qk.prep_i8,
                (31, 1),
                256,
                &mut p_prep,
                "q38_qsa_prep_and_cache_i8",
            )?;
        } else {
            let mut p_prep =
                kargs![qp, qnw, knw, iqnw, iknw, invf, pos_p, qrot, qgate, kc, vc, iq, irk, ibk];
            self.launch_kern(
                stream,
                self.fns.qsa_prep_and_cache,
                (31, 1),
                256,
                &mut p_prep,
                "q38_qsa_prep_and_cache",
            )?;
        }

        // Fixed-grid CUDA-Graph-safe scorer + single-read radix Top-512 compact selector
        let (mut sc_buf, mut sel_buf) = (self.d_qsa_scores.ptr, scratch.sel_blocks.ptr);
        let mut zero_stride: i32 = 0;
        let mut p_sc = kargs![iq, ibk, pos_p, zero_stride, sc_buf];
        let use_u4 = crate::generated_low_ir::q38_qsa_prefetch_u4_1347_ir(
            self.hot_env.qsa_prefetch_u4,
            qk.score_graph_u4.is_some(),
        );
        let (sc_fn, sc_name) = if use_u4 {
            (qk.score_graph_u4.unwrap(), "q38_qsa_score_blocks_graph_u4")
        } else {
            (qk.score_graph, "q38_qsa_score_blocks_graph")
        };
        self.launch_kern(stream, sc_fn, (110, 1), 256, &mut p_sc, sc_name)?;

        let mut p_sel = kargs![sc_buf, pos_p, sel_buf];
        self.launch_kern(
            stream,
            qk.select_compact,
            (1, 1),
            256,
            &mut p_sel,
            "q38_qsa_select_top512_compact",
        )?;

        let (mut pm, mut pl, mut po, mut aout) = (
            scratch.part_m.ptr,
            scratch.part_l.ptr,
            scratch.part_o.ptr,
            self.d_attn_out.ptr,
        );
        let mut p_split = kargs![qrot, kc, ks_p, vc, vs_p, sel_buf, pos_p, is_i8, pm, pl, po];
        self.launch_kern(
            stream,
            qk.attn_split_i8,
            (2, QSA_ATTN_SPLITS as u32),
            128,
            &mut p_split,
            "q38_qsa_attn_split_i8",
        )?;

        let mut p_red = kargs![pm, pl, po, qgate, aout];
        self.launch_kern(
            stream,
            qk.attn_reduce,
            (24, 1),
            256,
            &mut p_red,
            "q38_qsa_attn_reduce",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_batch_fast(
        &self,
        stream: CUstream,
        qk: &QsaFastKernels,
        bb: &Qwen38BatchBuffers,
        layer_idx: usize,
        b_count: usize,
        pos_dev_ptr: CUdeviceptr,
        host_pos_base: usize,
        cur_pos_orig: usize,
        is_prefill_chunk: bool,
        q_norm_w: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        idx_q_norm_w: &DeviceBuf,
        idx_k_norm_w: &DeviceBuf,
        k_cache: &DeviceBuf,
        v_cache: &DeviceBuf,
        k_scales: Option<&DeviceBuf>,
        v_scales: Option<&DeviceBuf>,
        idx_raw_k_cache: &DeviceBuf,
        idx_block_k_cache: &DeviceBuf,
    ) -> Result<(), String> {
        let b_u32 = b_count as u32;
        let (mut qp, mut qnw, mut knw, mut iqnw, mut invf, mut pos_p) = (
            bb.gdn_in_ptr(),
            q_norm_w.ptr,
            k_norm_w.ptr,
            idx_q_norm_w.ptr,
            self.inv_freq32.ptr,
            pos_dev_ptr,
        );
        let (mut qrot, mut qgate, mut iq, mut sc_b, mut sel_b) = bb.qsa_ptrs(b_count);
        let (mut kc, mut vc, mut irk) = (k_cache.ptr, v_cache.ptr, idx_raw_k_cache.ptr);
        let mut ks_p = k_scales.map_or(0u64, |b| b.ptr);
        let mut vs_p = v_scales.map_or(0u64, |b| b.ptr);
        let mut is_i8: i32 = i32::from(k_scales.is_some());

        if is_i8 == 1 {
            let mut p_prep =
                kargs![qp, qnw, knw, iqnw, invf, pos_p, qrot, qgate, kc, ks_p, vc, vs_p, iq, irk];
            self.launch_kern(
                stream,
                qk.prep_batch_i8,
                (31, b_u32),
                256,
                &mut p_prep,
                "q38_qsa_prep_batch_i8",
            )?;
        } else {
            let mut p_prep = kargs![qp, qnw, knw, iqnw, invf, pos_p, qrot, qgate, kc, vc, iq, irk];
            self.launch_kern(
                stream,
                self.fns.qsa_prep_batch,
                (31, b_u32),
                256,
                &mut p_prep,
                "q38_qsa_prep_batch",
            )?;
        }

        if is_prefill_chunk && self.basin_kv.is_some() {
            self.basin_kv_q38_after_prep(
                stream,
                layer_idx,
                k_cache,
                v_cache,
                qrot,
                b_count,
                cur_pos_orig,
                host_pos_base,
            )?;
        }

        let (mut iknw, mut ibk) = (idx_k_norm_w.ptr, idx_block_k_cache.ptr);
        let mut p_blk = kargs![irk, iknw, invf, pos_p, ibk];
        self.launch_kern(
            stream,
            self.fns.qsa_build_blocks_batch,
            (b_u32, 1),
            128,
            &mut p_blk,
            "q38_qsa_build_blocks_batch",
        )?;

        let mut mstride = bb.mask_stride as i32;
        let mut brows = b_count as i32;
        let mut aout = bb.qsa_out_ptr();

        if !bb.alias_wide && b_count <= Q38_MAX_VERIFY_BATCH {
            // `0-ULP` Solo-identical CUDA-Graph-safe path for `T = 1..8` speculative verify!
            let mut p_sc = kargs![iq, ibk, pos_p, mstride, sc_b];
            let use_u4 = crate::generated_low_ir::q38_qsa_prefetch_u4_1347_ir(
                self.hot_env.qsa_prefetch_u4,
                qk.score_graph_u4.is_some(),
            );
            let (sc_fn, sc_name) = if use_u4 {
                (qk.score_graph_u4.unwrap(), "q38_qsa_score_blocks_graph_u4")
            } else {
                (qk.score_graph, "q38_qsa_score_blocks_graph")
            };
            self.launch_kern(stream, sc_fn, (110, b_u32), 256, &mut p_sc, sc_name)?;

            let mut p_sel = kargs![sc_b, pos_p, mstride, sel_b];
            self.launch_kern(
                stream,
                qk.select_compact_batch,
                (1, b_u32),
                256,
                &mut p_sel,
                "q38_qsa_select_top512_compact_batch",
            )?;

            let scratch = &self.qsa_scratch;
            let (mut pm, mut pl, mut po) =
                (scratch.part_m.ptr, scratch.part_l.ptr, scratch.part_o.ptr);
            let mut p_split = kargs![qrot, kc, ks_p, vc, vs_p, sel_b, pos_p, is_i8, pm, pl, po];
            self.launch_kern(
                stream,
                qk.attn_split_i8,
                (2, (QSA_ATTN_SPLITS * b_count) as u32),
                128,
                &mut p_split,
                "q38_qsa_attn_split_i8",
            )?;

            let mut p_red = kargs![pm, pl, po, qgate, aout];
            return self.launch_kern(
                stream,
                qk.attn_reduce,
                (24, b_u32),
                256,
                &mut p_red,
                "q38_qsa_attn_reduce",
            );
        }

        let max_seq_in_chunk = host_pos_base + b_count;
        let max_blocks = (max_seq_in_chunk / 4) as u32;
        if max_blocks > 512 {
            let grid_x = max_blocks.div_ceil(32);
            let grid_y = b_u32.div_ceil(4);
            let mut p_sc = kargs![iq, ibk, pos_p, brows, mstride, sc_b];
            self.launch_kern(
                stream,
                qk.score_tc,
                (grid_x, grid_y),
                128,
                &mut p_sc,
                "q38_qsa_score_blocks_tc",
            )?;

            let mut p_sel = kargs![sc_b, pos_p, mstride, sel_b];
            self.launch_kern(
                stream,
                qk.select_compact_batch,
                (1, b_u32),
                256,
                &mut p_sel,
                "q38_qsa_select_top512_compact_batch",
            )?;
        }

        if max_blocks <= 512 && b_count >= 4 {
            let mut p_attn4 =
                kargs![qrot, qgate, kc, ks_p, vc, vs_p, sel_b, pos_p, brows, is_i8, aout];
            return self.launch_kern_smem(
                stream,
                qk.attn_sparse4_tc_i8,
                (2, b_u32.div_ceil(4)),
                256,
                88_064,
                &mut p_attn4,
                "q38_qsa_attn_sparse4_tc_i8",
            );
        }

        if max_blocks <= 512 {
            let mut p_sel = kargs![sc_b, pos_p, mstride, sel_b];
            self.launch_kern(
                stream,
                qk.select_compact_batch,
                (1, b_u32),
                256,
                &mut p_sel,
                "q38_qsa_select_top512_compact_batch",
            )?;
        }

        let mut p_attn = kargs![qrot, qgate, kc, ks_p, vc, vs_p, sel_b, pos_p, is_i8, aout];
        self.launch_kern(
            stream,
            qk.attn_sparse_tc_i8,
            (2, b_u32),
            128,
            &mut p_attn,
            "q38_qsa_attn_sparse_tc_i8",
        )
    }
}
