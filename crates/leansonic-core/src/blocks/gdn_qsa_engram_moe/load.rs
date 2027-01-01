//! Shared GDN + QSA + Tiered Engram + Routed MoE GPU model loader (`#1668`).

use super::*;

impl Qwen38GpuEngine {
    /// Loads `Qwen3.8-Flash-Next` for speculative decode. Since #306 the target keeps the same
    /// placement as `--spec 0` and the MTP drafter's MoE goes to pinned host memory; with
    /// `LEANSONIC_Q38_MTP_MOE=vram` and `reserve_for_mtp == true` it reserves `2,048 MiB` of VRAM
    /// so the drafter's Z24 MoE slab lives in VRAM instead.
    pub fn load_from_dir_for_spec_with_cuda(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        reserve_for_mtp: bool,
        q38_inlined_cuda_src: &str,
        engram_cuda_src: &str,
    ) -> Result<Self, String> {
        Self::load_from_dir_for_spec_and_dmtp_with_cuda(
            dir,
            max_ctx,
            enable_cuda_graph,
            reserve_for_mtp,
            false,
            q38_inlined_cuda_src,
            engram_cuda_src,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_dir_for_spec_and_dmtp_with_cuda(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        reserve_for_mtp: bool,
        reserve_for_dmtp: bool,
        q38_inlined_cuda_src: &str,
        engram_cuda_src: &str,
    ) -> Result<Self, String> {
        // Structural & cliff validation of the declarative Qwen3.8 ModelBlueprint (`#1555`, `#1570`).
        // Actual free-VRAM residency/offload admission is enforced below against live CUDA `mem_info`
        // via `VramAdmission` / `VramBudgetLedger` (`usize::MAX` here isolates structural checks).
        let bp_desc = crate::blueprint_engine::qwen38_blueprint_descriptor(1, max_ctx.max(1))?;
        let _bp_validated =
            crate::blueprint_engine::BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        let dir = dir.as_ref();
        let t0 = Instant::now();
        let ctx = CudaContextHandle::init(0)?;
        ctx.bind_current()?;
        let mut fns = load_kernel_fns_from_src(&ctx, q38_inlined_cuda_src)?;
        let pdl = ctx.api.cuLaunchKernelEx.is_some()
            && std::env::var("LEANSONIC_NO_PDL")
                .map(|v| v != "1")
                .unwrap_or(true);
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("open sharded safetensors in {}: {e}", dir.display()))?;

        let cfg_text = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
        let use_gdn_sigmoid_gate = if cfg_text.contains("\"output_gate_type\": \"silu\"") {
            0
        } else {
            1
        };

        let probe_norm = st
            .require(
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "BF16",
                &[Q38_HC_D],
            )
            .to_u16_vec();
        let mean_probe: f32 =
            probe_norm.iter().map(|&u| bf16_to_f32(u)).sum::<f32>() / (Q38_HC_D as f32);
        let zero_centered = mean_probe < 0.5;

        // Place `496.6 MiB` `embed_tokens` in GPU-mapped `PinnedHostBuf` (only `1,600 B` read/token!),
        // saving `0.49 GiB` of GDDR7 VRAM so all `48/48` `switch_mlp` slabs fit on `RTX PRO 5000 72GB`!
        let embed = MappedEmbedding::from_sharded(
            &ctx,
            &st,
            "language_model.model.embed_tokens",
            Q38_VOCAB,
            Q38_D,
        )?;
        if embed.bi.is_none() {
            let kernel = module_function(&ctx, fns._module, "q38_embed_q8_hc4")?;
            fns.embed_init_hc4 = kernel;
            fns.embed_init_hc4_batch = kernel;
        }
        let final_hc = load_hyper_conn(
            &ctx,
            &st,
            fns._module,
            "language_model.model.hyper_connection_mixer",
            zero_centered,
            false,
        )?;
        let lm_head = DenseProjection::load(
            &ctx,
            &st,
            fns._module,
            &[("language_model.lm_head", Q38_VOCAB)],
            Q38_D,
        )?;

        let inv_f: Vec<f32> = (0..32)
            .map(|i| 10_000_000.0_f64.powf(-(2.0 * (i as f64)) / 64.0) as f32)
            .collect();
        let inv_freq32 = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&inv_f))?;

        let ple_stage_ring = PinnedHostBuf::alloc_zeroed(&ctx, PLE_RING_SLOTS * Q38_D * 4)?;
        let tok_stage_ring = PinnedHostBuf::alloc_zeroed(&ctx, PLE_RING_SLOTS * 16)?;
        let d_ple_emb = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        let d_ple_kv = DeviceBuf::alloc_zeroed(&ctx, (Q38_HC_D + Q38_D) * 4)?;
        let mut ple_ready_event: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuEventCreate)(&mut ple_ready_event, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(ple_ready)",
            )?;
        }

        let basin_cfg = crate::basin_kv::BasinKvConfig::from_env_q38();
        let use_basin_kv = basin_cfg.enabled && max_ctx > basin_cfg.working_set;
        // Start QSA KV cache at `max_ctx.min(4096)` (`129 MiB` total across 12 QSA layers) and grow
        // elastically via `ensure_kv_capacity` if a prompt/generation exceeds `4,096` tokens.
        // Under `--sparse-kv` (BasinKV), `kv_cap` stays permanently bounded at `O(1)` (`4,096` tokens).
        let kv_cap = if use_basin_kv {
            (basin_cfg.working_set + 2048).max(4096)
        } else {
            max_ctx.clamp(256, 4096)
        };
        let init_blocks = (kv_cap / 4) + 16;
        let d_token_in = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_token_out = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_pos = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_global_pos = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_hc = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 4)?;
        let d_hc_normed = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 4)?;
        let d_hc_low = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_LOW * 4)?;
        let d_hc_inj4 = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_mixed = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        let d_branch_out = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        let d_gdn_in = DeviceBuf::alloc_zeroed(&ctx, 16_480 * 4)?;
        let d_qkv_conv = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 4)?;
        let d_gdn_out = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_qsa_proj = DeviceBuf::alloc_zeroed(&ctx, 13_952 * 4)?;
        let d_q_rot = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_q_gate = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_idx_q = DeviceBuf::alloc_zeroed(&ctx, 512 * 4)?;
        let d_qsa_scores = DeviceBuf::alloc_zeroed(&ctx, init_blocks * 4)?;
        let d_qsa_mask = DeviceBuf::alloc_zeroed(&ctx, init_blocks * 4)?;
        let qsa_scratch = qsa::QsaDecodeScratch::alloc(&ctx)?;
        let qsa_kv_int8 = !use_basin_kv && fns.qsa_fast.is_some() && qsa::kv_int8_requested();
        let d_attn_out = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_router_logits = DeviceBuf::alloc_zeroed(&ctx, Q38_EXP * 4)?;
        let d_sel_ids10 = DeviceBuf::alloc_zeroed(&ctx, Q38_TOP_K * 4)?;
        let d_sel_wts11 = DeviceBuf::alloc_zeroed(&ctx, (Q38_TOP_K + 1) * 4)?;
        let d_moe_act11 = DeviceBuf::alloc_zeroed(&ctx, (Q38_TOP_K + 1) * Q38_MOE_FF * 4)?;
        let d_logits = DeviceBuf::alloc_zeroed(&ctx, Q38_VOCAB * 4)?;

        struct PartialLayer {
            ple: Option<PleGpu>,
            attn_hc: HyperConnGpu,
            attn: AttentionBranchGpu,
            mlp_hc: HyperConnGpu,
            router_bf16: DeviceBuf,
            sh_gu_gate: DenseProjection,
            sh_down: DenseProjection,
        }
        let mut partials = Vec::with_capacity(Q38_LAYERS);
        let warm_engram = available_host_ram_bytes() > 40 * 1024 * 1024 * 1024;

        for l in 0..Q38_LAYERS {
            let lp = format!("language_model.model.layers.{l}");
            let ple = if l == 1 {
                let pp = format!("{lp}.ple");
                let kv_proj = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[
                        (&format!("{pp}.key_proj"), Q38_HC_D),
                        (&format!("{pp}.value_proj"), Q38_D),
                    ],
                    Q38_D,
                )?;
                let norm_key = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.norm_key.weight"),
                    &[Q38_HC_D],
                    zero_centered,
                )?;
                let norm_query = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.norm_query.weight"),
                    &[Q38_HC_D],
                    zero_centered,
                )?;
                let norm_conv = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.norm_conv.weight"),
                    &[Q38_HC_D],
                    zero_centered,
                )?;
                let conv_w4 = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.conv1d.weight"),
                    &[Q38_HC_D, 4, 1],
                    false,
                )?;
                let hist9 = DeviceBuf::alloc_zeroed(&ctx, 9 * Q38_HC_D * 4)?;
                let mult_v = st
                    .require(
                        &format!("{pp}.ple_embedding.layer_multipliers"),
                        "I64",
                        &[3],
                    )
                    .to_i64_vec();
                let sizes_v = st
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let offs_v = st
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_offsets"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let mut multipliers = [0i64; 3];
                let mut head_sizes = [0i64; 16];
                let mut head_offsets = [0i64; 16];
                multipliers.copy_from_slice(&mult_v);
                head_sizes.copy_from_slice(&sizes_v);
                head_offsets.copy_from_slice(&offs_v);

                let mut shards = Vec::with_capacity(Q38_PLE_SHARDS);
                for s in 0..Q38_PLE_SHARDS {
                    let sp = format!("{pp}.ple_embedding.ngram_embedding.shard_{s}");
                    let tiled = format!("{sp}.q38tile4");
                    if st.get(&tiled).is_some() {
                        for suffix in [
                            "weight",
                            "scales",
                            "biases",
                            "scales.q38dict1",
                            "biases.q38dict1",
                        ] {
                            if st.get(&format!("{sp}.{suffix}")).is_some() {
                                return Err(format!("ambiguous Engram layout: {sp}"));
                            }
                        }
                        let shard = engram_tile::TiledShard::open(
                            &st,
                            &tiled,
                            Q38_PLE_SHARD_ROWS as usize,
                        )?;
                        if warm_engram {
                            advise_willneed_slice(shard.bytes(&st));
                        }
                        shards.push(PleShard::Tiled(shard));
                        continue;
                    }
                    let key = format!("{sp}.weight");
                    let w_tv = st.require(&key, "U32", &[2_500_012, 20]);
                    if warm_engram {
                        advise_willneed_slice(w_tv.data);
                    }
                    shards.push(PleShard::Planes {
                        weights: EngramBytes::Mapped(
                            st.tensor_range(&key)
                                .ok_or_else(|| format!("missing Engram weights {key}"))?,
                        ),
                        scales: PleParameter::open(&st, &format!("{sp}.scales"), warm_engram)?,
                        biases: PleParameter::open(&st, &format!("{sp}.biases"), warm_engram)?,
                    });
                }
                Some(PleGpu {
                    kv_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv_w4,
                    hist9,
                    multipliers,
                    head_sizes,
                    head_offsets,
                    shards,
                })
            } else {
                None
            };

            let attn_hc = load_hyper_conn(
                &ctx,
                &st,
                fns._module,
                &format!("{lp}.attn_hyper_connection"),
                zero_centered,
                true,
            )?;
            let mlp_hc = load_hyper_conn(
                &ctx,
                &st,
                fns._module,
                &format!("{lp}.mlp_hyper_connection"),
                zero_centered,
                true,
            )?;

            let attn = if (l + 1) % 4 != 0 {
                let ap = format!("{lp}.linear_attn");
                let in_all = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[
                        (&format!("{ap}.in_proj_qkv"), 10_240),
                        (&format!("{ap}.in_proj_z"), 6_144),
                        (&format!("{ap}.in_proj_b"), 48),
                        (&format!("{ap}.in_proj_a"), 48),
                    ],
                    Q38_D,
                )?;
                let out_proj = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[(&format!("{ap}.out_proj"), Q38_D)],
                    6_144,
                )?;
                let conv_w4 = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{ap}.conv1d.weight"),
                    &[Q38_HC_D, 4, 1],
                    false,
                )?;
                let a_log = load_bf16_as_f32_buf(&ctx, &st, &format!("{ap}.A_log"), &[48], false)?;
                let dt_bias =
                    load_bf16_as_f32_buf(&ctx, &st, &format!("{ap}.dt_bias"), &[48], false)?;
                let norm_w =
                    load_bf16_as_f32_buf(&ctx, &st, &format!("{ap}.norm.weight"), &[128], false)?;
                let conv_hist3 = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 3 * 4)?;
                let state_f32 = DeviceBuf::alloc_zeroed(&ctx, 48 * 128 * 128 * 4)?;
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_hist3,
                    state_f32,
                }
            } else {
                let sp = format!("{lp}.self_attn");
                let qkv_idx = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[
                        (&format!("{sp}.q_proj"), 12_288),
                        (&format!("{sp}.k_proj"), 512),
                        (&format!("{sp}.v_proj"), 512),
                        (&format!("{sp}.indexer.index_qk_proj"), 640),
                    ],
                    Q38_D,
                )?;
                let o_proj = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[(&format!("{sp}.o_proj"), Q38_D)],
                    6_144,
                )?;
                let q_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.q_norm.weight"),
                    &[256],
                    zero_centered,
                )?;
                let k_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.k_norm.weight"),
                    &[256],
                    zero_centered,
                )?;
                let idx_q_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.indexer.q_layernorm.weight"),
                    &[128],
                    zero_centered,
                )?;
                let idx_k_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.indexer.k_layernorm.weight"),
                    &[128],
                    zero_centered,
                )?;
                let kv_elem_bytes = if qsa_kv_int8 { 1usize } else { 2usize };
                let k_cache_fp16 = DeviceBuf::alloc_zeroed(&ctx, kv_cap * 512 * kv_elem_bytes)?;
                let v_cache_fp16 = DeviceBuf::alloc_zeroed(&ctx, kv_cap * 512 * kv_elem_bytes)?;
                let k_scales_f16 = if qsa_kv_int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, kv_cap * 64)?)
                } else {
                    None
                };
                let v_scales_f16 = if qsa_kv_int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, kv_cap * 64)?)
                } else {
                    None
                };
                let idx_raw_k_cache = DeviceBuf::alloc_zeroed(&ctx, kv_cap * 128 * 4)?;
                let idx_block_k_cache = DeviceBuf::alloc_zeroed(&ctx, init_blocks * 128 * 4)?;
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                }
            };

            let router_tv = st.require(&format!("{lp}.mlp.gate.weight"), "BF16", &[Q38_EXP, Q38_D]);
            let router_bf16 = DeviceBuf::from_host_bytes(&ctx, router_tv.data)?;
            let sh_gu_gate = DenseProjection::load(
                &ctx,
                &st,
                fns._module,
                &[
                    (&format!("{lp}.mlp.shared_expert.gate_proj"), Q38_MOE_FF),
                    (&format!("{lp}.mlp.shared_expert.up_proj"), Q38_MOE_FF),
                    (&format!("{lp}.mlp.shared_expert_gate"), 1),
                ],
                Q38_D,
            )?;
            let sh_down = DenseProjection::load(
                &ctx,
                &st,
                fns._module,
                &[(&format!("{lp}.mlp.shared_expert.down_proj"), Q38_D)],
                Q38_MOE_FF,
            )?;

            if matches!(sh_gu_gate, DenseProjection::Q8 { .. })
                || matches!(sh_down, DenseProjection::Q8 { .. })
            {
                module_function(&ctx, fns._module, "q38_shared_q8_projection")?;
            }
            partials.push(PartialLayer {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_bf16,
                sh_gu_gate,
                sh_down,
            });
        }

        // Pass 2: Place `48` `switch_mlp` slabs (`1,425 MiB`/layer lossless Z24):
        //   - `72 GB` (`--spec 0`): `48/48` contiguous `Vram` (`0` PCIe spill).
        //   - `72 GB` (`--spec K`, `LEANSONIC_Q38_MTP_MOE=vram`): calibrated `Mixed` layers leave `2 GiB` VRAM for the MTP MoE.
        //   - `32 GB` / `16 GB`: `48/48` calibrated `Mixed` (`~9,728` hot experts on `PRO 4500 32GB`, `3.15x` Solo Decode!).
        // #306: keep all 48 target layers resident and let the MTP drafter's MoE slab live in
        // pinned host memory (`LEANSONIC_Q38_MTP_MOE=vram` restores the 2 GiB MTP reserve).
        // Every verify reads the target's experts, while the drafter reads only 10 of its 512
        // per step: on RTX PRO 5000 `--spec auto` went `194 -> 221 tok/s` (code edit) and
        // `206 -> 218` (JSON), `180 -> 175` (prose), with `K = 3` instead of `K = 2` verify
        // checkpoints in VRAM.
        let mtp_moe_vram = std::env::var("LEANSONIC_Q38_MTP_MOE")
            .map(|v| v != "host" && v != "pinned")
            .unwrap_or(true);
        let (init_free_vram, _) = ctx.mem_info()?;
        let has_flist_moe_hint = FlistExpertMatrixGpu::exists_in_sharded(
            &st,
            "language_model.model.layers.0.mlp.switch_mlp.w13_weight",
        );
        // Note: `init_free_vram` is queried AFTER Pass 1 dense trunk (~2.5 GiB) is already in VRAM.
        // - For `Z24` (`48 * 1,425 MiB = 68,400 MiB`), `--spec auto` (MTP-only) fits `48/48` target
        //   layers in `72 GB` VRAM (`#306`, `mtp.moe_in_vram = false` + hot expert cache); when
        //   `reserve_for_dmtp` is requested and `init_free_vram` cannot fit `48/48` Z24 + drafters,
        //   reserving `Q38_MTP_VRAM_RESERVE_BYTES_1712_SSOT` (`1,920 MiB` pre-CertHead -> `~1,650 MiB`
        //   post-CertHead) spills only `1/48` Z24 layer (`98.9%` hot VRAM) so `DMTP` (`~1,180 MiB`)
        //   + `MTP` dense/KV + `verify_ckpt` load with `0 OOM`.
        // - For `FLIST` (`~32 GiB`), Pass 3 (`init_engram_tiering`) reserves the full `3,200 MiB`
        //   (`q38_drafter_engram_reserve_bytes_1712_ir`) so `48/48` target + `MTP` (`moe_in_vram=true`)
        //   + `DMTP` all stay 100% resident in GDDR7 VRAM.
        let req_multislot_1713 = crate::generated_low_ir::q38_multislot_clamp_1713_ir(
            std::env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1),
        ) as usize;
        let z24_slabs_bytes = Q38_LAYERS * SW_Z24_LAYER_BYTES;
        let tight_z24_vram =
            !has_flist_moe_hint && init_free_vram < z24_slabs_bytes.saturating_add(6 << 30);
        let multislot_vram_need_1713 = if req_multislot_1713 > 1 {
            if tight_z24_vram {
                let est_ctx = max_ctx.clamp(512, 1024);
                (req_multislot_1713 - 1)
                    .saturating_mul(117_669_888 + est_ctx * 21_504 + (2 << 20))
                    .saturating_add(928 << 20)
            } else {
                let est_ctx = max_ctx.clamp(512, 4096);
                (req_multislot_1713 - 1)
                    .saturating_mul(117_669_888 + est_ctx * 21_504 + (4 << 20))
                    .saturating_add(1408 << 20)
            }
        } else {
            0
        };
        let want_z24_mtp_vram =
            reserve_for_mtp && std::env::var("LEANSONIC_Q38_MTP_MOE").as_deref() == Ok("vram");
        let z24_extra_reserve = if want_z24_mtp_vram {
            (crate::generated_low_ir::q38_drafter_engram_reserve_bytes_1712_ir(
                multislot_vram_need_1713 as u64,
                true,
                reserve_for_dmtp,
            ) as usize)
                .saturating_add(480 << 20)
        } else if reserve_for_dmtp {
            crate::generated_spec::Q38_MTP_VRAM_RESERVE_BYTES_1712_SSOT
                .max(multislot_vram_need_1713)
        } else {
            multislot_vram_need_1713
        };
        let vram_reserve_bytes: usize = if !has_flist_moe_hint
            && z24_extra_reserve > 0
            && init_free_vram < z24_slabs_bytes.saturating_add(z24_extra_reserve)
        {
            z24_extra_reserve
        } else if init_free_vram < (68usize << 30) {
            432 * 1024 * 1024
        } else {
            320 * 1024 * 1024
        };
        let host_ram_reserve_bytes: usize = 16 * 1024 * 1024 * 1024;
        let force_compact = std::env::var("LEANSONIC_SPILLED_MODE")
            .map(|v| v == "compact")
            .unwrap_or(false);
        let disable_z24 = std::env::var("LEANSONIC_NO_Z24")
            .map(|v| v == "1")
            .unwrap_or(false);
        let max_vram_layers: usize = std::env::var("LEANSONIC_MAX_RESIDENT_LAYERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q38_LAYERS);

        let has_flist_moe = FlistExpertMatrixGpu::exists_in_sharded(
            &st,
            "language_model.model.layers.0.mlp.switch_mlp.w13_weight",
        );
        let mixed_plan = if has_flist_moe {
            None
        } else {
            MixedPlacementPlan::plan_for_device(
                &ctx,
                vram_reserve_bytes,
                host_ram_reserve_bytes,
                max_vram_layers,
                force_compact,
                disable_z24,
            )?
        };

        let mut flist_fns: Option<FlistModuleFns> = None;
        let mut d_flist_lut: Option<DeviceBuf> = None;
        if has_flist_moe {
            flist_fns = Some(load_flist_kernels(&ctx)?);
            let lut = build_flist_gauss_i8_lut();
            let lut_u8: &[u8] =
                unsafe { core::slice::from_raw_parts(lut.as_ptr().cast::<u8>(), lut.len()) };
            d_flist_lut = Some(DeviceBuf::from_host_bytes(&ctx, lut_u8)?);
        }

        let mut z24_lo_scratch = vec![0u32; SW_GROUPS_PER_PROJ / 2];
        let mut z24_hi_scratch = vec![0u32; SW_GROUPS_PER_PROJ / 4];

        let mut resident_expert_layers = 0usize;
        let mut pinned_expert_layers = 0usize;
        let mut compact_expert_layers = 0usize;
        let mut mixed_expert_layers = 0usize;
        let mut hot_resident_experts = 0usize;
        let mut z24_layers = 0usize;
        let mut layers = Vec::with_capacity(Q38_LAYERS);

        let (free_before_experts, _) = ctx.mem_info()?;
        let expert_vram_reserve = if has_flist_moe {
            vram_reserve_bytes.max(crate::vram_admission::FLIST_Q38_VRAM_RESERVE_BYTES)
        } else {
            vram_reserve_bytes
        };
        let est_layer_bytes = if has_flist_moe {
            let mut sum = 0usize;
            for l in 0..Q38_LAYERS {
                let swp = format!("language_model.model.layers.{l}.mlp.switch_mlp");
                sum = sum.saturating_add(
                    FlistExpertMatrixGpu::sharded_byte_len(&st, &format!("{swp}.w13_weight"))
                        .unwrap_or(0)
                        .saturating_add(
                            FlistExpertMatrixGpu::sharded_byte_len(
                                &st,
                                &format!("{swp}.w2_weight"),
                            )
                            .unwrap_or(0),
                        ),
                );
            }
            (sum / Q38_LAYERS).max(1)
        } else {
            SW_Z24_LAYER_BYTES
        };
        let q38_admission_fp = crate::vram_admission::ModelFootprint {
            fixed_weights_bytes: 0,
            expert_layers: Q38_LAYERS,
            bytes_per_expert_layer: est_layer_bytes,
            unembed_bytes: 0,
            cert_head_proxy_bytes: 0,
            kv_bytes_per_token_fp16: 0,
            kv_bytes_per_token_int8: 0,
            kv_bytes_per_token_nvfp4: 0,
            basin_kv_bytes_per_seq: 0,
            peak_scratch_bytes: 0,
            reserve_bytes: expert_vram_reserve,
            is_flist: has_flist_moe,
        };
        let q38_admission_plan = match crate::vram_admission::solve_vram_plan(
            free_before_experts,
            &q38_admission_fp,
            0,
            1,
            crate::vram_admission::KvMode::DenseFp16,
        ) {
            crate::vram_admission::AdmissionResult::Admitted(plan) => plan,
            crate::vram_admission::AdmissionResult::Rejected {
                min_required_bytes,
                free_vram_bytes,
            } => {
                return Err(format!(
                    "VRAM admission rejected for Qwen3.8 experts (#468): free={:.2} GiB < reserve={:.2} GiB; free GPU memory or lower --ctx",
                    free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    min_required_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ));
            }
            crate::vram_admission::AdmissionResult::UnsupportedKvMode(mode) => {
                return Err(format!(
                    "VRAM admission rejected for Qwen3.8 (#539): unsupported KV mode {mode:?}"
                ));
            }
        };
        let admitted_vram_layers = max_vram_layers.min(q38_admission_plan.resident_layers);
        let mut expert_vram_ledger = crate::vram_admission::VramBudgetLedger::new(
            free_before_experts.saturating_sub(expert_vram_reserve),
        );

        for (l, part) in partials.into_iter().enumerate() {
            let swp = format!("language_model.model.layers.{l}.mlp.switch_mlp");
            if FlistExpertMatrixGpu::exists_in_sharded(&st, &format!("{swp}.w13_weight")) {
                let w13_key = format!("{swp}.w13_weight");
                let w2_key = format!("{swp}.w2_weight");
                let layer_bytes = FlistExpertMatrixGpu::sharded_byte_len(&st, &w13_key)?
                    .saturating_add(FlistExpertMatrixGpu::sharded_byte_len(&st, &w2_key)?);
                let want_vram = resident_expert_layers < admitted_vram_layers
                    && expert_vram_ledger
                        .try_reserve("q38_flist_layer", layer_bytes)
                        .is_ok();
                let host_pinned = !want_vram;
                let w13 = FlistExpertMatrixGpu::load_sharded_with_tier(
                    &ctx,
                    &st,
                    &w13_key,
                    Q38_EXP,
                    2 * Q38_MOE_FF,
                    Q38_D,
                    host_pinned,
                )?;
                let w2 = FlistExpertMatrixGpu::load_sharded_with_tier(
                    &ctx,
                    &st,
                    &w2_key,
                    Q38_EXP,
                    Q38_D,
                    Q38_MOE_FF,
                    host_pinned,
                )?;
                if want_vram {
                    resident_expert_layers += 1;
                    hot_resident_experts += Q38_EXP;
                } else {
                    pinned_expert_layers += 1;
                }
                z24_layers += 1;
                layers.push(Qwen38LayerGpu {
                    ple: part.ple,
                    attn_hc: part.attn_hc,
                    attn: part.attn,
                    mlp_hc: part.mlp_hc,
                    router_bf16: part.router_bf16,
                    sh_gu_gate: part.sh_gu_gate,
                    sh_down: part.sh_down,
                    switch_mlp: SwitchMlpTier::FlistVram { w13, w2 },
                });
                continue;
            }
            let gw = ExpertWeight::open(&st, &format!("{swp}.gate_proj.weight"), &[512, 640, 320])?;
            let gsc =
                ExpertParameter::open(&st, &format!("{swp}.gate_proj.scales"), &[512, 640, 80])?;
            let gbi =
                ExpertParameter::open(&st, &format!("{swp}.gate_proj.biases"), &[512, 640, 80])?;
            let uw = ExpertWeight::open(&st, &format!("{swp}.up_proj.weight"), &[512, 640, 320])?;
            let usc =
                ExpertParameter::open(&st, &format!("{swp}.up_proj.scales"), &[512, 640, 80])?;
            let ubi =
                ExpertParameter::open(&st, &format!("{swp}.up_proj.biases"), &[512, 640, 80])?;
            let dw = ExpertWeight::open(&st, &format!("{swp}.down_proj.weight"), &[512, 2560, 80])?;
            let dsc =
                ExpertParameter::open(&st, &format!("{swp}.down_proj.scales"), &[512, 2560, 20])?;
            let dbi =
                ExpertParameter::open(&st, &format!("{swp}.down_proj.biases"), &[512, 2560, 20])?;

            if let Some(LayerExpertPlan::Mixed(mask)) = mixed_plan.as_ref().map(|mp| &mp.layers[l])
            {
                let hot_in_layer = mask.iter().filter(|&&h| h).count();
                let mixed_tier = MixedExperts::load(
                    &ctx,
                    mask,
                    l,
                    [(gw, gsc, gbi), (uw, usc, ubi), (dw, dsc, dbi)],
                    &mut z24_lo_scratch,
                    &mut z24_hi_scratch,
                )?;
                mixed_expert_layers += 1;
                hot_resident_experts += hot_in_layer;
                z24_layers += 1;
                layers.push(Qwen38LayerGpu {
                    ple: part.ple,
                    attn_hc: part.attn_hc,
                    attn: part.attn,
                    mlp_hc: part.mlp_hc,
                    router_bf16: part.router_bf16,
                    sh_gu_gate: part.sh_gu_gate,
                    sh_down: part.sh_down,
                    switch_mlp: SwitchMlpTier::Mixed(mixed_tier),
                });
                continue;
            }

            let (free_vram, _) = ctx.mem_info()?;
            let want_vram = resident_expert_layers < admitted_vram_layers
                && free_vram > vram_reserve_bytes.saturating_add(SW_Z24_LAYER_BYTES)
                && expert_vram_ledger
                    .try_reserve("q38_z24_layer", SW_Z24_LAYER_BYTES)
                    .is_ok();
            let want_pinned = !want_vram
                && !force_compact
                && available_host_ram_bytes()
                    > host_ram_reserve_bytes.saturating_add(SW_Z24_LAYER_BYTES);

            let switch_mlp = if want_vram || want_pinned {
                let gsc = gsc.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let gbi = gbi.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let usc = usc.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let ubi = ubi.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let dsc = dsc.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let dbi = dbi.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                // Attempt `0-ULP` lossless `24-bit` (`Z24`) packing first (`1,425 MiB` vs `1,500 MiB`).
                let z24_gate = if !disable_z24 {
                    pack_z24_sb_slice(&gsc, &gbi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                } else {
                    None
                };

                if let Some((g_sc_m1, g_bi_m1)) = z24_gate {
                    if want_vram {
                        let slab = DeviceBuf::alloc_uninit(&ctx, SW_Z24_LAYER_BYTES)?;
                        slab.copy_from_host_at(ZOFF_GATE_W, &gw.whole()?)?;
                        slab.copy_from_host_at(ZOFF_GATE_LO, u32_slice_bytes(&z24_lo_scratch))?;
                        slab.copy_from_host_at(ZOFF_GATE_HI, u32_slice_bytes(&z24_hi_scratch))?;

                        let (u_sc_m1, u_bi_m1) =
                            pack_z24_sb_slice(&usc, &ubi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} up_proj exceeded Z24 exponent span")
                                })?;
                        slab.copy_from_host_at(ZOFF_UP_W, &uw.whole()?)?;
                        slab.copy_from_host_at(ZOFF_UP_LO, u32_slice_bytes(&z24_lo_scratch))?;
                        slab.copy_from_host_at(ZOFF_UP_HI, u32_slice_bytes(&z24_hi_scratch))?;

                        let (d_sc_m1, d_bi_m1) =
                            pack_z24_sb_slice(&dsc, &dbi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} down_proj exceeded Z24 exponent span")
                                })?;
                        slab.copy_from_host_at(ZOFF_DOWN_W, &dw.whole()?)?;
                        slab.copy_from_host_at(ZOFF_DOWN_LO, u32_slice_bytes(&z24_lo_scratch))?;
                        slab.copy_from_host_at(ZOFF_DOWN_HI, u32_slice_bytes(&z24_hi_scratch))?;

                        resident_expert_layers += 1;
                        hot_resident_experts += Q38_EXP;
                        z24_layers += 1;
                        SwitchMlpTier::Vram {
                            buf: slab,
                            z24: Some(Z24LayerBases {
                                up_packed_m1: (g_sc_m1 as u32)
                                    | ((g_bi_m1 as u32) << 8)
                                    | ((u_sc_m1 as u32) << 16)
                                    | ((u_bi_m1 as u32) << 24),
                                down_packed_m1: (d_sc_m1 as u32) | ((d_bi_m1 as u32) << 8),
                            }),
                        }
                    } else {
                        let slab = PinnedHostBuf::alloc_uninit(&ctx, SW_Z24_LAYER_BYTES)?;
                        parallel_copy_into_pinned(
                            slab.host_ptr,
                            &[
                                (ZOFF_GATE_W, &gw.whole()?),
                                (ZOFF_GATE_LO, u32_slice_bytes(&z24_lo_scratch)),
                                (ZOFF_GATE_HI, u32_slice_bytes(&z24_hi_scratch)),
                            ],
                        );
                        let (u_sc_m1, u_bi_m1) =
                            pack_z24_sb_slice(&usc, &ubi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} up_proj exceeded Z24 exponent span")
                                })?;
                        parallel_copy_into_pinned(
                            slab.host_ptr,
                            &[
                                (ZOFF_UP_W, &uw.whole()?),
                                (ZOFF_UP_LO, u32_slice_bytes(&z24_lo_scratch)),
                                (ZOFF_UP_HI, u32_slice_bytes(&z24_hi_scratch)),
                            ],
                        );
                        let (d_sc_m1, d_bi_m1) =
                            pack_z24_sb_slice(&dsc, &dbi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} down_proj exceeded Z24 exponent span")
                                })?;
                        parallel_copy_into_pinned(
                            slab.host_ptr,
                            &[
                                (ZOFF_DOWN_W, &dw.whole()?),
                                (ZOFF_DOWN_LO, u32_slice_bytes(&z24_lo_scratch)),
                                (ZOFF_DOWN_HI, u32_slice_bytes(&z24_hi_scratch)),
                            ],
                        );

                        pinned_expert_layers += 1;
                        z24_layers += 1;
                        SwitchMlpTier::HostPinned {
                            buf: slab,
                            z24: Some(Z24LayerBases {
                                up_packed_m1: (g_sc_m1 as u32)
                                    | ((g_bi_m1 as u32) << 8)
                                    | ((u_sc_m1 as u32) << 16)
                                    | ((u_bi_m1 as u32) << 24),
                                down_packed_m1: (d_sc_m1 as u32) | ((d_bi_m1 as u32) << 8),
                            }),
                        }
                    }
                } else {
                    let slices: [(usize, &[u8]); 9] = [
                        (OFF_GATE_W, &gw.whole()?),
                        (OFF_GATE_SC, &gsc),
                        (OFF_GATE_BI, &gbi),
                        (OFF_UP_W, &uw.whole()?),
                        (OFF_UP_SC, &usc),
                        (OFF_UP_BI, &ubi),
                        (OFF_DOWN_W, &dw.whole()?),
                        (OFF_DOWN_SC, &dsc),
                        (OFF_DOWN_BI, &dbi),
                    ];
                    if resident_expert_layers < max_vram_layers
                        && free_vram > vram_reserve_bytes.saturating_add(SW_LAYER_BYTES)
                    {
                        let slab = DeviceBuf::alloc_uninit(&ctx, SW_LAYER_BYTES)?;
                        for &(off, bytes) in &slices {
                            slab.copy_from_host_at(off, bytes)?;
                        }
                        resident_expert_layers += 1;
                        SwitchMlpTier::Vram {
                            buf: slab,
                            z24: None,
                        }
                    } else if !force_compact
                        && available_host_ram_bytes()
                            > host_ram_reserve_bytes.saturating_add(SW_LAYER_BYTES)
                    {
                        let slab = PinnedHostBuf::alloc_uninit(&ctx, SW_LAYER_BYTES)?;
                        parallel_copy_into_pinned(slab.host_ptr, &slices);
                        pinned_expert_layers += 1;
                        SwitchMlpTier::HostPinned {
                            buf: slab,
                            z24: None,
                        }
                    } else {
                        compact_expert_layers += 1;
                        SwitchMlpTier::MmapCompact { layer_idx: l }
                    }
                }
            } else {
                compact_expert_layers += 1;
                SwitchMlpTier::MmapCompact { layer_idx: l }
            };

            layers.push(Qwen38LayerGpu {
                ple: part.ple,
                attn_hc: part.attn_hc,
                attn: part.attn,
                mlp_hc: part.mlp_hc,
                router_bf16: part.router_bf16,
                sh_gu_gate: part.sh_gu_gate,
                sh_down: part.sh_down,
                switch_mlp,
            });
        }
        drop(z24_lo_scratch);
        drop(z24_hi_scratch);

        let (compact_host_stage, compact_dev_stage) = if compact_expert_layers > 0 {
            (
                Some(PinnedHostBuf::alloc_uninit(&ctx, COMPACT_TOTAL_BYTES)?),
                Some(DeviceBuf::alloc_zeroed(&ctx, COMPACT_TOTAL_BYTES)?),
            )
        } else {
            (None, None)
        };

        let flist_scratch_init = if has_flist_moe {
            Some(FlistQ38Scratch::alloc(&ctx, Q38_MAX_VERIFY_BATCH)?)
        } else {
            None
        };

        let basin_kv = if use_basin_kv {
            let rt = Q38BasinKvRuntime::new(basin_cfg, &layers)?;
            let n_qsa = rt.stores.len();
            let sparse_mib = (n_qsa * kv_cap * Q38_QSA_N_KV * Q38_QSA_HD * 4) / (1024 * 1024);
            let dense_mib = (n_qsa * max_ctx * Q38_QSA_N_KV * Q38_QSA_HD * 4) / (1024 * 1024);
            eprintln!(
                "[LeanSonic GPU] BasinKV O(1) Sparse KV (Qwen3.8): W={} (Sinks={} Sparse={} Local={}) | alpha={:.2} | rope_dim={} | host={:?} | QSA KV VRAM: {} MiB (vs {} MiB dense, saved {} MiB)",
                basin_cfg.working_set,
                basin_cfg.sinks,
                basin_cfg.sparse_blocks() * basin_cfg.block_size,
                basin_cfg.local_window,
                basin_cfg.alpha,
                Q38_QSA_ROPE_DIM,
                basin_cfg.host_format,
                sparse_mib,
                dense_mib,
                dense_mib.saturating_sub(sparse_mib),
            );
            Some(std::cell::RefCell::new(rt))
        } else {
            None
        };

        let mut engine = Self {
            ctx,
            fns,
            pdl,
            zero_centered,
            all_layers_z24: z24_layers == Q38_LAYERS,
            sharded_mmap: st,
            embed,
            final_hc,
            lm_head,
            inv_freq32,
            layers,
            resident_expert_layers,
            pinned_expert_layers,
            compact_expert_layers,
            mixed_expert_layers,
            hot_resident_experts,
            max_ctx,
            kv_cap,
            enable_cuda_graph,
            use_gdn_sigmoid_gate,
            ple_stage_ring,
            tok_stage_ring,
            d_ple_emb,
            d_ple_kv,
            ple_ready_event,
            ple_prev2: Q38_PLE_EOS_ID,
            ple_prev1: Q38_PLE_EOS_ID,
            engram_gpu: None,
            compact_host_stage,
            compact_dev_stage,
            d_token_in,
            d_token_out,
            d_pos,
            d_global_pos,
            basin_kv,
            d_hc,
            d_hc_normed,
            d_hc_low,
            d_hc_inj4,
            d_mixed,
            d_branch_out,
            d_gdn_in,
            d_qkv_conv,
            d_gdn_out,
            d_qsa_proj,
            d_q_rot,
            d_q_gate,
            d_idx_q,
            d_qsa_scores,
            d_qsa_mask,
            qsa_scratch,
            qsa_kv_int8,
            d_attn_out,
            d_router_logits,
            d_sel_ids10,
            d_sel_wts11,
            d_moe_act11,
            d_logits,
            cert_head: None,
            logits_dirty: std::cell::Cell::new(false),
            wide_prefill: None,
            hybrid_spilled: std::cell::RefCell::new(None),
            hybrid_decode_b1: std::cell::RefCell::new(None),
            batch_bufs: None,
            verify_ckpt: None,
            host_pos: 0,
            decode_graph: None,
            prefill_graph: None,
            verify_graphs: core::array::from_fn(|_| None),
            verify_graphs_p1: core::array::from_fn(|_| None),
            verify_graph_capture_gen: 0,
            ssm_parity: 0,
            flist_fns,
            d_flist_lut,
            flist_scratch: std::cell::RefCell::new(flist_scratch_init),
            loop_adapter: None,
            replay_ssm: std::env::var("LEANSONIC_REPLAY_SSM")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            dualslot_ssm: std::env::var("LEANSONIC_Q38_DUALSLOT_SSM")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            dmtp_taps: None,
            hot_env: Q38HotEnvCache::from_env(),
            decimal_table_1675: crate::qwen_bpe::QwenBpeTokenizer::load_from_file(
                dir.join("tokenizer.json"),
            )
            .ok()
            .map(|tok| {
                Arc::new(crate::pattern_extrap::DecimalTokenTable1675::from_qwen_bpe(
                    &tok,
                    Q38_VOCAB,
                    &[
                        crate::qwen_bpe::QWEN_TOK_IM_END,
                        crate::qwen_bpe::QWEN_TOK_ENDOFTEXT,
                    ],
                ))
            }),
            extra_slots_1713: Vec::new(),
            multislot_ptrs_1713: None,
            active_slot_1713: 0,
            slot_max_ctx_1713: None,
        };

        if let Ok(adapter_path) = std::env::var("LEANSONIC_LOOP_ADAPTER") {
            let trimmed = adapter_path.trim();
            if !trimmed.is_empty() {
                let mode = crate::loop_adapter::q38::LoopPassesMode::from_env()?;
                let adapter = crate::loop_adapter::q38::Qwen38LoopAdapterGpu::load(
                    &engine.ctx,
                    Path::new(trimmed),
                    mode,
                    engine.kv_cap,
                    engine.qsa_kv_int8,
                )?;
                eprintln!(
                    "[qwen38-gpu] Loaded modular Looped Adapter: {} (sha256={}..., mode={}, active_passes={}, effective_layers={})",
                    adapter.path.display(),
                    &adapter.sha256[..12],
                    adapter.mode.as_str(),
                    adapter.active_passes,
                    if adapter.active_passes >= 2 { 64 } else { 48 },
                );
                engine.loop_adapter = Some(adapter);
            }
        }

        engine.init_cert_head()?;

        let engram_bytes: usize = engine
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .flat_map(|ple| &ple.shards)
            .map(|s| s.bytes(&engine.sharded_mmap))
            .sum();
        let (free_vram_before_engram, _) = engine.ctx.mem_info()?;
        let headroom_bytes = EngramPolicy::parse_headroom_bytes(
            std::env::var("LEANSONIC_Q38_ENGRAM_HEADROOM_GIB")
                .ok()
                .as_deref(),
        );
        let base_engram_reserve = EngramPolicy::parse_vram_reserve_bytes(
            std::env::var("LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB")
                .ok()
                .as_deref(),
        );
        let multislot_engram_reserve_1713 = if req_multislot_1713 > 1 {
            (req_multislot_1713 - 1)
                .saturating_mul(117_669_888 + max_ctx.min(8192) * 21_504 + (2 << 20))
                .saturating_add(640 << 20)
        } else {
            0
        };
        let vram_reserve_bytes = crate::generated_low_ir::q38_drafter_engram_reserve_bytes_1712_ir(
            base_engram_reserve.max(multislot_engram_reserve_1713) as u64,
            reserve_for_mtp && mtp_moe_vram,
            reserve_for_dmtp,
        ) as usize;
        let q38_engram_env = std::env::var("LEANSONIC_Q38_ENGRAM").ok();
        let ple_quant_mode = crate::ple_quant::PleQuantMode::from_env()?;
        if ple_quant_mode.is_4bit() {
            eprintln!(
                "[Qwen38GpuEngine] Native 4-bit Engram already compact (~4.25 bpw); --ple-quant {} requires no re-quantization",
                ple_quant_mode.as_str()
            );
        }
        let engram_ssd_requested = crate::engram_ssd::EngramSsdConfig::from_env().enabled;
        let effective_engram_env: Option<&str> = match q38_engram_env.as_deref().map(str::trim) {
            None | Some("") | Some("auto") if engram_ssd_requested => Some("direct"),
            other => other,
        };
        let engram_policy = EngramPolicy::choose_tiered(
            effective_engram_env,
            headroom_bytes,
            engram_bytes,
            free_vram_before_engram,
            vram_reserve_bytes,
            available_host_ram_bytes(),
        );
        let engram_kind = engine.init_engram_tiering_with_cuda(
            engram_policy,
            vram_reserve_bytes,
            engram_cuda_src,
        )?;

        // Capture CUDA graphs AFTER `init_engram_tiering` so `decode_graph` and `prefill_graph`
        // natively capture `ple_stream` fork-join + `q38_engram_gather_gpu` behind Layer 0!
        engine.rebuild_graphs_if_enabled()?;

        // Issue #655 Track 2: Evict OS page-cache pages (`POSIX_FADV_DONTNEED`) for VRAM-resident
        // weights, strictly preserving Host-mmap Engram/PLE and any MmapCompact expert tensors.
        let keep_compact = compact_expert_layers > 0;
        let t_evict = std::time::Instant::now();
        let (evicted_bytes, evict_syscalls) =
            engine.sharded_mmap.evict_vram_resident_pages(|name| {
                name.contains("engram")
                    || name.contains("per_layer")
                    || name.contains("ple")
                    || name.contains("embed_tokens")
                    || (keep_compact && name.contains("experts"))
            });
        if evicted_bytes > 0 {
            eprintln!(
                "[Qwen38GpuEngine] Evicted {:.2} GiB VRAM-weight OS page cache ({} syscalls, {:.2} ms)",
                evicted_bytes as f64 / (1u64 << 30) as f64,
                evict_syscalls,
                t_evict.elapsed().as_secs_f64() * 1000.0,
            );
        }

        let engram_gib = engram_bytes as f64 / (1u64 << 30) as f64;
        let load_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "[Qwen38GpuEngine] Loaded {} ({} shards, zero_norm={}, pdl={}, z24={}/48, graph={}) on {} in {:.2}s | Experts: {}/48 VRAM + {}/48 CalibratedMixed ({}/24576 hot VRAM) + {}/48 HostPinned + {}/48 MmapCompact + {engram_gib:.1}GiB {engram_kind} Engram",
            dir.display(),
            engine.sharded_mmap.num_shards(),
            zero_centered,
            engine.pdl,
            z24_layers,
            engine.decode_graph.is_some(),
            engine.ctx.device_name,
            load_s,
            resident_expert_layers,
            mixed_expert_layers,
            hot_resident_experts,
            pinned_expert_layers,
            compact_expert_layers,
        );

        Ok(engine)
    }

    pub(crate) fn init_engram_tiering_with_cuda(
        &mut self,
        policy: EngramPolicy,
        vram_reserve_bytes: usize,
        engram_cuda_src: &str,
    ) -> Result<String, String> {
        let Some(ple) = self.layers.get_mut(1).and_then(|ly| ly.ple.as_mut()) else {
            return Ok("None".into());
        };
        let threads = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(16);

        if matches!(policy, EngramPolicy::Mapped | EngramPolicy::DirectIo) {
            return Ok("Mmap".into());
        }
        if policy == EngramPolicy::Resident {
            let t_copy = Instant::now();
            let mut entries: Vec<&mut EngramBytes> = Vec::new();
            for shard in &mut ple.shards {
                shard.push_entries(&mut entries);
            }
            make_resident(&self.sharded_mmap, &mut entries, threads);
            eprintln!(
                "[Qwen38GpuEngine] Engram locked/resident in host RAM in {:.2}s",
                t_copy.elapsed().as_secs_f64()
            );
            return Ok("Resident".into());
        }

        let t_copy = Instant::now();
        let (free_vram, _) = self.ctx.mem_info()?;
        // Host-pinned Engram (`EngramPolicy::Pinned`) keeps 100% of Engram shards in main
        // memory (`0/128 VRAM + 128/128 HostPinned`) so GPU VRAM stays wide open for KV cache,
        // MTP drafter, and wide prefill chunks. VRAM placement is opt-in via
        // `LEANSONIC_Q38_ENGRAM=vram`.
        let mut rem_vram = if policy == EngramPolicy::Vram {
            free_vram.saturating_sub(vram_reserve_bytes.max(512 << 20))
        } else {
            0
        };

        // Round-robin `1` shard per Engram head (`s = (i % 16) * 8 + (i / 16)`) so leftover VRAM
        // distributes cache hits evenly across all 16 bigram/trigram heads.
        let mut vram_shards = 0usize;
        for i in 0..ple.shards.len() {
            let s = (i % 16) * 8 + (i / 16);
            if s >= ple.shards.len() {
                continue;
            }
            let sz = ple.shards[s].bytes(&self.sharded_mmap);
            if sz <= rem_vram && ple.shards[s].upload_to_vram(&self.ctx, &self.sharded_mmap)? {
                rem_vram = rem_vram.saturating_sub(sz);
                vram_shards += 1;
            }
        }

        let mut remaining_entries: Vec<&mut EngramBytes> = Vec::new();
        for shard in &mut ple.shards {
            if !shard.is_vram() {
                shard.push_entries(&mut remaining_entries);
            }
        }
        if !remaining_entries.is_empty() {
            make_pinned(
                &self.ctx,
                &self.sharded_mmap,
                &mut remaining_entries,
                threads,
            );
        }

        let pinned_shards = ple.shards.iter().filter(|s| s.is_pinned()).count();
        let mut dict_pool: Vec<u8> = Vec::new();
        let mut descs: Vec<Q38ShardGpuDesc> = Vec::with_capacity(ple.shards.len());
        let mut all_mapped_to_gpu = true;
        for shard in &ple.shards {
            if let Some(d) = shard.build_gpu_desc(
                &self.sharded_mmap,
                Q38_PLE_SHARD_ROWS as usize,
                &mut dict_pool,
            )? {
                descs.push(d);
            } else {
                all_mapped_to_gpu = false;
                break;
            }
        }

        if all_mapped_to_gpu {
            let meta = Q38PleMetaGpu {
                multipliers: [
                    ple.multipliers[0],
                    ple.multipliers[1],
                    ple.multipliers[2],
                    0,
                ],
                head_sizes: ple.head_sizes,
                head_offsets: ple.head_offsets,
                shard_rows: Q38_PLE_SHARD_ROWS,
                num_shards: ple.shards.len() as u32,
                _pad: 0,
            };
            let gpu_engram = GpuEngramEngine::new(
                &self.ctx,
                prefill::MAX_PROMPT_ROWS,
                &meta,
                descs,
                &dict_pool,
                vram_shards,
                pinned_shards,
                engram_cuda_src,
            )?;
            let thp_shards = ple.shards.iter().filter(|sh| sh.is_thp_advised()).count();
            let thp_tag = if thp_shards > 0 {
                "MADV_HUGEPAGE"
            } else {
                "fallback"
            };
            eprintln!(
                "[Qwen38GpuEngine] Engram GPU gather active in {:.2}s ({}/{} VRAM + {}/{} HostPinned, thp={} ({}/{}), dict={:.1}KiB VRAM, 0B SSD)",
                t_copy.elapsed().as_secs_f64(),
                vram_shards,
                ple.shards.len(),
                pinned_shards,
                ple.shards.len(),
                thp_tag,
                thp_shards,
                ple.shards.len(),
                (dict_pool.len() as f64) / 1024.0,
            );
            self.engram_gpu = Some(gpu_engram);
            Ok(format!(
                "GPU({vram_shards}/{}VRAM+{pinned_shards}Pinned)",
                ple.shards.len()
            ))
        } else {
            eprintln!(
                "[Qwen38GpuEngine] Engram partially resident in {:.2}s ({vram_shards} VRAM + {pinned_shards} Pinned; host fallback active)",
                t_copy.elapsed().as_secs_f64()
            );
            Ok("Resident".into())
        }
    }

    pub(crate) fn demote_one_vram_engram_shard(&mut self) -> Result<bool, String> {
        let Some(eg) = self.engram_gpu.as_mut() else {
            return Ok(false);
        };
        if eg.vram_shards == 0 {
            return Ok(false);
        }
        let Some(ple) = self.layers.get_mut(1).and_then(|ly| ly.ple.as_mut()) else {
            return Ok(false);
        };
        let Some(idx) = ple.shards.iter().rposition(|s| s.is_vram()) else {
            return Ok(false);
        };
        if !ple.shards[idx].demote_vram_to_pinned(
            &self.ctx,
            &self.sharded_mmap,
            &mut eg.host_descs[idx],
        )? {
            return Ok(false);
        }
        eg.vram_shards -= 1;
        eg.pinned_shards += 1;
        eg.refresh_descs()?;
        Ok(true)
    }

    pub(crate) fn rebuild_graphs_if_enabled(&mut self) -> Result<(), String> {
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);
        if self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && !self.hybrid_decode_b1_enabled()
        {
            self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, true, false)
            })?);
            self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, false, false)
            })?);
            self.reset()?;
        }
        Ok(())
    }

    /// Elastically expands QSA KV caches when sequence length crosses `self.kv_cap`.
    /// Under pressure, move fully resident expert layers and then hot mixed-layer slabs
    /// into mapped host memory to make room for the larger cache.
    pub(crate) fn ensure_kv_capacity(&mut self, needed_tokens: usize) -> Result<(), String> {
        if self.basin_kv.is_some() || needed_tokens <= self.kv_cap {
            return Ok(());
        }
        if needed_tokens > self.max_ctx {
            return Err(format!(
                "sequence length {needed_tokens} exceeds max_ctx {}",
                self.max_ctx
            ));
        }

        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;
        if let Some(eg) = &self.engram_gpu {
            eg.sync_ple_stream()?;
        }
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);

        // Wide score/mask strides depend on kv_cap. Release the obsolete
        // scratch before deciding whether KV growth must evict any experts.
        self.wide_prefill = None;

        // Release temporary wide-prefill scratch (~450 MiB) before checking `free_vram`
        // so transient prefill workspace never triggers unnecessary MoE layer demotion!
        self.wide_prefill = None;

        let new_cap = if needed_tokens <= 16_384 {
            let mut c = self.kv_cap.max(4096);
            while c < needed_tokens {
                c = (c * 2).min(self.max_ctx);
            }
            c
        } else {
            // Above 16K, grow in 4,096-token increments (+84 MiB) instead of doubling 16K -> 32K
            // (+336 MiB), avoiding unnecessary 1.4 GiB MoE layer eviction during 16K -> 2K decode (#406).
            ((needed_tokens + 2_047).next_multiple_of(4_096)).min(self.max_ctx)
        };
        let delta_tokens = new_cap.saturating_sub(self.kv_cap);
        // 12 QSA layers: Group-32 Affine INT8 (`576 B` K + `576 B` V + `512 B` idx_raw + `128 B` idx_blk
        // = `21,504 B/tok`) vs FP16 (`32,256 B/tok`).
        let qsa_bytes_per_tok = if self.qsa_kv_int8 { 21_504 } else { 32_256 };
        let extra_vram_needed = delta_tokens * qsa_bytes_per_tok + 128 * 1024 * 1024;
        let (mut free_vram, _) = self.ctx.mem_info()?;

        // Reclaim VRAM from cold Engram shards (~1.5 KiB/tok PCIe cost) BEFORE demoting hot
        // 1.4 GiB MoE expert layers (~25 MiB/tok PCIe cost).
        while free_vram < extra_vram_needed && self.demote_one_vram_engram_shard()? {
            (free_vram, _) = self.ctx.mem_info()?;
        }

        // Reclaim optional Certified Proxy LM Head (~352 MiB) BEFORE demoting any
        // 1.4 GiB MoE expert layer when QSA KV expands to long contexts.
        if free_vram < extra_vram_needed
            && self
                .cert_head
                .as_ref()
                .is_some_and(|ch| ch.policy() != crate::certified_head::CertHeadPolicy::ForceAllM)
        {
            self.cert_head = None;
            (free_vram, _) = self.ctx.mem_info()?;
        }

        // Lean 4 Dynamic Dense KV Growth Admission (`VramAdmission.growKvStep`, #464):
        // compute exact required elastic expert demotions (covering both Z24 `Vram` and `FlistVram`)
        // and fail closed deterministically before any CUDA OOM if VRAM budget is exhausted.
        let bytes_per_resident_layer = self
            .layers
            .iter()
            .rev()
            .find_map(|ly| match &ly.switch_mlp {
                SwitchMlpTier::Vram { buf, .. } => Some(buf.byte_len),
                SwitchMlpTier::FlistVram { w13, w2 } => {
                    let b = w13.vram_bytes() + w2.vram_bytes();
                    (b > 0).then_some(b)
                }
                _ => None,
            })
            .unwrap_or(SW_Z24_LAYER_BYTES);
        let reserve_for_growth = 128 * 1024 * 1024;
        let kv_cur_bytes = self.kv_cap.saturating_mul(qsa_bytes_per_tok);
        let resident_bytes = self
            .resident_expert_layers
            .saturating_mul(bytes_per_resident_layer);
        let live_state = crate::vram_admission::VramState {
            resident_layers: self.resident_expert_layers,
            kv_cap_tokens: self.kv_cap,
            base_used_bytes: reserve_for_growth,
            bytes_per_expert_layer: bytes_per_resident_layer,
            kv_bytes_per_token: qsa_bytes_per_tok,
            budget_bytes: free_vram
                .saturating_add(resident_bytes)
                .saturating_add(kv_cur_bytes),
        };
        let (planned_demote, planned_max_safe_ctx) =
            match crate::vram_admission::grow_kv_step(live_state, delta_tokens) {
                crate::vram_admission::GrowResult::Ok { demoted_layers, .. } => {
                    (Some(demoted_layers), None)
                }
                crate::vram_admission::GrowResult::ContextLimitReached { max_safe_ctx } => {
                    (None, Some(max_safe_ctx))
                }
            };

        let mut demoted_so_far = 0usize;
        let max_demote = planned_demote.unwrap_or(self.resident_expert_layers);
        while free_vram < extra_vram_needed
            && self.resident_expert_layers > 0
            && demoted_so_far < max_demote
        {
            if let Some(demote_idx) = self
                .layers
                .iter()
                .rposition(|ly| matches!(ly.switch_mlp, SwitchMlpTier::Vram { .. }))
            {
                self.pin_full_expert_layer(demote_idx)?;
                demoted_so_far += 1;
                (free_vram, _) = self.ctx.mem_info()?;
            } else if let Some(demote_idx) = self.layers.iter().rposition(|ly| {
                matches!(
                    &ly.switch_mlp,
                    SwitchMlpTier::FlistVram { w13, w2 }
                        if w13.vram_bytes() + w2.vram_bytes() > 0
                )
            }) {
                if let SwitchMlpTier::FlistVram { w13, w2 } =
                    &mut self.layers[demote_idx].switch_mlp
                {
                    let _ = w13.demote_to_host_pinned(&self.ctx)?;
                    let _ = w2.demote_to_host_pinned(&self.ctx)?;
                }
                self.resident_expert_layers = self.resident_expert_layers.saturating_sub(1);
                self.pinned_expert_layers += 1;
                demoted_so_far += 1;
                (free_vram, _) = self.ctx.mem_info()?;
            } else {
                break;
            }
        }
        if free_vram < extra_vram_needed {
            for layer in self.layers.iter_mut().rev() {
                if let SwitchMlpTier::Mixed(mixed) = &mut layer.switch_mlp {
                    let moved = mixed.pin_hot_experts(&self.ctx)?;
                    if moved > 0 {
                        self.hot_resident_experts -= moved;
                        (free_vram, _) = self.ctx.mem_info()?;
                        if free_vram >= extra_vram_needed {
                            break;
                        }
                    }
                }
            }
        }
        if free_vram < extra_vram_needed {
            let max_safe_ctx = planned_max_safe_ctx.unwrap_or(self.kv_cap);
            return Err(format!(
                "ContextLimitReached {{ max_safe_ctx: {max_safe_ctx} }}: VRAM admission rejected dynamic KV growth to {new_cap} tokens (#468): free={:.2} GiB < needed={:.2} GiB; enable --sparse-kv (BasinKV) or reduce --ctx",
                free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                extra_vram_needed as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
        }

        let new_blocks = (new_cap / 4) + 16;
        let valid_toks = self.host_pos.min(self.kv_cap);
        let valid_blocks = valid_toks / 4;

        for layer in &mut self.layers {
            if let AttentionBranchGpu::Qsa {
                k_cache_fp16,
                v_cache_fp16,
                k_scales_f16,
                v_scales_f16,
                idx_raw_k_cache,
                idx_block_k_cache,
                ..
            } = &mut layer.attn
            {
                let grow_buf = |old: &DeviceBuf,
                                new_bytes: usize,
                                copy_bytes: usize|
                 -> Result<DeviceBuf, String> {
                    let nb = DeviceBuf::alloc_zeroed(&self.ctx, new_bytes)?;
                    if copy_bytes > 0 {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    nb.ptr,
                                    old.ptr,
                                    copy_bytes,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(grow QSA KV)",
                            )?;
                        }
                        self.ctx.sync_compute()?;
                    }
                    Ok(nb)
                };

                let kv_elem_bytes = if self.qsa_kv_int8 { 1usize } else { 2usize };
                let nk = grow_buf(
                    k_cache_fp16,
                    new_cap * 512 * kv_elem_bytes,
                    valid_toks * 512 * kv_elem_bytes,
                )?;
                *k_cache_fp16 = nk;
                let nv = grow_buf(
                    v_cache_fp16,
                    new_cap * 512 * kv_elem_bytes,
                    valid_toks * 512 * kv_elem_bytes,
                )?;
                *v_cache_fp16 = nv;
                if let Some(ks) = k_scales_f16 {
                    *ks = grow_buf(ks, new_cap * 64, valid_toks * 64)?;
                }
                if let Some(vs) = v_scales_f16 {
                    *vs = grow_buf(vs, new_cap * 64, valid_toks * 64)?;
                }
                let nraw = grow_buf(idx_raw_k_cache, new_cap * 128 * 4, valid_toks * 128 * 4)?;
                *idx_raw_k_cache = nraw;
                let nblk = grow_buf(
                    idx_block_k_cache,
                    new_blocks * 128 * 4,
                    valid_blocks * 128 * 4,
                )?;
                *idx_block_k_cache = nblk;
            }
        }

        if let Some(ref mut adapter) = self.loop_adapter {
            adapter.resize_pass1_qsa(
                &self.ctx,
                self.ctx.compute_stream,
                valid_toks,
                new_cap,
                self.qsa_kv_int8,
            )?;
            self.ctx.sync_compute()?;
        }

        self.d_qsa_scores = DeviceBuf::alloc_zeroed(&self.ctx, new_blocks * 4)?;
        self.d_qsa_mask = DeviceBuf::alloc_zeroed(&self.ctx, new_blocks * 4)?;
        if let Some(bb) = &mut self.batch_bufs {
            if bb.mask_stride < new_blocks {
                bb.d_b_qsa_scores =
                    DeviceBuf::alloc_zeroed(&self.ctx, Q38_MAX_BATCH * new_blocks * 4)?;
                bb.d_b_qsa_mask =
                    DeviceBuf::alloc_zeroed(&self.ctx, Q38_MAX_BATCH * new_blocks.max(512) * 4)?;
                bb.mask_stride = new_blocks;
            }
        }
        self.kv_cap = new_cap;
        if self.active_slot_1713 == 0 && self.multislot_ptrs_1713.is_some() {
            self.rebuild_multislot_ptr_table_1713()?;
        }

        if self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && !self.hybrid_decode_b1_enabled()
        {
            // Re-capture graphs against the new KV cache pointers WITHOUT resetting live `host_pos`/states!
            let saved_pos = self.host_pos;
            let saved_p1 = self.ple_prev1;
            let saved_p2 = self.ple_prev2;
            self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, true, false)
            })?);
            self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, false, false)
            })?);
            self.host_pos = saved_pos;
            self.ple_prev1 = saved_p1;
            self.ple_prev2 = saved_p2;
        }
        Ok(())
    }

    /// Apply a packed `uint32_t` grammar allow-bitset (`~31 KB`, 32x smaller than `f32[Q38_VOCAB]`)
    /// directly onto `d_logits` on GPU (`0-ULP` for allowed tokens, `-inf` for disallowed, `#454`).
    pub fn apply_grammar_bitset(&self, bitset: &crate::grammar::AllowBitset) -> Result<(), String> {
        let Some(f_mask) = self.fns.apply_bitset_mask_f32 else {
            return Err("q38_apply_bitset_mask_f32 kernel not present in CUDA module".into());
        };
        let words = bitset.as_u32_slice();
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let d_bits = DeviceBuf::from_host_bytes(&self.ctx, bytes)?;
        let mut p_logits = self.d_logits.ptr;
        let mut p_bits = d_bits.ptr;
        let mut v_sz = bitset.n_vocab().min(Q38_VOCAB) as i32;
        let mut args = kargs![p_logits, p_bits, v_sz];
        let gx = (v_sz as u32).div_ceil(256);
        self.launch_kern(
            self.ctx.compute_stream,
            f_mask,
            (gx, 1),
            256,
            &mut args,
            "q38_apply_bitset_mask_f32",
        )?;
        self.ctx.sync_compute()
    }

    /// Attach chat-role [`crate::basin_kv::RoleSpan`]s for `AuthorityKV` (`#697`).
    /// Strict `0-ULP` no-op when `BasinKV` (`--sparse-kv`) is disabled.
    pub fn set_basin_kv_authority_spans(&mut self, spans: &[crate::basin_kv::RoleSpan]) {
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().set_authority_spans(spans);
        }
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;
        if let Some(sc) = self.flist_scratch.borrow().as_ref() {
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamSynchronize)(sc.aux_stream),
                    "sync(flist_aux_stream)",
                )?;
            }
        }
        if let Some(eg) = &mut self.engram_gpu {
            eg.sync_ple_stream()?;
            eg.batch_seq = 0;
        }
        let prev_pos = self.host_pos;
        if self.ssm_parity != 0 {
            self.swap_gdn_states_with_alt();
        }
        self.host_pos = 0;
        self.logits_dirty.set(false);
        self.ple_prev2 = Q38_PLE_EOS_ID;
        self.ple_prev1 = Q38_PLE_EOS_ID;
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().reset();
        }
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(self.d_pos.ptr, 0, self.d_pos.byte_len, stream),
                "zero(d_pos)",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(
                    self.d_global_pos.ptr,
                    0,
                    self.d_global_pos.byte_len,
                    stream,
                ),
                "zero(d_global_pos)",
            )?;
            for l in &self.layers {
                if let Some(ple) = &l.ple {
                    check_cu(
                        (self.ctx.api.cuMemsetD8Async)(
                            ple.hist9.ptr,
                            0,
                            ple.hist9.byte_len,
                            stream,
                        ),
                        "zero(ple.hist9)",
                    )?;
                }
                if let AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } = &l.attn
                {
                    check_cu(
                        (self.ctx.api.cuMemsetD8Async)(
                            conv_hist3.ptr,
                            0,
                            conv_hist3.byte_len,
                            stream,
                        ),
                        "zero(gdn.conv_hist3)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemsetD8Async)(
                            state_f32.ptr,
                            0,
                            state_f32.byte_len,
                            stream,
                        ),
                        "zero(gdn.state_f32)",
                    )?;
                } else if prev_pos > 0 {
                    if let AttentionBranchGpu::Qsa {
                        idx_raw_k_cache,
                        idx_block_k_cache,
                        ..
                    } = &l.attn
                    {
                        let r_bytes = ((prev_pos + 16) * 128 * 4).min(idx_raw_k_cache.byte_len);
                        let b_bytes =
                            (((prev_pos + 16) / 4 + 4) * 128 * 4).min(idx_block_k_cache.byte_len);
                        check_cu(
                            (self.ctx.api.cuMemsetD8Async)(idx_raw_k_cache.ptr, 0, r_bytes, stream),
                            "zero(qsa.idx_raw_k)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemsetD8Async)(
                                idx_block_k_cache.ptr,
                                0,
                                b_bytes,
                                stream,
                            ),
                            "zero(qsa.idx_block_k)",
                        )?;
                    }
                }
            }
        }
        if let Some(ref adapter) = self.loop_adapter {
            adapter.reset_states(&self.ctx)?;
            if prev_pos > 0 {
                unsafe {
                    for p1q in adapter.pass1_qsa.iter().flatten() {
                        let r_bytes = ((prev_pos + 16) * 128 * 4).min(p1q.idx_raw_k_cache.byte_len);
                        let b_bytes = (((prev_pos + 16) / 4 + 4) * 128 * 4)
                            .min(p1q.idx_block_k_cache.byte_len);
                        check_cu(
                            (self.ctx.api.cuMemsetD8Async)(
                                p1q.idx_raw_k_cache.ptr,
                                0,
                                r_bytes,
                                stream,
                            ),
                            "zero(pass1_qsa.idx_raw_k)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemsetD8Async)(
                                p1q.idx_block_k_cache.ptr,
                                0,
                                b_bytes,
                                stream,
                            ),
                            "zero(pass1_qsa.idx_block_k)",
                        )?;
                    }
                }
            }
        }
        self.ctx.sync_compute()
    }

    #[inline]
    pub fn loop_active(&self) -> bool {
        self.loop_adapter
            .as_ref()
            .is_some_and(|a| a.active_passes >= 2)
    }

    pub fn loop_adapter_info(
        &self,
    ) -> Option<(&str, crate::loop_adapter::q38::LoopPassesMode, u32)> {
        self.loop_adapter
            .as_ref()
            .map(|a| (a.sha256.as_str(), a.mode, a.active_passes))
    }

    /// Dynamically switch active loop passes (`1` = 0-ULP bypass, `2` = 64-layer looped).
    /// Re-captures CUDA Graphs if the active pass count changes.
    pub fn set_loop_passes(&mut self, passes: u32) -> Result<(), String> {
        let clamped = if passes >= 2 { 2 } else { 1 };
        let changed = match self.loop_adapter.as_mut() {
            Some(a) => {
                if a.active_passes == clamped {
                    false
                } else {
                    a.active_passes = clamped;
                    true
                }
            }
            None => false,
        };
        if changed {
            self.ctx.bind_current()?;
            self.ctx.sync_compute()?;
            self.decode_graph = None;
            self.prefill_graph = None;
            self.verify_graphs = core::array::from_fn(|_| None);
            self.verify_graphs_p1 = core::array::from_fn(|_| None);
            if self.enable_cuda_graph && self.basin_kv.is_none() {
                let saved_pos = self.host_pos;
                let saved_p1 = self.ple_prev1;
                let saved_p2 = self.ple_prev2;
                self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.enqueue_all_48_layers(stream, true, false)
                })?);
                self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.enqueue_all_48_layers(stream, false, false)
                })?);
                self.host_pos = saved_pos;
                self.ple_prev1 = saved_p1;
                self.ple_prev2 = saved_p2;
            }
        }
        Ok(())
    }

    /// Resolve `--loop-passes 1|2|auto` for the current request's thinking mode.
    pub fn set_loop_passes_for_thinking(&mut self, thinking_enabled: bool) -> Result<(), String> {
        let Some(mode) = self.loop_adapter.as_ref().map(|a| a.mode) else {
            return Ok(());
        };
        let target = mode.resolve(thinking_enabled);
        self.set_loop_passes(target)
    }

    pub(crate) fn ensure_loop_scratch(&mut self, rows: usize) -> Result<(), String> {
        let needs_grow = self
            .loop_adapter
            .as_ref()
            .is_some_and(|a| a.active_passes >= 2 && rows > a.scratch_rows);
        if !needs_grow {
            return Ok(());
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);
        if let Some(ref mut adapter) = self.loop_adapter {
            adapter.ensure_scratch(&self.ctx, rows)?;
        }
        Ok(())
    }

    pub(crate) fn launch_loop_workspace_entry(
        &self,
        stream: CUstream,
        b_count: usize,
        hc_out: CUdeviceptr,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or("loop adapter not loaded")?;
        let b_u32 = b_count as u32;
        let mut anchor = adapter.d_anchor.ptr;
        let mut m_prev = adapter.d_m_prev.ptr;
        let mut norm_s = adapter.entry.norm_s.ptr;
        let mut norm_a = adapter.entry.norm_a.ptr;
        let mut cat = adapter.d_cat.ptr;
        let mut s_hat = adapter.d_s_hat.ptr;
        let mut p_norm = kargs![anchor, m_prev, norm_s, norm_a, cat, s_hat];
        self.launch_kern(
            stream,
            f.grouped_rmsnorm_entry,
            (4, b_u32),
            256,
            &mut p_norm,
            "q38_loop_grouped_rmsnorm_entry_f32",
        )?;

        let mut entry_a = adapter.entry.entry_a.ptr;
        let mut mid = adapter.d_mid128.ptr;
        let mut in_dim: i32 = (Q38_HC_D * 2) as i32;
        let mut in_stride: i32 = (Q38_HC_D * 2) as i32;
        let mut rank: i32 = crate::loop_adapter::q38::Q38_LOOP_ENTRY_RANK as i32;
        let mut p_a = kargs![cat, entry_a, mid, in_dim, in_stride, rank];
        self.launch_kern(
            stream,
            f.lowrank_a,
            (rank as u32, b_u32),
            256,
            &mut p_a,
            "q38_loop_entry_a_f32",
        )?;

        let mut entry_b = adapter.entry.entry_b.ptr;
        let mut gs_eff = adapter.entry.gs_eff.ptr;
        let mut gm_eff = adapter.entry.gm_eff.ptr;
        let mut x_out = hc_out;
        let mut p_fin = kargs![anchor, s_hat, mid, entry_b, gs_eff, gm_eff, x_out];
        self.launch_kern(
            stream,
            f.entry_finalize,
            (40, b_u32),
            256,
            &mut p_fin,
            "q38_loop_entry_finalize_f32",
        )
    }

    pub(crate) fn launch_loop_mixer(
        &self,
        stream: CUstream,
        core_idx: usize,
        b_count: usize,
        hc_io: CUdeviceptr,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or("loop adapter not loaded")?;
        let mx = &adapter.mixers[core_idx];
        let b_u32 = b_count as u32;

        let mut m_prev = adapter.d_m_prev.ptr;
        let mut norm_w = mx.norm_w.ptr;
        let mut u_out = adapter.d_u.ptr;
        let mut p_norm = kargs![m_prev, norm_w, u_out];
        self.launch_kern(
            stream,
            f.grouped_rmsnorm,
            (4, b_u32),
            256,
            &mut p_norm,
            "q38_loop_grouped_rmsnorm_f32",
        )?;

        let mut mix_a = mx.mix_a.ptr;
        let mut mid = adapter.d_mid128.ptr;
        let mut in_dim: i32 = Q38_HC_D as i32;
        let mut in_stride: i32 = Q38_HC_D as i32;
        let mut rank: i32 = crate::loop_adapter::q38::Q38_LOOP_ENTRY_RANK as i32;
        let mut p_a = kargs![u_out, mix_a, mid, in_dim, in_stride, rank];
        self.launch_kern(
            stream,
            f.lowrank_a,
            (rank as u32, b_u32),
            256,
            &mut p_a,
            "q38_loop_mix_a_f32",
        )?;

        let mut x_io = hc_io;
        let mut mix_b = mx.mix_b.ptr;
        let mut dk_eff = mx.dk_eff.ptr;
        let mut g_eff = mx.g_eff.ptr;
        let mut p_fin = kargs![x_io, mid, mix_b, dk_eff, g_eff];
        self.launch_kern(
            stream,
            f.mixer_finalize,
            (40, b_u32),
            256,
            &mut p_fin,
            "q38_loop_mixer_finalize_f32",
        )
    }
}
