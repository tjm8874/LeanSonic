//! Shared Looped SWA + GQA + Routed MoE GPU model loader, VRAM admission, and tier placement.

use super::*;

impl Inkling2GpuEngine {
    // Share the loader across callers passing different path types.
    pub fn load_model_path_with_cuda(
        model_dir: &Path,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
        prompt_limit: usize,
        ink2_cuda_src: &str,
        df2_cuda_src: &str,
    ) -> Result<Self, String> {
        let spec_k = spec_k.min(MAX_SPEC_TOKENS - 1);
        let user_reserve = match std::env::var("LEANSONIC_VRAM_RESERVE_MIB") {
            Ok(raw) => raw
                .parse::<usize>()
                .ok()
                .and_then(|mib| mib.checked_mul(1024 * 1024))
                .ok_or("LEANSONIC_VRAM_RESERVE_MIB must be a nonnegative whole number of MiB that fits in bytes")?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(e) => return Err(e.to_string()),
        };
        let t_load = Instant::now();
        let ctx = CudaContextHandle::init(0)?;
        ctx.bind_current()?;
        // `LEANSONIC_ATTN_SPLIT=G` (`1..=64`) enables Split-KV + GQA-grouped attention across
        // BOTH Solo Decode (`B=1`) and `DSpark` Verify / Prefill (`B>=1`) for `0-ULP` spec parity!
        let attn_split_explicit = std::env::var("LEANSONIC_ATTN_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let use_moe_dp4a = std::env::var("LEANSONIC_MOE_DP4A")
            .map(|v| v != "0")
            .unwrap_or(true);
        let use_tc_prefill = std::env::var("LEANSONIC_TC_PREFILL")
            .map(|v| v != "0")
            .unwrap_or(true);
        let env_flag = |k: &str| std::env::var(k).map(|v| v != "0").unwrap_or(use_tc_prefill);
        let tc_q8 = env_flag("LEANSONIC_TC_Q8");
        let tc_attn = env_flag("LEANSONIC_TC_ATTN");
        let tc_nvfp4 = env_flag("LEANSONIC_TC_NVFP4");
        let tc_mxfp8 = env_flag("LEANSONIC_TC_MXFP8");
        let tc_bf16 = env_flag("LEANSONIC_TC_BF16");
        let par_conv = env_flag("LEANSONIC_PAR_CONV");

        let module_image = if let Ok(cubin_path) = std::env::var("LEANSONIC_CUBIN_PATH") {
            std::fs::read(&cubin_path).map_err(|e| format!("read {cubin_path}: {e}"))?
        } else {
            compile_cuda_to_ptx_nvrtc(ink2_cuda_src, "compute_120")?
        };

        let pack_gpu_scales = match std::env::var("LEANSONIC_GPU_SCALES").as_deref() {
            Ok("packed") | Err(std::env::VarError::NotPresent) => true,
            Ok("raw") => false,
            _ => return Err("LEANSONIC_GPU_SCALES must be raw or packed".into()),
        };

        let orig_model_dir = model_dir;
        let (_, total_vram_for_pack) = ctx.mem_info()?;
        let pack_mode = std::env::var("LEANSONIC_PACK").unwrap_or_else(|_| "auto".into());
        let resolved_model_dir =
            resolve_pack_weights_dir_with_mode(orig_model_dir, total_vram_for_pack, &pack_mode)?;
        if resolved_model_dir != orig_model_dir {
            eprintln!(
                "[LeanSonic Pack] Selected {} pack: {} (GPU VRAM: {:.2} GiB)",
                if total_vram_for_pack < (24usize << 30) || pack_mode == "16g" {
                    "16g"
                } else {
                    "32g"
                },
                resolved_model_dir.display(),
                total_vram_for_pack as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        let model_dir = resolved_model_dir.as_path();
        let st_path = model_dir.join("model-00001-of-00001.safetensors");
        let st = MappedSafeTensors::open(&st_path)
            .map_err(|e| format!("open {}: {e}", st_path.display()))?;

        let auto_mxfp8_u4 = (NVFP4_LAYERS..N_LAYER).all(|il| {
            ["w13_weight", "w2_weight"].into_iter().all(|w| {
                let pfx = format!("model.llm.layers.{il}.mlp.experts.{w}");
                match (
                    st.get(&format!("{pfx}.rans_v1")),
                    st.get(&format!("{pfx}.mxscale_codes_v1")),
                ) {
                    (Some(t), None) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                        mxfp8_rans_fits_u4_codebook(t.data)
                    }
                    (None, Some(t)) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                        mxfp8_mxscale_fits_u4_codebook(t.data)
                    }
                    _ => false,
                }
            })
        });
        let (device_u4, u4_was_auto) = match std::env::var("LEANSONIC_MXFP8_DEVICE_U4").as_deref() {
            Ok("1") => (true, false),
            Ok("0") => (false, false),
            Ok("auto") | Err(std::env::VarError::NotPresent) => (auto_mxfp8_u4, auto_mxfp8_u4),
            _ => (false, false),
        };
        let direct_all = device_u4
            && match std::env::var("LEANSONIC_MXFP8_DIRECT_ALL").as_deref() {
                Ok("1") | Ok("auto") => true,
                Ok("0") => false,
                Err(std::env::VarError::NotPresent) => u4_was_auto,
                _ => false,
            };
        let direct_device_tc = direct_all
            || (device_u4 && std::env::var("LEANSONIC_MXFP8_LOOKUP_PREFILL").as_deref() == Ok("1"));
        let fns = Self::load_module_functions(
            &ctx,
            &module_image,
            pack_gpu_scales,
            direct_device_tc,
            direct_all,
        )?;
        let has_split_attn = fns.gqa_attn_split.is_some() && fns.gqa_attn_combine.is_some();
        let attn_split_g = match attn_split_explicit {
            Some(g) => {
                if g > 0 && !has_split_attn {
                    return Err(
                        "LEANSONIC_ATTN_SPLIT>0 requested, but loaded cubin lacks ink2_gqa_attn_split/combine"
                            .into(),
                    );
                }
                g.min(64)
            }
            None => {
                if has_split_attn {
                    16
                } else {
                    0
                }
            }
        };
        // Decode-style rows per pass: DSpark verify, or a multi-sequence round (#107).
        let multi_seq = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| n > 1);
        // Long contexts want more splits for the single decode row than prefill chunks do
        // (prefill already has `b_len` rows of parallelism). At short single-sequence contexts
        // (`max_ctx <= 4096`), unsplit `gqa_rel_sink_attn_q8_decode` (`G = 0`) eliminates all 48
        // `gqa_attn_combine_q8_dyn` launches and `part_o` round-trips while keeping `spec 0 == spec K`.
        let default_dec_split = if !multi_seq && max_ctx <= 4096 {
            0
        } else {
            attn_split_g
        };
        let attn_split_g_decode = if attn_split_g > 0 {
            std::env::var("LEANSONIC_ATTN_SPLIT_DECODE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_dec_split)
                .min(64)
        } else {
            0
        };
        // `G = 26` (`8 * 26 = 208` CTAs for Solo `B=1` at `3 CTAs/SM`; `16 * 26 = 416` CTAs for
        // Shared-KV Verify `B=8` at `2 CTAs/SM`) aligns wave counts across 36/70/84/110-SM
        // Blackwell SKUs without straggler tail waves at ultra-long contexts (`max_ctx > 49152`,
        // where global KV exceeds `2 * L2`), while keeping `G = 32` for `16K..48K` (`0-ULP`
        // `spec 0 == spec K` preserved in every regime).
        let default_global_dec_split = if max_ctx > 49152 {
            attn_split_g_decode.max(26)
        } else if max_ctx > 16384 {
            attn_split_g_decode.max(32)
        } else {
            attn_split_g_decode
        };
        let attn_split_g_decode_global = if attn_split_g > 0 {
            std::env::var("LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_global_dec_split)
                .min(64)
        } else {
            0
        };
        let dec_split_max = attn_split_g_decode.max(attn_split_g_decode_global).max(32);
        let dec_rows = if multi_seq {
            MAX_MS_ROWS.max(MAX_SPEC_TOKENS)
        } else {
            MAX_SPEC_TOKENS
        };

        let rank = st.get("model.llm.embed.weight.rank_v1");
        let is_rank = rank.is_some();
        let embed = match (
            st.get("model.llm.embed.weight"),
            st.get("model.llm.embed.weight.prefix_v1"),
            rank,
        ) {
            (Some(raw), None, None)
                if raw.dtype == "BF16"
                    && raw.shape == [PADDED_VOCAB, D]
                    && raw.data.len() == PADDED_VOCAB * D * 2 =>
            {
                PinnedHostBuf::from_bytes(&ctx, raw.data)?
            }
            (None, Some(packed), None) | (None, None, Some(packed))
                if packed.dtype == "U8" && packed.shape == [packed.data.len()] =>
            {
                let buf = PinnedHostBuf::alloc_uninit(&ctx, PADDED_VOCAB * D * 2)?;
                // This allocation is exclusively owned until all tiles decode.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        buf.host_ptr.cast::<std::mem::MaybeUninit<u8>>(),
                        buf.byte_len,
                    )
                };
                if is_rank {
                    crate::quant_planes::embedding_q8::unpack_rank_embedding(packed.data, dst)?;
                } else {
                    crate::quant_planes::embedding_q8::unpack_embedding(packed.data, dst)?;
                }
                buf
            }
            _ => return Err("invalid or ambiguous Inkling input embedding".into()),
        };
        let embed = TierBuf::HostPinned(embed);
        st.discard_resident_pages();
        let embed_norm = DeviceBuf::from_host_bytes(
            &ctx,
            st.require("model.llm.embed_norm.weight", "BF16", &[D]).data,
        )?;
        let final_norm_t = st.require("model.llm.norm.weight", "BF16", &[D]);
        let final_norm_hint: Vec<f32> = final_norm_t
            .as_u16_slice()
            .iter()
            .map(|&b| bf16_to_f32(b))
            .collect();
        let final_norm = DeviceBuf::from_host_bytes(&ctx, final_norm_t.data)?;
        let unembed_q8 = load_output_head(&ctx, &st)?;
        let output_query = DeviceBuf::from_host_bytes(
            &ctx,
            st.require("model.llm.attn_res.output_query", "F32", &[D])
                .data,
        )?;

        // Three prior FP32 samples per channel for each of the four convolutions.
        let kv_history_bytes = 3 * N_KV * HD * size_of::<f32>();
        let residual_history_bytes = 3 * D * size_of::<f32>();
        let slot_history_bytes = 2 * kv_history_bytes + 2 * residual_history_bytes;
        // `LEANSONIC_SEQS=C` keeps per-sequence state (KV, rings, conv histories) for C
        // independent sequences (#12 / #107 multi-sequence decode). Default 1 is unchanged.
        let n_seqs = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1);
        let seq_hist_bytes = N_SLOT * slot_history_bytes;
        let conv_history = DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_hist_bytes)?;
        // `LEANSONIC_KV=int8` stores Full-attention (global) KV as int8 + per-(row, head) FP32
        // absmax scales (#14). Default FP16 is unchanged bit-for-bit.
        // `LEANSONIC_KV=int8-all` also stores the sliding-window rings as INT8 (same kernels:
        // each slot picks the INT8 path from its own scale buffers).
        // #80: on 16 GB cards a long context's FP16 global KV (up to ~2 GiB at 128K) pushes
        // expert layers out of VRAM, so with `LEANSONIC_KV` unset and `max_ctx > 8,192` they
        // start with INT8 global KV. Standard contexts keep FP16 (bit-identical on all GPUs).
        let (free_vram_at_load, total_vram_at_load) = ctx.mem_info()?;
        let is_flist_model =
            FlistExpertMatrixGpu::exists_in(&st, "model.llm.layers.0.mlp.experts.w13_weight");
        let kv_env = std::env::var("LEANSONIC_KV").ok();
        let kv_auto = kv_env.is_none()
            && total_vram_at_load <= AUTO_INT8_KV_MAX_VRAM
            && max_ctx > AUTO_INT8_KV_MIN_CTX;
        let basin_cfg = crate::basin_kv::BasinKvConfig::from_env_ink2();
        let use_basin_kv = basin_cfg.enabled && max_ctx > basin_cfg.working_set;
        let bkv_merge_cfg = if use_basin_kv {
            None
        } else {
            bounded_kv::resolve_ink2_bounded_kv(max_ctx)?
        };
        let use_bounded_kv = bkv_merge_cfg.is_some();
        let global_kv_cap = if use_basin_kv {
            basin_cfg.working_set + 2048
        } else if let Some((_, cap)) = bkv_merge_cfg {
            cap
        } else {
            max_ctx
        };
        // #107: C sequences keep C copies of every KV cache and ring. When their FP16 bytes
        // would not fit next to the resident model (~17.5 GiB with workspaces), store all
        // layers as INT8 instead (e.g. PRO 4500: C = 64 x ctx 4096 needs ~19.8 GiB in FP16).
        let ms_fp16_kv_bytes = n_seqs
            * (8 * global_kv_cap + (N_SLOT - 8) * max_ctx.min(EXTENT + EXPERT_PAGE))
            * N_KV
            * HD
            * 2
            * 2;
        let kv_auto_ms = kv_env.is_none()
            && n_seqs > 1
            && ms_fp16_kv_bytes + (17_920usize << 20) > free_vram_at_load;
        let kv_mode = if kv_auto_ms {
            "int8-all".to_string()
        } else if kv_auto {
            "int8".to_string()
        } else {
            kv_env.unwrap_or_default().to_ascii_lowercase()
        };
        let kv_int8 = kv_mode == "int8" || kv_mode == "int8-all";
        let kv_int8_swa = kv_mode == "int8-all";

        // Lean 4 Unified VRAM Admission (#464): pre-flight check against actual measured
        // `free_vram_at_load` (including OS/display reservations) to decide `unembed_q8` tier
        // and fail closed cleanly before any CUDA OOM on impossible `(n_seqs, max_ctx)` configs.
        let sample_layer_bytes = if is_flist_model {
            FlistExpertMatrixGpu::byte_len(&st, "model.llm.layers.0.mlp.experts.w13_weight")
                .unwrap_or(0)
                .saturating_add(
                    FlistExpertMatrixGpu::byte_len(&st, "model.llm.layers.0.mlp.experts.w2_weight")
                        .unwrap_or(0),
                )
        } else {
            560 * 1024 * 1024
        };
        let admission_kv_mode = if use_basin_kv || use_bounded_kv {
            crate::vram_admission::KvMode::BasinKv
        } else if kv_int8 {
            crate::vram_admission::KvMode::DenseInt8
        } else {
            crate::vram_admission::KvMode::DenseFp16
        };
        let admission_fp = crate::vram_admission::ModelFootprint {
            fixed_weights_bytes: 2_600 * 1024 * 1024,
            expert_layers: N_LAYER,
            bytes_per_expert_layer: sample_layer_bytes,
            unembed_bytes: 467 * 1024 * 1024,
            cert_head_proxy_bytes: 257 * 1024 * 1024,
            kv_bytes_per_token_fp16: 8 * N_KV * HD * 4,
            kv_bytes_per_token_int8: 8 * N_KV * HD * 2,
            kv_bytes_per_token_nvfp4: 0,
            basin_kv_bytes_per_seq: 128 * 1024 * 1024,
            peak_scratch_bytes: 256 * 1024 * 1024,
            reserve_bytes: 128 * 1024 * 1024,
            is_flist: is_flist_model,
        };
        let vram_admission_plan = match crate::vram_admission::solve_vram_plan(
            free_vram_at_load,
            &admission_fp,
            max_ctx,
            n_seqs,
            admission_kv_mode,
        ) {
            crate::vram_admission::AdmissionResult::Admitted(plan) => plan,
            crate::vram_admission::AdmissionResult::Rejected {
                min_required_bytes,
                free_vram_bytes,
            } => {
                return Err(format!(
                    "VRAM admission rejected (#464): free={:.2} GiB < required_min={:.2} GiB (n_seqs={n_seqs}, max_ctx={max_ctx}, kv={kv_mode}); reduce --slots/--ctx or enable --sparse-kv",
                    free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    min_required_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ));
            }
            crate::vram_admission::AdmissionResult::UnsupportedKvMode(mode) => {
                return Err(format!(
                    "VRAM admission rejected (#539): unsupported KV mode {mode:?} (n_seqs={n_seqs}, max_ctx={max_ctx})"
                ));
            }
        };
        let mut slots = Vec::with_capacity(N_SLOT);
        for s_idx in 0..N_SLOT {
            let hist_k = conv_history.ptr + (s_idx * slot_history_bytes) as u64;
            let hist_v = hist_k + kv_history_bytes as u64;
            let hist_attn = hist_v + kv_history_bytes as u64;
            let hist_mlp = hist_attn + residual_history_bytes as u64;
            let il = if s_idx < N_LAYER {
                s_idx
            } else {
                6 + ((s_idx - N_LAYER) % 12)
            };
            let is_global = GLOBAL_LAYERS.contains(&il);
            // A short context ends before the ring wraps. For longer contexts the
            // extra batch protects earlier rows while a whole chunk writes its KV.
            // With opt-in BasinKV (`--sparse-kv`), Global slots stay bounded at O(1)
            // `W + 2048` tokens (fixed 128 MiB across all 8 Global slots for 72K-256K+).
            let kv_cap = if is_global {
                if use_basin_kv {
                    basin_cfg.working_set + 2048
                } else if let Some((_, cap)) = bkv_merge_cfg {
                    cap
                } else {
                    max_ctx
                }
            } else {
                max_ctx.min(EXTENT + EXPERT_PAGE)
            };
            // Opt-in INT8 KV (`1 + 4/128` B/value vs `2`): Full-attention layers, and with
            // `int8-all` the sliding-window rings too. BasinKV keeps its tiny O(1) GPU working
            // set in FP16 while offloading historical blocks to Host RAM in INT8 / WHT-INT4.
            let int8 = if is_global && use_basin_kv {
                false
            } else {
                kv_int8 && (is_global || kv_int8_swa)
            };
            let kv_bytes_per_value = if int8 { 1 } else { 2 };
            let seq_kv_bytes = kv_cap * N_KV * HD * kv_bytes_per_value;
            let seq_scale_bytes = kv_cap * N_KV * 4;
            slots.push(SlotStateGpu {
                kv_cap,
                is_global,
                k_cache: DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_kv_bytes)?,
                v_cache: DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_kv_bytes)?,
                k_scale: if int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_scale_bytes)?)
                } else {
                    None
                },
                v_scale: if int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_scale_bytes)?)
                } else {
                    None
                },
                hist_k,
                hist_v,
                hist_attn,
                hist_mlp,
                seq_kv_bytes: seq_kv_bytes as u64,
                seq_scale_bytes: seq_scale_bytes as u64,
                seq_hist_bytes: seq_hist_bytes as u64,
            });
        }

        // One `[N_SLOT, 4]` pointer table per sequence.
        let mut hist_ptr_bytes = Vec::with_capacity(n_seqs * N_SLOT * 4 * 8);
        for q in 0..n_seqs {
            for s in &slots {
                for p in [
                    s.hist_k_at(q),
                    s.hist_v_at(q),
                    s.hist_attn_at(q),
                    s.hist_mlp_at(q),
                ] {
                    hist_ptr_bytes.extend_from_slice(&p.to_le_bytes());
                }
            }
        }
        let d_conv_hist_ptrs = DeviceBuf::from_host_bytes(&ctx, &hist_ptr_bytes)?;
        let d_conv_seq = if spec_k > 0 {
            DeviceBuf::alloc_zeroed(&ctx, N_SLOT * CONV_SEQ_SLOT_FLOATS * 4)?
        } else {
            DeviceBuf::alloc_zeroed(&ctx, 4)?
        };

        // Load the optional drafter before budgeting memory for tiered expert weights.
        let mtp_path = if model_dir.join("mtp.safetensors").exists() {
            model_dir.join("mtp.safetensors")
        } else {
            orig_model_dir.join("mtp.safetensors")
        };
        // Drafter choice (#103 / #177 / #204): `LEANSONIC_DRAFTER=auto` (default) prefers DFlash 2
        // when its checkpoint is found for engines of up to `DF2_MAX_SEQS` sequences; multi-seq
        // engines (`2 <= LEANSONIC_SEQS <= DF2_MAX_SEQS`) load both DFlash 2 and DSpark and pick
        // per sequence online (`DraftSel`), while 16 GB spilled runs release optional neural
        // drafters below if they would evict target expert layers to PCIe. `dflash2` / `dspark`
        // force the respective neural drafter, and `suffix` forces zero-VRAM context-copy drafting.
        let drafter_choice = std::env::var("LEANSONIC_DRAFTER").unwrap_or_else(|_| "auto".into());
        if !matches!(
            drafter_choice.as_str(),
            "auto" | "dflash2" | "dspark" | "suffix"
        ) {
            return Err(format!(
                "LEANSONIC_DRAFTER must be auto, dflash2, dspark or suffix, got {drafter_choice}"
            ));
        }
        let df2_cap = df2_auto_max_seqs(total_vram_at_load);
        let df2_path = if spec_k > 0
            && !matches!(drafter_choice.as_str(), "dspark" | "suffix")
            && n_seqs <= df2_cap
        {
            find_dflash2(model_dir).or_else(|| find_dflash2(orig_model_dir))
        } else {
            None
        };
        if spec_k > 0 && df2_path.is_none() {
            if drafter_choice == "dflash2" {
                return Err(if n_seqs > df2_cap {
                    format!("LEANSONIC_DRAFTER=dflash2 drafts engines of at most {df2_cap} sequences on this VRAM tier (LEANSONIC_SEQS={n_seqs})")
                } else {
                    "LEANSONIC_DRAFTER=dflash2 but no DFlash 2 checkpoint was found (set LEANSONIC_DFLASH2_DIR=/path/to/Inkling-2-Mini-DFlash2)".to_string()
                });
            } else if std::env::var_os("LEANSONIC_DFLASH2_DIR").is_some()
                || std::env::var_os("LEANSONIC_DFLASH2").is_some()
            {
                eprintln!(
                    "[DFlash2] warning: LEANSONIC_DFLASH2_DIR / LEANSONIC_DFLASH2 was set, but no DFlash 2 safetensors checkpoint was found"
                );
            }
        }
        // Multi-sequence engines (`2..=8`) with both checkpoints load both drafters and pick one
        // per sequence online (`DraftSel`): DFlash 2 wins on chat turns, DSpark on long raw-code
        // continuations. High-concurrency engines (`n_seqs > 8`, `C = 16..64`) run pure
        // `BatchDFlash2` (#317 Track 3) to preserve VRAM and eliminate dual-drafter overhead.
        let drafter = if spec_k > 0
            && drafter_choice != "suffix"
            && mtp_path.exists()
            && (df2_path.is_none() || (n_seqs > 1 && n_seqs <= 8 && drafter_choice == "auto"))
        {
            let mtp_fns = MtpKernelFns {
                rmsnorm_d_b: fns.rmsnorm_d_b,
                rmsnorm_quant_q8_64_b: fns.rmsnorm_quant_q8_64_b,
                quant_q8_64_b: fns.quant_q8_64_b,
                q8_dp4a_gemm_b: fns.q8_dp4a_gemm_b,
                q8_dp4a_gemm_b8_fast: fns.q8_dp4a_gemm_b8_fast,
                q8_dp4a_gemv: fns.q8_dp4a_gemv,
                q8_dp4a_gemm_ktiled: fns.q8_dp4a_gemm_ktiled,
                tapmix: fns.mtp_tapmix,
                copy_anchor: fns.mtp_copy_anchor,
                ctx_store: fns.mtp_ctx_store,
                init_draft: fns.mtp_init_draft,
                qk_norm_rope: fns.mtp_qk_norm_rope,
                attn: fns.mtp_attn,
                attn_split: fns.mtp_attn_split.zip(fns.mtp_attn_merge),
                add_inplace: fns.mtp_add_inplace,
                silu_mul: fns.mtp_silu_mul,
                concat_frnn: fns.mtp_concat_frnn,
                add_bias_rows: fns.mtp_add_bias_rows,
                markov_raw: fns.mtp_markov_raw,
                markov_step_q8: fns.mtp_markov_step_q8,
                fold_mv_q8: fns.mtp_fold_mv_q8,
                fold_fin: fns.mtp_fold_fin,
                pdl_all: pdl_all_enabled(&ctx, fns.pdl_all_marker),
            };
            Some(DsparkDrafterGpu::load_from_file(
                &ctx,
                mtp_fns,
                &mtp_path,
                &unembed_q8,
                max_ctx,
            )?)
        } else {
            None
        };
        let ch_policy = crate::certified_head::CertHeadPolicy::from_env();
        let cert_max_m = (MAX_SPEC_TOKENS + 1).min(crate::certified_head::CERT_HEAD_MAX_M);
        let want_early_cert_head = drafter.is_none()
            && (ch_policy == crate::certified_head::CertHeadPolicy::Tiered
                || (ch_policy == crate::certified_head::CertHeadPolicy::Auto
                    && vram_admission_plan.unembed_tier
                        == crate::vram_admission::UnembedTier::HostPinned));
        let dflash2 = match df2_path {
            Some(path) => {
                let m = load_dflash2_kernels_from_src(&ctx, df2_cuda_src)?;
                Some(Dflash2DrafterGpu::load_from_file_with_cert_proxy_1711(
                    &ctx,
                    Dflash2KernelFns {
                        pdl_all: pdl_all_enabled(&ctx, fns.pdl_all_marker),
                        q8_gemm_ktiled: fns.q8_dp4a_gemm_ktiled,
                        q8_gemm_b8_fast: fns.q8_dp4a_gemm_b8_fast,
                        m,
                    },
                    &path,
                    &unembed_q8,
                    n_seqs,
                    want_early_cert_head,
                )?)
            }
            None => None,
        };
        let mut unembed_q8 = TieredUnembedQ8::Vram(unembed_q8);
        let mut early_cert_head = None;
        if want_early_cert_head {
            early_cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
                &ctx,
                fns._module,
                crate::certified_head::CertHeadMode::Ink2PlanarQ8,
                unembed_q8.codes_ptr(),
                unembed_q8.scales64_ptr(),
                0,
                Some(&final_norm_hint),
                VOCAB,
                D,
                cert_max_m,
                30.0,
                0,
                32 << 20,
            )?;
            if early_cert_head.is_some() {
                unembed_q8.demote_to_host_pinned(&ctx)?;
                if std::env::var("LEANSONIC_CERT_HEAD_DEBUG").as_deref() == Ok("1") {
                    eprintln!(
                        "[CertHead] Demoted exact unembed_q8_64 (467.0 MiB) to Zero-Copy DEVICEMAP (-210.0 MiB net GDDR7)"
                    );
                }
            }
        }

        let cross_q = st
            .require("model.llm.middle_cycle_cross_pass_queries", "F32", &[24, D])
            .as_f32_slice();
        let cross_kvq = st
            .require(
                "model.llm.middle_cycle_cross_pass_kv_queries",
                "F32",
                &[24, D],
            )
            .as_f32_slice();

        let mut all_mq_bytes = Vec::with_capacity(12 * 4 * D * 4);
        for j in 0..12 {
            let rows = [
                &cross_q[2 * j * D..(2 * j + 1) * D],
                &cross_kvq[2 * j * D..(2 * j + 1) * D],
                &cross_kvq[(2 * j + 1) * D..(2 * j + 2) * D],
                &cross_q[(2 * j + 1) * D..(2 * j + 2) * D],
            ];
            for r in rows {
                for &f in r {
                    all_mq_bytes.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        let d_all_msg_queries = DeviceBuf::from_host_bytes(&ctx, &all_mq_bytes)?;

        // `LEANSONIC_ATTN_Q8_16=auto|1|0` (`#35` / `#235`): on `>= 24 GiB` GPUs (`32GB+` Precision-Max),
        // stores an auxiliary `W_q8_16` (`BF16` scales, `+0.50 GiB`) plane alongside `Q8_64` for dense BF16
        // attention matrices and executes `W_q8_16 x X_2term` (`Q8_16_2T`) on `B <= 8` Decode + Verify,
        // leaving Wide Tensor Core Prefill (`b_len > 8`), `multi_seq`, `kv_int8`, and `< 24 GiB` `16GB` packs untouched.
        let want_attn_q8_16 = match std::env::var("LEANSONIC_ATTN_Q8_16").as_deref() {
            Ok("1") => fns.has_attn_q8_16_2t() && !multi_seq && !kv_int8,
            Ok("0") => false,
            Ok("auto") | Err(std::env::VarError::NotPresent) => {
                fns.has_attn_q8_16_2t()
                    && !multi_seq
                    && !kv_int8
                    && total_vram_at_load >= (24usize << 30)
            }
            Ok(other) => {
                return Err(format!(
                    "LEANSONIC_ATTN_Q8_16 must be auto, 1 or 0, got {other}"
                ))
            }
            Err(e) => return Err(e.to_string()),
        };
        // Default `0x00FC_8FC8` (`14/24` layers: all `6` Global layers `{3,7,11,15,19,23}` +
        // LoopLM Core Block 1 `{6..11}` + Output Block 3 `{18..23}`, `+426 MiB`) hits 100-chunk
        // `mean_kld = 0.002989 <= 0.0030` (`p99 = 0.02965`, `top1 = 97.682%`) while preserving
        // `216 tok/s` (`PRO 5000`) / `166.4 tok/s` (`PRO 4500`) Solo Decode; `0x00FF_FFFF` selects all 24 layers.
        let attn_q8_16_mask: u32 = match std::env::var("LEANSONIC_ATTN_Q8_16_MASK") {
            Err(std::env::VarError::NotPresent) => 0x00FC_8FC8,
            Ok(s) => {
                let trimmed = s.trim();
                let parsed = if let Some(hex) = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                {
                    u32::from_str_radix(hex, 16)
                } else {
                    trimmed.parse::<u32>()
                };
                parsed.map_err(|_| format!("invalid LEANSONIC_ATTN_Q8_16_MASK: {s}"))? & 0x00FF_FFFF
            }
            Err(e) => return Err(e.to_string()),
        };

        let mut layers = Vec::with_capacity(N_LAYER);
        let mut expert_views = Vec::with_capacity(N_LAYER);
        let (free_before_flist, _) = ctx.mem_info()?;
        let mut flist_vram_ledger = crate::vram_admission::VramBudgetLedger::new(
            free_before_flist.saturating_sub(crate::vram_admission::DEFAULT_VRAM_RESERVE_BYTES),
        );
        for il in 0..N_LAYER {
            let global = GLOBAL_LAYERS.contains(&il);
            let layer_q16 = want_attn_q8_16 && ((attn_q8_16_mask >> il) & 1 != 0);
            let pfx = format!("model.llm.layers.{il}.");
            let in_core = (6..18).contains(&il);

            let attn_query = if il > 0 {
                let qname = format!("model.llm.attn_res.attn_queries.{}", il - 1);
                let shape: &[usize] = if global { &[3, D] } else { &[D] };
                Some(DeviceBuf::from_host_bytes(
                    &ctx,
                    st.require(&qname, "F32", shape).data,
                )?)
            } else {
                None
            };
            let mlp_query = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("model.llm.attn_res.mlp_queries.{il}"), "F32", &[D])
                    .data,
            )?;

            let norms_packed = if global {
                let nq = st
                    .require(&format!("{pfx}q_input_norm.weight"), "BF16", &[D])
                    .data;
                let nk = st
                    .require(&format!("{pfx}k_input_norm.weight"), "BF16", &[D])
                    .data;
                let nv = st
                    .require(&format!("{pfx}v_input_norm.weight"), "BF16", &[D])
                    .data;
                DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[nq, nk, nv]))?
            } else {
                let raw = st
                    .require(&format!("{pfx}attn_norm.weight"), "BF16", &[D])
                    .data;
                DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[raw, raw, raw]))?
            };

            let q = ("wq_du.weight", N_HEAD * HD);
            let r = ("wr_du.weight", N_REL * N_HEAD);
            let gate = ("gate_attn.weight", N_HEAD * HD);
            let sink = ("attn_sink_proj.weight", N_HEAD);
            let k = ("wk_dv.weight", N_KV * HD);
            let v = ("wv_dv.weight", N_KV * HD);
            let projection = |parts: &[(&str, usize)]| {
                load_attention_matrix(&ctx, &st, &pfx, parts, D, layer_q16)
            };
            let (wq_all_q8, wk_glob_q8, wv_glob_q8) = if global {
                (
                    projection(&[q, r, gate, sink])?,
                    Some(projection(&[k, ("k_sconv.weight_proj", 4 * N_KV)])?),
                    Some(projection(&[v, ("v_sconv.weight_proj", 4 * N_KV)])?),
                )
            } else {
                (projection(&[q, r, gate, sink, k, v])?, None, None)
            };
            let wo_q8 = load_attention_matrix(
                &ctx,
                &st,
                &pfx,
                &[("wo_ud.weight", D)],
                N_HEAD * HD,
                layer_q16,
            )?;

            let q_clip = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("{pfx}attn.q_l2_clip.scale"), "BF16", &[N_HEAD, HD])
                    .data,
            )?;
            let rel_clip = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(
                    &format!("{pfx}attn.rel_l2_clip.scale"),
                    "BF16",
                    &[N_HEAD, N_REL],
                )
                .data,
            )?;
            let rel_proj = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(
                    &format!("{pfx}attn.rel_logits_proj.proj"),
                    "BF16",
                    &[N_REL, EXTENT],
                )
                .data,
            )?;

            let conv_to_f32_bytes = |name: &str, ch: usize| -> Vec<u8> {
                let tv = st
                    .get(name)
                    .unwrap_or_else(|| panic!("missing required tensor `{name}`"));
                assert_eq!(tv.shape, [ch, 1, 4], "tensor `{name}` shape mismatch");
                if tv.dtype == "F32" {
                    tv.data.to_vec()
                } else {
                    assert_eq!(tv.dtype, "BF16", "tensor `{name}` dtype mismatch");
                    let u16s = tv.as_u16_slice();
                    let mut out = Vec::with_capacity(ch * 16);
                    for &u in u16s {
                        out.extend_from_slice(&bf16_to_f32(u).to_le_bytes());
                    }
                    out
                }
            };
            let static_conv_to_f32_bytes = |name: &str, ch: usize| -> Vec<u8> {
                let tv = st
                    .get(name)
                    .unwrap_or_else(|| panic!("missing required tensor `{name}`"));
                assert_eq!(tv.shape, [4, ch], "tensor `{name}` shape mismatch");
                let mut out = Vec::with_capacity(ch * 16);
                if tv.dtype == "F32" {
                    for c in 0..ch {
                        for &lag in &[3usize, 2, 1, 0] {
                            let off = (lag * ch + c) * 4;
                            out.extend_from_slice(&tv.data[off..off + 4]);
                        }
                    }
                } else {
                    assert_eq!(tv.dtype, "BF16", "tensor `{name}` dtype mismatch");
                    let u16s = tv.as_u16_slice();
                    for c in 0..ch {
                        for &lag in &[3usize, 2, 1, 0] {
                            out.extend_from_slice(&bf16_to_f32(u16s[lag * ch + c]).to_le_bytes());
                        }
                    }
                }
                out
            };

            let (k_conv4, v_conv4) = if global {
                (
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &static_conv_to_f32_bytes(
                            &format!("{pfx}attn.k_sconv.static_w"),
                            N_KV * HD,
                        ),
                    )?,
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &static_conv_to_f32_bytes(
                            &format!("{pfx}attn.v_sconv.static_w"),
                            N_KV * HD,
                        ),
                    )?,
                )
            } else {
                (
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &conv_to_f32_bytes(&format!("{pfx}attn.k_sconv.weight"), N_KV * HD),
                    )?,
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &conv_to_f32_bytes(&format!("{pfx}attn.v_sconv.weight"), N_KV * HD),
                    )?,
                )
            };
            let attn_conv4 = DeviceBuf::from_host_bytes(
                &ctx,
                &conv_to_f32_bytes(&format!("{pfx}attn_sconv.weight"), D),
            )?;
            let mlp_conv4 = DeviceBuf::from_host_bytes(
                &ctx,
                &conv_to_f32_bytes(&format!("{pfx}mlp_sconv.weight"), D),
            )?;

            let mlp_norm = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("{pfx}mlp_norm.weight"), "BF16", &[D])
                    .data,
            )?;
            // Keep tiny router (`128 x 2304 = 576 KB`) in exact BF16 to prevent top-8 router tie flips!
            let router_w = DeviceBuf::from_host_bytes(
                &ctx,
                &read_bf16_weight(&st, &format!("{pfx}mlp.gate.weight"), &[N_EXP, D])?,
            )?;
            let router_bias = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("{pfx}mlp.gate.bias"), "F32", &[N_EXP])
                    .data,
            )?;

            let ctrl_slices = |cname: &str| {
                let prefix = format!("{pfx}controllers.{cname}.");
                Ok::<_, String>([
                    read_bf16_weight(&st, &format!("{prefix}down_weight"), &[RANK, 2 * D])?,
                    read_bf16_weight(&st, &format!("{prefix}gain_weight"), &[D, RANK])?,
                    read_bf16_weight(&st, &format!("{prefix}forget_weight"), &[D, RANK])?,
                ])
            };

            let (ctrl3, ctrl_mlp) = if in_core {
                let [da, ga, fa] = ctrl_slices("attn")?;
                let [dk, gk, fk] = ctrl_slices("k")?;
                let [dv, gv, fv] = ctrl_slices("v")?;
                let [dm, gm, fm] = ctrl_slices("mlp")?;
                (
                    Some(CtrlGpu {
                        down: DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[&da, &dk, &dv]))?,
                        gain: DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[&ga, &gk, &gv]))?,
                        forget: DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[&fa, &fk, &fv]))?,
                    }),
                    Some(CtrlGpu {
                        down: DeviceBuf::from_host_bytes(&ctx, &dm)?,
                        gain: DeviceBuf::from_host_bytes(&ctx, &gm)?,
                        forget: DeviceBuf::from_host_bytes(&ctx, &fm)?,
                    }),
                )
            } else {
                (None, None)
            };

            let msg_query = if in_core {
                let j = il - 6;
                let rows = [
                    &cross_q[2 * j * D..(2 * j + 1) * D],
                    &cross_kvq[2 * j * D..(2 * j + 1) * D],
                    &cross_kvq[(2 * j + 1) * D..(2 * j + 2) * D],
                    &cross_q[(2 * j + 1) * D..(2 * j + 2) * D],
                ];
                let mut bytes = Vec::with_capacity(4 * D * 4);
                for r in rows {
                    for &f in r {
                        bytes.extend_from_slice(&f.to_le_bytes());
                    }
                }
                Some(DeviceBuf::from_host_bytes(&ctx, &bytes)?)
            } else {
                None
            };

            let load_scale = |name: &str, dtype: &str, shape: &[usize]| {
                let count = shape.iter().product();
                let source = ExpertScaleSource::read(&st, name, dtype, shape)?;
                source
                    .upload(&ctx, count, il < NVFP4_LAYERS, &fns)
                    .map_err(|e| format!("{name}: {e}"))
            };
            let w13_key = format!("{pfx}mlp.experts.w13_weight");
            let w2_key = format!("{pfx}mlp.experts.w2_weight");
            let expert_scales = if FlistExpertMatrixGpu::exists_in(&st, &w13_key)
                && FlistExpertMatrixGpu::exists_in(&st, &w2_key)
            {
                expert_views.push([ExpertMatrix::Raw(&[]), ExpertMatrix::Raw(&[])]);
                let layer_bytes = FlistExpertMatrixGpu::byte_len(&st, &w13_key)?
                    .saturating_add(FlistExpertMatrixGpu::byte_len(&st, &w2_key)?);
                let host_pinned = flist_vram_ledger
                    .try_reserve("ink2_flist_layer", layer_bytes)
                    .is_err();
                ExpertScales::Flist {
                    w13: FlistExpertMatrixGpu::load_with_tier(
                        &ctx,
                        &st,
                        &w13_key,
                        N_EXP,
                        2 * FF,
                        D,
                        host_pinned,
                    )?,
                    w2: FlistExpertMatrixGpu::load_with_tier(
                        &ctx,
                        &st,
                        &w2_key,
                        N_EXP,
                        D,
                        FF,
                        host_pinned,
                    )?,
                }
            } else {
                let (dtype, codes_per_byte) = if il < NVFP4_LAYERS {
                    ("U8", 2)
                } else {
                    ("F8_E4M3", 1)
                };
                expert_views.push([
                    ExpertMatrix::read(&st, &w13_key, dtype, &[N_EXP, 2 * FF, D / codes_per_byte])?,
                    ExpertMatrix::read(&st, &w2_key, dtype, &[N_EXP, D, FF / codes_per_byte])?,
                ]);
                if il < NVFP4_LAYERS {
                    ExpertScales::Nvfp4 {
                        s13: load_scale(
                            &format!("{pfx}mlp.experts.w13_weight_scale"),
                            "F8_E4M3",
                            &[N_EXP, 2 * FF, D / 16],
                        )?,
                        a13: DeviceBuf::from_host_bytes(
                            &ctx,
                            st.require(
                                &format!("{pfx}mlp.experts.w13_weight_amax"),
                                "F32",
                                &[N_EXP],
                            )
                            .data,
                        )?,
                        s2: load_scale(
                            &format!("{pfx}mlp.experts.w2_weight_scale"),
                            "F8_E4M3",
                            &[N_EXP, D, FF / 16],
                        )?,
                        a2: DeviceBuf::from_host_bytes(
                            &ctx,
                            st.require(
                                &format!("{pfx}mlp.experts.w2_weight_amax"),
                                "F32",
                                &[N_EXP],
                            )
                            .data,
                        )?,
                    }
                } else {
                    ExpertScales::Mxfp8 {
                        s13: load_scale(
                            &format!("{pfx}mlp.experts.w13_weight_scale"),
                            "U8",
                            &[N_EXP, 2 * FF, D / 32],
                        )?,
                        s2: load_scale(
                            &format!("{pfx}mlp.experts.w2_weight_scale"),
                            "U8",
                            &[N_EXP, D, FF / 32],
                        )?,
                    }
                }
            };

            layers.push(LayerGpu {
                global,
                attn_query,
                mlp_query,
                norms_packed,
                wq_all_q8,
                wk_glob_q8,
                wv_glob_q8,
                wo_q8,
                q_clip,
                rel_clip,
                rel_proj,
                k_conv4,
                v_conv4,
                attn_conv4,
                mlp_conv4,
                mlp_norm,
                router_w,
                router_bias,
                ctrl3,
                ctrl_mlp,
                msg_query,
                expert_scales,
            });
        }

        let saved_scale_bytes = if pack_gpu_scales {
            let mut packed = 0;
            let mut saved = 0;
            for layer in &layers {
                let (up, down, group) = match &layer.expert_scales {
                    ExpertScales::Nvfp4 { s13, s2, .. } => (s13, s2, 16),
                    ExpertScales::Mxfp8 { s13, s2 } => (s13, s2, 32),
                    ExpertScales::Flist { .. } => continue,
                };
                for (plane, raw_bytes) in [
                    (up, 2 * N_EXP * D * FF / group),
                    (down, N_EXP * D * FF / group),
                ] {
                    if plane.buffer.byte_len < raw_bytes {
                        packed += 1;
                        saved += raw_bytes - plane.buffer.byte_len;
                    }
                }
            }
            eprintln!(
                "[LeanSonic GPU] Packed {packed} expert scale planes, saving {saved} device bytes"
            );
            saved
        } else {
            0
        };
        let make_ev = || -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(stage)",
                )?;
            }
            Ok(ev)
        };
        let stage_events = StageEvents {
            ctx: Arc::clone(&ctx),
            h2d_ready: [make_ev()?, make_ev()?],
            comp_done: [make_ev()?, make_ev()?],
        };
        let has_flash_tc = tc_attn
            && fns.flash_attn_tc_q8_b.is_some()
            && (!kv_int8 || fns.flash_attn_tc_q8_b_i8.is_some());
        let pdl = std::env::var("LEANSONIC_PDL")
            .map(|v| v != "0")
            .unwrap_or(true)
            && ctx.api.cuLaunchKernelEx.is_some()
            && fns.depth_mix_inv.is_some();
        let pdl_all = pdl && pdl_all_enabled(&ctx, fns.pdl_all_marker);
        let d_ms_rows = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 8)?;
        let d_ms_global_rows = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 8)?;
        let d_ms_j = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 4)?;
        let d_ms_runs = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 16)?;
        let d_ms_tokens = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 4)?;
        // Older modules and grouped/verify paths can still read full-width nibbles.
        let mut ternary_scratch = |slot: usize, setting: &str, bytes: usize| -> Result<_, String> {
            let mode = std::env::var(setting).unwrap_or_else(|_| {
                if slot == 1 && total_vram_for_pack < (24usize << 30) {
                    "auto".into()
                } else {
                    String::new()
                }
            });
            let auto = slot == 1 && mode == "auto";
            if mode != "1" && !auto {
                return Ok(None);
            }
            let mut packed_planes = 0usize;
            for pair in &mut expert_views[..NVFP4_LAYERS] {
                match &mut pair[slot] {
                    ExpertMatrix::ScaleSplit {
                        format: format @ (ScaleFormat::Direct | ScaleFormat::FourBanks),
                        bytes: frame,
                        ternary,
                        ..
                    } => {
                        *ternary = !auto
                            || crate::mxfp8_rans::ternary_scale_tables(
                                frame,
                                matches!(format, ScaleFormat::FourBanks),
                            )?;
                        packed_planes += usize::from(*ternary);
                    }
                    _ if auto => {}
                    _ => {
                        return Err(format!(
                            "{setting} requires direct or four-bank scale-coded NVFP4 weights"
                        ))
                    }
                }
            }
            if auto {
                eprintln!("[LeanSonic GPU] Selected {packed_planes}/{NVFP4_LAYERS} NVFP4 down planes for two-bit weights");
            }
            if packed_planes == 0 {
                return Ok(None);
            }
            if fns.expand_ternary_nibbles.is_none() {
                return Err("missing ternary expansion kernel in the selected CUDA module".into());
            }
            Ok(Some(DeviceBuf::alloc_zeroed(&ctx, bytes)?))
        };
        let ternary_up_scratch = ternary_scratch(0, "LEANSONIC_TERNARY_UP", N_EXP * D * FF)?;
        let ternary_down_scratch =
            ternary_scratch(1, "LEANSONIC_TERNARY_DOWN", N_EXP * D * FF / 2)?;
        let ternary_down_layers = std::array::from_fn(|i| {
            matches!(
                expert_views[i][1],
                ExpertMatrix::ScaleSplit { ternary: true, .. }
            )
        });
        let mut device_codebooks = Vec::new();
        let device_codebook_scratch = if device_u4 {
            if !direct_all && fns.expand_mxfp8_indices.is_none() {
                return Err("missing ink2_expand_mxfp8_indices in the selected CUDA module".into());
            }
            for &[up, down] in &expert_views[NVFP4_LAYERS..] {
                device_codebooks.push([up.device_codebook()?, down.device_codebook()?]);
            }
            let largest = expert_views[NVFP4_LAYERS..]
                .iter()
                .flatten()
                .map(ExpertMatrix::len)
                .max()
                .ok_or("missing MXFP8 layers")?;
            for (views, packed) in expert_views[NVFP4_LAYERS..]
                .iter_mut()
                .zip(&device_codebooks)
            {
                *views = [ExpertMatrix::Raw(&packed[0]), ExpertMatrix::Raw(&packed[1])];
            }
            if direct_all {
                None
            } else {
                Some(DeviceBuf::alloc_zeroed(&ctx, largest)?)
            }
        } else {
            None
        };

        // Multi-sequence verify rounds record every conv input row (`N_SLOT x 64` rows,
        // 82 MB). Allocate it before expert placement so the plan (and the spilled-layer
        // prefetch buffer, which takes all but 48 MiB of what is left) leaves room for it:
        // allocated lazily, the first C = 8 round on a 16 GB card failed in cuMemAlloc.
        let d_ms_xrec = if n_seqs > 1 {
            Some(DeviceBuf::alloc_zeroed(
                &ctx,
                N_SLOT * CONV_XREC_SLOT_FLOATS * 4,
            )?)
        } else {
            None
        };
        let attn_q8_16 = want_attn_q8_16
            && layers.iter().any(|l| l.wo_q8.q16.is_some())
            && layers.iter().all(|l| {
                let has = l.wo_q8.q16.is_some();
                (l.wq_all_q8.q16.is_some() == has)
                    && l.wk_glob_q8.as_ref().is_none_or(|w| w.q16.is_some() == has)
                    && l.wv_glob_q8.as_ref().is_none_or(|w| w.q16.is_some() == has)
            });
        let basin_kv = if use_basin_kv {
            Some(std::cell::RefCell::new(BasinKvRuntime::new(
                basin_cfg, &slots, n_seqs,
            )))
        } else {
            None
        };
        let bkv_fns = bounded_kv::Ink2BoundedKvFns::try_load(&ctx, fns._module);
        let bounded_kv = if let Some((frame, phys_cap)) = bkv_merge_cfg {
            let rt = bounded_kv::Ink2BoundedKvRuntime::alloc(&ctx, frame, phys_cap, &slots)?;
            eprintln!(
                "[Inkling2BoundedKV] Opt-in Cosine KV Merge active (#871): frame={}+{}+{}+{}={} (phys_cap={}, logical max_ctx={})",
                frame.sinks, frame.summary_slots, frame.recent_window, frame.headroom, frame.capacity(), phys_cap, max_ctx
            );
            Some(std::cell::RefCell::new(rt))
        } else {
            None
        };
        let mut eng = Self {
            d_token_in: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_prefill_tokens: DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4)?,
            d_token_out: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_pos: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_global_pos: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            h_pos_stage: PinnedHostBuf::alloc_zeroed(&ctx, 1024)?,
            pos_stage_idx: std::cell::Cell::new(0),
            hot_env: Ink2HotEnv::from_env(),
            basin_kv,
            bkv_fns,
            bounded_kv,
            d_cur: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_prelude_x: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_blocks: DeviceBuf::alloc_zeroed(&ctx, 6 * D * 4)?,
            d_prelude_block0: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_bank: DeviceBuf::alloc_zeroed(&ctx, 2 * D * 4)?,
            d_msgs: DeviceBuf::alloc_zeroed(&ctx, 48 * D * 4)?,
            d_inputs: DeviceBuf::alloc_zeroed(&ctx, 3 * D * 4)?,
            d_ctrl_g: DeviceBuf::alloc_zeroed(&ctx, 3 * RANK * 4)?,
            d_ctrl_inv_cur: DeviceBuf::alloc_zeroed(&ctx, 3 * 4)?,
            d_ctrl_inv_msgs: DeviceBuf::alloc_zeroed(&ctx, 48 * 4)?,
            d_qrgs: DeviceBuf::alloc_zeroed(&ctx, SWA_ALL_ROWS * 4)?,
            d_k_raw: DeviceBuf::alloc_zeroed(&ctx, 1056 * 4)?,
            d_v_raw: DeviceBuf::alloc_zeroed(&ctx, 1056 * 4)?,
            d_k_conv: DeviceBuf::alloc_zeroed(&ctx, 1024 * 4)?,
            d_v_conv: DeviceBuf::alloc_zeroed(&ctx, 1024 * 4)?,
            d_attn_out: DeviceBuf::alloc_zeroed(&ctx, 3072 * 4)?,
            attn_split_g,
            attn_split_g_decode,
            attn_split_g_decode_global,
            d_dec_part_ml: DeviceBuf::alloc_zeroed(
                &ctx,
                (dec_rows * N_HEAD * dec_split_max * 2 * 4).max(4),
            )?,
            d_dec_part_o: DeviceBuf::alloc_zeroed(
                &ctx,
                (dec_rows * N_HEAD * dec_split_max * HD * 4).max(4),
            )?,
            d_wo_out: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_mlp_h: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_router_logits: DeviceBuf::alloc_zeroed(&ctx, N_EXP * 4)?,
            d_sel_ids: DeviceBuf::alloc_zeroed(&ctx, TOP_K * 4)?,
            d_sel_wts: DeviceBuf::alloc_zeroed(&ctx, TOP_K * 4)?,
            d_moe_act: DeviceBuf::alloc_zeroed(&ctx, TOP_K * FF * 4)?,
            d_moe_y: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_logits: DeviceBuf::alloc_zeroed(&ctx, VOCAB * 4)?,
            d_router_done: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_sync_counters: DeviceBuf::alloc_zeroed(&ctx, 24576)?,
            d_act_q8_64: DeviceBuf::alloc_zeroed(&ctx, 3 * 2 * 3072)?,
            d_act_sc_64: DeviceBuf::alloc_zeroed(&ctx, 3 * 2 * (3072 / 16) * 4)?,
            d_act_q8_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * FF)?,
            d_act_sc_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * (FF / 16) * 4)?,
            d_moe_q8_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * FF)?,
            d_moe_sc_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * (FF / 16) * 4)?,
            h_token_ring: PinnedHostBuf::alloc_zeroed(&ctx, 65 * 4)?,
            prefill: PrefillBuffers::new(
                &ctx,
                EXPERT_PAGE,
                attn_split_g,
                has_flash_tc,
                drafter.is_some() || dflash2.is_some(),
            )?,
            d_b_exp_counts: DeviceBuf::alloc_zeroed(&ctx, N_EXP * 4)?,
            d_b_active_exps: DeviceBuf::alloc_zeroed(&ctx, N_EXP * 4)?,
            d_spec_logits: DeviceBuf::alloc_zeroed(&ctx, dec_rows * VOCAB * 4)?,
            d_spec_tokens_out: DeviceBuf::alloc_zeroed(&ctx, dec_rows * 4)?,
            d_conv_seq,
            d_conv_hist_ptrs,
            drafter,
            dflash2,
            flist_rt: if layers
                .iter()
                .any(|l| matches!(l.expert_scales, ExpertScales::Flist { .. }))
            {
                Some(FlistRuntime::new(&ctx, 1024)?)
            } else {
                None
            },
            draft_sel: vec![DraftSel::default(); n_seqs],
            seq_forbid_thinking: vec![false; n_seqs],
            spec_k,
            spec_drafted_total: 0,
            spec_accepted_total: 0,
            spec_copy_rounds: 0,
            pattern_extrap: crate::pattern_extrap::pattern_extrap_env_enabled(),
            decimal_table_1675: crate::tiktoken::TiktokenBpe::from_model_dir(orig_model_dir)
                .or_else(|_| crate::tiktoken::TiktokenBpe::from_model_dir(model_dir))
                .ok()
                .map(|tok| {
                    Arc::new(crate::pattern_extrap::DecimalTokenTable1675::from_tiktoken(
                        &tok,
                        VOCAB,
                        &[
                            crate::tiktoken::TOK_END_SAMPLING,
                            crate::tiktoken::TOK_END_MESSAGE,
                            crate::tiktoken::TOK_ENDOFTEXT,
                        ],
                    ))
                }),
            spec_pattern_rounds: 0,
            spec_pattern_accepted: 0,
            spec_verify_steps: 0,
            ctx,
            fns,
            conv_history,
            n_seqs,
            cur_seq: 0,
            seq_pos: vec![0; n_seqs],
            d_ms_rows,
            d_ms_global_rows,
            d_ms_tokens,
            ms_rows: std::cell::Cell::new(0),
            d_ms_j,
            d_ms_runs,
            d_ms_xrec,
            ms_xrec: std::cell::Cell::new(0),
            ms_verify_runs: Vec::new(),
            draft_streams: Vec::new(),
            draft_ready: core::ptr::null_mut(),
            draft_front_done: Vec::new(),
            draft_base_ready: core::ptr::null_mut(),
            draft_batch_bufs: None,
            ms_graphs: std::collections::HashMap::new(),
            ms_round_hits: std::collections::HashMap::new(),
            ms_verify_graphs: std::collections::HashMap::new(),
            ms_verify_hits: std::collections::HashMap::new(),
            ms_graph: std::env::var("LEANSONIC_MS_GRAPH").map_or(true, |v| v != "0"),
            embed,
            embed_norm,
            final_norm,
            unembed_q8,
            output_query,
            d_all_msg_queries,
            layers,
            slots,
            expert_weights: Vec::with_capacity(N_LAYER),
            gate_stage_cache: std::array::from_fn(|_| None),
            direct_device_tc,
            direct_device_up: direct_all
                || (device_u4 && std::env::var("LEANSONIC_MXFP8_LOOKUP_UP").as_deref() == Ok("1")),
            ternary_up_scratch,
            ternary_down_scratch,
            ternary_down_layers,
            device_codebook_scratch,
            resident_expert_layers: 0,
            spilled_expert_layers: 0,
            max_ctx,
            use_moe_dp4a,
            stage_host_up: false,
            ms_gemm_tiles: std::env::var("LEANSONIC_MS_GEMM").map_or(true, |v| v != "0"),
            moe_down_xw: std::env::var("LEANSONIC_MOE_DOWN_XW")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
            verify_moe: std::env::var("LEANSONIC_VERIFY_MOE")
                .map(|v| v != "0")
                .unwrap_or(true),
            solo_conv_fuse: std::env::var("LEANSONIC_SOLO_CONV_FUSE")
                .map(|v| v == "1")
                .unwrap_or(false),
            kv_conv_prep: std::env::var("LEANSONIC_KV_CONV_PREP")
                .map(|v| v == "1")
                .unwrap_or(false),
            fuse_router: std::env::var("LEANSONIC_FUSE_ROUTER")
                .map(|v| v == "1")
                .unwrap_or(false),
            c3072_r1: std::env::var("LEANSONIC_C3072_R1")
                .map(|v| v != "0")
                .unwrap_or(true),
            tc_q8,
            tc_attn,
            tc_nvfp4,
            tc_mxfp8,
            tc_bf16,
            par_conv,
            pdl,
            pdl_all,
            par_topk: std::env::var("LEANSONIC_PAR_TOPK")
                .map(|v| v != "0")
                .unwrap_or(true),
            g1_attn: std::env::var("LEANSONIC_G1_ATTN")
                .map(|v| v != "0")
                .unwrap_or(true),
            short_unsplit_attn: !multi_seq
                && std::env::var("LEANSONIC_ATTN_SPLIT_DECODE").is_err()
                && std::env::var("LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL").is_err()
                && std::env::var("LEANSONIC_SHORT_ATTN")
                    .map(|v| v == "1")
                    .unwrap_or(false),
            split_fused_attn: std::env::var("LEANSONIC_SPLIT_FUSED_ATTN")
                .map(|v| v != "0")
                .unwrap_or(true),
            single_sweep_verify_gqa: std::env::var("LEANSONIC_SINGLE_SWEEP_VERIFY_GQA")
                .map(|v| v != "0")
                .unwrap_or(true),
            par_argmax: std::env::var("LEANSONIC_PAR_ARGMAX")
                .map(|v| v != "0")
                .unwrap_or(true),
            ctrl_r1: std::env::var("LEANSONIC_CTRL_R1")
                .map(|v| v == "1")
                .unwrap_or(false),
            sc_save_fuse: std::env::var("LEANSONIC_SC_SAVE_FUSE")
                .map(|v| v == "1")
                .unwrap_or(false),
            down_conv_fuse: std::env::var("LEANSONIC_DOWN_CONV_FUSE")
                .map(|v| v != "0")
                .unwrap_or(true),
            attn_q8_16,
            solo_wo_conv_q16: std::env::var("LEANSONIC_WO_CONV_SOLO")
                .map(|v| v == "1")
                .unwrap_or(false),
            flash_split96: std::env::var("LEANSONIC_FLASH_SPLIT96").map_or(true, |v| v != "0"),
            nvfp4_t160_min: std::env::var("LEANSONIC_NVFP4_T160_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            max_prefill_chunk: EXPERT_PAGE,
            host_pos: 0,
            decode_graph: None,
            decode_graph_short: None,
            prefill_graph: None,
            stage_events,
            d_w13_prefetch: None,
            hot_expert_pool: None,
            final_norm_hint,
            cert_head: early_cert_head,
            logits_dirty: std::cell::Cell::new(false),
            enable_cuda_graph,
            moe_calib_capture: std::cell::RefCell::new(None),
            memt: None,
        };

        // Scales, dense weights, KV, drafting state and scratch are already allocated.
        // The two graph executions consumed 8 MiB in the 16 GB Blackwell measurements.
        // The reserve only limits optional expert, workspace and prefetch allocations.
        // Model state and the mandatory minimum workspace have already been allocated.
        let (free, _) = eng.ctx.mem_info()?;
        let graph_reserve = if enable_cuda_graph {
            16 * 1024 * 1024
        } else {
            0
        };
        let placement_reserve = user_reserve.saturating_add(graph_reserve);
        let mut budget = free.saturating_sub(placement_reserve);
        let mut resident = plan_expert_placement(&expert_views, budget);
        let mut all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
        // First give back the DFlash 2 Q4 head copy (0.24 GiB): drafting then reads the
        // target's Q8 head, which costs far less than a spilled MoE layer (5070 Ti, 32K ctx:
        // 23/24 -> 24/24, conv / struct 160 / 199 -> 204 / 262 tok/s). An explicit
        // `LEANSONIC_DF2_HEAD=q4` keeps the copy.
        if !all_experts_resident
            && eng.cert_head.is_some()
            && eng.dflash2.as_mut().is_some_and(|d| {
                !d.uses_shared_cert_proxy_1711() && d.enable_shared_cert_proxy_1711()
            })
        {
            let (now_free, _) = eng.ctx.mem_info()?;
            budget = now_free.saturating_sub(placement_reserve);
            resident = plan_expert_placement(&expert_views, budget);
            all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
            eprintln!(
                "[LeanSonic GPU] DFlash 2 shares CertHead NVFP4 proxy head (-253.4 MiB GDDR7; LEANSONIC_DF2_HEAD=q4 keeps Q4 copy)"
            );
        } else if !all_experts_resident
            && eng.unembed_q8.is_vram()
            && eng.dflash2.as_mut().is_some_and(|d| d.release_q4_head())
        {
            let (now_free, _) = eng.ctx.mem_info()?;
            budget = now_free.saturating_sub(placement_reserve);
            resident = plan_expert_placement(&expert_views, budget);
            all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
            eprintln!(
                "[LeanSonic GPU] DFlash 2 drafts with the target Q8 head to keep MoE layers resident (LEANSONIC_DF2_HEAD=q4 keeps the Q4 copy)"
            );
        }
        if drafter_choice == "auto"
            && !all_experts_resident
            && (eng.dflash2.is_some() || eng.drafter.is_some())
        {
            let mut tier1_bytes = 0usize;
            for layer in (6..18).chain(NVFP4_LAYERS..N_LAYER) {
                tier1_bytes += expert_views[layer][0].len() + expert_views[layer][1].len();
            }
            for layer in (0..6).chain(18..NVFP4_LAYERS) {
                tier1_bytes += expert_views[layer][1].len();
            }
            let has_shared_cert = eng.cert_head.is_some()
                && eng
                    .dflash2
                    .as_ref()
                    .is_some_and(|d| d.uses_shared_cert_proxy_1711());
            let keep_df2 = eng.drafter.is_none()
                && crate::generated_low_ir::ink2_keep_auto_dflash2_16gb_1711_ir(
                    all_experts_resident,
                    eng.dflash2.is_some(),
                    has_shared_cert,
                    tier1_bytes as u64,
                    budget as u64,
                );
            if !keep_df2 {
                eng.dflash2 = None;
                eng.drafter = None;
                if eng.prefill.d_taps.take().is_some() {
                    let saved_per_row = if eng.prefill.aliased_arena {
                        2 * D * 4
                    } else {
                        4 * D * 4
                    };
                    eng.prefill.bytes_per_row =
                        eng.prefill.bytes_per_row.saturating_sub(saved_per_row);
                }
                let (now_free, _) = eng.ctx.mem_info()?;
                budget = now_free.saturating_sub(placement_reserve);
                resident = plan_expert_placement(&expert_views, budget);
                all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
                eprintln!(
                    "[LeanSonic GPU] LEANSONIC_DRAFTER=auto released neural drafter to preserve target MoE VRAM residency (set LEANSONIC_DRAFTER=dflash2 or dspark to force)"
                );
            }
        }
        let explicit_chunk = match std::env::var("LEANSONIC_PREFILL_CHUNK") {
            Ok(s) => Some(
                s.parse::<usize>()
                    .ok()
                    .filter(|n| (EXPERT_PAGE..=MAX_BATCH_TOKENS).contains(n) && n.is_power_of_two())
                    .ok_or("LEANSONIC_PREFILL_CHUNK must be 64, 128, 256, 512, 1024, 2048, 4096, 8192 or 16384")?,
            ),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(e.to_string()),
        };
        let limit = explicit_chunk.unwrap_or(prompt_limit);
        let _ = saved_scale_bytes;
        if eng.fns.build_expert_groups_wide_b.is_some() {
            if all_experts_resident {
                let expert_bytes: usize = expert_views
                    .iter()
                    .zip(&resident)
                    .flat_map(|(views, selected)| views.iter().zip(selected))
                    .filter(|(_, selected)| **selected)
                    .map(|(view, _)| view.len())
                    .sum();
                let headroom = budget - expert_bytes;
                let auto_cap = if explicit_chunk.is_some() {
                    MAX_BATCH_TOKENS
                } else if eng.n_seqs > 1 {
                    // #429: eager `resize_prefill` for `n_seqs > 1` allocates `40 * n_seqs` SWA
                    // rings of `EXTENT + width` tokens. Capping default multi-seq prefill chunk
                    // to `512` (`C >= 4`) / `1024` (`C = 2..3`) prevents +5..13 GiB SWA inflation
                    // while keeping Blackwell prefill saturated. Override with LEANSONIC_PREFILL_CHUNK.
                    if eng.n_seqs >= 4 {
                        512
                    } else {
                        1024
                    }
                } else if headroom >= (8 << 30) {
                    16384
                } else if headroom >= (4 << 30) {
                    8192
                } else {
                    4096 // `4096 * 8 * 2592 B = 84.9 MB <= 96 MiB` L2 cache!
                };
                for width in [16384, 8192, 4096, 2048, 1024, 512, 256, 128] {
                    if width > auto_cap || width > limit || width > max_ctx {
                        continue;
                    }
                    let extra = (width - EXPERT_PAGE) * eng.prefill.bytes_per_row;
                    if extra > headroom {
                        continue;
                    }
                    // Lazy growth has to hold both workspaces and both sets of
                    // sliding-window rings. If that peak would no longer fit
                    // after uploading the experts, widen first and verify placement.
                    if explicit_chunk.is_none()
                        && eng.n_seqs == 1
                        && eng.prefill_resize_bytes(width) <= headroom
                    {
                        eng.max_prefill_chunk = width;
                        break;
                    }
                    match eng.resize_prefill(width) {
                        Ok(()) => {}
                        Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => continue,
                        Err(e) => return Err(e),
                    }
                    let (now_free, _) = eng.ctx.mem_info()?;
                    if plan_expert_placement(
                        &expert_views,
                        now_free.saturating_sub(placement_reserve),
                    ) == resident
                    {
                        eng.max_prefill_chunk = width;
                        break;
                    }
                    eng.resize_prefill(EXPERT_PAGE)?;
                }
            } else {
                // Spilled 16 GB Mode: keep Tier-1 mandatory matrices (`12` thrice-visited Loop Core +
                // `4` MXFP8 Coda + all `8` remaining `w2` matrices) 100% resident FIRST, secure up to
                // `prompt_limit.min(1024)` so Copy-Engine HtoD transfers drop by `16x` (`64 -> 1024`),
                // and then extend placement with as many optional single-visit `w13` matrices as fit!
                let mut tier1_bytes = 0usize;
                for layer in (6..18).chain(NVFP4_LAYERS..N_LAYER) {
                    tier1_bytes += expert_views[layer][0].len() + expert_views[layer][1].len();
                }
                for layer in (0..6).chain(18..NVFP4_LAYERS) {
                    tier1_bytes += expert_views[layer][1].len();
                }
                if tier1_bytes <= budget {
                    let tier1 = plan_expert_placement(&expert_views, tier1_bytes);
                    let spilled_cap = explicit_chunk.unwrap_or_else(|| prompt_limit.min(1024));
                    let headroom = budget - tier1_bytes;
                    let use_sublayer_hot_pool_1711 = use_moe_dp4a
                        && eng.ternary_up_scratch.is_none()
                        && std::env::var("LEANSONIC_HOT_EXPERT_POOL").as_deref() != Ok("0")
                        && eng.fns.stage_cold_nvfp4_w13_b.is_some()
                        && crate::generated_low_ir::ink2_prefer_sublayer_hot_pool_1711_ir(
                            spec_k as u64,
                            prompt_limit as u64,
                        );
                    let choose_spilled_placement = |eng_ref: &Inkling2GpuEngine, avail: usize| {
                        let rem_for_w13 = avail - tier1_bytes;
                        let need_own_stage = eng_ref.prefill.layer_workspace.pair_output.byte_len
                            < Ink2HotExpertPoolGpu::COLD_STAGE_BYTES;
                        let proj_pool_slots = if use_sublayer_hot_pool_1711 {
                            crate::generated_low_ir::ink2_hot_pool_slots_1711_ir(
                                rem_for_w13 as u64,
                                crate::generated_spec::INK2_HOT_POOL_RESERVE_BYTES_1711_SSOT as u64,
                                need_own_stage,
                                (8 * N_EXP) as u64,
                            ) as usize
                        } else {
                            0
                        };
                        if proj_pool_slots
                            >= crate::generated_spec::INK2_HOT_POOL_MIN_SLOTS_1711_SSOT
                        {
                            tier1
                        } else {
                            extend_expert_placement(&expert_views, rem_for_w13, tier1)
                        }
                    };
                    let mut widened = false;
                    for width in [2048, 1024, 512, 256, 128] {
                        if width > spilled_cap || width > limit || width > max_ctx {
                            continue;
                        }
                        let extra = (width - EXPERT_PAGE) * eng.prefill.bytes_per_row;
                        if extra > headroom {
                            continue;
                        }
                        match eng.resize_prefill(width) {
                            Ok(()) => {}
                            Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => continue,
                            Err(e) => return Err(e),
                        }
                        let (now_free, _) = eng.ctx.mem_info()?;
                        let available = now_free.saturating_sub(placement_reserve);
                        if available >= tier1_bytes {
                            resident = choose_spilled_placement(&eng, available);
                            eng.max_prefill_chunk = width;
                            widened = true;
                            break;
                        }
                        eng.resize_prefill(EXPERT_PAGE)?;
                    }
                    if !widened {
                        let (now_free, _) = eng.ctx.mem_info()?;
                        let available = now_free.saturating_sub(placement_reserve);
                        if available >= tier1_bytes {
                            resident = choose_spilled_placement(&eng, available);
                        }
                    }
                }
            }
        }
        // The dense tensors now live in their final buffers. Release their source pages
        // before copying the larger expert matrices into VRAM or pinned host memory.
        st.discard_resident_pages();
        let mut mixed_layers = 0;
        for ([mut up, down], [up_on_device, down_on_device]) in
            expert_views.into_iter().zip(resident)
        {
            // PCIe staging and cross-layer prefetch copy full-width host offsets.
            if !up_on_device {
                if let ExpertMatrix::ScaleSplit { ternary, .. } = &mut up {
                    *ternary = false;
                }
            }
            let pair = [
                up.place(&eng.ctx, up_on_device)?,
                down.place(&eng.ctx, down_on_device)?,
            ];
            match &pair {
                [TierBuf::Vram(_), TierBuf::Vram(_)] => eng.resident_expert_layers += 1,
                [TierBuf::HostPinned(_), TierBuf::HostPinned(_)] => eng.spilled_expert_layers += 1,
                _ => {
                    mixed_layers += 1;
                    eng.spilled_expert_layers += 1;
                }
            }
            eng.expert_weights.push(pair);
            st.discard_resident_pages();
        }
        // Issue #655 Track 2: All tensors are now copied to VRAM or PinnedHostBuf; evict OS page
        // cache (`POSIX_FADV_DONTNEED`) for the mapped checkpoint before dropping `st`.
        let t_evict = std::time::Instant::now();
        let (evicted_bytes, evict_syscalls) = st.evict_vram_resident_pages(|_| false);
        if evicted_bytes > 0 {
            eprintln!(
                "[Inkling2GpuEngine] Evicted {:.2} GiB VRAM-weight OS page cache ({} syscalls, {:.2} ms)",
                evicted_bytes as f64 / (1u64 << 30) as f64,
                evict_syscalls,
                t_evict.elapsed().as_secs_f64() * 1000.0,
            );
        }

        drop(device_codebooks);
        if eng.cert_head.is_none() {
            eng.init_cert_head(placement_reserve)?;
        }
        let use_single_layout = match std::env::var("LEANSONIC_GATE_SINGLE_LAYOUT").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => std::env::var_os("LEANSONIC_GATE_CACHE_MIB").is_none(),
        };
        if use_single_layout {
            eng.reorder_resident_gates()?;
        } else {
            eng.cache_gate_weights(placement_reserve)?;
        }
        let prefer_hot_pool_1711 = crate::generated_low_ir::ink2_prefer_sublayer_hot_pool_1711_ir(
            spec_k as u64,
            prompt_limit as u64,
        );
        if prefer_hot_pool_1711 {
            eng.init_hot_expert_pool_1711(user_reserve)?;
        }
        if eng.hot_expert_pool.is_none() {
            eng.stage_host_up = eng.select_host_up_staging()?;
            if eng.stage_host_up {
                eprintln!("[LeanSonic GPU] Staging selected host-backed NVFP4 gate/up weights");
            }
        }
        if enable_cuda_graph {
            eng.recapture_cuda_graphs()?;
        }

        if eng.spilled_expert_layers > 0 && eng.hot_expert_pool.is_none() {
            const EXP_W13_BYTES: usize = crate::generated_spec::INK2_EXP_W13_BYTES_1633_SSOT;
            let (free_pre, _) = eng.ctx.mem_info()?;
            let pf_exps = (free_pre.saturating_sub(user_reserve.saturating_add(48 * 1024 * 1024))
                / EXP_W13_BYTES)
                .min(N_EXP);
            if pf_exps >= 8 {
                if let Ok(buf) = DeviceBuf::alloc_zeroed(&eng.ctx, pf_exps * EXP_W13_BYTES) {
                    let mut ready_ev: CUevent = core::ptr::null_mut();
                    let mut consumed_ev: CUevent = core::ptr::null_mut();
                    unsafe {
                        check_cu(
                            (eng.ctx.api.cuEventCreate)(&mut ready_ev, CU_EVENT_DISABLE_TIMING),
                            "cuEventCreate(pf_ready)",
                        )?;
                        check_cu(
                            (eng.ctx.api.cuEventCreate)(&mut consumed_ev, CU_EVENT_DISABLE_TIMING),
                            "cuEventCreate(pf_consumed)",
                        )?;
                        check_cu(
                            (eng.ctx.api.cuEventRecord)(consumed_ev, eng.ctx.compute_stream),
                            "cuEventRecord(pf_init_consumed)",
                        )?;
                    }
                    eng.d_w13_prefetch = Some(SpilledPrefetchBuf {
                        ctx: Arc::clone(&eng.ctx),
                        buf,
                        pf_exps,
                        ready_ev,
                        consumed_ev,
                    });
                }
            }
        }

        let (free_after, total_vram) = eng.ctx.mem_info()?;
        let drafter_tag = if eng.dflash2.is_some() && eng.drafter.is_some() {
            format!("DFlash2|DSpark per sequence(K={spec_k})")
        } else if eng.dflash2.is_some() {
            format!("DFlash2(K={spec_k})")
        } else if eng.drafter.is_some() {
            format!("DSpark(K={spec_k})")
        } else if spec_k > 0 {
            format!("Suffix(K={spec_k})")
        } else {
            "off".to_string()
        };
        if let Some(rt) = &eng.flist_rt {
            eng.max_prefill_chunk = eng.max_prefill_chunk.min(rt.max_batch);
        }
        if let Some(ref bkv) = eng.basin_kv {
            eng.max_prefill_chunk = eng.max_prefill_chunk.min(2048);
            let b = bkv.borrow();
            let n_glob = b.stores.len();
            let sparse_mib = (n_glob * (b.cfg.working_set + 2048) * N_KV * HD * 4) / (1024 * 1024);
            let dense_mib = (n_glob * max_ctx * N_KV * HD * 4) / (1024 * 1024);
            eprintln!(
                "[LeanSonic GPU] BasinKV O(1) Sparse KV: W={} (Sinks={} Sparse={} Local={}) | alpha={:.2} | host={:?} | Global KV VRAM: {} MiB (vs {} MiB dense, saved {} MiB)",
                b.cfg.working_set,
                b.cfg.sinks,
                b.cfg.sparse_blocks() * b.cfg.block_size,
                b.cfg.local_window,
                b.cfg.alpha,
                b.cfg.host_format,
                sparse_mib,
                dense_mib,
                dense_mib.saturating_sub(sparse_mib)
            );
        }
        let chunk_tag = if eng.max_prefill_chunk > eng.prefill.capacity {
            format!("{}..{}", eng.prefill.capacity, eng.max_prefill_chunk)
        } else {
            format!("{}", eng.prefill.capacity)
        };
        eprintln!(
            "[LeanSonic GPU] {} | VRAM used: {:.2} GiB / {:.2} GiB | Resident expert layers: {}/24 (Spilled: {}) | Mixed VRAM/host layers: {} | Spec: {} | KV: {} | Prefill chunk: {} | Loaded in {:.2}s",
            eng.ctx.device_name,
            (total_vram - free_after) as f64 / (1024.0 * 1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.resident_expert_layers,
            eng.spilled_expert_layers,
            mixed_layers,
            drafter_tag,
            if eng.slots.iter().all(|st| st.k_scale.is_some()) {
                "int8 (all layers)"
            } else if kv_auto {
                "int8 (auto, <=16GB ctx>8192; set LEANSONIC_KV=fp16 to override)"
            } else if eng.slots.iter().any(|st| st.k_scale.is_some()) {
                "int8 (global layers)"
            } else {
                "fp16"
            },
            chunk_tag,
            t_load.elapsed().as_secs_f64()
        );
        Ok(eng)
    }

    /// Make `seq` the sequence that prefill / decode / verify operate on (`LEANSONIC_SEQS` > 1).
    /// The other sequences keep their KV, rings, conv histories and positions untouched.
    pub fn select_seq(&mut self, seq: usize) -> Result<(), String> {
        if seq >= self.n_seqs {
            return Err(format!("sequence {seq} >= LEANSONIC_SEQS={}", self.n_seqs));
        }
        if seq == self.cur_seq {
            return Ok(());
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.seq_pos[self.cur_seq] = self.host_pos;
        self.cur_seq = seq;
        self.host_pos = self.seq_pos[seq];
        if let Some(d) = &mut self.drafter {
            d.select_seq(seq)?;
        }
        if let Some(d) = &mut self.dflash2 {
            d.select_seq(seq)?;
        }
        let pos = self.host_pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(self.d_pos.ptr, (&pos as *const i32).cast(), 4),
                "HtoD(pos)",
            )?;
        }
        if let Some(ref bkv) = self.basin_kv {
            let gpos = bkv.borrow().global_eff_pos[self.cur_seq] as i32;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        self.d_global_pos.ptr,
                        (&gpos as *const i32).cast(),
                        4,
                    ),
                    "HtoD(global_pos)",
                )?;
            }
        }
        // Graphs bake the state pointers of the sequence they were captured for. Multi-sequence
        // decoding goes through `decode_round`, so single steps of a switched sequence simply
        // run without the graph.
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        if self.enable_cuda_graph && std::env::var("LEANSONIC_SEQ_GRAPH").is_ok_and(|v| v == "1") {
            let ctx_clone = Arc::clone(&self.ctx);
            let d_graph = CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_step_impl(stream, false, false)
            })?;
            self.decode_graph = Some(d_graph);
        }
        Ok(())
    }

    pub(crate) fn recapture_cuda_graphs(&mut self) -> Result<(), String> {
        if !self.enable_cuda_graph {
            return Ok(());
        }
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        self.ms_graphs.clear();
        self.ms_round_hits.clear();
        self.ms_verify_graphs.clear();
        self.ms_verify_hits.clear();
        let ctx_clone = Arc::clone(&self.ctx);
        let d_graph = CapturedGraphExec::capture(&ctx_clone, |stream| {
            self.enqueue_step_impl(stream, false, false)
        })?;
        self.decode_graph = Some(d_graph);
        if self.short_unsplit_attn
            && (self.attn_split_g_decode > 0 || self.attn_split_g_decode_global > 0)
        {
            self.decode_graph_short = CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_step_impl(stream, false, true)
            })
            .ok();
        }
        if std::env::var("LEANSONIC_SERIAL_PREFILL")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            let p_graph = CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_step_impl(stream, true, false)
            })?;
            self.prefill_graph = Some(p_graph);
        }
        self.reset()
    }

    pub(crate) fn ensure_prefill_capacity(&mut self, prompt_len: usize) -> Result<(), String> {
        if self.host_pos != 0
            || self.n_seqs > 1
            || prompt_len <= self.prefill.capacity
            || self.prefill.capacity >= self.max_prefill_chunk
        {
            return Ok(());
        }
        let target = prompt_len
            .next_power_of_two()
            .clamp(EXPERT_PAGE, self.max_prefill_chunk);
        if target <= self.prefill.capacity {
            return Ok(());
        }
        let mut width = target;
        let mut released_cache = false;
        while width > self.prefill.capacity {
            match self.resize_prefill(width) {
                Ok(()) => {
                    return self.recapture_cuda_graphs();
                }
                Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => {
                    // A failed resize leaves the original workspace and KV rings intact.
                    // Reclaim optional prefill copies before reducing the requested width.
                    if let Some(il) = Self::gate_cache_priority()
                        .rev()
                        .find(|&il| self.gate_stage_cache[il].is_some())
                    {
                        self.ctx.sync_compute()?;
                        self.gate_stage_cache[il] = None;
                        released_cache = true;
                        eprintln!("[LeanSonic GPU] Released gate/up cache for layer {il} to retry {width}-row prefill");
                    } else {
                        width /= 2;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        if released_cache {
            self.recapture_cuda_graphs()
        } else {
            Ok(())
        }
    }

    /// Issue `#1711`: Initializes the sub-layer `NVFP4` `w13` hot-expert GDDR7 pool across
    /// `HostPinned`-spilled layers, seeded by checkpoint `router_bias` priors.
    pub(crate) fn init_hot_expert_pool_1711(&mut self, user_reserve: usize) -> Result<(), String> {
        if self.spilled_expert_layers == 0
            || !self.use_moe_dp4a
            || self.ternary_up_scratch.is_some()
            || std::env::var("LEANSONIC_HOT_EXPERT_POOL").as_deref() == Ok("0")
            || self.fns.stage_cold_nvfp4_w13_b.is_none()
        {
            return Ok(());
        }
        let mut spilled_layers = Vec::new();
        let mut layer_to_spilled = [None; N_LAYER];
        for (il, slot_dst) in layer_to_spilled.iter_mut().enumerate().take(NVFP4_LAYERS) {
            let has_lut = match &self.layers[il].expert_scales {
                ExpertScales::Nvfp4 { s13, .. } => {
                    s13.kernels.nvfp4_dp4a_up_lut_q8.is_some()
                        && s13.kernels.nvfp4_dp4a_verify_up_lut_q8.is_some()
                }
                _ => false,
            };
            if has_lut && matches!(self.expert_weights[il][0], TierBuf::HostPinned(_)) {
                let si = spilled_layers.len();
                *slot_dst = Some(si);
                spilled_layers.push(il);
            }
        }
        let n_spilled = spilled_layers.len();
        if n_spilled == 0 {
            return Ok(());
        }
        const EXP_W13_BYTES: usize = crate::generated_spec::INK2_EXP_W13_BYTES_1633_SSOT;
        let (free_bytes, _) = self.ctx.mem_info()?;
        let reserve_bytes = user_reserve
            .saturating_add(crate::generated_spec::INK2_HOT_POOL_RESERVE_BYTES_1711_SSOT);
        let need_own_stage = self.prefill.layer_workspace.pair_output.byte_len
            < Ink2HotExpertPoolGpu::COLD_STAGE_BYTES;
        let max_spilled_slots = n_spilled * N_EXP;
        let pool_slots = crate::generated_low_ir::ink2_hot_pool_slots_1711_ir(
            free_bytes as u64,
            reserve_bytes as u64,
            need_own_stage,
            max_spilled_slots as u64,
        ) as usize;
        if pool_slots < crate::generated_spec::INK2_HOT_POOL_MIN_SLOTS_1711_SSOT {
            return Ok(());
        }
        let d_own_cold_stage = if need_own_stage {
            match DeviceBuf::alloc_zeroed(&self.ctx, Ink2HotExpertPoolGpu::COLD_STAGE_BYTES) {
                Ok(buf) => Some(buf),
                Err(_) => return Ok(()),
            }
        } else {
            None
        };
        let Ok(d_pool) = DeviceBuf::alloc_zeroed(&self.ctx, pool_slots * EXP_W13_BYTES) else {
            return Ok(());
        };
        let Ok(d_slot_lut) = DeviceBuf::alloc_zeroed(&self.ctx, n_spilled * N_EXP * 4) else {
            return Ok(());
        };
        let Ok(d_hit_counts) = DeviceBuf::alloc_zeroed(&self.ctx, n_spilled * N_EXP * 4) else {
            return Ok(());
        };
        let Ok(h_sample_hits) = PinnedHostBuf::alloc_zeroed(&self.ctx, n_spilled * N_EXP * 4)
        else {
            return Ok(());
        };
        let Ok(h_lut_stage) = PinnedHostBuf::alloc_zeroed(&self.ctx, 16) else {
            return Ok(());
        };
        let make_ev = || -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(hot_pool)",
                )?;
            }
            Ok(ev)
        };
        let sample_ev = make_ev()?;
        let detach_ev = make_ev()?;
        let upload_ev = make_ev()?;

        let mut h_slot_lut = vec![-1i32; n_spilled * N_EXP];
        let mut slot_owner = Vec::with_capacity(pool_slots);
        let mut freq = vec![[0u32; N_EXP]; n_spilled];
        let base_per_layer = pool_slots / n_spilled;
        let rem_layers = pool_slots % n_spilled;

        for (si, &il) in spilled_layers.iter().enumerate() {
            let k_layer = (base_per_layer + usize::from(si < rem_layers)).min(N_EXP);
            let mut bias = vec![0.0f32; N_EXP];
            self.layers[il].router_bias.copy_to_host_f32(&mut bias)?;
            let mut ranked: Vec<usize> = (0..N_EXP).collect();
            ranked.sort_by(|&a, &b| {
                let va = if bias[a].is_finite() {
                    bias[a]
                } else {
                    f32::NEG_INFINITY
                };
                let vb = if bias[b].is_finite() {
                    bias[b]
                } else {
                    f32::NEG_INFINITY
                };
                vb.total_cmp(&va).then_with(|| a.cmp(&b))
            });
            for (rank, &ex) in ranked.iter().enumerate() {
                freq[si][ex] = ((N_EXP - rank) as u32) / 4;
            }
            let TierBuf::HostPinned(ref hp) = self.expert_weights[il][0] else {
                continue;
            };
            for &ex in ranked.iter().take(k_layer) {
                let slot = slot_owner.len();
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            d_pool.ptr + (slot * EXP_W13_BYTES) as u64,
                            hp.host_ptr.add(ex * EXP_W13_BYTES).cast(),
                            EXP_W13_BYTES,
                        ),
                        "HtoD(hot_pool_seed)",
                    )?;
                }
                h_slot_lut[si * N_EXP + ex] = slot as i32;
                slot_owner.push((si, ex));
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(
                    d_slot_lut.ptr,
                    h_slot_lut.as_ptr().cast(),
                    h_slot_lut.len() * 4,
                ),
                "HtoD(hot_pool_lut)",
            )?;
        }
        eprintln!(
            "[LeanSonic GPU] Hot-Expert Pool (#1711): {pool_slots}/{max_spilled_slots} NVFP4 w13 experts cached in GDDR7 ({:.1} MiB, {} spilled layers, cold_stage={})",
            (pool_slots * EXP_W13_BYTES) as f64 / (1024.0 * 1024.0),
            n_spilled,
            if d_own_cold_stage.is_some() { "dedicated 40.5 MiB" } else { "pair_output +0 B" },
        );
        self.hot_expert_pool = Some(std::cell::RefCell::new(Ink2HotExpertPoolGpu {
            ctx: Arc::clone(&self.ctx),
            d_pool,
            d_own_cold_stage,
            d_slot_lut,
            d_hit_counts,
            h_slot_lut,
            layer_to_spilled,
            spilled_layers,
            slot_owner,
            freq,
            h_sample_hits,
            h_lut_stage,
            sample_in_flight: false,
            sample_ev,
            detach_ev,
            upload_ev,
            pending_promo: None,
            step_counter: 0,
        }));
        Ok(())
    }

    /// Issue `#1711`: Non-blocking two-phase `h2d_stream` hot-expert promotion state machine.
    /// Never stalls `compute_stream` (`cuEventQuery == 0` checks only) and preserves `0-ULP` parity.
    pub(crate) fn poll_hot_expert_pool_1711(&self) -> Result<(), String> {
        let Some(ref pool_cell) = self.hot_expert_pool else {
            return Ok(());
        };
        const EXP_W13_BYTES: usize = crate::generated_spec::INK2_EXP_W13_BYTES_1633_SSOT;
        let mut pool = pool_cell.borrow_mut();
        pool.step_counter = pool.step_counter.wrapping_add(1);

        if let Some(promo) = pool.pending_promo {
            if promo.phase == 1 {
                let q = unsafe { (self.ctx.api.cuEventQuery)(pool.detach_ev) };
                if q != 0 && q != 600 {
                    check_cu(q, "cuEventQuery(hot_pool_detach)")?;
                }
                if q == 0 {
                    let il = pool.spilled_layers[promo.spilled_idx];
                    if let TierBuf::HostPinned(ref hp) = self.expert_weights[il][0] {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    pool.d_pool.ptr + (promo.pool_slot * EXP_W13_BYTES) as u64,
                                    hp.host_ptr.add(promo.new_expert * EXP_W13_BYTES).cast(),
                                    EXP_W13_BYTES,
                                    self.ctx.h2d_stream,
                                ),
                                "HtoDAsync(hot_pool_promote)",
                            )?;
                            check_cu(
                                (self.ctx.api.cuEventRecord)(pool.upload_ev, self.ctx.h2d_stream),
                                "cuEventRecord(hot_pool_upload)",
                            )?;
                        }
                        pool.pending_promo = Some(PendingHotPromo1711 { phase: 2, ..promo });
                    }
                }
                return Ok(());
            } else {
                let q = unsafe { (self.ctx.api.cuEventQuery)(pool.upload_ev) };
                if q != 0 && q != 600 {
                    check_cu(q, "cuEventQuery(hot_pool_upload)")?;
                }
                if q == 0 {
                    let lut_idx = promo.spilled_idx * N_EXP + promo.new_expert;
                    let slot_i32 = promo.pool_slot as i32;
                    pool.h_slot_lut[lut_idx] = slot_i32;
                    pool.slot_owner[promo.pool_slot] = (promo.spilled_idx, promo.new_expert);
                    unsafe {
                        let stage_ptr = pool.h_lut_stage.host_ptr.cast::<i32>().add(1);
                        stage_ptr.write(slot_i32);
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                pool.d_slot_lut.ptr + (lut_idx * 4) as u64,
                                stage_ptr.cast(),
                                4,
                                self.ctx.compute_stream,
                            ),
                            "HtoDAsync(hot_pool_attach_lut)",
                        )?;
                    }
                    pool.pending_promo = None;
                }
                return Ok(());
            }
        }

        if pool.sample_in_flight {
            let q = unsafe { (self.ctx.api.cuEventQuery)(pool.sample_ev) };
            if q != 0 {
                if q != 600 {
                    check_cu(q, "cuEventQuery(hot_pool_sample)")?;
                }
                return Ok(());
            }
            pool.sample_in_flight = false;
            let n_spilled = pool.spilled_layers.len();
            let raw_hits = unsafe {
                core::slice::from_raw_parts(
                    pool.h_sample_hits.host_ptr.cast::<u32>(),
                    n_spilled * N_EXP,
                )
            };
            for si in 0..n_spilled {
                for ex in 0..N_EXP {
                    let delta = raw_hits[si * N_EXP + ex];
                    pool.freq[si][ex] = (pool.freq[si][ex] >> 1).saturating_add(delta);
                }
            }
            let mut best_swap: Option<(u32, usize, usize, usize, usize)> = None;
            for (slot, &(si, cur_ex)) in pool.slot_owner.iter().enumerate() {
                let cur_f = pool.freq[si][cur_ex];
                for cand_ex in 0..N_EXP {
                    if pool.h_slot_lut[si * N_EXP + cand_ex] >= 0 {
                        continue;
                    }
                    let cand_f = pool.freq[si][cand_ex];
                    if cand_f > cur_f.saturating_add(4) {
                        let gain = cand_f - cur_f;
                        if best_swap.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                            best_swap = Some((gain, si, slot, cur_ex, cand_ex));
                        }
                    }
                }
            }
            if let Some((_, si, slot, old_ex, new_ex)) = best_swap {
                let old_lut_idx = si * N_EXP + old_ex;
                pool.h_slot_lut[old_lut_idx] = -1;
                unsafe {
                    let stage_ptr = pool.h_lut_stage.host_ptr.cast::<i32>();
                    stage_ptr.write(-1);
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            pool.d_slot_lut.ptr + (old_lut_idx * 4) as u64,
                            stage_ptr.cast(),
                            4,
                            self.ctx.compute_stream,
                        ),
                        "HtoDAsync(hot_pool_detach_lut)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(pool.detach_ev, self.ctx.compute_stream),
                        "cuEventRecord(hot_pool_detach)",
                    )?;
                }
                pool.pending_promo = Some(PendingHotPromo1711 {
                    phase: 1,
                    spilled_idx: si,
                    pool_slot: slot,
                    new_expert: new_ex,
                });
            }
            return Ok(());
        }

        if (pool.step_counter & 31) == 0 {
            let bytes = pool.spilled_layers.len() * N_EXP * 4;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                        pool.h_sample_hits.host_ptr.cast(),
                        pool.d_hit_counts.ptr,
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "DtoHAsync(hot_pool_hits)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemsetD8Async)(
                        pool.d_hit_counts.ptr,
                        0,
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "MemsetAsync(hot_pool_hits)",
                )?;
                check_cu(
                    (self.ctx.api.cuEventRecord)(pool.sample_ev, self.ctx.compute_stream),
                    "cuEventRecord(hot_pool_sample)",
                )?;
            }
            pool.sample_in_flight = true;
        }
        Ok(())
    }

    pub(crate) fn gate_cache_priority() -> impl DoubleEndedIterator<Item = usize> {
        // Recurrent layers get three visits per prompt.
        (6..18).chain(0..6).chain(18..NVFP4_LAYERS)
    }

    /// Replace the resident row-major bytes in place before capturing any graphs.
    /// The scale plane owns its kernel table, so host-backed layers keep their original readers.
    pub(crate) fn reorder_resident_gates(&mut self) -> Result<(), String> {
        let (Some(pack), Some(readers)) = (self.fns.pack_nvfp4_gate_stages, self.fns.single_gate)
        else {
            return Ok(());
        };
        if !self.use_moe_dp4a || self.ternary_up_scratch.is_some() {
            return Ok(());
        }
        const EXPERT_BYTES: usize = crate::generated_spec::INK2_EXPERT_BYTES_1633_SSOT;
        let scratch = &self.prefill.layer_workspace.pair_output;
        let batch = (scratch.byte_len / EXPERT_BYTES).min(N_EXP);
        if batch == 0 {
            return Ok(());
        }
        let scratch_ptr = scratch.ptr;
        let stream = self.ctx.compute_stream;
        let mut reordered = 0;
        self.ctx.sync_compute()?;
        for il in 0..NVFP4_LAYERS {
            let ExpertScales::Nvfp4 { s13, .. } = &self.layers[il].expert_scales else {
                continue;
            };
            let Some(prefill) = s13.kernels.nvfp4_tc_up_stage else {
                continue;
            };
            let TierBuf::Vram(buf) = &self.expert_weights[il][0] else {
                continue;
            };
            if buf.byte_len != N_EXP * EXPERT_BYTES {
                continue;
            }
            for first in (0..N_EXP).step_by(batch) {
                let count = batch.min(N_EXP - first);
                let mut src = buf.ptr + (first * EXPERT_BYTES) as u64;
                let mut dst = scratch_ptr;
                let mut args = [
                    (&mut src as *mut _) as *mut c_void,
                    (&mut dst as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    pack,
                    (((2 * FF / 256) * (D / 64)) as u32, count as u32),
                    512,
                    &mut args,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(src, dst, count * EXPERT_BYTES, stream),
                        "cuMemcpyDtoDAsync_v2(stage-major resident gate)",
                    )?;
                }
            }
            if let ExpertScales::Nvfp4 { s13, .. } = &mut self.layers[il].expert_scales {
                // After overwriting the original bytes, no row-major fallback is valid.
                s13.kernels.nvfp4_up_situ = None;
                s13.kernels.nvfp4_dp4a_up_situ = None;
                s13.kernels.nvfp4_dp4a_up_half = None;
                s13.kernels.nvfp4_staged_up = None;
                s13.kernels.nvfp4_tc_up_situ = Some(prefill);
                s13.kernels.nvfp4_tc_up_situ_t160 = Some(readers.wide);
                s13.kernels.nvfp4_dp4a_up_half_q8 = Some(readers.decode);
                s13.kernels.nvfp4_dp4a_verify_up_half_q8 = Some(readers.verify);
                s13.kernels.nvfp4_dp4a_grouped_up_situ = readers.grouped;
            }
            reordered += 1;
        }
        self.ctx.sync_compute()?;
        eprintln!("[LeanSonic GPU] Reordered {reordered} resident gate/up planes in place");
        Ok(())
    }

    pub(crate) fn cache_gate_weights(&mut self, reserve: usize) -> Result<(), String> {
        let Ok(setting) = std::env::var("LEANSONIC_GATE_CACHE_MIB") else {
            return Ok(());
        };
        let mib = setting
            .parse::<usize>()
            .map_err(|_| "LEANSONIC_GATE_CACHE_MIB must be a nonnegative integer")?;
        let Some(pack) = self.fns.pack_nvfp4_gate_stages else {
            return Ok(());
        };
        if mib == 0 || self.spilled_expert_layers != 0 {
            return Ok(());
        }
        let growth = if self.max_prefill_chunk > self.prefill.capacity {
            self.prefill_resize_bytes(self.max_prefill_chunk)
        } else {
            0
        };
        let (free, _) = self.ctx.mem_info()?;
        let mut budget = mib
            .saturating_mul(1 << 20)
            .min(free.saturating_sub(reserve.saturating_add(growth)));
        const BYTES: usize = crate::generated_spec::INK2_LAYER_EXPERT_BYTES_1633_SSOT;
        let mut cached = 0;
        // Complete any queued weight decoding before the independent startup pack launches.
        self.ctx.sync_compute()?;
        for il in Self::gate_cache_priority() {
            if budget < BYTES {
                break;
            }
            let ExpertScales::Nvfp4 { s13, .. } = &self.layers[il].expert_scales else {
                continue;
            };
            let TierBuf::Vram(raw) = &self.expert_weights[il][0] else {
                continue;
            };
            if s13.kernels.nvfp4_tc_up_stage.is_none() || raw.byte_len != BYTES {
                continue;
            }
            let buf = match DeviceBuf::alloc_uninit(&self.ctx, BYTES) {
                Ok(buf) => buf,
                Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => break,
                Err(e) => return Err(e),
            };
            let (mut src, mut dst) = (raw.ptr, buf.ptr);
            let mut args = [
                (&mut src as *mut _) as *mut c_void,
                (&mut dst as *mut _) as *mut c_void,
            ];
            self.launch(
                self.ctx.compute_stream,
                pack,
                (((2 * FF / 256) * (D / 64)) as u32, N_EXP as u32),
                512,
                &mut args,
            )?;
            self.gate_stage_cache[il] = Some(buf);
            budget -= BYTES;
            cached += 1;
        }
        if cached != 0 {
            self.ctx.sync_compute()?;
            eprintln!(
                "[LeanSonic GPU] Cached {cached} stage-major NVFP4 gate/up planes ({} bytes)",
                cached * BYTES
            );
        }
        Ok(())
    }
}
